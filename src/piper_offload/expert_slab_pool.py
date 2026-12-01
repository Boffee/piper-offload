"""Standalone native-dtype MoE expert slab cache and wave streamer.

``ExpertSlabPool`` caches read-only keyed weight bundles (such as MoE experts
across layers) inside pre-allocated contiguous ``[max_slots, *shape]`` device
tensors described by one format-agnostic :class:`SlotSchema`. Variable-size
``uint8`` payloads fit via fixed-drawer padding: fields specified as an integer
``max_bytes`` allocate ``uint8[max_slots, max_bytes]`` and transfer only
``src.nbytes <= max_bytes``.

It never imports ``piper_kernels`` or embeds tensor-format math: callers consume
yielded :class:`ExpertWave` descriptors (``expert_to_slot`` and native-dtype
``views``) and pass ``accumulate=wave.index > 0`` to their kernel. Callers can
adjust capacity dynamically at request/batch boundaries with :meth:`resize`.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Self

import torch

from . import pin_manager as _pin_manager
from ._devices import canonical_device
from ._host_weights import capture_host_tensor
from .device_transfer import DeviceTransferContext
from .file_tensor import FileBackedTensor
from .pin_manager import HostSource, PinLease, PinManager
from .stream_lease import StreamLease, _record_event

_INTEGER_DTYPES = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_HALVE_TABLE = bytes(i >> 1 for i in range(256))


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return value


def _validate_optional_positive_int(value: int | None, *, name: str) -> int | None:
    if value is None:
        return None
    return _validate_positive_int(value, name=name)


def _element_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _validate_shape(shape: object, *, name: str) -> tuple[int, ...]:
    if not isinstance(shape, tuple) or not shape:
        raise ValueError(f"{name} shape must be a non-empty tuple of positive ints; got {shape!r}.")
    dims: list[int] = []
    for dim in shape:
        dims.append(_validate_positive_int(dim, name=f"{name} dimension"))
    return tuple(dims)


def _merge_error(
    current: BaseException | None, incoming: BaseException | None
) -> BaseException | None:
    if incoming is None:
        return current
    if current is None or (isinstance(current, Exception) and not isinstance(incoming, Exception)):
        return incoming
    return current


def _run_until_complete(fn: Callable[[], None]) -> tuple[bool, BaseException | None]:
    """Run ``fn()``, retrying non-``Exception`` interrupts; return ``(completed, err)``."""
    interrupt: BaseException | None = None
    while True:
        try:
            fn()
            return True, interrupt
        except Exception as exc:
            return False, (interrupt if interrupt is not None else exc)
        except BaseException as intr:
            if interrupt is None:
                interrupt = intr


def _sync_interrupt_safe(fn: Callable[[], None]) -> None:
    """Run ``fn()``, retrying if interrupted by a non-``Exception`` ``BaseException``."""
    completed, err = _run_until_complete(fn)
    if not completed or err is not None:
        assert err is not None
        raise err


# --- schema & public data types ---------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One per-slot tensor field in a :class:`SlotSchema`.

    When ``variable_bytes`` is ``True`` (constructed from an integer byte bound
    in :class:`SlotSchema`), the field allocates ``torch.uint8[max_slots, nbytes]``
    and accepts any frozen ``uint8`` source with ``1 <= src.nbytes <= nbytes``,
    leaving trailing drawer bytes uninitialized across slot reuse.
    """

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    variable_bytes: bool = False

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _element_size(self.dtype)


class SlotSchema:
    """Format-agnostic per-slot tensor layout for :class:`ExpertSlabPool`.

    ``fields`` maps each field name to either:

    - ``int`` (positive ``max_bytes``): a variable-size 1-D ``torch.uint8``
      byte drawer accepting ``1 <= src.nbytes <= max_bytes``.
    - ``(dtype, shape)``: an exact-dtype, exact-shape native tensor field.
    """

    def __init__(
        self,
        fields: Mapping[str, int | tuple[torch.dtype, tuple[int, ...]]],
    ) -> None:
        if not isinstance(fields, Mapping) or not fields:
            raise ValueError("SlotSchema requires a non-empty mapping of field specifications.")
        parsed: list[FieldSpec] = []
        by_name: dict[str, FieldSpec] = {}
        for name, raw in fields.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field name must be a non-empty string; got {name!r}.")
            if isinstance(raw, int) and not isinstance(raw, bool):
                max_bytes = _validate_positive_int(raw, name=f"field {name!r} byte size")
                spec = FieldSpec(
                    name=name,
                    dtype=torch.uint8,
                    shape=(max_bytes,),
                    variable_bytes=True,
                )
            elif isinstance(raw, tuple) and len(raw) == 2:
                dtype, raw_shape = raw
                if not isinstance(dtype, torch.dtype):
                    raise TypeError(
                        f"Field {name!r} dtype must be a torch.dtype; got {type(dtype).__name__}."
                    )
                shape = _validate_shape(raw_shape, name=f"field {name!r}")
                spec = FieldSpec(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    variable_bytes=False,
                )
            else:
                raise TypeError(
                    f"Field {name!r} must be a positive int (max uint8 bytes) or "
                    f"(torch.dtype, shape) tuple; got {raw!r}."
                )
            parsed.append(spec)
            by_name[name] = spec

        self._fields = tuple(parsed)
        self._by_name = by_name
        self._slot_bytes = sum(spec.nbytes for spec in parsed)

    @property
    def fields(self) -> tuple[FieldSpec, ...]:
        return self._fields

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self._fields)

    @property
    def slot_bytes(self) -> int:
        """Total device bytes per slot across all fields."""
        return self._slot_bytes

    def field(self, name: str) -> FieldSpec:
        return self._by_name[name]

    def __repr__(self) -> str:
        desc = ", ".join(
            f"{f.name}: {f.shape[0]}B" if f.variable_bytes else f"{f.name}: {f.dtype}{f.shape}"
            for f in self._fields
        )
        return f"SlotSchema({{{desc}}}, slot_bytes={self._slot_bytes})"


@dataclass(frozen=True, slots=True)
class ExpertWave:
    """One ready wave of active expert weights for a forward pass.

    Attributes:
        index: Zero-based wave index within the current :meth:`ExpertSlabPool.waves`
            session (pass ``accumulate=wave.index > 0`` to downstream kernels).
        group_id: Group key supplied to :meth:`ExpertSlabPool.waves`.
        expert_ids: Active expert indices covered by this wave (or all group indices
            ``0..num_experts-1`` on the zero-sync all-resident fast path).
        expert_to_slot: ``int32`` tensor of shape ``[num_experts]`` mapping each
            expert to its slot index, or ``-1`` when handled by another wave / unused.
        active_slots_hint: Upper bound on active slots in this wave.
        is_hit_wave: ``True`` when every weight in this wave was already cached on GPU.
        views: Read-only mapping of field name -> contiguous ``[max_slots, *shape]``
            native-dtype tensor. For variable-byte fields, trailing bytes beyond
            ``src.nbytes`` are uninitialized across slot reuse.
    """

    index: int
    group_id: Hashable
    expert_ids: tuple[int, ...]
    expert_to_slot: torch.Tensor
    active_slots_hint: int
    is_hit_wave: bool
    views: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class ExpertPoolStats:
    """Point-in-time capacity and residency counters for :class:`ExpertSlabPool`.

    Note: zero-sync fast-path waves increment ``fast_path_waves`` and
    ``waves_executed`` without updating W-TinyLFU frequencies or ``hits``.
    """

    max_slots: int
    resident_experts: int
    transient_slots: int
    hits: int
    misses: int
    evictions: int
    waves_executed: int
    fast_path_waves: int


# --- internal state & stream-lease wave lifecycle ---------------------------


class _SlotPhase(Enum):
    EMPTY = "empty"
    STAGING = "staging"
    READY = "ready"


@dataclass(frozen=True, slots=True)
class _ExpertHostEntry:
    fields: tuple[tuple[str, HostSource, bool], ...]  # (field_name, source, variable_bytes)
    all_host_tensors: tuple[HostSource, ...]


@dataclass(slots=True)
class _SlotState:
    slot_id: int
    key: tuple[int, int] | None = None
    phase: _SlotPhase = _SlotPhase.EMPTY
    active_readers: int = 0
    lease: StreamLease | None = None
    lease_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(slots=True)
class _PreparedMiss:
    slot: _SlotState
    key: tuple[int, int]
    entry: _ExpertHostEntry
    admit_resident: bool
    needs_stage: bool = True
    handled: bool = False


@dataclass(frozen=True, slots=True)
class _MissRequest:
    group_id: Hashable
    group_ord: int
    entries: tuple[_ExpertHostEntry, ...]
    bypass: bool
    record_stats: bool
    recorded_eids: set[int] | None = None


@dataclass(eq=False, slots=True)
class _PendingWaveRelease:
    slot: _SlotState
    release_stream: torch.cuda.Stream
    end_streams: tuple[torch.cuda.Stream, ...] = ()


@dataclass(slots=True)
class _WaveSlotClaim:
    slot: _SlotState
    acquired: bool = False
    end_streams: tuple[torch.cuda.Stream, ...] = ()
    released: bool = False


def _release_slot_stream_lease(
    slot: _SlotState,
    release_stream: torch.cuda.Stream,
    end_streams: Sequence[torch.cuda.Stream],
) -> tuple[bool, BaseException | None]:
    with slot.lease_lock:
        slot_lease = slot.lease
        if slot_lease is None:
            return True, None
        first_err: BaseException | None = None
        for end_stream in end_streams:
            if end_stream == release_stream:
                continue
            rec_ok, rec_err = _run_until_complete(
                lambda sl=slot_lease, es=end_stream: sl.record_stream(es)
            )
            first_err = _merge_error(first_err, rec_err)
            if not rec_ok:
                return False, first_err
        rel_ok, rel_err = _run_until_complete(
            lambda sl=slot_lease, rs=release_stream: sl.release(rs)
        )
        return rel_ok, _merge_error(first_err, rel_err)


def _merge_end_stream(
    existing: tuple[torch.cuda.Stream, ...],
    end_stream: torch.cuda.Stream | None,
    release_stream: torch.cuda.Stream,
) -> tuple[torch.cuda.Stream, ...]:
    if end_stream is None or end_stream == release_stream or end_stream in existing:
        return existing
    return (*existing, end_stream)


class _WaveLease:
    """Single RAII owner pairing ``slot.active_readers`` and ``StreamLease`` readers."""

    def __init__(
        self,
        device: torch.device,
        lock: threading.Lock,
        tracker: _WaveReleaseTracker,
    ) -> None:
        self._device = device
        self._lock = lock
        self._tracker = tracker
        self._claims: list[_WaveSlotClaim] = []
        self._stream: torch.cuda.Stream | None = None

    def add_unlocked(self, slot: _SlotState) -> None:
        slot.active_readers += 1
        self._claims.append(_WaveSlotClaim(slot=slot))

    def adopt_unlocked(self, slot: _SlotState) -> None:
        self._claims.append(_WaveSlotClaim(slot=slot))

    def acquire(self) -> None:
        if self._device.type != "cuda":
            for claim in self._claims:
                claim.acquired = True
            return
        stream = torch.cuda.current_stream(self._device)
        self._stream = stream
        for claim in self._claims:
            if claim.acquired:
                continue
            slot = claim.slot
            assert slot.lease is not None
            with slot.lease_lock:
                slot.lease.acquire(stream, exclusive=False)
                claim.acquired = True

    def _merge_claims_end_stream(
        self,
        end_stream: torch.cuda.Stream | None,
        release_stream: torch.cuda.Stream | None,
    ) -> None:
        if self._device.type != "cuda" or release_stream is None or end_stream is None:
            return
        for claim in self._claims:
            if not claim.released and claim.acquired and claim.slot.lease is not None:
                claim.end_streams = _merge_end_stream(
                    claim.end_streams, end_stream, release_stream
                )

    def release(self) -> None:
        if not self._claims:
            return
        end_stream = (
            torch.cuda.current_stream(self._device) if self._device.type == "cuda" else None
        )
        release_stream = self._stream
        self._merge_claims_end_stream(end_stream, release_stream)
        first_err: BaseException | None = None
        try:
            for claim in self._claims:
                if claim.released:
                    continue
                slot = claim.slot
                if (
                    self._device.type != "cuda"
                    or slot.lease is None
                    or release_stream is None
                    or not claim.acquired
                ):
                    claim.released = True
                    continue
                released, err = _release_slot_stream_lease(
                    slot, release_stream, claim.end_streams
                )
                first_err = _merge_error(first_err, err)
                if released:
                    claim.released = True
        finally:
            released_claims = [c for c in self._claims if c.released]
            remaining = [c for c in self._claims if not c.released]
            if released_claims:
                with self._lock:
                    for claim in released_claims:
                        claim.slot.active_readers = max(0, claim.slot.active_readers - 1)
            self._claims = remaining
            if not self._claims:
                self._stream = None
        if first_err is not None:
            raise first_err

    def handoff_to_pool(self) -> None:
        if not self._claims:
            return
        release_stream = self._stream
        with self._lock:
            for claim in self._claims:
                if claim.released:
                    continue
                slot = claim.slot
                if (
                    self._device.type == "cuda"
                    and slot.lease is not None
                    and release_stream is not None
                    and claim.acquired
                ):
                    self._tracker.pending.append(
                        _PendingWaveRelease(
                            slot=slot,
                            release_stream=release_stream,
                            end_streams=claim.end_streams,
                        )
                    )
                else:
                    slot.active_readers = max(0, slot.active_readers - 1)
            self._claims.clear()
            self._stream = None


class _WaveReleaseTracker:
    """Own deferred ``StreamLease`` wave releases, non-blocking reap, and quiescent sync."""

    def __init__(self, device: torch.device, lock: threading.Lock) -> None:
        self._device = device
        self._lock = lock
        self.pending: deque[_PendingWaveRelease] = deque()
        self.inflight_reaps = 0

    def new_lease(self) -> _WaveLease:
        return _WaveLease(self._device, self._lock, self)

    def pending_counts_unlocked(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for item in self.pending:
            counts[item.slot.slot_id] = counts.get(item.slot.slot_id, 0) + 1
        return counts

    def drain_by_slot_unlocked(
        self,
        out: dict[int, list[_PendingWaveRelease]] | None = None,
    ) -> dict[int, list[_PendingWaveRelease]]:
        by_slot = {} if out is None else out
        while self.pending:
            item = self.pending.popleft()
            by_slot.setdefault(item.slot.slot_id, []).append(item)
        return by_slot

    def restore_unlocked(self, by_slot: Mapping[int, list[_PendingWaveRelease]]) -> None:
        for slot_items in by_slot.values():
            for item in slot_items:
                if not any(existing is item for existing in self.pending):
                    self.pending.append(item)

    def reap(self, is_stopped_unlocked: Callable[[], bool]) -> None:
        if self._device.type != "cuda":
            return
        with self._lock:
            if not self.pending or is_stopped_unlocked():
                return
            batch = list(self.pending)
            self.pending.clear()
            self.inflight_reaps += 1
        released_slots: list[_SlotState] = []
        still_pending: list[_PendingWaveRelease] = []
        interrupt: BaseException | None = None
        try:
            for idx, item in enumerate(batch):
                try:
                    released, err = _release_slot_stream_lease(
                        item.slot, item.release_stream, item.end_streams
                    )
                except BaseException as exc:
                    interrupt = _merge_error(interrupt, exc)
                    still_pending.extend(batch[idx:])
                    break
                if released:
                    released_slots.append(item.slot)
                    if err is not None and not isinstance(err, Exception):
                        interrupt = _merge_error(interrupt, err)
                        still_pending.extend(batch[idx + 1 :])
                        break
                elif err is not None and not isinstance(err, Exception):
                    interrupt = _merge_error(interrupt, err)
                    still_pending.extend(batch[idx:])
                    break
                else:
                    still_pending.append(item)
        finally:
            with self._lock:
                for slot in released_slots:
                    slot.active_readers = max(0, slot.active_readers - 1)
                if still_pending:
                    self.pending.extendleft(reversed(still_pending))
                self.inflight_reaps = max(0, self.inflight_reaps - 1)
        if interrupt is not None:
            raise interrupt

    def _sync_slot_end_streams(
        self,
        slot_items: Sequence[_PendingWaveRelease],
        interrupt: BaseException | None,
    ) -> BaseException | None:
        for item in slot_items:
            for end_stream in item.end_streams:
                completed, err = _run_until_complete(end_stream.synchronize)
                if not completed:
                    assert err is not None
                    if interrupt is not None and isinstance(err, Exception):
                        raise interrupt from err
                    raise err
                interrupt = _merge_error(interrupt, err)
        return interrupt

    def synchronize_slots(
        self,
        slots: Sequence[_SlotState],
        pending_by_slot: dict[int, list[_PendingWaveRelease]],
        *,
        preserve_staged: bool = False,
    ) -> None:
        """Synchronize all pending wave consumer streams and reset every slot's ``StreamLease``."""
        for slot in slots:
            interrupt: BaseException | None = None
            slot_items = pending_by_slot.get(slot.slot_id)
            if slot_items:
                interrupt = self._sync_slot_end_streams(slot_items, interrupt)
            if slot.lease is not None:
                lease = slot.lease
                with slot.lease_lock:
                    completed, err = _run_until_complete(
                        lambda sl=lease: sl.synchronize_and_reset(preserve_staged=preserve_staged)
                    )
                if not completed:
                    assert err is not None
                    if interrupt is not None and isinstance(err, Exception):
                        raise interrupt from err
                    raise err
                interrupt = _merge_error(interrupt, err)
            if slot_items:
                del pending_by_slot[slot.slot_id]
                with self._lock:
                    slot.active_readers = max(0, slot.active_readers - len(slot_items))
            if interrupt is not None:
                raise interrupt
        for slot_id, slot_items in list(pending_by_slot.items()):
            for item in slot_items:
                for end_stream in item.end_streams:
                    _sync_interrupt_safe(end_stream.synchronize)
                _sync_interrupt_safe(item.release_stream.synchronize)
            del pending_by_slot[slot_id]


# --- W-TinyLFU sketch & transfer helpers ------------------------------------


class _CountMinSketch:
    """Compact 4-bit W-TinyLFU frequency estimator with periodic aging."""

    _HASH_SEEDS = (
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
    )
    _MAX_COUNT = 15

    def __init__(self, max_slots: int) -> None:
        target = max(64, 4 * max(1, max_slots))
        width = 1 << (target - 1).bit_length()
        self._width = min(65536, max(64, width))
        self._mask = self._width - 1
        self._rows = tuple(bytearray(self._width) for _ in self._HASH_SEEDS)
        self._samples = 0
        self._reset_threshold = max(64, 10 * max(1, max_slots))

    def set_max_slots(self, max_slots: int) -> None:
        self._reset_threshold = max(64, 10 * max(1, max_slots))

    def _indices(self, group_ord: int, expert_id: int) -> tuple[int, int, int, int]:
        base = ((group_ord * 0x9E3779B97F4A7C15) ^ (expert_id + 1)) & 0xFFFFFFFFFFFFFFFF
        out: list[int] = []
        for seed in self._HASH_SEEDS:
            h = (base * seed) & 0xFFFFFFFFFFFFFFFF
            h ^= h >> 30
            h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            out.append(((h >> 32) ^ h) & self._mask)
        return out[0], out[1], out[2], out[3]

    def increment(self, group_ord: int, expert_id: int) -> int:
        idxs = self._indices(group_ord, expert_id)
        min_val = self._MAX_COUNT
        for row, idx in zip(self._rows, idxs, strict=True):
            val = row[idx]
            if val < self._MAX_COUNT:
                val += 1
                row[idx] = val
            min_val = min(min_val, val)
        self._samples += 1
        if self._samples >= self._reset_threshold:
            self._halve()
        return min_val

    def _halve(self) -> None:
        for row in self._rows:
            row[:] = row.translate(_HALVE_TABLE)
        self._samples >>= 1

    def estimate(self, group_ord: int, expert_id: int) -> int:
        idxs = self._indices(group_ord, expert_id)
        return min(row[idx] for row, idx in zip(self._rows, idxs, strict=True))


def _synchronize_pending_leases(
    pending: deque[tuple[torch.cuda.Event | None, PinLease]],
    copy_stream: torch.cuda.Stream | None,
) -> None:
    """Wait for every in-flight H2D DMA event before closing its :class:`PinLease`."""
    interrupt: BaseException | None = None
    while pending:
        event, lease = pending[0]
        target_fn = (
            event.synchronize
            if event is not None
            else (copy_stream.synchronize if copy_stream is not None else None)
        )
        if target_fn is not None:
            completed, err = _run_until_complete(target_fn)
            if not completed:
                assert err is not None
                if interrupt is not None and isinstance(err, Exception):
                    raise interrupt from err
                raise err
            interrupt = _merge_error(interrupt, err)
        lease.close()
        pending.popleft()
    if interrupt is not None:
        raise interrupt


def _make_device_int_table(mapping: Sequence[int], *, device: torch.device) -> torch.Tensor:
    with torch.inference_mode(False):
        if device.type == "cuda":
            try:
                return torch.tensor(mapping, dtype=torch.int32, pin_memory=True).to(
                    device, non_blocking=True
                )
            except RuntimeError:
                return torch.tensor(mapping, dtype=torch.int32).to(device, non_blocking=False)
        return torch.tensor(mapping, dtype=torch.int32, device=device)


def _alloc_field_buffers(
    schema: SlotSchema,
    max_slots: int,
    device: torch.device,
) -> MappingProxyType[str, torch.Tensor]:
    with torch.inference_mode(False):
        buffers = {
            spec.name: torch.empty(
                (max_slots, *spec.shape),
                dtype=spec.dtype,
                device=device,
            )
            for spec in schema.fields
        }
        if device.type == "cuda":
            event = _record_event(torch.cuda.current_stream(device))
            _sync_interrupt_safe(event.synchronize)
    return MappingProxyType(buffers)


def _setup_transfer_context(
    device: torch.device,
    transfer_context: DeviceTransferContext | None,
) -> tuple[DeviceTransferContext | None, bool, bool]:
    if device.type != "cuda":
        if transfer_context is not None:
            raise ValueError("CPU ExpertSlabPool does not accept a CUDA DeviceTransferContext.")
        return None, False, False
    if transfer_context is None:
        return DeviceTransferContext(device), True, False
    if not isinstance(transfer_context, DeviceTransferContext):
        raise TypeError(
            "transfer_context must be a DeviceTransferContext or None; "
            f"got {type(transfer_context).__name__}."
        )
    if transfer_context.device != device:
        raise ValueError(
            f"transfer_context device ({transfer_context.device}) must match "
            f"pool device ({device})."
        )
    transfer_context._acquire_borrow()
    return transfer_context, False, True


def _validate_host_tensor_base(tensor: object, *, expert_idx: int, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or type(tensor) not in (
        torch.Tensor,
        torch.nn.Parameter,
    ):
        raise ValueError(
            f"Expert {expert_idx} field {name!r} must be a plain torch.Tensor, "
            f"frozen nn.Parameter, or FileBackedTensor; got {type(tensor).__name__}."
        )
    if tensor.layout is not torch.strided:
        raise ValueError(f"Expert {expert_idx} field {name!r} must be a strided Tensor.")
    if tensor.device.type != "cpu":
        raise ValueError(
            f"Expert {expert_idx} field {name!r} must live on CPU; got {tensor.device}."
        )
    if tensor.requires_grad:
        raise ValueError(
            f"Expert {expert_idx} field {name!r} must be frozen (requires_grad=False) before capture."
        )
    return tensor


def _capture_field(
    raw: HostSource,
    spec: FieldSpec,
    *,
    expert_idx: int,
) -> HostSource:
    source: HostSource = (
        raw
        if isinstance(raw, FileBackedTensor)
        else _validate_host_tensor_base(raw, expert_idx=expert_idx, name=spec.name)
    )
    if spec.variable_bytes:
        max_bytes = spec.shape[0]
        if source.dtype is not torch.uint8:
            raise ValueError(
                f"Expert {expert_idx} field {spec.name!r} must be torch.uint8; got {source.dtype}."
            )
        if source.nbytes == 0 or source.nbytes > max_bytes:
            raise ValueError(
                f"Expert {expert_idx} field {spec.name!r} size {source.nbytes} "
                f"must lie in [1, {max_bytes}]."
            )
        if isinstance(source, FileBackedTensor):
            return source if source.ndim == 1 else source.reshape((-1,))
        captured = capture_host_tensor(source)
        return captured if captured.ndim == 1 else captured.reshape(-1)

    if source.dtype is not spec.dtype or tuple(source.shape) != spec.shape:
        raise ValueError(
            f"Expert {expert_idx} field {spec.name!r} expected "
            f"{spec.dtype} {spec.shape}, got {source.dtype} {tuple(source.shape)}."
        )
    if isinstance(source, FileBackedTensor):
        return source
    return capture_host_tensor(source)


def _validate_and_capture_expert(
    schema: SlotSchema,
    expert_mapping: Mapping[str, HostSource],
    *,
    expert_idx: int,
) -> _ExpertHostEntry:
    if not isinstance(expert_mapping, Mapping):
        raise TypeError(
            f"Expert {expert_idx} must be a mapping of field name -> Tensor or FileBackedTensor."
        )
    expected_keys = set(schema.field_names)
    actual_keys = set(expert_mapping.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"Expert {expert_idx} fields mismatch: missing={missing}, extra={extra}.")

    captured_fields: list[tuple[str, HostSource, bool]] = []
    all_host: list[HostSource] = []
    for spec in schema.fields:
        captured = _capture_field(expert_mapping[spec.name], spec, expert_idx=expert_idx)
        captured_fields.append((spec.name, captured, spec.variable_bytes))
        all_host.append(captured)
    return _ExpertHostEntry(
        fields=tuple(captured_fields),
        all_host_tensors=tuple(all_host),
    )


def _validate_expert_id_tensor(
    expert_ids: torch.Tensor,
    *,
    pool_device: torch.device,
) -> None:
    if expert_ids.layout is not torch.strided:
        raise TypeError("expert_ids tensor must use strided layout.")
    if expert_ids.device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"expert_ids tensor must live on cpu or cuda; got {expert_ids.device}."
        )
    if expert_ids.device.type == "cuda" and expert_ids.device != pool_device:
        raise ValueError(
            f"expert_ids tensor on {expert_ids.device} does not match "
            f"pool device {pool_device}."
        )
    if expert_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"expert_ids tensor must have integer dtype; got {expert_ids.dtype}.")


# --- ExpertSlabPool ---------------------------------------------------------


class ExpertSlabPool:
    """Standalone multi-group MoE expert slab cache and wave streamer.

    Owns contiguous ``[max_slots, *shape]`` native-dtype buffers described by a
    :class:`SlotSchema`. One pool serves multiple layers via distinct
    ``group_id``s, supports variable per-expert byte sizes via fixed-drawer
    padding, runs hit-first double-buffered waves with W-TinyLFU + ``bypass``
    transient slots, skips active-expert readbacks when an entire group is
    cached and uncontended, and supports explicit caller-controlled resizing via
    :meth:`resize`.

    Internal Lock Ordering:
        ``_lifecycle_lock`` -> ``_lock``.
        ``slot.lease_lock`` is disjoint from ``_lock`` (never acquire ``_lock``
        while holding ``slot.lease_lock``; never acquire two slots'
        ``lease_lock``s at once). All CUDA syncs and blocking I/O run outside
        ``_lock``.

    Caller Contracts:
        - Host expert entries passed to :meth:`register_group` must be frozen
          (``requires_grad=False``) CPU plain tensors or :class:`FileBackedTensor`
          descriptors and stay immutable afterward.
        - All :class:`ExpertWave` views are strictly read-only; GPU work using a
          wave must be enqueued on the stream active when fetching the wave before
          advancing the iterator or exiting ``with pool.waves(...)``.
        - Call :meth:`resize` and :meth:`close` outside active ``waves()`` sessions.
    """

    def __init__(
        self,
        schema: SlotSchema,
        max_slots: int,
        *,
        device: torch.device | str = "cuda",
        transfer_context: DeviceTransferContext | None = None,
        pin_manager: PinManager | None = None,
        default_bypass_wave_slots: int | None = None,
    ) -> None:
        if not isinstance(schema, SlotSchema):
            raise TypeError(f"schema must be a SlotSchema; got {type(schema).__name__}.")
        resolved_max = _validate_positive_int(max_slots, name="max_slots")
        resolved_device = canonical_device(device)
        if resolved_device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"ExpertSlabPool requires a cpu or cuda device; got {resolved_device}."
            )
        resolved_pin = _pin_manager.host_pin_manager if pin_manager is None else pin_manager
        if not isinstance(resolved_pin, PinManager):
            raise TypeError(
                f"pin_manager must be a PinManager or None; got {type(resolved_pin).__name__}."
            )
        resolved_bypass = _validate_optional_positive_int(
            default_bypass_wave_slots, name="default_bypass_wave_slots"
        )

        self._lifecycle_lock = threading.Lock()
        self._lock = threading.Lock()
        self._schema = schema
        self._max_slots = resolved_max
        self._device = resolved_device
        self._pin_manager = resolved_pin
        self._default_bypass_wave_slots = resolved_bypass
        self._transfer_context: DeviceTransferContext | None = None
        self._owns_transfer_context = False
        self._borrowed_transfer_context = False
        self._views: MappingProxyType[str, torch.Tensor] | None = None
        self._init_tracking_state(resolved_max, resolved_device)

        try:
            ctx, owns_ctx, borrowed_ctx = _setup_transfer_context(
                resolved_device, transfer_context
            )
            self._transfer_context = ctx
            self._owns_transfer_context = owns_ctx
            self._borrowed_transfer_context = borrowed_ctx
            self._views = _alloc_field_buffers(schema, resolved_max, resolved_device)
            self._slots = [self._make_slot_state(i) for i in range(resolved_max)]
        except BaseException as exc:
            cleanup_err = self._teardown_resources()
            merged = _merge_error(exc, cleanup_err)
            if merged is not None and merged is not exc:
                raise merged from exc
            raise

    def _init_tracking_state(self, max_slots: int, device: torch.device) -> None:
        self._groups: dict[Hashable, tuple[int, tuple[_ExpertHostEntry, ...]]] = {}
        self._next_group_ord = 0
        self._total_registered_experts = 0
        self._slots: list[_SlotState] = []
        self._resident: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._group_slot_maps: dict[int, dict[int, int]] = {}
        self._all_resident_tables: dict[int, tuple[torch.Tensor, torch.cuda.Event | None]] = {}
        self._sketch = _CountMinSketch(max_slots)

        self._active_wave_sessions = 0
        self._suppress_stats_depth = 0
        self._pending_pin_leases: deque[tuple[torch.cuda.Event | None, PinLease]] = deque()
        self._wave_releases = _WaveReleaseTracker(device, self._lock)
        self._resizing = False
        self._closing = False
        self._closed = False

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._waves_executed = 0
        self._fast_path_waves = 0

    def _make_slot_state(self, slot_id: int) -> _SlotState:
        alloc_stream = (
            torch.cuda.current_stream(self._device) if self._device.type == "cuda" else None
        )
        return _SlotState(
            slot_id=slot_id,
            phase=_SlotPhase.EMPTY,
            lease=None if alloc_stream is None else StreamLease(alloc_stream),
        )

    @property
    def schema(self) -> SlotSchema:
        """Schema describing per-slot fields."""
        return self._schema

    @property
    def max_slots(self) -> int:
        """Current slot capacity owned by this pool."""
        return self._max_slots

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def is_open(self) -> bool:
        with self._lock:
            return not self._closed and not self._closing

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        """Read-only mapping of field name -> contiguous ``[max_slots, *shape]`` buffer."""
        with self._lock:
            self._require_open_unlocked()
            return self._require_views()

    @property
    def vram_bytes(self) -> int:
        """Allocated device bytes currently held by this pool's slot buffers."""
        views = self._views
        if views is None:
            return 0
        return sum(tensor.nbytes for tensor in views.values())

    def _require_open_unlocked(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("ExpertSlabPool is closed.")
        if self._resizing:
            raise RuntimeError("ExpertSlabPool is currently resizing.")

    def _require_views(self) -> MappingProxyType[str, torch.Tensor]:
        views = self._views
        if views is None:
            raise RuntimeError("ExpertSlabPool is closed.")
        return views

    def _lookup_slot_id_unlocked(self, key: tuple[int, int]) -> int | None:
        group_map = self._group_slot_maps.get(key[0])
        if group_map is None:
            return None
        return group_map.get(key[1])

    def _unbind_slot_unlocked(
        self,
        slot: _SlotState,
        *,
        count_eviction: bool,
        next_phase: _SlotPhase = _SlotPhase.EMPTY,
    ) -> None:
        old_key = slot.key
        slot.key = None
        slot.phase = next_phase
        if old_key is None:
            return
        group_ord, expert_id = old_key
        group_map = self._group_slot_maps.get(group_ord)
        if group_map is not None and group_map.get(expert_id) == slot.slot_id:
            del group_map[expert_id]
            self._all_resident_tables.pop(group_ord, None)
        if self._resident.get(old_key) == slot.slot_id:
            del self._resident[old_key]
            if count_eviction:
                self._evictions += 1

    def _bind_slot_unlocked(
        self,
        slot: _SlotState,
        key: tuple[int, int],
        *,
        admit_resident: bool,
    ) -> None:
        group_ord, expert_id = key
        prev_id = self._lookup_slot_id_unlocked(key)
        if prev_id is not None and prev_id != slot.slot_id:
            prev_slot = self._slots[prev_id]
            if prev_slot.key == key:
                prev_slot.key = None
        slot.key = key
        slot.phase = _SlotPhase.READY
        self._group_slot_maps[group_ord][expert_id] = slot.slot_id
        self._all_resident_tables.pop(group_ord, None)
        if admit_resident:
            self._resident[key] = slot.slot_id
            self._resident.move_to_end(key)
        else:
            self._resident.pop(key, None)

    def _is_transient_unlocked(self, slot: _SlotState) -> bool:
        return (
            slot.phase is _SlotPhase.READY
            and slot.key is not None
            and self._resident.get(slot.key) != slot.slot_id
        )

    def register_group(
        self,
        group_id: Hashable,
        experts: Iterable[Mapping[str, HostSource]],
    ) -> None:
        """Register an immutable sequence of frozen host tensors or :class:`FileBackedTensor`s."""
        with self._lock:
            self._require_open_unlocked()
            if group_id in self._groups:
                raise ValueError(f"Group {group_id!r} is already registered.")
        captured = tuple(
            _validate_and_capture_expert(self._schema, item, expert_idx=idx)
            for idx, item in enumerate(experts)
        )
        if not captured:
            raise ValueError("register_group() requires at least one expert.")
        with self._lock:
            self._require_open_unlocked()
            if group_id in self._groups:
                raise ValueError(f"Group {group_id!r} is already registered.")
            group_ord = self._next_group_ord
            self._next_group_ord += 1
            self._groups[group_id] = (group_ord, captured)
            self._group_slot_maps[group_ord] = {}
            self._total_registered_experts += len(captured)

    @contextlib.contextmanager
    def no_record_stats(self) -> Iterator[None]:
        """Temporarily suppress W-TinyLFU / LRU residency updates (re-entrant)."""
        with self._lock:
            self._require_open_unlocked()
            self._suppress_stats_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._suppress_stats_depth = max(0, self._suppress_stats_depth - 1)

    def commit_accepted(self, keys: Iterable[tuple[Hashable, int]]) -> None:
        """Atomically credit W-TinyLFU / LRU for accepted ``(group_id, expert_id)`` keys."""
        key_list = list(keys)
        resolved: list[tuple[int, int]] = []
        with self._lock:
            self._require_open_unlocked()
            for group_id, expert_id in key_list:
                resolved.append(self._resolve_expert_key_unlocked(group_id, expert_id))
            for key in resolved:
                freq = self._sketch.increment(*key)
                if key in self._resident:
                    self._resident.move_to_end(key)
                else:
                    slot_id = self._lookup_slot_id_unlocked(key)
                    if slot_id is not None and freq >= 2:
                        self._promote_transient_unlocked(key, slot_id)

    def _resolve_expert_key_unlocked(self, group_id: Hashable, expert_id: int) -> tuple[int, int]:
        info = self._groups.get(group_id)
        if info is None:
            raise KeyError(f"Unknown expert group {group_id!r}.")
        if isinstance(expert_id, bool) or not isinstance(expert_id, int):
            raise TypeError(f"expert_id must be an int; got {expert_id!r}.")
        group_ord, entries = info
        if expert_id < 0 or expert_id >= len(entries):
            raise IndexError(
                f"expert_id {expert_id} out of range [0, {len(entries)}) for group {group_id!r}."
            )
        return group_ord, expert_id

    def _promote_transient_unlocked(self, key: tuple[int, int], slot_id: int) -> None:
        slot = self._slots[slot_id]
        if slot.key != key or not self._is_transient_unlocked(slot):
            return
        self._resident[key] = slot_id
        self._resident.move_to_end(key)

    def _reap_completed_pin_leases(self) -> None:
        to_close: list[PinLease] = []
        with self._lock:
            copy_stream = (
                None
                if self._transfer_context is None
                else self._transfer_context.copy_stream
            )
            while self._pending_pin_leases:
                event, _lease = self._pending_pin_leases[0]
                ready = (
                    copy_stream is not None and copy_stream.query()
                    if event is None
                    else event.query()
                )
                if not ready:
                    break
                self._pending_pin_leases.popleft()
                to_close.append(_lease)
        first_err: BaseException | None = None
        for lease in to_close:
            try:
                lease.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _reap_pending_wave_releases(self) -> None:
        self._wave_releases.reap(lambda: self._closed or self._closing or self._resizing)

    def stats(self) -> ExpertPoolStats:
        """Return a snapshot of slot usage, hit/miss, eviction, and wave statistics.

        On CUDA, reaps any finished :class:`PinLease` instances and retries any
        deferred :class:`StreamLease` releases before reporting.
        """
        if self._device.type == "cuda":
            self._reap_pending_wave_releases()
            self._reap_completed_pin_leases()
        with self._lock:
            transient_slots = sum(1 for s in self._slots if self._is_transient_unlocked(s))
            return ExpertPoolStats(
                max_slots=self._max_slots,
                resident_experts=len(self._resident),
                transient_slots=transient_slots,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                waves_executed=self._waves_executed,
                fast_path_waves=self._fast_path_waves,
            )

    def _ensure_copy_stream(self) -> torch.cuda.Stream:
        assert self._transfer_context is not None
        return self._transfer_context.ensure_stream()

    def _pick_resident_victim_unlocked(self) -> tuple[tuple[int, int], _SlotState, int] | None:
        best: tuple[int, tuple[int, int], _SlotState] | None = None
        for v_key, v_slot_id in self._resident.items():
            slot = self._slots[v_slot_id]
            if slot.active_readers > 0 or slot.phase is not _SlotPhase.READY:
                continue
            v_freq = self._sketch.estimate(*v_key)
            if best is None or v_freq < best[0]:
                best = (v_freq, v_key, slot)
                if v_freq == 0:
                    break
        if best is None:
            return None
        return best[1], best[2], best[0]

    def _find_reusable_slot_unlocked(self, *, want_transient: bool) -> _SlotState | None:
        for slot in self._slots:
            if slot.active_readers > 0:
                continue
            matches = (
                self._is_transient_unlocked(slot)
                if want_transient
                else slot.phase is _SlotPhase.EMPTY
            )
            if matches:
                return slot
        return None

    def _claim_transient_for_miss_unlocked(
        self,
        key: tuple[int, int],
        *,
        bypass: bool,
    ) -> tuple[_SlotState, bool] | None:
        trans = self._find_reusable_slot_unlocked(want_transient=True)
        if trans is None:
            return None
        self._unbind_slot_unlocked(trans, count_eviction=False, next_phase=_SlotPhase.STAGING)
        if bypass or not self._resident:
            return trans, not bypass
        min_res_freq = min(self._sketch.estimate(*res_key) for res_key in self._resident)
        return trans, (self._sketch.estimate(*key) >= min_res_freq)

    def _claim_free_or_transient_unlocked(
        self,
        key: tuple[int, int],
        *,
        bypass: bool,
    ) -> tuple[_SlotState, bool] | None:
        # Bypass reuses existing transient slots first so prefill sweeps stay
        # bounded to their transient window; decode grows into EMPTY slots first.
        if bypass:
            claimed = self._claim_transient_for_miss_unlocked(key, bypass=True)
            if claimed is not None:
                return claimed
            empty = self._find_reusable_slot_unlocked(want_transient=False)
            if empty is not None:
                empty.phase = _SlotPhase.STAGING
                return empty, False
            return None
        empty = self._find_reusable_slot_unlocked(want_transient=False)
        if empty is not None:
            empty.phase = _SlotPhase.STAGING
            return empty, True
        return self._claim_transient_for_miss_unlocked(key, bypass=False)

    def _obtain_slot_for_miss(
        self,
        key: tuple[int, int],
        *,
        bypass: bool,
        can_evict_resident: bool,
        force_resident_evict: bool,
    ) -> tuple[_SlotState, bool] | None:
        with self._lock:
            self._require_open_unlocked()
            claimed = self._claim_free_or_transient_unlocked(key, bypass=bypass)
            if claimed is not None:
                return claimed
            if not can_evict_resident:
                return None
            victim = self._pick_resident_victim_unlocked()
            if victim is None:
                return None
            _v_key, v_slot, v_freq = victim
            admit = (not bypass) and (self._sketch.estimate(*key) >= v_freq)
            if not force_resident_evict and not admit:
                return None
            self._unbind_slot_unlocked(
                v_slot, count_eviction=True, next_phase=_SlotPhase.STAGING
            )
            return v_slot, admit

    def _copy_entry_fields(
        self,
        slot_id: int,
        entry: _ExpertHostEntry,
        *,
        non_blocking: bool,
    ) -> None:
        views = self._require_views()
        for field_name, src, variable_bytes in entry.fields:
            dst = views[field_name][slot_id]
            if variable_bytes:
                dst = dst[: src.nbytes]
            self._pin_manager.transfer(dst, src, non_blocking=non_blocking)

    def _stage_batch(self, batch: Sequence[_PreparedMiss], *, bypass: bool) -> None:
        stage_items = [item for item in batch if item.needs_stage]
        if not stage_items:
            return
        if self._device.type != "cuda":
            for item in stage_items:
                self._copy_entry_fields(item.slot.slot_id, item.entry, non_blocking=False)
            return

        self._reap_completed_pin_leases()
        host_tensors = [t for item in stage_items for t in item.entry.all_host_tensors]
        copy_stream = self._ensure_copy_stream()
        pin_lease = self._pin_manager.acquire(host_tensors, pin=not bypass)
        try:
            for item in stage_items:
                assert item.slot.lease is not None
                slot_id = item.slot.slot_id
                entry = item.entry
                with item.slot.lease_lock:
                    item.slot.lease.stage_with(
                        lambda sid=slot_id, ent=entry: self._copy_entry_fields(
                            sid, ent, non_blocking=True
                        ),
                        copy_stream,
                    )
            batch_event = _record_event(copy_stream)
            with self._lock:
                self._pending_pin_leases.append((batch_event, pin_lease))
        except BaseException as exc:
            self._finalize_pin_lease_on_error(copy_stream, pin_lease, exc)

    def _finalize_pin_lease_on_error(
        self,
        copy_stream: torch.cuda.Stream,
        pin_lease: PinLease,
        exc: BaseException,
    ) -> None:
        completed, sync_err = _run_until_complete(copy_stream.synchronize)
        if completed:
            pin_lease.close()
        else:
            with self._lock:
                self._pending_pin_leases.append((None, pin_lease))
        if sync_err is not None and not isinstance(sync_err, Exception):
            raise sync_err from exc
        raise exc

    def _commit_one_staged_item_unlocked(
        self,
        item: _PreparedMiss,
        *,
        wave_lease: _WaveLease | None,
    ) -> tuple[int, int]:
        slot = item.slot
        if not item.needs_stage:
            if wave_lease is not None:
                wave_lease.adopt_unlocked(slot)
            else:
                slot.active_readers = max(0, slot.active_readers - 1)
            item.handled = True
            return item.key[1], slot.slot_id
        existing_id = self._lookup_slot_id_unlocked(item.key)
        existing = None if existing_id is None else self._slots[existing_id]
        if (
            existing is not None
            and existing.slot_id != slot.slot_id
            and existing.phase is _SlotPhase.READY
            and existing.key == item.key
        ):
            slot.key = None
            slot.phase = _SlotPhase.EMPTY
            chosen = existing
        else:
            self._bind_slot_unlocked(slot, item.key, admit_resident=item.admit_resident)
            chosen = slot
        if wave_lease is not None:
            wave_lease.add_unlocked(chosen)
        item.handled = True
        return item.key[1], chosen.slot_id

    def _commit_staged_batch_unlocked(
        self,
        batch: list[_PreparedMiss],
        *,
        wave_lease: _WaveLease | None,
    ) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        try:
            for item in batch:
                if not item.handled:
                    pairs.append(
                        self._commit_one_staged_item_unlocked(item, wave_lease=wave_lease)
                    )
            return pairs
        finally:
            for item in batch:
                if item.handled:
                    continue
                item.handled = True
                if item.needs_stage:
                    if item.slot.phase is _SlotPhase.STAGING:
                        item.slot.key = None
                        item.slot.phase = _SlotPhase.EMPTY
                else:
                    item.slot.active_readers = max(0, item.slot.active_readers - 1)
            batch.clear()

    def _rollback_claimed_batch(self, items: Sequence[_PreparedMiss]) -> None:
        if not items:
            return
        with self._lock:
            for item in items:
                if item.needs_stage:
                    if item.slot.phase is _SlotPhase.STAGING:
                        item.slot.key = None
                        item.slot.phase = _SlotPhase.EMPTY
                else:
                    item.slot.active_readers = max(0, item.slot.active_readers - 1)

    def _build_wave_object(
        self,
        *,
        index: int,
        group_id: Hashable,
        num_experts: int,
        expert_slot_pairs: Sequence[tuple[int, int]],
        is_hit_wave: bool,
        full_table: torch.Tensor | None = None,
    ) -> ExpertWave:
        views = self._require_views()
        if full_table is None:
            mapping = [-1] * num_experts
            for eid, sid in expert_slot_pairs:
                mapping[eid] = sid
            expert_to_slot = _make_device_int_table(mapping, device=self._device)
        else:
            expert_to_slot = full_table
        return ExpertWave(
            index=index,
            group_id=group_id,
            expert_ids=tuple(eid for eid, _sid in expert_slot_pairs),
            expert_to_slot=expert_to_slot,
            active_slots_hint=len(expert_slot_pairs),
            is_hit_wave=is_hit_wave,
            views=views,
        )

    def _prepare_miss_batch(
        self,
        req: _MissRequest,
        remaining_misses: deque[int],
        out_batch: list[_PreparedMiss],
        *,
        wave_cap: int,
        require_at_least_one: bool,
        allow_evict_resident: bool,
        hold_existing_ready: bool = True,
    ) -> None:
        claiming: list[_PreparedMiss] = []
        claimed_eids: list[int] = []
        try:
            while remaining_misses and len(claiming) < wave_cap:
                eid = remaining_misses[0]
                key = (req.group_ord, eid)
                matched, held_slot = self._try_claim_existing_ready(
                    key,
                    hold_reader=hold_existing_ready,
                    record_stats=req.record_stats,
                    recorded_eids=req.recorded_eids,
                )
                if matched:
                    remaining_misses.popleft()
                    if held_slot is not None:
                        claimed_eids.append(eid)
                        claiming.append(
                            _PreparedMiss(
                                slot=held_slot,
                                key=key,
                                entry=req.entries[eid],
                                admit_resident=not req.bypass,
                                needs_stage=False,
                            )
                        )
                    continue
                if req.record_stats and (
                    req.recorded_eids is None or eid not in req.recorded_eids
                ):
                    with self._lock:
                        self._sketch.increment(req.group_ord, eid)
                    if req.recorded_eids is not None:
                        req.recorded_eids.add(eid)
                got = self._obtain_slot_for_miss(
                    key,
                    bypass=req.bypass,
                    can_evict_resident=allow_evict_resident,
                    force_resident_evict=allow_evict_resident
                    and require_at_least_one
                    and (req.bypass or not claiming),
                )
                if got is None:
                    if not require_at_least_one and not hold_existing_ready:
                        # Non-blocking prefetch: skip un-admitted cold expert and inspect rest.
                        remaining_misses.popleft()
                        continue
                    if not claiming and require_at_least_one:
                        raise RuntimeError(
                            f"No unleased expert slot available for miss {(req.group_id, eid)}."
                        )
                    break
                slot, admit = got
                remaining_misses.popleft()
                claimed_eids.append(eid)
                claiming.append(
                    _PreparedMiss(
                        slot=slot, key=key, entry=req.entries[eid], admit_resident=admit
                    )
                )
            self._stage_batch(claiming, bypass=req.bypass)
            out_batch.extend(claiming)
        except BaseException:
            self._rollback_claimed_batch(claiming)
            for eid in reversed(claimed_eids):
                remaining_misses.appendleft(eid)
            raise

    def _try_claim_existing_ready(
        self,
        key: tuple[int, int],
        *,
        hold_reader: bool,
        record_stats: bool,
        recorded_eids: set[int] | None,
    ) -> tuple[bool, _SlotState | None]:
        with self._lock:
            self._require_open_unlocked()
            existing_id = self._lookup_slot_id_unlocked(key)
            existing = None if existing_id is None else self._slots[existing_id]
            if existing is None or existing.phase is not _SlotPhase.READY or existing.key != key:
                return False, None
            if record_stats and (recorded_eids is None or key[1] not in recorded_eids):
                self._sketch.increment(*key)
                if recorded_eids is not None:
                    recorded_eids.add(key[1])
            if not hold_reader:
                return True, None
            existing.active_readers += 1
            return True, existing

    def _build_device_int_table(
        self, mapping: Sequence[int]
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        table = _make_device_int_table(mapping, device=self._device)
        if self._device.type == "cuda":
            return table, _record_event(torch.cuda.current_stream(self._device))
        return table, None

    def _snapshot_fast_path_unlocked(
        self,
        group_id: Hashable,
        *,
        effective_record: bool,
    ) -> (
        tuple[int, int, list[_SlotState], tuple[torch.Tensor, torch.cuda.Event | None] | None]
        | None
    ):
        group_ord, entries = self._groups[group_id]
        num_experts = len(entries)
        group_map = self._group_slot_maps[group_ord]
        if len(group_map) != num_experts:
            return None
        if effective_record and self._total_registered_experts > self._max_slots:
            return None
        slots = [self._slots[group_map[eid]] for eid in range(num_experts)]
        if any(
            s.phase is not _SlotPhase.READY or s.key != (group_ord, eid)
            for eid, s in enumerate(slots)
        ):
            return None
        return group_ord, num_experts, slots, self._all_resident_tables.get(group_ord)

    def _try_fast_path_wave(
        self,
        group_id: Hashable,
        wave_lease: _WaveLease,
        *,
        effective_record: bool,
    ) -> ExpertWave | None:
        with self._lock:
            self._require_open_unlocked()
            snap = self._snapshot_fast_path_unlocked(
                group_id, effective_record=effective_record
            )
            if snap is None:
                return None
            group_ord, num_experts, slots, table_entry = snap
            expected_ids = [s.slot_id for s in slots] if table_entry is None else None
            if table_entry is not None:
                self._activate_fast_path_slots_unlocked(
                    slots, wave_lease, effective_record=effective_record
                )

        if table_entry is None:
            assert expected_ids is not None
            built = self._build_device_int_table(expected_ids)
            with self._lock:
                self._require_open_unlocked()
                snap2 = self._snapshot_fast_path_unlocked(
                    group_id, effective_record=effective_record
                )
                if snap2 is None:
                    return None
                _, num_experts, slots, table_entry = snap2
                if [s.slot_id for s in slots] != expected_ids:
                    return None
                if table_entry is None:
                    self._all_resident_tables[group_ord] = built
                    table_entry = built
                self._activate_fast_path_slots_unlocked(
                    slots, wave_lease, effective_record=effective_record
                )

        assert table_entry is not None
        wave_lease.acquire()
        table, ready_event = table_entry
        if self._device.type == "cuda":
            cur_stream = torch.cuda.current_stream(self._device)
            if ready_event is not None:
                if ready_event.query():
                    with self._lock:
                        cached = self._all_resident_tables.get(group_ord)
                        if cached is not None and cached[0] is table:
                            self._all_resident_tables[group_ord] = (table, None)
                else:
                    cur_stream.wait_event(ready_event)
            table.record_stream(cur_stream)
        pairs = tuple((eid, slots[eid].slot_id) for eid in range(num_experts))
        return self._build_wave_object(
            index=0,
            group_id=group_id,
            num_experts=num_experts,
            expert_slot_pairs=pairs,
            is_hit_wave=True,
            full_table=table,
        )

    def _activate_fast_path_slots_unlocked(
        self,
        slots: Sequence[_SlotState],
        wave_lease: _WaveLease,
        *,
        effective_record: bool,
    ) -> None:
        for slot in slots:
            wave_lease.add_unlocked(slot)
            if effective_record and slot.key is not None:
                if slot.key in self._resident:
                    self._resident.move_to_end(slot.key)
                else:
                    self._promote_transient_unlocked(slot.key, slot.slot_id)

    def _resolve_active_ids(
        self,
        expert_ids: torch.Tensor | Sequence[int] | Iterable[int],
        *,
        num_experts: int,
    ) -> tuple[int, ...]:
        raw_values: Iterable[int]
        if isinstance(expert_ids, torch.Tensor):
            _validate_expert_id_tensor(expert_ids, pool_device=self._device)
            if expert_ids.numel() == 0:
                return ()
            raw_values = expert_ids.detach().reshape(-1).to("cpu").tolist()
        else:
            raw_values = expert_ids

        seen: dict[int, None] = {}
        for item in raw_values:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(f"expert_ids elements must be ints; got {item!r}.")
            if 0 <= item < num_experts:
                seen.setdefault(item, None)
        return tuple(seen.keys())

    def prefetch(
        self,
        group_id: Hashable,
        expert_ids: torch.Tensor | Sequence[int] | Iterable[int],
        *,
        bypass: bool = False,
    ) -> int:
        """Best-effort asynchronous prefetch of missing ``expert_ids`` into unleased slots.

        Never displaces hotter residents when ``bypass=False``.
        """
        if self._device.type == "cuda":
            self._reap_pending_wave_releases()
        with self._lock:
            self._require_open_unlocked()
            info = self._groups.get(group_id)
            if info is None:
                raise KeyError(f"Unknown expert group {group_id!r}.")
            group_ord, entries = info
        active_ids = self._resolve_active_ids(expert_ids, num_experts=len(entries))
        if not active_ids:
            return 0

        misses: deque[int] = deque()
        with self._lock:
            self._require_open_unlocked()
            for eid in active_ids:
                if self._lookup_slot_id_unlocked((group_ord, eid)) is None:
                    misses.append(eid)
        if not misses:
            return 0

        req = _MissRequest(
            group_id=group_id,
            group_ord=group_ord,
            entries=entries,
            bypass=bypass,
            record_stats=False,
        )
        staged: list[_PreparedMiss] = []
        loaded = 0
        try:
            self._prepare_miss_batch(
                req,
                misses,
                staged,
                wave_cap=len(misses),
                require_at_least_one=False,
                allow_evict_resident=not bypass,
                hold_existing_ready=False,
            )
        finally:
            if staged:
                with self._lock:
                    loaded = len(self._commit_staged_batch_unlocked(staged, wave_lease=None))
        return loaded

    @contextlib.contextmanager
    def waves(
        self,
        group_id: Hashable,
        expert_ids: torch.Tensor | Sequence[int] | Iterable[int],
        *,
        bypass: bool = False,
        record_stats: bool | None = None,
        max_wave_slots: int | None = None,
    ) -> Iterator[Iterator[ExpertWave]]:
        """Yield ready :class:`ExpertWave` batches overlapping misses behind active hits.

        Kernels reading a yielded wave must launch on the CUDA stream active when
        advancing the iterator, before requesting the next wave or exiting the
        context manager. Out-of-range integer expert IDs (``< 0`` or
        ``>= num_experts``) are ignored as routing sentinels.
        """
        resolved_wave_cap = _validate_optional_positive_int(
            max_wave_slots, name="max_wave_slots"
        )
        if self._device.type == "cuda":
            self._reap_pending_wave_releases()
        with self._lock:
            self._require_open_unlocked()
            info = self._groups.get(group_id)
            if info is None:
                raise KeyError(f"Unknown expert group {group_id!r}.")
            group_ord, entries = info
            effective_record = (
                (not bypass if record_stats is None else bool(record_stats))
                and self._suppress_stats_depth == 0
            )
        has_work, pre_resolved = self._preflight_wave_inputs(
            expert_ids, num_experts=len(entries)
        )
        if not has_work:
            yield iter(())
            return

        gen = self._run_waves_generator(
            group_id=group_id,
            group_ord=group_ord,
            entries=entries,
            expert_ids=expert_ids,
            pre_resolved=pre_resolved,
            bypass=bypass,
            effective_record=effective_record,
            max_wave_slots=resolved_wave_cap,
        )
        with self._lock:
            self._require_open_unlocked()
            self._active_wave_sessions += 1
        try:
            yield gen
        finally:
            try:
                try:
                    gen.close()
                finally:
                    if self._device.type == "cuda":
                        self._reap_pending_wave_releases()
                        self._reap_completed_pin_leases()
            finally:
                with self._lock:
                    self._active_wave_sessions = max(0, self._active_wave_sessions - 1)

    def _record_wave_executed(self, *, fast: bool = False) -> None:
        with self._lock:
            if fast:
                self._fast_path_waves += 1
            self._waves_executed += 1

    def _partition_hits_and_misses(
        self,
        group_ord: int,
        active_ids: tuple[int, ...],
        wave_lease: _WaveLease,
        *,
        effective_record: bool,
    ) -> tuple[list[tuple[int, int]], deque[int]]:
        hit_pairs: list[tuple[int, int]] = []
        miss_queue: deque[int] = deque()
        with self._lock:
            self._require_open_unlocked()
            for eid in active_ids:
                key = (group_ord, eid)
                slot_id = self._lookup_slot_id_unlocked(key)
                slot = None if slot_id is None else self._slots[slot_id]
                if slot is not None and slot.phase is _SlotPhase.READY and slot.key == key:
                    wave_lease.add_unlocked(slot)
                    hit_pairs.append((eid, slot.slot_id))
                    self._hits += 1
                    if effective_record:
                        freq = self._sketch.increment(*key)
                        if key in self._resident:
                            self._resident.move_to_end(key)
                        elif freq >= 2:
                            self._promote_transient_unlocked(key, slot.slot_id)
                else:
                    miss_queue.append(eid)
                    self._misses += 1
        return hit_pairs, miss_queue

    def _resolve_miss_wave_cap(
        self,
        miss_count: int,
        *,
        bypass: bool,
        max_wave_slots: int | None,
    ) -> int:
        if max_wave_slots is not None:
            return max_wave_slots
        if bypass:
            return self._default_bypass_wave_slots or max(
                1, min(miss_count, max(1, self._max_slots // 4))
            )
        return max(1, miss_count)

    def _preflight_wave_inputs(
        self,
        expert_ids: torch.Tensor | Sequence[int] | Iterable[int],
        *,
        num_experts: int,
    ) -> tuple[bool, tuple[int, ...] | None]:
        if isinstance(expert_ids, torch.Tensor):
            _validate_expert_id_tensor(expert_ids, pool_device=self._device)
            return (expert_ids.numel() > 0), None
        resolved = self._resolve_active_ids(expert_ids, num_experts=num_experts)
        return bool(resolved), resolved

    def _run_waves_generator(
        self,
        *,
        group_id: Hashable,
        group_ord: int,
        entries: tuple[_ExpertHostEntry, ...],
        expert_ids: torch.Tensor | Sequence[int] | Iterable[int],
        pre_resolved: tuple[int, ...] | None,
        bypass: bool,
        effective_record: bool,
        max_wave_slots: int | None,
    ) -> Generator[ExpertWave]:
        held_lease = self._wave_releases.new_lease()
        staged_batch: list[_PreparedMiss] = []
        try:
            fast_wave = self._try_fast_path_wave(
                group_id, held_lease, effective_record=effective_record
            )
            if fast_wave is not None:
                self._record_wave_executed(fast=True)
                yield fast_wave
                held_lease.release()
                return

            active_ids = (
                pre_resolved
                if pre_resolved is not None
                else self._resolve_active_ids(expert_ids, num_experts=len(entries))
            )
            if not active_ids:
                return

            num_experts = len(entries)
            hit_pairs, miss_queue = self._partition_hits_and_misses(
                group_ord, active_ids, held_lease, effective_record=effective_record
            )
            wave_idx = 0
            miss_req = _MissRequest(
                group_id=group_id,
                group_ord=group_ord,
                entries=entries,
                bypass=bypass,
                record_stats=effective_record,
                recorded_eids=set(),
            )
            wave_cap = self._resolve_miss_wave_cap(
                len(miss_queue), bypass=bypass, max_wave_slots=max_wave_slots
            )

            if hit_pairs:
                held_lease.acquire()
                if miss_queue:
                    self._prepare_miss_batch(
                        miss_req,
                        miss_queue,
                        staged_batch,
                        wave_cap=wave_cap,
                        require_at_least_one=False,
                        allow_evict_resident=False,
                    )
                hit_wave = self._build_wave_object(
                    index=wave_idx,
                    group_id=group_id,
                    num_experts=num_experts,
                    expert_slot_pairs=hit_pairs,
                    is_hit_wave=True,
                )
                self._record_wave_executed()
                yield hit_wave
                held_lease.release()
                wave_idx += 1

            while staged_batch or miss_queue:
                if not staged_batch:
                    self._prepare_miss_batch(
                        miss_req,
                        miss_queue,
                        staged_batch,
                        wave_cap=wave_cap,
                        require_at_least_one=True,
                        allow_evict_resident=True,
                    )
                with self._lock:
                    pairs = self._commit_staged_batch_unlocked(
                        staged_batch, wave_lease=held_lease
                    )
                held_lease.acquire()
                if miss_queue:
                    self._prepare_miss_batch(
                        miss_req,
                        miss_queue,
                        staged_batch,
                        wave_cap=wave_cap,
                        require_at_least_one=False,
                        allow_evict_resident=False,
                    )
                wave_obj = self._build_wave_object(
                    index=wave_idx,
                    group_id=group_id,
                    num_experts=num_experts,
                    expert_slot_pairs=pairs,
                    is_hit_wave=False,
                )
                self._record_wave_executed()
                yield wave_obj
                held_lease.release()
                wave_idx += 1
        finally:
            try:
                held_lease.release()
            finally:
                held_lease.handoff_to_pool()
                if staged_batch:
                    with self._lock:
                        self._commit_staged_batch_unlocked(staged_batch, wave_lease=None)

    def _has_active_work_unlocked(self) -> bool:
        pending_counts = self._wave_releases.pending_counts_unlocked()
        return (
            self._active_wave_sessions > 0
            or self._wave_releases.inflight_reaps > 0
            or any(
                s.active_readers > pending_counts.get(s.slot_id, 0)
                or s.phase is _SlotPhase.STAGING
                for s in self._slots
            )
        )

    def _select_retained_residents_unlocked(
        self, new_max_slots: int
    ) -> tuple[list[tuple[tuple[int, int], int]], int]:
        ranked = [
            (self._sketch.estimate(*key), lru_idx, key, slot_id)
            for lru_idx, (key, slot_id) in enumerate(self._resident.items())
            if self._slots[slot_id].phase is _SlotPhase.READY
            and self._slots[slot_id].key == key
        ]
        if len(ranked) > new_max_slots:
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
            evicted_count = len(ranked) - new_max_slots
            kept_ranked = sorted(ranked[:new_max_slots], key=lambda item: item[1])
        else:
            evicted_count = 0
            kept_ranked = ranked
        return [(key, src_id) for _freq, _lru, key, src_id in kept_ranked], evicted_count

    def _sync_resize_stream(self, cur_stream: torch.cuda.Stream) -> BaseException | None:
        try:
            ev = _record_event(cur_stream)
        except BaseException as rec_err:
            _, sync_err = _run_until_complete(cur_stream.synchronize)
            return _merge_error(rec_err, sync_err)
        _, sync_err = _run_until_complete(ev.synchronize)
        return sync_err

    def _copy_retained_slots(
        self,
        old_views: Mapping[str, torch.Tensor],
        new_views: Mapping[str, torch.Tensor],
        new_slots: Sequence[_SlotState],
        kept: Sequence[tuple[tuple[int, int], int]],
    ) -> None:
        if not kept:
            return
        is_cuda = self._device.type == "cuda"
        cur_stream = torch.cuda.current_stream(self._device) if is_cuda else None
        enqueued = False
        primary_err: BaseException | None = None
        sync_err: BaseException | None = None
        with torch.inference_mode(False):
            try:
                for dst_id, (_key, src_id) in enumerate(kept):

                    def _copy_one(d: int = dst_id, s: int = src_id) -> None:
                        nonlocal enqueued
                        for spec in self._schema.fields:
                            enqueued = True
                            new_views[spec.name][d].copy_(
                                old_views[spec.name][s],
                                non_blocking=is_cuda,
                            )

                    slot_lease = new_slots[dst_id].lease
                    if slot_lease is not None and cur_stream is not None:
                        slot_lease.stage_with(_copy_one, cur_stream)
                    else:
                        _copy_one()
            except BaseException as exc:
                primary_err = exc
            finally:
                if enqueued and cur_stream is not None:
                    sync_err = self._sync_resize_stream(cur_stream)
        merged = _merge_error(primary_err, sync_err)
        if merged is not None:
            if primary_err is not None and merged is not primary_err:
                raise merged from primary_err
            raise merged

    def _commit_resize_unlocked(
        self,
        new_views: MappingProxyType[str, torch.Tensor],
        new_slots: list[_SlotState],
        new_max_slots: int,
        kept: Sequence[tuple[tuple[int, int], int]],
        evicted_count: int,
    ) -> None:
        self._views = new_views
        self._slots = new_slots
        self._max_slots = new_max_slots
        self._resident.clear()
        for gmap in self._group_slot_maps.values():
            gmap.clear()
        self._all_resident_tables.clear()
        self._evictions += evicted_count
        self._sketch.set_max_slots(new_max_slots)
        for dst_id, (key, _src_id) in enumerate(kept):
            slot = new_slots[dst_id]
            slot.key = key
            slot.phase = _SlotPhase.READY
            self._resident[key] = dst_id
            self._group_slot_maps[key[0]][key[1]] = dst_id
        self._resizing = False

    def resize(self, new_max_slots: int) -> None:
        """Dynamically grow or shrink the pool's slot capacity outside active waves.

        Preserves resident experts across the resize (retaining the hottest
        ``new_max_slots`` resident experts when shrinking and dropping any
        transient slots). If allocating or copying the new buffers fails,
        existing slot buffers and cached resident experts remain intact.
        """
        resolved_max = _validate_positive_int(new_max_slots, name="new_max_slots")
        with self._lifecycle_lock:
            slots: list[_SlotState] = []
            pending_by_slot: dict[int, list[_PendingWaveRelease]] = {}
            pending_pins: deque[tuple[torch.cuda.Event | None, PinLease]] = deque()
            copy_stream: torch.cuda.Stream | None = None
            old_views: MappingProxyType[str, torch.Tensor] | None = None
            entered_resize = False

            try:
                with self._lock:
                    self._require_open_unlocked()
                    if self._has_active_work_unlocked():
                        raise RuntimeError(
                            "Cannot resize ExpertSlabPool while wave or staging work is active."
                        )
                    if resolved_max == self._max_slots:
                        return
                    self._resizing = True
                    entered_resize = True
                    slots = list(self._slots)
                    old_views = self._views
                    copy_stream = (
                        None
                        if self._transfer_context is None
                        else self._transfer_context.copy_stream
                    )
                    self._wave_releases.drain_by_slot_unlocked(out=pending_by_slot)
                    pending_pins.extend(self._pending_pin_leases)
                    self._pending_pin_leases.clear()

                self._wave_releases.synchronize_slots(
                    slots, pending_by_slot, preserve_staged=True
                )
                _synchronize_pending_leases(pending_pins, copy_stream)

                new_views = _alloc_field_buffers(self._schema, resolved_max, self._device)
                new_slots = [self._make_slot_state(i) for i in range(resolved_max)]
                with self._lock:
                    kept, evicted_count = self._select_retained_residents_unlocked(resolved_max)

                assert old_views is not None
                self._copy_retained_slots(old_views, new_views, new_slots, kept)

                with self._lock:
                    self._commit_resize_unlocked(
                        new_views, new_slots, resolved_max, kept, evicted_count
                    )
                    entered_resize = False
            except BaseException:
                if entered_resize:
                    with self._lock:
                        self._wave_releases.restore_unlocked(pending_by_slot)
                        while pending_pins:
                            item = pending_pins.pop()
                            if not any(
                                existing is item for existing in self._pending_pin_leases
                            ):
                                self._pending_pin_leases.appendleft(item)
                        self._resizing = False
                raise

    def _teardown_resources(self) -> BaseException | None:
        first_err: BaseException | None = None

        def _capture(fn: Callable[[], None]) -> None:
            nonlocal first_err
            try:
                fn()
            except BaseException as exc:
                first_err = _merge_error(first_err, exc)

        if self._transfer_context is not None:
            ctx = self._transfer_context

            def _release_ctx() -> None:
                if self._borrowed_transfer_context:
                    ctx._release_borrow()
                    self._borrowed_transfer_context = False
                elif self._owns_transfer_context:
                    ctx.close()
                    self._owns_transfer_context = False
                self._transfer_context = None

            _capture(_release_ctx)

        with self._lock:
            if first_err is None:
                self._views = None
                self._groups.clear()
                self._total_registered_experts = 0
                self._slots.clear()
                self._resident.clear()
                self._group_slot_maps.clear()
                self._all_resident_tables.clear()
                self._wave_releases.pending.clear()
                self._closing = False
                self._closed = True
        return first_err

    def close(self) -> None:
        """Synchronize pending CUDA/pin state and release all device buffers."""
        with self._lifecycle_lock:
            slots: list[_SlotState] = []
            pending_by_slot: dict[int, list[_PendingWaveRelease]] = {}
            pending: deque[tuple[torch.cuda.Event | None, PinLease]] = deque()
            copy_stream: torch.cuda.Stream | None = None
            entered_close = False
            try:
                with self._lock:
                    if self._closed:
                        return
                    if self._resizing or self._has_active_work_unlocked():
                        raise RuntimeError(
                            "Cannot close ExpertSlabPool while wave, staging, or resize work is active."
                        )
                    slots.extend(self._slots)
                    copy_stream = (
                        None
                        if self._transfer_context is None
                        else self._transfer_context.copy_stream
                    )
                    self._closing = True
                    entered_close = True
                    self._wave_releases.drain_by_slot_unlocked(out=pending_by_slot)
                    pending.extend(self._pending_pin_leases)
                    self._pending_pin_leases.clear()

                self._wave_releases.synchronize_slots(slots, pending_by_slot)
                _synchronize_pending_leases(pending, copy_stream)
            except BaseException:
                if entered_close:
                    # Keep _closing=True so half-reset READY slots cannot be re-entered; retryable via close().
                    with self._lock:
                        self._wave_releases.restore_unlocked(pending_by_slot)
                        while pending:
                            item = pending.pop()
                            if not any(
                                existing is item for existing in self._pending_pin_leases
                            ):
                                self._pending_pin_leases.appendleft(item)
                raise

            err = self._teardown_resources()
            if err is not None:
                raise err

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "ExpertPoolStats",
    "ExpertSlabPool",
    "ExpertWave",
    "FieldSpec",
    "SlotSchema",
]
