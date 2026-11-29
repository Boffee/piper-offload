"""Pre-pinned circular staging ring for CPU->GPU and Disk->GPU transfers."""

from __future__ import annotations

import mmap
import threading
import weakref
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Self, cast

import torch

from . import _host_memory as host_memory
from . import _transfer_priority as transfer_priority
from ._direct_io import AlignedSpan, DirectFileReader, FileSource, align_span
from ._host_memory import AlignedRegion
from ._host_region import (
    _align_down,
    _as_flat_uint8,
    _RegisteredRegion,
    _RegStatus,
    _storage_from_region,
    _validate_int,
)
from ._host_registration import HostRegistrationBackend, HostRegistrationError, RuntimeHostRegistration
from .file_tensor import FileSlice

DEFAULT_BOUNCE_SLOT_BYTES = 4 * 1024 * 1024
DEFAULT_BOUNCE_SLOTS = 4
DEFAULT_MIN_BOUNCE_BYTES = 256 * 1024


def _is_standard_strided(tensor: torch.Tensor) -> bool:
    return type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.layout is torch.strided


def _is_contiguous_destination_eligible(
    destination: torch.Tensor,
    *,
    device_type: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    nbytes: int,
    min_bytes: int = 1,
) -> bool:
    """Return whether ``destination`` matches contiguous buffered/bounce copy preconditions."""
    if (
        not _is_standard_strided(destination)
        or destination.requires_grad
        or destination.device.type != device_type
        or destination.shape != shape
        or destination.dtype is not dtype
        or not destination.is_contiguous()
        or destination.is_conj()
        or destination.is_neg()
    ):
        return False
    return nbytes > 0 and destination.nbytes == nbytes and nbytes >= min_bytes


def is_bounce_transfer_eligible(
    destination: torch.Tensor,
    source: torch.Tensor,
    *,
    min_bounce_bytes: int = 0,
) -> bool:
    """Return whether ``source -> destination`` satisfies bounce-ring CUDA copy preconditions."""
    if (
        not _is_standard_strided(source)
        or source.requires_grad
        or source.device.type != "cpu"
        or not source.is_contiguous()
        or source.is_conj()
        or source.is_neg()
    ):
        return False
    return _is_contiguous_destination_eligible(
        destination,
        device_type="cuda",
        shape=source.shape,
        dtype=source.dtype,
        nbytes=source.nbytes,
        min_bytes=min_bounce_bytes,
    )


class _RingState(Enum):
    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class _RingGeometry:
    slot_bytes: int
    num_slots: int
    pointer: int


@dataclass(slots=True)
class _BounceSlot:
    index: int
    offset: int
    size: int
    uint8_view: torch.Tensor
    event: torch.cuda.Event | None = None
    event_device_index: int | None = None
    event_pending: bool = False
    poisoned: bool = False


@dataclass(slots=True)
class _RingResources:
    backing: _RegisteredRegion | None = None
    storage: torch.UntypedStorage | None = None
    slots: list[_BounceSlot] | None = None
    free: deque[_BounceSlot] = field(default_factory=deque)
    poisoned: bool = False


def _finalize_ring_resources(res: _RingResources) -> None:
    res.free.clear()
    if res.slots:
        while res.slots:
            slot = res.slots.pop()
            if not res.poisoned and slot.event_pending and slot.event is not None:
                try:
                    slot.event.synchronize()
                except BaseException:
                    res.poisoned = True
            slot.event_pending = False
            slot.event = None
            slot.event_device_index = None
            del slot
    res.storage = None
    if res.backing is not None:
        res.backing.release_or_retain(keep_region=res.poisoned)
        res.backing = None


class PinnedBounceRing:
    """Fixed circular ring of pre-pinned staging slots for CPU->GPU and Disk->GPU streaming."""

    def __init__(
        self,
        *,
        slot_bytes: int = DEFAULT_BOUNCE_SLOT_BYTES,
        num_slots: int = DEFAULT_BOUNCE_SLOTS,
        min_bounce_bytes: int = DEFAULT_MIN_BOUNCE_BYTES,
        backend: HostRegistrationBackend | None = None,
        allocator: Callable[[int], AlignedRegion] | None = None,
    ) -> None:
        _validate_int(slot_bytes, "slot_bytes", minimum=1)
        if slot_bytes % mmap.PAGESIZE != 0:
            raise ValueError(f"slot_bytes must be a multiple of {mmap.PAGESIZE}, got {slot_bytes!r}.")
        _validate_int(num_slots, "num_slots", minimum=1)
        _validate_int(min_bounce_bytes, "min_bounce_bytes", minimum=0)

        self._requested_slot_bytes = slot_bytes
        self._requested_num_slots = num_slots
        self._min_bounce_bytes = min_bounce_bytes
        self._backend: HostRegistrationBackend = (
            RuntimeHostRegistration() if backend is None else backend
        )
        self._allocator: Callable[[int], AlignedRegion] = (
            host_memory.allocate_aligned_region if allocator is None else allocator
        )

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._state = _RingState.UNINITIALIZED
        self._permanently_disabled = False
        self._closing_requested = False
        self._closing_active = False
        self._geom: _RingGeometry | None = None
        self._res = _RingResources()
        self._finalizer: weakref.finalize[[_RingResources], Any] | None = None
        self._active_ops = 0
        self._checked_out = 0
        self._registration_failures = 0
        self._unregistration_failures = 0

    @property
    def is_initialized(self) -> bool:
        with self._lock:
            return self._state is _RingState.READY

    @property
    def is_disabled(self) -> bool:
        """Return whether registration was refused for this ring."""
        with self._lock:
            return self._permanently_disabled

    @property
    def is_usable(self) -> bool:
        """Return whether this ring is neither disabled, poisoned, nor closing/closed."""
        with self._lock:
            return (
                not self._permanently_disabled
                and not self._res.poisoned
                and not self._closing_requested
                and self._state not in (_RingState.CLOSING, _RingState.CLOSED)
            )

    @contextmanager
    def use(self) -> Generator[bool]:
        """Hold an active-transfer guard; yield ``False`` if closing, closed, poisoned, or disabled."""
        with self._lock:
            usable = not (
                self._permanently_disabled
                or self._res.poisoned
                or self._closing_requested
                or self._state in (_RingState.CLOSING, _RingState.CLOSED)
            )
            if usable:
                self._active_ops += 1
        if not usable:
            yield False
            return
        try:
            yield True
        finally:
            with self._lock:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._cv.notify_all()

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            if self._state not in (_RingState.READY, _RingState.CLOSING) or self._geom is None:
                return 0
            return self._geom.num_slots * self._geom.slot_bytes

    @property
    def slot_bytes(self) -> int:
        with self._lock:
            return self._geom.slot_bytes if self._geom is not None else self._requested_slot_bytes

    @property
    def num_slots(self) -> int:
        with self._lock:
            return self._geom.num_slots if self._geom is not None else self._requested_num_slots

    @property
    def registration_failures(self) -> int:
        with self._lock:
            return self._registration_failures

    @property
    def unregistration_failures(self) -> int:
        with self._lock:
            return self._unregistration_failures

    def _init_backing_off_lock(
        self,
    ) -> tuple[_RingGeometry, _RegisteredRegion, torch.UntypedStorage, list[_BounceSlot]] | None:
        eff_slots = self._requested_num_slots
        eff_slot_bytes = self._requested_slot_bytes
        total_bytes = eff_slots * eff_slot_bytes

        try:
            backing, status = _RegisteredRegion.allocate(
                total_bytes,
                allocator=self._allocator,
                pinned=True,
                backend=self._backend,
                context_label="pinned bounce ring",
            )
        except HostRegistrationError:
            with self._lock:
                self._registration_failures += 1
            raise
        if backing is None:
            with self._lock:
                if status in (_RegStatus.CAPACITY, _RegStatus.REFUSED):
                    self._registration_failures += 1
                if status is _RegStatus.REFUSED:
                    self._permanently_disabled = True
            return None

        storage: torch.UntypedStorage | None = None
        slots: list[_BounceSlot] = []
        try:
            with torch.inference_mode(False):
                storage = _storage_from_region(backing.region)
                slots = [
                    _BounceSlot(
                        index=idx,
                        offset=idx * eff_slot_bytes,
                        size=eff_slot_bytes,
                        uint8_view=torch.empty(0, dtype=torch.uint8, device="cpu").set_(
                            storage, idx * eff_slot_bytes, (eff_slot_bytes,), (1,)
                        ),
                    )
                    for idx in range(eff_slots)
                ]
            geom = _RingGeometry(slot_bytes=eff_slot_bytes, num_slots=eff_slots, pointer=backing.pointer)
            return geom, backing, storage, slots
        except BaseException:
            slots.clear()
            storage = None
            if not backing.release_or_retain() and backing.registered:
                with self._lock:
                    self._unregistration_failures += 1
            raise

    def _acquire_init_slot(self) -> tuple[bool, _RingGeometry | None]:
        while True:
            with self._lock:
                if (
                    self._state in (_RingState.CLOSING, _RingState.CLOSED)
                    or self._closing_requested
                    or self._permanently_disabled
                ):
                    return False, None
                if self._state is _RingState.READY:
                    return False, self._geom
                if self._state is _RingState.INITIALIZING:
                    self._cv.wait()
                    continue
                self._state = _RingState.INITIALIZING
                return True, None

    def _rollback_uncommitted_init(
        self,
        uncommitted_backing: _RegisteredRegion | None,
        fin: weakref.finalize[[_RingResources], Any] | None,
    ) -> None:
        if fin is not None:
            fin.detach()
        unreg_failed = False
        try:
            if (
                uncommitted_backing is not None
                and not uncommitted_backing.release_or_retain()
                and uncommitted_backing.registered
            ):
                unreg_failed = True
        finally:
            with self._lock:
                if unreg_failed:
                    self._unregistration_failures += 1
                if self._state is _RingState.INITIALIZING:
                    self._state = _RingState.UNINITIALIZED
                self._cv.notify_all()

    def _ensure_geometry(self) -> _RingGeometry | None:
        acquired, existing_geom = self._acquire_init_slot()
        if not acquired:
            return existing_geom

        committed = False
        built_res: tuple[_RingGeometry, _RegisteredRegion, torch.UntypedStorage, list[_BounceSlot]] | None = None
        uncommitted_backing: _RegisteredRegion | None = None
        storage: torch.UntypedStorage | None = None
        slots: list[_BounceSlot] | None = None
        free_deque: deque[_BounceSlot] | None = None
        fin: weakref.finalize[[_RingResources], Any] | None = None
        try:
            built_res = self._init_backing_off_lock()
            if built_res is None:
                return None
            geom, uncommitted_backing, storage, slots = built_res
            built_res = None
            free_deque = deque(slots)
            fin = weakref.finalize(self, _finalize_ring_resources, self._res)
            fin.atexit = False
            with self._lock:
                self._res.backing = uncommitted_backing
                self._res.storage = storage
                self._res.slots = slots
                self._res.free = free_deque
                self._geom = geom
                self._finalizer = fin
                self._state = _RingState.READY
                self._cv.notify_all()
                committed = True
                uncommitted_backing = None
                return geom
        finally:
            if not committed:
                if free_deque is not None:
                    free_deque.clear()
                    free_deque = None
                if slots is not None:
                    slots.clear()
                    slots = None
                storage = None
                built_res = None
                self._rollback_uncommitted_init(uncommitted_backing, fin)

    def _ensure_initialized(self) -> bool:
        return self._ensure_geometry() is not None

    def initialize(self) -> bool:
        """Eagerly allocate and register bounce slots.

        Return ``False`` on capacity, refusal, or OS allocation failure.
        """
        return self._ensure_initialized()

    def _checkout_slot(self, *, blocking: bool) -> _BounceSlot | None:
        with self._lock:
            while self._state is _RingState.READY and not self._res.free:
                if not blocking:
                    return None
                self._cv.wait()
            if self._state is not _RingState.READY:
                if not blocking:
                    return None
                raise RuntimeError("PinnedBounceRing is closing or closed.")
            slot = self._res.free.popleft()
            self._checked_out += 1
        try:
            if slot.event_pending and slot.event is not None:
                try:
                    slot.event.synchronize()
                except Exception:
                    slot.poisoned = True
                    raise
                slot.event_pending = False
            return slot
        except BaseException:
            self._checkin_slot(slot)
            raise

    def _checkin_slot(self, slot: _BounceSlot) -> None:
        with self._lock:
            self._checked_out -= 1
            if slot.poisoned:
                self._res.poisoned = True
                if self._state is _RingState.READY:
                    self._state = _RingState.CLOSING
            else:
                self._res.free.append(slot)
            self._cv.notify_all()

    def _copy_slot_to_cuda(
        self,
        slot: _BounceSlot,
        dst_slice: torch.Tensor,
        src_start: int,
        src_end: int,
        device: torch.device,
        target_stream: torch.cuda.Stream,
        *,
        sync_immediately: bool,
    ) -> None:
        copy_enqueued = False
        recorded_ok = False
        try:
            with torch.cuda.device(device), torch.cuda.stream(target_stream):
                dst_slice.copy_(slot.uint8_view[src_start:src_end], non_blocking=True)
                copy_enqueued = True
                if sync_immediately:
                    target_stream.synchronize()
                    recorded_ok = True
                else:
                    dev_index = (
                        device.index if device.index is not None else torch.cuda.current_device()
                    )
                    if slot.event is None or slot.event_device_index != dev_index:
                        slot.event = cast(torch.cuda.Event, torch.cuda.Event())
                        slot.event_device_index = dev_index
                    target_stream.record_event(slot.event)
                    slot.event_pending = True
                    recorded_ok = True
        except BaseException:
            if copy_enqueued and not recorded_ok:
                try:
                    target_stream.synchronize()
                except BaseException:
                    slot.poisoned = True
                    raise
            raise

    def copy_pageable_to_device(
        self,
        destination: torch.Tensor,
        source: torch.Tensor,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> bool:
        """Pipeline pageable CPU ``source`` through the bounce ring onto CUDA ``destination``."""
        if not is_bounce_transfer_eligible(
            destination, source, min_bounce_bytes=self._min_bounce_bytes
        ):
            return False
        if stream is not None and stream.device != destination.device:
            raise ValueError(
                f"CUDA stream device {stream.device} does not match destination device {destination.device}."
            )
        geom = self._ensure_geometry()
        if geom is None:
            return False

        nbytes = source.nbytes
        src_u8 = _as_flat_uint8(source)
        dst_u8 = _as_flat_uint8(destination)
        target_stream = torch.cuda.current_stream(destination.device) if stream is None else stream
        yield_chunk = transfer_priority.background_yield_chunk_bytes(destination.device)
        step = geom.slot_bytes if yield_chunk is None else min(geom.slot_bytes, yield_chunk)

        for pos in range(0, nbytes, step):
            chunk = min(step, nbytes - pos)
            if yield_chunk is not None:
                transfer_priority.wait_for_foreground_if_background(destination.device)
            slot = self._checkout_slot(blocking=True)
            assert slot is not None
            try:
                slot.uint8_view[:chunk].copy_(src_u8[pos : pos + chunk], non_blocking=False)
                self._copy_slot_to_cuda(
                    slot,
                    dst_u8[pos : pos + chunk],
                    0,
                    chunk,
                    destination.device,
                    target_stream,
                    sync_immediately=(yield_chunk is not None),
                )
            finally:
                self._checkin_slot(slot)
        return True

    @staticmethod
    def _build_file_chunks(
        source: FileSlice,
        view_offset_bytes: int,
        nbytes: int,
        max_slot_bytes: int,
        sector_size: int,
    ) -> list[tuple[int, int, AlignedSpan]]:
        max_slot_aligned = _align_down(max_slot_bytes, sector_size)
        chunks: list[tuple[int, int, AlignedSpan]] = []
        dst_pos = 0
        while dst_pos < nbytes:
            file_off = source.offset + view_offset_bytes + dst_pos
            aligned_start = (file_off // sector_size) * sector_size
            max_end = aligned_start + max_slot_aligned
            chunk_len = min(nbytes - dst_pos, max_end - file_off)
            span = align_span(file_off, chunk_len, sector_size=sector_size)
            chunks.append((dst_pos, chunk_len, span))
            dst_pos += chunk_len
        return chunks

    def _read_into_slot(
        self,
        slot: _BounceSlot,
        reader: DirectFileReader,
        file_obj: FileSource,
        span: AlignedSpan,
    ) -> int:
        region = self._res.backing.region if self._res.backing is not None else None
        if region is None:
            raise RuntimeError("PinnedBounceRing is closing or closed.")
        with memoryview(region)[slot.offset : slot.offset + slot.size] as slot_mv:
            return reader.read_aligned(
                file_obj,
                span.aligned_offset,
                span.aligned_length,
                span.head_pad + span.data_length,
                slot_mv,
            )

    def _validate_stream_request(
        self,
        destination: torch.Tensor,
        source: FileSlice,
        stream: torch.cuda.Stream | None,
        view_offset_bytes: int,
        view_nbytes: int | None,
    ) -> int:
        if not _is_standard_strided(destination) or destination.requires_grad:
            raise ValueError(
                "stream_file_slice_to_device requires a standard strided non-autograd tensor."
            )
        if destination.device.type != "cuda":
            raise ValueError(
                f"stream_file_slice_to_device requires a CUDA destination, got {destination.device}."
            )
        if stream is not None and stream.device != destination.device:
            raise ValueError(
                f"CUDA stream device {stream.device} does not match destination device {destination.device}."
            )
        if not destination.is_contiguous() or destination.is_conj() or destination.is_neg():
            raise ValueError("stream_file_slice_to_device requires a contiguous, non-conj/non-neg tensor.")
        _validate_int(view_offset_bytes, "view_offset_bytes", minimum=0)
        nbytes = source.length - view_offset_bytes if view_nbytes is None else view_nbytes
        if view_nbytes is not None:
            _validate_int(view_nbytes, "view_nbytes", minimum=0)
        if nbytes < 0 or view_offset_bytes + nbytes > source.length:
            raise ValueError(
                f"Requested byte span [{view_offset_bytes}, {view_offset_bytes + nbytes}) exceeds "
                f"FileSlice length {source.length}."
            )
        if nbytes != destination.nbytes:
            raise ValueError(
                f"Requested byte count {nbytes} does not match destination nbytes {destination.nbytes}."
            )
        return nbytes

    def _submit_prefetch_slot(
        self,
        reader: DirectFileReader,
        file_obj: FileSource,
        chunk: tuple[int, int, AlignedSpan],
        *,
        blocking: bool,
    ) -> tuple[int, int, AlignedSpan, _BounceSlot, Future[int]] | None:
        slot = self._checkout_slot(blocking=blocking)
        if slot is None:
            return None
        dst_pos, chunk_len, span = chunk
        try:
            future = reader._submit_task(
                lambda s=slot, r=reader, f=file_obj, sp=span: self._read_into_slot(s, r, f, sp)
            )
        except BaseException:
            self._checkin_slot(slot)
            raise
        return dst_pos, chunk_len, span, slot, future

    def _drain_and_checkin_slot(self, slot: _BounceSlot, future: Future[int]) -> BaseException | None:
        interrupt: BaseException | None = None
        try:
            future.cancel()
            while not future.done():
                try:
                    future.result()
                except Exception:
                    pass
                except BaseException as exc:
                    if interrupt is None:
                        interrupt = exc
        finally:
            self._checkin_slot(slot)
            del slot, future
        return interrupt

    def _fill_prefetch_window(
        self,
        inflight: deque[tuple[int, int, AlignedSpan, _BounceSlot, Future[int]]],
        chunks: list[tuple[int, int, AlignedSpan]],
        next_idx: int,
        limit: int,
        reader: DirectFileReader,
        file_obj: FileSource,
        *,
        allow_first_blocking: bool = False,
    ) -> int:
        while next_idx < len(chunks) and len(inflight) < limit:
            blocking = allow_first_blocking and len(inflight) == 0
            submitted = self._submit_prefetch_slot(
                reader, file_obj, chunks[next_idx], blocking=blocking
            )
            if submitted is None:
                break
            inflight.append(submitted)
            next_idx += 1
        return next_idx

    def _drain_inflight_queue(
        self,
        inflight: deque[tuple[int, int, AlignedSpan, _BounceSlot, Future[int]]],
        pending_interrupt: BaseException | None,
    ) -> BaseException | None:
        while inflight:
            _, _, _, pending_slot, pending_future = inflight.popleft()
            interrupt = self._drain_and_checkin_slot(pending_slot, pending_future)
            if interrupt is not None and pending_interrupt is None:
                pending_interrupt = interrupt
        return pending_interrupt

    def _run_pipelined_chunks(
        self,
        chunks: list[tuple[int, int, AlignedSpan]],
        dst_u8: torch.Tensor,
        source: FileSlice,
        reader: DirectFileReader,
        device: torch.device,
        target_stream: torch.cuda.Stream,
        prefetch_depth: int,
    ) -> None:
        inflight: deque[tuple[int, int, AlignedSpan, _BounceSlot, Future[int]]] = deque()
        next_idx = 0
        pending_interrupt: BaseException | None = None
        active_exc = False
        try:
            next_idx = self._fill_prefetch_window(
                inflight,
                chunks,
                next_idx,
                prefetch_depth + 1,
                reader,
                source.file,
                allow_first_blocking=True,
            )
            while inflight:
                dst_pos, chunk_len, span, slot, future = inflight.popleft()
                try:
                    future.result()
                    next_idx = self._fill_prefetch_window(
                        inflight, chunks, next_idx, prefetch_depth, reader, source.file
                    )
                    self._copy_slot_to_cuda(
                        slot,
                        dst_u8[dst_pos : dst_pos + chunk_len],
                        span.head_pad,
                        span.head_pad + span.data_length,
                        device,
                        target_stream,
                        sync_immediately=False,
                    )
                finally:
                    interrupt = self._drain_and_checkin_slot(slot, future)
                    del slot, future
                    if interrupt is not None and pending_interrupt is None:
                        pending_interrupt = interrupt

                if pending_interrupt is not None:
                    break
                if next_idx < len(chunks) and not inflight:
                    next_idx = self._fill_prefetch_window(
                        inflight, chunks, next_idx, 1, reader, source.file, allow_first_blocking=True
                    )
        except BaseException:
            active_exc = True
            raise
        finally:
            pending_interrupt = self._drain_inflight_queue(inflight, pending_interrupt)
            if not active_exc and pending_interrupt is not None:
                raise pending_interrupt

    def _run_serial_chunks(
        self,
        chunks: list[tuple[int, int, AlignedSpan]],
        dst_u8: torch.Tensor,
        source: FileSlice,
        reader: DirectFileReader,
        device: torch.device,
        target_stream: torch.cuda.Stream,
        *,
        yielding: bool,
    ) -> None:
        for dst_pos, chunk_len, span in chunks:
            if yielding:
                transfer_priority.wait_for_foreground_if_background(device)
            slot = self._checkout_slot(blocking=True)
            assert slot is not None
            try:
                self._read_into_slot(slot, reader, source.file, span)
                self._copy_slot_to_cuda(
                    slot,
                    dst_u8[dst_pos : dst_pos + chunk_len],
                    span.head_pad,
                    span.head_pad + span.data_length,
                    device,
                    target_stream,
                    sync_immediately=yielding,
                )
            finally:
                self._checkin_slot(slot)

    def stream_file_slice_to_device(
        self,
        destination: torch.Tensor,
        source: FileSlice,
        *,
        reader: DirectFileReader,
        stream: torch.cuda.Stream | None = None,
        view_offset_bytes: int = 0,
        view_nbytes: int | None = None,
    ) -> bool:
        """Stream checkpoint bytes from ``source`` to CUDA ``destination`` via the bounce ring."""
        nbytes = self._validate_stream_request(destination, source, stream, view_offset_bytes, view_nbytes)
        if nbytes == 0:
            return True
        geom = self._ensure_geometry()
        if geom is None:
            return False
        sector = reader.sector_size(source.file)
        if geom.slot_bytes < 2 * sector or (geom.pointer % sector) != 0 or (geom.slot_bytes % sector) != 0:
            return False

        yield_chunk = transfer_priority.background_yield_chunk_bytes(destination.device)
        max_chunk = geom.slot_bytes if yield_chunk is None else max(2 * sector, min(geom.slot_bytes, yield_chunk))
        chunks = self._build_file_chunks(source, view_offset_bytes, nbytes, max_chunk, sector)
        dst_u8 = _as_flat_uint8(destination)
        target_stream = torch.cuda.current_stream(destination.device) if stream is None else stream
        if yield_chunk is not None or len(chunks) == 1 or geom.num_slots < 2:
            self._run_serial_chunks(
                chunks,
                dst_u8,
                source,
                reader,
                destination.device,
                target_stream,
                yielding=(yield_chunk is not None),
            )
            return True

        prefetch_depth = min(2, geom.num_slots - 1)
        self._run_pipelined_chunks(
            chunks,
            dst_u8,
            source,
            reader,
            destination.device,
            target_stream,
            prefetch_depth,
        )
        return True

    @staticmethod
    def _sync_ring_slots(slots: list[_BounceSlot], *, poisoned: bool) -> BaseException | None:
        interrupt: BaseException | None = None
        for slot in slots:
            if slot.event_pending and slot.event is not None:
                if not poisoned:
                    while True:
                        try:
                            slot.event.synchronize()
                            break
                        except KeyboardInterrupt as exc:
                            if interrupt is None:
                                interrupt = exc
                slot.event_pending = False
            slot.event = None
            slot.event_device_index = None
        slots.clear()
        return interrupt

    def _teardown_ring_resources(
        self,
        slots: list[_BounceSlot],
        backing: _RegisteredRegion | None,
        *,
        poisoned: bool,
    ) -> None:
        interrupt = self._sync_ring_slots(slots, poisoned=poisoned)
        if poisoned and backing is not None:
            backing.release_or_retain(keep_region=True)
        backing_detached = False
        unreg_failed = False
        try:
            with self._lock:
                self._res.poisoned = poisoned
                if self._res.slots is not None:
                    self._res.slots.clear()
                    self._res.slots = None
                self._res.free.clear()
                self._res.storage = None
                self._res.backing = None
                self._geom = None
                self._state = _RingState.CLOSED
                finalizer, self._finalizer = self._finalizer, None
                if finalizer is not None:
                    finalizer.detach()
                self._cv.notify_all()
                backing_detached = True
        finally:
            if (
                not poisoned
                and backing is not None
                and backing_detached
                and not backing.release_or_retain(keep_region=False)
                and backing.registered
            ):
                unreg_failed = True
                with self._lock:
                    self._unregistration_failures += 1
        if interrupt is not None:
            raise interrupt
        if unreg_failed:
            raise RuntimeError("Could not unregister PinnedBounceRing; storage remains retained.")

    def close(self) -> None:
        """Wait for active transfers, sync events, unregister, and free the bounce ring."""
        with self._lock:
            while self._state is _RingState.INITIALIZING or self._closing_active:
                self._cv.wait()
            if self._state is _RingState.CLOSED:
                return
            self._closing_requested = True
            self._closing_active = True
            self._cv.notify_all()

        try:
            with self._lock:
                while self._active_ops > 0 or self._state is _RingState.INITIALIZING:
                    self._cv.wait()
                if self._state is _RingState.CLOSED:
                    return
                if self._state is _RingState.UNINITIALIZED:
                    self._state = _RingState.CLOSED
                    self._cv.notify_all()
                    return
                self._state = _RingState.CLOSING
                self._cv.notify_all()
                while self._checked_out > 0:
                    self._cv.wait()
                slots = list(self._res.slots or ())
                poisoned = self._res.poisoned
                backing = self._res.backing
            self._teardown_ring_resources(slots, backing, poisoned=poisoned)
        finally:
            with self._lock:
                self._closing_active = False
                self._cv.notify_all()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
