"""Budgeted host registrations, Tier 2a/2b slab arenas, Direct I/O, and bounce staging.

Use the process-wide ``host_pin_manager`` for application registrations. Its
default budgets are derived from physical RAM (and on Linux the tightest cgroup
memory limit), rounded down to whole OS pages: 70% pinned / 10% private
overflow on Linux, and 45% pinned / 30% private overflow on Windows WDDM. Set
``max_pinned_bytes`` to zero to disable registration or ``None`` to remove the
budget cap and register up to the CUDA/HIP runtime's capacity. Set
``max_private_bytes`` to independently bound Tier 2b private pageable overflow
slabs, ``0`` to disable overflow retention, or ``None`` for an unbounded
overflow pool. Total managed host memory is bounded by ``max_pinned_bytes +
max_private_bytes``. Construction and configuration perform no CUDA
initialization. Isolated ``PinManager`` instances can use an injected backend
for testing.

Every host transfer runs under a lease, so nothing is read or written while
it could be evicted, and only transfers that repeat ask the lease to pin:
streaming/budgeted unit offloading and the relay register their storage; a
one-shot resident upload leases it pageable.

Storage without checkpoint file provenance registers in place using whole
storage byte ranges (preserving alias shared pages and in-place mutation
for relay buffers). Storage that wraps a checkpoint :class:`FileTensor`
or records a mapped :func:`file_slice` is never pinned in place: file backing
stays unmodified while Tier 2a allocates an owned span inside a pre-pinned
``HostSlabArena`` filled via ``DirectFileReader`` (``O_DIRECT`` /
``FILE_FLAG_NO_BUFFERING`` with buffered fallback). Evicting an idle Tier 2a
copy under pin pressure demotes it to a Tier 2b private pageable
``HostSlabArena`` when ``max_private_bytes`` allows, and a later pinning
acquisition promotes it back in RAM without re-reading disk. Dropping the last
live owner retires the entry and releases empty slabs once active leases
close.

Transfers go through :func:`transfer_`, which reuses pre-resolved views on
open leases without acquiring the manager lock when pinned, or streams
Tier 2b / uncached checkpoint / pageable CUDA copies through a lazily
initialized fixed-geometry ``PinnedBounceRing`` when eligible (direct
``Disk -> Bounce Ring -> GPU`` leaves zero extra bytes in host RAM). An
asynchronous transfer of pinned storage outside a lease raises, while a
synchronous transfer completes cleanly.
"""

from __future__ import annotations

import contextlib
import io
import logging
import mmap
import threading
import weakref
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Self

import torch

from . import _host_memory as host_memory
from . import _transfer_priority as transfer_priority
from ._direct_io import (
    DEFAULT_COALESCE_THRESHOLD,
    DirectFileReader,
    DirectReadRequest,
    align_span,
)
from ._host_region import _align_up, _as_flat_uint8
from ._host_registration import (
    HostRegistrationBackend,
    HostRegistrationRefusedError,
    RuntimeHostRegistration,
)
from .checkpoint import file_slice
from .file_tensor import FileRef, FileSlice, FileTensor, _read_opened_exact, open_verified_file_ref
from .host_arena import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_MIN_BOUNCE_BYTES,
    DEFAULT_SLAB_BYTES,
    AllocFailure,
    ArenaAllocation,
    HostSlabArena,
    PinnedBounceRing,
    _is_contiguous_destination_eligible,
    is_bounce_transfer_eligible,
)

type HostSource = torch.Tensor | FileTensor
type _FileRangeKey = tuple[FileRef, int, int]
type _EntryKey = int | _FileRangeKey

logger = logging.getLogger(__name__)

_DEFAULT_PIN_BUDGET = host_memory.default_pin_budget()
_DEFAULT_PRIVATE_BUDGET = host_memory.default_private_budget()
_BUFFERED_FALLBACK_CHUNK_BYTES = 4 * 1024 * 1024
_BUFFERED_FALLBACK_MAX_INFLIGHT = 2


def _file_range_key(tensor: FileTensor) -> _FileRangeKey:
    return (tensor.file_ref, tensor.slice.offset, tensor.slice.length)


def _alloc_view_for_source(alloc: ArenaAllocation, source: HostSource) -> torch.Tensor:
    if isinstance(source, FileTensor):
        with torch.inference_mode(False):
            template = torch.empty(source.shape, dtype=source.dtype, device="meta")
        return alloc.tensor_view(template)
    return alloc.tensor_view(source)


def _drain_pending_staging(pending: deque[tuple[torch.cuda.Event, torch.Tensor]]) -> None:
    while pending:
        event, _staged = pending.popleft()
        event.synchronize()


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be >= 0")


def _validate_optional_non_negative_int(value: int | None, name: str) -> None:
    if value is not None:
        _validate_non_negative_int(value, name)


def _page_rounded(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


@dataclass(frozen=True, slots=True)
class PinStats:
    """Registration counts and host memory accounting across Tier 2a, Tier 2b, and bounce ring.

    ``pinned_bytes`` equals in-place pinned OS pages plus ``copy_bytes``
    (Tier 2a pinned slab reservation) plus ``bounce_bytes`` (active
    ``PinnedBounceRing`` reservation). ``private_copy_bytes`` counts Tier 2b
    private pageable slab reservations under the independent
    ``max_private_bytes`` budget.
    """

    max_pinned_bytes: int | None
    pinned_bytes: int
    registrations: int
    idle_registrations: int
    active_leases: int
    registration_failures: int
    unregistration_failures: int
    copy_bytes: int
    max_private_bytes: int | None
    private_copy_bytes: int
    bounce_bytes: int


@dataclass(slots=True, weakref_slot=True)
class _OwnerTracker:
    """Shared live-owner set and retirement bit across Tier 2a <-> Tier 2b moves."""

    owners: dict[int, weakref.ReferenceType[HostSource]] = field(default_factory=dict)
    retired: bool = False


@dataclass(eq=False)
class _Registration:
    key: _EntryKey
    size: int
    storage: torch.UntypedStorage | None
    copy: ArenaAllocation | None = None
    tracker: _OwnerTracker = field(default_factory=_OwnerTracker)
    leases: int = 0
    pin_leases: int = 0

    @property
    def pointer(self) -> int:
        assert isinstance(self.key, int)
        return self.key

    @property
    def owners(self) -> dict[int, weakref.ReferenceType[HostSource]]:
        return self.tracker.owners

    @property
    def retired(self) -> bool:
        return self.tracker.retired

    @retired.setter
    def retired(self, value: bool) -> None:
        self.tracker.retired = value

    @property
    def registered(self) -> int:
        """The pointer registered with the backend: the copy's, or the storage's own."""
        if self.copy is not None:
            return self.copy.pointer
        assert isinstance(self.key, int)
        return self.key


@dataclass(eq=False)
class _PrivateCopy:
    """Warm Tier 2b private pageable copy of a demoted checkpoint storage or file slice."""

    key: _EntryKey
    size: int
    storage: torch.UntypedStorage | None
    alloc: ArenaAllocation
    tracker: _OwnerTracker
    leases: int = 0

    @property
    def owners(self) -> dict[int, weakref.ReferenceType[HostSource]]:
        return self.tracker.owners

    @property
    def retired(self) -> bool:
        return self.tracker.retired


@dataclass(slots=True)
class _Request:
    size: int
    storage: torch.UntypedStorage | None
    source_slice: FileSlice | None
    tensors: list[HostSource]


@dataclass(slots=True)
class _Pageable:
    size: int
    leases: int = 0


@dataclass(slots=True)
class _Candidate:
    key: _EntryKey
    request: _Request
    size: int
    source: FileSlice | None
    sector: int = 0
    head_pad: int = 0
    aligned_size: int = 0
    use_direct_aligned: bool = False
    private_source: _PrivateCopy | None = None


@dataclass(slots=True)
class _PreparedCopy:
    key: _EntryKey
    request: _Request
    source: FileSlice
    alloc: ArenaAllocation
    head_pad: int
    use_direct_aligned: bool
    filled: bool = False
    promoted_tracker: _OwnerTracker | None = None
    error: str | None = None


@dataclass(slots=True)
class _ManagerResources:
    """GC-safe owner holding native resources without a back-reference to ``PinManager``."""

    reader: DirectFileReader
    tier2a: HostSlabArena
    tier2b: HostSlabArena
    bounce_ring: PinnedBounceRing | None = None
    pending_staging: deque[tuple[torch.cuda.Event, torch.Tensor]] = field(default_factory=deque)


def _finalize_manager_resources(res: _ManagerResources) -> None:
    with contextlib.suppress(Exception):
        _drain_pending_staging(res.pending_staging)
    with contextlib.suppress(Exception):
        res.reader.close()
    if res.bounce_ring is not None:
        with contextlib.suppress(Exception):
            res.bounce_ring.close()
        res.bounce_ring = None
    with contextlib.suppress(Exception):
        res.tier2b.close()
    with contextlib.suppress(Exception):
        res.tier2a.close()


class _SortedPointers:
    """Sorted set of unique storage start addresses with O(log N) neighbor queries and bounded buckets."""

    __slots__ = ("_buckets", "_maxes")
    _LOAD = 256

    def __init__(self) -> None:
        self._buckets: list[list[int]] = []
        self._maxes: list[int] = []

    def add(self, pointer: int) -> None:
        if not self._buckets:
            self._buckets.append([pointer])
            self._maxes.append(pointer)
            return
        bucket_idx = bisect_left(self._maxes, pointer)
        if bucket_idx == len(self._buckets):
            bucket_idx -= 1
            bucket = self._buckets[bucket_idx]
            bucket.append(pointer)
            self._maxes[bucket_idx] = pointer
        else:
            bucket = self._buckets[bucket_idx]
            pos = bisect_left(bucket, pointer)
            if pos < len(bucket) and bucket[pos] == pointer:
                return
            bucket.insert(pos, pointer)
        if len(bucket) > self._LOAD * 2:
            mid = len(bucket) // 2
            right = bucket[mid:]
            del bucket[mid:]
            self._maxes[bucket_idx] = bucket[-1]
            self._buckets.insert(bucket_idx + 1, right)
            self._maxes.insert(bucket_idx + 1, right[-1])

    def remove(self, pointer: int) -> None:
        if not self._buckets:
            raise KeyError(pointer)
        bucket_idx = bisect_left(self._maxes, pointer)
        if bucket_idx == len(self._buckets):
            raise KeyError(pointer)
        bucket = self._buckets[bucket_idx]
        pos = bisect_left(bucket, pointer)
        if pos == len(bucket) or bucket[pos] != pointer:
            raise KeyError(pointer)
        bucket.pop(pos)
        if not bucket:
            del self._buckets[bucket_idx]
            del self._maxes[bucket_idx]
            return
        self._maxes[bucket_idx] = bucket[-1]
        if len(bucket) < self._LOAD // 2 and len(self._buckets) > 1:
            if bucket_idx + 1 < len(self._buckets) and len(bucket) + len(self._buckets[bucket_idx + 1]) <= self._LOAD:
                right = self._buckets.pop(bucket_idx + 1)
                del self._maxes[bucket_idx + 1]
                bucket.extend(right)
                self._maxes[bucket_idx] = bucket[-1]
            elif bucket_idx > 0 and len(self._buckets[bucket_idx - 1]) + len(bucket) <= self._LOAD:
                left = self._buckets[bucket_idx - 1]
                left.extend(bucket)
                del self._buckets[bucket_idx]
                del self._maxes[bucket_idx]
                self._maxes[bucket_idx - 1] = left[-1]

    def neighbors(self, pointer: int) -> tuple[int, ...]:
        if not self._buckets:
            return ()
        bucket_idx = bisect_left(self._maxes, pointer)
        if bucket_idx == len(self._buckets):
            return (self._maxes[-1],)
        bucket = self._buckets[bucket_idx]
        pos = bisect_left(bucket, pointer)
        current = bucket[pos]
        if pos > 0:
            return (bucket[pos - 1], current)
        if bucket_idx > 0:
            return (self._maxes[bucket_idx - 1], current)
        return (current,)


@dataclass(slots=True)
class _LeaseState:
    registrations: deque[_Registration]
    private_copies: deque[_PrivateCopy]
    pageable: deque[_EntryKey]
    tensors: tuple[HostSource, ...]
    view_ids: deque[int]
    retired_registrations: deque[_Registration] = field(default_factory=deque)


class PinLease:
    """Hold storage, pinned or pageable, until closed.

    ``registered_bytes`` and ``pageable_bytes`` count unique requested storage
    bytes, without page rounding. The holder must keep the lease open until no
    asynchronous operation can read or write its host tensors. CUDA ordering
    belongs to the runtime that enqueues those operations; the pin manager
    does not synchronize accelerator streams. Dropping the lease closes it, so
    whoever runs asynchronous work must retain it through completion.
    """

    def __init__(
        self,
        manager: PinManager,
        key: int,
        registered_bytes: int,
        pageable_bytes: int,
    ) -> None:
        self.registered_bytes = registered_bytes
        self.pageable_bytes = pageable_bytes
        self._manager: PinManager | None = manager
        self._key = key
        self._closed = False
        self._finalizer = weakref.finalize(self, manager._close_lease, key)
        self._finalizer.atexit = False

    @property
    def closed(self) -> bool:
        return self._closed or not self._finalizer.alive

    def close(self) -> None:
        """Close the lease, releasing what it holds; idempotent and retry-safe."""
        if self._closed:
            return
        manager = self._manager
        if manager is not None:
            manager._close_lease(self._key)
        self._closed = True
        self._finalizer.detach()
        self._manager = None

    def __enter__(self) -> Self:
        if self.closed:
            raise RuntimeError("Pin lease is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class TransferLease:
    """A pageable lease over one transfer, closed only once its device has synchronized.

    ``start`` leases the transfer's storage without registering it, and
    ``finish`` synchronizes the device the transfer used before closing the
    lease. A synchronization that fails leaves the lease open, so the storage
    stays held until a later ``finish`` succeeds, and no new transfer can
    start on this token until then.
    """

    __slots__ = ("_device", "_lease")

    def __init__(self) -> None:
        self._lease: PinLease | None = None
        self._device: torch.device | None = None

    @property
    def open(self) -> bool:
        return self._lease is not None

    def start(self, manager: PinManager, tensors: Iterable[HostSource], device: torch.device) -> None:
        if self._lease is not None:
            raise RuntimeError(
                "A host transfer is still unfinished; release the component so its "
                "synchronization can be retried before starting another."
            )
        self._lease = manager.acquire(tensors, pin=False)
        self._device = device

    def finish(self) -> None:
        """Synchronize the transfer's device, then close the lease; idempotent."""
        if self._lease is None:
            return
        torch.cuda.synchronize(self._device)
        self.close()

    def close(self) -> None:
        """Close once the owner has observed the transfer complete; idempotent.

        A runtime that synchronizes the transfer's own stream reaches that
        point without a second, device-wide synchronization.
        """
        if self._lease is None:
            return
        self._lease.close()
        self._lease = None
        self._device = None


class PinManager:
    """Own pinned registrations, Tier 2a/2b host slab arenas, Direct I/O reader, and bounce ring.

    A finite ``max_pinned_bytes`` bounds pinned pages in this process across
    in-place registrations, Tier 2a checkpoint slabs, and the lazy
    ``PinnedBounceRing``; ``None`` removes the ceiling and evicts idle
    registrations when the CUDA/HIP runtime refuses capacity. An independent
    ``max_private_bytes`` bounds Tier 2b private pageable overflow slabs
    (``0`` disables Tier 2b, ``None`` removes its cap).

    Strict lock ordering: ``self._lock`` protects only metadata transitions and
    never wraps ``HostSlabArena``, ``ArenaAllocation.release()``,
    ``DirectFileReader``, or ``PinnedBounceRing`` operations.
    """

    @staticmethod
    def _validate_init_args(
        max_pinned_bytes: int | None,
        max_private_bytes: int | None,
        slab_bytes: int,
        bounce_slots: int,
        bounce_slot_bytes: int,
        min_bounce_bytes: int,
    ) -> None:
        _validate_optional_non_negative_int(max_pinned_bytes, "max_pinned_bytes")
        _validate_optional_non_negative_int(max_private_bytes, "max_private_bytes")
        _validate_non_negative_int(bounce_slots, "bounce_slots")
        _validate_non_negative_int(min_bounce_bytes, "min_bounce_bytes")
        for value, name in ((slab_bytes, "slab_bytes"), (bounce_slot_bytes, "bounce_slot_bytes")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            if value % mmap.PAGESIZE != 0:
                raise ValueError(f"{name} must be a multiple of {mmap.PAGESIZE}")

    def __init__(
        self,
        max_pinned_bytes: int | None = _DEFAULT_PIN_BUDGET,
        *,
        max_private_bytes: int | None = _DEFAULT_PRIVATE_BUDGET,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        bounce_slots: int = DEFAULT_BOUNCE_SLOTS,
        bounce_slot_bytes: int = DEFAULT_BOUNCE_SLOT_BYTES,
        min_bounce_bytes: int = DEFAULT_MIN_BOUNCE_BYTES,
        backend: HostRegistrationBackend | None = None,
    ) -> None:
        self._validate_init_args(
            max_pinned_bytes,
            max_private_bytes,
            slab_bytes,
            bounce_slots,
            bounce_slot_bytes,
            min_bounce_bytes,
        )

        self._max_pinned_bytes = max_pinned_bytes
        self._max_private_bytes = max_private_bytes
        self._slab_bytes = slab_bytes
        self._bounce_slots = bounce_slots
        self._bounce_slot_bytes = bounce_slot_bytes
        self._min_bounce_bytes = min_bounce_bytes
        self._backend = backend if backend is not None else RuntimeHostRegistration()

        self._lock = threading.RLock()
        self._registrations: dict[_EntryKey, _Registration] = {}
        self._private_copies: OrderedDict[_EntryKey, _PrivateCopy] = OrderedDict()
        self._pageable: dict[_EntryKey, _Pageable] = {}
        self._pending: dict[_EntryKey, _Request] = {}
        self._pending_changed = threading.Condition(self._lock)
        # Pointer-range index strictly for RamOwned `int` storage pointers.
        self._starts = _SortedPointers()
        self._idle: OrderedDict[_EntryKey, None] = OrderedDict()
        # Only in-place ranges share sub-page endpoints; Tier 2a slabs are whole pages.
        self._boundary_pages: dict[int, int] = {}
        self._in_place_pinned_bytes = 0
        self._registration_failures = 0
        self._unregistration_failures = 0
        self._leases: dict[int, _LeaseState] = {}
        # Maps id(source_tensor) -> (resolved_view, refcount, is_pinned) for lock-free async fast paths.
        self._leased_views: dict[int, tuple[torch.Tensor, int, bool]] = {}
        self._next_lease = 0

        self._bounce_users = 0
        self._bounce_busy = False
        self._bounce_cv = threading.Condition(self._lock)
        self._retired_bounce_reg_failures = 0
        self._retired_bounce_unreg_failures = 0

        self._resources = _ManagerResources(
            reader=DirectFileReader(),
            tier2a=HostSlabArena(
                pinned=True,
                max_bytes=None,
                slab_bytes=slab_bytes,
                backend=self._backend,
            ),
            tier2b=HostSlabArena(
                pinned=False,
                max_bytes=None,
                slab_bytes=slab_bytes,
            ),
        )
        self._reader = self._resources.reader
        self._tier2a = self._resources.tier2a
        self._tier2b = self._resources.tier2b
        self._finalizer: weakref.finalize[[_ManagerResources], Any] = weakref.finalize(
            self, _finalize_manager_resources, self._resources
        )
        self._finalizer.atexit = False

    def _fixed_bounce_bytes(self, pin_budget: int | None) -> int:
        ring_bytes = self._bounce_slots * self._bounce_slot_bytes
        if ring_bytes == 0 or pin_budget == 0:
            return 0
        if pin_budget is not None and ring_bytes > pin_budget:
            return 0
        return ring_bytes

    def _active_bounce_bytes_off_lock(self) -> tuple[int, int, int]:
        """Return ``(reserved, reg_fails, unreg_fails)`` across live and retired bounce rings."""
        with self._lock:
            ring = self._resources.bounce_ring
            retired_reg = self._retired_bounce_reg_failures
            retired_unreg = self._retired_bounce_unreg_failures
        if ring is None:
            return 0, retired_reg, retired_unreg
        return (
            ring.reserved_bytes,
            retired_reg + ring.registration_failures,
            retired_unreg + ring.unregistration_failures,
        )

    @property
    def max_pinned_bytes(self) -> int | None:
        with self._lock:
            return self._max_pinned_bytes

    @max_pinned_bytes.setter
    def max_pinned_bytes(self, value: int | None) -> None:
        """Set the pin budget, or ``None`` to register up to the runtime's capacity."""
        _validate_optional_non_negative_int(value, "max_pinned_bytes")
        with self._lock:
            self._max_pinned_bytes = value
        self._enforce_pin_budget()

    @property
    def max_private_bytes(self) -> int | None:
        with self._lock:
            return self._max_private_bytes

    @max_private_bytes.setter
    def max_private_bytes(self, value: int | None) -> None:
        """Set the Tier 2b private overflow budget, ``0`` to disable, or ``None`` for unbounded."""
        _validate_optional_non_negative_int(value, "max_private_bytes")
        with self._lock:
            self._max_private_bytes = value
        if value is not None:
            self._evict_private_to_fit(value)

    @property
    def stats(self) -> PinStats:
        with self._lock:
            max_pinned = self._max_pinned_bytes
            max_private = self._max_private_bytes
            in_place = self._in_place_pinned_bytes
            registrations = len(self._registrations)
            idle = len(self._idle)
            active_leases = len(self._leases)
            in_place_reg_fails = self._registration_failures
            in_place_unreg_fails = self._unregistration_failures

        tier2a_stats = self._tier2a.stats
        tier2b_stats = self._tier2b.stats
        bounce_reserved, bounce_reg_fails, bounce_unreg_fails = self._active_bounce_bytes_off_lock()
        copy_bytes = tier2a_stats.reserved_bytes
        private_bytes = tier2b_stats.reserved_bytes
        return PinStats(
            max_pinned_bytes=max_pinned,
            pinned_bytes=in_place + copy_bytes + bounce_reserved,
            registrations=registrations,
            idle_registrations=idle,
            active_leases=active_leases,
            registration_failures=in_place_reg_fails + tier2a_stats.registration_failures + bounce_reg_fails,
            unregistration_failures=(
                in_place_unreg_fails + tier2a_stats.unregistration_failures + bounce_unreg_fails
            ),
            copy_bytes=copy_bytes,
            max_private_bytes=max_private,
            private_copy_bytes=private_bytes,
            bounce_bytes=bounce_reserved,
        )

    def acquire(self, tensors: Iterable[HostSource], *, pin: bool = True) -> PinLease:
        """Lease whole storages or file byte ranges for a transfer, registering them only if ``pin``."""
        requests = self._requests(tensors)
        held: dict[_EntryKey, _Registration] = {}
        held_private: dict[_EntryKey, _PrivateCopy] = {}
        created: list[_Registration] = []
        pageable: list[_EntryKey] = []
        pending_keys: list[_EntryKey] = []
        candidate_list: list[_Candidate] = []
        prepared_copies: list[_PreparedCopy] = []
        deferred_2a: list[ArenaAllocation] = []

        try:
            early_ready = False
            with self._lock:
                early_lease, early_ready = self._prepare_acquire_locked(
                    requests,
                    pin=pin,
                    held=held,
                    held_private=held_private,
                    pageable=pageable,
                    candidate_list=candidate_list,
                    pending_keys=pending_keys,
                )
                if early_lease is not None:
                    return early_lease
            if early_ready:
                return self._finish_lease_off_lock(requests, held, held_private)

            effective_ceiling = self._plan_candidates(candidate_list, held)
            self._allocate_and_reserve_candidates(
                candidate_list,
                effective_ceiling,
                held,
                created,
                prepared_copies,
                pending_keys,
            )
            self._fill_prepared_copies(prepared_copies)
            lease = self._commit_acquire(
                requests,
                prepared_copies,
                held,
                held_private,
                created,
                pageable,
                pending_keys,
                deferred_2a,
            )
        except BaseException:
            self._rollback_acquire(
                prepared_copies,
                candidate_list,
                pending_keys,
                created,
                held,
                held_private,
                pageable,
                deferred_2a,
            )
            raise

        try:
            if deferred_2a:
                self._drop_detached_allocations(deferred_2a, trim_2a=True)
            self._enforce_budgets_if_exceeded()
        except BaseException:
            try:
                if deferred_2a:
                    self._drop_detached_allocations(deferred_2a, trim_2a=True)
            finally:
                lease.close()
            raise
        return lease

    @staticmethod
    def _needs_off_lock_views(
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
    ) -> bool:
        return bool(held_private) or any(reg.copy is not None for reg in held.values())

    def _finish_lease_off_lock(
        self,
        requests: dict[_EntryKey, _Request],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
    ) -> PinLease:
        built_views: dict[int, torch.Tensor] = {}
        try:
            self._build_lease_views_off_lock(requests, held, held_private, built_views)
            with self._lock:
                return self._commit_lease_locked(requests, held, held_private, built_views)
        except BaseException:
            built_views.clear()
            raise

    def _maybe_commit_early_locked(
        self,
        requests: dict[_EntryKey, _Request],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
    ) -> tuple[PinLease | None, bool]:
        if self._needs_off_lock_views(held, held_private):
            return None, True
        return self._commit_lease_locked(requests, held, held_private, {}), True

    def _prepare_acquire_locked(
        self,
        requests: dict[_EntryKey, _Request],
        *,
        pin: bool,
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
        pageable: list[_EntryKey],
        candidate_list: list[_Candidate],
        pending_keys: list[_EntryKey],
    ) -> tuple[PinLease | None, bool]:
        if self._try_hold_registered_locked(requests, held):
            return self._maybe_commit_early_locked(requests, held, held_private)
        while self._pending and (pin or not self._pending.keys().isdisjoint(requests)):
            self._pending_changed.wait()
        self._validate_ranges_locked(requests)
        for key, request in requests.items():
            registration = self._registrations.get(key)
            if registration is not None:
                self._hold_locked(registration, request, held)
            else:
                self._hold_pageable_locked(key, request)
                pageable.append(key)

        if not pin or self._max_pinned_bytes == 0:
            self._hold_warm_private_copies_locked(pageable, requests, held_private)
            return self._maybe_commit_early_locked(requests, held, held_private)

        for key, request in requests.items():
            if key in held or self._pageable[key].leases > 1:
                continue
            source = (
                request.source_slice
                if request.source_slice is not None
                else (None if request.storage is None else file_slice(request.storage))
            )
            candidate_list.append(
                _Candidate(
                    key=key,
                    request=request,
                    size=request.size,
                    source=source,
                )
            )
        if not candidate_list:
            self._hold_warm_private_copies_locked(pageable, requests, held_private)
            return self._maybe_commit_early_locked(requests, held, held_private)

        for candidate in candidate_list:
            self._pending[candidate.key] = candidate.request
            pending_keys.append(candidate.key)
        return None, False

    def _commit_acquire(
        self,
        requests: dict[_EntryKey, _Request],
        prepared_copies: list[_PreparedCopy],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
        created: list[_Registration],
        pageable: list[_EntryKey],
        pending_keys: list[_EntryKey],
        deferred_2a: list[ArenaAllocation],
    ) -> PinLease:
        with self._lock:
            self._commit_prepared_copies_locked(
                prepared_copies,
                held,
                created,
                deferred_2a,
            )
            unheld_pageable = [key for key in pageable if key not in held]
            self._hold_warm_private_copies_locked(unheld_pageable, requests, held_private)

        built_views: dict[int, torch.Tensor] = {}
        try:
            self._build_lease_views_off_lock(requests, held, held_private, built_views)
            with self._lock:
                return self._commit_lease_locked(
                    requests,
                    held,
                    held_private,
                    built_views,
                    pending_keys=pending_keys,
                )
        except BaseException:
            built_views.clear()
            raise

    @staticmethod
    def _candidate_alignment(candidate: _Candidate) -> int:
        return max(candidate.sector, mmap.PAGESIZE) if candidate.use_direct_aligned else mmap.PAGESIZE

    def _plan_candidates(
        self,
        candidates: list[_Candidate],
        held: dict[_EntryKey, _Registration],
    ) -> int | None:
        """Compute alignment metadata, pin warm Tier 2b promotion sources, and determine headroom."""
        with self._lock:
            budget = self._max_pinned_bytes
            held_approx = sum(
                (
                    ((reg.key + reg.size - 1) // mmap.PAGESIZE - reg.key // mmap.PAGESIZE + 1)
                    * mmap.PAGESIZE
                    if reg.copy is None and reg.size > 0 and isinstance(reg.key, int)
                    else _page_rounded(reg.size)
                )
                for reg in held.values()
            )
            for candidate in candidates:
                if candidate.source is None:
                    continue
                priv = self._private_copies.get(candidate.key)
                if priv is not None and priv.size == candidate.size and (not priv.retired or priv.leases > 0):
                    priv.leases += 1
                    self._private_copies.move_to_end(candidate.key)
                    candidate.private_source = priv
                    candidate.aligned_size = _page_rounded(candidate.size)
            ring_active = self._resources.bounce_ring is not None

        for candidate in candidates:
            if candidate.source is None or candidate.private_source is not None:
                continue
            sector = self._reader.sector_size(candidate.source.file)
            candidate.sector = sector
            span = align_span(candidate.source.offset, candidate.source.length, sector_size=sector)
            candidate.use_direct_aligned = span.head_pad == 0 or (
                span.aligned_length > DEFAULT_COALESCE_THRESHOLD
                and (budget is None or span.aligned_length <= budget)
            )
            candidate.head_pad = span.head_pad if candidate.use_direct_aligned else 0
            sub_align = self._candidate_alignment(candidate)
            candidate.aligned_size = _align_up(candidate.head_pad + candidate.source.length, sub_align)

        if budget is None:
            return None
        if ring_active:
            return budget
        auto_bounce = self._fixed_bounce_bytes(budget)
        if not auto_bounce:
            return budget

        total_demand = held_approx + sum(
            _page_rounded(c.size) if c.source is None else c.aligned_size for c in candidates
        )
        # Reserve bounce headroom only when the pinning request would overflow the pin budget.
        effective = max(0, budget - auto_bounce) if total_demand > budget else budget
        for candidate in candidates:
            if (
                candidate.source is not None
                and candidate.use_direct_aligned
                and candidate.head_pad > 0
                and candidate.aligned_size > effective
            ):
                rounded = _page_rounded(candidate.source.length)
                if rounded <= effective:
                    candidate.use_direct_aligned = False
                    candidate.head_pad = 0
                    candidate.aligned_size = rounded
        return effective

    def _release_exhausted_candidates(
        self,
        unvisited: Sequence[_Candidate],
        prepared_copies: list[_PreparedCopy],
        pending_keys: list[_EntryKey],
    ) -> None:
        if not unvisited:
            return
        self._release_private_candidate_holds(unvisited)
        prepared_keys = {item.key for item in prepared_copies}
        with self._lock:
            removed = False
            for skipped in unvisited:
                if skipped.key in prepared_keys:
                    continue
                if self._pending.pop(skipped.key, None) is not None:
                    removed = True
                if skipped.key in pending_keys:
                    pending_keys.remove(skipped.key)
            if removed:
                self._pending_changed.notify_all()

    def _allocate_and_reserve_candidates(
        self,
        candidates: list[_Candidate],
        effective_ceiling: int | None,
        held: dict[_EntryKey, _Registration],
        created: list[_Registration],
        prepared_copies: list[_PreparedCopy],
        pending_keys: list[_EntryKey],
    ) -> None:
        held_set: set[_EntryKey] = set(held)
        for idx, candidate in enumerate(candidates):
            if candidate.source is None:
                exhausted = self._acquire_in_place_candidate(
                    candidate, effective_ceiling, held, created, held_set
                )
            else:
                exhausted = self._acquire_tier2a_candidate(
                    candidate,
                    effective_ceiling,
                    prepared_copies,
                    held_set,
                )

            # Pop already-settled / skipped non-copy candidates so waiters proceed promptly.
            if candidate.source is None or (
                not prepared_copies or prepared_copies[-1].key != candidate.key
            ):
                self._release_private_candidate_holds([candidate])
                with self._lock:
                    if self._pending.pop(candidate.key, None) is not None:
                        self._pending_changed.notify_all()
                if candidate.key in pending_keys:
                    pending_keys.remove(candidate.key)

            if exhausted:
                self._release_exhausted_candidates(candidates[idx + 1 :], prepared_copies, pending_keys)
                break

    def _commit_in_place_locked(
        self,
        candidate: _Candidate,
        held: dict[_EntryKey, _Registration],
        created: list[_Registration],
        protected: set[_EntryKey],
    ) -> None:
        assert isinstance(candidate.key, int)
        assert candidate.request.storage is not None
        pointer = candidate.key
        reg = _Registration(pointer, candidate.size, candidate.request.storage)
        self._register_owners_locked(pointer, candidate.request, reg.tracker)
        self._registrations[pointer] = reg
        created.append(reg)
        reg.leases += 1
        reg.pin_leases += 1
        held[pointer] = reg
        self._idle.pop(pointer, None)
        protected.add(pointer)
        del self._pageable[pointer]
        _live_managers.add(self)

    @staticmethod
    def _merge_ceilings(a: int | None, b: int | None) -> int | None:
        if a is None:
            return b
        return a if b is None else min(a, b)

    def _acquire_in_place_candidate(
        self,
        candidate: _Candidate,
        effective_ceiling: int | None,
        held: dict[_EntryKey, _Registration],
        created: list[_Registration],
        protected: set[_EntryKey],
    ) -> bool:
        """Reserve and register one in-place range in request order; return whether runtime capacity ran out."""
        assert isinstance(candidate.key, int)
        pointer = candidate.key
        size = candidate.size
        while True:
            with self._lock:
                cur_budget = self._max_pinned_bytes
                ceiling = self._merge_ceilings(effective_ceiling, cur_budget)
                in_place = self._in_place_pinned_bytes
                needed = self._page_reservation(pointer, size)
                if cur_budget == 0 or (ceiling is not None and needed > ceiling):
                    return False
                if ceiling is None:
                    self._reserve_range_locked(pointer, size)
                    break
            bounce_bytes = self._active_bounce_bytes_off_lock()[0]
            tier2a_bytes = self._tier2a.reserved_bytes
            if in_place + tier2a_bytes + bounce_bytes + needed > ceiling:
                if not self._evict_idle_for_budget(
                    max(0, ceiling - needed), protected=protected, close_bounce_last=True
                ):
                    return False
                continue
            with self._lock:
                if self._max_pinned_bytes != cur_budget or self._in_place_pinned_bytes != in_place:
                    continue
                self._reserve_range_locked(pointer, size)
                break

        reserved = True
        try:
            if not self._register_in_place_with_retry(pointer, size, protected=protected):
                return True
            with self._lock:
                self._commit_in_place_locked(candidate, held, created, protected)
                reserved = False
            return False
        except HostRegistrationRefusedError:
            return False
        finally:
            if reserved:
                with self._lock:
                    self._unreserve_range_locked(pointer, size)

    def _register_in_place_with_retry(
        self, pointer: int, size: int, *, protected: set[_EntryKey]
    ) -> bool:
        target = max(mmap.PAGESIZE, _page_rounded(size))
        while True:
            try:
                registered = self._backend.register(pointer, size)
            except HostRegistrationRefusedError:
                with self._lock:
                    self._registration_failures += 1
                raise
            except Exception:
                with self._lock:
                    self._registration_failures += 1
                raise
            if registered:
                return True
            with self._lock:
                self._registration_failures += 1
            if not self._evict_idle_for_runtime_retry(target, protected=protected):
                return False

    @classmethod
    def _candidate_min_slab_bytes(cls, candidate: _Candidate) -> int:
        data_length = candidate.source.length if candidate.source is not None else candidate.size
        return HostSlabArena.min_slab_bytes(
            data_length,
            head_pad=candidate.head_pad,
            alignment=cls._candidate_alignment(candidate),
        )

    def _finish_prepared_tier2a_copy(
        self,
        candidate: _Candidate,
        alloc: ArenaAllocation,
        prepared_copies: list[_PreparedCopy],
    ) -> None:
        assert candidate.source is not None
        priv = candidate.private_source
        item = _PreparedCopy(
            key=candidate.key,
            request=candidate.request,
            source=candidate.source,
            alloc=alloc,
            head_pad=candidate.head_pad,
            use_direct_aligned=candidate.use_direct_aligned,
        )
        if priv is not None:
            item.alloc.as_uint8_tensor().copy_(priv.alloc.as_uint8_tensor())
            retired_2b: list[ArenaAllocation] = []
            try:
                with self._lock:
                    candidate.private_source = None
                    item.filled = True
                    priv.leases -= 1
                    if self._private_copies.get(candidate.key) is priv and priv.leases == 0:
                        del self._private_copies[candidate.key]
                        retired_2b.append(priv.alloc)
                        if not priv.tracker.retired:
                            item.promoted_tracker = priv.tracker
                    self._drop_lifetime_root_if_empty_locked()
            finally:
                if retired_2b:
                    try:
                        self._drop_detached_allocations(allocs_2b=retired_2b, trim_2b=True)
                    finally:
                        with self._lock:
                            self._drop_lifetime_root_if_empty_locked()
        prepared_copies.append(item)

    def _acquire_tier2a_candidate(
        self,
        candidate: _Candidate,
        effective_ceiling: int | None,
        prepared_copies: list[_PreparedCopy],
        protected: set[_EntryKey],
    ) -> bool:
        """Allocate a Tier 2a span for one checkpoint candidate; return whether runtime capacity ran out."""
        assert candidate.source is not None
        min_slab = self._candidate_min_slab_bytes(candidate)
        data_length = candidate.source.length
        alignment = self._candidate_alignment(candidate)

        while True:
            with self._lock:
                cur_budget = self._max_pinned_bytes
                in_place = self._in_place_pinned_bytes
            ceiling = self._merge_ceilings(effective_ceiling, cur_budget)
            if cur_budget == 0 or (ceiling is not None and min_slab > ceiling):
                return False
            bounce_bytes = self._active_bounce_bytes_off_lock()[0]
            avail_2a = None if ceiling is None else max(0, ceiling - in_place - bounce_bytes)
            if avail_2a is not None and avail_2a < min_slab:
                assert ceiling is not None
                if not self._evict_idle_for_budget(
                    max(0, ceiling - min_slab), protected=protected, close_bounce_last=True
                ):
                    return False
                continue

            result = self._tier2a.try_allocate(
                data_length,
                head_pad=candidate.head_pad,
                alignment=alignment,
                max_bytes=avail_2a,
            )
            if result.allocation is not None:
                alloc = result.allocation
                try:
                    self._finish_prepared_tier2a_copy(candidate, alloc, prepared_copies)
                except BaseException:
                    try:
                        alloc.release()
                    finally:
                        self._tier2a.trim_empty(0)
                    raise
                return False
            if result.failure in (AllocFailure.REFUSED, AllocFailure.OS_OOM):
                return False
            if result.failure is AllocFailure.CAPACITY:
                if self._evict_idle_for_runtime_retry(min_slab, protected=protected):
                    continue
                return True
            if self._evict_one_for_tier2a(avail_2a, protected=protected):
                continue
            if bounce_bytes > 0 and self._close_bounce_ring(wait_for_users=False)[0]:
                continue
            return False

    def _fill_prepared_copies(self, prepared_copies: list[_PreparedCopy]) -> None:
        if not prepared_copies:
            return
        cold_items = [item for item in prepared_copies if not item.filled]
        if cold_items:
            self._read_cold_copies(cold_items)

    def _read_cold_copies(self, cold_items: list[_PreparedCopy]) -> None:
        views: list[memoryview] = []
        requests: list[DirectReadRequest] = []
        try:
            for item in cold_items:
                mv = item.alloc.aligned_view() if item.use_direct_aligned else item.alloc.payload_view()
                views.append(mv)
                requests.append(
                    DirectReadRequest(
                        source=item.source,
                        destination=mv,
                        head_pad=item.head_pad if item.use_direct_aligned else 0,
                        aligned_target=item.use_direct_aligned,
                    )
                )
            try:
                self._reader.read_into(requests)
            except (OSError, ValueError) as batch_error:
                self._retry_failed_read_batch(cold_items, requests, batch_error)
        finally:
            for mv in views:
                mv.release()
            views.clear()

    def _retry_failed_read_batch(
        self,
        cold_items: list[_PreparedCopy],
        requests: list[DirectReadRequest],
        batch_error: Exception,
    ) -> None:
        if len(cold_items) == 1:
            cold_items[0].error = str(batch_error)
            return
        for item, req in zip(cold_items, requests, strict=True):
            try:
                self._reader.read_into([req])
            except (OSError, ValueError) as item_error:
                item.error = str(item_error)

    def _commit_prepared_copies_locked(
        self,
        prepared_copies: list[_PreparedCopy],
        held: dict[_EntryKey, _Registration],
        created: list[_Registration],
        deferred_2a: list[ArenaAllocation],
    ) -> None:
        while prepared_copies:
            item = prepared_copies.pop(0)
            key = item.key

            if item.error is not None:
                logger.warning("Could not fill a pinned copy from the checkpoint; it stays pageable: %s", item.error)
                deferred_2a.append(item.alloc)
                continue

            if item.promoted_tracker is not None and not item.promoted_tracker.retired:
                tracker = item.promoted_tracker
            else:
                tracker = _OwnerTracker()
            item.promoted_tracker = None

            reg = _Registration(
                key=key,
                size=item.request.size,
                storage=item.request.storage,
                copy=item.alloc,
                tracker=tracker,
            )
            self._registrations[key] = reg
            created.append(reg)
            self._hold_locked(reg, item.request, held)
            del self._pageable[key]
            _live_managers.add(self)

    def _rollback_acquire(
        self,
        prepared_copies: list[_PreparedCopy],
        candidates: list[_Candidate],
        pending_keys: list[_EntryKey],
        created: list[_Registration],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
        pageable: list[_EntryKey],
        deferred_2a: list[ArenaAllocation],
    ) -> None:
        retired_2a: list[ArenaAllocation] = []
        retired_2b: list[ArenaAllocation] = []
        try:
            with self._lock:
                for item in prepared_copies:
                    retired_2a.append(item.alloc)
                prepared_copies.clear()
                self._release_private_candidate_holds_locked(candidates, retired_2b)
                self._release_pageable_locked(deque(p for p in pageable if p not in held))
                self._release_private_copies_locked(deque(held_private.values()), retired_2b)
                retired_regs = self._release_registrations_locked(deque(held.values()))
                already_retired = {id(reg) for reg in retired_regs}
                for reg in created:
                    if reg.leases == 0:
                        reg.retired = True
                        if id(reg) not in already_retired:
                            retired_regs.append(reg)
                            already_retired.add(id(reg))
                self._pop_retired_registrations_locked(retired_regs, retired_2a)
                for key in pending_keys:
                    self._pending.pop(key, None)
                if pending_keys:
                    pending_keys.clear()
                    self._pending_changed.notify_all()
                self._drop_lifetime_root_if_empty_locked()
        finally:
            retired_2a.extend(deferred_2a)
            deferred_2a.clear()
            if retired_2a or retired_2b:
                self._drop_detached_allocations(
                    retired_2a,
                    retired_2b,
                    trim_2a=bool(retired_2a),
                    trim_2b=bool(retired_2b),
                )
        self._enforce_budgets_if_exceeded()
        with self._lock:
            self._drop_lifetime_root_if_empty_locked()

    def transfer(self, destination: torch.Tensor, source: HostSource, *, non_blocking: bool) -> None:
        """Copy ``source`` into ``destination``, routing Tier 2a, Tier 2b, or direct FileSlice cleanly.

        Asynchronous transfers whose exact source tensor or :class:`FileTensor`
        is held by an open lease reuse its pre-resolved view lock-free when
        pinned. Transfers from Tier 2b private copies, uncached ``FileTensor`` /
        ``FileSlice`` sources, or plain pageable CPU memory to CUDA pipeline
        through the lazy ``PinnedBounceRing`` when eligible (leaving zero extra
        bytes in host RAM for direct ``Disk -> Bounce Ring -> GPU`` copies) and
        otherwise fall back to bounded buffered positional reads for uncached
        ``FileTensor`` sources. Asynchronous transfers of pinned storage outside
        an active lease raise, while a synchronous transfer completes cleanly.
        """
        if isinstance(source, FileTensor):
            if source.nbytes == 0:
                with torch.inference_mode(False):
                    empty = torch.empty(source.shape, dtype=source.dtype, device="cpu")
                destination.copy_(empty, non_blocking=non_blocking)
                return
        elif source.device.type != "cpu" or source.numel() == 0:
            destination.copy_(source, non_blocking=non_blocking)
            return

        to_cuda = destination.device.type == "cuda"
        asynchronous = non_blocking and to_cuda
        if asynchronous:
            entry = self._leased_views.get(id(source))
            if entry is not None:
                self._transfer_leased_async(destination, source, entry[0], is_pinned=entry[2])
                return

        self._transfer_locked_fallback(destination, source, to_cuda=to_cuda, non_blocking=non_blocking)

    def _transfer_leased_async(
        self,
        destination: torch.Tensor,
        source: HostSource,
        view: torch.Tensor,
        *,
        is_pinned: bool,
    ) -> None:
        if is_pinned:
            transfer_priority.copy_host_to_device(destination, view)
            return
        if not self._transfer_unpinned_cuda(
            destination,
            view,
            from_private=(view is not source),
            non_blocking=True,
        ):
            transfer_priority.copy_host_to_device(destination, view)

    def _acquire_transfer_hold_locked(
        self,
        source: HostSource,
        *,
        asynchronous: bool,
    ) -> tuple[
        torch.Tensor | None,
        ArenaAllocation | None,
        bool,
        bool,
        _Registration | None,
        _PrivateCopy | None,
    ]:
        is_file_tensor = isinstance(source, FileTensor)
        key: _EntryKey = _file_range_key(source) if is_file_tensor else source.untyped_storage().data_ptr()
        source_size = source.nbytes if is_file_tensor else source.untyped_storage().nbytes()

        entry = self._leased_views.get(id(source))
        if entry is not None:
            view, _count, is_pinned = entry
            held_reg: _Registration | None = None
            held_priv: _PrivateCopy | None = None
            from_private = not is_pinned and view is not source
            if is_pinned:
                reg = self._registrations.get(key)
                if reg is not None:
                    reg.leases += 1
                    self._idle.pop(key, None)
                    held_reg = reg
            elif from_private:
                priv = self._private_copies.get(key)
                if priv is not None:
                    priv.leases += 1
                    self._private_copies.move_to_end(key)
                    held_priv = priv
            return view, None, is_pinned, from_private, held_reg, held_priv

        registration = self._registrations.get(key)
        if registration is not None:
            if asynchronous and registration.pin_leases == 0:
                raise RuntimeError(
                    "Asynchronous transfer of pinned host storage outside a lease; acquire one "
                    "over the tensors first (pin=False for a one-time transfer) and keep it "
                    "until the transfer has completed."
                )
            registration.leases += 1
            self._idle.pop(key, None)
            if registration.copy is None:
                assert isinstance(source, torch.Tensor)
                return source, None, True, False, registration, None
            return None, registration.copy, True, False, registration, None

        priv = self._private_copies.get(key)
        if priv is not None and priv.size == source_size and (not priv.retired or priv.leases > 0):
            priv.leases += 1
            self._private_copies.move_to_end(key)
            return None, priv.alloc, False, True, None, priv
        if is_file_tensor:
            return None, None, False, False, None, None
        return source, None, False, False, None, None

    def _release_transient_transfer_hold(
        self,
        held_reg: _Registration | None,
        held_priv: _PrivateCopy | None,
    ) -> None:
        retired_2a: list[ArenaAllocation] = []
        retired_2b: list[ArenaAllocation] = []
        had_retired = False
        try:
            with self._lock:
                if held_reg is not None:
                    retired_regs = self._release_registrations_locked(deque([held_reg]), from_pin_lease=False)
                    self._pop_retired_registrations_locked(retired_regs, retired_2a)
                if held_priv is not None:
                    self._release_private_copies_locked(deque([held_priv]), retired_2b)
                self._drop_lifetime_root_if_empty_locked()
        finally:
            had_retired = bool(retired_2a or retired_2b)
            if had_retired:
                self._drop_detached_allocations(
                    retired_2a,
                    retired_2b,
                    trim_2a=bool(retired_2a),
                    trim_2b=bool(retired_2b),
                )
        self._enforce_budgets_if_exceeded()
        if had_retired:
            with self._lock:
                self._drop_lifetime_root_if_empty_locked()

    def _transfer_locked_fallback(
        self,
        destination: torch.Tensor,
        source: HostSource,
        *,
        to_cuda: bool,
        non_blocking: bool,
    ) -> None:
        asynchronous = non_blocking and to_cuda
        view: torch.Tensor | None = None
        source_alloc: ArenaAllocation | None = None
        held_reg: _Registration | None = None
        held_priv: _PrivateCopy | None = None
        try:
            with self._lock:
                (
                    view,
                    source_alloc,
                    is_pinned_source,
                    from_private,
                    held_reg,
                    held_priv,
                ) = self._acquire_transfer_hold_locked(source, asynchronous=asynchronous)
            if view is None and source_alloc is not None:
                view = _alloc_view_for_source(source_alloc, source)
            if view is None:
                assert isinstance(source, FileTensor)
                self._transfer_uncached_file_tensor(
                    destination, source, to_cuda=to_cuda, non_blocking=non_blocking
                )
                return

            if is_pinned_source:
                if to_cuda and asynchronous:
                    transfer_priority.copy_host_to_device(destination, view)
                else:
                    destination.copy_(view, non_blocking=non_blocking)
                return

            if to_cuda and self._transfer_unpinned_cuda(
                destination,
                view,
                from_private=from_private,
                non_blocking=non_blocking,
            ):
                return
            if asynchronous:
                transfer_priority.copy_host_to_device(destination, view)
                return
            destination.copy_(view, non_blocking=non_blocking)
        finally:
            view = None
            source_alloc = None
            if held_reg is not None or held_priv is not None:
                self._release_transient_transfer_hold(held_reg, held_priv)

    def _collect_clear_state_locked(
        self,
        to_release_2a: list[ArenaAllocation],
        to_release_2b: list[ArenaAllocation],
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]],
    ) -> int:
        failed = 0
        to_drain.extend(self._resources.pending_staging)
        self._resources.pending_staging.clear()
        for key in tuple(self._idle):
            registration = self._registrations.get(key)
            if registration is None:
                self._idle.pop(key, None)
            elif registration.copy is None:
                if not self._unregister_in_place_locked(registration):
                    failed += 1
            else:
                to_release_2a.append(self._detach_tier2a_registration_locked(registration))

        for key in tuple(self._private_copies):
            priv = self._private_copies[key]
            if priv.leases == 0:
                del self._private_copies[key]
                to_release_2b.append(priv.alloc)
        return failed

    def clear(self) -> None:
        """Release all idle registrations, Tier 2a/2b slabs, and the bounce ring.

        Active leases stay valid. Failed in-place unregistrations retain their
        storage and budget charges for retry; failed slab or bounce-ring
        unregistrations retain their backing mappings without further retries.
        """
        to_release_2a: list[ArenaAllocation] = []
        to_release_2b: list[ArenaAllocation] = []
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()
        try:
            with self._lock:
                failed = self._collect_clear_state_locked(to_release_2a, to_release_2b, to_drain)
        except BaseException:
            with contextlib.suppress(Exception):
                _drain_pending_staging(to_drain)
            if to_release_2a or to_release_2b:
                self._drop_detached_allocations(
                    to_release_2a,
                    to_release_2b,
                    trim_2a=bool(to_release_2a),
                    trim_2b=bool(to_release_2b),
                )
            with self._lock:
                self._drop_lifetime_root_if_empty_locked()
            raise

        try:
            _drain_pending_staging(to_drain)
        finally:
            try:
                self._release_allocations(to_release_2a)
            finally:
                self._release_allocations(to_release_2b)
        try:
            failed += self._tier2a.trim_empty(0)
        finally:
            self._tier2b.trim_empty(0)
        _closed_ring, ring_failed = self._close_bounce_ring(wait_for_users=True)
        failed += int(ring_failed)

        with self._lock:
            self._drop_lifetime_root_if_empty_locked()

        if failed:
            raise RuntimeError(f"Could not release {failed} host registration(s); storage remains retained")

    # ------------------------------------------------------------------
    # Validation and boundary-page accounting
    # ------------------------------------------------------------------

    @staticmethod
    def _requests(tensors: Iterable[HostSource]) -> dict[_EntryKey, _Request]:
        requests: dict[_EntryKey, _Request] = {}
        seen: set[int] = set()
        for item in tensors:
            if isinstance(item, FileTensor):
                if id(item) in seen or item.nbytes == 0:
                    continue
                seen.add(id(item))
                file_key: _EntryKey = _file_range_key(item)
                request = requests.get(file_key)
                if request is None:
                    requests[file_key] = _Request(
                        size=item.nbytes,
                        storage=None,
                        source_slice=item.slice,
                        tensors=[item],
                    )
                else:
                    request.tensors.append(item)
                continue
            if type(item) is not torch.Tensor:
                raise TypeError("PinManager requires plain CPU storage tensors or FileTensor")
            if item.device.type != "cpu" or item.layout is not torch.strided:
                raise ValueError("PinManager requires strided CPU storage tensors")
            if id(item) in seen or item.numel() == 0:
                continue
            seen.add(id(item))
            storage = item.untyped_storage()
            pointer = storage.data_ptr()
            request = requests.get(pointer)
            if request is None:
                requests[pointer] = _Request(
                    size=storage.nbytes(),
                    storage=storage,
                    source_slice=None,
                    tensors=[item],
                )
            elif request.size != storage.nbytes():
                raise ValueError("Overlapping host storage ranges must use views of one storage")
            else:
                request.tensors.append(item)
        return requests

    def _validate_ranges_locked(self, requests: dict[_EntryKey, _Request]) -> None:
        prior_end = 0
        for pointer in sorted(key for key in requests if isinstance(key, int)):
            end = pointer + requests[pointer].size
            neighbors = self._starts.neighbors(pointer)
            if pointer < prior_end:
                raise ValueError("Overlapping host storage ranges must use views of one storage")
            for other in neighbors:
                other_end = other + self._range_size_locked(other)
                if pointer < other_end and other < end and (pointer != other or end != other_end):
                    raise ValueError("Overlapping host storage ranges must use views of one storage")
            prior_end = end

    def _range_size_locked(self, pointer: int) -> int:
        registration = self._registrations.get(pointer)
        if registration is not None:
            return registration.size
        return self._pageable[pointer].size

    @staticmethod
    def _boundaries(pointer: int, size: int) -> tuple[int, ...]:
        first = pointer // mmap.PAGESIZE
        last = (pointer + size - 1) // mmap.PAGESIZE
        return (first,) if first == last else (first, last)

    def _page_reservation(self, pointer: int, size: int) -> int:
        if size == 0:
            return 0
        pages = (pointer + size - 1) // mmap.PAGESIZE - pointer // mmap.PAGESIZE + 1
        shared = sum(page in self._boundary_pages for page in self._boundaries(pointer, size))
        return (pages - shared) * mmap.PAGESIZE

    def _reserve_range_locked(self, pointer: int, size: int) -> None:
        self._in_place_pinned_bytes += self._page_reservation(pointer, size)
        for page in self._boundaries(pointer, size):
            self._boundary_pages[page] = self._boundary_pages.get(page, 0) + 1

    def _unreserve_range_locked(self, pointer: int, size: int) -> None:
        for page in self._boundaries(pointer, size):
            count = self._boundary_pages[page] - 1
            if count:
                self._boundary_pages[page] = count
            else:
                del self._boundary_pages[page]
        self._in_place_pinned_bytes -= self._page_reservation(pointer, size)

    # ------------------------------------------------------------------
    # Leases and weakref owner tracking
    # ------------------------------------------------------------------

    def _detach_tier2a_registration_locked(self, registration: _Registration) -> ArenaAllocation:
        assert registration.copy is not None
        del self._registrations[registration.key]
        if isinstance(registration.key, int):
            self._starts.remove(registration.key)
        self._idle.pop(registration.key, None)
        return registration.copy

    def _try_hold_registered_locked(
        self, requests: dict[_EntryKey, _Request], held: dict[_EntryKey, _Registration]
    ) -> bool:
        if self._pending and not self._pending.keys().isdisjoint(requests):
            return False
        pairs: list[tuple[_Registration, _Request]] = []
        for key, request in requests.items():
            registration = self._registrations.get(key)
            if registration is None or registration.size != request.size:
                return False
            pairs.append((registration, request))
        for registration, request in pairs:
            self._hold_locked(registration, request, held)
        return True

    def _make_owner_gone_callback(
        self, key: _EntryKey, tid: int, tracker: _OwnerTracker
    ) -> Callable[[weakref.ReferenceType[HostSource]], None]:
        manager_ref = weakref.ref(self)
        tracker_ref = weakref.ref(tracker)

        def owner_gone(dead_ref: weakref.ReferenceType[HostSource]) -> None:
            manager, live_tracker = manager_ref(), tracker_ref()
            if manager is None or live_tracker is None:
                return
            retired_2a: list[ArenaAllocation] = []
            retired_2b: list[ArenaAllocation] = []
            try:
                with manager._lock:
                    if live_tracker.owners.get(tid) is dead_ref:
                        del live_tracker.owners[tid]
                    if live_tracker.owners:
                        return
                    live_tracker.retired = True
                    reg = manager._registrations.get(key)
                    if reg is not None and reg.tracker is live_tracker and reg.leases == 0:
                        if reg.copy is None:
                            manager._unregister_in_place_locked(reg)
                        else:
                            retired_2a.append(manager._detach_tier2a_registration_locked(reg))
                    priv = manager._private_copies.get(key)
                    if priv is not None and priv.tracker is live_tracker and priv.leases == 0:
                        del manager._private_copies[key]
                        retired_2b.append(priv.alloc)
                    manager._drop_lifetime_root_if_empty_locked()
            finally:
                # Release spans and reclaim empty slabs strictly off manager._lock.
                if retired_2a or retired_2b:
                    try:
                        manager._drop_detached_allocations(
                            retired_2a,
                            retired_2b,
                            trim_2a=bool(retired_2a),
                            trim_2b=bool(retired_2b),
                        )
                    finally:
                        with manager._lock:
                            manager._drop_lifetime_root_if_empty_locked()

        return owner_gone

    def _register_owners_locked(
        self,
        key: _EntryKey,
        request: _Request,
        tracker: _OwnerTracker,
    ) -> None:
        owners = tracker.owners
        for tensor in request.tensors:
            tid = id(tensor)
            existing = owners.get(tid)
            if existing is not None and existing() is tensor:
                continue
            callback = self._make_owner_gone_callback(key, tid, tracker)
            owners[tid] = weakref.ref(tensor, callback)
        if owners:
            tracker.retired = False

    def _hold_locked(
        self, registration: _Registration, request: _Request, held: dict[_EntryKey, _Registration]
    ) -> None:
        registration.leases += 1
        registration.pin_leases += 1
        held[registration.key] = registration
        self._idle.pop(registration.key, None)
        self._register_owners_locked(registration.key, request, registration.tracker)

    def _hold_warm_private_copies_locked(
        self,
        pageable_keys: Sequence[_EntryKey],
        requests: dict[_EntryKey, _Request],
        held_private: dict[_EntryKey, _PrivateCopy],
    ) -> None:
        for key in pageable_keys:
            priv = self._private_copies.get(key)
            request = requests[key]
            if priv is not None and priv.size == request.size and (not priv.retired or priv.leases > 0):
                priv.leases += 1
                self._private_copies.move_to_end(key)
                held_private[key] = priv
                self._register_owners_locked(key, request, priv.tracker)

    def _hold_pageable_locked(self, key: _EntryKey, request: _Request) -> None:
        pageable = self._pageable.get(key)
        if pageable is None:
            pageable = _Pageable(request.size)
            self._pageable[key] = pageable
            if isinstance(key, int):
                self._starts.add(key)
        pageable.leases += 1

    def _release_views_locked(self, view_ids: deque[int]) -> None:
        while view_ids:
            tid = view_ids.popleft()
            entry = self._leased_views.get(tid)
            if entry is None:
                continue
            view, count, is_pinned = entry
            if count > 1:
                self._leased_views[tid] = (view, count - 1, is_pinned)
            else:
                del self._leased_views[tid]

    @staticmethod
    def _build_lease_views_off_lock(
        requests: dict[_EntryKey, _Request],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
        built: dict[int, torch.Tensor],
    ) -> None:
        view: torch.Tensor | None = None
        try:
            for key, request in requests.items():
                reg = held.get(key)
                copy_alloc = (
                    reg.copy
                    if reg is not None
                    else (held_private[key].alloc if key in held_private else None)
                )
                if copy_alloc is None:
                    continue
                for tensor in request.tensors:
                    tid = id(tensor)
                    if tid not in built:
                        view = _alloc_view_for_source(copy_alloc, tensor)
                        built[tid] = view
                        view = None
        except BaseException:
            view = None
            raise

    def _commit_lease_locked(
        self,
        requests: dict[_EntryKey, _Request],
        held: dict[_EntryKey, _Registration],
        held_private: dict[_EntryKey, _PrivateCopy],
        built_views: dict[int, torch.Tensor],
        *,
        pending_keys: list[_EntryKey] | None = None,
    ) -> PinLease:
        lease_key = self._next_lease
        self._next_lease += 1
        pageable_keys = () if len(held) == len(requests) else tuple(
            entry_key for entry_key in requests if entry_key not in held
        )
        registered = sum(registration.size for registration in held.values())
        pageable_bytes = (
            sum(requests[entry_key].size for entry_key in pageable_keys)
            if pageable_keys
            else 0
        )
        prepared: list[tuple[int, tuple[torch.Tensor, int, bool]]] = []
        view_ids: deque[int] = deque()
        for entry_key, request in requests.items():
            is_pinned = entry_key in held
            for tensor in request.tensors:
                tid = id(tensor)
                prev = self._leased_views.get(tid)
                if prev is not None:
                    prepared.append((tid, (prev[0], prev[1] + 1, prev[2])))
                    view_ids.append(tid)
                elif tid in built_views:
                    prepared.append((tid, (built_views[tid], 1, is_pinned)))
                    view_ids.append(tid)
                elif isinstance(tensor, torch.Tensor):
                    prepared.append((tid, (tensor, 1, is_pinned)))
                    view_ids.append(tid)
        state = _LeaseState(
            deque(held.values()),
            deque(held_private.values()),
            deque(pageable_keys),
            tuple(tensor for request in requests.values() for tensor in request.tensors),
            view_ids,
        )
        lease = PinLease(self, lease_key, registered, pageable_bytes)
        for tid, committed_entry in prepared:
            self._leased_views[tid] = committed_entry
        built_views.clear()
        self._leases[lease_key] = state
        _live_managers.add(self)
        if pending_keys:
            for pkey in pending_keys:
                self._pending.pop(pkey, None)
            pending_keys.clear()
            self._pending_changed.notify_all()
        return lease

    def _release_registrations_locked(
        self, registrations: deque[_Registration], *, from_pin_lease: bool = True
    ) -> list[_Registration]:
        retired: list[_Registration] = []
        while registrations:
            registration = registrations.popleft()
            registration.leases -= 1
            if from_pin_lease:
                assert registration.pin_leases > 0
                registration.pin_leases -= 1
            assert registration.leases >= registration.pin_leases
            if registration.leases == 0:
                self._idle[registration.key] = None
                if registration.retired:
                    retired.append(registration)
        return retired

    def _pop_one_retired_locked(
        self, registration: _Registration, retired_2a: list[ArenaAllocation]
    ) -> None:
        if registration.leases == 0 and self._registrations.get(registration.key) is registration:
            if registration.copy is None:
                self._unregister_in_place_locked(registration)
            else:
                retired_2a.append(self._detach_tier2a_registration_locked(registration))

    def _pop_retired_registrations_locked(
        self, retired: deque[_Registration] | Sequence[_Registration], retired_2a: list[ArenaAllocation]
    ) -> None:
        if isinstance(retired, deque):
            while retired:
                self._pop_one_retired_locked(retired[0], retired_2a)
                retired.popleft()
            return
        for registration in retired:
            self._pop_one_retired_locked(registration, retired_2a)

    def _release_pageable_locked(self, keys: deque[_EntryKey]) -> None:
        while keys:
            entry_key = keys.popleft()
            pageable = self._pageable[entry_key]
            pageable.leases -= 1
            if pageable.leases == 0:
                del self._pageable[entry_key]
                if isinstance(entry_key, int):
                    self._starts.remove(entry_key)

    def _release_private_copies_locked(
        self, privates: deque[_PrivateCopy], retired_2b: list[ArenaAllocation]
    ) -> None:
        while privates:
            priv = privates.popleft()
            priv.leases -= 1
            if priv.leases == 0 and self._private_copies.get(priv.key) is priv:
                self._private_copies.move_to_end(priv.key)
                if priv.retired:
                    del self._private_copies[priv.key]
                    retired_2b.append(priv.alloc)

    def _release_private_candidate_holds_locked(
        self,
        candidates: Sequence[_Candidate],
        retired_2b: list[ArenaAllocation],
    ) -> None:
        privates: deque[_PrivateCopy] = deque()
        for candidate in candidates:
            if candidate.private_source is not None:
                privates.append(candidate.private_source)
                candidate.private_source = None
        if privates:
            self._release_private_copies_locked(privates, retired_2b)

    def _release_private_candidate_holds(self, candidates: Sequence[_Candidate]) -> None:
        if not any(candidate.private_source is not None for candidate in candidates):
            return
        retired_2b: list[ArenaAllocation] = []
        with self._lock:
            self._release_private_candidate_holds_locked(candidates, retired_2b)
            self._drop_lifetime_root_if_empty_locked()
        self._drop_detached_allocations(allocs_2b=retired_2b, trim_2b=bool(retired_2b))

    def _close_lease(self, key: int) -> None:
        retired_2a: list[ArenaAllocation] = []
        retired_2b: list[ArenaAllocation] = []
        closed = False
        released_state: _LeaseState | None = None
        try:
            with self._lock:
                state = self._leases.get(key)
                if state is None:
                    return
                try:
                    self._release_views_locked(state.view_ids)
                    self._release_pageable_locked(state.pageable)
                    self._release_private_copies_locked(state.private_copies, retired_2b)
                    state.retired_registrations.extend(
                        self._release_registrations_locked(state.registrations)
                    )
                    self._pop_retired_registrations_locked(state.retired_registrations, retired_2a)
                    released_state = self._leases.pop(key)
                    closed = True
                finally:
                    self._drop_lifetime_root_if_empty_locked()
                state = None
        finally:
            try:
                if released_state is not None:
                    # Drop strong tensor references strictly off self._lock so any final
                    # owner_gone callback releasing Tier 2a/2b spans preserves lock ordering.
                    released_state.tensors = ()
            finally:
                if retired_2a or retired_2b:
                    self._drop_detached_allocations(
                        retired_2a,
                        retired_2b,
                        trim_2a=bool(retired_2a),
                        trim_2b=bool(retired_2b),
                    )
                    with self._lock:
                        self._drop_lifetime_root_if_empty_locked()

        if closed:
            self._enforce_budgets_if_exceeded()
            with self._lock:
                self._drop_lifetime_root_if_empty_locked()

    def _drop_lifetime_root_if_empty_locked(self) -> None:
        if (
            not self._registrations
            and not self._leases
            and not self._private_copies
            and not self._bounce_busy
        ):
            _live_managers.discard(self)

    # ------------------------------------------------------------------
    # Eviction, Tier 2a -> Tier 2b demotion, and cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _release_allocations(allocs: list[ArenaAllocation]) -> None:
        while allocs:
            allocs.pop().release()

    def _drop_detached_allocations(
        self,
        allocs_2a: list[ArenaAllocation] | None = None,
        allocs_2b: list[ArenaAllocation] | None = None,
        *,
        trim_2a: bool = False,
        trim_2b: bool = False,
    ) -> None:
        try:
            if allocs_2a:
                self._release_allocations(allocs_2a)
        finally:
            if allocs_2b:
                self._release_allocations(allocs_2b)
        try:
            if trim_2a:
                self._tier2a.trim_empty(0)
        finally:
            if trim_2b:
                self._tier2b.trim_empty(0)

    def _unregister_in_place_locked(self, registration: _Registration) -> bool:
        assert registration.leases == 0
        assert registration.copy is None
        assert isinstance(registration.key, int)
        pointer = registration.key
        try:
            self._backend.unregister(pointer)
        except Exception as error:
            self._unregistration_failures += 1
            logger.warning(
                "Host unregistration failed; retaining storage and budget reservation: %s",
                str(error),
            )
            return False
        del self._registrations[pointer]
        self._starts.remove(pointer)
        self._idle.pop(pointer, None)
        self._unreserve_range_locked(pointer, registration.size)
        self._drop_lifetime_root_if_empty_locked()
        return True

    def _evict_one_private_copy(self) -> bool:
        popped: _PrivateCopy | None = None
        with self._lock:
            for key, priv in self._private_copies.items():
                if priv.leases == 0:
                    popped = self._private_copies.pop(key)
                    break
            self._drop_lifetime_root_if_empty_locked()
        if popped is None:
            return False
        popped.alloc.release()
        return True

    def _allocate_demotion_slot(
        self,
        reg: _Registration,
        priv_budget: int | None,
    ) -> ArenaAllocation | None:
        needed_2b = _page_rounded(reg.size)
        if priv_budget is not None and needed_2b > priv_budget:
            return None
        while True:
            priv_alloc = self._tier2b.allocate(
                reg.size, head_pad=0, alignment=mmap.PAGESIZE, max_bytes=priv_budget
            )
            if priv_alloc is not None:
                return priv_alloc
            if not self._evict_one_private_copy():
                return None

    def _demote_tier2a_copy(self, reg: _Registration) -> None:
        """Demote one popped Tier 2a copy to Tier 2b if ``max_private_bytes`` allows, then release its 2a span."""
        alloc = reg.copy
        assert alloc is not None
        priv_alloc: ArenaAllocation | None = None
        attempted_2b = False
        try:
            if reg.retired:
                return
            with self._lock:
                priv_budget = self._max_private_bytes
            if priv_budget == 0:
                return

            attempted_2b = True
            priv_alloc = self._allocate_demotion_slot(reg, priv_budget)
            if priv_alloc is None:
                return
            priv_alloc.as_uint8_tensor().copy_(alloc.as_uint8_tensor())

            with self._lock:
                cur_priv_budget = self._max_private_bytes
                if (
                    not reg.retired
                    and cur_priv_budget != 0
                    and (cur_priv_budget is None or _page_rounded(reg.size) <= cur_priv_budget)
                    and reg.key not in self._registrations
                    and reg.key not in self._private_copies
                ):
                    self._private_copies[reg.key] = _PrivateCopy(
                        key=reg.key,
                        size=reg.size,
                        storage=reg.storage,
                        alloc=priv_alloc,
                        tracker=reg.tracker,
                    )
                    self._private_copies.move_to_end(reg.key)
                    _live_managers.add(self)
                    priv_alloc = None
        finally:
            try:
                if priv_alloc is not None:
                    unclaimed = priv_alloc
                    priv_alloc = None
                    try:
                        unclaimed.release()
                    finally:
                        self._tier2b.trim_empty(0)
            finally:
                alloc.release()
        if attempted_2b:
            with self._lock:
                cur_priv_budget = self._max_private_bytes
            if cur_priv_budget is not None and self._tier2b.reserved_bytes > cur_priv_budget:
                self._evict_private_to_fit(cur_priv_budget)

    def _evict_private_to_fit(self, target_2b_reserved: int) -> bool:
        """Evict LRU idle Tier 2b entries and trim empty Tier 2b slabs down to ``target_2b_reserved``."""
        while True:
            with self._lock:
                cur_priv = self._max_private_bytes
            effective = target_2b_reserved if cur_priv is None else min(target_2b_reserved, cur_priv)
            self._tier2b.trim_empty(effective)
            if self._tier2b.reserved_bytes <= effective:
                return True
            if not self._evict_one_private_copy():
                return False

    def _pop_next_idle_locked(
        self, *, protected: set[_EntryKey], unreleasable: set[_EntryKey]
    ) -> tuple[bool, _Registration | None]:
        """Evict the oldest un-protected idle registration, returning ``(did_unreg_in_place, popped_tier2a)``."""
        for key in tuple(self._idle):
            if key in protected or key in unreleasable:
                continue
            reg = self._registrations.get(key)
            if reg is None:
                self._idle.pop(key, None)
                continue
            if reg.copy is None:
                if self._unregister_in_place_locked(reg):
                    return True, None
                unreleasable.add(key)
                continue
            self._detach_tier2a_registration_locked(reg)
            self._drop_lifetime_root_if_empty_locked()
            return False, reg
        return False, None

    def _evict_idle_for_budget(
        self,
        target_pinned: int,
        *,
        protected: set[_EntryKey],
        close_bounce_last: bool,
    ) -> bool:
        """Evict idle registrations (and trim empty Tier 2a slabs) until ``pinned_bytes <= target_pinned``."""
        unreleasable: set[_EntryKey] = set()
        progress = False
        while True:
            bounce_bytes = self._active_bounce_bytes_off_lock()[0]
            with self._lock:
                in_place = self._in_place_pinned_bytes
                cur_budget = self._max_pinned_bytes
            effective_target = target_pinned if cur_budget is None else min(target_pinned, cur_budget)
            target_2a = max(0, effective_target - in_place - bounce_bytes)
            before_2a = self._tier2a.reserved_bytes
            self._tier2a.trim_empty(target_2a)
            after_2a = self._tier2a.reserved_bytes
            if after_2a < before_2a:
                progress = True
            if in_place + after_2a + bounce_bytes <= effective_target:
                return True

            with self._lock:
                unreg_in_place, popped_2a = self._pop_next_idle_locked(
                    protected=protected, unreleasable=unreleasable
                )
            if unreg_in_place:
                progress = True
                continue
            if popped_2a is not None:
                progress = True
                self._demote_tier2a_copy(popped_2a)
                continue
            if close_bounce_last and self._close_bounce_ring(wait_for_users=False)[0]:
                progress = True
                continue
            return progress

    def _evict_one_for_tier2a(self, avail_2a: int | None, *, protected: set[_EntryKey]) -> bool:
        """Release one idle Tier 2a span for in-slab reuse, trim empty slabs, or evict an idle in-place entry."""
        unreleasable: set[_EntryKey] = set()
        with self._lock:
            unreg_in_place, popped_2a = self._pop_next_idle_locked(
                protected=protected, unreleasable=unreleasable
            )
        if unreg_in_place:
            return True
        if popped_2a is not None:
            # Release the span without prematurely unregistering its warm pre-pinned slab.
            self._demote_tier2a_copy(popped_2a)
            return True
        if avail_2a is not None:
            before = self._tier2a.reserved_bytes
            self._tier2a.trim_empty(avail_2a)
            if self._tier2a.reserved_bytes < before:
                return True
        return False

    def _evict_idle_for_runtime_retry(
        self, target_bytes: int, *, protected: set[_EntryKey], close_bounce: bool = True
    ) -> bool:
        """Evict an LRU batch and unregister empty Tier 2a slabs before retrying runtime capacity."""
        unreleasable: set[_EntryKey] = set()
        before_total = (
            self._in_place_pinned_bytes_atomic()
            + self._tier2a.reserved_bytes
            + self._active_bounce_bytes_off_lock()[0]
        )

        while True:
            self._tier2a.trim_empty(0)
            cur_total = (
                self._in_place_pinned_bytes_atomic()
                + self._tier2a.reserved_bytes
                + self._active_bounce_bytes_off_lock()[0]
            )
            if before_total - cur_total >= target_bytes:
                return True

            with self._lock:
                unreg_in_place, popped_2a = self._pop_next_idle_locked(
                    protected=protected, unreleasable=unreleasable
                )
            if unreg_in_place:
                continue
            if popped_2a is not None:
                self._demote_tier2a_copy(popped_2a)
                continue
            if close_bounce and self._close_bounce_ring(wait_for_users=False)[0]:
                continue
            self._tier2a.trim_empty(0)
            cur_total = (
                self._in_place_pinned_bytes_atomic()
                + self._tier2a.reserved_bytes
                + self._active_bounce_bytes_off_lock()[0]
            )
            return cur_total < before_total

    def _enforce_pin_budget(self) -> None:
        with self._lock:
            budget = self._max_pinned_bytes
            in_place = self._in_place_pinned_bytes
        if budget is None:
            return
        if self._fixed_bounce_bytes(budget) == 0:
            self._close_bounce_ring(wait_for_users=False)
        bounce_bytes = self._active_bounce_bytes_off_lock()[0]
        if in_place + self._tier2a.reserved_bytes + bounce_bytes > budget:
            self._evict_idle_for_budget(budget, protected=set(), close_bounce_last=True)

    def _enforce_budgets_if_exceeded(self) -> None:
        with self._lock:
            budget = self._max_pinned_bytes
            priv_budget = self._max_private_bytes
            in_place = self._in_place_pinned_bytes
        if budget is not None and (
            in_place + self._tier2a.reserved_bytes + self._active_bounce_bytes_off_lock()[0] > budget
        ):
            self._enforce_pin_budget()
        if priv_budget is not None and self._tier2b.reserved_bytes > priv_budget:
            self._evict_private_to_fit(priv_budget)

    def _in_place_pinned_bytes_atomic(self) -> int:
        with self._lock:
            return self._in_place_pinned_bytes

    # ------------------------------------------------------------------
    # Bounce ring lifecycle and CUDA unpinned streaming
    # ------------------------------------------------------------------

    def _is_bounce_transfer_eligible(
        self, destination: torch.Tensor, source: torch.Tensor
    ) -> bool:
        return is_bounce_transfer_eligible(
            destination, source, min_bounce_bytes=self._min_bounce_bytes
        )

    def _discard_bounce_ring(self, ring: PinnedBounceRing) -> bool:
        unreg_failed = False
        try:
            try:
                ring.close()
            except Exception as error:
                unreg_failed = True
                logger.warning(
                    "Failed to release PinnedBounceRing registration; retaining region: %s",
                    str(error),
                )
        finally:
            reg_fails = ring.registration_failures
            unreg_fails = ring.unregistration_failures
            with self._lock:
                self._retired_bounce_reg_failures += reg_fails
                self._retired_bounce_unreg_failures += unreg_fails
                self._drop_lifetime_root_if_empty_locked()
        return unreg_failed

    def _close_bounce_ring(
        self,
        *,
        wait_for_users: bool,
        expected_ring: PinnedBounceRing | None = None,
    ) -> tuple[bool, bool]:
        with self._lock:
            while self._bounce_busy or (wait_for_users and self._bounce_users > 0):
                ring = self._resources.bounce_ring
                if (expected_ring is not None and ring is not expected_ring) or (
                    not wait_for_users and ring is None
                ):
                    return False, False
                self._bounce_cv.wait()
            ring = self._resources.bounce_ring
            if (
                ring is None
                or self._bounce_users > 0
                or (expected_ring is not None and ring is not expected_ring)
            ):
                return False, False
            self._resources.bounce_ring = None
            self._bounce_busy = True

        unreg_failed = False
        try:
            unreg_failed = self._discard_bounce_ring(ring)
        finally:
            with self._lock:
                self._bounce_busy = False
                self._bounce_cv.notify_all()
                self._drop_lifetime_root_if_empty_locked()
        return True, unreg_failed

    def _release_bounce_user(self, ring: PinnedBounceRing) -> None:
        is_last_on_ring = False
        budget: int | None = None
        in_place = 0
        with self._lock:
            self._bounce_users -= 1
            if self._bounce_users == 0:
                self._bounce_cv.notify_all()
                if self._resources.bounce_ring is ring:
                    is_last_on_ring = True
                    budget = self._max_pinned_bytes
                    in_place = self._in_place_pinned_bytes
            self._drop_lifetime_root_if_empty_locked()
        if not is_last_on_ring:
            return
        if self._fixed_bounce_bytes(budget) == 0 or not ring.is_initialized:
            self._close_bounce_ring(wait_for_users=False, expected_ring=ring)
            return
        if budget is not None:
            total_bounce = self._active_bounce_bytes_off_lock()[0]
            if in_place + self._tier2a.reserved_bytes + total_bounce > budget:
                self._enforce_pin_budget()

    def _bounce_ring_fits_budget(self, ring_bytes: int) -> bool:
        for should_evict in (True, False):
            with self._lock:
                budget = self._max_pinned_bytes
                in_place = self._in_place_pinned_bytes
            if self._fixed_bounce_bytes(budget) == 0:
                return False
            if budget is None or in_place + self._tier2a.reserved_bytes + ring_bytes <= budget:
                return True
            if should_evict:
                self._evict_idle_for_budget(
                    max(0, budget - ring_bytes), protected=set(), close_bounce_last=False
                )
        return False

    def _initialize_bounce_ring_with_retry(self, ring_bytes: int) -> tuple[PinnedBounceRing, bool]:
        ring = PinnedBounceRing(
            slot_bytes=self._bounce_slot_bytes,
            num_slots=self._bounce_slots,
            min_bounce_bytes=self._min_bounce_bytes,
            backend=self._backend,
        )
        try:
            ok = ring.initialize()
            if (
                not ok
                and ring.registration_failures > 0
                and not ring.is_disabled
                and self._evict_idle_for_runtime_retry(ring_bytes, protected=set(), close_bounce=False)
            ):
                ok = ring.initialize()
            return ring, ok
        except BaseException:
            self._discard_bounce_ring(ring)
            raise

    def _create_bounce_ring_if_fits(self) -> PinnedBounceRing | None:
        ring_bytes = self._bounce_slots * self._bounce_slot_bytes
        if not self._bounce_ring_fits_budget(ring_bytes):
            return None
        ring, ok = self._initialize_bounce_ring_with_retry(ring_bytes)
        success = False
        try:
            if ok and self._bounce_ring_fits_budget(ring.reserved_bytes):
                success = True
                return ring
            return None
        finally:
            if not success:
                self._discard_bounce_ring(ring)

    def _claim_bounce_slot(self) -> tuple[str, PinnedBounceRing | None]:
        with self._lock:
            while self._bounce_busy:
                self._bounce_cv.wait()
            if self._fixed_bounce_bytes(self._max_pinned_bytes) == 0:
                return "disabled", None
            existing = self._resources.bounce_ring
            if existing is not None:
                self._bounce_users += 1
                return "ready", existing
            self._bounce_busy = True
            return "create", None

    def _rollback_unpublished_bounce_ring(self, created: PinnedBounceRing | None) -> None:
        try:
            if created is not None:
                with self._lock:
                    if self._resources.bounce_ring is created:
                        self._resources.bounce_ring = None
                        self._bounce_users = max(0, self._bounce_users - 1)
                self._discard_bounce_ring(created)
        finally:
            with self._lock:
                self._bounce_busy = False
                self._bounce_cv.notify_all()
                self._drop_lifetime_root_if_empty_locked()

    @contextmanager
    def _use_bounce_ring(self) -> Generator[PinnedBounceRing | None]:
        created_by_self = False
        ring: PinnedBounceRing | None = None
        try:
            status, existing = self._claim_bounce_slot()
            if status == "disabled":
                yield None
                return
            if status == "ready":
                ring = existing
            else:
                created: PinnedBounceRing | None = None
                try:
                    created = self._create_bounce_ring_if_fits()
                    if created is not None:
                        with self._lock:
                            if self._fixed_bounce_bytes(self._max_pinned_bytes) != 0:
                                self._resources.bounce_ring = created
                                self._bounce_users += 1
                                ring = created
                                created_by_self = True
                finally:
                    self._rollback_unpublished_bounce_ring(created if ring is None else None)
                if ring is None:
                    yield None
                    return

            if created_by_self:
                self._enforce_pin_budget()
            yield ring
        finally:
            if ring is not None:
                self._release_bounce_user(ring)

    def _is_file_tensor_bounce_eligible(
        self, destination: torch.Tensor, source: FileTensor
    ) -> bool:
        return _is_contiguous_destination_eligible(
            destination,
            device_type="cuda",
            shape=source.shape,
            dtype=source.dtype,
            nbytes=source.nbytes,
            min_bytes=self._min_bounce_bytes,
        )

    def _reap_completed_staging_locked(self) -> None:
        pending = self._resources.pending_staging
        for _ in range(len(pending)):
            event, staged = pending.popleft()
            if not event.query():
                pending.append((event, staged))

    def _record_pending_staging(self, items: Iterable[tuple[torch.cuda.Event, torch.Tensor]]) -> None:
        entries = list(items)
        if not entries:
            return
        with self._lock:
            self._reap_completed_staging_locked()
            self._resources.pending_staging.extend(entries)

    @staticmethod
    def _buffered_sync_copy(
        handle: int | io.FileIO,
        offset: int,
        length: int,
        dst_u8: torch.Tensor,
    ) -> None:
        buf = bytearray(min(length, _BUFFERED_FALLBACK_CHUNK_BYTES))
        with torch.inference_mode(False):
            chunk_t = torch.frombuffer(buf, dtype=torch.uint8)
        with memoryview(buf) as mv:
            for rel in range(0, length, len(buf)):
                chunk_len = min(len(buf), length - rel)
                _read_opened_exact(handle, offset + rel, mv[:chunk_len])
                dst_u8[rel : rel + chunk_len].copy_(chunk_t[:chunk_len], non_blocking=False)

    def _buffered_async_cuda_copy(
        self,
        handle: int | io.FileIO,
        offset: int,
        length: int,
        dst_u8: torch.Tensor,
        device: torch.device,
    ) -> None:
        inflight: deque[tuple[torch.cuda.Event, torch.Tensor, bytearray]] = deque()
        stream = torch.cuda.current_stream(device)
        try:
            for rel in range(0, length, _BUFFERED_FALLBACK_CHUNK_BYTES):
                chunk_len = min(_BUFFERED_FALLBACK_CHUNK_BYTES, length - rel)
                if len(inflight) >= _BUFFERED_FALLBACK_MAX_INFLIGHT:
                    old_ev, reuse_t, reuse_buf = inflight.popleft()
                    old_ev.synchronize()
                else:
                    reuse_buf = bytearray(chunk_len)
                    with torch.inference_mode(False):
                        reuse_t = torch.frombuffer(reuse_buf, dtype=torch.uint8)
                with memoryview(reuse_buf) as base_mv, base_mv[:chunk_len] as mv:
                    _read_opened_exact(handle, offset + rel, mv)
                transfer_priority.copy_host_to_device(dst_u8[rel : rel + chunk_len], reuse_t[:chunk_len])
                ev = torch.cuda.Event()
                ev.record(stream)
                inflight.append((ev, reuse_t, reuse_buf))
        except BaseException:
            with contextlib.suppress(Exception):
                stream.synchronize()
            inflight.clear()
            raise
        self._record_pending_staging((ev, t) for ev, t, _buf in inflight)

    def _stream_file_slice_with_ring(
        self,
        ring: PinnedBounceRing,
        destination: torch.Tensor,
        source: FileSlice,
        *,
        view_offset_bytes: int = 0,
        view_nbytes: int | None = None,
    ) -> bool:
        try:
            return ring.stream_file_slice_to_device(
                destination,
                source,
                reader=self._reader,
                view_offset_bytes=view_offset_bytes,
                view_nbytes=view_nbytes,
            )
        except BaseException:
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.current_stream(destination.device).synchronize()
            raise

    def _transfer_uncached_file_tensor_cuda_bounce(
        self,
        destination: torch.Tensor,
        source: FileTensor,
        *,
        non_blocking: bool,
    ) -> bool:
        if not self._is_file_tensor_bounce_eligible(destination, source):
            return False
        with self._use_bounce_ring() as ring:
            if ring is None:
                return False
            used = self._stream_file_slice_with_ring(ring, destination, source.slice)
            if used and not non_blocking:
                torch.cuda.current_stream(destination.device).synchronize()
            return used

    def _transfer_uncached_file_tensor(
        self,
        destination: torch.Tensor,
        source: FileTensor,
        *,
        to_cuda: bool,
        non_blocking: bool,
    ) -> None:
        if to_cuda and self._transfer_uncached_file_tensor_cuda_bounce(
            destination, source, non_blocking=non_blocking
        ):
            return
        if to_cuda:
            with self._lock:
                self._reap_completed_staging_locked()

        device_type = "cuda" if to_cuda else "cpu"
        if _is_contiguous_destination_eligible(
            destination,
            device_type=device_type,
            shape=source.shape,
            dtype=source.dtype,
            nbytes=source.nbytes,
            min_bytes=1,
        ):
            with open_verified_file_ref(source.file_ref) as handle:
                with torch.inference_mode(destination.is_inference()):
                    dst_u8 = _as_flat_uint8(destination)
                if to_cuda and non_blocking:
                    self._buffered_async_cuda_copy(
                        handle, source.slice.offset, source.nbytes, dst_u8, destination.device
                    )
                else:
                    self._buffered_sync_copy(handle, source.slice.offset, source.nbytes, dst_u8)
            return

        staged = source.read_cpu()
        if to_cuda and non_blocking:
            stream = torch.cuda.current_stream(destination.device)
            try:
                transfer_priority.copy_host_to_device(destination, staged)
                ev = torch.cuda.Event()
                ev.record(stream)
            except BaseException:
                with contextlib.suppress(Exception):
                    stream.synchronize()
                raise
            self._record_pending_staging(((ev, staged),))
            return
        destination.copy_(staged, non_blocking=False)

    def _transfer_unpinned_cuda(
        self,
        destination: torch.Tensor,
        source: torch.Tensor,
        *,
        from_private: bool,
        non_blocking: bool,
    ) -> bool:
        if not self._is_bounce_transfer_eligible(destination, source):
            return False
        source_file = None if from_private else file_slice(source)
        with self._use_bounce_ring() as ring:
            if ring is None:
                return False
            used = False
            if source_file is not None and not getattr(source_file.file, "closed", False):
                view_offset_bytes = int(source.storage_offset()) * source.element_size()
                if view_offset_bytes + source.nbytes <= source_file.length:
                    used = self._stream_file_slice_with_ring(
                        ring,
                        destination,
                        source_file,
                        view_offset_bytes=view_offset_bytes,
                        view_nbytes=source.nbytes,
                    )
            if not used:
                used = ring.copy_pageable_to_device(destination, source)
            if used and not non_blocking:
                torch.cuda.current_stream(destination.device).synchronize()
            return used

# Registrations must outlive Python references to a manager. This root
# retains managers with live registrations, private copies, or leases; idle
# owners remain weak so dropping the last owner retires its entry and
# releases empty slabs.
_live_managers: set[PinManager] = set()

host_pin_manager = PinManager()


def transfer_(destination: torch.Tensor, source: HostSource, *, non_blocking: bool) -> None:
    """Copy ``source`` into ``destination`` through the process-wide manager.

    Every host-to-device copy of a physical tensor or :class:`FileTensor` goes
    through here, so a checkpoint storage or file range pinned through a Tier 2a
    slab is read from that copy, Tier 2b / uncached checkpoint sources stream
    through the lazy ``PinnedBounceRing`` when eligible, and uncached
    ``FileTensor`` sources fall back to bounded positional buffered reads when
    bounce streaming is ineligible or unavailable. An asynchronous copy of
    pinned storage must run under a lease kept until completion, and raises
    otherwise; a synchronous copy needs none.
    """
    host_pin_manager.transfer(destination, source, non_blocking=non_blocking)


__all__ = ["HostSource", "PinLease", "PinManager", "PinStats", "TransferLease", "host_pin_manager", "transfer_"]
