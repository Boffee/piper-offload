"""Budgeted host registrations, Tier 2a/2b slab arenas, Direct I/O, and sticky bounce staging.

Use the process-wide ``host_pin_manager`` for application registrations. Its
default budgets are derived from physical RAM (and on Linux the tightest cgroup
memory limit), rounded down to whole OS pages: 70% pinned / 10% private
overflow on Linux, and 45% pinned / 30% private overflow on Windows WDDM. Set
``max_pinned_bytes`` to zero to disable registration or ``None`` to remove the
budget cap and register up to the CUDA/HIP runtime's capacity. Set
``max_private_bytes`` to independently bound Tier 2b private pageable overflow
slabs, ``0`` to disable overflow retention, or ``None`` for an unbounded
overflow pool. Construction and configuration perform no CUDA initialization.
Isolated ``PinManager`` instances can use an injected backend for testing.

Every host transfer runs under a lease, so nothing is read or written while
it could be evicted, and only transfers that repeat ask the lease to pin:
streaming/budgeted unit offloading and the relay register their storage; a
one-shot resident upload leases it pageable.

Storage without checkpoint file provenance registers in place using whole
storage byte ranges (rounded up to whole pages; distinct overlapping raw
storages are unsupported). Storage that wraps a checkpoint :class:`FileTensor`
or records a mapped :func:`file_slice` is never pinned in place: file backing
stays unmodified while Tier 2a allocates a page-aligned span inside a pre-pinned
``HostSlabArena`` filled via ``DirectFileReader`` (``O_DIRECT`` /
``FILE_FLAG_NO_BUFFERING`` with buffered fallback). Evicting an idle Tier 2a
copy under pin pressure demotes it to a Tier 2b private pageable
``HostSlabArena`` when ``max_private_bytes`` allows, and a later pinning
acquisition promotes it back in RAM without re-reading disk. Dropping the last
live owner retires the entry and releases empty slabs once active leases
close.

Transfers go through :func:`transfer_`, which reuses pre-resolved views on
open leases without acquiring the manager lock when pinned, or streams
Tier 2b / uncached checkpoint / pageable CUDA copies through a sticky lazily
initialized ``PinnedBounceRing`` when eligible (reported separately via
``stats.bounce_bytes``, disabled when ``max_pinned_bytes == 0`` or
``bounce_slots == 0``), falling back to bounded positional buffered reads for
uncached ``FileTensor`` sources. An asynchronous transfer of pinned storage
outside a lease raises, while a synchronous transfer completes cleanly.
"""

from __future__ import annotations

import contextlib
import logging
import mmap
import sys
import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Self, cast

import torch

from . import _host_memory as host_memory
from . import _transfer_priority as transfer_priority
from ._host_region import _as_flat_uint8
from ._host_registration import HostRegistrationBackend, RuntimeHostRegistration
from ._pin_stores import (
    EntryKey,
    FileKey,
    HostSource,
    Tier,
    _alloc_view_for_source,
    _buffered_async_cuda_copy,
    _buffered_sync_copy,
    _drain_pending_staging,
    _file_range_key,
    _FileCache,
    _FileEntry,
    _InPlaceEntry,
    _InPlacePool,
    _page_rounded,
    _PreparedFileCopy,
)
from .checkpoint import file_slice
from .file_tensor import FileSlice, FileTensor, open_verified_file_ref
from .host_arena import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_MIN_BOUNCE_BYTES,
    DEFAULT_SLAB_BYTES,
    AllocFailure,
    ArenaAllocation,
    PinnedBounceRing,
    _is_contiguous_destination_eligible,
    is_bounce_transfer_eligible,
)

logger = logging.getLogger(__name__)

_DEFAULT_PIN_BUDGET = host_memory.default_pin_budget()
_DEFAULT_PRIVATE_BUDGET = host_memory.default_private_budget()


def _validate_int(value: int | None, name: str, *, allow_none: bool = False, positive: bool = False) -> None:
    if value is None:
        if allow_none:
            return
        raise ValueError(f"{name} must be >= 0")
    min_val = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        msg = f"{name} must be a positive integer" if positive else f"{name} must be >= 0"
        raise ValueError(msg)
    if positive and value % mmap.PAGESIZE != 0:
        raise ValueError(f"{name} must be a multiple of {mmap.PAGESIZE}")


class _TrackedRLock:
    """Reentrant lock tracking current-thread ownership for safe GC finalizer deferral."""

    __slots__ = ("_depth", "_lock", "_owner")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._owner: int | None = None
        self._depth = 0

    def is_owned(self) -> bool:
        return self._owner == threading.get_ident() and self._depth > 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        ok = (
            self._lock.acquire(blocking=blocking)
            if timeout < 0
            else self._lock.acquire(blocking=blocking, timeout=timeout)
        )
        if ok:
            self._owner = threading.get_ident()
            self._depth += 1
        return ok

    def release(self) -> None:
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def _is_owned(self) -> bool:
        return self.is_owned()

    def _release_save(self) -> tuple[Any, int | None, int]:
        state = (self._lock._release_save(), self._owner, self._depth)  # type: ignore[attr-defined]
        self._owner = None
        self._depth = 0
        return state

    def _acquire_restore(self, state: tuple[Any, int | None, int]) -> None:
        inner, owner, depth = state
        self._lock._acquire_restore(inner)  # type: ignore[attr-defined]
        self._owner = owner
        self._depth = depth

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


@dataclass(frozen=True, slots=True)
class PinStats:
    """Registration counts and host memory accounting across Tier 2a, Tier 2b, and bounce ring.

    ``pinned_bytes`` equals in-place pinned OS pages (page-rounded) plus
    ``copy_bytes`` (Tier 2a pinned slab reservation). ``bounce_bytes`` reports
    the sticky ``PinnedBounceRing`` reservation separately, and
    ``private_copy_bytes`` counts Tier 2b private pageable slab reservations under
    ``max_private_bytes``.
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


@dataclass(slots=True)
class _Request:
    size: int
    storage: torch.UntypedStorage | None
    source_slice: FileSlice | None
    tensors: list[HostSource]


@dataclass(slots=True)
class _LeaseState:
    pinned: deque[_InPlaceEntry | _FileEntry]
    private: deque[_FileEntry]
    pageable: deque[EntryKey]
    tensors: tuple[HostSource, ...]
    view_ids: deque[int]


@dataclass(slots=True)
class _AcquireState:
    requests: dict[EntryKey, _Request]
    held_pinned: dict[EntryKey, _InPlaceEntry | _FileEntry] = field(default_factory=dict)
    held_private: dict[FileKey, _FileEntry] = field(default_factory=dict)
    created: list[_InPlaceEntry | _FileEntry] = field(default_factory=list)
    pageable_keys: list[EntryKey] = field(default_factory=list)
    in_place_misses: list[tuple[int, _Request]] = field(default_factory=list)
    promote_items: list[tuple[_FileEntry, _Request]] = field(default_factory=list)
    cold_misses: list[tuple[FileKey, _Request]] = field(default_factory=list)
    unpromoted_holds: list[_FileEntry] = field(default_factory=list)
    prepared_cold: list[_PreparedFileCopy] = field(default_factory=list)
    tracked_in_flight: list[EntryKey] = field(default_factory=list)
    protected: set[EntryKey] = field(default_factory=set)


@dataclass(slots=True)
class _ManagerResources:
    """GC-safe owner holding native resources without a back-reference to ``PinManager``."""

    backend: HostRegistrationBackend
    file_cache: Any = None
    bounce_ring: PinnedBounceRing | None = None
    bounce_ring_closing: bool = False
    pending_staging: deque[tuple[torch.cuda.Event, torch.Tensor]] = field(default_factory=deque)


class _BackendProxy:
    """Forward registration calls to ``_ManagerResources.backend`` without cycling to ``PinManager``."""

    __slots__ = ("_resources",)

    def __init__(self, resources: _ManagerResources) -> None:
        self._resources = resources

    def register(self, pointer: int, size: int) -> bool:
        return self._resources.backend.register(pointer, size)

    def unregister(self, pointer: int) -> None:
        self._resources.backend.unregister(pointer)


def _finalize_manager_resources(res: _ManagerResources) -> None:
    with contextlib.suppress(Exception):
        _drain_pending_staging(res.pending_staging)
    fc = res.file_cache
    if fc is not None:
        with contextlib.suppress(Exception):
            fc.reader.close()
    if res.bounce_ring is not None:
        with contextlib.suppress(Exception):
            res.bounce_ring.close()
        res.bounce_ring = None
    if fc is not None:
        with contextlib.suppress(Exception):
            fc.tier2b.close()
        with contextlib.suppress(Exception):
            fc.tier2a.close()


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
        """Close once the owner has observed the transfer complete; idempotent."""
        if self._lease is None:
            return
        self._lease.close()
        self._lease = None
        self._device = None


class PinManager:
    """Own in-place host registrations, Tier 2a/2b checkpoint arenas, Direct I/O, and sticky bounce ring.

    A finite ``max_pinned_bytes`` bounds pinned pages across in-place
    registrations and Tier 2a checkpoint slabs; ``None`` removes the ceiling
    and evicts idle registrations when the CUDA/HIP runtime refuses capacity.
    An independent ``max_private_bytes`` bounds Tier 2b private pageable overflow
    slabs (``0`` disables Tier 2b, ``None`` removes its cap). The optional
    sticky ``PinnedBounceRing`` is accounted separately in ``stats.bounce_bytes``
    and is closed on ``clear()`` or when ``max_pinned_bytes == 0``.

    Lock ordering: ``_ops_lock -> _lock`` (and never hold ``_lock`` across
    backend, arena, Direct I/O, or bounce-ring calls).
    """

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
        _validate_int(max_pinned_bytes, "max_pinned_bytes", allow_none=True)
        _validate_int(max_private_bytes, "max_private_bytes", allow_none=True)
        _validate_int(bounce_slots, "bounce_slots")
        _validate_int(min_bounce_bytes, "min_bounce_bytes")
        _validate_int(slab_bytes, "slab_bytes", positive=True)
        _validate_int(bounce_slot_bytes, "bounce_slot_bytes", positive=True)

        self._max_pinned_bytes = max_pinned_bytes
        self._max_private_bytes = max_private_bytes
        self._slab_bytes = slab_bytes
        self._bounce_slots = bounce_slots
        self._bounce_slot_bytes = bounce_slot_bytes
        self._min_bounce_bytes = min_bounce_bytes

        self._ops_lock = threading.Lock()
        self._ops_owner: int | None = None
        self._lock = _TrackedRLock()
        self._in_flight_keys: set[EntryKey] = set()
        self._in_flight_cv = threading.Condition(cast(threading.RLock, self._lock))

        self._in_place = _InPlacePool(self._lock)
        resolved_backend = backend if backend is not None else RuntimeHostRegistration()
        self._resources = _ManagerResources(backend=resolved_backend)
        self._backend_proxy = _BackendProxy(self._resources)
        self._file_cache = _FileCache(
            slab_bytes=slab_bytes,
            backend=cast(HostRegistrationBackend, self._backend_proxy),
        )
        self._resources.file_cache = self._file_cache
        self._reader = self._file_cache.reader
        self._tier2a = self._file_cache.tier2a
        self._tier2b = self._file_cache.tier2b

        # Both idle LRUs are strictly idle-only: entries live here iff leases == 0 and not retired.
        self._pinned_lru: OrderedDict[EntryKey, _InPlaceEntry | _FileEntry] = OrderedDict()
        self._private_lru: OrderedDict[FileKey, _FileEntry] = OrderedDict()
        self._pageable: dict[EntryKey, tuple[int, int]] = {}
        self._deferred_retire: deque[_InPlaceEntry | _FileEntry] = deque()
        self._deferred_budget_check = False

        self._leases: dict[int, _LeaseState] = {}
        self._leased_views: dict[int, tuple[torch.Tensor, int, bool]] = {}
        self._next_lease = 0
        self._retired_bounce_reg_failures = 0
        self._retired_bounce_unreg_failures = 0

        self._finalizer: weakref.finalize[[_ManagerResources], Any] = weakref.finalize(
            self, _finalize_manager_resources, self._resources
        )
        self._finalizer.atexit = False

    @property
    def _backend(self) -> HostRegistrationBackend:
        return self._resources.backend

    @_backend.setter
    def _backend(self, value: HostRegistrationBackend) -> None:
        self._resources.backend = value

    # ------------------------------------------------------------------
    # Outer ops serialization and deadlock-free GC retirement
    # ------------------------------------------------------------------

    @contextmanager
    def _ops_scope(self, capture_enter_failed: list[int] | None = None) -> Generator[None]:
        """Serialize slow-path mutations and drain any GC-deferred retirements on exit."""
        self._ops_lock.acquire()
        self._ops_owner = threading.get_ident()
        try:
            enter_failed = self._drain_deferred_retire_under_ops()
            if capture_enter_failed is not None:
                capture_enter_failed.append(enter_failed)
            yield
        finally:
            try:
                self._drain_deferred_retire_under_ops()
                with self._lock:
                    run_budget = self._deferred_budget_check
                    if run_budget and sys.exc_info()[0] is None:
                        self._deferred_budget_check = False
                    else:
                        run_budget = False
                if run_budget:
                    self._enforce_budgets_under_ops()
                    self._drain_deferred_retire_under_ops()
            finally:
                self._ops_owner = None
                self._ops_lock.release()
                with self._lock:
                    has_more = bool(self._deferred_retire)
                if has_more and not self._lock.is_owned():
                    self._try_drain_deferred_retire()

    def _try_drain_deferred_retire(self) -> None:
        while self._ops_lock.acquire(blocking=False):
            self._ops_owner = threading.get_ident()
            try:
                self._drain_deferred_retire_under_ops()
            finally:
                self._ops_owner = None
                self._ops_lock.release()
            with self._lock:
                if not self._deferred_retire:
                    return

    def _drain_deferred_retire_under_ops(self) -> int:
        failed = 0
        had_2a = False
        had_2b = False
        pending: deque[_InPlaceEntry | _FileEntry] = deque()
        try:
            while True:
                with self._lock:
                    if not self._deferred_retire:
                        break
                    pending.extend(self._deferred_retire)
                    self._deferred_retire.clear()
                while pending:
                    entry = pending[0]
                    if isinstance(entry, _InPlaceEntry):
                        failed += int(not self._in_place.unregister_detached(self._backend, entry))
                    else:
                        had_2a = had_2a or entry.tier is Tier.PINNED
                        had_2b = had_2b or entry.tier is Tier.PRIVATE
                        entry.alloc.release()
                    pending.popleft()
        finally:
            if pending:
                with self._lock:
                    self._deferred_retire.extendleft(reversed(pending))
                    self._drop_lifetime_root_if_empty_locked()
        try:
            if had_2a:
                failed += self._tier2a.trim_empty(0)
        finally:
            try:
                if had_2b:
                    self._tier2b.trim_empty(0)
            finally:
                with self._lock:
                    self._drop_lifetime_root_if_empty_locked()
        return failed

    def _detach_retired_entry_locked(self, entry: _InPlaceEntry | _FileEntry) -> bool:
        if isinstance(entry, _InPlaceEntry):
            self._pinned_lru.pop(entry.pointer, None)
            if not self._in_place.detach_locked(entry):
                return False
        else:
            self._pinned_lru.pop(entry.key, None)
            self._private_lru.pop(entry.key, None)
            if self._file_cache.detach_locked(entry) is None:
                return False
        self._deferred_retire.append(entry)
        _live_managers.add(self)
        return True

    def _drop_lifetime_root_if_empty_locked(self) -> None:
        if (
            not self._in_place.entries
            and not self._file_cache.entries
            and not self._leases
            and not self._pageable
            and not self._deferred_retire
            and self._resources.bounce_ring is None
            and not self._resources.pending_staging
        ):
            _live_managers.discard(self)

    # ------------------------------------------------------------------
    # Properties & Stats
    # ------------------------------------------------------------------

    @property
    def max_pinned_bytes(self) -> int | None:
        with self._lock:
            return self._max_pinned_bytes

    @max_pinned_bytes.setter
    def max_pinned_bytes(self, value: int | None) -> None:
        """Set the pin budget, or ``None`` to register up to the runtime's capacity."""
        _validate_int(value, "max_pinned_bytes", allow_none=True)
        with self._ops_scope():
            with self._lock:
                self._max_pinned_bytes = value
            if value is not None:
                self._evict_pinned_to_fit_under_ops(value)
            if value == 0:
                self._close_bounce_ring_under_ops()

    @property
    def max_private_bytes(self) -> int | None:
        with self._lock:
            return self._max_private_bytes

    @max_private_bytes.setter
    def max_private_bytes(self, value: int | None) -> None:
        """Set the Tier 2b private overflow budget, ``0`` to disable, or ``None`` for unbounded."""
        _validate_int(value, "max_private_bytes", allow_none=True)
        with self._ops_scope():
            with self._lock:
                self._max_private_bytes = value
            if value is not None:
                self._evict_private_to_fit_under_ops(value)

    @property
    def stats(self) -> PinStats:
        with self._lock:
            max_pinned = self._max_pinned_bytes
            max_private = self._max_private_bytes
            in_place = self._in_place.pinned_bytes
            registrations = len(self._in_place.entries) + self._file_cache.pinned_count
            idle = len(self._pinned_lru)
            active_leases = len(self._leases)
            in_place_reg_fails = self._in_place.registration_failures
            in_place_unreg_fails = self._in_place.unregistration_failures
            ring = self._resources.bounce_ring
            retired_bounce_reg = self._retired_bounce_reg_failures
            retired_bounce_unreg = self._retired_bounce_unreg_failures

        tier2a_stats = self._tier2a.stats
        tier2b_stats = self._tier2b.stats
        bounce_reserved = 0 if ring is None else ring.reserved_bytes
        bounce_reg_fails = retired_bounce_reg + (0 if ring is None else ring.registration_failures)
        bounce_unreg_fails = retired_bounce_unreg + (0 if ring is None else ring.unregistration_failures)
        copy_bytes = tier2a_stats.reserved_bytes
        return PinStats(
            max_pinned_bytes=max_pinned,
            pinned_bytes=in_place + copy_bytes,
            registrations=registrations,
            idle_registrations=idle,
            active_leases=active_leases,
            registration_failures=in_place_reg_fails + tier2a_stats.registration_failures + bounce_reg_fails,
            unregistration_failures=(
                in_place_unreg_fails + tier2a_stats.unregistration_failures + bounce_unreg_fails
            ),
            copy_bytes=copy_bytes,
            max_private_bytes=max_private,
            private_copy_bytes=tier2b_stats.reserved_bytes,
            bounce_bytes=bounce_reserved,
        )

    # ------------------------------------------------------------------
    # Request parsing, validation, lookups, and weakref owner tracking
    # ------------------------------------------------------------------

    @staticmethod
    def _requests(tensors: Iterable[HostSource]) -> dict[EntryKey, _Request]:
        requests: dict[EntryKey, _Request] = {}
        seen: set[int] = set()
        for item in tensors:
            if isinstance(item, FileTensor):
                if id(item) in seen or item.nbytes == 0:
                    continue
                seen.add(id(item))
                key: EntryKey = _file_range_key(item)
                req = requests.get(key)
                if req is None:
                    requests[key] = _Request(item.nbytes, None, item.slice, [item])
                else:
                    req.tensors.append(item)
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
            req = requests.get(pointer)
            if req is None:
                requests[pointer] = _Request(storage.nbytes(), storage, file_slice(storage), [item])
            elif req.size != storage.nbytes():
                raise ValueError("Overlapping host storage ranges must use views of one storage")
            else:
                req.tensors.append(item)
        return requests

    def _entry_locked(self, key: EntryKey) -> _InPlaceEntry | _FileEntry | None:
        if isinstance(key, int):
            entry = self._in_place.entries.get(key)
            if entry is not None:
                return entry
        return self._file_cache.entries.get(key)

    def _pinned_entry_locked(self, key: EntryKey) -> _InPlaceEntry | _FileEntry | None:
        if isinstance(key, int):
            entry = self._in_place.entries.get(key)
            if entry is not None:
                return entry
        cand = self._file_cache.entries.get(key)
        return cand if cand is not None and cand.tier is Tier.PINNED else None

    def _validate_sizes_locked(self, requests: dict[EntryKey, _Request]) -> None:
        for key, req in requests.items():
            if not isinstance(key, int):
                continue
            self._in_place.validate_size(key, req.size)
            self._file_cache.validate_size(key, req.size)
            pageable = self._pageable.get(key)
            if pageable is not None and pageable[0] != req.size:
                raise ValueError("Overlapping host storage ranges must use views of one storage")

    def _make_owner_gone_callback(
        self, entry: _InPlaceEntry | _FileEntry, tid: int
    ) -> Callable[[weakref.ReferenceType[HostSource]], None]:
        manager_ref = weakref.ref(self)
        entry_ref = weakref.ref(entry)

        def owner_gone(dead_ref: weakref.ReferenceType[HostSource]) -> None:
            manager, live_entry = manager_ref(), entry_ref()
            if manager is None or live_entry is None:
                return
            detached = False
            already_owned = manager._lock.is_owned()
            with manager._lock:
                if live_entry.owners.get(tid) is dead_ref:
                    del live_entry.owners[tid]
                if live_entry.owners:
                    return
                live_entry.retired = True
                if live_entry.leases > 0:
                    return
                detached = manager._detach_retired_entry_locked(live_entry)
                manager._drop_lifetime_root_if_empty_locked()
            if detached and not already_owned and manager._ops_owner != threading.get_ident():
                manager._try_drain_deferred_retire()

        return owner_gone

    def _register_owners_locked(
        self, entry: _InPlaceEntry | _FileEntry, sources: Sequence[HostSource]
    ) -> None:
        owners = entry.owners
        for source in sources:
            tid = id(source)
            existing = owners.get(tid)
            if existing is not None and existing() is source:
                continue
            owners[tid] = weakref.ref(source, self._make_owner_gone_callback(entry, tid))
        if owners:
            entry.retired = False

    def _hold_pinned_locked(
        self,
        entry: _InPlaceEntry | _FileEntry,
        sources: Sequence[HostSource],
        held_pinned: dict[EntryKey, _InPlaceEntry | _FileEntry],
    ) -> None:
        entry.leases += 1
        entry.pin_leases += 1
        self._pinned_lru.pop(entry.key, None)
        self._register_owners_locked(entry, sources)
        held_pinned[entry.key] = entry

    def _hold_pageable_locked(self, key: EntryKey, size: int) -> int:
        prev = self._pageable.get(key)
        count = 1 if prev is None else prev[1] + 1
        self._pageable[key] = (size, count)
        return count

    def _release_pageable_locked(self, keys: Iterable[EntryKey]) -> None:
        for key in keys:
            size, count = self._pageable[key]
            if count > 1:
                self._pageable[key] = (size, count - 1)
            else:
                del self._pageable[key]

    def _hold_private_if_available_locked(
        self,
        keys: Sequence[EntryKey],
        requests: dict[EntryKey, _Request],
        held_private: dict[FileKey, _FileEntry],
    ) -> None:
        for key in keys:
            entry = self._file_cache.entries.get(key)
            req = requests[key]
            if (
                entry is not None
                and entry.tier is Tier.PRIVATE
                and entry.size == req.size
                and (not entry.retired or entry.leases > 0)
            ):
                entry.leases += 1
                self._private_lru.pop(key, None)
                self._register_owners_locked(entry, req.tensors)
                held_private[key] = entry

    # ------------------------------------------------------------------
    # Lease view construction, commit, and close
    # ------------------------------------------------------------------

    @staticmethod
    def _build_lease_views_off_lock(state: _AcquireState) -> dict[int, torch.Tensor]:
        built: dict[int, torch.Tensor] = {}
        for key, req in state.requests.items():
            pinned = state.held_pinned.get(key)
            entry = pinned if isinstance(pinned, _FileEntry) else state.held_private.get(key)
            if not isinstance(entry, _FileEntry):
                continue
            alloc = entry.alloc
            for source in req.tensors:
                tid = id(source)
                if tid not in built:
                    built[tid] = _alloc_view_for_source(alloc, source)
        return built

    def _commit_lease_locked(
        self, state: _AcquireState, built_views: dict[int, torch.Tensor]
    ) -> PinLease:
        lease_key = self._next_lease
        self._next_lease += 1
        pageable_keys = tuple(key for key in state.requests if key not in state.held_pinned)
        registered_bytes = sum(e.size for e in state.held_pinned.values())
        pageable_bytes = sum(state.requests[key].size for key in pageable_keys)

        prepared: list[tuple[int, tuple[torch.Tensor, int, bool]]] = []
        view_ids: deque[int] = deque()
        for key, req in state.requests.items():
            is_pinned = key in state.held_pinned
            for source in req.tensors:
                tid = id(source)
                prev = self._leased_views.get(tid)
                if prev is not None:
                    prepared.append((tid, (prev[0], prev[1] + 1, prev[2])))
                    view_ids.append(tid)
                elif tid in built_views:
                    prepared.append((tid, (built_views[tid], 1, is_pinned)))
                    view_ids.append(tid)
                elif isinstance(source, torch.Tensor):
                    prepared.append((tid, (source, 1, is_pinned)))
                    view_ids.append(tid)

        lease_state = _LeaseState(
            pinned=deque(state.held_pinned.values()),
            private=deque(state.held_private.values()),
            pageable=deque(pageable_keys),
            tensors=tuple(src for req in state.requests.values() for src in req.tensors),
            view_ids=view_ids,
        )
        lease = PinLease(self, lease_key, registered_bytes, pageable_bytes)
        for tid, committed in prepared:
            self._leased_views[tid] = committed
        built_views.clear()
        self._leases[lease_key] = lease_state
        _live_managers.add(self)
        return lease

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

    def _release_entries_locked(
        self,
        entries: deque[_InPlaceEntry | _FileEntry] | deque[_FileEntry],
        *,
        from_pin_lease: bool,
    ) -> None:
        while entries:
            entry = entries.popleft()
            entry.leases -= 1
            if from_pin_lease:
                assert entry.pin_leases > 0
                entry.pin_leases -= 1
            assert entry.leases >= entry.pin_leases
            if entry.leases == 0:
                if entry.retired:
                    self._detach_retired_entry_locked(entry)
                elif isinstance(entry, _FileEntry) and entry.tier is Tier.PRIVATE:
                    self._private_lru[entry.key] = entry
                    self._private_lru.move_to_end(entry.key)
                else:
                    self._pinned_lru[entry.key] = entry
                    self._pinned_lru.move_to_end(entry.key)

    def _finish_lease_off_lock(self, state: _AcquireState) -> tuple[PinLease, bool]:
        built_views = self._build_lease_views_off_lock(state)
        try:
            with self._lock:
                lease = self._commit_lease_locked(state, built_views)
                needs_cleanup = bool(self._deferred_retire or self._deferred_budget_check)
                return lease, needs_cleanup
        finally:
            built_views.clear()

    def _needs_post_close_ops(self) -> bool:
        with self._lock:
            if self._deferred_retire or self._deferred_budget_check:
                return True
            pin_budget = self._max_pinned_bytes
            priv_budget = self._max_private_bytes
            in_place = self._in_place.pinned_bytes
        if pin_budget is not None and in_place + self._tier2a.reserved_bytes > pin_budget:
            return True
        return priv_budget is not None and self._tier2b.reserved_bytes > priv_budget

    def _post_release_cleanup(self) -> None:
        if self._ops_owner != threading.get_ident() and self._needs_post_close_ops():
            with self._ops_scope():
                with self._lock:
                    self._deferred_budget_check = False
                self._enforce_budgets_under_ops()

    def _close_lease(self, key: int) -> None:
        released_state: _LeaseState | None = None
        closed = False
        already_owned = self._lock.is_owned()
        try:
            with self._lock:
                state = self._leases.get(key)
                if state is None:
                    return
                try:
                    self._release_views_locked(state.view_ids)
                    while state.pageable:
                        self._release_pageable_locked((state.pageable.popleft(),))
                    self._release_entries_locked(state.private, from_pin_lease=False)
                    self._release_entries_locked(state.pinned, from_pin_lease=True)
                    released_state = self._leases.pop(key)
                    closed = True
                    if already_owned or self._ops_owner == threading.get_ident():
                        self._deferred_budget_check = True
                finally:
                    self._drop_lifetime_root_if_empty_locked()
        finally:
            if released_state is not None:
                # Drop strong references off self._lock so final owner_gone callbacks
                # cannot fire re-entrantly under self._lock.
                released_state.tensors = ()

        if closed and not already_owned:
            self._post_release_cleanup()

    # ------------------------------------------------------------------
    # Eviction and budget enforcement (strictly under _ops_lock)
    # ------------------------------------------------------------------

    def _pinned_bytes_atomic(self) -> int:
        with self._lock:
            in_place = self._in_place.pinned_bytes
        return in_place + self._tier2a.reserved_bytes

    def _evict_one_private_under_ops(self) -> bool:
        popped: _FileEntry | None = None
        with self._lock:
            while self._private_lru:
                _, candidate = self._private_lru.popitem(last=False)
                assert candidate.leases == 0
                if self._file_cache.detach_locked(candidate) is not None:
                    popped = candidate
                    break
            self._drop_lifetime_root_if_empty_locked()
        if popped is None:
            return False
        popped.alloc.release()
        return True

    def _evict_private_to_fit_under_ops(self, target_bytes: int) -> bool:
        cur_priv = self._max_private_bytes
        effective = target_bytes if cur_priv is None else min(target_bytes, cur_priv)
        while True:
            self._tier2b.trim_empty(effective)
            if self._tier2b.reserved_bytes <= effective:
                return True
            if not self._evict_one_private_under_ops():
                return False

    def _pop_one_pinned_idle_locked(
        self, protected: AbstractSet[EntryKey], priv_budget: int | None
    ) -> tuple[_InPlaceEntry | None, ArenaAllocation | None, _FileEntry | None]:
        while self._pinned_lru:
            key = next((k for k in self._pinned_lru if k not in protected), None)
            if key is None:
                return None, None, None
            entry = self._pinned_lru.pop(key)
            assert entry.leases == 0
            if isinstance(entry, _InPlaceEntry):
                if self._in_place.detach_locked(entry):
                    self._drop_lifetime_root_if_empty_locked()
                    return entry, None, None
                continue
            should_demote = (
                not entry.retired
                and priv_budget != 0
                and (priv_budget is None or _page_rounded(entry.size) <= priv_budget)
            )
            if not should_demote:
                drop_2a = self._file_cache.detach_locked(entry)
                self._drop_lifetime_root_if_empty_locked()
                if drop_2a is not None:
                    return None, drop_2a, None
                continue
            entry.leases += 1
            return None, None, entry
        return None, None, None

    def _finish_demote_locked(
        self, entry: _FileEntry, priv_alloc: ArenaAllocation | None
    ) -> tuple[ArenaAllocation | None, ArenaAllocation | None]:
        entry.leases -= 1
        if entry.leases > 0:
            self._drop_lifetime_root_if_empty_locked()
            return None, priv_alloc
        if priv_alloc is not None and not entry.retired and self._file_cache.entries.get(entry.key) is entry:
            release_2a = entry.alloc
            entry.alloc = priv_alloc
            self._file_cache.set_tier_locked(entry, Tier.PRIVATE)
            self._private_lru[entry.key] = entry
            self._private_lru.move_to_end(entry.key)
            self._drop_lifetime_root_if_empty_locked()
            return release_2a, None
        # Idle entry has already left _pinned_lru: detach unconditionally so it is never stranded.
        release_2a = self._file_cache.detach_locked(entry)
        self._drop_lifetime_root_if_empty_locked()
        return release_2a, priv_alloc

    def _demote_tier2a_under_ops(self, entry: _FileEntry, priv_budget: int | None) -> None:
        priv_alloc: ArenaAllocation | None = None
        discard_priv: ArenaAllocation | None = None
        release_2a: ArenaAllocation | None = None
        try:
            priv_alloc = self._file_cache.demote_to_private_alloc(
                entry.alloc,
                entry.size,
                max_private_bytes=priv_budget,
                evict_one_private=self._evict_one_private_under_ops,
            )
            with self._lock:
                release_2a, discard_priv = self._finish_demote_locked(entry, priv_alloc)
                priv_alloc = None
        except BaseException:
            detach_on_abort: ArenaAllocation | None = None
            with self._lock:
                entry.leases -= 1
                if entry.leases == 0:
                    if entry.retired or self._file_cache.entries.get(entry.key) is not entry:
                        detach_on_abort = self._file_cache.detach_locked(entry)
                    else:
                        self._pinned_lru[entry.key] = entry
                        self._pinned_lru.move_to_end(entry.key)
                self._drop_lifetime_root_if_empty_locked()
            if detach_on_abort is not None:
                detach_on_abort.release()
                self._tier2a.trim_empty(0)
            raise
        finally:
            unused_priv = priv_alloc if priv_alloc is not None else discard_priv
            if unused_priv is not None:
                unused_priv.release()
                self._tier2b.trim_empty(0)
            if release_2a is not None:
                release_2a.release()

    def _evict_one_pinned_idle_under_ops(self, *, protected: AbstractSet[EntryKey]) -> bool:
        with self._lock:
            priv_budget = self._max_private_bytes
            in_place_entry, drop_2a, demote_entry = self._pop_one_pinned_idle_locked(
                protected, priv_budget
            )
        if in_place_entry is not None:
            completed = False
            try:
                self._in_place.unregister_detached(self._backend, in_place_entry)
                completed = True
            finally:
                if not completed:
                    with self._lock:
                        self._deferred_retire.append(in_place_entry)
                        _live_managers.add(self)
            return True
        if drop_2a is not None:
            drop_2a.release()
            return True
        if demote_entry is None:
            return False
        self._demote_tier2a_under_ops(demote_entry, priv_budget)
        return True

    def _evict_pinned_to_fit_under_ops(
        self, target_pinned: int, *, protected: AbstractSet[EntryKey] = frozenset()
    ) -> bool:
        cur_budget = self._max_pinned_bytes
        effective = target_pinned if cur_budget is None else min(target_pinned, cur_budget)
        while True:
            with self._lock:
                in_place = self._in_place.pinned_bytes
            self._tier2a.trim_empty(max(0, effective - in_place))
            if in_place + self._tier2a.reserved_bytes <= effective:
                return True
            if not self._evict_one_pinned_idle_under_ops(protected=protected):
                return False

    def _evict_for_runtime_retry_under_ops(
        self, target_bytes: int, *, protected: AbstractSet[EntryKey]
    ) -> bool:
        before = self._pinned_bytes_atomic()
        while True:
            self._tier2a.trim_empty(0)
            cur = self._pinned_bytes_atomic()
            if before - cur >= target_bytes:
                return True
            if not self._evict_one_pinned_idle_under_ops(protected=protected):
                self._tier2a.trim_empty(0)
                return self._pinned_bytes_atomic() < before

    def _enforce_budgets_under_ops(self) -> None:
        pin_budget = self._max_pinned_bytes
        priv_budget = self._max_private_bytes
        if pin_budget is not None and self._pinned_bytes_atomic() > pin_budget:
            self._evict_pinned_to_fit_under_ops(pin_budget)
        if priv_budget is not None and self._tier2b.reserved_bytes > priv_budget:
            self._evict_private_to_fit_under_ops(priv_budget)

    # ------------------------------------------------------------------
    # Acquisition (fast path vs _ops_lock slow path)
    # ------------------------------------------------------------------

    def _try_fast_acquire_locked(
        self, requests: dict[EntryKey, _Request], *, pin: bool
    ) -> _AcquireState | None:
        self._validate_sizes_locked(requests)
        state = _AcquireState(requests=requests)

        if not pin or self._max_pinned_bytes == 0:
            while not self._in_flight_keys.isdisjoint(requests):
                self._in_flight_cv.wait()
            self._validate_sizes_locked(requests)
            for key, req in requests.items():
                pinned = self._pinned_entry_locked(key)
                if pinned is not None:
                    self._hold_pinned_locked(pinned, req.tensors, state.held_pinned)
                else:
                    self._hold_pageable_locked(key, req.size)
                    state.pageable_keys.append(key)
            self._hold_private_if_available_locked(state.pageable_keys, requests, state.held_private)
            return state

        if not self._in_flight_keys.isdisjoint(requests):
            return None
        matched: list[tuple[_InPlaceEntry | _FileEntry, _Request]] = []
        for key, req in requests.items():
            entry = self._pinned_entry_locked(key)
            if entry is None or entry.size != req.size:
                return None
            matched.append((entry, req))
        for entry, req in matched:
            self._hold_pinned_locked(entry, req.tensors, state.held_pinned)
        return state

    def _alloc_tier2a_span_under_ops(
        self, size: int, *, protected: AbstractSet[EntryKey]
    ) -> tuple[ArenaAllocation | None, bool]:
        aligned_size = _page_rounded(size)
        budget = self._max_pinned_bytes
        while True:
            if budget == 0:
                return None, False
            with self._lock:
                in_place = self._in_place.pinned_bytes
            avail_2a = None if budget is None else max(0, budget - in_place)
            if avail_2a is not None and aligned_size > avail_2a:
                if not self._evict_one_pinned_idle_under_ops(protected=protected):
                    return None, False
                continue

            result = self._tier2a.try_allocate(size, max_bytes=avail_2a)
            if result.allocation is not None:
                return result.allocation, False
            if result.failure in (AllocFailure.REFUSED, AllocFailure.OS_OOM):
                return None, False
            if result.failure is AllocFailure.BUDGET:
                if self._evict_one_pinned_idle_under_ops(protected=protected):
                    continue
                return None, False
            if self._evict_for_runtime_retry_under_ops(aligned_size, protected=protected):
                continue
            return None, True

    def _clear_in_flight_locked(self, keys: Iterable[EntryKey]) -> None:
        removed = False
        for key in keys:
            if key in self._in_flight_keys:
                self._in_flight_keys.discard(key)
                removed = True
        if removed:
            self._in_flight_cv.notify_all()

    def _classify_slow_misses_locked(self, state: _AcquireState) -> None:
        self._validate_sizes_locked(state.requests)
        for key, req in state.requests.items():
            entry = self._entry_locked(key)
            if entry is not None and (isinstance(entry, _InPlaceEntry) or entry.tier is Tier.PINNED):
                self._hold_pinned_locked(entry, req.tensors, state.held_pinned)
                continue

            pageable_count = self._hold_pageable_locked(key, req.size)
            state.pageable_keys.append(key)
            if pageable_count > 1 or self._max_pinned_bytes == 0:
                continue
            if req.source_slice is None:
                assert isinstance(key, int)
                state.in_place_misses.append((key, req))
            elif (
                isinstance(entry, _FileEntry)
                and entry.tier is Tier.PRIVATE
                and entry.leases == 0
                and not entry.retired
            ):
                entry.leases += 1
                self._private_lru.pop(key, None)
                state.promote_items.append((entry, req))
            elif entry is None:
                state.cold_misses.append((key, req))
            else:
                continue
            self._in_flight_keys.add(key)
            state.tracked_in_flight.append(key)

        state.protected.update(state.held_pinned)
        state.protected.update(state.tracked_in_flight)

    def _acquire_in_place_misses_under_ops(self, state: _AcquireState) -> bool:
        budget = self._max_pinned_bytes
        for idx, (pointer, req) in enumerate(state.in_place_misses):
            charged = _page_rounded(req.size)
            fits = budget != 0 and (budget is None or charged <= budget)
            if fits and budget is not None and self._pinned_bytes_atomic() + charged > budget:
                self._evict_pinned_to_fit_under_ops(budget - charged, protected=state.protected)
                fits = self._pinned_bytes_atomic() + charged <= budget

            if not fits:
                with self._lock:
                    self._clear_in_flight_locked((pointer,))
                continue

            status = self._in_place.register_with_retry(
                self._backend,
                pointer,
                req.size,
                on_capacity_retry=lambda target: self._evict_for_runtime_retry_under_ops(
                    target, protected=state.protected
                ),
            )
            with self._lock:
                self._clear_in_flight_locked((pointer,))
                if status == "ok":
                    assert req.storage is not None
                    entry = self._in_place.commit_entry_locked(pointer, req.size, req.storage)
                    self._hold_pinned_locked(entry, req.tensors, state.held_pinned)
                    state.created.append(entry)
                    state.protected.add(pointer)
                    self._release_pageable_locked((pointer,))
                    _live_managers.add(self)
                elif status == "capacity":
                    self._clear_in_flight_locked(p for p, _ in state.in_place_misses[idx + 1 :])
                    return True
        return False

    def _promote_one_private_under_ops(self, state: _AcquireState, new_2a: ArenaAllocation) -> None:
        priv, req = state.promote_items[0]
        release_alloc: ArenaAllocation | None = new_2a
        try:
            new_2a.as_uint8_tensor().copy_(priv.alloc.as_uint8_tensor())
            with self._lock:
                self._clear_in_flight_locked((priv.key,))
                if priv.leases == 1 and self._file_cache.entries.get(priv.key) is priv:
                    old_2b = priv.alloc
                    priv.alloc = new_2a
                    self._file_cache.set_tier_locked(priv, Tier.PINNED)
                    priv.pin_leases += 1
                    self._register_owners_locked(priv, req.tensors)
                    state.held_pinned[priv.key] = priv
                    state.protected.add(priv.key)
                    self._release_pageable_locked((priv.key,))
                    state.promote_items.pop(0)
                    release_alloc = old_2b
                else:
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
        finally:
            if release_alloc is not None:
                was_2b = release_alloc is not new_2a
                try:
                    release_alloc.release()
                finally:
                    (self._tier2b if was_2b else self._tier2a).trim_empty(0)

    def _promote_private_misses_under_ops(self, state: _AcquireState, *, exhausted: bool) -> bool:
        while state.promote_items:
            priv, _ = state.promote_items[0]
            if exhausted:
                with self._lock:
                    self._clear_in_flight_locked((priv.key,))
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
                continue

            new_2a, cap_out = self._alloc_tier2a_span_under_ops(priv.size, protected=state.protected)
            if new_2a is None:
                with self._lock:
                    self._clear_in_flight_locked((priv.key,))
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
                if cap_out:
                    exhausted = True
                continue

            self._promote_one_private_under_ops(state, new_2a)
        return exhausted

    def _acquire_and_fill_cold_files_under_ops(self, state: _AcquireState) -> None:
        for idx, (key, req) in enumerate(state.cold_misses):
            alloc_2a, cap_out = self._alloc_tier2a_span_under_ops(req.size, protected=state.protected)
            if alloc_2a is not None:
                assert req.source_slice is not None
                state.prepared_cold.append(
                    _PreparedFileCopy(key, req.size, req.storage, req.source_slice, alloc_2a, req.tensors)
                )
                continue
            with self._lock:
                self._clear_in_flight_locked((key,))
                if cap_out:
                    self._clear_in_flight_locked(k for k, _ in state.cold_misses[idx + 1 :])
            if cap_out:
                break

        if not state.prepared_cold:
            return
        self._file_cache.fill_batch(state.prepared_cold)

        failed_2a: list[ArenaAllocation] = []
        try:
            with self._lock:
                while state.prepared_cold:
                    item = state.prepared_cold[0]
                    self._clear_in_flight_locked((item.key,))
                    if item.error is not None:
                        logger.warning(
                            "Could not fill a pinned copy from the checkpoint; it stays pageable: %s",
                            item.error,
                        )
                        failed_2a.append(item.alloc)
                        state.prepared_cold.pop(0)
                        continue
                    entry = self._file_cache.commit_entry_locked(
                        item.key, item.size, item.alloc, item.storage, tier=Tier.PINNED
                    )
                    self._hold_pinned_locked(entry, item.tensors, state.held_pinned)
                    state.created.append(entry)
                    state.protected.add(item.key)
                    self._release_pageable_locked((item.key,))
                    _live_managers.add(self)
                    state.prepared_cold.pop(0)
        finally:
            if failed_2a:
                for alloc in failed_2a:
                    alloc.release()
                self._tier2a.trim_empty(0)

    def _finalize_private_holds_locked(self, state: _AcquireState) -> None:
        unused: deque[_FileEntry] = deque()
        while state.unpromoted_holds:
            priv = state.unpromoted_holds.pop()
            if (
                priv.tier is Tier.PRIVATE
                and priv.key in state.requests
                and self._file_cache.entries.get(priv.key) is priv
            ):
                self._private_lru.pop(priv.key, None)
                self._register_owners_locked(priv, state.requests[priv.key].tensors)
                state.held_private[priv.key] = priv
            else:
                unused.append(priv)
        if unused:
            self._release_entries_locked(unused, from_pin_lease=False)

        remaining_pageable = [
            k for k in state.pageable_keys if k not in state.held_pinned and k not in state.held_private
        ]
        self._hold_private_if_available_locked(remaining_pageable, state.requests, state.held_private)

    def _rollback_slow_acquire_under_ops(self, state: _AcquireState) -> None:
        while state.prepared_cold:
            state.prepared_cold.pop().alloc.release()
        self._tier2a.trim_empty(0)

        with self._lock:
            self._clear_in_flight_locked(state.tracked_in_flight)
            if state.promote_items or state.unpromoted_holds:
                temp_privs = deque(e for e, _ in state.promote_items)
                temp_privs.extend(state.unpromoted_holds)
                state.promote_items.clear()
                state.unpromoted_holds.clear()
                self._release_entries_locked(temp_privs, from_pin_lease=False)
            self._release_pageable_locked(k for k in state.pageable_keys if k not in state.held_pinned)
            self._release_entries_locked(deque(state.held_private.values()), from_pin_lease=False)
            self._release_entries_locked(deque(state.held_pinned.values()), from_pin_lease=True)
            for entry in state.created:
                if entry.leases == 0:
                    entry.retired = True
                    self._detach_retired_entry_locked(entry)
            self._drop_lifetime_root_if_empty_locked()

    def _acquire_slow_under_ops(self, requests: dict[EntryKey, _Request]) -> PinLease:
        state = _AcquireState(requests=requests)
        try:
            with self._lock:
                self._classify_slow_misses_locked(state)

            exhausted = self._acquire_in_place_misses_under_ops(state)
            exhausted = self._promote_private_misses_under_ops(state, exhausted=exhausted)
            if not exhausted and state.cold_misses:
                self._acquire_and_fill_cold_files_under_ops(state)
            elif state.cold_misses:
                with self._lock:
                    self._clear_in_flight_locked(k for k, _ in state.cold_misses)

            with self._lock:
                self._finalize_private_holds_locked(state)

            lease, _ = self._finish_lease_off_lock(state)
        except BaseException:
            self._rollback_slow_acquire_under_ops(state)
            raise

        try:
            self._enforce_budgets_under_ops()
        except BaseException:
            lease.close()
            raise
        return lease

    def acquire(self, tensors: Iterable[HostSource], *, pin: bool = True) -> PinLease:
        """Lease whole storages or file slices for a transfer, registering them only if ``pin``."""
        requests = self._requests(tensors)
        with self._lock:
            state = self._try_fast_acquire_locked(requests, pin=pin)
        if state is not None:
            lease: PinLease | None = None
            try:
                lease, needs_cleanup = self._finish_lease_off_lock(state)
                if needs_cleanup:
                    self._post_release_cleanup()
                return lease
            except BaseException:
                if lease is not None:
                    lease.close()
                else:
                    with self._lock:
                        self._release_entries_locked(
                            deque(state.held_private.values()), from_pin_lease=False
                        )
                        self._release_entries_locked(
                            deque(state.held_pinned.values()), from_pin_lease=True
                        )
                        self._release_pageable_locked(
                            k for k in requests if k not in state.held_pinned
                        )
                        self._drop_lifetime_root_if_empty_locked()
                    self._post_release_cleanup()
                raise

        with self._ops_scope():
            return self._acquire_slow_under_ops(requests)

    # ------------------------------------------------------------------
    # Transfer and sticky bounce staging
    # ------------------------------------------------------------------

    def transfer(self, destination: torch.Tensor, source: HostSource, *, non_blocking: bool) -> None:
        """Copy ``source`` into ``destination``, routing Tier 2a, Tier 2b, or direct FileSlice cleanly."""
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
                view, _count, is_pinned = entry
                if is_pinned:
                    transfer_priority.copy_host_to_device(destination, view)
                    return
                if not self._transfer_unpinned_cuda(
                    destination, view, from_private=(view is not source), non_blocking=True
                ):
                    transfer_priority.copy_host_to_device(destination, view)
                return

        self._transfer_locked_fallback(destination, source, to_cuda=to_cuda, non_blocking=non_blocking)

    def _acquire_leased_hold_locked(
        self, key: EntryKey, *, is_pinned: bool, from_private: bool
    ) -> _InPlaceEntry | _FileEntry | None:
        if is_pinned:
            cand = self._pinned_entry_locked(key)
            if cand is not None:
                cand.leases += 1
                self._pinned_lru.pop(key, None)
            return cand
        if from_private:
            priv = self._file_cache.entries.get(key)
            if priv is not None and priv.tier is Tier.PRIVATE:
                priv.leases += 1
                self._private_lru.pop(key, None)
                return priv
        return None

    @staticmethod
    def _require_pin_lease_for_async(entry: _InPlaceEntry | _FileEntry, *, asynchronous: bool) -> None:
        if asynchronous and entry.pin_leases == 0:
            raise RuntimeError(
                "Asynchronous transfer of pinned host storage outside a lease; acquire one "
                "over the tensors first (pin=False for a one-time transfer) and keep it "
                "until the transfer has completed."
            )

    def _acquire_transfer_hold_locked(
        self, source: HostSource, *, asynchronous: bool
    ) -> tuple[torch.Tensor | None, ArenaAllocation | None, bool, bool, _InPlaceEntry | _FileEntry | None]:
        is_file = isinstance(source, FileTensor)
        key: EntryKey = _file_range_key(source) if is_file else source.untyped_storage().data_ptr()
        source_size = source.nbytes if is_file else source.untyped_storage().nbytes()

        leased = self._leased_views.get(id(source))
        if leased is not None:
            view, _count, is_pinned = leased
            from_private = not is_pinned and view is not source
            held = self._acquire_leased_hold_locked(key, is_pinned=is_pinned, from_private=from_private)
            return view, None, is_pinned, from_private, held

        entry = self._entry_locked(key)
        if isinstance(entry, _InPlaceEntry):
            self._require_pin_lease_for_async(entry, asynchronous=asynchronous)
            entry.leases += 1
            self._pinned_lru.pop(key, None)
            assert isinstance(source, torch.Tensor)
            return source, None, True, False, entry

        if entry is not None:
            if entry.tier is Tier.PINNED:
                self._require_pin_lease_for_async(entry, asynchronous=asynchronous)
                entry.leases += 1
                self._pinned_lru.pop(key, None)
                return None, entry.alloc, True, False, entry
            if entry.size == source_size and (not entry.retired or entry.leases > 0):
                entry.leases += 1
                self._private_lru.pop(key, None)
                return None, entry.alloc, False, True, entry

        return (None if is_file else source), None, False, False, None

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
        held_entry: _InPlaceEntry | _FileEntry | None = None
        try:
            with self._lock:
                view, source_alloc, is_pinned, from_private, held_entry = (
                    self._acquire_transfer_hold_locked(source, asynchronous=asynchronous)
                )
            if view is None and source_alloc is not None:
                view = _alloc_view_for_source(source_alloc, source)
            if view is None:
                assert isinstance(source, FileTensor)
                self._transfer_uncached_file_tensor(
                    destination, source, to_cuda=to_cuda, non_blocking=non_blocking
                )
                return

            if is_pinned:
                if asynchronous:
                    transfer_priority.copy_host_to_device(destination, view)
                else:
                    destination.copy_(view, non_blocking=non_blocking)
                return

            if to_cuda and self._transfer_unpinned_cuda(
                destination, view, from_private=from_private, non_blocking=non_blocking
            ):
                return
            if asynchronous:
                transfer_priority.copy_host_to_device(destination, view)
                return
            destination.copy_(view, non_blocking=non_blocking)
        finally:
            view = None
            source_alloc = None
            needs_cleanup = held_entry is not None
            with self._lock:
                if held_entry is not None:
                    self._release_entries_locked(deque([held_entry]), from_pin_lease=False)
                    self._drop_lifetime_root_if_empty_locked()
                if self._deferred_retire or self._deferred_budget_check:
                    needs_cleanup = True
            if needs_cleanup:
                self._post_release_cleanup()

    def _create_bounce_ring_under_ops(self) -> PinnedBounceRing | None:
        ring = PinnedBounceRing(
            slot_bytes=self._bounce_slot_bytes,
            num_slots=self._bounce_slots,
            min_bounce_bytes=self._min_bounce_bytes,
            backend=cast(HostRegistrationBackend, self._backend_proxy),
        )
        ring_bytes = self._bounce_slots * self._bounce_slot_bytes
        try:
            ok = ring.initialize()
            if (
                not ok
                and ring.registration_failures > 0
                and not ring.is_disabled
                and self._evict_for_runtime_retry_under_ops(ring_bytes, protected=frozenset())
            ):
                ok = ring.initialize()
        except BaseException:
            self._discard_bounce_ring(ring)
            raise

        if not ok or self._max_pinned_bytes == 0:
            self._discard_bounce_ring(ring)
            return None

        with self._lock:
            self._resources.bounce_ring = ring
            _live_managers.add(self)
            return ring

    def _get_or_create_bounce_ring(self) -> PinnedBounceRing | None:
        with self._lock:
            if self._bounce_slots == 0 or self._max_pinned_bytes == 0:
                return None
            existing = None if self._resources.bounce_ring_closing else self._resources.bounce_ring
        if existing is not None and existing.is_usable:
            return existing

        with self._ops_scope():
            if self._bounce_slots == 0 or self._max_pinned_bytes == 0:
                return None
            with self._lock:
                existing = self._resources.bounce_ring
            if existing is not None:
                if existing.is_usable:
                    return existing
                self._close_bounce_ring_under_ops()
            return self._create_bounce_ring_under_ops()

    def _discard_bounce_ring(
        self, ring: PinnedBounceRing, *, detach_from_resources: bool = False
    ) -> bool:
        unreg_failed = False
        closed = False
        try:
            try:
                ring.close()
            except Exception as error:
                unreg_failed = True
                logger.warning(
                    "Failed to release PinnedBounceRing registration; retaining region: %s",
                    str(error),
                )
            closed = True
        finally:
            if closed or not detach_from_resources:
                reg_fails = ring.registration_failures
                unreg_fails = ring.unregistration_failures
                with self._lock:
                    if detach_from_resources and self._resources.bounce_ring is ring:
                        self._resources.bounce_ring = None
                    self._retired_bounce_reg_failures += reg_fails
                    self._retired_bounce_unreg_failures += unreg_fails
                    self._drop_lifetime_root_if_empty_locked()
        return unreg_failed

    def _close_bounce_ring_under_ops(self) -> bool:
        with self._lock:
            ring = self._resources.bounce_ring
            if ring is None:
                return False
            self._resources.bounce_ring_closing = True
        try:
            return self._discard_bounce_ring(ring, detach_from_resources=True)
        finally:
            with self._lock:
                self._resources.bounce_ring_closing = False

    def _reap_completed_staging_locked(self) -> None:
        pending = self._resources.pending_staging
        for _ in range(len(pending)):
            event, _staged = pending[0]
            if event.query():
                pending.popleft()
            else:
                pending.rotate(-1)
        if not pending:
            self._drop_lifetime_root_if_empty_locked()

    def _record_pending_staging(self, items: Iterable[tuple[torch.cuda.Event, torch.Tensor]]) -> None:
        entries = list(items)
        if not entries:
            return
        with self._lock:
            self._reap_completed_staging_locked()
            self._resources.pending_staging.extend(entries)
            _live_managers.add(self)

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

    def _transfer_uncached_file_tensor(
        self,
        destination: torch.Tensor,
        source: FileTensor,
        *,
        to_cuda: bool,
        non_blocking: bool,
    ) -> None:
        if to_cuda and _is_contiguous_destination_eligible(
            destination,
            device_type="cuda",
            shape=source.shape,
            dtype=source.dtype,
            nbytes=source.nbytes,
            min_bytes=self._min_bounce_bytes,
        ):
            ring = self._get_or_create_bounce_ring()
            if ring is not None:
                with ring.use() as ok:
                    if ok and self._stream_file_slice_with_ring(ring, destination, source.slice):
                        if not non_blocking:
                            torch.cuda.current_stream(destination.device).synchronize()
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
                    items = _buffered_async_cuda_copy(
                        handle, source.slice.offset, source.nbytes, dst_u8, destination.device
                    )
                    self._record_pending_staging(items)
                else:
                    _buffered_sync_copy(handle, source.slice.offset, source.nbytes, dst_u8)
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
        if not is_bounce_transfer_eligible(destination, source, min_bounce_bytes=self._min_bounce_bytes):
            return False
        ring = self._get_or_create_bounce_ring()
        if ring is None:
            return False
        source_file = None if from_private else file_slice(source)
        with ring.use() as ok:
            if not ok:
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

    # ------------------------------------------------------------------
    # Clear
    # ------------------------------------------------------------------

    def _collect_clear_work_locked(
        self,
        to_release_in_place: list[_InPlaceEntry],
        to_release_2a: list[ArenaAllocation],
        to_release_2b: list[ArenaAllocation],
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]],
    ) -> None:
        to_drain.extend(self._resources.pending_staging)
        self._resources.pending_staging.clear()
        while self._pinned_lru:
            _, entry = self._pinned_lru.popitem(last=False)
            assert entry.leases == 0
            if isinstance(entry, _InPlaceEntry):
                if self._in_place.detach_locked(entry):
                    to_release_in_place.append(entry)
            elif (alloc := self._file_cache.detach_locked(entry)) is not None:
                to_release_2a.append(alloc)
        while self._private_lru:
            _, priv = self._private_lru.popitem(last=False)
            assert priv.leases == 0
            if (alloc := self._file_cache.detach_locked(priv)) is not None:
                to_release_2b.append(alloc)
        self._drop_lifetime_root_if_empty_locked()

    def _release_clear_work_under_ops(
        self,
        to_release_in_place: list[_InPlaceEntry],
        to_release_2a: list[ArenaAllocation],
        to_release_2b: list[ArenaAllocation],
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]],
    ) -> int:
        failed = 0
        try:
            _drain_pending_staging(to_drain)
        finally:
            if to_drain:
                with self._lock:
                    self._resources.pending_staging.extendleft(reversed(to_drain))
                    _live_managers.add(self)
            try:
                while to_release_in_place:
                    failed += int(
                        not self._in_place.unregister_detached(self._backend, to_release_in_place[0])
                    )
                    to_release_in_place.pop(0)
            finally:
                if to_release_in_place:
                    with self._lock:
                        self._deferred_retire.extendleft(reversed(to_release_in_place))
                        _live_managers.add(self)
                try:
                    while to_release_2a:
                        to_release_2a.pop().release()
                finally:
                    try:
                        while to_release_2b:
                            to_release_2b.pop().release()
                    finally:
                        try:
                            failed += self._tier2a.trim_empty(0)
                        finally:
                            self._tier2b.trim_empty(0)
        return failed

    def clear(self) -> None:
        """Release all idle registrations, Tier 2a/2b slabs, and the sticky bounce ring.

        Active leases stay valid. Failed in-place unregistrations retain their
        storage safely without further retries; failed slab or bounce-ring
        unregistrations retain their backing mappings without further retries.
        """
        failed = 0
        to_release_in_place: list[_InPlaceEntry] = []
        to_release_2a: list[ArenaAllocation] = []
        to_release_2b: list[ArenaAllocation] = []
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()
        enter_failed: list[int] = []
        with self._ops_scope(enter_failed):
            failed += sum(enter_failed)
            try:
                failed += self._drain_deferred_retire_under_ops()
                with self._lock:
                    self._collect_clear_work_locked(
                        to_release_in_place, to_release_2a, to_release_2b, to_drain
                    )
                failed += self._release_clear_work_under_ops(
                    to_release_in_place, to_release_2a, to_release_2b, to_drain
                )
                failed += int(self._close_bounce_ring_under_ops())
            finally:
                with self._lock:
                    self._drop_lifetime_root_if_empty_locked()

        if failed:
            raise RuntimeError(f"Could not release {failed} host registration(s); storage remains retained")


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
    through the sticky ``PinnedBounceRing`` when eligible, and uncached
    ``FileTensor`` sources fall back to bounded positional buffered reads when
    bounce streaming is ineligible or unavailable. An asynchronous copy of
    pinned storage must run under a lease kept until completion, and raises
    otherwise; a synchronous copy needs none.
    """
    host_pin_manager.transfer(destination, source, non_blocking=non_blocking)


__all__ = ["HostSource", "PinLease", "PinManager", "PinStats", "TransferLease", "host_pin_manager", "transfer_"]
