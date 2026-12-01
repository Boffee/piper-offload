"""Budgeted Tier 2a/2b slab arenas, Direct I/O, and sticky bounce staging.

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
streaming/budgeted unit offloading registers its checkpoint spans; a
one-shot resident upload leases them pageable.

Handle-free :class:`FileBackedTensor` descriptors are cached in chunked slab arenas:
Tier 2a allocates a page-aligned span inside a pre-pinned ``HostSlabArena``
filled via ``DirectFileReader`` (``O_DIRECT`` / ``FILE_FLAG_NO_BUFFERING`` with
buffered fallback). Evicting an idle Tier 2a copy under pin pressure demotes it
to a Tier 2b private pageable ``HostSlabArena`` when ``max_private_bytes``
allows, and a later pinning acquisition promotes it back in RAM without
re-reading disk. Entries stay cached under LRU until evicted by budget
pressure, invalidated explicitly via :meth:`PinManager.forget` or
:meth:`PinManager.clear` (deferring until active leases close), or finalized
with the manager. Plain CPU :class:`torch.Tensor` inputs are never pinned in
place; they remain pageable on leases and stream to CUDA through the sticky
``PinnedBounceRing`` when eligible.

Transfers go through :func:`transfer_`, which reuses pre-resolved views on
open leases without acquiring the manager lock when pinned, or streams
Tier 2b / uncached checkpoint / pageable CPU copies through a sticky lazily
initialized ``PinnedBounceRing`` when eligible (reported separately via
``stats.bounce_bytes``, disabled when ``max_pinned_bytes == 0`` or
``bounce_slots == 0``), falling back to bounded positional buffered reads for
uncached ``FileBackedTensor`` sources. An asynchronous transfer of pinned Tier 2a
storage outside a lease raises, while a synchronous transfer completes cleanly.
"""

from __future__ import annotations

import contextlib
import logging
import mmap
import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, Self

import torch

from . import _host_memory as host_memory
from . import _transfer_priority as transfer_priority
from ._host_region import _as_flat_uint8
from ._host_registration import HostRegistrationBackend, RuntimeHostRegistration
from ._pin_stores import (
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
    _page_rounded,
    _PreparedFileCopy,
)
from .file_tensor import FileBackedTensor, _FileSlice, open_verified_file_ref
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


@dataclass(frozen=True, slots=True)
class PinStats:
    """Registration counts and host memory accounting across Tier 2a, Tier 2b, and bounce ring.

    ``pinned_bytes`` reports Tier 2a pinned slab reservation bytes bounded by
    ``max_pinned_bytes``. ``bounce_bytes`` reports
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
    max_private_bytes: int | None
    private_copy_bytes: int
    bounce_bytes: int


@dataclass(slots=True)
class _Request:
    size: int
    source_slice: _FileSlice
    tensors: list[FileBackedTensor]


@dataclass(slots=True)
class _ParsedRequests:
    file_requests: dict[FileKey, _Request]
    plain_tensors: tuple[torch.Tensor, ...]
    plain_pageable_bytes: int


@dataclass(slots=True)
class _LeaseState:
    pinned: deque[_FileEntry]
    private: deque[_FileEntry]
    pageable: deque[FileKey]
    tensors: tuple[HostSource, ...]
    view_ids: deque[int]


@dataclass(slots=True)
class _AcquireState:
    requests: dict[FileKey, _Request]
    plain_tensors: tuple[torch.Tensor, ...] = ()
    plain_pageable_bytes: int = 0
    held_pinned: dict[FileKey, _FileEntry] = field(default_factory=dict)
    held_private: dict[FileKey, _FileEntry] = field(default_factory=dict)
    created: list[_FileEntry] = field(default_factory=list)
    pageable_keys: list[FileKey] = field(default_factory=list)
    promote_items: list[tuple[_FileEntry, _Request]] = field(default_factory=list)
    cold_misses: list[tuple[FileKey, _Request]] = field(default_factory=list)
    unpromoted_holds: list[_FileEntry] = field(default_factory=list)
    prepared_cold: list[_PreparedFileCopy] = field(default_factory=list)
    prebuilt_views: dict[int, torch.Tensor] = field(default_factory=dict)
    in_flight: dict[FileKey, threading.Event] = field(default_factory=dict)
    protected: set[FileKey] = field(default_factory=set)


@dataclass(slots=True)
class _CleanupState:
    """GC-safe owner holding native resources without referencing ``PinManager``."""

    file_cache: _FileCache
    bounce_ring: PinnedBounceRing | None = None
    pending_staging: deque[tuple[torch.cuda.Event, torch.Tensor]] = field(default_factory=deque)


def _finalize_cleanup_state(state: _CleanupState) -> None:
    with contextlib.suppress(Exception):
        _drain_pending_staging(state.pending_staging)
    with contextlib.suppress(Exception):
        state.file_cache.reader.close()
    for fentry in list(state.file_cache.entries.values()):
        with contextlib.suppress(Exception):
            fentry.alloc.release()
    state.file_cache.entries.clear()
    if state.bounce_ring is not None:
        with contextlib.suppress(Exception):
            state.bounce_ring.close()
        state.bounce_ring = None
    with contextlib.suppress(Exception):
        state.file_cache.tier2b.close()
    with contextlib.suppress(Exception):
        state.file_cache.tier2a.close()


class PinLease:
    """Hold storage, pinned or pageable, until closed.

    ``registered_bytes`` and ``pageable_bytes`` count unique requested storage
    bytes, without page rounding. The holder must keep the lease open until no
    asynchronous operation can read or write its host tensors. CUDA ordering
    belongs to the runtime that enqueues those operations; the pin manager
    does not synchronize accelerator streams. Dropping the lease queues it for
    release, so whoever runs asynchronous work must retain it through
    completion.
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
        # Appending key lock-free from GC avoids acquiring manager._lock inside a finalizer.
        self._finalizer = weakref.finalize(self, deque.append, manager._abandoned_leases, key)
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
    """Own Tier 2a/2b checkpoint arenas, Direct I/O, and the sticky bounce ring.

    A finite ``max_pinned_bytes`` bounds Tier 2a pinned checkpoint slabs;
    ``None`` removes the ceiling and evicts idle copies when the CUDA/HIP
    runtime refuses capacity. An independent ``max_private_bytes`` bounds
    Tier 2b private pageable overflow slabs (``0`` disables Tier 2b, ``None``
    removes its cap). Plain CPU ``torch.Tensor`` inputs stay pageable and
    stream through the optional sticky ``PinnedBounceRing`` (accounted
    separately in ``stats.bounce_bytes`` and closed on ``clear()`` or when
    ``max_pinned_bytes == 0``).

    Synchronization uses one non-reentrant ``self._lock`` held only for short
    in-memory state updates — never across backend calls, arena allocations,
    Direct I/O, bounce-ring close, or event waits.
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

        self._lock = threading.Lock()
        self._backend: HostRegistrationBackend = backend if backend is not None else RuntimeHostRegistration()
        self._file_cache = _FileCache(slab_bytes=slab_bytes, backend=self._backend)
        self._reader = self._file_cache.reader
        self._tier2a = self._file_cache.tier2a
        self._tier2b = self._file_cache.tier2b
        self._cleanup = _CleanupState(file_cache=self._file_cache)

        # Idle LRUs stay strictly idle-only: entries live here iff leases == 0 and not drop_on_idle.
        self._pinned_lru: OrderedDict[FileKey, _FileEntry] = OrderedDict()
        self._private_lru: OrderedDict[FileKey, _FileEntry] = OrderedDict()
        self._pageable: dict[FileKey, int] = {}
        self._in_flight: dict[FileKey, threading.Event] = {}
        self._abandoned_leases: deque[int] = deque()
        self._clear_gen = 0

        self._leases: dict[int, _LeaseState] = {}
        self._leased_views: dict[int, tuple[torch.Tensor, int, bool]] = {}
        self._next_lease = 0
        self._retired_bounce_reg_failures = 0
        self._retired_bounce_unreg_failures = 0

        self._finalizer: weakref.finalize[[_CleanupState], Any] = weakref.finalize(
            self, _finalize_cleanup_state, self._cleanup
        )
        self._finalizer.atexit = False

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
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        ring_to_close: PinnedBounceRing | None = None
        with self._lock:
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
            self._max_pinned_bytes = value
            if value == 0:
                self._clear_gen += 1
                ring_to_close, self._cleanup.bounce_ring = self._cleanup.bounce_ring, None
        self._clear_state_tensors(reaped_states)
        try:
            self._finish_dropped(drop_2a, drop_2b)
            if value is not None:
                self._enforce_budgets()
        finally:
            if ring_to_close is not None:
                self._discard_bounce_ring(ring_to_close)

    @property
    def max_private_bytes(self) -> int | None:
        with self._lock:
            return self._max_private_bytes

    @max_private_bytes.setter
    def max_private_bytes(self, value: int | None) -> None:
        """Set the Tier 2b private overflow budget, ``0`` to disable, or ``None`` for unbounded."""
        _validate_int(value, "max_private_bytes", allow_none=True)
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        with self._lock:
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
            self._max_private_bytes = value
        self._clear_state_tensors(reaped_states)
        self._finish_dropped(drop_2a, drop_2b)
        if value is not None:
            self._enforce_budgets()

    @property
    def stats(self) -> PinStats:
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        with self._lock:
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
        self._clear_state_tensors(reaped_states)
        if drop_2a or drop_2b:
            self._finish_dropped(drop_2a, drop_2b)

        with self._lock:
            max_pinned = self._max_pinned_bytes
            max_private = self._max_private_bytes
            registrations = self._file_cache.pinned_count
            idle = len(self._pinned_lru)
            active_leases = len(self._leases)
            ring = self._cleanup.bounce_ring
            retired_bounce_reg = self._retired_bounce_reg_failures
            retired_bounce_unreg = self._retired_bounce_unreg_failures

        tier2a_stats = self._tier2a.stats
        tier2b_stats = self._tier2b.stats
        bounce_reserved = 0 if ring is None else ring.reserved_bytes
        bounce_reg_fails = retired_bounce_reg + (0 if ring is None else ring.registration_failures)
        bounce_unreg_fails = retired_bounce_unreg + (0 if ring is None else ring.unregistration_failures)
        return PinStats(
            max_pinned_bytes=max_pinned,
            pinned_bytes=tier2a_stats.reserved_bytes,
            registrations=registrations,
            idle_registrations=idle,
            active_leases=active_leases,
            registration_failures=tier2a_stats.registration_failures + bounce_reg_fails,
            unregistration_failures=tier2a_stats.unregistration_failures + bounce_unreg_fails,
            max_private_bytes=max_private,
            private_copy_bytes=tier2b_stats.reserved_bytes,
            bounce_bytes=bounce_reserved,
        )

    # ------------------------------------------------------------------
    # Request parsing, validation, and entry lookups
    # ------------------------------------------------------------------

    @staticmethod
    def _requests(tensors: Iterable[HostSource]) -> _ParsedRequests:
        file_requests: dict[FileKey, _Request] = {}
        plain_tensors: list[torch.Tensor] = []
        plain_storages: dict[int, int] = {}
        seen: set[int] = set()
        for item in tensors:
            if isinstance(item, FileBackedTensor):
                if id(item) in seen or item.nbytes == 0:
                    continue
                seen.add(id(item))
                key = _file_range_key(item)
                req = file_requests.get(key)
                if req is None:
                    file_requests[key] = _Request(item.nbytes, item._span(), [item])
                else:
                    req.tensors.append(item)
                continue
            if type(item) is not torch.Tensor:
                raise TypeError("PinManager requires plain CPU storage tensors or FileBackedTensor")
            if item.device.type != "cpu" or item.layout is not torch.strided:
                raise ValueError("PinManager requires strided CPU storage tensors")
            if id(item) in seen or item.numel() == 0:
                continue
            seen.add(id(item))
            storage = item.untyped_storage()
            pointer = storage.data_ptr()
            prev_size = plain_storages.get(pointer)
            if prev_size is None:
                plain_storages[pointer] = storage.nbytes()
            elif prev_size != storage.nbytes():
                raise ValueError("Overlapping host storage ranges must use views of one storage")
            plain_tensors.append(item)
        return _ParsedRequests(
            file_requests=file_requests,
            plain_tensors=tuple(plain_tensors),
            plain_pageable_bytes=sum(plain_storages.values()),
        )

    def _entry_locked(self, key: FileKey) -> _FileEntry | None:
        return self._file_cache.entries.get(key)

    def _pinned_entry_locked(self, key: FileKey) -> _FileEntry | None:
        cand = self._file_cache.entries.get(key)
        return cand if cand is not None and cand.tier is Tier.PINNED else None

    def _first_in_flight_locked(self, keys: Iterable[FileKey]) -> threading.Event | None:
        for key in keys:
            ev = self._in_flight.get(key)
            if ev is not None:
                return ev
        return None

    def _clear_in_flight_locked(self, keys: Iterable[FileKey]) -> list[threading.Event]:
        events: list[threading.Event] = []
        for key in keys:
            ev = self._in_flight.pop(key, None)
            if ev is not None:
                events.append(ev)
        return events

    @staticmethod
    def _signal_events(events: Iterable[threading.Event]) -> None:
        for ev in events:
            ev.set()

    # ------------------------------------------------------------------
    # Holds, releases, and deferred/abandoned cleanup
    # ------------------------------------------------------------------

    @staticmethod
    def _clear_state_tensors(states: list[_LeaseState]) -> None:
        for st in states:
            st.tensors = ()

    def _hold_pinned_locked(
        self,
        entry: _FileEntry,
        held_pinned: dict[FileKey, _FileEntry],
        *,
        clear_drop_on_idle: bool,
    ) -> None:
        entry.leases += 1
        entry.pin_leases += 1
        if clear_drop_on_idle:
            entry.drop_on_idle = False
        self._pinned_lru.pop(entry.key, None)
        held_pinned[entry.key] = entry

    def _hold_pageable_locked(self, key: FileKey) -> int:
        count = self._pageable.get(key, 0) + 1
        self._pageable[key] = count
        return count

    def _release_pageable_locked(self, keys: Iterable[FileKey]) -> None:
        for key in keys:
            count = self._pageable[key]
            if count > 1:
                self._pageable[key] = count - 1
            else:
                del self._pageable[key]

    def _hold_private_if_available_locked(
        self,
        keys: Sequence[FileKey],
        requests: dict[FileKey, _Request],
        held_private: dict[FileKey, _FileEntry],
    ) -> None:
        for key in keys:
            entry = self._file_cache.entries.get(key)
            req = requests[key]
            if entry is not None and entry.tier is Tier.PRIVATE and entry.size == req.size:
                entry.leases += 1
                self._private_lru.pop(key, None)
                held_private[key] = entry

    def _detach_idle_entry_locked(
        self,
        entry: _FileEntry,
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> None:
        self._pinned_lru.pop(entry.key, None)
        self._private_lru.pop(entry.key, None)
        was_pinned = entry.tier is Tier.PINNED
        alloc = self._file_cache.detach_locked(entry)
        if alloc is not None:
            (drop_2a if was_pinned else drop_2b).append(alloc)

    def _release_entries_locked(
        self,
        entries: deque[_FileEntry],
        *,
        from_pin_lease: bool,
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> None:
        while entries:
            entry = entries.popleft()
            entry.leases -= 1
            if from_pin_lease:
                assert entry.pin_leases > 0
                entry.pin_leases -= 1
            assert entry.leases >= entry.pin_leases
            if entry.leases == 0:
                if entry.drop_on_idle:
                    self._detach_idle_entry_locked(entry, drop_2a, drop_2b)
                elif entry.tier is Tier.PRIVATE:
                    self._private_lru[entry.key] = entry
                    self._private_lru.move_to_end(entry.key)
                else:
                    self._pinned_lru[entry.key] = entry
                    self._pinned_lru.move_to_end(entry.key)

    def _detach_lease_locked(
        self,
        key: int,
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> _LeaseState | None:
        state = self._leases.get(key)
        if state is None:
            return None
        self._release_views_locked(state.view_ids)
        while state.pageable:
            self._release_pageable_locked((state.pageable.popleft(),))
        self._release_entries_locked(
            state.private, from_pin_lease=False, drop_2a=drop_2a, drop_2b=drop_2b
        )
        self._release_entries_locked(
            state.pinned, from_pin_lease=True, drop_2a=drop_2a, drop_2b=drop_2b
        )
        return self._leases.pop(key)

    def _reap_abandoned_leases_locked(
        self,
        reaped_states: list[_LeaseState],
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> None:
        while self._abandoned_leases:
            try:
                key = self._abandoned_leases.popleft()
            except IndexError:
                break
            released = self._detach_lease_locked(key, drop_2a, drop_2b)
            if released is not None:
                reaped_states.append(released)

    def _finish_dropped(
        self,
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> int:
        failed = 0
        had_2a = bool(drop_2a)
        had_2b = bool(drop_2b)
        try:
            while drop_2a:
                drop_2a.pop().release()
        finally:
            try:
                while drop_2b:
                    drop_2b.pop().release()
            finally:
                try:
                    if had_2a:
                        failed += self._tier2a.trim_empty(0)
                finally:
                    if had_2b:
                        self._tier2b.trim_empty(0)
        return failed

    # ------------------------------------------------------------------
    # Lease view construction, commit, and close
    # ------------------------------------------------------------------

    @staticmethod
    def _build_lease_views_off_lock(state: _AcquireState) -> dict[int, torch.Tensor]:
        built: dict[int, torch.Tensor] = {}
        try:
            for key, req in state.requests.items():
                entry = state.held_pinned.get(key) or state.held_private.get(key)
                if entry is None:
                    continue
                alloc = entry.alloc
                for source in req.tensors:
                    tid = id(source)
                    if tid in built:
                        continue
                    cached_view = state.prebuilt_views.get(tid)
                    built[tid] = (
                        cached_view if cached_view is not None else _alloc_view_for_source(alloc, source)
                    )
            return built
        finally:
            state.prebuilt_views.clear()

    def _commit_lease_locked(
        self, state: _AcquireState, built_views: dict[int, torch.Tensor]
    ) -> PinLease:
        lease_key = self._next_lease
        self._next_lease += 1
        pageable_keys = tuple(key for key in state.requests if key not in state.held_pinned)
        registered_bytes = sum(e.size for e in state.held_pinned.values())
        pageable_bytes = state.plain_pageable_bytes + sum(
            state.requests[key].size for key in pageable_keys
        )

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

        lease_state = _LeaseState(
            pinned=deque(state.held_pinned.values()),
            private=deque(state.held_private.values()),
            pageable=deque(pageable_keys),
            tensors=(*state.plain_tensors, *(src for req in state.requests.values() for src in req.tensors)),
            view_ids=view_ids,
        )
        lease = PinLease(self, lease_key, registered_bytes, pageable_bytes)
        for tid, committed in prepared:
            self._leased_views[tid] = committed
        built_views.clear()
        self._leases[lease_key] = lease_state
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

    def _finish_lease_off_lock(self, state: _AcquireState) -> PinLease:
        built_views = self._build_lease_views_off_lock(state)
        try:
            with self._lock:
                return self._commit_lease_locked(state, built_views)
        finally:
            built_views.clear()

    def _close_lease(self, key: int) -> None:
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        with self._lock:
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
            released = self._detach_lease_locked(key, drop_2a, drop_2b)
            if released is not None:
                reaped_states.append(released)
        self._clear_state_tensors(reaped_states)
        self._finish_dropped(drop_2a, drop_2b)
        self._enforce_budgets()

    # ------------------------------------------------------------------
    # Off-lock eviction and budget enforcement
    # ------------------------------------------------------------------

    def _evict_one_private(self) -> bool:
        popped: _FileEntry | None = None
        with self._lock:
            while self._private_lru:
                _, candidate = self._private_lru.popitem(last=False)
                assert candidate.leases == 0
                if self._file_cache.detach_locked(candidate) is not None:
                    popped = candidate
                    break
        if popped is None:
            return False
        popped.alloc.release()
        return True

    def _evict_private_to_fit(self, target_bytes: int) -> bool:
        while True:
            with self._lock:
                cur_priv = self._max_private_bytes
            effective = target_bytes if cur_priv is None else min(target_bytes, cur_priv)
            self._tier2b.trim_empty(effective)
            if self._tier2b.reserved_bytes <= effective:
                return True
            if not self._evict_one_private():
                return False

    def _pop_one_pinned_idle_locked(
        self, protected: AbstractSet[FileKey], priv_budget: int | None
    ) -> tuple[ArenaAllocation | None, _FileEntry | None]:
        while self._pinned_lru:
            key = next((k for k in self._pinned_lru if k not in protected and k not in self._in_flight), None)
            if key is None:
                return None, None
            entry = self._pinned_lru.pop(key)
            assert entry.leases == 0
            should_demote = (
                not entry.drop_on_idle
                and priv_budget != 0
                and (priv_budget is None or _page_rounded(entry.size) <= priv_budget)
            )
            if not should_demote:
                drop_2a = self._file_cache.detach_locked(entry)
                if drop_2a is not None:
                    return drop_2a, None
                continue
            entry.leases += 1
            return None, entry
        return None, None

    def _finish_demote_locked(
        self, entry: _FileEntry, priv_alloc: ArenaAllocation | None
    ) -> tuple[ArenaAllocation | None, ArenaAllocation | None]:
        entry.leases -= 1
        if entry.leases > 0:
            return None, priv_alloc
        if priv_alloc is not None and not entry.drop_on_idle and self._file_cache.entries.get(entry.key) is entry:
            release_2a = entry.alloc
            entry.alloc = priv_alloc
            self._file_cache.set_tier_locked(entry, Tier.PRIVATE)
            self._private_lru[entry.key] = entry
            self._private_lru.move_to_end(entry.key)
            return release_2a, None
        release_2a = self._file_cache.detach_locked(entry)
        return release_2a, priv_alloc

    def _demote_tier2a(self, entry: _FileEntry, priv_budget: int | None) -> None:
        priv_alloc: ArenaAllocation | None = None
        discard_priv: ArenaAllocation | None = None
        release_2a: ArenaAllocation | None = None
        try:
            priv_alloc = self._file_cache.demote_to_private_alloc(
                entry.alloc,
                entry.size,
                max_private_bytes=priv_budget,
                evict_one_private=self._evict_one_private,
            )
            with self._lock:
                release_2a, discard_priv = self._finish_demote_locked(entry, priv_alloc)
                priv_alloc = None
        except BaseException:
            detach_on_abort: ArenaAllocation | None = None
            with self._lock:
                entry.leases -= 1
                if entry.leases == 0:
                    if entry.drop_on_idle or self._file_cache.entries.get(entry.key) is not entry:
                        detach_on_abort = self._file_cache.detach_locked(entry)
                    else:
                        self._pinned_lru[entry.key] = entry
                        self._pinned_lru.move_to_end(entry.key)
            if detach_on_abort is not None:
                try:
                    detach_on_abort.release()
                finally:
                    self._tier2a.trim_empty(0)
            raise
        finally:
            unused_priv = priv_alloc if priv_alloc is not None else discard_priv
            if unused_priv is not None:
                try:
                    unused_priv.release()
                finally:
                    self._tier2b.trim_empty(0)
            if release_2a is not None:
                release_2a.release()

    def _evict_one_pinned_idle(self, *, protected: AbstractSet[FileKey]) -> bool:
        with self._lock:
            priv_budget = self._max_private_bytes
            drop_2a, demote_entry = self._pop_one_pinned_idle_locked(protected, priv_budget)
        if drop_2a is not None:
            drop_2a.release()
            return True
        if demote_entry is None:
            return False
        self._demote_tier2a(demote_entry, priv_budget)
        return True

    def _evict_pinned_to_fit(
        self, target_pinned: int, *, protected: AbstractSet[FileKey] = frozenset()
    ) -> bool:
        while True:
            with self._lock:
                cur_budget = self._max_pinned_bytes
            effective = target_pinned if cur_budget is None else min(target_pinned, cur_budget)
            self._tier2a.trim_empty(effective)
            if self._tier2a.reserved_bytes <= effective:
                return True
            if not self._evict_one_pinned_idle(protected=protected):
                self._tier2a.trim_empty(effective)
                return self._tier2a.reserved_bytes <= effective

    def _evict_for_runtime_retry(self, target_bytes: int, *, protected: AbstractSet[FileKey]) -> bool:
        before = self._tier2a.reserved_bytes
        while True:
            self._tier2a.trim_empty(0)
            cur = self._tier2a.reserved_bytes
            if before - cur >= target_bytes:
                return True
            if not self._evict_one_pinned_idle(protected=protected):
                self._tier2a.trim_empty(0)
                return self._tier2a.reserved_bytes < before

    def _enforce_budgets(self) -> None:
        while True:
            with self._lock:
                pin_budget = self._max_pinned_bytes
            pin_ok = True
            if pin_budget is not None and self._tier2a.reserved_bytes > pin_budget:
                pin_ok = self._evict_pinned_to_fit(pin_budget)

            with self._lock:
                priv_budget = self._max_private_bytes
            priv_ok = True
            if priv_budget is not None and self._tier2b.reserved_bytes > priv_budget:
                priv_ok = self._evict_private_to_fit(priv_budget)

            with self._lock:
                pin_b2 = self._max_pinned_bytes
                priv_b2 = self._max_private_bytes
                more_pin = pin_b2 is not None and bool(self._pinned_lru)
                more_priv = priv_b2 is not None and bool(self._private_lru)
            pin_over = (
                more_pin
                and pin_b2 is not None
                and self._tier2a.reserved_bytes > pin_b2
                and (pin_ok or pin_b2 != pin_budget)
            )
            priv_over = (
                more_priv
                and priv_b2 is not None
                and self._tier2b.reserved_bytes > priv_b2
                and (priv_ok or priv_b2 != priv_budget)
            )
            if not pin_over and not priv_over:
                return

    # ------------------------------------------------------------------
    # Acquisition (single-lock state claims + off-lock Direct I/O)
    # ------------------------------------------------------------------

    def _try_fast_acquire_locked(
        self, parsed: _ParsedRequests, *, pin: bool
    ) -> _AcquireState | None:
        requests = parsed.file_requests
        state = _AcquireState(
            requests=requests,
            plain_tensors=parsed.plain_tensors,
            plain_pageable_bytes=parsed.plain_pageable_bytes,
        )
        if not pin or self._max_pinned_bytes == 0:
            for key in requests:
                pinned = self._pinned_entry_locked(key)
                if pinned is not None:
                    self._hold_pinned_locked(pinned, state.held_pinned, clear_drop_on_idle=pin)
                else:
                    self._hold_pageable_locked(key)
                    state.pageable_keys.append(key)
            self._hold_private_if_available_locked(state.pageable_keys, requests, state.held_private)
            return state

        matched: list[_FileEntry] = []
        for key, req in requests.items():
            entry = self._pinned_entry_locked(key)
            if entry is None or entry.size != req.size:
                return None
            matched.append(entry)
        for entry in matched:
            self._hold_pinned_locked(entry, state.held_pinned, clear_drop_on_idle=True)
        return state

    def _claim_slow_acquire_locked(self, parsed: _ParsedRequests) -> _AcquireState:
        requests = parsed.file_requests
        state = _AcquireState(
            requests=requests,
            plain_tensors=parsed.plain_tensors,
            plain_pageable_bytes=parsed.plain_pageable_bytes,
        )
        for key, req in requests.items():
            entry = self._entry_locked(key)
            if entry is not None and entry.tier is Tier.PINNED:
                self._hold_pinned_locked(entry, state.held_pinned, clear_drop_on_idle=True)
                continue

            pageable_count = self._hold_pageable_locked(key)
            state.pageable_keys.append(key)
            if pageable_count > 1 or self._max_pinned_bytes == 0:
                continue
            if entry is not None and entry.tier is Tier.PRIVATE and entry.leases == 0:
                entry.leases += 1
                entry.drop_on_idle = False
                self._private_lru.pop(key, None)
                state.promote_items.append((entry, req))
            elif entry is None:
                state.cold_misses.append((key, req))
            else:
                continue
            ev = threading.Event()
            self._in_flight[key] = ev
            state.in_flight[key] = ev

        state.protected.update(state.held_pinned)
        state.protected.update(state.in_flight)
        return state

    def _confirm_tier2a_allocation(
        self, alloc: ArenaAllocation, *, protected: AbstractSet[FileKey]
    ) -> bool:
        try:
            with self._lock:
                cur_budget = self._max_pinned_bytes
            if cur_budget is not None and (
                cur_budget == 0
                or (
                    self._tier2a.reserved_bytes > cur_budget
                    and not self._evict_pinned_to_fit(cur_budget, protected=protected)
                )
            ):
                alloc.release()
                self._tier2a.trim_empty(cur_budget)
                return False
            return True
        except BaseException:
            alloc.release()
            self._tier2a.trim_empty(0)
            raise

    def _alloc_tier2a_span(
        self, size: int, *, protected: AbstractSet[FileKey]
    ) -> tuple[ArenaAllocation | None, bool]:
        aligned_size = _page_rounded(size)
        while True:
            with self._lock:
                budget = self._max_pinned_bytes
            if budget == 0 or (budget is not None and aligned_size > budget):
                return None, False

            result = self._tier2a.try_allocate(size, max_bytes=budget)
            if result.allocation is not None:
                confirmed = self._confirm_tier2a_allocation(result.allocation, protected=protected)
                return (result.allocation if confirmed else None), False
            if result.failure is AllocFailure.BUDGET and self._evict_one_pinned_idle(protected=protected):
                continue
            cap_fail = result.failure not in (AllocFailure.BUDGET, AllocFailure.REFUSED, AllocFailure.OS_OOM)
            if cap_fail and self._evict_for_runtime_retry(aligned_size, protected=protected):
                continue
            return None, cap_fail

    def _promote_one_private(self, state: _AcquireState, new_2a: ArenaAllocation) -> None:
        priv, req = state.promote_items[0]
        release_alloc: ArenaAllocation | None = new_2a
        events: list[threading.Event] = []
        built_for_item: dict[int, torch.Tensor] = {}
        try:
            new_2a.as_uint8_tensor().copy_(priv.alloc.as_uint8_tensor())
            for source in req.tensors:
                tid = id(source)
                if tid not in built_for_item:
                    built_for_item[tid] = _alloc_view_for_source(new_2a, source)
            with self._lock:
                events = self._clear_in_flight_locked((priv.key,))
                state.in_flight.pop(priv.key, None)
                if priv.leases == 1 and self._file_cache.entries.get(priv.key) is priv:
                    old_2b = priv.alloc
                    priv.alloc = new_2a
                    self._file_cache.set_tier_locked(priv, Tier.PINNED)
                    priv.pin_leases += 1
                    priv.drop_on_idle = False
                    state.held_pinned[priv.key] = priv
                    state.protected.add(priv.key)
                    state.prebuilt_views.update(built_for_item)
                    self._release_pageable_locked((priv.key,))
                    state.promote_items.pop(0)
                    release_alloc = old_2b
                else:
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
        finally:
            built_for_item.clear()
            if release_alloc is not None:
                was_2b = release_alloc is not new_2a
                try:
                    release_alloc.release()
                finally:
                    (self._tier2b if was_2b else self._tier2a).trim_empty(0)
            self._signal_events(events)

    def _promote_private_misses(self, state: _AcquireState) -> bool:
        exhausted = False
        while state.promote_items:
            priv, _ = state.promote_items[0]
            if exhausted:
                with self._lock:
                    events = self._clear_in_flight_locked((priv.key,))
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
                state.in_flight.pop(priv.key, None)
                self._signal_events(events)
                continue

            new_2a, cap_out = self._alloc_tier2a_span(priv.size, protected=state.protected)
            if new_2a is None:
                with self._lock:
                    events = self._clear_in_flight_locked((priv.key,))
                    state.unpromoted_holds.append(state.promote_items.pop(0)[0])
                state.in_flight.pop(priv.key, None)
                self._signal_events(events)
                if cap_out:
                    exhausted = True
                continue

            self._promote_one_private(state, new_2a)
        return exhausted

    def _prepare_cold_file_allocs(self, state: _AcquireState) -> None:
        for idx, (key, req) in enumerate(state.cold_misses):
            alloc_2a, cap_out = self._alloc_tier2a_span(req.size, protected=state.protected)
            if alloc_2a is not None:
                state.prepared_cold.append(
                    _PreparedFileCopy(key, req.size, req.source_slice, alloc_2a, req.tensors)
                )
                continue
            drop_keys = [key, *(k for k, _ in state.cold_misses[idx + 1 :])] if cap_out else [key]
            with self._lock:
                events = self._clear_in_flight_locked(drop_keys)
            for k in drop_keys:
                state.in_flight.pop(k, None)
            self._signal_events(events)
            if cap_out:
                break

    @staticmethod
    def _build_prepared_cold_views(items: Sequence[_PreparedFileCopy]) -> dict[int, torch.Tensor]:
        built: dict[int, torch.Tensor] = {}
        for item in items:
            if item.error is not None:
                continue
            for source in item.tensors:
                tid = id(source)
                if tid not in built:
                    built[tid] = _alloc_view_for_source(item.alloc, source)
        return built

    def _acquire_and_fill_cold_files(self, state: _AcquireState) -> None:
        self._prepare_cold_file_allocs(state)
        if not state.prepared_cold:
            return
        self._file_cache.fill_batch(state.prepared_cold)

        built_cold = self._build_prepared_cold_views(state.prepared_cold)
        failed_2a: list[ArenaAllocation] = []
        events: list[threading.Event] = []
        try:
            with self._lock:
                while state.prepared_cold:
                    item = state.prepared_cold[0]
                    events.extend(self._clear_in_flight_locked((item.key,)))
                    state.in_flight.pop(item.key, None)
                    if item.error is not None:
                        logger.warning(
                            "Could not fill a pinned copy from the checkpoint; it stays pageable: %s",
                            item.error,
                        )
                        failed_2a.append(item.alloc)
                        state.prepared_cold.pop(0)
                        continue
                    entry = self._file_cache.commit_entry_locked(
                        item.key, item.size, item.alloc, tier=Tier.PINNED
                    )
                    self._hold_pinned_locked(entry, state.held_pinned, clear_drop_on_idle=True)
                    state.created.append(entry)
                    state.protected.add(item.key)
                    for source in item.tensors:
                        tid = id(source)
                        if tid in built_cold:
                            state.prebuilt_views[tid] = built_cold[tid]
                    self._release_pageable_locked((item.key,))
                    state.prepared_cold.pop(0)
        finally:
            built_cold.clear()
            self._signal_events(events)
            if failed_2a:
                for alloc in failed_2a:
                    alloc.release()
                self._tier2a.trim_empty(0)

    def _finalize_private_holds_locked(
        self,
        state: _AcquireState,
        drop_2a: list[ArenaAllocation],
        drop_2b: list[ArenaAllocation],
    ) -> None:
        unused: deque[_FileEntry] = deque()
        while state.unpromoted_holds:
            priv = state.unpromoted_holds.pop()
            if (
                priv.tier is Tier.PRIVATE
                and priv.key in state.requests
                and self._file_cache.entries.get(priv.key) is priv
            ):
                self._private_lru.pop(priv.key, None)
                state.held_private[priv.key] = priv
            else:
                unused.append(priv)
        if unused:
            self._release_entries_locked(
                unused, from_pin_lease=False, drop_2a=drop_2a, drop_2b=drop_2b
            )

        remaining_pageable = [
            k for k in state.pageable_keys if k not in state.held_pinned and k not in state.held_private
        ]
        self._hold_private_if_available_locked(remaining_pageable, state.requests, state.held_private)

    def _rollback_slow_acquire(self, state: _AcquireState) -> None:
        state.prebuilt_views.clear()
        drop_2a: list[ArenaAllocation] = [item.alloc for item in state.prepared_cold]
        state.prepared_cold.clear()
        drop_2b: list[ArenaAllocation] = []
        events: list[threading.Event] = []
        try:
            with self._lock:
                events = self._clear_in_flight_locked(list(state.in_flight))
                state.in_flight.clear()
                if state.promote_items or state.unpromoted_holds:
                    temp_privs = deque(e for e, _ in state.promote_items)
                    temp_privs.extend(state.unpromoted_holds)
                    state.promote_items.clear()
                    state.unpromoted_holds.clear()
                    self._release_entries_locked(
                        temp_privs, from_pin_lease=False, drop_2a=drop_2a, drop_2b=drop_2b
                    )
                self._release_pageable_locked(k for k in state.pageable_keys if k not in state.held_pinned)
                self._release_entries_locked(
                    deque(state.held_private.values()),
                    from_pin_lease=False,
                    drop_2a=drop_2a,
                    drop_2b=drop_2b,
                )
                self._release_entries_locked(
                    deque(state.held_pinned.values()),
                    from_pin_lease=True,
                    drop_2a=drop_2a,
                    drop_2b=drop_2b,
                )
                for entry in state.created:
                    if entry.leases == 0:
                        self._detach_idle_entry_locked(entry, drop_2a, drop_2b)
        finally:
            try:
                self._signal_events(events)
            finally:
                self._finish_dropped(drop_2a, drop_2b)

    def _run_slow_acquire(self, state: _AcquireState) -> PinLease:
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        try:
            exhausted = self._promote_private_misses(state)
            if not exhausted and state.cold_misses:
                self._acquire_and_fill_cold_files(state)
            elif state.cold_misses:
                with self._lock:
                    events = self._clear_in_flight_locked(k for k, _ in state.cold_misses)
                for k, _ in state.cold_misses:
                    state.in_flight.pop(k, None)
                self._signal_events(events)

            with self._lock:
                self._finalize_private_holds_locked(state, drop_2a, drop_2b)

            self._finish_dropped(drop_2a, drop_2b)
            lease = self._finish_lease_off_lock(state)
        except BaseException:
            self._finish_dropped(drop_2a, drop_2b)
            self._rollback_slow_acquire(state)
            raise

        try:
            self._enforce_budgets()
        except BaseException:
            lease.close()
            raise
        return lease

    def _rollback_fast_acquire(self, state: _AcquireState, requests: dict[FileKey, _Request]) -> None:
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        with self._lock:
            self._release_entries_locked(
                deque(state.held_private.values()),
                from_pin_lease=False,
                drop_2a=drop_2a,
                drop_2b=drop_2b,
            )
            self._release_entries_locked(
                deque(state.held_pinned.values()),
                from_pin_lease=True,
                drop_2a=drop_2a,
                drop_2b=drop_2b,
            )
            self._release_pageable_locked(k for k in requests if k not in state.held_pinned)
        self._finish_dropped(drop_2a, drop_2b)

    def _finish_fast_acquire(self, state: _AcquireState, requests: dict[FileKey, _Request]) -> PinLease:
        lease: PinLease | None = None
        try:
            lease = self._finish_lease_off_lock(state)
            self._enforce_budgets()
            return lease
        except BaseException:
            if lease is not None:
                lease.close()
            else:
                self._rollback_fast_acquire(state, requests)
                self._enforce_budgets()
            raise

    def _acquire_plain_only(self, parsed: _ParsedRequests) -> PinLease:
        state = _AcquireState(
            requests={},
            plain_tensors=parsed.plain_tensors,
            plain_pageable_bytes=parsed.plain_pageable_bytes,
        )
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        with self._lock:
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
            lease = self._commit_lease_locked(state, {})
        try:
            self._clear_state_tensors(reaped_states)
            if drop_2a or drop_2b:
                self._finish_dropped(drop_2a, drop_2b)
            if reaped_states:
                self._enforce_budgets()
        except BaseException:
            lease.close()
            raise
        return lease

    def acquire(self, tensors: Iterable[HostSource], *, pin: bool = True) -> PinLease:
        """Lease file slices or CPU storages for a transfer, pinning ``FileBackedTensor`` spans only if ``pin``."""
        parsed = self._requests(tensors)
        if not parsed.file_requests:
            return self._acquire_plain_only(parsed)

        requests = parsed.file_requests
        while True:
            reaped_states = []
            drop_2a = []
            drop_2b = []
            wait_ev: threading.Event | None = None
            fast_state: _AcquireState | None = None
            slow_state: _AcquireState | None = None
            try:
                with self._lock:
                    self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
                    wait_ev = self._first_in_flight_locked(requests)
                    if wait_ev is None:
                        fast_state = self._try_fast_acquire_locked(parsed, pin=pin)
                        if fast_state is None:
                            slow_state = self._claim_slow_acquire_locked(parsed)
            finally:
                try:
                    self._clear_state_tensors(reaped_states)
                    self._finish_dropped(drop_2a, drop_2b)
                except BaseException:
                    if slow_state is not None:
                        self._rollback_slow_acquire(slow_state)
                    elif fast_state is not None:
                        self._rollback_fast_acquire(fast_state, requests)
                    raise
            if wait_ev is not None:
                wait_ev.wait()
                continue
            if fast_state is not None:
                return self._finish_fast_acquire(fast_state, requests)
            assert slow_state is not None
            return self._run_slow_acquire(slow_state)

    def forget(self, tensors: Iterable[HostSource]) -> None:
        """Release cached Tier 2a/2b copies of ``FileBackedTensor`` spans once active leases close.

        Only ``FileBackedTensor`` spans are cached, so plain ``torch.Tensor`` items are
        accepted and ignored.
        """
        keys: set[FileKey] = set()
        for item in tensors:
            if isinstance(item, FileBackedTensor):
                if item.nbytes:
                    keys.add(_file_range_key(item))
            elif not isinstance(item, torch.Tensor):
                raise TypeError("PinManager.forget requires torch.Tensor or FileBackedTensor items")
        if not keys:
            return
        while True:
            reaped_states: list[_LeaseState] = []
            drop_2a: list[ArenaAllocation] = []
            drop_2b: list[ArenaAllocation] = []
            wait_ev: threading.Event | None = None
            with self._lock:
                self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
                wait_ev = self._first_in_flight_locked(keys)
                if wait_ev is None:
                    for key in keys:
                        entry = self._entry_locked(key)
                        if entry is None:
                            continue
                        if entry.leases > 0:
                            entry.drop_on_idle = True
                        else:
                            self._detach_idle_entry_locked(entry, drop_2a, drop_2b)
            self._clear_state_tensors(reaped_states)
            self._finish_dropped(drop_2a, drop_2b)
            if wait_ev is not None:
                wait_ev.wait()
                continue
            return

    # ------------------------------------------------------------------
    # Transfer and sticky bounce staging
    # ------------------------------------------------------------------

    def _transfer_plain_tensor(
        self, destination: torch.Tensor, source: torch.Tensor, *, non_blocking: bool
    ) -> None:
        if source.device.type != "cpu" or source.numel() == 0:
            destination.copy_(source, non_blocking=non_blocking)
            return
        to_cuda = destination.device.type == "cuda"
        if to_cuda and self._transfer_unpinned_cuda(destination, source, non_blocking=non_blocking):
            return
        if non_blocking and to_cuda:
            transfer_priority.copy_host_to_device(destination, source)
            return
        destination.copy_(source, non_blocking=non_blocking)

    def transfer(self, destination: torch.Tensor, source: HostSource, *, non_blocking: bool) -> None:
        """Copy ``source`` into ``destination``, routing Tier 2a, Tier 2b, or bounce/direct staging cleanly."""
        if not isinstance(source, FileBackedTensor):
            self._transfer_plain_tensor(destination, source, non_blocking=non_blocking)
            return

        if source.nbytes == 0:
            with torch.inference_mode(False):
                empty = torch.empty(source.shape, dtype=source.dtype, device="cpu")
            destination.copy_(empty, non_blocking=non_blocking)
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
                if not self._transfer_unpinned_cuda(destination, view, non_blocking=True):
                    transfer_priority.copy_host_to_device(destination, view)
                return

        self._transfer_locked_fallback(destination, source, to_cuda=to_cuda, non_blocking=non_blocking)

    def _acquire_leased_hold_locked(self, key: FileKey, *, is_pinned: bool) -> _FileEntry | None:
        if is_pinned:
            cand = self._pinned_entry_locked(key)
            if cand is not None:
                cand.leases += 1
                self._pinned_lru.pop(key, None)
            return cand
        priv = self._file_cache.entries.get(key)
        if priv is not None and priv.tier is Tier.PRIVATE:
            priv.leases += 1
            self._private_lru.pop(key, None)
            return priv
        return None

    @staticmethod
    def _require_pin_lease_for_async(entry: _FileEntry, *, asynchronous: bool) -> None:
        if asynchronous and entry.pin_leases == 0:
            raise RuntimeError(
                "Asynchronous transfer of pinned host storage outside a lease; acquire one "
                "over the tensors first (pin=False for a one-time transfer) and keep it "
                "until the transfer has completed."
            )

    def _acquire_transfer_hold_locked(
        self, source: FileBackedTensor, *, asynchronous: bool
    ) -> tuple[torch.Tensor | None, ArenaAllocation | None, bool, _FileEntry | None]:
        key = _file_range_key(source)

        leased = self._leased_views.get(id(source))
        if leased is not None:
            view, _count, is_pinned = leased
            held = self._acquire_leased_hold_locked(key, is_pinned=is_pinned)
            return view, None, is_pinned, held

        entry = self._entry_locked(key)
        if entry is not None:
            if entry.tier is Tier.PINNED:
                self._require_pin_lease_for_async(entry, asynchronous=asynchronous)
                entry.leases += 1
                self._pinned_lru.pop(key, None)
                return None, entry.alloc, True, entry
            if entry.size == source.nbytes and (not entry.drop_on_idle or entry.leases > 0):
                entry.leases += 1
                self._private_lru.pop(entry.key, None)
                return None, entry.alloc, False, entry

        return None, None, False, None

    def _transfer_locked_fallback(
        self,
        destination: torch.Tensor,
        source: FileBackedTensor,
        *,
        to_cuda: bool,
        non_blocking: bool,
    ) -> None:
        asynchronous = non_blocking and to_cuda
        view: torch.Tensor | None = None
        source_alloc: ArenaAllocation | None = None
        held_entry: _FileEntry | None = None
        try:
            with self._lock:
                view, source_alloc, is_pinned, held_entry = self._acquire_transfer_hold_locked(
                    source, asynchronous=asynchronous
                )
            if view is None and source_alloc is not None:
                view = _alloc_view_for_source(source_alloc, source)
            if view is None:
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

            if to_cuda and self._transfer_unpinned_cuda(destination, view, non_blocking=non_blocking):
                return
            if asynchronous:
                transfer_priority.copy_host_to_device(destination, view)
                return
            destination.copy_(view, non_blocking=non_blocking)
        finally:
            view = None
            source_alloc = None
            if held_entry is not None:
                drop_2a: list[ArenaAllocation] = []
                drop_2b: list[ArenaAllocation] = []
                with self._lock:
                    self._release_entries_locked(
                        deque([held_entry]),
                        from_pin_lease=False,
                        drop_2a=drop_2a,
                        drop_2b=drop_2b,
                    )
                self._finish_dropped(drop_2a, drop_2b)
                self._enforce_budgets()

    def _create_bounce_ring_off_lock(self, clear_gen: int) -> PinnedBounceRing | None:
        ring = PinnedBounceRing(
            slot_bytes=self._bounce_slot_bytes,
            num_slots=self._bounce_slots,
            min_bounce_bytes=self._min_bounce_bytes,
            backend=self._backend,
        )
        ring_bytes = self._bounce_slots * self._bounce_slot_bytes
        try:
            ok = ring.initialize()
            if (
                not ok
                and ring.registration_failures > 0
                and not ring.is_disabled
                and self._evict_for_runtime_retry(ring_bytes, protected=frozenset())
            ):
                ok = ring.initialize()
        except BaseException:
            self._discard_bounce_ring(ring)
            raise

        if not ok:
            self._discard_bounce_ring(ring)
            return None

        with self._lock:
            if (
                self._cleanup.bounce_ring is None
                and self._max_pinned_bytes != 0
                and self._bounce_slots != 0
                and self._clear_gen == clear_gen
            ):
                self._cleanup.bounce_ring = ring
                return ring
            winner = self._cleanup.bounce_ring
        self._discard_bounce_ring(ring)
        return winner if winner is not None and winner.is_usable else None

    def _get_or_create_bounce_ring(self) -> PinnedBounceRing | None:
        while True:
            with self._lock:
                if self._bounce_slots == 0 or self._max_pinned_bytes == 0:
                    return None
                existing = self._cleanup.bounce_ring
                clear_gen = self._clear_gen
            if existing is None:
                return self._create_bounce_ring_off_lock(clear_gen)
            if existing.is_usable:
                return existing
            detached: PinnedBounceRing | None = None
            with self._lock:
                if self._cleanup.bounce_ring is existing:
                    self._cleanup.bounce_ring = None
                    detached = existing
            if detached is not None:
                self._discard_bounce_ring(detached)

    def _discard_bounce_ring(self, ring: PinnedBounceRing) -> bool:
        unreg_failed = False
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
        return unreg_failed

    def _reap_completed_staging(self) -> None:
        snapshot: list[tuple[torch.cuda.Event, torch.Tensor]] = []
        with self._lock:
            while self._cleanup.pending_staging:
                snapshot.append(self._cleanup.pending_staging.popleft())
        if not snapshot:
            return
        still_pending = [item for item in snapshot if not item[0].query()]
        if still_pending:
            with self._lock:
                self._cleanup.pending_staging.extendleft(reversed(still_pending))

    def _record_pending_staging(self, items: Iterable[tuple[torch.cuda.Event, torch.Tensor]]) -> None:
        entries = list(items)
        if not entries:
            return
        with self._lock:
            self._cleanup.pending_staging.extend(entries)

    def _stream_file_slice_with_ring(
        self,
        ring: PinnedBounceRing,
        destination: torch.Tensor,
        source_slice: _FileSlice,
    ) -> bool:
        try:
            return ring.stream_file_slice_to_device(
                destination,
                source_slice,
                reader=self._reader,
            )
        except BaseException:
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.current_stream(destination.device).synchronize()
            raise

    def _transfer_uncached_file_tensor(
        self,
        destination: torch.Tensor,
        source: FileBackedTensor,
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
                    if ok and self._stream_file_slice_with_ring(ring, destination, source._span()):
                        if not non_blocking:
                            torch.cuda.current_stream(destination.device).synchronize()
                        return

        if to_cuda:
            self._reap_completed_staging()

        device_type = "cuda" if to_cuda else "cpu"
        if _is_contiguous_destination_eligible(
            destination,
            device_type=device_type,
            shape=source.shape,
            dtype=source.dtype,
            nbytes=source.nbytes,
            min_bytes=1,
        ):
            with open_verified_file_ref(source.file_ref) as handle, torch.inference_mode(
                destination.is_inference()
            ):
                dst_u8 = _as_flat_uint8(destination)
                if to_cuda and non_blocking:
                    items = _buffered_async_cuda_copy(
                        handle, source.offset, source.nbytes, dst_u8, destination.device
                    )
                    self._record_pending_staging(items)
                else:
                    _buffered_sync_copy(handle, source.offset, source.nbytes, dst_u8)
            return

        staged = source.read_cpu(max_bytes=None)
        with torch.inference_mode(destination.is_inference()):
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
        non_blocking: bool,
    ) -> bool:
        if not is_bounce_transfer_eligible(destination, source, min_bounce_bytes=self._min_bounce_bytes):
            return False
        ring = self._get_or_create_bounce_ring()
        if ring is None:
            return False
        with ring.use() as ok:
            if not ok:
                return False
            used = ring.copy_pageable_to_device(destination, source)
            if used and not non_blocking:
                torch.cuda.current_stream(destination.device).synchronize()
            return used

    # ------------------------------------------------------------------
    # Clear
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Release all idle Tier 2a/2b slabs and the sticky bounce ring.

        Active leases stay valid. The sticky bounce ring is detached under lock
        and drained off-lock so concurrent acquisitions never block on
        in-flight ring users. Failed unregistrations detach and retain their
        slabs safely without retry loops.
        """
        failed = 0
        reaped_states: list[_LeaseState] = []
        drop_2a: list[ArenaAllocation] = []
        drop_2b: list[ArenaAllocation] = []
        to_drain: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()
        with self._lock:
            self._clear_gen += 1
            self._reap_abandoned_leases_locked(reaped_states, drop_2a, drop_2b)
            to_drain.extend(self._cleanup.pending_staging)
            self._cleanup.pending_staging.clear()
            while self._pinned_lru:
                _, entry = self._pinned_lru.popitem(last=False)
                assert entry.leases == 0
                self._detach_idle_entry_locked(entry, drop_2a, drop_2b)
            while self._private_lru:
                _, priv = self._private_lru.popitem(last=False)
                assert priv.leases == 0
                self._detach_idle_entry_locked(priv, drop_2a, drop_2b)
            ring_to_close, self._cleanup.bounce_ring = self._cleanup.bounce_ring, None

        self._clear_state_tensors(reaped_states)
        try:
            _drain_pending_staging(to_drain)
        finally:
            if to_drain:
                with self._lock:
                    self._cleanup.pending_staging.extendleft(reversed(to_drain))
            try:
                failed += self._finish_dropped(drop_2a, drop_2b)
            finally:
                try:
                    failed += self._tier2a.trim_empty(0)
                finally:
                    try:
                        self._tier2b.trim_empty(0)
                    finally:
                        if ring_to_close is not None:
                            failed += int(self._discard_bounce_ring(ring_to_close))

        if failed:
            raise RuntimeError(f"Could not release {failed} host registration(s); storage remains retained")


host_pin_manager = PinManager()


def transfer_(destination: torch.Tensor, source: HostSource, *, non_blocking: bool) -> None:
    """Copy ``source`` into ``destination`` through the process-wide manager.

    Every host-to-device copy of a physical tensor or :class:`FileBackedTensor` goes
    through here, so a checkpoint file range pinned in a Tier 2a slab is read
    from that copy, Tier 2b, uncached checkpoint, and eligible pageable CPU
    ``torch.Tensor`` sources stream through the sticky ``PinnedBounceRing``,
    and uncached ``FileBackedTensor`` sources fall back to bounded positional
    buffered reads when bounce streaming is ineligible or unavailable. An
    asynchronous copy of pinned Tier 2a storage must run under a lease kept
    until completion, and raises otherwise; a synchronous copy needs none.
    """
    host_pin_manager.transfer(destination, source, non_blocking=non_blocking)


__all__ = ["HostSource", "PinLease", "PinManager", "PinStats", "TransferLease", "host_pin_manager", "transfer_"]
