"""Tier 2a pinned slab arena, Tier 2b private overflow arena, and re-exported bounce ring."""

from __future__ import annotations

import mmap
import threading
import weakref
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Self

import torch

from . import _host_memory as host_memory
from ._bounce_ring import (
    DEFAULT_BOUNCE_SLOT_BYTES,
    DEFAULT_BOUNCE_SLOTS,
    DEFAULT_MIN_BOUNCE_BYTES,
    PinnedBounceRing,
    _is_contiguous_destination_eligible,
    is_bounce_transfer_eligible,
)
from ._direct_io import DEFAULT_SECTOR_SIZE
from ._host_memory import AlignedRegion
from ._host_region import (
    _align_down,
    _align_up,
    _RegisteredRegion,
    _RegStatus,
    _storage_from_region,
    _validate_int,
    _validate_power_of_two,
)
from ._host_registration import HostRegistrationBackend, HostRegistrationError, RuntimeHostRegistration

DEFAULT_SLAB_BYTES = 128 * 1024 * 1024


class AllocFailure(Enum):
    """Reason why :meth:`HostSlabArena.try_allocate` declined an allocation."""

    BUDGET = "budget"
    CAPACITY = "capacity"
    REFUSED = "refused"
    OS_OOM = "os_oom"


@dataclass(frozen=True, slots=True)
class AllocResult:
    """Outcome returned by :meth:`HostSlabArena.try_allocate`."""

    allocation: ArenaAllocation | None
    failure: AllocFailure | None = None


@dataclass(frozen=True, slots=True)
class HostArenaStats:
    """Accounting snapshot for a :class:`HostSlabArena`."""

    pinned: bool
    max_bytes: int | None
    reserved_bytes: int
    used_bytes: int
    slab_count: int
    empty_slab_count: int
    live_allocations: int
    registration_failures: int
    unregistration_failures: int


def _alloc_from_spans(
    pointer: int, free_spans: list[tuple[int, int]], aligned_size: int, sub_align: int
) -> int | None:
    best_idx = -1
    best_waste = -1
    best_pad = 0
    for idx, (span_off, span_len) in enumerate(free_spans):
        pad = (-(pointer + span_off)) % sub_align
        if span_len < pad + aligned_size:
            continue
        waste = span_len - aligned_size
        if best_idx < 0 or waste < best_waste:
            best_idx = idx
            best_waste = waste
            best_pad = pad
            if waste == 0:
                break
    if best_idx < 0:
        return None

    span_off, span_len = free_spans.pop(best_idx)
    alloc_off = span_off + best_pad
    insert_pos = best_idx
    if best_pad > 0:
        free_spans.insert(insert_pos, (span_off, best_pad))
        insert_pos += 1
    tail = (span_off + span_len) - (alloc_off + aligned_size)
    if tail > 0:
        free_spans.insert(insert_pos, (alloc_off + aligned_size, tail))
    return alloc_off


class _Slab:
    """One OS-allocated (and optionally runtime-registered) slab with best-fit coalescing spans."""

    __slots__ = (
        "backing",
        "free_spans",
        "live_allocations",
        "lock",
        "pointer",
        "size",
        "storage",
        "used_bytes",
    )

    def __init__(self, size: int, backing: _RegisteredRegion) -> None:
        self.size = size
        self.backing = backing
        self.pointer = backing.pointer
        self.free_spans: list[tuple[int, int]] = [(0, size)]
        self.used_bytes = 0
        self.live_allocations = 0
        self.lock = threading.Lock()
        self.storage: torch.UntypedStorage | None = None

    def ensure_storage(self) -> torch.UntypedStorage:
        with self.lock:
            if self.storage is not None:
                return self.storage
            self.storage = _storage_from_region(self.backing.region)
            return self.storage

    def clear_storage(self) -> None:
        with self.lock:
            self.storage = None

    def _alloc(self, aligned_size: int, sub_align: int) -> int | None:
        alloc_off = _alloc_from_spans(self.pointer, self.free_spans, aligned_size, sub_align)
        if alloc_off is not None:
            self.used_bytes += aligned_size
            self.live_allocations += 1
        return alloc_off

    def _free(self, offset: int, aligned_size: int) -> None:
        self.used_bytes -= aligned_size
        self.live_allocations -= 1
        idx = bisect_left(self.free_spans, (offset, 0))
        new_off = offset
        new_len = aligned_size

        if idx > 0:
            prev_off, prev_len = self.free_spans[idx - 1]
            if prev_off + prev_len == new_off:
                new_off = prev_off
                new_len += prev_len
                self.free_spans.pop(idx - 1)
                idx -= 1
        if idx < len(self.free_spans):
            next_off, next_len = self.free_spans[idx]
            if new_off + new_len == next_off:
                new_len += next_len
                self.free_spans.pop(idx)

        self.free_spans.insert(idx, (new_off, new_len))


def _clear_slab_storages(slabs: list[_Slab]) -> None:
    for slab in slabs:
        slab.clear_storage()


class ArenaAllocation:
    """Sub-allocated byte slice inside a :class:`HostSlabArena` slab.

    Caller contract: any exported ``memoryview``, ``as_uint8_tensor()``, or
    ``tensor_view()`` must be released before calling :meth:`release`.
    """

    __slots__ = (
        "_arena",
        "_released",
        "_slab",
        "_unaligned_storage",
        "data_length",
        "head_pad",
        "offset",
        "size",
    )

    def __init__(
        self,
        arena: HostSlabArena,
        slab: _Slab,
        offset: int,
        size: int,
        head_pad: int,
        data_length: int,
    ) -> None:
        self._arena: HostSlabArena | None = arena
        self._slab: _Slab | None = slab
        self._released = False
        self._unaligned_storage: torch.UntypedStorage | None = None
        self.offset = offset
        self.size = size
        self.head_pad = head_pad
        self.data_length = data_length

    @property
    def is_pinned(self) -> bool:
        slab = self._slab
        return not self._released and slab is not None and slab.backing.registered

    @property
    def released(self) -> bool:
        return self._released

    @property
    def aligned_pointer(self) -> int:
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        return slab.pointer + self.offset

    @property
    def pointer(self) -> int:
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        return slab.pointer + self.offset + self.head_pad

    def aligned_view(self) -> memoryview:
        """Writable ``memoryview`` of the sector-aligned allocation span."""
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        return memoryview(slab.backing.region)[self.offset : self.offset + self.size]

    def payload_view(self) -> memoryview:
        """Writable ``memoryview`` of the payload at ``offset + head_pad``."""
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        start = self.offset + self.head_pad
        return memoryview(slab.backing.region)[start : start + self.data_length]

    def payload_storage(self) -> torch.UntypedStorage:
        """Return a byte-aligned ``torch.UntypedStorage`` over this allocation's payload."""
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        with slab.lock:
            if self._released:
                raise RuntimeError("ArenaAllocation has been released.")
            if self._unaligned_storage is not None:
                return self._unaligned_storage
            self._unaligned_storage = _storage_from_region(
                slab.backing.region, self.offset + self.head_pad, self.data_length
            )
            return self._unaligned_storage

    def as_uint8_tensor(self) -> torch.Tensor:
        """Return a 1-D ``torch.uint8`` CPU tensor over this allocation's payload."""
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        storage = slab.ensure_storage()
        return torch.empty(0, dtype=torch.uint8, device="cpu").set_(
            storage, self.offset + self.head_pad, (self.data_length,), (1,)
        )

    def _validate_template_extent(self, template: torch.Tensor) -> None:
        if template.layout is not torch.strided:
            raise ValueError(f"ArenaAllocation.tensor_view requires a strided tensor, got {template.layout}.")
        elem_size = template.element_size()
        storage_offset = template.storage_offset()
        if storage_offset < 0:
            raise ValueError(f"Template tensor has negative storage_offset {storage_offset}.")
        offset_bytes = storage_offset * elem_size
        if template.numel() == 0:
            required = offset_bytes
        else:
            max_elem = 0
            for dim_size, dim_stride in zip(template.shape, template.stride(), strict=True):
                if dim_size > 1:
                    if dim_stride < 0:
                        raise ValueError("Negative strides are not supported in ArenaAllocation.tensor_view.")
                    max_elem += (dim_size - 1) * dim_stride
            required = offset_bytes + (max_elem + 1) * elem_size
        if required > self.data_length:
            raise ValueError(
                f"Template tensor requires {required} bytes, exceeding allocation payload {self.data_length}."
            )

    def tensor_view(self, template: torch.Tensor) -> torch.Tensor:
        """Build a CPU tensor matching ``template``'s dtype, shape, stride, and offset."""
        slab = self._slab
        if self._released or slab is None:
            raise RuntimeError("ArenaAllocation has been released.")
        self._validate_template_extent(template)
        payload_off = self.offset + self.head_pad
        elem_size = template.element_size()
        if payload_off % elem_size == 0:
            storage = slab.ensure_storage()
            elem_offset = (payload_off // elem_size) + template.storage_offset()
        else:
            storage = self.payload_storage()
            elem_offset = template.storage_offset()
        view = torch.empty(0, dtype=template.dtype, device="cpu").set_(
            storage,
            elem_offset,
            template.shape,
            template.stride(),
        )
        if template.is_conj():
            view = view.conj()
        if template.is_neg():
            view = torch._neg_view(view)
        return view

    def release(self) -> None:
        """Surrender this handle and return its byte span to the arena (idempotent)."""
        slab = self._slab
        if slab is None:
            return
        with slab.lock:
            if self._released or self._slab is None or self._arena is None:
                return
            arena = self._arena
            self._released = True
            self._arena = None
            self._slab = None
            stale_storage = self._unaligned_storage
            self._unaligned_storage = None
        del stale_storage
        arena._return_slab_span(slab, self.offset, self.size)


class HostSlabArena:
    """Chunked Tier 2a (pinned) or Tier 2b (private pageable) host memory arena.

    Manages fixed-size OS slabs with explicit :meth:`ArenaAllocation.release`
    lifetimes. Shared tensor exports keep an OS mapping alive until GC, while
    empty slabs are unregistered and freed via :meth:`trim_empty`, :meth:`clear`,
    or :meth:`close` (failed unregistrations detach the slab and retain its
    mapping safely in ``_RETAINED_REGIONS``).

    Lock ordering is strictly ``_slab_op_lock -> _lock -> slab.lock``; slab creation
    and reclamation drop ``_lock`` while holding ``_slab_op_lock``, and ``slab.lock``
    or ``_RegisteredRegion`` state locks are never acquired while holding ``_lock``.
    """

    def __init__(
        self,
        *,
        pinned: bool,
        max_bytes: int | None = None,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        backend: HostRegistrationBackend | None = None,
        allocator: Callable[[int], AlignedRegion] | None = None,
    ) -> None:
        if max_bytes is not None:
            _validate_int(max_bytes, "max_bytes", minimum=0)
        _validate_int(slab_bytes, "slab_bytes", minimum=1)
        if slab_bytes % mmap.PAGESIZE != 0:
            raise ValueError(f"slab_bytes must be a multiple of {mmap.PAGESIZE}, got {slab_bytes!r}.")

        self._pinned = pinned
        self._max_bytes = max_bytes
        self._slab_bytes = slab_bytes
        self._backend: HostRegistrationBackend | None = (
            None if not pinned else (RuntimeHostRegistration() if backend is None else backend)
        )
        self._allocator: Callable[[int], AlignedRegion] = (
            host_memory.allocate_aligned_region if allocator is None else allocator
        )

        self._lock = threading.Lock()
        self._slab_op_lock = threading.Lock()
        self._slabs: list[_Slab] = []
        self._reserved_bytes = 0
        self._used_bytes = 0
        self._live_allocations = 0
        self._registration_failures = 0
        self._unregistration_failures = 0
        self._closed = False
        fin: weakref.finalize[[list[_Slab]], Any] = weakref.finalize(
            self, _clear_slab_storages, self._slabs
        )
        fin.atexit = False
        self._storage_finalizer = fin

    @staticmethod
    def min_slab_bytes(
        data_length: int,
        *,
        head_pad: int = 0,
        alignment: int = DEFAULT_SECTOR_SIZE,
    ) -> int:
        """Return the minimum page-rounded slab size needed for one allocation."""
        _validate_int(data_length, "data_length", minimum=1)
        _validate_int(head_pad, "head_pad", minimum=0)
        _validate_power_of_two(alignment, "alignment")
        sub_align = max(alignment, mmap.PAGESIZE)
        aligned_size = _align_up(head_pad + data_length, sub_align)
        return _align_up(aligned_size + max(0, sub_align - mmap.PAGESIZE), mmap.PAGESIZE)

    @property
    def reserved_bytes(self) -> int:
        """Total OS-allocated bytes currently committed in open slabs."""
        with self._lock:
            return self._reserved_bytes

    @property
    def max_bytes(self) -> int | None:
        with self._lock:
            return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int | None) -> None:
        if value is not None:
            _validate_int(value, "max_bytes", minimum=0)
        with self._lock:
            self._max_bytes = value
        if value is not None:
            self._reclaim_empty_slabs(value)

    @property
    def stats(self) -> HostArenaStats:
        with self._lock:
            empty_slabs = sum(1 for slab in self._slabs if slab.live_allocations == 0)
            return HostArenaStats(
                pinned=self._pinned,
                max_bytes=self._max_bytes,
                reserved_bytes=self._reserved_bytes,
                used_bytes=self._used_bytes,
                slab_count=len(self._slabs),
                empty_slab_count=empty_slabs,
                live_allocations=self._live_allocations,
                registration_failures=self._registration_failures,
                unregistration_failures=self._unregistration_failures,
            )

    def _effective_max_locked(self, max_bytes: int | None) -> int | None:
        if self._max_bytes is None:
            return max_bytes
        if max_bytes is None:
            return self._max_bytes
        return min(self._max_bytes, max_bytes)

    def _pop_empty_slabs_locked(self, target_bytes: int) -> list[_Slab]:
        extra: list[_Slab] = []
        remaining: list[_Slab] = []
        projected = self._reserved_bytes
        for slab in self._slabs:
            if slab.live_allocations == 0 and projected > target_bytes:
                extra.append(slab)
                projected -= slab.size
            else:
                remaining.append(slab)
        if extra:
            self._slabs[:] = remaining
            self._reserved_bytes = projected
        return extra

    def _reclaim_empty_slabs_under_op_lock(self, target_bytes: int) -> int:
        with self._lock:
            extra = self._pop_empty_slabs_locked(target_bytes)
        if not extra:
            return 0
        failed = 0
        try:
            while extra:
                slab = extra.pop(0)
                slab.clear_storage()
                if not slab.backing.release_or_retain() and slab.backing.registered:
                    failed += 1
        finally:
            _clear_slab_storages(extra)
            extra.clear()
            if failed:
                with self._lock:
                    self._unregistration_failures += failed
        return failed

    def _reclaim_empty_slabs(self, target_bytes: int) -> int:
        with self._slab_op_lock:
            return self._reclaim_empty_slabs_under_op_lock(target_bytes)

    def _alloc_existing_locked(
        self, aligned_size: int, sub_align: int, head_pad: int, data_length: int
    ) -> ArenaAllocation | None:
        for slab in self._slabs:
            offset = slab._alloc(aligned_size, sub_align)
            if offset is not None:
                try:
                    alloc = ArenaAllocation(self, slab, offset, aligned_size, head_pad, data_length)
                except BaseException:
                    slab._free(offset, aligned_size)
                    raise
                self._used_bytes += aligned_size
                self._live_allocations += 1
                return alloc
        return None

    def _try_backing_once(self, size: int) -> tuple[_RegisteredRegion | None, AllocFailure | None]:
        try:
            backing, status = _RegisteredRegion.allocate(
                size,
                allocator=self._allocator,
                pinned=self._pinned,
                backend=self._backend,
                context_label="host arena slab",
            )
        except HostRegistrationError:
            with self._lock:
                self._registration_failures += 1
            raise
        if status in (_RegStatus.CAPACITY, _RegStatus.REFUSED):
            with self._lock:
                self._registration_failures += 1
        if backing is not None:
            return backing, None
        if status is _RegStatus.REFUSED:
            return None, AllocFailure.REFUSED
        if status is _RegStatus.OS_FAILED:
            return None, AllocFailure.OS_OOM
        return None, AllocFailure.CAPACITY

    def _allocate_slab_backing_under_op_lock(
        self, candidate_size: int, min_slab_size: int
    ) -> tuple[tuple[int, _RegisteredRegion] | None, AllocFailure | None]:
        backing, failure = self._try_backing_once(candidate_size)
        if backing is not None:
            return (candidate_size, backing), None
        if failure is AllocFailure.REFUSED:
            return None, AllocFailure.REFUSED

        with self._lock:
            has_empty = any(slab.live_allocations == 0 for slab in self._slabs)
        if has_empty:
            self._reclaim_empty_slabs_under_op_lock(0)
            backing, failure = self._try_backing_once(candidate_size)
            if backing is not None:
                return (candidate_size, backing), None
            if failure is AllocFailure.REFUSED:
                return None, AllocFailure.REFUSED

        if candidate_size > min_slab_size:
            backing, min_failure = self._try_backing_once(min_slab_size)
            if backing is not None:
                return (min_slab_size, backing), None
            failure = min_failure
        return None, failure

    @staticmethod
    def _validate_alloc_args(
        data_length: int,
        head_pad: int,
        alignment: int,
        max_bytes: int | None,
    ) -> tuple[int, int, int]:
        _validate_int(data_length, "data_length", minimum=1)
        _validate_int(head_pad, "head_pad", minimum=0)
        _validate_power_of_two(alignment, "alignment")
        if max_bytes is not None:
            _validate_int(max_bytes, "max_bytes", minimum=0)
        sub_align = max(alignment, mmap.PAGESIZE)
        aligned_size = _align_up(head_pad + data_length, sub_align)
        min_slab_size = _align_up(aligned_size + max(0, sub_align - mmap.PAGESIZE), mmap.PAGESIZE)
        return sub_align, aligned_size, min_slab_size

    def _ensure_open_and_budget_locked(
        self, aligned_size: int, max_bytes: int | None
    ) -> tuple[int | None, bool]:
        if self._closed:
            raise RuntimeError("HostSlabArena is closed.")
        effective_max = self._effective_max_locked(max_bytes)
        over_used = effective_max is not None and self._used_bytes + aligned_size > effective_max
        return effective_max, over_used

    def _reconcile_excess_and_reuse_under_op_lock(
        self,
        aligned_size: int,
        sub_align: int,
        head_pad: int,
        data_length: int,
        max_bytes: int | None,
    ) -> tuple[ArenaAllocation | None, AllocFailure | None]:
        with self._lock:
            effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
            if over_used:
                return None, AllocFailure.BUDGET
            trim_target = (
                effective_max
                if effective_max is not None and self._reserved_bytes > effective_max
                else None
            )
        if trim_target is not None:
            self._reclaim_empty_slabs_under_op_lock(trim_target)
        with self._lock:
            effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
            if over_used or (effective_max is not None and self._reserved_bytes > effective_max):
                return None, AllocFailure.BUDGET
            alloc = self._alloc_existing_locked(aligned_size, sub_align, head_pad, data_length)
            return alloc, None

    def _plan_new_slab_under_op_lock(
        self, min_slab_size: int, aligned_size: int, max_bytes: int | None
    ) -> int | None:
        trim_target: int | None = None
        with self._lock:
            effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
            if over_used:
                return None
            if effective_max is not None:
                if min_slab_size > effective_max:
                    return None
                if self._reserved_bytes + min_slab_size > effective_max:
                    empty_bytes = sum(slab.size for slab in self._slabs if slab.live_allocations == 0)
                    if self._reserved_bytes - empty_bytes + min_slab_size > effective_max:
                        return None
                    trim_target = effective_max - min_slab_size
        if trim_target is not None:
            self._reclaim_empty_slabs_under_op_lock(trim_target)
        with self._lock:
            effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
            if over_used:
                return None
            desired = max(min_slab_size, self._slab_bytes)
            if effective_max is None:
                return desired
            headroom = _align_down(effective_max - self._reserved_bytes, mmap.PAGESIZE)
            return min(desired, headroom) if headroom >= min_slab_size else None

    def _commit_new_slab_under_op_lock(
        self,
        final_size: int,
        backing: _RegisteredRegion,
        aligned_size: int,
        sub_align: int,
        head_pad: int,
        data_length: int,
        max_bytes: int | None,
    ) -> AllocResult:
        committed = False
        try:
            with self._lock:
                effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
                if over_used or (
                    effective_max is not None and self._reserved_bytes + final_size > effective_max
                ):
                    return AllocResult(None, AllocFailure.BUDGET)
                slab = _Slab(final_size, backing)
                offset = slab._alloc(aligned_size, sub_align)
                if offset is None:
                    raise RuntimeError("Newly created slab could not satisfy alignment.")
                alloc = ArenaAllocation(self, slab, offset, aligned_size, head_pad, data_length)
                self._reserved_bytes += final_size
                self._slabs.append(slab)
                self._used_bytes += aligned_size
                self._live_allocations += 1
                committed = True
                return AllocResult(alloc, None)
        finally:
            if not committed and not backing.release_or_retain() and backing.registered:
                with self._lock:
                    self._unregistration_failures += 1

    def _allocate_slow_under_op_lock(
        self,
        min_slab_size: int,
        aligned_size: int,
        sub_align: int,
        head_pad: int,
        data_length: int,
        max_bytes: int | None,
    ) -> AllocResult:
        alloc, failure = self._reconcile_excess_and_reuse_under_op_lock(
            aligned_size, sub_align, head_pad, data_length, max_bytes
        )
        if alloc is not None:
            return AllocResult(alloc, None)
        if failure is not None:
            return AllocResult(None, failure)

        candidate_size = self._plan_new_slab_under_op_lock(min_slab_size, aligned_size, max_bytes)
        if candidate_size is None:
            return AllocResult(None, AllocFailure.BUDGET)

        result, failure = self._allocate_slab_backing_under_op_lock(candidate_size, min_slab_size)
        if result is None:
            return AllocResult(None, failure)
        final_size, backing = result
        return self._commit_new_slab_under_op_lock(
            final_size, backing, aligned_size, sub_align, head_pad, data_length, max_bytes
        )

    def try_allocate(
        self,
        data_length: int,
        *,
        head_pad: int = 0,
        alignment: int = DEFAULT_SECTOR_SIZE,
        max_bytes: int | None = None,
    ) -> AllocResult:
        """Try to sub-allocate ``head_pad + data_length`` and return an :class:`AllocResult`."""
        sub_align, aligned_size, min_slab_size = self._validate_alloc_args(
            data_length, head_pad, alignment, max_bytes
        )
        with self._lock:
            effective_max, over_used = self._ensure_open_and_budget_locked(aligned_size, max_bytes)
            if over_used:
                return AllocResult(None, AllocFailure.BUDGET)
            if effective_max is None or self._reserved_bytes <= effective_max:
                alloc = self._alloc_existing_locked(aligned_size, sub_align, head_pad, data_length)
                if alloc is not None:
                    return AllocResult(alloc, None)

        with self._slab_op_lock:
            return self._allocate_slow_under_op_lock(
                min_slab_size, aligned_size, sub_align, head_pad, data_length, max_bytes
            )

    def allocate(
        self,
        data_length: int,
        *,
        head_pad: int = 0,
        alignment: int = DEFAULT_SECTOR_SIZE,
        max_bytes: int | None = None,
    ) -> ArenaAllocation | None:
        """Allocate a byte span of ``head_pad + data_length`` inside the arena."""
        return self.try_allocate(
            data_length,
            head_pad=head_pad,
            alignment=alignment,
            max_bytes=max_bytes,
        ).allocation

    def _return_slab_span(self, slab: _Slab, offset: int, aligned_size: int) -> None:
        trim_target: int | None = None
        with self._lock:
            slab._free(offset, aligned_size)
            self._used_bytes -= aligned_size
            self._live_allocations -= 1
            if slab.live_allocations == 0 and slab in self._slabs:
                if self._closed:
                    trim_target = 0
                elif self._max_bytes is not None and self._reserved_bytes > self._max_bytes:
                    trim_target = self._max_bytes
        if trim_target is not None:
            self._reclaim_empty_slabs(trim_target)

    def trim_empty(self, target_bytes: int = 0) -> int:
        """Unregister and free empty slabs down to ``target_bytes``; return failed count."""
        _validate_int(target_bytes, "target_bytes", minimum=0)
        return self._reclaim_empty_slabs(target_bytes)

    def clear(self) -> None:
        """Unregister and free all empty slabs while keeping the arena open."""
        failed = self.trim_empty(0)
        if failed:
            raise RuntimeError(
                f"Could not release {failed} host arena slab(s); storage remains retained."
            )

    def close(self) -> None:
        """Close the arena, wait for in-flight slab operations, and free all empty slabs."""
        with self._lock:
            self._closed = True
        with self._slab_op_lock:
            failed = self._reclaim_empty_slabs_under_op_lock(0)
        if failed:
            raise RuntimeError(
                f"Could not release {failed} host arena slab(s); storage remains retained."
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_BOUNCE_SLOTS",
    "DEFAULT_BOUNCE_SLOT_BYTES",
    "DEFAULT_MIN_BOUNCE_BYTES",
    "DEFAULT_SLAB_BYTES",
    "AllocFailure",
    "AllocResult",
    "ArenaAllocation",
    "HostArenaStats",
    "HostSlabArena",
    "PinnedBounceRing",
    "_is_contiguous_destination_eligible",
    "is_bounce_transfer_eligible",
]
