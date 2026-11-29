"""Registration ownership, page accounting, Tier 2a/2b arenas, and explicit pin leases."""

import ctypes
import gc
import logging
import mmap
import os
import random
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import piper_offload._host_memory as host_memory
import piper_offload._host_memory_linux as linux_memory
import piper_offload._host_memory_windows as windows_memory
import piper_offload._host_region as host_region_mod
import piper_offload._host_registration as registration_module
import piper_offload._pin_stores as pin_stores_mod
import piper_offload.file_tensor as file_tensor_module
import piper_offload.pin_manager as pin_module
from piper_offload import CheckpointManifest, PinManager, host_pin_manager
from piper_offload._bounce_ring import _RingState
from piper_offload._direct_io import DEFAULT_COALESCE_THRESHOLD, DirectFileReader
from piper_offload._host_memory_windows import VirtualRegion
from piper_offload._host_registration import (
    HostRegistrationError,
    HostRegistrationRefusedError,
    RuntimeHostRegistration,
)
from piper_offload._pin_stores import HostSource, Tier, _file_range_key
from piper_offload.file_tensor import FileRef, FileSlice, FileTensor
from piper_offload.host_arena import ArenaAllocation, HostSlabArena, PinnedBounceRing
from piper_offload.pin_manager import PinLease, TransferLease

PAGE = mmap.PAGESIZE
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP device required")


def _tensors(*ranges: tuple[int, int]) -> list[torch.Tensor]:
    size = max(start + length for start, length in ranges)
    buffer = mmap.mmap(-1, size)
    return [torch.frombuffer(buffer, dtype=torch.uint8, offset=start, count=length) for start, length in ranges]


class FakeBackend:
    def __init__(self) -> None:
        self.registered: dict[int, int] = {}
        self.register_calls: list[tuple[int, int]] = []
        self.unregister_calls: list[int] = []
        self.refuse: set[int] = set()
        self.register_errors: set[int] = set()
        self.unregister_errors: set[int] = set()
        self.capacity: int | None = None
        # Registration and memory calls in the order they happened.
        self.events: list[tuple[str, int]] = []

    def register(self, pointer: int, size: int) -> bool:
        self.register_calls.append((pointer, size))
        self.events.append(("register", pointer))
        if pointer in self.register_errors:
            raise HostRegistrationError("registration", 700)
        if pointer in self.refuse:
            return False
        if self.capacity is not None and sum(self.registered.values()) + size > self.capacity:
            return False
        assert pointer not in self.registered
        self.registered[pointer] = size
        return True

    def unregister(self, pointer: int) -> None:
        self.unregister_calls.append(pointer)
        self.events.append(("unregister", pointer))
        if pointer in self.unregister_errors:
            raise HostRegistrationError("unregistration", 700)
        del self.registered[pointer]


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def manager(backend: FakeBackend):
    result = PinManager(4 * PAGE, max_private_bytes=8 * PAGE, backend=backend)
    yield result
    backend.unregister_errors.clear()
    result.clear()


@pytest.fixture
def direct_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Every (offset, length) read through ``DirectFileReader.read_into``."""
    recorded: list[tuple[int, int]] = []
    original = DirectFileReader.read_into

    def recording(self: DirectFileReader, requests) -> None:
        for req in requests:
            recorded.append((req.source.offset, req.source.length))
        original(self, requests)

    monkeypatch.setattr(DirectFileReader, "read_into", recording)
    return recorded


def test_default_budget_is_finite_without_initializing_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_runtime():
        raise AssertionError("construction and configuration must not initialize CUDA/HIP")

    monkeypatch.setattr(registration_module, "_load_runtime", unexpected_runtime)
    manager = PinManager()
    assert manager.max_pinned_bytes == pin_module._DEFAULT_PIN_BUDGET == host_memory.default_pin_budget()
    assert manager.max_private_bytes == pin_module._DEFAULT_PRIVATE_BUDGET == host_memory.default_private_budget()
    assert manager.max_pinned_bytes is not None and manager.max_pinned_bytes > 0
    assert manager.max_private_bytes is not None and manager.max_private_bytes >= 0
    assert manager.max_pinned_bytes % PAGE == 0
    assert manager.max_private_bytes % PAGE == 0
    assert host_pin_manager.max_pinned_bytes == manager.max_pinned_bytes
    assert host_pin_manager.max_private_bytes == manager.max_private_bytes
    unbounded = PinManager(None, max_private_bytes=None)
    assert unbounded.max_pinned_bytes is None
    assert unbounded.max_private_bytes is None
    manager.max_pinned_bytes = PAGE
    manager.max_pinned_bytes = None
    manager.max_private_bytes = 2 * PAGE
    manager.max_private_bytes = None
    assert manager.stats.max_pinned_bytes is None
    assert manager.stats.max_private_bytes is None
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.private_copy_bytes == 0
    assert manager.stats.bounce_bytes == 0


def test_default_budget_is_70_and_10_percent_on_linux(monkeypatch) -> None:
    monkeypatch.setattr(host_memory, "available_memory", linux_memory.available_memory)
    monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", linux_memory.DEFAULT_PIN_FRACTION)
    monkeypatch.setattr(host_memory, "DEFAULT_PRIVATE_FRACTION", linux_memory.DEFAULT_PRIVATE_FRACTION)
    values = {"SC_PHYS_PAGES": 100, "SC_PAGE_SIZE": PAGE}
    monkeypatch.setattr(linux_memory.os, "sysconf", values.__getitem__, raising=False)
    monkeypatch.setattr(linux_memory, "_PROC_CGROUP", "/nonexistent/cgroup")
    assert host_memory.default_pin_budget() == 70 * PAGE
    assert host_memory.default_private_budget() == 10 * PAGE


def _cgroups(monkeypatch, tmp_path, membership: str, files: dict[str, str]) -> None:
    """Fake the process's cgroup membership and a cgroup mount holding ``files``."""
    monkeypatch.setattr(host_memory, "available_memory", linux_memory.available_memory)
    monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", linux_memory.DEFAULT_PIN_FRACTION)
    monkeypatch.setattr(host_memory, "DEFAULT_PRIVATE_FRACTION", linux_memory.DEFAULT_PRIVATE_FRACTION)
    values = {"SC_PHYS_PAGES": 100, "SC_PAGE_SIZE": PAGE}
    monkeypatch.setattr(linux_memory.os, "sysconf", values.__getitem__, raising=False)
    (tmp_path / "cgroup").write_text(membership)
    for relative, text in files.items():
        path = tmp_path / "mount" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    monkeypatch.setattr(linux_memory, "_PROC_CGROUP", str(tmp_path / "cgroup"))
    monkeypatch.setattr(linux_memory, "_CGROUP_MOUNT", str(tmp_path / "mount"))


@pytest.mark.parametrize(
    ("membership", "files", "expected_pin_pages", "expected_private_pages"),
    [
        ("0::/a/b\n", {"a/b/memory.max": "20", "a/memory.max": "max", "memory.max": "max"}, 14, 2),
        ("0::/a/b\n", {"a/b/memory.max": "max", "a/memory.max": "10"}, 7, 1),
        ("0::/\n", {"memory.max": "30"}, 21, 3),
        ("0::/a\n", {"a/memory.max": "max", "memory.max": "max"}, 70, 10),
        ("4:memory:/a\n", {"memory/a/memory.limit_in_bytes": "20"}, 14, 2),
        ("4:memory:/a\n", {"memory/a/memory.limit_in_bytes": "9223372036854771712"}, 70, 10),
        ("3:cpu:/a\n", {"cpu/a/memory.max": "2"}, 70, 10),
    ],
    ids=[
        "v2-own", "v2-ancestor", "v2-namespaced-root", "v2-unlimited", "v1", "v1-unlimited", "no-memory-controller",
    ],
)
def test_default_budget_is_bounded_by_the_process_cgroup(
    monkeypatch, tmp_path, membership, files, expected_pin_pages, expected_private_pages,
) -> None:
    # Small numbers are page counts; the v1 unlimited sentinel is passed through.
    scaled = {
        name: str(int(text) * PAGE) if text.isdigit() and len(text) < 10 else text for name, text in files.items()
    }
    _cgroups(monkeypatch, tmp_path, membership, scaled)
    assert host_memory.default_pin_budget() == expected_pin_pages * PAGE
    assert host_memory.default_private_budget() == expected_private_pages * PAGE


@pytest.mark.parametrize("success", [False, True])
def test_windows_default_budget_uses_physical_ram_without_cuda(monkeypatch, success) -> None:
    def query(pointer):
        status = pointer._obj
        assert status.length == 64
        status.total_physical = 100 * PAGE
        return success

    monkeypatch.setattr(host_memory, "available_memory", windows_memory.available_memory)
    monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", windows_memory.DEFAULT_PIN_FRACTION)
    monkeypatch.setattr(host_memory, "DEFAULT_PRIVATE_FRACTION", windows_memory.DEFAULT_PRIVATE_FRACTION)
    monkeypatch.setattr(
        windows_memory.ctypes, "WinDLL",
        lambda *_args, **_kwargs: SimpleNamespace(GlobalMemoryStatusEx=Mock(side_effect=query)), raising=False,
    )
    assert host_memory.default_pin_budget() == (45 * PAGE if success else 0)
    assert host_memory.default_private_budget() == (30 * PAGE if success else 0)


def test_unknown_physical_ram_disables_default_admission(monkeypatch) -> None:
    monkeypatch.setattr(host_memory, "available_memory", linux_memory.available_memory)
    monkeypatch.setattr(linux_memory.os, "sysconf", Mock(side_effect=OSError("unavailable")), raising=False)
    assert host_memory.default_pin_budget() == 0
    assert host_memory.default_private_budget() == 0


def test_zero_budget_disables_registration_without_initializing_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_runtime():
        raise AssertionError("zero budget must not initialize CUDA/HIP")

    monkeypatch.setattr(registration_module, "_load_runtime", unexpected_runtime)
    manager = PinManager(0)
    tensor = torch.ones(8)
    with manager.acquire([tensor]) as lease:
        assert lease.registered_bytes == 0
        assert lease.pageable_bytes == tensor.nbytes
    assert manager.stats.pinned_bytes == 0


def test_aliases_share_whole_allocation_and_reference_counts(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, 2 * PAGE))
    view = tensor[64:128:2]
    first = manager.acquire([tensor, view, tensor])
    second = manager.acquire([view])
    assert backend.register_calls == [(tensor.data_ptr(), tensor.nbytes)]
    assert first.registered_bytes == second.registered_bytes == tensor.nbytes
    assert first.pageable_bytes == 0
    assert manager.stats.active_leases == 2

    first.close()
    first.close()
    manager.clear()
    assert backend.unregister_calls == []
    second.close()
    assert manager.stats.idle_registrations == 1
    with manager.acquire([tensor]):
        assert len(backend.register_calls) == 1
    manager.clear()
    assert backend.unregister_calls == [tensor.data_ptr()]


def test_lru_evicts_only_idle_registrations(backend: FakeBackend) -> None:
    manager = PinManager(2 * PAGE, backend=backend)
    a, b, c = _tensors((0, PAGE), (2 * PAGE, PAGE), (4 * PAGE, PAGE))
    for tensor in (a, b, a):
        with manager.acquire([tensor]):
            pass
    with manager.acquire([c]):
        assert backend.unregister_calls == [b.data_ptr()]
        assert manager.stats.pinned_bytes == 2 * PAGE
    manager.clear()


def test_an_acquisition_holds_existing_registrations_before_reserving(backend: FakeBackend) -> None:
    manager = PinManager(PAGE, backend=backend)
    cached, new = _tensors((0, PAGE), (2 * PAGE, PAGE))
    with manager.acquire([cached]):
        pass
    with manager.acquire([new, cached]) as lease:
        assert lease.registered_bytes == PAGE
        assert lease.pageable_bytes == PAGE
        assert backend.register_calls == [(cached.data_ptr(), PAGE)]
        assert backend.unregister_calls == []
    manager.clear()


def test_oversized_request_preserves_idle_cache(backend: FakeBackend) -> None:
    manager = PinManager(PAGE, backend=backend)
    cached, oversized = _tensors((0, PAGE), (2 * PAGE, 2 * PAGE))
    with manager.acquire([cached]):
        pass
    with manager.acquire([oversized]) as lease:
        assert lease.registered_bytes == 0
        assert lease.pageable_bytes == 2 * PAGE
        assert backend.unregister_calls == []
    manager.clear()


def test_in_place_page_rounded_accounting_and_eviction(backend: FakeBackend) -> None:
    manager = PinManager(2 * PAGE, backend=backend)
    a, b = _tensors((64, 128), (512, 256))
    first = manager.acquire([a])
    assert manager.stats.registrations == 1
    assert manager.stats.pinned_bytes == PAGE
    # Each distinct in-place storage charges _page_rounded(size) independently.
    second = manager.acquire([b])
    assert manager.stats.registrations == 2
    assert manager.stats.pinned_bytes == 2 * PAGE
    assert backend.register_calls == [(a.data_ptr(), a.nbytes), (b.data_ptr(), b.nbytes)]
    first.close()
    manager.clear()
    assert manager.stats.pinned_bytes == PAGE
    assert set(backend.registered) == {b.data_ptr()}
    second.close()
    manager.clear()
    assert manager.stats.pinned_bytes == 0


def test_page_accounting_matches_sum_of_page_rounded_through_release_and_eviction(
    backend: FakeBackend,
) -> None:
    manager = PinManager(32 * PAGE, backend=backend)
    tensors = _tensors(
        (64, 128),
        (512, 256),
        (PAGE - 100, 400),
        (2 * PAGE + 100, 3 * PAGE),
        (8 * PAGE, PAGE),
    )
    leases = [manager.acquire([tensor]) for tensor in tensors]

    def expected_bytes() -> int:
        return sum(pin_stores_mod._page_rounded(size) for size in backend.registered.values())

    assert manager.stats.pinned_bytes == expected_bytes()
    for index in (2, 0, 3, 1, 4):
        leases[index].close()
        manager.clear()
        assert manager.stats.pinned_bytes == expected_bytes()


def test_budget_reduction_waits_for_active_leases(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, 2 * PAGE))
    lease = manager.acquire([tensor])
    manager.max_pinned_bytes = 0
    assert manager.stats.pinned_bytes == 2 * PAGE
    assert backend.unregister_calls == []
    lease.close()
    assert manager.stats.pinned_bytes == 0


def test_capacity_failure_stops_later_registration_attempts(manager: PinManager, backend: FakeBackend) -> None:
    a, b, c = _tensors((0, PAGE), (2 * PAGE, PAGE), (4 * PAGE, PAGE))
    backend.refuse.add(a.data_ptr())
    with manager.acquire([a, b, c]) as lease:
        assert lease.registered_bytes == 0
        assert lease.pageable_bytes == 3 * PAGE
        assert manager.stats.registration_failures == 1
        assert backend.register_calls == [(a.data_ptr(), PAGE)]


def test_unbounded_budget_evicts_idle_lru_and_retries(backend: FakeBackend) -> None:
    manager = PinManager(None, backend=backend)
    a, b, c = _tensors((0, PAGE), (2 * PAGE, PAGE), (4 * PAGE, PAGE))
    backend.capacity = 2 * PAGE
    for tensor in (a, b):
        with manager.acquire([tensor]):
            pass

    with manager.acquire([c]) as lease:
        assert lease.registered_bytes == PAGE
        assert lease.pageable_bytes == 0
        assert backend.unregister_calls == [a.data_ptr()]
        assert set(backend.registered) == {b.data_ptr(), c.data_ptr()}
        assert manager.stats.max_pinned_bytes is None
        assert manager.stats.registration_failures == 1
    manager.clear()


def test_eviction_for_a_runtime_retry_keeps_the_requested_idle_registration(backend: FakeBackend) -> None:
    manager = PinManager(None, backend=backend)
    requested, unrelated, new = _tensors(
        (0, PAGE),
        (2 * PAGE, PAGE),
        (4 * PAGE, PAGE),
    )
    backend.capacity = 2 * PAGE
    for tensor in (requested, unrelated):
        with manager.acquire([tensor]):
            pass

    with manager.acquire([requested, new]) as lease:
        assert lease.registered_bytes == 2 * PAGE
        assert backend.unregister_calls == [unrelated.data_ptr()]
        assert set(backend.registered) == {requested.data_ptr(), new.data_ptr()}
    manager.clear()


def test_budget_can_switch_between_finite_and_opportunistic(backend: FakeBackend) -> None:
    manager = PinManager(PAGE, backend=backend)
    a, b = _tensors((0, PAGE), (2 * PAGE, PAGE))
    with manager.acquire([a]):
        pass

    manager.max_pinned_bytes = None
    with manager.acquire([b]):
        assert manager.stats.pinned_bytes == 2 * PAGE
    assert manager.max_pinned_bytes is None

    manager.max_pinned_bytes = PAGE
    assert manager.stats.pinned_bytes == PAGE
    manager.clear()


def test_pageable_storage_waits_for_all_active_leases_before_registration(backend: FakeBackend) -> None:
    manager = PinManager(0, backend=backend)
    (tensor,) = _tensors((0, PAGE))
    first = manager.acquire([tensor])
    manager.max_pinned_bytes = PAGE
    second = manager.acquire([tensor[64:128]])
    first.close()
    with manager.acquire([tensor]) as third:
        assert second.pageable_bytes == third.pageable_bytes == PAGE
        assert backend.register_calls == []
    second.close()
    with manager.acquire([tensor]) as fourth:
        assert fourth.registered_bytes == PAGE
        assert len(backend.register_calls) == 1
    manager.clear()


def test_active_pageable_ranges_reject_same_pointer_size_mismatches(backend: FakeBackend) -> None:
    manager = PinManager(0, backend=backend)
    a, same_start = _tensors((0, 2 * PAGE), (0, PAGE))
    with manager.acquire([a]):
        manager.max_pinned_bytes = 4 * PAGE
        with pytest.raises(ValueError, match="Overlapping"):
            manager.acquire([same_start])
        assert backend.register_calls == []
    with manager.acquire([same_start]) as lease:
        assert lease.registered_bytes == same_start.nbytes
    manager.clear()


def test_unexpected_registration_error_rolls_back_new_registrations(manager: PinManager, backend: FakeBackend) -> None:
    a, b = _tensors((0, PAGE), (2 * PAGE, PAGE))
    backend.register_errors.add(b.data_ptr())
    with pytest.raises(HostRegistrationError):
        manager.acquire([a, b])
    assert not backend.registered
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.active_leases == 0


def test_validation_finishes_before_registration(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, PAGE))
    with pytest.raises(ValueError, match="CPU"):
        manager.acquire([tensor, torch.empty(8, device="meta")])
    assert backend.register_calls == []
    with pytest.raises(ValueError, match="strided"):
        manager.acquire([torch.empty(8).to_sparse()])
    with pytest.raises(TypeError, match="plain"):
        manager.acquire([object()])


def test_same_pointer_different_size_ranges_are_rejected_before_mutation(
    manager: PinManager,
    backend: FakeBackend,
) -> None:
    a, same_start = _tensors((0, 2 * PAGE), (0, PAGE))
    with pytest.raises(ValueError, match="Overlapping"):
        manager.acquire([a, same_start])
    assert backend.register_calls == []
    with manager.acquire([a]):
        with pytest.raises(ValueError, match="Overlapping"):
            manager.acquire([same_start])
        assert len(backend.register_calls) == 1
        assert not backend.unregister_calls


def test_empty_views_do_not_register_their_backing(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, PAGE))
    with manager.acquire([tensor[:0], torch.empty(0)]) as lease:
        assert lease.registered_bytes == lease.pageable_bytes == 0
    assert backend.register_calls == []


def test_forget_unregisters_before_storage_dies(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, PAGE))
    pointer = tensor.data_ptr()
    tensor_ref = weakref.ref(tensor)
    storage_ref = weakref.ref(tensor.untyped_storage())
    with manager.acquire([tensor]):
        pass
    assert storage_ref() is not None
    assert pointer in backend.registered
    manager.forget([tensor])
    del tensor
    gc.collect()
    assert tensor_ref() is None
    assert backend.unregister_calls == [pointer]
    assert storage_ref() is None
    assert manager.stats.pinned_bytes == 0


def test_forget_waits_for_active_alias_lease(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, PAGE))
    alias = tensor[16:32].detach()
    with manager.acquire([tensor]):
        pass
    lease = manager.acquire([alias])
    manager.forget([tensor])
    assert backend.unregister_calls == []
    # Re-acquiring with pin=True clears deferred invalidation and keeps the entry warm.
    repin = manager.acquire([alias], pin=True)
    lease.close()
    assert backend.unregister_calls == []
    assert manager.stats.pinned_bytes == PAGE
    repin.close()
    assert backend.unregister_calls == []
    assert manager.stats.pinned_bytes == PAGE

    # Scheduling forget while leased waits until the final lease closes, then unregisters.
    lease = manager.acquire([alias])
    manager.forget([alias])
    assert backend.unregister_calls == []
    lease.close()
    assert len(backend.unregister_calls) == 1
    assert manager.stats.pinned_bytes == 0


def _cleanup_retained_storages(before_keys: set[int]) -> None:
    with host_region_mod._RETAINED_STORAGES_LOCK:
        for key in set(host_region_mod._RETAINED_STORAGES) - before_keys:
            host_region_mod._RETAINED_STORAGES.pop(key, None)


def test_failed_unregistration_retains_storage_without_retry(
    manager: PinManager, backend: FakeBackend,
) -> None:
    with host_region_mod._RETAINED_STORAGES_LOCK:
        before_keys = set(host_region_mod._RETAINED_STORAGES)
    (tensor,) = _tensors((0, PAGE))
    storage_ref = weakref.ref(tensor.untyped_storage())
    pointer = tensor.data_ptr()
    try:
        with manager.acquire([tensor]):
            pass
        backend.unregister_errors.add(pointer)
        manager.forget([tensor])
        del tensor
        gc.collect()
        assert storage_ref() is not None
        assert manager.stats.unregistration_failures == 1
        assert manager.stats.pinned_bytes == 0
        assert manager.stats.registrations == 0
        with host_region_mod._RETAINED_STORAGES_LOCK:
            assert len(set(host_region_mod._RETAINED_STORAGES) - before_keys) == 1
        # Clearing unregister errors and calling clear() does not retry or double-count.
        backend.unregister_errors.clear()
        manager.clear()
        assert manager.stats.unregistration_failures == 1
        assert manager.stats.pinned_bytes == 0
    finally:
        backend.unregister_errors.clear()
        manager.clear()
        _cleanup_retained_storages(before_keys)
    gc.collect()
    assert storage_ref() is None


def test_failed_eviction_detaches_safely_and_does_not_block_or_retry(backend: FakeBackend) -> None:
    with host_region_mod._RETAINED_STORAGES_LOCK:
        before_keys = set(host_region_mod._RETAINED_STORAGES)
    manager = PinManager(PAGE, backend=backend)
    a, b = _tensors((0, PAGE), (2 * PAGE, PAGE))
    try:
        with manager.acquire([a]):
            pass
        backend.unregister_errors.add(a.data_ptr())
        with manager.acquire([b]) as lease:
            assert lease.registered_bytes == PAGE
            assert lease.pageable_bytes == 0
            assert manager.stats.unregistration_failures == 1
            assert manager.stats.pinned_bytes == PAGE
        with host_region_mod._RETAINED_STORAGES_LOCK:
            assert len(set(host_region_mod._RETAINED_STORAGES) - before_keys) == 1
    finally:
        backend.unregister_errors.clear()
        manager.clear()
        _cleanup_retained_storages(before_keys)


def test_lease_holds_pageable_storage_until_close(backend: FakeBackend) -> None:
    manager = PinManager(0, backend=backend)
    tensor = torch.ones(8)
    tensor_ref = weakref.ref(tensor)
    lease = manager.acquire([tensor])
    del tensor
    gc.collect()
    assert tensor_ref() is not None
    assert manager.stats.active_leases == 1
    lease.close()
    assert tensor_ref() is None
    assert manager.stats.active_leases == 0


def test_a_dropped_lease_releases_its_registrations(manager: PinManager) -> None:
    (tensor,) = _tensors((0, PAGE))
    lease = manager.acquire([tensor])
    del lease
    gc.collect()
    assert manager.stats.active_leases == 0
    assert manager.stats.idle_registrations == 1


def test_manager_gc_unregisters_idle_entries_and_closes_bounce_ring(backend: FakeBackend) -> None:
    manager = PinManager(PAGE, bounce_slots=0, backend=backend)
    (tensor,) = _tensors((0, PAGE))
    manager_ref = weakref.ref(manager)
    with manager.acquire([tensor]):
        pass
    assert backend.registered
    del manager
    gc.collect()
    assert manager_ref() is None
    assert not backend.registered

    # Idle bounce-only manager is not globally retained and closes its bounce ring on GC.
    bounce_mgr = PinManager(
        512 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    assert bounce_mgr._get_or_create_bounce_ring() is not None
    assert bounce_mgr.stats.bounce_bytes == 128 * 1024
    assert backend.registered
    bounce_ref = weakref.ref(bounce_mgr)
    del bounce_mgr
    gc.collect()
    assert bounce_ref() is None
    assert not backend.registered


def test_negative_budget_is_rejected(manager: PinManager) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        PinManager(-1)
    with pytest.raises(ValueError, match=">= 0"):
        manager.max_pinned_bytes = -1

def test_concurrent_leases_share_one_registration(manager: PinManager, backend: FakeBackend) -> None:
    (tensor,) = _tensors((0, PAGE))
    barrier = threading.Barrier(5)

    def use_storage() -> None:
        with manager.acquire([tensor]):
            barrier.wait(timeout=10)
            barrier.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(use_storage) for _ in range(4)]
        barrier.wait(timeout=10)
        assert manager.stats.active_leases == 4
        assert len(backend.register_calls) == 1
        barrier.wait(timeout=10)
        for future in futures:
            future.result()
    assert manager.stats.idle_registrations == 1


class FakeRuntime:
    def __init__(self, code: int) -> None:
        self.code = code
        self.flags: int | None = None
        self.last_error = 0
        self.unregistered: list[int] = []

    def register(self, pointer: int, size: int, flags: int) -> int:
        self.flags = flags
        self.last_error = self.code
        return self.code

    def unregister(self, pointer: int) -> int:
        self.unregistered.append(pointer)
        self.last_error = self.code
        return self.code

    def get_last_error(self) -> int:
        result, self.last_error = self.last_error, 0
        return result


@pytest.mark.parametrize("checkpoint", [False, True])
def test_rejected_range_stays_pageable_without_evicting_or_skipping_other_storage(
    checkpoint: bool, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime(0)
    register = runtime.register
    attempts = []

    def refuse_rejected(pointer: int, size: int, flags: int) -> int:
        # Refuse only the target registration (pageable for anon, 2*PAGE/PAGE Tier 2a slab for checkpoint).
        runtime.code = int(
            pointer == rejected_ptr if not checkpoint else len(attempts) >= 1 and pointer != fresh.data_ptr()
        )
        attempts.append((pointer, size))
        return register(pointer, size, flags)

    monkeypatch.setattr(runtime, "register", refuse_rejected)
    monkeypatch.setattr(registration_module, "_load_runtime", lambda: runtime)
    manager = PinManager(4 * PAGE, slab_bytes=PAGE)
    cached, rejected, fresh = _tensors((0, PAGE), (2 * PAGE, PAGE), (4 * PAGE, PAGE))
    rejected_ptr = rejected.data_ptr()
    if checkpoint:
        rejected = _checkpoint(tmp_path, PAGE)
    try:
        with manager.acquire([cached]):
            pass
        with manager.acquire([rejected, fresh]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (PAGE, PAGE)
            assert runtime.unregistered == []
            assert runtime.last_error == 0
            assert manager.stats.pinned_bytes == 2 * PAGE
            assert manager.stats.copy_bytes == 0
            assert manager.stats.registration_failures == 1
            torch.testing.assert_close(_transferred(manager, rejected), _src_cpu(rejected))
        count_before = len(attempts)
        with manager.acquire([cached, fresh]) as lease:
            assert lease.registered_bytes == 2 * PAGE
            assert len(attempts) == count_before
    finally:
        runtime.code = 0
        manager.clear()
    assert set(runtime.unregistered) == {cached.data_ptr(), fresh.data_ptr()}
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.active_leases == 0


@pytest.mark.parametrize("code", [0, 2, 801, 1, 700, 712])
def test_runtime_backend_classifies_registration_errors(
    code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = FakeRuntime(code)
    monkeypatch.setattr(registration_module, "_load_runtime", lambda: runtime)
    backend = RuntimeHostRegistration()
    if code in (0, 2, 801):
        assert backend.register(PAGE, PAGE) == (code == 0)
    else:
        with pytest.raises(HostRegistrationError) as error:
            backend.register(PAGE, PAGE)
        assert error.value.code == code
    assert runtime.flags == 1
    assert runtime.last_error == 0
    if code == 0:
        backend.unregister(PAGE)
    else:
        with pytest.raises(HostRegistrationError):
            backend.unregister(PAGE)
    assert runtime.last_error == 0


def test_runtime_backend_without_device_does_not_initialize_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected_runtime():
        raise AssertionError("CPU fallback must not initialize CUDA/HIP")

    monkeypatch.setattr(torch.cuda, "cudart", unexpected_runtime)
    assert not RuntimeHostRegistration().register(PAGE, PAGE)

@pytest.mark.parametrize("code", [1, 700])
def test_prior_runtime_error_is_reported_before_registering(code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime(0)
    runtime.last_error = code
    monkeypatch.setattr(registration_module, "_load_runtime", lambda: runtime)
    manager = PinManager(PAGE)
    (tensor,) = _tensors((0, PAGE))
    with pytest.raises(HostRegistrationError, match="prior runtime work") as error:
        manager.acquire([tensor])
    assert error.value.code == code
    assert runtime.flags is None
    assert manager.stats.active_leases == manager.stats.pinned_bytes == 0


def test_stale_runtime_error_does_not_block_unregistration(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    runtime = FakeRuntime(0)
    runtime.last_error = 700
    monkeypatch.setattr(registration_module, "_load_runtime", lambda: runtime)
    with caplog.at_level(logging.WARNING, logger="piper_offload._host_registration"):
        RuntimeHostRegistration().unregister(PAGE)
    assert runtime.unregistered == [PAGE]
    assert runtime.last_error == 0
    assert "700" in caplog.text


@pytest.mark.parametrize(
    ("hip", "filename", "prefix"),
    [
        (None, "libcudart.so.13", "cuda"),
        (None, "cudart64_13.dll", "cuda"),
        ("7.2.0", "libamdhip64.so.7", "hip"),
        ("7.2.0", "amdhip64_7.dll", "hip"),
    ],
)
def test_loader_binds_the_loaded_runtime_with_native_pointer_widths(
    hip: str | None,
    filename: str,
    prefix: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register, unregister, get_error = (Mock(return_value=0) for _ in range(3))
    library = SimpleNamespace(**{
        f"{prefix}HostRegister": register,
        f"{prefix}HostUnregister": unregister,
        f"{prefix}GetLastError": get_error,
    })
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(registration_module, "dllist", lambda: ["/loaded/libtorch.so", filename])
    load = Mock(return_value=library)
    monkeypatch.setattr(registration_module.ctypes, "CDLL", load)
    backend = RuntimeHostRegistration()
    assert backend.register(2**40, PAGE)
    backend.unregister(2**40)
    load.assert_called_once_with(filename)
    register.assert_called_once_with(2**40, PAGE, 1)
    unregister.assert_called_once_with(2**40)
    assert register.argtypes == [
        registration_module.ctypes.c_void_p,
        registration_module.ctypes.c_size_t,
        registration_module.ctypes.c_uint,
    ]


@CUDA
def test_real_failed_registration_does_not_poison_later_torch_work() -> None:
    backend = RuntimeHostRegistration()
    with pytest.raises(HostRegistrationError):
        backend.register(0, 0)
    # This kernel used to report the registration's leftover invalid-argument
    # error when using PyTorch's partial cudart bindings directly.
    result = torch.ones(8, device="cuda")
    torch.cuda.synchronize()
    assert result.sum().item() == 8


@CUDA
def test_real_registration_copy_and_unregistration() -> None:
    manager = PinManager(4 * PAGE)
    (tensor,) = _tensors((64, 2 * PAGE))
    tensor.fill_(17)
    pointer = tensor.data_ptr()
    stream = torch.cuda.Stream()
    lease = manager.acquire([tensor])
    try:
        assert lease.registered_bytes == tensor.nbytes
        assert tensor.is_pinned()
        with torch.cuda.stream(stream):
            target = tensor.to("cuda", non_blocking=True)
        stream.synchronize()
        lease.close()
        assert tensor.data_ptr() == pointer
        torch.testing.assert_close(target.cpu(), tensor)
    finally:
        lease.close()
        manager.clear()
    assert not tensor.is_pinned()


@CUDA
def test_real_fallback_can_copy_allocation_sharing_a_registered_page() -> None:
    manager = PinManager(PAGE)
    pinned, pageable = _tensors((64, 128), (512, 2 * PAGE))
    pageable.fill_(23)
    with manager.acquire([pinned, pageable]) as lease:
        assert lease.registered_bytes == pinned.nbytes
        assert lease.pageable_bytes == pageable.nbytes
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            target = pageable.to("cuda", non_blocking=True)
        stream.synchronize()
    manager.clear()
    torch.testing.assert_close(target.cpu(), pageable)


@CUDA
def test_real_foreign_registration_is_never_unregistered() -> None:
    backend = RuntimeHostRegistration()
    (tensor,) = _tensors((0, PAGE))
    pointer = tensor.data_ptr()
    assert backend.register(pointer, tensor.nbytes)
    manager = PinManager(PAGE)
    try:
        with pytest.raises(HostRegistrationError) as error:
            manager.acquire([tensor])
        assert error.value.code == 712
        manager.clear()
        assert tensor.is_pinned()
    finally:
        backend.unregister(pointer)


def test_pageable_lease_registers_nothing_and_holds_its_storage(backend: FakeBackend) -> None:
    manager = PinManager(4 * PAGE, backend=backend)
    first, second = _tensors((0, PAGE), (PAGE, PAGE))
    with manager.acquire([first, second], pin=False) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (0, 2 * PAGE)
        assert backend.register_calls == []
        assert manager.stats.active_leases == 1
        assert manager.stats.pinned_bytes == 0
    assert manager.stats.active_leases == 0
    manager.clear()


@pytest.mark.parametrize("pin", [False, True], ids=["pageable", "over-budget"])
def test_pageable_acquisition_claims_storage_before_unlocking(backend, monkeypatch, request, pin) -> None:
    manager = PinManager(0 if pin else 2 * PAGE, backend=backend)
    request.addfinalizer(manager.clear)
    (tensor,) = _tensors((0, PAGE))
    unlocked = threading.Event()
    competing_acquire_done = threading.Event()
    lock = manager._lock

    class PauseAtFirstUnlock:
        def __enter__(self):
            lock.acquire()

        def __exit__(self, *_exc):
            lock.release()
            if not unlocked.is_set():
                unlocked.set()
                assert competing_acquire_done.wait(5)

    monkeypatch.setattr(manager, "_lock", PauseAtFirstUnlock())
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(manager.acquire, [tensor], pin=pin)
        try:
            assert unlocked.wait(5)
            manager.max_pinned_bytes = 2 * PAGE
            with manager.acquire([tensor]) as competing:
                assert competing.pageable_bytes == PAGE
                assert backend.register_calls == []
        finally:
            competing_acquire_done.set()
            first.result(timeout=5).close()
    with manager.acquire([tensor]) as later:
        assert later.registered_bytes == PAGE


def test_pageable_lease_holds_existing_registrations_out_of_eviction(backend: FakeBackend) -> None:
    manager = PinManager(2 * PAGE, backend=backend)
    held, fresh, extra = _tensors((0, PAGE), (PAGE, PAGE), (2 * PAGE, PAGE))
    with manager.acquire([held]):
        pass
    assert manager.stats.registrations == 1
    with manager.acquire([held], pin=False) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (PAGE, 0)
        with manager.acquire([fresh, extra]) as pinning:
            # The held entry is not idle, so only one more page fits the budget.
            assert (pinning.registered_bytes, pinning.pageable_bytes) == (PAGE, PAGE)
        assert backend.unregister_calls == []
    with manager.acquire([extra]) as later:
        # Once the pageable lease closes, its entry is idle and evictable again.
        assert later.registered_bytes == PAGE
        assert len(backend.unregister_calls) == 1
    manager.clear()


def test_transfer_lease_holds_its_storage_until_synchronization_succeeds(backend: FakeBackend, monkeypatch) -> None:
    manager = PinManager(backend=backend)
    (source,) = _tensors((0, PAGE))
    device = torch.device("cuda", 3)
    synchronized: list[torch.device] = []
    failing = True

    def synchronize(sync_device: torch.device) -> None:
        synchronized.append(sync_device)
        if failing:
            raise RuntimeError("injected synchronization failure")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    transfer = TransferLease()
    transfer.start(manager, [source], device)
    assert transfer.open and manager.stats.active_leases == 1
    assert backend.register_calls == []
    with pytest.raises(RuntimeError, match="still unfinished"):
        transfer.start(manager, [source], device)
    with pytest.raises(RuntimeError, match="injected"):
        transfer.finish()
    assert transfer.open and manager.stats.active_leases == 1
    failing = False
    transfer.finish()
    assert not transfer.open and manager.stats.active_leases == 0
    # Retries synchronize the transfer's own device, and a closed lease is inert.
    assert synchronized == [device, device]
    transfer.finish()
    assert synchronized == [device, device]


def _checkpoint(tmp_path, nbytes: int, name: str = "model") -> FileTensor:
    """A handle-free ``FileTensor`` over a safetensors checkpoint whose bytes follow a checkable pattern."""
    path = tmp_path / f"{name}.safetensors"
    header = b'{"w": {"dtype": "U8", "shape": [%d], "data_offsets": [0, %d]}}' % (nbytes, nbytes)
    header += b" " * (-(8 + len(header)) % 8)
    payload = (bytes(range(256)) * (nbytes // 256 + 1))[:nbytes]
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)
    entry = CheckpointManifest.open(path)["w"]
    assert isinstance(entry, FileTensor)
    return entry


def _src_cpu(source: HostSource) -> torch.Tensor:
    return source.read_cpu() if isinstance(source, FileTensor) else source


def _src_key(source: HostSource) -> int | tuple[FileRef, int, int]:
    return _file_range_key(source) if isinstance(source, FileTensor) else source.untyped_storage().data_ptr()


def _transferred(manager: PinManager, tensor: HostSource) -> torch.Tensor:
    """What a synchronous transfer of ``tensor`` delivers."""
    destination = torch.zeros(tensor.shape, dtype=tensor.dtype)
    manager.transfer(destination, tensor, non_blocking=False)
    return destination


def test_checkpoint_storage_pins_through_an_owned_copy(backend: FakeBackend, tmp_path) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE - 100)
    expected_full = tensor.read_cpu()
    manager = PinManager(4 * PAGE, max_private_bytes=8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    (anonymous,) = _tensors((0, PAGE))
    with manager.acquire([tensor, anonymous]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (tensor.nbytes + PAGE, 0)
        calls = dict(backend.register_calls)
        assert calls.pop(anonymous.data_ptr()) == PAGE
        # Checkpoint spans pack into a page-aligned Tier 2a slab.
        ((copy_pointer, copy_size),) = calls.items()
        assert copy_pointer % PAGE == 0 and copy_size == 2 * PAGE
        assert manager.stats.pinned_bytes == 3 * PAGE and manager.stats.copy_bytes == 2 * PAGE
        file_entry = manager._file_cache.entries[_file_range_key(tensor)]
        alloc = file_entry.alloc
        assert isinstance(alloc, ArenaAllocation)
        assert not alloc.released
        torch.testing.assert_close(_transferred(manager, tensor), expected_full)
        # Transfers read the Tier 2a copy, not disk: a byte changed in the copy
        # shows up in what a transfer delivers, including another view over the same range.
        with alloc.payload_view() as bytes_:
            bytes_[300] = (expected_full[300].item() + 1) % 256
            expected_i16 = torch.frombuffer(bytearray(bytes_), dtype=torch.uint8).view(torch.int16)
        assert _transferred(manager, tensor)[300] != expected_full[300]
        as_i16 = FileTensor(tensor.slice, torch.int16, (tensor.nbytes // 2,))
        torch.testing.assert_close(_transferred(manager, as_i16), expected_i16)
        torch.testing.assert_close(_transferred(manager, anonymous), anonymous)
    manager.clear()
    assert set(backend.unregister_calls) == {copy_pointer, anonymous.data_ptr()}
    assert alloc.released
    assert manager.stats.pinned_bytes == 0 and manager.stats.copy_bytes == 0


@pytest.mark.skipif(torch.version.hip is None or not torch.cuda.is_available(), reason="ROCm device required")
@pytest.mark.parametrize("budget", [0, 2 * PAGE])
def test_real_rocm_checkpoint_transfer_uses_owned_copy_or_pageable_fallback(tmp_path, budget: int) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE - 100)
    original = tensor.read_cpu()
    manager = PinManager(budget)
    destination = torch.empty(tensor.shape, dtype=tensor.dtype, device="cuda")
    stream = torch.cuda.Stream()
    try:
        with manager.acquire([tensor]) as lease:
            assert lease.registered_bytes == (tensor.nbytes if budget else 0)
            assert manager.stats.copy_bytes == budget
            with torch.cuda.stream(stream):
                manager.transfer(destination, tensor, non_blocking=True)
            stream.synchronize()
        torch.testing.assert_close(destination.cpu(), original, rtol=0, atol=0)
    finally:
        stream.synchronize()
        manager.clear()
    assert manager.stats.pinned_bytes == manager.stats.copy_bytes == 0
    torch.testing.assert_close(tensor.read_cpu(), original, rtol=0, atol=0)


def test_copy_eviction_reuses_pinned_slab_without_unregistration(backend: FakeBackend, tmp_path) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(2 * PAGE, max_private_bytes=0, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([first, second]) as lease:
        # Only one copy fits, and it is reserved before the second is considered.
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, 2 * PAGE)
        assert len(backend.register_calls) == 1
        alloc = manager._file_cache.entries[_file_range_key(first)].alloc
        assert isinstance(alloc, ArenaAllocation)
    with manager.acquire([second]) as lease2:
        # Evicting the idle span releases it back to the pre-pinned slab for reuse (0 unregistrations).
        assert alloc.released
        assert lease2.registered_bytes == 2 * PAGE
        assert backend.unregister_calls == []
        assert len(backend.register_calls) == 1
        assert manager.stats.copy_bytes == 2 * PAGE
        torch.testing.assert_close(_transferred(manager, second), second.read_cpu())
    manager.clear()
    assert backend.unregister_calls == [backend.register_calls[0][0]]


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="positional reads")
def test_sliced_fill_covers_the_copy_through_short_reads(backend: FakeBackend, tmp_path, monkeypatch) -> None:
    tensor = _checkpoint(tmp_path, 8 * PAGE)
    fs = tensor.slice
    original = os.preadv
    reads: list[tuple[int, int]] = []
    lock = threading.Lock()

    def recording_preadv(fd, buffers, offset):
        (buffer,) = buffers
        count = original(fd, [buffer[:100]], offset)  # short reads inside every slice too
        with lock:
            reads.append((offset, count))
        return count

    monkeypatch.setattr(os, "preadv", recording_preadv)
    manager = PinManager(16 * PAGE, slab_bytes=8 * PAGE, backend=backend)
    with manager.acquire([tensor]) as lease:
        assert lease.registered_bytes == 8 * PAGE
        assert manager.stats.copy_bytes == 8 * PAGE
        torch.testing.assert_close(_transferred(manager, tensor), tensor.read_cpu())
    assert len(reads) > 1
    covered = 0
    for start, end in sorted((off, off + cnt) for off, cnt in reads if cnt > 0):
        target = fs.offset + covered
        if start <= target < end:
            covered = max(covered, end - fs.offset)
    assert covered >= fs.length
    manager.clear()


def test_copies_of_one_acquisition_pack_into_slab_and_batch_read(
    backend: FakeBackend, tmp_path, direct_reads,
) -> None:
    first = _checkpoint(tmp_path, 8 * PAGE, "first")
    second = _checkpoint(tmp_path, 4 * PAGE, "second")
    third = _checkpoint(tmp_path, 2 * PAGE, "third")
    manager = PinManager(16 * PAGE, slab_bytes=14 * PAGE, backend=backend)
    with manager.acquire([first, second, third]) as lease:
        assert lease.registered_bytes == 14 * PAGE
        assert len(backend.register_calls) == 1
        assert backend.register_calls[0][1] == 14 * PAGE
        assert len(direct_reads) == 3
        for tensor in (first, second, third):
            torch.testing.assert_close(_transferred(manager, tensor), tensor.read_cpu())
    manager.clear()


def test_failed_fill_leaves_the_storage_pageable(backend: FakeBackend, tmp_path, monkeypatch, caplog) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)

    def broken(_self, _requests) -> None:
        raise OSError("injected read failure")

    monkeypatch.setattr(DirectFileReader, "read_into", broken)
    manager = PinManager(4 * PAGE, backend=backend)
    with caplog.at_level(logging.WARNING, logger="piper_offload"), manager.acquire([tensor]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (0, 2 * PAGE)
        assert backend.registered == {} and manager.stats.pinned_bytes == 0 and manager.stats.copy_bytes == 0
    assert "injected read failure" in caplog.text
    manager.clear()


def test_copy_registration_error_rolls_back_the_acquisition(backend: FakeBackend, tmp_path, monkeypatch) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    register = backend.register

    def broken_after_one(pointer: int, size: int) -> bool:
        if backend.register_calls:
            raise HostRegistrationError("registration", 700)
        return register(pointer, size)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "register", broken_after_one)
        with pytest.raises(HostRegistrationError):
            manager.acquire([first, second])
    # The first slab was registered and is retired; the second was never registered. Both are freed.
    assert backend.registered == {} and len(backend.unregister_calls) == 1
    assert manager.stats.pinned_bytes == 0 and manager.stats.copy_bytes == 0
    assert manager.stats.active_leases == 0
    with manager.acquire([first, second]) as lease:
        assert lease.registered_bytes == 4 * PAGE
    manager.clear()


def test_copy_allocation_failure_leaves_the_storage_pageable(
    backend: FakeBackend, tmp_path, monkeypatch, caplog,
) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)

    def exhausted(_size: int):
        raise MemoryError("injected allocation failure")

    manager = PinManager(4 * PAGE, backend=backend)
    monkeypatch.setattr(manager._tier2a, "_allocator", exhausted)
    with caplog.at_level(logging.WARNING, logger="piper_offload"), manager.acquire([tensor]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (0, 2 * PAGE)
        assert backend.register_calls == [] and manager.stats.pinned_bytes == 0
    assert "injected allocation failure" in caplog.text
    manager.clear()


def test_a_buffered_allocation_warning_keeps_no_storage_alive(
    backend: FakeBackend, tmp_path, monkeypatch, caplog,
) -> None:
    """caplog keeps every record, as an application that buffers warnings does."""

    def exhausted(_size: int):
        raise MemoryError("injected allocation failure")

    tensor = _checkpoint(tmp_path, 2 * PAGE)
    alive = weakref.ref(tensor)
    manager = PinManager(4 * PAGE, backend=backend)
    monkeypatch.setattr(manager._tier2a, "_allocator", exhausted)
    with caplog.at_level(logging.WARNING, logger="piper_offload"), manager.acquire([tensor]):
        pass
    del tensor
    gc.collect()
    assert "injected allocation failure" in caplog.text
    # The record keeps the error's text, not the frames of the acquisition that held the tensor.
    assert alive() is None
    manager.clear()


def test_same_key_waits_for_pending_fill_while_disjoint_acquires_proceed(
    backend: FakeBackend, tmp_path, monkeypatch,
) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    pinning, pageable = _tensors((0, PAGE), (2 * PAGE, PAGE))
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    original = manager._reader.read_into
    leases: dict[str, PinLease] = {}
    same_key_waiter = threading.Thread(
        target=lambda: leases.__setitem__("same", manager.acquire([tensor]))
    )
    disjoint_pinner = threading.Thread(
        target=lambda: leases.__setitem__("pinning", manager.acquire([pinning]))
    )
    pager = threading.Thread(
        target=lambda: leases.__setitem__("pageable", manager.acquire([pageable], pin=False))
    )
    during_fill: list[bool] = []
    fill_calls = 0

    def fill_while_others_acquire(requests):
        nonlocal fill_calls
        fill_calls += 1
        same_key_waiter.start()
        disjoint_pinner.start()
        pager.start()
        pager.join(2.0)
        disjoint_pinner.join(2.0)
        same_key_waiter.join(0.2)
        during_fill.extend((pager.is_alive(), disjoint_pinner.is_alive(), same_key_waiter.is_alive()))
        original(requests)

    monkeypatch.setattr(manager._reader, "read_into", fill_while_others_acquire)
    with manager.acquire([tensor]) as lease:
        same_key_waiter.join(2.0)
        assert during_fill == [False, False, True]
        assert fill_calls == 1
        assert lease.registered_bytes == 2 * PAGE
        assert leases["same"].registered_bytes == 2 * PAGE
        assert leases["pinning"].registered_bytes == PAGE
        assert backend.register_calls[-1] == (pinning.data_ptr(), PAGE)
    for other in leases.values():
        other.close()
    manager.clear()


def test_an_alias_of_pending_storage_is_rejected_during_the_fill(backend: FakeBackend, tmp_path, monkeypatch) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    anonymous, same_ptr_smaller = _tensors((0, 2 * PAGE), (0, PAGE))
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    original = manager._reader.read_into
    rejected: list[bool] = []

    def fill_while_an_alias_is_acquired(requests):
        # The in-place storage is reserved/registered; a different-size range at
        # the same base pointer is rejected during the unlocked fill window.
        with pytest.raises(ValueError, match="Overlapping"):
            manager.acquire([same_ptr_smaller], pin=False)
        rejected.append(True)
        original(requests)

    monkeypatch.setattr(manager._reader, "read_into", fill_while_an_alias_is_acquired)
    with manager.acquire([tensor, anonymous]) as lease:
        assert rejected == [True] and lease.registered_bytes == 4 * PAGE
    manager.clear()


def test_a_pinning_acquisition_of_registered_storage_does_not_wait_for_pending_fill(
    backend: FakeBackend, tmp_path, monkeypatch,
) -> None:
    pending_tensor = _checkpoint(tmp_path, 2 * PAGE)
    (cached,) = _tensors((0, PAGE))
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([cached]):
        pass

    original = manager._reader.read_into
    cached_leases: list[PinLease] = []
    blocker = threading.Thread(target=lambda: cached_leases.append(manager.acquire([cached])))
    alive_during_fill: list[bool] = []

    def fill_while_cached_acquires(requests):
        blocker.start()
        blocker.join(2.0)
        alive_during_fill.append(blocker.is_alive())
        original(requests)

    monkeypatch.setattr(manager._reader, "read_into", fill_while_cached_acquires)
    with manager.acquire([pending_tensor]):
        blocker.join()
        assert alive_during_fill == [False]
        assert len(cached_leases) == 1
        assert cached_leases[0].registered_bytes == PAGE
        assert cached_leases[0].pageable_bytes == 0
    for lease in cached_leases:
        lease.close()
    manager.clear()
    assert manager.stats.active_leases == 0 and manager.stats.pinned_bytes == 0


def test_a_mixed_pinning_acquisition_waits_without_holding_cached_storage_early(
    backend: FakeBackend, tmp_path, monkeypatch,
) -> None:
    pending_tensor = _checkpoint(tmp_path, 2 * PAGE)
    (cached,) = _tensors((0, PAGE))
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([cached]):
        pass

    original = manager._reader.read_into
    mixed_leases: list[PinLease] = []
    mixed_thread = threading.Thread(target=lambda: mixed_leases.append(manager.acquire([cached, pending_tensor])))
    observed: list[tuple[bool, int]] = []

    def fill_while_mixed_waits(requests):
        mixed_thread.start()
        mixed_thread.join(0.2)
        cached_reg = manager._in_place.entries[cached.data_ptr()]
        observed.append((mixed_thread.is_alive(), cached_reg.leases))
        original(requests)

    monkeypatch.setattr(manager._reader, "read_into", fill_while_mixed_waits)
    with manager.acquire([pending_tensor]):
        mixed_thread.join(2.0)
        assert not mixed_thread.is_alive()
        assert observed == [(True, 0)]
        assert mixed_leases[0].registered_bytes == 3 * PAGE
    for lease in mixed_leases:
        lease.close()
    manager.clear()
    assert manager.stats.active_leases == 0 and manager.stats.pinned_bytes == 0


def test_registered_fast_path_rejects_different_size_alias(
    manager: PinManager, backend: FakeBackend,
) -> None:
    cached, big, same_start_smaller = _tensors((0, PAGE), (PAGE, 2 * PAGE), (PAGE, PAGE))
    with manager.acquire([cached, big]):
        pass
    assert len(backend.register_calls) == 2

    with pytest.raises(ValueError, match="Overlapping"):
        manager.acquire([cached, same_start_smaller])
    assert manager._in_place.entries[cached.data_ptr()].leases == 0
    assert cached.data_ptr() in manager._pinned_lru
    assert manager._in_place.entries[big.data_ptr()].leases == 0
    assert manager.stats.active_leases == 0


def test_copy_registration_failure_frees_the_copy(backend: FakeBackend, tmp_path) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    backend.capacity = PAGE
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([tensor]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (0, 2 * PAGE)
        assert manager.stats.pinned_bytes == 0 and manager.stats.registration_failures == 1
    manager.clear()


def test_capacity_refusal_stops_registering_the_rest_of_the_acquisition(backend: FakeBackend, tmp_path) -> None:
    copies = [_checkpoint(tmp_path, 2 * PAGE, name) for name in ("first", "second", "third")]
    backend.capacity = 2 * PAGE
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire(copies) as lease:
        # First registers a 2*PAGE slab; second is refused by capacity, stopping before third.
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, 4 * PAGE)
        assert len(backend.register_calls) == 2 and manager.stats.registration_failures == 1
        assert manager.stats.pinned_bytes == 2 * PAGE and manager.stats.copy_bytes == 2 * PAGE
    manager.clear()
    assert manager.stats.pinned_bytes == 0


def test_runtime_capacity_goes_to_in_place_then_files_and_preserves_order_within_group(
    backend: FakeBackend, tmp_path
) -> None:
    copy_a = _checkpoint(tmp_path, 2 * PAGE, "cap_copy_a")
    copy_b = _checkpoint(tmp_path, 2 * PAGE, "cap_copy_b")
    (anonymous,) = _tensors((0, 2 * PAGE))
    backend.capacity = 2 * PAGE
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    # In-place misses run as a group first; file misses follow in request order.
    with manager.acquire([copy_a, anonymous, copy_b]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, 4 * PAGE)
        assert len(backend.register_calls) == 2 and manager.stats.registration_failures == 1
        assert manager.stats.copy_bytes == 0
        assert anonymous.data_ptr() in backend.registered
    manager.clear()
    assert manager.stats.pinned_bytes == 0


def test_an_exhausted_runtime_is_found_before_the_rest_is_read(backend: FakeBackend, tmp_path, direct_reads) -> None:
    copies = [_checkpoint(tmp_path, 2 * PAGE, name) for name in ("first", "second", "third")]
    backend.capacity = PAGE
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire(copies) as lease:
        # Tier 2a registration failed before disk I/O ran, so zero bytes were read from disk.
        assert direct_reads == []
        assert (lease.registered_bytes, lease.pageable_bytes) == (0, 6 * PAGE)
        assert manager.stats.pinned_bytes == 0
    manager.clear()


def test_budget_goes_to_in_place_then_first_file_requested(backend: FakeBackend, tmp_path) -> None:
    copy_a = _checkpoint(tmp_path, 2 * PAGE, "b_copy_a")
    copy_b = _checkpoint(tmp_path, 2 * PAGE, "b_copy_b")
    (anonymous,) = _tensors((0, 2 * PAGE))
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([copy_a, anonymous, copy_b]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (4 * PAGE, 2 * PAGE)
        assert len(backend.register_calls) == 2 and manager.stats.registration_failures == 0
        assert manager.stats.copy_bytes == 2 * PAGE
        assert _file_range_key(copy_a) in manager._file_cache.entries
        assert _file_range_key(copy_b) not in manager._file_cache.entries
    manager.clear()


def test_one_failed_fill_leaves_the_other_copies_registered(
    backend: FakeBackend, tmp_path, monkeypatch, caplog,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    broken_file = second.file_ref
    original = DirectFileReader.read_into

    def failing_read_into(self: DirectFileReader, requests) -> None:
        if any(req.source.file == broken_file for req in requests):
            raise OSError("injected read failure")
        original(self, requests)

    monkeypatch.setattr(DirectFileReader, "read_into", failing_read_into)
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    warnings = caplog.at_level(logging.WARNING, logger="piper_offload")
    with warnings, manager.acquire([first, second]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, 2 * PAGE)
        assert manager.stats.copy_bytes == 2 * PAGE
        torch.testing.assert_close(_transferred(manager, first), first.read_cpu())
        torch.testing.assert_close(_transferred(manager, second), second.read_cpu())
    assert "injected read failure" in caplog.text
    manager.clear()


def test_an_acquisition_of_pending_storage_waits_until_it_registers(
    backend: FakeBackend, tmp_path, monkeypatch,
) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    original = manager._reader.read_into
    other: list[PinLease] = []
    thread = threading.Thread(target=lambda: other.append(manager.acquire([tensor], pin=False)))
    during_fill: list[tuple[int, bool]] = []

    def fill_while_another_acquisition_waits(requests):
        thread.start()
        thread.join(0.2)
        during_fill.append((manager.stats.copy_bytes, thread.is_alive()))
        original(requests)

    monkeypatch.setattr(manager._reader, "read_into", fill_while_another_acquisition_waits)
    with manager.acquire([tensor]) as lease:
        thread.join()
        assert lease.registered_bytes == 2 * PAGE
        # The fill ran without the lock, yet the pageable acquisition of the
        # same storage waited for the copy and holds its registration.
        assert during_fill == [(2 * PAGE, True)]
        assert (other[0].registered_bytes, other[0].pageable_bytes) == (2 * PAGE, 0)
        assert len(backend.register_calls) == 1 and manager.stats.active_leases == 2
    other[0].close()
    manager.clear()
    assert manager.stats.pinned_bytes == 0


def _cleanup_retained_regions(before_keys: set[int]) -> None:
    with host_region_mod._RETAINED_LOCK:
        for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
            retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
            if retained is not None:
                retained.close()


def test_failed_copy_unregistration_retains_slab_and_detaches(backend: FakeBackend, tmp_path) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    with host_region_mod._RETAINED_LOCK:
        before_keys = set(host_region_mod._RETAINED_REGIONS)
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        with manager.acquire([tensor]):
            ((copy_pointer, _size),) = backend.register_calls
        backend.unregister_errors.add(copy_pointer)
        with pytest.raises(RuntimeError, match="remains retained"):
            manager.clear()
        assert manager.stats.unregistration_failures == 1
        assert manager.stats.pinned_bytes == 0 and manager.stats.copy_bytes == 0
        with host_region_mod._RETAINED_LOCK:
            assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
        backend.unregister_errors.clear()
        manager.clear()
        assert manager.stats.pinned_bytes == 0
        assert manager.stats.unregistration_failures == 1
    finally:
        backend.unregister_errors.clear()
        manager.clear()
        _cleanup_retained_regions(before_keys)


def test_synchronous_transfer_of_pinned_storage_needs_no_lease(backend: FakeBackend, tmp_path) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    expected = tensor.read_cpu()
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([tensor]):
        pass
    destination = torch.zeros(2 * PAGE, dtype=torch.uint8)
    # The copy is idle, but a synchronous transfer completes under the lock.
    manager.transfer(destination, tensor, non_blocking=False)
    torch.testing.assert_close(destination, expected)
    manager.clear()
    destination.zero_()
    manager.transfer(destination, tensor, non_blocking=False)
    torch.testing.assert_close(destination, expected)


@CUDA
def test_asynchronous_transfer_of_pinned_storage_requires_a_lease(backend: FakeBackend, tmp_path) -> None:
    tensor = _checkpoint(tmp_path, 2 * PAGE)
    expected = tensor.read_cpu()
    (anonymous,) = _tensors((0, PAGE))
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([tensor, anonymous]):
        pass
    destination = torch.zeros(2 * PAGE, dtype=torch.uint8, device="cuda")
    # Idle registrations may be evicted at any moment, so an asynchronous read without a lease raises.
    for source in (tensor, anonymous):
        count = source.numel if isinstance(source, FileTensor) else source.numel()
        with pytest.raises(RuntimeError, match="outside a lease"):
            manager.transfer(destination[:count], source, non_blocking=True)
    with manager.acquire([tensor], pin=False):
        manager.transfer(destination, tensor, non_blocking=True)
        torch.cuda.synchronize()
    torch.testing.assert_close(destination.cpu(), expected)
    manager.clear()


def test_clear_frees_every_copy_off_the_lock(backend: FakeBackend, tmp_path) -> None:
    """Release and unregistration during ``clear()`` run with ``manager._lock`` released."""
    tensors = [_checkpoint(tmp_path, 2 * PAGE, f"copy{index}") for index in range(3)]
    manager = PinManager(slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire(tensors):
        pass
    allocs = [manager._file_cache.entries[_file_range_key(tensor)].alloc for tensor in tensors]
    freed_locks: list[bool] = []
    unreg_locks: list[bool] = []
    orig_release = ArenaAllocation.release
    orig_unregister = backend.unregister

    def watch_release(self_alloc: ArenaAllocation) -> None:
        acquired = manager._lock.acquire(blocking=False)
        if acquired:
            manager._lock.release()
        freed_locks.append(acquired)
        orig_release(self_alloc)

    def watch_unregister(ptr: int) -> None:
        acquired = manager._lock.acquire(blocking=False)
        if acquired:
            manager._lock.release()
        unreg_locks.append(acquired)
        orig_unregister(ptr)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ArenaAllocation, "release", watch_release)
        patch.setattr(backend, "unregister", watch_unregister)
        manager.clear()

    assert all(isinstance(a, ArenaAllocation) and a.released for a in allocs)
    assert len(freed_locks) == 3 and all(freed_locks)
    assert len(unreg_locks) == 3 and all(unreg_locks)
    assert (manager.stats.pinned_bytes, manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (0, 0, 0)


def test_pin_manager_rejects_invalid_and_boolean_config_parameters(backend: FakeBackend) -> None:
    for invalid in (-1, True, False):
        with pytest.raises(ValueError, match=">= 0"):
            PinManager(invalid, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=">= 0"):
            PinManager(PAGE, max_private_bytes=invalid, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=">= 0"):
            PinManager(PAGE, bounce_slots=invalid, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=">= 0"):
            PinManager(PAGE, min_bounce_bytes=invalid, backend=backend)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple"):
        PinManager(PAGE, slab_bytes=PAGE + 1, backend=backend)
    with pytest.raises(ValueError, match="multiple"):
        PinManager(PAGE, bounce_slot_bytes=PAGE + 1, backend=backend)
    manager = PinManager(PAGE, backend=backend)
    with pytest.raises(ValueError, match=">= 0"):
        manager.max_private_bytes = -1
    with pytest.raises(ValueError, match=">= 0"):
        manager.max_private_bytes = True  # type: ignore[assignment]
    manager.clear()


def test_tier2a_demotion_to_tier2b_and_in_ram_promotion(
    backend: FakeBackend, direct_reads, tmp_path,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([first]) as lease:
        assert lease.registered_bytes == 2 * PAGE
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.private_copy_bytes == 0
    assert len(direct_reads) == 1

    # Acquiring second evicts first from Tier 2a and demotes it into Tier 2b.
    with manager.acquire([second]) as lease2:
        assert lease2.registered_bytes == 2 * PAGE
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.private_copy_bytes == 2 * PAGE
        torch.testing.assert_close(_transferred(manager, second), second.read_cpu())
    assert len(direct_reads) == 2

    # Re-acquiring first promotes from Tier 2b in RAM with zero disk reads and no unregistration.
    direct_reads.clear()
    with manager.acquire([first]) as lease3:
        assert lease3.registered_bytes == 2 * PAGE
        assert direct_reads == []
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.private_copy_bytes == 2 * PAGE
        assert backend.unregister_calls == []
        torch.testing.assert_close(_transferred(manager, first), first.read_cpu())
    manager.clear()
    assert (manager.stats.pinned_bytes, manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (0, 0, 0)

    # Tight 2*PAGE private ceiling promotes first from RAM without transiently overshooting max_private_bytes.
    tight = PinManager(2 * PAGE, max_private_bytes=2 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    direct_reads.clear()
    with tight.acquire([first]):
        pass
    with tight.acquire([second]):
        assert tight.stats.private_copy_bytes == 2 * PAGE
    direct_reads.clear()
    with tight.acquire([first]) as lease4:
        assert lease4.registered_bytes == 2 * PAGE
        assert direct_reads == []
        assert tight.stats.pinned_bytes <= 2 * PAGE
        assert tight.stats.private_copy_bytes == 0
    tight.clear()


def test_max_pinned_bytes_reduction_demotes_tier2a_and_preserves_active_leases(
    backend: FakeBackend, direct_reads, tmp_path,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(4 * PAGE, max_private_bytes=8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    active = manager.acquire([first])
    with manager.acquire([second]):
        pass
    assert (manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (4 * PAGE, 0)

    # Lowering to 2*PAGE demotes idle second to Tier 2b while active first stays pinned.
    manager.max_pinned_bytes = 2 * PAGE
    assert manager.stats.copy_bytes == 2 * PAGE
    assert manager.stats.private_copy_bytes == 2 * PAGE

    # Dropping budget to 0 waits for active lease, then demotes first to Tier 2b on close.
    manager.max_pinned_bytes = 0
    assert manager.stats.copy_bytes == 2 * PAGE
    active.close()
    assert manager.stats.copy_bytes == 0
    assert manager.stats.private_copy_bytes == 4 * PAGE

    # Restoring budget promotes both back without reading disk.
    direct_reads.clear()
    manager.max_pinned_bytes = 4 * PAGE
    with manager.acquire([first, second]) as lease:
        assert lease.registered_bytes == 4 * PAGE
        assert direct_reads == []
        for tensor in (first, second):
            torch.testing.assert_close(_transferred(manager, tensor), tensor.read_cpu())
    manager.clear()


def test_max_private_bytes_eviction_and_zero_disable(backend: FakeBackend, tmp_path) -> None:
    tensors = [_checkpoint(tmp_path, 2 * PAGE, f"ckpt{i}") for i in range(3)]
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    for tensor in tensors:
        with manager.acquire([tensor]):
            pass
    # third is in Tier 2a (2*PAGE), first and second are warm in Tier 2b (4*PAGE).
    assert (manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (2 * PAGE, 4 * PAGE)

    manager.max_private_bytes = 2 * PAGE
    assert (manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (2 * PAGE, 2 * PAGE)
    first_key = _file_range_key(tensors[0])
    second_key = _file_range_key(tensors[1])
    assert first_key not in manager._file_cache.entries
    assert second_key in manager._file_cache.entries and manager._file_cache.entries[second_key].tier is Tier.PRIVATE

    manager.max_private_bytes = 0
    assert manager.stats.private_copy_bytes == 0
    assert manager.stats.copy_bytes == 2 * PAGE

    manager.max_private_bytes = None
    assert manager.stats.max_private_bytes is None
    manager.clear()


def test_tier2b_forget_and_lease_retention(backend: FakeBackend, tmp_path) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([first]):
        pass
    with manager.acquire([second]):
        pass
    assert manager.stats.private_copy_bytes == 2 * PAGE

    # Held pageable lease protects Tier 2b copy until lease closes even after forget([first]).
    alias = FileTensor(first.slice, torch.int16, (first.nbytes // 2,))
    lease = manager.acquire([alias], pin=False)
    manager.forget([first])
    assert manager.stats.private_copy_bytes == 2 * PAGE
    assert torch.equal(_transferred(manager, alias), alias.read_cpu())
    del alias
    lease.close()
    assert manager.stats.private_copy_bytes == 0
    manager.clear()


def test_direct_io_aligns_large_unaligned_and_coalesces_small(
    backend: FakeBackend, tmp_path, monkeypatch,
) -> None:
    large = _checkpoint(tmp_path, DEFAULT_COALESCE_THRESHOLD + 8192, "large")
    small = _checkpoint(tmp_path, 2 * PAGE, "small")
    seen_reqs: list[tuple[int, int, bool]] = []
    orig_read_into = DirectFileReader.read_into

    def capture(self: DirectFileReader, requests) -> None:
        for req in requests:
            seen_reqs.append((req.source.length, req.head_pad, req.aligned_target))
        orig_read_into(self, requests)

    monkeypatch.setattr(DirectFileReader, "read_into", capture)
    manager = PinManager(4 * 1024 * 1024, backend=backend)
    with manager.acquire([large, small]) as lease:
        assert lease.registered_bytes == large.nbytes + small.nbytes
        torch.testing.assert_close(_transferred(manager, large), large.read_cpu())
        torch.testing.assert_close(_transferred(manager, small), small.read_cpu())
    by_len = {length: (pad, aligned) for length, pad, aligned in seen_reqs}
    assert by_len[large.nbytes] == (0, False)
    assert by_len[small.nbytes] == (0, False)
    manager.clear()


def test_tier2b_cpu_transfer_reads_private_copy_without_registration(
    backend: FakeBackend, tmp_path,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    first_expected = first.read_cpu()
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([first]):
        pass
    with manager.acquire([second]):
        pass
    priv = manager._file_cache.entries[_file_range_key(first)]
    assert priv.tier is Tier.PRIVATE
    assert manager.stats.private_copy_bytes == 2 * PAGE
    with priv.alloc.payload_view() as view:
        view[17] = (first_expected[17].item() + 1) % 256
    delivered = _transferred(manager, first)
    assert delivered[17] != first_expected[17]
    manager.clear()


@CUDA
def test_tier2b_cuda_transfer_streams_via_bounce_ring(backend: FakeBackend, tmp_path) -> None:
    nbytes = 512 * 1024
    first = _checkpoint(tmp_path, nbytes, "first")
    first_expected = first.read_cpu()
    second = _checkpoint(tmp_path, nbytes, "second")
    manager = PinManager(
        nbytes + 256 * 1024,
        max_private_bytes=2 * nbytes,
        slab_bytes=nbytes,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        backend=backend,
    )
    try:
        with manager.acquire([first]):
            pass
        with manager.acquire([second]):
            pass
        assert manager.stats.private_copy_bytes >= nbytes
        assert manager.stats.bounce_bytes == 0

        dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        # Synchronous CUDA transfer from Tier 2b uses the lazy bounce ring cleanly.
        manager.transfer(dst, first, non_blocking=False)
        torch.testing.assert_close(dst.cpu(), first_expected)
        assert manager.stats.bounce_bytes > 0
        assert manager.stats.pinned_bytes <= manager.max_pinned_bytes  # type: ignore[operator]

        # Asynchronous leased transfer from Tier 2b also routes cleanly through the bounce ring.
        dst.zero_()
        with manager.acquire([first], pin=False):
            manager.transfer(dst, first, non_blocking=True)
            torch.cuda.synchronize()
        torch.testing.assert_close(dst.cpu(), first_expected)
    finally:
        manager.clear()


@CUDA
def test_direct_disk_to_bounce_ring_to_cuda_uses_zero_tier2_ram(backend: FakeBackend, tmp_path) -> None:
    nbytes = 512 * 1024
    ckpt = _checkpoint(tmp_path, nbytes, "direct_stream")
    expected = ckpt.read_cpu()
    manager = PinManager(
        2 * 1024 * 1024,
        bounce_slots=8,
        bounce_slot_bytes=64 * 1024,
        backend=backend,
    )
    try:
        dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        with manager.acquire([ckpt], pin=False) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (0, ckpt.nbytes)
            manager.transfer(dst, ckpt, non_blocking=True)
            torch.cuda.synchronize()
        torch.testing.assert_close(dst.cpu(), expected)
        assert manager.stats.copy_bytes == 0
        assert manager.stats.private_copy_bytes == 0
        assert manager.stats.bounce_bytes > 0

        # Synchronous unleased FileSlice transfer also works and synchronizes before return.
        sub = ckpt.slice_dim0(8192, 8192 + 300 * 1024)
        sub_dst = torch.empty(sub.shape, dtype=sub.dtype, device="cuda")
        manager.transfer(sub_dst, sub, non_blocking=False)
        torch.testing.assert_close(sub_dst.cpu(), expected[8192 : 8192 + 300 * 1024])
    finally:
        manager.clear()


@CUDA
def test_bounce_ring_respects_budget_and_overflow_headroom(backend: FakeBackend, tmp_path) -> None:
    nbytes = 512 * 1024
    first = _checkpoint(tmp_path, nbytes, "first")
    first_expected = first.read_cpu()
    second = _checkpoint(tmp_path, nbytes, "second")
    second_expected = second.read_cpu()
    manager = PinManager(
        nbytes + 256 * 1024,
        max_private_bytes=nbytes,
        slab_bytes=nbytes,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        backend=backend,
    )
    try:
        with manager.acquire([first, second]) as lease:
            assert lease.registered_bytes == nbytes
            assert lease.pageable_bytes == nbytes
            dst_first = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            dst_second = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            manager.transfer(dst_first, first, non_blocking=True)
            manager.transfer(dst_second, second, non_blocking=True)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst_first.cpu(), first_expected)
            torch.testing.assert_close(dst_second.cpu(), second_expected)
            assert manager.stats.bounce_bytes == 256 * 1024
            assert manager.stats.pinned_bytes == manager.stats.copy_bytes <= manager.max_pinned_bytes  # type: ignore[operator]
    finally:
        manager.clear()
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.bounce_bytes == 0

    # Sticky bounce ring stays independent of max_pinned_bytes when max_pinned_bytes > 0.
    small_budget = PinManager(
        128 * 1024,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        backend=backend,
    )
    try:
        dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        small_budget.transfer(dst, second, non_blocking=False)
        torch.testing.assert_close(dst.cpu(), second_expected)
        assert small_budget.stats.bounce_bytes == 256 * 1024
        small_budget.max_pinned_bytes = 0
        assert small_budget.stats.bounce_bytes == 0
    finally:
        small_budget.clear()


@CUDA
def test_pageable_cuda_transfer_bounce_and_fallback(backend: FakeBackend, tmp_path) -> None:
    nbytes = 512 * 1024
    src = torch.arange(nbytes // 4, dtype=torch.int32)
    disabled = PinManager(0, backend=backend)
    try:
        dst = torch.empty_like(src, device="cuda")
        disabled.transfer(dst, src, non_blocking=False)
        torch.testing.assert_close(dst.cpu(), src)
        assert backend.register_calls == [] and disabled.stats.bounce_bytes == 0
    finally:
        disabled.clear()

    active = PinManager(1024 * 1024, bounce_slots=4, bounce_slot_bytes=64 * 1024, backend=backend)
    try:
        dst = torch.empty_like(src, device="cuda")
        active.transfer(dst, src, non_blocking=False)
        torch.testing.assert_close(dst.cpu(), src)
        assert active.stats.bounce_bytes > 0
        # Non-contiguous view falls back cleanly without breaking.
        non_contig = src[::2]
        dst_half = torch.empty_like(non_contig, device="cuda")
        active.transfer(dst_half, non_contig, non_blocking=False)
        torch.testing.assert_close(dst_half.cpu(), non_contig)
    finally:
        active.clear()


def test_bounce_ring_clear_retention_and_concurrent_wait(
    backend: FakeBackend,
) -> None:
    with host_region_mod._RETAINED_LOCK:
        before_keys = set(host_region_mod._RETAINED_REGIONS)
    manager = PinManager(
        1024 * 1024, bounce_slots=4, bounce_slot_bytes=64 * 1024, min_bounce_bytes=64 * 1024, backend=backend
    )
    try:
        assert manager._get_or_create_bounce_ring() is not None
        ring_ptr = backend.register_calls[-1][0]
        entered, release_user, clear_done = threading.Event(), threading.Event(), threading.Event()
        clear_err: list[Exception] = []

        def hold_bounce() -> None:
            active_ring = manager._get_or_create_bounce_ring()
            assert active_ring is not None
            with active_ring.use() as ok:
                assert ok
                entered.set()
                assert release_user.wait(5)

        def run_clear_catch() -> None:
            try:
                manager.clear()
            except Exception as exc:
                clear_err.append(exc)
            finally:
                clear_done.set()

        user_t = threading.Thread(target=hold_bounce)
        user_t.start()
        assert entered.wait(5)
        backend.unregister_errors.add(ring_ptr)
        clear_t = threading.Thread(target=run_clear_catch)
        clear_t.start()
        assert not clear_done.wait(0.1)
        release_user.set()
        user_t.join(5)
        clear_t.join(5)
        assert clear_done.is_set() and clear_err and "remains retained" in str(clear_err[0])
        assert manager.stats.bounce_bytes == 0 and manager.stats.unregistration_failures >= 1
        with host_region_mod._RETAINED_LOCK:
            assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1

        prev_unreg_fails = manager.stats.unregistration_failures
        backend.unregister_errors.clear()
        manager.clear()
        assert manager.stats.bounce_bytes == 0
        assert manager.stats.unregistration_failures == prev_unreg_fails
    finally:
        backend.unregister_errors.clear()
        manager.clear()
        _cleanup_retained_regions(before_keys)


def test_pin_manager_gc_closes_direct_file_reader(backend: FakeBackend) -> None:
    mgr = PinManager(2 * PAGE, backend=backend)
    reader = mgr._reader
    del mgr
    gc.collect()
    assert reader._gate._closed


def test_simplified_windows_virtual_region_exports_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    regions: dict[int, mmap.mmap] = {}

    class _MockKernel:
        def allocate(self, _addr: object, size: int, _t: int, _p: int) -> int:
            if not size:
                return 0
            buf = mmap.mmap(-1, size)
            c = ctypes.c_char.from_buffer(buf)
            ptr = ctypes.addressof(c)
            del c
            regions[ptr] = buf
            return ptr

        def free(self, ptr: int, _sz: int, _ft: int) -> int:
            regions.pop(ptr).close()
            return 1

    monkeypatch.setattr(windows_memory, "_kernel32", _MockKernel)
    region = VirtualRegion(2 * PAGE)
    tensor = torch.frombuffer(memoryview(region), dtype=torch.uint8)
    with pytest.raises(BufferError, match="exported"):
        region.close()
    assert not region.closed
    del tensor
    region.close()
    assert region.closed
    region.close()
    with pytest.raises(ValueError, match="closed"):
        memoryview(region)
    assert not regions


def test_concurrent_acquire_demote_promote_transfer_and_clear_stress(
    backend: FakeBackend, tmp_path,
) -> None:
    ckpts = [_checkpoint(tmp_path, 2 * PAGE, f"stress{i}") for i in range(5)]
    expected_ckpts = [c.read_cpu() for c in ckpts]
    anon = _tensors((0, PAGE), (2 * PAGE, PAGE))
    manager = PinManager(4 * PAGE, max_private_bytes=8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    errors: list[BaseException] = []
    stop = threading.Event()

    def worker(idx: int) -> None:
        rng = random.Random(100 + idx)
        try:
            for _ in range(25):
                if stop.is_set():
                    break
                choice_idx = rng.randrange(len(ckpts))
                choice = ckpts[choice_idx]
                pin_flag = rng.random() < 0.7
                with manager.acquire([choice, anon[idx % 2]], pin=pin_flag):
                    dst = torch.empty(choice.shape, dtype=choice.dtype)
                    manager.transfer(dst, choice, non_blocking=False)
                    assert torch.equal(dst, expected_ckpts[choice_idx])
        except BaseException as exc:
            errors.append(exc)
            stop.set()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for step in range(6):
        time.sleep(0.01)
        if step % 2 == 0:
            manager.max_pinned_bytes = 2 * PAGE
        else:
            manager.max_pinned_bytes = 6 * PAGE
            manager.clear()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()
    assert not errors, errors
    manager.clear()
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.private_copy_bytes == 0
    assert manager.stats.active_leases == 0


def _assert_close_entry_interrupt_retry(
    local_manager: PinManager,
    tensor: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease2 = local_manager.acquire([tensor])
    orig_close_lease = local_manager._close_lease
    fail_enter = True

    def interrupt_close_entry(key: int) -> None:
        nonlocal fail_enter
        if fail_enter:
            fail_enter = False
            raise KeyboardInterrupt("injected entry interrupt")
        orig_close_lease(key)

    monkeypatch.setattr(local_manager, "_close_lease", interrupt_close_entry)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected entry interrupt"):
            lease2.close()
        assert not lease2.closed
        lease2.close()
        assert lease2.closed
        assert local_manager.stats.active_leases == 0
    finally:
        fail_enter = False
        monkeypatch.setattr(local_manager, "_close_lease", orig_close_lease)


def test_interrupted_lease_close_retry_preserves_accounting(
    backend: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, = _tensors((0, PAGE))
    b, = _tensors((0, PAGE))
    c, = _tensors((0, PAGE))
    a_view = torch.empty(0, dtype=torch.uint8).set_(a.untyped_storage(), 0, (PAGE,), (1,))
    local_manager = PinManager(2 * PAGE, backend=backend)
    init_lease = local_manager.acquire([a])
    init_lease.close()
    lease = local_manager.acquire([a_view, b, c])
    a_ptr = a_view.untyped_storage().data_ptr()
    assert not local_manager._in_place.entries[a_ptr].drop_on_idle
    local_manager.forget([a_view])
    assert local_manager._in_place.entries[a_ptr].drop_on_idle

    orig_unregister = backend.unregister
    fail_once = True

    def interrupt_unregister(pointer: int) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise KeyboardInterrupt("injected unregister interrupt")
        orig_unregister(pointer)

    monkeypatch.setattr(backend, "unregister", interrupt_unregister)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected unregister interrupt"):
            lease.close()
        assert not lease.closed
        lease.close()
        assert lease.closed
        assert local_manager.stats.active_leases == 0
        assert local_manager.stats.registrations == 1
        assert set(backend.registered) == {b.untyped_storage().data_ptr()}
        local_manager.clear()
        assert local_manager.stats.registrations == 0
        assert backend.registered == {}

        _assert_close_entry_interrupt_retry(local_manager, b, monkeypatch)
    finally:
        fail_once = False
        monkeypatch.undo()
        del a_view, b, c
        gc.collect()
        local_manager.clear()


def test_empty_view_into_idle_registered_storage_transfers_without_lease(
    backend: FakeBackend,
) -> None:
    (base,) = _tensors((0, PAGE))
    empty = base.narrow(0, PAGE, 0)
    assert empty.numel() == 0
    assert empty.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()

    manager = PinManager(2 * PAGE, backend=backend)
    try:
        # Leave the underlying storage registered with zero active leases.
        with manager.acquire([base]):
            pass
        assert manager.stats.registrations == 1
        assert manager.stats.active_leases == 0

        copies: list[tuple[int, bool]] = []
        fake_cuda_dst = SimpleNamespace(
            device=torch.device("cuda", 0),
            copy_=lambda src, *, non_blocking=False: copies.append((src.numel(), non_blocking)),
        )
        with manager.acquire([empty]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (0, 0)
            manager.transfer(fake_cuda_dst, empty, non_blocking=True)  # type: ignore[arg-type]
        assert copies == [(0, True)]
    finally:
        manager.clear()


def test_leased_async_transfer_reuses_preresolved_view_without_manager_lock(
    backend: FakeBackend,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "preresolved")
    expected_ckpt = ckpt.read_cpu()
    as_i16 = FileTensor(ckpt.slice, torch.int16, (ckpt.nbytes // 2,))
    manager = PinManager(4 * PAGE, backend=backend)
    view_calls = 0
    original_view = ArenaAllocation.tensor_view

    def counting_view(self: ArenaAllocation, tensor: torch.Tensor) -> torch.Tensor:
        nonlocal view_calls
        view_calls += 1
        return original_view(self, tensor)

    monkeypatch.setattr(ArenaAllocation, "tensor_view", counting_view)

    transferred: list[tuple[int, torch.Tensor]] = []
    errors: list[BaseException] = []
    fake_cuda_dst = SimpleNamespace(
        device=torch.device("cuda", 0),
        copy_=lambda src, *, non_blocking=False: transferred.append(
            (src.untyped_storage().data_ptr(), src.clone())
        ),
    )

    def run_transfer() -> None:
        try:
            manager.transfer(fake_cuda_dst, ckpt, non_blocking=True)  # type: ignore[arg-type]
        except BaseException as exc:  # pragma: no cover - re-raised below
            errors.append(exc)

    try:
        with manager.acquire([ckpt]) as lease:
            assert lease.registered_bytes == 2 * PAGE
            assert view_calls == 1
            reg_ptr = manager._file_cache.entries[_file_range_key(ckpt)].registered
            slab_ptr, slab_size = backend.register_calls[0]
            assert slab_ptr <= reg_ptr < slab_ptr + slab_size
            # Hold _lock on main thread while worker runs repeated async transfers.
            with manager._lock:
                for _ in range(5):
                    t = threading.Thread(target=run_transfer)
                    t.start()
                    t.join(timeout=2.0)
                    assert not t.is_alive()
            assert not errors
            assert view_calls == 1
            assert len(transferred) == 5
            assert all(ptr == reg_ptr and torch.equal(out, expected_ckpt) for ptr, out in transferred)

            # Synchronous leased copy also reuses the pre-resolved view without re-calling tensor_view.
            cpu_dst = torch.empty(ckpt.shape, dtype=ckpt.dtype)
            manager.transfer(cpu_dst, ckpt, non_blocking=False)
            assert view_calls == 1
            assert torch.equal(cpu_dst, expected_ckpt)

            # Another typed FileTensor over the same range falls back cleanly under the lock.
            manager.transfer(fake_cuda_dst, as_i16, non_blocking=True)  # type: ignore[arg-type]
            assert view_calls == 2
            assert transferred[-1][0] == reg_ptr
            assert torch.equal(transferred[-1][1], as_i16.read_cpu())
            assert slab_ptr in backend.registered

        with pytest.raises(RuntimeError, match="outside a lease"):
            manager.transfer(fake_cuda_dst, ckpt, non_blocking=True)  # type: ignore[arg-type]
    finally:
        manager.clear()


def test_concurrent_leases_share_and_release_preresolved_views_for_tier2b_demotion(
    backend: FakeBackend,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        lease1 = manager.acquire([first])
        lease2 = manager.acquire([first])
        assert manager._leased_views[id(first)][1] == 2
        lease1.close()
        assert manager._leased_views[id(first)][1] == 1
        lease2.close()
        assert manager._leased_views == {}

        with caplog.at_level(logging.WARNING, logger="piper_offload"), manager.acquire([second]):
            assert (manager.stats.private_copy_bytes, manager.stats.pinned_bytes) == (2 * PAGE, 2 * PAGE)
        assert "still referenced" not in caplog.text
    finally:
        manager.clear()


def test_open_lease_view_failure_rolls_back_cleanly(
    backend: FakeBackend,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    calls = 0
    original_view = ArenaAllocation.tensor_view

    def fail_second_view(self: ArenaAllocation, tensor: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected view failure")
        return original_view(self, tensor)

    monkeypatch.setattr(ArenaAllocation, "tensor_view", fail_second_view)
    try:
        with caplog.at_level(logging.WARNING, logger="piper_offload"), pytest.raises(
            RuntimeError, match="injected view failure",
        ):
            manager.acquire([first, second])
        assert manager._leased_views == {}
        assert manager.stats.active_leases == 0
        assert manager.stats.registrations == 0
        assert manager.stats.pinned_bytes == 0
        assert backend.registered == {}
        assert "still referenced" not in caplog.text
    finally:
        manager.clear()


def test_open_lease_pin_lease_init_failure_preserves_shared_lease(
    backend: FakeBackend,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "shared")
    key = _file_range_key(ckpt)
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    lease1 = manager.acquire([ckpt])
    try:
        reg_ptr = manager._file_cache.entries[key].registered
        real_finalize = weakref.finalize

        class FailingAtExitFinalizer:
            def __init__(self, obj: object, func: object, *args: object) -> None:
                self._real = real_finalize(obj, func, *args)  # type: ignore[arg-type]

            @property
            def alive(self) -> bool:
                return self._real.alive

            @property
            def atexit(self) -> bool:
                return self._real.atexit

            @atexit.setter
            def atexit(self, _value: bool) -> None:
                raise RuntimeError("injected PinLease init failure")

            def detach(self) -> object:
                return self._real.detach()

            def __call__(self) -> object:
                return self._real()

        with monkeypatch.context() as patch:
            patch.setattr(weakref, "finalize", FailingAtExitFinalizer)
            with pytest.raises(RuntimeError, match="injected PinLease init failure"):
                manager.acquire([ckpt])
        gc.collect()
        assert manager.stats.active_leases == 1
        assert manager._leased_views[id(ckpt)][1] == 1
        assert manager._file_cache.entries[key].leases == 1
        assert reg_ptr in backend.registered
        lease1.close()
        assert manager._leased_views == {}
        assert manager.stats.active_leases == 0
    finally:
        manager.clear()
        assert backend.registered == {}


def test_interrupted_release_views_retry_preserves_other_lease(
    backend: FakeBackend,
    tmp_path,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    lease1 = manager.acquire([first, second])
    lease2 = manager.acquire([first, second])
    try:
        class OnceInterruptingDeque(deque[int]):
            def __init__(self, iterable: deque[int]) -> None:
                super().__init__(iterable)
                self._calls = 0

            def popleft(self) -> int:
                self._calls += 1
                if self._calls == 2:
                    raise KeyboardInterrupt("injected release_views interrupt")
                return super().popleft()

        state = manager._leases[lease1._key]
        state.view_ids = OnceInterruptingDeque(state.view_ids)

        with pytest.raises(KeyboardInterrupt, match="injected release_views interrupt"):
            lease1.close()
        assert not lease1.closed
        assert len(state.view_ids) == 1

        lease1.close()
        assert lease1.closed
        assert manager._leased_views[id(first)][1] == 1
        assert manager._leased_views[id(second)][1] == 1

        lease2.close()
        assert manager._leased_views == {}
        assert manager.stats.active_leases == 0
    finally:
        manager.clear()


def test_bounce_ring_init_error_does_not_deadlock_future_transfers(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = PinManager(
        512 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    original_init = PinnedBounceRing._ensure_initialized
    calls = 0

    def fail_once(self: PinnedBounceRing) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise HostRegistrationError("registration", 700)
        return original_init(self)

    monkeypatch.setattr(PinnedBounceRing, "_ensure_initialized", fail_once)
    with pytest.raises(HostRegistrationError):
        manager._get_or_create_bounce_ring()
    assert manager._cleanup.bounce_ring is None
    ring = manager._get_or_create_bounce_ring()
    assert ring is not None
    manager.clear()
    assert backend.registered == {}


def test_open_lease_failure_rolls_back_created_and_promoted_cleanly(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "promoted")
    other = _checkpoint(tmp_path, 2 * PAGE, "other")
    manager = PinManager(2 * PAGE, max_private_bytes=6 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    for item in (ckpt, other):
        with manager.acquire([item]):
            pass
    assert manager.stats.private_copy_bytes == 2 * PAGE

    priv_entry = manager._file_cache.entries[_file_range_key(ckpt)]
    orig_u8 = ArenaAllocation.as_uint8_tensor
    original_view = ArenaAllocation.tensor_view
    entered, proceed, worker_done = threading.Event(), threading.Event(), threading.Event()
    calls = 0

    def pause_during_promotion_copy(self: ArenaAllocation) -> torch.Tensor:
        if self is priv_entry.alloc and not entered.is_set():
            entered.set()
            assert proceed.wait(5)
        return orig_u8(self)

    def fail_on_first_promotion_view(self: ArenaAllocation, tensor: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected promotion view failure")
        return original_view(self, tensor)

    monkeypatch.setattr(ArenaAllocation, "as_uint8_tensor", pause_during_promotion_copy)
    monkeypatch.setattr(ArenaAllocation, "tensor_view", fail_on_first_promotion_view)
    waiter_result: list[int] = []
    worker_blocked: list[bool] = []

    def concurrent_acquire() -> None:
        with manager.acquire([ckpt]) as lease:
            waiter_result.append(lease.registered_bytes)
            torch.testing.assert_close(_transferred(manager, ckpt), ckpt.read_cpu())
        worker_done.set()

    def drive_waiter() -> None:
        assert entered.wait(5)
        worker.start()
        time.sleep(0.02)
        worker_blocked.append(not worker_done.is_set())
        proceed.set()

    worker = threading.Thread(target=concurrent_acquire)
    waiter_driver = threading.Thread(target=drive_waiter)
    waiter_driver.start()
    try:
        with pytest.raises(RuntimeError, match="injected promotion view failure"):
            manager.acquire([ckpt])
    finally:
        waiter_driver.join(5)
        worker.join(5)
    assert worker_blocked == [True] and waiter_result == [2 * PAGE]
    manager.clear()
    assert not manager._in_place.entries and not manager._file_cache.entries and not manager._in_flight
    assert manager.stats.copy_bytes == 0 and manager.stats.private_copy_bytes == 0
    assert backend.registered == {}


def test_exhausted_capacity_releases_unvisited_private_source_leases(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "first")
    second = _checkpoint(tmp_path, 2 * PAGE, "second")
    third: FileTensor | None = _checkpoint(tmp_path, 2 * PAGE, "third")
    manager = PinManager(2 * PAGE, max_private_bytes=8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    for item in (first, second, third):
        assert item is not None
        with manager.acquire([item]):
            pass
    # Forget third so Tier 2a shrinks to 0 while first/second stay in Tier 2b.
    manager.forget([third])
    first_key = _file_range_key(first)
    second_key = _file_range_key(second)
    assert manager.stats.copy_bytes == 0
    assert manager._file_cache.entries[first_key].tier is Tier.PRIVATE
    assert manager._file_cache.entries[second_key].tier is Tier.PRIVATE

    backend.capacity = 0
    with manager.acquire([first, second]) as lease:
        assert lease.registered_bytes == 0
        assert lease.pageable_bytes == 4 * PAGE
        assert manager._file_cache.entries[first_key].leases == 1
        assert manager._file_cache.entries[second_key].leases == 1
    assert manager._file_cache.entries[first_key].leases == 0
    assert manager._file_cache.entries[second_key].leases == 0
    manager.max_private_bytes = 0
    assert manager.stats.private_copy_bytes == 0
    manager.clear()

    # Promoting a Tier 2b copy marked drop_on_idle mid-promotion still commits for the pinning caller.
    backend.capacity = None
    manager.max_private_bytes = 6 * PAGE
    target = _checkpoint(tmp_path, 2 * PAGE, "drop_on_idle_tracker")
    fourth = _checkpoint(tmp_path, 2 * PAGE, "fourth")
    target_key = _file_range_key(target)
    with manager.acquire([target]):
        pass
    with manager.acquire([fourth]):
        pass
    priv = manager._file_cache.entries[target_key]
    original_u8 = ArenaAllocation.as_uint8_tensor
    flipped = False

    def mark_drop_during_copy(self: ArenaAllocation) -> torch.Tensor:
        nonlocal flipped
        if not flipped and self is priv.alloc:
            flipped = True
            priv.drop_on_idle = True
        return original_u8(self)

    monkeypatch.setattr(ArenaAllocation, "as_uint8_tensor", mark_drop_during_copy)
    with manager.acquire([target]) as promoted_lease:
        assert promoted_lease.registered_bytes == 2 * PAGE
        promoted = manager._file_cache.entries[target_key]
        assert promoted.tier is Tier.PINNED and not promoted.drop_on_idle
    assert manager._file_cache.entries[target_key].tier is Tier.PINNED
    manager.clear()


@pytest.mark.parametrize("scenario", ["zero", "clear"])
def test_bounce_ring_creation_races_with_zero_budget_and_clear(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    manager = PinManager(
        512 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    entered = threading.Event()
    release = threading.Event()
    original_init = PinnedBounceRing._ensure_initialized

    def paused_init(self: PinnedBounceRing) -> bool:
        entered.set()
        assert release.wait(5)
        return original_init(self)

    monkeypatch.setattr(PinnedBounceRing, "_ensure_initialized", paused_init)
    outcomes: list[PinnedBounceRing | None] = []

    def create_ring() -> None:
        outcomes.append(manager._get_or_create_bounce_ring())

    def tear_down() -> None:
        if scenario == "zero":
            manager.max_pinned_bytes = 0
        else:
            manager.clear()

    creator = threading.Thread(target=create_ring)
    creator.start()
    assert entered.wait(5)
    teardown = threading.Thread(target=tear_down)
    teardown.start()
    teardown.join(5)
    assert not teardown.is_alive()
    release.set()
    creator.join(5)
    monkeypatch.undo()
    assert outcomes == [None]
    assert manager._cleanup.bounce_ring is None
    assert manager.stats.bounce_bytes == 0
    manager.clear()
    assert backend.registered == {}


def test_bounce_ring_clear_detaches_off_lock_and_drains_cleanly(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    closing_mgr = PinManager(
        512 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    assert closing_mgr._get_or_create_bounce_ring() is not None
    close_entered = threading.Event()
    close_release = threading.Event()
    orig_close = PinnedBounceRing.close

    def paused_close(self: PinnedBounceRing) -> None:
        close_entered.set()
        assert close_release.wait(5)
        orig_close(self)

    monkeypatch.setattr(PinnedBounceRing, "close", paused_close)
    clear_t = threading.Thread(target=closing_mgr.clear)
    clear_t.start()
    assert close_entered.wait(5)

    # Clear detaches off-lock, so concurrent acquire and ring creation proceed immediately.
    recreated: list[bool] = []
    waiter_t = threading.Thread(
        target=lambda: recreated.append(closing_mgr._get_or_create_bounce_ring() is not None)
    )
    waiter_t.start()
    waiter_t.join(5)
    assert not waiter_t.is_alive()

    close_release.set()
    clear_t.join(5)
    monkeypatch.undo()
    assert recreated == [True]
    closing_mgr.clear()
    assert closing_mgr.stats.bounce_bytes == 0
    assert backend.registered == {}


@pytest.mark.parametrize("source_kind", ["in_place", "tier2a"])
def test_sync_transfer_releases_manager_lock_during_copy(
    backend: FakeBackend, tmp_path, source_kind: str,
) -> None:
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    if source_kind == "in_place":
        (source_t,) = _tensors((0, 2 * PAGE))
        source_t.copy_(torch.arange(2 * PAGE, dtype=torch.uint8) % 251)
        source: HostSource = source_t
    else:
        source = _checkpoint(tmp_path, 2 * PAGE, "ckpt")

    with manager.acquire([source]):
        pass
    assert len(backend.registered) == 1
    real_dst = torch.zeros(source.shape, dtype=source.dtype)
    lock_free_results: list[bool] = []
    unregister_during_copy: list[int] = []

    class _CheckingDestination:
        device = torch.device("cpu")

        def copy_(self, view: torch.Tensor, *, non_blocking: bool) -> None:
            assert not non_blocking

            def probe() -> None:
                acquired = manager._lock.acquire(blocking=False)
                lock_free_results.append(acquired)
                if acquired:
                    manager._lock.release()
                manager.clear()
                unregister_during_copy.append(len(backend.unregister_calls))

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join(5)
            real_dst.copy_(view, non_blocking=False)

    manager.transfer(_CheckingDestination(), source, non_blocking=False)  # type: ignore[arg-type]
    assert lock_free_results == [True]
    assert unregister_during_copy == [0]
    torch.testing.assert_close(real_dst, _src_cpu(source))
    manager.clear()
    backend.unregister_calls.clear()


def test_bounce_ring_create_eviction_exception_cleans_state(
    backend: FakeBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend.capacity = 192 * 1024
    manager = PinManager(
        256 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    (idle_buf,) = _tensors((0, 192 * 1024))
    with manager.acquire([idle_buf]):
        pass

    orig_evict = manager._evict_for_runtime_retry
    evict_calls = 0

    def fail_on_create_evict(target_bytes: int, *, protected) -> bool:
        nonlocal evict_calls
        evict_calls += 1
        raise RuntimeError("injected create eviction error")

    monkeypatch.setattr(manager, "_evict_for_runtime_retry", fail_on_create_evict)
    with pytest.raises(RuntimeError, match="injected create eviction error"):
        manager._get_or_create_bounce_ring()
    assert evict_calls == 1
    assert manager._cleanup.bounce_ring is None
    assert manager.stats.bounce_bytes == 0
    monkeypatch.setattr(manager, "_evict_for_runtime_retry", orig_evict)
    manager.clear()
    assert backend.registered == {}


def test_rollback_acquire_preserves_registration_leased_by_another_thread(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (first_anon,) = _tensors((0, 2 * PAGE))
    second_ckpt = _checkpoint(tmp_path, 2 * PAGE, "second_ckpt")
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    first_ptr = first_anon.untyped_storage().data_ptr()

    other_leases: list[PinLease] = []
    orig_read_into = manager._reader.read_into

    def hijack_first_anon_during_fill(requests) -> None:
        other_leases.append(manager.acquire([first_anon]))
        orig_read_into(requests)

    def fail_view(self: ArenaAllocation, tensor: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("injected view failure after hijack")

    monkeypatch.setattr(manager._reader, "read_into", hijack_first_anon_during_fill)
    monkeypatch.setattr(ArenaAllocation, "tensor_view", fail_view)
    with pytest.raises(RuntimeError, match="injected view failure after hijack"):
        manager.acquire([first_anon, second_ckpt])

    assert len(other_leases) == 1
    assert first_ptr in manager._in_place.entries
    assert not manager._in_place.entries[first_ptr].drop_on_idle
    assert manager._in_place.entries[first_ptr].leases == 1
    assert first_ptr in backend.registered

    other_leases[0].close()
    assert first_ptr in manager._in_place.entries
    assert not manager._in_place.entries[first_ptr].drop_on_idle
    assert manager.stats.registrations == 1
    manager.clear()
    assert backend.registered == {}


def test_transient_transfer_enforces_lowered_budget_when_external_lease_closes(
    backend: FakeBackend,
) -> None:
    (src,) = _tensors((0, 2 * PAGE))
    src.copy_(torch.arange(2 * PAGE, dtype=torch.uint8) % 251)
    manager = PinManager(4 * PAGE, backend=backend)
    ext_lease = manager.acquire([src])
    manager.max_pinned_bytes = 0
    assert manager.stats.pinned_bytes == 2 * PAGE

    real_dst = torch.zeros_like(src)
    registered_during_copy: list[bool] = []

    class _ClosingDst:
        device = torch.device("cpu")

        def copy_(self, view: torch.Tensor, *, non_blocking: bool) -> None:
            ext_lease.close()
            # Transient transfer hold still keeps the registration pinned until copy_ finishes.
            registered_during_copy.append(manager.stats.registrations == 1)
            real_dst.copy_(view, non_blocking=non_blocking)

    manager.transfer(_ClosingDst(), src, non_blocking=False)  # type: ignore[arg-type]
    assert registered_during_copy == [True]
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.registrations == 0
    assert backend.registered == {}
    torch.testing.assert_close(real_dst, src)


def test_acquire_post_commit_error_closes_lease_without_double_rollback(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "post_commit_interrupt")
    (pageable_anon,) = _tensors((0, 2 * PAGE))
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    orig_enforce_budgets = manager._enforce_budgets
    interrupted = False

    def interrupt_once_post_commit() -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("injected post-commit interrupt")
        orig_enforce_budgets()

    monkeypatch.setattr(manager, "_enforce_budgets", interrupt_once_post_commit)
    with pytest.raises(KeyboardInterrupt, match="injected post-commit interrupt"):
        manager.acquire([ckpt, pageable_anon])

    monkeypatch.undo()
    gc.collect()
    assert manager.stats.active_leases == 0
    assert manager._leases == {}
    assert manager._leased_views == {}
    assert manager._pageable == {}
    assert all(reg.leases == 0 for reg in manager._in_place.entries.values())
    assert all(priv.leases == 0 for priv in manager._file_cache.entries.values())
    manager.clear()
    assert backend.registered == {}
    assert manager.stats.pinned_bytes == 0


@pytest.mark.parametrize("new_budget", [0, 4 * PAGE])
def test_lowered_budget_while_leased_evicts_and_retains_without_retry_on_close(
    backend: FakeBackend, new_budget: int,
) -> None:
    with host_region_mod._RETAINED_STORAGES_LOCK:
        before_keys = set(host_region_mod._RETAINED_STORAGES)
    manager = PinManager(8 * PAGE, backend=backend)
    (tensor,) = _tensors((0, 2 * PAGE))
    ptr = tensor.untyped_storage().data_ptr()
    try:
        lease = manager.acquire([tensor])
        backend.unregister_errors.add(ptr)
        manager.max_pinned_bytes = new_budget

        assert len(backend.register_calls) == 1
        assert manager.stats.unregistration_failures == 0
        assert manager.stats.registrations == 1
        assert manager.stats.pinned_bytes == 2 * PAGE
        assert ptr in backend.registered

        # Closing when budget is 0 attempts unregister once, retains storage without retry,
        # and drops the budget reservation; fitting entries stay cached.
        lease.close()
        if new_budget == 0:
            assert manager.stats.unregistration_failures == 1
            assert manager.stats.registrations == 0
            assert manager.stats.pinned_bytes == 0
            assert len(backend.unregister_calls) == 1
            with host_region_mod._RETAINED_STORAGES_LOCK:
                assert len(set(host_region_mod._RETAINED_STORAGES) - before_keys) == 1
        else:
            assert manager.stats.unregistration_failures == 0
            assert manager.stats.registrations == 1
            assert manager.stats.pinned_bytes == 2 * PAGE
            assert backend.unregister_calls == []
    finally:
        backend.unregister_errors.clear()
        manager.clear()
        _cleanup_retained_storages(before_keys)
    assert manager.stats.registrations == 0
    assert manager.stats.pinned_bytes == 0


def test_try_alloc_tier2a_span_releases_allocation_on_base_exception(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "alloc_interrupt")
    manager = PinManager(4 * PAGE, slab_bytes=2 * PAGE, backend=backend)

    def interrupting_commit(*_args: object, **_kwargs: object) -> object:
        raise KeyboardInterrupt("injected post-allocate interrupt")

    monkeypatch.setattr(manager._file_cache, "commit_entry_locked", interrupting_commit)
    with pytest.raises(KeyboardInterrupt, match="injected post-allocate interrupt"):
        manager.acquire([ckpt])

    monkeypatch.undo()
    assert manager.stats.copy_bytes == 0
    assert backend.registered == {}
    with manager.acquire([ckpt]) as lease:
        assert lease.registered_bytes == 2 * PAGE
    manager.clear()
    assert backend.registered == {}


def test_clear_interrupt_releases_already_popped_tier2a_allocations(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "clear_interrupt")
    (anon,) = _tensors((0, 2 * PAGE))
    manager = PinManager(8 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([ckpt]):
        pass
    with manager.acquire([anon]):
        pass
    alloc = manager._file_cache.entries[_file_range_key(ckpt)].alloc
    assert isinstance(alloc, ArenaAllocation) and not alloc.released

    orig_unregister = backend.unregister
    interrupted = False

    def interrupting_unregister_once(pointer: int) -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("injected clear interrupt")
        orig_unregister(pointer)

    monkeypatch.setattr(backend, "unregister", interrupting_unregister_once)
    with pytest.raises(KeyboardInterrupt, match="injected clear interrupt"):
        manager.clear()

    monkeypatch.undo()
    assert alloc.released
    assert manager.stats.copy_bytes == 0
    manager.clear()
    assert manager.stats.pinned_bytes == 0
    assert backend.registered == {}


def test_eager_tier2b_promotion_streams_multi_tensor_batch_under_tight_private_budget(
    backend: FakeBackend, direct_reads, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _checkpoint(tmp_path, 2 * PAGE, "eager_a")
    b = _checkpoint(tmp_path, 2 * PAGE, "eager_b")
    manager = PinManager(4 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with manager.acquire([a, b]):
        pass
    manager.max_pinned_bytes = 0
    assert (manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (0, 4 * PAGE)
    manager.max_pinned_bytes = 4 * PAGE

    peak_priv = 0
    orig_try_alloc = HostSlabArena.try_allocate

    def track_peak(self: HostSlabArena, *args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal peak_priv
        result = orig_try_alloc(self, *args, **kwargs)
        peak_priv = max(peak_priv, manager.stats.private_copy_bytes)
        return result

    monkeypatch.setattr(HostSlabArena, "try_allocate", track_peak)
    direct_reads.clear()
    with manager.acquire([a, b]) as lease:
        assert lease.registered_bytes == 4 * PAGE
        assert direct_reads == []
        assert manager.stats.private_copy_bytes == 0
        torch.testing.assert_close(_transferred(manager, a), a.read_cpu())
        torch.testing.assert_close(_transferred(manager, b), b.read_cpu())
    monkeypatch.undo()
    assert peak_priv <= 4 * PAGE
    assert manager.stats.pinned_bytes <= 4 * PAGE
    manager.clear()

    # Promoting when max_private_bytes equals the promoted tensor size still unblocks cleanly.
    mgr2 = PinManager(2 * PAGE, max_private_bytes=2 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with mgr2.acquire([a]):
        pass
    mgr2.max_pinned_bytes = 0
    assert mgr2.stats.private_copy_bytes == 2 * PAGE
    mgr2.max_pinned_bytes = 2 * PAGE
    with mgr2.acquire([a]) as lease2:
        assert lease2.registered_bytes == 2 * PAGE
        assert mgr2.stats.copy_bytes == 2 * PAGE
        assert mgr2.stats.private_copy_bytes == 0
        torch.testing.assert_close(_transferred(mgr2, a), a.read_cpu())
    mgr2.clear()
    assert backend.registered == {}


@pytest.mark.parametrize("pin_budget", [2 * PAGE, None])
def test_acquire_processes_in_place_then_file_misses_separately(
    backend: FakeBackend, tmp_path, pin_budget: int | None,
) -> None:
    ckpt_a = _checkpoint(tmp_path, PAGE, "prio_a")
    ckpt_b = _checkpoint(tmp_path, PAGE, "prio_b")
    (anon,) = _tensors((0, PAGE))
    if pin_budget is None:
        backend.capacity = 2 * PAGE
    manager = PinManager(pin_budget, slab_bytes=PAGE, bounce_slots=0, backend=backend)
    with manager.acquire([ckpt_a, anon, ckpt_b]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, PAGE)
        assert manager.stats.copy_bytes == PAGE
        assert anon.data_ptr() in backend.registered
        assert _file_range_key(ckpt_a) in manager._file_cache.entries
        assert _file_range_key(ckpt_b) not in manager._file_cache.entries
    manager.clear()
    assert backend.registered == {}


def test_unfitting_checkpoint_does_not_starve_in_place(
    backend: FakeBackend, tmp_path,
) -> None:
    ckpt_a = _checkpoint(tmp_path, PAGE, "unfit_a")
    ckpt_b = _checkpoint(tmp_path, 4 * PAGE, "unfit_b")
    (anon,) = _tensors((0, PAGE))
    manager = PinManager(3 * PAGE, slab_bytes=PAGE, bounce_slots=0, backend=backend)
    with manager.acquire([ckpt_a, ckpt_b, anon]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (2 * PAGE, 4 * PAGE)
        assert manager.stats.copy_bytes == PAGE
        assert anon.data_ptr() in backend.registered
        assert _file_range_key(ckpt_a) in manager._file_cache.entries
        assert _file_range_key(ckpt_b) not in manager._file_cache.entries
    manager.clear()
    assert backend.registered == {}


def test_existing_slab_hole_does_not_strand_space_and_starve_anonymous(
    backend: FakeBackend, tmp_path,
) -> None:
    keep = _checkpoint(tmp_path, 2 * PAGE, "hole_keep")
    drop: FileTensor | None = _checkpoint(tmp_path, PAGE, "hole_drop")
    ckpt_a = _checkpoint(tmp_path, 3 * PAGE, "hole_a")
    ckpt_b = _checkpoint(tmp_path, PAGE, "hole_b")
    (anon,) = _tensors((0, PAGE))

    manager = PinManager(7 * PAGE, slab_bytes=3 * PAGE, bounce_slots=0, backend=backend)
    with manager.acquire([keep, drop]):
        pass
    hold_keep = manager.acquire([keep])
    manager.forget([drop])
    assert manager.stats.pinned_bytes == 3 * PAGE
    assert manager.stats.copy_bytes == 3 * PAGE
    assert manager.stats.registrations == 1

    with manager.acquire([ckpt_a, ckpt_b, anon]) as lease:
        assert (lease.registered_bytes, lease.pageable_bytes) == (5 * PAGE, 0)
        assert manager.stats.pinned_bytes == 7 * PAGE
        assert manager.stats.copy_bytes == 6 * PAGE
        assert anon.data_ptr() in backend.registered
    hold_keep.close()
    manager.clear()
    assert backend.registered == {}


def test_tier2a_recovers_full_budget_after_bounce_close_and_inplace_eviction(
    backend: FakeBackend, tmp_path,
) -> None:
    ckpt_big = _checkpoint(tmp_path, 6 * PAGE, "recover_big")
    (in_place,) = _tensors((0, 4 * PAGE))
    manager = PinManager(6 * PAGE, slab_bytes=6 * PAGE, bounce_slots=2, bounce_slot_bytes=PAGE, backend=backend)

    # Hold in_place and enforce pin budget; internal arena max_bytes stays None (PinManager owns budgets).
    with manager.acquire([in_place]):
        manager.max_pinned_bytes = 6 * PAGE
        assert manager._tier2a.max_bytes is None

    # Create a bounce ring and close it; subsequent Tier 2a still uses all 6 pages.
    ring = manager._get_or_create_bounce_ring()
    assert ring is not None and manager.stats.bounce_bytes == 2 * PAGE
    with manager._lock:
        detached_ring, manager._cleanup.bounce_ring = manager._cleanup.bounce_ring, None
    assert detached_ring is ring
    manager._discard_bounce_ring(detached_ring)
    assert manager.stats.bounce_bytes == 0

    with manager.acquire([ckpt_big]) as lease:
        assert lease.registered_bytes == 6 * PAGE
        assert manager.stats.copy_bytes == 6 * PAGE
    manager.clear()
    assert backend.registered == {}


def test_sector_larger_than_page_pins_via_tier2a(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_8k = _checkpoint(tmp_path, 2 * PAGE, "sector_8k")
    # Unaligned small copy uses PAGE slab alignment rather than 2*PAGE sector alignment, fitting in 2*PAGE.
    manager = PinManager(2 * PAGE, slab_bytes=2 * PAGE, bounce_slots=0, backend=backend)
    monkeypatch.setattr(manager._reader, "sector_size", lambda _f: 2 * PAGE)
    with manager.acquire([ckpt_8k]) as lease:
        assert lease.registered_bytes == 2 * PAGE
        torch.testing.assert_close(_transferred(manager, ckpt_8k), ckpt_8k.read_cpu())
    manager.clear()
    assert backend.registered == {}


def test_closing_or_poisoned_bounce_ring_is_replaced_on_next_use(backend: FakeBackend) -> None:
    mgr = PinManager(
        8 * PAGE, slab_bytes=4 * PAGE, bounce_slots=2, bounce_slot_bytes=2 * PAGE, backend=backend
    )
    old_ring = mgr._get_or_create_bounce_ring()
    assert old_ring is not None and old_ring.is_initialized
    assert mgr.stats.bounce_bytes == old_ring.reserved_bytes
    with old_ring._lock:
        old_ring._state = _RingState.CLOSING
    assert not old_ring.is_usable
    new_ring = mgr._get_or_create_bounce_ring()
    assert new_ring is not None and new_ring is not old_ring
    assert new_ring.is_usable
    assert mgr.stats.bounce_bytes == 4 * PAGE
    mgr.clear()
    assert mgr.stats.bounce_bytes == 0
    assert backend.registered == {}


def test_independent_max_private_bytes_does_not_shrink_tier2a_headroom(
    backend: FakeBackend, tmp_path,
) -> None:
    priv_a = _checkpoint(tmp_path, 2 * PAGE, "ind_priv_a")
    priv_b = _checkpoint(tmp_path, 2 * PAGE, "ind_priv_b")
    pin_a = _checkpoint(tmp_path, 2 * PAGE, "ind_pin_a")
    pin_b = _checkpoint(tmp_path, 2 * PAGE, "ind_pin_b")

    manager = PinManager(4 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    # Fill Tier 2b with 4*PAGE via demotion and hold active pageable leases on both copies.
    with manager.acquire([priv_a, priv_b]):
        pass
    manager.max_pinned_bytes = 0
    assert manager.stats.private_copy_bytes == 4 * PAGE
    lease_2b = manager.acquire([priv_a, priv_b], pin=False)
    try:
        # Restore max_pinned_bytes=4*PAGE; leased Tier 2b must NOT shrink Tier 2a headroom.
        manager.max_pinned_bytes = 4 * PAGE
        with manager.acquire([pin_a, pin_b]) as lease_2a:
            assert lease_2a.registered_bytes == 4 * PAGE
            assert manager.stats.copy_bytes == 4 * PAGE
            assert manager.stats.private_copy_bytes == 4 * PAGE
    finally:
        lease_2b.close()
        manager.clear()

    # max_pinned_bytes=None + finite max_private_bytes=2*PAGE bounds Tier 2b independently.
    unbounded_pin = PinManager(None, max_private_bytes=2 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    with unbounded_pin.acquire([priv_a, priv_b]):
        pass
    assert unbounded_pin.stats.copy_bytes == 4 * PAGE
    unbounded_pin.max_pinned_bytes = 0
    assert unbounded_pin.stats.private_copy_bytes == 2 * PAGE
    unbounded_pin.clear()
    assert backend.registered == {}


def test_oversized_empty_tier2a_slab_trimmed_when_avail_2a_tightens(
    backend: FakeBackend, tmp_path,
) -> None:
    ckpt_seed = _checkpoint(tmp_path, 4 * PAGE, "seed_4p")
    ckpt_small = _checkpoint(tmp_path, 2 * PAGE, "small_2p")
    (in_place,) = _tensors((0, 2 * PAGE))
    (in_place_extra,) = _tensors((0, 2 * PAGE))

    manager = PinManager(
        6 * PAGE,
        max_private_bytes=0,
        slab_bytes=4 * PAGE,
        bounce_slots=0,
        backend=backend,
    )
    try:
        with manager.acquire([ckpt_seed]):
            pass
        assert manager.stats.copy_bytes == 4 * PAGE

        with manager.acquire([in_place]) as in_place_lease:
            assert in_place_lease.registered_bytes == 2 * PAGE
            # Evict the idle 4*PAGE Tier 2a entry; its 4*PAGE slab remains open and empty.
            assert manager._evict_one_pinned_idle(protected=frozenset())
            assert manager.stats.registrations == 1
            assert manager.stats.copy_bytes == 4 * PAGE

            # Acquire 2*PAGE in-place so avail_2a shrinks to 2*PAGE < 4*PAGE; the oversized
            # empty 4*PAGE slab is trimmed and small_2p allocates a 2*PAGE slab.
            with manager.acquire([in_place_extra]), manager.acquire([ckpt_small]) as ckpt_lease:
                assert ckpt_lease.registered_bytes == 2 * PAGE
                assert manager.stats.copy_bytes == 2 * PAGE
                assert manager.stats.pinned_bytes == 6 * PAGE
    finally:
        manager.clear()
    assert backend.registered == {}


def test_concurrent_pin_budget_updates_do_not_permanently_cap_tier2a(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "race_2a")
    (in_place,) = _tensors((0, 2 * PAGE))
    manager = PinManager(4 * PAGE, max_private_bytes=0, slab_bytes=2 * PAGE, backend=backend)
    try:
        lease = manager.acquire([in_place])
        manager.max_pinned_bytes = 0
        entered, release = threading.Event(), threading.Event()
        orig_evict = manager._evict_pinned_to_fit

        def paused_evict(target_pinned: int | None, *, protected=frozenset()) -> bool:
            if target_pinned == 0 and not entered.is_set():
                entered.set()
                assert release.wait(5)
            return orig_evict(target_pinned, protected=protected)

        monkeypatch.setattr(manager, "_evict_pinned_to_fit", paused_evict)
        t_close = threading.Thread(target=lease.close)
        t_raise = threading.Thread(target=setattr, args=(manager, "max_pinned_bytes", 4 * PAGE))
        t_close.start()
        assert entered.wait(5)
        t_raise.start()
        t_raise.join(5)
        release.set()
        t_close.join(5)
        monkeypatch.undo()
        assert manager.max_pinned_bytes == 4 * PAGE
        assert manager._tier2a.max_bytes is None
        with manager.acquire([ckpt]) as ckpt_lease:
            assert ckpt_lease.registered_bytes == 2 * PAGE
    finally:
        monkeypatch.undo()
        manager.clear()
    assert backend.registered == {}


def test_concurrent_private_budget_updates_do_not_permanently_cap_tier2b(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt2 = _checkpoint(tmp_path, 2 * PAGE, "race_2b")
    other = _checkpoint(tmp_path, 2 * PAGE, "race_2b_other")
    manager2 = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        with manager2.acquire([ckpt2]):
            pass
        manager2.max_pinned_bytes = 0
        assert manager2.stats.private_copy_bytes == 2 * PAGE

        entered2, release2 = threading.Event(), threading.Event()
        orig_trim = manager2._evict_private_to_fit

        def paused_trim(target_2b: int) -> bool:
            if target_2b == 0 and not entered2.is_set():
                entered2.set()
                assert release2.wait(5)
            return orig_trim(target_2b)

        monkeypatch.setattr(manager2, "_evict_private_to_fit", paused_trim)
        t_zero = threading.Thread(target=setattr, args=(manager2, "max_private_bytes", 0))
        t_restore = threading.Thread(target=setattr, args=(manager2, "max_private_bytes", 4 * PAGE))
        t_zero.start()
        assert entered2.wait(5)
        t_restore.start()
        t_restore.join(5)
        release2.set()
        t_zero.join(5)
        monkeypatch.undo()
        assert manager2.max_private_bytes == 4 * PAGE
        assert manager2._tier2b.max_bytes is None

        manager2.max_pinned_bytes = 2 * PAGE
        with manager2.acquire([ckpt2]):
            pass
        with manager2.acquire([other]):
            pass
        assert manager2.stats.private_copy_bytes == 2 * PAGE
    finally:
        monkeypatch.undo()
        manager2.clear()
    assert backend.registered == {}


def test_bounce_ring_refused_error_does_not_evict_idle_registrations(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    idle_ckpt = _checkpoint(tmp_path, 64 * 1024, "bounce_refused_idle")
    (idle_anon,) = _tensors((0, 64 * 1024))
    manager = PinManager(
        512 * 1024,
        slab_bytes=64 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        backend=backend,
    )
    try:
        with manager.acquire([idle_ckpt, idle_anon]):
            pass
        assert manager.stats.copy_bytes == 64 * 1024
        assert manager.stats.registrations == 2

        orig_reg = backend.register

        def refuse_bounce(pointer: int, size: int) -> bool:
            if size == 128 * 1024:
                raise HostRegistrationRefusedError("registration", 1)
            return orig_reg(pointer, size)

        monkeypatch.setattr(backend, "register", refuse_bounce)
        assert manager._get_or_create_bounce_ring() is None
        monkeypatch.undo()

        assert backend.unregister_calls == []
        assert manager.stats.copy_bytes == 64 * 1024
        assert manager.stats.registrations == 2
        assert manager.stats.registration_failures == 1
        assert manager.stats.bounce_bytes == 0
    finally:
        monkeypatch.undo()
        manager.clear()
    assert backend.registered == {}


def test_concurrent_nonzero_max_private_bytes_shrink_during_demotion(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "demote_shrink")
    manager = PinManager(4 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=4 * PAGE, backend=backend)
    try:
        with manager.acquire([ckpt]):
            pass
        assert manager.stats.copy_bytes == 4 * PAGE

        entered, release = threading.Event(), threading.Event()
        orig_u8 = ArenaAllocation.as_uint8_tensor

        def paused_u8(self_alloc: ArenaAllocation) -> torch.Tensor:
            if self_alloc._arena is manager._tier2b and not entered.is_set():
                entered.set()
                assert release.wait(5)
            return orig_u8(self_alloc)

        monkeypatch.setattr(ArenaAllocation, "as_uint8_tensor", paused_u8)
        t_demote = threading.Thread(target=setattr, args=(manager, "max_pinned_bytes", 0))
        t_shrink_priv = threading.Thread(target=setattr, args=(manager, "max_private_bytes", 2 * PAGE))
        t_demote.start()
        assert entered.wait(5)
        t_shrink_priv.start()
        t_shrink_priv.join(5)
        release.set()
        t_demote.join(5)
        monkeypatch.undo()

        assert manager.max_private_bytes == 2 * PAGE
        assert manager.stats.copy_bytes == 0
        assert manager.stats.private_copy_bytes <= 2 * PAGE
    finally:
        monkeypatch.undo()
        manager.clear()
    assert backend.registered == {}


def test_concurrent_pin_budget_shrink_does_not_strand_empty_tier2a_slabs(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _checkpoint(tmp_path, 4 * PAGE, "strand_2a_a")
    b = _checkpoint(tmp_path, 4 * PAGE, "strand_2a_b")
    manager = PinManager(8 * PAGE, max_private_bytes=0, slab_bytes=4 * PAGE, bounce_slots=0, backend=backend)
    try:
        with manager.acquire([a, b]):
            pass
        assert manager.stats.copy_bytes == 8 * PAGE

        entered, release = threading.Event(), threading.Event()
        orig_release = ArenaAllocation.release

        def paused_release(self_alloc: ArenaAllocation) -> None:
            if self_alloc._arena is manager._tier2a and not entered.is_set():
                entered.set()
                assert release.wait(5)
            orig_release(self_alloc)

        monkeypatch.setattr(ArenaAllocation, "release", paused_release)
        t_shrink = threading.Thread(target=setattr, args=(manager, "max_pinned_bytes", 4 * PAGE))
        t_zero = threading.Thread(target=setattr, args=(manager, "max_pinned_bytes", 0))
        t_shrink.start()
        assert entered.wait(5)
        t_zero.start()
        t_zero.join(5)
        release.set()
        t_shrink.join(5)
        monkeypatch.undo()

        assert manager.stats.copy_bytes == 0
        assert backend.registered == {}
    finally:
        monkeypatch.undo()
        manager.clear()


def test_concurrent_private_budget_shrink_does_not_strand_empty_tier2b_slabs(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _checkpoint(tmp_path, 4 * PAGE, "strand_2b_a")
    b = _checkpoint(tmp_path, 4 * PAGE, "strand_2b_b")
    manager = PinManager(8 * PAGE, max_private_bytes=8 * PAGE, slab_bytes=4 * PAGE, bounce_slots=0, backend=backend)
    try:
        with manager.acquire([a, b]):
            pass
        manager.max_pinned_bytes = 0
        assert manager.stats.private_copy_bytes == 8 * PAGE

        entered, release = threading.Event(), threading.Event()
        orig_release = ArenaAllocation.release

        def paused_release(self_alloc: ArenaAllocation) -> None:
            if self_alloc._arena is manager._tier2b and not entered.is_set():
                entered.set()
                assert release.wait(5)
            orig_release(self_alloc)

        monkeypatch.setattr(ArenaAllocation, "release", paused_release)
        t_shrink = threading.Thread(target=setattr, args=(manager, "max_private_bytes", 4 * PAGE))
        t_zero = threading.Thread(target=setattr, args=(manager, "max_private_bytes", 0))
        t_shrink.start()
        assert entered.wait(5)
        t_zero.start()
        t_zero.join(5)
        release.set()
        t_shrink.join(5)
        monkeypatch.undo()

        assert manager.stats.private_copy_bytes == 0
        assert manager._tier2b.reserved_bytes == 0
    finally:
        monkeypatch.undo()
        manager.clear()


def _make_file_tensor(
    tmp_path: Path,
    expected: torch.Tensor,
    name: str = "ft",
    *,
    offset_pad: int = 0,
    tail_pad: int = 0,
) -> tuple[FileTensor, Path]:
    """Write ``expected`` into a raw binary file and return a contiguous :class:`FileTensor`."""
    contig = expected.detach().cpu().contiguous()
    raw = ctypes.string_at(contig.data_ptr(), contig.nbytes) if contig.nbytes > 0 else b""
    path = tmp_path / f"{name}.bin"
    path.write_bytes(b"\xaa" * offset_pad + raw + b"\xbb" * tail_pad)
    with path.open("rb") as f:
        ref = FileRef.from_fd(path, f.fileno())
    ft = FileTensor(
        slice=FileSlice(ref, offset_pad, contig.nbytes),
        dtype=contig.dtype,
        shape=tuple(contig.shape),
    )
    return ft, path


def _file_tensor_transfer_cpu(manager: PinManager, ft: FileTensor) -> torch.Tensor:
    dst = torch.empty(ft.shape, dtype=ft.dtype, device="cpu")
    manager.transfer(dst, ft, non_blocking=False)
    return dst


def _install_buffered_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []
    orig_read = file_tensor_module._read_opened_exact

    def spy_read(handle, file_offset: int, target: memoryview) -> None:
        calls.append((file_offset, len(target)))
        orig_read(handle, file_offset, target)

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", spy_read)
    return calls


def test_file_tensor_tier2a_demotion_promotion_and_pin_false_warm_reuse(
    backend: FakeBackend,
    direct_reads: list[tuple[int, int]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_a = torch.arange(2 * PAGE // 4, dtype=torch.float32).reshape(4, -1)
    expected_b = torch.arange(2 * PAGE // 2, dtype=torch.bfloat16).reshape(8, -1)
    ft_a, _ = _make_file_tensor(tmp_path, expected_a, "ft_a", offset_pad=64)
    ft_b, _ = _make_file_tensor(tmp_path, expected_b, "ft_b", offset_pad=128)
    buffered_calls = _install_buffered_spy(monkeypatch)

    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        # Fill Tier 2a for ft_a and verify typed transfer without buffered fallback.
        with manager.acquire([ft_a]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (ft_a.nbytes, 0)
            assert manager.stats.copy_bytes == 2 * PAGE and len(direct_reads) == 1
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_a), expected_a, rtol=0, atol=0)

        # pin=False holds warm Tier 2a without new registrations or disk reads.
        direct_reads.clear()
        regs_before = len(backend.register_calls)
        with manager.acquire([ft_a], pin=False) as warm_2a:
            assert (warm_2a.registered_bytes, warm_2a.pageable_bytes) == (ft_a.nbytes, 0)
            assert len(backend.register_calls) == regs_before and direct_reads == []
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_a), expected_a, rtol=0, atol=0)

        # Acquiring ft_b evicts ft_a from Tier 2a and demotes it into Tier 2b.
        with manager.acquire([ft_b]) as lease_b:
            assert lease_b.registered_bytes == ft_b.nbytes
            assert (manager.stats.copy_bytes, manager.stats.private_copy_bytes) == (2 * PAGE, 2 * PAGE)
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_b), expected_b, rtol=0, atol=0)

        # pin=False holds warm Tier 2b copy without requesting registration or reading disk.
        direct_reads.clear()
        regs_before = len(backend.register_calls)
        with manager.acquire([ft_a], pin=False) as warm_2b:
            assert (warm_2b.registered_bytes, warm_2b.pageable_bytes) == (0, ft_a.nbytes)
            assert len(backend.register_calls) == regs_before and direct_reads == []
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_a), expected_a, rtol=0, atol=0)

        # Re-acquiring ft_a with pin=True promotes from Tier 2b in RAM with zero disk reads.
        direct_reads.clear()
        with manager.acquire([ft_a]) as promo:
            assert promo.registered_bytes == ft_a.nbytes
            assert direct_reads == [] and backend.unregister_calls == []
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_a), expected_a, rtol=0, atol=0)
        assert buffered_calls == []
    finally:
        manager.clear()
    assert (manager.stats.pinned_bytes, manager.stats.private_copy_bytes) == (0, 0)
    assert backend.registered == {}


def test_file_tensor_overlapping_slices_and_scalar_bypass_pointer_overlap_checks(
    backend: FakeBackend,
    tmp_path: Path,
) -> None:
    expected = torch.arange(2 * PAGE // 4, dtype=torch.float32).reshape(4, -1)
    expected_scalar = torch.tensor(3.25, dtype=torch.float32)
    ft, _ = _make_file_tensor(tmp_path, expected, "ft_parent", offset_pad=64)
    sub = ft.slice_dim0(1, 3)
    ft_scalar, _ = _make_file_tensor(tmp_path, expected_scalar, "ft_scalar", offset_pad=16)

    manager = PinManager(6 * PAGE, max_private_bytes=0, slab_bytes=2 * PAGE, backend=backend)
    try:
        with manager.acquire([ft, sub, ft_scalar]) as lease:
            assert lease.registered_bytes == ft.nbytes + sub.nbytes + ft_scalar.nbytes
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft), expected, rtol=0, atol=0)
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, sub), expected[1:3], rtol=0, atol=0)
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_scalar), expected_scalar, rtol=0, atol=0)
    finally:
        manager.clear()
    assert backend.registered == {}


def test_file_tensor_shared_range_typed_views_and_forget(
    backend: FakeBackend,
    direct_reads: list[tuple[int, int]],
    tmp_path: Path,
) -> None:
    expected_f32 = torch.arange(2 * PAGE // 4, dtype=torch.float32).reshape(8, -1)
    ft_f32, _ = _make_file_tensor(tmp_path, expected_f32, "shared_range", offset_pad=32)
    ft_u8: FileTensor | None = FileTensor(ft_f32.slice, torch.uint8, (ft_f32.nbytes,))
    ft_reshaped: FileTensor | None = ft_f32.reshape((-1,))
    expected_u8 = expected_f32.view(torch.uint8).reshape(-1)
    file_key = (ft_f32.file_ref, ft_f32.slice.offset, ft_f32.slice.length)

    manager = PinManager(4 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        # Multiple FileTensors over one (FileRef, offset, length) share one Tier 2a entry and deliver typed views.
        with manager.acquire([ft_f32, ft_u8]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (ft_f32.nbytes, 0)
            assert manager.stats.registrations == 1
            assert len(direct_reads) == 1
            assert file_key in manager._file_cache.entries
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_f32), expected_f32, rtol=0, atol=0)
            torch.testing.assert_close(_file_tensor_transfer_cpu(manager, ft_u8), expected_u8, rtol=0, atol=0)
            torch.testing.assert_close(
                _file_tensor_transfer_cpu(manager, ft_reshaped), expected_f32.reshape(-1), rtol=0, atol=0
            )

        # Dropping one view without forget() keeps Tier 2a cached for reuse without re-reading disk.
        ft_u8 = None
        gc.collect()
        direct_reads.clear()
        with manager.acquire([ft_reshaped]):
            assert direct_reads == []
        manager.max_pinned_bytes = 0
        assert manager.stats.copy_bytes == 0
        assert manager.stats.private_copy_bytes == 2 * PAGE
        assert manager._file_cache.entries[file_key].tier is Tier.PRIVATE
        torch.testing.assert_close(
            _file_tensor_transfer_cpu(manager, ft_reshaped), expected_f32.reshape(-1), rtol=0, atol=0
        )

        # Calling forget() while leased waits until close, then frees Tier 2b and trims slabs cleanly.
        assert ft_reshaped is not None
        with manager.acquire([ft_reshaped], pin=False):
            manager.forget([ft_reshaped])
            assert manager.stats.private_copy_bytes == 2 * PAGE
        assert file_key not in manager._file_cache.entries
        assert manager.stats.private_copy_bytes == 0
    finally:
        manager.clear()
    assert backend.registered == {}


class _PausingCpuDestination:
    device = torch.device("cpu")

    def __init__(self, target: torch.Tensor, in_copy: threading.Event, release_copy: threading.Event) -> None:
        self._target = target
        self._in_copy = in_copy
        self._release_copy = release_copy

    def copy_(self, view: torch.Tensor, *, non_blocking: bool) -> None:
        self._in_copy.set()
        assert self._release_copy.wait(timeout=5.0)
        self._target.copy_(view, non_blocking=non_blocking)


def _start_paused_sync_transfer(
    manager: PinManager,
    source: FileTensor,
    target: torch.Tensor,
) -> tuple[threading.Thread, threading.Event, list[BaseException]]:
    in_copy, release_copy = threading.Event(), threading.Event()
    pausing_dst = _PausingCpuDestination(target, in_copy, release_copy)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            manager.transfer(pausing_dst, source, non_blocking=False)  # type: ignore[arg-type]
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    assert in_copy.wait(timeout=5.0)
    return thread, release_copy, errors


def test_file_tensor_empty_is_noop_without_io_or_slab(
    backend: FakeBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_expected = torch.empty((0, 4), dtype=torch.float32)
    empty_ft, path = _make_file_tensor(tmp_path, empty_expected, "empty_ft", offset_pad=16)

    def unexpected_io(*_args, **_kwargs):
        raise AssertionError("Empty FileTensor must not perform file I/O")

    monkeypatch.setattr(file_tensor_module, "open_verified_file_ref", unexpected_io)
    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", unexpected_io)
    monkeypatch.setattr(pin_module, "open_verified_file_ref", unexpected_io)
    monkeypatch.setattr(DirectFileReader, "read_into", unexpected_io)
    monkeypatch.setattr(DirectFileReader, "read_aligned", unexpected_io)

    # Even removing the file on disk does not affect zero-byte transfers/leases.
    path.unlink()

    manager = PinManager(4 * PAGE, backend=backend)
    try:
        for pin_flag in (True, False):
            with manager.acquire([empty_ft], pin=pin_flag) as lease:
                assert (lease.registered_bytes, lease.pageable_bytes) == (0, 0)
                assert manager.stats.registrations == 0
                assert manager.stats.copy_bytes == 0
                assert backend.register_calls == []
                dst = torch.empty((0, 4), dtype=torch.float32)
                manager.transfer(dst, empty_ft, non_blocking=False)
                if torch.cuda.is_available():
                    dst_cuda = torch.empty((0, 4), dtype=torch.float32, device="cuda")
                    manager.transfer(dst_cuda, empty_ft, non_blocking=True)
                    manager.transfer(dst_cuda, empty_ft, non_blocking=False)
                    assert manager.stats.bounce_bytes == 0
        with pytest.raises(RuntimeError, match="size of tensor"):
            manager.transfer(torch.empty((2, 4), dtype=torch.float32), empty_ft, non_blocking=False)
    finally:
        manager.clear()


def test_file_tensor_unconditional_buffered_fallback_cpu_and_short_read_error(
    backend: FakeBackend,
    tmp_path: Path,
) -> None:
    expected = torch.arange(512, dtype=torch.float32).reshape(16, 32)
    ft, _ = _make_file_tensor(tmp_path, expected, "cpu_fallback", offset_pad=24)
    bad_expected = torch.arange(256, dtype=torch.float32)
    bad_ft, bad_path = _make_file_tensor(tmp_path, bad_expected, "cpu_truncated")

    manager = PinManager(0, max_private_bytes=0, bounce_slots=0, backend=backend)
    try:
        with manager.acquire([ft]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (0, ft.nbytes)
            # Contiguous CPU copy.
            dst = torch.empty_like(expected)
            manager.transfer(dst, ft, non_blocking=False)
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)
            # Strided CPU destination.
            strided_buf = torch.zeros((32, 32), dtype=torch.float32)
            manager.transfer(strided_buf[::2], ft, non_blocking=False)
            torch.testing.assert_close(strided_buf[::2], expected, rtol=0, atol=0)
            # Differing dtype CPU destination.
            dst_f16 = torch.empty(expected.shape, dtype=torch.float16)
            manager.transfer(dst_f16, ft, non_blocking=False)
            torch.testing.assert_close(dst_f16, expected.to(torch.float16), rtol=0, atol=0)
        assert backend.register_calls == []

        # Truncate file on disk -> FileRef verification / short read fails loudly with OSError.
        bad_path.write_bytes(b"\x01" * 16)
        with pytest.raises(OSError, match="changed since FileRef"):
            manager.transfer(torch.empty_like(bad_expected), bad_ft, non_blocking=False)

        # PinManager stays healthy for subsequent transfers.
        dst_after = torch.empty_like(expected)
        manager.transfer(dst_after, ft, non_blocking=False)
        torch.testing.assert_close(dst_after, expected, rtol=0, atol=0)
    finally:
        manager.clear()


@CUDA
def test_file_tensor_cuda_bounce_and_ineligible_buffered_fallbacks(tmp_path: Path) -> None:
    big_expected = torch.arange(128 * 1024, dtype=torch.float32)
    big_ft, _ = _make_file_tensor(tmp_path, big_expected, "cuda_big", offset_pad=64)
    small_expected = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    small_ft, _ = _make_file_tensor(tmp_path, small_expected, "cuda_small", offset_pad=32)

    stream = torch.cuda.Stream()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    mgr = PinManager(
        2 * 1024 * 1024,
        max_private_bytes=0,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
    )
    try:
        # Eligible uncached FileTensor -> CUDA streams via PinnedBounceRing with zero Tier 2 RAM.
        dst_big = torch.empty_like(big_expected, device="cuda")
        dst_small = torch.empty_like(small_expected, device="cuda")
        dst_strided = torch.zeros((big_expected.numel() * 2,), dtype=torch.float32, device="cuda")[::2]
        dst_bf16 = torch.empty(big_expected.shape, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with torch.cuda.stream(stream), mgr.acquire([big_ft], pin=False) as lease:
                assert (lease.registered_bytes, lease.pageable_bytes) == (0, big_ft.nbytes)
                mgr.transfer(dst_big, big_ft, non_blocking=True)
                # Small (< min_bounce_bytes), strided dst, and differing dtype fall back unconditionally.
                mgr.transfer(dst_small, small_ft, non_blocking=True)
                mgr.transfer(dst_strided, big_ft, non_blocking=True)
                mgr.transfer(dst_bf16, big_ft, non_blocking=True)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
        stream.synchronize()
        assert mgr.stats.bounce_bytes == 256 * 1024
        assert (mgr.stats.copy_bytes, mgr.stats.private_copy_bytes) == (0, 0)
        torch.testing.assert_close(dst_big.cpu(), big_expected, rtol=0, atol=0)
        torch.testing.assert_close(dst_small.cpu(), small_expected, rtol=0, atol=0)
        torch.testing.assert_close(dst_strided.cpu(), big_expected, rtol=0, atol=0)
        torch.testing.assert_close(dst_bf16.cpu(), big_expected.to(torch.bfloat16), rtol=0, atol=0)

        dst_small.zero_()
        mgr.transfer(dst_small, small_ft, non_blocking=False)
        torch.testing.assert_close(dst_small.cpu(), small_expected, rtol=0, atol=0)
    finally:
        mgr.clear()
    assert mgr.stats.pinned_bytes == 0


@CUDA
@pytest.mark.parametrize(
    ("max_pinned", "bounce_slots", "capacity"),
    [
        (0, 4, None),
        (2 * 1024 * 1024, 0, None),
        (2 * 1024 * 1024, 4, 0),
    ],
    ids=["zero-budget", "zero-bounce-slots", "ring-capacity-exhausted"],
)
def test_file_tensor_cuda_buffered_fallback_when_bounce_unavailable(
    tmp_path: Path,
    max_pinned: int,
    bounce_slots: int,
    capacity: int | None,
) -> None:
    expected = torch.arange(128 * 1024, dtype=torch.float32)
    ft, _ = _make_file_tensor(tmp_path, expected, "cuda_no_bounce", offset_pad=64)
    fake_backend = FakeBackend() if capacity is not None else None
    if fake_backend is not None:
        fake_backend.capacity = capacity

    stream = torch.cuda.Stream()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    mgr = PinManager(
        max_pinned,
        max_private_bytes=0,
        bounce_slots=bounce_slots,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=fake_backend,
    )
    try:
        dst = torch.empty_like(expected, device="cuda")
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with torch.cuda.stream(stream):
                mgr.transfer(dst, ft, non_blocking=True)
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
        stream.synchronize()
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        assert (mgr.stats.pinned_bytes, mgr.stats.bounce_bytes) == (0, 0)
    finally:
        mgr.clear()


@CUDA
def test_file_tensor_cuda_short_read_after_queued_bounce_chunks_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = torch.arange(256 * 1024, dtype=torch.uint8)
    ft, _ = _make_file_tensor(tmp_path, expected, "bounce_short_read")
    good_expected = torch.arange(128 * 1024, dtype=torch.uint8)
    good_ft, _ = _make_file_tensor(tmp_path, good_expected, "bounce_good")

    manager = PinManager(
        1024 * 1024,
        max_private_bytes=0,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
    )
    orig_read_aligned = DirectFileReader.read_aligned
    chunk_calls = 0
    lock = threading.Lock()

    def fail_on_later_chunk(self: DirectFileReader, file, aligned_offset, aligned_length, min_required_bytes, dst):
        nonlocal chunk_calls
        if file == ft.file_ref:
            with lock:
                chunk_calls += 1
                idx = chunk_calls
            if idx >= 2 and aligned_offset > 0:
                raise OSError(f"injected short payload read at offset {aligned_offset}")
        return orig_read_aligned(self, file, aligned_offset, aligned_length, min_required_bytes, dst)

    stream = torch.cuda.Stream()
    delay_a = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    delay_b = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    try:
        dst = torch.zeros_like(expected, device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(4):
                delay_a = delay_a @ delay_b
            with monkeypatch.context() as patch:
                patch.setattr(DirectFileReader, "read_aligned", fail_on_later_chunk)
                with pytest.raises(OSError, match="injected short payload read"):
                    manager.transfer(dst, ft, non_blocking=True)
        # Chunk 0 queued DMA on delayed stream and finished syncing before raising -> chunk 0 bytes landed.
        torch.testing.assert_close(dst[: 64 * 1024].cpu(), expected[: 64 * 1024], rtol=0, atol=0)
        assert chunk_calls >= 2
        ring = manager._cleanup.bounce_ring
        assert ring is not None and ring._active_ops == 0 and ring._checked_out == 0

        # Subsequent valid transfer succeeds cleanly on the same manager and ring.
        dst_good = torch.empty_like(good_expected, device="cuda")
        manager.transfer(dst_good, good_ft, non_blocking=False)
        torch.testing.assert_close(dst_good.cpu(), good_expected, rtol=0, atol=0)
    finally:
        manager.clear()
    assert manager.stats.pinned_bytes == 0
    assert manager.stats.bounce_bytes == 0


@CUDA
def test_file_tensor_cuda_tier2a_and_tier2b_leased_transfers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = torch.arange(128 * 1024, dtype=torch.float32).reshape(256, 512)
    other = torch.arange(128 * 1024, dtype=torch.float32)
    ft, _ = _make_file_tensor(tmp_path, expected, "cuda_tier2_ft", offset_pad=64)
    ft_reshaped = ft.reshape((-1,))
    ft_other, _ = _make_file_tensor(tmp_path, other, "cuda_tier2_other")
    buffered_calls = _install_buffered_spy(monkeypatch)

    stream = torch.cuda.Stream()
    mgr = PinManager(
        ft.nbytes + 256 * 1024,
        max_private_bytes=2 * ft.nbytes,
        slab_bytes=ft.nbytes,
        bounce_slots=4,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
    )
    try:
        dst = torch.empty_like(expected, device="cuda")
        dst_flat = torch.empty(expected.numel(), dtype=torch.float32, device="cuda")
        # Tier 2a leased async transfer synchronizes BEFORE exiting its PinLease.
        with torch.cuda.stream(stream), mgr.acquire([ft]) as lease:
            assert lease.registered_bytes == ft.nbytes
            mgr.transfer(dst, ft, non_blocking=True)
            mgr.transfer(dst_flat, ft_reshaped, non_blocking=True)
            stream.synchronize()
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(dst_flat.cpu(), expected.reshape(-1), rtol=0, atol=0)

        # Idle Tier 2a async transfer without a lease is rejected loudly.
        with pytest.raises(RuntimeError, match="outside a lease"):
            mgr.transfer(dst, ft, non_blocking=True)

        # Demote ft into Tier 2b and verify leased pin=False CUDA transfer reads Tier 2b without buffered fallback.
        with mgr.acquire([ft_other]):
            pass
        assert mgr.stats.private_copy_bytes >= ft.nbytes
        with torch.cuda.stream(stream), mgr.acquire([ft], pin=False) as lease_2b:
            dst.zero_()
            assert (lease_2b.registered_bytes, lease_2b.pageable_bytes) == (0, ft.nbytes)
            mgr.transfer(dst, ft, non_blocking=True)
            stream.synchronize()
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        assert buffered_calls == []
    finally:
        mgr.clear()
    assert mgr.stats.pinned_bytes == 0
    assert mgr.stats.private_copy_bytes == 0


@CUDA
def test_file_tensor_paused_sync_transfer_does_not_authorize_unleased_async_cuda(
    tmp_path: Path,
) -> None:
    expected = torch.arange(2 * PAGE // 4, dtype=torch.float32)
    ft1, _ = _make_file_tensor(tmp_path, expected, "sync_auth_guard")
    ft2 = FileTensor(ft1.slice, ft1.dtype, ft1.shape)

    manager = PinManager(4 * PAGE, max_private_bytes=0, slab_bytes=2 * PAGE)
    sync_dst = torch.zeros_like(expected)
    cuda_dst = torch.empty_like(expected, device="cuda")
    try:
        with manager.acquire([ft1], pin=True):
            pass

        thread, release_copy, errors = _start_paused_sync_transfer(manager, ft1, sync_dst)
        try:
            # Active transient sync hold increments reg.leases but NOT reg.pin_leases.
            with pytest.raises(RuntimeError, match="outside a lease"):
                manager.transfer(cuda_dst, ft2, non_blocking=True)
        finally:
            release_copy.set()
            thread.join(timeout=5.0)
            assert not thread.is_alive()
        assert not errors
        torch.testing.assert_close(sync_dst, expected, rtol=0, atol=0)
    finally:
        manager.clear()


def _demote_file_tensor_to_tier2b(manager: PinManager, ft: FileTensor, tmp_path: Path) -> None:
    evictor, _ = _make_file_tensor(tmp_path, torch.arange(2 * PAGE // 4, dtype=torch.float32) + 10.0, "tier2b_evictor")
    with manager.acquire([ft], pin=True):
        pass
    with manager.acquire([evictor], pin=True):
        pass


@CUDA
def test_file_tensor_cuda_buffered_fallback_verify_chunked_and_staging_lifetime(
    tmp_path: Path,
) -> None:
    # 1. Tampered huge FileTensor fails verify_fd BEFORE allocating staging buffer.
    tiny = tmp_path / "tampered_huge.bin"
    tiny.write_bytes(b"ABCD")
    st = tiny.stat()
    huge_ref = FileRef(
        path=tiny,
        dev=st.st_dev,
        ino=st.st_ino,
        size=1 << 40,
        mtime_ns=st.st_mtime_ns,
        ctime_ns=st.st_ctime_ns,
    )
    huge_ft = FileTensor(FileSlice(huge_ref, 0, 1 << 40), torch.uint8, (1 << 40,))
    pm = PinManager(0, max_private_bytes=0, bounce_slots=0)
    try:
        with pytest.raises(OSError, match="size 4 !="):
            pm.transfer(torch.empty((1,), dtype=torch.uint8, device="cuda"), huge_ft, non_blocking=False)

        # 2. Asynchronous buffered fallback preserves staging until stream event completes & reap/clear runs.
        nbytes = 5 * 1024 * 1024 + 7  # 2 chunks (<= 8 MiB) runs sync-free under set_sync_debug_mode("error")
        payload_5m = torch.frombuffer(bytearray(random.Random(101).randbytes(nbytes)), dtype=torch.uint8).clone()
        ft_5m, _ = _make_file_tensor(tmp_path, payload_5m, "fb_5m", offset_pad=13)
        dst_5m = torch.empty_like(payload_5m, device="cuda")

        stream = torch.cuda.Stream()
        delay_a = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
        delay_b = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
        prev_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with torch.cuda.stream(stream):
                for _ in range(8):
                    delay_a = delay_a @ delay_b
                pm.transfer(dst_5m, ft_5m, non_blocking=True)
                assert 1 <= len(pm._cleanup.pending_staging) <= 2
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
        stream.synchronize()
        torch.testing.assert_close(dst_5m.cpu(), payload_5m, rtol=0, atol=0)
        pm._reap_completed_staging()
        assert not pm._cleanup.pending_staging

        # 3. > 8 MiB (3 chunks) exercises sliding-window chunk reuse + clear() drain.
        nbytes_9m = 9 * 1024 * 1024 + 5
        payload_9m = torch.frombuffer(bytearray(random.Random(202).randbytes(nbytes_9m)), dtype=torch.uint8).clone()
        ft_9m, _ = _make_file_tensor(tmp_path, payload_9m, "fb_9m", offset_pad=3)
        dst_9m = torch.empty_like(payload_9m, device="cuda")
        with torch.cuda.stream(stream):
            pm.transfer(dst_9m, ft_9m, non_blocking=True)
        assert len(pm._cleanup.pending_staging) <= 2
    finally:
        pm.clear()
    assert not pm._cleanup.pending_staging
    torch.testing.assert_close(dst_9m.cpu(), payload_9m, rtol=0, atol=0)


def test_codex1_four_thread_same_key_in_flight_event_stress(
    backend: FakeBackend,
    tmp_path: Path,
) -> None:
    ckpt = _checkpoint(tmp_path, 2 * PAGE, "stress_event_ckpt")
    (anon,) = _tensors((0, PAGE))
    manager = PinManager(8 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    errors: list[BaseException] = []
    try:
        for _ in range(15):
            barrier = threading.Barrier(4)

            def worker(idx: int, b: threading.Barrier = barrier) -> None:
                try:
                    b.wait(timeout=5)
                    with manager.acquire([ckpt, anon], pin=(idx % 2 == 0)) as lease:
                        assert lease.registered_bytes + lease.pageable_bytes == 3 * PAGE
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)
                assert not t.is_alive()
            assert not errors, errors
            manager.forget([ckpt, anon])
            assert manager.stats.pinned_bytes == 0
    finally:
        manager.clear()
    assert backend.registered == {}


def test_codex2_clear_does_not_deadlock_background_bounce_and_foreground_relay(
    backend: FakeBackend,
) -> None:
    from piper_offload import _transfer_priority as transfer_priority

    manager = PinManager(
        8 * 64 * 1024,
        bounce_slots=2,
        bounce_slot_bytes=64 * 1024,
        min_bounce_bytes=64 * 1024,
        backend=backend,
    )
    ring = manager._get_or_create_bounce_ring()
    assert ring is not None
    (relay_buf,) = _tensors((0, 64 * 1024))
    dev = torch.device("cuda", 0)
    fg_entered = threading.Event()
    fg_release = threading.Event()
    bg_in_ring = threading.Event()
    errors: list[BaseException] = []

    def fg_relay() -> None:
        try:
            with transfer_priority.foreground_transfer(dev):
                fg_entered.set()
                assert fg_release.wait(timeout=5)
                with manager.acquire([relay_buf], pin=True) as lease:
                    assert lease.registered_bytes == 64 * 1024
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def bg_worker() -> None:
        try:
            with transfer_priority.background_transfers(), ring.use() as ok:
                assert ok
                bg_in_ring.set()
                transfer_priority.wait_for_foreground_if_background(dev)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    fg_t = threading.Thread(target=fg_relay)
    bg_t = threading.Thread(target=bg_worker)
    clear_t = threading.Thread(target=manager.clear)
    try:
        fg_t.start()
        assert fg_entered.wait(timeout=5)
        bg_t.start()
        assert bg_in_ring.wait(timeout=5)
        clear_t.start()
        time.sleep(0.03)
        fg_release.set()
        fg_t.join(timeout=5)
        bg_t.join(timeout=5)
        clear_t.join(timeout=5)
        assert not fg_t.is_alive() and not bg_t.is_alive() and not clear_t.is_alive()
        assert not errors, errors
        assert manager.stats.bounce_bytes == 0
    finally:
        fg_release.set()
        manager.clear()
    assert backend.registered == {}


def test_codex3_oversized_checkpoint_span_does_not_evict_idle_cache(
    backend: FakeBackend,
    tmp_path: Path,
) -> None:
    idle_ckpt = _checkpoint(tmp_path, 2 * PAGE, "idle_small")
    oversized_ckpt = _checkpoint(tmp_path, 3 * PAGE, "oversized_big")
    manager = PinManager(2 * PAGE, max_private_bytes=0, slab_bytes=2 * PAGE, bounce_slots=0, backend=backend)
    try:
        with manager.acquire([idle_ckpt]):
            pass
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.registrations == 1

        with manager.acquire([oversized_ckpt]) as lease:
            assert (lease.registered_bytes, lease.pageable_bytes) == (0, 3 * PAGE)
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.registrations == 1
        assert backend.unregister_calls == []
    finally:
        manager.clear()
    assert backend.registered == {}


def test_concurrent_pin_false_waits_on_in_flight_tier2b_to_tier2a_promotion(
    backend: FakeBackend, direct_reads, tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "promo_wait_first")
    second = _checkpoint(tmp_path, 2 * PAGE, "promo_wait_second")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    try:
        for item in (first, second):
            with manager.acquire([item]):
                pass
        priv_entry = manager._file_cache.entries[_file_range_key(first)]
        assert manager.stats.private_copy_bytes == 2 * PAGE and priv_entry.tier is Tier.PRIVATE

        entered, release = threading.Event(), threading.Event()
        orig_u8 = ArenaAllocation.as_uint8_tensor

        def paused_promote_copy(self_alloc: ArenaAllocation) -> torch.Tensor:
            if self_alloc is priv_entry.alloc and not entered.is_set():
                entered.set()
                assert release.wait(5)
            return orig_u8(self_alloc)

        pageable_results: list[tuple[int, int, torch.Tensor]] = []
        errors: list[BaseException] = []

        def concurrent_pin_false() -> None:
            try:
                with manager.acquire([first], pin=False) as lease:
                    pageable_results.append(
                        (lease.registered_bytes, lease.pageable_bytes, _transferred(manager, first))
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        monkeypatch.setattr(ArenaAllocation, "as_uint8_tensor", paused_promote_copy)
        t_promote = threading.Thread(target=lambda: manager.acquire([first]).close())
        t_promote.start()
        assert entered.wait(5)

        t_waiter = threading.Thread(target=concurrent_pin_false)
        t_waiter.start()
        time.sleep(0.03)
        assert t_waiter.is_alive()

        direct_reads.clear()
        release.set()
        t_promote.join(5)
        t_waiter.join(5)
        monkeypatch.undo()

        assert not errors and len(pageable_results) == 1
        assert pageable_results[0][:2] == (2 * PAGE, 0)
        torch.testing.assert_close(pageable_results[0][2], first.read_cpu())
        assert direct_reads == [] and manager.stats.copy_bytes == manager.stats.private_copy_bytes == 2 * PAGE
        assert manager._file_cache.entries[_file_range_key(first)].tier is Tier.PINNED
        assert manager._file_cache.entries[_file_range_key(second)].tier is Tier.PRIVATE
    finally:
        monkeypatch.undo()
        manager.clear()
    assert backend.registered == {}


def test_concurrent_fast_acquire_during_tier2a_demotion_aborts_demote_cleanly(
    backend: FakeBackend, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _checkpoint(tmp_path, 2 * PAGE, "demote_race_first")
    manager = PinManager(2 * PAGE, max_private_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend)
    key = _file_range_key(first)
    try:
        with manager.acquire([first]):
            pass
        entry = manager._file_cache.entries[key]
        orig_demote = manager._file_cache.demote_to_private_alloc
        entered, release = threading.Event(), threading.Event()
        reacquired: list[PinLease] = []

        def paused_demote(alloc_2a, size: int, *, max_private_bytes, evict_one_private):
            entered.set()
            assert release.wait(5)
            return orig_demote(
                alloc_2a,
                size,
                max_private_bytes=max_private_bytes,
                evict_one_private=evict_one_private,
            )

        monkeypatch.setattr(manager._file_cache, "demote_to_private_alloc", paused_demote)
        t_shrink = threading.Thread(target=setattr, args=(manager, "max_pinned_bytes", 0))
        t_shrink.start()
        assert entered.wait(5)

        # Fast-path acquire takes an active pin lease while demote_to_private_alloc is mid-copy.
        reacquired.append(manager.acquire([first]))
        release.set()
        t_shrink.join(5)
        monkeypatch.undo()

        # Demotion aborted cleanly; entry remains PINNED while lease is open.
        assert entry.tier is Tier.PINNED
        assert entry.leases == 1 and entry.pin_leases == 1
        assert manager.stats.copy_bytes == 2 * PAGE
        assert manager.stats.private_copy_bytes == 0
        torch.testing.assert_close(_transferred(manager, first), first.read_cpu())

        # Closing the reacquired lease enforces max_pinned_bytes=0 and demotes to Tier 2b cleanly.
        reacquired.pop().close()
        assert manager.stats.copy_bytes == 0
        assert manager.stats.private_copy_bytes == 2 * PAGE
        assert manager._file_cache.entries[key].tier is Tier.PRIVATE
    finally:
        for lease in reacquired:
            lease.close()
        monkeypatch.undo()
        manager.clear()
    assert backend.registered == {}


class _PausingUnregisterBackend(FakeBackend):
    """Fake backend that rejects double-registration and can pause or interrupt unregisters."""

    def __init__(
        self, target_ptr: int, *, error_factory: Callable[[], BaseException] | None = None
    ) -> None:
        super().__init__()
        self.target_ptr = target_ptr
        self.pause_unregister = False
        self._error_factory = error_factory
        self.entered = threading.Event()
        self.release = threading.Event()

    def register(self, pointer: int, size: int) -> bool:
        if pointer in self.registered:
            raise HostRegistrationError("already registered", 700)
        return super().register(pointer, size)

    def unregister(self, pointer: int) -> None:
        if pointer == self.target_ptr:
            if self.pause_unregister:
                self.pause_unregister = False
                self.entered.set()
                assert self.release.wait(5)
            if self._error_factory is not None:
                factory = self._error_factory
                self._error_factory = None
                raise factory()
        super().unregister(pointer)


def _run_paused_unregister_race(
    manager: PinManager,
    backend: _PausingUnregisterBackend,
    tensor: torch.Tensor,
    trigger_fn,
    *,
    expect_interrupt: bool = False,
) -> tuple[list[tuple[int, int]], list[str]]:
    backend.pause_unregister = True
    caught: list[str] = []
    errors: list[BaseException] = []
    reacquired: list[tuple[int, int]] = []

    def run_trigger() -> None:
        try:
            trigger_fn()
        except KeyboardInterrupt as exc:
            if expect_interrupt:
                caught.append("KeyboardInterrupt")
            else:
                errors.append(exc)
        except BaseException as exc:
            errors.append(exc)

    def run_reacquire() -> None:
        try:
            with manager.acquire([tensor]) as lease:
                reacquired.append((lease.registered_bytes, lease.pageable_bytes))
                torch.testing.assert_close(_transferred(manager, tensor), tensor)
        except BaseException as exc:
            errors.append(exc)

    t_drop = threading.Thread(target=run_trigger)
    t_drop.start()
    assert backend.entered.wait(5)

    t_acq = threading.Thread(target=run_reacquire)
    t_acq.start()
    time.sleep(0.03)
    assert t_acq.is_alive()

    backend.release.set()
    t_drop.join(5)
    t_acq.join(5)
    assert not t_drop.is_alive() and not t_acq.is_alive()
    assert not errors
    return reacquired, caught


@pytest.mark.parametrize("trigger", ["forget", "clear", "eviction"])
def test_reacquire_waits_for_concurrent_unregister_in_forget_clear_and_eviction(trigger: str) -> None:
    (tensor,) = _tensors((0, PAGE))
    (filler,) = _tensors((0, PAGE))
    (other,) = _tensors((0, PAGE))
    tensor.fill_(7)
    filler.fill_(8)
    other.fill_(9)
    target_ptr = tensor.untyped_storage().data_ptr()
    backend = _PausingUnregisterBackend(target_ptr)
    manager = PinManager(2 * PAGE, max_private_bytes=0, backend=backend)

    def trigger_eviction() -> None:
        with manager.acquire([other]) as lease:
            assert lease.registered_bytes == PAGE

    triggers = {
        "forget": lambda: manager.forget([tensor]),
        "clear": manager.clear,
        "eviction": trigger_eviction,
    }
    try:
        with manager.acquire([tensor]) as lease:
            assert lease.registered_bytes == PAGE
        if trigger == "eviction":
            # Filler is newer in LRU, so acquiring other evicts tensor while leaving filler evictable.
            with manager.acquire([filler]) as lease:
                assert lease.registered_bytes == PAGE
        assert target_ptr in backend.registered

        reacquired, _ = _run_paused_unregister_race(manager, backend, tensor, triggers[trigger])
        assert reacquired == [(PAGE, 0)]
        assert target_ptr in backend.registered
    finally:
        backend.release.set()
        manager.clear()
    assert backend.registered == {}


def test_interrupted_unregister_wakes_waiter_and_drains_before_reacquire() -> None:
    (tensor,) = _tensors((0, PAGE))
    tensor.fill_(5)
    target_ptr = tensor.untyped_storage().data_ptr()
    backend = _PausingUnregisterBackend(target_ptr, error_factory=KeyboardInterrupt)
    manager = PinManager(2 * PAGE, max_private_bytes=0, backend=backend)
    try:
        with manager.acquire([tensor]) as lease:
            assert lease.registered_bytes == PAGE

        reacquired, caught = _run_paused_unregister_race(
            manager, backend, tensor, manager.clear, expect_interrupt=True
        )
        assert caught == ["KeyboardInterrupt"]
        assert reacquired == [(PAGE, 0)]
        assert target_ptr in backend.registered
        assert len(manager._cleanup.pending_unregisters) == 0
    finally:
        backend.release.set()
        manager.clear()
    assert backend.registered == {}


def test_interrupted_unregister_retained_in_cleanup_state_and_finalized_on_gc() -> None:
    def run_isolated(fail_on_gc: bool) -> tuple[weakref.ref[PinManager], FakeBackend, int, int]:
        (tensor,) = _tensors((0, PAGE))
        storage = tensor.untyped_storage()
        target_ptr = storage.data_ptr()
        storage_id = id(storage)
        del storage
        backend = _PausingUnregisterBackend(target_ptr, error_factory=KeyboardInterrupt)
        if fail_on_gc:
            backend.unregister_errors.add(target_ptr)
        mgr = PinManager(2 * PAGE, max_private_bytes=0, backend=backend)
        with mgr.acquire([tensor]) as lease:
            assert lease.registered_bytes == PAGE
        interrupted = False
        try:
            mgr.clear()
        except KeyboardInterrupt:
            interrupted = True
        assert interrupted
        assert len(mgr._cleanup.pending_unregisters) == 1
        assert target_ptr in backend.registered
        return weakref.ref(mgr), backend, target_ptr, storage_id

    mgr_ref, ok_backend, ok_ptr, _ = run_isolated(fail_on_gc=False)
    gc.collect()
    assert mgr_ref() is None
    assert ok_ptr not in ok_backend.registered
    assert ok_backend.registered == {}

    retained_id: int | None = None
    try:
        mgr2_ref, err_backend, err_ptr, retained_id = run_isolated(fail_on_gc=True)
        gc.collect()
        assert mgr2_ref() is None
        assert err_ptr in err_backend.registered
        with host_region_mod._RETAINED_STORAGES_LOCK:
            retained = host_region_mod._RETAINED_STORAGES.get(retained_id)
        assert retained is not None
        assert retained.data_ptr() == err_ptr
    finally:
        if retained_id is not None:
            with host_region_mod._RETAINED_STORAGES_LOCK:
                host_region_mod._RETAINED_STORAGES.pop(retained_id, None)
