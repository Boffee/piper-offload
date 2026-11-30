"""Tests for Layer 1 HostSlabArena (Tier 2a/2b), PinnedBounceRing, and budget defaults."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import logging
import math
import mmap
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tests.test_checkpoint import _write as _write_safetensors

import piper_offload._bounce_ring as bounce_ring_mod
import piper_offload._host_memory as host_memory
import piper_offload._host_memory_linux as linux_memory
import piper_offload._host_memory_windows as windows_memory
import piper_offload._host_region as host_region_mod
import piper_offload._host_registration as host_registration_mod
import piper_offload._transfer_priority as transfer_priority
import piper_offload.host_arena as host_arena_mod
from piper_offload import LazyStateDict, FileRef, FileBackedTensor
from piper_offload.file_tensor import _FileSlice
from piper_offload._direct_io import DirectFileReader, DirectReadRequest
from piper_offload._host_registration import HostRegistrationError, HostRegistrationRefusedError
from piper_offload.host_arena import AllocFailure, AllocResult, HostSlabArena, PinnedBounceRing

PAGE = mmap.PAGESIZE
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP device required")


class _FakeBackend:
    def __init__(self) -> None:
        self.registered: dict[int, int] = {}
        self.register_calls: list[tuple[int, int]] = []
        self.unregister_calls: list[int] = []
        self.capacity: int | None = None
        self.refuse_pointers: set[int] = set()
        self.raise_refused_error = False
        self.register_errors: set[int] = set()
        self.unregister_errors: set[int] = set()
        self._lock = threading.Lock()

    def register(self, pointer: int, size: int) -> bool:
        with self._lock:
            self.register_calls.append((pointer, size))
            if self.raise_refused_error:
                raise HostRegistrationRefusedError("registration", 1)
            if pointer in self.register_errors:
                raise HostRegistrationError("registration", 700)
            if pointer in self.refuse_pointers:
                return False
            if self.capacity is not None and sum(self.registered.values()) + size > self.capacity:
                return False
            assert pointer not in self.registered
            self.registered[pointer] = size
            return True

    def unregister(self, pointer: int) -> None:
        with self._lock:
            self.unregister_calls.append(pointer)
            if pointer in self.unregister_errors:
                raise HostRegistrationError("unregistration", 700)
            del self.registered[pointer]


class TestHostMemoryBudgetsAndRegions:
    def test_platform_default_budgets_respect_fractions_without_cuda_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        init_cuda = Mock(side_effect=AssertionError("CUDA must not initialize"))
        monkeypatch.setattr(torch.cuda, "init", init_cuda)
        monkeypatch.setattr(host_memory, "available_memory", lambda: 100 * 1024 * PAGE)
        monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", linux_memory.DEFAULT_PIN_FRACTION)
        monkeypatch.setattr(host_memory, "DEFAULT_PRIVATE_FRACTION", linux_memory.DEFAULT_PRIVATE_FRACTION)
        assert math.isclose(linux_memory.DEFAULT_PIN_FRACTION, 0.70, abs_tol=1e-12)
        assert math.isclose(linux_memory.DEFAULT_PRIVATE_FRACTION, 0.10, abs_tol=1e-12)
        assert host_memory.default_pin_budget() == int(100 * 1024 * PAGE * 0.70) // PAGE * PAGE
        assert host_memory.default_private_budget() == int(100 * 1024 * PAGE * 0.10) // PAGE * PAGE

        monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", windows_memory.DEFAULT_PIN_FRACTION)
        monkeypatch.setattr(host_memory, "DEFAULT_PRIVATE_FRACTION", windows_memory.DEFAULT_PRIVATE_FRACTION)
        assert math.isclose(windows_memory.DEFAULT_PIN_FRACTION, 0.45, abs_tol=1e-12)
        assert math.isclose(windows_memory.DEFAULT_PRIVATE_FRACTION, 0.30, abs_tol=1e-12)
        assert host_memory.default_pin_budget() == int(100 * 1024 * PAGE * 0.45) // PAGE * PAGE
        assert host_memory.default_private_budget() == int(100 * 1024 * PAGE * 0.30) // PAGE * PAGE

        def boom() -> int:
            raise OSError("unavailable")

        monkeypatch.setattr(host_memory, "available_memory", boom)
        assert host_memory.default_pin_budget() == 0
        assert host_memory.default_private_budget() == 0

        # Exact rational rounding avoids losing a page to binary float truncation (90 * 0.70 == 63).
        monkeypatch.setattr(host_memory, "available_memory", lambda: 90 * PAGE)
        monkeypatch.setattr(host_memory, "DEFAULT_PIN_FRACTION", 0.70)
        assert host_memory.default_pin_budget() == 63 * PAGE

    def test_allocate_aligned_region_validates_size(self) -> None:
        with pytest.raises(ValueError, match="positive multiple"):
            host_memory.allocate_aligned_region(0)
        with pytest.raises(ValueError, match="positive multiple"):
            host_memory.allocate_aligned_region(PAGE + 1)
        with pytest.raises(ValueError, match="positive multiple"):
            host_memory.allocate_aligned_region(float(PAGE))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="positive multiple"):
            host_memory.allocate_aligned_region(True)  # type: ignore[arg-type]
        reg = host_memory.allocate_aligned_region(2 * PAGE)
        try:
            with memoryview(reg) as mv:
                assert len(mv) == 2 * PAGE
        finally:
            reg.close()


class TestHostSlabArena:
    def test_tier2a_registers_once_per_slab_and_tier2b_never_registers(self) -> None:
        backend = _FakeBackend()
        alloc_calls: list[int] = []

        def tracked_alloc(size: int):
            alloc_calls.append(size)
            return host_memory.allocate_aligned_region(size)

        with HostSlabArena(
            pinned=True,
            slab_bytes=16 * PAGE,
            backend=backend,
            allocator=tracked_alloc,
        ) as arena:
            allocs = [arena.allocate(2 * PAGE) for _ in range(6)]
            assert all(a is not None and a.is_pinned for a in allocs)
            assert len(backend.register_calls) == 1
            assert len(alloc_calls) == 1
            for alloc in allocs:
                assert alloc is not None
                alloc.release()
            # Re-allocating after release hits the same registered slab cleanly.
            again = arena.allocate(12 * PAGE)
            assert again is not None
            assert len(backend.register_calls) == 1
            assert len(alloc_calls) == 1
            again.release()
        assert len(backend.registered) == 0

        with HostSlabArena(
            pinned=False,
            slab_bytes=8 * PAGE,
            backend=backend,
        ) as unpinned:
            a = unpinned.allocate(4 * PAGE)
            assert a is not None and not a.is_pinned
            assert len(backend.register_calls) == 1  # unchanged from earlier Tier 2a test
            a.release()

    def test_best_fit_and_three_way_free_list_coalescing(self) -> None:
        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE) as arena:
            a = arena.allocate(2 * PAGE)
            b = arena.allocate(2 * PAGE)
            c = arena.allocate(2 * PAGE)
            assert a is not None and b is not None and c is not None
            a.release()
            c.release()
            b.release()
            # Full 8-page span must coalesce back into one contiguous chunk.
            full = arena.allocate(8 * PAGE)
            assert full is not None
            assert arena.stats.slab_count == 1
            full.release()

            # Small gap vs big gap: best-fit picks smaller matching hole.
            s_big = arena.allocate(4 * PAGE)
            guard1 = arena.allocate(PAGE)
            s_small = arena.allocate(2 * PAGE)
            guard2 = arena.allocate(PAGE)
            assert s_big and guard1 and s_small and guard2
            s_big.release()
            s_small.release()
            picked = arena.allocate(2 * PAGE)
            assert picked is not None
            assert picked.offset == s_small.offset
            picked.release()
            guard1.release()
            guard2.release()

    def test_oversized_and_page_aligned_allocations(self) -> None:
        backend = _FakeBackend()
        with HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend) as arena:
            big = arena.allocate(10 * PAGE)
            assert big is not None and big.size == 10 * PAGE and big.pointer % PAGE == 0
            assert arena.stats.reserved_bytes == 10 * PAGE
            big.release()
            arena.clear()

            page_aligned = arena.allocate(128)
            assert page_aligned is not None
            assert page_aligned.pointer % PAGE == 0
            page_aligned.release()

    def test_payload_views_tensor_types_and_direct_io_roundtrip(self, tmp_path: Path) -> None:
        st_path = tmp_path / "arena_roundtrip.safetensors"
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        cplx = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
        bf16 = torch.randn(7, 5, dtype=torch.bfloat16)
        _write_safetensors(st_path, {"base": base, "bf16": bf16})

        state_dict = LazyStateDict.open(st_path)
        base_ft = state_dict["base"]
        bf16_ft = state_dict["bf16"]
        assert isinstance(base_ft, FileBackedTensor) and isinstance(bf16_ft, FileBackedTensor)
        fs_base = base_ft._span()
        fs_bf16 = bf16_ft._span()

        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE) as arena, DirectFileReader() as reader:
            for fs, tmpl in ((fs_base, base), (fs_bf16, bf16)):
                alloc = arena.allocate(fs.length)
                assert alloc is not None
                with alloc.payload_view() as mv:
                    reader.read_into([DirectReadRequest(fs, mv, head_pad=0, aligned_target=False)])
                rebuilt = alloc.tensor_view(tmpl)
                torch.testing.assert_close(rebuilt, tmpl, rtol=0, atol=0)
                del rebuilt
                alloc.release()

            # Check non-zero storage_offset, non-contiguous stride, complex conj, neg views, and as_uint8_tensor.
            src_cplx = cplx.t().conj()
            alloc2 = arena.allocate(src_cplx.untyped_storage().nbytes())
            assert alloc2 is not None
            u8 = alloc2.as_uint8_tensor()
            src_u8 = torch.empty(0, dtype=torch.uint8).set_(
                src_cplx.untyped_storage(), 0, (src_cplx.untyped_storage().nbytes(),), (1,)
            )
            u8.copy_(src_u8)
            rebuilt_cplx = alloc2.tensor_view(src_cplx)
            torch.testing.assert_close(rebuilt_cplx, src_cplx, rtol=0, atol=0)

            sliced_f = base.reshape(-1)[3:19].neg()
            alloc3 = arena.allocate(sliced_f.untyped_storage().nbytes())
            assert alloc3 is not None
            alloc3.as_uint8_tensor().copy_(
                torch.empty(0, dtype=torch.uint8).set_(
                    sliced_f.untyped_storage(), 0, (sliced_f.untyped_storage().nbytes(),), (1,)
                )
            )
            torch.testing.assert_close(alloc3.tensor_view(sliced_f), sliced_f, rtol=0, atol=0)
            del u8, rebuilt_cplx
            alloc2.release()
            alloc3.release()

    def test_max_bytes_trim_and_capacity_fallback(self) -> None:
        backend = _FakeBackend()
        with HostSlabArena(pinned=True, max_bytes=8 * PAGE, slab_bytes=4 * PAGE, backend=backend) as arena:
            a1 = arena.allocate(3 * PAGE)
            a2 = arena.allocate(3 * PAGE)
            assert a1 is not None and a2 is not None
            assert arena.stats.slab_count == 2
            assert arena.allocate(3 * PAGE) is None

            a2.release()
            arena.max_bytes = 2 * PAGE
            assert arena.stats.slab_count == 1
            a1.release()
            assert arena.stats.slab_count == 0
            assert arena.stats.reserved_bytes == 0

        backend2 = _FakeBackend()
        backend2.capacity = 6 * PAGE
        with HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend2) as arena2:
            s1 = arena2.allocate(3 * PAGE)
            assert s1 is not None
            s2 = arena2.allocate(2 * PAGE)
            assert s2 is not None and s2.size == 2 * PAGE
            assert arena2.stats.registration_failures == 1
            assert arena2.allocate(4 * PAGE) is None
            s1.release()
            s2.release()

    def test_registration_refusal_unregistration_failure_and_dangling_view_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend_refused = _FakeBackend()
        backend_refused.raise_refused_error = True
        closed_regions: list[int] = []

        class _TrackedRegion:
            def __init__(self, inner: host_memory.AlignedRegion, sz: int) -> None:
                self._inner = inner
                self._sz = sz

            def __buffer__(self, flags: int, /) -> memoryview:
                return memoryview(self._inner)

            def __release_buffer__(self, view: memoryview, /) -> None:
                view.release()

            def close(self) -> None:
                closed_regions.append(self._sz)
                self._inner.close()

        def tracked_close_alloc(sz: int) -> host_memory.AlignedRegion:
            return _TrackedRegion(host_memory.allocate_aligned_region(sz), sz)

        with HostSlabArena(
            pinned=True, slab_bytes=2 * PAGE, backend=backend_refused, allocator=tracked_close_alloc
        ) as arena_ref:
            assert arena_ref.allocate(PAGE) is None
            assert closed_regions == [2 * PAGE]

        backend3 = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            arena3 = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend3)
            x = arena3.allocate(PAGE)
            assert x is not None
            ptr = next(iter(backend3.registered))
            backend3.unregister_errors.add(ptr)
            x.release()
            with pytest.raises(RuntimeError, match="Could not release 1"):
                arena3.clear()
            assert arena3.stats.slab_count == 0
            assert arena3.stats.unregistration_failures == 1
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
            # Detach-on-failure means subsequent close does not retry and succeeds cleanly.
            backend3.unregister_errors.clear()
            arena3.close()
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

        arena4 = HostSlabArena(pinned=False, slab_bytes=2 * PAGE)
        y = arena4.allocate(PAGE)
        assert y is not None
        dangling_mv = y.payload_view()
        y.release()
        with caplog.at_level(logging.WARNING):
            arena4.close()
        assert arena4.stats.slab_count == 0
        assert "surviving buffer references" in caplog.text
        dangling_mv.release()

    def test_explicit_release_returns_slab_after_close_and_thread_stress(self) -> None:
        backend = _FakeBackend()
        arena = HostSlabArena(pinned=True, slab_bytes=8 * PAGE, backend=backend)
        alloc = arena.allocate(PAGE)
        assert alloc is not None
        arena.close()
        assert arena.stats.slab_count == 1
        alloc.release()
        assert arena.stats.slab_count == 0
        assert not backend.registered

        # Multi-threaded alloc/release stress test.
        with HostSlabArena(pinned=True, slab_bytes=16 * PAGE, backend=backend) as mt_arena:
            errors: list[BaseException] = []

            def worker(tid: int) -> None:
                try:
                    for idx in range(30):
                        a = mt_arena.allocate(1024 + (idx % 5) * 1024)
                        assert a is not None
                        a.as_uint8_tensor().fill_((tid + idx) % 251)
                        assert int(a.as_uint8_tensor()[0].item()) == (tid + idx) % 251
                        a.release()
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors
            assert mt_arena.stats.used_bytes == 0
            assert mt_arena.stats.live_allocations == 0
        assert not backend.registered

    def test_refusal_over_budget_preserve_slabs_and_os_oom_recovers(self) -> None:
        backend = _FakeBackend()
        with HostSlabArena(pinned=True, max_bytes=12 * PAGE, slab_bytes=4 * PAGE, backend=backend) as arena:
            seed = arena.allocate(PAGE)
            assert seed is not None
            seed.release()
            assert arena.stats.empty_slab_count == 1

            # Refusal on a second slab must NOT evict existing empty slabs or retry tight size.
            backend.raise_refused_error = True
            assert arena.allocate(6 * PAGE) is None
            assert arena.stats.empty_slab_count == 1
            assert arena.stats.slab_count == 1
            backend.raise_refused_error = False

            # Over-budget request (aligned_size > max_bytes) must NOT evict empty slabs either.
            arena.max_bytes = 8 * PAGE
            assert arena.allocate(9 * PAGE) is None
            assert arena.stats.empty_slab_count == 1

        # OS MemoryError on oversized candidate slab trims empty slabs and falls back to min_slab_size.
        fail_max = [2 * PAGE]
        oom_calls: list[int] = []

        def flaky_alloc(sz: int) -> host_memory.AlignedRegion:
            oom_calls.append(sz)
            if sz > fail_max[0]:
                if len(oom_calls) >= 3:
                    fail_max[0] = 3 * PAGE
                raise MemoryError("simulated OS fragmentation")
            return host_memory.allocate_aligned_region(sz)

        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE, allocator=flaky_alloc) as oom_arena:
            cached = oom_arena.allocate(2 * PAGE)
            assert cached is not None
            cached.release()
            assert oom_arena.stats.slab_count == 1
            big = oom_arena.allocate(3 * PAGE)
            assert big is not None and big.size == 3 * PAGE
            assert oom_arena.stats.slab_count == 1
            big.release()

    def test_tensor_view_validation_and_explicit_release(self) -> None:
        backend = _FakeBackend()
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)

        a1 = arena.allocate(PAGE)
        assert a1 is not None
        off1 = a1.offset
        t1 = a1.as_uint8_tensor()
        t1.fill_(42)

        a2 = arena.allocate(PAGE)
        assert a2 is not None and a2.offset != off1
        a2.as_uint8_tensor().fill_(99)
        assert int(t1[0].item()) == 42

        # Validation rejects non-strided, negative-stride, out-of-bounds, and 0-elem huge offset.
        sparse = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))
        with pytest.raises(ValueError, match="strided"):
            a2.tensor_view(sparse)
        too_big = torch.empty(PAGE + 1, dtype=torch.uint8)
        with pytest.raises(ValueError, match="exceeding"):
            a2.tensor_view(too_big)
        zero_oob = torch.empty(PAGE + 10, dtype=torch.uint8)[PAGE + 10 :]
        with pytest.raises(ValueError, match="exceeding"):
            a2.tensor_view(zero_oob)

        tmpl = torch.arange(64, dtype=torch.float32)
        held_view = a2.tensor_view(tmpl)
        held_view.copy_(tmpl)
        torch.testing.assert_close(held_view, tmpl, rtol=0, atol=0)

        del t1, held_view
        a1.release()
        a2.release()
        arena.close()
        assert arena.stats.slab_count == 0
        assert not backend.registered

    def test_contiguous_view_validation_and_dtypes(self) -> None:
        backend = _FakeBackend()
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        a1 = arena.allocate(PAGE)
        a2 = arena.allocate(PAGE)
        assert a1 is not None and a2 is not None and a2.offset > 0

        # Rejects negative dims, bool dims, and oversized requests.
        with pytest.raises(ValueError, match="shape dimension"):
            a2.contiguous_view((-1, 4), torch.float32)
        with pytest.raises(ValueError, match="shape dimension"):
            a2.contiguous_view((True, 4), torch.float32)
        with pytest.raises(ValueError, match="exceeding"):
            a2.contiguous_view((PAGE + 1,), torch.uint8)

        # Supports scalar, empty, non-leading-zero, and multi-byte/bool/complex dtypes.
        for shape, dtype in (
            ((), torch.float32),
            ((0,), torch.float32),
            ((4, 0, 8), torch.bfloat16),
            ((4, 8), torch.float16),
            ((3, 5), torch.bool),
            ((2, 4), torch.complex128),
        ):
            view = a2.contiguous_view(shape, dtype)
            assert view.shape == shape
            assert view.dtype is dtype
            assert view.is_contiguous()
            assert view.stride() == torch.empty(shape, dtype=dtype).stride()
            if view.numel() > 0:
                assert view.data_ptr() == a2.pointer
            del view

        # Released allocation raises RuntimeError even for oversized or negative shapes.
        a1.release()
        with pytest.raises(RuntimeError, match="released"):
            a1.contiguous_view((PAGE * 10,), torch.uint8)
        with pytest.raises(RuntimeError, match="released"):
            a1.contiguous_view((-1, 4), torch.float32)

        a2.release()
        arena.close()
        assert arena.stats.slab_count == 0
        assert not backend.registered

    def test_close_waits_for_inflight_creation_and_gc_unregisters(self) -> None:
        backend = _FakeBackend()
        alloc_entered = threading.Event()
        allow_alloc = threading.Event()

        def blocking_alloc(sz: int) -> host_memory.AlignedRegion:
            alloc_entered.set()
            assert allow_alloc.wait(timeout=3.0)
            return host_memory.allocate_aligned_region(sz)

        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend, allocator=blocking_alloc)
        err_holder: list[BaseException] = []

        def worker() -> None:
            try:
                arena.allocate(PAGE)
            except BaseException as exc:
                err_holder.append(exc)

        t_alloc = threading.Thread(target=worker)
        t_alloc.start()
        assert alloc_entered.wait(timeout=3.0)
        close_done = threading.Event()
        t_close = threading.Thread(target=lambda: (arena.close(), close_done.set()))
        t_close.start()
        assert not close_done.wait(timeout=0.05)
        allow_alloc.set()
        t_alloc.join(timeout=3.0)
        t_close.join(timeout=3.0)
        assert close_done.is_set()
        assert len(err_holder) == 1 and isinstance(err_holder[0], RuntimeError)
        assert arena.stats.slab_count == 0 and arena.stats.reserved_bytes == 0
        assert not backend.registered

        # GC without explicit close unregisters pinned slabs before unmapping.
        arena_gc = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        item = arena_gc.allocate(PAGE)
        assert item is not None
        item.release()
        assert len(backend.registered) == 1
        del arena_gc
        gc.collect()
        assert not backend.registered


class TestPinnedBounceRing:
    def test_lazy_init_fixed_geometry_and_registration_refusal(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        init_cuda = Mock(side_effect=AssertionError("CUDA must not initialize"))
        monkeypatch.setattr(torch.cuda, "init", init_cuda)
        backend = _FakeBackend()

        ring = PinnedBounceRing(slot_bytes=8 * PAGE, num_slots=4, min_bounce_bytes=PAGE, backend=backend)
        assert not ring.is_initialized
        assert not backend.register_calls
        # CPU destination is ineligible -> does not initialize.
        assert not ring.copy_pageable_to_device(torch.empty(2 * PAGE), torch.empty(2 * PAGE))
        assert not ring.is_initialized
        ring.close()

        # Fixed geometry initializes num_slots * slot_bytes and registers once.
        fixed = PinnedBounceRing(slot_bytes=2 * PAGE, num_slots=2, backend=backend)
        assert fixed._ensure_initialized()
        assert fixed.reserved_bytes == 4 * PAGE
        assert fixed.num_slots == 2 and fixed.slot_bytes == 2 * PAGE
        with caplog.at_level(logging.WARNING):
            fixed.close()
        assert "surviving references" not in caplog.text
        assert not backend.registered

        # Registration failure rolls back cleanly.
        refused_backend = _FakeBackend()
        refused_backend.capacity = PAGE
        refused_ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=refused_backend)
        assert not refused_ring._ensure_initialized()
        assert refused_ring.registration_failures == 1
        assert not refused_ring.is_initialized
        refused_ring.close()

    @CUDA
    def test_copy_pageable_to_device_dtypes_views_concurrency_and_priority(self) -> None:
        with PinnedBounceRing(
            slot_bytes=4 * PAGE,
            num_slots=2,
            min_bounce_bytes=128,
        ) as ring:
            # Multi-chunk wraparound across bf16, float32, complex64, and sliced storage_offset.
            for dtype, shape in (
                (torch.bfloat16, (64, 512)),
                (torch.float32, (64, 512)),
                (torch.complex64, (32, 256)),
            ):
                base = torch.randn(*shape, dtype=dtype)
                dst = torch.empty_like(base, device="cuda")
                assert ring.copy_pageable_to_device(dst, base)
                torch.cuda.synchronize()
                torch.testing.assert_close(dst.cpu(), base, rtol=0, atol=0)

            full = torch.arange(32 * 512, dtype=torch.float32)
            sliced = full[256 : 256 + 16 * 512]
            dst_slice = torch.empty_like(sliced, device="cuda")
            assert ring.copy_pageable_to_device(dst_slice, sliced)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst_slice.cpu(), sliced, rtol=0, atol=0)

            # Ineligible cases return False cleanly without corrupting ring.
            small = torch.randn(8, dtype=torch.float32)
            assert not ring.copy_pageable_to_device(torch.empty_like(small, device="cuda"), small)
            non_contig = torch.randn(512, 64, dtype=torch.float32).t()
            assert not ring.copy_pageable_to_device(torch.empty(64, 512, device="cuda"), non_contig)

            # Contended multi-thread copy through 2 slots.
            streams = [torch.cuda.Stream() for _ in range(4)]

            def run_worker(idx: int) -> None:
                s = streams[idx]
                src = torch.full((40 * 1024 // 4,), float(idx + 1), dtype=torch.float32)
                d = torch.empty_like(src, device="cuda")
                assert ring.copy_pageable_to_device(d, src, stream=s)
                s.synchronize()
                torch.testing.assert_close(d.cpu(), src, rtol=0, atol=0)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for f in [pool.submit(run_worker, i) for i in range(4)]:
                    f.result()

            # Background copy yields while foreground_transfer is active on target device.
            fg_entered = threading.Event()
            bg_done = threading.Event()
            dev = torch.device("cuda:0")
            src_bg = torch.ones(1024, dtype=torch.float32)
            dst_bg = torch.empty_like(src_bg, device=dev)

            def bg_worker() -> None:
                fg_entered.wait(timeout=2.0)
                with transfer_priority.background_transfers():
                    assert ring.copy_pageable_to_device(dst_bg, src_bg)
                bg_done.set()

            t = threading.Thread(target=bg_worker)
            t.start()
            try:
                with transfer_priority.foreground_transfer(dev):
                    fg_entered.set()
                    assert not bg_done.wait(timeout=0.05)
                assert bg_done.wait(timeout=2.0)
            finally:
                t.join(timeout=2.0)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst_bg.cpu(), src_bg, rtol=0, atol=0)

    @CUDA
    def test_stream_file_slice_to_device_single_pipelined_serial_and_partial(self, tmp_path: Path) -> None:
        st_path = tmp_path / "stream.safetensors"
        t_small = torch.randn(31, 47, dtype=torch.bfloat16)
        # > 100 KiB tensor so multi-chunk streaming spans multiple 32 KiB bounce slots.
        t_large = torch.randn(192, 192, dtype=torch.float32)
        _write_safetensors(st_path, {"small": t_small, "large": t_large})

        state_dict = LazyStateDict.open(st_path)
        small_ft = state_dict["small"]
        large_ft = state_dict["large"]
        assert isinstance(small_ft, FileBackedTensor) and isinstance(large_ft, FileBackedTensor)
        fs_small = small_ft._span()
        fs_large = large_ft._span()

        with DirectFileReader() as reader:
            # 1. Pipelined 4-slot ring streaming both single-chunk and multi-chunk files + shard view.
            with PinnedBounceRing(slot_bytes=8 * PAGE, num_slots=4, min_bounce_bytes=0) as ring:
                dst_small = torch.empty_like(t_small, device="cuda")
                assert ring.stream_file_slice_to_device(dst_small, fs_small, reader=reader)
                torch.cuda.synchronize()
                torch.testing.assert_close(dst_small.cpu(), t_small, rtol=0, atol=0)

                dst_large = torch.empty_like(t_large, device="cuda")
                assert ring.stream_file_slice_to_device(dst_large, fs_large, reader=reader)
                torch.cuda.synchronize()
                torch.testing.assert_close(dst_large.cpu(), t_large, rtol=0, atol=0)

                # Partial shard view at unaligned middle byte offset.
                row_bytes = t_large.shape[1] * 4
                sub_dst = torch.empty((41, 192), dtype=torch.float32, device="cuda")
                assert ring.stream_file_slice_to_device(
                    sub_dst,
                    fs_large,
                    reader=reader,
                    view_offset_bytes=17 * row_bytes,
                    view_nbytes=41 * row_bytes,
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(sub_dst.cpu(), t_large[17:58], rtol=0, atol=0)

            # 2. Single-slot serial fallback also works across multi-chunk spans.
            with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=1, min_bounce_bytes=0) as ring1:
                dst_serial = torch.empty_like(t_large, device="cuda")
                assert ring1.stream_file_slice_to_device(dst_serial, fs_large, reader=reader)
                torch.cuda.synchronize()
                torch.testing.assert_close(dst_serial.cpu(), t_large, rtol=0, atol=0)

    @CUDA
    def test_stream_file_slice_errors_do_not_leak_slots_and_close_retains(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bad_file = tmp_path / "trunc.bin"
        bad_file.write_bytes(b"z" * (40 * 1024))
        with bad_file.open("rb") as f:
            ref = FileRef.from_fd(bad_file, f.fileno())
        bad_file.write_bytes(b"z" * 1000)
        monkeypatch.setattr(FileRef, "verify_fd", lambda self, fd: None)

        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            with DirectFileReader(direct_io=False) as reader:
                ring = PinnedBounceRing(slot_bytes=2 * PAGE, num_slots=3, backend=backend)
                dst = torch.empty(40 * 1024 // 4, dtype=torch.float32, device="cuda")
                with pytest.raises(OSError, match="checkpoint ended"):
                    ring.stream_file_slice_to_device(dst, _FileSlice(ref, 0, 40 * 1024), reader=reader)
                # Failed unregister on close retains backing in _RETAINED_REGIONS and closes ring without retrying.
                assert ring.is_initialized
                ptr = next(iter(backend.registered))
                backend.unregister_errors.add(ptr)
                with pytest.raises(RuntimeError, match="remains retained"):
                    ring.close()
                assert ring.unregistration_failures == 1
                assert ring._state is bounce_ring_mod._RingState.CLOSED
                assert not ring.is_initialized
                assert not ring.copy_pageable_to_device(dst, torch.empty(dst.shape))
                with host_region_mod._RETAINED_LOCK:
                    assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
                backend.unregister_errors.clear()
                ring.close()
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

    def test_live_view_keeps_ring_export_and_gc_teardown_and_validation(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        assert ring._ensure_initialized()
        assert ring._res.backing is not None
        dangling_mv = memoryview(ring._res.backing.region)
        with caplog.at_level(logging.WARNING):
            ring.close()
        assert "surviving buffer references" in caplog.text
        dangling_mv.release()
        assert not backend.registered

        # GC without close unregisters cleanly before freeing region without leaking buffer exports.
        ring_gc = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        assert ring_gc._ensure_initialized()
        assert len(backend.registered) == 1
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            del ring_gc
            gc.collect()
        assert not backend.registered
        assert "surviving buffer references" not in caplog.text

        # Precondition checks without requiring CUDA hardware.
        ring_val = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0, backend=backend)

        class _SubTensor(torch.Tensor):
            pass

        sub = _SubTensor(torch.empty(PAGE))
        assert not ring_val.copy_pageable_to_device(torch.empty(PAGE), sub)
        grad_cpu = torch.empty(PAGE, requires_grad=True)
        assert not ring_val.copy_pageable_to_device(grad_cpu, torch.empty(PAGE))
        ring_val.close()

    @CUDA
    def test_cuda_preconditions_wrong_stream_and_poisoned_slot(self) -> None:
        backend = _FakeBackend()
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0, backend=backend) as ring:
            src = torch.ones(4 * PAGE // 4, dtype=torch.float32)
            dst_grad = torch.empty_like(src, device="cuda", requires_grad=True)
            assert not ring.copy_pageable_to_device(dst_grad, src)

            bad_stream = Mock(device=torch.device("cuda:99"))
            with pytest.raises(ValueError, match="does not match destination device"):
                ring.copy_pageable_to_device(torch.empty_like(src, device="cuda"), src, stream=bad_stream)

        # Poisoned slot when record_event + fallback synchronize both fail retains region safely.
        p_backend = _FakeBackend()
        p_ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0, backend=p_backend)

        class _BrokenStream(torch.cuda.Stream):
            def record_event(self, event: object = None) -> torch.cuda.Event:
                raise RuntimeError("event error")

            def synchronize(self) -> None:
                raise RuntimeError("sync error")

        with pytest.raises(RuntimeError, match="sync error"):
            p_ring.copy_pageable_to_device(
                torch.empty(PAGE, device="cuda"),
                torch.ones(PAGE),
                stream=_BrokenStream(device=0),
            )
        assert not p_ring.is_initialized
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            p_ring.close()
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) >= 1
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    host_region_mod._RETAINED_REGIONS.pop(key, None)

    @CUDA
    def test_concurrent_pipelined_streaming_no_deadlock_and_1slot_yield(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        st_path = tmp_path / "concurrent_stream.safetensors"
        tensor = torch.randn(192, 192, dtype=torch.float32)
        _write_safetensors(st_path, {"w": tensor})
        state_dict = LazyStateDict.open(st_path)
        w_ft = state_dict["w"]
        assert isinstance(w_ft, FileBackedTensor)
        fs = w_ft._span()

        with DirectFileReader() as reader, PinnedBounceRing(slot_bytes=8 * PAGE, num_slots=3) as ring3:
            def stream_one() -> None:
                d = torch.empty_like(tensor, device="cuda")
                assert ring3.stream_file_slice_to_device(d, fs, reader=reader)
                torch.cuda.synchronize()
                torch.testing.assert_close(d.cpu(), tensor, rtol=0, atol=0)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for fut in [pool.submit(stream_one) for _ in range(4)]:
                    fut.result()

        with DirectFileReader() as reader, PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=1) as ring1:
            dev = torch.device("cuda:0")
            dst1 = torch.empty_like(tensor, device=dev)
            monkeypatch.setattr(transfer_priority, "_BACKGROUND_CHUNK_BYTES", 4 * PAGE)
            fg_ready = threading.Event()
            bg_done = threading.Event()

            def bg_stream() -> None:
                fg_ready.wait(timeout=3.0)
                with transfer_priority.background_transfers():
                    assert ring1.stream_file_slice_to_device(dst1, fs, reader=reader)
                bg_done.set()

            th = threading.Thread(target=bg_stream)
            th.start()
            with transfer_priority.foreground_transfer(dev):
                fg_ready.set()
                assert not bg_done.wait(timeout=0.05)
            th.join(timeout=5.0)
            assert bg_done.is_set()
            torch.cuda.synchronize()
            torch.testing.assert_close(dst1.cpu(), tensor, rtol=0, atol=0)


class TestHostArenaAndRingRegressions:
    def test_cyclic_gc_allocation_and_view_during_allocate_no_deadlock(self) -> None:
        old_threshold = gc.get_threshold()
        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE) as arena:
            try:
                gc.set_threshold(5, 2, 2)
                for _ in range(30):
                    alloc = arena.allocate(PAGE)
                    assert alloc is not None
                    mv = alloc.payload_view()
                    t = alloc.as_uint8_tensor()
                    cycle: list[object] = [alloc, mv, t]
                    cycle.append(cycle)
                    mv.release()
                    del t
                    alloc.release()
                    del alloc, mv, cycle
                gc.collect()
                assert arena.stats.used_bytes == 0
                assert arena.stats.live_allocations == 0
            finally:
                gc.set_threshold(*old_threshold)

    def test_concurrent_tensor_view_vs_release_race(self) -> None:
        def take_u8(
            alloc: host_arena_mod.ArenaAllocation, barrier: threading.Barrier
        ) -> torch.Tensor | str:
            barrier.wait()
            try:
                return alloc.as_uint8_tensor()
            except RuntimeError as exc:
                return str(exc)

        def release_alloc(alloc: host_arena_mod.ArenaAllocation, barrier: threading.Barrier) -> None:
            barrier.wait()
            alloc.release()

        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE) as arena, ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(30):
                alloc = arena.allocate(PAGE)
                assert alloc is not None
                barrier = threading.Barrier(2)
                f_store = pool.submit(take_u8, alloc, barrier)
                f_rel = pool.submit(release_alloc, alloc, barrier)
                f_rel.result(timeout=5.0)
                view = f_store.result(timeout=5.0)
                if isinstance(view, str):
                    assert "released" in view.lower()
                else:
                    assert view.nbytes == PAGE
                    del view
                del f_store, f_rel, alloc
            gc.collect()
            assert arena.stats.live_allocations == 0
            assert arena.stats.used_bytes == 0

    def test_close_waits_for_inflight_trim_unregister(self) -> None:
        backend = _FakeBackend()
        unreg_started, allow_unreg = threading.Event(), threading.Event()
        orig_unreg = backend.unregister

        def blocking_unreg(pointer: int) -> None:
            unreg_started.set()
            assert allow_unreg.wait(timeout=5.0)
            orig_unreg(pointer)

        backend.unregister = blocking_unreg  # type: ignore[method-assign]
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        try:
            alloc = arena.allocate(PAGE)
            assert alloc is not None and alloc.is_pinned
            alloc.release()
            t_trim = threading.Thread(target=arena.trim_empty)
            t_trim.start()
            assert unreg_started.wait(timeout=5.0)
            t_close = threading.Thread(target=arena.close)
            t_close.start()
            t_close.join(timeout=0.05)
            assert t_close.is_alive()
            allow_unreg.set()
            t_trim.join(timeout=5.0)
            t_close.join(timeout=5.0)
            assert not t_trim.is_alive()
            assert not t_close.is_alive()
            assert not backend.registered
        finally:
            allow_unreg.set()
            arena.close()

    def test_invalid_allocator_region_rejected_and_closed(self) -> None:
        class _EmptyRegion:
            def __init__(self) -> None:
                self.closed = False

            def __buffer__(self, flags: int, /) -> memoryview:
                return memoryview(bytearray(0))

            def close(self) -> None:
                self.closed = True

        class _UndersizedRegion:
            def __init__(self) -> None:
                self._inner = host_memory.allocate_aligned_region(PAGE)
                self.closed = False

            def __buffer__(self, flags: int, /) -> memoryview:
                return memoryview(self._inner)

            def close(self) -> None:
                self.closed = True
                self._inner.close()

        empty_reg = _EmptyRegion()
        with (
            HostSlabArena(pinned=False, slab_bytes=4 * PAGE, allocator=lambda _sz: empty_reg) as a0,
            pytest.raises(ValueError, match="Allocator returned invalid region"),
        ):
            a0.allocate(PAGE)
        assert empty_reg.closed

        small_reg = _UndersizedRegion()
        with (
            HostSlabArena(pinned=False, slab_bytes=4 * PAGE, allocator=lambda _sz: small_reg) as a1,
            pytest.raises(ValueError, match="Allocator returned invalid region"),
        ):
            a1.allocate(PAGE)
        assert small_reg.closed

    def test_bounce_ring_gc_sync_error_retains_without_unregister(self) -> None:
        class _ExplodingEvent:
            def synchronize(self) -> None:
                raise RuntimeError("event sync failed")

        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
            assert ring._ensure_initialized()
            assert len(backend.registered) == 1
            assert ring._res.slots is not None
            ring._res.slots[0].event = _ExplodingEvent()  # type: ignore[assignment]
            ring._res.slots[0].event_pending = True
            del ring
            gc.collect()
            assert len(backend.registered) == 1
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    host_region_mod._RETAINED_REGIONS.pop(key, None)

    def test_bounce_ring_close_recovers_after_keyboard_interrupt_in_checked_out_wait(self) -> None:
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        try:
            assert ring._ensure_initialized()
            slot = ring._checkout_slot(blocking=False)
            assert slot is not None
            orig_wait = ring._cv.wait
            calls = 0

            def interrupting_wait(timeout: float | None = None) -> bool:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise KeyboardInterrupt
                return orig_wait(timeout)

            ring._cv.wait = interrupting_wait  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt):
                ring.close()
            assert not ring._closing_active
            ring._cv.wait = orig_wait  # type: ignore[method-assign]
            ring._checkin_slot(slot)
            ring.close()
            assert not backend.registered
        finally:
            ring.close()

    def test_copy_pageable_to_device_rejects_requires_grad(self) -> None:
        backend = _FakeBackend()
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0, backend=backend) as ring:
            src_grad = torch.ones(16, dtype=torch.float32, requires_grad=True)
            assert not ring.copy_pageable_to_device(torch.empty(16, dtype=torch.float32), src_grad)
            assert not ring.is_initialized
            if torch.cuda.is_available():
                dst_cuda = torch.empty(16, dtype=torch.float32, device="cuda")
                assert not ring.copy_pageable_to_device(dst_cuda, src_grad)
                assert not ring.is_initialized
                assert ring.copy_pageable_to_device(dst_cuda, torch.ones(16, dtype=torch.float32))
                assert ring.is_initialized
                torch.cuda.synchronize()

    def test_windows_virtual_region_failed_from_memory_preserves_exports(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        released: list[int] = []

        class _FakeKernel:
            def allocate(self, _addr: object, _sz: int, _t: int, _p: int) -> int:
                return 0x10000

            def free(self, addr: int, _sz: int, _free_type: int) -> int:
                released.append(addr)
                return 1

        def exploding_from_memory(_addr: int, _sz: int, _flags: int) -> memoryview:
            raise RuntimeError("boom")

        monkeypatch.setattr(windows_memory, "_kernel32", _FakeKernel)
        monkeypatch.setattr(windows_memory, "_from_memory", lambda: exploding_from_memory)
        region = windows_memory.VirtualRegion(PAGE)
        with pytest.raises(RuntimeError, match="boom"):
            memoryview(region)
        assert region._exports == 0
        region.close()
        assert region.closed and released == [0x10000]


class TestPinnedBounceRingCudaRegressions:
    @CUDA
    def test_cuda_close_skips_sync_when_ring_poisoned(self) -> None:
        class _ExplodingEvent:
            def synchronize(self) -> None:
                raise RuntimeError("sync should be skipped")

        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
            assert ring._ensure_initialized()
            assert ring._res.slots is not None and len(ring._res.slots) == 2
            ring._res.slots[1].event = _ExplodingEvent()  # type: ignore[assignment]
            ring._res.slots[1].event_pending = True
            ring._res.poisoned = True
            ring.close()
            assert len(backend.registered) == 1
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    host_region_mod._RETAINED_REGIONS.pop(key, None)

    @staticmethod
    def _install_pipelined_interrupt_hooks(
        ring: PinnedBounceRing,
    ) -> tuple[threading.Event, threading.Event, threading.Event, list[tuple[bool, bool]], list[threading.Timer]]:
        read_lock = threading.Lock()
        blocked_assigned = False
        blocked_slot_ref: list[object | None] = [None]
        chunk1_started, allow_chunk1, chunk1_finished = threading.Event(), threading.Event(), threading.Event()
        checkin_records: list[tuple[bool, bool]] = []
        timers: list[threading.Timer] = []
        orig_read, orig_checkin = ring._read_into_slot, ring._checkin_slot

        def hooked_read(slot, reader_arg, file_obj, span):  # type: ignore[no-untyped-def]
            nonlocal blocked_assigned
            with read_lock:
                is_blocked = not blocked_assigned and span.aligned_offset > 0
                if is_blocked:
                    blocked_assigned = True
                    blocked_slot_ref[0] = slot
            if is_blocked:
                chunk1_started.set()
                assert allow_chunk1.wait(timeout=5.0)
            result = orig_read(slot, reader_arg, file_obj, span)
            if is_blocked:
                chunk1_finished.set()
            return result

        def hooked_copy(*_args: object, **_kwargs: object) -> None:
            assert chunk1_started.wait(timeout=5.0)
            timer = threading.Timer(0.03, allow_chunk1.set)
            timers.append(timer)
            timer.start()
            raise KeyboardInterrupt

        def hooked_checkin(slot) -> None:  # type: ignore[no-untyped-def]
            checkin_records.append((slot is blocked_slot_ref[0], chunk1_finished.is_set()))
            orig_checkin(slot)

        ring._read_into_slot = hooked_read  # type: ignore[method-assign]
        ring._copy_slot_to_cuda = hooked_copy  # type: ignore[method-assign]
        ring._checkin_slot = hooked_checkin  # type: ignore[method-assign]
        return chunk1_started, allow_chunk1, chunk1_finished, checkin_records, timers

    @CUDA
    def test_cuda_run_pipelined_chunks_drains_worker_before_checkin_on_interrupt(self, tmp_path: Path) -> None:
        st_path = tmp_path / "pipe_ki.safetensors"
        tensor = torch.arange(16 * PAGE, dtype=torch.uint8)
        _write_safetensors(st_path, {"w": tensor})
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=3, backend=backend)
        orig_copy = ring._copy_slot_to_cuda
        started, allow, finished, checkin_records, timers = self._install_pipelined_interrupt_hooks(ring)
        try:
            state_dict = LazyStateDict.open(st_path)
            w_ft = state_dict["w"]
            assert isinstance(w_ft, FileBackedTensor)
            fs = w_ft._span()
            with DirectFileReader() as reader:
                dst = torch.empty_like(tensor, device="cuda")
                with pytest.raises(KeyboardInterrupt):
                    ring.stream_file_slice_to_device(dst, fs, reader=reader)
            assert started.is_set()
            assert finished.is_set()
            assert (True, True) in checkin_records
        finally:
            allow.set()
            for timer in timers:
                timer.join(timeout=5.0)
            ring._copy_slot_to_cuda = orig_copy  # type: ignore[method-assign]
            ring.close()
            assert not backend.registered

    @CUDA
    def test_cuda_bounce_ring_initialized_in_inference_mode_works_outside_inference_mode(self) -> None:
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0) as ring:
            src0 = torch.arange(PAGE, dtype=torch.float32)
            dst0 = torch.empty_like(src0, device="cuda")
            with torch.inference_mode():
                assert ring.copy_pageable_to_device(dst0, src0)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst0.cpu(), src0, rtol=0, atol=0)

            src1 = torch.arange(PAGE, 2 * PAGE, dtype=torch.float32)
            dst1 = torch.empty_like(src1, device="cuda")
            assert ring.copy_pageable_to_device(dst1, src1)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst1.cpu(), src1, rtol=0, atol=0)


class TestHostArenaFinalReviewRegressions:
    def test_ensure_geometry_rollback_interrupt_unwedges_initializing_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        try:
            orig_init_backing = ring._init_backing_off_lock
            tripped = False

            def interrupting_init_backing():  # type: ignore[no-untyped-def]
                result = orig_init_backing()
                assert result is not None
                orig_release = result[1].release_or_retain

                def interrupting_release(*, keep_region: bool = False) -> bool:
                    orig_release(keep_region=keep_region)
                    raise KeyboardInterrupt

                result[1].release_or_retain = interrupting_release  # type: ignore[method-assign]
                return result

            def interrupting_deque(items):  # type: ignore[no-untyped-def]
                nonlocal tripped
                if not tripped:
                    tripped = True
                    raise RuntimeError("boom after init_backing")
                return bounce_ring_mod.deque(items)

            monkeypatch.setattr(ring, "_init_backing_off_lock", interrupting_init_backing)
            monkeypatch.setattr(bounce_ring_mod, "deque", interrupting_deque)
            with pytest.raises(KeyboardInterrupt):
                ring._ensure_initialized()
            assert ring._state is bounce_ring_mod._RingState.UNINITIALIZED

            monkeypatch.undo()
            assert ring._ensure_initialized()
            ring.close()
            assert not backend.registered
        finally:
            ring.close()

    def test_arena_close_waits_for_uncommitted_slab_rollback_unregister(self) -> None:
        backend = _FakeBackend()
        create_started, allow_create = threading.Event(), threading.Event()
        unreg_started, allow_unreg = threading.Event(), threading.Event()
        orig_unreg = backend.unregister

        def blocking_unreg(pointer: int) -> None:
            unreg_started.set()
            assert allow_unreg.wait(timeout=5.0)
            orig_unreg(pointer)

        backend.unregister = blocking_unreg  # type: ignore[method-assign]
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        orig_alloc_backing = arena._allocate_slab_backing_under_op_lock
        alloc_results: list[object] = []
        alloc_errors: list[RuntimeError] = []

        def run_alloc() -> None:
            try:
                alloc_results.append(arena.allocate(PAGE))
            except RuntimeError as exc:
                alloc_errors.append(exc)

        def paused_alloc_backing(candidate_size: int, min_slab_size: int):  # type: ignore[no-untyped-def]
            res = orig_alloc_backing(candidate_size, min_slab_size)
            create_started.set()
            assert allow_create.wait(timeout=5.0)
            return res

        arena._allocate_slab_backing_under_op_lock = paused_alloc_backing  # type: ignore[method-assign]

        try:
            t_alloc = threading.Thread(target=run_alloc)
            t_alloc.start()
            assert create_started.wait(timeout=5.0)
            t_close = threading.Thread(target=arena.close)
            t_close.start()
            deadline = time.monotonic() + 5.0
            while not arena._closed and time.monotonic() < deadline:
                time.sleep(0.001)
            assert arena._closed
            allow_create.set()
            assert unreg_started.wait(timeout=5.0)
            t_close.join(timeout=0.05)
            assert t_close.is_alive()
            allow_unreg.set()
            t_alloc.join(timeout=5.0)
            t_close.join(timeout=5.0)
            assert not t_close.is_alive()
            assert not alloc_results
            assert len(alloc_errors) == 1 and "closed" in str(alloc_errors[0]).lower()
            assert not backend.registered
        finally:
            allow_create.set()
            allow_unreg.set()
            arena.close()

    def test_arena_return_span_retains_and_records_unregistration_failure(self) -> None:
        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        try:
            alloc = arena.allocate(PAGE)
            assert alloc is not None and alloc.is_pinned
            arena.max_bytes = 0
            orig_unreg = backend.unregister

            def failing_unreg(_pointer: int) -> None:
                raise RuntimeError("unregister blocked")

            backend.unregister = failing_unreg  # type: ignore[method-assign]
            alloc.release()
            assert arena.stats.slab_count == 0
            assert arena.stats.unregistration_failures == 1
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
            backend.unregister = orig_unreg  # type: ignore[method-assign]
            arena.clear()
        finally:
            arena.close()
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

    def test_allocate_and_finalize_retain_on_base_exception_after_register(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)

        def fail_unreg(_pointer: int) -> None:
            raise KeyboardInterrupt

        try:
            with monkeypatch.context() as ctx:
                ctx.setattr(
                    host_region_mod._RegisteredRegion,
                    "__init__",
                    lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
                )
                ctx.setattr(backend, "unregister", fail_unreg)
                with pytest.raises(KeyboardInterrupt):
                    host_region_mod._RegisteredRegion.allocate(
                        4 * PAGE,
                        allocator=host_memory.allocate_aligned_region,
                        pinned=True,
                        backend=backend,
                        context_label="test",
                    )
                with host_region_mod._RETAINED_LOCK:
                    assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1
                assert len(backend.registered) == 1

            reg, status = host_region_mod._RegisteredRegion.allocate(
                4 * PAGE,
                allocator=host_memory.allocate_aligned_region,
                pinned=True,
                backend=backend,
                context_label="test",
            )
            assert reg is not None and status is host_region_mod._RegStatus.REGISTERED
            raw_region = reg.region
            monkeypatch.setattr(backend, "unregister", fail_unreg)
            with pytest.raises(KeyboardInterrupt):
                reg._finalizer()
            assert not raw_region.closed
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 2
        finally:
            monkeypatch.undo()
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

    def test_unhashable_custom_region_retained_and_non_byte_region_rejected(self) -> None:
        class _UnhashableRegion:
            __hash__ = None  # type: ignore[assignment]

            def __init__(self) -> None:
                self._inner = host_memory.allocate_aligned_region(4 * PAGE)
                self.closed = False

            def __buffer__(self, flags: int, /) -> memoryview:
                return memoryview(self._inner)

            def close(self) -> None:
                self.closed = True
                self._inner.close()

        class _Float32Region:
            def __init__(self) -> None:
                self._tensor = torch.zeros(4 * PAGE, dtype=torch.float32)
                self.closed = False

            def __buffer__(self, flags: int, /) -> memoryview:
                return memoryview(
                    (ctypes.c_float * self._tensor.numel()).from_address(self._tensor.data_ptr())
                )

            def close(self) -> None:
                self.closed = True

        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        try:
            reg, _ = host_region_mod._RegisteredRegion.allocate(
                4 * PAGE,
                allocator=lambda _sz: _UnhashableRegion(),
                pinned=True,
                backend=backend,
                context_label="unhashable",
            )
            assert reg is not None
            reg.release_or_retain(keep_region=True)
            with host_region_mod._RETAINED_LOCK:
                assert len(set(host_region_mod._RETAINED_REGIONS) - before_keys) == 1

            bad_reg = _Float32Region()
            with pytest.raises(ValueError, match="Allocator returned invalid region"):
                host_region_mod._RegisteredRegion.allocate(
                    4 * PAGE,
                    allocator=lambda _sz: bad_reg,
                    pinned=False,
                    backend=None,
                    context_label="non-byte",
                )
            assert bad_reg.closed
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

    def test_bounce_ring_initializes_under_non_cpu_default_device(self) -> None:
        backend = _FakeBackend()
        with (
            torch.device("meta"),
            PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend) as ring,
        ):
            assert ring._ensure_initialized()
            assert ring._res.slots is not None
            assert all(slot.uint8_view.device.type == "cpu" for slot in ring._res.slots)
        assert not backend.registered

        if torch.cuda.is_available():
            src = torch.arange(PAGE, dtype=torch.float32, device="cpu")
            dst = torch.empty_like(src, device="cuda")
            with (
                torch.device("cuda"),
                PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, min_bounce_bytes=0) as cuda_ring,
            ):
                assert cuda_ring.copy_pageable_to_device(dst, src)
                torch.cuda.synchronize()
            torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)


class TestCleanupPr1Regressions:
    def test_allocate_aligned_region_validation_and_linux_map_private(self) -> None:
        with pytest.raises(ValueError, match="positive multiple of"):
            host_memory.allocate_aligned_region(0)
        if PAGE > 1:
            with pytest.raises(ValueError, match="multiple of"):
                host_memory.allocate_aligned_region(PAGE - 1)
        if sys.platform != "linux":
            return
        reg = linux_memory.allocate_aligned_region(4 * PAGE)
        try:
            with memoryview(reg) as mv:
                addr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
            matched = [
                line for line in Path("/proc/self/maps").read_text().splitlines()
                if (parts := line.split())[0].count("-") == 1
                and int(parts[0].split("-")[0], 16) <= addr < int(parts[0].split("-")[1], 16)
            ]
            assert len(matched) == 1
            perms = matched[0].split()[1]
            assert perms.endswith("p") and "s" not in perms
        finally:
            reg.close()

    def test_windows_virtual_region_concurrent_exports_and_rlock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backing = bytearray(4 * PAGE)
        backing_addr = ctypes.addressof((ctypes.c_char * (4 * PAGE)).from_buffer(backing))
        released: list[int] = []

        class _FakeKernel:
            def allocate(self, _addr: object, _sz: int, _t: int, _p: int) -> int:
                return backing_addr

            def free(self, addr: int, _sz: int, _free_type: int) -> int:
                released.append(addr)
                return 1

        monkeypatch.setattr(windows_memory, "_kernel32", _FakeKernel)
        monkeypatch.setattr(
            windows_memory,
            "_from_memory",
            lambda: lambda _addr, sz, _flags: memoryview(backing)[:sz],
        )
        region = windows_memory.VirtualRegion(4 * PAGE)
        with region._lock, memoryview(region) as mv:
            assert len(mv) == 4 * PAGE
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(50):
                    with memoryview(region):
                        pass
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        region.close()
        assert region.closed and released == [backing_addr]

    def test_windows_virtual_region_concurrent_close_vs_exports(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backing = bytearray(4 * PAGE)
        backing_addr = ctypes.addressof((ctypes.c_char * (4 * PAGE)).from_buffer(backing))
        released: list[int] = []
        exports_at_free: list[int] = []

        class _FakeKernel:
            def allocate(self, _addr: object, _sz: int, _t: int, _p: int) -> int:
                return backing_addr

            def free(self, addr: int, _sz: int, _free_type: int) -> int:
                exports_at_free.append(region._exports)
                released.append(addr)
                return 1

        monkeypatch.setattr(windows_memory, "_kernel32", _FakeKernel)
        monkeypatch.setattr(
            windows_memory,
            "_from_memory",
            lambda: lambda _addr, sz, _flags: memoryview(backing)[:sz],
        )
        region = windows_memory.VirtualRegion(4 * PAGE)
        started = threading.Barrier(4)
        worker_errors: list[BaseException] = []

        def exporter() -> None:
            try:
                started.wait(timeout=5.0)
                for _ in range(200):
                    try:
                        with memoryview(region):
                            pass
                    except ValueError:
                        break
            except BaseException as exc:
                worker_errors.append(exc)

        workers = [threading.Thread(target=exporter) for _ in range(3)]
        for t in workers:
            t.start()
        started.wait(timeout=5.0)
        while not region.closed:
            try:
                region.close()
            except BufferError:
                time.sleep(0.0005)
        for t in workers:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert not worker_errors
        assert released == [backing_addr]
        assert exports_at_free == [0]
        with pytest.raises(ValueError, match="closed"):
            memoryview(region)

    def test_runtime_host_registration_concurrent_init_runs_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        init_calls = 0
        sentinel = object()

        def slow_load() -> object:
            nonlocal init_calls
            time.sleep(0.02)
            init_calls += 1
            return sentinel

        monkeypatch.setattr(host_registration_mod, "_load_runtime", slow_load)
        reg = host_registration_mod.RuntimeHostRegistration()
        barrier = threading.Barrier(6)
        results: list[object | None] = []

        def worker() -> None:
            barrier.wait()
            results.append(reg._runtime)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert init_calls == 1
        assert all(item is sentinel for item in results)

        replacement = object()
        with monkeypatch.context() as ctx:
            ctx.setattr(reg, "_runtime", replacement)
            assert reg._runtime is replacement
        assert reg._runtime is sentinel

        class _Sub(host_registration_mod.RuntimeHostRegistration):
            def __init__(self) -> None:
                pass

        assert _Sub()._runtime is sentinel
        assert init_calls == 2

    def test_try_allocate_failure_variants_and_per_call_max_bytes(self) -> None:
        backend = _FakeBackend()
        with HostSlabArena(pinned=True, max_bytes=12 * PAGE, slab_bytes=4 * PAGE, backend=backend) as arena:
            r1 = arena.try_allocate(2 * PAGE, max_bytes=PAGE)
            assert r1.allocation is None and r1.failure is AllocFailure.BUDGET
            assert arena.max_bytes == 12 * PAGE

            backend.capacity = 2 * PAGE
            r2 = arena.try_allocate(4 * PAGE)
            assert r2.allocation is None and r2.failure is AllocFailure.CAPACITY
            backend.capacity = None

            backend.raise_refused_error = True
            r3 = arena.try_allocate(PAGE)
            assert r3.allocation is None and r3.failure is AllocFailure.REFUSED
            backend.raise_refused_error = False

        def oom_alloc(_sz: int) -> host_memory.AlignedRegion:
            raise MemoryError("oom")

        with HostSlabArena(pinned=False, slab_bytes=4 * PAGE, allocator=oom_alloc) as oom_arena:
            r4 = oom_arena.try_allocate(PAGE)
            assert r4.allocation is None and r4.failure is AllocFailure.OS_OOM

    def test_concurrent_creating_and_reclaiming_headroom_accounting(self) -> None:
        backend = _FakeBackend()
        create_entered, allow_create = threading.Event(), threading.Event()
        seen_creating_reserved: list[int] = []

        def slow_alloc(sz: int) -> host_memory.AlignedRegion:
            create_entered.set()
            assert allow_create.wait(timeout=3.0)
            return host_memory.allocate_aligned_region(sz)

        with HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend, allocator=slow_alloc) as arena:
            held: list[AllocResult] = []
            t = threading.Thread(target=lambda: held.append(arena.try_allocate(PAGE)))
            t.start()
            assert create_entered.wait(timeout=3.0)
            seen_creating_reserved.append(arena.reserved_bytes)
            allow_create.set()
            t.join(timeout=3.0)
            assert seen_creating_reserved == [0]
            res = held[0]
            assert res.allocation is not None and res.failure is None
            res.allocation.release()

    def test_concurrent_reclaiming_headroom_waits_and_preserves_peak_ceiling(self) -> None:
        backend = _FakeBackend()
        trim_entered, allow_trim = threading.Event(), threading.Event()
        with HostSlabArena(pinned=True, max_bytes=4 * PAGE, slab_bytes=2 * PAGE, backend=backend) as arena:
            old_empty = arena.allocate(2 * PAGE)
            live = arena.allocate(PAGE)
            assert old_empty is not None and live is not None
            old_empty.release()
            orig_unreg = backend.unregister

            def blocking_unreg(ptr: int) -> None:
                trim_entered.set()
                assert allow_trim.wait(timeout=3.0)
                orig_unreg(ptr)

            backend.unregister = blocking_unreg  # type: ignore[method-assign]
            t_trim = threading.Thread(target=lambda: arena.trim_empty(0))
            t_trim.start()
            assert trim_entered.wait(timeout=3.0)
            res: list[AllocResult] = []
            t_alloc = threading.Thread(target=lambda: res.append(arena.try_allocate(2 * PAGE)))
            t_alloc.start()
            time.sleep(0.03)
            # Replacement slab must wait rather than overshoot max_bytes while unregister is in flight.
            assert not res and arena.reserved_bytes <= 4 * PAGE
            allow_trim.set()
            t_trim.join(timeout=3.0)
            t_alloc.join(timeout=3.0)
            backend.unregister = orig_unreg  # type: ignore[method-assign]
            out = res[0]
            assert out.allocation is not None and out.failure is None
            live.release()
            out.allocation.release()

    def test_single_slab_storage_shared_across_page_aligned_allocations(self) -> None:
        with HostSlabArena(pinned=False, slab_bytes=8 * PAGE) as arena:
            a1 = arena.allocate(2 * PAGE)
            a2 = arena.allocate(16)
            assert a1 is not None and a2 is not None
            assert a1.pointer % PAGE == 0 and a2.pointer % PAGE == 0
            s1 = a1.as_uint8_tensor().untyped_storage().data_ptr()
            s2 = a2.as_uint8_tensor().untyped_storage().data_ptr()
            assert s1 == s2

            tmpl = torch.arange(4, dtype=torch.float32)
            v1 = a1.tensor_view(tmpl)
            v2 = a2.tensor_view(tmpl)
            assert v1.untyped_storage().data_ptr() == s1
            assert v2.untyped_storage().data_ptr() == s1
            v2.copy_(tmpl)
            torch.testing.assert_close(v2, tmpl, rtol=0, atol=0)
            del v1, v2
            a1.release()
            a2.release()

    def test_checkout_slot_sync_failure_poisons_and_retains_on_close(self) -> None:
        class _ExplodingEvent:
            def synchronize(self) -> None:
                raise RuntimeError("checkout sync boom")

        backend = _FakeBackend()
        with host_region_mod._RETAINED_LOCK:
            before_keys = set(host_region_mod._RETAINED_REGIONS)
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        try:
            assert ring.initialize()
            assert ring._res.slots is not None
            ring._res.slots[0].event = _ExplodingEvent()  # type: ignore[assignment]
            ring._res.slots[0].event_pending = True
            with pytest.raises(RuntimeError, match="checkout sync boom"):
                ring._checkout_slot(blocking=True)
            assert ring._res.poisoned
            ring.close()
            assert len(backend.registered) == 1
        finally:
            with host_region_mod._RETAINED_LOCK:
                for key in set(host_region_mod._RETAINED_REGIONS) - before_keys:
                    retained = host_region_mod._RETAINED_REGIONS.pop(key, None)
                    if retained is not None:
                        retained.close()

    @CUDA
    def test_bounce_ring_reuses_persistent_cuda_event(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded_events: list[torch.cuda.Event | None] = []
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=1, min_bounce_bytes=0) as ring:
            orig_copy = ring._copy_slot_to_cuda

            def spying_copy(slot, *args, **kwargs):  # type: ignore[no-untyped-def]
                orig_copy(slot, *args, **kwargs)
                recorded_events.append(slot.event)

            monkeypatch.setattr(ring, "_copy_slot_to_cuda", spying_copy)
            src = torch.ones(3 * 4 * PAGE, dtype=torch.uint8)
            dst = torch.empty_like(src, device="cuda")
            assert ring.copy_pageable_to_device(dst, src)
            torch.cuda.synchronize()
            assert len(recorded_events) == 3
            assert recorded_events[0] is not None
            assert all(ev is recorded_events[0] for ev in recorded_events)

    def test_dangling_tensor_views_keep_region_mapped_until_gc(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        arena = HostSlabArena(pinned=False, slab_bytes=4 * PAGE)
        a1 = arena.allocate(PAGE)
        a2 = arena.allocate(16)
        assert a1 is not None and a2 is not None
        u8 = a1.as_uint8_tensor()
        u8.fill_(77)
        tmpl = torch.arange(4, dtype=torch.float32)
        f32 = a2.tensor_view(tmpl)
        f32.copy_(tmpl)
        a1.release()
        a2.release()
        with caplog.at_level(logging.WARNING):
            arena.close()
        assert "surviving buffer references" in caplog.text
        assert int(u8[0].item()) == 77
        torch.testing.assert_close(f32, tmpl, rtol=0, atol=0)
        del u8, f32
        gc.collect()

    def test_dangling_tensor_view_keeps_windows_virtual_region_exported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = mmap.mmap(-1, 4 * PAGE)
        created_refs: list[weakref.ReferenceType[windows_memory.VirtualRegion]] = []
        freed: list[int] = []
        with memoryview(raw) as raw_mv:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(raw_mv))

        class _FakeKernel:
            def allocate(self, _addr: object, _sz: int, _t: int, _p: int) -> int:
                return addr

            def free(self, free_addr: int, _sz: int, _free_type: int) -> int:
                freed.append(free_addr)
                return 1

        monkeypatch.setattr(windows_memory, "_kernel32", _FakeKernel)
        monkeypatch.setattr(
            windows_memory, "_from_memory", lambda: lambda _a, sz, _f: memoryview(raw)[:sz]
        )

        def make_vr(sz: int) -> windows_memory.VirtualRegion:
            vr = windows_memory.VirtualRegion(sz)
            created_refs.append(weakref.ref(vr))
            return vr

        try:
            arena = HostSlabArena(pinned=False, slab_bytes=4 * PAGE, allocator=make_vr)
            alloc = arena.allocate(PAGE)
            assert alloc is not None
            view = alloc.as_uint8_tensor()
            alloc.release()
            arena.close()
            del alloc, arena
            vr_live = created_refs[0]()
            assert vr_live is not None and vr_live._exports == 1 and not vr_live.closed
            assert not freed
            del vr_live, view
            gc.collect()
            assert created_refs[0]() is None and freed == [addr]
        finally:
            gc.collect()
            raw.close()

    def test_storage_finalizer_tracks_inplace_slabs_after_trim(self) -> None:
        backend = _FakeBackend()
        arena = HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend)
        a1 = arena.allocate(PAGE)
        assert a1 is not None
        weak_b1 = weakref.ref(arena._slabs[0].backing)
        a1.release()
        arena.trim_empty(0)
        gc.collect()
        assert weak_b1() is None

        a2 = arena.allocate(PAGE)
        assert a2 is not None
        slab2 = arena._slabs[0]
        weak_b2 = weakref.ref(slab2.backing)
        t2 = a2.as_uint8_tensor()
        assert slab2.storage is not None
        del t2
        a2.release()
        del a1, a2, slab2, arena
        gc.collect()
        assert weak_b2() is None and not backend.registered

    def test_allocation_init_interrupt_rolls_back_single_owner_no_double_free(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = _FakeBackend()
        with HostSlabArena(pinned=True, slab_bytes=4 * PAGE, backend=backend) as arena:
            orig_init = host_arena_mod.ArenaAllocation.__init__

            def failing_init(self_alloc, *args, **kwargs):  # type: ignore[no-untyped-def]
                orig_init(self_alloc, *args, **kwargs)
                raise KeyboardInterrupt("alloc init interrupted")

            # Slow path (new slab creation) cleans up backing and leaves arena empty.
            monkeypatch.setattr(host_arena_mod.ArenaAllocation, "__init__", failing_init)
            with pytest.raises(KeyboardInterrupt, match="alloc init interrupted"):
                arena.try_allocate(PAGE)
            assert arena.stats.slab_count == 0
            assert arena.stats.reserved_bytes == 0
            assert arena.stats.used_bytes == 0
            assert arena.stats.live_allocations == 0
            assert not backend.registered

            # Fast path (sub-allocation in an existing slab) reverses span once without double-free.
            monkeypatch.undo()
            live = arena.allocate(PAGE)
            assert live is not None
            monkeypatch.setattr(host_arena_mod.ArenaAllocation, "__init__", failing_init)
            with pytest.raises(KeyboardInterrupt, match="alloc init interrupted"):
                arena.try_allocate(PAGE)
            monkeypatch.undo()
            assert arena.stats.slab_count == 1
            assert arena.stats.used_bytes == PAGE
            assert arena.stats.live_allocations == 1
            live.release()
            assert arena.stats.used_bytes == 0
            assert arena.stats.live_allocations == 0
        assert not backend.registered

    def test_checkout_interrupt_and_close_retry_vs_exception_propagation(self) -> None:
        backend = _FakeBackend()
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend) as ring:
            assert ring.initialize() and ring._res.slots is not None
            orig_ev = Mock()

            class _IntEvent:
                def __init__(self, fail_once: bool = False) -> None:
                    self.calls = 0
                    self.fail_once = fail_once

                def synchronize(self) -> None:
                    self.calls += 1
                    if not self.fail_once or self.calls == 1:
                        raise KeyboardInterrupt("wait interrupted")

            ring._res.slots[0].event = _IntEvent()  # type: ignore[assignment]
            ring._res.slots[0].event_pending = True
            with pytest.raises(KeyboardInterrupt, match="wait interrupted"):
                ring._checkout_slot(blocking=True)
            assert not ring._res.poisoned and ring._state is bounce_ring_mod._RingState.READY
            assert ring._res.slots[0].event_pending
            ring._res.slots[0].event = orig_ev
            s = ring._checkout_slot(blocking=True)
            assert s is not None
            ring._checkin_slot(s)

            # close() finishes syncing all slots after KeyboardInterrupt and cleanly unregisters.
            ev0 = _IntEvent(fail_once=True)
            ev1 = Mock()
            ring._res.slots[0].event = ev0  # type: ignore[assignment]
            ring._res.slots[0].event_pending = True
            ring._res.slots[1].event = ev1
            ring._res.slots[1].event_pending = True
            with pytest.raises(KeyboardInterrupt, match="wait interrupted"):
                ring.close()
            assert ev0.calls == 2 and ev1.synchronize.call_count == 1
            assert ring._state is bounce_ring_mod._RingState.CLOSED and not backend.registered

    def test_bounce_ring_close_propagates_sync_exception_and_retains_closing_state(self) -> None:
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        try:
            assert ring.initialize() and ring._res.slots is not None
            ring._res.slots[0].event = Mock(synchronize=Mock(side_effect=RuntimeError("device dead")))
            ring._res.slots[0].event_pending = True
            with pytest.raises(RuntimeError, match="device dead"):
                ring.close()
            assert ring._state is bounce_ring_mod._RingState.CLOSING
            assert ring.reserved_bytes == 8 * PAGE and len(backend.registered) == 1
            ring._res.slots[0].event = Mock()
            ring.close()
            assert not backend.registered
        finally:
            ring.close()

    def test_try_allocate_capacity_fallback_and_per_call_max_bytes_trims_empty(self) -> None:
        backend = _FakeBackend()
        backend.capacity = 4 * PAGE
        with HostSlabArena(pinned=True, slab_bytes=8 * PAGE, backend=backend) as arena:
            fb = arena.try_allocate(PAGE)
            assert fb.allocation is not None and fb.failure is None
            assert arena.stats.reserved_bytes == PAGE
            fb.allocation.release()

        # Per-call max_bytes trims oversized empty slabs rather than reviving them.
        backend2 = _FakeBackend()
        with HostSlabArena(pinned=True, max_bytes=8 * PAGE, slab_bytes=4 * PAGE, backend=backend2) as arena2:
            seed = arena2.allocate(PAGE)
            assert seed is not None and arena2.reserved_bytes == 4 * PAGE
            seed.release()
            r1 = arena2.try_allocate(PAGE, max_bytes=2 * PAGE)
            assert r1.allocation is not None and r1.failure is None
            assert arena2.reserved_bytes == 2 * PAGE
            r1.allocation.release()

        # Live slab + oversized empty slab: trims the empty slab down to max_bytes and reuses live hole.
        backend3 = _FakeBackend()
        with HostSlabArena(pinned=True, max_bytes=8 * PAGE, slab_bytes=2 * PAGE, backend=backend3) as arena3:
            live = arena3.allocate(PAGE)
            extra = arena3.allocate(4 * PAGE)
            assert live is not None and extra is not None and arena3.reserved_bytes == 6 * PAGE
            extra.release()
            r2 = arena3.try_allocate(PAGE, max_bytes=3 * PAGE)
            assert r2.allocation is not None and r2.failure is None
            assert arena3.reserved_bytes == 2 * PAGE
            assert arena3.stats.slab_count == 1
            r2.allocation.release()
            live.release()

    def test_checkout_slot_pre_sync_interrupt_does_not_leak_slot(self) -> None:
        backend = _FakeBackend()
        with PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend) as ring:
            assert ring.initialize() and ring._res.slots is not None
            ring._res.slots[0].event_pending = True

            def exploding_wait(self) -> None:
                raise KeyboardInterrupt("before flag clear")

            ring._res.slots[0].event = type("_Ev", (), {"synchronize": exploding_wait})()  # type: ignore[assignment]
            with pytest.raises(KeyboardInterrupt, match="before flag clear"):
                ring._checkout_slot(blocking=True)
            assert ring._checked_out == 0
            assert len(ring._res.free) == 2
            ring._res.slots[0].event_pending = False
            ring._res.slots[0].event = None

    def test_bounce_ring_use_drains_on_concurrent_close(self) -> None:
        backend = _FakeBackend()
        ring = PinnedBounceRing(slot_bytes=4 * PAGE, num_slots=2, backend=backend)
        assert ring.initialize()
        in_use = threading.Event()
        release_use = threading.Event()
        close_done = threading.Event()

        def active_user() -> None:
            with ring.use() as ok:
                assert ok
                in_use.set()
                assert release_use.wait(timeout=5.0)

        def closer() -> None:
            ring.close()
            close_done.set()

        user_t = threading.Thread(target=active_user)
        user_t.start()
        assert in_use.wait(timeout=5.0)

        close_t = threading.Thread(target=closer)
        close_t.start()
        deadline = time.monotonic() + 2.0
        while not ring._closing_requested and time.monotonic() < deadline:
            time.sleep(0.005)
        assert ring._closing_requested
        assert not close_done.is_set()
        assert len(backend.registered) == 1

        # New callers must see False immediately while close() is waiting for active users.
        with ring.use() as ok_while_closing:
            assert not ok_while_closing

        release_use.set()
        user_t.join(timeout=5.0)
        close_t.join(timeout=5.0)
        assert close_done.is_set()
        assert not backend.registered
        with ring.use() as ok_after_close:
            assert not ok_after_close


class TestPinnedHostBuffer:
    def test_lazy_pinning_idempotency_empty_and_close(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            host_registration_mod,
            "_load_runtime",
            lambda: (_ for _ in ()).throw(AssertionError("init must not load CUDA")),
        )
        tensor = torch.empty(PAGE, dtype=torch.uint8)
        buf = host_region_mod.PinnedHostBuffer(tensor)
        assert not buf.pinned
        assert buf.size == PAGE

        backend = _FakeBackend()
        monkeypatch.setattr(host_region_mod, "_DEFAULT_HOST_REGISTRATION", backend)
        assert buf.ensure_pinned()
        assert buf.pinned and len(backend.register_calls) == 1
        # Repeated ensure_pinned() is a no-op; close() still unregisters on original backend.
        assert buf.ensure_pinned()
        assert len(backend.register_calls) == 1
        monkeypatch.setattr(host_region_mod, "_DEFAULT_HOST_REGISTRATION", _FakeBackend())
        assert buf.close()
        assert not buf.pinned
        assert backend.unregister_calls == [buf.pointer]
        assert buf.close()
        assert len(backend.unregister_calls) == 1
        with pytest.raises(RuntimeError, match="already been closed"):
            _ = buf.tensor
        with pytest.raises(RuntimeError, match="already been closed"):
            buf.ensure_pinned()

        empty = host_region_mod.PinnedHostBuffer(torch.empty(0, dtype=torch.uint8), backend=backend)
        assert empty.ensure_pinned()
        assert empty.close()
        assert len(backend.register_calls) == 1 and len(backend.unregister_calls) == 1

    def test_refusal_capacity_and_unexpected_error_handling(self) -> None:
        tensor = torch.empty(PAGE, dtype=torch.uint8)
        backend = _FakeBackend()
        buf = host_region_mod.PinnedHostBuffer(tensor, backend=backend)
        backend.raise_refused_error = True
        assert not buf.ensure_pinned() and not buf.pinned
        backend.raise_refused_error = False

        backend.refuse_pointers.add(buf.pointer)
        assert not buf.ensure_pinned() and not buf.pinned
        backend.refuse_pointers.clear()

        backend.register_errors.add(buf.pointer)
        with pytest.raises(HostRegistrationError):
            buf.ensure_pinned()
        assert not buf.pinned
        backend.register_errors.clear()

        assert buf.ensure_pinned() and buf.pinned
        assert buf.close() and backend.registered == {}

    def test_unregister_failure_retains_storage_and_interrupt_preserves_retry(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tensor = torch.empty(PAGE, dtype=torch.uint8)
        storage = tensor.untyped_storage()
        storage_id = id(storage)
        ptr = storage.data_ptr()
        del storage
        backend = _FakeBackend()
        backend.unregister_errors.add(ptr)
        buf = host_region_mod.PinnedHostBuffer(tensor, backend=backend, label="test host buf")
        del tensor
        try:
            assert buf.ensure_pinned()
            with caplog.at_level(logging.WARNING):
                assert not buf.close()
            assert "retaining storage" in caplog.text
            assert not buf.pinned
            with host_region_mod._RETAINED_STORAGES_LOCK:
                assert storage_id in host_region_mod._RETAINED_STORAGES
            assert buf.close()
            assert backend.unregister_calls == [ptr]
        finally:
            with host_region_mod._RETAINED_STORAGES_LOCK:
                host_region_mod._RETAINED_STORAGES.pop(storage_id, None)

        class _InterruptOnceBackend(_FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.interrupt = True

            def unregister(self, pointer: int) -> None:
                if self.interrupt:
                    self.interrupt = False
                    raise KeyboardInterrupt("injected interrupt")
                super().unregister(pointer)

        t2 = torch.empty(PAGE, dtype=torch.uint8)
        b2 = _InterruptOnceBackend()
        buf2 = host_region_mod.PinnedHostBuffer(t2, backend=b2)
        assert buf2.ensure_pinned()
        with pytest.raises(KeyboardInterrupt, match="injected interrupt"):
            buf2.close()
        assert buf2.pinned and buf2.pointer in b2.registered
        assert buf2.close()
        assert not buf2.pinned and b2.registered == {}

    def test_gc_finalizer_unregisters_and_retains_on_error(self, caplog: pytest.LogCaptureFixture) -> None:
        def make_and_drop(fail_unreg: bool) -> tuple[weakref.ref[object], _FakeBackend, int, int]:
            tensor = torch.empty(PAGE, dtype=torch.uint8)
            storage = tensor.untyped_storage()
            storage_id = id(storage)
            ptr = storage.data_ptr()
            del storage
            backend = _FakeBackend()
            if fail_unreg:
                backend.unregister_errors.add(ptr)
            buf = host_region_mod.PinnedHostBuffer(tensor, backend=backend, label="gc host buf")
            assert buf.ensure_pinned()
            return weakref.ref(buf), backend, ptr, storage_id

        ref1, ok_backend, _, _ = make_and_drop(False)
        gc.collect()
        assert ref1() is None and ok_backend.registered == {}

        err_id: int | None = None
        try:
            with caplog.at_level(logging.WARNING):
                ref2, err_backend, err_ptr, err_id = make_and_drop(True)
                gc.collect()
            assert ref2() is None
            assert err_ptr in err_backend.registered
            assert "GC cleanup failed" in caplog.text
            with host_region_mod._RETAINED_STORAGES_LOCK:
                assert err_id in host_region_mod._RETAINED_STORAGES
        finally:
            if err_id is not None:
                with host_region_mod._RETAINED_STORAGES_LOCK:
                    host_region_mod._RETAINED_STORAGES.pop(err_id, None)

        class _InterruptOnceFinalizerBackend(_FakeBackend):
            def unregister(self, pointer: int) -> None:
                raise KeyboardInterrupt("injected finalizer interrupt")

        kb_tensor = torch.empty(PAGE, dtype=torch.uint8)
        kb_storage = kb_tensor.untyped_storage()
        kb_id = id(kb_storage)
        kb_state = host_region_mod._PinState(
            storage=kb_storage,
            pointer=kb_storage.data_ptr(),
            size=PAGE,
            backend=_InterruptOnceFinalizerBackend(),
            pinned=True,
            lock=threading.Lock(),
        )
        del kb_storage
        try:
            with pytest.raises(KeyboardInterrupt, match="injected finalizer interrupt"):
                host_region_mod._finalize_pin_state(kb_state, "kb finalizer buf")
            assert not kb_state.pinned and kb_state.storage is None
            with host_region_mod._RETAINED_STORAGES_LOCK:
                assert kb_id in host_region_mod._RETAINED_STORAGES
        finally:
            with host_region_mod._RETAINED_STORAGES_LOCK:
                host_region_mod._RETAINED_STORAGES.pop(kb_id, None)

    def test_non_cpu_precondition_and_cuda_device_scoping(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ValueError, match="requires a CPU tensor"):
            host_region_mod.PinnedHostBuffer(torch.empty(4, device="meta"), label="meta test buf")
        if torch.cuda.is_available():
            with pytest.raises(ValueError, match="requires a CPU tensor"):
                host_region_mod.PinnedHostBuffer(torch.empty(4, device="cuda"), label="cuda test buf")

        active_devices: list[torch.device] = []

        @contextlib.contextmanager
        def track_cuda_device(dev: object):
            assert isinstance(dev, torch.device)
            active_devices.append(dev)
            try:
                yield
            finally:
                active_devices.pop()

        class _DeviceTrackingBackend(_FakeBackend):
            def __init__(self) -> None:
                super().__init__()
                self.interrupt_next = False
                self.register_devices: list[torch.device | None] = []
                self.unregister_devices: list[torch.device | None] = []

            def register(self, pointer: int, size: int) -> bool:
                self.register_devices.append(active_devices[-1] if active_devices else None)
                return super().register(pointer, size)

            def unregister(self, pointer: int) -> None:
                self.unregister_devices.append(active_devices[-1] if active_devices else None)
                if self.interrupt_next:
                    self.interrupt_next = False
                    raise KeyboardInterrupt("injected device-scoped unregister interrupt")
                super().unregister(pointer)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device", track_cuda_device)
        target_device = torch.device("cuda", 1)
        backend = _DeviceTrackingBackend()

        buf = host_region_mod.PinnedHostBuffer(torch.empty(PAGE, dtype=torch.uint8), backend=backend)
        assert buf.ensure_pinned(target_device)
        assert backend.register_devices == [target_device]
        assert buf._state.device == target_device

        backend.interrupt_next = True
        with pytest.raises(KeyboardInterrupt, match="injected device-scoped unregister interrupt"):
            buf.close()
        assert backend.unregister_devices == [target_device]
        assert buf.pinned and buf._state.device == target_device

        assert buf.close()
        assert backend.unregister_devices == [target_device, target_device]
        assert not buf.pinned and buf._state.device is None

        gc_backend = _DeviceTrackingBackend()
        buf_gc = host_region_mod.PinnedHostBuffer(torch.empty(PAGE, dtype=torch.uint8), backend=gc_backend)
        assert buf_gc.ensure_pinned(target_device)
        ref_gc = weakref.ref(buf_gc)
        del buf_gc
        gc.collect()
        assert ref_gc() is None
        assert gc_backend.register_devices == [target_device]
        assert gc_backend.unregister_devices == [target_device]

