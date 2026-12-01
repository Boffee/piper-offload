"""Layer 1 substrate contracts: StreamLease, DeviceTransferContext, dynamic budgets, and wave releases."""

import contextlib
import threading
from dataclasses import dataclass
from typing import cast

import pytest
import torch
from torch import nn

import piper_offload
from piper_offload import (
    DeviceTransferContext,
    ExpertPoolStats,
    ExpertSlabPool,
    ExpertWave,
    FieldSpec,
    ModelCache,
    ModelOffloader,
    ModelSpec,
    OffloadConfig,
    SlotSchema,
)
from piper_offload.stream_lease import StreamLease
from tests.conftest import Interrupt, activated_model, residency_engine

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _Block(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.proj(x))


class _BlockModel(nn.Module):
    def __init__(self, num_blocks: int = 4, width: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_Block(width) for _ in range(num_blocks))
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def _make_fake_stream_types():
    class FakeEvent:
        def __init__(self) -> None:
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    class FakeStream:
        def __init__(self, *, record_failures: int = 0, wait_failures: int = 0) -> None:
            self.record_failures = record_failures
            self.wait_failures = wait_failures
            self.waited_events: list[FakeEvent] = []
            self.waited_streams: list[FakeStream] = []
            self.events: list[FakeEvent] = []
            self.synchronize_calls = 0

        def wait_event(self, event: FakeEvent) -> None:
            if self.wait_failures:
                self.wait_failures -= 1
                raise Interrupt
            self.waited_events.append(event)

        def wait_stream(self, stream: FakeStream) -> None:
            self.waited_streams.append(stream)

        def record_event(self) -> FakeEvent:
            if self.record_failures:
                self.record_failures -= 1
                raise Interrupt
            event = FakeEvent()
            self.events.append(event)
            return event

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    return FakeEvent, FakeStream


# ---------------------------------------------------------------------------
# Public Export Surface
# ---------------------------------------------------------------------------


def test_top_level_exports_expose_user_coordination_types_only() -> None:
    _ = (ExpertPoolStats, ExpertSlabPool, ExpertWave, FieldSpec, SlotSchema)
    top_all = set(piper_offload.__all__)
    assert {
        "DeviceTransferContext",
        "ExpertPoolStats",
        "ExpertSlabPool",
        "ExpertWave",
        "FieldSpec",
        "SlotSchema",
    } <= top_all
    removed_or_internal = {
        "ArenaCapacityError",
        "ArenaFieldSpec",
        "BudgetTenantHandle",
        "HighSlotLayout",
        "KvBatch",
        "KvChunkPool",
        "KvPoolStats",
        "LowSlotLayout",
        "SideFieldSpec",
        "StreamLease",
        "TypedSidePool",
        "Uint8DualArena",
        "VramBudget",
        "VramBudgetExhaustedError",
        "VramReservation",
    }
    assert top_all.isdisjoint(removed_or_internal)


# ---------------------------------------------------------------------------
# StreamLease
# ---------------------------------------------------------------------------


def test_stream_lease_multi_reader_and_selective_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fake_stream_cls = _make_fake_stream_types()
    alloc_stream = fake_stream_cls()
    copy_stream = fake_stream_cls()
    reader_a = fake_stream_cls()
    reader_b = fake_stream_cls()
    side_stream = fake_stream_cls()
    lease = StreamLease(cast(torch.cuda.Stream, alloc_stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    lease.stage_with(lambda: None, cast(torch.cuda.Stream, copy_stream))
    ready = copy_stream.events[-1]
    assert lease.is_staged
    assert not lease.is_acquired
    assert lease.reader_count == 0

    lease.acquire(cast(torch.cuda.Stream, reader_a), exclusive=False)
    lease.acquire(cast(torch.cuda.Stream, reader_b), exclusive=False)
    assert lease.is_acquired
    assert lease.reader_count == 2
    assert reader_a.waited_events == [ready]
    assert reader_b.waited_events == [ready]

    with pytest.raises(RuntimeError, match="already acquired"):
        lease.acquire(cast(torch.cuda.Stream, side_stream), exclusive=True)

    lease.record_stream(cast(torch.cuda.Stream, side_stream))
    assert side_stream.waited_events == [ready]
    with pytest.raises(ValueError, match="has not acquired"):
        lease.release(cast(torch.cuda.Stream, side_stream))

    lease.release(cast(torch.cuda.Stream, reader_a))
    assert lease.is_acquired
    assert lease.reader_count == 1
    assert len(reader_a.events) == 1
    assert side_stream.events == []
    with pytest.raises(ValueError, match="has not acquired"):
        lease.release(cast(torch.cuda.Stream, reader_a))

    with pytest.raises(RuntimeError, match="while it is in use"):
        lease.stage_with(lambda: None, cast(torch.cuda.Stream, copy_stream))

    # Final release snapshots reader_b and registered side_stream together.
    lease.release(cast(torch.cuda.Stream, reader_b))
    assert not lease.is_acquired
    assert lease.reader_count == 0
    assert len(reader_b.events) == 1
    assert len(side_stream.events) == 1

    # Restaging clears dependencies and orders copy_stream after prior readers.
    lease.stage_with(lambda: None, cast(torch.cuda.Stream, copy_stream))
    assert ready in copy_stream.waited_events
    assert reader_a.events[0] in copy_stream.waited_events
    assert reader_b.events[0] in copy_stream.waited_events
    assert side_stream.events[0] in copy_stream.waited_events

    lease.synchronize_and_reset()
    assert not lease.is_staged


def test_stream_lease_synchronize_and_reset_avoids_whole_allocation_stream_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fake_stream_cls = _make_fake_stream_types()
    alloc_stream = fake_stream_cls()
    copy_stream = fake_stream_cls()
    lease = StreamLease(cast(torch.cuda.Stream, alloc_stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    assert len(alloc_stream.events) == 1
    alloc_event = alloc_stream.events[0]

    # First write on another stream waits on the allocation event rather than draining alloc_stream.
    lease.stage_with(lambda: None, cast(torch.cuda.Stream, copy_stream))
    assert copy_stream.waited_events == [alloc_event]
    assert copy_stream.waited_streams == []
    ready_event = copy_stream.events[0]

    lease.acquire(cast(torch.cuda.Stream, alloc_stream), exclusive=True)
    lease.release()
    release_event = alloc_stream.events[1]

    lease.synchronize_and_reset()
    assert ready_event.synchronize_calls == 1
    assert release_event.synchronize_calls == 1
    assert alloc_stream.synchronize_calls == 0

    # Unstaged lease syncs only its allocation event, never draining later work on alloc_stream.
    unstaged_stream = fake_stream_cls()
    unstaged = StreamLease(cast(torch.cuda.Stream, unstaged_stream))
    unstaged.synchronize_and_reset()
    assert unstaged_stream.events[0].synchronize_calls == 1
    assert unstaged_stream.synchronize_calls == 0


def test_stream_lease_acquire_rolls_back_on_wait_event_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fake_stream_cls = _make_fake_stream_types()
    alloc_stream = fake_stream_cls()
    copy_stream = fake_stream_cls()
    flaky_reader = fake_stream_cls(wait_failures=1)
    healthy_reader = fake_stream_cls()
    lease = StreamLease(cast(torch.cuda.Stream, alloc_stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    lease.stage_with(lambda: None, cast(torch.cuda.Stream, copy_stream))
    with pytest.raises(Interrupt):
        lease.acquire(cast(torch.cuda.Stream, flaky_reader), exclusive=True)

    assert not lease.is_acquired
    assert lease.reader_count == 0
    assert not lease._exclusive
    assert lease._stream_readers == {}
    # Subsequent exclusive acquire succeeds cleanly once wait_event recovers.
    lease.acquire(cast(torch.cuda.Stream, healthy_reader), exclusive=True)
    assert lease.is_acquired
    assert lease.reader_count == 1
    lease.release()
    lease.synchronize_and_reset()


def test_stream_lease_write_guards_and_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fake_stream_cls = _make_fake_stream_types()
    alloc_stream = fake_stream_cls()
    compute_stream = fake_stream_cls()
    reader_stream = fake_stream_cls()
    failing_writer = fake_stream_cls(record_failures=1)
    lease = StreamLease(cast(torch.cuda.Stream, alloc_stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    with lease.write(cast(torch.cuda.Stream, compute_stream)):
        with pytest.raises(RuntimeError, match="write is active"):
            with lease.write(cast(torch.cuda.Stream, compute_stream)):
                pass
        with pytest.raises(RuntimeError, match="write is active"):
            lease.stage_with(lambda: None, cast(torch.cuda.Stream, compute_stream))
        with pytest.raises(RuntimeError, match="write is active"):
            lease.acquire(cast(torch.cuda.Stream, reader_stream))
        with pytest.raises(RuntimeError, match="write is active"):
            lease.synchronize_and_reset()
    assert lease.is_staged

    # Interrupt inside write() while record_event also fails still retains writer stream for sync.
    with pytest.raises(Interrupt):
        with lease.write(cast(torch.cuda.Stream, failing_writer)):
            raise Interrupt("aborted during kernel launch")
    assert not lease.is_staged
    assert cast(torch.cuda.Stream, failing_writer) in lease._recorded_streams
    lease.synchronize_and_reset()
    assert compute_stream.events[0].synchronize_calls == 1
    assert failing_writer.synchronize_calls == 1
    assert alloc_stream.synchronize_calls == 0


def test_stream_lease_release_retry_and_sync_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fake_stream_cls = _make_fake_stream_types()

    class FlakySyncStream(fake_stream_cls):
        def __init__(self, *, sync_failures: int = 0, **kwargs: object) -> None:
            super().__init__(**kwargs)  # type: ignore[arg-type]
            self.sync_failures = sync_failures

        def synchronize(self) -> None:
            self.synchronize_calls += 1
            if self.sync_failures:
                self.sync_failures -= 1
                raise Interrupt("sync failed")

    alloc_stream = FlakySyncStream()
    compute_stream = FlakySyncStream()
    reader_stream = FlakySyncStream(sync_failures=1)
    flaky_rec_stream = FlakySyncStream(record_failures=1)
    lease = StreamLease(cast(torch.cuda.Stream, alloc_stream))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    # Nested same-stream non-exclusive acquire decrements reader_count step by step.
    lease.stage_with(lambda: None, cast(torch.cuda.Stream, compute_stream))
    lease.acquire(cast(torch.cuda.Stream, reader_stream), exclusive=False)
    lease.acquire(cast(torch.cuda.Stream, reader_stream), exclusive=False)
    assert lease.reader_count == 2
    lease.release(cast(torch.cuda.Stream, reader_stream))
    assert lease.is_acquired
    assert lease.reader_count == 1
    lease.release(cast(torch.cuda.Stream, reader_stream))
    assert not lease.is_acquired

    # Release retry when an earlier release recorded some streams and raised on another.
    lease.acquire(cast(torch.cuda.Stream, reader_stream), exclusive=False)
    lease.record_stream(cast(torch.cuda.Stream, flaky_rec_stream))
    with pytest.raises(Interrupt):
        lease.release()
    assert lease.is_acquired
    lease.release(cast(torch.cuda.Stream, reader_stream))
    assert not lease.is_acquired

    # Interruption during consumer synchronization keeps acquired state intact for retry.
    lease.acquire(cast(torch.cuda.Stream, reader_stream), exclusive=True)
    with pytest.raises(Interrupt, match="sync failed"):
        lease.synchronize_and_reset()
    assert lease.is_acquired
    assert lease.is_staged
    lease.synchronize_and_reset()
    assert not lease.is_acquired
    assert not lease.is_staged
    assert reader_stream.synchronize_calls == 2
    assert alloc_stream.synchronize_calls == 0


@CUDA
def test_stream_lease_cuda_write_and_concurrent_readers() -> None:
    device = torch.device("cuda")
    alloc_stream = torch.cuda.current_stream(device)
    compute_stream = torch.cuda.Stream(device=device)
    reader_stream_a = torch.cuda.Stream(device=device)
    reader_stream_b = torch.cuda.Stream(device=device)

    gpu_buf = torch.empty((256,), dtype=torch.float32, device=device)
    expected = torch.arange(256, dtype=torch.float32) * 1.5
    lease = StreamLease(alloc_stream)
    try:
        with lease.write(compute_stream):
            gpu_buf.copy_(torch.arange(256, dtype=torch.float32, device=device) * 1.5)
        assert lease.is_staged

        lease.acquire(reader_stream_a, exclusive=False)
        lease.acquire(reader_stream_b, exclusive=False)
        assert lease.reader_count == 2
        with torch.cuda.stream(reader_stream_a):
            read_a = gpu_buf.clone()
        with torch.cuda.stream(reader_stream_b):
            read_b = gpu_buf * 2.0

        lease.release(reader_stream_a)
        lease.release(reader_stream_b)

        # Overwrite on compute_stream after readers released must wait for both readers.
        with lease.write(compute_stream):
            gpu_buf.zero_()

        reader_stream_a.synchronize()
        reader_stream_b.synchronize()
        compute_stream.synchronize()
        torch.testing.assert_close(read_a.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(read_b.cpu(), expected * 2.0, rtol=0, atol=0)
        torch.testing.assert_close(gpu_buf.cpu(), torch.zeros(256), rtol=0, atol=0)
    finally:
        lease.synchronize_and_reset()


# ---------------------------------------------------------------------------
# DeviceTransferContext
# ---------------------------------------------------------------------------


def test_device_transfer_context_rejects_non_cuda() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        DeviceTransferContext("cpu")
    with pytest.raises(ValueError, match="int"):
        DeviceTransferContext("cuda", stream_priority=True)


@CUDA
def test_device_transfer_context_close_does_not_deadlock_worker_and_retries_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Event()
    proceed = threading.Event()
    seen: list[object] = []

    with DeviceTransferContext("cuda") as ctx:
        fut = ctx.submit(
            lambda: (
                entered.set(),
                proceed.wait(timeout=5.0),
                seen.append((ctx.copy_stream, ctx.borrower_count, ctx.is_closed)),
            )
        )
        assert entered.wait(timeout=5.0)
        proceed.set()
        ctx.close()
        fut.result(timeout=5.0)
    assert len(seen) == 1
    assert seen[0][0] is not None
    assert seen[0][1] == 0
    assert seen[0][2] is False
    assert ctx.is_closed

    # Sync failure leaves ctx in CLOSING state (rejecting re-open/borrow) until retry succeeds.
    flaky_ctx = DeviceTransferContext("cuda")
    stream = flaky_ctx.ensure_stream()
    original_sync = stream.synchronize
    failed_once = False

    def fail_sync_once() -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise Interrupt("stream sync interrupted")
        original_sync()

    with monkeypatch.context() as patch:
        patch.setattr(stream, "synchronize", fail_sync_once)
        with pytest.raises(Interrupt, match="stream sync interrupted"):
            flaky_ctx.close()

    assert flaky_ctx.is_open
    assert not flaky_ctx.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        flaky_ctx.ensure_stream()
    with pytest.raises(RuntimeError, match="closed"):
        flaky_ctx._acquire_borrow()
    with pytest.raises(RuntimeError, match="closed"):
        flaky_ctx.submit(lambda: None)
    flaky_ctx.close()
    assert flaky_ctx.is_closed
    assert not flaky_ctx.is_open


@CUDA
def test_device_transfer_context_lazy_stream_without_thread_and_closed_guard() -> None:
    ctx = DeviceTransferContext("cuda")
    assert not ctx.is_open
    assert not ctx.is_closed
    assert ctx.borrower_count == 0

    stream = ctx.ensure_stream()
    assert stream is ctx.copy_stream
    assert ctx.executor is None
    assert ctx.is_open

    ctx.close()
    assert not ctx.is_open
    assert ctx.is_closed
    ctx.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        ctx.ensure_stream()
    with pytest.raises(RuntimeError, match="closed"):
        ctx.ensure()
    with pytest.raises(RuntimeError, match="closed"):
        ctx.submit(lambda: None)

    model = _BlockModel(num_blocks=2, width=16)
    offloader = ModelOffloader.from_module(model, OffloadConfig(offload_paths=("blocks",)))
    engine = residency_engine(offloader)
    with pytest.raises(RuntimeError, match="closed"):
        offloader.activate("cuda", transfer_context=ctx)
    assert engine.active_device is None
    assert not offloader.failed
    assert not engine.retains_resources


@CUDA
def test_device_transfer_context_rejects_mismatched_device() -> None:
    torch.manual_seed(0)
    model = _BlockModel(num_blocks=2, width=16)
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",)),
    )
    ctx = DeviceTransferContext(torch.device("cuda", 0))
    try:
        with pytest.raises(ValueError, match="does not match activation device"):
            offloader.activate(torch.device("cuda", 1), transfer_context=ctx)
        assert not offloader.failed
        assert not ctx.is_open
        assert ctx.borrower_count == 0
    finally:
        ctx.close()


def test_device_transfer_context_close_propagates_keyboard_interrupt_after_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.device_transfer as dt_mod

    sync_calls = 0

    class _FakeStream:
        def __init__(self, *, device: object, priority: int) -> None:
            self.device = device
            self.priority = priority

        def synchronize(self) -> None:
            nonlocal sync_calls
            sync_calls += 1

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    ctx = DeviceTransferContext("cuda:0")
    ctx.submit(lambda: None).result()
    executor = ctx.executor
    assert executor is not None
    shutdown_calls = 0
    original_shutdown = executor.shutdown

    def interrupting_shutdown(wait: bool = True, *, cancel_futures: bool = False) -> None:
        nonlocal shutdown_calls
        shutdown_calls += 1
        if shutdown_calls == 1:
            raise KeyboardInterrupt("injected interrupt during shutdown")
        original_shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(executor, "shutdown", interrupting_shutdown)
    with pytest.raises(KeyboardInterrupt, match="injected interrupt"):
        ctx.close()
    # Deferred interrupt waited for worker shutdown to finish, propagated, and left close retryable.
    assert shutdown_calls == 2
    assert sync_calls == 0
    assert not ctx.is_closed
    ctx.close()
    assert sync_calls == 1
    assert ctx.is_closed
    assert dt_mod._State.CLOSED is ctx._state


@CUDA
def test_device_transfer_context_shared_and_refuses_close_while_borrowed() -> None:
    torch.manual_seed(0)
    model_a = _BlockModel(num_blocks=3, width=32)
    model_b = _BlockModel(num_blocks=3, width=32)
    x = torch.randn(2, 32, device="cuda")
    with torch.inference_mode():
        expected_a = model_a.to("cuda")(x).cpu()
        model_a.cpu()
        expected_b = model_b.to("cuda")(x).cpu()
        model_b.cpu()

    cfg = OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=0)
    offloader_a = ModelOffloader.from_module(model_a, cfg)
    cache = ModelCache()
    spec_b = ModelSpec(key="model_b", factory=lambda: model_b, config=cfg)

    ctx = DeviceTransferContext("cuda")
    assert not ctx.is_open
    try:
        offloader_a.activate("cuda", vram_budget_bytes=0, transfer_context=ctx)
        assert ctx.borrower_count == 1
        with cache.use(spec_b, device="cuda", vram_budget_bytes=0, transfer_context=ctx) as active_b:
            assert ctx.borrower_count == 2
            with pytest.raises(RuntimeError, match="active borrowers"):
                ctx.close()
            with torch.inference_mode():
                out_a = model_a(x).cpu()
                out_b = active_b(x).cpu()
            engine_a = residency_engine(offloader_a)
            assert engine_a._copy_stream is ctx.copy_stream
            assert engine_a._executor is ctx.executor
            assert ctx.is_open

        assert ctx.borrower_count == 1
        assert ctx.is_open
        with torch.inference_mode():
            out_a2 = model_a(x).cpu()
        offloader_a.deactivate()
        assert ctx.borrower_count == 0
        assert ctx.is_open

        torch.testing.assert_close(out_a, expected_a, rtol=0, atol=0)
        torch.testing.assert_close(out_a2, expected_a, rtol=0, atol=0)
        torch.testing.assert_close(out_b, expected_b, rtol=0, atol=0)
    finally:
        if offloader_a.active_device is not None:
            offloader_a.deactivate()
        ctx.close()
    assert ctx.is_closed
    assert not ctx.is_open


# ---------------------------------------------------------------------------
# ResidencyEngine: Dynamic set_vram_budget & no_record_trace
# ---------------------------------------------------------------------------


def test_set_vram_budget_validation_and_cpu_session() -> None:
    model = _BlockModel(num_blocks=2, width=16)
    default_budget = 4096
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=default_budget),
    )
    with pytest.raises(RuntimeError, match="active session"):
        offloader.set_vram_budget(0)
    with pytest.raises(ValueError, match=">= 0"):
        offloader.set_vram_budget(-1)

    with activated_model(offloader, "cpu"):
        assert offloader.vram_budget_bytes == default_budget
        offloader.set_vram_budget(0)
        assert offloader.vram_budget_bytes == 0
        offloader.set_vram_budget(None)
        assert offloader.vram_budget_bytes is None
    # Session override does not mutate configured OffloadConfig default.
    assert offloader.vram_budget_bytes == default_budget


@CUDA
def test_set_vram_budget_shrinks_all_resident_evicts_to_zero_and_grows() -> None:
    torch.manual_seed(0)
    width = 32
    unit_bytes = width * width * 4
    model = _BlockModel(num_blocks=4, width=width)
    x = torch.randn(2, width, device="cuda")
    with torch.inference_mode():
        expected = model.to("cuda")(x).cpu()
        model.cpu()

    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=4 * unit_bytes),
    )
    with activated_model(offloader, "cuda"), torch.inference_mode():
        engine = residency_engine(offloader)
        assert engine.pool is not None
        assert engine.pool.live_slot_count == 4
        assert engine.pool.used_bytes == 4 * unit_bytes
        torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)

        # Shrink from all-resident (4 slots) to 2 slots: evicts idle excess immediately.
        offloader.set_vram_budget(2 * unit_bytes)
        assert offloader.vram_budget_bytes == 2 * unit_bytes
        assert engine.pool.used_bytes <= 2 * unit_bytes
        assert engine.pool.live_slot_count <= 2
        torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)

        # Shrink to 0 between forwards: releases parked active unit too -> 0 VRAM used.
        offloader.set_vram_budget(0)
        assert offloader.vram_budget_bytes == 0
        assert engine.pool.used_bytes == 0
        assert engine.pool.live_slot_count == 0
        torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)
        assert engine.pool.used_bytes == 0

        # Grow back to 3 slots and verify caching resumes cleanly.
        offloader.set_vram_budget(3 * unit_bytes)
        assert offloader.vram_budget_bytes == 3 * unit_bytes
        torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)
        assert engine.pool.live_slot_count == 3

        # Switch to strict 2-slot streaming (None).
        offloader.set_vram_budget(None)
        assert offloader.vram_budget_bytes is None
        assert engine.pool.live_slot_count <= 2
        torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)

    # Configured default is preserved for the next activation.
    assert offloader.vram_budget_bytes == 4 * unit_bytes


@CUDA
def test_set_vram_budget_mid_forward_does_not_detach_running_unit() -> None:
    torch.manual_seed(0)
    width = 32
    unit_bytes = width * width * 4
    model = _BlockModel(num_blocks=3, width=width)
    x = torch.randn(2, width, device="cuda")
    with torch.inference_mode():
        expected = model.to("cuda")(x).cpu()
        model.cpu()

    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=3 * unit_bytes),
    )
    hook_fired = False

    def shrink_during_block1(_module: nn.Module, _args: tuple[object, ...]) -> None:
        nonlocal hook_fired
        if not hook_fired:
            hook_fired = True
            offloader.set_vram_budget(0)

    with activated_model(offloader, "cuda"), torch.inference_mode():
        handle = model.blocks[1].register_forward_pre_hook(shrink_during_block1)
        try:
            out = model(x).cpu()
        finally:
            handle.remove()
        assert hook_fired
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        engine = residency_engine(offloader)
        assert engine.pool is not None
        assert engine.pool.used_bytes == 0


@CUDA
def test_set_vram_budget_releases_after_base_exception_and_whole_model() -> None:
    torch.manual_seed(0)
    width = 32
    unit_bytes = width * width * 4
    model = _BlockModel(num_blocks=3, width=width)
    x = torch.randn(2, width, device="cuda")
    with torch.inference_mode():
        expected = model.to("cuda")(x).cpu()
        model.cpu()

    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=3 * unit_bytes),
    )

    def raise_interrupt(_module: nn.Module, _args: tuple[object, ...]) -> None:
        raise Interrupt("base exception mid-forward")

    with DeviceTransferContext("cuda") as ctx:
        with activated_model(offloader, "cuda", transfer_context=ctx), torch.inference_mode():
            engine = residency_engine(offloader)
            assert engine.pool is not None
            handle = model.blocks[1].register_forward_pre_hook(raise_interrupt)
            try:
                with pytest.raises(Interrupt, match="base exception mid-forward"):
                    model(x)
            finally:
                handle.remove()

            # BaseException skipped always_call post-hook; set_vram_budget(0) must still free slot!
            offloader.set_vram_budget(0)
            assert engine.pool.used_bytes == 0
            assert engine.pool.live_slot_count == 0
            torch.testing.assert_close(model(x).cpu(), expected, rtol=0, atol=0)
            with pytest.raises(TypeError, match="int or None"):
                offloader.set_vram_budget(True)
        assert ctx.borrower_count == 0

    res_model = _BlockModel(num_blocks=2, width=16)
    res_offloader = ModelOffloader.from_module(res_model, OffloadConfig(offload_paths=()))
    with activated_model(res_offloader, "cuda"):
        res_offloader.set_vram_budget(0)
        assert res_offloader.vram_budget_bytes == 0
    assert res_offloader.vram_budget_bytes is None


@CUDA
def test_set_vram_budget_prefetch_error_and_primary_error_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import Future

    from piper_offload.residency_engine import _LookaheadTask
    from piper_offload.vram_pool import ElasticVramPool

    torch.manual_seed(0)
    width = 32
    unit_bytes = width * width * 4
    model = _BlockModel(num_blocks=3, width=width)
    x = torch.randn(2, width, device="cuda")
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=3 * unit_bytes),
    )

    with activated_model(offloader, "cuda"), torch.inference_mode():
        engine = residency_engine(offloader)
        assert engine.pool is not None
        _ = model(x)

        bad_future: Future[None] = Future()
        bad_future.set_exception(RuntimeError("lookahead failed"))
        slot = engine.pool._slots[0]
        slot.checked_out = True
        engine._lookahead = _LookaheadTask(unit_idx=0, slot=slot, future=bad_future)
        with pytest.raises(RuntimeError, match="lookahead failed"):
            offloader.set_vram_budget(unit_bytes)
        assert offloader.vram_budget_bytes == unit_bytes
        assert engine.pool.used_bytes <= unit_bytes

        bad_future2: Future[None] = Future()
        bad_future2.set_exception(RuntimeError("secondary lookahead err"))
        slot2 = engine.pool._slots[0]
        slot2.checked_out = True
        engine._lookahead = _LookaheadTask(unit_idx=0, slot=slot2, future=bad_future2)
        with monkeypatch.context() as patch:
            patch.setattr(
                ElasticVramPool,
                "set_budget_bytes",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("primary close err")),
            )
            with pytest.raises(RuntimeError, match="primary close err"):
                offloader.set_vram_budget(0)


@CUDA
def test_no_record_trace_isolates_mtp_draft_history() -> None:
    torch.manual_seed(0)
    model = _BlockModel(num_blocks=4, width=32)
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=0),
    )
    x = torch.randn(2, 32, device="cuda")
    try:
        with activated_model(offloader, "cuda"), torch.inference_mode():
            engine = residency_engine(offloader)
            assert engine.is_recording_trace
            for idx in (0, 1, 2, 0, 1, 2):
                x = model.blocks[idx](x)
            assert engine._predictor is not None
            hist_before = list(engine._predictor._history)
            assert hist_before == [0, 1, 2, 0, 1, 2]
            assert engine._predictor.next_after(0) == 1

            with offloader.no_record_trace():
                assert not engine.is_recording_trace
                model.blocks[0](x)
                with offloader.no_record_trace():
                    assert not engine.is_recording_trace
                    model.blocks[3](x)
                assert not engine.is_recording_trace
                model.blocks[2](x)

            assert engine.is_recording_trace
            assert list(engine._predictor._history) == hist_before
            assert engine._predictor.next_after(0) == 1
    finally:
        if offloader.active_device is not None:
            offloader.deactivate()


# ---------------------------------------------------------------------------
# _WaveReleaseTracker
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _DummyWaveSlot:
    slot_id: int
    active_readers: int = 0
    lease: StreamLease | None = None
    lease_lock: threading.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.lease_lock = threading.Lock()


@CUDA
def test_wave_tracker_overlapping_handoff_during_reap_preserves_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    device = torch.device("cuda")
    lock = threading.Lock()
    tracker = slab_mod._WaveReleaseTracker(device, lock)
    stream = torch.cuda.current_stream(device)

    slot = _DummyWaveSlot(slot_id=0, lease=StreamLease(stream))
    assert slot.lease is not None
    slot.lease.stage_with(lambda: None, stream)

    lease1 = tracker.new_lease()
    lease2 = tracker.new_lease()
    with lock:
        lease1.add_unlocked(slot)  # type: ignore[arg-type]
        lease2.add_unlocked(slot)  # type: ignore[arg-type]
    lease1.acquire()
    lease2.acquire()
    lease1.handoff_to_pool()

    entered = threading.Event()
    proceed = threading.Event()
    reap_err: list[BaseException] = []
    orig_rel = slab_mod._release_slot_stream_lease

    def paused_rel(*args: object, **kwargs: object) -> tuple[bool, BaseException | None]:
        entered.set()
        proceed.wait(timeout=5.0)
        return orig_rel(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(slab_mod, "_release_slot_stream_lease", paused_rel)
    try:
        def run_reap() -> None:
            try:
                tracker.reap(lambda: False)
            except BaseException as exc:  # pragma: no cover
                reap_err.append(exc)

        t_reap = threading.Thread(target=run_reap)
        t_reap.start()
        assert entered.wait(timeout=5.0)
        monkeypatch.undo()
        lease2.handoff_to_pool()
        proceed.set()
        t_reap.join(timeout=5.0)
        assert not reap_err
        assert len(tracker.pending) == 1
        tracker.reap(lambda: False)
        assert slot.active_readers == 0
        assert len(tracker.pending) == 0
    finally:
        entered.set()
        proceed.set()
        monkeypatch.undo()
        slot.lease.synchronize_and_reset()


@CUDA
def test_wave_lease_release_propagates_interrupt_after_successful_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    device = torch.device("cuda")
    lock = threading.Lock()
    tracker = slab_mod._WaveReleaseTracker(device, lock)
    stream = torch.cuda.current_stream(device)
    slot_a = _DummyWaveSlot(slot_id=0, lease=StreamLease(stream))
    assert slot_a.lease is not None
    slot_a.lease.stage_with(lambda: None, stream)

    orig_rel = slab_mod._release_slot_stream_lease

    def release_with_interrupt(
        slot: object,
        release_stream: torch.cuda.Stream,
        end_streams: tuple[torch.cuda.Stream, ...],
    ) -> tuple[bool, BaseException | None]:
        ok, _err = orig_rel(slot, release_stream, end_streams)  # type: ignore[arg-type]
        return ok, Interrupt("retry-succeeded-interrupt")

    try:
        lease1 = tracker.new_lease()
        with lock:
            lease1.add_unlocked(slot_a)  # type: ignore[arg-type]
        lease1.acquire()
        monkeypatch.setattr(slab_mod, "_release_slot_stream_lease", release_with_interrupt)
        with pytest.raises(Interrupt, match="retry-succeeded-interrupt"):
            lease1.release()
        assert slot_a.active_readers == 0
    finally:
        monkeypatch.undo()
        slot_a.lease.synchronize_and_reset()


@CUDA
def test_wave_tracker_reap_propagates_interrupt_after_successful_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    device = torch.device("cuda")
    lock = threading.Lock()
    tracker = slab_mod._WaveReleaseTracker(device, lock)
    stream = torch.cuda.current_stream(device)

    slot_a = _DummyWaveSlot(slot_id=0, lease=StreamLease(stream))
    slot_b = _DummyWaveSlot(slot_id=1, lease=StreamLease(stream))
    assert slot_a.lease is not None and slot_b.lease is not None
    slot_a.lease.stage_with(lambda: None, stream)
    slot_b.lease.stage_with(lambda: None, stream)

    orig_rel = slab_mod._release_slot_stream_lease
    calls = 0

    def release_first_with_interrupt(
        slot: object,
        release_stream: torch.cuda.Stream,
        end_streams: tuple[torch.cuda.Stream, ...],
    ) -> tuple[bool, BaseException | None]:
        nonlocal calls
        calls += 1
        ok, _err = orig_rel(slot, release_stream, end_streams)  # type: ignore[arg-type]
        return (ok, Interrupt("retry-succeeded-interrupt")) if calls == 1 else (ok, None)

    try:
        lease2 = tracker.new_lease()
        with lock:
            lease2.add_unlocked(slot_a)  # type: ignore[arg-type]
            lease2.add_unlocked(slot_b)  # type: ignore[arg-type]
        lease2.acquire()
        lease2.handoff_to_pool()
        assert len(tracker.pending) == 2
        monkeypatch.setattr(slab_mod, "_release_slot_stream_lease", release_first_with_interrupt)
        with pytest.raises(Interrupt, match="retry-succeeded-interrupt"):
            tracker.reap(lambda: False)
        monkeypatch.undo()
        assert slot_a.active_readers == 0
        assert slot_b.active_readers == 1
        assert len(tracker.pending) == 1
        tracker.reap(lambda: False)
        assert slot_b.active_readers == 0
        assert len(tracker.pending) == 0
    finally:
        monkeypatch.undo()
        slot_a.lease.synchronize_and_reset()
        slot_b.lease.synchronize_and_reset()
