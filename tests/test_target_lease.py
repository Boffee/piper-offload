"""CUDA target lease ordering and stream lifetime."""

import contextlib
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn

from piper_offload import LazyStateDict, host_pin_manager
from piper_offload._bound_group import (
    BoundGroup,
    GroupLoadPlan,
    GroupTarget,
    capture_module_entries,
    validate_module_bind,
)
from piper_offload._host_weights import capture_host_value, storage_sources
from piper_offload.target_lease import CudaTargetLease
from tests.conftest import Interrupt
from tests.test_checkpoint import _write as _write_safetensors

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _bind_group(module: nn.Module) -> BoundGroup:
    params, buffers = capture_module_entries(module)
    return BoundGroup.build(module, params, buffers)


def _file_linear_plan(tmp_path: Path, name: str, weight: torch.Tensor) -> GroupLoadPlan:
    path = tmp_path / f"{name}.safetensors"
    _write_safetensors(path, {"weight": weight})
    state_dict = LazyStateDict.open(path)
    meta_module = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta").requires_grad_(False)
    params = {"weight": capture_host_value(state_dict["weight"])}
    validate_module_bind(params, {}, meta_module)
    group = BoundGroup.build(meta_module, params, {})
    group.install_host()
    return group.resolve_load_plan()


def _set_acquired(lease: CudaTargetLease, value: bool) -> None:
    sl = lease.stream_lease
    if value:
        sl._acquired_count = max(1, sl._acquired_count)
        sl._exclusive = True
    else:
        sl._acquired_count = 0
        sl._exclusive = False
        sl._stream_readers.clear()


@CUDA
def test_first_pinned_upload_waits_for_prior_work_on_reused_allocation(tmp_path: Path) -> None:
    plan = _file_linear_plan(tmp_path, "first", torch.full((64, 64), 7.0))
    device = torch.device("cuda")
    copy_stream = torch.cuda.Stream(device=device)
    allocation_stream = torch.cuda.current_stream(device)
    lease = None
    try:
        with host_pin_manager.acquire(storage_sources(plan.entries[0].source)) as pins:
            assert pins.registered_bytes > 0
            # Warm allocation and fill/copy kernels before enqueueing delayed
            # work, so lazy CUDA module loading cannot serialize the probe.
            warm = CudaTargetLease.allocate(plan, device, allocation_stream=allocation_stream)
            warm.stage(plan, copy_stream)
            warm.close()
            stale = torch.empty((64, 64), device=device).fill_(0)
            pointer = stale.data_ptr()
            torch.cuda._sleep(1)
            torch.cuda.synchronize(device)
            torch.cuda._sleep(500_000_000)
            stale.fill_(123)
            del stale

            lease = CudaTargetLease.allocate(plan, device, allocation_stream=allocation_stream)
            assert lease.target.params[0].param.data_ptr() == pointer
            assert not allocation_stream.query()
            lease.stage(plan, copy_stream, non_blocking=True)
            actual = lease.acquire(allocation_stream).params[0].param.cpu()
            copy_stream.synchronize()
            torch.testing.assert_close(actual, torch.full((64, 64), 7.0))
    finally:
        if lease is not None:
            lease.close()
        host_pin_manager.clear()


@CUDA
def test_stage_is_registry_pure_and_reuse_waits_for_consumer() -> None:
    torch.manual_seed(0)
    first = nn.Linear(32, 32, bias=False)
    second = nn.Linear(32, 32, bias=False)
    for module in (first, second):
        module.weight.requires_grad_(False)
    value = torch.randn(4, 32)
    expected_first = first(value).cuda()
    expected_second = second(value).cuda()
    first_instance = _bind_group(first)
    second_instance = _bind_group(second)
    device = torch.device("cuda")
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    first_plan = first_instance.resolve_load_plan()
    second_plan = second_instance.resolve_load_plan()
    lease = CudaTargetLease.allocate(first_plan, device)

    lease.stage(first_plan, copy_stream)
    assert first.weight.device.type == "cpu"
    with torch.cuda.stream(compute_stream):
        first_plan.install_target(lease.acquire(compute_stream))
        actual_first = first(value.cuda())
    first_instance.install_host()
    lease.release()

    lease.stage(second_plan, copy_stream)
    assert second.weight.device.type == "cpu"
    with torch.cuda.stream(compute_stream):
        second_plan.install_target(lease.acquire(compute_stream))
        actual_second = second(value.cuda())
    second_instance.install_host()
    lease.release()
    lease.close()

    torch.cuda.synchronize(device)
    torch.testing.assert_close(actual_first, expected_first)
    torch.testing.assert_close(actual_second, expected_second)


def test_close_synchronizes_target_work_before_drop() -> None:
    class Event:
        def __init__(self) -> None:
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    class Stream:
        def __init__(self) -> None:
            self.synchronize_calls = 0
            self.events: list[Event] = []

        def record_event(self) -> Event:
            event = Event()
            self.events.append(event)
            return event

        def wait_event(self, _event: object) -> None:
            pass

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    allocation_stream = Stream()
    side_stream = Stream()
    consumer_stream = Stream()
    ready = Event()
    lease = CudaTargetLease(
        cast(GroupTarget, object()),
        cast(torch.cuda.Stream, allocation_stream),
    )
    lease.stream_lease._ready_event = cast(torch.cuda.Event, ready)
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, consumer_stream))
    lease.record_stream(cast(torch.cuda.Stream, side_stream))

    lease.close()

    assert ready.synchronize_calls == 1
    assert allocation_stream.events[0].synchronize_calls == 1
    assert allocation_stream.synchronize_calls == 0
    assert consumer_stream.synchronize_calls == 1
    assert side_stream.synchronize_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        _ = lease.target


def test_failed_close_keeps_the_target_for_a_retry() -> None:
    class Event:
        def synchronize(self) -> None:
            pass

    class Stream:
        def __init__(self, failures: int = 0) -> None:
            self.failures = failures
            self.synchronize_calls = 0

        def record_event(self) -> Event:
            return Event()

        def synchronize(self) -> None:
            self.synchronize_calls += 1
            if self.failures:
                self.failures -= 1
                raise Interrupt

    allocation_stream = Stream()
    consumer_stream = Stream(failures=1)
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, consumer_stream))

    with pytest.raises(Interrupt):
        lease.close()
    # Its work was not confirmed finished, so the lease still owns the target.
    assert lease.target is target

    lease.close()

    assert consumer_stream.synchronize_calls == 2
    with pytest.raises(RuntimeError, match="closed"):
        _ = lease.target


def test_restage_waits_for_every_actual_use_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stream:
        def __init__(self) -> None:
            self.waited_events: list[object] = []
            self.waited_streams: list[object] = []
            self.recorded = object()

        def wait_event(self, event: object) -> None:
            self.waited_events.append(event)

        def wait_stream(self, stream: object) -> None:
            self.waited_streams.append(stream)

        def record_event(self) -> object:
            return self.recorded

    class Plan:
        def __init__(self) -> None:
            self.copied = False

        def copy_to_target(self, *_args: object, **_kwargs: object) -> None:
            self.copied = True

    allocation_stream = Stream()
    first_consumer = Stream()
    second_consumer = Stream()
    copy_stream = Stream()
    ready = object()
    plan = Plan()
    lease = CudaTargetLease(
        cast(GroupTarget, object()),
        cast(torch.cuda.Stream, allocation_stream),
    )
    lease.stream_lease._ready_event = cast(torch.cuda.Event, ready)
    lease.stream_lease._staged = True
    lease.acquire(cast(torch.cuda.Stream, first_consumer))
    lease.record_stream(cast(torch.cuda.Stream, second_consumer))
    lease.release()
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda _stream: contextlib.nullcontext(),
    )

    lease.stage(
        cast(GroupLoadPlan, plan),
        cast(torch.cuda.Stream, copy_stream),
    )

    assert copy_stream.waited_events[0] is ready
    assert set(copy_stream.waited_events) == {
        ready,
        first_consumer.recorded,
        second_consumer.recorded,
    }
    assert copy_stream.waited_streams == []
    assert plan.copied
    assert lease.stream_lease._ready_event is copy_stream.recorded


def test_close_synchronizes_release_events_and_retries_on_failure() -> None:
    class Stream:
        def __init__(self, failures: int = 0) -> None:
            self.synchronize_calls = 0
            self.event = Event(failures=failures)

        def record_event(self) -> object:
            return self.event

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    class Event:
        def __init__(self, failures: int = 0) -> None:
            self.failures = failures
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1
            if self.failures:
                self.failures -= 1
                raise Interrupt

    allocation_stream = Stream()
    consumer_stream = Stream(failures=1)
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, consumer_stream))
    lease.release()

    with pytest.raises(Interrupt):
        lease.close()
    assert lease.target is target
    assert allocation_stream.event.synchronize_calls == 1
    assert consumer_stream.event.synchronize_calls == 1
    assert allocation_stream.synchronize_calls == 0

    lease.close()

    assert allocation_stream.event.synchronize_calls == 1
    assert consumer_stream.event.synchronize_calls == 2
    assert allocation_stream.synchronize_calls == 0
    assert consumer_stream.synchronize_calls == 0
    with pytest.raises(RuntimeError, match="closed"):
        _ = lease.target


@CUDA
def test_restage_after_release_overlaps_later_compute(tmp_path: Path) -> None:
    first_w = torch.randn(64, 64)
    second_w = torch.randn(64, 64)
    first_plan = _file_linear_plan(tmp_path, "first_overlap", first_w)
    second_plan = _file_linear_plan(tmp_path, "second_overlap", second_w)
    device = torch.device("cuda")
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    lease = None
    try:
        sources = [
            *storage_sources(first_plan.entries[0].source),
            *storage_sources(second_plan.entries[0].source),
        ]
        with host_pin_manager.acquire(sources) as pins:
            assert pins.registered_bytes > 0
            warm = CudaTargetLease.allocate(
                first_plan, device, allocation_stream=compute_stream
            )
            warm.stage(first_plan, copy_stream, non_blocking=True)
            warm.acquire(compute_stream)
            warm.release()
            warm.close()
            with torch.cuda.stream(compute_stream):
                torch.cuda._sleep(1)
            compute_stream.synchronize()

            lease = CudaTargetLease.allocate(
                first_plan, device, allocation_stream=compute_stream
            )
            lease.stage(first_plan, copy_stream, non_blocking=True)
            lease.acquire(compute_stream)
            lease.release()

            with torch.cuda.stream(compute_stream):
                torch.cuda._sleep(500_000_000)

            lease.stage(second_plan, copy_stream, non_blocking=True)
            copy_stream.synchronize()
            assert not compute_stream.query()
            torch.testing.assert_close(
                lease.target.params[0].param.cpu(),
                second_w,
            )
    finally:
        compute_stream.synchronize()
        if lease is not None:
            lease.close()
        host_pin_manager.clear()


@CUDA
def test_restage_after_release_still_waits_for_prior_compute(tmp_path: Path) -> None:
    first_w = torch.full((64, 64), 3.0)
    second_w = torch.full((64, 64), 9.0)
    first_plan = _file_linear_plan(tmp_path, "first_wait", first_w)
    second_plan = _file_linear_plan(tmp_path, "second_wait", second_w)
    device = torch.device("cuda")
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    lease = None
    try:
        sources = [
            *storage_sources(first_plan.entries[0].source),
            *storage_sources(second_plan.entries[0].source),
        ]
        with host_pin_manager.acquire(sources) as pins:
            assert pins.registered_bytes > 0
            warm = CudaTargetLease.allocate(
                first_plan, device, allocation_stream=compute_stream
            )
            warm.stage(first_plan, copy_stream, non_blocking=True)
            warm.acquire(compute_stream)
            warm.release()
            warm.close()
            with torch.cuda.stream(compute_stream):
                torch.cuda._sleep(1)
            compute_stream.synchronize()

            lease = CudaTargetLease.allocate(
                first_plan, device, allocation_stream=compute_stream
            )
            lease.stage(first_plan, copy_stream, non_blocking=True)
            target = lease.acquire(compute_stream)
            with torch.cuda.stream(compute_stream):
                torch.cuda._sleep(500_000_000)
                observed = target.params[0].param.clone()
            lease.release()

            lease.stage(second_plan, copy_stream, non_blocking=True)
            assert not copy_stream.query()
            compute_stream.synchronize()
            copy_stream.synchronize()
            torch.testing.assert_close(observed.cpu(), first_w)
            torch.testing.assert_close(
                lease.target.params[0].param.cpu(),
                second_w,
            )
    finally:
        compute_stream.synchronize()
        if lease is not None:
            lease.close()
        host_pin_manager.clear()


def test_stage_failure_preserves_dependencies_and_staged_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEvent:
        def __init__(self) -> None:
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    class FakeStream:
        def __init__(self, *, record_failures: int = 0) -> None:
            self.record_failures = record_failures
            self.events: list[FakeEvent] = []
            self.synchronize_calls = 0

        def wait_event(self, _event: FakeEvent) -> None:
            pass

        def wait_stream(self, _stream: FakeStream) -> None:
            pass

        def record_event(self) -> FakeEvent:
            if self.record_failures:
                self.record_failures -= 1
                raise Interrupt
            event = FakeEvent()
            self.events.append(event)
            return event

        def synchronize(self) -> None:
            self.synchronize_calls += 1

        def _as_parameter_(self) -> None:
            return None

        @property
        def device_index(self) -> int:
            return 0

        @property
        def cuda_stream(self) -> int:
            return 0

    class FakePlan:
        def __init__(self, *, fail_copy: bool = False) -> None:
            self.fail_copy = fail_copy

        def copy_to_target(self, _target: GroupTarget, *, non_blocking: bool) -> None:
            assert non_blocking is True
            if self.fail_copy:
                raise Interrupt

    allocation_stream = FakeStream()
    prior_stream = FakeStream()
    unrecorded_stream = FakeStream()
    copy_stream = FakeStream(record_failures=1)
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, prior_stream))
    lease.release()
    release_event = prior_stream.events[0]
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, unrecorded_stream))
    _set_acquired(lease, False)

    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())

    # Record failures during finally leave prior dependencies and staged=False.
    with pytest.raises(Interrupt):
        lease.stage(cast(GroupLoadPlan, FakePlan(fail_copy=False)), cast(torch.cuda.Stream, copy_stream))
    assert not lease.is_staged
    assert lease.stream_lease._ready_event is None
    assert release_event in lease.stream_lease._release_events.values()
    assert cast(torch.cuda.Stream, unrecorded_stream) in lease.stream_lease._recorded_streams
    assert cast(torch.cuda.Stream, copy_stream) in lease.stream_lease._recorded_streams
    # release() is a no-op when unacquired so cleanup dependencies stay intact.
    lease.release()
    assert cast(torch.cuda.Stream, unrecorded_stream) in lease.stream_lease._recorded_streams
    assert cast(torch.cuda.Stream, copy_stream) in lease.stream_lease._recorded_streams
    with pytest.raises(RuntimeError, match="must be staged"):
        lease.acquire(cast(torch.cuda.Stream, prior_stream))

    # A partial copy failure whose record_event succeeds captures prior dependencies
    # into a new ready_event and still leaves staged=False.
    with pytest.raises(Interrupt):
        lease.stage(cast(GroupLoadPlan, FakePlan(fail_copy=True)), cast(torch.cuda.Stream, copy_stream))
    assert not lease.is_staged
    assert lease.stream_lease._ready_event is copy_stream.events[0]
    assert lease.stream_lease._release_events == {}
    assert lease.stream_lease._recorded_streams == set()

    lease.close()
    assert copy_stream.events[0].synchronize_calls == 1
    assert allocation_stream.synchronize_calls == 0


def test_release_interruption_preserves_remaining_streams() -> None:
    record_calls = 0

    class Event:
        def __init__(self) -> None:
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    class Stream:
        def __init__(self, *, count_records: bool = True) -> None:
            self.count_records = count_records
            self.event: Event | None = None
            self.synchronize_calls = 0

        def record_event(self) -> Event:
            nonlocal record_calls
            if self.count_records:
                record_calls += 1
                if record_calls == 2:
                    raise Interrupt
            self.event = Event()
            return self.event

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    allocation_stream = Stream(count_records=False)
    stream_a = Stream()
    stream_b = Stream()
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    _set_acquired(lease, True)
    lease.record_stream(cast(torch.cuda.Stream, stream_a))
    lease.record_stream(cast(torch.cuda.Stream, stream_b))

    with pytest.raises(Interrupt):
        lease.release()

    assert lease.is_acquired
    assert len(lease.stream_lease._release_events) == 1
    assert len(lease.stream_lease._recorded_streams) == 1
    with pytest.raises(RuntimeError, match="while it is in use"):
        lease.stage(cast(GroupLoadPlan, object()), cast(torch.cuda.Stream, allocation_stream))

    lease.close()

    assert not lease.is_acquired
    recorded = [s for s in (stream_a, stream_b) if s.event is not None]
    unrecorded = [s for s in (stream_a, stream_b) if s.event is None]
    assert len(recorded) == 1
    assert len(unrecorded) == 1
    assert recorded[0].event is not None and recorded[0].event.synchronize_calls == 1
    assert unrecorded[0].synchronize_calls == 1
    assert allocation_stream.event is not None and allocation_stream.event.synchronize_calls == 1
    assert allocation_stream.synchronize_calls == 0

    # Retrying release() finishes snapshotting the remaining stream and clears acquired state.
    record_calls = 0
    retry_stream_a = Stream()
    retry_stream_b = Stream()
    retry_lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    _set_acquired(retry_lease, True)
    retry_lease.record_stream(cast(torch.cuda.Stream, retry_stream_a))
    retry_lease.record_stream(cast(torch.cuda.Stream, retry_stream_b))
    with pytest.raises(Interrupt):
        retry_lease.release()
    assert retry_lease.is_acquired
    retry_lease.release()
    assert not retry_lease.is_acquired
    assert retry_lease.stream_lease._recorded_streams == set()
    assert len(retry_lease.stream_lease._release_events) == 2
    retry_lease.close()


def test_acquire_preserves_staged_and_skips_redundant_wait_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Event:
        def synchronize(self) -> None:
            pass

    class Stream:
        def __init__(self) -> None:
            self.wait_calls: list[object] = []
            self.events: list[Event] = []

        def wait_event(self, event: object) -> None:
            self.wait_calls.append(event)

        def wait_stream(self, _stream: object) -> None:
            pass

        def record_event(self) -> Event:
            event = Event()
            self.events.append(event)
            return event

        def synchronize(self) -> None:
            pass

    class Plan:
        def copy_to_target(self, *_args: object, **_kwargs: object) -> None:
            pass

    allocation_stream = Stream()
    copy_stream = Stream()
    stream_a = Stream()
    stream_b = Stream()
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    ready_event = cast(torch.cuda.Event, Event())
    lease.stream_lease._ready_event = ready_event
    lease.stream_lease._staged = True

    first = lease.acquire(cast(torch.cuda.Stream, stream_a))
    assert first is target
    assert stream_a.wait_calls == [ready_event]
    lease.release()
    assert lease.is_staged

    # Re-acquiring on the same stream skips redundant wait_event.
    second = lease.acquire(cast(torch.cuda.Stream, stream_a))
    assert second is target
    assert stream_a.wait_calls == [ready_event]
    lease.release()

    # Acquiring on a distinct stream still waits on the ready event once.
    third = lease.acquire(cast(torch.cuda.Stream, stream_b))
    assert third is target
    assert stream_b.wait_calls == [ready_event]
    lease.release()

    # Re-staging via stage() clears waited streams so stream_a must wait again.
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    lease.stage(cast(GroupLoadPlan, Plan()), cast(torch.cuda.Stream, copy_stream))
    new_event = copy_stream.events[-1]
    fourth = lease.acquire(cast(torch.cuda.Stream, stream_a))
    assert fourth is target
    assert stream_a.wait_calls == [ready_event, new_event]
    lease.release()
    lease.close()


def test_record_stream_orders_distinct_stream_after_ready_event_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Event:
        def synchronize(self) -> None:
            pass

    class Stream:
        def __init__(self) -> None:
            self.wait_calls: list[object] = []
            self.events: list[Event] = []

        def wait_event(self, event: object) -> None:
            self.wait_calls.append(event)

        def wait_stream(self, _stream: object) -> None:
            pass

        def record_event(self) -> Event:
            event = Event()
            self.events.append(event)
            return event

        def synchronize(self) -> None:
            pass

    class Plan:
        def copy_to_target(self, *_args: object, **_kwargs: object) -> None:
            pass

    allocation_stream = Stream()
    copy_stream = Stream()
    stream_a = Stream()
    stream_b = Stream()
    target = cast(GroupTarget, object())
    lease = CudaTargetLease(target, cast(torch.cuda.Stream, allocation_stream))
    ready_event = cast(torch.cuda.Event, Event())
    lease.stream_lease._ready_event = ready_event
    lease.stream_lease._staged = True

    lease.acquire(cast(torch.cuda.Stream, stream_a))
    assert stream_a.wait_calls == [ready_event]

    lease.record_stream(cast(torch.cuda.Stream, stream_b))
    assert stream_b.wait_calls == [ready_event]

    # Repeated recording on the same stream skips redundant wait_event.
    lease.record_stream(cast(torch.cuda.Stream, stream_b))
    assert stream_b.wait_calls == [ready_event]
    lease.release()

    # Re-staging via stage() clears waited streams so stream_b waits again on the new event.
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    lease.stage(cast(GroupLoadPlan, Plan()), cast(torch.cuda.Stream, copy_stream))
    new_event = copy_stream.events[-1]
    lease.acquire(cast(torch.cuda.Stream, stream_a))
    lease.record_stream(cast(torch.cuda.Stream, stream_b))
    assert stream_b.wait_calls == [ready_event, new_event]
    lease.release()
    lease.close()


@CUDA
def test_allocate_honors_stream_pool_and_default_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = nn.Linear(16, 16, bias=True).requires_grad_(False)
    module.register_buffer("scale_buf", torch.ones(4))
    plan = _bind_group(module).resolve_load_plan()
    device = torch.device("cuda")
    custom_stream = torch.cuda.Stream(device=device)
    observed: list[torch.cuda.Stream] = []
    original_allocate = GroupLoadPlan.allocate_target

    def wrapped_allocate(
        self_plan: GroupLoadPlan,
        dev: torch.device,
    ) -> GroupTarget:
        observed.append(torch.cuda.current_stream(dev))
        return original_allocate(self_plan, dev)

    monkeypatch.setattr(GroupLoadPlan, "allocate_target", wrapped_allocate)
    lease = CudaTargetLease.allocate(
        plan,
        device,
        allocation_stream=custom_stream,
    )
    try:
        assert lease.allocation_stream is custom_stream
        assert len(lease.target.buffers) == 1
        assert plan.buffers[0].names == ("scale_buf",)
    finally:
        lease.close()

    with torch.cuda.stream(custom_stream):
        default_lease = CudaTargetLease.allocate(plan, device)
        try:
            assert default_lease.allocation_stream == torch.cuda.default_stream(device)
        finally:
            default_lease.close()

    assert observed == [
        custom_stream,
        torch.cuda.default_stream(device),
    ]


def test_acquire_records_stream_once(monkeypatch: pytest.MonkeyPatch) -> None:
    class Event:
        def synchronize(self) -> None:
            pass

    class Stream:
        def wait_event(self, _event: object) -> None:
            pass

        def record_event(self) -> Event:
            return Event()

        def synchronize(self) -> None:
            pass

    allocation_stream = Stream()
    consumer_stream = Stream()
    lease = CudaTargetLease(
        cast(GroupTarget, object()),
        cast(torch.cuda.Stream, allocation_stream),
    )
    lease.stream_lease._ready_event = cast(torch.cuda.Event, Event())
    lease.stream_lease._staged = True

    record_calls = 0
    orig_record = lease.stream_lease.record_stream

    def spy_record(stream: torch.cuda.Stream) -> None:
        nonlocal record_calls
        record_calls += 1
        orig_record(stream)

    monkeypatch.setattr(lease.stream_lease, "record_stream", spy_record)
    lease.acquire(cast(torch.cuda.Stream, consumer_stream))
    assert record_calls == 1
    lease.release()
    lease.close()
