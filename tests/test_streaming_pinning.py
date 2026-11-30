"""Host registration across CUDA sessions and asynchronous copies."""

import mmap
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.test_checkpoint import _write as _write_safetensors

import piper_offload.merge as merge_module
import piper_offload.pin_manager as pin_module
from piper_offload._direct_io import DirectFileReader
from piper_offload.host_arena import ArenaAllocation
from piper_offload import (
    Adapter,
    BlockCompileConfig,
    LazyStateDict,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
    ParameterDelta,
    merge_adapter,
    ParameterValue,
    PinManager,
    QuantizedCheckpointTensor,
    ScaledLoRAFactor,
)
from piper_offload._host_registration import RuntimeHostRegistration
from piper_offload._parameter_update import build_parameter_transform
from piper_offload.host_module import HostModuleStore, ParameterOverride
from piper_offload.host_param import HostParam
from piper_offload.lora import LoRATransform
from piper_offload.target_lease import CudaTargetLease
from piper_offload.tensor_adapter_registry import param_representation, select_adapter
from tests._block_compile_helpers import _BlockModel, _make_offloader
from tests.conftest import CallbackParameterTransform, activated_model, residency_engine
from tests.test_quantized_parameter_value import _QUANT_KINDS, _make_quantized, _to_dense

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP device required")


class RecordingBackend(RuntimeHostRegistration):
    def __init__(self) -> None:
        self.registrations: list[tuple[int, int]] = []
        self.unregistrations: list[int] = []

    def register(self, pointer: int, size: int) -> bool:
        registered = super().register(pointer, size)
        if registered:
            self.registrations.append((pointer, size))
        return registered

    def unregister(self, pointer: int) -> None:
        super().unregister(pointer)
        self.unregistrations.append(pointer)


@pytest.fixture
def pins(monkeypatch: pytest.MonkeyPatch):
    backend = RecordingBackend()
    manager = PinManager(64 * 1024**2, backend=backend)
    monkeypatch.setattr(pin_module, "host_pin_manager", manager)
    monkeypatch.setattr(merge_module, "host_pin_manager", manager)
    yield manager, backend
    manager.clear()
    assert manager.stats.active_leases == 0
    assert manager.stats.pinned_bytes == 0


def _make_file_offloader(
    tmp_path: Path,
    model: _BlockModel,
    *,
    name: str = "blocks.safetensors",
    block_compile: BlockCompileConfig | None = None,
) -> tuple[ModelOffloader, _BlockModel]:
    ckpt_path = tmp_path / name
    _write_safetensors(ckpt_path, {k: v.detach().cpu() for k, v in model.state_dict().items()})
    state_dict = LazyStateDict.open(ckpt_path)
    store = ModelStore.from_state_dict({k: state_dict[k] for k in state_dict})
    shell = _BlockModel(
        num_blocks=len(model.blocks),
        width=model.blocks[0].proj.in_features,
    ).to("meta").requires_grad_(False)
    offloader = store.bind(
        shell,
        config=OffloadConfig(
            offload_paths=("blocks",),
            block_compile=block_compile,
        ),
    )
    return offloader, shell


@CUDA
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_reactivation_reuses_pins_and_preserves_results(
    tmp_path: Path, compiled: bool, pins
) -> None:
    manager, backend = pins
    model = _BlockModel(num_blocks=3, width=64)
    value = torch.randn(2, 64)
    expected = model(value)
    offloader, shell = _make_file_offloader(
        tmp_path,
        model,
        block_compile=BlockCompileConfig(fullgraph=True) if compiled else None,
    )
    try:
        for _ in range(2):
            with activated_model(offloader, "cuda"), torch.inference_mode():
                assert manager.stats.active_leases == 1
                assert manager.stats.registrations == 3
                assert manager.stats.idle_registrations == 0
                assert len(backend.registrations) == 1
                actual = shell(value.cuda()).cpu()
            assert manager.stats.active_leases == 0
            assert manager.stats.idle_registrations == 3
            assert not backend.unregistrations
            torch.testing.assert_close(actual, expected)
    finally:
        offloader.deactivate()
        if compiled:
            torch.compiler.reset()


@CUDA
def test_working_set_release_also_returns_pins_to_idle_lru(tmp_path: Path, pins) -> None:
    manager, backend = pins
    offloader, _shell = _make_file_offloader(tmp_path, _BlockModel())
    engine = residency_engine(offloader)
    with activated_model(offloader, "cuda"):
        engine.release()
        assert manager.stats.active_leases == 0
        assert manager.stats.idle_registrations == 2
        count = len(backend.registrations)
        engine.deactivate()
        engine.activate(torch.device("cuda"))
        assert manager.stats.active_leases == 1
        assert len(backend.registrations) == count
        assert not backend.unregistrations


def _page_rounded(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


@CUDA
@pytest.mark.parametrize("pin_blocks", [0, 2])
def test_budget_fallback_keeps_streamed_results_correct(
    tmp_path: Path, pin_blocks: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _BlockModel(num_blocks=3, width=64)
    block_bytes = _page_rounded(model.blocks[0].proj.weight.nbytes)
    budget = pin_blocks * block_bytes
    backend = RecordingBackend()
    manager = PinManager(budget, max_private_bytes=0, slab_bytes=block_bytes, backend=backend)
    monkeypatch.setattr(pin_module, "host_pin_manager", manager)
    monkeypatch.setattr(merge_module, "host_pin_manager", manager)
    value = torch.randn(2, 64)
    expected = model(value)
    offloader, shell = _make_file_offloader(tmp_path, model)
    try:
        with activated_model(offloader, "cuda"), torch.inference_mode():
            lease = residency_engine(offloader)._pin_lease
            assert lease is not None
            assert lease.pageable_bytes > 0
            assert (lease.registered_bytes > 0) == (budget > 0)
            assert manager.stats.pinned_bytes <= budget
            actual = shell(value.cuda()).cpu()
        torch.testing.assert_close(actual, expected)
        if budget == 0:
            assert not backend.registrations
    finally:
        manager.clear()


@CUDA
def test_another_component_evicts_only_released_registrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_model = _BlockModel(num_blocks=2, width=64)
    slab = 2 * _page_rounded(first_model.blocks[0].proj.weight.nbytes)
    backend = RecordingBackend()
    manager = PinManager(slab, max_private_bytes=0, slab_bytes=slab, backend=backend)
    monkeypatch.setattr(pin_module, "host_pin_manager", manager)
    monkeypatch.setattr(merge_module, "host_pin_manager", manager)
    first, _ = _make_file_offloader(tmp_path, first_model, name="first.safetensors")
    second, _ = _make_file_offloader(tmp_path, _BlockModel(num_blocks=2, width=64), name="second.safetensors")
    try:
        first.activate("cuda")
        assert manager.stats.registrations == 2
        second.activate("cuda")
        assert not backend.unregistrations
        lease = residency_engine(second)._pin_lease
        assert lease is not None and lease.pageable_bytes > 0 and lease.registered_bytes == 0
        second.deactivate()
        first.deactivate()
        second.activate("cuda")
        lease = residency_engine(second)._pin_lease
        assert lease is not None and lease.registered_bytes > 0 and lease.pageable_bytes == 0
        assert manager.stats.registrations == 2
    finally:
        second.deactivate()
        first.deactivate()
        manager.clear()


@pytest.mark.parametrize(
    ("device", "offload_paths", "vram_budget_bytes"),
    [
        ("cpu", ("blocks",), None),
        ("cpu", ("blocks",), 1024 * 1024 * 1024),
        ("cpu", (), None),
    ],
)
def test_cpu_execution_does_not_acquire_pins(
    device: str,
    offload_paths: tuple[str, ...],
    vram_budget_bytes: int | None,
    pins,
    monkeypatch,
) -> None:
    manager, _backend = pins

    def unexpected_acquire(_tensors, **_kwargs):
        raise AssertionError("this execution mode must not acquire host pins")

    monkeypatch.setattr(manager, "acquire", unexpected_acquire)
    offloader = ModelOffloader.from_module(
        _BlockModel(),
        config=OffloadConfig(
            offload_paths=offload_paths,
            vram_budget_bytes=vram_budget_bytes,
        ),
    )
    with activated_model(offloader, device):
        assert manager.stats.active_leases == 0


def test_transfer_sources_include_active_params_and_buffers() -> None:
    module = nn.Module()
    module.overridden = nn.Parameter(torch.randn(4, 4), requires_grad=False)
    module.kept = nn.Parameter(torch.randn(4, 4), requires_grad=False)
    module.register_buffer("buffer", torch.ones(4))
    module.register_buffer("alias", module.buffer)
    store = HostModuleStore.from_module(module)
    replacement = HostParam(nn.Parameter(torch.randn(4, 4), requires_grad=False))
    plan = store.bind(module).resolve_load_plan({
        "overridden": ParameterOverride(source=replacement),
    })
    tensors = list(plan.storage_tensors())
    identities = {id(tensor) for tensor in tensors}
    assert id(store.params["overridden"].storage_tensors()[0]) not in identities
    for host in (replacement, store.params["kept"], store.buffers["buffer"]):
        assert all(id(tensor) in identities for tensor in host.storage_tensors())


def test_transfer_sources_include_parameter_transform_backing() -> None:
    module = nn.Linear(8, 4, bias=False)
    module.requires_grad_(False)
    instance = HostModuleStore.from_module(module).bind(module)
    factor = ScaledLoRAFactor.from_tensors(
        torch.randn(2, 8),
        torch.randn(4, 2),
        0.5,
    )
    delta = ParameterDelta.from_tensors(
        a=torch.randn(2, 8),
        b=torch.randn(4, 2),
        dense=torch.randn(4, 8),
    )
    cases = (
        (
            LoRATransform([factor]),
            (*factor.a.storage_tensors(), *factor.b.storage_tensors()),
        ),
        (
            build_parameter_transform(
                [delta.scaled(0.25)],
                source_scale=1.0,
                stochastic_rounding=False,
                target_key="",
            ),
            (
                *delta.lora.a.storage_tensors(),
                *delta.lora.b.storage_tensors(),
                *delta.dense.storage_tensors(),
            ),
        ),
    )

    for transform, expected in cases:
        plan = instance.resolve_load_plan(
            {"weight": ParameterOverride(update=transform)}
        )
        identities = {id(tensor) for tensor in plan.storage_tensors()}
        assert all(id(tensor) in identities for tensor in expected)


@CUDA
@pytest.mark.parametrize("kind", _QUANT_KINDS)
def test_quantized_replacements_pin_payload_and_metadata_without_conversion(
    tmp_path: Path, kind: str, pins
) -> None:
    manager, backend = pins
    source = _make_quantized(kind)
    expected = _to_dense(source).cpu()
    mem_backing = ParameterValue.from_tensor(source).backing
    host_state = mem_backing.host_state
    raw_tensors = {
        name: slot
        for name, slot in zip(host_state.meta.storage_names, host_state.storage, strict=True)
        if isinstance(slot, torch.Tensor)
    }
    ckpt_path = tmp_path / f"{kind}.safetensors"
    _write_safetensors(ckpt_path, raw_tensors)
    state_dict = LazyStateDict.open(ckpt_path)
    q_entry = QuantizedCheckpointTensor(
        host_state.meta.wrapper_type,
        storage={name: state_dict[name] for name in raw_tensors},
        metadata=dict(host_state.meta.metadata),
    )
    backing = ParameterValue.from_tensor(q_entry).backing

    class _Unit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(backing.logical_shape, device="meta"),
                requires_grad=False,
            )
            self.register_buffer("buffer", torch.arange(8, dtype=torch.float32))
            self.register_buffer("alias", self.buffer)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    block = _Unit()
    model = nn.Module()
    model.blocks = nn.ModuleList([block])
    offloader = _make_offloader(model)
    engine = residency_engine(offloader)
    tensors = backing.storage_tensors()
    non_empty_file_tensors = [t for t in tensors if t.nbytes > 0]
    seen: list[tuple[torch.Tensor, type, torch.Tensor]] = []

    def inspect_hook(_mod: nn.Module, _args: tuple[object, ...], _out: object) -> None:
        rep = param_representation(block.weight)
        seen.append((_to_dense(rep).cpu(), type(select_adapter(rep)), block.buffer.cpu()))

    handle = block.register_forward_hook(inspect_hook)
    try:
        engine.activate(
            torch.device("cuda"),
            unit_overrides=[{"weight": ParameterOverride(source=backing)}],
        )
        assert manager.stats.registrations == len(non_empty_file_tensors)
        assert len(backend.registrations) == 1
        with torch.inference_mode():
            block(torch.empty(1, device="cuda"))
        actual, adapter_type, buf = seen[0]
        assert adapter_type is type(backing.adapter)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(buf, torch.arange(8, dtype=torch.float32))
    finally:
        handle.remove()
        engine.deactivate()
    assert block.weight.is_meta
    assert not backend.unregistrations


@CUDA
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_partial_activation_failure_releases_host_lease(
    tmp_path: Path, compiled: bool, pins, monkeypatch
) -> None:
    manager, backend = pins
    offloader, _shell = _make_file_offloader(
        tmp_path,
        _BlockModel(),
        block_compile=BlockCompileConfig(fullgraph=True) if compiled else None,
    )
    engine = residency_engine(offloader)

    def fail_hooks(*_args):
        raise RuntimeError("injected hook failure after upload")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_register_unit_hooks", fail_hooks)
        with pytest.raises(RuntimeError, match="injected hook failure"):
            offloader.activate("cuda")
    assert manager.stats.active_leases == 0
    assert manager.stats.idle_registrations == 2
    count = len(backend.registrations)
    with activated_model(offloader, "cuda"):
        assert len(backend.registrations) == count


@CUDA
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_failed_runtime_quiescence_does_not_release_host_lease(
    compiled: bool,
    pins,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _backend = pins
    offloader = _make_offloader(
        _BlockModel(),
        block_compile=BlockCompileConfig(fullgraph=True) if compiled else None,
    )
    engine = residency_engine(offloader)
    original_close = CudaTargetLease.close
    failed = False

    def fail_once(lease: CudaTargetLease) -> None:
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("injected synchronization failure")
        original_close(lease)

    try:
        offloader.activate("cuda")
        with torch.inference_mode():
            offloader.value(torch.randn(2, 8, device="cuda"))
        assert engine.pool is not None
        with monkeypatch.context() as patch:
            patch.setattr(CudaTargetLease, "close", fail_once)
            with pytest.raises(RuntimeError, match="injected synchronization failure"):
                offloader.deactivate()
        assert engine.pool is not None and engine.pool.live_slot_count > 0
        assert engine.active_device is None
        assert engine._pin_lease is not None
        assert manager.stats.active_leases == 1
        with pytest.raises(RuntimeError, match="deactivate\\(\\) retries"):
            engine.activate(torch.device("cuda"))

        # The retry the refusal names releases what the failed one kept.
        offloader.deactivate()
        assert engine.pool is None
        assert not offloader.failed
        assert manager.stats.active_leases == 0
    finally:
        offloader.deactivate()
        if compiled:
            torch.compiler.reset()


@CUDA
def test_prefetch_update_failure_waits_before_releasing_pins(tmp_path: Path, pins) -> None:
    manager, backend = pins
    model = _BlockModel()
    offloader, shell = _make_file_offloader(tmp_path, model, name="prefetch_fail.safetensors")
    engine = residency_engine(offloader)

    def fail_update(_parameter):
        raise RuntimeError("injected update failure after upload")

    engine.activate(
        torch.device("cuda"),
        unit_overrides=[
            None,
            {"proj.weight": ParameterOverride(update=CallbackParameterTransform(fail_update))},
        ],
    )
    stream = engine._copy_stream
    assert stream is not None
    try:
        assert manager.stats.pinned_bytes > 0
        assert len(backend.registrations) == 1
        with torch.inference_mode():
            shell.blocks[0](torch.randn(2, 8, device="cuda"))
        manager.max_pinned_bytes = 0
        assert not backend.unregistrations
        assert manager.stats.pinned_bytes > 0
        with pytest.raises(RuntimeError, match="injected update failure"):
            engine.deactivate()
        assert stream.query()
        assert manager.stats.active_leases == 0
        assert manager.stats.pinned_bytes == 0
        assert len(backend.unregistrations) == 1
    finally:
        engine.deactivate()


def _resident_engine(model: nn.Module, mode: str):
    if mode == "host":
        return residency_engine(ModelOffloader.from_module(model))
    return residency_engine(
        _make_offloader(model, vram_budget_bytes=1024 * 1024 * 1024)
    )


def _resident_file_engine(tmp_path: Path, model: _BlockModel, mode: str):
    ckpt_path = tmp_path / f"resident_{mode}.safetensors"
    _write_safetensors(ckpt_path, {k: v.detach().cpu() for k, v in model.state_dict().items()})
    state_dict = LazyStateDict.open(ckpt_path)
    store = ModelStore.from_state_dict({k: state_dict[k] for k in state_dict})
    shell = _BlockModel(
        num_blocks=len(model.blocks),
        width=model.blocks[0].proj.in_features,
    ).to("meta").requires_grad_(False)
    config = (
        OffloadConfig()
        if mode == "host"
        else OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=1024 * 1024 * 1024)
    )
    return residency_engine(store.bind(shell, config=config)), shell


@CUDA
@pytest.mark.parametrize("mode", ["all-resident", "host"])
@pytest.mark.parametrize("budget", [0, 64 * 1024**2])
def test_resident_and_host_uploads_lease_without_pinning(
    tmp_path: Path, mode, budget, pins, monkeypatch
) -> None:
    manager, backend = pins
    manager.max_pinned_bytes = budget
    model = _BlockModel()
    inputs = torch.randn(2, 8)
    expected = model(inputs)
    engine, shell = _resident_file_engine(tmp_path, model, mode)
    original_stage = CudaTargetLease.stage
    staged: list[torch.cuda.Stream] = []

    def checked_stage(lease, plan, stream, **kwargs):
        # The upload runs under a pageable lease that registers no Tier 2a slabs.
        assert manager.stats.active_leases == 1
        assert manager.stats.registrations == 0
        assert backend.registrations == []
        original_stage(lease, plan, stream, **kwargs)
        staged.append(stream)

    monkeypatch.setattr(CudaTargetLease, "stage", checked_stage)
    try:
        for _ in range(2):
            staged.clear()
            engine.activate(torch.device("cuda"))
            assert staged and all(stream.query() for stream in staged)
            assert manager.stats.active_leases == 0
            assert manager.stats.registrations == 0
            assert backend.registrations == []
            torch.testing.assert_close(shell(inputs.cuda()).cpu(), expected)
            engine.release()
            assert backend.registrations == []
            assert manager.stats.active_leases == 0
            engine.deactivate()
    finally:
        engine.deactivate()


@CUDA
@pytest.mark.parametrize("mode", ["all-resident", "host"])
@pytest.mark.parametrize("fail_sync", [False, True])
def test_partial_upload_keeps_its_lease_until_cleanup_synchronizes(mode, fail_sync, pins, monkeypatch) -> None:
    manager, _backend = pins
    engine = _resident_engine(_BlockModel(), mode)
    original_stage = CudaTargetLease.stage
    original_sync = torch.cuda.synchronize
    device = torch.device("cuda", torch.cuda.current_device())

    def fail_after_upload(lease, plan, stream, **kwargs):
        original_stage(lease, plan, stream, **kwargs)
        assert manager.stats.active_leases == 1
        raise RuntimeError("injected upload failure")

    def failed_sync(*_args, **_kwargs):
        raise RuntimeError("injected synchronization failure")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(CudaTargetLease, "stage", fail_after_upload)
            if fail_sync:
                patch.setattr(torch.cuda, "synchronize", failed_sync)
            with pytest.raises(RuntimeError, match="injected"):
                engine.activate(torch.device("cuda"))
            if fail_sync:
                # The upload may still be in flight: protection stays until a
                # synchronization succeeds.
                assert manager.stats.active_leases == 1
                with pytest.raises(RuntimeError, match="synchronization failure"):
                    engine.release()
                assert manager.stats.active_leases == 1
                with pytest.raises(RuntimeError, match="synchronization failure"):
                    engine.deactivate()
                assert engine.active_device is None
                # The old target and transfer are still open; a new session
                # must not silently reuse them.
                with pytest.raises(RuntimeError, match="deactivate\\(\\) retries"):
                    engine.activate(torch.device("cuda"))
                assert manager.stats.active_leases == 1

        def checked_sync(sync_device):
            # Deactivation cleared the session, but the retry must still
            # synchronize the original transfer device, not the current one.
            assert sync_device == device
            original_sync(sync_device)

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "synchronize", checked_sync)
            engine.release()
        assert manager.stats.active_leases == 0
        assert not engine.failed
    finally:
        engine.deactivate()


@CUDA
def test_failed_deactivation_refuses_resident_reactivation(pins, monkeypatch) -> None:
    manager, _backend = pins
    engine = _resident_engine(_BlockModel(), "all-resident")

    def failed_sync(*_args, **_kwargs):
        raise RuntimeError("injected synchronization failure")

    try:
        engine.activate(torch.device("cuda"))
        assert manager.stats.active_leases == 0
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "synchronize", failed_sync)
            patch.setattr(torch.cuda, "synchronize", failed_sync)
            with pytest.raises(RuntimeError, match="injected"):
                engine.deactivate()
        assert engine.retains_resources
        assert engine.active_device is None
        with pytest.raises(RuntimeError, match="deactivate\\(\\) retries"):
            engine.activate(torch.device("cuda"))
        engine.deactivate()
        assert not engine.retains_resources
        assert not engine.failed
    finally:
        engine.deactivate()


@CUDA
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_file_tensor_checkpoint_streams_from_owned_copies(compiled, pins, tmp_path, monkeypatch) -> None:
    manager, backend = pins
    ref = _BlockModel(width=64)
    inputs = torch.randn(2, 64)
    expected = ref(inputs)
    path = tmp_path / "model.safetensors"
    _write_safetensors(Path(path), ref.state_dict())
    state_dict = LazyStateDict.open(path)
    entries = {name: state_dict[name] for name in state_dict}
    with torch.device("meta"):
        model = _BlockModel(width=64)
    store = ModelStore.from_state_dict(entries)
    offloader = store.bind(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            block_compile=BlockCompileConfig(fullgraph=True) if compiled else None,
        ),
    )
    resolved_pointers: list[int] = []
    original_view = ArenaAllocation.tensor_view

    def recording(alloc: ArenaAllocation, tensor: torch.Tensor) -> torch.Tensor:
        view = original_view(alloc, tensor)
        resolved_pointers.append(view.untyped_storage().data_ptr())
        return view

    monkeypatch.setattr(ArenaAllocation, "tensor_view", recording)
    try:
        with activated_model(offloader, "cuda"), torch.inference_mode():
            actual = offloader.value(inputs.cuda()).cpu()
        torch.testing.assert_close(actual, expected)
        registered = dict(backend.registrations)
        # Checkpoint spans pack into page-aligned Tier 2a slabs.
        assert 1 <= len(registered) <= len(entries)
        assert all(pointer % mmap.PAGESIZE == 0 for pointer in registered)
        # Every resolved transfer view points inside a registered Tier 2a slab.
        assert resolved_pointers
        assert all(
            any(ptr <= view_ptr < ptr + size for ptr, size in registered.items())
            for view_ptr in resolved_pointers
        )
        assert manager.stats.pinned_bytes > 0
        manager.clear()
        assert manager.stats.pinned_bytes == 0
    finally:
        offloader.deactivate()
        if compiled:
            torch.compiler.reset()


def _sample_lora_adapter(tmp_path: Path) -> Adapter:
    state = {}
    for index in range(2):
        state[f"blocks.{index}.proj.lora_A.weight"] = torch.randn(2, 8)
        state[f"blocks.{index}.proj.lora_B.weight"] = torch.randn(8, 2)
    path = tmp_path / "lora.safetensors"
    _write_safetensors(path, state)
    state_dict = LazyStateDict.open(path)
    return Adapter.from_state_dict({name: state_dict[name] for name in state_dict})


def _factor_tensors(adapter: Adapter):
    return [
        tensor
        for target in adapter.targets.values()
        for host in (target.lora.a, target.lora.b)
        for tensor in host.storage_tensors()
    ]


@CUDA
def test_permanent_merge_on_a_cuda_model_leases_pinned_factors(tmp_path: Path, pins) -> None:
    manager, backend = pins
    adapter = _sample_lora_adapter(tmp_path)
    factors = _factor_tensors(adapter)
    with manager.acquire(factors):
        pass
    assert manager.stats.registrations == len(factors)
    registered = len(backend.registrations)
    assert registered > 0
    model = _BlockModel()
    expected = {}
    for name, target in adapter.targets.items():
        a, b = (host.materialize_cpu_param().data for host in (target.lora.a, target.lora.b))
        expected[name] = model.get_parameter(name).detach() + 0.5 * (b @ a)
    model.cuda()
    assert merge_adapter(model, [(adapter, 0.5)]) == 2
    assert manager.stats.active_leases == 0
    assert len(backend.registrations) == registered
    for name, weight in expected.items():
        torch.testing.assert_close(model.get_parameter(name).detach().cpu(), weight)


@CUDA
def test_permanent_merge_leases_sources_during_apply(tmp_path: Path, pins, monkeypatch) -> None:
    from piper_offload import transfer_

    manager, _backend = pins
    adapter = _sample_lora_adapter(tmp_path)
    factors = _factor_tensors(adapter)
    with manager.acquire(factors):
        pass
    assert manager.stats.registrations == len(factors)
    original_validate = LoRATransform.validate_parameter
    original_apply = LoRATransform.apply_parameter
    staged: list[int] = []
    leases_seen: list[tuple[str, int]] = []

    def tracking_validate(update, param) -> None:
        leases_seen.append(("validate", manager.stats.active_leases))
        original_validate(update, param)

    def staging_apply(update, param) -> None:
        leases_seen.append(("apply", manager.stats.active_leases))
        original_apply(update, param)
        for tensor in update.storage_tensors():
            transfer_(
                torch.empty(tensor.shape, dtype=tensor.dtype, device="cuda"),
                tensor,
                non_blocking=True,
            )
            staged.append(id(tensor))

    monkeypatch.setattr(LoRATransform, "validate_parameter", tracking_validate)
    monkeypatch.setattr(LoRATransform, "apply_parameter", staging_apply)
    model = _BlockModel().cuda()
    assert merge_adapter(model, [(adapter, 0.5)]) == 2
    assert ("validate", 0) in leases_seen
    assert any(phase == "apply" and active > 0 for phase, active in leases_seen)
    assert sorted(staged) == sorted(id(tensor) for tensor in factors)
    assert manager.stats.active_leases == 0


@CUDA
def test_rotating_file_tensor_models_promotes_between_tier2a_and_tier2b(tmp_path, monkeypatch) -> None:
    """Two streamed checkpoints over a budget that holds one rotate via Tier 2b without re-reading disk."""
    backend = RecordingBackend()
    disk_reads: list[int] = []
    orig_read_into = DirectFileReader.read_into

    def recording_read_into(self: DirectFileReader, requests) -> None:
        disk_reads.append(len(requests))
        orig_read_into(self, requests)

    monkeypatch.setattr(DirectFileReader, "read_into", recording_read_into)
    loaded_models: list[tuple[list[int], torch.Tensor, torch.Tensor, ModelStore, _BlockModel]] = []
    for name in ("first", "second"):
        ref = _BlockModel(num_blocks=2, width=64)
        inputs = torch.randn(2, 64)
        expected = ref(inputs)
        path = tmp_path / f"{name}.safetensors"
        _write_safetensors(Path(path), ref.state_dict())
        state_dict = LazyStateDict.open(path)
        entries = {key: state_dict[key] for key in state_dict}
        with torch.device("meta"):
            shell = _BlockModel(num_blocks=2, width=64)
        store = ModelStore.from_state_dict(entries)
        loaded_models.append(([entry.nbytes for entry in entries.values()], inputs, expected, store, shell))

    page = mmap.PAGESIZE
    one_model = sum(((n + page - 1) // page) * page for n in loaded_models[0][0])
    manager = PinManager(
        one_model,
        max_private_bytes=2 * one_model,
        slab_bytes=one_model,
        bounce_slots=0,
        backend=backend,
    )
    monkeypatch.setattr(pin_module, "host_pin_manager", manager)
    monkeypatch.setattr(merge_module, "host_pin_manager", manager)

    rotation = [
        (store.bind(shell, OffloadConfig(offload_paths=("blocks",))), inputs, expected)
        for _sizes, inputs, expected, store, shell in loaded_models
    ]
    try:
        cold_reads_after_round0 = 0
        for round_index in range(3):
            for offloader, inputs, expected in rotation:
                with activated_model(offloader, "cuda"), torch.inference_mode():
                    actual = offloader.value(inputs.cuda()).cpu()
                torch.testing.assert_close(actual, expected)
            if round_index == 0:
                cold_reads_after_round0 = len(disk_reads)
                assert cold_reads_after_round0 == 2
        # Steady-state rotations promote from Tier 2b in RAM with zero extra disk reads or unregistrations.
        assert len(disk_reads) == cold_reads_after_round0
        assert manager.stats.private_copy_bytes > 0
        assert manager.stats.pinned_bytes <= one_model
        assert len(backend.registrations) == 1
        assert not backend.unregistrations
    finally:
        for offloader, _inputs, _expected in rotation:
            offloader.deactivate()
        manager.clear()
        assert manager.stats.active_leases == 0
        assert manager.stats.pinned_bytes == 0
