"""Tests for Piper ``ConvRotInt8Tensor`` offload support."""

import subprocess
import sys
import weakref
from typing import Any

import pytest
import torch
from torch import nn

from piper_offload import (
    Adapter,
    BlockCompileConfig,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
    ParameterValue,
    QuantizedCheckpointTensor,
    ScaledLoRAFactor,
    derive_seed,
    merge_adapter,
)
from piper_offload._host_weights import (
    HostWeight,
    alloc_gpu_target,
    capture_host_param,
    capture_host_value,
    compute_dtype,
    copy_to_gpu,
    logical_shape,
    make_cpu_param,
    materialize_cpu_param,
    merge_dense_,
    storage_sources,
    target_layout,
    tensor_id,
    validate_dense_merge,
    validate_lora_merge,
    weight_cache_bytes,
)
from piper_offload._parameter_update import ParameterUpdate
from piper_offload.host_module import HostModuleStore
from tests.conftest import activated_model, resident_instance

_param_target_layout = target_layout

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _convrot_cls() -> type:
    module = pytest.importorskip("piper_kernels.weights.convrot.int8")
    return module.ConvRotInt8Tensor


def _make_convrot(
    *,
    rows: int = 8,
    cols: int = 64,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    qdata: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    convrot_cls = _convrot_cls()
    if qdata is None:
        qdata = torch.randint(
            -127,
            128,
            (rows, cols),
            dtype=torch.int8,
            device=device,
        )
    if scale is None:
        scale = torch.rand(
            rows,
            1,
            dtype=torch.float32,
            device=device,
        )
    return convrot_cls.from_quantized(
        qdata,
        scale,
        group_size=group_size,
        logical_dtype=dtype,
    )



def _scaled_value_reference(source, strength):
    """Use the native affine operation as an independent scaling reference."""
    expected = source.clone()
    if strength != 1.0:
        expected.addmm_(
            torch.zeros(source.shape[0], 1, dtype=source.dtype, device=source.device),
            torch.zeros(1, source.shape[1], dtype=source.dtype, device=source.device),
            beta=strength,
        )
    return expected


def test_package_import_does_not_require_torchao_or_numpy() -> None:
    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def import_without_optional("
        "name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    top = name.split('.', 1)[0]\n"
        "    if level == 0 and top in ('torchao', 'numpy'):\n"
        "        raise ModuleNotFoundError("
        "f'No module named {top}', name=top)\n"
        "    return real_import(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = import_without_optional\n"
        "import torch\n"
        "import piper_offload\n"
        "from piper_offload import QuantizedCheckpointTensor\n"
        "from piper_offload._host_weights import capture_host_param\n"
        "from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor\n"
        "from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor\n"
        "from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor\n"
        "from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor\n"
        "captured = capture_host_param(torch.nn.Parameter(torch.zeros(1), requires_grad=False))\n"
        "assert not isinstance(captured, QuantizedCheckpointTensor)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


class TestPiperConvRotInt8Adapter:
    def test_matches_and_dispatches_convrot_only(self) -> None:
        convrot = _make_convrot()

        captured = capture_host_param(nn.Parameter(convrot, requires_grad=False), repoint_plain=False)
        assert isinstance(captured, QuantizedCheckpointTensor)
        assert captured.wrapper_type is _convrot_cls()

        plain = capture_host_param(
            nn.Parameter(torch.zeros(8, 64), requires_grad=False), repoint_plain=False
        )
        assert type(plain) is torch.Tensor

    def test_validates_mutated_public_storage(self) -> None:
        convrot: Any = _make_convrot()
        convrot.scale = convrot.scale.to(torch.float16)

        with pytest.raises(ValueError, match="scale must be float32"):
            tensor_id(convrot)

    def test_meta_layout_preserves_representation(self) -> None:
        convrot = _make_convrot(device="meta")
        layout_kind, signature = target_layout(convrot)

        assert layout_kind == "quantized"
        assert convrot.device.type == "meta"
        assert signature[0] == (8, 64)
        assert signature[1] is torch.bfloat16
        assert signature[-2] == (
            "qdata",
            ((8, 64), torch.int8, (64, 1)),
        )
        assert signature[-1] == (
            "scale",
            ((8, 1), torch.float32, (1, 1)),
        )

    def test_capture_preserves_storage_metadata_shape_and_cache_bytes(self) -> None:
        convrot_cls = _convrot_cls()
        source = _make_convrot(dtype=torch.float16)
        host_weight = capture_host_param(nn.Parameter(source, requires_grad=False))
        host = make_cpu_param(host_weight).data
        slots = storage_sources(host_weight)

        assert isinstance(host, convrot_cls)
        assert not host.qdata.is_pinned()
        assert not host.scale.is_pinned()
        assert isinstance(slots[0], torch.Tensor)
        assert isinstance(slots[1], torch.Tensor)
        assert host.qdata.data_ptr() == slots[0].data_ptr()
        assert host.scale.data_ptr() == slots[1].data_ptr()
        assert host.group_size == 64
        assert host.dtype is torch.float16
        assert tuple(host.shape) == (8, 64)
        assert logical_shape(host_weight) == (8, 64)
        assert logical_shape(host) == (8, 64)
        assert compute_dtype(host_weight) is torch.float16
        assert weight_cache_bytes(host_weight) == source.qdata.nbytes + source.scale.nbytes
        assert torch.equal(host.qdata, source.qdata)
        assert torch.equal(host.scale, source.scale)

    def test_streamed_prevalidation_does_not_retain_source_wrappers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from piper_offload import host_module

        class Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    _make_convrot(),
                    requires_grad=False,
                )

        real_capture = capture_host_param
        calls = 0
        watched_ref: weakref.ref[nn.Parameter] | None = None

        def wrapped_capture(param: nn.Parameter, *, repoint_plain: bool = True) -> HostWeight:
            nonlocal calls
            if calls == 1:
                assert watched_ref is not None
                assert watched_ref() is None
            calls += 1
            return real_capture(param, repoint_plain=repoint_plain)

        monkeypatch.setattr(host_module, "capture_host_param", wrapped_capture)

        model = nn.Module()
        model.blocks = nn.ModuleList([Block(), Block()])
        first_source_ref = weakref.ref(model.blocks[0].weight)
        watched_ref = first_source_ref
        offloader = ModelOffloader.from_module(model, OffloadConfig(offload_paths=("blocks",)))
        assert calls == 2
        assert first_source_ref() is None
        offloader.deactivate()

        calls = 0
        store_model = nn.Module()
        store_model.blocks = nn.ModuleList([Block(), Block()])
        store_source_ref = weakref.ref(store_model.blocks[0].weight)
        watched_ref = store_source_ref
        store = ModelStore.from_module(store_model)
        assert calls == 2
        assert store_source_ref() is None
        assert store.cache_bytes > 0

    def test_tensor_id_tracks_storage_group_size_and_logical_dtype(self) -> None:
        qdata = torch.randint(-127, 128, (8, 64), dtype=torch.int8)
        scale = torch.rand(8, 1)
        group_64 = _make_convrot(qdata=qdata, scale=scale, group_size=64)
        same_storage = _make_convrot(qdata=qdata, scale=scale, group_size=64)
        group_16 = _make_convrot(qdata=qdata, scale=scale, group_size=16)
        float16 = _make_convrot(
            qdata=qdata,
            scale=scale,
            group_size=64,
            dtype=torch.float16,
        )

        key = tensor_id(group_64)
        assert key[0] == "piper-kernels-quantized"
        assert key == tensor_id(same_storage)
        assert key != tensor_id(group_16)
        assert key != tensor_id(float16)

    def test_target_layout_ignores_storage_identity_but_tracks_metadata(self) -> None:
        first = nn.Parameter(_make_convrot(), requires_grad=False)
        second = nn.Parameter(_make_convrot(), requires_grad=False)
        different_group = nn.Parameter(
            _make_convrot(group_size=16),
            requires_grad=False,
        )

        assert _param_target_layout(first) == _param_target_layout(second)
        assert _param_target_layout(first) != _param_target_layout(different_group)

    def test_tied_wrappers_sharing_storage_are_deduplicated(self) -> None:
        qdata = torch.randint(-127, 128, (8, 64), dtype=torch.int8)
        scale = torch.rand(8, 1)
        module = nn.Module()
        module.register_parameter(
            "first",
            nn.Parameter(
                _make_convrot(qdata=qdata, scale=scale),
                requires_grad=False,
            ),
        )
        module.register_parameter(
            "second",
            nn.Parameter(
                _make_convrot(qdata=qdata, scale=scale),
                requires_grad=False,
            ),
        )

        store = HostModuleStore.from_module(module)

        assert store.params["first"] is store.params["second"]
        assert module.first is module.second

    @pytest.mark.parametrize("beta", [1.0, -0.5, 0.0])
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
    def test_lora_transform_uses_piper_addmm_in_place(self, beta: float, device: str) -> None:
        convrot_cls = _convrot_cls()
        rows, cols, rank = 8, 64, 4
        convrot = convrot_cls.from_hp(
            torch.randn(rows, cols, dtype=torch.bfloat16, device=device),
            group_size=64,
        )
        param = nn.Parameter(convrot, requires_grad=False)
        a = torch.randn(rank, cols)
        b = torch.randn(rows, rank)
        transform = ParameterUpdate(
            lora_factors=[ScaledLoRAFactor.from_tensors(a, b, 0.5)],
            source_scale=beta,
        )
        original_param = param
        qdata_ptr = param.data.qdata.data_ptr()
        scale_ptr = param.data.scale.data_ptr()

        expected = convrot.clone()
        expected.addmm_(
            b.to(device=device, dtype=expected.dtype),
            a.to(device=device, dtype=expected.dtype),
            beta=beta,
            alpha=0.5,
        )

        transform.validate_parameter(param)
        transform.apply_parameter(param)

        assert param is original_param
        assert param.data.qdata.data_ptr() == qdata_ptr
        assert param.data.scale.data_ptr() == scale_ptr
        assert torch.equal(param.data.qdata, expected.qdata)
        assert torch.equal(param.data.scale, expected.scale)

    @pytest.mark.parametrize("with_lora", [False, True])
    def test_parameter_delta_uses_piper_add_in_place(
        self,
        with_lora: bool,
    ) -> None:
        convrot_cls = _convrot_cls()
        rows, cols, rank = 8, 64, 4
        convrot = convrot_cls.from_hp(
            torch.randn(rows, cols, dtype=torch.bfloat16),
            group_size=64,
        )
        model = nn.Module()
        model.lin = nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16)
        model.lin.weight = nn.Parameter(convrot, requires_grad=False)
        dense = torch.randn(rows, cols)
        strength = -0.25
        state_dict = {"lin.delta.weight": dense}
        expected_update = torch.zeros(rows, cols, dtype=convrot.dtype)
        expected_update.add_(dense.to(convrot.dtype), alpha=strength)
        if with_lora:
            a = torch.randn(rank, cols)
            b = torch.randn(rows, rank)
            state_dict.update(
                {
                    "lin.lora_A.weight": a,
                    "lin.lora_B.weight": b,
                }
            )
            scaled_a = a.to(convrot.dtype)
            scaled_a.mul_(strength)
            expected_update.addmm_(b.to(convrot.dtype), scaled_a)
        expected = convrot.clone()
        expected.add_(expected_update)
        qdata_ptr = convrot.qdata.data_ptr()
        scale_ptr = convrot.scale.data_ptr()
        adapter = Adapter.from_state_dict(
            state_dict,
        )

        assert (
            merge_adapter(
                model,
                [(adapter, strength)],
                stochastic_rounding=False,
            )
            == 1
        )

        assert model.lin.weight.data.qdata.data_ptr() == qdata_ptr
        assert model.lin.weight.data.scale.data_ptr() == scale_ptr
        assert torch.equal(model.lin.weight.data.qdata, expected.qdata)
        assert torch.equal(model.lin.weight.data.scale, expected.scale)

    @pytest.mark.parametrize("beta", [1.0, -0.5])
    def test_dense_merge_forwards_coefficients_and_rounding_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        beta: float,
    ) -> None:
        convrot_cls = _convrot_cls()
        convrot = convrot_cls.from_hp(
            torch.randn(8, 64, dtype=torch.bfloat16),
            group_size=64,
        )
        update = torch.randn(8, 64, dtype=torch.bfloat16)
        calls: list[tuple[float, float, int | None]] = []
        original_add = convrot_cls.add_

        def recording_add(
            target: torch.Tensor,
            other: torch.Tensor,
            *,
            alpha: float = 1,
            beta: float = 1,
            rounding_seed: int | None = None,
        ) -> torch.Tensor:
            calls.append((alpha, beta, rounding_seed))
            return original_add(
                target,
                other,
                alpha=alpha,
                beta=beta,
                rounding_seed=rounding_seed,
            )

        monkeypatch.setattr(convrot_cls, "add_", recording_add)

        merge_dense_(
            convrot,
            update,
            0.125,
            beta=beta,
            rounding_seed=456,
        )

        assert calls == [(0.125, beta, 456)]

    @pytest.mark.parametrize("scale_with_strength", [False, True])
    def test_parameter_value_permanent_merge_preserves_representation(
        self,
        scale_with_strength: bool,
    ) -> None:
        source = _make_convrot()
        strength = -0.25
        adapter = Adapter.from_state_dict(
            {"weight": source},
            scale_parameter_values=scale_with_strength,
        )
        value = adapter.targets["weight"]
        assert isinstance(value, ParameterValue)
        backing = make_cpu_param(value.backing).data
        expected = _scaled_value_reference(source, strength if scale_with_strength else 1.0)
        model = nn.Module()
        model.weight = nn.Parameter(
            torch.empty(source.shape, device="meta"),
            requires_grad=False,
        )

        assert (
            merge_adapter(
                model,
                [(adapter, strength)],
                stochastic_rounding=False,
            )
            == 1
        )

        actual = model.weight.data
        assert isinstance(actual, _convrot_cls())
        assert actual.qdata.data_ptr() != backing.qdata.data_ptr()
        assert actual.scale.data_ptr() != backing.scale.data_ptr()
        assert torch.equal(actual.qdata, expected.qdata)
        assert torch.equal(actual.scale, expected.scale)

    def test_scaled_parameter_value_forwards_stochastic_rounding_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        convrot_cls = _convrot_cls()
        source = _make_convrot()
        seeds: list[int | None] = []
        original_add = convrot_cls.add_

        def recording_add(target, other, *, alpha=1, beta=1, rounding_seed=None):
            seeds.append(rounding_seed)
            return original_add(target, other, alpha=alpha, beta=beta, rounding_seed=rounding_seed)

        monkeypatch.setattr(convrot_cls, "add_", recording_add)
        adapter = Adapter.from_state_dict(
            {"weight": source},
            scale_parameter_values=True,
        )
        model = nn.Module()
        model.weight = nn.Parameter(
            torch.empty(source.shape, device="meta"),
            requires_grad=False,
        )

        assert merge_adapter(model, [(adapter, 0.5)]) == 1
        assert seeds == [derive_seed("weight", 0)]

    def test_merge_lora_merges_convrot_weight(self) -> None:
        convrot_cls = _convrot_cls()
        model = nn.Module()
        model.lin = nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
        model.lin.weight = nn.Parameter(
            convrot_cls.from_hp(
                torch.zeros(8, 64, dtype=torch.bfloat16),
                group_size=64,
            ),
            requires_grad=False,
        )
        original_qdata = model.lin.weight.data.qdata.clone()
        lora = Adapter.from_state_dict(
            state_dict={
                "lin.lora_A.weight": torch.ones(4, 64),
                "lin.lora_B.weight": torch.ones(8, 4),
            }
        )

        merged = merge_adapter(model, [(lora, 1.0)])

        assert merged == 1
        assert isinstance(model.lin.weight.data, convrot_cls)
        assert not torch.equal(model.lin.weight.data.qdata, original_qdata)

    def test_stochastic_merge_forwards_seed_to_piper_addmm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        convrot_cls = _convrot_cls()
        rounding_seeds: list[int | None] = []
        original_addmm = convrot_cls.addmm_

        def recording_addmm(
            target: torch.Tensor,
            mat1: torch.Tensor,
            mat2: torch.Tensor,
            *,
            beta: float = 1,
            alpha: float = 1,
            rounding_seed: int | None = None,
        ) -> torch.Tensor:
            rounding_seeds.append(rounding_seed)
            return original_addmm(
                target,
                mat1,
                mat2,
                beta=beta,
                alpha=alpha,
                rounding_seed=rounding_seed,
            )

        monkeypatch.setattr(convrot_cls, "addmm_", recording_addmm)
        model = nn.Module()
        model.lin = nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
        model.lin.weight = nn.Parameter(
            convrot_cls.from_hp(
                torch.zeros(8, 64, dtype=torch.bfloat16),
                group_size=64,
            ),
            requires_grad=False,
        )
        lora = Adapter.from_state_dict(
            state_dict={
                "lin.lora_A.weight": torch.ones(4, 64),
                "lin.lora_B.weight": torch.ones(8, 4),
            }
        )

        merged = merge_adapter(
            model,
            [(lora, 1.0)],
            stochastic_rounding=True,
        )

        assert merged == 1
        assert rounding_seeds == [derive_seed("lin.weight", 0)]

    def test_stochastic_merge_replays(self) -> None:
        convrot_cls = _convrot_cls()
        generator = torch.Generator().manual_seed(123)
        weight = torch.randn(
            8,
            64,
            dtype=torch.bfloat16,
            generator=generator,
        )
        state_dict = {
            "lin.lora_A.weight": torch.randn(8, 64, generator=generator),
            "lin.lora_B.weight": torch.randn(8, 8, generator=generator),
        }

        def run() -> tuple[torch.Tensor, torch.Tensor]:
            model = nn.Module()
            model.lin = nn.Linear(
                64,
                8,
                bias=False,
                dtype=torch.bfloat16,
            )
            model.lin.weight = nn.Parameter(
                convrot_cls.from_hp(weight.clone(), group_size=64),
                requires_grad=False,
            )
            lora = Adapter.from_state_dict(
                state_dict={
                    key: value.clone()
                    for key, value in state_dict.items()
                }
            )
            assert (
                merge_adapter(
                    model,
                    [(lora, 0.125)],
                    stochastic_rounding=True,
                )
                == 1
            )
            return (
                model.lin.weight.data.qdata.clone(),
                model.lin.weight.data.scale.clone(),
            )

        first = run()
        replay = run()
        assert torch.equal(first[0], replay[0])
        assert torch.equal(first[1], replay[1])

    def test_advertises_merge_capabilities(self) -> None:
        source = _make_convrot()

        validate_lora_merge(source)
        validate_dense_merge(source)

    @CUDA
    def test_allocate_copy_and_reconstruct_gpu_wrapper(self) -> None:
        convrot_cls = _convrot_cls()
        source = _make_convrot(dtype=torch.float32)
        host_weight = capture_host_param(nn.Parameter(source, requires_grad=False))

        gpu_target = alloc_gpu_target(host_weight, torch.device("cuda"))
        gpu_param = gpu_target.param
        copy_to_gpu(host_weight, gpu_target, non_blocking=True)
        torch.cuda.synchronize()

        assert isinstance(gpu_param.data, convrot_cls)
        assert gpu_param.data.qdata.is_cuda
        assert gpu_param.data.scale.is_cuda
        assert gpu_param.data.group_size == 64
        assert gpu_param.data.dtype is torch.float32
        assert torch.equal(gpu_param.data.qdata.cpu(), source.qdata)
        assert torch.equal(gpu_param.data.scale.cpu(), source.scale)

    @CUDA
    def test_model_offloader_cuda_forward_preserves_quantized_result(self) -> None:
        source = _make_convrot(device="cuda")
        layer = nn.Linear(
            64,
            8,
            bias=False,
            dtype=torch.bfloat16,
            device="cuda",
        )
        layer.weight = nn.Parameter(source, requires_grad=False)
        inputs = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        expected = layer(inputs)
        offloader = ModelOffloader.from_module(layer)

        try:
            with activated_model(offloader, "cuda") as active:
                actual = active(inputs)
                assert isinstance(active.weight.data, _convrot_cls())
                assert active.weight.data.qdata.is_cuda
                torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected)
        finally:
            offloader.deactivate()

    @CUDA
    @pytest.mark.parametrize("strength", [1.0, 0.5])
    def test_parameter_value_allocates_quantized_activation_storage(
        self,
        strength: float,
    ) -> None:
        source = _make_convrot(rows=8, cols=64)
        expected = _scaled_value_reference(source.cuda(), strength)
        model = nn.Linear(
            64,
            8,
            bias=False,
            device="meta",
        )
        model.requires_grad_(False)
        value = Adapter.from_state_dict(
            {"weight": source},
            scale_parameter_values=True,
        )
        offloader = ModelOffloader.from_module(
            model,
        )

        with activated_model(
            offloader,
            "cuda",
            adapters=[value],
            adapter_strengths=[strength],
            stochastic_rounding=False,
        ) as active:
            actual = active.weight.data
            assert isinstance(actual, _convrot_cls())
            assert actual.qdata.is_cuda
            assert torch.equal(actual.qdata, expected.qdata)
            assert torch.equal(actual.scale, expected.scale)

        assert model.weight.is_meta

    @CUDA
    def test_parameter_value_target_identity_follows_model_ties(self) -> None:
        model = nn.Module()
        model.left = nn.Linear(64, 8, bias=False, device="meta")
        model.right = nn.Linear(64, 8, bias=False, device="meta")
        model.right.weight = model.left.weight
        model.requires_grad_(False)
        source = _make_convrot()
        adapter = Adapter.from_state_dict(
            {"left.weight": source},
        )
        offloader = ModelOffloader.from_module(model)

        with activated_model(offloader, "cuda", adapters=[adapter]):
            assert model.left.weight is model.right.weight
            assert isinstance(model.left.weight.data, _convrot_cls())

        assert model.left.weight is model.right.weight
        assert model.left.weight.is_meta

    @CUDA
    def test_reused_parameter_value_source_does_not_tie_independent_targets(
        self,
    ) -> None:
        model = nn.Module()
        model.left = nn.Linear(64, 8, bias=False, device="meta")
        model.right = nn.Linear(64, 8, bias=False, device="meta")
        model.requires_grad_(False)
        source = _make_convrot()
        adapter = Adapter.from_state_dict(
            {
                "left.weight": source,
                "right.weight": source,
            },
        )
        offloader = ModelOffloader.from_module(model)

        with activated_model(offloader, "cuda", adapters=[adapter]):
            assert model.left.weight is not model.right.weight
            assert (
                model.left.weight.data.qdata.data_ptr()
                != model.right.weight.data.qdata.data_ptr()
            )

        assert model.left.weight is not model.right.weight
        assert model.left.weight.is_meta
        assert model.right.weight.is_meta

    @CUDA
    def test_rolling_allocates_quantized_slot_from_later_active_block(
        self,
    ) -> None:
        class M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [
                        nn.Linear(64, 8, bias=False, device="meta"),
                        nn.Linear(64, 8, bias=False, device="meta"),
                    ]
                )
                self.requires_grad_(False)

        source = _make_convrot()
        adapter = Adapter.from_state_dict(
            {"blocks.1.weight": source},
        )
        model = M()
        offloader = ModelOffloader.from_module(
            model,
            OffloadConfig(
                offload_paths=("blocks",),
                block_compile=BlockCompileConfig(dynamic=False, fullgraph=True),
            ),
        )
        inputs = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
        expected = torch.nn.functional.linear(inputs, source.clone().cuda())

        with activated_model(offloader, "cuda", adapters=[adapter]) as active:
            torch.testing.assert_close(active.blocks[1](inputs), expected)
            assert isinstance(active.blocks[1].weight.data, _convrot_cls())

        assert all(param.is_meta for param in model.parameters())

    @CUDA
    @pytest.mark.parametrize(
        ("vram_budget_bytes", "compiled"),
        [
            (1024 * 1024 * 1024, False),
            (None, False),
            (None, True),
            (1024 * 1024 * 1024, True),
        ],
    )
    def test_quantized_parameter_values_work_in_every_offload_mode(
        self,
        vram_budget_bytes: int | None,
        compiled: bool,
    ) -> None:
        convrot_cls = _convrot_cls()

        class M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [
                        nn.Linear(64, 64, bias=False, device="meta")
                        for _ in range(3)
                    ]
                )
                self.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for block in self.blocks:
                    x = block(x)
                return x

        sources = [
            convrot_cls.from_hp(
                torch.randn(64, 64, dtype=torch.bfloat16),
                group_size=64,
            )
            for _ in range(3)
        ]
        adapter = Adapter.from_state_dict(
            {
                f"blocks.{idx}.weight": source
                for idx, source in enumerate(sources)
            },
            scale_parameter_values=True,
        )
        model = M()
        compile_config = (
            BlockCompileConfig(dynamic=False, fullgraph=True) if compiled else None
        )
        offloader = ModelOffloader.from_module(
            model,
            OffloadConfig(
                offload_paths=("blocks",),
                vram_budget_bytes=vram_budget_bytes,
                block_compile=compile_config,
            ),
        )
        inputs = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
        expected = inputs
        for source in sources:
            scaled = _scaled_value_reference(source.cuda(), 0.5)
            expected = torch.nn.functional.linear(expected, scaled)

        with activated_model(
            offloader,
            "cuda",
            adapters=[adapter],
            adapter_strengths=[0.5],
            stochastic_rounding=False,
        ) as active:
            torch.testing.assert_close(active(inputs), expected)

        assert all(param.is_meta for param in model.parameters())

    @CUDA
    def test_streamed_merge_updates_on_activate(self) -> None:
        convrot_cls = _convrot_cls()

        class M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [
                        nn.Linear(
                            64,
                            64,
                            bias=False,
                            dtype=torch.bfloat16,
                        ),
                        nn.Linear(
                            64,
                            64,
                            bias=False,
                            dtype=torch.bfloat16,
                        ),
                    ]
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for block in self.blocks:
                    x = block(x)
                return x

        model = M()
        for block in model.blocks:
            block.weight = nn.Parameter(
                convrot_cls.from_hp(
                    torch.randn(64, 64, dtype=torch.bfloat16),
                    group_size=64,
                ),
                requires_grad=False,
            )
        convrot = model.blocks[0].weight.data
        rank = 4
        a = torch.randn(rank, 64)
        b = torch.randn(64, rank)
        lora = Adapter.from_state_dict(
            state_dict={
                "blocks.0.lora_A.weight": a,
                "blocks.0.lora_B.weight": b,
            }
        )

        convrot_cuda = convrot_cls(
            convrot.qdata.cuda(),
            convrot.scale.cuda(),
            convrot.group_size,
            convrot.dtype,
        )
        expected = convrot_cuda.clone()
        expected.addmm_(
            b.cuda().to(expected.dtype),
            a.cuda().to(expected.dtype),
            alpha=0.5,
        )

        offloader = ModelOffloader.from_module(
            model,
            OffloadConfig(offload_paths=("blocks",)),
        )
        try:
            inputs = torch.randn(
                4,
                64,
                dtype=torch.bfloat16,
                device="cuda",
            )
            with activated_model(
                offloader,
                "cuda",
                adapters=[lora],
                adapter_strengths=[0.5],
                stochastic_rounding=False,
            ) as active:
                ran = False

                def _check_merged(mod: nn.Module, _inputs: object) -> None:
                    nonlocal ran
                    merged = mod.weight.data
                    assert isinstance(merged, convrot_cls)
                    assert torch.equal(merged.qdata, expected.qdata)
                    assert torch.equal(merged.scale, expected.scale)
                    ran = True

                handle = active.blocks[0].register_forward_pre_hook(_check_merged)
                try:
                    output = active(inputs)
                    torch.cuda.synchronize()
                finally:
                    handle.remove()
                assert ran
            assert output.shape == (4, 64)
        finally:
            offloader.deactivate()

    @CUDA
    def test_activation_defaults_to_stochastic_merge_and_releases_lock(
        self,
    ) -> None:
        convrot_cls = _convrot_cls()

        class M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)]
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.blocks[0](x)

        model = M()
        model.blocks[0].weight = nn.Parameter(
            convrot_cls.from_hp(
                torch.randn(64, 64, dtype=torch.bfloat16),
                group_size=64,
            ),
            requires_grad=False,
        )
        lora = Adapter.from_state_dict(
            state_dict={
                "blocks.0.lora_A.weight": torch.randn(4, 64),
                "blocks.0.lora_B.weight": torch.randn(64, 4),
            }
        )
        offloader = ModelOffloader.from_module(model, OffloadConfig(offload_paths=("blocks",)))

        samples: list[torch.Tensor] = []
        for _ in range(2):
            with activated_model(
                offloader,
                "cuda",
                adapters=[lora],
            ) as active:
                samples.append(
                    active.blocks[0].weight.data.qdata.cpu().clone()
                )
                output = active(
                    torch.randn(
                        2,
                        64,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                )
                assert output.shape == (2, 64)

        assert torch.equal(samples[0], samples[1])
        assert offloader.active_device is None

    def test_capture_host_value_reuses_compatible_quantized_checkpoint_tensor(self) -> None:
        convrot = _make_convrot()
        tensors, metadata = convrot.as_storage()
        qct = QuantizedCheckpointTensor(type(convrot), tensors, metadata, logical_shape=tuple(convrot.shape))
        assert capture_host_value(qct) is qct

    def test_cpu_activation_and_materialize_inside_inference_mode(self) -> None:
        convrot_cls = _convrot_cls()
        torch.manual_seed(3)
        rows, cols = 64, 64
        proto = nn.Module()
        proto.fc1 = nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16)
        proto.fc1.weight = nn.Parameter(
            convrot_cls.from_hp(torch.randn(rows, cols, dtype=torch.bfloat16), group_size=64),
            requires_grad=False,
        )
        proto.requires_grad_(False)
        store = ModelStore.from_module(proto)

        shell = nn.Module()
        shell.fc1 = nn.Linear(cols, rows, bias=False, device="meta").requires_grad_(False)
        offloader = store.bind(shell)
        resident = resident_instance(offloader)
        assert resident is not None
        hp1 = resident.params["fc1.weight"]

        x = torch.randn(2, cols, dtype=torch.bfloat16)
        with torch.inference_mode():
            with activated_model(offloader, "cpu") as model:
                assert not model.fc1.weight.is_inference()
                assert torch.isfinite(model.fc1(x)).all()
            assert not shell.fc1.weight.is_inference()
            mat = materialize_cpu_param(hp1)
            assert not mat.is_inference()

    @CUDA
    def test_cuda_activation_and_materialize_inside_inference_mode(self) -> None:
        convrot_cls = _convrot_cls()
        torch.manual_seed(3)
        rows, cols = 64, 64
        proto = nn.Module()
        proto.fc1 = nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16)
        proto.fc2 = nn.Linear(rows, cols, bias=False, dtype=torch.bfloat16)
        proto.fc1.weight = nn.Parameter(
            convrot_cls.from_hp(torch.randn(rows, cols, dtype=torch.bfloat16), group_size=64),
            requires_grad=False,
        )
        proto.fc2.weight = nn.Parameter(
            convrot_cls.from_hp(torch.randn(cols, rows, dtype=torch.bfloat16), group_size=64),
            requires_grad=False,
        )
        proto.requires_grad_(False)
        store = ModelStore.from_module(proto)

        shell = nn.Module()
        shell.fc1 = nn.Linear(cols, rows, bias=False, device="meta").requires_grad_(False)
        shell.fc2 = nn.Linear(rows, cols, bias=False, device="meta").requires_grad_(False)
        offloader = store.bind(shell)
        resident = resident_instance(offloader)
        assert resident is not None
        hp1 = resident.params["fc1.weight"]
        hp2 = resident.params["fc2.weight"]

        lora = Adapter.from_state_dict(
            {
                "fc1.lora_A.weight": torch.randn(4, cols, dtype=torch.bfloat16) * 0.1,
                "fc1.lora_B.weight": torch.randn(rows, 4, dtype=torch.bfloat16) * 0.1,
                "fc2.lora_A.weight": torch.randn(4, rows, dtype=torch.bfloat16) * 0.1,
                "fc2.lora_B.weight": torch.randn(cols, 4, dtype=torch.bfloat16) * 0.1,
            }
        )
        x = torch.randn(2, cols, dtype=torch.bfloat16, device="cuda")
        with torch.inference_mode():
            with activated_model(offloader, "cuda") as model:
                assert not model.fc1.weight.is_inference()
                assert not model.fc2.weight.is_inference()
                assert torch.isfinite(model.fc2(model.fc1(x))).all()
            assert not shell.fc1.weight.is_inference()
            assert not shell.fc2.weight.is_inference()
            with activated_model(
                offloader,
                "cuda",
                adapters=[lora],
                adapter_strengths=[0.5],
            ) as model:
                assert not model.fc1.weight.is_inference()
                assert not model.fc2.weight.is_inference()
                assert torch.isfinite(model.fc2(model.fc1(x))).all()
            t1 = alloc_gpu_target(hp1, torch.device("cuda"))
            copy_to_gpu(hp1, t1)
            t2 = alloc_gpu_target(hp2, torch.device("cuda"))
            copy_to_gpu(hp2, t2)
            assert not t1.param.is_inference()
            assert not t2.param.is_inference()
