"""Tests for unified GGUF-to-ConvRot INT8 offload."""

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.gguf import GgufTensor
from torch import nn

from piper_offload import (
    Adapter,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
    QuantizedCheckpointTensor,
    merge_adapter,
    requires_activation,
)
from piper_offload._host_weights import (
    HostParamTarget,
    HostWeight,
    alloc_gpu_target,
    capture_host_param,
    copy_to_gpu,
    make_cpu_param,
    param_representation,
    storage_sources,
    target_layout_for_tensor,
    tensor_compute_dtype,
    tensor_id,
    tensor_logical_shape,
    weight_cache_bytes,
)
from piper_offload._parameter_update import build_parameter_transform
from piper_offload.lora import LoRATransform, ScaledLoRAFactor
from piper_offload.parameter_delta import ParameterDelta
from tests._gguf_helpers import packed_q4_0, packed_q8_0

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
QUANT_TYPE = GGUFQuantizationType.Q4_0


def _transcode_reference(packed: torch.Tensor, *, quant_type: int | GGUFQuantizationType) -> ConvRotInt8Tensor:
    src = GgufTensor.from_quantized(packed.cuda(), quant_type=quant_type)
    dst = src.empty_active(ConvRotInt8Tensor, device="cuda")
    src.transcode_into(dst)
    return dst


@pytest.fixture()
def w() -> nn.Parameter:
    return nn.Parameter(
        GgufTensor.from_quantized(torch.zeros((4, 36), dtype=torch.uint8), quant_type=QUANT_TYPE),
        requires_grad=False,
    )


def _quantized_weight(
    seed: int,
    *,
    rows: int = 64,
    features: int = 64,
    quant_type: int | GGUFQuantizationType = QUANT_TYPE,
) -> tuple[nn.Parameter, torch.Tensor, GGUFQuantizationType]:
    qtype = GGUFQuantizationType(quant_type)
    generator = torch.Generator().manual_seed(seed)
    packed = (
        packed_q8_0(rows, features, generator=generator)
        if qtype == GGUFQuantizationType.Q8_0
        else packed_q4_0(rows, features, generator=generator)
    )
    param = nn.Parameter(GgufTensor.from_quantized(packed, quant_type=qtype), requires_grad=False)
    return param, packed, qtype


def _materialize(weight: nn.Parameter) -> tuple[HostWeight, HostParamTarget, Any]:
    host = capture_host_param(weight, repoint_plain=False)
    target = alloc_gpu_target(host, torch.device("cuda"))
    copy_to_gpu(host, target)
    torch.cuda.synchronize()
    return host, target, param_representation(target.param)


class TestGGUFSource:
    def test_adapter_derives_logical_layout(self, w: nn.Parameter) -> None:
        rep = param_representation(w)
        assert isinstance(rep, GgufTensor)
        assert tensor_logical_shape(rep) == (4, 64)
        assert tensor_compute_dtype(rep) is torch.bfloat16
        assert requires_activation(w)

        state = capture_host_param(w, repoint_plain=False)
        assert isinstance(state, QuantizedCheckpointTensor)
        (packed,) = storage_sources(state)
        assert isinstance(packed, torch.Tensor)
        assert packed.data_ptr() == rep.packed.data_ptr()
        torch.testing.assert_close(packed, rep.packed)
        assert state.wrapper_type is GgufTensor
        assert state.resolved_active_type is ConvRotInt8Tensor
        assert state.shape == (4, 64)
        assert weight_cache_bytes(state) == packed.nbytes
        assert type(packed) is torch.Tensor
        assert packed.dtype is torch.uint8
        assert tuple(packed.shape) == (4, 36)

    def test_roundtrips_cpu_param_zero_copy(self) -> None:
        weight, packed, qtype = _quantized_weight(0)
        state = capture_host_param(weight, repoint_plain=False)
        assert isinstance(state, QuantizedCheckpointTensor)
        rebuilt = make_cpu_param(state)
        rebuilt_rep = param_representation(rebuilt)
        assert isinstance(rebuilt_rep, GgufTensor)
        assert rebuilt_rep.quant_type == qtype
        assert rebuilt_rep.shape == (64, 64)
        assert rebuilt_rep.packed.data_ptr() == packed.data_ptr()
        torch.testing.assert_close(rebuilt_rep.packed, packed)

    def test_does_not_match_arbitrary_packed_tensor(self) -> None:
        plain = torch.zeros((4, 36), dtype=torch.uint8)
        assert not requires_activation(plain)
        captured = capture_host_param(nn.Parameter(plain, requires_grad=False), repoint_plain=False)
        assert type(captured) is torch.Tensor
        assert not isinstance(captured, QuantizedCheckpointTensor)

    def test_tensor_id_tracks_packed_storage(self, w: nn.Parameter) -> None:
        rep = param_representation(w)
        assert isinstance(rep, GgufTensor)
        alias = GgufTensor.from_quantized(rep.packed, quant_type=rep.quant_type)
        clone = GgufTensor.from_quantized(rep.packed.clone(), quant_type=rep.quant_type)

        assert tensor_id(rep) == tensor_id(alias)
        assert tensor_id(rep) != tensor_id(clone)

    def test_layout_signature_ignores_quant_type_and_matches_native_convrot_int8(self) -> None:
        q4, _p4, _qt4 = _quantized_weight(11, rows=64, features=64, quant_type=GGUFQuantizationType.Q4_0)
        q8, _p8, _qt8 = _quantized_weight(12, rows=64, features=64, quant_type=GGUFQuantizationType.Q8_0)
        wider, _pw, _qtw = _quantized_weight(13, rows=64, features=128, quant_type=GGUFQuantizationType.Q4_0)
        native_int8 = ConvRotInt8Tensor.from_quantized(
            torch.zeros((64, 64), dtype=torch.int8),
            torch.ones((64, 1), dtype=torch.float32),
            group_size=64,
        )

        q4_rep, q8_rep, wider_rep = (
            param_representation(q4),
            param_representation(q8),
            param_representation(wider),
        )
        assert tensor_id(q4_rep) != tensor_id(q8_rep)
        assert target_layout_for_tensor(q4_rep) == target_layout_for_tensor(q8_rep)
        assert target_layout_for_tensor(q4_rep) == target_layout_for_tensor(native_int8)
        assert target_layout_for_tensor(q4_rep) != target_layout_for_tensor(wider_rep)

    def test_model_store_bind_accepts_differing_quant_types_and_rejects_shape_mismatch(self) -> None:
        def _shell(weight: nn.Parameter) -> nn.Linear:
            mod = nn.Linear(64, 64, bias=False, device="meta")
            mod.weight = weight
            return mod.requires_grad_(False)

        q4, q4_packed, _qt4 = _quantized_weight(14, rows=64, features=64, quant_type=GGUFQuantizationType.Q4_0)
        q8, _q8_packed, _qt8 = _quantized_weight(15, rows=64, features=64, quant_type=GGUFQuantizationType.Q8_0)
        wider, _pw, _qtw = _quantized_weight(16, rows=64, features=128, quant_type=GGUFQuantizationType.Q4_0)
        store = ModelStore.from_module(_shell(q4))

        shell_q8 = _shell(q8)
        store.bind(shell_q8)
        bound = param_representation(shell_q8.weight)
        assert isinstance(bound, GgufTensor)
        assert bound.quant_type == GGUFQuantizationType.Q4_0
        torch.testing.assert_close(bound.packed, q4_packed)

        with pytest.raises(ValueError, match="layout mismatch"):
            store.bind(_shell(wider))

    def test_cpu_activation_rejected_before_shell_mutation(self) -> None:
        weight, _packed, _qt = _quantized_weight(17)
        model = nn.Linear(64, 64, bias=False, device="meta").requires_grad_(False)
        store = ModelStore.from_state_dict({"weight": weight})
        offloader = store.bind(model)

        with pytest.raises(ValueError, match="requires CUDA activation"):
            offloader.activate("cpu")

        assert isinstance(param_representation(model.weight), GgufTensor)


class TestPermanentMerge:
    def test_rejects_before_mutating_another_parameter(self) -> None:
        class Model(nn.Module):
            def __init__(self, gguf_weight: nn.Parameter) -> None:
                super().__init__()
                self.first = nn.Linear(64, 64, bias=False)
                self.second = nn.Linear(64, 64, bias=False)
                self.second.weight = gguf_weight

        weight, _packed, _quant_type = _quantized_weight(8)
        model = Model(weight)
        model.requires_grad_(False)
        first_before = model.first.weight.detach().clone()
        adapter = Adapter.from_state_dict(
            {
                "first.lora_A.weight": torch.randn(4, 64),
                "first.lora_B.weight": torch.randn(64, 4),
                "second.lora_A.weight": torch.randn(4, 64),
                "second.lora_B.weight": torch.randn(64, 4),
            }
        )

        with pytest.raises(ValueError, match="Permanent updates to .*GgufTensor"):
            merge_adapter(model, [(adapter, 1.0)])

        torch.testing.assert_close(model.first.weight, first_before)

    def test_rejects_scaled_parameter_value(self) -> None:
        weight, _packed, _quant_type = _quantized_weight(9)
        model = nn.Linear(64, 64, bias=False, device="meta", dtype=torch.bfloat16)
        model.weight.requires_grad_(False)
        adapter = Adapter.from_state_dict({"weight": weight}, scale_parameter_values=True)

        with pytest.raises(ValueError, match="Permanent updates to transcoded GgufTensor"):
            merge_adapter(model, [(adapter, 0.5)])

        assert model.weight.is_meta

    def test_allows_exact_parameter_value(self) -> None:
        weight, packed, quant_type = _quantized_weight(10)
        model = nn.Linear(64, 64, bias=False, device="meta", dtype=torch.bfloat16)
        model.weight.requires_grad_(False)
        adapter = Adapter.from_state_dict({"weight": weight})

        assert merge_adapter(model, [(adapter, 0.5)]) == 1

        rep = param_representation(model.weight)
        assert isinstance(rep, GgufTensor)
        assert rep.quant_type == quant_type
        torch.testing.assert_close(rep.packed, packed)


class TestDirectConversion:
    @CUDA
    def test_external_parameter_activates_as_convrot(self) -> None:
        weight, packed, quant_type = _quantized_weight(1)
        model = nn.Linear(64, 64, bias=False)
        model.weight = weight
        offloader = ModelOffloader.from_module(model)

        offloader.activate("cuda")
        try:
            actual = param_representation(model.weight)
            expected = _transcode_reference(packed, quant_type=quant_type)
            assert isinstance(actual, ConvRotInt8Tensor)
            torch.testing.assert_close(actual.qdata, expected.qdata)
            torch.testing.assert_close(actual.scale, expected.scale)
        finally:
            offloader.deactivate()

        assert isinstance(param_representation(model.weight), GgufTensor)

    @CUDA
    def test_parameter_value_activates_as_convrot(self) -> None:
        weight, packed, quant_type = _quantized_weight(2)
        model = nn.Linear(64, 64, bias=False, device="meta", dtype=torch.bfloat16)
        model.weight.requires_grad_(False)
        offloader = ModelOffloader.from_module(model)
        adapter = Adapter.from_state_dict({"weight": weight})

        offloader.activate("cuda", adapters=[adapter], stochastic_rounding=False)
        try:
            actual = param_representation(model.weight)
            expected = _transcode_reference(packed, quant_type=quant_type)
            assert isinstance(actual, ConvRotInt8Tensor)
            torch.testing.assert_close(actual.qdata, expected.qdata)
            torch.testing.assert_close(actual.scale, expected.scale)
        finally:
            offloader.deactivate()

        assert model.weight.is_meta

    @CUDA
    def test_scaled_parameter_value_uses_convrot_dense_merge(self) -> None:
        weight, packed, quant_type = _quantized_weight(3)
        model = nn.Linear(64, 64, bias=False, device="meta", dtype=torch.bfloat16)
        model.weight.requires_grad_(False)
        offloader = ModelOffloader.from_module(model)
        adapter = Adapter.from_state_dict({"weight": weight}, scale_parameter_values=True)

        offloader.activate(
            "cuda",
            adapters=[adapter],
            adapter_strengths=[0.5],
            stochastic_rounding=False,
        )
        try:
            actual = param_representation(model.weight)
            expected = _transcode_reference(packed, quant_type=quant_type)
            expected.addmm_(
                torch.zeros(expected.shape[0], 1, dtype=expected.dtype, device=expected.device),
                torch.zeros(1, expected.shape[1], dtype=expected.dtype, device=expected.device),
                beta=0.5,
            )
            torch.testing.assert_close(actual.qdata, expected.qdata)
            torch.testing.assert_close(actual.scale, expected.scale)
        finally:
            offloader.deactivate()

    @CUDA
    def test_conversion_reuses_storage(self) -> None:
        first, first_packed, first_quant_type = _quantized_weight(4, quant_type=GGUFQuantizationType.Q4_0)
        second, second_packed, second_quant_type = _quantized_weight(5, quant_type=GGUFQuantizationType.Q8_0)
        assert tuple(first_packed.shape) != tuple(second_packed.shape)
        _first_backing, state, actual = _materialize(first)
        assert not hasattr(state, "staging")
        expected = _transcode_reference(first_packed, quant_type=first_quant_type)

        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)
        qdata_ptr = actual.qdata.data_ptr()
        scale_ptr = actual.scale.data_ptr()

        second_backing = capture_host_param(second, repoint_plain=False)
        copy_to_gpu(second_backing, state)
        torch.cuda.synchronize()
        expected_second = _transcode_reference(second_packed, quant_type=second_quant_type)

        assert actual.qdata.data_ptr() == qdata_ptr
        assert actual.scale.data_ptr() == scale_ptr
        torch.testing.assert_close(actual.qdata, expected_second.qdata)
        torch.testing.assert_close(actual.scale, expected_second.scale)

    @CUDA
    def test_lora_merges_into_converted_target(self) -> None:
        weight, packed, quant_type = _quantized_weight(6)
        backing = capture_host_param(weight, repoint_plain=False)
        rank = 4
        a = torch.randn(rank, 64)
        b = torch.randn(64, rank)
        strength = 0.25
        transform = LoRATransform([ScaledLoRAFactor.from_tensors(a, b, strength)])
        transform.validate_host_param(backing)
        target = alloc_gpu_target(backing, torch.device("cuda"))
        active = target.param
        copy_to_gpu(backing, target)

        transform.apply_parameter(active)
        actual = param_representation(active)
        expected = _transcode_reference(packed, quant_type=quant_type)
        expected.addmm_(
            b.to(device="cuda", dtype=torch.bfloat16),
            a.to(device="cuda", dtype=torch.bfloat16),
            alpha=strength,
        )

        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)

    @CUDA
    def test_dense_delta_merges_into_converted_target(self) -> None:
        weight, packed, quant_type = _quantized_weight(7)
        backing = capture_host_param(weight, repoint_plain=False)
        dense = torch.randn(64, 64)
        strength = 0.125
        transform = build_parameter_transform(
            [ParameterDelta.from_tensors(dense=dense).scaled(strength)],
            source_scale=1.0,
            stochastic_rounding=False,
            target_key="",
        )
        transform.validate_host_param(backing)
        target = alloc_gpu_target(backing, torch.device("cuda"))
        active = target.param
        copy_to_gpu(backing, target)

        transform.apply_parameter(active)
        actual = param_representation(active)
        expected = _transcode_reference(packed, quant_type=quant_type)
        expected.add_(dense.to(device="cuda", dtype=torch.bfloat16), alpha=strength)

        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)

    @CUDA
    def test_mixed_quant_and_native_int8_streaming_blocks_share_two_target_pool(self) -> None:
        class _BlockModel(nn.Module):
            def __init__(self, weights: tuple[nn.Parameter, ...]) -> None:
                super().__init__()
                blocks = []
                for w in weights:
                    layer = nn.Linear(64, 64, bias=False)
                    layer.weight = w
                    blocks.append(layer)
                self.blocks = nn.ModuleList(blocks)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.blocks[0](x)
                for block in self.blocks[1:]:
                    out = out + block(x)
                return out

        q4_w, q4_packed, q4_qt = _quantized_weight(21, quant_type=GGUFQuantizationType.Q4_0)
        q8_w, q8_packed, q8_qt = _quantized_weight(22, quant_type=GGUFQuantizationType.Q8_0)
        native_w = nn.Parameter(
            ConvRotInt8Tensor.from_quantized(
                torch.randint(-127, 127, (64, 64), dtype=torch.int8),
                torch.rand((64, 1), dtype=torch.float32) * 0.05 + 0.01,
                group_size=64,
            ),
            requires_grad=False,
        )
        model = _BlockModel((q4_w, q8_w, native_w))

        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        expected = (
            F.linear(x, _transcode_reference(q4_packed, quant_type=q4_qt))
            + F.linear(x, _transcode_reference(q8_packed, quant_type=q8_qt))
            + F.linear(x, native_w.data.cuda())
        )

        seen_ptrs: list[int] = []
        handles = [
            block.register_forward_hook(
                lambda mod, _inp, _out: seen_ptrs.append(
                    param_representation(mod.weight).qdata.data_ptr()
                )
            )
            for block in model.blocks
        ]

        offloader = ModelOffloader.from_module(
            model,
            OffloadConfig(offload_paths=("blocks",)),
        )
        offloader.activate("cuda")
        try:
            with torch.inference_mode():
                actual = model(x)
                torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected)
            # Active + lookahead share a 2-target pool across Q4_0, Q8_0, and native ConvRotInt8Tensor!
            assert len(seen_ptrs) == 3
            assert len(set(seen_ptrs)) == 2
            assert seen_ptrs[2] == seen_ptrs[0]
        finally:
            for handle in handles:
                handle.remove()
            offloader.deactivate()

    def test_quantized_entry_rejects_unsupported_active_type_upfront(self) -> None:
        packed = packed_q4_0(64, 64, generator=torch.Generator().manual_seed(30))
        with pytest.raises(NotImplementedError, match="does not support transcoding to Tensor"):
            QuantizedCheckpointTensor(
                GgufTensor,
                storage={"packed": packed},
                metadata={"quant_type": GGUFQuantizationType.Q4_0, "dtype": torch.bfloat16},
                active_type=torch.Tensor,
            )

    def test_quantized_entry_slice_rows_convrot_int8(self) -> None:
        w = ConvRotInt8Tensor.from_quantized(
            torch.randint(-127, 127, (32, 64), dtype=torch.int8),
            torch.rand((32, 1), dtype=torch.float32) * 0.05 + 0.01,
            group_size=64,
            act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32),
        )
        tensors, meta = w.as_storage()
        entry = QuantizedCheckpointTensor(ConvRotInt8Tensor, tensors, dict(meta))
        sliced = entry.slice_rows(8, 24)
        assert sliced.shape == (16, 64)
        loaded = sliced.read_cpu()
        assert isinstance(loaded, ConvRotInt8Tensor)
        assert torch.equal(loaded.qdata, w.qdata[8:24])
        assert torch.equal(loaded.scale, w.scale[8:24])
        assert loaded.act_per_tensor_scale is not None
        assert float(loaded.act_per_tensor_scale) == pytest.approx(0.25)

    @CUDA
    def test_custom_quantized_weight_transcodes_to_dense_tensor(self) -> None:
        from piper_kernels.weights import QuantizedWeight, WeightCapabilities
        from piper_kernels.weights._views import register_view_ops

        class _DenseTranscodeWeight(QuantizedWeight):
            tensor_data_names = ["_packed", "_scale"]
            tensor_attribute_names: list[str] = []
            _packed: torch.Tensor
            _scale: torch.Tensor

            def __new__(cls, packed: torch.Tensor, scale: torch.Tensor) -> _DenseTranscodeWeight:
                inst = torch.Tensor._make_wrapper_subclass(
                    cls,
                    packed.shape,
                    dtype=torch.bfloat16,
                    device=packed.device,
                    requires_grad=False,
                )
                inst._packed = packed
                inst._scale = scale
                return inst

            @classmethod
            def __tensor_unflatten__(
                cls,
                inner_tensors: dict[str, torch.Tensor],
                tensor_attributes: dict[str, Any],
                outer_size: Any,
                outer_stride: Any,
            ) -> _DenseTranscodeWeight:
                del tensor_attributes, outer_size, outer_stride
                return cls(inner_tensors["_packed"], inner_tensors["_scale"])

            @property
            def capabilities(self) -> WeightCapabilities:
                return WeightCapabilities(direct_execution=False)

            @property
            def default_active_type(self) -> type[torch.Tensor]:
                return torch.Tensor

            def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
                return {"packed": self._packed, "scale": self._scale}, {}

            @classmethod
            def from_storage(
                cls,
                tensors: dict[str, torch.Tensor],
                metadata: dict[str, Any],
            ) -> _DenseTranscodeWeight:
                del metadata
                return cls(tensors["packed"], tensors["scale"])

            def empty_active(
                self,
                target_type: type[torch.Tensor],
                *,
                device: torch.device | str,
            ) -> torch.Tensor:
                if target_type is not torch.Tensor:
                    raise NotImplementedError(f"unsupported target {target_type.__name__}")
                return torch.empty(self.shape, dtype=torch.bfloat16, device=device)

            def transcode_into(self, target: torch.Tensor) -> None:
                target.copy_((self._packed.float() * self._scale).to(target.dtype))

            def to(self, *args: Any, **kwargs: Any) -> _DenseTranscodeWeight:
                return type(self)(self._packed.to(*args, **kwargs), self._scale.to(*args, **kwargs))

            def copy_(self, src: Any, non_blocking: bool = False) -> _DenseTranscodeWeight:
                self._packed.copy_(src._packed, non_blocking=non_blocking)
                self._scale.copy_(src._scale, non_blocking=non_blocking)
                return self

        register_view_ops(_DenseTranscodeWeight)
        packed = torch.randint(-64, 64, (16, 32), dtype=torch.int8)
        scale = torch.rand((16, 1), dtype=torch.float32) * 0.05 + 0.01
        entry = QuantizedCheckpointTensor(_DenseTranscodeWeight, {"packed": packed, "scale": scale}, {})
        assert entry.resolved_active_type is torch.Tensor

        model = nn.Linear(32, 16, bias=False, device="meta").requires_grad_(False)
        offloader = ModelStore.from_state_dict({"weight": entry}).bind(model)
        x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        expected_w = (packed.cuda().float() * scale.cuda()).to(torch.bfloat16)

        offloader.activate("cuda")
        try:
            assert type(model.weight.data) is torch.Tensor
            torch.testing.assert_close(model.weight.data, expected_w)
            with torch.inference_mode():
                torch.testing.assert_close(model(x), F.linear(x, expected_w))
        finally:
            offloader.deactivate()

    @CUDA
    def test_resident_activation_retains_no_permanent_staging_vram(self) -> None:
        items = [
            _quantized_weight(200 + idx, rows=512, features=512, quant_type=GGUFQuantizationType.Q4_0)
            for idx in range(8)
        ]
        layers = []
        for weight, _packed, _qt in items:
            layer = nn.Linear(512, 512, bias=False)
            layer.weight = weight
            layers.append(layer)
        model = nn.Sequential(*layers)
        offloader = ModelOffloader.from_module(model)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        offloader.activate("cuda")
        try:
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() - baseline
            target_bytes = sum(
                param_representation(layer.weight).qdata.nbytes
                + param_representation(layer.weight).scale.nbytes
                for layer in layers
            )
            packed_bytes = sum(packed.nbytes for _w, packed, _qt in items)
            assert allocated <= target_bytes + 16 * 1024
            assert allocated < target_bytes + packed_bytes // 2
        finally:
            offloader.deactivate()
