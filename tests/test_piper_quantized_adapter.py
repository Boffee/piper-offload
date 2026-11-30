"""Tests for quantized offload across ``ConvRotTrellisTensor`` and custom ``QuantizedWeight``."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight
from piper_kernels.weights._views import register_view_ops
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from torch import nn

from piper_offload import (
    Adapter,
    ModelCache,
    ModelOffloader,
    ModelSpec,
    ModelStore,
    OffloadConfig,
    ParameterDelta,
    QuantizedCheckpointTensor,
    merge_adapter,
    requires_activation,
)
from piper_offload._host_weights import (
    capture_host_param,
    gpu_target_bytes,
    make_cpu_param,
    storage_sources,
    target_layout_for_tensor,
    tensor_id,
    validate_dense_merge,
    validate_lora_merge,
    weight_cache_bytes,
)
from tests.conftest import activated_model, offloaded_units, resident_instance

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_trellis_weight(
    out_features: int = 32,
    in_features: int = 128,
    *,
    bpw: int = 3,
    bytes_per_block: int | None = None,
    block_size: int = 16,
    group_size: int = 64,
    logical_dtype: torch.dtype = torch.bfloat16,
    row_widths: torch.Tensor | None = None,
    act_per_tensor_scale: torch.Tensor | None = None,
    seed: int = 0,
) -> ConvRotTrellisTensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    blocks_per_row = in_features // block_size
    block_scales = torch.randint(0x20, 0x80, (out_features, blocks_per_row), generator=gen, dtype=torch.uint8)
    scale = (
        torch.rand((out_features, 1), generator=gen, dtype=torch.float32) * 0.5 + 0.25
    )
    if row_widths is None:
        resolved_bpb = (
            ((bpw * block_size + 31) // 32) * 4 + 4
            if bytes_per_block is None
            else bytes_per_block
        )
        bitstreams = torch.randint(
            0, 256, (out_features, blocks_per_row, resolved_bpb), generator=gen, dtype=torch.uint8
        )
    else:
        total_bytes = int(row_widths.sum().item()) * blocks_per_row
        bitstreams = torch.randint(0, 256, (total_bytes,), generator=gen, dtype=torch.uint8)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=logical_dtype,
        row_widths=row_widths,
        act_per_tensor_scale=act_per_tensor_scale,
    )


class _TrellisNet(nn.Module):
    def __init__(
        self,
        *,
        out_features: int = 32,
        in_features: int = 128,
        weights: list[torch.Tensor],
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for w in weights:
            lin = nn.Linear(in_features, out_features, bias=False, device="meta")
            lin.weight = nn.Parameter(w, requires_grad=False)
            self.blocks.append(lin)
        self.eval().requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class _SyntheticQuantizedWeight(QuantizedWeight):
    """Minimal third-party-style ``QuantizedWeight`` testing generic adapter support."""

    _format_name = "synthetic_quant"
    _update_format_name = "synthetic_quant"
    tensor_data_names = ["qdata", "scale"]
    optional_tensor_data_names = ["extra_scale"]
    tensor_attribute_names = ["dtype", "tag"]
    optional_tensor_attribute_names = ["transposed"]

    qdata: torch.Tensor
    scale: torch.Tensor
    extra_scale: torch.Tensor | None
    tag: int

    @staticmethod
    def __new__(
        cls,
        qdata: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        tag: int = 1,
        *,
        extra_scale: torch.Tensor | None = None,
        transposed: bool = False,
    ) -> _SyntheticQuantizedWeight:
        shape = (qdata.shape[1], qdata.shape[0]) if transposed else tuple(qdata.shape)
        self = cast(
            _SyntheticQuantizedWeight,
            torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=qdata.device),
        )
        self.qdata = qdata
        self.scale = scale
        self.tag = int(tag)
        self.extra_scale = extra_scale
        self.transposed = bool(transposed)
        return self

    def _validate_storage_for_export(self) -> None:
        for name in ("qdata", "scale", "extra_scale"):
            tensor = getattr(self, name)
            if tensor is not None and not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = self.dtype if output_dtype is None else output_dtype
        w = self.qdata.to(dt) * self.scale.to(dt)
        if self.extra_scale is not None:
            w = w * self.extra_scale.to(dt)
        return w.t() if self.transposed else w

    def _transpose(self) -> _SyntheticQuantizedWeight:
        return _SyntheticQuantizedWeight(
            self.qdata,
            self.scale,
            self.dtype,
            self.tag,
            extra_scale=self.extra_scale,
            transposed=not self.transposed,
        )


register_view_ops(_SyntheticQuantizedWeight)


@_SyntheticQuantizedWeight.implements_torch_function(F.linear)
def _synthetic_linear(
    _func: object,
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> torch.Tensor:
    weight = cast(_SyntheticQuantizedWeight, args[1])
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    return F.linear(args[0], weight.dequantize(), bias)


def _capture_quantized(weight: QuantizedWeight) -> QuantizedCheckpointTensor:
    captured = capture_host_param(nn.Parameter(weight, requires_grad=False), repoint_plain=False)
    assert isinstance(captured, QuantizedCheckpointTensor)
    return captured


class TestConvRotTrellisOffload:
    def test_selection_host_param_and_metadata_signatures(self) -> None:
        uniform = _make_trellis_weight(32, 128, bpw=3, group_size=64, block_size=16, seed=1)
        var_rw = torch.tensor([8, 12, 16, 12, 8] * 6 + [12, 16], dtype=torch.uint8)
        variable = _make_trellis_weight(32, 128, group_size=64, block_size=16, row_widths=var_rw, seed=1)

        for weight, expected_slots in ((uniform, 3), (variable, 4)):
            assert not requires_activation(weight)

            hw = _capture_quantized(weight)
            assert len(storage_sources(hw)) == expected_slots
            rebuilt = cast(ConvRotTrellisTensor, make_cpu_param(hw).data)
            assert isinstance(rebuilt, ConvRotTrellisTensor)
            assert rebuilt.group_size == weight.group_size
            assert rebuilt.block_size == weight.block_size
            assert rebuilt.dtype == weight.dtype
            assert tensor_id(rebuilt) == tensor_id(weight)
            assert target_layout_for_tensor(rebuilt) == target_layout_for_tensor(weight)
            torch.testing.assert_close(rebuilt.dequantize(), weight.dequantize(), rtol=0, atol=0)

        diff_group = _make_trellis_weight(32, 128, bpw=3, group_size=16, seed=1)
        diff_dtype = _make_trellis_weight(
            32, 128, bpw=3, group_size=64, logical_dtype=torch.float16, seed=1
        )
        other_storage = _make_trellis_weight(32, 128, bpw=3, group_size=64, seed=2)
        assert tensor_id(uniform) != tensor_id(variable)
        assert tensor_id(uniform) != tensor_id(diff_group)
        assert tensor_id(uniform) != tensor_id(diff_dtype)
        assert tensor_id(uniform) != tensor_id(other_storage)
        assert target_layout_for_tensor(uniform) != target_layout_for_tensor(diff_group)
        assert target_layout_for_tensor(uniform) != target_layout_for_tensor(diff_dtype)
        assert target_layout_for_tensor(uniform) != target_layout_for_tensor(variable)
        assert target_layout_for_tensor(uniform) == target_layout_for_tensor(other_storage)

    @pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
    def test_cpu_offloader_resident_and_streaming_parity(self, bpw: int) -> None:
        w0 = _make_trellis_weight(64, 64, bpw=bpw, group_size=64, seed=10 + bpw)
        rw = torch.tensor([8, 12, 16, 12, 8] * 12 + [8, 12, 16, 12], dtype=torch.uint8)
        w1 = _make_trellis_weight(64, 64, group_size=64, row_widths=rw, seed=20 + bpw)

        proto = _TrellisNet(out_features=64, in_features=64, weights=[w0, w1])
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = proto(x)
        store = ModelStore.from_module(proto)

        for cfg in (None, OffloadConfig(offload_paths=("blocks",))):
            shell = _TrellisNet(
                out_features=64,
                in_features=64,
                weights=[torch.empty((64, 64), dtype=torch.bfloat16, device="meta") for _ in range(2)],
            )
            offloader = store.bind(shell, config=cfg)
            assert (resident_instance(offloader) is None) is (cfg is not None)
            assert len(offloaded_units(offloader)) == (2 if cfg is not None else 0)
            with activated_model(offloader, "cpu") as active, torch.inference_mode():
                actual = active(x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not shell.blocks[0].weight.is_meta

    def test_tied_weights_store_and_model_cache_lifecycle(self) -> None:
        rw = torch.tensor([8, 12, 16, 12, 8] * 6 + [8, 16], dtype=torch.uint8)
        shared = _make_trellis_weight(32, 64, group_size=64, row_widths=rw, seed=7)

        class TiedModel(nn.Module):
            def __init__(self, w: torch.Tensor) -> None:
                super().__init__()
                self.a = nn.Linear(64, 32, bias=False, device="meta")
                self.b = nn.Linear(64, 32, bias=False, device="meta")
                self.a.weight = nn.Parameter(w, requires_grad=False)
                self.b.weight = self.a.weight
                self.eval().requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x, self.a.weight) + F.linear(x, self.b.weight)

        proto = TiedModel(shared)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = proto(x)

        store = ModelStore.from_module(proto)
        single_hw = _capture_quantized(shared)
        assert store.cache_bytes == weight_cache_bytes(single_hw)

        shell = TiedModel(torch.empty((32, 64), dtype=torch.bfloat16, device="meta"))
        bound = store.bind(shell)
        with activated_model(bound, "cpu") as active, torch.inference_mode():
            assert active.a.weight.data.bitstreams.data_ptr() == active.b.weight.data.bitstreams.data_ptr()
            torch.testing.assert_close(active(x), expected, rtol=0, atol=0)

        cache = ModelCache()
        spec = ModelSpec(
            key="trellis",
            factory=lambda: TiedModel(_make_trellis_weight(32, 64, group_size=64, row_widths=rw, seed=7)),
        )
        with cache.use(spec, device="cpu") as cached, torch.inference_mode():
            torch.testing.assert_close(cached(x), expected, rtol=0, atol=0)
        cache.clear()

    @CUDA
    def test_cuda_execution_uniform_bpw_and_variable_row(self) -> None:
        torch.manual_seed(42)
        weights = [
            _make_trellis_weight(64, 64, bpw=bpw, group_size=64, seed=30 + bpw) for bpw in (2, 3, 4, 5, 6)
        ]
        rw = torch.tensor([8, 12, 16, 12, 8] * 12 + [8, 12, 16, 12], dtype=torch.uint8)
        weights.append(_make_trellis_weight(64, 64, group_size=64, row_widths=rw, seed=40))

        model = _TrellisNet(out_features=64, in_features=64, weights=weights)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            cpu_linear_refs = [F.linear(x, b.weight.data) for b in model.blocks]
            cpu_deq_refs = [
                F.linear(x, cast(ConvRotTrellisTensor, b.weight.data).dequantize()) for b in model.blocks
            ]
            gpu_expected = x.cuda()
            for b in model.blocks:
                gpu_expected = F.linear(gpu_expected, cast(ConvRotTrellisTensor, b.weight.data).cuda())
            gpu_expected = gpu_expected.cpu()

        store = ModelStore.from_module(model)
        for cfg in (None, OffloadConfig(offload_paths=("blocks",))):
            shell = _TrellisNet(
                out_features=64,
                in_features=64,
                weights=[torch.empty((64, 64), dtype=torch.bfloat16, device="meta") for _ in weights],
            )
            offloader = store.bind(shell, config=cfg)
            assert (resident_instance(offloader) is None) is (cfg is not None)
            assert len(offloaded_units(offloader)) == (len(weights) if cfg is not None else 0)
            with activated_model(offloader, "cuda") as active, torch.inference_mode():
                actual = active(x.cuda()).cpu()
                torch.testing.assert_close(actual, gpu_expected, rtol=0, atol=0)
                if cfg is None:
                    for b, lin_ref, deq_ref in zip(active.blocks, cpu_linear_refs, cpu_deq_refs, strict=True):
                        gpu_out = F.linear(x.cuda(), b.weight).cpu()
                        torch.testing.assert_close(gpu_out, lin_ref, rtol=2e-2, atol=2e-2)
                        torch.testing.assert_close(gpu_out, deq_ref, rtol=5e-2, atol=5e-2)
            assert not shell.blocks[0].weight.is_meta

        cache = ModelCache()
        spec = ModelSpec(
            key="trellis-cuda",
            factory=lambda: _TrellisNet(out_features=64, in_features=64, weights=weights),
            config=OffloadConfig(offload_paths=("blocks",)),
        )
        with cache.use(spec, device="cuda") as active, torch.inference_mode():
            torch.testing.assert_close(active(x.cuda()).cpu(), gpu_expected, rtol=0, atol=0)
        cache.clear()

    def test_parameter_value_update_cpu_and_cuda(self) -> None:
        rw = torch.tensor([8, 12, 16, 12] * 8, dtype=torch.uint8)
        w_new = _make_trellis_weight(32, 64, group_size=64, row_widths=rw, seed=52)

        model = nn.Module()
        model.w = nn.Parameter(torch.empty((32, 64), dtype=torch.bfloat16, device="meta"), requires_grad=False)
        model.requires_grad_(False)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected_cpu = F.linear(x, w_new)
            expected_deq = F.linear(x, w_new.dequantize())

        val_adapter = Adapter.from_state_dict({"w": w_new}, scale_parameter_values=False)
        if torch.cuda.is_available():
            offloader = ModelOffloader.from_module(model)
            expected_cuda = F.linear(x.cuda(), w_new.cuda()).cpu()
            with activated_model(offloader, "cuda", adapters=[val_adapter], adapter_strengths=[1.0]):
                assert isinstance(model.w.data, ConvRotTrellisTensor) and model.w.is_cuda
                torch.testing.assert_close(F.linear(x.cuda(), model.w).cpu(), expected_cuda, rtol=0, atol=0)
                torch.testing.assert_close(F.linear(x.cuda(), model.w).cpu(), expected_deq, rtol=2e-2, atol=2e-2)

        cpu_model = nn.Module()
        cpu_model.w = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta"), requires_grad=False
        )
        cpu_model.requires_grad_(False)
        merge_adapter(cpu_model, [(val_adapter, 1.0)])
        assert isinstance(cpu_model.w.data, ConvRotTrellisTensor) and cpu_model.w.device.type == "cpu"
        torch.testing.assert_close(F.linear(x, cpu_model.w), expected_cpu, rtol=0, atol=0)
        torch.testing.assert_close(F.linear(x, cpu_model.w), expected_deq, rtol=2e-2, atol=2e-2)

    def test_preflight_rejections_preserve_sibling_weights(self) -> None:
        w = _make_trellis_weight(32, 64, bpw=4, group_size=64, seed=61)

        wt = w.t()
        with pytest.raises(NotImplementedError, match="transposed weight"):
            tensor_id(wt)
        with pytest.raises(NotImplementedError, match="transposed weight"):
            capture_host_param(nn.Parameter(wt, requires_grad=False))

        strided_bits = torch.randint(0, 256, (32, 8, 8), dtype=torch.uint8)[:, ::2, :]
        assert not strided_bits.is_contiguous()
        non_contig = ConvRotTrellisTensor.from_quantized(
            w.bitstreams.clone(),
            w.block_scales.clone(),
            w.scale.clone(),
            block_size=16,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        non_contig.bitstreams = strided_bits
        with pytest.raises(ValueError, match="contiguous"):
            tensor_id(non_contig)

        class MixedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.plain = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
                self.trellis = nn.Linear(64, 32, bias=False, device="meta")
                self.trellis.weight = nn.Parameter(w, requires_grad=False)
                self.eval().requires_grad_(False)

        net = MixedNet()
        plain_before = net.plain.weight.detach().clone()

        dense = Adapter({
            "plain.weight": ParameterDelta.from_tensors(dense=torch.randn(32, 64, dtype=torch.bfloat16) * 0.1),
            "trellis.weight": ParameterDelta.from_tensors(
                dense=torch.randn(32, 64, dtype=torch.bfloat16) * 0.1
            ),
        })
        lora = Adapter.from_state_dict({
            "plain.lora_A.weight": torch.randn(4, 64, dtype=torch.bfloat16) * 0.1,
            "plain.lora_B.weight": torch.randn(32, 4, dtype=torch.bfloat16) * 0.1,
            "trellis.lora_A.weight": torch.randn(4, 64, dtype=torch.bfloat16) * 0.1,
            "trellis.lora_B.weight": torch.randn(32, 4, dtype=torch.bfloat16) * 0.1,
        })
        for upd in (dense, lora):
            with pytest.raises(ValueError, match="ConvRotTrellisTensor does not support in-place"):
                merge_adapter(net, [(upd, 0.5)])
            torch.testing.assert_close(net.plain.weight, plain_before)

        if torch.cuda.is_available():
            offloader = ModelOffloader.from_module(net)
            for upd in (dense, lora):
                with pytest.raises(ValueError, match="ConvRotTrellisTensor does not support in-place"):
                    offloader.activate("cuda", adapters=[upd], adapter_strengths=[0.5])
                assert offloader.active_device is None
                torch.testing.assert_close(net.plain.weight, plain_before)

    def test_non_integer_bpw_byte_accounting_and_scaled_value_rejection(self) -> None:
        w_frac = _make_trellis_weight(
            32, 64, bytes_per_block=24, block_size=64, group_size=64, seed=105
        )
        rw = torch.tensor([20, 24, 36, 52] * 8, dtype=torch.uint8)
        w_var = _make_trellis_weight(32, 64, block_size=64, group_size=64, row_widths=rw, seed=106)
        for w in (w_frac, w_var):
            hw = _capture_quantized(w)
            expected_bytes = sum(t.nbytes for t in storage_sources(hw))
            assert weight_cache_bytes(hw) == gpu_target_bytes(hw) == expected_bytes

        x = torch.randn(2, 64, dtype=torch.bfloat16)
        model = _TrellisNet(out_features=32, in_features=64, weights=[w_frac])
        with torch.inference_mode():
            expected_cpu = model(x)
        offloader = ModelOffloader.from_module(model)
        with activated_model(offloader, "cpu") as active, torch.inference_mode():
            torch.testing.assert_close(active(x), expected_cpu, rtol=0, atol=0)
        if torch.cuda.is_available():
            expected_cuda = F.linear(x.cuda(), w_frac.cuda()).cpu()
            with activated_model(offloader, "cuda") as active, torch.inference_mode():
                torch.testing.assert_close(active(x.cuda()).cpu(), expected_cuda, rtol=0, atol=0)

        scaled = Adapter.from_state_dict({"w": w_frac}, scale_parameter_values=True)
        meta_m = nn.Module()
        meta_m.w = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta"), requires_grad=False
        )
        meta_m.requires_grad_(False)
        with pytest.raises(ValueError, match="ConvRotTrellisTensor does not support in-place"):
            merge_adapter(meta_m, [(scaled, 0.5)])
        assert meta_m.w.is_meta
        if torch.cuda.is_available():
            meta_off = ModelOffloader.from_module(meta_m)
            with pytest.raises(ValueError, match="ConvRotTrellisTensor does not support in-place"):
                meta_off.activate("cuda", adapters=[scaled], adapter_strengths=[0.5])
            assert meta_off.active_device is None and meta_m.w.is_meta


def _assert_custom_subclass_cuda_lifecycle(
    store: ModelStore,
    shell_stream: _TrellisNet,
    offloader: ModelOffloader,
    val_adapter: Adapter,
    w_new: _SyntheticQuantizedWeight,
    x: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    seen_cuda: list[tuple[bool, int]] = []
    handle = shell_stream.blocks[0].register_forward_pre_hook(
        lambda mod, _inp: seen_cuda.append(
            (mod.weight.data.is_cuda, cast(_SyntheticQuantizedWeight, mod.weight.data).tag)
        )
    )
    try:
        with activated_model(offloader, "cuda") as active, torch.inference_mode():
            torch.testing.assert_close(active(x.cuda()).cpu(), expected, rtol=0, atol=0)
    finally:
        handle.remove()
    assert seen_cuda == [(True, 7)]

    shell_res = _TrellisNet(
        out_features=16,
        in_features=32,
        weights=[torch.empty((16, 32), dtype=torch.bfloat16, device="meta")],
    )
    res_offloader = store.bind(shell_res)
    with activated_model(res_offloader, "cuda") as active, torch.inference_mode():
        rebuilt_gpu = cast(_SyntheticQuantizedWeight, active.blocks[0].weight.data)
        assert rebuilt_gpu.tag == 7 and rebuilt_gpu.is_cuda
        torch.testing.assert_close(active(x.cuda()).cpu(), expected, rtol=0, atol=0)

    meta_target = _TrellisNet(
        out_features=16,
        in_features=32,
        weights=[torch.empty((16, 32), dtype=torch.bfloat16, device="meta")],
    )
    meta_offloader = ModelOffloader.from_module(meta_target)
    with activated_model(
        meta_offloader, "cuda", adapters=[val_adapter], adapter_strengths=[1.0]
    ) as active, torch.inference_mode():
        updated_gpu = cast(_SyntheticQuantizedWeight, active.blocks[0].weight.data)
        assert updated_gpu.tag == 13 and updated_gpu.is_cuda
        torch.testing.assert_close(
            active(x.cuda()).cpu(), F.linear(x, w_new.dequantize()), rtol=0, atol=0
        )


class TestCustomQuantizedWeightSubclass:
    @pytest.mark.parametrize("with_extra", [False, True])
    def test_custom_subclass_offload_and_parameter_value(self, with_extra: bool) -> None:
        torch.manual_seed(101)
        qdata = torch.randint(-8, 8, (16, 32), dtype=torch.int8)
        scale = torch.rand((16, 1), dtype=torch.float32) * 0.5 + 0.1
        extra = torch.tensor(0.5, dtype=torch.float32) if with_extra else None
        w = _SyntheticQuantizedWeight(qdata, scale, torch.bfloat16, 7, extra_scale=extra)

        assert not requires_activation(w)
        assert weight_cache_bytes(_capture_quantized(w)) == (
            qdata.nbytes + scale.nbytes + (extra.nbytes if extra is not None else 0)
        )

        w_tag = _SyntheticQuantizedWeight(qdata.clone(), scale.clone(), torch.bfloat16, 9, extra_scale=extra)
        w_with = _SyntheticQuantizedWeight(
            qdata.clone(), scale.clone(), torch.bfloat16, 7, extra_scale=torch.tensor(0.25)
        )
        w_without = _SyntheticQuantizedWeight(qdata.clone(), scale.clone(), torch.bfloat16, 7, extra_scale=None)
        assert tensor_id(w) != tensor_id(w_tag)
        assert target_layout_for_tensor(w) != target_layout_for_tensor(w_tag)
        assert tensor_id(w_with) != tensor_id(w_without)
        assert target_layout_for_tensor(w_with) != target_layout_for_tensor(w_without)

        model = _TrellisNet(out_features=16, in_features=32, weights=[w])
        x = torch.randn(2, 32, dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = model(x)

        store = ModelStore.from_module(model)
        shell_stream = _TrellisNet(
            out_features=16,
            in_features=32,
            weights=[torch.empty((16, 32), dtype=torch.bfloat16, device="meta")],
        )
        offloader = store.bind(shell_stream, config=OffloadConfig(offload_paths=("blocks",)))
        with activated_model(offloader, "cpu") as active, torch.inference_mode():
            rebuilt = cast(_SyntheticQuantizedWeight, active.blocks[0].weight.data)
            assert isinstance(rebuilt, _SyntheticQuantizedWeight) and rebuilt.tag == 7
            assert (rebuilt.extra_scale is not None) is with_extra
            torch.testing.assert_close(active(x), expected, rtol=0, atol=0)

        w_new = _SyntheticQuantizedWeight(
            torch.randint(-8, 8, (16, 32), dtype=torch.int8),
            torch.full((16, 1), 0.25, dtype=torch.float32),
            torch.bfloat16,
            13,
            extra_scale=extra,
        )
        val_adapter = Adapter.from_state_dict({"blocks.0.weight": w_new}, scale_parameter_values=False)
        if torch.cuda.is_available():
            _assert_custom_subclass_cuda_lifecycle(
                store, shell_stream, offloader, val_adapter, w_new, x, expected
            )

        cpu_target = _TrellisNet(
            out_features=16,
            in_features=32,
            weights=[torch.empty((16, 32), dtype=torch.bfloat16, device="meta")],
        )
        merge_adapter(cpu_target, [(val_adapter, 1.0)])
        updated = cast(_SyntheticQuantizedWeight, cpu_target.blocks[0].weight.data)
        assert isinstance(updated, _SyntheticQuantizedWeight) and updated.tag == 13
        with torch.inference_mode():
            torch.testing.assert_close(cpu_target(x), F.linear(x, w_new.dequantize()), rtol=0, atol=0)

    def test_custom_subclass_rejects_merges_sharding_transpose_and_non_contiguous(self) -> None:
        w = _SyntheticQuantizedWeight(
            torch.randint(-4, 5, (16, 32), dtype=torch.int8),
            torch.ones((16, 1), dtype=torch.float32),
            torch.bfloat16,
            3,
        )
        with pytest.raises(NotImplementedError, match="transposed weight"):
            tensor_id(w.t())
        non_contig = _SyntheticQuantizedWeight(
            torch.randint(-4, 5, (16, 64), dtype=torch.int8)[:, ::2],
            torch.ones((16, 1), dtype=torch.float32),
            torch.bfloat16,
            3,
        )
        with pytest.raises(ValueError, match="contiguous"):
            tensor_id(non_contig)

        state = _capture_quantized(w)
        with pytest.raises(NotImplementedError, match="does not implement contiguous row slicing"):
            state.slice_rows(0, 8)

        class MixedNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.plain = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
                self.custom = nn.Linear(32, 16, bias=False, device="meta")
                self.custom.weight = nn.Parameter(w, requires_grad=False)
                self.eval().requires_grad_(False)

        net = MixedNet()
        plain_before = net.plain.weight.detach().clone()
        dense = Adapter({
            "plain.weight": ParameterDelta.from_tensors(dense=torch.randn(16, 32, dtype=torch.bfloat16) * 0.1),
            "custom.weight": ParameterDelta.from_tensors(
                dense=torch.randn(16, 32, dtype=torch.bfloat16) * 0.1
            ),
        })
        lora = Adapter.from_state_dict({
            "plain.lora_A.weight": torch.randn(4, 32, dtype=torch.bfloat16) * 0.1,
            "plain.lora_B.weight": torch.randn(16, 4, dtype=torch.bfloat16) * 0.1,
            "custom.lora_A.weight": torch.randn(4, 32, dtype=torch.bfloat16) * 0.1,
            "custom.lora_B.weight": torch.randn(16, 4, dtype=torch.bfloat16) * 0.1,
        })
        for upd in (dense, lora):
            with pytest.raises(ValueError, match="_SyntheticQuantizedWeight does not support in-place"):
                merge_adapter(net, [(upd, 0.5)])
            torch.testing.assert_close(net.plain.weight, plain_before)

        if torch.cuda.is_available():
            offloader = ModelOffloader.from_module(net)
            for upd in (dense, lora):
                with pytest.raises(ValueError, match="_SyntheticQuantizedWeight does not support in-place"):
                    offloader.activate("cuda", adapters=[upd], adapter_strengths=[0.5])
                assert offloader.active_device is None
                torch.testing.assert_close(net.plain.weight, plain_before)

    def test_optional_slot_tensor_id_isolation_and_subclass_defense_in_depth(self) -> None:
        torch.manual_seed(111)
        base = PiperNVFP4Tensor.from_hp(
            torch.randn(16, 64, dtype=torch.bfloat16), is_swizzled_scales=False
        )
        shared_scalar = torch.tensor(0.5, dtype=torch.float32)
        w1 = PiperNVFP4Tensor(
            base.qdata, base.scale, base.block_size, base.dtype, shared_scalar, None, False, None
        )
        w2 = PiperNVFP4Tensor(
            base.qdata, base.scale, base.block_size, base.dtype, None, shared_scalar, False, None
        )
        assert tensor_id(w1) != tensor_id(w2)
        assert target_layout_for_tensor(w1) != target_layout_for_tensor(w2)

        model = _TrellisNet(out_features=16, in_features=64, weights=[w1, w2])
        store = ModelStore.from_module(model)
        shell = _TrellisNet(
            out_features=16,
            in_features=64,
            weights=[torch.empty((16, 64), dtype=torch.bfloat16, device="meta") for _ in range(2)],
        )
        offloader = store.bind(shell, config=OffloadConfig(offload_paths=("blocks",)))
        with activated_model(offloader, "cpu") as active:
            first = cast(PiperNVFP4Tensor, active.blocks[0].weight.data)
            second = cast(PiperNVFP4Tensor, active.blocks[1].weight.data)
            assert first.per_tensor_scale is not None and first.act_per_tensor_scale is None
            assert second.per_tensor_scale is None and second.act_per_tensor_scale is not None

        class _NoContigCheckWeight(QuantizedWeight):
            tensor_data_names = ["qdata", "scale"]
            tensor_attribute_names = ["dtype"]

            qdata: torch.Tensor
            scale: torch.Tensor

            @staticmethod
            def __new__(cls, qdata: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> _NoContigCheckWeight:
                self = cast(
                    _NoContigCheckWeight,
                    torch.Tensor._make_wrapper_subclass(cls, tuple(qdata.shape), dtype=dtype, device=qdata.device),
                )
                self.qdata = qdata
                self.scale = scale
                self.transposed = False
                return self

            def _validate_storage_for_export(self) -> None:
                pass

        bad_w = _NoContigCheckWeight(
            torch.randint(-4, 5, (8, 16), dtype=torch.int8)[:, ::2],
            torch.ones((8, 1), dtype=torch.float32),
            torch.bfloat16,
        )
        with pytest.raises(ValueError, match="must be contiguous"):
            tensor_id(bad_w)

        synth_w = _SyntheticQuantizedWeight(
            torch.randint(-4, 5, (16, 32), dtype=torch.int8),
            torch.ones((16, 1), dtype=torch.float32),
            torch.bfloat16,
            5,
        )
        scaled_custom = Adapter.from_state_dict({"blocks.0.weight": synth_w}, scale_parameter_values=True)
        meta_custom = _TrellisNet(
            out_features=16,
            in_features=32,
            weights=[torch.empty((16, 32), dtype=torch.bfloat16, device="meta")],
        )
        with pytest.raises(ValueError, match="_SyntheticQuantizedWeight does not support in-place"):
            merge_adapter(meta_custom, [(scaled_custom, 0.5)])
        assert meta_custom.blocks[0].weight.is_meta

    def test_quantized_subclass_merge_rejection_and_single_pass_as_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _NonUpdatableInt8(ConvRotInt8Tensor):
            @property
            def capabilities(self):
                from piper_kernels.weights import WeightCapabilities

                return WeightCapabilities(direct_execution=True)

        class _NonUpdatableNVFP4(PiperNVFP4Tensor):
            @property
            def capabilities(self):
                from piper_kernels.weights import WeightCapabilities

                return WeightCapabilities(direct_execution=True)

        base_int8 = ConvRotInt8Tensor.from_hp(
            torch.randn(16, 64, dtype=torch.bfloat16), group_size=64
        )
        sub_int8 = _NonUpdatableInt8(
            base_int8.qdata, base_int8.scale, base_int8.group_size, base_int8.dtype
        )
        base_nv = PiperNVFP4Tensor.from_hp(
            torch.randn(16, 64, dtype=torch.bfloat16), is_swizzled_scales=False
        )
        sub_nv = _NonUpdatableNVFP4(
            base_nv.qdata,
            base_nv.scale,
            base_nv.block_size,
            base_nv.dtype,
            is_swizzled_scales=False,
        )
        for sub_weight in (sub_int8, sub_nv):
            expected_msg = f"{type(sub_weight).__name__} does not support in-place"
            with pytest.raises(ValueError, match=expected_msg):
                validate_lora_merge(sub_weight)
            with pytest.raises(ValueError, match=expected_msg):
                validate_dense_merge(sub_weight)

        calls = 0
        orig_as_storage = QuantizedWeight.as_storage

        def counted_as_storage(
            self: QuantizedWeight,
        ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            nonlocal calls
            if not self.is_meta:
                calls += 1
            return orig_as_storage(self)

        monkeypatch.setattr(QuantizedWeight, "as_storage", counted_as_storage)
        trellis_w = _make_trellis_weight(32, 128, bpw=3, block_size=16, group_size=64, seed=5)
        for weight in (base_nv, trellis_w):
            for op in (
                tensor_id,
                _capture_quantized,
            ):
                calls = 0
                op(weight)
                assert calls == 1
