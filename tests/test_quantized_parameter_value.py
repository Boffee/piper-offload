"""Cross-format tests for quantized adapter weights on meta targets."""

import pytest
import torch
from torch import nn

from piper_offload import (
    Adapter,
    ModelOffloader,
    QuantizedCheckpointTensor,
)
from piper_offload._host_weights import (
    compute_dtype,
    logical_shape,
    merge_capabilities,
    merge_dense_,
    param_representation,
)
from tests.conftest import activated_model


def _to_dense(tensor: torch.Tensor) -> torch.Tensor:
    dequantize = getattr(tensor, "dequantize", None)
    return dequantize() if callable(dequantize) else tensor.clone()


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_QUANT_KINDS = (
    "piper-nvfp4",
    "piper-convrot-int8",
    "piper-convrot-nvfp4",
)


def _make_quantized(kind: str) -> torch.Tensor:
    """Build one physical representation supported by dense merge."""
    if kind == "piper-nvfp4":
        from tests.test_piper_nvfp4_adapter import _make_piper_nvfp4

        return _make_piper_nvfp4()[0]
    if kind == "piper-convrot-int8":
        from tests.test_piper_convrot_int8_adapter import _make_convrot

        return _make_convrot()
    if kind == "piper-convrot-nvfp4":
        from tests.test_piper_convrot_nvfp4_adapter import _make_convrot_nvfp4

        return _make_convrot_nvfp4()[0]
    raise AssertionError(f"unknown quant kind {kind!r}")


@CUDA
@pytest.mark.parametrize("kind", _QUANT_KINDS)
@pytest.mark.parametrize("strength", [1.0, 0.5], ids=["exact", "scaled"])
def test_quantized_adapter_weight_populates_and_scales_meta_target(
    kind: str,
    strength: float,
) -> None:
    source = _make_quantized(kind)
    assert merge_capabilities(source).add
    dense_source = _to_dense(source).cpu()

    adapter = Adapter.from_state_dict({"weight": source})
    delta = adapter.targets["weight"]
    assert delta.dense is not None
    model = nn.Module()
    model.weight = nn.Parameter(
        torch.empty(logical_shape(delta.dense), device="meta"),
        requires_grad=False,
    )
    offloader = ModelOffloader.from_module(model)

    with activated_model(
        offloader,
        "cuda",
        adapters=[adapter],
        adapter_strengths=[strength],
        stochastic_rounding=False,
    ):
        target = param_representation(model.weight)
        assert type(target) is type(source)
        dense_target = _to_dense(target).cpu()

    assert model.weight.is_meta
    assert tuple(dense_target.shape) == logical_shape(delta.dense)
    assert bool(torch.isfinite(dense_target).all())
    if strength == 1.0:
        torch.testing.assert_close(dense_target, dense_source)
    else:
        scaled_error = (dense_target - dense_source * strength).abs().mean()
        unchanged_error = (dense_target - dense_source).abs().mean()
        assert scaled_error < unchanged_error


def test_quantized_adapter_entry_dtype_cannot_be_recast() -> None:
    source = _make_quantized("piper-convrot-int8")
    adapter = Adapter.from_state_dict({"weight": source}, dtype=source.dtype)
    captured = adapter.targets["weight"]
    assert captured.dense is not None
    assert compute_dtype(captured.dense) is source.dtype
    with pytest.raises(ValueError, match="cannot cast"):
        Adapter.from_state_dict({"weight": source}, dtype=torch.float16)


@pytest.mark.parametrize("kind", ["piper-nvfp4", "piper-convrot-int8", "piper-convrot-nvfp4"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_scaled_native_dense_merge_preserves_storage_calibration_and_seed(kind, device):
    source = _make_quantized(kind).to(device)
    source.act_per_tensor_scale = torch.tensor(0.75, device=device)
    before = _to_dense(source).float()
    update = torch.linspace(-2, 2, before.numel(), device=device).reshape(before.shape)
    update = update.to(compute_dtype(source))
    expected = before * -0.5 + update.float() * 0.25
    encodings = []
    for _ in range(2):
        target = source.clone()
        names = ["qdata", "scale", "act_per_tensor_scale"]
        if hasattr(target, "per_tensor_scale") and target.per_tensor_scale is not None:
            names.append("per_tensor_scale")
        pointers = [getattr(target, name).data_ptr() for name in names]
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
        merge_dense_(target, update, 0.25, beta=-0.5, rounding_seed=2**64 - 1)
        assert torch.equal(torch.get_rng_state(), rng)
        if cuda_rng is not None:
            assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
        assert pointers == [getattr(target, name).data_ptr() for name in names]
        torch.testing.assert_close(target.act_per_tensor_scale, source.act_per_tensor_scale)
        actual = _to_dense(target).float()
        # NVFP4's coarse code grid allows larger error than INT8.
        tolerance = 0.03 if kind == "piper-convrot-int8" else 0.2
        assert (actual - expected).abs().mean() < expected.abs().mean() * tolerance
        encodings.append([getattr(target, name).clone() for name in names])
    for first, replay in zip(*encodings, strict=True):
        assert torch.equal(first.reshape(-1).view(torch.uint8), replay.reshape(-1).view(torch.uint8))
    torch.testing.assert_close(_to_dense(source).float(), before)


def test_adapter_propagates_transposed_quantized_not_implemented_and_rejects_unknown_subclass() -> None:
    convrot = _make_quantized("piper-convrot-int8")
    with pytest.raises(NotImplementedError):
        Adapter.from_state_dict({"weight": convrot.t()})

    class _UnknownTensor(torch.Tensor):
        pass

    unknown = torch.Tensor._make_subclass(_UnknownTensor, torch.ones(4), False)
    with pytest.raises(ValueError, match="unsupported"):
        Adapter.from_state_dict({"weight": unknown})


def test_adapter_normalizes_noncontiguous_and_pinned_inputs_to_pageable_host() -> None:
    noncontig_a = torch.randn(8, 4).t()
    contig_b = torch.randn(6, 4)
    adapter = Adapter.from_state_dict(
        {
            "x.lora_A.weight": noncontig_a,
            "x.lora_B.weight": contig_b,
            "y.weight": noncontig_a,
        }
    )
    dx = adapter.targets["x.weight"]
    dy = adapter.targets["y.weight"]
    assert isinstance(dx.lora_a, torch.Tensor) and dx.lora_a.is_contiguous()
    assert isinstance(dy.dense, torch.Tensor) and dy.dense.is_contiguous()

    if torch.cuda.is_available():
        pinned_a = torch.randn(4, 8).pin_memory()
        pinned_b = torch.randn(6, 4).pin_memory()
        convrot = _make_quantized("piper-convrot-int8")
        tensors, metadata = convrot.as_storage()
        pinned_slots = {k: v.pin_memory() for k, v in tensors.items()}
        pinned_qct = QuantizedCheckpointTensor(
            type(convrot), pinned_slots, metadata, logical_shape=tuple(convrot.shape)
        )
        from_pinned = Adapter.from_state_dict(
            {
                "x.lora_A.weight": pinned_a,
                "x.lora_B.weight": pinned_b,
                "y.weight": pinned_a,
                "z.weight": pinned_qct,
            }
        )
        px = from_pinned.targets["x.weight"]
        py = from_pinned.targets["y.weight"]
        pz = from_pinned.targets["z.weight"]
        assert isinstance(px.lora_a, torch.Tensor) and not px.lora_a.is_pinned()
        assert isinstance(py.dense, torch.Tensor) and not py.dense.is_pinned()
        assert isinstance(pz.dense, QuantizedCheckpointTensor)
        assert all(
            isinstance(s, torch.Tensor) and not s.is_pinned()
            for s in pz.dense.storage.values()
        )
