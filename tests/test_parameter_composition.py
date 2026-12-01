"""Adapter composition, per-path strengths, and meta-from-zeros materialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight, WeightCapabilities
from torch import nn

import piper_offload._merge as merge_mod
from piper_offload import (
    Adapter,
    AdapterSpec,
    BlockCompileConfig,
    FileBackedTensor,
    LazyStateDict,
    ModelCache,
    ModelOffloader,
    ModelSpec,
    OffloadConfig,
    derive_seed,
    host_pin_manager,
)
from piper_offload._host_weights import (
    ZeroWeight,
    make_cpu_param,
    param_representation,
)
from piper_offload._merge import MergeOp, plan_activation_overrides
from tests._block_compile_helpers import _BlockModel
from tests.conftest import activated_model
from tests.test_checkpoint import _write as _write_safetensors
from tests.test_quantized_parameter_value import _make_quantized

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def forbid_dense_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_dense_merge(*args: object, **kwargs: object) -> None:
        pytest.fail("invoked a dense merge for a request that needs none")

    monkeypatch.setattr(merge_mod, "merge_dense_", unexpected_dense_merge)


# ---------------------------------------------------------------------------
# Composition & meta materialization from logical zeros
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("kind", ["lora", "dense", "mixed"])
@pytest.mark.parametrize("shape", [(2, 3), (4, 2, 3)])
def test_composition_on_meta_from_zeros_preserves_aliases_and_ownership(
    kind: str,
    shape: tuple[int, ...],
) -> None:
    source = torch.arange(6, dtype=torch.float64).reshape(2, 3).expand(shape).clone()
    original = source.clone()
    a = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.0, 1.0]], dtype=torch.float64)
    b = torch.tensor([[1.0, 0.0], [2.0, -1.0]], dtype=torch.float64)
    dense = torch.full((2, 3), 0.75, dtype=torch.float64)
    extra = torch.full((2, 3), 0.125, dtype=torch.float64)

    first = Adapter.from_state_dict({"p.weight": source})
    delta_sd: dict[str, torch.Tensor] = {}
    if kind != "dense":
        delta_sd["p.lora_A.weight"] = a
        delta_sd["p.lora_B.weight"] = b
        delta_sd["p.alpha"] = torch.tensor(3.0, dtype=torch.float64)
    if kind != "lora":
        delta_sd["p.weight"] = dense
    delta = Adapter.from_state_dict(delta_sd)
    other = Adapter.from_state_dict({"p.weight": extra})

    requests: list[tuple[Adapter, float]] = [
        (first, -0.5),
        (delta, 0.25),
        (other, -1.5),
        (other, 0.5),
        (first, 0.0),
    ]
    expected = original * -0.5 - extra
    if kind != "dense":
        expected = expected + 0.25 * (3.0 / 2.0) * (b @ a)
    if kind != "lora":
        expected = expected + 0.25 * dense

    for ordered in (requests, list(reversed(requests))):
        model = nn.Module()
        model.p = nn.Module()
        model.p.weight = nn.Parameter(
            torch.empty(shape, dtype=torch.float64, device="meta"),
            requires_grad=False,
        )
        model.alias = model.p.weight
        offloader = ModelOffloader.from_module(model)
        with activated_model(
            offloader,
            "cuda",
            adapters=[ad for ad, _ in ordered],
            adapter_strengths=[s for _, s in ordered],
            stochastic_rounding=False,
        ):
            assert model.p.weight is model.alias
            assert model.p.weight.dtype == torch.float64
            assert not model.p.weight.requires_grad
            torch.testing.assert_close(model.p.weight.cpu(), expected)
        assert model.p.weight.is_meta and model.alias.is_meta
        torch.testing.assert_close(source, original)


@CUDA
@pytest.mark.parametrize("shape", [(4, 6), (3, 4, 6)])
@pytest.mark.parametrize("rank", [2, 0])
@pytest.mark.usefixtures("forbid_dense_merge")
def test_lora_only_materializes_meta_target_including_recycled_nan_slots(
    shape: tuple[int, ...],
    rank: int,
) -> None:
    rows, cols = shape[-2], shape[-1]
    a = torch.randn(rank, cols, dtype=torch.float32)
    b = torch.randn(rows, rank, dtype=torch.float32)
    lora = Adapter.from_state_dict({"p.lora_A.weight": a, "p.lora_B.weight": b})
    expected = (
        torch.zeros(shape, dtype=torch.float32)
        if rank == 0
        else torch.broadcast_to(0.5 * (b @ a), shape)
    )

    model = nn.Module()
    model.p = nn.Module()
    model.p.weight = nn.Parameter(torch.empty(shape, dtype=torch.float32, device="meta"), requires_grad=False)
    offloader = ModelOffloader.from_module(model)

    # First verify activation through ModelOffloader.
    with activated_model(offloader, "cuda", adapters=[lora], adapter_strengths=[0.5]):
        assert not model.p.weight.is_meta
        torch.testing.assert_close(model.p.weight.cpu(), expected)
    assert model.p.weight.is_meta

    # Also verify MergeOp directly against a NaN-filled recycled GPU target slot.
    nan_param = nn.Parameter(torch.full(shape, float("nan"), device="cuda"), requires_grad=False)
    op = MergeOp(loras=[(a, b, 0.5)], beta=0.0)
    op.validate(ZeroWeight(shape, torch.float32))
    op.apply_parameter(nan_param)
    assert not torch.isnan(nan_param).any()
    torch.testing.assert_close(nan_param.cpu(), expected)


@CUDA
def test_single_full_shape_dense_at_unit_strength_uses_direct_transfer_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_apply(*args: object, **kwargs: object) -> None:
        pytest.fail("fast path should transfer directly without MergeOp")

    monkeypatch.setattr(MergeOp, "apply_parameter", fail_apply)

    source = torch.randn(4, 6, dtype=torch.bfloat16)
    adapter = Adapter.from_state_dict({"weight": source})
    model = nn.Linear(6, 4, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)
    offloader = ModelOffloader.from_module(model)

    with activated_model(offloader, "cuda", adapters=[adapter], adapter_strengths=[1.0]):
        torch.testing.assert_close(model.weight.cpu(), source, rtol=0, atol=0)
    assert model.weight.is_meta


@CUDA
def test_dense_delta_casts_dtype_to_meta_slot_dtype() -> None:
    source = torch.randn(4, 6, dtype=torch.float32)
    adapter = Adapter.from_state_dict({"weight": source})
    model = nn.Linear(6, 4, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)
    offloader = ModelOffloader.from_module(model)

    with activated_model(offloader, "cuda", adapters=[adapter], adapter_strengths=[1.0]):
        assert model.weight.dtype is torch.bfloat16
        torch.testing.assert_close(model.weight.cpu(), source.to(torch.bfloat16), rtol=0, atol=0)
    assert model.weight.is_meta


# ---------------------------------------------------------------------------
# Per-path strengths
# ---------------------------------------------------------------------------


@CUDA
def test_per_path_strength_prefix_matching_zero_masking_and_snapshot() -> None:
    class _MultiBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(11)])
            self.extra_head = nn.Linear(4, 4, bias=False, device="meta")
            self.requires_grad_(False)

    model = _MultiBlock()
    base_b1 = model.blocks[1].weight.detach().clone()
    base_b10 = model.blocks[10].weight.detach().clone()
    base_b0 = model.blocks[0].weight.detach().clone()
    delta_mat = torch.ones(4, 4)
    head_mat = torch.eye(4) * 2.0

    adapter = Adapter.from_state_dict({
        "blocks.0.weight": delta_mat,
        "blocks.1.weight": delta_mat,
        "blocks.10.weight": delta_mat,
        "extra_head.weight": head_mat,
        "unmatched_strict.weight": delta_mat,  # masked to 0.0 below -> allowed even when strict
    })
    offloader = ModelOffloader.from_module(model)

    # Override mode: "" default 0.25, blocks.1=0.5 (must NOT match blocks.10!),
    # extra_head=1.0, unmatched_strict=0.0.
    strength_map = {
        "": 0.25,
        "blocks.1": 0.5,
        "extra_head": 1.0,
        "unmatched_strict": 0.0,
    }
    with activated_model(offloader, "cuda", adapters=[adapter], adapter_strengths=[strength_map]):
        # Mutating caller dict after activation starts must not affect anything.
        strength_map["blocks.0"] = 99.0
        torch.testing.assert_close(model.blocks[0].weight.cpu(), base_b0 + 0.25 * delta_mat)
        torch.testing.assert_close(model.blocks[1].weight.cpu(), base_b1 + 0.5 * delta_mat)
        torch.testing.assert_close(model.blocks[10].weight.cpu(), base_b10 + 0.25 * delta_mat)
        torch.testing.assert_close(model.extra_head.weight.cpu(), head_mat)
    assert model.extra_head.weight.is_meta

    # Allowlist mode (no "" key -> unmatched paths default to 0.0, leaving extra_head meta).
    with activated_model(
        offloader,
        "cuda",
        adapters=[adapter],
        adapter_strengths=[{"blocks.1.weight": -0.5}],
    ):
        torch.testing.assert_close(model.blocks[0].weight.cpu(), base_b0)
        torch.testing.assert_close(model.blocks[1].weight.cpu(), base_b1 - 0.5 * delta_mat)
        torch.testing.assert_close(model.blocks[10].weight.cpu(), base_b10)
        assert model.extra_head.weight.is_meta


@CUDA
def test_per_path_all_zero_mapping_skips_adapter_build_in_model_cache() -> None:
    built = 0

    def fail_if_built() -> dict[str, torch.Tensor]:
        nonlocal built
        built += 1
        return {"weight": torch.ones(4, 4)}

    cache = ModelCache()
    model_spec = ModelSpec(
        key="m",
        factory=lambda: nn.Linear(4, 4, bias=False).eval().requires_grad_(False),
    )
    adapter_spec = AdapterSpec(key="a", factory=fail_if_built)
    try:
        for strength in (0.0, {}, {"blocks.0": 0.0, "": 0.0}):
            with cache.use(
                model_spec,
                device="cuda",
                adapter_specs=[adapter_spec],
                adapter_strengths=[strength],
            ):
                pass
        assert built == 0
    finally:
        cache.clear()


def test_per_path_strength_validation_rejects_bad_keys_and_values() -> None:
    from piper_offload.adapter import normalize_adapter_strength, resolve_adapter_strengths

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            normalize_adapter_strength(bad_val)
        with pytest.raises(ValueError, match="finite"):
            normalize_adapter_strength({"blocks.0": bad_val})
    for bad_type in (True, False, "0.5"):
        with pytest.raises(TypeError, match="real number"):
            normalize_adapter_strength(bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="real number"):
            normalize_adapter_strength({"blocks.0": bad_type})  # type: ignore[dict-item]
    for bad_path in (".blocks", "blocks.", "blocks..0", " blocks"):
        with pytest.raises(ValueError, match="dotted attribute paths"):
            normalize_adapter_strength({bad_path: 0.5})
    with pytest.raises(TypeError, match="str"):
        normalize_adapter_strength({123: 0.5})  # type: ignore[dict-item]
    # Even when paired with zeros, an invalid mapping entry still fails.
    with pytest.raises(ValueError, match="finite"):
        resolve_adapter_strengths(["a", "b"], [0.0, {"blocks.0": float("nan")}])


# ---------------------------------------------------------------------------
# Quantized adapter weights on meta targets & preflight guards
# ---------------------------------------------------------------------------


def test_adapter_rejects_trainable_and_tied_targets() -> None:
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(2, 3), requires_grad=False)
    model.alias = nn.Parameter(model.weight.detach(), requires_grad=False)
    offloader = ModelOffloader.from_module(model)
    adapter = Adapter.from_state_dict({"weight": torch.ones(2, 3), "alias": torch.ones(2, 3)})
    with pytest.raises(ValueError, match="Tied parameter aliases"):
        plan_activation_overrides([(adapter, 1.0)], offloader._partition.host_params())

    with pytest.raises(ValueError, match="requires_grad=False"):
        Adapter.from_state_dict({"weight": torch.ones(2, 3, requires_grad=True)})
    with pytest.raises(ValueError, match="requires_grad=False"):
        Adapter.from_state_dict({"weight": nn.Parameter(torch.ones(2, 3), requires_grad=True)})
    with pytest.raises(ValueError, match="requires_grad=False"):
        Adapter.from_state_dict({
            "p.lora_A.weight": torch.ones(1, 3, requires_grad=True),
            "p.lora_B.weight": torch.ones(2, 1),
        })
    with pytest.raises(ValueError, match="requires_grad=False"):
        Adapter.from_state_dict({
            "p.lora_A.weight": torch.ones(1, 3),
            "p.lora_B.weight": torch.ones(2, 1, requires_grad=True),
        })


@CUDA
@pytest.mark.parametrize("kind", ["piper-nvfp4", "piper-convrot-int8", "piper-convrot-nvfp4"])
@pytest.mark.parametrize("value_scale", [1.0, -0.5])
def test_quantized_composition_encodes_once(
    kind: str,
    value_scale: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _make_quantized(kind)
    base = source.dequantize().cpu().clone()
    rows, cols = base.shape
    a = torch.full((1, cols), 0.5, dtype=base.dtype)
    b = torch.full((rows, 1), 0.25, dtype=base.dtype)
    dense = torch.full((rows, cols), 0.125, dtype=base.dtype)
    value = Adapter.from_state_dict({"p.weight": source})
    delta = Adapter.from_state_dict({
        "p.lora_A.weight": a,
        "p.lora_B.weight": b,
        "p.weight": dense,
    })
    original_merge = merge_mod.merge_dense_
    calls: list[int | None] = []

    def merge_once(target, update, alpha, *, beta=1.0, rounding_seed=None):
        calls.append(rounding_seed)
        original_merge(target, update, alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(merge_mod, "merge_dense_", merge_once)
    model = nn.Module()
    model.p = nn.Module()
    model.p.weight = nn.Parameter(torch.empty(rows, cols, device="meta"), requires_grad=False)
    offloader = ModelOffloader.from_module(model)
    with activated_model(
        offloader,
        "cuda",
        adapters=[delta, value],
        adapter_strengths=[0.5, value_scale],
        stochastic_rounding=False,
    ):
        actual = param_representation(model.p.weight).dequantize().cpu()
        expected = base.float() * value_scale + 0.5 * (b.float() @ a.float() + dense.float())
        if kind == "piper-convrot-int8":
            rtol, atol = 0.05, max(base.abs().max().item() * 0.02, 0.02)
        else:
            rtol, atol = 0.15, max(base.abs().max().item() * 0.2, 0.2)
        torch.testing.assert_close(actual.float(), expected, rtol=rtol, atol=atol)
    assert calls == [None]
    torch.testing.assert_close(source.dequantize().cpu(), base)


@CUDA
@pytest.mark.parametrize("kind", ["piper-nvfp4", "piper-convrot-int8", "piper-convrot-nvfp4"])
@pytest.mark.usefixtures("forbid_dense_merge")
def test_scaled_quantized_weight_with_loras_uses_one_native_merge(
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _make_quantized(kind)
    base = source.dequantize().float().clone()
    rows, cols = base.shape
    value = Adapter.from_state_dict({"p.weight": source})
    delta = Adapter.from_state_dict({
        "p.lora_A.weight": torch.full((1, cols), 0.5, dtype=torch.bfloat16),
        "p.lora_B.weight": torch.full((rows, 1), 0.25, dtype=torch.bfloat16),
    })
    original_merge = merge_mod.merge_lora_
    calls: list[tuple[tuple[int, ...], tuple[int, ...], float, float]] = []

    def record_merge(target, b, a, alpha, *, beta=1.0, rounding_seed=None):
        pointers = (target.qdata.data_ptr(), target.scale.data_ptr())
        calls.append((tuple(b.shape), tuple(a.shape), alpha, beta))
        original_merge(target, b, a, alpha=alpha, beta=beta, rounding_seed=rounding_seed)
        assert pointers == (target.qdata.data_ptr(), target.scale.data_ptr())

    monkeypatch.setattr(merge_mod, "merge_lora_", record_merge)
    model = nn.Module()
    model.p = nn.Linear(cols, rows, bias=False, device="meta").requires_grad_(False)
    offloader = ModelOffloader.from_module(model)
    with activated_model(
        offloader,
        "cuda",
        adapters=[value, delta, delta],
        adapter_strengths=[-0.5, 0.25, -0.125],
        stochastic_rounding=False,
    ):
        actual = param_representation(model.p.weight).dequantize().cpu().float()
        expected = base * -0.5 + (0.25 - 0.125) * 0.25 * 0.5
        tolerance = 0.03 if kind == "piper-convrot-int8" else 0.2
        assert (actual - expected).abs().mean() < expected.abs().mean() * tolerance
    assert calls == [((rows, 2), (2, cols), 1.0, -0.5)]
    torch.testing.assert_close(source.dequantize().float(), base)


@CUDA
@pytest.mark.parametrize(
    ("vram_budget_bytes", "compiled"),
    [
        (1024 * 1024 * 1024, False),
        (None, False),
        (None, True),
    ],
)
def test_composed_deltas_on_meta_reload_across_block_uses(
    vram_budget_bytes: int | None,
    compiled: bool,
) -> None:
    class Block(nn.Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(F.linear(x, self.weight))

    with torch.device("meta"):
        model = _BlockModel(blocks=[Block(4, 4, bias=False) for _ in range(2)])
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            vram_budget_bytes=vram_budget_bytes,
            block_compile=BlockCompileConfig(fullgraph=True, dynamic=False) if compiled else None,
        ),
    )
    values = {f"blocks.{i}.weight": torch.eye(4) * (i + 1) for i in range(2)}
    base_ad = Adapter.from_state_dict(values)
    lora_ad = Adapter.from_state_dict(
        {
            k: v
            for i in range(2)
            for k, v in (
                (f"blocks.{i}.lora_A.weight", torch.ones(1, 4)),
                (f"blocks.{i}.lora_B.weight", torch.ones(4, 1)),
            )
        },
        allow_partial_targets=True,
    )
    with torch.inference_mode():
        x = torch.ones(2, 4, device="cuda")
    for strength in (0.25, -0.5, 0.0):
        expected = x.cpu()
        for i in range(2):
            expected = F.relu(F.linear(expected, torch.eye(4) * (i + 1) * 0.5 + strength))
        with activated_model(
            offloader, "cuda", adapters=[base_ad, lora_ad], adapter_strengths=[0.5, strength],
        ), torch.inference_mode():
            for _ in range(2):
                torch.testing.assert_close(model(x).cpu(), expected)
        assert all(param.is_meta for param in model.parameters())
    with activated_model(offloader, "cuda"):
        assert all(param.is_meta for param in model.parameters())


def _external_tensor(tensor: torch.Tensor) -> torch.Tensor:
    contig = tensor.contiguous()
    buf = bytearray(memoryview(bytearray(contig.untyped_storage()))[: contig.nbytes])
    return torch.frombuffer(buf, dtype=contig.dtype).reshape(contig.shape)


@CUDA
def test_cache_composition_preserves_non_resizable_storage_through_switching_and_exception() -> None:
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).expand(4, 2, 3).clone()
    physical = torch.ones(2, 3)
    ext_weight = _external_tensor(source)
    ext_physical = _external_tensor(physical)
    a = _external_tensor(torch.ones(1, 3))
    b = _external_tensor(torch.ones(2, 1))
    assert not ext_weight.untyped_storage().resizable()
    delta_spec = AdapterSpec(
        key="delta",
        factory=lambda: {
            "head.lora_A.weight": a,
            "head.lora_B.weight": b,
            "optional.lora_A.weight": a,
            "optional.lora_B.weight": b,
        },
        allow_partial_targets=True,
    )
    value_spec = AdapterSpec(key="value", factory=lambda: {"optional.weight": ext_weight})

    def make_head() -> nn.Module:
        model = nn.Module()
        model.head = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
        model.head.weight = nn.Parameter(ext_physical, requires_grad=False)
        model.optional = nn.Module()
        model.optional.weight = nn.Parameter(torch.empty(4, 2, 3, device="meta"), requires_grad=False)
        return model

    spec = ModelSpec(key="model", factory=make_head)
    cache = ModelCache()
    try:
        model_id = None
        for strength, value_strength in ((0.25, 0.5), (0.25, 0.0), (-0.5, 0.5), (0.0, 0.5)):
            # Mask optional when value_strength == 0 so optional stays meta.
            delta_strength: float | dict[str, float] = (
                strength if value_strength else {"": strength, "optional": 0.0}
            )
            with cache.use(
                spec,
                device="cuda",
                adapter_specs=[delta_spec, value_spec],
                adapter_strengths=[delta_strength, value_strength],
            ) as model:
                if model_id is None:
                    model_id = id(model)
                assert id(model) == model_id
                torch.testing.assert_close(model.head.weight.cpu(), physical + strength)
                if value_strength:
                    torch.testing.assert_close(
                        model.optional.weight.cpu(), source * value_strength + strength
                    )
                else:
                    assert model.optional.weight.is_meta
            assert model.optional.weight.is_meta
            torch.testing.assert_close(model.head.weight, physical)
            assert model.head.weight.data_ptr() == ext_physical.data_ptr()

        # Without masking, delta_spec alone materializes optional from zeros.
        with cache.use(spec, device="cuda", adapter_specs=[delta_spec]) as model:
            torch.testing.assert_close(model.head.weight.cpu(), physical + 1.0)
            torch.testing.assert_close(model.optional.weight.cpu(), torch.ones(4, 2, 3))

        with pytest.raises(RuntimeError, match="caller failed"):
            with cache.use(spec, device="cuda", adapter_specs=[value_spec, delta_spec]) as model:
                raise RuntimeError("caller failed")
        assert model.optional.weight.is_meta
        with cache.use(spec, device="cuda") as model:
            assert model.optional.weight.is_meta
            torch.testing.assert_close(model.head.weight.cpu(), physical)
        with cache.lease(value_spec) as captured:
            dense = captured.targets["optional.weight"].dense
            assert dense is not None
            assert make_cpu_param(dense).data_ptr() == ext_weight.data_ptr()
    finally:
        cache.clear()
    for actual, expected in (
        (ext_weight, source),
        (ext_physical, physical),
        (a, torch.ones(1, 3)),
        (b, torch.ones(2, 1)),
    ):
        torch.testing.assert_close(actual, expected)


@CUDA
def test_copy_only_quantized_weight_allows_exact_copy_and_rejects_arithmetic() -> None:
    class _CopyOnlyWeight(QuantizedWeight):
        capabilities: ClassVar[WeightCapabilities] = WeightCapabilities(
            direct_execution=True,
            add_update=False,
            addmm_update=False,
        )
        qdata: torch.Tensor
        scale: torch.Tensor

        @staticmethod
        def __new__(cls, qdata: torch.Tensor, scale: torch.Tensor) -> _CopyOnlyWeight:
            out = torch.Tensor._make_wrapper_subclass(  # type: ignore[attr-defined]
                cls,
                qdata.shape,
                dtype=torch.bfloat16,
                device=qdata.device,
                requires_grad=False,
            )
            out.qdata = qdata
            out.scale = scale
            return out

        def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            return {"qdata": self.qdata, "scale": self.scale}, {}

        @classmethod
        def from_storage(
            cls,
            tensors: dict[str, torch.Tensor],
            metadata: dict[str, Any],
        ) -> _CopyOnlyWeight:
            del metadata
            return cls(tensors["qdata"], tensors["scale"])

        @classmethod
        def __torch_dispatch__(cls, func, _types, args=(), _kwargs=None):
            if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
                src = args[0]
                return cls(src.qdata, src.scale)
            return NotImplemented

    rows, cols = 8, 16
    source = _CopyOnlyWeight(
        torch.randint(0, 127, (rows, cols), dtype=torch.uint8),
        torch.ones((rows, 1), dtype=torch.bfloat16),
    )
    value = Adapter.from_state_dict({"p.weight": source})
    delta = Adapter.from_state_dict(
        {
            "physical": torch.ones(1),
            "p.lora_A.weight": torch.ones(1, cols),
            "p.lora_B.weight": torch.ones(rows, 1),
        },
        allow_partial_targets=True,
    )
    model = nn.Module()
    model.physical = nn.Parameter(torch.zeros(1), requires_grad=False)
    model.p = nn.Module()
    model.p.weight = nn.Parameter(torch.empty(rows, cols, device="meta"), requires_grad=False)
    offloader = ModelOffloader.from_module(model)

    with pytest.raises(ValueError, match="_CopyOnlyWeight"):
        offloader.activate("cuda", adapters=[delta, value], adapter_strengths=[1.0, 1.0])
    assert offloader.active_device is None
    assert model.p.weight.is_meta
    torch.testing.assert_close(model.physical, torch.zeros(1))

    # Exact unit copy still succeeds.
    with activated_model(offloader, "cuda", adapters=[value], adapter_strengths=[1.0]):
        assert torch.equal(model.p.weight.data.qdata.cpu(), source.qdata.cpu())
        assert torch.equal(model.p.weight.data.scale.cpu(), source.scale.cpu())


@CUDA
def test_composition_failure_releases_activation_and_preserves_rounding_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = torch.ones(2, 3)
    value = Adapter.from_state_dict({"weight": source})
    delta = Adapter.from_state_dict({"weight": torch.full((2, 3), 0.25)})
    offloader = ModelOffloader.from_module(
        nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False),
    )
    original_apply = MergeOp.apply_parameter
    leases_before = host_pin_manager.stats.active_leases

    def fail_after_apply(self: MergeOp, param: nn.Parameter) -> None:
        original_apply(self, param)
        raise RuntimeError("merge failed")

    with monkeypatch.context() as patch:
        patch.setattr(MergeOp, "apply_parameter", fail_after_apply)
        with pytest.raises(RuntimeError, match="merge failed"):
            offloader.activate("cuda", adapters=[value, delta], adapter_strengths=[0.5, 1.0])
    assert offloader.active_device is None
    assert offloader.value.weight.is_meta
    assert host_pin_manager.stats.active_leases == leases_before

    rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state()
    with activated_model(
        offloader, "cuda", adapters=[value, delta], adapter_strengths=[0.5, 1.0],
    ):
        torch.testing.assert_close(offloader.value.weight.cpu(), torch.full((2, 3), 0.75))
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng_before)
    assert host_pin_manager.stats.active_leases == leases_before
    torch.testing.assert_close(source, torch.ones(2, 3))


@CUDA
def test_scaled_quantized_lora_composition_avoids_intermediate_overflow() -> None:
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    source = ConvRotInt8Tensor.from_hp(
        torch.full((17, 128), 40000.0, dtype=torch.float16), group_size=64
    )
    base = source.dequantize()
    a = torch.full((1, 128), -40000.0, dtype=torch.float16)
    b = torch.ones((17, 1), dtype=torch.float16)
    assert torch.isinf(base * 2.0).all()
    expected = (base.double() * 2.0 + b.double() @ a.double()).to(base.dtype)
    assert torch.isfinite(expected).all()
    reference = ConvRotInt8Tensor.from_hp(expected, group_size=64).dequantize()
    value = Adapter.from_state_dict({"p.weight": source})
    lora = Adapter.from_state_dict({"p.lora_A.weight": a, "p.lora_B.weight": b})
    model = nn.Module()
    model.p = nn.Linear(128, 17, bias=False, device="meta").requires_grad_(False)
    offloader = ModelOffloader.from_module(model)

    with activated_model(
        offloader,
        "cuda",
        adapters=[value, lora],
        adapter_strengths=[2.0, 1.0],
        stochastic_rounding=False,
    ):
        actual = param_representation(model.p.weight).dequantize().cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=2.0)
    torch.testing.assert_close(source.dequantize(), base, rtol=0, atol=0)


def test_quantized_adapter_weight_rejected_on_physical_ram_and_duplicate_quantized() -> None:
    from tests.test_piper_convrot_int8_adapter import _make_convrot

    ram_w = _make_convrot(rows=8, cols=64, device="cpu")
    model = nn.Linear(64, 8, bias=False).requires_grad_(False)
    model.weight = nn.Parameter(ram_w, requires_grad=False)
    offloader = ModelOffloader.from_module(model)
    q_adapter = Adapter.from_state_dict({"weight": _make_convrot(rows=8, cols=64)})

    # Quantized adapter weight cannot overwrite a physical quantized base weight.
    with pytest.raises(ValueError, match="can only populate a plain floating-point meta target"):
        plan_activation_overrides([(q_adapter, 1.0)], offloader._partition.host_params())

    # Two active quantized weights on the same meta slot are rejected.
    meta_hosts = {"weight": torch.empty((8, 64), dtype=torch.bfloat16, device="meta")}
    with pytest.raises(ValueError, match="multiple active quantized weights"):
        plan_activation_overrides([(q_adapter, 1.0), (q_adapter, 0.5)], meta_hosts)

    # Shape mismatch on meta slot is rejected.
    wrong_shape_hosts = {"weight": torch.empty((16, 64), dtype=torch.bfloat16, device="meta")}
    with pytest.raises(ValueError, match="shape mismatch"):
        plan_activation_overrides([(q_adapter, 1.0)], wrong_shape_hosts)


def test_merge_op_tracks_seeds_and_resets_after_failed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = torch.full((2, 3), 4.0, dtype=torch.float16)
    op = MergeOp(denses=[(source, -1.0)], beta=0.0, stochastic_rounding=True, target_key="weight")
    assert not op.is_lora_only
    with pytest.raises(RuntimeError, match="validated before application"):
        op.apply_parameter(nn.Parameter(source.clone(), requires_grad=False))

    op.validate(ZeroWeight((2, 3), torch.float16))
    seeds: list[int | None] = []
    original_merge = merge_mod.merge_dense_

    def record_merge(target, update, alpha, *, beta=1.0, rounding_seed=None):
        seeds.append(rounding_seed)
        original_merge(target, update, alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(merge_mod, "merge_dense_", record_merge)
    # Broadcast target forces the general merge_dense_ path.
    op_bcast = MergeOp(
        denses=[(torch.full((1, 3), 4.0, dtype=torch.float16), -1.0)],
        beta=0.0,
        stochastic_rounding=True,
        target_key="weight",
    )
    op_bcast.validate(ZeroWeight((2, 3), torch.float16))
    for i in range(2):
        loaded = nn.Parameter(torch.full((2, 3), float("nan"), dtype=torch.float16), requires_grad=False)
        op_bcast.apply_parameter(loaded)
        torch.testing.assert_close(loaded, torch.full((2, 3), -4.0, dtype=torch.float16), rtol=0, atol=0)
    assert seeds == [derive_seed("weight", i) for i in range(2)]

    with pytest.raises(ValueError, match="meta"):
        op_bcast.validate(torch.empty((2, 3), device="meta"))
    assert op_bcast._compute_dtype is None
    assert op_bcast._update_shape is None
    with pytest.raises(RuntimeError, match="validated before application"):
        op_bcast.apply_parameter(nn.Parameter(source.clone(), requires_grad=False))


@CUDA
def test_file_backed_composition_on_meta_preserves_checkpoint_bytes(tmp_path: Path) -> None:
    path = tmp_path / "sources.safetensors"
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).clone()
    dense = torch.full((2, 3), 0.25)
    _write_safetensors(path, {"value": source, "delta": dense})
    before = path.read_bytes()
    state_dict = LazyStateDict.open(path)
    file_value = state_dict["value"]
    file_delta = state_dict["delta"]
    assert isinstance(file_value, FileBackedTensor)
    assert isinstance(file_delta, FileBackedTensor)
    base_ad = Adapter.from_state_dict({"weight": file_value})
    delta_ad = Adapter.from_state_dict({"weight": file_delta}, allow_partial_targets=True)
    model = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
    offloader = ModelOffloader.from_module(model)

    for strength in (0.5, -1.0):
        with activated_model(
            offloader,
            "cuda",
            adapters=[delta_ad, base_ad],
            adapter_strengths=[strength, 0.5],
        ):
            torch.testing.assert_close(model.weight.cpu(), source * 0.5 + strength * dense)
        assert model.weight.is_meta
    torch.testing.assert_close(file_value.read_cpu(max_bytes=None), source)
    torch.testing.assert_close(file_delta.read_cpu(max_bytes=None), dense)
    assert path.read_bytes() == before


def test_lora_coefficient_overflow_and_merge_op_non_finite_terms_are_rejected() -> None:
    adapter = Adapter.from_state_dict(
        {
            "target.lora_A.weight": torch.ones(1, 4),
            "target.lora_B.weight": torch.ones(4, 1),
            "target.alpha": torch.tensor(1e308, dtype=torch.float64),
        }
    )
    with pytest.raises(ValueError, match="must be finite"):
        plan_activation_overrides([(adapter, 10.0)], {"target.weight": torch.zeros(4, 4)})

    with pytest.raises(ValueError, match="LoRA coefficient must be finite"):
        MergeOp(loras=[(torch.ones(1, 4), torch.ones(4, 1), float("inf"))])
    with pytest.raises(ValueError, match="dense strength must be finite"):
        MergeOp(denses=[(torch.ones(4, 4), float("nan"))])


def test_frozen_nn_parameter_lora_factors_accepted_and_trainable_rejected() -> None:
    a = nn.Parameter(torch.randn(2, 4), requires_grad=False)
    b = nn.Parameter(torch.randn(3, 2), requires_grad=False)
    adapter = Adapter.from_state_dict({"w.lora_A.weight": a, "w.lora_B.weight": b})
    delta = adapter.targets["w.weight"]
    assert isinstance(delta.lora_a, torch.Tensor) and type(delta.lora_a) is torch.Tensor
    assert isinstance(delta.lora_b, torch.Tensor) and type(delta.lora_b) is torch.Tensor

    trainable = nn.Parameter(torch.randn(2, 4), requires_grad=True)
    with pytest.raises(ValueError, match="requires_grad=False"):
        Adapter.from_state_dict({"w.lora_A.weight": trainable, "w.lora_B.weight": b})


@CUDA
def test_per_path_strength_zero_mask_allows_single_active_tied_alias() -> None:
    model = nn.Module()
    shared = nn.Parameter(torch.ones(2, 3), requires_grad=False)
    model.a = nn.Module()
    model.b = nn.Module()
    model.a.weight = shared
    model.b.weight = shared
    offloader = ModelOffloader.from_module(model)
    adapter = Adapter.from_state_dict({"a.weight": torch.full((2, 3), 2.0), "b.weight": torch.full((2, 3), 5.0)})

    with activated_model(
        offloader,
        "cuda",
        adapters=[adapter],
        adapter_strengths=[{"a.weight": 0.0, "b.weight": 0.5}],
    ):
        assert model.a.weight is model.b.weight
        torch.testing.assert_close(model.a.weight.cpu(), torch.full((2, 3), 3.5))


def test_negative_zero_and_length_mismatch_with_leading_zero_in_model_cache() -> None:
    calls = {"m": 0, "a1": 0, "a2": 0}

    def make_model() -> nn.Module:
        calls["m"] += 1
        return nn.Linear(3, 2, bias=False).requires_grad_(False)

    def make_a1() -> dict[str, torch.Tensor]:
        calls["a1"] += 1
        return {"weight": torch.ones(2, 3)}

    def make_a2() -> dict[str, torch.Tensor]:
        calls["a2"] += 1
        return {"weight": torch.ones(2, 3)}

    cache = ModelCache()
    m_spec = ModelSpec(key="m:negzero", factory=make_model)
    s1 = AdapterSpec(key="a:1", factory=make_a1)
    s2 = AdapterSpec(key="a:2", factory=make_a2)

    # Length mismatch with leading 0.0 must fail before building/leasing any spec.
    with pytest.raises(ValueError, match="shorter"):
        with cache.use(m_spec, device="cpu", adapter_specs=[s1, s2], adapter_strengths=[0.0]):
            pass
    assert calls == {"m": 0, "a1": 0, "a2": 0}

    # Both -0.0 scalar and {"weight": -0.0} skip adapter leasing cleanly on CPU.
    with cache.use(
        m_spec,
        device="cpu",
        adapter_specs=[s1, s2],
        adapter_strengths=[-0.0, {"weight": -0.0}],
    ):
        pass
    assert calls == {"m": 1, "a1": 0, "a2": 0}


@CUDA
@pytest.mark.parametrize("kind", ["packed_lora", "multi_dense", "broadcast", "mixed"])
def test_streamed_vram_recycling_nan_slots_into_zero_weight_meta_blocks(kind: str) -> None:
    class Block(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    Block(torch.full((4, 6), float("nan"), dtype=torch.bfloat16)),
                    Block(torch.empty((4, 6), device="meta", dtype=torch.bfloat16)),
                ]
            )

    model = Model()
    slot_bytes = 4 * 6 * 2
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=slot_bytes),
    )

    a1, b1 = torch.ones(2, 6, dtype=torch.bfloat16), torch.full((4, 2), 0.5, dtype=torch.bfloat16)
    a2, b2 = torch.full((1, 6), 2.0, dtype=torch.bfloat16), torch.ones(4, 1, dtype=torch.bfloat16)
    d1 = torch.full((4, 6), 1.5, dtype=torch.bfloat16)
    d2 = torch.full((4, 6), -0.5, dtype=torch.bfloat16)
    bcast = torch.full((1, 6), 3.0, dtype=torch.bfloat16)

    if kind == "packed_lora":
        adapters = [
            Adapter.from_state_dict({"blocks.1.lora_A.weight": a1, "blocks.1.lora_B.weight": b1}),
            Adapter.from_state_dict({"blocks.1.lora_A.weight": a2, "blocks.1.lora_B.weight": b2}),
        ]
        expected_w = b1 @ a1 + b2 @ a2
    elif kind == "multi_dense":
        adapters = [
            Adapter.from_state_dict({"blocks.1.weight": d1}),
            Adapter.from_state_dict({"blocks.1.weight": d2}),
        ]
        expected_w = d1 + d2
    elif kind == "broadcast":
        adapters = [Adapter.from_state_dict({"blocks.1.weight": bcast})]
        expected_w = bcast.expand(4, 6)
    else:
        adapters = [
            Adapter.from_state_dict(
                {"blocks.1.lora_A.weight": a1, "blocks.1.lora_B.weight": b1, "blocks.1.weight": d1}
            )
        ]
        expected_w = b1 @ a1 + d1

    x = torch.ones(2, 6, dtype=torch.bfloat16, device="cuda")
    with activated_model(offloader, "cuda", adapters=adapters), torch.inference_mode():
        # Block 0 populates the single VRAM slot with NaNs; block 1 recycles that exact slot.
        out0 = model.blocks[0](x)
        assert torch.isnan(out0).all()
        out1 = model.blocks[1](x)
        assert torch.isfinite(out1).all()
        torch.testing.assert_close(out1.cpu(), F.linear(x.cpu(), expected_w))
    assert model.blocks[1].weight.is_meta
