"""Additive broadcasting: shape policy, arithmetic, and load lifetimes."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import piper_offload._merge as merge_impl
from piper_offload import (
    Adapter,
    BlockCompileConfig,
    FileBackedTensor,
    LazyStateDict,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
)
from piper_offload._host_weights import (
    capture_host_param,
    merge_dense_ as _orig_merge_dense_,
)
from piper_offload._merge import MergeOp, plan_activation_overrides
from tests.conftest import activated_model
from tests.test_checkpoint import _write as _write_safetensors

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _apply_via_plan(
    model: nn.Module,
    adapters: list[tuple[Adapter, float]],
) -> None:
    hosts = {
        name: capture_host_param(p, repoint_plain=False)
        for name, p in model.named_parameters(remove_duplicate=False)
    }
    overrides = plan_activation_overrides(adapters, hosts)
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, ovr in overrides.items():
        if ovr.update is not None:
            ovr.update.apply_parameter(params[name])


@pytest.mark.parametrize(
    ("target_shape", "product_shapes"),
    [
        ((3, 4), [(1, 4)]),
        ((3, 4), [(3, 1)]),
        ((2, 3, 4), [(3, 4)]),
        ((2, 5, 3, 4), [(1, 4), (3, 1)]),
        ((0, 3, 4), [(3, 4)]),
        ((2, 0, 4), [(1, 4)]),
    ],
)
def test_lora_broadcast_arithmetic(target_shape, product_shapes):
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(target_shape, dtype=torch.float64), requires_grad=False)
    before = model.weight.detach().clone()
    original = model.weight
    pointer = original.data_ptr()
    expected = before.clone()
    adapters = []
    sources = []
    for index, (rows, cols) in enumerate(product_shapes):
        rank = index + 2
        a = torch.randn(rank, cols, dtype=torch.float64)
        b = torch.randn(rows, rank, dtype=torch.float64)
        alpha = rank * 1.5 if index == 0 else None
        strength = 0.375 if index == 0 else -0.5
        sd: dict[str, torch.Tensor] = {
            "lora_A.weight": a,
            "lora_B.weight": b,
        }
        # Module-less parameter uses a wrapper container for .lora_A/.lora_B naming.
        del sd
        adapter = Adapter.from_state_dict(
            {
                "p.lora_A.weight": a,
                "p.lora_B.weight": b,
                **({"p.alpha": torch.tensor(alpha, dtype=torch.float64)} if alpha is not None else {}),
            }
        )
        adapters.append((adapter, strength))
        sources.extend([(a, a.clone()), (b, b.clone())])
        expected += strength * (1.5 if alpha is not None else 1.0) * (b @ a)

    wrapped = nn.Module()
    wrapped.p = model
    _apply_via_plan(wrapped, adapters)
    assert model.weight is original
    assert model.weight.data_ptr() == pointer
    torch.testing.assert_close(model.weight, expected)
    for source, snapshot in sources:
        torch.testing.assert_close(source, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("target_shape", "source_shape"),
    [
        ((2, 3, 4), (3, 4)),
        ((2, 5, 3, 4), (1, 5, 1, 4)),
        ((2, 3), (3,)),
        ((2, 5, 3), (1,)),
        ((2, 3, 4), ()),
        ((), ()),
        ((2, 0, 4), (1, 4)),
    ],
)
def test_dense_broadcast_arithmetic(target_shape, source_shape):
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(target_shape), requires_grad=False)
    before = model.weight.detach().clone()
    source = torch.randn(source_shape)
    adapter = Adapter.from_state_dict({"weight": source})

    _apply_via_plan(model, [(adapter, -0.375)])
    torch.testing.assert_close(model.weight, before - 0.375 * source)


def test_mixed_broadcast_combines_different_shapes_in_one_compact_update(monkeypatch):
    inner = nn.Module()
    inner.weight = nn.Parameter(torch.randn(2, 5, 3, 4, dtype=torch.float64), requires_grad=False)
    model = nn.Module()
    model.p = inner
    before = inner.weight.detach().clone()
    a = torch.randn(2, 4, dtype=torch.float64)
    b = torch.randn(1, 2, dtype=torch.float64)
    column = torch.randn(3, 1, dtype=torch.float64)
    scalar = torch.tensor(0.125, dtype=torch.float64)
    first = Adapter.from_state_dict({
        "p.lora_A.weight": a,
        "p.lora_B.weight": b,
        "p.alpha": torch.tensor(3.0, dtype=torch.float64),
        "p.weight": column,
    })
    second = Adapter.from_state_dict({"p.weight": scalar})
    updates = []

    def record_merge(target, update, alpha, *, beta=1.0, rounding_seed=None):
        if target.data_ptr() == inner.weight.data_ptr():
            updates.append(update.shape)
        _orig_merge_dense_(target, update, alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(merge_impl, "merge_dense_", record_merge)
    _apply_via_plan(model, [(first, 0.5), (second, -0.75)])

    expected = torch.stack([
        head + 0.5 * (1.5 * (b @ a) + column) - 0.75 * scalar
        for head in before.reshape(-1, 3, 4)
    ]).reshape_as(before)
    torch.testing.assert_close(inner.weight, expected)
    assert updates == [(3, 4)]  # No update allocation per stacked head.


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_broadcast_lora_rounds_product_before_addition(dtype):
    a = torch.tensor([[0.75, 0.333]], dtype=dtype)
    b = torch.tensor([[0.667], [1.25]], dtype=dtype)
    inner = nn.Module()
    inner.weight = nn.Parameter(torch.full((3, 2, 2), 2.0, dtype=dtype), requires_grad=False)
    model = nn.Module()
    model.p = inner
    base = inner.weight.detach().clone()
    adapter = Adapter.from_state_dict({"p.lora_A.weight": a, "p.lora_B.weight": b})

    _apply_via_plan(model, [(adapter, -0.5)])

    rounded_product = (b.float() @ a.float()).to(dtype)
    expected = (base.float() - 0.5 * rounded_product.float()).to(dtype)
    torch.testing.assert_close(inner.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device", "autocast_dtype"),
    [
        pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
        pytest.param("cuda", torch.float16, marks=CUDA, id="cuda-fp16"),
    ],
)
@pytest.mark.parametrize("with_dense", [False, True], ids=["factor-only", "mixed"])
def test_broadcast_merge_preserves_compute_dtype_under_autocast(device, autocast_dtype, with_dense):
    shape = (3, 2, 2)
    param = nn.Parameter(torch.ones(shape, device=device, dtype=torch.float32), requires_grad=False)
    # 300 * 300 overflows FP16 and loses precision in BF16, but is exact in FP32.
    a = torch.full((1, 2), 300.0)
    b = torch.full((2, 1), 300.0)
    denses = ((torch.full(shape, 2.0), 1.0),) if with_dense else ()
    op = MergeOp(loras=((a, b, 1.0),), denses=denses)
    op.validate(torch.ones(shape, dtype=torch.float32))

    with torch.autocast(device_type=device, dtype=autocast_dtype):
        op.apply_parameter(param)
        assert torch.is_autocast_enabled(device)

    expected = torch.full_like(param, 90003.0 if with_dense else 90001.0)
    torch.testing.assert_close(param, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("target_shape", "source_shape", "error", "message"),
    [
        ((2, 3, 4), (2, 4), RuntimeError, "broadcast"),
        ((1, 4), (3, 4), ValueError, "would expand the target"),
        ((3, 4), (1, 3, 4), ValueError, "would expand the target"),
    ],
)
def test_dense_shape_rejection_during_preflight(target_shape, source_shape, error, message):
    hosts = {
        "first": torch.zeros(3, 4),
        "second": torch.zeros(target_shape),
    }
    adapter = Adapter.from_state_dict({
        "first": torch.ones(()),
        "second": torch.ones(source_shape),
    })

    with pytest.raises(error, match=message):
        plan_activation_overrides([(adapter, 1.0)], hosts)


@pytest.mark.parametrize(
    ("target_shape", "error", "message"),
    [
        ((2, 3, 4), RuntimeError, "broadcast"),
        ((1, 4), ValueError, "would expand the target"),
        ((4,), ValueError, "would expand the target"),
    ],
)
def test_lora_cannot_expand_target_or_mismatch_dimensions(target_shape, error, message):
    hosts = {"p.weight": torch.zeros(target_shape)}
    adapter = Adapter.from_state_dict({
        "p.lora_A.weight": torch.ones(1, 4),
        "p.lora_B.weight": torch.ones(2, 1),
    })

    with pytest.raises(error, match=message):
        plan_activation_overrides([(adapter, 1.0)], hosts)


@CUDA
@pytest.mark.parametrize("source_shape", [(3, 4), (1, 3, 4), ()])
def test_broadcast_dense_delta_materializes_meta_target(source_shape):
    model = nn.Module()
    model.weight = nn.Parameter(torch.empty(2, 3, 4, device="meta"), requires_grad=False)
    offloader = ModelOffloader.from_module(model)
    source = torch.randn(source_shape)
    adapter = Adapter.from_state_dict({"weight": source})
    with activated_model(offloader, "cuda", adapters=[adapter], adapter_strengths=[0.5]):
        expected = torch.broadcast_to(source.cuda() * 0.5, (2, 3, 4))
        torch.testing.assert_close(model.weight, expected)
    assert model.weight.is_meta


@pytest.mark.parametrize("kind", ["lora", "dense", "mixed"])
def test_quantized_broadcast_requires_explicit_capability(kind):
    convrot_mod = pytest.importorskip("piper_kernels.weights.convrot.int8")

    weight = convrot_mod.ConvRotInt8Tensor.from_hp(
        torch.randn(4, 16, dtype=torch.bfloat16),
        group_size=16,
    )
    hosts = {
        "first": torch.zeros(4, 16),
        "p.weight": capture_host_param(nn.Parameter(weight, requires_grad=False), repoint_plain=False),
    }
    sd: dict[str, torch.Tensor] = {"first": torch.ones(())}
    if kind != "dense":
        sd["p.lora_A.weight"] = torch.ones(1, 16, dtype=torch.bfloat16)
        sd["p.lora_B.weight"] = torch.ones(1, 1, dtype=torch.bfloat16)
    if kind == "mixed":
        sd["p.weight"] = torch.ones(4, 16, dtype=torch.bfloat16)
    elif kind == "dense":
        sd["p.weight"] = torch.ones((), dtype=torch.bfloat16)
    adapter = Adapter.from_state_dict(sd)

    with pytest.raises(ValueError, match="does not support broadcast"):
        plan_activation_overrides([(adapter, 1.0)], hosts)


class _StackedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 3, 3) / 4, requires_grad=False)
        self.bias = nn.Parameter(torch.randn(2, 3) / 4, requires_grad=False)

    def forward(self, x):
        return (x @ self.weight.transpose(-1, -2) + self.bias[:, None, :]).mean(0)


class _StackedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = _StackedBlock()
        self.blocks = nn.ModuleList([_StackedBlock() for _ in range(3)])

    def forward(self, x):
        x = self.head(x)
        for block in self.blocks:
            x = block(x)
        return x


def _assert_file_delta_sources(adapter, sources):
    expected_spans = {(ft.file_ref, ft.offset, ft.nbytes) for ft in sources.values()}
    for delta in adapter.targets.values():
        backings = []
        if delta.lora_a is not None and delta.lora_b is not None:
            backings.extend([delta.lora_a, delta.lora_b])
        if delta.dense is not None:
            backings.append(delta.dense)
        for backing in backings:
            assert isinstance(backing, FileBackedTensor)
            assert (backing.file_ref, backing.offset, backing.nbytes) in expected_spans


@CUDA
@pytest.mark.parametrize(
    ("vram_budget_bytes", "compiled"),
    [
        (1024 * 1024 * 1024, False),
        (None, False),
        (None, True),
    ],
)
def test_broadcast_activation_restores_file_model_and_sources(
    tmp_path, vram_budget_bytes, compiled
):
    ref = _StackedModel()
    base = {name: tensor.clone() for name, tensor in ref.state_dict().items()}
    prefixes = ["head", "blocks.0", "blocks.1", "blocks.2"]
    lora_prefixes = prefixes[:-1]
    dense_prefixes = ["head", "blocks.1", "blocks.2"]
    sources = {
        "a": torch.tensor([[0.125, -0.25, 0.375]]),
        "b": torch.tensor([[0.5]]),
        "second_a": torch.tensor([[-0.125], [0.25]]),
        "second_b": torch.tensor([[0.5, -0.25], [-0.125, 0.5], [0.375, 0.125]]),
        "weight_delta": torch.tensor([0.125, 0.0, -0.125]),
        "bias_delta": torch.tensor(0.25),
    }
    path = tmp_path / "model-and-adapter.safetensors"
    _write_safetensors(Path(path), base | sources)
    original_bytes = path.read_bytes()
    state_dict = LazyStateDict.open(path)
    entries = {name: state_dict[name] for name in base | sources}
    with torch.device("meta"):
        model = _StackedModel()
    store = ModelStore.from_state_dict({name: entries[name] for name in base})
    first = Adapter.from_state_dict({
        key: value
        for prefix in lora_prefixes
        for key, value in (
            (f"{prefix}.lora_A.weight", entries["a"]),
            (f"{prefix}.lora_B.weight", entries["b"]),
        )
    })
    second = Adapter.from_state_dict({
        key: value
        for prefix in dense_prefixes
        for key, value in (
            (f"{prefix}.weight", entries["weight_delta"]),
            (f"{prefix}.bias", entries["bias_delta"]),
        )
    } | {
        "blocks.0.lora_A.weight": entries["second_a"],
        "blocks.0.lora_B.weight": entries["second_b"],
    })
    _assert_file_delta_sources(first, {name: entries[name] for name in sources})
    _assert_file_delta_sources(second, {name: entries[name] for name in sources})
    offloader = store.bind(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            vram_budget_bytes=vram_budget_bytes,
            block_compile=BlockCompileConfig(dynamic=False, fullgraph=True) if compiled else None,
        ),
    )
    x = torch.tensor([[0.5, -0.75, 0.125], [1.0, 0.25, -0.5]])
    for strengths in [(0.5, -0.25), (-0.75, 0.125), None]:
        expected = x
        for prefix in prefixes:
            weight = base[f"{prefix}.weight"].clone()
            bias = base[f"{prefix}.bias"].clone()
            if strengths is not None:
                if prefix in lora_prefixes:
                    weight += strengths[0] * (sources["b"] @ sources["a"])
                if prefix == "blocks.0":
                    weight += strengths[1] * (sources["second_b"] @ sources["second_a"])
                if prefix in dense_prefixes:
                    weight += strengths[1] * sources["weight_delta"]
                    bias += strengths[1] * sources["bias_delta"]
            expected = torch.stack([
                F.linear(expected, head_weight, head_bias)
                for head_weight, head_bias in zip(weight, bias, strict=True)
            ]).mean(0)

        with activated_model(
            offloader, "cuda", adapters=[first, second] if strengths is not None else [],
            adapter_strengths=strengths,
        ), torch.inference_mode():
            for _ in range(2):
                torch.testing.assert_close(model(x.cuda()).cpu(), expected, rtol=2e-5, atol=2e-5)

        for name, param in model.named_parameters():
            assert param.is_meta
        for name, ft in entries.items():
            assert isinstance(ft, FileBackedTensor)
            torch.testing.assert_close(ft.read_cpu(max_bytes=None), (base | sources)[name], rtol=0, atol=0)
    assert path.read_bytes() == original_bytes
