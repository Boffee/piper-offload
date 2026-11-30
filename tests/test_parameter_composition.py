"""Composition of complete values and updates from separate adapter resources."""

from contextlib import contextmanager

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.test_checkpoint import _write as _write_safetensors

from piper_offload import (
    Adapter,
    AdapterSpec,
    BlockCompileConfig,
    LazyStateDict,
    FileBackedTensor,
    ModelCache,
    ModelOffloader,
    ModelSpec,
    OffloadConfig,
    ParameterDelta,
    merge_adapter,
)
import piper_offload._parameter_update as parameter_update_mod
from piper_offload._host_weights import (
    make_cpu_param,
    param_representation,
)
from piper_offload._parameter_update import (
    ParameterUpdate,
    group_adapter_updates,
    plan_parameter_update,
)
from tests._block_compile_helpers import _BlockModel
from tests.conftest import activated_model
from tests.test_quantized_parameter_value import _make_quantized

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@contextmanager
def _application(model, requests, application):
    """Exercise the two public application paths with the same requests."""
    if application == "permanent":
        merge_adapter(model, requests, stochastic_rounding=False)
        yield model
    else:
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        offloader = ModelOffloader.from_module(model)
        with activated_model(
            offloader,
            "cuda",
            adapters=[adapter for adapter, _ in requests],
            adapter_strengths=[strength for _, strength in requests],
            stochastic_rounding=False,
        ):
            yield model


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("kind", ["lora", "dense", "mixed"])
@pytest.mark.parametrize("scale_value", [False, True])
@pytest.mark.parametrize("shape", [(2, 3), (4, 2, 3)])
def test_composition_strengths_order_aliases_and_ownership(application, kind, scale_value, shape):
    source = torch.arange(6, dtype=torch.float64).reshape(2, 3).expand(shape).clone()
    original = source.clone()
    a = torch.tensor([[1., 2., 0.], [-1., 0., 1.]])
    b = torch.tensor([[1., 0.], [2., -1.]])
    dense = torch.full((2, 3), 0.75)
    extra = torch.full((2, 3), 0.125)
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=scale_value)
    delta = Adapter({"weight": ParameterDelta.from_tensors(
        a=a if kind != "dense" else None,
        b=b if kind != "dense" else None,
        lora_alpha=3.0 if kind != "dense" else None,
        dense=dense if kind != "lora" else None,
    )})
    other = Adapter({"weight": ParameterDelta.from_tensors(dense=extra)})
    requests = [(value, -0.5), (delta, 0.25), (other, -1.5), (other, 0.5), (value, 0.0)]
    expected = original * (-0.5 if scale_value else 1.0) - extra.double()
    if kind != "dense":
        expected += 0.25 * (3.0 / 2.0) * (b.double() @ a.double())
    if kind != "lora":
        expected += 0.25 * dense.double()

    for ordered in (requests, list(reversed(requests))):
        model = nn.Module()
        model.weight = nn.Parameter(torch.empty(shape, device="meta"), requires_grad=False)
        model.alias = model.weight
        with _application(model, ordered, application):
            assert model.weight is model.alias
            assert model.weight.dtype == source.dtype
            assert not model.weight.requires_grad
            torch.testing.assert_close(model.weight.cpu(), expected)
            if application == "permanent":
                assert model.weight.data_ptr() != source.data_ptr()
        if application == "activation":
            assert model.weight.is_meta and model.alias.is_meta
        torch.testing.assert_close(source, original)


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("kind", ["lora", "dense"])
@pytest.mark.parametrize("base", ["absent", "disabled", "supplied", "physical"])
def test_partial_targets_share_updates_with_optional_head(application, kind, base):
    a = torch.tensor([[1., 2., 3.]])
    b = torch.tensor([[1.], [-2.]])
    dense = torch.arange(6, dtype=torch.float32).reshape(2, 3).clone()
    delta = (
        ParameterDelta.from_tensors(a=a, b=b, lora_alpha=2.0)
        if kind == "lora" else ParameterDelta.from_tensors(dense=dense)
    )
    adapter = Adapter({
        "weight": delta, "optional": delta, "missing": delta,
    }, allow_partial_targets=True)
    source = torch.full((4, 2, 3), 3.0)
    value = Adapter.from_state_dict({"optional": source})
    requests = [(adapter, 0.25)]
    if base in ("disabled", "supplied"):
        requests.append((value, 0.0 if base == "disabled" else 0.5))
    update = 0.25 * (2.0 * b @ a if kind == "lora" else dense)
    orders = (requests, list(reversed(requests))) if len(requests) > 1 else (requests,)
    for ordered in orders:
        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(2, 3), requires_grad=False)
        model.optional = nn.Parameter(
            source.clone() if base == "physical" else torch.empty(source.shape, device="meta"),
            requires_grad=False,
        )
        model.alias = model.optional
        with _application(model, ordered, application):
            torch.testing.assert_close(model.weight.cpu(), 1.0 + update)
            assert model.optional is model.alias
            assert model.optional is not model.weight
            if base in ("absent", "disabled"):
                assert model.optional.is_meta
            else:
                torch.testing.assert_close(model.optional.cpu(), source + update)
        if application == "activation":
            torch.testing.assert_close(model.weight, torch.ones(2, 3))
            if base == "physical":
                torch.testing.assert_close(model.optional, source)
            else:
                assert model.optional.is_meta
    assert adapter.targets["weight"] is adapter.targets["optional"]
    torch.testing.assert_close(a, torch.tensor([[1., 2., 3.]]))
    torch.testing.assert_close(b, torch.tensor([[1.], [-2.]]))
    torch.testing.assert_close(dense, torch.arange(6, dtype=torch.float32).reshape(2, 3))
    torch.testing.assert_close(source, torch.full((4, 2, 3), 3.0))


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("kind", ["lora", "dense"])
def test_partial_targets_do_not_disable_strict_contributions(application, kind):
    delta = (
        ParameterDelta.from_tensors(a=torch.ones(1, 3), b=torch.ones(2, 1))
        if kind == "lora" else ParameterDelta.from_tensors(dense=torch.ones(2, 3))
    )
    partial = Adapter({"physical": delta, "weight": delta}, allow_partial_targets=True)
    strict = Adapter({"weight": delta})
    error = "Meta parameters" if kind == "lora" else "existing plain floating-point target"
    for requests in ([(partial, 1.0), (strict, 1.0)], [(strict, 1.0), (partial, 1.0)]):
        model = nn.Module()
        model.physical = nn.Parameter(torch.zeros(2, 3), requires_grad=False)
        model.weight = nn.Parameter(torch.empty(2, 3, device="meta"), requires_grad=False)
        with pytest.raises(ValueError, match=error), _application(model, requests, application):
            pytest.fail("strict contribution was skipped")
        assert model.weight.is_meta
        torch.testing.assert_close(model.physical, torch.zeros(2, 3))
    # A disabled strict contribution must not prevent partial application.
    with _application(model, [(strict, 0.0), (partial, 1.0)], application):
        assert model.weight.is_meta
        torch.testing.assert_close(model.physical.cpu(), torch.ones(2, 3))


@pytest.fixture
def forbid_dense_merge(monkeypatch):
    def unexpected_dense_merge(*args, **kwargs):
        pytest.fail("invoked a dense merge for a request that needs none")

    monkeypatch.setattr(parameter_update_mod, "validate_dense_merge", unexpected_dense_merge)
    monkeypatch.setattr(parameter_update_mod, "merge_dense_", unexpected_dense_merge)


@pytest.mark.usefixtures("forbid_dense_merge")
def test_unpopulated_partial_targets_create_no_merge_work():
    model = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
    # Even incompatible target shapes need no merge validation without a base.
    adapter = Adapter({"weight": ParameterDelta.from_tensors(dense=torch.ones(5, 7))}, allow_partial_targets=True)
    original = model.weight
    assert merge_adapter(model, [(adapter, 1.0)]) == 0
    assert model.weight is original
    offloader = ModelOffloader.from_module(model)
    updates = group_adapter_updates([(adapter, 1.0)], offloader.param_names)
    assert offloader._build_parameter_overrides(torch.device("cuda"), updates) == {}
    assert offloader.cache_bytes == 0
    assert model.weight.is_meta


@pytest.mark.parametrize("application", ["permanent", "activation"])
def test_merge_rejects_distinct_parameter_objects_sharing_storage(application):
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(2, 3), requires_grad=False)
    model.alias = nn.Parameter(model.weight.detach(), requires_grad=False)
    assert model.weight is not model.alias
    assert model.weight.data_ptr() == model.alias.data_ptr()
    delta = ParameterDelta.from_tensors(dense=torch.ones(2, 3))
    adapter = Adapter({"weight": delta, "alias": delta})
    with pytest.raises(ValueError, match="Tied parameter aliases"), _application(
        model, [(adapter, 1.0)], application,
    ):
        pytest.fail("distinct wrappers hid a shared parameter backing")
    torch.testing.assert_close(model.weight, torch.ones(2, 3))
    torch.testing.assert_close(model.alias, torch.ones(2, 3))


def test_merge_and_offloader_reject_trainable_parameters():
    from piper_offload import LoRAFactor, ParameterValue

    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(2, 3), requires_grad=True)
    delta = ParameterDelta.from_tensors(dense=torch.ones(2, 3))
    adapter = Adapter({"weight": delta})

    with pytest.raises(ValueError, match="requires_grad=False"):
        merge_adapter(model, [(adapter, 1.0)])
    with pytest.raises(ValueError, match="requires_grad=False"):
        ModelOffloader.from_module(model)

    with pytest.raises(ValueError, match="requires_grad=False"):
        ParameterValue.from_tensor(torch.ones(2, 3, requires_grad=True))
    with pytest.raises(ValueError, match="requires_grad=False"):
        ParameterValue.from_tensor(nn.Parameter(torch.ones(2, 3), requires_grad=True))
    with pytest.raises(ValueError, match="requires_grad=False"):
        ParameterDelta.from_tensors(dense=torch.ones(2, 3, requires_grad=True))
    with pytest.raises(ValueError, match="requires_grad=False"):
        LoRAFactor.from_tensors(torch.ones(1, 3, requires_grad=True), torch.ones(2, 1))
    with pytest.raises(ValueError, match="requires_grad=False"):
        LoRAFactor.from_tensors(torch.ones(1, 3), torch.ones(2, 1, requires_grad=True))


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("supply_value", [False, True])
def test_partial_meta_targets_preserve_tied_name_contract(application, supply_value):
    delta = ParameterDelta.from_tensors(dense=torch.ones(2, 3))
    partial = Adapter({"weight": delta}, allow_partial_targets=True)
    other = (
        Adapter.from_state_dict({"alias": torch.ones(2, 3)})
        if supply_value else Adapter({"alias": delta}, allow_partial_targets=True)
    )
    for requests in ([(partial, 1.0), (other, 1.0)], [(other, 1.0), (partial, 1.0)]):
        model = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
        model.alias = model.weight
        with pytest.raises(ValueError, match="[Tt]ied"), _application(model, requests, application):
            pytest.fail("different names for one tied target were accepted")
        assert model.weight.is_meta and model.alias.is_meta


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("failure", ["value_shape", "delta_shape", "inactive_value", "two_values", "tied_names"])
def test_composition_preflight_leaves_all_parameters_unchanged(application, failure):
    model = nn.Module()
    model.physical = nn.Parameter(torch.ones(2, 3), requires_grad=False)
    model.weight = nn.Parameter(torch.empty(2, 3, device="meta"), requires_grad=False)
    model.alias = model.weight
    value = Adapter.from_state_dict({
        "weight": torch.ones((3, 2) if failure == "value_shape" else (2, 3)),
    })
    delta = Adapter({
        "physical": ParameterDelta.from_tensors(dense=torch.ones(2, 3)),
        "alias" if failure == "tied_names" else "weight": ParameterDelta.from_tensors(
            dense=torch.ones((3, 2) if failure == "delta_shape" else (2, 3)),
        ),
    }, allow_partial_targets=failure != "inactive_value")
    requests = [(delta, 1.0), (value, 0.0 if failure == "inactive_value" else 1.0)]
    if failure == "two_values":
        requests.append((value, 0.5))
    error = {
        "value_shape": "shape mismatch",
        "delta_shape": "broadcast",
        "inactive_value": "existing plain floating-point target",
        "two_values": "multiple active parameter values",
        "tied_names": "[Tt]ied",
    }[failure]
    exception = RuntimeError if failure == "delta_shape" else ValueError
    with pytest.raises(exception, match=error), _application(model, requests, application):
        pytest.fail("invalid composition was applied")
    assert model.weight.is_meta and model.alias.is_meta
    torch.testing.assert_close(model.physical.cpu(), torch.ones(2, 3))


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("kind", ["piper-nvfp4", "piper-convrot-int8", "piper-convrot-nvfp4"])
@pytest.mark.parametrize("value_scale", [1.0, -0.5])
def test_quantized_composition_encodes_once(application, kind, value_scale, monkeypatch):
    source = _make_quantized(kind)
    base = source.dequantize().cpu().clone()
    rows, cols = base.shape
    a = torch.full((1, cols), 0.5, dtype=base.dtype)
    b = torch.full((rows, 1), 0.25, dtype=base.dtype)
    dense = torch.full((rows, cols), 0.125, dtype=base.dtype)
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=True)
    delta = Adapter({"weight": ParameterDelta.from_tensors(a=a, b=b, dense=dense)})
    original_merge = parameter_update_mod.merge_dense_
    calls = []

    def merge_once(target, update, alpha, *, beta=1.0, rounding_seed=None):
        calls.append(rounding_seed)
        original_merge(target, update, alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(parameter_update_mod, "merge_dense_", merge_once)
    model = nn.Module()
    model.weight = nn.Parameter(torch.empty(rows, cols, device="meta"), requires_grad=False)
    with _application(model, [(delta, 0.5), (value, value_scale)], application):
        actual = param_representation(model.weight).dequantize().cpu()
        expected = base.float() * value_scale + 0.5 * (b.float() @ a.float() + dense.float())
        # Allow terminal quantization error while comparing independent dense arithmetic.
        if kind == "piper-convrot-int8":
            rtol, atol = 0.05, max(base.abs().max().item() * 0.02, 0.02)
        else:
            rtol, atol = 0.15, max(base.abs().max().item() * 0.2, 0.2)
        torch.testing.assert_close(actual.float(), expected, rtol=rtol, atol=atol)
    assert calls == [None]
    torch.testing.assert_close(source.dequantize().cpu(), base)


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize(("scale_value", "value_strength"), [(False, 0.5), (True, -0.5), (True, 1.5)])
@pytest.mark.parametrize("shape", [(2, 3), (4, 2, 3)])
@pytest.mark.usefixtures("forbid_dense_merge")
def test_value_with_loras_retains_one_factorized_merge(application, scale_value, value_strength, shape, monkeypatch):
    calls = []
    original_merge = parameter_update_mod.merge_lora_

    def record_merge(target, b, a, alpha, *, beta=1.0, rounding_seed=None):
        calls.append((b.shape, a.shape, alpha, beta))
        original_merge(target, b, a, alpha=alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(parameter_update_mod, "merge_lora_", record_merge)
    model = nn.Module()
    model.weight = nn.Parameter(torch.empty(shape, device="meta"), requires_grad=False)
    source = torch.ones(shape)
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=scale_value)
    delta = Adapter({"weight": ParameterDelta.from_tensors(a=torch.ones(1, 3), b=torch.ones(2, 1))})
    beta = value_strength if scale_value else 1.0
    with _application(model, [(value, value_strength), (delta, 0.25), (delta, -0.125)], application):
        torch.testing.assert_close(model.weight.cpu(), torch.full(shape, beta + 0.125))
    assert calls == [((2, 2), (2, 3), 1.0, beta)]
    torch.testing.assert_close(source, torch.ones(shape))


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize("kind", ["piper-nvfp4", "piper-convrot-int8", "piper-convrot-nvfp4"])
@pytest.mark.usefixtures("forbid_dense_merge")
def test_scaled_quantized_value_with_loras_uses_one_native_merge(application, kind, monkeypatch):
    source = _make_quantized(kind)
    base = source.dequantize().float().clone()
    rows, cols = base.shape
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=True)
    delta = Adapter({"weight": ParameterDelta.from_tensors(
        a=torch.full((1, cols), 0.5, dtype=torch.bfloat16),
        b=torch.full((rows, 1), 0.25, dtype=torch.bfloat16),
    )})
    original_merge = parameter_update_mod.merge_lora_
    calls = []

    def record_merge(target, b, a, alpha, *, beta=1.0, rounding_seed=None):
        pointers = (target.qdata.data_ptr(), target.scale.data_ptr())
        calls.append((b.shape, a.shape, alpha, beta))
        original_merge(target, b, a, alpha=alpha, beta=beta, rounding_seed=rounding_seed)
        assert pointers == (target.qdata.data_ptr(), target.scale.data_ptr())

    monkeypatch.setattr(parameter_update_mod, "merge_lora_", record_merge)
    model = nn.Linear(cols, rows, bias=False, device="meta").requires_grad_(False)
    with _application(model, [(value, -0.5), (delta, 0.25), (delta, -0.125)], application):
        actual = param_representation(model.weight).dequantize().cpu().float()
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
def test_composed_values_reload_across_block_uses(vram_budget_bytes, compiled):
    # Give this compiled case its own forward code, so unrelated tests do
    # not consume its Dynamo recompilation budget.
    class Block(nn.Linear):
        def forward(self, x):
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
    value = Adapter.from_state_dict(values, scale_parameter_values=True)
    delta = Adapter({
        name: ParameterDelta.from_tensors(a=torch.ones(1, 4), b=torch.ones(4, 1))
        for name in values
    }, allow_partial_targets=True)
    with torch.inference_mode():
        x = torch.ones(2, 4, device="cuda")
    for strength in (0.25, -0.5, 0.0):
        expected = x.cpu()
        for i in range(2):
            expected = F.relu(F.linear(expected, torch.eye(4) * (i + 1) * 0.5 + strength))
        with activated_model(
            offloader, "cuda", adapters=[value, delta], adapter_strengths=[0.5, strength],
        ), torch.inference_mode():
            for _ in range(2):
                torch.testing.assert_close(model(x).cpu(), expected)
        assert all(param.is_meta for param in model.parameters())
    with activated_model(offloader, "cuda"):
        assert all(param.is_meta for param in model.parameters())
    with activated_model(offloader, "cuda", adapters=[delta, value], adapter_strengths=[1.0, 0.0]):
        assert all(param.is_meta for param in model.parameters())


@CUDA
def test_cache_composition_preserves_non_resizable_storage_through_switching_and_exception():
    def _external_tensor(tensor: torch.Tensor) -> torch.Tensor:
        contig = tensor.contiguous()
        buf = bytearray(memoryview(bytearray(contig.untyped_storage()))[: contig.nbytes])
        return torch.frombuffer(buf, dtype=contig.dtype).reshape(contig.shape)

    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).expand(4, 2, 3).clone()
    physical = torch.ones(2, 3)
    ext_weight = _external_tensor(source)
    ext_physical = _external_tensor(physical)
    a = _external_tensor(torch.ones(1, 3))
    b = _external_tensor(torch.ones(2, 1))
    assert not ext_weight.untyped_storage().resizable()
    delta_spec = AdapterSpec(
        key="delta", factory=lambda: {
            "head.lora_A.weight": a, "head.lora_B.weight": b,
            "optional.lora_A.weight": a, "optional.lora_B.weight": b,
        },
        allow_partial_targets=True,
    )
    # Use canonical names without copying the non-resizable value tensor.
    value_spec = AdapterSpec(key="value", factory=lambda: {"optional.weight": ext_weight}, scale_parameter_values=True)
    def make_head():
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
        for strength, value_strength in ((0.25, 0.5), (0.25, 0.0), (-0.5, 0.5), (-0.5, 0.0), (0.0, 0.5)):
            with cache.use(
                spec, device="cuda", adapter_specs=[delta_spec, value_spec],
                adapter_strengths=[strength, value_strength],
            ) as model:
                if model_id is None:
                    model_id = id(model)
                assert id(model) == model_id
                torch.testing.assert_close(model.head.weight.cpu(), physical + strength)
                if value_strength:
                    torch.testing.assert_close(model.optional.weight.cpu(), source * value_strength + strength)
                else:
                    assert model.optional.weight.is_meta
            assert model.optional.weight.is_meta
            torch.testing.assert_close(model.head.weight, physical)
            assert model.head.weight.data_ptr() == ext_physical.data_ptr()
        with cache.use(spec, device="cuda", adapter_specs=[delta_spec]) as model:
            torch.testing.assert_close(model.head.weight.cpu(), physical + 1.0)
            assert model.optional.weight.is_meta
        with pytest.raises(RuntimeError, match="caller failed"):
            with cache.use(spec, device="cuda", adapter_specs=[value_spec, delta_spec]) as model:
                raise RuntimeError("caller failed")
        assert model.optional.weight.is_meta
        with cache.use(spec, device="cuda") as model:
            assert model.optional.weight.is_meta
            torch.testing.assert_close(model.head.weight.cpu(), physical)
        with cache.lease(value_spec) as captured:
            assert make_cpu_param(captured.targets["optional.weight"].backing).data_ptr() == ext_weight.data_ptr()
    finally:
        cache.clear()
    for actual, expected in (
        (ext_weight, source), (ext_physical, physical), (a, torch.ones(1, 3)), (b, torch.ones(2, 1)),
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("application", ["permanent", "activation"])
def test_copy_only_value_rejects_composed_arithmetic_before_mutation(application):
    from typing import Any, ClassVar

    from piper_kernels.weights import QuantizedWeight, WeightCapabilities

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
    value = Adapter.from_state_dict({"weight": source})
    delta = Adapter(
        {
            "physical": ParameterDelta.from_tensors(dense=torch.ones(1)),
            "weight": ParameterDelta.from_tensors(a=torch.ones(1, cols), b=torch.ones(rows, 1)),
        },
        allow_partial_targets=True,
    )
    model = nn.Module()
    model.physical = nn.Parameter(torch.zeros(1), requires_grad=False)
    model.weight = nn.Parameter(torch.empty(rows, cols, device="meta"), requires_grad=False)
    with pytest.raises(ValueError, match="_CopyOnlyWeight"), _application(
        model, [(delta, 1.0), (value, 1.0)], application,
    ):
        pytest.fail("copy-only representation accepted arithmetic")
    assert model.weight.is_meta
    torch.testing.assert_close(model.physical.cpu(), torch.zeros(1))
    # The rejected update must not disable exact copying of the same resource.
    with _application(model, [(value, 1.0)], application):
        assert torch.equal(model.weight.data.qdata.cpu(), source.qdata.cpu())
        assert torch.equal(model.weight.data.scale.cpu(), source.scale.cpu())


@CUDA
def test_composition_failure_releases_activation_and_preserves_rounding_rng(monkeypatch):
    from piper_offload import derive_seed, host_pin_manager

    source = torch.ones(2, 3)
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=True)
    delta = Adapter({"weight": ParameterDelta.from_tensors(dense=torch.full((2, 3), 0.25))})
    offloader = ModelOffloader.from_module(
        nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False),
    )
    original_merge = parameter_update_mod.merge_dense_
    leases_before = host_pin_manager.stats.active_leases

    def fail_after_merge(*args, **kwargs):
        original_merge(*args, **kwargs)
        raise RuntimeError("merge failed")

    with monkeypatch.context() as patch:
        patch.setattr(parameter_update_mod, "merge_dense_", fail_after_merge)
        with pytest.raises(RuntimeError, match="merge failed"):
            offloader.activate("cuda", adapters=[value, delta], adapter_strengths=[0.5, 1.0])
    assert offloader.active_device is None
    assert offloader.value.weight.is_meta
    assert host_pin_manager.stats.active_leases == leases_before

    seeds = []
    def record_seed(target, update, alpha, *, beta=1.0, rounding_seed=None):
        seeds.append(rounding_seed)
        original_merge(target, update, alpha, beta=beta, rounding_seed=rounding_seed)
    monkeypatch.setattr(parameter_update_mod, "merge_dense_", record_seed)
    rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state()
    with activated_model(
        offloader, "cuda", adapters=[value, delta], adapter_strengths=[0.5, 1.0],
    ):
        torch.testing.assert_close(offloader.value.weight.cpu(), torch.full((2, 3), 0.75))
    assert seeds == [derive_seed("weight", 0)]
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng_before)
    assert host_pin_manager.stats.active_leases == leases_before
    torch.testing.assert_close(source, torch.ones(2, 3))


def test_permanent_composition_preserves_file_value_and_delta(tmp_path):
    path = tmp_path / "sources.safetensors"
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).clone()
    dense = torch.full((2, 3), 0.25)
    _write_safetensors(Path(path), {"value": source, "delta": dense})
    before = path.read_bytes()
    state_dict = LazyStateDict.open(path)
    file_value = state_dict["value"]
    file_delta = state_dict["delta"]
    assert isinstance(file_value, FileBackedTensor)
    assert isinstance(file_delta, FileBackedTensor)
    value = Adapter.from_state_dict({"weight": file_value}, scale_parameter_values=True)
    update = ParameterDelta.from_tensors(dense=file_delta)
    delta = Adapter({"weight": update, "optional": update}, allow_partial_targets=True)
    for strength in (0.5, -1.0):
        model = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
        model.optional = nn.Parameter(torch.empty(4, 2, 3, device="meta"), requires_grad=False)
        assert merge_adapter(model, [(delta, strength), (value, 0.5)]) == 1
        torch.testing.assert_close(model.weight, source * 0.5 + strength * dense)
        assert model.optional.is_meta
        assert model.weight.untyped_storage().resizable()
    torch.testing.assert_close(file_value.read_cpu(), source)
    torch.testing.assert_close(file_delta.read_cpu(), dense)
    assert path.read_bytes() == before


@pytest.mark.parametrize("application", ["permanent", "activation"])
@pytest.mark.parametrize(("dtype", "base", "scale", "increment"), [
    (torch.float16, 40000.0, -1.0, 0.0),
    (torch.float16, 40000.0, -1.0, 1000.0),
    (torch.bfloat16, 1.0, 0.125, 0.001),
])
def test_scaled_composition_avoids_base_cancellation(application, dtype, base, scale, increment):
    source = torch.full((2, 3), base, dtype=dtype)
    dense = torch.full((2, 3), increment, dtype=dtype)
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=True)
    delta = Adapter({"weight": ParameterDelta.from_tensors(dense=dense)})
    lora = Adapter({"weight": ParameterDelta.from_tensors(
        a=torch.full((1, 3), increment, dtype=dtype), b=torch.ones(2, 1, dtype=dtype),
    )})
    expected = (source.double() * scale + dense.double()).to(dtype)
    for requests in ([(value, scale)], [(value, scale), (delta, 1.0)], [(value, scale), (lora, 1.0)]):
        model = nn.Linear(3, 2, bias=False, device="meta").requires_grad_(False)
        with _application(model, requests, application):
            actual = model.weight.cpu()
            assert torch.isfinite(actual).all()
            reference = source * scale if len(requests) == 1 else expected
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(source, torch.full((2, 3), base, dtype=dtype))


@pytest.mark.parametrize("application", ["permanent", "activation"])
def test_scaled_quantized_lora_composition_avoids_intermediate_overflow(application):
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    source = ConvRotInt8Tensor.from_hp(torch.full((17, 128), 40000.0, dtype=torch.float16), group_size=64)
    base = source.dequantize()
    a = torch.full((1, 128), -40000.0, dtype=torch.float16)
    b = torch.ones((17, 1), dtype=torch.float16)
    # The scaled base exceeds FP16's range, but the combined result fits.
    assert torch.isinf(base * 2.0).all()
    expected = (base.double() * 2.0 + b.double() @ a.double()).to(base.dtype)
    assert torch.isfinite(expected).all()
    reference = ConvRotInt8Tensor.from_hp(expected, group_size=64).dequantize()
    value = Adapter.from_state_dict({"weight": source}, scale_parameter_values=True)
    lora = Adapter({"weight": ParameterDelta.from_tensors(a=a, b=b)})
    model = nn.Linear(128, 17, bias=False, device="meta").requires_grad_(False)

    with _application(model, [(value, 2.0), (lora, 1.0)], application):
        actual = param_representation(model.weight).dequantize().cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=2.0)
    torch.testing.assert_close(source.dequantize(), base, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_value_plan_validates_target_tracks_seeds_and_resets_failed_plan(scale, monkeypatch):
    from piper_offload import ParameterValue, derive_seed

    source = torch.full((2, 3), 40000.0, dtype=torch.float16)
    value = ParameterValue.from_tensor(source, scale_with_strength=True)
    plan = plan_parameter_update(
        [],
        value=value.scaled(scale),
        stochastic_rounding=True,
        target_key="weight",
    )
    slot = nn.Parameter(torch.empty(2, 3, device="meta"), requires_grad=False)
    assert plan.source is value.backing
    seeds = []
    original_merge = parameter_update_mod.merge_dense_

    def record_merge(target, update, alpha, *, beta=1.0, rounding_seed=None):
        seeds.append(rounding_seed)
        original_merge(target, update, alpha, beta=beta, rounding_seed=rounding_seed)

    monkeypatch.setattr(parameter_update_mod, "merge_dense_", record_merge)
    if scale == 1.0:
        plan.validate_parameter(slot)
        assert plan.update is None
        loaded = make_cpu_param(plan.source)
        torch.testing.assert_close(loaded, source, rtol=0, atol=0)
        assert seeds == []
        with pytest.raises(ValueError, match="shape mismatch"):
            plan.validate_parameter(nn.Parameter(torch.empty(3, 2, device="meta"), requires_grad=False))
        return

    assert isinstance(plan.update, ParameterUpdate)
    assert not plan.update.is_lora_only
    with pytest.raises(RuntimeError, match="validated before application"):
        plan.update.apply_parameter(nn.Parameter(source.clone(), requires_grad=False))
    plan.validate_parameter(slot)
    for i in range(2):
        loaded = nn.Parameter(source.clone(), requires_grad=False)
        plan.update.apply_parameter(loaded)
        torch.testing.assert_close(loaded, source * scale, rtol=0, atol=0)
    assert seeds == [derive_seed("weight", i) for i in range(2)]
    with pytest.raises(ValueError, match="shape mismatch"):
        plan.validate_parameter(nn.Parameter(torch.empty(3, 2, device="meta"), requires_grad=False))
    with pytest.raises(ValueError, match="existing plain floating-point target"):
        plan.update.validate_parameter(slot)
    assert plan.update._compute_dtype is None
    assert plan.update._update_shape is None
    with pytest.raises(RuntimeError, match="validated before application"):
        plan.update.apply_parameter(nn.Parameter(source.clone(), requires_grad=False))
    plan.validate_parameter(slot)
    loaded = nn.Parameter(source.clone(), requires_grad=False)
    plan.update.apply_parameter(loaded)
    torch.testing.assert_close(loaded, source * scale, rtol=0, atol=0)
    assert seeds == [derive_seed("weight", i) for i in range(3)]


def test_meta_quantized_weight_rejected_atomically_in_merge_adapter() -> None:
    from tests.test_piper_convrot_int8_adapter import _make_convrot

    meta_w = _make_convrot(rows=8, cols=64, device="meta")
    assert meta_w.is_meta
    model = nn.Module()
    model.good = nn.Linear(16, 4, bias=False).requires_grad_(False)
    model.good.weight.fill_(1.0)
    model.bad = nn.Linear(64, 8, bias=False, device="meta").requires_grad_(False)
    model.bad.weight = nn.Parameter(meta_w, requires_grad=False)

    lora = Adapter.from_state_dict(
        {
            "good.lora_A.weight": torch.ones(2, 16),
            "good.lora_B.weight": torch.ones(4, 2),
            "bad.lora_A.weight": torch.ones(2, 64),
            "bad.lora_B.weight": torch.ones(8, 2),
        }
    )
    dense = Adapter.from_state_dict(
        {
            "good.delta.weight": torch.ones(4, 16),
            "bad.delta.weight": torch.ones(8, 64),
        }
    )
    for adapter, match in (
        (lora, "Meta parameters can be populated only by parameter values"),
        (dense, "existing plain floating-point target"),
    ):
        with pytest.raises(ValueError, match=match):
            merge_adapter(model, [(adapter, 1.0)])
        torch.testing.assert_close(model.good.weight, torch.ones(4, 16))


def test_parameter_value_rejects_ram_backed_quantized_host_with_value_error() -> None:
    from tests.test_piper_convrot_int8_adapter import _make_convrot

    ram_w = _make_convrot(rows=8, cols=64, device="cpu")
    model = nn.Linear(64, 8, bias=False).requires_grad_(False)
    model.weight = nn.Parameter(ram_w, requires_grad=False)
    offloader = ModelOffloader.from_module(model)
    host = offloader._partition.host_params()["weight"]
    plan = plan_parameter_update(
        [],
        value=Adapter.from_state_dict({"weight": torch.ones(8, 64, dtype=torch.bfloat16)})
        .targets["weight"]
        .scaled(1.0),  # type: ignore[union-attr]
        stochastic_rounding=False,
        target_key="weight",
    )
    with pytest.raises(ValueError, match="ConvRotInt8Tensor on cpu"):
        plan.validate_host_param(host)
