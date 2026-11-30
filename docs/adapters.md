# Applying adapters

An `Adapter` is reusable host state containing LoRA factors, full-rank additive
deltas, complete parameter values, or a combination. Construct one in memory with
`Adapter.from_state_dict()`, or pass handle-free `FileBackedTensor` and structured
entries (`QuantizedCheckpointTensor` or frozen PyTorch tensors, plain or structured,
normalized to CPU) to `Adapter.from_state_dict()`
without reading weight payloads from disk. Apply it for one model use through
`ModelCache`, or permanently with `merge_adapter()`.

This guide covers targeting and application. See [models](models.md) for cache
lifetime, [formats](formats.md) for quantized capabilities, and the
[README](../README.md) for an overview.

## Apply an adapter for one use

This complete example creates a small frozen model and applies a rank-two LoRA
on CUDA. Replace the factories with your model and checkpoint loaders in an
application.

```python
from collections import OrderedDict

import torch
from torch import nn

from piper_offload import AdapterSpec, ModelCache, ModelSpec


def make_model():
    return nn.Sequential(OrderedDict(
        projection=nn.Linear(4, 3, bias=False),
    )).requires_grad_(False)


def make_adapter_state():
    return {
        "projection.lora_A.weight": torch.randn(2, 4) * 0.01,
        "projection.lora_B.weight": torch.randn(3, 2) * 0.01,
        "projection.alpha": torch.tensor(2.0),
    }


cache = ModelCache()
model_spec = ModelSpec(key="projection", factory=make_model)
adapter_spec = AdapterSpec(key="example-lora", factory=make_adapter_state)

with cache.use(
    model_spec,
    device="cuda",
    adapter_specs=[adapter_spec],
    adapter_strengths=[0.8],
) as model:
    with torch.no_grad():
        output = model(torch.randn(1, 4, device="cuda"))
```

The cache retains both resources for reuse. The adapter request belongs to this
activation; loading pristine host weights clears an earlier merge. Factories
transfer ownership of compatible CPU tensors, including mapped views. Do not
mutate those tensors after capture. See [memory](memory.md) for checkpoint
loading and pinning.

`adapter_strengths` defaults to one per adapter. When supplied, its length must
match `adapter_specs`. Entries are ordered contributions: repeating an adapter
applies it again at that occurrence's strength. Zero strength disables an entry;
`ModelCache` does not even build or lease its adapter resource.

## Target names and update types

State-dict keys must already use the model's parameter paths. Piper does not
strip checkpoint prefixes, insert PEFT `.base_layer` segments, or parse
ComfyUI `.diff` / `.diff_b` conventions. Remap those keys and remove checkpoint
metadata before constructing the adapter.

| State-dict entry | Meaning |
|---|---|
| `projection.lora_A.weight` and `projection.lora_B.weight` | Paired factors targeting `projection.weight`; shapes are `(rank, in_features)` and `(out_features, rank)` |
| `projection.alpha` | Optional scalar giving that pair an intrinsic `alpha / rank` scale; requires the pair |
| `projection.delta.weight` | Full-rank additive update to the existing `projection.weight` |
| `projection.delta.bias` | Additive update to the existing `projection.bias` |
| Any other exact parameter name | Complete value for a frozen plain floating-point **meta** parameter |

For one target, the additive update is
`strength * (scaling * B @ A + dense)`, using whichever terms are present.
`scaling` is `alpha / rank` when supplied, otherwise `1`. Dense deltas have no
intrinsic scale. Keeping alpha separate also preserves handle-free `FileBackedTensor`
and non-resizable factor storage that eager host-side arithmetic would replace.

Within one adapter, a complete value must be the only input for its target.
Adapter construction checks all targets for missing factor pairs and
conflicting values, then validates every entry, before capturing tensors.

Unknown targets raise by default. Set `AdapterSpec(allow_partial_targets=True)`
when one checkpoint intentionally spans separately loaded or optional model
components. Missing names are ignored. For activation-scoped adapters and permanent
`merge_adapter()`, additive updates also skip existing meta parameters with no
active complete value provider, leaving those parameters meta. If every target
is skipped, application is a valid no-op.

Availability during `ModelOffloader` CUDA activation is resolved from each bound
parameter's `HostParam` backing rather than inspecting the resting shell tensor's
device: file-backed base weights keep lightweight `meta` wrappers while resting,
so partial LoRAs still merge onto them and `ParameterValue` replacements still
reject overwriting them. On both activation and `merge_adapter()`, availability
resolves after collecting all active adapters. A physical model parameter (RAM
or file-backed) or an active complete value supplies the base; a zero-strength
value provider does not. With a base, every additive contribution merges
normally, regardless of adapter order. Shapes, representations, value conflicts,
and strengths retain their normal validation. A strict additive adapter targeting
the same unpopulated meta parameter still raises; partial adapters cannot suppress
its requirement for a base.

For activation-scoped adapters and permanent `merge_adapter()`, use one target name per
tied parameter across all active adapters. The update reaches every alias;
targeting multiple names for that shared parameter raises.

Outside the cache, construct adapters with `Adapter.from_state_dict()`;
`Adapter.from_state_dict()` is the same constructor for in-memory state dicts,
and `AdapterSpec` factories may return either. Validation of pairings, shapes,
and `.alpha` bounds happens upfront; construction reads only small `.alpha`
scalars up to 16 bytes and keeps factors, deltas, and values disk-backed.
`dtype=` casts in-memory tensors but requires an exact match on `FileBackedTensor`
inputs and structured values rather than reading or decoding to cast. For
parameter names that themselves end in reserved suffixes, construct
`Adapter(targets=...)` with explicit `ParameterDelta` or `ParameterValue`
objects (`LoRAFactor.from_entries()`, `ParameterDelta.from_entries()`,
`ParameterValue.from_entry()`). Their contracts live in
[adapter.py](../src/piper_offload/adapter.py),
[parameter_delta.py](../src/piper_offload/parameter_delta.py), and
[parameter_value.py](../src/piper_offload/parameter_value.py).

## Broadcast additive updates

Activation-scoped adapters and permanent `merge_adapter()` use standard PyTorch
broadcasting for additive updates to plain floating-point parameters, excluding
plain float8. Each dense delta and each LoRA product `B @ A` must broadcast to
the existing target shape: `torch.broadcast_shapes(update_shape, target_shape)`
must equal `target_shape`. Incompatible shapes propagate PyTorch's `RuntimeError`;
broadcasts that would expand the target raise `ValueError`. Both fail during
preflight, before any permanent merge mutates weights.

Dimensions align from the right; matching sizes, singleton expansion, and
missing leading dimensions follow PyTorch's rules. There is no extra
restriction on matrix or feature dimensions. For example:

| Update shape | Target shape | Result |
|---|---|---|
| `[out, in]` | `[heads, out, in]` | Shared update for every head |
| `[1, in]` | `[heads, out, in]` | Shared update for every head and output row |
| `[out]` | `[heads, out]` | Shared bias delta |
| `[]` | Any shape | Scalar dense delta |
| `[out, in]` with `out > 1` | `[1, in]` | Rejected: would expand the target |

LoRA factors remain 2D with compatible rank dimensions. Different contributions
to one target may have different broadcastable shapes, including mixed LoRA and
dense updates. Factors and dense sources remain immutable; callers need not
repeat or pre-scale checkpoint tensors. Broadcasting does not require a separate
update copy for every target head.

Complete parameter values require **exact full-shape matching**. Built-in
quantized and DTensor merge paths currently require exact full-shape updates,
and `FileBackedTensor` factors or dense deltas support `Replicate()`, contiguous
`Shard(0)` (plus rank-1 `Shard(1)` `lora_A` and single-row `(1, cols)`
`Shard(1)` dense deltas) DTensors while non-contiguous sharded `DTensor`
localization (such as `Shard(1)` with rank > 1 or multi-row dense deltas)
currently raises `NotImplementedError`; custom tensor adapters can explicitly
opt into broadcast merges. See [formats](formats.md).

## Accumulation and rounding

Activation-scoped adapters require CUDA and apply updates after each
host-to-device load (LoRA factors, dense deltas, and complete meta parameter
values, subject to format capabilities).

Sources are staged in the target's compute dtype. Plain merge arithmetic keeps
that dtype even inside an autocast context; low-precision sources are not
promoted to a higher dtype for staging. PyTorch kernels determine internal
accumulation precision.

Broadcast LoRA products round before addition, so broadcast merges need not be
bit-identical to separate per-head fused `addmm_` calls. Combining several
updates can also round differently from applying each separately. Merging
low-precision heads before averaging need not match adding a shared delta after
averaging, and adapter ordering does not promise bit-identical sums. The
arithmetic and staging details belong to
[the tensor adapters](../src/piper_offload/tensor_adapters.py) and
[parameter updates](../src/piper_offload/_parameter_update.py).

Quantized merges are lossy. Piper combines contributions to a target before one
re-encoding, including LoRA terms when a dense delta is present. Stochastic
rounding is enabled by default to avoid systematically losing sub-step updates;
pass `stochastic_rounding=False` to `cache.use()` for round-to-nearest instead.
Sampling does not consume PyTorch's global RNG. Repeated streamed merges use
fresh deterministic samples derived from the target and merge count; matching
seeds do not promise identical bytes across different backend implementations.

## Populate optional meta parameters

Complete values let a model declare an optional weight without allocating a
base tensor. For example, a factory can create
`nn.Linear(4, 3, bias=False, device="meta").requires_grad_(False)` and an
`AdapterSpec` can supply `{"weight": torch.randn(3, 4)}`. Select that adapter
in a CUDA activation to materialize the weight.

The target must be a frozen, plain floating-point meta parameter of the same
logical shape. It supplies the name, shape, and alias group; the value supplies
the active dtype and representation. Values cannot replace existing physical
model parameters or compete with another active value.

A value from one adapter can supply the base for LoRA and dense deltas from
other active adapters targeting the same parameter name:

```text
active parameter = value_scale * supplied_value
                 + sum(strength_j * (scaling_j * B_j @ A_j + dense_j))
```

Each delta keeps its own adapter strength and intrinsic LoRA scaling. Those
strengths do not scale the supplied value. The order of adapters does not
choose the value owner; multiple active values are an error. Continue using
one name for a tied parameter across all adapters. Within one adapter, a
parameter entry remains either a complete value or an additive delta; supplying
both for that parameter is rejected.

Updates are validated against the supplied representation before application.
The same [broadcasting rules](#broadcast-additive-updates) apply to these deltas;
the supplied value itself must still match the complete target shape.
An active delta with no active value cannot materialize a meta parameter,
including when the value's adapter has zero strength. It raises by default;
the [partial-target policy](#target-names-and-update-types) allows it to be skipped.

An architecture can share one immutable update between an ordinary head and an
optional head bank without duplicating or expanding its factors:

```python
adapter = Adapter(
    {"proj_out.weight": head_delta, "pdd_video_proj.weight": head_delta},
    allow_partial_targets=True,
)
```

Here `head_delta` is a `ParameterDelta`. The optional target receives its update
whenever the model or another active adapter supplies its base. Sharing the
update does not tie the model parameters.

An unpopulated placeholder consumes no host backing and receives no storage of
its own. The caller must avoid executing any path that needs it. Deactivation
restores the meta parameter.

Values remain unchanged at any nonzero adapter strength by default. Opt into
scaling with `AdapterSpec(scale_parameter_values=True)`, or per target with
`ParameterValue.from_tensor(..., scale_with_strength=True)`. Zero-strength
adapters remain inactive under either policy.

A value can use any supported physical representation with a floating compute
dtype and compatible logical shape, including representations without additive
merge support. Exact copying
does not require additive merge support.
LoRA-only contributions require factorized merge support, including when the
supplied value is scaled. Value-only scaling and compositions containing dense
deltas require dense merge support. Scaling and additive contributions combine
before one terminal encoding. Arithmetic follows the representation's compute
dtype and backend accumulation; see [accumulation and rounding](#accumulation-and-rounding).

`dtype=` casts in-memory dense adapter inputs; `FileBackedTensor` inputs and
prequantized values must already have that compute dtype because capture does
not read file payloads or re-encode quantized storage. Requantize them before
capture if a different compute dtype is needed.

Callers own numerical validity: Piper checks representation structure, shape,
dtype, and capabilities, but does not scan tensor payloads for NaN or infinity.
Scalar strengths are finite-checked.

## Make an application permanent

Use `merge_adapter()` on an unbound model before handing it to a cache when the
adapter should become part of its host weights (models or submodules owned by a
live `ModelOffloader` raise `ValueError`). Continuing with the factories above:

```python
from piper_offload import Adapter, merge_adapter

model = make_model()
adapter = Adapter.from_state_dict(make_adapter_state())
modified = merge_adapter(model, [(adapter, 0.8)])
```

The return value counts unique modified parameters. An empty request or one
with only zero strengths returns `0` before walking the model.

The operation validates active names, shapes, and capabilities and prepares
replacement weights before the first write. Target parameters (and every tied
alias) must be frozen (`requires_grad=False`). When the tensor adapter exposes
writable storage, Piper updates it in place. A mapped target gets owned backing
under every tied name. Meta targets become independent frozen CPU parameters
with their aliases preserved.

Permanent merge accepts the same cross-adapter composition, strength,
partial-target, and rounding policies. Quantized support follows the [format matrix](formats.md), except
that packed GGUF and trellis-coded sources can only be merged during activation. See
[merge.py](../src/piper_offload/merge.py) for the function contract and
[lora.py](../src/piper_offload/lora.py) for factor data types.
