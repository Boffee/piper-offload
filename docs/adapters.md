# Applying adapters

An `Adapter` is reusable host state containing LoRA factors, full-rank additive
deltas, quantized weights for `meta` parameters, or a combination.
`Adapter.from_state_dict()` accepts the same `Mapping[str, StateDictValue]` as
`ModelStore.from_state_dict()`. LoRA factors and plain dense deltas accept
frozen plain PyTorch tensors or `FileBackedTensor` descriptors; bare parameter
entries targeting `meta` parameters also accept supported `QuantizedWeight`
tensors and `QuantizedCheckpointTensor` descriptors. Apply adapters for one
CUDA model activation through `ModelCache.use()` or `ModelOffloader.activate()`.

This guide covers targeting, per-path strengths, `meta` materialization, and
rounding. See [models](models.md) for cache lifetime, [formats](formats.md) for
quantized capabilities, and the [README](../README.md) for an overview.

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

`adapter_strengths` defaults to `1.0` per adapter. When supplied, its length
must match `adapter_specs`. Entries are ordered contributions: repeating an
adapter applies it again at that occurrence's strength.

## Per-path strengths

Each entry in `adapter_strengths` is an `AdapterStrength` (`float | Mapping[str, float]`):

- A scalar `float` applies uniformly to every target in that adapter. `0.0`
  disables the entry; `ModelCache` does not build or lease its resource.
- A `Mapping[str, float]` selects strength per parameter by **longest
  `.`-delimited segment prefix match** (exact parameter name > submodule path
  > block path > `""` default). Unmatched paths resolve to `0.0` and are
  skipped—including skipping absent targets on strict adapters and leaving
  `meta` targets unpopulated. A mapping whose values are all `0.0` (or empty)
  likewise skips building and leasing the adapter.

```python
with cache.use(
    model_spec,
    device="cuda",
    adapter_specs=[adapter_spec],
    adapter_strengths=[{
        "": 1.0,                       # default for all other parameters
        "transformer_blocks.0": 0.5,   # block 0 only (does not match transformer_blocks.01)
        "transformer_blocks.0.attn.weight": 0.0,  # disable one parameter
    }],
) as model:
    ...
```

Path keys must be `""` or dotted attribute paths without blank or
whitespace-padded segments (for example, `".attn"`, `"a..b"`, and `"a. b"` are
rejected). All strengths must be finite real numbers (booleans are rejected).

## Target names and update types

State-dict keys must already use the model's parameter paths. Piper does not
strip checkpoint prefixes, insert PEFT `.base_layer` segments, or parse
ComfyUI `.diff` / `.diff_b` conventions. Remap those keys and remove checkpoint
metadata before constructing the adapter.

Only three suffixes are reserved for LoRA inputs; every other key is treated
verbatim as an exact model parameter name:

| State-dict entry | Meaning |
|---|---|
| `projection.lora_A.weight` and `projection.lora_B.weight` | Paired low-rank factors targeting `projection.weight`; shapes are `(rank, in_features)` and `(out_features, rank)` |
| `projection.alpha` | Optional scalar giving that pair an intrinsic `alpha / rank` scale; requires the pair |
| Any other exact parameter name (e.g. `projection.weight`, `projection.bias`) | Full-rank additive delta (`torch.Tensor` or `FileBackedTensor`) or quantized weight (`QuantizedCheckpointTensor` / `QuantizedWeight`, valid for `meta` parameters) |

Because bare parameter names never collide with the reserved LoRA suffixes, one
adapter can supply both LoRA factors and a dense delta for the same parameter.
For one target, the effective additive update is:

```text
param_strength * ((alpha / rank) * B @ A + dense)
```

using whichever terms are present (`alpha / rank` defaults to `1.0` when
`.alpha` is omitted; `param_strength` is applied post-alpha). Keeping `.alpha`
separate preserves handle-free `FileBackedTensor` and non-resizable factor
storage that eager host-side arithmetic would replace.

Unknown active targets raise by default. Set
`AdapterSpec(allow_partial_targets=True)` when one checkpoint intentionally
spans separately loaded or optional model components. Missing names are
ignored; if every target is ignored or resolves to `0.0`, activation is a valid
no-op (and does not require CUDA).

Use one target name per tied parameter across all active adapters. The update
reaches every alias; targeting multiple names for the same shared parameter
raises during preflight.

An `AdapterSpec` factory returns the same mapping that
`Adapter.from_state_dict()` accepts. Construction validates all pairings,
types, shapes, dtypes, and `.alpha` metadata before reading any file-backed
`.alpha` scalar (at most 16 bytes) or capturing any tensor, keeping file-backed
factors, deltas, and quantized storage on disk. `dtype=` casts in-memory plain
tensors, whereas `FileBackedTensor` and quantized inputs must already match
`dtype` rather than reading or re-encoding at capture. See
[adapter.py](../src/piper_offload/adapter.py) and
[_merge.py](../src/piper_offload/_merge.py).

## Broadcast additive updates

Activation-scoped adapters use standard PyTorch broadcasting for additive
updates to plain floating-point parameters, excluding plain float8 (including
`meta` parameters materialized from deltas). Each dense delta and each LoRA
product `B @ A` must broadcast to the target shape:
`torch.broadcast_shapes(update_shape, target_shape)` must equal `target_shape`.
Incompatible shapes propagate PyTorch's `RuntimeError`; broadcasts that would
expand the target raise `ValueError`. Both fail during preflight before any GPU
allocation.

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

Quantized targets (both physical base weights and quantized adapter weights on
`meta` parameters) require exact full-shape matching and reject broadcast
requests during preflight. See [formats](formats.md).

## Accumulation and rounding

Activation-scoped adapters require CUDA (unless every active target is skipped
or zero-strength) and apply updates in place after each host-to-device load,
subject to format capabilities.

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
[host weight dispatch](../src/piper_offload/_host_weights.py) and
[merge execution](../src/piper_offload/_merge.py).

Quantized merges are lossy. Piper combines contributions to a target before one
re-encoding, including LoRA terms when a dense delta is present. Stochastic
rounding is enabled by default to avoid systematically losing sub-step updates;
pass `stochastic_rounding=False` to `cache.use()` for round-to-nearest instead.
Sampling does not consume PyTorch's global RNG. Repeated streamed merges use
fresh deterministic samples derived from the target and merge count; matching
seeds do not promise identical bytes across different backend implementations.

## Populate optional meta parameters

A frozen model can declare an optional weight on the `meta` device without
allocating host storage—for example,
`nn.Linear(4, 3, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)`.
During activation, an unpopulated `meta` parameter behaves as **logical zeros**:

- Any active nonzero plain delta—dense, LoRA-only, broadcast, or composed
  across multiple adapters—materializes the `meta` parameter on CUDA from
  logical zeros in the `meta` parameter's `dtype`:

  ```text
  active parameter = sum(strength_j * ((alpha_j / rank_j) * B_j @ A_j + dense_j))
  ```

  When a single active full-shape dense delta has `strength == 1.0`, matches
  `meta.dtype`, and has no LoRA terms, Piper transfers it directly into the
  GPU target with no extra merge kernel.
- A quantized adapter entry (`QuantizedCheckpointTensor` or `QuantizedWeight`)
  may also populate a `meta` parameter of matching logical shape. At most one
  active quantized weight is allowed per target, and quantized adapter weights
  cannot target an existing physical base parameter. At `strength == 1.0` with
  no deltas, the quantized weight transfers or transcodes directly (so formats
  without additive merge support work unmodified); otherwise it composes via:

  ```text
  active parameter = q_strength * q_weight
                   + sum(strength_j * ((alpha_j / rank_j) * B_j @ A_j + dense_j))
  ```

  requiring `addmm_update` for LoRA-only updates or `add_update` for pure scaling
  or dense updates on the active representation.
- Availability is resolved from captured host backing rather than the resting
  shell tensor's device: file-backed base weights keep lightweight `meta`
  wrappers while resting, so plain deltas add onto them and quantized adapter
  weights still reject overwriting them.
- An unpopulated `meta` parameter (no active nonzero contributions) consumes no
  host or GPU storage and allocates no VRAM pool slots. The caller must avoid
  executing any path that needs it. Deactivation restores the `meta` parameter.

Callers own numerical validity: Piper checks representation structure, shape,
dtype, and capabilities, but does not scan tensor payloads for NaN or infinity.
Strengths and `.alpha` scalars are finite-checked.
