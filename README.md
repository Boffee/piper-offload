# Piper Offload

Keep reusable PyTorch models in host memory and move their weights onto a GPU
when needed. Piper Offload manages whole-model uploads when a model fits in
VRAM, and block streaming when it does not. Models and adapters stay cached
between uses, including compatible checkpoint mappings.

Use it for workloads that run several models in sequence or repeatedly reuse
large models. `ModelCache` handles caching and activation; `ModelOffloader`
provides direct control over one model's lifecycle.

## Installation

Requires Python 3.14 or newer and PyTorch 2.15 (plus Triton 3.9 for
`piper-kernels` quantized weight formats and GGUF checkpoints).

```bash
pip install piper-offload
```

The base install includes `piper-kernels` and supports all documented
checkpoint and weight formats without optional extras; plain PyTorch
tensors, safetensors checkpoints, and `MpsWeights` do not require Triton.
See [supported formats](https://github.com/Boffee/piper-offload/blob/main/docs/formats.md)
for platform and backend requirements.

## Quick start

This example runs on CUDA when available and on CPU otherwise. The factory
builds a fresh model; the cache retains it for subsequent uses.

```python
import torch
from torch import nn
from piper_offload import ModelCache, ModelSpec


def build_model():
    return nn.Sequential(
        nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4),
    ).eval().requires_grad_(False)


cache = ModelCache()
spec = ModelSpec(key="example", factory=build_model)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for _ in range(2):
    inputs = torch.randn(1, 8, device=device)
    with cache.use(spec, device=device) as model, torch.inference_mode():
        output = model(inputs)

print(output.shape)  # torch.Size([1, 4])
del model  # release the reference returned by the last use
cache.clear()
```

Each `use()` activates the model and deactivates it on exit. Place inputs on
the compute device yourself. For a model larger than VRAM, configure offloaded
modules with
`ModelSpec(..., config=OffloadConfig(offload_paths=("transformer_blocks",)))`
(optionally with `vram_budget_bytes=...`, or discover paths from an instantiated
model with `auto_offload_paths(model)`); see
[streaming](https://github.com/Boffee/piper-offload/blob/main/docs/streaming.md) for the required model structure.

## Fit and limitations

- Each `ModelSpec` binds one cached model runtime and supports sequential use;
  concurrent replicas via `cache.use()` require separately constructed models
  under distinct keys. To share captured host backing across multiple
  independently bound shells under one cache key, see
  [Share backing across models](https://github.com/Boffee/piper-offload/blob/main/docs/models.md#share-backing-across-models).
- Models and adapters stay cached by default. Set a cache budget to evict
  inactive entries automatically. Host pinning (`max_pinned_bytes`) and Tier 2b
  private overflow (`max_private_bytes`) have separate budgets.
- Models must be frozen (`requires_grad=False`) before capture. Factories
  transfer ownership of compatible CPU storage; do not mutate factory-produced
  tensors afterwards.
- Buffer changes made on CUDA are discarded at deactivation. Models that
  need persistent buffer state across calls require a different arrangement.
- Compilation supports declared inference block forwards.

## Documentation

Both application developers and coding agents can start with the relevant
topic. These links point to `main`; select the matching Git tag when integrating
a pinned release.

| Task | Read |
|---|---|
| Cache models, manage activation, inspect or release resources | [Models](https://github.com/Boffee/piper-offload/blob/main/docs/models.md) |
| Run models larger than VRAM or compile inference blocks | [Streaming](https://github.com/Boffee/piper-offload/blob/main/docs/streaming.md) |
| Apply LoRA, dense deltas, or optional meta weights | [Adapters](https://github.com/Boffee/piper-offload/blob/main/docs/adapters.md) |
| Configure checkpoint backing, host pinning, and two-tier memory | [Memory](https://github.com/Boffee/piper-offload/blob/main/docs/memory.md) |
| Check tensor formats and backend requirements | [Formats](https://github.com/Boffee/piper-offload/blob/main/docs/formats.md) |
| Understand the implementation or contribute changes | [Development](https://github.com/Boffee/piper-offload/blob/main/docs/development.md) |

Contributor instructions are in [AGENTS.md](https://github.com/Boffee/piper-offload/blob/main/AGENTS.md). See
[versioning and releases](https://github.com/Boffee/piper-offload/blob/main/VERSIONING.md) for compatibility policy and
[the changelog](https://github.com/Boffee/piper-offload/blob/main/CHANGELOG.md) for release history.

Licensed under the [Apache License, Version 2.0](https://github.com/Boffee/piper-offload/blob/main/LICENSE).
