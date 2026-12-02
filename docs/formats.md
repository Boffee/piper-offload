# Weight formats

Piper Offload manages capture, movement, and reconstruction of each supported
weight representation. Offloading a format does not imply that it supports
additive updates. See [adapters](adapters.md) for applying LoRA, dense deltas,
and optional `meta` weights, [streaming](streaming.md) for execution modes, and the
[README](../README.md) for the starting point.

## Choose a supported representation

`piper-kernels[triton]>=0.9.0rc2,<0.10` is a core dependency, so all
`piper_kernels.weights.QuantizedWeight` weight classes (`PiperNVFP4Tensor`,
`ConvRotInt8Tensor`, `ConvRotNVFP4Tensor`, `ConvRotTrellisTensor`, `GgufTensor`,
and future subclasses) are supported out of the box without optional extras.
The supported dependency ranges are maintained in [pyproject.toml](../pyproject.toml).
Native execution still requires the format's compatible hardware and PyTorch stack.

On Linux, install the CUDA or ROCm PyTorch build, which supplies its matching
`triton` or `triton-rocm` package. On 64-bit Windows, `piper-kernels[triton]`
installs the matching `triton-windows` package alongside PyTorch 2.15. Piper
Kernels owns execution, transcoding, and merge kernels for its `QuantizedWeight`
classes; GGUF and trellis transcoding to ConvRot INT8 require Triton (with no
fallback), whereas direct `ConvRotTrellisTensor` execution uses Triton for fast
GPU execution and falls back to Piper Kernels' portable reference otherwise.
Windows GPU execution requires Windows 10 or 11, a supported GPU with a current
driver, and the Visual C++ Redistributable for Visual Studio 2015–2022. For
NVIDIA, `triton-windows` bundles the CUDA toolchain and TinyCC, so no separate
CUDA toolkit or Visual Studio installation is required for eager GPU execution;
for AMD, use TheRock's Windows ROCm PyTorch build and its matching GPU device
packages.

| Weight representation | LoRA merge | Dense / mixed merge |
|---|---|---|
| Plain floating point, excluding plain float8 | Native | Native |
| Piper NVFP4 | Yes, 2-D contiguous matrices | Yes, 2-D contiguous matrices |
| Piper ConvRot INT8 | Yes, 2-D matrices only | Yes, 2-D matrices only |
| Piper ConvRot NVFP4 | Yes, 2-D layout restrictions | Yes, 2-D layout restrictions |
| Piper ConvRot Trellis (`ConvRotTrellisTensor`) | No (direct) / Activation only (`active_type=ConvRotInt8Tensor`) | No (direct) / Activation only (`active_type=ConvRotInt8Tensor`) |
| Packed GGUF (`GgufTensor` → `ConvRotInt8Tensor`) | Activation only | Activation only |
| Other Piper `QuantizedWeight` subclasses | Declared by `QuantizedWeight.capabilities` | Declared by `QuantizedWeight.capabilities` |

Plain float8 storage can move but is not an additive merge target.

[Broadcast additive updates](adapters.md#broadcast-additive-updates) are
supported by plain floating-point targets, excluding plain float8. Quantized
formats require each source update to match the full logical target shape and
reject broadcast requests during preflight.

Quantized additive merges recompute data-dependent weight scales and preserve
activation calibration metadata. Optimized merges keep source scaling and
addition in FP32 until the terms are combined, avoiding intermediate overflow
or loss of small residuals. All merge-capable built-in quantized formats support
stochastic rounding. See [adapter rounding](adapters.md#accumulation-and-rounding)
for configuration and reproducibility.

## Layout limits

All `piper_kernels.weights.QuantizedWeight` subclasses require contiguous,
untransposed storage; transposed `QuantizedWeight` tensors reject both offload
capture and additive merges with `NotImplementedError` (from `as_storage()`).
`PiperNVFP4Tensor`, `ConvRotInt8Tensor`, and `ConvRotNVFP4Tensor` support
in-place LoRA (`addmm_`) and dense (`add_`) merges on contiguous 2-D matrices;
3-D `(E, M, K)` MoE `PiperNVFP4Tensor` weights and 5-D Conv3D
`ConvRotInt8Tensor` weights (`[out, in, 3, 3, 3]`) move for inference without
additive merges. `ConvRotTrellisTensor` weights and arbitrary custom
`QuantizedWeight` subclasses also move for inference (and can populate `meta`
parameters unmodified at `strength == 1.0`) while rejecting additive merges
cleanly during preflight without mutating weights.

Quantized adapter weights targeting
[optional meta parameters](adapters.md#populate-optional-meta-parameters)
can copy or transcode supported physical representations at `strength == 1.0`
even when additive merge is unavailable. Scaling and mixed-update requirements
belong to the
[meta materialization contract](adapters.md#populate-optional-meta-parameters).

## Format details

**Piper Quantized Weights (`QuantizedWeight`).** One unified host path
([_host_weights.py](../src/piper_offload/_host_weights.py) +
[quantized_checkpoint_tensor.py](../src/piper_offload/quantized_checkpoint_tensor.py))
handles every `piper_kernels.weights.QuantizedWeight` subclass uniformly via the
`as_storage()` / `from_storage(tensors, metadata)` storage contract:

- **Piper NVFP4 (`PiperNVFP4Tensor`).** Preserves packed elements, block scales,
  block layout, 128x4 swizzle configuration, `high_first` packing order, optional
  global `per_tensor_scale` (scalar or per-expert `(E, 1, 1)`), and optional
  `act_per_tensor_scale` metadata across 2-D linear and 3-D `(E, M, K)` MoE
  weights, with 2-D `addmm_` / `add_` updates.
- **Piper ConvRot INT8 (`ConvRotInt8Tensor`).** Retains rotation groups and
  optional static `act_per_tensor_scale` across 2-D matrices (merge-capable) and
  5-D Conv3D `[out, in, 3, 3, 3]` weights (inference-only).
- **Piper ConvRot NVFP4 (`ConvRotNVFP4Tensor`).** Preserves ConvRot rotation
  groups and NVFP4 packing/swizzle/scale metadata on 2-D matrices, with 2-D
  `addmm_` / `add_` updates.
- **Piper ConvRot Trellis (`ConvRotTrellisTensor`).** Moves packed 2–6 bpw
  matrices—both uniform `[out, blocks, bytes_per_block]` and variable-row
  1-D `bitstreams` with `row_widths` and optional `act_per_tensor_scale`—directly
  across CPU and GPU for inference, or transcodes on GPU activation to
  `ConvRotInt8Tensor` when wrapped in `QuantizedCheckpointTensor(..., active_type=ConvRotInt8Tensor)`.
- **Packed GGUF (`GgufTensor`).** Keeps packed GGUF bytes on host or disk and
  transcodes on GPU activation to `ConvRotInt8Tensor` via `QuantizedWeight`'s
  `default_active_type` / `empty_active()` / `transcode_into()` contract.
- **Custom `QuantizedWeight` subclasses.** Any subclass implementing
  `as_storage()` / `from_storage()` and `QuantizedWeight` capabilities,
  device/copy, or transcode ops automatically offloads (and transcodes on GPU
  activation when `default_active_type` or `QuantizedCheckpointTensor.active_type` differs
  from the storage class) without registering a separate offload adapter.
- **Quantized checkpoint tensors ([quantized_checkpoint_tensor.py](../src/piper_offload/quantized_checkpoint_tensor.py)).**
  `QuantizedCheckpointTensor(wrapper_type, storage, metadata, logical_shape=None, *, active_type=None)`
  passes `FileBackedTensor` or RAM storage slots into `ModelStore.from_state_dict()` and
  `Adapter.from_state_dict()` without reading or reconstructing quantized tensors
  until activation or explicit CPU extraction (`read_cpu(max_bytes=...)`). Its
  canonical `.shape` and resolved `.active_type` attributes match runtime metadata,
  `narrow(0, start, length)` / `split(sizes, dim=0)` slice contiguous rows in
  metadata via `QuantizedWeight.row_slice_plan()`, and any `cpu_validated_slots`
  (such as variable-row trellis `row_widths`) are validated before GPU transcoding
  or CPU extraction.

Use the `CheckpointTensor` protocol in converters that need a weight's logical
`shape`, `dtype`, `ndim`, `numel()`, stored `nbytes`, `narrow(0, start, length)`,
and `split(sizes, dim=0)`. For example,
`q, k, v = weight.split((q_rows, k_rows, v_rows), dim=0)` and
`q = weight.narrow(0, 0, q_rows)` work identically with a dense PyTorch tensor or
either checkpoint descriptor. For `split()`, sizes must cover all rows.
For packed weights, the format's row layout determines which boundaries are
valid. Swizzled NVFP4, for example, requires 128-row alignment at interior cuts.
A narrow or split preserves the packed representation and may read small layout
fields such as Trellis row widths.

## Load a GGUF checkpoint

`LazyStateDict.open()` reads little-endian GGUF versions 2 and 3 without
creating memory mappings or retaining open file descriptors. Iterate or call
`keys()` to list every name. Looking up an unsupported encoding or a valid packed
layout with the wrong rank or zero columns raises `CheckpointError`. Other
weights in the file remain accessible. GGUF `metadata()` returns `None`.

To inspect a supported weight without loading its bytes into RAM:

```python
from piper_offload import LazyStateDict

state_dict = LazyStateDict.open("model.gguf")
weight = state_dict["weight"]
print(weight.shape, weight.nbytes)
```

For a quantized weight, `state_dict[name]` returns a `QuantizedCheckpointTensor` backed by
`piper_kernels.weights.gguf.GgufTensor` whose `shape` describes the logical
weight, `nbytes` measures its packed checkpoint storage, and `storage["packed"]`
is the handle-free `FileBackedTensor` of packed bytes.
Plain F32, F16, and BF16 entries return `FileBackedTensor` descriptors. Pass entries
directly to `ModelStore.from_state_dict()` to keep weights handle-free and lazy
on disk, or call `weight.read_cpu(max_bytes=...)` when you need an explicit CPU
`GgufTensor` or tensor. Encoded rows must remain intact when splitting or
regrouping weights; `weight.narrow(0, start, length)` and
`weight.split(sizes, dim=0)` slice contiguous rows in metadata without reading
disk. See [memory](memory.md) for handle-free checkpoint loading and transfer
controls.

`GgufTensor` weights require CUDA activation to execute (transcoding into
`ConvRotInt8Tensor`); `requires_activation(weight)` lets loaders detect this on
both handle-free `QuantizedCheckpointTensor` descriptors and live `GgufTensor`
parameters.
Host backing stays packed; active weights use BF16 `ConvRotInt8Tensor` without
allocating a full dense weight during conversion, sharing VRAM pool slots with
other GGUF encodings, transcoded trellis weights, and native `ConvRotInt8Tensor`
weights of the same active layout. The logical input width must be divisible by
16.

Direct conversion supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS via the core
`piper-kernels[triton]` dependency (Linux PyTorch supplies its matching Triton;
Windows installs `triton-windows`). LoRA and dense updates apply during CUDA
activation to the active ConvRot target.

## Load trellis-coded weights

Trellis coding stores a ConvRot INT8 matrix at 2 to 6 bits per weight; Piper
Kernels owns the format (`ConvRotTrellisTensor`). Choose direct or transcoded
execution depending on whether weights stay packed on GPU or decode into
`ConvRotInt8Tensor` for LoRA / dense activation merges:

- **Direct `ConvRotTrellisTensor` weights (default).** Assign
  `ConvRotTrellisTensor` parameters directly or wrap their `FileBackedTensor` slots in
  `QuantizedCheckpointTensor(ConvRotTrellisTensor, storage, metadata)` (uniform 2–6 bpw or
  variable-row `row_widths`, with optional FP32 scalar `act_per_tensor_scale`).
  Offload keeps host and device storage packed and supports CPU and CUDA
  execution without activation-time decoding (running via Piper Kernels' Triton
  kernels on GPU when Triton is installed, or its portable reference otherwise).
- **Transcoded `ConvRotTrellisTensor` → `ConvRotInt8Tensor` weights.** Pass
  `active_type=ConvRotInt8Tensor` to
  `QuantizedCheckpointTensor(ConvRotTrellisTensor, storage, metadata, active_type=ConvRotInt8Tensor)`
  when loading through `ModelStore.from_state_dict()` or `Adapter.from_state_dict()`.
  Each CUDA refill validates `row_widths` (when present), stages the packed
  tensors into transient stream-ordered scratch, and transcodes via Triton into
  a reusable `ConvRotInt8Tensor` target (preserving `act_per_tensor_scale` and
  sharing VRAM pool slots across bitrates, block sizes, and row-width
  distributions). LoRA and dense updates apply to the transcoded active target;
  CPU activation is rejected cleanly during preflight.

## Custom formats and multi-GPU relay

A new quantized weight format integrates by implementing
`piper_kernels.weights.QuantizedWeight` (its `as_storage()` / `from_storage()`
storage boundary, `capabilities`, `row_slice_plan()`, and optional transcoding
hooks) in Piper Kernels; Offload handles all subclasses automatically via
[quantized_checkpoint_tensor.py](../src/piper_offload/quantized_checkpoint_tensor.py)
and [_host_weights.py](../src/piper_offload/_host_weights.py). See
[development](development.md#adding-a-quantized-weight-format) for contributing
changes.

For multi-GPU collective communication,
[communication.py](../src/piper_offload/communication.py) provides both
`LocalRelayGroup` / `LocalRelay` (for single-process multi-GPU threads sharing
one host `ModelStore` and `PinManager`, with direct in-process GPU P2P staging
and automatic pinned-host fallback) and the multi-process `piper_relay`
`ProcessGroup` backend. Block streaming yields host transfers to both via
`foreground_transfer`, as [streaming](streaming.md#yield-to-collectives)
describes.
