# Weight formats

Piper's tensor adapters manage capture, movement, and reconstruction of each
supported weight representation. Offloading a format does not imply that it
supports additive updates. See [adapters](adapters.md) for applying
LoRA, deltas, and complete values, [streaming](streaming.md) for execution modes,
and the [README](../README.md) for the starting point.

## Choose a supported representation

The table lists the extras required to execute each representation. Reading a
GGUF checkpoint with `LazyStateDict` requires only the base install.
`piper-kernels>=0.9.0rc2,<0.10` is a core dependency, so all
`piper_kernels.weights.QuantizedWeight` weight classes (`PiperNVFP4Tensor`,
`ConvRotInt8Tensor`, `ConvRotNVFP4Tensor`, `ConvRotTrellisTensor`, and future
subclasses) are supported out of the box without optional extras. Install
`piper-offload[all]` for every optional integration. The supported dependency
ranges are maintained in [pyproject.toml](../pyproject.toml). Native execution still requires the
format's compatible hardware and PyTorch stack.

On Linux, PyTorch supplies its matching CUDA or ROCm Triton; the composable
`triton` extra adds `triton-windows` on 64-bit Windows. Piper Kernels owns
execution, transcoding, and merge kernels for its `QuantizedWeight` classes;
GGUF and trellis transcoding to ConvRot INT8 require Triton (with no fallback),
whereas direct `ConvRotTrellisTensor` execution works without Triton via Piper
Kernels' portable reference and uses Triton for fast GPU execution (install
`piper-offload[triton]` on Windows). Windows GPU execution
requires Windows 10 or 11, a supported NVIDIA GPU and current driver, and the
Visual C++ Redistributable for Visual Studio 2015–2022. A separate CUDA toolkit
or Visual Studio installation is not required for eager GPU execution.

| Weight representation | Extra | LoRA merge | Dense / mixed merge |
|---|---|---|---|
| Plain floating point, excluding plain float8 | None | Native | Native |
| Piper NVFP4 | None | Yes, 2-D contiguous matrices | Yes, 2-D contiguous matrices |
| Piper ConvRot INT8 | None | Yes, 2-D matrices only | Yes, 2-D matrices only |
| Piper ConvRot NVFP4 | None | Yes, 2-D layout restrictions | Yes, 2-D layout restrictions |
| Piper ConvRot Trellis (`ConvRotTrellisTensor`) | None (`triton` for fast GPU) | No (direct) / Activation only (`active_type=ConvRotInt8Tensor`) | No (direct) / Activation only (`active_type=ConvRotInt8Tensor`) |
| Packed GGUF (`GgufTensor` → `ConvRotInt8Tensor`) | `gguf` | Activation only | Activation only |
| Other Piper `QuantizedWeight` subclasses | None | Declared by `QuantizedWeight.capabilities` | Declared by `QuantizedWeight.capabilities` |
| DTensor | Depends on local shard | Delegates to local adapter | Delegates to local adapter |

Plain float8 storage can move but is not an additive merge target.

[Broadcast additive updates](adapters.md#broadcast-additive-updates) are
supported by plain floating-point targets, excluding plain float8. Built-in
quantized and DTensor adapters require each source update to match the full
logical target shape and reject broadcast requests during preflight.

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
`QuantizedWeight` subclasses also move for inference (and accept unscaled
complete parameter values via `ParameterValue`) while rejecting additive merges
cleanly during preflight without mutating weights.

Complete [parameter values](adapters.md#populate-optional-meta-parameters)
can copy supported physical representations even when additive merge is
unavailable. Scaling and mixed-update requirements belong to the
[composition contract](adapters.md#populate-optional-meta-parameters).

## Format details

**Piper Quantized Weights (`QuantizedWeight`).** One stateless adapter
([piper_quantized_adapter.py](../src/piper_offload/piper_quantized_adapter.py))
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
  until activation or explicit CPU extraction. `QuantizedCheckpointTensor.slice_rows(start, end)`
  slices contiguous rows in metadata via `QuantizedWeight.row_slice_plan()`, and
  any `cpu_validated_slots` (such as variable-row trellis `row_widths`) are
  validated before GPU transcoding or CPU extraction.

Use the `CheckpointTensor` protocol in converters that need a weight's logical
`shape`, `dtype`, and `split(sizes, dim=0)`. For example,
`q, k, v = weight.split((q_rows, k_rows, v_rows), dim=0)` works with a dense
PyTorch tensor or either checkpoint descriptor. The sizes must cover all rows.
For packed weights, the format's row layout determines which boundaries are
valid. Swizzled NVFP4, for example, requires 128-row alignment at interior cuts.
A split preserves the packed representation and may read small layout fields
such as Trellis row widths.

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
`piper_kernels.weights.gguf.GgufTensor` whose `shape` (`logical_shape`)
describes the logical weight, `nbytes` measures its packed checkpoint storage,
and `storage["packed"]` is the handle-free `FileBackedTensor` of packed bytes.
Plain F32, F16, and BF16 entries return `FileBackedTensor` descriptors. Pass entries
directly to `ModelStore.from_state_dict()` to keep weights handle-free and lazy
on disk, or call `weight.read_cpu()` / `state_dict.read_tensor(name, max_bytes=...)`
when you need an explicit CPU `GgufTensor` or tensor. Encoded rows must remain
intact when splitting or regrouping weights; `QuantizedCheckpointTensor.slice_rows(start, end)`
slices contiguous rows in metadata without reading disk. See [memory](memory.md)
for handle-free checkpoint loading and transfer controls.

`GgufTensor` weights require CUDA activation to execute (transcoding into
`ConvRotInt8Tensor`); `requires_activation(parameter)` lets loaders detect this.
Host backing stays packed; active weights use BF16 `ConvRotInt8Tensor` without
allocating a full dense weight during conversion, sharing VRAM pool slots with
other GGUF encodings, transcoded trellis weights, and native `ConvRotInt8Tensor`
weights of the same active layout. The logical input width must be divisible by
16.

Direct conversion supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, and IQ4_XS. The `gguf` extra adds Triton
(on Windows; Linux PyTorch supplies Triton) alongside the core `piper-kernels`
dependency for this conversion. LoRA and dense updates apply to the
active ConvRot target; permanent merge cannot modify the packed GGUF source.

## Load trellis-coded weights

Trellis coding stores a ConvRot INT8 matrix at 2 to 6 bits per weight; Piper
Kernels owns the format (`ConvRotTrellisTensor`). Choose direct or transcoded
execution depending on whether weights stay packed on GPU or decode into
`ConvRotInt8Tensor` for LoRA / dense activation merges:

- **Direct `ConvRotTrellisTensor` weights (default).** Assign
  `ConvRotTrellisTensor` parameters directly or wrap their `FileBackedTensor` slots in
  `QuantizedCheckpointTensor(ConvRotTrellisTensor, storage, metadata)` (uniform 2–6 bpw or
  variable-row `row_widths`, with optional FP32 scalar `act_per_tensor_scale`).
  `PiperQuantizedAdapter` keeps host and device storage packed, supports CPU and
  CUDA execution without activation-time decoding (running via Piper Kernels'
  Triton kernels on GPU when Triton is installed, or its portable reference
  otherwise), and supports 2-D DTensor `Shard(0)` / `Shard(1)` projection.
- **Transcoded `ConvRotTrellisTensor` → `ConvRotInt8Tensor` weights.** Pass
  `active_type=ConvRotInt8Tensor` to
  `QuantizedCheckpointTensor(ConvRotTrellisTensor, storage, metadata, active_type=ConvRotInt8Tensor)`
  when loading through `ModelStore.from_state_dict()` or `Adapter.from_state_dict()`.
  Each CUDA refill validates `row_widths` (when present), stages the packed
  tensors into transient stream-ordered scratch, and transcodes via Triton into
  a reusable `ConvRotInt8Tensor` target (preserving `act_per_tensor_scale` and
  sharing VRAM pool slots across bitrates, block sizes, and row-width
  distributions). LoRA and dense updates apply to the transcoded active target;
  CPU activation and permanent additive/scaled merges are rejected cleanly
  during preflight.

## DTensor and custom formats

DTensor support composes a distributed wrapper with the adapter for its local
shard. It targets frozen inference with ordinary `Replicate` and contiguous
`Shard` placements across 1D and N-D CPU or CUDA/HIP `DeviceMesh` topologies.
When binding an unsharded `ModelStore` onto a `DTensor`-sharded shell, plain
strided weights project zero-copy local views for any `Replicate` or contiguous
`Shard(dim)` placement. Non-`nn.Parameter`-subclass quantized weights whose
tensor subclass supports `DTensor` wrapping (`QuantizedWeight` subclasses:
`PiperNVFP4Tensor`, `ConvRotInt8Tensor`, `ConvRotNVFP4Tensor`,
`ConvRotTrellisTensor`, and custom `QuantizedWeight` subclasses) project
zero-copy for all-`Replicate` targets. For `Shard(dim)`
placements across 1D and N-D `DeviceMesh` shells, zero-copy or sharded host projection supports
Piper `PiperNVFP4Tensor` (2-D linear and 3-D `(E, M, K)` MoE tensors when column
shards align to `block_size=16`, and for 128x4 swizzled scales when row shards
align to 128 rows and column shards align to 64 columns with final tail-block
allowance; 3-D `(E, M, K)` pads each expert's 128-row tiles independently,
narrows per-expert `(E, 1, 1)` `per_tensor_scale` zero-copy, and replicates
scalar global and activation scales), 2-D Piper `ConvRotInt8Tensor` (`Shard(0)`
on any non-empty split; `Shard(1)` when shard offset and local width are aligned
to `group_size`, preserving optional scalar `act_per_tensor_scale`), 2-D
Piper `ConvRotNVFP4Tensor` (`Shard(0)` on any non-empty split when unswizzled or
aligned to 128 rows with tail-block allowance when 128x4 swizzled, and
`Shard(1)` aligned to `block_size=16` and rotation `group_size` plus 64-col
swizzle alignment with tail-block allowance when 128x4 swizzled, preserving
optional scalar global and activation scales), and 2-D Piper `ConvRotTrellisTensor`
(`Shard(0)` zero-copy on any non-empty split for both uniform bitstreams and
variable-row `row_widths` via `trellis_row_shard_byte_range`, and `Shard(1)`
aligned to both `block_size` and rotation `group_size`—zero-copy on uniform
bitstreams and per-rank re-packed via `shard_quantized_weight` on variable-row
`row_widths`). Formats without shard projection
(5-D Conv3D `ConvRotInt8Tensor`, non-2-D `ConvRotNVFP4Tensor` / `ConvRotTrellisTensor`,
and arbitrary custom `QuantizedWeight` subclasses), empty,
misaligned, or transposed quantized shards, and `DTensor`-incompatible tensor
subclasses are rejected cleanly with `layout mismatch` during bind preflight.
For handle-free `FileBackedTensor` and `QuantizedCheckpointTensor` sources, DTensor projection
supports all-`Replicate` and contiguous `Shard(0)` placements (including
`GgufTensor` via `row_slice_plan()`, direct and transcoded variable-row
`ConvRotTrellisTensor` `Shard(0)` by reading only the small `row_widths` vector
at bind, plus contiguous `Shard(0)` dense deltas / LoRA `B` and rank-1 `Shard(1)`
LoRA `A` `FileBackedTensor` localization), keeping file-backed resting shell
parameters on `meta`; non-contiguous `FileBackedTensor` `Shard(dim > 0)` placements
and `GgufTensor` `Shard(1)` projections are rejected cleanly with
`layout mismatch` during bind preflight without reading weight payloads. For RAM-backed non-canonical projected
quantized shards (such as `Shard(1)` or non-contiguous swizzled 512-byte
tile-grid slices), host storage keeps zero-copy host views under the single
store allocation (with variable-row `ConvRotTrellisTensor` `Shard(1)` repacking
rank-local bitstreams), reports `requires_activation(param) == True` while
resting on CPU (disallowing direct CPU execution and permanent `merge_adapter`
updates; bound `ModelOffloader` shells also reject `merge_adapter` regardless
of placement), allocates contiguous per-rank device buffers (expanding
tile-grid scale views back to contiguous swizzled shapes) preserving block-pool
compatibility across streaming refills
on CUDA activation, and supports active LoRA and dense adapter merges on CUDA for
merge-capable formats (`PiperNVFP4Tensor`, `ConvRotInt8Tensor`,
`ConvRotNVFP4Tensor`); uniform `ConvRotTrellisTensor` `Shard(1)` remains
non-mergeable (in `RowwiseParallel` layers, bias-free `nn.Linear` avoids PyTorch DTensor's
linear decomposition falling back to all-gathering `Shard(1)` quantized weights). Each
rank selects its portion of plain host-backed LoRA factors or dense deltas
before staging; merging requires no collective. Full adapter tensors remain in
host memory. DTensor adapter factors and deltas, and `DTensor` registered
buffers against plain buffer stores, are not accepted. Local shards must carry their tensor
representation independently of an `nn.Parameter` wrapper.
See [dtensor_adapter.py](../src/piper_offload/dtensor_adapter.py) for supported
host projections and reconstruction.

For experimental DTensor execution, [communication.py](../src/piper_offload/communication.py)
documents `piper_relay` collectives through host memory,
[sequential.py](../src/piper_offload/sequential.py) documents `SequentialExecutor`
for two ranks sharing one process and GPU, and
[parallel.py](../src/piper_offload/parallel.py) documents `ParallelExecutor`
and the `piper_parallel` backend for concurrent multi-rank execution over CPU,
direct CUDA peer copies, and bounded host-staged transfers. Their docstrings
cover setup and execution contracts. Block streaming yields host transfers to
`piper_relay` collectives and CUDA `ParallelExecutor` transfers via
`foreground_transfer`, as [streaming](streaming.md#yield-to-collectives)
describes; `SequentialExecutor` does not coordinate ordinary offloader
scheduling.

A new quantized weight format integrates by implementing
`piper_kernels.weights.QuantizedWeight` (its `as_storage()` / `from_storage()`
storage boundary, `capabilities`, `row_slice_plan()`, and optional transcoding
hooks) in Piper Kernels; `PiperQuantizedAdapter` handles all subclasses
automatically without separate offload adapter registration. The built-in
adapter contracts live in
[tensor_adapters.py](../src/piper_offload/tensor_adapters.py),
[piper_quantized_adapter.py](../src/piper_offload/piper_quantized_adapter.py),
and [dtensor_adapter.py](../src/piper_offload/dtensor_adapter.py);
see [development](development.md) for contributing changes.
