# Changelog

All notable changes to Piper Offload are documented here. Versions follow the policy in
[VERSIONING.md](VERSIONING.md).

## [Unreleased]

### Breaking

- Renamed `CheckpointManifest` to `LazyStateDict`, `FileTensor` to `FileBackedTensor`,
  and `QuantizedEntry` to `QuantizedCheckpointTensor`. Both descriptors implement the
  `CheckpointTensor` protocol for logical output-row splits. Use `from_state_dict`
  in place of `from_entries` on `ModelStore` and `Adapter`, and pass
  `state_dict_factory=...` in place of `entries=...` on `ModelSpec`.
- Breaking: Use `piper_offload.StateDictValue` for model and adapter capture in place of
  `ModelEntry`, `AdapterEntry`, or the internal `HostEntry`. Use
  `LoRAFactor.from_tensors()`, `ParameterDelta.from_tensors()`, and
  `ParameterValue.from_tensor()` for both in-memory and file-backed inputs.
  These replace the separate `from_entries()` and `from_entry()` constructors.
  The `piper_offload.entries` module moved to
  `piper_offload.quantized_checkpoint_tensor`. The top-level
  `piper_offload.QuantizedCheckpointTensor` import stays the same. Low-level
  capture methods are now `HostParam.capture()` and
  `PiperQuantizedAdapter.capture_checkpoint_tensor()`.
- Collapsed the tensor-adapter hierarchy to a closed built-in set
  (`RegularAdapter`, `PiperQuantizedAdapter`, `DTensorAdapter`):
  - Removed public `register_adapter` and top-level `TensorAdapter` exports;
    custom quantized formats integrate by implementing
    `piper_kernels.weights.QuantizedWeight`.
  - Replaced the 17 capability `Protocol` classes and unused arena/slicing
    adapter helpers (`BufferSpec`, `GpuAllocator`, `ArenaBindableTensorAdapter`,
    `SliceableTensorAdapter`, `RegularAdapter.{gpu_specs,bind_gpu,slice_host}`)
    in `tensor_adapters.py` with a single concrete `TensorAdapter` ABC with
    default optional methods.
  - Folded `structured_adapter.py` (`StructuredHost`, `StructuredGpu`,
    `_ProjectedStructuredShard`) directly into `piper_quantized_adapter.py`
    and removed `StructuredTensorAdapter` and `StructuredSnapshot`.
- Unified GGUF and Trellis offload onto `QuantizedCheckpointTensor` and
  `PiperQuantizedAdapter` over `piper-kernels`' `QuantizedWeight` contract
  (`GgufTensor`, `ConvRotTrellisTensor`, `WeightCapabilities`,
  `default_active_type`, `empty_active()`, `transcode_into()`,
  `row_slice_plan()`, `cpu_validated_slots` / `validate_cpu_slots()`):
  - Removed `GgufEntry`, `GgufParameter`, `GgufAdapter`, `TrellisEntry`,
    `TrellisParameter`, `TrellisAdapter`, and `_convrot_int8_source.py`.
  - `LazyStateDict.open("*.gguf")` now returns
    `QuantizedCheckpointTensor(GgufTensor, ...)` for quantized tensors (and `FileBackedTensor`
    for plain floats); `QuantizedCheckpointTensor.slice_rows(start, end)` provides
    logical row slicing for layouts supported by `row_slice_plan()`. Variable-row
    Trellis reads its row widths to locate the packed byte ranges.
  - `QuantizedCheckpointTensor(..., active_type=...)` enables storage-to-active GPU
    transcoding (e.g., `GgufTensor` defaulting to `ConvRotInt8Tensor`, or
    opt-in `QuantizedCheckpointTensor(ConvRotTrellisTensor, ..., active_type=ConvRotInt8Tensor)`
    for activation-time LoRA/dense merges), sharing VRAM pool slots across
    heterogeneous formats targeting the same active layout, and adding
    `Replicate` / `Shard(0)` DTensor projection for `GgufTensor` entries.
  - Bumped minimum dependency to `piper-kernels>=0.9.0rc2,<0.10` for the
    `QuantizedWeight` transcoding and `GgufTensor` contract
    (Boffee/piper-kernels#401).

### Added

- Added state-dict factories for resource specs. `ModelSpec(state_dict_factory=...)` binds
  `ModelStore.from_state_dict(state_dict_factory())` onto the shell returned by `factory`
  under `config`, so a `ModelCache` can cache a `LazyStateDict`-backed
  runtime without a custom spec or reading weight payloads at build.
  `ModelStoreSpec` factories may return a flat state dict as well as a
  module, and `AdapterSpec` factories may return `StateDictValue` mappings
  (built with `Adapter.from_state_dict()`). Existing specs are unchanged.
- Added handle-free store and adapter ingestion (`ModelStore.from_state_dict()`,
  `ModelStore.entry_names`, `ModelStore.schema()`, `EntrySchema`,
  `Adapter.from_state_dict()`, `StateDictValue`, `LoRAFactor.from_tensors()`,
  `ParameterDelta.from_tensors()`, `ParameterValue.from_tensor()`,
  `QuantizedCheckpointTensor`, and `HostParam`-driven activation planning):
  `ModelStore.from_state_dict()` and `Adapter.from_state_dict()` construct reusable
  stores and adapters directly from `FileBackedTensor`, `QuantizedCheckpointTensor`, and frozen
  PyTorch tensor entries (plain or structured) without retaining open file
  handles or reading weight payloads at construction (reading only small
  `<= 16`-byte `.alpha` scalars when present). `ModelStore.from_state_dict()`
  classifies parameters vs. buffers at `bind()`, keeps file-backed base weights
  as lightweight resting `meta` shells while preserving partial LoRAs and
  `ParameterValue` rejection via `HostParam` availability checks, projects
  handle-free `FileBackedTensor` and `QuantizedCheckpointTensor` weights onto all-`Replicate`
  and contiguous `Shard(0)` `DTensor` shells without reading weight payloads at
  bind (including `GgufTensor` and variable-row `ConvRotTrellisTensor`
  `Shard(0)` via `row_widths`), validates file-backed `cpu_validated_slots`
  (such as `row_widths`) before GPU decoding, and supports session-owned CPU
  materialization with full rollback to resting `meta` on deactivation or
  mid-install read errors. `Adapter.from_state_dict()` stages file-backed LoRA,
  dense delta, and value updates for CUDA activation (including contiguous
  `Shard(0)` and rank-1 `Shard(1)` `DTensor` localization) and permanent
  `merge_adapter()` (including broadcasts onto resting-`meta` file-backed
  bases). Also fixed `PinManager._transfer_uncached_file_tensor()` to honor
  destination inference mode across buffered and staged fallback copies.
- Added handle-free checkpoint ingestion primitives `FileRef`, `FileBackedTensor`,
  and `LazyStateDict` (exported from top-level `piper_offload`): `FileBackedTensor(file, offset, dtype, shape)` describes a
  contiguous payload at `offset` in a `FileRef`, deriving `nbytes` from its
  shape and dtype and rejecting ranges outside `file.size`. `LazyStateDict`
  parses single `.safetensors`, sharded `*.safetensors.index.json`
  (authoritative `weight_map`, per-shard `shard_metadata()`, and HuggingFace
  Hub snapshot symlink layouts), and non-mmap `.gguf` headers while closing
  file handles immediately and requiring explicit `max_bytes` bounds on
  `FileBackedTensor.read_bytes()`, `LazyStateDict.read_bytes()`, and
  `LazyStateDict.read_tensor()`. Added `FileBackedTensor` support in
  `PinManager`, `transfer_()`, `TransferLease`, and `ExpertSlabPool` with a
  32-idle-handle streaming direct-I/O handle LRU, refcounted byte-range owners,
  and unconditional bounded buffered-read fallback.
- Added VRAM-only `KvChunkPool`, `KvBatch`, and `KvPoolStats` (exported from
  top-level `piper_offload`), occupying the descending high end of a shared
  `Uint8DualArena` alongside aligned `TypedSidePool` side pools: batched
  `produce(keys)` via `StreamLease.write()` with capacity-error rollback,
  single-batch `read(keys)` with prefix-sharing slot deduplication and
  `None -> -1` sentinels, non-blocking `discard(keys)`, `ArenaCapacityError`
  when VRAM is exhausted (no host RAM spill or live-chunk D2D compaction),
  and `EMPTY`-only frontier reclaim for peer low-end `ExpertSlabPool` growth.
- Added `ExpertSlabPool`, `ExpertWave`, `ExpertPoolStats`, and `SlotSchema`
  (exported from top-level `piper_offload` alongside `Uint8DualArena` and
  `ArenaCapacityError`; descriptor/layout types `ArenaFieldSpec`, `SideFieldSpec`,
  `LowSlotLayout`, and `HighSlotLayout` live in `piper_offload.dual_arena`),
  plus ascending fixed low-end slots, `high_max_slots`, `high_pool_view(..., field_offset=...)`,
  and peer frontier reclaimer callbacks (`set_low_reclaimer`,
  `clear_low_reclaimer`, `set_high_reclaimer`, `clear_high_reclaimer`) on
  `Uint8DualArena`.
  `ExpertSlabPool` manages keyed slabs across multiple groups in a shared
  `Uint8DualArena` and aligned side pools with variable per-group/expert byte
  sizes, hit-first waves with lookahead overlap staging, W-TinyLFU admission and
  `bypass` transient streaming, `no_record_stats()` / `commit_accepted()`,
  `prefetch()`, zero-sync all-resident waves, and automatic frontier relocation
  or eviction on high-end space pressure.
- Added unified `PiperQuantizedAdapter` (`piper_offload.piper_quantized_adapter`)
  over `piper_kernels.weights.QuantizedWeight` (`as_storage()` /
  `from_storage()`), supporting `PiperNVFP4Tensor`, `ConvRotInt8Tensor`,
  `ConvRotNVFP4Tensor`, packed `ConvRotTrellisTensor` (`2–6` bpw uniform and
  variable-row `row_widths`, including 2-D DTensor `Shard(0)` zero-copy
  projection via `trellis_row_shard_byte_range` and aligned `Shard(1)`
  projection (zero-copy for uniform bitstreams, per-rank re-packed via
  `shard_quantized_weight` for variable-row `row_widths`), and custom `QuantizedWeight`
  subclasses for offload, CPU/CUDA inference, `Replicate` DTensor binding, and
  unscaled `ParameterValue` updates.
- Added host-memory staging primitives in `piper_offload.host_arena` (`HostSlabArena`,
  `ArenaAllocation`, `HostArenaStats`, and `PinnedBounceRing`), backed by direct
  file-slice I/O (`_direct_io`), platform-aligned host allocation and memory budget
  helpers (`_host_memory`), and transfer-priority background yield chunk scheduling
  (`_transfer_priority`).
- Added the shared Layer 1 residency substrate (available from submodules, with user
  coordination types `Uint8DualArena`, `ArenaCapacityError`, `SlotSchema`,
  `VramBudget`, `VramReservation`, `VramBudgetExhaustedError`, and
  `DeviceTransferContext` exported from top-level `piper_offload`): multi-reader and
  writer `StreamLease` (`write()`, `stage_with()`, `stream_lease.py`, composed
  inside `CudaTargetLease`), reusable per-device `DeviceTransferContext` with
  `ensure_stream()` and borrower reference tracking (`device_transfer.py`),
  thread-safe `VramBudget` / `VramReservation` / `BudgetTenantHandle` coordinator
  using live `usage_fn` accounting, atomic `try_claim()` capacity claims, and
  opt-in `yield_to_peers` sharing (`vram_budget.py`), thread-safe aligned
  single-`torch.uint8` `Uint8DualArena` paired with `TypedSidePool` side pools
  (`dual_arena.py`), and `BufferSpec` / `GpuAllocator` /
  `ArenaBindableTensorAdapter` / `SliceableTensorAdapter` contracts (including
  `RegularAdapter.gpu_specs`, strictly validated `bind_gpu`, and zero-copy
  `slice_host`).
- Wired optional `vram_budget` and `transfer_context` parameters into `ResidencyEngine`,
  `ModelOffloader`, and `ModelCache`, and added re-entrant `no_record_trace()` to
  `ModelOffloader` and `ResidencyEngine`. CUDA activations given a `VramBudget`
  automatically reserve resident non-offloaded weights, register offloaded units as a
  peer-yielding tenant, and coordinate dynamic eviction (`evict_idle_bytes()`) in
  thread-safe `ElasticVramPool`.
- Added `auto_offload_paths(model, min_unit_bytes=...)` to automatically
  discover outermost `nn.ModuleList` containers and large callable standalone
  submodules for offloading while skipping non-callable containers and tied
  parameter boundaries and permitting shared stateless submodules and shared
  read-only buffers across distinct units.
- Added unified unit offloading with `OffloadConfig(offload_paths=..., vram_budget_bytes=..., block_compile=...)`,
  per-run `vram_budget_bytes` overrides on `ModelOffloader.activate()` and
  `ModelCache.use()`, and read-only `ModelOffloader.vram_budget_bytes`:
  supports arbitrary standalone `nn.Module` and `nn.ModuleList` `offload_paths`,
  heterogeneous units (differing shapes, dtypes, quantization formats, and
  parameter/buffer names), online execution-order lookahead (`k <= 4`),
  Belady MIN eviction under finite `vram_budget_bytes`, merge-once LoRA slot
  caching, and non-pinned all-resident preloading when all units fit within
  `vram_budget_bytes`.
- Added `GpuTargetBytesTensorAdapter` (and `gpu_target_bytes`) in
  `piper_offload.tensor_adapters` (implemented by `GgufAdapter`,
  `TrellisAdapter`, and `DTensorAdapter`, and surfaced via `HostParam`) so
  packed adapters report decoded GPU target byte sizes accurately to budgeted
  residency.
- `ModelStore.bind()` and `HostModuleStore.bind()` now project an unsharded host
  store directly onto `DTensor`-sharded shells (such as `meta` shells produced
  by `torch.distributed.tensor.parallel.parallelize_module`) with zero-copy
  rank-local views sharing one host allocation, supporting 1D and N-D CPU/CUDA `DeviceMesh` topologies, `Replicate`
  and contiguous `Shard(dim)` placements for plain tensors, all-`Replicate`
  projection for `DTensor`-compatible non-`nn.Parameter`-subclass quantized
  tensors, and zero-copy `Shard(dim)` projection for Piper `PiperNVFP4Tensor`
  (2-D and 3-D `(E, M, K)` per-expert swizzling with `(E, 1, 1)` or scalar
  `per_tensor_scale`, unswizzled and 128x4 swizzled), 2-D Piper
  `ConvRotInt8Tensor` (`Shard(0)` on any non-empty split and
  `group_size`-aligned `Shard(1)`, preserving optional scalar
  `act_per_tensor_scale`), and 2-D Piper `ConvRotNVFP4Tensor`
  (`Shard(0)` aligned to 128 rows with tail allowance when 128x4 swizzled, and
  `block_size`/`group_size`/swizzle-aligned `Shard(1)`), with contiguous 1/P
  CUDA target allocation (expanding tile-grid host views cleanly),
  `requires_activation()` guards on non-canonical resting shards, active LoRA
  and dense adapter merges on CUDA, preflight rejection of unsupported, empty,
  misaligned, or transposed quantized shards and 5-D Conv3D weights, tied-weight
  deduplication, and per-rank `ModelOffloader.cache_bytes`.
- Added `ParallelExecutor` (`piper_offload.parallel`) and the `piper_parallel`
  PyTorch `ProcessGroup` backend for concurrent multi-GPU and CPU execution in
  persistent worker threads (`transport="auto" | "p2p" | "host_staged"`),
  supporting `barrier`, `broadcast`, `scatter`, `allgather`, `all_gather_single`
  (`_allgather_base`), `all_gather_single_coalesced`
  (`allgather_into_tensor_coalesced`), `alltoall`, and `all_to_all_single`
  (`alltoall_base`) over supported contiguous tensor dtypes, `allreduce`,
  `allreduce_coalesced`, `reduce_scatter`, `reduce_scatter_single`
  (`_reduce_scatter_base`), and `reduce_scatter_single_coalesced`
  (`reduce_scatter_tensor_coalesced`) over `ReduceOp.SUM`, `dist.new_group()`
  and `DeviceMesh` subgroups, `torch.compile`, and `ModelStore`/`ModelOffloader`
  streaming coordination.
- Renamed the shared structured base adapter module to `structured_adapter.py`
  (`StructuredTensorAdapter`).

### Changed

- Breaking: Removed `PinStats.copy_bytes`, which duplicated
  `PinStats.pinned_bytes` once Tier 2a checkpoint copies became the only pinned
  `PinManager` storage. Read `stats.pinned_bytes` instead.
- Breaking: Removed in-place host-pointer registration from `PinManager`. `PinManager`'s Tier 2a/2b slab arenas now pin and cache
  `FileBackedTensor` checkpoint spans exclusively, while plain CPU `torch.Tensor`
  inputs remain pageable on `PinLease` (`registered_bytes == 0`) and stream to
  CUDA through the sticky `PinnedBounceRing` via `transfer_()`. Callers that
  want Tier 2a pinned host caching across repeated transfers should load
  checkpoints via `LazyStateDict.open()` and `ModelStore.from_state_dict()` /
  `Adapter.from_state_dict()`.
- Breaking: Removed `MappedCheckpoint`, `TensorSlice`, `file_slice()`,
  `FileSlice` (from `piper_offload` and `piper_offload.checkpoint`), the
  internal `_mapped_file` provenance registry, and legacy `io.BufferedReader`
  backing on `DirectFileReader`. `PinManager`'s Tier 2a/2b file cache operates
  exclusively on `FileBackedTensor` descriptors. Describe a file-backed byte range
  with `FileBackedTensor(file, offset, dtype, shape)` (for raw bytes, use
  `dtype=torch.uint8, shape=(length,)`) instead of `FileSlice`. Callers migrating from
  `MappedCheckpoint` should open checkpoints with `LazyStateDict.open()`
  and pass entries directly to `ModelStore.from_state_dict()` or
  `Adapter.from_state_dict()` (or call `entry.read_cpu()` /
  `state_dict.read_tensor(name, max_bytes=...)` when explicit RAM tensors are
  needed).
- Breaking: Replaced `PinManager`'s offered-memory overflow tier (removing the
  `PinManager(..., max_offered_bytes=...)` keyword argument,
  `PinManager.max_offered_bytes`, `PinStats.offered_bytes`, and
  `PinStats.max_offered_bytes`) and weakref owner-disposal retirement with
  chunked pre-pinned checkpoint caching, direct unbuffered reads with page-cache
  fallback, an independent Tier 2b private overflow pool bounded by
  `PinManager(..., max_private_bytes=...)` (`PinManager.max_private_bytes` and
  `PinStats.max_private_bytes` / `PinStats.private_copy_bytes`), sticky
  fixed-geometry bounce-ring staging inside `PinManager.transfer()` /
  `transfer_()` for overflow, uncached checkpoint, and pageable CPU CUDA
  transfers (`PinStats.bounce_bytes`, tracked separately from
  `max_pinned_bytes` / `PinStats.pinned_bytes`, disabled when
  `bounce_slots == 0` or `max_pinned_bytes == 0`, and detached/closed off-lock
  on `clear()` or `max_pinned_bytes = 0`), configurable via `PinManager(...,
  slab_bytes=..., bounce_slots=..., bounce_slot_bytes=...,
  min_bounce_bytes=...)`, and pure-LRU entry lifetimes paired with explicit
  `PinManager.forget(tensors)` invalidation (and `PinManager` GC finalizer
  cleanup for non-global instances). Failed slab or bounce-ring unregistrations
  detach and retain their backing mappings safely in process memory without
  retry loops. Default budgets changed from 50% physical RAM to 70% pinned /
  10% private overflow on Linux (bounded by cgroups) and 45% pinned / 30%
  private overflow on Windows. Migrate callers from `max_offered_bytes` to
  `max_private_bytes` (pass `0` to disable overflow retention or `None` for an
  unbounded overflow pool), read `stats.private_copy_bytes` and
  `stats.bounce_bytes` instead of `stats.offered_bytes`, and pass
  `bounce_slots=0` to disable bounce staging without disabling
  `max_pinned_bytes`.
- Decoupled `piper_relay` and `piper_parallel` host staging and shared
  collective buffers from `host_pin_manager` (`PinManager`): those buffers now
  register directly with CUDA/HIP on first accelerator use outside
  `host_pin_manager` budgets and `stats` (falling back to synchronous pageable
  copies if unavailable or refused) and unregister on group/executor teardown or
  slot discard (retaining storage safely in process memory on unregistration
  failure).
- Breaking: Replaced `OffloadConfig(block_paths, block_mode, transient_paths, transient_block_paths)`
  and `BlockMode` with keyword-only `OffloadConfig(offload_paths=(), vram_budget_bytes=None, block_compile=None)`,
  removing rolling compilation (`block_mode="rolling" | "auto"`) and separate
  transient schedules. Migrate callers passing `block_paths` to
  `offload_paths` (any `Sequence[str]`, normalized to `tuple[str, ...]`,
  accepting callable standalone modules as well as `nn.ModuleList`), replace
  `block_mode="resident"` by omitting paths from `offload_paths` (always-resident
  without compilation) or passing `vram_budget_bytes >= total_unit_gpu_bytes`
  (retains `block_compile`), replace `transient_*` schedules with
  `vram_budget_bytes=0` (immediate post-forward release without async lookahead)
  or a per-run `vram_budget_bytes` override on `ModelOffloader.activate()` /
  `ModelCache.use()`, and note that `block_compile` now compiles standalone
  `offload_paths` units as well as `nn.ModuleList` blocks.
- `merge_adapter()` now requires an unbound model and rejects models or
  submodules owned by a live `ModelOffloader` before mutating any shared backing.
- Removed permanent per-parameter GPU decode staging buffers from
  `TrellisAdapter` and `GgufAdapter` in favor of transient stream-ordered
  scratch staging, and narrowed their `layout_signature` keys to the active
  ConvRot INT8 target layout so mixed-rate Trellis and mixed-quant GGUF units
  share GPU target pools.
- Reduced lock contention and per-transfer Python overhead for offloaded host
  transfers and block switches by pre-resolving leased transfer views, caching
  bound module parameter/buffer slots and resting CPU parameter wrappers per
  module instance, and speeding up large-model pin range tracking.
- Lowered the `TrellisParameter` / `TrellisAdapter` minimum `row_widths`
  validation floor from `3` to `2` code bits per weight.
- Breaking: Removed `adapter_mode="routed"` and `AdapterMode` across
  `ModelOffloader.activate()`, `ModelCache.use()`, internal LoRA merge helpers,
  and top-level exports; activation-scoped adapters now always merge on CUDA.
- Breaking: Bumped `piper-kernels` dependency constraint to
  `>=0.9.0rc1,<0.10`, removed the `torchao` optional extra (and
  `[tool.uv.sources]` entry), removed `numpy` from optional/dev test paths, and
  changed the `gguf` extra and `dev` dependency group to require
  `piper-offload[triton]`.
- Breaking: Consolidated `PiperConvRotInt8Adapter`
  (`piper_convrot_int8_adapter.py`, `_piper_convrot_int8.py`) and
  `PiperConvRotNVFP4Adapter` (`piper_convrot_nvfp4_adapter.py`) into the
  single `PiperQuantizedAdapter` (`piper_quantized_adapter.py`), and unified
  `StructuredTensorAdapter` (`structured_adapter.py`) around single-pass
  `StructuredSnapshot` / `_extract` hooks.
  Transposed `QuantizedWeight` tensors now raise `NotImplementedError` from
  `as_storage()` during both offload capture and additive merge preflight.
- Breaking: Removed all standalone TorchAO weight format adapters
  (`Float8Adapter`, `StaticFloat8Adapter`, `Int8Adapter`,
  `Int4TilePackedAdapter`, `MxAdapter`, and TorchAO `Nvfp4Adapter`), along with
  their `_torchao_*` shims, custom Triton LoRA/dense merge kernels
  (`_triton_*_lora`, `_dense_merge`), and standalone stochastic quantization helpers
  (`_stochastic_quantization`, `_triton_stochastic_quantization`). Piper Kernels
  `QuantizedWeight` subclasses, GGUF (`GgufAdapter`), and `TrellisParameter`
  (`TrellisAdapter`) remain supported without any `torchao` or `numpy`
  dependency.
- Breaking: Removed `ParameterDeltaTransform` (`parameter_delta.py`),
  `ParameterValueTransform` (`parameter_value.py`), and the
  `piper_offload.parameter_transform` module; internalized `ParameterTransform` in
  `piper_offload.host_module`; and removed `LoRATransform` from both
  `piper_offload` and `piper_offload.lora.__all__` (along with duplicate
  `LoRATransform` alias methods `validate_target`, `validate_weight_target`,
  `apply`, and `apply_weight`). Compose updates through `Adapter`,
  `ParameterDelta`, `ParameterValue`, `LoRAFactor`, `merge_adapter()`,
  `ModelOffloader`, and `ModelCache`.
- Breaking: Removed unused optional adapter protocols
  `DequantRequantTensorAdapter`, `TensorCopyIntoAdapter`,
  `DequantizeTensorAdapter` (and adapter `.dequantize()` methods), and
  `DenseMergeTargetValidationTensorAdapter` from `piper_offload.tensor_adapters`,
  and narrowed `LoRAMergeValidationTensorAdapter.validate_lora_merge` and
  `DenseMergeValidationTensorAdapter.validate_dense_merge` to target-only
  `(target, *, rounding_seed=None) -> None` preflight signatures (removing
  redundant factor staging during validation).
- Breaking: `Adapter.from_state_dict()` accepts both frozen PyTorch tensors and
  checkpoint descriptors. It validates every target before capturing any,
  applies the entry checks to in-memory `.alpha` scalars (rejecting
  gradient-tracking, tensor-subclass, and boolean alphas, and raising
  `ValueError` for meta, complex, and non-finite ones), and raises `TypeError` instead of `ValueError` for
  factor, delta, or value inputs of an unsupported type.

### Fixed

- `ModelStore.bind()` and `HostModuleStore.bind()` now reject incompatible
  quantized targets or non-projectable quantized layouts with a `layout mismatch`
  error during bind preflight instead of raising an `IndexError`.
- Host capture allocations, CUDA target allocations (resident and offloaded),
  resting host wrapper restoration, and `DTensor` wrapper
  reconstruction and local-shard extraction now exit `torch.inference_mode()`,
  preventing `aten.view_as` dispatch failures on tensor subclasses and keeping
  managed parameters and buffers non-inference.
- Cached a backend-less resting CPU `DeviceMesh` (with distinct internal
  dimension names) inside DTensor host state during capture and projection (and
  returned already-CPU meshes directly), preventing crashes when deactivating
  CUDA `DTensor` offloaders outside an active distributed context or after
  `ParallelExecutor.close()`, avoiding duplicate CPU subgroup initialization,
  and preventing PyTorch DTensor propagator cache collisions with live CPU
  meshes.
- Derived projected parameter target layouts from the projected host state
  rather than `meta` shell placeholder metadata, allocated contiguous device
  storage for projected non-contiguous plain views, and bypassed host
  registration lookups for empty (`0`-element) transfer views.
- Fixed block streaming lookahead copies serializing behind subsequent compute
  on the consumer stream or stalling single-GPU execution with unnecessary
  stream synchronizations; background chunked yielding now activates while a
  `piper_relay` process group is active in the process or a CUDA
  `piper_parallel` collective backend targets that GPU, pipelining 2 MiB chunks
  with at most 4 MiB in flight.

## [0.10.0rc16] - 2026-11-24

### Added

- Variable-row trellis weight support on `TrellisParameter(..., row_widths=...)` and
  `TrellisAdapter`, accepting 1-D row-concatenated `bitstreams` with `uint8 [out]`
  bytes-per-block `row_widths`, validating row widths (`3` to `6` code bits per
  weight) and minimum bitstream capacity during CPU construction and host capture, and
  forwarding `row_widths` through target staging to Piper Kernels (variable-row
  decoding requires a Piper Kernels release with `row_widths` support; uniform
  trellis weights remain compatible with `piper-kernels>=0.8.0rc1`).
- Added `ModelStore`, `ModelStoreSpec`, and `OffloadConfig` so callers can capture
  frozen module weights once into a topology-free store and lease that cached
  store via one `ModelStoreSpec` key to bind multiple caller-owned shells with
  independent offloading configurations.
- `piper_relay` now accepts `RelayOptions(transport="ipc")` for Linux CUDA/HIP
  GPU-to-GPU IPC collective transfers through a bounded device staging ring
  (`staging_bytes / world_size` per rank, zero host payload copies and zero
  pin-budget usage on GPU collectives), automatically falling back to shared host
  memory on Windows, CPU collectives, or unsupported P2P topologies.
- `piper_relay` now implements point-to-point transfers (`send`, `recv`,
  `isend`, `irecv`, `recv_anysource`, and `batch_isend_irecv`) for CPU and
  CUDA/HIP tensors across both `"gloo"` and `"shared"` transports, supporting
  non-negative integer tags and all copy dtypes.
- `piper_relay` now implements `all_to_all` (`alltoall`, `all_to_all_single`,
  `alltoall_base`, functional `all_to_all_single`, and DTensor
  `shard_dim_alltoall`) with equal and unequal splits across all supported
  copy dtypes on both `"gloo"` and `"shared"` transports.
- `piper_relay` now implements SUM reduce-scatter (`reduce_scatter`,
  `reduce_scatter_single`, `reduce_scatter_tensor`, `_reduce_scatter_base`, and
  coalesced functional/process-group variants) for `FP32`, `FP16`, and `BF16`
  (accumulating reduced precision in `FP32`) across both `"gloo"` and `"shared"`
  transports, enabling standard `DTensor` `Partial` to `Shard` redistributions
  and `RowwiseParallel(output_layouts=Shard(...))`.

### Changed

- Breaking: Replaced `ModelOffloader.from_module()` flat offloading keyword
  arguments (`block_paths`, `transient_block_paths`, `transient_paths`,
  `block_mode`, and `block_compile`) and matching `ModelSpec` fields with
  `OffloadConfig`, internalized `HostComponent` and `BlockComponent`, and
  removed `HostComponentStore`, `BlockComponentStore`, and
  `CompositeComponentStore` in favor of `ModelStore`. `OffloadConfig` path
  fields now require `tuple[str, ...]` (`list[str]` raises `TypeError`),
  binding onto a shell with a live `ModelOffloader` is rejected, and public
  named-subset capture (`include_param_names` / `include_buffer_names`) has been
  removed.
- Binding frozen built-in quantized and packed host stores (`HostModuleStore` and
  `ModelStore`)
  now accepts plain strided `meta` placeholder parameters matching the store's
  logical shape (and `DTensor` wrappers over matching plain strided `meta` local
  shards), enabling `meta` skeleton binding onto quantized and packed host
  stores; external adapters can opt into the same behavior by implementing
  `BindTargetTensorAdapter`, while existing external adapters remain strict.
- Breaking: Replaced `BindLayoutTensorAdapter` (`HostParam.bind_layout` and
  `HostParam.bind_layout_for`) with `BindTargetTensorAdapter`
  (`accepts_bind_target(state, target, *, layout_signature)` and
  `HostParam.accepts_bind_target`), and removed the unused
  `PostLoadRearmTensorAdapter` / `HostParam.rearm_after_load` hooks.
- Breaking: Made Piper Offload strictly frozen / inference-only: capture,
  store binding, `merge_adapter()`, `ParameterValue.from_tensor()`,
  `ParameterDelta.from_tensors()`, and `LoRAFactor.from_tensors()` now reject
  inputs with `requires_grad=True`, and removed `optimizer_step()`,
  `gather_for_step()`, `include_block_trainables`, `has_trainables`,
  `CpuRoundTripTensorAdapter`, `ParameterDataSwapTensorAdapter`, and
  `requires_grad` parameters on `TensorAdapter.cpu_param()` and
  `TensorAdapter.gpu_param()`. Freeze models with
  `model.requires_grad_(False)` before capture, binding, or `merge_adapter()`,
  and remove `requires_grad` parameters from custom `TensorAdapter.cpu_param()`
  and `gpu_param()` implementations.
- `merge_adapter()` skips the model parameter walk when called with no adapters
  or only zero-strength adapters.
- Breaking: Removed the `bnb` and `quanto` extras and their built-in tensor
  adapters. For bitsandbytes or Quanto checkpoints, use another supported
  weight format or register a custom tensor adapter.
- `piper_relay` with `transport="shared"` now uses three outgoing slots per
  rank, bounding GPU reduction scratch to at most `staging_bytes / world_size`
  and updating the minimum accepted `staging_bytes` for small budgets.
- Block-streaming lookahead copies now yield between 4 MiB chunks of large
  contiguous tensors while a `piper_relay` transfer runs on the same GPU,
  rather than waiting for an entire large weight tensor or stalling lookahead
  copies targeting other GPUs.
- `PinManager.acquire` now holds already-registered storages immediately
  without waiting for unrelated concurrent checkpoint fills.
- `RelayOptions.pipeline_buffers` now defaults to `2` for Gloo transfers,
  updating the default minimum `staging_bytes` for small custom Gloo budgets;
  pass `pipeline_buffers=1` for serial staging, while `transport="shared"` no
  longer factors `pipeline_buffers` into slot sizing or minimum
  `staging_bytes`.
- `piper_relay` with `transport="gloo"` eliminates redundant root/local copies
  on `broadcast`, `scatter`, and `allgather`, and exchanges raw `FP16`/`BF16`
  payloads on two-rank SUM `allreduce` and `reduce_scatter` before
  accumulating in `FP32`.

### Fixed

- Routed LoRA activation now checks that every target belongs to an
  `nn.Linear` before leasing factor storage or installing hooks.
- `Adapter.from_state_dict()` now rejects a complete value and an additive
  update for the same parameter before capturing any tensors.
- Permanent adapter merges into a noncontiguous checkpoint view now update an
  owned copy shared by the target's tied names. Previously a merge could write
  into the mapping when host capture normalized the view. Custom tensor
  adapters that return borrowed or shared storage for an independent parameter
  value now raise before any target is updated.
- Storage left pageable by the pin budget now stays pageable through the
  transfer, even if another thread raises the budget and requests pinning.
- A cached model whose CUDA cleanup failed stays protected from eviction until
  cleanup succeeds. A subsequent use retries cleanup on the same runtime.
- With the experimental shared relay (`RelayOptions(transport="shared")`), any
  failure or interrupt from metadata agreement through pin acquisition, lease
  release, and final stream synchronization now marks the relay broken and
  aborts waiting peers, so every later operation on the process group fails at
  once instead of hanging until timeout. Metadata and split-size mismatches
  still leave the group usable.

## [0.10.0rc15] - 2026-11-17

### Added

- `ModelOffloader.failed` reports a CUDA session whose deactivation could not
  finish releasing device work. The next `deactivate()` or `activate()` retries
  that release, so a deactivation interrupted by Ctrl-C recovers on the next
  call instead of leaving the model unusable. If `activate()`'s retry fails
  too, it raises `ModelRuntimeFailedError`, a `RuntimeError` subclass, before
  activating any component; recreate the CUDA worker then, and keep the
  offloader referenced until you do. The message still says "Recreate the CUDA
  worker". `HostComponent.failed` and `BlockComponent.failed` report the same
  for a component used directly: its `deactivate()` retries, and its
  `activate()` refuses until a retry succeeds.

### Changed

- Breaking: `piper_relay` collectives run in issue order on one worker thread
  per process group, so a call with `async_op=True` now returns before the
  collective completes, for CPU tensors too. Call `wait()` on the returned work
  before reading its outputs or writing its inputs or outputs. Calls without
  `async_op` still return once the collective has completed. `get_future()`
  waits for the collective, so callbacks on its future still run on the
  calling thread.
- Block streaming no longer delays `piper_relay` collectives issued during a
  block behind the next block's weights: the lookahead copy waits between
  tensors while a collective moves data. Rolling refills do not wait; use
  `block_mode="streaming"` for blocks that issue collectives.
- `ModelOffloader.optimizer_step()` and `BlockComponent.optimizer_step()` do
  nothing while inactive, as `HostComponent.optimizer_step()` already did.
  Previously a model with `block_paths` raised `RuntimeError` there, so keeping
  the context around an optimizer step after `deactivate()` worked only for
  models without blocks.
- `MappedCheckpoint` reads GGUF headers itself and no longer decodes their
  metadata, which cost seconds of CPU per open for chat models with large
  tokenizers. Reading GGUF files needs no extra, and the `gguf` extra no longer
  installs the `gguf` package; install it directly if you import it. Malformed
  GGUF headers raise `CheckpointError`. Tensors in encodings the `gguf` package
  does not know are listed and raise `CheckpointError` when requested, like
  other unsupported encodings, instead of failing the open.

### Fixed

- A recoverable error during deactivation, such as a prefetch failure that
  surfaces there, no longer makes every later routed-LoRA CUDA activation of
  that model fail with "Recreate the CUDA worker".
- An interrupt such as Ctrl-C as `ModelOffloader.activate()` begins no longer
  leaves the offloader claimed. Previously every later `activate()` raised
  `ModelRuntimeInUseError`, and `deactivate()` did not release the claim.
- If restoring a model to host storage, or a CUDA synchronization while
  closing its device targets, fails or is interrupted during deactivation, the
  offloader keeps those targets and reports a failed session. Previously it
  could end up inactive with some parameters still on the GPU, and a failed
  synchronization dropped a target whose work had not been confirmed finished.
- A root-model forward reacquires `transient_paths` and `transient_block_paths`
  working sets left released by an earlier call: a forward that raised after
  they released, a transient module called on its own, or a release that an
  interrupt stopped partway. Previously every later forward in that activation
  failed until the model was deactivated. A reacquisition that fails partway
  is rolled back, so the next forward retries it.
- Streaming block groups resume prefetching after a skipped or out-of-order
  block, such as with skip-layer guidance. Previously every later block loaded
  without overlap until the skipped block ran again.
- Warnings that a pinned copy could not be allocated, or that Windows
  commitment cannot be watched, no longer keep the tensors being pinned, or
  the objects their callers held, alive in a logging handler that keeps
  records, such as `logging.handlers.MemoryHandler`. Previously that memory
  was not freed until the record was dropped, even after the model was
  deleted.
- An interrupt such as Ctrl-C while a streamed block waits for its prefetch is
  raised once that prefetch finishes. Previously a later forward in the same
  activation could write into the target while the prefetch still filled it.
- Activating streamed `block_paths` inside `torch.inference_mode()` no longer
  fails once prefetching reuses the first block's target. Streaming targets
  are allocated outside the caller's inference mode, so the prefetch worker
  can refill them.
- A routed LoRA forward interrupted by `KeyboardInterrupt` or another
  non-`Exception` error no longer keeps its staged factor copies until
  deactivation; the next call of that layer frees them.
- On Windows, if a `PinManager` cannot start the thread that watches for
  exhausted commitment, the pin operation that offered a copy logs a warning
  instead of raising `RuntimeError`, and the next offered copy starts the
  watcher. Previously that manager never watched again, so exhausted
  commitment freed its offered copies only when it next offered or allocated
  one.

## [0.10.0rc14] - 2026-11-05

### Fixed

- The `triton` extra no longer requires PyPI's `triton` on Linux, where it clashed with
  the `triton-rocm` that PyTorch's ROCm wheels depend on: both install the same `triton`
  package. Linux PyTorch builds supply their matching Triton; Windows still requires
  `triton-windows` 3.9.

## [0.10.0rc13] - 2026-11-05

### Added

- `TrellisParameter` wraps a trellis-coded ConvRot INT8 weight, 3 to 6 bits per
  weight, as Piper Kernels' `TrellisStorage` holds it. Host memory keeps it
  packed; activation decodes it into ConvRot INT8 without a dense weight, and LoRA
  and dense updates apply during activation only. Decoding requires a Triton
  accelerator that Piper Kernels supports. Unlike `GgufParameter`, it has no row
  operations: split fused checkpoint tensors before wrapping them.

### Changed

- Move the supported PyTorch line to 2.15 and Triton to 3.9, including Windows
  (`triton-windows` 3.9). PyTorch 2.14 is no longer supported. `piper_relay`
  process groups declare Gloo as their default backend, and `SequentialExecutor`
  workers keep their own registry of PyTorch 2.15's per-group flight recorder
  hooks, so both still initialize and tear down.
- Require Piper Kernels 0.8.0rc1 or newer, below 0.9, for trellis decoding.

### Fixed

- Compiled blocks release input references held by discarded PyTorch tracing
  attempts, avoiding extra GPU memory retained until garbage collection.
  Compilation results and cached execution are unchanged.

## [0.10.0rc12] - 2026-10-30

### Changed

- `allow_partial_targets=True` now also skips additive LoRA and dense updates
  to meta parameters without an active complete value provider during activation
  and permanent merge. Previously these targets raised even with partial targets
  enabled. Available targets retain normal validation and merging; strict
  contributions still reject an unpopulated target. Skipped parameters stay meta,
  allocate no merge storage, and do not count as permanently modified parameters.

## [0.10.0rc11] - 2026-10-30

### Added

- Additive LoRA and dense adapter updates now use standard PyTorch broadcasting
  for plain floating-point targets (excluding float8) in activation and permanent
  merges, including shared updates across stacked heads, singleton dimensions,
  and scalar deltas.
  Complete parameter values still require exact shapes. Quantized and DTensor
  adapters reject broadcast updates during preflight; custom tensor adapters
  can opt in through `BroadcastMergeTensorAdapter`.

- Complete parameter values can compose with LoRA and dense deltas from separate
  adapters during activation and permanent merge. Shared planning validates
  updates against the supplied representation, and value scaling combines with
  additive contributions before one terminal quantized re-encoding. Public
  adapter entries remain either a value or a delta.

### Changed

- LoRA and dense tensor-adapter merge and staged validation use `alpha` for
  the update coefficient and keyword-only `beta=1.0` for the starting weight.
  Custom implementations must update their signatures and support both
  coefficients. Value scaling computes the scaled base directly, avoiding
  FP16 overflow and BF16 cancellation caused by adding `(scale - 1) * base`.
- Scaled values retain optimized CUDA quantized merges, including fused
  stochastic rounding, instead of forcing full-tensor reference arithmetic.
  Source scaling and addition retain FP32 intermediates until combined,
  avoiding premature overflow and loss of small residuals.
  LoRA-only compositions retain factorized staging at any value scale;
  `LoRATransform` accepts `beta=1.0` for this starting-weight coefficient.
  Existing device and layout restrictions still select reference merges.
- ConvRot dense merges delegate both coefficients to Piper Kernels' public
  `add_` methods, removing Offload's private rotation and encoding paths.
  Require Piper Kernels 0.7.9 or newer for the `beta` coefficient.

## [0.10.0rc10] - 2026-10-28

### Fixed

- Rolling block compilation now supports Inductor's disk graph cache, avoiding
  repeated graph compilation after compiler resets and process restarts.
  Cache keys include the rolling pass implementation and parameter-slot mapping;
  cached graphs bind to the active runtime and weights when executed.
- CUDA disk-cache regression inputs now use inference tensors consistently across
  blocks, avoiding an unrelated dispatch-key variant in the cache-count assertions.

## [0.10.0rc9] - 2026-09-25

### Added

- `BlockCompileConfig` now enables CPU block compilation with ordinary Inductor
  on existing host weights, including mmap-backed checkpoints. CPU activation
  performs no pinning or transfers, regardless of the configured GPU residency
  mode, and deactivation restores the original forwards.
- `PinManager.max_offered_bytes`, zero by default, adds an optional Windows
  tier that keeps an evicted copy's bytes instead of freeing them: the copy is
  unregistered and its pages are offered to Windows, which may discard them
  under memory pressure but leaves them committed. Pinning that storage again
  reclaims them, registering what Windows kept without rereading the file and
  refilling what it discarded, before any transfer can read the copy. Idle
  pinned retention is unchanged; only an eviction that makes room offers a
  copy, and everything else — `clear()`, a dropped owner, a failed offer, a
  copy something still views — frees it as before. The offered budget is
  page-rounded and separate from `max_pinned_bytes`, because offered pages
  cost commitment rather than pinned RAM, and its least recently offered
  copies are freed to fit a new one, when it is lowered, and when a new
  copy's allocation fails. `PinStats` reports `offered_bytes` and
  `max_offered_bytes`.
- Offered copies keep their commitment after Windows discards their pages, so
  the tier frees every offered copy when the memory manager sets its
  `MaximumCommitCondition` event, which it does once commitment nears the most
  the system can commit and the paging files cannot grow: that is when
  allocations elsewhere start to fail. A thread waits on the event while the
  tier holds copies, and the tier checks it before taking a copy and before
  allocating a new one. A reserve kept against the current commit limit was
  tried and dropped: Windows grows a system-managed paging file on demand, and
  with 21 GiB of RAM available, available commitment fell to 0.8 GiB of an
  unchanged 83.1 GiB limit with the event never set, while a tier keeping a
  tenth of that limit free threw away all 18 GiB of H3's offered copies and
  its reload took 39.1 s instead of 12.9 to 15.4 s.
- The tier stays off by default because what it saves depends on the
  workload: on a 64 GiB Windows 11 desktop, evicting the 6.9 GiB Hunyuan 3D
  checkpoint into the tier takes 0.33 to 0.39 s and reclaiming and
  registering it intact 0.93 to 0.97 s, against 0.30 to 0.32 s to free it and
  1.17 to 1.26 s to refill it from a warm page cache. It pays where that
  refill would read the file instead, 13.5 to 13.6 s cold there, and only
  while Windows keeps the pages, which it cannot once pinned copies and the
  offered ones together exceed RAM.
- Copies are offered at normal offer priority, because at the lowest Windows
  drops every offered page as soon as free memory runs low, and in spans of
  16 MiB, since Windows discards and reports them a span at a time:
  reacquiring an 18 GiB checkpoint after a 7 GiB one on a host with 21 GiB
  available kept 13.0 GiB of it and took 12.2 s, against 11.6 to 12.6 GiB and
  13.1 to 14.9 s when each copy was offered as a single range. The spans cost
  nothing at that size — offering and reclaiming 6.9 GiB takes 0.38 s in
  16 MiB spans against 0.40 s whole-region, and a switch that reads nothing is
  unchanged — where 1 MiB spans cost 0.86 s.
- While the tier is on, fills on Windows read through the file cache at the
  lowest memory priority, because a fill leaves a second copy of every byte
  it reads in the cache, which at the normal priority ranks above offered
  pages. Each fill thread faults in the part of the copy it is about to read
  first, at its normal priority, since at the low one the copy's own pages
  would be what Windows trims first: under pressure, registering 18 GiB of
  refilled copies took 11.0 s that way, against 3.2 s. With 21 GiB of RAM
  available and the 18 GiB H3 checkpoint's copies offered, pinning the
  6.9 GiB Hunyuan 3D checkpoint and then H3 again kept 12.4 to 12.7 GiB of it
  intact and took 13.1 to 13.7 s, against 4.1 GiB and 28.2 s reading through
  the cache at the normal priority and 35.4 s with the tier off. The low
  priority is needed from the first load: read at the normal priority until
  something is offered, the first load left the file cached above the copies
  offered later, and at full RAM every switch between the two then found its
  offered copies discarded, 10.1 to 10.4 s a switch against 0.87 to 0.95 s.
  Windows does not document where offered pages rank; measured, they sit
  between memory priorities 3 and 4, two levels above the fills. Reading
  around the cache through `FILE_FLAG_NO_BUFFERING` handles was tried and
  dropped: it kept as much, 12.3 to 12.7 GiB in 12.8 to 13.6 s, but read a
  file the cache already held from disk, so a first pin of H3 from a warm
  cache took 35.7 s against 2.3 to 2.4 s, and its cold fills ran 2 to 3%
  slower. With the tier off, fills read through the cache as before.
- Each copy an acquisition or a budget change evicts is offered as soon as
  its own unregistration succeeds, on a pool of one thread per core, and the
  manager waits for that pool only once it has released its lock, since a
  worker that collects garbage may run a finalizer needing it; until then no
  other thread can see those copies. The runtime unregisters serially
  whatever the caller does, at 28.7 GiB/s on one thread and 26.1 on sixteen,
  so offering runs beside that stream rather than after it: evicting and
  offering a 6.9 GiB checkpoint takes 0.36 s this way against 0.48 s as two
  passes, and what is left to wait for at the end is 0.004 s. Offering scales
  where reclaiming does not: 1.03 s on one thread to 0.27 s on sixteen,
  against reclaims that are fastest on five to seven and twice as slow on
  sixteen, so they use six. A lease that closes over budget, possibly from a
  finalizer, offers its copies as it closes.
- Reclaimed copies come back on that pool of six, all of them before anything
  is filled, and every copy's pages are written back over themselves a byte
  per page before it registers: `cudaHostRegister` faults pages outside the
  working set in one at a time, at 8 GiB/s, where that write brings them back
  at 42 and leaves registration running at 55. The copies Windows returned
  intact register before the rest of the acquisition is read, because
  registering locks their pages and the fill of the rest would otherwise push
  them out again: reacquiring an 18 GiB checkpoint whose fill was 6 GiB took
  19.4 s with them registered after the fill and 14.1 s before it, the
  registration itself 5.3 s against 0.5, and it also answers whether the
  runtime is out of capacity before any read. Each registers as soon as its
  own reclaim returns, so the runtime's serial registration runs beside the
  rest of the reclaims rather than after them: reclaiming and registering the
  6.9 GiB checkpoint intact takes 0.93 to 0.97 s this way against 1.16 to
  1.20 s as two passes, and the 18 GiB H3 checkpoint 2.08 to 2.14 s against
  2.53 to 2.60 s.

### Changed

- Require Piper Kernels 0.7.5 or newer for compatible attention and ConvRot INT8
  performance improvements, including CPU INT8 matrix multiplication without
  full INT32 input and weight copies.
- Copies fill in parallel on every platform. Where there are no positional
  reads, which is Windows, the copies used to fill one at a time under a
  process-wide lock, because a handle has a single position and the kernel
  serializes concurrent reads on it; each worker now reads through a handle of
  its own instead, and the two platforms share one path. Refilling the 6.9 GiB
  Hunyuan 3D checkpoint from a warm page cache drops from 1.92 s to 1.17 to
  1.26 s, most of it in by four workers.
  A cold refill is unchanged at 13.6 s, because the drive is what bounds it:
  reading that file takes 0.53 GB/s on one thread and 0.56 GB/s on sixteen.
- Owned copies of checkpoint storage are `VirtualAlloc` regions on Windows,
  which is what can be offered and what `VirtualFree` releases in one call,
  instead of pagefile-backed mappings. They stay anonymous `mmap` regions
  elsewhere.

### Fixed

- Ready request prefixes retain their registration priority ahead of intact offered
  copies, so an oversized reclaimed copy cannot prevent earlier ready storage
  from using available runtime capacity. Intact copies still skip earlier fills.
- A copy's storage is now built over a `memoryview` of its region, so the
  region counts it as an export and cannot be released while a tensor still
  points into it. Freeing an evicted copy under a transfer view that outlived
  its lease used to unmap it silently; it now warns and returns the memory
  when the last view dies, as the code already documented.

## [0.10.0rc8] - 2026-09-22

### Changed

- Require Piper Kernels 0.7.4 or newer, restoring the PyTorch 2.14 minimum
  across both packages.

## [0.10.0rc7] - 2026-09-21

### Added

- `MappedCheckpoint` reads GGUF through the upstream parser and shares the
  safetensors read-only mapping and file-provenance machinery. Streaming pins
  packed bytes through owned copies that eviction can free.
- `GgufParameter` carries packed GGUF bytes with logical shape and BF16 dtype,
  supporting ordinary parameter assignment and structural projection splits
  without a Diffusers dependency. Existing Diffusers parameters remain supported.
- `TensorSlice.get_nbytes()` describes stored bytes independently of logical
  shape and dtype; `requires_activation()` identifies source representations
  that need Offload conversion before module execution.

### Fixed

- A CUDA/HIP invalid-value refusal during host registration leaves that storage
  pageable, allowing shared-relay collectives to continue with synchronous
  copies. The refusal preserves unrelated registrations and does not prevent
  later storage in the acquisition from being pinned. Errors from prior GPU
  work and unexpected runtime errors still propagate.

## [0.10.0rc6] - 2026-09-20

### Changed

- `piper-kernels` is a required dependency. It is pure Python and declares no
  dependency beyond `torch`, so requiring it does not change the install
  footprint, and it removes the only reason the repository could not share the
  kernel package's code.
- Stochastic rounding comes from `piper_kernels.stochastic_quantization`, which
  Piper Kernels 0.7.2 makes public. Both repositories carried the same seeded
  draw, integer rounding, and codebook selection; two implementations of one
  reproducible draw cannot be held in agreement by review alone, and a merge's
  seed only reproduces a result if every backend applying it rounds the same
  way. Piper Offload keeps the parts that have no upstream equivalent: the
  8-bit float codebook, and the sorted-codebook, E2M1, and float8 selections in
  its LoRA kernels. It also adopts the kernel package's names for the shared
  primitives, so `random_uniform`, `seed_argument`, `stochastic_round_to_int`,
  and `stochastic_codebook_indices` mean one thing across both repositories.
- The `convrot` extra is removed. Every ConvRot path needs NumPy and TorchAO
  and nothing else, which is exactly what the `torchao` extra already declared,
  so the two extras had identical contents once `piper-kernels` became
  required. Install `torchao` for Piper ConvRot INT8 and NVFP4 support.
- The `gguf` extra depends on `piper-offload[torchao,triton]`. GGUF weights are
  decoded by ConvRot INT8's Triton converter, which has no portable fallback,
  so both were already required in fact.
- The `all` extra is a self-reference to the individual extras rather than a
  hand-copied union of their contents.

### Fixed

- Piper ConvRot NVFP4 weights are recognized under every extra that claims to
  support them. The former `convrot` extra installed TorchAO but not NumPy,
  which TorchAO's `mx_formats` kernels import at module scope; the resulting
  `ImportError` was caught as "format unavailable", so ConvRot NVFP4 tensors
  were silently ignored rather than reported as a missing dependency.

## [0.10.0rc5] - 2026-09-20

### Added

- `LoRAFactor` carries an intrinsic `scaling`, the checkpoint's own `alpha / rank`
  magnitude. `LoRAFactor.scaled()` composes it with the extrinsic strength into
  `ScaledLoRAFactor.coefficient`, the one coefficient every merge and routing
  path applies.
- `Adapter.from_state_dict()` reads a factor's magnitude from a `.alpha` entry
  beside its `.lora_A.weight` and `.lora_B.weight`, which is where adapters put
  it. A caller that folded `alpha / rank` into the factors themselves no longer
  has to: that fold is host arithmetic, so it replaced a mapped checkpoint
  tensor with an anonymous one, which could not then be pinned through an owned
  copy. Factors without an `.alpha` are unchanged, so pre-scaled adapters keep
  working.

### Changed

- `ScaledLoRAFactor` holds one scalar, `coefficient`, in place of `strength`.
  It is the strength already composed with the factor's intrinsic scaling, so no
  application path has to remember to combine them, and `LoRAFactor.scaled()`
  is now the way to build one rather than a documented path nothing took.
- `.alpha` joins `.lora_A.weight`, `.lora_B.weight`, `.delta.weight` and
  `.delta.bias` as a reserved adapter suffix, so a key ending in it names a
  factor's magnitude rather than a complete parameter value. An `.alpha`
  without a factor pair, or one holding more than a single element, is
  refused.
- `PinManager.clear()` now frees the evicted copies together on a small pool,
  with the manager's lock released, instead of one at a time while holding it.
  Unmapping is page-table teardown, and it is most of what eviction costs:
  releasing the 32 GB H3 transformer drops from 2.09 s to 1.21 s, of which
  0.49 s is the native unregistration that stays serial because the driver
  serializes it anyway. A caller racing `clear()` can now see the budget
  available just before the memory is back.

## [0.10.0rc4] - 2026-09-19

### Fixed

- Reading a checkpoint no longer deadlocks when a garbage collection frees a
  mapping while the provenance table is locked. The table's cleanup runs from a
  `weakref.finalize` callback, which the collector runs in whatever thread
  triggered it, including one already inside a locked block, so the lock is now
  reentrant.

## [0.10.0rc3] - 2026-09-19

### Added

- Add `MappedCheckpoint`, a read-only safetensors reader with `safe_open`'s
  surface (`keys`, `metadata`, `get_tensor`, `get_slice`). Tensors are views
  into a mapping that cannot be written, so no registration or transfer can
  copy its pages, and each tensor's storage records the open file and byte
  range it came from, exposed by `file_slice()` for positional reads. The
  mapping lives as long as any tensor over it and is never closed explicitly.
  Headers are validated before any tensor is built.

### Changed

- A tensor from `MappedCheckpoint` now pins through an owned page-aligned
  copy filled from the file with positional reads and registered, instead of
  staying pageable: transfers read the copy under their lease through
  `transfer_()`, the module's tensors keep pointing at the
  read-only mapping, and evicting the copy unregisters and frees it.
  The copies of one acquisition fill together, in slices, on a pool sized
  to the logical core count. `PinStats.copy_bytes` reports the copies' share
  of `pinned_bytes`. Pinning the 32 GB H3 transformer from a warm page cache
  takes 1.7 s, and reacquiring it while registered 2 ms.
- `max_pinned_bytes` defaults to half of the memory available to the process,
  physical RAM or the tightest cgroup limit on the process's cgroup and its
  ancestors when that is lower, rounded down to OS pages, instead of `None`, because owned copies cost RAM where
  in-place registration did not. Zero still disables registration and `None`
  still removes the cap. If the memory cannot be determined, the default is
  zero.
- Every adapter's `copy_to_gpu()` must copy through the new public
  `transfer_()` helper, which reads a pinned copy when one exists and raises
  on an asynchronous transfer of pinned storage outside a lease; the
  built-in adapters do.
  Routed LoRA factors are held under a pageable lease while their hooks are
  installed, since they are staged on every forward.
- Every host transfer now runs under a pin lease, and `PinManager.acquire()`
  takes `pin=`. With it, the default used by streaming, rolling, and the
  relay, the lease registers what the budget allows. Without it, used by
  resident block uploads, `HostComponent` uploads, and the optimizer
  copy-back, the lease holds existing registrations and tracks pageable
  sources but registers nothing, so which storage is pinned is unchanged. A
  failed synchronization keeps the lease open until cleanup succeeds.
  `HostModuleLoadPlan.storage_tensors()` and
  `HostModuleInstance.trainable_storage_tensors()` enumerate the storage a
  transfer touches.
- Piper never writes into a file mapping. `HostParam` copies a trainable
  parameter out of storage the process does not own at capture, and
  `merge_adapter()` replaces such a target by an independent parameter under
  every tied name before merging. Frozen, unmerged parameters keep their
  mappings as before.
- `RuntimeHostRegistration.unregister()` issues the native call even when a
  stale error from earlier runtime work is pending, logging that error
  instead of leaving the registration and its budget reservation behind.

### Removed

- Remove the bounded staging window that copied Linux checkpoint mappings
  through pinned buffers. Mapped checkpoints register in place on every
  platform again.

## [0.10.0rc2] - 2026-09-13

### Added

- Add `ResourceCache.evict_bytes()` for one-shot, policy-driven release of an
  approximate number of inactive cache bytes without changing the persistent
  cache budget. `ModelCache` inherits the same public operation.
- Add experimental `SequentialExecutor` in `piper_offload.sequential` for two
  ordinary DTensor ranks sharing one process, GPU and compute stream. Supports
  compiled inference and streamed weights with local SUM, all-gather, broadcast
  and scatter. SUM accumulates in FP32 without tensor-sized scratch. Requires
  Triton and disabled CUDA graphs; local cleanup remains available after errors.
- Add opt-in `register_relay_backend()` in `piper_offload.communication`.
  The experimental `piper_relay` process group implements blocking SUM
  all-reduce for FP32, FP16 and BF16, plus broadcast, scatter and all-gather
  through CPU Gloo. Supports normal DTensor initialization, uneven/empty
  shards, functional coalesced collectives, and tested Inductor redistribution
  forwards with CUDA graphs disabled. Low-precision reductions accumulate in
  FP32 on the CPU; copy collectives preserve payload bits. Accelerator
  transfers use temporary CPU staging under the existing pin budget. Includes
  CPU, shared-GPU, and two-physical-GPU correctness tests.
- Add opt-in `RelayOptions(transport="shared")` for same-machine copy collectives.
  Two outgoing shared host slots per rank provide simultaneous peer exchange
  without Gloo payload copies. Large slots use 4 KiB alignment for DMA.
  Ready/free signals guard DMA completion and slot
  reuse. Local contributions stay on the device. Peer rounds reuse one bounded
  arena, including each rank's existing Gloo reduction workspace. Shared exchange
  failures require group recreation; the original Gloo transport remains available.

### Changed

- Share pin-lease handling between staging modes and reuse validated all-gather
  output views.
- Stream relay collectives through one reusable CPU buffer per process group.
  Add `RelayOptions(staging_bytes=...)`, defaulting to 8 MiB, with rank agreement
  checks and shutdown cleanup. The bound includes FP32 reduction accumulators;
  idle pin registrations remain reusable and evictable. Reject unsafe all-gather
  aliases before chunking. Failed collectives may leave completed chunks updated.
- Add opt-in double/triple buffering with `RelayOptions(pipeline_buffers=2|3)`
  inside the same staging allocation. Overlap pinned downloads/uploads with
  CPU communication while preserving blocking completion and pageable fallback.

### Fixed

- Preserve Piper NVFP4 `high_first` packing order through host/device movement,
  DTensor reconstruction and requantization. High-first merges use the reference
  path when the raw Triton merge only supports low-first packing.

## [0.10.0rc1] - 2026-09-11

### Added

- Preserve static ConvRot INT8 convolution activation scales through host capture,
  mmap reconstruction, storage accounting, identity, and GPU transfer. Convolution
  weights use the shared adapter and reject unsupported matrix-only updates.

### Changed

- Import Piper tensor representations from `piper_kernels.weights` and require
  Piper Kernels 0.7.0rc6 for optional Piper backends.
- Move the supported PyTorch line to 2.14 and Triton to 3.8, including Windows.
  Update Triton helper annotations for the new type declarations.

## [0.9.0] - 2026-09-05

Promote the 0.9.0 release candidates to stable, including the changes documented
under 0.9.0rc1, 0.9.0rc2, and 0.9.0rc3 below.

### Changed

- Default `PinManager.max_pinned_bytes` and the process-wide `host_pin_manager`
  budget to `None` (no application byte limit). Streaming and rolling register
  host backing opportunistically up to CUDA/HIP capacity, reclaiming idle pins
  and falling back to pageable storage when capacity is exhausted. Set the
  budget to `0` to disable registration or to a finite byte count to cap it.

## [0.9.0rc3] - 2026-09-04

### Added

- Wire ordinary streaming and compiled rolling to host pin leases for their
  acquired CUDA working sets. Leases cover resolved replacement sources,
  quantized metadata, buffers, and optimizer backing; release waits for copies
  and leaves registrations in the idle LRU for reactivation. CPU and resident
  execution do not acquire pins. The default pin budget remains zero.
  Initial uploads on a separate stream wait for prior work on reused CUDA
  allocations before writing the target. Pin ownership now lives uniformly in
  the block component; CUDA runtimes own transfer completion and remain
  independent of registration policy.

- Add `PinManager`, `PinLease`, `PinStats`, and the process-wide
  `host_pin_manager` for in-place CUDA/HIP host registration. Whole allocations
  share reference-counted leases and an idle LRU under a finite page-rounded
  budget or opportunistically up to native capacity. Capacity failures reclaim
  unrelated idle registrations before leaving the rest of an acquisition
  pageable without repeated native calls. Source disposal retires registrations,
  and failed cleanup retains storage and accounting for retry. The native
  backend clears handled runtime errors without hiding prior GPU failures.
  Registration has a zero-byte default budget.

- Add required `TensorAdapter.storage_tensors(state)` enumeration and expose
  it through `HostParam.storage_tensors()` and `HostBuffer.storage_tensors()`.
  Enumeration returns existing physical CPU tensors, including quantized
  payloads and tensor-valued metadata, without copying or materialization.
  DTensor delegates to local shard storage; meta parameters return no tensors.

- Add direct GGUF-to-ConvRot INT8 offload for existing Diffusers
  `GGUFParameter` objects. Packed GGUF bytes remain in host backing and in a
  reusable GPU staging buffer; Piper Kernels decodes, rotates, and requantizes
  directly into reusable BF16 ConvRot INT8 storage on every activation or
  rolling refill without materializing a dense source weight. The adapter
  derives the largest compatible ConvRot group size from 256, 64, and 16.
  Active targets use the existing ConvRot LoRA, dense/mixed merge, and compiled
  block paths without a target-policy API. Permanent merge rejects updates to
  packed GGUF sources during preflight, while exact parameter-value replacement
  remains supported.

### Changed

- Make `ModelCache` unbounded: its constructor no longer accepts a host-byte
  limit, and built model and adapter stores remain cached until explicit
  eviction. Compatible complete pageable CPU allocations and non-empty views
  into non-resizable storage now transfer from resource factories into host
  backing, preserving checkpoint file mappings through split parameters. The
  OS controls their pageable residency while `host_pin_manager` separately
  bounds registered pages. `ModelSpec` and `AdapterSpec` byte estimates now
  default to zero because model-cache admission no longer uses them.

- Replace the synthetic pageable-versus-staging benchmark with a benchmark of
  actual streaming and rolling runtimes across pin budgets, cold registration,
  retained registrations, and component switching. Report native registration
  timing, raw session samples, and output checks for dense and ConvRot INT8 backing.

- Unify model and adapter backing as owned pageable CPU storage. Rename the
  `Pinned*` storage primitives and modules to `Host*`, and replace the tensor
  adapter's `clone_pin()` contract with `capture_host()`. Packed quantized
  representations and their movement and merge capabilities are preserved.
  Host capture no longer allocates pinned memory; streaming runtimes register
  backing through the separate global pin budget.

### Removed

- Remove `HostBacking`, construction-time `host_backing` / `pin_memory`
  switches, and the `AdoptableTensorAdapter.adopt_host()` contract. Remove
  `ResourceCache.empty_host_cache` and its PyTorch host-allocator flush path.
  The old APIs have no compatibility aliases.

- Remove the vendored pure-PyTorch GGUF-to-dense dequantization path in favor
  of the direct Piper Kernels conversion contract.

## [0.9.0rc2] - 2026-09-03

### Added

- Allow exact-name `ParameterValue` sources to retain offload-capable physical
  representations with registered tensor adapters, floating compute dtypes,
  and compatible logical-shape metadata. The replacement source is
  authoritative for allocation, layout, quantization metadata, and loaded
  bytes. Exact activation and permanent merge do not require dense-merge or
  dequantization support.
- Make complete parameter values independent of adapter strength by default.
  Set `scale_parameter_values=True` on `Adapter.from_state_dict()` or
  `AdapterSpec`, or `scale_with_strength=True` on an individual
  `ParameterValue`, to opt into scaling. Non-unit scaling uses the existing
  dequantize and dense-merge capabilities for one terminal requantization;
  zero-strength adapters remain inactive.
- Replace activation-time post-copy hook registries and backing overrides with
  immutable parameter load plans. Adapter overrides select a source, an
  update, or both; each component resolves them against model backing before
  allocation so resident, streaming, and rolling execution share one explicit
  load path.

### Changed

- Treat tensor payload numerical validity as the caller's responsibility.
  Construction, validation, activation, and permanent merge no longer perform
  finiteness preflight scans over parameter values, additive deltas,
  transformed LoRA factors, or model quantization metadata. Scalar adapter
  strengths remain finite-checked.

## [0.9.0rc1] - 2026-09-02

### Added

- Add the adapter-owned `merge_dense_` capability alongside `merge_lora_`.
  Dense-only and mixed dense + LoRA parameter deltas now stage one full-rank
  logical update and delegate it through this capability, allowing supported
  quantized targets to requantize exactly once. Quanto, bitsandbytes 4-bit and
  8-bit, TorchAO scaled/static FP8, INT8, MX, NVFP4, Piper ConvRot INT8/NVFP4,
  plain tensors, and their supported DTensor compositions opt in; GGUF and
  TorchAO INT4 tile-packed remain unsupported.
  Target-only and staged-update validation are separate capabilities, and
  composing adapters can expose one shared locality contract for both merge
  representations.
- Add dense specializations to every built-in Triton quantized LoRA merge
  kernel. Standard CUDA layouts now use the same dequantize/update/requantize
  pipeline for factorized and full-rank updates, with reference fallbacks for
  supported nonstandard layouts and stochastic nested bitsandbytes 4-bit
  scales.
- Delegate ConvRot INT8 and NVFP4 dense and mixed updates to Piper Kernels'
  public in-place `add_`, including stochastic-rounding seeds, and require
  `piper-kernels[convrot]>=0.7.0rc1` for the optional integration.

## [0.8.0] - 2026-09-02

### Added

- Add `ParameterDelta` and `ParameterDeltaTransform` for combined low-rank and
  full-rank additive updates to existing plain floating-point parameters.
  `Adapter.from_state_dict()` recognizes the exact `.delta.weight` and
  `.delta.bias` suffixes; a dense weight delta composes with that parameter's
  LoRA factors under one adapter strength.

### Changed

- Change `AdapterTarget` to `ParameterDelta | ParameterValue`. LoRA factors
  are now the optional low-rank representation within a parameter delta;
  exact-name parameter values retain their meta-only replacement semantics.
  Routed mode remains factor-only, and dense deltas for quantized targets are
  intentionally deferred.
- Simplify parameter-value conversion to use ordinary target-dtype rounding,
  including underflow to zero, and narrow parameter values to conventional
  floating-point tensors rather than plain float8 storage.
- Reject non-finite strengths when scaled adapter representations are created,
  so merge and routed execution enforce the same invariant.
- Reject dense parameter deltas for plain float8 targets during preflight;
  full-rank updates currently require conventional floating-point storage.
- Accumulate combined LoRA and dense terms into one update tensor before
  mutating a low-precision base parameter, avoiding an intermediate base
  rounding step.

### Removed

- Remove legacy `lora_B.bias` storage and execution. Represent an additive
  bias update with the canonical `.delta.bias` suffix; routed mode remains
  factor-only.

## [0.7.0] - 2026-09-02

### Added

- Treat every non-factor entry passed to `Adapter.from_state_dict()` as an
  exact-name `ParameterValue`. These merge-only values populate storage-free
  model parameters represented by frozen plain floating-point meta tensors.
  Values may be scaled during materialization and work across
  resident, streaming, rolling, and automatic block modes and permanent
  merges. Targets must use non-overlapping dense strided layouts with zero
  storage offset so validation can reject unsupported materialization before
  mutating the model.

### Changed

- Separate low-rank and meta-parameter execution into `LoRATransform` and
  `ParameterValueTransform`, both following the shared `ParameterTransform`
  protocol.
- Generalize the cached mixed update resource as `Adapter`, with one immutable
  `AdapterTarget` union per exact parameter name. Each target is directly a
  `LoRAFactor` or `ParameterValue`; the two are mutually exclusive for one
  target. Model-cache and activation APIs use the corresponding generalized
  adapter terminology.

### Removed

- Remove the resource-level `LoRA`, `LoRAMode`, `LoRASpec`, and `merge_lora`
  APIs. Use `Adapter`, `AdapterMode`, `AdapterSpec`, and `merge_adapter`
  instead.

## [0.6.1] - 2026-09-01

### Added

- Add `block_mode="auto"` to select rolling independently for supported block
  groups and fall back to whole-block streaming for other groups.
- Add dedicated `ConvRotNVFP4Tensor` pinning, movement, rolling, identity, and
  LoRA integration. Reconstruction preserves the rotation group and all
  canonical NVFP4 metadata; merge-mode LoRA delegates factors and the optional
  stochastic-rounding seed to Piper Kernels' in-place `addmm_` operation.

### Changed

- Allow the ConvRot optional backend to use Piper Kernels 0.6 while retaining
  compatibility with the 0.3 through 0.5 series. ConvRot NVFP4 movement is
  available with 0.6.0; merge-mode LoRA requires the kernel-owned `addmm_`
  introduced in 0.6.1 and otherwise fails closed with an upgrade message.

## [0.6.0] - 2026-08-31

### Changed

- Rename `StreamedComponent` to `BlockComponent` and standardize the resident,
  streaming, and rolling block runtime names.
- Replace `stream_blocks` and `BlockCompileConfig.rolling` with a single
  `block_mode` setting for resident, whole-block streaming, or rolling
  execution. The selected mode applies to ordinary and transient block paths;
  transience controls working-set lifetime only.
- Rename `stream_trainable_weights` to `include_block_trainables` so the option
  describes block ownership independently of residency mode.

## [0.5.1] - 2026-08-31

### Added

- Add opt-in partial LoRA target application. A LoRA built with
  `allow_partial_targets=True` applies the intersection of its targets and a
  model's parameters in activation-scoped merge, routed, and permanent merge
  paths; strict target validation remains the default.

### Changed

- Allow the ConvRot optional backend to use Piper Kernels 0.5 while retaining
  compatibility with the 0.3 and 0.4 series.

### Fixed

- Preserve compatible concrete NVFP4 subclasses across pinned-host and device
  reconstruction, layout identity, requantization, and streamed LoRA merging.

## [0.5.0] - 2026-08-30

### Added

- Add explicit `BlockComponent.acquire()` and `release()` operations that
  can cycle a block streamer's CUDA working set without ending its activation
  session. Activation still acquires immediately, preserving existing model
  behavior.
- Add the same acquire/release lifecycle to `PinnedComponent`, allowing its
  bulk CUDA working set to cycle independently from its activation session.
- Add `ModelOffloader.register_forward_hook()` for caller-owned native PyTorch
  hooks addressed by fully-qualified module name.
- Add `transient_block_paths` to `ModelOffloader` for streamed CUDA pools that
  release after their final blocks and reacquire after the root model forward
  without runtime-specific coordination or a redundant block-0 wraparound
  refill. Ordinary `block_paths` pools remain resident.
- Add `transient_paths` for named modules whose independent CUDA working sets
  release after their forwards and reacquire after the root model forward.

### Changed

- Allow `ModelOffloader`, `ModelCache`, and `merge_lora()` to apply the same
  LoRA more than once. Each occurrence contributes its supplied strength.

### Removed

- Remove the `prefix_paths` and `suffix_paths` model selectors and their
  boundary-scoped CUDA runtime. Non-streamed model state is resident for the
  activation again.

## [0.4.1] - 2026-08-29

### Changed

- Allow the ConvRot optional backend to use Piper Kernels 0.4 while retaining
  compatibility with the 0.3 series.

## [0.4.0] - 2026-08-29

### Added

- Allow callers to select `prefix_paths` and `suffix_paths` module paths whose
  frozen non-block state is loaded only before or after the central streamed
  block span. Successful forwards asynchronously prefetch the next prefix
  after the model-done event, reducing peak CUDA residency and overlapping
  inter-step work while preserving pinned/adopted backing, quantized adapters,
  LoRA merge hooks, and compiled block execution.

### Changed

- Rename the public streamed-model selector from `blocks_attr` to
  `block_paths`; the new boundary selectors use the matching `prefix_paths`
  and `suffix_paths` names.

## [0.3.0] - 2026-08-28

### Added

- Allow `ResourceCache` and `ModelCache` budgets to be resized at runtime via
  `resize()` or `max_cache_bytes` assignment, with policy-driven eviction and
  atomic failure when leased entries prevent a shrink.
- Add experimental `BlockCompileConfig(rolling=True)` inference for homogeneous
  dense, TorchAO-family, Quanto, GGUF, and Piper ConvRot INT8 blocks. Inductor
  inserts per-parameter refills after final graph use and waits at first use so
  resident and prefetched state share one GPU target without a whole-block
  readiness stall; the mode composes after Piper Kernels graph passes, models
  lifecycle callbacks as non-mutating ordered effects with late scheduler-only
  dependencies to preserve compute kernel autotuning without forced reader
  materialization, and preserves supported merge-mode LoRA hooks.

### Changed

- Make streamed scheduling strategy-owned: ordinary streaming uses one active
  block plus one asynchronous lookahead target, while rolling compilation uses
  one shared parameter target. Remove the public `StreamConfig` residency,
  prefetch-depth, and cyclic-traversal knobs; traversal wraparound is handled
  internally.

## [0.2.5] - 2026-08-17

### Added

- Allow `BlockCompileConfig` to forward a copied Inductor `options` mapping to
  every streamed block's `torch.compile` call, including Piper Kernels'
  `convrot_int8_compile_options()` graph-pass configuration.

### Changed

- Update Piper ConvRot INT8 integration for Piper Kernels 0.3: use the new
  `piper_kernels.linear.convrot` package and `from_quantized` factory.

## [0.2.4] - 2026-08-14

### Added

- Support optional legacy PEFT `<module>.lora_B.bias` vectors in cached LoRA
  resources, activation-scoped resident and block-streamed merge, permanent
  merge, and routed residuals. Modern A/B-only LoRAs retain their existing
  path; merge requires an existing plain dense base bias, while routed mode
  remains valid for bias-less `nn.Linear` targets.

### Changed

- Use stochastic rounding by default when merging LoRA updates into quantized
  weights so sub-step updates are not systematically rounded away. Dense
  merges remain exact, routed LoRA is unaffected, and callers can pass
  `stochastic_rounding=False` for deterministic requantization.

## [0.2.3] - 2026-08-13

### Fixed

- Reduce peak host memory while pinning streamed structured-tensor models by
  retaining only lightweight pre-validation metadata, releasing replaced
  source wrappers block by block, and allocating final pinned destinations
  directly without intermediate pageable clones.

## [0.2.2] - 2026-08-10

### Added

- Add a composable `triton` acceleration extra that selects `triton-windows`
  on Windows and upstream `triton` on Linux. Individual quantization extras and
  Piper ConvRot remain portable without it, while `all` includes the accelerated
  backends. Exercise the Windows selection and portable test suite on Windows CI.

### Fixed

- Resolve TorchAO from its portable PyPI wheel on Windows, where PyTorch's CUDA
  13.0 index does not publish a compatible TorchAO wheel.

## [0.2.1] - 2026-08-10

### Added

- Forward Piper Offload's reproducible per-target stochastic-rounding seed to
  Piper ConvRot INT8 `addmm_` LoRA merges.

## [0.2.0] - 2026-08-09

### Added

- Add boolean opt-in stochastic rounding for quantized LoRA merges across Quanto, bitsandbytes,
  TorchAO FP8/INT8/MX/NVFP4, and DTensor-composed weights. Automatic per-target, per-merge seed
  selection remains internal to LoRA merge; deterministic rounding remains the default and Piper ConvRot
  INT8 reports stochastic merge as unsupported. Each quantized adapter composes both modes
  through its existing requantization method: deterministic representation construction followed
  by optional stochastic terminal-code recoding. Standard CUDA layouts perform that terminal
  selection in their existing Triton kernels; nested bitsandbytes 4-bit scales retain the reference path.
- Add public `derive_seed(*parts)` as the canonical stable unsigned 64-bit seed derivation
  utility for Piper Offload and downstream adapters.
- Treat exact-zero LoRA strengths as inactive before target lookup, factor staging, hook
  installation, or cache leasing.

### Fixed

- Recompute data-dependent Quanto qint8/qfloat8 weight scales after LoRA merges in both
  generic and CUDA paths, including safe exact-zero blocks.
- Merge TorchAO INT8 LoRA factors in the stored SmoothQuant/AWQ weight coordinates while
  preserving activation pre-scales and calibration metadata.
- Repair exact-zero TorchAO FP8 PerGroup blocks in the generic requantization path.
- Preflight adapter-specific quantized merge constraints before mutating any model weight.

## [0.1.0] - 2026-08-03

### Added

- Policy-driven resource and model caches with lease-aware LRU eviction and reusable model,
  LoRA, and general-object stores.
- Whole-model pinned-host offloading and asynchronous block streaming with configurable
  residency, prefetching, optional block compilation, and trainable-weight support.
- Activation-scoped merged and routed LoRA application, including format-specific CUDA merge
  kernels and tensor-parallel DTensor composition.
- Tensor adapters for dense, bitsandbytes, GGUF, optimum-quanto, Piper ConvRot INT8, and TorchAO
  scaled-FP8, INT8, MX, NVFP4, and INT4 tile-packed weights.
- Public tensor-adapter registration for downstream tensor subclasses.
- Python 3.14, PyTorch 2.13, TorchAO 0.18, Apache-2.0 licensing, and the Piper Offload package
  identity.

[Unreleased]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc16...HEAD
[0.10.0rc16]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc15...v0.10.0rc16
[0.10.0rc15]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc14...v0.10.0rc15
[0.10.0rc14]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc13...v0.10.0rc14
[0.10.0rc13]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc12...v0.10.0rc13
[0.10.0rc12]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc11...v0.10.0rc12
[0.10.0rc11]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc10...v0.10.0rc11
[0.10.0rc10]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc9...v0.10.0rc10
[0.10.0rc9]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc8...v0.10.0rc9
[0.10.0rc8]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc7...v0.10.0rc8
[0.10.0rc7]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc6...v0.10.0rc7
[0.10.0rc6]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc5...v0.10.0rc6
[0.10.0rc5]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc4...v0.10.0rc5
[0.10.0rc4]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc3...v0.10.0rc4
[0.10.0rc3]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc2...v0.10.0rc3
[0.10.0rc2]: https://github.com/Boffee/piper-offload/compare/v0.10.0rc1...v0.10.0rc2
[0.10.0rc1]: https://github.com/Boffee/piper-offload/compare/v0.9.0...v0.10.0rc1
[0.9.0]: https://github.com/Boffee/piper-offload/compare/v0.9.0rc3...v0.9.0
[0.9.0rc3]: https://github.com/Boffee/piper-offload/compare/v0.9.0rc2...v0.9.0rc3
[0.9.0rc2]: https://github.com/Boffee/piper-offload/compare/v0.9.0rc1...v0.9.0rc2
[0.9.0rc1]: https://github.com/Boffee/piper-offload/compare/v0.8.0...v0.9.0rc1
[0.8.0]: https://github.com/Boffee/piper-offload/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Boffee/piper-offload/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/Boffee/piper-offload/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Boffee/piper-offload/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/Boffee/piper-offload/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Boffee/piper-offload/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/Boffee/piper-offload/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Boffee/piper-offload/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Boffee/piper-offload/compare/v0.2.5...v0.3.0
[0.2.5]: https://github.com/Boffee/piper-offload/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/Boffee/piper-offload/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/Boffee/piper-offload/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/Boffee/piper-offload/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/Boffee/piper-offload/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Boffee/piper-offload/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Boffee/piper-offload/releases/tag/v0.1.0
