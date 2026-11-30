# Host memory

Piper keeps reusable model state on the CPU and uses a two-sub-tier host
memory hierarchy for repeated transfers. Caching a model, pinning bytes for
DMA, and holding a warm private pageable copy after pin eviction are separate
decisions controlled by independent budgets.

| What is retained | Control | What it accounts for |
|---|---|---|
| Models and adapters | [Cache budget and eviction](models.md#releasing-and-inspecting-resources) | Logical backing bytes in cached stores |
| Tier 2a pinned memory & CUDA/HIP registrations | `host_pin_manager.max_pinned_bytes` | Tier 2a pinned checkpoint slabs (with sticky `PinnedBounceRing` reported separately in `stats.bounce_bytes`) |
| Tier 2b private overflow memory | `host_pin_manager.max_private_bytes` | Tier 2b private pageable overflow slabs holding evicted checkpoint copies |

These are not limits on total process RSS. Total managed Tier 2a + Tier 2b
host memory is bounded by `max_pinned_bytes + max_private_bytes` (plus the sticky
16 MiB `PinnedBounceRing` when active). Unpinned file mappings and allocations
outside the managed arenas remain under OS page-cache management.

## Set host memory budgets

```python
from piper_offload import host_pin_manager

host_pin_manager.max_pinned_bytes = 4 * 1024**3
host_pin_manager.max_private_bytes = 2 * 1024**3
```

Defaults are derived from physical RAM, bounded on Linux by the tightest cgroup
memory limit (`memory.max` / `memory.limit_in_bytes`) on the process or its
ancestors, and rounded down to whole OS pages:

- **Linux:** `max_pinned_bytes` defaults to 70% of available memory and
  `max_private_bytes` defaults to 10%.
- **Windows:** `max_pinned_bytes` defaults to 45% of physical RAM (leaving headroom
  below Windows WDDM commit limits) and `max_private_bytes` defaults to 30%.

Cgroup discovery assumes `/sys/fs/cgroup`; set explicit budgets on hosts with a
custom mount. If memory discovery fails, defaults fall back to zero with a
warning. Configuration does not initialize CUDA.

Set `max_pinned_bytes` to `0` to disable `host_pin_manager` registrations and the
bounce ring (`piper_relay` and `piper_parallel` staging buffers register directly
outside this budget), or `None` to register up to available CUDA/HIP runtime
capacity. Reducing
`max_pinned_bytes` evicts idle registrations immediately (demoting eligible
Tier 2a checkpoint copies into Tier 2b when `max_private_bytes` allows); active
leases remain pinned until those leases close.

Set `max_private_bytes` to `0` to disable Tier 2b private overflow retention
without affecting Tier 2a, or `None` to allow unbounded Tier 2b growth. Lowering
`max_private_bytes` immediately evicts least recently used idle Tier 2b copies.
`max_private_bytes` is independent of `max_pinned_bytes` and accounts solely for
Tier 2b private slab reservations.

A pin lease holds storage until a transfer finishes; it does not decide whether
to request registration. Piper's built-in runtimes choose as follows:

| Transfer | Requests new registration |
|---|---|
| Streamed or partially cached offloaded units | Yes: the transfer repeats |
| `ExpertSlabPool` misses and `prefetch()` with `bypass=False` ([streaming](streaming.md#stream-keyed-slabs-expertslabpool)) | Yes: slots may evict and reload under shared pressure |
| `ExpertSlabPool` misses and `prefetch()` with `bypass=True` | No: pageable lease |
| Resident remainder and all-resident preloaded units (without a shared `VramBudget`) | No: pageable lease |
| CPU execution | No lease |

A pageable lease can hold an existing Tier 2a registration or warm Tier 2b copy;
it requests no new registrations. See [streaming](streaming.md) for offloading
and VRAM budget modes, and [adapters](adapters.md) for adapter usage.

## Inspect and release memory

Inspect the manager's current accounting with:

```python
print(host_pin_manager.stats)
```

| Measurement | Meaning |
|---|---|
| `pinned_bytes` | Reserved Tier 2a pinned slab arena bytes (equals `copy_bytes`) |
| `copy_bytes` | Reserved Tier 2a pinned slab arena bytes for checkpoint copies |
| `bounce_bytes` | Reserved sticky `PinnedBounceRing` bytes for pipelined CUDA transfers (tracked separately from `max_pinned_bytes`) |
| `private_copy_bytes` | Reserved Tier 2b private pageable slab arena bytes |
| `max_pinned_bytes` / `max_private_bytes` | Configured Tier 2a pin ceiling / independent Tier 2b private ceiling |
| `registrations` / `idle_registrations` | Current pinned Tier 2a entries / those available for eviction |
| `active_leases` | Open pin leases, including pageable and Tier 2b leases |
| `registration_failures` / `unregistration_failures` | Runtime registration and cleanup failure counts |

These statistics describe `host_pin_manager` arenas and registrations, not
total RSS or OS file-cache residency.

When a lease closes, its Tier 2a entries stay in an idle LRU for reuse, and
Tier 2a slabs remain pre-pinned across evictions and refills to avoid repeated
`cudaHostRegister` / `cudaHostUnregister` calls. Entries stay cached in the LRU
until evicted by budget pressure, invalidated explicitly with
`host_pin_manager.forget(tensors)` or `clear()`, or released when a non-global
`PinManager` instance is garbage-collected.

`host_pin_manager.clear()` releases all idle Tier 2a and Tier 2b copies, trims
empty slabs, and closes the bounce ring, while keeping active leases valid.
`host_pin_manager.forget(tensors)` releases idle cached entries for specific
`FileTensor` descriptors immediately and marks active entries to drop once
their remaining leases close. Any bytes remaining in `stats` after `clear()`
belong to active leases; failed unregistrations detach from budget accounting
and retain their backing mapping safely in process memory without retries.

## Preserve checkpoint backing

Factories transfer ownership of compatible complete pageable CPU allocations
and non-empty views into non-resizable storage. This preserves mapped weights
assigned directly into a model. Device tensors, pinned CPU tensors, partial
views into ordinary resizable allocations, and incompatible layouts are copied
into pageable CPU storage. Quantized formats retain their packed bytes, scales,
and reconstruction metadata. Capture alone never registers memory.

Factory-produced tensors must not be mutated afterwards. Models must be frozen
(`requires_grad=False`) before capture, and captured host bytes are immutable.
`merge_adapter()` copies a mapped target before modifying it. **Piper never
writes into a file mapping.**

[`CheckpointManifest`](../src/piper_offload/checkpoint.py) parses single
`.safetensors`, sharded `*.safetensors.index.json`, and `.gguf` headers without
creating memory mappings and closes all OS file descriptors before returning.
Backing checkpoint files must remain unchanged while live `FileTensor` or
`GgufEntry` descriptors exist; reads verify file identity and metadata before
allocating host buffers or starting transfers.

For a checkpoint whose keys match a `meta` model shell, pass manifest entries
directly to `ModelStore.from_entries()` to keep weights lazy and handle-free on
disk without reading weight payloads at load time:

```python
from piper_offload import CheckpointManifest, ModelStore

manifest = CheckpointManifest.open("model.safetensors")
model = build_model_on_meta().eval().requires_grad_(False)
store = ModelStore.from_entries({name: manifest[name] for name in manifest})
offloader = store.bind(model)
```

See [formats](formats.md) for `QuantizedEntry`, `TrellisEntry`, and `GgufEntry`
handle-free loading, and [models](models.md#reusable-model-stores) for caching
and binding reusable `ModelStore` instances.

- **Bounded synchronous reads:** `CheckpointManifest.read_bytes(name, *, max_bytes=...)`,
  `CheckpointManifest.read_tensor(name, *, max_bytes=...)`, and
  `FileTensor.read_bytes(*, max_bytes=...)` require an explicit `max_bytes`
  bound. `GgufEntry.slice_rows(start, end).data` returns a row-sliced
  `FileTensor` without eagerly copying or mapping the checkpoint.
- **Leased streaming transfers:** Acquire a pageable transfer lease (reusing
  any existing Tier 2a/2b cache entries without requesting new pins) over
  `FileTensor` slices with `TransferLease.start(manager, tensors, device)`,
  issue asynchronous copies through `transfer_(target, source, non_blocking=True)`,
  and release the lease with `lease.finish()` once transfers are queued.

## Direct I/O, Tier 2a/2b arenas, and bounce streaming

Handle-free `FileTensor` descriptors are never pinned in place; checkpoint
files stay untouched, and reads reuse a bounded streaming handle cache (up to
32 idle handles):

1. **Tier 2a pre-pinned slab arena:** Pinning a checkpoint storage allocates a
   span inside a chunked, page-aligned pinned slab (`HostSlabArena`, 128 MiB
   default slabs) and fills it through `DirectFileReader` (`O_DIRECT` on POSIX,
   `FILE_FLAG_NO_BUFFERING` on Windows, with automatic coalescing and buffered
   `preadv` fallback on filesystems such as `tmpfs`). Evicting an idle copy for
   another tensor reuses the existing registered slab without unregistration.
2. **Tier 2b private overflow arena:** When pin-budget pressure or capacity
   retry evicts an idle Tier 2a copy, the manager copies it into a private
   pageable `HostSlabArena` bounded independently by `max_private_bytes`. A
   later pinning acquisition promotes the copy back into Tier 2a in RAM without
   re-reading disk.
3. **Lazy sticky `PinnedBounceRing`:** Transfers to CUDA from Tier 2b
   private copies, uncached checkpoint `FileSlice` tensors, or eligible pageable
   CPU tensors stream through a sticky pre-pinned circular staging ring
   (`PinnedBounceRing`, `4 x 4 MiB = 16 MiB` default, disabled when
   `bounce_slots == 0` or `max_pinned_bytes == 0`, and released on `clear()` or
   when `max_pinned_bytes = 0`). Its reservation is reported separately via
   `stats.bounce_bytes` rather than counting against `max_pinned_bytes`. An
   uncached `FileSlice -> CUDA` transfer reads straight from disk through the
   bounce ring to the GPU without leaving extra bytes in host RAM.

Plain CPU `torch.Tensor` inputs are never pinned in place by `host_pin_manager`;
they stay pageable on leases (`registered_bytes == 0`) and stream to CUDA
through the sticky `PinnedBounceRing` when eligible (falling back to PyTorch's
pageable copy otherwise). (`piper_relay` and `piper_parallel` staging and
shared host buffers register directly with CUDA/HIP on first accelerator use
outside `host_pin_manager` budgets and unregister on teardown or slot discard,
falling back to synchronous pageable copies if registration is unavailable or
refused.)

## Custom transfers

Custom asynchronous transfers need a lease that lasts until their host reads
finish. Use `transfer_()` so Tier 2a, Tier 2b, uncached `FileTensor`, and
pageable CPU sources use the optimal data path:

```python
import torch
from piper_offload import CheckpointManifest, host_pin_manager, transfer_

manifest = CheckpointManifest.open("model.safetensors")
source = manifest["weight"]
target = torch.empty(source.shape, dtype=source.dtype, device="cuda")
stream = torch.cuda.Stream()

# Request Tier 2a pinning for FileTensor spans you will transfer repeatedly.
with host_pin_manager.acquire([source]) as lease:
    with torch.cuda.stream(stream):
        transfer_(target, source, non_blocking=True)
    stream.synchronize()
    print(lease.registered_bytes, lease.pageable_bytes)
```

The lease's `registered_bytes` and `pageable_bytes` count unique requested
storage bytes without page rounding. Use `pin=False` for one-time transfers;
it holds existing Tier 2a registrations or Tier 2b copies, requests no new
registrations, and lets `transfer_()` stream uncached checkpoints and plain CPU
tensors through the bounce ring when enabled. The manager does not synchronize
GPU streams during asynchronous transfers, so retaining and closing the lease
at the right time is the caller's job. `transfer_()` rejects asynchronous reads
of pinned Tier 2a storage without a lease, while synchronous
(`non_blocking=False`) transfers complete before returning.

For captured model backing, pass the sources returned by
`HostParam.storage_tensors()` and `HostBuffer.storage_tensors()`. Enumeration
does not copy or pin; it returns plain tensors and handle-free
`FileTensor` descriptors, delegates DTensor to its local shard, and returns
nothing for meta parameters. It reads disk only to resolve small metadata an
adapter must validate on the host: the first enumeration of a variable-row
trellis entry reads and validates its file-backed `row_widths` once, and then
returns that CPU copy so leases, staging, and CPU execution share it.
For plain CPU tensor allocation sizes use `tensor.untyped_storage()`: a tensor's
`data_ptr()` and `nbytes` describe only its view. Deduplicate storages when
counting them.

### Registration and failure behavior

`HostSlabArena` Tier 2a and Tier 2b spans are page-aligned and keyed by
`(FileRef, offset, length)`. Multiple `FileTensor` views over the same byte
range share one cached copy. Plain CPU `torch.Tensor` inputs are accounted in
`lease.pageable_bytes` without calling `cudaHostRegister` on caller pointers.

A `FileTensor` left pageable stays pageable until all its active leases close,
even if capacity becomes available. Calling `host_pin_manager.forget(tensors)`
drops cached entries for those `FileTensor`s and releases them as soon as
remaining leases close. Using `vram_budget_bytes=0` frees each offloaded unit's
GPU target slot on unit exit without closing the session's host pin lease; host
pin leases close when the model deactivates.

A runtime capacity failure evicts unrelated idle Tier 2a entries and retries the
current allocation. If capacity remains unavailable, the rest of that
acquisition stays pageable. An invalid-value refusal affects only that slab
attempt; later requests still run. Allocation or Direct I/O read failures also
leave affected `FileTensor`s pageable. Unexpected runtime errors propagate as
`HostRegistrationError`; errors from prior GPU work are not hidden. Failed
unregistration of a Tier 2a slab, `PinnedBounceRing`, or relay/parallel staging
buffer detaches the mapping from active ownership and retains the backing
mapping safely in process memory without further retries.

[Back to the README](../README.md)
