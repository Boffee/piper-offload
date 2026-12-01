"""Closed-dispatch host weight storage, GPU transfer, and in-place merge mechanics.

Piper Offload represents every captured host parameter directly using a closed
union of concrete types (:data:`HostWeight` / :data:`StateDictValue`):

- Plain ``torch.Tensor`` (frozen pageable CPU storage or a floating-point ``meta``
  placeholder),
- :class:`~piper_offload.FileBackedTensor` (handle-free contiguous file range),
- :class:`~piper_offload.QuantizedCheckpointTensor` (RAM- or file-backed
  ``piper_kernels.weights.QuantizedWeight`` storage and transcode configuration).

Registered buffers use ``HostSource = torch.Tensor | FileBackedTensor`` directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from .file_tensor import FileBackedTensor
from .pin_manager import HostSource, transfer_
from .quantized_checkpoint_tensor import (
    QuantizedCheckpointTensor,
    active_pool_layout,
    direct_quantized_layout_signature,
    metadata_key,
    weight_capabilities,
)


@dataclass(frozen=True, slots=True)
class ZeroWeight:
    """Virtual zero-valued weight used to materialize a meta parameter from deltas."""

    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True, slots=True)
class MergeCapabilities:
    """In-place merge capabilities for an active weight representation."""

    addmm: bool
    add: bool
    broadcast: bool
    format_name: str


type StateDictValue = torch.Tensor | FileBackedTensor | QuantizedCheckpointTensor
"""A tensor or checkpoint descriptor accepted by model and adapter state-dict capture."""

type HostWeight = StateDictValue | ZeroWeight

_SCRATCH_ALIGNMENT = 256
_SCRATCH_BUCKET_MIN_BYTES = 2 * 1024 * 1024


@dataclass(slots=True)
class HostParamTarget:
    """Active GPU storage and wrapper for one host parameter weight."""

    param: nn.Parameter
    target_layout: tuple[object, ...]
    gpu_target_bytes: int
    _dst_slots: tuple[torch.Tensor, ...] | None = None


# --- low-level layout & capture helpers -------------------------------------


def param_representation(param: torch.Tensor) -> torch.Tensor:
    """Return the tensor that carries ``param``'s runtime representation."""
    return param.data if type(param) is nn.Parameter else param


def _is_plain_meta_placeholder(
    target: torch.Tensor,
    logical_shape: tuple[int, ...],
) -> bool:
    """Return whether ``target`` is a plain strided ``meta`` tensor with ``logical_shape``."""
    return (
        type(target) is torch.Tensor
        and target.is_meta
        and target.layout is torch.strided
        and tuple(target.shape) == logical_shape
    )


def capture_host_tensor(t: torch.Tensor) -> torch.Tensor:
    """Transfer ownership of compatible contiguous CPU storage or copy into pageable host memory."""
    source = t.detach()
    source_storage = source.untyped_storage() if source.layout is torch.strided else None
    owns_complete_storage = False
    if source_storage is not None:
        storage_span = (
            0
            if source.numel() == 0
            else 1 + sum((size - 1) * stride for size, stride in zip(source.shape, source.stride(), strict=True))
        )
        owns_complete_storage = (
            source.storage_offset() == 0
            and source_storage.nbytes() == storage_span * source.element_size()
        )
    transferable_storage = owns_complete_storage or (
        source.device.type == "cpu"
        and source_storage is not None
        and source.numel() > 0
        and not source_storage.resizable()
    )
    if (
        source.device.type == "cpu"
        and not source.is_pinned()
        and transferable_storage
        and source.is_contiguous()
    ):
        return source

    with torch.inference_mode(False):
        host = torch.empty_like(
            source,
            device="cpu",
            memory_format=torch.contiguous_format,
            pin_memory=False,
        )
        host.copy_(source)
    return host


# --- tensor identity & activation detection ---------------------------------


def _storage_identity(t: torch.Tensor) -> object:
    ptr = t.data_ptr()
    if ptr != 0:
        return ptr
    if t.layout is torch.strided:
        return ("storage", t.untyped_storage()._cdata)
    return ("tensor", id(t))


def _physical_tensor_id(t: torch.Tensor) -> tuple[object, ...]:
    return (
        t.device,
        _storage_identity(t),
        t.dtype,
        tuple(t.shape),
        t.stride(),
        t.storage_offset(),
        t.is_conj(),
        t.is_neg(),
    )


def optional_tensor_id(t: torch.Tensor | FileBackedTensor | None) -> tuple[object, ...] | None:
    """Identity key fragment for one (possibly absent) storage tensor or :class:`FileBackedTensor`."""
    if t is None:
        return None
    if isinstance(t, FileBackedTensor):
        if t.nbytes == 0:
            return ("file-empty", id(t), t.dtype, t.shape)
        return ("file", t.file_ref, t.offset, t.nbytes, t.dtype, t.shape)
    return _physical_tensor_id(t)


def _validate_quantized_weight(t: QuantizedWeight) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tensors, metadata = t.as_storage()
    for name, tensor in tensors.items():
        if not tensor.is_contiguous():
            raise ValueError(f"{type(t).__name__} storage tensor {name!r} must be contiguous")
    return tensors, metadata


def _active_probe_for_weight(t: QuantizedWeight) -> torch.Tensor:
    default_active = t.default_active_type
    if default_active is not None and default_active is not type(t):
        with torch.inference_mode(False):
            return t.empty_active(default_active, device="meta")
    return t


def tensor_id(t: torch.Tensor) -> tuple[object, ...]:
    """Hashable identity key distinguishing tied weights from independent ones."""
    if isinstance(t, QuantizedWeight):
        tensors, metadata = _validate_quantized_weight(t)
        default_active = t.default_active_type
        active_type: type[torch.Tensor] = type(t) if default_active is None else default_active
        sorted_meta = tuple(sorted(metadata.items()))
        return (
            "piper-kernels-quantized",
            *((name, optional_tensor_id(s)) for name, s in tensors.items()),
            tuple(t.shape),
            t.stride(),
            type(t),
            active_type,
            tuple((key, metadata_key(val)) for key, val in sorted_meta),
        )
    if type(t) is torch.Tensor or type(t) is nn.Parameter:
        return ("regular", *_physical_tensor_id(t))
    raise NotImplementedError(
        f"Unsupported tensor type {type(t).__name__!r}. "
        "Piper Offload supports plain torch.Tensor and "
        "piper_kernels.weights.QuantizedWeight subclasses."
    )


def param_tensor_id(param: nn.Parameter) -> tuple[object, ...]:
    """Return a storage-based identity key for tied-parameter detection."""
    if param.is_meta or param.numel() == 0:
        return ("__identity_param__", id(param))
    return tensor_id(param_representation(param))


def buffer_tensor_id(buffer: torch.Tensor) -> tuple[object, ...]:
    """Return a storage-based identity key for tied-buffer detection."""
    if buffer.numel() == 0:
        return ("__empty_buf__", id(buffer))
    return tensor_id(buffer)


def requires_activation(tensor: StateDictValue) -> bool:
    """Whether a stored representation needs Offload activation before module execution.

    Storage-only quantized weights (``capabilities.direct_execution == False``,
    such as ``GgufTensor``) require CUDA activation before execution. Other
    supported tensors can execute directly in their stored representation.
    """
    if isinstance(tensor, QuantizedCheckpointTensor):
        return (
            _is_transcoded(tensor)
            and not weight_capabilities(tensor._meta_probe()).direct_execution
        )
    if isinstance(tensor, FileBackedTensor):
        return False
    rep = param_representation(tensor)
    if isinstance(rep, QuantizedWeight):
        default_active = rep.default_active_type
        return (
            default_active is not None
            and default_active is not type(rep)
            and not weight_capabilities(rep).direct_execution
        )
    return False


# --- capture ----------------------------------------------------------------


def _validate_meta_param(rep: torch.Tensor) -> None:
    if type(rep) is not torch.Tensor:
        raise NotImplementedError(
            f"Meta parameters require a plain torch.Tensor representation; got {type(rep).__name__}."
        )
    if rep.layout is not torch.strided:
        raise ValueError(f"Meta parameters must use a strided layout; got {rep.layout}.")
    if not rep.is_floating_point():
        raise ValueError(f"Meta parameters must be floating-point; got {rep.dtype}.")


def _capture_quantized_weight(t: QuantizedWeight) -> QuantizedCheckpointTensor:
    tensors, metadata = _validate_quantized_weight(t)
    captured_storage: dict[str, FileBackedTensor | torch.Tensor] = {
        name: capture_host_tensor(slot) for name, slot in tensors.items()
    }
    return QuantizedCheckpointTensor(
        type(t),
        captured_storage,
        metadata,
        logical_shape=tuple(t.shape),
    )


def _capture_live_tensor(t: torch.Tensor) -> HostWeight:
    rep = param_representation(t)
    if isinstance(rep, QuantizedWeight):
        return _capture_quantized_weight(rep)
    if type(rep) is torch.Tensor:
        return capture_host_tensor(rep)
    raise NotImplementedError(
        f"Unsupported tensor type {type(rep).__name__!r}. "
        "Piper Offload supports plain torch.Tensor and "
        "piper_kernels.weights.QuantizedWeight subclasses."
    )


def capture_host_param(param: nn.Parameter, *, repoint_plain: bool = True) -> HostWeight:
    """Capture a frozen ``nn.Parameter`` into immutable host backing.

    When ``repoint_plain=True`` (the low-peak model capture path), plain
    non-meta ``torch.Tensor`` parameters immediately have ``param.data``
    repointed at the captured CPU backing so replaced GPU or incompatible CPU
    storage is freed before capture finishes.
    """
    if param.requires_grad:
        raise ValueError(
            "Piper Offload is inference-only and requires frozen parameters (requires_grad=False)."
        )
    rep = param_representation(param)
    if rep.is_meta:
        _validate_meta_param(rep)
        return rep.detach()
    captured = _capture_live_tensor(rep)
    if repoint_plain and type(rep) is torch.Tensor and isinstance(captured, torch.Tensor):
        param.data = captured
    return captured


def capture_host_value(source: StateDictValue) -> HostWeight:
    """Capture a raw tensor, :class:`FileBackedTensor`, or :class:`QuantizedCheckpointTensor` without disk I/O."""
    if isinstance(source, FileBackedTensor):
        return source
    if isinstance(source, QuantizedCheckpointTensor):
        changed = False
        captured_slots: dict[str, FileBackedTensor | torch.Tensor] = {}
        for name in source._storage_names:
            slot = source.storage[name]
            if isinstance(slot, FileBackedTensor):
                captured_slots[name] = slot
            else:
                cap = capture_host_tensor(slot)
                if cap.untyped_storage()._cdata != slot.untyped_storage()._cdata:
                    changed = True
                captured_slots[name] = cap
        if not changed:
            return source
        return QuantizedCheckpointTensor(
            source.wrapper_type,
            captured_slots,
            dict(source.metadata),
            logical_shape=source.shape,
            active_type=source.active_type,
        )
    if isinstance(source, torch.Tensor):
        if source.requires_grad:
            raise ValueError("ModelStore/Adapter entries must be frozen (requires_grad=False).")
        rep = param_representation(source)
        if rep.is_meta:
            _validate_meta_param(rep)
            return rep.detach()
        return _capture_live_tensor(rep)
    raise TypeError(
        "Expected torch.Tensor, FileBackedTensor, or QuantizedCheckpointTensor; "
        f"got {type(source).__name__}."
    )


def is_host_weight(value: object) -> bool:
    """Whether ``value`` is a valid member of the closed :data:`HostWeight` union."""
    return isinstance(value, (torch.Tensor, FileBackedTensor, QuantizedCheckpointTensor, ZeroWeight))


# --- inspection & layout signatures -----------------------------------------


def _is_transcoded(weight: QuantizedCheckpointTensor) -> bool:
    return weight.active_type is not weight.wrapper_type


def is_meta_weight(weight: HostWeight) -> bool:
    """Whether ``weight`` is an unresolved ``meta`` parameter placeholder."""
    return type(weight) is torch.Tensor and weight.is_meta


def is_file_backed(weight: HostWeight) -> bool:
    """Whether ``weight`` retains any handle-free :class:`FileBackedTensor` slot."""
    if isinstance(weight, FileBackedTensor):
        return True
    if isinstance(weight, QuantizedCheckpointTensor):
        return any(isinstance(slot, FileBackedTensor) for slot in weight.storage.values())
    return False


def storage_sources(weight: HostWeight) -> tuple[HostSource, ...]:
    """Enumerate existing host backing sources (CPU tensors and :class:`FileBackedTensor`s)."""
    if is_meta_weight(weight) or isinstance(weight, ZeroWeight):
        return ()
    if isinstance(weight, QuantizedCheckpointTensor):
        return tuple(weight.storage[name] for name in weight._storage_names)
    return (weight,)


def logical_shape(weight: HostWeight) -> tuple[int, ...]:
    """Dense logical shape of a captured host weight or live tensor."""
    if isinstance(weight, (FileBackedTensor, QuantizedCheckpointTensor, ZeroWeight)):
        return weight.shape
    rep = param_representation(weight)
    if isinstance(rep, QuantizedWeight) or type(rep) is torch.Tensor:
        return tuple(rep.shape)
    raise NotImplementedError(f"Unsupported tensor type {type(rep).__name__!r}.")


def compute_dtype(weight: HostWeight) -> torch.dtype:
    """Logical compute dtype of a captured host weight or live tensor."""
    if isinstance(weight, (FileBackedTensor, QuantizedCheckpointTensor, ZeroWeight)):
        return weight.dtype
    rep = param_representation(weight)
    if isinstance(rep, QuantizedWeight):
        _validate_quantized_weight(rep)
        return _active_probe_for_weight(rep).dtype
    if type(rep) is torch.Tensor:
        return rep.dtype
    raise NotImplementedError(f"Unsupported tensor type {type(rep).__name__!r}.")


def weight_cache_bytes(weight: HostWeight) -> int:
    """Logical host bytes reserved in :class:`ResourceCache`."""
    return 0 if is_meta_weight(weight) or isinstance(weight, ZeroWeight) else weight.nbytes


def gpu_target_bytes(weight: HostWeight) -> int:
    """Unique GPU target storage bytes allocated by :func:`alloc_gpu_target`."""
    if is_meta_weight(weight):
        return 0
    if isinstance(weight, QuantizedCheckpointTensor):
        return weight._gpu_target_bytes
    return weight.nbytes


def target_layout(weight: HostWeight) -> tuple[object, ...]:
    """Hashable active GPU pool layout signature for a host weight or live tensor."""
    if isinstance(weight, (FileBackedTensor, ZeroWeight)):
        return ("regular", (weight.shape, weight.dtype, torch.strided))
    if isinstance(weight, QuantizedCheckpointTensor):
        return weight._target_layout
    rep = param_representation(weight)
    if isinstance(rep, QuantizedWeight):
        _validate_quantized_weight(rep)
        return active_pool_layout(_active_probe_for_weight(rep))
    if type(rep) is torch.Tensor:
        base = (tuple(rep.shape), rep.dtype, rep.layout)
        if rep.is_meta:
            return ("regular", ("meta", base, rep.stride(), rep.storage_offset()))
        return ("regular", base)
    raise NotImplementedError(
        f"Unsupported tensor type {type(rep).__name__!r}. "
        "Piper Offload supports plain torch.Tensor and "
        "piper_kernels.weights.QuantizedWeight subclasses."
    )


def representation_name(weight: HostWeight) -> str:
    """Human-readable representation name for :class:`EntrySchema`."""
    if is_meta_weight(weight):
        return "meta"
    if isinstance(weight, QuantizedCheckpointTensor):
        return weight.wrapper_type.__name__
    return "tensor"


# --- bind validation & preflight --------------------------------------------


def _accepts_quantized_bind_target(weight: QuantizedCheckpointTensor, target: torch.Tensor) -> bool:
    if _is_plain_meta_placeholder(target, weight.shape):
        return True
    if target.is_meta:
        return False
    try:
        if target_layout(target) == weight._target_layout:
            return True
    except NotImplementedError:
        return False
    return _is_transcoded(weight) and isinstance(target, weight.wrapper_type) and (
        direct_quantized_layout_signature(target) == direct_quantized_layout_signature(weight._meta_probe())
    )


def accepts_bind_target(weight: HostWeight, param: nn.Parameter) -> bool:
    """Return whether ``param`` is a compatible bind target for ``weight``."""
    if param.requires_grad:
        return False
    target = param_representation(param)
    if is_meta_weight(weight):
        assert isinstance(weight, torch.Tensor)
        return bool(
            type(target) is torch.Tensor
            and target.is_meta
            and target.layout is torch.strided
            and tuple(target.shape) == tuple(weight.shape)
            and target.dtype is weight.dtype
            and target.stride() == weight.stride()
            and target.storage_offset() == weight.storage_offset()
        )
    if isinstance(weight, QuantizedCheckpointTensor):
        return _accepts_quantized_bind_target(weight, target)
    return (
        type(target) is torch.Tensor
        and target.layout is torch.strided
        and tuple(target.shape) == tuple(weight.shape)
    )


def _reconstruct_quantized(
    weight: QuantizedCheckpointTensor,
    tensors: dict[str, torch.Tensor],
) -> QuantizedWeight:
    return weight.wrapper_type.from_storage(tensors, dict(weight.metadata))


def validate_cpu_activation(weight: HostWeight) -> None:
    """Raise when ``weight`` cannot execute on CPU."""
    if isinstance(weight, QuantizedCheckpointTensor) and _is_transcoded(weight):
        raise ValueError(
            f"{weight.wrapper_type.__name__} -> {weight.active_type.__name__} "
            "transcoding requires CUDA activation; CPU activation is unsupported."
        )


# --- CPU & GPU materialization and refill -----------------------------------


def make_cpu_param(weight: HostWeight) -> nn.Parameter:
    """Build the frozen resting :class:`nn.Parameter` wrapper for ``weight``."""
    with torch.inference_mode(False):
        if isinstance(weight, torch.Tensor):
            return nn.Parameter(weight, requires_grad=False)
        if isinstance(weight, (FileBackedTensor, ZeroWeight)) or is_file_backed(weight):
            return nn.Parameter(torch.empty(weight.shape, dtype=weight.dtype, device="meta"), requires_grad=False)
        return nn.Parameter(
            _reconstruct_quantized(weight, cast(dict[str, torch.Tensor], dict(weight.storage))),
            requires_grad=False,
        )


def materialize_cpu_param(weight: HostWeight, *, clone: bool = False) -> nn.Parameter:
    """Return a CPU-resident :class:`nn.Parameter`, reading file backing on demand."""
    if is_meta_weight(weight) or isinstance(weight, ZeroWeight):
        raise RuntimeError("A meta parameter cannot be materialized without an active parameter value.")
    with torch.inference_mode(False):
        if isinstance(weight, torch.Tensor):
            t = weight.clone(memory_format=torch.contiguous_format) if clone else weight
            return nn.Parameter(t, requires_grad=False)
        if isinstance(weight, FileBackedTensor):
            t = weight.read_cpu(max_bytes=None)
            if clone:
                t = t.clone(memory_format=torch.contiguous_format)
            return nn.Parameter(t, requires_grad=False)
        tensors: dict[str, torch.Tensor] = {}
        for name in weight._storage_names:
            slot = weight.storage[name]
            t = slot.read_cpu(max_bytes=None) if isinstance(slot, FileBackedTensor) else slot
            tensors[name] = t.clone(memory_format=torch.contiguous_format) if clone else t
        return nn.Parameter(_reconstruct_quantized(weight, tensors), requires_grad=False)


def _aligned_size(nbytes: int) -> int:
    return ((nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT) * _SCRATCH_ALIGNMENT


def _bucketed_scratch_bytes(total_bytes: int) -> int:
    if total_bytes < _SCRATCH_BUCKET_MIN_BYTES:
        return total_bytes
    bit = (total_bytes - 1).bit_length()
    step = 1 << max(20, bit - 4)
    return ((total_bytes + step - 1) // step) * step


def _stage_packed_tensors(
    host_tensors: tuple[HostSource, ...],
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Copy packed host slots into one 256-byte-aligned transient stream-ordered scratch buffer."""
    offsets: list[int] = []
    pos = 0
    for host in host_tensors:
        if isinstance(host, torch.Tensor) and not host.is_contiguous():
            raise ValueError("Transcode staging requires contiguous host tensors.")
        offsets.append(pos)
        pos += _aligned_size(host.nbytes)

    alloc_bytes = _bucketed_scratch_bytes(pos) if device.type == "cuda" else pos
    scratch = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
    staged: list[torch.Tensor] = []
    for host, offset in zip(host_tensors, offsets, strict=True):
        view = scratch[offset : offset + host.nbytes].view(host.dtype).view(host.shape)
        transfer_(view, host, non_blocking=non_blocking)
        staged.append(view)
    return tuple(staged)


def _alloc_gpu_tensor(
    weight: HostWeight,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    if isinstance(weight, torch.Tensor):
        return torch.empty_like(weight, device=device, memory_format=torch.contiguous_format), None
    if isinstance(weight, (FileBackedTensor, ZeroWeight)):
        return torch.empty(weight.shape, dtype=weight.dtype, device=device), None
    if _is_transcoded(weight):
        target = weight._meta_probe().empty_active(weight.active_type, device=device)
        if type(target) is torch.Tensor:
            return target, None
        tensors, _ = cast(QuantizedWeight, target).as_storage()
        return target, tuple(tensors.values())
    slot_map: dict[str, torch.Tensor] = {}
    for name in weight._storage_names:
        s = weight.storage[name]
        slot_map[name] = torch.empty(s.shape, dtype=s.dtype, device=device)
    rebuilt = _reconstruct_quantized(weight, slot_map)
    return rebuilt, tuple(slot_map[name] for name in weight._storage_names)


def alloc_gpu_target(weight: HostWeight, device: torch.device) -> HostParamTarget:
    """Allocate empty GPU storage and build the active :class:`nn.Parameter` wrapper."""
    if is_meta_weight(weight):
        raise RuntimeError("A meta parameter cannot be materialized without an active parameter value.")
    with torch.inference_mode(False):
        tensor, dst_slots = _alloc_gpu_tensor(weight, device)
        return HostParamTarget(
            param=nn.Parameter(tensor, requires_grad=False),
            target_layout=target_layout(weight),
            gpu_target_bytes=gpu_target_bytes(weight),
            _dst_slots=dst_slots,
        )


def copy_to_gpu(
    src: HostWeight,
    dst: HostParamTarget,
    *,
    non_blocking: bool = False,
) -> None:
    """Copy or transcode host bytes from ``src`` into pre-allocated ``dst``."""
    if is_meta_weight(src):
        raise RuntimeError("A meta parameter cannot be materialized without an active parameter value.")
    if isinstance(src, ZeroWeight):
        return
    dst_tensor = param_representation(dst.param)
    if isinstance(src, (torch.Tensor, FileBackedTensor)):
        transfer_(dst_tensor, src, non_blocking=non_blocking)
        return
    if not _is_transcoded(src):
        if dst._dst_slots is None:
            raise RuntimeError("Direct quantized GPU target is missing destination storage slots.")
        for name, d in zip(src._storage_names, dst._dst_slots, strict=True):
            transfer_(d, src.storage[name], non_blocking=non_blocking)
        return

    cpu_slot_names = src.wrapper_type.cpu_validated_slots
    validated_cpu: dict[str, torch.Tensor] = {}
    if cpu_slot_names:
        present = [n for n in cpu_slot_names if n in src.storage]
        if present:
            for n in present:
                raw = src.storage[n]
                if isinstance(raw, torch.Tensor):
                    validated_cpu[n] = raw
                else:
                    with torch.inference_mode(False):
                        cpu_slot = torch.empty(raw.shape, dtype=raw.dtype, device="cpu")
                        transfer_(cpu_slot, raw, non_blocking=False)
                    validated_cpu[n] = cpu_slot
            src._meta_probe().validate_cpu_slots(validated_cpu)

    present_items: list[tuple[str, HostSource]] = [
        (name, validated_cpu.get(name, src.storage[name])) for name in src._storage_names
    ]
    staged_views = _stage_packed_tensors(
        tuple(source for _, source in present_items),
        dst_tensor.device,
        non_blocking=non_blocking,
    )
    staged_map = {name: view for (name, _), view in zip(present_items, staged_views, strict=True)}
    staged_source = src.wrapper_type.from_storage(staged_map, dict(src.metadata))
    staged_source.transcode_into(dst_tensor)


# --- buffer helpers (directly over HostSource) ------------------------------


def capture_host_buffer(buffer: torch.Tensor) -> torch.Tensor:
    """Capture contiguous pageable CPU backing for a registered buffer."""
    return capture_host_tensor(buffer)


def buffer_target_layout(buf: HostSource) -> tuple[object, ...]:
    """Opaque target-compatibility layout for a host buffer."""
    if isinstance(buf, torch.Tensor):
        return (tuple(buf.shape), buf.dtype, buf.layout)
    return (buf.shape, buf.dtype, torch.strided)


def buffer_bind_layout(buf: HostSource) -> tuple[object, ...]:
    """Opaque bind-compatibility layout for a host or module buffer."""
    if isinstance(buf, torch.Tensor):
        return (type(buf), tuple(buf.shape), buf.layout)
    return (torch.Tensor, buf.shape, torch.strided)


def buffer_resting_tensor(buf: HostSource) -> torch.Tensor:
    """Return the CPU tensor or lightweight resting ``meta`` placeholder for a buffer."""
    if isinstance(buf, torch.Tensor):
        return buf
    with torch.inference_mode(False):
        return torch.empty(buf.shape, dtype=buf.dtype, device="meta")


def buffer_materialize_cpu(buf: HostSource) -> torch.Tensor:
    """Return CPU backing for a buffer, reading from disk if file-backed."""
    if isinstance(buf, torch.Tensor):
        return buf
    return buf.read_cpu(max_bytes=None)


def buffer_allocate_gpu(buf: HostSource, device: torch.device) -> torch.Tensor:
    """Allocate contiguous GPU target buffer storage."""
    return torch.empty(buf.shape, dtype=buf.dtype, device=device)


# --- closed-dispatch merge helpers ------------------------------------------


def validate_quantized_active_dtype(t: QuantizedWeight) -> torch.dtype:
    """Validate a live :class:`QuantizedWeight` once and return its active compute dtype."""
    _validate_quantized_weight(t)
    probe = _active_probe_for_weight(t)
    active_pool_layout(probe)
    return probe.dtype


def _is_plain_float8(dtype: torch.dtype) -> bool:
    return dtype.is_floating_point and torch.finfo(dtype).bits == 8


def _plain_merge_capabilities(dtype: torch.dtype) -> MergeCapabilities:
    ok = dtype.is_floating_point and not _is_plain_float8(dtype)
    return MergeCapabilities(addmm=ok, add=ok, broadcast=ok, format_name=str(dtype))


def merge_capabilities(target: HostWeight) -> MergeCapabilities:
    """Return in-place merge capabilities for a host weight or live active tensor."""
    if isinstance(target, (FileBackedTensor, ZeroWeight)):
        return _plain_merge_capabilities(target.dtype)
    if isinstance(target, QuantizedCheckpointTensor):
        caps = target._active_capabilities
        if caps is None:
            return _plain_merge_capabilities(target.dtype)
        return MergeCapabilities(
            addmm=caps.addmm_update,
            add=caps.add_update,
            broadcast=False,
            format_name=target.active_type.__name__,
        )
    rep = param_representation(target)
    if isinstance(rep, QuantizedWeight):
        _validate_quantized_weight(rep)
        rep = _active_probe_for_weight(rep)
        if isinstance(rep, QuantizedWeight):
            caps = weight_capabilities(rep)
            return MergeCapabilities(
                addmm=caps.addmm_update,
                add=caps.add_update,
                broadcast=False,
                format_name=type(rep).__name__,
            )
    if type(rep) is torch.Tensor:
        return _plain_merge_capabilities(rep.dtype)
    return MergeCapabilities(addmm=False, add=False, broadcast=False, format_name=type(rep).__name__)


def merge_lora_(
    target: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    alpha: float,
    *,
    beta: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Write ``beta * target + alpha * (b @ a)`` in place."""
    rep = param_representation(target)
    if isinstance(rep, QuantizedWeight):
        if not weight_capabilities(rep).addmm_update:
            raise ValueError(f"{type(rep).__name__} does not support in-place LoRA weight updates.")
        cast(Any, rep).addmm_(b, a, beta=beta, alpha=alpha, rounding_seed=rounding_seed)
        return
    if type(rep) is torch.Tensor:
        with torch.autocast(device_type=rep.device.type, enabled=False):
            if rep.shape == (b.shape[0], a.shape[1]):
                rep.addmm_(b, a, beta=beta, alpha=alpha)
            else:
                merge_dense_(rep, b @ a, alpha, beta=beta)
        return
    raise ValueError(f"{type(rep).__name__} does not support LoRA merge.")


def merge_dense_(
    target: torch.Tensor,
    update: torch.Tensor,
    alpha: float,
    *,
    beta: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Write ``beta * target + alpha * update`` in place."""
    rep = param_representation(target)
    if isinstance(rep, QuantizedWeight):
        if not weight_capabilities(rep).add_update:
            raise ValueError(f"{type(rep).__name__} does not support in-place dense weight updates.")
        cast(Any, rep).add_(update, alpha=alpha, beta=beta, rounding_seed=rounding_seed)
        return
    if type(rep) is torch.Tensor:
        with torch.autocast(device_type=rep.device.type, enabled=False):
            if beta == 1.0:
                rep.add_(update, alpha=alpha)
            elif beta == 0.0:
                rep.copy_(update if alpha == 1.0 else update.mul(alpha))
            else:
                rep.copy_(rep.mul(beta).add_(update, alpha=alpha))
        return
    raise ValueError(f"{type(rep).__name__} does not support dense parameter merge.")


__all__ = [
    "HostParamTarget",
    "HostWeight",
    "MergeCapabilities",
    "StateDictValue",
    "ZeroWeight",
    "accepts_bind_target",
    "alloc_gpu_target",
    "buffer_allocate_gpu",
    "buffer_bind_layout",
    "buffer_materialize_cpu",
    "buffer_resting_tensor",
    "buffer_target_layout",
    "buffer_tensor_id",
    "capture_host_buffer",
    "capture_host_param",
    "capture_host_tensor",
    "capture_host_value",
    "compute_dtype",
    "copy_to_gpu",
    "gpu_target_bytes",
    "is_file_backed",
    "is_host_weight",
    "is_meta_weight",
    "logical_shape",
    "make_cpu_param",
    "materialize_cpu_param",
    "merge_capabilities",
    "merge_dense_",
    "merge_lora_",
    "optional_tensor_id",
    "param_representation",
    "param_tensor_id",
    "representation_name",
    "requires_activation",
    "storage_sources",
    "target_layout",
    "tensor_id",
    "validate_cpu_activation",
    "validate_quantized_active_dtype",
    "weight_cache_bytes",
]
