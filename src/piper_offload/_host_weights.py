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

from dataclasses import dataclass
from typing import Any, Literal, cast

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

type StateDictValue = torch.Tensor | FileBackedTensor | QuantizedCheckpointTensor
"""A tensor or checkpoint descriptor accepted by model and adapter state-dict capture."""

type HostWeight = StateDictValue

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


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return canonical row-major strides matching ``torch.empty(shape).stride()``."""
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(shape[idx], 1)
    return tuple(strides)


def param_representation(param: torch.Tensor) -> torch.Tensor:
    """Return the tensor that carries ``param``'s runtime representation."""
    if type(param) is nn.Parameter or type(param) is torch.Tensor:
        return param.data
    return param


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


def capture_host_tensor(
    t: torch.Tensor,
    *,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    """Transfer ownership of compatible CPU storage or copy into pageable host memory."""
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
    requested_layout = (
        memory_format is torch.preserve_format
        or source.is_contiguous(memory_format=memory_format)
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
        and requested_layout
    ):
        return source

    with torch.inference_mode(False):
        if source.device.type != "cpu" and memory_format == torch.preserve_format:
            host = torch.empty_strided(
                tuple(source.shape),
                source.stride(),
                dtype=source.dtype,
                device="cpu",
                pin_memory=False,
            )
        else:
            host = torch.empty_like(
                source,
                device="cpu",
                memory_format=memory_format,
                pin_memory=False,
            )
        host.copy_(source)
    return host


def _empty_like_strided(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty_strided(tuple(t.shape), t.stride(), dtype=t.dtype, device=device)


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
        return ("file", t.file, t.offset, t.nbytes, t.dtype, t.shape)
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


def requires_activation(tensor: torch.Tensor) -> bool:
    """Whether a stored representation needs Offload activation before module execution.

    Storage-only quantized weights (``capabilities.direct_execution == False``,
    such as ``GgufTensor``) require CUDA activation before execution. Other
    supported tensors can execute directly in their stored representation.
    """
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
    if isinstance(t, QuantizedWeight):
        return _capture_quantized_weight(t)
    if type(t) is torch.Tensor or type(t) is nn.Parameter:
        return capture_host_tensor(t.data, memory_format=torch.contiguous_format)
    raise NotImplementedError(
        f"Unsupported tensor type {type(t).__name__!r}. "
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
        param = (
            cast(nn.Parameter, source)
            if issubclass(type(source), nn.Parameter)
            else nn.Parameter(source, requires_grad=False)
        )
        return capture_host_param(param, repoint_plain=False)
    raise TypeError(
        "Expected torch.Tensor, FileBackedTensor, or QuantizedCheckpointTensor; "
        f"got {type(source).__name__}."
    )


def is_host_weight(value: object) -> bool:
    """Whether ``value`` is a valid member of the closed :data:`HostWeight` union."""
    return isinstance(value, (torch.Tensor, FileBackedTensor, QuantizedCheckpointTensor))


# --- inspection & layout signatures -----------------------------------------


def _is_transcoded(weight: QuantizedCheckpointTensor) -> bool:
    return weight.resolved_active_type is not weight.wrapper_type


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
    if is_meta_weight(weight):
        return ()
    if isinstance(weight, QuantizedCheckpointTensor):
        return tuple(weight.storage[name] for name in weight._storage_names)
    return (weight,)


def logical_shape(weight: HostWeight) -> tuple[int, ...]:
    """Dense logical shape represented by ``weight``."""
    return tuple(weight.shape) if isinstance(weight, torch.Tensor) else weight.shape


def compute_dtype(weight: HostWeight) -> torch.dtype:
    """Logical compute dtype for operations using ``weight``."""
    return weight.dtype


def weight_cache_bytes(weight: HostWeight) -> int:
    """Logical host bytes reserved in :class:`ResourceCache`."""
    return 0 if is_meta_weight(weight) else weight.nbytes


def gpu_target_bytes(weight: HostWeight) -> int:
    """Unique GPU target storage bytes allocated by :func:`alloc_gpu_target`."""
    if is_meta_weight(weight):
        return 0
    if isinstance(weight, QuantizedCheckpointTensor):
        return weight._gpu_target_bytes
    return weight.nbytes


def target_layout(weight: HostWeight) -> tuple[object, ...]:
    """Hashable active GPU pool layout signature for ``weight``."""
    if isinstance(weight, torch.Tensor):
        base = (tuple(weight.shape), weight.dtype, weight.layout)
        if weight.is_meta:
            return ("regular", ("meta", base, weight.stride(), weight.storage_offset()))
        return ("regular", base)
    if isinstance(weight, FileBackedTensor):
        return ("regular", (weight.shape, weight.dtype, torch.strided))
    return weight._target_layout


def target_layout_for_tensor(t: torch.Tensor) -> tuple[object, ...]:
    """Hashable active GPU pool layout signature for a live tensor or parameter."""
    rep = param_representation(t)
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
        if target_layout_for_tensor(target) == weight._target_layout:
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
        (type(target) is torch.Tensor or type(target) is nn.Parameter)
        and target.layout is torch.strided
        and tuple(target.shape) == tuple(weight.shape)
    )


def _active_meta_representation(weight: QuantizedCheckpointTensor) -> torch.Tensor:
    probe = weight._meta_probe()
    if not _is_transcoded(weight):
        return probe
    with torch.inference_mode(False):
        return probe.empty_active(weight.resolved_active_type, device="meta")


def _reconstruct_quantized(
    weight: QuantizedCheckpointTensor,
    tensors: dict[str, torch.Tensor],
) -> QuantizedWeight:
    return weight.wrapper_type.from_storage(tensors, dict(weight.metadata))


def validation_representation(weight: HostWeight) -> torch.Tensor:
    """Return a zero-I/O CPU or ``meta`` tensor representation for merge preflight."""
    if isinstance(weight, torch.Tensor):
        return weight
    if isinstance(weight, FileBackedTensor):
        with torch.inference_mode(False):
            return torch.empty(weight.shape, dtype=weight.dtype, device="meta")
    if _is_transcoded(weight):
        return _active_meta_representation(weight)
    if is_file_backed(weight):
        return weight._meta_probe()
    return _reconstruct_quantized(weight, cast(dict[str, torch.Tensor], dict(weight.storage)))


def validate_cpu_activation(weight: HostWeight) -> None:
    """Raise when ``weight`` cannot execute on CPU."""
    if isinstance(weight, QuantizedCheckpointTensor) and _is_transcoded(weight):
        raise ValueError(
            f"{weight.wrapper_type.__name__} -> {weight.resolved_active_type.__name__} "
            "transcoding requires CUDA activation; CPU activation is unsupported."
        )


def validate_permanent_update(target: object) -> None:
    """Raise when ``target`` cannot be updated permanently in place."""
    if isinstance(target, QuantizedCheckpointTensor):
        if _is_transcoded(target):
            raise ValueError(
                f"Permanent updates to transcoded {target.wrapper_type.__name__} parameters "
                "are unsupported; use activation-time adapter merge instead."
            )
        return
    if isinstance(target, QuantizedWeight):
        default_active = target.default_active_type
        if default_active is not None and default_active is not type(target):
            raise ValueError(
                f"Permanent updates to {type(target).__name__} parameters "
                "are unsupported; use activation-time adapter merge instead."
            )


# --- CPU & GPU materialization and refill -----------------------------------


def make_cpu_param(weight: HostWeight) -> nn.Parameter:
    """Build the frozen resting :class:`nn.Parameter` wrapper for ``weight``."""
    with torch.inference_mode(False):
        if isinstance(weight, torch.Tensor):
            return nn.Parameter(weight, requires_grad=False)
        if isinstance(weight, FileBackedTensor) or is_file_backed(weight):
            return nn.Parameter(torch.empty(weight.shape, dtype=weight.dtype, device="meta"), requires_grad=False)
        return nn.Parameter(
            _reconstruct_quantized(weight, cast(dict[str, torch.Tensor], dict(weight.storage))),
            requires_grad=False,
        )


def materialize_cpu_param(weight: HostWeight, *, clone: bool = False) -> nn.Parameter:
    """Return a CPU-resident :class:`nn.Parameter`, reading file backing on demand."""
    if is_meta_weight(weight):
        raise RuntimeError("A meta parameter cannot be materialized without an active parameter value.")
    with torch.inference_mode(False):
        if isinstance(weight, torch.Tensor):
            t = weight.clone(memory_format=torch.contiguous_format) if clone else weight
            return nn.Parameter(t, requires_grad=False)
        if isinstance(weight, FileBackedTensor):
            t = weight.read_cpu()
            if clone:
                t = t.clone(memory_format=torch.contiguous_format)
            return nn.Parameter(t, requires_grad=False)
        tensors: dict[str, torch.Tensor] = {}
        for name in weight._storage_names:
            slot = weight.storage[name]
            t = slot.read_cpu() if isinstance(slot, FileBackedTensor) else slot
            tensors[name] = t.clone(memory_format=torch.preserve_format) if clone else t
        return nn.Parameter(_reconstruct_quantized(weight, tensors), requires_grad=False)


def clone_cpu_param(weight: HostWeight) -> nn.Parameter:
    """Return an independent writable CPU clone of ``weight``."""
    if is_meta_weight(weight):
        raise RuntimeError("A meta parameter cannot be cloned without an active parameter value.")
    return materialize_cpu_param(weight, clone=True)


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
    if isinstance(weight, FileBackedTensor):
        return torch.empty(weight.shape, dtype=weight.dtype, device=device), None
    if _is_transcoded(weight):
        target = weight._meta_probe().empty_active(weight.resolved_active_type, device=device)
        if type(target) is torch.Tensor:
            return target, None
        tensors, _ = cast(QuantizedWeight, target).as_storage()
        return target, tuple(tensors.values())
    slot_map: dict[str, torch.Tensor] = {}
    for name in weight._storage_names:
        s = weight.storage[name]
        slot_map[name] = (
            _empty_like_strided(s, device)
            if isinstance(s, torch.Tensor)
            else torch.empty(s.shape, dtype=s.dtype, device=device)
        )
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
    dst_tensor = dst.param.data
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
                validated_cpu[n] = (
                    raw if isinstance(raw, torch.Tensor) else raw.read_cpu(max_bytes=raw.nbytes)
                )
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


def materialize_weight(
    weight: HostWeight,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> nn.Parameter:
    """Build and populate a one-shot parameter representation on ``device``."""
    if is_meta_weight(weight):
        raise RuntimeError("A meta parameter cannot be materialized without an active parameter value.")
    if device.type == "cpu":
        return materialize_cpu_param(weight)
    if device.type != "cuda":
        raise ValueError(f"Host weight materialization supports CPU and CUDA devices; got {device}.")
    target = alloc_gpu_target(weight, device)
    copy_to_gpu(weight, target, non_blocking=non_blocking)
    return target.param


# --- buffer helpers (directly over HostSource) ------------------------------


def capture_host_buffer(buffer: torch.Tensor) -> torch.Tensor:
    """Capture contiguous pageable CPU backing for a registered buffer."""
    return capture_host_tensor(buffer, memory_format=torch.contiguous_format)


def buffer_target_layout(buf: HostSource) -> tuple[object, ...]:
    """Opaque target-compatibility layout for a host buffer."""
    if isinstance(buf, torch.Tensor):
        return (tuple(buf.shape), tuple(buf.stride()), buf.dtype, buf.layout)
    return (buf.shape, contiguous_strides(buf.shape), buf.dtype, torch.strided)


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
    return buf.read_cpu()


def buffer_allocate_gpu(buf: HostSource, device: torch.device) -> torch.Tensor:
    """Allocate contiguous GPU target buffer storage."""
    if isinstance(buf, torch.Tensor):
        return torch.empty_like(buf, device=device)
    return torch.empty(buf.shape, dtype=buf.dtype, device=device)


# --- closed-dispatch merge helpers ------------------------------------------


def tensor_logical_shape(t: torch.Tensor) -> tuple[int, ...]:
    """Dense logical shape of a live or validation tensor."""
    if isinstance(t, QuantizedWeight) or type(t) is torch.Tensor or type(t) is nn.Parameter:
        return tuple(t.shape)
    raise NotImplementedError(f"Unsupported tensor type {type(t).__name__!r}.")


def quantized_value_compute_dtype(t: QuantizedWeight) -> torch.dtype:
    """Validate a :class:`QuantizedWeight` value representation once and return its active compute dtype."""
    _validate_quantized_weight(t)
    probe = _active_probe_for_weight(t)
    active_pool_layout(probe)
    return probe.dtype


def tensor_compute_dtype(t: torch.Tensor) -> torch.dtype:
    """Logical compute dtype of a live or validation tensor."""
    if isinstance(t, QuantizedWeight):
        _validate_quantized_weight(t)
        return _active_probe_for_weight(t).dtype
    if type(t) is torch.Tensor or type(t) is nn.Parameter:
        return t.dtype
    raise NotImplementedError(f"Unsupported tensor type {type(t).__name__!r}.")


def _reject_plain_float8(target: torch.Tensor, operation: str) -> None:
    if target.dtype.is_floating_point and torch.finfo(target.dtype).bits == 8:
        raise ValueError(
            f"{operation} do not support float8 targets with plain storage; got {target.dtype}."
        )


def _validate_quantized_update_capability(
    weight: QuantizedWeight,
    *,
    kind: Literal["addmm", "add"],
) -> QuantizedWeight:
    _validate_quantized_weight(weight)
    caps = weight_capabilities(weight)
    supported = caps.addmm_update if kind == "addmm" else caps.add_update
    if not supported:
        op_name = "LoRA" if kind == "addmm" else "dense"
        raise ValueError(f"{type(weight).__name__} does not support in-place {op_name} weight updates.")
    return weight


def validate_broadcast_merge(target: torch.Tensor) -> None:
    """Validate broadcast additive merge support for ``target``."""
    if type(target) is torch.Tensor or type(target) is nn.Parameter:
        _reject_plain_float8(target, "Broadcast merges")
        return
    raise ValueError(
        f"{type(target).__name__} does not support broadcast additive merges; "
        "updates must match the target's full logical shape."
    )


def validate_lora_merge(target: torch.Tensor) -> None:
    """Validate LoRA merge support for ``target``."""
    if isinstance(target, QuantizedWeight):
        _validate_quantized_update_capability(target, kind="addmm")
        return
    if type(target) is torch.Tensor or type(target) is nn.Parameter:
        _reject_plain_float8(target, "LoRA merges")
        return
    raise ValueError(f"{type(target).__name__} does not support LoRA merge.")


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
    if isinstance(target, QuantizedWeight):
        cast(Any, _validate_quantized_update_capability(target, kind="addmm")).addmm_(
            b, a, beta=beta, alpha=alpha, rounding_seed=rounding_seed
        )
        return
    if type(target) is torch.Tensor or type(target) is nn.Parameter:
        if target.shape == (b.shape[0], a.shape[1]):
            target.addmm_(b, a, beta=beta, alpha=alpha)
        else:
            with torch.autocast(device_type=target.device.type, enabled=False):
                merge_dense_(target, b @ a, alpha, beta=beta)
        return
    raise ValueError(f"{type(target).__name__} does not support LoRA merge.")


def validate_dense_merge(target: torch.Tensor) -> None:
    """Validate dense merge support for ``target``."""
    if isinstance(target, QuantizedWeight):
        _validate_quantized_update_capability(target, kind="add")
        return
    if type(target) is torch.Tensor or type(target) is nn.Parameter:
        _reject_plain_float8(target, "Dense merges")
        return
    raise ValueError(f"{type(target).__name__} does not support dense parameter merge.")


def merge_dense_(
    target: torch.Tensor,
    update: torch.Tensor,
    alpha: float,
    *,
    beta: float = 1.0,
    rounding_seed: int | None = None,
) -> None:
    """Write ``beta * target + alpha * update`` in place."""
    if isinstance(target, QuantizedWeight):
        cast(Any, _validate_quantized_update_capability(target, kind="add")).add_(
            update, alpha=alpha, beta=beta, rounding_seed=rounding_seed
        )
        return
    if type(target) is torch.Tensor or type(target) is nn.Parameter:
        if beta == 1.0:
            target.add_(update, alpha=alpha)
        else:
            target.copy_(target.mul(beta).add_(update, alpha=alpha))
        return
    raise ValueError(f"{type(target).__name__} does not support dense parameter merge.")


def _ensure_writable_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, QuantizedWeight):
        tensors, metadata = _validate_quantized_weight(tensor)
        if all(t.untyped_storage().resizable() for t in tensors.values()):
            return tensor
        cloned = {
            name: t.clone(memory_format=torch.preserve_format) for name, t in tensors.items()
        }
        return type(tensor).from_storage(cloned, metadata)
    if type(tensor) is torch.Tensor:
        if tensor.untyped_storage().resizable():
            return tensor
        return tensor.clone(memory_format=torch.contiguous_format)
    raise NotImplementedError(f"Unsupported tensor type {type(tensor).__name__!r}.")


def ensure_writable_cpu_param(param: nn.Parameter) -> nn.Parameter:
    """Keep an owned CPU target in place; clone borrowed/mapped storage before mutating."""
    if param.device.type != "cpu":
        return param
    tensor = param_representation(param)
    with torch.inference_mode(False):
        writable = _ensure_writable_cpu_tensor(tensor)
    if writable is tensor:
        return param
    return nn.Parameter(writable, requires_grad=False)


__all__ = [
    "HostParamTarget",
    "HostWeight",
    "StateDictValue",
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
    "clone_cpu_param",
    "compute_dtype",
    "contiguous_strides",
    "copy_to_gpu",
    "ensure_writable_cpu_param",
    "gpu_target_bytes",
    "is_file_backed",
    "is_host_weight",
    "is_meta_weight",
    "logical_shape",
    "make_cpu_param",
    "materialize_cpu_param",
    "materialize_weight",
    "merge_dense_",
    "merge_lora_",
    "optional_tensor_id",
    "param_representation",
    "param_tensor_id",
    "quantized_value_compute_dtype",
    "representation_name",
    "requires_activation",
    "storage_sources",
    "target_layout",
    "target_layout_for_tensor",
    "tensor_compute_dtype",
    "tensor_id",
    "tensor_logical_shape",
    "validate_broadcast_merge",
    "validate_cpu_activation",
    "validate_dense_merge",
    "validate_lora_merge",
    "validate_permanent_update",
    "weight_cache_bytes",
]
