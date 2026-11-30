"""Unified structured adapter for ``piper_kernels.weights.QuantizedWeight`` subclasses.

All Piper Kernels quantized weight subclasses implement the storage boundary
(``as_storage()`` / ``from_storage(tensors, metadata)``), layout capabilities
(``capabilities``), contiguous row slicing (``row_slice_plan()``), CPU metadata
validation (``cpu_validated_slots`` / ``validate_cpu_slots()``), and optional
storage-to-active transcoding (``default_active_type``, ``empty_active()``,
``transcode_into()``).

One stateless adapter therefore moves both direct formats (``ConvRotInt8Tensor``,
``PiperNVFP4Tensor``, ``ConvRotNVFP4Tensor``, ``ConvRotTrellisTensor``, and
custom subclasses) and transcoded formats (such as ``GgufTensor`` or
``ConvRotTrellisTensor`` activating as ``ConvRotInt8Tensor``) uniformly across
host and device without format-specific transport glue.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from piper_kernels.weights import QuantizedWeight
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from piper_kernels.weights.sharding import shard_quantized_weight, trellis_row_shard_byte_range
from torch import nn

from ._nvfp4_projection import _narrow_axes, project_nvfp4_storage
from .entries import QuantizedEntry, weight_capabilities
from .file_tensor import FileTensor, narrow_file_tensor_contiguous
from .pin_manager import HostSource
from .structured_adapter import (
    StructuredGpu,
    StructuredHost,
    StructuredSlot,
    StructuredSnapshot,
    _is_canonical_slot,
    _KernelMergeStructuredAdapter,
    _resolve_target_shapes,
    _slot_numel,
)
from .tensor_adapters import (
    RegularAdapter,
    capture_host_tensor,
    is_plain_meta_placeholder,
    matches_layout_signature,
    metadata_key,
    transfer_,
)

__all__ = ["PiperQuantizedAdapter", "_PiperQuantizedMeta"]

_NVFP4_SLOTS = ("qdata", "scale", "per_tensor_scale", "act_per_tensor_scale")
_SCRATCH_ALIGNMENT = 256
_SCRATCH_BUCKET_MIN_BYTES = 2 * 1024 * 1024


def _aligned_size(nbytes: int) -> int:
    return ((nbytes + _SCRATCH_ALIGNMENT - 1) // _SCRATCH_ALIGNMENT) * _SCRATCH_ALIGNMENT


def _bucketed_scratch_bytes(total_bytes: int) -> int:
    """Round CUDA scratch sizes >= 2 MiB to < 12.5% geometric steps to curb fragmentation."""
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
    """Copy packed host slots into a transient stream-ordered device scratch buffer.

    The backing ``scratch`` buffer is allocated on the active stream of ``device``
    (bucketed on CUDA via :func:`_bucketed_scratch_bytes`), all returned views
    alias it at 256-byte-aligned offsets, and every copy routes through
    :func:`transfer_` on that same stream. Callers must enqueue ``transcode_into``
    on that same stream before dropping the returned views so ``CUDACachingAllocator``
    orders buffer reuse after both H2D DMA and transcoding finish.
    """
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


@dataclass(slots=True, frozen=True)
class _PiperQuantizedMeta:
    """Generic ``QuantizedWeight`` snapshot preserved across host movement."""

    wrapper_type: type[QuantizedWeight]
    storage_names: tuple[str, ...]
    # Metadata values across QuantizedWeight subclasses can include ints, bools, dtypes, or configs.
    metadata: tuple[tuple[str, Any], ...]
    active_type: type[torch.Tensor]


def _is_transcoded(meta: _PiperQuantizedMeta) -> bool:
    return meta.active_type is not meta.wrapper_type


def _validate_matrix_shard(
    label: str,
    global_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    if len(global_shape) != 2:
        raise ValueError(
            f"{label} shard projection supports 2-D matrices only; got shape {global_shape}."
        )
    if len(offsets) != 2 or len(local_shape) != 2:
        raise ValueError(
            f"{label} shard projection requires 2-D offsets and shape; "
            f"got offsets={offsets}, local_shape={local_shape}."
        )
    global_rows, global_cols = global_shape
    row_offset, col_offset = offsets
    local_rows, local_cols = local_shape
    if local_rows <= 0 or local_cols <= 0:
        raise ValueError(
            f"{label} shard projection requires non-empty local shards; got local_shape={local_shape}."
        )
    if (
        row_offset < 0
        or row_offset + local_rows > global_rows
        or col_offset < 0
        or col_offset + local_cols > global_cols
    ):
        raise ValueError(
            f"{label} shard projection range exceeds weight shape: "
            f"global_shape={global_shape}, offsets={offsets}, local_shape={local_shape}."
        )
    return (global_rows, global_cols), (row_offset, col_offset), (local_rows, local_cols)


def _require_positive_int(value: object, what: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{what} must be positive, got {value}.")
    return value


def _require_slot(
    storage_map: Mapping[str, StructuredSlot | None],
    name: str,
    label: str,
) -> StructuredSlot:
    tensor = storage_map.get(name)
    if tensor is None:
        raise RuntimeError(f"{label} host state is missing {name}.")
    return tensor


def _slice_slot(
    slot: StructuredSlot,
    *,
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> StructuredSlot:
    if isinstance(slot, torch.Tensor):
        axis_slices = tuple(zip(tuple(slot.shape), offsets, local_shape, strict=True))
        return _narrow_axes(slot, axis_slices)
    projected = narrow_file_tensor_contiguous(slot, offsets=offsets, local_shape=local_shape)
    if projected is None:
        raise NotImplementedError(
            "Non-contiguous FileTensor shard projection is not yet supported."
        )
    return projected


def _pack_projected_slots(
    state: StructuredHost[_PiperQuantizedMeta],
    projected: Mapping[str, StructuredSlot | None],
    target_shapes: Mapping[str, tuple[int, ...] | None] | None = None,
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    storage = tuple(projected[name] for name in state.meta.storage_names)
    if target_shapes is None:
        return storage, None
    return storage, tuple(target_shapes[name] for name in state.meta.storage_names)


def _project_convrot_int8(
    state: StructuredHost[_PiperQuantizedMeta],
    storage_map: dict[str, StructuredSlot | None],
    meta_map: dict[str, Any],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    qdata = _require_slot(storage_map, "qdata", "ConvRot INT8")
    scale = _require_slot(storage_map, "scale", "ConvRot INT8")
    if len(state.logical_shape) != 2 or qdata.ndim != 2:
        raise ValueError(
            "ConvRot INT8 DTensor shard projection supports 2-D matrices "
            f"only; got shape {state.logical_shape}."
        )
    (global_rows, global_cols), (row_offset, col_offset), (local_rows, local_cols) = (
        _validate_matrix_shard("ConvRot INT8", state.logical_shape, offsets, local_shape)
    )
    q_contig = qdata.is_contiguous() if isinstance(qdata, torch.Tensor) else True
    s_contig = scale.is_contiguous() if isinstance(scale, torch.Tensor) else True
    if (
        not q_contig
        or not s_contig
        or tuple(qdata.shape) != (global_rows, global_cols)
        or tuple(scale.shape) != (global_rows, 1)
    ):
        raise ValueError(
            "ConvRot INT8 DTensor shard projection requires contiguous, untransposed "
            f"qdata and scale storage; got qdata={tuple(qdata.shape)}, scale={tuple(scale.shape)}."
        )
    group_size = _require_positive_int(
        meta_map.get("group_size"), "ConvRot INT8 rotation group_size"
    )
    if (col_offset != 0 or local_cols != global_cols) and (
        col_offset % group_size != 0 or local_cols % group_size != 0
    ):
        raise ValueError(
            "ConvRot INT8 Shard(1) projection along columns "
            f"(offset={col_offset}, size={local_cols}) must align to "
            f"rotation group_size {group_size}."
        )
    qdata_local = _slice_slot(
        qdata,
        offsets=(row_offset, col_offset),
        local_shape=(local_rows, local_cols),
    )
    scale_local = _slice_slot(
        scale,
        offsets=(row_offset, 0),
        local_shape=(local_rows, 1),
    )
    return _pack_projected_slots(
        state,
        {
            "qdata": qdata_local,
            "scale": scale_local,
            "act_per_tensor_scale": storage_map.get("act_per_tensor_scale"),
        },
    )


def _project_nvfp4(
    cls_name: str,
    state: StructuredHost[_PiperQuantizedMeta],
    storage_map: dict[str, StructuredSlot | None],
    meta_map: dict[str, Any],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    is_convrot = state.meta.wrapper_type is ConvRotNVFP4Tensor
    if is_convrot:
        if len(state.logical_shape) != 2:
            raise ValueError(
                f"{cls_name} shard projection only supports 2-D ConvRot NVFP4 tensors, "
                f"got shape {state.logical_shape}."
            )
        group_size = _require_positive_int(
            meta_map.get("group_size"), f"{cls_name} rotation group_size"
        )
        if len(offsets) == 2 and len(local_shape) == 2:
            col_off, local_cols = offsets[1], local_shape[1]
            if (col_off != 0 or local_cols != state.logical_shape[1]) and (
                col_off % group_size != 0 or local_cols % group_size != 0
            ):
                raise ValueError(
                    f"{cls_name} Shard(1) offset/width ({col_off}, {local_cols}) "
                    f"must align to rotation group_size {group_size}."
                )
    block_size = _require_positive_int(meta_map.get("block_size"), f"{cls_name} block_size")
    nvfp4_storage = tuple(storage_map.get(name) for name in _NVFP4_SLOTS)
    proj_storage, target_shapes = project_nvfp4_storage(
        adapter_name_label=cls_name,
        storage=nvfp4_storage,
        logical_shape=state.logical_shape,
        offsets=offsets,
        local_shape=local_shape,
        block_size=block_size,
        is_swizzled_scales=bool(meta_map["is_swizzled_scales"]),
    )
    return _pack_projected_slots(
        state,
        dict(zip(_NVFP4_SLOTS, proj_storage, strict=True)),
        dict(zip(_NVFP4_SLOTS, target_shapes, strict=True)),
    )


def _project_trellis_variable_row(
    state: StructuredHost[_PiperQuantizedMeta],
    storage_map: Mapping[str, StructuredSlot | None],
    meta_map: dict[str, Any],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
    *,
    block_size: int,
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    bitstreams = _require_slot(storage_map, "bitstreams", "ConvRot Trellis")
    block_scales = _require_slot(storage_map, "block_scales", "ConvRot Trellis")
    scale = _require_slot(storage_map, "scale", "ConvRot Trellis")
    row_widths = _require_slot(storage_map, "row_widths", "ConvRot Trellis")
    act_scale = storage_map.get("act_per_tensor_scale")
    global_rows, global_cols = state.logical_shape[0], state.logical_shape[1]
    row_offset, col_offset = offsets[0], offsets[1]
    local_rows, local_cols = local_shape[0], local_shape[1]
    blocks_per_row = global_cols // block_size
    col_sharded = col_offset != 0 or local_cols != global_cols

    if bitstreams.ndim != 1 or tuple(row_widths.shape) != (global_rows,):
        raise ValueError(
            "ConvRot Trellis variable-row shard projection requires 1-D bitstreams and "
            f"row_widths ({global_rows},), got bitstreams={tuple(bitstreams.shape)}, "
            f"row_widths={tuple(row_widths.shape)}."
        )
    has_file_slot = any(
        isinstance(slot, FileTensor)
        for slot in (bitstreams, block_scales, scale, row_widths, act_scale)
    )
    if col_sharded and has_file_slot:
        raise NotImplementedError(
            "Variable-row ConvRotTrellisTensor Shard(1) on FileTensor entries is not yet supported."
        )
    row_widths_cpu = row_widths if isinstance(row_widths, torch.Tensor) else row_widths.read_cpu()
    bitstreams_numel = _slot_numel(bitstreams)
    byte_range = trellis_row_shard_byte_range(
        row_widths_cpu,
        blocks_per_row=blocks_per_row,
        start=row_offset,
        length=local_rows,
        block_size=block_size,
    )
    total_bytes = int(row_widths_cpu.sum(dtype=torch.int64).item()) * blocks_per_row
    if total_bytes > bitstreams_numel:
        raise ValueError(
            "ConvRot Trellis variable-row bitstreams is shorter than row_widths requires: "
            f"need {total_bytes} bytes, got {bitstreams_numel}."
        )
    if not col_sharded:
        projected: dict[str, StructuredSlot | None] = {
            "bitstreams": _slice_slot(
                bitstreams,
                offsets=(byte_range.offset,),
                local_shape=(byte_range.length,),
            ),
            "block_scales": _slice_slot(
                block_scales,
                offsets=(row_offset, 0),
                local_shape=(local_rows, blocks_per_row),
            ),
            "scale": _slice_slot(
                scale,
                offsets=(row_offset, 0),
                local_shape=(local_rows, 1),
            ),
            "row_widths": _slice_slot(
                row_widths,
                offsets=(row_offset,),
                local_shape=(local_rows,),
            ),
            "act_per_tensor_scale": act_scale,
        }
        return _pack_projected_slots(state, projected)

    if not (
        isinstance(bitstreams, torch.Tensor)
        and isinstance(block_scales, torch.Tensor)
        and isinstance(scale, torch.Tensor)
        and isinstance(row_widths, torch.Tensor)
        and (act_scale is None or isinstance(act_scale, torch.Tensor))
    ):
        raise TypeError("Expected CPU torch.Tensor slots for variable-row Shard(1) projection.")
    row_tensors: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams.narrow(0, byte_range.offset, byte_range.length),
        "block_scales": block_scales.narrow(0, row_offset, local_rows),
        "scale": scale.narrow(0, row_offset, local_rows),
        "row_widths": row_widths.narrow(0, row_offset, local_rows),
    }
    if act_scale is not None:
        row_tensors["act_per_tensor_scale"] = act_scale
    row_weight = state.meta.wrapper_type.from_storage(row_tensors, meta_map)
    col_weight = shard_quantized_weight(row_weight, dim=1, start=col_offset, length=local_cols)
    sharded_tensors, _ = col_weight.as_storage()
    return _pack_projected_slots(state, sharded_tensors)


def _project_convrot_trellis(
    state: StructuredHost[_PiperQuantizedMeta],
    storage_map: dict[str, StructuredSlot | None],
    meta_map: dict[str, Any],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    bitstreams = _require_slot(storage_map, "bitstreams", "ConvRot Trellis")
    block_scales = _require_slot(storage_map, "block_scales", "ConvRot Trellis")
    scale = _require_slot(storage_map, "scale", "ConvRot Trellis")
    row_widths = storage_map.get("row_widths")
    act_scale = storage_map.get("act_per_tensor_scale")

    (global_rows, global_cols), (row_offset, col_offset), (local_rows, local_cols) = (
        _validate_matrix_shard("ConvRot Trellis", state.logical_shape, offsets, local_shape)
    )
    block_size = _require_positive_int(meta_map.get("block_size"), "ConvRot Trellis block_size")
    group_size = _require_positive_int(
        meta_map.get("group_size"), "ConvRot Trellis rotation group_size"
    )
    if global_cols % block_size != 0:
        raise ValueError(
            f"ConvRot Trellis width {global_cols} must divide by block_size {block_size}."
        )
    if any(
        isinstance(t, torch.Tensor) and not t.is_contiguous()
        for t in (bitstreams, block_scales, scale, row_widths, act_scale)
    ):
        raise ValueError("ConvRot Trellis shard projection requires contiguous storage.")

    blocks_per_row = global_cols // block_size
    if (
        tuple(block_scales.shape) != (global_rows, blocks_per_row)
        or tuple(scale.shape) != (global_rows, 1)
    ):
        raise ValueError(
            "ConvRot Trellis shard projection encountered incompatible scale shapes: "
            f"block_scales={tuple(block_scales.shape)}, scale={tuple(scale.shape)}."
        )

    col_sharded = col_offset != 0 or local_cols != global_cols
    row_sharded = row_offset != 0 or local_rows != global_rows
    if col_sharded:
        if col_offset % group_size != 0 or local_cols % group_size != 0:
            raise ValueError(
                "ConvRot Trellis Shard(1) projection along columns "
                f"(offset={col_offset}, size={local_cols}) must align to "
                f"rotation group_size {group_size}."
            )
        if col_offset % block_size != 0 or local_cols % block_size != 0:
            raise ValueError(
                "ConvRot Trellis Shard(1) projection along columns "
                f"(offset={col_offset}, size={local_cols}) must align to "
                f"block_size {block_size}."
            )

    if row_widths is not None:
        return _project_trellis_variable_row(
            state,
            storage_map,
            meta_map,
            offsets,
            local_shape,
            block_size=block_size,
        )

    b_start = col_offset // block_size
    b_len = local_cols // block_size
    if bitstreams.ndim != 3 or tuple(bitstreams.shape[:2]) != (global_rows, blocks_per_row):
        raise ValueError(
            "ConvRot Trellis uniform shard projection requires 3-D bitstreams "
            f"[out, blocks, bytes], got shape {tuple(bitstreams.shape)}."
        )
    bit_local = _slice_slot(
        bitstreams,
        offsets=(row_offset, b_start, 0),
        local_shape=(local_rows, b_len, bitstreams.shape[2]),
    )
    bscale_local = _slice_slot(
        block_scales,
        offsets=(row_offset, b_start),
        local_shape=(local_rows, b_len),
    )
    scale_local = (
        _slice_slot(scale, offsets=(row_offset, 0), local_shape=(local_rows, 1))
        if row_sharded
        else scale
    )
    return _pack_projected_slots(
        state,
        {
            "bitstreams": bit_local,
            "block_scales": bscale_local,
            "scale": scale_local,
            "act_per_tensor_scale": act_scale,
        },
    )


def _project_via_row_slice_plan(
    source_meta: QuantizedWeight,
    state: StructuredHost[_PiperQuantizedMeta],
    storage_map: Mapping[str, StructuredSlot | None],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[
    tuple[StructuredSlot | None, ...],
    tuple[tuple[int, ...] | None, ...] | None,
    _PiperQuantizedMeta,
]:
    """Project a contiguous 2-D ``Shard(0)`` via ``QuantizedWeight.row_slice_plan()``."""
    label = state.meta.wrapper_type.__name__
    (global_rows, global_cols), (row_offset, col_offset), (local_rows, local_cols) = (
        _validate_matrix_shard(label, state.logical_shape, offsets, local_shape)
    )
    del global_rows
    if col_offset != 0 or local_cols != global_cols:
        raise NotImplementedError(
            f"{label} DTensor column (Shard(1)) shard projection is not supported."
        )
    cpu_slots: dict[str, torch.Tensor] = {}
    for slot_name in state.meta.wrapper_type.cpu_validated_slots:
        slot = storage_map.get(slot_name)
        if slot is None:
            continue
        cpu_slots[slot_name] = (
            slot if isinstance(slot, torch.Tensor) else slot.read_cpu(max_bytes=slot.nbytes)
        )
    plan = source_meta.row_slice_plan(
        row_offset,
        row_offset + local_rows,
        cpu_slots=cpu_slots if cpu_slots else None,
    )
    projected: dict[str, StructuredSlot | None] = {}
    for name in state.meta.storage_names:
        orig = storage_map.get(name)
        if orig is None:
            projected[name] = None
            continue
        if name not in plan.slots:
            raise ValueError(
                f"{label}.row_slice_plan() is missing slot {name!r}."
            )
        span = plan.slots[name]
        if span is None:
            projected[name] = orig
            continue
        span_numel = math.prod(span.shape)
        if isinstance(orig, FileTensor):
            projected[name] = FileTensor(
                file=orig.file,
                offset=orig.offset + span.offset * orig.dtype.itemsize,
                dtype=orig.dtype,
                shape=span.shape,
            )
        else:
            with torch.inference_mode(False):
                projected[name] = (
                    orig.reshape(-1).narrow(0, span.offset, span_numel).view(span.shape)
                )
    new_meta = _PiperQuantizedMeta(
        wrapper_type=state.meta.wrapper_type,
        storage_names=state.meta.storage_names,
        metadata=tuple(sorted(plan.metadata.items())),
        active_type=state.meta.active_type,
    )
    storage, target_shapes = _pack_projected_slots(state, projected)
    return storage, target_shapes, new_meta


class PiperQuantizedAdapter(_KernelMergeStructuredAdapter[_PiperQuantizedMeta]):
    """Generic structured adapter for all ``piper_kernels.weights.QuantizedWeight`` formats."""

    _TAG = "piper-kernels-quantized"

    @classmethod
    def _source_meta_representation(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
    ) -> QuantizedWeight:
        return cast(QuantizedWeight, super()._meta_representation(state))

    @classmethod
    def _active_meta_representation(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
    ) -> torch.Tensor:
        source_meta = cls._source_meta_representation(state)
        if not _is_transcoded(state.meta):
            return source_meta
        with torch.inference_mode(False):
            return source_meta.empty_active(state.meta.active_type, device="meta")

    @classmethod
    def _direct_layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        return super().layout_signature(t)

    @classmethod
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        """Hashable layout metadata of the active GPU representation for ``t``."""
        if isinstance(t, QuantizedWeight):
            default_active = t.default_active_type
            if default_active is not None and default_active is not type(t):
                with torch.inference_mode(False):
                    active_probe = t.empty_active(default_active, device="meta")
                if isinstance(active_probe, QuantizedWeight):
                    return cls._direct_layout_signature(active_probe)
                return RegularAdapter.layout_signature(active_probe)
        return cls._direct_layout_signature(t)

    @classmethod
    def target_layout_for_tensor(cls, t: torch.Tensor) -> tuple[object, object]:
        """Return the ``(adapter_type, signature)`` pool key for an in-memory weight ``t``."""
        if isinstance(t, QuantizedWeight):
            default_active = t.default_active_type
            if default_active is not None and default_active is not type(t):
                with torch.inference_mode(False):
                    active_probe = t.empty_active(default_active, device="meta")
                if type(active_probe) is torch.Tensor:
                    return (RegularAdapter, RegularAdapter.layout_signature(active_probe))
                return (cls, cls._direct_layout_signature(active_probe))
        return (cls, cls._direct_layout_signature(t))

    @classmethod
    def target_layout_from_host(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
    ) -> tuple[object, object]:
        """Return the active GPU pool key ``(adapter_type, signature)`` for ``state``."""
        active_probe = cls._active_meta_representation(state)
        if type(active_probe) is torch.Tensor:
            return (RegularAdapter, RegularAdapter.layout_signature(active_probe))
        return (cls, cls._direct_layout_signature(active_probe))

    @classmethod
    def capture_entry(
        cls,
        entry: QuantizedEntry,
    ) -> tuple[StructuredHost[_PiperQuantizedMeta], tuple[object, object], torch.dtype]:
        """Capture a :class:`QuantizedEntry` into host state without reading file slots."""
        if not isinstance(entry, QuantizedEntry):
            raise TypeError(f"Expected QuantizedEntry, got {type(entry).__name__}.")
        storage: tuple[StructuredSlot | None, ...] = tuple(
            slot
            if isinstance(slot := entry.storage[name], FileTensor)
            else capture_host_tensor(slot)
            for name in entry._storage_names
        )
        host = StructuredHost(
            storage=storage,
            meta=_PiperQuantizedMeta(
                wrapper_type=entry.wrapper_type,
                storage_names=entry._storage_names,
                metadata=entry._canonical_metadata,
                active_type=entry.resolved_active_type,
            ),
            logical_shape=entry.shape,
        )
        return host, cls.target_layout_from_host(host), entry.dtype

    @staticmethod
    def _is_tensor(t: torch.Tensor) -> bool:
        return isinstance(t, QuantizedWeight)

    @staticmethod
    def _validate_and_unpack(
        t: torch.Tensor,
    ) -> tuple[QuantizedWeight, dict[str, torch.Tensor], dict[str, Any]]:
        if not isinstance(t, QuantizedWeight):
            raise TypeError(f"expected QuantizedWeight, got {type(t).__name__}")
        tensors, metadata = t.as_storage()
        for name, tensor in tensors.items():
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{type(t).__name__} storage tensor {name!r} must be contiguous"
                )
        return t, tensors, metadata

    @staticmethod
    def _require(t: torch.Tensor) -> QuantizedWeight:
        return PiperQuantizedAdapter._validate_and_unpack(t)[0]

    @staticmethod
    def _extract(t: torch.Tensor) -> StructuredSnapshot[_PiperQuantizedMeta]:
        weight, tensors, metadata = PiperQuantizedAdapter._validate_and_unpack(t)
        default_active = weight.default_active_type
        active_type: type[torch.Tensor] = (
            type(weight) if default_active is None else default_active
        )
        if active_type is not type(weight):
            with torch.inference_mode(False):
                weight.empty_active(active_type, device="meta")
        sorted_meta = tuple(sorted(metadata.items()))
        return StructuredSnapshot(
            tensor=weight,
            named_storage=tuple(tensors.items()),
            meta=_PiperQuantizedMeta(
                wrapper_type=type(weight),
                storage_names=tuple(tensors.keys()),
                metadata=sorted_meta,
                active_type=active_type,
            ),
            id_metadata=(
                type(weight),
                active_type,
                tuple((key, metadata_key(val)) for key, val in sorted_meta),
            ),
        )

    @staticmethod
    def _reconstruct(
        storage: tuple[torch.Tensor | None, ...],
        meta: _PiperQuantizedMeta,
    ) -> torch.Tensor:
        tensor_map = {
            name: tensor
            for name, tensor in zip(meta.storage_names, storage, strict=True)
            if tensor is not None
        }
        return meta.wrapper_type.from_storage(tensor_map, dict(meta.metadata))

    @staticmethod
    def _compute_dtype(t: Any) -> torch.dtype:  # noqa: ANN401
        weight = cast(QuantizedWeight, t)
        default_active = weight.default_active_type
        if default_active is not None and default_active is not type(weight):
            with torch.inference_mode(False):
                return weight.empty_active(default_active, device="meta").dtype
        return weight.dtype

    @classmethod
    def validation_representation(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
    ) -> torch.Tensor:
        """Return a zero-I/O active representation probe suitable for merge validation."""
        if _is_transcoded(state.meta):
            return cls._active_meta_representation(state)
        return super().validation_representation(state)

    @classmethod
    def accepts_bind_target(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        if is_plain_meta_placeholder(target, state.logical_shape):
            return True
        if super().accepts_bind_target(state, target, layout_signature=layout_signature):
            return True
        if not target.is_meta and _is_transcoded(state.meta):
            if (
                state.meta.active_type is torch.Tensor
                and matches_layout_signature(RegularAdapter, layout_signature, target)
            ):
                return True
            if isinstance(target, state.meta.wrapper_type):
                source_sig = cls._direct_layout_signature(cls._source_meta_representation(state))
                return cls._direct_layout_signature(target) == source_sig
        return False

    @classmethod
    def gpu_target_bytes(cls, state: StructuredHost[_PiperQuantizedMeta]) -> int:
        """Unique GPU target storage bytes allocated for the active representation."""
        active = cls._active_meta_representation(state)
        if isinstance(active, QuantizedWeight):
            tensors, _ = active.as_storage()
            return sum(t.numel() * t.element_size() for t in tensors.values())
        return active.numel() * active.element_size()

    @classmethod
    def alloc_gpu(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
        device: torch.device,
    ) -> StructuredGpu | torch.Tensor:
        if _is_transcoded(state.meta):
            source_meta = cls._source_meta_representation(state)
            target = source_meta.empty_active(state.meta.active_type, device=device)
            if type(target) is torch.Tensor:
                return target
            tensors, _ = cast(QuantizedWeight, target).as_storage()
            return StructuredGpu(storage=tuple(tensors.values()), target=target)
        gpu = super().alloc_gpu(state, device)
        target = cls._reconstruct(gpu.storage, state.meta)
        return StructuredGpu(storage=gpu.storage, target=target)

    @classmethod
    def gpu_param(
        cls,
        host: StructuredHost[_PiperQuantizedMeta],
        gpu_state: StructuredGpu | torch.Tensor,
    ) -> nn.Parameter:
        if isinstance(gpu_state, torch.Tensor):
            return nn.Parameter(gpu_state, requires_grad=False)
        return super().gpu_param(host, gpu_state)

    @classmethod
    def copy_to_gpu(
        cls,
        src: StructuredHost[_PiperQuantizedMeta],
        dst: StructuredGpu | torch.Tensor,
        *,
        non_blocking: bool = False,
    ) -> None:
        if not _is_transcoded(src.meta):
            assert isinstance(dst, StructuredGpu)
            super().copy_to_gpu(src, dst, non_blocking=non_blocking)
            return

        target_tensor = dst if isinstance(dst, torch.Tensor) else dst.target
        if target_tensor is None:
            raise RuntimeError("Transcoded StructuredGpu target is missing its active wrapper.")

        # Validate any untrusted CPU-validated slots (e.g. variable-row trellis row_widths)
        # before staging and launching GPU transcoding kernels.
        slot_map = dict(zip(src.meta.storage_names, src.storage, strict=True))
        cpu_slot_names = src.meta.wrapper_type.cpu_validated_slots
        validated_cpu: dict[str, torch.Tensor] = {}
        if cpu_slot_names:
            present_names = [n for n in cpu_slot_names if slot_map.get(n) is not None]
            if present_names:
                for n in present_names:
                    raw = slot_map[n]
                    assert raw is not None
                    validated_cpu[n] = (
                        raw if isinstance(raw, torch.Tensor) else raw.read_cpu(max_bytes=raw.nbytes)
                    )
                cls._source_meta_representation(src).validate_cpu_slots(validated_cpu)

        present_items: list[tuple[str, HostSource]] = []
        for name, slot in zip(src.meta.storage_names, src.storage, strict=True):
            if slot is None:
                continue
            source: HostSource = validated_cpu.get(name, slot)
            if isinstance(source, torch.Tensor) and not source.is_contiguous():
                source = source.contiguous()
            present_items.append((name, source))

        staged_views = _stage_packed_tensors(
            tuple(source for _, source in present_items),
            target_tensor.device,
            non_blocking=non_blocking,
        )
        staged_map = {
            name: view
            for (name, _), view in zip(present_items, staged_views, strict=True)
        }
        staged_source = src.meta.wrapper_type.from_storage(staged_map, dict(src.meta.metadata))
        staged_source.transcode_into(target_tensor)

    @classmethod
    def validate_cpu_activation(cls, state: StructuredHost[_PiperQuantizedMeta]) -> None:
        """Reject CPU activation for transcoded weights before shell mutation."""
        if _is_transcoded(state.meta):
            raise ValueError(
                f"{state.meta.wrapper_type.__name__} -> {state.meta.active_type.__name__} "
                "transcoding requires CUDA activation; CPU activation is unsupported."
            )

    @classmethod
    def validate_permanent_update(cls, target: object = None) -> None:
        """Reject permanent additive/scaled merges on transcoded weights."""
        if isinstance(target, StructuredHost):
            meta = cast(_PiperQuantizedMeta, target.meta)
            if _is_transcoded(meta):
                raise ValueError(
                    f"Permanent updates to transcoded {meta.wrapper_type.__name__} parameters "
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

    @staticmethod
    def _validate_update_capability(
        t: torch.Tensor,
        *,
        kind: Literal["addmm", "add"],
    ) -> QuantizedWeight:
        weight = PiperQuantizedAdapter._require(t)
        caps = weight_capabilities(weight)
        supported = caps.addmm_update if kind == "addmm" else caps.add_update
        if not supported:
            op_name = "LoRA" if kind == "addmm" else "dense"
            raise ValueError(
                f"{type(weight).__name__} does not support in-place {op_name} weight updates."
            )
        return weight

    @staticmethod
    def _require_matrix(t: torch.Tensor) -> QuantizedWeight:
        return PiperQuantizedAdapter._validate_update_capability(t, kind="addmm")

    @classmethod
    def validate_lora_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        del rounding_seed
        cls._validate_update_capability(target, kind="addmm")

    @classmethod
    def validate_dense_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        del rounding_seed
        cls._validate_update_capability(target, kind="add")

    @classmethod
    def merge_dense_(
        cls,
        target: torch.Tensor,
        update: torch.Tensor,
        alpha: float,
        *,
        beta: float = 1.0,
        rounding_seed: int | None = None,
    ) -> None:
        cast(Any, cls._validate_update_capability(target, kind="add")).add_(
            update,
            alpha=alpha,
            beta=beta,
            rounding_seed=rounding_seed,
        )

    @classmethod
    def project_shard(
        cls,
        state: StructuredHost[_PiperQuantizedMeta],
        *,
        offsets: tuple[int, ...],
        local_shape: tuple[int, ...],
    ) -> tuple[StructuredHost[_PiperQuantizedMeta], tuple[object, ...]]:
        """Project a host shard across supported ``QuantizedWeight`` subclasses."""
        storage_map = dict(zip(state.meta.storage_names, state.storage, strict=True))
        meta_map = dict(state.meta.metadata)
        weight_type = state.meta.wrapper_type

        proj_meta = state.meta
        if weight_type is ConvRotInt8Tensor:
            proj_storage, target_shapes = _project_convrot_int8(
                state, storage_map, meta_map, offsets, local_shape
            )
        elif weight_type in (PiperNVFP4Tensor, ConvRotNVFP4Tensor):
            proj_storage, target_shapes = _project_nvfp4(
                cls.__name__, state, storage_map, meta_map, offsets, local_shape
            )
        elif weight_type is ConvRotTrellisTensor:
            proj_storage, target_shapes = _project_convrot_trellis(
                state, storage_map, meta_map, offsets, local_shape
            )
        else:
            source_meta = cls._source_meta_representation(state)
            col_sharded = len(offsets) >= 2 and (
                offsets[1] != 0 or local_shape[1] != state.logical_shape[1]
            )
            if col_sharded and not weight_capabilities(source_meta).column_sharding:
                raise NotImplementedError(
                    f"{weight_type.__name__} does not support column (Shard(1)) DTensor projection."
                )
            proj_storage, target_shapes, proj_meta = _project_via_row_slice_plan(
                source_meta, state, storage_map, offsets, local_shape
            )

        resolved_shapes = _resolve_target_shapes(proj_storage, target_shapes)
        canonical_host = all(
            _is_canonical_slot(s, shape)
            for s, shape in zip(proj_storage, resolved_shapes, strict=True)
        )
        projected_host = StructuredHost(
            storage=proj_storage,
            meta=proj_meta,
            logical_shape=local_shape,
            target_shapes=None if canonical_host else resolved_shapes,
        )
        source_probe = cls._source_meta_representation(projected_host)
        cls._validate_layout(source_probe)
        if tuple(source_probe.shape) != local_shape:
            raise ValueError(
                f"{cls.__name__} projected logical shape {tuple(source_probe.shape)} "
                f"does not match target shard shape {local_shape}."
            )
        active_probe = cls._active_meta_representation(projected_host)
        if type(active_probe) is torch.Tensor:
            sig: tuple[object, ...] = RegularAdapter.layout_signature(active_probe)
        else:
            sig = cls._direct_layout_signature(active_probe)
        return projected_host, sig
