"""Unified adapter for ``piper_kernels.weights.QuantizedWeight`` subclasses.

All Piper Kernels quantized weight subclasses implement the storage boundary
(``as_storage()`` / ``from_storage(tensors, metadata)``), layout capabilities
(``capabilities``), contiguous row slicing (``row_slice_plan()``), CPU metadata
validation (``cpu_validated_slots`` / ``validate_cpu_slots()``), and optional
storage-to-active transcoding (``default_active_type``, ``empty_active()``,
``transcode_into()``).

One stateless adapter (:class:`PiperQuantizedAdapter`) therefore moves both
direct formats (``ConvRotInt8Tensor``, ``PiperNVFP4Tensor``,
``ConvRotNVFP4Tensor``, ``ConvRotTrellisTensor``, and custom subclasses) and
transcoded formats (such as ``GgufTensor`` or ``ConvRotTrellisTensor``
activating as ``ConvRotInt8Tensor``) uniformly across host and device without
format-specific transport glue.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, cast

import torch
from piper_kernels.weights import QuantizedWeight
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from piper_kernels.weights.sharding import shard_quantized_weight, trellis_row_shard_byte_range
from torch import nn

from ._nvfp4_projection import _narrow_axes, project_nvfp4_storage
from .file_tensor import FileBackedTensor, narrow_file_tensor_contiguous
from .pin_manager import HostSource
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor, apply_row_slice_plan, weight_capabilities
from .tensor_adapters import (
    RegularAdapter,
    TensorAdapter,
    capture_host_tensor,
    contiguous_strides,
    empty_like_strided,
    is_plain_meta_placeholder,
    matches_layout_signature,
    metadata_key,
    optional_tensor_id,
    tensor_layout,
    transfer_,
)

type StructuredSlot = torch.Tensor | FileBackedTensor

__all__ = [
    "PiperQuantizedAdapter",
    "StructuredGpu",
    "StructuredHost",
    "StructuredSlot",
    "_PiperQuantizedMeta",
    "_ProjectedStructuredShard",
    "_ProjectedStructuredShardAdapter",
]

_NVFP4_SLOTS = ("qdata", "scale", "per_tensor_scale", "act_per_tensor_scale")
_SCRATCH_ALIGNMENT = 256
_SCRATCH_BUCKET_MIN_BYTES = 2 * 1024 * 1024


@dataclass(slots=True, frozen=True)
class _PiperQuantizedMeta:
    """Generic ``QuantizedWeight`` snapshot preserved across host movement."""

    wrapper_type: type[QuantizedWeight]
    storage_names: tuple[str, ...]
    # Metadata values across QuantizedWeight subclasses can include ints, bools, dtypes, or configs.
    metadata: tuple[tuple[str, Any], ...]
    active_type: type[torch.Tensor]


@dataclass(slots=True, frozen=True)
class _ExtractedWeight:
    """Validated single-pass snapshot of a ``QuantizedWeight`` wrapper."""

    tensor: QuantizedWeight
    named_storage: tuple[tuple[str, torch.Tensor], ...]
    meta: _PiperQuantizedMeta
    id_metadata: tuple[object, ...]


@dataclass(slots=True, frozen=True)
class StructuredHost:
    """CPU state for a ``QuantizedWeight`` subclass.

    ``storage`` holds the inner storage tensors positionally, parallel to
    ``meta.storage_names``; an entry may be ``None`` for an absent optional
    tensor, a :class:`torch.Tensor`, or a :class:`FileBackedTensor`. ``meta`` is the
    immutable metadata snapshot used to rebuild the wrapper on each move, and
    ``logical_shape`` is the dense wrapper shape preserved across offload. When
    ``target_shapes`` is not ``None`` (e.g., non-canonical projected host views
    such as ``Shard(1)`` or swizzled tile-grid slices), RAM-owned CPU rests
    behind :class:`_ProjectedStructuredShard` (and file-backed storage rests on
    frozen ``meta``) until CUDA activation allocates contiguous buffers matching
    each slot's target shape.
    """

    storage: tuple[StructuredSlot | None, ...]
    meta: _PiperQuantizedMeta
    logical_shape: tuple[int, ...]
    target_shapes: tuple[tuple[int, ...] | None, ...] | None = None


@dataclass(slots=True, frozen=True)
class StructuredGpu:
    """GPU state for a ``QuantizedWeight``: device storage and active wrapper.

    ``target`` preserves the active wrapper identity so pooled slots can be
    refilled in place across heterogeneous transcoded or direct weights.
    """

    storage: tuple[torch.Tensor | None, ...]
    target: torch.Tensor | None = None


def _is_transcoded(meta: _PiperQuantizedMeta) -> bool:
    return meta.active_type is not meta.wrapper_type


def _slot_numel(slot: StructuredSlot) -> int:
    return slot.numel() if isinstance(slot, torch.Tensor) else slot.numel


def _is_file_backed(state: StructuredHost) -> bool:
    return any(isinstance(slot, FileBackedTensor) for slot in state.storage)


def _is_canonical_slot(
    slot: StructuredSlot | None,
    target_shape: tuple[int, ...] | None,
) -> bool:
    if slot is None:
        return True
    if target_shape is None:
        return False
    if isinstance(slot, FileBackedTensor):
        return tuple(slot.shape) == target_shape
    return (
        tuple(slot.shape) == target_shape
        and slot.is_contiguous()
        and slot.stride() == contiguous_strides(tuple(slot.shape))
    )


def _materialize_structured_slot(
    slot: StructuredSlot | None,
    target_shape: tuple[int, ...] | None,
    *,
    clone: bool,
    canonicalize: bool = False,
) -> torch.Tensor | None:
    if slot is None:
        return None
    if isinstance(slot, FileBackedTensor):
        t = slot.read_cpu()
        if target_shape is not None and tuple(t.shape) != target_shape:
            t = t.reshape(target_shape)
        if clone:
            t = t.clone(memory_format=torch.contiguous_format)
        return t
    needs_reshape = target_shape is not None and tuple(slot.shape) != target_shape
    needs_contiguous = canonicalize and not slot.is_contiguous()
    if needs_reshape or needs_contiguous:
        materialized = slot if slot.is_contiguous() else slot.contiguous()
        if needs_reshape:
            assert target_shape is not None
            materialized = materialized.view(target_shape)
        if clone and (
            materialized.untyped_storage().data_ptr() == slot.untyped_storage().data_ptr()
            or not materialized.untyped_storage().resizable()
        ):
            return materialized.clone(memory_format=torch.contiguous_format)
        return materialized
    if clone:
        return slot.clone(memory_format=torch.contiguous_format)
    return slot


def _resolve_target_shapes(
    storage: tuple[StructuredSlot | None, ...],
    target_shapes: tuple[tuple[int, ...] | None, ...] | None,
) -> tuple[tuple[int, ...] | None, ...]:
    """Validate and resolve per-slot target buffer shapes."""
    if target_shapes is None:
        return tuple(tuple(s.shape) if s is not None else None for s in storage)
    if len(target_shapes) != len(storage):
        raise ValueError(
            f"Projected target_shapes length {len(target_shapes)} does not match "
            f"storage slot count {len(storage)}."
        )
    resolved: list[tuple[int, ...] | None] = []
    for s, shape in zip(storage, target_shapes, strict=True):
        if s is None:
            if shape is not None:
                raise ValueError(
                    f"Absent projected storage slot cannot have target shape {shape}."
                )
            resolved.append(None)
            continue
        target = tuple(s.shape) if shape is None else tuple(shape)
        if any(dim < 0 for dim in target):
            raise ValueError(
                f"Projected storage slot target shape {target} cannot contain "
                "negative dimensions."
            )
        slot_numel = _slot_numel(s)
        if math.prod(target) != slot_numel:
            raise ValueError(
                f"Projected storage slot target shape {target} ({math.prod(target)} "
                f"elements) does not match view element count {slot_numel}."
            )
        resolved.append(target)
    return tuple(resolved)


class _ProjectedStructuredShard(torch.Tensor):
    """Resting CPU placeholder for a non-canonical projected quantized shard.

    Keeps zero-copy host views inside :class:`StructuredHost` while presenting a
    non-meta CPU local tensor of the exact shard shape and compute dtype to
    :class:`~piper_offload.dtensor_adapter.DTensorAdapter` and update preflight.
    """

    _state: StructuredHost
    _meta_tensor: torch.Tensor
    _layout_signature: tuple[object, ...]

    @staticmethod
    def __new__(
        cls: type[_ProjectedStructuredShard],
        state: StructuredHost,
        meta_tensor: torch.Tensor,
        layout_signature: tuple[object, ...],
    ) -> _ProjectedStructuredShard:
        tensor = cast(
            _ProjectedStructuredShard,
            torch.Tensor._make_wrapper_subclass(  # type: ignore[attr-defined]
                cls,
                tuple(meta_tensor.shape),
                dtype=meta_tensor.dtype,
                device=torch.device("cpu"),
                requires_grad=False,
            ),
        )
        tensor._state = state
        tensor._meta_tensor = meta_tensor
        tensor._layout_signature = layout_signature
        return tensor

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return the underlying host storage tensors or :class:`FileBackedTensor` backing this shard."""
        return tuple(t for t in self._state.storage if t is not None)

    def __repr__(self, *, tensor_contents: object = None) -> str:
        del tensor_contents
        return (
            f"_ProjectedStructuredShard(weight={self._state.meta.wrapper_type.__name__}, "
            f"shape={tuple(self.shape)}, dtype={self.dtype})"
        )

    @classmethod
    def __torch_dispatch__(  # type: ignore[override]
        cls,
        func: object,
        _types: tuple[type, ...],
        args: tuple[object, ...] = (),
        _kwargs: dict[str, object] | None = None,
    ) -> _ProjectedStructuredShard:
        if args and isinstance(args[0], cls):
            target = args[0]
            identity_view = (
                (
                    func in (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default)
                    and tuple(cast(tuple[int, ...] | list[int], args[1])) == tuple(target.shape)
                )
                or (
                    func == torch.ops.aten.view_as.default
                    and tuple(cast(torch.Tensor, args[1]).shape) == tuple(target.shape)
                )
                or func in (torch.ops.aten.alias.default, torch.ops.aten.detach.default)
            )
            if identity_view:
                return cls(
                    target._state,
                    target._meta_tensor,
                    target._layout_signature,
                )
        raise RuntimeError(
            "Projected quantized shard requires CUDA activation before "
            f"executing {func}."
        )


def _require_projected_shard(t: torch.Tensor) -> _ProjectedStructuredShard:
    if not isinstance(t, _ProjectedStructuredShard):
        raise TypeError(f"expected _ProjectedStructuredShard, got {type(t).__name__}")
    return t


class _ProjectedStructuredShardAdapter(TensorAdapter[Any, Any]):
    """Internal adapter matched when inspecting a resting projected shard."""

    @classmethod
    def matches(cls, t: torch.Tensor) -> bool:
        return isinstance(t, _ProjectedStructuredShard)

    @classmethod
    def tensor_id(cls, t: torch.Tensor) -> tuple[object, ...]:
        shard = _require_projected_shard(t)
        return (
            "projected-structured",
            PiperQuantizedAdapter._TAG,
            *(optional_tensor_id(s) for s in shard._state.storage),
            shard._layout_signature,
        )

    @classmethod
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        return _require_projected_shard(t)._layout_signature

    @classmethod
    def logical_shape(cls, t: torch.Tensor) -> tuple[int, ...]:
        return tuple(_require_projected_shard(t).shape)

    @classmethod
    def compute_dtype(cls, t: torch.Tensor) -> torch.dtype:
        return _require_projected_shard(t).dtype

    @classmethod
    def capture_host(cls, t: torch.Tensor) -> NoReturn:
        _require_projected_shard(t)
        raise ValueError(
            "Resting projected quantized shards cannot be captured directly "
            "into host state; bind from the originating store or activate on CUDA."
        )

    @classmethod
    def storage_tensors(cls, state: object) -> NoReturn:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @classmethod
    def cpu_param(cls, state: object) -> NoReturn:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @classmethod
    def alloc_gpu(cls, state: object, device: torch.device) -> NoReturn:
        del state, device
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @classmethod
    def gpu_param(cls, host: object, gpu_state: object) -> NoReturn:
        del host, gpu_state
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @classmethod
    def copy_to_gpu(
        cls,
        src: object,
        dst: object,
        *,
        non_blocking: bool = False,
    ) -> NoReturn:
        del src, dst, non_blocking
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @classmethod
    def cache_bytes(cls, state: object) -> NoReturn:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @classmethod
    def validate_permanent_update(cls, target: object = None) -> NoReturn:
        del target
        raise ValueError(
            "Permanent updates to projected quantized shards are unsupported; "
            "use activation-time adapter merge instead."
        )

    @classmethod
    def validate_lora_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        shard = _require_projected_shard(target)
        PiperQuantizedAdapter.validate_lora_merge(
            shard._meta_tensor,
            rounding_seed=rounding_seed,
        )

    @classmethod
    def merge_lora_(
        cls,
        target: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        alpha: float,
        *,
        beta: float = 1.0,
        rounding_seed: int | None = None,
    ) -> NoReturn:
        del b, a, alpha, beta, rounding_seed
        _require_projected_shard(target)
        raise RuntimeError(
            "Projected quantized shard must be activated on CUDA before merging LoRA."
        )

    @classmethod
    def validate_dense_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        shard = _require_projected_shard(target)
        PiperQuantizedAdapter.validate_dense_merge(
            shard._meta_tensor,
            rounding_seed=rounding_seed,
        )

    @classmethod
    def merge_dense_(
        cls,
        target: torch.Tensor,
        update: torch.Tensor,
        alpha: float,
        *,
        beta: float = 1.0,
        rounding_seed: int | None = None,
    ) -> NoReturn:
        del update, alpha, beta, rounding_seed
        _require_projected_shard(target)
        raise RuntimeError(
            "Projected quantized shard must be activated on CUDA before merging dense updates."
        )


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
            "Non-contiguous FileBackedTensor shard projection is not yet supported."
        )
    return projected


def _pack_projected_slots(
    state: StructuredHost,
    projected: Mapping[str, StructuredSlot | None],
    target_shapes: Mapping[str, tuple[int, ...] | None] | None = None,
) -> tuple[tuple[StructuredSlot | None, ...], tuple[tuple[int, ...] | None, ...] | None]:
    storage = tuple(projected[name] for name in state.meta.storage_names)
    if target_shapes is None:
        return storage, None
    return storage, tuple(target_shapes[name] for name in state.meta.storage_names)


def _project_convrot_int8(
    state: StructuredHost,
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
    state: StructuredHost,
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


def _project_trellis_variable_row_col(
    state: StructuredHost,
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

    if bitstreams.ndim != 1 or tuple(row_widths.shape) != (global_rows,):
        raise ValueError(
            "ConvRot Trellis variable-row shard projection requires 1-D bitstreams and "
            f"row_widths ({global_rows},), got bitstreams={tuple(bitstreams.shape)}, "
            f"row_widths={tuple(row_widths.shape)}."
        )
    if any(
        isinstance(slot, FileBackedTensor)
        for slot in (bitstreams, block_scales, scale, row_widths, act_scale)
    ):
        raise NotImplementedError(
            "Variable-row ConvRotTrellisTensor Shard(1) on FileBackedTensor entries is not yet supported."
        )
    assert isinstance(bitstreams, torch.Tensor)
    assert isinstance(block_scales, torch.Tensor)
    assert isinstance(scale, torch.Tensor)
    assert isinstance(row_widths, torch.Tensor)
    assert act_scale is None or isinstance(act_scale, torch.Tensor)

    byte_range = trellis_row_shard_byte_range(
        row_widths,
        blocks_per_row=blocks_per_row,
        start=row_offset,
        length=local_rows,
        block_size=block_size,
    )
    total_bytes = int(row_widths.sum(dtype=torch.int64).item()) * blocks_per_row
    if total_bytes > _slot_numel(bitstreams):
        raise ValueError(
            "ConvRot Trellis variable-row bitstreams is shorter than row_widths requires: "
            f"need {total_bytes} bytes, got {_slot_numel(bitstreams)}."
        )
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
    state: StructuredHost,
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
        return _project_trellis_variable_row_col(
            state,
            storage_map,
            meta_map,
            offsets,
            local_shape,
            block_size=block_size,
        )

    row_sharded = row_offset != 0 or local_rows != global_rows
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
    state: StructuredHost,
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
    present_storage: dict[str, FileBackedTensor | torch.Tensor] = {
        name: slot for name, slot in storage_map.items() if slot is not None
    }
    sliced_storage, new_meta_dict = apply_row_slice_plan(
        source_meta,
        present_storage,
        row_offset,
        row_offset + local_rows,
    )
    projected: dict[str, StructuredSlot | None] = {
        name: sliced_storage.get(name) for name in state.meta.storage_names
    }
    new_meta = _PiperQuantizedMeta(
        wrapper_type=state.meta.wrapper_type,
        storage_names=state.meta.storage_names,
        metadata=tuple(sorted(new_meta_dict.items())),
        active_type=state.meta.active_type,
    )
    storage, target_shapes = _pack_projected_slots(state, projected)
    return storage, target_shapes, new_meta


class PiperQuantizedAdapter(TensorAdapter[StructuredHost, StructuredGpu | torch.Tensor]):
    """Unified adapter for all ``piper_kernels.weights.QuantizedWeight`` formats."""

    _TAG = "piper-kernels-quantized"

    # --- validation and extraction ---------------------------------------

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

    @classmethod
    def _require(cls, t: torch.Tensor) -> QuantizedWeight:
        return cls._validate_and_unpack(t)[0]

    @classmethod
    def _extract(cls, t: torch.Tensor) -> _ExtractedWeight:
        weight, tensors, metadata = cls._validate_and_unpack(t)
        default_active = weight.default_active_type
        active_type: type[torch.Tensor] = (
            type(weight) if default_active is None else default_active
        )
        if active_type is not type(weight):
            with torch.inference_mode(False):
                weight.empty_active(active_type, device="meta")
        sorted_meta = tuple(sorted(metadata.items()))
        return _ExtractedWeight(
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

    @classmethod
    def _source_meta_representation(cls, state: StructuredHost) -> QuantizedWeight:
        """Build a 0-byte ``meta`` wrapper with canonical target buffer shapes."""
        slot_shapes = _resolve_target_shapes(state.storage, state.target_shapes)
        with torch.inference_mode(False):
            meta_storage = tuple(
                torch.empty(shape, dtype=s.dtype, device="meta")
                if s is not None and shape is not None
                else None
                for s, shape in zip(state.storage, slot_shapes, strict=True)
            )
            return cast(QuantizedWeight, cls._reconstruct(meta_storage, state.meta))

    @classmethod
    def _active_meta_representation(cls, state: StructuredHost) -> torch.Tensor:
        source_meta = cls._source_meta_representation(state)
        if not _is_transcoded(state.meta):
            return source_meta
        with torch.inference_mode(False):
            return source_meta.empty_active(state.meta.active_type, device="meta")

    @staticmethod
    def _active_probe_for_tensor(t: torch.Tensor) -> torch.Tensor:
        if isinstance(t, QuantizedWeight):
            default_active = t.default_active_type
            if default_active is not None and default_active is not type(t):
                with torch.inference_mode(False):
                    return t.empty_active(default_active, device="meta")
        return t

    @classmethod
    def _direct_layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        snap = cls._extract(t)
        w = snap.tensor
        return (
            tuple(w.shape),
            w.dtype,
            w.stride(),
            *snap.id_metadata,
            *((name, tensor_layout(s)) for name, s in snap.named_storage),
        )

    @classmethod
    def _pool_key_for_active(cls, active_probe: torch.Tensor) -> tuple[object, tuple[object, ...]]:
        if type(active_probe) is torch.Tensor:
            return (RegularAdapter, RegularAdapter.layout_signature(active_probe))
        return (cls, cls._direct_layout_signature(active_probe))

    # --- core TensorAdapter contract -------------------------------------

    @classmethod
    def matches(cls, t: torch.Tensor) -> bool:
        if not isinstance(t, QuantizedWeight):
            return False
        cls._validate_and_unpack(t)
        return True

    @classmethod
    def tensor_id(cls, t: torch.Tensor) -> tuple[object, ...]:
        snap = cls._extract(t)
        w = snap.tensor
        return (
            cls._TAG,
            *((name, optional_tensor_id(s)) for name, s in snap.named_storage),
            tuple(w.shape),
            w.stride(),
            *snap.id_metadata,
        )

    @classmethod
    def target_layout_for_tensor(cls, t: torch.Tensor) -> tuple[object, tuple[object, ...]]:
        """Return the ``(adapter_type, signature)`` pool key for an in-memory weight ``t``."""
        return cls._pool_key_for_active(cls._active_probe_for_tensor(t))

    @classmethod
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        """Hashable layout metadata of the active GPU representation for ``t``."""
        return cls.target_layout_for_tensor(t)[1]

    @classmethod
    def target_layout_from_host(
        cls,
        state: StructuredHost,
    ) -> tuple[object, tuple[object, ...]]:
        """Return the active GPU pool key ``(adapter_type, signature)`` for ``state``."""
        return cls._pool_key_for_active(cls._active_meta_representation(state))

    @classmethod
    def capture_host(cls, t: torch.Tensor) -> StructuredHost:
        snap = cls._extract(t)
        # preserve_format (capture_host_tensor default): inner-tensor stride
        # ordering can encode a transposed quantized tensor.
        storage = tuple(capture_host_tensor(s) for _, s in snap.named_storage)
        return StructuredHost(
            storage=storage,
            meta=snap.meta,
            logical_shape=tuple(snap.tensor.shape),
        )

    @classmethod
    def capture_checkpoint_tensor(
        cls,
        source: QuantizedCheckpointTensor,
    ) -> tuple[StructuredHost, tuple[object, object], torch.dtype]:
        """Capture a :class:`QuantizedCheckpointTensor` into host state without reading file slots."""
        if not isinstance(source, QuantizedCheckpointTensor):
            raise TypeError(f"Expected QuantizedCheckpointTensor, got {type(source).__name__}.")
        storage: tuple[StructuredSlot | None, ...] = tuple(
            slot
            if isinstance(slot := source.storage[name], FileBackedTensor)
            else capture_host_tensor(slot)
            for name in source._storage_names
        )
        host = StructuredHost(
            storage=storage,
            meta=_PiperQuantizedMeta(
                wrapper_type=source.wrapper_type,
                storage_names=source._storage_names,
                metadata=source._canonical_metadata,
                active_type=source.resolved_active_type,
            ),
            logical_shape=source.shape,
        )
        return host, cls.target_layout_from_host(host), source.dtype

    @classmethod
    def storage_tensors(cls, state: StructuredHost) -> tuple[HostSource, ...]:
        return tuple(tensor for tensor in state.storage if tensor is not None)

    @classmethod
    def cpu_param(cls, state: StructuredHost) -> nn.Parameter:
        if _is_file_backed(state):
            meta_tensor = cls._source_meta_representation(state)
            with torch.inference_mode(False):
                return nn.Parameter(
                    torch.empty(
                        state.logical_shape,
                        dtype=cls._active_probe_for_tensor(meta_tensor).dtype,
                        device="meta",
                    ),
                    requires_grad=False,
                )
        if state.target_shapes is not None:
            meta_tensor = cls._source_meta_representation(state)
            return nn.Parameter(
                _ProjectedStructuredShard(
                    state,
                    meta_tensor,
                    cls.layout_signature(meta_tensor),
                ),
                requires_grad=False,
            )
        return nn.Parameter(
            cls._reconstruct(cast(tuple[torch.Tensor | None, ...], state.storage), state.meta),
            requires_grad=False,
        )

    @classmethod
    def validation_representation(cls, state: StructuredHost) -> torch.Tensor:
        """Return a zero-I/O active representation probe suitable for merge validation."""
        if _is_transcoded(state.meta):
            return cls._active_meta_representation(state)
        if _is_file_backed(state) or state.target_shapes is not None:
            return cls._source_meta_representation(state)
        return cls._reconstruct(
            cast(tuple[torch.Tensor | None, ...], state.storage),
            state.meta,
        )

    @classmethod
    def materialize_cpu_param(
        cls,
        state: StructuredHost,
        *,
        clone: bool = False,
    ) -> nn.Parameter:
        """Materialize file-backed or projected slots on CPU and reconstruct the wrapper."""
        slot_shapes = _resolve_target_shapes(state.storage, state.target_shapes)
        canonicalize = state.target_shapes is not None
        with torch.inference_mode(False):
            materialized = tuple(
                _materialize_structured_slot(slot, shape, clone=clone, canonicalize=canonicalize)
                for slot, shape in zip(state.storage, slot_shapes, strict=True)
            )
            return nn.Parameter(
                cls._reconstruct(materialized, state.meta),
                requires_grad=False,
            )

    @classmethod
    def accepts_bind_target(
        cls,
        state: StructuredHost,
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        if is_plain_meta_placeholder(target, state.logical_shape):
            return True
        if (
            isinstance(target, _ProjectedStructuredShard)
            and target._layout_signature == layout_signature
        ):
            return True
        if not target.is_meta and matches_layout_signature(cls, layout_signature, target):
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
    def gpu_target_bytes(cls, state: StructuredHost) -> int:
        """Unique GPU target storage bytes allocated for the active representation."""
        active = cls._active_meta_representation(state)
        if isinstance(active, QuantizedWeight):
            tensors, _ = active.as_storage()
            return sum(t.numel() * t.element_size() for t in tensors.values())
        return active.numel() * active.element_size()

    @classmethod
    def alloc_gpu(
        cls,
        state: StructuredHost,
        device: torch.device,
    ) -> StructuredGpu | torch.Tensor:
        if _is_transcoded(state.meta):
            source_meta = cls._source_meta_representation(state)
            target = source_meta.empty_active(state.meta.active_type, device=device)
            if type(target) is torch.Tensor:
                return target
            tensors, _ = cast(QuantizedWeight, target).as_storage()
            return StructuredGpu(storage=tuple(tensors.values()), target=target)
        if state.target_shapes is not None:
            slot_shapes = _resolve_target_shapes(state.storage, state.target_shapes)
            storage = tuple(
                torch.empty(shape, dtype=s.dtype, device=device)
                if s is not None and shape is not None
                else None
                for s, shape in zip(state.storage, slot_shapes, strict=True)
            )
        else:
            storage = tuple(
                None
                if s is None
                else (
                    empty_like_strided(s, device)
                    if isinstance(s, torch.Tensor)
                    else torch.empty(s.shape, dtype=s.dtype, device=device)
                )
                for s in state.storage
            )
        target = cls._reconstruct(storage, state.meta)
        return StructuredGpu(storage=storage, target=target)

    @classmethod
    def gpu_param(
        cls,
        host: StructuredHost,
        gpu_state: StructuredGpu | torch.Tensor,
    ) -> nn.Parameter:
        if isinstance(gpu_state, torch.Tensor):
            return nn.Parameter(gpu_state, requires_grad=False)
        if gpu_state.target is not None:
            return nn.Parameter(gpu_state.target, requires_grad=False)
        return nn.Parameter(
            cls._reconstruct(gpu_state.storage, host.meta),
            requires_grad=False,
        )

    @classmethod
    def copy_to_gpu(
        cls,
        src: StructuredHost,
        dst: StructuredGpu | torch.Tensor,
        *,
        non_blocking: bool = False,
    ) -> None:
        if not _is_transcoded(src.meta):
            assert isinstance(dst, StructuredGpu)
            dst_storage = dst.storage
            if src.target_shapes is not None:
                # View the contiguous GPU buffer to the host slice's tile shape so
                # ``s`` stays unwrapped for ``PinManager._leased_views[id(s)]``.
                dst_storage = tuple(
                    d
                    if s is None or d is None or tuple(d.shape) == tuple(s.shape)
                    else d.view(s.shape)
                    for s, d in zip(src.storage, dst.storage, strict=True)
                )
            for s, d in zip(src.storage, dst_storage, strict=True):
                if s is None:
                    continue
                assert d is not None
                transfer_(d, s, non_blocking=non_blocking)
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
    def compute_dtype(cls, t: torch.Tensor) -> torch.dtype:
        return cls._active_probe_for_tensor(cls._require(t)).dtype

    @classmethod
    def cache_bytes(cls, state: StructuredHost) -> int:
        return sum(s.nbytes for s in state.storage if s is not None)

    @classmethod
    def logical_shape(cls, t: torch.Tensor) -> tuple[int, ...]:
        """Dense shape carried directly by every ``QuantizedWeight``."""
        return tuple(cls._require(t).shape)

    @classmethod
    def validate_cpu_activation(cls, state: StructuredHost) -> None:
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
            if _is_transcoded(target.meta):
                raise ValueError(
                    f"Permanent updates to transcoded {target.meta.wrapper_type.__name__} parameters "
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

    @classmethod
    def _validate_update_capability(
        cls,
        t: torch.Tensor,
        *,
        kind: Literal["addmm", "add"],
    ) -> QuantizedWeight:
        weight = cls._require(t)
        caps = weight_capabilities(weight)
        supported = caps.addmm_update if kind == "addmm" else caps.add_update
        if not supported:
            op_name = "LoRA" if kind == "addmm" else "dense"
            raise ValueError(
                f"{type(weight).__name__} does not support in-place {op_name} weight updates."
            )
        return weight

    @classmethod
    def merge_lora_(
        cls,
        target: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        alpha: float,
        *,
        beta: float = 1.0,
        rounding_seed: int | None = None,
    ) -> None:
        cast(Any, cls._validate_update_capability(target, kind="addmm")).addmm_(
            b,
            a,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
        )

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
        state: StructuredHost,
        *,
        offsets: tuple[int, ...],
        local_shape: tuple[int, ...],
    ) -> tuple[StructuredHost, tuple[object, ...]]:
        """Project a host shard across supported ``QuantizedWeight`` subclasses."""
        storage_map = dict(zip(state.meta.storage_names, state.storage, strict=True))
        meta_map = dict(state.meta.metadata)
        weight_type = state.meta.wrapper_type

        proj_meta = state.meta
        is_2d_row_only = (
            len(state.logical_shape) == 2
            and len(offsets) == 2
            and len(local_shape) == 2
            and offsets[1] == 0
            and local_shape[1] == state.logical_shape[1]
        )
        if weight_type in (PiperNVFP4Tensor, ConvRotNVFP4Tensor):
            proj_storage, target_shapes = _project_nvfp4(
                cls.__name__, state, storage_map, meta_map, offsets, local_shape
            )
        elif is_2d_row_only:
            source_meta = cls._source_meta_representation(state)
            proj_storage, target_shapes, proj_meta = _project_via_row_slice_plan(
                source_meta, state, storage_map, offsets, local_shape
            )
        elif weight_type is ConvRotInt8Tensor:
            proj_storage, target_shapes = _project_convrot_int8(
                state, storage_map, meta_map, offsets, local_shape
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
        cls._validate_and_unpack(source_probe)
        if tuple(source_probe.shape) != local_shape:
            raise ValueError(
                f"{cls.__name__} projected logical shape {tuple(source_probe.shape)} "
                f"does not match target shard shape {local_shape}."
            )
        return projected_host, cls.target_layout_from_host(projected_host)[1]
