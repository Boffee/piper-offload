"""Handle-free quantized entry descriptors backed by :class:`FileTensor` and CPU scalars."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import torch
from piper_kernels.weights import QuantizedWeight

from ._host_region import _validate_int
from .file_tensor import FileRef, FileTensor
from .trellis_parameter import (
    TrellisParameter,
    _validate_block_size,
    validate_row_widths_cpu,
)


def _validate_entry_tensor_field(
    value: object,
    name: str,
    *,
    require_contiguous: bool = True,
) -> FileTensor | torch.Tensor:
    if isinstance(value, FileTensor):
        return value
    if type(value) is torch.Tensor:
        if value.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False).")
        if value.is_meta:
            raise ValueError(f"{name} must own physical storage, not meta.")
        if value.device.type != "cpu":
            raise ValueError(f"{name} must reside on CPU or be a FileTensor, got {value.device}.")
        if value.layout is not torch.strided:
            raise ValueError(f"{name} must use strided layout, got {value.layout}.")
        if require_contiguous and not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")
        return value
    raise TypeError(f"{name} must be a FileTensor or plain torch.Tensor, got {type(value).__name__}.")


def _check_max_bytes(values: tuple[FileTensor | torch.Tensor | None, ...], max_bytes: int | None) -> None:
    if max_bytes is None:
        return
    _validate_int(max_bytes, "max_bytes", minimum=0)
    total_file_bytes = sum(val.nbytes for val in values if isinstance(val, FileTensor))
    if total_file_bytes > max_bytes:
        raise ValueError(
            f"Reading file-backed entry requires {total_file_bytes} bytes, exceeding max_bytes={max_bytes}."
        )


def _materialize_field(value: FileTensor | torch.Tensor) -> torch.Tensor:
    if isinstance(value, FileTensor):
        return value.read_cpu()
    with torch.inference_mode(False):
        return value.detach()


def _meta_value_equal(left: object, right: object) -> bool:
    if left is right:
        return True
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return False
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _meta_value_equal(left[k], right[k]) for k in left
        )
    if (isinstance(left, tuple) and isinstance(right, tuple)) or (
        isinstance(left, list) and isinstance(right, list)
    ):
        return len(left) == len(right) and all(
            _meta_value_equal(lv, rv) for lv, rv in zip(left, right, strict=True)
        )
    return bool(left == right)


def _freeze_hashable(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return ("tensor", id(value))
    if isinstance(value, Mapping):
        return tuple(sorted((repr(k), _freeze_hashable(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_hashable(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted((_freeze_hashable(v) for v in value), key=repr))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _validate_quantized_storage(storage: object) -> dict[str, FileTensor | torch.Tensor]:
    if not isinstance(storage, Mapping) or not storage:
        raise ValueError("QuantizedEntry.storage must be a non-empty mapping.")
    validated: dict[str, FileTensor | torch.Tensor] = {}
    for key, value in storage.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"QuantizedEntry.storage keys must be non-empty strings, got {key!r}.")
        validated[key] = _validate_entry_tensor_field(
            value,
            f"QuantizedEntry.storage[{key!r}]",
            require_contiguous=True,
        )
    return validated


def _validate_quantized_metadata(metadata: object) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise TypeError(f"QuantizedEntry.metadata must be a mapping, got {type(metadata).__name__}.")
    validated: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"QuantizedEntry.metadata keys must be non-empty strings, got {key!r}.")
        validated[key] = value
    return validated


def _validate_logical_shape(
    logical_shape: object,
    reconstructed_shape: tuple[int, ...],
    wrapper_name: str,
) -> tuple[int, ...]:
    if logical_shape is None:
        return reconstructed_shape
    if not isinstance(logical_shape, tuple):
        raise TypeError(
            f"QuantizedEntry.logical_shape must be a tuple of ints, got {type(logical_shape).__name__}."
        )
    for dim in logical_shape:
        _validate_int(dim, "QuantizedEntry.logical_shape dimension", minimum=0)
    resolved = tuple(int(dim) for dim in logical_shape)
    if resolved != reconstructed_shape:
        raise ValueError(
            f"QuantizedEntry.logical_shape {resolved} does not match "
            f"{wrapper_name} reconstructed shape {reconstructed_shape}."
        )
    return resolved


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class QuantizedEntry:
    """Handle-free descriptor for a :class:`piper_kernels.weights.QuantizedWeight` parameter.

    Validates storage keys, shapes, dtypes, and quantization metadata against
    ``wrapper_type.from_storage()`` using ephemeral ``meta`` tensors without
    performing disk I/O. Individual storage slots may be :class:`FileTensor`
    or contiguous frozen CPU :class:`torch.Tensor` values (such as scalar scales).
    """

    wrapper_type: type[QuantizedWeight]
    storage: Mapping[str, FileTensor | torch.Tensor]
    metadata: Mapping[str, Any]
    logical_shape: tuple[int, ...] | None = None
    _compute_dtype: torch.dtype = field(init=False, repr=False)
    _storage_names: tuple[str, ...] = field(init=False, repr=False)
    _canonical_metadata: tuple[tuple[str, Any], ...] = field(init=False, repr=False)
    _probe_stride: tuple[int, ...] = field(init=False, repr=False)
    _slot_layouts: tuple[tuple[str, tuple[tuple[int, ...], torch.dtype, tuple[int, ...]]], ...] = (
        field(init=False, repr=False)
    )

    def __post_init__(self) -> None:
        wt = self.wrapper_type
        if not isinstance(wt, type) or not issubclass(wt, QuantizedWeight):
            raise TypeError(
                "QuantizedEntry.wrapper_type must be a QuantizedWeight subclass, "
                f"got {wt!r}."
            )
        if wt is QuantizedWeight:
            raise ValueError(
                "QuantizedEntry.wrapper_type must be a concrete QuantizedWeight subclass, not QuantizedWeight itself."
            )
        validated_storage = _validate_quantized_storage(self.storage)
        validated_meta = _validate_quantized_metadata(self.metadata)

        with torch.inference_mode(False):
            meta_tensors = {
                key: torch.empty(val.shape, dtype=val.dtype, device="meta")
                for key, val in validated_storage.items()
            }
            probe = wt.from_storage(meta_tensors, dict(validated_meta))
            canonical_tensors, canonical_meta = probe.as_storage()

        if set(canonical_tensors.keys()) != set(validated_storage.keys()):
            raise ValueError(
                f"QuantizedEntry.storage keys {sorted(validated_storage.keys())} do not match "
                f"{wt.__name__} canonical storage keys {sorted(canonical_tensors.keys())}."
            )
        for name, tensor in canonical_tensors.items():
            orig = validated_storage[name]
            if tuple(tensor.shape) != tuple(orig.shape) or tensor.dtype is not orig.dtype:
                raise ValueError(
                    f"QuantizedEntry.storage[{name!r}] layout {(tuple(orig.shape), orig.dtype)} "
                    f"does not match {wt.__name__} canonical layout "
                    f"{(tuple(tensor.shape), tensor.dtype)}."
                )

        storage_names = tuple(canonical_tensors.keys())
        canonical_meta_tuple = tuple(sorted(canonical_meta.items()))
        slot_layouts = tuple(
            (
                name,
                (
                    tuple(canonical_tensors[name].shape),
                    canonical_tensors[name].dtype,
                    tuple(canonical_tensors[name].stride()),
                ),
            )
            for name in storage_names
        )
        reconstructed_shape = tuple(int(dim) for dim in probe.shape)
        resolved_shape = _validate_logical_shape(self.logical_shape, reconstructed_shape, wt.__name__)

        object.__setattr__(self, "storage", MappingProxyType(validated_storage))
        object.__setattr__(self, "metadata", MappingProxyType(validated_meta))
        object.__setattr__(self, "logical_shape", resolved_shape)
        object.__setattr__(self, "_compute_dtype", probe.dtype)
        object.__setattr__(self, "_storage_names", storage_names)
        object.__setattr__(self, "_canonical_metadata", canonical_meta_tuple)
        object.__setattr__(self, "_probe_stride", tuple(probe.stride()))
        object.__setattr__(self, "_slot_layouts", slot_layouts)

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical weight shape validated from the wrapped format."""
        assert self.logical_shape is not None
        return self.logical_shape

    @property
    def dtype(self) -> torch.dtype:
        """Logical compute dtype reported by ``wrapper_type``."""
        return self._compute_dtype

    @property
    def nbytes(self) -> int:
        """Total stored bytes across every storage slot."""
        return sum(val.nbytes for val in self.storage.values())

    @property
    def file_refs(self) -> frozenset[FileRef]:
        """Distinct :class:`FileRef` objects referenced by file-backed slots."""
        return frozenset(val.file_ref for val in self.storage.values() if isinstance(val, FileTensor))

    def read_cpu(self, *, max_bytes: int | None = None) -> QuantizedWeight:
        """Materialize all file-backed slots on CPU and reconstruct ``wrapper_type``."""
        _check_max_bytes(tuple(self.storage.values()), max_bytes)
        with torch.inference_mode(False):
            tensors = {key: _materialize_field(val) for key, val in self.storage.items()}
            return self.wrapper_type.from_storage(tensors, dict(self.metadata))

    def __eq__(self, other: object) -> bool:
        if type(other) is not QuantizedEntry:
            return False
        if (
            self.wrapper_type is not other.wrapper_type
            or self.logical_shape != other.logical_shape
            or self.storage.keys() != other.storage.keys()
            or not _meta_value_equal(self.metadata, other.metadata)
        ):
            return False
        return all(_meta_value_equal(self.storage[k], other.storage[k]) for k in self.storage)

    def __hash__(self) -> int:
        storage_key = tuple(
            (k, ("tensor", id(v)) if isinstance(v, torch.Tensor) else v)
            for k, v in sorted(self.storage.items())
        )
        return hash((self.wrapper_type, storage_key, _freeze_hashable(self.metadata), self.logical_shape))


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class TrellisEntry:
    """Handle-free descriptor for a trellis-coded ConvRot INT8 parameter."""

    bitstreams: FileTensor | torch.Tensor
    block_scales: FileTensor | torch.Tensor
    scale: FileTensor | torch.Tensor
    block_size: int = field(kw_only=True)
    group_size: int = field(kw_only=True)
    dtype: torch.dtype = field(default=torch.bfloat16, kw_only=True)
    act_per_tensor_scale: FileTensor | torch.Tensor | None = field(default=None, kw_only=True)
    row_widths: FileTensor | torch.Tensor | None = field(default=None, kw_only=True)
    _logical_shape: tuple[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        resolved_block_size = _validate_block_size(self.block_size)
        _validate_int(self.group_size, "TrellisEntry.group_size", minimum=1)
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"TrellisEntry.dtype must be a torch.dtype, got {type(self.dtype).__name__}.")

        bitstreams = _validate_entry_tensor_field(
            self.bitstreams, "TrellisEntry.bitstreams", require_contiguous=False
        )
        block_scales = _validate_entry_tensor_field(
            self.block_scales, "TrellisEntry.block_scales", require_contiguous=False
        )
        scale = _validate_entry_tensor_field(
            self.scale, "TrellisEntry.scale", require_contiguous=False
        )
        act_scale = (
            None
            if self.act_per_tensor_scale is None
            else _validate_entry_tensor_field(
                self.act_per_tensor_scale, "TrellisEntry.act_per_tensor_scale", require_contiguous=False
            )
        )
        row_widths = (
            None
            if self.row_widths is None
            else _validate_entry_tensor_field(
                self.row_widths, "TrellisEntry.row_widths", require_contiguous=False
            )
        )

        with torch.inference_mode(False):
            meta_rw = (
                None
                if row_widths is None
                else torch.empty(row_widths.shape, dtype=row_widths.dtype, device="meta")
            )
            meta_act = (
                None
                if act_scale is None
                else torch.empty(act_scale.shape, dtype=act_scale.dtype, device="meta")
            )
            probe = TrellisParameter(
                torch.empty(bitstreams.shape, dtype=bitstreams.dtype, device="meta"),
                torch.empty(block_scales.shape, dtype=block_scales.dtype, device="meta"),
                torch.empty(scale.shape, dtype=scale.dtype, device="meta"),
                block_size=resolved_block_size,
                group_size=self.group_size,
                dtype=self.dtype,
                act_per_tensor_scale=meta_act,
                row_widths=meta_rw,
            )

        rows, blocks = block_scales.shape
        if isinstance(row_widths, torch.Tensor):
            validate_row_widths_cpu(
                row_widths,
                rows=rows,
                blocks=blocks,
                block_size=resolved_block_size,
                bitstream_bytes=bitstreams.numel if isinstance(bitstreams, FileTensor) else bitstreams.numel(),
            )

        object.__setattr__(self, "bitstreams", bitstreams)
        object.__setattr__(self, "block_scales", block_scales)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "block_size", resolved_block_size)
        object.__setattr__(self, "act_per_tensor_scale", act_scale)
        object.__setattr__(self, "row_widths", row_widths)
        object.__setattr__(self, "_logical_shape", (int(probe.shape[0]), int(probe.shape[1])))

    @property
    def logical_shape(self) -> tuple[int, int]:
        """Logical 2-D matrix shape ``(out_features, in_features)``."""
        return self._logical_shape

    @property
    def shape(self) -> tuple[int, int]:
        """Logical 2-D matrix shape ``(out_features, in_features)``."""
        return self._logical_shape

    @property
    def nbytes(self) -> int:
        """Total stored bytes across all packed tensors and metadata tensors."""
        parts: tuple[FileTensor | torch.Tensor | None, ...] = (
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_widths,
            self.act_per_tensor_scale,
        )
        return sum(part.nbytes for part in parts if part is not None)

    @property
    def file_refs(self) -> frozenset[FileRef]:
        """Distinct :class:`FileRef` objects referenced by file-backed fields."""
        parts: tuple[FileTensor | torch.Tensor | None, ...] = (
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_widths,
            self.act_per_tensor_scale,
        )
        return frozenset(part.file_ref for part in parts if isinstance(part, FileTensor))

    def read_cpu(self, *, max_bytes: int | None = None) -> TrellisParameter:
        """Materialize all file-backed fields on CPU and wrap in a :class:`TrellisParameter`."""
        _check_max_bytes(
            (self.bitstreams, self.block_scales, self.scale, self.row_widths, self.act_per_tensor_scale),
            max_bytes,
        )
        with torch.inference_mode(False):
            return TrellisParameter(
                _materialize_field(self.bitstreams),
                _materialize_field(self.block_scales),
                _materialize_field(self.scale),
                block_size=self.block_size,
                group_size=self.group_size,
                dtype=self.dtype,
                act_per_tensor_scale=(
                    None if self.act_per_tensor_scale is None else _materialize_field(self.act_per_tensor_scale)
                ),
                row_widths=None if self.row_widths is None else _materialize_field(self.row_widths),
            )

    def _key_fields(self) -> tuple[object, ...]:
        return (
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.block_size,
            self.group_size,
            self.dtype,
            self.act_per_tensor_scale,
            self.row_widths,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not TrellisEntry:
            return False
        return all(
            _meta_value_equal(left, right)
            for left, right in zip(self._key_fields(), other._key_fields(), strict=True)
        )

    def __hash__(self) -> int:
        return hash(
            tuple(
                ("tensor", id(field_val)) if isinstance(field_val, torch.Tensor) else field_val
                for field_val in self._key_fields()
            )
        )


__all__ = ["QuantizedEntry", "TrellisEntry"]
