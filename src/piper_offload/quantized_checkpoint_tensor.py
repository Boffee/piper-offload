"""Quantized checkpoint tensors backed by file ranges or frozen CPU tensors."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import torch

from ._host_region import _validate_int
from .checkpoint_tensor import narrow_range, split_ranges
from .file_tensor import FileBackedTensor, FileRef

if TYPE_CHECKING:
    from piper_kernels.weights import QuantizedWeight, WeightCapabilities


def _loaded_quantized_weight_cls() -> type[QuantizedWeight] | None:
    """Return ``QuantizedWeight`` when ``piper_kernels.weights`` is already imported."""
    mod = sys.modules.get("piper_kernels.weights")
    return getattr(mod, "QuantizedWeight", None) if mod is not None else None


def is_quantized_weight(value: object) -> TypeGuard[QuantizedWeight]:
    """Return whether ``value`` is a ``piper_kernels.weights.QuantizedWeight`` instance."""
    cls = _loaded_quantized_weight_cls()
    return cls is not None and isinstance(value, cls)


def is_quantized_weight_type(value: object) -> TypeGuard[type[QuantizedWeight]]:
    """Return whether ``value`` is a ``piper_kernels.weights.QuantizedWeight`` subclass."""
    cls = _loaded_quantized_weight_cls()
    return cls is not None and isinstance(value, type) and issubclass(value, cls)


def weight_capabilities(weight: QuantizedWeight) -> WeightCapabilities:
    """Return layout capabilities for ``weight``, falling back for custom subclasses."""
    try:
        return weight.capabilities
    except NotImplementedError:
        from piper_kernels.weights import WeightCapabilities  # noqa: PLC0415

        return WeightCapabilities(direct_execution=True)


def apply_row_slice_plan(
    probe: QuantizedWeight,
    storage: Mapping[str, FileBackedTensor | torch.Tensor],
    start: int,
    end: int,
) -> tuple[dict[str, FileBackedTensor | torch.Tensor], dict[str, Any]]:
    """Slice contiguous logical rows ``[start, end)`` via ``probe.row_slice_plan()``.

    Reads only ``cpu_validated_slots`` (such as variable-row ``row_offsets``) when
    file-backed, validates returned spans against slot bounds, and returns
    ``(sliced_storage, plan.metadata)``.
    """
    return _slice_with_cpu_slots(probe, storage, start, end, _read_cpu_slots(probe, storage))


def _read_cpu_slots(
    probe: QuantizedWeight, storage: Mapping[str, FileBackedTensor | torch.Tensor],
) -> dict[str, torch.Tensor]:
    cpu_slots: dict[str, torch.Tensor] = {}
    for slot_name in probe.cpu_validated_slots:
        if slot_name not in storage:
            continue
        slot = storage[slot_name]
        cpu_slots[slot_name] = (
            slot if isinstance(slot, torch.Tensor) else slot.read_cpu(max_bytes=slot.nbytes)
        )
    return cpu_slots


def _slice_with_cpu_slots(
    probe: QuantizedWeight, storage: Mapping[str, FileBackedTensor | torch.Tensor],
    start: int, end: int, cpu_slots: dict[str, torch.Tensor],
) -> tuple[dict[str, FileBackedTensor | torch.Tensor], dict[str, Any]]:
    wrapper_type = type(probe)
    plan = probe.row_slice_plan(start, end, cpu_slots=cpu_slots if cpu_slots else None)
    if set(plan.slots.keys()) != set(storage.keys()):
        raise ValueError(
            f"{wrapper_type.__name__}.row_slice_plan() keys {sorted(plan.slots.keys())} "
            f"do not match storage keys {sorted(storage.keys())}."
        )
    new_storage: dict[str, FileBackedTensor | torch.Tensor] = {}
    for name, span in plan.slots.items():
        orig = storage[name]
        if span is None:
            new_storage[name] = orig
            continue
        orig_numel = orig.numel()
        span_numel = math.prod(span.shape)
        if span.offset < 0 or span.offset + span_numel > orig_numel:
            raise ValueError(
                f"{wrapper_type.__name__}.row_slice_plan() span for {name!r} "
                f"[{span.offset}, {span.offset + span_numel}) exceeds slot length {orig_numel}."
            )
        if isinstance(orig, FileBackedTensor):
            new_storage[name] = FileBackedTensor(
                file_ref=orig.file_ref,
                offset=orig.offset + span.offset * orig.dtype.itemsize,
                dtype=orig.dtype,
                shape=span.shape,
            )
        else:
            if not orig.is_contiguous():
                raise ValueError(
                    f"{wrapper_type.__name__} row slice requires contiguous {name!r} storage."
                )
            with torch.inference_mode(False):
                new_storage[name] = (
                    orig.reshape(-1).narrow(0, span.offset, span_numel).view(span.shape)
                )
    return new_storage, dict(plan.metadata)


def _validate_storage_slot(
    value: object,
    name: str,
) -> FileBackedTensor | torch.Tensor:
    if isinstance(value, FileBackedTensor):
        return value
    if type(value) is torch.Tensor:
        if value.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False).")
        if value.is_meta:
            raise ValueError(f"{name} must own physical storage, not meta.")
        if value.device.type != "cpu":
            raise ValueError(f"{name} must reside on CPU or be a FileBackedTensor, got {value.device}.")
        if value.layout is not torch.strided:
            raise ValueError(f"{name} must use strided layout, got {value.layout}.")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")
        return value
    raise TypeError(f"{name} must be a FileBackedTensor or plain torch.Tensor, got {type(value).__name__}.")


def _check_max_bytes(values: tuple[FileBackedTensor | torch.Tensor | None, ...], max_bytes: int | None) -> None:
    if max_bytes is None:
        return
    _validate_int(max_bytes, "max_bytes", minimum=0)
    total_file_bytes = sum(val.nbytes for val in values if isinstance(val, FileBackedTensor))
    if total_file_bytes > max_bytes:
        raise ValueError(
            f"Reading file-backed weight requires {total_file_bytes} bytes, exceeding max_bytes={max_bytes}."
        )


def _materialize_field(value: FileBackedTensor | torch.Tensor) -> torch.Tensor:
    if isinstance(value, FileBackedTensor):
        return value.read_cpu(max_bytes=None)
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


def metadata_key(value: object | None) -> object | None:
    """Hashable key for opaque quant metadata (dataclasses, configs)."""
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__module__,
            type(value).__qualname__,
            _freeze_hashable(asdict(value)),
        )
    return repr(value)


def direct_quantized_layout_signature(weight: QuantizedWeight) -> tuple[object, ...]:
    """Identity-free layout key for one concrete ``QuantizedWeight`` representation."""
    tensors, metadata = weight.as_storage()
    for name, tensor in tensors.items():
        if not tensor.is_contiguous():
            raise ValueError(
                f"{type(weight).__name__} storage tensor {name!r} must be contiguous"
            )
    sorted_meta = tuple(sorted(metadata.items()))
    return (
        tuple(weight.shape),
        weight.dtype,
        weight.stride(),
        type(weight),
        tuple((key, metadata_key(val)) for key, val in sorted_meta),
        *((name, (tuple(s.shape), s.dtype, s.stride())) for name, s in tensors.items()),
    )


def active_pool_layout(active_probe: torch.Tensor) -> tuple[str, tuple[object, ...]]:
    """Return the VRAM pool layout key ``(kind, signature)`` for an active probe."""
    if type(active_probe) is torch.Tensor:
        return (
            "regular",
            (tuple(active_probe.shape), active_probe.dtype, active_probe.layout),
        )
    if is_quantized_weight(active_probe):
        return ("quantized", direct_quantized_layout_signature(active_probe))
    raise TypeError(
        f"Unsupported active target type {type(active_probe).__name__!r}; "
        "expected torch.Tensor or QuantizedWeight."
    )


def active_probe_bytes(active_probe: torch.Tensor) -> int:
    """Return unique GPU storage bytes required by an active probe."""
    if is_quantized_weight(active_probe):
        tensors, _ = active_probe.as_storage()
        return sum(t.numel() * t.element_size() for t in tensors.values())
    return active_probe.numel() * active_probe.element_size()


def _freeze_hashable(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return ("tensor", id(value))
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                ((repr(k), _freeze_hashable(v)) for k, v in value.items()),
                key=lambda item: item[0],
            )
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_hashable(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted((_freeze_hashable(v) for v in value), key=repr))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _validate_quantized_storage(storage: object) -> dict[str, FileBackedTensor | torch.Tensor]:
    if not isinstance(storage, Mapping) or not storage:
        raise ValueError("QuantizedCheckpointTensor.storage must be a non-empty mapping.")
    validated: dict[str, FileBackedTensor | torch.Tensor] = {}
    for key, value in storage.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"QuantizedCheckpointTensor.storage keys must be non-empty strings, got {key!r}.")
        validated[key] = _validate_storage_slot(value, f"QuantizedCheckpointTensor.storage[{key!r}]")
    return validated


def _validate_quantized_metadata(metadata: object) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise TypeError(f"QuantizedCheckpointTensor.metadata must be a mapping, got {type(metadata).__name__}.")
    validated: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"QuantizedCheckpointTensor.metadata keys must be non-empty strings, got {key!r}.")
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
            f"QuantizedCheckpointTensor.logical_shape must be a tuple of ints, got {type(logical_shape).__name__}."
        )
    for dim in logical_shape:
        _validate_int(dim, "QuantizedCheckpointTensor.logical_shape dimension", minimum=0)
    resolved = tuple(int(dim) for dim in logical_shape)
    if resolved != reconstructed_shape:
        raise ValueError(
            f"QuantizedCheckpointTensor.logical_shape {resolved} does not match "
            f"{wrapper_name} reconstructed shape {reconstructed_shape}."
        )
    return resolved


def _resolve_active_type(
    wrapper_type: type[QuantizedWeight],
    probe: QuantizedWeight,
    requested: object,
) -> tuple[type[torch.Tensor], torch.Tensor]:
    """Validate and resolve the active execution representation on ``meta``."""
    default = probe.default_active_type
    if requested is not None:
        if not isinstance(requested, type) or not issubclass(requested, torch.Tensor):
            raise TypeError(
                "QuantizedCheckpointTensor.active_type must be a torch.Tensor subclass or None, "
                f"got {requested!r}."
            )
        if requested is _loaded_quantized_weight_cls():
            raise ValueError(
                "QuantizedCheckpointTensor.active_type must be a concrete torch.Tensor or QuantizedWeight "
                "subclass, not QuantizedWeight itself."
            )
        resolved: type[torch.Tensor] = requested
    else:
        resolved = wrapper_type if default is None else default

    if resolved is wrapper_type:
        if default is not None and not weight_capabilities(probe).direct_execution:
            raise NotImplementedError(
                f"{wrapper_type.__name__} does not support direct execution; "
                "specify a supported active_type."
            )
        return resolved, probe

    with torch.inference_mode(False):
        active_probe = probe.empty_active(resolved, device="meta")
    return resolved, active_probe


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False, eq=False)
class QuantizedCheckpointTensor:
    """Handle-free descriptor for a :class:`piper_kernels.weights.QuantizedWeight` parameter.

    Validates storage keys, shapes, dtypes, quantization metadata, and the
    resolved ``active_type`` against ``wrapper_type.from_storage()`` (and
    ``empty_active(..., device="meta")`` when transcoding) using ephemeral
    ``meta`` tensors without performing disk I/O. Individual storage slots may
    be :class:`FileBackedTensor` or contiguous frozen CPU :class:`torch.Tensor`
    values (such as scalar scales).
    """

    wrapper_type: type[QuantizedWeight]
    storage: Mapping[str, FileBackedTensor | torch.Tensor]
    metadata: Mapping[str, Any]
    shape: tuple[int, ...] = field(init=False)
    active_type: type[torch.Tensor] = field(kw_only=True)
    _compute_dtype: torch.dtype = field(init=False, repr=False)
    _storage_names: tuple[str, ...] = field(init=False, repr=False)
    _target_layout: tuple[str, tuple[object, ...]] = field(init=False, repr=False)
    _gpu_target_bytes: int = field(init=False, repr=False)
    _active_capabilities: WeightCapabilities | None = field(init=False, repr=False)

    def __init__(
        self,
        wrapper_type: type[QuantizedWeight],
        storage: Mapping[str, FileBackedTensor | torch.Tensor],
        metadata: Mapping[str, Any],
        logical_shape: tuple[int, ...] | None = None,
        *,
        active_type: type[torch.Tensor] | None = None,
    ) -> None:
        if not is_quantized_weight_type(wrapper_type):
            raise TypeError(
                "QuantizedCheckpointTensor.wrapper_type must be a QuantizedWeight subclass, "
                f"got {wrapper_type!r}."
            )
        if wrapper_type is _loaded_quantized_weight_cls():
            raise ValueError(
                "QuantizedCheckpointTensor.wrapper_type must be a concrete QuantizedWeight subclass, "
                "not QuantizedWeight itself."
            )
        validated_storage = _validate_quantized_storage(storage)
        validated_meta = _validate_quantized_metadata(metadata)

        with torch.inference_mode(False):
            meta_tensors = {
                key: torch.empty(val.shape, dtype=val.dtype, device="meta")
                for key, val in validated_storage.items()
            }
            probe = wrapper_type.from_storage(meta_tensors, dict(validated_meta))
            canonical_tensors, _ = probe.as_storage()

        if set(canonical_tensors.keys()) != set(validated_storage.keys()):
            raise ValueError(
                f"QuantizedCheckpointTensor.storage keys {sorted(validated_storage.keys())} do not match "
                f"{wrapper_type.__name__} canonical storage keys {sorted(canonical_tensors.keys())}."
            )
        for name, tensor in canonical_tensors.items():
            orig = validated_storage[name]
            if tuple(tensor.shape) != tuple(orig.shape) or tensor.dtype is not orig.dtype:
                raise ValueError(
                    f"QuantizedCheckpointTensor.storage[{name!r}] layout {(tuple(orig.shape), orig.dtype)} "
                    f"does not match {wrapper_type.__name__} canonical layout "
                    f"{(tuple(tensor.shape), tensor.dtype)}."
                )

        # Validate any already-materialized CPU-validated slots upfront (zero disk I/O).
        present_cpu_slots = [name for name in wrapper_type.cpu_validated_slots if name in validated_storage]
        if present_cpu_slots:
            materialized_cpu: dict[str, torch.Tensor] = {
                n: val
                for n in present_cpu_slots
                if isinstance((val := validated_storage[n]), torch.Tensor)
            }
            if len(materialized_cpu) == len(present_cpu_slots):
                probe.validate_cpu_slots(materialized_cpu)

        reconstructed_shape = tuple(int(dim) for dim in probe.shape)
        resolved_shape = _validate_logical_shape(logical_shape, reconstructed_shape, wrapper_type.__name__)

        resolved_active_type, active_probe = _resolve_active_type(wrapper_type, probe, active_type)
        active_shape = tuple(int(dim) for dim in active_probe.shape)
        if active_shape != resolved_shape:
            raise ValueError(
                f"QuantizedCheckpointTensor active target {resolved_active_type.__name__} shape {active_shape} "
                f"does not match {wrapper_type.__name__} logical shape {resolved_shape}."
            )

        storage_names = tuple(canonical_tensors.keys())
        target_layout = active_pool_layout(active_probe)
        gpu_target_bytes = active_probe_bytes(active_probe)
        active_capabilities = (
            weight_capabilities(active_probe)
            if is_quantized_weight(active_probe)
            else None
        )

        object.__setattr__(self, "wrapper_type", wrapper_type)
        object.__setattr__(self, "storage", MappingProxyType(validated_storage))
        object.__setattr__(self, "metadata", MappingProxyType(validated_meta))
        object.__setattr__(self, "shape", resolved_shape)
        object.__setattr__(self, "active_type", resolved_active_type)
        object.__setattr__(self, "_compute_dtype", active_probe.dtype)
        object.__setattr__(self, "_storage_names", storage_names)
        object.__setattr__(self, "_target_layout", target_layout)
        object.__setattr__(self, "_gpu_target_bytes", gpu_target_bytes)
        object.__setattr__(self, "_active_capabilities", active_capabilities)

    def _meta_probe(self) -> QuantizedWeight:
        with torch.inference_mode(False):
            meta_tensors = {
                key: torch.empty(val.shape, dtype=val.dtype, device="meta")
                for key, val in self.storage.items()
            }
            return self.wrapper_type.from_storage(meta_tensors, dict(self.metadata))

    @property
    def dtype(self) -> torch.dtype:
        """Logical compute dtype reported by the resolved active representation."""
        return self._compute_dtype

    @property
    def ndim(self) -> int:
        """Number of logical dimensions."""
        return len(self.shape)

    def numel(self) -> int:
        """Total number of logical elements."""
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Total stored bytes across every storage slot."""
        return sum(val.nbytes for val in self.storage.values())

    @property
    def file_refs(self) -> frozenset[FileRef]:
        """Distinct :class:`FileRef` objects referenced by file-backed slots."""
        return frozenset(val.file_ref for val in self.storage.values() if isinstance(val, FileBackedTensor))

    def split(self, sizes: tuple[int, ...], /, dim: Literal[0] = 0) -> tuple[QuantizedCheckpointTensor, ...]:
        """Partition logical output rows into handle-free descriptors."""
        ranges = split_ranges(self.shape, sizes, dim)
        probe = self._meta_probe()
        cpu_slots = _read_cpu_slots(probe, self.storage)
        return tuple(
            QuantizedCheckpointTensor(
                self.wrapper_type,
                *_slice_with_cpu_slots(probe, self.storage, start, end, cpu_slots),
                active_type=self.active_type,
            )
            for start, end in ranges
        )

    def narrow(self, dim: Literal[0], start: int, length: int) -> QuantizedCheckpointTensor:
        """Return a logical dim-0 slice ``[start, start + length)`` via ``wrapper_type.row_slice_plan()``.

        Contiguous formats (including GGUF, ConvRot INT8, and uniform Trellis)
        advance file offsets without reading weight payloads. Variable-row
        formats read only their small ``cpu_validated_slots`` (such as
        ``row_offsets``) when file-backed.
        """
        s, e = narrow_range(self.shape, dim, start, length)
        new_storage, new_meta = apply_row_slice_plan(self._meta_probe(), self.storage, s, e)
        return QuantizedCheckpointTensor(
            self.wrapper_type,
            new_storage,
            new_meta,
            active_type=self.active_type,
        )

    def read_cpu(self, *, max_bytes: int | None) -> QuantizedWeight:
        """Materialize all file-backed slots on CPU and reconstruct ``wrapper_type``.

        Requires an explicit ``max_bytes`` bound: pass an integer cap to bound
        total file bytes read before allocation, or ``max_bytes=None`` for an
        explicitly unbounded full-weight read.
        """
        _check_max_bytes(tuple(self.storage.values()), max_bytes)
        with torch.inference_mode(False):
            tensors = {key: _materialize_field(val) for key, val in self.storage.items()}
            reconstructed = self.wrapper_type.from_storage(tensors, dict(self.metadata))
            present_cpu = {
                name: tensors[name]
                for name in self.wrapper_type.cpu_validated_slots
                if name in tensors
            }
            if present_cpu:
                reconstructed.validate_cpu_slots(present_cpu)
            return reconstructed

    def __eq__(self, other: object) -> bool:
        if type(other) is not QuantizedCheckpointTensor:
            return False
        if (
            self.wrapper_type is not other.wrapper_type
            or self.active_type is not other.active_type
            or self.shape != other.shape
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
        return hash(
            (
                self.wrapper_type,
                self.active_type,
                storage_key,
                _freeze_hashable(self.metadata),
                self.shape,
            )
        )


__all__ = ["QuantizedCheckpointTensor"]
