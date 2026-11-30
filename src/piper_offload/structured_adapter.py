"""Shared base for Piper structured-tensor adapters.

Piper Kernels represents each quantized weight as a tensor subclass wrapping a
handful of inner storage tensors (packed elements + scales) plus reconstruction
metadata. Moving such a weight across the CPU<->GPU boundary is the same
mechanical dance for every format: capture each inner tensor into host memory,
allocate stride-matching GPU storage, bulk-copy, and rebuild the wrapper from
storage + a metadata snapshot. Only a few things vary per format: which inner
tensors exist (and whether some are optional), how the wrapper is
reconstructed, the identity/layout metadata that distinguishes incompatible
variants, and the logical compute dtype.

:class:`StructuredTensorAdapter` captures the shared mechanics once and exposes
the per-format parts as small hooks. :class:`~piper_offload.piper_quantized_adapter.PiperQuantizedAdapter`
subclasses it for all :class:`piper_kernels.weights.QuantizedWeight` formats,
and external tensor subclasses may subclass it directly.

Capabilities beyond inference movement and metadata queries (DTensor
shard projection and in-place LoRA or dense merge) can be implemented on a
concrete subclass and validated per target through
``validate_lora_merge`` / ``validate_dense_merge`` / ``project_shard``.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, NoReturn, cast

import torch
from torch import nn

from .file_tensor import FileTensor
from .pin_manager import HostSource
from .tensor_adapters import (
    DenseMergeTensorAdapter,
    DenseMergeValidationTensorAdapter,
    LoRAMergeTensorAdapter,
    LoRAMergeValidationTensorAdapter,
    adapter_name,
    capture_host_tensor,
    contiguous_strides,
    empty_like_strided,
    is_plain_meta_placeholder,
    matches_layout_signature,
    optional_tensor_id,
    tensor_layout,
    transfer_,
)

type StructuredSlot = torch.Tensor | FileTensor

__all__ = [
    "StructuredGpu",
    "StructuredHost",
    "StructuredSlot",
    "StructuredSnapshot",
    "StructuredTensorAdapter",
    "_KernelMergeStructuredAdapter",
    "_ProjectedStructuredShard",
    "_ProjectedStructuredShardAdapter",
]


@dataclass(slots=True, frozen=True)
class StructuredSnapshot[MetaT]:
    """Validated single-pass snapshot of a structured tensor's storage and metadata."""

    tensor: torch.Tensor
    named_storage: tuple[tuple[str, torch.Tensor | None], ...]
    meta: MetaT
    id_metadata: tuple[object, ...]


@dataclass(slots=True, frozen=True)
class StructuredHost[MetaT]:
    """CPU state for a structured tensor subclass.

    ``storage`` holds the inner storage tensors positionally, parallel to
    the slots returned by :meth:`StructuredTensorAdapter._extract`; an entry
    may be ``None`` for an absent optional tensor, a :class:`torch.Tensor`,
    or a :class:`FileTensor`. ``meta`` is
    the immutable metadata snapshot used to rebuild the wrapper on each move,
    and ``logical_shape`` is the dense wrapper shape preserved across offload.
    When ``target_shapes`` is not ``None`` (e.g., non-canonical projected host
    views such as ``Shard(1)`` or swizzled tile-grid slices), RAM-owned CPU
    rests behind :class:`_ProjectedStructuredShard` (and file-backed storage
    rests on frozen ``meta``) until CUDA activation allocates contiguous buffers
    matching each slot's target shape.
    """

    storage: tuple[StructuredSlot | None, ...]
    meta: MetaT
    logical_shape: tuple[int, ...]
    target_shapes: tuple[tuple[int, ...] | None, ...] | None = None


def _slot_numel(slot: StructuredSlot) -> int:
    return slot.numel() if isinstance(slot, torch.Tensor) else slot.numel


def _is_file_backed(state: StructuredHost[Any]) -> bool:
    return any(isinstance(slot, FileTensor) for slot in state.storage)


def _is_canonical_slot(
    slot: StructuredSlot | None,
    target_shape: tuple[int, ...] | None,
) -> bool:
    if slot is None:
        return True
    if target_shape is None:
        return False
    if isinstance(slot, FileTensor):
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
    if isinstance(slot, FileTensor):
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

    _adapter_cls: type[StructuredTensorAdapter[Any]]
    _state: StructuredHost[Any]
    _meta_tensor: torch.Tensor
    _layout_signature: tuple[object, ...]

    @staticmethod
    def __new__(
        cls: type[_ProjectedStructuredShard],
        adapter_cls: type[StructuredTensorAdapter[Any]],
        state: StructuredHost[Any],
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
        tensor._adapter_cls = adapter_cls
        tensor._state = state
        tensor._meta_tensor = meta_tensor
        tensor._layout_signature = layout_signature
        return tensor

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return the underlying host storage tensors or :class:`FileTensor` backing this shard."""
        return tuple(t for t in self._state.storage if t is not None)

    def __repr__(self, *, tensor_contents: object = None) -> str:
        del tensor_contents
        return (
            f"_ProjectedStructuredShard(adapter={self._adapter_cls.__name__}, "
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
                    target._adapter_cls,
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
        raise TypeError(
            f"expected _ProjectedStructuredShard, got {type(t).__name__}"
        )
    return t


class _ProjectedStructuredShardAdapter:
    """Internal adapter matched when inspecting a resting projected shard."""

    @staticmethod
    def matches(t: torch.Tensor) -> bool:
        return isinstance(t, _ProjectedStructuredShard)

    @staticmethod
    def tensor_id(t: torch.Tensor) -> tuple[object, ...]:
        shard = _require_projected_shard(t)
        return (
            "projected-structured",
            shard._adapter_cls._TAG,
            *(optional_tensor_id(s) for s in shard._state.storage),
            shard._layout_signature,
        )

    @staticmethod
    def layout_signature(t: torch.Tensor) -> tuple[object, ...]:
        return _require_projected_shard(t)._layout_signature

    @staticmethod
    def logical_shape(t: torch.Tensor) -> tuple[int, ...]:
        return tuple(_require_projected_shard(t).shape)

    @staticmethod
    def compute_dtype(t: torch.Tensor) -> torch.dtype:
        return _require_projected_shard(t).dtype

    @staticmethod
    def capture_host(t: torch.Tensor) -> NoReturn:
        _require_projected_shard(t)
        raise ValueError(
            "Resting projected quantized shards cannot be captured directly "
            "into host state; bind from the originating store or activate on CUDA."
        )

    @staticmethod
    def storage_tensors(state: object) -> NoReturn:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @staticmethod
    def cpu_param(state: object) -> NoReturn:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @staticmethod
    def alloc_gpu(state: object, device: torch.device) -> NoReturn:
        del state, device
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @staticmethod
    def gpu_param(host: object, gpu_state: object) -> NoReturn:
        del host, gpu_state
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @staticmethod
    def copy_to_gpu(
        src: object,
        dst: object,
        *,
        non_blocking: bool = False,
    ) -> NoReturn:
        del src, dst, non_blocking
        raise RuntimeError(
            "Resting projected quantized shards must be activated via their owning store."
        )

    @staticmethod
    def cache_bytes(state: object) -> int:
        del state
        raise RuntimeError(
            "Resting projected quantized shards do not expose direct host capture state."
        )

    @staticmethod
    def validate_permanent_update(target: object = None) -> NoReturn:
        del target
        raise ValueError(
            "Permanent updates to projected quantized shards are unsupported; "
            "use activation-time adapter merge instead."
        )

    @staticmethod
    def validate_lora_merge(
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        shard = _require_projected_shard(target)
        adapter = shard._adapter_cls()
        if not isinstance(adapter, LoRAMergeTensorAdapter):
            raise ValueError(
                f"{adapter_name(adapter)} does not support LoRA merge."
            )
        if isinstance(adapter, LoRAMergeValidationTensorAdapter):
            adapter.validate_lora_merge(
                shard._meta_tensor,
                rounding_seed=rounding_seed,
            )

    @staticmethod
    def merge_lora_(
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

    @staticmethod
    def validate_dense_merge(
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        shard = _require_projected_shard(target)
        adapter = shard._adapter_cls()
        if not isinstance(adapter, DenseMergeTensorAdapter):
            raise ValueError(
                f"{adapter_name(adapter)} does not support dense parameter merge."
            )
        if isinstance(adapter, DenseMergeValidationTensorAdapter):
            adapter.validate_dense_merge(
                shard._meta_tensor,
                rounding_seed=rounding_seed,
            )

    @staticmethod
    def merge_dense_(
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


@dataclass(slots=True, frozen=True)
class StructuredGpu:
    """GPU state for a structured tensor: device storage and optional active wrapper.

    When ``target`` is populated (as in :class:`PiperQuantizedAdapter`),
    :meth:`StructuredTensorAdapter.gpu_param` wraps it directly so pooled slots
    preserve their active target identity across heterogeneous transcoded or
    direct refills.
    """

    storage: tuple[torch.Tensor | None, ...]
    target: torch.Tensor | None = None


class StructuredTensorAdapter[MetaT](ABC):
    """Base adapter for structured (subclass-wrapped) weights.

    Implements the full
    :class:`~piper_offload.tensor_adapters.TensorAdapter` movement and
    identity contract in terms of per-format hooks. A concrete adapter
    sets :attr:`_TAG` and implements ``_is_tensor``, ``_require``,
    ``_extract``, ``_reconstruct``, and ``_compute_dtype`` (plus
    ``_validate_layout`` when extra checks differ from ``_require``); it
    opts into capabilities beyond inference movement by defining the
    relevant methods (``project_shard``, ``merge_lora_``, or
    ``merge_dense_``) itself or subclassing
    :class:`_KernelMergeStructuredAdapter`.

    ``_extract`` validates the wrapper once per call and returns a
    :class:`StructuredSnapshot` pairing each slot name with its physical
    tensor, reconstruction metadata, and identity metadata.
    """

    _TAG: ClassVar[str]

    # --- per-format hooks -------------------------------------------------

    @staticmethod
    @abstractmethod
    def _is_tensor(t: torch.Tensor) -> bool:
        """True if ``t`` is this format's tensor subclass (and a supported
        variant). Mirrors the per-format ``is_*_tensor`` predicate.
        """

    @classmethod
    def _validate_layout(cls, t: torch.Tensor) -> None:
        """Raise if ``t`` is missing the attributes or layout this adapter preserves."""
        cls._require(t)

    @staticmethod
    @abstractmethod
    def _require(t: torch.Tensor) -> Any:  # noqa: ANN401
        """Return ``t`` as the validated wrapper, or raise."""

    @staticmethod
    @abstractmethod
    def _extract(t: torch.Tensor) -> StructuredSnapshot[MetaT]:
        """Validate ``t`` and capture named storage, metadata, and identity in one pass."""

    @staticmethod
    @abstractmethod
    def _reconstruct(
        storage: tuple[torch.Tensor | None, ...], meta: MetaT
    ) -> torch.Tensor:
        """Rebuild the wrapper from storage + metadata snapshot."""

    @staticmethod
    @abstractmethod
    def _compute_dtype(t: Any) -> torch.dtype:  # noqa: ANN401
        """Logical matmul/output dtype read off the validated wrapper."""

    # --- shared mechanics -------------------------------------------------

    @classmethod
    def matches(cls, t: torch.Tensor) -> bool:
        if not cls._is_tensor(t):
            return False
        cls._validate_layout(t)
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
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        """Hashable layout metadata used by block-pool compatibility checks."""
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
    def capture_host(
        cls,
        t: torch.Tensor,
    ) -> StructuredHost[MetaT]:
        snap = cls._extract(t)
        # preserve_format (capture_host_tensor default): inner-tensor stride
        # ordering can encode a transposed quantized tensor.
        storage = tuple(
            capture_host_tensor(s) if s is not None else None
            for _, s in snap.named_storage
        )
        return StructuredHost(
            storage=storage,
            meta=snap.meta,
            logical_shape=tuple(snap.tensor.shape),
        )

    @classmethod
    def _meta_representation(cls, state: StructuredHost[MetaT]) -> torch.Tensor:
        """Build a 0-byte ``meta`` wrapper with canonical target buffer shapes."""
        slot_shapes = _resolve_target_shapes(state.storage, state.target_shapes)
        with torch.inference_mode(False):
            meta_storage = tuple(
                torch.empty(shape, dtype=s.dtype, device="meta")
                if s is not None and shape is not None
                else None
                for s, shape in zip(state.storage, slot_shapes, strict=True)
            )
            return cls._reconstruct(meta_storage, state.meta)

    @classmethod
    def _finalize_projected_shard(
        cls,
        storage: tuple[StructuredSlot | None, ...],
        meta: MetaT,
        logical_shape: tuple[int, ...],
        *,
        target_shapes: tuple[tuple[int, ...] | None, ...] | None = None,
    ) -> tuple[StructuredHost[MetaT], tuple[object, ...]]:
        """Build zero-copy projected host state and its canonical layout signature.

        Contiguous views matching their target buffer shapes stay native host
        wrappers on CPU (or resting ``meta`` when file-backed); non-contiguous
        or reshaped tile views populate ``target_shapes`` for contiguous
        device allocation.
        """
        resolved_shapes = _resolve_target_shapes(storage, target_shapes)
        canonical_host = all(
            _is_canonical_slot(s, shape)
            for s, shape in zip(storage, resolved_shapes, strict=True)
        )
        host = StructuredHost(
            storage=storage,
            meta=meta,
            logical_shape=logical_shape,
            target_shapes=None if canonical_host else resolved_shapes,
        )
        probe = (
            cls._reconstruct(cast(tuple[torch.Tensor | None, ...], storage), meta)
            if canonical_host and not _is_file_backed(host)
            else cls._meta_representation(host)
        )
        cls._validate_layout(probe)
        if tuple(probe.shape) != logical_shape:
            raise ValueError(
                f"{cls.__name__} projected logical shape {tuple(probe.shape)} "
                f"does not match target shard shape {logical_shape}."
            )
        return host, cls.layout_signature(probe)

    @classmethod
    def accepts_bind_target(
        cls,
        state: StructuredHost[MetaT],
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        return (
            is_plain_meta_placeholder(target, state.logical_shape)
            or (
                isinstance(target, _ProjectedStructuredShard)
                and target._adapter_cls is cls
                and target._layout_signature == layout_signature
            )
            or (not target.is_meta and matches_layout_signature(cls, layout_signature, target))
        )

    @staticmethod
    def storage_tensors(state: StructuredHost[MetaT]) -> tuple[HostSource, ...]:
        return tuple(tensor for tensor in state.storage if tensor is not None)

    @classmethod
    def cpu_param(cls, state: StructuredHost[MetaT]) -> nn.Parameter:
        if _is_file_backed(state):
            meta_tensor = cls._meta_representation(state)
            with torch.inference_mode(False):
                return nn.Parameter(
                    torch.empty(state.logical_shape, dtype=cls._compute_dtype(meta_tensor), device="meta"),
                    requires_grad=False,
                )
        if state.target_shapes is not None:
            meta_tensor = cls._meta_representation(state)
            return nn.Parameter(
                _ProjectedStructuredShard(
                    cls,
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
    def validation_representation(cls, state: StructuredHost[MetaT]) -> torch.Tensor:
        """Return a structured wrapper (on CPU or ``meta``) suitable for merge validation."""
        if _is_file_backed(state) or state.target_shapes is not None:
            return cls._meta_representation(state)
        return cls._reconstruct(cast(tuple[torch.Tensor | None, ...], state.storage), state.meta)

    @classmethod
    def materialize_cpu_param(
        cls,
        state: StructuredHost[MetaT],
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
    def alloc_gpu(
        cls, state: StructuredHost[MetaT], device: torch.device
    ) -> StructuredGpu:
        if state.target_shapes is not None:
            slot_shapes = _resolve_target_shapes(state.storage, state.target_shapes)
            return StructuredGpu(
                storage=tuple(
                    torch.empty(shape, dtype=s.dtype, device=device)
                    if s is not None and shape is not None
                    else None
                    for s, shape in zip(state.storage, slot_shapes, strict=True)
                )
            )
        return StructuredGpu(
            storage=tuple(
                None
                if s is None
                else (
                    empty_like_strided(s, device)
                    if isinstance(s, torch.Tensor)
                    else torch.empty(s.shape, dtype=s.dtype, device=device)
                )
                for s in state.storage
            )
        )

    @classmethod
    def gpu_param(
        cls,
        host: StructuredHost[MetaT],
        gpu_state: StructuredGpu,
    ) -> nn.Parameter:
        if gpu_state.target is not None:
            return nn.Parameter(gpu_state.target, requires_grad=False)
        return nn.Parameter(
            cls._reconstruct(gpu_state.storage, host.meta),
            requires_grad=False,
        )

    @classmethod
    def copy_to_gpu(
        cls,
        src: StructuredHost[MetaT],
        dst: StructuredGpu,
        *,
        non_blocking: bool = False,
    ) -> None:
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

    @classmethod
    def cache_bytes(cls, state: StructuredHost[MetaT]) -> int:
        return sum(s.nbytes for s in state.storage if s is not None)

    @classmethod
    def compute_dtype(cls, t: torch.Tensor) -> torch.dtype:
        # Validate once through the shared _require, then read the logical
        # dtype off the wrapper — same single-validation path as the other
        # hooks (subclasses implement _compute_dtype on the wrapper).
        return cls._compute_dtype(cls._require(t))

    @classmethod
    def logical_shape(cls, t: torch.Tensor) -> tuple[int, ...]:
        """Dense shape carried directly by every supported structured wrapper."""
        return tuple(cls._require(t).shape)


class _KernelMergeStructuredAdapter[MetaT](StructuredTensorAdapter[MetaT]):
    """Structured adapter delegating in-place LoRA and dense merges to the wrapper."""

    @staticmethod
    @abstractmethod
    def _require_matrix(t: torch.Tensor) -> Any:  # noqa: ANN401
        """Validate that ``t`` is an updatable 2-D matrix wrapper."""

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
        """Delegate a validated staged LoRA update to the target wrapper."""
        cls._require_matrix(target).addmm_(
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
        """Validate target layout before staging or merging a LoRA update."""
        del rounding_seed
        cls._require_matrix(target)

    @classmethod
    def validate_dense_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        """Validate target layout before staging or merging a dense update."""
        del rounding_seed
        cls._require_matrix(target)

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
        """Delegate a validated dense update to the target wrapper."""
        cls._require_matrix(target).add_(
            update,
            alpha=alpha,
            beta=beta,
            rounding_seed=rounding_seed,
        )
