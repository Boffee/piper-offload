"""Built-in tensor adapters: per-type host capture, GPU movement, and merge mechanics.

Piper Offload supports a closed set of tensor representations:

- Plain ``torch.Tensor`` (:class:`RegularAdapter`),
- ``piper_kernels.weights.QuantizedWeight`` subclasses
  (:class:`~piper_offload.piper_quantized_adapter.PiperQuantizedAdapter`), and
- ``torch.distributed.tensor.DTensor``
  (:class:`~piper_offload.dtensor_adapter.DTensorAdapter`) composing either.

All built-in adapters subclass :class:`TensorAdapter`, which defines the core
capture/transfer/wrap hooks plus sensible defaults for optional behaviors
(sharding, merging, activation validation, and active GPU target sizing).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Literal

import torch
from torch import nn

from .file_tensor import FileBackedTensor, narrow_file_tensor_contiguous
from .pin_manager import HostSource, transfer_

__all__ = [
    "RegularAdapter",
    "TensorAdapter",
    "adapter_name",
    "capture_host_tensor",
    "clone_host_state",
    "contiguous_strides",
    "empty_like_strided",
    "host_state_is_owned",
    "is_plain_meta_placeholder",
    "matches_layout_signature",
    "metadata_key",
    "optional_tensor_id",
    "tensor_layout",
    "transfer_",
    "view_host_state",
]

_host_capture_mode: ContextVar[Literal["transfer", "view", "copy"]] = ContextVar(
    "host_capture_mode",
    default="transfer",
)


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Return canonical row-major strides matching PyTorch ``torch.empty(shape).stride()``."""
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(shape[idx], 1)
    return tuple(strides)


def is_plain_meta_placeholder(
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


def matches_layout_signature(
    adapter: TensorAdapter[Any, Any] | type[TensorAdapter[Any, Any]],
    layout_signature: object,
    target: torch.Tensor,
) -> bool:
    """Return whether ``target`` matches ``adapter`` and its captured ``layout_signature``."""
    return adapter.matches(target) and adapter.layout_signature(target) == layout_signature


class TensorAdapter[HostStateT, GpuStateT](ABC):
    """Base contract for built-in stateless tensor adapters.

    Subclasses implement capture, movement, reconstruction, and sizing for one
    tensor representation, and override optional methods (bind acceptance,
    merging, DTensor sharding, CPU activation validation) where their behavior
    differs from the defaults.
    """

    @classmethod
    @abstractmethod
    def matches(cls, t: torch.Tensor) -> bool:
        """Whether this adapter handles ``t``."""

    @classmethod
    @abstractmethod
    def tensor_id(cls, t: torch.Tensor) -> tuple[object, ...]:
        """Hashable identity key distinguishing tied weights from independent ones."""

    @classmethod
    @abstractmethod
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        """Hashable layout key for VRAM pool slot compatibility and bind checks."""

    @classmethod
    @abstractmethod
    def capture_host(cls, t: torch.Tensor) -> HostStateT:
        """Capture ``t`` into immutable host-resident state."""

    @classmethod
    @abstractmethod
    def storage_tensors(cls, state: HostStateT) -> tuple[HostSource, ...]:
        """Enumerate host backing sources (CPU tensors and :class:`FileBackedTensor` handles)."""

    @classmethod
    @abstractmethod
    def cpu_param(cls, state: HostStateT) -> nn.Parameter:
        """Build a frozen resting :class:`nn.Parameter` wrapping ``state``."""

    @classmethod
    @abstractmethod
    def alloc_gpu(cls, state: HostStateT, device: torch.device) -> GpuStateT:
        """Allocate empty device storage on ``device`` matching ``state``."""

    @classmethod
    @abstractmethod
    def gpu_param(cls, host: HostStateT, gpu_state: GpuStateT) -> nn.Parameter:
        """Build a frozen active GPU :class:`nn.Parameter` wrapping ``gpu_state``."""

    @classmethod
    @abstractmethod
    def copy_to_gpu(
        cls,
        src: HostStateT,
        dst: GpuStateT,
        *,
        non_blocking: bool = False,
    ) -> None:
        """Copy or transcode host bytes from ``src`` into pre-allocated ``dst``."""

    @classmethod
    @abstractmethod
    def compute_dtype(cls, t: torch.Tensor) -> torch.dtype:
        """Logical compute dtype for operations using ``t``."""

    @classmethod
    @abstractmethod
    def cache_bytes(cls, state: HostStateT) -> int:
        """Logical host bytes reserved in :class:`ResourceCache`."""

    # --- optional behaviors with defaults --------------------------------

    @classmethod
    def logical_shape(cls, t: torch.Tensor) -> tuple[int, ...]:
        """Return the dense logical shape represented by ``t``."""
        return tuple(t.shape)

    @classmethod
    def gpu_target_bytes(cls, state: HostStateT) -> int:
        """Unique GPU target storage bytes allocated by :meth:`alloc_gpu`."""
        return cls.cache_bytes(state)

    @classmethod
    def target_layout_for_tensor(cls, t: torch.Tensor) -> tuple[object, object]:
        """Active GPU pool key ``(adapter_type, layout_signature)`` for ``t``."""
        return (cls, cls.layout_signature(t))

    @classmethod
    def accepts_bind_target(
        cls,
        state: HostStateT,
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        """Whether ``target`` is a compatible bind target for ``state``."""
        del state
        return matches_layout_signature(cls, layout_signature, target)

    @classmethod
    def validation_representation(cls, state: HostStateT) -> torch.Tensor:
        """Zero-I/O CPU or ``meta`` representation for preflight validation."""
        param = cls.cpu_param(state)
        return param.data if type(param) is nn.Parameter else param

    @classmethod
    def materialize_cpu_param(
        cls,
        state: HostStateT,
        *,
        clone: bool = False,
    ) -> nn.Parameter:
        """Materialize a CPU-resident :class:`nn.Parameter`, reading file backing if needed."""
        if not clone:
            return cls.cpu_param(state)
        param = cls.cpu_param(state)
        rep = param.data if type(param) is nn.Parameter else param
        return cls.cpu_param(clone_host_state(cls(), rep, state))

    @classmethod
    def validate_cpu_activation(cls, state: HostStateT) -> None:
        """Raise when ``state`` cannot execute on CPU."""
        del state

    @classmethod
    def validate_permanent_update(cls, target: object = None) -> None:
        """Raise when ``target`` cannot be updated permanently in place."""
        del target

    @classmethod
    def validate_broadcast_merge(cls, target: torch.Tensor) -> None:
        """Validate broadcast additive merge support for ``target``."""
        del target
        raise ValueError(
            f"{cls.__name__} does not support broadcast additive merges; "
            "updates must match the target's full logical shape."
        )

    @classmethod
    def validate_lora_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        """Validate LoRA merge support for ``target``."""
        del target, rounding_seed
        raise ValueError(f"{cls.__name__} does not support LoRA merge.")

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
        """Write ``beta * target + alpha * (b @ a)`` in place."""
        del target, b, a, alpha, beta, rounding_seed
        raise ValueError(f"{cls.__name__} does not support LoRA merge.")

    @classmethod
    def validate_dense_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        """Validate dense merge support for ``target``."""
        del target, rounding_seed
        raise ValueError(f"{cls.__name__} does not support dense parameter merge.")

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
        """Write ``beta * target + alpha * update`` in place."""
        del target, update, alpha, beta, rounding_seed
        raise ValueError(f"{cls.__name__} does not support dense parameter merge.")

    @classmethod
    def merge_local_shape_and_offsets(
        cls,
        target: torch.Tensor,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Return ``(local_shape, global_offsets)`` for sharded targets, or ``None``."""
        del target
        return None

    @classmethod
    def merge_rank0_local_shape_and_offsets(
        cls,
        target: torch.Tensor,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Return rank-0 reference locality for uneven sharded targets, or ``None``."""
        return cls.merge_local_shape_and_offsets(target)

    @classmethod
    def project_shard(
        cls,
        state: HostStateT,
        *,
        offsets: tuple[int, ...],
        local_shape: tuple[int, ...],
    ) -> tuple[HostStateT, tuple[object, ...]]:
        """Project a rank-local host shard from unsharded ``state``."""
        del state, offsets, local_shape
        raise NotImplementedError(
            f"{cls.__name__} does not support DTensor shard projection."
        )


def host_state_is_owned[HostStateT](
    adapter: TensorAdapter[HostStateT, Any],
    state: HostStateT,
) -> bool:
    """Whether every physical tensor of ``state`` lives in storage this process allocated."""
    return all(
        isinstance(tensor, torch.Tensor) and tensor.untyped_storage().resizable()
        for tensor in adapter.storage_tensors(state)
    )


def view_host_state[S](adapter: TensorAdapter[S, Any], tensor: torch.Tensor) -> S:
    """Request live physical CPU views via ``adapter.capture_host``."""
    with _host_capture_mode.set("view"):
        return adapter.capture_host(tensor)


def clone_host_state[S](adapter: TensorAdapter[S, Any], tensor: torch.Tensor, source: S) -> S:
    """Capture writable CPU storage disjoint from the source's physical tensors."""
    with _host_capture_mode.set("copy"):
        clone = adapter.capture_host(tensor)
    source_pointers = {
        t.untyped_storage().data_ptr()
        for t in adapter.storage_tensors(source)
        if isinstance(t, torch.Tensor) and t.numel()
    }
    for part in adapter.storage_tensors(clone):
        if not isinstance(part, torch.Tensor):
            raise ValueError(
                f"{adapter_name(adapter)} did not produce independent, owned CPU storage."
            )
        storage = part.untyped_storage()
        if not storage.resizable() or (part.numel() and storage.data_ptr() in source_pointers):
            raise ValueError(
                f"{adapter_name(adapter)} did not produce independent, owned CPU storage."
            )
    return clone


def capture_host_tensor(
    t: torch.Tensor,
    *,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    """Transfer ownership of compatible CPU storage or copy into host memory."""
    source = t.detach()
    mode = _host_capture_mode.get()
    if mode == "view":
        return source
    source_storage = (
        source.untyped_storage() if source.layout is torch.strided else None
    )
    owns_complete_storage = False
    if source_storage is not None:
        storage_span = 0 if source.numel() == 0 else 1 + sum(
            (size - 1) * stride
            for size, stride in zip(source.shape, source.stride(), strict=True)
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
        mode == "transfer"
        and source.device.type == "cpu"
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


def empty_like_strided(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Allocate an empty tensor on ``device`` mirroring ``t``'s shape, stride, and dtype."""
    return torch.empty_strided(
        tuple(t.shape),
        t.stride(),
        dtype=t.dtype,
        device=device,
    )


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


def tensor_layout(t: torch.Tensor | None) -> tuple[object, ...] | None:
    """Identity-free layout fragment for one (possibly absent) storage tensor."""
    if t is None:
        return None
    return (tuple(t.shape), t.dtype, t.stride())


def metadata_key(value: object | None) -> object | None:
    """Hashable key for opaque quant metadata (dataclasses, configs)."""
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__module__,
            type(value).__qualname__,
            _make_hashable(asdict(value)),
        )
    return repr(value)


def _make_hashable(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(
            (repr(k), _make_hashable(v))
            for k, v in sorted(value.items(), key=lambda item: repr(item[0]))
        )
    if isinstance(value, (tuple, list)):
        return tuple(_make_hashable(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted((_make_hashable(v) for v in value), key=repr))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


@dataclass(slots=True)
class _RegularHost:
    """CPU state for a regular tensor, possibly a projected noncontiguous view or :class:`FileBackedTensor`."""

    data: torch.Tensor | FileBackedTensor


@dataclass(slots=True)
class _RegularGpu:
    """GPU state for a regular tensor: one contiguous device buffer."""

    data: torch.Tensor


class RegularAdapter(TensorAdapter[_RegularHost, _RegularGpu]):
    """Adapter for plain ``torch.Tensor`` (no subclass machinery)."""

    @classmethod
    def matches(cls, t: torch.Tensor) -> bool:
        return type(t) is torch.Tensor or type(t) is nn.Parameter

    @classmethod
    def tensor_id(cls, t: torch.Tensor) -> tuple[object, ...]:
        return ("regular", *_physical_tensor_id(t))

    @classmethod
    def layout_signature(cls, t: torch.Tensor) -> tuple[object, ...]:
        return (tuple(t.shape), t.dtype, t.layout)

    @classmethod
    def accepts_bind_target(
        cls,
        state: _RegularHost,
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        del layout_signature
        return (
            cls.matches(target)
            and target.layout is torch.strided
            and tuple(target.shape) == tuple(state.data.shape)
        )

    @classmethod
    def capture_host(cls, t: torch.Tensor) -> _RegularHost:
        return _RegularHost(
            data=capture_host_tensor(
                t.data,
                memory_format=torch.contiguous_format,
            )
        )

    @staticmethod
    def capture_host_view(view: torch.Tensor) -> _RegularHost:
        """Wrap an existing host view without normalizing or copying it."""
        return _RegularHost(data=view.detach())

    @staticmethod
    def capture_file_tensor(ft: FileBackedTensor) -> _RegularHost:
        """Capture a strictly contiguous handle-free :class:`FileBackedTensor` without I/O."""
        if not isinstance(ft, FileBackedTensor):
            raise TypeError(f"Expected FileBackedTensor, got {type(ft).__name__}.")
        return _RegularHost(data=ft)

    @staticmethod
    def host_data(state: object) -> torch.Tensor | FileBackedTensor:
        """Expose the underlying host tensor or :class:`FileBackedTensor`."""
        if not isinstance(state, _RegularHost):
            raise TypeError(f"Expected _RegularHost, got {type(state).__name__}.")
        return state.data

    @staticmethod
    def layout_signature_from_host(state: _RegularHost) -> tuple[object, ...]:
        """Compute canonical ``layout_signature`` from host state without reading disk."""
        return (tuple(state.data.shape), state.data.dtype, torch.strided)

    @classmethod
    def validation_representation(cls, state: _RegularHost) -> torch.Tensor:
        if isinstance(state.data, torch.Tensor):
            return state.data
        with torch.inference_mode(False):
            return torch.empty(state.data.shape, dtype=state.data.dtype, device="meta")

    @classmethod
    def materialize_cpu_param(
        cls,
        state: _RegularHost,
        *,
        clone: bool = False,
    ) -> nn.Parameter:
        with torch.inference_mode(False):
            if isinstance(state.data, torch.Tensor):
                tensor = (
                    state.data.clone(memory_format=torch.contiguous_format)
                    if clone
                    else state.data
                )
            else:
                tensor = state.data.read_cpu()
                if clone:
                    tensor = tensor.clone(memory_format=torch.contiguous_format)
            return nn.Parameter(tensor, requires_grad=False)

    @classmethod
    def project_shard(
        cls,
        state: _RegularHost,
        *,
        offsets: tuple[int, ...],
        local_shape: tuple[int, ...],
    ) -> tuple[_RegularHost, tuple[object, ...]]:
        """Project a zero-copy host view for a contiguous ``DTensor`` shard."""
        source = state.data
        if isinstance(source, FileBackedTensor):
            projected = narrow_file_tensor_contiguous(
                source,
                offsets=offsets,
                local_shape=local_shape,
            )
            if projected is None:
                raise NotImplementedError(
                    "Non-contiguous FileBackedTensor shard projection is not yet supported; "
                    "use Replicate, Shard(0), or CPU tensor backing."
                )
            return (
                _RegularHost(data=projected),
                (tuple(projected.shape), projected.dtype, torch.strided),
            )
        if len(offsets) != source.ndim or len(local_shape) != source.ndim:
            raise ValueError(
                "Shard projection dimensions must match the source tensor: "
                f"source={tuple(source.shape)}, offsets={offsets}, local_shape={local_shape}."
            )
        local = source
        for dim, (offset, size) in enumerate(zip(offsets, local_shape, strict=True)):
            if offset < 0 or size < 0 or offset + size > local.shape[dim]:
                raise ValueError(
                    "Shard projection range exceeds source dimensions: "
                    f"source={tuple(source.shape)}, dim={dim}, offset={offset}, size={size}."
                )
            if offset != 0 or size != local.shape[dim]:
                local = local.narrow(dim, offset, size)
        return (
            cls.capture_host_view(local),
            cls.layout_signature(local),
        )

    @classmethod
    def storage_tensors(cls, state: _RegularHost) -> tuple[HostSource, ...]:
        return (state.data,)

    @classmethod
    def cpu_param(cls, state: _RegularHost) -> nn.Parameter:
        if isinstance(state.data, torch.Tensor):
            return nn.Parameter(state.data, requires_grad=False)
        with torch.inference_mode(False):
            return nn.Parameter(
                torch.empty(state.data.shape, dtype=state.data.dtype, device="meta"),
                requires_grad=False,
            )

    @classmethod
    def alloc_gpu(cls, state: _RegularHost, device: torch.device) -> _RegularGpu:
        if isinstance(state.data, torch.Tensor):
            return _RegularGpu(
                data=torch.empty_like(
                    state.data,
                    device=device,
                    memory_format=torch.contiguous_format,
                )
            )
        return _RegularGpu(
            data=torch.empty(state.data.shape, dtype=state.data.dtype, device=device)
        )

    @classmethod
    def gpu_param(cls, host: _RegularHost, gpu_state: _RegularGpu) -> nn.Parameter:
        del host
        return nn.Parameter(gpu_state.data, requires_grad=False)

    @classmethod
    def copy_to_gpu(
        cls,
        src: _RegularHost,
        dst: _RegularGpu,
        *,
        non_blocking: bool = False,
    ) -> None:
        transfer_(dst.data, src.data, non_blocking=non_blocking)

    @classmethod
    def compute_dtype(cls, t: torch.Tensor) -> torch.dtype:
        return t.dtype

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
        del rounding_seed
        if target.shape == (b.shape[0], a.shape[1]):
            target.addmm_(b, a, beta=beta, alpha=alpha)
        else:
            with torch.autocast(device_type=target.device.type, enabled=False):
                cls.merge_dense_(target, b @ a, alpha, beta=beta)

    @staticmethod
    def _reject_plain_float8(target: torch.Tensor, operation: str) -> None:
        if target.dtype.is_floating_point and torch.finfo(target.dtype).bits == 8:
            raise ValueError(
                f"{operation} do not support float8 targets with plain storage; "
                f"got {target.dtype}."
            )

    @classmethod
    def validate_broadcast_merge(cls, target: torch.Tensor) -> None:
        cls._reject_plain_float8(target, "Broadcast merges")

    @classmethod
    def validate_lora_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        del rounding_seed
        cls._reject_plain_float8(target, "LoRA merges")

    @classmethod
    def validate_dense_merge(
        cls,
        target: torch.Tensor,
        *,
        rounding_seed: int | None = None,
    ) -> None:
        del rounding_seed
        cls._reject_plain_float8(target, "Dense merges")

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
        del rounding_seed
        if beta == 1.0:
            target.add_(update, alpha=alpha)
        else:
            target.copy_(target.mul(beta).add_(update, alpha=alpha))

    @classmethod
    def cache_bytes(cls, state: _RegularHost) -> int:
        return state.data.nbytes


def adapter_name(adapter: TensorAdapter[Any, Any]) -> str:
    """Human-readable name for an adapter instance."""
    return type(adapter).__name__
