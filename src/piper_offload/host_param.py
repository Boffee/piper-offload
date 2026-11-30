"""Per-parameter CPU storage primitive.

Internal to the ``piper_offload`` subpackage. Shared by
:class:`ModelStore`, :class:`ModelOffloader`, and
:class:`ResidencyEngine`. Both callers reach this through
the same abstraction so the addition of new tensor types only requires writing
a new :class:`TensorAdapter`, not editing the consumers.

:class:`HostParam` pairs one frozen
:class:`nn.Parameter` with the adapter that handles its tensor type
plus the host state that adapter produced. Optional operations
such as in-place updates are exposed through adapter capability methods.
"""

from typing import Any, Self, cast

import torch
from torch import nn

from .checkpoint import GgufEntry
from .dtensor_adapter import DTensorAdapter
from .entries import QuantizedEntry, TrellisEntry
from .file_tensor import FileTensor
from .gguf_adapter import GgufAdapter
from .pin_manager import HostSource
from .piper_quantized_adapter import PiperQuantizedAdapter
from .tensor_adapter_registry import param_representation, select_adapter
from .tensor_adapters import (
    LogicalShapeTensorAdapter,
    MaterializeCpuTensorAdapter,
    RegularAdapter,
    TensorAdapter,
    ValidationRepresentationTensorAdapter,
    accepts_bind_target,
    clone_host_state,
)
from .tensor_adapters import (
    gpu_target_bytes as _adapter_gpu_target_bytes,
)
from .trellis_adapter import TrellisAdapter


class HostParam:
    """Host storage for one frozen parameter, with GPU-load helpers.

    Construction requires ``requires_grad=False``, picks an adapter via
    :func:`select_adapter` based on the parameter's tensor type, then takes
    ownership of compatible pageable CPU allocations or non-resizable views
    and normalizes other sources into CPU storage when required.
    Model-bound callers create their own
    deactivated-state :class:`nn.Parameter` wrappers with
    :meth:`make_cpu_param`.

    The lifecycle methods (:meth:`make_cpu_param`,
    :meth:`allocate_gpu_storage`, :meth:`make_gpu_param`,
    :meth:`copy_to_gpu`) all dispatch through the adapter. This primitive works
    with the opaque state returned by :meth:`allocate_gpu_storage`; model-bound
    callers should normally use :class:`~piper_offload.host_module.HostModuleStore`
    and :class:`~piper_offload.host_module.HostModuleInstance`, which wrap active
    storage in target objects.

    Low-peak host construction behavior: compatible complete CPU allocations
    and views into non-resizable storage are retained directly, preserving file
    mappings without a copy. For plain
    ``torch.Tensor`` parameters, construction immediately repoints the source
    ``Parameter.data`` at the captured backing.
    This promptly releases replaced GPU or incompatible CPU storage before the
    owning store finishes. It also means host construction is not rollback-safe
    after copying has started: if a later parameter fails to capture, recovery
    of the partially constructed store/model is unsupported. Drop those
    references and rebuild from a fresh model instance. Tensor subclasses skip
    this optimization because ``.data =`` can drop wrapper state.

    A frozen plain floating-point meta parameter retains its shape, dtype, and
    stride without host backing or a cache reservation. It remains meta unless an
    active parameter value allocates and fills active device storage.
    Low-rank factors cannot materialize it.
    """

    __slots__ = (
        "_compute_dtype",
        "_logical_shape",
        "_shape",
        "_target_layout",
        "adapter",
        "host_state",
    )

    def __init__(self, param: nn.Parameter) -> None:
        if param.requires_grad:
            raise ValueError(
                "Piper Offload is inference-only and requires frozen parameters "
                "(requires_grad=False)."
            )
        # Select the tensor that carries the parameter's representation.
        representation = param_representation(param)
        is_meta = representation.is_meta
        if is_meta:
            if type(representation) is not torch.Tensor:
                raise NotImplementedError(
                    "Meta parameters require a plain torch.Tensor representation; "
                    f"got {type(representation).__name__}."
                )
            if representation.layout is not torch.strided:
                raise ValueError(
                    "Meta parameters must use a strided layout; "
                    f"got {representation.layout}."
                )
            if not representation.is_floating_point():
                raise ValueError(
                    "Meta parameters must be floating-point; "
                    f"got {representation.dtype}."
                )
        adapter: TensorAdapter[Any, Any] = select_adapter(representation)
        # A meta tensor is the complete resting representation: it records
        # shape, dtype, and stride without owning physical host bytes.
        host_state = (
            representation.detach() if is_meta else adapter.capture_host(representation)
        )
        self._init_from_host_state(
            representation,
            adapter=adapter,
            host_state=host_state,
        )
        # Low-peak host construction optimization: release the original
        # source storage by repointing the source Parameter at the selected
        # host backing immediately. The assignment is an intentional
        # mutation of the caller's model before the owning store has finished
        # construction; see the class docstring for failure semantics.
        # Only safe for plain tensors; subclass wrappers (and Parameter
        # subclasses) can lose metadata or ignore .data assignment.
        if not is_meta and type(representation) is torch.Tensor:
            param.data = self.make_cpu_param().data

    @classmethod
    def project_dtensor(cls, source: HostParam, target: nn.Parameter) -> Self:
        """Project a full host source into a standard DTensor target layout.

        The target contributes only its global shape, mesh, placements, and
        rank-local layout. Its local storage is not retained. The physical
        source remains the captured host allocation, including any file
        mapping retained during capture.

        Projection supports ``Replicate`` and contiguous ``Shard(dim)``
        placements across CPU and CUDA/HIP meshes for plain tensors and
        supported non-``nn.Parameter``-subclass quantized tensors (and
        all-``Replicate`` or contiguous ``Shard(0)`` placements for
        handle-free :class:`FileTensor` and :class:`QuantizedEntry` sources).
        Where the format's layout permits, host backing stays a zero-copy view
        or alias of the full source allocation (or narrowed file slice) without
        allocating a rank-local copy; variable-width layouts (such as RAM
        variable-row ``ConvRotTrellisTensor`` under ``Shard(1)``) re-pack
        rank-local storage.
        """
        if source.is_meta:
            raise ValueError("DTensor projection source must own physical host storage.")
        if target.requires_grad:
            raise ValueError(
                "DTensor projection supports frozen inference parameters only (requires_grad=False)."
            )

        representation = param_representation(target)
        adapter = select_adapter(representation)
        if not isinstance(adapter, DTensorAdapter):
            raise TypeError(
                "DTensor projection target must use a standard torch DTensor "
                f"representation; got {type(representation).__name__}."
            )
        with torch.inference_mode(False):
            host_state = adapter.project_host(
                source.adapter,
                source.host_state,
                representation,
                source_shape=source.logical_shape,
                source_layout_signature=cast(
                    tuple[object, ...],
                    source.target_layout[1],
                ),
            )
        projected = cls.__new__(cls)
        projected._init_from_host_state(
            representation,
            adapter=adapter,
            host_state=host_state,
            target_layout=(
                type(adapter),
                adapter.layout_signature_from_host(host_state),
            ),
            compute_dtype=source.compute_dtype,
        )
        return projected

    @classmethod
    def _from_adapter_state(
        cls,
        representation: torch.Tensor,
        *,
        adapter: TensorAdapter[Any, Any],
        host_state: object,
        layout_signature: tuple[object, ...],
        compute_dtype: torch.dtype,
        logical_shape: tuple[int, ...] | None = None,
    ) -> Self:
        constructed = cls.__new__(cls)
        constructed._init_from_host_state(
            representation,
            adapter=adapter,
            host_state=host_state,
            target_layout=(type(adapter), layout_signature),
            compute_dtype=compute_dtype,
            logical_shape=logical_shape,
        )
        return constructed

    @classmethod
    def from_entry(
        cls,
        entry: torch.Tensor | FileTensor | QuantizedEntry | TrellisEntry | GgufEntry,
    ) -> Self:
        """Capture one raw tensor, :class:`FileTensor`, or quantized entry without disk I/O."""
        if isinstance(entry, FileTensor):
            r_adapter = RegularAdapter()
            host_state = r_adapter.capture_file_tensor(entry)
            with torch.inference_mode(False):
                rep = torch.empty(entry.shape, dtype=entry.dtype, device="meta")
            return cls._from_adapter_state(
                rep,
                adapter=r_adapter,
                host_state=host_state,
                layout_signature=r_adapter.layout_signature_from_host(host_state),
                compute_dtype=entry.dtype,
                logical_shape=entry.shape,
            )
        if isinstance(entry, QuantizedEntry):
            q_adapter = PiperQuantizedAdapter()
            host_state, sig, compute_dtype = q_adapter.capture_entry(entry)
            return cls._from_adapter_state(
                q_adapter.validation_representation(host_state),
                adapter=q_adapter,
                host_state=host_state,
                layout_signature=sig,
                compute_dtype=compute_dtype,
                logical_shape=entry.shape,
            )
        if isinstance(entry, TrellisEntry):
            t_adapter = TrellisAdapter()
            host_state, sig, compute_dtype = t_adapter.capture_entry(entry)
            with torch.inference_mode(False):
                rep = torch.empty(entry.shape, dtype=compute_dtype, device="meta")
            return cls._from_adapter_state(
                rep,
                adapter=t_adapter,
                host_state=host_state,
                layout_signature=sig,
                compute_dtype=compute_dtype,
                logical_shape=entry.shape,
            )
        if isinstance(entry, GgufEntry):
            g_adapter = GgufAdapter()
            host_state, sig, compute_dtype = g_adapter.capture_entry(entry)
            with torch.inference_mode(False):
                rep = torch.empty(entry.logical_shape, dtype=compute_dtype, device="meta")
            return cls._from_adapter_state(
                rep,
                adapter=g_adapter,
                host_state=host_state,
                layout_signature=sig,
                compute_dtype=compute_dtype,
                logical_shape=entry.logical_shape,
            )
        if isinstance(entry, torch.Tensor):
            if entry.requires_grad:
                raise ValueError(
                    "ModelStore/Adapter entries must be frozen (requires_grad=False)."
                )
            param = (
                cast(nn.Parameter, entry)
                if issubclass(type(entry), nn.Parameter)
                else nn.Parameter(entry, requires_grad=False)
            )
            return cls(param)
        raise TypeError(
            "Expected torch.Tensor, FileTensor, QuantizedEntry, TrellisEntry, or "
            f"GgufEntry; got {type(entry).__name__}."
        )

    def _init_from_host_state(
        self,
        representation: torch.Tensor,
        *,
        adapter: TensorAdapter[Any, Any],
        host_state: object,
        target_layout: tuple[object, object] | None = None,
        compute_dtype: torch.dtype | None = None,
        logical_shape: tuple[int, ...] | None = None,
    ) -> None:
        """Install representation metadata and an already-captured host state."""
        self._shape = torch.Size(representation.shape)
        self.adapter = adapter
        self.host_state = host_state
        if logical_shape is not None:
            self._logical_shape = logical_shape
        elif isinstance(adapter, LogicalShapeTensorAdapter):
            self._logical_shape = adapter.logical_shape(representation)
        else:
            self._logical_shape = tuple(representation.shape)
        self._target_layout = (
            self._target_layout_from_adapter(
                adapter,
                representation,
                unresolved_meta=self.is_meta,
            )
            if target_layout is None
            else target_layout
        )
        self._compute_dtype = (
            adapter.compute_dtype(representation)
            if compute_dtype is None
            else compute_dtype
        )

    @staticmethod
    def _target_layout_from_adapter(
        adapter: TensorAdapter[Any, Any],
        tensor: torch.Tensor,
        *,
        unresolved_meta: bool | None = None,
    ) -> tuple[object, object]:
        signature: object = adapter.layout_signature(tensor)
        if unresolved_meta is None:
            unresolved_meta = tensor.is_meta
        if unresolved_meta:
            # Physical regular tensors are normalized to contiguous backing,
            # but meta parameters retain their declared layout while resting.
            # Keep differing unresolved meta layouts out of the same
            # VRAM target pool. A ParameterValue load replaces
            # this signature with its physical source layout.
            signature = (
                "meta",
                signature,
                tensor.stride(),
                tensor.storage_offset(),
            )
        return (type(adapter), signature)

    @classmethod
    def target_layout_for(cls, param: nn.Parameter) -> tuple[object, object]:
        """Opaque target-compatibility layout for ``param``.

        Used by pre-capture validation paths that must fail before
        :class:`HostParam` mutates the source parameter. Callers should
        compare the returned value for equality only.
        """
        representation = param_representation(param)
        adapter = select_adapter(representation)
        return cls._target_layout_from_adapter(adapter, representation)

    def accepts_bind_target(self, param: nn.Parameter) -> bool:
        """Return whether ``param`` is a compatible bind target for this host store.

        Unrecognized or incompatible tensor types return ``False`` cleanly; malformed
        instances of an adapter's own tensor type (such as an unsupported transposed
        layout) may still raise during layout validation.
        """
        if param.requires_grad:
            return False
        representation = param_representation(param)
        if self.is_meta:
            host_representation = cast(torch.Tensor, self.host_state)
            return bool(
                type(representation) is torch.Tensor
                and representation.is_meta
                and representation.layout is torch.strided
                and tuple(representation.shape) == tuple(self.shape)
                and representation.dtype is host_representation.dtype
                and representation.stride() == host_representation.stride()
                and representation.storage_offset()
                == host_representation.storage_offset()
            )
        return accepts_bind_target(
            self.adapter,
            self.host_state,
            self._target_layout[1],
            representation,
        )

    @property
    def target_layout(self) -> tuple[object, object]:
        """Opaque target-compatibility layout for this host backing."""
        return self._target_layout

    @property
    def shape(self) -> torch.Size:
        """Shape of the source parameter representation at capture time."""
        return self._shape

    @property
    def logical_shape(self) -> tuple[int, ...]:
        """Dense logical shape represented by this host parameter."""
        return self._logical_shape

    @property
    def is_meta(self) -> bool:
        """Whether the resting parameter representation is meta."""
        return type(self.host_state) is torch.Tensor and self.host_state.is_meta

    @property
    def is_file_backed(self) -> bool:
        """Whether this parameter retains any handle-free file source."""
        return any(isinstance(part, FileTensor) for part in self.storage_tensors())

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Enumerate existing host sources without rebuilding wrappers.

        Returns plain tensors and handle-free :class:`FileTensor` sources,
        including tensor-valued metadata. Views and shared allocations are
        preserved; consumers own storage deduplication. Meta parameters have no
        physical backing and return an empty tuple. An adapter may resolve
        small file-backed metadata to a validated CPU snapshot on first call
        (see :meth:`TensorAdapter.storage_tensors`), so this method and
        :attr:`is_file_backed` can read that field once and raise its
        validation error.
        """
        if self.is_meta:
            return ()
        return self.adapter.storage_tensors(self.host_state)

    def validation_representation(self) -> torch.Tensor:
        """Return a zero-I/O representation (CPU or ``meta``) for preflight checks."""
        if self.is_meta:
            return cast(torch.Tensor, self.host_state)
        if isinstance(self.adapter, ValidationRepresentationTensorAdapter):
            with torch.inference_mode(False):
                return self.adapter.validation_representation(self.host_state)
        return param_representation(self.make_cpu_param())

    def materialize_cpu_param(self, *, clone: bool = False) -> nn.Parameter:
        """Return a CPU-resident :class:`nn.Parameter`, reading file backing on demand."""
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be materialized without an active "
                "parameter value."
            )
        if isinstance(self.adapter, MaterializeCpuTensorAdapter):
            with torch.inference_mode(False):
                return self.adapter.materialize_cpu_param(self.host_state, clone=clone)
        return self.clone_cpu_param() if clone else self.make_cpu_param()

    def make_cpu_param(self) -> nn.Parameter:
        """Build the frozen resting :class:`nn.Parameter` wrapper for this host state.

        RAM-backed states wrap their shared CPU storage zero-copy; file-backed
        and meta states return a lightweight resting ``meta`` wrapper. Each
        model binding owns its own wrapper object.
        """
        if self.is_meta:
            return nn.Parameter(
                cast(torch.Tensor, self.host_state),
                requires_grad=False,
            )
        with torch.inference_mode(False):
            return self.adapter.cpu_param(self.host_state)

    def allocate_gpu_storage(self, device: torch.device) -> object:
        """Allocate empty GPU storage mirroring this host parameter's layout.

        Returns an opaque adapter-specific handle; pass it back to
        :meth:`make_gpu_param` and :meth:`copy_to_gpu`.
        """
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be materialized without an active parameter value."
            )
        with torch.inference_mode(False):
            return self.adapter.alloc_gpu(self.host_state, device)

    def make_gpu_param(self, gpu_state: object) -> nn.Parameter:
        """Build the frozen GPU-side :class:`nn.Parameter` for this host parameter.

        The adapter receives the paired host state to reconstruct
        structured tensor wrappers.
        """
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be materialized without an active parameter value."
            )
        with torch.inference_mode(False):
            return self.adapter.gpu_param(self.host_state, gpu_state)

    def copy_to_gpu(self, gpu_state: object, *, non_blocking: bool = False) -> None:
        """Bulk DMA host bytes into pre-allocated GPU storage."""
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be materialized without an active parameter value."
            )
        self.adapter.copy_to_gpu(self.host_state, gpu_state, non_blocking=non_blocking)

    def materialize(
        self,
        device: torch.device,
        *,
        non_blocking: bool = False,
    ) -> nn.Parameter:
        """Build and populate a one-shot representation on ``device``.

        Unlike calling ``.to(device)`` on :meth:`make_cpu_param`, this runs
        the complete adapter lifecycle. That distinction matters for outer
        tensor wrappers such as ``DTensor``: the local shard must move and the
        wrapper must then be rebuilt on its original device mesh.

        RAM-backed CPU materialization returns a zero-copy wrapper over host
        storage; file-backed CPU materialization reads host backing into a
        session-owned CPU wrapper via :meth:`materialize_cpu_param`. CUDA
        materialization returns a parameter wrapping fresh adapter storage.
        """
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be materialized without an "
                "active parameter value."
            )
        if device.type == "cpu":
            return self.materialize_cpu_param()
        if device.type != "cuda":
            raise ValueError(
                "HostParam materialization supports CPU and CUDA devices; "
                f"got {device}."
            )

        state = self.allocate_gpu_storage(device)
        param = self.make_gpu_param(state)
        self.copy_to_gpu(state, non_blocking=non_blocking)
        return param

    def clone_cpu_param(self) -> nn.Parameter:
        """Return an independent CPU clone of this representation.

        Unlike CPU :meth:`materialize`, this never aliases the immutable host
        backing. It is used when a parameter value becomes permanent model
        state and may subsequently be mutated by strength scaling.
        """
        if self.is_meta:
            raise RuntimeError(
                "A meta parameter cannot be cloned without an active "
                "parameter value."
            )
        if self.is_file_backed:
            return self.materialize_cpu_param(clone=True)
        with torch.inference_mode(False):
            representation = param_representation(self.make_cpu_param())
            cloned_state = clone_host_state(self.adapter, representation, self.host_state)
            return self.adapter.cpu_param(cloned_state)

    @property
    def compute_dtype(self) -> torch.dtype:
        """Logical compute dtype reported by this host parameter's adapter."""
        return self._compute_dtype

    @property
    def cache_bytes(self) -> int:
        """Logical host bytes reported by this parameter's adapter."""
        if self.is_meta:
            return 0
        return self.adapter.cache_bytes(self.host_state)

    @property
    def gpu_target_bytes(self) -> int:
        """Unique GPU target storage bytes allocated by :meth:`allocate_gpu_storage`."""
        if self.is_meta:
            return 0
        return _adapter_gpu_target_bytes(self.adapter, self.host_state)
