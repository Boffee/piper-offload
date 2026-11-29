"""Physical replacement values for frozen meta parameters."""

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from .checkpoint import GgufEntry
from .entries import QuantizedEntry, TrellisEntry
from .file_tensor import FileTensor
from .gguf_adapter import _convrot_group_size
from .gguf_parameter import GGUF_COMPUTE_DTYPE
from .host_param import HostParam
from .tensor_adapter_registry import param_representation, select_adapter
from .tensor_adapters import (
    RegularAdapter,
    TensorAdapter,
)

__all__ = [
    "ParameterValue",
    "ScaledParameterValue",
]


def _select_value_adapter(
    source: torch.Tensor,
) -> TensorAdapter[Any, Any]:
    """Return the adapter after validating representation-level invariants."""
    if source.is_meta:
        raise ValueError("Parameter values must own physical values, not meta storage.")
    try:
        adapter = select_adapter(source)
    except NotImplementedError as exc:
        raise ValueError(
            f"Parameter value tensor type {type(source).__name__} has no "
            "registered tensor adapter."
        ) from exc
    if isinstance(adapter, RegularAdapter) and source.layout is not torch.strided:
        raise ValueError(
            f"Parameter values must have strided layout; got {source.layout}."
        )
    compute_dtype = adapter.compute_dtype(source)
    if not compute_dtype.is_floating_point:
        raise ValueError(
            "Parameter values must have a floating-point compute dtype; "
            f"got {compute_dtype}."
        )
    return adapter


def _validate_value_entry(
    source: object,
    *,
    dtype: torch.dtype | None,
) -> None:
    """Validate one tensor, :class:`FileTensor`, or structured parameter value entry."""
    if dtype is not None and not dtype.is_floating_point:
        raise ValueError(
            f"Parameter values must have a floating-point compute dtype; got {dtype}."
        )
    if isinstance(source, torch.Tensor):
        if source.requires_grad:
            raise ValueError(
                "Parameter values are inference-only and must be frozen (requires_grad=False)."
            )
        representation = param_representation(source)
        adapter = _select_value_adapter(representation)
        adapter.layout_signature(representation)
        compute_dtype = adapter.compute_dtype(representation)
        if not isinstance(adapter, RegularAdapter) and dtype is not None and dtype is not compute_dtype:
            raise ValueError(
                "A structured parameter value is already encoded for "
                f"compute dtype {compute_dtype}; dtype={dtype} would discard "
                "its representation. Prequantize the value with the desired "
                "logical dtype instead."
            )
        return
    if isinstance(source, FileTensor):
        compute_dtype = source.dtype
        is_file_tensor = True
    elif isinstance(source, (QuantizedEntry, TrellisEntry)):
        compute_dtype = source.dtype
        is_file_tensor = False
    elif isinstance(source, GgufEntry):
        if len(source.logical_shape) != 2:
            raise ValueError(
                "GGUF ConvRot sources must represent a matrix, got logical shape "
                f"{source.logical_shape}"
            )
        _convrot_group_size(source.logical_shape[1])
        compute_dtype = GGUF_COMPUTE_DTYPE
        is_file_tensor = False
    else:
        raise TypeError(
            "Parameter values must be torch.Tensor, FileTensor, or structured "
            f"entries; got {type(source).__name__}."
        )
    if not compute_dtype.is_floating_point:
        raise ValueError(
            "Parameter values must have a floating-point compute dtype; "
            f"got {compute_dtype}."
        )
    if dtype is not None and dtype is not compute_dtype:
        if is_file_tensor:
            raise ValueError(
                f"Cannot cast FileTensor parameter value from {compute_dtype} "
                f"to {dtype} without reading file data."
            )
        raise ValueError(
            "A structured parameter value is already encoded for "
            f"compute dtype {compute_dtype}; dtype={dtype} would discard "
            "its representation. Prequantize the value with the desired "
            "logical dtype instead."
        )


@dataclass(slots=True, frozen=True)
class ParameterValue:
    """One authoritative physical replacement for an exact parameter name.

    The backing defines active dtype, layout, quantization metadata, and
    copied bytes. Adapter strength does not scale a complete value unless
    ``scale_with_strength=True`` is explicitly requested. Payload numerical
    validity is the caller's responsibility; values are not scanned for NaN
    or infinity.
    """

    backing: HostParam
    scale_with_strength: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.backing, HostParam):
            raise ValueError(
                "ParameterValue backing must be a HostParam; "
                f"got {type(self.backing).__name__}."
            )
        if self.backing.is_meta:
            raise ValueError("Parameter values must own physical values, not meta storage.")
        if not self.backing.compute_dtype.is_floating_point:
            raise ValueError(
                "Parameter values must have a floating-point compute dtype; "
                f"got {self.backing.compute_dtype}."
            )

    @classmethod
    def from_entry(
        cls,
        source: torch.Tensor | FileTensor | QuantizedEntry | TrellisEntry | GgufEntry,
        *,
        dtype: torch.dtype | None = None,
        scale_with_strength: bool = False,
    ) -> ParameterValue:
        """Validate and capture one replacement entry without reading file payloads."""
        if isinstance(source, torch.Tensor):
            return cls.from_tensor(
                source,
                dtype=dtype,
                scale_with_strength=scale_with_strength,
            )
        _validate_value_entry(source, dtype=dtype)
        backing = HostParam.from_entry(source)
        return cls(backing, scale_with_strength=scale_with_strength)

    @classmethod
    def from_tensor(
        cls,
        source: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        scale_with_strength: bool = False,
    ) -> ParameterValue:
        """Validate and capture one physical replacement representation."""
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(
                f"Parameter values must have a floating-point compute dtype; got {dtype}."
            )
        if not isinstance(source, torch.Tensor):
            raise ValueError(
                "Parameter values must be tensor representations; "
                f"got {type(source).__name__}."
            )
        if source.requires_grad:
            raise ValueError(
                "Parameter values are inference-only and must be frozen (requires_grad=False)."
            )
        # Inspect only the source representation and dtype policy here. The
        # final captured representation is validated once by
        # ``ParameterValue.__post_init__``.
        representation = param_representation(source)
        adapter = _select_value_adapter(representation)
        compute_dtype = adapter.compute_dtype(representation)
        if isinstance(adapter, RegularAdapter):
            tensor = (
                representation
                if dtype is None or representation.dtype is dtype
                else representation.to(dtype=dtype)
            )
            # Wrap in a fresh Parameter so HostParam.__init__'s low-peak
            # ``param.data`` repointing never mutates a caller-supplied
            # plain nn.Parameter while still transferring compatible CPU
            # storage zero-copy.
            parameter = nn.Parameter(tensor.detach(), requires_grad=False)
        else:
            if dtype is not None and dtype is not compute_dtype:
                raise ValueError(
                    "A structured parameter value is already encoded for "
                    f"compute dtype {compute_dtype}; dtype={dtype} would discard "
                    "its representation. Prequantize the value with the desired "
                    "logical dtype instead."
                )
            parameter = (
                cast(nn.Parameter, source)
                if type(source) is not nn.Parameter and issubclass(type(source), nn.Parameter)
                else nn.Parameter(representation, requires_grad=False)
            )
        return cls(
            HostParam(parameter),
            scale_with_strength=scale_with_strength,
        )

    @property
    def cache_bytes(self) -> int:
        return self.backing.cache_bytes

    def scaled(self, strength: float) -> ScaledParameterValue:
        return ScaledParameterValue(self, strength)


@dataclass(slots=True, frozen=True)
class ScaledParameterValue:
    """A parameter value bound to one activation's adapter strength."""

    value: ParameterValue
    strength: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength):
            raise ValueError(
                f"Parameter value strength must be finite; got {self.strength}."
            )

    @property
    def effective_strength(self) -> float:
        """Strength applied to the complete value after policy resolution."""
        return self.strength if self.value.scale_with_strength else 1.0
