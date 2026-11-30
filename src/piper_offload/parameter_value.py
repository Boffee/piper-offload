"""Physical replacement values for frozen meta parameters."""

import math
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._host_weights import (
    HostWeight,
    StateDictValue,
    capture_host_value,
    is_host_weight,
    is_meta_weight,
    param_representation,
    quantized_value_compute_dtype,
    weight_cache_bytes,
)
from ._host_weights import (
    compute_dtype as weight_compute_dtype,
)
from .file_tensor import FileBackedTensor
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor

__all__ = [
    "ParameterValue",
    "ScaledParameterValue",
]


def _reject_structured_recast(compute_dtype: torch.dtype, dtype: torch.dtype | None) -> None:
    if dtype is not None and dtype is not compute_dtype:
        raise ValueError(
            "A structured parameter value is already encoded for "
            f"compute dtype {compute_dtype}; dtype={dtype} would discard "
            "its representation. Prequantize the value with the desired "
            "logical dtype instead."
        )


def _validate_value_dtype(dtype: torch.dtype | None) -> None:
    if dtype is not None and not dtype.is_floating_point:
        raise ValueError(
            f"Parameter values must have a floating-point compute dtype; got {dtype}."
        )


def _validate_value_tensor(
    source: torch.Tensor,
    *,
    dtype: torch.dtype | None,
) -> tuple[torch.Tensor, bool]:
    """Validate one tensor value and return ``(representation, is_plain)``."""
    if source.requires_grad:
        raise ValueError(
            "Parameter values are inference-only and must be frozen (requires_grad=False)."
        )
    representation = param_representation(source)
    if representation.is_meta:
        raise ValueError("Parameter values must own physical values, not meta storage.")
    is_plain = type(representation) is torch.Tensor
    if is_plain:
        if representation.layout is not torch.strided:
            raise ValueError(f"Parameter values must have strided layout; got {representation.layout}.")
        compute_dtype = representation.dtype
    elif isinstance(representation, QuantizedWeight):
        compute_dtype = quantized_value_compute_dtype(representation)
    else:
        raise ValueError(
            f"Parameter value tensor type {type(representation).__name__} is unsupported."
        )
    if not compute_dtype.is_floating_point:
        raise ValueError(
            f"Parameter values must have a floating-point compute dtype; got {compute_dtype}."
        )
    if not is_plain:
        _reject_structured_recast(compute_dtype, dtype)
    return representation, is_plain


def _validate_value_source(
    source: object,
    *,
    dtype: torch.dtype | None,
) -> None:
    """Validate one tensor, :class:`FileBackedTensor`, or :class:`QuantizedCheckpointTensor` entry."""
    _validate_value_dtype(dtype)
    if isinstance(source, torch.Tensor):
        _validate_value_tensor(source, dtype=dtype)
        return
    if isinstance(source, (FileBackedTensor, QuantizedCheckpointTensor)):
        compute_dtype = source.dtype
    else:
        raise TypeError(
            "Parameter values must be torch.Tensor, FileBackedTensor, or QuantizedCheckpointTensor; "
            f"got {type(source).__name__}."
        )
    if not compute_dtype.is_floating_point:
        raise ValueError(
            f"Parameter values must have a floating-point compute dtype; got {compute_dtype}."
        )
    if isinstance(source, FileBackedTensor) and dtype is not None and dtype is not compute_dtype:
        raise ValueError(
            f"Cannot cast FileBackedTensor parameter value from {compute_dtype} "
            f"to {dtype} without reading file data."
        )
    _reject_structured_recast(compute_dtype, dtype)


@dataclass(slots=True, frozen=True)
class ParameterValue:
    """One authoritative physical replacement for an exact parameter name.

    ``backing`` holds the captured host weight (frozen CPU ``torch.Tensor``,
    :class:`FileBackedTensor`, or :class:`QuantizedCheckpointTensor`). Adapter
    strength does not scale a complete value unless ``scale_with_strength=True``
    is explicitly requested.
    """

    backing: HostWeight
    scale_with_strength: bool = False

    def __post_init__(self) -> None:
        if not is_host_weight(self.backing):
            raise ValueError(
                "ParameterValue backing must be a valid host weight; "
                f"got {type(self.backing).__name__}."
            )
        if is_meta_weight(self.backing):
            raise ValueError("Parameter values must own physical values, not meta storage.")
        if isinstance(self.backing, torch.Tensor):
            if type(self.backing) is not torch.Tensor:
                raise ValueError(
                    "Direct ParameterValue tensor backing must be a captured plain CPU torch.Tensor; "
                    "use ParameterValue.from_tensor() for quantized weights."
                )
            if self.backing.requires_grad:
                raise ValueError("Parameter values must be frozen (requires_grad=False).")
            if self.backing.device.type != "cpu":
                raise ValueError(
                    f"ParameterValue tensor backing must reside on CPU; got {self.backing.device}."
                )
            if self.backing.is_pinned():
                raise ValueError(
                    "ParameterValue tensor backing must use pageable CPU storage, not pinned memory; "
                    "use ParameterValue.from_tensor() to copy into pageable host storage."
                )
            if self.backing.layout is not torch.strided:
                raise ValueError(
                    f"Parameter values must have strided layout; got {self.backing.layout}."
                )
            if not self.backing.is_contiguous():
                raise ValueError(
                    "ParameterValue tensor backing must be contiguous; "
                    "use ParameterValue.from_tensor() to capture a contiguous host copy."
                )
        elif isinstance(self.backing, QuantizedCheckpointTensor) and any(
            isinstance(slot, torch.Tensor) and slot.is_pinned()
            for slot in self.backing.storage.values()
        ):
            raise ValueError(
                "ParameterValue quantized backing must use pageable CPU storage, not pinned memory; "
                "use ParameterValue.from_tensor() to copy into pageable host storage."
            )
        dtype = weight_compute_dtype(self.backing)
        if not dtype.is_floating_point:
            raise ValueError(
                f"Parameter values must have a floating-point compute dtype; got {dtype}."
            )

    @classmethod
    def from_tensor(
        cls,
        source: StateDictValue,
        *,
        dtype: torch.dtype | None = None,
        scale_with_strength: bool = False,
    ) -> ParameterValue:
        """Capture a replacement tensor or checkpoint descriptor without reading file payloads.

        ``dtype`` casts plain PyTorch tensors. File-backed and structured values
        must already use the requested compute dtype.
        """
        if isinstance(source, (FileBackedTensor, QuantizedCheckpointTensor)):
            _validate_value_source(source, dtype=dtype)
            return cls(capture_host_value(source), scale_with_strength=scale_with_strength)
        _validate_value_dtype(dtype)
        if not isinstance(source, torch.Tensor):
            raise ValueError(
                f"Parameter values must be tensor representations; got {type(source).__name__}."
            )
        representation, is_plain = _validate_value_tensor(source, dtype=dtype)
        if is_plain and dtype is not None and representation.dtype is not dtype:
            captured = capture_host_value(representation.to(dtype=dtype))
        else:
            captured = capture_host_value(source)
        return cls(captured, scale_with_strength=scale_with_strength)

    @property
    def cache_bytes(self) -> int:
        return weight_cache_bytes(self.backing)

    def scaled(self, strength: float) -> ScaledParameterValue:
        return ScaledParameterValue(self, strength)


@dataclass(slots=True, frozen=True)
class ScaledParameterValue:
    """A parameter value bound to one activation's adapter strength."""

    value: ParameterValue
    strength: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength):
            raise ValueError(f"Parameter value strength must be finite; got {self.strength}.")

    @property
    def effective_strength(self) -> float:
        """Strength applied to the complete value after policy resolution."""
        return self.strength if self.value.scale_with_strength else 1.0
