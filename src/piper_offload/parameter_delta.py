"""Host-backed additive updates for existing model parameters."""

import math
from dataclasses import dataclass
from typing import Self

import torch

from .file_tensor import FileBackedTensor
from .lora import LoRAFactor, _capture_plain_source

__all__ = [
    "ParameterDelta",
    "ScaledParameterDelta",
]


def _validate_dense_tensor(source: torch.Tensor, *, require_cpu: bool = False) -> None:
    if type(source) is not torch.Tensor:
        raise ValueError(
            f"Dense parameter deltas must be plain torch.Tensor values; got {type(source).__name__}."
        )
    if source.requires_grad:
        raise ValueError(
            "Dense parameter deltas are inference-only and must be frozen (requires_grad=False)."
        )
    if source.is_meta:
        raise ValueError("Dense parameter deltas must own physical values, not meta storage.")
    if require_cpu and source.device.type != "cpu":
        raise ValueError(f"Dense parameter deltas must reside on CPU; got {source.device}.")
    if require_cpu and source.is_pinned():
        raise ValueError(
            "Dense parameter deltas must use pageable CPU storage, not pinned memory; "
            "use ParameterDelta.from_tensors() to copy into pageable host storage."
        )
    if source.layout is not torch.strided:
        raise ValueError(f"Dense parameter deltas must have strided layout; got {source.layout}.")
    if require_cpu and not source.is_contiguous():
        raise ValueError(
            "Dense parameter deltas must be contiguous; "
            "use ParameterDelta.from_tensors() to capture a contiguous host copy."
        )
    if not source.is_floating_point():
        raise ValueError(f"Dense parameter deltas must be floating-point; got {source.dtype}.")


def _validate_dense_source(
    source: object,
    *,
    dtype: torch.dtype | None = None,
    require_cpu: bool = False,
) -> torch.Tensor | FileBackedTensor:
    """Validate one dense delta entry (plain tensor or :class:`FileBackedTensor`) without disk I/O."""
    if isinstance(source, FileBackedTensor):
        if not source.dtype.is_floating_point:
            raise ValueError(f"Dense parameter deltas must be floating-point; got {source.dtype}.")
        if dtype is not None and source.dtype is not dtype:
            raise ValueError(
                f"Cannot cast FileBackedTensor dense delta from {source.dtype} to {dtype} "
                "without reading file data."
            )
        return source
    if isinstance(source, torch.Tensor):
        _validate_dense_tensor(source, require_cpu=require_cpu)
        return source
    raise TypeError(
        "Dense parameter deltas must be plain torch.Tensor or FileBackedTensor; "
        f"got {type(source).__name__}."
    )


@dataclass(slots=True, frozen=True)
class ParameterDelta:
    """One reusable additive update for an exact model parameter.

    ``lora`` stores an optional low-rank contribution and ``dense`` an
    optional full-rank contribution (a frozen CPU ``torch.Tensor`` or
    handle-free :class:`FileBackedTensor`). At least one representation must be
    present. Strength is deliberately extrinsic: binding this resource to an
    activation produces
    ``strength * (lora.scaling * lora.B @ lora.A + dense)`` without mutating or
    copying its host backing.
    """

    lora: LoRAFactor | None = None
    dense: torch.Tensor | FileBackedTensor | None = None

    def __post_init__(self) -> None:
        if self.lora is None and self.dense is None:
            raise ValueError("ParameterDelta requires a LoRA factor, a dense delta, or both.")
        if self.lora is not None and not isinstance(self.lora, LoRAFactor):
            raise ValueError(f"ParameterDelta lora must be a LoRAFactor; got {type(self.lora).__name__}.")
        if self.dense is not None:
            if not isinstance(self.dense, (torch.Tensor, FileBackedTensor)):
                raise ValueError(
                    "ParameterDelta dense must be a torch.Tensor or FileBackedTensor; "
                    f"got {type(self.dense).__name__}."
                )
            _validate_dense_source(self.dense, require_cpu=True)

    @classmethod
    def from_tensors(
        cls,
        *,
        a: torch.Tensor | FileBackedTensor | None = None,
        b: torch.Tensor | FileBackedTensor | None = None,
        dense: torch.Tensor | FileBackedTensor | None = None,
        dtype: torch.dtype | None = None,
        lora_alpha: float | None = None,
    ) -> Self:
        """Validate and capture an optional LoRA pair and/or dense delta without disk I/O."""
        if (a is None) != (b is None):
            raise ValueError("ParameterDelta requires both LoRA A and LoRA B when either factor is provided.")
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Parameter delta dtype must be floating-point; got {dtype}.")
        if dense is not None:
            if not isinstance(dense, (torch.Tensor, FileBackedTensor)):
                raise ValueError(
                    "Dense parameter deltas must be plain torch.Tensor or FileBackedTensor; "
                    f"got {type(dense).__name__}."
                )
            dense = _validate_dense_source(dense, dtype=dtype)
        lora = (
            None
            if a is None or b is None
            else LoRAFactor.from_tensors(a, b, dtype=dtype, alpha=lora_alpha)
        )
        dense_backing = None if dense is None else _capture_plain_source(dense, dtype=dtype)
        return cls(lora=lora, dense=dense_backing)

    @property
    def cache_bytes(self) -> int:
        """Host-backing bytes held by every representation of this delta."""
        lora_bytes = 0 if self.lora is None else self.lora.cache_bytes
        dense_bytes = 0 if self.dense is None else self.dense.nbytes
        return lora_bytes + dense_bytes

    def scaled(self, strength: float) -> ScaledParameterDelta:
        """Associate this reusable update with one application strength."""
        return ScaledParameterDelta(self, strength)


@dataclass(slots=True, frozen=True)
class ScaledParameterDelta:
    """A parameter delta bound to an extrinsic application strength."""

    delta: ParameterDelta
    strength: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength):
            raise ValueError(f"Parameter delta strength must be finite; got {self.strength}.")
