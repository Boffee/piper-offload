"""Host-backed additive updates for existing model parameters."""

import math
from dataclasses import dataclass
from typing import Self

import torch
from torch import nn

from .file_tensor import FileTensor
from .host_param import HostParam
from .lora import LoRAFactor
from .tensor_adapter_registry import param_representation
from .tensor_adapters import RegularAdapter, adapter_name

__all__ = [
    "ParameterDelta",
    "ScaledParameterDelta",
]


def _validate_dense_tensor(source: torch.Tensor) -> None:
    if type(source) is not torch.Tensor:
        raise ValueError(f"Dense parameter deltas must be plain torch.Tensor values; got {type(source).__name__}.")
    if source.requires_grad:
        raise ValueError(
            "Dense parameter deltas are inference-only and must be frozen (requires_grad=False)."
        )
    if source.is_meta:
        raise ValueError("Dense parameter deltas must own physical values, not meta storage.")
    if source.layout is not torch.strided:
        raise ValueError(f"Dense parameter deltas must have strided layout; got {source.layout}.")
    if not source.is_floating_point():
        raise ValueError(f"Dense parameter deltas must be floating-point; got {source.dtype}.")


def _validate_dense_entry(source: object, *, dtype: torch.dtype | None) -> None:
    """Validate one dense delta entry (plain tensor or :class:`FileTensor`) without disk I/O."""
    if isinstance(source, FileTensor):
        if not source.dtype.is_floating_point:
            raise ValueError(f"Dense parameter deltas must be floating-point; got {source.dtype}.")
        if dtype is not None and source.dtype is not dtype:
            raise ValueError(
                f"Cannot cast FileTensor dense delta from {source.dtype} to {dtype} "
                "without reading file data."
            )
        return
    if isinstance(source, torch.Tensor):
        _validate_dense_tensor(source)
        return
    raise TypeError(
        "Dense parameter deltas must be plain torch.Tensor or FileTensor; "
        f"got {type(source).__name__}."
    )


def _capture_dense_tensor(
    source: torch.Tensor,
    *,
    dtype: torch.dtype | None,
) -> HostParam:
    tensor = source if dtype is None or source.dtype is dtype else source.to(dtype=dtype)
    return HostParam(
        nn.Parameter(tensor, requires_grad=False),
    )


@dataclass(slots=True, frozen=True)
class ParameterDelta:
    """One reusable additive update for an exact model parameter.

    ``lora`` stores an optional low-rank contribution and ``dense`` an
    optional full-rank contribution. At least one representation must be
    present. Strength is deliberately extrinsic: binding this resource to an
    activation produces
    ``strength * (lora.scaling * lora.B @ lora.A + dense)`` without mutating or
    copying its host backing. Only the factors carry an intrinsic scaling; a
    dense contribution has no magnitude of its own. Tensor payload numerical validity is
    the caller's responsibility.

    Each contribution must broadcast to the existing target's logical shape
    using PyTorch rules, without expanding the target. Broadcasting requires
    the target tensor adapter's explicit support; complete parameter values
    have a separate exact-shape contract.
    """

    lora: LoRAFactor | None = None
    dense: HostParam | None = None

    def __post_init__(self) -> None:
        if self.lora is None and self.dense is None:
            raise ValueError("ParameterDelta requires a LoRA factor, a dense delta, or both.")
        if self.lora is not None and not isinstance(self.lora, LoRAFactor):
            raise ValueError(f"ParameterDelta lora must be a LoRAFactor; got {type(self.lora).__name__}.")
        if self.dense is not None:
            if not isinstance(self.dense, HostParam):
                raise ValueError(f"ParameterDelta dense must be a HostParam; got {type(self.dense).__name__}.")
            if self.dense.is_meta:
                raise ValueError("Dense parameter deltas must own physical values, not meta storage.")
            if self.dense.is_file_backed:
                if not isinstance(self.dense.adapter, RegularAdapter):
                    raise ValueError(
                        "Dense parameter deltas must be plain torch.Tensor or RegularAdapter FileTensor values; "
                        f"got {adapter_name(self.dense.adapter)}."
                    )
            elif not isinstance(self.dense.adapter, RegularAdapter):
                rep = param_representation(self.dense.make_cpu_param())
                _validate_dense_tensor(rep)
                if rep.device.type != "cpu":
                    raise ValueError(
                        f"Dense parameter deltas must reside on CPU; got {rep.device}."
                    )
            if not self.dense.compute_dtype.is_floating_point:
                raise ValueError(
                    f"Dense parameter deltas must be floating-point; got {self.dense.compute_dtype}."
                )

    @classmethod
    def from_entries(
        cls,
        *,
        a: torch.Tensor | FileTensor | None = None,
        b: torch.Tensor | FileTensor | None = None,
        dense: torch.Tensor | FileTensor | None = None,
        dtype: torch.dtype | None = None,
        lora_alpha: float | None = None,
    ) -> Self:
        """Validate and capture an optional LoRA pair and/or dense delta without disk I/O.

        ``lora_alpha`` belongs to the factors alone; a delta with no factors has
        no use for it. ``dtype`` casts in-memory tensors, while ``FileTensor``
        inputs must already match ``dtype`` because casting cannot happen
        without reading file payloads.
        """
        if (a is None) != (b is None):
            raise ValueError("ParameterDelta requires both LoRA A and LoRA B when either factor is provided.")
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Parameter delta dtype must be floating-point; got {dtype}.")
        if dense is not None:
            _validate_dense_entry(dense, dtype=dtype)
        lora = (
            None
            if a is None or b is None
            else LoRAFactor.from_entries(
                a,
                b,
                dtype=dtype,
                alpha=lora_alpha,
            )
        )
        if dense is None:
            dense_backing = None
        elif isinstance(dense, FileTensor):
            dense_backing = HostParam.from_entry(dense)
        else:
            dense_backing = _capture_dense_tensor(dense, dtype=dtype)
        return cls(lora=lora, dense=dense_backing)

    @classmethod
    def from_tensors(
        cls,
        *,
        a: torch.Tensor | None = None,
        b: torch.Tensor | None = None,
        dense: torch.Tensor | None = None,
        dtype: torch.dtype | None = None,
        lora_alpha: float | None = None,
    ) -> Self:
        """Validate and capture an optional LoRA pair, its ``alpha``, and a dense contribution.

        ``lora_alpha`` belongs to the factors alone; a delta with no factors has
        no use for it.
        """
        if (a is None) != (b is None):
            raise ValueError("ParameterDelta requires both LoRA A and LoRA B when either factor is provided.")
        if a is not None and not isinstance(a, torch.Tensor):
            raise ValueError(f"LoRA A must be a torch.Tensor; got {type(a).__name__}.")
        if b is not None and not isinstance(b, torch.Tensor):
            raise ValueError(f"LoRA B must be a torch.Tensor; got {type(b).__name__}.")
        if dense is not None and not isinstance(dense, torch.Tensor):
            raise ValueError(
                f"Dense parameter deltas must be plain torch.Tensor values; got {type(dense).__name__}."
            )
        return cls.from_entries(
            a=a,
            b=b,
            dense=dense,
            dtype=dtype,
            lora_alpha=lora_alpha,
        )

    @property
    def cache_bytes(self) -> int:
        """Host-backing bytes held by every representation of this delta."""
        lora_bytes = 0 if self.lora is None else self.lora.cache_bytes
        dense_bytes = 0 if self.dense is None else self.dense.cache_bytes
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
