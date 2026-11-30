"""Host-backed LoRA data and parameter merging.

The general mixed adapter resource lives in :mod:`piper_offload.adapter`;
this module owns the complete low-rank update family beneath it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import torch
from torch import nn

from ._host_weights import (
    HostWeight,
    capture_host_tensor,
    is_meta_weight,
    merge_lora_,
    param_representation,
    tensor_compute_dtype,
    tensor_logical_shape,
    validate_broadcast_merge,
    validate_lora_merge,
    validation_representation,
)
from ._host_weights import (
    compute_dtype as weight_compute_dtype,
)
from ._host_weights import (
    logical_shape as weight_logical_shape,
)
from .file_tensor import FileBackedTensor
from .pin_manager import HostSource, transfer_
from .seeding import derive_seed

type _FactorSource = torch.Tensor | FileBackedTensor

__all__ = [
    "LoRAFactor",
    "ScaledLoRAFactor",
]


def _validate_factor_source(
    name: str,
    source: object,
    *,
    dtype: torch.dtype | None = None,
    require_cpu: bool = False,
) -> _FactorSource:
    """Validate one LoRA A/B entry (plain tensor or :class:`FileBackedTensor`) without disk I/O."""
    if isinstance(source, FileBackedTensor):
        if not source.dtype.is_floating_point:
            raise ValueError(
                f"LoRA factors must be floating-point; got {name}.dtype={source.dtype}."
            )
        if dtype is not None and source.dtype is not dtype:
            raise ValueError(
                f"Cannot cast FileBackedTensor {name} from {source.dtype} to {dtype} "
                "without reading file data."
            )
        return source
    if isinstance(source, torch.Tensor):
        if type(source) is not torch.Tensor:
            raise ValueError(
                f"{name} must be a plain torch.Tensor; got {type(source).__name__}."
            )
        if source.requires_grad:
            raise ValueError(f"{name} must be frozen (requires_grad=False).")
        if source.is_meta:
            raise ValueError(f"{name} must own physical values, not meta storage.")
        if require_cpu and source.device.type != "cpu":
            raise ValueError(f"{name} must reside on CPU; got {source.device}.")
        if require_cpu and source.is_pinned():
            raise ValueError(
                f"{name} must use pageable CPU storage, not pinned memory; "
                "use LoRAFactor.from_tensors() to copy into pageable host storage."
            )
        if source.layout is not torch.strided:
            raise ValueError(f"{name} must have strided layout; got {source.layout}.")
        if require_cpu and not source.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous; "
                "use LoRAFactor.from_tensors() to capture a contiguous host copy."
            )
        if not source.is_floating_point():
            raise ValueError(
                f"LoRA factors must be floating-point; got {name}.dtype={source.dtype}."
            )
        return source
    raise TypeError(
        f"{name} must be a plain torch.Tensor or FileBackedTensor; got {type(source).__name__}."
    )


def _validate_factor_pair(
    a: object,
    b: object,
    *,
    dtype: torch.dtype | None = None,
    require_cpu: bool = False,
) -> tuple[_FactorSource, _FactorSource]:
    """Validate one A/B entry pair and its shared rank without disk I/O."""
    a_source = _validate_factor_source("LoRA A", a, dtype=dtype, require_cpu=require_cpu)
    b_source = _validate_factor_source("LoRA B", b, dtype=dtype, require_cpu=require_cpu)
    shape_a = tuple(a_source.shape)
    shape_b = tuple(b_source.shape)
    if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
        raise ValueError(
            f"LoRA factor shape mismatch: A.shape={shape_a}, "
            f"B.shape={shape_b}. Expected A=(rank, in_dim), "
            "B=(out_dim, rank) with A.shape[0] == B.shape[1]."
        )
    return a_source, b_source


def _validate_factor_scaling(scaling: float) -> None:
    if isinstance(scaling, bool) or not math.isfinite(scaling):
        raise ValueError(f"LoRA scaling must be finite; got {scaling}.")


def _capture_plain_source(
    source: _FactorSource,
    *,
    dtype: torch.dtype | None,
) -> _FactorSource:
    """Capture a validated plain tensor or :class:`FileBackedTensor` additive-update entry."""
    if isinstance(source, FileBackedTensor):
        return source
    tensor = source if dtype is None or source.dtype is dtype else source.to(dtype=dtype)
    return capture_host_tensor(tensor, memory_format=torch.contiguous_format)


@dataclass(slots=True, frozen=True)
class LoRAFactor:
    """A LoRA's host-backed tensors for one target weight.

    ``a`` is the ``(rank, in_dim)`` down-projection and ``b`` the
    ``(out_dim, rank)`` up-projection, each held directly as a frozen CPU
    ``torch.Tensor`` or handle-free :class:`FileBackedTensor`.
    :meth:`from_tensors` validates and captures the pair. Direct construction
    enforces the same invariants.
    """

    a: _FactorSource
    b: _FactorSource
    scaling: float = 1.0

    def __post_init__(self) -> None:
        """Keep direct construction subject to the same data invariants without disk I/O."""
        _validate_factor_scaling(self.scaling)
        for name, src in (("LoRA A", self.a), ("LoRA B", self.b)):
            if not isinstance(src, (torch.Tensor, FileBackedTensor)):
                raise ValueError(
                    f"{name} must be a torch.Tensor or FileBackedTensor; got {type(src).__name__}."
                )
        _validate_factor_pair(self.a, self.b, require_cpu=True)

    @classmethod
    def from_tensors(
        cls,
        a: torch.Tensor | FileBackedTensor,
        b: torch.Tensor | FileBackedTensor,
        *,
        dtype: torch.dtype | None = None,
        alpha: float | None = None,
    ) -> Self:
        """Capture dense RAM or file-backed factors with intrinsic scaling of ``alpha / rank`` when supplied."""
        for name, source in (("LoRA A", a), ("LoRA B", b)):
            if not isinstance(source, (torch.Tensor, FileBackedTensor)):
                raise ValueError(
                    f"{name} must be a torch.Tensor or FileBackedTensor; got {type(source).__name__}."
                )
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"LoRA dtype must be floating-point; got {dtype}.")
        if alpha is not None:
            _validate_factor_scaling(alpha)
        a, b = _validate_factor_pair(a, b, dtype=dtype)
        rank = int(a.shape[0])
        if alpha is not None and rank == 0:
            raise ValueError("A rank-0 LoRA factor has no rank for its alpha to scale.")
        return cls(
            _capture_plain_source(a, dtype=dtype),
            _capture_plain_source(b, dtype=dtype),
            1.0 if alpha is None else alpha / rank,
        )

    @property
    def cache_bytes(self) -> int:
        """Host-backing bytes held by this target's adapter tensors."""
        return self.a.nbytes + self.b.nbytes

    def scaled(self, strength: float) -> ScaledLoRAFactor:
        """Bind this pair to ``strength``, composing it with the factor's intrinsic scaling."""
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite; got {strength}.")
        return ScaledLoRAFactor(self, strength * self.scaling)


@dataclass(slots=True, frozen=True)
class ScaledLoRAFactor:
    """Host-backed LoRA tensors bound to an application ``strength``."""

    factor: LoRAFactor
    coefficient: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.coefficient):
            raise ValueError(f"LoRA coefficient must be finite; got {self.coefficient}.")

    @classmethod
    def from_tensors(
        cls,
        a: torch.Tensor | FileBackedTensor,
        b: torch.Tensor | FileBackedTensor,
        strength: float,
    ) -> Self:
        """Capture unbound adapter tensors and bind them to ``strength``."""
        return cls(LoRAFactor.from_tensors(a, b), strength)

    @property
    def a(self) -> _FactorSource:
        return self.factor.a

    @property
    def b(self) -> _FactorSource:
        return self.factor.b

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.b.shape[0])

    @property
    def produced_shape(self) -> tuple[int, int]:
        """Shape of ``b @ a`` before any target-side broadcasting."""
        return (int(self.b.shape[0]), int(self.a.shape[1]))


def _copy_host_to_gpu(dst: torch.Tensor, src: _FactorSource) -> None:
    if isinstance(src, torch.Tensor) or tuple(dst.shape) == src.shape:
        transfer_(dst, src, non_blocking=True)
        return
    staged = torch.empty(src.shape, dtype=dst.dtype, device=dst.device)
    transfer_(staged, src, non_blocking=True)
    dst.copy_(staged)


def _stage(
    tensor: _FactorSource,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """A contiguous ``dtype`` copy of a host source on ``device``, read from its pinned copy if any."""
    staged = torch.empty(tensor.shape, dtype=dtype, device=device)
    transfer_(staged, tensor, non_blocking=True)
    return staged


def _pack_weight_factors(
    data: torch.Tensor,
    factors: Sequence[ScaledLoRAFactor],
    *,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack LoRAs at their common matrix shape, without repeating stacked heads."""
    rows, cols = torch.broadcast_shapes(*(factor.produced_shape for factor in factors))
    total_rank = sum(factor.rank for factor in factors)
    a_packed = torch.empty((total_rank, cols), device=data.device, dtype=compute_dtype)
    b_packed = torch.empty((rows, total_rank), device=data.device, dtype=compute_dtype)

    rank_offset = 0
    for factor in factors:
        next_offset = rank_offset + factor.rank
        a_slice = a_packed[rank_offset:next_offset]
        b_slice = b_packed[:, rank_offset:next_offset]
        _copy_host_to_gpu(a_slice, factor.a)
        _copy_host_to_gpu(b_slice, factor.b)
        if factor.coefficient != 1.0:
            a_slice.mul_(factor.coefficient)
        rank_offset = next_offset

    return a_packed, b_packed


class LoRATransform:
    """Apply low-rank factors to one weight."""

    __slots__ = (
        "_beta",
        "_compute_dtype",
        "_factors",
        "_merge_index",
        "_stochastic_rounding",
        "_target_key",
    )

    def __init__(
        self,
        factors: Sequence[ScaledLoRAFactor],
        *,
        beta: float = 1.0,
        stochastic_rounding: bool = False,
        target_key: str = "",
    ) -> None:
        if not factors:
            raise ValueError("LoRATransform requires a factor")
        if not math.isfinite(beta):
            raise ValueError(f"LoRA base coefficient must be finite; got {beta}.")
        if stochastic_rounding and not target_key:
            raise ValueError("Stochastic LoRATransform requires a non-empty target_key.")
        self._factors = tuple(factors)
        self._beta = beta
        self._stochastic_rounding = stochastic_rounding
        self._target_key = target_key
        self._merge_index = 0
        self._compute_dtype: torch.dtype | None = None

    def _rounding_seed(self) -> int | None:
        if not self._stochastic_rounding:
            return None
        return derive_seed(self._target_key, self._merge_index)

    def validate_parameter(self, param: nn.Parameter) -> None:
        """Validate ``param`` and prepare subsequent applications."""
        self._compute_dtype = None
        representation = param_representation(param)
        if representation.is_meta:
            raise ValueError(
                "Meta parameters can be populated only by parameter values; low-rank A/B factors are unsupported."
            )
        try:
            logical_shape = tensor_logical_shape(representation)
        except NotImplementedError as exc:
            raise ValueError(
                f"Tensor type {type(representation).__name__} is unsupported. "
                "Merge requires a supported tensor representation with LoRA merge support."
            ) from exc
        self._compute_dtype = self._validate_target(
            representation,
            logical_shape=logical_shape,
            compute_dtype=tensor_compute_dtype(representation),
        )

    def validate_host_param(self, host: HostWeight) -> None:
        """Validate bound host weight state without reading file backing."""
        self._compute_dtype = None
        if is_meta_weight(host):
            raise ValueError(
                "Meta parameters can be populated only by parameter values; low-rank A/B factors are unsupported."
            )
        self._compute_dtype = self._validate_target(
            validation_representation(host),
            logical_shape=weight_logical_shape(host),
            compute_dtype=weight_compute_dtype(host),
        )

    def _validate_target(
        self,
        representation: torch.Tensor,
        *,
        logical_shape: tuple[int, ...],
        compute_dtype: torch.dtype,
    ) -> torch.dtype:
        if not compute_dtype.is_floating_point:
            raise ValueError(f"LoRA merge requires a floating-point compute dtype, got {compute_dtype}.")
        _validate_factor_shapes(self._factors, logical_shape)
        if any(factor.produced_shape != logical_shape for factor in self._factors):
            validate_broadcast_merge(representation)
        validate_lora_merge(representation)
        return compute_dtype

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Apply this transform to a previously validated weight target."""
        compute_dtype = self._compute_dtype
        if compute_dtype is None:
            raise RuntimeError("LoRA weight target must be validated before application.")
        data = param_representation(param)
        b, a, alpha = self._stage_single_or_packed_update(
            data,
            self._factors,
            compute_dtype=compute_dtype,
        )
        merge_lora_(
            data,
            b,
            a,
            alpha,
            beta=self._beta,
            rounding_seed=self._rounding_seed(),
        )
        self._merge_index += 1

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return the host sources used to stage all factors."""
        return tuple(src for factor in self._factors for src in (factor.a, factor.b))

    @staticmethod
    def _stage_single_or_packed_update(
        data: torch.Tensor,
        factors: Sequence[ScaledLoRAFactor],
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        if len(factors) == 1:
            factor = factors[0]
            return (
                _stage(factor.b, device=data.device, dtype=compute_dtype),
                _stage(factor.a, device=data.device, dtype=compute_dtype),
                factor.coefficient,
            )

        a, b = _pack_weight_factors(
            data,
            factors,
            compute_dtype=compute_dtype,
        )
        return b, a, 1.0


def _validate_factor_shapes(
    factors: Sequence[ScaledLoRAFactor],
    target_shape: tuple[int, ...],
) -> None:
    for factor in factors:
        if torch.broadcast_shapes(factor.produced_shape, target_shape) != target_shape:
            raise ValueError(
                "LoRA update would expand the target: "
                f"B@A produces {factor.produced_shape}, target shape is {target_shape}."
            )
