"""Host-backed LoRA data and parameter merging.

The general mixed adapter resource lives in :mod:`piper_offload.adapter`;
this module owns the complete low-rank update family beneath it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import torch
from torch import nn

from .file_tensor import FileSlice, FileTensor, narrow_file_tensor_contiguous
from .host_param import HostParam
from .pin_manager import HostSource
from .seeding import derive_seed
from .tensor_adapter_registry import param_representation, select_adapter
from .tensor_adapters import (
    BroadcastMergeTensorAdapter,
    LoRAMergeTensorAdapter,
    LoRAMergeValidationTensorAdapter,
    MergeLocalityTensorAdapter,
    RegularAdapter,
    adapter_name,
    transfer_,
    validate_broadcast_merge,
)

type _FactorSource = torch.Tensor | FileTensor

__all__ = [
    "LoRAFactor",
    "ScaledLoRAFactor",
]


def _validate_factor_entry(
    name: str,
    source: object,
    *,
    dtype: torch.dtype | None,
) -> _FactorSource:
    """Validate one LoRA A/B entry (plain tensor or :class:`FileTensor`) without disk I/O."""
    if isinstance(source, FileTensor):
        if not source.dtype.is_floating_point:
            raise ValueError(
                f"LoRA factors must be floating-point; got {name}.dtype={source.dtype}."
            )
        if dtype is not None and source.dtype is not dtype:
            raise ValueError(
                f"Cannot cast FileTensor {name} from {source.dtype} to {dtype} "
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
        if source.layout is not torch.strided:
            raise ValueError(f"{name} must have strided layout; got {source.layout}.")
        if not source.is_floating_point():
            raise ValueError(
                f"LoRA factors must be floating-point; got {name}.dtype={source.dtype}."
            )
        return source
    raise TypeError(
        f"{name} must be a plain torch.Tensor or FileTensor; got {type(source).__name__}."
    )


def _validate_factor_pair(
    a: object,
    b: object,
    *,
    dtype: torch.dtype | None,
) -> tuple[_FactorSource, _FactorSource]:
    """Validate one A/B entry pair and its shared rank without disk I/O."""
    a_source = _validate_factor_entry("LoRA A", a, dtype=dtype)
    b_source = _validate_factor_entry("LoRA B", b, dtype=dtype)
    shape_a = tuple(a_source.shape)
    shape_b = tuple(b_source.shape)
    if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
        raise ValueError(
            f"LoRA factor shape mismatch: A.shape={shape_a}, "
            f"B.shape={shape_b}. Expected A=(rank, in_dim), "
            "B=(out_dim, rank) with A.shape[0] == B.shape[1]."
        )
    return a_source, b_source


def _validate_factor_hosts(a: HostParam, b: HostParam) -> None:
    """Validate captured :class:`HostParam` factor pair invariants without disk I/O."""
    for name, host in (("LoRA A", a), ("LoRA B", b)):
        if not isinstance(host, HostParam):
            raise ValueError(f"{name} must be a HostParam; got {type(host).__name__}.")
        if host.is_meta:
            raise ValueError(f"{name} must own physical values, not meta storage.")
        if host.is_file_backed:
            if not isinstance(host.adapter, RegularAdapter):
                raise ValueError(
                    f"{name} must be a plain torch.Tensor or RegularAdapter FileTensor; "
                    f"got {adapter_name(host.adapter)}."
                )
        elif not isinstance(host.adapter, RegularAdapter):
            rep = param_representation(host.make_cpu_param())
            if type(rep) is not torch.Tensor or rep.device.type != "cpu":
                raise ValueError(
                    f"{name} must be a plain torch.Tensor; "
                    f"got {type(rep).__name__} on {rep.device}."
                )
            if rep.layout is not torch.strided:
                raise ValueError(f"{name} must have strided layout; got {rep.layout}.")
    if not a.compute_dtype.is_floating_point or not b.compute_dtype.is_floating_point:
        raise ValueError(
            f"LoRA factors must be floating-point; got A.dtype={a.compute_dtype}, "
            f"B.dtype={b.compute_dtype}."
        )
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(
            f"LoRA factor shape mismatch: A.shape={tuple(a.shape)}, "
            f"B.shape={tuple(b.shape)}. Expected A=(rank, in_dim), "
            "B=(out_dim, rank) with A.shape[0] == B.shape[1]."
        )


def _plain_host_source(host: HostParam) -> _FactorSource:
    """Return the underlying plain CPU tensor or :class:`FileTensor`."""
    if isinstance(host.adapter, RegularAdapter):
        return RegularAdapter.host_data(host.host_state)
    if host.is_file_backed:
        raise TypeError(
            f"Expected RegularAdapter host backing; got {adapter_name(host.adapter)}."
        )
    source = param_representation(host.make_cpu_param())
    if type(source) is not torch.Tensor or source.device.type != "cpu":
        raise TypeError(
            f"Expected plain CPU torch.Tensor host backing; "
            f"got {type(source).__name__} on {source.device}."
        )
    return source


def _validate_factor_scaling(scaling: float) -> None:
    if isinstance(scaling, bool) or not math.isfinite(scaling):
        raise ValueError(f"LoRA scaling must be finite; got {scaling}.")


def _capture_plain_entry(
    source: _FactorSource,
    *,
    dtype: torch.dtype | None,
) -> HostParam:
    """Capture a validated plain tensor or :class:`FileTensor` additive-update entry.

    ``dtype`` casts an in-memory tensor; a ``FileTensor`` is captured
    handle-free and must already match it.
    """
    if isinstance(source, FileTensor):
        return HostParam.from_entry(source)
    tensor = source if dtype is None or source.dtype is dtype else source.to(dtype=dtype)
    return HostParam(nn.Parameter(tensor, requires_grad=False))


@dataclass(slots=True, frozen=True)
class LoRAFactor:
    """A LoRA's host-backed tensors for one target weight.

    ``a`` is the ``(rank, in_dim)`` down-projection and ``b`` the
    ``(out_dim, rank)`` up-projection, each held as a :class:`HostParam`.
    :meth:`from_tensors` and :meth:`from_entries` validate the stored pair
    before capture; direct construction enforces the same invariant. The match
    against a concrete target shape is checked separately, where the target is
    known.

    Merge targets accept a product that broadcasts to their logical shape
    when their tensor adapter supports it.

    Two scalars meet here and they are not the same thing. ``scale`` is
    *intrinsic*: the checkpoint's own ``alpha / rank`` magnitude, a property of
    these tensors. Strength is *extrinsic*, supplied when the adapter is bound
    to a target. Carrying ``scale`` here rather than folding it into the
    tensors keeps a disk-backed :class:`~piper_offload.FileTensor` factor
    handle-free and streamable through :class:`PinManager`; folding is host
    arithmetic that would eagerly materialize the weights into RAM.

    :meth:`scaled` binds the extrinsic strength without discarding the host
    representation, so the merge path can stage factors onto the target device.
    """

    a: HostParam
    b: HostParam
    scaling: float = 1.0

    def __post_init__(self) -> None:
        """Keep direct construction subject to the same data invariants without disk I/O."""
        _validate_factor_scaling(self.scaling)
        _validate_factor_hosts(self.a, self.b)

    @classmethod
    def from_entries(
        cls,
        a: torch.Tensor | FileTensor,
        b: torch.Tensor | FileTensor,
        *,
        dtype: torch.dtype | None = None,
        alpha: float | None = None,
    ) -> Self:
        """Validate and capture one factor pair from tensors or :class:`FileTensor`s."""
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"LoRA dtype must be floating-point; got {dtype}.")
        if alpha is not None:
            _validate_factor_scaling(alpha)
        a, b = _validate_factor_pair(a, b, dtype=dtype)
        rank = int(a.shape[0])
        if alpha is not None and rank == 0:
            raise ValueError("A rank-0 LoRA factor has no rank for its alpha to scale.")
        return cls(
            _capture_plain_entry(a, dtype=dtype),
            _capture_plain_entry(b, dtype=dtype),
            1.0 if alpha is None else alpha / rank,
        )

    @classmethod
    def from_tensors(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        alpha: float | None = None,
    ) -> Self:
        """Validate and capture one factor pair, dividing ``alpha`` by the rank it just validated."""
        for name, tensor in (("LoRA A", a), ("LoRA B", b)):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}.")
        return cls.from_entries(a, b, dtype=dtype, alpha=alpha)

    @property
    def cache_bytes(self) -> int:
        """Host-backing bytes held by this target's adapter tensors."""
        return self.a.cache_bytes + self.b.cache_bytes

    def scaled(self, strength: float) -> ScaledLoRAFactor:
        """Bind this pair to ``strength``, composing it with the factor's intrinsic scaling."""
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite; got {strength}.")
        return ScaledLoRAFactor(self, strength * self.scaling)


@dataclass(slots=True, frozen=True)
class ScaledLoRAFactor:
    """Host-backed LoRA tensors bound to an application ``strength``.

    The application-side carrier used by parameter updates. Keeping
    :class:`HostParam` retains the host storage backing and cache accounting
    across repeated loads. The contribution to the base weight is
    ``coefficient * (b @ a)``.

    One scalar, not two: :attr:`coefficient` is the caller's strength already
    composed with the factor's intrinsic scaling, so no application path has to
    remember to combine them. Build it through :meth:`LoRAFactor.scaled`,
    which does that composition, or :meth:`from_tensors` to construct one
    directly from source tensors.
    """

    factor: LoRAFactor
    coefficient: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.coefficient):
            raise ValueError(f"LoRA coefficient must be finite; got {self.coefficient}.")

    @classmethod
    def from_tensors(
        cls,
        a: torch.Tensor,
        b: torch.Tensor,
        strength: float,
    ) -> Self:
        """Capture unbound adapter tensors and bind them to ``strength``.

        These factors declare no alpha, so their scale is neutral and the
        composed coefficient is ``strength`` itself.
        """
        return cls(LoRAFactor.from_tensors(a, b), strength)

    @property
    def a(self) -> HostParam:
        return self.factor.a

    @property
    def b(self) -> HostParam:
        return self.factor.b

    @property
    def rank(self) -> int:
        return self.a.shape[0]

    @property
    def in_dim(self) -> int:
        return self.a.shape[1]

    @property
    def out_dim(self) -> int:
        return self.b.shape[0]

    @property
    def produced_shape(self) -> tuple[int, int]:
        """Shape of ``b @ a`` before any target-side broadcasting."""
        return (self.b.shape[0], self.a.shape[1])


@dataclass(slots=True, frozen=True)
class _MaterializedWeightFactor:
    """One scaled weight factor exposed as plain host or contiguous :class:`FileTensor` sources."""

    coefficient: float
    a: _FactorSource
    b: _FactorSource
    a_shape: tuple[int, int]
    b_shape: tuple[int, int]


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
    target_shape: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """A contiguous ``dtype`` copy of a host source on ``device``, read from its pinned copy if any."""
    staged = torch.empty(target_shape, dtype=dtype, device=device)
    _copy_host_to_gpu(staged, tensor)
    return staged


def _materialize_weight_factors(
    factors: Sequence[ScaledLoRAFactor],
) -> list[_MaterializedWeightFactor]:
    """Expose scaled factors as plain host tensors or :class:`FileTensor`s."""
    materialized: list[_MaterializedWeightFactor] = []
    for factor in factors:
        a = _plain_host_source(factor.a)
        b = _plain_host_source(factor.b)
        materialized.append(
            _MaterializedWeightFactor(
                coefficient=factor.coefficient,
                a=a,
                b=b,
                a_shape=(int(a.shape[0]), int(a.shape[1])),
                b_shape=(int(b.shape[0]), int(b.shape[1])),
            )
        )
    return materialized


def _localize_factor_a(
    src: _FactorSource,
    in_offset: int,
    in_size: int,
) -> tuple[_FactorSource, tuple[int, int]]:
    rank = int(src.shape[0])
    if isinstance(src, torch.Tensor):
        local = src.expand(-1, in_size) if src.shape[1] == 1 else src.narrow(1, in_offset, in_size)
        return local, (rank, in_size)
    if rank == 0:
        return FileTensor(FileSlice(src.file_ref, src.slice.offset, 0), src.dtype, (0, in_size)), (0, in_size)
    if src.shape[1] == 1:
        if in_size == 0:
            return FileTensor(FileSlice(src.file_ref, src.slice.offset, 0), src.dtype, (rank, 0)), (rank, 0)
        return src, (rank, in_size)
    if rank > 1 and (in_offset != 0 or in_size != src.shape[1]):
        raise NotImplementedError(
            "Non-contiguous FileTensor LoRA factor localization (Shard(1) with rank > 1) is not yet supported."
        )
    localized = narrow_file_tensor_contiguous(
        src,
        offsets=(0, in_offset),
        local_shape=(rank, in_size),
    )
    if localized is None:
        raise NotImplementedError(
            "Non-contiguous FileTensor LoRA factor localization (Shard(1) with rank > 1) is not yet supported."
        )
    return localized, (rank, in_size)


def _localize_factor_b(
    src: _FactorSource,
    out_offset: int,
    out_size: int,
) -> tuple[_FactorSource, tuple[int, int]]:
    rank = int(src.shape[1])
    if isinstance(src, torch.Tensor):
        local = src.expand(out_size, -1) if src.shape[0] == 1 else src.narrow(0, out_offset, out_size)
        return local, (out_size, rank)
    if rank == 0:
        return FileTensor(FileSlice(src.file_ref, src.slice.offset, 0), src.dtype, (out_size, 0)), (out_size, 0)
    if src.shape[0] == 1:
        if out_size == 0:
            return FileTensor(FileSlice(src.file_ref, src.slice.offset, 0), src.dtype, (0, rank)), (0, rank)
        return src, (out_size, rank)
    localized = narrow_file_tensor_contiguous(
        src,
        offsets=(out_offset, 0),
        local_shape=(out_size, rank),
    )
    if localized is None:
        raise NotImplementedError(
            "Non-contiguous FileTensor LoRA factor localization is not yet supported."
        )
    return localized, (out_size, rank)


def _localize_materialized_weight_factors(
    factors: Sequence[_MaterializedWeightFactor],
    *,
    out_range: tuple[int, int],
    in_range: tuple[int, int],
) -> list[_MaterializedWeightFactor]:
    """Slice factors to a local region, retaining broadcast singleton axes."""
    out_offset, out_size = out_range
    in_offset, in_size = in_range
    localized: list[_MaterializedWeightFactor] = []
    for factor in factors:
        local_a, a_shape = _localize_factor_a(factor.a, in_offset, in_size)
        local_b, b_shape = _localize_factor_b(factor.b, out_offset, out_size)
        localized.append(
            _MaterializedWeightFactor(
                coefficient=factor.coefficient,
                a=local_a,
                b=local_b,
                a_shape=a_shape,
                b_shape=b_shape,
            )
        )
    return localized


def _pack_materialized_weight_factors(
    data: torch.Tensor,
    factors: Sequence[_MaterializedWeightFactor],
    *,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack LoRAs at their common matrix shape, without repeating stacked heads.

    Host sources copy directly into their destination slices through transfer_;
    singleton expansion happens during staging. Factors pack across the rank
    dimension in the target's compute dtype. Each coefficient scales only its
    staged A slice, so the combined merge uses ``alpha=1``. The packed buffers
    die after the merge.
    """
    rows, cols = torch.broadcast_shapes(*[
        (factor.b_shape[0], factor.a_shape[1]) for factor in factors
    ])
    total_rank = sum(factor.a_shape[0] for factor in factors)
    a_packed = torch.empty(
        (total_rank, cols),
        device=data.device,
        dtype=compute_dtype,
    )
    b_packed = torch.empty(
        (rows, total_rank),
        device=data.device,
        dtype=compute_dtype,
    )

    rank_offset = 0
    for factor in factors:
        next_offset = rank_offset + factor.a_shape[0]
        a_slice = a_packed[rank_offset:next_offset]
        b_slice = b_packed[:, rank_offset:next_offset]
        _copy_host_to_gpu(a_slice, factor.a)
        _copy_host_to_gpu(b_slice, factor.b)
        if factor.coefficient != 1.0:
            # Scaling the contiguous A slice keeps B's strided destination
            # copy as the only non-contiguous operation for each factor.
            a_slice.mul_(factor.coefficient)
        rank_offset = next_offset

    return a_packed, b_packed


@dataclass(slots=True, frozen=True)
class _LoRAWeightPlan:
    """Validated, device-independent inputs for repeated weight merges."""

    adapter: LoRAMergeTensorAdapter[Any, Any]
    factors: tuple[_MaterializedWeightFactor, ...]
    compute_dtype: torch.dtype


class LoRATransform:
    """Apply low-rank factors to one weight.

    Holds references to Adapter-owned host tensors — no cloning or capture
    happens here. Multiple ordinary factors are packed into transient buffers
    and applied as one update with ``beta * weight`` before terminal encoding.
    ``beta`` must be finite and defaults to preserving the starting weight.
    Validation builds a reusable execution plan,
    keeping validation-only work out of repeated offload copy hooks.
    """

    __slots__ = (
        "_beta",
        "_factors",
        "_merge_index",
        "_stochastic_rounding",
        "_target_key",
        "_weight_plan",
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
        self._weight_plan: _LoRAWeightPlan | None = None

    def _rounding_seed(self) -> int | None:
        if not self._stochastic_rounding:
            return None
        return derive_seed(self._target_key, self._merge_index)

    def validate_parameter(self, param: nn.Parameter) -> None:
        """Validate ``param`` and prepare subsequent applications."""
        self._weight_plan = None
        self._weight_plan = self._build_weight_plan(param)

    def validate_host_param(self, host: HostParam) -> None:
        """Validate bound :class:`HostParam` state without reading file backing."""
        self._weight_plan = None
        self._weight_plan = self._build_weight_plan_from_host(host)

    def _build_weight_plan_from_host(self, host: HostParam) -> _LoRAWeightPlan:
        """Validate bound :class:`HostParam` metadata/structure and return its reusable plan."""
        if host.is_meta:
            raise ValueError(
                "Meta parameters can be populated only by parameter values; low-rank A/B factors are unsupported."
            )
        adapter = host.adapter
        if not isinstance(adapter, LoRAMergeTensorAdapter):
            raise ValueError(f"{adapter_name(adapter)} does not support LoRA merge.")
        compute_dtype = host.compute_dtype
        if not compute_dtype.is_floating_point:
            raise ValueError(f"LoRA merge requires a floating-point compute dtype, got {compute_dtype}.")
        logical_shape = host.logical_shape
        rounding_seed = self._rounding_seed()
        _validate_factor_shapes(self._factors, logical_shape)
        representation: torch.Tensor | None = None
        if any(factor.produced_shape != logical_shape for factor in self._factors):
            if not isinstance(adapter, BroadcastMergeTensorAdapter):
                raise ValueError(
                    f"{adapter_name(adapter)} does not support broadcast additive merges; "
                    "updates must match the target's full logical shape."
                )
            representation = host.validation_representation()
            adapter.validate_broadcast_merge(representation)
        factors = _materialize_weight_factors(self._factors)
        if isinstance(adapter, MergeLocalityTensorAdapter):
            if representation is None:
                representation = host.validation_representation()
            factors = self._localize_weight_factors(representation, adapter, factors)
        if isinstance(adapter, LoRAMergeValidationTensorAdapter):
            if representation is None:
                representation = host.validation_representation()
            adapter.validate_lora_merge(representation, rounding_seed=rounding_seed)
        return _LoRAWeightPlan(
            adapter,
            tuple(factors),
            compute_dtype,
        )

    def _build_weight_plan(self, param: nn.Parameter) -> _LoRAWeightPlan:
        """Validate a weight target and return its reusable merge plan."""
        representation = param_representation(param)
        if representation.is_meta:
            raise ValueError(
                "Meta parameters can be populated only by parameter values; low-rank A/B factors are unsupported."
            )
        adapter = _select_lora_merge_adapter(representation)
        logical_shape = adapter.logical_shape(representation)
        compute_dtype = adapter.compute_dtype(representation)
        rounding_seed = self._rounding_seed()
        _validate_factor_shapes(
            self._factors,
            logical_shape,
        )
        if any(factor.produced_shape != logical_shape for factor in self._factors):
            validate_broadcast_merge(adapter, representation)
        factors = self._localize_weight_factors(
            representation,
            adapter,
            _materialize_weight_factors(self._factors),
        )
        if isinstance(adapter, LoRAMergeValidationTensorAdapter):
            adapter.validate_lora_merge(
                representation,
                rounding_seed=rounding_seed,
            )
        return _LoRAWeightPlan(
            adapter,
            tuple(factors),
            compute_dtype,
        )

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Apply this transform to a previously validated weight target."""
        plan = self._weight_plan
        if plan is None:
            raise RuntimeError("LoRA weight target must be validated before application.")
        data = param_representation(param)
        b, a, alpha = self._stage_single_or_packed_update(
            data,
            plan.factors,
            compute_dtype=plan.compute_dtype,
        )
        plan.adapter.merge_lora_(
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
        if self._weight_plan is not None:
            return tuple(
                src
                for factor in self._weight_plan.factors
                for src in (factor.a, factor.b)
            )
        return tuple(
            tensor
            for factor in self._factors
            for backing in (factor.a, factor.b)
            for tensor in backing.storage_tensors()
        )

    @staticmethod
    def _localize_weight_factors(
        data: torch.Tensor,
        adapter: LoRAMergeTensorAdapter[Any, Any],
        factors: Sequence[_MaterializedWeightFactor],
    ) -> list[_MaterializedWeightFactor]:
        """Slice host-backed factors to an adapter-local merge region."""
        if not isinstance(adapter, MergeLocalityTensorAdapter):
            return list(factors)

        local_shape, offsets = adapter.merge_local_shape_and_offsets(data)
        out_size, in_size = local_shape[-2:]
        out_offset, in_offset = offsets[-2:]
        return _localize_materialized_weight_factors(
            factors,
            out_range=(out_offset, out_size),
            in_range=(in_offset, in_size),
        )

    @staticmethod
    def _stage_single_or_packed_update(
        data: torch.Tensor,
        factors: Sequence[_MaterializedWeightFactor],
        *,
        compute_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        if len(factors) == 1:
            factor = factors[0]
            return (
                _stage(
                    factor.b,
                    target_shape=factor.b_shape,
                    device=data.device,
                    dtype=compute_dtype,
                ),
                _stage(
                    factor.a,
                    target_shape=factor.a_shape,
                    device=data.device,
                    dtype=compute_dtype,
                ),
                factor.coefficient,
            )

        a, b = _pack_materialized_weight_factors(
            data,
            factors,
            compute_dtype=compute_dtype,
        )
        return b, a, 1.0


def _validate_factor_shapes(
    factors: Sequence[ScaledLoRAFactor],
    target_shape: tuple[int, ...],
) -> None:
    # Per-pair validity (2-D, matching inner rank) is guaranteed by
    # ScaledLoRAFactor construction; only the match against this concrete
    # target shape is checked here.
    for factor in factors:
        if torch.broadcast_shapes(factor.produced_shape, target_shape) != target_shape:
            raise ValueError(
                "LoRA update would expand the target: "
                f"B@A produces {factor.produced_shape}, target shape is {target_shape}."
            )


def _select_lora_merge_adapter(
    data: torch.Tensor,
) -> LoRAMergeTensorAdapter[Any, Any]:
    try:
        adapter = select_adapter(data)
    except NotImplementedError as exc:
        raise ValueError(
            f"Tensor type {type(data).__name__} has no registered tensor adapter. "
            "Merge requires a tensor adapter with LoRA merge support."
        ) from exc

    if not isinstance(adapter, LoRAMergeTensorAdapter):
        raise ValueError(f"{adapter_name(adapter)} does not support LoRA merge.")

    compute_dtype = adapter.compute_dtype(data)
    if not compute_dtype.is_floating_point:
        raise ValueError(f"LoRA merge requires a floating-point compute dtype, got {compute_dtype}.")
    return adapter
