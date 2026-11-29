"""Plan parameter updates for activation and permanent merge.

Replacement values are validated against their meta destinations. Arithmetic
is validated against the effective physical source. The caller owns allocation,
leases, and installation. Tensor adapters own representation-specific arithmetic.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from .file_tensor import FileSlice, FileTensor, narrow_file_tensor_contiguous
from .host_module import ParameterTransform
from .host_param import HostParam
from .lora import (
    LoRATransform,
    ScaledLoRAFactor,
    _localize_materialized_weight_factors,
    _materialize_weight_factors,
    _MaterializedWeightFactor,
    _pack_materialized_weight_factors,
    _plain_host_source,
    _validate_factor_shapes,
)
from .parameter_delta import ParameterDelta, ScaledParameterDelta
from .pin_manager import HostSource
from .seeding import derive_seed
from .tensor_adapter_registry import param_representation, param_tensor_id, select_adapter
from .tensor_adapters import (
    BroadcastMergeTensorAdapter,
    DenseMergeTensorAdapter,
    DenseMergeValidationTensorAdapter,
    LogicalShapeTensorAdapter,
    MergeLocalityTensorAdapter,
    RegularAdapter,
    adapter_name,
    transfer_,
    validate_broadcast_merge,
)

type _DenseSource = torch.Tensor | FileTensor

if TYPE_CHECKING:
    from .adapter import Adapter, AdapterTarget
    from .parameter_value import ScaledParameterValue


@dataclass(slots=True)
class AdapterTargetUpdates:
    """Package-internal active contributions for one parameter name."""

    deltas: list[ScaledParameterDelta] = field(default_factory=list)
    value: ScaledParameterValue | None = None
    requires_base: bool = False

    def add(
        self,
        target: AdapterTarget,
        strength: float,
        *,
        target_key: str,
        allow_partial_targets: bool,
    ) -> None:
        """Bind one contribution, allowing only one authoritative value."""
        if isinstance(target, ParameterDelta):
            self.deltas.append(target.scaled(strength))
            self.requires_base |= not allow_partial_targets
            return

        if self.value is not None:
            raise ValueError(f"Adapter target {target_key!r} has multiple active parameter values.")
        self.value = target.scaled(strength)


def group_adapter_updates(
    adapters: Sequence[tuple[Adapter, float]],
    param_names: Set[str],
) -> dict[str, AdapterTargetUpdates]:
    """Collect contributions by exact name, omitting absent partial targets."""
    updates: dict[str, AdapterTargetUpdates] = {}
    missing: set[str] = set()
    for adapter, strength in adapters:
        for name, target in adapter.targets.items():
            if name not in param_names:
                if not adapter.allow_partial_targets:
                    missing.add(name)
                continue
            contributions = updates.setdefault(name, AdapterTargetUpdates())
            contributions.add(target, strength, target_key=name, allow_partial_targets=adapter.allow_partial_targets)
    if missing:
        raise ValueError(
            f"Adapter targets are not parameters in the model: {sorted(missing)}. "
            f"Target keys must match exactly. Sample model parameter keys: {sorted(param_names)[:3]}."
        )
    return updates


def merge_target_id(param: nn.Parameter) -> tuple[Any, ...]:
    """Opaque tensor-adapter identity used for merge validation and installation."""
    try:
        return param_tensor_id(param)
    except NotImplementedError:
        # Leave unsupported representations to arithmetic validation. They
        # cannot participate in storage-based alias detection.
        return ("__unsupported_param__", id(param))


def plan_merge_targets(
    params_by_name: Mapping[str, nn.Parameter],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, nn.Parameter, ParameterUpdatePlan]]:
    """Yield one plan per selected parameter in request order.

    Check every requested name for tied aliases before skipping any target.
    A meta parameter without a supplied value is skipped only when all its
    deltas allow partial targets.
    """
    names_by_identity: dict[tuple[Any, ...], str] = {}
    for name in updates:
        identity = merge_target_id(params_by_name[name])
        previous = names_by_identity.setdefault(identity, name)
        if previous != name:
            raise ValueError(
                f"Tied parameter aliases {previous!r} and {name!r} "
                "cannot both be adapter targets; use one name per parameter."
            )

    for name, contributions in updates.items():
        param = params_by_name[name]
        if param.is_meta and contributions.value is None and not contributions.requires_base:
            continue
        plan = plan_parameter_update(
            contributions.deltas,
            value=contributions.value,
            stochastic_rounding=stochastic_rounding,
            target_key=name,
        )
        yield name, param, plan


def plan_host_merge_targets(
    hosts_by_name: Mapping[str, HostParam],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, HostParam, ParameterUpdatePlan]]:
    """Yield one plan per selected bound :class:`HostParam` in request order.

    Check every requested name for tied aliases before skipping any target. A
    meta parameter without a supplied value is skipped only when all its deltas
    allow partial targets. File-backed parameters report ``is_meta=False`` and
    are never skipped.
    """
    names_by_identity: dict[int, str] = {}
    for name in updates:
        identity = id(hosts_by_name[name])
        previous = names_by_identity.setdefault(identity, name)
        if previous != name:
            raise ValueError(
                f"Tied parameter aliases {previous!r} and {name!r} "
                "cannot both be adapter targets; use one name per parameter."
            )

    for name, contributions in updates.items():
        host = hosts_by_name[name]
        if host.is_meta and contributions.value is None and not contributions.requires_base:
            continue
        plan = plan_parameter_update(
            contributions.deltas,
            value=contributions.value,
            stochastic_rounding=stochastic_rounding,
            target_key=name,
        )
        yield name, host, plan


@dataclass(slots=True, frozen=True)
class _DenseMergePlan:
    """Prepared host views and target contract for repeated dense merges.

    Dense sources and factors already describe the target-local region and
    share immutable adapter backing. Their common ``update_shape`` can be
    smaller than the target's ``logical_shape`` when broadcasting.
    """

    adapter: DenseMergeTensorAdapter[Any, Any]
    dense_sources: tuple[tuple[_DenseSource, float], ...]
    factors: tuple[_MaterializedWeightFactor, ...]
    logical_shape: tuple[int, ...]
    update_shape: tuple[int, ...]
    compute_dtype: torch.dtype


class _DenseMergeTransform:
    """Combine dense deltas and optional LoRA factors before one encoding.

    Value-only scaling uses a zero dense update. Passing the source scale as
    merge ``beta`` avoids forming ``(source_scale - 1) * source`` in FP16 or
    BF16, which can overflow or lose small updates.
    """

    __slots__ = (
        "_deltas",
        "_dense_plan",
        "_lora_factors",
        "_merge_index",
        "_source_scale",
        "_stochastic_rounding",
        "_target_key",
    )

    def __init__(
        self,
        deltas: tuple[ScaledParameterDelta, ...],
        factors: tuple[ScaledLoRAFactor, ...],
        *,
        source_scale: float,
        stochastic_rounding: bool,
        target_key: str,
    ) -> None:
        self._source_scale = source_scale
        self._deltas = deltas
        self._lora_factors = factors
        self._stochastic_rounding = stochastic_rounding
        self._target_key = target_key
        self._merge_index = 0
        self._dense_plan: _DenseMergePlan | None = None

    def validate_parameter(self, param: nn.Parameter) -> None:
        """Validate every contribution before preparing repeated application.

        Dense sources and LoRA factors become immutable host views of the
        target-local region exposed by ``MergeLocalityTensorAdapter``. The plan
        records their common update shape, which may be smaller than the target
        under broadcasting. Repeated loads stage those views through
        ``transfer_`` without repeating localization or copying host backing.
        """
        self._dense_plan = None
        target = param_representation(param)
        if target.is_meta:
            raise ValueError(
                "Parameter updates require an existing plain floating-point target "
                "or structured target with dense merge support; "
                f"got {type(target).__name__} on {target.device}."
            )
        adapter = _select_dense_merge_adapter(target)
        self._dense_plan = self._build_dense_plan(
            adapter=adapter,
            shape=adapter.logical_shape(target),
            dtype=adapter.compute_dtype(target),
            get_representation=lambda: target,
        )

    def validate_host_param(self, host: HostParam) -> None:
        """Validate bound :class:`HostParam` state without reading file backing."""
        self._dense_plan = None
        if host.is_meta:
            target = host.validation_representation()
            raise ValueError(
                "Parameter updates require an existing plain floating-point target "
                "or structured target with dense merge support; "
                f"got {type(target).__name__} on {target.device}."
            )
        adapter = host.adapter
        if not isinstance(adapter, DenseMergeTensorAdapter):
            raise ValueError(
                f"{adapter_name(adapter)} does not support dense parameter merge."
            )
        dtype = host.compute_dtype
        if not dtype.is_floating_point:
            raise ValueError(
                "Dense parameter merge requires a floating-point compute dtype, "
                f"got {dtype}."
            )
        self._dense_plan = self._build_dense_plan(
            adapter=adapter,
            shape=host.logical_shape,
            dtype=dtype,
            get_representation=host.validation_representation,
        )

    def _build_dense_plan(
        self,
        *,
        adapter: DenseMergeTensorAdapter[Any, Any],
        shape: tuple[int, ...],
        dtype: torch.dtype,
        get_representation: Callable[[], torch.Tensor],
    ) -> _DenseMergePlan:
        dense_sources = self._materialize_dense_sources()
        for source, _strength in dense_sources:
            if torch.broadcast_shapes(source.shape, shape) != shape:
                raise ValueError(
                    "Dense parameter delta would expand the target: "
                    f"source shape is {tuple(source.shape)}, target shape is {shape}."
                )

        _validate_factor_shapes(self._lora_factors, shape)
        source_shapes = [tuple(source.shape) for source, _strength in dense_sources]
        source_shapes.extend(factor.produced_shape for factor in self._lora_factors)
        target: torch.Tensor | None = None
        if any(source_shape != shape for source_shape in source_shapes):
            if not isinstance(adapter, BroadcastMergeTensorAdapter):
                raise ValueError(
                    f"{adapter_name(adapter)} does not support broadcast additive merges; "
                    "updates must match the target's full logical shape."
                )
            target = get_representation()
            validate_broadcast_merge(adapter, target)

        rounding_seed = self._rounding_seed()
        if isinstance(adapter, DenseMergeValidationTensorAdapter):
            if target is None:
                target = get_representation()
            adapter.validate_dense_merge(target, rounding_seed=rounding_seed)

        factors = _materialize_weight_factors(self._lora_factors)
        local_shape = shape
        if isinstance(adapter, MergeLocalityTensorAdapter):
            if target is None:
                target = get_representation()
            local_shape, offsets = adapter.merge_local_shape_and_offsets(target)
            rank0_fn = getattr(adapter, "merge_rank0_local_shape_and_offsets", None)
            rank0_shape, rank0_offsets = (
                cast(tuple[tuple[int, ...], tuple[int, ...]], rank0_fn(target))
                if callable(rank0_fn)
                else (local_shape, offsets)
            )
            dense_sources = [
                (
                    _localize_dense_source(
                        source,
                        full_shape=shape,
                        offsets=offsets,
                        local_shape=local_shape,
                        reference_offsets=rank0_offsets,
                        reference_local_shape=rank0_shape,
                    ),
                    strength,
                )
                for source, strength in dense_sources
            ]
            if factors:
                factors = _localize_materialized_weight_factors(
                    factors,
                    out_range=(offsets[-2], local_shape[-2]),
                    in_range=(offsets[-1], local_shape[-1]),
                )
            update_shape = local_shape
        else:
            update_shape = (
                tuple(torch.broadcast_shapes(
                    *(source.shape for source, _strength in dense_sources),
                    *((factor.b_shape[0], factor.a_shape[1]) for factor in factors),
                ))
                if dense_sources or factors
                else local_shape
            )

        return _DenseMergePlan(
            adapter=adapter,
            dense_sources=tuple(dense_sources),
            factors=tuple(factors),
            logical_shape=shape,
            update_shape=update_shape,
            compute_dtype=dtype,
        )

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Stage all deltas, then scale and update the loaded parameter."""
        plan = self._dense_plan
        if plan is None:
            raise RuntimeError("Parameter update target must be validated before application.")
        dense_update = self._stage_update_for_plan(param, plan)
        plan.adapter.merge_dense_(
            param_representation(param),
            dense_update,
            1.0,
            beta=self._source_scale,
            rounding_seed=self._rounding_seed(),
        )
        self._merge_index += 1

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return all host sources read while staging the delta."""
        if self._dense_plan is not None:
            sources: list[HostSource] = [src for src, _strength in self._dense_plan.dense_sources]
            for factor in self._dense_plan.factors:
                sources.extend((factor.a, factor.b))
            return tuple(sources)
        tensors: list[HostSource] = []
        for scaled in self._deltas:
            delta = scaled.delta
            if delta.lora is not None:
                tensors.extend(delta.lora.a.storage_tensors())
                tensors.extend(delta.lora.b.storage_tensors())
            if delta.dense is not None:
                tensors.extend(delta.dense.storage_tensors())
        return tuple(tensors)

    def _materialize_dense_sources(self) -> list[tuple[_DenseSource, float]]:
        sources: list[tuple[_DenseSource, float]] = []
        for bound in self._deltas:
            backing = bound.delta.dense
            if backing is None:
                continue
            sources.append((_plain_host_source(backing), bound.strength))
        return sources

    def _stage_update_for_plan(
        self,
        param: nn.Parameter,
        plan: _DenseMergePlan,
    ) -> torch.Tensor:
        """Materialize one local logical update from a validated plan.

        Dense terms accumulate in request order in the target's compute dtype,
        followed by the packed LoRA contribution. Staging does not promote
        low-precision sources. The combined update is added to the base once by
        the tensor adapter, with source scaling passed separately.
        """
        target = param_representation(param)
        try:
            current_adapter = select_adapter(target)
        except NotImplementedError as exc:
            raise RuntimeError(
                "Parameter update application target no longer has a "
                "registered adapter."
            ) from exc
        if (
            target.is_meta
            or current_adapter.compute_dtype(target) is not plan.compute_dtype
            or not isinstance(current_adapter, LogicalShapeTensorAdapter)
            or current_adapter.logical_shape(target) != plan.logical_shape
        ):
            raise RuntimeError(
                "Parameter update application requires a physical tensor "
                "matching the validated target representation."
            )

        update = torch.zeros(
            plan.update_shape,
            device=target.device,
            dtype=plan.compute_dtype,
        )
        for source, strength in plan.dense_sources:
            staged = torch.empty(source.shape, dtype=plan.compute_dtype, device=target.device)
            transfer_(staged, source, non_blocking=True)
            update.add_(staged, alpha=strength)
        self._accumulate_lora(update, plan)
        return update

    @staticmethod
    def _accumulate_lora(update: torch.Tensor, plan: _DenseMergePlan) -> None:
        """Accumulate all logical low-rank terms into one dense update."""
        if not plan.factors:
            return
        packed_a, packed_b = _pack_materialized_weight_factors(
            update,
            plan.factors,
            compute_dtype=plan.compute_dtype,
        )
        RegularAdapter.merge_lora_(update, packed_b, packed_a, 1.0)

    def _rounding_seed(self) -> int | None:
        if not self._stochastic_rounding:
            return None
        return derive_seed(self._target_key, self._merge_index)


def _select_dense_merge_adapter(
    target: torch.Tensor,
) -> DenseMergeTensorAdapter[Any, Any]:
    try:
        adapter = select_adapter(target)
    except NotImplementedError as exc:
        raise ValueError(
            f"Tensor type {type(target).__name__} has no registered tensor adapter. "
            "Merge requires a tensor adapter with dense merge support."
        ) from exc
    if not isinstance(adapter, DenseMergeTensorAdapter):
        raise ValueError(
            f"{adapter_name(adapter)} does not support dense parameter merge."
        )
    dtype = adapter.compute_dtype(target)
    if not dtype.is_floating_point:
        raise ValueError(
            "Dense parameter merge requires a floating-point compute dtype, "
            f"got {dtype}."
        )
    return adapter


def _dense_source_box(
    source_shape: tuple[int, ...],
    *,
    full_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    pad = len(full_shape) - len(source_shape)
    src_offsets: list[int] = []
    src_local_shape: list[int] = []
    for src_dim, dim_size in enumerate(source_shape):
        full_dim = src_dim + pad
        if dim_size == 1:
            src_offsets.append(0)
            src_local_shape.append(1)
        else:
            src_offsets.append(offsets[full_dim])
            src_local_shape.append(local_shape[full_dim])
    return tuple(src_offsets), tuple(src_local_shape)


def _localize_dense_source(
    source: _DenseSource,
    *,
    full_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
    reference_offsets: tuple[int, ...] | None = None,
    reference_local_shape: tuple[int, ...] | None = None,
) -> _DenseSource:
    """Keep a local view (or contiguous file slice) matching trailing broadcasted dims."""
    if isinstance(source, torch.Tensor):
        return _local_dense_view(
            source.expand(full_shape),
            offsets=offsets,
            local_shape=local_shape,
        )
    if source.nbytes == 0:
        return FileTensor(
            FileSlice(source.file_ref, source.slice.offset, 0),
            source.dtype,
            local_shape,
        )
    if (
        reference_offsets is not None
        and reference_local_shape is not None
        and reference_local_shape != local_shape
    ):
        ref_offsets, ref_shape = _dense_source_box(
            source.shape,
            full_shape=full_shape,
            offsets=reference_offsets,
            local_shape=reference_local_shape,
        )
        if narrow_file_tensor_contiguous(source, offsets=ref_offsets, local_shape=ref_shape) is None:
            raise NotImplementedError(
                "Non-contiguous FileTensor dense delta localization is not yet supported."
            )
    src_offsets, src_local_shape = _dense_source_box(
        source.shape,
        full_shape=full_shape,
        offsets=offsets,
        local_shape=local_shape,
    )
    localized = narrow_file_tensor_contiguous(
        source,
        offsets=src_offsets,
        local_shape=src_local_shape,
    )
    if localized is None:
        raise NotImplementedError(
            "Non-contiguous FileTensor dense delta localization is not yet supported."
        )
    if any(sz == 0 for sz in local_shape):
        return FileTensor(
            FileSlice(source.file_ref, source.slice.offset, 0),
            source.dtype,
            local_shape,
        )
    return localized


def _local_dense_view(
    source: torch.Tensor,
    *,
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> torch.Tensor:
    """Keep a local view of the backing that transfer_ resolves under its lease."""
    local = source
    for dim, (offset, size) in enumerate(
        zip(offsets, local_shape, strict=True)
    ):
        local = local.narrow(dim, offset, size)
    return local


@dataclass(frozen=True, slots=True)
class ParameterUpdatePlan:
    """An optional replacement source and its repeated arithmetic.

    Validate against the destination before any model mutation. The application
    path owns materialization, transfer leases, and installation; this plan
    neither captures nor mutates host backing.
    """

    source: HostParam | None
    update: ParameterTransform | None

    def validate_parameter(self, param: nn.Parameter) -> None:
        if self.source is not None:
            _validate_value_target(self.source, param)
            if self.update is not None:
                self.update.validate_host_param(self.source)
            return
        if self.update is not None:
            self.update.validate_parameter(param)

    def validate_host_param(self, host: HostParam) -> None:
        """Validate against a bound :class:`HostParam` without reading file backing."""
        if self.source is not None:
            _validate_host_value_target(self.source, host)
            target_host = self.source
        else:
            target_host = host
        if self.update is not None:
            self.update.validate_host_param(target_host)


def build_parameter_transform(
    deltas: Sequence[ScaledParameterDelta],
    *,
    source_scale: float,
    stochastic_rounding: bool,
    target_key: str,
) -> ParameterTransform:
    """Keep LoRA-only updates factorized at any base scale. Use dense merge
    for updates with a dense delta or for scaling a value alone.
    """
    if stochastic_rounding and not target_key:
        raise ValueError("Stochastic parameter updates require a non-empty target_key.")
    deltas = tuple(deltas)
    factors = tuple(
        scaled.delta.lora.scaled(scaled.strength)
        for scaled in deltas
        if scaled.delta.lora is not None
    )
    if factors and all(scaled.delta.dense is None for scaled in deltas):
        return LoRATransform(
            factors,
            beta=source_scale,
            stochastic_rounding=stochastic_rounding,
            target_key=target_key,
        )
    return _DenseMergeTransform(
        deltas,
        factors,
        source_scale=source_scale,
        stochastic_rounding=stochastic_rounding,
        target_key=target_key,
    )


def plan_parameter_update(
    deltas: Sequence[ScaledParameterDelta],
    *,
    value: ScaledParameterValue | None = None,
    stochastic_rounding: bool,
    target_key: str,
) -> ParameterUpdatePlan:
    """Select one source and combine all arithmetic before validation."""
    source = None if value is None else value.value.backing
    source_scale = 1.0 if value is None else value.effective_strength
    if not deltas and source_scale == 1.0:
        return ParameterUpdatePlan(source, None)
    update = build_parameter_transform(
        deltas,
        source_scale=source_scale,
        stochastic_rounding=stochastic_rounding,
        target_key=target_key,
    )
    return ParameterUpdatePlan(source, update)


def _validate_meta_value_tensor(backing: HostParam, target: torch.Tensor) -> None:
    if (
        type(target) is not torch.Tensor
        or not target.is_meta
        or target.layout is not torch.strided
    ):
        raise ValueError(
            "Parameter values require a plain floating-point meta target; "
            f"got {type(target).__name__} on {target.device}."
        )
    if not target.is_floating_point():
        raise ValueError(
            "Parameter values require a floating-point meta target; "
            f"got {target.dtype}."
        )
    logical_shape = backing.logical_shape
    if logical_shape != tuple(target.shape):
        raise ValueError(
            "Parameter value shape mismatch: "
            f"source shape is {logical_shape}, "
            f"target shape is {tuple(target.shape)}."
        )


def _validate_value_target(backing: HostParam, param: nn.Parameter) -> None:
    """Validate a replacement against its frozen meta destination slot."""
    target = param_representation(param)
    _validate_meta_value_tensor(backing, target)
    if param.requires_grad:
        raise ValueError(
            "Parameter values are inference-only and require requires_grad=False."
        )


def _validate_host_value_target(backing: HostParam, host: HostParam) -> None:
    """Validate a replacement against a bound :class:`HostParam` destination."""
    if not host.is_meta:
        target = host.validation_representation()
        location = "file" if host.is_file_backed else target.device
        raise ValueError(
            "Parameter values require a plain floating-point meta target; "
            f"got {type(target).__name__} on {location}."
        )
    _validate_meta_value_tensor(backing, cast(torch.Tensor, host.host_state))
