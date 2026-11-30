"""Plan parameter updates for activation and permanent merge.

Replacement values are validated against their meta destinations. Arithmetic
is validated against the effective physical source. The caller owns allocation,
leases, and installation.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from ._host_weights import (
    HostWeight,
    is_file_backed,
    is_meta_weight,
    merge_dense_,
    merge_lora_,
    param_representation,
    param_tensor_id,
    tensor_compute_dtype,
    tensor_logical_shape,
    validate_broadcast_merge,
    validate_dense_merge,
    validation_representation,
)
from ._host_weights import (
    compute_dtype as weight_compute_dtype,
)
from ._host_weights import (
    logical_shape as weight_logical_shape,
)
from .file_tensor import FileBackedTensor
from .host_module import ParameterTransform
from .lora import (
    LoRATransform,
    ScaledLoRAFactor,
    _pack_weight_factors,
    _validate_factor_shapes,
)
from .parameter_delta import ParameterDelta, ScaledParameterDelta
from .pin_manager import HostSource, transfer_
from .seeding import derive_seed

type _DenseSource = torch.Tensor | FileBackedTensor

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
            contributions.add(
                target, strength, target_key=name, allow_partial_targets=adapter.allow_partial_targets
            )
    if missing:
        raise ValueError(
            f"Adapter targets are not parameters in the model: {sorted(missing)}. "
            f"Target keys must match exactly. Sample model parameter keys: {sorted(param_names)[:3]}."
        )
    return updates


def merge_target_id(param: nn.Parameter) -> tuple[Any, ...]:
    """Opaque storage identity used for merge validation and installation."""
    try:
        return param_tensor_id(param)
    except NotImplementedError:
        return ("__unsupported_param__", id(param))


def plan_merge_targets(
    params_by_name: Mapping[str, nn.Parameter],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, nn.Parameter, ParameterUpdatePlan]]:
    """Yield one plan per selected parameter in request order."""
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
    hosts_by_name: Mapping[str, HostWeight],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, HostWeight, ParameterUpdatePlan]]:
    """Yield one plan per selected bound host weight in request order."""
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
        if is_meta_weight(host) and contributions.value is None and not contributions.requires_base:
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
    """Prepared target contract for repeated dense merges."""

    dense_sources: tuple[tuple[_DenseSource, float], ...]
    logical_shape: tuple[int, ...]
    update_shape: tuple[int, ...]
    compute_dtype: torch.dtype


class _DenseMergeTransform:
    """Combine dense deltas and optional LoRA factors before one encoding."""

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
        """Validate every contribution before preparing repeated application."""
        self._dense_plan = None
        target = param_representation(param)
        if target.is_meta:
            raise ValueError(
                "Parameter updates require an existing plain floating-point target "
                "or structured target with dense merge support; "
                f"got {type(target).__name__} on {target.device}."
            )
        try:
            shape = tensor_logical_shape(target)
        except NotImplementedError as exc:
            raise ValueError(
                f"Tensor type {type(target).__name__} is unsupported. "
                "Merge requires a supported tensor representation with dense merge support."
            ) from exc
        dtype = tensor_compute_dtype(target)
        if not dtype.is_floating_point:
            raise ValueError(
                f"Dense parameter merge requires a floating-point compute dtype, got {dtype}."
            )
        self._dense_plan = self._build_dense_plan(
            shape=shape,
            dtype=dtype,
            get_representation=lambda: target,
        )

    def validate_host_param(self, host: HostWeight) -> None:
        """Validate bound host weight state without reading file backing."""
        self._dense_plan = None
        if is_meta_weight(host):
            target = validation_representation(host)
            raise ValueError(
                "Parameter updates require an existing plain floating-point target "
                "or structured target with dense merge support; "
                f"got {type(target).__name__} on {target.device}."
            )
        representation = validation_representation(host)
        dtype = weight_compute_dtype(host)
        if not dtype.is_floating_point:
            raise ValueError(
                f"Dense parameter merge requires a floating-point compute dtype, got {dtype}."
            )
        self._dense_plan = self._build_dense_plan(
            shape=weight_logical_shape(host),
            dtype=dtype,
            get_representation=lambda: representation,
        )

    def _build_dense_plan(
        self,
        *,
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
            target = get_representation()
            validate_broadcast_merge(target)

        if target is None:
            target = get_representation()
        validate_dense_merge(target)

        update_shape = (
            tuple(
                torch.broadcast_shapes(
                    *(source.shape for source, _strength in dense_sources),
                    *(factor.produced_shape for factor in self._lora_factors),
                )
            )
            if dense_sources or self._lora_factors
            else shape
        )

        return _DenseMergePlan(
            dense_sources=tuple(dense_sources),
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
        merge_dense_(
            param_representation(param),
            dense_update,
            1.0,
            beta=self._source_scale,
            rounding_seed=self._rounding_seed(),
        )
        self._merge_index += 1

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return all host sources read while staging the delta."""
        tensors: list[HostSource] = []
        for scaled in self._deltas:
            delta = scaled.delta
            if delta.lora is not None:
                tensors.extend((delta.lora.a, delta.lora.b))
            if delta.dense is not None:
                tensors.append(delta.dense)
        return tuple(tensors)

    def _materialize_dense_sources(self) -> list[tuple[_DenseSource, float]]:
        return [
            (bound.delta.dense, bound.strength)
            for bound in self._deltas
            if bound.delta.dense is not None
        ]

    def _stage_update_for_plan(
        self,
        param: nn.Parameter,
        plan: _DenseMergePlan,
    ) -> torch.Tensor:
        target = param_representation(param)
        try:
            current_dtype = tensor_compute_dtype(target)
            current_shape = tensor_logical_shape(target)
        except NotImplementedError as exc:
            raise RuntimeError(
                "Parameter update application target is no longer a supported tensor representation."
            ) from exc
        if (
            target.is_meta
            or current_dtype is not plan.compute_dtype
            or current_shape != plan.logical_shape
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

    def _accumulate_lora(self, update: torch.Tensor, plan: _DenseMergePlan) -> None:
        if not self._lora_factors:
            return
        packed_a, packed_b = _pack_weight_factors(
            update,
            self._lora_factors,
            compute_dtype=plan.compute_dtype,
        )
        merge_lora_(update, packed_b, packed_a, 1.0)

    def _rounding_seed(self) -> int | None:
        if not self._stochastic_rounding:
            return None
        return derive_seed(self._target_key, self._merge_index)


@dataclass(frozen=True, slots=True)
class ParameterUpdatePlan:
    """An optional replacement source and its repeated arithmetic."""

    source: HostWeight | None
    update: ParameterTransform | None

    def validate_parameter(self, param: nn.Parameter) -> None:
        if self.source is not None:
            _validate_value_target(self.source, param)
            if self.update is not None:
                self.update.validate_host_param(self.source)
            return
        if self.update is not None:
            self.update.validate_parameter(param)

    def validate_host_param(self, host: HostWeight) -> None:
        """Validate against a bound host weight without reading file backing."""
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


def _validate_meta_value_tensor(backing: HostWeight, target: torch.Tensor) -> None:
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
            f"Parameter values require a floating-point meta target; got {target.dtype}."
        )
    shape = weight_logical_shape(backing)
    if shape != tuple(target.shape):
        raise ValueError(
            f"Parameter value shape mismatch: source shape is {shape}, "
            f"target shape is {tuple(target.shape)}."
        )


def _validate_value_target(backing: HostWeight, param: nn.Parameter) -> None:
    """Validate a replacement against its frozen meta destination slot."""
    target = param_representation(param)
    _validate_meta_value_tensor(backing, target)
    if param.requires_grad:
        raise ValueError("Parameter values are inference-only and require requires_grad=False.")


def _validate_host_value_target(backing: HostWeight, host: HostWeight) -> None:
    """Validate a replacement against a bound host weight destination."""
    if not is_meta_weight(host):
        target = validation_representation(host)
        location = "file" if is_file_backed(host) else target.device
        raise ValueError(
            "Parameter values require a plain floating-point meta target; "
            f"got {type(target).__name__} on {location}."
        )
    _validate_meta_value_tensor(backing, cast(torch.Tensor, host))
