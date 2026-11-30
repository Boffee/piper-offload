"""Plan parameter updates for activation and permanent merge.

Replacement values are validated against their meta destinations. Arithmetic
is validated against the effective physical source. The caller owns allocation,
leases, and installation.
"""

import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from ._host_weights import (
    HostWeight,
    compute_dtype,
    is_file_backed,
    is_meta_weight,
    logical_shape,
    merge_dense_,
    merge_lora_,
    param_representation,
    param_tensor_id,
    validate_broadcast_merge,
    validate_dense_merge,
    validate_lora_merge,
)
from .file_tensor import FileBackedTensor
from .host_module import ParameterTransform
from .lora import (
    ScaledLoRAFactor,
    _pack_weight_factors,
    _stage_single_or_packed_update,
    _validate_factor_shapes,
)
from .parameter_delta import ParameterDelta, ScaledParameterDelta
from .pin_manager import HostSource, transfer_
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor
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


def _plan_targets[TargetT](
    targets_by_name: Mapping[str, TargetT],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    identity_fn: Callable[[TargetT], Hashable],
    is_meta_fn: Callable[[TargetT], bool],
    stochastic_rounding: bool,
) -> Iterator[tuple[str, TargetT, ParameterUpdatePlan]]:
    names_by_identity: dict[Hashable, str] = {}
    for name in updates:
        identity = identity_fn(targets_by_name[name])
        previous = names_by_identity.setdefault(identity, name)
        if previous != name:
            raise ValueError(
                f"Tied parameter aliases {previous!r} and {name!r} "
                "cannot both be adapter targets; use one name per parameter."
            )

    for name, contributions in updates.items():
        target = targets_by_name[name]
        if is_meta_fn(target) and contributions.value is None and not contributions.requires_base:
            continue
        plan = plan_parameter_update(
            contributions.deltas,
            value=contributions.value,
            stochastic_rounding=stochastic_rounding,
            target_key=name,
        )
        yield name, target, plan


def plan_merge_targets(
    params_by_name: Mapping[str, nn.Parameter],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, nn.Parameter, ParameterUpdatePlan]]:
    """Yield one plan per selected parameter in request order."""
    return _plan_targets(
        params_by_name,
        updates,
        identity_fn=merge_target_id,
        is_meta_fn=lambda param: param.is_meta,
        stochastic_rounding=stochastic_rounding,
    )


def plan_host_merge_targets(
    hosts_by_name: Mapping[str, HostWeight],
    updates: Mapping[str, AdapterTargetUpdates],
    *,
    stochastic_rounding: bool,
) -> Iterator[tuple[str, HostWeight, ParameterUpdatePlan]]:
    """Yield one plan per selected bound host weight in request order."""
    return _plan_targets(
        hosts_by_name,
        updates,
        identity_fn=id,
        is_meta_fn=is_meta_weight,
        stochastic_rounding=stochastic_rounding,
    )


class ParameterUpdate:
    """Apply low-rank LoRA factors, dense deltas, and/or base scaling to one weight.

    LoRA-only updates stay factorized at any base scale (using ``merge_lora_``);
    updates with dense deltas or base-only scaling combine into one update
    buffer before calling ``merge_dense_``.
    """

    __slots__ = (
        "_compute_dtype",
        "_dense_sources",
        "_lora_factors",
        "_merge_index",
        "_source_scale",
        "_stochastic_rounding",
        "_target_key",
        "_update_shape",
    )

    def __init__(
        self,
        *,
        lora_factors: Sequence[ScaledLoRAFactor] = (),
        dense_sources: Sequence[tuple[_DenseSource, float]] = (),
        source_scale: float = 1.0,
        stochastic_rounding: bool = False,
        target_key: str = "",
    ) -> None:
        if not math.isfinite(source_scale):
            raise ValueError(f"Parameter update base coefficient must be finite; got {source_scale}.")
        if stochastic_rounding and not target_key:
            raise ValueError("Stochastic parameter updates require a non-empty target_key.")
        self._lora_factors = tuple(lora_factors)
        self._dense_sources = tuple(dense_sources)
        if not self._lora_factors and not self._dense_sources and source_scale == 1.0:
            raise ValueError("ParameterUpdate requires LoRA factors, dense deltas, or non-unit base scale.")
        self._source_scale = source_scale
        self._stochastic_rounding = stochastic_rounding
        self._target_key = target_key
        self._merge_index = 0
        self._compute_dtype: torch.dtype | None = None
        self._update_shape: tuple[int, ...] | None = None

    @property
    def is_lora_only(self) -> bool:
        """Whether this update applies factorized LoRA merges without dense staging."""
        return bool(self._lora_factors) and not self._dense_sources

    def validate_parameter(self, param: nn.Parameter) -> None:
        """Validate ``param`` and prepare subsequent applications."""
        self._validate(param_representation(param))

    def validate_host_param(self, host: HostWeight) -> None:
        """Validate bound host weight state without reading file backing."""
        self._validate(host)

    def _validate(self, target: HostWeight) -> None:
        self._compute_dtype = None
        self._update_shape = None
        if isinstance(target, torch.Tensor) and target.is_meta:
            if self.is_lora_only:
                raise ValueError(
                    "Meta parameters can be populated only by parameter values; "
                    "low-rank A/B factors are unsupported."
                )
            raise ValueError(
                "Parameter updates require an existing plain floating-point target "
                "or structured target with dense merge support; "
                f"got {type(target).__name__} on meta."
            )
        try:
            shape = logical_shape(target)
        except NotImplementedError as exc:
            kind = "LoRA" if self.is_lora_only else "dense"
            raise ValueError(
                f"Tensor type {type(target).__name__} is unsupported. "
                f"Merge requires a supported tensor representation with {kind} merge support."
            ) from exc
        dtype = compute_dtype(target)
        if not dtype.is_floating_point:
            op_name = "LoRA" if self.is_lora_only else "Dense parameter"
            raise ValueError(f"{op_name} merge requires a floating-point compute dtype, got {dtype}.")

        for source, _strength in self._dense_sources:
            if torch.broadcast_shapes(source.shape, shape) != shape:
                raise ValueError(
                    "Dense parameter delta would expand the target: "
                    f"source shape is {tuple(source.shape)}, target shape is {shape}."
                )
        _validate_factor_shapes(self._lora_factors, shape)

        source_shapes = [tuple(source.shape) for source, _strength in self._dense_sources]
        source_shapes.extend(factor.produced_shape for factor in self._lora_factors)
        if any(source_shape != shape for source_shape in source_shapes):
            validate_broadcast_merge(target)

        if self.is_lora_only:
            validate_lora_merge(target)
            self._compute_dtype = dtype
            return

        validate_dense_merge(target)
        self._update_shape = (
            tuple(
                torch.broadcast_shapes(
                    *(source.shape for source, _strength in self._dense_sources),
                    *(factor.produced_shape for factor in self._lora_factors),
                )
            )
            if self._dense_sources or self._lora_factors
            else shape
        )
        self._compute_dtype = dtype

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Apply this validated update to ``param`` in place."""
        dtype = self._compute_dtype
        if dtype is None:
            raise RuntimeError("Parameter update target must be validated before application.")
        target = param_representation(param)
        if self.is_lora_only:
            b, a, alpha = _stage_single_or_packed_update(
                target,
                self._lora_factors,
                compute_dtype=dtype,
            )
            merge_lora_(
                target,
                b,
                a,
                alpha,
                beta=self._source_scale,
                rounding_seed=self._rounding_seed(),
            )
        else:
            assert self._update_shape is not None
            update = torch.zeros(self._update_shape, device=target.device, dtype=dtype)
            for source, strength in self._dense_sources:
                staged = torch.empty(source.shape, dtype=dtype, device=target.device)
                transfer_(staged, source, non_blocking=True)
                update.add_(staged, alpha=strength)
            if self._lora_factors:
                packed_a, packed_b = _pack_weight_factors(
                    update,
                    self._lora_factors,
                    compute_dtype=dtype,
                )
                merge_lora_(update, packed_b, packed_a, 1.0)
            merge_dense_(
                target,
                update,
                1.0,
                beta=self._source_scale,
                rounding_seed=self._rounding_seed(),
            )
        self._merge_index += 1

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return all host sources read while applying this update."""
        tensors: list[HostSource] = []
        for factor in self._lora_factors:
            tensors.extend((factor.a, factor.b))
        for source, _strength in self._dense_sources:
            tensors.append(source)
        return tuple(tensors)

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
) -> ParameterUpdate:
    """Build a :class:`ParameterUpdate` combining LoRA factors, dense deltas, and base scale."""
    lora_factors = tuple(
        scaled.delta.lora.scaled(scaled.strength)
        for scaled in deltas
        if scaled.delta.lora is not None
    )
    dense_sources = tuple(
        (scaled.delta.dense, scaled.strength)
        for scaled in deltas
        if scaled.delta.dense is not None
    )
    return ParameterUpdate(
        lora_factors=lora_factors,
        dense_sources=dense_sources,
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
    shape = logical_shape(backing)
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
        type_name = (
            host.wrapper_type.__name__
            if isinstance(host, QuantizedCheckpointTensor)
            else type(host).__name__
        )
        location = (
            "file"
            if is_file_backed(host)
            else (host.device if isinstance(host, torch.Tensor) else "cpu")
        )
        raise ValueError(
            "Parameter values require a plain floating-point meta target; "
            f"got {type_name} on {location}."
        )
    _validate_meta_value_tensor(backing, cast(torch.Tensor, host))
