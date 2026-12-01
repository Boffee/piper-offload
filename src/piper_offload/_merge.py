"""Activation-time adapter planning and in-place CUDA merge execution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import nn

from ._bound_group import ParameterOverride
from ._host_weights import (
    HostWeight,
    ZeroWeight,
    compute_dtype,
    is_file_backed,
    is_meta_weight,
    logical_shape,
    merge_capabilities,
    merge_dense_,
    merge_lora_,
    param_representation,
)
from .adapter import Adapter, AdapterStrength, _Delta, resolve_param_strength
from .pin_manager import HostSource, transfer_
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor
from .seeding import derive_seed

type _LoraTerm = tuple[HostSource, HostSource, float]
type _DenseTerm = tuple[HostSource, float]


@dataclass(slots=True)
class _TargetContrib:
    loras: list[_LoraTerm] = field(default_factory=list)
    denses: list[_DenseTerm] = field(default_factory=list)
    quantized: tuple[QuantizedCheckpointTensor, float] | None = None

    def add(self, delta: _Delta, strength: float, *, name: str) -> None:
        if delta.lora_a is not None and delta.lora_b is not None:
            coeff = strength * delta.lora_scale
            if not math.isfinite(coeff):
                raise ValueError(
                    f"Effective LoRA coefficient for {name!r} must be finite; "
                    f"got {coeff} (strength={strength}, lora_scale={delta.lora_scale})."
                )
            self.loras.append((delta.lora_a, delta.lora_b, coeff))
        if delta.dense is None:
            return
        if isinstance(delta.dense, QuantizedCheckpointTensor):
            if self.quantized is not None:
                raise ValueError(f"Adapter target {name!r} has multiple active quantized weights.")
            self.quantized = (delta.dense, strength)
        else:
            self.denses.append((cast(HostSource, delta.dense), strength))


def _copy_host_to_gpu(dst: torch.Tensor, src: HostSource) -> None:
    if isinstance(src, torch.Tensor) or tuple(dst.shape) == src.shape:
        transfer_(dst, src, non_blocking=True)
        return
    staged = torch.empty(src.shape, dtype=dst.dtype, device=dst.device)
    transfer_(staged, src, non_blocking=True)
    dst.copy_(staged)


def _stage(src: HostSource, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    staged = torch.empty(src.shape, dtype=dtype, device=device)
    transfer_(staged, src, non_blocking=True)
    return staged


def _pack_loras(
    device: torch.device,
    loras: Sequence[_LoraTerm],
    *,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack multiple LoRA pairs along rank into one ``(A_cat, B_cat)`` pair on ``device``."""
    rows, cols = torch.broadcast_shapes(
        *((int(b.shape[0]), int(a.shape[1])) for a, b, _ in loras)
    )
    total_rank = sum(int(a.shape[0]) for a, _, _ in loras)
    a_packed = torch.empty((total_rank, cols), device=device, dtype=dtype)
    b_packed = torch.empty((rows, total_rank), device=device, dtype=dtype)

    offset = 0
    for a, b, coeff in loras:
        rank = int(a.shape[0])
        next_offset = offset + rank
        a_slice = a_packed[offset:next_offset]
        b_slice = b_packed[:, offset:next_offset]
        _copy_host_to_gpu(a_slice, a)
        _copy_host_to_gpu(b_slice, b)
        if coeff != 1.0:
            a_slice.mul_(coeff)
        offset = next_offset

    return a_packed, b_packed


def _stage_loras(
    device: torch.device,
    loras: Sequence[_LoraTerm],
    *,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    if len(loras) == 1:
        a, b, coeff = loras[0]
        return (
            _stage(b, device=device, dtype=dtype),
            _stage(a, device=device, dtype=dtype),
            coeff,
        )
    a_packed, b_packed = _pack_loras(device, loras, dtype=dtype)
    return b_packed, a_packed, 1.0


class MergeOp:
    """Apply ``beta * W + sum(coeff * B @ A) + sum(s * D)`` to one GPU parameter.

    LoRA-only updates stay factorized via ``merge_lora_``; updates with dense
    deltas or non-unit base-only scaling combine into one update buffer before
    calling ``merge_dense_``.
    """

    __slots__ = (
        "_beta",
        "_compute_dtype",
        "_denses",
        "_loras",
        "_merge_index",
        "_stochastic_rounding",
        "_target_key",
        "_update_shape",
    )

    def __init__(
        self,
        *,
        loras: Sequence[_LoraTerm] = (),
        denses: Sequence[_DenseTerm] = (),
        beta: float = 1.0,
        stochastic_rounding: bool = False,
        target_key: str = "",
    ) -> None:
        if not math.isfinite(beta):
            raise ValueError(f"Merge base coefficient must be finite; got {beta}.")
        if stochastic_rounding and not target_key:
            raise ValueError("Stochastic merges require a non-empty target_key.")
        self._loras = tuple(loras)
        self._denses = tuple(denses)
        for _a, _b, coeff in self._loras:
            if not math.isfinite(coeff):
                raise ValueError(f"Merge LoRA coefficient must be finite; got {coeff}.")
        for _src, strength in self._denses:
            if not math.isfinite(strength):
                raise ValueError(f"Merge dense strength must be finite; got {strength}.")
        if not self._loras and not self._denses and beta == 1.0:
            raise ValueError("MergeOp requires LoRA factors, dense deltas, or non-unit beta.")
        self._beta = beta
        self._stochastic_rounding = stochastic_rounding
        self._target_key = target_key
        self._merge_index = 0
        self._compute_dtype: torch.dtype | None = None
        self._update_shape: tuple[int, ...] | None = None

    @property
    def is_lora_only(self) -> bool:
        return bool(self._loras) and not self._denses

    def validate(self, target: HostWeight) -> None:
        """Validate ``target`` capabilities, dtype, and broadcast shapes."""
        self._compute_dtype = None
        self._update_shape = None
        if isinstance(target, torch.Tensor) and target.is_meta:
            raise ValueError("Merge target must own physical or virtual zero storage; got meta.")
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

        source_shapes: list[tuple[int, ...]] = []
        for src, _s in self._denses:
            src_shape = tuple(src.shape)
            if torch.broadcast_shapes(src_shape, shape) != shape:
                raise ValueError(
                    "Dense parameter delta would expand the target: "
                    f"source shape is {src_shape}, target shape is {shape}."
                )
            source_shapes.append(src_shape)

        for a, b, _coeff in self._loras:
            produced = (int(b.shape[0]), int(a.shape[1]))
            if torch.broadcast_shapes(produced, shape) != shape:
                raise ValueError(
                    "LoRA update would expand the target: "
                    f"B@A produces {produced}, target shape is {shape}."
                )
            source_shapes.append(produced)

        caps = merge_capabilities(target)
        if self.is_lora_only:
            if not caps.addmm:
                raise ValueError(f"{caps.format_name} does not support in-place LoRA weight updates.")
        elif not caps.add:
            raise ValueError(f"{caps.format_name} does not support in-place dense weight updates.")
        if any(s != shape for s in source_shapes) and not caps.broadcast:
            raise ValueError(
                f"{caps.format_name} does not support broadcast additive merges; "
                "updates must match the target's full logical shape."
            )
        if not self.is_lora_only:
            self._update_shape = (
                tuple(torch.broadcast_shapes(*source_shapes)) if source_shapes else shape
            )
        self._compute_dtype = dtype

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Apply this validated update to ``param`` in place on GPU."""
        dtype = self._compute_dtype
        if dtype is None:
            raise RuntimeError("MergeOp must be validated before application.")
        target = param_representation(param)
        if self.is_lora_only:
            b, a, alpha = _stage_loras(target.device, self._loras, dtype=dtype)
            merge_lora_(
                target,
                b,
                a,
                alpha,
                beta=self._beta,
                rounding_seed=self._rounding_seed(),
            )
        elif (
            self._beta == 0.0
            and type(target) is torch.Tensor
            and self._update_shape == tuple(target.shape)
        ):
            # Materializing a meta parameter directly into its GPU target without extra scratch.
            target.zero_()
            with torch.autocast(device_type=target.device.type, enabled=False):
                for src, strength in self._denses:
                    target.add_(_stage(src, device=target.device, dtype=dtype), alpha=strength)
                if self._loras:
                    b_staged, a_staged, lora_alpha = _stage_loras(
                        target.device, self._loras, dtype=dtype
                    )
                    merge_lora_(target, b_staged, a_staged, lora_alpha)
        else:
            assert self._update_shape is not None
            update = torch.zeros(self._update_shape, device=target.device, dtype=dtype)
            with torch.autocast(device_type=target.device.type, enabled=False):
                for src, strength in self._denses:
                    update.add_(_stage(src, device=target.device, dtype=dtype), alpha=strength)
                if self._loras:
                    b_staged, a_staged, lora_alpha = _stage_loras(
                        target.device, self._loras, dtype=dtype
                    )
                    merge_lora_(update, b_staged, a_staged, lora_alpha)
            merge_dense_(
                target,
                update,
                1.0,
                beta=self._beta,
                rounding_seed=self._rounding_seed(),
            )
        self._merge_index += 1

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return all host sources read while applying this merge."""
        sources: list[HostSource] = []
        for a, b, _ in self._loras:
            sources.extend((a, b))
        for src, _ in self._denses:
            sources.append(src)
        return tuple(sources)

    def _rounding_seed(self) -> int | None:
        if not self._stochastic_rounding:
            return None
        return derive_seed(self._target_key, self._merge_index)


def _describe_host_target(host: HostWeight) -> str:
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
    return f"{type_name} on {location}"


def _collect_contribs(
    adapters: Sequence[tuple[Adapter, AdapterStrength]],
    hosts_by_name: Mapping[str, HostWeight],
) -> dict[str, _TargetContrib]:
    contribs: dict[str, _TargetContrib] = {}
    missing: set[str] = set()
    for adapter, strength in adapters:
        for name, delta in adapter.targets.items():
            param_strength = resolve_param_strength(strength, name)
            if param_strength == 0.0:
                continue
            if name not in hosts_by_name:
                if not adapter.allow_partial_targets:
                    missing.add(name)
                continue
            contribs.setdefault(name, _TargetContrib()).add(delta, param_strength, name=name)

    if missing:
        raise ValueError(
            f"Adapter targets are not parameters in the model: {sorted(missing)}. "
            f"Target keys must match exactly. Sample model parameter keys: {sorted(hosts_by_name)[:3]}."
        )

    names_by_host_id: dict[int, str] = {}
    for name in contribs:
        host_id = id(hosts_by_name[name])
        prev = names_by_host_id.setdefault(host_id, name)
        if prev != name:
            raise ValueError(
                f"Tied parameter aliases {prev!r} and {name!r} "
                "cannot both be adapter targets; use one name per parameter."
            )
    return contribs


def _plan_meta_override(
    name: str,
    meta_tensor: torch.Tensor,
    entry: _TargetContrib,
    *,
    stochastic_rounding: bool,
) -> ParameterOverride:
    meta_shape = tuple(meta_tensor.shape)
    meta_dtype = meta_tensor.dtype

    if entry.quantized is not None:
        qweight, qstrength = entry.quantized
        if qweight.shape != meta_shape:
            raise ValueError(
                f"Quantized adapter weight shape mismatch for {name!r}: "
                f"source shape is {qweight.shape}, target shape is {meta_shape}."
            )
        if not entry.loras and not entry.denses and qstrength == 1.0:
            return ParameterOverride(source=qweight, update=None)
        op = MergeOp(
            loras=entry.loras,
            denses=entry.denses,
            beta=qstrength,
            stochastic_rounding=stochastic_rounding,
            target_key=name,
        )
        op.validate(qweight)
        return ParameterOverride(source=qweight, update=op)

    if (
        len(entry.denses) == 1
        and not entry.loras
        and entry.denses[0][1] == 1.0
        and tuple(entry.denses[0][0].shape) == meta_shape
        and entry.denses[0][0].dtype is meta_dtype
    ):
        return ParameterOverride(source=entry.denses[0][0], update=None)

    zero_base = ZeroWeight(meta_shape, meta_dtype)
    op = MergeOp(
        loras=entry.loras,
        denses=entry.denses,
        beta=0.0,
        stochastic_rounding=stochastic_rounding,
        target_key=name,
    )
    op.validate(zero_base)
    return ParameterOverride(source=zero_base, update=op)


def plan_activation_overrides(
    adapters: Sequence[tuple[Adapter, AdapterStrength]],
    hosts_by_name: Mapping[str, HostWeight],
    *,
    stochastic_rounding: bool = True,
) -> dict[str, ParameterOverride]:
    """Resolve active adapters against bound host weights and preflight every target."""
    contribs = _collect_contribs(adapters, hosts_by_name)
    overrides: dict[str, ParameterOverride] = {}
    for name, entry in contribs.items():
        host = hosts_by_name[name]
        if is_meta_weight(host):
            overrides[name] = _plan_meta_override(
                name,
                cast(torch.Tensor, host),
                entry,
                stochastic_rounding=stochastic_rounding,
            )
            continue
        if entry.quantized is not None:
            raise ValueError(
                f"Quantized adapter weight for {name!r} can only populate a plain "
                f"floating-point meta target; got {_describe_host_target(host)}."
            )
        op = MergeOp(
            loras=entry.loras,
            denses=entry.denses,
            beta=1.0,
            stochastic_rounding=stochastic_rounding,
            target_key=name,
        )
        op.validate(host)
        overrides[name] = ParameterOverride(source=None, update=op)
    return overrides
