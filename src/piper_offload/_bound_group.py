"""Pre-grouped module bindings, load plans, and capture/bind validation.

A :class:`BoundGroup` represents either the non-offloaded resident remainder or
one offloaded unit of a bound model. Tied parameter and buffer aliases are
pre-grouped into :class:`WeightSlot` and :class:`BufferSlot` entries with
pre-resolved ``(parent, leaf)`` module slots and cached resting wrappers, so
activation planning, VRAM pool checkout, staging, and host restoration operate
on flat positional tuples with zero per-forward dictionary hashing or alias
re-grouping.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import NoReturn, Protocol, cast

import torch
from torch import nn

from ._host_weights import (
    HostParamTarget,
    HostWeight,
    accepts_bind_target,
    alloc_gpu_target,
    buffer_allocate_gpu,
    buffer_bind_layout,
    buffer_materialize_cpu,
    buffer_resting_tensor,
    buffer_target_layout,
    buffer_tensor_id,
    capture_host_buffer,
    capture_host_param,
    copy_to_gpu,
    gpu_target_bytes,
    is_file_backed,
    is_host_weight,
    is_meta_weight,
    logical_shape,
    make_cpu_param,
    materialize_cpu_param,
    param_representation,
    param_tensor_id,
    storage_sources,
    target_layout,
    validate_cpu_activation,
    weight_cache_bytes,
)
from .file_tensor import FileBackedTensor
from .module_names import group_names, resolve_parent_leaf
from .pin_manager import HostSource, transfer_


class ParameterTransform(Protocol):
    """Internal contract for activation-scoped parameter updates."""

    def apply_parameter(self, param: nn.Parameter) -> None:
        """Apply the prepared update to ``param`` in place."""
        ...

    def storage_tensors(self) -> tuple[HostSource, ...]:
        """Return host sources read while applying the update."""
        ...


@dataclass(frozen=True, slots=True)
class ParameterOverride:
    """Activation-scoped replacement source and/or in-place update."""

    source: HostWeight | None = None
    update: ParameterTransform | None = None

    def __post_init__(self) -> None:
        if self.source is None and self.update is None:
            raise ValueError(
                "ParameterOverride requires a replacement source, an update, or both."
            )


@dataclass(frozen=True, slots=True)
class WeightSlot:
    """One deduplicated tied-parameter group bound onto a module."""

    names: tuple[str, ...]
    slots: tuple[tuple[nn.Module, str], ...]
    host: HostWeight
    resting_param: nn.Parameter


@dataclass(frozen=True, slots=True)
class BufferSlot:
    """One deduplicated tied-buffer group bound onto a module."""

    names: tuple[str, ...]
    slots: tuple[tuple[nn.Module, str], ...]
    host: HostSource
    resting_tensor: torch.Tensor


@dataclass(frozen=True, slots=True)
class GroupSignature:
    """Layout signature identifying allocation-compatible group load plans.

    Two plans with equal ``GroupSignature`` allocate identically laid-out GPU
    parameter and buffer targets in identical positional order, allowing safe
    zero-allocation slot recycling.
    """

    params: tuple[tuple[tuple[str, ...], tuple[object, ...]], ...]
    buffers: tuple[tuple[tuple[str, ...], tuple[object, ...]], ...]


@dataclass(frozen=True, slots=True)
class WeightLoad:
    """Resolved source and optional in-place update for one :class:`WeightSlot`."""

    slot: WeightSlot
    source: HostWeight
    update: ParameterTransform | None = None


@dataclass(frozen=True, slots=True)
class GroupTarget:
    """Pre-allocated positional GPU targets for one :class:`GroupLoadPlan`."""

    params: tuple[HostParamTarget, ...]
    buffers: tuple[torch.Tensor, ...]
    nbytes: int
    signature: GroupSignature

    def __post_init__(self) -> None:
        if len(self.params) != len(self.signature.params) or len(self.buffers) != len(
            self.signature.buffers
        ):
            raise ValueError(
                "GroupTarget param/buffer counts must match its GroupSignature."
            )


@dataclass(frozen=True, slots=True)
class GroupLoadPlan:
    """Immutable resolved activation plan for one :class:`BoundGroup`.

    ``entries`` and ``buffers`` are pre-sorted to match ``signature`` 1-to-1
    positionally so allocation, staging, and installation require no dictionary
    lookups or alias deduplication.
    """

    group: BoundGroup
    entries: tuple[WeightLoad, ...]
    buffers: tuple[BufferSlot, ...]
    signature: GroupSignature
    gpu_bytes: int

    @property
    def has_loads(self) -> bool:
        """Whether this plan transfers any parameter or buffer storage."""
        return bool(self.entries or self.buffers)

    def storage_tensors(self) -> Iterator[HostSource]:
        """Yield all host sources read while staging this plan."""
        for entry in self.entries:
            yield from storage_sources(entry.source)
            if entry.update is not None:
                yield from entry.update.storage_tensors()
        for buf in self.buffers:
            yield buf.host

    def allocate_target(self, device: torch.device) -> GroupTarget:
        """Allocate CUDA target storage matching this plan's effective sources."""
        if device.type != "cuda":
            raise ValueError(f"GroupTarget requires a CUDA device; got {device}.")
        # Active CUDA targets across resident and offloaded residency modes
        # must stay non-inference tensors so refills, merges, and wrapper
        # reconstruction work regardless of the caller's inference_mode context.
        with torch.inference_mode(False):
            params = tuple(alloc_gpu_target(entry.source, device) for entry in self.entries)
            buffers = tuple(buffer_allocate_gpu(buf.host, device) for buf in self.buffers)
        nbytes = sum(pt.gpu_target_bytes for pt in params) + sum(b.nbytes for b in buffers)
        return GroupTarget(
            params=params,
            buffers=buffers,
            nbytes=nbytes,
            signature=self.signature,
        )

    def copy_to_target(
        self,
        target: GroupTarget,
        *,
        non_blocking: bool = False,
    ) -> None:
        """Copy sources, apply updates, and leave module registries untouched."""
        if target.signature != self.signature:
            raise RuntimeError(
                "Group target layout does not match the active load plan. "
                "Reallocate the target for the current activation plan."
            )
        for entry, param_target in zip(self.entries, target.params, strict=True):
            copy_to_gpu(entry.source, param_target, non_blocking=non_blocking)
            if entry.update is not None:
                entry.update.apply_parameter(param_target.param)
        for buf, dst in zip(self.buffers, target.buffers, strict=True):
            transfer_(dst, buf.host, non_blocking=non_blocking)

    def install_target(self, target: GroupTarget) -> None:
        """Install already-filled active GPU storage onto the bound module."""
        if target.signature != self.signature:
            raise RuntimeError(
                "Group target layout does not match the active load plan. "
                "Reallocate the target for the current activation plan."
            )
        for entry, param_target in zip(self.entries, target.params, strict=True):
            param = param_target.param
            for parent, leaf in entry.slot.slots:
                _set_param(parent, leaf, param)
        for buf, dst in zip(self.buffers, target.buffers, strict=True):
            for parent, leaf in buf.slots:
                _set_buffer(parent, leaf, dst)


@dataclass(frozen=True, slots=True)
class BoundGroup:
    """One bound resident or offloaded module group with pre-grouped alias slots."""

    module: nn.Module
    weights: tuple[WeightSlot, ...]
    buffers: tuple[BufferSlot, ...]
    weight_by_name: Mapping[str, WeightSlot]
    buffer_by_name: Mapping[str, BufferSlot]

    @classmethod
    def build(
        cls,
        module: nn.Module,
        params: Mapping[str, HostWeight],
        buffers: Mapping[str, HostSource],
    ) -> BoundGroup:
        """Group tied aliases by host identity and pre-resolve module slots."""
        weight_groups: dict[int, tuple[HostWeight, list[str]]] = {}
        for name, host in params.items():
            entry = weight_groups.get(id(host))
            if entry is None:
                weight_groups[id(host)] = (host, [name])
            else:
                entry[1].append(name)

        weight_slots = tuple(
            sorted(
                (
                    WeightSlot(
                        names=tuple(sorted(names)),
                        slots=_resolve_unique_slots(module, names),
                        host=host,
                        resting_param=make_cpu_param(host),
                    )
                    for host, names in weight_groups.values()
                ),
                key=lambda slot: slot.names,
            )
        )

        buffer_groups: dict[int, tuple[HostSource, list[str]]] = {}
        for name, host in buffers.items():
            b_entry = buffer_groups.get(id(host))
            if b_entry is None:
                buffer_groups[id(host)] = (host, [name])
            else:
                b_entry[1].append(name)

        buffer_slots = tuple(
            sorted(
                (
                    BufferSlot(
                        names=tuple(sorted(names)),
                        slots=_resolve_unique_slots(module, names),
                        host=host,
                        resting_tensor=buffer_resting_tensor(host),
                    )
                    for host, names in buffer_groups.values()
                ),
                key=lambda slot: slot.names,
            )
        )

        weight_index = MappingProxyType(
            {name: slot for slot in weight_slots for name in slot.names}
        )
        buffer_index = MappingProxyType(
            {name: slot for slot in buffer_slots for name in slot.names}
        )
        return cls(
            module=module,
            weights=weight_slots,
            buffers=buffer_slots,
            weight_by_name=weight_index,
            buffer_by_name=buffer_index,
        )

    @property
    def has_file_backed(self) -> bool:
        """Whether any managed parameter or buffer in this group is file-backed."""
        return any(is_file_backed(w.host) for w in self.weights) or any(
            isinstance(b.host, FileBackedTensor) for b in self.buffers
        )

    def validate_cpu_activation(self) -> None:
        """Raise if any parameter in this group cannot execute on CPU."""
        for slot in self.weights:
            validate_cpu_activation(slot.host)

    def install_host(self) -> None:
        """Install cached resting host wrappers onto :attr:`module`."""
        for w in self.weights:
            for parent, leaf in w.slots:
                _set_param(parent, leaf, w.resting_param)
        for b in self.buffers:
            for parent, leaf in b.slots:
                _set_buffer(parent, leaf, b.resting_tensor)

    def install_materialized_cpu(
        self,
        param_cache: dict[int, nn.Parameter],
        buffer_cache: dict[int, torch.Tensor],
    ) -> None:
        """Install session-owned materialized CPU tensors, deduped across groups."""
        for w in self.weights:
            key = id(w.host)
            cpu_param = param_cache.get(key)
            if cpu_param is None:
                cpu_param = (
                    materialize_cpu_param(w.host)
                    if is_file_backed(w.host)
                    else w.resting_param
                )
                param_cache[key] = cpu_param
            for parent, leaf in w.slots:
                _set_param(parent, leaf, cpu_param)

        for b in self.buffers:
            key = id(b.host)
            cpu_buf = buffer_cache.get(key)
            if cpu_buf is None:
                cpu_buf = (
                    buffer_materialize_cpu(b.host)
                    if isinstance(b.host, FileBackedTensor)
                    else b.resting_tensor
                )
                buffer_cache[key] = cpu_buf
            for parent, leaf in b.slots:
                _set_buffer(parent, leaf, cpu_buf)

    def resolve_load_plan(
        self,
        overrides: Mapping[str, ParameterOverride] | None = None,
    ) -> GroupLoadPlan:
        """Resolve one immutable activation plan with precomputed signature and bytes."""
        overrides_by_slot: dict[int, ParameterOverride] = {}
        if overrides:
            unknown = sorted(set(overrides) - set(self.weight_by_name))
            if unknown:
                raise ValueError(
                    f"Cannot override unknown parameter names: {_format_names(unknown)}."
                )
            for name, override in overrides.items():
                if not isinstance(override, ParameterOverride):
                    raise ValueError(
                        "Parameter overrides must be ParameterOverride "
                        f"instances; {name!r} has {type(override).__name__}."
                    )
                slot = self.weight_by_name[name]
                key = id(slot)
                prev = overrides_by_slot.get(key)
                if prev is not None and (
                    prev.source is not override.source or prev.update is not override.update
                ):
                    raise ValueError(
                        "Tied parameter aliases cannot use different activation "
                        f"overrides; conflict at {name!r}."
                    )
                overrides_by_slot[key] = override

        entries: list[WeightLoad] = []
        sig_params: list[tuple[tuple[str, ...], tuple[object, ...]]] = []
        gpu_bytes = 0
        for slot in self.weights:
            load = _resolve_weight_load(slot, overrides_by_slot.get(id(slot)))
            if load is None:
                continue
            entries.append(load)
            sig_params.append((slot.names, target_layout(load.source)))
            gpu_bytes += gpu_target_bytes(load.source)

        sig_buffers = tuple((b.names, buffer_target_layout(b.host)) for b in self.buffers)
        gpu_bytes += sum(b.host.nbytes for b in self.buffers)
        return GroupLoadPlan(
            group=self,
            entries=tuple(entries),
            buffers=self.buffers,
            signature=GroupSignature(params=tuple(sig_params), buffers=sig_buffers),
            gpu_bytes=gpu_bytes,
        )


# --- module capture & bind validation ---------------------------------------


def _collect_capture_groups(
    module: nn.Module,
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    params = _named_parameters(module)
    buffers = _named_buffers(module)

    overlap = sorted(params.keys() & buffers.keys())
    if overlap:
        raise ValueError(
            "Module yielded overlapping parameter and buffer name(s): "
            f"{_format_names(overlap)}."
        )

    trainable = sorted(name for name, p in params.items() if p.requires_grad)
    if trainable:
        raise ValueError(
            "Piper Offload is inference-only and requires frozen parameters "
            f"(requires_grad=False); found trainable parameter(s): {_format_names(trainable)}."
        )

    param_groups = group_names(params.keys(), lambda name: param_tensor_id(params[name]))
    buffer_groups = group_names(buffers.keys(), lambda name: buffer_tensor_id(buffers[name]))
    return param_groups, buffer_groups


def capture_module_entries(
    module: nn.Module,
) -> tuple[dict[str, HostWeight], dict[str, HostSource]]:
    """Capture frozen host backing incrementally per alias group and install on ``module``."""
    # Release module parameter/buffer dicts before per-group capture so
    # superseded source wrappers and non-contiguous buffers can free as we go.
    param_groups, buffer_groups = _collect_capture_groups(module)

    host_params: dict[str, HostWeight] = {}
    for names in param_groups:
        host = _capture_one_param_group(module, names)
        for name in names:
            host_params[name] = host

    host_buffers: dict[str, HostSource] = {}
    for names in buffer_groups:
        buf_host = _capture_one_buffer_group(module, names)
        for name in names:
            host_buffers[name] = buf_host

    return host_params, host_buffers


def validate_module_bind(
    host_params: Mapping[str, HostWeight],
    host_buffers: Mapping[str, HostSource],
    module: nn.Module,
) -> None:
    """Validate that ``module`` matches every stored parameter and buffer layout."""
    params = _named_parameters(module)
    buffers = _named_buffers(module)
    _validate_names_present(host_params, host_buffers, params, buffers)

    param_slots: dict[tuple[int, str], tuple[str, HostWeight]] = {}
    for name, host in host_params.items():
        param = params[name]
        if param.requires_grad:
            raise ValueError(f"Param {name!r} must be frozen (requires_grad=False).")
        if not accepts_bind_target(host, param):
            _raise_param_bind_mismatch(name, host, param_representation(param))
        _record_target_slot(param_slots, module, name, host, "Param")

    buffer_slots: dict[tuple[int, str], tuple[str, HostSource]] = {}
    for name, host in host_buffers.items():
        layout = buffer_bind_layout(buffers[name])
        host_layout = buffer_bind_layout(host)
        if layout != host_layout:
            raise ValueError(
                f"Buffer {name!r} layout mismatch: store has "
                f"{host_layout!r}, module has {layout!r}."
            )
        _record_target_slot(buffer_slots, module, name, host, "Buffer")


def unique_cache_bytes(entries: Iterable[HostWeight]) -> int:
    """Sum logical host bytes across deduplicated host weight/buffer objects."""
    seen: set[int] = set()
    total = 0
    for host in entries:
        key = id(host)
        if key not in seen:
            seen.add(key)
            total += weight_cache_bytes(host)
    return total


# --- internal helpers -------------------------------------------------------


def _resolve_unique_slots(
    module: nn.Module,
    names: Sequence[str],
) -> tuple[tuple[nn.Module, str], ...]:
    seen: set[tuple[int, str]] = set()
    slots: list[tuple[nn.Module, str]] = []
    for name in names:
        parent, leaf = resolve_parent_leaf(module, name)
        key = (id(parent), leaf)
        if key not in seen:
            seen.add(key)
            slots.append((parent, leaf))
    return tuple(slots)


def _resolve_weight_load(
    slot: WeightSlot,
    override: ParameterOverride | None,
) -> WeightLoad | None:
    base = slot.host
    if override is None:
        return None if is_meta_weight(base) else WeightLoad(slot, base)

    name = slot.names[0]
    source = override.source
    if source is None:
        if is_meta_weight(base):
            raise ValueError(
                f"Meta parameter {name!r} requires a physical replacement source."
            )
        source = base
    elif not is_host_weight(source):
        raise ValueError(
            f"Parameter load source for {name!r} must be a valid host weight; "
            f"got {type(source).__name__}."
        )
    if is_meta_weight(source):
        raise ValueError(
            f"Parameter load source for {name!r} must own physical storage."
        )
    source_shape = logical_shape(source)
    base_shape = logical_shape(base)
    if source_shape != base_shape:
        raise ValueError(
            f"Parameter load source shape mismatch for {name!r}: source has "
            f"{source_shape}, model slot has {base_shape}."
        )
    return WeightLoad(slot, source, override.update)


def _capture_one_param_group(module: nn.Module, names: tuple[str, ...]) -> HostWeight:
    parent, leaf = resolve_parent_leaf(module, names[0])
    source = parent._parameters[leaf]
    if source is None:
        raise RuntimeError(f"Parameter {names[0]!r} is unexpectedly missing.")
    del parent
    host = capture_host_param(source)
    del source
    cpu_param = make_cpu_param(host)
    for name in names:
        target_parent, target_leaf = resolve_parent_leaf(module, name)
        _set_param(target_parent, target_leaf, cpu_param)
    return host


def _capture_one_buffer_group(module: nn.Module, names: tuple[str, ...]) -> HostSource:
    parent, leaf = resolve_parent_leaf(module, names[0])
    source = parent._buffers[leaf]
    if source is None:
        raise RuntimeError(f"Buffer {names[0]!r} is unexpectedly missing.")
    del parent
    host = capture_host_buffer(source)
    del source
    for name in names:
        target_parent, target_leaf = resolve_parent_leaf(module, name)
        persistent = target_leaf not in target_parent._non_persistent_buffers_set
        target_parent.register_buffer(target_leaf, host, persistent=persistent)
    return host


def _record_target_slot[HostT](
    owners: dict[tuple[int, str], tuple[str, HostT]],
    module: nn.Module,
    name: str,
    host: HostT,
    kind: str,
) -> None:
    parent, leaf = resolve_parent_leaf(module, name)
    slot = (id(parent), leaf)
    existing = owners.get(slot)
    if existing is not None and existing[1] is not host:
        raise ValueError(
            f"{kind}s {existing[0]!r} and {name!r} share the same target "
            f"module slot but map to distinct store {kind.lower()}s."
        )
    owners[slot] = (name, host)


def _raise_param_bind_mismatch(
    name: str,
    host: HostWeight,
    representation: torch.Tensor,
) -> NoReturn:
    if is_meta_weight(host):
        host_tensor = cast(torch.Tensor, host)
        if (
            type(representation) is not torch.Tensor
            or not representation.is_meta
            or representation.layout is not torch.strided
        ):
            raise ValueError(
                f"Param {name!r} meta layout mismatch: store requires a "
                "plain strided meta tensor, module has "
                f"type={type(representation).__name__}, "
                f"device={representation.device}, layout={representation.layout}."
            )
        raise ValueError(
            f"Param {name!r} meta layout mismatch: store has "
            f"shape={tuple(host_tensor.shape)}, dtype={host_tensor.dtype}, "
            f"stride={host_tensor.stride()}, "
            f"storage_offset={host_tensor.storage_offset()}, "
            f"module has type={type(representation).__name__}, "
            f"device={representation.device}, shape={tuple(representation.shape)}, "
            f"dtype={representation.dtype}, stride={representation.stride()}, "
            f"storage_offset={representation.storage_offset()}."
        )
    raise ValueError(
        f"Param {name!r} layout mismatch: store has {target_layout(host)!r}, "
        f"module has type={type(representation).__name__}, "
        f"shape={tuple(representation.shape)}, dtype={representation.dtype}, "
        f"device={representation.device}, layout={representation.layout}."
    )


def _validate_names_present(
    host_params: Mapping[str, HostWeight],
    host_buffers: Mapping[str, HostSource],
    params: Mapping[str, nn.Parameter],
    buffers: Mapping[str, torch.Tensor],
) -> None:
    missing_params = sorted(set(host_params) - set(params))
    missing_buffers = sorted(set(host_buffers) - set(buffers))
    if not missing_params and not missing_buffers:
        return
    details = []
    if missing_params:
        details.append(f"params {_format_names(missing_params)}")
    if missing_buffers:
        details.append(f"buffers {_format_names(missing_buffers)}")
    raise ValueError(f"Module is missing host names: {'; '.join(details)}.")


def _named_parameters(module: nn.Module) -> dict[str, nn.Parameter]:
    return _unique_name_dict(module.named_parameters(remove_duplicate=False))


def _named_buffers(module: nn.Module) -> dict[str, torch.Tensor]:
    return _unique_name_dict(module.named_buffers(remove_duplicate=False))


def _unique_name_dict[NamedT](
    items: Iterable[tuple[str, NamedT]],
) -> dict[str, NamedT]:
    values: dict[str, NamedT] = {}
    for name, value in items:
        if name in values:
            raise ValueError(f"Module yielded duplicate name {name!r}.")
        values[name] = value
    return values


def _set_param(parent: nn.Module, leaf: str, param: nn.Parameter) -> None:
    if leaf not in parent._parameters:
        raise RuntimeError(f"Parameter {leaf!r} is unexpectedly missing.")
    parent._parameters[leaf] = param


def _set_buffer(parent: nn.Module, leaf: str, tensor: torch.Tensor) -> None:
    if leaf not in parent._buffers:
        raise RuntimeError(f"Buffer {leaf!r} is unexpectedly missing.")
    parent._buffers[leaf] = tensor


def _format_names(names: Iterable[str]) -> str:
    return ", ".join(repr(name) for name in names)


__all__ = [
    "BoundGroup",
    "BufferSlot",
    "GroupLoadPlan",
    "GroupSignature",
    "GroupTarget",
    "ParameterOverride",
    "ParameterTransform",
    "WeightLoad",
    "WeightSlot",
    "capture_module_entries",
    "unique_cache_bytes",
    "validate_module_bind",
]
