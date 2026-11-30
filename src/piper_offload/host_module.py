"""Name-based host module store and instance primitives.

This module supports sharing one CPU/file cache across multiple concrete model
instances. Names are the durable relationship between a store and an instance.
"""

from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NoReturn, Protocol, Self, cast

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
    buffer_tensor_id,
    capture_host_buffer,
    capture_host_param,
    copy_to_gpu,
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
    weight_cache_bytes,
)
from .file_tensor import FileBackedTensor
from .module_names import group_names, resolve_parent_leaf
from .pin_manager import HostSource, transfer_


class ParameterTransform(Protocol):
    """Internal contract for activation-scoped parameter updates."""

    def validate_parameter(self, param: nn.Parameter) -> None:
        """Validate ``param`` and prepare any reusable execution state."""
        ...

    def validate_host_param(self, host: HostWeight) -> None:
        """Validate bound host weight state without reading file backing."""
        ...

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
class ParameterLoad:
    """Resolved source and optional update for one active parameter."""

    source: HostWeight
    update: ParameterTransform | None = None


@dataclass(slots=True)
class HostBufferTarget:
    """Active tensor storage for one host buffer backing."""

    tensor: torch.Tensor


@dataclass(slots=True)
class HostModuleTarget:
    """Name-keyed active storage for a :class:`HostModuleStore`.

    Targets may contain the whole store or a validated subset of it.
    Names mapped to the same host object also point at the same
    target object.
    """

    param_targets: dict[str, HostParamTarget]
    buffer_targets: dict[str, HostBufferTarget]


@dataclass(slots=True)
class HostModuleStore:
    """Host backing bytes for one module layout.

    ``params`` and ``buffers`` are keyed by PyTorch logical names from
    ``named_parameters(remove_duplicate=False)`` and
    ``named_buffers(remove_duplicate=False)``. Selected names sharing
    storage point at the same host object.
    """

    params: dict[str, HostWeight]
    buffers: dict[str, HostSource]

    @classmethod
    def from_module(
        cls,
        module: nn.Module,
        *,
        include_param_names: Iterable[str] | None = None,
        include_buffer_names: Iterable[str] | None = None,
    ) -> Self:
        """Capture host backing and install it on the source module."""
        store, _ = cls.capture(
            module,
            include_param_names=include_param_names,
            include_buffer_names=include_buffer_names,
        )
        return store

    @classmethod
    def capture(
        cls,
        module: nn.Module,
        *,
        include_param_names: Iterable[str] | None = None,
        include_buffer_names: Iterable[str] | None = None,
    ) -> tuple[Self, HostModuleInstance]:
        """Capture host backing incrementally per alias group and install it."""
        param_groups, buffer_groups = _collect_capture_groups(
            module,
            include_param_names=include_param_names,
            include_buffer_names=include_buffer_names,
        )
        host_params = _capture_install_param_groups(module, param_groups)
        host_buffers = _capture_install_buffer_groups(module, buffer_groups)
        store = cls(params=host_params, buffers=host_buffers)
        instance = HostModuleInstance(
            module=module,
            params=store.params,
            buffers=store.buffers,
        )
        return store, instance

    @property
    def cache_bytes(self) -> int:
        return _unique_param_cache_bytes(self.params) + _unique_buffer_cache_bytes(self.buffers)

    def _validate_bind(self, module: nn.Module) -> None:
        """Validate that ``module`` is structurally and layout-compatible with this store."""
        _validate_module_bind(self.params, self.buffers, module)

    def bind(self, module: nn.Module) -> HostModuleInstance:
        """Validate a compatible module and install this store's backing on it."""
        self._validate_bind(module)
        return self._install(module)

    def _install(self, module: nn.Module) -> HostModuleInstance:
        instance = HostModuleInstance(
            module=module,
            params=self.params,
            buffers=self.buffers,
        )
        instance.install_host()
        return instance


@dataclass(slots=True)
class HostModuleInstance:
    """One concrete module bound to host parameter and buffer backings.

    Owns the :class:`nn.Module` whose managed params and buffers are backed by
    this instance's host bytes. :meth:`resolve_load_plan` combines
    activation-scoped overrides with immutable model backing; the resulting plan
    owns target allocation and loading. :meth:`install_host` restores the host
    bytes onto :attr:`module`.
    """

    module: nn.Module
    params: Mapping[str, HostWeight]
    buffers: Mapping[str, HostSource]
    _param_slots: dict[str, tuple[nn.Module, str]] | None = field(
        default=None, init=False, repr=False, compare=False,
    )
    _buffer_slots: dict[str, tuple[nn.Module, str]] | None = field(
        default=None, init=False, repr=False, compare=False,
    )
    _host_param_install: tuple[tuple[nn.Module, str, nn.Parameter], ...] | None = field(
        default=None, init=False, repr=False, compare=False,
    )
    _host_buffer_install: tuple[tuple[nn.Module, str, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    def _resolved_param_slots(self) -> dict[str, tuple[nn.Module, str]]:
        slots = self._param_slots
        if slots is None:
            slots = {name: resolve_parent_leaf(self.module, name) for name in self.params}
            self._param_slots = slots
        return slots

    def _resolved_buffer_slots(self) -> dict[str, tuple[nn.Module, str]]:
        slots = self._buffer_slots
        if slots is None:
            slots = {name: resolve_parent_leaf(self.module, name) for name in self.buffers}
            self._buffer_slots = slots
        return slots

    def _resolved_host_param_install(self) -> tuple[tuple[nn.Module, str, nn.Parameter], ...]:
        install = self._host_param_install
        if install is None:
            param_slots = self._resolved_param_slots()
            by_host: dict[int, nn.Parameter] = {}
            entries: list[tuple[nn.Module, str, nn.Parameter]] = []
            for name, host in self.params.items():
                cpu_param = by_host.get(id(host))
                if cpu_param is None:
                    cpu_param = make_cpu_param(host)
                    by_host[id(host)] = cpu_param
                parent, leaf = param_slots[name]
                entries.append((parent, leaf, cpu_param))
            install = tuple(entries)
            self._host_param_install = install
        return install

    def _resolved_host_buffer_install(self) -> tuple[tuple[nn.Module, str, torch.Tensor], ...]:
        install = self._host_buffer_install
        if install is None:
            buffer_slots = self._resolved_buffer_slots()
            by_host: dict[int, torch.Tensor] = {}
            entries: list[tuple[nn.Module, str, torch.Tensor]] = []
            for name, host in self.buffers.items():
                tensor = by_host.get(id(host))
                if tensor is None:
                    tensor = buffer_resting_tensor(host)
                    by_host[id(host)] = tensor
                parent, leaf = buffer_slots[name]
                entries.append((parent, leaf, tensor))
            install = tuple(entries)
            self._host_buffer_install = install
        return install

    def install_host(self) -> None:
        """Install resting host representations onto :attr:`module`'s attributes.

        Pure CPU repoint: reuses per-instance resting wrappers (deduped by
        ``id(host)`` so tied names share one wrapper, keeping file-backed state
        resting on ``meta``) and pre-resolved module slots. Mutates
        :attr:`module` in place.
        """
        for parent, leaf, param in self._resolved_host_param_install():
            _set_param(parent, leaf, param)
        for parent, leaf, tensor in self._resolved_host_buffer_install():
            _set_buffer(parent, leaf, tensor)

    def install_materialized_cpu(
        self,
        param_cache: dict[int, nn.Parameter],
        buffer_cache: dict[int, torch.Tensor],
    ) -> None:
        """Install session-owned materialized CPU params/buffers onto :attr:`module`.

        Deduplicates by ``id(host)`` via the caller's session caches so tied
        aliases stay aliased without caching transient CPU reads inside this
        instance.
        """
        param_slots = self._resolved_param_slots()
        for name, host in self.params.items():
            key = id(host)
            cpu_param = param_cache.get(key)
            if cpu_param is None:
                cpu_param = (
                    materialize_cpu_param(host)
                    if is_file_backed(host)
                    else make_cpu_param(host)
                )
                param_cache[key] = cpu_param
            parent, leaf = param_slots[name]
            _set_param(parent, leaf, cpu_param)

        buffer_slots = self._resolved_buffer_slots()
        for name, host in self.buffers.items():
            key = id(host)
            cpu_buffer = buffer_cache.get(key)
            if cpu_buffer is None:
                cpu_buffer = (
                    buffer_materialize_cpu(host)
                    if isinstance(host, FileBackedTensor)
                    else buffer_resting_tensor(host)
                )
                buffer_cache[key] = cpu_buffer
            parent, leaf = buffer_slots[name]
            _set_buffer(parent, leaf, cpu_buffer)

    def install_target(self, target: HostModuleTarget) -> None:
        """Install already-filled active storage without copying into it."""
        _validate_target_names_known(self.params, self.buffers, target)
        if target.param_targets:
            param_slots = self._resolved_param_slots()
            for name, param_target in target.param_targets.items():
                parent, leaf = param_slots[name]
                _set_param(parent, leaf, param_target.param)
        if target.buffer_targets:
            buffer_slots = self._resolved_buffer_slots()
            for name, buffer_target in target.buffer_targets.items():
                parent, leaf = buffer_slots[name]
                _set_buffer(parent, leaf, buffer_target.tensor)

    def resolve_load_plan(
        self,
        overrides: Mapping[str, ParameterOverride] | None = None,
    ) -> HostModuleLoadPlan:
        """Resolve one immutable activation plan against model alias groups."""
        selected = {} if overrides is None else dict(overrides)
        unknown = sorted(set(selected) - set(self.params))
        if unknown:
            raise ValueError(
                f"Cannot override unknown parameter names: {_format_names(unknown)}."
            )

        overrides_by_host: dict[int, ParameterOverride] = {}
        for name, override in selected.items():
            if not isinstance(override, ParameterOverride):
                raise ValueError(
                    "Parameter overrides must be ParameterOverride "
                    f"instances; {name!r} has {type(override).__name__}."
                )
            key = id(self.params[name])
            previous = overrides_by_host.get(key)
            if previous is not None and not _same_load_override(previous, override):
                raise ValueError(
                    "Tied parameter aliases cannot use different activation "
                    f"overrides; conflict at {name!r}."
                )
            overrides_by_host[key] = override

        loads_by_host: dict[int, ParameterLoad | None] = {}
        parameters: dict[str, ParameterLoad] = {}
        for name, base in self.params.items():
            key = id(base)
            if key not in loads_by_host:
                override = overrides_by_host.get(key)
                loads_by_host[key] = _resolve_parameter_load(name, base, override)
            load = loads_by_host[key]
            if load is not None:
                parameters[name] = load
        return HostModuleLoadPlan(self, parameters)


@dataclass(frozen=True, slots=True, init=False)
class HostModuleLoadPlan:
    """Resolved parameter loads for one module activation.

    The bound instance retains model-name and alias ownership. This plan owns
    only the activation's effective sources and updates, so target allocation,
    copying, and mutation all consume the same immutable description.
    """

    instance: HostModuleInstance
    loads: Mapping[str, ParameterLoad]

    def __init__(
        self,
        instance: HostModuleInstance,
        loads: Mapping[str, ParameterLoad],
    ) -> None:
        selected = dict(loads)
        unknown = sorted(set(selected) - set(instance.params))
        if unknown:
            raise ValueError(
                f"Parameter load plan contains unknown names: {_format_names(unknown)}."
            )
        for name, load in selected.items():
            if not isinstance(load, ParameterLoad):
                raise ValueError(
                    "Resolved parameter loads must be ParameterLoad instances; "
                    f"{name!r} has {type(load).__name__}."
                )
        _validate_alias_loads(instance.params, selected)
        object.__setattr__(self, "instance", instance)
        object.__setattr__(self, "loads", MappingProxyType(selected))

    @property
    def sources(self) -> dict[str, HostWeight]:
        """Effective source backing for every parameter loaded by this plan."""
        return {name: load.source for name, load in self.loads.items()}

    def storage_tensors(self) -> Iterator[HostSource]:
        """Host transfer sources without alias deduplication.

        Replacements supersede base sources; the pin manager deduplicates
        aliases and whole storage allocations.
        """
        for load in self.loads.values():
            yield from storage_sources(load.source)
            if load.update is not None:
                yield from load.update.storage_tensors()
        yield from self.instance.buffers.values()

    def allocate_target(
        self,
        device: torch.device,
        *,
        buffer_names: Iterable[str] | None = None,
    ) -> HostModuleTarget:
        """Allocate target storage from this plan's effective sources."""
        _validate_cuda_device(device)
        params = self.sources
        buffers = _select_known_names(self.instance.buffers, buffer_names)
        # Active CUDA targets across resident and offloaded residency modes
        # must stay non-inference tensors so refills, merges, and wrapper
        # reconstruction work regardless of the caller's inference_mode context.
        with torch.inference_mode(False):
            return HostModuleTarget(
                param_targets=_allocate_param_targets(
                    params,
                    _items_for_names(self.instance.params, params),
                    device,
                ),
                buffer_targets=_allocate_buffer_targets(buffers, device),
            )

    def load_to_target(
        self,
        target: HostModuleTarget,
        *,
        non_blocking: bool = False,
    ) -> None:
        """Load this plan into ``target`` and install it on the module."""
        self.copy_to_target(target, non_blocking=non_blocking)
        self.instance.install_target(target)

    def copy_to_target(
        self,
        target: HostModuleTarget,
        *,
        non_blocking: bool = False,
    ) -> None:
        """Copy sources, apply updates, and leave module registries untouched."""
        instance = self.instance
        _validate_target_names_known(instance.params, instance.buffers, target)
        _load_params_to_target(
            self.loads,
            target.param_targets,
            non_blocking=non_blocking,
        )
        _copy_buffers_to_target(
            instance.buffers,
            target.buffer_targets,
            non_blocking=non_blocking,
        )


def _collect_capture_groups(
    module: nn.Module,
    *,
    include_param_names: Iterable[str] | None = None,
    include_buffer_names: Iterable[str] | None = None,
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    all_params = _named_parameters(module)
    params = _select_known_names(all_params, include_param_names)
    all_buffers = _named_buffers(module)
    buffers = _select_known_names(all_buffers, include_buffer_names)

    trainable = sorted(name for name, p in params.items() if p.requires_grad)
    if trainable:
        raise ValueError(
            "Piper Offload is inference-only and requires frozen parameters "
            f"(requires_grad=False); found trainable parameter(s): {_format_names(trainable)}."
        )

    param_groups = group_names(params.keys(), lambda name: param_tensor_id(params[name]))
    buffer_groups = group_names(buffers.keys(), lambda name: buffer_tensor_id(buffers[name]))
    return param_groups, buffer_groups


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


def _capture_install_param_groups(
    module: nn.Module,
    groups: Sequence[tuple[str, ...]],
) -> dict[str, HostWeight]:
    host_by_name: dict[str, HostWeight] = {}
    for names in groups:
        host = _capture_one_param_group(module, names)
        for name in names:
            host_by_name[name] = host
    return host_by_name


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


def _capture_install_buffer_groups(
    module: nn.Module,
    groups: Sequence[tuple[str, ...]],
) -> dict[str, HostSource]:
    host_by_name: dict[str, HostSource] = {}
    for names in groups:
        host = _capture_one_buffer_group(module, names)
        for name in names:
            host_by_name[name] = host
    return host_by_name


def _select_known_names[NamedT](
    items: Mapping[str, NamedT],
    names: Iterable[str] | None,
) -> dict[str, NamedT]:
    if names is None:
        return dict(items)

    included = set(names)
    missing = sorted(included - set(items))
    if missing:
        raise ValueError(f"Cannot select unknown names: {_format_names(missing)}.")
    return {name: value for name, value in items.items() if name in included}


def _items_for_names[NamedT](
    items: Mapping[str, NamedT],
    names: Iterable[str],
) -> dict[str, NamedT]:
    included = set(names)
    return {name: value for name, value in items.items() if name in included}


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


def _validate_module_bind(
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


def _validate_target_names_known(
    params: Mapping[str, HostWeight],
    buffers: Mapping[str, HostSource],
    target: HostModuleTarget,
) -> None:
    if all(name in params for name in target.param_targets) and all(
        name in buffers for name in target.buffer_targets
    ):
        return
    extra_params = sorted(set(target.param_targets) - set(params))
    extra_buffers = sorted(set(target.buffer_targets) - set(buffers))

    details = []
    if extra_params:
        details.append(f"params {_format_names(extra_params)}")
    if extra_buffers:
        details.append(f"buffers {_format_names(extra_buffers)}")
    raise ValueError(f"HostModuleTarget contains entries outside the store: {'; '.join(details)}.")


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


def _same_load_override(
    left: ParameterOverride,
    right: ParameterOverride,
) -> bool:
    return left.source is right.source and left.update is right.update


def _resolve_parameter_load(
    name: str,
    base: HostWeight,
    override: ParameterOverride | None,
) -> ParameterLoad | None:
    if override is None:
        return None if is_meta_weight(base) else ParameterLoad(base)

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
    return ParameterLoad(source, override.update)


def _validate_alias_loads(
    identities: Mapping[str, HostWeight],
    loads: Mapping[str, ParameterLoad],
) -> None:
    by_identity: dict[int, ParameterLoad] = {}
    for name, load in loads.items():
        key = id(identities[name])
        previous = by_identity.get(key)
        if previous is not None and (
            previous.source is not load.source or previous.update is not load.update
        ):
            raise ValueError(
                "Tied parameter aliases cannot resolve to different loads; "
                f"conflict at {name!r}."
            )
        by_identity[key] = load


def _allocate_param_targets(
    params: Mapping[str, HostWeight],
    identities: Mapping[str, HostWeight],
    device: torch.device,
) -> dict[str, HostParamTarget]:
    targets_by_host_id: dict[int, HostParamTarget] = {}
    targets_by_name: dict[str, HostParamTarget] = {}
    for name, host in params.items():
        key = id(identities[name])
        target = targets_by_host_id.get(key)
        if target is None:
            target = alloc_gpu_target(host, device)
            targets_by_host_id[key] = target
        targets_by_name[name] = target
    return targets_by_name


def _validate_cuda_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise ValueError(f"HostModuleTarget requires a CUDA device; got {device}.")


def _allocate_buffer_targets(
    buffers: Mapping[str, HostSource],
    device: torch.device,
) -> dict[str, HostBufferTarget]:
    targets_by_host_id: dict[int, HostBufferTarget] = {}
    targets_by_name: dict[str, HostBufferTarget] = {}
    for name, host in buffers.items():
        key = id(host)
        target = targets_by_host_id.get(key)
        if target is None:
            target = HostBufferTarget(tensor=buffer_allocate_gpu(host, device))
            targets_by_host_id[key] = target
        targets_by_name[name] = target
    return targets_by_name


def _load_params_to_target(
    loads: Mapping[str, ParameterLoad],
    targets: Mapping[str, HostParamTarget],
    *,
    non_blocking: bool,
) -> None:
    if not targets:
        return
    copied: set[int] = set()
    for name, load in loads.items():
        target = targets.get(name)
        if target is None:
            continue
        key = id(target)
        if key in copied:
            continue
        _load_param_target(load, target, non_blocking=non_blocking)
        copied.add(key)


def _load_param_target(
    load: ParameterLoad,
    target: HostParamTarget,
    *,
    non_blocking: bool,
) -> None:
    """Copy one source and immediately apply its optional update."""
    source = load.source
    if target_layout(source) != target.target_layout:
        raise RuntimeError(
            "Parameter target layout does not match the active load source. "
            "Reallocate the target for the current activation plan."
        )
    copy_to_gpu(source, target, non_blocking=non_blocking)
    if load.update is not None:
        load.update.apply_parameter(target.param)


def _copy_buffers_to_target(
    buffers: Mapping[str, HostSource],
    targets: Mapping[str, HostBufferTarget],
    *,
    non_blocking: bool,
) -> None:
    if not targets:
        return
    copied: set[int] = set()
    for name, host in buffers.items():
        target = targets.get(name)
        if target is None:
            continue
        key = id(host)
        if key in copied:
            continue
        transfer_(target.tensor, host, non_blocking=non_blocking)
        copied.add(key)


def install_parameters(
    module: nn.Module,
    materialized_params: Mapping[str, nn.Parameter],
) -> None:
    """Install frozen parameter wrappers into ``module``'s registry."""
    for name, materialized in materialized_params.items():
        parent, leaf = resolve_parent_leaf(module, name)
        _set_param(parent, leaf, materialized)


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


def _unique_param_cache_bytes(items: Mapping[str, HostWeight]) -> int:
    total = 0
    seen: set[int] = set()
    for value in items.values():
        key = id(value)
        if key in seen:
            continue
        seen.add(key)
        total += weight_cache_bytes(value)
    return total


def _unique_buffer_cache_bytes(items: Mapping[str, HostSource]) -> int:
    total = 0
    seen: set[int] = set()
    for value in items.values():
        key = id(value)
        if key in seen:
            continue
        seen.add(key)
        total += value.nbytes
    return total


def _format_names(names: Iterable[str]) -> str:
    return ", ".join(repr(name) for name in names)


__all__ = [
    "HostBufferTarget",
    "HostModuleInstance",
    "HostModuleLoadPlan",
    "HostModuleStore",
    "HostModuleTarget",
    "HostParamTarget",
    "ParameterLoad",
    "ParameterOverride",
]
