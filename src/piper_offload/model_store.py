"""Reusable topology-free host backing store for frozen models."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self, cast

import torch

from . import tensor_adapter_registry as _registry
from .checkpoint import GgufEntry
from .dtensor_adapter import DTensorAdapter
from .entries import QuantizedEntry, TrellisEntry
from .file_tensor import FileTensor
from .gguf_adapter import GgufAdapter
from .host_buffer import HostBuffer
from .host_module import HostModuleStore
from .host_param import HostParam
from .model_offloader import ModelOffloader
from .model_partition import _bind_module_store, reserve_shell
from .offload_config import OffloadConfig, resolve_offload_config
from .piper_quantized_adapter import PiperQuantizedAdapter, _PiperQuantizedMeta
from .structured_adapter import StructuredHost
from .tensor_adapters import RegularAdapter, metadata_key, optional_tensor_id
from .trellis_adapter import TrellisAdapter

type ModelEntry = torch.Tensor | FileTensor | QuantizedEntry | TrellisEntry | GgufEntry


@dataclass(frozen=True, slots=True)
class EntrySchema:
    """Metadata schema describing one stored parameter or buffer entry."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    cache_bytes: int
    representation: str


_ADAPTER_REPRESENTATIONS: dict[type[object], str] = {
    RegularAdapter: "tensor",
    TrellisAdapter: "TrellisParameter",
    GgufAdapter: "GgufParameter",
    DTensorAdapter: "DTensor",
}


def _representation_name(host: HostParam) -> str:
    if host.is_meta:
        return "meta"
    adapter = host.adapter
    if isinstance(adapter, PiperQuantizedAdapter):
        meta = cast(_PiperQuantizedMeta, cast(StructuredHost[Any], host.host_state).meta)
        return meta.wrapper_type.__name__
    return _ADAPTER_REPRESENTATIONS.get(type(adapter), type(adapter).__name__)


def _tensor_entry_identity(entry: torch.Tensor) -> tuple[object, ...] | None:
    if entry.requires_grad:
        raise ValueError("ModelStore entries must be frozen (requires_grad=False).")
    if entry.is_meta or entry.numel() == 0:
        return ("entry-param-id", id(entry)) if isinstance(entry, torch.nn.Parameter) else None
    try:
        return ("entry-tensor", _registry.tensor_id(_registry.param_representation(entry)))
    except NotImplementedError:
        return None


def _entry_identity(entry: ModelEntry) -> tuple[object, ...] | None:
    if isinstance(entry, FileTensor):
        return ("entry-file", optional_tensor_id(entry))
    if isinstance(entry, QuantizedEntry):
        return (
            "entry-quantized",
            entry.wrapper_type,
            tuple((key, optional_tensor_id(val)) for key, val in sorted(entry.storage.items())),
            tuple((key, metadata_key(val)) for key, val in sorted(entry.metadata.items())),
            entry.shape,
        )
    if isinstance(entry, TrellisEntry):
        return (
            "entry-trellis",
            optional_tensor_id(entry.bitstreams),
            optional_tensor_id(entry.block_scales),
            optional_tensor_id(entry.scale),
            optional_tensor_id(entry.act_per_tensor_scale),
            optional_tensor_id(entry.row_widths),
            entry.block_size,
            entry.group_size,
            entry.dtype,
            entry.shape,
        )
    if isinstance(entry, GgufEntry):
        return (
            "entry-gguf",
            optional_tensor_id(entry.data),
            entry.quant_type,
            entry.logical_shape,
        )
    if isinstance(entry, torch.Tensor):
        return _tensor_entry_identity(entry)
    raise TypeError(
        "Expected torch.Tensor, FileTensor, QuantizedEntry, TrellisEntry, or "
        f"GgufEntry; got {type(entry).__name__}."
    )


@dataclass(frozen=True, slots=True)
class ModelStore:
    """Reusable frozen host storage captured once and bindable across shells.

    ``ModelStore`` holds either a module-captured :class:`HostModuleStore`
    (:meth:`from_module`) or a flat entry mapping (:meth:`from_entries`) with no
    block-streaming topology or execution config baked in. Callers can bind
    one store to one or more structurally compatible models with independent
    :class:`~piper_offload.offload_config.OffloadConfig` instances via
    :meth:`bind`, sharing host backing (including handle-free :class:`FileTensor`
    references) without duplicating CPU memory.
    """

    _module_store: HostModuleStore | None = None
    _entries: Mapping[str, HostParam] | None = None

    def __post_init__(self) -> None:
        if (self._module_store is None) == (self._entries is None):
            raise ValueError(
                "ModelStore requires exactly one of _module_store or _entries."
            )

    @classmethod
    def from_module(cls, model: torch.nn.Module) -> Self:
        """Capture frozen parameters and registered buffers from ``model``.

        Requires ``requires_grad=False`` on every parameter before mutating
        host state and transfers ownership of compatible CPU allocations while
        preserving checkpoint file mappings.
        """
        with reserve_shell(model):
            store = HostModuleStore.from_module(model)
        if not store.params and not store.buffers:
            raise ValueError(
                "Offloading requires at least one parameter or registered buffer to manage."
            )
        return cls(_module_store=store)

    @classmethod
    def from_entries(cls, entries: Mapping[str, ModelEntry]) -> Self:
        """Build a handle-free store from flat parameter/buffer entries without disk I/O."""
        if not isinstance(entries, Mapping):
            raise TypeError(
                f"ModelStore.from_entries requires a mapping; got {type(entries).__name__}."
            )
        if not entries:
            raise ValueError(
                "Offloading requires at least one parameter or buffer entry to manage."
            )
        # Resolve entry identities across the whole mapping before capture can
        # repoint normalized nn.Parameter.data storage and alter later keys.
        resolved: list[tuple[str, ModelEntry, tuple[object, ...] | None]] = []
        for name, entry in entries.items():
            if not isinstance(name, str) or not name:
                raise ValueError("ModelStore entry names must be non-empty strings.")
            resolved.append((name, entry, _entry_identity(entry)))
        hosts_by_identity: dict[tuple[object, ...], HostParam] = {}
        captured: dict[str, HostParam] = {}
        for name, entry, identity in resolved:
            if identity is not None and identity in hosts_by_identity:
                captured[name] = hosts_by_identity[identity]
                continue
            host = HostParam.from_entry(entry)
            if identity is not None:
                hosts_by_identity[identity] = host
            captured[name] = host
        return cls(_entries=MappingProxyType(captured))

    @property
    def entry_names(self) -> frozenset[str]:
        """All managed entry names in this store (parameters and buffers combined)."""
        if self._entries is not None:
            return frozenset(self._entries)
        assert self._module_store is not None
        return frozenset(self._module_store.params) | frozenset(self._module_store.buffers)

    @property
    def param_names(self) -> frozenset[str]:
        """Managed parameter names in this module-captured store."""
        if self._module_store is None:
            raise ValueError(
                "ModelStore.from_entries() stores classify parameters and buffers "
                "at bind(); inspect entry_names, schema(), or the bound "
                "ModelOffloader.param_names instead."
            )
        return frozenset(self._module_store.params)

    @property
    def buffer_names(self) -> frozenset[str]:
        """Managed buffer names in this module-captured store."""
        if self._module_store is None:
            raise ValueError(
                "ModelStore.from_entries() stores classify parameters and buffers "
                "at bind(); inspect entry_names, schema(), or the bound "
                "ModelOffloader.buffer_names instead."
            )
        return frozenset(self._module_store.buffers)

    def schema(self) -> dict[str, EntrySchema]:
        """Return per-entry metadata schema without reading file payloads."""
        if self._entries is not None:
            return {
                name: EntrySchema(
                    shape=host.logical_shape,
                    dtype=host.compute_dtype,
                    cache_bytes=host.cache_bytes,
                    representation=_representation_name(host),
                )
                for name, host in self._entries.items()
            }
        assert self._module_store is not None
        result = {
            name: EntrySchema(
                shape=host.logical_shape,
                dtype=host.compute_dtype,
                cache_bytes=host.cache_bytes,
                representation=_representation_name(host),
            )
            for name, host in self._module_store.params.items()
        }
        for name, buf in self._module_store.buffers.items():
            rep = "meta" if isinstance(buf.tensor, torch.Tensor) and buf.tensor.is_meta else "tensor"
            result[name] = EntrySchema(
                shape=buf.shape,
                dtype=buf.dtype,
                cache_bytes=buf.cache_bytes,
                representation=rep,
            )
        return result

    @property
    def cache_bytes(self) -> int:
        """Total unique host-backing bytes held by this store."""
        if self._module_store is not None:
            return self._module_store.cache_bytes
        assert self._entries is not None
        seen: set[int] = set()
        total = 0
        for host in self._entries.values():
            key = id(host)
            if key not in seen:
                seen.add(key)
                total += host.cache_bytes
        return total

    def _resolve_store_for_bind(self, model: torch.nn.Module) -> HostModuleStore:
        if self._module_store is not None:
            return self._module_store
        assert self._entries is not None
        param_names = {name for name, _ in model.named_parameters(remove_duplicate=False)}
        buffer_names = {name for name, _ in model.named_buffers(remove_duplicate=False)}
        params: dict[str, HostParam] = {}
        buffers: dict[str, HostBuffer] = {}
        buffers_by_host_id: dict[int, HostBuffer] = {}
        for name, host in self._entries.items():
            if name in buffer_names and name not in param_names:
                if host.is_meta or not isinstance(host.adapter, RegularAdapter):
                    raise ValueError(
                        f"Buffer {name!r} requires a plain physical tensor or FileTensor; "
                        f"got {type(host.adapter).__name__} (is_meta={host.is_meta})."
                    )
                buf = buffers_by_host_id.get(id(host))
                if buf is None:
                    buf = HostBuffer.from_source(RegularAdapter.host_data(host.host_state))
                    buffers_by_host_id[id(host)] = buf
                buffers[name] = buf
            else:
                params[name] = host
        return HostModuleStore(params=params, buffers=buffers)

    def bind(
        self,
        model: torch.nn.Module,
        config: OffloadConfig | None = None,
    ) -> ModelOffloader:
        """Validate ``model`` and bind this store under ``config``.

        Preflight validations check every managed parameter, buffer, offload
        path, cross-group tie rule, target slot conflict, and exclusive live
        shell ownership before installation mutates ``model``. If an unexpected
        error occurs partway through host installation, discard that target
        shell and bind a fresh one.

        ``model`` must not already be owned by a live :class:`ModelOffloader`.
        When an unsharded store is bound onto a shell whose parameters use
        PyTorch ``DTensor`` wrappers (such as a tensor-parallel ``meta`` shell
        from ``parallelize_module``), each DTensor target receives a zero-copy
        rank-local projection sharing this store's underlying host backing, and
        the returned offloader reports the rank-local ``cache_bytes``.
        Extra unmanaged parameters anywhere on ``model`` (including inside
        occupied units) are permitted, ignored, and stay on the caller's
        device, whereas extra non-empty modules or blocks inside configured
        ``offload_paths`` are rejected so no offloaded unit silently remains
        unstreamed.
        """
        resolved = resolve_offload_config(config)
        module_store = self._resolve_store_for_bind(model)
        partition, claim, resolved_store = _bind_module_store(
            module_store,
            model,
            resolved,
        )
        try:
            return ModelOffloader(
                model,
                partition=partition,
                cache_bytes=resolved_store.cache_bytes,
                _shell_claim=claim,
            )
        except BaseException:
            claim.release()
            raise


__all__ = ["EntrySchema", "ModelEntry", "ModelStore"]
