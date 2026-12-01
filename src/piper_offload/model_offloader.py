"""Unified CUDA offload binding with optional adapter application.

Supports resident bulk offload and dynamic unit residency / streaming with
optional per-parameter adapter application.
"""

import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Self

import torch
from torch import nn

from ._bound_group import ParameterOverride
from ._devices import canonical_device
from ._merge import plan_activation_overrides
from .adapter import (
    Adapter,
    AdapterStrength,
    resolve_adapter_strengths,
)
from .device_transfer import DeviceTransferContext
from .model_partition import ModelPartition, _capture_and_bind, _ShellClaim, claim_shell
from .offload_config import (
    _USE_CONFIG_BUDGET,
    OffloadConfig,
    _UseConfigBudget,
    resolve_offload_config,
)
from .residency_engine import _validate_activation_resources


class ModelRuntimeInUseError(RuntimeError):
    """A model offloader already has an active use."""


class ModelRuntimeFailedError(RuntimeError):
    """Activation could not release what a prior CUDA session kept.

    Raised after a retry of that release failed too, with the retry's error
    as the cause. Recreate the CUDA worker; see the models guide.
    """


__all__ = [
    "ModelOffloader",
    "ModelRuntimeFailedError",
    "ModelRuntimeInUseError",
]


class ModelOffloader:
    """Move a whole model or managed offload units between host RAM and
    CUDA, with optional adapter application.

    Construct directly from a module with :meth:`from_module` or bind a reusable
    flat :class:`~piper_offload.model_store.ModelStore` with
    :meth:`~piper_offload.model_store.ModelStore.bind`. One offloader owns one
    bound model and may be reused sequentially, but it cannot create model
    replicas or serve overlapping activations. Concurrent use fails immediately
    with :class:`ModelRuntimeInUseError`.

    :class:`~piper_offload.offload_config.OffloadConfig` selects
    ``offload_paths``, ``vram_budget_bytes``, and optional per-unit Inductor
    compilation. Adapter requests are supplied directly to :meth:`activate`;
    activation-scoped parameter overrides merge each update once when staged
    and stay cached across hits.

    Parameters
    ----------
    model:
        The concrete model bound to the supplied partition.
    partition:
        Bound internal :class:`ModelPartition` owning the model's host backing
        and :class:`~piper_offload.residency_engine.ResidencyEngine`.
    cache_bytes:
        Stable host-cache bytes owned by the bound store.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        partition: ModelPartition,
        cache_bytes: int,
        _shell_claim: _ShellClaim | None = None,
    ) -> None:
        self._shell_claim = claim_shell(model) if _shell_claim is None else _shell_claim
        self._model = model
        self._active_device: torch.device | None = None
        self._partition = partition
        self._engine = partition.engine
        self._cache_bytes = cache_bytes
        self._state_cond = threading.Condition()
        self._in_use = False
        self._deactivating_thread: int | None = None

    @classmethod
    def from_module(
        cls,
        model: nn.Module,
        config: OffloadConfig | None = None,
    ) -> Self:
        """Capture ``model`` and bind it under ``config`` as one cached runtime.

        Capture installs host backing on ``model``. The runtime retains those
        bindings across activations. ``config`` configures ``offload_paths``,
        ``vram_budget_bytes``, and ``block_compile`` (defaulting to whole-model
        resident offload when omitted).
        Requires frozen parameters (``requires_grad=False``) and takes
        ownership of compatible pageable CPU backing for every managed
        parameter and buffer, including non-resizable checkpoint views, while
        preserving mappings and each weight's physical representation. Other
        devices and incompatible views are normalized into CPU storage.
        """
        resolved = resolve_offload_config(config)
        cache_bytes, partition, claim = _capture_and_bind(model, resolved)
        try:
            return cls(
                model,
                partition=partition,
                cache_bytes=cache_bytes,
                _shell_claim=claim,
            )
        except BaseException:
            claim.release()
            raise

    # ------------------------------------------------------------------ API

    def register_forward_hook(
        self,
        module_name: str,
        hook: Callable[
            [nn.Module, tuple[object, ...], object],
            object | None,
        ],
    ) -> Callable[[], None]:
        """Register a forward hook on a named module and return its remover.

        ``module_name`` uses the fully-qualified namespace from
        :meth:`torch.nn.Module.named_modules`; an empty name selects the model
        itself. The caller owns the hook lifetime.
        """
        handle = self._model.get_submodule(module_name).register_forward_hook(
            hook,
        )
        return handle.remove

    # ----------------------------------------------- ResourceBinding interface

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def value(self) -> nn.Module:
        return self._model

    @property
    def cache_bytes(self) -> int:
        """Stable host-backing bytes reserved in the :class:`ResourceCache`."""
        return self._cache_bytes

    @property
    def active_device(self) -> torch.device | None:
        """Currently active device, or ``None`` when inactive."""
        return self._active_device

    @property
    def vram_budget_bytes(self) -> int | None:
        """VRAM budget for offloaded units in the active session, or configured default."""
        return self._engine.vram_budget_bytes

    @property
    def failed(self) -> bool:
        """Whether a prior session still holds CUDA, pin, or compile state it could not release.

        The next :meth:`deactivate` or :meth:`activate` retries the release.
        """
        return self._engine.failed

    @property
    def _retains_cache_lease(self) -> bool:
        """Keep the cached runtime alive until failed cleanup has finished."""
        return self.failed

    def _retry_release(self) -> None:
        """Retry releasing what a prior session kept; the caller holds the activation claim."""
        self._engine.deactivate()

    @property
    def param_names(self) -> frozenset[str]:
        """Parameter names managed by this offloader."""
        return self._partition.param_names

    @property
    def buffer_names(self) -> frozenset[str]:
        """Buffer names managed by this offloader."""
        return self._partition.buffer_names

    def _resolve_device(self, device: torch.device | str | None) -> torch.device:
        if device is not None:
            return canonical_device(device)
        raise ValueError(
            "ModelOffloader.activate() requires a device; pass "
            "activate(device) or use this binding through "
            "ModelCache.use(..., device=...)"
        )

    def set_vram_budget(self, vram_budget_bytes: int | None) -> None:
        """Dynamically adjust the offloaded-unit VRAM budget for the active session.

        Call outside active forwards to shrink or grow the active offloaded-unit
        cache without deactivating the model. Shrinking immediately evicts excess
        idle slots down to ``vram_budget_bytes`` (pass ``0`` to evict all idle
        unit slots, or ``None`` for strict 2-slot streaming). Does not modify
        the configured :attr:`OffloadConfig.vram_budget_bytes` default used by
        future activations.
        """
        self._engine.set_vram_budget(vram_budget_bytes)

    def no_record_trace(self) -> AbstractContextManager[None]:
        """Temporarily suppress execution-trace history recording (re-entrant).

        Use around speculative/draft passes (such as MTP drafts) so units
        evaluated during drafting do not overwrite main-pass lookahead prediction
        history. Safe to enter while inactive; if an exception is raised inside
        the block, trace recording cleanly unwinds.
        """
        return self._engine.no_record_trace()

    def activate(
        self,
        device: torch.device | str | None = None,
        *,
        adapters: Sequence[Adapter] = (),
        adapter_strengths: Sequence[AdapterStrength] | None = None,
        stochastic_rounding: bool = True,
        vram_budget_bytes: int | _UseConfigBudget | None = _USE_CONFIG_BUDGET,
        transfer_context: DeviceTransferContext | None = None,
    ) -> None:
        """Make the owned model usable on ``device``.

        ``vram_budget_bytes`` optionally overrides :attr:`OffloadConfig.vram_budget_bytes`
        for this session only (for example, to pass the free-VRAM budget
        available for offloaded unit weights in this run); omitting it uses the
        configured default on every activation. Pass ``transfer_context``
        (:class:`DeviceTransferContext`) to reuse an existing open per-device
        CUDA copy stream and staging worker matching ``device``.

        ``adapters`` and their optional ``adapter_strengths`` (scalar ``float``
        or longest-prefix per-path ``Mapping[str, float]``) apply in-place on
        CUDA for this activation only. Zero strengths are inactive and skip
        their targets. Adapters that allow partial targets ignore parameter
        names absent from this offloader; strict adapters reject absent active
        targets. Any nonzero delta targeting a ``meta`` parameter materializes
        it from logical zeros (or from a quantized adapter weight when
        provided). ``stochastic_rounding`` uses stochastic requantization for
        quantized merge targets by default; pass ``False`` for deterministic
        rounding. Because the offloader owns one model runtime, a second
        activation before :meth:`deactivate` raises
        :class:`ModelRuntimeInUseError` immediately. If a prior session could
        not finish releasing (see :attr:`failed`), activation first retries
        that release; if it fails again, activation raises
        :class:`ModelRuntimeFailedError` before activating any component.
        """
        active_device, _ = _validate_activation_resources(
            device,
            vram_budget_bytes=vram_budget_bytes,
            transfer_context=transfer_context,
            device_resolver=self._resolve_device,
        )
        claimed = False
        published = False
        try:
            with self._state_cond:
                if self._in_use:
                    raise ModelRuntimeInUseError(
                        "ModelOffloader already has an active use; overlapping model activations are not supported"
                    )
                self._in_use = True
                claimed = True
            if self.failed:
                try:
                    self._retry_release()
                except Exception as error:  # an interrupt stays an interrupt
                    raise ModelRuntimeFailedError(
                        "ModelOffloader cannot activate: releasing what its prior CUDA "
                        "session kept failed again. Recreate the CUDA worker."
                    ) from error
            active_adapters = resolve_adapter_strengths(adapters, adapter_strengths)
            parameter_overrides: dict[str, ParameterOverride] | None = None
            if active_adapters:
                planned = plan_activation_overrides(
                    active_adapters,
                    self._partition.host_params(),
                    stochastic_rounding=stochastic_rounding,
                )
                if planned:
                    if active_device.type != "cuda":
                        raise ValueError(
                            "ModelOffloader activation-scoped adapters require CUDA activation; "
                            f"got {active_device}."
                        )
                    parameter_overrides = planned
            resident_overrides, unit_overrides = self._partition.route_overrides(
                parameter_overrides
            )
            self._engine.activate(
                active_device,
                resident_overrides=resident_overrides,
                unit_overrides=unit_overrides,
                vram_budget_bytes=vram_budget_bytes,
                transfer_context=transfer_context,
            )
            with self._state_cond:
                self._active_device = active_device
                published = True
        except BaseException:
            if published:
                # Serialize rollback with any concurrent deactivate() that observed _active_device.
                self.deactivate()
            elif claimed:
                try:
                    if self._engine.active_device is not None:
                        self._engine.deactivate()
                finally:
                    with self._state_cond:
                        self._active_device = self._engine.active_device
                        self._in_use = self._active_device is not None
                        self._state_cond.notify_all()
            raise

    def deactivate(self) -> None:
        """End the active use and release its device working sets; idempotent.

        Cleanup continues past a failing component and then raises. What it
        could not release stays held and :attr:`failed` reports it; calling
        this again while inactive, or :meth:`activate`, retries.
        """
        tid = threading.get_ident()
        owns_deactivate = False
        retrying_only = False
        try:
            with self._state_cond:
                if self._deactivating_thread is not None:
                    if self._deactivating_thread == tid:
                        return
                    self._state_cond.wait_for(lambda: self._deactivating_thread is None)
                    return
                if self._active_device is None:
                    if not self.failed or self._in_use:
                        return
                    self._in_use = True
                    self._deactivating_thread = tid
                    owns_deactivate = True
                    retrying_only = True
                else:
                    self._deactivating_thread = tid
                    owns_deactivate = True
            if retrying_only:
                self._retry_release()
            else:
                self._engine.deactivate()
        finally:
            if owns_deactivate:
                with self._state_cond:
                    if not retrying_only:
                        self._active_device = self._engine.active_device
                    self._deactivating_thread = None
                    self._in_use = self._active_device is not None
                    self._state_cond.notify_all()
