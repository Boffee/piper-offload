"""Shared host-memory alignment, registration ownership, and executor teardown helpers.

Owns OS host-region mappings (``_RegisteredRegion``) and direct whole-storage
CUDA/HIP registrations (``PinnedHostBuffer``) outside ``PinManager`` budgets.

Lock ordering:
- ``_RegState.lock`` -> ``_RETAINED_LOCK``
- ``_PinState.lock`` -> (``_CachedRuntimeDescriptor._lock`` | ``_RETAINED_STORAGES_LOCK``)

``_RETAINED_LOCK`` and ``_RETAINED_STORAGES_LOCK`` are strict leaf locks.
Callers holding subsystem locks (such as ``_ParallelTransport._lock`` or
``_RelayProcessGroup._p2p_lock``) must release them before calling
``PinnedHostBuffer.ensure_pinned()`` or ``PinnedHostBuffer.close()``.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import mmap
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch

from ._host_memory import AlignedRegion
from ._host_registration import (
    HostRegistrationBackend,
    HostRegistrationRefusedError,
    RuntimeHostRegistration,
)

logger = logging.getLogger(__name__)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _align_down(value: int, alignment: int) -> int:
    return (value // alignment) * alignment


def _validate_int(value: int, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        bound = "non-negative" if minimum == 0 else ("positive" if minimum == 1 else f">= {minimum}")
        raise ValueError(f"{name} must be a {bound} integer, got {value!r}.")


def _validate_power_of_two(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of two, got {value!r}.")


def _region_pointer_and_size(region: AlignedRegion) -> tuple[int, int]:
    with memoryview(region) as mv:
        nbytes = mv.nbytes
        if mv.ndim != 1 or mv.itemsize != 1 or not mv.c_contiguous or mv.readonly or nbytes == 0:
            return 0, 0
        return ctypes.addressof(ctypes.c_char.from_buffer(mv)), nbytes


def _as_flat_uint8(tensor: torch.Tensor) -> torch.Tensor:
    """Expose a contiguous strided tensor's payload as a 1-D ``uint8`` view."""
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(),
        tensor.storage_offset() * tensor.element_size(),
        (tensor.nbytes,),
        (1,),
    )


def _storage_from_region(
    region: AlignedRegion, start: int = 0, length: int | None = None
) -> torch.UntypedStorage:
    """Wrap ``region`` in a ``uint8`` ``UntypedStorage`` keeping an active export until GC."""
    base = memoryview(region)
    mv: memoryview | None = None
    try:
        if start == 0 and length is None:
            mv = base
        else:
            end = len(base) if length is None else start + length
            mv = base[start:end]
            base.release()
        base = None
        with torch.inference_mode(False):
            return torch.frombuffer(mv, dtype=torch.uint8).untyped_storage()
    except BaseException:
        if mv is not None:
            mv.release()
        if base is not None:
            base.release()
        raise


def _shutdown_executor(pool: ThreadPoolExecutor | None) -> BaseException | None:
    """Wait for an executor to shut down while deferring any ``KeyboardInterrupt``."""
    if pool is None:
        return None
    interrupt: BaseException | None = None
    while True:
        try:
            pool.shutdown(wait=True)
            return interrupt
        except KeyboardInterrupt as exc:
            if interrupt is None:
                interrupt = exc
        except BaseException as exc:
            return exc if interrupt is None else interrupt


class _RegStatus(Enum):
    REGISTERED = "registered"
    UNPINNED = "unpinned"
    OS_FAILED = "os_failed"
    CAPACITY = "capacity"
    REFUSED = "refused"


_RETAINED_REGIONS: dict[int, AlignedRegion] = {}
_RETAINED_LOCK = threading.Lock()


def _retain_region(region: AlignedRegion) -> None:
    with _RETAINED_LOCK:
        _RETAINED_REGIONS[id(region)] = region


_RETAINED_STORAGES: dict[int, torch.UntypedStorage] = {}
_RETAINED_STORAGES_LOCK = threading.Lock()
_DEFAULT_HOST_REGISTRATION: HostRegistrationBackend = RuntimeHostRegistration()


def _retain_storage(storage: torch.UntypedStorage) -> None:
    with _RETAINED_STORAGES_LOCK:
        _RETAINED_STORAGES[id(storage)] = storage


@dataclass(slots=True)
class _RegState:
    region: AlignedRegion | None
    pointer: int
    backend: HostRegistrationBackend | None
    registered: bool
    lock: threading.Lock


def _close_region_gracefully(region: AlignedRegion, context_label: str) -> None:
    try:
        region.close()
    except BufferError:
        logger.warning(
            "%s still has surviving buffer references; its memory returns when they die.",
            context_label,
        )


def _finalize_reg_state(state: _RegState, context_label: str) -> None:
    with state.lock:
        region = state.region
        if region is None:
            return
        if state.registered and state.backend is not None:
            try:
                state.backend.unregister(state.pointer)
            except BaseException as error:
                _retain_region(region)
                state.region = None
                if isinstance(error, Exception):
                    logger.warning(
                        "GC cleanup failed to unregister %s; retaining mapping: %s",
                        context_label,
                        str(error),
                    )
                    return
                raise
            state.registered = False
        state.region = None
    _close_region_gracefully(region, context_label)


class _RegisteredRegion:
    """Single owner of OS host allocation, optional CUDA host registration, and GC teardown."""

    def __init__(
        self,
        region: AlignedRegion,
        pointer: int,
        backend: HostRegistrationBackend | None,
        *,
        registered: bool,
        context_label: str,
    ) -> None:
        state = _RegState(
            region=region,
            pointer=pointer,
            backend=backend,
            registered=registered,
            lock=threading.Lock(),
        )
        self._state = state
        self._context_label = context_label
        fin: weakref.finalize[[_RegState, str], Any] = weakref.finalize(
            self, _finalize_reg_state, state, context_label
        )
        fin.atexit = False
        self._finalizer = fin

    @property
    def region(self) -> AlignedRegion:
        region = self._state.region
        if region is None:
            raise RuntimeError(f"{self._context_label} has already been closed.")
        return region

    @property
    def pointer(self) -> int:
        return self._state.pointer

    @property
    def registered(self) -> bool:
        return self._state.registered

    @classmethod
    def allocate(
        cls,
        size: int,
        *,
        allocator: Callable[[int], AlignedRegion],
        pinned: bool,
        backend: HostRegistrationBackend | None,
        context_label: str,
    ) -> tuple[_RegisteredRegion | None, _RegStatus]:
        try:
            region = allocator(size)
        except (OSError, MemoryError) as error:
            logger.warning("Could not allocate %d-byte %s: %s", size, context_label, str(error))
            return None, _RegStatus.OS_FAILED

        try:
            pointer, nbytes = _region_pointer_and_size(region)
            if pointer == 0 or nbytes < size or pointer % mmap.PAGESIZE != 0:
                raise ValueError(
                    f"Allocator returned invalid region for {context_label}: "
                    f"ptr={pointer}, size={nbytes} (expected >= {size}, {mmap.PAGESIZE}-byte aligned)."
                )
            if not pinned:
                return (
                    cls(region, pointer, None, registered=False, context_label=context_label),
                    _RegStatus.UNPINNED,
                )
            assert backend is not None
            ok = backend.register(pointer, size)
        except HostRegistrationRefusedError:
            with contextlib.suppress(BufferError, OSError):
                region.close()
            return None, _RegStatus.REFUSED
        except BaseException:
            with contextlib.suppress(BufferError, OSError):
                region.close()
            raise

        if not ok:
            with contextlib.suppress(BufferError, OSError):
                region.close()
            return None, _RegStatus.CAPACITY

        try:
            return (
                cls(region, pointer, backend, registered=True, context_label=context_label),
                _RegStatus.REGISTERED,
            )
        except BaseException:
            unregistered = False
            try:
                backend.unregister(pointer)
                unregistered = True
            except BaseException:
                _retain_region(region)
            if unregistered:
                with contextlib.suppress(BufferError, OSError):
                    region.close()
            raise

    def unregister_only(self) -> bool:
        with self._state.lock:
            if not self._state.registered or self._state.backend is None:
                return True
            try:
                self._state.backend.unregister(self._state.pointer)
            except Exception as error:
                logger.warning(
                    "Unregistration failed for %s; retaining mapping: %s",
                    self._context_label,
                    str(error),
                )
                return False
            self._state.registered = False
            return True

    def close_region(self) -> None:
        with self._state.lock:
            region = self._state.region
            self._state.region = None
        self._finalizer.detach()
        if region is not None:
            _close_region_gracefully(region, self._context_label)

    def release_or_retain(self, *, keep_region: bool = False) -> bool:
        if keep_region:
            with self._state.lock:
                if self._state.region is not None:
                    _retain_region(self._state.region)
                    self._state.region = None
            self._finalizer.detach()
            return False
        if not self.unregister_only():
            with self._state.lock:
                if self._state.region is not None:
                    _retain_region(self._state.region)
                    self._state.region = None
            self._finalizer.detach()
            return False
        self.close_region()
        return True


@dataclass(slots=True)
class _PinState:
    storage: torch.UntypedStorage | None
    pointer: int
    size: int
    backend: HostRegistrationBackend | None
    pinned: bool
    lock: threading.Lock
    device: torch.device | None = None


def _cuda_device_context(device: torch.device | None) -> contextlib.AbstractContextManager[object]:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _finalize_pin_state(state: _PinState, label: str) -> None:
    with state.lock:
        storage = state.storage
        if storage is None:
            return
        if state.pinned and state.backend is not None:
            try:
                with _cuda_device_context(state.device):
                    state.backend.unregister(state.pointer)
            except BaseException as error:
                _retain_storage(storage)
                state.pinned = False
                state.storage = None
                state.backend = None
                state.device = None
                if isinstance(error, Exception):
                    logger.warning(
                        "GC cleanup failed to unregister %s; retaining storage: %s",
                        label,
                        str(error),
                    )
                    return
                raise
            state.pinned = False
        state.storage = None
        state.backend = None
        state.device = None


class PinnedHostBuffer:
    """Own optional in-place CUDA/HIP host registration over an existing CPU tensor.

    Contracts and invariants:
    - Validates ``tensor.device.type == "cpu"`` on construction and registers the
      entire backing ``UntypedStorage`` without initializing CUDA eagerly.
    - Resolves ``_DEFAULT_HOST_REGISTRATION`` lazily in ``ensure_pinned(device)``,
      records the active CUDA device, and returns ``False`` on unavailable
      runtime, exhausted capacity, or ``HostRegistrationRefusedError``.
    - Scopes both ``register()`` and subsequent ``unregister()`` (in ``close()``
      and GC finalization) to that CUDA device so multi-GPU processes never
      touch another device's primary context.
    - Acquires ``_PinState.lock`` only (which may nest runtime descriptor init or
      leaf ``_RETAINED_STORAGES_LOCK``); never call under subsystem locks.
    - ``close()`` is idempotent, preserves retryability and device context on
      ``BaseException``, and retains storage in ``_RETAINED_STORAGES`` without
      further retries if ``Exception`` unregistration fails.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        backend: HostRegistrationBackend | None = None,
        label: str = "host staging buffer",
    ) -> None:
        if tensor.device.type != "cpu":
            raise ValueError(f"{label} requires a CPU tensor, got {tensor.device}.")
        storage = tensor.untyped_storage()
        state = _PinState(
            storage=storage,
            pointer=storage.data_ptr(),
            size=storage.nbytes(),
            backend=None,
            pinned=False,
            lock=threading.Lock(),
            device=None,
        )
        self._tensor: torch.Tensor | None = tensor
        self._explicit_backend = backend
        self._label = label
        self._state = state
        fin: weakref.finalize[[_PinState, str], Any] = weakref.finalize(
            self, _finalize_pin_state, state, label
        )
        fin.atexit = False
        self._finalizer = fin

    @property
    def tensor(self) -> torch.Tensor:
        tensor = self._tensor
        if tensor is None:
            raise RuntimeError(f"{self._label} has already been closed.")
        return tensor

    @property
    def pinned(self) -> bool:
        return self._state.pinned

    @property
    def pointer(self) -> int:
        return self._state.pointer

    @property
    def size(self) -> int:
        return self._state.size

    def ensure_pinned(self, device: torch.device | None = None) -> bool:
        """Lazily pin the backing storage with CUDA/HIP; return False if unavailable or refused."""
        with self._state.lock:
            if self._state.pinned:
                return True
            if self._state.storage is None:
                raise RuntimeError(f"{self._label} has already been closed.")
            if self._state.size == 0:
                return True
            backend = (
                self._explicit_backend
                if self._explicit_backend is not None
                else _DEFAULT_HOST_REGISTRATION
            )
            try:
                with _cuda_device_context(device):
                    ok = backend.register(self._state.pointer, self._state.size)
            except HostRegistrationRefusedError:
                return False
            if not ok:
                return False
            self._state.backend = backend
            self._state.device = device if device is not None and device.type == "cuda" else None
            self._state.pinned = True
            return True

    def close(self) -> bool:
        """Unregister the host buffer if pinned, retaining storage cleanly if unregistration fails."""
        with self._state.lock:
            storage = self._state.storage
            if storage is None:
                self._tensor = None
                self._finalizer.detach()
                return True
            if self._state.pinned and self._state.backend is not None:
                try:
                    with _cuda_device_context(self._state.device):
                        self._state.backend.unregister(self._state.pointer)
                except Exception as error:
                    _retain_storage(storage)
                    self._state.pinned = False
                    self._state.storage = None
                    self._state.backend = None
                    self._state.device = None
                    self._tensor = None
                    self._finalizer.detach()
                    logger.warning(
                        "Unregistration failed for %s; retaining storage without retries: %s",
                        self._label,
                        str(error),
                    )
                    return False
                self._state.pinned = False
            self._state.storage = None
            self._state.backend = None
            self._state.device = None
            self._tensor = None
            self._finalizer.detach()
            return True
