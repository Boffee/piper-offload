"""In-place registration using the CUDA/HIP runtime already loaded by PyTorch.

PyTorch's cudart wrapper exposes registration but not GetLastError. A failed
registration leaves a thread-local runtime error that can poison the next
PyTorch kernel launch. Bind the native operations together so handled failures
are cleared without swallowing errors from earlier GPU work.
"""

import ctypes
import logging
import threading
from collections.abc import Callable
from ctypes.util import dllist
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast, overload

import torch

logger = logging.getLogger(__name__)


class HostRegistrationBackend(Protocol):
    """Register complete byte ranges; never allocate or copy their contents."""

    def register(self, pointer: int, size: int) -> bool:
        """Return False for unavailable registration or exhausted capacity.

        Raise HostRegistrationRefusedError if this range must stay pageable without
        evicting other registrations or skipping later ranges.
        """
        ...

    def unregister(self, pointer: int) -> None:
        """Release an owned registration, raising if it remains registered."""
        ...


class HostRegistrationError(RuntimeError):
    """A runtime error during registration or unregistration."""

    def __init__(self, operation: str, code: int) -> None:
        super().__init__(f"Host memory {operation} failed with CUDA/HIP error {code}")
        self.code = code


class HostRegistrationRefusedError(HostRegistrationError):
    """The runtime rejected this range; its storage can still be leased pageable."""


@dataclass(frozen=True, slots=True)
class _Runtime:
    library: ctypes.CDLL
    register: Callable[[int, int, int], int]
    unregister: Callable[[int], int]
    get_last_error: Callable[[], int]


def load_device_runtime_library() -> tuple[ctypes.CDLL, str] | None:
    """Return PyTorch's loaded CUDA/HIP runtime library and symbol prefix, or None."""
    if not torch.cuda.is_available():
        return None
    torch.cuda.init()
    hip = torch.version.hip is not None
    prefix = "hip" if hip else "cuda"
    libraries = [
        path for path in dllist()
        if Path(path).name.lower().startswith(
            ("libamdhip64.so", "amdhip64") if hip else ("libcudart.so", "cudart64_")
        )
    ]
    if len(libraries) != 1:
        raise RuntimeError(
            f"Expected one loaded {prefix} runtime library, found {len(libraries)}; "
            "cannot safely select PyTorch's runtime library"
        )
    return ctypes.CDLL(libraries[0]), prefix


def _load_runtime() -> _Runtime | None:
    loaded = load_device_runtime_library()
    if loaded is None:
        return None
    library, prefix = loaded
    register = getattr(library, f"{prefix}HostRegister")
    register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    register.restype = ctypes.c_int
    unregister = getattr(library, f"{prefix}HostUnregister")
    unregister.argtypes = [ctypes.c_void_p]
    unregister.restype = ctypes.c_int
    get_last_error = getattr(library, f"{prefix}GetLastError")
    get_last_error.argtypes = []
    get_last_error.restype = ctypes.c_int
    return _Runtime(
        library,
        cast(Callable[[int, int, int], int], register),
        cast(Callable[[int], int], unregister),
        cast(Callable[[], int], get_last_error),
    )


class _CachedRuntimeDescriptor:
    """Thread-safe non-data descriptor matching ``functools.cached_property``."""

    def __init__(self, func: Callable[[RuntimeHostRegistration], _Runtime | None]) -> None:
        self._func = func
        self._attr = func.__name__
        self._lock = threading.Lock()

    @overload
    def __get__(
        self, instance: None, owner: type[RuntimeHostRegistration]
    ) -> _CachedRuntimeDescriptor: ...

    @overload
    def __get__(
        self, instance: RuntimeHostRegistration, owner: type[RuntimeHostRegistration]
    ) -> _Runtime | None: ...

    def __get__(
        self,
        instance: RuntimeHostRegistration | None,
        owner: type[RuntimeHostRegistration],
    ) -> _Runtime | _CachedRuntimeDescriptor | None:
        if instance is None:
            return self
        cache = instance.__dict__
        if self._attr in cache:
            return cast(_Runtime | None, cache[self._attr])
        with self._lock:
            if self._attr not in cache:
                cache[self._attr] = self._func(instance)
            return cast(_Runtime | None, cache[self._attr])


class RuntimeHostRegistration:
    """Lazy CUDA/HIP backend with portable registration and error isolation.

    Portable registration (flag 1) permits use across device contexts. CUDA
    and HIP use error 2 for allocation failure and 801 for unsupported calls.
    Error 1 rejects the requested range and raises HostRegistrationRefusedError.
    Other errors propagate, including foreign registrations: their ownership
    and coverage cannot be assumed to match our requested storage.
    """

    @_CachedRuntimeDescriptor
    def _runtime(self) -> _Runtime | None:
        return _load_runtime()

    @staticmethod
    def _check_prior_error(runtime: _Runtime) -> None:
        code = runtime.get_last_error()
        if code:
            raise HostRegistrationError("prior runtime work", code)

    @staticmethod
    def _clear_failed_call(runtime: _Runtime, code: int) -> None:
        pending = runtime.get_last_error()
        if pending not in (0, code):
            raise HostRegistrationError("runtime work", pending)

    def register(self, pointer: int, size: int) -> bool:
        runtime = self._runtime
        if runtime is None:
            return False
        self._check_prior_error(runtime)
        code = runtime.register(pointer, size, 1)
        if code:
            self._clear_failed_call(runtime, code)
            if code in (2, 801):
                return False
            if code == 1:
                raise HostRegistrationRefusedError("registration", code)
            raise HostRegistrationError("registration", code)
        return True

    def unregister(self, pointer: int) -> None:
        """Release a registration, raising only if the native call itself fails.

        A stale error from earlier runtime work is consumed either way; if it
        also stopped the native call, the registration, its storage, and its
        budget reservation would stay behind. It is logged instead, and a sticky
        error resurfaces from the native call.
        """
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Cannot unregister without a CUDA/HIP runtime")
        prior = runtime.get_last_error()
        code = runtime.unregister(pointer)
        if code:
            self._clear_failed_call(runtime, code)
            raise HostRegistrationError("unregistration", code)
        if prior:
            logger.warning("Cleared CUDA/HIP error %d from earlier work before unregistering host memory", prior)
