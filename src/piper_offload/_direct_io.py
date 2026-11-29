"""Direct I/O ``FileSlice`` reader with sector alignment, coalescing, and fallback.

Reads raw checkpoint byte spans directly into aligned host destinations using
``O_DIRECT`` on Linux/POSIX and ``FILE_FLAG_NO_BUFFERING`` with Win32 handles
on Windows, avoiding OS page-cache double caching and per-page faults.
Filesystems or open-file topologies that refuse Direct I/O (such as ``tmpfs``,
FUSE mounts, or unlinked/replaced files) fall back cleanly to buffered reads.

For handle-free :class:`FileRef` sources, :class:`DirectFileReader` maintains
a bounded idle-handle LRU (default 32 idle handles) keyed by :class:`FileRef`,
bounding total open handles to ``max_idle_handles + active_reads`` and verifying
``FileRef.verify_fd()`` on every open or reopen.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import io
import mmap
import os
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Protocol, Self, cast

from . import _host_memory as host_memory
from ._host_region import _shutdown_executor, _validate_int, _validate_power_of_two
from .file_tensor import FileRef, FileSlice, _normalize_byte_view, read_file_slice_buffered

if sys.platform == "win32":
    import msvcrt

type FileSource = io.BufferedReader | FileRef

DEFAULT_SECTOR_SIZE = 4096
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024
DEFAULT_COALESCE_GAP = 64 * 1024
DEFAULT_COALESCE_MAX_BYTES = 4 * 1024 * 1024
DEFAULT_COALESCE_THRESHOLD = 512 * 1024
DEFAULT_MAX_IDLE_HANDLES = 32

_WIN32_MAX_READ_BYTES = 1 << 30  # 1 GiB (sector-aligned, well below uint32 limit)

_O_DIRECT = cast(int, getattr(os, "O_DIRECT", 0))
_O_NONBLOCK = cast(int, getattr(os, "O_NONBLOCK", 0))
_O_CLOEXEC = cast(int, getattr(os, "O_CLOEXEC", 0))
_POSIX_FADV_DONTNEED = cast(int, getattr(os, "POSIX_FADV_DONTNEED", 4))

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_FILE_SHARE_WRITE = 0x00000002
_FILE_SHARE_DELETE = 0x00000004
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_FLAG_RANDOM_ACCESS = 0x10000000
_ERROR_INVALID_FUNCTION = 1
_ERROR_HANDLE_EOF = 38
_ERROR_NOT_SUPPORTED = 50
_ERROR_INVALID_PARAMETER = 87
_WIN_DOWNGRADE_ERRORS = frozenset(
    {_ERROR_INVALID_PARAMETER, _ERROR_INVALID_FUNCTION, _ERROR_NOT_SUPPORTED}
)


@dataclass(frozen=True, slots=True)
class AlignedSpan:
    """Sector-aligned byte range covering a checkpoint byte span."""

    aligned_offset: int
    aligned_length: int
    head_pad: int
    data_length: int

    @property
    def aligned_end(self) -> int:
        return self.aligned_offset + self.aligned_length


@dataclass(frozen=True, slots=True)
class DirectReadRequest:
    """One checkpoint byte-range read target."""

    source: FileSlice
    destination: memoryview
    head_pad: int = 0
    aligned_target: bool = True


def align_span(
    offset: int,
    length: int,
    *,
    sector_size: int = DEFAULT_SECTOR_SIZE,
) -> AlignedSpan:
    """Round ``[offset, offset + length)`` outward to ``sector_size`` boundaries."""
    _validate_power_of_two(sector_size, "sector_size")
    _validate_int(offset, "File offset", minimum=0)
    _validate_int(length, "Read length", minimum=0)
    if length == 0:
        return AlignedSpan(0, 0, 0, 0)
    aligned_offset = (offset // sector_size) * sector_size
    head_pad = offset - aligned_offset
    end = offset + length
    aligned_end = ((end + sector_size - 1) // sector_size) * sector_size
    return AlignedSpan(
        aligned_offset=aligned_offset,
        aligned_length=aligned_end - aligned_offset,
        head_pad=head_pad,
        data_length=length,
    )


def _buffer_pointer(view: memoryview) -> int:
    if view.nbytes == 0:
        return 0
    return ctypes.addressof(ctypes.c_char.from_buffer(view))


def _same_open_file(
    file: io.BufferedReader,
    other_fd_or_path: int | str | bytes | os.PathLike[str] | os.PathLike[bytes],
) -> bool:
    orig_stat = os.fstat(file.fileno())
    target_stat = (
        os.fstat(other_fd_or_path)
        if isinstance(other_fd_or_path, int)
        else Path(os.fsdecode(other_fd_or_path)).stat()
    )
    if orig_stat.st_ino == 0 and target_stat.st_ino == 0:
        # Filesystems/platforms without inode identifiers rely on the caller's open reader path.
        return True
    return (target_stat.st_dev, target_stat.st_ino) == (orig_stat.st_dev, orig_stat.st_ino)


class _CloseGate:
    """One-way closing gate tracking active operations and draining before teardown."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._closing = False
        self._closed = False
        self._inflight = 0

    def acquire(self, *, allow_closing: bool = False) -> None:
        with self._lock:
            if self._closed or (self._closing and not allow_closing):
                raise RuntimeError("DirectFileReader is closed.")
            self._inflight += 1

    def release(self) -> None:
        with self._lock:
            self._inflight -= 1
            if self._inflight == 0:
                self._cv.notify_all()

    @contextmanager
    def enter(self, *, allow_closing: bool = False) -> Iterator[None]:
        self.acquire(allow_closing=allow_closing)
        try:
            yield
        finally:
            self.release()

    def close_and_drain(self) -> tuple[bool, BaseException | None]:
        interrupt: BaseException | None = None
        with self._lock:
            if self._closed or self._closing:
                return False, None
            self._closing = True
            while self._inflight > 0:
                try:
                    self._cv.wait()
                except KeyboardInterrupt as exc:
                    if interrupt is None:
                        interrupt = exc
            self._closed = True
        return True, interrupt


class _PoolClosedError(RuntimeError):
    """Raised when checking out from a drained/closed resource pool."""


class _ResourcePool[T]:
    """Bounded checkout/return pool closing idle items on drain and active items on checkin."""

    def __init__(
        self,
        factory: Callable[[], T] | None,
        destroy: Callable[[T], None],
        *,
        max_idle: int = 8,
    ) -> None:
        self._factory = factory
        self._destroy = destroy
        self._max_idle = max_idle
        self._lock = threading.Lock()
        self._idle: list[T] = []
        self._closed = False

    def _safe_destroy(self, item: T) -> None:
        with contextlib.suppress(OSError, BufferError):
            self._destroy(item)

    def seed(self, item: T) -> None:
        destroy_now = False
        with self._lock:
            if self._closed or len(self._idle) >= self._max_idle:
                destroy_now = True
            else:
                self._idle.append(item)
        if destroy_now:
            self._safe_destroy(item)

    def checkout(
        self,
        accept: Callable[[T], bool] | None = None,
        create: Callable[[], T] | None = None,
    ) -> T:
        evict: T | None = None
        with self._lock:
            if self._closed:
                raise _PoolClosedError("Resource pool is closed.")
            for idx in range(len(self._idle) - 1, -1, -1):
                candidate = self._idle[idx]
                if accept is None or accept(candidate):
                    return self._idle.pop(idx)
            if self._idle and (accept is not None or len(self._idle) >= self._max_idle):
                evict = self._idle.pop(0)
        if evict is not None:
            self._safe_destroy(evict)

        maker = self._factory if create is None else create
        assert maker is not None
        item = maker()
        with self._lock:
            closed = self._closed
        if closed:
            self._safe_destroy(item)
            raise _PoolClosedError("Resource pool is closed.")
        return item

    def checkin(self, item: T, *, retire: bool = False) -> None:
        destroy_now = False
        with self._lock:
            if retire or self._closed or len(self._idle) >= self._max_idle:
                destroy_now = True
            else:
                self._idle.append(item)
        if destroy_now:
            self._safe_destroy(item)

    def drain_and_close(self) -> None:
        with self._lock:
            self._closed = True
            items, self._idle = self._idle, []
        for item in items:
            self._safe_destroy(item)


class _DowngradeDirectError(Exception):
    """Internal control signal requesting permanent downgrade to buffered reads."""


class _IOBackend(Protocol):
    @property
    def is_direct(self) -> bool: ...

    @property
    def sector_size(self) -> int: ...

    def disable_direct(self) -> None: ...

    def file_size(self) -> int | None: ...

    def read_direct_chunk(self, target: memoryview, offset: int) -> int: ...

    def read_buffered_chunk(self, target: memoryview, offset: int) -> int: ...

    def after_buffered_read(self, aligned_offset: int, aligned_length: int, /) -> None: ...

    def reap_retired(self) -> None: ...

    def close(self) -> None: ...


class _ManagedFileHandle:
    """Single owner of aligned validation, short-read/EOF classification, and fallback retry."""

    def __init__(self, backend: _IOBackend) -> None:
        self._backend = backend

    @property
    def is_direct(self) -> bool:
        return self._backend.is_direct

    @property
    def sector_size(self) -> int:
        return self._backend.sector_size

    def _validate_read_args(
        self,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        target: memoryview,
    ) -> None:
        sector = self._backend.sector_size
        _validate_int(aligned_offset, "aligned_offset", minimum=0)
        _validate_int(aligned_length, "aligned_length", minimum=0)
        _validate_int(min_required_bytes, "min_required_bytes", minimum=0)
        if aligned_offset % sector != 0:
            raise ValueError(f"aligned_offset {aligned_offset} is not aligned to {sector} bytes.")
        if aligned_length % sector != 0:
            raise ValueError(f"aligned_length {aligned_length} is not aligned to {sector} bytes.")
        if min_required_bytes > aligned_length:
            raise ValueError(
                f"min_required_bytes {min_required_bytes} exceeds aligned_length {aligned_length}."
            )
        if target.readonly:
            raise ValueError("Aligned read target must be writable.")
        if not target.c_contiguous:
            raise ValueError("Aligned read target must be C-contiguous.")
        if len(target) < aligned_length:
            raise ValueError(
                f"Aligned read target length {len(target)} is smaller than {aligned_length}."
            )
        if aligned_length > 0 and _buffer_pointer(target) % sector != 0:
            raise ValueError(f"Direct read buffer must be aligned to {sector} bytes.")

    def _attempt_read(
        self,
        direct_mode: bool,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        target: memoryview,
    ) -> int:
        sector = self._backend.sector_size
        done = 0
        while done < min_required_bytes:
            if direct_mode and (done % sector != 0 or (aligned_length - done) % sector != 0):
                known_size = self._backend.file_size()
                if known_size is not None and aligned_offset + done >= known_size:
                    raise OSError(f"checkpoint ended at byte {aligned_offset + done}")
                raise _DowngradeDirectError
            with target[done:aligned_length] as slice_mv:
                count = (
                    self._backend.read_direct_chunk(slice_mv, aligned_offset + done)
                    if direct_mode
                    else self._backend.read_buffered_chunk(slice_mv, aligned_offset + done)
                )
            if count <= 0:
                raise OSError(f"checkpoint ended at byte {aligned_offset + done}")
            done += count
        return done

    def read_aligned(
        self,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        target: memoryview,
    ) -> int:
        self._validate_read_args(aligned_offset, aligned_length, min_required_bytes, target)
        if min_required_bytes == 0:
            return 0
        while True:
            direct_mode = self._backend.is_direct
            try:
                done = self._attempt_read(
                    direct_mode,
                    aligned_offset,
                    aligned_length,
                    min_required_bytes,
                    target,
                )
            except _DowngradeDirectError:
                self._backend.disable_direct()
                continue
            if not direct_mode:
                self._backend.after_buffered_read(aligned_offset, aligned_length)
            return done

    def reap_retired(self) -> None:
        self._backend.reap_retired()

    def close(self) -> None:
        self._backend.close()


class _PosixBackend:
    """POSIX positional ``preadv`` backend preferring ``O_DIRECT`` with buffered fallback."""

    def __init__(self, file: io.BufferedReader, *, direct_io: bool) -> None:
        self._file_ref = weakref.ref(file)
        self._sector_size = DEFAULT_SECTOR_SIZE
        self._lock = threading.Lock()
        self._direct_fd: int | None = None
        self._retired_fds: list[int] = []
        self._closed = False

        raw_name = getattr(file, "name", None)
        if direct_io and _O_DIRECT and isinstance(raw_name, (str, bytes, os.PathLike)):
            try:
                opened = os.open(raw_name, os.O_RDONLY | _O_DIRECT | _O_NONBLOCK | _O_CLOEXEC)
            except OSError:
                opened = None
            if opened is not None:
                try:
                    if _same_open_file(file, opened):
                        self._direct_fd = opened
                    else:
                        os.close(opened)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.close(opened)
                    raise

    def _require_file(self) -> io.BufferedReader:
        file = self._file_ref()
        if file is None:
            raise RuntimeError("Backing file has been closed or garbage-collected.")
        return file

    @property
    def is_direct(self) -> bool:
        with self._lock:
            return self._direct_fd is not None

    @property
    def sector_size(self) -> int:
        return self._sector_size

    def disable_direct(self) -> None:
        with self._lock:
            if self._direct_fd is not None:
                self._retired_fds.append(self._direct_fd)
                self._direct_fd = None

    def file_size(self) -> int | None:
        file = self._file_ref()
        if file is None:
            return None
        try:
            return os.fstat(file.fileno()).st_size
        except (OSError, ValueError):
            return None

    def read_direct_chunk(self, target: memoryview, offset: int) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
            fd = self._direct_fd
        if fd is None:
            raise _DowngradeDirectError
        try:
            return os.preadv(fd, [target], offset)  # type: ignore[attr-defined]
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                raise _DowngradeDirectError from exc
            raise

    def read_buffered_chunk(self, target: memoryview, offset: int) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
        file = self._require_file()
        return os.preadv(file.fileno(), [target], offset)  # type: ignore[attr-defined]

    def after_buffered_read(self, aligned_offset: int, aligned_length: int) -> None:
        if aligned_length <= 0:
            return
        file = self._file_ref()
        if file is None:
            return
        posix_fadvise = cast(Callable[[int, int, int, int], None] | None, getattr(os, "posix_fadvise", None))
        if posix_fadvise is not None:
            with contextlib.suppress(OSError, ValueError):
                posix_fadvise(file.fileno(), aligned_offset, aligned_length, _POSIX_FADV_DONTNEED)

    def reap_retired(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._direct_fd is not None:
                self._retired_fds.append(self._direct_fd)
                self._direct_fd = None
            to_close, self._retired_fds = self._retired_fds, []
        for fd in to_close:
            with contextlib.suppress(OSError):
                os.close(fd)


def _open_verified_posix_fd(ref: FileRef, *, direct: bool) -> tuple[int, bool]:
    """Open ``ref.path`` non-blockingly and verify regular-file and ``FileRef`` identity."""
    base_flags = os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC
    fd: int | None = None
    opened_direct = False
    if direct and _O_DIRECT:
        try:
            fd = os.open(ref.path, base_flags | _O_DIRECT)
            opened_direct = True
        except OSError:
            fd = None
    if fd is None:
        fd = os.open(ref.path, base_flags)
    try:
        ref.verify_fd(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    return fd, opened_direct


class _PosixFileRefBackend:
    """POSIX handle-free ``FileRef`` backend preferring ``O_DIRECT`` with verified reopen."""

    def __init__(self, ref: FileRef, *, direct_io: bool) -> None:
        self._ref = ref
        self._sector_size = DEFAULT_SECTOR_SIZE
        self._lock = threading.Lock()
        self._direct_drained = threading.Condition(self._lock)
        self._active_direct = 0
        self._closing_retired = 0
        self._direct_fd: int | None = None
        self._buffered_fd: int | None = None
        self._retired_fds: list[int] = []
        self._closed = False

        fd, opened_direct = _open_verified_posix_fd(ref, direct=direct_io)
        if opened_direct:
            self._direct_fd = fd
        else:
            self._buffered_fd = fd

    @property
    def is_direct(self) -> bool:
        with self._lock:
            return self._direct_fd is not None

    @property
    def sector_size(self) -> int:
        return self._sector_size

    def disable_direct(self) -> None:
        to_close: list[int] = []
        with self._lock:
            if self._direct_fd is not None:
                self._retired_fds.append(self._direct_fd)
                self._direct_fd = None
            while self._active_direct > 0:
                self._direct_drained.wait()
            if self._retired_fds:
                to_close, self._retired_fds = self._retired_fds, []
                self._closing_retired += 1
            else:
                while self._closing_retired > 0:
                    self._direct_drained.wait()
        if to_close:
            try:
                for fd in to_close:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            finally:
                with self._lock:
                    self._closing_retired -= 1
                    if self._closing_retired == 0:
                        self._direct_drained.notify_all()

    def reap_retired(self) -> None:
        with self._lock:
            to_close, self._retired_fds = self._retired_fds, []
        for fd in to_close:
            with contextlib.suppress(OSError):
                os.close(fd)

    def file_size(self) -> int | None:
        with self._lock:
            if self._closed:
                return None
            fd = self._direct_fd if self._direct_fd is not None else self._buffered_fd
        if fd is None:
            return self._ref.size
        try:
            return os.fstat(fd).st_size
        except OSError:
            return None

    def read_direct_chunk(self, target: memoryview, offset: int) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
            fd = self._direct_fd
            if fd is None:
                raise _DowngradeDirectError
            self._active_direct += 1
        preadv = cast(Callable[[int, Sequence[memoryview], int], int], getattr(os, "preadv"))  # noqa: B009
        try:
            return preadv(fd, [target], offset)
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                raise _DowngradeDirectError from exc
            raise
        finally:
            with self._lock:
                self._active_direct -= 1
                if self._active_direct == 0:
                    self._direct_drained.notify_all()

    def _ensure_buffered_fd(self) -> int:
        with self._lock:
            while not self._closed and (
                self._active_direct > 0 or self._closing_retired > 0 or self._retired_fds
            ):
                self._direct_drained.wait()
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
            if self._buffered_fd is not None:
                return self._buffered_fd

        opened, _ = _open_verified_posix_fd(self._ref, direct=False)

        duplicate: int | None = None
        with self._lock:
            if self._closed:
                duplicate = opened
                chosen = -1
            elif self._buffered_fd is None:
                self._buffered_fd = opened
                chosen = opened
            else:
                duplicate = opened
                chosen = self._buffered_fd
        if duplicate is not None:
            with contextlib.suppress(OSError):
                os.close(duplicate)
        if chosen < 0:
            raise RuntimeError("DirectFileReader handle is closed.")
        return chosen

    def read_buffered_chunk(self, target: memoryview, offset: int) -> int:
        fd = self._ensure_buffered_fd()
        preadv = cast(Callable[[int, Sequence[memoryview], int], int], getattr(os, "preadv"))  # noqa: B009
        return preadv(fd, [target], offset)

    def after_buffered_read(self, aligned_offset: int, aligned_length: int) -> None:
        if aligned_length <= 0:
            return
        with self._lock:
            fd = None if self._closed else self._buffered_fd
        if fd is None:
            return
        posix_fadvise = cast(Callable[[int, int, int, int], None] | None, getattr(os, "posix_fadvise", None))
        if posix_fadvise is not None:
            with contextlib.suppress(OSError):
                posix_fadvise(fd, aligned_offset, aligned_length, _POSIX_FADV_DONTNEED)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._direct_drained.notify_all()
            if self._direct_fd is not None:
                self._retired_fds.append(self._direct_fd)
                self._direct_fd = None
            while self._active_direct > 0 or self._closing_retired > 0:
                self._direct_drained.wait()
            if self._buffered_fd is not None:
                self._retired_fds.append(self._buffered_fd)
                self._buffered_fd = None
            to_close, self._retired_fds = self._retired_fds, []
        for fd in to_close:
            with contextlib.suppress(OSError):
                os.close(fd)


class _Overlapped(ctypes.Structure):
    _fields_ = (
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    )


class _FileTime(ctypes.Structure):
    _fields_ = (
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    )


class _ByHandleFileInfo(ctypes.Structure):
    _fields_ = (
        ("dwFileAttributes", ctypes.c_uint32),
        ("ftCreationTime", _FileTime),
        ("ftLastAccessTime", _FileTime),
        ("ftLastWriteTime", _FileTime),
        ("dwVolumeSerialNumber", ctypes.c_uint32),
        ("nFileSizeHigh", ctypes.c_uint32),
        ("nFileSizeLow", ctypes.c_uint32),
        ("nNumberOfLinks", ctypes.c_uint32),
        ("nFileIndexHigh", ctypes.c_uint32),
        ("nFileIndexLow", ctypes.c_uint32),
    )


@dataclass(slots=True)
class _WinDirectHandle:
    """Win32 direct handle with optional sole-owner CRT fd from ``msvcrt.open_osfhandle``."""

    handle: int
    fd: int | None = None


def _open_win32_direct_ref_with_osfhandle(
    open_direct: Callable[[str], int],
    close_handle: Callable[[int], None],
    open_osfhandle: Callable[[int, int], int],
    ref: FileRef,
) -> _WinDirectHandle | None:
    """Open a direct Win32 handle, transfer sole ownership to a CRT fd, and verify ``ref``.

    Returns ``None`` only when direct opening or CRT wrapping is refused (allowing
    buffered fallback). Propagates :class:`OSError` immediately on ``verify_fd`` mismatch.
    """
    try:
        raw_handle = open_direct(str(ref.path))
    except OSError:
        return None
    try:
        fd = open_osfhandle(raw_handle, os.O_RDONLY)
    except OSError:
        with contextlib.suppress(OSError):
            close_handle(raw_handle)
        return None
    except BaseException:
        with contextlib.suppress(OSError):
            close_handle(raw_handle)
        raise
    # Sole ownership of `raw_handle` now belongs to `fd`; only `os.close(fd)` may close it.
    try:
        ref.verify_fd(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    return _WinDirectHandle(handle=raw_handle, fd=fd)


@dataclass(frozen=True, slots=True)
class _Win32IO:
    open_direct: Callable[[str], int]
    read_at: Callable[[int, memoryview, int], int]
    close_handle: Callable[[int], None]
    sector_size: Callable[[str], int]
    same_handle_file: Callable[[int, io.BufferedReader], bool] | None = None
    open_direct_ref: Callable[[FileRef], _WinDirectHandle | None] | None = None


@cache
def _configure_kernel32() -> object:
    windll = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    windll.CreateFileW.argtypes = (
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    )
    windll.CreateFileW.restype = ctypes.c_void_p
    windll.ReadFile.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(_Overlapped),
    )
    windll.ReadFile.restype = ctypes.c_int
    windll.CloseHandle.argtypes = (ctypes.c_void_p,)
    windll.CloseHandle.restype = ctypes.c_int
    windll.GetDiskFreeSpaceW.argtypes = (
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    )
    windll.GetDiskFreeSpaceW.restype = ctypes.c_int
    windll.GetVolumePathNameW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
    windll.GetVolumePathNameW.restype = ctypes.c_int
    windll.GetFileInformationByHandle.argtypes = (ctypes.c_void_p, ctypes.POINTER(_ByHandleFileInfo))
    windll.GetFileInformationByHandle.restype = ctypes.c_int
    windll.GetFinalPathNameByHandleW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32)
    windll.GetFinalPathNameByHandleW.restype = ctypes.c_uint32
    return windll


@cache
def _default_win32_io() -> _Win32IO:
    if sys.platform != "win32":
        raise OSError("Windows Direct I/O is only available on win32.")

    windll = _configure_kernel32()
    invalid_handle = ctypes.c_void_p(-1).value

    def _raise_win_error(action: str, err: int) -> OSError:
        return OSError(errno.EIO, f"{action} failed with Windows error {err}", None, err)

    def open_direct(path: str) -> int:
        handle = windll.CreateFileW(  # type: ignore[attr-defined]
            path,
            _GENERIC_READ,
            _FILE_SHARE_READ | _FILE_SHARE_WRITE | _FILE_SHARE_DELETE,
            None,
            _OPEN_EXISTING,
            _FILE_FLAG_NO_BUFFERING | _FILE_FLAG_RANDOM_ACCESS,
            None,
        )
        if handle is None or handle == invalid_handle:
            raise _raise_win_error("CreateFileW", ctypes.get_last_error())
        return int(handle)

    def read_at(handle: int, target: memoryview, offset: int) -> int:
        _validate_int(offset, "offset", minimum=0)
        if offset >= (1 << 64):
            raise ValueError(f"offset exceeds 64-bit Win32 range: {offset}.")
        if len(target) == 0:
            return 0
        chunk_len = min(len(target), _WIN32_MAX_READ_BYTES)
        overlapped = _Overlapped(
            Internal=0,
            InternalHigh=0,
            Offset=offset & 0xFFFFFFFF,
            OffsetHigh=(offset >> 32) & 0xFFFFFFFF,
            hEvent=None,
        )
        bytes_read = ctypes.c_uint32(0)
        ok = windll.ReadFile(  # type: ignore[attr-defined]
            ctypes.c_void_p(handle),
            ctypes.c_void_p(_buffer_pointer(target)),
            chunk_len,
            ctypes.byref(bytes_read),
            ctypes.byref(overlapped),
        )
        if not ok:
            err = ctypes.get_last_error()
            if err == _ERROR_HANDLE_EOF:
                return 0
            raise _raise_win_error("ReadFile", err)
        return int(bytes_read.value)

    def close_handle(handle: int) -> None:
        windll.CloseHandle(ctypes.c_void_p(handle))  # type: ignore[attr-defined]

    def sector_size(path: str) -> int:
        try:
            abs_path = str(Path(path).resolve())
        except OSError:
            abs_path = path
        vol_buf = ctypes.create_unicode_buffer(max(260, len(abs_path) + 8))
        if windll.GetVolumePathNameW(abs_path, vol_buf, len(vol_buf)):  # type: ignore[attr-defined]
            root: str | None = vol_buf.value
        else:
            drive, _ = os.path.splitdrive(abs_path)
            root = f"{drive}\\" if drive else None
        spc, bps, free_c, total_c = (ctypes.c_uint32(0) for _ in range(4))
        ok = windll.GetDiskFreeSpaceW(  # type: ignore[attr-defined]
            root, ctypes.byref(spc), ctypes.byref(bps), ctypes.byref(free_c), ctypes.byref(total_c)
        )
        if not ok:
            return DEFAULT_SECTOR_SIZE
        value = int(bps.value)
        if value <= 0 or (value & (value - 1)) != 0:
            return DEFAULT_SECTOR_SIZE
        return max(DEFAULT_SECTOR_SIZE, value)

    def same_handle_file(direct_handle: int, file: io.BufferedReader) -> bool:
        try:
            orig_handle = msvcrt.get_osfhandle(file.fileno())
        except (OSError, ValueError):
            return False
        info_a = _ByHandleFileInfo()
        info_b = _ByHandleFileInfo()
        fn = windll.GetFileInformationByHandle  # type: ignore[attr-defined]
        if not fn(ctypes.c_void_p(direct_handle), ctypes.byref(info_a)):
            return False
        if not fn(ctypes.c_void_p(orig_handle), ctypes.byref(info_b)):
            return False
        return (info_a.dwVolumeSerialNumber, info_a.nFileIndexHigh, info_a.nFileIndexLow) == (
            info_b.dwVolumeSerialNumber,
            info_b.nFileIndexHigh,
            info_b.nFileIndexLow,
        )

    def open_direct_ref(ref: FileRef) -> _WinDirectHandle | None:
        return _open_win32_direct_ref_with_osfhandle(
            open_direct,
            close_handle,
            msvcrt.open_osfhandle,
            ref,
        )

    return _Win32IO(
        open_direct=open_direct,
        read_at=read_at,
        close_handle=close_handle,
        sector_size=sector_size,
        same_handle_file=same_handle_file,
        open_direct_ref=open_direct_ref,
    )


def _resolve_open_path(file: io.BufferedReader) -> str:
    if getattr(file, "closed", False):
        return ""
    if sys.platform == "win32":
        windll = _configure_kernel32()
        try:
            os_handle = msvcrt.get_osfhandle(file.fileno())
            size = windll.GetFinalPathNameByHandleW(ctypes.c_void_p(os_handle), None, 0, 0)  # type: ignore[attr-defined]
            if size > 0:
                buf = ctypes.create_unicode_buffer(size + 1)
                written = windll.GetFinalPathNameByHandleW(  # type: ignore[attr-defined]
                    ctypes.c_void_p(os_handle), buf, len(buf), 0
                )
                if 0 < written < len(buf):
                    return buf.value
        except (OSError, ValueError):
            pass
    raw_name = getattr(file, "name", None)
    if isinstance(raw_name, (str, bytes, os.PathLike)):
        return str(Path(os.fsdecode(raw_name)).absolute())
    return ""


def _is_win_downgrade_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    return winerror in _WIN_DOWNGRADE_ERRORS


class _FallbackToCallerFileError(Exception):
    """Signals that the path could not be verified and buffered reads must use caller's file."""


class _WindowsBackend:
    """Windows ``FILE_FLAG_NO_BUFFERING`` backend with pooled handles and identity verification."""

    def __init__(
        self,
        file: io.BufferedReader,
        *,
        direct_io: bool,
        max_pool_handles: int,
        win32: _Win32IO | None = None,
    ) -> None:
        self._file_ref = weakref.ref(file)
        self._path = _resolve_open_path(file)
        self._win32 = _default_win32_io() if win32 is None else win32
        raw_sector = self._win32.sector_size(self._path) if self._path else DEFAULT_SECTOR_SIZE
        self._sector_size = max(DEFAULT_SECTOR_SIZE, raw_sector)
        _validate_power_of_two(self._sector_size, "sector_size")

        self._lock = threading.Lock()
        self._caller_file_lock = threading.Lock()
        self._direct_active = False
        self._use_caller_file = not self._path
        self._closed = False

        self._direct_pool = _ResourcePool(
            self._open_verified_direct,
            self._win32.close_handle,
            max_idle=max_pool_handles,
        )
        self._buffered_pool = _ResourcePool(
            self._open_verified_buffered,
            lambda f: f.close(),
            max_idle=max_pool_handles,
        )

        if direct_io and self._path:
            try:
                handle = self._open_verified_direct()
            except OSError:
                self._direct_pool.drain_and_close()
            else:
                self._direct_active = True
                self._direct_pool.seed(handle)
        else:
            self._direct_pool.drain_and_close()

    def _require_file(self) -> io.BufferedReader:
        file = self._file_ref()
        if file is None:
            raise RuntimeError("Backing file has been closed or garbage-collected.")
        return file

    @property
    def is_direct(self) -> bool:
        with self._lock:
            return self._direct_active

    @property
    def sector_size(self) -> int:
        return self._sector_size

    def _verify_direct_handle(self, handle: int) -> bool:
        file = self._file_ref()
        if file is None:
            return False
        if self._win32.same_handle_file is not None:
            return self._win32.same_handle_file(handle, file)
        try:
            return _same_open_file(file, self._path)
        except OSError:
            return False

    def _open_verified_direct(self) -> int:
        if not self._path:
            raise OSError("Cannot open direct handle without filesystem path.")
        opened = self._win32.open_direct(self._path)
        try:
            if not self._verify_direct_handle(opened):
                raise OSError("Opened direct path no longer matches original file.")
        except BaseException:
            with contextlib.suppress(OSError):
                self._win32.close_handle(opened)
            raise
        return opened

    def _open_verified_buffered(self) -> io.FileIO:
        if not self._path:
            raise _FallbackToCallerFileError
        file = self._require_file()
        try:
            opened = open(self._path, "rb", buffering=0)  # noqa: SIM115 - owned by _buffered_pool
        except OSError as exc:
            raise _FallbackToCallerFileError from exc
        try:
            if not _same_open_file(file, opened.fileno()):
                raise _FallbackToCallerFileError
        except BaseException:
            with contextlib.suppress(OSError):
                opened.close()
            raise
        return opened

    def disable_direct(self) -> None:
        with self._lock:
            self._direct_active = False
        self._direct_pool.drain_and_close()

    def file_size(self) -> int | None:
        file = self._file_ref()
        if file is None:
            return None
        try:
            return os.fstat(file.fileno()).st_size
        except (OSError, ValueError):
            return None

    def read_direct_chunk(self, target: memoryview, offset: int) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
            if not self._direct_active:
                raise _DowngradeDirectError
        try:
            handle = self._direct_pool.checkout()
        except (_PoolClosedError, OSError) as exc:
            raise _DowngradeDirectError from exc

        retire = False
        try:
            return self._win32.read_at(handle, target, offset)
        except OSError as exc:
            if _is_win_downgrade_error(exc):
                retire = True
                raise _DowngradeDirectError from exc
            raise
        finally:
            self._direct_pool.checkin(handle, retire=retire)

    def read_buffered_chunk(self, target: memoryview, offset: int) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader handle is closed.")
            use_caller = self._use_caller_file
        if not use_caller:
            try:
                buffered = self._buffered_pool.checkout()
            except (_PoolClosedError, _FallbackToCallerFileError):
                with self._lock:
                    self._use_caller_file = True
                self._buffered_pool.drain_and_close()
            else:
                try:
                    buffered.seek(offset)
                    return buffered.readinto(target) or 0
                finally:
                    self._buffered_pool.checkin(buffered)

        file = self._require_file()
        with self._caller_file_lock:
            file.seek(offset)
            return file.readinto(target) or 0

    def after_buffered_read(self, _aligned_offset: int, _aligned_length: int) -> None:
        return None

    def reap_retired(self) -> None:
        return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._direct_active = False
        self._direct_pool.drain_and_close()
        self._buffered_pool.drain_and_close()


class _WindowsFileRefBackend:
    """Windows handle-free ``FileRef`` backend with single verified direct or buffered handle."""

    def __init__(
        self,
        ref: FileRef,
        *,
        direct_io: bool,
        sector_size: int,
        win32: _Win32IO | None = None,
    ) -> None:
        self._ref = ref
        self._win32 = _default_win32_io() if win32 is None else win32
        self._sector_size = sector_size
        self._io_lock = threading.Lock()
        self._lock = threading.Lock()
        self._direct_handle: _WinDirectHandle | None = None
        self._buffered_file: io.FileIO | None = None
        self._retired_direct: list[_WinDirectHandle] = []
        self._closed = False

        if direct_io:
            self._direct_handle = self._try_open_direct()
        if self._direct_handle is None:
            self._buffered_file = self._open_verified_buffered()

    def _close_direct_handle(self, direct_handle: _WinDirectHandle) -> None:
        if direct_handle.fd is not None:
            os.close(direct_handle.fd)
        else:
            self._win32.close_handle(direct_handle.handle)

    def _try_open_direct(self) -> _WinDirectHandle | None:
        if self._win32.open_direct_ref is None:
            return None
        return self._win32.open_direct_ref(self._ref)

    def _open_verified_buffered(self) -> io.FileIO:
        opened = open(self._ref.path, "rb", buffering=0)  # noqa: SIM115 - owned by backend
        try:
            self._ref.verify_fd(opened.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                opened.close()
            raise
        return opened

    @property
    def is_direct(self) -> bool:
        with self._lock:
            return self._direct_handle is not None

    @property
    def sector_size(self) -> int:
        return self._sector_size

    def disable_direct(self) -> None:
        with self._io_lock:
            with self._lock:
                if self._direct_handle is not None:
                    self._retired_direct.append(self._direct_handle)
                    self._direct_handle = None
                to_close, self._retired_direct = self._retired_direct, []
            for dh in to_close:
                with contextlib.suppress(OSError):
                    self._close_direct_handle(dh)

    def reap_retired(self) -> None:
        with self._lock:
            to_close, self._retired_direct = self._retired_direct, []
        for dh in to_close:
            with contextlib.suppress(OSError):
                self._close_direct_handle(dh)

    def file_size(self) -> int | None:
        with self._lock:
            if self._closed:
                return None
            dh = self._direct_handle
            buffered = self._buffered_file
        try:
            if dh is not None and dh.fd is not None:
                return os.fstat(dh.fd).st_size
            if buffered is not None:
                return os.fstat(buffered.fileno()).st_size
            return self._ref.path.stat().st_size
        except (OSError, ValueError):
            return None

    def read_direct_chunk(self, target: memoryview, offset: int) -> int:
        with self._io_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("DirectFileReader handle is closed.")
                dh = self._direct_handle
            if dh is None:
                raise _DowngradeDirectError
            try:
                return self._win32.read_at(dh.handle, target, offset)
            except OSError as exc:
                if _is_win_downgrade_error(exc):
                    raise _DowngradeDirectError from exc
                raise

    def read_buffered_chunk(self, target: memoryview, offset: int) -> int:
        with self._io_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("DirectFileReader handle is closed.")
                buffered = self._buffered_file
            if buffered is None:
                opened = self._open_verified_buffered()
                with self._lock:
                    if self._closed:
                        to_close_now = True
                    else:
                        self._buffered_file = opened
                        buffered = opened
                        to_close_now = False
                if to_close_now:
                    with contextlib.suppress(OSError):
                        opened.close()
                    raise RuntimeError("DirectFileReader handle is closed.")
            assert buffered is not None
            buffered.seek(offset)
            return buffered.readinto(target) or 0

    def after_buffered_read(self, _aligned_offset: int, _aligned_length: int) -> None:
        return None

    def close(self) -> None:
        with self._io_lock, self._lock:
            self._closed = True
            if self._direct_handle is not None:
                self._retired_direct.append(self._direct_handle)
                self._direct_handle = None
            direct_to_close, self._retired_direct = self._retired_direct, []
            buffered, self._buffered_file = self._buffered_file, None
        for dh in direct_to_close:
            with contextlib.suppress(OSError):
                self._close_direct_handle(dh)
        if buffered is not None:
            with contextlib.suppress(OSError):
                buffered.close()


class _FileRefHandleCache:
    """Bounded LRU of idle verified handles keyed by :class:`FileRef`.

    Keeps at most ``max_idle`` idle handles cached at rest; active reads check
    out a handle for the duration of file I/O and release it immediately upon
    completion, bounding open handles to ``max_idle + active_reads``.
    """

    def __init__(
        self,
        create: Callable[[FileRef], _ManagedFileHandle],
        *,
        max_idle: int = DEFAULT_MAX_IDLE_HANDLES,
    ) -> None:
        _validate_int(max_idle, "max_idle_handles", minimum=0)
        self._create = create
        self._max_idle = max_idle
        self._lock = threading.Lock()
        self._idle: OrderedDict[FileRef, _ManagedFileHandle] = OrderedDict()
        self._closed = False

    @property
    def max_idle(self) -> int:
        return self._max_idle

    @property
    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    @staticmethod
    def _safe_close(handle: _ManagedFileHandle) -> None:
        with contextlib.suppress(OSError):
            handle.close()

    def acquire(self, ref: FileRef) -> _ManagedFileHandle:
        evicted: _ManagedFileHandle | None = None
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectFileReader is closed.")
            cached = self._idle.pop(ref, None)
            if cached is not None:
                return cached
            if self._max_idle > 0 and len(self._idle) >= self._max_idle:
                _, evicted = self._idle.popitem(last=False)
        if evicted is not None:
            self._safe_close(evicted)

        handle = self._create(ref)
        with self._lock:
            closed = self._closed
        if closed:
            self._safe_close(handle)
            raise RuntimeError("DirectFileReader is closed.")
        return handle

    def release(self, ref: FileRef, handle: _ManagedFileHandle, *, retire: bool = False) -> None:
        if not retire:
            try:
                handle.reap_retired()
            except BaseException:
                self._safe_close(handle)
                raise
        to_close: list[_ManagedFileHandle] = []
        with self._lock:
            if retire or self._closed or self._max_idle == 0:
                to_close.append(handle)
            else:
                duplicate = self._idle.pop(ref, None)
                if duplicate is not None:
                    to_close.append(duplicate)
                self._idle[ref] = handle
                while len(self._idle) > self._max_idle:
                    _, evicted = self._idle.popitem(last=False)
                    to_close.append(evicted)
        for stale in to_close:
            self._safe_close(stale)

    def drain_and_close(self) -> None:
        with self._lock:
            self._closed = True
            handles = list(self._idle.values())
            self._idle.clear()
        for handle in handles:
            self._safe_close(handle)


@dataclass(slots=True)
class _Scratch:
    region: host_memory.AlignedRegion
    size: int
    base_ptr: int

    def close(self) -> None:
        with contextlib.suppress(BufferError, OSError):
            self.region.close()


@dataclass(frozen=True, slots=True)
class _PreparedItem:
    request: DirectReadRequest
    span: AlignedSpan
    dest_bytes: memoryview


@dataclass(slots=True)
class _FileGroup:
    source: FileSource
    sector: int
    handle: _ManagedFileHandle | None
    items: list[_PreparedItem]


class DirectFileReader:
    """Reusable parallel Direct I/O reader for ``FileSlice`` checkpoint spans.

    Legacy ``io.BufferedReader`` sources keep weak-referenced handles tied to
    the caller's open reader. Handle-free :class:`FileRef` sources use a
    bounded idle-handle LRU (default ``max_idle_handles=32``) keyed by
    :class:`FileRef`, bounding total open handles to
    ``max_idle_handles + active_reads`` and verifying ``FileRef.verify_fd()``
    on every newly opened descriptor.
    """

    def __init__(
        self,
        *,
        direct_io: bool = True,
        max_workers: int | None = None,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        coalesce_gap: int = DEFAULT_COALESCE_GAP,
        coalesce_max_bytes: int = DEFAULT_COALESCE_MAX_BYTES,
        coalesce_threshold: int = DEFAULT_COALESCE_THRESHOLD,
        max_idle_handles: int = DEFAULT_MAX_IDLE_HANDLES,
        win32_io: _Win32IO | None = None,
    ) -> None:
        _validate_int(chunk_bytes, "chunk_bytes", minimum=1)
        if chunk_bytes % DEFAULT_SECTOR_SIZE != 0:
            raise ValueError(f"chunk_bytes must be a multiple of {DEFAULT_SECTOR_SIZE}, got {chunk_bytes}.")
        _validate_int(coalesce_gap, "coalesce_gap", minimum=0)
        _validate_int(coalesce_max_bytes, "coalesce_max_bytes", minimum=1)
        if coalesce_max_bytes % DEFAULT_SECTOR_SIZE != 0:
            raise ValueError(
                f"coalesce_max_bytes must be a multiple of {DEFAULT_SECTOR_SIZE}, got {coalesce_max_bytes}."
            )
        _validate_int(coalesce_threshold, "coalesce_threshold", minimum=0)
        _validate_int(max_idle_handles, "max_idle_handles", minimum=0)
        if max_workers is not None:
            _validate_int(max_workers, "max_workers", minimum=1)

        default_workers = min(8, max(4, os.process_cpu_count() or 4))
        self._direct_io = direct_io
        self._max_workers = default_workers if max_workers is None else max_workers
        self._chunk_bytes = chunk_bytes
        self._coalesce_gap = coalesce_gap
        self._coalesce_max_bytes = coalesce_max_bytes
        self._coalesce_threshold = coalesce_threshold
        self._win32_io = win32_io

        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._gate = _CloseGate()
        self._active_task = threading.local()
        self._handles: weakref.WeakKeyDictionary[
            io.BufferedReader, tuple[_ManagedFileHandle, weakref.finalize[[], Any]]
        ] = weakref.WeakKeyDictionary()
        self._ref_handles = _FileRefHandleCache(
            self._create_ref_handle,
            max_idle=max_idle_handles,
        )
        self._pool: ThreadPoolExecutor | None = None
        self._scratch_pool: _ResourcePool[_Scratch] = _ResourcePool(
            None,
            lambda scratch: scratch.close(),
            max_idle=max(self._max_workers, 4),
        )

    @property
    def max_idle_handles(self) -> int:
        """Maximum idle :class:`FileRef` handles retained by this reader's LRU."""
        return self._ref_handles.max_idle

    @property
    def idle_handle_count(self) -> int:
        """Current number of idle :class:`FileRef` handles parked in this reader's LRU."""
        return self._ref_handles.idle_count

    def _enter_gate(self) -> contextlib.AbstractContextManager[None]:
        allow_closing = bool(getattr(self._active_task, "depth", 0) > 0)
        return self._gate.enter(allow_closing=allow_closing)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @staticmethod
    def _allocate_scratch(size: int, alignment: int) -> _Scratch:
        page_unit = max(DEFAULT_SECTOR_SIZE, mmap.PAGESIZE)
        extra = max(0, alignment - mmap.PAGESIZE)
        new_size = -(-(size + extra) // page_unit) * page_unit
        region = host_memory.allocate_aligned_region(new_size)
        mv = memoryview(region)
        try:
            base_ptr = _buffer_pointer(mv)
        finally:
            mv.release()
        pad = (-base_ptr) % alignment
        if pad + size > new_size:
            region.close()
            raise ValueError(f"Allocated scratch buffer cannot satisfy {alignment}-byte sector alignment.")
        return _Scratch(region=region, size=new_size, base_ptr=base_ptr)

    def _win32_sector_size(self, path: str) -> int:
        win32 = _default_win32_io() if self._win32_io is None else self._win32_io
        raw_sector = win32.sector_size(path) if path else DEFAULT_SECTOR_SIZE
        sector = max(DEFAULT_SECTOR_SIZE, raw_sector)
        _validate_power_of_two(sector, "sector_size")
        return sector

    def _ref_sector_size(self, ref: FileRef) -> int:
        if self._win32_io is not None or sys.platform == "win32":
            return self._win32_sector_size(str(ref.path))
        return DEFAULT_SECTOR_SIZE

    def _create_ref_handle(self, ref: FileRef) -> _ManagedFileHandle:
        if self._win32_io is not None or sys.platform == "win32":
            sector = self._win32_sector_size(str(ref.path))
            backend: _IOBackend = _WindowsFileRefBackend(
                ref,
                direct_io=self._direct_io,
                sector_size=sector,
                win32=self._win32_io,
            )
        else:
            backend = _PosixFileRefBackend(ref, direct_io=self._direct_io)
        return _ManagedFileHandle(backend)

    @contextmanager
    def _checkout_ref_handle(self, ref: FileRef) -> Iterator[_ManagedFileHandle]:
        handle = self._ref_handles.acquire(ref)
        retire = False
        try:
            yield handle
        except OSError:
            retire = True
            raise
        finally:
            self._ref_handles.release(ref, handle, retire=retire)

    def _create_handle(self, file: io.BufferedReader) -> _ManagedFileHandle:
        if self._win32_io is not None or sys.platform == "win32":
            backend: _IOBackend = _WindowsBackend(
                file,
                direct_io=self._direct_io,
                max_pool_handles=max(self._max_workers, 4),
                win32=self._win32_io,
            )
        else:
            backend = _PosixBackend(file, direct_io=self._direct_io)
        return _ManagedFileHandle(backend)

    def _handle_for(self, file: io.BufferedReader) -> _ManagedFileHandle:
        if getattr(file, "closed", False):
            raise ValueError("I/O operation on closed file.")
        with self._lock:
            entry = self._handles.get(file)
            if entry is not None:
                return entry[0]

        new_handle = self._create_handle(file)
        chosen = new_handle
        duplicate: _ManagedFileHandle | None = None
        with self._lock:
            existing = self._handles.get(file)
            if existing is not None:
                duplicate = new_handle
                chosen = existing[0]
            else:
                fin: weakref.finalize[[], Any] = weakref.finalize(file, new_handle.close)
                fin.atexit = False
                self._handles[file] = (new_handle, fin)
        if duplicate is not None:
            duplicate.close()
        return chosen

    def is_direct(self, file: FileSource) -> bool:
        """Return whether Direct I/O is currently active for ``file``."""
        with self._enter_gate():
            if isinstance(file, FileRef):
                with self._checkout_ref_handle(file) as handle:
                    return handle.is_direct
            return self._handle_for(file).is_direct

    def sector_size(self, file: FileSource) -> int:
        """Return the required alignment sector size in bytes for ``file``."""
        with self._enter_gate():
            if isinstance(file, FileRef):
                return self._ref_sector_size(file)
            return self._handle_for(file).sector_size

    def read_aligned(
        self,
        file: FileSource,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        destination: memoryview,
    ) -> int:
        """Read one already-aligned span from ``file`` into ``destination``."""
        if destination.readonly:
            raise ValueError("Aligned read target must be writable.")
        if not destination.c_contiguous:
            raise ValueError("Aligned read target must be C-contiguous.")
        with self._enter_gate():
            byte_view, temp_view = _normalize_byte_view(destination)
            try:
                if isinstance(file, FileRef):
                    with self._checkout_ref_handle(file) as handle:
                        return handle.read_aligned(
                            aligned_offset,
                            aligned_length,
                            min_required_bytes,
                            byte_view,
                        )
                return self._handle_for(file).read_aligned(
                    aligned_offset,
                    aligned_length,
                    min_required_bytes,
                    byte_view,
                )
            finally:
                if temp_view is not None:
                    temp_view.release()

    def _get_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="piper-offload-dio",
                )
            return self._pool

    def _submit_task[T](self, fn: Callable[[], T]) -> Future[T]:
        """Submit non-reentrant ``fn`` onto this reader's worker pool while keeping close gate held.

        Must only be used by internal callers (such as ``PinnedBounceRing``) whose
        ``fn`` invokes non-submitting handle reads like ``read_aligned``; calling
        ``read_into()`` or ``_submit_task()`` inside ``fn`` can deadlock the pool.
        """
        gate_lock = threading.Lock()
        gate_released = False

        def _release_once(_fut: object = None) -> None:
            nonlocal gate_released
            with gate_lock:
                if gate_released:
                    return
                gate_released = True
            self._gate.release()

        future: Future[T] | None = None
        self._gate.acquire()
        try:
            pool = self._get_pool()

            def _run() -> T:
                prev = getattr(self._active_task, "depth", 0)
                self._active_task.depth = prev + 1
                try:
                    return fn()
                finally:
                    self._active_task.depth = prev

            future = pool.submit(_run)
            future.add_done_callback(_release_once)
            return future
        except BaseException:
            if future is not None:
                future.cancel()
                while not future.done():
                    with contextlib.suppress(BaseException):
                        future.result()
            _release_once()
            raise

    def _submit_or_inline(self, tasks: Sequence[Callable[[], object]]) -> None:
        if not tasks:
            return
        if len(tasks) == 1 or self._max_workers == 1:
            for task in tasks:
                task()
            return
        pool = self._get_pool()

        futures: list[Future[object]] = []
        try:
            for task in tasks:
                futures.append(pool.submit(task))
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            for future in futures:
                while not future.done():
                    with contextlib.suppress(BaseException):
                        future.result()
            raise

    def _prepare_requests(
        self,
        requests: Sequence[DirectReadRequest],
        owned_cast_views: list[memoryview],
    ) -> dict[tuple[str, object], _FileGroup]:
        grouped: dict[tuple[str, object], _FileGroup] = {}
        for request in requests:
            source = request.source
            _validate_int(source.offset, "FileSlice.offset", minimum=0)
            _validate_int(source.length, "FileSlice.length", minimum=0)
            _validate_int(request.head_pad, "head_pad", minimum=0)
            if source.length == 0:
                continue
            dest = request.destination
            if dest.readonly:
                raise ValueError("DirectReadRequest destination must be writable.")
            if not dest.c_contiguous:
                raise ValueError("DirectReadRequest destination must be C-contiguous.")
            byte_view, temp_cast = _normalize_byte_view(dest)
            if temp_cast is not None:
                owned_cast_views.append(temp_cast)

            if isinstance(source.file, FileRef):
                key: tuple[str, object] = ("ref", source.file)
                group = grouped.get(key)
                if group is None:
                    group = _FileGroup(
                        source=source.file,
                        sector=self._ref_sector_size(source.file),
                        handle=None,
                        items=[],
                    )
                    grouped[key] = group
            else:
                key = ("file", id(source.file))
                group = grouped.get(key)
                if group is None:
                    handle = self._handle_for(source.file)
                    group = _FileGroup(
                        source=source.file,
                        sector=handle.sector_size,
                        handle=handle,
                        items=[],
                    )
                    grouped[key] = group

            span = align_span(source.offset, source.length, sector_size=group.sector)
            self._validate_target_view(request, span, byte_view, group.sector)
            group.items.append(_PreparedItem(request=request, span=span, dest_bytes=byte_view))
        return grouped

    def _execute_ref_group(
        self,
        ref: FileRef,
        sorted_items: list[_PreparedItem],
        *,
        allow_parallel_subtasks: bool,
    ) -> None:
        with self._checkout_ref_handle(ref) as handle:
            sub_views: list[memoryview] = []
            sub_tasks: list[Callable[[], object]] = []
            try:
                self._plan_file_tasks(handle, sorted_items, sub_tasks, sub_views)
                if allow_parallel_subtasks:
                    self._submit_or_inline(sub_tasks)
                else:
                    for sub_task in sub_tasks:
                        sub_task()
            finally:
                for view in sub_views:
                    view.release()

    @staticmethod
    def _validate_target_view(
        request: DirectReadRequest,
        span: AlignedSpan,
        byte_view: memoryview,
        sector: int,
    ) -> None:
        if request.aligned_target:
            if request.head_pad != span.head_pad:
                raise ValueError(
                    f"Aligned DirectReadRequest head_pad {request.head_pad} does not match "
                    f"aligned span head_pad {span.head_pad}."
                )
            if len(byte_view) < span.aligned_length:
                raise ValueError(
                    f"Aligned DirectReadRequest destination length {len(byte_view)} < {span.aligned_length}."
                )
            if _buffer_pointer(byte_view) % sector != 0:
                raise ValueError(
                    f"Aligned DirectReadRequest destination must be {sector}-byte aligned."
                )
            return
        if len(byte_view) < request.head_pad + request.source.length:
            raise ValueError(
                f"DirectReadRequest destination length {len(byte_view)} < "
                f"{request.head_pad + request.source.length}."
            )

    def read_into(self, requests: Sequence[DirectReadRequest]) -> None:
        """Execute all ``requests`` using coalesced scratch or zero-copy direct reads.

        For :class:`FileRef` sources, handles are acquired from the idle LRU
        inside each executing per-file task (never upfront across all shards)
        and released immediately once that file's I/O finishes.
        """
        with self._enter_gate():
            if not requests:
                return
            owned_views: list[memoryview] = []
            try:
                grouped = self._prepare_requests(requests, owned_views)
                if not grouped:
                    return
                if len(grouped) == 1:
                    group = next(iter(grouped.values()))
                    group.items.sort(key=lambda item: (item.span.aligned_offset, item.span.aligned_length))
                    if isinstance(group.source, FileRef):
                        self._execute_ref_group(group.source, group.items, allow_parallel_subtasks=True)
                        return
                    assert group.handle is not None
                    tasks: list[Callable[[], object]] = []
                    self._plan_file_tasks(group.handle, group.items, tasks, owned_views)
                    self._submit_or_inline(tasks)
                    return

                tasks = []
                for group in grouped.values():
                    group.items.sort(key=lambda item: (item.span.aligned_offset, item.span.aligned_length))
                    if isinstance(group.source, FileRef):
                        tasks.append(
                            functools.partial(
                                self._execute_ref_group,
                                group.source,
                                group.items,
                                allow_parallel_subtasks=False,
                            )
                        )
                    else:
                        assert group.handle is not None
                        self._plan_file_tasks(group.handle, group.items, tasks, owned_views)
                self._submit_or_inline(tasks)
            finally:
                for view in owned_views:
                    view.release()

    def _enqueue_batch(
        self,
        handle: _ManagedFileHandle,
        batch: list[_PreparedItem],
        batch_start: int,
        batch_end: int,
        chunk_step: int,
        tasks: list[Callable[[], object]],
        owned_views: list[memoryview],
    ) -> None:
        if len(batch) == 1 and batch[0].request.aligned_target:
            self._append_direct_tasks(handle, batch[0], chunk_step, tasks, owned_views)
            return
        slices = [
            (item.request.source.offset, item.span.data_length, item.request.head_pad, item.dest_bytes)
            for item in batch
        ]
        tasks.append(functools.partial(self._run_scratch_batch, handle, batch_start, batch_end, slices))

    def _plan_file_tasks(
        self,
        handle: _ManagedFileHandle,
        sorted_items: list[_PreparedItem],
        tasks: list[Callable[[], object]],
        owned_views: list[memoryview],
    ) -> None:
        sector = handle.sector_size
        chunk_step = max(sector, (self._chunk_bytes // sector) * sector)
        scratch_step = max(sector, (self._coalesce_max_bytes // sector) * sector)
        coalesce_limit = min(self._coalesce_max_bytes, scratch_step)

        batch: list[_PreparedItem] = []
        batch_start = 0
        batch_end = 0
        for item in sorted_items:
            span = item.span
            eligible = span.aligned_length <= self._coalesce_threshold and span.aligned_length <= coalesce_limit
            if eligible and not batch:
                batch, batch_start, batch_end = [item], span.aligned_offset, span.aligned_end
                continue
            if eligible and max(0, span.aligned_offset - batch_end) <= self._coalesce_gap:
                new_end = max(batch_end, span.aligned_end)
                if new_end - batch_start <= coalesce_limit:
                    batch.append(item)
                    batch_end = new_end
                    continue
            if batch:
                self._enqueue_batch(handle, batch, batch_start, batch_end, chunk_step, tasks, owned_views)
                batch = []
            if eligible:
                batch, batch_start, batch_end = [item], span.aligned_offset, span.aligned_end
            elif item.request.aligned_target:
                self._append_direct_tasks(handle, item, chunk_step, tasks, owned_views)
            else:
                self._append_unaligned_scratch_tasks(handle, item, scratch_step, tasks, owned_views)

        if batch:
            self._enqueue_batch(handle, batch, batch_start, batch_end, chunk_step, tasks, owned_views)

    @staticmethod
    def _append_direct_tasks(
        handle: _ManagedFileHandle,
        item: _PreparedItem,
        chunk_step: int,
        tasks: list[Callable[[], object]],
        owned_views: list[memoryview],
    ) -> None:
        span = item.span
        dest = item.dest_bytes
        if span.aligned_length <= chunk_step:
            min_req = span.head_pad + span.data_length
            tasks.append(
                functools.partial(handle.read_aligned, span.aligned_offset, span.aligned_length, min_req, dest)
            )
            return

        payload_end = span.aligned_offset + span.head_pad + span.data_length
        for rel in range(0, span.aligned_length, chunk_step):
            chunk_len = min(chunk_step, span.aligned_length - rel)
            chunk_off = span.aligned_offset + rel
            if chunk_off >= payload_end:
                break
            chunk_req = min(chunk_len, payload_end - chunk_off)
            sub_view = dest[rel : rel + chunk_len]
            owned_views.append(sub_view)
            tasks.append(functools.partial(handle.read_aligned, chunk_off, chunk_len, chunk_req, sub_view))

    def _append_unaligned_scratch_tasks(
        self,
        handle: _ManagedFileHandle,
        item: _PreparedItem,
        scratch_step: int,
        tasks: list[Callable[[], object]],
        owned_views: list[memoryview],
    ) -> None:
        span = item.span
        payload_start = span.aligned_offset + span.head_pad
        payload_end = payload_start + span.data_length
        dest = item.dest_bytes
        dest_base = item.request.head_pad

        for sub_off in range(span.aligned_offset, span.aligned_end, scratch_step):
            sub_end = min(span.aligned_end, sub_off + scratch_step)
            copy_start = max(sub_off, payload_start)
            copy_end = min(sub_end, payload_end)
            if copy_start >= copy_end:
                continue
            copy_len = copy_end - copy_start
            dst_off = dest_base + (copy_start - payload_start)
            sub_dest = dest[dst_off : dst_off + copy_len]
            owned_views.append(sub_dest)
            slices = [(copy_start, copy_len, 0, sub_dest)]
            tasks.append(functools.partial(self._run_scratch_batch, handle, sub_off, sub_end, slices))

    def _run_scratch_batch(
        self,
        handle: _ManagedFileHandle,
        batch_start: int,
        batch_end: int,
        slices: Sequence[tuple[int, int, int, memoryview]],
    ) -> None:
        total_len = batch_end - batch_start
        sector = handle.sector_size
        max_payload_end = max(file_off + length for file_off, length, _, _ in slices)
        min_required = max_payload_end - batch_start
        scratch = self._scratch_pool.checkout(
            accept=lambda item: ((-item.base_ptr) % sector) + total_len <= item.size,
            create=functools.partial(self._allocate_scratch, total_len, sector),
        )
        try:
            pad = (-scratch.base_ptr) % sector
            with memoryview(scratch.region)[pad : pad + total_len] as scratch_mv:
                handle.read_aligned(batch_start, total_len, min_required, scratch_mv)
                for file_off, length, dst_off, dest_bytes in slices:
                    rel = file_off - batch_start
                    dest_bytes[dst_off : dst_off + length] = scratch_mv[rel : rel + length]
        finally:
            self._scratch_pool.checkin(scratch)

    def close(self) -> None:
        """Drain active I/O calls, join workers, and release handles and scratch buffers."""
        with self._close_lock:
            opened, interrupt = self._gate.close_and_drain()
            if not opened:
                return
            with self._lock:
                pool, self._pool = self._pool, None
                entries = list(self._handles.values())
                self._handles.clear()

            pool_err = _shutdown_executor(pool)
            if interrupt is None and pool_err is not None:
                interrupt = pool_err

            for handle, fin in entries:
                try:
                    fin.detach()
                    handle.close()
                except BaseException as exc:
                    if interrupt is None:
                        interrupt = exc
            try:
                self._ref_handles.drain_and_close()
            except BaseException as exc:
                if interrupt is None:
                    interrupt = exc
            try:
                self._scratch_pool.drain_and_close()
            except BaseException as exc:
                if interrupt is None:
                    interrupt = exc
            if interrupt is not None:
                raise interrupt


def read_file_slice(
    source: FileSlice,
    destination: memoryview,
    *,
    head_pad: int = 0,
    aligned_target: bool = True,
    direct_io: bool = True,
) -> None:
    """Convenience one-shot helper reading a single :class:`FileSlice` into ``destination``."""
    with DirectFileReader(direct_io=direct_io) as reader:
        reader.read_into(
            [
                DirectReadRequest(
                    source=source,
                    destination=destination,
                    head_pad=head_pad,
                    aligned_target=aligned_target,
                )
            ]
        )


__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "DEFAULT_COALESCE_GAP",
    "DEFAULT_COALESCE_MAX_BYTES",
    "DEFAULT_COALESCE_THRESHOLD",
    "DEFAULT_MAX_IDLE_HANDLES",
    "DEFAULT_SECTOR_SIZE",
    "AlignedSpan",
    "DirectFileReader",
    "DirectReadRequest",
    "FileSource",
    "align_span",
    "read_file_slice",
    "read_file_slice_buffered",
]
