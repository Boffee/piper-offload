"""Handle-free file identity and strictly contiguous file-backed tensors."""

from __future__ import annotations

import io
import math
import os
import stat
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

import torch

from ._host_region import _validate_int
from .checkpoint_tensor import split_ranges

_MAX_BUFFERED_CHUNK_BYTES = 1 << 29  # 512 MiB per buffered readinto/pread call


def _validate_exact_int(value: int, name: str, *, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")


def _normalize_byte_view(view: memoryview) -> tuple[memoryview, memoryview | None]:
    if view.format == "B" and view.ndim == 1:
        return view, None
    cast_view = view.cast("B")
    return cast_view, cast_view


@dataclass(frozen=True, slots=True)
class FileRef:
    """Immutable, handle-free file identity captured from an open file descriptor.

    Stores the resolved filesystem path and the ``os.fstat()`` fingerprint
    (``dev``, ``ino``, ``size``, ``mtime_ns``, and POSIX ``ctime_ns``).
    Every open/reopen validates against :meth:`verify_fd` so path replacement,
    truncation, or equal-size rewrites fail loudly.
    """

    path: Path
    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise TypeError(f"FileRef.path must be a Path, got {type(self.path).__name__}.")
        object.__setattr__(self, "path", self.path.resolve())
        _validate_exact_int(self.dev, "FileRef.dev", minimum=0)
        _validate_exact_int(self.ino, "FileRef.ino", minimum=0)
        if self.ino == 0:
            raise OSError(
                f"Cannot create FileRef for {self.path}: filesystem reported st_ino == 0 "
                "(no reliable file identifier for lazy backing)."
            )
        _validate_int(self.size, "FileRef.size", minimum=0)
        _validate_exact_int(self.mtime_ns, "FileRef.mtime_ns")
        if self.ctime_ns is not None:
            _validate_exact_int(self.ctime_ns, "FileRef.ctime_ns")

    @classmethod
    def from_fd(cls, path: str | Path, fd: int) -> Self:
        """Capture a :class:`FileRef` fingerprint from ``path`` and its open descriptor ``fd``."""
        _validate_int(fd, "fd", minimum=0)
        resolved = Path(path).resolve()
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"File {resolved} is not a regular file.")
        if st.st_ino == 0:
            raise OSError(
                f"Cannot create FileRef for {resolved}: filesystem reported st_ino == 0 "
                "(no reliable file identifier for lazy backing)."
            )
        ctime_ns = None if sys.platform == "win32" else st.st_ctime_ns
        return cls(
            path=resolved,
            dev=st.st_dev,
            ino=st.st_ino,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            ctime_ns=ctime_ns,
        )

    def verify_fd(self, fd: int) -> None:
        """Verify that open descriptor ``fd`` still matches this :class:`FileRef`."""
        _validate_int(fd, "fd", minimum=0)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"File {self.path} is not a regular file.")
        mismatches: list[str] = []
        if st.st_dev != self.dev or st.st_ino != self.ino:
            mismatches.append(f"identity ({st.st_dev}, {st.st_ino}) != ({self.dev}, {self.ino})")
        if st.st_size != self.size:
            mismatches.append(f"size {st.st_size} != {self.size}")
        if st.st_mtime_ns != self.mtime_ns:
            mismatches.append(f"mtime_ns {st.st_mtime_ns} != {self.mtime_ns}")
        if self.ctime_ns is not None and st.st_ctime_ns != self.ctime_ns:
            mismatches.append(f"ctime_ns {st.st_ctime_ns} != {self.ctime_ns}")
        if mismatches:
            detail = ", ".join(mismatches)
            raise OSError(f"File {self.path} changed since FileRef was captured: {detail}.")


@dataclass(frozen=True, slots=True)
class _FileSlice:
    """Internal byte range ``[offset, offset + length)`` in an immutable :class:`FileRef`.

    Raw byte readers (Direct I/O, bounce staging, and Tier 2a fills) consume
    spans; callers describe file-backed payloads with :class:`FileBackedTensor`.
    """

    file: FileRef
    offset: int
    length: int

    def __post_init__(self) -> None:
        if not isinstance(self.file, FileRef):
            raise TypeError(f"_FileSlice.file must be a FileRef, got {type(self.file).__name__}.")
        _validate_int(self.offset, "_FileSlice.offset", minimum=0)
        _validate_int(self.length, "_FileSlice.length", minimum=0)
        if self.offset + self.length > self.file.size:
            raise ValueError(
                f"_FileSlice [{self.offset}, {self.offset + self.length}) exceeds "
                f"FileRef size {self.file.size} for {self.file.path}."
            )


def _preadv_exact(
    preadv_fn: Callable[[int, Sequence[memoryview], int], int],
    fd: int,
    offset: int,
    target: memoryview,
) -> None:
    done = 0
    total = len(target)
    while done < total:
        with target[done:total] as slice_mv:
            count = preadv_fn(fd, [slice_mv], offset + done)
        if count <= 0:
            raise OSError(f"checkpoint ended at byte {offset + done}")
        done += count


def _pread_exact(
    pread_fn: Callable[[int, int, int], bytes],
    fd: int,
    offset: int,
    target: memoryview,
) -> None:
    done = 0
    total = len(target)
    while done < total:
        chunk_len = min(total - done, _MAX_BUFFERED_CHUNK_BYTES)
        chunk = pread_fn(fd, chunk_len, offset + done)
        if not chunk:
            raise OSError(f"checkpoint ended at byte {offset + done}")
        target[done : done + len(chunk)] = chunk
        done += len(chunk)


def _seek_readinto_exact(
    stream: io.FileIO,
    offset: int,
    target: memoryview,
) -> None:
    done = 0
    total = len(target)
    stream.seek(offset)
    while done < total:
        chunk_end = min(total, done + _MAX_BUFFERED_CHUNK_BYTES)
        with target[done:chunk_end] as slice_mv:
            count = stream.readinto(slice_mv)
        if not count:
            raise OSError(f"checkpoint ended at byte {offset + done}")
        done += count


@contextmanager
def open_verified_file_ref(ref: FileRef) -> Iterator[int | io.FileIO]:
    """Open ``ref.path`` non-blockingly on POSIX, verify regular-file & ``FileRef`` identity, and close."""
    preadv = cast(
        Callable[[int, Sequence[memoryview], int], int] | None,
        getattr(os, "preadv", None),
    )
    pread = cast(
        Callable[[int, int, int], bytes] | None,
        getattr(os, "pread", None),
    )
    nonblock = getattr(os, "O_NONBLOCK", 0)
    cloexec = getattr(os, "O_CLOEXEC", 0)
    if preadv is not None or pread is not None:
        fd = os.open(ref.path, os.O_RDONLY | nonblock | cloexec)
        try:
            ref.verify_fd(fd)
            yield fd
        finally:
            os.close(fd)
        return

    if hasattr(os, "O_NONBLOCK"):
        fd = os.open(ref.path, os.O_RDONLY | nonblock | cloexec)
        try:
            ref.verify_fd(fd)
            raw = cast(io.FileIO, os.fdopen(fd, "rb", buffering=0))
        except BaseException:
            os.close(fd)
            raise
        with raw:
            yield raw
        return

    with open(ref.path, "rb", buffering=0) as raw:
        ref.verify_fd(raw.fileno())
        yield raw


def _read_opened_exact(
    handle: int | io.FileIO,
    file_offset: int,
    target: memoryview,
) -> None:
    if isinstance(handle, int):
        preadv = cast(
            Callable[[int, Sequence[memoryview], int], int] | None,
            getattr(os, "preadv", None),
        )
        if preadv is not None:
            _preadv_exact(preadv, handle, file_offset, target)
            return
        pread = cast(
            Callable[[int, int, int], bytes] | None,
            getattr(os, "pread", None),
        )
        assert pread is not None
        _pread_exact(pread, handle, file_offset, target)
        return
    _seek_readinto_exact(handle, file_offset, target)


def _read_source_buffered(
    file_source: FileRef,
    file_offset: int,
    target: memoryview,
) -> None:
    with open_verified_file_ref(file_source) as handle:
        _read_opened_exact(handle, file_offset, target)


def read_file_slice_buffered(
    source: _FileSlice,
    destination: memoryview,
    *,
    view_offset_bytes: int = 0,
    view_nbytes: int | None = None,
) -> None:
    """Read exact bytes from ``source`` into ``destination`` using positional buffered I/O.

    Opens the file, verifies :meth:`FileRef.verify_fd`, reads the exact byte
    span, and closes the descriptor immediately so no idle buffered handle is
    retained. Fails loudly with :class:`OSError` on fingerprint mismatch or
    short read / premature EOF.
    """
    _validate_int(view_offset_bytes, "view_offset_bytes", minimum=0)
    if view_nbytes is not None:
        _validate_int(view_nbytes, "view_nbytes", minimum=0)
    nbytes = source.length - view_offset_bytes if view_nbytes is None else view_nbytes
    if nbytes < 0 or view_offset_bytes + nbytes > source.length:
        raise ValueError(
            f"Requested byte span [{view_offset_bytes}, {view_offset_bytes + nbytes}) exceeds "
            f"_FileSlice length {source.length}."
        )
    if destination.readonly:
        raise ValueError("Buffered read destination must be writable.")
    if not destination.c_contiguous:
        raise ValueError("Buffered read destination must be C-contiguous.")
    if destination.nbytes < nbytes:
        raise ValueError(
            f"Buffered read destination length {destination.nbytes} is smaller than {nbytes}."
        )
    if nbytes == 0:
        return

    byte_view, temp_cast = _normalize_byte_view(destination)
    try:
        file_offset = source.offset + view_offset_bytes
        with byte_view[:nbytes] as target:
            _read_source_buffered(source.file, file_offset, target)
    finally:
        if temp_cast is not None:
            temp_cast.release()


@dataclass(frozen=True, slots=True, weakref_slot=True)
class FileBackedTensor:
    """Strictly contiguous, handle-free tensor descriptor at ``offset`` in a :class:`FileRef`.

    Holds no OS file descriptor, no stride, and no storage offset. The payload
    occupies ``[offset, offset + nbytes)`` with
    ``nbytes == numel * dtype.itemsize``, and construction rejects ranges that
    fall outside ``file.size``.
    """

    file: FileRef
    offset: int
    dtype: torch.dtype
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.file, FileRef):
            raise TypeError(f"FileBackedTensor.file must be a FileRef, got {type(self.file).__name__}.")
        _validate_int(self.offset, "FileBackedTensor.offset", minimum=0)
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"FileBackedTensor.dtype must be a torch.dtype, got {type(self.dtype).__name__}.")
        if not isinstance(self.shape, tuple):
            raise TypeError(f"FileBackedTensor.shape must be a tuple[int, ...], got {type(self.shape).__name__}.")
        for dim in self.shape:
            _validate_int(dim, "FileBackedTensor.shape dimension", minimum=0)
        end = self.offset + self.nbytes
        if end > self.file.size:
            raise ValueError(
                f"FileBackedTensor [{self.offset}, {end}) with shape {self.shape} and dtype {self.dtype} "
                f"exceeds FileRef size {self.file.size} for {self.file.path}."
            )

    @property
    def file_ref(self) -> FileRef:
        """The immutable :class:`FileRef` backing this tensor (alias of :attr:`file`)."""
        return self.file

    @property
    def nbytes(self) -> int:
        """Exact byte size of the contiguous tensor payload."""
        return math.prod(self.shape) * self.dtype.itemsize

    def _span(self) -> _FileSlice:
        return _FileSlice(self.file, self.offset, self.nbytes)

    @property
    def numel(self) -> int:
        """Total number of logical elements (``1`` for scalar ``()``, ``0`` for empty tensors)."""
        return math.prod(self.shape)

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    def reshape(self, new_shape: Sequence[int]) -> FileBackedTensor:
        """Return a metadata-only reshaped view with identical byte backing and element count."""
        if isinstance(new_shape, (str, bytes)) or not isinstance(new_shape, Sequence):
            raise TypeError(f"new_shape must be a Sequence[int], got {type(new_shape).__name__}.")

        dims: list[int] = []
        infer_idx: int | None = None
        for idx, dim in enumerate(new_shape):
            _validate_exact_int(dim, "new_shape dimension")
            if dim == -1:
                if infer_idx is not None:
                    raise ValueError(f"Only one inferred (-1) dimension is allowed in reshape, got {tuple(new_shape)}.")
                infer_idx = idx
            elif dim < 0:
                raise ValueError(f"Reshape dimension must be >= -1, got {dim}.")
            dims.append(dim)

        current_numel = self.numel
        if infer_idx is not None:
            known = math.prod(d for d in dims if d != -1)
            if known == 0 or current_numel % known != 0:
                raise ValueError(
                    f"Cannot reshape FileBackedTensor of {current_numel} elements into shape {tuple(dims)}."
                )
            dims[infer_idx] = current_numel // known
        elif math.prod(dims) != current_numel:
            raise ValueError(
                f"Cannot reshape FileBackedTensor of {current_numel} elements into shape {tuple(dims)}."
            )

        return FileBackedTensor(self.file, self.offset, self.dtype, tuple(dims))

    def split(self, sizes: tuple[int, ...], /, dim: int = 0) -> tuple[FileBackedTensor, ...]:
        """Partition logical output rows into handle-free descriptors."""
        return tuple(self.slice_dim0(start, end) for start, end in split_ranges(self.shape, sizes, dim))

    def slice_dim0(self, start: int, end: int) -> FileBackedTensor:
        """Return a metadata-only contiguous dim-0 byte sub-slice for ``0 <= start <= end <= shape[0]``."""
        if self.ndim == 0:
            raise ValueError("Cannot slice_dim0 on a 0-D scalar FileBackedTensor.")
        _validate_exact_int(start, "start")
        _validate_exact_int(end, "end")
        dim0 = self.shape[0]
        if start < 0 or end < start or end > dim0:
            raise ValueError(
                f"slice_dim0 bounds [{start}, {end}) out of range for dim-0 size {dim0}."
            )
        row_bytes = math.prod(self.shape[1:]) * self.dtype.itemsize
        new_shape = (end - start, *self.shape[1:])
        return FileBackedTensor(self.file, self.offset + start * row_bytes, self.dtype, new_shape)

    def _enforce_max_bytes(self, max_bytes: int | None, *, required: bool) -> None:
        if not required and max_bytes is None:
            return
        _validate_int(cast(int, max_bytes), "max_bytes", minimum=0)
        assert max_bytes is not None
        if self.nbytes > max_bytes:
            raise ValueError(
                f"FileBackedTensor requires {self.nbytes} bytes, exceeding max_bytes={max_bytes}."
            )

    def read_bytes(self, *, max_bytes: int) -> bytes:
        """Read exact payload bytes via open -> verify -> positional read -> close."""
        self._enforce_max_bytes(max_bytes, required=True)
        if self.nbytes == 0:
            return b""
        with open_verified_file_ref(self.file_ref) as handle:
            buf = bytearray(self.nbytes)
            with memoryview(buf) as mv:
                _read_opened_exact(handle, self.offset, mv)
        return bytes(buf)

    def read_cpu(self, *, max_bytes: int | None = None) -> torch.Tensor:
        """Read exact payload into an owned CPU tensor via open -> verify -> positional read -> close."""
        self._enforce_max_bytes(max_bytes, required=False)
        if self.nbytes == 0:
            with torch.inference_mode(False):
                return torch.empty(self.shape, dtype=self.dtype, device="cpu")
        with open_verified_file_ref(self.file_ref) as handle:
            buf = bytearray(self.nbytes)
            with memoryview(buf) as mv:
                _read_opened_exact(handle, self.offset, mv)
        with torch.inference_mode(False):
            return torch.frombuffer(buf, dtype=self.dtype).reshape(self.shape)


def _validate_box_bounds(
    base_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> None:
    if len(offsets) != len(base_shape) or len(local_shape) != len(base_shape):
        raise ValueError(
            f"File slice dimensions must match source {base_shape}: "
            f"offsets={offsets}, local_shape={local_shape}."
        )
    for dim_idx, (dim_size, off, size) in enumerate(zip(base_shape, offsets, local_shape, strict=True)):
        _validate_exact_int(off, "offset", minimum=0)
        _validate_exact_int(size, "local_shape", minimum=0)
        if off + size > dim_size:
            raise ValueError(
                f"File slice range exceeds source dimensions: "
                f"source={base_shape}, dim={dim_idx}, offset={off}, size={size}."
            )


def _is_contiguous_box(
    base_shape: tuple[int, ...],
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
) -> bool:
    seen_multi = False
    for dim_size, off, size in zip(base_shape, offsets, local_shape, strict=True):
        if seen_multi and (off != 0 or size != dim_size):
            return False
        if size > 1:
            seen_multi = True
    return True


def narrow_file_tensor_contiguous(
    source: FileBackedTensor,
    *,
    offsets: tuple[int, ...],
    local_shape: tuple[int, ...],
    logical_shape: tuple[int, ...] | None = None,
) -> FileBackedTensor | None:
    """Narrow ``source`` when the requested box forms a contiguous byte range, else ``None``."""
    if not isinstance(source, FileBackedTensor):
        raise TypeError(f"Expected FileBackedTensor, got {type(source).__name__}.")
    base_shape = source.shape if logical_shape is None else tuple(logical_shape)
    for dim in base_shape:
        _validate_exact_int(dim, "logical_shape", minimum=0)
    if logical_shape is not None and math.prod(base_shape) != source.numel:
        raise ValueError(
            f"Cannot interpret FileBackedTensor of shape {source.shape} ({source.numel} elements) "
            f"as logical shape {base_shape}."
        )
    _validate_box_bounds(base_shape, offsets, local_shape)
    if logical_shape is None and tuple(local_shape) == source.shape and all(off == 0 for off in offsets):
        return source
    if any(size == 0 for size in local_shape):
        return FileBackedTensor(source.file, source.offset, source.dtype, tuple(local_shape))
    if not _is_contiguous_box(base_shape, offsets, local_shape):
        return None
    elem_offset = 0
    stride = 1
    for dim_size, off in reversed(list(zip(base_shape, offsets, strict=True))):
        elem_offset += off * stride
        stride *= dim_size
    elem_bytes = source.dtype.itemsize
    return FileBackedTensor(source.file, source.offset + elem_offset * elem_bytes, source.dtype, tuple(local_shape))


__all__ = ["FileBackedTensor", "FileRef", "narrow_file_tensor_contiguous"]
