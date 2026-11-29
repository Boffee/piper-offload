"""Handle-free checkpoint manifests and legacy read-only checkpoint mappings.

``CheckpointManifest`` validates safetensors, sharded safetensors index, and
GGUF v2/v3 headers, captures immutable :class:`FileRef` fingerprints, and
closes every OS file descriptor before returning. Entries are exposed raw as
:class:`FileTensor` or :class:`GgufEntry` descriptors, and bounded inspection
reads open, verify, read, and close immediately.

``MappedCheckpoint`` maps a checkpoint file read-only and hands out tensors
that are views into the mapping, like ``safetensors.safe_open`` with
``device="cpu"``. Its mapping and open file live exactly as long as any tensor
over them and are never closed explicitly. The file must not change while any
tensor maps it.
"""

import contextlib
import io
import json
import mmap
import os
import stat
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import EllipsisType
from typing import Any, NoReturn, Self, TypeGuard, cast

import torch
from piper_kernels.gguf import GGUF_QUANT_SIZES, GGUFQuantizationType

from ._host_region import _validate_int
from ._mapped_file import MappedFile, file_slice
from .entries import QuantizedEntry, TrellisEntry
from .file_tensor import FileRef, FileSlice, FileTensor, _validate_exact_int
from .gguf_parameter import GGUF_COMPUTE_DTYPE, GgufParameter

_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "BOOL": torch.bool,
    "C64": torch.complex64,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "F8_E8M0": torch.float8_e8m0fnu,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "I8": torch.int8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "U8": torch.uint8,
}
_HEADER_LIMIT = 100_000_000  # safetensors' own cap on the header


class CheckpointError(ValueError):
    """A checkpoint whose header does not describe supported tensor bytes."""


type _Index = int | slice | EllipsisType | torch.Tensor | None


@dataclass(frozen=True, slots=True)
class TensorSlice:
    """One tensor's header entry, as ``safe_open().get_slice()`` returns.

    Indexing it indexes the mapped tensor, so the result is a view whose
    pages are read when the view is.
    """

    checkpoint: MappedCheckpoint
    name: str
    tag: str
    shape: tuple[int, ...]

    def get_dtype(self) -> str:
        """The safetensors dtype tag, such as ``"BF16"``."""
        return self.tag

    def get_shape(self) -> list[int]:
        return list(self.shape)

    def get_nbytes(self, *, dtype: torch.dtype | None = None) -> int:
        """Stored bytes, optionally estimating a cast of ordinary safetensors floats.

        GGUF loads preserve their stored encodings, including their plain float
        tensors, so a dtype override does not change their storage estimate.
        """
        entry = self.checkpoint._entry(self.name)
        if (
            dtype is not None
            and self.checkpoint.path.suffix.lower() != ".gguf"
            and self.tag in {"F32", "F16", "BF16"}
        ):
            return entry.length // entry.storage_dtype.itemsize * dtype.itemsize
        return entry.length

    def __getitem__(self, key: _Index | tuple[_Index, ...]) -> torch.Tensor:
        return self.checkpoint.get_tensor(self.name)[key]


@dataclass(frozen=True, slots=True)
class _TensorEntry:
    """Logical descriptor and the byte layout used to build its mapped tensor."""

    storage_dtype: torch.dtype
    tag: str  # logical dtype, in safetensors notation
    shape: tuple[int, ...]  # logical shape
    offset: int  # from the start of the file
    length: int
    quant_type: int | None = None
    packed_shape: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class _UnsupportedTensor:
    """A GGUF tensor in an encoding Piper Kernels cannot convert; requesting it raises."""

    quant_type: int


@dataclass(frozen=True, slots=True)
class _UnsupportedGgufShape:
    """A quantized GGUF tensor whose rank is not 2-D; requesting it raises."""

    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True, weakref_slot=True)
class GgufEntry:
    """Handle-free descriptor for a quantized 2-D GGUF weight matrix.

    ``data`` holds the contiguous packed ``uint8`` block rows via a
    :class:`FileTensor`. :meth:`slice_rows` slices logical matrix rows without
    disk I/O, and :meth:`read_cpu` reads exact packed bytes into a
    :class:`GgufParameter`.
    """

    data: FileTensor
    quant_type: int
    logical_shape: tuple[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.data, FileTensor):
            raise TypeError(f"GgufEntry.data must be a FileTensor, got {type(self.data).__name__}.")
        if self.data.dtype is not torch.uint8:
            raise ValueError(f"GgufEntry.data must have dtype torch.uint8, got {self.data.dtype}.")
        _validate_exact_int(self.quant_type, "GgufEntry.quant_type")
        try:
            quant_enum = GGUFQuantizationType(int(self.quant_type))
        except ValueError:
            raise ValueError(f"Unsupported GGUF quantization type {self.quant_type!r}.") from None
        if quant_enum not in GGUF_QUANT_SIZES:
            raise ValueError(f"Unsupported GGUF quantization type {self.quant_type!r}.")
        object.__setattr__(self, "quant_type", int(quant_enum))

        if not isinstance(self.logical_shape, tuple):
            raise TypeError(
                f"GgufEntry.logical_shape must be a 2-tuple of ints, got {type(self.logical_shape).__name__}."
            )
        if len(self.logical_shape) != 2:
            raise ValueError(f"GgufEntry.logical_shape must be 2-D (rows, cols), got {self.logical_shape!r}.")
        rows, cols = self.logical_shape
        _validate_exact_int(rows, "GgufEntry.logical_shape[0]")
        _validate_exact_int(cols, "GgufEntry.logical_shape[1]")
        if rows < 0:
            raise ValueError(f"GgufEntry rows must be >= 0, got {rows}.")
        if cols <= 0:
            raise ValueError(f"GgufEntry cols must be > 0, got {cols}.")
        block_size, type_size = GGUF_QUANT_SIZES[quant_enum]
        if cols % block_size != 0:
            raise ValueError(
                f"GgufEntry cols {cols} must be divisible by {quant_enum.name} block size {block_size}."
            )
        row_bytes = (cols // block_size) * type_size
        expected_shape = (rows, row_bytes)
        if self.data.shape != expected_shape or self.data.nbytes != rows * row_bytes:
            raise ValueError(
                f"GgufEntry.data shape {self.data.shape} ({self.data.nbytes} bytes) does not match "
                f"logical_shape {self.logical_shape} for {quant_enum.name}: expected {expected_shape} "
                f"({rows * row_bytes} bytes)."
            )
        try:
            torch.empty(self.logical_shape, dtype=GGUF_COMPUTE_DTYPE, device="meta")
        except (RuntimeError, TypeError, OverflowError) as error:
            raise ValueError(
                f"GgufEntry.logical_shape {self.logical_shape} cannot be represented by PyTorch: {error}"
            ) from None

    @property
    def shape(self) -> tuple[int, int]:
        """Logical 2-D matrix shape ``(rows, cols)``."""
        return self.logical_shape

    @property
    def nbytes(self) -> int:
        """Exact packed byte size of the quantized payload."""
        return self.data.nbytes

    @property
    def file_ref(self) -> FileRef:
        """The immutable :class:`FileRef` backing this entry."""
        return self.data.file_ref

    def slice_rows(self, start: int, end: int) -> GgufEntry:
        """Return a metadata-only logical row slice ``[start, end)`` without I/O."""
        _validate_exact_int(start, "start")
        _validate_exact_int(end, "end")
        rows = self.logical_shape[0]
        if start < 0 or end < start or end > rows:
            raise ValueError(f"slice_rows bounds [{start}, {end}) out of range for row count {rows}.")
        sliced_data = self.data.slice_dim0(start, end)
        return GgufEntry(
            data=sliced_data,
            quant_type=self.quant_type,
            logical_shape=(end - start, self.logical_shape[1]),
        )

    def read_cpu(self, *, max_bytes: int | None = None) -> GgufParameter:
        """Read exact packed bytes into CPU memory and wrap them in a :class:`GgufParameter`."""
        packed = self.data.read_cpu(max_bytes=max_bytes)
        with torch.inference_mode(False):
            return GgufParameter(packed, quant_type=self.quant_type)


type _StoredManifestEntry = FileTensor | GgufEntry | _UnsupportedTensor | _UnsupportedGgufShape


class CheckpointManifest(Mapping[str, FileTensor | GgufEntry]):
    """Handle-free, raw manifest of tensors in a safetensors, sharded index, or GGUF checkpoint.

    :meth:`open` validates checkpoint headers, captures immutable
    :class:`FileRef` fingerprints, and closes every OS file descriptor before
    returning. Entries are exposed raw without auto-folding quantized companion
    tensors:

    - Single ``.safetensors`` files emit :class:`FileTensor` entries.
    - Sharded ``*.safetensors.index.json`` files treat ``weight_map`` as an
      authoritative allowlist, open each referenced shard sequentially to parse
      its header and ``__metadata__``, reject mapped keys missing from their
      assigned shard, ignore unindexed tensors (including unindexed duplicates
      in other shards), and record per-shard metadata in :meth:`shard_metadata`.
    - ``.gguf`` files parse v2/v3 headers through buffered file reads (never
      ``mmap.mmap``), skip tokenizer metadata, emit :class:`FileTensor` for
      plain floats (``F32``, ``F16``, ``BF16``) and :class:`GgufEntry` for
      supported 2-D quantized matrices, and defer unsupported encodings or
      non-matrix quantized shapes until entry access so selective loads can
      skip them.

    Bounded inspection reads (:meth:`read_bytes` and :meth:`read_tensor`)
    always require an explicit ``max_bytes`` cap enforced before allocation,
    open the backing file, verify its :class:`FileRef`, read exact bytes, and
    close the handle immediately.
    """

    def __init__(
        self,
        *,
        path: Path,
        entries: Mapping[str, _StoredManifestEntry],
        shard_metadata: Mapping[Path, dict[str, str] | None],
    ) -> None:
        self._path = path
        self._entries: dict[str, _StoredManifestEntry] = dict(entries)
        self._shard_metadata: dict[Path, dict[str, str] | None] = {
            shard: dict(meta) if meta is not None else None
            for shard, meta in shard_metadata.items()
        }

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Open ``path``, validate its header(s), close all handles, and return a manifest."""
        raw_path = Path(path)
        suffix = raw_path.suffix.lower()
        if suffix == ".json":
            return cls._open_sharded_index(raw_path)
        if suffix == ".gguf":
            return cls._open_gguf(raw_path)
        return cls._open_safetensors(raw_path)

    @classmethod
    def _open_safetensors(cls, raw_path: Path) -> Self:
        ref, raw_entries, metadata = _read_safetensors_file(raw_path)
        entries: dict[str, _StoredManifestEntry] = {
            name: FileTensor(
                slice=FileSlice(ref, entry.offset, entry.length),
                dtype=entry.storage_dtype,
                shape=entry.shape,
            )
            for name, entry in sorted(raw_entries.items())
        }
        return cls(
            path=raw_path,
            entries=entries,
            shard_metadata={ref.path: dict(metadata) if metadata is not None else None},
        )

    @classmethod
    def _open_sharded_index(cls, raw_path: Path) -> Self:
        index_dir = raw_path.parent.resolve()
        with _open_regular_file(
            raw_path,
            not_regular_error=f"sharded index {raw_path} is not a regular file",
        ) as file:
            size = file.seek(0, io.SEEK_END)
            if size > _HEADER_LIMIT:
                raise CheckpointError(
                    f"sharded index length {size} exceeds the {_HEADER_LIMIT}-byte limit"
                )
            file.seek(0)
            raw_json = file.read(size)
            if len(raw_json) != size:
                raise CheckpointError("sharded index truncated before expected length")

        weight_map = _parse_sharded_index(raw_json)
        shard_to_keys: dict[Path, list[str]] = {}
        shard_display: dict[Path, str] = {}
        for tensor_name, shard_name in weight_map.items():
            shard_path = _resolve_shard_path(index_dir, shard_name)
            shard_to_keys.setdefault(shard_path, []).append(tensor_name)
            shard_display.setdefault(shard_path, shard_name)

        built_entries: dict[str, FileTensor] = {}
        shard_metadata: dict[Path, dict[str, str] | None] = {}
        for shard_path in sorted(shard_to_keys):
            display_name = shard_display[shard_path]
            expected_keys = shard_to_keys[shard_path]
            ref, raw_entries, shard_meta = _read_safetensors_file(
                shard_path,
                missing_error=f"shard {display_name!r} referenced by {raw_path} does not exist",
            )
            for tensor_name in expected_keys:
                raw_entry = raw_entries.get(tensor_name)
                if raw_entry is None:
                    raise CheckpointError(
                        f"tensor {tensor_name!r} assigned to shard {display_name!r} is missing from that shard"
                    )
                built_entries[tensor_name] = FileTensor(
                    slice=FileSlice(ref, raw_entry.offset, raw_entry.length),
                    dtype=raw_entry.storage_dtype,
                    shape=raw_entry.shape,
                )
            shard_metadata[ref.path] = dict(shard_meta) if shard_meta is not None else None

        sorted_entries: dict[str, _StoredManifestEntry] = dict(sorted(built_entries.items()))
        return cls(path=raw_path, entries=sorted_entries, shard_metadata=shard_metadata)

    @classmethod
    def _open_gguf(cls, raw_path: Path) -> Self:
        with _open_regular_file(raw_path) as file:
            fd = file.fileno()
            ref = FileRef.from_fd(raw_path, fd)
            raw_entries = _read_gguf_header(file, ref.size)
            ref.verify_fd(fd)

        entries: dict[str, _StoredManifestEntry] = {}
        for name, raw in sorted(raw_entries.items()):
            if isinstance(raw, _UnsupportedTensor):
                entries[name] = raw
            elif raw.quant_type is not None:
                if len(raw.shape) != 2 or raw.shape[1] == 0:
                    entries[name] = _UnsupportedGgufShape(raw.shape)
                else:
                    assert raw.packed_shape is not None
                    packed = FileTensor(
                        slice=FileSlice(ref, raw.offset, raw.length),
                        dtype=torch.uint8,
                        shape=raw.packed_shape,
                    )
                    entries[name] = GgufEntry(
                        data=packed,
                        quant_type=raw.quant_type,
                        logical_shape=(raw.shape[0], raw.shape[1]),
                    )
            else:
                entries[name] = FileTensor(
                    slice=FileSlice(ref, raw.offset, raw.length),
                    dtype=raw.storage_dtype,
                    shape=raw.shape,
                )
        return cls(path=raw_path, entries=entries, shard_metadata={ref.path: None})

    @property
    def path(self) -> Path:
        """Path to the checkpoint file or sharded index that produced this manifest."""
        return self._path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """No-op: ``CheckpointManifest`` retains no open file descriptors."""

    def __getitem__(self, name: str) -> FileTensor | GgufEntry:
        try:
            entry = self._entries[name]
        except KeyError:
            raise KeyError(f"{self._path} has no tensor {name!r}") from None
        if isinstance(entry, _UnsupportedTensor):
            raise CheckpointError(f"unsupported GGUF quantization type {entry.quant_type!r} for {name!r}")
        if isinstance(entry, _UnsupportedGgufShape):
            if len(entry.shape) == 2 and entry.shape[1] == 0:
                raise CheckpointError(
                    f"quantized GGUF tensor {name!r} must have non-zero columns, got {entry.shape}"
                )
            raise CheckpointError(f"quantized GGUF tensor {name!r} must be a matrix, got {entry.shape}")
        return entry

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._entries

    def __repr__(self) -> str:
        return f"CheckpointManifest(path={str(self._path)!r}, tensors={len(self._entries)})"

    def metadata(self) -> dict[str, str] | None:
        """Return checkpoint ``__metadata__`` when single-file or consistent across all shards.

        Returns a fresh ``dict[str, str]`` copy for a single safetensors file
        with ``__metadata__``, or for a sharded index whose referenced shards
        all declare identical non-``None`` ``__metadata__``. Returns ``None``
        for GGUF files, safetensors files without ``__metadata__``, or sharded
        checkpoints whose shards have missing or differing ``__metadata__``
        (inspect :meth:`shard_metadata` for exact per-shard values).
        """
        values = list(self._shard_metadata.values())
        if values and values[0] is not None and all(meta == values[0] for meta in values[1:]):
            return dict(values[0])
        return None

    def shard_metadata(self) -> Mapping[Path, dict[str, str] | None]:
        """Return a fresh mapping from each resolved shard path to its ``__metadata__`` dict (or ``None``)."""
        return {
            shard: dict(meta) if meta is not None else None
            for shard, meta in self._shard_metadata.items()
        }

    def read_bytes(self, name: str, *, max_bytes: int) -> bytes:
        """Read exact raw payload bytes for ``name``, enforcing ``nbytes <= max_bytes`` before allocation."""
        entry = self[name]
        source = entry.data if isinstance(entry, GgufEntry) else entry
        return source.read_bytes(max_bytes=max_bytes)

    def read_tensor(self, name: str, *, max_bytes: int) -> torch.Tensor | GgufParameter:
        """Read ``name`` into CPU memory, enforcing ``nbytes <= max_bytes`` before allocation."""
        _validate_int(max_bytes, "max_bytes", minimum=0)
        entry = self[name]
        return entry.read_cpu(max_bytes=max_bytes)


class MappedCheckpoint:
    """A safetensors or GGUF file mapped read-only, with ``safe_open``'s reading surface.

    ``keys()``, ``metadata()``, ``get_tensor()`` and ``get_slice()`` are named
    and behave as on ``safetensors.safe_open(path, framework="pt",
    device="cpu")`` so the reader is a drop-in replacement; the getter names
    are deliberate. The safetensors header is validated in full before any
    tensor can be built. GGUF encoding support is checked when a tensor's
    descriptor or value is requested, allowing selective loads to skip unused
    encodings. Tensors are views into the mapping and outlive the reader.

    GGUF files must be little-endian, version 2 or 3. Quantized GGUF tensors
    are returned as ``GgufParameter`` objects with logical shape and BF16
    compute dtype. GGUF ``metadata()`` returns None: its key-value metadata is
    not safetensors' application metadata and is not decoded.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        file = self.path.open("rb")
        try:
            size = file.seek(0, io.SEEK_END)
            file.seek(0)
            self._entries: Mapping[str, _TensorEntry | _UnsupportedTensor]
            if self.path.suffix.lower() == ".gguf":
                self._entries, self._metadata = _read_gguf_header(file, size), None
            else:
                self._entries, self._metadata = _read_header(file, size)
            mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            posix_fadvise = getattr(os, "posix_fadvise", None)
            fadv_sequential = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
            if posix_fadvise is not None and fadv_sequential is not None:
                # Doubles the kernel's readahead window for this file, as
                # PyTorch's own file mapping does; cold loads run twice as
                # fast. It is only advice: a file system or sandbox that
                # rejects it costs the readahead, not the checkpoint.
                with contextlib.suppress(OSError):
                    posix_fadvise(file.fileno(), 0, size, fadv_sequential)
        except BaseException:
            file.close()
            raise
        self._mapping: MappedFile | None = MappedFile(file, mapping)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Drop the reader's hold on the mapping. Tensors already built keep it alive."""
        self._mapping = None

    def keys(self) -> list[str]:
        return sorted(self._entries)

    def metadata(self) -> dict[str, str] | None:
        """The ``__metadata__`` entry, or ``None`` when the file has none."""
        return dict(self._metadata) if self._metadata is not None else None

    def get_slice(self, name: str) -> TensorSlice:
        entry = self._entry(name)
        return TensorSlice(self, name, entry.tag, entry.shape)

    def get_tensor(self, name: str) -> torch.Tensor:
        """A tensor over the mapping whose storage is exactly its bytes and records their file slice."""
        entry = self._entry(name)
        mapping = self._mapping
        if mapping is None:
            raise RuntimeError(f"{self.path} is closed")
        tensor = mapping.tensor(
            entry.offset, entry.length, entry.storage_dtype, entry.packed_shape or entry.shape,
        )
        if entry.quant_type is not None:
            return GgufParameter(tensor, quant_type=entry.quant_type)
        return tensor

    def _entry(self, name: str) -> _TensorEntry:
        try:
            entry = self._entries[name]
        except KeyError:
            raise KeyError(f"{self.path} has no tensor {name!r}") from None
        if isinstance(entry, _UnsupportedTensor):
            raise CheckpointError(f"unsupported GGUF quantization type {entry.quant_type!r} for {name!r}")
        if entry.quant_type is not None and len(entry.shape) != 2:
            raise CheckpointError(f"quantized GGUF tensor {name!r} must be a matrix, got {entry.shape}")
        return entry


# The GGUF v2 and v3 header, all little-endian: the magic "GGUF", a u32
# version and u64 tensor and metadata counts. Then each metadata entry: a
# string key, a u32 value type and the value. Then each tensor's info: a
# string name, a u32 dimension count, u64 dimensions innermost first, a u32
# encoding type and a u64 data offset from the aligned start of tensor data.
# A string is a u64 byte length and UTF-8 bytes; an array value is a u32
# element type, a u64 count and the elements. Value types 0-7 and 10-12 are
# fixed-size numbers and booleans, 8 is a string and 9 an array.
_GGUF_PREFIX = struct.Struct("<4sIQQ")
_GGUF_U32 = struct.Struct("<I")
_GGUF_U64 = struct.Struct("<Q")
_GGUF_TYPE_AND_COUNT = struct.Struct("<IQ")  # an array's element type and count; a tensor's encoding and offset
_GGUF_UINT32, _GGUF_STRING, _GGUF_ARRAY = 4, 8, 9
_GGUF_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_PLAIN_TAGS: dict[int, str] = {
    GGUFQuantizationType.F32: "F32",
    GGUFQuantizationType.F16: "F16",
    GGUFQuantizationType.BF16: "BF16",
}
_GGUF_READ_CHUNK_BYTES = 64 * 1024
_GGUF_MAX_NESTING_DEPTH = 64
_GGUF_MAX_DIMS = 4
_GGUF_MAX_KEY_BYTES = 65_535
_GGUF_MAX_TENSOR_NAME_BYTES = 64


class _GgufReader:
    """Bounded, non-mmap buffered reader for GGUF v2/v3 headers."""

    __slots__ = ("_buf", "_buf_len", "_buf_pos", "_file", "_file_pos", "_size")

    def __init__(self, file: io.BufferedReader, size: int) -> None:
        self._file = file
        self._size = size
        self._buf = b""
        self._buf_pos = 0
        self._buf_len = 0
        self._file_pos = 0

    @property
    def pos(self) -> int:
        return self._file_pos

    @property
    def remaining(self) -> int:
        return self._size - self._file_pos

    def _refill(self, min_bytes: int) -> None:
        if min_bytes > self.remaining:
            raise CheckpointError("malformed GGUF header: unexpected end of file")
        tail = self._buf[self._buf_pos :]
        need = max(_GGUF_READ_CHUNK_BYTES, min_bytes) - len(tail)
        to_read = min(need, self.remaining - len(tail))
        chunks = [tail] if tail else []
        got = len(tail)
        while got < min_bytes:
            chunk_size = max(to_read, min_bytes - got)
            chunk = self._file.read(min(chunk_size, self.remaining - got))
            if not chunk:
                raise CheckpointError("malformed GGUF header: unexpected end of file")
            chunks.append(chunk)
            got += len(chunk)
            to_read = max(0, to_read - len(chunk))
        self._buf = b"".join(chunks) if len(chunks) > 1 else chunks[0]
        self._buf_pos = 0
        self._buf_len = len(self._buf)

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        if n > self.remaining:
            raise CheckpointError("malformed GGUF header: unexpected end of file")
        avail = self._buf_len - self._buf_pos
        if n <= avail:
            start = self._buf_pos
            self._buf_pos = start + n
            self._file_pos += n
            return self._buf[start : start + n]
        if n >= _GGUF_READ_CHUNK_BYTES:
            tail = self._buf[self._buf_pos :]
            self._buf = b""
            self._buf_pos = 0
            self._buf_len = 0
            chunks = [tail] if tail else []
            remaining = n - len(tail)
            while remaining > 0:
                chunk = self._file.read(remaining)
                if not chunk:
                    raise CheckpointError("malformed GGUF header: unexpected end of file")
                chunks.append(chunk)
                remaining -= len(chunk)
            self._file_pos += n
            return b"".join(chunks) if len(chunks) > 1 else chunks[0]
        self._refill(n)
        start = self._buf_pos
        self._buf_pos = start + n
        self._file_pos += n
        return self._buf[start : start + n]

    def read_u32(self) -> int:
        if self._buf_len - self._buf_pos < 4:
            self._refill(4)
        (value,) = _GGUF_U32.unpack_from(self._buf, self._buf_pos)
        self._buf_pos += 4
        self._file_pos += 4
        return value

    def read_u64(self) -> int:
        if self._buf_len - self._buf_pos < 8:
            self._refill(8)
        (value,) = _GGUF_U64.unpack_from(self._buf, self._buf_pos)
        self._buf_pos += 8
        self._file_pos += 8
        return value

    def read_type_and_count(self) -> tuple[int, int]:
        if self._buf_len - self._buf_pos < 12:
            self._refill(12)
        item_type, count = _GGUF_TYPE_AND_COUNT.unpack_from(self._buf, self._buf_pos)
        self._buf_pos += 12
        self._file_pos += 12
        return item_type, count

    def skip(self, n: int) -> None:
        if n == 0:
            return
        if n > self.remaining:
            raise CheckpointError("malformed GGUF header: value extends past the end of the file")
        avail = self._buf_len - self._buf_pos
        if n <= avail:
            self._buf_pos += n
            self._file_pos += n
            return
        self._file_pos += n
        self._buf = b""
        self._buf_pos = 0
        self._buf_len = 0
        self._file.seek(self._file_pos)

    def read_string(self, *, max_length: int = _HEADER_LIMIT) -> bytes:
        length = self.read_u64()
        if length > self.remaining:
            raise CheckpointError("malformed GGUF header: a string extends past the end of the file")
        if length > max_length:
            raise CheckpointError(
                f"malformed GGUF header: string length {length} exceeds the {max_length}-byte limit"
            )
        return self.read_exact(length)

    def skip_string(self) -> None:
        length = self.read_u64()
        if length > self.remaining:
            raise CheckpointError("malformed GGUF header: a string extends past the end of the file")
        self.skip(length)


def _read_gguf_header(file: io.BufferedReader, size: int) -> dict[str, _TensorEntry | _UnsupportedTensor]:
    """Tensor entries from a little-endian GGUF v2 or v3 header via buffered file reads.

    Reads the counts, the ``general.alignment`` value and each tensor's info
    without mapping the file. Every other metadata value is skipped by its
    length, never decoded: a chat model's tokenizer keeps hundreds of thousands
    of strings there. Tensors whose encoding Piper Kernels cannot convert are
    listed but not laid out, so a selective load can skip them.
    """
    if size < _GGUF_PREFIX.size:
        raise CheckpointError(f"not a GGUF file: shorter than its {_GGUF_PREFIX.size}-byte header")
    file.seek(0)
    reader = _GgufReader(file, size)
    try:
        return _parse_gguf_header(reader, size)
    except (struct.error, UnicodeDecodeError) as error:
        raise CheckpointError(f"malformed GGUF header: {error}") from None


def _read_gguf_metadata_alignment(reader: _GgufReader, metadata_count: int) -> int:
    if metadata_count * 12 > reader.remaining:
        raise CheckpointError("malformed GGUF header: metadata count exceeds file size")
    alignment = 32
    for _ in range(metadata_count):
        key = reader.read_string(max_length=_GGUF_MAX_KEY_BYTES)
        value_type = reader.read_u32()
        if key == b"general.alignment":
            if value_type != _GGUF_UINT32:
                raise CheckpointError("GGUF general.alignment must be a UINT32")
            alignment = reader.read_u32()
            if alignment == 0 or alignment & (alignment - 1):
                raise CheckpointError(f"GGUF alignment {alignment} is not a power of two")
        else:
            _skip_gguf_value(reader, value_type)
    return alignment


def _read_gguf_tensor_infos(reader: _GgufReader, tensor_count: int) -> list[tuple[str, tuple[int, ...], int, int]]:
    if tensor_count * 24 > reader.remaining:
        raise CheckpointError("malformed GGUF header: tensor count exceeds file size")
    infos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name = reader.read_string(max_length=_GGUF_MAX_TENSOR_NAME_BYTES)
        dimension_count = reader.read_u32()
        if dimension_count > _GGUF_MAX_DIMS:
            raise CheckpointError(
                f"malformed GGUF header: tensor has {dimension_count} dimensions, "
                f"exceeding the {_GGUF_MAX_DIMS}-dimension limit"
            )
        dims_bytes = 8 * dimension_count
        if dims_bytes + _GGUF_TYPE_AND_COUNT.size > reader.remaining:
            raise CheckpointError("malformed GGUF header: tensor dimensions extend past the end of the file")
        dims: tuple[int, ...] = (
            struct.unpack(f"<{dimension_count}Q", reader.read_exact(dims_bytes)) if dimension_count else ()
        )
        quant_type, offset = reader.read_type_and_count()
        infos.append((name.decode(), tuple(reversed(dims)), quant_type, offset))
    return infos


def _parse_gguf_header(reader: _GgufReader, size: int) -> dict[str, _TensorEntry | _UnsupportedTensor]:
    magic, version, tensor_count, metadata_count = _GGUF_PREFIX.unpack(reader.read_exact(_GGUF_PREFIX.size))
    if magic != b"GGUF":
        raise CheckpointError("not a GGUF file: it does not begin with 'GGUF'")
    if version & 0xFFFF == 0:  # a big-endian version number, such as 3 << 24
        raise CheckpointError("GGUF byte-swapped weights cannot be used by the native conversion kernels")
    if version not in (2, 3):
        raise CheckpointError(f"unsupported GGUF version {version}")
    alignment = _read_gguf_metadata_alignment(reader, metadata_count)
    infos = _read_gguf_tensor_infos(reader, tensor_count)
    data_start = -(-reader.pos // alignment) * alignment
    entries: dict[str, _TensorEntry | _UnsupportedTensor] = {}
    for name, shape, quant_type, offset in infos:
        if name in entries:
            raise CheckpointError(f"duplicate GGUF tensor {name!r}")
        entries[name] = _gguf_entry(name, shape, quant_type, data_start + offset, size)
    return entries


def _skip_gguf_value(reader: _GgufReader, value_type: int, depth: int = 0) -> None:
    """Advance ``reader`` past a metadata value using lengths alone."""
    if value_type == _GGUF_STRING:
        reader.skip_string()
        return
    if value_type != _GGUF_ARRAY:
        try:
            reader.skip(_GGUF_SCALAR_BYTES[value_type])
        except KeyError:
            raise CheckpointError(f"unknown GGUF metadata value type {value_type}") from None
        return
    if depth >= _GGUF_MAX_NESTING_DEPTH:
        raise CheckpointError("malformed GGUF header: metadata array nesting too deep")
    item_type, count = reader.read_type_and_count()
    if item_type in _GGUF_SCALAR_BYTES:
        reader.skip(count * _GGUF_SCALAR_BYTES[item_type])
        return
    if item_type == _GGUF_STRING:
        if count * 8 > reader.remaining:
            raise CheckpointError("malformed GGUF header: string array extends past the end of the file")
        for _ in range(count):
            reader.skip_string()
        return
    if item_type == _GGUF_ARRAY:
        if count * _GGUF_TYPE_AND_COUNT.size > reader.remaining:
            raise CheckpointError("malformed GGUF header: nested array extends past the end of the file")
        for _ in range(count):
            _skip_gguf_value(reader, item_type, depth + 1)
        return
    raise CheckpointError(f"unknown GGUF metadata value type {item_type}")


def _gguf_entry(
    name: str, shape: tuple[int, ...], quant_type: int, offset: int, size: int,
) -> _TensorEntry | _UnsupportedTensor:
    if quant_type in _GGUF_PLAIN_TAGS:
        tag = _GGUF_PLAIN_TAGS[quant_type]
        dtype = _DTYPES[tag]
        try:
            meta = torch.empty(shape, dtype=dtype, device="meta")
        except (RuntimeError, TypeError, OverflowError) as error:
            raise CheckpointError(f"GGUF tensor {name!r} has a shape PyTorch cannot represent: {error}") from None
        entry = _TensorEntry(dtype, tag, shape, offset, meta.numel() * meta.element_size())
    elif quant_type in GGUF_QUANT_SIZES:
        block_size, type_size = GGUF_QUANT_SIZES[GGUFQuantizationType(quant_type)]
        if not shape or shape[-1] % block_size:
            raise CheckpointError(f"GGUF tensor {name!r} has rows that are not whole {block_size}-value blocks")
        packed_shape = (*shape[:-1], shape[-1] // block_size * type_size)
        try:
            torch.empty(shape, dtype=GGUF_COMPUTE_DTYPE, device="meta")
            packed_meta = torch.empty(packed_shape, dtype=torch.uint8, device="meta")
        except (RuntimeError, TypeError, OverflowError) as error:
            raise CheckpointError(f"GGUF tensor {name!r} has a shape PyTorch cannot represent: {error}") from None
        entry = _TensorEntry(
            torch.uint8, "BF16", shape, offset, packed_meta.numel(),
            quant_type=quant_type, packed_shape=packed_shape,
        )
    else:
        return _UnsupportedTensor(quant_type)
    if offset + entry.length > size:
        raise CheckpointError(f"GGUF tensor {name!r} extends outside the checkpoint")
    return entry


def _open_regular_file(
    path: Path,
    *,
    missing_error: str | None = None,
    not_regular_error: str | None = None,
) -> io.BufferedReader:
    if missing_error is not None and path.is_dir():
        raise CheckpointError(missing_error)
    nonblock = cast(int | None, getattr(os, "O_NONBLOCK", None))
    if nonblock is not None:
        cloexec = cast(int, getattr(os, "O_CLOEXEC", 0))
        try:
            fd = os.open(path, os.O_RDONLY | nonblock | cloexec)
        except (FileNotFoundError, IsADirectoryError) as error:
            if missing_error is not None:
                raise CheckpointError(missing_error) from error
            raise
        try:
            st = os.fstat(fd)
            if missing_error is not None and stat.S_ISDIR(st.st_mode):
                raise CheckpointError(missing_error)
            if not stat.S_ISREG(st.st_mode):
                raise CheckpointError(not_regular_error or f"checkpoint {path} is not a regular file")
            return cast(io.BufferedReader, os.fdopen(fd, "rb"))
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
    try:
        file = path.open("rb")
    except (FileNotFoundError, IsADirectoryError) as error:
        if missing_error is not None:
            raise CheckpointError(missing_error) from error
        raise
    try:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise CheckpointError(not_regular_error or f"checkpoint {path} is not a regular file")
        return file
    except BaseException:
        with contextlib.suppress(OSError):
            file.close()
        raise


def _read_safetensors_file(
    path: Path,
    *,
    missing_error: str | None = None,
) -> tuple[FileRef, dict[str, _TensorEntry], dict[str, str] | None]:
    with _open_regular_file(path, missing_error=missing_error) as file:
        fd = file.fileno()
        ref = FileRef.from_fd(path, fd)
        raw_entries, metadata = _read_header(file, ref.size)
        ref.verify_fd(fd)
    return ref, raw_entries, metadata


def _parse_sharded_index(raw_json: bytes) -> dict[str, str]:
    try:
        payload = json.loads(
            raw_json.decode("utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, ValueError) as error:
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError(f"sharded index is not valid JSON: {error}") from None
    if not isinstance(payload, dict):
        raise CheckpointError("sharded index must be a JSON object")
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointError("sharded index must contain a non-empty 'weight_map' object")
    validated: dict[str, str] = {}
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not isinstance(shard_name, str) or not shard_name:
            raise CheckpointError(
                f"sharded index 'weight_map' entry {tensor_name!r} must map to a non-empty shard path string"
            )
        validated[tensor_name] = shard_name
    return validated


def _resolve_shard_path(index_dir: Path, shard_name: str) -> Path:
    if not shard_name or "\x00" in shard_name:
        raise CheckpointError(f"invalid shard path {shard_name!r} in sharded index")
    posix_rel = PurePosixPath(shard_name)
    win_rel = PureWindowsPath(shard_name)
    if (
        posix_rel.is_absolute()
        or win_rel.is_absolute()
        or bool(win_rel.drive)
        or bool(win_rel.anchor)
        or ".." in posix_rel.parts
        or ".." in win_rel.parts
    ):
        raise CheckpointError(f"shard path {shard_name!r} must be a relative path inside {index_dir}")
    candidate = index_dir / Path(shard_name)
    if candidate == index_dir or not candidate.is_relative_to(index_dir):
        raise CheckpointError(f"shard path {shard_name!r} escapes index directory {index_dir}")
    return candidate


def _read_header(file: io.BufferedReader, size: int) -> tuple[dict[str, _TensorEntry], dict[str, str] | None]:
    if size < 8:
        raise CheckpointError("not a safetensors file: shorter than its 8-byte header length")
    prefix = file.read(8)
    if len(prefix) != 8:
        raise CheckpointError("not a safetensors file: shorter than its 8-byte header length")
    (header_size,) = struct.unpack("<Q", prefix)
    if header_size > _HEADER_LIMIT or 8 + header_size > size:
        raise CheckpointError(f"header length {header_size} exceeds the file or the {_HEADER_LIMIT}-byte limit")
    raw = file.read(header_size)
    if len(raw) != header_size:
        raise CheckpointError("safetensors header truncated before expected length")
    # Strict UTF-8 starting at the brace, as safetensors requires: no BOM, no
    # leading whitespace, no other encoding json.loads would guess.
    if not raw.startswith(b"{"):
        raise CheckpointError("header must begin with '{'")
    try:
        header = json.loads(raw.decode(), object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as error:
        raise CheckpointError(f"header is not valid JSON: {error}") from None
    metadata = header.pop("__metadata__", None)
    if metadata is not None and not (
        isinstance(metadata, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    ):
        raise CheckpointError("__metadata__ must map strings to strings")
    data_start, data_size = 8 + header_size, size - 8 - header_size
    entries = {name: _parse_entry(name, raw, data_start, data_size) for name, raw in header.items()}
    # The data section must be claimed exactly, in order, without gaps or
    # overlap; unclaimed bytes are how a file hides a payload behind its
    # header. Zero-length entries sort first at a shared offset so header
    # order cannot decide validity.
    end = data_start
    for name, entry in sorted(entries.items(), key=lambda item: (item[1].offset, item[1].length)):
        if entry.offset < end:
            raise CheckpointError(f"tensor {name!r} overlaps the previous tensor")
        if entry.offset > end:
            raise CheckpointError(f"{entry.offset - end} unclaimed bytes before tensor {name!r}")
        end += entry.length
    if end != data_start + data_size:
        raise CheckpointError(f"{data_start + data_size - end} unclaimed bytes after the last tensor")
    return entries, metadata


def _parse_entry(name: str, raw: object, data_start: int, data_size: int) -> _TensorEntry:
    if not isinstance(raw, dict):
        raise CheckpointError(f"tensor {name!r} must be a JSON object")
    tag, shape, offsets = raw.get("dtype"), raw.get("shape"), raw.get("data_offsets")
    if not isinstance(tag, str) or tag not in _DTYPES:
        raise CheckpointError(f"tensor {name!r} has unsupported dtype {tag!r}")
    if not _is_integer_list(shape) or any(n < 0 for n in shape):
        raise CheckpointError(f"tensor {name!r} has an invalid shape {shape!r}")
    if not _is_integer_list(offsets) or len(offsets) != 2 or not 0 <= offsets[0] <= offsets[1] <= data_size:
        raise CheckpointError(
            f"tensor {name!r} has invalid data_offsets {offsets!r} for a {data_size}-byte data section",
        )
    dtype = _DTYPES[tag]
    try:
        # A meta tensor allocates nothing but runs every size and stride check
        # PyTorch applies, so a shape it cannot represent fails here.
        meta = torch.empty(shape, dtype=dtype, device="meta")
    except (RuntimeError, TypeError, OverflowError) as error:
        raise CheckpointError(f"tensor {name!r} has a shape PyTorch cannot represent: {error}") from None
    start, end = offsets
    if end - start != meta.numel() * meta.element_size():
        raise CheckpointError(f"tensor {name!r} holds {end - start} bytes but its shape and dtype need {meta.nbytes}")
    return _TensorEntry(dtype, tag, tuple(shape), data_start + start, end - start)


def _is_integer_list(value: object) -> TypeGuard[list[int]]:
    return isinstance(value, list) and all(isinstance(n, int) and not isinstance(n, bool) for n in value)


def _reject_constant(constant: str) -> NoReturn:
    raise CheckpointError(f"{constant} is not valid JSON")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"duplicate header key {key!r}")
        result[key] = value
    return result


__all__ = [
    "CheckpointError",
    "CheckpointManifest",
    "FileRef",
    "FileSlice",
    "FileTensor",
    "GgufEntry",
    "MappedCheckpoint",
    "QuantizedEntry",
    "TensorSlice",
    "TrellisEntry",
    "file_slice",
]
