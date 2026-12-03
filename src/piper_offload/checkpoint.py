"""Lazy checkpoint state dicts for safetensors, sharded indices, and GGUF.

``LazyStateDict`` validates safetensors, sharded safetensors index, and
GGUF v2/v3 headers, captures immutable :class:`FileRef` fingerprints, and
closes every OS file descriptor before returning. Entries are exposed raw as
:class:`FileBackedTensor` or :class:`QuantizedCheckpointTensor` descriptors;
synchronous inspection reads go directly through ``entry.read_cpu(max_bytes=...)``
(or ``FileBackedTensor.read_bytes(max_bytes=...)`` for raw bytes).
"""

from __future__ import annotations

import contextlib
import errno
import functools
import io
import json
import os
import re
import stat
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, NoReturn, Self, TypeGuard, cast

import torch

from .file_tensor import FileBackedTensor, FileRef
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor

if TYPE_CHECKING:
    from piper_kernels.weights import GgufTensor
    from piper_kernels.weights.gguf import GGUFQuantizationType


@functools.cache
def _gguf_support() -> tuple[
    type[GgufTensor],
    Mapping[GGUFQuantizationType, tuple[int, int]],
    type[GGUFQuantizationType],
    dict[int, str],
]:
    """Lazily import Piper Kernels GGUF types so non-GGUF workflows stay Triton-free."""
    from piper_kernels.weights import GgufTensor  # noqa: PLC0415
    from piper_kernels.weights.gguf import GGUF_QUANT_SIZES, GGUFQuantizationType  # noqa: PLC0415

    plain_tags: dict[int, str] = {
        GGUFQuantizationType.F32: "F32",
        GGUFQuantizationType.F16: "F16",
        GGUFQuantizationType.BF16: "BF16",
    }
    return GgufTensor, GGUF_QUANT_SIZES, GGUFQuantizationType, plain_tags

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
_JSON_MAX_NESTING_DEPTH = 64
# Possessive, non-failing string arm consumes valid or unterminated JSON strings in one O(N) pass.
_JSON_NON_BRACKET_RE = re.compile(r'"(?:[^"\\]++|\\.?)*+"?|[^{}\[\]"]++', re.DOTALL)


class CheckpointError(ValueError):
    """A checkpoint whose header does not describe supported tensor bytes."""


@dataclass(frozen=True, slots=True)
class _TensorLayout:
    """Logical descriptor and byte layout parsed from a checkpoint header."""

    storage_dtype: torch.dtype
    tag: str  # logical dtype, in safetensors notation
    shape: tuple[int, ...]  # logical shape
    offset: int  # from the start of the file
    length: int
    quant_type: int | None = None
    packed_shape: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class _UnsupportedGgufTensor:
    """Keep the key enumerable and report the reason when its value is requested."""

    reason: str


type _StoredValue = FileBackedTensor | QuantizedCheckpointTensor | _UnsupportedGgufTensor


class LazyStateDict(Mapping[str, FileBackedTensor | QuantizedCheckpointTensor]):
    """Read-only mapping from checkpoint keys to handle-free tensor descriptors.

    :meth:`open` validates checkpoint headers, captures immutable
    :class:`FileRef` fingerprints, and closes every OS file descriptor before
    returning. Entries are exposed raw without auto-folding quantized companion
    tensors:

    - Single ``.safetensors`` files emit :class:`FileBackedTensor` entries.
    - Sharded ``*.safetensors.index.json`` files treat ``weight_map`` as an
      authoritative allowlist, open each referenced shard sequentially to parse
      its header and ``__metadata__``, reject mapped keys missing from their
      assigned shard, ignore unindexed tensors (including unindexed duplicates
      in other shards), and record per-shard metadata in :meth:`shard_metadata`.
    - ``.gguf`` files parse v2/v3 headers through buffered file reads (never
      ``mmap.mmap``), skip tokenizer metadata, emit :class:`FileBackedTensor` for
      plain floats (``F32``, ``F16``, ``BF16``) and :class:`QuantizedCheckpointTensor`
      (wrapping :class:`~piper_kernels.weights.GgufTensor`) for supported
      2-D quantized matrices, and defer unsupported encodings or otherwise valid packed shapes
      with the wrong rank or zero columns until lookup.

    Synchronous reads go directly through each descriptor's
    :meth:`~piper_offload.FileBackedTensor.read_cpu` or
    :meth:`~piper_offload.QuantizedCheckpointTensor.read_cpu` (and
    :meth:`~piper_offload.FileBackedTensor.read_bytes` for raw bytes) with an
    explicit ``max_bytes`` bound.
    """

    def __init__(
        self,
        *,
        path: Path,
        entries: Mapping[str, _StoredValue],
        shard_metadata: Mapping[Path, dict[str, str] | None],
    ) -> None:
        self._path = path
        self._entries: dict[str, _StoredValue] = dict(entries)
        self._shard_metadata: dict[Path, dict[str, str] | None] = {
            shard: dict(meta) if meta is not None else None
            for shard, meta in shard_metadata.items()
        }

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        allow_external_symlinks: bool = True,
    ) -> Self:
        """Open ``path``, validate its header(s), close all file handles, and return a lazy state dict.

        When ``allow_external_symlinks=False``, checkpoint files and sharded
        index shard paths must resolve within the checkpoint's parent
        directory; symlinks resolving outside that directory raise
        :class:`CheckpointError` before opening. Defaults to ``True`` so
        HuggingFace Hub snapshot symlinks to ``../../blobs/<digest>`` work out
        of the box.
        """
        if not isinstance(allow_external_symlinks, bool):
            raise TypeError(
                f"allow_external_symlinks must be a bool, got {type(allow_external_symlinks).__name__}."
            )
        raw_path = Path(path)
        suffix = raw_path.suffix.lower()
        if suffix == ".json":
            return cls._open_sharded_index(raw_path, allow_external_symlinks=allow_external_symlinks)
        if suffix == ".gguf":
            return cls._open_gguf(raw_path, allow_external_symlinks=allow_external_symlinks)
        return cls._open_safetensors(raw_path, allow_external_symlinks=allow_external_symlinks)

    @classmethod
    def _open_safetensors(cls, raw_path: Path, *, allow_external_symlinks: bool) -> Self:
        allowed_dir = None if allow_external_symlinks else raw_path.parent.resolve()
        open_path = (
            raw_path
            if allowed_dir is None
            else _resolve_contained_path(raw_path, allowed_dir, label=f"checkpoint {raw_path}")
        )
        ref, raw_entries, metadata = _read_safetensors_file(
            open_path,
            allowed_dir=allowed_dir,
        )
        entries = {
            name: FileBackedTensor(
                file_ref=ref,
                offset=entry.offset,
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
    def _open_sharded_index(cls, raw_path: Path, *, allow_external_symlinks: bool) -> Self:
        index_dir = raw_path.parent.resolve()
        allowed_dir = None if allow_external_symlinks else index_dir
        open_index_path = (
            raw_path
            if allowed_dir is None
            else _resolve_contained_path(raw_path, allowed_dir, label=f"sharded index {raw_path}")
        )
        with _open_regular_file(
            open_index_path,
            not_regular_error=f"sharded index {raw_path} is not a regular file",
            allowed_dir=allowed_dir,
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
            shard_path = _resolve_shard_path(
                index_dir,
                shard_name,
                allow_external_symlinks=allow_external_symlinks,
            )
            shard_to_keys.setdefault(shard_path, []).append(tensor_name)
            shard_display.setdefault(shard_path, shard_name)

        built_entries: dict[str, FileBackedTensor] = {}
        shard_metadata: dict[Path, dict[str, str] | None] = {}
        for shard_path in sorted(shard_to_keys):
            display_name = shard_display[shard_path]
            expected_keys = shard_to_keys[shard_path]
            ref, raw_entries, shard_meta = _read_safetensors_file(
                shard_path,
                missing_error=f"shard {display_name!r} referenced by {raw_path} does not exist",
                allowed_dir=allowed_dir,
            )
            for tensor_name in expected_keys:
                raw_entry = raw_entries.get(tensor_name)
                if raw_entry is None:
                    raise CheckpointError(
                        f"tensor {tensor_name!r} assigned to shard {display_name!r} is missing from that shard"
                    )
                built_entries[tensor_name] = FileBackedTensor(
                    file_ref=ref,
                    offset=raw_entry.offset,
                    dtype=raw_entry.storage_dtype,
                    shape=raw_entry.shape,
                )
            shard_metadata[ref.path] = dict(shard_meta) if shard_meta is not None else None

        return cls(path=raw_path, entries=dict(sorted(built_entries.items())), shard_metadata=shard_metadata)

    @classmethod
    def _open_gguf(cls, raw_path: Path, *, allow_external_symlinks: bool) -> Self:
        allowed_dir = None if allow_external_symlinks else raw_path.parent.resolve()
        open_path = (
            raw_path
            if allowed_dir is None
            else _resolve_contained_path(raw_path, allowed_dir, label=f"checkpoint {raw_path}")
        )
        with _open_regular_file(open_path, allowed_dir=allowed_dir) as file:
            fd = file.fileno()
            ref = FileRef.from_fd(open_path, fd)
            if allowed_dir is not None and (ref.path == allowed_dir or not ref.path.is_relative_to(allowed_dir)):
                raise CheckpointError(f"checkpoint {raw_path} resolves outside {allowed_dir}")
            raw_entries = _read_gguf_header(file, ref.size)
            ref.verify_fd(fd)

        gguf_tensor_cls, _, gguf_quant_type_cls, _ = _gguf_support()
        entries: dict[str, _StoredValue] = {}
        for name, raw in sorted(raw_entries.items()):
            if isinstance(raw, _UnsupportedGgufTensor):
                entries[name] = raw
            elif raw.quant_type is not None:
                assert raw.packed_shape is not None
                packed = FileBackedTensor(
                    file_ref=ref,
                    offset=raw.offset,
                    dtype=torch.uint8,
                    shape=raw.packed_shape,
                )
                entries[name] = QuantizedCheckpointTensor(
                    gguf_tensor_cls,
                    storage={"packed": packed},
                    metadata={
                        "quant_type": gguf_quant_type_cls(raw.quant_type),
                        "dtype": torch.bfloat16,
                    },
                    logical_shape=(raw.shape[0], raw.shape[1]),
                )
            else:
                entries[name] = FileBackedTensor(
                    file_ref=ref,
                    offset=raw.offset,
                    dtype=raw.storage_dtype,
                    shape=raw.shape,
                )
        return cls(path=raw_path, entries=entries, shard_metadata={ref.path: None})

    @property
    def path(self) -> Path:
        """Path to the checkpoint file or sharded index that backs this state dict."""
        return self._path

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """No-op: ``LazyStateDict`` retains no open file descriptors."""

    def __getitem__(self, name: str) -> FileBackedTensor | QuantizedCheckpointTensor:
        try:
            entry = self._entries[name]
        except KeyError:
            raise KeyError(f"{self._path} has no tensor {name!r}") from None
        if isinstance(entry, _UnsupportedGgufTensor):
            raise CheckpointError(entry.reason)
        return entry

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._entries

    def __repr__(self) -> str:
        return f"LazyStateDict(path={str(self._path)!r}, tensors={len(self._entries)})"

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


def _read_gguf_header(file: io.BufferedReader, size: int) -> dict[str, _TensorLayout | _UnsupportedGgufTensor]:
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


def _parse_gguf_header(reader: _GgufReader, size: int) -> dict[str, _TensorLayout | _UnsupportedGgufTensor]:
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
    entries: dict[str, _TensorLayout | _UnsupportedGgufTensor] = {}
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
) -> _TensorLayout | _UnsupportedGgufTensor:
    _, gguf_quant_sizes, gguf_quant_type_cls, plain_tags = _gguf_support()
    if quant_type in plain_tags:
        tag = plain_tags[quant_type]
        dtype = _DTYPES[tag]
        try:
            meta = torch.empty(shape, dtype=dtype, device="meta")
        except (RuntimeError, TypeError, OverflowError) as error:
            raise CheckpointError(f"GGUF tensor {name!r} has a shape PyTorch cannot represent: {error}") from None
        entry = _TensorLayout(dtype, tag, shape, offset, meta.numel() * meta.element_size())
    elif quant_type in gguf_quant_sizes:
        block_size, type_size = gguf_quant_sizes[gguf_quant_type_cls(quant_type)]
        if not shape or shape[-1] % block_size:
            raise CheckpointError(f"GGUF tensor {name!r} has rows that are not whole {block_size}-value blocks")
        packed_shape = (*shape[:-1], shape[-1] // block_size * type_size)
        try:
            torch.empty(shape, dtype=torch.bfloat16, device="meta")
            packed_meta = torch.empty(packed_shape, dtype=torch.uint8, device="meta")
        except (RuntimeError, TypeError, OverflowError) as error:
            raise CheckpointError(f"GGUF tensor {name!r} has a shape PyTorch cannot represent: {error}") from None
        entry = _TensorLayout(
            torch.uint8, "BF16", shape, offset, packed_meta.numel(),
            quant_type=quant_type, packed_shape=packed_shape,
        )
    else:
        return _UnsupportedGgufTensor(f"unsupported GGUF quantization type {quant_type!r} for {name!r}")
    if offset + entry.length > size:
        raise CheckpointError(f"GGUF tensor {name!r} extends outside the checkpoint")
    if entry.quant_type is not None:
        if len(shape) != 2:
            return _UnsupportedGgufTensor(f"quantized GGUF tensor {name!r} must be a matrix, got {shape}")
        if shape[1] == 0:
            return _UnsupportedGgufTensor(f"quantized GGUF tensor {name!r} must have non-zero columns, got {shape}")
    return entry


def _posix_open_step(
    target: Path | str,
    flags: int,
    *,
    dir_fd: int | None,
    missing_error: str | None,
    symlink_error: str | None,
) -> int:
    try:
        return os.open(target, flags) if dir_fd is None else os.open(target, flags, dir_fd=dir_fd)
    except (FileNotFoundError, IsADirectoryError) as error:
        if missing_error is not None:
            raise CheckpointError(missing_error) from error
        raise
    except OSError as error:
        if symlink_error is not None and error.errno in (
            errno.ELOOP,
            errno.ENOTDIR,
            getattr(errno, "EMLINK", errno.ELOOP),
        ):
            raise CheckpointError(symlink_error) from None
        raise


def _open_posix_contained_fd(
    path: Path,
    allowed_dir: Path,
    *,
    nonblock: int,
    cloexec: int,
    missing_error: str | None,
) -> int:
    """Open ``path`` strictly inside ``allowed_dir`` via ``dir_fd`` without following symlinks."""
    try:
        rel_parts = path.relative_to(allowed_dir).parts
    except ValueError:
        raise CheckpointError(f"checkpoint path {path} resolves outside {allowed_dir}") from None
    if not rel_parts:
        raise CheckpointError(f"checkpoint path {path} resolves outside {allowed_dir}")

    o_directory = cast(int, getattr(os, "O_DIRECTORY", 0))
    o_nofollow = cast(int, getattr(os, "O_NOFOLLOW", 0))
    symlink_error = f"checkpoint path {path} cannot follow symlinks when allow_external_symlinks=False"
    dir_fd = _posix_open_step(
        allowed_dir,
        os.O_RDONLY | o_directory | cloexec,
        dir_fd=None,
        missing_error=missing_error,
        symlink_error=None,
    )
    try:
        for segment in rel_parts[:-1]:
            next_fd = _posix_open_step(
                segment,
                os.O_RDONLY | o_directory | o_nofollow | cloexec,
                dir_fd=dir_fd,
                missing_error=missing_error,
                symlink_error=symlink_error,
            )
            os.close(dir_fd)
            dir_fd = next_fd
        return _posix_open_step(
            rel_parts[-1],
            os.O_RDONLY | nonblock | o_nofollow | cloexec,
            dir_fd=dir_fd,
            missing_error=missing_error,
            symlink_error=symlink_error,
        )
    finally:
        os.close(dir_fd)


def _open_posix_regular_file(
    path: Path,
    nonblock: int,
    *,
    missing_error: str | None,
    not_regular_error: str | None,
    allowed_dir: Path | None,
) -> io.BufferedReader:
    cloexec = cast(int, getattr(os, "O_CLOEXEC", 0))
    if allowed_dir is not None:
        fd = _open_posix_contained_fd(
            path,
            allowed_dir,
            nonblock=nonblock,
            cloexec=cloexec,
            missing_error=missing_error,
        )
    else:
        fd = _posix_open_step(
            path,
            os.O_RDONLY | nonblock | cloexec,
            dir_fd=None,
            missing_error=missing_error,
            symlink_error=None,
        )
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


def _open_fallback_regular_file(
    path: Path,
    *,
    missing_error: str | None,
    not_regular_error: str | None,
    allowed_dir: Path | None,
) -> io.BufferedReader:
    if missing_error is not None and path.is_dir():
        raise CheckpointError(missing_error)
    try:
        file = path.open("rb")
    except (FileNotFoundError, IsADirectoryError) as error:
        if missing_error is not None:
            raise CheckpointError(missing_error) from error
        raise
    try:
        st = os.fstat(file.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise CheckpointError(not_regular_error or f"checkpoint {path} is not a regular file")
        if allowed_dir is not None:
            resolved = _resolve_contained_path(path, allowed_dir, label=f"checkpoint path {path}")
            try:
                st_after = resolved.stat()
            except OSError as error:
                raise CheckpointError(
                    f"checkpoint path {path} changed during open: {error}"
                ) from None
            if st_after.st_dev != st.st_dev or st_after.st_ino != st.st_ino:
                raise CheckpointError(f"checkpoint path {path} changed during open")
        return file
    except BaseException:
        with contextlib.suppress(OSError):
            file.close()
        raise


def _open_regular_file(
    path: Path,
    *,
    missing_error: str | None = None,
    not_regular_error: str | None = None,
    allowed_dir: Path | None = None,
) -> io.BufferedReader:
    nonblock = cast(int | None, getattr(os, "O_NONBLOCK", None))
    supports_contained_posix = (
        os.open in os.supports_dir_fd
        and bool(getattr(os, "O_DIRECTORY", 0))
        and bool(getattr(os, "O_NOFOLLOW", 0))
    )
    if nonblock is not None and (allowed_dir is None or supports_contained_posix):
        return _open_posix_regular_file(
            path,
            nonblock,
            missing_error=missing_error,
            not_regular_error=not_regular_error,
            allowed_dir=allowed_dir,
        )
    return _open_fallback_regular_file(
        path,
        missing_error=missing_error,
        not_regular_error=not_regular_error,
        allowed_dir=allowed_dir,
    )


def _read_safetensors_file(
    path: Path,
    *,
    missing_error: str | None = None,
    allowed_dir: Path | None = None,
) -> tuple[FileRef, dict[str, _TensorLayout], dict[str, str] | None]:
    with _open_regular_file(path, missing_error=missing_error, allowed_dir=allowed_dir) as file:
        fd = file.fileno()
        ref = FileRef.from_fd(path, fd)
        if allowed_dir is not None and (ref.path == allowed_dir or not ref.path.is_relative_to(allowed_dir)):
            raise CheckpointError(f"checkpoint path {path} resolves outside {allowed_dir}")
        raw_entries, metadata = _read_header(file, ref.size)
        ref.verify_fd(fd)
    return ref, raw_entries, metadata


def _validate_json_nesting_depth(text: str, *, label: str) -> None:
    """Reject JSON whose container nesting depth exceeds ``_JSON_MAX_NESTING_DEPTH``."""
    brackets = _JSON_NON_BRACKET_RE.sub("", text)
    depth = 0
    for ch in brackets:
        if ch in "{[":
            depth += 1
            if depth > _JSON_MAX_NESTING_DEPTH:
                raise CheckpointError(
                    f"{label} exceeds maximum JSON nesting depth of {_JSON_MAX_NESTING_DEPTH}"
                )
        else:
            depth -= 1
            if depth < 0:
                raise CheckpointError(f"{label} is not valid JSON: unbalanced brackets")
    if depth != 0:
        raise CheckpointError(f"{label} is not valid JSON: unbalanced brackets")


def _load_json_bytes(raw: bytes, *, label: str) -> object:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CheckpointError(f"{label} is not valid JSON: {error}") from None
    _validate_json_nesting_depth(text, label=label)
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as error:
        if isinstance(error, CheckpointError):
            raise
        raise CheckpointError(f"{label} is not valid JSON: {error}") from None


def _parse_sharded_index(raw_json: bytes) -> dict[str, str]:
    payload = _load_json_bytes(raw_json, label="sharded index")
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


def _resolve_contained_path(path: Path, allowed_dir: Path, *, label: str) -> Path:
    """Resolve ``path`` and require that it stays strictly inside ``allowed_dir``."""
    try:
        resolved = Path(os.path.realpath(path, strict=os.path.ALLOW_MISSING))
    except (OSError, RuntimeError) as error:
        raise CheckpointError(f"{label} cannot be resolved inside {allowed_dir}: {error}") from None
    if resolved == allowed_dir or not resolved.is_relative_to(allowed_dir):
        raise CheckpointError(f"{label} resolves outside {allowed_dir}")
    return resolved


def _resolve_shard_path(
    index_dir: Path,
    shard_name: str,
    *,
    allow_external_symlinks: bool = True,
) -> Path:
    last_segment = shard_name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if not shard_name or "\x00" in shard_name or last_segment in ("", "."):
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
    if posix_rel.suffix.lower() != ".safetensors" or win_rel.suffix.lower() != ".safetensors":
        raise CheckpointError(
            f"shard path {shard_name!r} in sharded index must be a '.safetensors' file"
        )
    candidate = index_dir / Path(shard_name)
    if candidate == index_dir or not candidate.is_relative_to(index_dir):
        raise CheckpointError(f"shard path {shard_name!r} escapes index directory {index_dir}")
    if not allow_external_symlinks:
        return _resolve_contained_path(candidate, index_dir, label=f"shard path {shard_name!r}")
    return candidate


def _read_header(file: io.BufferedReader, size: int) -> tuple[dict[str, _TensorLayout], dict[str, str] | None]:
    if size < 8:
        raise CheckpointError("not a safetensors file: shorter than its 8-byte header length")
    prefix = file.read(8)
    if len(prefix) != 8:
        raise CheckpointError("not a safetensors file: shorter than its 8-byte header length")
    (header_size,) = struct.unpack("<Q", prefix)
    if header_size > _HEADER_LIMIT or 8 + header_size > size:
        raise CheckpointError(
            f"safetensors header length exceeds the file or the {_HEADER_LIMIT}-byte limit"
        )
    raw = file.read(header_size)
    if len(raw) != header_size:
        raise CheckpointError("safetensors header truncated before expected length")
    # Strict UTF-8 starting at the brace, as safetensors requires: no BOM, no
    # leading whitespace, no other encoding json.loads would guess.
    if not raw.startswith(b"{"):
        raise CheckpointError("header must begin with '{'")
    header = _load_json_bytes(raw, label="header")
    if not isinstance(header, dict):
        raise CheckpointError("header must be a JSON object")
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


def _parse_entry(name: str, raw: object, data_start: int, data_size: int) -> _TensorLayout:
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
    return _TensorLayout(dtype, tag, tuple(shape), data_start + start, end - start)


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
    "FileBackedTensor",
    "FileRef",
    "LazyStateDict",
    "QuantizedCheckpointTensor",
]
