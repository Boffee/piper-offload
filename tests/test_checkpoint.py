"""Read-only checkpoint mapping: safe_open surface, validation, lifetime, and provenance."""

import ctypes
import errno
import gc
import json
import os
import struct
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch

import piper_offload
import piper_offload.checkpoint as checkpoint_module
import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    CheckpointError,
    CheckpointManifest,
    FileRef,
    FileSlice,
    FileTensor,
    GgufEntry,
    MappedCheckpoint,
    _mapped_file,
    file_slice,
)

_TAGS = {dtype: tag for tag, dtype in checkpoint_module._DTYPES.items()}


def _write(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> bytes:
    """Write a safetensors file by hand and return its data section."""
    header: dict[str, object] = {}
    data = bytearray()
    for name, tensor in tensors.items():
        raw = _raw_bytes(tensor)
        header[name] = {
            "dtype": _TAGS[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    if metadata is not None:
        header["__metadata__"] = metadata
    encoded = json.dumps(header).encode()
    encoded += b" " * (-(8 + len(encoded)) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(data))
    return bytes(data)


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    if not tensor.numel():
        return b""
    flat = tensor.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    return ctypes.string_at(flat.data_ptr(), flat.nbytes)


def _write_raw(path: Path, header: object, data: bytes = b"") -> None:
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


@pytest.fixture
def sample(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    tensors = {
        "block.0.weight": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "block.0.scale": torch.tensor(0.5, dtype=torch.bfloat16),
        "block.0.bias": torch.arange(4, dtype=torch.int8),
        "block.1.empty": torch.empty(0, 3, dtype=torch.float16),
        "flags": torch.tensor([True, False, True]),
    }
    path = tmp_path / "model.safetensors"
    _write(path, tensors, {"format": "pt", "note": "hand-written"})
    return path, tensors


def test_reading_surface_matches_the_written_tensors(sample) -> None:
    path, tensors = sample
    with MappedCheckpoint(path) as reader:
        assert reader.keys() == sorted(tensors)
        assert reader.metadata() == {"format": "pt", "note": "hand-written"}
        for name, expected in tensors.items():
            piece = reader.get_slice(name)
            assert piece.get_dtype() == _TAGS[expected.dtype]
            assert piece.get_shape() == list(expected.shape)
            actual = reader.get_tensor(name)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            torch.testing.assert_close(actual, expected)
        with pytest.raises(KeyError, match="no tensor 'missing'"):
            reader.get_tensor("missing")


def test_matches_safetensors_reader(sample) -> None:
    safetensors = pytest.importorskip("safetensors")
    path, tensors = sample
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as reference, MappedCheckpoint(path) as reader:
        assert reader.keys() == list(reference.keys())
        assert reader.metadata() == reference.metadata()
        for name in tensors:
            torch.testing.assert_close(reader.get_tensor(name), reference.get_tensor(name))
            assert reader.get_slice(name).get_dtype() == reference.get_slice(name).get_dtype()
            assert reader.get_slice(name).get_shape() == reference.get_slice(name).get_shape()
        torch.testing.assert_close(
            reader.get_slice("block.0.weight")[1:3, 2:5], reference.get_slice("block.0.weight")[1:3, 2:5],
        )


def test_indexing_a_slice_views_the_mapped_tensor(sample) -> None:
    path, tensors = sample
    with MappedCheckpoint(path) as reader:
        weight = tensors["block.0.weight"]
        piece = reader.get_slice("block.0.weight")
        torch.testing.assert_close(piece[1:3], weight[1:3])
        torch.testing.assert_close(piece[..., 2], weight[..., 2])
        torch.testing.assert_close(piece[0], weight[0])
        assert file_slice(piece[1:3]) == file_slice(reader.get_tensor("block.0.weight"))


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="POSIX readahead advice")
def test_reader_advises_sequential_readahead_like_torch_from_file(sample, monkeypatch) -> None:
    path, _tensors = sample
    calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, offset, length, advice: calls.append((offset, length, advice)))
    MappedCheckpoint(path)
    assert calls == [(0, path.stat().st_size, os.POSIX_FADV_SEQUENTIAL)]


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="POSIX readahead advice")
def test_reader_ignores_rejected_readahead_advice(sample, monkeypatch) -> None:
    path, tensors = sample

    def refuse(fd: int, offset: int, length: int, advice: int) -> None:
        raise OSError(errno.EINVAL, "advice not supported here")

    monkeypatch.setattr(os, "posix_fadvise", refuse)
    with MappedCheckpoint(path) as reader:
        torch.testing.assert_close(reader.get_tensor("block.0.weight"), tensors["block.0.weight"])


def test_no_metadata_reads_as_none(tmp_path: Path) -> None:
    path = tmp_path / "bare.safetensors"
    _write(path, {"w": torch.ones(2)})
    assert MappedCheckpoint(path).metadata() is None


def test_tensors_are_views_into_a_read_only_mapping_with_their_own_storage(sample) -> None:
    path, tensors = sample
    reader = MappedCheckpoint(path)
    weight = reader.get_tensor("block.0.weight")
    bias = reader.get_tensor("block.0.bias")
    assert not weight.untyped_storage().resizable()
    assert weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()
    assert bias.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()
    # Two reads of one tensor map the same bytes.
    assert reader.get_tensor("block.0.weight").data_ptr() == weight.data_ptr()


def test_provenance_names_the_open_file_and_exact_byte_range(sample) -> None:
    path, tensors = sample
    data = path.read_bytes()
    reader = MappedCheckpoint(path)
    weight = reader.get_tensor("block.0.weight")
    piece = file_slice(weight)
    assert piece is not None
    assert piece.length == weight.numel() * weight.element_size()
    assert data[piece.offset:piece.offset + piece.length] == _raw_bytes(weight)
    piece.file.seek(piece.offset)
    assert piece.file.read(piece.length) == data[piece.offset:piece.offset + piece.length]
    # A view shares its base's storage and so its slice; other storage has none.
    assert file_slice(weight[1:3]) is piece
    assert file_slice(torch.ones(4)) is None
    assert file_slice(reader.get_tensor("block.1.empty")) is None


def test_tensors_and_provenance_outlive_the_reader_and_die_with_the_last_tensor(sample) -> None:
    path, tensors = sample
    with MappedCheckpoint(path) as reader:
        weight = reader.get_tensor("block.0.weight")
        mapping_ref = weakref.ref(reader._mapping)
        file_ref = weakref.ref(mapping_ref().file)
    del reader
    gc.collect()
    assert mapping_ref() is not None
    assert file_ref() is not None and not file_ref().closed
    torch.testing.assert_close(weight, tensors["block.0.weight"])
    assert file_slice(weight) is not None
    pointer = weight.untyped_storage().data_ptr()
    del weight
    gc.collect()
    assert mapping_ref() is None
    assert file_ref() is None
    assert pointer not in _mapped_file._provenance


def test_closed_reader_refuses_new_tensors_but_keeps_existing_ones(sample) -> None:
    path, tensors = sample
    reader = MappedCheckpoint(path)
    bias = reader.get_tensor("block.0.bias")
    reader.close()
    for name in ("block.0.weight", "block.1.empty"):
        with pytest.raises(RuntimeError, match="is closed"):
            reader.get_tensor(name)
    torch.testing.assert_close(bias, tensors["block.0.bias"])
    assert reader.get_slice("block.0.weight").get_shape() == [4, 6]


_ENTRY = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
_BAD_HEADERS = [
    ({"w": _ENTRY}, b"\0" * 4, "invalid data_offsets"),
    ({"w": {**_ENTRY, "shape": [3]}}, b"\0" * 8, "holds 8 bytes but its shape and dtype need 12"),
    ({"w": {**_ENTRY, "dtype": "F4"}}, b"\0" * 8, "unsupported dtype 'F4'"),
    ({"w": {**_ENTRY, "shape": [-2]}}, b"\0" * 8, "invalid shape"),
    ({"w": {**_ENTRY, "data_offsets": [8, 0]}}, b"\0" * 8, "invalid data_offsets"),
    ({"w": {**_ENTRY, "data_offsets": [0]}}, b"\0" * 8, "invalid data_offsets"),
    ({"w": _ENTRY, "v": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}, b"\0" * 8, "overlaps"),
    ({"w": "not an object"}, b"", "must be a JSON object"),
    ({"__metadata__": {"a": 1}, "w": _ENTRY}, b"\0" * 8, "__metadata__ must map strings to strings"),
    ([], b"", "must begin with"),
    ({"w": {**_ENTRY, "data_offsets": [4, 12]}}, b"\0" * 12, "4 unclaimed bytes before tensor 'w'"),
    ({"w": _ENTRY}, b"\0" * 12, "4 unclaimed bytes after the last tensor"),
    (
        {"w": _ENTRY, "v": {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]}},
        b"\0" * 16,
        "4 unclaimed bytes before tensor 'v'",
    ),
    ({}, b"\0" * 4, "4 unclaimed bytes after the last tensor"),
    ({"w": {"dtype": "F32", "shape": [0, 2**63], "data_offsets": [0, 0]}}, b"", "cannot represent"),
    ({"w": {"dtype": "F32", "shape": [0, 2**62, 4], "data_offsets": [0, 0]}}, b"", "cannot represent"),
    ({"w": {"dtype": "F32", "shape": [2, -1], "data_offsets": [0, 0]}}, b"", "invalid shape"),
    ({"w": _ENTRY, "e": {"dtype": "F32", "shape": [0], "data_offsets": [4, 4]}}, b"\0" * 8, "overlaps"),
    ({"w": {**_ENTRY, "note": float("nan")}}, b"\0" * 8, "NaN is not valid JSON"),
    ({"w": {**_ENTRY, "note": float("inf")}}, b"\0" * 8, "Infinity is not valid JSON"),
]


@pytest.mark.parametrize(("header", "data", "message"), _BAD_HEADERS)
def test_malformed_headers_are_rejected_before_any_tensor_exists(tmp_path: Path, header, data, message) -> None:
    path = tmp_path / "bad.safetensors"
    _write_raw(path, header, data)
    with pytest.raises(CheckpointError, match=message):
        MappedCheckpoint(path)


def test_duplicate_keys_truncation_and_bad_length_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.safetensors"
    entry = b'"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}'
    encoded = b"{" + entry + b", " + entry + b"}"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * 4)
    with pytest.raises(CheckpointError, match="duplicate header key 'w'"):
        MappedCheckpoint(path)
    path.write_bytes(b"\0\0\0")
    with pytest.raises(CheckpointError, match="shorter than its 8-byte header length"):
        MappedCheckpoint(path)
    path.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(CheckpointError, match="exceeds the file"):
        MappedCheckpoint(path)
    path.write_bytes(struct.pack("<Q", 2) + b"{]")
    with pytest.raises(CheckpointError, match="not valid JSON"):
        MappedCheckpoint(path)


def test_empty_tensor_at_a_shared_offset_is_valid_in_either_header_order(tmp_path: Path) -> None:
    for order in (("w", "e"), ("e", "w")):
        entries = {
            "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "e": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
        path = tmp_path / f"{'-'.join(order)}.safetensors"
        _write_raw(path, {name: entries[name] for name in order}, b"\0" * 8)
        reader = MappedCheckpoint(path)
        assert reader.get_tensor("e").shape == (0,)
        assert reader.get_tensor("w").shape == (2,)


def test_header_must_be_strict_utf8_starting_at_the_brace(tmp_path: Path) -> None:
    path = tmp_path / "enc.safetensors"
    for raw, message in (
        (b" {}", "must begin with"),
        (b"\xef\xbb\xbf{}", "must begin with"),
        ("{}".encode("utf-16-le"), "not valid JSON"),  # starts with the brace byte, then NULs
        ("{}".encode("utf-16-be"), "must begin with"),
        (b"{\x00}\x00", "not valid JSON"),
        (b'{"\xff": 1}', "not valid JSON"),
    ):
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)
        with pytest.raises(CheckpointError, match=message):
            MappedCheckpoint(path)
    assert checkpoint_module._HEADER_LIMIT == 100_000_000


def test_scalars_and_empty_tensors(tmp_path: Path) -> None:
    path = tmp_path / "edge.safetensors"
    tensors = {"scalar": torch.tensor(3.0, dtype=torch.float64), "empty": torch.empty(0, dtype=torch.int64)}
    _write(path, tensors)
    reader = MappedCheckpoint(path)
    scalar = reader.get_tensor("scalar")
    assert scalar.shape == () and scalar.item() == 3.0
    assert file_slice(scalar) is not None and file_slice(scalar).length == 8
    empty = reader.get_tensor("empty")
    assert empty.shape == (0,) and empty.dtype == torch.int64
    assert reader.get_slice("empty").get_shape() == [0]


def test_every_supported_dtype_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "dtypes.safetensors"
    tensors = {}
    for tag, dtype in checkpoint_module._DTYPES.items():
        base = torch.arange(4, dtype=torch.float32)
        if dtype is torch.bool:
            tensors[tag] = base.bool()
        elif dtype is torch.float8_e8m0fnu:
            tensors[tag] = torch.arange(4, dtype=torch.uint8).view(dtype)  # E8M0 has no conversion from float
        else:
            tensors[tag] = base.to(dtype)
    assert "F8_E8M0" in tensors
    _write(path, tensors)
    reader = MappedCheckpoint(path)
    for tag, expected in tensors.items():
        actual = reader.get_tensor(tag)
        assert actual.dtype == expected.dtype
        assert _raw_bytes(actual) == _raw_bytes(expected)


def test_collecting_a_mapping_inside_the_lock_does_not_deadlock(tmp_path: Path) -> None:
    """A finalizer runs wherever the collector fires, including under the provenance lock.

    ``get_tensor`` allocates while holding that lock, and any such allocation can
    trigger a cycle collection that drops the last reference to another mapping.
    A non-reentrant lock deadlocks the collecting thread against itself.
    """
    path = tmp_path / "collected.safetensors"
    _write(path, {"t": torch.arange(8, dtype=torch.float32)})

    def strand_a_mapping() -> None:
        reader = MappedCheckpoint(path)
        reader.get_tensor("t")
        cycle: dict[str, object] = {}
        cycle["self"] = cycle  # reachable only as a cycle, so only gc.collect() frees it
        cycle["reader"] = reader

    gc.disable()
    try:
        strand_a_mapping()
        with _mapped_file._lock:
            gc.collect()
    finally:
        gc.enable()


# ---------------------------------------------------------------------------
# CheckpointManifest (PR 1 handle-free raw manifest)
# ---------------------------------------------------------------------------


def _write_index(path: Path, weight_map: dict[str, str], *, extra: dict[str, object] | None = None) -> None:
    payload: dict[str, object] = {"weight_map": weight_map}
    if extra is not None:
        payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_pr1_public_exports_include_manifest_and_legacy_symbols() -> None:
    top_all = set(piper_offload.__all__)
    assert {
        "CheckpointError",
        "CheckpointManifest",
        "FileRef",
        "FileSlice",
        "FileTensor",
        "GgufEntry",
        "MappedCheckpoint",
        "file_slice",
    } <= top_all
    assert piper_offload.CheckpointManifest is CheckpointManifest
    assert piper_offload.FileRef is FileRef
    assert piper_offload.FileSlice is FileSlice
    assert piper_offload.FileTensor is FileTensor
    assert piper_offload.GgufEntry is GgufEntry
    assert piper_offload.MappedCheckpoint is MappedCheckpoint
    assert "TensorSlice" in checkpoint_module.__all__


def test_manifest_single_safetensors_mapping_metadata_and_reads(sample) -> None:
    path, tensors = sample
    with CheckpointManifest.open(str(path)) as manifest:
        assert isinstance(manifest, Mapping)
        assert manifest.path == path
        assert len(manifest) == len(tensors)
        assert list(manifest) == sorted(tensors)
        assert list(manifest.keys()) == sorted(tensors)
        assert "block.0.weight" in manifest
        assert "missing" not in manifest
        assert manifest.get("missing") is None

        meta = manifest.metadata()
        assert meta == {"format": "pt", "note": "hand-written"}
        assert meta is not None
        meta["format"] = "mutated"
        assert manifest.metadata() == {"format": "pt", "note": "hand-written"}

        shard_meta = manifest.shard_metadata()
        assert list(shard_meta) == [path.resolve()]
        assert shard_meta[path.resolve()] == {"format": "pt", "note": "hand-written"}
        assert shard_meta[path.resolve()] is not None
        shard_meta[path.resolve()]["note"] = "mutated"  # type: ignore[index]
        assert manifest.shard_metadata()[path.resolve()] == {"format": "pt", "note": "hand-written"}

        refs: set[FileRef] = set()
        for name, expected in tensors.items():
            entry = manifest[name]
            assert isinstance(entry, FileTensor)
            assert entry.dtype == expected.dtype
            assert entry.shape == expected.shape
            assert entry.nbytes == expected.numel() * expected.element_size()
            assert entry.file_ref.path in manifest.shard_metadata()
            refs.add(entry.file_ref)

            raw = manifest.read_bytes(name, max_bytes=entry.nbytes)
            assert raw == _raw_bytes(expected)
            actual = manifest.read_tensor(name, max_bytes=entry.nbytes)
            assert isinstance(actual, torch.Tensor)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            torch.testing.assert_close(actual, expected)

        assert len(refs) == 1
        with pytest.raises(KeyError, match="no tensor 'missing'"):
            _ = manifest["missing"]

    # close() / __exit__ are no-ops because no handle is retained.
    manifest.close()
    torch.testing.assert_close(
        manifest.read_tensor("block.0.weight", max_bytes=tensors["block.0.weight"].nbytes),
        tensors["block.0.weight"],
    )


def test_manifest_single_safetensors_scalars_empty_and_all_dtypes(tmp_path: Path) -> None:
    empty_ckpt = tmp_path / "empty_file.safetensors"
    _write_raw(empty_ckpt, {}, b"")
    empty_manifest = CheckpointManifest.open(empty_ckpt)
    assert len(empty_manifest) == 0
    assert list(empty_manifest) == []
    assert empty_manifest.metadata() is None
    assert empty_manifest.shard_metadata() == {empty_ckpt.resolve(): None}

    edge_ckpt = tmp_path / "edge.safetensors"
    tensors = {
        "scalar": torch.tensor(3.5, dtype=torch.float64),
        "empty_2d": torch.empty(0, 5, dtype=torch.float16),
        "empty_1d": torch.empty(0, dtype=torch.int64),
    }
    _write(edge_ckpt, tensors)
    manifest = CheckpointManifest.open(edge_ckpt)
    assert manifest.metadata() is None

    scalar_entry = manifest["scalar"]
    assert isinstance(scalar_entry, FileTensor)
    assert scalar_entry.shape == ()
    assert scalar_entry.ndim == 0
    assert scalar_entry.numel == 1
    assert scalar_entry.nbytes == 8
    scalar_val = manifest.read_tensor("scalar", max_bytes=8)
    assert scalar_val.shape == () and scalar_val.item() == 3.5

    empty_entry = manifest["empty_2d"]
    assert isinstance(empty_entry, FileTensor)
    assert empty_entry.shape == (0, 5)
    assert empty_entry.nbytes == 0
    assert manifest.read_bytes("empty_2d", max_bytes=0) == b""
    empty_val = manifest.read_tensor("empty_2d", max_bytes=0)
    assert empty_val.shape == (0, 5) and empty_val.dtype == torch.float16

    # All supported safetensors dtypes round-trip identically.
    dtype_ckpt = tmp_path / "all_dtypes.safetensors"
    dtype_tensors: dict[str, torch.Tensor] = {}
    for tag, dtype in checkpoint_module._DTYPES.items():
        base = torch.arange(4, dtype=torch.float32)
        if dtype is torch.bool:
            dtype_tensors[tag] = base.bool()
        elif dtype is torch.float8_e8m0fnu:
            dtype_tensors[tag] = torch.arange(4, dtype=torch.uint8).view(dtype)
        else:
            dtype_tensors[tag] = base.to(dtype)
    _write(dtype_ckpt, dtype_tensors)
    dtype_manifest = CheckpointManifest.open(dtype_ckpt)
    for tag, expected in dtype_tensors.items():
        actual = dtype_manifest.read_tensor(tag, max_bytes=expected.nbytes)
        assert actual.dtype == expected.dtype
        assert _raw_bytes(actual) == _raw_bytes(expected)


def test_manifest_read_bytes_and_read_tensor_enforce_max_bytes_upfront(
    sample, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, tensors = sample
    manifest = CheckpointManifest.open(path)
    weight = tensors["block.0.weight"]
    assert weight.nbytes == 96

    # max_bytes is required and must be a non-negative int.
    with pytest.raises(TypeError):
        manifest.read_bytes("block.0.weight")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        manifest.read_tensor("block.0.weight")  # type: ignore[call-arg]
    for bad in (-1, True, None):
        with pytest.raises(ValueError, match="max_bytes"):
            manifest.read_bytes("block.0.weight", max_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_bytes"):
            manifest.read_tensor("block.0.weight", max_bytes=bad)  # type: ignore[arg-type]

    # Over-cap calls fail BEFORE any disk read or allocation.
    def fail_io(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("buffered I/O must not be invoked when max_bytes is exceeded")

    with monkeypatch.context() as patch:
        patch.setattr(file_tensor_module, "open_verified_file_ref", fail_io)
        patch.setattr(file_tensor_module, "_read_opened_exact", fail_io)
        with pytest.raises(ValueError, match="exceeding max_bytes=95"):
            manifest.read_bytes("block.0.weight", max_bytes=95)
        with pytest.raises(ValueError, match="exceeding max_bytes=0"):
            manifest.read_tensor("block.0.weight", max_bytes=0)

    # Zero stateful manifest-wide counter: repeated bounded reads keep succeeding.
    for _ in range(4):
        assert len(manifest.read_bytes("block.0.weight", max_bytes=96)) == 96
        torch.testing.assert_close(manifest.read_tensor("block.0.weight", max_bytes=96), weight)


def test_manifest_single_safetensors_allows_immediate_os_replace_and_detects_replacement(
    tmp_path: Path,
) -> None:
    def make_pair(stem: str) -> tuple[Path, Path]:
        orig = tmp_path / f"{stem}.safetensors"
        repl = tmp_path / f"{stem}_replacement.safetensors"
        _write(orig, {"w": torch.arange(16, dtype=torch.float32)})
        # Equal-size replacement with distinct contents.
        _write(repl, {"w": torch.arange(16, dtype=torch.float32) + 100.0})
        assert orig.stat().st_size == repl.stat().st_size
        return orig, repl

    # 1. Replace immediately after open().
    orig1, repl1 = make_pair("after_open")
    m1 = CheckpointManifest.open(orig1)
    repl1.replace(orig1)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m1.read_bytes("w", max_bytes=64)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m1.read_tensor("w", max_bytes=64)

    # 2. Replace immediately after read_bytes().
    orig2, repl2 = make_pair("after_read_bytes")
    m2 = CheckpointManifest.open(orig2)
    assert len(m2.read_bytes("w", max_bytes=64)) == 64
    repl2.replace(orig2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m2.read_bytes("w", max_bytes=64)

    # 3. Replace immediately after read_tensor().
    orig3, repl3 = make_pair("after_read_tensor")
    m3 = CheckpointManifest.open(orig3)
    torch.testing.assert_close(m3.read_tensor("w", max_bytes=64), torch.arange(16, dtype=torch.float32))
    repl3.replace(orig3)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m3.read_tensor("w", max_bytes=64)


@pytest.mark.parametrize(("header", "data", "message"), _BAD_HEADERS)
def test_manifest_rejects_malformed_safetensors_headers(tmp_path: Path, header, data, message) -> None:
    path = tmp_path / "bad.safetensors"
    _write_raw(path, header, data)
    with pytest.raises(CheckpointError, match=message):
        CheckpointManifest.open(path)


def test_manifest_sharded_index_authoritative_weight_map_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    sub = tmp_path / "shards"
    sub.mkdir()
    shard2 = sub / "model-00002-of-00002.safetensors"
    unreferenced = tmp_path / "ignored-extra.safetensors"
    unreferenced.write_bytes(b"not even a valid safetensors file")

    w1 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    w2 = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    scalar = torch.tensor(7.0, dtype=torch.float64)
    empty = torch.empty(0, 4, dtype=torch.float16)

    # shard1 also contains an unindexed tensor AND an unindexed duplicate of "b" with different shape/values.
    _write(
        shard1,
        {
            "a": w1,
            "b": torch.zeros(9, dtype=torch.float32),
            "unindexed_only_1": torch.ones(2, dtype=torch.float32),
            "scalar": scalar,
        },
        {"format": "pt", "shard": "1"},
    )
    _write(
        shard2,
        {
            "b": w2,
            "empty": empty,
            "unindexed_only_2": torch.ones(3, dtype=torch.int8),
        },
        {"format": "pt", "shard": "2"},
    )

    index_path = tmp_path / "model.safetensors.index.json"
    # Use both "model-00001-of-00002.safetensors" and "./model-00001-of-00002.safetensors"
    # to verify each unique physical shard is still opened strictly once sequentially.
    _write_index(
        index_path,
        {
            "a": "model-00001-of-00002.safetensors",
            "scalar": "./model-00001-of-00002.safetensors",
            "b": "shards/model-00002-of-00002.safetensors",
            "empty": "shards/model-00002-of-00002.safetensors",
        },
        extra={"metadata": {"total_size": w1.nbytes + w2.nbytes + scalar.nbytes}},
    )

    open_counts: dict[Path, int] = {}
    orig_read = checkpoint_module._read_safetensors_file

    def tracked_read(path: Path, *, missing_error: str | None = None):
        open_counts[path] = open_counts.get(path, 0) + 1
        return orig_read(path, missing_error=missing_error)

    monkeypatch.setattr(checkpoint_module, "_read_safetensors_file", tracked_read)

    manifest = CheckpointManifest.open(index_path)
    assert open_counts == {shard1.resolve(): 1, shard2.resolve(): 1}
    assert list(manifest) == ["a", "b", "empty", "scalar"]
    assert "unindexed_only_1" not in manifest
    assert "unindexed_only_2" not in manifest

    # "b" comes strictly from shard2 despite existing as an unindexed duplicate in shard1.
    assert manifest["a"].file_ref.path == shard1.resolve()
    assert manifest["scalar"].file_ref.path == shard1.resolve()
    assert manifest["b"].file_ref.path == shard2.resolve()
    assert manifest["empty"].file_ref.path == shard2.resolve()
    torch.testing.assert_close(manifest.read_tensor("a", max_bytes=w1.nbytes), w1)
    torch.testing.assert_close(manifest.read_tensor("b", max_bytes=w2.nbytes), w2)
    assert manifest.read_tensor("scalar", max_bytes=8).item() == 7.0
    assert manifest.read_tensor("empty", max_bytes=0).shape == (0, 4)

    # Shards have differing __metadata__, so shard_metadata() records each while metadata() returns None.
    assert manifest.metadata() is None
    assert manifest.shard_metadata() == {
        shard1.resolve(): {"format": "pt", "shard": "1"},
        shard2.resolve(): {"format": "pt", "shard": "2"},
    }

    # Immediate os.replace on shard1 succeeds; shard2 remains readable while shard1 fails verification.
    repl1 = tmp_path / "repl1.safetensors"
    _write(repl1, {"a": w1 + 5.0, "scalar": scalar + 1.0}, {"format": "pt"})
    repl1.replace(shard1)
    torch.testing.assert_close(manifest.read_tensor("b", max_bytes=w2.nbytes), w2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        manifest.read_tensor("a", max_bytes=w1.nbytes)


def test_manifest_sharded_metadata_consistency_cases(tmp_path: Path) -> None:
    s1 = tmp_path / "s1.safetensors"
    s2 = tmp_path / "s2.safetensors"
    idx = tmp_path / "model.safetensors.index.json"
    _write_index(idx, {"a": "s1.safetensors", "b": "s2.safetensors"})

    # 1. Identical non-None metadata across all shards -> metadata() returns it.
    _write(s1, {"a": torch.ones(2)}, {"format": "pt"})
    _write(s2, {"b": torch.zeros(2)}, {"format": "pt"})
    m_same = CheckpointManifest.open(idx)
    assert m_same.metadata() == {"format": "pt"}
    assert m_same.shard_metadata() == {s1.resolve(): {"format": "pt"}, s2.resolve(): {"format": "pt"}}

    # 2. One shard has metadata, another has None -> metadata() returns None.
    _write(s2, {"b": torch.zeros(2)}, None)
    m_mixed = CheckpointManifest.open(idx)
    assert m_mixed.metadata() is None
    assert m_mixed.shard_metadata() == {s1.resolve(): {"format": "pt"}, s2.resolve(): None}

    # 3. All shards have None -> metadata() returns None.
    _write(s1, {"a": torch.ones(2)}, None)
    m_none = CheckpointManifest.open(idx)
    assert m_none.metadata() is None
    assert m_none.shard_metadata() == {s1.resolve(): None, s2.resolve(): None}


def test_manifest_sharded_rejects_key_missing_from_assigned_shard_even_if_in_another(tmp_path: Path) -> None:
    shard1 = tmp_path / "shard1.safetensors"
    shard2 = tmp_path / "shard2.safetensors"
    _write(shard1, {"a": torch.ones(2), "b": torch.ones(2)})
    _write(shard2, {"a": torch.ones(2)})
    idx = tmp_path / "model.safetensors.index.json"
    _write_index(idx, {"a": "shard1.safetensors", "b": "shard2.safetensors"})

    with pytest.raises(CheckpointError, match="tensor 'b' assigned to shard 'shard2.safetensors' is missing"):
        CheckpointManifest.open(idx)


@pytest.mark.parametrize(
    ("raw_bytes", "match"),
    [
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe{}", "not valid JSON"),
        (b"\xef\xbb\xbf{\"weight_map\": {\"a\": \"s.safetensors\"}}", "not valid JSON"),
        (b'{"weight_map": {"a": "s.safetensors", "a": "s.safetensors"}}', "duplicate header key 'a'"),
        (b'{"weight_map": {"a": "s.safetensors"}, "weight_map": {"b": "s.safetensors"}}', "duplicate header key"),
        (b'{"weight_map": {"a": "s.safetensors"}, "x": NaN}', "NaN is not valid JSON"),
        (b"[]", "JSON object"),
        (b"{}", "non-empty 'weight_map'"),
        (b'{"weight_map": []}', "non-empty 'weight_map'"),
        (b'{"weight_map": {}}', "non-empty 'weight_map'"),
        (b'{"weight_map": {"a": 123}}', "non-empty shard path string"),
        (b'{"weight_map": {"a": ""}}', "non-empty shard path string"),
    ],
)
def test_manifest_sharded_rejects_malformed_index_json(tmp_path: Path, raw_bytes: bytes, match: str) -> None:
    idx = tmp_path / "bad.safetensors.index.json"
    idx.write_bytes(raw_bytes)
    with pytest.raises(CheckpointError, match=match):
        CheckpointManifest.open(idx)


def test_manifest_sharded_rejects_path_traversal_absolute_and_bad_targets(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.safetensors"
    _write(outside, {"a": torch.ones(2)})

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sub_dir = model_dir / "sub"
    sub_dir.mkdir()
    inside = model_dir / "inside.safetensors"
    _write(inside, {"a": torch.ones(2)})
    idx = model_dir / "model.safetensors.index.json"

    for bad_path in (
        "../outside.safetensors",
        "sub/../../outside.safetensors",
        "sub/../inside.safetensors",
        "..\\outside.safetensors",
        str(inside.resolve()),
        str(outside.resolve()),
        "/etc/passwd",
        "C:\\outside.safetensors",
        "\\outside.safetensors",
        ".",
        "./",
        "inside.safetensors\x00.txt",
    ):
        _write_index(idx, {"a": bad_path})
        with pytest.raises(CheckpointError):
            CheckpointManifest.open(idx)

    # Missing shard file inside model_dir.
    _write_index(idx, {"a": "missing.safetensors"})
    with pytest.raises(CheckpointError, match="does not exist"):
        CheckpointManifest.open(idx)

    # Subdirectory referenced as a shard.
    _write_index(idx, {"a": "sub"})
    with pytest.raises(CheckpointError, match="does not exist"):
        CheckpointManifest.open(idx)

    if sys.platform != "win32":
        # Broken shard symlink -> CheckpointError.
        broken_link = model_dir / "broken.safetensors"
        broken_link.symlink_to(tmp_path / "nonexistent_blob")
        _write_index(idx, {"a": "broken.safetensors"})
        with pytest.raises(CheckpointError, match="does not exist"):
            CheckpointManifest.open(idx)

        # Symlink to a directory -> CheckpointError.
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        dir_link = model_dir / "dir_link.safetensors"
        dir_link.symlink_to(outside_dir)
        _write_index(idx, {"a": "dir_link.safetensors"})
        with pytest.raises(CheckpointError, match="does not exist"):
            CheckpointManifest.open(idx)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlink layout")
def test_manifest_sharded_supports_hf_hub_snapshot_symlink_layout(tmp_path: Path) -> None:
    blobs = tmp_path / "cache" / "blobs"
    snapshot = tmp_path / "cache" / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)

    blob_s1 = blobs / "1111aaaa"
    blob_s2 = blobs / "2222bbbb"
    blob_idx = blobs / "3333cccc"

    w1 = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    w2 = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
    _write(blob_s1, {"a": w1}, {"format": "pt", "shard": "1"})
    _write(blob_s2, {"b": w2}, {"format": "pt", "shard": "2"})
    _write_index(
        blob_idx,
        {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        },
    )

    snapshot_idx = snapshot / "model.safetensors.index.json"
    snapshot_s1 = snapshot / "model-00001-of-00002.safetensors"
    snapshot_s2 = snapshot / "model-00002-of-00002.safetensors"
    snapshot_idx.symlink_to(Path("../../blobs/3333cccc"))
    snapshot_s1.symlink_to(Path("../../blobs/1111aaaa"))
    snapshot_s2.symlink_to(Path("../../blobs/2222bbbb"))

    manifest = CheckpointManifest.open(snapshot_idx)
    assert list(manifest) == ["a", "b"]
    assert manifest["a"].file_ref.path == blob_s1.resolve()
    assert manifest["b"].file_ref.path == blob_s2.resolve()
    torch.testing.assert_close(manifest.read_tensor("a", max_bytes=w1.nbytes), w1)
    torch.testing.assert_close(manifest.read_tensor("b", max_bytes=w2.nbytes), w2)
    assert manifest.read_bytes("a", max_bytes=w1.nbytes) == _raw_bytes(w1)
    assert manifest.metadata() is None
    assert manifest.shard_metadata() == {
        blob_s1.resolve(): {"format": "pt", "shard": "1"},
        blob_s2.resolve(): {"format": "pt", "shard": "2"},
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mkfifo required")
def test_manifest_rejects_posix_fifo_without_blocking(tmp_path: Path) -> None:
    fifo_ckpt = tmp_path / "model.safetensors"
    fifo_idx = tmp_path / "model.safetensors.index.json"
    fifo_gguf = tmp_path / "model.gguf"
    os.mkfifo(fifo_ckpt)
    os.mkfifo(fifo_idx)
    os.mkfifo(fifo_gguf)

    for p in (fifo_ckpt, fifo_idx, fifo_gguf):
        with pytest.raises(CheckpointError, match="not a regular file"):
            CheckpointManifest.open(p)

    # Sharded index with a shard (and symlinked shard) pointing to a FIFO rejects immediately.
    shard_fifo = tmp_path / "shard_fifo.safetensors"
    os.mkfifo(shard_fifo)
    shard_link = tmp_path / "linked_fifo.safetensors"
    shard_link.symlink_to(shard_fifo)
    idx = tmp_path / "sharded.index.json"
    _write_index(idx, {"w": "shard_fifo.safetensors"})
    with pytest.raises(CheckpointError, match="not a regular file"):
        CheckpointManifest.open(idx)
    _write_index(idx, {"w": "linked_fifo.safetensors"})
    with pytest.raises(CheckpointError, match="not a regular file"):
        CheckpointManifest.open(idx)
