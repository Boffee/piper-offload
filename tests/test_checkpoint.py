"""Handle-free checkpoint state dicts covering header validation, safetensors/sharded indices, and reads."""

import ctypes
import json
import os
import struct
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch

import piper_offload
import piper_offload.checkpoint as checkpoint_module
import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    CheckpointError,
    LazyStateDict,
    FileRef,
    FileBackedTensor,
    QuantizedCheckpointTensor,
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


def test_matches_safetensors_reader(sample) -> None:
    safetensors = pytest.importorskip("safetensors")
    path, tensors = sample
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as reference:
        state_dict = LazyStateDict.open(path)
        assert list(state_dict.keys()) == list(reference.keys())
        assert state_dict.metadata() == reference.metadata()
        for name in tensors:
            entry = state_dict[name]
            assert isinstance(entry, FileBackedTensor)
            torch.testing.assert_close(entry.read_cpu(max_bytes=None), reference.get_tensor(name))
            assert _TAGS[entry.dtype] == reference.get_slice(name).get_dtype()
            assert list(entry.shape) == reference.get_slice(name).get_shape()


def test_no_metadata_reads_as_none(tmp_path: Path) -> None:
    path = tmp_path / "bare.safetensors"
    _write(path, {"w": torch.ones(2)})
    assert LazyStateDict.open(path).metadata() is None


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
        LazyStateDict.open(path)


def test_duplicate_keys_truncation_and_bad_length_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.safetensors"
    entry = b'"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}'
    encoded = b"{" + entry + b", " + entry + b"}"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0" * 4)
    with pytest.raises(CheckpointError, match="duplicate header key 'w'"):
        LazyStateDict.open(path)
    path.write_bytes(b"\0\0\0")
    with pytest.raises(CheckpointError, match="shorter than its 8-byte header length"):
        LazyStateDict.open(path)
    path.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(CheckpointError, match="exceeds the file"):
        LazyStateDict.open(path)
    path.write_bytes(struct.pack("<Q", 2) + b"{]")
    with pytest.raises(CheckpointError, match="not valid JSON"):
        LazyStateDict.open(path)


def test_empty_tensor_at_a_shared_offset_is_valid_in_either_header_order(tmp_path: Path) -> None:
    for order in (("w", "e"), ("e", "w")):
        entries = {
            "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "e": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        }
        path = tmp_path / f"{'-'.join(order)}.safetensors"
        _write_raw(path, {name: entries[name] for name in order}, b"\0" * 8)
        state_dict = LazyStateDict.open(path)
        assert state_dict["e"].shape == (0,)
        assert state_dict["w"].shape == (2,)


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
            LazyStateDict.open(path)
    assert checkpoint_module._HEADER_LIMIT == 100_000_000


def test_scalars_and_empty_tensors(tmp_path: Path) -> None:
    path = tmp_path / "edge.safetensors"
    tensors = {"scalar": torch.tensor(3.0, dtype=torch.float64), "empty": torch.empty(0, dtype=torch.int64)}
    _write(path, tensors)
    state_dict = LazyStateDict.open(path)
    scalar = state_dict["scalar"]
    assert isinstance(scalar, FileBackedTensor)
    assert scalar.shape == () and scalar.nbytes == 8 and scalar.read_cpu(max_bytes=8).item() == 3.0
    empty = state_dict["empty"]
    assert isinstance(empty, FileBackedTensor)
    assert empty.shape == (0,) and empty.dtype == torch.int64 and empty.nbytes == 0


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
    state_dict = LazyStateDict.open(path)
    for tag, expected in tensors.items():
        actual = state_dict[tag].read_cpu(max_bytes=expected.nbytes)
        assert actual.dtype == expected.dtype
        assert _raw_bytes(actual) == _raw_bytes(expected)


# ---------------------------------------------------------------------------
# LazyStateDict (handle-free state dict)
# ---------------------------------------------------------------------------


def _write_index(path: Path, weight_map: dict[str, str], *, extra: dict[str, object] | None = None) -> None:
    payload: dict[str, object] = {"weight_map": weight_map}
    if extra is not None:
        payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_public_exports_include_state_dict_and_exclude_legacy_mmap_symbols() -> None:
    top_all = set(piper_offload.__all__)
    assert {
        "CheckpointError",
        "LazyStateDict",
        "StateDictValue",
        "FileRef",
        "FileBackedTensor",
        "QuantizedCheckpointTensor",
    } <= top_all
    for removed in (
        "MappedCheckpoint",
        "FileSlice",
        "file_slice",
        "GgufEntry",
        "GgufParameter",
        "TrellisEntry",
        "TrellisParameter",
    ):
        assert removed not in top_all
        assert not hasattr(piper_offload, removed)
    assert "FileSlice" not in checkpoint_module.__all__
    assert "MappedCheckpoint" not in checkpoint_module.__all__
    assert "TensorSlice" not in checkpoint_module.__all__
    assert "file_slice" not in checkpoint_module.__all__
    assert "GgufEntry" not in checkpoint_module.__all__
    assert "TrellisEntry" not in checkpoint_module.__all__
    assert piper_offload.LazyStateDict is LazyStateDict
    assert piper_offload.FileRef is FileRef
    assert piper_offload.FileBackedTensor is FileBackedTensor
    assert piper_offload.QuantizedCheckpointTensor is QuantizedCheckpointTensor


def test_state_dict_single_safetensors_mapping_metadata_and_reads(sample) -> None:
    path, tensors = sample
    with LazyStateDict.open(str(path)) as state_dict:
        assert isinstance(state_dict, Mapping)
        assert state_dict.path == path
        assert len(state_dict) == len(tensors)
        assert list(state_dict) == sorted(tensors)
        assert list(state_dict.keys()) == sorted(tensors)
        assert "block.0.weight" in state_dict
        assert "missing" not in state_dict
        assert state_dict.get("missing") is None

        meta = state_dict.metadata()
        assert meta == {"format": "pt", "note": "hand-written"}
        assert meta is not None
        meta["format"] = "mutated"
        assert state_dict.metadata() == {"format": "pt", "note": "hand-written"}

        shard_meta = state_dict.shard_metadata()
        assert list(shard_meta) == [path.resolve()]
        assert shard_meta[path.resolve()] == {"format": "pt", "note": "hand-written"}
        assert shard_meta[path.resolve()] is not None
        shard_meta[path.resolve()]["note"] = "mutated"  # type: ignore[index]
        assert state_dict.shard_metadata()[path.resolve()] == {"format": "pt", "note": "hand-written"}

        refs: set[FileRef] = set()
        for name, expected in tensors.items():
            entry = state_dict[name]
            assert isinstance(entry, FileBackedTensor)
            assert entry.dtype == expected.dtype
            assert entry.shape == expected.shape
            assert entry.nbytes == expected.numel() * expected.element_size()
            assert entry.file_ref.path in state_dict.shard_metadata()
            refs.add(entry.file_ref)

            raw = entry.read_bytes(max_bytes=entry.nbytes)
            assert raw == _raw_bytes(expected)
            actual = entry.read_cpu(max_bytes=entry.nbytes)
            assert isinstance(actual, torch.Tensor)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            torch.testing.assert_close(actual, expected)

        assert len(refs) == 1
        assert not hasattr(state_dict, "read_tensor")
        assert not hasattr(state_dict, "read_bytes")
        with pytest.raises(KeyError, match="no tensor 'missing'"):
            _ = state_dict["missing"]

    # close() / __exit__ are no-ops because no handle is retained.
    state_dict.close()
    torch.testing.assert_close(
        state_dict["block.0.weight"].read_cpu(max_bytes=tensors["block.0.weight"].nbytes),
        tensors["block.0.weight"],
    )


def test_state_dict_single_safetensors_scalars_empty_and_all_dtypes(tmp_path: Path) -> None:
    empty_ckpt = tmp_path / "empty_file.safetensors"
    _write_raw(empty_ckpt, {}, b"")
    empty_state_dict = LazyStateDict.open(empty_ckpt)
    assert len(empty_state_dict) == 0
    assert list(empty_state_dict) == []
    assert empty_state_dict.metadata() is None
    assert empty_state_dict.shard_metadata() == {empty_ckpt.resolve(): None}

    edge_ckpt = tmp_path / "edge.safetensors"
    tensors = {
        "scalar": torch.tensor(3.5, dtype=torch.float64),
        "empty_2d": torch.empty(0, 5, dtype=torch.float16),
        "empty_1d": torch.empty(0, dtype=torch.int64),
    }
    _write(edge_ckpt, tensors)
    state_dict = LazyStateDict.open(edge_ckpt)
    assert state_dict.metadata() is None

    scalar_entry = state_dict["scalar"]
    assert isinstance(scalar_entry, FileBackedTensor)
    assert scalar_entry.shape == ()
    assert scalar_entry.ndim == 0
    assert scalar_entry.numel() == 1
    assert scalar_entry.nbytes == 8
    scalar_val = scalar_entry.read_cpu(max_bytes=8)
    assert scalar_val.shape == () and scalar_val.item() == 3.5

    empty_entry = state_dict["empty_2d"]
    assert isinstance(empty_entry, FileBackedTensor)
    assert empty_entry.shape == (0, 5)
    assert empty_entry.nbytes == 0
    assert empty_entry.read_bytes(max_bytes=0) == b""
    empty_val = empty_entry.read_cpu(max_bytes=0)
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
    dtype_state_dict = LazyStateDict.open(dtype_ckpt)
    for tag, expected in dtype_tensors.items():
        actual = dtype_state_dict[tag].read_cpu(max_bytes=expected.nbytes)
        assert actual.dtype == expected.dtype
        assert _raw_bytes(actual) == _raw_bytes(expected)


def test_descriptor_read_bytes_and_read_cpu_enforce_max_bytes_upfront(
    sample, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, tensors = sample
    state_dict = LazyStateDict.open(path)
    entry = state_dict["block.0.weight"]
    assert isinstance(entry, FileBackedTensor)
    weight = tensors["block.0.weight"]
    assert weight.nbytes == 96

    # max_bytes is required keyword-only on both read_bytes and read_cpu.
    with pytest.raises(TypeError):
        entry.read_bytes()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        entry.read_cpu()  # type: ignore[call-arg]
    for bad in (-1, True):
        with pytest.raises(ValueError, match="max_bytes"):
            entry.read_bytes(max_bytes=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_bytes"):
            entry.read_cpu(max_bytes=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_bytes"):
        entry.read_bytes(max_bytes=None)  # type: ignore[arg-type]

    # Over-cap calls fail BEFORE any disk read or allocation.
    def fail_io(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("buffered I/O must not be invoked when max_bytes is exceeded")

    with monkeypatch.context() as patch:
        patch.setattr(file_tensor_module, "open_verified_file_ref", fail_io)
        patch.setattr(file_tensor_module, "_read_opened_exact", fail_io)
        with pytest.raises(ValueError, match="exceeding max_bytes=95"):
            entry.read_bytes(max_bytes=95)
        with pytest.raises(ValueError, match="exceeding max_bytes=0"):
            entry.read_cpu(max_bytes=0)

    # Zero stateful state-dict-wide counter: repeated bounded reads and explicit unbounded reads succeed.
    for _ in range(4):
        assert len(entry.read_bytes(max_bytes=96)) == 96
        torch.testing.assert_close(entry.read_cpu(max_bytes=96), weight)
    torch.testing.assert_close(entry.read_cpu(max_bytes=None), weight)


def test_state_dict_single_safetensors_allows_immediate_os_replace_and_detects_replacement(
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
    m1 = LazyStateDict.open(orig1)
    w1_entry = m1["w"]
    assert isinstance(w1_entry, FileBackedTensor)
    repl1.replace(orig1)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w1_entry.read_bytes(max_bytes=64)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w1_entry.read_cpu(max_bytes=64)

    # 2. Replace immediately after read_bytes().
    orig2, repl2 = make_pair("after_read_bytes")
    m2 = LazyStateDict.open(orig2)
    w2_entry = m2["w"]
    assert isinstance(w2_entry, FileBackedTensor)
    assert len(w2_entry.read_bytes(max_bytes=64)) == 64
    repl2.replace(orig2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w2_entry.read_bytes(max_bytes=64)

    # 3. Replace immediately after read_cpu().
    orig3, repl3 = make_pair("after_read_cpu")
    m3 = LazyStateDict.open(orig3)
    w3_entry = m3["w"]
    assert isinstance(w3_entry, FileBackedTensor)
    torch.testing.assert_close(w3_entry.read_cpu(max_bytes=64), torch.arange(16, dtype=torch.float32))
    repl3.replace(orig3)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w3_entry.read_cpu(max_bytes=64)


@pytest.mark.parametrize(("header", "data", "message"), _BAD_HEADERS)
def test_state_dict_rejects_malformed_safetensors_headers(tmp_path: Path, header, data, message) -> None:
    path = tmp_path / "bad.safetensors"
    _write_raw(path, header, data)
    with pytest.raises(CheckpointError, match=message):
        LazyStateDict.open(path)


def test_state_dict_sharded_index_authoritative_weight_map_and_metadata(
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

    def tracked_read(path: Path, **kwargs):
        open_counts[path] = open_counts.get(path, 0) + 1
        return orig_read(path, **kwargs)

    monkeypatch.setattr(checkpoint_module, "_read_safetensors_file", tracked_read)

    state_dict = LazyStateDict.open(index_path)
    assert open_counts == {shard1.resolve(): 1, shard2.resolve(): 1}
    assert list(state_dict) == ["a", "b", "empty", "scalar"]
    assert "unindexed_only_1" not in state_dict
    assert "unindexed_only_2" not in state_dict

    # "b" comes strictly from shard2 despite existing as an unindexed duplicate in shard1.
    assert state_dict["a"].file_ref.path == shard1.resolve()
    assert state_dict["scalar"].file_ref.path == shard1.resolve()
    assert state_dict["b"].file_ref.path == shard2.resolve()
    assert state_dict["empty"].file_ref.path == shard2.resolve()
    torch.testing.assert_close(state_dict["a"].read_cpu(max_bytes=w1.nbytes), w1)
    torch.testing.assert_close(state_dict["b"].read_cpu(max_bytes=w2.nbytes), w2)
    assert state_dict["scalar"].read_cpu(max_bytes=8).item() == 7.0
    assert state_dict["empty"].read_cpu(max_bytes=0).shape == (0, 4)

    # Shards have differing __metadata__, so shard_metadata() records each while metadata() returns None.
    assert state_dict.metadata() is None
    assert state_dict.shard_metadata() == {
        shard1.resolve(): {"format": "pt", "shard": "1"},
        shard2.resolve(): {"format": "pt", "shard": "2"},
    }

    # Immediate os.replace on shard1 succeeds; shard2 remains readable while shard1 fails verification.
    repl1 = tmp_path / "repl1.safetensors"
    _write(repl1, {"a": w1 + 5.0, "scalar": scalar + 1.0}, {"format": "pt"})
    repl1.replace(shard1)
    torch.testing.assert_close(state_dict["b"].read_cpu(max_bytes=w2.nbytes), w2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        state_dict["a"].read_cpu(max_bytes=w1.nbytes)


def test_state_dict_sharded_metadata_consistency_cases(tmp_path: Path) -> None:
    s1 = tmp_path / "s1.safetensors"
    s2 = tmp_path / "s2.safetensors"
    idx = tmp_path / "model.safetensors.index.json"
    _write_index(idx, {"a": "s1.safetensors", "b": "s2.safetensors"})

    # 1. Identical non-None metadata across all shards -> metadata() returns it.
    _write(s1, {"a": torch.ones(2)}, {"format": "pt"})
    _write(s2, {"b": torch.zeros(2)}, {"format": "pt"})
    m_same = LazyStateDict.open(idx)
    assert m_same.metadata() == {"format": "pt"}
    assert m_same.shard_metadata() == {s1.resolve(): {"format": "pt"}, s2.resolve(): {"format": "pt"}}

    # 2. One shard has metadata, another has None -> metadata() returns None.
    _write(s2, {"b": torch.zeros(2)}, None)
    m_mixed = LazyStateDict.open(idx)
    assert m_mixed.metadata() is None
    assert m_mixed.shard_metadata() == {s1.resolve(): {"format": "pt"}, s2.resolve(): None}

    # 3. All shards have None -> metadata() returns None.
    _write(s1, {"a": torch.ones(2)}, None)
    m_none = LazyStateDict.open(idx)
    assert m_none.metadata() is None
    assert m_none.shard_metadata() == {s1.resolve(): None, s2.resolve(): None}


def test_state_dict_sharded_rejects_key_missing_from_assigned_shard_even_if_in_another(tmp_path: Path) -> None:
    shard1 = tmp_path / "shard1.safetensors"
    shard2 = tmp_path / "shard2.safetensors"
    _write(shard1, {"a": torch.ones(2), "b": torch.ones(2)})
    _write(shard2, {"a": torch.ones(2)})
    idx = tmp_path / "model.safetensors.index.json"
    _write_index(idx, {"a": "shard1.safetensors", "b": "shard2.safetensors"})

    with pytest.raises(CheckpointError, match="tensor 'b' assigned to shard 'shard2.safetensors' is missing"):
        LazyStateDict.open(idx)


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
def test_state_dict_sharded_rejects_malformed_index_json(tmp_path: Path, raw_bytes: bytes, match: str) -> None:
    idx = tmp_path / "bad.safetensors.index.json"
    idx.write_bytes(raw_bytes)
    with pytest.raises(CheckpointError, match=match):
        LazyStateDict.open(idx)


def test_state_dict_sharded_rejects_path_traversal_absolute_and_bad_targets(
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
            LazyStateDict.open(idx)

    # Missing shard file inside model_dir.
    _write_index(idx, {"a": "missing.safetensors"})
    with pytest.raises(CheckpointError, match="does not exist"):
        LazyStateDict.open(idx)

    # Subdirectory referenced as a shard (non-.safetensors rejected upfront; .safetensors dir fails open).
    _write_index(idx, {"a": "sub"})
    with pytest.raises(CheckpointError, match=r"\.safetensors"):
        LazyStateDict.open(idx)
    (model_dir / "sub.safetensors").mkdir()
    _write_index(idx, {"a": "sub.safetensors"})
    with pytest.raises(CheckpointError, match="does not exist"):
        LazyStateDict.open(idx)

    if sys.platform != "win32":
        # Broken shard symlink -> CheckpointError.
        broken_link = model_dir / "broken.safetensors"
        broken_link.symlink_to(tmp_path / "nonexistent_blob")
        _write_index(idx, {"a": "broken.safetensors"})
        with pytest.raises(CheckpointError, match="does not exist"):
            LazyStateDict.open(idx)

        # Symlink to a directory -> CheckpointError.
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        dir_link = model_dir / "dir_link.safetensors"
        dir_link.symlink_to(outside_dir)
        _write_index(idx, {"a": "dir_link.safetensors"})
        with pytest.raises(CheckpointError, match="does not exist"):
            LazyStateDict.open(idx)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlink layout")
def test_state_dict_sharded_supports_hf_hub_snapshot_symlink_layout(tmp_path: Path) -> None:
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

    state_dict = LazyStateDict.open(snapshot_idx)
    assert list(state_dict) == ["a", "b"]
    assert state_dict["a"].file_ref.path == blob_s1.resolve()
    assert state_dict["b"].file_ref.path == blob_s2.resolve()
    a_entry = state_dict["a"]
    assert isinstance(a_entry, FileBackedTensor)
    torch.testing.assert_close(a_entry.read_cpu(max_bytes=w1.nbytes), w1)
    torch.testing.assert_close(state_dict["b"].read_cpu(max_bytes=w2.nbytes), w2)
    assert a_entry.read_bytes(max_bytes=w1.nbytes) == _raw_bytes(w1)
    assert state_dict.metadata() is None
    assert state_dict.shard_metadata() == {
        blob_s1.resolve(): {"format": "pt", "shard": "1"},
        blob_s2.resolve(): {"format": "pt", "shard": "2"},
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mkfifo required")
def test_state_dict_rejects_posix_fifo_without_blocking(tmp_path: Path) -> None:
    fifo_ckpt = tmp_path / "model.safetensors"
    fifo_idx = tmp_path / "model.safetensors.index.json"
    fifo_gguf = tmp_path / "model.gguf"
    os.mkfifo(fifo_ckpt)
    os.mkfifo(fifo_idx)
    os.mkfifo(fifo_gguf)

    for p in (fifo_ckpt, fifo_idx, fifo_gguf):
        with pytest.raises(CheckpointError, match="not a regular file"):
            LazyStateDict.open(p)

    # Sharded index with a shard (and symlinked shard) pointing to a FIFO rejects immediately.
    shard_fifo = tmp_path / "shard_fifo.safetensors"
    os.mkfifo(shard_fifo)
    shard_link = tmp_path / "linked_fifo.safetensors"
    shard_link.symlink_to(shard_fifo)
    idx = tmp_path / "sharded.index.json"
    _write_index(idx, {"w": "shard_fifo.safetensors"})
    with pytest.raises(CheckpointError, match="not a regular file"):
        LazyStateDict.open(idx)
    _write_index(idx, {"w": "linked_fifo.safetensors"})
    with pytest.raises(CheckpointError, match="not a regular file"):
        LazyStateDict.open(idx)


def test_state_dict_rejects_deeply_nested_json_and_does_not_leak_header_bytes(tmp_path: Path) -> None:
    ckpt = tmp_path / "deep.safetensors"
    idx = tmp_path / "deep.safetensors.index.json"

    for payload in (
        b'{"w": ' + b"[" * 50_000 + b"]" * 50_000 + b"}",
        b'{"a":' * 70 + b"1" + b"}" * 70,
        b'{"w": ' + b"[" * 70 + b"]" * 70 + b"}",
        b"{" * 200,
        b'{"w": "' + b"a" * 50,
        b'{"w": "' + b'\\"' * 50_000 + b"\\",
        b'{"w": "' + b"a" * 50 + b'\\\n"}',
    ):
        ckpt.write_bytes(struct.pack("<Q", len(payload)) + payload)
        with pytest.raises(CheckpointError):
            LazyStateDict.open(ckpt)
        idx.write_bytes(payload)
        with pytest.raises(CheckpointError):
            LazyStateDict.open(idx)

    # Brackets inside JSON string literals must not trigger nesting limits.
    valid_ckpt = tmp_path / "quoted_brackets.safetensors"
    _write(valid_ckpt, {"w": torch.ones(2)}, {"note": "[" * 200 + '"{[\\"' + "]" * 200})
    loaded = LazyStateDict.open(valid_ckpt)
    assert loaded.metadata() == {"note": "[" * 200 + '"{[\\"' + "]" * 200}

    # Sharded index metadata at exact depth 64 succeeds; depth 65 is rejected.
    shard = tmp_path / "shard.safetensors"
    _write(shard, {"w": torch.ones(2)})
    depth_64 = (
        b'{"weight_map": {"w": "shard.safetensors"}, "metadata": '
        + b"[" * 63
        + b"1"
        + b"]" * 63
        + b"}"
    )
    depth_65 = (
        b'{"weight_map": {"w": "shard.safetensors"}, "metadata": '
        + b"[" * 64
        + b"1"
        + b"]" * 64
        + b"}"
    )
    idx.write_bytes(depth_64)
    assert list(LazyStateDict.open(idx)) == ["w"]
    idx.write_bytes(depth_65)
    with pytest.raises(CheckpointError, match="nesting depth"):
        LazyStateDict.open(idx)

    # Invalid safetensors header length must not echo the first 8 raw bytes in CheckpointError.
    secret = b"SECRET!!"
    leaked_int = str(struct.unpack("<Q", secret)[0])
    non_st = tmp_path / "not_safetensors.safetensors"
    non_st.write_bytes(secret + b"0" * 16)
    with pytest.raises(CheckpointError, match="exceeds the file") as exc_info:
        LazyStateDict.open(non_st)
    assert leaked_int not in str(exc_info.value)


def test_state_dict_sharded_rejects_non_safetensors_shard_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sub_dir = model_dir / "shards"
    sub_dir.mkdir()
    real_shard = sub_dir / "real.safetensors"
    _write(real_shard, {"a": torch.ones(2)})
    (model_dir / "escape.bin").write_bytes(b"SECRET!!" + b"0" * 16)
    idx = model_dir / "model.safetensors.index.json"

    opened: list[Path] = []
    orig_read = checkpoint_module._read_safetensors_file

    def tracked_read(path: Path, **kwargs):
        opened.append(path)
        return orig_read(path, **kwargs)

    monkeypatch.setattr(checkpoint_module, "_read_safetensors_file", tracked_read)

    for bad_name in (
        "escape.bin",
        "config.json",
        ".safetensors",
        "shards/.safetensors",
        "shards/real.safetensors/",
        "shards/real.safetensors\\",
        "shards/real.safetensors/.",
        "shards/real.safetensors\\.",
    ):
        _write_index(idx, {"a": bad_name})
        with pytest.raises(CheckpointError, match=r"\.safetensors|invalid shard path"):
            LazyStateDict.open(idx)
    assert opened == []

    with pytest.raises(TypeError, match="allow_external_symlinks"):
        LazyStateDict.open(real_shard, allow_external_symlinks="no")  # type: ignore[arg-type]


def test_state_dict_allow_external_symlinks_false_portable_paths(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    sub_dir = model_dir / "shards"
    sub_dir.mkdir(parents=True)
    single_st = model_dir / "single.safetensors"
    shard_st = sub_dir / "shard.safetensors"
    _write(single_st, {"a": torch.ones(2)})
    _write(shard_st, {"b": torch.ones(2)})
    idx = model_dir / "model.safetensors.index.json"
    _write_index(idx, {"b": "shards/shard.safetensors"})
    gguf_fixture = Path(__file__).with_name("fixtures") / "gguf" / "weights.gguf"
    gguf_copy = model_dir / "weights.gguf"
    gguf_copy.write_bytes(gguf_fixture.read_bytes())

    assert list(LazyStateDict.open(single_st, allow_external_symlinks=False)) == ["a"]
    assert list(LazyStateDict.open(idx, allow_external_symlinks=False)) == ["b"]
    assert "weight" in LazyStateDict.open(gguf_copy, allow_external_symlinks=False)

    with pytest.raises(FileNotFoundError):
        LazyStateDict.open(model_dir / "missing.safetensors", allow_external_symlinks=False)
    _write_index(idx, {"b": "missing_shard.safetensors"})
    with pytest.raises(CheckpointError, match="does not exist"):
        LazyStateDict.open(idx, allow_external_symlinks=False)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks required")
def test_state_dict_allow_external_symlinks_false_enforces_directory_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    sub_dir = model_dir / "shards"
    outside_dir = tmp_path / "outside"
    sub_dir.mkdir(parents=True)
    outside_dir.mkdir()

    real_shard = sub_dir / "real.safetensors"
    _write(real_shard, {"a": torch.ones(2)})
    outside_shard = outside_dir / "outside.safetensors"
    _write(outside_shard, {"a": torch.ones(2)})
    outside_gguf = outside_dir / "outside.gguf"
    outside_gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16)
    idx = model_dir / "model.safetensors.index.json"

    opened: list[Path] = []
    orig_read = checkpoint_module._read_safetensors_file

    def tracked_read(path: Path, **kwargs):
        opened.append(path)
        return orig_read(path, **kwargs)

    monkeypatch.setattr(checkpoint_module, "_read_safetensors_file", tracked_read)

    # Internal symlink inside model_dir is allowed with allow_external_symlinks=False.
    internal_link = model_dir / "internal.safetensors"
    internal_link.symlink_to(Path("shards/real.safetensors"))
    _write_index(idx, {"a": "internal.safetensors"})
    strict_sd = LazyStateDict.open(idx, allow_external_symlinks=False)
    assert list(strict_sd) == ["a"]
    assert strict_sd["a"].file_ref.path == real_shard.resolve()
    assert list(LazyStateDict.open(internal_link, allow_external_symlinks=False)) == ["a"]

    # Direct contained open rejects an unexpanded symlink with CheckpointError (symlink-swap defense).
    with pytest.raises(CheckpointError, match="allow_external_symlinks=False"):
        checkpoint_module._open_regular_file(internal_link, allowed_dir=model_dir.resolve())

    # External file/directory symlinks, broken external symlinks, and symlink loops fail before opening shards.
    opened.clear()
    ext_file_link = model_dir / "ext_file.safetensors"
    ext_file_link.symlink_to(outside_shard)
    (model_dir / "ext_sub").symlink_to(outside_dir)
    (model_dir / "broken_ext.safetensors").symlink_to(outside_dir / "missing.safetensors")
    loop_a = model_dir / "loop_a.safetensors"
    loop_b = model_dir / "loop_b.safetensors"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    for shard_name in (
        "ext_file.safetensors",
        "ext_sub/outside.safetensors",
        "broken_ext.safetensors",
        "loop_a.safetensors",
    ):
        _write_index(idx, {"a": shard_name})
        with pytest.raises(CheckpointError):
            LazyStateDict.open(idx, allow_external_symlinks=False)
    assert opened == []

    # Default allow_external_symlinks=True still permits external symlinked shards (e.g. HF Hub blobs).
    _write_index(idx, {"a": "ext_file.safetensors"})
    assert list(LazyStateDict.open(idx)) == ["a"]

    # Index, single safetensors, or GGUF symlinked outside its directory is rejected when False.
    outside_idx = outside_dir / "external.safetensors.index.json"
    _write_index(outside_idx, {"a": "internal.safetensors"})
    linked_idx = model_dir / "linked.safetensors.index.json"
    linked_idx.symlink_to(outside_idx)
    linked_gguf = model_dir / "linked.gguf"
    linked_gguf.symlink_to(outside_gguf)
    for external_entry in (linked_idx, ext_file_link, linked_gguf):
        with pytest.raises(CheckpointError):
            LazyStateDict.open(external_entry, allow_external_symlinks=False)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks required")
def test_state_dict_allow_external_symlinks_false_blocks_ancestor_dir_swap_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    sub_dir = model_dir / "sub"
    outside_dir = tmp_path / "outside"
    sub_dir.mkdir(parents=True)
    outside_dir.mkdir()

    # Valid internal index & shard inside model_dir/sub.
    _write(sub_dir / "shard.safetensors", {"a": torch.ones(2)})
    _write_index(sub_dir / "index.json", {"a": "sub/shard.safetensors"})
    linked_idx = model_dir / "model.safetensors.index.json"
    linked_idx.symlink_to(Path("sub/index.json"))
    linked_st = model_dir / "linked.safetensors"
    linked_st.symlink_to(Path("sub/shard.safetensors"))
    plain_idx = model_dir / "plain.safetensors.index.json"
    _write_index(plain_idx, {"a": "sub/shard.safetensors"})

    # External directory holds crafted index with duplicate key and invalid safetensors.
    (outside_dir / "index.json").write_bytes(
        b'{"weight_map": {"LEAKED_SECRET_KEY": "a.safetensors", "LEAKED_SECRET_KEY": "b.safetensors"}}'
    )
    (outside_dir / "shard.safetensors").write_bytes(b"{" + b"x" * 32)

    orig_resolve = checkpoint_module._resolve_contained_path
    backup = tmp_path / "sub_backup"

    def restore_sub() -> None:
        if sub_dir.is_symlink():
            sub_dir.unlink()
            backup.rename(sub_dir)

    def make_swapper(trigger: str):
        def swap_after_resolve(path: Path, allowed_dir: Path, *, label: str) -> Path:
            resolved = orig_resolve(path, allowed_dir, label=label)
            if trigger in label and sub_dir.exists() and not sub_dir.is_symlink():
                sub_dir.rename(backup)
                sub_dir.symlink_to(outside_dir)
            return resolved

        return swap_after_resolve

    for target_path, trigger in (
        (linked_idx, "sharded index"),
        (linked_st, "checkpoint"),
        (plain_idx, "shard path"),
    ):
        restore_sub()
        with monkeypatch.context() as patch:
            patch.setattr(checkpoint_module, "_resolve_contained_path", make_swapper(trigger))
            with pytest.raises(CheckpointError) as exc_info:
                LazyStateDict.open(target_path, allow_external_symlinks=False)
        assert "LEAKED_SECRET_KEY" not in str(exc_info.value)

    # Non-POSIX fallback post-open check also rejects an already-swapped ancestor directory.
    with pytest.raises(CheckpointError, match="resolves outside"):
        checkpoint_module._open_fallback_regular_file(
            sub_dir / "index.json",
            missing_error=None,
            not_regular_error=None,
            allowed_dir=model_dir.resolve(),
        )
