"""GGUF mapping, logical parameters, and their pin/activation integration."""

import builtins
import gc
import mmap
import os
import struct
import sys
import weakref
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch
from piper_kernels.gguf import GGUFQuantizationType
from torch import nn

import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    CheckpointError,
    CheckpointManifest,
    FileSlice,
    FileTensor,
    GgufEntry,
    GgufParameter,
    MappedCheckpoint,
    ModelOffloader,
    OffloadConfig,
    PinManager,
    file_slice,
    requires_activation,
)
from piper_offload.gguf_adapter import GgufAdapter
from tests._block_compile_helpers import _BlockModel
from tests.test_pin_manager import FakeBackend, _transferred
from tests.test_streaming_pinning import pins as pins  # noqa: PLC0414 — re-export a shared pytest fixture

_FIXTURES = Path(__file__).with_name("fixtures") / "gguf"


@pytest.fixture
def checkpoint(tmp_path: Path):
    contents = (_FIXTURES / "weights.gguf").read_bytes()
    path = tmp_path / "model.gguf"
    path.write_bytes(contents)
    # The upstream reader reports 64 rows of two 18-byte Q4_0 blocks at offset 288.
    packed = torch.frombuffer(bytearray(contents[288 : 288 + 2304]), dtype=torch.uint8).reshape(64, 36)
    return path, packed


def test_reader_describes_logical_weights_and_actual_storage(checkpoint):
    path, packed = checkpoint
    with MappedCheckpoint(path) as reader:
        assert reader.metadata() is None
        descriptor = reader.get_slice("weight")
        assert descriptor.get_shape() == [64, 64]
        assert descriptor.get_dtype() == "BF16"
        assert descriptor.get_nbytes() == packed.nbytes
        assert descriptor.get_nbytes(dtype=torch.float32) == packed.nbytes
        weight = reader.get_tensor("weight")
        assert isinstance(weight, GgufParameter)
        assert weight.shape == (64, 64)
        assert weight.dtype is torch.bfloat16
        assert requires_activation(weight)
        assert not requires_activation(reader.get_tensor("bias"))
        torch.testing.assert_close(weight.as_tensor(), packed)
        for name, dtype, count in (
            ("bias", torch.float32, 64), ("half", torch.float16, 5), ("bf16", torch.bfloat16, 4),
        ):
            tensor = reader.get_tensor(name)
            assert type(tensor) is torch.Tensor
            torch.testing.assert_close(tensor, torch.arange(count, dtype=dtype))
            assert file_slice(tensor) is not None
            assert reader.get_slice(name).get_nbytes(dtype=torch.float32) == tensor.nbytes


def test_selective_read_can_skip_an_unsupported_encoding():
    with MappedCheckpoint(_FIXTURES / "unsupported-type.gguf") as reader:
        assert reader.keys() == ["supported", "unsupported"]
        torch.testing.assert_close(reader.get_tensor("supported"), torch.ones(4))
        with pytest.raises(CheckpointError, match="unsupported GGUF quantization type"):
            reader.get_slice("unsupported")
        with pytest.raises(CheckpointError, match="unsupported GGUF quantization type"):
            reader.get_tensor("unsupported")


def test_header_matches_upstream_fixture_without_importing_gguf(monkeypatch):
    path = _FIXTURES / "mixed-header.gguf"
    contents = path.read_bytes()
    # Logical shape, file offset, byte count, and packed type/shape from GGUFReader 0.19.0.
    expected = [
        ("q4_k", [2, 512], 1024, 576, (12, (2, 288))),
        ("q8_0", [3, 64], 2048, 204, (8, (3, 68))),
        ("f32", [3, 5], 4096, 60, None),
        ("f16", [7], 5120, 14, None),
        ("bf16", [2, 6], 6144, 24, None),
    ]
    monkeypatch.setitem(sys.modules, "gguf", None)
    with MappedCheckpoint(path) as reader:
        assert reader.keys() == sorted(["iq3_s", *(name for name, *_ in expected)])
        with pytest.raises(CheckpointError, match="unsupported GGUF quantization type 21"):
            reader.get_slice("iq3_s")
        for name, shape, offset, nbytes, packed in expected:
            descriptor = reader.get_slice(name)
            assert descriptor.get_shape() == shape
            assert descriptor.get_nbytes() == nbytes
            stored = reader.get_tensor(name)
            if packed is not None:
                assert isinstance(stored, GgufParameter)
                quant_type, packed_shape = packed
                assert stored.quant_type == quant_type
                stored = stored.as_tensor()
                assert stored.shape == packed_shape
            piece = file_slice(stored)
            assert piece is not None
            assert piece.offset == offset
            assert bytes(stored.view(torch.uint8).flatten().tolist()) == contents[offset : offset + nbytes]


def _alignment(value: int) -> bytes:
    return b"general.alignment" + struct.pack("<II", 4, value)


def test_rejects_byte_swapped_header():
    with pytest.raises(CheckpointError, match="byte-swapped"):
        MappedCheckpoint(_FIXTURES / "two-tensors-be.gguf")


@pytest.mark.parametrize(("damage", "message"), [
    (lambda data: data[:10], "shorter than its 24-byte header"),
    (lambda data: b"GGML" + data[4:], "does not begin with 'GGUF'"),
    (lambda data: data[:4] + struct.pack("<I", 4) + data[8:], "unsupported GGUF version 4"),
    (lambda data: data.replace(_alignment(64), _alignment(48)), "alignment 48 is not a power of two"),
    (lambda data: data[:60], "malformed GGUF header"),
    (lambda data: data[:24] + struct.pack("<Q", 1 << 40) + data[32:], "string extends past the end"),
    (lambda data: data.replace(b"two", b"one"), "duplicate GGUF tensor 'one'"),
    (lambda data: data.rstrip(b"\0")[:-1], "'two' extends outside the checkpoint"),
])
def test_rejects_unreadable_headers(tmp_path, damage, message):
    path = tmp_path / "model.gguf"
    path.write_bytes(damage((_FIXTURES / "two-tensors.gguf").read_bytes()))
    with pytest.raises(CheckpointError, match=message):
        MappedCheckpoint(path)


def test_mapping_and_open_file_outlive_reader_and_die_with_last_view(checkpoint):
    path, packed = checkpoint
    with MappedCheckpoint(path) as reader:
        mapping = weakref.ref(reader._mapping)
        file = weakref.ref(reader._mapping.file)
        assert memoryview(reader._mapping).readonly
        weight = reader.get_tensor("weight")
        first, second = weight.split(32)
        source = first.as_tensor()
        piece = file_slice(source)
        assert piece is not None
        assert piece.length == packed.nbytes
        assert piece is file_slice(second.as_tensor())
        assert source.untyped_storage().nbytes() == packed.nbytes
        assert piece.file.readable()
    del reader, weight, first, piece, source
    gc.collect()
    assert mapping() is not None
    assert file() is not None and not file().closed
    torch.testing.assert_close(second.as_tensor(), packed[32:])
    del second
    gc.collect()
    assert mapping() is None
    assert file() is None


def test_capture_assignment_and_detach_keep_provenance(checkpoint):
    path, _ = checkpoint
    with MappedCheckpoint(path) as reader:
        weight = reader.get_tensor("weight")
    model = nn.Linear(64, 64, bias=False, device="meta")
    model.load_state_dict({"weight": weight}, assign=True)
    model.requires_grad_(False)
    assert model.weight.shape == (64, 64)
    captured = GgufAdapter.capture_host(model.weight)
    assert captured.data.data_ptr() == weight.as_tensor().data_ptr()
    assert file_slice(captured.data) is file_slice(weight.as_tensor())
    rebuilt = GgufAdapter.cpu_param(captured)
    assert isinstance(rebuilt, GgufParameter)
    assert rebuilt.as_tensor().data_ptr() == captured.data.data_ptr()
    assert file_slice(model.state_dict()["weight"].as_tensor()) is file_slice(captured.data)


def test_grouped_projection_split_copies_only_when_required(checkpoint):
    path, packed = checkpoint
    weight = MappedCheckpoint(path).get_tensor("weight")
    grouped = weight.unflatten(0, (2, 32))
    first, second = (part.flatten(0, 1) for part in grouped.split((16, 16), dim=1))
    for result, expected in ((first, torch.cat((packed[:16], packed[32:48]))),
                             (second, torch.cat((packed[16:32], packed[48:])))):
        assert result.shape == (32, 64)
        assert file_slice(result.as_tensor()) is None
        torch.testing.assert_close(result.as_tensor(), expected)
    assert file_slice(weight.clone().as_tensor()) is None
    assert file_slice(weight.detach().as_tensor()) is not None


def test_row_indexing_preserves_packed_values(checkpoint):
    path, packed = checkpoint
    weight = MappedCheckpoint(path).get_tensor("weight")
    torch.testing.assert_close(weight[3:7].as_tensor(), packed[3:7])
    torch.testing.assert_close(weight[3].as_tensor(), packed[3])
    torch.testing.assert_close(weight[:, :].as_tensor(), packed)
    with pytest.raises(ValueError, match="complete encoded rows"):
        weight[:, :32]


def test_row_concatenation_preserves_encoding_and_has_owned_storage(checkpoint):
    path, packed = checkpoint
    weight = MappedCheckpoint(path).get_tensor("weight")
    first, second = weight.chunk(2)
    swapped = torch.cat((second, first))
    assert swapped.shape == weight.shape
    assert swapped.quant_type == weight.quant_type
    assert file_slice(swapped.as_tensor()) is None
    torch.testing.assert_close(swapped.as_tensor(), torch.cat((packed[32:], packed[:32])))
    different_encoding = GgufParameter(packed, quant_type=20)  # IQ4_NL
    with pytest.raises(ValueError, match="same encoding"):
        torch.cat((weight, different_encoding))


def test_pins_owned_copy_and_eviction_releases_it(checkpoint):
    from piper_offload.host_arena import ArenaAllocation

    path, expected = checkpoint
    weight = MappedCheckpoint(path).get_tensor("weight")
    raw = GgufAdapter.capture_host(weight).data
    backend = FakeBackend()
    manager = PinManager(4 * mmap.PAGESIZE, backend=backend)
    with manager.acquire([raw]) as lease:
        assert lease.registered_bytes == raw.nbytes
        assert backend.register_calls[0][0] != raw.data_ptr()
        alloc = manager._file_cache.entries[raw.data_ptr()].alloc
        assert isinstance(alloc, ArenaAllocation)
        assert not alloc.released
        assert manager.stats.copy_bytes > 0
        torch.testing.assert_close(_transferred(manager, raw), expected)
    manager.clear()
    assert alloc.released
    assert backend.registered == {}
    assert manager.stats.copy_bytes == manager.stats.pinned_bytes == 0
    torch.testing.assert_close(raw, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mapped_parameter_activates_and_restores_source(checkpoint):
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    path, packed = checkpoint
    original_bytes = path.read_bytes()
    model = nn.Linear(64, 64, bias=False, device="meta")
    model.load_state_dict({"weight": MappedCheckpoint(path).get_tensor("weight")}, assign=True)
    model.requires_grad_(False)
    offloader = ModelOffloader.from_module(model)
    offloader.activate("cuda")
    try:
        actual = model.weight
        assert isinstance(actual, ConvRotInt8Tensor)
        expected = ConvRotInt8Tensor.from_gguf(packed.cuda(), quant_type=2, group_size=64)
        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)
    finally:
        offloader.deactivate()
    assert isinstance(model.weight, GgufParameter)
    assert file_slice(model.weight.as_tensor()) is not None
    torch.testing.assert_close(model.weight.as_tensor(), packed)
    assert path.read_bytes() == original_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["streaming", "resident"])
def test_mapped_blocks_execute_and_preserve_pinning_policy(checkpoint, pins, mode):
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    path, packed = checkpoint
    manager, backend = pins
    model = _BlockModel(blocks=[nn.Linear(64, 64, bias=False, device="meta") for _ in range(2)])
    with MappedCheckpoint(path) as reader:
        model.load_state_dict({
            "blocks.0.weight": reader.get_tensor("weight"),
            "blocks.1.weight": reader.get_tensor("weight2"),
        }, assign=True)
    sources = [parameter.as_tensor() for parameter in model.parameters()]
    offloader = ModelOffloader.from_module(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            vram_budget_bytes=1024 * 1024 * 1024 if mode == "resident" else None,
        ),
    )
    value = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    expected = value
    for data in (packed, packed.flip(0)):
        weight = ConvRotInt8Tensor.from_gguf(data.cuda(), quant_type=2, group_size=64)
        expected = torch.nn.functional.linear(expected, weight)
    for _ in range(2):
        offloader.activate("cuda")
        try:
            with torch.inference_mode():
                actual = model(value)
            torch.testing.assert_close(actual, expected)
            assert (manager.stats.copy_bytes > 0) == (mode == "streaming")
        finally:
            offloader.deactivate()
    assert len(backend.registrations) == (1 if mode == "streaming" else 0)
    assert all(pointer not in {source.data_ptr() for source in sources} for pointer, _ in backend.registrations)
    manager.clear()
    assert manager.stats.pinned_bytes == manager.stats.copy_bytes == 0
    for parameter, source in zip(model.parameters(), sources, strict=True):
        assert file_slice(parameter.as_tensor()) is file_slice(source)


# ---------------------------------------------------------------------------
# CheckpointManifest (non-mmap GGUF) & GgufEntry
# ---------------------------------------------------------------------------


def _gguf_str(text: bytes) -> bytes:
    return struct.pack("<Q", len(text)) + text


def _build_synthetic_gguf(
    *,
    metadata_blobs: list[bytes],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> bytes:
    """Build a minimal little-endian GGUF v3 binary for edge-case tests."""
    out = bytearray()
    out += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata_blobs))
    for blob in metadata_blobs:
        out += blob
    payload = bytearray()
    offsets: list[int] = []
    for _name, _shape, _qtype, raw in tensors:
        pad = (-len(payload)) % alignment
        payload += b"\0" * pad
        offsets.append(len(payload))
        payload += raw
    for (name, shape, qtype, _raw), offset in zip(tensors, offsets, strict=True):
        out += _gguf_str(name.encode())
        # GGUF stores dimensions innermost first.
        gguf_dims = tuple(reversed(shape))
        out += struct.pack("<I", len(gguf_dims))
        if gguf_dims:
            out += struct.pack(f"<{len(gguf_dims)}Q", *gguf_dims)
        out += struct.pack("<IQ", qtype, offset)
    pad = (-len(out)) % alignment
    out += b"\0" * pad
    out += payload
    return bytes(out)


def test_manifest_gguf_parses_without_mmap_and_reads_entries(checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    path, packed = checkpoint

    def forbid_mmap(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CheckpointManifest must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)

    with CheckpointManifest.open(path) as manifest:
        assert manifest.metadata() is None
        assert manifest.shard_metadata() == {path.resolve(): None}

        weight_entry = manifest["weight"]
        assert isinstance(weight_entry, GgufEntry)
        assert weight_entry.logical_shape == (64, 64)
        assert weight_entry.shape == (64, 64)
        assert weight_entry.quant_type == int(GGUFQuantizationType.Q4_0)
        assert weight_entry.nbytes == packed.nbytes
        assert weight_entry.file_ref.path == path.resolve()
        assert weight_entry.data.dtype is torch.uint8
        assert weight_entry.data.shape == (64, 36)

        param = weight_entry.read_cpu()
        assert isinstance(param, GgufParameter)
        assert param.shape == (64, 64)
        assert param.dtype is torch.bfloat16
        assert param.quant_type == int(GGUFQuantizationType.Q4_0)
        assert not param.requires_grad
        torch.testing.assert_close(param.as_tensor(), packed)

        via_manifest = manifest.read_tensor("weight", max_bytes=packed.nbytes)
        assert isinstance(via_manifest, GgufParameter)
        torch.testing.assert_close(via_manifest.as_tensor(), packed)
        raw_bytes = manifest.read_bytes("weight", max_bytes=packed.nbytes)
        assert raw_bytes == bytes(packed.flatten().tolist())

        with pytest.raises(ValueError, match="exceeding max_bytes"):
            manifest.read_bytes("weight", max_bytes=packed.nbytes - 1)
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            manifest.read_tensor("weight", max_bytes=packed.nbytes - 1)

        for name, dtype, count in (
            ("bias", torch.float32, 64),
            ("half", torch.float16, 5),
            ("bf16", torch.bfloat16, 4),
        ):
            entry = manifest[name]
            assert isinstance(entry, FileTensor)
            assert entry.dtype is dtype
            assert entry.shape == (count,)
            tensor = manifest.read_tensor(name, max_bytes=entry.nbytes)
            assert type(tensor) is torch.Tensor
            torch.testing.assert_close(tensor, torch.arange(count, dtype=dtype))


def test_manifest_gguf_selective_skip_and_mixed_header_without_mmap(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbid_mmap(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CheckpointManifest must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)
    monkeypatch.setitem(sys.modules, "gguf", None)

    # 1. unsupported-type.gguf
    manifest_unsup = CheckpointManifest.open(_FIXTURES / "unsupported-type.gguf")
    assert len(manifest_unsup) == 2
    assert list(manifest_unsup) == ["supported", "unsupported"]
    assert list(manifest_unsup.keys()) == ["supported", "unsupported"]
    assert "supported" in manifest_unsup
    assert "unsupported" in manifest_unsup
    assert "missing" not in manifest_unsup
    assert manifest_unsup.get("missing") is None
    torch.testing.assert_close(manifest_unsup.read_tensor("supported", max_bytes=16), torch.ones(4))
    for fn in (
        lambda: manifest_unsup["unsupported"],
        lambda: manifest_unsup.get("unsupported"),
        lambda: manifest_unsup.read_bytes("unsupported", max_bytes=1024),
        lambda: manifest_unsup.read_tensor("unsupported", max_bytes=1024),
    ):
        with pytest.raises(CheckpointError, match="unsupported GGUF quantization type"):
            fn()

    # 2. mixed-header.gguf
    path = _FIXTURES / "mixed-header.gguf"
    contents = path.read_bytes()
    expected = [
        ("q4_k", (2, 512), 1024, 576, (12, (2, 288))),
        ("q8_0", (3, 64), 2048, 204, (8, (3, 68))),
        ("f32", (3, 5), 4096, 60, None),
        ("f16", (7,), 5120, 14, None),
        ("bf16", (2, 6), 6144, 24, None),
    ]
    manifest = CheckpointManifest.open(path)
    assert list(manifest) == sorted(["iq3_s", *(name for name, *_ in expected)])
    assert "iq3_s" in manifest
    with pytest.raises(CheckpointError, match="unsupported GGUF quantization type 21"):
        _ = manifest["iq3_s"]

    for name, shape, offset, nbytes, packed in expected:
        entry = manifest[name]
        assert entry.shape == shape
        assert entry.nbytes == nbytes
        if packed is not None:
            quant_type, packed_shape = packed
            assert isinstance(entry, GgufEntry)
            assert entry.quant_type == quant_type
            assert entry.data.shape == packed_shape
            assert entry.data.slice.offset == offset
            loaded = manifest.read_tensor(name, max_bytes=nbytes)
            assert isinstance(loaded, GgufParameter)
            assert loaded.quant_type == quant_type
            raw = bytes(loaded.as_tensor().flatten().tolist())
        else:
            assert isinstance(entry, FileTensor)
            assert entry.slice.offset == offset
            loaded = manifest.read_tensor(name, max_bytes=nbytes)
            assert type(loaded) is torch.Tensor
            raw = bytes(loaded.view(torch.uint8).flatten().tolist())
        assert raw == contents[offset : offset + nbytes]


def test_gguf_entry_slice_rows_and_read_cpu(checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    path, packed = checkpoint
    manifest = CheckpointManifest.open(path)
    entry = manifest["weight"]
    assert isinstance(entry, GgufEntry)

    # slice_rows performs zero I/O and maps logical rows to exact byte ranges.
    def forbid_open(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("slice_rows must not touch disk")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", forbid_open)
        patch.setattr(builtins, "open", forbid_open)
        mid = entry.slice_rows(10, 26)
        chained = mid.slice_rows(4, 12)
        full = entry.slice_rows(0, 64)
        empty_mid = entry.slice_rows(10, 10)
        empty_end = entry.slice_rows(64, 64)

    assert full == entry
    assert mid.shape == (16, 64)
    assert mid.nbytes == 16 * 36
    assert mid.data.slice.offset == entry.data.slice.offset + 10 * 36
    assert chained.shape == (8, 64)
    assert chained.data.slice.offset == entry.data.slice.offset + 14 * 36
    assert empty_mid.shape == (0, 64) and empty_mid.nbytes == 0
    assert empty_end.shape == (0, 64) and empty_end.nbytes == 0
    assert empty_end.data.slice.offset == entry.data.slice.offset + entry.nbytes

    mid_param = mid.read_cpu(max_bytes=mid.nbytes)
    assert isinstance(mid_param, GgufParameter)
    assert mid_param.shape == (16, 64)
    torch.testing.assert_close(mid_param.as_tensor(), packed[10:26])

    chained_param = chained.read_cpu()
    assert chained_param.shape == (8, 64)
    torch.testing.assert_close(chained_param.as_tensor(), packed[14:22])

    # Empty end slice reads cleanly with zero I/O and max_bytes=0.
    with monkeypatch.context() as patch:
        patch.setattr(file_tensor_module, "open_verified_file_ref", forbid_open)
        patch.setattr(file_tensor_module, "_read_opened_exact", forbid_open)
        empty_param = empty_end.read_cpu(max_bytes=0)
    assert isinstance(empty_param, GgufParameter)
    assert empty_param.shape == (0, 64)
    assert empty_param.as_tensor().shape == (0, 36)

    # read_cpu enforces max_bytes upfront before I/O and clears inference_mode.
    with monkeypatch.context() as patch:
        patch.setattr(file_tensor_module, "open_verified_file_ref", forbid_open)
        patch.setattr(file_tensor_module, "_read_opened_exact", forbid_open)
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            mid.read_cpu(max_bytes=mid.nbytes - 1)
    with torch.inference_mode():
        out = mid.read_cpu()
    assert not out.is_inference()
    assert not out.as_tensor().is_inference()


def test_gguf_entry_validation_and_immutability(checkpoint) -> None:
    path, _packed = checkpoint
    manifest = CheckpointManifest.open(path)
    entry = manifest["weight"]
    assert isinstance(entry, GgufEntry)

    # Frozen, hashable, weak-referenceable.
    with pytest.raises(FrozenInstanceError):
        entry.quant_type = 8  # type: ignore[misc]
    assert hash(entry) == hash(GgufEntry(entry.data, GGUFQuantizationType.Q4_0, (64, 64)))
    assert entry == GgufEntry(entry.data, GGUFQuantizationType.Q4_0, (64, 64))
    assert weakref.ref(entry)() is entry

    # Invalid slice_rows bounds.
    for start, end in ((-1, 4), (5, 4), (0, 65), (65, 65)):
        with pytest.raises(ValueError, match="slice_rows"):
            entry.slice_rows(start, end)
    with pytest.raises(TypeError):
        entry.slice_rows(True, 4)  # type: ignore[arg-type]

    # Constructor validation errors.
    ref = entry.file_ref
    f32_ft = manifest["bias"]
    assert isinstance(f32_ft, FileTensor)
    with pytest.raises(TypeError, match="FileTensor"):
        GgufEntry("not_ft", 2, (64, 64))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="torch.uint8"):
        GgufEntry(f32_ft, 2, (64, 64))
    with pytest.raises(TypeError, match="quant_type"):
        GgufEntry(entry.data, True, (64, 64))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported GGUF quantization type"):
        GgufEntry(entry.data, 21, (64, 64))
    with pytest.raises(TypeError, match="2-tuple"):
        GgufEntry(entry.data, 2, [64, 64])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2-D"):
        GgufEntry(entry.data, 2, (64,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rows must be >= 0"):
        GgufEntry(entry.data, 2, (-1, 64))
    with pytest.raises(ValueError, match="cols must be > 0"):
        empty_zero_col = FileTensor(FileSlice(ref, 0, 0), torch.uint8, (4, 0))
        GgufEntry(empty_zero_col, 2, (4, 0))
    with pytest.raises(ValueError, match="divisible by Q4_0 block size 32"):
        GgufEntry(entry.data, 2, (64, 48))
    with pytest.raises(ValueError, match="does not match logical_shape"):
        GgufEntry(entry.data, 2, (32, 64))
    with pytest.raises(ValueError, match="does not match logical_shape"):
        flat_u8 = entry.data.reshape((-1,))
        GgufEntry(flat_u8, 2, (64, 64))


def test_manifest_gguf_large_tokenizer_skip_rank_validation_and_edge_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build > 64 KiB tokenizer string array + > 64 KiB single string + nested array of strings,
    # plus a valid 2-D Q4_0 matrix, a 0-row Q4_0 matrix, a 1-D Q4_0 tensor (selective skip),
    # a 3-D Q4_0 tensor (selective skip), a scalar F32, and an empty F16 tensor.
    tokens = [f"tok_{i:05d}_abcdefghij".encode() for i in range(4000)]  # > 100 KiB across chunks
    token_array_meta = (
        _gguf_str(b"tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, len(tokens))
        + b"".join(_gguf_str(t) for t in tokens)
    )
    big_string_meta = _gguf_str(b"tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str(b"x" * 90_000)
    nested_array_meta = (
        _gguf_str(b"custom.nested")
        + struct.pack("<IIQ", 9, 9, 2)
        + struct.pack("<IQ", 8, 1)
        + _gguf_str(b"inner0")
        + struct.pack("<IQ", 4, 2)
        + struct.pack("<II", 11, 22)
    )
    align_meta = _gguf_str(b"general.alignment") + struct.pack("<II", 4, 64)

    q4_2d_bytes = bytes(range(36)) * 2  # (2, 64) Q4_0 -> (2, 36) uint8
    q4_1d_bytes = bytes(range(36))  # (64,) Q4_0 -> rank 1 (non-matrix)
    q4_3d_bytes = bytes(range(36)) * 4  # (2, 2, 64) Q4_0 -> rank 3 (non-matrix)
    scalar_bytes = struct.pack("<f", 4.25)

    gguf_bytes = _build_synthetic_gguf(
        metadata_blobs=[align_meta, token_array_meta, big_string_meta, nested_array_meta],
        tensors=[
            ("q4_2d", (2, 64), int(GGUFQuantizationType.Q4_0), q4_2d_bytes),
            ("q4_zero_rows", (0, 64), int(GGUFQuantizationType.Q4_0), b""),
            ("q4_1d", (64,), int(GGUFQuantizationType.Q4_0), q4_1d_bytes),
            ("q4_3d", (2, 2, 64), int(GGUFQuantizationType.Q4_0), q4_3d_bytes),
            ("scalar_f32", (), int(GGUFQuantizationType.F32), scalar_bytes),
            ("empty_f16", (0, 4), int(GGUFQuantizationType.F16), b""),
        ],
        alignment=64,
    )
    path = tmp_path / "synthetic.gguf"
    path.write_bytes(gguf_bytes)

    def forbid_mmap(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("CheckpointManifest must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)

    manifest = CheckpointManifest.open(path)
    assert len(manifest) == 6
    assert "q4_1d" in manifest and "q4_3d" in manifest

    # Non-2D quantized tensors fail on access cleanly while 2-D siblings work.
    with pytest.raises(CheckpointError, match="must be a matrix"):
        _ = manifest["q4_1d"]
    with pytest.raises(CheckpointError, match="must be a matrix"):
        _ = manifest["q4_3d"]
    with pytest.raises(CheckpointError, match="must be a matrix"):
        manifest.read_tensor("q4_1d", max_bytes=1024)

    q4_2d = manifest["q4_2d"]
    assert isinstance(q4_2d, GgufEntry)
    assert q4_2d.shape == (2, 64)
    torch.testing.assert_close(
        q4_2d.read_cpu().as_tensor(),
        torch.frombuffer(bytearray(q4_2d_bytes), dtype=torch.uint8).reshape(2, 36),
    )

    q4_empty = manifest["q4_zero_rows"]
    assert isinstance(q4_empty, GgufEntry)
    assert q4_empty.shape == (0, 64) and q4_empty.nbytes == 0
    assert manifest.read_tensor("q4_zero_rows", max_bytes=0).shape == (0, 64)

    scalar_t = manifest.read_tensor("scalar_f32", max_bytes=4)
    assert scalar_t.shape == () and scalar_t.item() == pytest.approx(4.25)
    empty_t = manifest.read_tensor("empty_f16", max_bytes=0)
    assert empty_t.shape == (0, 4) and empty_t.dtype is torch.float16


def test_manifest_gguf_rejects_bad_headers_dos_counts_and_tight_limits(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="byte-swapped"):
        CheckpointManifest.open(_FIXTURES / "two-tensors-be.gguf")

    base = (_FIXTURES / "two-tensors.gguf").read_bytes()
    for damage, message in (
        (lambda d: d[:10], "shorter than its 24-byte header"),
        (lambda d: b"GGML" + d[4:], "does not begin with 'GGUF'"),
        (lambda d: d[:4] + struct.pack("<I", 4) + d[8:], "unsupported GGUF version 4"),
        (lambda d: d.replace(_alignment(64), _alignment(48)), "alignment 48 is not a power of two"),
        (lambda d: d[:60], "malformed GGUF header"),
        (lambda d: d[:24] + struct.pack("<Q", 1 << 40) + d[32:], "string extends past the end"),
        (lambda d: d.replace(b"two", b"one"), "duplicate GGUF tensor 'one'"),
        (lambda d: d.rstrip(b"\0")[:-1], "'two' extends outside the checkpoint"),
    ):
        bad_path = tmp_path / "bad.gguf"
        bad_path.write_bytes(damage(base))
        with pytest.raises(CheckpointError, match=message):
            CheckpointManifest.open(bad_path)

    # Huge metadata_count, huge tensor_count, excessive nesting, and tight dimension/key/name caps
    # inside padded multi-MB headers (fail before allocating huge tuples/strings).
    huge_dims_payload = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + _gguf_str(b"x")
        + struct.pack("<I", 500_000)
        + b"\0" * (4 * 1024 * 1024)
    )
    long_name_payload = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + _gguf_str(b"n" * 65)
        + struct.pack("<I", 1)
        + b"\0" * 1024
    )
    long_key_payload = (
        struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
        + struct.pack("<Q", 65_536)
        + b"\0" * 100_000
    )
    for payload, message in (
        (struct.pack("<4sIQQ", b"GGUF", 3, 0, 1 << 50) + b"\0" * 32, "metadata count exceeds file size"),
        (struct.pack("<4sIQQ", b"GGUF", 3, 1 << 50, 0) + b"\0" * 32, "tensor count exceeds file size"),
        (
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            + _gguf_str(b"deep")
            + struct.pack("<I", 9)
            + struct.pack("<IQ", 9, 1) * 70
            + struct.pack("<IQ", 4, 0),
            "nesting too deep",
        ),
        (huge_dims_payload, "exceeding the 4-dimension limit"),
        (long_name_payload, "exceeds the 64-byte limit"),
        (long_key_payload, "exceeds the 65535-byte limit"),
    ):
        bad_path = tmp_path / "crafted.gguf"
        bad_path.write_bytes(payload)
        with pytest.raises(CheckpointError, match=message):
            CheckpointManifest.open(bad_path)


def test_gguf_zero_column_quantized_preserves_legacy_mapped_and_defers_manifest(tmp_path: Path) -> None:
    bias = torch.arange(4, dtype=torch.float32)
    bias_bytes = bytes(memoryview(bytearray(bias.untyped_storage()))[: bias.nbytes])
    gguf_bytes = _build_synthetic_gguf(
        metadata_blobs=[],
        tensors=[
            ("zero_col", (2, 0), int(GGUFQuantizationType.Q4_0), b""),
            ("bias", (4,), int(GGUFQuantizationType.F32), bias_bytes),
        ],
    )
    path = tmp_path / "zero_col.gguf"
    path.write_bytes(gguf_bytes)

    # Legacy MappedCheckpoint continues opening and returning zero-column Q4_0 as on main.
    with MappedCheckpoint(path) as legacy:
        param = legacy.get_tensor("zero_col")
        assert isinstance(param, GgufParameter)
        assert param.shape == (2, 0)
        assert param.as_tensor().shape == (2, 0)
        torch.testing.assert_close(legacy.get_tensor("bias"), bias)

    # CheckpointManifest opens without error so valid siblings load, while zero-col access fails loudly.
    manifest = CheckpointManifest.open(path)
    assert list(manifest) == ["bias", "zero_col"]
    torch.testing.assert_close(manifest.read_tensor("bias", max_bytes=bias.nbytes), bias)
    with pytest.raises(CheckpointError, match="non-zero columns"):
        _ = manifest["zero_col"]


def test_manifest_gguf_allows_immediate_os_replace_and_detects_replacement(tmp_path: Path) -> None:
    raw = (_FIXTURES / "weights.gguf").read_bytes()
    # Flip bytes inside the weight payload for an equal-size distinct replacement.
    mutated = bytearray(raw)
    mutated[288] ^= 0xFF
    assert len(mutated) == len(raw)

    # 1. Immediate os.replace after open().
    p1 = tmp_path / "m1.gguf"
    r1 = tmp_path / "r1.gguf"
    p1.write_bytes(raw)
    r1.write_bytes(mutated)
    m1 = CheckpointManifest.open(p1)
    r1.replace(p1)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m1.read_tensor("weight", max_bytes=4096)

    # 2. Immediate os.replace after entry.read_cpu() and manifest.read_bytes().
    p2 = tmp_path / "m2.gguf"
    r2 = tmp_path / "r2.gguf"
    p2.write_bytes(raw)
    r2.write_bytes(mutated)
    m2 = CheckpointManifest.open(p2)
    w2 = m2["weight"]
    assert isinstance(w2, GgufEntry)
    _ = w2.read_cpu()
    _ = m2.read_bytes("bias", max_bytes=256)
    r2.replace(p2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w2.read_cpu()
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m2.read_bytes("bias", max_bytes=256)
