"""GGUF state dicts, QuantizedCheckpointTensor(GgufTensor, ...), and their pin/activation integration."""

import builtins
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
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.gguf import GgufTensor
from torch import nn

import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    CheckpointError,
    LazyStateDict,
    FileBackedTensor,
    ModelStore,
    OffloadConfig,
    PinManager,
    QuantizedCheckpointTensor,
    requires_activation,
)
from piper_offload._pin_stores import _file_range_key
from piper_offload._host_weights import capture_host_param, capture_host_value, make_cpu_param, storage_sources
from tests._block_compile_helpers import _BlockModel
from tests.conftest import offloaded_units
from tests.test_pin_manager import FakeBackend, _transferred
from tests.test_streaming_pinning import pins as pins  # noqa: PLC0414 — re-export a shared pytest fixture

_FIXTURES = Path(__file__).with_name("fixtures") / "gguf"


def _transcode_gguf_cuda(packed: torch.Tensor, *, quant_type: int = 2) -> ConvRotInt8Tensor:
    src = GgufTensor.from_quantized(packed.cuda(), quant_type=quant_type)
    dst = src.empty_active(ConvRotInt8Tensor, device="cuda")
    src.transcode_into(dst)
    return dst


@pytest.fixture
def checkpoint(tmp_path: Path):
    contents = (_FIXTURES / "weights.gguf").read_bytes()
    path = tmp_path / "model.gguf"
    path.write_bytes(contents)
    # The upstream reader reports 64 rows of two 18-byte Q4_0 blocks at offset 288.
    packed = torch.frombuffer(bytearray(contents[288 : 288 + 2304]), dtype=torch.uint8).reshape(64, 36)
    return path, packed


def _alignment(value: int) -> bytes:
    return b"general.alignment" + struct.pack("<II", 4, value)


def test_rejects_byte_swapped_header():
    with pytest.raises(CheckpointError, match="byte-swapped"):
        LazyStateDict.open(_FIXTURES / "two-tensors-be.gguf")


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
        LazyStateDict.open(path)


def test_capture_checkpoint_tensor_and_host_parameter_semantics(checkpoint):
    path, packed = checkpoint
    state_dict = LazyStateDict.open(path)
    entry = state_dict["weight"]
    assert isinstance(entry, QuantizedCheckpointTensor)
    assert entry.wrapper_type is GgufTensor
    assert entry.active_type is ConvRotInt8Tensor
    captured = capture_host_value(entry)
    assert storage_sources(captured) == (entry.storage["packed"],)
    assert isinstance(storage_sources(captured)[0], FileBackedTensor)

    weight = entry.read_cpu(max_bytes=None)
    assert isinstance(weight, GgufTensor)
    assert requires_activation(entry)
    assert not requires_activation(state_dict["bias"])
    assert requires_activation(weight)
    assert not requires_activation(state_dict["bias"].read_cpu(max_bytes=None))
    model = nn.Linear(64, 64, bias=False, device="meta")
    model.load_state_dict({"weight": weight}, assign=True)
    model.requires_grad_(False)
    assert model.weight.shape == (64, 64)
    host = capture_host_param(model.weight)
    host_slot = storage_sources(host)[0]
    assert isinstance(host_slot, torch.Tensor)
    assert host_slot.data_ptr() == weight.packed.data_ptr()
    rebuilt = make_cpu_param(host)
    assert isinstance(rebuilt.data, GgufTensor)
    assert rebuilt.data.packed.data_ptr() == host_slot.data_ptr()
    torch.testing.assert_close(rebuilt.data.packed, packed)


def test_pins_owned_copy_and_eviction_releases_it(checkpoint):
    from piper_offload.host_arena import ArenaAllocation

    path, expected = checkpoint
    entry = LazyStateDict.open(path)["weight"]
    assert isinstance(entry, QuantizedCheckpointTensor)
    raw = storage_sources(capture_host_value(entry))[0]
    assert isinstance(raw, FileBackedTensor)
    backend = FakeBackend()
    manager = PinManager(4 * mmap.PAGESIZE, backend=backend)
    with manager.acquire([raw]) as lease:
        assert lease.registered_bytes == raw.nbytes
        alloc = manager._file_cache.entries[_file_range_key(raw)].alloc
        assert isinstance(alloc, ArenaAllocation)
        assert not alloc.released
        assert manager.stats.pinned_bytes > 0
        torch.testing.assert_close(_transferred(manager, raw), expected)
    manager.clear()
    assert alloc.released
    assert backend.registered == {}
    assert manager.stats.pinned_bytes == 0
    torch.testing.assert_close(raw.read_cpu(max_bytes=None), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_file_gguf_parameter_activates_and_restores_source(checkpoint):
    path, packed = checkpoint
    original_bytes = path.read_bytes()
    state_dict = LazyStateDict.open(path)
    model = nn.Linear(64, 64, bias=False, device="meta").requires_grad_(False)
    store = ModelStore.from_state_dict({"weight": state_dict["weight"]})
    offloader = store.bind(model)
    offloader.activate("cuda")
    try:
        actual = model.weight
        assert isinstance(actual, ConvRotInt8Tensor)
        expected = _transcode_gguf_cuda(packed, quant_type=2)
        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)
    finally:
        offloader.deactivate()
    assert model.weight.is_meta
    read_back = state_dict["weight"].read_cpu(max_bytes=None)
    assert isinstance(read_back, GgufTensor)
    torch.testing.assert_close(read_back.packed, packed)
    assert path.read_bytes() == original_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["streaming", "resident"])
def test_file_gguf_blocks_execute_and_preserve_pinning_policy(checkpoint, pins, mode):
    path, packed = checkpoint
    manager, backend = pins
    state_dict = LazyStateDict.open(path)
    model = _BlockModel(blocks=[nn.Linear(64, 64, bias=False, device="meta") for _ in range(2)])
    store = ModelStore.from_state_dict(
        {
            "blocks.0.weight": state_dict["weight"],
            "blocks.1.weight": state_dict["weight2"],
        },
    )
    offloader = store.bind(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            vram_budget_bytes=1024 * 1024 * 1024 if mode == "resident" else None,
        ),
    )
    value = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    expected = value
    for data in (packed, packed.flip(0)):
        weight = _transcode_gguf_cuda(data, quant_type=2)
        expected = torch.nn.functional.linear(expected, weight)
    for _ in range(2):
        offloader.activate("cuda")
        try:
            with torch.inference_mode():
                actual = model(value)
            torch.testing.assert_close(actual, expected)
            assert (manager.stats.pinned_bytes > 0) == (mode == "streaming")
        finally:
            offloader.deactivate()
    assert len(backend.registrations) == (1 if mode == "streaming" else 0)
    manager.clear()
    assert manager.stats.pinned_bytes == 0
    for unit in offloaded_units(offloader):
        hp = unit.weight_by_name["weight"].host
        assert isinstance(storage_sources(hp)[0], FileBackedTensor)


# ---------------------------------------------------------------------------
# LazyStateDict (non-mmap GGUF) & QuantizedCheckpointTensor(GgufTensor, ...)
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


def test_state_dict_gguf_parses_without_mmap_and_reads_entries(checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    path, packed = checkpoint

    def forbid_mmap(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("LazyStateDict must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)

    with LazyStateDict.open(path) as state_dict:
        assert state_dict.metadata() is None
        assert state_dict.shard_metadata() == {path.resolve(): None}

        weight_entry = state_dict["weight"]
        assert isinstance(weight_entry, QuantizedCheckpointTensor)
        assert weight_entry.wrapper_type is GgufTensor
        assert weight_entry.shape == (64, 64)
        assert weight_entry.ndim == 2
        assert weight_entry.numel() == 64 * 64
        assert weight_entry.active_type is ConvRotInt8Tensor
        assert not hasattr(weight_entry, "logical_shape")
        assert not hasattr(weight_entry, "resolved_active_type")
        assert weight_entry.metadata["quant_type"] == GGUFQuantizationType.Q4_0
        assert weight_entry.nbytes == packed.nbytes
        packed_ft = weight_entry.storage["packed"]
        assert isinstance(packed_ft, FileBackedTensor)
        assert packed_ft.file_ref.path == path.resolve()
        assert packed_ft.dtype is torch.uint8
        assert packed_ft.shape == (64, 36)

        param = weight_entry.read_cpu(max_bytes=None)
        assert isinstance(param, GgufTensor)
        assert param.shape == (64, 64)
        assert param.dtype is torch.bfloat16
        assert param.quant_type == GGUFQuantizationType.Q4_0
        assert not param.requires_grad
        torch.testing.assert_close(param.packed, packed)

        bounded = weight_entry.read_cpu(max_bytes=packed.nbytes)
        assert isinstance(bounded, GgufTensor)
        torch.testing.assert_close(bounded.packed, packed)
        raw_bytes = packed_ft.read_bytes(max_bytes=packed.nbytes)
        assert raw_bytes == bytes(packed.flatten().tolist())

        with pytest.raises(TypeError):
            weight_entry.read_cpu()  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            packed_ft.read_bytes(max_bytes=packed.nbytes - 1)
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            weight_entry.read_cpu(max_bytes=packed.nbytes - 1)

        for name, dtype, count in (
            ("bias", torch.float32, 64),
            ("half", torch.float16, 5),
            ("bf16", torch.bfloat16, 4),
        ):
            entry = state_dict[name]
            assert isinstance(entry, FileBackedTensor)
            assert entry.dtype is dtype
            assert entry.shape == (count,)
            tensor = entry.read_cpu(max_bytes=entry.nbytes)
            assert type(tensor) is torch.Tensor
            torch.testing.assert_close(tensor, torch.arange(count, dtype=dtype))


def test_state_dict_gguf_selective_skip_and_mixed_header_without_mmap(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbid_mmap(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("LazyStateDict must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)
    monkeypatch.setitem(sys.modules, "gguf", None)

    # 1. unsupported-type.gguf
    mixed_state = LazyStateDict.open(_FIXTURES / "unsupported-type.gguf")
    assert len(mixed_state) == 2
    assert list(mixed_state) == ["supported", "unsupported"]
    assert list(mixed_state.keys()) == ["supported", "unsupported"]
    assert "supported" in mixed_state
    assert "unsupported" in mixed_state
    assert "missing" not in mixed_state
    assert mixed_state.get("missing") is None
    torch.testing.assert_close(mixed_state["supported"].read_cpu(max_bytes=16), torch.ones(4))
    for fn in (
        lambda: mixed_state["unsupported"],
        lambda: mixed_state.get("unsupported"),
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
    state_dict = LazyStateDict.open(path)
    assert list(state_dict) == sorted(["iq3_s", *(name for name, *_ in expected)])
    assert "iq3_s" in state_dict
    with pytest.raises(CheckpointError, match="unsupported GGUF quantization type 21"):
        _ = state_dict["iq3_s"]

    for name, shape, offset, nbytes, packed in expected:
        entry = state_dict[name]
        assert entry.shape == shape
        assert entry.nbytes == nbytes
        if packed is not None:
            quant_type, packed_shape = packed
            assert isinstance(entry, QuantizedCheckpointTensor)
            assert entry.wrapper_type is GgufTensor
            assert entry.metadata["quant_type"] == GGUFQuantizationType(quant_type)
            packed_ft = entry.storage["packed"]
            assert isinstance(packed_ft, FileBackedTensor)
            assert packed_ft.shape == packed_shape
            assert packed_ft.offset == offset
            loaded = entry.read_cpu(max_bytes=nbytes)
            assert isinstance(loaded, GgufTensor)
            assert loaded.quant_type == GGUFQuantizationType(quant_type)
            raw = bytes(loaded.packed.flatten().tolist())
        else:
            assert isinstance(entry, FileBackedTensor)
            assert entry.offset == offset
            loaded = entry.read_cpu(max_bytes=nbytes)
            assert type(loaded) is torch.Tensor
            raw = bytes(loaded.view(torch.uint8).flatten().tolist())
        assert raw == contents[offset : offset + nbytes]


def test_gguf_entry_narrow_and_read_cpu(checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    path, packed = checkpoint
    state_dict = LazyStateDict.open(path)
    entry = state_dict["weight"]
    assert isinstance(entry, QuantizedCheckpointTensor)
    orig_ft = entry.storage["packed"]
    assert isinstance(orig_ft, FileBackedTensor)

    def forbid_open(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("narrow must not touch disk")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", forbid_open)
        patch.setattr(builtins, "open", forbid_open)
        _, mid, _ = entry.split((10, 16, 38))
        chained = mid.narrow(0, 4, 8)
        full = entry.narrow(0, 0, 64)
        empty_mid = entry.narrow(0, 10, 0)
        empty_end = entry.narrow(0, 64, 0)

    assert full == entry
    assert (mid.shape, mid.nbytes, chained.shape) == ((16, 64), 16 * 36, (8, 64))
    assert (empty_mid.shape, empty_mid.nbytes) == ((0, 64), 0)
    assert (empty_end.shape, empty_end.nbytes) == ((0, 64), 0)
    mid_ft, chained_ft, empty_end_ft = (
        mid.storage["packed"],
        chained.storage["packed"],
        empty_end.storage["packed"],
    )
    assert isinstance(mid_ft, FileBackedTensor) and mid_ft.offset == orig_ft.offset + 10 * 36
    assert isinstance(chained_ft, FileBackedTensor) and chained_ft.offset == orig_ft.offset + 14 * 36
    assert isinstance(empty_end_ft, FileBackedTensor) and empty_end_ft.offset == orig_ft.offset + entry.nbytes

    mid_param, chained_param = mid.read_cpu(max_bytes=mid.nbytes), chained.read_cpu(max_bytes=None)
    assert isinstance(mid_param, GgufTensor) and mid_param.shape == (16, 64)
    assert isinstance(chained_param, GgufTensor) and chained_param.shape == (8, 64)
    torch.testing.assert_close(mid_param.packed, packed[10:26])
    torch.testing.assert_close(chained_param.packed, packed[14:22])

    with monkeypatch.context() as patch:
        patch.setattr(file_tensor_module, "open_verified_file_ref", forbid_open)
        patch.setattr(file_tensor_module, "_read_opened_exact", forbid_open)
        empty_param = empty_end.read_cpu(max_bytes=0)
        with pytest.raises(ValueError, match="exceeding max_bytes"):
            mid.read_cpu(max_bytes=mid.nbytes - 1)
    assert isinstance(empty_param, GgufTensor)
    assert (empty_param.shape, empty_param.packed.shape) == ((0, 64), (0, 36))

    with torch.inference_mode():
        out = mid.read_cpu(max_bytes=None)
    assert isinstance(out, GgufTensor) and not out.is_inference() and not out.packed.is_inference()


def test_gguf_entry_validation_and_immutability(checkpoint) -> None:
    path, _packed = checkpoint
    state_dict = LazyStateDict.open(path)
    entry = state_dict["weight"]
    assert isinstance(entry, QuantizedCheckpointTensor)
    packed_ft = entry.storage["packed"]
    assert isinstance(packed_ft, FileBackedTensor)

    # Frozen, hashable, weak-referenceable; no legacy alias attributes.
    assert not hasattr(entry, "slice_rows")
    with pytest.raises(FrozenInstanceError):
        entry.shape = (32, 64)  # type: ignore[misc]
    rebuilt = QuantizedCheckpointTensor(
        GgufTensor,
        storage={"packed": packed_ft},
        metadata={"quant_type": GGUFQuantizationType.Q4_0, "dtype": torch.bfloat16},
        logical_shape=(64, 64),
    )
    assert hash(entry) == hash(rebuilt)
    assert entry == rebuilt
    assert weakref.ref(entry)() is entry

    # Explicit direct-execution active_type on GgufTensor is rejected upfront.
    with pytest.raises(NotImplementedError, match="direct execution"):
        QuantizedCheckpointTensor(
            GgufTensor,
            storage={"packed": packed_ft},
            metadata={"quant_type": GGUFQuantizationType.Q4_0, "dtype": torch.bfloat16},
            active_type=GgufTensor,
        )

    # Invalid narrow bounds and dims.
    for start, length in ((-1, 4), (5, -1), (0, 65), (65, 0)):
        with pytest.raises(ValueError, match="out of range"):
            entry.narrow(0, start, length)
    with pytest.raises(ValueError, match="dim=0"):
        entry.narrow(1, 0, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        entry.narrow(False, 0, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        entry.narrow(0, True, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        entry.narrow(0, 0, True)  # type: ignore[arg-type]

    # Constructor validation errors delegated through GgufTensor.from_storage().
    f32_ft = state_dict["bias"]
    assert isinstance(f32_ft, FileBackedTensor)
    with pytest.raises(ValueError, match="uint8|2-D"):
        QuantizedCheckpointTensor(
            GgufTensor,
            storage={"packed": f32_ft},
            metadata={"quant_type": GGUFQuantizationType.Q4_0, "dtype": torch.bfloat16},
        )
    with pytest.raises(ValueError, match="logical_shape"):
        QuantizedCheckpointTensor(
            GgufTensor,
            storage={"packed": packed_ft},
            metadata={"quant_type": GGUFQuantizationType.Q4_0, "dtype": torch.bfloat16},
            logical_shape=(32, 64),
        )
    with pytest.raises((TypeError, ValueError)):
        QuantizedCheckpointTensor(
            GgufTensor,
            storage={"packed": packed_ft},
            metadata={"quant_type": 21, "dtype": torch.bfloat16},
        )


def test_state_dict_gguf_large_tokenizer_skip_rank_validation_and_edge_shapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        raise AssertionError("LazyStateDict must never call mmap.mmap")

    monkeypatch.setattr(mmap, "mmap", forbid_mmap)

    state_dict = LazyStateDict.open(path)
    assert len(state_dict) == 6
    assert "q4_1d" in state_dict and "q4_3d" in state_dict

    # Non-2D quantized tensors fail on access cleanly while 2-D siblings work.
    with pytest.raises(CheckpointError, match="must be a matrix"):
        _ = state_dict["q4_1d"]
    with pytest.raises(CheckpointError, match="must be a matrix"):
        _ = state_dict["q4_3d"]

    q4_2d = state_dict["q4_2d"]
    assert isinstance(q4_2d, QuantizedCheckpointTensor)
    assert q4_2d.shape == (2, 64)
    q4_2d_loaded = q4_2d.read_cpu(max_bytes=None)
    assert isinstance(q4_2d_loaded, GgufTensor)
    torch.testing.assert_close(
        q4_2d_loaded.packed,
        torch.frombuffer(bytearray(q4_2d_bytes), dtype=torch.uint8).reshape(2, 36),
    )

    q4_empty = state_dict["q4_zero_rows"]
    assert isinstance(q4_empty, QuantizedCheckpointTensor)
    assert q4_empty.shape == (0, 64) and q4_empty.nbytes == 0
    assert q4_empty.read_cpu(max_bytes=0).shape == (0, 64)

    scalar_t = state_dict["scalar_f32"].read_cpu(max_bytes=4)
    assert scalar_t.shape == () and scalar_t.item() == pytest.approx(4.25)
    empty_t = state_dict["empty_f16"].read_cpu(max_bytes=0)
    assert empty_t.shape == (0, 4) and empty_t.dtype is torch.float16


def test_state_dict_gguf_rejects_bad_headers_dos_counts_and_tight_limits(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="byte-swapped"):
        LazyStateDict.open(_FIXTURES / "two-tensors-be.gguf")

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
            LazyStateDict.open(bad_path)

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
            LazyStateDict.open(bad_path)


def test_gguf_truncated_non_matrix_fails_at_open(tmp_path: Path) -> None:
    path = tmp_path / "truncated.gguf"
    truncated = _build_synthetic_gguf(
        metadata_blobs=[],
        tensors=[("vector", (32,), int(GGUFQuantizationType.Q4_0), b"")],
    )
    path.write_bytes(truncated)
    with pytest.raises(CheckpointError, match="'vector' extends outside the checkpoint"):
        LazyStateDict.open(path)


def test_gguf_zero_column_quantized_defers_error_until_access(tmp_path: Path) -> None:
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

    state_dict = LazyStateDict.open(path)
    assert list(state_dict) == ["bias", "zero_col"]
    torch.testing.assert_close(state_dict["bias"].read_cpu(max_bytes=bias.nbytes), bias)
    with pytest.raises(CheckpointError, match="non-zero columns"):
        _ = state_dict["zero_col"]


def test_state_dict_gguf_allows_immediate_os_replace_and_detects_replacement(tmp_path: Path) -> None:
    raw = (_FIXTURES / "weights.gguf").read_bytes()
    mutated = bytearray(raw)
    mutated[288] ^= 0xFF
    assert len(mutated) == len(raw)

    # 1. Immediate os.replace after open().
    p1 = tmp_path / "m1.gguf"
    r1 = tmp_path / "r1.gguf"
    p1.write_bytes(raw)
    r1.write_bytes(mutated)
    m1 = LazyStateDict.open(p1)
    r1.replace(p1)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        m1["weight"].read_cpu(max_bytes=4096)

    # 2. Immediate os.replace after entry.read_cpu(...) and entry.read_bytes(...).
    p2 = tmp_path / "m2.gguf"
    r2 = tmp_path / "r2.gguf"
    p2.write_bytes(raw)
    r2.write_bytes(mutated)
    m2 = LazyStateDict.open(p2)
    w2 = m2["weight"]
    b2 = m2["bias"]
    assert isinstance(w2, QuantizedCheckpointTensor)
    assert isinstance(b2, FileBackedTensor)
    _ = w2.read_cpu(max_bytes=None)
    _ = b2.read_bytes(max_bytes=256)
    r2.replace(p2)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        w2.read_cpu(max_bytes=None)
    with pytest.raises(OSError, match="changed since FileRef was captured"):
        b2.read_bytes(max_bytes=256)
