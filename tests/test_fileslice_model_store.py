"""Integration tests for handle-free ModelStore entries, sessions, and activation planning."""

from __future__ import annotations

import threading
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from torch import nn

import piper_offload._pin_stores as pin_stores_module
import piper_offload.file_tensor as file_tensor_module
import piper_offload.pin_manager as pin_manager_module
import piper_offload.trellis_adapter as trellis_adapter_module
from piper_offload import (
    Adapter,
    CheckpointManifest,
    EntrySchema,
    FileTensor,
    GgufEntry,
    ModelStore,
    OffloadConfig,
    QuantizedEntry,
    TrellisEntry,
    TrellisParameter,
    host_pin_manager,
    merge_adapter,
    transfer_,
)
from piper_offload.host_buffer import HostBuffer
from piper_offload.structured_adapter import _is_canonical_slot
from piper_offload.tensor_adapters import contiguous_strides
from piper_offload.trellis_adapter import TrellisAdapter
from tests.conftest import activated_model, offloaded_units, resident_instance
from tests.test_checkpoint import _write as _write_safetensors
from tests.test_piper_nvfp4_adapter import _make_piper_nvfp4
from tests.test_piper_quantized_adapter import (
    DTENSOR_AVAILABLE,
    _make_meta_shard_dtensor,
    _make_trellis_weight,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
_GGUF_FIXTURE = Path(__file__).with_name("fixtures") / "gguf" / "weights.gguf"


def _supports_triton_trellis() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from piper_kernels.trellis import TrellisLayout

        TrellisLayout(64, 128)
    except (ImportError, ValueError):
        return False
    return True


TRELLIS_CUDA = pytest.mark.skipif(
    not _supports_triton_trellis(),
    reason="CUDA/ROCm and piper-kernels Triton trellis decoder required",
)


@contextmanager
def _spy_disk_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[list[int], list[int]]]:
    """Record byte lengths read through buffered FileTensor I/O and DirectFileReader."""
    buffered_reads: list[int] = []
    direct_reads: list[int] = []
    orig_read_exact = file_tensor_module._read_opened_exact
    orig_read_into = pin_stores_module.DirectFileReader.read_into

    def traced_exact(handle: Any, offset: int, dest: memoryview) -> None:
        buffered_reads.append(len(dest))
        orig_read_exact(handle, offset, dest)

    def traced_direct(self: Any, requests: Any) -> None:
        for req in requests:
            direct_reads.append(len(req.destination))
        orig_read_into(self, requests)

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", traced_exact)
    monkeypatch.setattr(pin_stores_module.DirectFileReader, "read_into", traced_direct)
    yield buffered_reads, direct_reads


def _save_storage_dict(prefix: str, weight: Any, out: dict[str, torch.Tensor]) -> dict[str, str]:
    tensors, _meta = weight.as_storage()
    mapping: dict[str, str] = {}
    for slot_name, tensor in tensors.items():
        key = f"{prefix}.{slot_name}"
        out[key] = tensor
        mapping[slot_name] = key
    return mapping


def _build_quant_entry_from_manifest(
    manifest: CheckpointManifest,
    weight: Any,
    key_map: dict[str, str],
) -> QuantizedEntry:
    tensors, meta = weight.as_storage()
    storage: dict[str, FileTensor | torch.Tensor] = {}
    for slot_name in tensors:
        storage[slot_name] = cast(FileTensor, manifest[key_map[slot_name]])
    return QuantizedEntry(type(weight), storage, meta, tuple(weight.shape))


def _make_trellis_param(
    rows: int = 32,
    cols: int = 64,
    *,
    variable: bool = False,
    seed: int = 5,
) -> TrellisParameter:
    gen = torch.Generator().manual_seed(seed)
    block_size = 64
    group_size = 64
    blocks = cols // block_size
    if variable:
        rw = torch.tensor([17 if idx % 2 == 0 else 25 for idx in range(rows)], dtype=torch.uint8)
        bitstreams = torch.randint(0, 256, (int(rw.sum().item()) * blocks,), dtype=torch.uint8, generator=gen)
    else:
        rw = None
        bitstreams = torch.randint(0, 256, (rows, blocks, 25), dtype=torch.uint8, generator=gen)
    codes = torch.randint(0x20, 0x40, (rows, blocks), dtype=torch.uint8, generator=gen)
    scale = torch.rand(rows, 1, generator=gen) * 1e-3 + 1e-4
    return TrellisParameter(
        bitstreams,
        codes.view(torch.float8_e4m3fn),
        scale,
        block_size=block_size,
        group_size=group_size,
        row_widths=rw,
    )


class _MixedBlock(nn.Module):
    def __init__(self, weights: dict[str, Any], *, meta: bool) -> None:
        super().__init__()
        for name, weight in weights.items():
            shape = tuple(weight.logical_shape) if hasattr(weight, "logical_shape") else tuple(weight.shape)
            dtype = torch.bfloat16 if meta else getattr(weight, "dtype", torch.bfloat16)
            if meta:
                param = nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
            elif isinstance(weight, nn.Parameter):
                param = weight.requires_grad_(False)
            else:
                param = nn.Parameter(weight, requires_grad=False)
            setattr(self, name, param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = torch.zeros_like(x)
        for _name, param in self.named_parameters(recurse=False):
            acc = acc + F.linear(x, param)
        return acc


class _StackedFormatsModel(nn.Module):
    def __init__(
        self,
        resident_weights: dict[str, Any],
        block0_weights: dict[str, Any],
        block1_weights: dict[str, Any],
        *,
        meta: bool,
    ) -> None:
        super().__init__()
        self.head = _MixedBlock(resident_weights, meta=meta)
        self.blocks = nn.ModuleList([
            _MixedBlock(block0_weights, meta=meta),
            _MixedBlock(block1_weights, meta=meta),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(x)
        for mod in self.blocks:
            out = mod(out)
        return out


class _AllFormatsFixture:
    def __init__(
        self,
        *,
        safetensors_path: Path,
        gguf_path: Path,
        ram_weights: dict[str, Any],
        key_maps: dict[str, tuple[Any, dict[str, str]]],
    ) -> None:
        self.safetensors_path = safetensors_path
        self.gguf_path = gguf_path
        self.ram_weights = ram_weights
        self.key_maps = key_maps


def _create_all_formats_fixture(tmp_path: Path) -> _AllFormatsFixture:
    convrot_int8_mod = pytest.importorskip("piper_kernels.weights.convrot.int8")
    convrot_nv_mod = pytest.importorskip("piper_kernels.weights.convrot.nvfp4")
    piper_nv_mod = pytest.importorskip("piper_kernels.weights.nvfp4")
    torch.manual_seed(17)
    dense = torch.randn(64, 64, dtype=torch.bfloat16) * 0.1
    nv_unswiz = piper_nv_mod.PiperNVFP4Tensor.from_hp(
        torch.randn(64, 64, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=False,
        act_quant=None,
    )
    nv_swiz, _ = _make_piper_nvfp4(rows=128, cols=128, is_swizzled_scales=True)
    cr_int8 = convrot_int8_mod.ConvRotInt8Tensor.from_hp(torch.randn(64, 64, dtype=torch.bfloat16), group_size=64)
    nv_tmp, _ = _make_piper_nvfp4(rows=128, cols=128, is_swizzled_scales=True)
    cr_nv = convrot_nv_mod.ConvRotNVFP4Tensor.from_quantized(
        nv_tmp.qdata,
        nv_tmp.scale,
        group_size=64,
        logical_dtype=nv_tmp.dtype,
        per_tensor_scale=nv_tmp.per_tensor_scale,
        is_swizzled_scales=True,
        act_quant=nv_tmp.act_quant,
        high_first=nv_tmp.high_first,
    )
    ct_uni = _make_trellis_weight(64, 64, bpw=3, block_size=16, group_size=64, seed=2)
    rw_ct = torch.tensor([4, 6, 8, 10] * 16, dtype=torch.uint8)
    ct_var = _make_trellis_weight(64, 64, block_size=16, group_size=64, row_widths=rw_ct, seed=3)
    tp_uni = _make_trellis_param(64, 64, variable=False, seed=4)
    tp_var = _make_trellis_param(64, 64, variable=True, seed=5)
    raw: dict[str, torch.Tensor] = {
        "dense": dense,
        "buf": torch.arange(16, dtype=torch.bfloat16),
        "empty_a": torch.empty((0, 4), dtype=torch.bfloat16),
        "empty_b": torch.empty((0, 4), dtype=torch.bfloat16),
    }
    key_maps: dict[str, tuple[Any, dict[str, str]]] = {}
    for name, w in (
        ("nv_unswiz", nv_unswiz),
        ("nv_swiz", nv_swiz),
        ("cr_int8", cr_int8),
        ("cr_nv", cr_nv),
        ("ct_uni", ct_uni),
        ("ct_var", ct_var),
    ):
        key_maps[name] = (w, _save_storage_dict(name, w, raw))
    for name, tp in (("tp_uni", tp_uni), ("tp_var", tp_var)):
        raw[f"{name}.bitstreams"] = tp.bitstreams
        raw[f"{name}.block_scales"] = tp.block_scales
        raw[f"{name}.scale"] = tp.scale
        if tp.row_widths is not None:
            raw[f"{name}.row_widths"] = tp.row_widths
        key_maps[name] = (tp, {"row_widths": f"{name}.row_widths" if tp.row_widths is not None else ""})
    st_path = tmp_path / "all_formats.safetensors"
    gguf_path = tmp_path / "weights.gguf"
    _write_safetensors(st_path, raw)
    gguf_path.write_bytes(_GGUF_FIXTURE.read_bytes())
    return _AllFormatsFixture(
        safetensors_path=st_path,
        gguf_path=gguf_path,
        ram_weights={
            "dense": dense,
            "nv_unswiz": nv_unswiz,
            "nv_swiz": nv_swiz,
            "cr_int8": cr_int8,
            "cr_nv": cr_nv,
            "ct_uni": ct_uni,
            "ct_var": ct_var,
            "tp_uni": tp_uni,
            "tp_var": tp_var,
        },
        key_maps=key_maps,
    )


def _trellis_entry_from_manifest(
    manifest: CheckpointManifest,
    name: str,
    tp: TrellisParameter,
    *,
    file_row_widths: bool = False,
) -> TrellisEntry:
    row_widths: FileTensor | torch.Tensor | None = tp.row_widths
    if file_row_widths and tp.row_widths is not None:
        row_widths = cast(FileTensor, manifest[f"{name}.row_widths"])
    return TrellisEntry(
        bitstreams=cast(FileTensor, manifest[f"{name}.bitstreams"]),
        block_scales=cast(FileTensor, manifest[f"{name}.block_scales"]),
        scale=cast(FileTensor, manifest[f"{name}.scale"]),
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=row_widths,
    )


def _assert_all_meta_params(module: nn.Module) -> None:
    for param in module.parameters():
        assert param.is_meta
        assert not param.requires_grad


def _build_entry_map(
    fix: _AllFormatsFixture,
    st: CheckpointManifest,
    gg: CheckpointManifest,
) -> dict[str, Any]:
    entries: dict[str, Any] = {
        "head.dense": st["dense"],
        "head.alias": st["dense"],
        "buf": st["buf"],
        "empty_a": st["empty_a"],
        "empty_b": st["empty_b"],
        "opt_meta": torch.empty((4, 4), dtype=torch.float32, device="meta"),
        "gg": gg["weight"],
    }
    for name in ("nv_unswiz", "nv_swiz", "cr_int8", "cr_nv", "ct_uni", "ct_var"):
        w, km = fix.key_maps[name]
        entries[f"blocks.{name}"] = _build_quant_entry_from_manifest(st, w, km)
    for name in ("tp_uni", "tp_var"):
        entries[f"blocks.{name}"] = _trellis_entry_from_manifest(
            st, name, fix.ram_weights[name], file_row_widths=True
        )
    return entries


# ---------------------------------------------------------------------------
# 1. Entry, schema, zero-disk-read, and validation tests
# ---------------------------------------------------------------------------


def test_entries_and_store_schema_zero_disk_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    gg = CheckpointManifest.open(fix.gguf_path)

    with pytest.raises(TypeError, match="mapping"):
        ModelStore.from_entries(cast(Any, ["not-a-mapping"]))

    with _spy_disk_reads(monkeypatch) as (buf_reads, direct_reads):
        entries = _build_entry_map(fix, st, gg)
        store = ModelStore.from_entries(entries)
        schema = store.schema()

    assert not buf_reads and not direct_reads
    assert store.entry_names == frozenset(entries)
    assert schema["head.dense"] == EntrySchema((64, 64), torch.bfloat16, 64 * 64 * 2, "tensor")
    assert schema["opt_meta"] == EntrySchema((4, 4), torch.float32, 0, "meta")
    gg_nbytes = cast(GgufEntry, entries["gg"]).data.nbytes
    assert schema["gg"] == EntrySchema((64, 64), torch.bfloat16, gg_nbytes, "GgufParameter")
    assert schema["blocks.nv_swiz"].representation == "PiperNVFP4Tensor"
    assert schema["blocks.cr_int8"].representation == "ConvRotInt8Tensor"
    assert schema["blocks.cr_nv"].representation == "ConvRotNVFP4Tensor"
    assert schema["blocks.ct_var"].representation == "ConvRotTrellisTensor"
    assert schema["blocks.tp_var"].representation == "TrellisParameter"
    assert store._entries is not None
    assert store._entries["head.dense"] is store._entries["head.alias"]
    assert store._entries["empty_a"] is not store._entries["empty_b"]
    with pytest.raises(ValueError, match="classify parameters and buffers"):
        _ = store.param_names
    with pytest.raises(ValueError, match="classify parameters and buffers"):
        _ = store.buffer_names


def test_entry_validation_and_buffer_classification_rejections(tmp_path: Path) -> None:
    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    gg = CheckpointManifest.open(fix.gguf_path)
    w, km = fix.key_maps["nv_unswiz"]
    q_entry = _build_quant_entry_from_manifest(st, w, km)
    t_entry = _trellis_entry_from_manifest(st, "tp_uni", fix.ram_weights["tp_uni"])

    bad_rw = torch.ones((64,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="variable-row trellis bitstreams"):
        TrellisEntry(
            cast(FileTensor, st["tp_uni.bitstreams"]),
            cast(FileTensor, st["tp_uni.block_scales"]),
            cast(FileTensor, st["tp_uni.scale"]),
            block_size=64,
            group_size=64,
            dtype=torch.bfloat16,
            row_widths=bad_rw,
        )
    with pytest.raises(ValueError, match="must be in"):
        TrellisEntry(
            cast(FileTensor, st["tp_var.bitstreams"]),
            cast(FileTensor, st["tp_var.block_scales"]),
            cast(FileTensor, st["tp_var.scale"]),
            block_size=64,
            group_size=64,
            dtype=torch.bfloat16,
            row_widths=bad_rw,
        )
    with pytest.raises(TypeError, match="QuantizedEntry"):
        QuantizedEntry(cast(Any, torch.nn.Linear), {"x": cast(FileTensor, st["dense"])}, {}, (64, 64))

    for bad_entry in (q_entry, t_entry, gg["weight"], torch.empty((64, 64), device="meta")):
        shell = nn.Module()
        shell.register_buffer("buf", torch.empty((64, 64), device="meta"))
        shell.w = nn.Parameter(torch.empty((64, 64), dtype=torch.bfloat16, device="meta"), requires_grad=False)
        bad_store = ModelStore.from_entries({"w": st["dense"], "buf": bad_entry})
        with pytest.raises(ValueError, match="Buffer 'buf'"):
            bad_store.bind(shell)


class _MismatchStorageWeight(QuantizedWeight):
    def __init__(self, q: torch.Tensor) -> None:
        self._q = q

    @property
    def shape(self) -> torch.Size:
        return self._q.shape

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"renamed": self._q}, {}

    @classmethod
    def from_storage(cls, tensors: dict[str, torch.Tensor], metadata: dict[str, Any]) -> _MismatchStorageWeight:
        del metadata
        return cls(next(iter(tensors.values())))

    def to(self, *args: Any, **kwargs: Any) -> _MismatchStorageWeight:
        del args, kwargs
        return self

    def copy_(self, src: Any, non_blocking: bool = False) -> _MismatchStorageWeight:
        del src, non_blocking
        return self


class _TensorMetaWeight(QuantizedWeight):
    _q: torch.Tensor
    _extra_vec: torch.Tensor

    def __new__(cls, q: torch.Tensor, extra_vec: torch.Tensor) -> _TensorMetaWeight:
        inst = cast(
            _TensorMetaWeight,
            torch.Tensor._make_wrapper_subclass(cls, q.shape, dtype=torch.bfloat16, device=q.device),
        )
        inst._q = q
        inst._extra_vec = extra_vec
        return inst

    def as_storage(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"q": self._q}, {"extra_vec": self._extra_vec}

    @classmethod
    def from_storage(cls, tensors: dict[str, torch.Tensor], metadata: dict[str, Any]) -> _TensorMetaWeight:
        return cls(tensors["q"], metadata["extra_vec"])

    def to(self, *args: Any, **kwargs: Any) -> _TensorMetaWeight:
        del args, kwargs
        return self

    def copy_(self, src: Any, non_blocking: bool = False) -> _TensorMetaWeight:
        del src, non_blocking
        return self


def test_quantized_entry_canonical_storage_and_eq_hash() -> None:
    q = torch.zeros((4, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="canonical storage keys"):
        QuantizedEntry(_MismatchStorageWeight, {"q": q}, {})

    vec_a = torch.tensor([1.0, 2.0])
    vec_b = torch.tensor([1.0, 2.0])
    e1 = QuantizedEntry(_TensorMetaWeight, {"q": q}, {"extra_vec": vec_a})
    e1_same = QuantizedEntry(_TensorMetaWeight, {"q": q}, {"extra_vec": vec_a})
    e2_diff = QuantizedEntry(_TensorMetaWeight, {"q": q}, {"extra_vec": vec_b})
    assert e1 == e1_same and hash(e1) == hash(e1_same)
    assert e1 != e2_diff

    convrot_int8_mod = pytest.importorskip("piper_kernels.weights.convrot.int8")
    w = convrot_int8_mod.ConvRotInt8Tensor.from_hp(torch.randn(16, 64, dtype=torch.bfloat16), group_size=64)
    tensors, meta = w.as_storage()
    c1 = QuantizedEntry(type(w), tensors, dict(meta))
    c2 = QuantizedEntry(type(w), tensors, dict(meta))
    assert c1 == c2 and hash(c1) == hash(c2)

    tp = _make_trellis_param(64, 64, variable=True, seed=9)
    assert tp.row_widths is not None
    te1 = TrellisEntry(
        tp.bitstreams,
        tp.block_scales,
        tp.scale,
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=tp.row_widths,
    )
    te1_same = TrellisEntry(
        tp.bitstreams,
        tp.block_scales,
        tp.scale,
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=tp.row_widths,
    )
    te2_diff = TrellisEntry(
        tp.bitstreams,
        tp.block_scales,
        tp.scale,
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=tp.row_widths.clone(),
    )
    assert te1 == te1_same and hash(te1) == hash(te1_same)
    assert te1 != te2_diff


def test_contiguous_strides_non_leading_zero_dim_parity(tmp_path: Path) -> None:
    empty_t = torch.empty((4, 0, 8), dtype=torch.bfloat16)
    assert contiguous_strides((4, 0, 8)) == tuple(empty_t.stride())
    ckpt = tmp_path / "zero_mid.safetensors"
    _write_safetensors(ckpt, {"empty": empty_t})
    m = CheckpointManifest.open(ckpt)
    ft = cast(FileTensor, m["empty"])
    assert HostBuffer.from_file_tensor(ft).target_layout == HostBuffer.capture(empty_t).target_layout
    assert _is_canonical_slot(empty_t, (4, 0, 8))
    assert _is_canonical_slot(ft, (4, 0, 8))


# ---------------------------------------------------------------------------
# 2. HostParam-driven activation planning & permanent merge
# ---------------------------------------------------------------------------


def _make_split_qkv_shell(qkv: torch.Tensor, *, meta: bool) -> nn.Module:
    mod = nn.Module()
    for name, w in (("q", qkv[:32]), ("k", qkv[32:64]), ("v", qkv[64:96])):
        t = torch.empty((32, 64), dtype=torch.bfloat16, device="meta") if meta else w.clone()
        layer = nn.Linear(64, 32, bias=False).requires_grad_(False)
        layer.weight = nn.Parameter(t, requires_grad=False)
        setattr(mod, name, layer)
    mod.forward = lambda x: mod.q(x) + mod.k(x) + mod.v(x)  # type: ignore[method-assign]
    return mod


@CUDA
def test_split_qkv_file_tensor_base_receives_partial_lora_on_cuda(tmp_path: Path) -> None:
    torch.manual_seed(3)
    qkv = torch.randn(96, 64, dtype=torch.bfloat16)
    lora_a = torch.randn(4, 64, dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn(32, 4, dtype=torch.bfloat16) * 0.05
    ckpt = tmp_path / "split_qkv.safetensors"
    _write_safetensors(ckpt, {"qkv.weight": qkv})
    m = CheckpointManifest.open(ckpt)
    base_ft = cast(FileTensor, m["qkv.weight"])
    file_store = ModelStore.from_entries({
        "q.weight": base_ft.slice_dim0(0, 32),
        "k.weight": base_ft.slice_dim0(32, 64),
        "v.weight": base_ft.slice_dim0(64, 96),
    })
    shell = _make_split_qkv_shell(qkv, meta=True)
    off = file_store.bind(shell, OffloadConfig())
    _assert_all_meta_params(shell)
    ram_off = ModelStore.from_module(_make_split_qkv_shell(qkv, meta=False)).bind(
        _make_split_qkv_shell(qkv, meta=True),
        OffloadConfig(),
    )
    partial_lora = Adapter.from_state_dict(
        {
            "q.weight.lora_A.weight": lora_a,
            "q.weight.lora_B.weight": lora_b,
            "q.weight.alpha": torch.tensor(2.0),
            "absent.weight.lora_A.weight": lora_a,
            "absent.weight.lora_B.weight": lora_b,
        },
        allow_partial_targets=True,
    )
    x = torch.randn(3, 64, dtype=torch.bfloat16, device="cuda")
    try:
        with (
            activated_model(off, "cuda", adapters=[partial_lora], adapter_strengths=[0.7]) as active_file,
            activated_model(ram_off, "cuda", adapters=[partial_lora], adapter_strengths=[0.7]) as active_ram,
            torch.inference_mode(),
        ):
            torch.testing.assert_close(active_file(x), active_ram(x), rtol=0, atol=0)
        _assert_all_meta_params(shell)
    finally:
        off.deactivate()
        ram_off.deactivate()


@CUDA
def test_parameter_value_rejected_on_file_base_and_accepted_on_meta_target(tmp_path: Path) -> None:
    torch.manual_seed(9)
    base_w = torch.randn(32, 64, dtype=torch.bfloat16)
    opt_w = torch.randn(32, 64, dtype=torch.bfloat16)
    lora_a = torch.randn(2, 64, dtype=torch.bfloat16) * 0.04
    lora_b = torch.randn(32, 2, dtype=torch.bfloat16) * 0.04
    dense = torch.randn(32, 64, dtype=torch.bfloat16) * 0.02
    ckpt = tmp_path / "opt_meta.safetensors"
    _write_safetensors(ckpt, {"base": base_w})
    m = CheckpointManifest.open(ckpt)

    shell = nn.Module()
    shell.base = nn.Linear(64, 32, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)
    shell.opt = nn.Linear(64, 32, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)
    meta_opt = torch.empty((32, 64), dtype=torch.bfloat16, device="meta")
    off = ModelStore.from_entries({"base.weight": m["base"], "opt.weight": meta_opt}).bind(shell, OffloadConfig())

    bad_val = Adapter.from_state_dict({"base.weight": opt_w})
    with pytest.raises(ValueError, match="meta target"):
        off.activate("cuda", adapters=[bad_val])
    _assert_all_meta_params(shell)

    val_ad = Adapter.from_state_dict({"opt.weight": opt_w})
    delta_ad = Adapter.from_state_dict({
        "opt.lora_A.weight": lora_a,
        "opt.lora_B.weight": lora_b,
        "opt.delta.weight": dense,
    })
    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    dense_upd = torch.zeros_like(opt_w)
    dense_upd.add_(dense)
    dense_upd.addmm_(lora_b, lora_a)
    expected_w = opt_w + dense_upd
    expected = F.linear(x, expected_w.cuda())
    try:
        with activated_model(off, "cuda", adapters=[val_ad, delta_ad]) as act, torch.inference_mode():
            torch.testing.assert_close(act.opt(x), expected, rtol=0, atol=0)
        _assert_all_meta_params(shell)
    finally:
        off.deactivate()

    cpu_model = nn.Module()
    cpu_model.opt = nn.Linear(64, 32, bias=False, device="meta", dtype=torch.bfloat16).requires_grad_(False)
    assert merge_adapter(cpu_model, [(val_ad, 1.0), (delta_ad, 1.0)]) == 1
    assert not cpu_model.opt.weight.is_meta and cpu_model.opt.weight.untyped_storage().resizable()
    torch.testing.assert_close(cpu_model.opt.weight, expected_w, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 3. Built-in formats on CUDA resident and streamed & Trellis validation
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("streamed", [False, True], ids=["resident", "streamed"])
def test_builtin_quantized_entries_and_gguf_cuda_resident_and_streamed(
    tmp_path: Path,
    streamed: bool,
) -> None:
    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    gg = CheckpointManifest.open(fix.gguf_path)

    res_ram = {"dense": fix.ram_weights["dense"].clone(), "cr_int8": fix.ram_weights["cr_int8"]}
    b0_ram = {"nv_unswiz": fix.ram_weights["nv_unswiz"], "ct_uni": fix.ram_weights["ct_uni"]}
    b1_ram = {"ct_var": fix.ram_weights["ct_var"], "gg": cast(GgufEntry, gg["weight"]).read_cpu()}
    ram_proto = _StackedFormatsModel(res_ram, b0_ram, b1_ram, meta=False).requires_grad_(False)

    entries: dict[str, Any] = {
        "head.dense": st["dense"],
        "head.cr_int8": _build_quant_entry_from_manifest(st, *fix.key_maps["cr_int8"]),
        "blocks.0.nv_unswiz": _build_quant_entry_from_manifest(st, *fix.key_maps["nv_unswiz"]),
        "blocks.0.ct_uni": _build_quant_entry_from_manifest(st, *fix.key_maps["ct_uni"]),
        "blocks.1.ct_var": _build_quant_entry_from_manifest(st, *fix.key_maps["ct_var"]),
        "blocks.1.gg": gg["weight"],
    }
    shell_file = _StackedFormatsModel(res_ram, b0_ram, b1_ram, meta=True).requires_grad_(False)
    shell_ram = _StackedFormatsModel(res_ram, b0_ram, b1_ram, meta=True).requires_grad_(False)
    cfg = OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=0) if streamed else OffloadConfig()
    off_file = ModelStore.from_entries(entries).bind(shell_file, cfg)
    off_ram = ModelStore.from_module(ram_proto).bind(shell_ram, cfg)
    _assert_all_meta_params(shell_file)

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    try:
        with activated_model(off_file, "cuda") as mf, activated_model(off_ram, "cuda") as mr, torch.inference_mode():
            torch.testing.assert_close(mf(x), mr(x), rtol=0, atol=0)
        _assert_all_meta_params(shell_file)
    finally:
        off_file.deactivate()
        off_ram.deactivate()
    assert host_pin_manager.stats.active_leases == 0


@CUDA
def test_swizzled_nvfp4_and_convrot_nvfp4_entries_cuda(tmp_path: Path) -> None:
    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    res_ram = {"nv_swiz": fix.ram_weights["nv_swiz"], "cr_nv": fix.ram_weights["cr_nv"]}
    ram_proto = _MixedBlock(res_ram, meta=False).requires_grad_(False)
    entries = {
        name: _build_quant_entry_from_manifest(st, *fix.key_maps[name])
        for name in ("nv_swiz", "cr_nv")
    }
    shell_file = _MixedBlock(res_ram, meta=True).requires_grad_(False)
    shell_ram = _MixedBlock(res_ram, meta=True).requires_grad_(False)
    off_file = ModelStore.from_entries(entries).bind(shell_file, OffloadConfig())
    off_ram = ModelStore.from_module(ram_proto).bind(shell_ram, OffloadConfig())
    x = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
    try:
        with activated_model(off_file, "cuda") as mf, activated_model(off_ram, "cuda") as mr, torch.inference_mode():
            yf = F.linear(x, mf.nv_swiz) + F.linear(x, mf.cr_nv)
            yr = F.linear(x, mr.nv_swiz) + F.linear(x, mr.cr_nv)
            torch.testing.assert_close(yf, yr, rtol=0, atol=0)
        _assert_all_meta_params(shell_file)
    finally:
        off_file.deactivate()
        off_ram.deactivate()


def _make_nested_weight_block(weights: dict[str, Any], *, meta: bool) -> nn.Module:
    parent = nn.Module()
    for name, weight in weights.items():
        shape = tuple(weight.logical_shape) if hasattr(weight, "logical_shape") else tuple(weight.shape)
        dtype = torch.bfloat16 if meta else getattr(weight, "dtype", torch.bfloat16)
        child = nn.Module()
        if meta:
            param = nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
        elif isinstance(weight, nn.Parameter):
            param = weight.requires_grad_(False)
        else:
            param = nn.Parameter(weight, requires_grad=False)
        child.weight = param
        setattr(parent, name, child)
    return parent.requires_grad_(False)


@TRELLIS_CUDA
def test_trellis_entry_file_row_widths_and_gguf_lora_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    gg = CheckpointManifest.open(fix.gguf_path)
    gg_ram = cast(GgufEntry, gg["weight"]).read_cpu()
    ram_w = {"tp_uni": fix.ram_weights["tp_uni"], "tp_var": fix.ram_weights["tp_var"], "gg": gg_ram}
    ram_proto = _make_nested_weight_block(ram_w, meta=False)
    entries = {
        "tp_uni.weight": _trellis_entry_from_manifest(st, "tp_uni", fix.ram_weights["tp_uni"]),
        "tp_var.weight": _trellis_entry_from_manifest(
            st, "tp_var", fix.ram_weights["tp_var"], file_row_widths=True
        ),
        "gg.weight": gg["weight"],
    }
    shell_file = _make_nested_weight_block(ram_w, meta=True)
    shell_ram = _make_nested_weight_block(ram_w, meta=True)
    off_file = ModelStore.from_entries(entries).bind(shell_file, OffloadConfig())
    off_ram = ModelStore.from_module(ram_proto).bind(shell_ram, OffloadConfig())
    lora_a = torch.randn(2, 64, dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn(64, 2, dtype=torch.bfloat16) * 0.05
    lora = Adapter.from_state_dict({
        "tp_var.lora_A.weight": lora_a,
        "tp_var.lora_B.weight": lora_b,
        "gg.lora_A.weight": lora_a,
        "gg.lora_B.weight": lora_b,
    })
    validate_calls = 0
    read_cpu_calls = 0
    orig_validate = trellis_adapter_module.validate_row_widths_cpu
    orig_read_cpu = FileTensor.read_cpu

    def counted_validate(*args: Any, **kwargs: Any) -> Any:
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(*args, **kwargs)

    def counted_read_cpu(self: FileTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal read_cpu_calls
        read_cpu_calls += 1
        return orig_read_cpu(self, *args, **kwargs)

    monkeypatch.setattr(trellis_adapter_module, "validate_row_widths_cpu", counted_validate)
    monkeypatch.setattr(FileTensor, "read_cpu", counted_read_cpu)

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    try:
        with (
            activated_model(off_file, "cuda", adapters=[lora], stochastic_rounding=False) as mf,
            activated_model(off_ram, "cuda", adapters=[lora], stochastic_rounding=False) as mr,
            torch.inference_mode(),
        ):
            for name in ("tp_uni", "tp_var", "gg"):
                torch.testing.assert_close(
                    F.linear(x, getattr(mf, name).weight),
                    F.linear(x, getattr(mr, name).weight),
                    rtol=0,
                    atol=0,
                )
        assert validate_calls == 1
        assert read_cpu_calls == 1
        with activated_model(off_file, "cuda"):
            assert validate_calls == 1
            assert read_cpu_calls == 1
        _assert_all_meta_params(shell_file)
    finally:
        off_file.deactivate()
        off_ram.deactivate()


@CUDA
def test_trellis_entry_corrupt_file_row_widths_rejected_before_gpu_kernel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=7)
    ckpt = tmp_path / "bad_trellis_rw.safetensors"
    _write_safetensors(
        ckpt,
        {
            "bits": tp.bitstreams,
            "bscales": tp.block_scales,
            "scale": tp.scale,
            "bad_rw": torch.ones((64,), dtype=torch.uint8),
        },
    )
    st = CheckpointManifest.open(ckpt)
    entry = TrellisEntry(
        cast(FileTensor, st["bits"]),
        cast(FileTensor, st["bscales"]),
        cast(FileTensor, st["scale"]),
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=cast(FileTensor, st["bad_rw"]),
    )
    host_state, _sig, _dt = TrellisAdapter.capture_entry(entry)
    gpu_state = TrellisAdapter.alloc_gpu(host_state, torch.device("cuda:0"))
    kernel_calls = 0

    def fail_if_kernel_called(*_args: Any, **_kwargs: Any) -> None:
        nonlocal kernel_calls
        kernel_calls += 1

    monkeypatch.setattr(ConvRotInt8Tensor, "copy_from_trellis_", fail_if_kernel_called)
    with pytest.raises(ValueError, match="must be in"):
        TrellisAdapter.copy_to_gpu(host_state, gpu_state, non_blocking=False)
    assert kernel_calls == 0


@contextmanager
def _count_file_reads(
    monkeypatch: pytest.MonkeyPatch,
    target: FileTensor,
    *,
    delay_s: float = 0.0,
) -> Generator[list[int]]:
    """Record whole-tensor CPU reads of ``target`` through :meth:`FileTensor.read_cpu`."""
    reads: list[int] = []
    orig_read_cpu = FileTensor.read_cpu

    def counted(self: FileTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self == target:
            reads.append(self.nbytes)
            if delay_s:
                time.sleep(delay_s)
        return orig_read_cpu(self, *args, **kwargs)

    monkeypatch.setattr(FileTensor, "read_cpu", counted)
    yield reads


def _file_row_widths_trellis_entry(tmp_path: Path, tp: TrellisParameter) -> TrellisEntry:
    assert tp.row_widths is not None
    ckpt = tmp_path / "trellis_rw_snapshot.safetensors"
    _write_safetensors(
        ckpt,
        {
            "tp.bitstreams": tp.bitstreams,
            "tp.block_scales": tp.block_scales,
            "tp.scale": tp.scale,
            "tp.row_widths": tp.row_widths,
        },
    )
    return _trellis_entry_from_manifest(
        CheckpointManifest.open(ckpt), "tp", tp, file_row_widths=True
    )


def test_trellis_entry_file_row_widths_one_snapshot_for_leases_staging_and_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=13)
    assert tp.row_widths is not None
    entry = _file_row_widths_trellis_entry(tmp_path, tp)
    rw_file = cast(FileTensor, entry.row_widths)
    shell = nn.Module()
    shell.w = nn.Parameter(torch.empty(64, 64, dtype=tp.dtype, device="meta"), requires_grad=False)

    with _spy_disk_reads(monkeypatch) as (buf_reads, direct_reads):
        store = ModelStore.from_entries({"w": entry})
        store.schema()
        off = store.bind(shell)
    assert not buf_reads and not direct_reads
    _assert_all_meta_params(shell)

    host = resident_instance(off).params["w"]
    with _count_file_reads(monkeypatch, rw_file) as rw_reads:
        sources = host.storage_tensors()
        snapshot = sources[3]
        # Transfer leases see the owned snapshot, never the file-backed row_widths slot.
        assert type(snapshot) is torch.Tensor and snapshot.device.type == "cpu"
        assert torch.equal(snapshot, tp.row_widths)
        assert not any(isinstance(src, FileTensor) and src == rw_file for src in sources)
        assert host.storage_tensors()[3] is snapshot
        assert host.is_file_backed

        staged: list[torch.Tensor] = []

        def record_decode(_target: Any, *_args: Any, row_widths: torch.Tensor, **_kwargs: Any) -> None:
            staged.append(row_widths.clone())

        monkeypatch.setattr(ConvRotInt8Tensor, "copy_from_trellis_", record_decode)
        state = host.host_state
        TrellisAdapter.copy_to_gpu(state, TrellisAdapter.alloc_gpu(state, torch.device("cpu")))
        assert len(staged) == 1 and torch.equal(staged[0], tp.row_widths)

        borrowed = cast(TrellisParameter, host.materialize_cpu_param())
        assert borrowed.row_widths is not None
        assert borrowed.row_widths.data_ptr() == snapshot.data_ptr()
        owned = cast(TrellisParameter, host.materialize_cpu_param(clone=True))
        assert owned.row_widths is not None
        assert owned.row_widths.data_ptr() != snapshot.data_ptr()
        assert torch.equal(owned.row_widths, tp.row_widths)

        with activated_model(off, "cpu") as active:
            installed = cast(TrellisParameter, active.w)
            assert installed.row_widths is not None
            assert installed.row_widths.data_ptr() == snapshot.data_ptr()
        _assert_all_meta_params(shell)
        assert len(rw_reads) == 1


def test_trellis_entry_ram_packed_file_row_widths_rests_on_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=23)
    file_entry = _file_row_widths_trellis_entry(tmp_path, tp)
    rw_file = cast(FileTensor, file_entry.row_widths)
    entry = TrellisEntry(
        tp.bitstreams,
        tp.block_scales,
        tp.scale,
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=rw_file,
    )
    shell = nn.Module()
    shell.w = nn.Parameter(torch.empty(64, 64, dtype=tp.dtype, device="meta"), requires_grad=False)
    with _count_file_reads(monkeypatch, rw_file) as rw_reads:
        store = ModelStore.from_entries({"w": entry})
        store.schema()
        assert not rw_reads
        # Only row_widths lives in the file: the resting wrapper uses its owned snapshot.
        off = store.bind(shell)
        host = resident_instance(off).params["w"]
        assert not host.is_file_backed
        snapshot = host.storage_tensors()[3]
        assert type(snapshot) is torch.Tensor and torch.equal(snapshot, tp.row_widths)
        resting = cast(TrellisParameter, shell.w)
        assert resting.row_widths is not None and resting.row_widths.data_ptr() == snapshot.data_ptr()
        with activated_model(off, "cpu") as active:
            installed = cast(TrellisParameter, active.w)
            assert installed.row_widths is not None
            assert installed.row_widths.data_ptr() == snapshot.data_ptr()
    assert len(rw_reads) == 1


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=CUDA)],
)
def test_trellis_entry_corrupt_file_row_widths_fail_activation_without_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=29)
    ckpt = tmp_path / "corrupt_rw_activation.safetensors"
    _write_safetensors(
        ckpt,
        {
            "bits": tp.bitstreams,
            "bscales": tp.block_scales,
            "scale": tp.scale,
            "bad_rw": torch.ones((64,), dtype=torch.uint8),
        },
    )
    st = CheckpointManifest.open(ckpt)
    bad_rw = cast(FileTensor, st["bad_rw"])
    entry = TrellisEntry(
        cast(FileTensor, st["bits"]),
        cast(FileTensor, st["bscales"]),
        cast(FileTensor, st["scale"]),
        block_size=tp.block_size,
        group_size=tp.group_size,
        dtype=tp.dtype,
        row_widths=bad_rw,
    )
    shell = nn.Module()
    shell.w = nn.Parameter(torch.empty(64, 64, dtype=tp.dtype, device="meta"), requires_grad=False)
    off = ModelStore.from_entries({"w": entry}).bind(shell)
    monkeypatch.setattr(ConvRotInt8Tensor, "copy_from_trellis_", lambda *_args, **_kwargs: None)
    with _count_file_reads(monkeypatch, bad_rw) as rw_reads:
        for attempt in (1, 2):
            with pytest.raises(ValueError, match="must be in"):
                off.activate(device)
            # A rejected snapshot is not cached, so the next activation rereads and rejects it.
            assert len(rw_reads) == attempt
            _assert_all_meta_params(shell)
    off.deactivate()


def test_trellis_entry_file_row_widths_concurrent_first_use_reads_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=17)
    entry = _file_row_widths_trellis_entry(tmp_path, tp)
    state, _sig, _dtype = TrellisAdapter.capture_entry(entry)
    workers = 4
    barrier = threading.Barrier(workers)
    results: list[torch.Tensor] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def first_use() -> None:
        try:
            barrier.wait(timeout=10)
            widths = TrellisAdapter.storage_tensors(state)[3]
            assert isinstance(widths, torch.Tensor)
            with lock:
                results.append(widths)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    with _count_file_reads(monkeypatch, cast(FileTensor, entry.row_widths), delay_s=0.05) as rw_reads:
        threads = [threading.Thread(target=first_use) for _ in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not any(thread.is_alive() for thread in threads)
    assert not errors
    assert len(rw_reads) == 1
    assert len(results) == workers and all(widths is results[0] for widths in results)


@CUDA
def test_trellis_entry_file_row_widths_cuda_lease_uses_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp = _make_trellis_param(64, 64, variable=True, seed=19)
    entry = _file_row_widths_trellis_entry(tmp_path, tp)
    rw_file = cast(FileTensor, entry.row_widths)
    shell = nn.Module()
    shell.w = nn.Parameter(torch.empty(64, 64, dtype=tp.dtype, device="meta"), requires_grad=False)
    off = ModelStore.from_entries({"w": entry}).bind(shell)
    leased: list[pin_manager_module.HostSource] = []

    class RecordingPinManager(pin_manager_module.PinManager):
        def acquire(
            self, tensors: Iterable[pin_manager_module.HostSource], *, pin: bool = True
        ) -> pin_manager_module.PinLease:
            sources = list(tensors)
            leased.extend(sources)
            return super().acquire(sources, pin=pin)

    manager = RecordingPinManager()
    monkeypatch.setattr(pin_manager_module, "host_pin_manager", manager)
    monkeypatch.setattr(ConvRotInt8Tensor, "copy_from_trellis_", lambda *_args, **_kwargs: None)
    try:
        with _count_file_reads(monkeypatch, rw_file) as rw_reads:
            for _ in range(2):
                with activated_model(off, "cuda"):
                    pass
    finally:
        manager.clear()
    snapshot = TrellisAdapter.storage_tensors(resident_instance(off).params["w"].host_state)[3]
    assert leased
    assert not any(isinstance(src, FileTensor) and src == rw_file for src in leased)
    assert any(src is snapshot for src in leased)
    assert len(rw_reads) == 1


# ---------------------------------------------------------------------------
# 4. Interim DTensor guard, uncached inference transfer, and CPU sessions
# ---------------------------------------------------------------------------


def test_dtensor_file_backed_noncontiguous_and_source_bind_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, Shard

    fix = _create_all_formats_fixture(tmp_path)
    st = CheckpointManifest.open(fix.safetensors_path)
    gg = CheckpointManifest.open(fix.gguf_path)
    store_dense = ModelStore.from_entries({"w": st["dense"]})
    store_nv = ModelStore.from_entries({"w": _build_quant_entry_from_manifest(st, *fix.key_maps["nv_swiz"])})
    store_gg = ModelStore.from_entries({"w": gg["weight"]})

    def check_rank(_rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        for store, gshape, lshape, placement in (
            (store_dense, (64, 64), (64, 32), Shard(1)),
            (store_nv, (128, 128), (128, 64), Shard(1)),
            (store_gg, (64, 64), (64, 64), Replicate()),
        ):
            sh = nn.Module()
            sh.w = _make_meta_shard_dtensor(mesh, gshape, lshape, [placement])
            sh.eval().requires_grad_(False)
            with pytest.raises(ValueError, match="layout mismatch"):
                store.bind(sh)

    with ParallelExecutorHelper() as ex, _spy_disk_reads(monkeypatch) as (buf_reads, direct_reads):
        ex.run(check_rank)
    assert not buf_reads and not direct_reads


class ParallelExecutorHelper:
    """Thin wrapper selecting CPU ParallelExecutor for DTensor preflight checks."""

    def __enter__(self) -> Any:
        from piper_offload.parallel import ParallelExecutor

        self._ex = ParallelExecutor(["cpu", "cpu"])
        return self._ex.__enter__()

    def __exit__(self, *args: Any) -> Any:
        return self._ex.__exit__(*args)


@CUDA
@pytest.mark.parametrize("non_blocking", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("contiguous", [True, False], ids=["contig", "noncontig"])
def test_uncached_file_transfer_crossing_inference_mode_cuda(
    tmp_path: Path,
    non_blocking: bool,
    contiguous: bool,
) -> None:
    torch.manual_seed(42)
    src = torch.randn(16, 64, dtype=torch.bfloat16)
    ckpt = tmp_path / "uncached_inf.safetensors"
    _write_safetensors(ckpt, {"w": src})
    ft = cast(FileTensor, CheckpointManifest.open(ckpt)["w"])
    orig_pin, orig_priv = host_pin_manager.max_pinned_bytes, host_pin_manager.max_private_bytes
    host_pin_manager.max_pinned_bytes = 0
    host_pin_manager.max_private_bytes = 0
    host_pin_manager.clear()
    try:
        with torch.inference_mode():
            dst_inf = (
                torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
                if contiguous
                else torch.empty((64, 16), dtype=torch.bfloat16, device="cuda").t()
            )
        # Call transfer_ outside inference_mode on an inference destination.
        transfer_(dst_inf, ft, non_blocking=non_blocking)
        torch.cuda.synchronize()
        torch.testing.assert_close(dst_inf.cpu(), src, rtol=0, atol=0)

        dst_reg = (
            torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
            if contiguous
            else torch.empty((64, 16), dtype=torch.bfloat16, device="cuda").t()
        )
        # Call transfer_ inside inference_mode on a non-inference destination.
        with torch.inference_mode():
            transfer_(dst_reg, ft, non_blocking=non_blocking)
        torch.cuda.synchronize()
        torch.testing.assert_close(dst_reg.cpu(), src, rtol=0, atol=0)
    finally:
        host_pin_manager.max_pinned_bytes = orig_pin
        host_pin_manager.max_private_bytes = orig_priv
        host_pin_manager.clear()


def _make_tied_cpu_test_model() -> nn.Module:
    model = nn.Module()
    w = torch.empty((16, 16), dtype=torch.bfloat16, device="meta")
    u = torch.empty((16, 16), dtype=torch.bfloat16, device="meta")
    b = torch.empty((16,), dtype=torch.bfloat16, device="meta")
    model.head = nn.Parameter(w, requires_grad=False)
    model.head_alias = model.head
    blk = nn.Module()
    blk.w = nn.Parameter(u, requires_grad=False)
    blk.w_alias = blk.w
    blk.register_buffer("buf", b)
    blk.register_buffer("buf_alias", b)
    model.block = blk
    model.eval().requires_grad_(False)
    return model


def test_cpu_session_materialization_aliases_buffer_isolation_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(21)
    w = torch.randn(16, 16, dtype=torch.bfloat16)
    u = torch.randn(16, 16, dtype=torch.bfloat16)
    b = torch.randn(16, dtype=torch.bfloat16)
    ckpt = tmp_path / "cpu_sess.safetensors"
    _write_safetensors(ckpt, {"head": w, "block.w": u, "block.buf": b})
    m = CheckpointManifest.open(ckpt)
    store = ModelStore.from_entries({
        "head": m["head"],
        "head_alias": m["head"],
        "block.w": m["block.w"],
        "block.w_alias": m["block.w"],
        "block.buf": m["block.buf"],
        "block.buf_alias": m["block.buf"],
    })
    shell = _make_tied_cpu_test_model()
    off = store.bind(shell, OffloadConfig(offload_paths=("block",)))
    _assert_all_meta_params(shell)
    assert shell.block.buf.is_meta

    res_inst = resident_instance(off)
    unit_inst = offloaded_units(off)[0]
    with activated_model(off, "cpu") as active:
        assert not active.head.is_meta and active.head is active.head_alias
        assert not active.block.w.is_meta and active.block.w is active.block.w_alias
        assert not active.block.buf.is_meta and active.block.buf is active.block.buf_alias
        torch.testing.assert_close(active.head, w, rtol=0, atol=0)
        torch.testing.assert_close(active.block.w, u, rtol=0, atol=0)
        active.block.buf.add_(10.0)
    assert shell.head.is_meta and shell.block.w.is_meta and shell.block.buf.is_meta
    assert res_inst._resolved_host_param_install()[0][2].is_meta
    assert unit_inst._resolved_host_buffer_install()[0][2].is_meta

    with activated_model(off, "cpu") as active2:
        torch.testing.assert_close(active2.block.buf, b, rtol=0, atol=0)

    orig_read = file_tensor_module._read_opened_exact
    calls = 0

    def fail_third(handle: Any, offset: int, dest: memoryview) -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise OSError("injected disk read error")
        orig_read(handle, offset, dest)

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", fail_third)
    with pytest.raises(OSError, match="injected disk read error"):
        off.activate("cpu")
    assert off.active_device is None and not off.failed
    assert shell.head.is_meta and shell.block.w.is_meta and shell.block.buf.is_meta
    monkeypatch.undo()
    with activated_model(off, "cpu") as active3:
        torch.testing.assert_close(active3.block.buf, b, rtol=0, atol=0)


def test_model_store_from_entries_shared_plain_meta_across_units() -> None:
    class _MetaLinearBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.empty((16, 16), dtype=torch.bfloat16, device="meta"), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.w)

    shared_meta = torch.empty((16, 16), dtype=torch.bfloat16, device="meta")
    store = ModelStore.from_entries({"b0.w": shared_meta, "b1.w": shared_meta})

    shell = nn.Module()
    shell.b0 = _MetaLinearBlock()
    shell.b1 = _MetaLinearBlock()
    shell.eval().requires_grad_(False)

    off = store.bind(shell, OffloadConfig(offload_paths=("b0", "b1")))
    w0 = torch.randn(16, 16, dtype=torch.bfloat16)
    adapter = Adapter.from_state_dict({"b0.w": w0}, allow_partial_targets=True)
    assert [u.params["w"].is_meta for u in offloaded_units(off)] == [True, True]
    try:
        if torch.cuda.is_available():
            x = torch.randn(2, 16, dtype=torch.bfloat16, device="cuda")
            with activated_model(off, "cuda", adapters=[adapter]) as act, torch.inference_mode():
                torch.testing.assert_close(act.b0(x).cpu(), F.linear(x.cpu(), w0), rtol=0, atol=0)
                assert act.b1.w.is_meta
        else:
            with activated_model(off, "cpu") as act:
                assert act.b0.w.is_meta and act.b1.w.is_meta
    finally:
        off.deactivate()


def _make_two_linear_meta_shell(in_features: int, out_features: int) -> nn.Module:
    shell = nn.Module()
    for name in ("a", "b"):
        layer = nn.Linear(in_features, out_features, bias=False).requires_grad_(False)
        layer.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        setattr(shell, name, layer)
    shell.eval().requires_grad_(False)
    return shell


def test_from_entries_resolves_aliases_before_parameter_capture_mutation() -> None:
    torch.manual_seed(11)
    raw = torch.randn(16, 8, dtype=torch.bfloat16)
    ref_weight = raw.t().contiguous()
    shared_param = nn.Parameter(raw.t(), requires_grad=False)

    store = ModelStore.from_entries({"a.weight": shared_param, "b.weight": shared_param})
    assert store._entries is not None
    assert store._entries["a.weight"] is store._entries["b.weight"]
    assert store.cache_bytes == 8 * 16 * 2

    raw_view = torch.randn(16, 8, dtype=torch.bfloat16).t()
    p1 = nn.Parameter(raw_view, requires_grad=False)
    p2 = nn.Parameter(raw_view, requires_grad=False)
    store_distinct = ModelStore.from_entries({"x": p1, "y": p2})
    assert store_distinct._entries is not None
    assert store_distinct._entries["x"] is store_distinct._entries["y"]

    guard_param = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16).t(), requires_grad=False)
    orig_ptr = guard_param.data_ptr()
    orig_stride = tuple(guard_param.stride())
    bad_param = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16), requires_grad=True)
    with pytest.raises(ValueError, match="frozen"):
        ModelStore.from_entries({"first": guard_param, "bad": bad_param})
    assert guard_param.data_ptr() == orig_ptr
    assert tuple(guard_param.stride()) == orig_stride

    if not torch.cuda.is_available():
        return

    shell = _make_two_linear_meta_shell(16, 8)
    off = store.bind(shell, OffloadConfig())
    lora_a = torch.randn(2, 16, dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn(8, 2, dtype=torch.bfloat16) * 0.05
    lora = Adapter.from_state_dict({"a.lora_A.weight": lora_a, "a.lora_B.weight": lora_b})
    expected = ref_weight.cuda().addmm(lora_b.cuda(), lora_a.cuda())
    try:
        with activated_model(off, "cuda", adapters=[lora], stochastic_rounding=False) as act:
            assert act.a.weight is act.b.weight
            torch.testing.assert_close(act.b.weight, expected, rtol=0, atol=0)
    finally:
        off.deactivate()

    cuda_param = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16, device="cuda"), requires_grad=False)
    cuda_store = ModelStore.from_entries({"c.weight": cuda_param, "d.weight": cuda_param})
    assert cuda_store._entries is not None
    assert cuda_store._entries["c.weight"] is cuda_store._entries["d.weight"]
