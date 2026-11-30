"""Tests for contiguous FileTensor and QuantizedEntry DTensor projection."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from torch import nn

import piper_offload._pin_stores as pin_stores_module
import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    Adapter,
    CheckpointManifest,
    FileSlice,
    FileTensor,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
    ParameterDelta,
    QuantizedEntry,
    TrellisEntry,
    host_pin_manager,
)
from piper_offload.file_tensor import narrow_file_tensor_contiguous
from piper_offload.host_param import HostParam
from piper_offload.parallel import ParallelExecutor
from piper_offload.sequential import SequentialExecutor
from piper_offload.tensor_adapters import RegularAdapter
from tests.conftest import activated_model, resident_instance
from tests.test_checkpoint import _write as _write_safetensors
from tests.test_piper_quantized_adapter import DTENSOR_AVAILABLE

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


def _make_trellis_weight(
    rows: int,
    cols: int,
    *,
    block_size: int = 16,
    group_size: int = 64,
    row_widths: torch.Tensor | None = None,
    seed: int = 7,
) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    blocks = cols // block_size
    codes = torch.randint(0x20, 0x40, (rows, blocks), dtype=torch.uint8, generator=gen)
    scale = torch.rand(rows, 1, generator=gen) * 1e-3 + 1e-4
    if row_widths is None:
        bitstreams = torch.randint(0, 256, (rows, blocks, 8), dtype=torch.uint8, generator=gen)
    else:
        total = int(row_widths.sum(dtype=torch.int64).item()) * blocks
        bitstreams = torch.randint(0, 256, (total,), dtype=torch.uint8, generator=gen)
    return ConvRotTrellisTensor(
        bitstreams=bitstreams,
        block_scales=codes.view(torch.float8_e4m3fn),
        scale=scale,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        row_widths=row_widths,
    )


def _save_quant_slots(
    prefix: str,
    weight: QuantizedWeight,
    raw: dict[str, torch.Tensor],
) -> tuple[QuantizedWeight, dict[str, str]]:
    tensors, _ = weight.as_storage()
    key_map: dict[str, str] = {}
    for slot, tensor in tensors.items():
        key = f"{prefix}.{slot}"
        raw[key] = tensor.contiguous().cpu()
        key_map[slot] = key
    return weight, key_map


def _quant_entry_from_manifest(
    manifest: CheckpointManifest,
    weight: QuantizedWeight,
    key_map: dict[str, str],
) -> QuantizedEntry:
    _, meta = weight.as_storage()
    storage: dict[str, FileTensor | torch.Tensor] = {
        slot: cast(FileTensor, manifest[key]) for slot, key in key_map.items()
    }
    return QuantizedEntry(type(weight), storage, meta, tuple(weight.shape))


def _make_meta_dtensor_param(
    mesh: Any,
    global_shape: tuple[int, ...],
    local_shape: tuple[int, ...],
    placements: list[Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Parameter:
    from torch.distributed.tensor import DTensor

    strides = [1] * len(global_shape)
    running = 1
    for idx in range(len(global_shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(global_shape[idx], 1)
    dt = DTensor.from_local(
        torch.empty(local_shape, dtype=dtype, device="meta"),
        mesh,
        placements,
        shape=global_shape,
        stride=tuple(strides),
        run_check=False,
    )
    return nn.Parameter(dt, requires_grad=False)


def _dequantize_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.dequantize().cpu() if isinstance(tensor, QuantizedWeight) else tensor.detach().cpu()


def test_narrow_file_tensor_contiguous_and_slice_host(tmp_path: Path) -> None:
    torch.manual_seed(11)
    mat = torch.randn(4, 6, dtype=torch.bfloat16)
    cube = torch.randn(2, 3, 4, dtype=torch.float32)
    row1 = torch.randn(1, 6, dtype=torch.bfloat16)
    ckpt = tmp_path / "narrow.safetensors"
    _write_safetensors(ckpt, {"mat": mat, "cube": cube, "row1": row1})
    m = CheckpointManifest.open(ckpt)
    ft_mat, ft_cube, ft_row1 = cast(FileTensor, m["mat"]), cast(FileTensor, m["cube"]), cast(FileTensor, m["row1"])

    assert narrow_file_tensor_contiguous(ft_mat, offsets=(0, 0), local_shape=(4, 6)) is ft_mat
    s0 = narrow_file_tensor_contiguous(ft_mat, offsets=(2, 0), local_shape=(2, 6))
    assert s0 is not None
    torch.testing.assert_close(s0.read_cpu(), mat[2:4, :], rtol=0, atol=0)

    r1_col = narrow_file_tensor_contiguous(ft_row1, offsets=(0, 2), local_shape=(1, 3))
    assert r1_col is not None
    torch.testing.assert_close(r1_col.read_cpu(), row1[:, 2:5], rtol=0, atol=0)

    reinterp = narrow_file_tensor_contiguous(ft_mat, offsets=(1, 0, 0), local_shape=(1, 2, 6), logical_shape=(2, 2, 6))
    assert reinterp is not None
    torch.testing.assert_close(reinterp.read_cpu(), mat.view(2, 2, 6)[1:2], rtol=0, atol=0)

    # Empty boxes yield 0-byte FileTensor; non-empty non-contiguous boxes yield None.
    s0_empty = narrow_file_tensor_contiguous(ft_mat, offsets=(4, 0), local_shape=(0, 6))
    assert s0_empty is not None and s0_empty.nbytes == 0 and s0_empty.shape == (0, 6)
    s1_empty = narrow_file_tensor_contiguous(ft_mat, offsets=(0, 6), local_shape=(4, 0))
    assert s1_empty is not None and s1_empty.nbytes == 0 and s1_empty.shape == (4, 0)
    assert narrow_file_tensor_contiguous(ft_mat, offsets=(0, 2), local_shape=(4, 2)) is None

    zero_ft = FileTensor(FileSlice(ft_mat.file_ref, 0, 0), torch.bfloat16, (0, 6))
    z_out = narrow_file_tensor_contiguous(zero_ft, offsets=(0, 0), local_shape=(0, 6))
    assert z_out is zero_ft

    with pytest.raises(TypeError, match="FileTensor"):
        narrow_file_tensor_contiguous(cast(Any, mat), offsets=(0, 0), local_shape=(4, 6))
    with pytest.raises(ValueError, match="dimensions must match"):
        narrow_file_tensor_contiguous(ft_mat, offsets=(0,), local_shape=(4, 6))
    with pytest.raises(ValueError, match="exceeds source dimensions"):
        narrow_file_tensor_contiguous(ft_mat, offsets=(3, 0), local_shape=(2, 6))
    with pytest.raises(ValueError, match="Cannot interpret"):
        narrow_file_tensor_contiguous(ft_mat, offsets=(0, 0), local_shape=(2, 2), logical_shape=(2, 2))
    with pytest.raises(TypeError):
        narrow_file_tensor_contiguous(ft_mat, offsets=(cast(Any, True), 0), local_shape=(1, 6))

    # RegularAdapter.slice_host consolidates on narrow_file_tensor_contiguous.
    host_cube = RegularAdapter.capture_file_tensor(ft_cube)
    sliced_d0 = RegularAdapter.slice_host(host_cube, 1, dim=0)
    torch.testing.assert_close(cast(FileTensor, sliced_d0.data).read_cpu(), cube[1], rtol=0, atol=0)
    host_row1 = RegularAdapter.capture_file_tensor(ft_row1)
    sliced_row1_col = RegularAdapter.slice_host(host_row1, 3, dim=1)
    torch.testing.assert_close(cast(FileTensor, sliced_row1_col.data).read_cpu(), row1[:, 3], rtol=0, atol=0)
    with pytest.raises(NotImplementedError, match="contiguous outer slices"):
        RegularAdapter.slice_host(host_cube, 0, dim=1)


def _create_multi_format_dtensor_fixture(tmp_path: Path) -> tuple[
    CheckpointManifest,
    dict[str, torch.Tensor],
    dict[str, QuantizedEntry | FileTensor],
    dict[str, tuple[int, ...]],
]:
    torch.manual_seed(17)
    dense = torch.randn(64, 64, dtype=torch.bfloat16)
    nv_swiz = PiperNVFP4Tensor.from_hp(
        torch.randn(256, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    nv_unswiz = PiperNVFP4Tensor.from_hp(
        torch.randn(64, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=False,
        act_quant=None,
    )
    nv_moe = PiperNVFP4Tensor.from_hp(
        torch.randn(4, 128, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    cr_int8 = ConvRotInt8Tensor.from_hp(torch.randn(64, 128, dtype=torch.bfloat16), group_size=64)
    nv_tmp = PiperNVFP4Tensor.from_hp(
        torch.randn(256, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    cr_nvfp4 = ConvRotNVFP4Tensor.from_quantized(
        nv_tmp.qdata,
        nv_tmp.scale,
        group_size=64,
        logical_dtype=nv_tmp.dtype,
        per_tensor_scale=nv_tmp.per_tensor_scale,
        is_swizzled_scales=True,
        act_quant=nv_tmp.act_quant,
        high_first=nv_tmp.high_first,
    )
    tr_unif = _make_trellis_weight(64, 128, block_size=16, group_size=64, row_widths=None, seed=18)

    raw: dict[str, torch.Tensor] = {"dense": dense}
    quant_specs: dict[str, tuple[QuantizedWeight, dict[str, str]]] = {
        "nv_swiz": _save_quant_slots("nv_swiz", nv_swiz, raw),
        "nv_unswiz": _save_quant_slots("nv_unswiz", nv_unswiz, raw),
        "nv_moe": _save_quant_slots("nv_moe", nv_moe, raw),
        "cr_int8": _save_quant_slots("cr_int8", cr_int8, raw),
        "cr_nvfp4": _save_quant_slots("cr_nvfp4", cr_nvfp4, raw),
        "tr_unif": _save_quant_slots("tr_unif", tr_unif, raw),
    }
    ckpt = tmp_path / "dtensor_formats.safetensors"
    _write_safetensors(ckpt, raw)
    manifest = CheckpointManifest.open(ckpt)
    entries: dict[str, QuantizedEntry | FileTensor] = {"dense": cast(FileTensor, manifest["dense"])}
    refs: dict[str, torch.Tensor] = {"dense": dense}
    shapes: dict[str, tuple[int, ...]] = {"dense": tuple(dense.shape)}
    for name, (weight, key_map) in quant_specs.items():
        entries[name] = _quant_entry_from_manifest(manifest, weight, key_map)
        refs[name] = _dequantize_cpu(weight)
        shapes[name] = tuple(weight.shape)
    return manifest, refs, entries, shapes


def _bind_multi_shell(
    store: ModelStore,
    mesh: Any,
    shapes: dict[str, tuple[int, ...]],
    placement: Any,
    cfg: OffloadConfig | None = None,
) -> tuple[nn.Module, ModelOffloader]:
    from torch.distributed.tensor import Shard

    shell = nn.Module()
    for name, gshape in shapes.items():
        lshape = list(gshape)
        if isinstance(placement, Shard):
            lshape[placement.dim] //= mesh.size()
        setattr(shell, name, _make_meta_dtensor_param(mesh, gshape, tuple(lshape), [placement]))
    shell.eval().requires_grad_(False)
    off = store.bind(shell, cfg or OffloadConfig())
    return shell, off


def test_dtensor_file_entries_replicate_and_shard0_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, Shard

    _, refs, entries, shapes = _create_multi_format_dtensor_fixture(tmp_path)
    store = ModelStore.from_entries(entries)

    def check_mode(rank: int, placement: Any) -> int:
        mesh = DeviceMesh("cpu", [0, 1])
        shell, off = _bind_multi_shell(store, mesh, shapes, placement)
        try:
            for name in shapes:
                assert getattr(shell, name).to_local().is_meta
                assert resident_instance(off).params[name].is_file_backed
            return off.cache_bytes
        finally:
            off.deactivate()

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
            rep_bytes = ex.run(lambda r: check_mode(r, Replicate()))
            s0_bytes = ex.run(lambda r: check_mode(r, Shard(0)))
        assert not buf_reads and not dir_reads
        assert rep_bytes[0] == rep_bytes[1] and rep_bytes[0] > 0
        assert s0_bytes[0] == s0_bytes[1] and s0_bytes[0] < rep_bytes[0]

        def activate_shard0(rank: int) -> None:
            mesh = DeviceMesh("cpu", [0, 1])
            shell, off = _bind_multi_shell(store, mesh, shapes, Shard(0))
            try:
                with activated_model(off, "cpu") as active:
                    for name, ref in refs.items():
                        half = ref.shape[0] // 2
                        expected = ref[rank * half : (rank + 1) * half]
                        actual = _dequantize_cpu(getattr(active, name).to_local())
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for name in shapes:
                    assert getattr(shell, name).to_local().is_meta
            finally:
                off.deactivate()

        ex.run(activate_shard0)


class _Shard0CudaBlock(nn.Module):
    def __init__(self, mesh: Any, shapes: dict[str, tuple[int, int]]) -> None:
        super().__init__()
        from torch.distributed.tensor import Shard

        for name, (rows, cols) in shapes.items():
            setattr(self, name, _make_meta_dtensor_param(mesh, (rows, cols), (rows // 2, cols), [Shard(0)]))

    def forward(self, x_d: torch.Tensor, x_q: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            F.linear(x_d, self.dense.to_local()),
            F.linear(x_q, self.nv_swiz.to_local()),
            F.linear(x_q, self.cr_int8.to_local()),
            F.linear(x_q, self.cr_nvfp4.to_local()),
        )


def _build_shard0_cuda_adapters(tmp_path: Path) -> tuple[Adapter, Adapter]:
    torch.manual_seed(33)
    dense_delta = torch.randn(64, 64, dtype=torch.bfloat16) * 0.02
    lora_a = torch.randn(2, 128, dtype=torch.bfloat16) * 0.03
    lora_b256 = torch.randn(256, 2, dtype=torch.bfloat16) * 0.03
    lora_b64 = torch.randn(64, 2, dtype=torch.bfloat16) * 0.03
    ckpt = tmp_path / "shard0_adapters.safetensors"
    _write_safetensors(ckpt, {"d": dense_delta, "a": lora_a, "b256": lora_b256, "b64": lora_b64})
    am = CheckpointManifest.open(ckpt)
    ad_file = Adapter({
        "blocks.0.dense": ParameterDelta.from_entries(dense=cast(FileTensor, am["d"])),
        "blocks.0.nv_swiz": ParameterDelta.from_entries(a=cast(FileTensor, am["a"]), b=cast(FileTensor, am["b256"])),
        "blocks.0.cr_int8": ParameterDelta.from_entries(a=cast(FileTensor, am["a"]), b=cast(FileTensor, am["b64"])),
        "blocks.0.cr_nvfp4": ParameterDelta.from_entries(a=cast(FileTensor, am["a"]), b=cast(FileTensor, am["b256"])),
    })
    ad_ram = Adapter({
        "blocks.0.dense": ParameterDelta.from_tensors(dense=dense_delta),
        "blocks.0.nv_swiz": ParameterDelta.from_tensors(a=lora_a, b=lora_b256),
        "blocks.0.cr_int8": ParameterDelta.from_tensors(a=lora_a, b=lora_b64),
        "blocks.0.cr_nvfp4": ParameterDelta.from_tensors(a=lora_a, b=lora_b256),
    })
    return ad_file, ad_ram


@CUDA
def test_dtensor_file_entries_shard0_streamed_cuda_with_adapters_and_tier2a_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import init_device_mesh

    _, _, entries, _ = _create_multi_format_dtensor_fixture(tmp_path)
    shapes = {"dense": (64, 64), "nv_swiz": (256, 128), "cr_int8": (64, 128), "cr_nvfp4": (256, 128)}
    file_store = ModelStore.from_entries({f"blocks.0.{k}": entries[k] for k in shapes})
    ram_store = ModelStore.from_entries({
        f"blocks.0.{k}": (
            cast(FileTensor, entries[k]).read_cpu()
            if isinstance(entries[k], FileTensor)
            else cast(QuantizedEntry, entries[k]).read_cpu()
        )
        for k in shapes
    })
    ad_file, ad_ram = _build_shard0_cuda_adapters(tmp_path)
    cfg = OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=0)
    x_d = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda:0")
    x_q = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda:0")

    host_pin_manager.clear()
    offs_f: list[ModelOffloader | None] = [None, None]
    offs_r: list[ModelOffloader | None] = [None, None]
    try:
        with SequentialExecutor("cuda:0") as ex:
            def bind_rank(rank: int) -> None:
                mesh = init_device_mesh("cuda", (2,))
                for store, dest in ((file_store, offs_f), (ram_store, offs_r)):
                    sh = nn.Module()
                    sh.blocks = nn.ModuleList([_Shard0CudaBlock(mesh, shapes)])
                    sh.eval().requires_grad_(False)
                    dest[rank] = store.bind(sh, cfg)

            with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
                ex.run(bind_rank)
            assert not buf_reads and not dir_reads

            def run_pair(rank: int, target: int) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None:
                if rank != target:
                    return None
                of, or_ = offs_f[rank], offs_r[rank]
                assert of is not None and or_ is not None
                with (
                    activated_model(of, "cuda:0", adapters=[ad_file], stochastic_rounding=False) as mf,
                    activated_model(or_, "cuda:0", adapters=[ad_ram], stochastic_rounding=False) as mr,
                    torch.inference_mode(),
                ):
                    return (
                        tuple(t.detach().cpu() for t in mf.blocks[0](x_d, x_q)),
                        tuple(t.detach().cpu() for t in mr.blocks[0](x_d, x_q)),
                    )

            for r in (0, 1):
                pair = ex.run(lambda rk, t=r: run_pair(rk, t))[r]
                assert pair is not None
                for out_f, out_r in zip(pair[0], pair[1], strict=True):
                    torch.testing.assert_close(out_f, out_r, rtol=0, atol=0)

            # Second streamed activation reuses Tier 2a pinned cache with zero disk reads.
            with _spy_disk_reads(monkeypatch) as (buf_warm, dir_warm):
                ex.run(lambda rk: run_pair(rk, 0))
            assert not buf_warm and not dir_warm
            assert host_pin_manager.stats.active_leases == 0
    finally:
        for off in (*offs_f, *offs_r):
            if off is not None:
                off.deactivate()
        host_pin_manager.clear()


def test_dtensor_variable_row_convrot_trellis_entry_shard0_cpu_and_shard1_zero_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    rw = torch.tensor([4, 6, 8, 10] * 8, dtype=torch.uint8)
    w = _make_trellis_weight(32, 128, block_size=16, group_size=64, row_widths=rw, seed=12)
    ref = w.dequantize()
    raw: dict[str, torch.Tensor] = {}
    _, km = _save_quant_slots("var128", w, raw)
    ckpt = tmp_path / "var128.safetensors"
    _write_safetensors(ckpt, raw)
    st = CheckpointManifest.open(ckpt)
    store = ModelStore.from_entries({"w": _quant_entry_from_manifest(st, w, km)})

    def run_s0(rank: int) -> bool:
        mesh = DeviceMesh("cpu", [0, 1])
        sh = nn.Module()
        sh.w = _make_meta_dtensor_param(mesh, (32, 128), (16, 128), [Shard(0)])
        sh.eval().requires_grad_(False)
        off = store.bind(sh)
        try:
            assert sh.w.to_local().is_meta
            with activated_model(off, "cpu") as act:
                expected_slice = ref[rank * 16 : (rank + 1) * 16]
                torch.testing.assert_close(act.w.to_local().dequantize(), expected_slice, rtol=0, atol=0)
            return resident_instance(off).params["w"].is_file_backed
        finally:
            off.deactivate()

    def reject_s1(_rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        sh = nn.Module()
        sh.w = _make_meta_dtensor_param(mesh, (32, 128), (32, 64), [Shard(1)])
        sh.eval().requires_grad_(False)
        with pytest.raises(ValueError, match="layout mismatch"):
            store.bind(sh)

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        with _spy_disk_reads(monkeypatch) as (br_s1, dr_s1):
            ex.run(reject_s1)
        assert not br_s1 and not dr_s1

        with _spy_disk_reads(monkeypatch) as (br_s0, dr_s0):
            res0 = ex.run(run_s0)
        assert res0 == (True, True) and not dr_s0 and sum(br_s0) < 2 * w.nbytes


@TRELLIS_CUDA
def test_dtensor_variable_row_convrot_trellis_entry_shard0_cuda(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard

    rw = torch.tensor([17 if i % 2 == 0 else 25 for i in range(64)], dtype=torch.uint8)
    w = _make_trellis_weight(64, 128, block_size=64, group_size=64, row_widths=rw, seed=19)
    raw: dict[str, torch.Tensor] = {}
    _, km = _save_quant_slots("var_cu", w, raw)
    ckpt = tmp_path / "var_cu.safetensors"
    _write_safetensors(ckpt, raw)
    file_store = ModelStore.from_entries({"w": _quant_entry_from_manifest(CheckpointManifest.open(ckpt), w, km)})
    ram_store = ModelStore.from_entries({"w": w})
    x = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda:0")

    with SequentialExecutor("cuda:0") as ex:
        def run_rank(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
            del rank
            mesh = init_device_mesh("cuda", (2,))
            sh_f, sh_r = nn.Module(), nn.Module()
            sh_f.w = _make_meta_dtensor_param(mesh, (64, 128), (32, 128), [Shard(0)])
            sh_r.w = _make_meta_dtensor_param(mesh, (64, 128), (32, 128), [Shard(0)])
            sh_f.eval().requires_grad_(False)
            sh_r.eval().requires_grad_(False)
            off_f, off_r = file_store.bind(sh_f), ram_store.bind(sh_r)
            try:
                with (
                    activated_model(off_f, "cuda:0") as act_f,
                    activated_model(off_r, "cuda:0") as act_r,
                    torch.inference_mode(),
                ):
                    return (
                        F.linear(x, act_f.w.to_local()).detach().cpu(),
                        F.linear(x, act_r.w.to_local()).detach().cpu(),
                    )
            finally:
                off_f.deactivate()
                off_r.deactivate()

        (f0, r0), (f1, r1) = ex.run(run_rank)
    torch.testing.assert_close(f0, r0, rtol=0, atol=0)
    torch.testing.assert_close(f1, r1, rtol=0, atol=0)


def test_dtensor_file_entries_noncontiguous_and_source_rejections_zero_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, Shard

    manifest, _, entries, shapes = _create_multi_format_dtensor_fixture(tmp_path)
    gguf_path = tmp_path / "weights.gguf"
    gguf_path.write_bytes(_GGUF_FIXTURE.read_bytes())
    gg_entry = CheckpointManifest.open(gguf_path)["weight"]
    tr_entry = TrellisEntry(
        cast(FileTensor, manifest["tr_unif.bitstreams"]),
        cast(FileTensor, manifest["tr_unif.block_scales"]),
        cast(FileTensor, manifest["tr_unif.scale"]),
        block_size=16,
        group_size=64,
        dtype=torch.bfloat16,
    )
    bad_cases: list[tuple[ModelStore, tuple[int, ...], tuple[int, ...], Any]] = [
        (ModelStore.from_entries({"w": entries["dense"]}), shapes["dense"], (64, 32), Shard(1)),
        (ModelStore.from_entries({"w": entries["nv_swiz"]}), shapes["nv_swiz"], (256, 64), Shard(1)),
        (ModelStore.from_entries({"w": entries["nv_unswiz"]}), shapes["nv_unswiz"], (64, 64), Shard(1)),
        (ModelStore.from_entries({"w": entries["nv_moe"]}), shapes["nv_moe"], (4, 64, 128), Shard(1)),
        (ModelStore.from_entries({"w": entries["cr_int8"]}), shapes["cr_int8"], (64, 64), Shard(1)),
        (ModelStore.from_entries({"w": entries["cr_nvfp4"]}), shapes["cr_nvfp4"], (256, 64), Shard(1)),
        (ModelStore.from_entries({"w": entries["tr_unif"]}), shapes["tr_unif"], (64, 64), Shard(1)),
        (ModelStore.from_entries({"w": gg_entry}), (64, 64), (64, 64), Replicate()),
        (ModelStore.from_entries({"w": tr_entry}), (64, 128), (64, 128), Replicate()),
    ]
    direct_dense_host = HostParam.from_entry(entries["dense"])
    direct_gg_host = HostParam.from_entry(gg_entry)

    def check_rank(_rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        for store, gshape, lshape, placement in bad_cases:
            sh = nn.Module()
            sh.w = _make_meta_dtensor_param(mesh, gshape, lshape, [placement])
            sh.eval().requires_grad_(False)
            with pytest.raises(ValueError, match="layout mismatch"):
                store.bind(sh)
        with pytest.raises(NotImplementedError, match="not yet supported"):
            HostParam.project_dtensor(direct_dense_host, _make_meta_dtensor_param(mesh, (64, 64), (64, 32), [Shard(1)]))
        with pytest.raises(NotImplementedError, match="without an nn.Parameter subclass wrapper"):
            HostParam.project_dtensor(direct_gg_host, _make_meta_dtensor_param(mesh, (64, 64), (64, 64), [Replicate()]))

    with ParallelExecutor(["cpu", "cpu"]) as ex, _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        ex.run(check_rank)
    assert not buf_reads and not dir_reads


def _local_shape_for_mesh(
    global_shape: tuple[int, ...],
    mesh: Any,
    placements: list[Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    from piper_offload.dtensor_adapter import _local_shape_and_offsets

    coord = mesh.get_coordinate()
    assert coord is not None
    return _local_shape_and_offsets(global_shape, tuple(mesh.shape), tuple(coord), tuple(placements))


def _run_uneven_ok(mesh: Any, store: ModelStore, ref: torch.Tensor, placements: list[Any]) -> None:
    gshape = tuple(ref.shape)
    lshape, offs = _local_shape_for_mesh(gshape, mesh, placements)
    sh = nn.Module()
    sh.w = _make_meta_dtensor_param(mesh, gshape, lshape, placements)
    sh.eval().requires_grad_(False)
    off = store.bind(sh)
    try:
        with activated_model(off, "cpu") as act:
            slices = tuple(slice(o, o + s) for o, s in zip(offs, lshape, strict=True))
            torch.testing.assert_close(act.w.to_local(), ref[slices], rtol=0, atol=0)
    finally:
        off.deactivate()


def _run_uneven_reject(mesh: Any, store: ModelStore, gshape: tuple[int, ...], placements: list[Any]) -> None:
    lshape, _ = _local_shape_for_mesh(gshape, mesh, placements)
    sh = nn.Module()
    sh.w = _make_meta_dtensor_param(mesh, gshape, lshape, placements)
    sh.eval().requires_grad_(False)
    with pytest.raises(ValueError, match="layout mismatch"):
        store.bind(sh)


def test_dtensor_uneven_multirank_consistency(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    from piper_offload._parameter_update import _DenseMergeTransform

    torch.manual_seed(41)
    t_4x1, t_3x64 = torch.randn(4, 1, dtype=torch.bfloat16), torch.randn(3, 64, dtype=torch.bfloat16)
    t_4x3, t_3x6 = torch.randn(4, 3, dtype=torch.bfloat16), torch.randn(3, 6, dtype=torch.bfloat16)
    t_2x6 = torch.randn(2, 6, dtype=torch.bfloat16)
    nv_moe3 = PiperNVFP4Tensor.from_hp(
        torch.randn(3, 256, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    raw: dict[str, torch.Tensor] = {
        "t_4x1": t_4x1,
        "t_3x64": t_3x64,
        "t_4x3": t_4x3,
        "t_3x6": t_3x6,
        "t_2x6": t_2x6,
    }
    _, km_moe3 = _save_quant_slots("moe3", nv_moe3, raw)
    ckpt = tmp_path / "uneven.safetensors"
    _write_safetensors(ckpt, raw)
    m = CheckpointManifest.open(ckpt)
    st_4x1, st_3x64 = ModelStore.from_entries({"w": m["t_4x1"]}), ModelStore.from_entries({"w": m["t_3x64"]})
    st_4x3, st_3x6 = ModelStore.from_entries({"w": m["t_4x3"]}), ModelStore.from_entries({"w": m["t_3x6"]})
    st_2x6 = ModelStore.from_entries({"w": m["t_2x6"]})
    st_moe3 = ModelStore.from_entries({"w": _quant_entry_from_manifest(m, nv_moe3, km_moe3)})
    st_3x6_ram = ModelStore.from_entries({"w": t_3x6})
    delta_3x6 = ParameterDelta.from_entries(dense=cast(FileTensor, m["t_3x6"])).scaled(1.0)

    with ParallelExecutor(["cpu", "cpu"]) as ex2:
        ex2.run(lambda _r: _run_uneven_ok(DeviceMesh("cpu", [0, 1]), st_4x1, t_4x1, [Shard(1)]))

    with ParallelExecutor(["cpu"] * 4) as ex4:
        def check_4(_rank: int) -> None:
            mesh1d = DeviceMesh("cpu", [0, 1, 2, 3])
            _run_uneven_ok(mesh1d, st_3x64, t_3x64, [Shard(0)])
            _run_uneven_reject(mesh1d, st_4x3, (4, 3), [Shard(1)])

            mesh2d = DeviceMesh("cpu", [[0, 1], [2, 3]])
            _run_uneven_reject(mesh2d, st_3x6, (3, 6), [Shard(0), Shard(1)])
            _run_uneven_reject(mesh2d, st_moe3, (3, 256, 128), [Shard(0), Shard(1)])

            lshape, _ = _local_shape_for_mesh((3, 6), mesh2d, [Shard(0), Shard(1)])
            sh_ram = nn.Module()
            sh_ram.w = _make_meta_dtensor_param(mesh2d, (3, 6), lshape, [Shard(0), Shard(1)])
            sh_ram.eval().requires_grad_(False)
            off_ram = st_3x6_ram.bind(sh_ram)
            try:
                tf = _DenseMergeTransform((delta_3x6,), (), source_scale=1.0, stochastic_rounding=False, target_key="w")
                with pytest.raises(NotImplementedError, match="not yet supported"):
                    tf.validate_host_param(resident_instance(off_ram).params["w"])
            finally:
                off_ram.deactivate()

        ex4.run(check_4)

    with ParallelExecutor(["cpu"] * 8) as ex8:
        ex8.run(
            lambda _r: _run_uneven_ok(
                DeviceMesh("cpu", [[0, 1], [2, 3], [4, 5], [6, 7]]),
                st_2x6,
                t_2x6,
                [Shard(0), Shard(1)],
            )
        )


def test_dtensor_mixed_quantized_entry_and_ram_shard1_cpu_materialization(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    torch.manual_seed(43)
    w = ConvRotInt8Tensor.from_hp(torch.randn(32, 128, dtype=torch.bfloat16), group_size=64)
    ref = w.dequantize()
    tensors, meta = w.as_storage()
    ckpt = tmp_path / "mixed_cr.safetensors"
    _write_safetensors(ckpt, {"scale": tensors["scale"].contiguous().cpu()})
    scale_ft = cast(FileTensor, CheckpointManifest.open(ckpt)["scale"])

    # Mixed QuantizedEntry: RAM qdata + FileTensor scale under Shard(1) CPU activation.
    mixed_entry = QuantizedEntry(
        ConvRotInt8Tensor,
        {"qdata": tensors["qdata"].contiguous().cpu(), "scale": scale_ft},
        meta,
        tuple(w.shape),
    )
    store_mixed = ModelStore.from_entries({"w": mixed_entry})
    host_ram = HostParam(nn.Parameter(w, requires_grad=False))

    def check_rank(rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        expected = ref[:, rank * 64 : (rank + 1) * 64]

        sh = nn.Module()
        sh.w = _make_meta_dtensor_param(mesh, (32, 128), (32, 64), [Shard(1)])
        sh.eval().requires_grad_(False)
        off = store_mixed.bind(sh)
        try:
            with activated_model(off, "cpu") as act:
                torch.testing.assert_close(act.w.to_local().dequantize(), expected, rtol=0, atol=0)
        finally:
            off.deactivate()

        proj_ram = HostParam.project_dtensor(
            host_ram, _make_meta_dtensor_param(mesh, (32, 128), (32, 64), [Shard(1)])
        )
        mat_cpu = proj_ram.materialize(torch.device("cpu"))
        clone_cpu = proj_ram.materialize_cpu_param(clone=True)
        torch.testing.assert_close(mat_cpu.data.to_local().dequantize(), expected, rtol=0, atol=0)
        torch.testing.assert_close(clone_cpu.data.to_local().dequantize(), expected, rtol=0, atol=0)

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        ex.run(check_rank)


def test_dtensor_variable_row_trellis_corrupt_row_widths_and_truncated_bitstreams(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    rw = torch.tensor([4, 6, 8, 10] * 8, dtype=torch.uint8)
    w = _make_trellis_weight(32, 128, block_size=16, group_size=64, row_widths=rw, seed=29)
    tensors, meta = w.as_storage()
    # Truncate bitstreams to fit rank 0 (first 16 rows) but NOT all 32 rows.
    half_bytes = int(rw[:16].sum(dtype=torch.int64).item()) * (128 // 16)
    bad_rw = rw.clone()
    bad_rw[31] = 255  # out of valid [4, 12] range for block_size=16
    ckpt = tmp_path / "corrupt_trellis.safetensors"
    _write_safetensors(
        ckpt,
        {
            "bits_trunc": tensors["bitstreams"][: half_bytes + 8].contiguous(),
            "bits_full": tensors["bitstreams"].contiguous(),
            "bscales": tensors["block_scales"].contiguous(),
            "scale": tensors["scale"].contiguous(),
            "rw_ok": rw,
            "rw_bad": bad_rw,
        },
    )
    m = CheckpointManifest.open(ckpt)
    trunc_slots = {
        "bitstreams": m["bits_trunc"],
        "block_scales": m["bscales"],
        "scale": m["scale"],
        "row_widths": m["rw_ok"],
    }
    bad_rw_slots = {
        "bitstreams": m["bits_full"],
        "block_scales": m["bscales"],
        "scale": m["scale"],
        "row_widths": m["rw_bad"],
    }
    trunc_host = HostParam.from_entry(QuantizedEntry(ConvRotTrellisTensor, trunc_slots, meta, (32, 128)))
    bad_rw_host = HostParam.from_entry(QuantizedEntry(ConvRotTrellisTensor, bad_rw_slots, meta, (32, 128)))

    def check_both_ranks(_rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        target = _make_meta_dtensor_param(mesh, (32, 128), (16, 128), [Shard(0)])
        with pytest.raises(ValueError, match="shorter than row_widths requires"):
            HostParam.project_dtensor(trunc_host, target)
        with pytest.raises(ValueError, match="variable-row widths"):
            HostParam.project_dtensor(bad_rw_host, target)

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        ex.run(check_both_ranks)


def test_dtensor_variable_row_trellis_shard0_reuses_one_row_widths_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    rw = torch.tensor([4, 6, 8, 10] * 8, dtype=torch.uint8)
    w = _make_trellis_weight(32, 128, block_size=16, group_size=64, row_widths=rw, seed=31)
    ref = w.dequantize()
    raw: dict[str, torch.Tensor] = {}
    _, km = _save_quant_slots("rw_snap", w, raw)
    ckpt = tmp_path / "rw_snap.safetensors"
    _write_safetensors(ckpt, raw)
    entry = _quant_entry_from_manifest(CheckpointManifest.open(ckpt), w, km)
    rw_file = cast(FileTensor, entry.storage["row_widths"])
    rw_reads: list[int] = []
    orig_read_cpu = FileTensor.read_cpu

    def counted_read_cpu(self: FileTensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self == rw_file:
            rw_reads.append(self.nbytes)
        return orig_read_cpu(self, *args, **kwargs)

    monkeypatch.setattr(FileTensor, "read_cpu", counted_read_cpu)
    with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        store = ModelStore.from_entries({"w": entry})
        store.schema()
    assert not buf_reads and not dir_reads and not rw_reads

    def run_rank(rank: int) -> int:
        mesh = DeviceMesh("cpu", [0, 1])
        shell = nn.Module()
        shell.w = _make_meta_dtensor_param(mesh, (32, 128), (16, 128), [Shard(0)])
        shell.eval().requires_grad_(False)
        off = store.bind(shell)
        try:
            host = resident_instance(off).params["w"]
            assert host.is_file_backed
            local = host.host_state.inner_state
            local_widths = dict(zip(local.meta.storage_names, local.storage, strict=True))["row_widths"]
            # Projection retains a CPU slice of the shared snapshot for leases, staging, and CPU use.
            assert type(local_widths) is torch.Tensor
            assert torch.equal(local_widths, rw[rank * 16 : (rank + 1) * 16])
            assert any(src is local_widths for src in host.storage_tensors())
            with activated_model(off, "cpu") as active:
                local_weight = active.w.to_local()
                assert local_weight.row_widths.data_ptr() == local_widths.data_ptr()
                torch.testing.assert_close(
                    local_weight.dequantize(), ref[rank * 16 : (rank + 1) * 16], rtol=0, atol=0
                )
            return local_widths.untyped_storage().data_ptr()
        finally:
            off.deactivate()

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        first = ex.run(run_rank)
        second = ex.run(run_rank)
    # Both ranks and both binds slice one owned snapshot read once for the shared store.
    assert len(set(first + second)) == 1
    assert len(rw_reads) == 1


def test_dtensor_nvfp4_swizzled_tail_block_shard0(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    torch.manual_seed(47)
    # 382 rows across 3 ranks -> (128, 128, 126) with offsets (0, 128, 256): exercises swizzled tail block.
    nv_tail = PiperNVFP4Tensor.from_hp(
        torch.randn(382, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    raw: dict[str, torch.Tensor] = {}
    _, km_tail = _save_quant_slots("tail", nv_tail, raw)
    ckpt = tmp_path / "tail.safetensors"
    _write_safetensors(ckpt, raw)
    m_tail = CheckpointManifest.open(ckpt)
    st_tail = ModelStore.from_entries({"tail": _quant_entry_from_manifest(m_tail, nv_tail, km_tail)})
    tail_ref = nv_tail.dequantize()

    def check_tail(_rank: int) -> None:
        mesh3 = DeviceMesh("cpu", [0, 1, 2])
        lshape, offs = _local_shape_for_mesh((382, 128), mesh3, [Shard(0)])
        sh = nn.Module()
        sh.tail = _make_meta_dtensor_param(mesh3, (382, 128), lshape, [Shard(0)])
        sh.eval().requires_grad_(False)
        off = st_tail.bind(sh)
        try:
            with activated_model(off, "cpu") as act:
                exp_tail = tail_ref[offs[0] : offs[0] + lshape[0]]
                torch.testing.assert_close(act.tail.to_local().dequantize(), exp_tail, rtol=0, atol=0)
        finally:
            off.deactivate()

    with ParallelExecutor(["cpu"] * 3) as ex3:
        ex3.run(check_tail)


def test_dtensor_nvfp4_per_expert_scale_scalar_and_misaligned_precedence(tmp_path: Path) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Replicate, Shard

    torch.manual_seed(48)
    moe_base = PiperNVFP4Tensor.from_hp(
        torch.randn(4, 128, 128, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )
    moe_tensors, moe_meta = moe_base.as_storage()
    moe_tensors["per_tensor_scale"] = torch.tensor([[[1.2]], [[0.8]], [[1.5]], [[0.9]]], dtype=torch.float32)
    nv_moe_3d_scale = PiperNVFP4Tensor.from_storage(moe_tensors, moe_meta)
    nv_cr_tmp = PiperNVFP4Tensor.from_hp(
        torch.randn(128, 256, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=False,
        act_quant=None,
    )
    cr_nv = ConvRotNVFP4Tensor.from_quantized(
        nv_cr_tmp.qdata,
        nv_cr_tmp.scale,
        group_size=256,
        logical_dtype=nv_cr_tmp.dtype,
        per_tensor_scale=nv_cr_tmp.per_tensor_scale,
        is_swizzled_scales=False,
        act_quant=nv_cr_tmp.act_quant,
        high_first=nv_cr_tmp.high_first,
    )
    scalar = torch.tensor(3.5, dtype=torch.bfloat16)

    raw: dict[str, torch.Tensor] = {"scalar": scalar}
    _, km_moe = _save_quant_slots("moe3d", nv_moe_3d_scale, raw)
    _, km_crnv = _save_quant_slots("crnv", cr_nv, raw)
    ckpt = tmp_path / "moe_scalar.safetensors"
    _write_safetensors(ckpt, raw)
    m = CheckpointManifest.open(ckpt)

    st_main = ModelStore.from_entries({
        "moe": _quant_entry_from_manifest(m, nv_moe_3d_scale, km_moe),
        "scalar": m["scalar"],
    })
    crnv_host = HostParam.from_entry(_quant_entry_from_manifest(m, cr_nv, km_crnv))
    moe_ref = nv_moe_3d_scale.dequantize()

    def check_rank2(rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        sh = nn.Module()
        sh.moe = _make_meta_dtensor_param(mesh, (4, 128, 128), (2, 128, 128), [Shard(0)])
        sh.scalar = _make_meta_dtensor_param(mesh, (), (), [Replicate()])
        sh.eval().requires_grad_(False)
        off = st_main.bind(sh)
        try:
            with activated_model(off, "cpu") as act:
                exp_moe = moe_ref[rank * 2 : (rank + 1) * 2]
                torch.testing.assert_close(act.moe.to_local().dequantize(), exp_moe, rtol=0, atol=0)
                torch.testing.assert_close(act.scalar.to_local(), scalar, rtol=0, atol=0)
        finally:
            off.deactivate()

        with pytest.raises(ValueError, match="rotation group_size"):
            HostParam.project_dtensor(
                crnv_host,
                _make_meta_dtensor_param(mesh, (128, 256), (128, 128), [Shard(1)]),
            )

    with ParallelExecutor(["cpu", "cpu"]) as ex:
        ex.run(check_rank2)


def test_dtensor_file_cpu_activation_mid_install_read_error_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DTENSOR_AVAILABLE:
        pytest.skip("DTensor required")
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    ckpt = tmp_path / "rb.safetensors"
    _write_safetensors(
        ckpt,
        {"p0": torch.randn(16, 16, dtype=torch.bfloat16), "p1": torch.randn(16, 16, dtype=torch.bfloat16)},
    )
    m = CheckpointManifest.open(ckpt)
    st_rb = ModelStore.from_entries({"p0": m["p0"], "p1": m["p1"]})

    orig_read = file_tensor_module._read_opened_exact
    calls = 0

    def fail_second(handle: Any, offset: int, dest: memoryview) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError("injected dtensor cpu read failure")
        orig_read(handle, offset, dest)

    def check_rollback(rank: int) -> None:
        mesh = DeviceMesh("cpu", [0, 1])
        sh = nn.Module()
        sh.p0 = _make_meta_dtensor_param(mesh, (16, 16), (8, 16), [Shard(0)])
        sh.p1 = _make_meta_dtensor_param(mesh, (16, 16), (8, 16), [Shard(0)])
        sh.eval().requires_grad_(False)
        off = st_rb.bind(sh)
        try:
            if rank == 0:
                with pytest.raises(OSError, match="injected dtensor cpu read failure"):
                    off.activate("cpu")
                assert sh.p0.to_local().is_meta and sh.p1.to_local().is_meta
        finally:
            off.deactivate()

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", fail_second)
    with ParallelExecutor(["cpu", "cpu"]) as ex:
        ex.run(check_rollback)

