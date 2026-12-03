"""Integration tests for handle-free ``Adapter.from_state_dict()`` and ``FileBackedTensor`` update staging."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from torch import nn

import piper_offload._pin_stores as pin_stores_module
import piper_offload.adapter as adapter_module
import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    Adapter,
    AdapterSpec,
    FileBackedTensor,
    LazyStateDict,
    ModelOffloader,
    ModelStore,
    OffloadConfig,
    QuantizedCheckpointTensor,
    StateDictValue,
    host_pin_manager,
)
from piper_offload._host_weights import (
    compute_dtype,
    is_file_backed,
    make_cpu_param,
)
from piper_offload._merge import MergeOp, _copy_host_to_gpu, plan_activation_overrides
from tests.conftest import activated_model
from tests.test_checkpoint import _write as _write_safetensors

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
_GGUF_FIXTURE = Path(__file__).with_name("fixtures") / "gguf" / "weights.gguf"


def _supports_triton_trellis() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from piper_kernels.weights.trellis import TrellisLayout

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


def _make_trellis_param(rows: int = 32, cols: int = 64, *, seed: int = 13) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    block_size, group_size = 64, 64
    blocks = cols // block_size
    rw = torch.tensor([16 if idx % 2 == 0 else 24 for idx in range(rows)], dtype=torch.int32)
    ro = torch.zeros(rows + 1, dtype=torch.int32)
    torch.cumsum(rw, dim=0, out=ro[1:])
    bitstreams = torch.randint(0, 256, (int(ro[-1].item()) * blocks,), dtype=torch.uint8, generator=gen)
    codes = torch.randint(0x20, 0x80, (rows, blocks), dtype=torch.uint8, generator=gen)
    scale = torch.rand(rows, 1, generator=gen) * 1e-3 + 1e-4
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        codes,
        scale,
        block_size=block_size,
        group_size=group_size,
        row_offsets=ro,
    )


@dataclass
class _AdapterDiskFixture:
    base_state_dict: LazyStateDict
    adapter_state_dict: LazyStateDict
    gguf_state_dict: LazyStateDict
    base_dense: torch.Tensor
    bcast_base: torch.Tensor
    opt_dense: torch.Tensor
    opt_cr: ConvRotInt8Tensor
    opt_trellis: ConvRotTrellisTensor
    lora1_a: torch.Tensor
    lora1_b: torch.Tensor
    lora2_a: torch.Tensor
    lora2_b: torch.Tensor
    bcast_a: torch.Tensor
    bcast_b: torch.Tensor
    dense1: torch.Tensor
    bcast_dense: torch.Tensor
    opt_lora_a: torch.Tensor
    opt_lora_b: torch.Tensor
    alpha1: torch.Tensor
    alpha2_i64: torch.Tensor


def _build_disk_fixture(tmp_path: Path) -> _AdapterDiskFixture:
    torch.manual_seed(21)
    base_dense = torch.randn(32, 64, dtype=torch.bfloat16)
    bcast_base = torch.randn(3, 32, 64, dtype=torch.bfloat16)
    opt_dense = torch.randn(32, 64, dtype=torch.bfloat16)
    opt_cr = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16), group_size=64)
    opt_trellis = _make_trellis_param(64, 64, seed=22)

    base_path = tmp_path / "base.safetensors"
    _write_safetensors(base_path, {"base.weight": base_dense, "bcast.weight": bcast_base})

    lora1_a = torch.randn(2, 64, dtype=torch.bfloat16) * 0.05
    lora1_b = torch.randn(32, 2, dtype=torch.bfloat16) * 0.05
    lora2_a = torch.randn(3, 64, dtype=torch.bfloat16) * 0.04
    lora2_b = torch.randn(32, 3, dtype=torch.bfloat16) * 0.04
    bcast_a = torch.randn(2, 1, dtype=torch.bfloat16) * 0.05
    bcast_b = torch.randn(1, 2, dtype=torch.bfloat16) * 0.05
    dense1 = torch.randn(32, 64, dtype=torch.bfloat16) * 0.02
    bcast_dense = torch.randn(1, 64, dtype=torch.bfloat16) * 0.02
    opt_lora_a = torch.randn(2, 64, dtype=torch.bfloat16) * 0.03
    opt_lora_b = torch.randn(32, 2, dtype=torch.bfloat16) * 0.03
    alpha1 = torch.tensor(4.0, dtype=torch.float32)
    alpha2_i64 = torch.tensor(6, dtype=torch.int64)

    cr_tensors, _ = opt_cr.as_storage()
    adapter_raw: dict[str, torch.Tensor] = {
        "l1.a": lora1_a,
        "l1.b": lora1_b,
        "l1.alpha": alpha1,
        "l1.dense": dense1,
        "l2.a": lora2_a,
        "l2.b": lora2_b,
        "l2.alpha": alpha2_i64,
        "bcast.a": bcast_a,
        "bcast.b": bcast_b,
        "bcast.dense": bcast_dense,
        "opt.dense": opt_dense,
        "opt.lora_a": opt_lora_a,
        "opt.lora_b": opt_lora_b,
        "opt_tr.bits": opt_trellis.bitstreams,
        "opt_tr.bscales": opt_trellis.block_scales,
        "opt_tr.scale": opt_trellis.scale,
        "vec2": torch.tensor([1.0, 2.0], dtype=torch.float32),
        "bad_u8": torch.ones((4, 4), dtype=torch.uint8),
        "bad_bool": torch.tensor(True),
        "bad_inf": torch.tensor(float("inf"), dtype=torch.float32),
    }
    assert opt_trellis.row_offsets is not None
    adapter_raw["opt_tr.ro"] = opt_trellis.row_offsets
    for slot_name, tensor in cr_tensors.items():
        adapter_raw[f"opt_cr.{slot_name}"] = tensor

    adapter_path = tmp_path / "adapter.safetensors"
    _write_safetensors(adapter_path, adapter_raw)
    gguf_path = tmp_path / "weights.gguf"
    gguf_path.write_bytes(_GGUF_FIXTURE.read_bytes())

    return _AdapterDiskFixture(
        base_state_dict=LazyStateDict.open(base_path),
        adapter_state_dict=LazyStateDict.open(adapter_path),
        gguf_state_dict=LazyStateDict.open(gguf_path),
        base_dense=base_dense,
        bcast_base=bcast_base,
        opt_dense=opt_dense,
        opt_cr=opt_cr,
        opt_trellis=opt_trellis,
        lora1_a=lora1_a,
        lora1_b=lora1_b,
        lora2_a=lora2_a,
        lora2_b=lora2_b,
        bcast_a=bcast_a,
        bcast_b=bcast_b,
        dense1=dense1,
        bcast_dense=bcast_dense,
        opt_lora_a=opt_lora_a,
        opt_lora_b=opt_lora_b,
        alpha1=alpha1,
        alpha2_i64=alpha2_i64,
    )


def _cr_entry_from_state_dict(fix: _AdapterDiskFixture) -> QuantizedCheckpointTensor:
    tensors, meta = fix.opt_cr.as_storage()
    storage: dict[str, FileBackedTensor | torch.Tensor] = {
        slot: cast(FileBackedTensor, fix.adapter_state_dict[f"opt_cr.{slot}"])
        for slot in tensors
    }
    return QuantizedCheckpointTensor(ConvRotInt8Tensor, storage, meta, tuple(fix.opt_cr.shape))


def _trellis_entry_from_state_dict(fix: _AdapterDiskFixture) -> QuantizedCheckpointTensor:
    am = fix.adapter_state_dict
    return QuantizedCheckpointTensor(
        ConvRotTrellisTensor,
        storage={
            "bitstreams": cast(FileBackedTensor, am["opt_tr.bits"]),
            "block_scales": cast(FileBackedTensor, am["opt_tr.bscales"]),
            "scale": cast(FileBackedTensor, am["opt_tr.scale"]),
            "row_offsets": cast(FileBackedTensor, am["opt_tr.ro"]),
        },
        metadata={
            "block_size": fix.opt_trellis.block_size,
            "group_size": fix.opt_trellis.group_size,
            "dtype": fix.opt_trellis.dtype,
        },
        active_type=ConvRotInt8Tensor,
    )


def _assert_invalid_entries_fail_without_disk_reads(
    monkeypatch: pytest.MonkeyPatch,
    fix: _AdapterDiskFixture,
) -> None:
    am = fix.adapter_state_dict
    alpha_ref = cast(FileBackedTensor, am["l1.alpha"]).file_ref
    complex_alpha = FileBackedTensor(alpha_ref, 0, torch.complex64, (1,))

    bad_cases: list[tuple[type[Exception], str, Any, torch.dtype | None]] = [
        (TypeError, "mapping", ["not-a-mapping"], None),
        (TypeError, "keys must be strings", {1: cast(FileBackedTensor, am["opt.dense"])}, None),
        (ValueError, "no targets", {}, None),
        (ValueError, "Unpaired", {"x.lora_A.weight": am["l1.a"]}, None),
        (ValueError, "without a factor pair", {"x.alpha": am["l1.alpha"]}, None),
        (
            ValueError,
            "must be a scalar",
            {"x.lora_A.weight": am["l1.a"], "x.lora_B.weight": am["l1.b"], "x.alpha": am["vec2"]},
            None,
        ),
        (
            ValueError,
            "real scalar",
            {"x.lora_A.weight": am["l1.a"], "x.lora_B.weight": am["l1.b"], "x.alpha": am["bad_bool"]},
            None,
        ),
        (
            ValueError,
            "real scalar",
            {"x.lora_A.weight": am["l1.a"], "x.lora_B.weight": am["l1.b"], "x.alpha": complex_alpha},
            None,
        ),
        (
            ValueError,
            "rank-0",
            {
                "x.lora_A.weight": torch.zeros((0, 64), dtype=torch.bfloat16),
                "x.lora_B.weight": torch.zeros((32, 0), dtype=torch.bfloat16),
                "x.alpha": am["l1.alpha"],
            },
            None,
        ),
        (
            ValueError,
            "Cannot cast FileBackedTensor",
            {"x.lora_A.weight": am["l1.a"], "x.lora_B.weight": am["l1.b"]},
            torch.float16,
        ),
        (ValueError, "Cannot cast FileBackedTensor", {"x.weight": am["opt.dense"]}, torch.float16),
        (ValueError, "floating-point", {"x.weight": am["bad_u8"]}, None),
    ]
    with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        for exc_type, match, payload, dt in bad_cases:
            with pytest.raises(exc_type, match=match):
                Adapter.from_state_dict(payload, dtype=dt)
    assert not buf_reads and not dir_reads

    with pytest.raises(ValueError, match="finite"):
        Adapter.from_state_dict({
            "x.lora_A.weight": am["l1.a"],
            "x.lora_B.weight": am["l1.b"],
            "x.alpha": am["bad_inf"],
        })


def test_adapter_from_state_dict_validation_and_bounded_alpha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _build_disk_fixture(tmp_path)
    _assert_invalid_entries_fail_without_disk_reads(monkeypatch, fix)

    am = fix.adapter_state_dict
    cr_entry = _cr_entry_from_state_dict(fix)
    tr_entry = _trellis_entry_from_state_dict(fix)
    gg_entry = cast(QuantizedCheckpointTensor, fix.gguf_state_dict["weight"])
    entries: dict[str, StateDictValue] = {
        "base.lora_A.weight": cast(FileBackedTensor, am["l1.a"]),
        "base.lora_B.weight": cast(FileBackedTensor, am["l1.b"]),
        "base.alpha": cast(FileBackedTensor, am["l1.alpha"]),
        "base.weight": cast(FileBackedTensor, am["l1.dense"]),
        "bcast.lora_A.weight": cast(FileBackedTensor, am["bcast.a"]),
        "bcast.lora_B.weight": cast(FileBackedTensor, am["bcast.b"]),
        "bcast.alpha": cast(FileBackedTensor, am["l2.alpha"]),
        "opt_dense.weight": cast(FileBackedTensor, am["opt.dense"]),
        "opt_cr.weight": cr_entry,
        "opt_tr.weight": tr_entry,
        "opt_gg.weight": gg_entry,
    }
    with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        adapter = Adapter.from_state_dict(entries, allow_partial_targets=True)

    assert sorted(buf_reads) == [4, 8]
    assert not dir_reads
    assert adapter.allow_partial_targets is True
    expected_bytes = (
        cast(FileBackedTensor, am["l1.a"]).nbytes
        + cast(FileBackedTensor, am["l1.b"]).nbytes
        + cast(FileBackedTensor, am["l1.dense"]).nbytes
        + cast(FileBackedTensor, am["bcast.a"]).nbytes
        + cast(FileBackedTensor, am["bcast.b"]).nbytes
        + cast(FileBackedTensor, am["opt.dense"]).nbytes
        + cr_entry.nbytes
        + tr_entry.nbytes
        + gg_entry.nbytes
    )
    assert adapter.cache_bytes == expected_bytes


def test_from_state_dict_rejects_invalid_in_memory_before_alpha_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _build_disk_fixture(tmp_path)
    am = fix.adapter_state_dict
    first_target: dict[str, StateDictValue] = {
        "a.lora_A.weight": cast(FileBackedTensor, am["l1.a"]),
        "a.lora_B.weight": cast(FileBackedTensor, am["l1.b"]),
        "a.alpha": cast(FileBackedTensor, am["l1.alpha"]),
    }
    sparse_scalar = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (1,))
    sparse_mat = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
    wrapped_cr = nn.Parameter(fix.opt_cr, requires_grad=False)

    cases: list[tuple[str, dict[str, StateDictValue], torch.dtype | None]] = [
        (
            "finite",
            {
                **first_target,
                "z.lora_A.weight": fix.lora2_a,
                "z.lora_B.weight": fix.lora2_b,
                "z.alpha": torch.tensor(float("inf")),
            },
            None,
        ),
        (
            "finite",
            {
                **first_target,
                "z.lora_A.weight": fix.lora2_a,
                "z.lora_B.weight": fix.lora2_b,
                "z.alpha": torch.tensor(float("nan")),
            },
            None,
        ),
        (
            "strided",
            {
                **first_target,
                "z.lora_A.weight": fix.lora2_a,
                "z.lora_B.weight": fix.lora2_b,
                "z.alpha": sparse_scalar,
            },
            None,
        ),
        (
            "plain torch.Tensor",
            {
                **first_target,
                "z.lora_A.weight": fix.lora2_a,
                "z.lora_B.weight": fix.lora2_b,
                "z.alpha": wrapped_cr,
            },
            None,
        ),
        ("strided", {**first_target, "z.weight": sparse_mat}, None),
        (
            "cannot cast",
            {
                "a.lora_A.weight": fix.lora1_a,
                "a.lora_B.weight": fix.lora1_b,
                "a.alpha": cast(FileBackedTensor, am["l1.alpha"]),
                "z.weight": wrapped_cr,
            },
            torch.float32,
        ),
    ]
    with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        for match, payload, dt in cases:
            with pytest.raises(ValueError, match=match):
                Adapter.from_state_dict(payload, dtype=dt)
    assert not buf_reads and not dir_reads


def test_adapter_capture_does_not_mutate_caller_parameter(tmp_path: Path) -> None:
    fix = _build_disk_fixture(tmp_path)
    noncontig = torch.randn(4, 3, dtype=torch.float32).t()
    p_nc = nn.Parameter(noncontig, requires_grad=False)
    orig_stride = p_nc.stride()
    orig_ptr = p_nc.data_ptr()

    ad_nc = Adapter.from_state_dict({"w": p_nc})
    assert p_nc.stride() == orig_stride
    assert p_nc.data_ptr() == orig_ptr
    assert ad_nc.targets["w"].dense is not None
    torch.testing.assert_close(make_cpu_param(ad_nc.targets["w"].dense).data, noncontig.contiguous())

    sparse_mat = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
    with pytest.raises(ValueError, match="strided"):
        Adapter.from_state_dict({"a.weight": p_nc, "z.weight": sparse_mat})
    assert p_nc.stride() == orig_stride
    assert p_nc.data_ptr() == orig_ptr

    p_contig = nn.Parameter(torch.randn(4, 3, dtype=torch.float32), requires_grad=False)
    contig_ptr = p_contig.data_ptr()
    ad_contig = Adapter.from_state_dict({"w": p_contig})
    assert p_contig.data_ptr() == contig_ptr
    assert ad_contig.targets["w"].dense is not None
    assert make_cpu_param(ad_contig.targets["w"].dense).data_ptr() == contig_ptr

    p_cr = nn.Parameter(fix.opt_cr, requires_grad=False)
    ad_cr = Adapter.from_state_dict({"w": p_cr})
    assert ad_cr.targets["w"].dense is not None
    assert isinstance(make_cpu_param(ad_cr.targets["w"].dense).data, ConvRotInt8Tensor)

    with pytest.raises(ValueError, match="floating-point"):
        Adapter.from_state_dict({"w": torch.randn(4, 4, dtype=torch.float32)}, dtype=torch.int32)

    if torch.cuda.is_available():
        p_cuda = nn.Parameter(torch.randn(4, 3, device="cuda", dtype=torch.bfloat16), requires_grad=False)
        cuda_ptr = p_cuda.data_ptr()
        ad_cuda = Adapter.from_state_dict({"w": p_cuda})
        assert p_cuda.device.type == "cuda"
        assert p_cuda.data_ptr() == cuda_ptr
        assert ad_cuda.targets["w"].dense is not None
        torch.testing.assert_close(make_cpu_param(ad_cuda.targets["w"].dense).data, p_cuda.data.cpu())


class _ActivationHostBlock(nn.Module):
    def __init__(
        self,
        *,
        base_w: torch.Tensor | None = None,
        bcast_w: torch.Tensor | None = None,
        opt_dense_w: torch.Tensor | None = None,
        opt_cr_w: Any | None = None,
        opt_gg_w: Any | None = None,
        meta: bool,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(64, 32, bias=False).requires_grad_(False)
        self.base.weight = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta") if meta else cast(torch.Tensor, base_w),
            requires_grad=False,
        )
        self.bcast = nn.Module()
        self.bcast.weight = nn.Parameter(
            torch.empty((3, 32, 64), dtype=torch.bfloat16, device="meta") if meta else cast(torch.Tensor, bcast_w),
            requires_grad=False,
        )
        self.opt_dense = nn.Linear(64, 32, bias=False).requires_grad_(False)
        self.opt_dense.weight = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta") if meta else cast(torch.Tensor, opt_dense_w),
            requires_grad=False,
        )
        self.opt_cr = nn.Linear(64, 32, bias=False).requires_grad_(False)
        self.opt_cr.weight = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta") if meta else cast(Any, opt_cr_w),
            requires_grad=False,
        )
        self.opt_gg = nn.Linear(64, 64, bias=False).requires_grad_(False)
        self.opt_gg.weight = nn.Parameter(
            torch.empty((64, 64), dtype=torch.bfloat16, device="meta") if meta else cast(Any, opt_gg_w),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            self.base(x),
            F.linear(x, self.bcast.weight[0] + self.bcast.weight[1] + self.bcast.weight[2]),
            self.opt_dense(x),
            self.opt_cr(x),
            self.opt_gg(x),
        )


def _make_top_activation_model(*, fix: _AdapterDiskFixture, meta: bool) -> nn.Module:
    root = nn.Module()
    root.unit = _ActivationHostBlock(
        base_w=None if meta else fix.base_dense.clone(),
        bcast_w=None if meta else fix.bcast_base.clone(),
        opt_dense_w=torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
        opt_cr_w=torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
        opt_gg_w=torch.empty((64, 64), dtype=torch.bfloat16, device="meta"),
        meta=meta,
    )
    return root.eval().requires_grad_(False)


@CUDA
@pytest.mark.parametrize("streamed", [False, True], ids=["resident", "streamed"])
def test_file_adapter_cuda_activation_resident_and_streamed(
    tmp_path: Path,
    streamed: bool,
) -> None:
    fix = _build_disk_fixture(tmp_path)
    bm, am = fix.base_state_dict, fix.adapter_state_dict
    gg_entry = cast(QuantizedCheckpointTensor, fix.gguf_state_dict["weight"])
    gg_ram = gg_entry.read_cpu(max_bytes=None)
    cr_entry = _cr_entry_from_state_dict(fix)

    file_store = ModelStore.from_state_dict({
        "unit.base.weight": bm["base.weight"],
        "unit.bcast.weight": bm["bcast.weight"],
        "unit.opt_dense.weight": torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
        "unit.opt_cr.weight": torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
        "unit.opt_gg.weight": torch.empty((64, 64), dtype=torch.bfloat16, device="meta"),
    })
    cfg = OffloadConfig(offload_paths=("unit",) if streamed else ())
    off_file = file_store.bind(_make_top_activation_model(fix=fix, meta=True), cfg)
    off_ram = ModelStore.from_module(_make_top_activation_model(fix=fix, meta=False)).bind(
        _make_top_activation_model(fix=fix, meta=True), cfg
    )

    ad_file_1 = Adapter.from_state_dict({
        "unit.base.lora_A.weight": cast(FileBackedTensor, am["l1.a"]),
        "unit.base.lora_B.weight": cast(FileBackedTensor, am["l1.b"]),
        "unit.base.alpha": cast(FileBackedTensor, am["l1.alpha"]),
        "unit.base.weight": cast(FileBackedTensor, am["l1.dense"]),
        "unit.opt_dense.weight": cast(FileBackedTensor, am["opt.dense"]),
        "unit.opt_cr.weight": cr_entry,
        "unit.opt_gg.weight": gg_entry,
    })
    ad_file_2 = Adapter.from_state_dict({
        "unit.base.lora_A.weight": cast(FileBackedTensor, am["l2.a"]),
        "unit.base.lora_B.weight": cast(FileBackedTensor, am["l2.b"]),
        "unit.base.alpha": cast(FileBackedTensor, am["l2.alpha"]),
        "unit.opt_cr.lora_A.weight": cast(FileBackedTensor, am["opt.lora_a"]),
        "unit.opt_cr.lora_B.weight": cast(FileBackedTensor, am["opt.lora_b"]),
    })
    ad_file_bcast = Adapter.from_state_dict({
        "unit.bcast.lora_A.weight": cast(FileBackedTensor, am["bcast.a"]),
        "unit.bcast.lora_B.weight": cast(FileBackedTensor, am["bcast.b"]),
        "unit.bcast.alpha": torch.tensor(6.0),
        "unit.bcast.weight": cast(FileBackedTensor, am["bcast.dense"]),
    })

    ad_ram_1 = Adapter.from_state_dict({
        "unit.base.lora_A.weight": fix.lora1_a,
        "unit.base.lora_B.weight": fix.lora1_b,
        "unit.base.alpha": fix.alpha1,
        "unit.base.weight": fix.dense1,
        "unit.opt_dense.weight": fix.opt_dense,
        "unit.opt_cr.weight": fix.opt_cr,
        "unit.opt_gg.weight": gg_ram,
    })
    ad_ram_2 = Adapter.from_state_dict({
        "unit.base.lora_A.weight": fix.lora2_a,
        "unit.base.lora_B.weight": fix.lora2_b,
        "unit.base.alpha": fix.alpha2_i64,
        "unit.opt_cr.lora_A.weight": fix.opt_lora_a,
        "unit.opt_cr.lora_B.weight": fix.opt_lora_b,
    })
    ad_ram_bcast = Adapter.from_state_dict({
        "unit.bcast.lora_A.weight": fix.bcast_a,
        "unit.bcast.lora_B.weight": fix.bcast_b,
        "unit.bcast.alpha": torch.tensor(6.0),
        "unit.bcast.weight": fix.bcast_dense,
    })

    d2 = ad_file_2.targets["unit.base.weight"]
    assert d2.lora_a is not None and d2.lora_b is not None
    lora_t = MergeOp(loras=[(d2.lora_a, d2.lora_b, 0.5 * d2.lora_scale)])
    lora_t.validate(off_file._partition.host_params()["unit.base.weight"])
    assert any(isinstance(src, FileBackedTensor) for src in lora_t.storage_tensors())

    dense_delta = ad_file_1.targets["unit.base.weight"].dense
    assert isinstance(dense_delta, FileBackedTensor)
    dense_t = MergeOp(
        denses=[(dense_delta, 0.75)],
        beta=1.0,
        stochastic_rounding=False,
        target_key="unit.base.weight",
    )
    dense_t.validate(off_file._partition.host_params()["unit.base.weight"])
    assert any(isinstance(src, FileBackedTensor) for src in dense_t.storage_tensors())

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    try:
        with (
            activated_model(
                off_file,
                "cuda",
                adapters=[ad_file_1, ad_file_2, ad_file_bcast],
                adapter_strengths=[0.75, 0.5, 1.0],
                stochastic_rounding=False,
            ) as mf,
            activated_model(
                off_ram,
                "cuda",
                adapters=[ad_ram_1, ad_ram_2, ad_ram_bcast],
                adapter_strengths=[0.75, 0.5, 1.0],
                stochastic_rounding=False,
            ) as mr,
            torch.inference_mode(),
        ):
            for out_f, out_r in zip(mf.unit(x), mr.unit(x), strict=True):
                torch.testing.assert_close(out_f, out_r, rtol=0, atol=0)
        assert off_file.model.unit.base.weight.is_meta
        assert off_file.model.unit.opt_cr.weight.is_meta
    finally:
        off_file.deactivate()
        off_ram.deactivate()


@TRELLIS_CUDA
def test_file_adapter_trellis_entry_value_cuda(tmp_path: Path) -> None:
    fix = _build_disk_fixture(tmp_path)
    tr_entry = _trellis_entry_from_state_dict(fix)

    def make_shell(meta: bool, weight: Any = None) -> nn.Module:
        m = nn.Linear(64, 64, bias=False).requires_grad_(False)
        m.weight = nn.Parameter(
            torch.empty((64, 64), dtype=torch.bfloat16, device="meta") if meta else weight,
            requires_grad=False,
        )
        return m

    meta_map = {"weight": torch.empty((64, 64), dtype=torch.bfloat16, device="meta")}
    off_file = ModelStore.from_state_dict(meta_map).bind(make_shell(meta=True), OffloadConfig())
    off_ram = ModelStore.from_state_dict(meta_map).bind(make_shell(meta=True), OffloadConfig())

    ad_file = Adapter.from_state_dict({"weight": tr_entry})
    tr_tensors, tr_meta = fix.opt_trellis.as_storage()
    ad_ram = Adapter.from_state_dict(
        {"weight": QuantizedCheckpointTensor(
            ConvRotTrellisTensor, tr_tensors, dict(tr_meta), active_type=ConvRotInt8Tensor,
        )}
    )
    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    try:
        with (
            activated_model(off_file, "cuda", adapters=[ad_file], stochastic_rounding=False) as mf,
            activated_model(off_ram, "cuda", adapters=[ad_ram], stochastic_rounding=False) as mr,
            torch.inference_mode(),
        ):
            torch.testing.assert_close(mf(x), mr(x), rtol=0, atol=0)
    finally:
        off_file.deactivate()
        off_ram.deactivate()


@CUDA
def test_file_adapter_multifactor_broadcast_and_fp32_to_bf16(tmp_path: Path) -> None:
    torch.manual_seed(31)
    base_w = torch.randn(32, 64, dtype=torch.bfloat16)
    full_a = torch.randn(2, 64, dtype=torch.float32) * 0.05
    full_b = torch.randn(32, 2, dtype=torch.float32) * 0.05
    sing_a = torch.randn(2, 1, dtype=torch.float32) * 0.05
    sing_b = torch.randn(1, 2, dtype=torch.float32) * 0.05
    bcast_d = torch.randn(1, 64, dtype=torch.float32) * 0.02

    path = tmp_path / "fp32_bcast.safetensors"
    _write_safetensors(
        path,
        {"full.a": full_a, "full.b": full_b, "sing.a": sing_a, "sing.b": sing_b, "bcast.d": bcast_d},
    )
    am = LazyStateDict.open(path)

    staged = torch.empty((16, 2), dtype=torch.bfloat16, device=torch.device("cpu"))
    _copy_host_to_gpu(staged, cast(FileBackedTensor, am["sing.b"]))
    assert staged.is_contiguous() and tuple(staged.shape) == (16, 2)
    torch.testing.assert_close(staged, sing_b.to(torch.bfloat16).expand(16, 2), rtol=0, atol=0)

    ad_f1 = Adapter.from_state_dict({
        "w.lora_A.weight": cast(FileBackedTensor, am["full.a"]),
        "w.lora_B.weight": cast(FileBackedTensor, am["full.b"]),
    })
    ad_f2 = Adapter.from_state_dict({
        "w.lora_A.weight": cast(FileBackedTensor, am["sing.a"]),
        "w.lora_B.weight": cast(FileBackedTensor, am["sing.b"]),
        "w.weight": cast(FileBackedTensor, am["bcast.d"]),
    })
    ad_r1 = Adapter.from_state_dict({"w.lora_A.weight": full_a, "w.lora_B.weight": full_b})
    ad_r2 = Adapter.from_state_dict({"w.lora_A.weight": sing_a, "w.lora_B.weight": sing_b, "w.weight": bcast_d})

    def make_offloader() -> ModelOffloader:
        m = nn.Module()
        m.w = nn.Module()
        m.w.weight = nn.Parameter(base_w.clone(), requires_grad=False)
        return ModelOffloader.from_module(m.eval().requires_grad_(False))

    off_f, off_r = make_offloader(), make_offloader()
    with (
        activated_model(
            off_f, "cuda", adapters=[ad_f1, ad_f2], adapter_strengths=[0.75, 0.5], stochastic_rounding=False
        ) as mf,
        activated_model(
            off_r, "cuda", adapters=[ad_r1, ad_r2], adapter_strengths=[0.75, 0.5], stochastic_rounding=False
        ) as mr,
    ):
        torch.testing.assert_close(mf.w.weight, mr.w.weight, rtol=0, atol=0)


def test_file_adapter_preflight_rejects_float8_and_direct_trellis_without_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _build_disk_fixture(tmp_path)
    am = fix.adapter_state_dict
    tr_direct = QuantizedCheckpointTensor(
        ConvRotTrellisTensor,
        {
            "bitstreams": cast(FileBackedTensor, am["opt_tr.bits"]),
            "block_scales": cast(FileBackedTensor, am["opt_tr.bscales"]),
            "scale": cast(FileBackedTensor, am["opt_tr.scale"]),
            "row_offsets": cast(FileBackedTensor, am["opt_tr.ro"]),
        },
        {
            "block_size": fix.opt_trellis.block_size,
            "group_size": fix.opt_trellis.group_size,
            "dtype": fix.opt_trellis.dtype,
        },
    )
    fp8_path = tmp_path / "fp8.safetensors"
    _write_safetensors(fp8_path, {"w": torch.randn(32, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)})
    fp8_ft = cast(FileBackedTensor, LazyStateDict.open(fp8_path)["w"])

    ft_a64 = FileBackedTensor(cast(FileBackedTensor, am["l1.a"]).file_ref, 0, torch.bfloat16, (2, 64))
    ft_b64 = FileBackedTensor(cast(FileBackedTensor, am["l1.a"]).file_ref, 0, torch.bfloat16, (64, 2))
    ad_lora64 = Adapter.from_state_dict({"w.lora_A.weight": ft_a64, "w.lora_B.weight": ft_b64})
    ad_lora32 = Adapter.from_state_dict({
        "w.lora_A.weight": cast(FileBackedTensor, am["opt.lora_a"]),
        "w.lora_B.weight": cast(FileBackedTensor, am["opt.lora_b"]),
    })

    with _spy_disk_reads(monkeypatch) as (buf_reads, dir_reads):
        with pytest.raises(ValueError, match="ConvRotTrellisTensor"):
            plan_activation_overrides([(ad_lora64, 0.5)], {"w.weight": tr_direct})
        with pytest.raises(ValueError, match="float8"):
            plan_activation_overrides([(ad_lora32, 0.5)], {"w.weight": fp8_ft})
    assert not buf_reads and not dir_reads


@CUDA
def test_file_adapter_pin_leases_and_tier2a_reuse_cuda(tmp_path: Path) -> None:
    fix = _build_disk_fixture(tmp_path)
    bm, am = fix.base_state_dict, fix.adapter_state_dict
    file_store = ModelStore.from_state_dict({"unit.weight": bm["base.weight"]})
    ad_file = Adapter.from_state_dict({
        "unit.lora_A.weight": cast(FileBackedTensor, am["l1.a"]),
        "unit.lora_B.weight": cast(FileBackedTensor, am["l1.b"]),
        "unit.alpha": cast(FileBackedTensor, am["l1.alpha"]),
        "unit.weight": cast(FileBackedTensor, am["l1.dense"]),
    })

    def make_shell() -> nn.Module:
        root = nn.Module()
        root.unit = nn.Linear(64, 32, bias=False).requires_grad_(False)
        root.unit.weight = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        return root.eval().requires_grad_(False)

    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    host_pin_manager.clear()
    off_res = file_store.bind(make_shell(), OffloadConfig())
    off_stream = file_store.bind(make_shell(), OffloadConfig(offload_paths=("unit",), vram_budget_bytes=0))
    try:
        with activated_model(off_res, "cuda", adapters=[ad_file], stochastic_rounding=False) as m_res:
            out_res = m_res.unit(x).clone()
        assert host_pin_manager.stats.active_leases == 0
        assert host_pin_manager.stats.pinned_bytes == 0

        with activated_model(off_stream, "cuda", adapters=[ad_file], stochastic_rounding=False) as m_st:
            out_s1 = m_st.unit(x).clone()
            out_s2 = m_st.unit(x).clone()
            assert host_pin_manager.stats.active_leases > 0
            assert host_pin_manager.stats.pinned_bytes > 0
        assert host_pin_manager.stats.active_leases == 0
        torch.testing.assert_close(out_s1, out_res, rtol=0, atol=0)
        torch.testing.assert_close(out_s2, out_res, rtol=0, atol=0)
    finally:
        off_res.deactivate()
        off_stream.deactivate()
        host_pin_manager.clear()


def test_adapter_spec_builds_handle_free_entries_reading_only_alpha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fix = _build_disk_fixture(tmp_path)
    am = fix.adapter_state_dict
    spec = AdapterSpec(
        key="file-adapter",
        factory=lambda: {
            "base.lora_A.weight": am["l1.a"],
            "base.lora_B.weight": am["l1.b"],
            "base.alpha": am["l1.alpha"],
            "base.weight": am["l1.dense"],
            "opt.weight": am["opt.dense"],
            "ram.lora_A.weight": fix.lora2_a.float(),
            "ram.lora_B.weight": fix.lora2_b.float(),
        },
        dtype=torch.bfloat16,
    )

    with _spy_disk_reads(monkeypatch) as (buffered_reads, direct_reads):
        adapter = spec.build_store()

    assert buffered_reads == [fix.alpha1.nbytes]
    assert direct_reads == []
    assert spec.value(adapter) is adapter
    assert tuple(adapter.targets) == ("base.weight", "ram.weight", "opt.weight")
    delta = adapter.targets["base.weight"]
    assert delta.lora_a is not None and delta.lora_b is not None and delta.dense is not None
    assert delta.lora_scale == pytest.approx(float(fix.alpha1) / fix.lora1_a.shape[0])
    assert is_file_backed(delta.lora_a) and is_file_backed(delta.lora_b) and is_file_backed(delta.dense)
    ram = adapter.targets["ram.weight"]
    assert ram.lora_a is not None
    assert compute_dtype(ram.lora_a) is torch.bfloat16 and not is_file_backed(ram.lora_a)
    opt = adapter.targets["opt.weight"]
    assert opt.dense is not None and is_file_backed(opt.dense)


def test_state_dict_validates_before_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    a = torch.randn(2, 4)
    b = torch.randn(3, 2)
    dense = torch.randn(3, 4)
    value = torch.randn(5)
    state = {
        "x.lora_A.weight": a,
        "x.lora_B.weight": b,
        "x.alpha": torch.tensor(4.0),
        "y.weight": dense,
        "z.weight": value,
    }
    from_state = Adapter.from_state_dict(state, dtype=torch.float16)
    assert tuple(from_state.targets) == ("x.weight", "y.weight", "z.weight")
    tx = from_state.targets["x.weight"]
    assert tx.lora_a is not None and tx.lora_scale == 2.0
    assert compute_dtype(tx.lora_a) is torch.float16
    tz = from_state.targets["z.weight"]
    assert tz.dense is not None and compute_dtype(tz.dense) is torch.float16

    # Every target, including its in-memory alpha, validates before any target is captured.
    captured: list[object] = []
    monkeypatch.setattr(adapter_module, "_capture_target", lambda *args, **kwargs: captured.append(args))
    valid = {"x.lora_A.weight": a, "x.lora_B.weight": b}
    for bad_alpha, match in (
        (torch.tensor(2.0, requires_grad=True), "frozen"),
        (torch.tensor(True), "real scalar"),
        (torch.tensor(float("inf")), "finite"),
    ):
        with pytest.raises(ValueError, match=match):
            Adapter.from_state_dict(
                {**valid, "y.lora_A.weight": a, "y.lora_B.weight": b, "y.alpha": bad_alpha}
            )
    assert captured == []
