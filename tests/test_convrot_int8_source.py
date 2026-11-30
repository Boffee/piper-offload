"""Tests for packed scratch staging and transcode permanent-update guards."""

import pytest
import torch
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.gguf import GgufTensor

import piper_offload._host_weights as hw_mod
from piper_offload import QuantizedCheckpointTensor
from piper_offload._host_weights import (
    _bucketed_scratch_bytes,
    _stage_packed_tensors,
    alloc_gpu_target,
    capture_host_value,
    make_cpu_param,
    validate_permanent_update,
)
from piper_offload._transfer_priority import (
    _can_chunk,
    background_transfers,
    register_foreground_producer,
)
from tests.test_piper_quantized_adapter import _make_trellis_weight

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_transcoded_sources_reject_permanent_updates() -> None:
    gguf = GgufTensor.from_quantized(torch.zeros((8, 36), dtype=torch.uint8), quant_type=2)
    with pytest.raises(ValueError, match="Permanent updates to GgufTensor parameters"):
        validate_permanent_update(gguf)

    trellis = _make_trellis_weight(32, 64, block_size=16, group_size=64, seed=1)
    tensors, meta = trellis.as_storage()
    entry = QuantizedCheckpointTensor(type(trellis), tensors, meta, active_type=ConvRotInt8Tensor)
    host = capture_host_value(entry)
    with pytest.raises(ValueError, match="Permanent updates to transcoded ConvRotTrellisTensor"):
        validate_permanent_update(host)


def test_bucketed_scratch_bytes_bounds_rounding() -> None:
    assert _bucketed_scratch_bytes(0) == 0
    assert _bucketed_scratch_bytes(4096) == 4096
    two_mib = 2 * 1024 * 1024
    assert _bucketed_scratch_bytes(two_mib - 1) == two_mib - 1
    assert _bucketed_scratch_bytes(two_mib) == two_mib

    for exp in range(21, 29):
        exact = 1 << exp
        assert _bucketed_scratch_bytes(exact) == exact
        worst = exact + 1
        rounded = _bucketed_scratch_bytes(worst)
        assert rounded > worst
        assert rounded % (1024 * 1024) == 0
        assert (rounded - worst) * 8 <= max(worst, 8 * 1024 * 1024)
        if exp >= 23:
            assert (rounded - worst) * 8 < worst


def test_stage_packed_tensors_packs_aligned_views_via_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
    real_transfer = hw_mod.transfer_

    def _spy_transfer(
        dst: torch.Tensor, src: torch.Tensor, *, non_blocking: bool = False
    ) -> None:
        calls.append((dst, src, non_blocking))
        real_transfer(dst, src, non_blocking=non_blocking)

    monkeypatch.setattr(hw_mod, "transfer_", _spy_transfer)

    first = torch.arange(13, dtype=torch.uint8)
    empty = torch.empty((0, 3), dtype=torch.float32)
    second = torch.tensor([[1.25, -2.5], [3.5, 4.0]], dtype=torch.float32)

    staged = _stage_packed_tensors((first, empty, second), torch.device("cpu"), non_blocking=True)

    assert len(staged) == 3
    assert len(calls) == 3
    assert all(flag is True for _, _, flag in calls)
    assert staged[0].storage_offset() == 0
    assert staged[1].storage_offset() * staged[1].element_size() == 256
    assert staged[2].storage_offset() * staged[2].element_size() == 256
    assert staged[2].data_ptr() - staged[0].data_ptr() == 256
    assert all(view.untyped_storage()._cdata == staged[0].untyped_storage()._cdata for view in staged)
    assert all(view.is_contiguous() for view in staged)
    assert torch.equal(staged[0], first)
    assert staged[1].shape == (0, 3)
    assert staged[1].dtype is torch.float32
    assert torch.equal(staged[2], second)


def test_stage_packed_tensors_all_empty_and_rejects_non_contiguous() -> None:
    empty = _stage_packed_tensors((torch.empty(0, dtype=torch.uint8),), torch.device("cpu"))
    assert empty[0].numel() == 0

    non_contig = torch.arange(16, dtype=torch.uint8).view(4, 4).t()
    with pytest.raises(ValueError, match="contiguous"):
        _stage_packed_tensors((non_contig,), torch.device("cpu"))


def test_gpu_param_wraps_target_state() -> None:
    target = torch.zeros((4, 4), dtype=torch.float32)
    cpu_param = make_cpu_param(target)
    assert cpu_param.data.data_ptr() == target.data_ptr()
    assert not cpu_param.requires_grad

    allocated = alloc_gpu_target(target, torch.device("cpu"))
    assert allocated.param.shape == (4, 4)
    assert allocated.param.dtype is torch.float32
    assert not allocated.param.requires_grad


@CUDA
def test_stage_packed_tensors_cuda_bucketing_and_background_chunking() -> None:
    nbytes = 2 * 1024 * 1024 + 512
    host = torch.randint(0, 256, (nbytes,), dtype=torch.uint8)
    with register_foreground_producer([torch.device("cuda")]), background_transfers():
        staged = _stage_packed_tensors((host,), torch.device("cuda"), non_blocking=True)
        assert _can_chunk(staged[0], host)
        assert staged[0].untyped_storage().nbytes() >= 3 * 1024 * 1024
        torch.cuda.synchronize()
        assert torch.equal(staged[0].cpu(), host)
