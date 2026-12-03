"""Static ConvRot INT8 convolution weights retain every scale through offload."""

import pytest
import torch
from torch import nn

from piper_offload._host_weights import (
    alloc_gpu_target,
    capture_host_param,
    copy_to_gpu,
    make_cpu_param,
    merge_capabilities,
    storage_sources,
    target_layout,
    tensor_id,
    weight_cache_bytes,
)
from piper_offload._merge import MergeOp

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _convrot_cls():
    return pytest.importorskip("piper_kernels.weights").ConvRotInt8Tensor


class TestConv3dWeight:
    def _weight(self):
        return _convrot_cls().from_hp(
            torch.randn(8, 64, 3, 3, 3, dtype=torch.float16) * 0.02,
            group_size=64,
            act_per_tensor_scale=torch.tensor(0.02),
        )

    def test_mmap_capture_keeps_all_storage_and_counts_activation_scale(self, tmp_path):
        weight = self._weight()
        path = tmp_path / "weight.pt"
        torch.save(weight, path)
        with torch.serialization.safe_globals([_convrot_cls()]):
            loaded = torch.load(path, weights_only=True, mmap=True)
        host = capture_host_param(nn.Parameter(loaded, requires_grad=False))
        restored = make_cpu_param(host)
        assert tuple(restored.shape) == (8, 64, 3, 3, 3)
        assert weight_cache_bytes(host) == loaded.qdata.nbytes + loaded.scale.nbytes + 4
        assert len(storage_sources(host)) == 3
        for name in ("qdata", "scale", "act_per_tensor_scale"):
            assert getattr(restored, name).data_ptr() == getattr(loaded, name).data_ptr()
            assert not getattr(restored, name).untyped_storage().resizable()
        torch.testing.assert_close(restored.dequantize(), weight.dequantize())

    def test_activation_scale_participates_in_identity_and_layout(self):
        weight = self._weight()
        original_id = tensor_id(weight)
        original_layout = target_layout(weight)
        weight.act_per_tensor_scale = torch.tensor(0.03)
        assert tensor_id(weight) != original_id
        assert target_layout(weight) == original_layout
        weight.act_per_tensor_scale = None
        assert target_layout(weight) != original_layout

    @CUDA
    def test_offloaded_weight_preserves_scale_and_convolution_execution(self):
        from piper_kernels.ops import conv3d

        source = self._weight()
        host = capture_host_param(nn.Parameter(source, requires_grad=False))
        target = alloc_gpu_target(host, torch.device("cuda"))
        copy_to_gpu(host, target)
        gpu = target.param
        assert gpu.act_per_tensor_scale.is_cuda
        torch.testing.assert_close(gpu.act_per_tensor_scale.cpu(), source.act_per_tensor_scale)
        activation = torch.randn(1, 64, 2, 4, 4, device="cuda", dtype=torch.float16)
        actual = conv3d(activation, gpu, padding=(1, 1, 1), spatial_padding_mode="reflect")
        expected = conv3d(
            activation, source.to(device="cuda"), padding=(1, 1, 1), spatial_padding_mode="reflect"
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("storage", ["qdata", "scale"])
    @pytest.mark.parametrize("operation", ["validate", "reconstruct"])
    def test_offload_rejects_storage_that_would_require_copying(self, storage, operation):
        weight = self._weight()
        if storage == "qdata":
            weight.qdata = weight.qdata.transpose(1, 2)
        else:
            weight.scale = torch.ones(weight.shape[0], 2)[:, ::2]
        assert not getattr(weight, storage).is_contiguous()
        with pytest.raises(ValueError, match="must be contiguous"):
            if operation == "validate":
                tensor_id(weight)
            else:
                _convrot_cls()(
                    weight.qdata,
                    weight.scale,
                    weight.group_size,
                    weight.dtype,
                    weight.act_per_tensor_scale,
                )

    @pytest.mark.parametrize("operation", ["dense", "lora"])
    def test_weight_updates_are_rejected_before_staging(self, operation):
        weight = self._weight()
        caps = merge_capabilities(weight)
        assert not caps.add
        assert not caps.addmm

        if operation == "dense":
            op = MergeOp(denses=[(torch.zeros(weight.shape, dtype=torch.float16), 1.0)])
        else:
            op = MergeOp(loras=[(torch.zeros(1, 3, dtype=torch.float16), torch.zeros(3, 1, dtype=torch.float16), 1.0)])

        with pytest.raises(ValueError, match="does not support in-place"):
            op.validate(weight)

    def test_offload_rejects_unrepresented_matrix_transpose(self):
        weight = _convrot_cls().from_hp(torch.ones(8, 64), group_size=64).t()
        with pytest.raises(NotImplementedError, match="transposed weight"):
            capture_host_param(nn.Parameter(weight, requires_grad=False))
