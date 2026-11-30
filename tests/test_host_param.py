"""Tests for host weight capture and materialization."""

from pathlib import Path

import pytest
import torch
from torch import nn

from piper_offload._host_weights import (
    alloc_gpu_target,
    buffer_target_layout,
    capture_host_buffer,
    capture_host_param,
    capture_host_tensor,
    compute_dtype,
    copy_to_gpu,
    is_meta_weight,
    logical_shape,
    make_cpu_param,
    materialize_weight,
    storage_sources,
    target_layout_for_tensor,
    tensor_id,
    weight_cache_bytes,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _unexpected_allocation(*args: object, **kwargs: object) -> None:
    raise AssertionError(f"unexpected allocation: {args!r} {kwargs!r}")


# ---------------------------------------------------------------------------
# HostParam basic correctness
# ---------------------------------------------------------------------------


class TestHostParam:
    def test_meta_parameter_has_no_host_storage(
        self,
    ) -> None:
        source = nn.Parameter(
            torch.empty_strided(
                (3, 4),
                (1, 3),
                dtype=torch.bfloat16,
                device="meta",
            ),
            requires_grad=False,
        )

        host = capture_host_param(source)
        restored = make_cpu_param(host)

        assert is_meta_weight(host)
        assert weight_cache_bytes(host) == 0
        assert compute_dtype(host) is torch.bfloat16
        assert restored.is_meta
        assert restored.shape == source.shape
        assert restored.stride() == source.stride()
        assert not restored.requires_grad

    @pytest.mark.parametrize(
        ("dtype", "requires_grad", "message"),
        [
            (torch.int32, False, "floating-point"),
            (torch.float32, True, "requires_grad=False"),
        ],
    )
    def test_meta_parameter_rejects_unsupported_state(
        self,
        dtype: torch.dtype,
        requires_grad: bool,
        message: str,
    ) -> None:
        source = nn.Parameter(
            torch.empty(3, 4, dtype=dtype, device="meta"),
            requires_grad=requires_grad,
        )

        with pytest.raises(ValueError, match=message):
            capture_host_param(source)

    def test_meta_parameter_rejects_sparse_layout(self) -> None:
        source = nn.Parameter(
            torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.int64, device="meta"),
                torch.empty(0, device="meta"),
                (2, 2),
                device="meta",
                check_invariants=False,
            ),
            requires_grad=False,
        )

        with pytest.raises(ValueError, match="strided layout"):
            capture_host_param(source)

    def test_meta_parameter_cannot_materialize_without_parameter_value(self) -> None:
        source = nn.Parameter(
            torch.empty(3, 4, device="meta"),
            requires_grad=False,
        )
        host = capture_host_param(source)

        with pytest.raises(RuntimeError, match="active parameter value"):
            materialize_weight(host, torch.device("cpu"))

    def test_meta_target_layout_includes_stride(self) -> None:
        contiguous = nn.Parameter(
            torch.empty(2, 3, device="meta"),
            requires_grad=False,
        )
        transposed = nn.Parameter(
            torch.empty(3, 2, device="meta").t(),
            requires_grad=False,
        )

        assert contiguous.shape == transposed.shape
        assert contiguous.stride() != transposed.stride()
        assert target_layout_for_tensor(contiguous) != target_layout_for_tensor(transposed)

    def test_meta_target_layout_includes_storage_offset(self) -> None:
        backing = torch.empty(12, device="meta")
        first = nn.Parameter(
            backing.as_strided((2, 3), (3, 1), 1),
            requires_grad=False,
        )
        second = nn.Parameter(
            backing.as_strided((2, 3), (3, 1), 2),
            requires_grad=False,
        )

        assert first.shape == second.shape
        assert first.stride() == second.stride()
        assert first.storage_offset() != second.storage_offset()
        assert target_layout_for_tensor(first) != target_layout_for_tensor(second)

    def test_capture_host_tensor_retains_complete_cpu_storage(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        source = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
        monkeypatch.setattr(torch, "empty_like", _unexpected_allocation)

        host = capture_host_tensor(source)

        assert host.data_ptr() == source.data_ptr()
        assert not host.is_pinned()
        assert host.stride() == source.stride()
        torch.testing.assert_close(host, source)

    def test_capture_host_tensor_normalizes_partial_cpu_storage(self) -> None:
        source = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]

        host = capture_host_tensor(source)

        assert host.data_ptr() != source.data_ptr()
        assert host.untyped_storage().nbytes() == host.numel() * host.element_size()
        assert host.is_contiguous()
        torch.testing.assert_close(host, source)

    def test_capture_host_tensor_retains_mapped_split_view(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "split.bin"
        path.touch()
        mapped = torch.from_file(
            str(path),
            shared=True,
            size=24,
            dtype=torch.float32,
        )
        mapped.copy_(torch.arange(24, dtype=torch.float32))
        source = mapped[6:18].reshape(3, 4)
        monkeypatch.setattr(torch, "empty_like", _unexpected_allocation)

        host = capture_host_tensor(source)

        assert host.data_ptr() == source.data_ptr()
        assert host.untyped_storage().data_ptr() == mapped.untyped_storage().data_ptr()
        assert host.storage_offset() == 6
        assert not host.untyped_storage().resizable()
        torch.testing.assert_close(host, source)

    @CUDA
    def test_capture_host_tensor_preserves_cuda_source_stride(self) -> None:
        source = torch.arange(24, device="cuda").reshape(4, 6)[:, ::2]

        host = capture_host_tensor(source)

        assert host.stride() == source.stride()
        assert not host.is_pinned()
        torch.testing.assert_close(host, source.cpu())

    @CUDA
    def test_capture_host_tensor_normalizes_pinned_cpu_storage(self) -> None:
        source = torch.arange(24, dtype=torch.float32).pin_memory()

        host = capture_host_tensor(source)

        assert host.data_ptr() != source.data_ptr()
        assert not host.is_pinned()
        torch.testing.assert_close(host, source)

    def test_regular_tensor_id_includes_device(self) -> None:
        t = torch.randn(2, 3)

        assert tensor_id(t)[:2] == ("regular", t.device)

    def test_plain_capture_and_load(self) -> None:
        p = nn.Parameter(torch.randn(8, 16, dtype=torch.bfloat16), requires_grad=False)
        host = capture_host_param(p)
        assert isinstance(host, torch.Tensor)
        cpu_param = make_cpu_param(host)
        other_cpu_param = make_cpu_param(host)

        assert type(cpu_param.data) is torch.Tensor
        assert not cpu_param.data.is_pinned()
        assert cpu_param.data.shape == p.shape
        assert logical_shape(host) == tuple(p.shape)
        # CPU params are distinct wrappers over the same host buffer,
        # not a second clone — callers replace registry entries with this and rely on
        # the storage staying alive for the host parameter's lifetime.
        assert cpu_param is not other_cpu_param
        assert cpu_param.data.data_ptr() == host.data_ptr()
        assert other_cpu_param.data.data_ptr() == host.data_ptr()
        # Low-peak construction repoints the source Parameter to the
        # host backing without making host backing own that wrapper.
        assert p.data.data_ptr() == host.data_ptr()

    @CUDA
    def test_pool_pattern_allocate_and_copy(self) -> None:
        # Mirrors how HostModuleTarget uses host weights: allocate GPU
        # storage once, then load different immutable host sources into it.
        p = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16), requires_grad=False)
        host = capture_host_param(p)
        device = torch.device("cuda")
        gpu_target = alloc_gpu_target(host, device)
        copy_to_gpu(host, gpu_target, non_blocking=True)
        gpu_param = gpu_target.param
        orig_ptr = gpu_param.data_ptr()
        assert gpu_param.is_cuda
        assert gpu_param.shape == p.shape
        torch.cuda.synchronize()
        cpu_param = make_cpu_param(host)
        assert torch.equal(gpu_param.cpu(), cpu_param.data)
        new_vals = torch.randn(4, 8, dtype=torch.bfloat16)
        next_host = capture_host_param(nn.Parameter(new_vals, requires_grad=False))
        copy_to_gpu(next_host, gpu_target, non_blocking=True)
        torch.cuda.synchronize()
        assert torch.equal(gpu_param.cpu(), new_vals)
        # Stable storage — gpu_param keeps the same GPU bytes across refills.
        # HostModuleTarget relies on this: build the Parameter wrapper once at target
        # construction, mutate underlying storage in place on each load.
        assert gpu_param.data_ptr() == orig_ptr

    def test_contiguous_format_forced(self) -> None:
        # A view of a transposed tensor is non-contiguous. clone() with
        # contiguous_format normalizes it; host data must be 1-D
        # contiguous so downstream callers can rely on it.
        base = torch.randn(8, 16, dtype=torch.bfloat16)
        non_contig = base.t()
        assert not non_contig.is_contiguous()
        p = nn.Parameter(non_contig, requires_grad=False)
        host = capture_host_param(p)
        cpu_param = make_cpu_param(host)
        assert cpu_param.data.is_contiguous()
        assert not cpu_param.data.is_pinned()


class TestHostBuffer:
    def test_target_layout_matches_host_tensor_layout(self) -> None:
        source = torch.randn(2, 3).t()

        host = capture_host_buffer(source)

        assert not source.is_contiguous()
        assert host.is_contiguous()
        assert buffer_target_layout(host) == (
            tuple(host.shape),
            tuple(host.stride()),
            host.dtype,
            host.layout,
        )


# ---------------------------------------------------------------------------
# Frozen-only contract
# ---------------------------------------------------------------------------


class TestFrozenContract:
    """Host weight capture requires frozen parameters (``requires_grad=False``)
    and yields frozen wrappers from ``make_cpu_param`` / ``alloc_gpu_target``."""

    def test_rejects_trainable_parameter(self) -> None:
        source = nn.Parameter(torch.randn(8, dtype=torch.bfloat16), requires_grad=True)

        with pytest.raises(ValueError, match="requires_grad=False"):
            capture_host_param(source)

    def test_frozen_source_yields_frozen_cpu_param(self) -> None:
        p = nn.Parameter(torch.randn(8, dtype=torch.bfloat16), requires_grad=False)
        host = capture_host_param(p)
        assert make_cpu_param(host).requires_grad is False

    @CUDA
    def test_frozen_source_yields_frozen_gpu_param(self) -> None:
        p = nn.Parameter(torch.randn(8, dtype=torch.bfloat16), requires_grad=False)
        host = capture_host_param(p)
        gpu_target = alloc_gpu_target(host, torch.device("cuda"))
        assert gpu_target.param.requires_grad is False

    def test_frozen_view_into_mapping_retains_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "weights.bin"
        path.write_bytes(bytes(24 * 4))
        mapped = torch.from_file(str(path), shared=False, size=24, dtype=torch.float32)
        mapped.copy_(torch.arange(24, dtype=torch.float32))
        frozen = nn.Parameter(mapped[:12].reshape(3, 4), requires_grad=False)

        (frozen_host,) = storage_sources(capture_host_param(frozen))
        assert isinstance(frozen_host, torch.Tensor)
        assert frozen_host.untyped_storage().data_ptr() == mapped.untyped_storage().data_ptr()
        assert not frozen_host.untyped_storage().resizable()
