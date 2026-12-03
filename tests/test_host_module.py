"""Tests for pre-grouped ``BoundGroup`` bindings, capture, and bind validation."""

from typing import Any

import pytest
import torch
from torch import nn

from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, GgufTensor

import piper_offload._bound_group as bound_group_mod
from piper_offload import (
    ModelOffloader,
    ModelStore,
    OffloadConfig,
)
from piper_offload._bound_group import (
    BoundGroup,
    GroupSignature,
    GroupTarget,
    ParameterOverride,
    capture_module_entries,
    unique_cache_bytes,
    validate_module_bind,
)
from piper_offload._host_weights import (
    HostParamTarget,
    HostWeight,
    accepts_bind_target,
    capture_host_param,
    gpu_target_bytes,
    make_cpu_param,
    target_layout,
    weight_cache_bytes,
)
from piper_offload.pin_manager import HostSource
from tests._gguf_helpers import packed_q4_0
from tests.conftest import CallbackParameterTransform, activated_model


def _bind_entries(
    params: dict[str, HostWeight],
    buffers: dict[str, HostSource],
    module: nn.Module,
) -> BoundGroup:
    validate_module_bind(params, buffers, module)
    group = BoundGroup.build(module, params, buffers)
    group.install_host()
    return group


def _patch_cpu_gpu_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    """Redirect CUDA target allocation/copy helpers to CPU counters for portable unit tests."""
    counts = {"allocated": 0, "copied": 0}

    def fake_alloc_gpu_target(weight: HostWeight, device: torch.device) -> HostParamTarget:
        del device
        counts["allocated"] += 1
        assert isinstance(weight, torch.Tensor)
        return HostParamTarget(
            param=nn.Parameter(torch.empty_like(weight), requires_grad=False),
            target_layout=target_layout(weight),
            gpu_target_bytes=gpu_target_bytes(weight),
        )

    def fake_buffer_allocate_gpu(buf: torch.Tensor, device: torch.device) -> torch.Tensor:
        del device
        return torch.empty_like(buf)

    def fake_copy_to_gpu(
        src: HostWeight,
        dst: HostParamTarget,
        *,
        non_blocking: bool = False,
    ) -> None:
        del non_blocking
        counts["copied"] += 1
        assert isinstance(src, torch.Tensor)
        dst.param.data.copy_(src)

    monkeypatch.setattr(bound_group_mod, "alloc_gpu_target", fake_alloc_gpu_target)
    monkeypatch.setattr(bound_group_mod, "buffer_allocate_gpu", fake_buffer_allocate_gpu)
    monkeypatch.setattr(bound_group_mod, "copy_to_gpu", fake_copy_to_gpu)
    return counts


class TestCaptureModuleEntries:
    def test_maps_module_aliases_to_shared_param_backing(self) -> None:
        module = nn.Module()
        shared = nn.Linear(2, 2, bias=False)
        shared.weight.requires_grad_(False)
        module.left = shared
        module.right = shared

        params, buffers = capture_module_entries(module)

        assert set(params) == {"left.weight", "right.weight"}
        assert buffers == {}
        assert params["left.weight"] is params["right.weight"]
        assert module.left.weight is module.right.weight
        assert module.left.weight.data_ptr() == (
            make_cpu_param(params["left.weight"]).data_ptr()
        )
        assert unique_cache_bytes(params.values()) == weight_cache_bytes(params["left.weight"])

    def test_shares_distinct_params_with_same_storage(self) -> None:
        module = nn.Module()
        shared = torch.randn(2, 2)
        module.a = nn.Parameter(shared, requires_grad=False)
        module.b = nn.Parameter(shared, requires_grad=False)

        params, _buffers = capture_module_entries(module)

        assert set(params) == {"a", "b"}
        assert params["a"] is params["b"]
        assert module.a is module.b
        assert module.a.data_ptr() == make_cpu_param(params["a"]).data_ptr()

    def test_rejects_trainable_parameter_before_mutating_earlier_params(self) -> None:
        module = nn.Module()
        module.first = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        module.second = nn.Parameter(torch.randn(2, 2), requires_grad=True)
        orig_first = module.first
        orig_ptr = module.first.untyped_storage().data_ptr()

        with pytest.raises(ValueError, match="frozen"):
            capture_module_entries(module)

        assert module.first is orig_first
        assert module.first.untyped_storage().data_ptr() == orig_ptr
        assert module.second.requires_grad is True

    def test_keeps_distinct_param_backings_separate(self) -> None:
        module = nn.Module()
        module.left = nn.Linear(2, 2, bias=False)
        module.right = nn.Linear(2, 2, bias=False)
        module.left.weight.requires_grad_(False)
        module.right.weight.requires_grad_(False)

        params, _buffers = capture_module_entries(module)

        assert set(params) == {"left.weight", "right.weight"}
        assert params["left.weight"] is not params["right.weight"]
        assert unique_cache_bytes(params.values()) == (
            weight_cache_bytes(params["left.weight"])
            + weight_cache_bytes(params["right.weight"])
        )

    def test_maps_buffer_aliases_to_shared_backing(self) -> None:
        module = nn.Module()
        shared = torch.tensor([1.0, 2.0])
        module.register_buffer("running", shared)
        module.register_buffer("running_alias", shared)

        params, buffers = capture_module_entries(module)

        assert params == {}
        assert set(buffers) == {"running", "running_alias"}
        assert buffers["running"] is buffers["running_alias"]
        assert module.running is module.running_alias
        assert isinstance(buffers["running"], torch.Tensor)
        assert module.running.data_ptr() == buffers["running"].data_ptr()
        assert unique_cache_bytes(buffers.values()) == buffers["running"].nbytes


class TestBoundGroup:
    def test_allocate_target_dedupes_alias_backings(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        counts = _patch_cpu_gpu_targets(monkeypatch)
        module = nn.Module()
        shared = nn.Linear(2, 2, bias=False).requires_grad_(False)
        module.left = shared
        module.right = shared
        shared_buf = torch.randn(2)
        module.register_buffer("running", shared_buf)
        module.register_buffer("running_alias", shared_buf)
        params, buffers = capture_module_entries(module)
        group = BoundGroup.build(module, params, buffers)

        assert len(group.weights) == 1
        assert group.weights[0].names == ("left.weight", "right.weight")
        assert len(group.weights[0].slots) == 1
        assert len(group.buffers) == 1
        assert group.buffers[0].names == ("running", "running_alias")
        assert len(group.buffers[0].slots) == 2

        plan = group.resolve_load_plan()
        target = plan.allocate_target(torch.device("cuda"))

        assert counts["allocated"] == 1
        assert len(target.params) == 1
        assert len(target.buffers) == 1
        assert target.nbytes == plan.gpu_bytes
        assert target.signature == plan.signature

    def test_allocate_target_rejects_non_cuda_device(self) -> None:
        group = BoundGroup.build(nn.Module(), params={}, buffers={})

        with pytest.raises(ValueError, match="requires a CUDA device"):
            group.resolve_load_plan().allocate_target(torch.device("cpu"))

    def test_parameter_override_resolves_meta_replacement_source(self) -> None:
        module = nn.Module()
        module.weight = nn.Parameter(torch.empty(2, device="meta"), requires_grad=False)
        params, buffers = capture_module_entries(module)
        source = capture_host_param(nn.Parameter(torch.ones(2), requires_grad=False))
        group = BoundGroup.build(module, params, buffers)

        assert group.resolve_load_plan().entries == ()
        with pytest.raises(ValueError, match="physical replacement source"):
            group.resolve_load_plan(
                {
                    "weight": ParameterOverride(
                        update=CallbackParameterTransform(lambda _param: None)
                    )
                }
            )

        plan = group.resolve_load_plan({"weight": ParameterOverride(source=source)})
        assert len(plan.entries) == 1
        assert plan.entries[0].source is source
        assert plan.entries[0].update is None

    def test_copy_and_install_target_copies_and_updates_once_for_aliases(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        counts = _patch_cpu_gpu_targets(monkeypatch)
        module = nn.Module()
        shared = nn.Linear(2, 2, bias=False).requires_grad_(False)
        shared.weight.data.fill_(1.0)
        module.left = shared
        module.right = shared
        params, buffers = capture_module_entries(module)
        group = BoundGroup.build(module, params, buffers)
        update_calls: list[nn.Parameter] = []

        def update(param: nn.Parameter) -> None:
            update_calls.append(param)
            param.data.add_(1)

        transform = CallbackParameterTransform(update)
        plan = group.resolve_load_plan({"left.weight": ParameterOverride(update=transform)})
        target = plan.allocate_target(torch.device("cuda"))
        plan.copy_to_target(target)
        plan.install_target(target)

        target_param = target.params[0].param
        assert counts["copied"] == 1
        assert update_calls == [target_param]
        assert module.left.weight is target_param
        assert module.right.weight is target_param
        torch.testing.assert_close(target_param, torch.full((2, 2), 2.0))

    def test_copy_to_target_does_not_mutate_module_registries(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        counts = _patch_cpu_gpu_targets(monkeypatch)
        module = nn.Module()
        module.weight = nn.Parameter(torch.ones(2), requires_grad=False)
        params, buffers = capture_module_entries(module)
        original = module.weight
        group = BoundGroup.build(module, params, buffers)
        update_calls: list[nn.Parameter] = []
        plan = group.resolve_load_plan(
            {"weight": ParameterOverride(update=CallbackParameterTransform(update_calls.append))}
        )
        target = plan.allocate_target(torch.device("cuda"))

        plan.copy_to_target(target)

        assert module.weight is original
        assert counts["copied"] == 1
        assert update_calls == [target.params[0].param]

    def test_base_load_plan_is_immutable_and_loads_host_values(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_cpu_gpu_targets(monkeypatch)
        module = nn.Module()
        module.weight = nn.Parameter(torch.ones(2), requires_grad=False)
        params, buffers = capture_module_entries(module)
        host = params["weight"]
        group = BoundGroup.build(module, params, buffers)
        plan = group.resolve_load_plan()
        with pytest.raises(AttributeError):
            plan.group = group  # type: ignore[misc]
        with pytest.raises(TypeError):
            group.weight_by_name["other"] = group.weights[0]  # type: ignore[index]

        target = plan.allocate_target(torch.device("cuda"))
        plan.copy_to_target(target)
        plan.install_target(target)

        target_param = target.params[0].param
        assert plan.entries[0].source is host
        assert plan.entries[0].update is None
        assert module.weight is target_param
        torch.testing.assert_close(target_param, torch.ones(2))

    def test_copy_and_install_target_copies_buffers_and_preserves_persistence(self) -> None:
        prototype = nn.Module()
        shared = torch.tensor([1.0, 2.0])
        prototype.register_buffer("running", shared)
        prototype.register_buffer("running_alias", shared)
        params, buffers = capture_module_entries(prototype)
        module = nn.Module()
        module.register_buffer("running", torch.zeros(2), persistent=False)
        module.register_buffer("running_alias", module.running, persistent=False)
        group = _bind_entries(params, buffers, module)
        running_buf = buffers["running"]
        assert isinstance(running_buf, torch.Tensor)
        assert module.running is running_buf
        assert module.running_alias is module.running
        assert "running" in module._non_persistent_buffers_set
        assert "running_alias" in module._non_persistent_buffers_set

        plan = group.resolve_load_plan()
        target_tensor = torch.empty_like(running_buf)
        target = GroupTarget(
            params=(),
            buffers=(target_tensor,),
            nbytes=target_tensor.nbytes,
            signature=plan.signature,
        )

        plan.copy_to_target(target)
        plan.install_target(target)

        torch.testing.assert_close(target_tensor, running_buf)
        assert module.running is target_tensor
        assert module.running_alias is target_tensor
        assert "running" in module._non_persistent_buffers_set
        assert "running_alias" in module._non_persistent_buffers_set

    def test_copy_and_install_reject_mismatched_target_signature_before_copying(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        counts = _patch_cpu_gpu_targets(monkeypatch)
        module = nn.Module()
        module.weight = nn.Parameter(torch.zeros(2), requires_grad=False)
        module.register_buffer("scale", torch.ones(2))
        params, buffers = capture_module_entries(module)
        original = module.weight
        original_scale = module.scale
        group = BoundGroup.build(module, params, buffers)
        plan = group.resolve_load_plan()
        param_target = HostParamTarget(
            param=nn.Parameter(torch.empty(2), requires_grad=False),
            target_layout=target_layout(params["weight"]),
            gpu_target_bytes=gpu_target_bytes(params["weight"]),
        )
        bad_param_sig = GroupSignature(
            params=((("extra",), target_layout(params["weight"])),),
            buffers=plan.signature.buffers,
        )
        bad_param_target = GroupTarget(
            params=(param_target,),
            buffers=(torch.empty(2),),
            nbytes=16,
            signature=bad_param_sig,
        )
        bad_buffer_sig = GroupSignature(
            params=plan.signature.params,
            buffers=((("other_buf",), plan.signature.buffers[0][1]),),
        )
        bad_buffer_target = GroupTarget(
            params=(param_target,),
            buffers=(torch.empty(2),),
            nbytes=16,
            signature=bad_buffer_sig,
        )

        for bad_target in (bad_param_target, bad_buffer_target):
            with pytest.raises(RuntimeError, match="does not match the active load plan"):
                plan.copy_to_target(bad_target)
            with pytest.raises(RuntimeError, match="does not match the active load plan"):
                plan.install_target(bad_target)

        assert counts["copied"] == 0
        assert module.weight is original
        assert module.scale is original_scale

    def test_bind_rejects_trainable_managed_param_without_mutating_earlier_params(self) -> None:
        proto = nn.Module()
        proto.first = nn.Parameter(torch.ones(2), requires_grad=False)
        proto.second = nn.Parameter(torch.zeros(2), requires_grad=False)
        params, buffers = capture_module_entries(proto)

        target = nn.Module()
        target.first = nn.Parameter(torch.full((2,), 5.0), requires_grad=False)
        target.second = nn.Parameter(torch.zeros(2), requires_grad=True)
        orig_first = target.first
        orig_ptr = target.first.untyped_storage().data_ptr()

        with pytest.raises(ValueError, match="must be frozen"):
            _bind_entries(params, buffers, target)

        assert target.first is orig_first
        assert target.first.untyped_storage().data_ptr() == orig_ptr

    def test_bind_ignores_extra_unmanaged_trainable_params(self) -> None:
        proto = nn.Module()
        proto.weight = nn.Parameter(torch.ones(2), requires_grad=False)
        params, buffers = capture_module_entries(proto)

        target = nn.Module()
        target.weight = nn.Parameter(torch.zeros(2), requires_grad=False)
        target.extra_lora = nn.Parameter(torch.full((2,), 3.0), requires_grad=True)

        _bind_entries(params, buffers, target)

        torch.testing.assert_close(target.weight, torch.ones(2))
        assert target.extra_lora.requires_grad is True
        torch.testing.assert_close(target.extra_lora, torch.full((2,), 3.0))

    def test_binds_same_store_to_multiple_modules(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        prototype.register_buffer("running", torch.randn(2))
        params, buffers = capture_module_entries(prototype)

        _bind_entries(params, buffers, prototype)

        second_module = nn.Module()
        second_module.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        second_module.register_buffer("running", torch.randn(2))
        _bind_entries(params, buffers, second_module)

        host = params["weight"]
        first_cpu = prototype.weight
        second_cpu = second_module.weight

        assert first_cpu is not second_cpu
        assert first_cpu.data_ptr() == make_cpu_param(host).data_ptr()
        assert second_cpu.data_ptr() == make_cpu_param(host).data_ptr()
        assert prototype.running is buffers["running"]
        assert second_module.running is buffers["running"]

    def test_restores_tied_params_with_one_cpu_wrapper(self) -> None:
        prototype = nn.Module()
        shared = nn.Linear(2, 2, bias=False)
        shared.weight.requires_grad_(False)
        prototype.left = shared
        prototype.right = shared
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target_shared = nn.Linear(2, 2, bias=False)
        target_shared.weight.requires_grad_(False)
        target.left = target_shared
        target.right = target_shared
        _bind_entries(params, buffers, target)

        host = params["left.weight"]
        cpu_param = target.left.weight

        assert params["left.weight"] is params["right.weight"]
        assert target.left.weight is cpu_param
        assert target.right.weight is cpu_param
        assert cpu_param.data_ptr() == make_cpu_param(host).data_ptr()

    def test_non_contiguous_buffer_can_bind_after_store_restore(self) -> None:
        module = nn.Module()
        source = torch.randn(2, 3).t()
        module.register_buffer("table", source)

        params, buffers = capture_module_entries(module)
        _bind_entries(params, buffers, module)

        table_buf = buffers["table"]
        assert isinstance(table_buf, torch.Tensor)
        assert not source.is_contiguous()
        assert table_buf.is_contiguous()
        assert module.table is table_buf

    def test_rejects_missing_param_name(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        params, buffers = capture_module_entries(prototype)

        with pytest.raises(ValueError, match="missing host names.*weight"):
            _bind_entries(params, buffers, nn.Module())

    def test_rejects_missing_buffer_name(self) -> None:
        prototype = nn.Module()
        prototype.register_buffer("running", torch.randn(2))
        params, buffers = capture_module_entries(prototype)

        with pytest.raises(ValueError, match="missing host names.*running"):
            _bind_entries(params, buffers, nn.Module())

    def test_rejects_trainable_bind_target(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(torch.randn(2, 2), requires_grad=True)

        with pytest.raises(ValueError, match="must be frozen"):
            _bind_entries(params, buffers, target)

    def test_rejects_param_layout_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(torch.randn(3, 2), requires_grad=False)

        with pytest.raises(ValueError, match="Param 'weight' layout mismatch"):
            _bind_entries(params, buffers, target)

    def test_rejects_meta_param_stride_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            torch.empty_strided((2, 3), (1, 2), device="meta"),
            requires_grad=False,
        )
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(
            torch.empty(2, 3, device="meta"),
            requires_grad=False,
        )

        with pytest.raises(ValueError, match="meta layout mismatch.*stride"):
            _bind_entries(params, buffers, target)

        assert target.weight.stride() == (3, 1)

    def test_bind_accepts_matching_meta_param_stride(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            torch.empty_strided((2, 3), (1, 2), device="meta"),
            requires_grad=False,
        )
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(
            torch.empty_strided((2, 3), (1, 2), device="meta"),
            requires_grad=False,
        )
        _bind_entries(params, buffers, target)

        assert target.weight.is_meta
        assert target.weight.stride() == (1, 2)

    def test_rejects_meta_param_storage_offset_mismatch(self) -> None:
        prototype_backing = torch.empty(12, device="meta")
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            prototype_backing.as_strided((2, 3), (3, 1), 1),
            requires_grad=False,
        )
        params, buffers = capture_module_entries(prototype)

        target_backing = torch.empty(12, device="meta")
        target = nn.Module()
        target.weight = nn.Parameter(
            target_backing.as_strided((2, 3), (3, 1), 2),
            requires_grad=False,
        )

        with pytest.raises(ValueError, match="meta layout mismatch.*storage_offset"):
            _bind_entries(params, buffers, target)

        assert target.weight.storage_offset() == 2

    def test_rejects_sparse_meta_bind_target(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            torch.empty(2, 2, device="meta"),
            requires_grad=False,
        )
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(
            torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.int64, device="meta"),
                torch.empty(0, device="meta"),
                (2, 2),
                device="meta",
                check_invariants=False,
            ),
            requires_grad=False,
        )

        with pytest.raises(ValueError, match="plain strided meta tensor"):
            _bind_entries(params, buffers, target)

    def test_rejects_buffer_layout_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.register_buffer("running", torch.randn(2))
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.register_buffer("running", torch.randn(3))

        with pytest.raises(ValueError, match="Buffer 'running' layout mismatch"):
            _bind_entries(params, buffers, target)

    def test_bind_allows_param_dtype_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            torch.randn(2, 2, dtype=torch.bfloat16), requires_grad=False
        )
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        _bind_entries(params, buffers, target)

        assert target.weight.dtype == torch.bfloat16

    def test_bind_allows_meta_skeleton_dtype_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(
            torch.randn(2, 2, dtype=torch.bfloat16), requires_grad=False
        )
        params, buffers = capture_module_entries(prototype)

        with torch.device("meta"):
            skeleton = nn.Module()
            skeleton.weight = nn.Parameter(torch.empty(2, 2), requires_grad=False)
        _bind_entries(params, buffers, skeleton)

        assert skeleton.weight.dtype == torch.bfloat16
        assert skeleton.weight.device.type == "cpu"

    def test_bind_allows_buffer_dtype_mismatch(self) -> None:
        prototype = nn.Module()
        prototype.register_buffer("running", torch.randn(2, dtype=torch.bfloat16))
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.register_buffer("running", torch.randn(2))
        _bind_entries(params, buffers, target)

        assert target.running.dtype == torch.bfloat16

    def test_bind_allows_param_sharing_mismatch(self) -> None:
        prototype = nn.Module()
        shared = nn.Linear(2, 2, bias=False)
        shared.weight.requires_grad_(False)
        prototype.left = shared
        prototype.right = shared
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.left = nn.Linear(2, 2, bias=False)
        target.right = nn.Linear(2, 2, bias=False)
        target.left.weight.requires_grad_(False)
        target.right.weight.requires_grad_(False)

        _bind_entries(params, buffers, target)

        assert target.left.weight is target.right.weight

    def test_bind_allows_untracked_param_sharing(self) -> None:
        prototype = nn.Module()
        prototype.weight = nn.Parameter(torch.randn(2, 2), requires_grad=False)
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        shared = torch.randn(2, 2)
        target.weight = nn.Parameter(shared, requires_grad=False)
        target.extra = nn.Parameter(shared, requires_grad=False)
        extra = target.extra

        _bind_entries(params, buffers, target)

        assert target.extra is extra
        assert target.weight is not target.extra

    def test_bind_allows_buffer_sharing_mismatch(self) -> None:
        prototype = nn.Module()
        shared = torch.randn(2)
        prototype.register_buffer("running", shared)
        prototype.register_buffer("running_alias", shared)
        params, buffers = capture_module_entries(prototype)

        target = nn.Module()
        target.register_buffer("running", torch.randn(2))
        target.register_buffer("running_alias", torch.randn(2))

        _bind_entries(params, buffers, target)

        assert target.running is target.running_alias


class _MetaParamSubclass(nn.Parameter):
    pass


def _make_convrot_int8(seed: int = 0, *, rows: int = 64, cols: int = 64) -> ConvRotInt8Tensor:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randint(-127, 128, (rows, cols), dtype=torch.int8, generator=gen)
    s = torch.rand((rows, 1), dtype=torch.float32, generator=gen) + 0.1
    return ConvRotInt8Tensor.from_quantized(q, s, group_size=64, logical_dtype=torch.bfloat16)


def _make_sparse_meta(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.sparse_coo_tensor(
        torch.empty((len(shape), 0), dtype=torch.int64, device="meta"),
        torch.empty(0, dtype=dtype, device="meta"),
        shape,
        dtype=dtype,
        device="meta",
        check_invariants=False,
    )


def _make_trellis_weight(seed: int = 0, *, variable_rows: bool = False) -> ConvRotTrellisTensor:
    generator = torch.Generator().manual_seed(seed)
    rows, blocks = 64, 1
    codes = torch.randint(0x20, 0x80, (rows, blocks), dtype=torch.uint8, generator=generator)
    scale = torch.rand(rows, 1, generator=generator) * 1e-3 + 1e-4
    if not variable_rows:
        bitstreams = torch.randint(0, 256, (rows, blocks, 144), dtype=torch.uint8, generator=generator)
        return ConvRotTrellisTensor.from_quantized(
            bitstreams, codes, scale, block_size=256, group_size=256
        )
    widths = torch.tensor([128] * 32 + [160] * 32, dtype=torch.int32)
    row_offsets = torch.zeros(rows + 1, dtype=torch.int32)
    torch.cumsum(widths, dim=0, out=row_offsets[1:])
    bitstreams = torch.randint(0, 256, (int(row_offsets[-1].item()) * blocks,), dtype=torch.uint8, generator=generator)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        codes,
        scale,
        block_size=256,
        group_size=256,
        row_offsets=row_offsets,
    )


class TestQuantizedMetaPlaceholderBind:
    def test_binds_quantized_weight_onto_plain_meta_skeleton_rebinds_and_restores_ties(self) -> None:
        quant = _make_convrot_int8(seed=1)
        proto = nn.Module()
        proto.left = nn.Module()
        proto.right = nn.Module()
        shared_weight = nn.Parameter(quant, requires_grad=False)
        proto.left.weight = shared_weight
        proto.right.weight = shared_weight
        params, buffers = capture_module_entries(proto)
        model_store = ModelStore.from_module(proto)

        def make_untied_skeleton() -> nn.Module:
            sk = nn.Module()
            sk.left = nn.Module()
            sk.right = nn.Module()
            sk.left.weight = nn.Parameter(
                torch.empty((64, 64), dtype=torch.float32, device="meta"), requires_grad=False
            )
            sk.right.weight = nn.Parameter(
                torch.empty((64, 64), dtype=torch.float32, device="meta"), requires_grad=False
            )
            return sk

        sk1 = make_untied_skeleton()
        _bind_entries(params, buffers, sk1)
        assert sk1.left.weight is sk1.right.weight
        assert isinstance(sk1.left.weight.data, ConvRotInt8Tensor)
        assert torch.equal(sk1.left.weight.data.qdata, quant.qdata)
        first_ptr = sk1.left.weight.data.qdata.data_ptr()

        # Re-binding after initial bind succeeds and shares the store's backing tensor.
        _bind_entries(params, buffers, sk1)
        assert sk1.left.weight is sk1.right.weight
        assert sk1.left.weight.data.qdata.data_ptr() == first_ptr

        sk2 = make_untied_skeleton()
        model_store.bind(sk2)
        assert sk2.left.weight is sk2.right.weight
        assert isinstance(sk2.left.weight.data, ConvRotInt8Tensor)
        assert torch.equal(sk2.left.weight.data.qdata, quant.qdata)

    def test_rejects_mismatched_non_meta_subclass_trainable_and_partial_targets(self) -> None:
        quant = _make_convrot_int8(seed=2)
        proto = nn.Module()
        proto.weight = nn.Parameter(quant, requires_grad=False)
        params, buffers = capture_module_entries(proto)
        frozen_host = params["weight"]

        wrong_shape = nn.Module()
        wrong_shape.weight = nn.Parameter(torch.empty((128, 64), device="meta"), requires_grad=False)
        with pytest.raises(ValueError, match="layout mismatch"):
            _bind_entries(params, buffers, wrong_shape)

        sparse_meta = nn.Module()
        sparse_meta.weight = nn.Parameter(_make_sparse_meta((64, 64)), requires_grad=False)
        with pytest.raises(ValueError, match="layout mismatch"):
            _bind_entries(params, buffers, sparse_meta)

        materialized_plain = nn.Module()
        materialized_plain.weight = nn.Parameter(torch.zeros((64, 64), dtype=torch.bfloat16), requires_grad=False)
        with pytest.raises(ValueError, match="layout mismatch"):
            _bind_entries(params, buffers, materialized_plain)

        subclass_meta = nn.Module()
        subclass_meta.weight = _MetaParamSubclass(torch.empty((64, 64), device="meta"), requires_grad=False)
        with pytest.raises(ValueError, match="layout mismatch"):
            _bind_entries(params, buffers, subclass_meta)

        trainable_meta = nn.Module()
        trainable_meta.weight = nn.Parameter(torch.empty((64, 64), device="meta"), requires_grad=True)
        assert not accepts_bind_target(frozen_host, trainable_meta.weight)
        with pytest.raises(ValueError, match="frozen"):
            _bind_entries(params, buffers, trainable_meta)

        trainable_quant = nn.Module()
        trainable_quant.weight = nn.Parameter(_make_convrot_int8(seed=3), requires_grad=True)
        with pytest.raises(ValueError, match="requires_grad=False"):
            capture_host_param(trainable_quant.weight)
        with pytest.raises(ValueError, match="frozen"):
            _bind_entries(params, buffers, trainable_quant)

        # Multi-parameter rejection must not partially mutate earlier valid params.
        pair_proto = nn.Module()
        pair_proto.a = nn.Parameter(_make_convrot_int8(seed=4), requires_grad=False)
        pair_proto.b = nn.Parameter(_make_convrot_int8(seed=5), requires_grad=False)
        pair_params, pair_buffers = capture_module_entries(pair_proto)

        pair_target = nn.Module()
        pair_target.a = nn.Parameter(torch.empty((64, 64), device="meta"), requires_grad=False)
        pair_target.b = nn.Parameter(torch.empty((128, 64), device="meta"), requires_grad=False)
        with pytest.raises(ValueError, match="Param 'b' layout mismatch"):
            _bind_entries(pair_params, pair_buffers, pair_target)
        assert pair_target.a.is_meta

    def test_regular_store_rejects_sparse_meta_target(self) -> None:
        proto = nn.Module()
        proto.weight = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16), requires_grad=False)
        params, buffers = capture_module_entries(proto)

        for sparse_dtype in (torch.bfloat16, torch.float32):
            sparse = nn.Module()
            sparse.weight = nn.Parameter(
                _make_sparse_meta((4, 4), dtype=sparse_dtype),
                requires_grad=False,
            )
            with pytest.raises(ValueError, match="layout mismatch"):
                _bind_entries(params, buffers, sparse)

        dense_meta = nn.Module()
        dense_meta.weight = nn.Parameter(torch.empty((4, 4), dtype=torch.float32, device="meta"), requires_grad=False)
        _bind_entries(params, buffers, dense_meta)
        assert dense_meta.weight.dtype == torch.bfloat16
        assert torch.equal(dense_meta.weight.data, proto.weight.data)

    def test_binds_gguf_and_trellis_onto_plain_meta_skeleton(self) -> None:
        packed = packed_q4_0(8, 64)
        gguf_proto = nn.Module()
        gguf_proto.weight = nn.Parameter(GgufTensor.from_quantized(packed, quant_type=2), requires_grad=False)
        gguf_params, gguf_buffers = capture_module_entries(gguf_proto)
        gguf_skeleton = nn.Linear(64, 8, bias=False, dtype=torch.float32, device="meta")
        gguf_skeleton.weight.requires_grad_(False)
        _bind_entries(gguf_params, gguf_buffers, gguf_skeleton)
        assert isinstance(gguf_skeleton.weight.data, GgufTensor)
        assert torch.equal(gguf_skeleton.weight.data.packed, packed.view(torch.uint8))

        for variable_rows in (False, True):
            trellis = _make_trellis_weight(variable_rows=variable_rows)
            trellis_proto = nn.Module()
            trellis_proto.weight = nn.Parameter(trellis, requires_grad=False)
            t_params, t_buffers = capture_module_entries(trellis_proto)
            trellis_skeleton = nn.Linear(256, 64, bias=False, dtype=torch.float32, device="meta")
            trellis_skeleton.weight.requires_grad_(False)
            _bind_entries(t_params, t_buffers, trellis_skeleton)
            bound = trellis_skeleton.weight.data
            assert isinstance(bound, ConvRotTrellisTensor)
            assert torch.equal(bound.bitstreams, trellis.bitstreams)
            assert torch.equal(bound.block_scales, trellis.block_scales)
            assert torch.equal(bound.scale, trellis.scale)
            if variable_rows:
                assert bound.row_offsets is not None
                assert trellis.row_offsets is not None
                assert torch.equal(bound.row_offsets, trellis.row_offsets)
            else:
                assert bound.row_offsets is None

    def test_meta_host_param_accepts_bind_target_checks_stride_offset_dtype_and_layout(self) -> None:
        base = torch.empty(12, dtype=torch.bfloat16, device="meta")
        meta_param = nn.Parameter(base.as_strided((2, 3), (3, 1), 1), requires_grad=False)
        host = capture_host_param(meta_param)

        def strided_meta(
            stride: tuple[int, int] = (3, 1),
            offset: int = 1,
            *,
            dtype: torch.dtype = torch.bfloat16,
            requires_grad: bool = False,
        ) -> nn.Parameter:
            t = torch.empty(12, dtype=dtype, device="meta").as_strided((2, 3), stride, offset)
            return nn.Parameter(t, requires_grad=requires_grad)

        matching = strided_meta()
        assert accepts_bind_target(host, matching)

        non_matching = (
            strided_meta(stride=(1, 2)),
            strided_meta(offset=2),
            strided_meta(dtype=torch.float32),
            nn.Parameter(_make_sparse_meta((2, 3), dtype=torch.bfloat16), requires_grad=False),
            nn.Parameter(torch.zeros((2, 3), dtype=torch.bfloat16), requires_grad=False),
            strided_meta(requires_grad=True),
        )
        for bad in non_matching:
            assert not accepts_bind_target(host, bad)

    def test_rejects_meta_gguf_and_trellis_wrappers_cleanly(self) -> None:
        packed = packed_q4_0(8, 64)
        gguf_proto = nn.Module()
        gguf_proto.weight = nn.Parameter(GgufTensor.from_quantized(packed, quant_type=2), requires_grad=False)
        gguf_params, gguf_buffers = capture_module_entries(gguf_proto)

        meta_mod = nn.Module()
        meta_mod.weight = nn.Parameter(
            GgufTensor.from_quantized(torch.empty_like(packed, device="meta"), quant_type=2),
            requires_grad=False,
        )
        assert not accepts_bind_target(gguf_params["weight"], meta_mod.weight)
        with pytest.raises(ValueError, match="layout mismatch"):
            _bind_entries(gguf_params, gguf_buffers, meta_mod)

        for variable_rows in (False, True):
            trellis_proto = nn.Module()
            trellis_proto.weight = nn.Parameter(_make_trellis_weight(variable_rows=variable_rows), requires_grad=False)
            t_params, t_buffers = capture_module_entries(trellis_proto)

            meta_trellis_mod = nn.Module()
            meta_trellis_mod.weight = nn.Parameter(
                ConvRotTrellisTensor.from_quantized(
                    torch.empty(32 * (128 + 160) if variable_rows else (64, 1, 144), dtype=torch.uint8, device="meta"),
                    torch.empty((64, 1), dtype=torch.uint8, device="meta"),
                    torch.empty((64, 1), dtype=torch.float32, device="meta"),
                    block_size=256,
                    group_size=256,
                    row_offsets=torch.empty((65,), dtype=torch.int32, device="meta") if variable_rows else None,
                ),
                requires_grad=False,
            )
            assert not accepts_bind_target(t_params["weight"], meta_trellis_mod.weight)
            with pytest.raises(ValueError, match="layout mismatch"):
                _bind_entries(t_params, t_buffers, meta_trellis_mod)

    @staticmethod
    def _build_convrot_and_meta_nets(convrot_cls: Any):
        def make_convrot(seed: int) -> tuple[Any, torch.Tensor, torch.Tensor]:
            gen = torch.Generator().manual_seed(seed)
            q = torch.randint(-127, 128, (64, 64), dtype=torch.int8, generator=gen)
            s = torch.rand((64, 1), dtype=torch.float32, generator=gen) + 0.1
            return convrot_cls.from_quantized(q, s, group_size=64, logical_dtype=torch.bfloat16), q, s

        weights = [make_convrot(seed) for seed in (0, 1, 2)]
        proto = nn.Module()
        proto.head = nn.Linear(64, 64, bias=False, device="meta")
        proto.head.weight = nn.Parameter(weights[0][0], requires_grad=False)
        proto.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False, device="meta") for _ in range(2)])
        proto.blocks[0].weight = nn.Parameter(weights[1][0], requires_grad=False)
        proto.blocks[1].weight = nn.Parameter(weights[2][0], requires_grad=False)
        proto.requires_grad_(False)

        def make_meta_skeleton() -> nn.Module:
            with torch.device("meta"):
                net = nn.Module()
                net.head = nn.Linear(64, 64, bias=False, dtype=torch.float32)
                net.blocks = nn.ModuleList([nn.Linear(64, 64, bias=False, dtype=torch.float32) for _ in range(2)])
                net.requires_grad_(False)
                return net

        return proto, weights, make_meta_skeleton

    def test_binds_convrot_model_store_onto_meta_skeleton(self) -> None:
        convrot_mod = pytest.importorskip("piper_kernels.weights")
        convrot_cls = convrot_mod.ConvRotInt8Tensor
        proto, weights, make_meta_skeleton = self._build_convrot_and_meta_nets(convrot_cls)
        (_, head_q, head_s), (_, b0_q, b0_s), (_, b1_q, b1_s) = weights

        head_store = ModelStore.from_module(proto.head)
        sk_head = nn.Linear(64, 64, bias=False, dtype=torch.float32, device="meta")
        sk_head.weight.requires_grad_(False)
        head_store.bind(sk_head)
        assert isinstance(sk_head.weight.data, convrot_cls)
        assert torch.equal(sk_head.weight.data.qdata, head_q)
        assert torch.equal(sk_head.weight.data.scale, head_s)

        model_store = ModelStore.from_module(proto)
        sk1 = make_meta_skeleton()
        model_store.bind(sk1, OffloadConfig(offload_paths=("blocks",)))
        for idx, (exp_q, exp_s) in enumerate(((b0_q, b0_s), (b1_q, b1_s))):
            w = sk1.blocks[idx].weight.data
            assert isinstance(w, convrot_cls)
            assert torch.equal(w.qdata, exp_q)
            assert torch.equal(w.scale, exp_s)

        sk2 = make_meta_skeleton()
        model_store.bind(sk2, OffloadConfig(offload_paths=("blocks",)))
        assert isinstance(sk2.head.weight.data, convrot_cls)
        assert torch.equal(sk2.head.weight.data.qdata, head_q)
        for idx, (exp_q, exp_s) in enumerate(((b0_q, b0_s), (b1_q, b1_s))):
            w = sk2.blocks[idx].weight.data
            assert isinstance(w, convrot_cls)
            assert torch.equal(w.qdata, exp_q)
            assert torch.equal(w.scale, exp_s)

    def test_convrot_meta_bound_offloader_forward_parity(self) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CUDA/HIP device required")
        convrot_mod = pytest.importorskip("piper_kernels.weights")
        proto, _, make_meta_skeleton = self._build_convrot_and_meta_nets(convrot_mod.ConvRotInt8Tensor)

        model_store = ModelStore.from_module(proto)
        skeleton = make_meta_skeleton()
        offloader = model_store.bind(
            skeleton,
            OffloadConfig(offload_paths=("blocks",)),
        )

        x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
        with activated_model(offloader, "cuda"):
            actual = skeleton.blocks[1](skeleton.blocks[0](skeleton.head(x)))
        proto_off = ModelOffloader.from_module(
            proto,
            config=OffloadConfig(
                offload_paths=("blocks",),
                vram_budget_bytes=1024 * 1024 * 1024,
            ),
        )
        with activated_model(proto_off, "cuda"):
            expected = proto.blocks[1](proto.blocks[0](proto.head(x)))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bound_group_resolves_slots_once_at_build_and_reuses_wrappers_across_switches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def make_module() -> nn.Module:
        mod = nn.Module()
        mod.attn = nn.Module()
        shared = nn.Parameter(torch.arange(4, dtype=torch.float32), requires_grad=False)
        mod.attn.left = shared
        mod.attn.right = shared
        mod.attn.register_buffer("inv_freq", torch.tensor([1.0, 2.0]), persistent=False)
        return mod

    m1 = make_module()
    m2 = make_module()
    params, buffers = capture_module_entries(m1)

    resolve_calls = 0
    original_resolve = bound_group_mod.resolve_parent_leaf

    def counting_resolve(root: nn.Module, name: str) -> tuple[nn.Module, str]:
        nonlocal resolve_calls
        resolve_calls += 1
        return original_resolve(root, name)

    monkeypatch.setattr(bound_group_mod, "resolve_parent_leaf", counting_resolve)

    group1 = BoundGroup.build(m1, params, buffers)
    assert resolve_calls == 3  # 2 params + 1 buffer resolved once at build
    plan1 = group1.resolve_load_plan()

    left_host = params["attn.left"]
    shared_target = HostParamTarget(
        param=nn.Parameter(torch.zeros(4), requires_grad=False),
        target_layout=target_layout(left_host),
        gpu_target_bytes=gpu_target_bytes(left_host),
    )
    target = GroupTarget(
        params=(shared_target,),
        buffers=(torch.zeros(2),),
        nbytes=shared_target.gpu_target_bytes + 8,
        signature=plan1.signature,
    )

    plan1.install_target(target)
    group1.install_host()
    first_left = m1.attn.left
    assert m1.attn.right is first_left
    assert "inv_freq" in m1.attn._non_persistent_buffers_set
    assert resolve_calls == 3

    for _ in range(4):
        plan1.install_target(target)
        assert m1.attn.left is target.params[0].param
        assert m1.attn.right is target.params[0].param
        assert m1.attn.inv_freq is target.buffers[0]
        group1.install_host()
        assert m1.attn.left is first_left
        assert m1.attn.right is first_left
        assert m1.attn.inv_freq is buffers["attn.inv_freq"]

    assert resolve_calls == 3

    # Distinct bound groups still get distinct per-group resting wrappers.
    group2 = BoundGroup.build(m2, params, buffers)
    group2.install_host()
    assert resolve_calls == 6
    assert m2.attn.left is not first_left
    assert m2.attn.left is m2.attn.right


def test_install_raises_if_cached_param_or_buffer_slot_is_removed() -> None:
    module = nn.Module()
    module.weight = nn.Parameter(torch.ones(2), requires_grad=False)
    module.register_buffer("running", torch.ones(2))
    params, buffers = capture_module_entries(module)
    group = _bind_entries(params, buffers, module)
    plan = group.resolve_load_plan()
    weight_host = params["weight"]
    target = GroupTarget(
        params=(
            HostParamTarget(
                param=nn.Parameter(torch.zeros(2), requires_grad=False),
                target_layout=target_layout(weight_host),
                gpu_target_bytes=gpu_target_bytes(weight_host),
            ),
        ),
        buffers=(torch.zeros(2),),
        nbytes=gpu_target_bytes(weight_host) + 8,
        signature=plan.signature,
    )

    saved_param = module._parameters.pop("weight")
    try:
        with pytest.raises(RuntimeError, match="unexpectedly missing"):
            group.install_host()
    finally:
        module._parameters["weight"] = saved_param

    saved_buffer = module._buffers.pop("running")
    try:
        with pytest.raises(RuntimeError, match="unexpectedly missing"):
            plan.install_target(target)
    finally:
        module._buffers["running"] = saved_buffer


def test_flat_model_store_and_cross_group_target_recycling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = _patch_cpu_gpu_targets(monkeypatch)
    m0 = nn.Module()
    m0.weight = nn.Parameter(torch.full((2, 3), 1.0), requires_grad=False)
    m0.register_buffer("scale", torch.full((3,), 2.0))
    m1 = nn.Module()
    m1.weight = nn.Parameter(torch.full((2, 3), 5.0), requires_grad=False)
    m1.register_buffer("scale", torch.full((3,), 7.0))

    store_mod = ModelStore.from_module(m0)
    store_sd = ModelStore.from_state_dict({"weight": m0.weight.detach().clone(), "scale": m0.scale.clone()})
    assert store_mod.entry_names == store_sd.entry_names == frozenset({"weight", "scale"})
    assert store_mod.schema() == store_sd.schema()
    assert store_mod.cache_bytes == store_sd.cache_bytes

    # Two distinct BoundGroups with matching GroupSignature share one positional GroupTarget.
    p0, b0 = capture_module_entries(m0)
    p1, b1 = capture_module_entries(m1)
    g0 = BoundGroup.build(m0, p0, b0)
    g1 = BoundGroup.build(m1, p1, b1)
    plan0 = g0.resolve_load_plan()
    plan1 = g1.resolve_load_plan()
    assert plan0.signature == plan1.signature
    assert plan0.gpu_bytes == plan1.gpu_bytes

    shared_target = plan0.allocate_target(torch.device("cuda"))
    assert counts["allocated"] == 1
    plan0.copy_to_target(shared_target)
    plan0.install_target(shared_target)
    torch.testing.assert_close(m0.weight, torch.full((2, 3), 1.0))
    torch.testing.assert_close(m0.scale, torch.full((3,), 2.0))
    g0.install_host()

    plan1.copy_to_target(shared_target)
    plan1.install_target(shared_target)
    torch.testing.assert_close(m1.weight, torch.full((2, 3), 5.0))
    torch.testing.assert_close(m1.scale, torch.full((3,), 7.0))
    assert counts["allocated"] == 1
    assert counts["copied"] == 2


def test_cross_group_recycling_with_opposite_registration_order_and_alias_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = _patch_cpu_gpu_targets(monkeypatch)
    # Two groups register multiple params and buffers in opposite orders;
    # canonical slot sorting must keep positional targets aligned.
    m0 = nn.Module()
    m0.a = nn.Parameter(torch.full((2,), 1.0), requires_grad=False)
    m0.b = nn.Parameter(torch.full((3,), 2.0), requires_grad=False)
    m0.register_buffer("x", torch.full((2,), 10.0))
    m0.register_buffer("y", torch.full((3,), 20.0))

    m1 = nn.Module()
    m1.b = nn.Parameter(torch.full((3,), 4.0), requires_grad=False)
    m1.a = nn.Parameter(torch.full((2,), 3.0), requires_grad=False)
    m1.register_buffer("y", torch.full((3,), 40.0))
    m1.register_buffer("x", torch.full((2,), 30.0))

    g0 = BoundGroup.build(m0, *capture_module_entries(m0))
    g1 = BoundGroup.build(m1, *capture_module_entries(m1))
    plan0 = g0.resolve_load_plan()
    plan1 = g1.resolve_load_plan()
    assert plan0.signature == plan1.signature

    target = plan0.allocate_target(torch.device("cuda"))
    plan0.copy_to_target(target)
    plan0.install_target(target)
    torch.testing.assert_close(m0.a, torch.full((2,), 1.0))
    torch.testing.assert_close(m0.b, torch.full((3,), 2.0))
    torch.testing.assert_close(m0.x, torch.full((2,), 10.0))
    torch.testing.assert_close(m0.y, torch.full((3,), 20.0))
    g0.install_host()

    plan1.copy_to_target(target)
    plan1.install_target(target)
    torch.testing.assert_close(m1.a, torch.full((2,), 3.0))
    torch.testing.assert_close(m1.b, torch.full((3,), 4.0))
    torch.testing.assert_close(m1.x, torch.full((2,), 30.0))
    torch.testing.assert_close(m1.y, torch.full((3,), 40.0))
    assert counts["allocated"] == 2

    # Same shapes and names with tied vs distinct aliases must produce distinct signatures.
    tied = nn.Module()
    shared = nn.Parameter(torch.ones(2), requires_grad=False)
    tied.p0 = shared
    tied.p1 = shared
    distinct = nn.Module()
    distinct.p0 = nn.Parameter(torch.ones(2), requires_grad=False)
    distinct.p1 = nn.Parameter(torch.ones(2), requires_grad=False)

    g_tied = BoundGroup.build(tied, *capture_module_entries(tied))
    g_distinct = BoundGroup.build(distinct, *capture_module_entries(distinct))
    assert g_tied.resolve_load_plan().signature != g_distinct.resolve_load_plan().signature


def test_flat_model_store_deduplicates_shared_param_and_buffer_bytes() -> None:
    shared = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    store = ModelStore.from_state_dict({"w": shared, "b": shared})

    shell = nn.Module()
    shell.w = nn.Parameter(torch.empty(2, 3, device="meta"), requires_grad=False)
    shell.register_buffer("b", torch.empty(2, 3, device="meta"))
    offloader = store.bind(shell, OffloadConfig(offload_paths=()))
    try:
        assert store.cache_bytes == shared.nbytes
        assert offloader.cache_bytes == store.cache_bytes
    finally:
        offloader.deactivate()


def test_capture_rejects_overlapping_param_and_buffer_names_without_mutation() -> None:
    class _OverlappingModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dup = nn.Parameter(torch.ones(2), requires_grad=False)
            self._buf = torch.zeros(2)

        def named_buffers(
            self,
            prefix: str = "",
            recurse: bool = True,
            remove_duplicate: bool = True,
        ) -> Any:
            yield (f"{prefix}dup" if prefix else "dup", self._buf)

    module = _OverlappingModule()
    original = module.dup
    with pytest.raises(ValueError, match="overlapping parameter and buffer"):
        capture_module_entries(module)
    assert module.dup is original
