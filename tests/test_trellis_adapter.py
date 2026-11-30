"""Tests for transcoded ConvRotTrellisTensor -> ConvRotInt8Tensor offload via QuantizedCheckpointTensor."""

import pytest
import torch
import torch.nn.functional as F
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from torch import nn

from piper_offload import (
    Adapter,
    ModelStore,
    OffloadConfig,
    QuantizedCheckpointTensor,
    merge_adapter,
)
from piper_offload.host_param import HostParam
from piper_offload.lora import LoRATransform, ScaledLoRAFactor
from piper_offload.piper_quantized_adapter import PiperQuantizedAdapter
from piper_offload.tensor_adapter_registry import param_representation
from tests.conftest import resident_instance
from tests.test_model_store import _write_safetensors

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
ROWS = 64
BLOCK_SIZE = 256
GROUP_SIZE = 256


def _trellis_entry(
    seed: int,
    *,
    blocks: int = 1,
    num_bytes: int = 148,
    act_scale: float | None = None,
    block_size: int = BLOCK_SIZE,
    group_size: int = GROUP_SIZE,
    rows: int = ROWS,
    active_type: type[torch.Tensor] | None = ConvRotInt8Tensor,
) -> QuantizedCheckpointTensor:
    """Build a uniform ConvRotTrellisTensor QuantizedCheckpointTensor (Trellis v3)."""
    generator = torch.Generator().manual_seed(seed)
    bitstreams = torch.randint(
        0, 256, (rows, blocks, num_bytes), dtype=torch.uint8, generator=generator
    )
    codes = torch.randint(0x20, 0x80, (rows, blocks), dtype=torch.uint8, generator=generator)
    scale = torch.rand(rows, 1, generator=generator) * 1e-3 + 1e-4
    storage: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": codes,
        "scale": scale,
    }
    if act_scale is not None:
        storage["act_per_tensor_scale"] = torch.tensor(act_scale, dtype=torch.float32)
    return QuantizedCheckpointTensor(
        ConvRotTrellisTensor,
        storage=storage,
        metadata={"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
        active_type=active_type,
    )


def _variable_row_entry(
    seed: int,
    *,
    blocks: int = 1,
    widths: list[int] | None = None,
    act_scale: float | None = None,
    extra_bytes: int = 0,
    block_size: int = BLOCK_SIZE,
    group_size: int = GROUP_SIZE,
    active_type: type[torch.Tensor] | None = ConvRotInt8Tensor,
) -> QuantizedCheckpointTensor:
    """Build a variable-row ConvRotTrellisTensor QuantizedCheckpointTensor (Trellis v3)."""
    generator = torch.Generator().manual_seed(seed)
    resolved_widths = (
        [132] * (ROWS // 2) + [164] * (ROWS - ROWS // 2) if widths is None else widths
    )
    row_widths = torch.tensor(resolved_widths, dtype=torch.uint8)
    rows = len(resolved_widths)
    total_bytes = int(row_widths.sum(dtype=torch.int64).item()) * blocks + extra_bytes
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=generator)
    codes = torch.randint(0x20, 0x80, (rows, blocks), dtype=torch.uint8, generator=generator)
    scale = torch.rand(rows, 1, generator=generator) * 1e-3 + 1e-4
    storage: dict[str, torch.Tensor] = {
        "bitstreams": bitstreams,
        "block_scales": codes,
        "scale": scale,
        "row_widths": row_widths,
    }
    if act_scale is not None:
        storage["act_per_tensor_scale"] = torch.tensor(act_scale, dtype=torch.float32)
    return QuantizedCheckpointTensor(
        ConvRotTrellisTensor,
        storage=storage,
        metadata={"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
        active_type=active_type,
    )


def _decode(entry: QuantizedCheckpointTensor) -> ConvRotInt8Tensor:
    weight = entry.read_cpu()
    assert isinstance(weight, ConvRotTrellisTensor)
    tensors, metadata = weight.as_storage()
    cuda_weight = ConvRotTrellisTensor.from_storage(
        {name: t.cuda() for name, t in tensors.items()},
        metadata,
    )
    target = cuda_weight.empty_active(ConvRotInt8Tensor, device="cuda")
    cuda_weight.transcode_into(target)
    return target


class TestTrellisTranscodeSource:
    def test_entry_presents_logical_weight_and_transcoded_target_layout(self) -> None:
        entry = _trellis_entry(0, blocks=2, act_scale=0.05)
        assert entry.shape == (ROWS, 2 * BLOCK_SIZE)
        assert entry.resolved_active_type is ConvRotInt8Tensor
        assert entry.nbytes == ROWS * 2 * 148 + ROWS * 2 + ROWS * 4 + 4

        host = HostParam.from_entry(entry)
        assert host.logical_shape == (ROWS, 2 * BLOCK_SIZE)
        assert host.compute_dtype is torch.bfloat16
        assert host.cache_bytes == entry.nbytes
        assert host.gpu_target_bytes == ROWS * (2 * BLOCK_SIZE) + ROWS * 4 + 4

    def test_entry_equality_and_model_store_distinguish_active_type(self) -> None:
        storage = _trellis_entry(1).storage
        meta = {"block_size": BLOCK_SIZE, "group_size": GROUP_SIZE, "dtype": torch.bfloat16}
        direct = QuantizedCheckpointTensor(ConvRotTrellisTensor, storage=storage, metadata=meta)
        transcoded = QuantizedCheckpointTensor(
            ConvRotTrellisTensor,
            storage=storage,
            metadata=meta,
            active_type=ConvRotInt8Tensor,
        )
        assert direct.resolved_active_type is ConvRotTrellisTensor
        assert transcoded.resolved_active_type is ConvRotInt8Tensor
        assert direct != transcoded

        # ModelStore.from_state_dict must not coalesce distinct active_types over identical storage.
        shell = nn.Module()
        shell.a = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta")
        shell.b = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta")
        shell.requires_grad_(False)
        store = ModelStore.from_state_dict({"a.weight": direct, "b.weight": transcoded})
        inst = resident_instance(store.bind(shell))
        assert inst.params["a.weight"] is not inst.params["b.weight"]
        assert inst.params["a.weight"].gpu_target_bytes != inst.params["b.weight"].gpu_target_bytes

    def test_transcoded_target_layout_matches_across_rates_block_sizes_and_variable_rows(self) -> None:
        uniform = HostParam.from_entry(_trellis_entry(5, num_bytes=148))
        other_rate = HostParam.from_entry(_trellis_entry(5, num_bytes=116))
        other_block_size = HostParam.from_entry(_trellis_entry(5, blocks=2, block_size=128, num_bytes=76))
        variable = HostParam.from_entry(_variable_row_entry(5))
        other_group_size = HostParam.from_entry(_trellis_entry(5, group_size=64))
        with_act_scale = HostParam.from_entry(_trellis_entry(5, act_scale=0.1))

        assert uniform.target_layout == other_rate.target_layout
        assert uniform.target_layout == other_block_size.target_layout
        assert uniform.target_layout == variable.target_layout
        assert uniform.target_layout != other_group_size.target_layout
        assert uniform.target_layout != with_act_scale.target_layout

    def test_slice_rows_uniform_and_variable_row_preserves_active_type_and_act_scale(self) -> None:
        uniform = _trellis_entry(6, blocks=2, num_bytes=148, act_scale=0.2)
        u_slice = uniform.slice_rows(16, 48)
        assert u_slice.shape == (32, 2 * BLOCK_SIZE)
        assert u_slice.resolved_active_type is ConvRotInt8Tensor
        assert "act_per_tensor_scale" in u_slice.storage
        u_loaded = u_slice.read_cpu()
        assert isinstance(u_loaded, ConvRotTrellisTensor)
        assert u_loaded.shape == (32, 2 * BLOCK_SIZE)
        assert u_loaded.act_per_tensor_scale is not None
        assert float(u_loaded.act_per_tensor_scale) == pytest.approx(0.2)

        variable = _variable_row_entry(7, blocks=2, act_scale=0.3)
        _, v_slice, _ = variable.split((16, 32, ROWS - 48))
        assert v_slice.shape == (32, 2 * BLOCK_SIZE)
        assert v_slice.resolved_active_type is ConvRotInt8Tensor
        v_loaded = v_slice.read_cpu()
        assert isinstance(v_loaded, ConvRotTrellisTensor)
        assert v_loaded.row_widths is not None
        assert v_loaded.row_widths.shape == (32,)
        assert torch.equal(v_loaded.row_widths, torch.tensor([132] * 16 + [164] * 16, dtype=torch.uint8))

    def test_upfront_rejects_corrupt_ram_row_widths(self) -> None:
        bad_widths = torch.tensor([60] + [132] * (ROWS - 1), dtype=torch.uint8)
        with pytest.raises(ValueError, match="variable-row widths"):
            QuantizedCheckpointTensor(
                ConvRotTrellisTensor,
                storage={
                    "bitstreams": torch.zeros(ROWS * 132, dtype=torch.uint8),
                    "block_scales": torch.full((ROWS, 1), 0x40, dtype=torch.uint8),
                    "scale": torch.ones((ROWS, 1), dtype=torch.float32),
                    "row_widths": bad_widths,
                },
                metadata={"block_size": BLOCK_SIZE, "group_size": GROUP_SIZE, "dtype": torch.bfloat16},
                active_type=ConvRotInt8Tensor,
            )

    def test_cpu_activation_rejected_before_shell_mutation(self) -> None:
        entry = _trellis_entry(8)
        model = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta").requires_grad_(False)
        store = ModelStore.from_state_dict({"weight": entry})
        offloader = store.bind(model)

        with pytest.raises(ValueError, match="requires CUDA activation"):
            offloader.activate("cpu")

    def test_rejects_permanent_merge_for_direct_and_transcoded_trellis(self) -> None:
        weight = _trellis_entry(9).read_cpu()
        model = nn.Sequential(nn.Linear(BLOCK_SIZE, ROWS, bias=False))
        model[0].weight = nn.Parameter(weight, requires_grad=False)
        adapter = Adapter.from_state_dict(
            {
                "0.lora_A.weight": torch.randn(4, BLOCK_SIZE),
                "0.lora_B.weight": torch.randn(ROWS, 4),
            }
        )
        with pytest.raises(ValueError, match="does not support"):
            merge_adapter(model, [(adapter, 1.0)])

        # Transcoded entry as a scaled ParameterValue is also rejected for permanent merge.
        meta_model = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta").requires_grad_(False)
        scaled_adapter = Adapter.from_state_dict(
            {"weight": _trellis_entry(9)},
            scale_parameter_values=True,
        )
        with pytest.raises(ValueError, match="Permanent updates to transcoded ConvRotTrellisTensor"):
            merge_adapter(meta_model, [(scaled_adapter, 0.5)])
        assert meta_model.weight.is_meta

    def test_model_store_bind_accepts_differing_rates_and_rejects_target_mismatches(self) -> None:
        base = _trellis_entry(18, num_bytes=148)
        store = ModelStore.from_state_dict({"weight": base})

        # Plain meta skeleton and matching ConvRotInt8Tensor shell bind cleanly.
        meta_shell = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta").requires_grad_(False)
        store.bind(meta_shell)
        assert isinstance(param_representation(meta_shell.weight), ConvRotTrellisTensor)

        int8_shell = nn.Linear(BLOCK_SIZE, ROWS, bias=False).requires_grad_(False)
        int8_shell.weight = nn.Parameter(
            ConvRotInt8Tensor.from_quantized(
                torch.zeros((ROWS, BLOCK_SIZE), dtype=torch.int8),
                torch.ones((ROWS, 1), dtype=torch.float32),
                group_size=GROUP_SIZE,
            ),
            requires_grad=False,
        )
        store.bind(int8_shell)
        assert isinstance(param_representation(int8_shell.weight), ConvRotTrellisTensor)

        # Differing target layout metadata rejects bind.
        bad_group_shell = nn.Linear(BLOCK_SIZE, ROWS, bias=False).requires_grad_(False)
        bad_group_shell.weight = nn.Parameter(
            ConvRotInt8Tensor.from_quantized(
                torch.zeros((ROWS, BLOCK_SIZE), dtype=torch.int8),
                torch.ones((ROWS, 1), dtype=torch.float32),
                group_size=64,
            ),
            requires_grad=False,
        )
        with pytest.raises(ValueError, match="layout mismatch"):
            store.bind(bad_group_shell)


class TestTrellisActivation:
    @CUDA
    def test_activation_decodes_into_convrot_int8(self) -> None:
        entry = _trellis_entry(7)
        model = nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta").requires_grad_(False)
        store = ModelStore.from_state_dict({"weight": entry})
        offloader = store.bind(model)

        offloader.activate("cuda")
        try:
            actual = param_representation(model.weight)
            expected = _decode(entry)
            assert isinstance(actual, ConvRotInt8Tensor)
            assert actual.group_size == GROUP_SIZE
            assert torch.equal(actual.qdata, expected.qdata)
            assert torch.equal(actual.scale, expected.scale)
        finally:
            offloader.deactivate()

        assert isinstance(param_representation(model.weight), ConvRotTrellisTensor)

    @CUDA
    def test_refill_reuses_the_target_and_carries_the_activation_scale(self) -> None:
        first = _trellis_entry(8, num_bytes=148, act_scale=0.05)
        second = _trellis_entry(9, num_bytes=116, act_scale=0.25)
        backing = HostParam.from_entry(first)
        state = backing.allocate_gpu_storage(torch.device("cuda"))
        assert not hasattr(state, "staging")
        actual = param_representation(backing.make_gpu_param(state))
        backing.copy_to_gpu(state)
        qdata_pointer = actual.qdata.data_ptr()

        HostParam.from_entry(second).copy_to_gpu(state)
        torch.cuda.synchronize()

        expected = _decode(second)
        assert actual.qdata.data_ptr() == qdata_pointer
        assert torch.equal(actual.qdata, expected.qdata)
        assert torch.equal(actual.scale, expected.scale)
        assert float(actual.act_per_tensor_scale) == pytest.approx(0.25)

    @CUDA
    def test_refill_reuses_target_across_different_block_sizes(self) -> None:
        first = _trellis_entry(30, blocks=1, block_size=256, num_bytes=148)
        second = _trellis_entry(31, blocks=2, block_size=128, num_bytes=76)
        backing = HostParam.from_entry(first)
        state = backing.allocate_gpu_storage(torch.device("cuda"))
        actual = param_representation(backing.make_gpu_param(state))
        backing.copy_to_gpu(state)
        qdata_pointer = actual.qdata.data_ptr()

        HostParam.from_entry(second).copy_to_gpu(state)
        torch.cuda.synchronize()

        expected = _decode(second)
        assert actual.qdata.data_ptr() == qdata_pointer
        assert torch.equal(actual.qdata, expected.qdata)
        assert torch.equal(actual.scale, expected.scale)

    @CUDA
    def test_lora_merges_into_the_decoded_target(self) -> None:
        entry = _trellis_entry(10)
        backing = HostParam.from_entry(entry)
        a, b, strength = torch.randn(4, BLOCK_SIZE), torch.randn(ROWS, 4), 0.25
        transform = LoRATransform([ScaledLoRAFactor.from_tensors(a, b, strength)])
        transform.validate_host_param(backing)
        state = backing.allocate_gpu_storage(torch.device("cuda"))
        active = backing.make_gpu_param(state)
        backing.copy_to_gpu(state)

        transform.apply_parameter(active)

        actual = param_representation(active)
        expected = _decode(entry)
        expected.addmm_(
            b.to(device="cuda", dtype=torch.bfloat16),
            a.to(device="cuda", dtype=torch.bfloat16),
            alpha=strength,
        )
        torch.testing.assert_close(actual.qdata, expected.qdata)
        torch.testing.assert_close(actual.scale, expected.scale)

    @CUDA
    def test_variable_row_activation_decodes_into_convrot_int8(self) -> None:
        entry = _variable_row_entry(11, blocks=2, extra_bytes=8)
        model = nn.Linear(2 * BLOCK_SIZE, ROWS, bias=False, device="meta").requires_grad_(False)
        store = ModelStore.from_state_dict({"weight": entry})
        offloader = store.bind(model)

        offloader.activate("cuda")
        try:
            actual = param_representation(model.weight)
            expected = _decode(entry)
            assert isinstance(actual, ConvRotInt8Tensor)
            assert actual.group_size == GROUP_SIZE
            assert torch.equal(actual.qdata, expected.qdata)
            assert torch.equal(actual.scale, expected.scale)
        finally:
            offloader.deactivate()

        resting = param_representation(model.weight)
        assert isinstance(resting, ConvRotTrellisTensor)
        assert resting.row_widths is not None

    @CUDA
    def test_variable_row_refill_reuses_target_across_different_row_distributions(self) -> None:
        first = _variable_row_entry(
            12, blocks=2, widths=[132] * 32 + [164] * 32, act_scale=0.05
        )
        second = _variable_row_entry(
            13, blocks=2, widths=[116] * 32 + [148] * 32, act_scale=0.25
        )
        backing = HostParam.from_entry(first)
        state = backing.allocate_gpu_storage(torch.device("cuda"))
        assert not hasattr(state, "staging")
        actual = param_representation(backing.make_gpu_param(state))
        backing.copy_to_gpu(state, non_blocking=True)
        qdata_pointer = actual.qdata.data_ptr()

        HostParam.from_entry(second).copy_to_gpu(state, non_blocking=True)
        torch.cuda.synchronize()

        expected = _decode(second)
        assert actual.qdata.data_ptr() == qdata_pointer
        assert torch.equal(actual.qdata, expected.qdata)
        assert torch.equal(actual.scale, expected.scale)
        assert float(actual.act_per_tensor_scale) == pytest.approx(0.25)

    @CUDA
    def test_variable_row_two_bit_activation_and_refill_decode_into_convrot_int8(self) -> None:
        first = _variable_row_entry(22, blocks=2, widths=[68] * 32 + [132] * 32)
        second = _variable_row_entry(23, blocks=2, widths=[100] * 32 + [68] * 32)
        backing = HostParam.from_entry(first)
        state = backing.allocate_gpu_storage(torch.device("cuda"))
        actual = param_representation(backing.make_gpu_param(state))

        backing.copy_to_gpu(state, non_blocking=True)
        torch.cuda.synchronize()
        expected_first = _decode(first)
        assert torch.equal(actual.qdata, expected_first.qdata)
        assert torch.equal(actual.scale, expected_first.scale)

        HostParam.from_entry(second).copy_to_gpu(state, non_blocking=True)
        torch.cuda.synchronize()
        expected_second = _decode(second)
        assert torch.equal(actual.qdata, expected_second.qdata)
        assert torch.equal(actual.scale, expected_second.scale)

    @CUDA
    def test_variable_row_and_uniform_streaming_blocks_share_target_and_merge_lora(self) -> None:
        class _BlockModel(nn.Module):
            def __init__(self, count: int) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta") for _ in range(count)]
                )
                self.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.blocks[0](x)
                for block in self.blocks[1:]:
                    out = out + block(x)
                return out

        entries = (
            _variable_row_entry(14, widths=[132] * 32 + [164] * 32),
            _variable_row_entry(15, widths=[116] * 32 + [148] * 32),
            _trellis_entry(16, num_bytes=148),
        )
        model = _BlockModel(len(entries))
        store = ModelStore.from_state_dict(
            {f"blocks.{idx}.weight": entry for idx, entry in enumerate(entries)}
        )

        torch.manual_seed(17)
        factors = [(torch.randn(4, BLOCK_SIZE), torch.randn(ROWS, 4)) for _ in entries]
        adapter = Adapter.from_state_dict(
            {
                key: tensor
                for idx, (a, b) in enumerate(factors)
                for key, tensor in (
                    (f"blocks.{idx}.lora_A.weight", a),
                    (f"blocks.{idx}.lora_B.weight", b),
                )
            }
        )

        x = torch.randn(8, BLOCK_SIZE, device="cuda", dtype=torch.bfloat16)
        expected = torch.zeros((8, ROWS), device="cuda", dtype=torch.bfloat16)
        for entry, (a, b) in zip(entries, factors, strict=True):
            decoded = _decode(entry)
            decoded.addmm_(
                b.to(device="cuda", dtype=torch.bfloat16),
                a.to(device="cuda", dtype=torch.bfloat16),
                alpha=0.25,
            )
            expected = expected + F.linear(x, decoded)

        seen_ptrs: list[int] = []
        handles = [
            block.register_forward_hook(
                lambda mod, _inp, _out: seen_ptrs.append(
                    param_representation(mod.weight).qdata.data_ptr()
                )
            )
            for block in model.blocks
        ]

        offloader = store.bind(model, OffloadConfig(offload_paths=("blocks",)))
        offloader.activate(
            "cuda",
            adapters=[adapter],
            adapter_strengths=[0.25],
            stochastic_rounding=False,
        )
        try:
            with torch.inference_mode():
                actual = model(x)
                torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected)
            # Active + lookahead share a 2-target pool across all 3 blocks: block 2 reuses block 0.
            assert len(seen_ptrs) == 3
            assert len(set(seen_ptrs)) == 2
            assert seen_ptrs[2] == seen_ptrs[0]
        finally:
            for handle in handles:
                handle.remove()
            offloader.deactivate()

    @CUDA
    def test_mixed_rate_streaming_blocks_share_two_target_pool_and_merge_lora(self) -> None:
        class _BlockModel(nn.Module):
            def __init__(self, count: int) -> None:
                super().__init__()
                self.blocks = nn.ModuleList(
                    [nn.Linear(BLOCK_SIZE, ROWS, bias=False, device="meta") for _ in range(count)]
                )
                self.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.blocks[0](x)
                for block in self.blocks[1:]:
                    out = out + block(x)
                return out

        entries = (
            _trellis_entry(24, num_bytes=116),
            _trellis_entry(25, num_bytes=148),
            _trellis_entry(26, num_bytes=180),
        )
        model = _BlockModel(len(entries))
        store = ModelStore.from_state_dict(
            {f"blocks.{idx}.weight": entry for idx, entry in enumerate(entries)}
        )

        torch.manual_seed(27)
        factors = [(torch.randn(4, BLOCK_SIZE), torch.randn(ROWS, 4)) for _ in entries]
        adapter = Adapter.from_state_dict(
            {
                key: tensor
                for idx, (a, b) in enumerate(factors)
                for key, tensor in (
                    (f"blocks.{idx}.lora_A.weight", a),
                    (f"blocks.{idx}.lora_B.weight", b),
                )
            }
        )

        x = torch.randn(8, BLOCK_SIZE, device="cuda", dtype=torch.bfloat16)
        expected = torch.zeros((8, ROWS), device="cuda", dtype=torch.bfloat16)
        for entry, (a, b) in zip(entries, factors, strict=True):
            decoded = _decode(entry)
            decoded.addmm_(
                b.to(device="cuda", dtype=torch.bfloat16),
                a.to(device="cuda", dtype=torch.bfloat16),
                alpha=0.25,
            )
            expected = expected + F.linear(x, decoded)

        seen_ptrs: list[int] = []
        handles = [
            block.register_forward_hook(
                lambda mod, _inp, _out: seen_ptrs.append(
                    param_representation(mod.weight).qdata.data_ptr()
                )
            )
            for block in model.blocks
        ]

        offloader = store.bind(model, OffloadConfig(offload_paths=("blocks",)))
        offloader.activate(
            "cuda",
            adapters=[adapter],
            adapter_strengths=[0.25],
            stochastic_rounding=False,
        )
        try:
            with torch.inference_mode():
                actual = model(x)
                torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected)
            assert len(seen_ptrs) == 3
            assert len(set(seen_ptrs)) == 2
            assert seen_ptrs[2] == seen_ptrs[0]
        finally:
            for handle in handles:
                handle.remove()
            offloader.deactivate()

    @CUDA
    def test_resident_activation_retains_no_permanent_staging_vram(self) -> None:
        entries = [_trellis_entry(100 + idx, rows=512, blocks=2, num_bytes=148) for idx in range(8)]
        layers = [nn.Linear(512, 512, bias=False, device="meta").requires_grad_(False) for _ in entries]
        model = nn.Sequential(*layers)
        store = ModelStore.from_state_dict({f"{idx}.weight": entry for idx, entry in enumerate(entries)})
        offloader = store.bind(model)

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        offloader.activate("cuda")
        try:
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() - baseline
            target_bytes = sum(
                param_representation(layer.weight).qdata.nbytes
                + param_representation(layer.weight).scale.nbytes
                for layer in layers
            )
            packed_bytes = sum(entry.nbytes for entry in entries)
            assert allocated <= target_bytes + 16 * 1024
            assert allocated < target_bytes + packed_bytes // 2
        finally:
            offloader.deactivate()

    @CUDA
    def test_file_backed_corrupt_row_widths_rejected_before_staging(self, tmp_path) -> None:
        from piper_offload import LazyStateDict

        bad_widths = torch.tensor([60] + [132] * (ROWS - 1), dtype=torch.uint8)
        st_path = tmp_path / "corrupt_trellis.safetensors"
        _write_safetensors(
            st_path,
            {
                "bitstreams": torch.zeros(ROWS * 132, dtype=torch.uint8),
                "block_scales": torch.full((ROWS, 1), 0x40, dtype=torch.uint8),
                "scale": torch.ones((ROWS, 1), dtype=torch.float32),
                "row_widths": bad_widths,
            },
        )
        state_dict = LazyStateDict.open(st_path)
        entry = QuantizedCheckpointTensor(
            ConvRotTrellisTensor,
            storage={
                "bitstreams": state_dict["bitstreams"],
                "block_scales": state_dict["block_scales"],
                "scale": state_dict["scale"],
                "row_widths": state_dict["row_widths"],
            },
            metadata={"block_size": BLOCK_SIZE, "group_size": GROUP_SIZE, "dtype": torch.bfloat16},
            active_type=ConvRotInt8Tensor,
        )
        host = HostParam.from_entry(entry)
        gpu_state = host.allocate_gpu_storage(torch.device("cuda"))
        with pytest.raises(ValueError, match="variable-row widths"):
            PiperQuantizedAdapter.copy_to_gpu(host.host_state, gpu_state)
