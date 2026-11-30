"""Real CPU compilation over checkpoint weights and across device activations."""

import pytest
import torch
from torch import nn

from piper_offload import (
    BlockCompileConfig,
    LazyStateDict,
    ModelStore,
    OffloadConfig,
    QuantizedCheckpointTensor,
)
from piper_offload.pin_manager import host_pin_manager
from tests._block_compile_helpers import _BlockModel, _make_offloader
from tests.conftest import activated_model, offloaded_units, residency_engine
from tests.test_checkpoint import _write


@pytest.mark.parametrize("vram_budget_bytes", [None, 1024 * 1024 * 1024])
def test_cpu_compilation_preserves_quantized_checkpoint_storage(
    tmp_path, monkeypatch, vram_budget_bytes
):
    int8 = pytest.importorskip("piper_kernels.weights.convrot.int8")
    torch.manual_seed(2081)
    ref = _BlockModel(width=64)
    storage = {}
    for index, block in enumerate(ref.blocks):
        weight = int8.ConvRotInt8Tensor.from_hp(block.proj.weight, group_size=16)
        block.proj.weight = nn.Parameter(weight, requires_grad=False)
        storage[f"{index}.qdata"] = weight.qdata
        storage[f"{index}.scale"] = weight.scale
    path = tmp_path / "weights.safetensors"
    _write(path, storage)
    original_bytes = path.read_bytes()

    inputs = [torch.randn(2, 64), torch.randn(3, 64)]
    with torch.inference_mode():
        expected = [ref(value) for value in inputs]

    state_dict = LazyStateDict.open(path)
    entries = {
        f"blocks.{index}.proj.weight": QuantizedCheckpointTensor(
            int8.ConvRotInt8Tensor,
            storage={
                "qdata": state_dict[f"{index}.qdata"],
                "scale": state_dict[f"{index}.scale"],
            },
            metadata={
                "group_size": 16,
                "dtype": torch.float32,
            },
        )
        for index in range(len(ref.blocks))
    }
    with torch.device("meta"):
        model = _BlockModel(width=64)

    def forbid_pin(*args, **kwargs):
        pytest.fail("CPU block compilation must not acquire a pin lease")

    monkeypatch.setattr(host_pin_manager, "acquire", forbid_pin)
    store = ModelStore.from_state_dict(entries)
    offloader = store.bind(
        model,
        OffloadConfig(
            offload_paths=("blocks",),
            vram_budget_bytes=vram_budget_bytes,
            block_compile=BlockCompileConfig(fullgraph=True),
        ),
    )

    from piper_offload._host_weights import storage_sources

    def backing():
        return [
            tuple(storage_sources(hp))
            for unit in offloaded_units(offloader)
            for hp in unit.params.values()
        ]

    original_backing = backing()
    for _ in range(2):
        with activated_model(offloader, "cpu"), torch.inference_mode():
            for value, reference in zip(inputs, expected, strict=True):
                torch.testing.assert_close(model(value), reference, rtol=1e-4, atol=1e-5)
            engine = residency_engine(offloader)
            assert engine.pool is None
            assert engine._block_compile.installed
            assert backing() == original_backing
        assert all("forward" not in block.__dict__ for block in model.blocks)
        assert backing() == original_backing
    assert path.read_bytes() == original_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vram_budget_bytes", [None, 1024 * 1024 * 1024])
def test_compilation_switches_between_cpu_and_cuda(vram_budget_bytes):
    torch.manual_seed(2082)
    model = _BlockModel()
    value = torch.randn(3, 8)
    with torch.inference_mode():
        expected = model(value)
    offloader = _make_offloader(
        model,
        vram_budget_bytes=vram_budget_bytes,
        block_compile=BlockCompileConfig(fullgraph=True),
    )
    host_pointers = [param.data_ptr() for param in model.parameters()]
    for device in ("cpu", "cuda", "cpu", "cuda"):
        with activated_model(offloader, device), torch.inference_mode():
            actual = model(value.to(device)).cpu()
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            assert all("forward" in block.__dict__ for block in model.blocks)
        assert all("forward" not in block.__dict__ for block in model.blocks)
        assert [param.data_ptr() for param in model.parameters()] == host_pointers
