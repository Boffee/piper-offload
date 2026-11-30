"""Physical host storage enumeration without materialization or movement."""

import pytest
import torch
from torch import nn

import piper_offload._host_weights as host_weights_module
from piper_offload import ParameterValue
from piper_offload._host_weights import (
    buffer_target_layout,
    capture_host_buffer,
    capture_host_param,
    storage_sources,
    weight_cache_bytes,
)
from piper_offload.host_module import HostModuleStore
from tests.test_quantized_parameter_value import _QUANT_KINDS, _make_quantized


def _unexpected_materialization(*args: object, **kwargs: object) -> None:
    raise AssertionError("storage enumeration must not materialize tensors")


@pytest.mark.parametrize("kind", _QUANT_KINDS)
def test_quantized_storage_is_complete_and_reuses_backing(
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backing = ParameterValue.from_tensor(_make_quantized(kind)).backing
    expected_bytes = weight_cache_bytes(backing)
    for fn_name in ("capture_host_param", "make_cpu_param", "materialize_cpu_param", "alloc_gpu_target"):
        monkeypatch.setattr(host_weights_module, fn_name, _unexpected_materialization)

    tensors = storage_sources(backing)
    repeated = storage_sources(backing)

    assert tensors
    assert all(type(tensor) is torch.Tensor for tensor in tensors)
    assert all(tensor.device.type == "cpu" and tensor.layout is torch.strided for tensor in tensors)
    assert all(not tensor.is_pinned() for tensor in tensors)
    assert sum(tensor.nbytes for tensor in tensors) == expected_bytes
    assert len({id(tensor) for tensor in tensors}) == len(tensors)
    assert tuple(map(id, repeated)) == tuple(map(id, tensors))


@pytest.mark.parametrize("shape", [(3, 4), (0, 4)])
def test_plain_storage_reuses_backing_including_empty_tensors(
    shape: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = nn.Parameter(torch.empty(shape), requires_grad=False)
    backing = capture_host_param(parameter)
    monkeypatch.setattr(host_weights_module, "make_cpu_param", _unexpected_materialization)

    (tensor,) = storage_sources(backing)

    assert tensor is backing
    assert tensor.untyped_storage().data_ptr() == parameter.untyped_storage().data_ptr()
    assert tensor.shape == shape
    assert tensor.nbytes == weight_cache_bytes(backing)


def test_meta_parameter_has_no_physical_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    backing = capture_host_param(nn.Parameter(torch.empty(3, 4, device="meta"), requires_grad=False))
    monkeypatch.setattr(host_weights_module, "make_cpu_param", _unexpected_materialization)
    monkeypatch.setattr(host_weights_module, "materialize_cpu_param", _unexpected_materialization)

    assert storage_sources(backing) == ()


def test_buffer_enumeration_preserves_shared_storage_and_view_layout() -> None:
    backing = capture_host_buffer(torch.arange(12))
    view = backing[3::2]

    (whole,) = storage_sources(backing)
    (part,) = storage_sources(view)

    assert whole is backing
    assert part is view
    assert buffer_target_layout(view) == ((5,), (2,), view.dtype, torch.strided)
    assert part.untyped_storage().data_ptr() == whole.untyped_storage().data_ptr()
    assert part.data_ptr() != whole.data_ptr()
    assert part.storage_offset() == 3
    assert part.stride() == (2,)
    assert part.untyped_storage().nbytes() > part.nbytes


def test_tied_names_enumerate_the_same_backing() -> None:
    module = nn.Module()
    module.weight = nn.Parameter(torch.randn(3, 4), requires_grad=False)
    module.tied_weight = module.weight
    buffer = torch.randn(4)
    module.register_buffer("buffer", buffer)
    module.register_buffer("tied_buffer", buffer)
    store = HostModuleStore.from_module(module)

    assert storage_sources(store.params["weight"])[0] is storage_sources(store.params["tied_weight"])[0]
    assert store.buffers["buffer"] is store.buffers["tied_buffer"]
