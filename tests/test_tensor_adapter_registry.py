"""Tests for static tensor-adapter dispatch and package import hygiene."""

import subprocess
import sys
from typing import cast

import pytest
import torch
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.gguf import GgufTensor

import piper_offload
from piper_offload.dtensor_adapter import DTensorAdapter
from piper_offload.piper_quantized_adapter import (
    PiperQuantizedAdapter,
    StructuredHost,
    _PiperQuantizedMeta,
    _ProjectedStructuredShard,
    _ProjectedStructuredShardAdapter,
)
from piper_offload.tensor_adapter_registry import select_adapter, tensor_id
from piper_offload.tensor_adapters import RegularAdapter
from tests._gguf_helpers import packed_q4_0


def test_package_import_does_not_require_triton() -> None:
    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def import_without_triton("
        "name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if name == 'triton' or name.startswith('triton.'):\n"
        "        raise ModuleNotFoundError("
        "'No module named triton', name='triton')\n"
        "    return real_import(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = import_without_triton\n"
        "import piper_offload\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_package_import_does_not_require_dtensor() -> None:
    script = """
import sys
# Model a minimal installation without optional distributed modules.
sys.modules['torchao'] = None
sys.modules['numpy'] = None
sys.modules['torch.distributed.tensor'] = None
import torch
import piper_offload
from piper_offload._dtensor import DTENSOR_AVAILABLE
from piper_offload.host_param import HostParam

assert not DTENSOR_AVAILABLE
weight = torch.nn.Parameter(torch.arange(6.0), requires_grad=False)
host = HostParam(weight)
assert torch.equal(host.make_cpu_param(), weight)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


class _ExternalTensor(torch.Tensor):
    pass


def _external_tensor() -> _ExternalTensor:
    return cast(
        _ExternalTensor,
        torch.Tensor._make_subclass(
            _ExternalTensor,
            torch.arange(4, dtype=torch.float32),
            False,
        ),
    )


def test_external_adapter_registration_is_not_public() -> None:
    assert "register_adapter" not in piper_offload.__all__
    assert "TensorAdapter" not in piper_offload.__all__
    assert not hasattr(piper_offload, "register_adapter")
    assert not hasattr(piper_offload, "TensorAdapter")


def test_static_adapter_dispatch_and_unsupported_rejection() -> None:
    plain = torch.arange(4, dtype=torch.float32)
    assert isinstance(select_adapter(plain), RegularAdapter)
    assert tensor_id(plain)[0] == "regular"

    gguf = GgufTensor.from_quantized(packed_q4_0(8, 64), quant_type=2)
    assert isinstance(select_adapter(gguf), PiperQuantizedAdapter)
    assert tensor_id(gguf)[0] == PiperQuantizedAdapter._TAG

    proj = _ProjectedStructuredShard(
        StructuredHost(
            storage=(
                torch.empty((8, 64), dtype=torch.int8),
                torch.empty((8, 1), dtype=torch.float32),
            ),
            meta=_PiperQuantizedMeta(
                wrapper_type=ConvRotInt8Tensor,
                storage_names=("qdata", "scale"),
                metadata=(("dtype", torch.bfloat16), ("group_size", 64)),
                active_type=ConvRotInt8Tensor,
            ),
            logical_shape=(8, 64),
            target_shapes=((8, 64), (8, 1)),
        ),
        torch.empty((8, 64), dtype=torch.bfloat16, device="meta"),
        ("proj",),
    )
    assert isinstance(select_adapter(proj), _ProjectedStructuredShardAdapter)

    with pytest.raises(NotImplementedError, match="Unsupported tensor type"):
        select_adapter(_external_tensor())


def test_dtensor_outer_wrapper_precedes_inner_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        DTensorAdapter,
        "matches",
        classmethod(lambda _cls, _tensor: True),
    )
    assert isinstance(select_adapter(torch.zeros(1)), DTensorAdapter)


def test_removed_torchao_formats_are_not_matched() -> None:
    pytest.importorskip("torchao.quantization")
    proto_f8_mod = pytest.importorskip(
        "torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor"
    )
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerTensor
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import (
        Float8Tensor,
        QuantizeTensorToFloat8Kwargs,
    )

    layer = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
    quantize_(layer, Int8WeightOnlyConfig(version=2))
    samples: list[torch.Tensor] = [
        Float8Tensor.from_hp(torch.randn(16, 64, dtype=torch.bfloat16)),
        proto_f8_mod.PrototypeFloat8Tensor.from_hp(
            torch.randn(16, 64, dtype=torch.bfloat16),
            granularity=PerTensor(),
            act_quant_kwargs=QuantizeTensorToFloat8Kwargs(granularity=PerTensor()),
            act_quant_scale=torch.tensor(0.5, dtype=torch.float32),
        ),
        layer.weight.data,
        MXTensor.to_mx(torch.randn(16, 64, dtype=torch.bfloat16), torch.float8_e4m3fn, block_size=32),
        NVFP4Tensor.to_nvfp4(torch.randn(16, 64, dtype=torch.bfloat16), is_swizzled_scales=False),
    ]
    for sample in samples:
        with pytest.raises(NotImplementedError, match="Unsupported tensor type"):
            select_adapter(sample)
