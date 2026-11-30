"""Static tensor adapter dispatch and tensor identity.

Piper Offload handles a closed set of tensor representations:
``DTensor``, ``piper_kernels.weights.QuantizedWeight`` subclasses (and resting
projected quantized shards), and plain ``torch.Tensor``.
"""

from typing import Any

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._dtensor import local_shard
from .dtensor_adapter import DTensorAdapter
from .piper_quantized_adapter import (
    PiperQuantizedAdapter,
    _ProjectedStructuredShard,
    _ProjectedStructuredShardAdapter,
)
from .quantized_checkpoint_tensor import weight_capabilities
from .tensor_adapters import RegularAdapter, TensorAdapter


def select_adapter(t: torch.Tensor) -> TensorAdapter[Any, Any]:
    """Return the built-in adapter that handles ``t``."""
    if DTensorAdapter.matches(t):
        return DTensorAdapter()
    if PiperQuantizedAdapter.matches(t):
        return PiperQuantizedAdapter()
    if _ProjectedStructuredShardAdapter.matches(t):
        return _ProjectedStructuredShardAdapter()
    if RegularAdapter.matches(t):
        return RegularAdapter()
    raise NotImplementedError(
        f"Unsupported tensor type {type(t).__name__!r}. "
        "Piper Offload supports plain torch.Tensor, DTensor, and "
        "piper_kernels.weights.QuantizedWeight subclasses."
    )


def tensor_id(t: torch.Tensor) -> tuple[Any, ...]:
    """Adapter-defined tensor identity for tied-weight detection."""
    return select_adapter(t).tensor_id(t)


def param_representation(param: torch.Tensor) -> torch.Tensor:
    """Return the tensor that carries ``param``'s adapter representation."""
    if type(param) is nn.Parameter or type(param) is torch.Tensor:
        return param.data
    return param


def requires_activation(tensor: torch.Tensor) -> bool:
    """Whether a stored representation needs Offload activation before module execution.

    Storage-only quantized weights (``capabilities.direct_execution == False``,
    such as ``GgufTensor``) and resting non-canonical projected quantized
    shards require CUDA activation before execution. Other supported tensors
    can execute directly in their stored representation.
    """
    representation = param_representation(tensor)
    local = local_shard(representation)
    if isinstance(local, _ProjectedStructuredShard):
        return True
    if isinstance(local, QuantizedWeight):
        default_active = local.default_active_type
        return (
            default_active is not None
            and default_active is not type(local)
            and not weight_capabilities(local).direct_execution
        )
    return False


def param_tensor_id(param: nn.Parameter) -> tuple[Any, ...]:
    """Return an adapter-defined tensor identity for a parameter."""
    if param.is_meta or param.numel() == 0:
        return ("__identity_param__", id(param))
    return tensor_id(param_representation(param))


def buffer_tensor_id(buffer: torch.Tensor) -> tuple[Any, ...]:
    """Return an adapter-defined tensor identity for a registered buffer."""
    if buffer.numel() == 0:
        return ("__empty_buf__", id(buffer))
    return tensor_id(buffer)


__all__ = [
    "buffer_tensor_id",
    "param_representation",
    "param_tensor_id",
    "requires_activation",
    "select_adapter",
    "tensor_id",
]
