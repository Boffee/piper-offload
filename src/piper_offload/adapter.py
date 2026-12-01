"""Reusable host-backed model adapter resources.

An :class:`Adapter` captures a state dict of low-rank LoRA factors
(``.lora_A.weight``, ``.lora_B.weight``, optional ``.alpha``) and/or dense
parameter deltas (any bare model parameter name, including quantized weights
for ``meta`` parameters). Strength is extrinsic and may be a scalar ``float``
or a per-path ``Mapping[str, float]`` applied post-alpha at activation time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

import torch
from piper_kernels.weights import QuantizedWeight

from ._host_weights import (
    HostWeight,
    StateDictValue,
    capture_host_tensor,
    capture_host_value,
    param_representation,
    validate_quantized_active_dtype,
    weight_cache_bytes,
)
from .file_tensor import FileBackedTensor
from .pin_manager import HostSource
from .quantized_checkpoint_tensor import QuantizedCheckpointTensor

__all__ = [
    "Adapter",
    "AdapterStrength",
]

type AdapterStrength = float | Mapping[str, float]
"""Scalar or longest-prefix per-path strength applied to an adapter at activation."""

type _NormalizedStrength = float | dict[str, float]
type _InputPart = Literal["a", "b", "alpha", "dense"]

# Reserved LoRA input suffixes; every other key is an exact model parameter name.
_LORA_SUFFIXES: tuple[tuple[str, _InputPart], ...] = (
    (".lora_A.weight", "a"),
    (".lora_B.weight", "b"),
    (".alpha", "alpha"),
)


@dataclass(frozen=True, slots=True)
class _Delta:
    """Immutable host-backed update for one exact parameter name."""

    lora_a: HostSource | None = None
    lora_b: HostSource | None = None
    lora_scale: float = 1.0
    dense: HostWeight | None = None

    @property
    def cache_bytes(self) -> int:
        total = 0
        if self.lora_a is not None:
            total += self.lora_a.nbytes
        if self.lora_b is not None:
            total += self.lora_b.nbytes
        if self.dense is not None:
            total += weight_cache_bytes(self.dense)
        return total


@dataclass(frozen=True, slots=True)
class _ValidatedTarget:
    lora_a: HostSource | None
    lora_b: HostSource | None
    alpha: HostSource | None
    dense: StateDictValue | None


class Adapter:
    """Reusable immutable host-backed model adapter resource.

    Construct with :meth:`from_state_dict`, which accepts frozen PyTorch
    tensors, :class:`FileBackedTensor` descriptors, and
    :class:`QuantizedCheckpointTensor` descriptors in one mapping:

    - ``<prefix>.lora_A.weight`` and ``<prefix>.lora_B.weight`` form a low-rank
      delta targeting ``<prefix>.weight``. An optional ``<prefix>.alpha`` scalar
      gives that pair an intrinsic ``alpha / rank`` scale (default ``1.0``).
    - Every other key is an exact model parameter name carrying a full-rank
      additive delta (plain floating-point tensor or :class:`FileBackedTensor`)
      or a quantized weight (:class:`QuantizedCheckpointTensor` or
      :class:`~piper_kernels.weights.QuantizedWeight`, valid for ``meta``
      parameters).

    Satisfies :class:`~piper_offload.protocols.ResourceStore` for
    :class:`~piper_offload.ResourceCache` budget tracking and eviction.
    Strength is extrinsic and supplied at activation time as either a scalar
    ``float`` or a longest-prefix per-path ``Mapping[str, float]``.
    """

    def __init__(
        self,
        targets: Mapping[str, _Delta],
        *,
        allow_partial_targets: bool = False,
    ) -> None:
        captured = dict(targets)
        if not captured:
            raise ValueError("Adapter resource contains no targets")
        self._targets = MappingProxyType(captured)
        self._cache_bytes = sum(delta.cache_bytes for delta in self._targets.values())
        self._allow_partial_targets = allow_partial_targets

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, StateDictValue],
        *,
        dtype: torch.dtype | None = None,
        allow_partial_targets: bool = False,
    ) -> Self:
        """Validate and capture LoRA and/or dense entries without reading weight payloads.

        Every target's key structure, type, dtype, shape, and ``.alpha``
        metadata is validated before reading any file-backed ``.alpha`` scalar
        (at most 16 bytes) or capturing any tensor. Compatible pageable CPU
        allocations and non-empty views into non-resizable storage transfer
        without copying; device tensors and incompatible CPU layouts are copied.
        ``dtype`` casts in-memory plain tensors; ``FileBackedTensor`` and
        quantized inputs must already match ``dtype``.
        """
        if not isinstance(state_dict, Mapping):
            raise TypeError(
                f"Adapter.from_state_dict requires a mapping; got {type(state_dict).__name__}."
            )
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Adapter dtype must be floating-point, got {dtype}.")
        grouped = _group_target_inputs(state_dict)
        if not grouped:
            raise ValueError("Adapter resource contains no targets")
        validated = {
            name: _validate_target(name, parts, dtype=dtype)
            for name, parts in grouped.items()
        }
        lora_scales = {
            name: (
                _read_alpha_scalar(entry.alpha) / int(entry.lora_a.shape[0])
                if entry.alpha is not None and entry.lora_a is not None
                else 1.0
            )
            for name, entry in validated.items()
        }
        targets = {
            name: _capture_target(entry, lora_scale=lora_scales[name], dtype=dtype)
            for name, entry in validated.items()
        }
        return cls(targets, allow_partial_targets=allow_partial_targets)

    @property
    def targets(self) -> Mapping[str, _Delta]:
        """Immutable exact parameter-name to update mapping."""
        return self._targets

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    @property
    def allow_partial_targets(self) -> bool:
        """Whether to ignore targets absent from the activated model."""
        return self._allow_partial_targets


# --- per-path strength resolution -------------------------------------------


def _validate_strength_scalar(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{context} must be a real number; got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite; got {result}.")
    return result


def _validate_strength_path(path: object) -> str:
    if not isinstance(path, str):
        raise TypeError(f"Adapter strength path keys must be str; got {type(path).__name__}.")
    if path and any(not seg or seg.strip() != seg for seg in path.split(".")):
        raise ValueError(
            "Adapter strength path keys must be '' or dotted attribute paths "
            f"without blank or whitespace-padded segments; got {path!r}."
        )
    return path


def normalize_adapter_strength(strength: AdapterStrength) -> _NormalizedStrength:
    """Validate and snapshot one scalar or per-path adapter strength."""
    if isinstance(strength, Mapping):
        return {
            _validate_strength_path(key): _validate_strength_scalar(
                val, f"Adapter strength for {key!r}"
            )
            for key, val in strength.items()
        }
    return _validate_strength_scalar(strength, "Adapter strength")


def is_active_strength(strength: float | Mapping[str, float]) -> bool:
    """Return whether ``strength`` can produce any nonzero target contribution."""
    if isinstance(strength, Mapping):
        return any(val != 0.0 for val in strength.values())
    return strength != 0.0


def resolve_param_strength(
    strength: float | Mapping[str, float],
    param_name: str,
) -> float:
    """Resolve the effective scalar strength for ``param_name``.

    For a mapping, the longest matching ``.``-delimited prefix wins (exact
    parameter name > submodule path > ``""`` default); unmatched paths resolve
    to ``0.0``.
    """
    if not isinstance(strength, Mapping):
        return float(strength)
    prefix = param_name
    while True:
        val = strength.get(prefix)
        if val is not None:
            return val
        dot = prefix.rfind(".")
        if dot == -1:
            break
        prefix = prefix[:dot]
    return strength.get("", 0.0)


def resolve_adapter_strengths[T](
    adapters: Sequence[T],
    strengths: Sequence[AdapterStrength] | None,
) -> list[tuple[T, _NormalizedStrength]]:
    """Pair adapters or specs with normalized strengths, dropping all-zero entries."""
    if strengths is None:
        return [(adapter, 1.0) for adapter in adapters]
    active: list[tuple[T, _NormalizedStrength]] = []
    for adapter, raw_strength in zip(adapters, strengths, strict=True):
        normalized = normalize_adapter_strength(raw_strength)
        if is_active_strength(normalized):
            active.append((adapter, normalized))
    return active


# --- state-dict parsing, validation, and capture ----------------------------


def _target_and_part(key: str) -> tuple[str, _InputPart]:
    for suffix, part in _LORA_SUFFIXES:
        if key.endswith(suffix):
            base = key.removesuffix(suffix)
            if not base:
                raise ValueError(f"Adapter target names must be non-empty: {key!r}.")
            return f"{base}.weight", part
    if not key:
        raise ValueError("Adapter target names must be non-empty.")
    return key, "dense"


def _validate_part_pairing(
    groups: Mapping[str, Mapping[_InputPart, StateDictValue]],
) -> None:
    a_only: list[str] = []
    b_only: list[str] = []
    orphaned: list[str] = []
    for name, parts in groups.items():
        if "a" in parts and "b" not in parts:
            a_only.append(name.removesuffix(".weight"))
        elif "b" in parts and "a" not in parts:
            b_only.append(name.removesuffix(".weight"))
        elif "alpha" in parts and "a" not in parts:
            orphaned.append(name.removesuffix(".weight"))
    if a_only or b_only:
        raise ValueError(
            f"Unpaired LoRA factors: A-only={sorted(a_only)}, B-only={sorted(b_only)}. "
            "Each target needs both .lora_A.weight and .lora_B.weight."
        )
    if orphaned:
        raise ValueError(
            f"LoRA alpha without a factor pair: {sorted(orphaned)}. Each .alpha needs "
            "its .lora_A.weight and .lora_B.weight."
        )


def _group_target_inputs(
    state_dict: Mapping[str, StateDictValue],
) -> dict[str, dict[_InputPart, StateDictValue]]:
    groups: dict[str, dict[_InputPart, StateDictValue]] = {}
    order_a: list[str] = []
    order_dense: list[str] = []
    for key, value in state_dict.items():
        if not isinstance(key, str):
            raise TypeError(f"Adapter input keys must be strings; got {type(key).__name__}.")
        name, part = _target_and_part(key)
        groups.setdefault(name, {})[part] = value
        if part == "a":
            order_a.append(name)
        elif part == "dense":
            order_dense.append(name)

    _validate_part_pairing(groups)
    return {name: groups[name] for name in (*order_a, *order_dense)}


def _validate_plain_source(
    label: str,
    source: object,
    *,
    dtype: torch.dtype | None,
) -> HostSource:
    if isinstance(source, FileBackedTensor):
        if not source.dtype.is_floating_point:
            raise ValueError(f"{label} must be floating-point; got {source.dtype}.")
        if dtype is not None and source.dtype is not dtype:
            raise ValueError(
                f"Cannot cast FileBackedTensor {label} from {source.dtype} to {dtype} "
                "without reading file data."
            )
        return source
    if isinstance(source, torch.Tensor):
        if source.requires_grad:
            raise ValueError(f"{label} must be frozen (requires_grad=False).")
        rep = param_representation(source)
        if type(rep) is not torch.Tensor:
            raise ValueError(f"{label} must be a plain torch.Tensor; got {type(rep).__name__}.")
        if rep.is_meta:
            raise ValueError(f"{label} must own physical values, not meta storage.")
        if rep.layout is not torch.strided:
            raise ValueError(f"{label} must have strided layout; got {rep.layout}.")
        if not rep.is_floating_point():
            raise ValueError(f"{label} must be floating-point; got {rep.dtype}.")
        return rep
    raise TypeError(
        f"{label} must be a plain torch.Tensor or FileBackedTensor; got {type(source).__name__}."
    )


def _validate_alpha_source(base: str, alpha: object) -> HostSource:
    if isinstance(alpha, FileBackedTensor):
        if math.prod(alpha.shape) != 1:
            raise ValueError(f"LoRA alpha for {base!r} must be a scalar; got shape {alpha.shape}.")
        if alpha.nbytes > 16:
            raise ValueError(f"LoRA alpha for {base!r} exceeds 16 bytes ({alpha.nbytes} bytes).")
        if alpha.dtype.is_complex or alpha.dtype is torch.bool:
            raise ValueError(f"LoRA alpha for {base!r} must be a real scalar; got {alpha.dtype}.")
        return alpha
    if isinstance(alpha, torch.Tensor):
        if type(param_representation(alpha)) is not torch.Tensor:
            raise ValueError(
                f"LoRA alpha for {base!r} must be a plain torch.Tensor; got {type(alpha).__name__}."
            )
        if alpha.requires_grad:
            raise ValueError(f"LoRA alpha for {base!r} must be frozen (requires_grad=False).")
        if alpha.is_meta:
            raise ValueError(f"LoRA alpha for {base!r} must own physical values, not meta storage.")
        if alpha.layout is not torch.strided:
            raise ValueError(f"LoRA alpha for {base!r} must have strided layout; got {alpha.layout}.")
        if alpha.numel() != 1:
            raise ValueError(
                f"LoRA alpha for {base!r} must be a scalar; got shape {tuple(alpha.shape)}."
            )
        if alpha.is_complex() or alpha.dtype is torch.bool:
            raise ValueError(f"LoRA alpha for {base!r} must be a real scalar; got {alpha.dtype}.")
        value = float(alpha.item())
        if not math.isfinite(value):
            raise ValueError(f"LoRA scaling must be finite; got {value}.")
        return alpha
    raise TypeError(
        f"LoRA alpha for {base!r} must be a torch.Tensor or FileBackedTensor; "
        f"got {type(alpha).__name__}."
    )


def _validate_quantized_compute_dtype(
    name: str,
    compute: torch.dtype,
    *,
    dtype: torch.dtype | None,
) -> None:
    if not compute.is_floating_point:
        raise ValueError(
            f"Adapter entry {name!r} must have a floating-point compute dtype; got {compute}."
        )
    if dtype is not None and compute is not dtype:
        raise ValueError(
            f"Quantized adapter entry {name!r} is encoded for compute dtype {compute}; "
            f"cannot cast to {dtype}."
        )


def _validate_dense_entry(
    name: str,
    source: object,
    *,
    dtype: torch.dtype | None,
) -> StateDictValue:
    if isinstance(source, FileBackedTensor):
        return _validate_plain_source(f"Adapter entry {name!r}", source, dtype=dtype)
    if isinstance(source, QuantizedCheckpointTensor):
        _validate_quantized_compute_dtype(name, source.dtype, dtype=dtype)
        return source
    if isinstance(source, torch.Tensor):
        if source.requires_grad:
            raise ValueError(f"Adapter entry {name!r} must be frozen (requires_grad=False).")
        rep = param_representation(source)
        if rep.is_meta:
            raise ValueError(f"Adapter entry {name!r} must own physical values, not meta storage.")
        if type(rep) is torch.Tensor:
            if rep.layout is not torch.strided:
                raise ValueError(f"Adapter entry {name!r} must have strided layout; got {rep.layout}.")
            if not rep.is_floating_point():
                raise ValueError(f"Adapter entry {name!r} must be floating-point; got {rep.dtype}.")
            return source
        if isinstance(rep, QuantizedWeight):
            _validate_quantized_compute_dtype(name, validate_quantized_active_dtype(rep), dtype=dtype)
            return source
        raise ValueError(f"Adapter entry {name!r} has unsupported tensor type {type(rep).__name__}.")
    raise TypeError(
        f"Adapter entry {name!r} must be torch.Tensor, FileBackedTensor, or "
        f"QuantizedCheckpointTensor; got {type(source).__name__}."
    )


def _validate_target(
    name: str,
    parts: Mapping[_InputPart, StateDictValue],
    *,
    dtype: torch.dtype | None,
) -> _ValidatedTarget:
    lora_a = lora_b = alpha = None
    dense: StateDictValue | None = None
    if "a" in parts:
        lora_a = _validate_plain_source("LoRA A", parts["a"], dtype=dtype)
        lora_b = _validate_plain_source("LoRA B", parts["b"], dtype=dtype)
        shape_a = tuple(lora_a.shape)
        shape_b = tuple(lora_b.shape)
        if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
            raise ValueError(
                f"LoRA factor shape mismatch: A.shape={shape_a}, B.shape={shape_b}. "
                "Expected A=(rank, in_dim), B=(out_dim, rank) with A.shape[0] == B.shape[1]."
            )
        if "alpha" in parts:
            alpha = _validate_alpha_source(name.removesuffix(".weight"), parts["alpha"])
            if shape_a[0] == 0:
                raise ValueError("A rank-0 LoRA factor has no rank for its alpha to scale.")
    if "dense" in parts:
        dense = _validate_dense_entry(name, parts["dense"], dtype=dtype)
    return _ValidatedTarget(lora_a=lora_a, lora_b=lora_b, alpha=alpha, dense=dense)


def _capture_plain(source: HostSource, *, dtype: torch.dtype | None) -> HostSource:
    if isinstance(source, FileBackedTensor):
        return source
    tensor = source if dtype is None or source.dtype is dtype else source.to(dtype=dtype)
    return capture_host_tensor(tensor)


def _read_alpha_scalar(alpha: HostSource) -> float:
    value = float(alpha.read_cpu(max_bytes=16).item()) if isinstance(alpha, FileBackedTensor) else float(alpha.item())
    if not math.isfinite(value):
        raise ValueError(f"LoRA scaling must be finite; got {value}.")
    return value


def _capture_target(
    entry: _ValidatedTarget,
    *,
    lora_scale: float,
    dtype: torch.dtype | None,
) -> _Delta:
    lora_a: HostSource | None = None
    lora_b: HostSource | None = None
    if entry.lora_a is not None and entry.lora_b is not None:
        lora_a = _capture_plain(entry.lora_a, dtype=dtype)
        lora_b = _capture_plain(entry.lora_b, dtype=dtype)

    dense: HostWeight | None = None
    if entry.dense is not None:
        if isinstance(entry.dense, FileBackedTensor):
            dense = entry.dense
        elif isinstance(entry.dense, QuantizedCheckpointTensor):
            dense = capture_host_value(entry.dense)
        else:
            rep = param_representation(entry.dense)
            dense = (
                _capture_plain(rep, dtype=dtype)
                if type(rep) is torch.Tensor
                else capture_host_value(entry.dense)
            )

    return _Delta(lora_a=lora_a, lora_b=lora_b, lora_scale=lora_scale, dense=dense)
