"""Reusable host-backed model adapter resources.

An :class:`Adapter` captures a canonical state dict containing low-rank LoRA
factors, full-rank parameter deltas, exact-name values for meta parameters,
or a combination. It owns storage and target metadata only; in-place merge
execution lives in the parameter-update modules.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, Self

import torch

from .checkpoint import GgufEntry
from .entries import QuantizedEntry, TrellisEntry
from .file_tensor import FileTensor
from .lora import _validate_factor_entry
from .parameter_delta import ParameterDelta, _validate_dense_entry
from .parameter_value import ParameterValue, _validate_value_entry
from .tensor_adapter_registry import param_representation

__all__ = [
    "Adapter",
    "AdapterEntry",
    "AdapterTarget",
]

type AdapterTarget = ParameterDelta | ParameterValue
type AdapterEntry = torch.Tensor | FileTensor | QuantizedEntry | TrellisEntry | GgufEntry

type _InputPart = Literal["a", "b", "alpha", "dense", "value"]
type _TargetInputs = dict[_InputPart, torch.Tensor]
type _EntryInputs = dict[_InputPart, AdapterEntry]

# Reserved input suffix, target suffix, and role within that parameter.
_INPUT_SUFFIXES: tuple[tuple[str, str, _InputPart], ...] = (
    (".lora_A.weight", ".weight", "a"),
    (".lora_B.weight", ".weight", "b"),
    (".alpha", ".weight", "alpha"),
    (".delta.weight", ".weight", "dense"),
    (".delta.bias", ".bias", "dense"),
)


class Adapter:
    """Reusable immutable host-backed model adapter resource.

    Build once from an in-memory ``state_dict`` via :meth:`from_state_dict`, or
    from handle-free checkpoint entries (``FileTensor``, ``QuantizedEntry``,
    ``TrellisEntry``, ``GgufEntry``, or frozen PyTorch tensors) via
    :meth:`from_entries` without reading weight payloads at capture time. Exact
    LoRA and delta suffixes identify low-rank factors and full-rank additive
    updates; every other key is the complete value for an exact-name meta
    parameter.
    CPU inputs are validated and captured into host storage without copying
    compatible complete allocations or non-empty views into non-resizable
    storage; device tensors and incompatible CPU layouts are copied. File-backed
    entries retain only handle-free file references (reading only scalar
    ``.alpha`` metadata up to 16 bytes at capture). The optional ``dtype`` casts
    in-memory dense inputs; ``FileTensor`` inputs and structured parameter
    values must already match ``dtype`` because casting cannot happen without
    decoding or reading payloads.

    Satisfies :class:`~piper_offload.protocols.ResourceStore`, so it can be
    registered in :class:`~piper_offload.ResourceCache` for budget tracking and
    policy-driven eviction. Active merge sessions and permanent merges read the
    same immutable backing and may overlap. Parameter values populate only
    frozen floating-point meta parameters.

    Strength is extrinsic and supplied when the adapter is activated or
    permanently merged. It always scales parameter deltas. Complete parameter
    values remain unchanged by default and can explicitly opt into strength
    scaling. For one parameter, an adapter supplies either a value or a delta.
    Merge application can combine one value with deltas from other adapters,
    validating their arithmetic against the supplied representation.

    ``state_dict`` and ``entries`` keys must already use model parameter paths.
    Any key remapping and removal of non-adapter metadata are the caller's
    responsibility.

    ``allow_partial_targets`` is an explicit application policy for adapters
    that intentionally span separately loaded or optional model components.
    When enabled, absent target names are ignored. Merge application also
    skips deltas to meta parameters without an active complete value, leaving
    them meta. Any strict delta on the same target still requires a source.
    Physical targets and active supplied values retain normal validation.
    """

    def __init__(
        self,
        targets: Mapping[str, AdapterTarget],
        *,
        allow_partial_targets: bool = False,
    ) -> None:
        captured_targets = dict(targets)
        if not captured_targets:
            raise ValueError("Adapter resource contains no targets")
        for target_key, target in captured_targets.items():
            if not isinstance(target_key, str) or not target_key:
                raise ValueError("Adapter target names must be non-empty strings")
            if not isinstance(target, (ParameterDelta, ParameterValue)):
                raise ValueError(
                    "Adapter targets must be ParameterDelta or ParameterValue instances; "
                    f"target {target_key!r} has {type(target).__name__}."
                )

        self._targets = MappingProxyType(captured_targets)
        self._cache_bytes = sum(target.cache_bytes for target in self._targets.values())
        self._allow_partial_targets = allow_partial_targets

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
        allow_partial_targets: bool = False,
        scale_parameter_values: bool = False,
    ) -> Self:
        """Validate and capture factor and/or parameter-value tensors.

        Keys ending in ``.lora_A.weight`` and ``.lora_B.weight`` form factor
        targets, and a matching ``.alpha`` scalar gives that target its
        intrinsic ``alpha / rank`` magnitude. A checkpoint that states its
        alpha out of band, such as in safetensors metadata, states it per
        factor here, the same way it states the factors themselves. Carrying
        the magnitude means a caller need not fold it into the factors: folding
        is host arithmetic that replaces a mapped checkpoint tensor with an
        anonymous one, which cannot then be pinned through an owned copy.

        Keys ending in ``.delta.weight`` or ``.delta.bias`` are
        full-rank additive updates targeting the corresponding model weight or
        bias. Every other key is an exact model parameter name whose tensor is
        the complete dense or supported prequantized value for a meta
        parameter. ``dtype`` casts dense inputs; structured values must already
        use it as their logical compute dtype.
        ``scale_parameter_values=True`` multiplies those complete values by
        an active adapter's strength; by default they remain unchanged.
        A zero-strength adapter remains inactive. Input keys for every target
        are checked for missing partners and conflicts before tensor capture.
        Compatible complete pageable CPU allocations and non-empty views into
        non-resizable storage transfer to the resulting resource. The caller
        must not mutate input tensors after construction. Device tensors and
        incompatible CPU layouts are copied.
        """
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Adapter dtype must be floating-point, got {dtype}.")
        inputs = _group_target_inputs(state_dict)
        _validate_tensor_alphas(inputs)
        targets = {
            name: _capture_target(parts, dtype=dtype, scale_parameter_values=scale_parameter_values)
            for name, parts in inputs.items()
        }
        return cls(targets, allow_partial_targets=allow_partial_targets)

    @classmethod
    def from_entries(
        cls,
        entries: Mapping[str, AdapterEntry],
        *,
        dtype: torch.dtype | None = None,
        allow_partial_targets: bool = False,
        scale_parameter_values: bool = False,
    ) -> Self:
        """Validate and capture adapter entries (including handle-free :class:`FileTensor`s).

        Validates every target pairing, shape, dtype, and scalar ``.alpha`` shape
        before reading any ``.alpha`` scalar (bounded to ``<= 16`` bytes) and
        keeps weights, factors, and dense deltas zero-copy backed on disk.
        """
        if not isinstance(entries, Mapping):
            raise TypeError(
                f"Adapter.from_entries requires a mapping; got {type(entries).__name__}."
            )
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Adapter dtype must be floating-point, got {dtype}.")
        inputs = _group_target_inputs(entries)
        _validate_entry_inputs(inputs, dtype=dtype)
        targets = {
            name: _capture_entry_target(
                parts,
                dtype=dtype,
                scale_parameter_values=scale_parameter_values,
            )
            for name, parts in inputs.items()
        }
        return cls(targets, allow_partial_targets=allow_partial_targets)

    @property
    def targets(self) -> Mapping[str, AdapterTarget]:
        """Immutable exact parameter-name to update mapping."""
        return self._targets

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    @property
    def allow_partial_targets(self) -> bool:
        """Whether to skip absent names and additive merges into unpopulated meta targets."""
        return self._allow_partial_targets


def active_adapter_pairs[T](pairs: Iterable[tuple[T, float]]) -> list[tuple[T, float]]:
    """Keep nonzero strengths in request order, including repeated adapters."""
    active: list[tuple[T, float]] = []
    for adapter, requested_strength in pairs:
        strength = float(requested_strength)
        if strength != 0.0:
            active.append((adapter, strength))
    return active


def resolve_adapter_strengths[T](adapters: Sequence[T], strengths: Sequence[float] | None) -> list[tuple[T, float]]:
    """Pair adapters or cache specs with their requested strengths before use."""
    if strengths is None:
        return [(adapter, 1.0) for adapter in adapters]
    return active_adapter_pairs(zip(adapters, strengths, strict=True))


def _target_and_part(key: str) -> tuple[str, _InputPart]:
    for suffix, target_suffix, part in _INPUT_SUFFIXES:
        if key.endswith(suffix):
            base = key.removesuffix(suffix)
            if not base:
                raise ValueError(f"Adapter target names must be non-empty: {key!r}.")
            return base + target_suffix, part
    if not key:
        raise ValueError("Parameter value target names must be non-empty")
    return key, "value"


def _group_target_inputs[ValueT](state_dict: Mapping[str, ValueT]) -> dict[str, dict[_InputPart, ValueT]]:
    groups: dict[str, dict[_InputPart, ValueT]] = {}
    # Preserve Adapter.targets order: A-factor order, then remaining deltas, then values.
    order: dict[_InputPart, list[str]] = {"a": [], "dense": [], "value": []}
    for key, value in state_dict.items():
        if not isinstance(key, str):
            raise TypeError(f"Adapter input keys must be strings; got {type(key).__name__}.")
        name, part = _target_and_part(key)
        groups.setdefault(name, {})[part] = value
        if part in order:
            order[part].append(name)

    _validate_part_structure(groups)
    return {name: groups[name] for names in order.values() for name in names}


def _validate_part_structure[ValueT](groups: dict[str, dict[_InputPart, ValueT]]) -> None:
    """Check every target's key combinations before inspecting payloads or metadata."""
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

    for name, parts in groups.items():
        if "value" in parts and len(parts) > 1:
            raise ValueError(f"Adapter target {name!r} cannot contain both a parameter delta and a value.")


def _validate_tensor_alphas(groups: dict[str, _TargetInputs]) -> None:
    """Validate scalar `.alpha` shapes before capturing tensor targets."""
    for name, parts in groups.items():
        alpha = parts.get("alpha")
        if alpha is not None and alpha.numel() != 1:
            base = name.removesuffix(".weight")
            raise ValueError(f"LoRA alpha for {base!r} must be a scalar; got shape {tuple(alpha.shape)}.")


def _validate_alpha_entry(base: str, alpha: object) -> None:
    if isinstance(alpha, FileTensor):
        if math.prod(alpha.shape) != 1:
            raise ValueError(
                f"LoRA alpha for {base!r} must be a scalar; got shape {alpha.shape}."
            )
        if alpha.nbytes > 16:
            raise ValueError(
                f"LoRA alpha for {base!r} exceeds 16 bytes ({alpha.nbytes} bytes)."
            )
        if alpha.dtype.is_complex or alpha.dtype is torch.bool:
            raise ValueError(
                f"LoRA alpha for {base!r} must be a real scalar; got {alpha.dtype}."
            )
        return
    if isinstance(alpha, torch.Tensor):
        if type(param_representation(alpha)) is not torch.Tensor:
            raise ValueError(
                f"LoRA alpha for {base!r} must be a plain torch.Tensor; "
                f"got {type(alpha).__name__}."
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
            raise ValueError(
                f"LoRA alpha for {base!r} must be a real scalar; got {alpha.dtype}."
            )
        value = float(alpha.item())
        if not math.isfinite(value):
            raise ValueError(f"LoRA scaling must be finite; got {value}.")
        return
    raise TypeError(
        f"LoRA alpha for {base!r} must be a torch.Tensor or FileTensor; "
        f"got {type(alpha).__name__}."
    )


def _validate_entry_inputs(
    groups: dict[str, _EntryInputs],
    *,
    dtype: torch.dtype | None,
) -> None:
    """Validate all entries upfront before reading any ``.alpha`` scalar."""
    for name, parts in groups.items():
        if "value" in parts:
            _validate_value_entry(parts["value"], dtype=dtype)
            continue
        if "a" in parts and "b" in parts:
            shape_a = _validate_factor_entry("LoRA A", parts["a"], dtype=dtype)
            shape_b = _validate_factor_entry("LoRA B", parts["b"], dtype=dtype)
            if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
                raise ValueError(
                    f"LoRA factor shape mismatch: A.shape={shape_a}, "
                    f"B.shape={shape_b}. Expected A=(rank, in_dim), "
                    "B=(out_dim, rank) with A.shape[0] == B.shape[1]."
                )
            alpha = parts.get("alpha")
            if alpha is not None:
                _validate_alpha_entry(name.removesuffix(".weight"), alpha)
                if shape_a[0] == 0:
                    raise ValueError("A rank-0 LoRA factor has no rank for its alpha to scale.")
        if "dense" in parts:
            _validate_dense_entry(parts["dense"], dtype=dtype)


def _read_alpha_scalar(alpha: AdapterEntry) -> float:
    if isinstance(alpha, FileTensor):
        return float(alpha.read_cpu(max_bytes=16).item())
    if isinstance(alpha, torch.Tensor):
        return float(alpha.item())
    raise TypeError(
        f"LoRA alpha must be torch.Tensor or FileTensor; got {type(alpha).__name__}."
    )


def _capture_target(
    parts: _TargetInputs,
    *,
    dtype: torch.dtype | None,
    scale_parameter_values: bool,
) -> AdapterTarget:
    if "value" in parts:
        return ParameterValue.from_tensor(parts["value"], dtype=dtype, scale_with_strength=scale_parameter_values)
    alpha = parts.get("alpha")
    return ParameterDelta.from_tensors(
        a=parts.get("a"),
        b=parts.get("b"),
        dense=parts.get("dense"),
        dtype=dtype,
        lora_alpha=None if alpha is None else float(alpha.item()),
    )


def _capture_entry_target(
    parts: _EntryInputs,
    *,
    dtype: torch.dtype | None,
    scale_parameter_values: bool,
) -> AdapterTarget:
    if "value" in parts:
        return ParameterValue.from_entry(
            parts["value"],
            dtype=dtype,
            scale_with_strength=scale_parameter_values,
        )
    alpha = parts.get("alpha")
    a = parts.get("a")
    b = parts.get("b")
    dense = parts.get("dense")
    if a is not None and not isinstance(a, (torch.Tensor, FileTensor)):
        raise TypeError(f"LoRA A must be torch.Tensor or FileTensor; got {type(a).__name__}.")
    if b is not None and not isinstance(b, (torch.Tensor, FileTensor)):
        raise TypeError(f"LoRA B must be torch.Tensor or FileTensor; got {type(b).__name__}.")
    if dense is not None and not isinstance(dense, (torch.Tensor, FileTensor)):
        raise TypeError(
            f"Dense parameter delta must be torch.Tensor or FileTensor; got {type(dense).__name__}."
        )
    return ParameterDelta.from_entries(
        a=a,
        b=b,
        dense=dense,
        dtype=dtype,
        lora_alpha=None if alpha is None else _read_alpha_scalar(alpha),
    )
