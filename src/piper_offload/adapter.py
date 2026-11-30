"""Reusable host-backed model adapter resources.

An :class:`Adapter` captures a canonical state dict containing low-rank LoRA
factors, full-rank parameter deltas, exact-name values for meta parameters,
or a combination. It owns storage and target metadata only; in-place merge
execution lives in the parameter-update modules.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

import torch

from .file_tensor import FileTensor
from .host_param import HostEntry
from .lora import _validate_factor_pair
from .parameter_delta import ParameterDelta, _validate_dense_entry
from .parameter_value import ParameterValue, _validate_value_entry
from .tensor_adapter_registry import param_representation

__all__ = [
    "Adapter",
    "AdapterEntry",
    "AdapterTarget",
]

type AdapterTarget = ParameterDelta | ParameterValue
AdapterEntry = HostEntry

type _InputPart = Literal["a", "b", "alpha", "dense", "value"]
type _EntryInputs = dict[_InputPart, AdapterEntry]
type _PlainEntry = torch.Tensor | FileTensor


@dataclass(frozen=True, slots=True)
class _DeltaInputs:
    """Validated additive inputs for one target, captured after every target validates."""

    a: _PlainEntry | None
    b: _PlainEntry | None
    dense: _PlainEntry | None
    alpha: _PlainEntry | None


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

    Build once with :meth:`from_entries` from frozen PyTorch tensors and/or
    handle-free checkpoint entries (``FileTensor``, ``QuantizedEntry``,
    ``TrellisEntry``, ``GgufEntry``) without reading weight payloads at capture
    time; :meth:`from_state_dict` is the same constructor for in-memory state
    dicts. Exact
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
    def from_entries(
        cls,
        entries: Mapping[str, AdapterEntry],
        *,
        dtype: torch.dtype | None = None,
        allow_partial_targets: bool = False,
        scale_parameter_values: bool = False,
    ) -> Self:
        """Validate and capture factor, delta, and/or parameter-value entries.

        Keys ending in ``.lora_A.weight`` and ``.lora_B.weight`` form factor
        targets, and a matching ``.alpha`` scalar gives that target its
        intrinsic ``alpha / rank`` magnitude. A checkpoint that states its
        alpha out of band, such as in safetensors metadata, states it per
        factor here, the same way it states the factors themselves. Carrying
        the magnitude means a caller need not fold it into the factors: folding
        requires eager host arithmetic that forces reading a file-backed
        checkpoint tensor into RAM instead of streaming directly from disk.

        Keys ending in ``.delta.weight`` or ``.delta.bias`` are
        full-rank additive updates targeting the corresponding model weight or
        bias. Factors and deltas are plain tensors or :class:`FileTensor`
        entries. Every other key is an exact model parameter name whose entry
        is the complete dense or supported prequantized value for a meta
        parameter: a tensor, :class:`FileTensor`, ``QuantizedEntry``,
        ``TrellisEntry``, or ``GgufEntry``.
        ``scale_parameter_values=True`` multiplies those complete values by
        an active adapter's strength; by default they remain unchanged.
        A zero-strength adapter remains inactive.

        ``dtype`` casts in-memory plain tensors. ``FileTensor`` inputs and
        structured values must already use it, because casting them would
        require reading or decoding their payloads.

        Every target's key structure, then every entry's type, dtype, shape,
        and scalar ``.alpha`` metadata, is validated before any ``.alpha``
        scalar is read from disk (at most 16 bytes) or any entry is captured.
        File-backed factors, deltas, and values stay on disk. Compatible
        complete pageable CPU allocations and non-empty views into
        non-resizable storage transfer to the resulting resource. The caller
        must not mutate input tensors after construction. Device tensors and
        incompatible CPU layouts are copied.
        """
        if not isinstance(entries, Mapping):
            raise TypeError(
                f"Adapter.from_entries requires a mapping; got {type(entries).__name__}."
            )
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError(f"Adapter dtype must be floating-point, got {dtype}.")
        validated = {
            name: _validate_target(name, parts, dtype=dtype)
            for name, parts in _group_target_inputs(entries).items()
        }
        targets = {
            name: _capture_target(
                target,
                dtype=dtype,
                scale_parameter_values=scale_parameter_values,
            )
            for name, target in validated.items()
        }
        return cls(targets, allow_partial_targets=allow_partial_targets)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        dtype: torch.dtype | None = None,
        allow_partial_targets: bool = False,
        scale_parameter_values: bool = False,
    ) -> Self:
        """Validate and capture an in-memory state dict.

        Equivalent to :meth:`from_entries`, which owns parsing, validation,
        ``dtype`` casting, and storage-transfer rules.
        """
        return cls.from_entries(
            state_dict,
            dtype=dtype,
            allow_partial_targets=allow_partial_targets,
            scale_parameter_values=scale_parameter_values,
        )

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


def _validate_alpha_entry(base: str, alpha: object) -> _PlainEntry:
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
        return alpha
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
        return alpha
    raise TypeError(
        f"LoRA alpha for {base!r} must be a torch.Tensor or FileTensor; "
        f"got {type(alpha).__name__}."
    )


def _validate_target(
    name: str,
    parts: _EntryInputs,
    *,
    dtype: torch.dtype | None,
) -> AdapterEntry | _DeltaInputs:
    """Validate one structurally checked target without reading payloads or ``.alpha``."""
    if "value" in parts:
        value = parts["value"]
        _validate_value_entry(value, dtype=dtype)
        return value
    a = b = alpha = dense = None
    if "a" in parts:
        # Pairing was checked by _validate_part_structure.
        a, b = _validate_factor_pair(parts["a"], parts["b"], dtype=dtype)
        if "alpha" in parts:
            alpha = _validate_alpha_entry(name.removesuffix(".weight"), parts["alpha"])
            if a.shape[0] == 0:
                raise ValueError("A rank-0 LoRA factor has no rank for its alpha to scale.")
    if "dense" in parts:
        dense = _validate_dense_entry(parts["dense"], dtype=dtype)
    return _DeltaInputs(a=a, b=b, dense=dense, alpha=alpha)


def _read_alpha_scalar(alpha: _PlainEntry) -> float:
    if isinstance(alpha, FileTensor):
        return float(alpha.read_cpu(max_bytes=16).item())
    return float(alpha.item())


def _capture_target(
    target: AdapterEntry | _DeltaInputs,
    *,
    dtype: torch.dtype | None,
    scale_parameter_values: bool,
) -> AdapterTarget:
    if not isinstance(target, _DeltaInputs):
        return ParameterValue.from_entry(
            target,
            dtype=dtype,
            scale_with_strength=scale_parameter_values,
        )
    return ParameterDelta.from_entries(
        a=target.a,
        b=target.b,
        dense=target.dense,
        dtype=dtype,
        lora_alpha=None if target.alpha is None else _read_alpha_scalar(target.alpha),
    )
