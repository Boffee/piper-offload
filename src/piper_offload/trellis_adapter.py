"""Trellis-coded ConvRot INT8 offload.

Trellis streams stay packed in host backing, at 2 to 6 bits per weight. Each
active target owns a reusable ConvRot INT8 representation without retaining
permanent decode staging buffers. Refills stage the packed tensors into
transient stream-ordered scratch memory and ask Piper Kernels to decode them
directly into that target, so no dense weight is materialized. Decoding needs
a Triton accelerator supported by Piper Kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from torch import nn

from ._convrot_int8_source import (
    ConvRotInt8GpuTarget,
    ConvRotInt8SourceAdapter,
    convrot_int8_target_bytes,
    stage_packed_tensors,
)
from ._host_snapshots import HostSnapshots
from .entries import TrellisEntry
from .file_tensor import FileTensor
from .pin_manager import HostSource
from .tensor_adapters import (
    capture_host_tensor,
    is_plain_meta_placeholder,
    matches_layout_signature,
    optional_tensor_id,
    transfer_,
)
from .trellis_parameter import TrellisParameter, validate_row_widths_cpu

__all__ = ["TrellisAdapter"]


def _require_trellis_parameter(tensor: torch.Tensor) -> TrellisParameter:
    if not isinstance(tensor, TrellisParameter):
        raise TypeError(f"expected a TrellisParameter, got {type(tensor).__name__}")
    if tensor.is_meta or any(part.is_meta for part in tensor.storage_tensors()):
        raise ValueError("trellis parameters must own physical storage")
    return tensor


@dataclass(slots=True, frozen=True)
class _TrellisHost:
    """Host state for a trellis-coded source over CPU tensors or :class:`FileTensor`s.

    A file-backed ``row_widths`` is not transfer backing. The first caller that
    needs it reads and validates an owned CPU snapshot (see
    :func:`_resolved_row_widths`); that same tensor then serves pin leases,
    decode staging, and CPU execution for every binding of this state.
    """

    bitstreams: HostSource
    block_scales: HostSource
    scale: HostSource
    block_size: int
    group_size: int
    dtype: torch.dtype
    logical_shape: tuple[int, int]
    act_per_tensor_scale: HostSource | None = None
    row_widths: HostSource | None = None
    _snapshots: HostSnapshots = field(
        default_factory=HostSnapshots, init=False, repr=False, compare=False
    )


def _resolved_row_widths(state: _TrellisHost) -> torch.Tensor | None:
    """Return CPU ``row_widths``, reading and validating a file-backed field once per state."""
    widths = state.row_widths
    if widths is None or isinstance(widths, torch.Tensor):
        return widths
    source = widths

    def read() -> torch.Tensor:
        snapshot = source.read_cpu(max_bytes=source.nbytes)
        validate_row_widths_cpu(
            snapshot,
            rows=state.logical_shape[0],
            blocks=state.block_scales.shape[1],
            block_size=state.block_size,
            bitstream_bytes=state.bitstreams.nbytes,
        )
        return snapshot

    return state._snapshots.get_or_read("row_widths", read)


def _trellis_packed_sources(state: _TrellisHost) -> tuple[HostSource, ...]:
    """Packed decode inputs and the optional activation scale, excluding ``row_widths``."""
    tensors: tuple[HostSource, ...] = (state.bitstreams, state.block_scales, state.scale)
    if state.act_per_tensor_scale is not None:
        tensors = (*tensors, state.act_per_tensor_scale)
    return tensors


def _trellis_is_file_backed(state: _TrellisHost) -> bool:
    """Whether packed backing stays in a file; ``row_widths`` always resolves to owned CPU memory."""
    return any(isinstance(part, FileTensor) for part in _trellis_packed_sources(state))


def _capture_host_source(source: HostSource) -> HostSource:
    if isinstance(source, FileTensor):
        return source
    return capture_host_tensor(source, memory_format=torch.contiguous_format)


def _materialize_host_source(source: HostSource, *, clone: bool) -> torch.Tensor:
    if isinstance(source, FileTensor):
        t = source.read_cpu()
        return t.clone(memory_format=torch.contiguous_format) if clone else t
    return source.clone(memory_format=torch.contiguous_format) if clone else source


class TrellisAdapter(ConvRotInt8SourceAdapter):
    """Keep trellis streams on the host and refill fixed ConvRot INT8 targets."""

    _SOURCE_NAME = "trellis-coded"

    @staticmethod
    def matches(t: torch.Tensor) -> bool:
        return isinstance(t, TrellisParameter)

    @staticmethod
    def tensor_id(t: torch.Tensor) -> tuple[object, ...]:
        parameter = _require_trellis_parameter(t)
        return (
            "trellis",
            parameter.device,
            *(optional_tensor_id(tensor) for tensor in parameter.storage_tensors()),
            parameter.block_size,
            parameter.group_size,
            parameter.dtype,
            parameter.row_widths is not None,
        )

    @staticmethod
    def layout_signature(t: torch.Tensor) -> tuple[object, ...]:
        parameter = _require_trellis_parameter(t)
        return (
            tuple(parameter.shape),
            parameter.dtype,
            parameter.group_size,
            parameter.act_per_tensor_scale is not None,
        )

    @classmethod
    def accepts_bind_target(
        cls,
        state: _TrellisHost,
        target: torch.Tensor,
        *,
        layout_signature: object,
    ) -> bool:
        return is_plain_meta_placeholder(target, state.logical_shape) or (
            not target.is_meta and matches_layout_signature(cls, layout_signature, target)
        )

    @staticmethod
    def capture_entry(
        entry: TrellisEntry,
    ) -> tuple[_TrellisHost, tuple[object, ...], torch.dtype]:
        """Capture a :class:`TrellisEntry` into host state without reading file fields."""
        if not isinstance(entry, TrellisEntry):
            raise TypeError(f"Expected TrellisEntry, got {type(entry).__name__}.")
        captured_widths = (
            None if entry.row_widths is None else _capture_host_source(entry.row_widths)
        )
        host = _TrellisHost(
            bitstreams=_capture_host_source(entry.bitstreams),
            block_scales=_capture_host_source(entry.block_scales),
            scale=_capture_host_source(entry.scale),
            block_size=entry.block_size,
            group_size=entry.group_size,
            dtype=entry.dtype,
            logical_shape=entry.logical_shape,
            act_per_tensor_scale=(
                None
                if entry.act_per_tensor_scale is None
                else _capture_host_source(entry.act_per_tensor_scale)
            ),
            row_widths=captured_widths,
        )
        sig = (
            entry.logical_shape,
            entry.dtype,
            entry.group_size,
            entry.act_per_tensor_scale is not None,
        )
        return host, sig, entry.dtype

    @staticmethod
    def capture_host(t: torch.Tensor) -> _TrellisHost:
        parameter = _require_trellis_parameter(t)
        captured_widths: torch.Tensor | None = None
        if parameter.row_widths is not None:
            captured_widths = capture_host_tensor(
                parameter.row_widths, memory_format=torch.contiguous_format
            )
            if captured_widths.device.type == "cpu":
                validate_row_widths_cpu(
                    captured_widths,
                    rows=parameter.shape[0],
                    blocks=parameter.block_scales.shape[1],
                    block_size=parameter.block_size,
                    bitstream_bytes=parameter.bitstreams.numel(),
                )
        bitstreams = capture_host_tensor(
            parameter.bitstreams, memory_format=torch.contiguous_format
        )
        block_scales = capture_host_tensor(
            parameter.block_scales, memory_format=torch.contiguous_format
        )
        scale = capture_host_tensor(parameter.scale, memory_format=torch.contiguous_format)
        act_scale = (
            None
            if parameter.act_per_tensor_scale is None
            else capture_host_tensor(
                parameter.act_per_tensor_scale, memory_format=torch.contiguous_format
            )
        )
        return _TrellisHost(
            bitstreams=bitstreams,
            block_scales=block_scales,
            scale=scale,
            block_size=parameter.block_size,
            group_size=parameter.group_size,
            dtype=parameter.dtype,
            logical_shape=(int(parameter.shape[0]), int(parameter.shape[1])),
            act_per_tensor_scale=act_scale,
            row_widths=captured_widths,
        )

    @staticmethod
    def storage_tensors(state: _TrellisHost) -> tuple[HostSource, ...]:
        """Transfer sources in :meth:`TrellisParameter.storage_tensors` order.

        A file-backed ``row_widths`` is replaced by its owned validated CPU
        snapshot, reading it on first enumeration, so pin leases cover the
        tensor that staging and CPU execution use. Capture, ``schema()``, and
        bind do not enumerate storage.
        """
        widths = _resolved_row_widths(state)
        tensors: tuple[HostSource, ...] = (state.bitstreams, state.block_scales, state.scale)
        if widths is not None:
            tensors = (*tensors, widths)
        if state.act_per_tensor_scale is not None:
            tensors = (*tensors, state.act_per_tensor_scale)
        return tensors

    @staticmethod
    def cpu_param(state: _TrellisHost) -> nn.Parameter:
        if _trellis_is_file_backed(state):
            with torch.inference_mode(False):
                return nn.Parameter(
                    torch.empty(state.logical_shape, dtype=state.dtype, device="meta"),
                    requires_grad=False,
                )
        # Each RAM-owned binding gets its own wrapper over the shared host tensors.
        return TrellisParameter._wrap_validated(
            cast(torch.Tensor, state.bitstreams),
            cast(torch.Tensor, state.block_scales),
            cast(torch.Tensor, state.scale),
            block_size=state.block_size,
            group_size=state.group_size,
            dtype=state.dtype,
            act_per_tensor_scale=cast(torch.Tensor | None, state.act_per_tensor_scale),
            row_widths=_resolved_row_widths(state),
        )

    @staticmethod
    def materialize_cpu_param(
        state: _TrellisHost,
        *,
        clone: bool = False,
    ) -> nn.Parameter:
        """Materialize file-backed trellis fields on CPU and wrap in a :class:`TrellisParameter`.

        ``row_widths`` reuses the state's validated snapshot (cloned when ``clone``).
        """
        widths = _resolved_row_widths(state)
        with torch.inference_mode(False):
            return TrellisParameter(
                _materialize_host_source(state.bitstreams, clone=clone),
                _materialize_host_source(state.block_scales, clone=clone),
                _materialize_host_source(state.scale, clone=clone),
                block_size=state.block_size,
                group_size=state.group_size,
                dtype=state.dtype,
                act_per_tensor_scale=(
                    None
                    if state.act_per_tensor_scale is None
                    else _materialize_host_source(state.act_per_tensor_scale, clone=clone)
                ),
                row_widths=None if widths is None else _materialize_host_source(widths, clone=clone),
            )

    @staticmethod
    def alloc_gpu(state: _TrellisHost, device: torch.device) -> ConvRotInt8GpuTarget:
        rows, features = state.logical_shape
        act_scale = state.act_per_tensor_scale
        return ConvRotInt8GpuTarget(
            target=ConvRotInt8Tensor(
                torch.empty((rows, features), dtype=torch.int8, device=device),
                torch.empty((rows, 1), dtype=torch.float32, device=device),
                state.group_size,
                state.dtype,
                None if act_scale is None else torch.empty(act_scale.shape, dtype=act_scale.dtype, device=device),
            ),
        )

    @staticmethod
    def copy_to_gpu(
        src: _TrellisHost,
        dst: ConvRotInt8GpuTarget,
        *,
        non_blocking: bool = False,
    ) -> None:
        host_tensors: tuple[HostSource, ...] = (
            src.bitstreams,
            src.block_scales,
            src.scale,
        )
        widths = _resolved_row_widths(src)
        if widths is not None:
            host_tensors = (*host_tensors, widths)
        target = cast(Any, dst.target)
        staged = stage_packed_tensors(
            host_tensors,
            dst.target.device,
            non_blocking=non_blocking,
        )
        if src.act_per_tensor_scale is not None:
            transfer_(
                target.act_per_tensor_scale,
                src.act_per_tensor_scale,
                non_blocking=non_blocking,
            )
        if widths is None:
            target.copy_from_trellis_(*staged)
        else:
            target.copy_from_trellis_(*staged[:3], row_widths=staged[3])

    @staticmethod
    def compute_dtype(t: torch.Tensor) -> torch.dtype:
        return _require_trellis_parameter(t).dtype

    @staticmethod
    def logical_shape(t: torch.Tensor) -> tuple[int, ...]:
        return tuple(_require_trellis_parameter(t).shape)

    @staticmethod
    def cache_bytes(state: _TrellisHost) -> int:
        widths = state.row_widths
        return sum(t.nbytes for t in _trellis_packed_sources(state)) + (
            0 if widths is None else widths.nbytes
        )

    @staticmethod
    def gpu_target_bytes(state: _TrellisHost) -> int:
        rows, features = state.logical_shape
        return convrot_int8_target_bytes(
            rows,
            features,
            state.act_per_tensor_scale,
        )
