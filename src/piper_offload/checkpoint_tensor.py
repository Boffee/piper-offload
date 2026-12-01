"""Structural tensor interface for checkpoint conversion."""
from collections.abc import Sequence
from itertools import accumulate, pairwise
from typing import Literal, Protocol, Self

import torch


class CheckpointTensor(Protocol):
    """Logical metadata and dim-0 slicing shared with ordinary dense torch.Tensor values."""

    @property
    def shape(self) -> Sequence[int]: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def ndim(self) -> int: ...

    @property
    def nbytes(self) -> int:
        """Stored byte size (logical bytes for dense tensors; sum of storage slots for quantized descriptors)."""
        ...

    def numel(self) -> int:
        """Total number of logical elements."""
        ...

    def narrow(self, dim: Literal[0], start: int, length: int) -> Self:
        """Return a contiguous dim-0 slice ``[start, start + length)``.

        Requires ``dim == 0`` on a non-scalar tensor with ``0 <= start``,
        ``length >= 0``, and ``start + length <= shape[0]`` (no negative
        index wraparound).
        """
        ...

    def split(self, sizes: tuple[int, ...], /, dim: Literal[0] = 0) -> Sequence[Self]:
        """Partition all logical rows in order at boundaries supported by the weight layout."""
        ...


def _validate_dim0(shape: Sequence[int], dim: int, op: str) -> int:
    if type(dim) is not int:
        raise TypeError(f"dim must be an integer, got {dim!r}.")
    if dim != 0 or not shape:
        raise ValueError(f"Checkpoint {op} requires a non-scalar tensor and dim=0.")
    return shape[0]


def narrow_range(shape: Sequence[int], dim: int, start: int, length: int) -> tuple[int, int]:
    """Validate dim-0 narrow bounds and return ``(start, start + length)``."""
    dim0 = _validate_dim0(shape, dim, "narrow")
    if type(start) is not int:
        raise TypeError(f"start must be an integer, got {start!r}.")
    if type(length) is not int:
        raise TypeError(f"length must be an integer, got {length!r}.")
    if start < 0 or length < 0 or start + length > dim0:
        raise ValueError(
            f"narrow(0, {start}, {length}) out of range for dim-0 size {dim0}."
        )
    return start, start + length


def split_ranges(shape: Sequence[int], sizes: tuple[int, ...], dim: int) -> tuple[tuple[int, int], ...]:
    """Validate the entire partition before planning any file ranges."""
    dim0 = _validate_dim0(shape, dim, "split")
    if any(type(size) is not int or size < 0 for size in sizes) or sum(sizes) != dim0:
        raise ValueError(f"Split sizes {sizes} must partition {dim0} output rows.")
    return tuple(pairwise(accumulate(sizes, initial=0)))
