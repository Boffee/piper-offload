"""Structural tensor interface for checkpoint conversion."""
from collections.abc import Sequence
from itertools import accumulate, pairwise
from typing import Literal, Protocol, Self

import torch


class CheckpointTensor(Protocol):
    """Logical shape, dtype and contiguous output-row splits shared with ordinary dense torch.Tensor values."""

    @property
    def shape(self) -> Sequence[int]: ...

    @property
    def dtype(self) -> torch.dtype: ...

    def split(self, sizes: tuple[int, ...], /, dim: Literal[0] = 0) -> Sequence[Self]:
        """Partition all logical rows in order at boundaries supported by the weight layout."""
        ...


def split_ranges(shape: Sequence[int], sizes: tuple[int, ...], dim: int) -> tuple[tuple[int, int], ...]:
    """Validate the entire partition before planning any file ranges."""
    if dim != 0 or not shape:
        raise ValueError("Checkpoint splits require a non-scalar tensor and dim=0.")
    if any(type(size) is not int or size < 0 for size in sizes) or sum(sizes) != shape[0]:
        raise ValueError(f"Split sizes {sizes} must partition {shape[0]} output rows.")
    return tuple(pairwise(accumulate(sizes, initial=0)))
