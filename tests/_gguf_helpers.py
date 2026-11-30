"""Packed GGUF payload builders for tests."""

import torch


def packed_q4_0(rows: int, features: int, *, generator: torch.Generator | None = None) -> torch.Tensor:
    """Make complete Q4_0 rows with arbitrary codes and finite, nonzero scales."""
    blocks_per_row = features // 32
    blocks = torch.randint(256, (rows, blocks_per_row, 18), dtype=torch.uint8, generator=generator)
    scales = torch.rand((rows, blocks_per_row, 1), generator=generator).mul_(0.2).add_(0.02).half()
    blocks[..., :2] = scales.view(torch.uint8)
    return blocks.flatten(1)


def packed_q8_0(rows: int, features: int, *, generator: torch.Generator | None = None) -> torch.Tensor:
    """Make complete Q8_0 rows with arbitrary codes and finite, nonzero scales."""
    blocks_per_row = features // 32
    blocks = torch.randint(256, (rows, blocks_per_row, 34), dtype=torch.uint8, generator=generator)
    scales = torch.rand((rows, blocks_per_row, 1), generator=generator).mul_(0.2).add_(0.02).half()
    blocks[..., :2] = scales.view(torch.uint8)
    return blocks.flatten(1)
