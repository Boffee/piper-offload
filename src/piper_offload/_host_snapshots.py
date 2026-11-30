"""Write-once owned CPU snapshots of file-backed host fields.

Some formats must inspect file-backed bytes on the host before they can
project or decode a weight: variable-row trellis ``row_widths`` determine the
byte layout of the bitstreams. A captured host state reads such a field lazily,
never during capture or ``ModelStore.schema()``, and at most once. The owned,
validated tensor then replaces the file-backed field for projection, transfer
leases, staging, and CPU execution, so later users neither reread nor
revalidate it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import torch

__all__ = ["HostSnapshots"]


class HostSnapshots:
    """Per-host-state owned CPU tensors, each read and validated at most once.

    One instance belongs to one captured host state; shard projections build
    their own state and slice the source state's snapshot. ``read`` runs under
    the instance lock outside inference mode, so concurrent first users wait
    for a single read and every caller receives the same tensor. If ``read``
    raises, nothing is cached and the next caller retries. Callers must treat
    returned tensors as immutable: they are shared by every binding of the
    host state.
    """

    __slots__ = ("_lock", "_tensors")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tensors: dict[str, torch.Tensor] = {}

    def get_or_read(self, name: str, read: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Return the snapshot called ``name``, running ``read`` to create it on first use."""
        tensor = self._tensors.get(name)
        if tensor is not None:
            return tensor
        with self._lock:
            tensor = self._tensors.get(name)
            if tensor is None:
                with torch.inference_mode(False):
                    tensor = read()
                self._tensors[name] = tensor
            return tensor
