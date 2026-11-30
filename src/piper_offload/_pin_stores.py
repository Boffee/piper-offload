"""Internal Tier 2a/2b file-slab store backing :class:`~piper_offload.pin_manager.PinManager`."""

from __future__ import annotations

import contextlib
import io
import logging
import mmap
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import torch

from . import _transfer_priority as transfer_priority
from . import file_tensor as _file_tensor
from ._direct_io import DirectFileReader, DirectReadRequest
from ._host_registration import HostRegistrationBackend
from .file_tensor import FileBackedTensor, FileRef, _FileSlice
from .host_arena import ArenaAllocation, HostSlabArena

type HostSource = torch.Tensor | FileBackedTensor
type FileKey = tuple[FileRef, int, int]

logger = logging.getLogger(__name__)

_BUFFERED_FALLBACK_CHUNK_BYTES = 4 * 1024 * 1024
_BUFFERED_FALLBACK_MAX_INFLIGHT = 2


def _drain_pending_staging(pending: deque[tuple[torch.cuda.Event, torch.Tensor]]) -> None:
    while pending:
        event, _staged = pending[0]
        event.synchronize()
        pending.popleft()


def _buffered_sync_copy(
    handle: int | io.FileIO,
    offset: int,
    length: int,
    dst_u8: torch.Tensor,
) -> None:
    buf = bytearray(min(length, _BUFFERED_FALLBACK_CHUNK_BYTES))
    with torch.inference_mode(False):
        chunk_t = torch.frombuffer(buf, dtype=torch.uint8)
    with memoryview(buf) as mv:
        for rel in range(0, length, len(buf)):
            chunk_len = min(len(buf), length - rel)
            _file_tensor._read_opened_exact(handle, offset + rel, mv[:chunk_len])
            dst_u8[rel : rel + chunk_len].copy_(chunk_t[:chunk_len], non_blocking=False)


def _buffered_async_cuda_copy(
    handle: int | io.FileIO,
    offset: int,
    length: int,
    dst_u8: torch.Tensor,
    device: torch.device,
) -> list[tuple[torch.cuda.Event, torch.Tensor]]:
    inflight: deque[tuple[torch.cuda.Event, torch.Tensor, bytearray]] = deque()
    stream = torch.cuda.current_stream(device)
    try:
        for rel in range(0, length, _BUFFERED_FALLBACK_CHUNK_BYTES):
            chunk_len = min(_BUFFERED_FALLBACK_CHUNK_BYTES, length - rel)
            if len(inflight) >= _BUFFERED_FALLBACK_MAX_INFLIGHT:
                old_ev, reuse_t, reuse_buf = inflight.popleft()
                old_ev.synchronize()
            else:
                reuse_buf = bytearray(chunk_len)
                with torch.inference_mode(False):
                    reuse_t = torch.frombuffer(reuse_buf, dtype=torch.uint8)
            with memoryview(reuse_buf) as base_mv, base_mv[:chunk_len] as mv:
                _file_tensor._read_opened_exact(handle, offset + rel, mv)
            transfer_priority.copy_host_to_device(dst_u8[rel : rel + chunk_len], reuse_t[:chunk_len])
            ev = torch.cuda.Event()
            ev.record(stream)
            inflight.append((ev, reuse_t, reuse_buf))
    except BaseException:
        with contextlib.suppress(Exception):
            stream.synchronize()
        inflight.clear()
        raise
    return [(ev, t) for ev, t, _buf in inflight]


def _page_rounded(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def _file_range_key(tensor: FileBackedTensor) -> tuple[FileRef, int, int]:
    return (tensor.file, tensor.offset, tensor.nbytes)


def _alloc_view_for_source(alloc: ArenaAllocation, source: FileBackedTensor) -> torch.Tensor:
    with torch.inference_mode(False):
        template = torch.empty(source.shape, dtype=source.dtype, device="meta")
    return alloc.tensor_view(template)


class Tier(Enum):
    """Residency tier for cached checkpoint spans."""

    PINNED = "pinned"
    PRIVATE = "private"


@dataclass(eq=False)
class _FileEntry:
    """Cached checkpoint span in either Tier 2a (pinned) or Tier 2b (private pageable)."""

    key: FileKey
    size: int
    tier: Tier
    alloc: ArenaAllocation
    leases: int = 0
    pin_leases: int = 0
    drop_on_idle: bool = False

    @property
    def registered(self) -> int:
        if self.tier is not Tier.PINNED:
            raise RuntimeError("Tier 2b private copy has no pinned registration pointer")
        return self.alloc.pointer


@dataclass(slots=True)
class _PreparedFileCopy:
    """Allocated Tier 2a span awaiting or filled from checkpoint storage."""

    key: FileKey
    size: int
    source: _FileSlice
    alloc: ArenaAllocation
    tensors: list[FileBackedTensor]
    error: str | None = None


class _FileCache:
    """Tier 2a pre-pinned slab cache, Tier 2b private overflow pool, and Direct I/O fill."""

    def __init__(
        self,
        *,
        slab_bytes: int,
        backend: HostRegistrationBackend,
    ) -> None:
        self.entries: dict[FileKey, _FileEntry] = {}
        self.pinned_count = 0
        self.private_count = 0
        self.reader = DirectFileReader()
        self.tier2a = HostSlabArena(
            pinned=True,
            max_bytes=None,
            slab_bytes=slab_bytes,
            backend=backend,
        )
        self.tier2b = HostSlabArena(
            pinned=False,
            max_bytes=None,
            slab_bytes=slab_bytes,
        )

    def commit_entry_locked(
        self,
        key: FileKey,
        size: int,
        alloc: ArenaAllocation,
        *,
        tier: Tier = Tier.PINNED,
    ) -> _FileEntry:
        entry = _FileEntry(
            key=key,
            size=size,
            tier=tier,
            alloc=alloc,
        )
        self.entries[key] = entry
        if tier is Tier.PINNED:
            self.pinned_count += 1
        else:
            self.private_count += 1
        return entry

    def set_tier_locked(self, entry: _FileEntry, new_tier: Tier) -> None:
        if entry.tier is new_tier:
            return
        if entry.tier is Tier.PINNED:
            self.pinned_count -= 1
            self.private_count += 1
        else:
            self.private_count -= 1
            self.pinned_count += 1
        entry.tier = new_tier

    def detach_locked(self, entry: _FileEntry) -> ArenaAllocation | None:
        if self.entries.get(entry.key) is not entry:
            return None
        del self.entries[entry.key]
        if entry.tier is Tier.PINNED:
            self.pinned_count -= 1
        else:
            self.private_count -= 1
        return entry.alloc

    def demote_to_private_alloc(
        self,
        alloc_2a: ArenaAllocation,
        size: int,
        *,
        max_private_bytes: int | None,
        evict_one_private: Callable[[], bool],
    ) -> ArenaAllocation | None:
        if max_private_bytes == 0:
            return None
        needed_2b = _page_rounded(size)
        if max_private_bytes is not None and needed_2b > max_private_bytes:
            return None
        priv_alloc: ArenaAllocation | None = None
        while True:
            priv_alloc = self.tier2b.allocate(size, max_bytes=max_private_bytes)
            if priv_alloc is not None:
                break
            if not evict_one_private():
                return None
        try:
            priv_alloc.as_uint8_tensor().copy_(alloc_2a.as_uint8_tensor())
        except BaseException:
            try:
                priv_alloc.release()
            finally:
                self.tier2b.trim_empty(0)
            raise
        return priv_alloc

    def fill_batch(self, items: Sequence[_PreparedFileCopy]) -> None:
        if not items:
            return
        views: list[memoryview] = []
        requests: list[DirectReadRequest] = []
        try:
            for item in items:
                mv = item.alloc.payload_view()
                views.append(mv)
                requests.append(
                    DirectReadRequest(
                        source=item.source,
                        destination=mv,
                        head_pad=0,
                        aligned_target=False,
                    )
                )
            try:
                self.reader.read_into(requests)
            except (OSError, ValueError) as batch_error:
                if len(items) == 1:
                    items[0].error = str(batch_error)
                    return
                for item, req in zip(items, requests, strict=True):
                    try:
                        self.reader.read_into([req])
                    except (OSError, ValueError) as item_error:
                        item.error = str(item_error)
        finally:
            for mv in views:
                mv.release()
            views.clear()
