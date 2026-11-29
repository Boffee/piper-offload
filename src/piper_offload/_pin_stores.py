"""Internal in-place and file-slab stores backing :class:`~piper_offload.pin_manager.PinManager`."""

from __future__ import annotations

import contextlib
import io
import logging
import mmap
import threading
import weakref
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch

from . import _transfer_priority as transfer_priority
from . import file_tensor as _file_tensor
from ._direct_io import DirectFileReader, DirectReadRequest
from ._host_registration import HostRegistrationBackend, HostRegistrationRefusedError
from .file_tensor import FileRef, FileSlice, FileTensor
from .host_arena import ArenaAllocation, HostSlabArena

type HostSource = torch.Tensor | FileTensor
type FileKey = int | tuple[FileRef, int, int]
type EntryKey = FileKey

logger = logging.getLogger(__name__)

_RETAINED_STORAGES: dict[int, torch.UntypedStorage] = {}
_RETAINED_STORAGES_LOCK = threading.Lock()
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


def _retain_storage(storage: torch.UntypedStorage) -> None:
    with _RETAINED_STORAGES_LOCK:
        _RETAINED_STORAGES[id(storage)] = storage


def _page_rounded(nbytes: int) -> int:
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def _file_range_key(tensor: FileTensor) -> tuple[FileRef, int, int]:
    return (tensor.file_ref, tensor.slice.offset, tensor.slice.length)


def _alloc_view_for_source(alloc: ArenaAllocation, source: HostSource) -> torch.Tensor:
    if isinstance(source, FileTensor):
        with torch.inference_mode(False):
            template = torch.empty(source.shape, dtype=source.dtype, device="meta")
        return alloc.tensor_view(template)
    return alloc.tensor_view(source)


class Tier(Enum):
    """Residency tier for cached checkpoint spans."""

    PINNED = "pinned"
    PRIVATE = "private"


@dataclass(eq=False)
class _InPlaceEntry:
    """In-place CUDA/HIP host registration for an anonymous or relay CPU storage."""

    pointer: int
    size: int
    charged_bytes: int
    storage: torch.UntypedStorage
    leases: int = 0
    pin_leases: int = 0
    owners: dict[int, weakref.ReferenceType[HostSource]] = field(default_factory=dict)
    retired: bool = False

    @property
    def key(self) -> int:
        return self.pointer

    @property
    def registered(self) -> int:
        return self.pointer


@dataclass(eq=False)
class _FileEntry:
    """Cached checkpoint span in either Tier 2a (pinned) or Tier 2b (private pageable)."""

    key: FileKey
    size: int
    tier: Tier
    alloc: ArenaAllocation
    storage: torch.UntypedStorage | None = None
    leases: int = 0
    pin_leases: int = 0
    owners: dict[int, weakref.ReferenceType[HostSource]] = field(default_factory=dict)
    retired: bool = False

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
    storage: torch.UntypedStorage | None
    source: FileSlice
    alloc: ArenaAllocation
    tensors: list[HostSource]
    error: str | None = None


class _InPlacePool:
    """Registry and CUDA/HIP registration operations for non-file host storages."""

    def __init__(self, lock: contextlib.AbstractContextManager[bool]) -> None:
        self._lock = lock
        self.entries: dict[int, _InPlaceEntry] = {}
        self.pinned_bytes = 0
        self.registration_failures = 0
        self.unregistration_failures = 0

    def validate_size(self, pointer: int, size: int) -> None:
        entry = self.entries.get(pointer)
        if entry is not None and entry.size != size:
            raise ValueError("Overlapping host storage ranges must use views of one storage")

    def register_with_retry(
        self,
        backend: HostRegistrationBackend,
        pointer: int,
        size: int,
        *,
        on_capacity_retry: Callable[[int], bool],
    ) -> Literal["ok", "refused", "capacity"]:
        target = max(mmap.PAGESIZE, _page_rounded(size))
        while True:
            try:
                registered = backend.register(pointer, size)
            except HostRegistrationRefusedError:
                with self._lock:
                    self.registration_failures += 1
                return "refused"
            except Exception:
                with self._lock:
                    self.registration_failures += 1
                raise
            if registered:
                return "ok"
            with self._lock:
                self.registration_failures += 1
            if not on_capacity_retry(target):
                return "capacity"

    def commit_entry_locked(
        self, pointer: int, size: int, storage: torch.UntypedStorage
    ) -> _InPlaceEntry:
        charged = _page_rounded(size)
        entry = _InPlaceEntry(
            pointer=pointer,
            size=size,
            charged_bytes=charged,
            storage=storage,
        )
        self.entries[pointer] = entry
        self.pinned_bytes += charged
        return entry

    def detach_locked(self, entry: _InPlaceEntry) -> bool:
        if self.entries.get(entry.pointer) is not entry:
            return False
        del self.entries[entry.pointer]
        self.pinned_bytes -= entry.charged_bytes
        return True

    def unregister_detached(
        self, backend: HostRegistrationBackend, entry: _InPlaceEntry
    ) -> bool:
        try:
            backend.unregister(entry.pointer)
        except Exception as error:
            with self._lock:
                self.unregistration_failures += 1
            _retain_storage(entry.storage)
            logger.warning(
                "Host unregistration failed; retaining storage without further retries: %s",
                str(error),
            )
            return False
        return True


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

    def validate_size(self, key: FileKey, size: int) -> None:
        entry = self.entries.get(key)
        if entry is not None and entry.size != size:
            raise ValueError("Overlapping host storage ranges must use views of one storage")

    def commit_entry_locked(
        self,
        key: FileKey,
        size: int,
        alloc: ArenaAllocation,
        storage: torch.UntypedStorage | None,
        *,
        tier: Tier = Tier.PINNED,
    ) -> _FileEntry:
        entry = _FileEntry(
            key=key,
            size=size,
            tier=tier,
            alloc=alloc,
            storage=storage,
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
        entry.storage = None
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
