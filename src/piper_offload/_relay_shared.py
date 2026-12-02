"""Same-machine relay: GPU -> shared host slot -> peer GPU.

Each rank owns three outgoing slots in one shared payload mapping. Slots are
reused across peer rounds, bounding storage independently of the number of
pairs. All-gather and broadcast publish each chunk once for all peers; scatter
visits each receiver in turn. Reduce-scatter and all-to-all pack each rank's
(W - 1) remote peer slices into subslots and skip host staging for the local
rank's own slice, falling back to per-target rounds when slots cannot hold
(W - 1) 16-byte-aligned subslots; all-to-all first agrees on every peer pair's
byte count before writing outputs. Two-rank or small SUM all-reduces publish each
original chunk once for all peers; larger SUMs with three or more ranks
reduce-scatter 16-byte-aligned partitions before all-gathering the reduced
partitions, cutting peer reads to 2(W - 1)/W while preserving rank-ordered FP32
accumulation. Coalesced all-gather, SUM all-reduce, and reduce-scatter pack their
tensor lists into one continuous chunked transfer. On x86_64/AMD64, rank
agreement and chunk ready/free signaling run through a small unpinned
shared-memory control mapping; other architectures fall back to Gloo control
messages. Optional Linux GPU IPC staging replaces host slots with a per-rank
device staging ring without requiring NCCL, RCCL, or cross-process GPU events.
"""

import functools
import hashlib
import json
import mmap
import os
import socket
import struct
import tempfile
import uuid
from bisect import bisect_right
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Protocol

import torch
import torch.distributed as dist

from ._host_region import PinnedHostBuffer
from ._relay_ipc import IpcSlotView, PeerStagingArena, open_ipc_arena
from ._relay_signal import (
    OrphanedCollectiveError,
    RelayControl,
    SharedControl,
    control_bytes,
    shared_control_supported,
)

type _Slot = torch.Tensor | IpcSlotView


class _PinProvider(Protocol):
    def ensure_pinned(self, device: torch.device | None = None) -> bool: ...

    def close(self) -> bool: ...

BUFFERS_PER_RANK = 3
_REDUCTION_LANES = 3
_MAX_FUSED_REDUCE_RANKS = _REDUCTION_LANES + 1
_MIN_PIPELINE_CHUNK_BYTES = 1024 * 1024
_REDUCE_SCATTER_MIN_BYTES = 256 * 1024
_TARGET_PIPELINE_CHUNKS = 6
_IPC_CLOSE_OP = -1
_OPERATIONS = (
    "broadcast",
    "scatter",
    "allgather",
    "allreduce",
    "allgather_coalesced",
    "allreduce_coalesced",
    "reduce_scatter",
    "reduce_scatter_coalesced",
    "alltoall",
    "barrier",
)
REDUCTION_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
COPY_DTYPES = (
    *REDUCTION_DTYPES,
    torch.float64,
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.complex64,
    torch.complex128,
)


def shared_slot_bytes(nbytes: int, world_size: int) -> int:
    """Keep large DMA slots 4 KiB aligned while allowing tiny staging budgets."""
    capacity = nbytes // (world_size * BUFFERS_PER_RANK)
    alignment = 4096 if capacity >= 4096 else 16
    return capacity // alignment * alignment


def _shared_chunk_bytes(length: int, capacity: int) -> int:
    """Pick a deterministic 4 KiB-aligned chunk size up to capacity for full-duplex overlap.

    Depends only on ``(length, capacity)`` so ranks with different pinning
    outcomes choose identical chunk boundaries.
    """
    if length <= _MIN_PIPELINE_CHUNK_BYTES or capacity < 4096:
        return capacity
    min_chunks = (length + capacity - 1) // capacity
    desired_chunks = min(_TARGET_PIPELINE_CHUNKS, length // _MIN_PIPELINE_CHUNK_BYTES)
    chunks = max(min_chunks, desired_chunks)
    if chunks <= 1:
        return capacity
    return min(capacity, ((length + chunks - 1) // chunks + 4095) // 4096 * 4096)


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


@functools.cache
def _load_triton_sum() -> Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None:
    try:
        from ._triton_relay_sum import sum_ranks  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None
    return sum_ranks


def _select_fused_sum(
    device: torch.device, world_size: int,
) -> Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None:
    if device.type != "cuda" or not 2 <= world_size <= _MAX_FUSED_REDUCE_RANKS:
        return None
    return _load_triton_sum()


def _batch_signature(tensors: Sequence[torch.Tensor]) -> int:
    digest = hashlib.blake2b(digest_size=8)
    for tensor in tensors:
        digest.update(struct.pack("<QQ", tensor.nbytes, COPY_DTYPES.index(tensor.dtype)))
    return struct.unpack("<q", digest.digest())[0]


def _pack_spans(lengths: Sequence[int], *, align: int = 1) -> tuple[list[tuple[int, int, int]], int]:
    """Pack non-empty byte lengths into ``(tensor_index, span_start, span_length)`` and total bytes."""
    spans: list[tuple[int, int, int]] = []
    offset = 0
    for index, length in enumerate(lengths):
        if length == 0:
            continue
        if align > 1:
            offset = (offset + align - 1) // align * align
        spans.append((index, offset, length))
        offset += length
    return spans, offset


def _chunk_pieces(
    spans: Sequence[tuple[int, int, int]], span_ends: Sequence[int], start: int, end: int,
) -> list[tuple[int, int, int, int]]:
    """Return ``(tensor_index, slot_offset, tensor_offset, length)`` overlapping ``[start, end)``."""
    pieces: list[tuple[int, int, int, int]] = []
    index = bisect_right(span_ends, start)
    while index < len(spans):
        tensor_index, span_start, span_length = spans[index]
        if span_start >= end:
            break
        lo = max(start, span_start)
        hi = min(end, span_start + span_length)
        pieces.append((tensor_index, lo - start, lo - span_start, hi - lo))
        index += 1
    return pieces


def _partition_bytes(total_bytes: int, world_size: int) -> list[tuple[int, int]]:
    """Split ``[0, total_bytes)`` into ``world_size`` 16-byte-aligned owner ranges."""
    blocks = (total_bytes + 15) // 16
    bounds = [min(total_bytes, (rank * blocks // world_size) * 16) for rank in range(world_size)]
    bounds.append(total_bytes)
    return [(bounds[rank], bounds[rank + 1]) for rank in range(world_size)]


def _reduce_scatter_sub_cap(capacity: int, world_size: int) -> int:
    """Return the aligned per-owner subslot budget inside one outgoing slot."""
    raw = capacity // (world_size - 1)
    alignment = 4096 if raw >= 4096 else 16
    return raw // alignment * alignment


def _use_reduce_scatter(world_size: int, total_bytes: int, capacity: int) -> bool:
    return (
        world_size >= 3
        and total_bytes >= _REDUCE_SCATTER_MIN_BYTES
        and _reduce_scatter_sub_cap(capacity, world_size) > 0
    )


def _copy_packed_to_slot(
    slot: _Slot,
    sources: Sequence[torch.Tensor],
    spans: Sequence[tuple[int, int, int]],
    span_ends: Sequence[int],
    start: int,
    end: int,
    asynchronous: bool,
) -> None:
    for ti, slot_off, t_off, part_len in _chunk_pieces(spans, span_ends, start, end):
        slot[slot_off:slot_off + part_len].copy_(
            sources[ti][t_off:t_off + part_len], non_blocking=asynchronous,
        )


def _copy_from_slot(dst: torch.Tensor, src: _Slot, *, non_blocking: bool) -> None:
    if isinstance(src, IpcSlotView):
        src.copy_to(dst)
    else:
        dst.copy_(src, non_blocking=non_blocking)


def _make_slice_fill(
    source: torch.Tensor,
    asynchronous: bool,
) -> Callable[[_Slot, int, int], None]:
    def fill(slot: _Slot, start: int, width: int) -> None:
        slot.copy_(source[start:start + width], non_blocking=asynchronous)

    return fill


def _make_packed_fill(
    sources: Sequence[torch.Tensor],
    spans: Sequence[tuple[int, int, int]],
    span_ends: Sequence[int],
    asynchronous: bool,
) -> Callable[[_Slot, int, int], None]:
    def fill(slot: _Slot, start: int, width: int) -> None:
        _copy_packed_to_slot(slot, sources, spans, span_ends, start, start + width, asynchronous)

    return fill


def _create_mapping(size: int) -> tuple[mmap.mmap, str]:
    if os.name == "nt":
        name = f"piper-relay-{uuid.uuid4().hex}"
        return mmap.mmap(-1, size, tagname=name), name
    directory = "/dev/shm" if Path("/dev/shm").is_dir() else None
    fd, name = tempfile.mkstemp(prefix="piper-relay-", dir=directory)
    try:
        # Reserve tmpfs capacity before mapping; ftruncate alone can defer an
        # out-of-space error until a fatal SIGBUS during a GPU/CPU transfer.
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(fd, 0, size)
        else:
            os.ftruncate(fd, size)
        return mmap.mmap(fd, size), name
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    finally:
        os.close(fd)


def _open_mapping(name: str, size: int) -> mmap.mmap:
    if os.name == "nt":
        return mmap.mmap(-1, size, tagname=name)
    with open(name, "r+b") as file:
        return mmap.mmap(file.fileno(), size)


def _close_mappings(mappings: list[mmap.mmap]) -> None:
    for mapping in mappings:
        mapping.close()
    mappings.clear()


def _unlink_paths(names: Sequence[str]) -> None:
    if os.name == "nt":
        return
    for name in names:
        if name:
            Path(name).unlink(missing_ok=True)


def _create_shared_mappings(
    store: dist.Store, rank: int, world_size: int, sizes: Sequence[int], timeout: timedelta,
) -> list[mmap.mmap]:
    store = dist.PrefixStore("piper_relay_shared", store)
    mappings: list[mmap.mmap] = []
    names: list[str] = []
    try:
        if rank == 0:
            try:
                for size in sizes:
                    mapping, name = _create_mapping(size)
                    mappings.append(mapping)
                    names.append(name)
                descriptor = {"names": names, "host": socket.gethostname(), "error": ""}
            except Exception as error:
                _close_mappings(mappings)
                descriptor = {"error": str(error)}
            store.set("mapping", json.dumps(descriptor))
        descriptor = json.loads(store.get("mapping"))
        error_message = descriptor["error"]
        if not error_message:
            try:
                if descriptor["host"] != socket.gethostname():
                    raise RuntimeError("shared relay requires all ranks on the same machine")
                if rank != 0:
                    for name, size in zip(descriptor["names"], sizes, strict=True):
                        mappings.append(_open_mapping(name, size))
            except Exception as error:
                _close_mappings(mappings)
                error_message = str(error)
        store.set(str(rank), error_message)
        keys = [str(r) for r in range(world_size)]
        store.wait(keys, timeout)
        errors = [store.get(key).decode() for key in keys]
        if any(errors):
            raise RuntimeError(f"Could not initialize shared relay: {next(e for e in errors if e)}")
        return mappings
    except BaseException:
        _close_mappings(mappings)
        raise
    finally:
        if rank == 0:
            _unlink_paths(names)


def create_shared_buffer(
    store: dist.Store, rank: int, world_size: int, nbytes: int, timeout: timedelta,
) -> torch.Tensor:
    """Attach all ranks, then unlink POSIX names while mappings remain alive.

    frombuffer retains the mmap object through the tensor's storage. Never
    explicitly close it: outstanding host-registration storage references must
    also keep the mapping alive if native unregistration fails.
    """
    return torch.frombuffer(_create_shared_mappings(store, rank, world_size, (nbytes,), timeout)[0], dtype=torch.uint8)


class _GlooControl:
    """Fallback collective metadata and chunk signaling over CPU Gloo."""

    def __init__(self, group: dist.ProcessGroupGloo, world_size: int) -> None:
        self._group = group
        self._world_size = world_size
        self._send_signal = torch.empty(1, dtype=torch.int64)
        self._recv_signals = torch.empty(max(1, world_size - 1), dtype=torch.int64)
        self._recv_slots = tuple(self._recv_signals[i:i + 1] for i in range(self._recv_signals.numel()))
        self._pending: list[dist.Work] = []

    def agree(self, op: int, nbytes: int, kind: int, detail: int, timeout: timedelta) -> None:
        metadata = torch.tensor([op, nbytes, kind, detail], dtype=torch.int64)
        gathered = [torch.empty_like(metadata) for _ in range(self._world_size)]
        self._group.allgather([gathered], [metadata]).wait(timeout)  # type: ignore[attr-defined]
        if any(not torch.equal(metadata, other) for other in gathered):
            raise ValueError(
                "shared relay collective operation, device, payload bytes and root/dtype must match across ranks",
            )

    def signal(
        self, peers: Sequence[tuple[int | None, int | None]], tag: int, sequence: int, timeout: timedelta,
    ) -> None:
        # Post all sends and receives before waiting, including across peers in
        # cyclic rounds and multi-rank reductions. Completion precedes reusing
        # these persistent control tensors.
        # PyTorch's Gloo stubs omit its send/recv and collective bindings.
        self._send_signal[0] = sequence
        receivers = 0
        try:
            for send, receive in peers:
                if send is not None:
                    self._pending.append(self._group.send([self._send_signal], send, tag))  # type: ignore[attr-defined]
                if receive is not None:
                    slot = self._recv_slots[receivers]
                    receivers += 1
                    self._pending.append(self._group.recv([slot], receive, tag))  # type: ignore[attr-defined]
            for work in reversed(self._pending):
                work.wait(timeout)
        finally:
            self._pending.clear()
        if receivers and any(self._recv_signals[i].item() != sequence for i in range(receivers)):
            raise RuntimeError("shared relay control sequence mismatch")

    def skip_ready(self, peer: int, count: int) -> None:
        del peer, count

    def abort(self) -> None:
        return


class SharedRelay:
    buffer_count = BUFFERS_PER_RANK

    def __init__(
        self, store: dist.Store, group: dist.ProcessGroupGloo, rank: int, world_size: int,
        nbytes: int, timeout: timedelta, *, ipc: bool = False,
    ) -> None:
        self._group: dist.ProcessGroupGloo | None = group
        control: RelayControl
        if shared_control_supported():
            payload_mapping, control_mapping = _create_shared_mappings(
                store, rank, world_size, (nbytes, control_bytes(world_size)), timeout,
            )
            buffer = torch.frombuffer(payload_mapping, dtype=torch.uint8)
            control = SharedControl(control_mapping, rank, world_size)
        else:
            buffer = create_shared_buffer(store, rank, world_size, nbytes, timeout)
            control = _GlooControl(group, world_size)
        buffer_pin = PinnedHostBuffer(buffer, label="shared relay buffer")
        self._init_common(
            buffer=buffer,
            buffer_pin=buffer_pin,
            owns_buffer_pin=True,
            control=control,
            rank=rank,
            world_size=world_size,
            nbytes=nbytes,
            timeout=timeout,
            peer_opener=self._open_ipc if (ipc and world_size > 1) else None,
        )

    @classmethod
    def from_local(
        cls,
        *,
        buffer: torch.Tensor,
        buffer_pin: _PinProvider,
        control: RelayControl,
        rank: int,
        world_size: int,
        nbytes: int,
        timeout: timedelta,
        peer_opener: Callable[[torch.device, int, int], PeerStagingArena | None] | None = None,
    ) -> SharedRelay:
        """Build an in-process rank handle sharing a group-owned host buffer and control hub."""
        relay = cls.__new__(cls)
        relay._group = None
        relay._init_common(
            buffer=buffer,
            buffer_pin=buffer_pin,
            owns_buffer_pin=False,
            control=control,
            rank=rank,
            world_size=world_size,
            nbytes=nbytes,
            timeout=timeout,
            peer_opener=(
                (lambda device: peer_opener(device, relay.capacity, relay.buffer_count))
                if (peer_opener is not None and world_size > 1)
                else None
            ),
        )
        return relay

    def _init_common(
        self,
        *,
        buffer: torch.Tensor,
        buffer_pin: _PinProvider,
        owns_buffer_pin: bool,
        control: RelayControl,
        rank: int,
        world_size: int,
        nbytes: int,
        timeout: timedelta,
        peer_opener: Callable[[torch.device], PeerStagingArena | None] | None,
    ) -> None:
        self.buffer = buffer
        self._buffer_pin = buffer_pin
        self._owns_buffer_pin = owns_buffer_pin
        self._control: RelayControl = control
        self.rank = rank
        self.world_size = world_size
        self._peers: tuple[tuple[int, int], ...] = tuple(
            ((rank + step) % world_size, (rank - step) % world_size)
            for step in range(1, world_size)
        )
        self.capacity = shared_slot_bytes(nbytes, world_size)
        self.timeout = timeout
        # Set once a collective fails or is interrupted after its metadata
        # exchange begins; the group then refuses every later operation.
        self.broken = False
        self.device: torch.device | None = None
        self.download: torch.cuda.Stream | None = None
        self.upload: torch.cuda.Stream | None = None
        self.ready: list[torch.cuda.Event] = []
        self.uploaded: list[torch.cuda.Event] = []
        self._reduction_buffer: torch.Tensor | None = None
        self._download_dirty = False
        self._upload_dirty = False
        self._peer_opener = peer_opener
        self._ipc_enabled = peer_opener is not None
        self._ipc_checked = False
        self._ipc: PeerStagingArena | None = None
        self._active_ipc: PeerStagingArena | None = None

    @property
    def ipc_active(self) -> bool:
        return self._ipc is not None

    def _ipc_mode(self, device: torch.device) -> int:
        if not self._ipc_enabled or device.type != "cuda":
            return 0
        if not self._ipc_checked:
            return 1
        return 1 if self._ipc is not None and device == self._ipc.device else 0

    def _ipc_exchange(self, payload: bytes, timeout: timedelta) -> list[bytes]:
        assert self._group is not None
        local = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        self._group.allgather([gathered], [local]).wait(timeout)  # type: ignore[attr-defined]
        return [bytes(buf.tolist()) for buf in gathered]

    def _ipc_close_barrier(self, timeout: timedelta) -> None:
        self._control.agree(_IPC_CLOSE_OP, 0, 0, 0, timeout)

    def _open_ipc(self, device: torch.device) -> PeerStagingArena | None:
        return open_ipc_arena(
            self._ipc_exchange, self._ipc_close_barrier, self.rank, self.world_size, device,
            self.capacity, self.buffer_count, self.timeout,
        )

    def _ensure_ipc(self, device: torch.device) -> None:
        self._ipc_checked = True
        assert self._peer_opener is not None
        self._ipc = self._peer_opener(device)

    def close(self) -> None:
        ipc = self._ipc
        self._ipc = None
        self._active_ipc = None
        self._peer_opener = None
        self._reduction_buffer = None
        try:
            if ipc is not None:
                ipc.close(broken=self.broken, timeout=self.timeout)
        finally:
            try:
                if self._owns_buffer_pin:
                    self._buffer_pin.close()
            finally:
                self.download = None
                self.upload = None
                self.ready = []
                self.uploaded = []
                with torch.inference_mode(False):
                    self.buffer = torch.empty(0, dtype=torch.uint8)

    def local_buffer(self) -> torch.Tensor:
        start = self.rank * self.buffer_count * self.capacity
        return self.buffer[start:start + self.buffer_count * self.capacity]

    def _slot(self, rank: int, lane: int, width: int) -> _Slot:
        if self._active_ipc is not None:
            stream = self.download if rank == self.rank else self.upload
            assert stream is not None
            return IpcSlotView(self._active_ipc, rank, lane, 0, width, stream)
        start = (rank * self.buffer_count + lane) * self.capacity
        return self.buffer[start:start + width]

    def _prepare_streams(self, device: torch.device) -> None:
        if self.device != device:
            download = torch.cuda.Stream(device=device)
            upload = torch.cuda.Stream(device=device)
            ready = [torch.cuda.Event() for _ in range(self.buffer_count)]
            uploaded = [torch.cuda.Event() for _ in range(self.buffer_count)]
            self.download = download
            self.upload = upload
            self.ready = ready
            self.uploaded = uploaded
            self.device = device
        assert self.download is not None
        assert self.upload is not None
        current = torch.cuda.current_stream(device)
        self.download.wait_stream(current)
        self.upload.wait_stream(current)

    def _signal(
        self, peers: Sequence[tuple[int | None, int | None]], tag: int, sequence: int,
    ) -> None:
        self._control.signal(peers, tag, sequence, self.timeout)

    def _transfer_single(
        self, source: torch.Tensor | None, destination: torch.Tensor | None,
        peers: Sequence[tuple[int | None, int | None]], sender: int | None, asynchronous: bool,
    ) -> None:
        tensor = source if source is not None else destination
        assert tensor is not None
        fill = None if source is None else _make_slice_fill(source, asynchronous)
        with closing(self._chunks(fill, tensor.numel(), peers, asynchronous)) as chunks:
            for index, start, width in chunks:
                if destination is not None:
                    assert sender is not None
                    _copy_from_slot(
                        destination[start:start + width],
                        self._slot(sender, index % self.buffer_count, width),
                        non_blocking=asynchronous,
                    )

    def _chunks(
        self, fill: Callable[[_Slot, int, int], None] | None, length: int,
        peers: Sequence[tuple[int | None, int | None]], asynchronous: bool,
        *, chunk_bytes: int | None = None,
    ) -> Generator[tuple[int, int, int]]:
        """Yield published chunks on the upload stream; acknowledge every reader."""
        chunk_size = _shared_chunk_bytes(length, self.capacity) if chunk_bytes is None else chunk_bytes
        count = max(1, (length + chunk_size - 1) // chunk_size)
        receiving = any(receive is not None for _, receive in peers)
        release_peers = [(receive, send) for send, receive in peers]

        def download(index: int) -> None:
            if fill is None:
                return
            start = index * chunk_size
            width = min(chunk_size, length - start)
            with torch.cuda.stream(self.download) if asynchronous else nullcontext():
                if asynchronous:
                    self._download_dirty = True
                fill(self._slot(self.rank, index % self.buffer_count, width), start, width)
                if asynchronous:
                    self.ready[index % self.buffer_count].record(self.download)

        def release(index: int) -> None:
            if receiving and asynchronous:
                self.uploaded[index % self.buffer_count].synchronize()
            # The receiver acknowledges only after its GPU stops reading the
            # shared slot. This is the producer's permission to overwrite it.
            self._signal(release_peers, 1, index)

        for index in range(min(self.buffer_count, count)):
            download(index)
        for index in range(count):
            # Releasing chunk (index - (B - 1)) frees the exact lane (index + 1)
            # will fill while upload(index - 1) remains in flight on another lane.
            if index >= self.buffer_count - 1 and index + 1 < count:
                release(index - (self.buffer_count - 1))
                download(index + 1)
            if fill is not None and asynchronous:
                self.ready[index % self.buffer_count].synchronize()
            self._signal(peers, 0, index)
            start = index * chunk_size
            width = min(chunk_size, length - start)
            with torch.cuda.stream(self.upload) if asynchronous else nullcontext():
                if receiving and asynchronous:
                    self._upload_dirty = True
                yield index, start, width
                if receiving and asynchronous:
                    self.uploaded[index % self.buffer_count].record(self.upload)
        if fill is not None and asynchronous:
            self._download_dirty = False
        # All uploads execute in FIFO order on self.upload, so waiting for the
        # final chunk confirms every earlier peer slot read has finished.
        release(count - 1)
        if receiving and asynchronous:
            self._upload_dirty = False

    def broadcast(self, tensor: torch.Tensor, root: int) -> None:
        with self._collective("broadcast", [tensor], root) as asynchronous:
            if self.world_size == 1 or tensor.numel() == 0:
                return
            data = _bytes(tensor)
            if self.rank == root:
                peers: Sequence[tuple[int | None, int | None]] = [
                    (peer, None) for peer in range(self.world_size) if peer != root
                ]
                self._transfer_single(data, None, peers, None, asynchronous)
            else:
                self._transfer_single(None, data, [(None, root)], root, asynchronous)

    def scatter(
        self, sources: Sequence[torch.Tensor], output: torch.Tensor, root: int,
    ) -> None:
        with self._collective("scatter", [output], root) as asynchronous:
            destination = _bytes(output)
            if self.rank == root:
                self._local_copy(destination, _bytes(sources[root]), asynchronous=asynchronous)
            if self.world_size == 1 or destination.numel() == 0:
                return
            if self.rank == root:
                for peer in range(self.world_size):
                    if peer != root:
                        self._transfer_single(_bytes(sources[peer]), None, [(peer, None)], None, asynchronous)
                return
            chunk_bytes = _shared_chunk_bytes(destination.numel(), self.capacity)
            count = max(1, (destination.numel() + chunk_bytes - 1) // chunk_bytes)
            step = self.rank - int(self.rank > root)
            self._control.skip_ready(root, step * count)
            self._transfer_single(None, destination, [(None, root)], root, asynchronous)

    def allgather(
        self, sources: Sequence[torch.Tensor], outputs_list: Sequence[Sequence[torch.Tensor]],
    ) -> None:
        op = "allgather" if len(sources) == 1 else "allgather_coalesced"
        with self._collective(op, sources, -1) as asynchronous:
            byte_sources = [_bytes(t) for t in sources]
            byte_outputs = [[_bytes(out) for out in outs] for outs in outputs_list]
            for src, outs in zip(byte_sources, byte_outputs, strict=True):
                self._local_copy(outs[self.rank], src, asynchronous=asynchronous)
            spans, total_bytes = _pack_spans([t.numel() for t in byte_sources])
            if self.world_size == 1 or total_bytes == 0:
                return
            span_ends = [start + length for _, start, length in spans]
            fill = _make_packed_fill(byte_sources, spans, span_ends, asynchronous)
            with closing(self._chunks(fill, total_bytes, self._peers, asynchronous)) as chunks:
                for index, start, width in chunks:
                    lane = index % self.buffer_count
                    pieces = _chunk_pieces(spans, span_ends, start, start + width)
                    for _, receive in self._peers:
                        peer_slot = self._slot(receive, lane, width)
                        for ti, slot_off, t_off, part_len in pieces:
                            _copy_from_slot(
                                byte_outputs[ti][receive][t_off:t_off + part_len],
                                peer_slot[slot_off:slot_off + part_len],
                                non_blocking=asynchronous,
                            )

    def _reduce_chunk_fused(
        self,
        tensors: Sequence[torch.Tensor],
        byte_outputs: Sequence[torch.Tensor],
        buffer: torch.Tensor,
        width: int,
        peer_slots: Sequence[_Slot | None],
        pieces: Sequence[tuple[int, int, int, int]],
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None],
        local_sources: Sequence[torch.Tensor] | None = None,
    ) -> None:
        local_bytes = byte_outputs if local_sources is None else local_sources
        staged: list[torch.Tensor | None] = [None] * self.world_size
        lane_idx = 0
        for peer, peer_slot in enumerate(peer_slots):
            if peer_slot is not None:
                stage = buffer[lane_idx * self.capacity:lane_idx * self.capacity + width]
                _copy_from_slot(stage, peer_slot, non_blocking=asynchronous)
                staged[peer] = stage
                lane_idx += 1
        for ti, slot_off, t_off, part_len in pieces:
            dtype = tensors[ti].dtype
            output = byte_outputs[ti][t_off:t_off + part_len].view(dtype)
            local = local_bytes[ti][t_off:t_off + part_len].view(dtype)
            inputs = [
                local if stage is None else stage[slot_off:slot_off + part_len].view(dtype)
                for stage in staged
            ]
            sum_ranks(output, inputs)

    def _reduce_chunk_reference(
        self,
        tensors: Sequence[torch.Tensor],
        byte_outputs: Sequence[torch.Tensor],
        buffer: torch.Tensor,
        width: int,
        peer_slots: Sequence[_Slot | None],
        pieces: Sequence[tuple[int, int, int, int]],
        asynchronous: bool,
        local_sources: Sequence[torch.Tensor] | None = None,
    ) -> None:
        local_bytes = byte_outputs if local_sources is None else local_sources
        incoming_chunk = buffer[:width]
        views: list[tuple[torch.Tensor, torch.Tensor, int, int, torch.dtype, torch.Tensor]] = []
        for ti, slot_off, t_off, part_len in pieces:
            dtype = tensors[ti].dtype
            output = byte_outputs[ti][t_off:t_off + part_len].view(dtype)
            local = local_bytes[ti][t_off:t_off + part_len].view(dtype)
            # REDUCTION_DTYPES are >= 2 bytes/element, so FP32 expansion is
            # <= 2x and keeps all accumulators disjoint inside [capacity, 3 * capacity).
            acc_start = self.capacity + 2 * slot_off
            accumulator = buffer[acc_start:acc_start + output.numel() * 4].view(torch.float32)
            views.append((output, local, slot_off, part_len, dtype, accumulator))
        # All peers have published the original chunk. Stage each peer's chunk
        # once, accumulate in rank order, and cast back once per piece.
        for peer, peer_slot in enumerate(peer_slots):
            if peer_slot is not None:
                _copy_from_slot(incoming_chunk, peer_slot, non_blocking=asynchronous)
            for _, local, slot_off, part_len, dtype, accumulator in views:
                value = local if peer_slot is None else incoming_chunk[slot_off:slot_off + part_len].view(dtype)
                if peer == 0:
                    accumulator.copy_(value)
                else:
                    accumulator.add_(value)
        for output, _, _, _, _, accumulator in views:
            output.copy_(accumulator)

    def _reduce_chunk(
        self,
        tensors: Sequence[torch.Tensor],
        byte_outputs: Sequence[torch.Tensor],
        buffer: torch.Tensor,
        width: int,
        peer_slots: Sequence[_Slot | None],
        pieces: Sequence[tuple[int, int, int, int]],
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None,
        local_sources: Sequence[torch.Tensor] | None = None,
    ) -> None:
        if sum_ranks is not None:
            self._reduce_chunk_fused(
                tensors, byte_outputs, buffer, width, peer_slots, pieces,
                asynchronous, sum_ranks, local_sources=local_sources,
            )
        else:
            self._reduce_chunk_reference(
                tensors, byte_outputs, buffer, width, peer_slots, pieces,
                asynchronous, local_sources=local_sources,
            )

    def _ensure_reduction_buffer(self, device: torch.device) -> torch.Tensor:
        buffer = self._reduction_buffer
        if buffer is None or buffer.device != device:
            # Three capacity-sized lanes hold either up to three incoming peer
            # chunks (fused Triton SUM) or one chunk plus 2x FP32 accumulators.
            with torch.inference_mode(False):
                buffer = self._reduction_buffer = torch.empty(
                    _REDUCTION_LANES * self.capacity, dtype=torch.uint8, device=device,
                )
        return buffer

    def _allreduce_direct(
        self,
        tensors: Sequence[torch.Tensor],
        byte_sources: Sequence[torch.Tensor],
        spans: Sequence[tuple[int, int, int]],
        span_ends: Sequence[int],
        total_bytes: int,
        buffer: torch.Tensor,
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None,
    ) -> None:
        fill = _make_packed_fill(byte_sources, spans, span_ends, asynchronous)
        with closing(self._chunks(fill, total_bytes, self._peers, asynchronous)) as chunks:
            for index, start, width in chunks:
                lane = index % self.buffer_count
                peer_slots: list[_Slot | None] = [
                    None if peer == self.rank else self._slot(peer, lane, width)
                    for peer in range(self.world_size)
                ]
                pieces = _chunk_pieces(spans, span_ends, start, start + width)
                self._reduce_chunk(tensors, byte_sources, buffer, width, peer_slots, pieces, asynchronous, sum_ranks)

    def _reduce_scatter_partitions(
        self,
        outputs: Sequence[torch.Tensor],
        byte_outputs: Sequence[torch.Tensor],
        owner_sources: Sequence[Sequence[torch.Tensor]],
        spans: Sequence[tuple[int, int, int]],
        span_ends: Sequence[int],
        partitions: Sequence[tuple[int, int]],
        buffer: torch.Tensor,
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None,
    ) -> None:
        my_start, my_end = partitions[self.rank]
        max_part = max(end - start for start, end in partitions)
        aligned_max_part = (max_part + 15) // 16 * 16
        peers_count = self.world_size - 1
        sub_bytes = _shared_chunk_bytes(aligned_max_part, _reduce_scatter_sub_cap(self.capacity, self.world_size))
        other_ranks = tuple(peer for peer in range(self.world_size) if peer != self.rank)

        def fill_scatter(slot: _Slot, slot_start: int, width: int) -> None:
            stride = width // peers_count
            part_off = slot_start // peers_count
            for pos, owner in enumerate(other_ranks):
                owner_start, owner_end = partitions[owner]
                lo = owner_start + part_off
                hi = min(owner_end, lo + stride)
                if lo < hi:
                    _copy_packed_to_slot(
                        slot[pos * stride:pos * stride + (hi - lo)],
                        owner_sources[owner], spans, span_ends, lo, hi, asynchronous,
                    )

        with closing(
            self._chunks(
                fill_scatter, peers_count * aligned_max_part, self._peers, asynchronous,
                chunk_bytes=peers_count * sub_bytes,
            ),
        ) as chunks:
            for index, slot_start, width in chunks:
                stride = width // peers_count
                part_off = slot_start // peers_count
                lo = my_start + part_off
                hi = min(my_end, lo + stride)
                if lo >= hi:
                    continue
                pieces = _chunk_pieces(spans, span_ends, lo, hi)
                if not pieces:
                    continue
                lane = index % self.buffer_count
                my_width = hi - lo
                peer_slots: list[_Slot | None] = [None] * self.world_size
                for peer in range(self.world_size):
                    if peer == self.rank:
                        continue
                    slot_off = (self.rank - int(self.rank > peer)) * stride
                    peer_slots[peer] = self._slot(peer, lane, width)[slot_off:slot_off + my_width]
                self._reduce_chunk(
                    outputs, byte_outputs, buffer, my_width, peer_slots, pieces,
                    asynchronous, sum_ranks, owner_sources[self.rank],
                )

    def _allgather_partitions(
        self,
        byte_sources: Sequence[torch.Tensor],
        spans: Sequence[tuple[int, int, int]],
        span_ends: Sequence[int],
        partitions: Sequence[tuple[int, int]],
        asynchronous: bool,
    ) -> None:
        my_start, my_end = partitions[self.rank]
        max_part = max(end - start for start, end in partitions)

        def fill_gather(slot: _Slot, start: int, width: int) -> None:
            lo = my_start + start
            hi = min(my_end, lo + width)
            if lo < hi:
                _copy_packed_to_slot(slot[:hi - lo], byte_sources, spans, span_ends, lo, hi, asynchronous)

        with closing(self._chunks(fill_gather, max_part, self._peers, asynchronous)) as chunks:
            for index, start, width in chunks:
                lane = index % self.buffer_count
                for _, receive in self._peers:
                    peer_start, peer_end = partitions[receive]
                    lo = peer_start + start
                    hi = min(peer_end, lo + width)
                    if lo >= hi:
                        continue
                    peer_slot = self._slot(receive, lane, hi - lo)
                    for ti, slot_off, t_off, part_len in _chunk_pieces(spans, span_ends, lo, hi):
                        _copy_from_slot(
                            byte_sources[ti][t_off:t_off + part_len],
                            peer_slot[slot_off:slot_off + part_len],
                            non_blocking=asynchronous,
                        )

    def _allreduce_reduce_scatter(
        self,
        tensors: Sequence[torch.Tensor],
        byte_sources: Sequence[torch.Tensor],
        spans: Sequence[tuple[int, int, int]],
        span_ends: Sequence[int],
        total_bytes: int,
        buffer: torch.Tensor,
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None,
    ) -> None:
        partitions = _partition_bytes(total_bytes, self.world_size)
        self._reduce_scatter_partitions(
            tensors, byte_sources, [byte_sources] * self.world_size, spans, span_ends,
            partitions, buffer, asynchronous, sum_ranks,
        )
        # Phase 1 synchronized uploaded[(count - 1) % 3] and the trailing peer
        # release handshake, so rank-owned partitions and all lanes are ready.
        self._allgather_partitions(byte_sources, spans, span_ends, partitions, asynchronous)

    def allreduce(self, tensors: Sequence[torch.Tensor]) -> None:
        op = "allreduce" if len(tensors) == 1 else "allreduce_coalesced"
        with self._collective(op, tensors, -1) as asynchronous:
            byte_sources = [_bytes(t) for t in tensors]
            # 16-byte alignment keeps every piece valid for native/FP32 views
            # across mixed-dtype chunks while fitting within 16-aligned slots.
            spans, total_bytes = _pack_spans([t.numel() for t in byte_sources], align=16)
            if self.world_size == 1 or total_bytes == 0:
                return
            buffer = self._ensure_reduction_buffer(tensors[0].device)
            sum_ranks = _select_fused_sum(tensors[0].device, self.world_size)
            span_ends = [start + length for _, start, length in spans]
            method = (
                self._allreduce_reduce_scatter
                if _use_reduce_scatter(self.world_size, total_bytes, self.capacity)
                else self._allreduce_direct
            )
            method(tensors, byte_sources, spans, span_ends, total_bytes, buffer, asynchronous, sum_ranks)

    def _reduce_scatter_serial(
        self,
        outputs: Sequence[torch.Tensor],
        byte_outputs: Sequence[torch.Tensor],
        owner_sources: Sequence[Sequence[torch.Tensor]],
        spans: Sequence[tuple[int, int, int]],
        span_ends: Sequence[int],
        total_bytes: int,
        buffer: torch.Tensor,
        asynchronous: bool,
        sum_ranks: Callable[[torch.Tensor, Sequence[torch.Tensor]], None] | None,
    ) -> None:
        chunk_size = _shared_chunk_bytes(total_bytes, self.capacity)
        count = max(1, (total_bytes + chunk_size - 1) // chunk_size)
        for target in range(self.world_size):
            if self.rank == target:
                for peer in range(self.world_size):
                    if peer != self.rank:
                        prior_sends = self.rank - int(peer < self.rank)
                        if prior_sends:
                            self._control.skip_ready(peer, prior_sends * count)
                recv_peers: list[tuple[int | None, int | None]] = [
                    (None, peer) for peer in range(self.world_size) if peer != self.rank
                ]
                with closing(self._chunks(None, total_bytes, recv_peers, asynchronous)) as chunks:
                    for index, start, width in chunks:
                        lane = index % self.buffer_count
                        peer_slots: list[_Slot | None] = [
                            None if peer == self.rank else self._slot(peer, lane, width)
                            for peer in range(self.world_size)
                        ]
                        pieces = _chunk_pieces(spans, span_ends, start, start + width)
                        self._reduce_chunk(
                            outputs, byte_outputs, buffer, width, peer_slots, pieces,
                            asynchronous, sum_ranks, owner_sources[self.rank],
                        )
            else:
                fill = _make_packed_fill(owner_sources[target], spans, span_ends, asynchronous)
                with closing(self._chunks(fill, total_bytes, [(target, None)], asynchronous)) as chunks:
                    for _ in chunks:
                        pass

    def reduce_scatter(
        self,
        outputs: Sequence[torch.Tensor],
        sources_list: Sequence[Sequence[torch.Tensor]],
    ) -> None:
        op = "reduce_scatter" if len(outputs) == 1 else "reduce_scatter_coalesced"
        with self._collective(op, outputs, -1) as asynchronous:
            byte_outputs = [_bytes(t) for t in outputs]
            owner_sources = [[_bytes(srcs[owner]) for srcs in sources_list] for owner in range(self.world_size)]
            if self.world_size == 1:
                for dst, src in zip(byte_outputs, owner_sources[self.rank], strict=True):
                    self._local_copy(dst, src, asynchronous=asynchronous)
                return
            spans, total_bytes = _pack_spans([t.numel() for t in byte_outputs], align=16)
            if total_bytes == 0:
                return
            buffer = self._ensure_reduction_buffer(outputs[0].device)
            sum_ranks = _select_fused_sum(outputs[0].device, self.world_size)
            span_ends = [start + length for _, start, length in spans]
            if _reduce_scatter_sub_cap(self.capacity, self.world_size) > 0:
                partitions = [(0, total_bytes)] * self.world_size
                self._reduce_scatter_partitions(
                    outputs, byte_outputs, owner_sources, spans, span_ends,
                    partitions, buffer, asynchronous, sum_ranks,
                )
            else:
                self._reduce_scatter_serial(
                    outputs, byte_outputs, owner_sources, spans, span_ends, total_bytes,
                    buffer, asynchronous, sum_ranks,
                )

    def _agree_alltoall_sizes(
        self, outputs: Sequence[torch.Tensor], sources: Sequence[torch.Tensor],
    ) -> list[list[int]]:
        local_sizes = torch.tensor(
            [*[src.nbytes for src in sources], *[out.nbytes for out in outputs]],
            dtype=torch.int64,
        )
        local_bytes = _bytes(local_sizes)
        gathered = [torch.empty_like(local_sizes) for _ in range(self.world_size)]
        gathered[self.rank] = local_sizes
        gathered_bytes = [_bytes(row) for row in gathered]
        fill = _make_slice_fill(local_bytes, asynchronous=False)
        try:
            with closing(self._chunks(fill, local_bytes.numel(), self._peers, False)) as chunks:
                for index, start, width in chunks:
                    lane = index % self.buffer_count
                    for _, receive in self._peers:
                        _copy_from_slot(
                            gathered_bytes[receive][start:start + width],
                            self._slot(receive, lane, width),
                            non_blocking=False,
                        )
        except BaseException:
            self._mark_broken()
            raise
        # Raise split mismatches only after _chunks finishes so control counters
        # stay synchronized and the relay remains usable for later collectives.
        matrix: list[list[int]] = [row.tolist() for row in gathered]
        for src_rank in range(self.world_size):
            for dst_rank in range(self.world_size):
                if matrix[src_rank][dst_rank] != matrix[dst_rank][self.world_size + src_rank]:
                    raise ValueError("piper_relay all-to-all input and output split sizes must match across ranks")
        return matrix

    def _alltoall_packed(
        self,
        byte_outputs: Sequence[torch.Tensor],
        byte_sources: Sequence[torch.Tensor],
        max_pair_bytes: int,
        sub_cap: int,
        asynchronous: bool,
    ) -> None:
        peers_count = self.world_size - 1
        other_ranks = tuple(peer for peer in range(self.world_size) if peer != self.rank)
        sub_bytes = _shared_chunk_bytes(max_pair_bytes, sub_cap)

        def fill_alltoall(slot: _Slot, slot_start: int, width: int) -> None:
            stride = width // peers_count
            part_off = slot_start // peers_count
            for pos, target in enumerate(other_ranks):
                src = byte_sources[target]
                hi = min(src.numel(), part_off + stride)
                if part_off < hi:
                    slot[pos * stride:pos * stride + (hi - part_off)].copy_(
                        src[part_off:hi], non_blocking=asynchronous,
                    )

        with closing(
            self._chunks(
                fill_alltoall, peers_count * max_pair_bytes, self._peers, asynchronous,
                chunk_bytes=peers_count * sub_bytes,
            ),
        ) as chunks:
            for index, slot_start, width in chunks:
                stride = width // peers_count
                part_off = slot_start // peers_count
                lane = index % self.buffer_count
                for _, peer in self._peers:
                    dst = byte_outputs[peer]
                    hi = min(dst.numel(), part_off + stride)
                    if part_off >= hi:
                        continue
                    slot_off = (self.rank - int(self.rank > peer)) * stride
                    _copy_from_slot(
                        dst[part_off:hi],
                        self._slot(peer, lane, width)[slot_off:slot_off + (hi - part_off)],
                        non_blocking=asynchronous,
                    )

    def _alltoall_serial(
        self,
        byte_outputs: Sequence[torch.Tensor],
        byte_sources: Sequence[torch.Tensor],
        matrix: Sequence[Sequence[int]],
        asynchronous: bool,
    ) -> None:
        sent_chunks = [0] * self.world_size
        for target in range(self.world_size):
            active = [peer for peer in range(self.world_size) if peer != target and matrix[peer][target] > 0]
            if not active:
                continue
            target_max = max(matrix[peer][target] for peer in active)
            chunk_size = _shared_chunk_bytes(target_max, self.capacity)
            count = max(1, (target_max + chunk_size - 1) // chunk_size)
            if self.rank == target:
                for peer in active:
                    if sent_chunks[peer]:
                        self._control.skip_ready(peer, sent_chunks[peer])
                recv_peers: list[tuple[int | None, int | None]] = [(None, peer) for peer in active]
                with closing(self._chunks(None, target_max, recv_peers, asynchronous)) as chunks:
                    for index, start, width in chunks:
                        lane = index % self.buffer_count
                        for peer in active:
                            dst = byte_outputs[peer]
                            hi = min(dst.numel(), start + width)
                            if start < hi:
                                _copy_from_slot(
                                    dst[start:hi],
                                    self._slot(peer, lane, width)[:hi - start],
                                    non_blocking=asynchronous,
                                )
            elif self.rank in active:
                src = byte_sources[target]

                def fill_target(
                    slot: _Slot, start: int, width: int, *, source: torch.Tensor = src,
                ) -> None:
                    hi = min(source.numel(), start + width)
                    if start < hi:
                        slot[:hi - start].copy_(source[start:hi], non_blocking=asynchronous)

                with closing(self._chunks(fill_target, target_max, [(target, None)], asynchronous)) as chunks:
                    for _ in chunks:
                        pass
            for peer in active:
                sent_chunks[peer] += count

    def alltoall(
        self, outputs: Sequence[torch.Tensor], sources: Sequence[torch.Tensor],
    ) -> None:
        matrix: list[list[int]] = []

        def validate_sizes() -> None:
            matrix[:] = self._agree_alltoall_sizes(outputs, sources)

        with self._collective(
            "alltoall", outputs, -1, pre_acquire=validate_sizes if self.world_size > 1 else None,
        ) as asynchronous:
            byte_outputs = [_bytes(t) for t in outputs]
            byte_sources = [_bytes(t) for t in sources]
            self._local_copy(byte_outputs[self.rank], byte_sources[self.rank], asynchronous=asynchronous)
            if self.world_size == 1:
                return
            max_pair_bytes = max(
                matrix[src][dst]
                for src in range(self.world_size)
                for dst in range(self.world_size)
                if src != dst
            )
            if max_pair_bytes == 0:
                return
            sub_cap = _reduce_scatter_sub_cap(self.capacity, self.world_size)
            if sub_cap > 0:
                self._alltoall_packed(byte_outputs, byte_sources, max_pair_bytes, sub_cap, asynchronous)
            else:
                self._alltoall_serial(byte_outputs, byte_sources, matrix, asynchronous)

    def barrier(self) -> None:
        self._agree_operation("barrier", (), -1, ipc_mode=0)

    def _mark_broken(self) -> None:
        if not self.broken:
            self.broken = True
            self._control.abort()

    def _agree_operation(
        self, operation: str, tensors: Sequence[torch.Tensor], detail: int, *, ipc_mode: int = 0,
    ) -> None:
        device_flag = int(bool(tensors) and tensors[0].device.type == "cuda")
        op_index = _OPERATIONS.index(operation) + (ipc_mode << 8) + (device_flag << 9)
        if operation == "barrier":
            nbytes = 0
            kind = 0
            meta_detail = -1
        elif operation in ("allgather_coalesced", "allreduce_coalesced", "reduce_scatter_coalesced"):
            nbytes = sum(t.nbytes for t in tensors)
            kind = len(tensors)
            meta_detail = _batch_signature(tensors)
        elif operation == "alltoall":
            nbytes = 0
            kind = COPY_DTYPES.index(tensors[0].dtype)
            meta_detail = detail
        else:
            nbytes = tensors[0].nbytes
            kind = COPY_DTYPES.index(tensors[0].dtype)
            meta_detail = detail
        try:
            self._control.agree(op_index, nbytes, kind, meta_detail, self.timeout)
        except ValueError:
            raise
        except OrphanedCollectiveError:
            self.broken = True
            raise
        except BaseException:
            self._mark_broken()
            raise

    def _active_ipc_for(self, device: torch.device, ipc_mode: int) -> PeerStagingArena | None:
        if not ipc_mode:
            return None
        if not self._ipc_checked:
            self._ensure_ipc(device)
        if self._ipc is not None and device == self._ipc.device:
            return self._ipc
        return None

    def _drain_streams(self, device: torch.device, *, asynchronous: bool, failed: bool) -> None:
        if asynchronous:
            try:
                if self.download is not None and (failed or self._download_dirty):
                    self.download.synchronize()
            finally:
                if self.upload is not None and (failed or self._upload_dirty):
                    self.upload.synchronize()
        if device.type == "cuda" and (failed or not asynchronous):
            # Includes pageable local copies on the current stream and fallback cleanup after an error.
            torch.cuda.current_stream(device).synchronize()

    @contextmanager
    def _collective(
        self, operation: str, tensors: Sequence[torch.Tensor], detail: int,
        *, pre_acquire: Callable[[], None] | None = None,
    ) -> Generator[bool]:
        device = tensors[0].device
        ipc_mode = self._ipc_mode(device)
        # Check rank agreement before any shared-slot writes. This also keeps
        # each collective separate from earlier peer rounds.
        self._agree_operation(operation, tensors, detail, ipc_mode=ipc_mode)
        if pre_acquire is not None:
            try:
                pre_acquire()
            except ValueError:
                raise
            except BaseException:
                self._mark_broken()
                raise
        try:
            ipc = self._active_ipc_for(device, ipc_mode)
            asynchronous = (
                True
                if ipc is not None
                else (self._buffer_pin.ensure_pinned(device) if device.type == "cuda" else False)
            )
            failed = False
            self._download_dirty = False
            self._upload_dirty = False
            self._active_ipc = ipc
            try:
                if asynchronous:
                    self._prepare_streams(device)
                yield asynchronous
            except BaseException:
                failed = True
                # A failed exchange can leave unread ready/free signals. Do
                # not reuse its slots or control state in a later operation.
                self._mark_broken()
                raise
            finally:
                self._active_ipc = None
                # Pin and source/destination storage must stay valid through DMA,
                # even if a peer fails after a ready signal was published.
                self._drain_streams(device, asynchronous=asynchronous, failed=failed)
        except BaseException:
            self._mark_broken()
            raise

    def _local_copy(self, destination: torch.Tensor, source: torch.Tensor, *, asynchronous: bool) -> None:
        # The local contribution never needs a trip through host memory.
        if destination.numel() and destination.data_ptr() != source.data_ptr():
            if asynchronous:
                assert self.upload is not None
                with torch.cuda.stream(self.upload):
                    destination.copy_(source, non_blocking=True)
                self._upload_dirty = True
            else:
                destination.copy_(source)
