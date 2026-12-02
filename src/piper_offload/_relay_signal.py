"""Signaling and rank agreement for same-machine multi-process and local relays.

For multi-process relays on TSO hosts (x86_64/AMD64), ``SharedControl`` replaces
Gloo control traffic with one unpinned control mmap accessed through a
memory-safe ``int64`` memoryview: a global abort word plus cache-line-separated
monotonic counters and double-buffered collective metadata per rank. Waiters spin
briefly, cooperatively yield the CPU for multi-chunk transfers, then fall back to
short bounded sleeps.

For single-process relays (``LocalRelayGroup``), ``ThreadControlHub`` and
``ThreadControl`` implement the same ``RelayControl`` protocol using a
``threading.Condition`` that releases the GIL while waiting and works across all
CPU architectures and operating systems.
"""

from __future__ import annotations

import mmap
import os
import platform
import threading
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Protocol, cast

_WORD_BYTES = 8
_HEADER_WORDS = 8
_RANK_WORDS = 40

_SPIN_SECONDS = 150e-6
_SPIN_BATCH = 64
_YIELD_SECONDS = 4e-3
_YIELD_BATCH = 16
_SLEEP_MIN = 50e-6
_SLEEP_MAX = 500e-6

_SCHED_YIELD: Callable[[], None] | None = getattr(os, "sched_yield", None)


def _yield_cpu() -> None:
    if _SCHED_YIELD is not None:
        _SCHED_YIELD()
    else:
        time.sleep(0)


def shared_control_supported() -> bool:
    """Return whether aligned int64 memoryview loads/stores provide hardware TSO ordering."""
    return platform.machine().lower() in ("x86_64", "amd64")


def control_bytes(world_size: int) -> int:
    """Return page-rounded shared control size with cache-line-isolated rank state."""
    size = (_HEADER_WORDS + world_size * _RANK_WORDS) * _WORD_BYTES
    return max(4096, (size + 4095) // 4096 * 4096)


class RelayControl(Protocol):
    """Protocol for shared-memory and Gloo collective agreement/signaling backends."""

    def agree(self, op: int, nbytes: int, kind: int, detail: int, timeout: timedelta) -> None: ...

    def signal(
        self, peers: Sequence[tuple[int | None, int | None]], tag: int, sequence: int, timeout: timedelta,
    ) -> None: ...

    def skip_ready(self, peer: int, count: int) -> None: ...

    def abort(self) -> None: ...


class SharedControl:
    """Shared-memory metadata agreement and chunk ready/free signaling across ranks.

    The ``memoryview`` retains the underlying ``mmap`` for its lifetime; callers
    drop the ``SharedControl`` instance rather than explicitly closing ``mapping``.
    """

    def __init__(self, mapping: mmap.mmap, rank: int, world_size: int) -> None:
        required = control_bytes(world_size)
        if len(mapping) < required:
            raise ValueError("shared relay control mapping is smaller than required")
        self.rank = rank
        self.world_size = world_size
        self._words = memoryview(mapping).cast("q")
        self._other_ranks = tuple(r for r in range(world_size) if r != rank)
        self._meta_idx = tuple(_HEADER_WORDS + r * _RANK_WORDS for r in range(world_size))
        self._ready_idx = tuple(_HEADER_WORDS + r * _RANK_WORDS + 8 for r in range(world_size))
        self._free_idx = tuple(_HEADER_WORDS + r * _RANK_WORDS + 16 for r in range(world_size))
        self._slot_idx = tuple(
            (_HEADER_WORDS + r * _RANK_WORDS + 24, _HEADER_WORDS + r * _RANK_WORDS + 32)
            for r in range(world_size)
        )
        self._epoch = 0
        self._local_ready = 0
        self._local_free = 0
        self._expected_ready: list[int] = [0] * world_size
        self._expected_free: list[int] = [0] * world_size

    def _poll(self, indices: Sequence[int], pending: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        words = self._words
        if words[0]:
            raise RuntimeError("shared relay aborted by peer")
        remaining = [(peer, target) for peer, target in pending if words[indices[peer]] < target]
        if not remaining and words[0]:
            raise RuntimeError("shared relay aborted by peer")
        return remaining

    def _poll_batch(
        self,
        indices: Sequence[int],
        pending: list[tuple[int, int]],
        rounds: int,
        *,
        yield_cpu: bool = False,
    ) -> list[tuple[int, int]]:
        for _ in range(rounds):
            if yield_cpu:
                _yield_cpu()
            pending = self._poll(indices, pending)
            if not pending:
                return pending
        return pending

    def _wait(self, indices: Sequence[int], targets: Sequence[tuple[int, int]], timeout: timedelta) -> None:
        pending = self._poll(indices, targets)
        if not pending:
            return
        now = time.monotonic()
        deadline = now + max(0.0, timeout.total_seconds())
        spin_until = min(deadline, now + _SPIN_SECONDS)
        yield_until = min(deadline, now + _YIELD_SECONDS)
        sleep_s = _SLEEP_MIN
        while pending:
            if now < spin_until:
                pending = self._poll_batch(indices, pending, _SPIN_BATCH)
            elif now < yield_until:
                pending = self._poll_batch(indices, pending, _YIELD_BATCH, yield_cpu=True)
            else:
                remaining = deadline - now
                pending = self._poll(indices, pending)
                if not pending:
                    return
                if remaining <= 0.0:
                    raise RuntimeError("shared relay timed out waiting for peer")
                time.sleep(min(sleep_s, remaining))
                sleep_s = min(_SLEEP_MAX, sleep_s * 2.0)
            now = time.monotonic()

    def agree(self, op: int, nbytes: int, kind: int, detail: int, timeout: timedelta) -> None:
        """Exchange collective metadata and snapshot every rank's ready/free counters."""
        words = self._words
        self._epoch += 1
        slot_base = self._slot_idx[self.rank][self._epoch & 1]
        words[slot_base] = op
        words[slot_base + 1] = nbytes
        words[slot_base + 2] = kind
        words[slot_base + 3] = detail
        words[slot_base + 4] = self._local_ready
        words[slot_base + 5] = self._local_free
        words[self._meta_idx[self.rank]] = self._epoch

        if self._other_ranks:
            self._wait(self._meta_idx, [(peer, self._epoch) for peer in self._other_ranks], timeout)

        ready_bases = [0] * self.world_size
        free_bases = [0] * self.world_size
        ready_bases[self.rank] = self._local_ready
        free_bases[self.rank] = self._local_free
        expected = (op, nbytes, kind, detail)
        mismatched = False
        for peer in self._other_ranks:
            peer_slot = self._slot_idx[peer][self._epoch & 1]
            if (words[peer_slot], words[peer_slot + 1], words[peer_slot + 2], words[peer_slot + 3]) != expected:
                mismatched = True
            ready_bases[peer] = int(words[peer_slot + 4])
            free_bases[peer] = int(words[peer_slot + 5])
        if mismatched:
            raise ValueError(
                "shared relay collective operation, device, payload bytes and root/dtype must match across ranks",
            )
        self._expected_ready = ready_bases
        self._expected_free = free_bases

    def publish_ready(self) -> None:
        self._local_ready += 1
        self._words[self._ready_idx[self.rank]] = self._local_ready

    def publish_free(self) -> None:
        self._local_free += 1
        self._words[self._free_idx[self.rank]] = self._local_free

    def wait_ready(self, targets: Sequence[tuple[int, int]], timeout: timedelta) -> None:
        if targets:
            self._wait(self._ready_idx, targets, timeout)

    def wait_free(self, targets: Sequence[tuple[int, int]], timeout: timedelta) -> None:
        if targets:
            self._wait(self._free_idx, targets, timeout)

    def signal(
        self, peers: Sequence[tuple[int | None, int | None]], tag: int, sequence: int, timeout: timedelta,
    ) -> None:
        del sequence
        send_ready = any(send is not None for send, _ in peers)
        recv_peers = [receive for _, receive in peers if receive is not None]
        if tag == 0:
            publish, expected, wait = self.publish_ready, self._expected_ready, self.wait_ready
        else:
            publish, expected, wait = self.publish_free, self._expected_free, self.wait_free
        # Publish before waiting so cyclic multi-peer exchanges never deadlock.
        if send_ready:
            publish()
        if recv_peers:
            targets: list[tuple[int, int]] = []
            for peer in recv_peers:
                target = expected[peer] + 1
                expected[peer] = target
                targets.append((peer, target))
            wait(targets, timeout)

    def skip_ready(self, peer: int, count: int) -> None:
        self._expected_ready[peer] += count

    def abort(self) -> None:
        """Signal failure across the shared control region so waiting peers exit quickly."""
        self._words[0] = 1


class OrphanedCollectiveError(RuntimeError):
    """Raised when ``LocalRelayGroup.close()`` cancels an orphaned future agreement epoch."""


class ThreadControlHub:
    """In-process ``Condition``-based metadata agreement and signaling hub across local ranks.

    Releases the GIL while waiting and works identically on every CPU architecture
    and operating system without busy-spinning or Gloo.
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._cond = threading.Condition()
        self._aborted = False
        self._abort_agree_from: int | None = None
        self._abort_exchange_from: int | None = None
        self._epochs: list[int] = [0] * world_size
        self._meta: list[list[tuple[tuple[int, int, int, int], int, int] | None]] = [
            [None] * world_size,
            [None] * world_size,
        ]
        self._ready: list[int] = [0] * world_size
        self._free: list[int] = [0] * world_size
        self._exchange_epochs: list[int] = [0] * world_size
        self._exchange_slots: list[list[object]] = [
            [None] * world_size,
            [None] * world_size,
        ]
        self._exchange_readers: list[int] = [0, 0]

    @property
    def aborted(self) -> bool:
        return self._aborted

    def clear_exchange_slots(self) -> None:
        with self._cond:
            self._exchange_slots[0] = [None] * self.world_size
            self._exchange_slots[1] = [None] * self.world_size
            self._exchange_readers[0] = 0
            self._exchange_readers[1] = 0

    def abort_orphaned(self, active_ranks: Sequence[bool]) -> None:
        """Cancel future agreement/exchange epochs missing an inactive rank during close().

        Leaves earlier already-agreed epochs free to complete their ``signal()``
        transfers without partial-output corruption.
        """
        with self._cond:
            changed = False
            inactive_epochs = [self._epochs[r] for r in range(self.world_size) if not active_ranks[r]]
            if inactive_epochs:
                min_missing = min(inactive_epochs) + 1
                if max(self._epochs) >= min_missing and (
                    self._abort_agree_from is None or min_missing < self._abort_agree_from
                ):
                    self._abort_agree_from = min_missing
                    changed = True
            inactive_ex = [self._exchange_epochs[r] for r in range(self.world_size) if not active_ranks[r]]
            if inactive_ex:
                min_missing_ex = min(inactive_ex) + 1
                if max(self._exchange_epochs) >= min_missing_ex and (
                    self._abort_exchange_from is None or min_missing_ex < self._abort_exchange_from
                ):
                    self._abort_exchange_from = min_missing_ex
                    changed = True
            if changed:
                self._cond.notify_all()

    def abort(self) -> None:
        with self._cond:
            if not self._aborted:
                self._aborted = True
            self._exchange_slots[0] = [None] * self.world_size
            self._exchange_slots[1] = [None] * self.world_size
            self._exchange_readers[0] = 0
            self._exchange_readers[1] = 0
            self._cond.notify_all()

    def _wait_locked(
        self,
        predicate: Callable[[], bool],
        timeout: timedelta,
        *,
        orphan_check: Callable[[], bool] | None = None,
    ) -> None:
        if self._aborted:
            raise RuntimeError("shared relay aborted by peer")
        if orphan_check is not None and orphan_check():
            raise OrphanedCollectiveError("local relay closed before all ranks reached collective")
        if predicate():
            return
        deadline = time.monotonic() + max(0.0, timeout.total_seconds())
        while not predicate():
            if self._aborted:
                raise RuntimeError("shared relay aborted by peer")
            if orphan_check is not None and orphan_check():
                raise OrphanedCollectiveError("local relay closed before all ranks reached collective")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError("shared relay timed out waiting for peer")
            self._cond.wait(timeout=remaining)
        if self._aborted:
            raise RuntimeError("shared relay aborted by peer")

    def exchange[T](self, rank: int, value: T, timeout: timedelta) -> list[T]:
        """Exchange one arbitrary Python object per rank in lockstep and clear slots once read."""
        with self._cond:
            if self._aborted:
                raise RuntimeError("shared relay aborted by peer")
            epoch = self._exchange_epochs[rank] + 1
            if self._abort_exchange_from is not None and epoch >= self._abort_exchange_from:
                raise OrphanedCollectiveError("local relay closed before all ranks reached exchange")
            slot = epoch & 1
            self._exchange_slots[slot][rank] = value
            self._exchange_epochs[rank] = epoch
            self._cond.notify_all()
            self._wait_locked(
                lambda: all(peer_epoch >= epoch for peer_epoch in self._exchange_epochs),
                timeout,
                orphan_check=lambda: (
                    self._abort_exchange_from is not None and epoch >= self._abort_exchange_from
                ),
            )
            snapshot = cast(list[T], list(self._exchange_slots[slot]))
            self._exchange_readers[slot] += 1
            if self._exchange_readers[slot] == self.world_size:
                self._exchange_slots[slot] = [None] * self.world_size
                self._exchange_readers[slot] = 0
            return snapshot


class ThreadControl:
    """Per-rank :class:`RelayControl` backed by a shared :class:`ThreadControlHub`."""

    def __init__(self, hub: ThreadControlHub, rank: int) -> None:
        self._hub = hub
        self.rank = rank
        self.world_size = hub.world_size
        self._other_ranks = tuple(r for r in range(self.world_size) if r != rank)
        self._epoch = 0
        self._local_ready = 0
        self._local_free = 0
        self._expected_ready: list[int] = [0] * self.world_size
        self._expected_free: list[int] = [0] * self.world_size

    @property
    def aborted(self) -> bool:
        return self._hub.aborted

    def agree(self, op: int, nbytes: int, kind: int, detail: int, timeout: timedelta) -> None:
        hub = self._hub
        expected = (op, nbytes, kind, detail)
        with hub._cond:
            if hub._aborted:
                raise RuntimeError("shared relay aborted by peer")
            self._epoch += 1
            epoch = self._epoch
            if hub._abort_agree_from is not None and epoch >= hub._abort_agree_from:
                raise OrphanedCollectiveError("local relay closed before all ranks reached collective")
            slot = epoch & 1
            hub._meta[slot][self.rank] = (expected, self._local_ready, self._local_free)
            hub._epochs[self.rank] = epoch
            hub._cond.notify_all()
            if self._other_ranks:
                hub._wait_locked(
                    lambda: all(hub._epochs[peer] >= epoch for peer in self._other_ranks),
                    timeout,
                    orphan_check=lambda: (
                        hub._abort_agree_from is not None and epoch >= hub._abort_agree_from
                    ),
                )
            ready_bases = [0] * self.world_size
            free_bases = [0] * self.world_size
            ready_bases[self.rank] = self._local_ready
            free_bases[self.rank] = self._local_free
            mismatched = False
            for peer in self._other_ranks:
                entry = hub._meta[slot][peer]
                assert entry is not None
                peer_expected, peer_ready, peer_free = entry
                if peer_expected != expected:
                    mismatched = True
                ready_bases[peer] = peer_ready
                free_bases[peer] = peer_free
        if mismatched:
            raise ValueError(
                "shared relay collective operation, device, payload bytes and root/dtype must match across ranks",
            )
        self._expected_ready = ready_bases
        self._expected_free = free_bases

    def signal(
        self, peers: Sequence[tuple[int | None, int | None]], tag: int, sequence: int, timeout: timedelta,
    ) -> None:
        del sequence
        hub = self._hub
        send_ready = any(send is not None for send, _ in peers)
        recv_peers = [receive for _, receive in peers if receive is not None]
        with hub._cond:
            if hub._aborted:
                raise RuntimeError("shared relay aborted by peer")
            if tag == 0:
                counters = hub._ready
                expected = self._expected_ready
                if send_ready:
                    self._local_ready += 1
                    counters[self.rank] = self._local_ready
                    hub._cond.notify_all()
            else:
                counters = hub._free
                expected = self._expected_free
                if send_ready:
                    self._local_free += 1
                    counters[self.rank] = self._local_free
                    hub._cond.notify_all()
            if recv_peers:
                targets: list[tuple[int, int]] = []
                for peer in recv_peers:
                    target = expected[peer] + 1
                    expected[peer] = target
                    targets.append((peer, target))
                hub._wait_locked(
                    lambda: all(counters[peer] >= target for peer, target in targets),
                    timeout,
                )

    def skip_ready(self, peer: int, count: int) -> None:
        self._expected_ready[peer] += count

    def abort(self) -> None:
        self._hub.abort()
