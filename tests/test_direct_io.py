"""Tests for Layer 1 Direct I/O _FileSlice reader (`_direct_io.py`)."""

from __future__ import annotations

import contextlib
import errno
import mmap
import os
import random
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from tests.test_checkpoint import _write as _write_safetensors

import piper_offload._direct_io as direct_io_mod
from piper_offload import LazyStateDict, FileBackedTensor
from piper_offload._bounce_ring import PinnedBounceRing
from piper_offload._direct_io import (
    DEFAULT_MAX_IDLE_HANDLES,
    DEFAULT_SECTOR_SIZE,
    AlignedSpan,
    DirectFileReader,
    DirectReadRequest,
    _Overlapped,
    _Win32IO,
    _WinDirectHandle,
    align_span,
    read_file_slice,
)
from piper_offload._host_memory import allocate_aligned_region
from piper_offload.file_tensor import FileRef, _FileSlice

_WORKSPACE_TMP_ROOT = Path(__file__).resolve().parent.parent / ".pytest_cache"


def _page_align(size: int) -> int:
    return ((max(size, mmap.PAGESIZE) + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE


def _can_probe_o_direct(directory: Path) -> bool:
    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct or not hasattr(os, "preadv"):
        return False
    probe = directory / ".o_direct_probe.bin"
    try:
        probe.write_bytes(b"x" * 4096)
        fd = os.open(probe, os.O_RDONLY | o_direct)
    except OSError:
        return False
    try:
        buf = allocate_aligned_region(_page_align(4096))
        try:
            with memoryview(buf) as mv:
                os.preadv(fd, [mv], 0)
        finally:
            buf.close()
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
        probe.unlink(missing_ok=True)


@contextmanager
def _direct_capable_dir() -> Iterator[tuple[Path, bool]]:
    _WORKSPACE_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_WORKSPACE_TMP_ROOT, prefix="dio-") as tmp:
        path = Path(tmp)
        yield path, _can_probe_o_direct(path)


class TestAlignSpan:
    def test_zero_length_returns_zero_span(self) -> None:
        assert align_span(12345, 0) == AlignedSpan(0, 0, 0, 0)
        assert align_span(0, 0, sector_size=8192).aligned_end == 0

    def test_aligned_and_unaligned_bounds(self) -> None:
        assert align_span(4096, 8192) == AlignedSpan(4096, 8192, 0, 8192)
        assert align_span(4100, 100) == AlignedSpan(4096, 4096, 4, 100)
        span = align_span(4095, 200)
        assert span == AlignedSpan(0, 8192, 4095, 200)
        assert span.aligned_end == 8192

    def test_custom_power_of_two_sector_sizes(self) -> None:
        assert align_span(520, 100, sector_size=512) == AlignedSpan(512, 512, 8, 100)
        assert align_span(100, 8192, sector_size=8192) == AlignedSpan(0, 16384, 100, 8192)

    @pytest.mark.parametrize(
        ("offset", "length", "sector_size"),
        [
            (-1, 16, 4096),
            (0, -1, 4096),
            (0, 16, 0),
            (0, 16, -4096),
            (0, 16, 6000),
            (0, 16, True),  # type: ignore[arg-type]
        ],
    )
    def test_rejects_invalid_arguments(self, offset: int, length: int, sector_size: int) -> None:
        with pytest.raises(ValueError, match="non-negative|positive|power of two"):
            align_span(offset, length, sector_size=sector_size)


class TestDirectFileReaderPosix:
    def test_reads_unaligned_and_eof_tail_and_safetensors_slices(self) -> None:
        with _direct_capable_dir() as (work_dir, o_direct_supported):
            raw_path = work_dir / "payload.bin"
            rng = random.Random(42)
            raw_bytes = rng.randbytes(4096 * 5 + 313)
            raw_path.write_bytes(raw_bytes)
            raw_ref = _ref_for_path(raw_path)

            with DirectFileReader() as reader:
                if o_direct_supported:
                    assert reader.is_direct(raw_ref)
                assert reader.sector_size(raw_ref) == DEFAULT_SECTOR_SIZE

                # Unaligned slice straddling sector boundaries.
                fs_mid = _FileSlice(raw_ref, offset=4090, length=500)
                span_mid = align_span(fs_mid.offset, fs_mid.length)
                reg_mid = allocate_aligned_region(_page_align(span_mid.aligned_length))
                try:
                    with memoryview(reg_mid) as mv_mid:
                        reader.read_into([DirectReadRequest(fs_mid, mv_mid, head_pad=span_mid.head_pad)])
                        assert bytes(mv_mid[span_mid.head_pad : span_mid.head_pad + fs_mid.length]) == (
                            raw_bytes[4090 : 4090 + 500]
                        )
                finally:
                    reg_mid.close()

                # Tail slice ending at an unaligned EOF.
                tail_off = 4096 * 4 + 17
                tail_len = len(raw_bytes) - tail_off
                fs_tail = _FileSlice(raw_ref, offset=tail_off, length=tail_len)
                span_tail = align_span(fs_tail.offset, fs_tail.length)
                reg_tail = allocate_aligned_region(_page_align(span_tail.aligned_length))
                try:
                    with memoryview(reg_tail) as mv_tail:
                        reader.read_into([DirectReadRequest(fs_tail, mv_tail, head_pad=span_tail.head_pad)])
                        assert bytes(mv_tail[span_tail.head_pad : span_tail.head_pad + tail_len]) == (
                            raw_bytes[tail_off:]
                        )
                finally:
                    reg_tail.close()

            # Verify end-to-end with LazyStateDict safetensors slices.
            st_path = work_dir / "weights.safetensors"
            t0 = torch.randn(31, 47, dtype=torch.bfloat16)
            t1 = torch.randint(0, 255, (19, 13), dtype=torch.uint8)
            _write_safetensors(st_path, {"a": t0, "b": t1})
            state_dict = LazyStateDict.open(st_path)
            a_ft, b_ft = state_dict["a"], state_dict["b"]
            assert isinstance(a_ft, FileBackedTensor) and isinstance(b_ft, FileBackedTensor)
            fs_a = a_ft._span()
            fs_b = b_ft._span()

            out_a = bytearray(fs_a.length)
            out_b = bytearray(fs_b.length)
            with DirectFileReader() as reader:
                with memoryview(out_a) as mv_a, memoryview(out_b) as mv_b:
                    reader.read_into(
                        [
                            DirectReadRequest(fs_a, mv_a, aligned_target=False),
                            DirectReadRequest(fs_b, mv_b, aligned_target=False),
                        ]
                    )
            assert torch.equal(torch.frombuffer(out_a, dtype=torch.bfloat16).reshape(t0.shape), t0)
            assert torch.equal(torch.frombuffer(out_b, dtype=torch.uint8).reshape(t1.shape), t1)

    def test_coalesces_nearby_small_requests_and_splits_large_reads(self, tmp_path: Path, monkeypatch) -> None:
        path = tmp_path / "coalesce.bin"
        payload = random.Random(7).randbytes(256 * 1024 + 500)
        path.write_bytes(payload)
        ref = _ref_for_path(path)

        orig_preadv = getattr(os, "preadv", None)
        if orig_preadv is None:
            pytest.skip("os.preadv unavailable on this platform")
        calls: list[tuple[int, int]] = []

        def tracked_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            calls.append((offset, sum(len(b) for b in buffers)))
            return orig_preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", tracked_preadv)

        with DirectFileReader(
            direct_io=False,
            chunk_bytes=32 * 1024,
            coalesce_gap=16 * 1024,
            coalesce_max_bytes=128 * 1024,
            coalesce_threshold=64 * 1024,
            max_workers=2,
        ) as reader:
            # 4 tiny nearby spans should coalesce into a single preadv call.
            out0 = bytearray(300)
            out1 = bytearray(400)
            out2 = bytearray(500)
            out3 = bytearray(200)
            reqs = [
                DirectReadRequest(_FileSlice(ref, 100, 300), memoryview(out0), aligned_target=False),
                DirectReadRequest(_FileSlice(ref, 12000, 400), memoryview(out1), aligned_target=False),
                DirectReadRequest(_FileSlice(ref, 25000, 500), memoryview(out2), aligned_target=False),
                DirectReadRequest(_FileSlice(ref, 35000, 200), memoryview(out3), aligned_target=False),
            ]
            reader.read_into(reqs)
            for req in reqs:
                req.destination.release()

            assert len(calls) == 1
            assert bytes(out0) == payload[100:400]
            assert bytes(out1) == payload[12000:12400]
            assert bytes(out2) == payload[25000:25500]
            assert bytes(out3) == payload[35000:35200]

            # Large aligned request (> coalesce_threshold) splits along chunk_bytes across workers.
            calls.clear()
            large_off = 4096 * 2 + 123
            large_len = 96 * 1024
            span = align_span(large_off, large_len)
            large_reg = allocate_aligned_region(_page_align(span.aligned_length))
            try:
                with memoryview(large_reg) as large_mv:
                    req = DirectReadRequest(_FileSlice(ref, large_off, large_len), large_mv, head_pad=span.head_pad)
                    reader.read_into([req])
                    assert bytes(large_mv[span.head_pad : span.head_pad + large_len]) == (
                        payload[large_off : large_off + large_len]
                    )
            finally:
                large_reg.close()
            assert len(calls) >= 3

            # Large unaligned request (> coalesce_max_bytes) chunks through thread-local scratch.
            unaligned_buf = bytearray(large_len)
            with memoryview(unaligned_buf) as umv:
                reader.read_into([DirectReadRequest(_FileSlice(ref, large_off, large_len), umv, aligned_target=False)])
            assert bytes(unaligned_buf) == payload[large_off : large_off + large_len]

    def test_unaligned_short_read_downgrades_to_buffered(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not hasattr(os, "preadv"):
            pytest.skip("POSIX os.preadv required")
        path = tmp_path / "short_direct.bin"
        data = b"piper-short-read-" * 800
        path.write_bytes(data)
        ref = _ref_for_path(path)

        orig_preadv = os.preadv
        orig_open = os.open
        orig_close = os.close
        direct_fds: set[int] = set()

        def fake_open(p: object, flags: int, *args: object) -> int:
            if flags & 0x4000:
                fd = orig_open(p, flags & ~0x4000, *args)  # type: ignore[arg-type]
                direct_fds.add(fd)
                return fd
            return orig_open(p, flags, *args)  # type: ignore[arg-type]

        def fake_close(fd: int) -> None:
            direct_fds.discard(fd)
            orig_close(fd)

        def short_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            if fd in direct_fds:
                view = buffers[0]
                chunk = min(137, len(view))
                view[:chunk] = b"\x00" * chunk
                return chunk
            return orig_preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "open", fake_open)
        monkeypatch.setattr(os, "close", fake_close)
        monkeypatch.setattr(os, "O_DIRECT", 0x4000, raising=False)
        monkeypatch.setattr(direct_io_mod, "_O_DIRECT", 0x4000)
        monkeypatch.setattr(os, "preadv", short_preadv)

        out = bytearray(8192)
        with DirectFileReader() as reader:
            assert reader.is_direct(ref)
            with memoryview(out) as mv:
                reader.read_into([DirectReadRequest(_FileSlice(ref, 0, 8192), mv, aligned_target=False)])
            assert not reader.is_direct(ref)
            assert bytes(out) == data[:8192]

    def test_empty_and_truncated_file_and_validation_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "short.bin"
        path.write_bytes(b"abcd" * 200)
        ref = _ref_for_path(path)

        empty_buf = bytearray(0)
        with memoryview(empty_buf) as empty_mv:
            read_file_slice(_FileSlice(ref, 0, 0), empty_mv, aligned_target=False, direct_io=False)

        readonly_mv = memoryview(b"0" * 16)
        with pytest.raises(ValueError, match="writable"):
            read_file_slice(_FileSlice(ref, 0, 16), readonly_mv, aligned_target=False, direct_io=False)

        strided = memoryview(bytearray(32))[::2]
        with pytest.raises(ValueError, match="C-contiguous"):
            read_file_slice(_FileSlice(ref, 0, 16), strided, aligned_target=False, direct_io=False)

        unaligned = bytearray(8192)
        with memoryview(unaligned) as un_mv:
            with pytest.raises(ValueError, match="head_pad"):
                read_file_slice(_FileSlice(ref, 5, 16), un_mv, head_pad=0, aligned_target=True, direct_io=False)
            with pytest.raises(ValueError, match="length"):
                read_file_slice(
                    _FileSlice(ref, 0, 400), un_mv[:256], head_pad=0, aligned_target=True, direct_io=False
                )
            unaligned_slice = mmap.mmap(-1, 8192)
            try:
                with memoryview(unaligned_slice)[1:4097] as off1_mv, pytest.raises(ValueError, match="aligned"):
                    read_file_slice(_FileSlice(ref, 0, 100), off1_mv, head_pad=0, aligned_target=True, direct_io=False)
            finally:
                unaligned_slice.close()

        path.write_bytes(b"abcd" * 50)
        monkeypatch.setattr(FileRef, "verify_fd", lambda self, fd: None)
        too_short = bytearray(600)
        with memoryview(too_short) as short_mv, pytest.raises(OSError, match="checkpoint ended"):
            read_file_slice(_FileSlice(ref, 0, 600), short_mv, aligned_target=False, direct_io=False)

    def test_read_aligned_validation_and_closed_reader_rejections(self, tmp_path: Path) -> None:
        path = tmp_path / "val.bin"
        path.write_bytes(b"v" * 8192)
        ref = _ref_for_path(path)
        with DirectFileReader(direct_io=False) as reader:
            reg = allocate_aligned_region(_page_align(8192))
            try:
                with memoryview(reg) as mv:
                    with pytest.raises(ValueError, match="aligned_offset"):
                        reader.read_aligned(ref, -4096, 4096, 100, mv)
                    with pytest.raises(ValueError, match="aligned"):
                        reader.read_aligned(ref, 1, 4096, 100, mv)
                    with pytest.raises(ValueError, match="aligned"):
                        reader.read_aligned(ref, 0, 100, 100, mv)
                    with pytest.raises(ValueError, match="exceeds"):
                        reader.read_aligned(ref, 0, 4096, 5000, mv)
                    with pytest.raises(ValueError, match="C-contiguous"):
                        reader.read_aligned(ref, 0, 4096, 100, mv[::2])
                    with pytest.raises(ValueError, match="aligned"):
                        reader.read_aligned(ref, 0, 4096, 100, mv[1:4097])
                with pytest.raises(ValueError, match="writable"):
                    reader.read_aligned(ref, 0, 4096, 100, memoryview(b"x" * 4096))
            finally:
                reg.close()

        with pytest.raises(RuntimeError, match="closed"):
            reader.read_into([])
        with pytest.raises(RuntimeError, match="closed"):
            reader.read_aligned(ref, 0, 0, 0, memoryview(bytearray(0)))
        with pytest.raises(RuntimeError, match="closed"):
            reader.is_direct(ref)
        with pytest.raises(RuntimeError, match="closed"):
            reader.sector_size(ref)

    def test_unaligned_truncated_eof_preserves_direct_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not hasattr(os, "preadv"):
            pytest.skip("POSIX os.preadv required")
        path = tmp_path / "trunc5000.bin"
        data = b"T" * 5000
        path.write_bytes(data)
        ref = _ref_for_path(path)

        orig_open = os.open

        def fake_open(p: object, flags: int, *args: object) -> int:
            return orig_open(p, flags & ~0x4000, *args)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "open", fake_open)
        monkeypatch.setattr(os, "O_DIRECT", 0x4000, raising=False)
        monkeypatch.setattr(direct_io_mod, "_O_DIRECT", 0x4000)

        reg = allocate_aligned_region(_page_align(8192))
        try:
            with DirectFileReader() as reader, memoryview(reg) as mv:
                assert reader.is_direct(ref)
                with pytest.raises(OSError, match="checkpoint ended at byte 5000"):
                    reader.read_aligned(ref, 0, 8192, 6000, mv)
                assert reader.is_direct(ref)
        finally:
            reg.close()

    def test_overlapping_duplicate_and_2d_float32_views(self, tmp_path: Path) -> None:
        path = tmp_path / "overlap.bin"
        payload = random.Random(55).randbytes(16384)
        path.write_bytes(payload)
        ref = _ref_for_path(path)
        out_f32 = bytearray(64)
        dup_a, dup_b = bytearray(400), bytearray(400)
        with DirectFileReader(direct_io=False, coalesce_threshold=8192, coalesce_max_bytes=16384) as reader:
            with memoryview(out_f32).cast("f", shape=(4, 4)) as mv_2d, memoryview(dup_a) as ma, memoryview(dup_b) as mb:
                reader.read_into(
                    [
                        DirectReadRequest(_FileSlice(ref, 100, 64), mv_2d, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, 120, 400), ma, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, 120, 400), mb, aligned_target=False),
                    ]
                )
            assert bytes(out_f32) == payload[100:164]
            assert bytes(dup_a) == bytes(dup_b) == payload[120:520]
            assert reader.idle_handle_count == 1

    def test_concurrent_close_drains_inflight_and_keyboard_interrupt_cleans_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not hasattr(os, "preadv"):
            pytest.skip("POSIX os.preadv required")
        path = tmp_path / "drain.bin"
        data = b"D" * 16384
        path.write_bytes(data)
        ref = _ref_for_path(path)

        entered = threading.Event()
        release_read = threading.Event()
        orig_preadv = os.preadv

        def slow_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            entered.set()
            assert release_read.wait(timeout=3.0)
            return orig_preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", slow_preadv)
        out = bytearray(4096)
        reader = DirectFileReader(direct_io=False)
        close_done = threading.Event()
        with memoryview(out) as mv:
            req = DirectReadRequest(_FileSlice(ref, 0, 4096), mv, aligned_target=False)
            t_read = threading.Thread(target=lambda: reader.read_into([req]))
            t_read.start()
            assert entered.wait(timeout=3.0)
            t_close = threading.Thread(target=lambda: (reader.close(), close_done.set()))
            t_close.start()
            assert not close_done.wait(timeout=0.05)
            release_read.set()
            t_read.join(timeout=3.0)
            t_close.join(timeout=3.0)
            assert close_done.is_set()
            assert bytes(out) == data[:4096]

        monkeypatch.setattr(os, "preadv", orig_preadv)
        call_num = 0
        orig_submit = ThreadPoolExecutor.submit

        def failing_submit(self_pool, fn, /, *args, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 2:
                raise KeyboardInterrupt("simulated submit cancel")
            return orig_submit(self_pool, fn, *args, **kwargs)

        monkeypatch.setattr(ThreadPoolExecutor, "submit", failing_submit)
        with DirectFileReader(
            direct_io=False, coalesce_threshold=0, coalesce_max_bytes=4096, max_workers=2
        ) as k_reader:
            b0, b1 = bytearray(4096), bytearray(4096)
            with memoryview(b0) as mv0, memoryview(b1) as mv1, pytest.raises(KeyboardInterrupt):
                k_reader.read_into(
                    [
                        DirectReadRequest(_FileSlice(ref, 0, 4096), mv0, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, 8192, 4096), mv1, aligned_target=False),
                    ]
                )


class TestDirectFileReaderWindowsEmulation:
    @staticmethod
    def _make_fake_win32(
        file_bytes: bytes,
    ) -> tuple[_Win32IO, dict[int, int], list[int], list[tuple[int, int, int]], list[int | None], list[bool]]:
        lock = threading.Lock()
        next_handle = 100
        opened_threads: dict[int, int] = {}
        closed_handles: list[int] = []
        recorded_reads: list[tuple[int, int, int]] = []
        fail_read_error: list[int | None] = [None]
        fail_open = [False]

        def open_direct(_path: str) -> int:
            if fail_open[0]:
                raise OSError(errno.EIO, "denied", None, 5)
            nonlocal next_handle
            with lock:
                h = next_handle
                next_handle += 1
                opened_threads[h] = threading.get_ident()
                return h

        def read_at(handle: int, target: memoryview, offset: int) -> int:
            assert (offset % 8192) == 0
            assert (len(target) % 8192) == 0
            if fail_read_error[0] is not None:
                err = OSError(errno.EINVAL, "bad param")
                err.winerror = fail_read_error[0]  # type: ignore[attr-defined]
                raise err
            with lock:
                recorded_reads.append((handle, offset, len(target)))
            real_off = offset % len(file_bytes)
            avail = min(len(target), len(file_bytes) - real_off)
            if avail <= 0:
                return 0
            target[:avail] = file_bytes[real_off : real_off + avail]
            return avail

        def close_handle(handle: int) -> None:
            with lock:
                closed_handles.append(handle)

        def open_direct_ref(ref: FileRef) -> _WinDirectHandle | None:
            try:
                raw_handle = open_direct(str(ref.path))
            except OSError:
                return None
            try:
                with open(ref.path, "rb", buffering=0) as probe:
                    ref.verify_fd(probe.fileno())
            except BaseException:
                close_handle(raw_handle)
                raise
            return _WinDirectHandle(handle=raw_handle, fd=None)

        win32 = _Win32IO(
            read_at=read_at,
            close_handle=close_handle,
            sector_size=lambda _p: 8192,
            open_direct_ref=open_direct_ref,
        )
        return win32, opened_threads, closed_handles, recorded_reads, fail_read_error, fail_open

    def test_overlapped_64bit_split_high_and_low_offsets(self) -> None:
        offset = (5 << 32) + 0x12345000
        ov = _Overlapped(
            Internal=0,
            InternalHigh=0,
            Offset=offset & 0xFFFFFFFF,
            OffsetHigh=(offset >> 32) & 0xFFFFFFFF,
            hEvent=None,
        )
        assert ov.Offset == 0x12345000
        assert ov.OffsetHigh == 5

    def test_windows_no_buffering_large_offsets_and_custom_sector_size(self, tmp_path: Path) -> None:
        backing_path = tmp_path / "win_test.bin"
        file_bytes = random.Random(99).randbytes(65536)
        backing_path.write_bytes(file_bytes)
        ref = _ref_for_path(backing_path)
        win32, opened_threads, closed_handles, recorded_reads, _, _ = self._make_fake_win32(file_bytes)

        high_offset = (1 << 33) + 123
        region = allocate_aligned_region(_page_align(32768))
        try:
            with DirectFileReader(win32_io=win32, chunk_bytes=16384, max_workers=2) as reader:
                assert reader.is_direct(ref)
                assert reader.sector_size(ref) == 8192
                span = align_span(high_offset, 10000, sector_size=8192)
                assert span.aligned_length == 16384
                with memoryview(region) as raw_mv:
                    pad = (-direct_io_mod._buffer_pointer(raw_mv)) % 8192
                    with raw_mv[pad : pad + 16384] as mv:
                        n = reader.read_aligned(
                            ref, span.aligned_offset, span.aligned_length, span.head_pad + 10000, mv
                        )
                        assert n >= span.head_pad + 10000
                        start_in_file = high_offset % len(file_bytes)
                        assert bytes(mv[span.head_pad : span.head_pad + 10000]) == (
                            file_bytes[start_in_file : start_in_file + 10000]
                        )

                    b0 = bytearray(400)
                    b1 = bytearray(400)
                    with memoryview(b0) as mv_b0, memoryview(b1) as mv_b1:
                        reader.read_into(
                            [
                                DirectReadRequest(_FileSlice(ref, 10, 400), mv_b0, aligned_target=False),
                                DirectReadRequest(_FileSlice(ref, 50000, 400), mv_b1, aligned_target=False),
                            ]
                        )
                assert bytes(b0) == file_bytes[10:410]
                assert bytes(b1) == file_bytes[50000:50400]
                assert any(off >= (1 << 33) for _, off, _ in recorded_reads)
            assert sorted(closed_handles) == sorted(opened_threads.keys())
        finally:
            region.close()

    def test_windows_no_buffering_read_and_open_fallbacks(self, tmp_path: Path) -> None:
        backing_path = tmp_path / "win_fallback.bin"
        file_bytes = random.Random(101).randbytes(65536)
        backing_path.write_bytes(file_bytes)
        ref = _ref_for_path(backing_path)
        win32, _, closed_handles, _, fail_read_error, fail_open = self._make_fake_win32(file_bytes)

        fail_read_error[0] = 87
        out_fb = bytearray(1200)
        with DirectFileReader(win32_io=win32) as reader_fb:
            assert reader_fb.is_direct(ref)
            with memoryview(out_fb) as mv_fb:
                reader_fb.read_into([DirectReadRequest(_FileSlice(ref, 50, 1200), mv_fb, aligned_target=False)])
            assert not reader_fb.is_direct(ref)
            assert bytes(out_fb) == file_bytes[50:1250]
        assert closed_handles

        fail_read_error[0] = None
        fail_open[0] = True
        out_open_fb = bytearray(1200)
        with DirectFileReader(win32_io=win32) as reader_open_fb:
            assert not reader_open_fb.is_direct(ref)
            with memoryview(out_open_fb) as mv_open_fb:
                reader_open_fb.read_into(
                    [DirectReadRequest(_FileSlice(ref, 50, 1200), mv_open_fb, aligned_target=False)]
                )
            assert bytes(out_open_fb) == file_bytes[50:1250]

    def test_windows_ephemeral_thread_pooling_and_downgrade(self, tmp_path: Path) -> None:
        backing_path = tmp_path / "win_pool.bin"
        original = random.Random(202).randbytes(24576)
        backing_path.write_bytes(original)
        ref = _ref_for_path(backing_path)
        win32, opened_threads, closed_handles, _, fail_read_error, _ = self._make_fake_win32(original)

        # Sequential ephemeral threads reuse one LRU handle and never double-close on downgrade (err=1).
        with DirectFileReader(win32_io=win32, max_workers=2) as reader_pool:
            for _ in range(4):
                out_ephem = bytearray(1024)

                def step(target_buf: bytearray = out_ephem) -> None:
                    with memoryview(target_buf) as mv_e:
                        req = DirectReadRequest(_FileSlice(ref, 100, 1024), mv_e, aligned_target=False)
                        reader_pool.read_into([req])

                t = threading.Thread(target=step)
                t.start()
                t.join(timeout=3.0)
                assert bytes(out_ephem) == original[100:1124]
            assert len(opened_threads) == 1
            fail_read_error[0] = 1
            out_downgrade = bytearray(1024)
            with memoryview(out_downgrade) as mv_dg:
                reader_pool.read_into([DirectReadRequest(_FileSlice(ref, 50, 1024), mv_dg, aligned_target=False)])
            assert not reader_pool.is_direct(ref)
        assert len(closed_handles) == len(set(closed_handles)) == len(opened_threads)

    def test_windows_non_wrapping_eof_and_short_read_downgrade(self, tmp_path: Path) -> None:
        file_bytes = random.Random(404).randbytes(10000)
        backing_path = tmp_path / "win_eof.bin"
        backing_path.write_bytes(file_bytes)
        ref = _ref_for_path(backing_path)
        short_mode = [False]

        def read_at(_handle: int, target: memoryview, offset: int) -> int:
            if short_mode[0]:
                target[:128] = file_bytes[offset : offset + 128]
                return 128
            avail = min(len(target), len(file_bytes) - offset)
            if avail <= 0:
                return 0
            target[:avail] = file_bytes[offset : offset + avail]
            return avail

        win32 = _Win32IO(
            read_at=read_at,
            close_handle=lambda _h: None,
            sector_size=lambda _p: 8192,
            open_direct_ref=lambda _ref: _WinDirectHandle(handle=1, fd=None),
        )
        reg = allocate_aligned_region(_page_align(32768))
        try:
            with DirectFileReader(win32_io=win32) as reader:
                with memoryview(reg) as raw_mv:
                    pad = (-direct_io_mod._buffer_pointer(raw_mv)) % 8192
                    with raw_mv[pad : pad + 16384] as mv:
                        with pytest.raises(OSError, match="checkpoint ended at byte 10000"):
                            reader.read_aligned(ref, 0, 16384, 12000, mv)
                        assert reader.is_direct(ref)
                        short_mode[0] = True
                        assert reader.read_aligned(ref, 0, 8192, 4096, mv) >= 4096
                        assert not reader.is_direct(ref)
                        assert bytes(mv[:4096]) == file_bytes[:4096]
        finally:
            reg.close()


class TestDirectFileReaderRegressions:
    def test_concurrent_close_drains_inflight_multi_request_read(self, tmp_path: Path) -> None:
        data1 = random.Random(11).randbytes(32768)
        data2 = random.Random(22).randbytes(32768)
        p1, p2 = tmp_path / "f1.bin", tmp_path / "f2.bin"
        p1.write_bytes(data1)
        p2.write_bytes(data2)
        ref1, ref2 = _ref_for_path(p1), _ref_for_path(p2)
        first_open, proceed = threading.Event(), threading.Event()
        errors: list[BaseException] = []

        def open_direct(path: str) -> int:
            if Path(path).name == "f1.bin":
                first_open.set()
                assert proceed.wait(timeout=5.0)
                return 1
            return 2

        def read_at(handle: int, target: memoryview, offset: int) -> int:
            buf = data1 if handle == 1 else data2
            avail = min(len(target), len(buf) - offset)
            if avail > 0:
                target[:avail] = buf[offset : offset + avail]
            return max(avail, 0)

        win32 = _Win32IO(
            read_at=read_at,
            close_handle=lambda _h: None,
            sector_size=lambda _p: 8192,
            open_direct_ref=lambda r: _WinDirectHandle(handle=open_direct(str(r.path)), fd=None),
        )
        reader = DirectFileReader(win32_io=win32, max_workers=2)
        try:
            out1, out2 = bytearray(6000), bytearray(7000)

            def run_read() -> None:
                try:
                    with memoryview(out1) as mv1, memoryview(out2) as mv2:
                        reader.read_into(
                            [
                                DirectReadRequest(_FileSlice(ref1, 123, 6000), mv1, aligned_target=False),
                                DirectReadRequest(_FileSlice(ref2, 321, 7000), mv2, aligned_target=False),
                            ]
                        )
                except BaseException as exc:
                    errors.append(exc)

            t_read = threading.Thread(target=run_read)
            t_read.start()
            assert first_open.wait(timeout=5.0)
            t_close = threading.Thread(target=reader.close)
            t_close.start()
            deadline = time.monotonic() + 2.0
            while not reader._gate._closing and time.monotonic() < deadline:
                time.sleep(0.005)
            assert reader._gate._closing
            proceed.set()
            t_read.join(timeout=5.0)
            t_close.join(timeout=5.0)
            assert not errors
            assert bytes(out1) == data1[123:6123]
            assert bytes(out2) == data2[321:7321]
            with memoryview(out1) as mv1, pytest.raises(RuntimeError, match="closed"):
                reader.read_into([DirectReadRequest(_FileSlice(ref1, 0, 16), mv1, aligned_target=False)])
        finally:
            reader.close()

    def test_scratch_pool_reuses_wave_buffers_small_then_large(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        large_len = _page_align(8192) * 4
        data = random.Random(33).randbytes(large_len * 3)
        path = tmp_path / "wave.bin"
        path.write_bytes(data)
        ref = _ref_for_path(path)
        win32, *_ = TestDirectFileReaderWindowsEmulation._make_fake_win32(data)
        alloc_sizes: list[int] = []
        orig_alloc = direct_io_mod.host_memory.allocate_aligned_region

        def tracked_alloc(size: int) -> object:
            alloc_sizes.append(size)
            return orig_alloc(size)

        monkeypatch.setattr(direct_io_mod.host_memory, "allocate_aligned_region", tracked_alloc)
        with DirectFileReader(win32_io=win32, chunk_bytes=large_len, max_workers=2) as reader:
            s0, s1 = bytearray(100), bytearray(100)
            with memoryview(s0) as mv0, memoryview(s1) as mv1:
                reader.read_into(
                    [
                        DirectReadRequest(_FileSlice(ref, 0, 100), mv0, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, 8192, 100), mv1, aligned_target=False),
                    ]
                )
            small_calls = len(alloc_sizes)
            b0, b1 = bytearray(large_len), bytearray(large_len)
            with memoryview(b0) as mb0, memoryview(b1) as mb1:
                reader.read_into(
                    [
                        DirectReadRequest(_FileSlice(ref, 0, large_len), mb0, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, large_len, large_len), mb1, aligned_target=False),
                    ]
                )
                after_large1 = len(alloc_sizes)
                assert after_large1 > small_calls
                reader.read_into(
                    [
                        DirectReadRequest(_FileSlice(ref, 0, large_len), mb0, aligned_target=False),
                        DirectReadRequest(_FileSlice(ref, large_len, large_len), mb1, aligned_target=False),
                    ]
                )
                assert len(alloc_sizes) == after_large1
            assert bytes(b0) == data[:large_len]
            assert bytes(b1) == data[large_len : 2 * large_len]

    def test_close_keyboard_interrupt_retries_shutdown_and_closes_resources(self, tmp_path: Path) -> None:
        data = random.Random(55).randbytes(32768)
        p0, p1 = tmp_path / "ki0.bin", tmp_path / "ki1.bin"
        p0.write_bytes(data)
        p1.write_bytes(data)
        ref0, ref1 = _ref_for_path(p0), _ref_for_path(p1)
        win32, _, closed_handles, *_ = TestDirectFileReaderWindowsEmulation._make_fake_win32(data)
        reader = DirectFileReader(win32_io=win32, max_workers=2)
        b0, b1 = bytearray(500), bytearray(500)
        with memoryview(b0) as mv0, memoryview(b1) as mv1:
            reader.read_into(
                [
                    DirectReadRequest(_FileSlice(ref0, 0, 500), mv0, aligned_target=False),
                    DirectReadRequest(_FileSlice(ref1, 0, 500), mv1, aligned_target=False),
                ]
            )
        assert reader._pool is not None
        assert reader.idle_handle_count == 2
        assert len(reader._scratch_pool._idle) >= 1
        orig_shutdown = reader._pool.shutdown
        calls = 0

        def interrupting_shutdown(*args: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise KeyboardInterrupt
            orig_shutdown(*args, **kwargs)  # type: ignore[arg-type]

        reader._pool.shutdown = interrupting_shutdown  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            reader.close()
        assert calls == 2
        assert reader.idle_handle_count == 0
        assert len(closed_handles) == 2
        assert reader._scratch_pool._closed
        assert not reader._scratch_pool._idle

    def test_win_downgrade_requires_winerror_and_read_aligned_rejects_bad_views(self, tmp_path: Path) -> None:
        assert not direct_io_mod._is_win_downgrade_error(OSError(errno.EPERM, "perm"))
        assert not direct_io_mod._is_win_downgrade_error(OSError(errno.EINVAL, "no winerror"))
        err_87 = OSError(errno.EINVAL, "bad param")
        err_87.winerror = 87  # type: ignore[attr-defined]
        assert direct_io_mod._is_win_downgrade_error(err_87)

        backing_path = tmp_path / "views.bin"
        backing_path.write_bytes(b"\x00" * _page_align(8192))
        ref = _ref_for_path(backing_path)
        strided = memoryview(bytearray(8192))[::2]
        ro = memoryview(b"\x00" * 4096)
        with DirectFileReader(direct_io=False) as reader:
            with pytest.raises(ValueError, match="C-contiguous"):
                reader.read_aligned(ref, 0, 4096, 4096, strided)
            non_byte = memoryview(bytearray(8192)).cast("f")[::2]
            with pytest.raises(ValueError, match="C-contiguous"):
                reader.read_aligned(ref, 0, 4096, 4096, non_byte)
            with pytest.raises(ValueError, match="writable"):
                reader.read_aligned(ref, 0, 4096, 4096, ro)
            assert reader.idle_handle_count == 0

    def test_submit_task_cancelled_future_and_interrupt_drain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        started, allow = threading.Event(), threading.Event()
        task_finished = threading.Event()
        with DirectFileReader(direct_io=False, max_workers=1) as reader:
            def blocking() -> int:
                started.set()
                assert allow.wait(timeout=5.0)
                return 1

            fut1 = reader._submit_task(blocking)
            assert started.wait(timeout=5.0)
            fut2 = reader._submit_task(lambda: 2)
            assert fut2.cancel()
            allow.set()
            assert fut1.result(timeout=5.0) == 1
        assert reader._gate._inflight == 0

        with DirectFileReader(direct_io=False, max_workers=1) as reader2:
            orig_get_pool = reader2._get_pool

            def slow_task() -> None:
                time.sleep(0.03)
                task_finished.set()

            class _InterruptPool:
                def submit(self, fn):  # type: ignore[no-untyped-def]
                    fut = orig_get_pool().submit(fn)
                    orig_cb = fut.add_done_callback

                    def boom(_cb):  # type: ignore[no-untyped-def]
                        raise KeyboardInterrupt("interrupt after submit")

                    fut.add_done_callback = boom  # type: ignore[method-assign]
                    self._orig_cb = orig_cb
                    return fut

            monkeypatch.setattr(reader2, "_get_pool", _InterruptPool)
            with pytest.raises(KeyboardInterrupt, match="interrupt after submit"):
                reader2._submit_task(slow_task)
            assert task_finished.is_set()
        assert reader2._gate._inflight == 0


def _ref_for_path(path: Path) -> FileRef:
    with path.open("rb") as f:
        return FileRef.from_fd(path, f.fileno())


class TestDirectFileReaderFileRef:
    def test_fileref_direct_aligned_and_coalesced_reads(self, tmp_path: Path) -> None:
        with _direct_capable_dir() as (work_dir, o_direct_supported):
            path = work_dir / "fileref_payload.bin"
            payload = random.Random(77).randbytes(4096 * 20 + 271)
            path.write_bytes(payload)
            ref = _ref_for_path(path)

            with DirectFileReader(chunk_bytes=16384, max_workers=2) as reader:
                assert reader.max_idle_handles == DEFAULT_MAX_IDLE_HANDLES == 32
                # sector_size(ref) must not open or park any handle.
                assert reader.sector_size(ref) == DEFAULT_SECTOR_SIZE
                assert reader.idle_handle_count == 0

                if o_direct_supported:
                    assert reader.is_direct(ref)
                    assert reader.idle_handle_count == 1

                # Large aligned single-file read splits across chunks using checked-out FileRef handle.
                span = align_span(4100, 48 * 1024)
                reg = allocate_aligned_region(_page_align(span.aligned_length))
                try:
                    with memoryview(reg) as mv:
                        req = DirectReadRequest(_FileSlice(ref, 4100, 48 * 1024), mv, head_pad=span.head_pad)
                        reader.read_into([req])
                        assert bytes(mv[span.head_pad : span.head_pad + 48 * 1024]) == payload[4100 : 4100 + 48 * 1024]
                finally:
                    reg.close()

                # Unaligned coalesced multi-span read + empty end slice.
                b0, b1 = bytearray(300), bytearray(400)
                with memoryview(b0) as mv0, memoryview(b1) as mv1, memoryview(bytearray(0)) as mv_empty:
                    reader.read_into(
                        [
                            DirectReadRequest(_FileSlice(ref, 123, 300), mv0, aligned_target=False),
                            DirectReadRequest(_FileSlice(ref, 10000, 400), mv1, aligned_target=False),
                            DirectReadRequest(_FileSlice(ref, ref.size, 0), mv_empty, aligned_target=False),
                        ]
                    )
                assert bytes(b0) == payload[123:423]
                assert bytes(b1) == payload[10000:10400]
                assert reader.idle_handle_count == 1
            assert reader.idle_handle_count == 0

        # One-shot read_file_slice helper works with FileRef.
        out_one = bytearray(512)
        path2 = tmp_path / "oneshot.bin"
        data2 = random.Random(88).randbytes(8192)
        path2.write_bytes(data2)
        ref2 = _ref_for_path(path2)
        with memoryview(out_one) as mv_one:
            read_file_slice(_FileSlice(ref2, 100, 512), mv_one, aligned_target=False, direct_io=False)
        assert bytes(out_one) == data2[100:612]

    def test_fileref_posix_einval_downgrades_to_verified_buffered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not hasattr(os, "preadv"):
            pytest.skip("POSIX os.preadv required")
        path = tmp_path / "einval_ref.bin"
        data = random.Random(89).randbytes(8192)
        path.write_bytes(data)
        ref = _ref_for_path(path)

        fadvise_calls: list[tuple[int, int, int, int]] = []
        orig_open, orig_close, orig_preadv = os.open, os.close, os.preadv
        direct_fds: set[int] = set()

        def spy_open(p, flags, *args):
            if flags & 0x4000:
                fd = orig_open(p, flags & ~0x4000, *args)
                direct_fds.add(fd)
                return fd
            return orig_open(p, flags, *args)

        def spy_close(fd: int) -> None:
            direct_fds.discard(fd)
            orig_close(fd)

        def failing_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            if fd in direct_fds:
                raise OSError(errno.EINVAL, "simulated O_DIRECT EINVAL")
            return orig_preadv(fd, buffers, offset)

        with monkeypatch.context() as ctx:
            ctx.setattr(os, "open", spy_open)
            ctx.setattr(os, "close", spy_close)
            ctx.setattr(os, "preadv", failing_preadv)
            ctx.setattr(os, "O_DIRECT", 0x4000, raising=False)
            ctx.setattr(direct_io_mod, "_O_DIRECT", 0x4000)
            ctx.setattr(
                os,
                "posix_fadvise",
                lambda fd, off, length, advice: fadvise_calls.append((fd, off, length, advice)),
                raising=False,
            )
            out_fb = bytearray(len(data))
            with DirectFileReader() as reader_fb:
                assert reader_fb.is_direct(ref)
                with memoryview(out_fb) as mv_fb:
                    req = DirectReadRequest(_FileSlice(ref, 0, len(data)), mv_fb, aligned_target=False)
                    reader_fb.read_into([req])
                assert not reader_fb.is_direct(ref)
                assert bytes(out_fb) == data
            assert any(advice == direct_io_mod._POSIX_FADV_DONTNEED for *_, advice in fadvise_calls)

    @staticmethod
    def _build_shards(directory: Path, count: int, size: int) -> tuple[list[FileRef], list[bytes]]:
        refs: list[FileRef] = []
        expected: list[bytes] = []
        rng = random.Random(314)
        for idx in range(count):
            p = directory / f"shard_{idx:03d}.bin"
            data = rng.randbytes(size)
            p.write_bytes(data)
            refs.append(_ref_for_path(p))
            expected.append(data)
        return refs, expected

    @staticmethod
    @contextmanager
    def _track_dir_fds(directory: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[set[int], dict[str, int]]]:
        target_dir = directory.resolve()
        lock = threading.Lock()
        live_fds: set[int] = set()
        stats = {"peak_live": 0, "total_opens": 0}
        orig_open, orig_close = os.open, os.close

        def spy_open(p, flags, *args):
            fd = orig_open(p, flags, *args)
            if Path(os.fsdecode(p)).resolve().parent == target_dir:
                with lock:
                    live_fds.add(fd)
                    stats["total_opens"] += 1
                    stats["peak_live"] = max(stats["peak_live"], len(live_fds))
            return fd

        def spy_close(fd: int) -> None:
            with lock:
                live_fds.discard(fd)
            orig_close(fd)

        with monkeypatch.context() as ctx:
            if sys.platform != "win32":
                ctx.setattr(os, "open", spy_open)
                ctx.setattr(os, "close", spy_close)
            yield live_fds, stats

    def test_streaming_over_32_shards_bounds_idle_and_open_handles(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        num_shards, max_workers = 48, 4
        refs, expected = self._build_shards(tmp_path, num_shards, 4096)
        outputs = [bytearray(512) for _ in range(num_shards)]
        views = [memoryview(buf) for buf in outputs]
        try:
            requests = [
                DirectReadRequest(_FileSlice(ref, 128, 512), mv, aligned_target=False)
                for ref, mv in zip(refs, views, strict=True)
            ]
            with self._track_dir_fds(tmp_path, monkeypatch) as (live_fds, stats):
                with DirectFileReader(direct_io=False, max_workers=max_workers) as reader:
                    prep_views: list[memoryview] = []
                    try:
                        grouped = reader._prepare_requests(requests, prep_views)
                        assert len(grouped) == num_shards
                        assert reader.idle_handle_count == 0
                        if sys.platform != "win32":
                            assert stats["total_opens"] == 0
                    finally:
                        for v in prep_views:
                            v.release()

                    reader.read_into(requests)
                    assert reader.idle_handle_count == DEFAULT_MAX_IDLE_HANDLES == 32
                    if sys.platform != "win32":
                        assert stats["total_opens"] == num_shards
                        assert stats["peak_live"] <= DEFAULT_MAX_IDLE_HANDLES + max_workers
                        assert stats["peak_live"] < num_shards
                        assert len(live_fds) == DEFAULT_MAX_IDLE_HANDLES

                    for out, exp in zip(outputs, expected, strict=True):
                        assert bytes(out) == exp[128 : 128 + 512]
                assert reader.idle_handle_count == 0
                if sys.platform != "win32":
                    assert len(live_fds) == 0
        finally:
            for mv in views:
                mv.release()

    def test_max_idle_handles_zero_and_equal_size_rewrite_after_lru_eviction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p_a = tmp_path / "a.bin"
        p_b = tmp_path / "b.bin"
        p_c = tmp_path / "c.bin"
        orig_a = b"A" * 4096
        orig_b = b"B" * 4096
        orig_c = b"C" * 4096
        p_a.write_bytes(orig_a)
        p_b.write_bytes(orig_b)
        p_c.write_bytes(orig_c)
        ref_a, ref_b, ref_c = _ref_for_path(p_a), _ref_for_path(p_b), _ref_for_path(p_c)

        # 1. max_idle_handles=0 closes handles immediately after each read.
        with DirectFileReader(direct_io=False, max_idle_handles=0, max_workers=1) as reader0:
            buf = bytearray(256)
            with memoryview(buf) as mv:
                reader0.read_into([DirectReadRequest(_FileSlice(ref_a, 0, 256), mv, aligned_target=False)])
            assert bytes(buf) == orig_a[:256]
            assert reader0.idle_handle_count == 0

        # 2. Equal-size in-place rewrite after LRU eviction fails loudly on reopen.
        with DirectFileReader(direct_io=False, max_idle_handles=2, max_workers=1) as reader:
            buf = bytearray(256)
            with memoryview(buf) as mv:
                reader.read_into([DirectReadRequest(_FileSlice(ref_a, 0, 256), mv, aligned_target=False)])
                assert reader.idle_handle_count == 1
                reader.read_into([DirectReadRequest(_FileSlice(ref_b, 0, 256), mv, aligned_target=False)])
                reader.read_into([DirectReadRequest(_FileSlice(ref_c, 0, 256), mv, aligned_target=False)])
                assert reader.idle_handle_count == 2

                with p_a.open("r+b") as wf:
                    wf.write(b"Z" * 4096)
                    wf.flush()
                os.utime(p_a, ns=(ref_a.mtime_ns + 5_000_000, ref_a.mtime_ns + 5_000_000))

                with pytest.raises(OSError, match="changed since FileRef"):
                    reader.read_into([DirectReadRequest(_FileSlice(ref_a, 0, 256), mv, aligned_target=False)])

                # Atomic replace with equal-size file after evicting B also fails loudly on reopen.
                ref_a2 = _ref_for_path(p_a)
                reader.read_into([DirectReadRequest(_FileSlice(ref_a2, 0, 256), mv, aligned_target=False)])
                reader.read_into([DirectReadRequest(_FileSlice(ref_c, 0, 256), mv, aligned_target=False)])
                staged = tmp_path / "b_staged.bin"
                staged.write_bytes(b"Y" * 4096)
                staged.replace(p_b)
                with pytest.raises(OSError, match="changed since FileRef"):
                    reader.read_into([DirectReadRequest(_FileSlice(ref_b, 0, 256), mv, aligned_target=False)])

        # 3. Premature mid-read EOF retires the FileRef handle without parking it idle.
        if hasattr(os, "preadv"):
            p_trunc = tmp_path / "trunc_ref.bin"
            p_trunc.write_bytes(b"T" * 4096)
            ref_t = _ref_for_path(p_trunc)
            with DirectFileReader(direct_io=False, max_idle_handles=4) as reader_t:
                with monkeypatch.context() as ctx:
                    ctx.setattr(os, "preadv", lambda _fd, _bufs, _off: 0)
                    out_t = bytearray(512)
                    with memoryview(out_t) as mv_t, pytest.raises(OSError, match="checkpoint ended"):
                        reader_t.read_into([DirectReadRequest(_FileSlice(ref_t, 0, 512), mv_t, aligned_target=False)])
                assert reader_t.idle_handle_count == 0

    def test_windows_emulation_fileref_downgrade_and_eviction(self, tmp_path: Path) -> None:
        p1 = tmp_path / "w1.bin"
        p2 = tmp_path / "w2.bin"
        d1 = random.Random(501).randbytes(24576)
        d2 = random.Random(502).randbytes(24576)
        p1.write_bytes(d1)
        p2.write_bytes(d2)
        ref1, ref2 = _ref_for_path(p1), _ref_for_path(p2)

        win32, opened_threads, closed_handles, _, fail_read_error, _ = (
            TestDirectFileReaderWindowsEmulation._make_fake_win32(d1)
        )
        with DirectFileReader(win32_io=win32, max_idle_handles=1, max_workers=2) as reader:
            assert reader.sector_size(ref1) == 8192
            assert not opened_threads

            out1 = bytearray(1024)
            with memoryview(out1) as mv1:
                reader.read_into([DirectReadRequest(_FileSlice(ref1, 100, 1024), mv1, aligned_target=False)])
            assert bytes(out1) == d1[100:1124]
            assert reader.idle_handle_count == 1
            assert len(opened_threads) == 1

            # Downgrade on winerror=87 falls back cleanly to verified buffered FileIO and reaps direct handle.
            fail_read_error[0] = 87
            out1_fb = bytearray(1024)
            with memoryview(out1_fb) as mv1_fb:
                reader.read_into([DirectReadRequest(_FileSlice(ref1, 200, 1024), mv1_fb, aligned_target=False)])
            assert bytes(out1_fb) == d1[200:1224]
            assert not reader.is_direct(ref1)
            assert len(closed_handles) == 1

            # Evict ref1 by reading ref2, rewrite p1 with equal size, and verify reopen fails loudly.
            fail_read_error[0] = None
            out2 = bytearray(512)
            with memoryview(out2) as mv2:
                reader.read_into([DirectReadRequest(_FileSlice(ref2, 0, 512), mv2, aligned_target=False)])
            assert reader.idle_handle_count == 1

            with p1.open("r+b") as wf:
                wf.write(b"Q" * len(d1))
                wf.flush()
            os.utime(p1, ns=(ref1.mtime_ns + 5_000_000, ref1.mtime_ns + 5_000_000))
            with memoryview(out1) as mv1, pytest.raises(OSError, match="changed since FileRef"):
                reader.read_into([DirectReadRequest(_FileSlice(ref1, 0, 512), mv1, aligned_target=False)])
        assert len(closed_handles) == len(set(closed_handles)) == len(opened_threads)

    def test_win32_open_osfhandle_sole_ownership_and_cleanup(self, tmp_path: Path) -> None:
        raw_closed: list[int] = []
        p_own = tmp_path / "own.bin"
        p_own.write_bytes(b"OWN!" * 64)
        ref_own = _ref_for_path(p_own)

        # (a) Success: fd owns handle, close_handle is never called; closing via os.close(fd) frees it.
        dh = direct_io_mod._open_win32_direct_ref_with_osfhandle(
            lambda _p: 9001,
            raw_closed.append,
            lambda _h, _flags: os.open(p_own, os.O_RDONLY),
            ref_own,
        )
        assert dh is not None
        assert dh.handle == 9001
        assert dh.fd is not None
        assert not raw_closed
        os.close(dh.fd)

        # (b) open_osfhandle OSError: raw handle is closed via close_handle and None returned for fallback.
        raw_closed.clear()
        dh_fail_wrap = direct_io_mod._open_win32_direct_ref_with_osfhandle(
            lambda _p: 9002,
            raw_closed.append,
            lambda _h, _flags: (_ for _ in ()).throw(OSError("osfhandle refused")),
            ref_own,
        )
        assert dh_fail_wrap is None
        assert raw_closed == [9002]

        # (c) verify_fd mismatch AFTER open_osfhandle succeeds: closes fd via os.close, NEVER double-closes raw handle.
        raw_closed.clear()
        p_other = tmp_path / "other.bin"
        p_other.write_bytes(b"DIFF" * 64)
        opened_fd_holder: list[int] = []

        def fake_osfhandle(_h: int, _flags: int) -> int:
            fd = os.open(p_other, os.O_RDONLY)
            opened_fd_holder.append(fd)
            return fd

        with pytest.raises(OSError, match="changed since FileRef"):
            direct_io_mod._open_win32_direct_ref_with_osfhandle(
                lambda _p: 9003,
                raw_closed.append,
                fake_osfhandle,
                ref_own,
            )
        assert not raw_closed
        assert len(opened_fd_holder) == 1
        with pytest.raises(OSError) as exc_info:  # noqa: PT011 - asserted via errno.EBADF
            os.fstat(opened_fd_holder[0])
        assert exc_info.value.errno == errno.EBADF

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_bounce_ring_streams_fileref_slices_to_cuda(self, tmp_path: Path) -> None:
        page = mmap.PAGESIZE
        path = tmp_path / "bounce_fileref.bin"
        t_small = torch.randn(31, 47, dtype=torch.bfloat16)
        t_large = torch.randn(192, 192, dtype=torch.float32)
        small_bytes = bytes(memoryview(bytearray(t_small.untyped_storage()))[: t_small.nbytes])
        large_bytes = bytes(memoryview(bytearray(t_large.untyped_storage()))[: t_large.nbytes])
        prefix = b"HDR" * 17
        large_off = len(prefix) + len(small_bytes) + 19
        path.write_bytes(prefix + small_bytes + b"\x00" * 19 + large_bytes)
        ref = _ref_for_path(path)

        fs_small = _FileSlice(ref, len(prefix), len(small_bytes))
        fs_large = _FileSlice(ref, large_off, len(large_bytes))
        fs_empty = _FileSlice(ref, ref.size, 0)

        with DirectFileReader(max_idle_handles=4) as reader, PinnedBounceRing(
            slot_bytes=8 * page, num_slots=4, min_bounce_bytes=0
        ) as ring:
            dst_small = torch.empty_like(t_small, device="cuda")
            assert ring.stream_file_slice_to_device(dst_small, fs_small, reader=reader)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst_small.cpu(), t_small, rtol=0, atol=0)

            dst_large = torch.empty_like(t_large, device="cuda")
            assert ring.stream_file_slice_to_device(dst_large, fs_large, reader=reader)
            torch.cuda.synchronize()
            torch.testing.assert_close(dst_large.cpu(), t_large, rtol=0, atol=0)

            row_bytes = t_large.shape[1] * 4
            sub_dst = torch.empty((41, 192), dtype=torch.float32, device="cuda")
            assert ring.stream_file_slice_to_device(
                sub_dst,
                fs_large,
                reader=reader,
                view_offset_bytes=17 * row_bytes,
                view_nbytes=41 * row_bytes,
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(sub_dst.cpu(), t_large[17:58], rtol=0, atol=0)

            empty_dst = torch.empty((0, 192), dtype=torch.float32, device="cuda")
            assert ring.stream_file_slice_to_device(empty_dst, fs_empty, reader=reader)
            assert reader.idle_handle_count == 1

        # With max_idle_handles=0, replacing the file before streaming fails loudly and leaks zero ring slots.
        with DirectFileReader(max_idle_handles=0) as reader0, PinnedBounceRing(
            slot_bytes=8 * page, num_slots=2, min_bounce_bytes=0
        ) as ring0:
            staged = tmp_path / "bounce_replaced.bin"
            staged.write_bytes(b"\x00" * ref.size)
            staged.replace(path)
            dst_fail = torch.empty_like(t_small, device="cuda")
            with pytest.raises(OSError, match="changed since FileRef"):
                ring0.stream_file_slice_to_device(dst_fail, fs_small, reader=reader0)
            assert ring0._checked_out == 0
            assert reader0.idle_handle_count == 0

    def test_posix_fileref_downgrade_respects_single_fd_bound_with_zero_idle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not hasattr(os, "preadv"):
            pytest.skip("POSIX preadv required")
        path = tmp_path / "posix_downgrade.bin"
        data = random.Random(77).randbytes(16384)
        path.write_bytes(data)
        ref = _ref_for_path(path)

        orig_open, orig_close, orig_preadv = os.open, os.close, os.preadv
        o_direct_flag = getattr(os, "O_DIRECT", 0) or 0x4000
        open_fds: set[int] = set()
        direct_fds: set[int] = set()
        max_open = 0

        def spy_open(p, flags, *args):
            nonlocal max_open
            is_target = Path(os.fsdecode(p)).resolve() == ref.path
            real_flags = flags & ~o_direct_flag if is_target else flags
            fd = orig_open(p, real_flags, *args)
            if is_target:
                open_fds.add(fd)
                max_open = max(max_open, len(open_fds))
                if flags & o_direct_flag:
                    direct_fds.add(fd)
            return fd

        def spy_close(fd: int) -> None:
            open_fds.discard(fd)
            direct_fds.discard(fd)
            orig_close(fd)

        def spy_preadv(fd: int, buffers, offset: int) -> int:
            if fd in direct_fds:
                raise OSError(errno.EINVAL, "simulated direct read downgrade")
            return orig_preadv(fd, buffers, offset)

        out = bytearray(2048)
        with monkeypatch.context() as ctx:
            ctx.setattr(direct_io_mod, "_O_DIRECT", o_direct_flag)
            ctx.setattr(os, "open", spy_open)
            ctx.setattr(os, "close", spy_close)
            ctx.setattr(os, "preadv", spy_preadv)
            with DirectFileReader(direct_io=True, max_idle_handles=0, max_workers=1) as reader:
                with memoryview(out) as mv:
                    reader.read_into([DirectReadRequest(_FileSlice(ref, 128, 2048), mv, aligned_target=False)])
                assert reader.idle_handle_count == 0
        assert bytes(out) == data[128 : 128 + 2048]
        assert max_open == 1
        assert not open_fds

    def test_win32_emulation_downgrade_closes_direct_handle_before_buffered_open(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "win_downgrade_bound.bin"
        data = random.Random(88).randbytes(24576)
        path.write_bytes(data)
        ref = _ref_for_path(path)

        win32, opened_threads, closed_handles, _, fail_read_error, _ = (
            TestDirectFileReaderWindowsEmulation._make_fake_win32(data)
        )
        fail_read_error[0] = 87
        active_direct_at_buffered_open: list[int] = []
        orig_open_buf = direct_io_mod._WindowsFileRefBackend._open_verified_buffered

        def spy_open_buf(self):
            active_direct_at_buffered_open.append(len(opened_threads) - len(closed_handles))
            return orig_open_buf(self)

        out = bytearray(1024)
        with monkeypatch.context() as ctx:
            ctx.setattr(direct_io_mod._WindowsFileRefBackend, "_open_verified_buffered", spy_open_buf)
            with DirectFileReader(win32_io=win32, max_idle_handles=0, max_workers=1) as reader:
                with memoryview(out) as mv:
                    reader.read_into([DirectReadRequest(_FileSlice(ref, 256, 1024), mv, aligned_target=False)])
                assert reader.idle_handle_count == 0
        assert bytes(out) == data[256 : 256 + 1024]
        assert active_direct_at_buffered_open == [0]
        assert len(closed_handles) == len(opened_threads) == 1

    def test_fileref_handle_cache_release_closes_handle_when_reap_retired_raises(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "cache_interrupt.bin"
        path.write_bytes(b"Z" * 16)
        ref = _ref_for_path(path)
        events: list[str] = []

        class _InterruptingHandle:
            def reap_retired(self) -> None:
                events.append("reap")
                raise KeyboardInterrupt

            def close(self) -> None:
                events.append("close")

        cache = direct_io_mod._FileRefHandleCache(
            lambda _r: _InterruptingHandle(),  # type: ignore[return-value,arg-type]
            max_idle=4,
        )
        handle = _InterruptingHandle()
        with pytest.raises(KeyboardInterrupt):
            cache.release(ref, handle)  # type: ignore[arg-type]
        assert events == ["reap", "close"]
        assert cache.idle_count == 0

    @staticmethod
    def _run_fifo_bounded(fifo_path: Path, fn: Callable[[], object], *, timeout: float = 2.0) -> object:
        result: list[object] = []
        error: list[BaseException] = []
        done = threading.Event()

        def _worker() -> None:
            try:
                result.append(fn())
            except BaseException as exc:
                error.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        if not done.wait(timeout=timeout):
            # Wake any reader blocked in blocking open(O_RDONLY) so daemon thread can exit.
            nonblock_flag = getattr(os, "O_NONBLOCK", 0)
            with contextlib.suppress(OSError):
                wfd = os.open(fifo_path, os.O_WRONLY | nonblock_flag)
                os.close(wfd)
            thread.join(timeout=timeout)
            pytest.fail(f"Reading/closing FIFO {fifo_path} blocked longer than {timeout}s.")
        thread.join(timeout=timeout)
        if error:
            raise error[0]
        return result[0] if result else None

    def test_posix_fifo_replacement_on_open_fails_nonblockingly(self, tmp_path: Path) -> None:
        if sys.platform == "win32" or not hasattr(os, "mkfifo") or not hasattr(os, "preadv"):
            pytest.skip("POSIX mkfifo and preadv required")

        for direct_flag in (True, False):
            path = tmp_path / f"replaced_{direct_flag}.bin"
            path.write_bytes(b"A" * 4096)
            ref = _ref_for_path(path)
            path.unlink()
            os.mkfifo(path)

            def _read_fifo(r: FileRef = ref, d: bool = direct_flag) -> None:
                buf = bytearray(512)
                with memoryview(buf) as mv, DirectFileReader(direct_io=d, max_workers=1) as reader:
                    reader.read_into([DirectReadRequest(_FileSlice(r, 0, 512), mv, aligned_target=False)])

            with pytest.raises(OSError, match="not a regular file"):
                self._run_fifo_bounded(path, _read_fifo)

    def test_posix_fifo_replacement_on_downgrade_reopen_fails_nonblockingly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if sys.platform == "win32" or not hasattr(os, "mkfifo") or not hasattr(os, "preadv"):
            pytest.skip("POSIX mkfifo and preadv required")

        downgrade_path = tmp_path / "downgrade_fifo.bin"
        downgrade_path.write_bytes(random.Random(101).randbytes(8192))
        downgrade_ref = _ref_for_path(downgrade_path)
        orig_open, orig_close, orig_preadv = os.open, os.close, os.preadv
        o_direct_flag = getattr(os, "O_DIRECT", 0) or 0x4000
        open_fds: set[int] = set()
        direct_fds: set[int] = set()

        def spy_open(p, flags, *args):
            is_target = Path(os.fsdecode(p)).resolve() == downgrade_ref.path
            real_flags = flags & ~o_direct_flag if is_target else flags
            fd = orig_open(p, real_flags, *args)
            if is_target:
                open_fds.add(fd)
                if flags & o_direct_flag:
                    direct_fds.add(fd)
            return fd

        def spy_close(fd: int) -> None:
            open_fds.discard(fd)
            direct_fds.discard(fd)
            orig_close(fd)

        def spy_preadv(fd: int, buffers, offset: int) -> int:
            if fd in direct_fds:
                if downgrade_path.exists():
                    downgrade_path.unlink()
                    os.mkfifo(downgrade_path)
                raise OSError(errno.EINVAL, "simulated downgrade to FIFO")
            return orig_preadv(fd, buffers, offset)

        with monkeypatch.context() as ctx:
            ctx.setattr(direct_io_mod, "_O_DIRECT", o_direct_flag)
            ctx.setattr(os, "open", spy_open)
            ctx.setattr(os, "close", spy_close)
            ctx.setattr(os, "preadv", spy_preadv)

            def _run_downgrade_to_fifo() -> None:
                buf = bytearray(1024)
                with (
                    memoryview(buf) as mv,
                    DirectFileReader(direct_io=True, max_idle_handles=0, max_workers=1) as reader,
                ):
                    reader.read_into(
                        [DirectReadRequest(_FileSlice(downgrade_ref, 0, 1024), mv, aligned_target=False)]
                    )

            with pytest.raises(OSError, match="not a regular file"):
                self._run_fifo_bounded(downgrade_path, _run_downgrade_to_fifo)
        assert not open_fds
