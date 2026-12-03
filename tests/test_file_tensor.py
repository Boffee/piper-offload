"""Unit tests for handle-free FileRef, FileBackedTensor, and buffered slice reads."""

from __future__ import annotations

import gc
import mmap
import os
import random
import stat
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import piper_offload.checkpoint as checkpoint_mod
import piper_offload.file_tensor as file_tensor_mod
from piper_offload import CheckpointTensor, QuantizedCheckpointTensor
from piper_offload._direct_io import read_file_slice_buffered
from piper_offload.file_tensor import FileBackedTensor, FileRef, _FileSlice

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _capture_ref(path: Path) -> FileRef:
    with path.open("rb") as f:
        return FileRef.from_fd(path, f.fileno())


def _write_tensor_bytes(
    path: Path, tensor: torch.Tensor, *, prefix: bytes = b"", suffix: bytes = b""
) -> tuple[FileRef, int, int]:
    raw = bytes(memoryview(bytearray(tensor.contiguous().untyped_storage()))[: tensor.nbytes])
    offset = len(prefix)
    path.write_bytes(prefix + raw + suffix)
    return _capture_ref(path), offset, len(raw)


class TestFileRef:
    def test_from_fd_captures_resolved_path_and_fingerprint(self, tmp_path: Path) -> None:
        target = tmp_path / "weights.bin"
        target.write_bytes(b"hello-piper" * 32)
        rel_or_nested = tmp_path / "sub" / ".." / "weights.bin"
        (tmp_path / "sub").mkdir()

        with rel_or_nested.open("rb") as f:
            ref1 = FileRef.from_fd(str(rel_or_nested), f.fileno())
            ref2 = FileRef.from_fd(target, f.fileno())
            ref1.verify_fd(f.fileno())

        assert ref1 == ref2
        assert hash(ref1) == hash(ref2)
        assert ref1.path == target.resolve()
        assert ref1.path.is_absolute()
        assert ref1.ino != 0
        assert ref1.size == len(b"hello-piper" * 32)
        if sys.platform == "win32":
            assert ref1.ctime_ns is None
        else:
            assert ref1.ctime_ns is not None

        if sys.platform != "win32":
            link = tmp_path / "alias.bin"
            link.symlink_to(target)
            with link.open("rb") as f_link:
                ref_link = FileRef.from_fd(link, f_link.fileno())
            assert ref_link.path == target.resolve()
            assert ref_link == ref1

    def test_rejects_unreliable_zero_inode_filesystem(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "zero_ino.bin"
        path.write_bytes(b"abcd")

        fake_stat = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o644,
            st_dev=7,
            st_ino=0,
            st_size=4,
            st_mtime_ns=123456789,
            st_ctime_ns=123456789,
        )
        with path.open("rb") as f:
            monkeypatch.setattr(os, "fstat", lambda _fd: fake_stat)
            with pytest.raises(OSError, match="st_ino == 0"):
                FileRef.from_fd(path, f.fileno())

        with pytest.raises(OSError, match="st_ino == 0"):
            FileRef(path=path.resolve(), dev=7, ino=0, size=4, mtime_ns=123456789)

    def test_validates_constructor_and_fd_arguments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "ok.bin"
        path.write_bytes(b"1234")
        ref = _capture_ref(path)

        monkeypatch.chdir(tmp_path)
        rel_ref = FileRef(path=Path("ok.bin"), dev=ref.dev, ino=ref.ino, size=ref.size, mtime_ns=ref.mtime_ns)
        assert rel_ref.path == path.resolve()
        assert rel_ref.path.is_absolute()

        with pytest.raises(TypeError, match="Path"):
            FileRef(path=str(path), dev=1, ino=1, size=4, mtime_ns=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="FileRef.dev"):
            FileRef(path=path, dev=-1, ino=1, size=4, mtime_ns=1)
        with pytest.raises(ValueError, match="FileRef.ino"):
            FileRef(path=path, dev=1, ino=-1, size=4, mtime_ns=1)
        with pytest.raises(ValueError, match="FileRef.size"):
            FileRef(path=path, dev=1, ino=1, size=-1, mtime_ns=1)
        with pytest.raises(TypeError, match="FileRef.dev"):
            FileRef(path=path, dev=True, ino=1, size=4, mtime_ns=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fd"):
            FileRef.from_fd(path, -1)
        with pytest.raises(ValueError, match="fd"):
            ref.verify_fd(True)  # type: ignore[arg-type]

    def test_verify_fd_detects_truncation_rewrite_and_replacement(self, tmp_path: Path) -> None:
        path = tmp_path / "mut.bin"
        original = b"A" * 1024
        path.write_bytes(original)
        ref = _capture_ref(path)

        # 1. Equal-size in-place rewrite with explicit mtime bump.
        with path.open("r+b") as wf:
            wf.write(b"B" * 1024)
            wf.flush()
        os.utime(path, ns=(ref.mtime_ns + 1_000_000, ref.mtime_ns + 1_000_000))
        with path.open("rb") as rf, pytest.raises(OSError, match="mtime_ns|ctime_ns"):
            ref.verify_fd(rf.fileno())

        # 2. POSIX equal-size rewrite where caller attempts to forge original mtime: ctime_ns still catches it.
        if sys.platform != "win32":
            os.utime(path, ns=(ref.mtime_ns, ref.mtime_ns))
            with path.open("rb") as rf:
                st_now = os.fstat(rf.fileno())
                if st_now.st_ctime_ns != ref.ctime_ns:
                    with pytest.raises(OSError, match="ctime_ns"):
                        ref.verify_fd(rf.fileno())

        # 3. Truncation / size change.
        ref2 = _capture_ref(path)
        path.write_bytes(b"C" * 512)
        with path.open("rb") as rf, pytest.raises(OSError, match="size"):
            ref2.verify_fd(rf.fileno())

        # 4. Atomic replace with equal-size replacement file (different inode).
        ref3 = _capture_ref(path)
        staged = tmp_path / "staged.bin"
        staged.write_bytes(b"D" * 512)
        staged.replace(path)
        with path.open("rb") as rf, pytest.raises(OSError, match="identity|mtime_ns|ctime_ns"):
            ref3.verify_fd(rf.fileno())

        # 5. Manual FileRef with ctime_ns=None skips ctime check while verifying dev/ino/size/mtime_ns.
        ref4 = _capture_ref(path)
        ref4_no_ctime = FileRef(
            path=ref4.path,
            dev=ref4.dev,
            ino=ref4.ino,
            size=ref4.size,
            mtime_ns=ref4.mtime_ns,
            ctime_ns=None,
        )
        with path.open("rb") as rf:
            ref4_no_ctime.verify_fd(rf.fileno())

    def test_windows_from_fd_leaves_ctime_none(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "win_ctime.bin"
        path.write_bytes(b"xyz")
        monkeypatch.setattr(file_tensor_mod.sys, "platform", "win32")
        with path.open("rb") as f:
            ref = FileRef.from_fd(path, f.fileno())
        assert ref.ctime_ns is None

    def test_from_fd_and_verify_fd_reject_non_regular_descriptors(self, tmp_path: Path) -> None:
        path = tmp_path / "regular.bin"
        path.write_bytes(b"1234")
        ref = _capture_ref(path)
        r_fd, w_fd = os.pipe()
        try:
            with pytest.raises(OSError, match="not a regular file"):
                FileRef.from_fd(path, r_fd)
            with pytest.raises(OSError, match="not a regular file"):
                ref.verify_fd(r_fd)
        finally:
            os.close(r_fd)
            os.close(w_fd)


class TestFileBackedTensorRange:
    def test_file_slice_is_internal(self) -> None:
        import piper_offload

        assert not hasattr(piper_offload, "FileSlice")
        assert not hasattr(checkpoint_mod, "FileSlice")
        assert "FileSlice" not in file_tensor_mod.__all__

    def test_file_offset_fields_and_bounds_validation(self, tmp_path: Path) -> None:
        path = tmp_path / "slice.bin"
        path.write_bytes(b"0123456789")
        ref = _capture_ref(path)

        whole = FileBackedTensor(ref, 0, torch.uint8, (10,))
        assert whole.file_ref is ref
        assert not hasattr(whole, "file")
        assert not hasattr(whole, "slice_dim0")
        assert (whole.offset, whole.nbytes) == (0, 10)
        assert FileBackedTensor(ref, 10, torch.uint8, (0,)) == FileBackedTensor(
            file_ref=ref, offset=10, dtype=torch.uint8, shape=(0,)
        )
        assert hash(FileBackedTensor(ref, 2, torch.int16, (4,))) == hash(FileBackedTensor(ref, 2, torch.int16, (4,)))
        assert FileBackedTensor(ref, 2, torch.int16, (4,)) != FileBackedTensor(ref, 2, torch.uint8, (8,))

        with pytest.raises(ValueError, match="exceeds FileRef size"):
            FileBackedTensor(ref, 5, torch.uint8, (6,))
        with pytest.raises(ValueError, match="exceeds FileRef size"):
            FileBackedTensor(ref, 11, torch.uint8, (0,))
        with pytest.raises(ValueError, match="exceeds FileRef size"):
            FileBackedTensor(ref, 4, torch.float32, (2,))
        with pytest.raises(ValueError, match="FileBackedTensor.offset"):
            FileBackedTensor(ref, -1, torch.uint8, (1,))
        with pytest.raises((TypeError, ValueError), match="FileBackedTensor.offset"):
            FileBackedTensor(ref, True, torch.uint8, (1,))  # type: ignore[arg-type]

        with path.open("rb") as f, pytest.raises(TypeError, match="FileRef"):
            FileBackedTensor(f, 2, torch.uint8, (4,))  # type: ignore[arg-type]

    def test_internal_span_bounds_validation(self, tmp_path: Path) -> None:
        path = tmp_path / "span.bin"
        path.write_bytes(b"0123456789")
        ref = _capture_ref(path)

        assert FileBackedTensor(ref, 2, torch.int16, (4,))._span() == _FileSlice(ref, 2, 8)
        assert _FileSlice(ref, 10, 0) == _FileSlice(file=ref, offset=10, length=0)
        with pytest.raises(ValueError, match="exceeds FileRef size"):
            _FileSlice(ref, 5, 6)
        with pytest.raises(ValueError, match="_FileSlice.offset"):
            _FileSlice(ref, -1, 1)
        with pytest.raises(ValueError, match="_FileSlice.length"):
            _FileSlice(ref, 0, -1)


class TestFileBackedTensor:
    def test_validation_properties_scalar_and_empty(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "tensors.bin"
        scalar_val = torch.tensor(3.25, dtype=torch.float32)
        ref, offset, length = _write_tensor_bytes(path, scalar_val, prefix=b"HDR!")

        # Scalar () has 1 element and 4 bytes.
        ft_scalar = FileBackedTensor(ref, offset, torch.float32, ())
        assert ft_scalar.file_ref == ref
        assert ft_scalar.ndim == 0
        assert ft_scalar.numel() == 1
        assert ft_scalar.nbytes == 4
        with pytest.raises(TypeError):
            ft_scalar.read_cpu()  # type: ignore[call-arg]
        assert torch.equal(ft_scalar.read_cpu(max_bytes=None), scalar_val)
        assert ft_scalar.read_bytes(max_bytes=4) == bytes(memoryview(bytearray(scalar_val.untyped_storage()))[:4])
        with pytest.raises(TypeError):
            ft_scalar.read_bytes()  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="max_bytes"):
            ft_scalar.read_bytes(max_bytes=None)  # type: ignore[arg-type]
        assert ft_scalar.reshape((1, 1)).shape == (1, 1)
        assert ft_scalar.reshape((-1,)).shape == (1,)
        assert ft_scalar.reshape(()) == ft_scalar
        with pytest.raises(ValueError, match="non-scalar"):
            ft_scalar.narrow(0, 0, 1)

        # Empty (0, 5) at EOF does zero I/O even if os.open is rigged to fail.
        ft_empty = FileBackedTensor(ref, ref.size, torch.bfloat16, (0, 5))
        assert ft_empty.ndim == 2
        assert ft_empty.numel() == 0
        assert ft_empty.nbytes == 0

        def _forbid_io(*_args, **_kwargs):
            raise AssertionError("Empty FileBackedTensor must perform zero I/O")

        monkeypatch.setattr(os, "open", _forbid_io)
        assert ft_empty.read_bytes(max_bytes=0) == b""
        empty_cpu = ft_empty.read_cpu(max_bytes=0)
        assert empty_cpu.shape == (0, 5)
        assert empty_cpu.dtype is torch.bfloat16
        assert empty_cpu.device.type == "cpu"

        # Validation failures.
        with path.open("rb") as f, pytest.raises(TypeError, match="FileRef"):
            FileBackedTensor(f, offset, torch.float32, ())
        with pytest.raises(ValueError, match="exceeds FileRef size"):
            FileBackedTensor(ref, offset, torch.float32, (2,))
        with pytest.raises(ValueError, match="shape dimension"):
            FileBackedTensor(ref, offset, torch.float32, (-1,))
        with pytest.raises(TypeError, match="tuple"):
            FileBackedTensor(ref, offset, torch.float32, [1])  # type: ignore[arg-type]

    def test_logical_split(self, tmp_path: Path) -> None:
        ref, offset, _ = _write_tensor_bytes(tmp_path / "rows", torch.empty(6))
        ft = FileBackedTensor(ref, offset, torch.float32, (6,))
        assert ft.split((2, 0, 4)) == (ft.narrow(0, 0, 2), ft.narrow(0, 2, 0), ft.narrow(0, 2, 4))
        with pytest.raises(ValueError, match="partition"):
            ft.split((2, 5))
        with pytest.raises(ValueError, match="dim=0"):
            ft.split((6,), dim=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dim"):
            ft.split((6,), dim=False)  # type: ignore[arg-type]

    def test_reshape_and_narrow_metadata_only_and_exact_reads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "matrix.bin"
        src = torch.arange(6 * 4 * 3, dtype=torch.float32).reshape(6, 4, 3)
        ref, offset, length = _write_tensor_bytes(path, src, prefix=b"\x00" * 13)
        ft = FileBackedTensor(ref, offset, torch.float32, (6, 4, 3))

        # Metadata-only transforms must never touch the filesystem.
        with monkeypatch.context() as ctx:
            ctx.setattr(os, "open", lambda *_, **__: (_ for _ in ()).throw(AssertionError("unexpected I/O")))
            r1 = ft.reshape((2, -1, 3))
            assert r1.shape == (2, 12, 3)
            assert (r1.file_ref, r1.offset, r1.nbytes) == (ft.file_ref, ft.offset, ft.nbytes)

            r2 = ft.reshape([72])
            assert r2.shape == (72,)
            r3 = ft.reshape(torch.Size([3, 24]))
            assert r3.shape == (3, 24)

            mid = ft.narrow(0, 2, 3)
            assert mid.shape == (3, 4, 3)
            assert mid.offset == offset + 2 * 4 * 3 * 4
            assert mid.nbytes == 3 * 4 * 3 * 4

            end_empty = ft.narrow(0, 6, 0)
            assert end_empty.shape == (0, 4, 3)
            assert end_empty.nbytes == 0
            assert end_empty.offset == ref.size

            # Empty tensor reshape & narrow edge cases.
            assert end_empty.reshape((-1, 6)).shape == (0, 6)
            assert end_empty.reshape((-1,)).shape == (0,)
            assert end_empty.narrow(0, 0, 0).shape == (0, 4, 3)
            ft_zero_inner = FileBackedTensor(ref, offset, torch.float32, (5, 0))
            assert ft_zero_inner.narrow(0, 1, 3).shape == (3, 0)

            with pytest.raises(ValueError, match="Only one inferred"):
                ft.reshape((-1, -1))
            with pytest.raises(ValueError, match=">= -1"):
                ft.reshape((-2, 36))
            with pytest.raises(ValueError, match="Cannot reshape"):
                ft.reshape((5, -1))
            with pytest.raises(ValueError, match="Cannot reshape"):
                ft.reshape((7, 10))
            with pytest.raises(ValueError, match="Cannot reshape"):
                end_empty.reshape((-1, 0))
            with pytest.raises(ValueError, match="Cannot reshape"):
                end_empty.reshape(())

        # Verify actual reads match torch slicing/reshaping bit-for-bit.
        assert torch.equal(r1.read_cpu(max_bytes=None), src.reshape(2, 12, 3))
        assert torch.equal(mid.read_cpu(max_bytes=None), src.narrow(0, 2, 3))
        assert end_empty.read_bytes(max_bytes=0) == b""
        assert end_empty.read_cpu(max_bytes=None).shape == (0, 4, 3)

    def test_narrow_validation_errors(self, tmp_path: Path) -> None:
        ref, offset, _ = _write_tensor_bytes(tmp_path / "narrow_err.bin", torch.zeros((6, 4), dtype=torch.float32))
        ft = FileBackedTensor(ref, offset, torch.float32, (6, 4))
        with pytest.raises(ValueError, match="dim=0"):
            ft.narrow(1, 0, 2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="dim"):
            ft.narrow(False, 0, 2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="start"):
            ft.narrow(0, False, 2)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="length"):
            ft.narrow(0, 0, True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="out of range"):
            ft.narrow(0, -1, 2)
        with pytest.raises(ValueError, match="out of range"):
            ft.narrow(0, 3, -1)
        with pytest.raises(ValueError, match="out of range"):
            ft.narrow(0, 0, 7)
        with pytest.raises(ValueError, match="out of range"):
            ft.narrow(0, 4, 3)

    @pytest.mark.parametrize(
        ("dtype", "shape"),
        [
            (torch.float32, (5, 7)),
            (torch.bfloat16, (9, 3)),
            (torch.float8_e4m3fn, (4, 8)),
            (torch.uint8, (17,)),
            (torch.int64, (3, 2)),
            (torch.bool, (11,)),
            (torch.complex64, (4,)),
        ],
    )
    def test_read_cpu_roundtrip_dtypes_and_inference_mode(
        self, tmp_path: Path, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> None:
        path = tmp_path / f"dt_{dtype}.bin"
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        rng = random.Random(str(dtype))
        raw = bytes(rng.choice((0, 1)) for _ in range(nbytes)) if dtype is torch.bool else rng.randbytes(nbytes)
        expected = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).clone()
        path.write_bytes(b"PAD" + raw + b"TAIL")
        ref = _capture_ref(path)
        ft = FileBackedTensor(ref, 3, dtype, shape)

        with torch.inference_mode():
            out = ft.read_cpu(max_bytes=None)
        assert not out.is_inference()
        assert out.device.type == "cpu"
        assert out.is_contiguous()
        assert not out.requires_grad
        assert out.dtype is dtype
        assert out.shape == shape
        assert bytes(memoryview(bytearray(out.untyped_storage()))[:nbytes]) == raw
        assert ft.read_bytes(max_bytes=nbytes) == raw
        if dtype not in (torch.float8_e4m3fn,):
            assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))

    def test_read_cpu_returns_resizable_storage_so_slices_do_not_retain_parent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from piper_offload._host_weights import capture_host_tensor

        src = torch.arange(16 * 16, dtype=torch.float32).reshape(16, 16)
        ref, offset, _ = _write_tensor_bytes(tmp_path / "sliceable.bin", src)
        ft = FileBackedTensor(ref, offset, torch.float32, (16, 16))

        # Force multi-chunk streaming with a non-divisor trailing partial chunk.
        monkeypatch.setattr(file_tensor_mod, "_READ_CPU_CHUNK_BYTES", 17)
        loaded = ft.read_cpu(max_bytes=None)
        assert loaded.untyped_storage().resizable()
        assert torch.equal(loaded, src)
        sub = loaded[:4]
        captured = capture_host_tensor(sub)
        assert captured.untyped_storage().nbytes() == sub.nbytes
        assert torch.equal(captured, src[:4])

        # Zero-length streaming into a uint8 tensor is a safe no-op.
        file_tensor_mod._read_opened_into_u8_tensor(0, 0, 0, torch.empty((0,), dtype=torch.uint8))

    def test_max_bytes_and_verify_enforced_before_allocation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Huge synthetic FileRef (1 TiB) proves max_bytes rejects before any allocation or open.
        fake_ref = FileRef(path=tmp_path / "does_not_exist.bin", dev=1, ino=42, size=1 << 40, mtime_ns=1)
        huge_ft = FileBackedTensor(fake_ref, 0, torch.uint8, (1 << 40,))

        with monkeypatch.context() as ctx:
            ctx.setattr(os, "open", lambda *_, **__: (_ for _ in ()).throw(AssertionError("should not open")))
            with pytest.raises(ValueError, match="exceeding max_bytes"):
                huge_ft.read_bytes(max_bytes=1024)
            with pytest.raises(ValueError, match="exceeding max_bytes"):
                huge_ft.read_cpu(max_bytes=1024)
            with pytest.raises(ValueError, match="max_bytes"):
                huge_ft.read_bytes(max_bytes=-1)
            with pytest.raises(ValueError, match="max_bytes"):
                huge_ft.read_bytes(max_bytes=None)  # type: ignore[arg-type]

        # Even with a huge max_bytes or unbounded read_cpu(max_bytes=None), verify_fd runs BEFORE allocating storage.
        tiny_real = tmp_path / "tiny_real.bin"
        tiny_real.write_bytes(b"tiny")
        st = tiny_real.stat()
        mismatched_ref = FileRef(
            path=tiny_real,
            dev=st.st_dev,
            ino=st.st_ino,
            size=1 << 40,
            mtime_ns=st.st_mtime_ns,
            ctime_ns=None if sys.platform == "win32" else st.st_ctime_ns,
        )
        mismatched_ft = FileBackedTensor(mismatched_ref, 0, torch.uint8, (1 << 40,))
        with pytest.raises(OSError, match="size 4 !="):
            mismatched_ft.read_bytes(max_bytes=1 << 40)
        with pytest.raises(OSError, match="size 4 !="):
            mismatched_ft.read_cpu(max_bytes=None)

        # Non-regular POSIX FIFO is rejected non-blockingly by open_verified_file_ref.
        if sys.platform != "win32":
            fifo_path = tmp_path / "pipe.bin"
            os.mkfifo(fifo_path)
            fifo_st = fifo_path.stat()
            fifo_ref = FileRef(
                path=fifo_path,
                dev=fifo_st.st_dev,
                ino=fifo_st.st_ino,
                size=16,
                mtime_ns=fifo_st.st_mtime_ns,
                ctime_ns=fifo_st.st_ctime_ns,
            )
            fifo_ft = FileBackedTensor(fifo_ref, 0, torch.uint8, (16,))
            with pytest.raises(OSError, match="not a regular file"):
                fifo_ft.read_bytes(max_bytes=16)

    def test_immediate_handle_close_and_os_replace_after_inspection_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "inspect.bin"
        t = torch.arange(16, dtype=torch.float32)
        ref, offset, length = _write_tensor_bytes(path, t)
        ft = FileBackedTensor(ref, offset, torch.float32, (16,))

        opened_fds: list[int] = []
        closed_fds: list[int] = []
        orig_open, orig_close = os.open, os.close

        def spy_open(p, flags, *args):
            fd = orig_open(p, flags, *args)
            if Path(os.fsdecode(p)).resolve() == path.resolve():
                opened_fds.append(fd)
            return fd

        def spy_close(fd: int) -> None:
            if fd in opened_fds:
                closed_fds.append(fd)
            orig_close(fd)

        with monkeypatch.context() as ctx:
            if hasattr(os, "preadv") or hasattr(os, "pread"):
                ctx.setattr(os, "open", spy_open)
                ctx.setattr(os, "close", spy_close)
            raw = ft.read_bytes(max_bytes=length)
            cpu = ft.read_cpu(max_bytes=length)
        assert len(raw) == length
        assert torch.equal(cpu, t)
        if hasattr(os, "preadv") or hasattr(os, "pread"):
            assert len(opened_fds) == 2
            assert sorted(opened_fds) == sorted(closed_fds)

        # Immediately replacing the file (critical on Windows) must succeed with no handle held open.
        replacement = tmp_path / "replacement.bin"
        replacement.write_bytes(b"\xff" * length)
        replacement.replace(path)

        # Subsequent read with the old FileRef must fail loudly on verify_fd mismatch.
        with pytest.raises(OSError, match="changed since FileRef"):
            ft.read_bytes(max_bytes=length)
        with pytest.raises(OSError, match="changed since FileRef"):
            ft.read_cpu(max_bytes=None)

    def test_short_read_and_truncation_failure_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "short.bin"
        data = b"S" * 128
        path.write_bytes(data)
        ref = _capture_ref(path)
        ft = FileBackedTensor(ref, 0, torch.uint8, (128,))

        # 1. Premature EOF via preadv (POSIX) with fd cleanup verification.
        if hasattr(os, "preadv"):
            opened: list[int] = []
            closed: list[int] = []
            orig_open, orig_close = os.open, os.close

            def spy_open(p, flags, *args):
                fd = orig_open(p, flags, *args)
                if Path(os.fsdecode(p)).resolve() == path.resolve():
                    opened.append(fd)
                return fd

            def spy_close(fd: int) -> None:
                if fd in opened:
                    closed.append(fd)
                orig_close(fd)

            calls = 0

            def short_preadv(_fd: int, buffers: list[memoryview], _offset: int) -> int:
                nonlocal calls
                calls += 1
                if calls == 1:
                    buffers[0][:32] = b"X" * 32
                    return 32
                return 0

            with monkeypatch.context() as ctx:
                ctx.setattr(os, "open", spy_open)
                ctx.setattr(os, "close", spy_close)
                ctx.setattr(os, "preadv", short_preadv)
                with pytest.raises(OSError, match="checkpoint ended at byte 32"):
                    ft.read_bytes(max_bytes=128)
            assert len(opened) == 1
            assert opened == closed

        # 2. Fallback FileIO path (Windows emulation: preadv=None, pread=None) with both full read & short read.
        with monkeypatch.context() as ctx:
            ctx.setattr(os, "preadv", None, raising=False)
            ctx.setattr(os, "pread", None, raising=False)
            assert ft.read_bytes(max_bytes=128) == data

            # Truncation between verify and read fails cleanly with EOF.
            orig_verify = FileRef.verify_fd
            ctx.setattr(FileRef, "verify_fd", lambda _self, _fd: None)
            path.write_bytes(b"S" * 40)
            with pytest.raises(OSError, match="checkpoint ended at byte 40"):
                ft.read_bytes(max_bytes=128)
            ctx.setattr(FileRef, "verify_fd", orig_verify)

        # 3. With real verify_fd restored, truncated file fails verify_fd immediately.
        with pytest.raises(OSError, match="size 40 != 128"):
            ft.read_bytes(max_bytes=128)

    def test_weakref_support_on_file_tensor_and_derived_views(self, tmp_path: Path) -> None:
        path = tmp_path / "weak.bin"
        src = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        ref, offset, length = _write_tensor_bytes(path, src)

        ft: FileBackedTensor | None = FileBackedTensor(ref, offset, torch.float32, (6, 4))
        reshaped: FileBackedTensor | None = ft.reshape((2, 12))
        sliced: FileBackedTensor | None = ft.narrow(0, 1, 3)

        w_ft = weakref.ref(ft)
        w_reshaped = weakref.ref(reshaped)
        w_sliced = weakref.ref(sliced)
        finalized: list[str] = []
        weakref.finalize(ft, finalized.append, "ft")
        weakref.finalize(reshaped, finalized.append, "reshaped")
        weakref.finalize(sliced, finalized.append, "sliced")

        assert w_ft() is ft
        assert w_reshaped() is reshaped
        assert w_sliced() is sliced

        ft = None
        reshaped = None
        sliced = None
        gc.collect()

        assert w_ft() is None
        assert w_reshaped() is None
        assert w_sliced() is None
        assert sorted(finalized) == ["ft", "reshaped", "sliced"]


class TestReadFileSliceBuffered:
    def test_buffered_helper_supports_fileref_and_fallbacks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "buf_helper.bin"
        payload = random.Random(123).randbytes(8192)
        path.write_bytes(payload)
        ref = _capture_ref(path)
        fs_ref = _FileSlice(ref, 100, 1024)

        out = bytearray(1024)
        with memoryview(out) as mv:
            read_file_slice_buffered(fs_ref, mv)
        assert bytes(out) == payload[100:1124]

        sub = bytearray(64)
        with memoryview(sub).cast("f", shape=(4, 4)) as mv_2d:
            read_file_slice_buffered(fs_ref, mv_2d, view_offset_bytes=32, view_nbytes=64)
            read_file_slice_buffered(fs_ref, mv_2d[:0], view_offset_bytes=1024, view_nbytes=0)
        assert bytes(sub) == payload[132:196]

        if hasattr(os, "pread"):
            with monkeypatch.context() as ctx:
                ctx.setattr(os, "preadv", None, raising=False)
                out_pread = bytearray(512)
                with memoryview(out_pread) as mv_p:
                    read_file_slice_buffered(fs_ref, mv_p, view_offset_bytes=0, view_nbytes=512)
                assert bytes(out_pread) == payload[100:612]

        with monkeypatch.context() as ctx:
            ctx.setattr(os, "preadv", None, raising=False)
            ctx.setattr(os, "pread", None, raising=False)
            out_seek = bytearray(512)
            with memoryview(out_seek) as mv_s:
                read_file_slice_buffered(fs_ref, mv_s, view_offset_bytes=0, view_nbytes=512)
            assert bytes(out_seek) == payload[100:612]

        anon = mmap.mmap(-1, 4096)
        try:
            with memoryview(anon)[17 : 17 + 1024] as mv_off:
                read_file_slice_buffered(fs_ref, mv_off)
                assert bytes(mv_off) == payload[100:1124]
        finally:
            anon.close()

    def test_buffered_helper_validation_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "buf_val.bin"
        path.write_bytes(b"V" * 2048)
        ref = _capture_ref(path)
        fs_ref = _FileSlice(ref, 100, 1024)

        with pytest.raises(ValueError, match="writable"):
            read_file_slice_buffered(fs_ref, memoryview(b"0" * 16), view_nbytes=16)
        with pytest.raises(ValueError, match="C-contiguous"):
            read_file_slice_buffered(fs_ref, memoryview(bytearray(32))[::2], view_nbytes=16)
        with pytest.raises(ValueError, match="smaller than"):
            read_file_slice_buffered(fs_ref, memoryview(bytearray(8)), view_nbytes=16)
        with pytest.raises(ValueError, match="exceeds _FileSlice length"):
            read_file_slice_buffered(fs_ref, memoryview(bytearray(16)), view_offset_bytes=1020, view_nbytes=16)


class TestCheckpointTensorProtocol:
    def test_uniform_protocol_across_torch_file_and_quantized_tensors(self, tmp_path: Path) -> None:
        from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

        def inspect_and_partition(value: CheckpointTensor) -> tuple[tuple[int, ...], int, int, int, tuple[int, ...]]:
            first, second = value.split((2, 4), dim=0)
            narrowed = value.narrow(0, 2, 4)
            assert first.shape[0] == 2
            assert second.shape == narrowed.shape
            assert second.dtype == value.dtype
            assert second.ndim == value.ndim
            assert second.numel() == narrowed.numel()
            assert second.nbytes == narrowed.nbytes
            return tuple(value.shape), value.ndim, value.numel(), value.nbytes, tuple(narrowed.shape)

        dense = torch.arange(6 * 256, dtype=torch.bfloat16).reshape(6, 256)
        ref, offset, _ = _write_tensor_bytes(tmp_path / "dense.bin", dense)
        ft = FileBackedTensor(ref, offset, torch.bfloat16, (6, 256))

        bitstreams = torch.randint(0, 256, (6, 1, 144), dtype=torch.uint8)
        block_scales = torch.randint(0x20, 0x80, (6, 1), dtype=torch.uint8)
        scale = torch.full((6, 1), 0.25, dtype=torch.float32)
        qt = QuantizedCheckpointTensor(
            ConvRotTrellisTensor,
            storage={"bitstreams": bitstreams, "block_scales": block_scales, "scale": scale},
            metadata={"block_size": 256, "group_size": 256, "dtype": torch.bfloat16},
            active_type=ConvRotInt8Tensor,
        )

        dense_summary = inspect_and_partition(dense)
        ft_summary = inspect_and_partition(ft)
        qt_summary = inspect_and_partition(qt)

        assert dense_summary == ((6, 256), 2, 6 * 256, 6 * 256 * 2, (4, 256))
        assert ft_summary == dense_summary
        assert qt_summary == (
            (6, 256),
            2,
            6 * 256,
            bitstreams.nbytes + block_scales.nbytes + scale.nbytes,
            (4, 256),
        )
        assert qt.active_type is ConvRotInt8Tensor
        assert not hasattr(qt, "logical_shape")
        assert not hasattr(qt, "resolved_active_type")
        assert not hasattr(qt, "slice_rows")
        assert QuantizedCheckpointTensor.__match_args__ == ("wrapper_type", "storage", "metadata")

        import dataclasses

        direct_qt = dataclasses.replace(qt, active_type=ConvRotTrellisTensor)
        assert direct_qt.active_type is ConvRotTrellisTensor
        assert direct_qt.shape == qt.shape
        with pytest.raises((TypeError, ValueError), match="shape"):
            dataclasses.replace(qt, shape=(2, 256))

    def test_quantized_active_type_roundtrips_for_non_transcoded_storage(self) -> None:
        from piper_kernels.weights import QuantizedWeight, RowSlicePlan, SlotSpan, WeightCapabilities

        class _NonDirectWeight(QuantizedWeight):
            tensor_data_names = ["qdata", "scale"]
            tensor_attribute_names = ["dtype"]

            qdata: torch.Tensor
            scale: torch.Tensor

            @staticmethod
            def __new__(cls, qdata: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
                self = torch.Tensor._make_wrapper_subclass(
                    cls, tuple(qdata.shape), dtype=dtype, device=qdata.device
                )
                self.qdata = qdata
                self.scale = scale
                return self

            @property
            def capabilities(self) -> WeightCapabilities:
                return WeightCapabilities(direct_execution=False)

            def _validate_storage_for_export(self) -> None:
                pass

            def row_slice_plan(self, start: int, end: int, *, cpu_slots: object = None) -> RowSlicePlan:
                del cpu_slots
                return RowSlicePlan(
                    slots={
                        "qdata": SlotSpan(offset=start * self.shape[1], shape=(end - start, self.shape[1])),
                        "scale": SlotSpan(offset=start, shape=(end - start, 1)),
                    },
                    metadata={"dtype": self.dtype},
                )

            def dequantize(self) -> torch.Tensor:
                return self.qdata.to(self.dtype) * self.scale.to(self.dtype)

        weight = _NonDirectWeight(
            torch.randint(-4, 5, (16, 64), dtype=torch.int8),
            torch.ones((16, 1), dtype=torch.float32),
            torch.bfloat16,
        )
        tensors, metadata = weight.as_storage()
        entry = QuantizedCheckpointTensor(_NonDirectWeight, tensors, metadata)
        assert entry.active_type is _NonDirectWeight

        rebuilt = QuantizedCheckpointTensor(
            _NonDirectWeight, entry.storage, entry.metadata, active_type=entry.active_type
        )
        assert rebuilt == entry
        narrowed = entry.narrow(0, 4, 8)
        assert narrowed.shape == (8, 64)
        assert narrowed.active_type is _NonDirectWeight


