"""End-to-end integration tests for CheckpointManifest, FileTensor, PinManager, and ExpertSlabPool."""

import errno
import gc
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

import piper_offload.file_tensor as file_tensor_module
import piper_offload.pin_manager as pin_module
from piper_offload import (
    CheckpointManifest,
    DeviceTransferContext,
    ExpertSlabPool,
    FileTensor,
    GgufEntry,
    PinManager,
    SlotSchema,
    Uint8DualArena,
    transfer_,
)
from piper_offload._direct_io import DirectFileReader, FileSource
from piper_offload.pin_manager import TransferLease
from tests.test_checkpoint import _write as _write_safetensors
from tests.test_checkpoint import _write_index
from tests.test_pin_manager import FakeBackend

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
POSIX_SYMLINK = pytest.mark.skipif(sys.platform == "win32", reason="POSIX relative symlink layout")
_GGUF_WEIGHTS_FIXTURE = Path(__file__).with_name("fixtures") / "gguf" / "weights.gguf"
_DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]


@contextmanager
def _isolated_pin_manager(monkeypatch: pytest.MonkeyPatch, manager: PinManager) -> Generator[PinManager]:
    monkeypatch.setattr(pin_module, "host_pin_manager", manager)
    try:
        yield manager
    finally:
        manager.clear()


def _make_pin_manager(device_name: str, *, max_pinned_bytes: int = 64 * 1024 * 1024) -> PinManager:
    if device_name == "cuda":
        return PinManager(max_pinned_bytes=max_pinned_bytes, max_private_bytes=0)
    return PinManager(max_pinned_bytes=max_pinned_bytes, max_private_bytes=0, backend=FakeBackend())


def _install_read_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    reads: list[tuple[int, int]] = []
    orig_read_exact = file_tensor_module._read_opened_exact
    orig_read_into = DirectFileReader.read_into
    orig_read_aligned = DirectFileReader.read_aligned

    def spy_read_exact(handle, file_offset: int, target: memoryview) -> None:
        reads.append((file_offset, len(target)))
        orig_read_exact(handle, file_offset, target)

    def spy_read_into(self, requests):
        for req in requests:
            reads.append((req.source.offset, req.source.length))
        return orig_read_into(self, requests)

    def spy_read_aligned(
        self: DirectFileReader,
        file: FileSource,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        destination: memoryview,
    ) -> int:
        reads.append((aligned_offset, aligned_length))
        return orig_read_aligned(self, file, aligned_offset, aligned_length, min_required_bytes, destination)

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", spy_read_exact)
    monkeypatch.setattr(pin_module, "_read_opened_exact", spy_read_exact)
    monkeypatch.setattr(DirectFileReader, "read_into", spy_read_into)
    monkeypatch.setattr(DirectFileReader, "read_aligned", spy_read_aligned)
    return reads


def _open_manifest_assert_no_handles(path: Path, monkeypatch: pytest.MonkeyPatch) -> CheckpointManifest:
    if hasattr(os, "O_NONBLOCK"):
        opened_fds: list[int] = []
        closed_fds: set[int] = set()
        wrapped_streams: list[object] = []
        orig_open, orig_close, orig_fdopen = os.open, os.close, os.fdopen

        def tracking_os_open(p, flags, *args, **kwargs):
            fd = orig_open(p, flags, *args, **kwargs)
            opened_fds.append(fd)
            return fd

        def tracking_os_close(fd: int) -> None:
            closed_fds.add(fd)
            orig_close(fd)

        def tracking_os_fdopen(fd: int, *args, **kwargs):
            stream = orig_fdopen(fd, *args, **kwargs)
            wrapped_streams.append(stream)
            return stream

        with monkeypatch.context() as patch:
            patch.setattr(os, "open", tracking_os_open)
            patch.setattr(os, "close", tracking_os_close)
            patch.setattr(os, "fdopen", tracking_os_fdopen)
            manifest = CheckpointManifest.open(path)

        assert len(opened_fds) >= 1
        assert len(wrapped_streams) == len(opened_fds)
        assert all(getattr(stream, "closed", False) for stream in wrapped_streams)
        for fd in set(opened_fds):
            if fd not in closed_fds:
                with pytest.raises(OSError) as exc_info:  # noqa: PT011 - asserted via errno.EBADF
                    os.fstat(fd)
                assert exc_info.value.errno == errno.EBADF
        return manifest

    opened_files: list[object] = []
    orig_path_open = Path.open

    def tracking_open(self: Path, *args, **kwargs):
        handle = orig_path_open(self, *args, **kwargs)
        opened_files.append(handle)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", tracking_open)
        manifest = CheckpointManifest.open(path)

    assert len(opened_files) >= 1
    assert all(getattr(handle, "closed", False) for handle in opened_files)
    return manifest


def _assert_exact_transfer(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype is expected.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _transfer_entries(
    entries: dict[str, FileTensor],
    expected: dict[str, torch.Tensor],
    device: torch.device,
    *,
    non_blocking: bool,
) -> dict[str, torch.Tensor]:
    outputs: dict[str, torch.Tensor] = {}
    for name, ft in entries.items():
        dst = torch.empty(expected[name].shape, dtype=expected[name].dtype, device=device)
        transfer_(dst, ft, non_blocking=non_blocking)
        outputs[name] = dst
    return outputs


def _finish_transfer_lease(lease: TransferLease, device: torch.device) -> None:
    if device.type == "cuda":
        lease.finish()
    else:
        lease.close()


@contextmanager
def _strict_no_cuda_sync() -> Generator[None]:
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _write_unaligned_single_safetensors(path: Path) -> dict[str, torch.Tensor]:
    tensors = {
        "pad": torch.tensor([9], dtype=torch.uint8),
        "weight": (torch.arange(4096, dtype=torch.float32) * 0.25 - 10.0).reshape(64, 64),
        "scalar": torch.tensor(3.25, dtype=torch.bfloat16),
        "empty": torch.empty((0, 4), dtype=torch.float16),
    }
    _write_safetensors(path, tensors, {"format": "pt"})
    return tensors


@pytest.mark.parametrize("device_name", _DEVICES)
def test_single_safetensors_manifest_pin_manager_and_transfer_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_name: str,
) -> None:
    ckpt = tmp_path / "single.safetensors"
    tensors = _write_unaligned_single_safetensors(ckpt)
    manifest = _open_manifest_assert_no_handles(ckpt, monkeypatch)

    selected_names = ("weight", "scalar", "empty")
    entries: dict[str, FileTensor] = {}
    for name in selected_names:
        entry = manifest[name]
        assert isinstance(entry, FileTensor)
        entries[name] = entry

    # Leading 1-byte "pad" tensor forces an odd, non-page-aligned offset (head_pad != 0).
    assert entries["weight"].slice.offset % 4096 != 0
    assert entries["weight"].slice.offset % 4 != 0
    assert entries["scalar"].slice.offset % 4096 != 0

    device = torch.device(device_name)
    non_blocking = device.type == "cuda"
    reads = _install_read_spy(monkeypatch)
    fts = list(entries.values())

    with _isolated_pin_manager(monkeypatch, _make_pin_manager(device_name)) as pm:
        with pm.acquire(fts, pin=True) as lease:
            assert lease.registered_bytes == entries["weight"].nbytes + entries["scalar"].nbytes
            assert pm.stats.registrations == 2
            assert len(reads) == 2
            outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
            if non_blocking:
                torch.cuda.synchronize(device)
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])

        # pin=False and TransferLease reuse warm Tier 2a slabs with zero new registrations or reads.
        reads.clear()
        with pm.acquire(fts, pin=False) as warm_lease:
            assert warm_lease.registered_bytes == entries["weight"].nbytes + entries["scalar"].nbytes
            assert pm.stats.registrations == 2
            assert reads == []

        tlease = TransferLease()
        tlease.start(pm, fts, device)
        assert tlease.open
        assert pm.stats.active_leases == 1
        assert pm.stats.registrations == 2
        outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
        _finish_transfer_lease(tlease, device)
        assert not tlease.open
        assert pm.stats.active_leases == 0
        assert reads == []
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])

    # Uncached pin=False / TransferLease works cleanly when pinning is disabled.
    reads.clear()
    with _isolated_pin_manager(monkeypatch, PinManager(max_pinned_bytes=0, max_private_bytes=0)) as unpinned:
        tlease = TransferLease()
        tlease.start(unpinned, fts, device)
        outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
        _finish_transfer_lease(tlease, device)
        assert unpinned.stats.registrations == 0
        assert unpinned.stats.active_leases == 0
        assert len(reads) == 2
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])


def test_single_safetensors_manifest_releases_handles_for_os_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig = tmp_path / "model.safetensors"
    repl = tmp_path / "replacement.safetensors"
    base = torch.arange(32, dtype=torch.float32)
    _write_safetensors(orig, {"w": base})
    _write_safetensors(repl, {"w": base + 100.0})
    assert orig.stat().st_size == repl.stat().st_size

    manifest = _open_manifest_assert_no_handles(orig, monkeypatch)
    entry = manifest["w"]
    assert isinstance(entry, FileTensor)

    # Replacing immediately succeeds because CheckpointManifest retains zero OS handles.
    repl.replace(orig)
    with _isolated_pin_manager(monkeypatch, PinManager(max_pinned_bytes=0, max_private_bytes=0)):
        dst = torch.empty_like(base)
        with pytest.raises(OSError, match="changed since FileRef was captured"):
            transfer_(dst, entry, non_blocking=False)


def _create_hf_hub_sharded_checkpoint(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, torch.Tensor]]:
    blobs = tmp_path / "cache" / "blobs"
    snapshot = tmp_path / "cache" / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)

    blob_s1 = blobs / "1111aaaa"
    blob_s2 = blobs / "2222bbbb"
    blob_idx = blobs / "3333cccc"

    tensors = {
        "layer.0.weight": (torch.arange(512, dtype=torch.float32) - 5.0).reshape(16, 32),
        "layer.1.weight": torch.arange(512, dtype=torch.bfloat16).reshape(32, 16),
        "layer.1.bias": torch.linspace(-2.0, 2.0, 32, dtype=torch.float32),
    }
    _write_safetensors(
        blob_s1,
        {"pad": torch.tensor([1], dtype=torch.uint8), "layer.0.weight": tensors["layer.0.weight"]},
        {"format": "pt", "shard": "1"},
    )
    _write_safetensors(
        blob_s2,
        {"layer.1.weight": tensors["layer.1.weight"], "layer.1.bias": tensors["layer.1.bias"]},
        {"format": "pt", "shard": "2"},
    )
    _write_index(
        blob_idx,
        {
            "layer.0.weight": "model-00001-of-00002.safetensors",
            "layer.1.weight": "model-00002-of-00002.safetensors",
            "layer.1.bias": "model-00002-of-00002.safetensors",
        },
    )

    snapshot_idx = snapshot / "model.safetensors.index.json"
    (snapshot / "model-00001-of-00002.safetensors").symlink_to(Path("../../blobs/1111aaaa"))
    (snapshot / "model-00002-of-00002.safetensors").symlink_to(Path("../../blobs/2222bbbb"))
    snapshot_idx.symlink_to(Path("../../blobs/3333cccc"))
    return snapshot_idx, blob_s1, blob_s2, tensors


@POSIX_SYMLINK
@pytest.mark.parametrize("device_name", _DEVICES)
def test_sharded_hf_hub_symlink_manifest_pin_manager_and_transfer_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_name: str,
) -> None:
    snapshot_idx, blob_s1, blob_s2, tensors = _create_hf_hub_sharded_checkpoint(tmp_path)
    manifest = _open_manifest_assert_no_handles(snapshot_idx, monkeypatch)

    entries: dict[str, FileTensor] = {}
    for name in tensors:
        entry = manifest[name]
        assert isinstance(entry, FileTensor)
        entries[name] = entry
    assert entries["layer.0.weight"].file_ref.path == blob_s1.resolve()
    assert entries["layer.1.weight"].file_ref.path == blob_s2.resolve()
    assert entries["layer.0.weight"].slice.offset % 4 != 0

    device = torch.device(device_name)
    non_blocking = device.type == "cuda"
    reads = _install_read_spy(monkeypatch)
    fts = list(entries.values())

    with _isolated_pin_manager(monkeypatch, _make_pin_manager(device_name)) as pm:
        with pm.acquire(fts, pin=True) as lease:
            assert lease.registered_bytes == sum(ft.nbytes for ft in fts)
            assert pm.stats.registrations == 3
            assert len(reads) == 3
            outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
            if non_blocking:
                torch.cuda.synchronize(device)
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])

        reads.clear()
        tlease = TransferLease()
        tlease.start(pm, fts, device)
        outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
        _finish_transfer_lease(tlease, device)
        assert not tlease.open
        assert pm.stats.active_leases == 0
        assert reads == []
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])

    reads.clear()
    with _isolated_pin_manager(monkeypatch, PinManager(max_pinned_bytes=0, max_private_bytes=0)) as unpinned:
        tlease = TransferLease()
        tlease.start(unpinned, fts, device)
        outputs = _transfer_entries(entries, tensors, device, non_blocking=non_blocking)
        _finish_transfer_lease(tlease, device)
        assert unpinned.stats.registrations == 0
        assert len(reads) == 3
        for name, out in outputs.items():
            _assert_exact_transfer(out, tensors[name])


def _prepare_gguf_slices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, FileTensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    gguf_path = tmp_path / "weights.gguf"
    gguf_path.write_bytes(_GGUF_WEIGHTS_FIXTURE.read_bytes())
    manifest = _open_manifest_assert_no_handles(gguf_path, monkeypatch)

    weight = manifest["weight"]
    bias = manifest["bias"]
    assert isinstance(weight, GgufEntry)
    assert isinstance(bias, FileTensor)

    expected_packed = weight.read_cpu().as_tensor()
    expected_bias = bias.read_cpu()

    row_ranges = ((0, 16), (16, 48), (48, 64))
    bias_ranges = ((0, 16), (16, 32), (48, 64))
    experts = [
        {
            "qweight": weight.slice_rows(r0, r1).data,
            "bias": bias.slice_dim0(b0, b1),
        }
        for (r0, r1), (b0, b1) in zip(row_ranges, bias_ranges, strict=True)
    ]
    expected = [
        (expected_packed[r0:r1].contiguous(), expected_bias[b0:b1].contiguous())
        for (r0, r1), (b0, b1) in zip(row_ranges, bias_ranges, strict=True)
    ]
    return experts, expected


def _assert_gguf_wave_matches(wave, expected: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for eid in wave.expert_ids:
        slot = int(wave.expert_to_slot[eid].item())
        assert slot >= 0
        exp_packed, exp_bias = expected[eid]
        flat_len = exp_packed.numel()
        actual_packed = wave.arena_views["qweight"][slot, :flat_len].cpu()
        actual_bias = wave.side_views["bias"][slot].cpu()
        torch.testing.assert_close(actual_packed, exp_packed.reshape(-1), rtol=0, atol=0)
        torch.testing.assert_close(actual_bias, exp_bias, rtol=0, atol=0)


@pytest.mark.parametrize("device_name", _DEVICES)
def test_gguf_manifest_slice_rows_pin_manager_and_transfer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_name: str,
) -> None:
    experts, expected = _prepare_gguf_slices(tmp_path, monkeypatch)
    device = torch.device(device_name)
    non_blocking = device.type == "cuda"
    reads = _install_read_spy(monkeypatch)

    with _isolated_pin_manager(monkeypatch, _make_pin_manager(device_name)) as pm:
        slice0 = experts[0]["qweight"]
        slice1 = experts[1]["qweight"]
        with pm.acquire([slice0, slice1], pin=True) as lease:
            assert lease.registered_bytes == slice0.nbytes + slice1.nbytes
            assert len(reads) == 2
            dst0 = torch.empty(slice0.shape, dtype=torch.uint8, device=device)
            dst1 = torch.empty(slice1.shape, dtype=torch.uint8, device=device)
            transfer_(dst0, slice0, non_blocking=non_blocking)
            transfer_(dst1, slice1, non_blocking=non_blocking)
            if non_blocking:
                torch.cuda.synchronize(device)
        _assert_exact_transfer(dst0, expected[0][0])
        _assert_exact_transfer(dst1, expected[1][0])


@pytest.mark.parametrize("device_name", _DEVICES)
def test_gguf_manifest_slice_rows_expert_slab_pool_lazy_waves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_name: str,
) -> None:
    experts, expected = _prepare_gguf_slices(tmp_path, monkeypatch)
    device = torch.device(device_name)
    reads = _install_read_spy(monkeypatch)
    schema = SlotSchema({"qweight": expected[1][0].numel()}, {"bias": (torch.float32, (16,))})

    pm = _make_pin_manager(device_name)
    transfer_ctx = DeviceTransferContext("cuda") if device_name == "cuda" else None
    try:
        with (
            Uint8DualArena(8192, device=device_name, alignment=256) as arena,
            ExpertSlabPool(arena, schema, max_slots=3, transfer_context=transfer_ctx, pin_manager=pm) as pool,
        ):
            pool.register_group("gguf_moe", experts)
            assert reads == []

            with pool.waves("gguf_moe", [0], bypass=(device_name == "cuda")) as waves:
                wave0 = next(waves)
                if device_name == "cuda":
                    torch.cuda.synchronize(device)
                _assert_gguf_wave_matches(wave0, expected)
            assert reads == [
                (experts[0]["qweight"].slice.offset, experts[0]["qweight"].nbytes),
                (experts[0]["bias"].slice.offset, experts[0]["bias"].nbytes),
            ]

            reads.clear()
            with pool.waves("gguf_moe", [1, 2], bypass=False) as waves:
                for wave in waves:
                    if device_name == "cuda":
                        torch.cuda.synchronize(device)
                    _assert_gguf_wave_matches(wave, expected)
            assert sorted(reads) == sorted([
                (experts[1]["qweight"].slice.offset, experts[1]["qweight"].nbytes),
                (experts[1]["bias"].slice.offset, experts[1]["bias"].nbytes),
                (experts[2]["qweight"].slice.offset, experts[2]["qweight"].nbytes),
                (experts[2]["bias"].slice.offset, experts[2]["bias"].nbytes),
            ])

            # Warm resident hit performs zero disk reads.
            reads.clear()
            with pool.waves("gguf_moe", [1, 2], bypass=False) as waves:
                hit_wave = next(waves)
                assert hit_wave.is_hit_wave
                if device_name == "cuda":
                    torch.cuda.synchronize(device)
                _assert_gguf_wave_matches(hit_wave, expected)
            assert reads == []
        assert pm.stats.active_leases == 0
    finally:
        if transfer_ctx is not None:
            transfer_ctx.close()
        pm.clear()


def _setup_forced_buffered_fallback(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    device: torch.device,
    medium: torch.Tensor,
    large: torch.Tensor,
) -> tuple[PinManager, list[tuple[int, int]], torch.Tensor, torch.Tensor]:
    buffered_reads: list[tuple[int, int]] = []
    orig_read_exact = file_tensor_module._read_opened_exact

    def spy_read_exact(handle, file_offset: int, target: memoryview) -> None:
        buffered_reads.append((file_offset, len(target)))
        orig_read_exact(handle, file_offset, target)

    def forbid_direct(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("DirectFileReader must not run on forced buffered fallback")

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", spy_read_exact)
    monkeypatch.setattr(pin_module, "_read_opened_exact", spy_read_exact)
    monkeypatch.setattr(DirectFileReader, "read_into", forbid_direct)
    monkeypatch.setattr(DirectFileReader, "read_aligned", forbid_direct)

    if mode == "zero_pin_budget":
        pm = PinManager(max_pinned_bytes=0, max_private_bytes=0)
    elif mode == "pin_false_no_bounce":
        pm = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0, bounce_slots=0)
    else:
        pm = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0, bounce_slots=2)

    if mode == "strided_destination":
        dst_med = torch.full((256, 256), -999.0, dtype=medium.dtype, device=device).T
        dst_large = torch.full((1024, 512), -999.0, dtype=large.dtype, device=device).T
        assert not dst_med.is_contiguous() and not dst_large.is_contiguous()
    else:
        dst_med = torch.full(medium.shape, -999.0, dtype=medium.dtype, device=device)
        dst_large = torch.full(large.shape, -999.0, dtype=large.dtype, device=device)
    return pm, buffered_reads, dst_med, dst_large


@CUDA
@pytest.mark.parametrize("mode", ["zero_pin_budget", "pin_false_no_bounce", "strided_destination"])
def test_cuda_delayed_stream_async_buffered_fallback_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    ckpt = tmp_path / f"delayed_{mode}.safetensors"
    medium = (torch.arange(256 * 256, dtype=torch.float32) * 0.125 - 500.0).reshape(256, 256)
    large = (torch.arange(512 * 1024, dtype=torch.float32) * 0.0625 + 3.0).reshape(512, 1024)
    _write_safetensors(
        ckpt,
        {"pad": torch.tensor([3], dtype=torch.uint8), "medium": medium, "large": large},
    )
    manifest = _open_manifest_assert_no_handles(ckpt, monkeypatch)
    ft_med = manifest["medium"]
    ft_large = manifest["large"]
    assert isinstance(ft_med, FileTensor)
    assert isinstance(ft_large, FileTensor)
    assert ft_med.slice.offset % 4096 != 0 and ft_med.slice.offset % 4 != 0

    device = torch.device("cuda")
    pm, buffered_reads, dst_med, dst_large = _setup_forced_buffered_fallback(mode, monkeypatch, device, medium, large)
    stream = torch.cuda.Stream(device=device)
    delay_a = torch.randn((1024, 1024), device=device, dtype=torch.float32)
    delay_b = torch.randn((1024, 1024), device=device, dtype=torch.float32)

    with _isolated_pin_manager(monkeypatch, pm):
        tlease = TransferLease()
        tlease.start(pm, [ft_med, ft_large], device)
        torch.cuda.synchronize(device)
        with torch.cuda.stream(stream):
            for _ in range(8):
                delay_a = delay_a @ delay_b
            with _strict_no_cuda_sync():
                transfer_(dst_med, ft_med, non_blocking=True)
                transfer_(dst_large, ft_large, non_blocking=True)
        # Immediately collect and churn host memory before stream completion to catch UAF races.
        gc.collect()
        poison = [torch.full((512 * 1024,), 0xA5, dtype=torch.uint8) for _ in range(6)]
        del poison
        tlease.finish()

        assert not tlease.open
        assert pm.stats.registrations == 0
        assert pm.stats.bounce_bytes == 0
        assert pm.stats.active_leases == 0
        assert len(buffered_reads) == 2
        _assert_exact_transfer(dst_med, medium)
        _assert_exact_transfer(dst_large, large)
