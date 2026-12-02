"""Unit and integration tests for single-process LocalRelayGroup / LocalRelay."""

from __future__ import annotations

import gc
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import torch

from piper_offload import _host_region, _transfer_priority
from piper_offload._host_registration import RuntimeHostRegistration
from piper_offload._relay_ipc import LocalPeerArena, LocalPeerRuntime, load_local_peer_runtime, open_local_peer_arena
from piper_offload._relay_signal import ThreadControlHub
from piper_offload.communication import LocalRelay, LocalRelayGroup
from tests.conftest import Interrupt

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP device required")
DEVICES = ("cpu", pytest.param("cuda", marks=CUDA))
REDUCTION_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
COPY_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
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


class _CountingRegistration(RuntimeHostRegistration):
    def __init__(self, *, allow_register: bool = True) -> None:
        super().__init__()
        self.allow_register = allow_register
        self.register_calls = 0
        self.unregister_calls = 0
        self.active_pins: set[int] = set()

    def register(self, pointer: int, size: int) -> bool:
        self.register_calls += 1
        if not self.allow_register:
            return False
        ok = super().register(pointer, size)
        if ok:
            self.active_pins.add(pointer)
        return ok

    def unregister(self, pointer: int) -> None:
        self.unregister_calls += 1
        try:
            super().unregister(pointer)
        finally:
            self.active_pins.discard(pointer)


def _run_ranks[T](group: LocalRelayGroup, fn: Callable[[LocalRelay], T]) -> list[T]:
    """Run ``fn(rank)`` concurrently across all ranks in ``group`` and return ordered results."""
    if group.world_size == 1:
        return [fn(group[0])]
    with ThreadPoolExecutor(max_workers=group.world_size) as pool:
        futures = [pool.submit(fn, rank) for rank in group]
        results: list[T] = []
        first_error: BaseException | None = None
        for fut in futures:
            try:
                results.append(fut.result())
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                    group.abort()
        if first_error is not None:
            raise first_error
        return results


def _fp32_sum_in_order(tensors: list[torch.Tensor]) -> torch.Tensor:
    acc = tensors[0].to(torch.float32).clone()
    for t in tensors[1:]:
        acc.add_(t.to(torch.float32))
    return acc.to(tensors[0].dtype)


def _sample_tensor(seed: int, shape: tuple[int, ...], dtype: torch.dtype, device: str) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    numel = 1
    for dim in shape:
        numel *= dim
    if dtype is torch.bool:
        raw = torch.randint(0, 2, shape, generator=gen, dtype=torch.bool)
    elif dtype.is_complex:
        real_dtype = torch.float32 if dtype is torch.complex64 else torch.float64
        re = torch.randn(shape, generator=gen, dtype=real_dtype)
        im = torch.randn(shape, generator=gen, dtype=real_dtype)
        raw = torch.complex(re, im)
    elif dtype.is_floating_point:
        raw = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(dtype)
    else:
        lo = 0 if dtype is torch.uint8 else -64
        hi = 255 if dtype is torch.uint8 else 64
        raw = torch.randint(lo, hi, shape, generator=gen, dtype=dtype)
    return raw.to(device)


class TestLocalRelayLifecycle:
    def test_constructor_validation_and_introspection(self) -> None:
        with pytest.raises(ValueError, match="world_size"):
            LocalRelayGroup(0)
        with pytest.raises(ValueError, match="world_size"):
            LocalRelayGroup(-1)
        with pytest.raises(ValueError, match="world_size"):
            LocalRelayGroup(True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="p2p"):
            LocalRelayGroup(2, p2p=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="timeout"):
            LocalRelayGroup(2, timeout=timedelta(0))
        with pytest.raises(ValueError, match="timeout"):
            LocalRelayGroup(2, timeout=timedelta(seconds=-1))
        with pytest.raises(ValueError, match="staging_bytes"):
            LocalRelayGroup(2, staging_bytes=32)
        with pytest.raises(ValueError, match="staging_bytes"):
            LocalRelayGroup(2, staging_bytes=17)

        probe_dev = torch.device("cuda", 0)
        before_active = _transfer_priority.should_yield(probe_dev)
        with LocalRelayGroup(3, staging_bytes=4096, p2p=False) as group:
            assert len(group) == 3
            assert group.world_size == 3
            assert group.staging_bytes == 4096
            assert group.p2p is False
            assert not group.broken
            assert not group.closed
            assert tuple(group) == group.ranks
            assert [r.rank for r in group] == [0, 1, 2]
            assert all(r.world_size == 3 for r in group)
            assert _transfer_priority.should_yield(probe_dev)
            with pytest.raises(TypeError, match="int"):
                _ = group[True]  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="int"):
                _ = group[:1]  # type: ignore[index]
        assert group.closed
        assert _transfer_priority.should_yield(probe_dev) == before_active
        group.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            group[0].barrier()

    @pytest.mark.parametrize("device", DEVICES)
    def test_world_size_one_all_collectives(self, device: str, monkeypatch: pytest.MonkeyPatch) -> None:
        backend = _CountingRegistration(allow_register=True)
        monkeypatch.setattr(_host_region, "_DEFAULT_HOST_REGISTRATION", backend)
        probe_dev = torch.device("cuda", 0)
        before_active = _transfer_priority.should_yield(probe_dev)
        with LocalRelayGroup(1, staging_bytes=4096) as group:
            assert _transfer_priority.should_yield(probe_dev) == before_active
            assert group._buffer.numel() == 0
            rank = group[0]
            rank.barrier()

            src = _sample_tensor(1, (4, 8), torch.bfloat16, device)
            bcast = src.clone()
            rank.broadcast(bcast, root=0)
            assert torch.equal(bcast, src)

            scat_out = torch.empty_like(src)
            rank.scatter(scat_out, [src], root=0)
            assert torch.equal(scat_out, src)
            rank.scatter(scat_out, [scat_out], root=0)  # exact alias
            assert torch.equal(scat_out, src)

            ag_list = [torch.empty_like(src)]
            rank.all_gather(ag_list, src)
            assert torch.equal(ag_list[0], src)

            ag_single = torch.empty_like(src)
            rank.all_gather_into_tensor(ag_single, src)
            assert torch.equal(ag_single, src)

            rs_list_out = torch.empty_like(src)
            rank.reduce_scatter(rs_list_out, [src])
            assert torch.equal(rs_list_out, src)

            rs_single_out = torch.empty_like(src)
            rank.reduce_scatter_tensor(rs_single_out, src)
            assert torch.equal(rs_single_out, src)

            ar = src.clone()
            rank.all_reduce(ar)
            assert torch.equal(ar, src)

            a2a_out = torch.empty_like(src)
            rank.all_to_all([a2a_out], [src])
            assert torch.equal(a2a_out, src)

            a2a_single_out = torch.empty_like(src)
            rank.all_to_all_single(a2a_single_out, src, [4], [4])
            assert torch.equal(a2a_single_out, src)
            assert backend.register_calls == 0


class TestLocalRelayCollectives:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_broadcast_scatter_and_barrier_chunked(self, device: str, world_size: int) -> None:
        # Small staging buffer forces multi-chunk pipelining across lanes.
        with LocalRelayGroup(world_size, staging_bytes=2048, p2p=False) as group:
            _run_ranks(group, lambda r: r.barrier())

            for dtype in (torch.float32, torch.bfloat16, torch.int64, torch.uint8, torch.bool, torch.complex64):
                expected = _sample_tensor(10 + world_size, (513,), dtype, device)
                root = world_size - 1

                def do_bcast(r: LocalRelay, exp: torch.Tensor = expected, rt: int = root) -> torch.Tensor:
                    buf = exp.clone() if r.rank == rt else torch.zeros_like(exp)
                    r.broadcast(buf, root=rt)
                    return buf

                outs = _run_ranks(group, do_bcast)
                for out in outs:
                    assert torch.equal(out, expected)

            # Empty 0-element broadcast succeeds cleanly.
            empty = torch.empty((0, 4), dtype=torch.float32, device=device)
            _run_ranks(group, lambda r: r.broadcast(empty.clone(), root=0))

            # Scatter (including exact own-slice alias on root).
            chunks = [_sample_tensor(100 + i, (401,), torch.float16, device) for i in range(world_size)]
            root = world_size - 1

            def do_scatter(r: LocalRelay) -> torch.Tensor:
                if r.rank == root:
                    out = chunks[root].clone()
                    inputs = [out if i == root else chunks[i] for i in range(world_size)]
                    r.scatter(out, inputs, root=root)
                    return out
                out = torch.empty_like(chunks[0])
                r.scatter(out, None, root=root)
                return out

            scattered = _run_ranks(group, do_scatter)
            for i, out in enumerate(scattered):
                assert torch.equal(out, chunks[i])

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_all_gather_list_single_alias_and_coalesced(self, device: str, world_size: int) -> None:
        with LocalRelayGroup(world_size, staging_bytes=2048, p2p=False) as group:
            inputs = [_sample_tensor(200 + i, (7, 61), torch.bfloat16, device) for i in range(world_size)]

            # 1. List form.
            def do_list(r: LocalRelay) -> list[torch.Tensor]:
                outs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
                r.all_gather(outs, inputs[r.rank])
                return outs

            for per_rank in _run_ranks(group, do_list):
                for i, t in enumerate(per_rank):
                    assert torch.equal(t, inputs[i])

            # 2. Single-buffer form with exact own-rank slice aliasing.
            expected_flat = torch.cat([t.reshape(-1) for t in inputs], dim=0)

            def do_single_alias(r: LocalRelay) -> torch.Tensor:
                out = torch.empty((world_size, inputs[0].numel()), dtype=inputs[0].dtype, device=device)
                out[r.rank].copy_(inputs[r.rank].reshape(-1))
                r.all_gather_into_tensor(out, out[r.rank])
                return out.reshape(-1)

            for out in _run_ranks(group, do_single_alias):
                assert torch.equal(out, expected_flat)

            # 3. Coalesced mixed-dtype form.
            a_in = [_sample_tensor(300 + i, (133,), torch.float32, device) for i in range(world_size)]
            b_in = [_sample_tensor(400 + i, (257,), torch.uint8, device) for i in range(world_size)]
            c_in = [_sample_tensor(500 + i, (0,), torch.int16, device) for i in range(world_size)]

            def do_coalesced(r: LocalRelay) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                oa = torch.empty(world_size * a_in[0].numel(), dtype=a_in[0].dtype, device=device)
                ob = torch.empty(world_size * b_in[0].numel(), dtype=b_in[0].dtype, device=device)
                oc = torch.empty(0, dtype=c_in[0].dtype, device=device)
                r.all_gather_coalesced([oa, ob, oc], [a_in[r.rank], b_in[r.rank], c_in[r.rank]])
                return oa, ob, oc

            for oa, ob, oc in _run_ranks(group, do_coalesced):
                assert torch.equal(oa, torch.cat(a_in))
                assert torch.equal(ob, torch.cat(b_in))
                assert oc.numel() == 0

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype", REDUCTION_DTYPES)
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_all_reduce_and_reduce_scatter_fp32_parity(
        self, device: str, dtype: torch.dtype, world_size: int
    ) -> None:
        with LocalRelayGroup(world_size, staging_bytes=2048, p2p=False) as group:
            # 1. All-reduce (multi-chunk direct path).
            src = [_sample_tensor(600 + i, (509,), dtype, device) for i in range(world_size)]
            expected = _fp32_sum_in_order(src)

            def do_ar(r: LocalRelay) -> torch.Tensor:
                buf = src[r.rank].clone()
                r.all_reduce(buf)
                return buf

            for out in _run_ranks(group, do_ar):
                assert torch.equal(out, expected)

            # 2. Coalesced all-reduce across mixed reduction dtypes.
            f32_src = [_sample_tensor(700 + i, (191,), torch.float32, device) for i in range(world_size)]
            bf16_src = [_sample_tensor(800 + i, (317,), torch.bfloat16, device) for i in range(world_size)]
            exp_f32 = _fp32_sum_in_order(f32_src)
            exp_bf16 = _fp32_sum_in_order(bf16_src)

            def do_ar_coal(r: LocalRelay) -> tuple[torch.Tensor, torch.Tensor]:
                a = f32_src[r.rank].clone()
                b = bf16_src[r.rank].clone()
                r.all_reduce_coalesced([a, b])
                return a, b

            for a, b in _run_ranks(group, do_ar_coal):
                assert torch.equal(a, exp_f32)
                assert torch.equal(b, exp_bf16)

            # 3. Reduce-scatter (single-buffer with own-slice alias + list form).
            per_rank_chunks = [
                [_sample_tensor(900 + r * 10 + j, (211,), dtype, device) for j in range(world_size)]
                for r in range(world_size)
            ]
            expected_rs = [
                _fp32_sum_in_order([per_rank_chunks[r][owner] for r in range(world_size)])
                for owner in range(world_size)
            ]

            def do_rs_tensor(r: LocalRelay) -> torch.Tensor:
                stacked = torch.stack(per_rank_chunks[r.rank], dim=0).contiguous()
                out = stacked[r.rank]
                r.reduce_scatter_tensor(out, stacked)
                return out

            for owner, out in enumerate(_run_ranks(group, do_rs_tensor)):
                assert torch.equal(out, expected_rs[owner])

            def do_rs_list(r: LocalRelay) -> torch.Tensor:
                out = torch.empty_like(per_rank_chunks[0][0])
                r.reduce_scatter(out, per_rank_chunks[r.rank])
                return out

            for owner, out in enumerate(_run_ranks(group, do_rs_list)):
                assert torch.equal(out, expected_rs[owner])

    @pytest.mark.parametrize("device", DEVICES)
    def test_reduce_scatter_serial_fallback(self, device: str) -> None:
        # (4, 384) yields 32-byte slots so sub_cap == 0 -> exercises _reduce_scatter_serial.
        world_size = 4
        with LocalRelayGroup(world_size, staging_bytes=384, p2p=False) as group:
            per_rank = [
                [_sample_tensor(1050 + r * 10 + j, (67,), torch.bfloat16, device) for j in range(world_size)]
                for r in range(world_size)
            ]
            expected = [
                _fp32_sum_in_order([per_rank[r][owner] for r in range(world_size)])
                for owner in range(world_size)
            ]

            def do_rs(r: LocalRelay) -> torch.Tensor:
                out = torch.empty_like(per_rank[0][0])
                r.reduce_scatter(out, per_rank[r.rank])
                return out

            for owner, out in enumerate(_run_ranks(group, do_rs)):
                assert torch.equal(out, expected[owner])

    @pytest.mark.parametrize("device", DEVICES)
    def test_all_reduce_three_ranks_uses_reduce_scatter_path(self, device: str) -> None:
        # >= 256 KiB total payload triggers the 2*(W-1)/W reduce-scatter + all-gather algorithm.
        world_size = 3
        numel = (256 * 1024) // 2 + 37
        with LocalRelayGroup(world_size, staging_bytes=64 * 1024, p2p=False) as group:
            src = [_sample_tensor(1100 + i, (numel,), torch.bfloat16, device) for i in range(world_size)]
            expected = _fp32_sum_in_order(src)

            def do_ar(r: LocalRelay) -> torch.Tensor:
                buf = src[r.rank].clone()
                r.all_reduce(buf)
                return buf

            for out in _run_ranks(group, do_ar):
                assert torch.equal(out, expected)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize(
        ("world_size", "staging_bytes"),
        [(2, 2048), (3, 2048), (4, 384)],
    )
    def test_all_to_all_equal_and_unequal_splits_packed_and_serial(
        self, device: str, world_size: int, staging_bytes: int
    ) -> None:
        # (4, 384) yields 32-byte slots so sub_cap == 0 and exercises the serial fallback.
        with LocalRelayGroup(world_size, staging_bytes=staging_bytes, p2p=False) as group:
            # Uneven routing matrix (simulating MoE EP token routing, including 0-token pairs).
            splits = [
                [0 if (src == 0 and dst == world_size - 1) else (src * 3 + dst * 2 + 1) for dst in range(world_size)]
                for src in range(world_size)
            ]
            cols = 13
            sent = [
                [
                    _sample_tensor(1200 + src * 10 + dst, (splits[src][dst], cols), torch.bfloat16, device)
                    for dst in range(world_size)
                ]
                for src in range(world_size)
            ]

            def do_single(r: LocalRelay) -> torch.Tensor:
                in_splits = splits[r.rank]
                out_splits = [splits[src][r.rank] for src in range(world_size)]
                inp = torch.cat(sent[r.rank], dim=0)
                out = torch.empty((sum(out_splits), cols), dtype=torch.bfloat16, device=device)
                r.all_to_all_single(out, inp, output_split_sizes=out_splits, input_split_sizes=in_splits)
                return out

            for dst, out in enumerate(_run_ranks(group, do_single)):
                expected = torch.cat([sent[src][dst] for src in range(world_size)], dim=0)
                assert torch.equal(out, expected)

            def do_list(r: LocalRelay) -> list[torch.Tensor]:
                outs = [
                    torch.empty((splits[src][r.rank], cols), dtype=torch.bfloat16, device=device)
                    for src in range(world_size)
                ]
                r.all_to_all(outs, sent[r.rank])
                return outs

            for dst, outs in enumerate(_run_ranks(group, do_list)):
                for src in range(world_size):
                    assert torch.equal(outs[src], sent[src][dst])

    @pytest.mark.parametrize("device", DEVICES)
    def test_attention_sp_tp_pattern_inside_and_outside_inference_mode(self, device: str) -> None:
        """Exercise the diffusion Attention-TP + SP pattern (all_gather -> local -> reduce_scatter)
        across inference_mode() and normal mode to prove internal staging buffers are never inference tensors.
        """
        world_size = 2
        tokens_per_rank, hidden = 32, 64
        with LocalRelayGroup(world_size, staging_bytes=8192, p2p=False) as group:
            x_full = _sample_tensor(2026, (world_size * tokens_per_rank, hidden), torch.bfloat16, device)
            w_out = _sample_tensor(2027, (hidden, hidden), torch.bfloat16, device)
            w_out_shards = list(w_out.chunk(world_size, dim=1))
            ref_full = x_full @ w_out.t()
            ref_shards = list(ref_full.chunk(world_size, dim=0))

            def step(r: LocalRelay, *, use_inference_mode: bool) -> torch.Tensor:
                ctx = torch.inference_mode() if use_inference_mode else torch.no_grad()
                with ctx:
                    x_local = x_full[r.rank * tokens_per_rank:(r.rank + 1) * tokens_per_rank].contiguous()
                    gathered = torch.empty_like(x_full)
                    r.all_gather_into_tensor(gathered, x_local)
                    # Local dim-1 shard projection produces partial [T, H], then reduce-scatter to [T/N, H].
                    x_col_shard = gathered.chunk(world_size, dim=1)[r.rank]
                    partial = (x_col_shard @ w_out_shards[r.rank].t()).contiguous()
                    out_local = torch.empty_like(x_local)
                    r.reduce_scatter_tensor(out_local, partial)
                    return out_local.clone()

            # First run inside inference_mode (allocates reduction buffer), then outside inference_mode.
            for mode in (True, False):
                outputs = _run_ranks(group, lambda r, m=mode: step(r, use_inference_mode=m))
                for r_idx, out in enumerate(outputs):
                    torch.testing.assert_close(out, ref_shards[r_idx], rtol=1e-2, atol=2e-2)

    @CUDA
    def test_shared_model_store_block_streaming_with_local_relay(self) -> None:
        """Two threads stream blocks from one shared ModelStore while syncing via LocalRelayGroup."""
        from torch import nn

        from piper_offload import DeviceTransferContext, ModelStore, OffloadConfig

        class _Block(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.fc = nn.Linear(dim, dim, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        class _ToyNet(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([_Block(dim), _Block(dim)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        torch.manual_seed(77)
        proto = _ToyNet(32).to(torch.bfloat16).eval().requires_grad_(False)
        store = ModelStore.from_module(proto)
        cfg = OffloadConfig(offload_paths=("blocks",), vram_budget_bytes=0)

        x_full = _sample_tensor(77, (8, 32), torch.bfloat16, "cuda")
        ref = proto.blocks[1](proto.blocks[0](x_full.cpu())).cuda()

        with LocalRelayGroup(2, staging_bytes=8192, p2p=False) as group:
            def run_rank(r: LocalRelay) -> torch.Tensor:
                with torch.device("meta"):
                    shell = _ToyNet(32).to(torch.bfloat16).eval().requires_grad_(False)
                off = store.bind(shell, cfg)
                ctx = DeviceTransferContext("cuda")
                off.activate("cuda", transfer_context=ctx)
                try:
                    with torch.inference_mode():
                        x_local = x_full[r.rank * 4:(r.rank + 1) * 4].contiguous()
                        h_local = shell.blocks[0](x_local)
                        gathered = torch.empty_like(x_full)
                        r.all_gather_into_tensor(gathered, h_local)
                        h_local2 = gathered[r.rank * 4:(r.rank + 1) * 4].contiguous()
                        out_local = shell.blocks[1](h_local2)
                        out_full = torch.empty_like(x_full)
                        r.all_gather_into_tensor(out_full, out_local)
                        return out_full
                finally:
                    off.deactivate()
                    ctx.close()

            for out in _run_ranks(group, run_rank):
                torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)

    @pytest.mark.parametrize("dtype", COPY_DTYPES)
    def test_all_supported_copy_dtypes_cpu(self, dtype: torch.dtype) -> None:
        with LocalRelayGroup(2, staging_bytes=2048, p2p=False) as group:
            inputs = [_sample_tensor(3000 + i, (37,), dtype, "cpu") for i in range(2)]

            def do_gather(r: LocalRelay) -> torch.Tensor:
                out = torch.empty(2 * 37, dtype=dtype)
                r.all_gather_into_tensor(out, inputs[r.rank])
                return out

            expected = torch.cat(inputs)
            for out in _run_ranks(group, do_gather):
                assert torch.equal(out, expected)


class TestLocalRelayPinningAndP2P:
    @CUDA
    def test_single_shared_pin_registration_and_clean_unregister(self, monkeypatch: pytest.MonkeyPatch) -> None:
        backend = _CountingRegistration(allow_register=True)
        monkeypatch.setattr(_host_region, "_DEFAULT_HOST_REGISTRATION", backend)

        with LocalRelayGroup(3, staging_bytes=64 * 1024, p2p=True) as group:
            # Same-device ranks fall back from P2P to the single shared pinned host buffer.
            src = [_sample_tensor(4000 + i, (4096,), torch.bfloat16, "cuda") for i in range(3)]
            expected = _fp32_sum_in_order(src)

            def do_ar(r: LocalRelay) -> torch.Tensor:
                buf = src[r.rank].clone()
                r.all_reduce(buf)
                return buf

            outs = _run_ranks(group, do_ar)
            for out in outs:
                assert torch.equal(out, expected)
            assert all(not r.p2p_active for r in group)
            assert backend.register_calls == 1
            assert len(backend.active_pins) == 1

        assert backend.unregister_calls == 1
        assert backend.active_pins == set()

    @CUDA
    def test_refused_pin_registration_latched_and_falls_back_to_pageable_cuda(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        backend = _CountingRegistration(allow_register=False)
        monkeypatch.setattr(_host_region, "_DEFAULT_HOST_REGISTRATION", backend)

        with LocalRelayGroup(2, staging_bytes=8192, p2p=False) as group:
            for step in range(2):
                src = [_sample_tensor(4100 + step * 10 + i, (1025,), torch.float16, "cuda") for i in range(2)]
                expected = _fp32_sum_in_order(src)

                def do_ar(r: LocalRelay, s: list[torch.Tensor] = src) -> torch.Tensor:
                    buf = s[r.rank].clone()
                    r.all_reduce(buf)
                    return buf

                for out in _run_ranks(group, do_ar):
                    assert torch.equal(out, expected)
            # Refusal is latched once for the group so later ranks/collectives never race cudaHostRegister.
            assert backend.register_calls == 1
            assert backend.active_pins == set()

    @CUDA
    def test_local_peer_arena_direct_device_copies_and_fallbacks(self) -> None:
        # 1. Real CUDA cudaMemcpyAsync / cudaMemcpyPeerAsync roundtrip on local streams.
        device = torch.device("cuda", torch.cuda.current_device())
        world_size = 2
        hub = ThreadControlHub(world_size)
        recorded_peer_calls: list[tuple[int, int, int]] = []
        enabled_peers: list[int] = []
        rt = _RecordingPeerRuntime(
            can_peer=True, recorded_peer_calls=recorded_peer_calls, enabled_peers=enabled_peers,
        )

        with ThreadPoolExecutor(max_workers=world_size) as pool:
            futs = [
                pool.submit(_open_with_fake_index, hub, r, world_size, device, 4096, 3, r, runtime=rt)
                for r in range(world_size)
            ]
            arenas = [f.result() for f in futs]
        assert all(isinstance(a, LocalPeerArena) for a in arenas)
        assert sorted(enabled_peers) == [0, 1]
        assert hub._exchange_slots == [[None, None], [None, None]]
        a0, a1 = arenas[0], arenas[1]
        assert a0 is not None and a1 is not None
        assert a0._buffers is not None
        buf_refs = [weakref.ref(b) for b in a0._buffers]
        try:
            s0 = torch.cuda.Stream(device=device)
            s1 = torch.cuda.Stream(device=device)
            payload = _sample_tensor(4200, (512,), torch.float32, "cuda")
            a0.copy_to_slot(1, 64, payload, s0)
            s0.synchronize()
            dst = torch.empty_like(payload)
            a1.copy_from_slot(0, 1, 64, dst, s1)
            s1.synchronize()
            assert torch.equal(dst, payload)
            assert recorded_peer_calls == [(int(s1.cuda_stream), 0, 0)]
            with pytest.raises(IndexError, match="peer rank"):
                a1.copy_from_slot(-1, 0, 0, dst, s1)
            with pytest.raises(ValueError, match="local P2P slot"):
                a1.copy_from_slot(1, 0, 0, dst, s1)
        finally:
            a0.close()
            a1.close()
        gc.collect()
        assert all(ref() is None for ref in buf_refs)
        with pytest.raises(RuntimeError, match="closed"):
            a0.copy_to_slot(0, 0, torch.empty(4, dtype=torch.uint8, device=device), torch.cuda.Stream(device=device))

        # 2. Peer access unavailable or enable failure -> returns None cleanly on all ranks.
        for rt_fallback in (
            _RecordingPeerRuntime(can_peer=False),
            _RecordingPeerRuntime(can_peer=True, enable_peer=False),
        ):
            hub2 = ThreadControlHub(world_size)
            with ThreadPoolExecutor(max_workers=world_size) as pool:
                futs2 = [
                    pool.submit(_open_with_fake_index, hub2, r, world_size, device, 4096, 3, r, runtime=rt_fallback)
                    for r in range(world_size)
                ]
                assert [f.result() for f in futs2] == [None, None]

    @CUDA
    def test_local_relay_group_runs_collectives_over_active_peer_arena_and_releases_buffers(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """End-to-end CUDA collectives over LocalPeerArena, verifying buffers free on close()."""
        backend = _CountingRegistration(allow_register=True)
        monkeypatch.setattr(_host_region, "_DEFAULT_HOST_REGISTRATION", backend)
        rt = _RecordingPeerRuntime(can_peer=True)
        group = LocalRelayGroup(2, staging_bytes=8192, p2p=True)
        host_buf_ref = weakref.ref(group._buffer)
        for r in group:
            r._relay._peer_opener = (
                lambda dev, rank=r.rank, relay=r._relay: _open_with_fake_index(
                    group._hub, rank, 2, dev, relay.capacity, relay.buffer_count, rank, runtime=rt,
                )
            )
        src = [_sample_tensor(4300 + i, (2051,), torch.bfloat16, "cuda") for i in range(2)]
        expected_sum = _fp32_sum_in_order(src)
        expected_cat = torch.cat(src)

        def run_ops(r: LocalRelay) -> tuple[torch.Tensor, torch.Tensor]:
            gathered = torch.empty(2 * 2051, dtype=torch.bfloat16, device="cuda")
            r.all_gather_into_tensor(gathered, src[r.rank])
            reduced = src[r.rank].clone()
            r.all_reduce(reduced)
            return gathered, reduced

        results = _run_ranks(group, run_ops)
        assert all(r.p2p_active for r in group)
        assert backend.register_calls == 0
        for gathered, reduced in results:
            assert torch.equal(gathered, expected_cat)
            assert torch.equal(reduced, expected_sum)

        arena = group[0]._relay._ipc
        assert isinstance(arena, LocalPeerArena) and arena._buffers is not None
        p2p_refs = [weakref.ref(b) for b in arena._buffers]
        red_refs = [weakref.ref(r._relay._reduction_buffer) for r in group if r._relay._reduction_buffer is not None]
        del arena
        # Close while ``group`` stays in scope: all GPU P2P/reduction buffers and host staging must release.
        group.close()
        gc.collect()
        assert all(ref() is None for ref in p2p_refs)
        assert all(ref() is None for ref in red_refs)
        assert host_buf_ref() is None

    @CUDA
    def test_local_peer_arena_oom_propagates_without_deadlock_or_leaks(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        world_size = 2
        hub = ThreadControlHub(world_size)
        rt = _RecordingPeerRuntime(can_peer=True)
        orig_empty = torch.empty
        allocated_refs: list[weakref.ReferenceType[torch.Tensor]] = []

        def fail_rank1_empty(*args, **kwargs):
            if threading.current_thread().name == "fail-r1":
                raise RuntimeError("simulated OOM")
            tensor = orig_empty(*args, **kwargs)
            if tensor.device.type == "cuda":
                allocated_refs.append(weakref.ref(tensor))
            return tensor

        monkeypatch.setattr(torch, "empty", fail_rank1_empty)
        errors: list[Exception] = []

        def run_oom(r: int) -> None:
            if r == 1:
                threading.current_thread().name = "fail-r1"
            try:
                _open_with_fake_index(hub, r, world_size, device, 4096, 3, r, runtime=rt)
            except RuntimeError as exc:
                errors.append(exc)

        t0 = threading.Thread(target=run_oom, args=(0,))
        t1 = threading.Thread(target=run_oom, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)
        assert not t0.is_alive() and not t1.is_alive()
        assert len(errors) == 2
        assert any("simulated OOM" in str(e) for e in errors)
        assert hub._exchange_slots == [[None, None], [None, None]]
        gc.collect()
        assert all(ref() is None for ref in allocated_refs)


class _RecordingPeerRuntime:
    """Wrap real CUDA/HIP peer runtime to test distinct-index probing and stream-ordered copies on 1 GPU."""

    def __init__(
        self,
        *,
        can_peer: bool,
        enable_peer: bool = True,
        recorded_peer_calls: list[tuple[int, int, int]] | None = None,
        enabled_peers: list[int] | None = None,
    ) -> None:
        inner = load_local_peer_runtime()
        assert inner is not None
        self._inner = inner
        self._can_peer = can_peer
        self._enable_peer = enable_peer
        self._recorded = recorded_peer_calls
        self._enabled = enabled_peers

    def check_prior_error(self) -> None:
        self._inner.check_prior_error()

    def device_can_access_peer(self, device_index: int, peer_device_index: int) -> bool:
        del device_index, peer_device_index
        return self._can_peer

    def device_enable_peer_access(self, peer_device_index: int) -> bool:
        if self._enabled is not None:
            self._enabled.append(peer_device_index)
        return self._enable_peer

    def memcpy_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream_ptr: int) -> None:
        self._inner.memcpy_async(dst_ptr, src_ptr, nbytes, stream_ptr)

    def memcpy_peer_async(
        self, dst_ptr: int, dst_device: int, src_ptr: int, src_device: int, nbytes: int, stream_ptr: int,
    ) -> None:
        if self._recorded is not None:
            self._recorded.append((stream_ptr, dst_device, src_device))
        self._inner.memcpy_peer_async(dst_ptr, dst_device, src_ptr, src_device, nbytes, stream_ptr)


def _open_with_fake_index(
    hub: ThreadControlHub,
    rank: int,
    world_size: int,
    device: torch.device,
    slot_bytes: int,
    buffer_count: int,
    fake_device_index: int,
    *,
    runtime: LocalPeerRuntime,
) -> LocalPeerArena | None:
    return open_local_peer_arena(
        lambda payload, timeout: hub.exchange(
            rank, fake_device_index if type(payload) is int else payload, timeout,
        ),
        rank,
        world_size,
        device,
        slot_bytes,
        buffer_count,
        timedelta(seconds=5),
        runtime=runtime,
    )


class TestLocalRelayErrorsAndSafety:
    def test_validation_errors_do_not_break_group(self) -> None:
        with LocalRelayGroup(2, staging_bytes=2048, p2p=False) as group:
            r0 = group[0]
            with pytest.raises(TypeError, match="plain local tensor"):
                r0.all_reduce(torch.nn.Parameter(torch.zeros(4), requires_grad=False))
            with pytest.raises(NotImplementedError, match="contiguous"):
                r0.all_reduce(torch.zeros((4, 4))[::2])
            with pytest.raises(NotImplementedError, match="conjugate"):
                r0.broadcast(torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64).conj(), root=0)
            with pytest.raises(NotImplementedError, match="SUM reduction"):
                r0.all_reduce(torch.zeros(4, dtype=torch.int32))
            with pytest.raises(ValueError, match="root rank"):
                r0.broadcast(torch.zeros(4), root=2)
            with pytest.raises(ValueError, match="root rank"):
                r0.broadcast(torch.zeros(4), root=True)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="scatter"):
                r0.scatter(torch.zeros(4), [torch.zeros(4)], root=0)
            with pytest.raises(ValueError, match="overlap"):
                buf = torch.zeros(4)
                r0.all_reduce_coalesced([buf, buf])
            with pytest.raises(ValueError, match="local output slice"):
                out = torch.zeros((2, 4))
                r0.all_gather_into_tensor(out, out[1])  # rank 0 aliasing rank 1's slice
            assert not group.broken
            _run_ranks(group, lambda r: r.barrier())

    @CUDA
    @pytest.mark.parametrize("p2p", [False, True])
    def test_mixed_cpu_and_cuda_across_ranks_rejected_without_breaking(self, p2p: bool) -> None:
        with LocalRelayGroup(2, staging_bytes=4096, p2p=p2p) as group:
            if p2p:
                # Force P2P fallback first so we test post-fallback mixed-device detection too.
                _run_ranks(group, lambda r: r.all_reduce(torch.ones(16, device="cuda")))
                assert all(not r.p2p_active for r in group)

            def mixed(r: LocalRelay) -> None:
                dev = "cuda" if r.rank == 0 else "cpu"
                r.all_reduce(torch.ones(16, device=dev))

            with ThreadPoolExecutor(max_workers=2) as pool:
                f0, f1 = pool.submit(mixed, group[0]), pool.submit(mixed, group[1])
                with pytest.raises(ValueError, match="must match across ranks"):
                    f0.result()
                with pytest.raises(ValueError, match="must match across ranks"):
                    f1.result()
            assert not group.broken
            _run_ranks(group, lambda r: r.barrier())

    def test_mismatched_collective_and_alltoall_splits_keep_group_usable(self) -> None:
        with LocalRelayGroup(2, staging_bytes=2048, p2p=False) as group:
            # 1. Rank 0 calls barrier while Rank 1 calls all_reduce -> both get ValueError, group stays usable.
            def mismatch_op(r: LocalRelay) -> None:
                if r.rank == 0:
                    r.barrier()
                else:
                    r.all_reduce(torch.zeros(4))

            with ThreadPoolExecutor(max_workers=2) as pool:
                f0, f1 = pool.submit(mismatch_op, group[0]), pool.submit(mismatch_op, group[1])
                with pytest.raises(ValueError, match="must match across ranks"):
                    f0.result()
                with pytest.raises(ValueError, match="must match across ranks"):
                    f1.result()
            assert not group.broken

            # 2. Mismatched all_to_all splits across ranks -> ValueError, group stays usable.
            def mismatch_a2a(r: LocalRelay) -> None:
                out = torch.empty(4, dtype=torch.float32)
                inp = torch.zeros(4, dtype=torch.float32)
                splits = [1, 3] if r.rank == 0 else [2, 2]
                r.all_to_all_single(out, inp, output_split_sizes=splits, input_split_sizes=splits)

            with ThreadPoolExecutor(max_workers=2) as pool:
                f0, f1 = pool.submit(mismatch_a2a, group[0]), pool.submit(mismatch_a2a, group[1])
                with pytest.raises(ValueError, match="split sizes must match"):
                    f0.result()
                with pytest.raises(ValueError, match="split sizes must match"):
                    f1.result()
            assert not group.broken

            # Group still works cleanly afterward.
            vals = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
            _run_ranks(group, lambda r: r.all_reduce(vals[r.rank]))
            assert torch.equal(vals[0], torch.tensor([4.0, 6.0]))
            assert torch.equal(vals[1], torch.tensor([4.0, 6.0]))

    def test_concurrent_calls_on_same_rank_rejected(self) -> None:
        with LocalRelayGroup(2, staging_bytes=2048, p2p=False, timeout=timedelta(seconds=5)) as group:
            entered = threading.Event()
            release_r1 = threading.Event()

            def run_r0() -> None:
                entered.set()
                group[0].barrier()

            def run_r1() -> None:
                release_r1.wait(timeout=5)
                group[1].barrier()

            t0 = threading.Thread(target=run_r0)
            t1 = threading.Thread(target=run_r1)
            t0.start()
            t1.start()
            assert entered.wait(timeout=5)
            # Wait briefly until rank 0 acquires its busy lock inside barrier().
            deadline = threading.Event()
            while not group[0]._busy_lock.locked():
                deadline.wait(0.001)
            with pytest.raises(RuntimeError, match="already has an active collective"):
                group[0].barrier()
            release_r1.set()
            t0.join(timeout=5)
            t1.join(timeout=5)
            assert not group.broken

    def test_timeout_abort_and_orphaned_close_do_not_deadlock(self) -> None:
        # 1. Timeout marks group broken and blocks later calls.
        with LocalRelayGroup(2, staging_bytes=2048, p2p=False, timeout=timedelta(milliseconds=50)) as g_to:
            with pytest.raises(RuntimeError, match="timed out"):
                g_to[0].barrier()
            assert g_to.broken
            with pytest.raises(RuntimeError, match="failed previously"):
                g_to[1].barrier()

        # 2. Orphaned rank blocked in barrier() is unblocked promptly by group.close().
        group = LocalRelayGroup(2, staging_bytes=2048, p2p=False, timeout=timedelta(seconds=30))
        entered = threading.Event()
        err: list[BaseException] = []

        def stuck_rank1() -> None:
            entered.set()
            try:
                group[1].barrier()
            except BaseException as exc:
                err.append(exc)

        t1 = threading.Thread(target=stuck_rank1)
        t1.start()
        assert entered.wait(timeout=5)
        group.close()
        t1.join(timeout=5)
        assert not t1.is_alive()
        assert group.closed
        assert len(err) == 1
        assert isinstance(err[0], RuntimeError)

    def test_close_during_pipelined_collectives_does_not_deadlock(self) -> None:
        # world_size=2 deadlock repro: Rank 0 advances to epoch 2 while Rank 1 exits epoch 1 as close() starts.
        group = LocalRelayGroup(2, staging_bytes=2048, p2p=False, timeout=timedelta(seconds=30))
        r1_in_c1_exit = threading.Event()
        release_r1_c1 = threading.Event()
        r0_in_c2 = threading.Event()
        orig_acquire = group._acquire_call

        from contextlib import contextmanager

        @contextmanager
        def hooked_acquire(rank: int):
            with orig_acquire(rank):
                yield
                if rank == 1 and not r1_in_c1_exit.is_set():
                    r1_in_c1_exit.set()
                    release_r1_c1.wait(timeout=5)

        group._acquire_call = hooked_acquire  # type: ignore[method-assign]
        r0_c2_err: list[BaseException] = []

        def run_r0() -> None:
            group[0].barrier()
            r0_in_c2.set()
            try:
                group[0].barrier()
            except BaseException as exc:
                r0_c2_err.append(exc)

        t0 = threading.Thread(target=run_r0)
        t1 = threading.Thread(target=group[1].barrier)
        t0.start()
        t1.start()
        assert r1_in_c1_exit.wait(timeout=5)
        assert r0_in_c2.wait(timeout=5)
        wait_ev = threading.Event()
        while group._hub._epochs[0] < 2:
            wait_ev.wait(0.001)
        close_thread = threading.Thread(target=group.close)
        close_thread.start()
        while not group._closing:
            wait_ev.wait(0.001)
        release_r1_c1.set()
        close_thread.join(timeout=5)
        t0.join(timeout=5)
        t1.join(timeout=5)
        assert not close_thread.is_alive() and not t0.is_alive() and not t1.is_alive()
        assert group.closed
        assert len(r0_c2_err) == 1

    def test_close_does_not_abort_already_agreed_epoch(self) -> None:
        # world_size=3 false-abort repro: Rank 1 advances to epoch 2 while Ranks 0 & 2 finish epoch 1.
        g3 = LocalRelayGroup(3, staging_bytes=2048, p2p=False, timeout=timedelta(seconds=30))
        chunks = [_sample_tensor(5000 + i, (400,), torch.float32, "cpu") for i in range(3)]
        hold_r2_signal = threading.Event()
        r2_blocked = threading.Event()
        orig_r2_signal = g3[2]._control.signal

        def slow_r2_signal(peers, tag, seq, timeout):
            if not r2_blocked.is_set():
                r2_blocked.set()
                hold_r2_signal.wait(timeout=5)
            return orig_r2_signal(peers, tag, seq, timeout)

        g3[2]._control.signal = slow_r2_signal  # type: ignore[method-assign]
        r2_out = torch.empty_like(chunks[2])
        r1_c2_err: list[BaseException] = []
        r0_c1_err: list[BaseException] = []
        r2_c1_err: list[BaseException] = []

        def run_scatter_r0() -> None:
            try:
                g3[0].scatter(chunks[0].clone(), chunks, root=0)
            except BaseException as exc:
                r0_c1_err.append(exc)

        def run_scatter_r1() -> None:
            out1 = torch.empty_like(chunks[1])
            g3[1].scatter(out1, None, root=0)
            assert torch.equal(out1, chunks[1])
            try:
                g3[1].barrier()  # orphaned epoch 2 while Ranks 0 & 2 are still finishing scatter (epoch 1)
            except BaseException as exc:
                r1_c2_err.append(exc)

        def run_scatter_r2() -> None:
            try:
                g3[2].scatter(r2_out, None, root=0)
            except BaseException as exc:
                r2_c1_err.append(exc)

        threads = [
            threading.Thread(target=run_scatter_r0),
            threading.Thread(target=run_scatter_r1),
            threading.Thread(target=run_scatter_r2),
        ]
        for th in threads:
            th.start()
        assert r2_blocked.wait(timeout=5)
        wait_ev = threading.Event()
        while g3._hub._epochs[1] < 2:
            wait_ev.wait(0.001)
        closer = threading.Thread(target=g3.close)
        closer.start()
        while not g3._closing:
            wait_ev.wait(0.001)
        hold_r2_signal.set()
        closer.join(timeout=5)
        for th in threads:
            th.join(timeout=5)
        assert not closer.is_alive() and all(not th.is_alive() for th in threads)
        assert g3.closed
        assert r0_c1_err == [] and r2_c1_err == []
        assert torch.equal(r2_out, chunks[2])
        assert len(r1_c2_err) == 1

    def test_concurrent_close_and_interrupt_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        group = LocalRelayGroup(2, staging_bytes=2048, p2p=False)
        in_release = threading.Event()
        allow_finish = threading.Event()
        interrupt_once = True
        orig_pin_close = group._buffer_pin.close

        def hooked_pin_close() -> bool:
            nonlocal interrupt_once
            in_release.set()
            allow_finish.wait(timeout=5)
            if interrupt_once:
                interrupt_once = False
                raise Interrupt("simulated interrupt during close")
            return orig_pin_close()

        monkeypatch.setattr(group._buffer_pin, "close", hooked_pin_close)
        c1_err: list[BaseException] = []
        c2_done = threading.Event()

        def run_c1() -> None:
            try:
                group.close()
            except BaseException as exc:
                c1_err.append(exc)

        def run_c2() -> None:
            group.close()
            c2_done.set()

        t1 = threading.Thread(target=run_c1)
        t1.start()
        assert in_release.wait(timeout=5)
        t2 = threading.Thread(target=run_c2)
        t2.start()
        # Concurrent closer must not return while Thread 1 is still releasing.
        assert not c2_done.wait(timeout=0.05)
        allow_finish.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert len(c1_err) == 1 and isinstance(c1_err[0], Interrupt)
        assert c2_done.is_set()
        assert group.closed

    @CUDA
    def test_cuda_graph_capture_rejected_without_breaking_group(self) -> None:
        with LocalRelayGroup(2, staging_bytes=4096, p2p=False) as group:
            s = torch.cuda.Stream()
            g = torch.cuda.CUDAGraph()
            t = torch.zeros(16, dtype=torch.float32, device="cuda")
            with torch.cuda.stream(s):
                g.capture_begin()
                try:
                    with pytest.raises(RuntimeError, match="CUDA graph capture"):
                        group[0].all_reduce(t)
                finally:
                    g.capture_end()
            assert not group.broken
            _run_ranks(group, lambda r: r.barrier())
