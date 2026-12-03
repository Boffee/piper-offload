"""Tests for standalone native-dtype :class:`ExpertSlabPool` and :class:`SlotSchema`."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import json
import struct
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

import piper_offload.checkpoint as checkpoint_module
import piper_offload.file_tensor as file_tensor_module
from piper_offload import (
    DeviceTransferContext,
    ExpertPoolStats,
    ExpertSlabPool,
    ExpertWave,
    FieldSpec,
    LazyStateDict,
    PinManager,
    SlotSchema,
)
from piper_offload._direct_io import DirectFileReader
from piper_offload.file_tensor import FileBackedTensor, FileRef
from piper_offload.stream_lease import StreamLease

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_TAGS = {dtype: tag for tag, dtype in checkpoint_module._DTYPES.items()}


def _supports_trellis_moe_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from piper_kernels.ops import MoEWeights, moe_ffn, prepare_input

        _ = (MoEWeights, moe_ffn, prepare_input)
    except ImportError:
        return False
    return True


TRELLIS_MOE_CUDA = pytest.mark.skipif(
    not _supports_trellis_moe_cuda(),
    reason="CUDA and piper_kernels.ops MoE kernels required",
)


class _TensorSubclass(torch.Tensor):
    pass


def _make_synthetic_expert(
    seed: int,
    *,
    up_bytes: int,
    down_bytes: int,
    scale_len: int = 8,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "up": torch.randint(0, 256, (up_bytes,), generator=gen, dtype=torch.uint8),
        "down": torch.randint(0, 256, (down_bytes,), generator=gen, dtype=torch.uint8),
        "scale": torch.randn((scale_len,), generator=gen, dtype=dtype),
    }


def _assert_wave_contents(
    wave: ExpertWave,
    experts: list[dict[str, torch.Tensor]],
) -> None:
    num_experts = len(experts)
    assert tuple(wave.expert_to_slot.shape) == (num_experts,)
    active_set = set(wave.expert_ids)
    for eid in range(num_experts):
        slot = int(wave.expert_to_slot[eid].item())
        if eid not in active_set:
            if not wave.is_hit_wave or wave.active_slots_hint < num_experts:
                assert slot == -1
            continue
        assert slot >= 0
        src = experts[eid]
        for fname in ("up", "down"):
            expected = src[fname].reshape(-1).cpu()
            actual_view = wave.views[fname][slot].reshape(-1)[: expected.numel()].cpu()
            torch.testing.assert_close(actual_view, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            wave.views["scale"][slot].cpu(), src["scale"].cpu(), rtol=0, atol=0
        )


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header: dict[str, object] = {}
    data = bytearray()
    for name, tensor in tensors.items():
        flat = tensor.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
        raw = ctypes.string_at(flat.data_ptr(), flat.nbytes)
        header[name] = {
            "dtype": _TAGS[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    encoded = json.dumps(header).encode()
    encoded += b" " * (-(8 + len(encoded)) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(data))


def _build_synthetic_trellis_experts(
    *,
    hidden_size: int,
    intermediate_size: int,
    block_size: int = 16,
) -> list[dict[str, torch.Tensor]]:
    def _make_matrix(
        out_f: int,
        in_f: int,
        rw_lo: int,
        rw_hi: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        blocks_per_row = in_f // block_size
        half = out_f // 2
        rwidths = torch.cat([
            torch.full((half,), rw_lo, dtype=torch.int32),
            torch.full((out_f - half,), rw_hi, dtype=torch.int32),
        ])
        roffsets = torch.zeros(out_f + 1, dtype=torch.int32)
        torch.cumsum(rwidths, dim=0, out=roffsets[1:])
        qdata = torch.randint(
            0, 256, (int(roffsets[-1].item()) * blocks_per_row,), generator=gen, dtype=torch.uint8
        )
        bscales = torch.randint(0x20, 0x80, (out_f, blocks_per_row), generator=gen, dtype=torch.uint8)
        scale = (torch.rand((out_f,), generator=gen, dtype=torch.float32) * 5e-3 + 2.5e-3).contiguous()
        return qdata, bscales, scale, roffsets

    up_out = 2 * intermediate_size
    expert_dicts: list[dict[str, torch.Tensor]] = []
    for idx, (rw_lo, rw_hi) in enumerate(((4, 8), (8, 12), (4, 8), (8, 12))):
        uq, ubs, us, uro = _make_matrix(up_out, hidden_size, rw_lo, rw_hi, idx)
        dq, dbs, ds, dro = _make_matrix(hidden_size, intermediate_size, rw_lo, rw_hi, idx + 16)
        expert_dicts.append({
            "gate_up_qdata": uq,
            "down_qdata": dq,
            "gate_up_block_scales": ubs,
            "down_block_scales": dbs,
            "gate_up_scale": us,
            "down_scale": ds,
            "gate_up_row_offsets": uro,
            "down_row_offsets": dro,
        })
    return expert_dicts


def test_expert_slab_pool_never_imports_piper_kernels() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "piper_offload"
    tree = ast.parse((src_root / "expert_slab_pool.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("piper_kernels") for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("piper_kernels")


def test_slot_schema_and_pool_init_validation() -> None:
    schema = SlotSchema({"up": 256, "down": (torch.int8, (4, 8)), "scale": (torch.float32, (4,))})
    assert schema.field_names == ("up", "down", "scale")
    assert schema.field("up") == FieldSpec("up", torch.uint8, (256,), variable_bytes=True)
    assert schema.field("down") == FieldSpec("down", torch.int8, (4, 8), variable_bytes=False)
    assert schema.field("scale") == FieldSpec("scale", torch.float32, (4,), variable_bytes=False)
    assert schema.slot_bytes == 256 + 32 + 16

    for factory, exc_type in (
        (lambda: SlotSchema({}), ValueError),
        (lambda: SlotSchema({"": 64}), ValueError),
        (lambda: SlotSchema({"bad": True}), TypeError),
        (lambda: SlotSchema({"bad": 0}), ValueError),
        (lambda: SlotSchema({"bad": (torch.float32, ())}), ValueError),
        (lambda: SlotSchema({"bad": (torch.float32, (0, 4))}), ValueError),
        (lambda: SlotSchema({"bad": ("f32", (4,))}), TypeError),  # type: ignore[dict-item]
    ):
        with pytest.raises(exc_type):
            factory()

    with pytest.raises(TypeError, match="SlotSchema"):
        ExpertSlabPool("not-a-schema", 2, device="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_slots"):
        ExpertSlabPool(schema, 0, device="cpu")
    with pytest.raises(ValueError, match="max_slots"):
        ExpertSlabPool(schema, True, device="cpu")
    with pytest.raises(ValueError, match="cpu or cuda"):
        ExpertSlabPool(schema, 2, device="meta")

    with ExpertSlabPool(schema, max_slots=3, device="cpu") as pool:
        assert pool.is_open
        assert pool.max_slots == 3
        assert pool.vram_bytes == 3 * schema.slot_bytes
        for spec in schema.fields:
            buf = pool.views[spec.name]
            assert buf.is_contiguous()
            assert buf.dtype is spec.dtype
            assert tuple(buf.shape) == (3, *spec.shape)
    assert not pool.is_open
    assert pool.vram_bytes == 0
    with pytest.raises(RuntimeError, match="closed"):
        _ = pool.views


def test_register_group_validation_frozen_param_and_padding() -> None:
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as pool:
        with pytest.raises(ValueError, match="at least one expert"):
            pool.register_group("empty", [])
        with pytest.raises(ValueError, match="at least one expert"):
            pool.register_group("empty_gen", (e for e in ()))
        with pytest.raises(ValueError, match="fields mismatch"):
            pool.register_group("bad_keys", [{"up": torch.zeros(64, dtype=torch.uint8)}])
        with pytest.raises(ValueError, match="must be torch.uint8"):
            pool.register_group(
                "bad_dtype",
                [{
                    "up": torch.zeros(64, dtype=torch.int8),
                    "down": torch.zeros(64, dtype=torch.uint8),
                    "scale": torch.zeros(4),
                }],
            )
        with pytest.raises(ValueError, match="size 257 must lie in"):
            pool.register_group("too_big", [_make_synthetic_expert(0, up_bytes=257, down_bytes=128, scale_len=4)])
        with pytest.raises(ValueError, match="requires_grad=False"):
            pool.register_group(
                "grad_side",
                [{
                    "up": torch.zeros(64, dtype=torch.uint8),
                    "down": torch.zeros(64, dtype=torch.uint8),
                    "scale": torch.ones(4, dtype=torch.float32, requires_grad=True),
                }],
            )
        sub_tensor = _TensorSubclass(torch.zeros(64, dtype=torch.uint8))
        with pytest.raises(ValueError, match="plain torch.Tensor"):
            pool.register_group(
                "sub",
                [{"up": sub_tensor, "down": torch.zeros(64, dtype=torch.uint8), "scale": torch.ones(4)}],
            )
        # Partial-batch failure does not leave group registered.
        bad_second = [
            _make_synthetic_expert(0, up_bytes=64, down_bytes=64, scale_len=4),
            {
                "up": torch.zeros(64, dtype=torch.uint8),
                "down": torch.zeros(64, dtype=torch.uint8),
                "scale": torch.ones(4, dtype=torch.float32, requires_grad=True),
            },
        ]
        with pytest.raises(ValueError, match="requires_grad=False"):
            pool.register_group("atomic_group", bad_second)
        pool.register_group("atomic_group", [_make_synthetic_expert(0, up_bytes=64, down_bytes=64, scale_len=4)])

        # Frozen nn.Parameter + non-contiguous fields + variable-size drawer padding.
        non_contig_up = torch.arange(384, dtype=torch.uint8)[::2]
        non_contig_scale = torch.arange(8, dtype=torch.float32)[::2]
        experts = [
            {
                "up": non_contig_up,
                "down": _make_synthetic_expert(1, up_bytes=64, down_bytes=96, scale_len=4)["down"],
                "scale": torch.nn.Parameter(non_contig_scale, requires_grad=False),
            },
            _make_synthetic_expert(2, up_bytes=256, down_bytes=128, scale_len=4),
            _make_synthetic_expert(3, up_bytes=128, down_bytes=64, scale_len=4),
        ]
        pool.register_group("g0", experts)
        with pytest.raises(ValueError, match="already registered"):
            pool.register_group("g0", experts)

        with pool.waves("g0", [0, 1, 2]) as waves:
            collected = list(waves)
            assert len(collected) == 1
            _assert_wave_contents(collected[0], experts)
            assert collected[0].views["up"].is_contiguous()
            assert collected[0].views["scale"].is_contiguous()


def test_hit_first_waves_tiny_pool_and_multigroup_sharing() -> None:
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    with ExpertSlabPool(schema, max_slots=2, device="cpu") as pool:
        l0 = [_make_synthetic_expert(i, up_bytes=200, down_bytes=100) for i in range(4)]
        l1 = [_make_synthetic_expert(10 + i, up_bytes=240, down_bytes=110) for i in range(4)]
        pool.register_group("layer0", l0)
        pool.register_group("layer1", l1)

        # Prefetching [0, 1] keeps their frequency at 0 so cold [2, 3] pack into 1 full miss wave.
        assert pool.prefetch("layer0", [0, 1]) == 2
        with pool.waves("layer0", [0, 1, 2, 3]) as waves:
            seen: list[tuple[int, bool, tuple[int, ...]]] = []
            for w in waves:
                seen.append((w.index, w.is_hit_wave, w.expert_ids))
                _assert_wave_contents(w, l0)
            assert seen == [(0, True, (0, 1)), (1, False, (2, 3))]

        # Now warm [0, 1] twice cleanly and verify W-TinyLFU protects hot [1] from cold [2, 3].
        for _ in range(2):
            with pool.waves("layer0", [0, 1]) as waves:
                _ = list(waves)
        with pool.waves("layer0", [0, 1, 2, 3]) as waves:
            seen_protected: list[tuple[int, bool, tuple[int, ...]]] = []
            for w in waves:
                seen_protected.append((w.index, w.is_hit_wave, w.expert_ids))
                _assert_wave_contents(w, l0)
            assert seen_protected == [(0, True, (0, 1)), (1, False, (2,)), (2, False, (3,))]
        misses_before = pool.stats().misses
        with pool.waves("layer0", [1]) as waves:
            assert next(waves).is_hit_wave
        assert pool.stats().misses == misses_before

        # Disjoint group_id owns distinct entries even with matching integer IDs.
        layer1_eids: list[int] = []
        with pool.waves("layer1", [0, 1]) as waves:
            for w_l1 in waves:
                assert w_l1.group_id == "layer1"
                layer1_eids.extend(w_l1.expert_ids)
                _assert_wave_contents(w_l1, l1)
        assert layer1_eids == [0, 1]


def test_overlap_staging_and_early_break_exception_cleanup() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(4)]

    # max_slots=3, [0] resident -> Wave 0 holds slot 0 and lookahead pre-stages E1 into spare slot 1!
    with ExpertSlabPool(schema, max_slots=3, device="cpu") as pool:
        pool.register_group("moe", experts)
        with pool.waves("moe", [0]) as waves:
            _ = list(waves)
        assert pool.stats().resident_experts == 1

        with pool.waves("moe", [0, 1, 2], max_wave_slots=1) as waves:
            w0 = next(waves)
            assert w0.is_hit_wave
            _assert_wave_contents(w0, experts)
            with pytest.raises(RuntimeError, match="Cannot close ExpertSlabPool"):
                pool.close()
            with pytest.raises(RuntimeError, match="Cannot resize ExpertSlabPool"):
                pool.resize(2)
            # Early break commits pre-staged E1 with active_readers == 0.
        assert pool.stats().resident_experts == 2
        misses_before = pool.stats().misses
        with pool.waves("moe", [1]) as waves:
            w1 = next(waves)
            assert w1.is_hit_wave
            _assert_wave_contents(w1, experts)
        assert pool.stats().misses == misses_before

        # Mid-wave exception during overlap staging also commits E3 cleanly without leaking slots.
        with (
            pytest.raises(ValueError, match="boom"),
            pool.waves("moe", [0, 3], max_wave_slots=1) as waves,
        ):
            _ = next(waves)
            raise ValueError("boom")
        assert pool.stats().resident_experts == 3
        misses_before_3 = pool.stats().misses
        with pool.waves("moe", [3]) as waves:
            w3 = next(waves)
            assert w3.is_hit_wave
            _assert_wave_contents(w3, experts)
        assert pool.stats().misses == misses_before_3


def test_wtinylfu_multi_miss_bypass_speculative_and_stats() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(16)]

    # Decode W-TinyLFU scan resistance: 4-miss cold decode wave borrows at most 1 resident slot.
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as p4:
        p4.register_group("moe", experts)
        for _ in range(5):
            with p4.waves("moe", [0, 1, 2, 3]) as waves:
                _ = list(waves)
        with p4.waves("moe", [4, 5, 6, 7]) as waves:
            cold_count = 0
            for w in waves:
                cold_count += 1
                _assert_wave_contents(w, experts)
            assert cold_count == 4
        st4 = p4.stats()
        assert st4.resident_experts == 3
        assert st4.transient_slots == 1
        assert st4.evictions == 1
        assert st4.waves_executed > 0

        # Nested no_record_stats isolates draft frequency and blocks transient->resident promotion.
        with p4.no_record_stats():
            with p4.no_record_stats():
                for _ in range(4):
                    with p4.waves("moe", [7]) as waves:
                        assert next(waves).is_hit_wave
            assert p4.stats().transient_slots == 1
            assert p4.stats().resident_experts == 3

        # Invalid commit_accepted batch is atomic (earlier valid key receives zero credit).
        with pytest.raises(KeyError):
            p4.commit_accepted([("moe", 7), ("missing", 0)])
        assert p4.stats().resident_experts == 3

        # Accepting draft key 7 twice promotes transient -> resident and protects it vs cold 8.
        p4.commit_accepted([("moe", 7), ("moe", 7)])
        assert p4.stats().resident_experts == 4
        assert p4.stats().transient_slots == 0
        assert p4.prefetch("moe", [8], bypass=False) == 0  # hotter residents are protected

    # Prefill bypass=True defaults to max_slots // 4 (=2 in an 8-slot pool), keeping >= 75% hot.
    with ExpertSlabPool(schema, max_slots=8, device="cpu") as p8:
        p8.register_group("moe", experts)
        for _ in range(3):
            with p8.waves("moe", list(range(8))) as waves:
                _ = list(waves)
        assert p8.prefetch("moe", [8], bypass=False) == 0
        with p8.waves("moe", [8, 9, 10, 11], bypass=True) as waves:
            bypass_lens: list[int] = []
            for w in waves:
                bypass_lens.append(len(w.expert_ids))
                _assert_wave_contents(w, experts)
            assert bypass_lens == [2, 2]
        assert p8.stats().resident_experts == 6
        assert p8.stats().transient_slots == 2
        with p8.waves("moe", [12, 13, 14, 15], bypass=True, max_wave_slots=4) as waves:
            assert [len(w.expert_ids) for w in waves] == [4]
        assert p8.stats().resident_experts == 4
        assert p8.stats().transient_slots == 4
        st8 = p8.stats()
        assert st8 == ExpertPoolStats(
            max_slots=8,
            resident_experts=st8.resident_experts,
            transient_slots=st8.transient_slots,
            hits=st8.hits,
            misses=st8.misses,
            evictions=st8.evictions,
            waves_executed=st8.waves_executed,
            fast_path_waves=st8.fast_path_waves,
        )


def test_all_resident_zero_sync_fast_path_and_empty_inputs() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(4)]
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as pool:
        pool.register_group("small", experts)
        for empty in ([], torch.empty((0, 2), dtype=torch.int32)):
            with pool.waves("small", empty) as waves:
                assert list(waves) == []
        with pool.waves("small", [0, 1, 2, 3]) as waves:
            _ = list(waves)

        before_fast = pool.stats().fast_path_waves
        with pool.waves("small", torch.tensor([[2, -1], [0, 3]], dtype=torch.int32)) as waves:
            fast_list = list(waves)
            assert len(fast_list) == 1
            assert fast_list[0].is_hit_wave
            assert fast_list[0].active_slots_hint == 4
            assert fast_list[0].expert_ids == (0, 1, 2, 3)
            _assert_wave_contents(fast_list[0], experts)
        assert pool.stats().fast_path_waves == before_fast + 1
        # Non-empty tensor of all -1 sentinels still executes fast path with zero CPU readback.
        with pool.waves("small", torch.tensor([-1, -1], dtype=torch.int32)) as waves:
            sentinel_fast = list(waves)
            assert len(sentinel_fast) == 1
            assert sentinel_fast[0].active_slots_hint == 4

        # Meta / non-integer tensors and bad scalar IDs fail cleanly before waves run.
        meta_ids = torch.empty(2, dtype=torch.int32, device="meta")
        with pytest.raises(ValueError, match="cpu or cuda"), pool.waves("small", meta_ids) as _:
            pass
        with pool.waves("small", iter(())) as waves:
            assert list(waves) == []
        with pool.waves("small", [-1, 99]) as waves:
            assert list(waves) == []
        with pytest.raises(TypeError, match="must be ints"), pool.waves("small", ["bad"]) as waves:  # type: ignore[list-item]
            _ = list(waves)

    # Bypass followed by fast-path decode wave promotes all transient slots to resident.
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as pool2:
        pool2.register_group("small", experts)
        with pool2.waves("small", [0, 1, 2, 3], bypass=True, max_wave_slots=4) as waves:
            _ = list(waves)
        assert pool2.stats().transient_slots == 4
        with pool2.waves("small", torch.tensor([[0, 1]], dtype=torch.int32)) as waves:
            assert next(waves).is_hit_wave
        assert pool2.stats().resident_experts == 4
        assert pool2.stats().transient_slots == 0


def test_nonfull_warmup_bypass_options_and_multigroup_fast_path() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(8)]

    with ExpertSlabPool(schema, max_slots=6, device="cpu", default_bypass_wave_slots=3) as pool:
        pool.register_group("g0", experts)
        for _ in range(4):
            with pool.waves("g0", [0]) as waves:
                _ = list(waves)
        with pool.waves("g0", [1], bypass=True) as waves:
            _ = list(waves)
        assert pool.stats().resident_experts == 1
        assert pool.stats().transient_slots == 1

        with pool.waves("g0", [2, 3], bypass=False) as waves:
            for w in waves:
                _assert_wave_contents(w, experts)
        st = pool.stats()
        assert st.resident_experts == 3
        assert st.transient_slots == 1

        # default_bypass_wave_slots=3 caps bypass=[4, 5, 6, 7] into [3, 1].
        with pool.waves("g0", [4, 5, 6, 7], bypass=True) as waves:
            assert [len(w.expert_ids) for w in waves] == [3, 1]
        # Explicit record_stats overrides + prefetch(bypass=True) (4 was displaced by 7).
        assert pool.prefetch("g0", [4], bypass=True) == 1
        with pool.waves("g0", [7], bypass=True, record_stats=True) as waves:
            _ = list(waves)
        with pool.waves("g0", [7], bypass=True, record_stats=True) as waves:
            assert next(waves).is_hit_wave

    # prefetch(bypass=False) skips cold lower-ID misses and admits hotter higher-ID experts;
    # multi-group total_registered_experts > max_slots gates fast path when recording stats.
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as p2:
        p2.register_group("g0", experts[:4])
        p2.register_group("g1", experts[4:])  # total=8 > max_slots=4
        for _ in range(3):
            with p2.waves("g0", [0, 1]) as waves:
                _ = list(waves)
        with p2.waves("g0", [2, 3]) as waves:
            _ = list(waves)
        for _ in range(4):
            with p2.waves("g0", [0, 1, 2, 3]) as waves:
                assert next(waves).is_hit_wave
        assert p2.stats().fast_path_waves == 0
        with p2.waves("g0", torch.tensor([0, 1], dtype=torch.int32), record_stats=False) as waves:
            assert next(waves).is_hit_wave
        assert p2.stats().fast_path_waves == 1

    with ExpertSlabPool(schema, max_slots=2, device="cpu") as p3:
        p3.register_group("moe", experts[:4])
        for _ in range(2):
            with p3.waves("moe", [0, 1]) as waves:
                _ = list(waves)
        for _ in range(4):
            p3.commit_accepted([("moe", 3)])
        assert p3.prefetch("moe", [2, 3], bypass=False) == 1
        with p3.waves("moe", [3]) as waves:
            assert next(waves).is_hit_wave


def test_resize_preserves_hottest_residents_grows_and_rolls_back_on_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    experts = [
        _make_synthetic_expert(i, up_bytes=160 + 16 * i, down_bytes=80 + 8 * i, scale_len=4)
        for i in range(6)
    ]
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as pool:
        pool.register_group("moe", experts)

        def _assert_hits(ids: list[int]) -> None:
            misses_before = pool.stats().misses
            with pool.waves("moe", ids) as ws:
                w = next(ws)
                assert w.is_hit_wave
                _assert_wave_contents(w, experts)
            assert pool.stats().misses == misses_before

        with pool.waves("moe", [0, 1, 2, 3]) as waves:
            _ = list(waves)
        for _ in range(4):
            _assert_hits([1, 3])

        # No-op resize keeps exact tensor views.
        views_before = pool.views
        pool.resize(4)
        assert pool.views is views_before

        # Shrink 4 -> 2: retains hottest residents [1, 3], evicts [0, 2], preserves data.
        pool.resize(2)
        assert pool.max_slots == 2
        assert pool.vram_bytes == 2 * schema.slot_bytes
        st = pool.stats()
        assert st.resident_experts == 2
        assert st.evictions == 2
        _assert_hits([1, 3])

        # Failed allocation during grow rolls back cleanly without losing [1, 3].
        real_alloc = slab_mod._alloc_field_buffers
        monkeypatch.setattr(
            slab_mod,
            "_alloc_field_buffers",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated OOM")),
        )
        with pytest.raises(RuntimeError, match="simulated OOM"):
            pool.resize(6)
        monkeypatch.setattr(slab_mod, "_alloc_field_buffers", real_alloc)
        assert pool.max_slots == 2
        assert pool.is_open
        _assert_hits([1, 3])

        # Grow 2 -> 6: keeps [1, 3] hot and allows all 6 experts to become resident.
        pool.resize(6)
        assert pool.max_slots == 6
        assert pool.vram_bytes == 6 * schema.slot_bytes
        _assert_hits([1, 3])
        with pool.waves("moe", [0, 1, 2, 3, 4, 5]) as waves:
            for w in waves:
                _assert_wave_contents(w, experts)
        assert pool.stats().resident_experts == 6

        with pytest.raises(ValueError, match="max_slots"):
            pool.resize(0)


def test_concurrent_close_serialization() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(4)]
    with ExpertSlabPool(schema, max_slots=4, device="cpu") as pool:
        pool.register_group("moe", experts)
        with pool.waves("moe", [0, 1]) as waves:
            _ = list(waves)

        close_barrier = threading.Barrier(2, timeout=5.0)
        close_errors: list[BaseException] = []

        def _closer() -> None:
            try:
                close_barrier.wait()
                pool.close()
            except BaseException as exc:
                close_errors.append(exc)

        t1, t2 = threading.Thread(target=_closer), threading.Thread(target=_closer)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert close_errors == []


def test_file_tensor_host_inputs_cpu_and_cleanup(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "experts.safetensors"
    up0 = torch.randint(0, 256, (192,), dtype=torch.uint8)
    down0 = torch.randint(0, 256, (128,), dtype=torch.uint8)
    scale0 = torch.randn((4,), dtype=torch.float32)
    _write_safetensors(ckpt_path, {"e0.up": up0, "e0.down": down0, "e0.scale": scale0})

    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    state_dict = LazyStateDict.open(ckpt_path)
    e0_file = {
        "up": state_dict["e0.up"],
        "down": state_dict["e0.down"],
        "scale": state_dict["e0.scale"],
    }
    with ExpertSlabPool(schema, max_slots=2, device="cpu") as pool:
        pool.register_group("file", [e0_file])
        with pool.waves("file", [0]) as waves:
            _assert_wave_contents(next(waves), [{"up": up0, "down": down0, "scale": scale0}])


@CUDA
def test_cuda_rejects_device_mismatch_and_rolls_back_borrowed_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    schema = SlotSchema({"up": 128, "scale": (torch.float32, (4,))})
    with DeviceTransferContext("cuda") as cuda_ctx:
        with pytest.raises(ValueError, match="CPU ExpertSlabPool"):
            ExpertSlabPool(schema, max_slots=2, device="cpu", transfer_context=cuda_ctx)
        assert cuda_ctx.borrower_count == 0

        # Borrowed CUDA transfer_context rolls back cleanly when buffer allocation fails.
        monkeypatch.setattr(
            slab_mod,
            "_alloc_field_buffers",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("alloc failed")),
        )
        with pytest.raises(RuntimeError, match="alloc failed"):
            ExpertSlabPool(schema, max_slots=2, device="cuda", transfer_context=cuda_ctx)
        assert cuda_ctx.borrower_count == 0


@CUDA
def test_cuda_file_tensor_bypass_and_decode_pinning(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "cuda_experts.safetensors"
    t0 = _make_synthetic_expert(0, up_bytes=200, down_bytes=128, scale_len=4)
    t1 = _make_synthetic_expert(1, up_bytes=256, down_bytes=128, scale_len=4)
    _write_safetensors(
        ckpt_path,
        {
            "e0.up": t0["up"], "e0.down": t0["down"], "e0.scale": t0["scale"],
            "e1.up": t1["up"], "e1.down": t1["down"], "e1.scale": t1["scale"],
        },
    )
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    try:
        state_dict = LazyStateDict.open(ckpt_path)
        experts = [
            {
                "up": state_dict["e0.up"],
                "down": state_dict["e0.down"],
                "scale": state_dict["e0.scale"],
            },
            {
                "up": state_dict["e1.up"],
                "down": state_dict["e1.down"],
                "scale": state_dict["e1.scale"],
            },
        ]
        with (
            DeviceTransferContext("cuda") as ctx,
            ExpertSlabPool(schema, max_slots=2, device="cuda", transfer_context=ctx, pin_manager=pin_mgr) as pool,
        ):
            pool.register_group("file", experts)
            out_scale = torch.empty((2, 4), dtype=torch.float32, device="cuda")
            work_stream = torch.cuda.Stream()
            with torch.cuda.stream(work_stream), pool.waves("file", [0], bypass=True) as waves:
                w = next(waves)
                out_scale[0].copy_(w.views["scale"].index_select(0, w.expert_to_slot[0:1])[0])
            assert pin_mgr.stats.registrations == 0
            with torch.cuda.stream(work_stream), pool.waves("file", [1], bypass=False) as waves:
                w = next(waves)
                out_scale[1].copy_(w.views["scale"].index_select(0, w.expert_to_slot[1:2])[0])
            assert pin_mgr.stats.registrations > 0
            work_stream.synchronize()
            torch.testing.assert_close(out_scale[0].cpu(), t0["scale"])
            torch.testing.assert_close(out_scale[1].cpu(), t1["scale"])
        assert pin_mgr.stats.active_leases == 0
    finally:
        pin_mgr.clear()


@contextlib.contextmanager
def _strict_no_cuda_sync() -> Iterator[None]:
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)


def _gather_wave_to_gpu(wave: ExpertWave, gpu_scales: torch.Tensor, gpu_up_bytes: torch.Tensor) -> None:
    for eid in wave.expert_ids:
        slot_idx = wave.expert_to_slot[eid : eid + 1]
        gpu_scales[eid].copy_(wave.views["scale"].index_select(0, slot_idx)[0])
        gpu_up_bytes[eid].copy_(wave.views["up"].index_select(0, slot_idx)[0])


def _assert_gpu_gathered_experts(
    gpu_scales: torch.Tensor,
    gpu_up_bytes: torch.Tensor,
    experts: list[dict[str, torch.Tensor]],
) -> None:
    for eid, expert in enumerate(experts):
        torch.testing.assert_close(gpu_scales[eid].cpu(), expert["scale"], rtol=0, atol=0)
        up_len = expert["up"].numel()
        torch.testing.assert_close(gpu_up_bytes[eid, :up_len].cpu(), expert["up"], rtol=0, atol=0)


@CUDA
def test_cuda_non_default_stream_prefetch_overlap_and_resize(tmp_path: Path) -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 512, "down": 256, "scale": (torch.float32, (16,))})
    experts = [
        _make_synthetic_expert(i, up_bytes=400 if i % 2 == 0 else 512, down_bytes=256, scale_len=16)
        for i in range(6)
    ]
    ckpt_path = tmp_path / "moe_experts.safetensors"
    _write_safetensors(
        ckpt_path,
        {
            f"e{i}.{field}": tensor
            for i, expert in enumerate(experts)
            for field, tensor in expert.items()
        },
    )
    state_dict = LazyStateDict.open(ckpt_path)
    file_experts = [
        {field: state_dict[f"e{i}.{field}"] for field in ("up", "down", "scale")}
        for i in range(6)
    ]
    work_stream = torch.cuda.Stream(device=device)
    gpu_scales = torch.empty((6, 16), dtype=torch.float32, device=device)
    gpu_up_bytes = torch.zeros((6, 512), dtype=torch.uint8, device=device)

    try:
        with (
            DeviceTransferContext(device) as ctx,
            ExpertSlabPool(schema, max_slots=4, device=device, transfer_context=ctx, pin_manager=pin_mgr) as pool,
        ):
            pool.register_group("moe", file_experts)
            # Prefetch [0], verify overlap + early break commits async pre-staged E1, then run overlap waves.
            assert pool.prefetch("moe", [0], bypass=False) == 1
            assert pin_mgr.stats.registrations > 0
            with (
                torch.cuda.stream(work_stream),
                pool.waves("moe", [0, 1, 2], max_wave_slots=1) as waves,
            ):
                _ = next(waves)
            assert pool.stats().resident_experts == 2

            with _strict_no_cuda_sync():
                with torch.cuda.stream(work_stream), pool.waves("moe", [0, 1, 2, 3], max_wave_slots=1) as waves:
                    for w in waves:
                        _gather_wave_to_gpu(w, gpu_scales, gpu_up_bytes)

            # Heat expert 3, shrink 4 -> 3 on CUDA, and verify expert 3 remains a zero-sync hit.
            pool.commit_accepted([("moe", 3), ("moe", 3)])
            pool.resize(3)
            assert pool.max_slots == 3
            assert pool.stats().resident_experts == 3
            with _strict_no_cuda_sync():
                with torch.cuda.stream(work_stream), pool.waves("moe", [3]) as waves:
                    w3 = next(waves)
                    assert w3.is_hit_wave
                    _gather_wave_to_gpu(w3, gpu_scales, gpu_up_bytes)

                # Prefill bypass=True adds 0 new registrations for unseen [4, 5].
                regs_before = pin_mgr.stats.registrations
                with torch.cuda.stream(work_stream), pool.waves("moe", [4, 5], bypass=True, max_wave_slots=1) as waves:
                    for w in waves:
                        _gather_wave_to_gpu(w, gpu_scales, gpu_up_bytes)
            assert pin_mgr.stats.registrations == regs_before

            work_stream.synchronize()
            torch.cuda.synchronize(device)
            _assert_gpu_gathered_experts(gpu_scales, gpu_up_bytes, experts)
            assert pin_mgr.stats.active_leases == 0
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_zero_sync_all_resident_fast_path() -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 512, "down": 256, "scale": (torch.float32, (16,))})
    experts = [_make_synthetic_expert(i, up_bytes=512, down_bytes=256, scale_len=16) for i in range(4)]
    work_stream, other_stream = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    gpu_scales = torch.empty((4, 16), dtype=torch.float32, device=device)
    gpu_up_bytes = torch.zeros((4, 512), dtype=torch.uint8, device=device)
    other_scales = torch.empty((4, 16), dtype=torch.float32, device=device)
    other_up_bytes = torch.zeros((4, 512), dtype=torch.uint8, device=device)
    gpu_ids = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32, device=device)

    try:
        with (
            DeviceTransferContext(device) as ctx,
            ExpertSlabPool(schema, max_slots=4, device=device, transfer_context=ctx, pin_manager=pin_mgr) as pool,
        ):
            pool.register_group("moe", experts)
            with pool.waves("moe", [0, 1, 2, 3]) as waves:
                _ = list(waves)

            with _strict_no_cuda_sync():
                for stream, s_buf, u_buf in (
                    (work_stream, gpu_scales, gpu_up_bytes),
                    (other_stream, other_scales, other_up_bytes),
                    (work_stream, gpu_scales, gpu_up_bytes),
                ):
                    with torch.cuda.stream(stream), pool.waves("moe", gpu_ids) as waves:
                        for w in waves:
                            assert w.is_hit_wave
                            _gather_wave_to_gpu(w, s_buf, u_buf)

            torch.cuda.synchronize(device)
            assert pool.stats().fast_path_waves == 3
            _assert_gpu_gathered_experts(gpu_scales, gpu_up_bytes, experts)
            _assert_gpu_gathered_experts(other_scales, other_up_bytes, experts)
    finally:
        pin_mgr.clear()


@TRELLIS_MOE_CUDA
def test_cuda_variable_byte_trellis_moe_ffn_end_to_end() -> None:
    from piper_kernels.ops import MoEWeights, moe_ffn, prepare_input

    torch.manual_seed(42)
    device = torch.device("cuda")
    hidden_size, intermediate_size, group_size, block_size = 128, 64, 64, 16
    expert_dicts = _build_synthetic_trellis_experts(
        hidden_size=hidden_size, intermediate_size=intermediate_size, block_size=block_size
    )
    max_up_bytes = max(d["gate_up_qdata"].nbytes for d in expert_dicts)
    max_down_bytes = max(d["down_qdata"].nbytes for d in expert_dicts)
    assert expert_dicts[0]["gate_up_qdata"].nbytes < max_up_bytes
    assert expert_dicts[0]["down_qdata"].nbytes < max_down_bytes

    def _pad_stack(key: str, max_bytes: int) -> torch.Tensor:
        buf = torch.zeros((len(expert_dicts), max_bytes), dtype=torch.uint8, device=device)
        for i, item in enumerate(expert_dicts):
            src = item[key]
            buf[i, : src.numel()].copy_(src.to(device))
        return buf

    full_weights = MoEWeights.from_quantized(
        gate_up_qdata=_pad_stack("gate_up_qdata", max_up_bytes),
        gate_up_scale=torch.stack([d["gate_up_scale"] for d in expert_dicts]).to(device),
        down_qdata=_pad_stack("down_qdata", max_down_bytes),
        down_scale=torch.stack([d["down_scale"] for d in expert_dicts]).to(device),
        logical_dtype=torch.bfloat16,
        group_size=group_size,
        gate_up_block_scales=torch.stack([d["gate_up_block_scales"] for d in expert_dicts]).to(device),
        down_block_scales=torch.stack([d["down_block_scales"] for d in expert_dicts]).to(device),
        gate_up_row_offsets=torch.stack([d["gate_up_row_offsets"] for d in expert_dicts]).to(device),
        down_row_offsets=torch.stack([d["down_row_offsets"] for d in expert_dicts]).to(device),
        gate_up_block_size=block_size,
        down_block_size=block_size,
    )

    x = torch.randn((3, hidden_size), dtype=torch.bfloat16, device=device)
    topk_ids = torch.tensor([[0, 2], [1, 3], [0, 3]], dtype=torch.int32, device=device)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], dtype=torch.float32, device=device)
    expected = moe_ffn(x, full_weights, topk_ids, topk_weights)

    schema = SlotSchema({
        "gate_up_qdata": max_up_bytes,
        "down_qdata": max_down_bytes,
        "gate_up_block_scales": (torch.uint8, tuple(expert_dicts[0]["gate_up_block_scales"].shape)),
        "down_block_scales": (torch.uint8, tuple(expert_dicts[0]["down_block_scales"].shape)),
        "gate_up_scale": (torch.float32, tuple(expert_dicts[0]["gate_up_scale"].shape)),
        "down_scale": (torch.float32, tuple(expert_dicts[0]["down_scale"].shape)),
        "gate_up_row_offsets": (torch.int32, tuple(expert_dicts[0]["gate_up_row_offsets"].shape)),
        "down_row_offsets": (torch.int32, tuple(expert_dicts[0]["down_row_offsets"].shape)),
    })
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    try:
        with ExpertSlabPool(schema, max_slots=2, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("layer0", expert_dicts)
            assert pool.prefetch("layer0", [0, 1]) == 2

            streamed_out = torch.empty_like(x)
            wave_log: list[tuple[int, bool, tuple[int, ...]]] = []
            with pool.waves("layer0", topk_ids) as waves:
                prepared: Any = None
                for wave in waves:
                    wave_log.append((wave.index, wave.is_hit_wave, wave.expert_ids))
                    slot_weights = MoEWeights.from_quantized(
                        gate_up_qdata=wave.views["gate_up_qdata"],
                        gate_up_scale=wave.views["gate_up_scale"],
                        down_qdata=wave.views["down_qdata"],
                        down_scale=wave.views["down_scale"],
                        logical_dtype=torch.bfloat16,
                        group_size=group_size,
                        gate_up_block_scales=wave.views["gate_up_block_scales"],
                        down_block_scales=wave.views["down_block_scales"],
                        gate_up_row_offsets=wave.views["gate_up_row_offsets"],
                        down_row_offsets=wave.views["down_row_offsets"],
                        gate_up_block_size=block_size,
                        down_block_size=block_size,
                    )
                    if prepared is None:
                        prepared = prepare_input(x, slot_weights)
                    moe_ffn(
                        x, slot_weights, topk_ids, topk_weights,
                        expert_to_slot=wave.expert_to_slot, out=streamed_out,
                        accumulate=wave.index > 0, prepared_input=prepared,
                        active_slots_hint=wave.active_slots_hint,
                    )
        torch.cuda.synchronize(device)
        assert wave_log == [(0, True, (0, 1)), (1, False, (2, 3))]
        torch.testing.assert_close(streamed_out, expected, rtol=3e-2, atol=3e-2)
        wave_split_out = torch.empty_like(x)
        prep = prepare_input(x, full_weights)
        moe_ffn(
            x, full_weights, topk_ids, topk_weights,
            expert_to_slot=torch.tensor([0, 1, -1, -1], dtype=torch.int32, device=device),
            out=wave_split_out, accumulate=False, prepared_input=prep, active_slots_hint=2,
        )
        moe_ffn(
            x, full_weights, topk_ids, topk_weights,
            expert_to_slot=torch.tensor([-1, -1, 2, 3], dtype=torch.int32, device=device),
            out=wave_split_out, accumulate=True, prepared_input=prep, active_slots_hint=2,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(streamed_out, wave_split_out, rtol=0, atol=0)
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_expert_slab_pool_under_torch_compile_fullgraph(
    request: pytest.FixtureRequest,
) -> None:
    torch.compiler.reset()
    request.addfinalizer(torch.compiler.reset)
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    try:
        with ExpertSlabPool(schema, max_slots=4, device=device, pin_manager=pin_mgr) as pool:
            experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(2)]
            pool.register_group("moe", experts)

            with pool.waves("moe", [0, 1]) as waves:
                w = next(waves)
                s0 = int(w.expert_to_slot[0].item())

                def compiled_step(up_pool: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
                    return up_pool[s0].to(torch.float32).sum() + scales[s0].sum()

                fn = torch.compile(compiled_step, fullgraph=True)
                out1 = fn(w.views["up"], w.views["scale"])
                out2 = fn(w.views["up"], w.views["scale"])
                torch.cuda.synchronize(device)

                expected = experts[0]["up"].to(device, torch.float32).sum() + experts[0]["scale"].to(device).sum()
                torch.testing.assert_close(out1, expected)
                torch.testing.assert_close(out2, expected)
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_wave_release_failure_retries_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(2)]
    orig_release = StreamLease.release
    fail_mode = "once"
    calls = 0

    def _flaky_release(self_lease: StreamLease, stream: torch.cuda.Stream | None = None) -> None:
        nonlocal calls
        calls += 1
        if fail_mode == "always" or (fail_mode == "once" and calls == 1):
            raise RuntimeError("transient release failure")
        orig_release(self_lease, stream)

    try:
        with ExpertSlabPool(schema, max_slots=1, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("moe", experts)
            monkeypatch.setattr(StreamLease, "release", _flaky_release)

            # Transient error during loop-end release must recover on the generator finally retry.
            with pytest.raises(RuntimeError, match="transient release failure"):
                with pool.waves("moe", [0]) as waves:
                    _ = list(waves)
            assert pool._slots[0].active_readers == 0
            with pool.waves("moe", [1]) as waves:
                _ = list(waves)

            # Escaping error hands ownership to the pool, protects slot 0, and self-heals when cleared.
            fail_mode = "always"
            with pytest.raises(RuntimeError, match="transient release failure"):
                with pool.waves("moe", [1]) as waves:
                    _ = next(waves)
            assert pool._slots[0].active_readers > 0
            with pytest.raises(RuntimeError, match="No unleased expert slot"):
                with pool.waves("moe", [0]) as waves:
                    _ = list(waves)

            fail_mode = "none"
            _ = pool.stats()
            assert pool._slots[0].active_readers == 0
            with pool.waves("moe", [0]) as waves:
                _ = list(waves)
        assert pin_mgr.stats.active_leases == 0
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_persistent_release_failure_closes_via_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(2)]
    alt_stream = torch.cuda.Stream(device=device)
    orig_sync_reset = StreamLease.synchronize_and_reset
    sync_calls = 0

    def _always_fail_release(_self_lease: StreamLease, _stream: torch.cuda.Stream | None = None) -> None:
        raise RuntimeError("permanent release failure")

    def _fail_first_sync(self_lease: StreamLease, *, preserve_staged: bool = False) -> None:
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise RuntimeError("sync failed")
        orig_sync_reset(self_lease, preserve_staged=preserve_staged)

    try:
        pool = ExpertSlabPool(schema, max_slots=2, device=device, pin_manager=pin_mgr)
        pool.register_group("moe", experts)
        monkeypatch.setattr(StreamLease, "release", _always_fail_release)
        orig_stream = torch.cuda.current_stream(device)
        try:
            with pytest.raises(RuntimeError, match="permanent release failure"):
                with pool.waves("moe", [0]) as waves:
                    _ = next(waves)
                    torch.cuda.set_stream(alt_stream)
        finally:
            torch.cuda.set_stream(orig_stream)

        assert pool._slots[0].active_readers > 0
        with monkeypatch.context() as patch:
            patch.setattr(StreamLease, "synchronize_and_reset", _fail_first_sync)
            with pytest.raises(RuntimeError, match="sync failed"):
                pool.close()
        assert pool._closing
        assert not pool._closed
        assert not pool.is_open
        with pytest.raises(RuntimeError, match="closed"), pool.waves("moe", [0]):
            pass
        pool.close()
        assert pool._closed
        assert not pool.is_open
        assert pin_mgr.stats.active_leases == 0
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_record_stream_failure_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(2)]
    alt_stream = torch.cuda.Stream(device=device)
    orig_record_stream = StreamLease.record_stream
    fail_record = False

    def _maybe_fail_record(self_lease: StreamLease, stream: torch.cuda.Stream) -> None:
        if fail_record and stream == alt_stream:
            raise RuntimeError("record_stream failure")
        orig_record_stream(self_lease, stream)

    try:
        with ExpertSlabPool(schema, max_slots=2, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("moe", experts)
            with pool.waves("moe", [0, 1]) as waves:
                _ = list(waves)
            monkeypatch.setattr(StreamLease, "record_stream", _maybe_fail_record)

            orig_stream = torch.cuda.current_stream(device)
            fail_record = True
            try:
                with pytest.raises(RuntimeError, match="record_stream failure"):
                    with pool.waves("moe", [0]) as waves:
                        _ = next(waves)
                        torch.cuda.set_stream(alt_stream)
            finally:
                torch.cuda.set_stream(orig_stream)
                fail_record = False
            assert pool._slots[0].active_readers > 0
            assert pool._slots[0].lease is not None and pool._slots[0].lease.is_acquired
            _ = pool.stats()
            assert pool._slots[0].active_readers == 0
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_resize_oom_and_transient_drop_preserve_staged_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import piper_offload.expert_slab_pool as slab_mod

    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(4)]

    try:
        with ExpertSlabPool(schema, max_slots=3, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("moe", experts)
            with pool.waves("moe", [0, 1]) as waves:
                _ = list(waves)
            with pool.waves("moe", [2], bypass=True) as waves:
                _ = list(waves)

            # OOM during _alloc_field_buffers leaves CUDA StreamLeases staged and hit-readable.
            with monkeypatch.context() as patch:
                patch.setattr(
                    slab_mod,
                    "_alloc_field_buffers",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cuda oom")),
                )
                with pytest.raises(RuntimeError, match="cuda oom"):
                    pool.resize(4)
            misses_before = pool.stats().misses
            with pool.waves("moe", [0, 1]) as ws:
                w = next(ws)
                assert w.is_hit_wave
                torch.cuda.synchronize(device)
                _assert_wave_contents(w, experts)
            assert pool.stats().misses == misses_before

            # Grow drops transient slot [2]; all-resident fast-path tables clear on shrink.
            pool.resize(4)
            assert pool.stats().resident_experts == 2
            assert pool.stats().transient_slots == 0
            with pool.waves("moe", [0, 1, 2, 3]) as waves:
                _ = list(waves)
            with pool.waves("moe", torch.tensor([0, 1], dtype=torch.int32, device=device)) as waves:
                assert next(waves).is_hit_wave
            assert pool.stats().fast_path_waves == 1
            pool.resize(2)
            assert pool._all_resident_tables == {}
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_resize_copy_failure_syncs_stream_and_preserves_old_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(4)]

    try:
        with ExpertSlabPool(schema, max_slots=3, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("moe", experts)
            with pool.waves("moe", [0, 1]) as waves:
                _ = list(waves)

            sync_calls = 0
            real_sync = pool._sync_resize_stream
            real_stage = StreamLease.stage_with
            stage_calls = 0

            def _spy_sync(stream: torch.cuda.Stream) -> BaseException | None:
                nonlocal sync_calls
                sync_calls += 1
                return real_sync(stream)

            def _fail_second_stage(self_lease: StreamLease, fn: Any, stream: torch.cuda.Stream) -> None:
                nonlocal stage_calls
                stage_calls += 1
                if stage_calls == 2:
                    raise RuntimeError("mid-copy failure")
                real_stage(self_lease, fn, stream)

            with monkeypatch.context() as patch:
                patch.setattr(pool, "_sync_resize_stream", _spy_sync)
                patch.setattr(StreamLease, "stage_with", _fail_second_stage)
                with pytest.raises(RuntimeError, match="mid-copy failure"):
                    pool.resize(4)
            assert sync_calls == 1
            misses_before = pool.stats().misses
            with pool.waves("moe", [0, 1]) as ws:
                w = next(ws)
                assert w.is_hit_wave
                torch.cuda.synchronize(device)
                _assert_wave_contents(w, experts)
            assert pool.stats().misses == misses_before
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_resize_deferred_interrupt_clears_pending_and_blocks_concurrent_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.conftest import Interrupt

    device = torch.device("cuda")
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (8,))})
    experts = [_make_synthetic_expert(i, up_bytes=256, down_bytes=128) for i in range(2)]
    alt_stream = torch.cuda.Stream(device=device)

    try:
        with ExpertSlabPool(schema, max_slots=2, device=device, pin_manager=pin_mgr) as pool:
            pool.register_group("moe", experts)
            orig_stream = torch.cuda.current_stream(device)
            with monkeypatch.context() as patch:
                patch.setattr(
                    StreamLease,
                    "release",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("rel fail")),
                )
                try:
                    with pytest.raises(RuntimeError, match="rel fail"), pool.waves("moe", [0]) as waves:
                        _ = next(waves)
                        torch.cuda.set_stream(alt_stream)
                finally:
                    torch.cuda.set_stream(orig_stream)
            assert pool._slots[0].active_readers == 1

            orig_sync = StreamLease.synchronize_and_reset
            interrupted = False

            def _interrupt_once(self_lease: StreamLease, *, preserve_staged: bool = False) -> None:
                nonlocal interrupted
                if not interrupted:
                    interrupted = True
                    raise Interrupt("sync interrupt")
                orig_sync(self_lease, preserve_staged=preserve_staged)

            with monkeypatch.context() as patch:
                patch.setattr(StreamLease, "synchronize_and_reset", _interrupt_once)
                with pytest.raises(Interrupt, match="sync interrupt"):
                    pool.resize(3)
            assert pool._slots[0].active_readers == 0
            assert not pool._wave_releases.pending
            with pool.waves("moe", [0]) as waves:
                assert next(waves).is_hit_wave

            with pool._lock:
                pool._resizing = True
            try:
                for fn, msg in (
                    (lambda: pool.views, "resizing"),
                    (lambda: pool.prefetch("moe", [1]), "resizing"),
                    (pool.close, "resize work is active"),
                ):
                    with pytest.raises(RuntimeError, match=msg):
                        fn()
                with pytest.raises(RuntimeError, match="resizing"), pool.waves("moe", [0]):
                    pass
            finally:
                with pool._lock:
                    pool._resizing = False
    finally:
        pin_mgr.clear()


@CUDA
def test_cuda_fast_path_rejects_device_mismatch_on_expert_ids() -> None:
    schema = SlotSchema({"up": 128, "down": 128, "scale": (torch.float32, (4,))})
    experts = [_make_synthetic_expert(i, up_bytes=128, down_bytes=128, scale_len=4) for i in range(2)]
    with ExpertSlabPool(schema, max_slots=2, device="cpu") as pool:
        pool.register_group("moe", experts)
        with pool.waves("moe", [0, 1]) as waves:
            _ = list(waves)
        cuda_ids = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="does not match pool device"):
            with pool.waves("moe", cuda_ids) as waves:
                _ = list(waves)


def _write_file_tensor_experts(
    path: Path,
    experts: list[dict[str, torch.Tensor]],
    *,
    reshape_arena_2d: bool = False,
) -> list[dict[str, FileBackedTensor]]:
    """Pack expert tensors into one binary file and return handle-free :class:`FileBackedTensor` descriptors."""
    payload = bytearray()
    layout: list[dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]]] = []
    for expert in experts:
        spec: dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]] = {}
        for name, tensor in expert.items():
            contig = tensor.detach().cpu().contiguous()
            offset = len(payload)
            raw = ctypes.string_at(contig.data_ptr(), contig.nbytes) if contig.nbytes > 0 else b""
            payload.extend(raw)
            shape = tuple(contig.shape)
            if reshape_arena_2d and name == "up" and len(shape) == 1 and shape[0] % 2 == 0:
                shape = (2, shape[0] // 2)
            spec[name] = (offset, contig.nbytes, contig.dtype, shape)
        layout.append(spec)
    path.write_bytes(bytes(payload))
    with path.open("rb") as f:
        ref = FileRef.from_fd(path, f.fileno())
    return [
        {
            name: FileBackedTensor(ref, off, dtype, shape)
            for name, (off, _nbytes, dtype, shape) in spec.items()
        }
        for spec in layout
    ]


def _install_file_read_spies(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    read_spans: list[tuple[int, int]] = []
    orig_read_exact = file_tensor_module._read_opened_exact
    orig_read_into = DirectFileReader.read_into
    orig_read_aligned = DirectFileReader.read_aligned

    def spy_read_exact(handle: Any, file_offset: int, target: memoryview) -> None:
        read_spans.append((file_offset, len(target)))
        orig_read_exact(handle, file_offset, target)

    def spy_read_into(self: DirectFileReader, requests: Any) -> None:
        for req in requests:
            read_spans.append((req.source.offset, req.source.length))
        orig_read_into(self, requests)

    def spy_read_aligned(
        self: DirectFileReader,
        file: Any,
        aligned_offset: int,
        aligned_length: int,
        min_required_bytes: int,
        dst: memoryview,
    ) -> int:
        read_spans.append((aligned_offset, aligned_length))
        return orig_read_aligned(self, file, aligned_offset, aligned_length, min_required_bytes, dst)

    monkeypatch.setattr(file_tensor_module, "_read_opened_exact", spy_read_exact)
    monkeypatch.setattr(DirectFileReader, "read_into", spy_read_into)
    monkeypatch.setattr(DirectFileReader, "read_aligned", spy_read_aligned)
    return read_spans


def test_file_tensor_expert_slab_pool_validation_without_disk_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = [_make_synthetic_expert(0, up_bytes=192, down_bytes=96, scale_len=4)]
    ft_experts = _write_file_tensor_experts(tmp_path / "val_ft_experts.bin", expected)
    read_spans = _install_file_read_spies(monkeypatch)
    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    ref = ft_experts[0]["up"].file_ref

    with ExpertSlabPool(schema, max_slots=2, device="cpu") as pool:
        with pytest.raises(ValueError, match="must be torch.uint8"):
            pool.register_group(
                "bad_dtype",
                [{
                    "up": FileBackedTensor(ref, 0, torch.int8, (64,)),
                    "down": ft_experts[0]["down"],
                    "scale": ft_experts[0]["scale"],
                }],
            )
        with pytest.raises(ValueError, match="must lie in"):
            pool.register_group(
                "empty_drawer",
                [{
                    "up": FileBackedTensor(ref, 0, torch.uint8, (0,)),
                    "down": ft_experts[0]["down"],
                    "scale": ft_experts[0]["scale"],
                }],
            )
        with pytest.raises(ValueError, match="must lie in"):
            pool.register_group(
                "oversized_drawer",
                [{
                    "up": FileBackedTensor(ref, 0, torch.uint8, (257,)),
                    "down": ft_experts[0]["down"],
                    "scale": ft_experts[0]["scale"],
                }],
            )
        with pytest.raises(ValueError, match="expected"):
            pool.register_group(
                "bad_field",
                [{
                    "up": ft_experts[0]["up"],
                    "down": ft_experts[0]["down"],
                    "scale": FileBackedTensor(ref, 0, torch.float32, (2,)),
                }],
            )
        assert read_spans == []


def test_file_tensor_expert_slab_pool_cpu_lazy_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = [
        _make_synthetic_expert(0, up_bytes=192, down_bytes=96, scale_len=4),
        _make_synthetic_expert(1, up_bytes=256, down_bytes=128, scale_len=4),
        _make_synthetic_expert(2, up_bytes=128, down_bytes=64, scale_len=4),
    ]
    ft_experts = _write_file_tensor_experts(tmp_path / "cpu_ft_experts.bin", expected, reshape_arena_2d=True)
    assert ft_experts[0]["up"].ndim == 2
    read_spans = _install_file_read_spies(monkeypatch)

    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    pm = PinManager(max_pinned_bytes=0, max_private_bytes=0)
    try:
        with ExpertSlabPool(schema, max_slots=3, device="cpu", pin_manager=pm) as pool:
            pool.register_group("ft_moe", ft_experts)
            assert read_spans == []

            # Cold miss on expert 0 reads ONLY expert 0's valid byte lengths (192, 96, 16).
            with pool.waves("ft_moe", [0]) as waves:
                _assert_wave_contents(next(waves), expected)
            assert read_spans == [
                (ft_experts[0]["up"].offset, 192),
                (ft_experts[0]["down"].offset, 96),
                (ft_experts[0]["scale"].offset, 16),
            ]

            # Warm cache hit performs zero disk reads; cold miss on expert 2 reads only expert 2.
            read_spans.clear()
            with pool.waves("ft_moe", [0]) as waves:
                w_hit = next(waves)
                assert w_hit.is_hit_wave
                _assert_wave_contents(w_hit, expected)
            assert read_spans == []

            with pool.waves("ft_moe", [2]) as waves:
                _assert_wave_contents(next(waves), expected)
            assert read_spans == [
                (ft_experts[2]["up"].offset, 128),
                (ft_experts[2]["down"].offset, 64),
                (ft_experts[2]["scale"].offset, 16),
            ]

            # Mixed group (FileBackedTensor + plain CPU torch.Tensor) works cleanly.
            read_spans.clear()
            mixed: list[dict[str, torch.Tensor | FileBackedTensor]] = [
                {"up": ft_experts[1]["up"], "down": ft_experts[1]["down"], "scale": expected[1]["scale"]}
            ]
            pool.register_group("mixed", mixed)
            assert read_spans == []
            with pool.waves("mixed", [0]) as waves:
                _assert_wave_contents(next(waves), [expected[1]])
            assert read_spans == [
                (ft_experts[1]["up"].offset, 256),
                (ft_experts[1]["down"].offset, 128),
            ]
    finally:
        pm.clear()


@CUDA
def test_cuda_file_tensor_expert_slab_pool_bypass_and_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = [
        _make_synthetic_expert(10, up_bytes=200, down_bytes=96, scale_len=4),
        _make_synthetic_expert(11, up_bytes=256, down_bytes=128, scale_len=4),
        _make_synthetic_expert(12, up_bytes=160, down_bytes=112, scale_len=4),
    ]
    ft_experts = _write_file_tensor_experts(tmp_path / "cuda_ft_experts.bin", expected, reshape_arena_2d=True)
    disk_reads = _install_file_read_spies(monkeypatch)

    schema = SlotSchema({"up": 256, "down": 128, "scale": (torch.float32, (4,))})
    pin_mgr = PinManager(max_pinned_bytes=64 * 1024 * 1024, max_private_bytes=0)
    work_stream = torch.cuda.Stream()
    out_scale = torch.empty((3, 4), dtype=torch.float32, device="cuda")
    out_up = torch.zeros((3, 256), dtype=torch.uint8, device="cuda")

    try:
        with (
            DeviceTransferContext("cuda") as ctx,
            ExpertSlabPool(schema, max_slots=2, device="cuda", transfer_context=ctx, pin_manager=pin_mgr) as pool,
        ):
            pool.register_group("ft_cuda", ft_experts)
            assert disk_reads == []

            # bypass=True: 0 new registrations, lazy read of expert 0 only, zero sync on CUDA stream.
            torch.cuda.synchronize()
            with _strict_no_cuda_sync():
                with torch.cuda.stream(work_stream), pool.waves("ft_cuda", [0], bypass=True) as waves:
                    _gather_wave_to_gpu(next(waves), out_scale, out_up)
            assert pin_mgr.stats.registrations == 0
            assert disk_reads == [
                (ft_experts[0]["up"].offset, 200),
                (ft_experts[0]["down"].offset, 96),
                (ft_experts[0]["scale"].offset, 16),
            ]

            # bypass=False: pins expert 1 into Tier 2a via DirectFileReader and stages onto CUDA.
            disk_reads.clear()
            with torch.cuda.stream(work_stream), pool.waves("ft_cuda", [1], bypass=False) as waves:
                _gather_wave_to_gpu(next(waves), out_scale, out_up)
            assert pin_mgr.stats.registrations == 3
            assert sorted(disk_reads) == sorted([
                (ft_experts[1]["up"].offset, 256),
                (ft_experts[1]["down"].offset, 128),
                (ft_experts[1]["scale"].offset, 16),
            ])

            # Evict expert 1, then reload it from warm Tier 2a with zero disk reads.
            with torch.cuda.stream(work_stream), pool.waves("ft_cuda", [2], bypass=True) as waves:
                _gather_wave_to_gpu(next(waves), out_scale, out_up)
            with torch.cuda.stream(work_stream), pool.waves("ft_cuda", [0, 2], bypass=False) as waves:
                _ = list(waves)
            disk_reads.clear()
            with torch.cuda.stream(work_stream), pool.waves("ft_cuda", [1], bypass=False) as waves:
                _gather_wave_to_gpu(next(waves), out_scale, out_up)
            assert disk_reads == []

            work_stream.synchronize()
            _assert_gpu_gathered_experts(out_scale, out_up, expected)
        assert pin_mgr.stats.active_leases == 0
    finally:
        pin_mgr.clear()
    assert pin_mgr.stats.pinned_bytes == 0
