# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Comprehensive Rev 3 unit, parity, admission-control, and failure-path tests for Phase 1 Expert-Major MoE."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Optional
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    magi2_flagship_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels import fitq2_moe_bank as bank_mod
from magi2_fitq.kernels import triton_grouped_int8 as tgi_mod
from magi2_fitq.kernels.fitq2_moe_bank import (
    FITQMHLMoEBank,
    Fitq2HeadWeights,
    HeadExecPlan,
    _HeadExecPlan,
    _plan_expert_groups,
    estimate_moe_routed_row_bytes,
    execute_fitq2_head,
    get_moe_exec_stats,
    reset_moe_exec_stats,
    resolve_head_exec_plan,
)
from magi2_fitq.kernels.head_parallel_moe import HeadParallelMoEExecutor
from magi2_fitq.kernels.triton_grouped_int8 import (
    _experts_bucket,
    _make_autotune_key,
    route_head_tokens,
    route_head_tokens_chunked,
)
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    sha256_file,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.lora import (
    BatchedExpertLoRA,
    LoRALinearAdapter,
    MoEHeadLoRAAdapter,
)
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.runtime_policy import (
    GiB,
    LEGACY_POLICY,
    MiB,
    plan_head_shards,
    resolve_runtime_policy,
)
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank

_RUN_CUDA = torch.cuda.is_available() and os.environ.get("MAGI2_RUN_CUDA_TESTS") == "1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_stream_index(heads: list[Fitq2HeadWeights]) -> dict[tuple[str, bytes], tuple[int, int]]:
    """Map `(role, raw_expert_stream_bytes) -> (head_idx, expert_idx)` for exact decode spying."""
    idx: dict[tuple[str, bytes], tuple[int, int]] = {}
    for h_i, hw in enumerate(heads):
        w13_cpu = hw.w13_streams.detach().cpu().contiguous()
        w2_cpu = hw.w2_streams.detach().cpu().contiguous()
        for e_i in range(w13_cpu.shape[0]):
            idx[("w13", w13_cpu[e_i].numpy().tobytes())] = (h_i, e_i)
        for e_i in range(w2_cpu.shape[0]):
            idx[("w2", w2_cpu[e_i].numpy().tobytes())] = (h_i, e_i)
    return idx


def _identify_decoded_experts(
    streams_3d: torch.Tensor,
    n_out: int,
    d_expert: int,
    stream_index: dict[tuple[str, bytes], tuple[int, int]],
) -> tuple[Optional[int], str, list[int]]:
    """Identify `(head_idx, role, [global_expert_ids...])` for a `_decode_bank_s8_centered` call."""
    role = "w13" if n_out == 2 * d_expert else "w2"
    s_cpu = streams_3d.detach().cpu().contiguous()
    found_head: Optional[int] = None
    experts: list[int] = []
    for i in range(s_cpu.shape[0]):
        key = (role, s_cpu[i].numpy().tobytes())
        match = stream_index.get(key)
        if match is not None:
            h_i, e_i = match
            if found_head is None:
                found_head = h_i
            experts.append(e_i)
    return found_head, role, experts


def _make_combined_lora(
    num_experts: int,
    d_head: int,
    d_expert: int,
    rank: int = 4,
    seed: int = 909,
) -> MoEHeadLoRAAdapter:
    """Create a `MoEHeadLoRAAdapter` containing BOTH batched 3D and sparse per-expert W13/W2 adapters."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ba13 = BatchedExpertLoRA(
        lora_a=torch.randn((num_experts, rank, d_head), dtype=torch.float32, generator=gen) * 0.08,
        lora_b=torch.randn((num_experts, 2 * d_expert, rank), dtype=torch.float32, generator=gen) * 0.08,
        scale=0.6,
        out_slice=None,
    )
    ba2 = BatchedExpertLoRA(
        lora_a=torch.randn((num_experts, rank, d_expert), dtype=torch.float32, generator=gen) * 0.08,
        lora_b=torch.randn((num_experts, d_head, rank), dtype=torch.float32, generator=gen) * 0.08,
        scale=0.6,
        out_slice=None,
    )
    # Sparse adapters spanning multiple expert groups (including non-zero offsets & sliced gate/up outputs)
    w13_sparse: dict[int, tuple[LoRALinearAdapter, ...]] = {}
    for e_i, sl in ((0, None), (4, (0, d_expert, 1)), (7, (d_expert, 2 * d_expert, 1)), (11, None)):
        if e_i < num_experts:
            out_dim = 2 * d_expert if sl is None else (sl[1] - sl[0])
            ad = LoRALinearAdapter(
                lora_a=torch.randn((rank, d_head), dtype=torch.float32, generator=gen) * 0.1,
                lora_b=torch.randn((out_dim, rank), dtype=torch.float32, generator=gen) * 0.1,
                scale=0.9,
                out_slice=sl,
            )
            w13_sparse[e_i] = (ad,)
    w2_sparse: dict[int, tuple[LoRALinearAdapter, ...]] = {}
    for e_i in (1, 5, 9, 14):
        if e_i < num_experts:
            ad = LoRALinearAdapter(
                lora_a=torch.randn((rank, d_expert), dtype=torch.float32, generator=gen) * 0.1,
                lora_b=torch.randn((d_head, rank), dtype=torch.float32, generator=gen) * 0.1,
                scale=0.9,
                out_slice=None,
            )
            w2_sparse[e_i] = (ad,)
    return MoEHeadLoRAAdapter(
        w13_batched=(ba13,),
        w2_batched=(ba2,),
        w13_sparse=w13_sparse,
        w2_sparse=w2_sparse,
    )


def _tiny_expert_major_cfg(num_heads: int = 4, num_experts: int = 8) -> Magi2Config:
    return Magi2Config(
        variant="flagship",
        num_layers=2,
        hidden_size=64,
        head_dim=16,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        intermediate_size=64,
        mm_layers=(0,),
        use_multimodal_rope=True,
        use_attn_sinks=True,
        swiglu_layout="chunked",
        mhc=Magi2MHCConfig(enabled=True, style="flagship", num_stream=2, sinkhorn_iters=5),
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=num_experts,
            top_k=2,
            route_scale=1.5,
            num_heads=num_heads,
            moe_layers=(1,),
            expert_intermediate_size=32,
            shared_expert_intermediate_size=32,
            modality_specific_expert_intermediate_size=32,
            split_merge_intermediate_size=num_heads * 32,
            score_func="sigmoid",
            route_norm=True,
        ),
        sampling=Magi2SamplingConfig(time_channel_dim=8),
    )


# ---------------------------------------------------------------------------
# CPU Unit, Parity, Admission Control, and Failure-Path Tests
# ---------------------------------------------------------------------------


class TestExpertMajorMoECPU(unittest.TestCase):
    # 1. Shared-Routing GEMM-Only Parity Across FITQ 2.0 Codes (CPU FP32)
    def test_shared_routing_gemm_parity_cpu_all_codes(self) -> None:
        """Identical `precomputed_routing` fed to `token_major` vs `expert_major` matches across all FITQ 2.0 codes."""
        num_experts, d_head, d_expert, seq_len, top_k = 16, 32, 32, 32, 2
        torch.manual_seed(101)
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(num_experts, d_head, dtype=torch.float32) * 0.2
        eb = torch.randn(num_experts, dtype=torch.float32) * 0.05
        precomputed = route_head_tokens(
            x_h, rw, eb, top_k=top_k, route_scale=1.5, score_func="sigmoid", route_norm=True, stable_sort=True
        )

        for code in ("fq1", "fq2", "fq3", "fq4", "fq5", "fq5p5"):
            hw, _, _ = _make_valid_synthetic_head_bank(
                code,
                num_experts=num_experts,
                d_head=d_head,
                d_expert=d_expert,
                layer_idx=2,
                head_idx=0,
                seed=42,
            )
            y_tm = execute_fitq2_head(
                x_h,
                hw,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                max_activation_bytes=1 << 30,
                moe_execution_mode="token_major",
                decode_granularity="full_head",
                precomputed_routing=precomputed,
            )
            tol = 1e-6 if code in ("fq1", "fq2", "fq3", "fq4") else 1e-5
            for group_size in (1, 4, 16):
                with self.subTest(code=code, group_size=group_size):
                    y_em = execute_fitq2_head(
                        x_h,
                        hw,
                        rw,
                        eb,
                        top_k=top_k,
                        route_scale=1.5,
                        max_activation_bytes=1 << 30,
                        moe_execution_mode="expert_major",
                        expert_group_size=group_size,
                        decode_granularity="expert_group",
                        precomputed_routing=precomputed,
                    )
                    max_abs = float((y_em - y_tm).abs().max().item())
                    self.assertLess(
                        max_abs, tol, f"code={code}, group_size={group_size}: max_abs={max_abs:.3e} >= {tol}"
                    )

    # 2. 4-Way Ablation Matrix Smoke & Parity (Modes A / B / C / D)
    def test_four_way_ablation_matrix_parity_and_telemetry(self) -> None:
        """Verify Modes A/B/C/D produce identical mathematical outputs and exact telemetry."""
        torch.manual_seed(303)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 32, 32, 36, 2
        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq3",
            num_experts=num_experts,
            d_head=d_head,
            d_expert=d_expert,
            layer_idx=1,
            head_idx=0,
            seed=13,
        )
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(num_experts, d_head, dtype=torch.float32) * 0.2
        eb = torch.randn(num_experts, dtype=torch.float32) * 0.05

        row_b = estimate_moe_routed_row_bytes(
            d_head=d_head,
            d_expert=d_expert,
            uses_fused_w13_swiglu=False,
            uses_triton_w13=False,
            uses_triton_w2=False,
        )
        # Multi-chunk budget so Mode B also exercises chunked grouped decode!
        multi_chunk_budget = max(1, 12 * top_k * row_b)

        modes = (
            ("A", "token_major", "full_head", 4),
            ("B", "token_major", "expert_group", 4),
            ("C", "expert_major", "full_head", 4),
            ("D", "expert_major", "expert_group", 4),
        )
        outputs: dict[str, torch.Tensor] = {}

        for label, exec_mode, gran, g_sz in modes:
            with self.subTest(mode=label, exec_mode=exec_mode, gran=gran):
                reset_moe_exec_stats()
                y = execute_fitq2_head(
                    x_h,
                    hw,
                    rw,
                    eb,
                    top_k=top_k,
                    route_scale=1.5,
                    max_activation_bytes=multi_chunk_budget,
                    moe_execution_mode=exec_mode,
                    expert_group_size=g_sz,
                    decode_granularity=gran,
                    stable_sort=True,
                )
                stats = get_moe_exec_stats()
                outputs[label] = y

                self.assertEqual(stats["last_requested_mode"], exec_mode)
                self.assertEqual(stats["last_resolved_mode"], exec_mode)
                self.assertEqual(stats["last_decode_granularity"], gran)
                if exec_mode == "token_major":
                    self.assertGreaterEqual(int(stats["token_major_calls"]), 1)
                    self.assertEqual(int(stats["expert_major_calls"]), 0)
                else:
                    self.assertGreaterEqual(int(stats["expert_major_calls"]), 1)
                    self.assertEqual(int(stats["token_major_calls"]), 0)
                if gran == "full_head":
                    self.assertGreaterEqual(int(stats["full_head_decode_calls"]), 1)
                    self.assertEqual(int(stats["grouped_decode_calls"]), 0)
                else:
                    self.assertGreaterEqual(int(stats["grouped_decode_calls"]), 1)
                    self.assertEqual(int(stats["full_head_decode_calls"]), 0)

        ref = outputs["A"]
        for label in ("B", "C", "D"):
            max_abs = float((outputs[label] - ref).abs().max().item())
            self.assertLess(max_abs, 1e-5, f"Mode {label} vs Mode A max_abs={max_abs:.3e}")

    # 3. Mega-Hot 95% Skew Single-Decode Sub-Slicing
    def test_mega_hot_95pct_skew_single_decode_subslicing(self) -> None:
        """Force >=95% tokens into `e_hot` with tight budget: decode `e_hot` ONCE, sub-slice multiple times."""
        torch.manual_seed(404)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 32, 32, 128, 1
        e_hot = 5
        e_cold = 11

        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq3",
            num_experts=num_experts,
            d_head=d_head,
            d_expert=d_expert,
            layer_idx=3,
            head_idx=0,
            seed=51,
        )
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32) * 0.25
        # Strongly steer 124/128 (96.9%) tokens to e_hot and 4/128 (3.1%) to e_cold
        x_h[:124, 0] = 6.0
        x_h[124:, 0] = -6.0
        rw = torch.zeros(num_experts, d_head, dtype=torch.float32)
        rw[e_hot, 0] = 2.0
        rw[e_cold, 0] = -2.0
        eb = torch.full((num_experts,), -5.0, dtype=torch.float32)
        eb[e_hot] = 2.0
        eb[e_cold] = 2.0

        gather_ids, probs_sorted, offsets = route_head_tokens(
            x_h, rw, eb, top_k=top_k, route_scale=1.0, stable_sort=True
        )
        counts = offsets.diff().tolist()
        self.assertGreaterEqual(counts[e_hot] / sum(counts), 0.95, f"Expected >=95% skew on e_hot, got {counts}")

        row_b = estimate_moe_routed_row_bytes(
            d_head=d_head,
            d_expert=d_expert,
            uses_fused_w13_swiglu=False,
            uses_triton_w13=False,
            uses_triton_w2=False,
        )
        # Force max_rows = 16 while counts[e_hot] = 124 (> 7 sub-slices!)
        tight_budget = 16 * row_b

        y_ref = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.0,
            max_activation_bytes=1 << 30,
            moe_execution_mode="token_major",
            decode_granularity="full_head",
            precomputed_routing=(gather_ids, probs_sorted, offsets),
        )

        stream_idx = _build_stream_index([hw])
        w13_decoded: list[int] = []
        w2_decoded: list[int] = []
        orig_decode = bank_mod._decode_bank_s8_centered

        def _spy_decode(code, streams_3d, n_out, k_in, interop):
            _, role, e_ids = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
            if role == "w13":
                w13_decoded.extend(e_ids)
            else:
                w2_decoded.extend(e_ids)
            return orig_decode(code, streams_3d, n_out, k_in, interop)

        reset_moe_exec_stats()
        with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_spy_decode):
            y_em = execute_fitq2_head(
                x_h,
                hw,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.0,
                max_activation_bytes=tight_budget,
                moe_execution_mode="expert_major",
                expert_group_size=8,
                decode_granularity="expert_group",
                precomputed_routing=(gather_ids, probs_sorted, offsets),
            )

        stats = get_moe_exec_stats()
        self.assertEqual(w13_decoded.count(e_hot), 1, f"e_hot w13 decoded {w13_decoded.count(e_hot)} times")
        self.assertEqual(w2_decoded.count(e_hot), 1, f"e_hot w2 decoded {w2_decoded.count(e_hot)} times")
        self.assertGreaterEqual(int(stats["mega_hot_subslice_calls"]), 1, f"stats={stats}")
        self.assertLess(float((y_em - y_ref).abs().max().item()), 1e-5)

    # 4. Dead-Expert Skipping (Unit + End-to-End Decode Spy)
    def test_plan_expert_groups_dead_spans_and_mega_hot(self) -> None:
        """Directly verify `_plan_expert_groups` omits leading/internal/trailing dead runs and splits mega-hot."""
        # Leading zeros (0..2), internal run of 5 zeros (5..9 >= 4), trailing zeros (12..15)
        counts = [0, 0, 0, 5, 6, 0, 0, 0, 0, 0, 7, 8, 0, 0, 0, 0]
        groups = _plan_expert_groups(counts, max_group_experts=8, max_rows=100, dead_run_split=4)
        self.assertEqual(groups, [(3, 5, False), (10, 12, False)])

        # Mega-hot expert flushes open group and gets its own `(e, e+1, True)` singleton
        groups_hot = _plan_expert_groups([4, 200, 3, 2], max_group_experts=8, max_rows=50, dead_run_split=4)
        self.assertEqual(groups_hot, [(0, 1, False), (1, 2, True), (2, 4, False)])

        # Group size and row caps
        self.assertEqual(
            _plan_expert_groups([5] * 10, max_group_experts=4, max_rows=1000),
            [(0, 4, False), (4, 8, False), (8, 10, False)],
        )
        self.assertEqual(
            _plan_expert_groups([30, 30, 30, 30], max_group_experts=8, max_rows=65),
            [(0, 2, False), (2, 4, False)],
        )
        self.assertEqual(_plan_expert_groups([0] * 8, max_group_experts=4, max_rows=100), [])

    def test_dead_expert_skipping_zero_decode_and_parity(self) -> None:
        """75% dead experts (leading, internal >=4 run, trailing) must NEVER be decoded while matching baseline."""
        torch.manual_seed(505)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 32, 32, 40, 2
        active_set = {3, 4, 10, 11}
        dead_set = set(range(num_experts)) - active_set  # 12 dead experts = 75%

        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq2",
            num_experts=num_experts,
            d_head=d_head,
            d_expert=d_expert,
            layer_idx=1,
            head_idx=0,
            seed=61,
        )
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(num_experts, d_head, dtype=torch.float32) * 0.2
        eb = torch.full((num_experts,), -100.0, dtype=torch.float32)
        for e_i in active_set:
            eb[e_i] = 5.0

        gather_ids, probs_sorted, offsets = route_head_tokens(
            x_h, rw, eb, top_k=top_k, route_scale=1.5, stable_sort=True
        )
        counts = offsets.diff().tolist()
        for e_i in dead_set:
            self.assertEqual(counts[e_i], 0)
        for e_i in active_set:
            self.assertGreater(counts[e_i], 0)

        y_ref = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            moe_execution_mode="token_major",
            decode_granularity="full_head",
            precomputed_routing=(gather_ids, probs_sorted, offsets),
        )

        stream_idx = _build_stream_index([hw])
        decoded_w13: set[int] = set()
        decoded_w2: set[int] = set()
        orig_decode = bank_mod._decode_bank_s8_centered

        def _spy_decode(code, streams_3d, n_out, k_in, interop):
            _, role, e_ids = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
            if role == "w13":
                decoded_w13.update(e_ids)
            else:
                decoded_w2.update(e_ids)
            return orig_decode(code, streams_3d, n_out, k_in, interop)

        reset_moe_exec_stats()
        with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_spy_decode):
            y_em = execute_fitq2_head(
                x_h,
                hw,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                max_activation_bytes=1 << 30,
                moe_execution_mode="expert_major",
                expert_group_size=8,
                decode_granularity="expert_group",
                precomputed_routing=(gather_ids, probs_sorted, offsets),
            )

        stats = get_moe_exec_stats()
        self.assertTrue(decoded_w13.isdisjoint(dead_set), f"Decoded dead w13 experts: {decoded_w13 & dead_set}")
        self.assertTrue(decoded_w2.isdisjoint(dead_set), f"Decoded dead w2 experts: {decoded_w2 & dead_set}")
        self.assertTrue(active_set.issubset(decoded_w13))
        self.assertTrue(active_set.issubset(decoded_w2))
        self.assertGreaterEqual(int(stats["dead_experts_skipped"]), len(dead_set))
        self.assertLess(float((y_em - y_ref).abs().max().item()), 1e-5)

    # 5. Chunked Global Routing Equivalence
    def test_chunked_global_routing_equivalence(self) -> None:
        """Compare `route_head_tokens` vs `route_head_tokens_chunked(..., route_chunk_tokens=32, stable_sort=True)`."""
        torch.manual_seed(606)
        seq_len, num_experts, d_head, top_k = 256, 32, 32, 4
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(num_experts, d_head, dtype=torch.float32) * 0.4
        eb = torch.randn(num_experts, dtype=torch.float32) * 0.1

        for score_func in ("sigmoid", "softmax"):
            for route_norm in (True, False):
                with self.subTest(score_func=score_func, route_norm=route_norm):
                    g_ref, p_ref, off_ref = route_head_tokens(
                        x_h,
                        rw,
                        eb,
                        top_k=top_k,
                        route_scale=1.7,
                        score_func=score_func,
                        route_norm=route_norm,
                        stable_sort=True,
                        route_chunk_tokens=16384,
                    )
                    g_chk, p_chk, off_chk = route_head_tokens_chunked(
                        x_h,
                        rw,
                        eb,
                        top_k=top_k,
                        route_scale=1.7,
                        score_func=score_func,
                        route_norm=route_norm,
                        stable_sort=True,
                        route_chunk_tokens=32,
                    )
                    self.assertTrue(torch.equal(off_ref.diff(), off_chk.diff()))
                    self.assertTrue(torch.equal(off_ref, off_chk))
                    id_match_ratio = float((g_ref == g_chk).float().mean().item())
                    self.assertGreaterEqual(id_match_ratio, 0.9999)
                    self.assertTrue(torch.equal(g_ref, g_chk))
                    self.assertLess(float((p_ref - p_chk).abs().max().item()), 1e-5)

    # 6. Batched 3D + Sparse Per-Expert LoRA Parity (`expert_offset`) & Scratch
    def test_lora_expert_offset_unit_and_end_to_end_parity_and_scratch(self) -> None:
        """Verify `expert_offset` on batched 3D + sparse W13/W2 LoRA, end-to-end parity, and row scratch accounting."""
        torch.manual_seed(707)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 32, 32, 48, 2
        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq3",
            num_experts=num_experts,
            d_head=d_head,
            d_expert=d_expert,
            layer_idx=2,
            head_idx=0,
            seed=73,
        )
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(num_experts, d_head, dtype=torch.float32) * 0.25
        eb = torch.randn(num_experts, dtype=torch.float32) * 0.05
        adapter = _make_combined_lora(num_experts, d_head, d_expert, rank=4, seed=909)

        gather_ids, probs_sorted, offsets = route_head_tokens(
            x_h, rw, eb, top_k=top_k, route_scale=1.5, stable_sort=True
        )
        off_list = offsets.tolist()
        routed_total = off_list[-1]

        # 6a. Direct unit test of `expert_offset` slicing for apply_w13_inplace and apply_w2_inplace
        gu_full = torch.zeros((routed_total, 2 * d_expert), dtype=torch.float32)
        adapter.apply_w13_inplace(gu_full, x_h, gather_ids, off_list, expert_offset=0)
        gu_grouped = torch.zeros_like(gu_full)
        for e0 in range(0, num_experts, 3):
            e1 = min(num_experts, e0 + 3)
            r0, r1 = off_list[e0], off_list[e1]
            if r1 <= r0:
                continue
            local_off = [o - r0 for o in off_list[e0 : e1 + 1]]
            sub_gu = torch.zeros((r1 - r0, 2 * d_expert), dtype=torch.float32)
            adapter.apply_w13_inplace(sub_gu, x_h, gather_ids[r0:r1], local_off, expert_offset=e0)
            gu_grouped[r0:r1] = sub_gu
        self.assertLess(float((gu_grouped - gu_full).abs().max().item()), 1e-6)

        hidden_full = torch.randn((routed_total, d_expert), dtype=torch.float32)
        y2_full = torch.zeros((routed_total, d_head), dtype=torch.float32)
        adapter.apply_w2_inplace(y2_full, hidden_full, off_list, expert_offset=0)
        y2_grouped = torch.zeros_like(y2_full)
        for e0 in range(0, num_experts, 3):
            e1 = min(num_experts, e0 + 3)
            r0, r1 = off_list[e0], off_list[e1]
            if r1 <= r0:
                continue
            local_off = [o - r0 for o in off_list[e0 : e1 + 1]]
            sub_y2 = torch.zeros((r1 - r0, d_head), dtype=torch.float32)
            adapter.apply_w2_inplace(sub_y2, hidden_full[r0:r1], local_off, expert_offset=e0)
            y2_grouped[r0:r1] = sub_y2
        self.assertLess(float((y2_grouped - y2_full).abs().max().item()), 1e-6)

        # 6b. End-to-end `execute_fitq2_head` parity (`group_size=3`) vs `token_major`
        y_no_lora = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            moe_execution_mode="token_major",
            decode_granularity="full_head",
            precomputed_routing=(gather_ids, probs_sorted, offsets),
        )
        y_tm_lora = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            head_lora=adapter,
            moe_execution_mode="token_major",
            decode_granularity="full_head",
            precomputed_routing=(gather_ids, probs_sorted, offsets),
        )
        y_em_lora = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            head_lora=adapter,
            moe_execution_mode="expert_major",
            expert_group_size=3,
            decode_granularity="expert_group",
            precomputed_routing=(gather_ids, probs_sorted, offsets),
        )
        self.assertGreater(float((y_tm_lora - y_no_lora).abs().max().item()), 1e-3)
        self.assertLess(float((y_em_lora - y_tm_lora).abs().max().item()), 1e-5)

        # 6c. LoRA scratch byte accounting
        extra_bytes = adapter.extra_routed_row_bytes(d_head=d_head, d_expert=d_expert)
        self.assertGreater(extra_bytes, 0)
        self.assertEqual(MoEHeadLoRAAdapter().extra_routed_row_bytes(d_head=d_head, d_expert=d_expert), 0)

        base_est = estimate_moe_routed_row_bytes(
            d_head=d_head,
            d_expert=d_expert,
            uses_fused_w13_swiglu=False,
            uses_triton_w13=True,
            uses_triton_w2=True,
            lora_extra_bytes_per_row=0,
        )
        lora_est = estimate_moe_routed_row_bytes(
            d_head=d_head,
            d_expert=d_expert,
            uses_fused_w13_swiglu=False,
            uses_triton_w13=True,
            uses_triton_w2=True,
            lora_extra_bytes_per_row=extra_bytes,
        )
        self.assertGreater(lora_est, base_est)
        self.assertEqual(lora_est - base_est, extra_bytes)

    # 7. Autotune Bucket Key Stability
    def test_autotune_experts_bucket_key_stability(self) -> None:
        """Verify `_experts_bucket` mapping and `_make_autotune_key` stability across `Eb=le64` vs `Eb=e1`."""
        self.assertEqual(_experts_bucket(1), "e1")
        self.assertEqual(_experts_bucket(2), "le16")
        self.assertEqual(_experts_bucket(16), "le16")
        self.assertEqual(_experts_bucket(17), "le64")
        self.assertEqual(_experts_bucket(64), "le64")
        self.assertEqual(_experts_bucket(65), "le256")
        self.assertEqual(_experts_bucket(256), "le256")
        self.assertEqual(_experts_bucket(257), "gt256")

        dev = torch.device("cpu")
        k17 = _make_autotune_key(dev, "w13_fused_swiglu7", 2048, 512, 17, True, torch.bfloat16, 17 * 32)
        k64 = _make_autotune_key(dev, "w13_fused_swiglu7", 2048, 512, 64, True, torch.bfloat16, 64 * 32)
        k1 = _make_autotune_key(dev, "w13_fused_swiglu7", 2048, 512, 1, True, torch.bfloat16, 1 * 32)

        self.assertIn("Eb=le64", k17.split("|"))
        self.assertIn("Eb=le64", k64.split("|"))
        self.assertEqual(k17, k64)
        self.assertIn("Eb=e1", k1.split("|"))
        self.assertNotEqual(k1, k64)

    # 8. Conservative Admission Control & Infeasible Check (Final Review #1 & #3)
    def test_resolve_head_exec_plan_infeasible_and_alpha_cache_and_stage_peak(self) -> None:
        """Verify conservative VRAM admission: infeasible detection, `alpha_cache`, stage-wise sort peak, and DB demotion."""
        cuda0 = torch.device("cuda", 0)
        d_head, d_expert, num_experts, top_k = 512, 2048, 256, 8
        row_b = 12288
        total_4gb = 4 * GiB

        # 8a. Tight VRAM where `available_for_head - bytes_per_expert < min_single_row_bytes` -> infeasible=True
        plan_infeasible = resolve_head_exec_plan(
            device=cuda0,
            s_len=16384,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=256 * MiB,
            alpha_cache=0.5,
            _mem_info=(200 * MiB, total_4gb),
            _cached_unused=0,
        )
        self.assertTrue(plan_infeasible.infeasible)

        # Healthy VRAM -> feasible
        plan_ok = resolve_head_exec_plan(
            device=cuda0,
            s_len=16384,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=256 * MiB,
            alpha_cache=0.5,
            _mem_info=(1500 * MiB, total_4gb),
            _cached_unused=0,
        )
        self.assertFalse(plan_ok.infeasible)
        self.assertGreaterEqual(plan_ok.max_group_experts, 1)
        self.assertGreaterEqual(plan_ok.activation_budget, row_b)

        # 8b. `alpha_cache=0.5` vs `alpha_cache=0.0` strictly respects allocator cache discount
        p_a05_feas = resolve_head_exec_plan(
            device=cuda0,
            s_len=1024,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=256 * MiB,
            alpha_cache=0.5,
            _mem_info=(280 * MiB, total_4gb),
            _cached_unused=400 * MiB,
        )
        p_a00_infeas = resolve_head_exec_plan(
            device=cuda0,
            s_len=1024,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=256 * MiB,
            alpha_cache=0.0,
            _mem_info=(280 * MiB, total_4gb),
            _cached_unused=400 * MiB,
        )
        self.assertFalse(p_a05_feas.infeasible)
        self.assertTrue(p_a00_infeas.infeasible)

        p_a05_big = resolve_head_exec_plan(
            device=cuda0,
            s_len=1024,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.5,
            _mem_info=(380 * MiB, total_4gb),
            _cached_unused=600 * MiB,
        )
        p_a00_small = resolve_head_exec_plan(
            device=cuda0,
            s_len=1024,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size="auto",
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(380 * MiB, total_4gb),
            _cached_unused=600 * MiB,
        )
        self.assertFalse(p_a05_big.infeasible)
        self.assertGreater(
            (p_a05_big.max_group_experts, p_a05_big.activation_budget),
            (p_a00_small.max_group_experts, p_a00_small.activation_budget),
        )

        # 8c. Stage-wise peak accounting: larger S and larger top_k (routing + INT64 sort scratch) consume headroom
        p_small_s = resolve_head_exec_plan(
            device=cuda0,
            s_len=64,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=8,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=16,
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(600 * MiB, total_4gb),
            _cached_unused=0,
        )
        p_med_s = resolve_head_exec_plan(
            device=cuda0,
            s_len=32768,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=8,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=16,
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(600 * MiB, total_4gb),
            _cached_unused=0,
        )
        p_huge_s = resolve_head_exec_plan(
            device=cuda0,
            s_len=131072,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=8,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=16,
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(600 * MiB, total_4gb),
            _cached_unused=0,
        )
        self.assertFalse(p_small_s.infeasible)
        self.assertFalse(p_med_s.infeasible)
        self.assertLess(p_med_s.activation_budget, p_small_s.activation_budget)
        self.assertTrue(p_huge_s.infeasible)

        # Hold S fixed and grow top_k -> isolates routing + INT64 sort scratch scaling with S * top_k
        p_k1 = resolve_head_exec_plan(
            device=cuda0,
            s_len=16384,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=1,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=16,
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(600 * MiB, total_4gb),
            _cached_unused=0,
        )
        p_k64 = resolve_head_exec_plan(
            device=cuda0,
            s_len=16384,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=64,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=16,
            decode_granularity="expert_group",
            max_activation_bytes=512 * MiB,
            alpha_cache=0.0,
            _mem_info=(600 * MiB, total_4gb),
            _cached_unused=0,
        )
        self.assertFalse(p_k1.infeasible)
        self.assertTrue(p_k64.infeasible or (p_k64.activation_budget < p_k1.activation_budget))

        # 8d. Tight VRAM demotes `expert_double_buffer=True` -> `False`
        p_db_tight = resolve_head_exec_plan(
            device=cuda0,
            s_len=1024,
            d_head=d_head,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=8,
            bytes_per_routed_row=row_b,
            requested_mode="expert_major",
            expert_group_size=1,
            decode_granularity="expert_group",
            expert_double_buffer=True,
            max_activation_bytes=64 * MiB,
            alpha_cache=0.0,
            _mem_info=(336 * MiB, total_4gb),
            _cached_unused=0,
        )
        self.assertFalse(p_db_tight.expert_double_buffer)

    # 9a. Monotone Shrink & Explicit Mode Isolation on HeadExecPlan
    def test_head_exec_plan_monotone_shrink_and_explicit_mode_isolation(self) -> None:
        """Verify `HeadExecPlan.shrink` terminates monotonically to `(1, min_row)` and isolates explicit `token_major`."""
        self.assertIs(_HeadExecPlan, HeadExecPlan)

        min_row = 4096
        plan = HeadExecPlan(
            requested_mode="auto",
            resolved_mode="expert_major",
            requested_decode_granularity="auto",
            decode_granularity="expert_group",
            max_group_experts=64,
            activation_budget=64 * MiB,
            expert_double_buffer=True,
            alpha_cache=0.5,
        )
        self.assertFalse(plan.is_minimum(min_row))

        first = plan.shrink(min_row)
        self.assertFalse(first.expert_double_buffer)
        self.assertEqual(first.alpha_cache, 0.0)

        steps = 1
        cur = first
        while not cur.is_minimum(min_row):
            nxt = cur.shrink(min_row)
            self.assertLess(
                (nxt.max_group_experts, nxt.activation_budget),
                (cur.max_group_experts, cur.activation_budget),
                f"Non-monotone shrink: {cur} -> {nxt}",
            )
            self.assertFalse(nxt.expert_double_buffer)
            self.assertEqual(nxt.alpha_cache, 0.0)
            cur = nxt
            steps += 1
            self.assertLessEqual(steps, 32, f"Shrink failed to converge within 32 steps: {cur}")

        self.assertTrue(cur.is_minimum(min_row))
        self.assertEqual(cur.max_group_experts, 1)
        self.assertLessEqual(cur.activation_budget, min_row)
        self.assertFalse(cur.expert_double_buffer)

        # Explicit `token_major` MUST NEVER flip to `expert_major` across shrinks!
        tm_plan = HeadExecPlan(
            requested_mode="token_major",
            resolved_mode="token_major",
            requested_decode_granularity="full_head",
            decode_granularity="full_head",
            max_group_experts=16,
            activation_budget=64 * MiB,
            expert_double_buffer=False,
            alpha_cache=0.5,
        )
        tm_cur = tm_plan
        for _ in range(32):
            self.assertEqual(tm_cur.requested_mode, "token_major")
            self.assertEqual(tm_cur.resolved_mode, "token_major")
            if tm_cur.is_minimum(min_row):
                break
            tm_cur = tm_cur.shrink(min_row)
        self.assertTrue(tm_cur.is_minimum(min_row))
        self.assertEqual(tm_cur.resolved_mode, "token_major")

    # 9b. Traceback-Isolated OOM Recovery, Fresh `out_acc`, Transactional Commit, Explicit Mode Isolation
    def test_oom_recovery_fresh_out_acc_transactional_commit_and_explicit_mode_isolation(self) -> None:
        """Inject synthetic OOM on head 1: verify fresh `out_acc`, retry count, clean propagation, and mode isolation."""
        torch.manual_seed(808)
        num_heads, num_experts, d_head, d_expert, seq_len, top_k = 2, 16, 32, 32, 96, 4
        heads = [
            _make_valid_synthetic_head_bank(
                "fq3",
                num_experts=num_experts,
                d_head=d_head,
                d_expert=d_expert,
                layer_idx=1,
                head_idx=h_i,
                seed=800 + h_i,
            )[0]
            for h_i in range(num_heads)
        ]
        bank = FITQMHLMoEBank(heads, head_buffer_slots=1)

        x_orig = torch.randn((seq_len, num_heads, d_head), dtype=torch.float32)
        rw = torch.randn((num_heads * num_experts, d_head), dtype=torch.float32) * 0.15
        eb = torch.zeros((num_heads * num_experts,), dtype=torch.float32)

        # Ensure every expert on head 1 receives tokens so group sizes 8, 4, 2, 1 all span >= 2 groups
        rw_h1 = rw.view(num_heads, num_experts, d_head)[1]
        _, _, off_h1 = route_head_tokens(x_orig[:, 1], rw_h1, None, top_k=top_k, route_scale=1.5, stable_sort=True)
        self.assertTrue(all(c > 0 for c in off_h1.diff().tolist()), f"Inactive head-1 experts: {off_h1.diff().tolist()}")

        # Clean no-OOM reference
        x_ref = x_orig.clone()
        bank.forward_cpu_io_inplace(
            x_ref,
            rw,
            eb,
            exec_device=torch.device("cpu"),
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=64 * MiB,
            moe_execution_mode="expert_major",
            expert_group_size=8,
            decode_granularity="expert_group",
        )

        stream_idx = _build_stream_index(heads)
        orig_decode = bank_mod._decode_bank_s8_centered

        # --- Case A: Recoverable 3x mid-head OOM on head 1 (after group 0 accumulated into out_acc!) ---
        head0_w13_seen: list[int] = []
        head1_first_group_sizes: list[int] = []
        head1_groups_in_attempt = 0
        head1_ooms_raised = 0

        def _inject_3_mid_head_ooms(code, streams_3d, n_out, k_in, interop):
            nonlocal head1_groups_in_attempt, head1_ooms_raised
            h_i, role, e_ids = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
            if h_i == 0 and role == "w13":
                head0_w13_seen.extend(e_ids)
            elif h_i == 1 and role == "w13":
                if head1_groups_in_attempt == 0:
                    head1_first_group_sizes.append(len(e_ids))
                if head1_groups_in_attempt == 1 and head1_ooms_raised < 3:
                    head1_ooms_raised += 1
                    head1_groups_in_attempt = 0
                    raise torch.cuda.OutOfMemoryError(f"Synthetic mid-head OOM #{head1_ooms_raised}")
                head1_groups_in_attempt += 1
            return orig_decode(code, streams_3d, n_out, k_in, interop)

        reset_moe_exec_stats()
        x_oom = x_orig.clone()
        with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_inject_3_mid_head_ooms):
            bank.forward_cpu_io_inplace(
                x_oom,
                rw,
                eb,
                exec_device=torch.device("cpu"),
                top_k=top_k,
                route_scale=1.5,
                max_activation_bytes=64 * MiB,
                moe_execution_mode="expert_major",
                expert_group_size=8,
                decode_granularity="expert_group",
            )

        stats_rec = get_moe_exec_stats()
        self.assertEqual(head1_ooms_raised, 3)
        self.assertEqual(int(stats_rec["oom_retries"]), 3)
        self.assertEqual(head1_first_group_sizes, [8, 4, 2, 1])
        # Head 0 committed once and never re-executed during head 1 retries!
        self.assertEqual(len(head0_w13_seen), num_experts)
        self.assertEqual(len(set(head0_w13_seen)), num_experts)
        # Head 1 matches no-OOM reference -> proves fresh `out_acc` with ZERO double-accumulation!
        self.assertLess(float((x_oom[:, 0] - x_ref[:, 0]).abs().max().item()), 1e-5)
        self.assertLess(float((x_oom[:, 1] - x_ref[:, 1]).abs().max().item()), 1e-5)

        # --- Case B: Unrecoverable OOM on head 1 even at group_size=1 -> propagates & leaves head 1 untouched ---
        row_b = estimate_moe_routed_row_bytes(
            d_head=d_head,
            d_expert=d_expert,
            uses_fused_w13_swiglu=False,
            uses_triton_w13=False,
            uses_triton_w2=False,
        )

        def _inject_permanent_head1_oom(code, streams_3d, n_out, k_in, interop):
            h_i, _, _ = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
            if h_i == 1:
                raise torch.cuda.OutOfMemoryError("Synthetic unrecoverable OOM on head 1")
            return orig_decode(code, streams_3d, n_out, k_in, interop)

        x_unrec = x_orig.clone()
        orig_head1 = x_unrec[:, 1].clone()
        reset_moe_exec_stats()
        with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_inject_permanent_head1_oom):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                bank.forward_cpu_io_inplace(
                    x_unrec,
                    rw,
                    eb,
                    exec_device=torch.device("cpu"),
                    top_k=top_k,
                    route_scale=1.5,
                    max_activation_bytes=64 * row_b,
                    moe_execution_mode="expert_major",
                    expert_group_size=4,
                    decode_granularity="expert_group",
                )
        self.assertTrue(torch.equal(x_unrec[:, 1], orig_head1), "Head 1 was partially corrupted on unrecoverable OOM")

        # --- Case C: Explicit `moe_execution_mode="token_major"` NEVER flips to `expert_major` on OOM retry ---
        tm_head1_ooms = 0

        def _inject_2_tm_ooms(code, streams_3d, n_out, k_in, interop):
            nonlocal tm_head1_ooms
            h_i, role, _ = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
            if h_i == 1 and role == "w13" and tm_head1_ooms < 2:
                tm_head1_ooms += 1
                raise torch.cuda.OutOfMemoryError(f"Synthetic token_major OOM #{tm_head1_ooms}")
            return orig_decode(code, streams_3d, n_out, k_in, interop)

        x_tm_oom = x_orig.clone()
        reset_moe_exec_stats()
        with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_inject_2_tm_ooms):
            bank.forward_cpu_io_inplace(
                x_tm_oom,
                rw,
                eb,
                exec_device=torch.device("cpu"),
                top_k=top_k,
                route_scale=1.5,
                max_activation_bytes=64 * top_k * row_b,
                moe_execution_mode="token_major",
                decode_granularity="full_head",
            )
        stats_tm = get_moe_exec_stats()
        self.assertEqual(tm_head1_ooms, 2)
        self.assertEqual(int(stats_tm["oom_retries"]), 2)
        self.assertEqual(stats_tm["last_requested_mode"], "token_major")
        self.assertEqual(stats_tm["last_resolved_mode"], "token_major")
        self.assertEqual(int(stats_tm["expert_major_calls"]), 0)
        self.assertLess(float((x_tm_oom - x_ref).abs().max().item()), 1e-5)

    # 9c. Multi-Shard `HeadParallelMoEExecutor` Parity & Transactional Commit
    def test_head_parallel_multi_shard_expert_major_parity_and_transactional_commit(self) -> None:
        """Verify 2-shard CPU `HeadParallelMoEExecutor` parity (`forward` + `forward_cpu_io_inplace`) and rollback."""
        torch.manual_seed(909)
        num_heads, num_experts, d_head, d_expert, seq_len, top_k = 4, 8, 32, 32, 24, 2
        heads = [
            _make_valid_synthetic_head_bank(
                "fq2",
                num_experts=num_experts,
                d_head=d_head,
                d_expert=d_expert,
                layer_idx=1,
                head_idx=h_i,
                seed=950 + h_i,
            )[0]
            for h_i in range(num_heads)
        ]
        bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
        x_heads = torch.randn((seq_len, num_heads, d_head), dtype=torch.float32)
        rw = torch.randn((num_heads * num_experts, d_head), dtype=torch.float32) * 0.2
        eb = torch.randn((num_heads * num_experts,), dtype=torch.float32) * 0.05

        plan = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("cpu")])
        executor = HeadParallelMoEExecutor(plan, primary_device=torch.device("cpu"))
        try:
            y_tm = executor.forward(
                bank,
                x_heads,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                moe_execution_mode="token_major",
                decode_granularity="full_head",
            )
            y_em = executor.forward(
                bank,
                x_heads,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                moe_execution_mode="expert_major",
                expert_group_size=3,
                decode_granularity="expert_group",
            )
            self.assertLess(float((y_em - y_tm).abs().max().item()), 1e-5)

            x_cpu_tm = x_heads.clone()
            executor.forward_cpu_io_inplace(
                bank,
                x_cpu_tm,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                moe_execution_mode="token_major",
                decode_granularity="full_head",
            )
            x_cpu_em = x_heads.clone()
            executor.forward_cpu_io_inplace(
                bank,
                x_cpu_em,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                moe_execution_mode="expert_major",
                expert_group_size=3,
                decode_granularity="expert_group",
            )
            self.assertLess(float((x_cpu_em - x_cpu_tm).abs().max().item()), 1e-5)
            self.assertLess(float((x_cpu_em - y_tm).abs().max().item()), 1e-5)

            # Worker-level transactional commit: if shard 1 raises unrecoverable OOM, `x_heads_cpu` stays untouched!
            stream_idx = _build_stream_index(heads)
            orig_decode = bank_mod._decode_bank_s8_centered
            row_b = estimate_moe_routed_row_bytes(
                d_head=d_head,
                d_expert=d_expert,
                uses_fused_w13_swiglu=False,
                uses_triton_w13=False,
                uses_triton_w2=False,
            )

            def _boom_shard1(code, streams_3d, n_out, k_in, interop):
                h_i, _, _ = _identify_decoded_experts(streams_3d, n_out, d_expert, stream_idx)
                if h_i in (2, 3):
                    raise torch.cuda.OutOfMemoryError("Shard 1 unrecoverable OOM")
                return orig_decode(code, streams_3d, n_out, k_in, interop)

            x_tx = x_heads.clone()
            with mock.patch.object(bank_mod, "_decode_bank_s8_centered", side_effect=_boom_shard1):
                with self.assertRaises(torch.cuda.OutOfMemoryError):
                    executor.forward_cpu_io_inplace(
                        bank,
                        x_tx,
                        rw,
                        eb,
                        top_k=top_k,
                        route_scale=1.5,
                        max_activation_bytes=16 * row_b,
                        moe_execution_mode="expert_major",
                        expert_group_size=2,
                        decode_granularity="expert_group",
                    )
            self.assertTrue(torch.equal(x_tx, x_heads), "Worker-level transactional commit violated on shard 1 failure")
        finally:
            executor.close()

    # 9d. Runtime Policy Validation, Propagation (High & Non-High VRAM), and Model Loader / MultiHeadMoE Wiring
    def test_runtime_policy_validation_propagation_and_loader_wiring(self) -> None:
        """Verify `runtime_policy` defaults/validation/high+non-high propagation and `MultiHeadMoE` + loader wiring."""
        self.assertEqual(LEGACY_POLICY.moe_execution_mode, "token_major")
        self.assertEqual(LEGACY_POLICY.expert_group_size, "auto")
        self.assertEqual(LEGACY_POLICY.decode_granularity, "auto")
        self.assertFalse(LEGACY_POLICY.expert_double_buffer)

        cfg = magi2_flagship_config()
        common_kw = dict(
            config=cfg,
            core_bytes=12 * GiB,
            per_layer_moe_bytes=3 * GiB,
            total_moe_bytes=108 * GiB,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            _avail_ram_bytes=64 * GiB,
            _total_ram_bytes=128 * GiB,
        )

        # Validation errors on bad kwargs
        with self.assertRaises(ValueError):
            resolve_runtime_policy(
                exec_device=torch.device("cpu"), moe_execution_mode="bogus", **common_kw  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            resolve_runtime_policy(
                exec_device=torch.device("cpu"), decode_granularity="bogus", **common_kw  # type: ignore[arg-type]
            )
        for bad_g in (0, -4, True, False, "16", 2.5):
            with self.subTest(bad_group_size=bad_g):
                with self.assertRaises(ValueError):
                    resolve_runtime_policy(
                        exec_device=torch.device("cpu"), expert_group_size=bad_g, **common_kw  # type: ignore[arg-type]
                    )

        # Propagation on BOTH non-high-VRAM and high-VRAM returned policies!
        p_low = resolve_runtime_policy(
            exec_device=torch.device("cuda", 0),
            moe_execution_mode="expert_major",
            expert_group_size=32,
            decode_granularity="expert_group",
            expert_double_buffer=True,
            _total_vram_bytes=4 * GiB,
            _free_vram_bytes=3 * GiB,
            **common_kw,
        )
        self.assertFalse(p_low.high_vram)
        self.assertEqual(p_low.moe_execution_mode, "expert_major")
        self.assertEqual(p_low.expert_group_size, 32)
        self.assertEqual(p_low.decode_granularity, "expert_group")
        self.assertTrue(p_low.expert_double_buffer)

        p_high = resolve_runtime_policy(
            exec_device=torch.device("cuda", 0),
            moe_execution_mode="expert_major",
            expert_group_size=64,
            decode_granularity="full_head",
            expert_double_buffer=False,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            **common_kw,
        )
        self.assertTrue(p_high.high_vram)
        self.assertEqual(p_high.moe_execution_mode, "expert_major")
        self.assertEqual(p_high.expert_group_size, 64)
        self.assertEqual(p_high.decode_granularity, "full_head")
        self.assertFalse(p_high.expert_double_buffer)

        # End-to-end `MultiHeadMoE` + `load_magi2_fitq2_checkpoint` wiring (forward + activation_offload_inplace)
        from safetensors.torch import save_file

        tiny_cfg = _tiny_expert_major_cfg(num_heads=4, num_experts=8)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            model_ref = Magi2Transformer(tiny_cfg, allocate_dense_experts=False, dtype=torch.float32)
            core_sd = {k: v.detach().cpu().contiguous() for k, v in model_ref.state_dict().items()}
            core_path = ckpt / CORE_SHARD_NAME
            save_file(core_sd, str(core_path), metadata={"format": FORMAT_VERSION})

            heads = [
                _make_valid_synthetic_head_bank(
                    "fq2",
                    num_experts=tiny_cfg.moe.num_experts,
                    d_head=tiny_cfg.moe_d_head,
                    d_expert=tiny_cfg.moe.expert_intermediate_size,
                    layer_idx=1,
                    head_idx=h_i,
                    seed=1100 + h_i,
                )[0]
                for h_i in range(tiny_cfg.moe.num_heads)
            ]
            moe_entry = write_moe_layer_shard(
                ckpt,
                1,
                heads,
                num_experts=tiny_cfg.moe.num_experts,
                d_head=tiny_cfg.moe_d_head,
                d_expert=tiny_cfg.moe.expert_intermediate_size,
            )
            core_meta = {
                "file": CORE_SHARD_NAME,
                "bytes": core_path.stat().st_size,
                "sha256": sha256_file(core_path),
            }
            write_manifest(ckpt, tiny_cfg, core_meta, [moe_entry])

            h_tm = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cpu",
                dtype=torch.float32,
                moe_execution_mode="token_major",
            )
            h_em = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cpu",
                dtype=torch.float32,
                moe_execution_mode="expert_major",
                expert_group_size=4,
                decode_granularity="expert_group",
                expert_double_buffer=False,
            )
            h_em_off = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="nvme_streaming",
                core_offload="layer",
                activation_offload="cpu",
                core_streaming="nvme_streaming",
                device="cpu",
                dtype=torch.float32,
                moe_execution_mode="expert_major",
                expert_group_size=4,
                decode_granularity="expert_group",
                expert_double_buffer=False,
            )
            try:
                self.assertEqual(h_tm.runtime_policy.moe_execution_mode, "token_major")
                self.assertEqual(h_em.runtime_policy.moe_execution_mode, "expert_major")
                self.assertEqual(h_em.runtime_policy.expert_group_size, 4)
                self.assertEqual(h_em.runtime_policy.decode_granularity, "expert_group")
                self.assertEqual(h_em_off.runtime_policy.moe_execution_mode, "expert_major")

                torch.manual_seed(1212)
                t_len = 8
                x = torch.randn((t_len, 16), dtype=torch.float32)
                text = torch.randn((2, 32), dtype=torch.float32)
                coords = torch.ones((t_len, 10), dtype=torch.float32)
                modality = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.int64)
                tf = torch.randn((t_len, 8), dtype=torch.float32)

                y_tm = h_tm.model(x, text, coords, modality, tf, t_len)

                reset_moe_exec_stats()
                y_em = h_em.model(x, text, coords, modality, tf, t_len)
                st_em = get_moe_exec_stats()
                self.assertEqual(int(st_em["expert_major_calls"]), tiny_cfg.moe.num_heads)
                self.assertEqual(st_em["last_resolved_mode"], "expert_major")
                self.assertEqual(st_em["last_decode_granularity"], "expert_group")
                self.assertLess(float((y_em - y_tm).abs().max().item()), 1e-5)

                reset_moe_exec_stats()
                y_em_off = h_em_off.model(x, text, coords, modality, tf, t_len)
                st_off = get_moe_exec_stats()
                self.assertEqual(int(st_off["expert_major_calls"]), tiny_cfg.moe.num_heads)
                self.assertEqual(st_off["last_resolved_mode"], "expert_major")
                self.assertEqual(st_off["last_decode_granularity"], "expert_group")
                self.assertLess(float((y_em_off - y_tm).abs().max().item()), 1e-4)
            finally:
                h_tm.close()
                h_em.close()
                h_em_off.close()

    def test_hardware_adaptive_auto_moe_policy_all_vram_tiers_and_overrides(self) -> None:
        """Verify independent hardware-adaptive `auto` policy across 4/6/8/12/16/24(1x)/24(2x)/32(2x) GB + overrides."""
        from magi2_fitq.nodes import MAGI2ModelLoader

        cfg = magi2_flagship_config()
        base_kw = dict(
            config=cfg,
            core_bytes=20 * GiB,
            per_layer_moe_bytes=2 * GiB,
            total_moe_bytes=72 * GiB,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            _avail_ram_bytes=64 * GiB,
            _total_ram_bytes=128 * GiB,
            _gpu_arch="sm_89",
        )
        cuda0 = torch.device("cuda", 0)

        # 4 / 6 / 8 / 12 GB -> D_64 (verified on RTX 3050 4 GB; conservative default on 6-12 GB)
        for vram_gb in (4, 6, 8, 12):
            p = resolve_runtime_policy(
                exec_device=cuda0,
                moe_execution_mode="auto",
                _total_vram_bytes=vram_gb * GiB,
                _free_vram_bytes=(vram_gb - 1) * GiB,
                **base_kw,
            )
            self.assertEqual(p.moe_execution_mode, "expert_major", f"vram={vram_gb}GB")
            self.assertEqual(p.decode_granularity, "expert_group", f"vram={vram_gb}GB")
            self.assertEqual(p.expert_group_size, 64, f"vram={vram_gb}GB")
            self.assertIsNotNone(p.quant_bpw_est)
            self.assertEqual(p.gpu_arch, "sm_89")

        # 16 GB tier explicitly covered -> D_128 conservative default
        p16 = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="auto",
            _total_vram_bytes=16 * GiB,
            _free_vram_bytes=14 * GiB,
            **base_kw,
        )
        self.assertEqual(p16.moe_execution_mode, "expert_major")
        self.assertEqual(p16.decode_granularity, "expert_group")
        self.assertEqual(p16.expert_group_size, 128)

        # 24 GB single-GPU (verified 1x RTX 4090) -> Mode C (full_head)
        p24_1 = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="auto",
            gpu_count=1,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            **base_kw,
        )
        self.assertEqual(p24_1.moe_execution_mode, "expert_major")
        self.assertEqual(p24_1.decode_granularity, "full_head")
        self.assertEqual(p24_1.expert_group_size, "auto")

        # 24 GB multi-GPU (verified 2x RTX 4090) -> Mode D_128 (preserves GPU-0 VRAM headroom)
        p24_2 = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="auto",
            gpu_count=2,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            **base_kw,
        )
        self.assertEqual(p24_2.moe_execution_mode, "expert_major")
        self.assertEqual(p24_2.decode_granularity, "expert_group")
        self.assertEqual(p24_2.expert_group_size, 128)

        # 32+ GB multi-GPU -> Mode C (full_head)
        p32_2 = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="auto",
            gpu_count=2,
            _total_vram_bytes=32 * GiB,
            _free_vram_bytes=30 * GiB,
            **base_kw,
        )
        self.assertEqual(p32_2.moe_execution_mode, "expert_major")
        self.assertEqual(p32_2.decode_granularity, "full_head")

        # Legacy performance_mode & CPU stay strictly on token_major
        p_leg = resolve_runtime_policy(
            exec_device=cuda0,
            performance_mode="legacy",
            moe_execution_mode="auto",
            _total_vram_bytes=4 * GiB,
            _free_vram_bytes=3 * GiB,
            **base_kw,
        )
        self.assertEqual(p_leg.moe_execution_mode, "token_major")

        p_cpu = resolve_runtime_policy(
            exec_device=torch.device("cpu"),
            moe_execution_mode="auto",
            **base_kw,
        )
        self.assertEqual(p_cpu.moe_execution_mode, "token_major")

        # Manual overrides ALWAYS win (explicit token_major, or explicit expert_group_size on 1x 24 GB)
        p_ovr_tm = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="token_major",
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            **base_kw,
        )
        self.assertEqual(p_ovr_tm.moe_execution_mode, "token_major")

        p_ovr_g = resolve_runtime_policy(
            exec_device=cuda0,
            moe_execution_mode="auto",
            expert_group_size=32,
            gpu_count=1,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            **base_kw,
        )
        self.assertEqual(p_ovr_g.moe_execution_mode, "expert_major")
        self.assertEqual(p_ovr_g.decode_granularity, "expert_group")
        self.assertEqual(p_ovr_g.expert_group_size, 32)

        # ComfyUI MAGI2ModelLoader exposes optional moe_execution_mode & expert_group_size with default 'auto'
        opt_inputs = MAGI2ModelLoader.INPUT_TYPES()["optional"]
        self.assertIn("moe_execution_mode", opt_inputs)
        self.assertEqual(opt_inputs["moe_execution_mode"][1]["default"], "auto")
        self.assertIn("expert_group_size", opt_inputs)
        self.assertEqual(opt_inputs["expert_group_size"][1]["default"], "auto")


# ---------------------------------------------------------------------------
# Opt-In CUDA BF16 Parity Tests (gated on MAGI2_RUN_CUDA_TESTS=1)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    _RUN_CUDA,
    "Opt-in CUDA tests disabled (set MAGI2_RUN_CUDA_TESTS=1 on a free GPU)",
)
class TestExpertMajorMoECUDA(unittest.TestCase):
    def test_shared_routing_gemm_parity_cuda_bf16(self) -> None:
        """CUDA BF16 shared-routing parity (`cosine >= 0.99999`, normalized RMSE `< 5e-3`)."""
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not interop.cuda_rt.is_v2_inference_runtime_available(dev):
            self.skipTest("FITQ2 CUDA inference runtime unavailable on this GPU")

        torch.manual_seed(202)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 64, 64, 48, 2
        x_h = torch.randn(seq_len, d_head, device=dev, dtype=torch.bfloat16)
        rw = torch.randn(num_experts, d_head, device=dev, dtype=torch.float32) * 0.2
        eb = torch.randn(num_experts, device=dev, dtype=torch.float32) * 0.05
        precomputed = route_head_tokens(
            x_h, rw, eb, top_k=top_k, route_scale=1.5, score_func="sigmoid", route_norm=True, stable_sort=True
        )

        for code in ("fq1", "fq2", "fq3", "fq4", "fq5", "fq5p5"):
            hw_cpu, _, _ = _make_valid_synthetic_head_bank(
                code,
                num_experts=num_experts,
                d_head=d_head,
                d_expert=d_expert,
                layer_idx=2,
                head_idx=0,
                seed=77,
            )
            hw = hw_cpu.to(dev)
            y_tm = execute_fitq2_head(
                x_h,
                hw,
                rw,
                eb,
                top_k=top_k,
                route_scale=1.5,
                max_activation_bytes=1 << 30,
                moe_execution_mode="token_major",
                decode_granularity="full_head",
                precomputed_routing=precomputed,
            )
            for group_size in (1, 4, 16):
                with self.subTest(code=code, group_size=group_size):
                    y_em = execute_fitq2_head(
                        x_h,
                        hw,
                        rw,
                        eb,
                        top_k=top_k,
                        route_scale=1.5,
                        max_activation_bytes=1 << 30,
                        moe_execution_mode="expert_major",
                        expert_group_size=group_size,
                        decode_granularity="expert_group",
                        precomputed_routing=precomputed,
                    )
                    cos = float(F.cosine_similarity(y_em.float().flatten(), y_tm.float().flatten(), dim=0).item())
                    nrmse = float(
                        (y_em.float() - y_tm.float()).norm().item() / max(float(y_tm.float().norm().item()), 1e-8)
                    )
                    self.assertGreaterEqual(cos, 0.99999, f"code={code}, group_size={group_size}: cosine={cos:.7f}")
                    self.assertLess(nrmse, 5e-3, f"code={code}, group_size={group_size}: nrmse={nrmse:.5f}")

    def test_lora_batched_and_sparse_parity_cuda_bf16(self) -> None:
        """CUDA BF16 parity with combined batched 3D + sparse per-expert W13/W2 LoRA (`cosine >= 0.99999`)."""
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not interop.cuda_rt.is_v2_inference_runtime_available(dev):
            self.skipTest("FITQ2 CUDA inference runtime unavailable on this GPU")

        torch.manual_seed(708)
        num_experts, d_head, d_expert, seq_len, top_k = 16, 64, 64, 48, 2
        hw_cpu, _, _ = _make_valid_synthetic_head_bank(
            "fq3",
            num_experts=num_experts,
            d_head=d_head,
            d_expert=d_expert,
            layer_idx=2,
            head_idx=0,
            seed=88,
        )
        hw = hw_cpu.to(dev)
        x_h = torch.randn(seq_len, d_head, device=dev, dtype=torch.bfloat16)
        rw = torch.randn(num_experts, d_head, device=dev, dtype=torch.float32) * 0.25
        eb = torch.randn(num_experts, device=dev, dtype=torch.float32) * 0.05
        adapter = _make_combined_lora(num_experts, d_head, d_expert, rank=4, seed=911)

        precomputed = route_head_tokens(x_h, rw, eb, top_k=top_k, route_scale=1.5, stable_sort=True)
        y_tm = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            head_lora=adapter,
            moe_execution_mode="token_major",
            decode_granularity="full_head",
            precomputed_routing=precomputed,
        )
        y_em = execute_fitq2_head(
            x_h,
            hw,
            rw,
            eb,
            top_k=top_k,
            route_scale=1.5,
            max_activation_bytes=1 << 30,
            head_lora=adapter,
            moe_execution_mode="expert_major",
            expert_group_size=3,
            decode_granularity="expert_group",
            precomputed_routing=precomputed,
        )
        cos = float(F.cosine_similarity(y_em.float().flatten(), y_tm.float().flatten(), dim=0).item())
        self.assertGreaterEqual(cos, 0.99999, f"CUDA LoRA parity cosine={cos:.7f}")

    def test_720p_primary_cache_pre_admission_cap_and_mhc_inplace_parity(self) -> None:
        """Verify cap_primary_budget bounds Step-1 admission even when empty, and Flagship mHC inplace_state matches exact."""
        from magi2_fitq.loader.gpu_head_cache import MultiGPUHeadCache, StaticGPULayerCache
        from magi2_fitq.model.mhc import FlagshipHyperConnection
        from magi2_fitq.runtime_policy import plan_head_shards

        # 1) StaticGPULayerCache & MultiGPUHeadCache pre-admission cap when used_bytes == 0
        sc = StaticGPULayerCache(torch.device("cpu"), budget_bytes=12 * (1 << 30), planned_layers=(2, 3))
        self.assertEqual(sc.primary_used_bytes, 0)
        sc.cap_primary_budget(5 * (1 << 30))
        self.assertEqual(sc.budget_bytes, 5 * (1 << 30))

        plan = plan_head_shards(4, [torch.device("cpu"), torch.device("cpu")])
        mc = MultiGPUHeadCache(
            plan,
            primary_device=torch.device("cpu"),
            shard_budgets_bytes=[10 * (1 << 30), 10 * (1 << 30)],
            planned_layers=(2, 3),
        )
        self.assertEqual(mc.primary_used_bytes, 0)
        mc.cap_primary_budget(4 * (1 << 30))
        self.assertEqual(mc.shard_budgets_bytes[0], 4 * (1 << 30))
        self.assertEqual(mc.budget_bytes, 8 * (1 << 30))

        # 2) FlagshipHyperConnection.post_inplace_chunked bit-exact parity vs post()
        torch.manual_seed(7)
        s = torch.randn(32, 4, 16, dtype=torch.bfloat16)
        out = torch.randn(32, 16, dtype=torch.bfloat16)
        hp = torch.randn(32, 4, dtype=torch.float32)
        hr = torch.randn(32, 4, 4, dtype=torch.float32)
        ref = FlagshipHyperConnection.post(s, out, hp, hr)
        s_copy = s.clone()
        got = FlagshipHyperConnection.post_inplace_chunked(s_copy, out, hp, hr, chunk_rows=10)
        self.assertTrue(torch.equal(ref, got))
        self.assertIs(got, s_copy)

    def test_turbo_vaed_seamless_spatial_tiling_matches_single_tile(self) -> None:
        """Verify Magi2VideoVAE seamless spatial tiling produces exact shape and matches single-tile decode."""
        from magi2_fitq.model.turbo_vaed import Magi2VideoVAE

        class _DummyPixelDecoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))

            def decode(self, z: torch.Tensor) -> torch.Tensor:
                # Deterministic point-wise spatial upsample (4x) returning [B, 3, T, H*4, W*4] in [-1, 1]
                b, _, t, h, w = z.shape
                base = z[:, :3].clamp(-1.0, 1.0)
                return F.interpolate(
                    base.reshape(b * 3, t, h, w),
                    size=(h * 4, w * 4),
                    mode="nearest",
                ).reshape(b, 3, t, h * 4, w * 4)

        vae = Magi2VideoVAE(turbo_decoder=_DummyPixelDecoder(), dtype=torch.float32)
        torch.manual_seed(13)
        lat = torch.randn(48, 3, 18, 22, dtype=torch.float32) * 0.5
        full = vae.decode_video(lat)
        tiled = vae.decode_video(lat, spatial_tile_latent=(10, 12), spatial_tile_overlap=4)
        self.assertEqual(tuple(tiled.shape), tuple(full.shape))
        self.assertLess(float((tiled - full).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
