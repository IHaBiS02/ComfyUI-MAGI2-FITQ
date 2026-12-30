# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Comprehensive CPU tests for single-process Head-Parallel Multi-GPU MoE & MultiGPUHeadCache."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    magi2_flagship_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights
from magi2_fitq.kernels.head_parallel_moe import HeadParallelMoEExecutor, ShardedFITQ2LayerBank
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    sha256_file,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.gpu_head_cache import MultiGPUHeadCache, packed_head_bytes
from magi2_fitq.loader.lora import (
    BatchedExpertLoRA,
    LoRALinearAdapter,
    MoEHeadLoRAAdapter,
    load_magi2_lora_state_dict,
)
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.nodes import MAGI2ModelLoader
from magi2_fitq.runtime_policy import (
    GiB,
    parse_moe_devices,
    plan_head_shards,
    plan_tiered_moe_placement,
    resolve_multi_gpu_cache_budgets,
    resolve_runtime_policy,
)


def _tiny_multihead_config(num_heads: int = 8) -> Magi2Config:
    return Magi2Config(
        variant="flagship",
        num_layers=2,
        hidden_size=32,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=1,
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
            num_experts=4,
            top_k=2,
            route_scale=1.0,
            num_heads=num_heads,
            moe_layers=(1,),
            expert_intermediate_size=32,
            shared_expert_intermediate_size=32,
            modality_specific_expert_intermediate_size=32,
            split_merge_intermediate_size=num_heads * 16,
            score_func="sigmoid",
            route_norm=True,
        ),
        sampling=Magi2SamplingConfig(time_channel_dim=8),
    )


def _make_synthetic_head_weights(
    num_heads: int = 8,
    num_experts: int = 4,
    d_head: int = 16,
    d_expert: int = 32,
    code: str = "fq2",
    seed: int = 123,
) -> list[Fitq2HeadWeights]:
    interop = get_fitq_interop()
    spec = interop.spec._spec(code)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    heads: list[Fitq2HeadWeights] = []
    for _ in range(num_heads):
        w13_streams = torch.randint(
            0, 1 << 30, (num_experts, (2 * d_expert) // 16, (d_head // 16) * spec.W), dtype=torch.int32, generator=gen
        )
        w13_s_row = torch.rand((num_experts, 2 * d_expert), dtype=torch.float32, generator=gen) * 0.05 + 0.01
        w13_sign = torch.randint(0, 1 << 30, ((d_head + 31) // 32,), dtype=torch.int32, generator=gen)
        w2_streams = torch.randint(
            0, 1 << 30, (num_experts, d_head // 16, (d_expert // 16) * spec.W), dtype=torch.int32, generator=gen
        )
        w2_s_row = torch.rand((num_experts, d_head), dtype=torch.float32, generator=gen) * 0.05 + 0.01
        w2_sign = torch.randint(0, 1 << 30, ((d_expert + 31) // 32,), dtype=torch.int32, generator=gen)
        heads.append(
            Fitq2HeadWeights(
                code_w13=code,
                unit_w13=0.1,
                rot_in_w13=16,
                w13_streams=w13_streams,
                w13_s_row=w13_s_row,
                w13_sign_in=w13_sign,
                code_w2=code,
                unit_w2=0.1,
                rot_in_w2=16,
                w2_streams=w2_streams,
                w2_s_row=w2_s_row,
                w2_sign_in=w2_sign,
            )
        )
    return heads


def _make_synthetic_head_loras(
    num_heads: int = 8,
    num_experts: int = 4,
    d_head: int = 16,
    d_expert: int = 32,
    rank: int = 4,
) -> dict[int, MoEHeadLoRAAdapter]:
    gen = torch.Generator(device="cpu").manual_seed(777)
    loras: dict[int, MoEHeadLoRAAdapter] = {}
    for h in range(num_heads):
        if h % 2 == 0:
            ba13 = BatchedExpertLoRA(
                lora_a=torch.randn((num_experts, rank, d_head), dtype=torch.float32, generator=gen) * 0.05,
                lora_b=torch.randn((num_experts, 2 * d_expert, rank), dtype=torch.float32, generator=gen) * 0.05,
                scale=0.5,
                out_slice=None,
            )
            ba2 = BatchedExpertLoRA(
                lora_a=torch.randn((num_experts, rank, d_expert), dtype=torch.float32, generator=gen) * 0.05,
                lora_b=torch.randn((num_experts, d_head, rank), dtype=torch.float32, generator=gen) * 0.05,
                scale=0.5,
                out_slice=None,
            )
            loras[h] = MoEHeadLoRAAdapter(w13_batched=(ba13,), w2_batched=(ba2,))
        elif h == 3:
            sp13 = LoRALinearAdapter(
                lora_a=torch.randn((rank, d_head), dtype=torch.float32, generator=gen) * 0.05,
                lora_b=torch.randn((d_expert, rank), dtype=torch.float32, generator=gen) * 0.05,
                scale=0.8,
                out_slice=(0, d_expert, 1),
            )
            loras[h] = MoEHeadLoRAAdapter(w13_sparse={1: (sp13,)})
    return loras


class TestHeadParallelPlanningAndPolicy(unittest.TestCase):
    def test_parse_moe_devices_variants_and_legacy_guard(self) -> None:
        self.assertEqual(
            parse_moe_devices(None, "cuda:0", _cuda_device_count=4),
            (torch.device("cuda", 0),),
        )
        self.assertEqual(
            parse_moe_devices("", "cuda:0", _cuda_device_count=4),
            (torch.device("cuda", 0),),
        )
        self.assertEqual(
            parse_moe_devices("single", "cuda:0", _cuda_device_count=4),
            (torch.device("cuda", 0),),
        )
        # Auto stays single-GPU in legacy mode!
        self.assertEqual(
            parse_moe_devices("auto", "cuda:0", performance_mode="legacy", _cuda_device_count=4),
            (torch.device("cuda", 0),),
        )
        # Auto uses all visible GPUs on non-legacy with primary first!
        self.assertEqual(
            parse_moe_devices("auto", "cuda:2", performance_mode="auto", _cuda_device_count=4),
            (torch.device("cuda", 2), torch.device("cuda", 0), torch.device("cuda", 1), torch.device("cuda", 3)),
        )
        # Explicit "all" uses all visible CUDA GPUs (primary first), even in legacy mode; single GPU falls back cleanly.
        self.assertEqual(
            parse_moe_devices("all", "cuda:1", performance_mode="legacy", _cuda_device_count=3),
            (torch.device("cuda", 1), torch.device("cuda", 0), torch.device("cuda", 2)),
        )
        self.assertEqual(
            parse_moe_devices("all", "cuda:0", performance_mode="auto", _cuda_device_count=1),
            (torch.device("cuda", 0),),
        )
        self.assertEqual(
            parse_moe_devices("all", "cpu", performance_mode="auto", _cuda_device_count=2),
            (torch.device("cpu"),),
        )
        # Explicit CSV deduplication & numeric shorthand
        self.assertEqual(
            parse_moe_devices("0, 1, cuda:1, 2", "cuda:0", _cuda_device_count=4),
            (torch.device("cuda", 0), torch.device("cuda", 1), torch.device("cuda", 2)),
        )
        # Out-of-range GPU raises cleanly
        with self.assertRaises(ValueError):
            parse_moe_devices("0,5", "cuda:0", _cuda_device_count=2)

    def test_plan_head_shards_balanced_and_capped(self) -> None:
        for g in (1, 2, 3, 4, 8, 16, 20):
            devs = [torch.device("cpu")] * g
            plan = plan_head_shards(16, devs)
            self.assertEqual(plan.num_shards, min(16, g))
            flat = [h for shard in plan.head_indices_per_device for h in shard]
            self.assertEqual(flat, list(range(16)))
            lengths = [len(s) for s in plan.head_indices_per_device]
            self.assertLessEqual(max(lengths) - min(lengths), 1)
            for h in range(16):
                self.assertIn(h, plan.head_indices_per_device[plan.head_to_device_idx[h]])

        plan3 = plan_head_shards(16, ["cpu", "cpu", "cpu"])
        self.assertEqual(plan3.head_indices_per_device, ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)))

        # Weighted heterogeneous split (e.g. 24 GB + 12 GB GPUs)
        plan_w = plan_head_shards(16, ["cpu", "cpu"], device_weights=(24.0, 12.0))
        self.assertEqual(len(plan_w.head_indices_per_device[0]), 11)
        self.assertEqual(len(plan_w.head_indices_per_device[1]), 5)

    def test_resolve_multi_gpu_cache_budgets_scales_across_gpus(self) -> None:
        cfg = magi2_flagship_config()
        per_layer_moe = int(3.94 * GiB)
        total_moe = per_layer_moe * 36  # ~141.8 GiB
        core_bytes = int(12 * GiB)

        # Case 1: 2x RTX PRO 6000 96GB (96 - 12 GiB Core = 84 GiB free on GPU 0) -> ALL 36 MoE layers fit in VRAM!
        pol_96 = resolve_runtime_policy(
            exec_device=torch.device("cuda", 0),
            config=cfg,
            core_bytes=core_bytes,
            per_layer_moe_bytes=per_layer_moe,
            total_moe_bytes=total_moe,
            core_offload="none",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="auto",
            core_already_allocated=True,
            _total_vram_bytes=96 * GiB,
            _free_vram_bytes=84 * GiB,
            _avail_ram_bytes=200 * GiB,
            _total_ram_bytes=256 * GiB,
        )
        plan_2x = plan_head_shards(16, [torch.device("cuda", 0), torch.device("cuda", 1)])
        budgets, reserves, workspaces, agg = resolve_multi_gpu_cache_budgets(
            plan=plan_2x,
            primary_device=torch.device("cuda", 0),
            primary_policy=pol_96,
            config=cfg,
            per_layer_moe_bytes=per_layer_moe,
            _device_mem_info={0: (84 * GiB, 96 * GiB), 1: (94 * GiB, 96 * GiB)},
        )
        self.assertGreater(budgets[1], budgets[0])  # Worker GPU has no core/attn -> more cache headroom!
        self.assertGreaterEqual(agg, total_moe)  # Full 482B MoE fits 100% in 2x96GB VRAM!
        self.assertIsNotNone(workspaces[1])

        placed = plan_tiered_moe_placement(
            cfg.moe.moe_layers,
            {int(l): per_layer_moe for l in cfg.moe.moe_layers},
            gpu_budget_bytes=agg,
            ram_budget_bytes=pol_96.ram_cache_bytes,
            placement="spaced",
        )
        self.assertEqual(len(placed.gpu_layers), 36)
        self.assertEqual(len(placed.disk_layers), 0)

        # Case 2: 4x RTX 4090 24GB (layer core offload) -> ~4x single-GPU packed cache capacity!
        pol_4090 = resolve_runtime_policy(
            exec_device=torch.device("cuda", 0),
            config=cfg,
            core_bytes=core_bytes,
            per_layer_moe_bytes=per_layer_moe,
            total_moe_bytes=total_moe,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="auto",
            core_already_allocated=True,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            _avail_ram_bytes=128 * GiB,
            _total_ram_bytes=192 * GiB,
        )
        plan_4x = plan_head_shards(16, [torch.device("cuda", i) for i in range(4)])
        b4, _, _, agg4 = resolve_multi_gpu_cache_budgets(
            plan=plan_4x,
            primary_device=torch.device("cuda", 0),
            primary_policy=pol_4090,
            config=cfg,
            per_layer_moe_bytes=per_layer_moe,
            _device_mem_info={i: (22 * GiB, 24 * GiB) for i in range(4)},
        )
        self.assertEqual(agg4, pol_4090.gpu_cache_bytes * 4)
        self.assertGreater(b4[1], b4[0])


class TestHeadParallelExecutorAndCacheParity(unittest.TestCase):
    def test_forward_and_cpu_io_exact_parity_with_lora(self) -> None:
        num_heads, num_experts, d_head, d_expert, seq = 8, 4, 16, 32, 13
        heads = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=42)
        bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
        gen = torch.Generator(device="cpu").manual_seed(99)
        x_heads = torch.randn((seq, num_heads, d_head), dtype=torch.bfloat16, generator=gen)
        rw = torch.randn((num_heads * num_experts, d_head), dtype=torch.float32, generator=gen)
        eb = torch.randn((num_heads * num_experts,), dtype=torch.float32, generator=gen) * 0.1
        loras = _make_synthetic_head_loras(num_heads, num_experts, d_head, d_expert)

        ref_out = bank.forward(
            x_heads, rw, eb, top_k=2, route_scale=1.5, head_loras=loras
        )
        ref_cpu_io = x_heads.clone()
        bank.forward_cpu_io_inplace(
            ref_cpu_io, rw, eb, exec_device=torch.device("cpu"), top_k=2, route_scale=1.5, head_loras=loras
        )

        # Test both even (2, 4) and uneven (3 -> 3+3+2) shard splits!
        for n_shards in (2, 3, 4):
            plan = plan_head_shards(num_heads, [torch.device("cpu")] * n_shards)
            executor = HeadParallelMoEExecutor(plan, primary_device=torch.device("cpu"))
            try:
                hp_out = executor.forward(
                    bank, x_heads, rw, eb, top_k=2, route_scale=1.5, head_loras=loras
                )
                self.assertTrue(torch.equal(hp_out, ref_out), f"forward parity mismatch for n_shards={n_shards}")
                self.assertEqual(executor.stats["forward_calls"], 1)
                self.assertEqual(executor.stats["parallel_heads_executed"], num_heads)

                hp_cpu_io = x_heads.clone()
                executor.forward_cpu_io_inplace(
                    bank, hp_cpu_io, rw, eb, top_k=2, route_scale=1.5, head_loras=loras
                )
                self.assertTrue(torch.equal(hp_cpu_io, ref_cpu_io), f"cpu_io parity mismatch for n_shards={n_shards}")
                self.assertEqual(executor.stats["cpu_io_calls"], 1)
            finally:
                executor.close()
                self.assertFalse(executor.is_active)

    def test_multi_gpu_head_cache_atomic_admission_eviction_and_rollback(self) -> None:
        num_heads, num_experts, d_head, d_expert = 8, 4, 16, 32
        heads_l1 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=11)
        heads_l2 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=22)
        bank_l1 = FITQMHLMoEBank(heads_l1, head_buffer_slots=1)
        bank_l2 = FITQMHLMoEBank(heads_l2, head_buffer_slots=1)
        per_head_b = packed_head_bytes(heads_l1[0])

        plan = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("cpu")])
        # Budget fits 2 complete layers (4 heads/shard * 2 layers = 8 heads/shard)
        cache = MultiGPUHeadCache(
            plan,
            primary_device=torch.device("cpu"),
            shard_budgets_bytes=(per_head_b * 8, per_head_b * 8),
            planned_layers=(1, 2),
        )
        try:
            sh1 = cache.try_admit_layer(1, bank_l1)
            self.assertIsInstance(sh1, ShardedFITQ2LayerBank)
            self.assertEqual(cache.cached_layer_ids, {1})
            self.assertEqual(cache.used_bytes_per_device, (per_head_b * 4, per_head_b * 4))

            # Execute directly from cached ShardedFITQ2LayerBank and verify exact parity!
            gen = torch.Generator(device="cpu").manual_seed(55)
            x_heads = torch.randn((7, num_heads, d_head), dtype=torch.bfloat16, generator=gen)
            rw = torch.randn((num_heads * num_experts, d_head), dtype=torch.float32, generator=gen)
            eb = torch.randn((num_heads * num_experts,), dtype=torch.float32, generator=gen)
            ref = bank_l1.forward(x_heads, rw, eb, top_k=2, route_scale=1.0)
            executor = HeadParallelMoEExecutor(plan, primary_device=torch.device("cpu"))
            try:
                got_bank = cache.get_layer(1)
                self.assertIsNotNone(got_bank)
                out = executor.forward(got_bank, x_heads, rw, eb, top_k=2, route_scale=1.0)
                self.assertTrue(torch.equal(out, ref))
                self.assertEqual(executor.stats["sharded_cache_calls"], 1)
                self.assertEqual(cache.stats["hits"], 1)
            finally:
                executor.close()

            sh2 = cache.try_admit_layer(2, bank_l2)
            self.assertIsNotNone(sh2)
            self.assertEqual(cache.cached_layer_ids, {1, 2})

            # free_primary_vram for 1 shard-layer evicts highest layer (2) cleanly!
            evicted = cache.free_primary_vram(per_head_b * 4)
            self.assertEqual(evicted, 1)
            self.assertEqual(cache.cached_layer_ids, {1})

            # Atomic rollback on simulated admission error on shard 1
            plan_mock = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("meta")])
            cache_err = MultiGPUHeadCache(
                plan_mock,
                primary_device=torch.device("cpu"),
                shard_budgets_bytes=(per_head_b * 8, per_head_b * 8),
                planned_layers=(1,),
            )

            def _boom_on_meta(self_hw, dev, *, non_blocking=False):
                if torch.device(dev).type == "meta":
                    raise torch.cuda.OutOfMemoryError("Simulated OOM on worker GPU 1")
                return self_hw

            with mock.patch.object(Fitq2HeadWeights, "to", _boom_on_meta):
                res_err = cache_err.try_admit_layer(1, bank_l1)
            self.assertIsNone(res_err)
            self.assertEqual(cache_err.stats["oom_rollbacks"], 1)
            self.assertEqual(cache_err.used_bytes, 0)
            self.assertEqual(cache_err.cached_layer_ids, set())
            cache_err.close()

            # Verify budget enforcement when shard 1 is tighter than shard 0
            cache_tight = MultiGPUHeadCache(
                plan,
                primary_device=torch.device("cpu"),
                shard_budgets_bytes=(per_head_b * 8, per_head_b * 2),
                planned_layers=(1,),
            )
            self.assertIsNone(cache_tight.try_admit_layer(1, bank_l1))
            self.assertEqual(cache_tight.used_bytes, 0)
            self.assertEqual(cache_tight.cached_layer_ids, set())
            cache_tight.close()
        finally:
            cache.close()
            self.assertEqual(cache.used_bytes, 0)
            self.assertEqual(cache.cached_layer_ids, set())

    def test_end_to_end_loader_and_lora_clone_head_parallel_parity(self) -> None:
        from safetensors.torch import save_file

        cfg = _tiny_multihead_config(num_heads=8)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            model_ref = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.bfloat16)
            core_sd = {k: v.detach().cpu().contiguous() for k, v in model_ref.state_dict().items()}
            core_path = ckpt / CORE_SHARD_NAME
            save_file(core_sd, str(core_path), metadata={"format": FORMAT_VERSION})

            heads = _make_synthetic_head_weights(
                num_heads=cfg.moe.num_heads,
                num_experts=cfg.moe.num_experts,
                d_head=cfg.moe_d_head,
                d_expert=cfg.moe.expert_intermediate_size,
                seed=314,
            )
            moe_entry = write_moe_layer_shard(
                ckpt,
                1,
                heads,
                num_experts=cfg.moe.num_experts,
                d_head=cfg.moe_d_head,
                d_expert=cfg.moe.expert_intermediate_size,
            )
            core_meta = {
                "file": CORE_SHARD_NAME,
                "bytes": core_path.stat().st_size,
                "sha256": sha256_file(core_path),
            }
            write_manifest(ckpt, cfg, core_meta, [moe_entry])

            # Synthetic inputs
            t_len = 6
            gen = torch.Generator(device="cpu").manual_seed(2026)
            x = torch.randn((t_len, 16), dtype=torch.float32, generator=gen)
            text = torch.randn((2, 32), dtype=torch.float32, generator=gen)
            coords = torch.ones((t_len, 10), dtype=torch.float32)
            modality = torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int64)
            tf = torch.randn((t_len, 8), dtype=torch.float32, generator=gen)

            # Synthetic LoRA targeting routed MoE 3D batched heads ([E, R, K] / [E, N, R])
            lora_sd = {
                "block.layers.1.mlp.heads.2.w13.lora_A.weight": torch.randn((4, 4, 16), generator=gen) * 0.05,
                "block.layers.1.mlp.heads.2.w13.lora_B.weight": torch.randn((4, 64, 4), generator=gen) * 0.05,
                "block.layers.1.mlp.heads.5.w2.lora_A.weight": torch.randn((4, 4, 32), generator=gen) * 0.05,
                "block.layers.1.mlp.heads.5.w2.lora_B.weight": torch.randn((4, 16, 4), generator=gen) * 0.05,
            }
            lora_stack = load_magi2_lora_state_dict(lora_sd, cfg, strength_model=1.0, strength_moe=1.0)

            # 1. Single-device baseline (default moe_devices=None)
            h_single = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cpu",
                dtype=torch.bfloat16,
            )
            try:
                self.assertIsNone(h_single.head_parallel_executor)
                self.assertFalse(h_single.runtime_policy.head_parallel_moe)
                y_single = h_single.model(x, text, coords, modality, tf, t_len)
                h_single_lora = h_single.with_lora_stack(lora_stack)
                y_single_lora = h_single_lora.model(x, text, coords, modality, tf, t_len)
            finally:
                h_single.close()

            # 2. 3-shard Head-Parallel MoE (via explicit CSV "cpu,cpu,cpu") + LoRA shallow clone
            h_hp = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cpu",
                dtype=torch.bfloat16,
                moe_devices="cpu,cpu,cpu",
            )
            try:
                self.assertIsNotNone(h_hp.head_parallel_executor)
                self.assertTrue(h_hp.head_parallel_executor.is_active)
                self.assertTrue(h_hp.runtime_policy.head_parallel_moe)
                y_hp = h_hp.model(x, text, coords, modality, tf, t_len)
                self.assertTrue(torch.equal(y_hp, y_single))
                self.assertGreaterEqual(h_hp.head_parallel_executor.stats["forward_calls"], 1)

                h_hp_lora = h_hp.with_lora_stack(lora_stack)
                self.assertIs(h_hp_lora.head_parallel_executor, h_hp.head_parallel_executor)
                y_hp_lora = h_hp_lora.model(x, text, coords, modality, tf, t_len)
                self.assertTrue(torch.equal(y_hp_lora, y_single_lora))
            finally:
                h_hp.close()
                self.assertFalse(h_hp.head_parallel_executor.is_active)

            # 3. CPU Activation Offload + Core Streaming + Head-Parallel MoE!
            h_off = load_magi2_fitq2_checkpoint(
                ckpt,
                load_mode="nvme_streaming",
                core_offload="layer",
                activation_offload="cpu",
                core_streaming="nvme_streaming",
                device="cpu",
                dtype=torch.bfloat16,
                moe_devices="cpu,cpu",
            )
            try:
                self.assertIsNotNone(h_off.head_parallel_executor)
                y_off = h_off.model(x, text, coords, modality, tf, t_len)
                self.assertTrue(torch.allclose(y_off, y_single, atol=1e-4, rtol=1e-4))
                self.assertGreaterEqual(h_off.head_parallel_executor.stats["cpu_io_calls"], 1)
            finally:
                h_off.close()

            # 4. ComfyUI node optional input presence check
            opt_inputs = MAGI2ModelLoader.INPUT_TYPES()["optional"]
            self.assertIn("moe_devices", opt_inputs)


if __name__ == "__main__":
    unittest.main()
