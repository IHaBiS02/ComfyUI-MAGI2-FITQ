# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Phase 1-3 unit and regression tests for Runtime Policy, Hybrid RAM, GPU Cache, Parallel pread, and Autotune."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    magi2_flagship_config,
    magi2_preview_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader import nvme_streamer as ns_mod
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    sha256_file,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.loader.nvme_streamer import _pread_exact_into
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.sampling import Magi2Sequence
from magi2_fitq.runtime_policy import (
    GiB,
    allow_high_vram_path,
    plan_tiered_moe_placement,
    resolve_runtime_policy,
)
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank


def _tiny_4moe_cfg() -> Magi2Config:
    return Magi2Config(
        variant="flagship",
        hidden_size=64,
        intermediate_size=128,
        num_layers=6,
        num_heads_q=4,
        num_heads_kv=2,
        head_dim=16,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        mm_layers=(0, 5),
        post_norm_layers=(),
        use_multimodal_rope=True,
        use_attn_sinks=True,
        rms_norm_weight_bias=0.0,
        swiglu_layout="chunked",
        mhc=Magi2MHCConfig(enabled=True, style="flagship", num_stream=4, sinkhorn_iters=5),
        moe=Magi2MoEConfig(
            enabled=True,
            moe_layers=(1, 2, 3, 4),
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=32,
            shared_expert_intermediate_size=32,
            modality_specific_expert_intermediate_size=32,
            split_merge_intermediate_size=64,
        ),
        sampling=Magi2SamplingConfig(z_dim=16, vae_stride=(4, 16, 16), time_channel_dim=16, cfg_free=True),
    )


def _write_tiny_4moe_checkpoint(root: Path, cfg: Magi2Config) -> tuple[Magi2Transformer, Path]:
    from safetensors.torch import save_file

    torch.manual_seed(11)
    model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
    ckpt_dir = root / "tiny_4moe_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    moe_entries = []
    for li in cfg.moe.moe_layers:
        heads = [
            _make_valid_synthetic_head_bank(
                "fq2",
                num_experts=cfg.moe.num_experts,
                d_head=cfg.moe_d_head,
                d_expert=cfg.moe.expert_intermediate_size,
                layer_idx=li,
                head_idx=h_i,
                seed=500 + li * 17 + h_i,
            )[0]
            for h_i in range(cfg.moe.num_heads)
        ]
        entry = write_moe_layer_shard(
            ckpt_dir,
            li,
            heads,
            num_experts=cfg.moe.num_experts,
            d_head=cfg.moe_d_head,
            d_expert=cfg.moe.expert_intermediate_size,
        )
        moe_entries.append(entry)

    core_sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not k.endswith(".W_gate_up") and not k.endswith(".W_down")
    }
    core_path = ckpt_dir / CORE_SHARD_NAME
    save_file(core_sd, str(core_path), metadata={"format": FORMAT_VERSION})
    core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}
    write_manifest(ckpt_dir, cfg, core_meta, moe_entries)
    return model, ckpt_dir


class TestRuntimePolicyAndHybridCache(unittest.TestCase):
    def test_4gb_to_12gb_strictly_legacy_vram_with_independent_ram_policy(self) -> None:
        flag_cfg = magi2_flagship_config()
        cuda0 = torch.device("cuda:0")

        # 4 GB GPU + 16 GB RAM -> strictly legacy VRAM & zero hybrid RAM cache
        p_4_16 = resolve_runtime_policy(
            exec_device=cuda0,
            config=flag_cfg,
            core_bytes=24 * GiB,
            per_layer_moe_bytes=int(3.3 * GiB),
            total_moe_bytes=118 * GiB,
            core_offload="layer",
            activation_offload="cpu",
            core_streaming="nvme_streaming",
            performance_mode="auto",
            _total_vram_bytes=4 * GiB,
            _free_vram_bytes=int(3.5 * GiB),
            _avail_ram_bytes=8 * GiB,
            _total_ram_bytes=16 * GiB,
        )
        self.assertFalse(p_4_16.high_vram)
        self.assertEqual(p_4_16.gpu_cache_bytes, 0)
        self.assertIsNone(p_4_16.workspace_bytes)
        self.assertFalse(p_4_16.gemm_autotune)
        self.assertEqual(p_4_16.ram_cache_bytes, 0)

        # 4 GB GPU + 64 GB RAM -> VRAM stays strictly legacy, BUT Hybrid RAM cache activates independently!
        p_4_64 = resolve_runtime_policy(
            exec_device=cuda0,
            config=flag_cfg,
            core_bytes=24 * GiB,
            per_layer_moe_bytes=int(3.3 * GiB),
            total_moe_bytes=118 * GiB,
            core_offload="layer",
            activation_offload="cpu",
            core_streaming="nvme_streaming",
            performance_mode="auto",
            _total_vram_bytes=4 * GiB,
            _free_vram_bytes=int(3.5 * GiB),
            _avail_ram_bytes=54 * GiB,
            _total_ram_bytes=64 * GiB,
        )
        self.assertFalse(p_4_64.high_vram)
        self.assertEqual(p_4_64.gpu_cache_bytes, 0)
        self.assertIsNone(p_4_64.workspace_bytes)
        self.assertFalse(p_4_64.gemm_autotune)
        self.assertGreaterEqual(p_4_64.ram_cache_bytes, 30 * GiB)

        # Even if user forces high_vram on 4 GB or 12 GB GPU -> fail-closed to legacy VRAM!
        for vram_gb in (4, 6, 8, 12):
            self.assertFalse(
                allow_high_vram_path(cuda0, vram_gb * GiB, (vram_gb - 1) * GiB, "none", "high_vram")
            )

        # Explicit legacy mode disables BOTH high_vram and hybrid RAM cache
        p_leg = resolve_runtime_policy(
            exec_device=cuda0,
            config=flag_cfg,
            core_bytes=24 * GiB,
            per_layer_moe_bytes=int(3.3 * GiB),
            total_moe_bytes=118 * GiB,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="legacy",
            _total_vram_bytes=96 * GiB,
            _free_vram_bytes=90 * GiB,
            _avail_ram_bytes=120 * GiB,
            _total_ram_bytes=128 * GiB,
        )
        self.assertFalse(p_leg.high_vram)
        self.assertEqual(p_leg.gpu_cache_bytes, 0)
        self.assertEqual(p_leg.ram_cache_bytes, 0)
        self.assertFalse(p_leg.gemm_autotune)

    def test_high_vram_policy_scales_workspace_and_gpu_cache_cleanly(self) -> None:
        flag_cfg = magi2_flagship_config()
        prev_cfg = magi2_preview_config()
        cuda0 = torch.device("cuda:0")

        # 96 GB RTX PRO 6000 + Flagship -> smart 6 GiB workspace cap, > 70 GiB left for packed GPU cache!
        p96 = resolve_runtime_policy(
            exec_device=cuda0,
            config=flag_cfg,
            core_bytes=24 * GiB,
            per_layer_moe_bytes=int(3.3 * GiB),
            total_moe_bytes=118 * GiB,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="auto",
            core_already_allocated=True,
            _total_vram_bytes=96 * GiB,
            _free_vram_bytes=92 * GiB,
            _avail_ram_bytes=180 * GiB,
            _total_ram_bytes=256 * GiB,
        )
        self.assertTrue(p96.high_vram)
        self.assertTrue(p96.gemm_autotune)
        self.assertEqual(p96.workspace_cap_bytes, 6 * GiB)
        self.assertGreaterEqual(p96.gpu_cache_bytes, 70 * GiB)

        # 48 GB L40S + Preview (core 6.5 GiB already on GPU, MoE 28 GiB) -> fits all MoE in GPU cache!
        p48 = resolve_runtime_policy(
            exec_device=cuda0,
            config=prev_cfg,
            core_bytes=int(6.5 * GiB),
            per_layer_moe_bytes=int(1.1 * GiB),
            total_moe_bytes=28 * GiB,
            core_offload="none",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="auto",
            core_already_allocated=True,
            _total_vram_bytes=48 * GiB,
            _free_vram_bytes=40 * GiB,
            _avail_ram_bytes=120 * GiB,
            _total_ram_bytes=128 * GiB,
        )
        self.assertTrue(p48.high_vram)
        self.assertGreaterEqual(p48.gpu_cache_bytes, 28 * GiB)

    def test_spaced_vs_contiguous_disjoint_tiered_moe_placement(self) -> None:
        moe_layers = tuple(range(2, 38))  # 36 Flagship MoE layers
        l_sz = 3 * GiB
        layer_bytes = {l: l_sz for l in moe_layers}

        # 30 cached (6 GPU + 24 RAM), 6 on NVMe SSD -> spaced leaves exact [7, 13, 19, 25, 31, 37]!
        sp = plan_tiered_moe_placement(
            moe_layers,
            layer_bytes,
            gpu_budget_bytes=6 * l_sz,
            ram_budget_bytes=24 * l_sz,
            placement="spaced",
        )
        self.assertEqual(len(sp.gpu_layers), 6)
        self.assertEqual(len(sp.ram_layers), 24)
        self.assertEqual(sp.disk_layers, (7, 13, 19, 25, 31, 37))
        # Strictly disjoint partition covering all 36 layers
        self.assertEqual(set(sp.gpu_layers) & set(sp.ram_layers), set())
        self.assertEqual(set(sp.gpu_layers) & set(sp.disk_layers), set())
        self.assertEqual(set(sp.ram_layers) & set(sp.disk_layers), set())
        self.assertEqual(set(sp.gpu_layers) | set(sp.ram_layers) | set(sp.disk_layers), set(moe_layers))

        # Contiguous placement puts last 6 layers on SSD
        cg = plan_tiered_moe_placement(
            moe_layers,
            layer_bytes,
            gpu_budget_bytes=6 * l_sz,
            ram_budget_bytes=24 * l_sz,
            placement="contiguous",
        )
        self.assertEqual(cg.gpu_layers, (2, 3, 4, 5, 6, 7))
        self.assertEqual(cg.disk_layers, (32, 33, 34, 35, 36, 37))

    def test_parallel_stripe_pread_exact_bytes_and_stop_event(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blob.bin"
            payload = os.urandom(512 * 1024 + 137)  # non-page-aligned size
            p.write_bytes(payload)
            fd = os.open(str(p), os.O_RDONLY)
            try:
                with patch.object(ns_mod, "_PARALLEL_PREAD_THRESHOLD_BYTES", 64 * 1024):
                    b1 = bytearray(len(payload))
                    _pread_exact_into(fd, memoryview(b1), 0, chunk_bytes=32 * 1024, io_threads=1)
                    b4 = bytearray(len(payload))
                    _pread_exact_into(fd, memoryview(b4), 0, chunk_bytes=32 * 1024, io_threads=4)
                    self.assertEqual(bytes(b1), payload)
                    self.assertEqual(bytes(b4), payload)

                    # Verify stop_event aborts cleanly under parallel pread
                    ev = threading.Event()
                    ev.set()
                    b_abort = bytearray(len(payload))
                    with self.assertRaises(InterruptedError):
                        _pread_exact_into(fd, memoryview(b_abort), 0, chunk_bytes=32 * 1024, stop_event=ev, io_threads=4)
            finally:
                os.close(fd)

    def test_hybrid_ram_residency_cache_aware_prefetch_shrink_and_bit_parity(self) -> None:
        cfg = _tiny_4moe_cfg()
        with tempfile.TemporaryDirectory() as td:
            _, ckpt_dir = _write_tiny_4moe_checkpoint(Path(td), cfg)
            # Determine exact per-layer shard size so we can budget EXACTLY 2 of 4 MoE layers in RAM!
            l1_bytes = (ckpt_dir / "moe_layer_01.safetensors").stat().st_size
            l2_bytes = (ckpt_dir / "moe_layer_02.safetensors").stat().st_size
            two_layer_budget = l1_bytes + l2_bytes + 64

            h_res = load_magi2_fitq2_checkpoint(
                ckpt_dir, load_mode="resident", device="cpu", dtype=torch.float32, performance_mode="legacy"
            )
            h_hyb = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="hybrid",
                device="cpu",
                dtype=torch.float32,
                ram_cache_gb=float(two_layer_budget) / float(GiB),
                ram_reserve_gb=0.0,
                placement="spaced",
                io_threads=2,
            )
            try:
                assert h_hyb.streamer is not None
                self.assertEqual(h_hyb.load_mode, "hybrid")
                # Spaced placement for 2 cached + 2 disk out of (1, 2, 3, 4): disk=(2, 4), ram=(1, 3)
                self.assertEqual(h_hyb.streamer._ram_resident_plan, {1, 3})
                self.assertEqual(h_hyb.streamer._disk_plan, {2, 4})

                torch.manual_seed(99)
                grid = (2, 2, 2)
                vid = torch.randn(cfg.video_in_channels, *grid)
                aud = torch.randn(3, cfg.audio_in_channels)
                txt = torch.randn(4, cfg.text_in_channels)
                seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=txt, device="cpu")
                vt = torch.tensor([0.5, 0.5])

                with torch.no_grad():
                    v_ref, a_ref = seq.forward(h_res.model, vid, vt, aud, 0.5)
                    # Step 1: cold start populates RAM cache for {1, 3}, reads all 4 from disk
                    v_h1, a_h1 = seq.forward(h_hyb.model, vid, vt, aud, 0.5)
                    self.assertEqual(h_hyb.streamer.stats["disk_reads"], 4)
                    self.assertEqual(h_hyb.streamer.stats["ram_cache_hits"], 0)
                    self.assertEqual(set(h_hyb.streamer._resident_banks.keys()), {1, 3})

                    # Step 2: {1, 3} hit RAM cache (0 SSD reads!), ONLY {2, 4} read from disk (total 4 -> 6)!
                    v_h2, a_h2 = seq.forward(h_hyb.model, vid, vt, aud, 0.5)
                    self.assertEqual(h_hyb.streamer.stats["disk_reads"], 6)
                    self.assertEqual(h_hyb.streamer.stats["ram_cache_hits"], 2)
                    self.assertGreater(h_hyb.streamer.stats["ram_cache_hit_bytes"], 0)
                    self.assertGreaterEqual(h_hyb.streamer.stats["prefetch_hits"], 1)

                    # Bit-exact parity across resident, hybrid step 1, and hybrid step 2!
                    self.assertEqual(float((v_ref - v_h1).abs().max().item()), 0.0)
                    self.assertEqual(float((a_ref - a_h1).abs().max().item()), 0.0)
                    self.assertEqual(float((v_ref - v_h2).abs().max().item()), 0.0)
                    self.assertEqual(float((a_ref - a_h2).abs().max().item()), 0.0)

                    # Simulate RAM pressure -> shrink evicts 1 layer (layer 3) -> Step 3 seamlessly re-reads from pinned FD!
                    evicted = h_hyb.streamer.shrink_ram_cache()
                    self.assertEqual(evicted, 1)
                    self.assertEqual(set(h_hyb.streamer._resident_banks.keys()), {1})
                    v_h3, a_h3 = seq.forward(h_hyb.model, vid, vt, aud, 0.5)
                    self.assertEqual(float((v_ref - v_h3).abs().max().item()), 0.0)
                    self.assertEqual(float((a_ref - a_h3).abs().max().item()), 0.0)
            finally:
                h_res.close()
                h_hyb.close()


if __name__ == "__main__":
    unittest.main()
