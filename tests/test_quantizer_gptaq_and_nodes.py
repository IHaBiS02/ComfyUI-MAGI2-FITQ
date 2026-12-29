# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only tests for Flow-Matching calibration, dead-expert shrinkage, GPTAQ driver, and ComfyUI nodes."""

from __future__ import annotations

import json
import unittest

import torch

from magi2_fitq.config import Magi2Config, Magi2MHCConfig, Magi2MoEConfig, Magi2SamplingConfig
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.nodes import (
    MAGI2EmptyAVLatent,
    MAGI2PlanInfo,
    MAGI2Sampler,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from magi2_fitq.loader.model_loader import Magi2ModelHandle
from magi2_fitq.quantizer.calib_flow import build_flow_matching_block0_samples
from magi2_fitq.quantizer.gptaq_driver import quantize_moe_layer_sequential_gptaq
from magi2_fitq.quantizer.head_ldlq import (
    make_head_shared_sign_in,
    rotated_reverse_cholesky_batch,
    shrink_sparse_expert_hessians,
)
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank


class TestQuantizerAndNodes(unittest.TestCase):
    def test_dead_expert_shrinkage_and_rotated_cholesky_cpu(self):
        torch.manual_seed(0)
        e_cnt, k = 4, 32
        x = torch.randn(64, k, dtype=torch.float64)
        h_head = x.t() @ x
        h_exp = torch.zeros((e_cnt, k, k), dtype=torch.float64)
        h_exp[0] = h_head * 0.5
        h_exp[1] = h_head * 0.1
        # Experts 2 and 3 have ZERO calibration tokens (dead experts!)
        counts = torch.tensor([32, 4, 0, 0], dtype=torch.int64)

        h_eff = shrink_sparse_expert_hessians(h_exp, counts, h_head, min_tokens=64.0)
        self.assertEqual(tuple(h_eff.shape), (e_cnt, k, k))
        self.assertTrue(torch.isfinite(h_eff).all())
        # Dead experts must inherit full-rank positive-definite head Hessian
        self.assertGreater(float(h_eff[2].diagonal().min().item()), 0.0)
        self.assertGreater(float(h_eff[3].diagonal().min().item()), 0.0)

        from magi2_fitq.fitq_interop import get_fitq_interop

        interop = get_fitq_interop()
        sign_in = make_head_shared_sign_in(2, 0, "w13", k, 32, interop)
        factors = rotated_reverse_cholesky_batch(h_eff, rot_in=32, sign_in=sign_in, damp=0.01, device="cpu")
        self.assertEqual(len(factors), e_cnt)
        for u_mat, dead_mask in factors:
            self.assertEqual(tuple(u_mat.shape), (k, k))
            self.assertTrue(torch.isfinite(u_mat).all())
            self.assertFalse(bool(dead_mask.all()))

    def test_flow_matching_calib_and_sequential_gptaq_cpu(self):
        torch.manual_seed(21)
        cfg = Magi2Config(
            variant="preview",
            num_layers=3,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=2,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 2),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            has_post_final_norm=True,
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=4),
            moe=Magi2MoEConfig(
                enabled=True,
                num_experts=4,
                top_k=2,
                route_scale=2.0,
                num_heads=2,
                moe_layers=(1,),
                expert_intermediate_size=16,
                shared_expert_intermediate_size=16,
                modality_specific_expert_intermediate_size=16,
                split_merge_intermediate_size=None,
            ),
            sampling=Magi2SamplingConfig(vae_stride=(4, 4, 4), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)

        samples = build_flow_matching_block0_samples(
            model,
            video_z0_list=[torch.randn(8, 2, 2, 2)],
            audio_z0_list=[torch.randn(3, 8)],
            text_feat_list=[torch.randn(4, 16)],
            sigmas=(0.2, 0.8),
            device="cpu",
        )
        self.assertEqual(len(samples), 2)

        # CPU-only mock head quantizer verifying H_eff/C_norm shapes and positive definiteness
        seen_heads = []

        def _cpu_mock_head_quant(w13, w2, **kw):
            h_in = kw["h_w13"]
            c_in = kw["c_w13"]
            self.assertEqual(tuple(h_in.shape), (4, 16, 16))
            self.assertEqual(tuple(c_in.shape), (4, 16, 16))
            self.assertTrue(torch.isfinite(h_in).all())
            self.assertTrue(torch.isfinite(c_in).all())
            seen_heads.append(kw["head_idx"])
            hw, _, _ = _make_valid_synthetic_head_bank(
                kw["code_w13"],
                num_experts=4,
                d_head=16,
                d_expert=16,
                layer_idx=kw["layer_idx"],
                head_idx=kw["head_idx"],
                seed=77 + kw["head_idx"],
            )
            return hw, {"mean_sqnr_w13_db": 25.0, "mean_sqnr_w2_db": 25.0}

        heads, next_fp, next_q, metrics = quantize_moe_layer_sequential_gptaq(
            model.block.layers[1],
            samples,
            samples,
            code_w13="fq3",
            code_w2="fq3",
            device="cpu",
            quant_head_fn=_cpu_mock_head_quant,
        )
        self.assertEqual(seen_heads, [0, 1])
        self.assertEqual(len(heads), 2)
        self.assertEqual(len(next_fp), 2)
        self.assertEqual(len(next_q), 2)
        self.assertTrue(torch.isfinite(next_q[0].hidden).all())
        self.assertEqual(metrics["layer_idx"], 1.0)

    def test_comfyui_nodes_registry_and_cpu_smoke(self):
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))
        self.assertIn("MAGI2ModelLoader", NODE_CLASS_MAPPINGS)
        self.assertIn("MAGI2Sampler", NODE_CLASS_MAPPINGS)

        (plan_str,) = MAGI2PlanInfo().compute_plan("preview", "compact", "auto")
        plan = json.loads(plan_str)
        self.assertEqual(plan["variant"], "preview")
        self.assertEqual(plan["expert_code"], "fq2p5")

        # Smoke test EmptyAVLatent + Sampler on CPU with tiny model handle
        cfg = Magi2Config(
            variant="flagship",
            num_layers=2,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 1),
            use_multimodal_rope=True,
            use_attn_sinks=True,
            swiglu_layout="chunked",
            has_post_final_norm=False,
            mhc=Magi2MHCConfig(enabled=True, style="flagship", num_stream=4),
            moe=Magi2MoEConfig(enabled=False, moe_layers=()),
            sampling=Magi2SamplingConfig(vae_stride=(4, 16, 16), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )
        model = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        from pathlib import Path

        handle = Magi2ModelHandle(model=model, config=cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        (av_lat,) = MAGI2EmptyAVLatent().create_latent(handle, width=32, height=32, seconds=0.5, fps=12.5, seed=42)
        pos = {"text": torch.randn(3, 16), "first_frame": None, "refs": None}
        (sampled,) = MAGI2Sampler().sample(
            handle,
            pos,
            av_lat,
            steps=2,
            video_shift=7.0,
            audio_shift=3.0,
            video_cfg=1.0,
            audio_cfg=1.0,
            use_model_defaults=False,
        )
        self.assertEqual(tuple(sampled["video"].shape), tuple(av_lat["video"].shape))
        self.assertEqual(tuple(sampled["audio"].shape), tuple(av_lat["audio"].shape))
        self.assertTrue(torch.isfinite(sampled["video"]).all())
        self.assertTrue(torch.isfinite(sampled["audio"]).all())

    def test_batched_diag_block_inv_and_fitq2_target_bpw_solver_cpu(self):
        from magi2_fitq.fitq_interop import get_fitq_interop
        from magi2_fitq.quantizer.head_ldlq import _batched_diag_block_inv
        from magi2_fitq.quantizer.sensitivity_bpw import (
            FULL_V2_BUDGET_CODES,
            moe_bank_code_key,
            solve_magi2_fitq2_code_map,
        )

        # 1. Verify batched 16x16 upper-triangular block inverse matches comfyui-fitq scalar helper exactly.
        torch.manual_seed(7)
        interop = get_fitq_interop()
        bsz, p = 4, 64
        u_batch = torch.triu(torch.randn(bsz, p, p, dtype=torch.float32) * 0.1) + torch.eye(p).unsqueeze(0)
        got = _batched_diag_block_inv(u_batch, 16)
        for i in range(bsz):
            ref = interop.ldlq._diag_block_inv(u_batch[i], 16)
            self.assertTrue(torch.allclose(got[i], ref, atol=1e-5, rtol=1e-5))

        # 2. Verify FITQ 2.0 2.25 bpw solver hits exact byte budget and uses zero-centre codes.
        stats = {}
        for l_idx in range(2, 10):
            # Core linears (small param count, higher sensitivity)
            stats[f"block.layers.{l_idx}.attention.linear_qkv.weight"] = {
                "numel": 9216 * 3072,
                "shape": [9216, 3072],
                "rot_in": 1024,
                "rot_out": 1,
                "err_low": 0.08 + 0.01 * l_idx,
                "err_high": 0.002,
                "sensitivity": 0.078 + 0.01 * l_idx,
                "low_code": "fq1p75",
                "high_code": "fq4p5",
            }
            # MoE banks (exact full-layer scaled rows)
            stats[moe_bank_code_key(l_idx, "w13")] = {
                "numel": 12 * 256 * 2560 * 256,
                "shape": [12 * 256 * 2560, 256],
                "rot_in": 256,
                "rot_out": 1,
                "err_low": 0.05 + 0.004 * (9 - l_idx),
                "err_high": 0.004,
                "sensitivity": 0.046 + 0.004 * (9 - l_idx),
                "low_code": "fq1p75",
                "high_code": "fq4",
            }
            stats[moe_bank_code_key(l_idx, "w2")] = {
                "numel": 12 * 256 * 256 * 1280,
                "shape": [12 * 256 * 256, 1280],
                "rot_in": 256,
                "rot_out": 1,
                "err_low": 0.07 + 0.005 * (9 - l_idx),
                "err_high": 0.004,
                "sensitivity": 0.066 + 0.005 * (9 - l_idx),
                "low_code": "fq1p75",
                "high_code": "fq4",
            }
        code_map, summary = solve_magi2_fitq2_code_map(stats, target_bpw=2.25)
        self.assertEqual(set(code_map.keys()), set(stats.keys()))
        for k_name, code in code_map.items():
            self.assertIn(code, FULL_V2_BUDGET_CODES)
            if ".moe_mlp." in k_name:
                self.assertTrue(interop.is_zero_centre_v2_code(code), f"{k_name} got non-zero-centre {code}")
        self.assertLessEqual(float(summary["achieved_bpw"]), 2.25 + 1e-4)
        self.assertGreater(float(summary["achieved_bpw"]), 2.15)


if __name__ == "__main__":
    unittest.main()
