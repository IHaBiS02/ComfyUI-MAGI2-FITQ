# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only numerical conformance tests for mHC, SwiGLU7, attention sinks, and Magi2Transformer."""

from __future__ import annotations

import math
import unittest

import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
)
from magi2_fitq.model.attention import _chunked_attention_with_sinks
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.mhc import (
    FlagshipHyperConnection,
    ForwardContext,
    PreviewLayerMHC,
    swiglu7,
)
from magi2_fitq.model.sampling import Magi2Sequence, denoise_euler


def _mini_config(variant: str) -> Magi2Config:
    if variant == "refiner":
        return Magi2Config(
            variant="refiner",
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
            use_multimodal_rope=False,
            use_attn_sinks=False,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
            moe=Magi2MoEConfig(enabled=False, moe_layers=()),
            sampling=Magi2SamplingConfig(vae_stride=(4, 4, 4), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )
    is_prev = variant == "preview"
    return Magi2Config(
        variant=variant,
        num_layers=4,
        hidden_size=32,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=2 if is_prev else 1,
        video_in_channels=8,
        audio_in_channels=8,
        text_in_channels=16,
        intermediate_size=32,
        mm_layers=(0, 3),
        use_multimodal_rope=not is_prev,
        use_attn_sinks=True,
        swiglu_layout="interleaved" if is_prev else "chunked",
        rms_norm_weight_bias=1.0 if is_prev else 0.0,
        has_post_final_norm=is_prev,
        mhc=Magi2MHCConfig(enabled=True, style="preview" if is_prev else "flagship", num_stream=4),
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=4,
            top_k=2,
            route_scale=2.0,
            num_heads=2,
            moe_layers=(1, 2),
            expert_intermediate_size=16,
            shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16,
            split_merge_intermediate_size=None if is_prev else 32,
        ),
        sampling=Magi2SamplingConfig(
            vae_stride=(4, 4, 4),
            z_dim=8,
            num_inference_steps=2,
            time_channel_dim=16,
            audio_latent_fps=25.0,
            cfg_free=not is_prev,
        ),
    )


class TestModelPrimitives(unittest.TestCase):
    def test_mhc_doubly_stochastic_both_styles(self):
        torch.manual_seed(0)
        mod = torch.tensor([0, 0, 1, 1, 2, 2])
        ctx = ForwardContext(mod, valid=6)
        s = torch.randn(6, 4, 32, dtype=torch.float32)

        # Flagship
        hc_f = FlagshipHyperConnection(4, 32, num_modality=3)
        torch.nn.init.normal_(hc_f.proj.weight, std=0.05)
        h_post, h_res, mixed = hc_f.pre(s, ctx)
        self.assertEqual(tuple(mixed.shape), (6, 32))
        self.assertTrue(torch.allclose(h_res.sum(dim=-1), torch.ones(6, 4), atol=1e-5))
        self.assertTrue(torch.allclose(h_res.sum(dim=-2), torch.ones(6, 4), atol=1e-5))
        s_next = hc_f.post(s, mixed, h_post, h_res)
        self.assertEqual(tuple(s_next.shape), (6, 4, 32))

        # Preview
        hc_p = PreviewLayerMHC(Magi2MHCConfig(style="preview", num_stream=4), 32, num_modality=3)
        torch.nn.init.normal_(hc_p.mhc_phi_fused_attn, std=0.1)
        h_post_p, h_res_p, mixed_p = hc_p.pre_attn(s, ctx)
        self.assertEqual(tuple(mixed_p.shape), (6, 32))
        self.assertTrue(torch.allclose(h_res_p.sum(dim=-1), torch.ones(6, 4), atol=1e-5))
        self.assertTrue(torch.allclose(h_res_p.sum(dim=-2), torch.ones(6, 4), atol=1e-5))

    def test_swiglu7_interleaved_vs_chunked_and_clamping(self):
        g = torch.tensor([[-2.0, 0.5, 12.0]])
        u = torch.tensor([[-15.0, 0.25, 15.0]])
        x_chunk = torch.cat([g, u], dim=-1)
        x_inter = torch.stack([g, u], dim=-1).flatten(-2)
        y_c = swiglu7(x_chunk, layout="chunked")
        y_i = swiglu7(x_inter, layout="interleaved")
        self.assertTrue(torch.allclose(y_c, y_i, atol=1e-6))
        # Verify upper clamp at 7.0 and linear clamp at [-7.0, 7.0]
        expected_2 = 7.0 * torch.sigmoid(torch.tensor(1.702 * 7.0)) * (7.0 + 1.0)
        self.assertAlmostEqual(float(y_c[0, 2].item()), float(expected_2.item()), places=5)

    def test_attention_with_sinks_matches_naive_fp64(self):
        torch.manual_seed(7)
        seq, valid, h_q, h_kv, d = 19, 15, 4, 2, 16
        q = torch.randn(seq, h_q, d, dtype=torch.float32)
        k = torch.randn(seq, h_kv, d, dtype=torch.float32)
        v = torch.randn(seq, h_kv, d, dtype=torch.float32)
        sinks = torch.tensor([-1.5, 0.0, 0.7, 2.0], dtype=torch.float32)

        got = _chunked_attention_with_sinks(q, k, v, sinks, valid, q_chunk=4, kv_chunk=5)

        # Naive exact FP64 softmax with one explicit zero-value sink key per head
        qf = q[:valid].double().transpose(0, 1)  # [H, V, D]
        kf = k[:valid].double().repeat_interleave(h_q // h_kv, dim=1).transpose(0, 1)
        vf = v[:valid].double().repeat_interleave(h_q // h_kv, dim=1).transpose(0, 1)
        logits = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(d)  # [H, V, V]
        sink_col = sinks.double().view(h_q, 1, 1).expand(h_q, valid, 1)
        probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
        ref_valid = torch.matmul(probs, vf).transpose(0, 1).float()
        ref = torch.cat([ref_valid, torch.zeros(seq - valid, h_q, d)], dim=0)
        self.assertLess((got - ref).abs().max().item(), 1e-5)

    def test_transformer_and_euler_all_three_variants_cpu(self):
        for variant in ("preview", "refiner", "flagship"):
            torch.manual_seed(11)
            cfg = _mini_config(variant)
            model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
            for p in model.parameters():
                torch.nn.init.normal_(p, std=0.02)
            model.eval()

            grid = (2, 2, 2)
            video = torch.randn(cfg.video_in_channels, *grid)
            audio = torch.randn(3, cfg.audio_in_channels)
            text = torch.randn(4, cfg.text_in_channels)
            seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text, device="cpu")
            neg_seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=torch.zeros_like(text), device="cpu")

            out_v, out_a = denoise_euler(
                model,
                seq,
                video=video,
                audio=audio,
                steps=2,
                video_shift=7.0,
                audio_shift=3.0,
                neg_seq=None if cfg.sampling.cfg_free else neg_seq,
                video_cfg_scale=1.0 if cfg.sampling.cfg_free else 2.0,
                audio_cfg_scale=1.0 if cfg.sampling.cfg_free else 2.5,
            )
            self.assertEqual(tuple(out_v.shape), tuple(video.shape))
            self.assertEqual(tuple(out_a.shape), tuple(audio.shape))
            self.assertTrue(torch.isfinite(out_v).all())
            self.assertTrue(torch.isfinite(out_a).all())


if __name__ == "__main__":
    unittest.main()
