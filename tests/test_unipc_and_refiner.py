# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unit tests for official SandAI FlowUniPCMultistepScheduler, cfg_trick, and Stage-2 Refiner."""

from __future__ import annotations

from dataclasses import replace
import unittest
import torch

from magi2_fitq.config import magi2_refiner_config
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.sampling import (
    FlowUniPCMultistepScheduler,
    Magi2References,
    Magi2Sequence,
    _build_video_cfg_tensor,
    denoise_unipc,
    refine_preview_latent,
    zero_snr_ddpm_sigmas,
)


class _ConstVelocityModel:
    """Linear flow oracle v(x_t, t) = x1 - x0 where x_t = (1-t)*x0 + t*x1 -> exact recovery of x0."""

    def __init__(self, v_target: torch.Tensor, a_target: torch.Tensor) -> None:
        self.v_target = v_target
        self.a_target = a_target

    def __call__(self, x, text, coords, modality, time_features, valid, local_attn_spec=None):
        out = torch.zeros_like(x)
        v_flat = self.v_target.flatten(1).transpose(0, 1)
        nv = v_flat.shape[0]
        out[:nv, : v_flat.shape[1]] = v_flat
        na = self.a_target.shape[0]
        if na > 0:
            out[nv : nv + na, : self.a_target.shape[1]] = self.a_target
        return out


class TestUniPCAndRefiner(unittest.TestCase):
    def test_unipc_linear_flow_recovers_x0_exactly_without_nans(self) -> None:
        torch.manual_seed(0)
        x0 = torch.randn(4, 3, 2, 2)
        x1 = torch.randn(4, 3, 2, 2)
        v_true = x1 - x0
        sched = FlowUniPCMultistepScheduler(solver_order=2, shift=5.0)
        sched.set_timesteps(20, shift=5.0)
        x = (1.0 - float(sched.sigmas[0])) * x0 + float(sched.sigmas[0]) * x1
        for _ in range(20):
            x = sched.step(v_true, x)
            self.assertTrue(torch.isfinite(x).all())
        self.assertLess((x - x0).abs().max().item(), 1e-4)

    def test_video_cfg_trick_tensor(self) -> None:
        t = _build_video_cfg_tensor(16, 5.0, cfg_trick_frames=13, cfg_trick_value=2.0, device=torch.device("cpu"))
        self.assertEqual(tuple(t.shape), (1, 16, 1, 1))
        self.assertTrue(torch.allclose(t[:, :13], torch.full((1, 13, 1, 1), 2.0)))
        self.assertTrue(torch.allclose(t[:, 13:], torch.full((1, 3, 1, 1), 5.0)))

    def test_zero_snr_ddpm_sigmas_monotonic_and_bounded(self) -> None:
        s = zero_snr_ddpm_sigmas(1000, flip=True)
        self.assertEqual(tuple(s.shape), (1000,))
        self.assertGreater(float(s[0]), 0.99)
        self.assertAlmostEqual(float(s[-1]), 0.0, places=5)
        self.assertGreater(float(s[220]), 0.5)
        self.assertLess(float(s[220]), 0.95)

    def test_refine_preview_latent_tiny_refiner_end_to_end(self) -> None:
        cfg = replace(
            magi2_refiner_config(),
            num_layers=1,
            hidden_size=64,
            head_dim=16,
            num_heads_q=4,
            num_heads_kv=2,
            intermediate_size=128,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            mm_layers=(0,),
            local_attn_layers=(0,),
        )
        model = Magi2Transformer(cfg).eval()
        stage1 = torch.randn(8, 3, 2, 2)
        pos = torch.randn(4, 16)
        neg = torch.zeros(0, 16)
        out = refine_preview_latent(
            model,
            stage1,
            pos_text=pos,
            neg_text=neg,
            refiner_height=32,  # 32 // 16 = 2
            refiner_width=64,   # 64 // 16 = 4
            steps=3,
            shift=5.0,
            noise_value=220,
            video_cfg_scale=2.0,
            seed=7,
        )
        # 2*3 - 1 = 5 frames, 2x4 spatial latent
        self.assertEqual(tuple(out.shape), (8, 5, 2, 4))
        self.assertTrue(torch.isfinite(out).all())

    def test_denoise_unipc_runs_with_cfg_trick(self) -> None:
        cfg = replace(
            magi2_refiner_config(),
            num_layers=1,
            hidden_size=64,
            head_dim=16,
            num_heads_q=4,
            num_heads_kv=2,
            intermediate_size=128,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            mm_layers=(0,),
            local_attn_layers=(),
        )
        v0 = torch.randn(8, 4, 2, 2)
        a0 = torch.randn(5, 8)
        oracle = _ConstVelocityModel(v0, a0)
        seq = Magi2Sequence(cfg, grid=(4, 2, 2), fps=12.5, audio_len=5, text=torch.randn(3, 16), refs=Magi2References())
        nseq = Magi2Sequence(cfg, grid=(4, 2, 2), fps=12.5, audio_len=5, text=torch.zeros(0, 16), refs=Magi2References())
        v_out, a_out = denoise_unipc(
            oracle,
            seq,
            video=v0.clone(),
            audio=a0.clone(),
            steps=5,
            video_shift=5.0,
            audio_shift=5.0,
            neg_seq=nseq,
            video_cfg_scale=5.0,
            audio_cfg_scale=5.0,
            video_cfg_trick_frames=2,
            video_cfg_trick_value=2.0,
        )
        self.assertTrue(torch.isfinite(v_out).all())
        self.assertTrue(torch.isfinite(a_out).all())


if __name__ == "__main__":
    unittest.main()
