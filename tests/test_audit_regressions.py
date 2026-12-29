# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only regression tests verifying all Round-1 audit fixes & SandAI real-checkpoint parity."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    config_from_dict,
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels.fitq2_moe_bank import _decode_bank_s8_centered, execute_fitq2_head
from magi2_fitq.kernels.triton_grouped_int8 import route_head_tokens
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    MANIFEST_NAME,
    _parse_heads_from_dict,
    sha256_file,
    verify_manifest,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.key_mapper import canonicalize_core_layer_state_dict, canonicalize_core_shapes
from magi2_fitq.loader.model_loader import (
    Fitq2LinearModule,
    Magi2ModelHandle,
    _attach_fitq2_linear,
    load_magi2_fitq2_checkpoint,
    validate_checkpoint_structure,
)
from magi2_fitq.loader.nvme_streamer import Magi2MoELayerStreamer, _read_file_sequential_evict
from magi2_fitq.model.attention import LocalAttnSpec, _local_range_attention_sdpa
from magi2_fitq.model.audio_vae import (
    EARVAEModel,
    Magi2AudioVAE,
    StableAudioOpenVAE,
    _EARRotaryEmbedding,
    _ear_apply_rope,
    _ear_rotate_half,
)
from magi2_fitq.model.dit import Magi2PreAdapter, Magi2Transformer
from magi2_fitq.model.mhc import GroupedLinear
from magi2_fitq.model.rope import FourierRope
from magi2_fitq.model.sampling import (
    Magi2References,
    Magi2Sequence,
    ensure_preview_figure_tokens,
    extract_preview_figure_special_tokens,
    latent_lengths,
    normalize_preview_prompt,
)
from magi2_fitq.nodes import (
    MAGI2AVDecode,
    MAGI2Conditioning,
    MAGI2EmptyAVLatent,
    MAGI2PreviewFigureTokens,
    MAGI2Sampler,
)
from magi2_fitq.quantizer.calib_flow import Block0CalibrationSample, build_flow_matching_block0_samples
from magi2_fitq.quantizer.gptaq_driver import (
    _replay_student_w13_expert_rows,
    capture_layer_inputs,
    collect_core_linear_stats,
    collect_moe_head_stats,
    compute_causal_w2_expert_hc,
    compute_causal_w2_expert_hc_streamed,
    execute_dense_head_streamed,
    quantize_moe_layer_sequential_gptaq,
    replay_causal_w2_head_activations,
    replay_causal_w2_head_hessian_only,
)
from magi2_fitq.quantizer.head_ldlq import (
    make_head_shared_sign_in,
    rotated_reverse_cholesky_batch,
    select_rot_in,
    shrink_sparse_expert_hessians,
)
from magi2_fitq.quantizer.quantize_magi2 import (
    _capture_mlp_pre_inputs,
    estimate_quantized_plan,
    quantize_magi2_checkpoint,
)
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank


def _mini_preview_config() -> Magi2Config:
    return Magi2Config(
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
        rms_norm_weight_bias=1.0,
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
        sampling=Magi2SamplingConfig(
            vae_stride=(4, 4, 4),
            z_dim=8,
            time_channel_dim=16,
            audio_latent_fps=25.0,
            use_ref_for_uncond=True,
        ),
    )


class TestAuditRegressions(unittest.TestCase):
    def test_preview_hf_mhc_1to1_keys_and_strict_loader(self):
        """P0-1 + zero-centered RMSNorm + FourierRope head_dim//8 bands parity."""
        torch.manual_seed(101)
        cfg = _mini_preview_config()
        ref_model = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
        with torch.no_grad():
            for name, p in ref_model.named_parameters():
                torch.nn.init.normal_(p, mean=0.0, std=0.05)

        # Verify Preview mHC keys live directly under block.layers.{L}.mhc_* (no preview_mhc. prefix!)
        sd = ref_model.state_dict()
        self.assertIn("block.layers.0.mhc_phi_fused_attn", sd)
        self.assertIn("block.layers.1.mhc_norm.weight", sd)
        self.assertFalse(any("preview_mhc." in k for k in sd))
        # Verify Preview rope.bands has shape head_dim // 8 = 2
        self.assertEqual(tuple(sd["pre_adapter.rope.bands"].shape), (cfg.head_dim // 8,))

        # Simulate raw HF Preview names -> canonicalize -> save -> strict load
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).clone()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.clone()

        canon_sd = canonicalize_core_layer_state_dict(raw_hf, "preview")

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "prev_ckpt"
            ckpt.mkdir()
            core_path = ckpt / CORE_SHARD_NAME
            save_file(canon_sd, str(core_path), metadata={"format": FORMAT_VERSION})
            core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}

            heads = [
                _make_valid_synthetic_head_bank("fq3", num_experts=4, d_head=16, d_expert=16, layer_idx=1, head_idx=h, seed=30 + h)[0]
                for h in range(2)
            ]
            m1 = write_moe_layer_shard(ckpt, 1, heads, num_experts=4, d_head=16, d_expert=16)
            write_manifest(ckpt, cfg, core_meta, [m1])

            handle = load_magi2_fitq2_checkpoint(ckpt, load_mode="resident", device="cpu", dtype=torch.float32, strict=True)
            try:
                loaded_sd = handle.model.state_dict()
                for k in sd:
                    self.assertTrue(torch.allclose(loaded_sd[k], sd[k], atol=1e-6), f"Mismatch on {k}")
            finally:
                handle.close()

            # Dropping a Preview mHC key must fail loudly under strict=True
            dropped_sd = {k: v for k, v in canon_sd.items() if k != "block.layers.1.mhc_phi_fused_mlp"}
            save_file(dropped_sd, str(core_path), metadata={"format": FORMAT_VERSION})
            with self.assertRaises(ValueError):
                load_magi2_fitq2_checkpoint(ckpt, load_mode="resident", device="cpu", dtype=torch.float32, strict=True)

    def test_fitq2_linear_attachment_fallback_and_modality_guard(self):
        """P0-3: graceful fallback when FITQLayout isn't registered + num_modality==1 assertion."""
        interop = get_fitq_interop()
        parent = torch.nn.Module()
        parent.lin1 = GroupedLinear(32, 32, num_modality=1, dtype=torch.float32)
        parent.lin3 = GroupedLinear(32, 32, num_modality=3, dtype=torch.float32)

        hw, _, _ = _make_valid_synthetic_head_bank("fq4", num_experts=1, d_head=32, d_expert=16, layer_idx=0, head_idx=0, seed=5)
        conf = {"code": "fq4", "unit": hw.unit_w13, "rot_in": hw.rot_in_w13, "rot_out": 1}

        # Guard: num_modality > 1 must raise ValueError
        with self.assertRaises(ValueError):
            _attach_fitq2_linear(
                parent, "lin3", hw.w13_streams[0], hw.w13_s_row[0], conf, hw.w13_sign_in, None, interop, torch.device("cpu")
            )

        # Fallback when FITQLayout is unavailable -> attaches Fitq2LinearModule cleanly
        with patch("magi2_fitq.loader.model_loader._try_make_fitq_quantized_tensor", return_value=None):
            _attach_fitq2_linear(
                parent, "lin1", hw.w13_streams[0], hw.w13_s_row[0], conf, hw.w13_sign_in, None, interop, torch.device("cpu")
            )
        self.assertIsInstance(parent.lin1, Fitq2LinearModule)
        y = parent.lin1(torch.randn(4, 32, dtype=torch.float32))
        self.assertEqual(tuple(y.shape), (4, 32))
        self.assertTrue(torch.isfinite(y).all())

    def test_ear_vae_rope_half_split_and_safe_pickle(self):
        """P1-2: EAR-VAE RoPE matches SandAI half-split rotate_half & refuses unsafe pickle."""
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        rot = _ear_rotate_half(x)
        # Half-split: x1=[1, 2], x2=[3, 4] -> [-3, -4, 1, 2]
        self.assertTrue(torch.equal(rot, torch.tensor([[-3.0, -4.0, 1.0, 2.0]])))

        # Norm preservation under _ear_apply_rope with genuine duplicated [f, f] freqs from _EARRotaryEmbedding
        torch.manual_seed(0)
        q = torch.randn(1, 2, 8, 32)
        freqs = _EARRotaryEmbedding(32).forward_from_seq_len(8)
        q_rot = _ear_apply_rope(q, freqs)
        self.assertTrue(torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5))

        # Tiny EARVAEModel encode/decode smoke (channels=8, latent_dim=64 -> fast CPU check)
        ear = EARVAEModel(channels=4, latent_dim=64).eval()
        wav = torch.randn(1, 2, 1024)
        z = ear.encode(wav)
        rec = ear.decode(z)
        self.assertEqual(z.shape[1], 64)
        self.assertEqual(rec.shape[:2], (1, 2))
        self.assertTrue(torch.isfinite(rec).all())

        # P1-05: EAR-VAE requires valid 64-ch finite positive-std stats_path (never silently optional!)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.ckpt"
            bad.write_bytes(b"not a valid weights_only tensor pickle")
            with self.assertRaises(ValueError):
                Magi2AudioVAE.from_checkpoint(bad, vae_type="ear_vae")
            with self.assertRaises(FileNotFoundError):
                Magi2AudioVAE.from_checkpoint(bad, vae_type="ear_vae", stats_path=Path(tmp) / "missing.safetensors")

            # Invalid non-positive std rejected
            bad_stats = Path(tmp) / "bad_stats.safetensors"
            save_file({"mean": torch.zeros(64), "std": torch.zeros(64)}, str(bad_stats))
            with self.assertRaises(ValueError):
                Magi2AudioVAE("ear_vae", ear, mean=torch.zeros(64), std=torch.zeros(64))

            # With valid stats file, unsafe pickle is still refused by default
            good_stats = Path(tmp) / "stats.safetensors"
            save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, str(good_stats))
            with self.assertRaises(RuntimeError):
                Magi2AudioVAE.from_checkpoint(bad, vae_type="ear_vae", stats_path=good_stats)

    def test_config_from_dict_refiner_boolean_sinks_and_exact_audio_fps(self):
        """P1-6 + Refiner intermediate_size 10920 + exact 44100/1024 FPS."""
        self.assertEqual(magi2_refiner_config().intermediate_size, 10920)
        self.assertAlmostEqual(magi2_flagship_config().sampling.audio_latent_fps, 44100.0 / 1024.0, places=9)

        # Standalone refiner config without wrapper key
        ref_cfg = config_from_dict({
            "num_layers": 30,
            "hidden_size": 4096,
            "head_dim": 128,
            "num_query_groups": 8,
            "mm_layers": [0, 1, 28, 29],
        })
        self.assertEqual(ref_cfg.variant, "refiner")
        self.assertEqual(ref_cfg.intermediate_size, 10920)
        self.assertFalse(ref_cfg.mhc.enabled)
        self.assertFalse(ref_cfg.moe.enabled)
        self.assertEqual(ref_cfg.rms_norm_weight_bias, 1.0)

        # Preview config with boolean attn_sinks
        prev_cfg = config_from_dict({
            "hidden_size": 3072,
            "head_dim": 128,
            "num_query_groups": 24,
            "attn_sinks": False,
            "mhc_config": {"enable": True, "num_stream": 4},
            "moe_config": {"moe_layers": [2, 3]},
        })
        self.assertEqual(prev_cfg.variant, "preview")
        self.assertFalse(prev_cfg.use_attn_sinks)

    def test_references_audio_parents_and_rope_bands(self):
        """P1-1 + P1-7: audio_parents defaulting/validation + head_dim//8 bands."""
        cfg_f = magi2_flagship_config()
        cfg_p = _mini_preview_config()
        # Default audio_parents to [-1] when omitted
        refs = Magi2References(audios=[torch.randn(3, 64)])
        seq = Magi2Sequence(cfg_f, grid=(1, 2, 2), fps=25.0, audio_len=2, text=torch.randn(5, 5120), refs=refs)
        self.assertEqual(seq.coords.shape[0], seq.valid)

        # Out-of-range audio parent raises ValueError
        bad_refs = Magi2References(audios=[torch.randn(3, 64)], audio_parents=[2])
        with self.assertRaises(ValueError):
            Magi2Sequence(cfg_f, grid=(1, 2, 2), fps=25.0, audio_len=2, text=torch.randn(5, 5120), refs=bad_refs)

        # FourierRope via real Magi2PreAdapter across all 3 official configs (P0-1 regression!):
        # Flagship: 6144 // 64 = 96 -> 96 // 8 = 12 bands -> 4 * 12 * 2 = 96ch
        # Preview:  3072 // 24 = 128 -> 128 // 8 = 16 bands -> 3 * 16 * 2 = 96ch
        # Refiner:  4096 // 32 = 128 -> 128 // 8 = 16 bands -> 3 * 16 * 2 = 96ch
        with torch.device("meta"):
            pre_f = Magi2PreAdapter(cfg_f)
            pre_p = Magi2PreAdapter(magi2_preview_config())
            pre_r = Magi2PreAdapter(magi2_refiner_config())
        self.assertEqual(tuple(pre_f.rope.bands.shape), (12,))
        self.assertEqual(tuple(pre_p.rope.bands.shape), (16,))
        self.assertEqual(tuple(pre_r.rope.bands.shape), (16,))

        rope_f = FourierRope(cfg_f.hidden_size // cfg_f.num_heads_q, multimodal=True)
        self.assertEqual(rope_f(seq.coords).shape, (seq.valid, 96))

        # Preview 3-axis coords parity (P1-1): integer video frames [0, 1, 2], NOT stretched by SequenceClock
        seq_p = Magi2Sequence(cfg_p, grid=(3, 2, 2), fps=12.5, audio_len=16, text=torch.randn(4, 16))
        video_t_coords = seq_p.coords[: 3 * 2 * 2, 0].view(3, 4)[:, 0]
        self.assertTrue(torch.equal(video_t_coords, torch.tensor([0.0, 1.0, 2.0])))
        # Preview audio ref_t == (16 - 1) // 8 + 1 == 2
        audio_ref_t = seq_p.coords[3 * 2 * 2, 6].item()
        self.assertEqual(audio_ref_t, 2.0)
        rope3 = FourierRope(128, multimodal=False)
        self.assertEqual(rope3(seq_p.coords).shape, (seq_p.valid, 96))

    def test_shrinkage_head_token_count_and_rotated_cholesky_original_dead_basis(self):
        """P1-3: exact S normalization (not top_k*S) + original-basis dead mask parity with comfyui-fitq."""
        torch.manual_seed(7)
        k = 32
        s_tokens = 20
        x = torch.randn(s_tokens, k, dtype=torch.float64)
        h_head = x.t() @ x
        h_exp = torch.zeros((4, k, k), dtype=torch.float64)
        counts = torch.tensor([15, 15, 10, 0], dtype=torch.int64)  # sum=40 (top_k=2 * 20)

        h_eff = shrink_sparse_expert_hessians(h_exp, counts, h_head, head_token_count=float(s_tokens), min_tokens=64.0)
        # Dead expert 3 must equal h_head / s_tokens (NOT h_head / 40!)
        self.assertTrue(torch.allclose(h_eff[3], h_head / float(s_tokens), atol=1e-12))

        # Original-basis dead channels: zero out channels 3 and 17 before rotation
        h_dead = (x.t() @ x).clone()
        h_dead[3, :] = 0.0
        h_dead[:, 3] = 0.0
        h_dead[17, :] = 0.0
        h_dead[:, 17] = 0.0

        interop = get_fitq_interop()
        sign_in = make_head_shared_sign_in(2, 0, "w13", k, 32, interop)
        u_ref, dead_ref = interop.ldlq.reverse_cholesky(
            h_dead, damp=0.01, device="cpu", rot_in=32, sign_in=sign_in.view(torch.uint8)
        )
        batch_res = rotated_reverse_cholesky_batch(
            h_dead.unsqueeze(0), rot_in=32, sign_in=sign_in, damp=0.01, interop=interop, device="cpu"
        )
        u_got, dead_got = batch_res[0]
        self.assertTrue(torch.equal(dead_got, dead_ref))
        self.assertTrue(bool(dead_got[3]) and bool(dead_got[17]))
        self.assertTrue(torch.allclose(u_got, u_ref, atol=1e-10))

        with self.assertRaises(ValueError):
            select_rot_in(32, 0)
        with self.assertRaises(ValueError):
            select_rot_in(32, 8192)

    def test_gptaq_w2_and_core_stats_and_checkpoint_e2e_calib(self):
        """P1-3: W_down H_w2/C_w2 collection, core linear H/C, and quantize_magi2_checkpoint GPTAQ path."""
        torch.manual_seed(33)
        cfg = _mini_preview_config()
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        with torch.no_grad():
            for p in model.parameters():
                torch.nn.init.normal_(p, std=0.04)

        samples = build_flow_matching_block0_samples(
            model,
            video_z0_list=[torch.randn(8, 2, 2, 2)],
            audio_z0_list=[torch.randn(3, 8)],
            text_feat_list=[torch.randn(4, 16)],
            sigmas=(0.2, 0.8),
            device="cpu",
        )

        # Core linear stats on layer 1 (MoE layer has single-modality attention + split/merge/shared)
        core_stats, y_fp = collect_core_linear_stats(
            model.block.layers[1], samples, samples, {"attention.linear_qkv", "mlp.split_linear"}, device="cpu"
        )
        self.assertEqual(len(y_fp), 2)
        self.assertGreater(core_stats["attention.linear_qkv"].n_tokens, 0)
        h_qkv, c_qkv = core_stats["attention.linear_qkv"].normalized()
        self.assertEqual(tuple(h_qkv.shape), (32, 32))
        self.assertTrue(torch.allclose(c_qkv, torch.zeros_like(c_qkv), atol=1e-12))

        # MoE w13 + w2 stats collection
        head_stats, _ = collect_moe_head_stats(model.block.layers[1], samples, samples, collect_w2=True, device="cpu")
        self.assertEqual(len(head_stats), 2)
        self.assertGreater(head_stats[0].head_tokens, 0)
        self.assertIsNotNone(head_stats[0].h_w2)
        self.assertIsNotNone(head_stats[0].c_w2)
        self.assertIsNotNone(head_stats[0].h_head_w2)
        self.assertGreater(float(head_stats[0].h_head_w2.diagonal().sum().item()), 0.0)

        # Verify quantize_moe_layer_sequential_gptaq forwards h_w2 & c_w2
        saw_w2 = []

        def _mock_quant(w13, w2, **kw):
            saw_w2.append(kw["h_w2"] is not None and kw["c_w2"] is not None)
            hw, _, _ = _make_valid_synthetic_head_bank(
                kw["code_w13"], num_experts=4, d_head=16, d_expert=16, layer_idx=kw["layer_idx"], head_idx=kw["head_idx"], seed=9 + kw["head_idx"]
            )
            return hw, {"mean_sqnr_w13_db": 22.0, "mean_sqnr_w2_db": 22.0}

        quantize_moe_layer_sequential_gptaq(
            model.block.layers[1], samples, samples, collect_w2=True, device="cpu", quant_head_fn=_mock_quant
        )
        self.assertEqual(saw_w2, [True, True])

    def test_quantize_magi2_checkpoint_rtn_and_gptaq_e2e_cpu(self):
        """End-to-end streaming HF Preview directory -> FITQ2 checkpoint (both RTN head-slice and GPTAQ)."""
        from types import SimpleNamespace
        import numpy as np

        torch.manual_seed(55)
        cfg = _mini_preview_config()
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        with torch.no_grad():
            for p in src_model.parameters():
                torch.nn.init.normal_(p, std=0.03)

        # Build an authentic Preview HF source directory (with transposed W_gate/W_up/W_down + Preview names)
        sd = src_model.state_dict()
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)  # [H*E, I, D]
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        interop = get_fitq_interop()

        def _fast_cpu_quantize_matrix(weight, code, **kw):
            spec = interop.spec._spec(code)
            n, k = int(weight.shape[0]), int(weight.shape[1])
            rot_in = int(kw.get("rot_in", 1))
            rot_out = int(kw.get("rot_out", 1))
            sign_in = kw.get("sign_in")
            if sign_in is None and rot_in > 1:
                sign_in = make_head_shared_sign_in(0, 0, f"mock-{n}-{k}", k, rot_in, interop).view(torch.uint8)
            # Non-zero valid FITQ 2.0 stream words seeded from weight stats + real per-row RMS scales.
            seed_val = int(abs(float(weight.float().sum().item())) * 1000.0) & 0x7FFFFFFF
            rng = np.random.default_rng(seed_val + n * 31 + k)
            raw_u32 = rng.integers(1, 2**31 - 1, size=(n // 16, (k // 16) * spec.W), dtype=np.uint32)
            streams = torch.from_numpy(raw_u32.view(np.int32))
            s_row = weight.float().pow(2).mean(dim=1).sqrt().clamp_min(1e-3).to(torch.float32)
            return SimpleNamespace(
                streams=streams,
                s_row=s_row,
                code=code,
                unit=float(spec.default_unit),
                rot_in=rot_in,
                rot_out=rot_out,
                sign_in=sign_in,
                sign_out=None,
                sqnr_db=24.0,
            )

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "hf_preview_src"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            shard_name = "model-00001-of-00001.safetensors"
            save_file(raw_hf, str(src_dir / shard_name))
            (src_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in raw_hf}}), encoding="utf-8"
            )

            calib_pt = Path(tmp) / "calib.pt"
            torch.save(
                {
                    "video_z0": [torch.randn(8, 2, 2, 2)],
                    "audio_z0": [torch.randn(3, 8)],
                    "text_feat": [torch.randn(4, 16)],
                    "fps": 12.5,
                },
                str(calib_pt),
            )

            with patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                # P1-10: explicit compute_device="cpu" must fail BEFORE creating output dir!
                out_cpu_fail = Path(tmp) / "must_not_exist"
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, out_cpu_fail, compute_device="cpu", interop=interop)
                self.assertFalse(out_cpu_fail.exists())

                # 1) RTN head-sliced path
                out_rtn = Path(tmp) / "out_rtn"
                res_rtn = quantize_magi2_checkpoint(
                    src_dir,
                    out_rtn,
                    preset_name="balanced",
                    compute_device="cpu",
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
                self.assertFalse(res_rtn["dry_run"])
                self.assertEqual(res_rtn["stats"]["mode"], "rtn")
                self.assertEqual(res_rtn["stats"]["moe_layers"], 1)
                self.assertTrue(verify_manifest(out_rtn, verify_hashes=True)["ok"])

                # 2) Sequential Flow-Matching GPTAQ path via calib_samples_path (with causal full W2!)
                out_gptaq = Path(tmp) / "out_gptaq"
                res_gptaq = quantize_magi2_checkpoint(
                    src_dir,
                    out_gptaq,
                    preset_name="balanced",
                    compute_device="cpu",
                    calib_samples_path=calib_pt,
                    gptaq_w2="full",
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
                self.assertEqual(res_gptaq["stats"]["mode"], "gptaq")
                self.assertGreater(res_gptaq["stats"]["core_fitq2_linears"], 0)
                self.assertTrue(verify_manifest(out_gptaq, verify_hashes=True)["ok"])

                # Load GPTAQ checkpoint strictly in nvme_streaming mode & run forward
                handle = load_magi2_fitq2_checkpoint(
                    out_gptaq, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, strict=True, interop=interop
                )
                try:
                    seq = Magi2Sequence(cfg, grid=(2, 2, 2), fps=12.5, audio_len=3, text=torch.randn(4, 16), device="cpu")
                    v_out, a_out = seq.forward(
                        handle.model, torch.randn(8, 2, 2, 2), torch.tensor([0.5, 0.5]), torch.randn(3, 8), 0.5
                    )
                    self.assertTrue(torch.isfinite(v_out).all())
                    self.assertTrue(torch.isfinite(a_out).all())
                finally:
                    handle.close()

    def test_nvme_streamer_close_exception_abort_and_finalizer(self):
        """P1-5 + P2: closed guard, exception prefetch drain, stop_event abort, weakref finalizer."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            for l_idx in (1, 2):
                heads = [
                    _make_valid_synthetic_head_bank("fq3", num_experts=2, d_head=16, d_expert=16, layer_idx=l_idx, head_idx=0, seed=l_idx)[0]
                ]
                write_moe_layer_shard(ckpt, l_idx, heads, num_experts=2, d_head=16, d_expert=16)

            # stop_event abort on _read_file_sequential_evict
            ev = threading.Event()
            ev.set()
            with self.assertRaises(InterruptedError):
                _read_file_sequential_evict(ckpt / "moe_layer_01.safetensors", stop_event=ev)

            streamer = Magi2MoELayerStreamer(ckpt, (1, 2), num_heads=1, mode="nvme_streaming", prefetch_next=True)
            # Exception inside acquire_layer drains prefetch cleanly
            with self.assertRaises(RuntimeError):
                with streamer.acquire_layer(1):
                    raise RuntimeError("simulated abort")
            self.assertEqual(streamer.stats["layers_released"], 1)
            # Still usable after exception
            with streamer.acquire_layer(2) as bank:
                self.assertEqual(len(bank.heads), 1)
            streamer.close()
            # Closed guard
            with self.assertRaises(RuntimeError):
                with streamer.acquire_layer(1):
                    pass

            # weakref.finalize closes streamer when Magi2ModelHandle is GC'd
            s2 = Magi2MoELayerStreamer(ckpt, (1, 2), num_heads=1, mode="nvme_streaming", prefetch_next=True)
            cfg = _mini_preview_config()
            m = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
            handle = Magi2ModelHandle(model=m, config=cfg, streamer=s2, checkpoint_dir=ckpt, load_mode="nvme_streaming")
            del handle
            gc.collect()
            self.assertTrue(s2._closed)

    def test_format_path_traversal_duplicate_layer_and_corrupt_shapes(self):
        """P2: path traversal guard, duplicate layer_idx rejection, total_bytes check, 3D bank shape check."""
        cfg = _mini_preview_config()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            core_path = ckpt / CORE_SHARD_NAME
            save_file({"a": torch.zeros(2)}, str(core_path))
            core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}
            heads = [
                _make_valid_synthetic_head_bank("fq3", num_experts=4, d_head=16, d_expert=16, layer_idx=1, head_idx=h, seed=h)[0]
                for h in range(2)
            ]
            m1 = write_moe_layer_shard(ckpt, 1, heads, num_experts=4, d_head=16, d_expert=16)
            man_path = write_manifest(ckpt, cfg, core_meta, [m1])
            self.assertTrue(verify_manifest(ckpt, verify_hashes=True)["ok"])

            # 1. Path traversal rejected
            doc = json.loads(man_path.read_text(encoding="utf-8"))
            doc_trav = json.loads(json.dumps(doc))
            doc_trav["core_shard"]["file"] = "../escape.safetensors"
            man_path.write_text(json.dumps(doc_trav), encoding="utf-8")
            rep = verify_manifest(ckpt, verify_hashes=False)
            self.assertFalse(rep["ok"])

            # 2. Duplicate layer_idx rejected
            doc_dup = json.loads(json.dumps(doc))
            doc_dup["moe_shards"].append(dict(m1))
            man_path.write_text(json.dumps(doc_dup), encoding="utf-8")
            rep_dup = verify_manifest(ckpt, verify_hashes=False)
            self.assertFalse(rep_dup["ok"])

            # 3. Tampered total_bytes rejected
            doc_tot = json.loads(json.dumps(doc))
            doc_tot["total_bytes"] = 999999999
            man_path.write_text(json.dumps(doc_tot), encoding="utf-8")
            rep_tot = verify_manifest(ckpt, verify_hashes=False)
            self.assertFalse(rep_tot["ok"])

        # Corrupt 3D bank shapes rejected by _parse_heads_from_dict
        bad_conf = torch.tensor(
            list(
                json.dumps({
                    "format": "fitq2",
                    "kind": "mhl_moe_bank",
                    "code": "fq3",
                    "unit": 0.25,
                    "rot_in": 16,
                    "num_experts": 4,
                    "out_features": 32,
                    "in_features": 16,
                }).encode("utf-8")
            ),
            dtype=torch.uint8,
        )
        with self.assertRaises(ValueError):
            _parse_heads_from_dict(
                {
                    "block.layers.1.mlp.heads.0.w13.comfy_quant": bad_conf,
                    "block.layers.1.mlp.heads.0.w2.comfy_quant": bad_conf,
                    "block.layers.1.mlp.heads.0.w13.streams": torch.zeros(2, 2, 3, dtype=torch.int32),  # wrong E=2 != 4
                    "block.layers.1.mlp.heads.0.w13.s_row": torch.ones(4, 32),
                    "block.layers.1.mlp.heads.0.w2.streams": torch.zeros(4, 1, 3, dtype=torch.int32),
                    "block.layers.1.mlp.heads.0.w2.s_row": torch.ones(4, 16),
                },
                layer_idx=1,
                num_heads=1,
            )

    def test_route_softmax_unnormalized_and_mono_ref_audio_node(self):
        """P2: softmax / route_norm=False routing + mono ref_audio expansion in MAGI2Conditioning."""
        torch.manual_seed(0)
        x = torch.randn(4, 16)
        rw = torch.randn(6, 16)
        g, p, off = route_head_tokens(x, rw, None, top_k=2, route_scale=1.0, score_func="softmax", route_norm=False)
        self.assertEqual(int(off[-1].item()), 8)
        # Unnormalized softmax top-2 sum per token should be strictly <= 1.0
        per_tok = torch.zeros(4)
        per_tok.index_add_(0, g.long(), p)
        self.assertTrue((per_tok <= 1.0 + 1e-5).all())

        class _FakeClip:
            def tokenize(self, prompt):
                return prompt

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.randn(1, 3, 16)]]

        seen_shapes = []

        class _FakeAudioVAE:
            sample_rate = 44100

            def encode(self, wav):
                seen_shapes.append(tuple(wav.shape))
                return torch.zeros(2, 64)

        (cond,) = MAGI2Conditioning().encode(
            _FakeClip(),
            "hello",
            audio_vae=_FakeAudioVAE(),
            ref_audio={"waveform": torch.randn(1, 1, 1024), "sample_rate": 44100},
        )
        self.assertEqual(seen_shapes, [(2, 1024)])
        self.assertEqual(len(cond["refs"].audios), 1)
        self.assertEqual(cond["refs"].audio_parents, [-1])

        # Sample-rate mismatch triggers resampling to target audio_vae.sample_rate
        seen_shapes.clear()
        MAGI2Conditioning().encode(
            _FakeClip(),
            "hello",
            audio_vae=_FakeAudioVAE(),
            ref_audio={"waveform": torch.randn(1, 2, 1000), "sample_rate": 22050},
        )
        self.assertEqual(seen_shapes, [(2, 2000)])

        # Missing VAE when first_frame / ref_audio supplied raises ValueError (P2-5)
        with self.assertRaises(ValueError):
            MAGI2Conditioning().encode(_FakeClip(), "hello", first_frame=torch.zeros(1, 16, 16, 3))
        with self.assertRaises(ValueError):
            MAGI2Conditioning().encode(
                _FakeClip(), "hello", ref_audio={"waveform": torch.zeros(1, 2, 100), "sample_rate": 44100}
            )

    def test_round2_chunked_moe_bank_exact_and_causal_gptaq_and_format_word_width(self):
        """Round-2 P0-2, P1-2, P2-1, P2-4, P2-6 regression checks."""
        # P1-2: token-chunked execute_fitq2_head matches single-pass bit-for-bit
        torch.manual_seed(77)
        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq3", num_experts=4, d_head=32, d_expert=32, layer_idx=2, head_idx=0, seed=11
        )
        x_h = torch.randn(19, 32, dtype=torch.float32)
        rw = torch.randn(4, 32, dtype=torch.float32) * 0.2
        eb = torch.randn(4, dtype=torch.float32) * 0.05
        y_full = execute_fitq2_head(x_h, hw, rw, eb, top_k=2, route_scale=2.0, max_activation_bytes=1 << 30)
        # Force tiny chunk (2 tokens per chunk -> 10 chunks)
        y_chunked = execute_fitq2_head(x_h, hw, rw, eb, top_k=2, route_scale=2.0, max_activation_bytes=2 * 2 * 64 * 4)
        self.assertTrue(torch.allclose(y_full, y_chunked, atol=1e-6))

        # P2-1: _parse_heads_from_dict rejects wrong stream word width (st.shape[2] != (K//16)*spec.W)
        bad_conf = torch.tensor(
            list(
                json.dumps({
                    "format": "fitq2",
                    "kind": "mhl_moe_bank",
                    "code": "fq3",
                    "unit": 0.25,
                    "rot_in": 16,
                    "num_experts": 4,
                    "out_features": 32,
                    "in_features": 16,
                }).encode("utf-8")
            ),
            dtype=torch.uint8,
        )
        with self.assertRaises(ValueError):
            _parse_heads_from_dict(
                {
                    "block.layers.1.mlp.heads.0.w13.comfy_quant": bad_conf,
                    "block.layers.1.mlp.heads.0.w2.comfy_quant": bad_conf,
                    "block.layers.1.mlp.heads.0.w13.streams": torch.zeros(4, 2, 99, dtype=torch.int32),  # wrong W
                    "block.layers.1.mlp.heads.0.w13.s_row": torch.ones(4, 32),
                    "block.layers.1.mlp.heads.0.w2.streams": torch.zeros(4, 1, 99, dtype=torch.int32),
                    "block.layers.1.mlp.heads.0.w2.s_row": torch.ones(4, 16),
                },
                layer_idx=1,
                num_heads=1,
            )

        # P2-4: StableAudioOpenVAE forwards use_nearest_upsample cleanly
        sao = StableAudioOpenVAE(channels=4, latent_dim=16, c_mults=(1, 2), strides=(2, 2), use_nearest_upsample=True)
        out = sao.decode(torch.randn(1, 16, 4))
        self.assertEqual(out.shape[:2], (1, 2))
        self.assertTrue(torch.isfinite(out).all())

        # P2-6: inspect_magi2_headers rejects extra layer indices >= num_layers
        from scripts.inspect_magi2_headers import inspect_index

        with tempfile.TemporaryDirectory() as tmp:
            idx_p = Path(tmp) / "idx.json"
            idx_p.write_text(
                json.dumps({
                    "weight_map": {
                        "block.layers.0.mlp.up_gate_proj.weight": "s.safetensors",
                        "block.layers.99.mlp.up_gate_proj.weight": "s.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            rep = inspect_index(idx_p)
            self.assertFalse(rep["schema_ok"])
            self.assertTrue(any("unexpected layer indices" in m for m in rep["mismatches"]))

    def test_astra_p1_causal_w2_refiner_preview_ref_tokens_and_security(self):
        """Regression suite covering Astra's P1-02..P1-10 & P2-05..P2-07 fixes."""
        # 1) P1-06: Causal W2 GPTAQ — identical xf == xq encountering perturbed quantized W13 MUST yield nonzero C_w2!
        torch.manual_seed(42)
        hw, w13_orig, _ = _make_valid_synthetic_head_bank(
            "fq3", num_experts=4, d_head=32, d_expert=32, layer_idx=2, head_idx=0, seed=19
        )
        # Perturb teacher w13 relative to quantized bank -> simulates W13 quantization error
        w13_fp_perturbed = w13_orig + 0.25 * torch.randn_like(w13_orig)
        x_same = torch.randn(16, 32, dtype=torch.float32)
        rw = torch.randn(4, 32, dtype=torch.float32)
        gather_ids, _, offsets = route_head_tokens(x_same, rw, None, top_k=2, route_scale=2.0)
        routed = [(x_same, x_same, gather_ids, offsets)]
        act_pairs, h_head_w2 = replay_causal_w2_head_activations(
            routed,
            w13_fp=w13_fp_perturbed,
            w13_code=hw.code_w13,
            w13_unit=hw.unit_w13,
            w13_rot_in=hw.rot_in_w13,
            w13_streams=hw.w13_streams,
            w13_s_row=hw.w13_s_row,
            w13_sign_in=hw.w13_sign_in,
            device="cpu",
        )
        total_r = float(offsets[-1].item())
        h_head_norm = h_head_w2 / total_r
        nonzero_c = False
        for e in range(4):
            if int(offsets[e + 1] - offsets[e]) > 0:
                he, ce = compute_causal_w2_expert_hc(act_pairs, e, h_head_norm, min_tokens_shrink=16.0)
                self.assertEqual(tuple(he.shape), (32, 32))
                if float(ce.abs().max().item()) > 1e-4:
                    nonzero_c = True
        self.assertTrue(nonzero_c, "Causal W2 cross-error C_w2 must be nonzero when quantized W13 differs from FP W13")

        # 2) P1-02: Refiner config preserves local_attn_layers, post_norm_layers, time_channel_dim==0, and builds local mask
        ref_cfg = config_from_dict({
            "num_layers": 2,
            "hidden_size": 32,
            "head_dim": 16,
            "num_query_groups": 1,
            "mm_layers": [0, 1],
            "local_attn_layers": [0, 1],
            "post_norm_layers": [1],
            "frame_receptive_field": 3,
        })
        self.assertEqual(ref_cfg.sampling.time_channel_dim, 0)
        self.assertEqual(ref_cfg.local_attn_layers, (0, 1))
        self.assertEqual(ref_cfg.post_norm_layers, (1,))
        ref_model = Magi2Transformer(ref_cfg, allocate_dense_experts=False, dtype=torch.float32)
        self.assertIn("block.layers.1.attn_post_norm.weight", ref_model.state_dict())
        self.assertIn("block.layers.1.mlp_post_norm.weight", ref_model.state_dict())
        # Verify O(1)-memory LocalAttnSpec uses exact SandAI `calc_local_qk_range` radius (`rf=2`, window `2*rf+1=5`)
        ref_cfg_rf2 = config_from_dict({
            "num_layers": 2,
            "hidden_size": 32,
            "head_dim": 16,
            "num_query_groups": 1,
            "mm_layers": [0, 1],
            "local_attn_layers": [0, 1],
            "post_norm_layers": [1],
            "frame_receptive_field": 2,
        })
        ref_model2 = Magi2Transformer(ref_cfg_rf2, allocate_dense_experts=False, dtype=torch.float32)
        seq_r = Magi2Sequence(ref_cfg_rf2, grid=(6, 1, 1), fps=25.0, audio_len=2, text=torch.randn(2, ref_cfg_rf2.text_in_channels))
        spec_r = ref_model2.build_local_attn_spec(seq_r.coords, seq_r.modality, seq_r.valid)
        assert spec_r is not None
        self.assertEqual(spec_r.mode, "frame_window")
        self.assertEqual(spec_r.num_video_tokens, 6)
        self.assertEqual(spec_r.num_frames, 6)
        self.assertEqual(spec_r.frame_receptive_field, 2)
        self.assertEqual(spec_r.grid_thw, (6, 1, 1))
        self.assertEqual(spec_r.valid_tokens, seq_r.valid)
        # And time_features is empty width-0 so prepare_block0_inputs does NOT overwrite hidden channels
        x_step, t_feat = seq_r.build_step_inputs(
            torch.randn(ref_cfg_rf2.video_in_channels, 6, 1, 1), torch.ones(6), torch.randn(2, ref_cfg_rf2.audio_in_channels), 0.5
        )
        self.assertEqual(t_feat.shape[-1], 0)

        # 3) P1-03: Preview reference-image special text token routed as TEXT at (t_off, -1, -1)
        prev_cfg = _mini_preview_config()
        ref_img = torch.randn(prev_cfg.video_in_channels, 1, 2, 2)
        sp_tok = torch.randn(1, prev_cfg.text_in_channels)
        refs_prev = Magi2References(images=[ref_img], image_special_tokens=[sp_tok])
        seq_prev = Magi2Sequence(prev_cfg, grid=(2, 2, 2), fps=12.5, audio_len=2, text=torch.randn(3, prev_cfg.text_in_channels), refs=refs_prev)
        sp_idx = seq_prev.v_tokens + seq_prev.a_tokens + seq_prev.t_tokens
        self.assertEqual(int(seq_prev.modality[sp_idx].item()), 2)  # TEXT
        self.assertEqual(tuple(seq_prev.coords[sp_idx, :3].tolist()), (4.0, -1.0, -1.0))
        self.assertEqual(seq_prev.text.shape[0], 4)  # 3 prompt tokens + 1 special ref-image token

        # 4) P1-04: Official SandAI Preview 25.0 Hz audio latent rate + 441/512 sinc resample + Wan2.2 stride-4 video sync
        prev_full = magi2_preview_config()
        self.assertAlmostEqual(prev_full.sampling.audio_latent_fps, 25.0, places=6)
        v_len_5s, a_len_5s = latent_lengths(5.0, 12.5, prev_full)
        self.assertEqual(v_len_5s, 16)
        self.assertEqual(a_len_5s, 125)
        decoded_sec = (a_len_5s * 2048.0 / 44100.0) * (441.0 / 512.0)
        self.assertAlmostEqual(decoded_sec, 5.0, delta=0.05)

        # 5) P1-08 & P1-09: Manifest rejects non-canonical filename; core loader rejects corrupt FITQ2 streams/unit
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bad_man"
            ckpt.mkdir()
            alt_core = ckpt / "alt_core.safetensors"
            save_file({"a": torch.zeros(2)}, str(alt_core))
            cm = {"file": "alt_core.safetensors", "bytes": alt_core.stat().st_size, "sha256": sha256_file(alt_core)}
            write_manifest(ckpt, ref_cfg, cm, [])
            rep_bad_name = verify_manifest(ckpt, verify_hashes=True)
            self.assertFalse(rep_bad_name["ok"])
            self.assertTrue(any("non-canonical filename" in e for e in rep_bad_name["errors"]))

        # P1-09: _attach_fitq2_linear rejects protected key, bad unit, missing sign_in, wrong stream shape
        interop = get_fitq_interop()
        parent = torch.nn.Module()
        parent.lin = GroupedLinear(32, 32, num_modality=1, dtype=torch.float32)
        hw1, _, _ = _make_valid_synthetic_head_bank("fq4", num_experts=1, d_head=32, d_expert=16, layer_idx=0, head_idx=0, seed=3)
        with self.assertRaises(ValueError):  # non-positive unit
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0], {"code": "fq4", "unit": 0.0, "rot_in": 32, "rot_out": 1}, hw1.w13_sign_in, None, interop, torch.device("cpu"))
        with self.assertRaises(ValueError):  # missing sign_in when rot_in > 1
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1}, None, None, interop, torch.device("cpu"))
        with self.assertRaises(ValueError):  # wrong streams shape
            _attach_fitq2_linear(parent, "lin", torch.zeros(1, 1, dtype=torch.int32), hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1}, hw1.w13_sign_in, None, interop, torch.device("cpu"))

        # 6) P2-05 & P2-06: HF index path traversal and missing expert bank preflight rejection
        with tempfile.TemporaryDirectory() as tmp:
            bad_src = Path(tmp) / "bad_hf"
            bad_src.mkdir()
            (bad_src / "config.json").write_text(json.dumps(prev_cfg.to_dict()), encoding="utf-8")
            (bad_src / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"pre_adapter.video_embedder.weight": "../escape.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                quantize_magi2_checkpoint(bad_src, Path(tmp) / "out", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

        # 7) P2-07: MAGI2Sampler rejects CFG > 1.0 without negative conditioning & honors use_model_defaults
        m_prev = Magi2Transformer(prev_cfg, allocate_dense_experts=True, dtype=torch.float32)
        h_prev = Magi2ModelHandle(model=m_prev, config=prev_cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        (lat_def,) = MAGI2EmptyAVLatent().create_latent(h_prev, width=32, height=32, seconds=0.5, fps=25.0, seed=1, use_model_defaults=True)
        self.assertEqual(lat_def["fps"], prev_cfg.sampling.default_fps)
        pos = {"text": torch.randn(2, prev_cfg.text_in_channels), "first_frame": None, "refs": None}
        with self.assertRaises(ValueError):
            MAGI2Sampler().sample(
                h_prev, pos, lat_def, steps=1, video_shift=7.0, audio_shift=7.0, video_cfg=5.0, audio_cfg=1.0,
                negative=None, use_model_defaults=False,
            )

    def test_astra_round2_p0_publication_safety_and_rollback(self):
        """R2-P0-01: reject overlapping src/dst, non-checkpoint dirs, missing overwrite, and verify BaseException rollback."""
        from types import SimpleNamespace
        import os

        cfg = _mini_preview_config()
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        sd = src_model.state_dict()
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        interop = get_fitq_interop()

        def _mock_enc(weight, code, **kw):
            spec = interop.spec._spec(code)
            n, k = int(weight.shape[0]), int(weight.shape[1])
            rot_in = int(kw.get("rot_in", 1))
            sign_in = kw.get("sign_in")
            if sign_in is None and rot_in > 1:
                sign_in = make_head_shared_sign_in(0, 0, f"r2-{n}-{k}", k, rot_in, interop).view(torch.uint8)
            return SimpleNamespace(
                streams=torch.ones((n // 16, (k // 16) * spec.W), dtype=torch.int32),
                s_row=torch.full((n,), 0.1, dtype=torch.float32),
                code=code,
                unit=float(spec.default_unit),
                rot_in=rot_in,
                rot_out=int(kw.get("rot_out", 1)),
                sign_in=sign_in,
                sign_out=None,
                sqnr_db=25.0,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_ckpt"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src_dir / "model.safetensors"))

            with patch.object(interop.encoder, "quantize_matrix", side_effect=_mock_enc):
                # 1. Overlapping destinations: src == dst, ancestor of src, descendant of src
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, src_dir, compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, root, compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, src_dir / "nested", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertTrue((src_dir / "model.safetensors").is_file())

                # 2. Existing non-checkpoint directory rejected EVEN WITH overwrite=True
                unrelated = root / "user_files"
                unrelated.mkdir()
                sentinel = unrelated / "important.txt"
                sentinel.write_text("keep me", encoding="utf-8")
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, unrelated, compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")

                # 3. Initial publication succeeds; re-publishing WITHOUT overwrite raises FileExistsError
                out_dir = root / "out_ckpt"
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
                v1_preset = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))["quant_summary"]["preset"]
                self.assertEqual(v1_preset, "balanced")
                with self.assertRaises(FileExistsError):
                    quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=False, interop=interop)

                # 3b. R3-P0-01: Unmanaged file inside an existing MAGI2-FITQ directory is REFUSED even with overwrite=True!
                unmanaged_file = out_dir / "user_notes.txt"
                unmanaged_file.write_text("do not delete", encoding="utf-8")
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertEqual(unmanaged_file.read_text(encoding="utf-8"), "do not delete")
                unmanaged_file.unlink()

                # 3c. R3-P0-01: Late destination population mid-quantization with overwrite=False NEVER deletes new files!
                late_dir = root / "late_populated"
                late_file = late_dir / "created_mid_run.txt"
                late_injected = {"done": False}

                def _enc_populating_late_dst(weight, code, **kw):
                    if not late_injected["done"]:
                        late_injected["done"] = True
                        late_dir.mkdir(exist_ok=True)
                        late_file.write_text("concurrent writer data", encoding="utf-8")
                    return _mock_enc(weight, code, **kw)

                with patch.object(interop.encoder, "quantize_matrix", side_effect=_enc_populating_late_dst):
                    with self.assertRaises(FileExistsError):
                        quantize_magi2_checkpoint(src_dir, late_dir, compute_device="cpu", _allow_cpu_encoder=True, overwrite=False, interop=interop)
                self.assertEqual(late_file.read_text(encoding="utf-8"), "concurrent writer data")

                # 3d. R3-P0-01: Concurrent lock contention fails fast without touching destination
                import fcntl
                lock_p = root / f".{out_dir.name}.publish.lock"
                held_fd = os.open(str(lock_p), os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaises(BlockingIOError):
                        quantize_magi2_checkpoint(src_dir, out_dir, compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                finally:
                    fcntl.flock(held_fd, fcntl.LOCK_UN)
                    os.close(held_fd)
                    lock_p.unlink(missing_ok=True)

                # 4. Simulated KeyboardInterrupt during second os.rename rolls back v1 intact!
                real_rename = os.rename
                rename_calls = {"n": 0}

                def _interrupt_on_second_publish(a, b):
                    if Path(b) == out_dir and ".staging-" in str(a):
                        rename_calls["n"] += 1
                        raise KeyboardInterrupt("simulated ctrl-c mid-publish")
                    return real_rename(a, b)

                with patch("magi2_fitq.quantizer.quantize_magi2.os.rename", side_effect=_interrupt_on_second_publish):
                    with self.assertRaises(KeyboardInterrupt):
                        quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertEqual(rename_calls["n"], 1)
                self.assertTrue(out_dir.is_dir())
                self.assertEqual(json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))["quant_summary"]["preset"], "balanced")
                self.assertEqual([p for p in root.iterdir() if ".staging-" in p.name or ".backup-" in p.name], [])

                # 4b. R3-P2-01: Failed rollback surfaces explicit RuntimeError naming preserved backup path!
                def _fail_publish_and_rollback(a, b):
                    if Path(b) == out_dir and ".staging-" in str(a):
                        raise KeyboardInterrupt("simulated mid-swap crash")
                    if Path(b) == out_dir and ".backup-" in str(a):
                        raise OSError("simulated rollback I/O failure")
                    return real_rename(a, b)

                with patch("magi2_fitq.quantizer.quantize_magi2.os.rename", side_effect=_fail_publish_and_rollback):
                    with self.assertRaises(RuntimeError) as rb_ctx:
                        quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertIn(".backup-", str(rb_ctx.exception))
                # Restore preserved backup manually to verify it survived intact
                backups = [p for p in root.iterdir() if ".backup-" in p.name]
                self.assertEqual(len(backups), 1)
                real_rename(backups[0], out_dir)
                self.assertTrue(verify_manifest(out_dir, verify_hashes=True)["ok"])

                # 5. Legitimate overwrite=True replaces exclusively-owned MAGI2-FITQ checkpoint cleanly
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertEqual(json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))["quant_summary"]["preset"], "compact")
                self.assertTrue(verify_manifest(out_dir, verify_hashes=True)["ok"])

    def test_astra_round2_p1_06_header_shape_preflight_and_staged_validation(self):
        """R2-P1-06: RTN preflight rejects wrong adapter/expert shapes & non-float dtypes BEFORE encoding."""
        cfg = _mini_preview_config()
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        sd = src_model.state_dict()
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        interop = get_fitq_interop()
        enc_calls = {"n": 0}

        def _counting_enc(*args, **kwargs):
            enc_calls["n"] += 1
            raise AssertionError("Encoder must never be invoked when source header schema is invalid")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A: wrong protected adapter shape
            bad_adapter = dict(raw_hf)
            bad_adapter["pre_adapter.video_embedder.weight"] = torch.zeros(7, 8)
            s_a = root / "bad_adapter"
            s_a.mkdir()
            (s_a / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(bad_adapter, str(s_a / "model.safetensors"))
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_counting_enc):
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(s_a, root / "out_a", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            self.assertEqual(enc_calls["n"], 0)

            # Case B: wrong routed expert shape
            bad_exp = dict(raw_hf)
            bad_exp["block.layers.1.mlp.moe_mlp.W_gate"] = torch.zeros(4, 16, 16)  # should be 8 = H*E
            s_b = root / "bad_exp"
            s_b.mkdir()
            (s_b / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(bad_exp, str(s_b / "model.safetensors"))
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_counting_enc):
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(s_b, root / "out_b", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            self.assertEqual(enc_calls["n"], 0)

            # Case C: non-floating dtype in source shard
            bad_dt = dict(raw_hf)
            bad_dt["pre_adapter.video_embedder.bias"] = torch.zeros(cfg.adapter_width, dtype=torch.int32)
            s_c = root / "bad_dt"
            s_c.mkdir()
            (s_c / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(bad_dt, str(s_c / "model.safetensors"))
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_counting_enc):
                with self.assertRaises(ValueError):
                    quantize_magi2_checkpoint(s_c, root / "out_c", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            self.assertEqual(enc_calls["n"], 0)

    def test_astra_round2_p1_01_02_03_refiner_exact_radius_and_gptaq_calibration(self):
        """R2-P1-01/02/03: exact SandAI `calc_local_qk_range` radius, block_window rejection, and Refiner GPTAQ parity."""
        torch.manual_seed(11)
        # 1. Exact radius check against independent SandAI `calc_local_qk_range` brute-force reference
        num_frames, tpf, rf, n_non_vid = 6, 2, 2, 3
        num_vid = num_frames * tpf
        valid = num_vid + n_non_vid
        q = torch.randn(valid, 2, 16)
        k = torch.randn(valid, 1, 16)
        v = torch.randn(valid, 1, 16)
        spec = LocalAttnSpec(num_video_tokens=num_vid, num_frames=num_frames, frame_receptive_field=rf, mode="frame_window")
        out_range = _local_range_attention_sdpa(q, k, v, valid, spec)

        # Independent brute-force mask from SandAI `calc_local_qk_range`:
        # frame i attends to [max(0, i-rf)*tpf, min(num_frames, i+rf+1)*tpf) U [num_vid, valid)
        mask = torch.zeros((valid, valid), dtype=torch.bool)
        for i in range(num_frames):
            q0, q1 = i * tpf, (i + 1) * tpf
            k0, k1 = max(0, i - rf) * tpf, min(num_frames, i + rf + 1) * tpf
            mask[q0:q1, k0:k1] = True
            mask[q0:q1, num_vid:valid] = True
        mask[num_vid:valid, :valid] = True
        kv_k = k.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
        kv_v = v.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0)
        out_ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), kv_k, kv_v, attn_mask=mask.unsqueeze(0).unsqueeze(0)
        ).squeeze(0).transpose(0, 1)
        self.assertTrue(torch.allclose(out_range, out_ref, atol=1e-5))

        # Exact boundary sensitivity: frame 0 MUST attend to frame 2 (dist == rf == 2) and MUST NOT attend to frame 3!
        v_f2 = v.clone()
        v_f2[2 * tpf : 3 * tpf] += 10.0
        out_f2 = _local_range_attention_sdpa(q, k, v_f2, valid, spec)
        self.assertGreater(float((out_f2[:tpf] - out_range[:tpf]).abs().max().item()), 1e-3)

        v_f3 = v.clone()
        v_f3[3 * tpf : 4 * tpf] += 10.0
        out_f3 = _local_range_attention_sdpa(q, k, v_f3, valid, spec)
        self.assertEqual(float((out_f3[:tpf] - out_range[:tpf]).abs().max().item()), 0.0)

        # Official SandAI `gh_refiner.json` 3D block-grid window mode executes cleanly and matches brute-force 3D block mask!
        bw_cfg = config_from_dict({
            "magi2_refiner_arch_config": {
                "num_layers": 2,
                "hidden_size": 32,
                "head_dim": 16,
                "num_query_groups": 1,
                "video_in_channels": 8,
                "audio_in_channels": 8,
                "text_in_channels": 16,
                "intermediate_size": 32,
                "mm_layers": [],
                "local_attn_layers": [0, 1],
            },
            "evaluation_config": {
                "magi2_refiner_data_proxy_config": {
                    "attn_config": {
                        "mode": "window",
                        "block_t_size": 2,
                        "block_size": 2,
                        "window": {
                            "level": "block",
                            "block_mode": "grid",
                            "block_t_radius": 1,
                            "block_h_radius": 0,
                            "block_w_radius": 1,
                        },
                    }
                }
            },
        })
        self.assertEqual(bw_cfg.refiner_attn_mode, "block_grid")
        self.assertEqual((bw_cfg.refiner_window.block_t_size, bw_cfg.refiner_window.block_h_size), (2, 2))
        bw_model = Magi2Transformer(bw_cfg, allocate_dense_experts=False, dtype=torch.float32)
        with torch.no_grad():
            for p in bw_model.parameters():
                torch.nn.init.normal_(p, std=0.02)
        grid_3d = (3, 3, 3)  # non-divisible dims test partial edge blocks too!
        seq_bw = Magi2Sequence(bw_cfg, grid=grid_3d, fps=25.0, audio_len=2, text=torch.randn(2, bw_cfg.text_in_channels))
        spec_bw = bw_model.build_local_attn_spec(seq_bw.coords, seq_bw.modality, seq_bw.valid)
        assert spec_bw is not None
        self.assertEqual(spec_bw.mode, "block_grid")
        # Independent brute-force 3D block-grid reference mask:
        num_v_bw = 3 * 3 * 3
        val_bw = seq_bw.valid
        qb = torch.randn(val_bw, 2, 16)
        kb = torch.randn(val_bw, 1, 16)
        vb = torch.randn(val_bw, 1, 16)
        out_bw = _local_range_attention_sdpa(qb, kb, vb, val_bw, spec_bw)
        mask_bw = torch.zeros((val_bw, val_bw), dtype=torch.bool)
        for ti in range(3):
            for hi in range(3):
                for wi in range(3):
                    qi_idx = ti * 9 + hi * 3 + wi
                    bti, bhi, bwi = ti // 2, hi // 2, wi // 2
                    for tj in range(3):
                        for hj in range(3):
                            for wj in range(3):
                                kj_idx = tj * 9 + hj * 3 + wj
                                btj, bhj, bwj = tj // 2, hj // 2, wj // 2
                                if abs(bti - btj) <= 1 and abs(bhi - bhj) <= 0 and abs(bwi - bwj) <= 1:
                                    mask_bw[qi_idx, kj_idx] = True
                    mask_bw[qi_idx, num_v_bw:val_bw] = True
        mask_bw[num_v_bw:val_bw, :val_bw] = True
        out_bw_ref = torch.nn.functional.scaled_dot_product_attention(
            qb.transpose(0, 1).unsqueeze(0),
            kb.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            vb.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            attn_mask=mask_bw.unsqueeze(0).unsqueeze(0),
        ).squeeze(0).transpose(0, 1)
        self.assertTrue(torch.allclose(out_bw, out_bw_ref, atol=1e-5))
        # Also verify block_scan mode executes cleanly
        spec_scan = LocalAttnSpec(
            num_video_tokens=num_v_bw, num_frames=3, mode="block_scan",
            grid_thw=grid_3d, block_sizes=(2, 2, 2), win_size=3, valid_tokens=val_bw,
        )
        out_scan = _local_range_attention_sdpa(qb, kb, vb, val_bw, spec_scan)
        self.assertTrue(torch.isfinite(out_scan).all())
        # Full block-grid Refiner forward & calibration succeed end-to-end
        v_bw_out, a_bw_out = seq_bw.forward(
            bw_model, torch.randn(8, *grid_3d), torch.ones(3), torch.randn(2, 8), 0.5
        )
        self.assertTrue(torch.isfinite(v_bw_out).all() and torch.isfinite(a_bw_out).all())

        # 2. R2-P1-02 & R3-P1-02: Refiner GPTAQ calibration preserves LocalAttnSpec & attn_post_norm,
        # AND rejects missing LocalAttnSpec on local-attention layers!
        ref_cfg = config_from_dict({
            "num_layers": 2,
            "hidden_size": 32,
            "head_dim": 16,
            "num_query_groups": 1,
            "video_in_channels": 8,
            "audio_in_channels": 8,
            "text_in_channels": 16,
            "intermediate_size": 32,
            "mm_layers": [],
            "local_attn_layers": [0, 1],
            "post_norm_layers": [0, 1],
            "frame_receptive_field": 1,
        })
        ref_model = Magi2Transformer(ref_cfg, allocate_dense_experts=False, dtype=torch.float32)
        with torch.no_grad():
            for p in ref_model.parameters():
                torch.nn.init.normal_(p, std=0.2)
            # Non-trivial attn_post_norm weight so bypassing it would noticeably diverge
            ref_model.block.layers[0].attn_post_norm.weight.fill_(2.5)
        samples = build_flow_matching_block0_samples(
            ref_model,
            video_z0_list=[torch.randn(8, 5, 1, 1)],
            audio_z0_list=[torch.randn(2, 8)],
            text_feat_list=[torch.randn(2, 16)],
            sigmas=(0.5,),
            device="cpu",
        )
        self.assertIsNotNone(samples[0].local_attn_spec)
        layer0 = ref_model.block.layers[0]
        cap_all, y_out_list, _, _ = capture_layer_inputs(layer0, samples, {"mlp.gate_up_proj"}, device="cpu")
        cap_mlp = _capture_mlp_pre_inputs(layer0, samples, {"mlp.gate_up_proj"}, torch.device("cpu"))
        # Exact parity with real masked forward & post-norm
        s0 = samples[0]
        y_expected = layer0(s0.hidden, s0.rope, s0.make_ctx("cpu"), local_attn_spec=s0.local_attn_spec)
        self.assertTrue(torch.allclose(y_out_list[0], y_expected, atol=1e-5))
        self.assertTrue(torch.allclose(cap_mlp["mlp.gate_up_proj"][0], cap_all["mlp.gate_up_proj"][0], atol=1e-5))
        # Calling local layer with local_attn_spec=None MUST raise ValueError (R3-P1-02)
        with self.assertRaises(ValueError):
            layer0(s0.hidden, s0.rope, s0.make_ctx("cpu"), local_attn_spec=None)
        # Explicit diagnostic override confirms local attention differs from unmasked global attention
        y_unmasked = layer0(s0.hidden, s0.rope, s0.make_ctx("cpu"), local_attn_spec=None, allow_unmasked_local=True)
        self.assertGreater(float((y_out_list[0] - y_unmasked).abs().max().item()), 1e-4)
        # Negative frame_receptive_field rejected
        with self.assertRaises(ValueError):
            _local_range_attention_sdpa(
                q, k, v, valid, LocalAttnSpec(num_video_tokens=num_vid, num_frames=num_frames, frame_receptive_field=-1)
            )

    def test_astra_round2_p1_04_p1_05_p2_01_through_p2_07(self):
        """Cover R2-P1-04, R2-P1-05, R2-P2-01, R2-P2-02, R2-P2-03, R2-P2-05, R2-P2-06, R2-P2-07."""
        # 1) R2-P1-04: Preview rejects reference images without designated special token embedding
        prev_cfg = _mini_preview_config()
        ref_img = torch.randn(prev_cfg.video_in_channels, 1, 2, 2)
        with self.assertRaises(ValueError):
            Magi2Sequence(
                prev_cfg,
                grid=(2, 2, 2),
                fps=12.5,
                audio_len=2,
                text=torch.randn(3, prev_cfg.text_in_channels),
                refs=Magi2References(images=[ref_img]),
            )

        # MAGI2Conditioning accepts explicit ref_image_special_token_embedding and rejects wrong width/NaN
        class _FakeClip:
            def tokenize(self, p):
                return p
            def encode_from_tokens_scheduled(self, t):
                return [[torch.randn(1, 3, prev_cfg.text_in_channels)]]

        class _FakeVidVAE:
            def encode_images(self, img):
                return torch.randn(prev_cfg.video_in_channels, 1, 2, 2)

        good_tok = torch.randn(1, prev_cfg.text_in_channels)
        (cond_ok,) = MAGI2Conditioning().encode(
            _FakeClip(), "p", video_vae=_FakeVidVAE(), ref_image=torch.zeros(1, 8, 8, 3),
            ref_image_special_token_embedding=good_tok,
        )
        self.assertEqual(len(cond_ok["refs"].image_special_tokens), 1)
        self.assertTrue(torch.equal(cond_ok["refs"].image_special_tokens[0], good_tok))
        with self.assertRaises(ValueError):
            MAGI2Conditioning().encode(
                _FakeClip(), "p", video_vae=_FakeVidVAE(), ref_image=torch.zeros(1, 8, 8, 3),
                ref_image_special_token_embedding=torch.randn(1, prev_cfg.text_in_channels + 1),
            )

        # 2) R2-P1-05 & R2-P2-01: Streamed causal W2 matches runtime BF16 hidden bit-for-bit + zero retained [T, I]!
        torch.manual_seed(33)
        interop = get_fitq_interop()
        hw, w13_orig, _ = _make_valid_synthetic_head_bank(
            "fq3", num_experts=4, d_head=32, d_expert=32, layer_idx=2, head_idx=0, seed=51
        )
        x_bf16 = torch.randn(12, 32, dtype=torch.bfloat16)
        rw = torch.randn(4, 32, dtype=torch.float32) * 0.2
        eb = torch.randn(4, dtype=torch.float32) * 0.05
        gather_ids, _, offsets = route_head_tokens(x_bf16, rw, eb, top_k=2, route_scale=2.0)

        # Capture the exact runtime `hidden` tensor fed into W2 `_quantize_act_head` during `execute_fitq2_head`
        from magi2_fitq.kernels import fitq2_moe_bank as bank_mod

        captured_w2_inputs: list[torch.Tensor] = []
        orig_qact = bank_mod._quantize_act_head

        def _spy_qact(x, sign_in, rot_in, iop):
            if sign_in is hw.w2_sign_in:
                captured_w2_inputs.append(x.detach().clone())
            return orig_qact(x, sign_in, rot_in, iop)

        with patch.object(bank_mod, "_quantize_act_head", side_effect=_spy_qact):
            execute_fitq2_head(x_bf16, hw, rw, eb, top_k=2, route_scale=2.0, max_activation_bytes=1 << 30, interop=interop)
        self.assertEqual(len(captured_w2_inputs), 1)
        runtime_hidden = captured_w2_inputs[0]
        self.assertEqual(runtime_hidden.dtype, torch.bfloat16)

        w13_s8, sm13, rc13 = _decode_bank_s8_centered(hw.code_w13, hw.w13_streams, 64, 32, interop)
        raw_eff13 = hw.w13_s_row.float() * float(hw.unit_w13)
        eff13 = raw_eff13 * float(sm13)
        for e in range(4):
            st, en = int(offsets[e].item()), int(offsets[e + 1].item())
            if en <= st:
                continue
            idx = gather_ids[st:en].long()
            replayed = _replay_student_w13_expert_rows(
                x_bf16.index_select(0, idx),
                w13_s8_e=w13_s8[e],
                eff13_e=eff13[e],
                raw_eff13_e=raw_eff13[e],
                rc13=rc13,
                sign13_dev=hw.w13_sign_in,
                w13_rot_in=hw.rot_in_w13,
                swiglu_alpha=1.702,
                swiglu_limit=7.0,
                swiglu_bias=1.0,
                replay_dtype=torch.bfloat16,
                interop=interop,
            )
            self.assertEqual(replayed.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(replayed, runtime_hidden[st:en]))

        # Streamed H_head_w2 + per-expert (H_w2, C_w2) matches exact dense formula & nonzero C_w2 on perturbed W13
        h_head_stream = replay_causal_w2_head_hessian_only(
            [x_bf16],
            [(gather_ids, offsets)],
            head_idx=0,
            num_heads=1,
            d_head=32,
            d_expert=32,
            w13_s8=w13_s8,
            eff13=eff13,
            raw_eff13=raw_eff13,
            rc13=rc13,
            sign13_dev=hw.w13_sign_in,
            w13_rot_in=hw.rot_in_w13,
            replay_dtype=torch.bfloat16,
            max_activation_bytes=4096,  # force multi-chunk streaming!
            device="cpu",
            interop=interop,
        )
        self.assertTrue(torch.allclose(h_head_stream, runtime_hidden.double().t() @ runtime_hidden.double(), atol=1e-5))
        w13_fp_pert = w13_orig + 0.25 * torch.randn_like(w13_orig)
        he0, ce0 = compute_causal_w2_expert_hc_streamed(
            [x_bf16],
            [x_bf16],
            [(gather_ids, offsets)],
            head_idx=0,
            expert_idx=0,
            num_heads=1,
            d_head=32,
            d_expert=32,
            w13_fp_e=w13_fp_pert[0],
            w13_s8_e=w13_s8[0],
            eff13_e=eff13[0],
            raw_eff13_e=raw_eff13[0],
            rc13=rc13,
            sign13_dev=hw.w13_sign_in,
            w13_rot_in=hw.rot_in_w13,
            h_head_w2_norm=h_head_stream / float(offsets[-1].item()),
            replay_dtype=torch.bfloat16,
            min_tokens_shrink=16.0,
            max_activation_bytes=4096,
            device="cpu",
            interop=interop,
        )
        self.assertEqual(tuple(he0.shape), (32, 32))
        if int(offsets[1] - offsets[0]) > 0:
            self.assertGreater(float(ce0.abs().max().item()), 1e-4)

        # Plan RAM scales monotonically with calib_tokens (R2-P1-05)
        p_small = estimate_quantized_plan(magi2_flagship_config(), "balanced", calib_tokens=1024)
        p_large = estimate_quantized_plan(magi2_flagship_config(), "balanced", calib_tokens=131072)
        self.assertGreater(p_large["quant_gptaq_full_ram_gb_est"], p_small["quant_gptaq_full_ram_gb_est"])

        # 3) R2-P2-02: Real StableAudioOpenVAE decoded duration parity + AV sync drift warning + stride validation
        with self.assertRaises(ValueError):
            StableAudioOpenVAE(channels=4, latent_dim=16, c_mults=(1, 2), strides=(2, 2), downsampling_ratio=2048)
        sao_real = StableAudioOpenVAE(
            sample_rate=44100, downsampling_ratio=2048, latent_dim=64, channels=2,
            c_mults=(1, 1, 1, 1, 1), strides=(2, 4, 4, 8, 8),
        )
        audio_vae = Magi2AudioVAE(
            "stable_audio_open", sao_real, sample_rate=44100, downsampling_ratio=2048, preview_25hz_resample=True
        )
        prev_full = magi2_preview_config()
        vid_t, aud_len = latent_lengths(1.5, prev_full.sampling.default_fps, prev_full, audio_latent_fps=audio_vae.latent_fps)
        # Wan2.2 VAE physical temporal stride is 4 at 12.5 fps (official SandAI Preview)
        n_vid_frames = 1 + 4 * (vid_t - 1)
        class _FakeDecodeVideoVAE:
            def decode_video(self, lat, convert_chunk_frames=16):
                return torch.zeros(n_vid_frames, 8, 8, 3)

        imgs, aud_dict = MAGI2AVDecode().decode(
            {"video": torch.zeros(48, vid_t, 2, 2), "audio": torch.zeros(aud_len, 64), "fps": prev_full.sampling.default_fps},
            _FakeDecodeVideoVAE(),
            audio_vae,
        )
        vid_sec = imgs.shape[0] / prev_full.sampling.default_fps
        aud_sec = aud_dict["waveform"].shape[-1] / float(aud_dict["sample_rate"])
        tol_sec = (4.0 / prev_full.sampling.default_fps) + (2048.0 / 44100.0) + 1e-3
        self.assertLessEqual(abs(vid_sec - aud_sec), tol_sec)
        with self.assertLogs(level="WARNING") as cm:
            MAGI2AVDecode().decode(
                {"video": torch.zeros(48, vid_t, 2, 2), "audio": torch.zeros(aud_len + 40, 64), "fps": prev_full.sampling.default_fps},
                _FakeDecodeVideoVAE(),
                audio_vae,
            )
        self.assertTrue(any("AV duration mismatch" in msg for msg in cm.output))

        # 4) R2-P2-03: a8_block_size and non-positive/FP16 s_row rejected
        parent = torch.nn.Module()
        parent.lin = GroupedLinear(32, 32, num_modality=1, dtype=torch.float32)
        hw1, _, _ = _make_valid_synthetic_head_bank("fq4", num_experts=1, d_head=32, d_expert=16, layer_idx=0, head_idx=0, seed=3)
        with self.assertRaises(ValueError):  # a8_block_size not multiple of 16
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1, "a8_block_size": 12}, hw1.w13_sign_in, None, interop, torch.device("cpu"))
        with self.assertRaises(ValueError):  # a8_block_size does not divide K=32
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1, "a8_block_size": 48}, hw1.w13_sign_in, None, interop, torch.device("cpu"))
        with self.assertRaises(ValueError):  # non-positive s_row
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], -hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1}, hw1.w13_sign_in, None, interop, torch.device("cpu"))
        with self.assertRaises(ValueError):  # FP16 s_row
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0].half(), {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32, "rot_out": 1}, hw1.w13_sign_in, None, interop, torch.device("cpu"))

        # 5) R2-P2-05 & R2-P2-06: MAGI2Sampler defaults use_model_defaults=True & preserves refs in uncond on Preview!
        self.assertTrue(MAGI2Sampler.INPUT_TYPES()["optional"]["use_model_defaults"][1]["default"])
        self.assertTrue(magi2_preview_config().sampling.use_ref_for_uncond)
        self.assertTrue(magi2_refiner_config().sampling.use_ref_for_uncond)
        self.assertFalse(magi2_flagship_config().sampling.use_ref_for_uncond)
        m_prev = Magi2Transformer(prev_cfg, allocate_dense_experts=True, dtype=torch.float32)
        h_prev = Magi2ModelHandle(model=m_prev, config=prev_cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        (lat_p,) = MAGI2EmptyAVLatent().create_latent(h_prev, width=32, height=32, seconds=0.5, fps=12.5, seed=7)
        pos_refs = Magi2References(
            images=[torch.randn(prev_cfg.video_in_channels, 1, 2, 2)],
            image_special_tokens=[torch.randn(1, prev_cfg.text_in_channels)],
        )
        pos_p = {"text": torch.randn(2, prev_cfg.text_in_channels), "first_frame": None, "refs": pos_refs}
        neg_p = {"text": torch.randn(2, prev_cfg.text_in_channels), "first_frame": None, "refs": Magi2References()}
        seen_neg_refs: list[int] = []

        def _spy_denoise(model, pos_seq, **kw):
            seen_neg_refs.append(len(kw["neg_seq"].refs.images) if kw.get("neg_seq") is not None else -1)
            return kw["video"], kw["audio"]

        with patch("magi2_fitq.nodes.denoise_euler", side_effect=_spy_denoise):
            # use_ref_for_uncond="auto" -> Preview defaults to True -> inherits positive refs!
            MAGI2Sampler().sample(
                h_prev, pos_p, lat_p, steps=1, video_shift=7.0, audio_shift=7.0, video_cfg=5.0, audio_cfg=7.0,
                negative=neg_p, use_model_defaults=False, use_ref_for_uncond="auto",
            )
            # use_ref_for_uncond="false" -> explicitly drops refs in uncond!
            MAGI2Sampler().sample(
                h_prev, pos_p, lat_p, steps=1, video_shift=7.0, audio_shift=7.0, video_cfg=5.0, audio_cfg=7.0,
                negative=neg_p, use_model_defaults=False, use_ref_for_uncond="false",
            )
        self.assertEqual(seen_neg_refs, [1, 0])

        # 6) R2-P2-07: Legacy Refiner manifest dict missing local_attn_layers / time_channel_dim restores Refiner defaults
        legacy_ref = {
            "variant": "refiner",
            "num_layers": 30,
            "hidden_size": 4096,
            "head_dim": 128,
            "num_heads_q": 32,
            "num_heads_kv": 8,
            "intermediate_size": 10920,
            "mhc": {"enabled": False, "style": "none", "num_stream": 1},
            "moe": {"enabled": False, "moe_layers": []},
            "sampling": {},
        }
        restored = config_from_dict(legacy_ref)
        self.assertEqual(restored.local_attn_layers, tuple(range(30)))
        self.assertEqual(restored.sampling.time_channel_dim, 0)
        self.assertTrue(restored.sampling.use_ref_for_uncond)
        self.assertAlmostEqual(restored.sampling.audio_latent_fps, 25.0, places=6)

    def test_astra_round3_fixes_figure_tokens_chunked_teacher_sizing_and_validators(self):
        """R3-P1-02/03/04 & R3-P2-02/03/04/05/07 comprehensive regression suite."""
        # 1) R3-P1-03: Official SandAI `<Figure N>` span pooling + MAGI2PreviewFigureTokens + multi-image batch
        class _CharOffsetClip:
            """Deterministic mock CLIP with character-level tokenization exposing exact spans."""
            def tokenize(self, text):
                return [ord(c) for c in text]
            def encode_from_tokens_scheduled(self, tokens):
                # Deterministic embedding per token position so mean-pooling over `<Figure k>` span is exact.
                n = len(tokens)
                emb = torch.arange(n * 16, dtype=torch.float32).view(1, n, 16) / 100.0
                return [[emb]]

        clip = _CharOffsetClip()
        prompt_out, fig_embs = MAGI2PreviewFigureTokens().extract(clip, "A scene", num_images=2)
        self.assertIn("<Figure 1>", prompt_out)
        self.assertIn("<Figure 2>", prompt_out)
        self.assertEqual(tuple(fig_embs.shape), (2, 16))
        # Independently compute expected mean over `<Figure 1>` character range
        full_emb = clip.encode_from_tokens_scheduled(clip.tokenize(prompt_out))[0][0][0]
        s1 = prompt_out.find("<Figure 1>")
        e1 = s1 + len("<Figure 1>")
        self.assertTrue(torch.allclose(fig_embs[0], full_emb[s1:e1].mean(dim=0), atol=1e-6))

        class _FakeMultiVidVAE:
            def encode_images(self, img):
                return torch.ones(8, 1, 2, 2) * float(img.mean().item())

        # Multi-image batch [2, H, W, 3] preserves BOTH images and extracts BOTH `<Figure 1>`/`<Figure 2>` embeddings
        (cond_multi,) = MAGI2Conditioning().encode(
            clip, "Two refs", video_vae=_FakeMultiVidVAE(),
            ref_image=torch.randn(2, 8, 8, 3), extract_preview_figure_tokens=True,
        )
        self.assertEqual(len(cond_multi["refs"].images), 2)
        self.assertEqual(len(cond_multi["refs"].image_special_tokens), 2)
        # first_frame batch > 1 rejected cleanly instead of silently truncating
        with self.assertRaises(ValueError):
            MAGI2Conditioning().encode(
                clip, "x", video_vae=_FakeMultiVidVAE(), first_frame=torch.zeros(2, 8, 8, 3)
            )

        # 2) R3-P1-04: Chunked `execute_dense_head_streamed` matches single-pass bit-for-bit
        torch.manual_seed(71)
        x_t = torch.randn(17, 32, dtype=torch.float32)
        rw_t = torch.randn(4, 32, dtype=torch.float32) * 0.2
        eb_t = torch.randn(4, dtype=torch.float32) * 0.05
        w13_t = torch.randn(4, 64, 32, dtype=torch.float32) * 0.1
        w2_t = torch.randn(4, 32, 32, dtype=torch.float32) * 0.1
        y_single = execute_dense_head_streamed(x_t, rw_t, eb_t, w13_t, w2_t, top_k=2, route_scale=2.0, max_activation_bytes=1 << 30)
        y_tiny = execute_dense_head_streamed(x_t, rw_t, eb_t, w13_t, w2_t, top_k=2, route_scale=2.0, max_activation_bytes=2048)
        self.assertTrue(torch.allclose(y_single, y_tiny, atol=1e-5))

        # 3) R3-P2-07: Exact Refiner core sizing accounts for unquantized `down_proj` (10920 % 16 == 8)
        ref_plan = estimate_quantized_plan(magi2_refiner_config(), "balanced")
        # 26 non-mm layers * 4096 * 10920 * 2B = 2.16 GiB just for down_proj alone + mm layers + qkv/up_gate
        self.assertGreater(ref_plan["core_gb"], 6.5)
        self.assertIn("quant_per_sample_device_mb_est", ref_plan)

        # 4) R3-P2-03: Per-layer EMA canonicalization, duplicate alias rejection, mixed MoE layout rejection
        mixed_ema = {
            "block.layers.2.mlp.moe_mlp.router.expert_bias": (16,),
            "block.layers.2.mlp.moe_mlp.router.expert_bias_ema": (16,),
            "block.layers.3.mlp.moe_mlp.router.expert_bias": (16,),
        }
        cs = canonicalize_core_shapes(mixed_ema, "preview")
        self.assertIn("block.layers.2.mlp.moe_mlp.router.expert_bias", cs)
        self.assertIn("block.layers.3.mlp.moe_mlp.router.expert_bias", cs)
        with self.assertRaises(ValueError):
            canonicalize_core_shapes(
                {
                    "block.layers.0.mlp.up_gate_proj.weight": (32, 32),
                    "block.layers.0.mlp.gate_up_proj.weight": (32, 32),
                },
                "preview",
            )

        # 5) R3-P2-02: Staged structural validator catches malformed optional sign (rot_in=1),
        # non-float ordinary tensor dtype, unknown .comfy_quant format, and extra MoE shard keys!
        cfg = _mini_preview_config()
        model_s = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
        interop = get_fitq_interop()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "staged_corrupt"
            ckpt.mkdir()
            base_core = {k: v.detach().cpu().contiguous() for k, v in model_s.state_dict().items()}
            heads = [
                _make_valid_synthetic_head_bank("fq3", num_experts=4, d_head=16, d_expert=16, layer_idx=1, head_idx=h, seed=h)[0]
                for h in range(2)
            ]
            moe_meta = write_moe_layer_shard(ckpt, 1, heads, num_experts=4, d_head=16, d_expert=16)

            def _write_and_validate(core_dict):
                cp = ckpt / CORE_SHARD_NAME
                save_file(core_dict, str(cp))
                cm = {"file": CORE_SHARD_NAME, "bytes": cp.stat().st_size, "sha256": sha256_file(cp)}
                write_manifest(ckpt, cfg, cm, [moe_meta])
                validate_checkpoint_structure(ckpt, interop=interop)

            # Valid baseline passes
            _write_and_validate(base_core)
            # Case A: non-float ordinary core tensor dtype
            bad_dt = dict(base_core)
            bad_dt["pre_adapter.video_embedder.bias"] = torch.zeros_like(bad_dt["pre_adapter.video_embedder.bias"], dtype=torch.int32)
            with self.assertRaises(ValueError):
                _write_and_validate(bad_dt)
            # Case B: unknown .comfy_quant format
            bad_fmt = dict(base_core)
            bad_fmt["block.layers.1.mlp.split_linear.comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "unknown_q"}).encode("utf-8")), dtype=torch.uint8
            )
            with self.assertRaises(ValueError):
                _write_and_validate(bad_fmt)
            # Case C: malformed optional weight_sign_in even when rot_in == 1
            spec4 = interop.spec._spec("fq4")
            bad_opt_sign = dict(base_core)
            bad_opt_sign["block.layers.1.mlp.split_linear.weight"] = torch.zeros((32 // 16, (32 // 16) * spec4.W), dtype=torch.int32)
            bad_opt_sign["block.layers.1.mlp.split_linear.weight_scale"] = torch.ones(32, dtype=torch.float32)
            bad_opt_sign["block.layers.1.mlp.split_linear.weight_sign_in"] = torch.zeros(99, dtype=torch.int32)  # invalid len!
            bad_opt_sign["block.layers.1.mlp.split_linear.comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "fitq2", "code": "fq4", "unit": 0.12, "rot_in": 1, "rot_out": 1}).encode("utf-8")),
                dtype=torch.uint8,
            )
            with self.assertRaises(ValueError):
                _write_and_validate(bad_opt_sign)
            # Case D: unexpected extra tensor inside MoE shard
            _write_and_validate(base_core)
            moe_p = ckpt / "moe_layer_01.safetensors"
            from safetensors.torch import load_file as _st_load
            moe_d = _st_load(str(moe_p))
            moe_d["unexpected_junk"] = torch.zeros(4)
            save_file(moe_d, str(moe_p))
            moe_meta_bad = dict(moe_meta, bytes=moe_p.stat().st_size, sha256=sha256_file(moe_p))
            cp = ckpt / CORE_SHARD_NAME
            cm = {"file": CORE_SHARD_NAME, "bytes": cp.stat().st_size, "sha256": sha256_file(cp)}
            write_manifest(ckpt, cfg, cm, [moe_meta_bad])
            with self.assertRaises(ValueError):
                validate_checkpoint_structure(ckpt, interop=interop)

        # 6) R3-P2-04: audio_latent_fps preserved in MAGI2EmptyAVLatent & propagated into MAGI2Sequence; non-positive FPS rejected
        h_prev = Magi2ModelHandle(model=model_s, config=cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        class _CustomRateAudioVAE:
            sample_rate = 48000
            downsampling_ratio = 2400
            latent_fps = 20.0
            def decode(self, lat):
                return torch.zeros(2, lat.shape[0] * 2400)
        (lat_custom,) = MAGI2EmptyAVLatent().create_latent(
            h_prev, width=32, height=32, seconds=0.5, fps=12.5, seed=1, audio_vae=_CustomRateAudioVAE()
        )
        self.assertEqual(lat_custom["audio_latent_fps"], 20.0)
        seq_c = Magi2Sequence(cfg, grid=lat_custom["grid"], fps=12.5, audio_len=lat_custom["audio"].shape[0], text=torch.randn(2, 16), audio_latent_fps=20.0)
        self.assertEqual(seq_c.audio_latent_fps, 20.0)
        with self.assertRaises(ValueError):
            class _DummyVid:
                def decode_video(self, lat, convert_chunk_frames=16):
                    return torch.zeros(5, 8, 8, 3)
            MAGI2AVDecode().decode({"video": lat_custom["video"], "audio": lat_custom["audio"], "fps": 0.0}, _DummyVid(), _CustomRateAudioVAE())

        # 7) R3-P2-05 & R3-P1-02: Source-backed dry_run honors calib_tokens; Refiner rejects external samples missing local_attn_spec!
        ref_mini = config_from_dict({
            "num_layers": 2, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1,
            "video_in_channels": 8, "audio_in_channels": 8, "text_in_channels": 16,
            "intermediate_size": 32, "mm_layers": [], "local_attn_layers": [0, 1],
        })
        with tempfile.TemporaryDirectory() as tmp:
            src_r = Path(tmp) / "ref_src"
            src_r.mkdir()
            (src_r / "config.json").write_text(json.dumps(ref_mini.to_dict()), encoding="utf-8")
            dr = quantize_magi2_checkpoint(src_r, Path(tmp) / "out_r", calib_tokens=32768, dry_run=True, interop=interop)
            self.assertEqual(dr["plan"]["calib_tokens"], 32768)
            bad_sample = Block0CalibrationSample(
                hidden=torch.zeros(4, 32), rope=torch.zeros(4, 12), modality=torch.zeros(4, dtype=torch.long),
                valid=4, sigma_video=0.5, sigma_audio=0.5, local_attn_spec=None,
            )
            with self.assertRaises(ValueError):
                quantize_magi2_checkpoint(
                    src_r, Path(tmp) / "out_r2", calib_samples=[bad_sample],
                    compute_device="cpu", _allow_cpu_encoder=True, interop=interop,
                )

    def test_astra_round4_all_p0_p1_p2_regressions(self):
        """R4-P0-01, R4-P1-01..04, and R4-P2-01..07 comprehensive adversarial regression suite."""
        from types import SimpleNamespace
        import os

        interop = get_fitq_interop()
        cfg = _mini_preview_config()
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        sd = src_model.state_dict()
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        def _mock_enc(weight, code, **kw):
            spec = interop.spec._spec(code)
            n, k = int(weight.shape[0]), int(weight.shape[1])
            rot_in = int(kw.get("rot_in", 1))
            sign_in = kw.get("sign_in")
            if sign_in is None and rot_in > 1:
                sign_in = make_head_shared_sign_in(0, 0, f"r4-{n}-{k}", k, rot_in, interop).view(torch.uint8)
            return SimpleNamespace(
                streams=torch.ones((n // 16, (k // 16) * spec.W), dtype=torch.int32),
                s_row=torch.full((n,), 0.1, dtype=torch.float32),
                code=code,
                unit=float(spec.default_unit),
                rot_in=rot_in,
                rot_out=int(kw.get("rot_out", 1)),
                sign_in=sign_in,
                sign_out=None,
                sqnr_db=25.0,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src_dir / "model.safetensors"))
            out_dir = root / "out"

            with patch.object(interop.encoder, "quantize_matrix", side_effect=_mock_enc):
                # 1) R4-P1-01: Stable lockfile inode preserved across sequential publications (NEVER unlinked!)
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
                lock_file = root / f".{out_dir.name}.publish.lock"
                self.assertTrue(lock_file.is_file())
                ino_before = lock_file.stat().st_ino
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertTrue(lock_file.is_file())
                self.assertEqual(lock_file.stat().st_ino, ino_before)

                # 2) R4-P0-01: Concurrent writer inserts an unmanaged file AFTER pre-publish check and BEFORE rename!
                # The post-move backup verifier MUST preserve the displaced backup intact and NEVER delete the file!
                real_rename = os.rename

                def _sneak_unmanaged_file_before_backup_rename(a, b):
                    if Path(a) == out_dir and ".backup-" in str(b):
                        (out_dir / "sneaked_user_file.txt").write_text("must survive!", encoding="utf-8")
                    return real_rename(a, b)

                with patch("magi2_fitq.quantizer.quantize_magi2.os.rename", side_effect=_sneak_unmanaged_file_before_backup_rename):
                    with self.assertLogs(level="WARNING") as cm_bk:
                        quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertTrue(any("Preserving displaced backup" in m for m in cm_bk.output))
                backups = [p for p in root.iterdir() if ".backup-" in p.name]
                self.assertEqual(len(backups), 1)
                self.assertEqual((backups[0] / "sneaked_user_file.txt").read_text(encoding="utf-8"), "must survive!")

                # 3) R4-P2-01: First rename succeeds AND immediately raises KeyboardInterrupt (before any post-call flag)!
                # Filesystem-state recovery MUST STILL roll back `backup -> out_dir` intact!
                def _interrupt_immediately_after_first_rename(a, b):
                    real_rename(a, b)
                    if Path(a) == out_dir and ".backup-" in str(b):
                        raise KeyboardInterrupt("signal right after first rename returned")

                with patch("magi2_fitq.quantizer.quantize_magi2.os.rename", side_effect=_interrupt_immediately_after_first_rename):
                    with self.assertRaises(KeyboardInterrupt):
                        quantize_magi2_checkpoint(src_dir, out_dir, preset_name="compact", compute_device="cpu", _allow_cpu_encoder=True, overwrite=True, interop=interop)
                self.assertTrue(out_dir.is_dir())
                self.assertEqual(json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))["quant_summary"]["preset"], "balanced")

        # 4) R4-P1-02: External Refiner sample with mismatched block_radii / frame_rf / non-VIDEO leading modality REJECTED!
        bw_cfg = config_from_dict({
            "magi2_refiner_arch_config": {
                "num_layers": 2, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1,
                "video_in_channels": 8, "audio_in_channels": 8, "text_in_channels": 16,
                "intermediate_size": 32, "mm_layers": [], "local_attn_layers": [0, 1],
            },
            "evaluation_config": {
                "magi2_refiner_data_proxy_config": {
                    "attn_config": {
                        "mode": "window", "block_t_size": 2, "block_size": 2,
                        "window": {"level": "block", "block_mode": "grid", "block_t_radius": 2, "block_h_radius": 2, "block_w_radius": 2},
                    }
                }
            },
        })
        from magi2_fitq.quantizer.quantize_magi2 import _validate_calib_samples_for_config
        good_spec = LocalAttnSpec(
            num_video_tokens=8, num_frames=2, mode="block_grid", grid_thw=(2, 2, 2),
            block_sizes=(2, 2, 2), block_radii=(2, 2, 2), valid_tokens=10,
        )
        mod_ok = torch.tensor([0] * 8 + [1, 2], dtype=torch.long)
        s_ok = Block0CalibrationSample(torch.zeros(10, 32), torch.zeros(10, 12), mod_ok, 10, 0.5, 0.5, good_spec)
        _validate_calib_samples_for_config([s_ok], bw_cfg)
        # Wrong radii (0, 0, 0) != (2, 2, 2) -> rejected!
        bad_radii_spec = LocalAttnSpec(
            num_video_tokens=8, num_frames=2, mode="block_grid", grid_thw=(2, 2, 2),
            block_sizes=(2, 2, 2), block_radii=(0, 0, 0), valid_tokens=10,
        )
        with self.assertRaises(ValueError):
            _validate_calib_samples_for_config(
                [Block0CalibrationSample(torch.zeros(10, 32), torch.zeros(10, 12), mod_ok, 10, 0.5, 0.5, bad_radii_spec)],
                bw_cfg,
            )
        # Non-VIDEO leading modality -> rejected!
        mod_bad = torch.tensor([1] * 8 + [1, 2], dtype=torch.long)
        with self.assertRaises(ValueError):
            _validate_calib_samples_for_config(
                [Block0CalibrationSample(torch.zeros(10, 32), torch.zeros(10, 12), mod_bad, 10, 0.5, 0.5, good_spec)],
                bw_cfg,
            )

        # 5) R4-P1-03: Official SandAI JSON prompt normalization + strict offset_mapping with BOS/EOS + mismatch rejection!
        json_prompt = json.dumps({
            "global_layer": {"context": "Studio", "description": "A red car"},
            "reference_layer": ["The first frame refers to <Figure 1>"],
        })
        md_norm = normalize_preview_prompt(json_prompt)
        self.assertIn("context: Studio", md_norm)
        self.assertIn("<Figure 1>", md_norm)

        class _OffsetTokenizerWithBosEos:
            """Simulates HF fast tokenizer adding BOS (0,0) and EOS (0,0) with exact character offsets."""
            def __call__(self, texts, return_offsets_mapping=True, truncation=False):
                t = texts[0]
                offs = [(0, 0)] + [(i, i + 1) for i in range(len(t))] + [(0, 0)]
                return {"offset_mapping": [offs]}

        tok_hf = _OffsetTokenizerWithBosEos()
        feat_exact = torch.arange((len(md_norm) + 2) * 8, dtype=torch.float32).view(len(md_norm) + 2, 8)
        pooled = extract_preview_figure_special_tokens(json_prompt, feat_exact, 1, tokenizer=tok_hf)
        s1 = md_norm.find("<Figure 1>")
        e1 = s1 + len("<Figure 1>")
        # Index +1 accounts for BOS token at position 0!
        self.assertTrue(torch.allclose(pooled[0][0], feat_exact[s1 + 1 : e1 + 1].mean(dim=0), atol=1e-6))
        # Mismatched length (e.g., hidden padded to +5 tokens) MUST be rejected loudly, never silently misaligned!
        with self.assertRaises(ValueError):
            extract_preview_figure_special_tokens(json_prompt, torch.zeros(len(md_norm) + 7, 8), 1, tokenizer=tok_hf)

        # 6) R4-P1-04 & R4-P2-06: Sequence-dependent device plan, rot_in_max, and source dtype awareness
        p_short = estimate_quantized_plan(magi2_flagship_config(), "compact", calib_tokens=8192, max_sample_tokens=1024)
        p_long = estimate_quantized_plan(magi2_flagship_config(), "compact", calib_tokens=65536, max_sample_tokens=65536)
        self.assertGreater(p_long["quant_per_sample_device_mb_est"], p_short["quant_per_sample_device_mb_est"] + 2000.0)
        p_bf16 = estimate_quantized_plan(magi2_refiner_config(), "balanced")
        # All preserved weights in FP32 should strictly increase core_gb!
        with torch.device("meta"):
            rm = Magi2Transformer(magi2_refiner_config(), allocate_dense_experts=False, dtype=torch.bfloat16)
            f32_map = {k: "F32" for k in rm.state_dict().keys()}
        p_f32 = estimate_quantized_plan(magi2_refiner_config(), "balanced", source_dtypes=f32_map)
        self.assertGreater(p_f32["core_gb"], p_bf16["core_gb"] + 2.0)

        # 7) R4-P2-02: Refiner window config strict validation + nested frame_receptive_field & full_attn_layers
        from magi2_fitq.config import Magi2RefinerWindowConfig
        with self.assertRaises(ValueError):
            Magi2RefinerWindowConfig(mode="block_grid", block_t_size=0)
        with self.assertRaises(ValueError):
            Magi2RefinerWindowConfig(mode="block_grid", block_h_radius=-1)
        rc_full = config_from_dict({
            "magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1, "local_attn_layers": [0, 1, 2, 3]},
            "evaluation_config": {
                "magi2_refiner_data_proxy_config": {
                    "frame_receptive_field": 11,
                    "attn_config": {"mode": "window", "window": {"level": "frame", "frame_receptive_field": 5, "full_attn_layers": [0, 3]}},
                }
            },
        })
        self.assertEqual(rc_full.frame_receptive_field, 5)
        self.assertEqual(rc_full.local_attn_layers, (1, 2))

        # 8) R4-P2-03: Fractional rot_in rejected by strict integer validator
        parent = torch.nn.Module()
        parent.lin = GroupedLinear(32, 32, num_modality=1, dtype=torch.float32)
        hw1, _, _ = _make_valid_synthetic_head_bank("fq4", num_experts=1, d_head=32, d_expert=16, layer_idx=0, head_idx=0, seed=3)
        with self.assertRaises(ValueError):
            _attach_fitq2_linear(parent, "lin", hw1.w13_streams[0], hw1.w13_s_row[0], {"code": "fq4", "unit": hw1.unit_w13, "rot_in": 32.5, "rot_out": 1}, hw1.w13_sign_in, None, interop, torch.device("cpu"))

        # 9) R4-P2-04: NaN and Inf FPS rejected BEFORE decode
        class _NeverCalledVAE:
            sample_rate = 44100
            downsampling_ratio = 2048
            latent_fps = 44100.0 / 2048.0
            def decode_video(self, *a, **kw):
                raise AssertionError("decode_video must not run with non-finite fps")
            def decode(self, *a, **kw):
                raise AssertionError("audio decode must not run with non-finite fps")

        for bad_fps in (float("nan"), float("inf"), -1.0):
            with self.assertRaises(ValueError):
                MAGI2AVDecode().decode({"video": torch.zeros(1), "audio": torch.zeros(1), "fps": bad_fps}, _NeverCalledVAE(), _NeverCalledVAE())

        # 10) R4-P2-07: Independent brute-force mask check for `block_scan` mode!
        torch.manual_seed(91)
        grid_s = (4, 2, 2)  # 4 blocks of (2, 2, 2) -> nt=2, nh=1, nw=1 -> 2 blocks, let's use bs=(1,2,2) -> 4 blocks!
        spec_sc = LocalAttnSpec(
            num_video_tokens=16, num_frames=4, mode="block_scan",
            grid_thw=grid_s, block_sizes=(1, 2, 2), win_size=2, valid_tokens=18,
        )
        qs, ks, vs = torch.randn(18, 2, 16), torch.randn(18, 1, 16), torch.randn(18, 1, 16)
        out_sc = _local_range_attention_sdpa(qs, ks, vs, 18, spec_sc)
        # Independent SandAI BlockLocalAttn windows for 4 blocks, win_size=2, left_width=1:
        # b=0 -> [0,2), b=1 -> [0,2), b=2 -> [1,3), b=3 -> [2,4)
        mask_sc = torch.zeros((18, 18), dtype=torch.bool)
        for b_i, (ws_i, we_i) in enumerate([(0, 2), (0, 2), (1, 3), (2, 4)]):
            mask_sc[b_i * 4 : (b_i + 1) * 4, ws_i * 4 : we_i * 4] = True
            mask_sc[b_i * 4 : (b_i + 1) * 4, 16:18] = True
        mask_sc[16:18, :18] = True
        out_sc_ref = torch.nn.functional.scaled_dot_product_attention(
            qs.transpose(0, 1).unsqueeze(0),
            ks.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            vs.repeat_interleave(2, dim=1).transpose(0, 1).unsqueeze(0),
            attn_mask=mask_sc.unsqueeze(0).unsqueeze(0),
        ).squeeze(0).transpose(0, 1)
        self.assertTrue(torch.allclose(out_sc, out_sc_ref, atol=1e-5))

    def test_astra_round5_all_p0_p1_p2_regressions(self):
        """R5-P0-01, R5-P1-01..03, and R5-P2-01..04 comprehensive adversarial regression suite."""
        from types import SimpleNamespace
        import os
        import shutil
        from magi2_fitq.quantizer.quantize_magi2 import (
            _remove_verified_owned_backup,
            _snapshot_verified_owned_checkpoint,
        )

        interop = get_fitq_interop()
        cfg = _mini_preview_config()
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        sd = src_model.state_dict()
        raw_hf: dict[str, torch.Tensor] = {}
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        for k, v in sd.items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        def _make_mock_enc(fill_val: int = 1):
            def _mock_enc(weight, code, **kw):
                spec = interop.spec._spec(code)
                n, k = int(weight.shape[0]), int(weight.shape[1])
                rot_in = int(kw.get("rot_in", 1))
                sign_in = kw.get("sign_in")
                if sign_in is None and rot_in > 1:
                    sign_in = make_head_shared_sign_in(0, 0, f"r5-{n}-{k}", k, rot_in, interop).view(torch.uint8)
                return SimpleNamespace(
                    streams=torch.full((n // 16, (k // 16) * spec.W), fill_val, dtype=torch.int32),
                    s_row=torch.full((n,), 0.1 * fill_val, dtype=torch.float32),
                    code=code,
                    unit=float(spec.default_unit),
                    rot_in=rot_in,
                    rot_out=int(kw.get("rot_out", 1)),
                    sign_in=sign_in,
                    sign_out=None,
                    sqnr_db=25.0,
                )
            return _mock_enc

        # 1) R5-P0-01: Canonical filename replacement, mid-quarantine race, in-place edit, & backup-root symlink/dir substitution!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src_dir / "model.safetensors"))
            out_dir = root / "out"

            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

            # 1a. Canonical filename replacement (new regular file replaces config.json right before quarantine rename!)
            snap_a = _snapshot_verified_owned_checkpoint(out_dir)
            bk_a = root / ".out.backup-test-a"
            os.rename(out_dir, bk_a)
            try:
                real_rename = os.rename
                swapped = {"done": False}

                def _swap_config_mid_quarantine(src_p, dst_p, *args, **kwargs):
                    if not swapped["done"] and src_p == "config.json" and "src_dir_fd" in kwargs:
                        swapped["done"] = True
                        tmp_rep = bk_a / ".tmp_rep"
                        tmp_rep.write_text("UNRELATED USER REPLACEMENT", encoding="utf-8")
                        real_rename(tmp_rep, bk_a / "config.json")
                    return real_rename(src_p, dst_p, *args, **kwargs)

                with patch("magi2_fitq.quantizer.quantize_magi2.os.rename", side_effect=_swap_config_mid_quarantine):
                    with self.assertLogs(level="WARNING"):
                        removed = _remove_verified_owned_backup(bk_a, snap_a)
                self.assertFalse(removed)
                self.assertTrue(swapped["done"])
                # Replacement file MUST survive intact and restored inside backup!
                self.assertEqual((bk_a / "config.json").read_text(encoding="utf-8"), "UNRELATED USER REPLACEMENT")
                # And no other canonical file was lost either (two-phase quarantine)!
                self.assertTrue((bk_a / CORE_SHARD_NAME).is_file())
            finally:
                assert snap_a is not None
                snap_a.close()
                shutil.rmtree(bk_a, ignore_errors=True)

            # 1b. Backup-root symlink substitution: backup replaced by symlink to victim dir -> victim untouched!
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            victim = root / "victim_dir"
            victim.mkdir()
            (victim / "config.json").write_text("VICTIM DATA", encoding="utf-8")
            snap_b = _snapshot_verified_owned_checkpoint(out_dir)
            bk_real = root / ".out.backup-real"
            bk_sym = root / ".out.backup-sym"
            os.rename(out_dir, bk_real)
            os.symlink(victim, bk_sym)
            try:
                with self.assertLogs(level="WARNING"):
                    removed_sym = _remove_verified_owned_backup(bk_sym, snap_b)
                self.assertFalse(removed_sym)
                self.assertEqual((victim / "config.json").read_text(encoding="utf-8"), "VICTIM DATA")
                # Also backup-root directory substitution (different regular dir with same filename)
                other_dir = root / ".out.backup-other"
                other_dir.mkdir()
                (other_dir / "config.json").write_text("OTHER DIR DATA", encoding="utf-8")
                with self.assertLogs(level="WARNING"):
                    removed_other = _remove_verified_owned_backup(other_dir, snap_b)
                self.assertFalse(removed_other)
                self.assertEqual((other_dir / "config.json").read_text(encoding="utf-8"), "OTHER DIR DATA")
            finally:
                assert snap_b is not None
                snap_b.close()
                bk_sym.unlink(missing_ok=True)
                shutil.rmtree(bk_real, ignore_errors=True)
                shutil.rmtree(root / ".out.backup-other", ignore_errors=True)

            # 1c. keep_backup=True preserves displaced backup intact on overwrite
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src_dir, out_dir, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
                quantize_magi2_checkpoint(
                    src_dir, out_dir, preset_name="compact", compute_device="cpu",
                    _allow_cpu_encoder=True, overwrite=True, keep_backup=True, interop=interop,
                )
            kept = [p for p in root.iterdir() if p.name.startswith(".out.backup-")]
            self.assertEqual(len(kept), 1)
            self.assertEqual(json.loads((kept[0] / MANIFEST_NAME).read_text(encoding="utf-8"))["quant_summary"]["preset"], "balanced")

        # 2) R5-P1-01: Equal-length mismatched tokenizations MUST NOT use mismatched HF offset_mapping!
        class _MismatchedEqualLenTok:
            """HF tokenizer produces [BOS=1, Figure=10, EOS=2] (len 3), while encoded_tokens is [Figure=10, EOS=2, PAD=0] (len 3)."""
            def __call__(self, texts, return_offsets_mapping=True, truncation=False):
                t = texts[0]
                s = t.find("<Figure 1>")
                e = s + len("<Figure 1>")
                return {
                    "input_ids": [[1, 10, 2]],
                    "offset_mapping": [[(0, 0), (s, e), (0, 0)]],
                }

            def encode(self, text, add_special_tokens=False):
                return [10] if text == "<Figure 1>" else [99]

        feat3 = torch.tensor([[100.0, 1.0], [200.0, 2.0], [300.0, 3.0]], dtype=torch.float32)
        # Encoded conditioning actually has Figure at index 0 (not index 1)!
        tok_eq_mismatch = extract_preview_figure_special_tokens(
            "<Figure 1>", feat3, 1, tokenizer=_MismatchedEqualLenTok(), encoded_tokens={"qwen": [[(10, 1.0), (2, 1.0), (0, 1.0)]]}
        )
        self.assertTrue(torch.allclose(tok_eq_mismatch[0][0], feat3[0], atol=1e-6))
        # When encoded_tokens matches HF input_ids exactly, offset_mapping selects index 1!
        tok_eq_match = extract_preview_figure_special_tokens(
            "<Figure 1>", feat3, 1, tokenizer=_MismatchedEqualLenTok(), encoded_tokens={"qwen": [[(1, 1.0), (10, 1.0), (2, 1.0)]]}
        )
        self.assertTrue(torch.allclose(tok_eq_match[0][0], feat3[1], atol=1e-6))
        # Ambiguous repeated Figure token with mismatched HF input_ids MUST raise ValueError!
        with self.assertRaises(ValueError):
            extract_preview_figure_special_tokens(
                "<Figure 1>", feat3, 1, tokenizer=_MismatchedEqualLenTok(), encoded_tokens={"qwen": [[(10, 1.0), (10, 1.0), (0, 1.0)]]}
            )
        # Mismatched encoded_tokens length vs text_feature MUST raise ValueError!
        with self.assertRaises(ValueError):
            extract_preview_figure_special_tokens(
                "<Figure 1>", feat3, 1, tokenizer=_MismatchedEqualLenTok(), encoded_tokens={"qwen": [[(10, 1.0), (2, 1.0)]]}
            )

        # 3) R5-P1-02: NVMe streaming binds to immutable Checkpoint A across disk replacement + blocks concurrent overwrite!
        cfg_2moe = Magi2Config(
            variant="preview",
            num_layers=4,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 3),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=2),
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
                split_merge_intermediate_size=None,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m2 = Magi2Transformer(cfg_2moe, allocate_dense_experts=True, dtype=torch.float32)
            raw_hf2: dict[str, torch.Tensor] = {}
            for k, v in m2.state_dict().items():
                if k.endswith(".mlp.moe_mlp.W_gate_up"):
                    pref = k[: -len("W_gate_up")]
                    g, u = v.chunk(2, dim=1)
                    raw_hf2[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                    raw_hf2[pref + "W_up"] = u.transpose(-1, -2).contiguous()
                elif k.endswith(".mlp.moe_mlp.W_down"):
                    raw_hf2[k] = v.transpose(-1, -2).contiguous()
                elif k.endswith(".attention.sinks"):
                    raw_hf2[k] = v.unsqueeze(0).contiguous()
                elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                    raw_hf2[k] = torch.zeros_like(v)
                    raw_hf2[k + "_ema"] = v.clone()
                else:
                    mapped = k
                    for canon_s, hf_s in reverse_renames.items():
                        if k.endswith("." + canon_s):
                            mapped = k[: -len(canon_s)] + hf_s
                            break
                    raw_hf2[mapped] = v.contiguous()
            src2 = root / "src2"
            src2.mkdir()
            (src2 / "config.json").write_text(json.dumps(cfg_2moe.to_dict()), encoding="utf-8")
            save_file(raw_hf2, str(src2 / "model.safetensors"))

            ckpt_a = root / "live_ckpt"
            ckpt_b = root / "ckpt_b"
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src2, ckpt_a, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(2)):
                quantize_magi2_checkpoint(src2, ckpt_b, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

            handle = load_magi2_fitq2_checkpoint(
                ckpt_a, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=True, interop=interop
            )
            try:
                assert handle.streamer is not None
                # 3a. Concurrent quantizer overwrite targeting live checkpoint MUST fail fast with BlockingIOError!
                with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(2)):
                    with self.assertRaises(BlockingIOError):
                        quantize_magi2_checkpoint(
                            src2, ckpt_a, preset_name="compact", compute_device="cpu",
                            _allow_cpu_encoder=True, overwrite=True, interop=interop,
                        )
                # 3b. Acquire layer 1 -> externally replace entire directory ckpt_a with ckpt_b -> acquire layer 2!
                with handle.streamer.acquire_layer(1) as bank1:
                    self.assertTrue(torch.all(bank1.heads[0].w13_streams == 1))
                # External directory replacement bypassing locks!
                displaced = root / "old_a"
                os.rename(ckpt_a, displaced)
                os.rename(ckpt_b, ckpt_a)
                # Layer 2 MUST still read Checkpoint A's exact pinned inode (stream fill == 1, NOT 2)!
                with handle.streamer.acquire_layer(2) as bank2:
                    self.assertTrue(torch.all(bank2.heads[0].w13_streams == 1))
            finally:
                handle.close()

            # 3c. In-place mutation of a pinned shard raises RuntimeError!
            handle2 = load_magi2_fitq2_checkpoint(
                ckpt_a, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, interop=interop
            )
            try:
                assert handle2.streamer is not None
                with open(ckpt_a / "moe_layer_02.safetensors", "r+b") as fh:
                    fh.truncate(16)
                with self.assertRaises(RuntimeError):
                    with handle2.streamer.acquire_layer(2):
                        pass
            finally:
                handle2.close()

        # 4) R5-P1-03: Explicit dense Refiner attention MUST produce local_attn_layers=() and dense layers!
        dense_ref_nested = config_from_dict({
            "magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
            "evaluation_config": {"magi2_refiner_data_proxy_config": {"attn_config": {"mode": "dense"}}},
        })
        self.assertEqual(dense_ref_nested.local_attn_layers, ())
        self.assertEqual(dense_ref_nested.mm_layers, (0, 3))
        m_dense_ref = Magi2Transformer(dense_ref_nested, allocate_dense_experts=False, dtype=torch.float32)
        self.assertTrue(all(not layer.attention.use_local_attn for layer in m_dense_ref.block.layers))

        dense_ref_standalone = config_from_dict({
            "num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1,
            "attn_config": {"mode": "dense"},
        })
        self.assertEqual(dense_ref_standalone.local_attn_layers, ())

        # Absent attn_config derives local_attn_layers from ACTUAL num_layers (0..3, NOT 0..29!)
        default_4l_ref = config_from_dict({
            "magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
        })
        self.assertEqual(default_4l_ref.local_attn_layers, (0, 1, 2, 3))
        # Out-of-range layer index rejected!
        with self.assertRaises(ValueError):
            config_from_dict({
                "magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1, "local_attn_layers": [0, 9]},
            })

        # 5) R5-P2-01: Config parsing rejects bool / float coercion in window, receptive field, and layer indices!
        for bad_cfg in (
            {"magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
             "evaluation_config": {"magi2_refiner_data_proxy_config": {"attn_config": {"mode": "window", "block_t_size": True}}}},
            {"magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
             "evaluation_config": {"magi2_refiner_data_proxy_config": {"attn_config": {"mode": "window", "win_size": 2.9}}}},
            {"magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
             "evaluation_config": {"magi2_refiner_data_proxy_config": {"frame_receptive_field": 3.5}}},
            {"magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1, "local_attn_layers": [0, 1.5]}},
            {"magi2_refiner_arch_config": {"num_layers": 4, "hidden_size": 32, "head_dim": 16, "num_query_groups": 1},
             "evaluation_config": {"magi2_refiner_data_proxy_config": {"attn_config": {"mode": "window", "window": {"full_attn_layers": [True]}}}}},
        ):
            with self.assertRaises(ValueError):
                config_from_dict(bad_cfg)

        # 6) R5-P2-02: Manifest integer fields reject float / bool coercion (layer_idx=1.9, bytes=12.5, total_bytes=True)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bad_man_int"
            ckpt.mkdir()
            cp = ckpt / CORE_SHARD_NAME
            save_file({"a": torch.zeros(2)}, str(cp))
            c_sz = cp.stat().st_size
            cm = {"file": CORE_SHARD_NAME, "bytes": c_sz, "sha256": sha256_file(cp)}
            heads = [_make_valid_synthetic_head_bank("fq3", num_experts=4, d_head=16, d_expert=16, layer_idx=1, head_idx=h, seed=h)[0] for h in range(2)]
            mm = write_moe_layer_shard(ckpt, 1, heads, num_experts=4, d_head=16, d_expert=16)
            write_manifest(ckpt, cfg, cm, [mm])
            man_p = ckpt / MANIFEST_NAME
            orig_doc = json.loads(man_p.read_text(encoding="utf-8"))
            # Fractional layer_idx
            d1 = json.loads(json.dumps(orig_doc))
            d1["moe_shards"][0]["layer_idx"] = 1.9
            man_p.write_text(json.dumps(d1), encoding="utf-8")
            self.assertFalse(verify_manifest(ckpt, verify_hashes=False)["ok"])
            # Fractional shard bytes
            d2 = json.loads(json.dumps(orig_doc))
            d2["core_shard"]["bytes"] = float(c_sz) + 0.5
            man_p.write_text(json.dumps(d2), encoding="utf-8")
            self.assertFalse(verify_manifest(ckpt, verify_hashes=False)["ok"])
            # Bool total_bytes
            d3 = json.loads(json.dumps(orig_doc))
            d3["total_bytes"] = True
            man_p.write_text(json.dumps(d3), encoding="utf-8")
            self.assertFalse(verify_manifest(ckpt, verify_hashes=False)["ok"])

        # 7) R5-P2-03: Source-aware RAM planning accounts for FP32/FP64 routed experts & Preview split temporaries!
        flag_cfg = magi2_flagship_config()
        pref2 = "block.layers.2.mlp.moe_mlp."
        p_exp_bf16 = estimate_quantized_plan(flag_cfg, "balanced", source_dtypes={pref2 + "W_gate_up": "BF16", pref2 + "W_down": "BF16"})
        p_exp_f32 = estimate_quantized_plan(flag_cfg, "balanced", source_dtypes={pref2 + "W_gate_up": "F32", pref2 + "W_down": "F32"})
        p_exp_f64 = estimate_quantized_plan(flag_cfg, "balanced", source_dtypes={pref2 + "W_gate_up": "F64", pref2 + "W_down": "F64"})
        self.assertGreater(p_exp_f32["quant_rtn_ram_gb_est"], p_exp_bf16["quant_rtn_ram_gb_est"] + 1.2)
        self.assertGreater(p_exp_f64["quant_rtn_ram_gb_est"], p_exp_f32["quant_rtn_ram_gb_est"] + 2.5)
        prev_cfg = magi2_preview_config()
        p_prev_split = estimate_quantized_plan(
            prev_cfg, "balanced",
            source_dtypes={pref2 + "W_gate": "F32", pref2 + "W_up": "F32", pref2 + "W_down": "F32"},
        )
        p_prev_bf16 = estimate_quantized_plan(
            prev_cfg, "balanced",
            source_dtypes={pref2 + "W_gate": "BF16", pref2 + "W_up": "BF16", pref2 + "W_down": "BF16"},
        )
        self.assertGreater(p_prev_split["quant_rtn_ram_gb_est"], p_prev_bf16["quant_rtn_ram_gb_est"] + 0.5)

        # 8) R5-P2-04: Audio VAE constructors & MAGI2AVDecode reject zero/non-positive sample_rate & downsampling_ratio BEFORE decode!
        from magi2_fitq.model.audio_vae import Magi2AudioVAE, StableAudioOpenVAE
        with self.assertRaises(ValueError):
            StableAudioOpenVAE(sample_rate=0, strides=(2, 2))
        with self.assertRaises(ValueError):
            StableAudioOpenVAE(sample_rate=44100, strides=(0, 2))
        with self.assertRaises(ValueError):
            Magi2AudioVAE("stable_audio_open", torch.nn.Identity(), sample_rate=0, downsampling_ratio=1024)
        with self.assertRaises(ValueError):
            Magi2AudioVAE("stable_audio_open", torch.nn.Identity(), sample_rate=44100, downsampling_ratio=0)

        class _NeverRunVid:
            def decode_video(self, *a, **kw):
                raise AssertionError("video decode must not run with invalid audio_vae rate")

        class _BadZeroSRAudioVAE:
            sample_rate = 0
            downsampling_ratio = 1024
            latent_fps = 0.0
            def decode(self, *a, **kw):
                raise AssertionError("audio decode must not run with zero sample_rate")

        class _BadZeroDSAudioVAE:
            sample_rate = 44100
            downsampling_ratio = 0
            @property
            def latent_fps(self):
                return self.sample_rate / self.downsampling_ratio
            def decode(self, *a, **kw):
                raise AssertionError("audio decode must not run with zero downsampling_ratio")

        for bad_avae in (_BadZeroSRAudioVAE(), _BadZeroDSAudioVAE()):
            with self.assertRaises(ValueError):
                MAGI2AVDecode().decode({"video": torch.zeros(1), "audio": torch.zeros(1), "fps": 25.0}, _NeverRunVid(), bad_avae)

    def test_astra_round6_all_p0_p1_p2_regressions(self):
        """R6-P0-01, R6-P1-01..03, and R6-P2-01..04 comprehensive adversarial regression suite."""
        from types import SimpleNamespace
        import os
        import shutil
        from magi2_fitq.quantizer.quantize_magi2 import (
            _remove_verified_owned_backup,
            _snapshot_verified_owned_checkpoint,
        )

        interop = get_fitq_interop()
        cfg_2moe = Magi2Config(
            variant="preview",
            num_layers=4,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 3),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=2),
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
                split_merge_intermediate_size=None,
            ),
        )
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        m2 = Magi2Transformer(cfg_2moe, allocate_dense_experts=True, dtype=torch.float32)
        raw_hf: dict[str, torch.Tensor] = {}
        for k, v in m2.state_dict().items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        def _make_mock_enc(fill_val: int = 1):
            def _mock_enc(weight, code, **kw):
                spec = interop.spec._spec(code)
                n, k = int(weight.shape[0]), int(weight.shape[1])
                rot_in = int(kw.get("rot_in", 1))
                sign_in = kw.get("sign_in")
                if sign_in is None and rot_in > 1:
                    sign_in = make_head_shared_sign_in(0, 0, f"r6-{n}-{k}", k, rot_in, interop).view(torch.uint8)
                return SimpleNamespace(
                    streams=torch.full((n // 16, (k // 16) * spec.W), fill_val, dtype=torch.int32),
                    s_row=torch.full((n,), 0.1 * fill_val, dtype=torch.float32),
                    code=code,
                    unit=float(spec.default_unit),
                    rot_in=rot_in,
                    rot_out=int(kw.get("rot_out", 1)),
                    sign_in=sign_in,
                    sign_out=None,
                    sqnr_db=25.0,
                )
            return _mock_enc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(cfg_2moe.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src / "model.safetensors"))

            ckpt_a = root / "ckpt_a"
            ckpt_b = root / "ckpt_b"
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src, ckpt_a, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(2)):
                quantize_magi2_checkpoint(src, ckpt_b, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

            # 1) R6-P0-01: Descriptor-first snapshot rejects substituted directory with only unrelated config.json
            #    AND rejects same-size tampered shard (SHA-256 mismatch on pinned fd)!
            fake_dir = root / "fake_only_cfg"
            fake_dir.mkdir()
            (fake_dir / "config.json").write_text("USER CONFIG DATA", encoding="utf-8")
            with self.assertRaises(ValueError):
                _snapshot_verified_owned_checkpoint(fake_dir)

            tampered_dir = root / "tampered_ckpt"
            shutil.copytree(ckpt_a, tampered_dir)
            # Same-size byte flip in core.safetensors -> SHA-256 verification on pinned fd MUST reject!
            core_p = tampered_dir / CORE_SHARD_NAME
            raw_b = bytearray(core_p.read_bytes())
            raw_b[-1] ^= 0xFF
            core_p.write_bytes(bytes(raw_b))
            with self.assertRaises(ValueError):
                _snapshot_verified_owned_checkpoint(tampered_dir)

            # 2) R6-P2-02: Final backup-root os.stat raising OSError restores ALL quarantined files cleanly!
            bk_err = root / ".bk_err"
            shutil.copytree(ckpt_a, bk_err)
            snap_err = _snapshot_verified_owned_checkpoint(bk_err)
            assert snap_err is not None
            try:
                real_stat = os.stat
                stat_calls = {"bk_name": 0}

                def _fail_final_backup_stat(p, *args, **kwargs):
                    if p == bk_err.name and "dir_fd" in kwargs:
                        stat_calls["bk_name"] += 1
                        if stat_calls["bk_name"] >= 2:
                            raise OSError("simulated final stat failure before Phase 2")
                    return real_stat(p, *args, **kwargs)

                with patch("magi2_fitq.quantizer.quantize_magi2.os.stat", side_effect=_fail_final_backup_stat):
                    with self.assertLogs(level="WARNING"):
                        ok_rm = _remove_verified_owned_backup(bk_err, snap_err)
                self.assertFalse(ok_rm)
                self.assertGreaterEqual(stat_calls["bk_name"], 2)
                # Every canonical file MUST be restored back to bk_err and quarantine dir removed!
                self.assertTrue((bk_err / MANIFEST_NAME).is_file())
                self.assertTrue((bk_err / "config.json").is_file())
                self.assertTrue((bk_err / CORE_SHARD_NAME).is_file())
                self.assertTrue((bk_err / "moe_layer_01.safetensors").is_file())
                self.assertTrue((bk_err / "moe_layer_02.safetensors").is_file())
                self.assertEqual([p for p in root.iterdir() if ".quarantine-" in p.name], [])
            finally:
                snap_err.close()

            # 3) R6-P1-02: Directory replacement DURING initial loading MUST keep core & ALL MoE shards on Generation A!
            live_dir = root / "live_init_swap"
            shutil.copytree(ckpt_a, live_dir)
            real_open = os.open
            swapped_init = {"done": False}
            displaced_a = root / "displaced_init_a"

            def _swap_dir_right_after_dirfd_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if not swapped_init["done"] and Path(str(path)) == live_dir.resolve() and (flags & os.O_DIRECTORY):
                    swapped_init["done"] = True
                    os.rename(live_dir, displaced_a)
                    shutil.copytree(ckpt_b, live_dir)
                return fd

            with patch("magi2_fitq.loader.model_loader.os.open", side_effect=_swap_dir_right_after_dirfd_open):
                handle_a = load_magi2_fitq2_checkpoint(
                    live_dir, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=True, interop=interop
                )
            try:
                self.assertTrue(swapped_init["done"])
                assert handle_a.streamer is not None
                # Both layer 1 and layer 2 MUST come from Generation A (fill == 1), NOT Generation B (fill == 2)!
                with handle_a.streamer.acquire_layer(1) as b1:
                    self.assertTrue(torch.all(b1.heads[0].w13_streams == 1))
                with handle_a.streamer.acquire_layer(2) as b2:
                    self.assertTrue(torch.all(b2.heads[0].w13_streams == 1))
            finally:
                handle_a.close()

            # 4) R6-P1-03: Same-size in-place shard mutation WITH restored st_mtime_ns MUST be detected!
            mut_dir = root / "mut_same_size"
            shutil.copytree(ckpt_a, mut_dir)
            for verify_h in (False, True):
                h_mut = load_magi2_fitq2_checkpoint(
                    mut_dir, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=verify_h, interop=interop
                )
                try:
                    assert h_mut.streamer is not None
                    shard2 = mut_dir / "moe_layer_02.safetensors"
                    st_orig = shard2.stat()
                    with open(shard2, "r+b") as fh:
                        fh.seek(st_orig.st_size - 1)
                        b_last = fh.read(1)
                        fh.seek(st_orig.st_size - 1)
                        fh.write(bytes([b_last[0] ^ 0x01]))
                    # Restore exact original atime/mtime! Kernel still advances st_ctime_ns (and SHA-256 changes)!
                    os.utime(shard2, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
                    with self.assertRaises(RuntimeError):
                        with h_mut.streamer.acquire_layer(2):
                            pass
                finally:
                    h_mut.close()
                # Restore clean copy for second iteration
                shutil.rmtree(mut_dir)
                shutil.copytree(ckpt_a, mut_dir)

            # 5) R6-P2-01: Duplicate MoE layer indices rejected by config AND streamer with zero leaked fds!
            with self.assertRaises(ValueError):
                Magi2Config(
                    variant="preview", num_layers=4, hidden_size=32, head_dim=16, num_heads_q=2, num_heads_kv=1,
                    moe=Magi2MoEConfig(enabled=True, num_experts=4, top_k=2, num_heads=2, moe_layers=(1, 1)),
                )
            proc_fd_dir = Path("/proc/self/fd")
            fd_before = len(list(proc_fd_dir.iterdir())) if proc_fd_dir.is_dir() else None
            with self.assertRaises(ValueError):
                Magi2MoELayerStreamer(ckpt_a, (1, 1), num_heads=2, mode="nvme_streaming", interop=interop)
            if fd_before is not None:
                self.assertEqual(len(list(proc_fd_dir.iterdir())), fd_before)

        # 6) R6-P1-01: Matching batched HF `input_ids=[[1, 10, 2]]` succeeds WITHOUT `encode()` subsequence fallback!
        #    And multi-chunk `encoded_tokens` MUST raise ValueError (never silently fall back to length-only offsets)!
        class _BatchedHFNoEncode:
            def __call__(self, texts, return_offsets_mapping=True, truncation=False):
                t = texts[0]
                s = t.find("<Figure 1>")
                e = s + len("<Figure 1>")
                return {"input_ids": [[1, 10, 2]], "offset_mapping": [[(0, 0), (s, e), (0, 0)]]}

            def encode(self, *a, **kw):
                raise AssertionError("subsequence fallback must not be needed when batched HF input_ids matches!")

        feat3 = torch.tensor([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]], dtype=torch.float32)
        res_batch = extract_preview_figure_special_tokens(
            "<Figure 1>", feat3, 1, tokenizer=_BatchedHFNoEncode(), encoded_tokens={"qwen": [[(1, 1.0), (10, 1.0), (2, 1.0)]]}
        )
        self.assertTrue(torch.allclose(res_batch[0][0], feat3[1], atol=1e-6))
        # Multi-chunk ComfyUI tokens supplied -> MUST raise ValueError!
        with self.assertRaises(ValueError):
            extract_preview_figure_special_tokens(
                "<Figure 1>", feat3, 1, tokenizer=_BatchedHFNoEncode(),
                encoded_tokens={"qwen": [[(1, 1.0), (10, 1.0)], [(2, 1.0)]]},
            )

        # 7) R6-P2-03: Mixed BF16 + F16 split-expert promotion budgets FP32 (4 bytes) for concatenated W_gate_up!
        prev_full = magi2_preview_config()
        pref2 = "block.layers.2.mlp.moe_mlp."
        p_pure_bf16 = estimate_quantized_plan(
            prev_full, "balanced",
            source_dtypes={pref2 + "W_gate": "BF16", pref2 + "W_up": "BF16", pref2 + "W_down": "BF16"},
        )
        p_mixed_bf16_f16 = estimate_quantized_plan(
            prev_full, "balanced",
            source_dtypes={pref2 + "W_gate": "BF16", pref2 + "W_up": "F16", pref2 + "W_down": "BF16"},
        )
        self.assertGreater(p_mixed_bf16_f16["quant_rtn_ram_gb_est"], p_pure_bf16["quant_rtn_ram_gb_est"] + 0.25)

        # 8) R6-P2-04: Fractional Audio VAE rates rejected at MAGI2AVDecode boundary BEFORE either decoder runs!
        class _NeverRunVid6:
            def decode_video(self, *a, **kw):
                raise AssertionError("video decode must not run with fractional audio_vae rate")

        class _FracSRAudioVAE:
            sample_rate = 44100.9
            downsampling_ratio = 1024
            latent_fps = 44100.9 / 1024.0
            def decode(self, *a, **kw):
                raise AssertionError("audio decode must not run with fractional sample_rate")

        class _FracDSAudioVAE:
            sample_rate = 44100
            downsampling_ratio = 1024.5
            latent_fps = 44100.0 / 1024.5
            def decode(self, *a, **kw):
                raise AssertionError("audio decode must not run with fractional downsampling_ratio")

        for frac_vae in (_FracSRAudioVAE(), _FracDSAudioVAE()):
            with self.assertRaises(ValueError):
                MAGI2AVDecode().decode({"video": torch.zeros(1), "audio": torch.zeros(1), "fps": 25.0}, _NeverRunVid6(), frac_vae)

    def test_astra_round7_all_p1_p2_regressions(self):
        """R7-P1-01, R7-P1-02, and R7-P2-01 regression suite."""
        from types import SimpleNamespace
        import os
        import shutil
        from magi2_fitq.loader.nvme_streamer import _read_heads_eager_evict

        interop = get_fitq_interop()
        cfg_2moe = Magi2Config(
            variant="preview",
            num_layers=4,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 3),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=2),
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
                split_merge_intermediate_size=None,
            ),
        )
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        m2 = Magi2Transformer(cfg_2moe, allocate_dense_experts=True, dtype=torch.float32)
        raw_hf: dict[str, torch.Tensor] = {}
        for k, v in m2.state_dict().items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        def _make_mock_enc(fill_val: int):
            def _mock_enc(weight, code, **kw):
                spec = interop.spec._spec(code)
                n, k = int(weight.shape[0]), int(weight.shape[1])
                rot_in = int(kw.get("rot_in", 1))
                sign_in = kw.get("sign_in")
                if sign_in is None and rot_in > 1:
                    sign_in = make_head_shared_sign_in(0, 0, f"r7-{n}-{k}", k, rot_in, interop).view(torch.uint8)
                return SimpleNamespace(
                    streams=torch.full((n // 16, (k // 16) * spec.W), fill_val, dtype=torch.int32),
                    s_row=torch.full((n,), 0.1 * fill_val, dtype=torch.float32),
                    code=code,
                    unit=float(spec.default_unit),
                    rot_in=rot_in,
                    rot_out=int(kw.get("rot_out", 1)),
                    sign_in=sign_in,
                    sign_out=None,
                    sqnr_db=25.0,
                )
            return _mock_enc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(cfg_2moe.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src / "model.safetensors"))

            ckpt_a = root / "ckpt_a"
            ckpt_b = root / "ckpt_b"
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src, ckpt_a, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(2)):
                quantize_magi2_checkpoint(src, ckpt_b, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

            # 1) R7-P1-01: Missing MoE shard in Generation A MUST fail closed immediately (even if Generation B
            #    replaces directory right after dir_fd open — zero pathname fallback mixing!).
            incomplete_a = root / "incomplete_a"
            shutil.copytree(ckpt_a, incomplete_a)
            (incomplete_a / "moe_layer_02.safetensors").unlink()
            real_open = os.open
            swapped_inc = {"done": False}

            def _swap_incomplete_to_b(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if not swapped_inc["done"] and Path(str(path)) == incomplete_a.resolve() and (flags & os.O_DIRECTORY):
                    swapped_inc["done"] = True
                    os.rename(incomplete_a, root / "old_incomplete_a")
                    shutil.copytree(ckpt_b, incomplete_a)
                return fd

            with patch("magi2_fitq.loader.model_loader.os.open", side_effect=_swap_incomplete_to_b):
                with self.assertRaises(FileNotFoundError):
                    load_magi2_fitq2_checkpoint(
                        incomplete_a, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=False, interop=interop
                    )
            self.assertTrue(swapped_inc["done"])

            # Also verify `verify_manifest(..., require_pinned=True)` refuses pathname fallback when pinned_fd is None.
            rep_req = verify_manifest(ckpt_a, verify_hashes=False, pinned_core_fd=None, require_pinned=True)
            self.assertFalse(rep_req["ok"])
            self.assertTrue(any("missing pinned descriptor" in e for e in rep_req["errors"]))

            # 2) R7-P1-02: Non-pread fallback reader `_read_heads_eager_evict` enforces SHA-256 on exact consumed bytes!
            shard1 = ckpt_a / "moe_layer_01.safetensors"
            good_sha = sha256_file(shard1)
            heads_ok = _read_heads_eager_evict(
                shard1, 1, 2, expected_sha256=good_sha, expected_num_experts=4, expected_d_head=16, expected_d_expert=16
            )
            self.assertEqual(len(heads_ok), 2)
            # Tamper byte in a copy (restoring mtime too) -> non-pread fallback MUST raise RuntimeError!
            tampered_s1 = root / "tampered_moe_01.safetensors"
            shutil.copy2(shard1, tampered_s1)
            st_t = tampered_s1.stat()
            raw_t = bytearray(tampered_s1.read_bytes())
            raw_t[-1] ^= 0xFF
            tampered_s1.write_bytes(bytes(raw_t))
            os.utime(tampered_s1, ns=(st_t.st_atime_ns, st_t.st_mtime_ns))
            with self.assertRaises(RuntimeError):
                _read_heads_eager_evict(
                    tampered_s1, 1, 2, expected_sha256=good_sha, expected_num_experts=4, expected_d_head=16, expected_d_expert=16
                )
            # And through Magi2MoELayerStreamer non-pread fallback path with expected_shard_sha256:
            s_fb = Magi2MoELayerStreamer(
                ckpt_a, (1,), num_heads=2, mode="nvme_streaming",
                verified_shard_paths={1: tampered_s1},
                expected_shard_sha256={1: good_sha},
                expected_num_experts=4, expected_d_head=16, expected_d_expert=16, interop=interop,
            )
            try:
                # Force fallback reader by clearing pinned fds cleanly (closing them first)
                for fd_i in list(s_fb._shard_fds.values()):
                    os.close(fd_i)
                s_fb._shard_fds.clear()
                with self.assertRaises(RuntimeError):
                    with s_fb.acquire_layer(1):
                        pass
            finally:
                s_fb.close()

            # 3) R7-P2-01: Incomplete `pinned_shard_fds` fails immediately before opening anything with zero fd leak!
            fd_only_1 = os.open(str(ckpt_a / "moe_layer_01.safetensors"), os.O_RDONLY)
            try:
                proc_fd_dir = Path("/proc/self/fd")
                fd_before = len(list(proc_fd_dir.iterdir())) if proc_fd_dir.is_dir() else None
                with self.assertRaises(ValueError):
                    Magi2MoELayerStreamer(
                        ckpt_a, (1, 2), num_heads=2, mode="nvme_streaming",
                        pinned_shard_fds={1: fd_only_1}, interop=interop,
                    )
                if fd_before is not None:
                    self.assertEqual(len(list(proc_fd_dir.iterdir())), fd_before)
            finally:
                os.close(fd_only_1)

    def test_astra_round8_final_p1_regressions(self):
        """R8-P1-01, R8-P1-02, plus missing-core, resident fallback hash check, and partial internal fd cleanup."""
        from types import SimpleNamespace
        import os
        import shutil
        import magi2_fitq.loader.model_loader as ml_mod

        interop = get_fitq_interop()
        cfg_2moe = Magi2Config(
            variant="preview",
            num_layers=4,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 3),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=2),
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
                split_merge_intermediate_size=None,
            ),
        )
        reverse_renames = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        m2 = Magi2Transformer(cfg_2moe, allocate_dense_experts=True, dtype=torch.float32)
        raw_hf: dict[str, torch.Tensor] = {}
        for k, v in m2.state_dict().items():
            if k.endswith(".mlp.moe_mlp.W_gate_up"):
                pref = k[: -len("W_gate_up")]
                g, u = v.chunk(2, dim=1)
                raw_hf[pref + "W_gate"] = g.transpose(-1, -2).contiguous()
                raw_hf[pref + "W_up"] = u.transpose(-1, -2).contiguous()
            elif k.endswith(".mlp.moe_mlp.W_down"):
                raw_hf[k] = v.transpose(-1, -2).contiguous()
            elif k.endswith(".attention.sinks"):
                raw_hf[k] = v.unsqueeze(0).contiguous()
            elif k.endswith(".mlp.moe_mlp.router.expert_bias"):
                raw_hf[k] = torch.zeros_like(v)
                raw_hf[k + "_ema"] = v.clone()
            else:
                mapped = k
                for canon_s, hf_s in reverse_renames.items():
                    if k.endswith("." + canon_s):
                        mapped = k[: -len(canon_s)] + hf_s
                        break
                raw_hf[mapped] = v.contiguous()

        def _make_mock_enc(fill_val: int):
            def _mock_enc(weight, code, **kw):
                spec = interop.spec._spec(code)
                n, k = int(weight.shape[0]), int(weight.shape[1])
                rot_in = int(kw.get("rot_in", 1))
                sign_in = kw.get("sign_in")
                if sign_in is None and rot_in > 1:
                    sign_in = make_head_shared_sign_in(0, 0, f"r8-{n}-{k}", k, rot_in, interop).view(torch.uint8)
                return SimpleNamespace(
                    streams=torch.full((n // 16, (k // 16) * spec.W), fill_val, dtype=torch.int32),
                    s_row=torch.full((n,), 0.1 * fill_val, dtype=torch.float32),
                    code=code,
                    unit=float(spec.default_unit),
                    rot_in=rot_in,
                    rot_out=int(kw.get("rot_out", 1)),
                    sign_in=sign_in,
                    sign_out=None,
                    sqnr_db=25.0,
                )
            return _mock_enc

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(cfg_2moe.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src / "model.safetensors"))

            ckpt_a = root / "ckpt_a"
            with patch.object(interop.encoder, "quantize_matrix", side_effect=_make_mock_enc(1)):
                quantize_magi2_checkpoint(src, ckpt_a, preset_name="balanced", compute_device="cpu", _allow_cpu_encoder=True, interop=interop)

            # 1) R8-P1-01: Non-pread core verification rejects core tampered between verify_manifest and core load!
            nonpread_dir = root / "nonpread_core_tamper"
            shutil.copytree(ckpt_a, nonpread_dir)
            real_verify = ml_mod.verify_manifest
            tampered_after_verify = {"done": False}

            def _tamper_core_right_after_verify(*args, **kwargs):
                res = real_verify(*args, **kwargs)
                if not tampered_after_verify["done"]:
                    tampered_after_verify["done"] = True
                    cp = nonpread_dir / CORE_SHARD_NAME
                    b = bytearray(cp.read_bytes())
                    b[-1] ^= 0xFF
                    cp.write_bytes(bytes(b))
                return res

            with patch.object(ml_mod, "_SUPPORTS_PREAD", False), patch.object(ml_mod, "_SUPPORTS_DIRFD_OPEN", False):
                # Clean non-pread verified load succeeds
                h_ok = load_magi2_fitq2_checkpoint(
                    ckpt_a, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=True, interop=interop
                )
                h_ok.close()
                # Tampered core between verify_manifest and load MUST raise RuntimeError!
                with patch.object(ml_mod, "verify_manifest", side_effect=_tamper_core_right_after_verify):
                    with self.assertRaises(RuntimeError):
                        load_magi2_fitq2_checkpoint(
                            nonpread_dir, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=True, interop=interop
                        )
            self.assertTrue(tampered_after_verify["done"])

            # 2) R8-P1-02: Non-dirfd path reads manifest ONCE and never re-reads mutated disk manifest for expected_moe_sha256!
            single_man_dir = root / "single_man_dir"
            shutil.copytree(ckpt_a, single_man_dir)
            orig_man = json.loads((single_man_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
            orig_sha_l1 = [e["sha256"] for e in orig_man["moe_shards"] if e["layer_idx"] == 1][0]

            def _mutate_manifest_after_verify(*args, **kwargs):
                res = real_verify(*args, **kwargs)
                # Overwrite disk manifest with empty moe_shards right after verify_manifest returns!
                bad_doc = dict(orig_man)
                bad_doc["moe_shards"] = []
                (single_man_dir / MANIFEST_NAME).write_text(json.dumps(bad_doc), encoding="utf-8")
                return res

            with patch.object(ml_mod, "_SUPPORTS_PREAD", False), patch.object(ml_mod, "_SUPPORTS_DIRFD_OPEN", False):
                with patch.object(ml_mod, "verify_manifest", side_effect=_mutate_manifest_after_verify):
                    h_sm = load_magi2_fitq2_checkpoint(
                        single_man_dir, load_mode="nvme_streaming", device="cpu", dtype=torch.float32, verify_hashes=True, interop=interop
                    )
            try:
                assert h_sm.streamer is not None
                # Streamer MUST retain the original verified SHA-256 from the single initial manifest snapshot!
                self.assertEqual(h_sm.streamer._expected_shard_sha256.get(1), orig_sha_l1)
            finally:
                h_sm.close()

            # 3) Bonus coverage: missing core raises FileNotFoundError uniformly across BOTH dirfd & non-pread paths;
            #    malformed present manifest fails immediately without re-reading; resident fallback rejects tampered shard;
            #    constructor failure after opening first internal descriptor leaks zero fds!
            no_core = root / "no_core"
            shutil.copytree(ckpt_a, no_core)
            (no_core / CORE_SHARD_NAME).unlink()
            with self.assertRaises(FileNotFoundError):
                load_magi2_fitq2_checkpoint(no_core, load_mode="resident", device="cpu", dtype=torch.float32, interop=interop)
            with patch.object(ml_mod, "_SUPPORTS_PREAD", False), patch.object(ml_mod, "_SUPPORTS_DIRFD_OPEN", False):
                with self.assertRaises(FileNotFoundError):
                    load_magi2_fitq2_checkpoint(no_core, load_mode="resident", device="cpu", dtype=torch.float32, interop=interop)
            malformed_man = root / "malformed_man"
            shutil.copytree(ckpt_a, malformed_man)
            (malformed_man / MANIFEST_NAME).write_text(json.dumps({"format": "magi2-fitq2-v1"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_magi2_fitq2_checkpoint(malformed_man, load_mode="resident", device="cpu", dtype=torch.float32, interop=interop)

            # Resident non-pread fallback with tampered shard raises RuntimeError
            import magi2_fitq.loader.nvme_streamer as ns_mod
            tampered_res = root / "tampered_res_01.safetensors"
            shutil.copy2(ckpt_a / "moe_layer_01.safetensors", tampered_res)
            b_r = bytearray(tampered_res.read_bytes())
            b_r[-1] ^= 0xFF
            tampered_res.write_bytes(bytes(b_r))
            with patch.object(ns_mod, "_SUPPORTS_PREAD", False):
                with self.assertRaises(RuntimeError):
                    Magi2MoELayerStreamer(
                        ckpt_a, (1,), num_heads=2, mode="resident",
                        verified_shard_paths={1: tampered_res},
                        expected_shard_sha256={1: orig_sha_l1},
                        expected_num_experts=4, expected_d_head=16, expected_d_expert=16, interop=interop,
                    )

            # Constructor failure after opening layer-1 internal fd (missing layer-2 shard) closes layer-1 fd with 0 leak!
            partial_dir = root / "partial_internal_fd"
            shutil.copytree(ckpt_a, partial_dir)
            (partial_dir / "moe_layer_02.safetensors").unlink()
            proc_fd_dir = Path("/proc/self/fd")
            fd_before = len(list(proc_fd_dir.iterdir())) if proc_fd_dir.is_dir() else None
            with self.assertRaises(FileNotFoundError):
                Magi2MoELayerStreamer(partial_dir, (1, 2), num_heads=2, mode="nvme_streaming", interop=interop)
            if fd_before is not None:
                self.assertEqual(len(list(proc_fd_dir.iterdir())), fd_before)


if __name__ == "__main__":
    unittest.main()
