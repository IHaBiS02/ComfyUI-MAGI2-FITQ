# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only tests for Flow-Matching calibration, dead-expert shrinkage, GPTAQ driver, and ComfyUI nodes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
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

    def test_single_pass_attention_cache_and_native_sink_flash_parity(self) -> None:
        from magi2_fitq.model.attention import _chunked_attention_with_sinks, attention_with_sinks
        from magi2_fitq.quantizer.quantize_magi2 import (
            _build_post_attn_cache_from_proj_inputs,
            _capture_attention_inputs,
            _capture_proj_inputs_and_attn_state,
            _capture_qkv_inputs,
        )

        torch.manual_seed(123)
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
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        samples = build_flow_matching_block0_samples(
            model,
            video_z0_list=[torch.randn(8, 2, 2, 2)],
            audio_z0_list=[torch.randn(3, 8)],
            text_feat_list=[torch.randn(4, 16)],
            sigmas=(0.5,),
            device="cpu",
        )
        sample = samples[0]
        layer = model.block.layers[1]
        ctx = sample.make_ctx(torch.device("cpu"))

        # 1. Exact 0-SDPA qkv input capture parity
        qkv_fast = _capture_qkv_inputs(layer, [sample], torch.device("cpu"))[0]
        qkv_ref = _capture_attention_inputs(layer, [sample], {"attention.linear_qkv"}, torch.device("cpu"))[
            "attention.linear_qkv"
        ][0]
        self.assertEqual(float((qkv_fast - qkv_ref).abs().max().item()), 0.0)

        # 2. Exact 1-SDPA post-attention cache + MLP residual parity
        proj_in_list, mhc_cache = _capture_proj_inputs_and_attn_state(layer, [sample], torch.device("cpu"))
        proj_ref = _capture_attention_inputs(layer, [sample], {"attention.linear_proj"}, torch.device("cpu"))[
            "attention.linear_proj"
        ][0]
        self.assertEqual(float((proj_in_list[0] - proj_ref).abs().max().item()), 0.0)

        post_cache = _build_post_attn_cache_from_proj_inputs(
            layer, [sample], proj_in_list, mhc_cache, torch.device("cpu")
        )
        st, hp, hr, mlp_in, _ = post_cache[0]
        y_cached = layer.forward_mlp_from_residual(st, hp, hr, mlp_in, ctx)
        y_full = layer(sample.hidden, sample.rope, ctx)
        self.assertLessEqual(float((y_cached - y_full).abs().max().item()), 1e-6)

        # 3. CUDA native PyTorch FlashAttention-2 with sinks parity (MHA + GQA + odd valid + padding)
        if torch.cuda.is_available() and os.environ.get("MAGI2_RUN_CUDA_TESTS") == "1":
            from magi2_fitq.model.attention import _try_native_flash_attention_with_sinks

            dev = torch.device("cuda")
            for h_q, h_kv, seq_len, valid in ((8, 8, 64, 53), (16, 4, 128, 128), (64, 8, 96, 85)):
                q = torch.randn(seq_len, h_q, 128, device=dev, dtype=torch.bfloat16)
                k = torch.randn(seq_len, h_kv, 128, device=dev, dtype=torch.bfloat16)
                v = torch.randn(seq_len, h_kv, 128, device=dev, dtype=torch.bfloat16)
                sinks = torch.randn(h_q, device=dev, dtype=torch.float32) * 1.5
                ref = _chunked_attention_with_sinks(q, k, v, sinks, valid)
                got_nat = _try_native_flash_attention_with_sinks(q, k, v, sinks, valid)
                self.assertIsNotNone(got_nat)
                assert got_nat is not None
                self.assertLess(float((ref.float() - got_nat.float()).abs().max().item()), 0.02)
                if valid < seq_len:
                    self.assertEqual(float(got_nat[valid:].abs().max().item()), 0.0)

    def test_multi_gpu_device_resolution_and_flagship_w2_threshold(self) -> None:
        from magi2_fitq.quantizer.head_ldlq import resolve_encoder_devices

        # CPU guard unless allow_cpu_encoder=True
        with self.assertRaises(ValueError):
            resolve_encoder_devices("cpu")
        self.assertEqual(resolve_encoder_devices("cpu", allow_cpu_encoder=True), [torch.device("cpu")])
        self.assertEqual(
            resolve_encoder_devices(["cpu", "cpu"], allow_cpu_encoder=True),
            [torch.device("cpu")],
        )

        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            all_devs = resolve_encoder_devices("all")
            self.assertEqual(all_devs, [torch.device("cuda", i) for i in range(n_gpu)])
            # Deduplication preserving order
            self.assertEqual(resolve_encoder_devices("cuda:0,cuda,cuda:0"), [torch.device("cuda", 0)])
            with self.assertRaises(ValueError):
                resolve_encoder_devices(f"cuda:{n_gpu + 5}")

    def test_static_audit_fixes_core_offload_chunking_timing_and_scripts(self) -> None:
        from magi2_fitq.config import magi2_flagship_config, magi2_preview_config
        from magi2_fitq.fitq_interop import get_fitq_interop
        from magi2_fitq.loader.model_loader import Fitq2LinearModule, _resolve_core_offload
        from magi2_fitq.loader.nvme_streamer import _ST_DTYPE_TO_TORCH
        from magi2_fitq.model.attention import attention_with_sinks
        from magi2_fitq.model.dit import Magi2Transformer, estimate_activation_vram_bytes
        from magi2_fitq.model.mhc import FlagshipHyperConnection, ForwardContext, PreviewLayerMHC
        from magi2_fitq.model.sampling import latent_lengths
        from magi2_fitq.quantizer.gptaq_driver import _infer_layer_dtype
        from magi2_fitq.quantizer.quantize_magi2 import _validate_auxiliary_output_path, estimate_quantized_plan
        from scripts.build_calib_bundle import _compute_text_cache_digest, _load_prompt_for_clip
        from scripts.quantize_qwen35_fitq2 import _validate_qwen_out_path

        # 1) U32 supported in pinned safetensors reader
        self.assertIn("U32", _ST_DTYPE_TO_TORCH)

        # 2) Fitq2LinearModule keeps weight_scale strictly FP32 across .bfloat16() / .half()
        interop = get_fitq_interop()
        lin = Fitq2LinearModule(
            torch.zeros((2, 2), dtype=torch.int32),
            torch.ones((32,), dtype=torch.float32),
            "fq4",
            0.25,
            32,
            1,
            None,
            None,
            interop=interop,
        )
        lin.bfloat16()
        self.assertEqual(lin.weight_scale.dtype, torch.float32)
        lin.half()
        self.assertEqual(lin.weight_scale.dtype, torch.float32)

        # 3) _infer_layer_dtype honors stored _compute_dtype even when all weights are Fitq2LinearModule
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
            intermediate_size=64,
            mm_layers=(0,),
            mhc=Magi2MHCConfig(enabled=True, style="flagship", num_stream=4),
            moe=Magi2MoEConfig(enabled=False, moe_layers=()),
            sampling=Magi2SamplingConfig(vae_stride=(4, 4, 4), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )
        m = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.bfloat16)
        self.assertEqual(_infer_layer_dtype(m.block.layers[0]), torch.bfloat16)
        # Also verify inference_mode() boundary safety on _materialize_meta_tensor & enable_core_offload
        with torch.inference_mode():
            m.enable_core_offload("cpu")
            self.assertFalse(m.core_offload_enabled)

        # 4) attention_with_sinks rejects valid > seq_len
        q = torch.randn(4, 2, 16)
        with self.assertRaises(ValueError):
            attention_with_sinks(q, q, q, None, valid=5)

        # 5) Token-chunked mHC produces identical outputs across chunk boundary (T > _MHC_TOKEN_CHUNK)
        import magi2_fitq.model.mhc as mhc_mod

        old_chunk = mhc_mod._MHC_TOKEN_CHUNK
        try:
            torch.manual_seed(7)
            s = torch.randn(19, 4, 16)
            mod_vec = torch.tensor([0] * 10 + [1] * 5 + [2] * 4, dtype=torch.long)
            ctx = ForwardContext(mod_vec, 19)
            fh = FlagshipHyperConnection(4, 16, 3)
            out_t = torch.randn(19, 16)
            mhc_mod._MHC_TOKEN_CHUNK = 100
            hp_ref, hr_ref, mx_ref = fh.pre(s, ctx)
            po_ref = fh.post(s, out_t, hp_ref, hr_ref)
            mhc_mod._MHC_TOKEN_CHUNK = 7
            hp_chk, hr_chk, mx_chk = fh.pre(s, ctx)
            po_chk = fh.post(s, out_t, hp_chk, hr_chk)
            self.assertLessEqual(float((hp_ref - hp_chk).abs().max().item()), 1e-6)
            self.assertLessEqual(float((hr_ref - hr_chk).abs().max().item()), 1e-6)
            self.assertLessEqual(float((mx_ref - mx_chk).abs().max().item()), 1e-6)
            self.assertLessEqual(float((po_ref - po_chk).abs().max().item()), 1e-6)
        finally:
            mhc_mod._MHC_TOKEN_CHUNK = old_chunk

        # 6) Preview 10.0s & 5.0s timing matches SandAI official 12.5fps Wan2.2 stride-4 + 25Hz audio
        prev_cfg = magi2_preview_config()
        vt10, al10 = latent_lengths(10.0, 12.5, prev_cfg)
        self.assertEqual((vt10, al10), (32, 250))
        self.assertEqual((1 + 4 * (vt10 - 1)) / 12.5, 10.0)
        vt5, al5 = latent_lengths(5.0, 12.5, prev_cfg)
        self.assertEqual((vt5, al5), (16, 125))
        self.assertEqual((al5 - 1) // 8 + 1, vt5)

        # 7) Text cache digest changes when prompt or encoder changes; ComfyUI negative node skipped
        d1, _, _ = _compute_text_cache_digest(["fox in snow"], "bad", "/enc_a")
        d2, _, _ = _compute_text_cache_digest(["car in rain"], "bad", "/enc_a")
        d3, _, _ = _compute_text_cache_digest(["fox in snow"], "bad", "/enc_b")
        self.assertNotEqual(d1, d2)
        self.assertNotEqual(d1, d3)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp4 = td_p / "clip.mp4"
            mp4.write_bytes(b"")
            (td_p / "clip-api.json").write_text(
                json.dumps(
                    {
                        "1": {"_meta": {"title": "Negative Prompt"}, "inputs": {"prompt": "ugly blurry"}},
                        "2": {"_meta": {"title": "Positive Prompt"}, "inputs": {"prompt": "red fox in snow"}},
                    }
                ),
                encoding="utf-8",
            )
            ptxt, psrc = _load_prompt_for_clip(mp4, 0, allow_synthetic_fallback=False)
            self.assertEqual(ptxt, "red fox in snow")
            self.assertIn("clip-api.json", psrc)
            # Auxiliary output & Qwen out path overlap guards
            with self.assertRaises(ValueError):
                _validate_auxiliary_output_path(td_p, td_p / "sens.json", overwrite=True)
            with self.assertRaises(ValueError):
                _validate_qwen_out_path(td_p, td_p / "qwen.safetensors", overwrite=True)

        # 8) Plan scales with num_workers and activation estimate is positive
        p1 = estimate_quantized_plan(magi2_flagship_config(), "balanced", num_workers=1)
        p4 = estimate_quantized_plan(magi2_flagship_config(), "balanced", num_workers=4)
        self.assertGreater(p4["quant_gptaq_full_ram_gb_est"], p1["quant_gptaq_full_ram_gb_est"])
        self.assertGreater(estimate_activation_vram_bytes(magi2_flagship_config(), 57344), 1 << 30)
        self.assertEqual(_resolve_core_offload("auto", torch.device("cpu"), 10 << 30), "none")

    def test_constrained_byte_capped_bpw_solver_protects_core_and_caps_total_bytes(self) -> None:
        from magi2_fitq.quantizer.sensitivity_bpw import (
            FULL_V2_BUDGET_CODES,
            ZERO_CENTRE_V2_BUDGET_CODES,
            solve_magi2_fitq2_code_map,
        )

        # Synthetic stats mirroring Flagship Core vs MoE scale ratio
        stats = {
            "block.layers.2.attention.linear_qkv.weight": {
                "numel": 6144 * 10240,
                "shape": [10240, 6144],
                "rot_in": 1024,
                "err_low": 0.040,
                "err_high": 0.002,
                "low_code": "fq1p75",
                "high_code": "fq4p5",
            },
            "block.layers.2.mlp.shared_gate_up_proj.weight": {
                "numel": 6144 * 4096,
                "shape": [4096, 6144],
                "rot_in": 1024,
                "err_low": 0.035,
                "err_high": 0.002,
                "low_code": "fq1p75",
                "high_code": "fq4p5",
            },
            "block.layers.2.mlp.moe_mlp.w13": {
                "numel": 16 * 256 * 4096 * 512,
                "shape": [16 * 256 * 4096, 512],
                "rot_in": 512,
                "err_low": 0.015,
                "err_high": 0.003,
                "low_code": "fq1p75",
                "high_code": "fq4",
            },
            "block.layers.3.mlp.moe_mlp.w13": {
                "numel": 16 * 256 * 4096 * 512,
                "shape": [16 * 256 * 4096, 512],
                "rot_in": 512,
                "err_low": 0.050,
                "err_high": 0.005,
                "low_code": "fq1p75",
                "high_code": "fq4",
            },
        }
        prot_b = 100_000_000
        hdr_b = 1_000_000
        cap_b = prot_b + hdr_b + 3_000_000_000  # tight cap forcing selective fq1 on insensitive layer 2 w13
        cmap, summ = solve_magi2_fitq2_code_map(
            stats,
            max_total_bytes=cap_b,
            protected_bytes=prot_b,
            header_overhead_bytes=hdr_b,
            allowed_codes=FULL_V2_BUDGET_CODES,
            moe_allowed_codes=ZERO_CENTRE_V2_BUDGET_CODES,
            min_attn_code="fq4",
            min_shared_code="fq4",
            min_core_code="fq3",
            min_moe_code="fq1",
        )
        self.assertTrue(summ["feasible"])
        self.assertLessEqual(summ["estimated_total_bytes"], cap_b)
        self.assertGreaterEqual(summ["attn"]["min_bpw"], 4.0)
        self.assertGreaterEqual(summ["shared"]["min_bpw"], 4.0)
        self.assertIn(cmap["block.layers.2.mlp.moe_mlp.w13"], ZERO_CENTRE_V2_BUDGET_CODES)
        self.assertIn(cmap["block.layers.3.mlp.moe_mlp.w13"], ZERO_CENTRE_V2_BUDGET_CODES)


if __name__ == "__main__":
    unittest.main()
