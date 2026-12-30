# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Opt-in CUDA integration tests (direct Triton grouped INT8, real FITQ2 encoder, non-default GPU, async double-buffer).

Strictly skipped by default (`MAGI2_RUN_CUDA_TESTS=1` required) so CPU-only test runs never touch the GPU.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch

from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels import fitq2_moe_bank as bank_mod
from magi2_fitq.kernels import triton_grouped_int8 as tgi_mod
from magi2_fitq.kernels.fitq2_moe_bank import FITQMHLMoEBank
from magi2_fitq.kernels.triton_grouped_int8 import grouped_int8_gemm
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank

_RUN_CUDA = os.environ.get("MAGI2_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


@unittest.skipUnless(_RUN_CUDA, "Opt-in CUDA parity tests disabled (set MAGI2_RUN_CUDA_TESTS=1 on a free GPU)")
class TestCudaParityOptional(unittest.TestCase):
    def test_triton_grouped_int8_kernel_launched_and_matches_cpu(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        if not tgi_mod._HAS_TRITON or torch.cuda.get_device_capability(dev) < (8, 0):
            self.skipTest("Triton SM80+ not available in this environment")
        torch.manual_seed(0)
        e_cnt, n_out, k_in, tokens = 4, 64, 64, 32
        a_i8 = torch.randint(-64, 64, (tokens, k_in), dtype=torch.int8)
        a_scale = torch.rand(tokens, dtype=torch.float32) * 0.1 + 0.01
        w_s8 = torch.randint(-64, 64, (e_cnt, n_out, k_in), dtype=torch.int8)
        w_eff = torch.rand(e_cnt, n_out, dtype=torch.float32) * 0.05 + 0.01
        gather = torch.arange(tokens, dtype=torch.int32)
        offsets = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32)

        y_cpu = grouped_int8_gemm(a_i8, a_scale, w_s8, w_eff, gather, offsets, out_dtype=torch.float32)
        # Fail loudly if dispatcher silently falls back to eager instead of launching Triton kernel!
        with patch.object(tgi_mod, "grouped_int8_gemm_eager", side_effect=AssertionError("Triton fallback triggered")):
            y_triton = grouped_int8_gemm(
                a_i8.to(dev),
                a_scale.to(dev),
                w_s8.to(dev),
                w_eff.to(dev),
                gather.to(dev),
                offsets.to(dev),
                out_dtype=torch.float32,
            ).cpu()
        self.assertTrue(torch.allclose(y_cpu, y_triton, atol=1e-3, rtol=1e-3))

        # Verify fused Triton INT8 GEMM + SwiGLU7 matches exact unfused FP32 GEMM + swiglu7_pair!
        from magi2_fitq.kernels.triton_grouped_int8 import grouped_int8_gemm_swiglu7
        from magi2_fitq.model.mhc import swiglu7_pair

        g_ref, u_ref = y_cpu.chunk(2, dim=-1)
        hid_ref = swiglu7_pair(g_ref, u_ref, alpha=1.702, limit=7.0, bias=1.0).to(torch.bfloat16)
        with patch.object(tgi_mod, "grouped_int8_gemm", side_effect=AssertionError("Fused SwiGLU7 fallback triggered")):
            hid_fused = grouped_int8_gemm_swiglu7(
                a_i8.to(dev),
                a_scale.to(dev),
                w_s8.to(dev),
                w_eff.to(dev),
                gather.to(dev),
                offsets.to(dev),
                swiglu_alpha=1.702,
                swiglu_limit=7.0,
                swiglu_bias=1.0,
                out_dtype=torch.bfloat16,
            ).cpu()
        self.assertTrue(torch.allclose(hid_ref.float(), hid_fused.float(), atol=2e-2, rtol=2e-2))

    def test_async_double_buffered_bank_executes_async_path_and_matches_single_slot(self):
        torch.manual_seed(1)
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not interop.cuda_rt.is_v2_inference_runtime_available(dev):
            self.skipTest("FITQ2 CUDA inference runtime unavailable on this GPU")
        heads = [
            _make_valid_synthetic_head_bank("fq3", num_experts=4, d_head=32, d_expert=32, layer_idx=2, head_idx=h, seed=h)[0]
            for h in range(3)
        ]
        x = torch.randn(16, 3, 32, device=dev, dtype=torch.bfloat16)
        rw = torch.randn(12, 32, device=dev, dtype=torch.float32) * 0.2
        eb = torch.zeros(12, device=dev, dtype=torch.float32)

        y1 = FITQMHLMoEBank(heads, head_buffer_slots=1).forward(x, rw, eb, top_k=2, route_scale=2.0)
        predecoded_seen = []
        orig_exec = bank_mod.execute_fitq2_head

        def _spy_exec(*args, **kwargs):
            predecoded_seen.append(kwargs.get("predecoded_w13") is not None)
            return orig_exec(*args, **kwargs)

        with patch.object(bank_mod, "execute_fitq2_head", side_effect=_spy_exec):
            y2 = FITQMHLMoEBank(heads, head_buffer_slots=2).forward(x, rw, eb, top_k=2, route_scale=2.0)
        self.assertEqual(predecoded_seen, [True, True, True], "2-slot CUDA execution must stage predecoded W13 async")
        self.assertTrue(torch.allclose(y1, y2, atol=1e-3, rtol=1e-3))

        # Verify CPU-IO activation-offload path ALSO uses 2-slot async double-buffering & matches 1-slot!
        x_cpu = x.detach().cpu()
        rw_cpu = rw.detach().cpu()
        eb_cpu = eb.detach().cpu()
        x1 = x_cpu.clone()
        x2 = x_cpu.clone()
        FITQMHLMoEBank(heads, head_buffer_slots=1).forward_cpu_io_inplace(
            x1, rw_cpu, eb_cpu, exec_device=dev, top_k=2, route_scale=2.0
        )
        predecoded_cpu_io = []

        def _spy_exec_cpu_io(*args, **kwargs):
            predecoded_cpu_io.append(kwargs.get("predecoded_w13") is not None)
            return orig_exec(*args, **kwargs)

        with patch.object(bank_mod, "execute_fitq2_head", side_effect=_spy_exec_cpu_io):
            FITQMHLMoEBank(heads, head_buffer_slots=2).forward_cpu_io_inplace(
                x2, rw_cpu, eb_cpu, exec_device=dev, top_k=2, route_scale=2.0
            )
        self.assertEqual(predecoded_cpu_io, [True, True, True], "2-slot CPU-IO offload must stage predecoded W13 async")
        self.assertTrue(torch.allclose(x1, x2, atol=1e-3, rtol=1e-3))

    def test_real_fitq2_encoder_roundtrip_cuda(self):
        torch.manual_seed(2)
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        w = torch.randn(64, 64, dtype=torch.float32) * 0.1
        q = interop.encoder.quantize_matrix(w, "fq3", rot_in=64, rot_out=1, beam=32, starts=1, compute_device=dev, output_device="cpu")
        self.assertEqual(q.streams.dtype, torch.int32)
        self.assertEqual(q.s_row.dtype, torch.float32)
        self.assertTrue(torch.isfinite(q.s_row).all() and bool((q.s_row > 0.0).all()))
        # Reconstruct via fitq_linear on CUDA and verify genuine numerical fidelity!
        x = torch.randn(8, 64, device=dev, dtype=torch.float32)
        y_ref = torch.matmul(x, w.to(dev).t())
        y_q = interop.ops.fitq_linear(
            x,
            q.streams.to(dev),
            q.s_row.to(dev),
            q.code,
            float(q.unit),
            int(q.rot_in),
            int(q.rot_out),
            None if q.sign_in is None else q.sign_in.view(torch.int32).to(dev),
            None,
        )
        cos = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()
        self.assertGreater(cos, 0.96, f"real encoder roundtrip cosine={cos:.4f}")

    def test_nondefault_cuda_device_and_cross_device_rejection(self):
        dev0 = torch.device("cuda", 0)
        with self.assertRaises(ValueError):
            grouped_int8_gemm(
                torch.zeros(4, 16, dtype=torch.int8, device=dev0),
                torch.ones(4, device="cpu"),
                torch.zeros(1, 16, 16, dtype=torch.int8, device=dev0),
                torch.ones(1, 16, device=dev0),
                None,
                torch.tensor([0, 4], dtype=torch.int32, device=dev0),
            )
        if torch.cuda.device_count() > 1 and tgi_mod._HAS_TRITON and torch.cuda.get_device_capability(1) >= (8, 0):
            dev1 = torch.device("cuda", 1)
            prev_dev = torch.cuda.current_device()
            try:
                torch.cuda.set_device(0)
                with patch.object(tgi_mod, "grouped_int8_gemm_eager", side_effect=AssertionError("Triton fallback triggered")):
                    y1 = grouped_int8_gemm(
                        torch.zeros(8, 32, dtype=torch.int8, device=dev1),
                        torch.ones(8, dtype=torch.float32, device=dev1),
                        torch.zeros(2, 32, 32, dtype=torch.int8, device=dev1),
                        torch.ones(2, 32, dtype=torch.float32, device=dev1),
                        torch.arange(8, dtype=torch.int32, device=dev1),
                        torch.tensor([0, 4, 8], dtype=torch.int32, device=dev1),
                        out_dtype=torch.float32,
                    )
                self.assertEqual(y1.device, dev1)
            finally:
                torch.cuda.set_device(prev_dev)

    def test_triton_grouped_int8_preview_flagship_edge_shapes_and_dtypes(self):
        """Real Preview/Flagship MoE shapes, empty experts, 0-token inputs, gather=None, bf16/fp16/fp32."""
        dev = torch.device("cuda", torch.cuda.current_device())
        if not tgi_mod._HAS_TRITON or torch.cuda.get_device_capability(dev) < (8, 0):
            self.skipTest("Triton SM80+ not available in this environment")
        torch.manual_seed(11)
        cases = [
            (8, 2560, 256, [0, 0, 1, 1, 7, 7, 19, 19, 37], True, torch.float32),
            (8, 256, 1280, [0, 3, 3, 3, 4, 4, 15, 33, 33], False, torch.float32),
            (4, 4096, 512, [0, 0, 0, 1, 65], True, torch.bfloat16),
            (4, 512, 2048, [0, 1, 2, 3, 4], False, torch.bfloat16),
            (6, 48, 32, [0, 0, 0, 0, 0, 0, 0], True, torch.float32),
            (4, 112, 80, [0, 5, 13, 29, 73], True, torch.float16),
        ]
        for e_cnt, n_out, k_in, offs, use_gather, odtype in cases:
            total = offs[-1]
            a_i8 = torch.randint(-64, 64, (max(total, 1), k_in), dtype=torch.int8, device=dev)[:total]
            a_scale = (torch.rand(max(total, 1), dtype=torch.float32, device=dev) * 0.1 + 0.01)[:total]
            w_s8 = torch.randint(-64, 64, (e_cnt, n_out, k_in), dtype=torch.int8, device=dev)
            w_eff = torch.rand(e_cnt, n_out, dtype=torch.float32, device=dev) * 0.05 + 0.01
            gather = torch.randperm(total, dtype=torch.int32, device=dev) if use_gather else None
            offsets = torch.tensor(offs, dtype=torch.int32, device=dev)
            y_ref = tgi_mod.grouped_int8_gemm_eager(a_i8, a_scale, w_s8, w_eff, gather, offsets, out_dtype=odtype)
            y_tri = grouped_int8_gemm(a_i8, a_scale, w_s8, w_eff, gather, offsets, out_dtype=odtype)
            self.assertEqual(y_tri.dtype, odtype)
            self.assertEqual(tuple(y_tri.shape), (total, n_out))
            if total > 0:
                rel = (y_ref.float() - y_tri.float()).abs().max().item() / (y_ref.float().abs().max().item() + 1e-6)
                tol = 2e-2 if odtype in (torch.bfloat16, torch.float16) else 2e-3
                self.assertLess(rel, tol)

    def test_all_v2_codes_cpu_head_weights_auto_device_and_chunked_cuda(self):
        """Direct execute_fitq2_head with CPU head_weights -> CUDA x_h across fq2..fq6 (incl. non-zero-centre fq5)."""
        from magi2_fitq.config import Magi2Config, Magi2MoEConfig
        from magi2_fitq.model.mhl_moe import MultiHeadMoE
        from magi2_fitq.quantizer.head_ldlq import quantize_head_expert_bank

        torch.manual_seed(22)
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not interop.cuda_rt.is_v2_inference_runtime_available(dev):
            self.skipTest("FITQ2 CUDA inference runtime unavailable on this GPU")
        e_cnt, d_head, d_exp = 6, 64, 64
        w13 = torch.randn(e_cnt, 2 * d_exp, d_head, dtype=torch.float32) * 0.1
        w2 = torch.randn(e_cnt, d_head, d_exp, dtype=torch.float32) * 0.1
        x = torch.randn(23, d_head, device=dev, dtype=torch.bfloat16)
        rw = torch.randn(e_cnt, d_head, device=dev, dtype=torch.float32) * 0.3
        eb = torch.randn(e_cnt, device=dev, dtype=torch.float32) * 0.05

        mini_cfg = Magi2Config(
            variant="preview", num_layers=4, hidden_size=d_head, head_dim=32, num_heads_q=2, num_heads_kv=2,
            moe=Magi2MoEConfig(
                enabled=True, num_experts=e_cnt, top_k=2, route_scale=2.5, num_heads=1, moe_layers=(2,),
                expert_intermediate_size=d_exp, shared_expert_intermediate_size=32,
                modality_specific_expert_intermediate_size=32, split_merge_intermediate_size=None,
            ),
        )
        moe_ref = MultiHeadMoE(mini_cfg, layer_idx=2, allocate_dense_experts=True, dtype=torch.float32).to(dev)
        with torch.no_grad():
            moe_ref.router.weight.copy_(rw)
            moe_ref.router.expert_bias.copy_(eb)
            moe_ref.W_gate_up.copy_(w13.to(dev))
            moe_ref.W_down.copy_(w2.to(dev))
            y_dense = moe_ref(x.float())

        all_v2_codes = (
            "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"
        )
        min_cos_by_code = {
            "fq1": 0.50,
            "fq1p25": 0.60,
            "fq1p5": 0.70,
            "fq1p75": 0.78,
            "fq2": 0.85,
            "fq2p5": 0.92,
        }
        for code in all_v2_codes:
            hw_cpu, _ = quantize_head_expert_bank(
                w13, w2, layer_idx=2, head_idx=0, code_w13=code, code_w2=code,
                rot_in_max=64, beam=32, starts=1, compute_device=dev, interop=interop,
            )
            # Pass CPU hw directly with CUDA x -> execute_fitq2_head auto-aligns device!
            y_full = bank_mod.execute_fitq2_head(x, hw_cpu, rw, eb, top_k=2, route_scale=2.5, interop=interop)
            y_chunk = bank_mod.execute_fitq2_head(
                x, hw_cpu, rw, eb, top_k=2, route_scale=2.5, max_activation_bytes=16384, interop=interop
            )
            self.assertTrue(torch.isfinite(y_full).all(), f"Non-finite output for code={code}")
            self.assertTrue(torch.allclose(y_full.float(), y_chunk.float(), atol=5e-2, rtol=5e-2))
            cos = torch.nn.functional.cosine_similarity(y_full.float().flatten(), y_dense.flatten(), dim=0).item()
            self.assertGreater(cos, min_cos_by_code.get(code, 0.95), f"code={code} cosine={cos:.4f}")

    def test_fq1_and_fq1p25_scalar_vs_batched_cuda_parity(self):
        """Verify scalar vs batched CUDA encoding parity for `fq1` and `fq1p25` across W13 and W2 (RTN & Block LDLQ)."""
        from unittest import mock

        from magi2_fitq.quantizer import head_ldlq
        from magi2_fitq.quantizer.head_ldlq import quantize_head_projection_bank

        torch.manual_seed(2026)
        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not (
            interop.cuda_rt.is_v2_inference_runtime_available(dev)
            and interop.cuda_rt.is_v2_encoder_runtime_available(dev)
        ):
            self.skipTest("FITQ2 CUDA inference/encoder runtime unavailable on this GPU")

        e_cnt, d_head, d_exp = 4, 64, 64
        w13 = torch.randn(e_cnt, 2 * d_exp, d_head, dtype=torch.float32) * 0.1
        w2 = torch.randn(e_cnt, d_head, d_exp, dtype=torch.float32) * 0.1
        # Well-conditioned synthetic SPD Hessians per expert for Block LDLQ parity
        a13 = torch.randn(e_cnt, d_head, d_head, dtype=torch.float32) * 0.1
        h13 = torch.bmm(a13.transpose(1, 2), a13) + 0.5 * torch.eye(d_head).unsqueeze(0)
        a2 = torch.randn(e_cnt, d_exp, d_exp, dtype=torch.float32) * 0.1
        h2 = torch.bmm(a2.transpose(1, 2), a2) + 0.5 * torch.eye(d_exp).unsqueeze(0)

        x = torch.randn(16, d_head, device=dev, dtype=torch.bfloat16)
        rw = torch.randn(e_cnt, d_head, device=dev, dtype=torch.float32) * 0.25
        eb = torch.randn(e_cnt, device=dev, dtype=torch.float32) * 0.05

        batched_dispatch_count = {"n": 0}
        batched_chol_count = {"n": 0}
        orig_batched_fn = head_ldlq._quantize_head_bank_batched_cuda
        orig_chol_fn = head_ldlq._batched_rotated_reverse_cholesky

        def _spy_batched(*args, **kwargs):
            batched_dispatch_count["n"] += 1
            return orig_batched_fn(*args, **kwargs)

        def _spy_chol(*args, **kwargs):
            batched_chol_count["n"] += 1
            return orig_chol_fn(*args, **kwargs)

        with (
            mock.patch.object(head_ldlq, "_quantize_head_bank_batched_cuda", side_effect=_spy_batched),
            mock.patch.object(head_ldlq, "_batched_rotated_reverse_cholesky", side_effect=_spy_chol),
        ):
            for code in ("fq1", "fq1p25"):
                spec = interop.spec._spec(code)
                for use_hessian in (False, True):
                    h_w13 = h13 if use_hessian else None
                    h_w2 = h2 if use_hessian else None
                    before_n = batched_dispatch_count["n"]

                    s13_sc, sr13_sc, sin13_sc, u13_sc, rot13_sc, _ = quantize_head_projection_bank(
                        w13, layer_idx=2, head_idx=0, role="w13", code=code, rot_in_max=64, beam=16, starts=1,
                        h_3d=h_w13, gptaq_alpha=0.0, compute_device=dev, use_batched_cuda=False, interop=interop,
                    )
                    self.assertEqual(batched_dispatch_count["n"], before_n, "Scalar path unexpectedly hit batched kernel")
                    s13_ba, sr13_ba, sin13_ba, u13_ba, rot13_ba, _ = quantize_head_projection_bank(
                        w13, layer_idx=2, head_idx=0, role="w13", code=code, rot_in_max=64, beam=16, starts=1,
                        h_3d=h_w13, gptaq_alpha=0.0, compute_device=dev, use_batched_cuda=True, interop=interop,
                    )
                    self.assertEqual(batched_dispatch_count["n"], before_n + 1, "Batched W13 silently fell back to scalar")
                    s2_sc, sr2_sc, sin2_sc, u2_sc, rot2_sc, _ = quantize_head_projection_bank(
                        w2, layer_idx=2, head_idx=0, role="w2", code=code, rot_in_max=64, beam=16, starts=1,
                        h_3d=h_w2, gptaq_alpha=0.0, compute_device=dev, use_batched_cuda=False, interop=interop,
                    )
                    self.assertEqual(batched_dispatch_count["n"], before_n + 1, "Scalar W2 unexpectedly hit batched kernel")
                    s2_ba, sr2_ba, sin2_ba, u2_ba, rot2_ba, _ = quantize_head_projection_bank(
                        w2, layer_idx=2, head_idx=0, role="w2", code=code, rot_in_max=64, beam=16, starts=1,
                        h_3d=h_w2, gptaq_alpha=0.0, compute_device=dev, use_batched_cuda=True, interop=interop,
                    )
                    self.assertEqual(batched_dispatch_count["n"], before_n + 2, "Batched W2 silently fell back to scalar")

                    self.assertEqual(tuple(s13_ba.shape), (e_cnt, (2 * d_exp) // 16, (d_head // 16) * spec.W))
                    self.assertEqual(tuple(s2_ba.shape), (e_cnt, d_head // 16, (d_exp // 16) * spec.W))
                    self.assertEqual(s13_ba.dtype, torch.int32)
                    self.assertEqual(s2_ba.dtype, torch.int32)
                    self.assertAlmostEqual(u13_sc, u13_ba, places=7)
                    self.assertAlmostEqual(u2_sc, u2_ba, places=7)
                    self.assertEqual(rot13_sc, rot13_ba)
                    self.assertEqual(rot2_sc, rot2_ba)
                    self.assertTrue(torch.allclose(sr13_sc, sr13_ba, atol=1e-5, rtol=1e-5))
                    self.assertTrue(torch.allclose(sr2_sc, sr2_ba, atol=1e-5, rtol=1e-5))

                    # Decode both scalar & batched banks via CUDA centered decoder and verify numerical parity!
                    w13_dec_sc, _, _ = bank_mod._decode_bank_s8_centered(code, s13_sc.to(dev), 2 * d_exp, d_head, interop)
                    w13_dec_ba, _, _ = bank_mod._decode_bank_s8_centered(code, s13_ba.to(dev), 2 * d_exp, d_head, interop)
                    w2_dec_sc, _, _ = bank_mod._decode_bank_s8_centered(code, s2_sc.to(dev), d_head, d_exp, interop)
                    w2_dec_ba, _, _ = bank_mod._decode_bank_s8_centered(code, s2_ba.to(dev), d_head, d_exp, interop)

                    if not use_hessian:
                        self.assertTrue(torch.equal(s13_sc, s13_ba), f"{code} H=None W13 scalar vs batched mismatch")
                        self.assertTrue(torch.equal(s2_sc, s2_ba), f"{code} H=None W2 scalar vs batched mismatch")
                        self.assertTrue(torch.equal(w13_dec_sc, w13_dec_ba))
                        self.assertTrue(torch.equal(w2_dec_sc, w2_dec_ba))
                    else:
                        cos_w13 = torch.nn.functional.cosine_similarity(
                            w13_dec_sc.float().flatten(), w13_dec_ba.float().flatten(), dim=0
                        ).item()
                        cos_w2 = torch.nn.functional.cosine_similarity(
                            w2_dec_sc.float().flatten(), w2_dec_ba.float().flatten(), dim=0
                        ).item()
                        self.assertGreater(cos_w13, 0.98, f"{code} LDLQ W13 decode cos={cos_w13:.4f}")
                        self.assertGreater(cos_w2, 0.98, f"{code} LDLQ W2 decode cos={cos_w2:.4f}")

                    hw_sc = bank_mod.Fitq2HeadWeights(
                        code_w13=code, unit_w13=u13_sc, rot_in_w13=rot13_sc,
                        w13_streams=s13_sc, w13_s_row=sr13_sc, w13_sign_in=sin13_sc,
                        code_w2=code, unit_w2=u2_sc, rot_in_w2=rot2_sc,
                        w2_streams=s2_sc, w2_s_row=sr2_sc, w2_sign_in=sin2_sc,
                    )
                    hw_ba = bank_mod.Fitq2HeadWeights(
                        code_w13=code, unit_w13=u13_ba, rot_in_w13=rot13_ba,
                        w13_streams=s13_ba, w13_s_row=sr13_ba, w13_sign_in=sin13_ba,
                        code_w2=code, unit_w2=u2_ba, rot_in_w2=rot2_ba,
                        w2_streams=s2_ba, w2_s_row=sr2_ba, w2_sign_in=sin2_ba,
                    )
                    y_sc = bank_mod.execute_fitq2_head(x, hw_sc, rw, eb, top_k=2, route_scale=2.0, interop=interop)
                    y_ba = bank_mod.execute_fitq2_head(x, hw_ba, rw, eb, top_k=2, route_scale=2.0, interop=interop)
                    self.assertTrue(torch.isfinite(y_sc).all() and torch.isfinite(y_ba).all())
                    if not use_hessian:
                        self.assertTrue(torch.allclose(y_sc.float(), y_ba.float(), atol=1e-4, rtol=1e-4))
                    else:
                        cos_y = torch.nn.functional.cosine_similarity(
                            y_sc.float().flatten(), y_ba.float().flatten(), dim=0
                        ).item()
                        self.assertGreater(cos_y, 0.98, f"{code} LDLQ forward cos={cos_y:.4f}")
        self.assertEqual(batched_dispatch_count["n"], 8)
        self.assertEqual(batched_chol_count["n"], 4)

    def test_e2e_real_cuda_gptaq_and_dtype_conversion_parity(self):
        """End-to-end real CUDA GPTAQ (w2='full') -> CUDA load -> BF16/FP16/FP32 forward & direct MoE cosine."""
        import json
        from pathlib import Path
        import tempfile
        from safetensors.torch import save_file
        from magi2_fitq.config import Magi2Config, Magi2MHCConfig, Magi2MoEConfig
        from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
        from magi2_fitq.model.dit import Magi2Transformer
        from magi2_fitq.model.mhc import ForwardContext
        from magi2_fitq.model.sampling import Magi2Sequence
        from magi2_fitq.quantizer.quantize_magi2 import quantize_magi2_checkpoint

        dev = torch.device("cuda", torch.cuda.current_device())
        interop = get_fitq_interop()
        if not interop.cuda_rt.is_v2_inference_runtime_available(dev):
            self.skipTest("FITQ2 CUDA inference runtime unavailable on this GPU")

        cfg = Magi2Config(
            variant="preview", num_layers=4, hidden_size=64, head_dim=32, num_heads_q=2, num_heads_kv=2,
            video_in_channels=16, audio_in_channels=16, text_in_channels=32, intermediate_size=64,
            mm_layers=(0, 3), use_multimodal_rope=False, use_attn_sinks=True,
            swiglu_layout="interleaved", rms_norm_weight_bias=1.0, has_post_final_norm=True,
            audio_vae_type="stable_audio_open",
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=2, alpha_init=0.5),
            moe=Magi2MoEConfig(
                enabled=True, num_experts=4, top_k=2, route_scale=2.0, num_heads=2, moe_layers=(1, 2),
                expert_intermediate_size=32, shared_expert_intermediate_size=32,
                modality_specific_expert_intermediate_size=32, split_merge_intermediate_size=None,
            ),
        )
        torch.manual_seed(777)
        m_fp = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.bfloat16)
        # Verify zero uninitialized NaN parameters on freshly constructed BF16 model!
        self.assertTrue(all(torch.isfinite(p).all() for p in m_fp.parameters()))

        rev = {
            "mlp.gate_up_proj.weight": "mlp.up_gate_proj.weight",
            "mlp.shared_gate_up_proj.weight": "mlp.shared_expert_fc1.weight",
            "mlp.shared_down_proj.weight": "mlp.shared_expert_fc2.weight",
            "mlp.modality_gate_up_proj.weight": "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_down_proj.weight": "mlp.modality_specific_shared_expert_fc2.weight",
            "mlp.moe_mlp.router.weight": "mlp.moe_mlp.gate",
        }
        raw_hf = {}
        for k, v in m_fp.state_dict().items():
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
                for cs, hs in rev.items():
                    if k.endswith("." + cs):
                        mapped = k[: -len(cs)] + hs
                        break
                raw_hf[mapped] = v.contiguous()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root / "src", root / "out"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
            save_file(raw_hf, str(src / "model.safetensors"))
            calib_pt = root / "calib.pt"
            torch.save(
                {
                    "video_z0": [torch.randn(16, 2, 2, 2) for _ in range(2)],
                    "audio_z0": [torch.randn(4, 16) for _ in range(2)],
                    "text_feat": [torch.randn(5, 32) for _ in range(2)],
                    "fps": 12.5,
                },
                calib_pt,
            )
            quantize_magi2_checkpoint(
                src, out, preset_name="balanced", rot_in_max=64,
                compute_device=dev, calib_samples_path=calib_pt, gptaq_w2="full", interop=interop,
            )
            for dt_val in (torch.bfloat16, torch.float16):
                h = load_magi2_fitq2_checkpoint(
                    out,
                    load_mode="nvme_streaming",
                    core_offload="none",
                    activation_offload="none",
                    device=dev,
                    dtype=dt_val,
                    verify_hashes=True,
                    interop=interop,
                )
                try:
                    seq = Magi2Sequence(cfg, grid=(2, 2, 2), fps=12.5, audio_len=4, text=torch.randn(5, 32, device=dev), device=dev)
                    v_in = torch.randn(16, 2, 2, 2, device=dev, dtype=dt_val)
                    a_in = torch.randn(4, 16, device=dev, dtype=dt_val)
                    sv = torch.tensor([0.5, 0.5], device=dev)
                    m_gpu = m_fp.to(device=dev, dtype=dt_val)
                    self.assertEqual(m_gpu.compute_dtype, dt_val)
                    with torch.no_grad():
                        v_q, a_q = seq.forward(h.model, v_in, sv, a_in, 0.5)
                        v_r, a_r = seq.forward(m_gpu, v_in, sv, a_in, 0.5)
                        h_test = torch.randn(seq.total, cfg.hidden_size, device=dev, dtype=dt_val)
                        ctx = ForwardContext(seq.modality, seq.valid)
                        mlp_q = h.model.block.layers[1].mlp(h_test, ctx)
                        mlp_r = m_gpu.block.layers[1].mlp(h_test, ctx)
                    self.assertGreater(torch.nn.functional.cosine_similarity(v_q.float().flatten(), v_r.float().flatten(), dim=0).item(), 0.94)
                    self.assertGreater(torch.nn.functional.cosine_similarity(a_q.float().flatten(), a_r.float().flatten(), dim=0).item(), 0.94)
                    self.assertGreater(torch.nn.functional.cosine_similarity(mlp_q.float().flatten(), mlp_r.float().flatten(), dim=0).item(), 0.94)
                finally:
                    h.close()


if __name__ == "__main__":
    unittest.main()
