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


if __name__ == "__main__":
    unittest.main()
