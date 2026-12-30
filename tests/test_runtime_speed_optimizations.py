# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Parity and safety tests for runtime optimizations (Triton mHC, lock-free scatter, coalesced pread, zero-D2H Core stager)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch
from torch import nn

from magi2_fitq.kernels.triton_grouped_int8 import (
    route_head_tokens,
    route_head_tokens_with_order,
    triton_moe_weighted_sum,
)
from magi2_fitq.kernels.triton_mhc import (
    can_use_triton_mhc,
    triton_flagship_mhc_post,
    triton_flagship_mhc_pre,
)
from magi2_fitq.loader.nvme_streamer import _PinnedSafeTensorsReader
from magi2_fitq.model.dit import _ZeroD2HCoreStager
from magi2_fitq.model.mhc import FlagshipHyperConnection, ForwardContext, rms_norm, sinkhorn_knopp_from_logits


class TestRuntimeSpeedOptimizations(unittest.TestCase):
    def test_coalesced_pread_matches_exact_tensors_and_sha256(self) -> None:
        torch.manual_seed(42)
        raw = {
            "a.weight": torch.randint(-1000, 1000, (128, 64), dtype=torch.int32),
            "b.scale": torch.randn((128,), dtype=torch.float32),
            "c.bf16": torch.randn((33, 17), dtype=torch.bfloat16),
            "d.tiny": torch.tensor([1, 2, 3], dtype=torch.uint8),
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test_coalesced.safetensors"
            save_file(raw, str(p))
            fd = os.open(str(p), os.O_RDONLY)
            try:
                reader = _PinnedSafeTensorsReader(fd, io_threads=4)
                keys = sorted(reader.keys())
                h_coal = hashlib.sha256()
                got, _ = reader.read_tensors_coalesced(keys, hash_updater=h_coal)
                h_ref = hashlib.sha256()
                for k in keys:
                    self.assertTrue(torch.equal(got[k], raw[k]), f"Mismatch for {k}")
                    h_ref.update(k.encode("utf-8"))
                    h_ref.update(b"\x00")
                    h_ref.update(reader.read_raw_span(k))
                self.assertEqual(h_coal.hexdigest(), h_ref.hexdigest())
                reader.close_direct_fd()
            finally:
                os.close(fd)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton mHC parity")
    def test_triton_mhc_pre_and_post_parity(self) -> None:
        dev = torch.device("cuda:0")
        if torch.cuda.get_device_capability(dev)[0] < 8:
            self.skipTest("SM80+ required")
        for num_modality in (1, 3):
            torch.manual_seed(123 + num_modality)
            t_len, n_s, c_dim = 193, 4, 512
            s = torch.randn((t_len, n_s, c_dim), device=dev, dtype=torch.bfloat16)
            branch = torch.randn((t_len, c_dim), device=dev, dtype=torch.bfloat16)
            modality = torch.cat([
                torch.zeros(100, dtype=torch.long, device=dev),
                torch.ones(60, dtype=torch.long, device=dev),
                torch.full((33,), 2, dtype=torch.long, device=dev),
            ])
            ctx = ForwardContext(modality, t_len)
            mhc = FlagshipHyperConnection(n_s, c_dim, num_modality).to(dev)
            with torch.no_grad():
                mhc.proj.weight.normal_(0.0, 0.05)
                mhc.bias.normal_(0.0, 0.1)

                self.assertTrue(can_use_triton_mhc(s))
                hp_t, hr_t, mix_t = triton_flagship_mhc_pre(
                    s, mhc.proj.weight, None, mhc.bias, ctx.sizes, num_modality,
                    sinkhorn_iters=mhc.sinkhorn_iters, sinkhorn_eps=mhc.sinkhorn_eps,
                )
                x_f = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
                h_f = mhc.proj(x_f, ctx.sizes if num_modality > 1 else [t_len]).float() + mhc.bias.float()
                pre_f, post_f, res_f = h_f.split([n_s, n_s, n_s * n_s], dim=-1)
                m_f = sinkhorn_knopp_from_logits(
                    res_f.view(t_len, n_s, n_s),
                    num_iters=mhc.sinkhorn_iters,
                    eps=mhc.sinkhorn_eps,
                    use_row_softmax_init=True,
                )
                hp_ref = (2.0 * torch.sigmoid(post_f)).to(torch.bfloat16)
                hr_ref = m_f.to(torch.bfloat16)
                mix_ref = torch.einsum("tn,tnc->tc", torch.sigmoid(pre_f).to(torch.bfloat16).float(), s.float()).to(torch.bfloat16)

                self.assertLess((hp_t.float() - hp_ref.float()).abs().max().item(), 2e-2)
                self.assertLess((hr_t.float() - hr_ref.float()).abs().max().item(), 2e-2)
                self.assertLess((mix_t.float() - mix_ref.float()).abs().max().item(), 5e-2)

                post_ref = (
                    torch.einsum("tij,tjc->tic", hr_t.float(), s.float())
                    + torch.einsum("tn,tc->tnc", hp_t.float(), branch.float())
                ).to(torch.bfloat16)
                post_oop = triton_flagship_mhc_post(s, branch, hp_t, hr_t, inplace=False)
                s_copy = s.clone()
                post_ip = triton_flagship_mhc_post(s_copy, branch, hp_t, hr_t, inplace=True)
                self.assertEqual(post_ip.data_ptr(), s_copy.data_ptr())
                self.assertTrue(torch.allclose(post_oop.float(), post_ref.float(), atol=2e-2, rtol=2e-2))
                self.assertTrue(torch.equal(post_oop, post_ip))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton weighted sum parity")
    def test_triton_moe_weighted_sum_parity(self) -> None:
        dev = torch.device("cuda:0")
        torch.manual_seed(7)
        s_len, d_head, num_experts, top_k = 513, 512, 64, 8
        x = torch.randn((s_len, d_head), device=dev, dtype=torch.bfloat16)
        rw = torch.randn((num_experts, d_head), device=dev, dtype=torch.float32) * 0.1
        eb = torch.randn((num_experts,), device=dev, dtype=torch.float32) * 0.05

        g0, p0, off0 = route_head_tokens(x, rw, eb, top_k=top_k, route_scale=1.0)
        g1, p1, off1, order, topk_probs = route_head_tokens_with_order(x, rw, eb, top_k=top_k, route_scale=1.0)
        self.assertTrue(torch.equal(off0, off1))
        self.assertTrue(torch.equal(g0, g1))
        self.assertTrue(torch.allclose(p0, p1))

        y_sorted = torch.randn((s_len * top_k, d_head), device=dev, dtype=torch.bfloat16)
        ref_acc = torch.zeros((s_len, d_head), device=dev, dtype=torch.float32)
        ref_acc.index_add_(0, g1.long(), y_sorted.float() * p1[:, None])
        ref = ref_acc.to(torch.bfloat16)

        got = triton_moe_weighted_sum(y_sorted, order, topk_probs, out_dtype=torch.bfloat16)
        self.assertIsNotNone(got)
        assert got is not None
        self.assertTrue(torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=2e-2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Zero-D2H Core stager test")
    def test_zero_d2h_core_stager_preserves_cpu_originals(self) -> None:
        dev = torch.device("cuda:0")
        mod = nn.Sequential(nn.Linear(256, 256, bias=True), nn.Linear(256, 128, bias=False)).eval()
        orig_ptrs = [p.data_ptr() for p in mod.parameters()]
        orig_copies = [p.detach().clone() for p in mod.parameters()]
        x = torch.randn((16, 256), device=dev)

        stager = _ZeroD2HCoreStager(dev)
        try:
            with stager.mount_module(mod, layer_idx=0):
                self.assertTrue(all(p.device.type == "cuda" for p in mod.parameters()))
                y = mod(x)
                self.assertEqual(tuple(y.shape), (16, 128))
            self.assertTrue(all(p.device.type == "cpu" for p in mod.parameters()))
            self.assertEqual([p.data_ptr() for p in mod.parameters()], orig_ptrs)
            for p, ref in zip(mod.parameters(), orig_copies):
                self.assertTrue(torch.equal(p, ref))
        finally:
            stager.close()


if __name__ == "__main__":
    unittest.main()
