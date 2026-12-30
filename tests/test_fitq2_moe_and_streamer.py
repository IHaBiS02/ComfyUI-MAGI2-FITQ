# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only tests for FITQ 2.0 3D MoE bank, head-shared sign_in, NVMe streamer, and manifest verify."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from magi2_fitq.config import Magi2Config, Magi2MHCConfig, Magi2MoEConfig, Magi2SamplingConfig
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights, execute_fitq2_head
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    read_moe_layer_shard,
    read_moe_layer_shard_bytes,
    sha256_file,
    verify_manifest,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.loader.nvme_streamer import Magi2MoELayerStreamer
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.mhl_moe import MultiHeadMoE
from magi2_fitq.model.sampling import Magi2Sequence
from magi2_fitq.quantizer.head_ldlq import make_head_shared_sign_in


def _make_valid_synthetic_head_bank(
    code: str,
    *,
    num_experts: int,
    d_head: int,
    d_expert: int,
    layer_idx: int,
    head_idx: int,
    seed: int,
) -> tuple[Fitq2HeadWeights, torch.Tensor, torch.Tensor]:
    """Generate deterministic valid FITQ 2.0 streams on CPU and return `(head_weights, exact_w13_orig, exact_w2_orig)`."""
    interop = get_fitq_interop()
    spec = interop.spec._spec(code)
    rng = np.random.default_rng(seed)

    def _build_bank(n_out: int, k_in: int, role: str):
        nt_n, nt_k = n_out // 16, k_in // 16
        # Random valid uint32 stream words; all full 16x16 tiles have zero pad bits.
        raw_u32 = rng.integers(0, 2**31 - 1, size=(num_experts, nt_n, nt_k * spec.W), dtype=np.uint32)
        s_row = torch.from_numpy(rng.uniform(0.05, 0.20, size=(num_experts, n_out)).astype(np.float32))
        rot_in = min(k_in & -k_in, 1024)
        sign_in = make_head_shared_sign_in(layer_idx, head_idx, role, k_in, rot_in, interop)
        sign_u8 = None if sign_in is None else sign_in.view(torch.uint8)

        # Decode exact unrotated original-basis FP32 weights via fitq_comfy reference
        tiles = interop.spec.decode_tiles(spec, raw_u32.reshape(-1, spec.W))
        q_u8 = tiles.reshape(num_experts, nt_n, nt_k, 16, 16).transpose(0, 1, 3, 2, 4).reshape(num_experts, n_out, k_in)
        w_rot = (torch.from_numpy(q_u8.astype(np.float32)) - float(spec.centre)) * float(spec.default_unit) * s_row[:, :, None]
        w_orig = torch.empty_like(w_rot)
        for e in range(num_experts):
            w_orig[e] = interop.hadamard.inv_rotate_out(w_rot[e], sign_u8, rot_in) if rot_in > 1 else w_rot[e]
        streams_i32 = torch.from_numpy(raw_u32.view(np.int32))
        return streams_i32, s_row, sign_in, rot_in, w_orig

    s13, sr13, sin13, r13, w13_orig = _build_bank(2 * d_expert, d_head, "w13")
    s2, sr2, sin2, r2, w2_orig = _build_bank(d_head, d_expert, "w2")
    hw = Fitq2HeadWeights(
        code_w13=code,
        unit_w13=float(spec.default_unit),
        rot_in_w13=r13,
        w13_streams=s13,
        w13_s_row=sr13,
        w13_sign_in=sin13,
        code_w2=code,
        unit_w2=float(spec.default_unit),
        rot_in_w2=r2,
        w2_streams=s2,
        w2_s_row=sr2,
        w2_sign_in=sin2,
    )
    return hw, w13_orig, w2_orig


class TestFitq2MoEAndStreamer(unittest.TestCase):
    def test_fitq2_head_bank_matches_exact_dense_reference_across_codes(self):
        """Verify both zero-centre (`fq2p5`, `fq3`, `fq4`, `fq6`) and non-zero-centre (`fq5`) FITQ 2.0 codes."""
        torch.manual_seed(123)
        e_cnt, d_head, d_expert, seq_len = 4, 32, 32, 24
        x_h = torch.randn(seq_len, d_head, dtype=torch.float32)
        rw = torch.randn(e_cnt, d_head, dtype=torch.float32) * 0.2
        eb = torch.randn(e_cnt, dtype=torch.float32) * 0.05

        for code in ("fq2p5", "fq3", "fq4", "fq5", "fq6"):
            hw, w13_orig, w2_orig = _make_valid_synthetic_head_bank(
                code, num_experts=e_cnt, d_head=d_head, d_expert=d_expert, layer_idx=2, head_idx=0, seed=42
            )
            y_fitq = execute_fitq2_head(
                x_h, hw, rw, eb, top_k=2, route_scale=2.5
            )

            # Exact dense reference using the unrotated decoded FP32 weights
            mini_cfg = Magi2Config(
                variant="preview",
                num_layers=4,
                hidden_size=d_head,
                head_dim=16,
                num_heads_q=2,
                num_heads_kv=2,
                moe=Magi2MoEConfig(
                    enabled=True,
                    num_experts=e_cnt,
                    top_k=2,
                    route_scale=2.5,
                    num_heads=1,
                    moe_layers=(2,),
                    expert_intermediate_size=d_expert,
                    shared_expert_intermediate_size=16,
                    modality_specific_expert_intermediate_size=16,
                    split_merge_intermediate_size=None,
                ),
            )
            moe_ref = MultiHeadMoE(mini_cfg, layer_idx=2, allocate_dense_experts=True, dtype=torch.float32)
            with torch.no_grad():
                moe_ref.router.weight.copy_(rw)
                moe_ref.router.expert_bias.copy_(eb)
                moe_ref.W_gate_up.copy_(w13_orig)
                moe_ref.W_down.copy_(w2_orig)
            y_ref = moe_ref(x_h)

            cos = torch.nn.functional.cosine_similarity(y_fitq.flatten(), y_ref.flatten(), dim=0).item()
            rel_l2 = (
                (y_fitq.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-8)
            ).item()
            self.assertGreater(cos, 0.998, f"code={code} cosine={cos:.6f}")
            self.assertLess(rel_l2, 0.06, f"code={code} rel_l2={rel_l2:.6f}")

    def test_sharded_checkpoint_resident_vs_nvme_streaming_bit_exact(self):
        torch.manual_seed(99)
        cfg = Magi2Config(
            variant="preview",
            num_layers=4,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=2,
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
            mhc=Magi2MHCConfig(enabled=True, style="preview", num_stream=4),
            moe=Magi2MoEConfig(
                enabled=True,
                num_experts=4,
                top_k=2,
                route_scale=2.0,
                num_heads=2,
                moe_layers=(1, 2),
                expert_intermediate_size=32,
                shared_expert_intermediate_size=16,
                modality_specific_expert_intermediate_size=16,
                split_merge_intermediate_size=None,
            ),
            sampling=Magi2SamplingConfig(vae_stride=(4, 4, 4), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "mini_preview_fitq2"
            ckpt_dir.mkdir(parents=True)

            # Build model & write core.safetensors + moe_layer_01/02.safetensors
            model_src = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
            for p in model_src.parameters():
                torch.nn.init.normal_(p, std=0.02)
            core_path = ckpt_dir / CORE_SHARD_NAME
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in model_src.state_dict().items()},
                str(core_path),
                metadata={"format": FORMAT_VERSION},
            )
            core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}

            moe_metas = []
            for l_idx in cfg.moe.moe_layers:
                heads = []
                for h_idx in range(cfg.moe.num_heads):
                    hw, _, _ = _make_valid_synthetic_head_bank(
                        "fq3",
                        num_experts=cfg.moe.num_experts,
                        d_head=cfg.moe_d_head,
                        d_expert=cfg.moe.expert_intermediate_size,
                        layer_idx=l_idx,
                        head_idx=h_idx,
                        seed=100 * l_idx + h_idx,
                    )
                    heads.append(hw)
                meta = write_moe_layer_shard(
                    ckpt_dir,
                    l_idx,
                    heads,
                    num_experts=cfg.moe.num_experts,
                    d_head=cfg.moe_d_head,
                    d_expert=cfg.moe.expert_intermediate_size,
                )
                moe_metas.append(meta)
                # Verify disk & bytes readers agree
                r1 = read_moe_layer_shard(ckpt_dir / meta["file"], l_idx, cfg.moe.num_heads)
                r2 = read_moe_layer_shard_bytes((ckpt_dir / meta["file"]).read_bytes(), l_idx, cfg.moe.num_heads)
                self.assertTrue(torch.equal(r1[0].w13_streams, r2[0].w13_streams))

            write_manifest(ckpt_dir, cfg, core_meta, moe_metas)
            rep = verify_manifest(ckpt_dir, verify_hashes=True)
            self.assertTrue(rep["ok"], rep["errors"])

            # Load in BOTH resident and nvme_streaming modes and verify bit-exact equality
            h_res = load_magi2_fitq2_checkpoint(ckpt_dir, load_mode="resident", device="cpu", dtype=torch.float32)
            h_nvme = load_magi2_fitq2_checkpoint(ckpt_dir, load_mode="nvme_streaming", device="cpu", dtype=torch.float32)
            try:
                grid = (2, 2, 2)
                video = torch.randn(cfg.video_in_channels, *grid)
                audio = torch.randn(3, cfg.audio_in_channels)
                text = torch.randn(4, cfg.text_in_channels)
                seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text, device="cpu")
                vt = torch.tensor([0.5, 0.5])

                v_res, a_res = seq.forward(h_res.model, video, vt, audio, 0.5)
                v_nvme, a_nvme = seq.forward(h_nvme.model, video, vt, audio, 0.5)
                self.assertTrue(torch.equal(v_res, v_nvme))
                self.assertTrue(torch.equal(a_res, a_nvme))
                assert h_nvme.streamer is not None
                self.assertEqual(h_nvme.streamer.stats["disk_reads"], 2)
                self.assertEqual(h_nvme.streamer.stats["layers_released"], 2)
            finally:
                h_res.close()
                h_nvme.close()

            # Verify core_offload="layer" (CUDA) matches core_offload="none" bit-exactly & leaves 0 GPU params
            if torch.cuda.is_available() and os.environ.get("MAGI2_RUN_CUDA_TESTS") == "1":
                h_gpu_none = load_magi2_fitq2_checkpoint(
                    ckpt_dir, load_mode="nvme_streaming", core_offload="none", device="cuda:0", dtype=torch.bfloat16
                )
                h_gpu_off = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    core_offload="layer",
                    activation_offload="none",
                    device="cuda:0",
                    dtype=torch.bfloat16,
                )
                try:
                    self.assertEqual(h_gpu_none.core_offload, "none")
                    self.assertEqual(h_gpu_off.core_offload, "layer")
                    self.assertTrue(h_gpu_off.model.core_offload_enabled)
                    self.assertEqual(h_gpu_off.model.execution_device, torch.device("cuda:0"))
                    # Every core parameter & buffer stays in CPU RAM at rest!
                    self.assertTrue(all(p.device.type == "cpu" for p in h_gpu_off.model.parameters()))
                    self.assertTrue(all(b.device.type == "cpu" for b in h_gpu_off.model.buffers()))

                    grid = (2, 2, 2)
                    video_g = torch.randn(cfg.video_in_channels, *grid, device="cuda:0")
                    audio_g = torch.randn(3, cfg.audio_in_channels, device="cuda:0")
                    text_g = torch.randn(4, cfg.text_in_channels, device="cuda:0")
                    seq_g = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text_g, device="cuda:0")
                    vt_g = torch.tensor([0.5, 0.5], device="cuda:0")

                    v_none, a_none = seq_g.forward(h_gpu_none.model, video_g, vt_g, audio_g, 0.5)
                    v_off, a_off = seq_g.forward(h_gpu_off.model, video_g, vt_g, audio_g, 0.5)
                    self.assertLessEqual(float((v_none - v_off).abs().max().item()), 1e-4)
                    self.assertLessEqual(float((a_none - a_off).abs().max().item()), 1e-4)
                    # Still zero parameters stranded on GPU after forward()!
                    self.assertTrue(all(p.device.type == "cpu" for p in h_gpu_off.model.parameters()))
                    self.assertTrue(all(b.device.type == "cpu" for b in h_gpu_off.model.buffers()))
                finally:
                    h_gpu_none.close()
                    h_gpu_off.close()

            # Verify _resolve_core_offload auto policy deterministically on CPU/CUDA
            from magi2_fitq.loader.model_loader import _resolve_core_offload

            self.assertEqual(_resolve_core_offload("layer", torch.device("cpu"), 10 << 30), "none")
            self.assertEqual(_resolve_core_offload("none", torch.device("cuda:0"), 100 << 30), "none")
            self.assertEqual(_resolve_core_offload("layer", torch.device("cuda:0"), 1 << 20), "layer")
            if torch.cuda.is_available():
                self.assertEqual(_resolve_core_offload("auto", torch.device("cuda:0"), 1 << 40), "layer")

            # Plant 1-byte corruption in moe_layer_01 and verify manifest check FAILS loudly
            p1 = ckpt_dir / "moe_layer_01.safetensors"
            data = bytearray(p1.read_bytes())
            data[-1] ^= 0xFF
            p1.write_bytes(bytes(data))
            bad_rep = verify_manifest(ckpt_dir, verify_hashes=True)
            self.assertFalse(bad_rep["ok"])


if __name__ == "__main__":
    unittest.main()
