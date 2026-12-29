# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unit tests for atomic per-layer intermediate checkpointing and --resume recovery."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from magi2_fitq.config import magi2_preview_config
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.format import CORE_SHARD_NAME, MANIFEST_NAME, verify_manifest
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.quantizer.calib_flow import Block0CalibrationSample, build_flow_matching_block0_samples
from magi2_fitq.quantizer.quantize_magi2 import quantize_magi2_checkpoint
from tests.test_activation_offload_and_core_streaming import _fast_cpu_quantize_matrix


def _fake_probe_core(weight, hessian=None, **kw):
    n, k = int(weight.shape[0]), int(weight.shape[1])
    val = float(weight.float().pow(2).mean().item())
    return {
        "numel": n * k,
        "shape": [n, k],
        "rot_in": min(k & -k, int(kw.get("rot_in_max", 32))),
        "rot_out": 1,
        "err_low": val * 0.2,
        "err_high": val * 0.02,
        "sensitivity": val * 0.18,
        "low_code": kw.get("low_code", "fq1p75"),
        "high_code": kw.get("high_code", "fq4"),
    }


def _build_tiny_preview_source(src_dir: Path) -> tuple[object, list[Block0CalibrationSample]]:
    base = magi2_preview_config()
    cfg = replace(
        base,
        num_layers=3,
        hidden_size=64,
        head_dim=16,
        num_heads_q=4,
        num_heads_kv=2,
        intermediate_size=128,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        mm_layers=(0, 1, 2),
        moe=replace(
            base.moe,
            enabled=True,
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=32,
            shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
            split_merge_intermediate_size=None,
            moe_layers=(1, 2),
        ),
    )
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    torch.manual_seed(123)
    model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.02)
    sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}
    save_file(sd, str(src_dir / "model.safetensors"))

    samples = build_flow_matching_block0_samples(
        model,
        video_z0_list=[torch.randn(16, 2, 2, 2)],
        audio_z0_list=[torch.randn(4, 16)],
        text_feat_list=[torch.randn(3, 32)],
        sigmas=(0.5,),
        device="cpu",
    )
    return cfg, samples


class TestQuantizerResume(unittest.TestCase):
    def test_ldlq_interrupt_and_resume_matches_uninterrupted_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out_ref = root / "out_ref"
            out_res = root / "out_res"
            rdir = root / "out_res.resume"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                # 1. Uninterrupted reference LDLQ run
                quantize_magi2_checkpoint(
                    src,
                    out_ref,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    _allow_cpu_encoder=True,
                    interop=interop,
                )

                # 2. Simulate hard crash right after MoE layer 1 finishes!
                def _crash_on_layer1(l_idx: int, _sp: Path, _meta: dict) -> None:
                    if l_idx == 1:
                        raise RuntimeError("Simulated mid-quantization disconnect on layer 1")

                with self.assertRaisesRegex(RuntimeError, "Simulated mid-quantization"):
                    quantize_magi2_checkpoint(
                        src,
                        out_res,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_moe_shard_written=_crash_on_layer1,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                # Intermediate checkpoint MUST be preserved!
                self.assertTrue((rdir / "resume_state.json").is_file())
                self.assertFalse(out_res.exists())

                # Mismatched preset must be rejected cleanly
                with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                    quantize_magi2_checkpoint(
                        src,
                        out_res,
                        preset_name="balanced",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                # 3. Resume cleanly and verify bit-exact parity with uninterrupted run!
                seen_shards: list[int] = []
                quantize_magi2_checkpoint(
                    src,
                    out_res,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    resume_dir=rdir,
                    on_moe_shard_written=lambda li, _p, _m: seen_shards.append(li),
                    _allow_cpu_encoder=True,
                    interop=interop,
                )

            self.assertTrue(verify_manifest(out_res, verify_hashes=True)["ok"])
            self.assertEqual(sorted(seen_shards), [1, 2])
            self.assertFalse((out_res / "resume_state.json").exists())
            self.assertEqual(list(out_res.glob(".calib_hidden_after_layer_*.pt")), [])

            # Compare every tensor in core.safetensors & moe_layer_*.safetensors bit-for-bit!
            for fname in (CORE_SHARD_NAME, "moe_layer_01.safetensors", "moe_layer_02.safetensors"):
                with safe_open(str(out_ref / fname), framework="pt", device="cpu") as f1, safe_open(
                    str(out_res / fname), framework="pt", device="cpu"
                ) as f2:
                    self.assertEqual(sorted(f1.keys()), sorted(f2.keys()))
                    for k in f1.keys():
                        self.assertTrue(torch.equal(f1.get_tensor(k), f2.get_tensor(k)), f"Mismatch on {fname}:{k}")

    def test_probe_only_interrupt_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            sens_ref = root / "sens_ref.json"
            sens_res = root / "sens_res.json"
            rdir = root / "probe.resume"
            _, samples = _build_tiny_preview_source(src)

            with mock.patch("magi2_fitq.quantizer.quantize_magi2.probe_core_linear_sensitivity", side_effect=_fake_probe_core):
                quantize_magi2_checkpoint(
                    src,
                    None,
                    preset_name="ultra",
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    probe_only=True,
                    save_sensitivity_path=sens_ref,
                    _allow_cpu_encoder=True,
                )
                # Run with resume_dir (end-to-end clean cleanup)
                quantize_magi2_checkpoint(
                    src,
                    None,
                    preset_name="ultra",
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    probe_only=True,
                    save_sensitivity_path=sens_res,
                    resume_dir=rdir,
                    _allow_cpu_encoder=True,
                )
            self.assertFalse(rdir.exists())
            d1 = json.loads(sens_ref.read_text(encoding="utf-8"))
            d2 = json.loads(sens_res.read_text(encoding="utf-8"))
            self.assertEqual(sorted(d1["layer_stats"].keys()), sorted(d2["layer_stats"].keys()))


if __name__ == "__main__":
    unittest.main()
