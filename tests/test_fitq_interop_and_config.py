# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CPU-only tests for `fitq_interop`, `Magi2Config`, `key_mapper`, and size plans."""

from __future__ import annotations

import unittest

import torch

from magi2_fitq.config import (
    config_from_dict,
    detect_variant_from_keys,
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.key_mapper import (
    canonicalize_core_layer_state_dict,
    extract_canonical_head_experts,
    is_protected_non_quant_key,
)
from magi2_fitq.quantizer.quantize_magi2 import estimate_quantized_plan


class TestFitqInteropAndConfig(unittest.TestCase):
    def test_fitq_interop_v2_codes(self):
        interop = get_fitq_interop()
        summary = interop.summary()
        self.assertEqual(len(summary["v2_codes"]), 15)
        self.assertEqual(len(summary["zero_centre_v2_codes"]), 13)
        self.assertTrue(interop.is_zero_centre_v2_code("fq2p5"))
        self.assertTrue(interop.is_zero_centre_v2_code("fq3"))
        self.assertTrue(interop.is_zero_centre_v2_code("fq6"))
        self.assertFalse(interop.is_zero_centre_v2_code("fq5"))

    def test_verified_variant_configs_and_roundtrip(self):
        prev = magi2_preview_config()
        ref = magi2_refiner_config()
        flag = magi2_flagship_config()

        self.assertEqual((prev.hidden_size, prev.moe.num_heads, prev.moe_d_head, prev.moe.expert_intermediate_size),
                         (3072, 12, 256, 1280))
        self.assertEqual(prev.intermediate_size, 8192)
        self.assertEqual(prev.swiglu_layout, "interleaved")
        self.assertTrue(prev.has_post_final_norm)

        self.assertEqual((ref.num_layers, ref.hidden_size, ref.moe.enabled, ref.mhc.enabled),
                         (30, 4096, False, False))

        self.assertEqual((flag.hidden_size, flag.moe.num_heads, flag.moe_d_head, flag.moe.expert_intermediate_size),
                         (6144, 16, 512, 2048))
        self.assertEqual(flag.moe_input_width, 8192)
        self.assertEqual(flag.swiglu_layout, "chunked")
        self.assertFalse(flag.has_post_final_norm)

        for cfg in (prev, ref, flag):
            rt = config_from_dict(cfg.to_dict())
            self.assertEqual(rt, cfg)

    def test_variant_detection_and_protected_keys(self):
        self.assertEqual(detect_variant_from_keys({"block.layers.2.mlp.moe_mlp.W_gate_up"}), "flagship")
        self.assertEqual(detect_variant_from_keys({"block.layers.2.mlp.moe_mlp.W_gate"}), "preview")
        self.assertEqual(detect_variant_from_keys({"block.layers.0.mlp.up_gate_proj.weight"}), "refiner")

        for k in (
            "pre_adapter.video_embedder.weight",
            "post_adapter.final_linear_audio.weight",
            "block.layers.2.mhc_attn.proj.weight",
            "block.layers.2.mhc_phi_fused_attn",
            "block.layers.2.attention.sinks",
            "block.layers.2.attention.linear_g.weight",
            "block.layers.2.mlp.moe_mlp.router.weight",
            "block.layers.2.mlp.moe_mlp.router.expert_bias",
        ):
            self.assertTrue(is_protected_non_quant_key(k), k)
        self.assertFalse(is_protected_non_quant_key("block.layers.2.attention.linear_qkv.weight"))

    def test_preview_and_flagship_key_mapping(self):
        # Preview router EMA bias preference + sinks squeeze + FC rename
        raw_prev = {
            "block.layers.2.attention.sinks": torch.ones(1, 24),
            "block.layers.2.mlp.shared_expert_fc1.weight": torch.randn(16, 16),
            "block.layers.2.mlp.moe_mlp.gate": torch.randn(32, 16),
            "block.layers.2.mlp.moe_mlp.router.expert_bias": torch.zeros(32),
            "block.layers.2.mlp.moe_mlp.router.expert_bias_ema": torch.full((32,), 0.25),
        }
        canon = canonicalize_core_layer_state_dict(raw_prev, "preview")
        self.assertEqual(tuple(canon["block.layers.2.attention.sinks"].shape), (24,))
        self.assertIn("block.layers.2.mlp.shared_gate_up_proj.weight", canon)
        self.assertIn("block.layers.2.mlp.moe_mlp.router.weight", canon)
        self.assertTrue(torch.allclose(canon["block.layers.2.mlp.moe_mlp.router.expert_bias"], torch.full((32,), 0.25)))

        # Preview transposed W_gate/W_up/W_down -> canonical [E, 2*I, D] and [E, D, I]
        mini_prev = config_from_dict({
            **magi2_preview_config().to_dict(),
            "hidden_size": 32,
            "moe": {
                **magi2_preview_config().to_dict()["moe"],
                "num_heads": 2,
                "num_experts": 4,
                "expert_intermediate_size": 16,
                "split_merge_intermediate_size": None,
            },
        })
        wg = torch.randn(8, 16, 16)
        wu = torch.randn(8, 16, 16)
        wd = torch.randn(8, 16, 16)
        w13, w2 = extract_canonical_head_experts(
            {
                "block.layers.2.mlp.moe_mlp.W_gate": wg,
                "block.layers.2.mlp.moe_mlp.W_up": wu,
                "block.layers.2.mlp.moe_mlp.W_down": wd,
            },
            layer_idx=2,
            head_idx=1,
            config=mini_prev,
        )
        self.assertEqual(tuple(w13.shape), (4, 32, 16))
        self.assertEqual(tuple(w2.shape), (4, 16, 16))
        self.assertTrue(torch.equal(w13[:, :16, :], wg[4:8].transpose(-1, -2)))
        self.assertTrue(torch.equal(w13[:, 16:, :], wu[4:8].transpose(-1, -2)))
        self.assertTrue(torch.equal(w2, wd[4:8].transpose(-1, -2)))

    def test_size_plans_reasonable(self):
        prev_plan = estimate_quantized_plan(magi2_preview_config(), "compact")
        flag_plan = estimate_quantized_plan(magi2_flagship_config(), "compact")
        self.assertGreater(prev_plan["total_gb"], 25.0)
        self.assertLess(prev_plan["total_gb"], 55.0)
        self.assertGreater(flag_plan["total_gb"], 130.0)
        self.assertLess(flag_plan["total_gb"], 190.0)
        self.assertTrue(prev_plan["expert_zero_centre"])
        self.assertTrue(flag_plan["expert_zero_centre"])


if __name__ == "__main__":
    unittest.main()
