# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Comprehensive tests for MAGI-2 FITQ 2.0 zero-dequantization runtime LoRA support & ComfyUI node."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from magi2_fitq.config import Magi2Config, Magi2MHCConfig, Magi2MoEConfig, Magi2SamplingConfig
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    MANIFEST_NAME,
    merge_sharded_to_single_safetensors,
    moe_shard_name,
    sha256_file,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.lora import (
    activate_lora_stack,
    apply_lora_to_handle,
    load_magi2_lora_file,
    load_magi2_lora_state_dict,
)
from magi2_fitq.loader.model_loader import (
    Fitq2LinearModule,
    Magi2ModelHandle,
    _attach_fitq2_linear,
    load_magi2_fitq2_checkpoint,
)
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.mhc import AUDIO, TEXT, VIDEO, ForwardContext
from magi2_fitq.nodes import (
    MAGI2EmptyAVLatent,
    MAGI2FITQLoRALoader,
    MAGI2Sampler,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from magi2_fitq.quantizer.head_ldlq import make_head_shared_sign_in
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank


def _tiny_moe_config(*, variant: str = "flagship", swiglu_layout: str = "chunked") -> Magi2Config:
    return Magi2Config(
        variant=variant,  # type: ignore[arg-type]
        num_layers=2,
        hidden_size=32,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=1,
        video_in_channels=8,
        audio_in_channels=8,
        text_in_channels=16,
        intermediate_size=32,
        mm_layers=(0,),
        use_multimodal_rope=(variant == "flagship"),
        use_attn_sinks=True,
        swiglu_layout=swiglu_layout,  # type: ignore[arg-type]
        has_post_final_norm=(variant != "flagship"),
        mhc=Magi2MHCConfig(
            enabled=True,
            style="flagship" if variant == "flagship" else "preview",
            num_stream=4,
        ),
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=4,
            top_k=2,
            route_scale=1.5,
            num_heads=2,
            moe_layers=(1,),
            expert_intermediate_size=16,
            shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16,
            split_merge_intermediate_size=None,
        ),
        sampling=Magi2SamplingConfig(vae_stride=(4, 16, 16), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
    )


def _make_sample_inputs(cfg: Magi2Config, *, seed: int = 123, dtype: torch.dtype = torch.float32):
    g = torch.Generator().manual_seed(seed)
    n_vid, n_aud, n_txt = 6, 4, 3
    total = n_vid + n_aud + n_txt
    x = torch.randn((total, max(cfg.video_in_channels, cfg.audio_in_channels)), generator=g, dtype=dtype)
    text = torch.randn((n_txt, cfg.text_in_channels), generator=g, dtype=dtype)
    first = 1 if cfg.use_multimodal_rope else 0
    coords = torch.zeros((total, first + 9), dtype=torch.float32)
    if first:
        coords[:, 0] = torch.tensor([0.0] * n_vid + [1.0] * n_aud + [2.0] * n_txt)
    coords[:, first : first + 3] = torch.randn((total, 3), generator=g, dtype=torch.float32)
    coords[:, first + 3 : first + 9] = 2.0
    modality = torch.tensor([VIDEO] * n_vid + [AUDIO] * n_aud + [TEXT] * n_txt, dtype=torch.long)
    tf = torch.randn((total, cfg.sampling.time_channel_dim), generator=g, dtype=dtype)
    return x, text, coords, modality, tf, n_vid + n_aud


def _quantize_2d_for_test(w: torch.Tensor, code: str = "fq4", rot_in: int = 16, seed: int = 42):
    interop = get_fitq_interop()
    spec = interop.spec._spec(code)
    n_out, k_in = int(w.shape[0]), int(w.shape[1])
    rng = np.random.default_rng(seed + n_out * 31 + k_in)
    raw_u32 = rng.integers(1, 2**31 - 1, size=(n_out // 16, (k_in // 16) * spec.W), dtype=np.uint32)
    streams = torch.from_numpy(raw_u32.view(np.int32))
    s_row = w.float().pow(2).mean(dim=1).sqrt().clamp_min(1e-3).to(torch.float32)
    sign_in = make_head_shared_sign_in(0, 0, f"lora-test-{n_out}-{k_in}", k_in, rot_in, interop) if rot_in > 1 else None
    conf = {
        "format": "fitq2",
        "code": code,
        "unit": float(spec.default_unit),
        "rot_in": int(rot_in),
        "rot_out": 1,
    }
    return streams, s_row, sign_in, None, conf


def _save_fitq2_test_checkpoint(ckpt_dir: Path, cfg: Magi2Config, model: Magi2Transformer) -> None:
    """Export a real FITQ 2.0 sharded checkpoint (`core.safetensors` + `moe_layer_01.safetensors` + manifest)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    core_tensors: dict[str, torch.Tensor] = {}
    quant_targets = {
        "block.layers.1.attention.linear_qkv",
        "block.layers.1.attention.linear_proj",
        "block.layers.1.mlp.split_linear",
        "block.layers.1.mlp.merge_linear",
        "block.layers.1.mlp.shared_gate_up_proj",
        "block.layers.1.mlp.shared_down_proj",
    }
    skip_keys = {"block.layers.1.mlp.moe_mlp.W_gate_up", "block.layers.1.mlp.moe_mlp.W_down"}
    for idx, mp in enumerate(sorted(quant_targets)):
        w = sd[f"{mp}.weight"].float()
        st, sr, sin, sout, conf = _quantize_2d_for_test(w, code="fq4", rot_in=16, seed=100 + idx)
        core_tensors[f"{mp}.weight"] = st.contiguous()
        core_tensors[f"{mp}.weight_scale"] = sr.contiguous()
        if sin is not None:
            core_tensors[f"{mp}.weight_sign_in"] = sin.contiguous()
        if sout is not None:
            core_tensors[f"{mp}.weight_sign_out"] = sout.contiguous()
        core_tensors[f"{mp}.comfy_quant"] = torch.tensor(
            list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8
        )
        skip_keys.add(f"{mp}.weight")

    for k, v in sd.items():
        if k in skip_keys:
            continue
        core_tensors[k] = v.detach().cpu().contiguous()
    core_path = ckpt_dir / CORE_SHARD_NAME
    save_file(core_tensors, str(core_path), metadata={"format": FORMAT_VERSION})
    core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}

    # Build valid FITQ2 MoE shard for layer 1
    heads: list[Fitq2HeadWeights] = []
    for h_i in range(cfg.moe.num_heads):
        hw, _, _ = _make_valid_synthetic_head_bank(
            "fq4",
            num_experts=cfg.moe.num_experts,
            d_head=cfg.moe_d_head,
            d_expert=cfg.moe.expert_intermediate_size,
            layer_idx=1,
            head_idx=h_i,
            seed=700 + h_i,
        )
        heads.append(hw)
    moe_meta = write_moe_layer_shard(
        ckpt_dir,
        1,
        heads,
        num_experts=cfg.moe.num_experts,
        d_head=cfg.moe_d_head,
        d_expert=cfg.moe.expert_intermediate_size,
    )
    write_manifest(ckpt_dir, cfg, core_meta, [moe_meta], quant_summary={"preset": "test_lora"})


class TestMagi2FitqLoRA(unittest.TestCase):
    def test_exact_math_parity_dense_multimodal_split_and_moe(self) -> None:
        torch.manual_seed(11)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        base_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        merged_model = copy.deepcopy(base_model).eval()

        r = 4
        alpha = 8.0
        strength_model = 0.75
        strength_moe = 0.5
        scale_m = strength_model * (alpha / r)
        scale_moe = strength_moe * (alpha / r)

        # Build diverse LoRA state_dict mixing PEFT, Kohya, split Q/K/V, multimodal, adapters, and MoE 3D + sparse!
        lora_sd: dict[str, torch.Tensor] = {}

        # 1. Multimodal stacked linear_qkv (layer 0, num_modality=3, out=64 -> stacked 192)
        a_qkv0 = torch.randn(r, 32) * 0.1
        b_qkv0 = torch.randn(3 * 64, r) * 0.1
        lora_sd["diffusion_model.block.layers.0.attention.linear_qkv.lora_A.weight"] = a_qkv0
        lora_sd["diffusion_model.block.layers.0.attention.linear_qkv.lora_B.weight"] = b_qkv0
        lora_sd["diffusion_model.block.layers.0.attention.linear_qkv.alpha"] = torch.tensor(alpha)
        with torch.no_grad():
            merged_model.block.layers[0].attention.linear_qkv.weight.add_(scale_m * (b_qkv0 @ a_qkv0))

        # 2. Per-modality slice on layer 0 dense MLP down_proj (modality 1 = AUDIO, Kohya naming)
        a_dn0_m1 = torch.randn(r, 32) * 0.1
        b_dn0_m1 = torch.randn(32, r) * 0.1
        lora_sd["block.layers.0.mlp.down_proj.modality_weights.1.lora_down.weight"] = a_dn0_m1
        lora_sd["block.layers.0.mlp.down_proj.modality_weights.1.lora_up.weight"] = b_dn0_m1
        lora_sd["block.layers.0.mlp.down_proj.modality_weights.1.alpha"] = torch.tensor(alpha)
        with torch.no_grad():
            w3 = merged_model.block.layers[0].mlp.down_proj.weight.view(3, 32, 32)
            w3[1].add_(scale_m * (b_dn0_m1 @ a_dn0_m1))

        # 3. Split Q/K/V on single-modality layer 1 (q=32, k=16, v=16) + Kohya underscore o_proj
        a_q1, b_q1 = torch.randn(r, 32) * 0.1, torch.randn(32, r) * 0.1
        a_v1, b_v1 = torch.randn(r, 32) * 0.1, torch.randn(16, r) * 0.1
        a_o1, b_o1 = torch.randn(r, 32) * 0.1, torch.randn(32, r) * 0.1
        lora_sd["model.layers.1.attention.to_q.lora_A.default.weight"] = a_q1
        lora_sd["model.layers.1.attention.to_q.lora_B.default.weight"] = b_q1
        lora_sd["model.layers.1.attention.to_q.alpha"] = torch.tensor(alpha)
        lora_sd["block.layers.1.attention.v_proj.lora_A.weight"] = a_v1
        lora_sd["block.layers.1.attention.v_proj.lora_B.weight"] = b_v1
        lora_sd["block.layers.1.attention.v_proj.alpha"] = torch.tensor(alpha)
        lora_sd["lora_unet_block_layers_1_attention_to_out_0.lora_down.weight"] = a_o1
        lora_sd["lora_unet_block_layers_1_attention_to_out_0.lora_up.weight"] = b_o1
        lora_sd["lora_unet_block_layers_1_attention_to_out_0.alpha"] = torch.tensor(alpha)
        with torch.no_grad():
            merged_model.block.layers[1].attention.linear_qkv.weight[0:32].add_(scale_m * (b_q1 @ a_q1))
            merged_model.block.layers[1].attention.linear_qkv.weight[48:64].add_(scale_m * (b_v1 @ a_v1))
            merged_model.block.layers[1].attention.linear_proj.weight.add_(scale_m * (b_o1 @ a_o1))

        # 4. PreAdapter + PostAdapter + Preview-alias shared_expert_fc1
        a_pre, b_pre = torch.randn(r, 8) * 0.1, torch.randn(128, r) * 0.1
        a_post, b_post = torch.randn(r, 128) * 0.1, torch.randn(8, r) * 0.1
        a_sh1, b_sh1 = torch.randn(r, 32) * 0.1, torch.randn(32, r) * 0.1
        lora_sd["pre_adapter.video_embedder.lora_A.weight"] = a_pre
        lora_sd["pre_adapter.video_embedder.lora_B.weight"] = b_pre
        lora_sd["pre_adapter.video_embedder.alpha"] = torch.tensor(alpha)
        lora_sd["post_adapter.final_linear_audio.lora_A.weight"] = a_post
        lora_sd["post_adapter.final_linear_audio.lora_B.weight"] = b_post
        lora_sd["post_adapter.final_linear_audio.alpha"] = torch.tensor(alpha)
        lora_sd["block.layers.1.mlp.shared_expert_fc1.lora_A.weight"] = a_sh1
        lora_sd["block.layers.1.mlp.shared_expert_fc1.lora_B.weight"] = b_sh1
        lora_sd["block.layers.1.mlp.shared_expert_fc1.alpha"] = torch.tensor(alpha)
        with torch.no_grad():
            merged_model.pre_adapter.video_embedder.weight.add_(scale_m * (b_pre @ a_pre))
            merged_model.post_adapter.final_linear_audio.weight.add_(scale_m * (b_post @ a_post))
            merged_model.block.layers[1].mlp.shared_gate_up_proj.weight.add_(scale_m * (b_sh1 @ a_sh1))

        # 5. Routed MoE: Batched all-head 3D W_gate_up + sparse per-expert W_down
        a_m13 = torch.randn(8, r, 16) * 0.1
        b_m13 = torch.randn(8, 32, r) * 0.1
        a_m2_e = torch.randn(r, 16) * 0.1
        b_m2_e = torch.randn(16, r) * 0.1
        lora_sd["block.layers.1.mlp.moe_mlp.W_gate_up.lora_A"] = a_m13
        lora_sd["block.layers.1.mlp.moe_mlp.W_gate_up.lora_B"] = b_m13
        lora_sd["block.layers.1.mlp.moe_mlp.W_gate_up.alpha"] = torch.tensor(alpha)
        lora_sd["block.layers.1.mlp.heads.1.experts.2.w2.lora_A.weight"] = a_m2_e
        lora_sd["block.layers.1.mlp.heads.1.experts.2.w2.lora_B.weight"] = b_m2_e
        lora_sd["block.layers.1.mlp.heads.1.experts.2.w2.alpha"] = torch.tensor(alpha)
        with torch.no_grad():
            for flat_e in range(8):
                merged_model.block.layers[1].mlp.moe_mlp.W_gate_up[flat_e].add_(
                    scale_moe * (b_m13[flat_e] @ a_m13[flat_e])
                )
            merged_model.block.layers[1].mlp.moe_mlp.W_down[4 + 2].add_(scale_moe * (b_m2_e @ a_m2_e))

        stack = load_magi2_lora_state_dict(
            lora_sd,
            cfg,
            strength_model=strength_model,
            strength_moe=strength_moe,
            strict_keys=True,
        )
        handle = Magi2ModelHandle(model=base_model, config=cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        patched = handle.with_lora_stack(stack)

        inputs = _make_sample_inputs(cfg, seed=99, dtype=torch.float32)
        with torch.no_grad():
            y_base = handle.model(*inputs)
            y_lora = patched.model(*inputs)
            y_ref = merged_model(*inputs)
            y_base_after = handle.model(*inputs)

        # Base handle is completely unmutated!
        self.assertTrue(torch.equal(y_base, y_base_after))
        # LoRA actually changed the output significantly!
        self.assertGreater((y_lora - y_base).abs().max().item(), 1e-3)
        # Exact mathematical parity between runtime bypass and explicitly merged weights!
        max_diff = (y_lora - y_ref).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"Runtime LoRA vs merged weights max_diff={max_diff}")

        # Verify activation_offload="cpu" produces identical results on the exact same LoRA stack!
        base_model.enable_activation_offload("cpu")
        with torch.no_grad():
            y_offload_lora = patched.model(*inputs)
        offload_diff = (y_offload_lora - y_ref).abs().max().item()
        self.assertLess(offload_diff, 1e-4, f"Activation-offloaded LoRA vs merged weights max_diff={offload_diff}")

    def test_interleaved_preview_split_gate_up_parity(self) -> None:
        torch.manual_seed(22)
        cfg = _tiny_moe_config(variant="preview", swiglu_layout="interleaved")
        base_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        merged_model = copy.deepcopy(base_model).eval()

        r = 4
        # Layer 0 is dense + mm_layers=(0,) (num_modality=3, inter=32 -> 2*inter=64 interleaved)
        a_g = torch.randn(r, 32) * 0.1
        b_g = torch.randn(3 * 32, r) * 0.1
        a_u = torch.randn(r, 32) * 0.1
        b_u = torch.randn(3 * 32, r) * 0.1
        lora_sd = {
            "block.layers.0.mlp.gate_proj.lora_A.weight": a_g,
            "block.layers.0.mlp.gate_proj.lora_B.weight": b_g,
            "block.layers.0.mlp.up_proj.lora_A.weight": a_u,
            "block.layers.0.mlp.up_proj.lora_B.weight": b_u,
        }
        with torch.no_grad():
            w3 = merged_model.block.layers[0].mlp.gate_up_proj.weight.view(3, 64, 32)
            dg = (b_g @ a_g).view(3, 32, 32)
            du = (b_u @ a_u).view(3, 32, 32)
            w3[:, 0::2, :].add_(dg)
            w3[:, 1::2, :].add_(du)

        stack = load_magi2_lora_state_dict(lora_sd, cfg, strength_model=1.0, strict_keys=True)
        inputs = _make_sample_inputs(cfg, seed=55, dtype=torch.float32)
        with torch.no_grad():
            with activate_lora_stack(stack):
                y_lora = base_model(*inputs)
            y_ref = merged_model(*inputs)
        self.assertLess((y_lora - y_ref).abs().max().item(), 1e-4)

    def test_fitq2_zero_dequant_sharded_resident_vs_core_streaming_and_activation_offload(self) -> None:
        torch.manual_seed(33)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        for p in src_model.parameters():
            torch.nn.init.normal_(p, std=0.03)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_dir = tmp_p / "fitq_ckpt"
            _save_fitq2_test_checkpoint(ckpt_dir, cfg, src_model)

            # Create two real .safetensors LoRA files targeting FITQ2 core linears + multimodal + FITQ2 MoE bank!
            lora1_path = tmp_p / "style_lora.safetensors"
            lora2_path = tmp_p / "motion_lora.safetensors"
            r = 4
            save_file(
                {
                    "block.layers.0.attention.linear_qkv.lora_A.weight": torch.randn(r, 32) * 0.15,
                    "block.layers.0.attention.linear_qkv.lora_B.weight": torch.randn(3 * 64, r) * 0.15,
                    "block.layers.1.attention.linear_qkv.lora_A.weight": torch.randn(r, 32) * 0.15,
                    "block.layers.1.attention.linear_qkv.lora_B.weight": torch.randn(64, r) * 0.15,
                    "block.layers.1.mlp.split_linear.lora_A.weight": torch.randn(r, 32) * 0.15,
                    "block.layers.1.mlp.split_linear.lora_B.weight": torch.randn(32, r) * 0.15,
                    "block.layers.1.mlp.heads.0.w13.lora_A": torch.randn(4, r, 16) * 0.15,
                    "block.layers.1.mlp.heads.0.w13.lora_B": torch.randn(4, 32, r) * 0.15,
                    "block.layers.1.mlp.heads.1.experts.1.w2.lora_A.weight": torch.randn(r, 16) * 0.15,
                    "block.layers.1.mlp.heads.1.experts.1.w2.lora_B.weight": torch.randn(16, r) * 0.15,
                },
                str(lora1_path),
            )
            save_file(
                {
                    "block.layers.1.attention.linear_proj.lora_down.weight": torch.randn(r, 32) * 0.12,
                    "block.layers.1.attention.linear_proj.lora_up.weight": torch.randn(32, r) * 0.12,
                    "block.layers.1.attention.linear_proj.alpha": torch.tensor(6.0),
                    "block.layers.1.mlp.merge_linear.lora_down.weight": torch.randn(r, 32) * 0.12,
                    "block.layers.1.mlp.merge_linear.lora_up.weight": torch.randn(32, r) * 0.12,
                    "block.layers.1.mlp.moe_mlp.W_down.lora_A": torch.randn(8, r, 16) * 0.12,
                    "block.layers.1.mlp.moe_mlp.W_down.lora_B": torch.randn(8, 16, r) * 0.12,
                },
                str(lora2_path),
            )

            # Mode 1: Resident core + Resident MoE
            h_res = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cpu",
                dtype=torch.float32,
            )
            # Mode 2: NVMe Core Streaming + NVMe MoE Streaming + CPU Activation Offload!
            h_str = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="nvme_streaming",
                core_offload="none",
                activation_offload="cpu",
                core_streaming="nvme_streaming",
                device="cpu",
                dtype=torch.float32,
            )
            try:
                # Verify Fitq2LinearModule packed streams stay untouched (zero dequantization)
                qkv_mod = h_res.base_model.block.layers[1].attention.linear_qkv
                self.assertIsInstance(qkv_mod, Fitq2LinearModule)
                streams_before = qkv_mod.weight_streams.clone()

                h_res_l1 = apply_lora_to_handle(h_res, lora1_path, strength_model=0.8, strength_moe=0.7, strict_keys=True)
                h_res_l12 = apply_lora_to_handle(h_res_l1, lora2_path, strength_model=0.6, strength_moe=0.9, strict_keys=True)

                h_str_l1 = apply_lora_to_handle(h_str, lora1_path, strength_model=0.8, strength_moe=0.7, strict_keys=True)
                h_str_l12 = apply_lora_to_handle(h_str_l1, lora2_path, strength_model=0.6, strength_moe=0.9, strict_keys=True)

                inputs = _make_sample_inputs(cfg, seed=77, dtype=torch.float32)
                with torch.no_grad():
                    y_res_base = h_res.model(*inputs)
                    y_res_l1 = h_res_l1.model(*inputs)
                    y_res_l12 = h_res_l12.model(*inputs)

                    y_str_base = h_str.model(*inputs)
                    y_str_l1 = h_str_l1.model(*inputs)
                    y_str_l12 = h_str_l12.model(*inputs)

                # Zero mutation of packed FITQ2 streams!
                self.assertTrue(torch.equal(streams_before, qkv_mod.weight_streams))
                # LoRA 1 and LoRA 1+2 produce distinct outputs from base
                self.assertGreater((y_res_l1 - y_res_base).abs().max().item(), 1e-3)
                self.assertGreater((y_res_l12 - y_res_l1).abs().max().item(), 1e-3)

                # Exact parity across Resident vs NVMe Core Streaming + Activation Offload!
                self.assertLess((y_res_base - y_str_base).abs().max().item(), 1e-4)
                self.assertLess((y_res_l1 - y_str_l1).abs().max().item(), 1e-4)
                self.assertLess((y_res_l12 - y_str_l12).abs().max().item(), 1e-4)

                # Closing a derived LoRA clone MUST NOT close shared NVMe resources on the base handle!
                h_str_l1.close()
                self.assertFalse(h_str.resources.is_closed)
                with torch.no_grad():
                    y_str_l12_after = h_str_l12.model(*inputs)
                self.assertTrue(torch.allclose(y_str_l12, y_str_l12_after, atol=1e-5))

                # Mode 3: Unified single-file .safetensors + core_streaming + activation_offload + LoRA!
                unified_path = tmp_p / "unified_fitq.safetensors"
                merge_sharded_to_single_safetensors(ckpt_dir, unified_path)
                h_uni = load_magi2_fitq2_checkpoint(
                    unified_path,
                    load_mode="nvme_streaming",
                    core_offload="none",
                    activation_offload="cpu",
                    core_streaming="nvme_streaming",
                    device="cpu",
                    dtype=torch.float32,
                )
                try:
                    h_uni_l1 = apply_lora_to_handle(h_uni, lora1_path, strength_model=0.8, strength_moe=0.7, strict_keys=True)
                    h_uni_l12 = apply_lora_to_handle(h_uni_l1, lora2_path, strength_model=0.6, strength_moe=0.9, strict_keys=True)
                    with torch.no_grad():
                        y_uni_l12 = h_uni_l12.model(*inputs)
                    self.assertLess((y_res_l12 - y_uni_l12).abs().max().item(), 1e-4)
                finally:
                    h_uni.close()
            finally:
                h_res.close()
                h_str.close()

    def test_node_registration_chaining_and_fail_closed_validation(self) -> None:
        # Verify FITQ is explicitly present in BOTH class name and display name
        self.assertIn("MAGI2FITQLoRALoader", NODE_CLASS_MAPPINGS)
        self.assertIn("MAGI2FITQLoRALoader", NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("FITQ", NODE_DISPLAY_NAME_MAPPINGS["MAGI2FITQLoRALoader"])
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))

        torch.manual_seed(44)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.02)
        base_handle = Magi2ModelHandle(model=model, config=cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")

        with tempfile.TemporaryDirectory() as tmp:
            lora_p = Path(tmp) / "test_node.safetensors"
            save_file(
                {
                    "block.layers.1.attention.linear_proj.lora_A.weight": torch.randn(4, 32) * 0.2,
                    "block.layers.1.attention.linear_proj.lora_B.weight": torch.randn(32, 4) * 0.2,
                },
                str(lora_p),
            )

            node = MAGI2FITQLoRALoader()
            # Zero strength fast-path returns unmodified handle
            (noop_handle,) = node.load_lora(base_handle, "<custom path>", strength_model=0.0, strength_moe=0.0, lora_path="")
            self.assertIs(noop_handle, base_handle)

            # Apply via ComfyUI node and chain into MAGI2Sampler
            (patched_handle,) = node.load_lora(
                base_handle,
                "<custom path>",
                strength_model=1.0,
                strength_moe=1.0,
                lora_path=str(lora_p),
                strict_keys=True,
            )
            self.assertIsNotNone(patched_handle.lora_stack)
            self.assertEqual(patched_handle.lora_stack.summary()["linear_targets"], 1)

            (av_lat,) = MAGI2EmptyAVLatent().create_latent(base_handle, width=32, height=32, seconds=0.5, fps=12.5, seed=7)
            pos = {"text": torch.randn(3, 16), "first_frame": None, "refs": None}
            (out_base,) = MAGI2Sampler().sample(
                base_handle, pos, av_lat, steps=2, video_shift=7.0, audio_shift=3.0, video_cfg=1.0, audio_cfg=1.0, use_model_defaults=False
            )
            (out_lora,) = MAGI2Sampler().sample(
                patched_handle, pos, av_lat, steps=2, video_shift=7.0, audio_shift=3.0, video_cfg=1.0, audio_cfg=1.0, use_model_defaults=False
            )
            self.assertTrue(torch.isfinite(out_lora["video"]).all())
            self.assertGreater((out_lora["video"] - out_base["video"]).abs().max().item(), 1e-4)

        # Fail-closed validation checks: DoRA, wrong shape, incomplete pair, strict unknown key
        with self.assertRaises(ValueError):
            load_magi2_lora_state_dict(
                {"block.layers.1.attention.linear_proj.dora_scale": torch.ones(32)},
                cfg,
            )
        with self.assertRaises(ValueError):
            load_magi2_lora_state_dict(
                {
                    "block.layers.1.attention.linear_proj.lora_A.weight": torch.randn(4, 16),
                    "block.layers.1.attention.linear_proj.lora_B.weight": torch.randn(32, 4),
                },
                cfg,
            )
        with self.assertRaises(ValueError):
            load_magi2_lora_state_dict(
                {"block.layers.1.attention.linear_proj.lora_A.weight": torch.randn(4, 32)},
                cfg,
            )
        with self.assertRaises(ValueError):
            load_magi2_lora_state_dict(
                {
                    "block.layers.99.attention.linear_proj.lora_A.weight": torch.randn(4, 32),
                    "block.layers.99.attention.linear_proj.lora_B.weight": torch.randn(32, 4),
                },
                cfg,
                strict_keys=True,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_fitq2_lora_all_modes_parity(self) -> None:
        torch.manual_seed(88)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        src_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.bfloat16).eval()
        for p in src_model.parameters():
            torch.nn.init.normal_(p, std=0.02)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_dir = tmp_p / "fitq_cuda_ckpt"
            _save_fitq2_test_checkpoint(ckpt_dir, cfg, src_model)

            lora_p = tmp_p / "cuda_lora.safetensors"
            r = 4
            save_file(
                {
                    "block.layers.0.attention.linear_qkv.lora_A.weight": (torch.randn(r, 32) * 0.1).to(torch.bfloat16),
                    "block.layers.0.attention.linear_qkv.lora_B.weight": (torch.randn(3 * 64, r) * 0.1).to(torch.bfloat16),
                    "block.layers.1.attention.linear_qkv.lora_A.weight": (torch.randn(r, 32) * 0.1).to(torch.bfloat16),
                    "block.layers.1.attention.linear_qkv.lora_B.weight": (torch.randn(64, r) * 0.1).to(torch.bfloat16),
                    "block.layers.1.attention.linear_proj.lora_A.weight": (torch.randn(r, 32) * 0.1).to(torch.bfloat16),
                    "block.layers.1.attention.linear_proj.lora_B.weight": (torch.randn(32, r) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.split_linear.lora_A.weight": (torch.randn(r, 32) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.split_linear.lora_B.weight": (torch.randn(32, r) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.moe_mlp.W_gate_up.lora_A": (torch.randn(8, r, 16) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.moe_mlp.W_gate_up.lora_B": (torch.randn(8, 32, r) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.moe_mlp.W_down.lora_A": (torch.randn(8, r, 16) * 0.1).to(torch.bfloat16),
                    "block.layers.1.mlp.moe_mlp.W_down.lora_B": (torch.randn(8, 16, r) * 0.1).to(torch.bfloat16),
                },
                str(lora_p),
            )

            h_res = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="resident",
                core_offload="none",
                activation_offload="none",
                core_streaming="resident",
                device="cuda",
                dtype=torch.bfloat16,
            )
            h_layer = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="resident",
                core_offload="layer",
                activation_offload="none",
                core_streaming="resident",
                device="cuda",
                dtype=torch.bfloat16,
            )
            h_act = load_magi2_fitq2_checkpoint(
                ckpt_dir,
                load_mode="nvme_streaming",
                core_offload="layer",
                activation_offload="cpu",
                core_streaming="nvme_streaming",
                device="cuda",
                dtype=torch.bfloat16,
            )
            try:
                p_res = apply_lora_to_handle(h_res, lora_p, strength_model=0.8, strength_moe=0.7, strict_keys=True)
                p_layer = apply_lora_to_handle(h_layer, lora_p, strength_model=0.8, strength_moe=0.7, strict_keys=True)
                p_act = apply_lora_to_handle(h_act, lora_p, strength_model=0.8, strength_moe=0.7, strict_keys=True)

                x, text, coords, mod, tf, valid = _make_sample_inputs(cfg, seed=101, dtype=torch.bfloat16)
                with torch.no_grad():
                    y_base = h_res.model(x.cuda(), text.cuda(), coords.cuda(), mod.cuda(), tf.cuda(), valid).cpu()
                    y_res = p_res.model(x.cuda(), text.cuda(), coords.cuda(), mod.cuda(), tf.cuda(), valid).cpu()
                    y_layer = p_layer.model(x.cuda(), text.cuda(), coords.cuda(), mod.cuda(), tf.cuda(), valid).cpu()
                    y_act = p_act.model(x, text, coords, mod, tf, valid).cpu()

                self.assertTrue(torch.isfinite(y_res).all())
                self.assertGreater((y_res - y_base).abs().max().item(), 1e-3)
                cos_layer = torch.nn.functional.cosine_similarity(y_res.flatten(), y_layer.flatten(), dim=0).item()
                cos_act = torch.nn.functional.cosine_similarity(y_res.flatten(), y_act.flatten(), dim=0).item()
                self.assertGreater(cos_layer, 0.999)
                self.assertGreater(cos_act, 0.999)
            finally:
                h_res.close()
                h_layer.close()
                h_act.close()

    def test_batched_3d_per_modality_lora_exact_parity(self) -> None:
        """Verify 3D batched per-modality LoRA (`[3, r, in]`, `[3, out, r]` as in LatentFlow DMD2) matches explicit weight merge."""
        torch.manual_seed(303)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        r = 4
        # `modality_gate_up_proj`: num_modality=3, in=32, out=32 (2 * specific=16)
        a_gu = torch.randn(3, r, 32) * 0.1
        b_gu = torch.randn(3, 32, r) * 0.1
        # `modality_down_proj`: num_modality=3, in=16, out=32
        a_dn = torch.randn(3, r, 16) * 0.1
        b_dn = torch.randn(3, 32, r) * 0.1

        sd = {
            "block.layers.1.mlp.modality_gate_up_proj.lora_A": a_gu,
            "block.layers.1.mlp.modality_gate_up_proj.lora_B": b_gu,
            "block.layers.1.mlp.modality_down_proj.lora_A": a_dn,
            "block.layers.1.mlp.modality_down_proj.lora_B": b_dn,
        }
        stack = load_magi2_lora_state_dict(
            sd, cfg, strength_model=0.75, metadata={"lora_alpha": str(r)}, strict_keys=True
        )
        self.assertEqual(stack.sources[0].matched_linear_adapters, 2)
        self.assertEqual(len(stack.get_linear("block.layers.1.mlp.modality_gate_up_proj") or ()), 3)

        x, text, coords, mod, tf, valid = _make_sample_inputs(cfg, seed=77, dtype=torch.float32)
        with torch.no_grad():
            with activate_lora_stack(stack):
                y_runtime = model(x, text, coords, mod, tf, valid)

            # Merge exact deltas into model weights and compare!
            merged = copy.deepcopy(model)
            scale = 0.75
            gu_w = merged.block.layers[1].mlp.modality_gate_up_proj.weight.data.view(3, 32, 32)
            dn_w = merged.block.layers[1].mlp.modality_down_proj.weight.data.view(3, 32, 16)
            for m in range(3):
                gu_w[m] += scale * (b_gu[m] @ a_gu[m])
                dn_w[m] += scale * (b_dn[m] @ a_dn[m])
            y_merged = merged(x, text, coords, mod, tf, valid)

        self.assertLess((y_runtime - y_merged).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
