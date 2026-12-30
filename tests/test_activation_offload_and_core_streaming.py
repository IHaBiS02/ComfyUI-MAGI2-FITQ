# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""P0 acceptance tests for 4 GB VRAM Activation Offload, 30 GB RAM Core Streaming,
CheckpointResources locking, Unified Single-File `.safetensors`, and Incremental HF Shard Streaming."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from safetensors.torch import save_file
import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2RefinerWindowConfig,
    Magi2SamplingConfig,
    load_config_from_dir,
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    FORMAT_VERSION,
    UNIFIED_SINGLE_FILE_LAYOUT,
    _encode_json_u8,
    acquire_checkpoint_lock,
    merge_sharded_to_single_safetensors,
    release_checkpoint_lock,
    sha256_file,
    verify_manifest,
    write_manifest,
    write_moe_layer_shard,
)
from magi2_fitq.loader.model_loader import (
    _resolve_constrained_plan,
    load_magi2_fitq2_checkpoint,
)
from magi2_fitq.model.attention import (
    LocalAttnSpec,
    Magi2Attention,
    attention_query_block,
)
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.mhc import AUDIO, TEXT, VIDEO, ForwardContext
from magi2_fitq.model.sampling import Magi2References, Magi2Sequence, denoise_euler
from magi2_fitq.nodes import MAGI2EmptyAVLatent, MAGI2ModelLoader, MAGI2Sampler
from magi2_fitq.quantizer.calib_flow import build_flow_matching_block0_samples
from magi2_fitq.quantizer.head_ldlq import make_head_shared_sign_in
from magi2_fitq.quantizer.quantize_magi2 import quantize_magi2_checkpoint
from scripts.quantize_magi2_cli import (
    _IncrementalHFShardUploader,
    _sanitize_error_message,
    _validate_remote_single_file_path,
)
from tests.test_fitq2_moe_and_streamer import _make_valid_synthetic_head_bank


def _mini_variant_config(
    variant: str,
    *,
    refiner_mode: str = "frame_window",
    post_norm_layers: tuple[int, ...] = (),
    local_attn_layers: tuple[int, ...] | None = None,
) -> Magi2Config:
    if variant == "refiner":
        num_layers = 3
        loc = tuple(range(num_layers)) if local_attn_layers is None else local_attn_layers
        return Magi2Config(
            variant="refiner",
            num_layers=num_layers,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 2),
            use_multimodal_rope=False,
            use_attn_sinks=False,
            swiglu_layout="interleaved",
            rms_norm_weight_bias=1.0,
            has_post_final_norm=True,
            local_attn_layers=loc,
            post_norm_layers=post_norm_layers,
            frame_receptive_field=1,
            refiner_attn_mode=refiner_mode,
            refiner_window=Magi2RefinerWindowConfig(
                mode=refiner_mode,
                block_t_size=2,
                block_h_size=2,
                block_w_size=2,
                block_t_radius=1,
                block_h_radius=1,
                block_w_radius=1,
                win_size=3,
            ),
            mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
            moe=Magi2MoEConfig(enabled=False, moe_layers=()),
            sampling=Magi2SamplingConfig(
                vae_stride=(4, 4, 4),
                z_dim=8,
                num_inference_steps=2,
                time_channel_dim=0,
                audio_latent_fps=25.0,
                cfg_free=False,
                video_guidance_scale=1.5,
                audio_guidance_scale=1.5,
            ),
        )
    is_prev = variant == "preview"
    return Magi2Config(
        variant=variant,
        num_layers=4,
        hidden_size=32,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=2 if is_prev else 1,
        video_in_channels=8,
        audio_in_channels=8,
        text_in_channels=16,
        intermediate_size=32,
        mm_layers=(0, 3),
        use_multimodal_rope=not is_prev,
        use_attn_sinks=True,
        swiglu_layout="interleaved" if is_prev else "chunked",
        rms_norm_weight_bias=1.0 if is_prev else 0.0,
        has_post_final_norm=is_prev,
        mhc=Magi2MHCConfig(enabled=True, style="preview" if is_prev else "flagship", num_stream=4),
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
            split_merge_intermediate_size=None if is_prev else 32,
        ),
        sampling=Magi2SamplingConfig(
            vae_stride=(4, 4, 4),
            z_dim=8,
            num_inference_steps=2,
            time_channel_dim=16,
            audio_latent_fps=25.0,
            cfg_free=not is_prev,
            video_guidance_scale=1.0 if not is_prev else 1.5,
            audio_guidance_scale=1.0 if not is_prev else 1.5,
        ),
    )


def _fast_cpu_quantize_matrix(
    weight: torch.Tensor,
    code: str,
    *,
    rot_in: int = 1,
    rot_out: int = 1,
    sign_in: torch.Tensor | None = None,
    **kwargs,
):
    interop = get_fitq_interop()
    spec = interop.spec._spec(code)
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if sign_in is None and rot_in > 1:
        sign_in = make_head_shared_sign_in(0, 0, f"cpu-{n}-{k}", k, rot_in, interop).view(torch.uint8)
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


def _write_synthetic_fitq2_checkpoint(
    ckpt_dir: Path,
    cfg: Magi2Config,
    *,
    seed: int = 17,
    include_fitq2_core_linear: bool = True,
) -> Path:
    """Create a complete valid sharded FITQ 2.0 checkpoint (with optional FITQ2 2D core linear)."""
    torch.manual_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_src = Magi2Transformer(cfg, allocate_dense_experts=False, dtype=torch.float32)
    for p in model_src.parameters():
        torch.nn.init.normal_(p, std=0.02)

    core_sd = {k: v.detach().cpu().contiguous() for k, v in model_src.state_dict().items()}

    # Quantize one eligible non-mm 2D linear (layer 1 attention.linear_proj) into valid FITQ2 format
    if include_fitq2_core_linear and cfg.num_layers >= 2 and 1 not in cfg.mm_layers:
        w_key = "block.layers.1.attention.linear_proj.weight"
        if w_key in core_sd and core_sd[w_key].ndim == 2:
            w_t = core_sd.pop(w_key)
            _, k_in = int(w_t.shape[0]), int(w_t.shape[1])
            q = _fast_cpu_quantize_matrix(
                w_t,
                "fq4",
                rot_in=min(k_in & -k_in, 1024),
                rot_out=1,
            )
            pref = w_key[: -len(".weight")]
            core_sd[f"{pref}.weight"] = q.streams
            core_sd[f"{pref}.weight_scale"] = q.s_row.float()
            if q.sign_in is not None:
                core_sd[f"{pref}.weight_sign_in"] = q.sign_in.view(torch.int32)
            core_sd[f"{pref}.comfy_quant"] = _encode_json_u8(
                {
                    "format": "fitq2",
                    "version": "2.0",
                    "code": q.code,
                    "unit": float(q.unit),
                    "rot_in": int(q.rot_in),
                    "rot_out": int(q.rot_out),
                }
            )

    core_path = ckpt_dir / CORE_SHARD_NAME
    save_file(core_sd, str(core_path), metadata={"format": FORMAT_VERSION})
    core_meta = {"file": CORE_SHARD_NAME, "bytes": core_path.stat().st_size, "sha256": sha256_file(core_path)}

    moe_metas = []
    if cfg.moe.enabled:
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
                    seed=seed * 100 + l_idx * 10 + h_idx,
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

    write_manifest(ckpt_dir, cfg, core_meta, moe_metas, quant_summary={"preset": "test"})
    rep = verify_manifest(ckpt_dir, verify_hashes=True)
    assert rep["ok"], f"Synthetic checkpoint invalid: {rep['errors']}"
    return ckpt_dir


def _naive_rectangular_attn_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    b_len, h_q, d = q.shape
    s_len, h_kv, _ = k.shape
    if b_len == 0 or s_len == 0:
        return torch.zeros_like(q)
    group = h_q // h_kv
    qf = q.double().transpose(0, 1)  # [Hq, B, D]
    kf = k.double().repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, S, D]
    vf = v.double().repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, S, D]
    logits = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(d)
    if sinks is not None:
        sink_col = sinks.double().view(h_q, 1, 1).expand(h_q, b_len, 1)
        probs = torch.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, vf).transpose(0, 1).to(q.dtype)


class TestActivationOffloadAndCoreStreaming(unittest.TestCase):
    def test_rectangular_attention_query_block_edge_cases(self) -> None:
        """P0-01: B << S, B > S, odd lengths, empty, extreme sinks, GQA 1/4/8, 3D & 4D KV layout."""
        torch.manual_seed(101)
        for h_q, h_kv in ((4, 4), (8, 2), (16, 2)):  # GQA ratios 1, 4, 8
            for b_len, s_len in ((1, 29), (3, 17), (7, 43), (13, 5), (0, 11), (5, 0)):
                d = 16
                q = torch.randn(b_len, h_q, d, dtype=torch.float32)
                k3 = torch.randn(s_len, h_kv, d, dtype=torch.float32)
                v3 = torch.randn(s_len, h_kv, d, dtype=torch.float32)
                k4 = k3.transpose(0, 1).unsqueeze(0).contiguous()
                v4 = v3.transpose(0, 1).unsqueeze(0).contiguous()

                extreme_sinks = torch.linspace(-40.0, 40.0, h_q, dtype=torch.float32)
                for sinks in (None, extreme_sinks):
                    ref = _naive_rectangular_attn_fp64(q, k3, v3, sinks)
                    got3 = attention_query_block(q, k3, v3, sinks, q_tile=3, kv_tile=5)
                    got4 = attention_query_block(q, k4, v4, sinks, q_tile=2, kv_tile=7)
                    self.assertEqual(tuple(got3.shape), (b_len, h_q, d))
                    self.assertEqual(tuple(got4.shape), (b_len, h_q, d))
                    if b_len > 0 and s_len > 0:
                        self.assertLess(
                            float((got3 - ref).abs().max().item()),
                            1e-5,
                            f"3D mismatch for GQA {h_q}/{h_kv}, B={b_len}, S={s_len}, sinks={sinks is not None}",
                        )
                        self.assertLess(
                            float((got4 - ref).abs().max().item()),
                            1e-5,
                            f"4D mismatch for GQA {h_q}/{h_kv}, B={b_len}, S={s_len}, sinks={sinks is not None}",
                        )
                    else:
                        self.assertEqual(float(got3.abs().sum().item()), 0.0)
                        self.assertEqual(float(got4.abs().sum().item()), 0.0)

    def test_interleaved_modalities_padding_in_middle_and_empty_valid_chunks(self) -> None:
        """P0-02: padding sorted into middle of modality-sorted sequence + empty-valid chunks + valid=0."""
        torch.manual_seed(202)
        cfg = _mini_variant_config("flagship")
        # Interleaved modalities with trailing padding that sorts into the middle of VIDEO & AUDIO!
        # Original order (length 15, valid=9):
        #   valid [0..9): [V, A, T, V, T, A, V, A, T]
        #   pad   [9..15): [V, V, V, V, A, T] -> 4 padded VIDEO rows sort right after 3 valid VIDEO rows,
        #   creating a pure-padding chunk [3:7] right in the middle of the sorted sequence!
        modality = torch.tensor(
            [VIDEO, AUDIO, TEXT, VIDEO, TEXT, AUDIO, VIDEO, AUDIO, TEXT, VIDEO, VIDEO, VIDEO, VIDEO, AUDIO, TEXT],
            dtype=torch.long,
        )
        valid = 9
        ctx = ForwardContext(modality, valid)
        rows = int(modality.numel())

        for num_mod in (1, 3):
            attn = Magi2Attention(cfg, num_modality=num_mod, use_local_attn=False, dtype=torch.float32).eval()
            for p in attn.parameters():
                torch.nn.init.normal_(p, std=0.05)
            x = torch.randn(rows, cfg.hidden_size, dtype=torch.float32)
            rope = torch.randn(rows, (cfg.hidden_size // cfg.num_heads_q) // 2 * 2, dtype=torch.float32) * 0.5
            # Match FourierRope output dim (rope_dim // 4 * 3 or <= head_dim)
            rope = torch.randn(rows, 12, dtype=torch.float32)

            ref = attn(x, rope, ctx)
            got = attn.forward_activation_offload(
                x,
                rope,
                ctx,
                torch.device("cpu"),
                proj_chunk_rows=2,
                flash_q_chunk_rows=2,
                online_q_tile=2,
                online_kv_tile=3,
            )
            self.assertLess(
                float((ref - got).abs().max().item()),
                1e-5,
                f"Attention offload mismatch for num_modality={num_mod}",
            )

            # valid=0 must return exact zeros
            ctx0 = ForwardContext(modality, valid=0)
            ref0 = attn(x, rope, ctx0)
            got0 = attn.forward_activation_offload(x, rope, ctx0, torch.device("cpu"), flash_q_chunk_rows=2)
            self.assertTrue(torch.equal(got0, torch.zeros_like(ref0)))
            self.assertTrue(torch.equal(ref0, torch.zeros_like(ref0)))

            # valid > rows must raise ValueError
            with self.assertRaises(ValueError):
                attn.forward_activation_offload(x, rope, ForwardContext(modality, valid=rows + 1), torch.device("cpu"))

    def test_refiner_all_three_local_modes_with_tail_references_and_padding(self) -> None:
        """P0-03: frame_window, block_grid (partial edge blocks), block_scan + tail ref VIDEO + middle padding."""
        torch.manual_seed(303)
        # Non-divisible 3D grid (3, 3, 3) -> 27 leading generated video tokens,
        # followed by 3 AUDIO + 3 TEXT + 4 REFERENCE VIDEO (in tail!) + 4 padded VIDEO/AUDIO rows!
        grid_thw = (3, 3, 3)
        num_vid = 27
        valid = num_vid + 3 + 3 + 4  # 37 valid tokens
        modality = torch.tensor(
            [VIDEO] * num_vid
            + [AUDIO] * 3
            + [TEXT] * 3
            + [VIDEO] * 4  # reference video tokens belong to TAIL, not leading grid!
            + [VIDEO, VIDEO, AUDIO, TEXT],  # padded suffix that sorts into middle!
            dtype=torch.long,
        )
        rows = int(modality.numel())
        ctx = ForwardContext(modality, valid)

        specs = [
            LocalAttnSpec(
                num_video_tokens=num_vid,
                num_frames=3,
                frame_receptive_field=1,
                mode="frame_window",
                grid_thw=grid_thw,
                valid_tokens=valid,
            ),
            LocalAttnSpec(
                num_video_tokens=num_vid,
                num_frames=3,
                mode="block_grid",
                grid_thw=grid_thw,
                block_sizes=(2, 2, 2),
                block_radii=(1, 0, 1),
                valid_tokens=valid,
            ),
            LocalAttnSpec(
                num_video_tokens=num_vid,
                num_frames=3,
                mode="block_scan",
                grid_thw=grid_thw,
                block_sizes=(2, 2, 2),
                win_size=3,
                valid_tokens=valid,
            ),
            LocalAttnSpec(
                num_video_tokens=num_vid,
                num_frames=3,
                mode="block_scan",
                grid_thw=grid_thw,
                block_sizes=(2, 2, 2),
                win_size=4,  # even window size
                valid_tokens=valid,
            ),
        ]

        cfg = _mini_variant_config("refiner")
        for num_mod in (1, 3):
            attn = Magi2Attention(cfg, num_modality=num_mod, use_local_attn=True, dtype=torch.float32).eval()
            for p in attn.parameters():
                torch.nn.init.normal_(p, std=0.05)
            x = torch.randn(rows, cfg.hidden_size, dtype=torch.float32)
            rope = torch.randn(rows, 12, dtype=torch.float32)

            # Refusal when local_attn_spec is missing on local-attention layer
            with self.assertRaises(ValueError):
                attn.forward_activation_offload(x, rope, ctx, torch.device("cpu"), local_attn_spec=None)

            for spec in specs:
                ref = attn(x, rope, ctx, local_attn_spec=spec)
                got = attn.forward_activation_offload(
                    x,
                    rope,
                    ctx,
                    torch.device("cpu"),
                    local_attn_spec=spec,
                    proj_chunk_rows=5,
                    flash_q_chunk_rows=4,
                    online_q_tile=3,
                    online_kv_tile=5,
                )
                self.assertLess(
                    float((ref - got).abs().max().item()),
                    1e-5,
                    f"Refiner local offload mismatch: mode={spec.mode}, win={spec.win_size}, num_mod={num_mod}",
                )

            # valid=0 must raise ValueError on local-attention layer (matching resident)
            with self.assertRaises(ValueError):
                attn.forward_activation_offload(
                    x, rope, ForwardContext(modality, valid=0), torch.device("cpu"), local_attn_spec=specs[0]
                )

    def test_end_to_end_flagship_preview_refiner_offload_and_core_streaming_parity(self) -> None:
        """Full Flagship / Preview / Refiner (frame_window + block_grid + block_scan + post_norm) parity across all 4 modes."""
        configs = [
            ("flagship", _mini_variant_config("flagship")),
            ("preview", _mini_variant_config("preview")),
            ("refiner_fw", _mini_variant_config("refiner", refiner_mode="frame_window", post_norm_layers=(0, 1, 2))),
            ("refiner_bg", _mini_variant_config("refiner", refiner_mode="block_grid", local_attn_layers=(0, 2))),
            ("refiner_bs", _mini_variant_config("refiner", refiner_mode="block_scan")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for tag, cfg in configs:
                ckpt_dir = _write_synthetic_fitq2_checkpoint(
                    Path(tmp) / f"ckpt_{tag}", cfg, seed=31 + len(tag), include_fitq2_core_linear=True
                )
                h_res = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="resident",
                    activation_offload="none",
                    core_streaming="resident",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
                h_act = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    activation_offload="cpu",
                    core_streaming="resident",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
                h_cs = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    activation_offload="none",
                    core_streaming="nvme_streaming",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
                h_both = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    activation_offload="cpu",
                    core_streaming="nvme_streaming",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
                try:
                    # Force tiny chunk/tile sizes on activation offload to exercise every chunk loop!
                    for h_o in (h_act, h_both):
                        h_o.model._offload_config.update(
                            {
                                "adapter_chunk_rows": 3,
                                "attn_proj_chunk_rows": 3,
                                "flash_q_chunk_rows": 4,
                                "online_q_tile": 2,
                                "online_kv_tile": 3,
                                "dense_mlp_chunk_rows": 3,
                                "shared_mlp_chunk_rows": 3,
                                "mhc_chunk_rows": 3,
                            }
                        )

                    # Device contract & meta guard checks
                    self.assertEqual(h_both.activation_offload, "cpu")
                    self.assertEqual(h_both.core_streaming, "nvme_streaming")
                    self.assertTrue(h_both.model.activation_offload_enabled)
                    self.assertTrue(h_both.model.core_streaming_enabled)
                    self.assertEqual(h_both.model.execution_device, torch.device("cpu"))
                    self.assertEqual(h_both.model.activation_device, torch.device("cpu"))
                    self.assertEqual(h_both.model.sampling_device, torch.device("cpu"))

                    # Guarded .to() / .float() / .half() / .bfloat16() on core-streamed model
                    with self.assertRaises(RuntimeError):
                        h_both.model.to(torch.device("cpu"))
                    with self.assertRaises(RuntimeError):
                        h_both.model.float()
                    with self.assertRaises(RuntimeError):
                        h_both.model.half()
                    with self.assertRaises(RuntimeError):
                        h_both.model.bfloat16()

                    torch.manual_seed(777)
                    grid = (2, 2, 2)
                    video = torch.randn(cfg.video_in_channels, *grid)
                    audio = torch.randn(3, cfg.audio_in_channels)
                    text = torch.randn(4, cfg.text_in_channels)
                    refs = Magi2References(images=[torch.randn(cfg.video_in_channels, 1, 2, 2)])
                    if not cfg.use_multimodal_rope:
                        refs.image_special_tokens = [torch.randn(1, cfg.text_in_channels)]
                    seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text, refs=refs, device="cpu")
                    vt = torch.tensor([0.6, 0.3])

                    v_res, a_res = seq.forward(h_res.model, video, vt, audio, 0.4)
                    for mode_name, handle in (("act_offload", h_act), ("core_stream", h_cs), ("both", h_both)):
                        v_got, a_got = seq.forward(handle.model, video, vt, audio, 0.4)
                        self.assertEqual(v_got.device, torch.device("cpu"))
                        self.assertEqual(a_got.device, torch.device("cpu"))
                        self.assertLess(
                            float((v_res - v_got).abs().max().item()),
                            1e-5,
                            f"Video parity mismatch on {tag} ({mode_name})",
                        )
                        self.assertLess(
                            float((a_res - a_got).abs().max().item()),
                            1e-5,
                            f"Audio parity mismatch on {tag} ({mode_name})",
                        )

                    # Also verify MAGI2Sampler + denoise_euler on h_both (with CFG for preview/refiner)
                    av_lat = {
                        "video": video.clone(),
                        "audio": audio.clone(),
                        "grid": grid,
                        "fps": 12.5,
                        "audio_latent_fps": 25.0,
                    }
                    pos = {"text": text, "first_frame": None, "refs": refs}
                    neg = {"text": torch.zeros_like(text), "first_frame": None, "refs": refs}
                    (sampled_res,) = MAGI2Sampler().sample(
                        h_res, pos, av_lat, steps=2, video_shift=7.0, audio_shift=3.0,
                        video_cfg=1.0 if cfg.sampling.cfg_free else 1.5,
                        audio_cfg=1.0 if cfg.sampling.cfg_free else 1.5,
                        negative=None if cfg.sampling.cfg_free else neg,
                        use_model_defaults=False,
                    )
                    (sampled_both,) = MAGI2Sampler().sample(
                        h_both, pos, av_lat, steps=2, video_shift=7.0, audio_shift=3.0,
                        video_cfg=1.0 if cfg.sampling.cfg_free else 1.5,
                        audio_cfg=1.0 if cfg.sampling.cfg_free else 1.5,
                        negative=None if cfg.sampling.cfg_free else neg,
                        use_model_defaults=False,
                    )
                    self.assertLess(float((sampled_res["video"] - sampled_both["video"]).abs().max().item()), 1e-5)
                    self.assertLess(float((sampled_res["audio"] - sampled_both["audio"]).abs().max().item()), 1e-5)
                finally:
                    h_res.close()
                    h_act.close()
                    h_cs.close()
                    h_both.close()

    def test_comfyui_inference_mode_repeated_calls_and_fault_injection_recovery(self) -> None:
        """P0-15 & P0-16: ComfyUI torch.inference_mode() load/forward + repeated calls + OOM fault recovery."""
        cfg = _mini_variant_config("preview")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = _write_synthetic_fitq2_checkpoint(Path(tmp) / "ckpt_im", cfg, seed=55)

            # Load INSIDE torch.inference_mode() (exact ComfyUI execution environment!)
            with torch.inference_mode():
                handle = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    activation_offload="cpu",
                    core_streaming="nvme_streaming",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
            try:
                grid = (2, 2, 2)
                video = torch.randn(cfg.video_in_channels, *grid)
                audio = torch.randn(3, cfg.audio_in_channels)
                text = torch.randn(4, cfg.text_in_channels)
                vt = torch.tensor([0.5, 0.5])

                # Repeated calls inside torch.inference_mode() must produce identical outputs
                with torch.inference_mode():
                    seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text, device="cpu")
                    v1, a1 = seq.forward(handle.model, video, vt, audio, 0.5)
                    v2, a2 = seq.forward(handle.model, video, vt, audio, 0.5)
                self.assertTrue(torch.equal(v1, v2))
                self.assertTrue(torch.equal(a1, a2))

                # Fault injection 1: OOM during attention_query_block
                with mock.patch("magi2_fitq.model.attention.attention_query_block", side_effect=RuntimeError("Simulated OOM in attention")):
                    with self.assertRaisesRegex(RuntimeError, "Simulated OOM in attention"):
                        seq.forward(handle.model, video, vt, audio, 0.5)

                # Recovery check 1: immediate next forward succeeds identically!
                v3, a3 = seq.forward(handle.model, video, vt, audio, 0.5)
                self.assertTrue(torch.equal(v1, v3))
                self.assertTrue(torch.equal(a1, a3))

                # Fault injection 2: OOM during MoE bank CPU I/O
                with mock.patch(
                    "magi2_fitq.kernels.fitq2_moe_bank.FITQMHLMoEBank.forward_cpu_io_inplace",
                    side_effect=RuntimeError("Simulated OOM in MoE"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "Simulated OOM in MoE"):
                        seq.forward(handle.model, video, vt, audio, 0.5)

                # Recovery check 2: immediate next forward succeeds identically!
                v4, a4 = seq.forward(handle.model, video, vt, audio, 0.5)
                self.assertTrue(torch.equal(v1, v4))
                self.assertTrue(torch.equal(a1, a4))

                # Fault injection 3: failure during PostAdapter
                with mock.patch.object(
                    handle.model.post_adapter,
                    "forward_activation_offload",
                    side_effect=RuntimeError("Simulated OOM in PostAdapter"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "Simulated OOM in PostAdapter"):
                        seq.forward(handle.model, video, vt, audio, 0.5)

                # Recovery check 3: immediate next forward succeeds identically!
                v5, a5 = seq.forward(handle.model, video, vt, audio, 0.5)
                self.assertTrue(torch.equal(v1, v5))
                self.assertTrue(torch.equal(a1, a5))
            finally:
                handle.close()

    def test_constrained_plan_resolution_policy(self) -> None:
        """P0-07 & P0-11: safe unified constrained execution plan across 4 GB / 8 GB / 48 GB / 30 GB RAM / non-pread."""
        flag_cfg = magi2_flagship_config()
        prev_cfg = magi2_preview_config()
        ref_cfg = magi2_refiner_config()
        cuda0 = torch.device("cuda:0")

        # 1. 4 GB GPU + 28 GB RAM + Flagship (22 GiB core, 3.1 GiB MoE layer) -> full 4 GB / 30 GB constrained profile
        #    with VRAM-guarded 2-slot async MoE double-buffering & RAM-guarded MoE prefetch enabled!
        co, ao, cs, slots, pref = _resolve_constrained_plan(
            exec_device=cuda0,
            config=flag_cfg,
            dtype=torch.bfloat16,
            core_bytes=22 << 30,
            per_layer_moe_bytes=3200 << 20,
            core_offload="auto",
            activation_offload="auto",
            core_streaming="auto",
            head_buffer_slots=2,
            _total_vram_bytes=4 << 30,
            _free_vram_bytes=3500 << 20,
            _avail_ram_bytes=28 << 30,
            _supports_pread=True,
        )
        self.assertEqual((co, ao, cs, slots, pref), ("layer", "cpu", "nvme_streaming", 2, True))

        # 1b. Tight 4 GB GPU (only 2.0 GiB free VRAM) + tight 8 GiB free RAM -> clamps back to 1-slot & no MoE prefetch!
        co, ao, cs, slots, pref = _resolve_constrained_plan(
            exec_device=cuda0,
            config=flag_cfg,
            dtype=torch.bfloat16,
            core_bytes=22 << 30,
            per_layer_moe_bytes=3200 << 20,
            core_offload="auto",
            activation_offload="auto",
            core_streaming="auto",
            head_buffer_slots=2,
            _total_vram_bytes=4 << 30,
            _free_vram_bytes=2048 << 20,
            _avail_ram_bytes=8 << 30,
            _supports_pread=True,
        )
        self.assertEqual((co, ao, cs, slots, pref), ("layer", "cpu", "nvme_streaming", 1, False))

        # 2. 6 GB GPU + 28 GB RAM + Preview (6.5 GiB core, 1.1 GiB MoE layer) -> act offload cpu, resident core fits RAM!
        co, ao, cs, slots, pref = _resolve_constrained_plan(
            exec_device=cuda0,
            config=prev_cfg,
            dtype=torch.bfloat16,
            core_bytes=6656 << 20,
            per_layer_moe_bytes=1126 << 20,
            core_offload="auto",
            activation_offload="auto",
            core_streaming="auto",
            head_buffer_slots=2,
            _total_vram_bytes=6 << 30,
            _free_vram_bytes=5500 << 20,
            _avail_ram_bytes=28 << 30,
            _supports_pread=True,
        )
        self.assertEqual((co, ao, cs, slots, pref), ("layer", "cpu", "resident", 2, True))

        # 3. 8 GB GPU + Refiner (eager SwiGLU7 = 14.05 GiB > 7.2 GiB free) -> auto-enables activation offload!
        co, ao, cs, slots, pref = _resolve_constrained_plan(
            exec_device=cuda0,
            config=ref_cfg,
            dtype=torch.bfloat16,
            core_bytes=4 << 30,
            per_layer_moe_bytes=0,
            core_offload="auto",
            activation_offload="auto",
            core_streaming="auto",
            head_buffer_slots=2,
            _total_vram_bytes=8 << 30,
            _free_vram_bytes=7372 << 20,
            _avail_ram_bytes=32 << 30,
            _supports_pread=True,
        )
        self.assertEqual((co, ao, cs, slots, pref), ("layer", "cpu", "resident", 1, False))

        # 4. 48 GB L40S + Preview -> full-speed resident fast path untouched!
        co, ao, cs, slots, pref = _resolve_constrained_plan(
            exec_device=cuda0,
            config=prev_cfg,
            dtype=torch.bfloat16,
            core_bytes=6656 << 20,
            per_layer_moe_bytes=1126 << 20,
            core_offload="auto",
            activation_offload="auto",
            core_streaming="auto",
            head_buffer_slots=2,
            _total_vram_bytes=48 << 30,
            _free_vram_bytes=46 << 30,
            _avail_ram_bytes=128 << 30,
            _supports_pread=True,
        )
        self.assertEqual((co, ao, cs, slots, pref), ("none", "none", "resident", 2, True))

        # 5. Non-pread platform rejects forced core_streaming="nvme_streaming" loudly
        with self.assertRaises(RuntimeError):
            _resolve_constrained_plan(
                exec_device=cuda0,
                config=flag_cfg,
                dtype=torch.bfloat16,
                core_bytes=22 << 30,
                per_layer_moe_bytes=3 << 30,
                core_offload="auto",
                activation_offload="auto",
                core_streaming="nvme_streaming",
                head_buffer_slots=1,
                _total_vram_bytes=4 << 30,
                _free_vram_bytes=3 << 30,
                _avail_ram_bytes=28 << 30,
                _supports_pread=False,
            )

        # 6. Incompatible forced CUDA combinations rejected loudly
        with self.assertRaises(ValueError):
            _resolve_constrained_plan(
                exec_device=cuda0,
                config=prev_cfg,
                dtype=torch.bfloat16,
                core_bytes=6 << 30,
                per_layer_moe_bytes=1 << 30,
                core_offload="none",
                activation_offload="cpu",
                core_streaming="resident",
                head_buffer_slots=1,
                _total_vram_bytes=48 << 30,
                _free_vram_bytes=46 << 30,
                _avail_ram_bytes=64 << 30,
                _supports_pread=True,
            )
        with self.assertRaises(ValueError):
            _resolve_constrained_plan(
                exec_device=cuda0,
                config=prev_cfg,
                dtype=torch.bfloat16,
                core_bytes=6 << 30,
                per_layer_moe_bytes=1 << 30,
                core_offload="none",
                activation_offload="none",
                core_streaming="nvme_streaming",
                head_buffer_slots=1,
                _total_vram_bytes=48 << 30,
                _free_vram_bytes=46 << 30,
                _avail_ram_bytes=64 << 30,
                _supports_pread=True,
            )

    def test_checkpoint_resources_lock_lifecycle_and_tamper_detection(self) -> None:
        """P0-12, P0-13, P0-14: lock lifecycle across dense-only, resident MoE + streamed core,
        dual streaming, constructor failure, idempotent close, and corrupt/tampered shard rejection."""
        def _can_acquire_exclusive(target: Path) -> bool:
            try:
                fd = acquire_checkpoint_lock(target.resolve(), exclusive=True)
            except BlockingIOError:
                return False
            release_checkpoint_lock(fd)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            # A. Dense-only Refiner: resident releases lock immediately; streamed core holds lock until close()!
            ref_cfg = _mini_variant_config("refiner")
            ref_dir = _write_synthetic_fitq2_checkpoint(Path(tmp) / "ref_ckpt", ref_cfg, seed=71)

            h_ref_res = load_magi2_fitq2_checkpoint(
                ref_dir, core_streaming="resident", device="cpu", dtype=torch.float32
            )
            self.assertTrue(_can_acquire_exclusive(ref_dir), "Resident dense-only load must release shared lock")
            h_ref_res.close()

            h_ref_cs = load_magi2_fitq2_checkpoint(
                ref_dir, core_streaming="nvme_streaming", device="cpu", dtype=torch.float32
            )
            self.assertFalse(_can_acquire_exclusive(ref_dir), "Streamed dense-only core must hold shared lock until close")
            h_ref_cs.close()
            h_ref_cs.close()  # idempotent double close
            self.assertTrue(_can_acquire_exclusive(ref_dir), "Shared lock must be released after close()")

            # B. MoE Preview: resident MoE + streamed core MUST keep lock; dual streaming keeps lock until close!
            prev_cfg = _mini_variant_config("preview")
            prev_dir = _write_synthetic_fitq2_checkpoint(Path(tmp) / "prev_ckpt", prev_cfg, seed=72)

            h_mix = load_magi2_fitq2_checkpoint(
                prev_dir, load_mode="resident", core_streaming="nvme_streaming", device="cpu", dtype=torch.float32
            )
            self.assertFalse(
                _can_acquire_exclusive(prev_dir),
                "Resident MoE + streamed core must NOT prematurely unlock shared lock!",
            )
            h_mix.close()
            self.assertTrue(_can_acquire_exclusive(prev_dir))

            h_dual = load_magi2_fitq2_checkpoint(
                prev_dir,
                load_mode="nvme_streaming",
                core_streaming="nvme_streaming",
                activation_offload="cpu",
                device="cpu",
                dtype=torch.float32,
                verify_hashes=True,
            )
            self.assertFalse(_can_acquire_exclusive(prev_dir))
            # Tamper core.safetensors IN-PLACE while open -> next forward must fail loudly!
            core_p = prev_dir / CORE_SHARD_NAME
            raw_core = bytearray(core_p.read_bytes())
            raw_core[-1] ^= 0xFF
            core_p.write_bytes(bytes(raw_core))
            grid = (2, 2, 2)
            seq = Magi2Sequence(prev_cfg, grid=grid, fps=12.5, audio_len=3, text=torch.randn(4, prev_cfg.text_in_channels))
            with self.assertRaises(RuntimeError):
                seq.forward(
                    h_dual.model,
                    torch.randn(prev_cfg.video_in_channels, *grid),
                    torch.tensor([0.5, 0.5]),
                    torch.randn(3, prev_cfg.audio_in_channels),
                    0.5,
                )
            h_dual.close()
            self.assertTrue(_can_acquire_exclusive(prev_dir))

            # C. Load failure on corrupted shard MUST release shared lock cleanly!
            with self.assertRaises(ValueError):
                load_magi2_fitq2_checkpoint(
                    prev_dir,
                    load_mode="nvme_streaming",
                    core_streaming="nvme_streaming",
                    device="cpu",
                    dtype=torch.float32,
                    verify_hashes=True,
                )
            self.assertTrue(_can_acquire_exclusive(prev_dir), "Failed load must release shared lock cleanly")

    def test_unified_single_file_merge_load_parity_and_verification(self) -> None:
        """Merge sharded Preview + Refiner into single unified `.safetensors`, verify bit-exact parity,
        locking, hash validation, and tamper rejection in resident & dual-streaming + activation-offload modes."""
        def _can_acquire_exclusive(target: Path) -> bool:
            try:
                fd = acquire_checkpoint_lock(target.resolve(), exclusive=True)
            except BlockingIOError:
                return False
            release_checkpoint_lock(fd)
            return True

        with tempfile.TemporaryDirectory() as tmp:
            for variant in ("preview", "refiner"):
                cfg = _mini_variant_config(variant)
                sharded_dir = _write_synthetic_fitq2_checkpoint(Path(tmp) / f"sharded_{variant}", cfg, seed=88)
                unified_path = Path(tmp) / f"magi2_{variant}_unified.safetensors"

                merge_res = merge_sharded_to_single_safetensors(sharded_dir, unified_path, verify_hashes=True)
                self.assertTrue(unified_path.is_file())
                self.assertEqual(merge_res["layout"], UNIFIED_SINGLE_FILE_LAYOUT)
                self.assertEqual(merge_res["format"], FORMAT_VERSION)
                self.assertEqual(merge_res["variant"], variant)
                self.assertEqual(load_config_from_dir(unified_path).to_dict(), cfg.to_dict())

                # overwrite=False must refuse to clobber existing file
                with self.assertRaises(FileExistsError):
                    merge_sharded_to_single_safetensors(sharded_dir, unified_path, overwrite=False)

                # Wrong expected_sha256 must fail loudly and release lock
                with self.assertRaises(ValueError):
                    load_magi2_fitq2_checkpoint(
                        unified_path,
                        verify_hashes=True,
                        expected_sha256="0" * 64,
                        device="cpu",
                        dtype=torch.float32,
                    )
                self.assertTrue(_can_acquire_exclusive(unified_path))

                # Load sharded reference vs unified resident vs unified full-constrained streaming!
                h_sharded = load_magi2_fitq2_checkpoint(
                    sharded_dir, load_mode="resident", core_streaming="resident", device="cpu", dtype=torch.float32
                )
                h_uni_res = load_magi2_fitq2_checkpoint(
                    unified_path,
                    load_mode="resident",
                    core_streaming="resident",
                    activation_offload="none",
                    verify_hashes=True,
                    expected_sha256=merge_res["sha256"],
                    device="cpu",
                    dtype=torch.float32,
                )
                self.assertTrue(_can_acquire_exclusive(unified_path), "All-resident unified load must release lock")

                h_uni_stream = load_magi2_fitq2_checkpoint(
                    unified_path,
                    load_mode="nvme_streaming",
                    core_streaming="nvme_streaming",
                    activation_offload="cpu",
                    verify_hashes=True,
                    expected_sha256=merge_res["sha256"],
                    device="cpu",
                    dtype=torch.float32,
                )
                self.assertFalse(
                    _can_acquire_exclusive(unified_path),
                    "Streamed unified single-file load must hold shared lock until close()",
                )
                try:
                    torch.manual_seed(909)
                    grid = (2, 2, 2)
                    video = torch.randn(cfg.video_in_channels, *grid)
                    audio = torch.randn(3, cfg.audio_in_channels)
                    text = torch.randn(4, cfg.text_in_channels)
                    seq = Magi2Sequence(cfg, grid=grid, fps=12.5, audio_len=3, text=text, device="cpu")
                    vt = torch.tensor([0.5, 0.5])

                    v_sh, a_sh = seq.forward(h_sharded.model, video, vt, audio, 0.5)
                    v_ur, a_ur = seq.forward(h_uni_res.model, video, vt, audio, 0.5)
                    v_us, a_us = seq.forward(h_uni_stream.model, video, vt, audio, 0.5)

                    # Bit-exact between sharded resident and unified resident!
                    self.assertTrue(torch.equal(v_sh, v_ur))
                    self.assertTrue(torch.equal(a_sh, a_ur))
                    # Exact numerical parity on unified activation-offload + dual core/MoE streaming!
                    self.assertLess(float((v_sh - v_us).abs().max().item()), 1e-5)
                    self.assertLess(float((a_sh - a_us).abs().max().item()), 1e-5)

                    if cfg.moe.enabled:
                        assert h_uni_stream.streamer is not None
                        self.assertEqual(h_uni_stream.streamer.stats["disk_reads"], len(cfg.moe.moe_layers))
                    assert h_uni_stream.core_streamer is not None
                    self.assertEqual(h_uni_stream.core_streamer.stats["layer_reads"], cfg.num_layers)

                    # In-place tamper of unified single file must fail loudly on next forward!
                    raw_u = bytearray(unified_path.read_bytes())
                    raw_u[-1] ^= 0xFF
                    unified_path.write_bytes(bytes(raw_u))
                    with self.assertRaises(RuntimeError):
                        seq.forward(h_uni_stream.model, video, vt, audio, 0.5)
                finally:
                    h_sharded.close()
                    h_uni_res.close()
                    h_uni_stream.close()
                    h_uni_stream.close()  # idempotent double close (no double-close on shared unified fd!)
                self.assertTrue(_can_acquire_exclusive(unified_path))

    def test_quantizer_on_moe_shard_written_callback_and_hf_streaming_uploader(self) -> None:
        """Verify `on_moe_shard_written` + `on_before_publish` in both RTN and GPTAQ/LDLQ paths,
        plus `_IncrementalHFShardUploader` batching, retries, and node schema."""
        cfg = _mini_variant_config("preview")
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_hf_preview"
            src_dir.mkdir(parents=True)
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

            torch.manual_seed(404)
            dense_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
            for p in dense_model.parameters():
                torch.nn.init.normal_(p, std=0.02)
            # Save in canonical single model.safetensors format
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in dense_model.state_dict().items()},
                str(src_dir / "model.safetensors"),
            )

            # 1. RTN path callback order & staging visibility
            interop = get_fitq_interop()
            rtn_events: list[tuple[str, int, bool, str]] = []
            rtn_out = Path(tmp) / "out_rtn"
            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                quantize_magi2_checkpoint(
                    src_dir,
                    rtn_out,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    compute_device="cpu",
                    _allow_cpu_encoder=True,
                    interop=interop,
                    on_moe_shard_written=lambda li, sp, meta: rtn_events.append(
                        ("shard", li, sp.is_file(), str(meta["file"]))
                    ),
                    on_before_publish=lambda st_dir: rtn_events.append(
                        ("before_publish", -1, st_dir.is_dir() and not rtn_out.exists(), "publish")
                    ),
                )
            self.assertEqual(
                rtn_events,
                [
                    ("shard", 1, True, "moe_layer_01.safetensors"),
                    ("shard", 2, True, "moe_layer_02.safetensors"),
                    ("before_publish", -1, True, "publish"),
                ],
            )
            self.assertTrue((rtn_out / "magi2_fitq_manifest.json").is_file())

            # 2. Calibrated LDLQ/GPTAQ path callback order & staging visibility
            samples = build_flow_matching_block0_samples(
                dense_model,
                video_z0_list=[torch.randn(cfg.video_in_channels, 2, 2, 2)],
                audio_z0_list=[torch.randn(3, cfg.audio_in_channels)],
                text_feat_list=[torch.randn(4, cfg.text_in_channels)],
                sigmas=(0.5,),
                device="cpu",
            )
            cal_events: list[tuple[str, int, bool, str]] = []
            cal_out = Path(tmp) / "out_ldlq"
            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                quantize_magi2_checkpoint(
                    src_dir,
                    cal_out,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    gptaq_alpha=0.0,
                    calib_samples=samples,
                    compute_device="cpu",
                    _allow_cpu_encoder=True,
                    interop=interop,
                    on_moe_shard_written=lambda li, sp, meta: cal_events.append(
                        ("shard", li, sp.is_file(), str(meta["file"]))
                    ),
                    on_before_publish=lambda st_dir: cal_events.append(
                        ("before_publish", -1, st_dir.is_dir() and not cal_out.exists(), "publish")
                    ),
                )
            self.assertEqual(
                cal_events,
                [
                    ("shard", 1, True, "moe_layer_01.safetensors"),
                    ("shard", 2, True, "moe_layer_02.safetensors"),
                    ("before_publish", -1, True, "publish"),
                ],
            )

            # 3. _IncrementalHFShardUploader batching + transient retry + failed-batch post-publish retry
            class _FakeOp:
                def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
                    self.path_in_repo = path_in_repo
                    self.path_or_fileobj = path_or_fileobj

            commits: list[list[str]] = []
            attempt_counter = {"n": 0}

            class _FakeHfApi:
                def create_commit(self, *, repo_id, repo_type, operations, commit_message):
                    attempt_counter["n"] += 1
                    # Fail 1st attempt transiently, succeed on 2nd; fail batch 2 completely to test retry_failed_from_dir
                    if attempt_counter["n"] == 1:
                        raise ConnectionError("transient network hiccup")
                    if len(operations) == 1 and attempt_counter["n"] <= 4:
                        raise ConnectionError("temporary outage on final shard")
                    for op in operations:
                        assert Path(op.path_or_fileobj).is_file(), f"missing file {op.path_or_fileobj}"
                    commits.append([op.path_in_repo for op in operations])

            s1 = Path(tmp) / "moe_layer_01.safetensors"
            s2 = Path(tmp) / "moe_layer_02.safetensors"
            s3 = Path(tmp) / "moe_layer_03.safetensors"
            for sp in (s1, s2, s3):
                sp.write_bytes(b"dummy-shard")

            up = _IncrementalHFShardUploader(
                _FakeHfApi(),
                "IHaBiS/test-repo",
                subdir="preview-test",
                batch_layers=2,
                max_retries=2,
                base_backoff_s=0.001,
                commit_op_cls=_FakeOp,
            )
            up.enqueue_shard(1, s1, s1.name)
            up.enqueue_shard(2, s2, s2.name)
            up.enqueue_shard(3, s3, s3.name)
            up.flush_and_join()
            self.assertEqual(commits, [["preview-test/moe_layer_01.safetensors", "preview-test/moe_layer_02.safetensors"]])
            self.assertEqual(up.failed_items, [(3, "moe_layer_03.safetensors")])

            # Retry failed shard cleanly from published directory
            up.retry_failed_from_dir(Path(tmp))
            self.assertEqual(
                commits,
                [
                    ["preview-test/moe_layer_01.safetensors", "preview-test/moe_layer_02.safetensors"],
                    ["preview-test/moe_layer_03.safetensors"],
                ],
            )
            self.assertEqual(len(up.uploaded_files), 3)

            # 4. ComfyUI node input schema check
            inputs = MAGI2ModelLoader.INPUT_TYPES()
            self.assertIn("activation_offload", inputs["optional"])
            self.assertIn("core_streaming", inputs["optional"])
            self.assertIn("unified .safetensors", inputs["required"]["checkpoint_dir"][1]["tooltip"])

    def test_probe_only_sensitivity_mode_and_bpw_solver_compatibility(self) -> None:
        """Verify `probe_only=True` skips shard encoding, never touches `output_dir`, and saves valid
        sensitivity JSON directly consumable by `solve_magi2_fitq2_code_map` (both RTN and calibrated modes)."""
        import fitq_comfy.quantizer.sensitivity as fitq_sens
        from magi2_fitq.quantizer.sensitivity_bpw import (
            moe_bank_code_key,
            solve_magi2_fitq2_code_map,
        )

        cfg = _mini_variant_config("preview")
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_probe_preview"
            src_dir.mkdir(parents=True)
            (src_dir / "config.json").write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

            torch.manual_seed(505)
            dense_model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
            for p in dense_model.parameters():
                torch.nn.init.normal_(p, std=0.02)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in dense_model.state_dict().items()},
                str(src_dir / "model.safetensors"),
            )

            untouched_out = Path(tmp) / "must_not_be_created"

            # 1. probe_only=True without save_sensitivity_path must fail loudly
            with self.assertRaises(ValueError):
                quantize_magi2_checkpoint(
                    src_dir,
                    untouched_out,
                    probe_only=True,
                    compute_device="cpu",
                    _allow_cpu_encoder=True,
                )
            self.assertFalse(untouched_out.exists())

            interop = get_fitq_interop()
            samples = build_flow_matching_block0_samples(
                dense_model,
                video_z0_list=[torch.randn(cfg.video_in_channels, 2, 2, 2)],
                audio_z0_list=[torch.randn(3, cfg.audio_in_channels)],
                text_feat_list=[torch.randn(4, cfg.text_in_channels)],
                sigmas=(0.5,),
                device="cpu",
            )

            def _cpu_dequant_u8(sp, words: torch.Tensor, n_out: int, k_in: int) -> torch.Tensor:
                u32 = words.detach().cpu().contiguous().numpy().view(np.uint32)
                tiles = interop.spec.decode_tiles(sp, u32.reshape(-1, sp.W))
                q_u8 = (
                    tiles.reshape(n_out // 16, k_in // 16, 16, 16)
                    .transpose(0, 2, 1, 3)
                    .reshape(n_out, k_in)
                )
                return torch.from_numpy(np.ascontiguousarray(q_u8))

            with (
                mock.patch.object(fitq_sens, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix),
                mock.patch.object(interop.cuda_rt, "dequant_u8", side_effect=_cpu_dequant_u8),
            ):
                # 2. Calibrated probe_only (with full W2 Hessian!)
                sens_cal = Path(tmp) / "sens_cal.json"
                res_cal = quantize_magi2_checkpoint(
                    src_dir,
                    untouched_out,
                    preset_name="balanced",
                    save_sensitivity_path=sens_cal,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    probe_only=True,
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
                self.assertFalse(untouched_out.exists(), "probe_only=True must NEVER create output_dir")
                self.assertTrue(res_cal["probe_only"])
                self.assertFalse(res_cal["dry_run"])
                self.assertEqual(Path(res_cal["sensitivity_path"]), sens_cal)
                self.assertTrue(sens_cal.is_file())

                doc_cal = json.loads(sens_cal.read_text(encoding="utf-8"))
                self.assertEqual(doc_cal["variant"], "preview")
                self.assertEqual(doc_cal["mode"], "probe_teacher_routed")
                self.assertEqual(doc_cal["probe_approximation"], "bf16_teacher_routed_top_expert")
                stats_cal = doc_cal["layer_stats"]
                self.assertEqual(len(stats_cal), res_cal["entries"])
                self.assertIn("block.layers.1.attention.linear_qkv.weight", stats_cal)
                self.assertIn("block.layers.1.mlp.split_linear.weight", stats_cal)
                self.assertIn("block.layers.1.mlp.merge_linear.weight", stats_cal)
                self.assertIn(moe_bank_code_key(1, "w13"), stats_cal)
                self.assertIn(moe_bank_code_key(1, "w2"), stats_cal)
                self.assertIn(moe_bank_code_key(2, "w13"), stats_cal)
                self.assertIn(moe_bank_code_key(2, "w2"), stats_cal)

                # Feed directly into solve_magi2_fitq2_code_map (exact solver behind scripts/solve_magi2_bpw.py!)
                code_map, summary = solve_magi2_fitq2_code_map(stats_cal, target_bpw=2.25, interop=interop)
                self.assertEqual(set(code_map.keys()), set(stats_cal.keys()))
                self.assertLessEqual(float(summary["achieved_bpw"]), 2.25 + 1e-4)

                # 3. RTN probe_only (output_dir=None!)
                sens_rtn = Path(tmp) / "sens_rtn.json"
                res_rtn = quantize_magi2_checkpoint(
                    src_dir,
                    None,
                    preset_name="balanced",
                    save_sensitivity_path=sens_rtn,
                    compute_device="cpu",
                    probe_only=True,
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
                self.assertTrue(res_rtn["probe_only"])
                self.assertTrue(sens_rtn.is_file())
                doc_rtn = json.loads(sens_rtn.read_text(encoding="utf-8"))
                self.assertEqual(doc_rtn["mode"], "probe_rtn")
                self.assertEqual(doc_rtn["probe_approximation"], "unweighted_expert0_rtn")
                self.assertEqual(set(doc_rtn["layer_stats"].keys()), set(stats_cal.keys()))

    def test_astra_audit_batch2b_p0_p1_p2_regressions(self) -> None:
        """Focused regressions for ALL 1 P0 + 9 P1 + 8 P2 findings from Astra Batch 2B audit."""
        import threading
        import time
        import magi2_fitq.loader.model_loader as ml_mod
        import magi2_fitq.model.mhl_moe as mhl_mod
        from magi2_fitq.loader.nvme_streamer import Magi2MoELayerStreamer
        from magi2_fitq.model.mhl_moe import Magi2DenseMLP
        from magi2_fitq.quantizer.gptaq_driver import capture_layer_inputs

        # --- 1) P0 #1 + P1 #7 + P2 format.py: no predictable .tmp truncation, source artifact guard, sidecar ---
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _mini_variant_config("preview")
            sharded = _write_synthetic_fitq2_checkpoint(Path(tmp) / "sharded_p0", cfg, seed=111)
            out_uni = Path(tmp) / "unified.safetensors"

            # Preexisting `.safetensors.tmp` file must NEVER be truncated or removed!
            sentinel_tmp = out_uni.with_suffix(".safetensors.tmp")
            sentinel_tmp.write_bytes(b"KEEP_ME_UNTOUCHED")

            # Destination collisions with ANY source checkpoint artifact must be rejected even with overwrite=True!
            for bad_dst in (
                sharded / "magi2_fitq_manifest.json",
                sharded / "config.json",
                sharded / "core.safetensors",
                sharded / "moe_layer_01.safetensors",
                sharded.parent / f".{sharded.name}.publish.lock",
            ):
                with self.assertRaises(ValueError):
                    merge_sharded_to_single_safetensors(sharded, bad_dst, overwrite=True)

            # Successful merge with write_sha256_sidecar=True preserves sentinel_tmp!
            m_info = merge_sharded_to_single_safetensors(
                sharded, out_uni, overwrite=False, verify_hashes=True, write_sha256_sidecar=True
            )
            self.assertEqual(sentinel_tmp.read_bytes(), b"KEEP_ME_UNTOUCHED")
            sidecar_p = Path(f"{out_uni}.sha256")
            self.assertTrue(sidecar_p.is_file())
            self.assertIn(m_info["sha256"], sidecar_p.read_text(encoding="utf-8"))

            # Atomic no-clobber: overwrite=False must refuse to clobber existing output
            orig_bytes = out_uni.read_bytes()
            with self.assertRaises(FileExistsError):
                merge_sharded_to_single_safetensors(sharded, out_uni, overwrite=False)
            self.assertEqual(out_uni.read_bytes(), orig_bytes)

            # --- 2) P1 #8: unified verify_hashes=True fails closed without expected_sha256 / sidecar ---
            # Sidecar present -> succeeds automatically!
            h_sc = load_magi2_fitq2_checkpoint(
                out_uni, verify_hashes=True, load_mode="nvme_streaming", core_streaming="nvme_streaming", device="cpu", dtype=torch.float32
            )
            h_sc.close()

            # Remove sidecar -> verify_hashes=True without expected_sha256 MUST fail closed!
            sidecar_p.unlink()
            with self.assertRaisesRegex(ValueError, "trusted expected_sha256"):
                load_magi2_fitq2_checkpoint(out_uni, verify_hashes=True, device="cpu", dtype=torch.float32)

            # Non-pread platform + verify_hashes=True + unified streaming MUST fail closed!
            with mock.patch.object(ml_mod, "_SUPPORTS_PREAD", False):
                with self.assertRaisesRegex(RuntimeError, "os.pread"):
                    load_magi2_fitq2_checkpoint(
                        out_uni,
                        verify_hashes=True,
                        expected_sha256=m_info["sha256"],
                        load_mode="nvme_streaming",
                        core_streaming="resident",
                        device="cpu",
                        dtype=torch.float32,
                    )
                # Resident verified load on non-pread still works using single in-memory verified buffer!
                h_np_res = load_magi2_fitq2_checkpoint(
                    out_uni,
                    verify_hashes=True,
                    expected_sha256=m_info["sha256"],
                    load_mode="resident",
                    core_streaming="resident",
                    device="cpu",
                    dtype=torch.float32,
                )
                h_np_res.close()

            # MAGI2ModelLoader exposes optional expected_sha256
            self.assertIn("expected_sha256", MAGI2ModelLoader.INPUT_TYPES()["optional"])

            # --- 3) P2: resident core loading rejects non-floating ordinary tensor ---
            bad_int_dir = _write_synthetic_fitq2_checkpoint(Path(tmp) / "bad_int_core", _mini_variant_config("refiner"), seed=112, include_fitq2_core_linear=False)
            from safetensors import safe_open as _so

            core_d = {}
            with _so(str(bad_int_dir / CORE_SHARD_NAME), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    core_d[k] = fh.get_tensor(k)
            core_d["pre_adapter.video_embedder.weight"] = torch.zeros_like(core_d["pre_adapter.video_embedder.weight"], dtype=torch.int32)
            save_file(core_d, str(bad_int_dir / CORE_SHARD_NAME))
            # Rewrite manifest size so size check passes and dtype check triggers
            man_p = bad_int_dir / "magi2_fitq_manifest.json"
            mdoc = json.loads(man_p.read_text(encoding="utf-8"))
            new_sz = (bad_int_dir / CORE_SHARD_NAME).stat().st_size
            mdoc["core_shard"]["bytes"] = new_sz
            mdoc["total_bytes"] = new_sz
            man_p.write_text(json.dumps(mdoc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-float"):
                load_magi2_fitq2_checkpoint(bad_int_dir, core_streaming="resident", device="cpu", dtype=torch.float32)

            # --- 4) P1 #10 + P2: concurrent streamer close waits for active drain + owns_fds=False guard ---
            with self.assertRaises(ValueError):
                Magi2MoELayerStreamer(sharded, cfg.moe.moe_layers, cfg.moe.num_heads, owns_fds=False, pinned_shard_fds=None)

            h_race = load_magi2_fitq2_checkpoint(
                sharded, load_mode="nvme_streaming", core_streaming="nvme_streaming", device="cpu", dtype=torch.float32
            )
            assert h_race.core_streamer is not None and h_race.resources is not None
            in_acquire = threading.Event()
            release_acquire = threading.Event()
            close_done = threading.Event()
            errors_race: list[BaseException] = []

            def _holder() -> None:
                try:
                    with h_race.core_streamer.acquire_layer(0):
                        in_acquire.set()
                        release_acquire.wait(timeout=5.0)
                except BaseException as exc:
                    errors_race.append(exc)

            def _direct_closer() -> None:
                try:
                    h_race.core_streamer.close()
                except BaseException as exc:
                    errors_race.append(exc)

            def _owner_closer() -> None:
                try:
                    h_race.close()
                except BaseException as exc:
                    errors_race.append(exc)
                finally:
                    close_done.set()

            t_hold = threading.Thread(target=_holder)
            t_hold.start()
            self.assertTrue(in_acquire.wait(timeout=5.0))
            t_c1 = threading.Thread(target=_direct_closer)
            t_c2 = threading.Thread(target=_owner_closer)
            t_c1.start()
            time.sleep(0.05)
            t_c2.start()
            time.sleep(0.05)
            # Owner close MUST still be blocked waiting for active holder to finish draining!
            self.assertFalse(close_done.is_set(), "Concurrent resources.close() returned before active read drained!")
            release_acquire.set()
            t_hold.join(timeout=5.0)
            t_c1.join(timeout=5.0)
            t_c2.join(timeout=5.0)
            self.assertTrue(close_done.is_set())
            self.assertEqual(errors_race, [])

        # --- 5) P1 #5: Chunked Magi2DenseMLP.forward parity & full hook capture across chunks ---
        torch.manual_seed(606)
        cfg_d = _mini_variant_config("flagship")
        mlp = Magi2DenseMLP(cfg_d, num_modality=3, dtype=torch.float32).eval()
        for p in mlp.parameters():
            torch.nn.init.normal_(p, std=0.05)
        mod_v = torch.tensor([VIDEO] * 7 + [AUDIO] * 5 + [TEXT] * 4, dtype=torch.long)
        ctx_d = ForwardContext(mod_v, valid=16)
        x_d = torch.randn(16, cfg_d.hidden_size, dtype=torch.float32)

        orig_chunk = mhl_mod._DENSE_MLP_EAGER_CHUNK_ROWS
        try:
            mhl_mod._DENSE_MLP_EAGER_CHUNK_ROWS = 100
            y_unchunked = mlp(x_d, ctx_d)
            mhl_mod._DENSE_MLP_EAGER_CHUNK_ROWS = 3
            y_chunked = mlp(x_d, ctx_d)
            self.assertLess(float((y_unchunked - y_chunked).abs().max().item()), 1e-6)

            # Verify capture_layer_inputs concatenates multi-chunk hook activations without truncation!
            cfg_r = _mini_variant_config("refiner")
            model_r = Magi2Transformer(cfg_r, allocate_dense_experts=False, dtype=torch.float32).eval()
            samples_r = build_flow_matching_block0_samples(
                model_r,
                video_z0_list=[torch.randn(cfg_r.video_in_channels, 2, 2, 2)],
                audio_z0_list=[torch.randn(3, cfg_r.audio_in_channels)],
                text_feat_list=[torch.randn(4, cfg_r.text_in_channels)],
                sigmas=(0.5,),
                device="cpu",
            )
            cap_r, _, _, _ = capture_layer_inputs(
                model_r.block.layers[1], samples_r, {"mlp.gate_up_proj", "mlp.down_proj"}, device="cpu"
            )
            self.assertEqual(int(cap_r["mlp.gate_up_proj"][0].shape[0]), int(samples_r[0].hidden.shape[0]))
            self.assertEqual(int(cap_r["mlp.down_proj"][0].shape[0]), int(samples_r[0].hidden.shape[0]))
        finally:
            mhl_mod._DENSE_MLP_EAGER_CHUNK_ROWS = orig_chunk

        # --- 6) P1 #9: CPU-backed KV tiling parity (tiny max_kv_vram_bytes) across Global & all 3 Refiner modes ---
        torch.manual_seed(707)
        grid_thw = (3, 3, 3)
        num_vid = 27
        valid_t = num_vid + 3 + 3 + 4
        mod_t = torch.tensor(
            [VIDEO] * num_vid + [AUDIO] * 3 + [TEXT] * 3 + [VIDEO] * 4 + [VIDEO, VIDEO, AUDIO, TEXT],
            dtype=torch.long,
        )
        ctx_t = ForwardContext(mod_t, valid_t)
        rows_t = int(mod_t.numel())

        # Global with sinks + extreme tiny max_kv_vram_bytes forcing 3-token CPU KV tiles!
        cfg_g = _mini_variant_config("flagship")
        attn_g = Magi2Attention(cfg_g, num_modality=3, use_local_attn=False, dtype=torch.float32).eval()
        for p in attn_g.parameters():
            torch.nn.init.normal_(p, std=0.05)
        x_t = torch.randn(rows_t, cfg_g.hidden_size, dtype=torch.float32)
        rope_t = torch.randn(rows_t, 12, dtype=torch.float32)
        ref_g = attn_g(x_t, rope_t, ctx_t)
        got_g = attn_g.forward_activation_offload(
            x_t, rope_t, ctx_t, torch.device("cpu"), proj_chunk_rows=5, flash_q_chunk_rows=6,
            online_q_tile=2, online_kv_tile=3, max_kv_vram_bytes=3 * 2 * cfg_g.num_heads_kv * cfg_g.head_dim * 4,
        )
        self.assertLess(float((ref_g - got_g).abs().max().item()), 1e-5)

        # Refiner all 3 modes with CPU-backed KV tiling + direct block-order scatter!
        cfg_rf = _mini_variant_config("refiner")
        attn_rf = Magi2Attention(cfg_rf, num_modality=3, use_local_attn=True, dtype=torch.float32).eval()
        for p in attn_rf.parameters():
            torch.nn.init.normal_(p, std=0.05)
        for spec_t in (
            LocalAttnSpec(num_vid, 3, frame_receptive_field=1, mode="frame_window", grid_thw=grid_thw, valid_tokens=valid_t),
            LocalAttnSpec(num_vid, 3, mode="block_grid", grid_thw=grid_thw, block_sizes=(2, 2, 2), block_radii=(1, 0, 1), valid_tokens=valid_t),
            LocalAttnSpec(num_vid, 3, mode="block_scan", grid_thw=grid_thw, block_sizes=(2, 2, 2), win_size=3, valid_tokens=valid_t),
        ):
            ref_l = attn_rf(x_t, rope_t, ctx_t, local_attn_spec=spec_t)
            got_l = attn_rf.forward_activation_offload(
                x_t, rope_t, ctx_t, torch.device("cpu"), local_attn_spec=spec_t,
                proj_chunk_rows=5, flash_q_chunk_rows=5, online_q_tile=2, online_kv_tile=3,
                max_kv_vram_bytes=4 * 2 * cfg_rf.num_heads_kv * cfg_rf.head_dim * 4,
            )
            self.assertLess(float((ref_l - got_l).abs().max().item()), 1e-5, f"CPU-tiled KV mismatch for {spec_t.mode}")

        # --- 7) P1 #2, #3, #4 + P2: uploader op-ctor failure, reconciliation, on_abort order, sanitization, collision ---
        san = _sanitize_error_message(
            RuntimeError("Failed PUT https://user:pass123@s3.example.com/obj?X-Amz-Signature=secret Bearer tok123 hf_AbCdEfGhIjKlMnOp")
        )
        self.assertNotIn("pass123", san)
        self.assertNotIn("secret", san)
        self.assertNotIn("tok123", san)
        self.assertNotIn("hf_AbCdEfGhIjKlMnOp", san)

        # Remote collision rejection
        for bad_rp in ("sub/core.safetensors", "sub/config.json", "sub/magi2_fitq_manifest.json", "sub/moe_layer_05.safetensors", "sub"):
            with self.assertRaises(ValueError):
                _validate_remote_single_file_path("sub", bad_rp)
        self.assertEqual(_validate_remote_single_file_path("sub", "magi2_unified.safetensors"), "magi2_unified.safetensors")

        with tempfile.TemporaryDirectory() as tmp_u:
            p1 = Path(tmp_u) / "moe_layer_01.safetensors"
            p2 = Path(tmp_u) / "moe_layer_02.safetensors"
            p1.write_bytes(b"s1")
            p2.write_bytes(b"s2")

            op_calls = {"n": 0}
            commits_u: list[list[str]] = []

            class _FlakyOp:
                def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
                    op_calls["n"] += 1
                    # Simulate CommitOperationAdd local I/O failure on very first batch!
                    if op_calls["n"] == 1:
                        raise OSError("Simulated local I/O error during CommitOperationAdd")
                    self.path_in_repo = path_in_repo
                    self.path_or_fileobj = path_or_fileobj

            class _OkApi:
                def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
                    commits_u.append([op.path_in_repo for op in operations])

            up2 = _IncrementalHFShardUploader(
                _OkApi(), "IHaBiS/test", subdir="gen1", batch_layers=1, max_retries=1, base_backoff_s=0.001, commit_op_cls=_FlakyOp
            )
            up2.enqueue_shard(1, p1, p1.name)
            up2.enqueue_shard(2, p2, p2.name)
            up2.flush_and_join()
            # Batch 1 failed in CommitOperationAdd ctor, Batch 2 STILL processed (worker stayed alive!)
            self.assertEqual(commits_u, [["gen1/moe_layer_02.safetensors"]])
            self.assertEqual(up2.failed_items, [(1, "moe_layer_01.safetensors")])
            # Reconcile recovers batch 1 cleanly from published dir!
            reconciled = up2.reconcile_expected_shards(Path(tmp_u), [(1, "moe_layer_01.safetensors"), (2, "moe_layer_02.safetensors")])
            self.assertEqual(reconciled, ["gen1/moe_layer_01.safetensors", "gen1/moe_layer_02.safetensors"])
            self.assertEqual(up2.failed_items, [])
            # Missing expected shard on disk fails loudly!
            with self.assertRaises(FileNotFoundError):
                up2.reconcile_expected_shards(Path(tmp_u), [(99, "moe_layer_99.safetensors")])

            # P1 #3: on_abort fires BEFORE staging_dir is deleted when quantization aborts!
            cfg_ab = _mini_variant_config("preview")
            src_ab = Path(tmp_u) / "src_ab"
            src_ab.mkdir()
            (src_ab / "config.json").write_text(json.dumps(cfg_ab.to_dict()), encoding="utf-8")
            dm = Magi2Transformer(cfg_ab, allocate_dense_experts=True, dtype=torch.float32)
            save_file({k: v.detach().cpu().contiguous() for k, v in dm.state_dict().items()}, str(src_ab / "model.safetensors"))
            seen_staging: list[Path] = []
            abort_saw_staging_alive: list[bool] = []
            interop = get_fitq_interop()

            def _boom_on_shard(li: int, sp: Path, meta: dict):
                seen_staging.append(sp.parent)
                raise RuntimeError("Simulated mid-quantization crash")

            def _on_abort():
                abort_saw_staging_alive.append(bool(seen_staging and seen_staging[0].is_dir()))

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "Simulated mid-quantization crash"):
                    quantize_magi2_checkpoint(
                        src_ab,
                        Path(tmp_u) / "out_ab",
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        compute_device="cpu",
                        _allow_cpu_encoder=True,
                        interop=interop,
                        on_moe_shard_written=_boom_on_shard,
                        on_abort=_on_abort,
                    )
            self.assertEqual(abort_saw_staging_alive, [True], "on_abort must run BEFORE staging_dir rmtree!")
            self.assertFalse(seen_staging[0].exists(), "staging_dir must still be cleaned up after on_abort!")


if __name__ == "__main__":
    unittest.main()
