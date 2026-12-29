#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""End-to-end real GPU generation smoke verification for quantized MAGI-2-preview FITQ 2.0 checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
from pathlib import Path
import sys
import time
import wave

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.model.audio_vae import Magi2AudioVAE
from magi2_fitq.model.sampling import (
    Magi2References,
    Magi2Sequence,
    denoise_euler,
    latent_lengths,
    sample_stream_noise,
)
from scripts.build_calib_bundle import (
    DEFAULT_NEGATIVE_PROMPT,
    WAN22_LATENTS_MEAN,
    WAN22_LATENTS_STD,
    _encode_texts_qwen35,
)


def _save_wav_stereo(path: Path, audio_c_t: torch.Tensor, sample_rate: int = 44100) -> dict[str, float]:
    arr = audio_c_t.detach().float().cpu().clamp(-1.0, 1.0).numpy()  # [2, N]
    rms = float(np.sqrt(np.mean(arr ** 2)))
    peak = float(np.max(np.abs(arr)))
    pcm = (arr.T * 32767.0).round().astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(int(arr.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return {"rms": round(rms, 5), "peak": round(peak, 5), "duration_s": round(arr.shape[1] / sample_rate, 3)}


def _save_keyframe_grid_and_mp4(out_dir: Path, frames_thwc: torch.Tensor, fps: float) -> dict[str, str]:
    from PIL import Image

    arr = (frames_thwc.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    t_cnt, h, w, _ = arr.shape
    n_pick = min(8, t_cnt)
    idxs = np.linspace(0, t_cnt - 1, n_pick).round().astype(int)
    cols = 4 if n_pick >= 4 else n_pick
    rows = math.ceil(n_pick / cols)
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for k, fi in enumerate(idxs):
        r, c = divmod(k, cols)
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = arr[fi]
    grid_path = out_dir / "keyframes_grid.png"
    Image.fromarray(grid).save(grid_path)
    out_paths = {"keyframes_grid": str(grid_path)}
    try:
        import imageio.v3 as iio

        mp4_path = out_dir / "sample_video.mp4"
        iio.imwrite(str(mp4_path), arr, fps=fps)
        out_paths["video_mp4"] = str(mp4_path)
    except Exception as exc:
        logging.warning("Skipping mp4 write (%s); keyframes PNG saved at %s", exc, grid_path)
    return out_paths


@torch.no_grad()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Real GPU generation verification for MAGI-2-preview FITQ 2.0.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Quantized MAGI-2-preview FITQ2 directory")
    ap.add_argument("--ckpt-root", type=Path, required=True, help="Original sand-ai/MAGI-2-preview dir (VAEs + text_encoder)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for PNG grid, WAV, MP4, and JSON metrics")
    ap.add_argument("--prompt", type=str, default="A cinematic shot of a red fox walking through freshly fallen snow in a sunlit pine forest, crisp snow crunching footsteps and soft winter wind.")
    ap.add_argument("--calib-text-cache", type=Path, default=None,
                    help="Optional .pt bundle to reuse cached Qwen3.5 text_feat[text_index] instead of loading 27B LLM")
    ap.add_argument("--text-index", type=int, default=0, help="Prompt index inside --calib-text-cache")
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=3.5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--video-cfg", type=float, default=None)
    ap.add_argument("--audio-cfg", type=float, default=None)
    ap.add_argument("--ear-vae-path", type=Path, default=None, help="Optional EAR-VAE path for Flagship 482B")
    ap.add_argument("--audio-stats-path", type=Path, default=None, help="Optional audio_latent_stats.safetensors for Flagship 482B")
    ap.add_argument("--load-mode", choices=("auto", "resident", "nvme_streaming"), default="resident")
    ap.add_argument("--core-offload", choices=("auto", "none", "layer"), default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    # 1. Text embeddings (positive + SandAI DEFAULT_NEGATIVE_PROMPT for Dual-CFG)
    if args.calib_text_cache is not None and args.calib_text_cache.is_file():
        cache = torch.load(str(args.calib_text_cache), map_location="cpu", weights_only=True)
        pos_text = cache["text_feat"][int(args.text_index)].to(torch.bfloat16)
        neg_text = (
            cache["neg_text_feat"].to(torch.bfloat16)
            if cache.get("neg_text_feat") is not None
            else torch.zeros((1, pos_text.shape[-1]), dtype=torch.bfloat16)
        )
        logging.info("Loaded cached Qwen3.5 text embedding[%d] shape=%s (neg=%s) from %s", int(args.text_index), tuple(pos_text.shape), tuple(neg_text.shape), args.calib_text_cache)
    else:
        feats = _encode_texts_qwen35(args.ckpt_root / "text_encoder", [args.prompt, DEFAULT_NEGATIVE_PROMPT], device=dev)
        pos_text, neg_text = feats[0], feats[1]

    # 2. Load quantized FITQ 2.0 MAGI-2-preview checkpoint
    torch.cuda.reset_peak_memory_stats(dev)
    t_load0 = time.perf_counter()
    handle = load_magi2_fitq2_checkpoint(
        args.checkpoint,
        load_mode=args.load_mode,
        core_offload=args.core_offload,
        head_buffer_slots=2,
        device=dev,
        dtype=torch.bfloat16,
        verify_hashes=False,
    )
    t_load = time.perf_counter() - t_load0
    cfg = handle.config
    resolved_load_mode = handle.load_mode
    resolved_core_offload = handle.core_offload
    logging.info(
        "Loaded %s (%s) in %.2fs | load_mode=%s | core_offload=%s",
        args.checkpoint.name, cfg.variant, t_load, resolved_load_mode, resolved_core_offload,
    )

    fps = float(cfg.sampling.default_fps)
    stride_t, stride_h, stride_w = cfg.sampling.vae_stride
    vid_t, aud_len = latent_lengths(args.seconds, fps, cfg)
    grid = (vid_t, args.height // stride_h, args.width // stride_w)
    v_noise = sample_stream_noise((cfg.video_in_channels, *grid), seed=args.seed, stream="base_video", device=dev)
    a_noise = sample_stream_noise((aud_len, cfg.audio_in_channels), seed=args.seed, stream="base_audio", device=dev)

    pos_seq = Magi2Sequence(cfg, grid=grid, fps=fps, audio_len=aud_len, text=pos_text.to(dev), refs=Magi2References(), device=dev)
    neg_seq = Magi2Sequence(cfg, grid=grid, fps=fps, audio_len=aud_len, text=neg_text.to(dev), refs=Magi2References(), device=dev)

    step_times: list[float] = []
    t_last = [time.perf_counter()]

    def _on_step(step_i: int, total_steps: int) -> None:
        now = time.perf_counter()
        dt = now - t_last[0]
        t_last[0] = now
        step_times.append(dt)
        logging.info("  Step %02d/%02d: %.2fs | VRAM peak=%.2f GiB", step_i, total_steps, dt, torch.cuda.max_memory_allocated(dev) / (1024 ** 3))

    v_cfg = float(cfg.sampling.video_guidance_scale if args.video_cfg is None else args.video_cfg)
    a_cfg = float(cfg.sampling.audio_guidance_scale if args.audio_cfg is None else args.audio_cfg)
    t_gen0 = time.perf_counter()
    v_lat, a_lat = denoise_euler(
        handle.model,
        pos_seq,
        video=v_noise,
        audio=a_noise,
        steps=args.steps,
        video_shift=cfg.sampling.video_shift,
        audio_shift=cfg.sampling.audio_shift,
        neg_seq=neg_seq if (v_cfg != 1.0 or a_cfg != 1.0) else None,
        video_cfg_scale=v_cfg,
        audio_cfg_scale=a_cfg,
        step_callback=_on_step,
    )
    t_gen = time.perf_counter() - t_gen0
    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    v_lat_cpu = v_lat.detach().float().cpu()
    a_lat_cpu = a_lat.detach().float().cpu()
    v_finite = bool(torch.isfinite(v_lat_cpu).all())
    a_finite = bool(torch.isfinite(a_lat_cpu).all())
    logging.info(
        "Generation finished in %.2fs (%.2fs/step) | peak_vram=%.2f GiB | v_finite=%s (std=%.3f) a_finite=%s (std=%.3f)",
        t_gen, t_gen / max(1, args.steps), peak_vram_gb, v_finite, float(v_lat_cpu.std()), a_finite, float(a_lat_cpu.std()),
    )

    handle.close()
    del handle, pos_seq, neg_seq, v_noise, a_noise, v_lat, a_lat
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Decode Audio via REAL Audio VAE (EAR-VAE for Flagship, Stable Audio Open for Preview)
    if cfg.audio_vae_type == "ear_vae":
        av_path = args.ear_vae_path or (args.ckpt_root / "ear_vae.pyt")
        st_path = args.audio_stats_path or (args.ckpt_root / "audio_latent_stats.safetensors")
        audio_vae = Magi2AudioVAE.from_checkpoint(
            av_path, vae_type="ear_vae", stats_path=st_path if st_path.is_file() else None, device=dev
        )
    else:
        audio_vae = Magi2AudioVAE.from_checkpoint(
            args.ckpt_root / "stable-audio-open-1.0", vae_type="stable_audio_open", device=dev
        )
    wav = audio_vae.decode(a_lat_cpu.to(dev))
    if wav.ndim == 3:
        wav = wav[0]
    audio_stats = _save_wav_stereo(args.out / "sample_audio.wav", wav, sample_rate=44100)
    del audio_vae, wav
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Decode Video via REAL Wan2.2 VAE
    video_outputs: dict[str, str] = {}
    wan_pth = args.ckpt_root / "vae" / "Wan2.2_VAE.pth"
    if wan_pth.is_file():
        from comfy.ldm.wan.vae2_2 import WanVAE  # type: ignore

        sd = torch.load(str(wan_pth), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        vae = WanVAE(z_dim=cfg.video_in_channels, temperal_downsample=[False, True, True]).to(device=dev, dtype=torch.bfloat16).eval()
        vae.load_state_dict(sd, strict=True)
        mu = (v_lat_cpu * WAN22_LATENTS_STD + WAN22_LATENTS_MEAN).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
        rgb = vae.decode(mu)[0].detach().float().cpu().mul(0.5).add(0.5).clamp(0.0, 1.0)  # [3, T, H, W]
        frames_thwc = rgb.permute(1, 2, 3, 0).contiguous()
        video_outputs = _save_keyframe_grid_and_mp4(args.out, frames_thwc, fps=fps)
        video_stats = {
            "num_frames": int(frames_thwc.shape[0]),
            "height": int(frames_thwc.shape[1]),
            "width": int(frames_thwc.shape[2]),
            "rgb_mean": round(float(frames_thwc.mean()), 4),
            "rgb_std": round(float(frames_thwc.std()), 4),
        }
        del vae, sd, mu, rgb
        if "video_mp4" in video_outputs and (args.out / "sample_audio.wav").is_file():
            import shutil
            import subprocess

            if shutil.which("ffmpeg"):
                mux_path = args.out / "sample_av.mp4"
                try:
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-loglevel", "error",
                            "-i", video_outputs["video_mp4"],
                            "-i", str(args.out / "sample_audio.wav"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", "-shortest",
                            str(mux_path),
                        ],
                        check=True,
                    )
                    video_outputs["muxed_av_mp4"] = str(mux_path)
                except Exception as exc:
                    logging.warning("ffmpeg mux failed (%s); keeping separate video_mp4 and wav", exc)
    else:
        video_stats = {"skipped": "Wan2.2_VAE.pth not found"}

    report = {
        "checkpoint": str(args.checkpoint),
        "variant": cfg.variant,
        "load_mode": resolved_load_mode,
        "core_offload": resolved_core_offload,
        "grid": list(grid),
        "audio_len": aud_len,
        "steps": args.steps,
        "load_seconds": round(t_load, 2),
        "gen_seconds": round(t_gen, 2),
        "sec_per_step": round(t_gen / max(1, args.steps), 2),
        "peak_vram_gib": round(peak_vram_gb, 2),
        "video_latent": {"finite": v_finite, "mean": round(float(v_lat_cpu.mean()), 4), "std": round(float(v_lat_cpu.std()), 4)},
        "audio_latent": {"finite": a_finite, "mean": round(float(a_lat_cpu.mean()), 4), "std": round(float(a_lat_cpu.std()), 4)},
        "audio_wav": audio_stats,
        "video_rgb": video_stats,
        "outputs": video_outputs,
    }
    (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
