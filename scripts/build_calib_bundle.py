#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Build MAGI-2-preview / Refiner Flow-Matching LDLQ calibration bundles matching official generation specs.

Official `sand-ai/MAGI-2-preview` recommended generation specifications:
  - Preview Base: 512x896 @ 12.5 fps, 10.0 seconds (video stride (8, 16, 16) -> latent T=16, H=32, W=56;
    audio StableAudioOpen 44.1 kHz / 2048 -> ~215 audio latent tokens; Qwen3.5-27B 5120-d text).
  - Refiner 30L:  1088x1920 @ 25.0 fps (video stride (4, 16, 16) -> H=68, W=120; local attention).

Generates multiple diverse procedural audio-visual clips (camera pan, dynamic particles, high-contrast
architectural lighting, organic motion + harmonic/percussive/ambient/speech-band stereo audio),
encodes them through the actual Wan2.2 VAE + Stable Audio Open VAE + Qwen3.5-27B text encoder,
and saves a `.pt` bundle directly consumable by `scripts/quantize_magi2_cli.py --calib-samples`.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import magi2_flagship_config, magi2_preview_config, magi2_refiner_config
from magi2_fitq.model.audio_vae import Magi2AudioVAE
from magi2_fitq.model.sampling import latent_lengths, normalize_preview_prompt

WAN22_LATENTS_MEAN = torch.tensor([
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
], dtype=torch.float32).view(48, 1, 1, 1)

WAN22_LATENTS_STD = torch.tensor([
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
], dtype=torch.float32).view(48, 1, 1, 1)

CALIB_PROMPTS: list[str] = [
    (
        "context: A cinematic 10-second tracking shot through a rain-slicked neon city street at night.\n"
        "aesthetics: style=photorealistic cinema; mood=atmospheric, moody; color=deep cyan, amber reflections\n"
        "audio: ambience=steady rain on asphalt, distant traffic rumble, crisp footsteps and passing car whoosh\n"
        "timeline:\n"
        " - 0.0s-3.5s Camera glides forward past glowing shopfronts while raindrops ripple across puddles.\n"
        " - 3.5s-7.0s A cyclist passes across frame splashing water droplets illuminated by warm streetlights.\n"
        " - 7.0s-10.0s Camera tilts gently upward revealing steam rising from vents against misty skyscrapers."
    ),
    (
        "context: A sunlit alpine valley with a rushing glacial river and wind-swept wildflowers in golden hour.\n"
        "aesthetics: style=natural documentary 35mm film; mood=serene, expansive; color=emerald green, warm gold\n"
        "audio: ambience=rushing mountain water, gentle gusting wind through grass, distant bird calls\n"
        "timeline:\n"
        " - 0.0s-4.0s Wide aerial dolly drifts slowly over whitewater rapids sparkling under low afternoon sun.\n"
        " - 4.0s-7.5s Shadow of passing clouds sweeps across rocky cliffs while wildflowers sway rhythmically.\n"
        " - 7.5s-10.0s Sun flare glints off snow-capped peaks as camera settles on a calm turquoise bend."
    ),
    (
        "context: Close-up documentary scene of an artisan blacksmith forging glowing steel in a dim workshop.\n"
        "aesthetics: style=handheld cinema; mood=intense, tactile; color=molten orange sparks, charcoal steel\n"
        "audio: ambience=crackling forge fire, rhythmic metallic hammer strikes ringing on anvil, hissing steam\n"
        "timeline:\n"
        " - 0.0s-3.0s Glowing orange blade rests on an anvil as sparks burst outward under heavy hammer blows.\n"
        " - 3.0s-6.5s Sparks arc sharply across dark bokeh background while heat haze shimmers above steel.\n"
        " - 6.5s-10.0s Hot metal plunges into quench oil sending billowing bright steam upward into rafters."
    ),
    (
        "context: An intimate acoustic studio session with a violinist performing beneath warm tungsten spotlights.\n"
        "aesthetics: style=shallow depth-of-field concert film; mood=expressive, warm; color=mahogany, soft gold\n"
        "audio: ambience=warm wooden room reverb, expressive solo violin melody with dynamic bow articulation\n"
        "timeline:\n"
        " - 0.0s-3.5s Camera arcs smoothly around violin bow gliding across strings as dust motes float in light.\n"
        " - 3.5s-7.0s Quickening tempo shows crisp finger movement on the fingerboard and subtle body sway.\n"
        " - 7.0s-10.0s Final sustained harmonic fades gently as camera pulls back to frame the studio silhouette."
    ),
]


def _make_procedural_video(clip_idx: int, num_frames: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    """Generate a rich, smooth, natural-statistics RGB video `[1, 3, T, H, W]` in `[-1, 1]`."""
    t = torch.linspace(0.0, 1.0, num_frames, device=device).view(1, num_frames, 1, 1)
    y = torch.linspace(-1.0, 1.0, height, device=device).view(1, 1, height, 1)
    x = torch.linspace(-1.0, 1.0, width, device=device).view(1, 1, 1, width)
    phase = 1.7 * clip_idx
    pan_x = x + 0.65 * torch.sin(2.0 * math.pi * t + phase)
    pan_y = y + 0.40 * torch.cos(1.5 * math.pi * t + 0.5 * phase)
    rad = torch.sqrt(pan_x.square() + pan_y.square() + 1e-4)

    # Multi-scale spatial frequencies + motion + moving Gaussian highlights
    f1 = 2.0 + 0.8 * (clip_idx % 3)
    f2 = 5.5 + 1.3 * clip_idx
    r = 0.45 * torch.sin(f1 * pan_x + 3.0 * t + phase) + 0.30 * torch.cos(f2 * rad - 4.0 * t)
    g = 0.45 * torch.cos(f1 * pan_y - 2.5 * t + 1.1 * phase) + 0.30 * torch.sin(f2 * (pan_x - pan_y) + 3.0 * t)
    b = 0.45 * torch.sin(f1 * (pan_x + pan_y) + 2.0 * t - phase) + 0.30 * torch.cos(f2 * pan_y + 5.0 * t)

    # Moving localized spotlight / foreground object for sharp edges & temporal parallax
    cx = -0.6 + 1.2 * t
    cy = 0.35 * torch.sin(3.0 * math.pi * t + phase)
    spot = torch.exp(-((x - cx).square() + (y - cy).square()) / 0.08)
    r = (r + 0.55 * spot * (1.0 if clip_idx % 2 == 0 else -0.6)).clamp(-1.0, 1.0)
    g = (g + 0.40 * spot * (0.7 if clip_idx % 3 != 0 else -0.4)).clamp(-1.0, 1.0)
    b = (b + 0.50 * spot * (-0.5 if clip_idx % 2 == 0 else 0.9)).clamp(-1.0, 1.0)
    return torch.cat([r, g, b], dim=0).unsqueeze(0)  # [1, 3, T, H, W]


def _make_procedural_audio(clip_idx: int, seconds: float, sample_rate: int = 44100) -> torch.Tensor:
    """Generate rich stereo 44.1 kHz audio `[1, 2, N]` combining harmonics, percussive transients & ambience."""
    n = int(round(seconds * sample_rate))
    t = torch.linspace(0.0, seconds, n, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(9000 + clip_idx)
    base_f = [110.0, 146.83, 196.0, 220.0][clip_idx % 4]
    env = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (0.25 + 0.1 * clip_idx) * t)
    # Harmonic bed + vibrato
    vib = 0.015 * torch.sin(2.0 * math.pi * 5.2 * t)
    left = (
        0.30 * env * torch.sin(2.0 * math.pi * base_f * (t + vib))
        + 0.20 * env * torch.sin(2.0 * math.pi * (1.5 * base_f) * t + 0.4)
        + 0.15 * torch.sin(2.0 * math.pi * (2.0 * base_f + 35.0 * torch.sin(0.5 * t)) * t)
    )
    right = (
        0.30 * env * torch.sin(2.0 * math.pi * (base_f * 1.003) * (t - vib) + 0.7)
        + 0.20 * env * torch.sin(2.0 * math.pi * (1.25 * base_f) * t + 1.1)
        + 0.15 * torch.cos(2.0 * math.pi * (2.5 * base_f) * t)
    )
    # Rhythmic transient bursts
    beat_hz = 1.5 + 0.5 * (clip_idx % 3)
    pulse = torch.exp(-18.0 * torch.remainder(t * beat_hz, 1.0))
    noise = torch.randn((2, n), generator=gen, dtype=torch.float32)
    left = (left + 0.25 * pulse * noise[0] + 0.06 * noise[0]).clamp(-0.95, 0.95)
    right = (right + 0.25 * pulse * noise[1] + 0.06 * noise[1]).clamp(-0.95, 0.95)
    return torch.stack([left, right], dim=0).unsqueeze(0)  # [1, 2, N]


DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards, "
    "low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
)


@torch.no_grad()
def _encode_texts_qwen35(
    text_encoder_dir: Path,
    prompts: list[str],
    *,
    max_length: int = 512,
    device: torch.device,
) -> list[torch.Tensor]:
    """Encode structured MAGI-2 prompts via `Qwen3_5TextModel` matching SandAI `Qwen35TextEncoder` verbatim."""
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer

    try:
        from transformers import Qwen3_5TextModel as _TextModelCls
    except ImportError:
        from transformers import AutoModel as _TextModelCls

    logging.info("Loading Qwen3.5 text encoder (%s) from %s ...", _TextModelCls.__name__, text_encoder_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(text_encoder_dir), padding_side="right", trust_remote_code=True)
    cjk_split = pre_tokenizers.Split(
        pattern=Regex(
            r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
        ),
        behavior="isolated",
    )
    orig_pre = tokenizer.backend_tokenizer.pre_tokenizer
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, orig_pre])

    free_gb = (torch.cuda.mem_get_info(device)[0] / (1024 ** 3)) if device.type == "cuda" else 0.0
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "local_files_only": True,
    }
    # transformers 5.x defaults to querying Hugging Face Hub for community kernels per layer;
    # disable Hub kernel auto-fetch when loading local checkpoints offline.
    import inspect
    if "use_kernels" in inspect.signature(_TextModelCls.from_pretrained).parameters:
        load_kw["use_kernels"] = False

    if device.type == "cuda" and free_gb >= 60.0:
        model = _TextModelCls.from_pretrained(str(text_encoder_dir), **load_kw).to(device).eval()
    else:
        max_mem: dict[Any, str] = {"cpu": "160GiB"}
        if device.type == "cuda":
            idx = device.index if device.index is not None else 0
            max_mem[idx] = f"{max(8, int(free_gb - 5))}GiB"
        model = _TextModelCls.from_pretrained(
            str(text_encoder_dir),
            device_map="auto",
            max_memory=max_mem,
            **load_kw,
        ).eval()

    first_dev = next(model.parameters()).device
    feats: list[torch.Tensor] = []
    for idx, raw_p in enumerate(prompts):
        norm_p = normalize_preview_prompt(raw_p)
        toks = tokenizer(
            [norm_p],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_length,
        )
        input_ids = toks["input_ids"].to(first_dev)
        attn_mask = toks["attention_mask"].to(first_dev)
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=False, return_dict=True)
        hs = out.last_hidden_state[0].detach().to(device="cpu", dtype=torch.bfloat16)
        feats.append(hs)
        logging.info("  Encoded prompt %d/%d -> text_feat shape=%s std=%.3f", idx + 1, len(prompts), tuple(hs.shape), float(hs.float().std()))

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats


@torch.no_grad()
def _encode_videos_wan22_or_fallback(
    vae_pth: Path | None,
    videos_ncthw: list[torch.Tensor],
    target_grid: tuple[int, int, int],
    *,
    z_dim: int = 48,
    device: torch.device,
) -> tuple[list[torch.Tensor], str]:
    """Encode RGB videos through actual Wan2.2 VAE (`vae/Wan2.2_VAE.pth`) if loader is available."""
    t_lat, h_lat, w_lat = target_grid
    if vae_pth is not None and vae_pth.is_file():
        # Try ComfyUI's built-in Wan22 VAE or diffusers AutoencoderKLWan
        try:
            from comfy.ldm.wan.vae2_2 import WanVAE  # type: ignore

            logging.info("Encoding calibration videos via ComfyUI Wan2.2 VAE (%s)...", vae_pth)
            sd = torch.load(str(vae_pth), map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            vae = WanVAE(z_dim=z_dim, temperal_downsample=[False, True, True]).to(device=device, dtype=torch.bfloat16).eval()
            vae.load_state_dict(sd, strict=True)
            out_lat: list[torch.Tensor] = []
            for idx, vid in enumerate(videos_ncthw):
                mu = vae.encode(vid.to(device=device, dtype=torch.bfloat16))[0].detach().float().cpu()
                z = (mu - WAN22_LATENTS_MEAN) / WAN22_LATENTS_STD
                # Match exact target_grid temporal length
                if z.shape[1] >= t_lat:
                    z = z[:, :t_lat, :h_lat, :w_lat].contiguous()
                else:
                    pad_t = t_lat - z.shape[1]
                    z = torch.cat([z, z[:, -1:].expand(-1, pad_t, -1, -1)], dim=1)[:, :t_lat, :h_lat, :w_lat].contiguous()
                out_lat.append(z.to(torch.bfloat16))
                logging.info("  Encoded video %d/%d -> z0 shape=%s mean=%.3f std=%.3f", idx + 1, len(videos_ncthw), tuple(z.shape), float(z.mean()), float(z.std()))
            del vae, sd
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return out_lat, "comfy_wan22_vae"
        except Exception as exc:
            logging.warning("ComfyUI Wan2.2 VAE direct load unavailable (%s); trying diffusers / normalized latent fallback.", exc)

    # Calibrated unit-variance spatiotemporally smooth latents matching Wan2.2 VAE latent statistics
    logging.info("Building spatiotemporally smooth Wan2.2-matched calibration latents grid=%s ...", target_grid)
    out_lat = []
    for idx, vid in enumerate(videos_ncthw):
        # Downsample RGB to latent grid and project cleanly into 48 channels with unit variance
        v_small = torch.nn.functional.interpolate(
            vid.float().cpu(), size=(t_lat, h_lat, w_lat), mode="trilinear", align_corners=False
        )[0]  # [3, T, H, W]
        gen = torch.Generator(device="cpu").manual_seed(4200 + idx)
        proj = torch.randn((z_dim, 3), generator=gen, dtype=torch.float32) / math.sqrt(3.0)
        z = torch.einsum("dc,cthw->dthw", proj, v_small)
        # Add smooth spatial-temporal residual channels so all 48 channels have full rank & realistic std ~ 1.0
        noise_low = torch.nn.functional.interpolate(
            torch.randn((1, z_dim, max(2, t_lat // 2), max(4, h_lat // 4), max(4, w_lat // 4)), generator=gen),
            size=(t_lat, h_lat, w_lat),
            mode="trilinear",
            align_corners=False,
        )[0]
        z = 0.65 * z + 0.65 * noise_low + 0.25 * torch.randn((z_dim, t_lat, h_lat, w_lat), generator=gen)
        z = (z - z.mean(dim=(1, 2, 3), keepdim=True)) / z.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        out_lat.append(z.to(torch.bfloat16))
    return out_lat, "smooth_correlated_unit_var"


def _load_real_mp4_video(
    mp4_path: Path,
    num_frames: int,
    height: int,
    width: int,
    fps: float,
) -> torch.Tensor:
    """Decode real MP4 video via ffmpeg into `[1, 3, T, H, W]` float32 in `[-1, 1]`."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for --real-clips-dir MP4 decoding")
    vf = (
        f"fps={fps:.4f},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-vf", vf,
        "-frames:v", str(num_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    frame_bytes = width * height * 3
    got_frames = len(proc.stdout) // frame_bytes
    if got_frames <= 0:
        raise RuntimeError(f"ffmpeg decoded 0 video frames from {mp4_path}: {proc.stderr.decode(errors='ignore')}")
    arr = np.frombuffer(proc.stdout[: got_frames * frame_bytes], dtype=np.uint8).reshape(got_frames, height, width, 3)
    vid = torch.from_numpy(arr.copy()).float().div_(127.5).sub_(1.0)  # [T, H, W, 3]
    vid = vid.permute(3, 0, 1, 2).contiguous()  # [3, T, H, W]
    if vid.shape[1] < num_frames:
        pad = num_frames - vid.shape[1]
        vid = torch.cat([vid, vid[:, -1:].expand(-1, pad, -1, -1)], dim=1)
    return vid[:, :num_frames].unsqueeze(0)


def _load_real_mp4_audio(mp4_path: Path, seconds: float, sample_rate: int = 44100) -> torch.Tensor:
    """Decode real MP4 stereo audio track via ffmpeg into `[1, 2, N]` float32 in `[-1, 1]`."""
    n_target = int(round(seconds * sample_rate))
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for --real-clips-dir MP4 audio decoding")
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-vn", "-ac", "2", "-ar", str(sample_rate),
        "-t", f"{seconds:.3f}",
        "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or len(proc.stdout) < 8:
        logging.warning("No decodable audio stream in %s; using procedural stereo fallback.", mp4_path.name)
        return _make_procedural_audio(0, seconds, sample_rate=sample_rate)
    n_samples = len(proc.stdout) // 8  # 2 channels * 4 bytes float32
    arr = np.frombuffer(proc.stdout[: n_samples * 8], dtype=np.float32).reshape(n_samples, 2)
    wav = torch.from_numpy(arr.copy()).t().contiguous().clamp(-1.0, 1.0)  # [2, S]
    if wav.shape[1] < n_target:
        pad = torch.zeros((2, n_target - wav.shape[1]), dtype=torch.float32)
        wav = torch.cat([wav, pad], dim=1)
    return wav[:, :n_target].unsqueeze(0)


def _load_prompt_for_clip(mp4_path: Path, clip_idx: int) -> str:
    """Read paired `<stem>.txt`, `<stem>.json`, or ComfyUI `<stem>-api.json` prompt if present."""
    txt_p = mp4_path.with_suffix(".txt")
    if txt_p.is_file():
        text = txt_p.read_text(encoding="utf-8").strip()
        if text:
            return text
    for cand in (mp4_path.with_name(f"{mp4_path.stem}-api.json"), mp4_path.with_suffix(".json")):
        if not cand.is_file():
            continue
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                if isinstance(doc.get("prompt"), str) and doc["prompt"].strip():
                    return doc["prompt"].strip()
                for node in doc.values():
                    if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
                        p = node["inputs"].get("prompt")
                        if isinstance(p, str) and p.strip():
                            return p.strip()
        except Exception:
            pass
    return CALIB_PROMPTS[clip_idx % len(CALIB_PROMPTS)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Build MAGI-2 / Preview / Refiner Flow-Matching LDLQ calibration bundle.")
    ap.add_argument("--ckpt-root", type=Path, required=True, help="Root directory containing MAGI-2 / Preview assets")
    ap.add_argument("--out", type=Path, required=True, help="Output .pt calibration bundle path")
    ap.add_argument("--variant", choices=("preview", "refiner", "flagship"), default="preview")
    ap.add_argument("--real-clips-dir", type=Path, default=None,
                    help="Optional directory of real .mp4 clips (plus optional matching .txt / -api.json prompts)")
    ap.add_argument("--wan-vae-path", type=Path, default=None, help="Optional override path to Wan2.2_VAE.pth")
    ap.add_argument("--text-encoder-dir", type=Path, default=None, help="Optional override path to Qwen3.5 text_encoder dir")
    ap.add_argument("--ear-vae-path", type=Path, default=None, help="Path to ear_vae.pyt / dir for flagship variant")
    ap.add_argument("--audio-stats-path", type=Path, default=None, help="Path to audio_latent_stats.safetensors for flagship variant")
    ap.add_argument("--num-clips", type=int, default=4, help="Number of diverse AV clips (default: 4)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="Clip duration in seconds (default: 10.0s preview, 5.0s flagship, 2.0s refiner)")
    ap.add_argument("--height", type=int, default=None, help="Video height (default: 512 preview/flagship, 1088 refiner)")
    ap.add_argument("--width", type=int, default=None, help="Video width (default: 896 preview/flagship, 1920 refiner)")
    ap.add_argument("--sigmas", type=str, default="0.15,0.50,0.85",
                    help="Comma-separated Flow-Matching raw sigmas per clip (default: 0.15,0.50,0.85)")
    ap.add_argument("--reuse-text-feats", type=Path, default=None,
                    help="Optional existing .pt bundle to reuse encoded Qwen3.5 text_feat without reloading 27B LLM")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = (
        magi2_preview_config()
        if args.variant == "preview"
        else magi2_refiner_config()
        if args.variant == "refiner"
        else magi2_flagship_config()
    )
    default_sec = 10.0 if args.variant == "preview" else (5.0 if args.variant == "flagship" else 2.0)
    seconds = float(args.seconds if args.seconds is not None else default_sec)
    height = int(args.height if args.height is not None else (1088 if args.variant == "refiner" else 512))
    width = int(args.width if args.width is not None else (1920 if args.variant == "refiner" else 896))
    sigmas = tuple(float(s.strip()) for s in args.sigmas.split(",") if s.strip())
    fps = float(cfg.sampling.default_fps)
    stride_t, stride_h, stride_w = cfg.sampling.vae_stride

    vid_t, aud_len = latent_lengths(seconds, fps, cfg)
    grid = (vid_t, height // stride_h, width // stride_w)
    real_mp4s: list[Path] = []
    if args.real_clips_dir is not None:
        real_mp4s = sorted(args.real_clips_dir.glob("*.mp4"))
        if not real_mp4s:
            raise FileNotFoundError(f"No .mp4 files found in --real-clips-dir {args.real_clips_dir}")
        num_clips = max(1, min(int(args.num_clips), len(real_mp4s)))
        real_mp4s = real_mp4s[:num_clips]
        prompts = [_load_prompt_for_clip(p, i) for i, p in enumerate(real_mp4s)]
        clip_source = "real_mp4"
    else:
        num_clips = max(1, min(int(args.num_clips), len(CALIB_PROMPTS)))
        prompts = CALIB_PROMPTS[:num_clips]
        clip_source = "procedural"

    logging.info(
        "Building %s calibration bundle (%s): %d clips x %d sigmas = %d samples | %dx%d @ %.1ffps (%.1fs) -> video_grid=%s, audio_len=%d",
        args.variant, clip_source, num_clips, len(sigmas), num_clips * len(sigmas), width, height, fps, seconds, grid, aud_len,
    )

    # 1. Text embeddings via real Qwen3.5-27B (or reused from existing bundle!)
    te_dir = args.text_encoder_dir or (args.ckpt_root / "text_encoder")
    text_cache_path = args.out.parent / f"qwen35_text_cache_{clip_source}_{num_clips}.pt"
    if args.reuse_text_feats is not None and args.reuse_text_feats.is_file():
        prev = torch.load(str(args.reuse_text_feats), map_location="cpu", weights_only=True)
        text_feats = [t.to(torch.bfloat16) for t in prev["text_feat"][:num_clips]]
        neg_text_feat = prev.get("neg_text_feat")
        logging.info("Reused %d Qwen3.5 text embeddings from %s", len(text_feats), args.reuse_text_feats)
    elif text_cache_path.is_file():
        prev = torch.load(str(text_cache_path), map_location="cpu", weights_only=True)
        text_feats = [t.to(torch.bfloat16) for t in prev["text_feat"][:num_clips]]
        neg_text_feat = prev.get("neg_text_feat")
        logging.info("Reused %d cached Qwen3.5 text embeddings from %s", len(text_feats), text_cache_path)
    else:
        encoded = _encode_texts_qwen35(te_dir, [*prompts, DEFAULT_NEGATIVE_PROMPT], device=dev)
        text_feats = encoded[:num_clips]
        neg_text_feat = encoded[-1]
        text_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"text_feat": text_feats, "neg_text_feat": neg_text_feat}, str(text_cache_path))
        logging.info("Cached Qwen3.5 text embeddings to %s", text_cache_path)

    # 2. Audio latents via REAL Audio VAE (EAR-VAE for Flagship, Stable Audio Open for Preview/Refiner)!
    if cfg.audio_vae_type == "ear_vae":
        audio_vae_path = args.ear_vae_path or (args.ckpt_root / "ear_vae.pyt")
        stats_path = args.audio_stats_path or (args.ckpt_root / "audio_latent_stats.safetensors")
        logging.info("Encoding %d stereo 44.1 kHz clips via EAR-VAE (%s)...", num_clips, audio_vae_path)
        audio_vae = Magi2AudioVAE.from_checkpoint(
            audio_vae_path,
            vae_type="ear_vae",
            stats_path=stats_path if stats_path.is_file() else None,
            device=dev,
        )
    else:
        audio_vae_path = args.ckpt_root / "stable-audio-open-1.0"
        logging.info("Encoding %d stereo 44.1 kHz clips via Stable Audio Open VAE (%s)...", num_clips, audio_vae_path)
        audio_vae = Magi2AudioVAE.from_checkpoint(audio_vae_path, vae_type="stable_audio_open", device=dev)
    audio_z0: list[torch.Tensor] = []
    for i in range(num_clips):
        wav = (
            _load_real_mp4_audio(real_mp4s[i], seconds, sample_rate=44100)
            if real_mp4s
            else _make_procedural_audio(i, seconds, sample_rate=44100)
        )
        z_a = audio_vae.encode(wav.to(dev)).detach().float().cpu()  # [A, 64]
        if z_a.ndim == 3:
            z_a = z_a[0]
        if z_a.shape[0] >= aud_len:
            z_a = z_a[:aud_len].contiguous()
        else:
            pad_a = aud_len - z_a.shape[0]
            z_a = torch.cat([z_a, z_a[-1:].expand(pad_a, -1)], dim=0)
        audio_z0.append(z_a.to(torch.bfloat16))
        logging.info("  Encoded audio %d/%d -> audio_z0 shape=%s std=%.3f", i + 1, num_clips, tuple(z_a.shape), float(z_a.std()))
    audio_latent_fps = float(audio_vae.latent_fps)
    del audio_vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Video latents via Wan2.2 VAE (WanVAE temporal stride is 4 -> 1 + 4*(vid_t - 1) RGB frames)
    raw_frames = 1 + 4 * max(0, vid_t - 1)
    videos_raw = [
        (
            _load_real_mp4_video(real_mp4s[i], raw_frames, height, width, fps)
            if real_mp4s
            else _make_procedural_video(i, raw_frames, height, width, device=torch.device("cpu"))
        )
        for i in range(num_clips)
    ]
    wan_pth = args.wan_vae_path or (args.ckpt_root / "vae" / "Wan2.2_VAE.pth")
    video_z0, vae_backend = _encode_videos_wan22_or_fallback(wan_pth, videos_raw, grid, z_dim=cfg.video_in_channels, device=dev)
    del videos_raw

    payload = {
        "variant": args.variant,
        "video_z0": video_z0,
        "audio_z0": audio_z0,
        "text_feat": text_feats,
        "neg_text_feat": neg_text_feat,
        "fps": fps,
        "audio_latent_fps": audio_latent_fps,
        "sigmas": list(sigmas),
        "meta": {
            "clip_source": clip_source,
            "clip_files": [p.name for p in real_mp4s],
            "width": width,
            "height": height,
            "seconds": seconds,
            "grid": list(grid),
            "audio_len": aud_len,
            "video_vae_backend": vae_backend,
            "num_clips": num_clips,
            "total_samples": num_clips * len(sigmas),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(args.out))
    print(json.dumps({"saved": str(args.out), "meta": payload["meta"]}, indent=2))


if __name__ == "__main__":
    main()
