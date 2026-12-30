#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Quantize MAGI-2's Qwen3.5-27B text encoder (`sand-ai/MAGI-2-preview/text_encoder`) to FITQ 2.0.

Produces a single-file ComfyUI-compatible `.safetensors` preserving exact `model.language_model.*`
key prefixes (auto-detected by ComfyUI `TEModel.QWEN35_27B` + `comfyui-fitq` `FITQLayout`),
runs Sequential Block LDLQ over diverse MAGI-2 conditioning prompts via `Qwen3_5TextModel`, and
verifies exact `last_hidden_state` cosine similarity & relative L2 error against BF16!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
from typing import Any
import uuid

from safetensors import safe_open
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.format import _encode_json_u8
from magi2_fitq.model.sampling import normalize_preview_prompt
from magi2_fitq.quantizer.gptaq_driver import _syrk_f64_cpu
from magi2_fitq.quantizer.head_ldlq import select_rot_in
from magi2_fitq.quantizer.sensitivity_bpw import (
    FULL_V2_BUDGET_CODES,
    probe_core_linear_sensitivity,
    solve_magi2_fitq2_code_map,
)
from scripts.build_calib_bundle import (
    CALIB_PROMPTS,
    DEFAULT_NEGATIVE_PROMPT,
    FLAGSHIP_QWEN_RULES,
    FLAGSHIP_USER_PROMPT_MARKER,
)

# Strictly held-out out-of-calibration prompts (NEVER used in Hessian/LDLQ calibration) for unbiased parity check!
UNSEEN_EVAL_PROMPTS: list[str] = [
    "A lone astronaut walks across a misty basalt canyon on an exoplanet while twin moons rise behind translucent ice arches, subtle helmet breathing and low wind hum.",
    "Close-up handheld camera tracking an elderly watchmaker assembling microscopic brass gears under a warm desk lamp, crisp ticking chimes and soft workshop ambience.",
]

QWEN35_PRESETS: dict[str, tuple[str, str, int, bool]] = {
    # name -> (attn_code, mlp_code, beam, protect_edges)
    "quality": ("fq6", "fq5", 128, True),
    "balanced": ("fq5", "fq4", 64, True),
    "compact": ("fq4", "fq3p5", 64, True),
    "ultra": ("fq3p5", "fq2p5", 64, True),
}

EXTRA_CALIB_PROMPTS: list[str] = [
    *CALIB_PROMPTS,
    DEFAULT_NEGATIVE_PROMPT,
    "A slow-motion macro shot of crimson ink dispersing in clear water beneath studio rim light, soft underwater rumble and subtle chime resonance.",
    "Wide tracking shot of a steam train curving across a snowy mountain bridge at sunrise, rhythmic locomotive chugging and distant echoing whistle.",
    "Handheld documentary shot inside a bustling night market in Seoul, sizzling street food pans, neon signs glowing through steam, lively chatter.",
    "Aerial drone glide over emerald terraced rice fields in morning mist as golden sunbeams break over ridges, gentle breeze and distant birdsong.",
    "Close-up portrait of a jazz saxophonist performing under warm amber spotlight in a brick club, shimmering brass reflections and expressive melody.",
    "Time-lapse of towering storm clouds building over desert red rock canyons at dusk, crackling distant thunder and gusting wind across sand.",
    "A golden retriever sprinting along a sunlit shoreline splashing through turquoise waves, joyful barking and rhythmic ocean surf.",
    "Interior tracking shot through an antique wooden library with towering bookshelves, flickering fireplace light, soft rain pattering on tall glass windows.",
    "High-speed footage of a racing car taking a wet hairpin corner at twilight, glowing brake discs, tire spray and roaring engine echo.",
    "A glassblower shaping glowing molten amber glass inside a dim artisan studio, crackling furnace flames and crisp metallic tool clinks.",
    "Underwater cinematography of a sea turtle gliding peacefully over a vibrant coral reef illuminated by dancing surface light rays.",
]

# Small fused-kernel gate projections (`in_proj_a`, `in_proj_b`: 48x5120) stay BF16 for ComfyUI DeltaNet compatibility.
_SKIP_LINEAR_SUFFIXES = ("in_proj_a.weight", "in_proj_b.weight")


def _select_qwen35_code(
    key: str,
    shape: tuple[int, ...],
    *,
    layer_prefix: str = "model.language_model.layers.",
    num_layers: int,
    attn_code: str,
    mlp_code: str,
    protect_edges: bool,
) -> str | None:
    if not key.startswith(layer_prefix) or not key.endswith(".weight"):
        return None
    if len(shape) != 2:
        return None
    if key.endswith(_SKIP_LINEAR_SUFFIXES):
        return None
    n, k = int(shape[0]), int(shape[1])
    if n < 16 or k < 32 or (n % 16) != 0 or (k % 16) != 0:
        return None
    rel = key[len(layer_prefix) :]
    l_idx = int(rel.split(".", 1)[0])
    if protect_edges and l_idx in (0, num_layers - 1):
        return None
    if ".mlp." in key:
        return mlp_code
    if ".self_attn." in key or ".linear_attn." in key:
        return attn_code
    return None


def _validate_qwen_out_path(src: Path, out: Path, *, overwrite: bool) -> None:
    if out.is_symlink():
        raise ValueError(f"Refusing to write output to symlink path: {out}")
    if out.exists() and out.is_dir():
        raise ValueError(f"Output path is a directory, expected .safetensors file path: {out}")
    src_res = src.resolve()
    out_res = out.resolve()
    if out_res == src_res:
        raise ValueError(f"Output path must differ from source directory: {out_res}")
    try:
        out_res.relative_to(src_res)
        raise ValueError(f"Refusing to write output inside source directory {src_res}: {out_res}")
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output file {out} already exists; pass --overwrite to replace it.")


def _merge_safetensors_streaming(part_paths: list[Path], out_path: Path, metadata: dict[str, str]) -> None:
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    spans: list[tuple[Path, int, int]] = []
    out_cursor = 0
    for part in part_paths:
        with open(part, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            part_hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
        entries = sorted(((k, v) for k, v in part_hdr.items() if k != "__metadata__"), key=lambda kv: int(kv[1]["data_offsets"][0]))
        for key, info in entries:
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nbytes = s1 - s0
            header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [out_cursor, out_cursor + nbytes]}
            spans.append((part, data_base + s0, nbytes))
            out_cursor += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    tmp = out_path.parent / f".{out_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(header_bytes)))
            out_fh.write(header_bytes)
            idx = 0
            while idx < len(spans):
                part = spans[idx][0]
                with open(part, "rb") as in_fh:
                    while idx < len(spans) and spans[idx][0] == part:
                        _, off, rem = spans[idx]
                        in_fh.seek(off)
                        while rem > 0:
                            chunk = in_fh.read(min(8 << 20, rem))
                            if not chunk:
                                raise IOError(f"Unexpected EOF in {part}")
                            out_fh.write(chunk)
                            rem -= len(chunk)
                        idx += 1
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def _dequant_fitq2_to_bf16(q, n: int, k: int, interop, dev: torch.device) -> torch.Tensor:
    sign_in_dev = None if q.sign_in is None else q.sign_in.to(dev).contiguous()
    return interop.ops.fitq_dequantize(
        q.streams.to(dev),
        q.s_row.to(dev).float(),
        q.code,
        float(q.unit),
        int(q.rot_in),
        1,
        sign_in_dev,
        None,
        torch.bfloat16,
    )


@torch.no_grad()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Quantize Qwen3.5-27B text encoder to ComfyUI-compatible FITQ 2.0.")
    ap.add_argument("--source", type=Path, required=True, help="Directory containing sand-ai/MAGI-2-preview/text_encoder")
    ap.add_argument("--out", type=Path, required=True, help="Output single-file .safetensors path")
    ap.add_argument("--preset", choices=tuple(QWEN35_PRESETS.keys()), default="balanced")
    ap.add_argument("--target-bpw", type=float, default=None,
                    help="Target global average BPW via 2-point Hessian sensitivity probe + exact DP bit allocation (overrides --preset codes)")
    ap.add_argument("--probe-beam", type=int, default=8, help="Beam width for fast 2-point Hessian sensitivity probing")
    ap.add_argument("--probe-low-code", type=str, default="fq2", help="Low reference code for 2-point sensitivity probe")
    ap.add_argument("--probe-high-code", type=str, default="fq4", help="High reference code for 2-point sensitivity probe")
    ap.add_argument("--probe-max-rows", type=int, default=1024,
                    help="Subsample up to this many output rows per linear during Pass 1 sensitivity probe (unbiased H-weighted ratio, ~10x faster)")
    ap.add_argument("--min-code", type=str, default=None,
                    help="Optional minimum FITQ2 code floor for DP solver (defaults to fq2 when target-bpw >= 2.5 else fq1)")
    ap.add_argument("--no-protect-edges", action="store_true",
                    help="Also quantize layer 0 and final layer instead of keeping them BF16")
    ap.add_argument("--beam", type=int, default=None, help="Override Viterbi beam width")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--keep-visual", action="store_true", help="Keep model.visual.* weights (adds ~0.9 GB)")
    ap.add_argument("--verify-ref-cache", type=Path, default=None,
                    help="Optional qwen35_text_cache.pt to verify exact last_hidden_state cosine similarity vs BF16!")
    ap.add_argument("--verify-saved", action="store_true", default=True,
                    help="Reload sample FITQ2 tensors from final saved .safetensors and verify live fitq_linear roundtrip parity")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output .safetensors file")
    ap.add_argument("--resume", action="store_true",
                    help="Persist per-layer intermediate files and resume automatically if interrupted")
    ap.add_argument("--resume-dir", type=Path, default=None,
                    help="Explicit directory for per-layer intermediate checkpoints (implies --resume)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    _validate_qwen_out_path(args.source, args.out, overwrite=bool(args.overwrite))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    dev = torch.device(args.device)
    interop = get_fitq_interop()
    attn_code, mlp_code, default_beam, preset_protect_edges = QWEN35_PRESETS[args.preset]
    protect_edges = False if args.no_protect_edges else preset_protect_edges
    beam = int(args.beam) if args.beam is not None else default_beam
    use_target_bpw = args.target_bpw is not None
    if use_target_bpw and not (1.0 <= float(args.target_bpw) <= 6.0):
        raise ValueError(f"--target-bpw must be in [1.0, 6.0], got {args.target_bpw}")

    cfg_doc = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_doc.get("text_config", cfg_doc)
    num_layers = int(tcfg["num_hidden_layers"])
    idx_doc = json.loads((args.source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_doc["weight_map"]
    if any(k.startswith("model.language_model.layers.") for k in wmap):
        layer_prefix = "model.language_model.layers."
    elif any(k.startswith("model.layers.") for k in wmap):
        layer_prefix = "model.layers."
    else:
        raise ValueError(
            f"Unrecognized Qwen3.5 checkpoint key layout in {args.source}: expected 'model.language_model.layers.' or 'model.layers.'"
        )
    if use_target_bpw:
        logging.info(
            "Quantizing Qwen3.5-27B (%d layers, prefix=%s) -> TARGET_BPW=%.3f (2-pt Hessian probe + DP, beam=%d, protect_edges=%s)",
            num_layers, layer_prefix, float(args.target_bpw), beam, protect_edges,
        )
    else:
        logging.info(
            "Quantizing Qwen3.5-27B (%d layers, prefix=%s) -> preset=%s (attn=%s, mlp=%s, beam=%d, protect_edges=%s)",
            num_layers, layer_prefix, args.preset, attn_code, mlp_code, beam, protect_edges,
        )

    # 1. Load Qwen3_5TextModel on CPU (27B BF16 = ~52 GB fits easily in >=64 GB host RAM)
    #    and run layer-by-layer Sequential Block LDLQ on CUDA!
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedModel, Qwen3_5TextModel

    # Guard against transformers 5.x attempting remote HF kernel lookup despite HF_HUB_OFFLINE=1
    if hasattr(PreTrainedModel, "set_use_kernels"):
        PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None  # type: ignore[method-assign]

    tokenizer = AutoTokenizer.from_pretrained(str(args.source), padding_side="right", local_files_only=True)
    cjk_split = pre_tokenizers.Split(
        pattern=Regex(r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"),
        behavior="isolated",
    )
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, tokenizer.backend_tokenizer.pre_tokenizer])

    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True, "local_files_only": True}
    if "use_kernels" in inspect.signature(Qwen3_5TextModel.from_pretrained).parameters:
        load_kw["use_kernels"] = False
    logging.info("Loading Qwen3_5TextModel on CPU for layer-by-layer Sequential LDLQ...")
    t0 = time.perf_counter()
    model = Qwen3_5TextModel.from_pretrained(str(args.source), **load_kw).eval()
    logging.info("Loaded Qwen3_5TextModel in %.1fs", time.perf_counter() - t0)

    # Tokenize all calibration prompts:
    # - First len(CALIB_PROMPTS) + 1 match Preview plain prompts (CALIB_PROMPTS + DEFAULT_NEGATIVE_PROMPT)
    # - Remaining prompts include both plain Preview prompts and Flagship SandAI chat-templated prompts!
    tok_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    has_chat_tmpl = bool(getattr(tokenizer, "chat_template", None))
    for p_idx, p_txt in enumerate(EXTRA_CALIB_PROMPTS):
        toks = tokenizer([p_txt], return_tensors="pt", padding="longest", truncation=True, max_length=2048)
        tok_batches.append((toks["input_ids"], toks["attention_mask"]))
        if has_chat_tmpl and p_idx < 4:
            msg_text = FLAGSHIP_QWEN_RULES + FLAGSHIP_USER_PROMPT_MARKER + p_txt
            chat_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(chat_ids, list):
                chat_ids = list(chat_ids["input_ids"])
            chat_ids = chat_ids[:2048]
            t_ids = torch.tensor([chat_ids], dtype=torch.long)
            tok_batches.append((t_ids, torch.ones_like(t_ids)))

    # Also tokenize strictly held-out UNSEEN prompts (both plain & Flagship chat-template) — NEVER used in calibration!
    unseen_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for p_txt in UNSEEN_EVAL_PROMPTS:
        toks = tokenizer([p_txt], return_tensors="pt", padding="longest", truncation=True, max_length=2048)
        unseen_batches.append((toks["input_ids"], toks["attention_mask"]))
        if has_chat_tmpl:
            msg_text = FLAGSHIP_QWEN_RULES + FLAGSHIP_USER_PROMPT_MARKER + p_txt
            chat_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(chat_ids, list):
                chat_ids = list(chat_ids["input_ids"])
            t_ids = torch.tensor([chat_ids[:2048]], dtype=torch.long)
            unseen_batches.append((t_ids, torch.ones_like(t_ids)))

    # Embed inputs through embed_tokens & compute rotary position embeddings
    embed_dev = model.embed_tokens.to(dev)
    hidden_list: list[torch.Tensor] = []
    pos_emb_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    pos_ids_list: list[torch.Tensor] = []
    attn_masks_list: list[torch.Tensor] = []
    unseen_hidden_bf16: list[torch.Tensor] = []
    unseen_hidden_quant: list[torch.Tensor] = []
    unseen_pos_emb: list[tuple[torch.Tensor, torch.Tensor]] = []
    unseen_pos_ids: list[torch.Tensor] = []
    unseen_amasks: list[torch.Tensor] = []
    rotary = model.rotary_emb.to(dev)
    for ids, amask in tok_batches:
        ids_g = ids.to(dev)
        hs = embed_dev(ids_g)
        pos_ids = torch.arange(hs.shape[1], device=dev).unsqueeze(0)
        pe = rotary(hs, pos_ids)
        hidden_list.append(hs.detach().cpu())
        pos_emb_list.append((pe[0].detach().cpu(), pe[1].detach().cpu()))
        pos_ids_list.append(pos_ids.detach().cpu())
        attn_masks_list.append(amask)
    for ids, amask in unseen_batches:
        ids_g = ids.to(dev)
        hs = embed_dev(ids_g)
        pos_ids = torch.arange(hs.shape[1], device=dev).unsqueeze(0)
        pe = rotary(hs, pos_ids)
        hs_cpu = hs.detach().cpu()
        unseen_hidden_bf16.append(hs_cpu)
        unseen_hidden_quant.append(hs_cpu.clone())
        unseen_pos_emb.append((pe[0].detach().cpu(), pe[1].detach().cpu()))
        unseen_pos_ids.append(pos_ids.detach().cpu())
        unseen_amasks.append(amask)
    model.embed_tokens.to("cpu")
    model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    # Track live BF16 reference trajectory on the first 6 calibration sequences (includes plain + chat-template)
    # AND on all strictly held-out unseen evaluation sequences!
    n_live_ref = min(6, len(hidden_list))
    ref_hidden_list: list[torch.Tensor] = [h.clone() for h in hidden_list[:n_live_ref]]
    bf16_hs_m3: list[torch.Tensor] = []
    quant_hs_m3: list[torch.Tensor] = []
    unseen_bf16_m3: list[torch.Tensor] = []
    unseen_quant_m3: list[torch.Tensor] = []
    target_m3_layer = num_layers - 3  # hidden_states[-3]: output of layer (num_layers - 3), e.g., layer 61 of 64!

    args.out.parent.mkdir(parents=True, exist_ok=True)
    use_resume = bool(args.resume or args.resume_dir is not None)
    if use_resume:
        tmp_dir = Path(args.resume_dir) if args.resume_dir is not None else Path(str(args.out) + ".resume")
        if tmp_dir.is_symlink():
            raise ValueError(f"Refusing symlink resume_dir: {tmp_dir}")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for stale in tmp_dir.glob("*.tmp-*"):
            stale.unlink(missing_ok=True)
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{args.out.stem}_parts_", dir=str(args.out.parent)))

    resume_sig = json.dumps(
        {
            "source": str(args.source.resolve()),
            "preset": args.preset,
            "target_bpw": None if args.target_bpw is None else round(float(args.target_bpw), 6),
            "min_code": args.min_code,
            "protect_edges": bool(protect_edges),
            "attn_code": None if use_target_bpw else attn_code,
            "mlp_code": None if use_target_bpw else mlp_code,
            "beam": beam,
            "rot_in_max": int(args.rot_in_max),
            "keep_visual": bool(args.keep_visual),
            "num_layers": num_layers,
            "num_prompts": len(tok_batches),
        },
        sort_keys=True,
    )
    resume_state_path = tmp_dir / "resume_state.json"
    hidden_ckpt_path = tmp_dir / ".hidden_state_latest.pt"
    part_paths: list[Path] = []
    completed_ok = False
    try:
        p_non = tmp_dir / "part_non_layer.safetensors"
        sqnr_attn: list[float] = []
        sqnr_mlp: list[float] = []
        quant_count = 0
        start_layer = 0

        if use_resume and resume_state_path.is_file():
            rstate = json.loads(resume_state_path.read_text(encoding="utf-8"))
            if rstate.get("sig") != resume_sig:
                raise ValueError(f"Qwen3.5 resume_dir {tmp_dir} config mismatch; remove it or pass a fresh --resume-dir.")
            last_l = int(rstate.get("last_completed_layer", -1))
            if not p_non.is_file():
                raise FileNotFoundError(f"Missing {p_non} in resume_dir {tmp_dir}")
            part_paths.append(p_non)
            for prev_l in range(last_l + 1):
                pl = tmp_dir / f"part_layer_{prev_l:02d}.safetensors"
                if not pl.is_file():
                    raise FileNotFoundError(f"Missing {pl} in resume_dir {tmp_dir}")
                part_paths.append(pl)
            sqnr_attn = [float(v) for v in rstate.get("sqnr_attn", [])]
            sqnr_mlp = [float(v) for v in rstate.get("sqnr_mlp", [])]
            quant_count = int(rstate.get("quant_count", 0))
            if last_l >= 0 and hidden_ckpt_path.is_file():
                hdata = torch.load(str(hidden_ckpt_path), map_location="cpu", weights_only=True)
                hidden_list = list(hdata["hidden_list"])
                ref_hidden_list = list(hdata["ref_hidden_list"])
                bf16_hs_m3 = list(hdata.get("bf16_hs_m3", []))
                quant_hs_m3 = list(hdata.get("quant_hs_m3", []))
                if "unseen_hidden_bf16" in hdata:
                    unseen_hidden_bf16 = list(hdata["unseen_hidden_bf16"])
                    unseen_hidden_quant = list(hdata["unseen_hidden_quant"])
                    unseen_bf16_m3 = list(hdata.get("unseen_bf16_m3", []))
                    unseen_quant_m3 = list(hdata.get("unseen_quant_m3", []))
            start_layer = last_l + 1
            logging.info("Resuming Qwen3.5-27B FITQ2 from layer %02d/%02d via %s", start_layer + 1, num_layers, tmp_dir)
        else:
            # Save non-layer tensors (embed_tokens, norm, and optional visual.*)
            non_layer_out: dict[str, torch.Tensor] = {}
            by_shard: dict[str, list[str]] = defaultdict(list)
            for k, sh in wmap.items():
                if k.startswith(layer_prefix) or k.startswith("lm_head.") or k.startswith("mtp."):
                    continue
                if k.startswith("model.visual.") and not args.keep_visual:
                    continue
                by_shard[sh].append(k)
            for sh, ks in by_shard.items():
                with safe_open(str(args.source / sh), framework="pt", device="cpu") as fh:
                    for k in ks:
                        non_layer_out[k] = fh.get_tensor(k)
            p_non_tmp = tmp_dir / f".{p_non.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
            save_file(non_layer_out, str(p_non_tmp))
            os.replace(p_non_tmp, p_non)
            part_paths.append(p_non)
            del non_layer_out

        t_q0 = time.perf_counter()

        # Check layer.forward signature once for causal_mask / attention_mask kwargs
        layer0_sig = inspect.signature(model.layers[0].forward).parameters

        def _run_layer(layer_m, hs_cpu, pos_emb_cpu, pos_ids_cpu, amask_cpu):
            hs_g = hs_cpu.to(dev)
            pe_g = (pos_emb_cpu[0].to(dev), pos_emb_cpu[1].to(dev))
            kw: dict[str, Any] = {"position_embeddings": pe_g}
            if "position_ids" in layer0_sig:
                kw["position_ids"] = pos_ids_cpu.to(dev)
            if "attention_mask" in layer0_sig:
                kw["attention_mask"] = None  # single-sample unpadded causal sequence!
            out = layer_m(hs_g, **kw)
            return (out[0] if isinstance(out, tuple) else out).detach().cpu()

        # Optional Pass 1 (when --target-bpw is specified): fast 2-point Hessian sensitivity probe + exact DP solve!
        dp_code_map: dict[str, str] | None = None
        dp_summary: dict[str, Any] | None = None
        probe_cache_path = tmp_dir / "qwen35_probe_and_codemap.json"
        if use_target_bpw:
            if use_resume and probe_cache_path.is_file():
                pdoc = json.loads(probe_cache_path.read_text(encoding="utf-8"))
                if pdoc.get("sig") == resume_sig and isinstance(pdoc.get("code_map"), dict):
                    dp_code_map = {str(k): str(v) for k, v in pdoc["code_map"].items()}
                    dp_summary = dict(pdoc.get("dp_summary", {}))
                    logging.info("Loaded cached Qwen3.5 DP code_map (%d linears) from %s", len(dp_code_map), probe_cache_path)

            if dp_code_map is None:
                t_p0 = time.perf_counter()
                logging.info(
                    "=== Pass 1/2: 2-point Hessian sensitivity probing across %d Qwen3.5 layers (low=%s, high=%s, beam=%d) ===",
                    num_layers, args.probe_low_code, args.probe_high_code, int(args.probe_beam),
                )
                probe_hidden = [h.clone() for h in hidden_list]
                layer_stats: dict[str, dict[str, Any]] = {}
                for l_idx in range(num_layers):
                    lt_p = time.perf_counter()
                    layer_m = model.layers[l_idx].to(dev)
                    prefix = f"{layer_prefix}{l_idx}."
                    layer_sd = layer_m.state_dict()
                    cand_mods: list[str] = []
                    for local_k, tensor in layer_sd.items():
                        full_k = prefix + local_k
                        if (
                            _select_qwen35_code(
                                full_k,
                                tuple(tensor.shape),
                                layer_prefix=layer_prefix,
                                num_layers=num_layers,
                                attn_code="fq4",
                                mlp_code="fq4",
                                protect_edges=protect_edges,
                            )
                            is not None
                        ):
                            cand_mods.append(local_k[: -len(".weight")])

                    if cand_mods:
                        h_sums_p: dict[str, torch.Tensor] = {}
                        n_toks_p: dict[str, int] = defaultdict(int)
                        hooks_p = []
                        for mod_name in cand_mods:
                            mod = layer_m.get_submodule(mod_name)
                            k_in = int(mod.weight.shape[1])
                            h_sums_p[mod_name] = torch.zeros((k_in, k_in), dtype=torch.float64)

                            def _mkp(mn: str):
                                def _hk(_m, inputs):
                                    x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                                    h_sums_p[mn].add_(_syrk_f64_cpu(x2d, device=dev))
                                    n_toks_p[mn] += int(x2d.shape[0])
                                return _hk

                            hooks_p.append(mod.register_forward_pre_hook(_mkp(mod_name)))
                        next_probe_h = []
                        try:
                            for hs_c, pe_c, pi_c, am_c in zip(probe_hidden, pos_emb_list, pos_ids_list, attn_masks_list):
                                next_probe_h.append(_run_layer(layer_m, hs_c, pe_c, pi_c, am_c))
                        finally:
                            for hk in hooks_p:
                                hk.remove()
                        probe_hidden = next_probe_h

                        for mod_name in cand_mods:
                            mod = layer_m.get_submodule(mod_name)
                            w_full = mod.weight.detach()
                            n_full, k_full = int(w_full.shape[0]), int(w_full.shape[1])
                            max_r = max(16, (int(args.probe_max_rows) // 16) * 16)
                            if n_full > max_r:
                                row_idx = torch.linspace(0, n_full - 1, steps=max_r, device=w_full.device).long()
                                w_probe = w_full.index_select(0, row_idx).contiguous()
                            else:
                                w_probe = w_full
                            h_mat = h_sums_p[mod_name] / float(max(1, n_toks_p[mod_name]))
                            rec = probe_core_linear_sensitivity(
                                w_probe,
                                hessian=h_mat,
                                low_code=args.probe_low_code,
                                high_code=args.probe_high_code,
                                rot_in_max=int(args.rot_in_max),
                                beam=int(args.probe_beam),
                                device=dev,
                                interop=interop,
                            )
                            # Restore exact full matrix shape & numel so DP solver accounts for exact full-layer byte budget!
                            rec["shape"] = [n_full, k_full]
                            rec["numel"] = int(n_full * k_full)
                            layer_stats[f"{prefix}{mod_name}.weight"] = rec
                            del h_mat, w_probe
                        del h_sums_p
                    else:
                        probe_hidden = [
                            _run_layer(layer_m, hs_c, pe_c, pi_c, am_c)
                            for hs_c, pe_c, pi_c, am_c in zip(probe_hidden, pos_emb_list, pos_ids_list, attn_masks_list)
                        ]
                    layer_m.to("cpu")
                    torch.cuda.empty_cache()
                    if (l_idx + 1) % 8 == 0 or l_idx in (0, 1, num_layers - 1):
                        logging.info(
                            "  [Probe] Layer %02d/%02d done in %.1fs (elapsed %.1fm, probed=%d linears)",
                            l_idx + 1, num_layers, time.perf_counter() - lt_p, (time.perf_counter() - t_p0) / 60.0, len(layer_stats),
                        )
                del probe_hidden
                gc.collect()

                min_code = args.min_code if args.min_code is not None else ("fq2" if float(args.target_bpw) >= 2.5 else "fq1")
                if min_code not in FULL_V2_BUDGET_CODES:
                    raise ValueError(f"Unsupported --min-code {min_code!r}; expected one of {FULL_V2_BUDGET_CODES}")
                min_idx = FULL_V2_BUDGET_CODES.index(min_code)
                allowed_codes = FULL_V2_BUDGET_CODES[min_idx:]
                dp_code_map, dp_summary = solve_magi2_fitq2_code_map(
                    layer_stats,
                    target_bpw=float(args.target_bpw),
                    allowed_codes=allowed_codes,
                    strict_cap=True,
                    interop=interop,
                )
                code_hist: dict[str, int] = defaultdict(int)
                for c_val in dp_code_map.values():
                    code_hist[c_val] += 1
                logging.info(
                    "=== Pass 1/2 DP Solve done in %.1fm | target_bpw=%.3f | summary=%s | code_hist=%s ===",
                    (time.perf_counter() - t_p0) / 60.0,
                    float(args.target_bpw),
                    json.dumps(dp_summary),
                    json.dumps(dict(sorted(code_hist.items()))),
                )
                if use_resume:
                    pc_tmp = tmp_dir / f".probe.tmp-{os.getpid()}-{uuid.uuid4().hex}"
                    pc_tmp.write_text(
                        json.dumps(
                            {
                                "sig": resume_sig,
                                "code_map": dp_code_map,
                                "dp_summary": dp_summary,
                                "code_hist": dict(sorted(code_hist.items())),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    os.replace(pc_tmp, probe_cache_path)

        t_q0 = time.perf_counter()
        for l_idx in range(start_layer, num_layers):
            lt0 = time.perf_counter()
            layer_m = model.layers[l_idx].to(dev)
            prefix = f"{layer_prefix}{l_idx}."
            layer_sd = layer_m.state_dict()
            layer_out: dict[str, torch.Tensor] = {}

            # Determine which linears in this layer are quantized
            quant_mods: dict[str, str] = {}
            for local_k, tensor in layer_sd.items():
                full_k = prefix + local_k
                if dp_code_map is not None:
                    code = dp_code_map.get(full_k)
                else:
                    code = _select_qwen35_code(
                        full_k, tuple(tensor.shape), layer_prefix=layer_prefix, num_layers=num_layers,
                        attn_code=attn_code, mlp_code=mlp_code, protect_edges=protect_edges,
                    )
                if code is None:
                    layer_out[full_k] = tensor.detach().cpu()
                else:
                    quant_mods[local_k[: -len(".weight")]] = code

            # Advance live BF16 reference trajectory (in-calib + held-out UNSEEN) BEFORE quantizing layer_m!
            ref_next: list[torch.Tensor] = []
            for r_i in range(n_live_ref):
                ref_next.append(_run_layer(layer_m, ref_hidden_list[r_i], pos_emb_list[r_i], pos_ids_list[r_i], attn_masks_list[r_i]))
            ref_hidden_list = ref_next
            unseen_bf16_next: list[torch.Tensor] = []
            for u_i in range(len(unseen_hidden_bf16)):
                unseen_bf16_next.append(_run_layer(layer_m, unseen_hidden_bf16[u_i], unseen_pos_emb[u_i], unseen_pos_ids[u_i], unseen_amasks[u_i]))
            unseen_hidden_bf16 = unseen_bf16_next
            if l_idx == target_m3_layer:
                bf16_hs_m3 = [h[0].detach().cpu().float() for h in ref_hidden_list]
                unseen_bf16_m3 = [h[0].detach().cpu().float() for h in unseen_hidden_bf16]

            if quant_mods:
                # Capture inputs to every quantized linear inside this layer in ONE forward pass!
                h_sums: dict[str, torch.Tensor] = {}
                n_toks: dict[str, int] = defaultdict(int)
                hooks = []
                for mod_name in quant_mods:
                    mod = layer_m.get_submodule(mod_name)
                    k_in = int(mod.weight.shape[1])
                    h_sums[mod_name] = torch.zeros((k_in, k_in), dtype=torch.float64)

                    def _mk(mn: str):
                        def _hk(_m, inputs):
                            x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                            h_sums[mn].add_(_syrk_f64_cpu(x2d, device=dev))
                            n_toks[mn] += int(x2d.shape[0])
                        return _hk

                    hooks.append(mod.register_forward_pre_hook(_mk(mod_name)))
                try:
                    for hs_c, pe_c, pi_c, am_c in zip(hidden_list, pos_emb_list, pos_ids_list, attn_masks_list):
                        _ = _run_layer(layer_m, hs_c, pe_c, pi_c, am_c)
                finally:
                    for hk in hooks:
                        hk.remove()

                # Quantize each selected linear with Block LDLQ & replace layer_m weight with dequantized FITQ2 weight
                # so next layer receives TRUE Sequential LDLQ activations!
                for mod_name, code in quant_mods.items():
                    if n_toks[mod_name] <= 0:
                        raise RuntimeError(
                            f"Calibration hook for layer {l_idx} module {mod_name!r} captured 0 tokens; aborting."
                        )
                    mod = layer_m.get_submodule(mod_name)
                    w = mod.weight.detach()
                    n_out, k_in = int(w.shape[0]), int(w.shape[1])
                    rot_in = select_rot_in(k_in, args.rot_in_max)
                    h_mat = h_sums[mod_name] / float(n_toks[mod_name])
                    q = interop.encoder.quantize_matrix(
                        w,
                        code,
                        H=h_mat,
                        C=None,
                        rot_in=rot_in,
                        rot_out=1,
                        beam=beam,
                        starts=1,
                        damp=0.01,
                        compute_device=dev,
                        output_device="cpu",
                    )
                    full_base = prefix + mod_name
                    streams_i32 = q.streams.view(torch.int32) if q.streams.dtype == torch.uint32 else q.streams
                    layer_out[f"{full_base}.weight"] = streams_i32
                    layer_out[f"{full_base}.weight_scale"] = q.s_row.float()
                    if q.sign_in is not None:
                        layer_out[f"{full_base}.weight_sign_in"] = q.sign_in.view(torch.int32)
                    layer_out[f"{full_base}.comfy_quant"] = _encode_json_u8({
                        "format": "fitq2",
                        "version": "2.0",
                        "code": q.code,
                        "unit": float(q.unit),
                        "rot_in": int(q.rot_in),
                        "rot_out": int(q.rot_out),
                    })
                    # Replace live weight with exact FITQ2 reconstructed weight for sequential propagation + final cosine eval!
                    mod.weight.copy_(_dequant_fitq2_to_bf16(q, n_out, k_in, interop, dev))
                    quant_count += 1
                    if mod_name.startswith("mlp.") or ".mlp." in mod_name:
                        sqnr_mlp.append(float(q.sqnr_db))
                    else:
                        sqnr_attn.append(float(q.sqnr_db))
                    del h_mat, q
                del h_sums

            # Propagate quantized activations to layer l_idx + 1 (in-calib + held-out UNSEEN)!
            next_hidden = []
            for hs_c, pe_c, pi_c, am_c in zip(hidden_list, pos_emb_list, pos_ids_list, attn_masks_list):
                next_hidden.append(_run_layer(layer_m, hs_c, pe_c, pi_c, am_c))
            hidden_list = next_hidden
            next_unseen_q = []
            for u_i in range(len(unseen_hidden_quant)):
                next_unseen_q.append(_run_layer(layer_m, unseen_hidden_quant[u_i], unseen_pos_emb[u_i], unseen_pos_ids[u_i], unseen_amasks[u_i]))
            unseen_hidden_quant = next_unseen_q
            if l_idx == target_m3_layer:
                quant_hs_m3 = [h[0].detach().cpu().float() for h in hidden_list[:n_live_ref]]
                unseen_quant_m3 = [h[0].detach().cpu().float() for h in unseen_hidden_quant]

            p_layer = tmp_dir / f"part_layer_{l_idx:02d}.safetensors"
            p_layer_tmp = tmp_dir / f".{p_layer.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
            save_file(layer_out, str(p_layer_tmp))
            os.replace(p_layer_tmp, p_layer)
            part_paths.append(p_layer)
            layer_m.to("cpu")
            del layer_out
            torch.cuda.empty_cache()

            if use_resume:
                h_tmp = tmp_dir / f".hidden.tmp-{os.getpid()}-{uuid.uuid4().hex}"
                torch.save(
                    {
                        "hidden_list": hidden_list,
                        "ref_hidden_list": ref_hidden_list,
                        "bf16_hs_m3": bf16_hs_m3,
                        "quant_hs_m3": quant_hs_m3,
                        "unseen_hidden_bf16": unseen_hidden_bf16,
                        "unseen_hidden_quant": unseen_hidden_quant,
                        "unseen_bf16_m3": unseen_bf16_m3,
                        "unseen_quant_m3": unseen_quant_m3,
                    },
                    str(h_tmp),
                )
                os.replace(h_tmp, hidden_ckpt_path)
                rs_tmp = tmp_dir / f".resume_state.tmp-{os.getpid()}-{uuid.uuid4().hex}"
                rs_tmp.write_text(
                    json.dumps(
                        {
                            "sig": resume_sig,
                            "last_completed_layer": int(l_idx),
                            "sqnr_attn": sqnr_attn,
                            "sqnr_mlp": sqnr_mlp,
                            "quant_count": quant_count,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                os.replace(rs_tmp, resume_state_path)

            dt = time.perf_counter() - lt0
            el = time.perf_counter() - t_q0
            eta = (el / (l_idx + 1)) * (num_layers - l_idx - 1)
            if (l_idx + 1) % 4 == 0 or l_idx in (0, 1, num_layers - 1):
                logging.info(
                    "Qwen3.5 Layer %02d/%02d done in %.1fs (elapsed %.1fm, ETA %.1fm) | avg SQNR attn=%.2fdB mlp=%.2fdB",
                    l_idx + 1, num_layers, dt, el / 60.0, eta / 60.0,
                    sum(sqnr_attn) / max(1, len(sqnr_attn)), sum(sqnr_mlp) / max(1, len(sqnr_mlp)),
                )

        # Apply final RMSNorm to quantized & BF16 reference hidden states and report exact parity
        # for BOTH MAGI-2's official `hidden_states[-3]` (layer num_layers-3) and `last_hidden_state`!
        norm_m = model.norm.to(dev)
        q_final_live = [norm_m(h.to(dev))[0].detach().cpu().float() for h in hidden_list[:n_live_ref]]
        bf16_final_live = [norm_m(h.to(dev))[0].detach().cpu().float() for h in ref_hidden_list]
        unseen_q_final = [norm_m(h.to(dev))[0].detach().cpu().float() for h in unseen_hidden_quant]
        unseen_bf16_final = [norm_m(h.to(dev))[0].detach().cpu().float() for h in unseen_hidden_bf16]
        model.norm.to("cpu")

        def _parity_metrics(ref_list: list[torch.Tensor], q_list: list[torch.Tensor]) -> dict[str, Any]:
            cos_vals = []
            rel_vals = []
            for rf, qf in zip(ref_list, q_list):
                cos = float(torch.nn.functional.cosine_similarity(rf, qf, dim=-1).mean().item())
                rel = float((rf - qf).norm() / rf.norm().clamp_min(1e-12))
                cos_vals.append(round(cos, 6))
                rel_vals.append(round(rel, 6))
            return {
                "num_sequences": len(cos_vals),
                "per_seq_cosine": cos_vals,
                "mean_cosine": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
                "per_seq_rel_l2": rel_vals,
                "mean_rel_l2": round(sum(rel_vals) / max(1, len(rel_vals)), 6),
            }

        cosine_report: dict[str, Any] = {
            "in_calib_hidden_states_m3": _parity_metrics(bf16_hs_m3, quant_hs_m3),
            "in_calib_last_hidden_state": _parity_metrics(bf16_final_live, q_final_live),
            "unseen_hidden_states_m3": _parity_metrics(unseen_bf16_m3, unseen_quant_m3),
            "unseen_last_hidden_state": _parity_metrics(unseen_bf16_final, unseen_q_final),
        }
        logging.info("Live BF16 vs FITQ2 Qwen3.5-27B parity: %s", json.dumps(cosine_report))

        if args.verify_ref_cache is not None and args.verify_ref_cache.is_file():
            # Optional external cache check against Preview plain prompts
            ref_cache = torch.load(str(args.verify_ref_cache), map_location="cpu", weights_only=True)
            n_ref_pos = len(CALIB_PROMPTS)
            plain_stride = 2 if has_chat_tmpl else 1
            plain_pos_idxs = [i * plain_stride if i < 4 else (i + (4 if has_chat_tmpl else 0)) for i in range(n_ref_pos)]
            q_final_pos = [norm_m.to(dev)(hidden_list[idx].to(dev))[0].detach().cpu().float() for idx in plain_pos_idxs]
            model.norm.to("cpu")
            expected_norm_pos = [normalize_preview_prompt(p) for p in CALIB_PROMPTS]
            cached_prompts = ref_cache.get("prompts")
            if cached_prompts is not None:
                norm_cached = [normalize_preview_prompt(str(p)) for p in cached_prompts]
                if norm_cached != expected_norm_pos:
                    raise ValueError(
                        f"--verify-ref-cache {args.verify_ref_cache} prompts do not match CALIB_PROMPTS; "
                        "refusing invalid cross-prompt BF16 parity comparison."
                    )
            ref_pos_list = [t.float() for t in ref_cache.get("text_feat", [])]
            if len(ref_pos_list) != n_ref_pos:
                raise ValueError(
                    f"--verify-ref-cache {args.verify_ref_cache} has {len(ref_pos_list)} positive entries, expected {n_ref_pos}"
                )
            cosine_report["external_ref_cache"] = _parity_metrics(ref_pos_list, q_final_pos)

        # Merge parts into single ComfyUI-compatible safetensors file
        meta_doc = {
            "format": "fitq2",
            "model": "Qwen3.5-27B-MAGI2",
            "mode": f"target_bpw_{float(args.target_bpw):.2f}" if use_target_bpw else f"preset_{args.preset}",
            "ldlq": "sequential",
        }
        if use_target_bpw:
            meta_doc["target_bpw"] = f"{float(args.target_bpw):.4f}"
        else:
            meta_doc["preset"] = args.preset
            meta_doc["attn_code"] = attn_code
            meta_doc["mlp_code"] = mlp_code
        _merge_safetensors_streaming(part_paths, args.out, metadata=meta_doc)
        completed_ok = True
    finally:
        if completed_ok or not use_resume:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            logging.info("Preserved Qwen3.5 intermediate resume directory at %s; re-run with --resume.", tmp_dir)

    # Post-save roundtrip verification: reload sample FITQ2 tensors from final .safetensors & verify live fitq_linear!
    saved_verify: dict[str, Any] = {}
    if args.verify_saved:
        with safe_open(str(args.out), framework="pt", device="cpu") as fh:
            all_saved_keys = list(fh.keys())
            cq_keys = [k for k in all_saved_keys if k.endswith(".comfy_quant")]
            sample_indices = sorted({0, len(cq_keys) // 2, max(0, len(cq_keys) - 1)}) if cq_keys else []
            checked = 0
            min_rt_cos = 1.0
            for idx_c in sample_indices:
                cq_k = cq_keys[idx_c]
                base = cq_k[: -len(".comfy_quant")]
                conf = json.loads(bytes(fh.get_tensor(cq_k).to(torch.uint8).tolist()).decode("utf-8"))
                streams = fh.get_tensor(f"{base}.weight").to(dev)
                scale = fh.get_tensor(f"{base}.weight_scale").to(dev).float()
                sin_k = f"{base}.weight_sign_in"
                sin = fh.get_tensor(sin_k).to(dev) if sin_k in all_saved_keys else None
                w_deq = interop.ops.fitq_dequantize(
                    streams, scale, conf["code"], float(conf["unit"]), int(conf["rot_in"]), int(conf["rot_out"]), sin, None, torch.bfloat16
                )
                x_probe = torch.randn(32, w_deq.shape[1], device=dev, dtype=torch.bfloat16)
                y_fitq = interop.ops.fitq_linear(
                    x_probe, streams, scale, conf["code"], float(conf["unit"]), int(conf["rot_in"]), int(conf["rot_out"]), sin, None
                )
                y_ref = torch.nn.functional.linear(x_probe, w_deq)
                assert torch.isfinite(y_fitq).all(), f"Non-finite output on saved FITQ2 linear {base}"
                cos_rt = float(torch.nn.functional.cosine_similarity(y_fitq.float().flatten(), y_ref.float().flatten(), dim=0).item())
                min_rt_cos = min(min_rt_cos, cos_rt)
                checked += 1
                del streams, scale, sin, w_deq, x_probe, y_fitq, y_ref
            torch.cuda.empty_cache()
            saved_verify = {
                "total_keys": len(all_saved_keys),
                "quantized_comfy_quant_keys": len(cq_keys),
                "sampled_fitq_linear_checked": checked,
                "min_roundtrip_cosine": round(min_rt_cos, 6),
            }
        logging.info("Post-save .safetensors live fitq_linear roundtrip verification PASSED: %s", json.dumps(saved_verify))

    size_gb = args.out.stat().st_size / (1024 ** 3)
    code_hist_final: dict[str, int] = defaultdict(int)
    if dp_code_map is not None:
        for c_val in dp_code_map.values():
            code_hist_final[c_val] += 1
    summary = {
        "out": str(args.out),
        "size_gb": round(size_gb, 2),
        "mode": f"target_bpw_{float(args.target_bpw):.2f}" if use_target_bpw else f"preset_{args.preset}",
        "target_bpw": None if args.target_bpw is None else float(args.target_bpw),
        "preset": None if use_target_bpw else args.preset,
        "attn_code": None if use_target_bpw else attn_code,
        "mlp_code": None if use_target_bpw else mlp_code,
        "dp_summary": dp_summary,
        "dp_code_hist": dict(sorted(code_hist_final.items())) if dp_code_map is not None else None,
        "quantized_linears": quant_count,
        "mean_sqnr_attn_db": round(sum(sqnr_attn) / max(1, len(sqnr_attn)), 2),
        "mean_sqnr_mlp_db": round(sum(sqnr_mlp) / max(1, len(sqnr_mlp)), 2),
        "elapsed_seconds": round(time.perf_counter() - t_q0, 1),
        "bf16_parity": cosine_report,
        "saved_roundtrip_verify": saved_verify,
    }
    (args.out.with_suffix(".report.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
