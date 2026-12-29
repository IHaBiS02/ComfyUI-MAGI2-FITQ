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
from scripts.build_calib_bundle import (
    CALIB_PROMPTS,
    DEFAULT_NEGATIVE_PROMPT,
    FLAGSHIP_QWEN_RULES,
    FLAGSHIP_USER_PROMPT_MARKER,
)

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
    ap.add_argument("--beam", type=int, default=None, help="Override Viterbi beam width")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--keep-visual", action="store_true", help="Keep model.visual.* weights (adds ~0.9 GB)")
    ap.add_argument("--verify-ref-cache", type=Path, default=None,
                    help="Optional qwen35_text_cache.pt to verify exact last_hidden_state cosine similarity vs BF16!")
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
    attn_code, mlp_code, default_beam, protect_edges = QWEN35_PRESETS[args.preset]
    beam = int(args.beam) if args.beam is not None else default_beam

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
    logging.info(
        "Quantizing Qwen3.5-27B (%d layers, prefix=%s) -> preset=%s (attn=%s, mlp=%s, beam=%d, protect_edges=%s)",
        num_layers, layer_prefix, args.preset, attn_code, mlp_code, beam, protect_edges,
    )

    # 1. Load Qwen3_5TextModel on CPU (27B BF16 = ~52 GB fits easily in 247+ GB host RAM)
    #    and run layer-by-layer Sequential Block LDLQ on CUDA!
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer, Qwen3_5TextModel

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

    # Embed inputs through embed_tokens & compute rotary position embeddings
    embed_dev = model.embed_tokens.to(dev)
    hidden_list: list[torch.Tensor] = []
    pos_emb_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    pos_ids_list: list[torch.Tensor] = []
    attn_masks_list: list[torch.Tensor] = []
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
    model.embed_tokens.to("cpu")
    model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    # Track live BF16 reference trajectory on the first 6 calibration sequences (includes plain + chat-template)
    # so we measure exact BF16 vs FITQ2 parity at BOTH MAGI-2's official `hidden_states[-3]` (layer num_layers-3)
    # AND final `last_hidden_state`, with <0.5s total overhead and zero extra model load!
    n_live_ref = min(6, len(hidden_list))
    ref_hidden_list: list[torch.Tensor] = [h.clone() for h in hidden_list[:n_live_ref]]
    bf16_hs_m3: list[torch.Tensor] = []
    quant_hs_m3: list[torch.Tensor] = []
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
            "attn_code": attn_code,
            "mlp_code": mlp_code,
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
                code = _select_qwen35_code(
                    full_k, tuple(tensor.shape), layer_prefix=layer_prefix, num_layers=num_layers,
                    attn_code=attn_code, mlp_code=mlp_code, protect_edges=protect_edges,
                )
                if code is None:
                    layer_out[full_k] = tensor.detach().cpu()
                else:
                    quant_mods[local_k[: -len(".weight")]] = code

            # Advance live BF16 reference trajectory BEFORE quantizing layer_m!
            ref_next: list[torch.Tensor] = []
            for r_i in range(n_live_ref):
                ref_next.append(_run_layer(layer_m, ref_hidden_list[r_i], pos_emb_list[r_i], pos_ids_list[r_i], attn_masks_list[r_i]))
            ref_hidden_list = ref_next
            if l_idx == target_m3_layer:
                bf16_hs_m3 = [h[0].detach().cpu().float() for h in ref_hidden_list]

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

            # Propagate quantized activations to layer l_idx + 1!
            next_hidden = []
            for hs_c, pe_c, pi_c, am_c in zip(hidden_list, pos_emb_list, pos_ids_list, attn_masks_list):
                next_hidden.append(_run_layer(layer_m, hs_c, pe_c, pi_c, am_c))
            hidden_list = next_hidden
            if l_idx == target_m3_layer:
                quant_hs_m3 = [h[0].detach().cpu().float() for h in hidden_list[:n_live_ref]]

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
            "hidden_states_m3": _parity_metrics(bf16_hs_m3, quant_hs_m3),
            "last_hidden_state": _parity_metrics(bf16_final_live, q_final_live),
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
        _merge_safetensors_streaming(
            part_paths,
            args.out,
            metadata={
                "format": "fitq2",
                "model": "Qwen3.5-27B-MAGI2",
                "preset": args.preset,
                "attn_code": attn_code,
                "mlp_code": mlp_code,
                "ldlq": "sequential",
            },
        )
        completed_ok = True
    finally:
        if completed_ok or not use_resume:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            logging.info("Preserved Qwen3.5 intermediate resume directory at %s; re-run with --resume.", tmp_dir)

    size_gb = args.out.stat().st_size / (1024 ** 3)
    summary = {
        "out": str(args.out),
        "size_gb": round(size_gb, 2),
        "preset": args.preset,
        "attn_code": attn_code,
        "mlp_code": mlp_code,
        "quantized_linears": quant_count,
        "mean_sqnr_attn_db": round(sum(sqnr_attn) / max(1, len(sqnr_attn)), 2),
        "mean_sqnr_mlp_db": round(sum(sqnr_mlp) / max(1, len(sqnr_mlp)), 2),
        "elapsed_seconds": round(time.perf_counter() - t_q0, 1),
        "bf16_parity": cosine_report,
    }
    (args.out.with_suffix(".report.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
