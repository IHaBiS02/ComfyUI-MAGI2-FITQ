#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CLI for planning and streaming FITQ 2.0 quantization of MAGI-2-preview, Refiner, and MAGI-2."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import magi2_flagship_config, magi2_preview_config, magi2_refiner_config
from magi2_fitq.quantizer.quantize_magi2 import (
    QUANT_PRESETS,
    estimate_quantized_plan,
    quantize_magi2_checkpoint,
)
from magi2_fitq.quantizer.sensitivity_bpw import load_code_map_json


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Quantize Sand.ai MAGI-2 / MAGI-2-preview to layer-sharded FITQ 2.0.")
    ap.add_argument("--source", type=Path, default=None, help="Source Hugging Face checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output layer-sharded FITQ 2.0 directory")
    ap.add_argument("--variant", choices=("preview", "refiner", "flagship"), default=None,
                    help="Variant for zero-download --plan-only estimation")
    ap.add_argument("--preset", choices=tuple(QUANT_PRESETS.keys()), default="balanced")
    ap.add_argument("--expert-code", default=None, help="Override routed expert FITQ 2.0 code (e.g., fq2p5, fq3)")
    ap.add_argument("--code-map", type=Path, default=None,
                    help="Optional JSON mapping core linear / MoE bank keys to per-layer FITQ 2.0 codes (e.g., from solve_magi2_bpw.py)")
    ap.add_argument("--save-sensitivity", type=Path, default=None,
                    help="Save measured FITQ 2.0 2-point sensitivity stats JSON during quantization")
    ap.add_argument("--core-beam", type=int, default=None, help="Optional override for core linear Viterbi beam width")
    ap.add_argument("--expert-beam", type=int, default=None, help="Optional override for MoE expert Viterbi beam width")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--starts", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--calib-samples", type=Path, default=None,
                    help="Optional .pt/.safetensors Flow-Matching calibration latents bundle for Sequential GPTAQ")
    ap.add_argument("--gptaq-w2", choices=("full", "rtn"), default="rtn",
                    help="Collect post-SwiGLU7 H_w2/C_w2 per head ('full') or use RTN for W_down ('rtn', low RAM)")
    ap.add_argument("--gptaq-alpha", type=float, default=1.0, help="GPTAQ asymmetric correction strength in [0, 1]")
    ap.add_argument("--min-tokens-shrink", type=float, default=64.0,
                    help="Shrinkage denominator toward head-level H_head for sparse experts")
    ap.add_argument("--device", default=None, help="Primary compute device for GPU trellis encoding (e.g., cuda:0)")
    ap.add_argument("--devices", default=None,
                    help="Multi-GPU head-parallel devices (e.g., 'all' or 'cuda:0,cuda:1,cuda:2,cuda:3')")
    ap.add_argument("--calib-tokens", type=int, default=8192, help="Estimated calibration token count for RAM plan")
    ap.add_argument("--overwrite", action="store_true",
                    help="Explicitly allow replacing an existing MAGI2-FITQ output checkpoint directory")
    ap.add_argument("--keep-backup", action="store_true",
                    help="Keep displaced previous checkpoint backup directory after --overwrite publication")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without encoding weights")
    args = ap.parse_args()

    if args.source is None:
        variant = args.variant or "preview"
        cfg = (
            magi2_preview_config()
            if variant == "preview"
            else magi2_refiner_config()
            if variant == "refiner"
            else magi2_flagship_config()
        )
        plan = estimate_quantized_plan(
            cfg,
            args.preset,
            expert_code_override=args.expert_code,
            calib_tokens=args.calib_tokens,
            rot_in_max=args.rot_in_max,
        )
        print(json.dumps({"plan_only": True, "plan": plan}, indent=2))
        return

    if not args.dry_run and args.out is None:
        ap.error("--out is required unless --dry-run is set")

    loaded_code_map = load_code_map_json(args.code_map) if args.code_map is not None else None
    result = quantize_magi2_checkpoint(
        args.source,
        args.out or (args.source.parent / f"{args.source.name}-fitq2"),
        preset_name=args.preset,
        expert_code=args.expert_code,
        code_map=loaded_code_map,
        save_sensitivity_path=args.save_sensitivity,
        core_beam=args.core_beam,
        expert_beam=args.expert_beam,
        rot_in_max=args.rot_in_max,
        starts=args.starts,
        compute_device=args.device,
        compute_devices=args.devices,
        calib_samples_path=args.calib_samples,
        gptaq_w2=args.gptaq_w2,
        gptaq_alpha=args.gptaq_alpha,
        min_tokens_shrink=args.min_tokens_shrink,
        calib_tokens=args.calib_tokens,
        overwrite=args.overwrite,
        keep_backup=args.keep_backup,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
