#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Solve exact FITQ 2.0 target-BPW mixed-precision code_map JSON from measured 2-point sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.loader.format import _atomic_write_text_exclusive
from magi2_fitq.quantizer.sensitivity_bpw import (
    FULL_V2_BUDGET_CODES,
    solve_magi2_fitq2_code_map,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Solve FITQ 2.0 target-BPW or byte-capped code map from MAGI-2 sensitivity JSON.",
        allow_abbrev=False,
    )
    ap.add_argument("--sensitivity", type=Path, required=True, help="Input sensitivity JSON from --save-sensitivity")
    ap.add_argument(
        "--target-bpw",
        type=float,
        default=2.25,
        help="Target nominal code-bit average BPW (excludes per-row scales & sign-bit storage overhead; ignored if --max-total-gb/gib is set)",
    )
    ap.add_argument(
        "--max-total-gb",
        type=float,
        default=None,
        help="Hard cap on modeled total checkpoint decimal GB (1e9) = exact modeled FITQ2 storage bytes + --protected-bytes + --header-overhead-mb",
    )
    ap.add_argument(
        "--max-total-gib",
        type=float,
        default=None,
        help="Hard cap on modeled total checkpoint binary GiB (2^30) = exact modeled FITQ2 storage bytes + --protected-bytes + --header-overhead-mb",
    )
    ap.add_argument("--protected-bytes", type=int, default=19_254_000_000, help="Non-quantized protected tensor bytes (default: Flagship 482B 19.254 GB)")
    ap.add_argument("--header-overhead-mb", type=float, default=32.0, help="Safetensors header + metadata safety reserve in MB (default: 32 MB)")
    ap.add_argument("--out", type=Path, required=True, help="Output code_map JSON path")
    ap.add_argument("--allowed-codes", type=str, default=None, help="Optional comma-separated FITQ 2.0 codes")
    ap.add_argument("--moe-allowed-codes", type=str, default=None, help="Optional comma-separated zero-centre FITQ 2.0 codes for MoE banks")
    ap.add_argument("--min-attn-code", type=str, default=None, help="Minimum FITQ 2.0 code for Attention linears (e.g. fq4)")
    ap.add_argument("--min-shared-code", type=str, default=None, help="Minimum FITQ 2.0 code for Shared Expert linears (e.g. fq4)")
    ap.add_argument("--min-core-code", type=str, default=None, help="Minimum FITQ 2.0 code for all Core linears (e.g. fq3)")
    ap.add_argument("--min-moe-code", type=str, default=None, help="Minimum FITQ 2.0 code for MoE expert banks (e.g. fq1p25)")
    ap.add_argument("--no-strict-cap", action="store_true", help="Allow slight overshoot if closer to target_bpw (ignored when --max-total-* is set)")
    args = ap.parse_args()

    if args.max_total_gb is not None and args.max_total_gib is not None:
        raise ValueError("Specify at most one of --max-total-gb or --max-total-gib")
    if int(args.protected_bytes) < 0:
        raise ValueError(f"--protected-bytes must be non-negative, got {args.protected_bytes}")
    if float(args.header_overhead_mb) < 0.0:
        raise ValueError(f"--header-overhead-mb must be non-negative, got {args.header_overhead_mb}")

    if args.out.is_symlink():
        raise ValueError(f"Refusing to write code_map to symlink path: {args.out}")
    if args.out.exists() and args.out.is_dir():
        raise ValueError(f"--out path is a directory, expected JSON file path: {args.out}")
    if args.sensitivity.resolve() == (args.out.parent.resolve() / args.out.name):
        raise ValueError(f"Refusing to overwrite input sensitivity file with --out: {args.out}")

    raw = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    layer_stats = raw["layer_stats"] if isinstance(raw, dict) and "layer_stats" in raw else raw
    if not isinstance(layer_stats, dict) or not layer_stats:
        raise ValueError(f"Sensitivity document {args.sensitivity} contains no quantized layer entries")
    allowed = (
        tuple(c.strip() for c in args.allowed_codes.split(",") if c.strip())
        if args.allowed_codes
        else FULL_V2_BUDGET_CODES
    )
    moe_allowed = (
        tuple(c.strip() for c in args.moe_allowed_codes.split(",") if c.strip())
        if args.moe_allowed_codes
        else None
    )
    max_total_bytes = None
    if args.max_total_gb is not None:
        if float(args.max_total_gb) <= 0.0:
            raise ValueError(f"--max-total-gb must be positive, got {args.max_total_gb}")
        max_total_bytes = int(round(args.max_total_gb * 1e9))
    elif args.max_total_gib is not None:
        if float(args.max_total_gib) <= 0.0:
            raise ValueError(f"--max-total-gib must be positive, got {args.max_total_gib}")
        max_total_bytes = int(round(args.max_total_gib * float(1 << 30)))

    header_overhead_bytes = int(round(float(args.header_overhead_mb) * 1e6))
    code_map, summary = solve_magi2_fitq2_code_map(
        layer_stats,
        target_bpw=args.target_bpw,
        max_total_bytes=max_total_bytes,
        protected_bytes=int(args.protected_bytes),
        header_overhead_bytes=header_overhead_bytes,
        allowed_codes=allowed,
        moe_allowed_codes=moe_allowed,
        min_attn_code=args.min_attn_code,
        min_shared_code=args.min_shared_code,
        min_core_code=args.min_core_code,
        min_moe_code=args.min_moe_code,
        strict_cap=not args.no_strict_cap,
    )
    if max_total_bytes is not None:
        est_bytes = int(summary["estimated_total_bytes"])
        if not summary.get("feasible", False) or est_bytes > max_total_bytes:
            raise ValueError(
                f"Refusing to write infeasible code_map: estimated_total_bytes={est_bytes:,} > max_total_bytes={max_total_bytes:,}"
            )
    if not code_map:
        raise ValueError("Solver produced an empty code_map; refusing to publish vacuous solution")
    out_doc = {
        "target_bpw": float(args.target_bpw) if max_total_bytes is None else summary.get("target_bpw_effective"),
        "max_total_bytes": max_total_bytes,
        "allowed_codes": list(allowed),
        "summary": summary,
        "code_map": code_map,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text_exclusive(args.out, json.dumps(out_doc, indent=2, sort_keys=True), overwrite=True)
    print(json.dumps({"out": str(args.out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
