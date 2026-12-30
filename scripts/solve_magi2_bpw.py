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

from magi2_fitq.quantizer.sensitivity_bpw import (
    FULL_V2_BUDGET_CODES,
    solve_magi2_fitq2_code_map,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Solve FITQ 2.0 target-BPW or byte-capped code map from MAGI-2 sensitivity JSON.")
    ap.add_argument("--sensitivity", type=Path, required=True, help="Input sensitivity JSON from --save-sensitivity")
    ap.add_argument("--target-bpw", type=float, default=2.25, help="Target FITQ 2.0 average bpw (ignored if --max-total-gb set)")
    ap.add_argument("--max-total-gb", type=float, default=None, help="Hard cap on total decimal GB (1e9) including protected tensors & header")
    ap.add_argument("--max-total-gib", type=float, default=None, help="Hard cap on total binary GiB (2^30) including protected tensors & header")
    ap.add_argument("--protected-bytes", type=int, default=19_254_000_000, help="Non-quantized protected tensor bytes (default: Flagship 482B 19.254 GB)")
    ap.add_argument("--header-overhead-mb", type=float, default=32.0, help="Safetensors header + metadata safety reserve in MB (default: 32 MB)")
    ap.add_argument("--out", type=Path, required=True, help="Output code_map JSON path")
    ap.add_argument("--allowed-codes", type=str, default=None, help="Optional comma-separated FITQ 2.0 codes")
    ap.add_argument("--moe-allowed-codes", type=str, default=None, help="Optional comma-separated zero-centre FITQ 2.0 codes for MoE banks")
    ap.add_argument("--min-attn-code", type=str, default=None, help="Minimum FITQ 2.0 code for Attention linears (e.g. fq4)")
    ap.add_argument("--min-shared-code", type=str, default=None, help="Minimum FITQ 2.0 code for Shared Expert linears (e.g. fq4)")
    ap.add_argument("--min-core-code", type=str, default=None, help="Minimum FITQ 2.0 code for all Core linears (e.g. fq3)")
    ap.add_argument("--min-moe-code", type=str, default=None, help="Minimum FITQ 2.0 code for MoE expert banks (e.g. fq1p25)")
    ap.add_argument("--no-strict-cap", action="store_true", help="Allow slight overshoot if closer to target_bpw")
    args = ap.parse_args()

    raw = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    layer_stats = raw["layer_stats"] if isinstance(raw, dict) and "layer_stats" in raw else raw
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
        max_total_bytes = int(round(args.max_total_gb * 1e9))
    elif args.max_total_gib is not None:
        max_total_bytes = int(round(args.max_total_gib * float(1 << 30)))

    code_map, summary = solve_magi2_fitq2_code_map(
        layer_stats,
        target_bpw=args.target_bpw,
        max_total_bytes=max_total_bytes,
        protected_bytes=int(args.protected_bytes),
        header_overhead_bytes=int(round(args.header_overhead_mb * 1e6)),
        allowed_codes=allowed,
        moe_allowed_codes=moe_allowed,
        min_attn_code=args.min_attn_code,
        min_shared_code=args.min_shared_code,
        min_core_code=args.min_core_code,
        min_moe_code=args.min_moe_code,
        strict_cap=not args.no_strict_cap,
    )
    out_doc = {
        "target_bpw": float(args.target_bpw) if max_total_bytes is None else summary.get("target_bpw_effective"),
        "max_total_bytes": max_total_bytes,
        "allowed_codes": list(allowed),
        "summary": summary,
        "code_map": code_map,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
