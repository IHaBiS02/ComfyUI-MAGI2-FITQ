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
    ZERO_CENTRE_V2_BUDGET_CODES,
    solve_magi2_fitq2_code_map,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Solve FITQ 2.0 target-BPW code map from MAGI-2 sensitivity JSON.")
    ap.add_argument("--sensitivity", type=Path, required=True, help="Input sensitivity JSON from --save-sensitivity")
    ap.add_argument("--target-bpw", type=float, default=2.25, help="Target FITQ 2.0 average bpw (default: 2.25)")
    ap.add_argument("--out", type=Path, required=True, help="Output code_map JSON path")
    ap.add_argument("--allowed-codes", type=str, default=None, help="Optional comma-separated FITQ 2.0 codes")
    ap.add_argument("--no-strict-cap", action="store_true", help="Allow slight overshoot if closer to target_bpw")
    args = ap.parse_args()

    raw = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    layer_stats = raw["layer_stats"] if isinstance(raw, dict) and "layer_stats" in raw else raw
    allowed = (
        tuple(c.strip() for c in args.allowed_codes.split(",") if c.strip())
        if args.allowed_codes
        else ZERO_CENTRE_V2_BUDGET_CODES
    )
    code_map, summary = solve_magi2_fitq2_code_map(
        layer_stats,
        target_bpw=args.target_bpw,
        allowed_codes=allowed,
        strict_cap=not args.no_strict_cap,
    )
    out_doc = {
        "target_bpw": float(args.target_bpw),
        "allowed_codes": list(allowed),
        "summary": summary,
        "code_map": code_map,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
