#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Verify integrity and SHA-256 digests of a layer-sharded MAGI-2 FITQ 2.0 checkpoint (CPU-only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.loader.format import verify_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify MAGI-2 FITQ 2.0 sharded checkpoint.")
    ap.add_argument("checkpoint_dir", type=Path)
    ap.add_argument("--no-hashes", action="store_true", help="Skip SHA-256 verification (check sizes/schema only)")
    args = ap.parse_args()
    report = verify_manifest(args.checkpoint_dir, verify_hashes=not args.no_hashes)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
