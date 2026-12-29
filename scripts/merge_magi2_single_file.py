#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Merge a verified layer-sharded MAGI-2 FITQ 2.0 checkpoint directory into ONE unified `.safetensors` file (O(1) RAM)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.loader.format import merge_sharded_to_single_safetensors


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(
        description="Merge layer-sharded MAGI-2 FITQ 2.0 directory into a single unified .safetensors file."
    )
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="Source sharded MAGI-2 FITQ 2.0 directory")
    ap.add_argument("--out", type=Path, required=True, help="Destination unified .safetensors file path")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file")
    ap.add_argument("--verify-hashes", action="store_true", help="Verify shard SHA-256 digests before merging")
    ap.add_argument("--write-sha256", action="store_true", help="Also write a companion <out>.sha256 sidecar file")
    args = ap.parse_args()

    result = merge_sharded_to_single_safetensors(
        args.checkpoint_dir,
        args.out,
        overwrite=args.overwrite,
        verify_hashes=args.verify_hashes,
        write_sha256_sidecar=args.write_sha256,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
