# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Zero-weight-load header & index inspector for MAGI-2-preview, Refiner, and MAGI-2 checkpoints."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import (
    config_from_dict,
    detect_variant_from_keys,
    load_config_from_dir,
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
)
from magi2_fitq.loader.key_mapper import (
    FLAGSHIP_DENSE_KEYS,
    FLAGSHIP_MOE_KEYS,
    FLAGSHIP_NON_LAYER_KEYS,
    PREVIEW_DENSE_KEYS,
    PREVIEW_MOE_KEYS,
    PREVIEW_NON_LAYER_KEYS,
    REFINER_LAYER_KEYS,
    REFINER_NON_LAYER_KEYS,
    parse_layer_key,
)


def inspect_index(index_path: Path, config_path: Path | None = None) -> dict:
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    wmap: dict[str, str] = doc["weight_map"]
    keys = set(wmap.keys())
    variant = detect_variant_from_keys(keys)
    if config_path is not None and config_path.is_file():
        cfg = config_from_dict(json.loads(config_path.read_text(encoding="utf-8")))
    elif (index_path.parent / "config.json").is_file():
        cfg = load_config_from_dir(index_path.parent)
    elif variant == "preview":
        cfg = magi2_preview_config()
    elif variant == "refiner":
        cfg = magi2_refiner_config()
    else:
        cfg = magi2_flagship_config()

    by_layer: dict[int, set[str]] = defaultdict(set)
    non_layer: set[str] = set()
    for k in keys:
        idx, local = parse_layer_key(k)
        if idx is None:
            non_layer.add(k)
        else:
            by_layer[idx].add(local)

    mismatches: list[str] = []
    expected_non_layer = (
        PREVIEW_NON_LAYER_KEYS
        if variant == "preview"
        else REFINER_NON_LAYER_KEYS
        if variant == "refiner"
        else FLAGSHIP_NON_LAYER_KEYS
    )
    missing_nl = sorted(expected_non_layer - non_layer)
    extra_nl = sorted(non_layer - expected_non_layer)
    if missing_nl or extra_nl:
        mismatches.append(f"non_layer: missing={missing_nl} extra={extra_nl}")
    extra_layers = sorted(set(by_layer.keys()) - set(range(cfg.num_layers)))
    if extra_layers:
        mismatches.append(f"unexpected layer indices outside 0..{cfg.num_layers - 1}: {extra_layers}")
    for idx in range(cfg.num_layers):
        got = by_layer.get(idx, set())
        if variant == "refiner":
            want = REFINER_LAYER_KEYS
        elif variant == "preview":
            want = PREVIEW_MOE_KEYS if idx in cfg.moe.moe_layers else PREVIEW_DENSE_KEYS
        else:
            want = FLAGSHIP_MOE_KEYS if idx in cfg.moe.moe_layers else FLAGSHIP_DENSE_KEYS
        missing = sorted(want - got)
        extra = sorted(got - want)
        if missing or extra:
            mismatches.append(f"layer {idx}: missing={missing} extra={extra}")

    return {
        "index_path": str(index_path),
        "variant": variant,
        "total_keys": len(keys),
        "num_shards": len(set(wmap.values())),
        "num_layers_found": len(by_layer),
        "non_layer_keys": sorted(non_layer),
        "hidden_size": cfg.hidden_size,
        "moe_heads": cfg.moe.num_heads if cfg.moe.enabled else 0,
        "moe_d_head": cfg.moe_d_head,
        "moe_d_expert": cfg.moe.expert_intermediate_size if cfg.moe.enabled else 0,
        "schema_ok": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect MAGI-2 safetensors index headers (zero weight load).")
    ap.add_argument("index_json", type=Path, help="Path to model.safetensors.index.json")
    ap.add_argument("--config", type=Path, default=None, help="Optional config.json path")
    args = ap.parse_args()
    report = inspect_index(args.index_json, args.config)
    print(json.dumps(report, indent=2))
    if not report["schema_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
