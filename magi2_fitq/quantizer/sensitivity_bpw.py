# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""FITQ 2.0 2-point Hessian sensitivity probing & exact DP target-BPW allocator for MAGI-2."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from .head_ldlq import select_rot_in

# All zero-centre FITQ 2.0 codes from 1.0 bpw to 6.0 bpw (rem_centre == 0.0 -> full Triton grouped INT8 speed!)
ZERO_CENTRE_V2_BUDGET_CODES: tuple[str, ...] = (
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq6",
)

# Full FITQ 2.0 code ladder (1.0 bpw .. 6.0 bpw including fq5/fq5p5 for Core linears)
FULL_V2_BUDGET_CODES: tuple[str, ...] = (
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq5",
    "fq5p5",
    "fq6",
)


def _get_fitq_sensitivity(interop: Optional[FitqInterop] = None):
    _ = interop or get_fitq_interop()
    return importlib.import_module("fitq_comfy.quantizer.sensitivity")


def moe_bank_code_key(layer_idx: int, role: str) -> str:
    if role not in ("w13", "w2"):
        raise ValueError(f"Unsupported MoE bank role {role!r}; expected 'w13' or 'w2'")
    return f"block.layers.{int(layer_idx)}.mlp.moe_mlp.{role}"


@torch.no_grad()
def probe_core_linear_sensitivity(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor] = None,
    *,
    low_code: str = "fq1p75",
    high_code: str = "fq4p5",
    rot_in_max: int = 1024,
    beam: int = 16,
    device: Optional[torch.device | str] = None,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Run exact FITQ 2.0 2-point H-weighted sensitivity probe on one 2D core linear."""
    sens_mod = _get_fitq_sensitivity(interop)
    return sens_mod.score_layer_hessian_2pt(
        weight,
        hessian=hessian,
        low_code=low_code,
        high_code=high_code,
        rot_in_max=rot_in_max,
        rot_out=1,
        beam=beam,
        device=device,
    )


@torch.no_grad()
def probe_moe_bank_sensitivity(
    sample_weights: list[torch.Tensor],
    sample_hessians: Optional[list[Optional[torch.Tensor]]] = None,
    *,
    total_heads: int,
    total_experts: int,
    n_out: int,
    k_in: int,
    low_code: str = "fq1p75",
    high_code: str = "fq4",
    rot_in_max: int = 1024,
    beam: int = 16,
    device: Optional[torch.device | str] = None,
    interop: Optional[FitqInterop] = None,
) -> dict[str, Any]:
    """Probe representative experts of one MoE layer bank (`w13` or `w2`) and scale to exact bank size.

    Encodes `shape = [total_heads * total_experts * n_out, k_in]` so `comfyui-fitq`'s
    `solve_bit_budget` accounts for EXACT FITQ 2.0 stream bytes + per-row FP32 `s_row` bytes
    across all `H * E` experts in the layer bank.
    """
    if not sample_weights:
        raise ValueError("sample_weights must be non-empty")
    sens_mod = _get_fitq_sensitivity(interop)
    rot_in = select_rot_in(k_in, rot_in_max)
    err_low_vals: list[float] = []
    err_high_vals: list[float] = []
    for idx, w_e in enumerate(sample_weights):
        h_e = None if sample_hessians is None else sample_hessians[idx]
        rec = sens_mod.score_layer_hessian_2pt(
            w_e,
            hessian=h_e,
            low_code=low_code,
            high_code=high_code,
            rot_in_max=rot_in_max,
            rot_out=1,
            beam=beam,
            device=device,
        )
        err_low_vals.append(float(rec["err_low"]))
        err_high_vals.append(float(rec["err_high"]))

    err_low = sum(err_low_vals) / len(err_low_vals)
    err_high = sum(err_high_vals) / len(err_high_vals)
    total_rows = int(total_heads) * int(total_experts) * int(n_out)
    return {
        "numel": int(total_rows * int(k_in)),
        "shape": [int(total_rows), int(k_in)],
        "rot_in": int(rot_in),
        "rot_out": 1,
        "err_low": err_low,
        "err_high": err_high,
        "sensitivity": max(0.0, err_low - err_high),
        "low_code": low_code,
        "high_code": high_code,
        "probed_experts": len(sample_weights),
    }


def solve_magi2_fitq2_code_map(
    layer_stats: Mapping[str, dict[str, Any]],
    *,
    target_bpw: float = 2.25,
    allowed_codes: Optional[tuple[str, ...]] = None,
    strict_cap: bool = True,
    interop: Optional[FitqInterop] = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Solve optimal FITQ 2.0 per-linear / per-MoE-bank code assignment hitting exact `target_bpw`.

    Uses the full FITQ 2.0 code spectrum (`fq1` 1.0 bpw up to `fq6` 6.0 bpw) so sensitive core
    linears (attention, split/merge, shared experts) can allocate `fq4`/`fq4p5`/`fq5`/`fq6` while
    insensitive MoE blocks can drop to `fq1`/`fq1p25`/`fq1p5`/`fq1p75`/`fq2` to hit the exact
    global `target_bpw` byte budget. Any MoE bank that would land on non-zero-centre `fq5`/`fq5p5`
    is not expected at low target_bpw, or callers can pass `ZERO_CENTRE_V2_BUDGET_CODES` to enforce
    strict zero-centre across all tensors.
    """
    sens_mod = _get_fitq_sensitivity(interop)
    codes = tuple(allowed_codes) if allowed_codes is not None else FULL_V2_BUDGET_CODES
    stats_dict = {str(k): dict(v) for k, v in layer_stats.items()}
    code_map, summary = sens_mod.solve_bit_budget(
        stats_dict,
        target_bpw=float(target_bpw),
        allowed_codes=codes,
        fitq_version=2,
        strict_cap=strict_cap,
    )
    return code_map, summary


def load_code_map_json(path: str | Path) -> dict[str, str]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "code_map" in doc and isinstance(doc["code_map"], dict):
        doc = doc["code_map"]
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object mapping layer keys to FITQ 2.0 codes in {path}")
    return {str(k): str(v) for k, v in doc.items()}
