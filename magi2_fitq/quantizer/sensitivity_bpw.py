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


def _classify_magi2_tensor_group(key: str) -> str:
    """Classify a MAGI-2 probed tensor key into (`moe_w13`, `moe_w2`, `attn`, `shared`, `core_other`)."""
    if ".moe_mlp.w13" in key:
        return "moe_w13"
    if ".moe_mlp.w2" in key:
        return "moe_w2"
    if ".attention." in key:
        return "attn"
    if ".mlp.shared_" in key:
        return "shared"
    return "core_other"


def _filter_codes_by_floor(
    codes: tuple[str, ...],
    min_code: Optional[str],
    code_bpw: Mapping[str, float],
) -> tuple[str, ...]:
    if not min_code:
        return codes
    if min_code not in code_bpw:
        raise ValueError(f"Unknown min_code={min_code!r}")
    floor_b = float(code_bpw[min_code])
    filtered = tuple(c for c in codes if float(code_bpw[c]) >= floor_b - 1e-9)
    if not filtered:
        raise ValueError(f"No allowed codes >= min_code={min_code!r} in {codes}")
    return filtered


def solve_magi2_fitq2_code_map(
    layer_stats: Mapping[str, dict[str, Any]],
    *,
    target_bpw: Optional[float] = 2.25,
    max_total_bytes: Optional[int] = None,
    protected_bytes: int = 0,
    header_overhead_bytes: int = 16 << 20,
    allowed_codes: Optional[tuple[str, ...]] = None,
    moe_allowed_codes: Optional[tuple[str, ...]] = None,
    min_attn_code: Optional[str] = None,
    min_shared_code: Optional[str] = None,
    min_core_code: Optional[str] = None,
    min_moe_code: Optional[str] = None,
    strict_cap: bool = True,
    interop: Optional[FitqInterop] = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Solve optimal FITQ 2.0 per-linear / per-MoE-bank code assignment hitting `target_bpw` OR `max_total_bytes`.

    Supports exact per-group minimum code floors (`min_attn_code`, `min_shared_code`, `min_core_code`,
    `min_moe_code`) and exact total-file byte capping (`max_total_bytes`, accounting for `protected_bytes`
    and safetensors `header_overhead_bytes`) while keeping MoE banks strictly on zero-centre codes.
    """
    import math
    import numpy as np

    sens_mod = _get_fitq_sensitivity(interop)
    codes_all = tuple(allowed_codes) if allowed_codes is not None else FULL_V2_BUDGET_CODES
    stats_dict = {str(k): dict(v) for k, v in layer_stats.items()}

    has_constraints = any(
        x is not None
        for x in (max_total_bytes, moe_allowed_codes, min_attn_code, min_shared_code, min_core_code, min_moe_code)
    )
    if not has_constraints:
        t_bpw = 2.25 if target_bpw is None else float(target_bpw)
        code_map, summary = sens_mod.solve_bit_budget(
            stats_dict,
            target_bpw=t_bpw,
            allowed_codes=codes_all,
            fitq_version=2,
            strict_cap=strict_cap,
        )
        return code_map, summary

    if not stats_dict:
        return {}, {"total_quantized_bytes": 0, "estimated_total_bytes": int(protected_bytes + header_overhead_bytes)}

    code_bpw: Mapping[str, float] = sens_mod._CODE_BPW
    code_specs = sens_mod.CODE_SPECS
    ordered_core = tuple(sorted(set(codes_all), key=lambda c: (code_bpw[c], code_specs[c].code_id)))
    raw_moe = moe_allowed_codes if moe_allowed_codes is not None else tuple(
        c for c in ordered_core if c in ZERO_CENTRE_V2_BUDGET_CODES
    )
    ordered_moe = tuple(sorted(set(raw_moe), key=lambda c: (code_bpw[c], code_specs[c].code_id)))

    names = sorted(stats_dict.keys())
    total_params = sum(int(stats_dict[n]["numel"]) for n in names)
    if total_params <= 0:
        raise ValueError("Total parameter count must be positive")

    if max_total_bytes is not None:
        quant_budget = int(max_total_bytes) - int(protected_bytes) - int(header_overhead_bytes)
        if quant_budget <= 0:
            raise ValueError(
                f"max_total_bytes={max_total_bytes} leaves non-positive budget ({quant_budget}) "
                f"after protected_bytes={protected_bytes} + header_overhead_bytes={header_overhead_bytes}"
            )
        eff_target_bpw = float(quant_budget) * 8.0 / float(total_params)
    else:
        eff_target_bpw = 2.25 if target_bpw is None else float(target_bpw)
        quant_budget = int(math.floor(eff_target_bpw * float(total_params) / 8.0 + 1e-6))

    # Build per-tensor valid code domains, exact storage byte costs, and 2-point Hessian RD curves.
    per_codes: dict[str, tuple[str, ...]] = {}
    byte_costs: dict[str, dict[str, int]] = {}
    curves: dict[str, dict[str, float]] = {}

    for name in names:
        grp = _classify_magi2_tensor_group(name)
        if grp in ("moe_w13", "moe_w2"):
            cands = _filter_codes_by_floor(ordered_moe, min_moe_code, code_bpw)
        elif grp == "attn":
            cands = _filter_codes_by_floor(ordered_core, min_attn_code or min_core_code, code_bpw)
        elif grp == "shared":
            cands = _filter_codes_by_floor(ordered_core, min_shared_code or min_core_code, code_bpw)
        else:
            cands = _filter_codes_by_floor(ordered_core, min_core_code, code_bpw)
        per_codes[name] = cands

        st = stats_dict[name]
        shp = st.get("shape")
        numel = int(st["numel"])
        rot_in = int(st.get("rot_in", 1))
        rot_out = int(st.get("rot_out", 1))
        byte_costs[name] = {
            c: int(sens_mod.layer_storage_bytes(shp, c, numel=numel, rot_in=rot_in, rot_out=rot_out))
            for c in cands
        }
        # Weight RD error by `numel` so distortion minimization aligns with global output energy across heterogeneous sizes
        if "errors" in st and all(c in st["errors"] for c in cands):
            raw_c = {c: float(st["errors"][c]) for c in cands}
        else:
            raw_c = sens_mod._rd_curve_from_2pt(
                float(st.get("err_low", st.get("sensitivity", 0.0))),
                float(st.get("err_high", 0.0)),
                st.get("low_code", "fq1p75"),
                st.get("high_code", "fq4p5"),
                cands,
            )
        curves[name] = {c: float(raw_c[c]) for c in cands}

    min_total = sum(byte_costs[n][per_codes[n][0]] for n in names)
    max_total = sum(byte_costs[n][per_codes[n][-1]] for n in names)
    feasible = quant_budget >= min_total

    if not feasible:
        pos = {n: 0 for n in names}
    elif quant_budget >= max_total:
        pos = {n: len(per_codes[n]) - 1 for n in names}
    else:
        # Exact multiple-choice knapsack DP over TRUE remaining slack above per-tensor floors!
        slack = quant_budget - min_total
        quantum = max(1, slack // 100_000)
        m_bins = int(slack // quantum)
        inf = np.inf
        f = np.full(m_bins + 1, inf, dtype=np.float64)
        f[0] = 0.0
        choice = np.zeros((len(names), m_bins + 1), dtype=np.int8)
        g = np.empty_like(f)
        cand_arr = np.empty_like(f)

        for i, n in enumerate(names):
            cands = per_codes[n]
            b0 = byte_costs[n][cands[0]]
            g.fill(inf)
            ch_i = choice[i]
            ch_i.fill(0)
            for k_idx, c in enumerate(cands):
                db = byte_costs[n][c] - b0
                bins = (db + quantum - 1) // quantum if db > 0 else 0
                if bins > m_bins:
                    continue
                cost_val = curves[n][c]
                if bins == 0:
                    np.add(f, cost_val, out=cand_arr)
                    better = cand_arr < g
                    g[better] = cand_arr[better]
                    ch_i[better] = k_idx
                else:
                    src = f[: m_bins + 1 - bins]
                    dst = g[bins:]
                    tmp = src + cost_val
                    better = tmp < dst
                    dst[better] = tmp[better]
                    ch_i[bins:][better] = k_idx
            f, g = g, f

        best_b = int(np.argmin(f))
        pos = {}
        rem_b = best_b
        for i in range(len(names) - 1, -1, -1):
            n = names[i]
            k_idx = int(choice[i, rem_b])
            pos[n] = k_idx
            db = byte_costs[n][per_codes[n][k_idx]] - byte_costs[n][per_codes[n][0]]
            bins = (db + quantum - 1) // quantum if db > 0 else 0
            rem_b = max(0, rem_b - bins)

        # Greedy residual fill + 1-down-multi-up boundary polish under exact unquantized bytes!
        cur_used = sum(byte_costs[n][per_codes[n][pos[n]]] for n in names)
        while True:
            best_up = None
            for n in names:
                idx = pos[n]
                if idx + 1 >= len(per_codes[n]):
                    continue
                c0, c1 = per_codes[n][idx], per_codes[n][idx + 1]
                db = byte_costs[n][c1] - byte_costs[n][c0]
                if cur_used + db <= quant_budget:
                    gain = (curves[n][c0] - curves[n][c1]) / max(float(db), 1.0)
                    if best_up is None or gain > best_up[0]:
                        best_up = (gain, n, idx + 1, db)
            if best_up is None:
                break
            _, nm, n_idx, db = best_up
            pos[nm] = n_idx
            cur_used += db

    code_map = {n: per_codes[n][pos[n]] for n in names}

    # Detailed per-group audit breakdown
    quant_used = sum(byte_costs[n][code_map[n]] for n in names)
    est_total_bytes = quant_used + int(protected_bytes) + int(header_overhead_bytes)

    def _group_stats(pred):
        g_names = [n for n in names if pred(n)]
        if not g_names:
            return {"count": 0, "avg_bpw": 0.0, "min_bpw": 0.0, "bytes": 0, "error_sum": 0.0, "histogram": {}}
        g_params = sum(int(stats_dict[n]["numel"]) for n in g_names)
        g_bytes = sum(byte_costs[n][code_map[n]] for n in g_names)
        g_bpws = [float(code_bpw[code_map[n]]) for n in g_names]
        hist: dict[str, int] = {}
        for n in g_names:
            c = code_map[n]
            hist[c] = hist.get(c, 0) + 1
        return {
            "count": len(g_names),
            "avg_bpw": round(float(g_bytes) * 8.0 / float(max(1, g_params)), 4),
            "min_bpw": round(min(g_bpws), 4),
            "bytes": int(g_bytes),
            "gb": round(float(g_bytes) / 1e9, 3),
            "gib": round(float(g_bytes) / float(1 << 30), 3),
            "error_sum": round(float(sum(curves[n][code_map[n]] for n in g_names)), 6),
            "histogram": dict(sorted(hist.items(), key=lambda kv: code_bpw[kv[0]])),
        }

    fq1_moe = [n for n in names if ".moe_mlp." in n and code_map[n] == "fq1"]
    summary = {
        "feasible": feasible,
        "target_bpw_effective": round(eff_target_bpw, 4),
        "achieved_quant_bpw": round(float(quant_used) * 8.0 / float(total_params), 4),
        "quant_budget_bytes": int(quant_budget),
        "total_quantized_bytes": int(quant_used),
        "protected_bytes": int(protected_bytes),
        "header_overhead_bytes": int(header_overhead_bytes),
        "estimated_total_bytes": int(est_total_bytes),
        "estimated_total_gb": round(float(est_total_bytes) / 1e9, 3),
        "estimated_total_gib": round(float(est_total_bytes) / float(1 << 30), 3),
        "total_hessian_error_sum": round(float(sum(curves[n][code_map[n]] for n in names)), 6),
        "core": _group_stats(lambda n: ".moe_mlp." not in n),
        "attn": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "attn"),
        "shared": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "shared"),
        "moe_all": _group_stats(lambda n: ".moe_mlp." in n),
        "moe_w13": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "moe_w13"),
        "moe_w2": _group_stats(lambda n: _classify_magi2_tensor_group(n) == "moe_w2"),
        "fq1_moe_banks_count": len(fq1_moe),
        "fq1_moe_banks": fq1_moe,
        "constraints": {
            "max_total_bytes": max_total_bytes,
            "min_attn_code": min_attn_code,
            "min_shared_code": min_shared_code,
            "min_core_code": min_core_code,
            "min_moe_code": min_moe_code,
        },
    }
    return code_map, summary


def load_code_map_json(path: str | Path) -> dict[str, str]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "code_map" in doc and isinstance(doc["code_map"], dict):
        doc = doc["code_map"]
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object mapping layer keys to FITQ 2.0 codes in {path}")
    return {str(k): str(v) for k, v in doc.items()}
