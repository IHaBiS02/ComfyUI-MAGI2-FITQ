# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Head-batched rotated Cholesky, sparse-expert `H_head` shrinkage, and FITQ 2.0 head-bank quantization."""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Optional

import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..kernels.fitq2_moe_bank import Fitq2HeadWeights


def make_head_shared_sign_in(
    layer_idx: int,
    head_idx: int,
    role: str,
    width: int,
    rot_in: int,
    interop: FitqInterop,
) -> Optional[torch.Tensor]:
    """Deterministically generate one packed `int32` Hadamard sign vector shared by all `E` experts in a head."""
    if rot_in <= 1:
        return None
    digest = hashlib.sha256(f"magi2-fitq2:{layer_idx}:{head_idx}:{role}:{width}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (width,), generator=gen) * 2 - 1).numpy()
    packed = torch.from_numpy(interop.spec.pack_sign_bits(signs)).view(torch.int32).contiguous()
    return packed


def shrink_single_expert_hessian(
    h_e_sum: Optional[torch.Tensor],
    c_e_sum: Optional[torch.Tensor],
    n_e: float,
    h_head_norm: torch.Tensor,
    *,
    min_tokens: float = 64.0,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Shrink one expert's `(H_e, C_e)` toward pre-normalized `h_head_norm` (O(K^2) RAM, not O(E*K^2))."""
    if n_e <= 0.0 or h_e_sum is None:
        c_zero = None if c_e_sum is None else torch.zeros_like(h_head_norm)
        return h_head_norm.clone(), c_zero
    lam = float(n_e) / (float(n_e) + float(min_tokens))
    h_eff = lam * (h_e_sum.to(torch.float64) / float(n_e)) + (1.0 - lam) * h_head_norm
    c_eff = None if c_e_sum is None else lam * (c_e_sum.to(torch.float64) / float(n_e))
    return h_eff, c_eff


def shrink_sparse_expert_hessians(
    expert_hessians: torch.Tensor,
    expert_token_counts: torch.Tensor,
    head_hessian: torch.Tensor,
    *,
    head_token_count: float | None = None,
    min_tokens: float = 64.0,
) -> torch.Tensor:
    """Regularize low-count or dead experts toward the head-level Hessian `H_head`.

    Computes `H_eff[e] = lam[e] * (H_e / max(n_e, 1)) + (1 - lam[e]) * (H_head / max(N_head, 1))`
    with `lam[e] = n_e / (n_e + min_tokens)`, guaranteeing positive-definite conditioning even
    when some experts received 0 calibration tokens (prevents `encoder.py` zero-energy errors).
    """
    e_cnt, k, k2 = expert_hessians.shape
    if k != k2 or tuple(head_hessian.shape) != (k, k):
        raise ValueError(
            f"Incompatible Hessian shapes: experts={tuple(expert_hessians.shape)}, head={tuple(head_hessian.shape)}"
        )
    counts = expert_token_counts.to(device=expert_hessians.device, dtype=torch.float64)
    denom_head = float(counts.sum().item()) if head_token_count is None else float(head_token_count)
    h_head_norm = head_hessian.to(device=expert_hessians.device, dtype=torch.float64)
    if denom_head > 0.0:
        h_head_norm = h_head_norm / denom_head
    if float(h_head_norm.diagonal().sum().item()) <= 0.0:
        h_head_norm = torch.eye(k, device=expert_hessians.device, dtype=torch.float64)

    out = torch.empty((e_cnt, k, k), device=expert_hessians.device, dtype=torch.float64)
    for e in range(e_cnt):
        n_e = float(counts[e].item())
        h_eff, _ = shrink_single_expert_hessian(
            expert_hessians[e], None, n_e, h_head_norm, min_tokens=min_tokens
        )
        out[e] = h_eff
    return out


def rotated_reverse_cholesky_batch(
    hessians_3d: torch.Tensor,
    *,
    rot_in: int,
    sign_in: Optional[torch.Tensor],
    damp: float = 0.01,
    interop: Optional[FitqInterop] = None,
    device: Optional[torch.device | str] = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Optional small-batch utility: prepare/damp `H`, apply `U H U^T`, and run batched reverse Cholesky.

    Note: production 256-expert streaming in `quantize_head_projection_bank` intentionally delegates
    per-expert LDLQ directly to `fitq_comfy.encoder.quantize_matrix` so peak Hessian RAM stays O(K^2)
    instead of allocating `[E, K, K]` simultaneously.
    """
    interop = interop or get_fitq_interop()
    e_cnt = hessians_3d.shape[0]
    dev = torch.device(device) if device is not None else hessians_3d.device
    sb = None if sign_in is None else sign_in.to(device=dev).contiguous().view(torch.uint8)

    rotated_list: list[torch.Tensor] = []
    orig_deads: list[torch.Tensor] = []
    for e in range(e_cnt):
        h_prep, dead = interop.ldlq.prepare_hessian(hessians_3d[e], damp, device=dev)
        if rot_in > 1:
            h_prep = interop.hadamard.rotate_in(h_prep, sb, rot_in, dtype=torch.float64)
            h_prep = interop.hadamard.rotate_in(h_prep.T, sb, rot_in, dtype=torch.float64).T
        rotated_list.append(h_prep)
        orig_deads.append(dead)

    factors = interop.ldlq.reverse_cholesky_batch(
        rotated_list,
        damp=0.0,
        device=dev,
        rot_in=1,
    )
    return [(u, dead) for (u, _), dead in zip(factors, orig_deads)]


def select_rot_in(width: int, max_rot: int = 1024) -> int:
    """Select largest power-of-2 block Hadamard size dividing `width`, capped to `[1, 4096]`."""
    if max_rot < 1 or max_rot > 4096:
        raise ValueError(f"rot_in_max must be in [1, 4096], got {max_rot}")
    if width < 1:
        raise ValueError(f"width must be positive, got {width}")
    pow2 = width & -width
    cap = 1 << (int(max_rot).bit_length() - 1)
    return min(pow2, cap)


def resolve_encoder_device(
    compute_device: Optional[torch.device | str],
    *,
    allow_cpu_encoder: bool = False,
) -> Optional[torch.device]:
    """Validate `compute_device` before FITQ 2.0 encoding without ever turning explicit `'cpu'` into CUDA."""
    if compute_device is None:
        return None
    dev = torch.device(compute_device)
    if dev.type == "cpu" and not allow_cpu_encoder:
        raise ValueError(
            "FITQ 2.0 offline trellis encoding requires an NVIDIA CUDA GPU (SM80+); "
            "explicit `compute_device='cpu'` is only supported for `--dry-run` planning."
        )
    return dev


@torch.no_grad()
def quantize_head_projection_bank(
    weights_3d: torch.Tensor,
    *,
    layer_idx: int,
    head_idx: int,
    role: str,
    code: str,
    rot_in_max: int = 1024,
    beam: int = 32,
    starts: int = 1,
    h_3d: Optional[torch.Tensor] = None,
    c_3d: Optional[torch.Tensor] = None,
    hc_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    gptaq_alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    gptaq_max_rel_shift: float = 0.35,
    compute_device: Optional[torch.device | str] = None,
    allow_cpu_encoder: bool = False,
    interop: Optional[FitqInterop] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float, int, float]:
    """Quantize one 3D expert bank (`w13` or `w2`, shape `[E, N, K]`) with head-shared `sign_in`.

    Supports either precomputed 3D `(h_3d, c_3d)` or a streaming per-expert callback
    `hc_provider(e) -> (H_e, C_e)` so peak Hessian RAM is O(K^2) (~64 MiB) instead of O(E*K^2) (32 GiB).
    """
    interop = interop or get_fitq_interop()
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"MHL-MoE bank requires a FITQ 2.0 code for {role}, got {code!r}")
    enc_dev = resolve_encoder_device(compute_device, allow_cpu_encoder=allow_cpu_encoder)

    e_cnt, n_out, k_in = weights_3d.shape
    rot_in = select_rot_in(k_in, rot_in_max)
    sign_in = make_head_shared_sign_in(layer_idx, head_idx, role, k_in, rot_in, interop)
    sign_u8 = None if sign_in is None else sign_in.view(torch.uint8)

    spec = interop.spec._spec(code)
    streams = torch.empty((e_cnt, n_out // 16, (k_in // 16) * spec.W), dtype=torch.int32)
    s_row = torch.empty((e_cnt, n_out), dtype=torch.float32)

    unit_recorded: Optional[float] = None
    sqnr_sum = 0.0

    for e in range(e_cnt):
        if hc_provider is not None:
            h_e, c_e = hc_provider(e)
        else:
            h_e = None if h_3d is None else h_3d[e]
            c_e = None if c_3d is None else c_3d[e]

        q = interop.encoder.quantize_matrix(
            weights_3d[e],
            code,
            H=h_e,
            C=c_e,
            rot_in=rot_in,
            rot_out=1,
            sign_in=sign_u8,
            beam=beam,
            starts=starts,
            damp=damp,
            gptaq_alpha=gptaq_alpha,
            gptaq_damp=gptaq_damp,
            gptaq_max_rel_shift=gptaq_max_rel_shift,
            compute_device=enc_dev,
            output_device="cpu",
        )
        del h_e, c_e
        if unit_recorded is None:
            unit_recorded = float(q.unit)
        elif not math.isclose(unit_recorded, float(q.unit), rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"Inconsistent {role}.unit across head {head_idx}: {unit_recorded} vs {q.unit}")
        streams[e] = q.streams
        s_row[e] = q.s_row.float()
        if math.isfinite(q.sqnr_db):
            sqnr_sum += q.sqnr_db

    unit_final = float(spec.default_unit if unit_recorded is None else unit_recorded)
    return streams, s_row, sign_in, unit_final, rot_in, sqnr_sum / max(1, e_cnt)


@torch.no_grad()
def quantize_head_expert_bank(
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    layer_idx: int,
    head_idx: int,
    code_w13: str,
    code_w2: str,
    rot_in_max: int = 1024,
    beam: int = 32,
    starts: int = 1,
    h_w13: Optional[torch.Tensor] = None,
    c_w13: Optional[torch.Tensor] = None,
    h_w2: Optional[torch.Tensor] = None,
    c_w2: Optional[torch.Tensor] = None,
    hc_w13_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    hc_w2_provider: Optional[Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = None,
    gptaq_alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    gptaq_max_rel_shift: float = 0.35,
    compute_device: Optional[torch.device | str] = None,
    allow_cpu_encoder: bool = False,
    interop: Optional[FitqInterop] = None,
) -> tuple[Fitq2HeadWeights, dict[str, float]]:
    """Quantize all `E` experts of one routing head into a `Fitq2HeadWeights` bank with head-shared `sign_in`."""
    interop = interop or get_fitq_interop()
    e_cnt, n13, d_head = w_gate_up.shape
    e_cnt2, d_head2, d_expert = w_down.shape
    if e_cnt != e_cnt2 or d_head != d_head2 or n13 != 2 * d_expert:
        raise ValueError(f"Mismatched expert shapes: w13={tuple(w_gate_up.shape)}, w2={tuple(w_down.shape)}")

    s13, sr13, sin13, u13, rot13, sq13 = quantize_head_projection_bank(
        w_gate_up,
        layer_idx=layer_idx,
        head_idx=head_idx,
        role="w13",
        code=code_w13,
        rot_in_max=rot_in_max,
        beam=beam,
        starts=starts,
        h_3d=h_w13,
        c_3d=c_w13,
        hc_provider=hc_w13_provider,
        gptaq_alpha=gptaq_alpha,
        damp=damp,
        gptaq_damp=gptaq_damp,
        gptaq_max_rel_shift=gptaq_max_rel_shift,
        compute_device=compute_device,
        allow_cpu_encoder=allow_cpu_encoder,
        interop=interop,
    )
    s2, sr2, sin2, u2, rot2, sq2 = quantize_head_projection_bank(
        w_down,
        layer_idx=layer_idx,
        head_idx=head_idx,
        role="w2",
        code=code_w2,
        rot_in_max=rot_in_max,
        beam=beam,
        starts=starts,
        h_3d=h_w2,
        c_3d=c_w2,
        hc_provider=hc_w2_provider,
        gptaq_alpha=gptaq_alpha,
        damp=damp,
        gptaq_damp=gptaq_damp,
        gptaq_max_rel_shift=gptaq_max_rel_shift,
        compute_device=compute_device,
        allow_cpu_encoder=allow_cpu_encoder,
        interop=interop,
    )
    hw = Fitq2HeadWeights(
        code_w13=code_w13,
        unit_w13=u13,
        rot_in_w13=rot13,
        w13_streams=s13,
        w13_s_row=sr13,
        w13_sign_in=sin13,
        code_w2=code_w2,
        unit_w2=u2,
        rot_in_w2=rot2,
        w2_streams=s2,
        w2_s_row=sr2,
        w2_sign_in=sin2,
    )
    return hw, {"mean_sqnr_w13_db": sq13, "mean_sqnr_w2_db": sq2}
