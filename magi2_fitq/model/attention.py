# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""MAGI-2 Grouped-Query Attention with sigmoid output gating and per-head attention sinks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from ..config import Magi2Config
from .mhc import ForwardContext, GroupedLinear, ModalityRMSNorm
from .rope import apply_rope


@dataclass(frozen=True)
class LocalAttnSpec:
    """Compact O(1)-mask-memory Refiner local-window specification (`frame_window`, `block_grid`, `block_scan`).

    Matches SandAI `Magi2RefinerDataProxy` (`gh_refiner_data_proxy.py`) and `calc_local_qk_range`:
      - `frame_window`: frame `i` attends to frames `[max(0, i-rf), min(T, i+rf+1))` + non-video tail.
      - `block_grid`: 3D blocks of `(bs_t, bs_h, bs_w)` attend to 3D neighbor cube `(±rt, ±rh, ±rw)` + non-video tail.
      - `block_scan`: 3D blocks attend to a sliding scan window of `win_size` contiguous blocks + non-video tail.
      - Non-video tokens `[num_video_tokens, valid)` always attend to all valid tokens `[0, valid)`.
    """

    num_video_tokens: int
    num_frames: int
    frame_receptive_field: int = 11
    mode: str = "frame_window"
    grid_thw: Optional[tuple[int, int, int]] = None
    block_sizes: tuple[int, int, int] = (8, 4, 4)
    block_radii: tuple[int, int, int] = (2, 2, 2)
    win_size: int = 384
    valid_tokens: Optional[int] = None


def _is_strict_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_local_attn_spec(spec: LocalAttnSpec, valid: int) -> None:
    """Strictly validate a `LocalAttnSpec` against `valid` sequence length, tuple arity, and parameter bounds."""
    if not isinstance(spec, LocalAttnSpec):
        raise ValueError(f"Expected LocalAttnSpec, got {type(spec).__name__}")
    if spec.mode not in ("frame_window", "block_grid", "block_scan"):
        raise ValueError(f"Unsupported Refiner local attention mode {spec.mode!r}")
    if not _is_strict_int(valid) or valid <= 0:
        raise ValueError(f"Local attention requires valid > 0 int, got {valid!r}")
    if spec.valid_tokens is not None:
        if not _is_strict_int(spec.valid_tokens) or spec.valid_tokens != valid:
            raise ValueError(f"LocalAttnSpec.valid_tokens={spec.valid_tokens!r} != actual valid={valid}")
    if not (_is_strict_int(spec.num_video_tokens) and _is_strict_int(spec.num_frames)):
        raise ValueError(
            f"LocalAttnSpec num_video_tokens/num_frames must be ints, got {spec.num_video_tokens!r}, {spec.num_frames!r}"
        )
    num_vid = spec.num_video_tokens
    num_frames = spec.num_frames
    if num_vid <= 0 or num_vid > valid or num_frames <= 0 or (num_vid % num_frames) != 0:
        raise ValueError(
            f"Invalid LocalAttnSpec video layout for valid={valid}: num_video_tokens={num_vid}, num_frames={num_frames}"
        )
    if spec.grid_thw is not None:
        if (
            not isinstance(spec.grid_thw, tuple)
            or len(spec.grid_thw) != 3
            or not all(_is_strict_int(d) for d in spec.grid_thw)
        ):
            raise ValueError(f"LocalAttnSpec.grid_thw must be a 3-tuple of ints, got {spec.grid_thw!r}")
        t_g, h_g, w_g = spec.grid_thw
        if t_g <= 0 or h_g <= 0 or w_g <= 0 or t_g != num_frames or (t_g * h_g * w_g) != num_vid:
            raise ValueError(
                f"Inconsistent LocalAttnSpec grid_thw={spec.grid_thw} vs num_video_tokens={num_vid}, num_frames={num_frames}"
            )
    if spec.mode == "frame_window":
        if not _is_strict_int(spec.frame_receptive_field) or spec.frame_receptive_field < 0:
            raise ValueError(f"frame_receptive_field must be a non-negative int, got {spec.frame_receptive_field!r}")
    else:
        if spec.grid_thw is None:
            raise ValueError(f"LocalAttnSpec mode={spec.mode!r} requires explicit grid_thw=(T, H, W)")
        if (
            not isinstance(spec.block_sizes, tuple)
            or len(spec.block_sizes) != 3
            or not all(_is_strict_int(b) and b > 0 for b in spec.block_sizes)
        ):
            raise ValueError(f"block_sizes must be a 3-tuple of positive ints, got {spec.block_sizes!r}")
        if spec.mode == "block_grid" and (
            not isinstance(spec.block_radii, tuple)
            or len(spec.block_radii) != 3
            or not all(_is_strict_int(r) and r >= 0 for r in spec.block_radii)
        ):
            raise ValueError(f"block_radii must be a 3-tuple of non-negative ints, got {spec.block_radii!r}")
        if spec.mode == "block_scan" and (not _is_strict_int(spec.win_size) or spec.win_size <= 0):
            raise ValueError(f"win_size must be a positive int, got {spec.win_size!r}")


def _build_refiner_block_order(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    valid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], tuple[int, int, int]]:
    """Exact 3D block ordering matching SandAI `Magi2RefinerDataProxy._build_block_order`."""
    t_num, h_num, w_num = patch_nums
    bs_t, bs_h, bs_w = block_sizes
    video_token_num = t_num * h_num * w_num
    nt = math.ceil(t_num / bs_t)
    nh = math.ceil(h_num / bs_h)
    nw = math.ceil(w_num / bs_w)

    vid_idx = torch.arange(video_token_num, device=device, dtype=torch.long).view(t_num, h_num, w_num)
    pad_t, pad_h, pad_w = nt * bs_t, nh * bs_h, nw * bs_w
    padded = torch.full((pad_t, pad_h, pad_w), -1, device=device, dtype=torch.long)
    padded[:t_num, :h_num, :w_num] = vid_idx
    flat_ord = (
        padded.view(nt, bs_t, nh, bs_h, nw, bs_w)
        .permute(0, 2, 4, 1, 3, 5)
        .contiguous()
        .view(-1)
    )
    video_order = flat_ord[flat_ord >= 0]
    tail = torch.arange(video_token_num, valid, device=device, dtype=torch.long)
    token_order = torch.cat([video_order, tail], dim=0)
    restore = torch.empty_like(token_order)
    restore[token_order] = torch.arange(valid, device=device, dtype=torch.long)

    # Compute exact [start, end) ranges per 3D block in block-ordered coordinates.
    t_sz = [bs_t] * nt
    t_sz[-1] = t_num - bs_t * (nt - 1)
    h_sz = [bs_h] * nh
    h_sz[-1] = h_num - bs_h * (nh - 1)
    w_sz = [bs_w] * nw
    w_sz[-1] = w_num - bs_w * (nw - 1)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for ts in t_sz:
        for hs in h_sz:
            for ws in w_sz:
                sz = ts * hs * ws
                ranges.append((cur, cur + sz))
                cur += sz
    return token_order, restore, ranges, (nt, nh, nw)


def _block_window_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: int,
    spec: LocalAttnSpec,
) -> torch.Tensor:
    """Exact 3D block-window (`block_grid` / `block_scan`) Refiner SDPA with ZERO `[S, S]` mask allocation."""
    seq_len, h_q, head_dim = q.shape
    assert spec.grid_thw is not None
    token_order, restore, ranges, (nt, nh, nw) = _build_refiner_block_order(
        spec.grid_thw, spec.block_sizes, valid, q.device
    )
    num_vid = int(spec.num_video_tokens)
    num_blocks = len(ranges)
    group = h_q // k.shape[1]

    q_ord = q[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    k_ord = k[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    v_ord = v[:valid].index_select(0, token_order).transpose(0, 1).unsqueeze(0)
    if group > 1:
        k_ord = k_ord.repeat_interleave(group, dim=1)
        v_ord = v_ord.repeat_interleave(group, dim=1)

    out_ord = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    has_non_vid = num_vid < valid
    non_vid_k = k_ord[:, :, num_vid:valid] if has_non_vid else None
    non_vid_v = v_ord[:, :, num_vid:valid] if has_non_vid else None

    if spec.mode == "block_grid":
        rt, rh, rw = (int(spec.block_radii[0]), int(spec.block_radii[1]), int(spec.block_radii[2]))
        for bt in range(nt):
            kt0, kt1 = max(0, bt - rt), min(nt, bt + rt + 1)
            for bh in range(nh):
                kh0, kh1 = max(0, bh - rh), min(nh, bh + rh + 1)
                for bw in range(nw):
                    kw0, kw1 = max(0, bw - rw), min(nw, bw + rw + 1)
                    b_idx = bt * (nh * nw) + bh * nw + bw
                    q0, q1 = ranges[b_idx]
                    k_parts: list[torch.Tensor] = []
                    v_parts: list[torch.Tensor] = []
                    # Consecutive `kw` blocks inside each `(kt, kh)` row are contiguous in block order!
                    for kt in range(kt0, kt1):
                        for kh in range(kh0, kh1):
                            first_b = kt * (nh * nw) + kh * nw + kw0
                            last_b = kt * (nh * nw) + kh * nw + (kw1 - 1)
                            s0, s1 = ranges[first_b][0], ranges[last_b][1]
                            k_parts.append(k_ord[:, :, s0:s1])
                            v_parts.append(v_ord[:, :, s0:s1])
                    if has_non_vid and non_vid_k is not None and non_vid_v is not None:
                        k_parts.append(non_vid_k)
                        v_parts.append(non_vid_v)
                    ki = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
                    vi = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
                    out_ord[q0:q1] = (
                        F.scaled_dot_product_attention(q_ord[:, :, q0:q1], ki, vi).squeeze(0).transpose(0, 1)
                    )
    else:
        # `block_scan` matching SandAI `BlockLocalAttn`
        window_width = min(num_blocks, max(1, int(spec.win_size)))
        left_width = window_width // 2
        for b_idx in range(num_blocks):
            q0, q1 = ranges[b_idx]
            ws = max(0, min(num_blocks - window_width, b_idx - left_width))
            we = ws + window_width
            k0, k1 = ranges[ws][0], ranges[we - 1][1]
            if has_non_vid and non_vid_k is not None and non_vid_v is not None:
                ki = torch.cat([k_ord[:, :, k0:k1], non_vid_k], dim=2)
                vi = torch.cat([v_ord[:, :, k0:k1], non_vid_v], dim=2)
            else:
                ki = k_ord[:, :, k0:k1]
                vi = v_ord[:, :, k0:k1]
            out_ord[q0:q1] = (
                F.scaled_dot_product_attention(q_ord[:, :, q0:q1], ki, vi).squeeze(0).transpose(0, 1)
            )

    if has_non_vid:
        out_ord[num_vid:valid] = (
            F.scaled_dot_product_attention(q_ord[:, :, num_vid:valid], k_ord, v_ord).squeeze(0).transpose(0, 1)
        )

    out_valid = out_ord.index_select(0, restore)
    if valid == seq_len:
        return out_valid
    return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)


def _local_range_attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: int,
    spec: LocalAttnSpec,
) -> torch.Tensor:
    """Exact range-based Refiner local attention via per-frame or 3D-block SDPA with ZERO `[S, S]` mask allocation."""
    seq_len, h_q, head_dim = q.shape
    if valid <= 0:
        return torch.zeros_like(q)
    validate_local_attn_spec(spec, valid)
    if spec.mode in ("block_grid", "block_scan"):
        return _block_window_attention_sdpa(q, k, v, valid, spec)

    num_vid = int(spec.num_video_tokens)
    num_frames = int(spec.num_frames)
    rf = int(spec.frame_receptive_field)
    tpf = num_vid // num_frames
    group = h_q // k.shape[1]

    # Prepare KV in [1, H_q, valid, D] layout for SDPA slicing without quadratic masks.
    kv_k = k[:valid].transpose(0, 1).unsqueeze(0)
    kv_v = v[:valid].transpose(0, 1).unsqueeze(0)
    if group > 1:
        kv_k = kv_k.repeat_interleave(group, dim=1)
        kv_v = kv_v.repeat_interleave(group, dim=1)
    q_all = q[:valid].transpose(0, 1).unsqueeze(0)
    out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)

    has_non_vid = num_vid < valid
    non_vid_k = kv_k[:, :, num_vid:valid] if has_non_vid else None
    non_vid_v = kv_v[:, :, num_vid:valid] if has_non_vid else None

    for i in range(num_frames):
        q0 = i * tpf
        q1 = q0 + tpf
        k0 = max(0, i - rf) * tpf
        k1 = min(num_frames, i + rf + 1) * tpf
        qi = q_all[:, :, q0:q1]
        if has_non_vid and non_vid_k is not None and non_vid_v is not None:
            ki = torch.cat([kv_k[:, :, k0:k1], non_vid_k], dim=2)
            vi = torch.cat([kv_v[:, :, k0:k1], non_vid_v], dim=2)
        else:
            ki = kv_k[:, :, k0:k1]
            vi = kv_v[:, :, k0:k1]
        out_valid[q0:q1] = F.scaled_dot_product_attention(qi, ki, vi).squeeze(0).transpose(0, 1)

    if has_non_vid:
        q_at = q_all[:, :, num_vid:valid]
        out_valid[num_vid:valid] = F.scaled_dot_product_attention(q_at, kv_k, kv_v).squeeze(0).transpose(0, 1)

    if valid == seq_len:
        return out_valid
    return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except Exception:
    _flash_attn_func = None


def _chunked_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
    *,
    q_chunk: int = 512,
    kv_chunk: int = 1024,
) -> torch.Tensor:
    """Memory-bounded online-softmax GQA with exact per-head sink rescaling (CPU & CUDA safe).

    Matches FlashAttention's `out * sigmoid(lse - sink)` identity mathematically without
    requiring compiled `flash_attn` wheels.
    """
    seq_len, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    if valid < 0 or valid > seq_len:
        raise ValueError(f"attention_with_sinks received invalid valid={valid} for seq_len={seq_len}")
    if valid <= 0:
        return torch.zeros_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    group = h_q // h_kv

    out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    sink_vec = None if sinks is None else sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)

    for q0 in range(0, valid, q_chunk):
        q1 = min(q0 + q_chunk, valid)
        qc = q[q0:q1].float().transpose(0, 1)  # [H_q, Q, D]
        m_i = torch.full((h_q, q1 - q0), -float("inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((h_q, q1 - q0), device=q.device, dtype=torch.float32)
        acc = torch.zeros((h_q, q1 - q0, head_dim), device=q.device, dtype=torch.float32)

        for k0 in range(0, valid, kv_chunk):
            k1 = min(k0 + kv_chunk, valid)
            kc = k[k0:k1].float()
            vc = v[k0:k1].float()
            if group > 1:
                kc = kc.repeat_interleave(group, dim=1)
                vc = vc.repeat_interleave(group, dim=1)
            kc = kc.transpose(0, 1)  # [H_q, K, D]
            vc = vc.transpose(0, 1)  # [H_q, K, D]
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale  # [H_q, Q, K]
            block_max = scores.amax(dim=-1)
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vc)
            m_i = m_new
            del kc, vc, scores, block_max, m_new, alpha, p

        lse = m_i + torch.log(l_i.clamp_min(1e-30))  # [H_q, Q]
        o_blk = (acc / l_i.clamp_min(1e-30).unsqueeze(-1)).transpose(0, 1)  # [Q, H_q, D]
        if sink_vec is not None:
            weight = torch.sigmoid(lse.transpose(0, 1) - sink_vec)  # [Q, H_q]
            o_blk = o_blk * weight.unsqueeze(-1)
        out_valid[q0:q1] = o_blk.to(q.dtype)
        del qc, m_i, l_i, acc, lse, o_blk

    if valid == seq_len:
        return out_valid
    pad = torch.zeros((seq_len - valid, h_q, head_dim), device=q.device, dtype=q.dtype)
    return torch.cat([out_valid, pad], dim=0)


def _try_external_flash_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
) -> Optional[torch.Tensor]:
    if (
        _flash_attn_func is None
        or not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or valid <= 0
    ):
        return None
    seq_len, h_q, head_dim = q.shape
    out = lse = out_valid = None
    try:
        if sinks is not None:
            out, lse, _ = _flash_attn_func(
                q[None, :valid],
                k[None, :valid],
                v[None, :valid],
                softmax_scale=head_dim ** -0.5,
                return_attn_probs=True,
            )
            sink_vec = sinks.to(device=q.device, dtype=torch.float32).reshape(1, h_q)
            weight = torch.sigmoid(lse[0, :, :valid].float().T - sink_vec)
            out_valid = (out[0].float() * weight.unsqueeze(-1)).to(q.dtype)
        else:
            out_valid = _flash_attn_func(
                q[None, :valid],
                k[None, :valid],
                v[None, :valid],
                softmax_scale=head_dim ** -0.5,
            )[0]
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)
    except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
        del out, lse, out_valid
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return None


def _try_native_flash_attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> Optional[torch.Tensor]:
    seq_len, h_q, head_dim = q.shape
    if (
        not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or valid <= 0
        or head_dim > 256
        or torch.cuda.get_device_capability(q.device)[0] < 8
        or not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    ):
        return None
    h_kv = k.shape[1]
    group = h_q // h_kv
    scale = head_dim ** -0.5
    sink_vec = sinks.to(device=q.device, dtype=torch.float32)
    k_b = v_b = q_b = fa_res = out_f = lse = out_valid = None
    try:
        k_b = k[:valid].transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_kv, valid, D]
        v_b = v[:valid].transpose(0, 1).unsqueeze(0).contiguous()
        if group == 1:
            q_b = q[:valid].transpose(0, 1).unsqueeze(0).contiguous()
            fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                q_b, k_b, v_b, 0.0, False, False, scale=scale
            )
            out_f, lse = fa_res[0], fa_res[1]
            weight = torch.sigmoid(lse[0, :, :valid].float().transpose(0, 1) - sink_vec.reshape(1, h_q))
            out_valid = (out_f[0].transpose(0, 1).float() * weight.unsqueeze(-1)).to(q.dtype)
        else:
            # Exact zero-KV-expansion GQA: each stride-`group` query slice pairs 1:1 with the `h_kv` K/V heads,
            # saving 1.75+ GiB VRAM on Flagship 482B (`h_q=64, h_kv=8`) with bit-exact FlashAttention-2 math.
            out_valid = torch.empty((valid, h_q, head_dim), device=q.device, dtype=q.dtype)
            for g in range(group):
                q_b = q[:valid, g::group, :].transpose(0, 1).unsqueeze(0).contiguous()  # [1, H_kv, valid, D]
                fa_res = torch.ops.aten._scaled_dot_product_flash_attention(
                    q_b, k_b, v_b, 0.0, False, False, scale=scale
                )
                out_f, lse = fa_res[0], fa_res[1]
                w_g = torch.sigmoid(
                    lse[0, :, :valid].float().transpose(0, 1) - sink_vec[g::group].reshape(1, h_kv)
                )
                out_valid[:, g::group, :] = (out_f[0].transpose(0, 1).float() * w_g.unsqueeze(-1)).to(q.dtype)
                q_b = fa_res = out_f = lse = None
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)
    except (RuntimeError, NotImplementedError, AttributeError, TypeError) as exc:
        del q_b, k_b, v_b, fa_res, out_f, lse, out_valid
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return None


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: Optional[torch.Tensor],
    valid: int,
    *,
    local_attn_spec: Optional[LocalAttnSpec] = None,
) -> torch.Tensor:
    """Compute GQA over `[0..valid)` with optional FP32 per-head sinks or O(1)-memory Refiner local ranges."""
    seq_len, h_q, head_dim = q.shape
    if valid < 0 or valid > seq_len:
        raise ValueError(f"attention_with_sinks received invalid valid={valid} for seq_len={seq_len}")
    if local_attn_spec is not None:
        if sinks is not None:
            raise ValueError("Refiner local range attention does not support attention sinks")
        return _local_range_attention_sdpa(q, k, v, valid, local_attn_spec)
    if valid == 0:
        return torch.zeros_like(q)

    ext_out = _try_external_flash_attention_with_sinks(q, k, v, sinks, valid)
    if ext_out is not None:
        return ext_out

    if sinks is not None:
        nat_out = _try_native_flash_attention_with_sinks(q, k, v, sinks, valid)
        if nat_out is not None:
            return nat_out

    if sinks is None and valid > 0:
        qv = q[:valid].transpose(0, 1).unsqueeze(0)
        kv = k[:valid].transpose(0, 1).unsqueeze(0)
        vv = v[:valid].transpose(0, 1).unsqueeze(0)
        group = h_q // k.shape[1]
        if group > 1:
            try:
                out_valid = F.scaled_dot_product_attention(qv, kv, vv, enable_gqa=True).squeeze(0).transpose(0, 1)
            except TypeError:
                kv = kv.repeat_interleave(group, dim=1)
                vv = vv.repeat_interleave(group, dim=1)
                out_valid = F.scaled_dot_product_attention(qv, kv, vv).squeeze(0).transpose(0, 1)
        else:
            out_valid = F.scaled_dot_product_attention(qv, kv, vv).squeeze(0).transpose(0, 1)
        if valid == seq_len:
            return out_valid
        return torch.cat([out_valid, out_valid.new_zeros(seq_len - valid, h_q, head_dim)], dim=0)

    return _chunked_attention_with_sinks(q, k, v, sinks, valid)


class Magi2Attention(nn.Module):
    """MAGI-2 GQA with sigmoid output gating, per-head sinks, and optional Refiner temporal local-window masking."""

    def __init__(
        self,
        config: Magi2Config,
        num_modality: int,
        *,
        use_local_attn: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        d = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = d
        self.q_size = self.num_heads_q * d
        self.kv_size = self.num_heads_kv * d
        self.use_local_attn = bool(use_local_attn)
        self.frame_receptive_field = int(config.frame_receptive_field)

        wb = config.rms_norm_weight_bias
        self.pre_norm = ModalityRMSNorm(hidden, num_modality, weight_bias=wb)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality, dtype=dtype)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality, dtype=dtype)
        if config.use_attn_sinks:
            self.sinks: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.num_heads_q, dtype=torch.float32))
        else:
            self.register_parameter("sinks", None)
        self.q_norm = ModalityRMSNorm(d, num_modality, out_dtype=torch.float32, weight_bias=wb)
        self.k_norm = ModalityRMSNorm(d, num_modality, out_dtype=torch.float32, weight_bias=wb)

    def forward_before_proj(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
    ) -> torch.Tensor:
        """Compute attention output right before `self.linear_proj` (exact pre-projection activations)."""
        rows = x.shape[0]
        h_q, h_kv, d = self.num_heads_q, self.num_heads_kv, self.head_dim
        x_norm = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x_norm.to(self.linear_g.weight.dtype), ctx.sizes)
        q, k, v = self.linear_qkv(x_norm, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)

        q = apply_rope(self.q_norm(q.reshape(rows, h_q, d), ctx.sizes)[ctx.inv_perm], rope, out_dtype=x.dtype)
        k = apply_rope(self.k_norm(k.reshape(rows, h_kv, d), ctx.sizes)[ctx.inv_perm], rope, out_dtype=x.dtype)
        v = v.reshape(rows, h_kv, d)[ctx.inv_perm]

        if self.use_local_attn:
            if local_attn_spec is None:
                if not allow_unmasked_local:
                    raise ValueError(
                        "Local-attention layer requires a valid `local_attn_spec`; refusing silent fallback to global attention."
                    )
                spec = None
            else:
                validate_local_attn_spec(local_attn_spec, ctx.valid)
                spec = local_attn_spec
        else:
            spec = None
        out = attention_with_sinks(q, k, v, self.sinks, ctx.valid, local_attn_spec=spec)
        gate = torch.sigmoid(g.float()).view(rows, h_q, 1)
        return (out[ctx.perm].float() * gate).reshape(rows, self.q_size).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        *,
        local_attn_spec: Optional[LocalAttnSpec] = None,
        allow_unmasked_local: bool = False,
    ) -> torch.Tensor:
        proj_in = self.forward_before_proj(
            x, rope, ctx, local_attn_spec=local_attn_spec, allow_unmasked_local=allow_unmasked_local
        )
        return self.linear_proj(proj_in, ctx.sizes)
