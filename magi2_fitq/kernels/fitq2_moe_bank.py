# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""FITQ 2.0 3D Expert Bank (`FITQMHLMoEBank`) with head-shared `sign_in` and async double-buffering."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Literal, Optional

import numpy as np
import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..model.mhc import LeasedPinnedBufferPool, PinnedBufferLease, swiglu7_pair
from .triton_grouped_int8 import (
    grouped_int8_gemm,
    grouped_int8_gemm_swiglu7,
    route_head_tokens,
    will_use_triton_grouped_int8,
)

_DECODE_STREAMS_LOCK = threading.Lock()
_DECODE_STREAMS: dict[int, torch.cuda.Stream] = {}
_D2H_STREAMS: dict[int, torch.cuda.Stream] = {}
_MOE_PIN_POOL = LeasedPinnedBufferPool(max_idle_per_key=8)
_MOE_EXEC_STATS_LOCK = threading.Lock()
_MOE_EXEC_STATS: dict[str, int] = {
    "fused_w13_calls": 0,
    "unfused_w13_calls": 0,
    "eager_fallback_calls": 0,
    "last_token_chunk": 0,
}


def get_moe_exec_stats() -> dict[str, int]:
    with _MOE_EXEC_STATS_LOCK:
        return dict(_MOE_EXEC_STATS)


def reset_moe_exec_stats() -> None:
    with _MOE_EXEC_STATS_LOCK:
        for k in _MOE_EXEC_STATS:
            _MOE_EXEC_STATS[k] = 0


def estimate_moe_routed_row_bytes(
    *,
    d_head: int,
    d_expert: int,
    uses_fused_w13_swiglu: bool,
    uses_triton_w13: bool,
    uses_triton_w2: bool,
) -> int:
    """Explicit 3-path activation workspace estimator (Fused INT8+SwiGLU7 / Unfused INT8 / Eager Fallback).

    Measured live peak per routed token-expert row:
      - Fused INT8+SwiGLU7 (no w13 LoRA, SM80+ zero-centre):
          hidden BF16 (I*2) + a2 INT8 (I*1) + y_sorted FP32 (D*4) + small scratch (D*2)
      - Unfused INT8 (w13 LoRA active or non-fused Triton):
          gate_up FP32 (2*I*4) + eager SwiGLU7 temporaries (6*I*4) + hidden (I*2) + a2 (I*1) + y_sorted (D*4)
      - Eager fallback (CPU, non-SM80, or non-zero-centre):
          unfused + FP32 activation/weight dequant scratch
    """
    fallback_extra = 0
    if not uses_triton_w13:
        fallback_extra += (d_head + 2 * d_expert) * 4
    if not uses_triton_w2:
        fallback_extra += (d_expert + d_head) * 4
    if uses_fused_w13_swiglu and uses_triton_w2:
        return (d_expert * 3) + (d_head * 6)
    if uses_fused_w13_swiglu:
        return (d_expert * 3) + (d_head * 4) + fallback_extra
    return (8 * d_expert * 4) + (d_expert * 3) + (d_head * 4) + fallback_extra


def _get_decode_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DECODE_STREAMS_LOCK:
        stream = _DECODE_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _DECODE_STREAMS[dev_idx] = stream
        return stream


def _get_d2h_stream(device: torch.device) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DECODE_STREAMS_LOCK:
        stream = _D2H_STREAMS.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _D2H_STREAMS[dev_idx] = stream
        return stream


@dataclass
class Fitq2HeadWeights:
    """Packed FITQ 2.0 3D weights for one routing head (`E` experts sharing one `sign_in`)."""

    code_w13: str
    unit_w13: float
    rot_in_w13: int
    w13_streams: torch.Tensor  # [E, (2*I)//16, (D//16)*W] int32/uint32
    w13_s_row: torch.Tensor    # [E, 2*I] float32
    w13_sign_in: Optional[torch.Tensor]  # [ceil(D/32)] int32 (head-shared!)

    code_w2: str
    unit_w2: float
    rot_in_w2: int
    w2_streams: torch.Tensor   # [E, D//16, (I//16)*W] int32/uint32
    w2_s_row: torch.Tensor     # [E, D] float32
    w2_sign_in: Optional[torch.Tensor]   # [ceil(I/32)] int32 (head-shared!)

    def to(self, device: torch.device, *, non_blocking: bool = False) -> "Fitq2HeadWeights":
        def _mv(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.to(device=device, non_blocking=non_blocking)

        return Fitq2HeadWeights(
            code_w13=self.code_w13,
            unit_w13=self.unit_w13,
            rot_in_w13=self.rot_in_w13,
            w13_streams=_mv(self.w13_streams),
            w13_s_row=_mv(self.w13_s_row),
            w13_sign_in=_mv(self.w13_sign_in),
            code_w2=self.code_w2,
            unit_w2=self.unit_w2,
            rot_in_w2=self.rot_in_w2,
            w2_streams=_mv(self.w2_streams),
            w2_s_row=_mv(self.w2_s_row),
            w2_sign_in=_mv(self.w2_sign_in),
        )

    def pin_memory(self) -> "Fitq2HeadWeights":
        """Pin host tensors for true asynchronous PCIe DMA on CUDA `non_blocking=True` transfers."""
        def _pin(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None or t.device.type != "cpu" or t.is_pinned():
                return t
            return t.pin_memory()

        return Fitq2HeadWeights(
            code_w13=self.code_w13,
            unit_w13=self.unit_w13,
            rot_in_w13=self.rot_in_w13,
            w13_streams=_pin(self.w13_streams),
            w13_s_row=_pin(self.w13_s_row),
            w13_sign_in=_pin(self.w13_sign_in),
            code_w2=self.code_w2,
            unit_w2=self.unit_w2,
            rot_in_w2=self.rot_in_w2,
            w2_streams=_pin(self.w2_streams),
            w2_s_row=_pin(self.w2_s_row),
            w2_sign_in=_pin(self.w2_sign_in),
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Register CUDA stream ownership on every tensor to prevent allocator reuse races."""
        for t in (
            self.w13_streams,
            self.w13_s_row,
            self.w13_sign_in,
            self.w2_streams,
            self.w2_s_row,
            self.w2_sign_in,
        ):
            if t is not None and t.is_cuda:
                t.record_stream(stream)


def _quantize_act_whole_token_cpu(
    x: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU reference matching `fitq_comfy.cuda_rt.fwht_quant_i8` (whole-token symmetric INT8)."""
    xf = x.float()
    if rot_in > 1:
        sb = None if sign_in is None else sign_in.contiguous().view(torch.uint8)
        xf = interop.hadamard.rotate_in(xf, sb, rot_in, dtype=torch.float32)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-8)
    s_inv = 127.0 / amax
    q = torch.round(xf * s_inv[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    x_scale = amax / 127.0
    sum_a = q.to(torch.int32).sum(dim=-1)
    return q.contiguous(), x_scale.contiguous(), sum_a.contiguous()


def _quantize_act_head(
    x: torch.Tensor,
    sign_in: Optional[torch.Tensor],
    rot_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.is_cuda and interop.cuda_rt.is_v2_inference_runtime_available(x.device):
        sb = None if sign_in is None else sign_in.contiguous().view(torch.uint8)
        return interop.cuda_rt.fwht_quant_i8(x.contiguous(), sb, rot_in, 0)
    return _quantize_act_whole_token_cpu(x, sign_in, rot_in, interop)


def _decode_bank_s8_centered(
    code: str,
    streams_3d: torch.Tensor,
    n_out: int,
    k_in: int,
    interop: FitqInterop,
) -> tuple[torch.Tensor, float, float]:
    """Decode `[E, N/16, (K/16)*W]` FITQ 2.0 packed bank into centered INT8 `[E, N, K]`."""
    spec = interop.spec._spec(code)
    e_cnt = streams_3d.shape[0]
    scale_mult, rem_centre = interop.zero_centre_scale_mult(code)

    if streams_3d.is_cuda and interop.cuda_rt.is_v2_inference_runtime_available(streams_3d.device):
        flat_streams = streams_3d.contiguous().reshape(e_cnt * (n_out // 16), (k_in // 16) * spec.W)
        w_flat = interop.cuda_rt.dequant_s8_centered(spec, flat_streams, e_cnt * n_out, k_in, 0, e_cnt * n_out)
        return w_flat.view(e_cnt, n_out, k_in), scale_mult, rem_centre

    # Bounded expert-by-expert CPU reference decode (avoids 6+ GiB full-bank FP32/INT32 allocation on Flagship!).
    w_s8_cpu = torch.empty((e_cnt, n_out, k_in), dtype=torch.int8)
    n_tiles_h = n_out // 16
    n_tiles_w = k_in // 16
    centre_f = float(spec.centre)
    rem_f = float(rem_centre)
    inv_sm = 1.0 / float(scale_mult)
    for e in range(e_cnt):
        words_e = streams_3d[e].detach().cpu().contiguous().numpy().view(np.uint32)
        tiles_e = interop.spec.decode_tiles(spec, words_e.reshape(-1, spec.W))
        q_u8_e = (
            tiles_e.reshape(n_tiles_h, n_tiles_w, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(n_out, k_in)
        )
        w_f = np.rint((q_u8_e.astype(np.float32) - centre_f + rem_f) * inv_sm)
        w_s8_cpu[e].copy_(torch.from_numpy(np.clip(w_f, -128.0, 127.0).astype(np.int8)))
        del words_e, tiles_e, q_u8_e, w_f
    return w_s8_cpu.to(device=streams_3d.device), scale_mult, rem_centre


def execute_fitq2_head(
    x_h: torch.Tensor,
    head_weights: Fitq2HeadWeights,
    router_weight: torch.Tensor,
    expert_bias: Optional[torch.Tensor],
    *,
    top_k: int,
    route_scale: float,
    score_func: Literal["sigmoid", "softmax"] = "sigmoid",
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    swiglu_bias: float = 1.0,
    max_activation_bytes: Optional[int] = None,
    interop: Optional[FitqInterop] = None,
    predecoded_w13: Optional[tuple[torch.Tensor, float, float]] = None,
    predecoded_w2: Optional[tuple[torch.Tensor, float, float]] = None,
    head_lora: Optional[object] = None,
    gemm_autotune: bool = False,
) -> torch.Tensor:
    """Run one routed MoE head (`x_h [S, D]` -> `[S, D]`) using FITQ 2.0 3D banks & head-shared `sign_in`.

    Decodes `w13_s8` and `w2_s8` at most ONCE per head and chunks token slices using an estimated
    activation workspace budget (`max_activation_bytes`, excluding sequence-dependent `out [S, D]`
    and backend-specific GEMM scratch; minimum chunk size is 1 token).
    """
    interop = interop or get_fitq_interop()
    s_len, d_head = x_h.shape
    if s_len == 0:
        return torch.zeros_like(x_h)
    if head_weights.w13_streams.device != x_h.device:
        head_weights = head_weights.to(x_h.device)
    if router_weight.device != x_h.device:
        router_weight = router_weight.to(x_h.device)
    if expert_bias is not None and expert_bias.device != x_h.device:
        expert_bias = expert_bias.to(x_h.device)
    _, n_w13 = head_weights.w13_s_row.shape
    d_expert = n_w13 // 2

    # 1. Decode w13 and w2 banks ONCE per head so token chunking never re-decodes weights.
    if predecoded_w13 is not None:
        w13_s8, sm13, rc13 = predecoded_w13
    else:
        w13_s8, sm13, rc13 = _decode_bank_s8_centered(
            head_weights.code_w13, head_weights.w13_streams, 2 * d_expert, d_head, interop
        )
    if predecoded_w2 is not None:
        w2_s8, sm2, rc2 = predecoded_w2
    else:
        w2_s8, sm2, rc2 = _decode_bank_s8_centered(
            head_weights.code_w2, head_weights.w2_streams, d_head, d_expert, interop
        )
    raw_eff13 = head_weights.w13_s_row.float() * float(head_weights.unit_w13)
    eff13 = raw_eff13 * float(sm13)
    raw_eff2 = head_weights.w2_s_row.float() * float(head_weights.unit_w2)
    eff2 = raw_eff2 * float(sm2)

    # Explicit 3-path activation workspace estimator (Fused / Unfused / Eager Fallback)
    has_lora_w13_check = bool(head_lora is not None and getattr(head_lora, "has_w13", False))
    uses_fused_w13_swiglu = (
        not has_lora_w13_check
        and x_h.is_cuda
        and will_use_triton_grouped_int8(x_h.device, rem_centre=rc13, n_out=d_expert, k_in=d_head)
    )
    uses_triton_w13 = uses_fused_w13_swiglu or will_use_triton_grouped_int8(
        x_h.device, rem_centre=rc13, n_out=2 * d_expert, k_in=d_head
    )
    uses_triton_w2 = will_use_triton_grouped_int8(x_h.device, rem_centre=rc2, n_out=d_head, k_in=d_expert)
    bytes_per_routed_row = estimate_moe_routed_row_bytes(
        d_head=d_head,
        d_expert=d_expert,
        uses_fused_w13_swiglu=uses_fused_w13_swiglu,
        uses_triton_w13=uses_triton_w13,
        uses_triton_w2=uses_triton_w2,
    )
    bytes_per_token = max(1, top_k * bytes_per_routed_row)
    single_chunk_required = s_len * bytes_per_token
    if max_activation_bytes is None:
        if x_h.is_cuda:
            try:
                free_vram, _ = torch.cuda.mem_get_info(x_h.device)
                budget = min(2 << 30, max(256 << 20, int(free_vram // 4)))
            except RuntimeError:
                budget = 256 << 20
        else:
            budget = 256 << 20
    else:
        # Never reserve more workspace than required to run all `s_len` tokens in a single chunk!
        budget = min(int(max_activation_bytes), max(bytes_per_token, single_chunk_required))
    if budget < bytes_per_token:
        logging.warning(
            "execute_fitq2_head: max_activation_bytes=%d < minimum single-token estimate=%d (triton_w13=%s, triton_w2=%s); using 1-token chunks",
            budget,
            bytes_per_token,
            uses_triton_w13,
            uses_triton_w2,
        )
    token_chunk = min(s_len, max(1, budget // bytes_per_token))
    with _MOE_EXEC_STATS_LOCK:
        _MOE_EXEC_STATS["last_token_chunk"] = int(token_chunk)
        if uses_fused_w13_swiglu:
            _MOE_EXEC_STATS["fused_w13_calls"] += 1
        elif uses_triton_w13:
            _MOE_EXEC_STATS["unfused_w13_calls"] += 1
        else:
            _MOE_EXEC_STATS["eager_fallback_calls"] += 1
    out = torch.empty((s_len, d_head), device=x_h.device, dtype=x_h.dtype)
    hl_dev = None
    has_lora_w13 = False
    has_lora_w2 = False

    try:
        if head_lora is not None and (getattr(head_lora, "has_w13", False) or getattr(head_lora, "has_w2", False)):
            hl_dev = head_lora.to(x_h.device)
            has_lora_w13 = bool(hl_dev.has_w13)
            has_lora_w2 = bool(hl_dev.has_w2)
        for t0 in range(0, s_len, token_chunk):
            t1 = min(t0 + token_chunk, s_len)
            xc = x_h[t0:t1]
            c_len = t1 - t0
            gather_ids, probs_sorted, offsets = route_head_tokens(
                xc,
                router_weight,
                expert_bias,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
            )
            routed_total = c_len * int(top_k)
            if routed_total == 0:
                out[t0:t1].zero_()
                del gather_ids, probs_sorted, offsets
                continue

            # Head-shared activation rotation & INT8 quantization ONCE per token chunk.
            a13_i8, x13_scale, sum_a13 = _quantize_act_head(
                xc, head_weights.w13_sign_in, head_weights.rot_in_w13, interop
            )
            off_list = offsets.tolist() if (has_lora_w13 or has_lora_w2) else None
            if uses_fused_w13_swiglu:
                hidden = grouped_int8_gemm_swiglu7(
                    a13_i8,
                    x13_scale,
                    w13_s8,
                    eff13,
                    gather_ids,
                    offsets,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_bias=swiglu_bias,
                    rem_centre=rc13,
                    sum_a=sum_a13,
                    w_raw_eff_scale=raw_eff13,
                    out_dtype=x_h.dtype,
                    t_total=routed_total,
                    autotune=gemm_autotune,
                )
                del a13_i8, x13_scale, sum_a13
            else:
                gate_up = grouped_int8_gemm(
                    a13_i8,
                    x13_scale,
                    w13_s8,
                    eff13,
                    gather_ids,
                    offsets,
                    rem_centre=rc13,
                    sum_a=sum_a13,
                    w_raw_eff_scale=raw_eff13,
                    out_dtype=torch.float32,
                    t_total=routed_total,
                    autotune=gemm_autotune,
                )
                del a13_i8, x13_scale, sum_a13
                if has_lora_w13:
                    assert hl_dev is not None and off_list is not None
                    hl_dev.apply_w13_inplace(gate_up, xc, gather_ids, off_list)
                g_part, u_part = gate_up.chunk(2, dim=-1)
                hidden = swiglu7_pair(
                    g_part, u_part, alpha=swiglu_alpha, limit=swiglu_limit, bias=swiglu_bias
                ).to(x_h.dtype)
                del gate_up, g_part, u_part

            a2_i8, x2_scale, sum_a2 = _quantize_act_head(
                hidden, head_weights.w2_sign_in, head_weights.rot_in_w2, interop
            )
            if not has_lora_w2:
                del hidden

            y_sorted = grouped_int8_gemm(
                a2_i8,
                x2_scale,
                w2_s8,
                eff2,
                None,
                offsets,
                rem_centre=rc2,
                sum_a=sum_a2,
                w_raw_eff_scale=raw_eff2,
                out_dtype=torch.float32,
                t_total=routed_total,
                autotune=gemm_autotune,
            )
            del a2_i8, x2_scale, sum_a2
            if has_lora_w2:
                assert hl_dev is not None and off_list is not None
                hl_dev.apply_w2_inplace(y_sorted, hidden, off_list)
                del hidden
            chunk_out = torch.zeros((c_len, d_head), device=x_h.device, dtype=torch.float32)
            chunk_out.index_add_(0, gather_ids.long(), y_sorted * probs_sorted[:, None])
            out[t0:t1] = chunk_out.to(x_h.dtype)
            del y_sorted, chunk_out, gather_ids, probs_sorted, offsets
    finally:
        hl_dev = None
        del w13_s8, w2_s8
    return out


class FITQMHLMoEBank:
    """Multi-Head FITQ 2.0 MoE execution engine with optional CUDA async head double-buffering."""

    def __init__(
        self,
        heads: list[Fitq2HeadWeights],
        *,
        head_buffer_slots: int = 2,
        interop: Optional[FitqInterop] = None,
    ) -> None:
        self.heads = heads
        self.head_buffer_slots = max(1, min(2, int(head_buffer_slots)))
        self.interop = interop or get_fitq_interop()

    def forward(
        self,
        x_heads: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: Optional[torch.Tensor],
        *,
        top_k: int,
        route_scale: float,
        score_func: Literal["sigmoid", "softmax"] = "sigmoid",
        route_norm: bool = True,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        swiglu_bias: float = 1.0,
        max_activation_bytes: Optional[int] = None,
        head_loras: Optional[dict[int, object]] = None,
        gemm_autotune: bool = False,
        head_buffer_slots_override: Optional[int] = None,
    ) -> torch.Tensor:
        """Run all `H` independent routing heads (`x_heads [S, H, D]` -> `[S, H, D]`)."""
        s_len, num_heads, d_head = x_heads.shape
        if len(self.heads) != num_heads:
            raise ValueError(f"Expected {num_heads} FITQ2 head banks, got {len(self.heads)}")
        e_cnt = router_weight.shape[0] // num_heads
        rw = router_weight.view(num_heads, e_cnt, d_head)
        eb = None if expert_bias is None else expert_bias.view(num_heads, e_cnt)
        device = x_heads.device
        out = torch.empty_like(x_heads)

        eff_slots = (
            self.head_buffer_slots
            if head_buffer_slots_override is None
            else max(1, min(2, int(head_buffer_slots_override)))
        )
        use_async = False
        if (
            eff_slots >= 2
            and device.type == "cuda"
            and num_heads > 1
            and self.interop.cuda_rt.is_v2_inference_runtime_available(device)
        ):
            with torch.cuda.device(device):
                use_async = not torch.cuda.is_current_stream_capturing()

        if not use_async:
            for h in range(num_heads):
                hw = self.heads[h]
                hw_dev = None
                try:
                    hw_dev = hw if hw.w13_streams.device == device else hw.to(device)
                    out[:, h] = execute_fitq2_head(
                        x_heads[:, h],
                        hw_dev,
                        rw[h],
                        None if eb is None else eb[h],
                        top_k=top_k,
                        route_scale=route_scale,
                        score_func=score_func,
                        route_norm=route_norm,
                        norm_eps=norm_eps,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_limit=swiglu_limit,
                        swiglu_bias=swiglu_bias,
                        max_activation_bytes=max_activation_bytes,
                        interop=self.interop,
                        head_lora=None if head_loras is None else head_loras.get(h),
                        gemm_autotune=gemm_autotune,
                    )
                finally:
                    hw_dev = None
            return out

        with torch.cuda.device(device):
            compute_stream = torch.cuda.current_stream(device)
            dec_stream = _get_decode_stream(device)
            ev_in = torch.cuda.Event()
            ev_in.record(compute_stream)
            dec_stream.wait_event(ev_in)

            stage_w2 = False
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                cached_unused = max(
                    0,
                    int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                )
                h0 = self.heads[0]
                n_w13_0 = int(h0.w13_s_row.shape[1])
                w2_dec_b = int(e_cnt) * d_head * (n_w13_0 // 2)
                stage_w2 = (int(free_b) + cached_unused) >= (w2_dec_b * 3 + (512 << 20))
            except RuntimeError:
                stage_w2 = False

            def _stage_head(h_idx: int):
                hw = self.heads[h_idx]
                with torch.cuda.stream(dec_stream):
                    if hw.w13_streams.device == device:
                        hw_dev = hw
                        hw_dev.record_stream(dec_stream)
                    else:
                        hw_dev = hw.to(device, non_blocking=True)
                    n_w13 = hw_dev.w13_s_row.shape[1]
                    pre_w13 = _decode_bank_s8_centered(
                        hw_dev.code_w13, hw_dev.w13_streams, n_w13, d_head, self.interop
                    )
                    pre_w2 = (
                        _decode_bank_s8_centered(
                            hw_dev.code_w2, hw_dev.w2_streams, d_head, n_w13 // 2, self.interop
                        )
                        if stage_w2
                        else None
                    )
                    ev = torch.cuda.Event()
                    ev.record(dec_stream)
                return hw_dev, pre_w13, pre_w2, ev

            staged = _stage_head(0)
            try:
                for h in range(num_heads):
                    hw_dev, pre_w13, pre_w2, ev = staged
                    staged = None
                    compute_stream.wait_event(ev)
                    hw_dev.record_stream(compute_stream)
                    pre_w13[0].record_stream(compute_stream)
                    if pre_w2 is not None:
                        pre_w2[0].record_stream(compute_stream)
                    if h + 1 < num_heads:
                        staged = _stage_head(h + 1)
                    out[:, h] = execute_fitq2_head(
                        x_heads[:, h],
                        hw_dev,
                        rw[h],
                        None if eb is None else eb[h],
                        top_k=top_k,
                        route_scale=route_scale,
                        score_func=score_func,
                        route_norm=route_norm,
                        norm_eps=norm_eps,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_limit=swiglu_limit,
                        swiglu_bias=swiglu_bias,
                        max_activation_bytes=max_activation_bytes,
                        interop=self.interop,
                        predecoded_w13=pre_w13,
                        predecoded_w2=pre_w2,
                        head_lora=None if head_loras is None else head_loras.get(h),
                        gemm_autotune=gemm_autotune,
                    )
            finally:
                if staged is not None:
                    compute_stream.wait_event(staged[-1])
                compute_stream.wait_stream(dec_stream)
        return out

    def forward_cpu_io_inplace(
        self,
        x_heads_cpu: torch.Tensor,
        router_weight_cpu: torch.Tensor,
        expert_bias_cpu: Optional[torch.Tensor],
        *,
        exec_device: torch.device,
        top_k: int,
        route_scale: float,
        score_func: Literal["sigmoid", "softmax"] = "sigmoid",
        route_norm: bool = True,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        swiglu_bias: float = 1.0,
        max_activation_bytes: int = 256 << 20,
        head_loras: Optional[dict[int, object]] = None,
    ) -> torch.Tensor:
        """Low-VRAM head-by-head execution overwriting CPU `x_heads_cpu [S, H, D]` in-place.

        Automatically enables VRAM-guarded 2-slot async head prefetch/decode (`dec_stream`) when
        `head_buffer_slots >= 2` and live free VRAM comfortably fits the staged next head; otherwise
        falls back to strict 1-head synchronous execution with zero OOM risk.
        """
        s_len, num_heads, d_head = x_heads_cpu.shape
        if len(self.heads) != num_heads:
            raise ValueError(f"Expected {num_heads} FITQ2 head banks, got {len(self.heads)}")
        if s_len == 0:
            return x_heads_cpu
        e_cnt = router_weight_cpu.shape[0] // num_heads
        rw = router_weight_cpu.detach().view(num_heads, e_cnt, d_head)
        eb = None if expert_bias_cpu is None else expert_bias_cpu.detach().view(num_heads, e_cnt)

        use_async = False
        stage_w2 = False
        if (
            self.head_buffer_slots >= 2
            and exec_device.type == "cuda"
            and num_heads > 1
            and self.interop.cuda_rt.is_v2_inference_runtime_available(exec_device)
        ):
            with torch.cuda.device(exec_device):
                if not torch.cuda.is_current_stream_capturing():
                    try:
                        free_vram, _ = torch.cuda.mem_get_info(exec_device)
                        cached_unused = max(
                            0,
                            int(torch.cuda.memory_reserved(exec_device))
                            - int(torch.cuda.memory_allocated(exec_device)),
                        )
                        eff_free_vram = int(free_vram) + cached_unused
                        h0 = self.heads[0]
                        n_w13 = int(h0.w13_s_row.shape[1])
                        d_exp = n_w13 // 2
                        packed_b = int(h0.w13_streams.numel() * h0.w13_streams.element_size()) + int(
                            h0.w2_streams.numel() * h0.w2_streams.element_size()
                        )
                        w13_dec_b = int(e_cnt) * n_w13 * d_head
                        w2_dec_b = int(e_cnt) * d_head * d_exp
                        xh_b = s_len * d_head * int(x_heads_cpu.element_size())
                        # Active head (packed + w13 + w2 + xh + out + workspace) + staged next head (packed + w13 + xh) + 384 MiB cushion
                        est_2slot = (
                            (packed_b + w13_dec_b + w2_dec_b + 2 * xh_b + int(max_activation_bytes))
                            + (packed_b + w13_dec_b + xh_b)
                            + (384 << 20)
                        )
                        use_async = eff_free_vram >= est_2slot
                        stage_w2 = use_async and (eff_free_vram >= est_2slot + w2_dec_b)
                    except RuntimeError:
                        use_async = False
                        stage_w2 = False

        with torch.inference_mode(False), torch.no_grad():
            if not use_async:
                for h in range(num_heads):
                    hw_dev = None
                    xh_dev = None
                    rwh_dev = None
                    ebh_dev = None
                    yh_dev = None
                    try:
                        hw = self.heads[h]
                        hw_dev = hw if hw.w13_streams.device == exec_device else hw.to(exec_device)
                        xh_dev = x_heads_cpu[:, h].contiguous().to(device=exec_device)
                        rwh_dev = rw[h].to(device=exec_device)
                        ebh_dev = None if eb is None else eb[h].to(device=exec_device)
                        yh_dev = execute_fitq2_head(
                            xh_dev,
                            hw_dev,
                            rwh_dev,
                            ebh_dev,
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=int(max_activation_bytes),
                            interop=self.interop,
                            head_lora=None if head_loras is None else head_loras.get(h),
                        )
                        x_heads_cpu[:, h].copy_(yh_dev.to(device="cpu", dtype=x_heads_cpu.dtype))
                    finally:
                        yh_dev = None
                        xh_dev = None
                        rwh_dev = None
                        ebh_dev = None
                        hw_dev = None
                return x_heads_cpu

            with torch.cuda.device(exec_device):
                compute_stream = torch.cuda.current_stream(exec_device)
                dec_stream = _get_decode_stream(exec_device)
                d2h_stream = _get_d2h_stream(exec_device)
                ev_in = torch.cuda.Event()
                ev_in.record(compute_stream)
                dec_stream.wait_event(ev_in)

                dev_tag = exec_device.index if exec_device.index is not None else torch.cuda.current_device()
                xh_leases: list[Optional[PinnedBufferLease]] = [
                    _MOE_PIN_POOL.checkout(
                        (f"cuda:{dev_tag}", "moe_xh", x_heads_cpu.dtype),
                        (s_len, d_head),
                        x_heads_cpu.dtype,
                    )
                    for _ in range(2)
                ]
                yh_leases: list[Optional[PinnedBufferLease]] = [
                    _MOE_PIN_POOL.checkout(
                        (f"cuda:{dev_tag}", "moe_yh", x_heads_cpu.dtype),
                        (s_len, d_head),
                        x_heads_cpu.dtype,
                    )
                    for _ in range(2)
                ]
                xh_pins: list[Optional[torch.Tensor]] = [None if l is None else l.tensor for l in xh_leases]
                yh_pins: list[Optional[torch.Tensor]] = [None if l is None else l.tensor for l in yh_leases]
                use_async_d2h = yh_pins[0] is not None and yh_pins[1] is not None
                xh_ev_done: list[Optional[torch.cuda.Event]] = [None, None]
                pending_d2h: list[Optional[tuple[int, torch.cuda.Event]]] = [None, None]

                def _drain_d2h_slot(slot_i: int) -> None:
                    pend = pending_d2h[slot_i]
                    if pend is not None:
                        prev_h, ev_d = pend
                        ev_d.synchronize()
                        pin_buf = yh_pins[slot_i]
                        assert pin_buf is not None
                        x_heads_cpu[:, prev_h].copy_(pin_buf)
                        pending_d2h[slot_i] = None

                def _stage_head_cpu_io(h_idx: int):
                    slot_x = h_idx & 1
                    hw = self.heads[h_idx]
                    x_pin = xh_pins[slot_x]
                    if x_pin is not None:
                        if xh_ev_done[slot_x] is not None:
                            xh_ev_done[slot_x].synchronize()
                            xh_ev_done[slot_x] = None
                        x_pin.copy_(x_heads_cpu[:, h_idx])
                        xh_src = x_pin
                    else:
                        xh_src = x_heads_cpu[:, h_idx].contiguous()
                    with torch.cuda.stream(dec_stream):
                        if hw.w13_streams.device == exec_device:
                            hw_dev = hw
                            hw_dev.record_stream(dec_stream)
                        else:
                            hw_dev = hw.to(exec_device, non_blocking=True)
                        xh_dev = xh_src.to(device=exec_device, non_blocking=True)
                        if x_pin is not None:
                            ev_xh = torch.cuda.Event()
                            ev_xh.record(dec_stream)
                            xh_ev_done[slot_x] = ev_xh
                        rwh_dev = rw[h_idx].to(device=exec_device, non_blocking=True)
                        ebh_dev = None if eb is None else eb[h_idx].to(device=exec_device, non_blocking=True)
                        n_w13 = hw_dev.w13_s_row.shape[1]
                        pre_w13 = _decode_bank_s8_centered(
                            hw_dev.code_w13, hw_dev.w13_streams, n_w13, d_head, self.interop
                        )
                        pre_w2 = (
                            _decode_bank_s8_centered(
                                hw_dev.code_w2, hw_dev.w2_streams, d_head, n_w13 // 2, self.interop
                            )
                            if stage_w2
                            else None
                        )
                        ev = torch.cuda.Event()
                        ev.record(dec_stream)
                    return hw_dev, xh_dev, rwh_dev, ebh_dev, pre_w13, pre_w2, ev

                staged = None
                had_error = False
                try:
                    staged = _stage_head_cpu_io(0)
                    for h in range(num_heads):
                        hw_dev, xh_dev, rwh_dev, ebh_dev, pre_w13, pre_w2, ev = staged
                        staged = None
                        compute_stream.wait_event(ev)
                        hw_dev.record_stream(compute_stream)
                        xh_dev.record_stream(compute_stream)
                        rwh_dev.record_stream(compute_stream)
                        if ebh_dev is not None:
                            ebh_dev.record_stream(compute_stream)
                        pre_w13[0].record_stream(compute_stream)
                        if pre_w2 is not None:
                            pre_w2[0].record_stream(compute_stream)
                        if h + 1 < num_heads:
                            staged = _stage_head_cpu_io(h + 1)
                        yh_dev = execute_fitq2_head(
                            xh_dev,
                            hw_dev,
                            rwh_dev,
                            ebh_dev,
                            top_k=top_k,
                            route_scale=route_scale,
                            score_func=score_func,
                            route_norm=route_norm,
                            norm_eps=norm_eps,
                            swiglu_alpha=swiglu_alpha,
                            swiglu_limit=swiglu_limit,
                            swiglu_bias=swiglu_bias,
                            max_activation_bytes=int(max_activation_bytes),
                            interop=self.interop,
                            predecoded_w13=pre_w13,
                            predecoded_w2=pre_w2,
                            head_lora=None if head_loras is None else head_loras.get(h),
                        )
                        if use_async_d2h:
                            slot_y = h & 1
                            _drain_d2h_slot(slot_y)
                            ev_comp = torch.cuda.Event()
                            ev_comp.record(compute_stream)
                            with torch.cuda.stream(d2h_stream):
                                d2h_stream.wait_event(ev_comp)
                                yh_dev.record_stream(d2h_stream)
                                pin_out = yh_pins[slot_y]
                                assert pin_out is not None
                                pin_out.copy_(yh_dev, non_blocking=True)
                                ev_d = torch.cuda.Event()
                                ev_d.record(d2h_stream)
                            pending_d2h[slot_y] = (h, ev_d)
                            # Opportunistically drain the other slot if already finished while GPU runs h+1
                            other_slot = slot_y ^ 1
                            if pending_d2h[other_slot] is not None and pending_d2h[other_slot][1].query():
                                _drain_d2h_slot(other_slot)
                        else:
                            x_heads_cpu[:, h].copy_(yh_dev.to(device="cpu", dtype=x_heads_cpu.dtype))
                        del yh_dev, xh_dev, rwh_dev, ebh_dev, hw_dev, pre_w13, pre_w2
                    for slot_i in range(2):
                        _drain_d2h_slot(slot_i)
                except BaseException:
                    had_error = True
                    raise
                finally:
                    sync_errors: list[BaseException] = []
                    if staged is not None:
                        try:
                            compute_stream.wait_event(staged[-1])
                        except BaseException as exc:
                            sync_errors.append(exc)
                        staged = None
                    for ev_xh in xh_ev_done:
                        if ev_xh is not None:
                            try:
                                ev_xh.synchronize()
                            except BaseException as exc:
                                sync_errors.append(exc)
                    for slot_i in range(2):
                        pend = pending_d2h[slot_i]
                        if pend is not None:
                            try:
                                pend[1].synchronize()
                            except BaseException as exc:
                                sync_errors.append(exc)
                            pending_d2h[slot_i] = None
                    if had_error:
                        try:
                            dec_stream.synchronize()
                        except BaseException as exc:
                            sync_errors.append(exc)
                    try:
                        compute_stream.wait_stream(dec_stream)
                    except BaseException as exc:
                        sync_errors.append(exc)
                    try:
                        d2h_stream.synchronize()
                    except BaseException as exc:
                        sync_errors.append(exc)
                    sync_ok = not sync_errors
                    for lease in xh_leases:
                        if lease is not None:
                            lease.release(safe_to_reuse=sync_ok)
                    for lease in yh_leases:
                        if lease is not None:
                            lease.release(safe_to_reuse=sync_ok)
                    # Propagate synchronization failure ONLY when the body succeeded so we never mask the original exception!
                    if sync_errors and not had_error:
                        raise sync_errors[0]
        return x_heads_cpu
