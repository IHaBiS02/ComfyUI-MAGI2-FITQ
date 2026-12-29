# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Multi-Head Latent MoE module supporting Dense BF16, Resident FITQ2, and NVMe-Streamed FITQ2."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from ..config import Magi2Config
from ..kernels.fitq2_moe_bank import FITQMHLMoEBank
from ..kernels.triton_grouped_int8 import route_head_tokens
from .mhc import (
    NUM_MODALITY,
    ForwardContext,
    GroupedLinear,
    ModalityRMSNorm,
    swiglu7,
    swiglu7_pair,
)


class Magi2DenseMLP(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.swiglu_layout = config.swiglu_layout
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias
        self.pre_norm = ModalityRMSNorm(
            config.hidden_size, num_modality, weight_bias=config.rms_norm_weight_bias
        )
        self.gate_up_proj = GroupedLinear(
            config.hidden_size, 2 * config.intermediate_size, num_modality, dtype=dtype
        )
        self.down_proj = GroupedLinear(
            config.intermediate_size, config.hidden_size, num_modality, dtype=dtype
        )

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x_norm = self.pre_norm(x, ctx.sizes)
        h = swiglu7(
            self.gate_up_proj(x_norm, ctx.sizes),
            layout=self.swiglu_layout,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
            bias=self.swiglu_bias,
            out_dtype=x.dtype,
        )
        return self.down_proj(h, ctx.sizes)


class MultiHeadMoE(nn.Module):
    """Routed Multi-Head Latent MoE (`H` independent routing heads × `E` experts/head).

    Routed expert weights may be supplied in three ways:
      1. Attached `self._fitq2_bank` (`FITQMHLMoEBank`) — resident FITQ 2.0 execution.
      2. Attached `self._layer_streamer` (with `acquire_layer(layer_idx)`) — NVMe-streamed FITQ 2.0.
      3. Dense `self.W_gate_up` `[H*E, 2*I, D]` & `self.W_down` `[H*E, D, I]` — exact BF16/FP32 reference.
    """

    def __init__(
        self,
        config: Magi2Config,
        layer_idx: int,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        moe = config.moe
        self.layer_idx = layer_idx
        self.num_heads = moe.num_heads
        self.num_experts = moe.num_experts
        self.top_k = moe.top_k
        self.route_scale = moe.route_scale
        self.score_func = moe.score_func
        self.route_norm = moe.route_norm
        self.norm_eps = moe.norm_eps
        self.d_head = config.moe_d_head
        self.d_expert = moe.expert_intermediate_size
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias

        total_e = self.num_heads * self.num_experts
        self.router = nn.Module()
        rw = torch.empty(total_e, self.d_head, dtype=torch.float32)
        if rw.device.type != "meta":
            nn.init.normal_(rw, mean=0.0, std=0.02)
        self.router.weight = nn.Parameter(rw)
        self.router.register_buffer("expert_bias", torch.zeros(total_e, dtype=torch.float32))

        if allocate_dense_experts:
            w13 = torch.empty(total_e, 2 * self.d_expert, self.d_head, dtype=dtype)
            w2 = torch.empty(total_e, self.d_head, self.d_expert, dtype=dtype)
            if w13.device.type != "meta":
                nn.init.normal_(w13, mean=0.0, std=0.02)
                nn.init.normal_(w2, mean=0.0, std=0.02)
            self.W_gate_up: Optional[nn.Parameter] = nn.Parameter(w13)
            self.W_down: Optional[nn.Parameter] = nn.Parameter(w2)
        else:
            self.register_parameter("W_gate_up", None)
            self.register_parameter("W_down", None)

        self._fitq2_bank: Optional[FITQMHLMoEBank] = None
        self._layer_streamer: Optional[Any] = None

    def attach_fitq2_bank(self, bank: FITQMHLMoEBank) -> None:
        """Bind a resident FITQ 2.0 3D expert bank and release any dense expert weights."""
        self._fitq2_bank = bank
        self._layer_streamer = None
        self.register_parameter("W_gate_up", None)
        self.register_parameter("W_down", None)

    def attach_streamer(self, streamer: Any) -> None:
        """Bind an NVMe/RAM layer streamer (implements `acquire_layer(layer_idx)` context manager)."""
        self._layer_streamer = streamer
        self._fitq2_bank = None
        self.register_parameter("W_gate_up", None)
        self.register_parameter("W_down", None)

    def _forward_dense(self, x_heads: torch.Tensor) -> torch.Tensor:
        if self.W_gate_up is None or self.W_down is None:
            raise RuntimeError(
                f"Layer {self.layer_idx} MultiHeadMoE has neither dense weights, FITQ2 bank, nor streamer attached"
            )
        s_len, h_cnt, d = x_heads.shape
        e_cnt = self.num_experts
        rw = self.router.weight.view(h_cnt, e_cnt, d)
        eb = self.router.expert_bias.view(h_cnt, e_cnt)
        out = torch.zeros((s_len, h_cnt, d), device=x_heads.device, dtype=torch.float32)

        for h in range(h_cnt):
            x_h = x_heads[:, h]
            gather_ids, probs_sorted, offsets = route_head_tokens(
                x_h,
                rw[h],
                eb[h],
                top_k=self.top_k,
                route_scale=self.route_scale,
                score_func=self.score_func,
                route_norm=self.route_norm,
                norm_eps=self.norm_eps,
            )
            if int(offsets[-1].item()) == 0:
                continue
            counts = offsets.diff().tolist()
            off_list = offsets.tolist()
            x_sorted = x_h.index_select(0, gather_ids.long())
            y_sorted = torch.empty((x_sorted.shape[0], d), device=x_heads.device, dtype=torch.float32)
            base_e = h * e_cnt
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                st, en = off_list[e], off_list[e + 1]
                rows = x_sorted[st:en]
                w13 = self.W_gate_up[base_e + e].to(device=x_heads.device, dtype=rows.dtype)
                w2 = self.W_down[base_e + e].to(device=x_heads.device, dtype=rows.dtype)
                gu = torch.matmul(rows, w13.t())
                g_part, u_part = gu.chunk(2, dim=-1)
                act = swiglu7_pair(
                    g_part, u_part, alpha=self.swiglu_alpha, limit=self.swiglu_limit, bias=self.swiglu_bias
                ).to(rows.dtype)
                y_sorted[st:en] = torch.matmul(act, w2.t()).float()
            out[:, h].index_add_(0, gather_ids.long(), y_sorted * probs_sorted[:, None])
        return out.to(x_heads.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s_len = x.shape[0]
        x_heads = x.view(s_len, self.num_heads, self.d_head)
        if self._layer_streamer is not None:
            with self._layer_streamer.acquire_layer(self.layer_idx) as bank:
                out = bank.forward(
                    x_heads,
                    self.router.weight,
                    self.router.expert_bias,
                    top_k=self.top_k,
                    route_scale=self.route_scale,
                    score_func=self.score_func,
                    route_norm=self.route_norm,
                    norm_eps=self.norm_eps,
                    swiglu_alpha=self.swiglu_alpha,
                    swiglu_limit=self.swiglu_limit,
                    swiglu_bias=self.swiglu_bias,
                )
        elif self._fitq2_bank is not None:
            out = self._fitq2_bank.forward(
                x_heads,
                self.router.weight,
                self.router.expert_bias,
                top_k=self.top_k,
                route_scale=self.route_scale,
                score_func=self.score_func,
                route_norm=self.route_norm,
                norm_eps=self.norm_eps,
                swiglu_alpha=self.swiglu_alpha,
                swiglu_limit=self.swiglu_limit,
                swiglu_bias=self.swiglu_bias,
            )
        else:
            out = self._forward_dense(x_heads)
        return out.reshape(s_len, self.num_heads * self.d_head)


class Magi2MoELayer(nn.Module):
    """Full MoE MLP block: `split_linear -> MultiHeadMoE -> merge_linear` + shared + modality-specific experts."""

    def __init__(
        self,
        config: Magi2Config,
        layer_idx: int,
        *,
        allocate_dense_experts: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        moe = config.moe
        mid = config.moe_input_width
        self.swiglu_layout = config.swiglu_layout
        self.swiglu_alpha = config.swiglu_alpha
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_bias = config.swiglu_bias

        self.pre_norm = ModalityRMSNorm(
            hidden, NUM_MODALITY, weight_bias=config.rms_norm_weight_bias
        )
        self.split_linear = GroupedLinear(hidden, mid, num_modality=1, dtype=dtype)
        self.merge_linear = GroupedLinear(mid, hidden, num_modality=1, dtype=dtype)
        self.moe_mlp = MultiHeadMoE(
            config, layer_idx, allocate_dense_experts=allocate_dense_experts, dtype=dtype
        )

        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared, num_modality=1, dtype=dtype)
        self.shared_down_proj = GroupedLinear(shared, hidden, num_modality=1, dtype=dtype)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, num_modality=NUM_MODALITY, dtype=dtype)
        self.modality_down_proj = GroupedLinear(specific, hidden, num_modality=NUM_MODALITY, dtype=dtype)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x_norm = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x_norm)))
        shared_act = swiglu7(
            self.shared_gate_up_proj(x_norm),
            layout=self.swiglu_layout,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
            bias=self.swiglu_bias,
            out_dtype=x.dtype,
        )
        shared = self.shared_down_proj(shared_act)
        spec_act = swiglu7(
            self.modality_gate_up_proj(x_norm, ctx.sizes),
            layout=self.swiglu_layout,
            alpha=self.swiglu_alpha,
            limit=self.swiglu_limit,
            bias=self.swiglu_bias,
            out_dtype=x.dtype,
        )
        specific = self.modality_down_proj(spec_act, ctx.sizes)
        return routed + (shared + specific)
