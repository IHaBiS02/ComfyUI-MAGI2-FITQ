# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Single-process Head-Parallel Multi-GPU execution engine for MAGI-2 Multi-Head Latent MoE.

Exploits MAGI-2's 16 strictly independent MoE routing heads (`x_heads[:, h] -> y_heads[:, h]` with
zero inter-head communication inside the MoE block) to scale single-clip MoE compute, INT8 weight
decoding, and static packed GPU weight residency linearly across `G` GPUs inside a single ComfyUI
or Python process (no `torchrun` or NCCL required):

  - Single-GPU / 4 GB `LEGACY_POLICY`: never instantiated (`executor=None`), zero threads, zero overhead.
  - Multi-GPU (`G >= 2`): persistent `ThreadPoolExecutor(max_workers=G)` + per-GPU CUDA streams.
    Each GPU runs the full `FITQMHLMoEBank` pipeline (async `w13`/`w2` pre-decode, fused Triton
    INT8+SwiGLU7, per-GPU autotune, and LoRA adapters) concurrently on its disjoint head shard!
  - Works seamlessly with BOTH GPU-resident activations (`forward`) AND CPU-offloaded activations
    (`forward_cpu_io_inplace`), and consumes zero-copy `ShardedFITQ2LayerBank` entries from
    `MultiGPUHeadCache` when a layer is already cached across the GPUs.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import threading
from typing import Literal, Mapping, Optional, Sequence

import torch

from ..fitq_interop import FitqInterop, get_fitq_interop
from ..runtime_policy import HeadShardPlan
from .fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights


@dataclass
class ShardedFITQ2LayerBank:
    """Complete MoE layer whose packed `Fitq2HeadWeights` reside pre-sharded across `plan.devices`."""

    plan: HeadShardPlan
    shard_heads: dict[int, list[Fitq2HeadWeights]]  # shard_idx -> ordered heads on plan.devices[shard_idx]
    head_buffer_slots: int = 2
    interop: Optional[FitqInterop] = None

    def get_shard_bank(self, shard_idx: int) -> FITQMHLMoEBank:
        return FITQMHLMoEBank(
            self.shard_heads[shard_idx],
            head_buffer_slots=self.head_buffer_slots,
            interop=self.interop,
        )


def _remap_head_loras(
    head_loras: Optional[Mapping[int, object]],
    head_ids: tuple[int, ...],
) -> Optional[dict[int, object]]:
    """Remap global head indices `h in head_ids` to shard-local `0..len(head_ids)-1`."""
    if not head_loras:
        return None
    remapped: dict[int, object] = {}
    for local_idx, global_h in enumerate(head_ids):
        adapter = head_loras.get(global_h)
        if adapter is not None:
            remapped[local_idx] = adapter
    return remapped or None


def _is_contiguous_range(ids: tuple[int, ...]) -> bool:
    if not ids:
        return True
    start = ids[0]
    return all(ids[i] == start + i for i in range(len(ids)))


class HeadParallelMoEExecutor:
    """Persistent single-process multi-GPU Head-Parallel MoE executor."""

    def __init__(
        self,
        plan: HeadShardPlan,
        *,
        primary_device: torch.device,
        worker_workspace_bytes: Optional[Sequence[Optional[int]]] = None,
        interop: Optional[FitqInterop] = None,
    ) -> None:
        self.plan = plan
        self.primary_device = torch.device(primary_device)
        if self.primary_device.type == "cuda" and self.primary_device.index is None:
            self.primary_device = torch.device("cuda", torch.cuda.current_device())
        self.interop = interop or get_fitq_interop()
        self.worker_workspace_bytes: tuple[Optional[int], ...] = (
            tuple(worker_workspace_bytes)
            if worker_workspace_bytes is not None
            else tuple(None for _ in range(plan.num_shards))
        )
        if len(self.worker_workspace_bytes) != plan.num_shards:
            raise ValueError(
                f"worker_workspace_bytes length {len(self.worker_workspace_bytes)} != num_shards {plan.num_shards}"
            )

        self._lock = threading.Lock()
        self._closed = False
        self._pool: Optional[ThreadPoolExecutor] = None
        self._worker_streams: dict[int, torch.cuda.Stream] = {}
        self.stats: dict[str, int] = {
            "forward_calls": 0,
            "cpu_io_calls": 0,
            "parallel_heads_executed": 0,
            "scatter_bytes": 0,
            "gather_bytes": 0,
            "sharded_cache_calls": 0,
            "fallback_single_calls": 0,
        }

        if plan.is_multi_shard:
            # Sequentially warm FITQ CUDA runtime checks per unique CUDA device BEFORE spawning worker
            # threads so first-time cubin builds never race across threads!
            seen_cuda: set[int] = set()
            for shard_idx, dev in enumerate(plan.devices):
                if dev.type == "cuda":
                    dev_i = int(dev.index if dev.index is not None else torch.cuda.current_device())
                    if dev_i not in seen_cuda:
                        seen_cuda.add(dev_i)
                        with torch.cuda.device(dev):
                            self.interop.cuda_rt.is_v2_inference_runtime_available(dev)
                    self._worker_streams[shard_idx] = torch.cuda.Stream(device=dev)
            self._pool = ThreadPoolExecutor(
                max_workers=plan.num_shards,
                thread_name_prefix="magi2-moe-hp",
            )

    @property
    def devices(self) -> tuple[torch.device, ...]:
        return self.plan.devices

    @property
    def is_active(self) -> bool:
        return not self._closed and self.plan.is_multi_shard and self._pool is not None

    def empty_all_cuda_caches(self) -> None:
        seen: set[int] = set()
        for dev in self.plan.devices:
            if dev.type == "cuda":
                idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
                if idx not in seen:
                    seen.add(idx)
                    try:
                        with torch.cuda.device(dev):
                            torch.cuda.empty_cache()
                    except RuntimeError:
                        pass

    def _resolve_shard_bank(
        self,
        bank: FITQMHLMoEBank | ShardedFITQ2LayerBank,
        shard_idx: int,
        head_ids: tuple[int, ...],
    ) -> FITQMHLMoEBank:
        if isinstance(bank, ShardedFITQ2LayerBank):
            return bank.get_shard_bank(shard_idx)
        return FITQMHLMoEBank(
            [bank.heads[h] for h in head_ids],
            head_buffer_slots=bank.head_buffer_slots,
            interop=bank.interop or self.interop,
        )

    def _resolve_shard_workspace(
        self,
        shard_idx: int,
        dev: torch.device,
        max_activation_bytes: Optional[int],
    ) -> Optional[int]:
        if dev == self.primary_device:
            return max_activation_bytes
        if max_activation_bytes is None:
            # Respect explicit OOM fallback (None) on every device!
            return None
        w_ws = self.worker_workspace_bytes[shard_idx]
        return w_ws if w_ws is not None else max_activation_bytes

    def forward(
        self,
        bank: FITQMHLMoEBank | ShardedFITQ2LayerBank,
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
        head_loras: Optional[Mapping[int, object]] = None,
        gemm_autotune: bool = False,
    ) -> torch.Tensor:
        """Execute all `H` independent MoE heads concurrently across `self.plan.devices`."""
        s_len, num_heads, d_head = x_heads.shape
        if num_heads != self.plan.num_heads:
            raise ValueError(
                f"HeadParallelMoEExecutor expected num_heads={self.plan.num_heads}, got {num_heads}"
            )
        if s_len == 0:
            return torch.empty_like(x_heads)

        primary = x_heads.device
        is_capturing = False
        if primary.type == "cuda":
            with torch.cuda.device(primary):
                is_capturing = torch.cuda.is_current_stream_capturing()

        if (not self.is_active) or is_capturing:
            with self._lock:
                self.stats["fallback_single_calls"] += 1
            if isinstance(bank, ShardedFITQ2LayerBank):
                flat_heads: list[Optional[Fitq2HeadWeights]] = [None] * num_heads
                for s_idx, h_ids in enumerate(self.plan.head_indices_per_device):
                    for l_i, g_h in enumerate(h_ids):
                        flat_heads[g_h] = bank.shard_heads[s_idx][l_i]
                single_bank = FITQMHLMoEBank(
                    [h for h in flat_heads if h is not None],
                    head_buffer_slots=bank.head_buffer_slots,
                    interop=bank.interop or self.interop,
                )
            else:
                single_bank = bank
            return single_bank.forward(
                x_heads,
                router_weight,
                expert_bias,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_bias=swiglu_bias,
                max_activation_bytes=max_activation_bytes,
                head_loras=dict(head_loras) if head_loras else None,
                gemm_autotune=gemm_autotune,
            )

        assert self._pool is not None
        e_cnt = router_weight.shape[0] // num_heads
        rw = router_weight.view(num_heads, e_cnt, d_head)
        eb = None if expert_bias is None else expert_bias.view(num_heads, e_cnt)
        out = torch.empty_like(x_heads)
        is_sharded = isinstance(bank, ShardedFITQ2LayerBank)

        # Prepare contiguous per-shard slices on primary_stream BEFORE spawning worker transfers so
        # every worker reads packed contiguous payloads with zero strided peer copies.
        primary_stream: Optional[torch.cuda.Stream] = None
        ev_input_ready: Optional[torch.cuda.Event] = None
        x_slices: list[torch.Tensor] = []
        rw_slices: list[torch.Tensor] = []
        eb_slices: list[Optional[torch.Tensor]] = []
        scatter_b = 0

        if primary.type == "cuda":
            with torch.cuda.device(primary):
                primary_stream = torch.cuda.current_stream(primary)
                for h_ids in self.plan.head_indices_per_device:
                    if _is_contiguous_range(h_ids):
                        h0, h1 = h_ids[0], h_ids[-1] + 1
                        xs = x_heads[:, h0:h1, :].contiguous()
                        rws = rw[h0:h1].contiguous()
                        ebs = None if eb is None else eb[h0:h1].contiguous()
                    else:
                        idx_t = torch.tensor(h_ids, device=primary, dtype=torch.long)
                        xs = x_heads.index_select(1, idx_t).contiguous()
                        rws = rw.index_select(0, idx_t).contiguous()
                        ebs = None if eb is None else eb.index_select(0, idx_t).contiguous()
                    x_slices.append(xs)
                    rw_slices.append(rws)
                    eb_slices.append(ebs)
                ev_input_ready = torch.cuda.Event()
                ev_input_ready.record(primary_stream)
        else:
            for h_ids in self.plan.head_indices_per_device:
                if _is_contiguous_range(h_ids):
                    h0, h1 = h_ids[0], h_ids[-1] + 1
                    xs = x_heads[:, h0:h1, :].contiguous()
                    rws = rw[h0:h1].contiguous()
                    ebs = None if eb is None else eb[h0:h1].contiguous()
                else:
                    idx_t = torch.tensor(h_ids, device=primary, dtype=torch.long)
                    xs = x_heads.index_select(1, idx_t).contiguous()
                    rws = rw.index_select(0, idx_t).contiguous()
                    ebs = None if eb is None else eb.index_select(0, idx_t).contiguous()
                x_slices.append(xs)
                rw_slices.append(rws)
                eb_slices.append(ebs)

        def _run_shard(
            shard_idx: int,
        ) -> tuple[int, torch.Tensor, Optional[torch.cuda.Event], Optional[torch.cuda.Event], int]:
            dev_g = self.plan.devices[shard_idx]
            h_ids = self.plan.head_indices_per_device[shard_idx]
            sub_bank = self._resolve_shard_bank(bank, shard_idx, h_ids)
            sub_loras = _remap_head_loras(head_loras, h_ids)
            ws_g = self._resolve_shard_workspace(shard_idx, dev_g, max_activation_bytes)
            xs_src = x_slices[shard_idx]
            rw_src = rw_slices[shard_idx]
            eb_src = eb_slices[shard_idx]
            n_h = len(h_ids)
            transferred = (
                int(xs_src.numel() * xs_src.element_size())
                + int(rw_src.numel() * rw_src.element_size())
                + (0 if eb_src is None else int(eb_src.numel() * eb_src.element_size()))
                if dev_g != primary
                else 0
            )

            with torch.inference_mode(False), torch.no_grad():
                if dev_g.type == "cuda":
                    w_stream = self._worker_streams[shard_idx]
                    with torch.cuda.device(dev_g):
                        if ev_input_ready is not None:
                            w_stream.wait_event(ev_input_ready)
                        with torch.cuda.stream(w_stream):
                            if xs_src.device == dev_g:
                                x_g = xs_src
                                x_g.record_stream(w_stream)
                            else:
                                x_g = xs_src.to(device=dev_g, non_blocking=True)
                            if rw_src.device == dev_g:
                                rw_g = rw_src
                                rw_g.record_stream(w_stream)
                            else:
                                rw_g = rw_src.to(device=dev_g, non_blocking=True)
                            if eb_src is None:
                                eb_g = None
                            elif eb_src.device == dev_g:
                                eb_g = eb_src
                                eb_g.record_stream(w_stream)
                            else:
                                eb_g = eb_src.to(device=dev_g, non_blocking=True)
                            ev_h2d = torch.cuda.Event()
                            ev_h2d.record(w_stream)

                            y_g = sub_bank.forward(
                                x_g,
                                rw_g.reshape(n_h * e_cnt, d_head),
                                None if eb_g is None else eb_g.reshape(n_h * e_cnt),
                                top_k=top_k,
                                route_scale=route_scale,
                                score_func=score_func,
                                route_norm=route_norm,
                                norm_eps=norm_eps,
                                swiglu_alpha=swiglu_alpha,
                                swiglu_limit=swiglu_limit,
                                swiglu_bias=swiglu_bias,
                                max_activation_bytes=ws_g,
                                head_loras=sub_loras,
                                gemm_autotune=gemm_autotune,
                            )
                            ev_y = torch.cuda.Event()
                            ev_y.record(w_stream)
                    return shard_idx, y_g, ev_h2d, ev_y, transferred

                # CPU / non-CUDA worker path (also enables deterministic multi-shard CPU parity tests)
                x_g = xs_src if xs_src.device == dev_g else xs_src.to(device=dev_g)
                rw_g = rw_src if rw_src.device == dev_g else rw_src.to(device=dev_g)
                eb_g = None if eb_src is None else (eb_src if eb_src.device == dev_g else eb_src.to(device=dev_g))
                y_g = sub_bank.forward(
                    x_g,
                    rw_g.reshape(n_h * e_cnt, d_head),
                    None if eb_g is None else eb_g.reshape(n_h * e_cnt),
                    top_k=top_k,
                    route_scale=route_scale,
                    score_func=score_func,
                    route_norm=route_norm,
                    norm_eps=norm_eps,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_limit=swiglu_limit,
                    swiglu_bias=swiglu_bias,
                    max_activation_bytes=ws_g,
                    head_loras=sub_loras,
                    gemm_autotune=gemm_autotune,
                )
                return shard_idx, y_g, None, None, transferred

        futures: list[Future] = [self._pool.submit(_run_shard, s_i) for s_i in range(self.plan.num_shards)]
        results: list[tuple[int, torch.Tensor, Optional[torch.cuda.Event], Optional[torch.cuda.Event], int]] = []
        first_exc: Optional[BaseException] = None
        for fut in futures:
            try:
                results.append(fut.result())
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            # Ensure primary stream waits for any in-flight reads before releasing x_slices on error!
            if primary_stream is not None:
                with torch.cuda.device(primary):
                    for _, _, ev_h2d, ev_y, _ in results:
                        if ev_h2d is not None:
                            primary_stream.wait_event(ev_h2d)
                        if ev_y is not None:
                            primary_stream.wait_event(ev_y)
            raise first_exc

        gather_b = 0
        for shard_idx, y_g, ev_h2d, ev_y, tr_b in results:
            scatter_b += tr_b
            h_ids = self.plan.head_indices_per_device[shard_idx]
            dev_g = self.plan.devices[shard_idx]
            if dev_g != primary:
                gather_b += int(y_g.numel() * y_g.element_size())

            if primary_stream is not None:
                with torch.cuda.device(primary):
                    if ev_h2d is not None:
                        primary_stream.wait_event(ev_h2d)
                    if ev_y is not None:
                        primary_stream.wait_event(ev_y)
                    if _is_contiguous_range(h_ids):
                        h0, h1 = h_ids[0], h_ids[-1] + 1
                        out[:, h0:h1, :].copy_(y_g, non_blocking=(dev_g.type == "cuda"))
                    else:
                        idx_t = torch.tensor(h_ids, device=primary, dtype=torch.long)
                        y_p = y_g if y_g.device == primary else y_g.to(device=primary, non_blocking=True)
                        out.index_copy_(1, idx_t, y_p)
                        del y_p
                    ev_gather_done = torch.cuda.Event()
                    ev_gather_done.record(primary_stream)
                # Stream-ordered allocator safety: prevent dev_g caching allocator from reusing y_g
                # until primary_stream finishes copying y_g!
                if dev_g.type == "cuda":
                    w_stream = self._worker_streams[shard_idx]
                    with torch.cuda.device(dev_g):
                        w_stream.wait_event(ev_gather_done)
                        y_g.record_stream(w_stream)
            else:
                y_p = y_g if y_g.device == primary else y_g.to(device=primary)
                if _is_contiguous_range(h_ids):
                    h0, h1 = h_ids[0], h_ids[-1] + 1
                    out[:, h0:h1, :].copy_(y_p)
                else:
                    idx_t = torch.tensor(h_ids, device=primary, dtype=torch.long)
                    out.index_copy_(1, idx_t, y_p)
                del y_p

        # Release references AFTER stream wait events are recorded on primary_stream / worker_streams.
        results.clear()
        x_slices.clear()
        rw_slices.clear()
        eb_slices.clear()

        with self._lock:
            self.stats["forward_calls"] += 1
            self.stats["parallel_heads_executed"] += num_heads
            self.stats["scatter_bytes"] += scatter_b
            self.stats["gather_bytes"] += gather_b
            if is_sharded:
                self.stats["sharded_cache_calls"] += 1
        return out

    def forward_cpu_io_inplace(
        self,
        bank: FITQMHLMoEBank | ShardedFITQ2LayerBank,
        x_heads_cpu: torch.Tensor,
        router_weight_cpu: torch.Tensor,
        expert_bias_cpu: Optional[torch.Tensor],
        *,
        top_k: int,
        route_scale: float,
        score_func: Literal["sigmoid", "softmax"] = "sigmoid",
        route_norm: bool = True,
        norm_eps: float = 1e-12,
        swiglu_alpha: float = 1.702,
        swiglu_limit: float = 7.0,
        swiglu_bias: float = 1.0,
        max_activation_bytes: int = 256 << 20,
        head_loras: Optional[Mapping[int, object]] = None,
    ) -> torch.Tensor:
        """Execute CPU-activation-offloaded MoE concurrently across `self.plan.devices`, overwriting `x_heads_cpu`."""
        s_len, num_heads, d_head = x_heads_cpu.shape
        if num_heads != self.plan.num_heads:
            raise ValueError(
                f"HeadParallelMoEExecutor expected num_heads={self.plan.num_heads}, got {num_heads}"
            )
        if s_len == 0:
            return x_heads_cpu
        if not self.is_active:
            with self._lock:
                self.stats["fallback_single_calls"] += 1
            if isinstance(bank, ShardedFITQ2LayerBank):
                flat_heads: list[Optional[Fitq2HeadWeights]] = [None] * num_heads
                for s_idx, h_ids in enumerate(self.plan.head_indices_per_device):
                    for l_i, g_h in enumerate(h_ids):
                        flat_heads[g_h] = bank.shard_heads[s_idx][l_i]
                single_bank = FITQMHLMoEBank(
                    [h for h in flat_heads if h is not None],
                    head_buffer_slots=bank.head_buffer_slots,
                    interop=bank.interop or self.interop,
                )
            else:
                single_bank = bank
            return single_bank.forward_cpu_io_inplace(
                x_heads_cpu,
                router_weight_cpu,
                expert_bias_cpu,
                exec_device=self.primary_device,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_bias=swiglu_bias,
                max_activation_bytes=max_activation_bytes,
                head_loras=dict(head_loras) if head_loras else None,
            )

        assert self._pool is not None
        e_cnt = router_weight_cpu.shape[0] // num_heads
        rw = router_weight_cpu.detach().view(num_heads, e_cnt, d_head)
        eb = None if expert_bias_cpu is None else expert_bias_cpu.detach().view(num_heads, e_cnt)

        def _run_cpu_shard(shard_idx: int) -> tuple[int, torch.Tensor]:
            dev_g = self.plan.devices[shard_idx]
            h_ids = self.plan.head_indices_per_device[shard_idx]
            n_h = len(h_ids)
            sub_bank = self._resolve_shard_bank(bank, shard_idx, h_ids)
            sub_loras = _remap_head_loras(head_loras, h_ids)
            if _is_contiguous_range(h_ids):
                h0, h1 = h_ids[0], h_ids[-1] + 1
                x_shard = x_heads_cpu[:, h0:h1, :].contiguous()
                rw_shard = rw[h0:h1].reshape(n_h * e_cnt, d_head).contiguous()
                eb_shard = None if eb is None else eb[h0:h1].reshape(n_h * e_cnt).contiguous()
            else:
                idx_t = torch.tensor(h_ids, dtype=torch.long)
                x_shard = x_heads_cpu.index_select(1, idx_t).contiguous()
                rw_shard = rw.index_select(0, idx_t).reshape(n_h * e_cnt, d_head).contiguous()
                eb_shard = None if eb is None else eb.index_select(0, idx_t).reshape(n_h * e_cnt).contiguous()
            sub_bank.forward_cpu_io_inplace(
                x_shard,
                rw_shard,
                eb_shard,
                exec_device=dev_g,
                top_k=top_k,
                route_scale=route_scale,
                score_func=score_func,
                route_norm=route_norm,
                norm_eps=norm_eps,
                swiglu_alpha=swiglu_alpha,
                swiglu_limit=swiglu_limit,
                swiglu_bias=swiglu_bias,
                max_activation_bytes=max_activation_bytes,
                head_loras=sub_loras,
            )
            return shard_idx, x_shard

        futures = [self._pool.submit(_run_cpu_shard, s_i) for s_i in range(self.plan.num_shards)]
        results: list[tuple[int, torch.Tensor]] = []
        first_exc: Optional[BaseException] = None
        for fut in futures:
            try:
                results.append(fut.result())
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

        for shard_idx, x_shard in results:
            h_ids = self.plan.head_indices_per_device[shard_idx]
            if _is_contiguous_range(h_ids):
                h0, h1 = h_ids[0], h_ids[-1] + 1
                x_heads_cpu[:, h0:h1, :].copy_(x_shard)
            else:
                idx_t = torch.tensor(h_ids, dtype=torch.long)
                x_heads_cpu.index_copy_(1, idx_t, x_shard)
        results.clear()

        with self._lock:
            self.stats["cpu_io_calls"] += 1
            self.stats["parallel_heads_executed"] += num_heads
        return x_heads_cpu

    def close(self) -> None:
        pool: Optional[ThreadPoolExecutor] = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pool = self._pool
            self._pool = None
            self._worker_streams.clear()
        if pool is not None:
            pool.shutdown(wait=True)
