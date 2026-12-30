# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Bounded static full-layer packed GPU VRAM cache for High-VRAM FITQ 2.0 MoE execution.

Design invariants:
  - Static Residency (NOT LRU): avoids 0% hit-rate thrashing on sequential cyclic DiT layer sweeps.
  - Complete-layer packed admission: caches packed FITQ 2.0 `Fitq2HeadWeights` (streams, FP32 row scales,
    and head-shared `sign_in` — ~4x smaller than decoded INT8) so cache hits skip BOTH NVMe reads AND H2D copies.
  - Per-model-instance & per-device lifecycle: strictly zero allocations in 4-12 GB `LEGACY_POLICY`,
    automatic budget re-evaluation / shrinking under VRAM pressure, and deterministic cleanup on
    `close()` / unload / exceptions (never leaked across LoRA shallow clones).
"""

from __future__ import annotations

import logging
import threading
from typing import Iterable, Optional, Sequence

import torch

from ..fitq_interop import FitqInterop
from ..kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights
from ..kernels.head_parallel_moe import ShardedFITQ2LayerBank
from ..runtime_policy import HeadShardPlan


def packed_head_bytes(hw: Fitq2HeadWeights) -> int:
    """Exact storage byte size of one packed `Fitq2HeadWeights` object."""
    total = 0
    for t in (
        hw.w13_streams,
        hw.w13_s_row,
        hw.w13_sign_in,
        hw.w2_streams,
        hw.w2_s_row,
        hw.w2_sign_in,
    ):
        if t is not None:
            total += int(t.numel()) * int(t.element_size())
    return total


def packed_layer_bytes(heads: Iterable[Fitq2HeadWeights]) -> int:
    return sum(packed_head_bytes(h) for h in heads)


class StaticGPULayerCache:
    """Per-model-instance bounded static packed MoE layer cache residing in GPU VRAM."""

    def __init__(
        self,
        device: torch.device,
        budget_bytes: int,
        *,
        planned_layers: Iterable[int] = (),
        reserve_vram_bytes: int = 0,
    ) -> None:
        self.device = torch.device(device)
        self.budget_bytes = max(0, int(budget_bytes))
        self.reserve_vram_bytes = max(0, int(reserve_vram_bytes))
        self.planned_layers: set[int] = {int(l) for l in planned_layers}

        self._lock = threading.Lock()
        self._banks: dict[int, FITQMHLMoEBank] = {}
        self._layer_bytes: dict[int, int] = {}
        self._used_bytes: int = 0
        self._closed: bool = False
        self.stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "hit_bytes": 0,
            "admitted_layers": 0,
            "evictions": 0,
            "oom_rollbacks": 0,
        }

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    @property
    def cached_layer_ids(self) -> set[int]:
        with self._lock:
            return set(self._banks.keys())

    def is_planned(self, layer_idx: int) -> bool:
        if self.budget_bytes <= 0 or self._closed:
            return False
        if not self.planned_layers:
            return True
        return int(layer_idx) in self.planned_layers

    def get_layer(self, layer_idx: int) -> Optional[FITQMHLMoEBank]:
        li = int(layer_idx)
        with self._lock:
            if self._closed:
                return None
            bank = self._banks.get(li)
            if bank is not None:
                self.stats["hits"] += 1
                self.stats["hit_bytes"] += int(self._layer_bytes.get(li, 0))
                return bank
            self.stats["misses"] += 1
            return None

    def _effective_free_vram_bytes(self) -> Optional[int]:
        if self.device.type != "cuda":
            return None
        try:
            free_b, _ = torch.cuda.mem_get_info(self.device)
            cached_unused = max(
                0,
                int(torch.cuda.memory_reserved(self.device))
                - int(torch.cuda.memory_allocated(self.device)),
            )
            return int(free_b) + cached_unused
        except RuntimeError:
            return None

    def try_admit_layer(
        self,
        layer_idx: int,
        source_bank: FITQMHLMoEBank,
        *,
        head_buffer_slots: int = 2,
        interop: Optional[FitqInterop] = None,
    ) -> Optional[FITQMHLMoEBank]:
        """Admit a complete packed MoE layer into GPU VRAM if within budget & live safety reserve."""
        li = int(layer_idx)
        if not self.is_planned(li):
            return None

        layer_sz = packed_layer_bytes(source_bank.heads)
        with self._lock:
            if self._closed:
                return None
            existing = self._banks.get(li)
            if existing is not None:
                return existing
            if self._used_bytes + layer_sz > self.budget_bytes:
                return None

        eff_free = self._effective_free_vram_bytes()
        if eff_free is not None and (eff_free - layer_sz) < self.reserve_vram_bytes:
            return None

        gpu_heads: list[Fitq2HeadWeights] = []
        try:
            stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
            for hw in source_bank.heads:
                hw_g = hw if hw.w13_streams.device == self.device else hw.to(self.device, non_blocking=False)
                if stream is not None:
                    hw_g.record_stream(stream)
                gpu_heads.append(hw_g)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            gpu_heads.clear()
            with self._lock:
                self.stats["oom_rollbacks"] += 1
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logging.warning("StaticGPULayerCache: skipped GPU admission for layer %d (%s)", li, exc)
            return None

        gpu_bank = FITQMHLMoEBank(
            gpu_heads,
            head_buffer_slots=head_buffer_slots,
            interop=interop or source_bank.interop,
        )
        with self._lock:
            if self._closed or (self._used_bytes + layer_sz > self.budget_bytes):
                gpu_heads.clear()
                return None
            self._banks[li] = gpu_bank
            self._layer_bytes[li] = layer_sz
            self._used_bytes += layer_sz
            self.stats["admitted_layers"] += 1
        return gpu_bank

    def evict_one(self) -> Optional[int]:
        """Evict the highest-index GPU-cached layer (preserving leading layers for step-start overlap)."""
        removed_bank = None
        with self._lock:
            if not self._banks:
                return None
            vict = max(self._banks.keys())
            removed_bank = self._banks.pop(vict, None)
            sz = self._layer_bytes.pop(vict, 0)
            self._used_bytes = max(0, self._used_bytes - sz)
            self.stats["evictions"] += 1
        del removed_bank
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return vict

    def shrink(self, target_budget_bytes: int) -> int:
        """Shrink cached layers until `used_bytes <= target_budget_bytes`, returning evicted layer count."""
        target = max(0, int(target_budget_bytes))
        evicted = 0
        with self._lock:
            self.budget_bytes = min(self.budget_bytes, target)
            to_drop: list[FITQMHLMoEBank] = []
            while self._banks and self._used_bytes > target:
                vict = max(self._banks.keys())
                b = self._banks.pop(vict, None)
                if b is not None:
                    to_drop.append(b)
                sz = self._layer_bytes.pop(vict, 0)
                self._used_bytes = max(0, self._used_bytes - sz)
                self.stats["evictions"] += 1
                evicted += 1
        to_drop.clear()
        if evicted > 0 and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return evicted

    def reevaluate_budget(self, new_budget_bytes: int) -> int:
        """Re-evaluate cache cap when resolution/length/CFG/LoRA changes, shrinking immediately if needed."""
        new_cap = max(0, int(new_budget_bytes))
        with self._lock:
            self.budget_bytes = new_cap
        if self.used_bytes > new_cap:
            return self.shrink(new_cap)
        return 0

    def free_primary_vram(self, deficit_bytes: int) -> int:
        """Free at least `deficit_bytes` on the primary GPU by shrinking cached layers."""
        deficit = max(0, int(deficit_bytes))
        if deficit == 0:
            return 0
        return self.reevaluate_budget(max(0, self.used_bytes - deficit))

    def clear(self) -> None:
        with self._lock:
            banks = list(self._banks.values())
            self._banks.clear()
            self._layer_bytes.clear()
            self._used_bytes = 0
        banks.clear()
        if self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            banks = list(self._banks.values())
            self._banks.clear()
            self._layer_bytes.clear()
            self._used_bytes = 0
        banks.clear()
        if self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass


class MultiGPUHeadCache:
    """Per-model-instance bounded static packed MoE layer cache sharded across Head-Parallel GPUs.

    - Each GPU `g` stores ONLY its assigned head shard (`plan.head_indices_per_device[g]`), multiplying
      effective packed GPU cache capacity up to `G`x across `G` GPUs!
    - Atomic complete-layer admission & eviction: if ANY shard exceeds its per-device budget or hits OOM,
      ALL shards for that layer roll back cleanly so `cached_layer_ids` maps 1:1 to NVMe-bypassed layers.
    - Duck-type compatible with `StaticGPULayerCache`.
    """

    def __init__(
        self,
        plan: HeadShardPlan,
        *,
        primary_device: torch.device,
        shard_budgets_bytes: Sequence[int],
        shard_reserves_bytes: Optional[Sequence[int]] = None,
        planned_layers: Iterable[int] = (),
    ) -> None:
        if len(shard_budgets_bytes) != plan.num_shards:
            raise ValueError(
                f"shard_budgets_bytes length {len(shard_budgets_bytes)} != num_shards {plan.num_shards}"
            )
        self.plan = plan
        self.device = torch.device(primary_device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.devices = plan.devices
        self.shard_budgets_bytes: list[int] = [max(0, int(b)) for b in shard_budgets_bytes]
        self.shard_reserves_bytes: list[int] = (
            [max(0, int(r)) for r in shard_reserves_bytes]
            if shard_reserves_bytes is not None
            else [0 for _ in range(plan.num_shards)]
        )
        self.budget_bytes: int = sum(self.shard_budgets_bytes)
        self.planned_layers: set[int] = {int(l) for l in planned_layers}

        # Identify which shard index (if any) resides on `primary_device` for primary-GPU deficit shrinking.
        self._primary_shard_indices: tuple[int, ...] = tuple(
            i for i, d in enumerate(self.devices) if d == self.device
        )

        self._lock = threading.Lock()
        self._banks: dict[int, ShardedFITQ2LayerBank] = {}
        self._layer_shard_bytes: dict[int, tuple[int, ...]] = {}
        self._used_per_shard: list[int] = [0 for _ in range(plan.num_shards)]
        self._used_bytes: int = 0
        self._closed: bool = False
        self.stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "hit_bytes": 0,
            "admitted_layers": 0,
            "evictions": 0,
            "oom_rollbacks": 0,
        }

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    @property
    def used_bytes_per_device(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._used_per_shard)

    @property
    def cached_layer_ids(self) -> set[int]:
        with self._lock:
            return set(self._banks.keys())

    def is_planned(self, layer_idx: int) -> bool:
        if self.budget_bytes <= 0 or self._closed:
            return False
        if not self.planned_layers:
            return True
        return int(layer_idx) in self.planned_layers

    def get_layer(self, layer_idx: int) -> Optional[ShardedFITQ2LayerBank]:
        li = int(layer_idx)
        with self._lock:
            if self._closed:
                return None
            bank = self._banks.get(li)
            if bank is not None:
                self.stats["hits"] += 1
                self.stats["hit_bytes"] += sum(self._layer_shard_bytes.get(li, ()))
                return bank
            self.stats["misses"] += 1
            return None

    @staticmethod
    def _effective_free_vram_bytes(dev: torch.device) -> Optional[int]:
        if dev.type != "cuda":
            return None
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            cached_unused = max(
                0,
                int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)),
            )
            return int(free_b) + cached_unused
        except RuntimeError:
            return None

    def _empty_cuda_caches(self) -> None:
        seen: set[int] = set()
        for dev in self.devices:
            if dev.type == "cuda":
                idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
                if idx not in seen:
                    seen.add(idx)
                    try:
                        with torch.cuda.device(dev):
                            torch.cuda.empty_cache()
                    except RuntimeError:
                        pass

    def try_admit_layer(
        self,
        layer_idx: int,
        source_bank: FITQMHLMoEBank,
        *,
        head_buffer_slots: int = 2,
        interop: Optional[FitqInterop] = None,
    ) -> Optional[ShardedFITQ2LayerBank]:
        """Atomically admit all `G` head shards of `layer_idx` across `self.devices`."""
        li = int(layer_idx)
        if not self.is_planned(li):
            return None
        if len(source_bank.heads) != self.plan.num_heads:
            return None

        shard_sizes = tuple(
            sum(packed_head_bytes(source_bank.heads[h]) for h in h_ids)
            for h_ids in self.plan.head_indices_per_device
        )
        with self._lock:
            if self._closed:
                return None
            existing = self._banks.get(li)
            if existing is not None:
                return existing
            for s_idx, sz in enumerate(shard_sizes):
                if self._used_per_shard[s_idx] + sz > self.shard_budgets_bytes[s_idx]:
                    return None

        # Pre-check live free VRAM headroom on every CUDA shard before copying any tensor!
        for s_idx, dev in enumerate(self.devices):
            eff_free = self._effective_free_vram_bytes(dev)
            if eff_free is not None and (eff_free - shard_sizes[s_idx]) < self.shard_reserves_bytes[s_idx]:
                return None

        shard_heads: dict[int, list[Fitq2HeadWeights]] = {}
        try:
            for s_idx, dev in enumerate(self.devices):
                h_ids = self.plan.head_indices_per_device[s_idx]
                moved: list[Fitq2HeadWeights] = []
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        stream = torch.cuda.current_stream(dev)
                        for h in h_ids:
                            hw = source_bank.heads[h]
                            hw_g = hw if hw.w13_streams.device == dev else hw.to(dev, non_blocking=False)
                            hw_g.record_stream(stream)
                            moved.append(hw_g)
                else:
                    for h in h_ids:
                        hw = source_bank.heads[h]
                        moved.append(hw if hw.w13_streams.device == dev else hw.to(dev))
                shard_heads[s_idx] = moved
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            shard_heads.clear()
            with self._lock:
                self.stats["oom_rollbacks"] += 1
            self._empty_cuda_caches()
            logging.warning("MultiGPUHeadCache: rolled back sharded GPU admission for layer %d (%s)", li, exc)
            return None

        sharded_bank = ShardedFITQ2LayerBank(
            plan=self.plan,
            shard_heads=shard_heads,
            head_buffer_slots=head_buffer_slots,
            interop=interop or source_bank.interop,
        )
        with self._lock:
            if self._closed or any(
                self._used_per_shard[s_idx] + shard_sizes[s_idx] > self.shard_budgets_bytes[s_idx]
                for s_idx in range(self.plan.num_shards)
            ):
                shard_heads.clear()
                return None
            self._banks[li] = sharded_bank
            self._layer_shard_bytes[li] = shard_sizes
            for s_idx, sz in enumerate(shard_sizes):
                self._used_per_shard[s_idx] += sz
            self._used_bytes += sum(shard_sizes)
            self.stats["admitted_layers"] += 1
        return sharded_bank

    def _evict_highest_locked(self) -> Optional[ShardedFITQ2LayerBank]:
        if not self._banks:
            return None
        vict = max(self._banks.keys())
        bank = self._banks.pop(vict, None)
        sizes = self._layer_shard_bytes.pop(vict, ())
        for s_idx, sz in enumerate(sizes):
            self._used_per_shard[s_idx] = max(0, self._used_per_shard[s_idx] - sz)
        self._used_bytes = sum(self._used_per_shard)
        self.stats["evictions"] += 1
        return bank

    def evict_one(self) -> Optional[int]:
        removed = None
        vict: Optional[int] = None
        with self._lock:
            if not self._banks:
                return None
            vict = max(self._banks.keys())
            removed = self._evict_highest_locked()
        del removed
        self._empty_cuda_caches()
        return vict

    def shrink(self, target_budget_bytes: int) -> int:
        target = max(0, int(target_budget_bytes))
        evicted = 0
        to_drop: list[ShardedFITQ2LayerBank] = []
        with self._lock:
            if target < self.budget_bytes:
                ratio = float(target) / float(max(1, self.budget_bytes))
                self.shard_budgets_bytes = [int(b * ratio) for b in self.shard_budgets_bytes]
                self.budget_bytes = sum(self.shard_budgets_bytes)
            while self._banks and self._used_bytes > target:
                b = self._evict_highest_locked()
                if b is not None:
                    to_drop.append(b)
                evicted += 1
        to_drop.clear()
        if evicted > 0:
            self._empty_cuda_caches()
        return evicted

    def reevaluate_budget(self, new_budget_bytes: int) -> int:
        new_cap = max(0, int(new_budget_bytes))
        with self._lock:
            old_total = max(1, self.budget_bytes)
            if new_cap == 0:
                self.shard_budgets_bytes = [0 for _ in self.shard_budgets_bytes]
            elif self.budget_bytes > 0:
                scale = float(new_cap) / float(old_total)
                self.shard_budgets_bytes = [int(b * scale) for b in self.shard_budgets_bytes]
            self.budget_bytes = sum(self.shard_budgets_bytes)
        if self.used_bytes > new_cap:
            return self.shrink(new_cap)
        return 0

    def free_primary_vram(self, deficit_bytes: int) -> int:
        """Evict complete sharded layers until primary GPU frees at least `deficit_bytes`."""
        deficit = max(0, int(deficit_bytes))
        if deficit == 0 or not self._primary_shard_indices:
            return 0
        evicted = 0
        to_drop: list[ShardedFITQ2LayerBank] = []
        with self._lock:
            prim_used_start = sum(self._used_per_shard[i] for i in self._primary_shard_indices)
            prim_target = max(0, prim_used_start - deficit)
            for i in self._primary_shard_indices:
                self.shard_budgets_bytes[i] = min(self.shard_budgets_bytes[i], prim_target)
            self.budget_bytes = sum(self.shard_budgets_bytes)
            while self._banks and sum(self._used_per_shard[i] for i in self._primary_shard_indices) > prim_target:
                b = self._evict_highest_locked()
                if b is not None:
                    to_drop.append(b)
                evicted += 1
        to_drop.clear()
        if evicted > 0:
            self._empty_cuda_caches()
        return evicted

    def clear(self) -> None:
        with self._lock:
            banks = list(self._banks.values())
            self._banks.clear()
            self._layer_shard_bytes.clear()
            self._used_per_shard = [0 for _ in self._used_per_shard]
            self._used_bytes = 0
        banks.clear()
        self._empty_cuda_caches()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            banks = list(self._banks.values())
            self._banks.clear()
            self._layer_shard_bytes.clear()
            self._used_per_shard = [0 for _ in self._used_per_shard]
            self._used_bytes = 0
        banks.clear()
        self._empty_cuda_caches()
