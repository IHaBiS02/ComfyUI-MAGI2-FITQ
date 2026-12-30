# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Independent VRAM & Host-RAM runtime execution policy and tiered MoE placement planner.

Preserves the proven 4 GB `LEGACY_POLICY` execution path untouched while enabling:
  - Hybrid RAM static full-layer MoE residency on ANY GPU (4 GB -> 96 GB) whenever host RAM permits.
  - High-VRAM static packed GPU layer caching, dynamic activation workspace budgeting, and
    projection-aware Triton INT8 GEMM autotuning exclusively on eligible >= 16 GiB CUDA GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal, Mapping, Optional

import torch

from .config import Magi2Config

GiB = 1 << 30
MiB = 1 << 20

PerformanceMode = Literal["auto", "legacy", "high_vram"]
AutotuneMode = Literal["auto", "disabled", "enabled"]
PlacementPolicy = Literal["spaced", "contiguous"]


@dataclass(frozen=True)
class Magi2RuntimePolicy:
    """Immutable per-handle execution policy governing VRAM & RAM caching, workspace, and autotune."""

    performance_mode: PerformanceMode = "legacy"
    high_vram: bool = False

    # VRAM optimization controls (all strictly disabled/neutral in LEGACY_POLICY)
    gpu_cache_bytes: int = 0
    workspace_bytes: Optional[int] = None
    workspace_cap_bytes: int = 2 * GiB
    gemm_autotune: bool = False
    reserve_vram_bytes: int = 0

    # Independent Host-RAM & NVMe I/O controls (usable on 4 GB GPUs too when RAM is abundant)
    ram_cache_bytes: int = 0
    ram_reserve_bytes: int = 4 * GiB
    pinned_pool_bytes: int = 0
    io_threads: int = 4
    placement: PlacementPolicy = "spaced"


LEGACY_POLICY = Magi2RuntimePolicy()


@dataclass(frozen=True)
class TieredMoEPlacement:
    """Disjoint static placement plan partitioning MoE layers across GPU VRAM, Host RAM, and NVMe."""

    gpu_layers: tuple[int, ...]
    ram_layers: tuple[int, ...]
    disk_layers: tuple[int, ...]
    gpu_planned_bytes: int
    ram_planned_bytes: int
    disk_planned_bytes: int
    placement: PlacementPolicy


def total_host_ram_bytes() -> Optional[int]:
    """Return total physical host RAM in bytes via `/proc/meminfo` (Linux) or None."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def available_host_ram_bytes() -> Optional[int]:
    """Return available host RAM in bytes via `/proc/meminfo` (`MemAvailable`, already excludes active RSS)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def default_io_threads(explicit: Optional[int] = None) -> int:
    """Resolve bounded parallel `os.pread` thread count (`1..8`), respecting `MAGI2_IO_THREADS` env."""
    if explicit is not None and int(explicit) > 0:
        return max(1, min(8, int(explicit)))
    env_v = os.environ.get("MAGI2_IO_THREADS", "").strip()
    if env_v:
        try:
            return max(1, min(8, int(env_v)))
        except ValueError:
            pass
    cpu_cnt = os.cpu_count() or 4
    return max(1, min(4, cpu_cnt))


def allow_high_vram_path(
    device: torch.device,
    total_vram_bytes: Optional[int],
    free_vram_bytes: Optional[int],
    activation_offload: str,
    performance_mode: PerformanceMode,
) -> bool:
    """Fail-closed eligibility gate for High-VRAM optimizations (4–12 GB & CPU offload ALWAYS return False)."""
    if performance_mode == "legacy":
        return False
    if device.type != "cuda":
        return False
    if activation_offload == "cpu":
        return False
    if total_vram_bytes is None or int(total_vram_bytes) < 16 * GiB:
        return False
    if free_vram_bytes is not None and int(free_vram_bytes) < 4 * GiB:
        return False
    return True


def _recommended_workspace_cap(total_vram_bytes: int) -> int:
    """Smart workspace cap calibrated for `1b044d1` fused INT8+SwiGLU7 (leaves max VRAM for GPU weight cache)."""
    if total_vram_bytes >= 48 * GiB:
        return 6 * GiB
    if total_vram_bytes >= 24 * GiB:
        return 4 * GiB
    if total_vram_bytes >= 16 * GiB:
        return 3 * GiB
    return 2 * GiB


def _recommended_vram_reserve(total_vram_bytes: int) -> int:
    if total_vram_bytes >= 48 * GiB:
        return 2 * GiB
    if total_vram_bytes >= 24 * GiB:
        return int(1.75 * GiB)
    return int(1.5 * GiB)


def resolve_runtime_policy(
    *,
    exec_device: torch.device,
    config: Magi2Config,
    core_bytes: int,
    per_layer_moe_bytes: int,
    total_moe_bytes: int,
    core_offload: str,
    activation_offload: str,
    core_streaming: str,
    performance_mode: PerformanceMode = "auto",
    gpu_cache_gb: float = -1.0,
    ram_cache_gb: float = -1.0,
    ram_reserve_gb: float = -1.0,
    moe_workspace_gb: float = 0.0,
    gemm_autotune: AutotuneMode = "auto",
    pinned_pool_mb: int = -1,
    io_threads: Optional[int] = None,
    placement: PlacementPolicy = "spaced",
    core_already_allocated: bool = False,
    _total_vram_bytes: Optional[int] = None,
    _free_vram_bytes: Optional[int] = None,
    _avail_ram_bytes: Optional[int] = None,
    _total_ram_bytes: Optional[int] = None,
) -> Magi2RuntimePolicy:
    """Resolve independent VRAM & Host-RAM policies without double-deducting already allocated memory."""
    if performance_mode not in ("auto", "legacy", "high_vram"):
        raise ValueError(f"Unsupported performance_mode: {performance_mode!r}")
    if gemm_autotune not in ("auto", "disabled", "enabled"):
        raise ValueError(f"Unsupported gemm_autotune: {gemm_autotune!r}")
    if placement not in ("spaced", "contiguous"):
        raise ValueError(f"Unsupported placement policy: {placement!r}")

    resolved_io_threads = default_io_threads(io_threads)
    total_vram = _total_vram_bytes
    free_vram = _free_vram_bytes
    if exec_device.type == "cuda" and (total_vram is None or free_vram is None):
        try:
            q_free, q_total = torch.cuda.mem_get_info(exec_device)
            if free_vram is None:
                free_vram = int(q_free)
            if total_vram is None:
                total_vram = int(q_total)
        except RuntimeError:
            pass

    avail_ram = _avail_ram_bytes if _avail_ram_bytes is not None else available_host_ram_bytes()
    total_ram = _total_ram_bytes if _total_ram_bytes is not None else total_host_ram_bytes()

    # 1. Independent Host-RAM policy (usable even on 4 GB GPUs when system RAM is plentiful!)
    if ram_reserve_gb >= 0.0:
        ram_reserve = int(ram_reserve_gb * GiB)
    elif total_ram is not None:
        ram_reserve = max(3 * GiB, min(12 * GiB, int(total_ram) // 8))
    else:
        ram_reserve = 4 * GiB

    layer_core_est = max(int(core_bytes) // max(1, int(config.num_layers)), 0)
    if core_already_allocated:
        remaining_core_ram = 0 if core_streaming == "resident" else (2 * layer_core_est)
    else:
        remaining_core_ram = int(core_bytes) if (core_streaming == "resident" and core_offload == "layer") else (
            2 * layer_core_est if core_streaming == "nvme_streaming" else (int(core_bytes) if exec_device.type == "cpu" else 0)
        )
    cpu_act_est = int(2.5 * GiB) if activation_offload == "cpu" else int(0.5 * GiB)
    prefetch_ram_est = int(per_layer_moe_bytes) if (config.moe.enabled and per_layer_moe_bytes > 0) else 0

    if pinned_pool_mb >= 0:
        pinned_bytes = int(pinned_pool_mb) * MiB
    elif exec_device.type == "cuda" and config.moe.enabled and per_layer_moe_bytes > 0:
        per_head_est = max(1, int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads)))
        pinned_bytes = min(1 * GiB, 2 * per_head_est)
    else:
        pinned_bytes = 0

    safe_ram_for_cache = 0
    if avail_ram is not None and config.moe.enabled and per_layer_moe_bytes > 0:
        overhead = ram_reserve + remaining_core_ram + cpu_act_est + prefetch_ram_est + pinned_bytes
        safe_ram_for_cache = max(0, int(avail_ram) - overhead)

    if performance_mode == "legacy":
        ram_cache_bytes = 0
    elif ram_cache_gb == 0.0:
        ram_cache_bytes = 0
    elif ram_cache_gb > 0.0:
        req_ram = int(ram_cache_gb * GiB)
        ram_cache_bytes = min(req_ram, safe_ram_for_cache) if avail_ram is not None else req_ram
    else:
        # Auto: use safe available RAM when it can cache at least 1 complete MoE layer
        ram_cache_bytes = safe_ram_for_cache if safe_ram_for_cache >= int(per_layer_moe_bytes) else 0

    # 2. High-VRAM policy (strictly gated off on <=12 GB, CPU offload, or legacy mode!)
    high_vram = allow_high_vram_path(
        exec_device, total_vram, free_vram, activation_offload, performance_mode
    )
    if not high_vram:
        return Magi2RuntimePolicy(
            performance_mode="legacy" if performance_mode == "legacy" else "auto",
            high_vram=False,
            gpu_cache_bytes=0,
            workspace_bytes=None,
            workspace_cap_bytes=2 * GiB,
            gemm_autotune=False,
            reserve_vram_bytes=0,
            ram_cache_bytes=ram_cache_bytes,
            ram_reserve_bytes=ram_reserve,
            pinned_pool_bytes=pinned_bytes if ram_cache_bytes > 0 else 0,
            io_threads=resolved_io_threads,
            placement=placement,
        )

    assert total_vram is not None
    eff_free_vram = int(free_vram) if free_vram is not None else int(total_vram * 0.85)
    reserve_vram = _recommended_vram_reserve(int(total_vram))

    # Deduct essential VRAM BEFORE deciding workspace and GPU weight cache (strict priority order!)
    # Core weights on GPU (if core_offload == "none" and not yet allocated) + working activations + 2-slot decoded MoE heads
    core_vram_pending = (
        int(core_bytes)
        if (core_offload == "none" and not core_already_allocated)
        else (layer_core_est if core_offload == "layer" else 0)
    )
    if config.moe.enabled and per_layer_moe_bytes > 0:
        per_head_packed = int(per_layer_moe_bytes) // max(1, int(config.moe.num_heads))
        per_head_w13 = int(config.moe.num_experts) * (2 * int(config.moe.expert_intermediate_size) * int(config.moe_d_head))
        per_head_w2 = int(config.moe.num_experts) * (int(config.moe_d_head) * int(config.moe.expert_intermediate_size))
        moe_working_vram = (per_head_packed + per_head_w13 + per_head_w2) + (per_head_packed + per_head_w13)
    else:
        moe_working_vram = 0
    # Eager activation & attention baseline (~1.5 GiB Preview / ~2.5 GiB Flagship)
    act_baseline_vram = int(2.5 * GiB) if config.variant == "flagship" else int(1.5 * GiB)

    discretionary_vram = max(
        0, eff_free_vram - core_vram_pending - moe_working_vram - act_baseline_vram - reserve_vram
    )

    # Smart workspace cap (fused INT8+SwiGLU7 needs only ~2-4 GiB even for 32k-64k tokens -> save VRAM for GPU cache!)
    auto_ws_cap = _recommended_workspace_cap(int(total_vram))
    if moe_workspace_gb > 0.0:
        ws_cap = min(int(moe_workspace_gb * GiB), max(256 * MiB, discretionary_vram // 2))
    else:
        ws_cap = min(auto_ws_cap, max(256 * MiB, discretionary_vram // 3)) if discretionary_vram >= 2 * GiB else 2 * GiB
    ws_budget: Optional[int] = int(ws_cap) if discretionary_vram >= 2 * GiB else None

    # Remaining VRAM after workspace goes to packed static GPU MoE layer cache!
    ws_reserved = int(ws_budget) if ws_budget is not None else 0
    safe_gpu_for_cache = max(0, discretionary_vram - ws_reserved)
    if not (config.moe.enabled and per_layer_moe_bytes > 0):
        gpu_cache_bytes = 0
    elif gpu_cache_gb == 0.0:
        gpu_cache_bytes = 0
    elif gpu_cache_gb > 0.0:
        gpu_cache_bytes = min(int(gpu_cache_gb * GiB), safe_gpu_for_cache)
    else:
        gpu_cache_bytes = safe_gpu_for_cache if safe_gpu_for_cache >= int(per_layer_moe_bytes) else 0

    use_autotune = gemm_autotune != "disabled"

    return Magi2RuntimePolicy(
        performance_mode=performance_mode,
        high_vram=True,
        gpu_cache_bytes=gpu_cache_bytes,
        workspace_bytes=ws_budget,
        workspace_cap_bytes=ws_cap,
        gemm_autotune=use_autotune,
        reserve_vram_bytes=reserve_vram,
        ram_cache_bytes=ram_cache_bytes,
        ram_reserve_bytes=ram_reserve,
        pinned_pool_bytes=pinned_bytes,
        io_threads=resolved_io_threads,
        placement=placement,
    )


def plan_tiered_moe_placement(
    moe_layers: tuple[int, ...],
    layer_bytes: Mapping[int, int],
    *,
    gpu_budget_bytes: int = 0,
    ram_budget_bytes: int = 0,
    placement: PlacementPolicy = "spaced",
) -> TieredMoEPlacement:
    """Partition complete MoE layers disjointly across GPU VRAM, Host RAM, and NVMe SSD.

    - Zero duplication between GPU and RAM (`set(gpu) & set(ram) == set()`).
    - Under `placement="spaced"`, spreads NVMe-backed layers evenly across the layer sequence
      (e.g. `[7, 13, 19, 25, 31, 37]` when 30/36 layers fit in cache) so cached layers running
      on GPU give maximum overlap time for async NVMe prefetching of the next disk layer!
    """
    layers = tuple(int(l) for l in moe_layers)
    m = len(layers)
    if m == 0:
        return TieredMoEPlacement((), (), (), 0, 0, 0, placement)

    sizes = [max(0, int(layer_bytes.get(l, 0))) for l in layers]
    gpu_budget = max(0, int(gpu_budget_bytes))
    ram_budget = max(0, int(ram_budget_bytes))

    # First determine maximum count of layers that can fit in GPU + RAM (assuming homogeneous order estimate)
    avg_or_max_sz = max(sizes) if sizes else 0
    if avg_or_max_sz == 0:
        return TieredMoEPlacement(layers if gpu_budget > 0 else (), () if gpu_budget > 0 else (layers if ram_budget > 0 else ()), () if (gpu_budget > 0 or ram_budget > 0) else layers, 0, 0, 0, placement)

    # Greedy count estimate for how many layers fit into (gpu_budget, ram_budget)
    est_gpu = 0
    acc = 0
    for sz in sizes:
        if acc + sz <= gpu_budget:
            acc += sz
            est_gpu += 1
        else:
            break
    est_ram = 0
    acc = 0
    for sz in sizes[est_gpu:]:
        if acc + sz <= ram_budget:
            acc += sz
            est_ram += 1
        else:
            break
    est_cached = min(m, est_gpu + est_ram)
    est_disk = m - est_cached

    if placement == "spaced" and 0 < est_disk < m:
        # Spread disk positions evenly across [0..m-1], placing the last disk layer at index m-1
        # so leading layers are cached and provide immediate lead time for prefetching the first disk layer.
        disk_pos: set[int] = set()
        for i in range(est_disk):
            pos = int(round(((i + 1) * m) / float(est_disk))) - 1
            pos = max(0, min(m - 1, pos))
            while pos in disk_pos and pos > 0:
                pos -= 1
            while pos in disk_pos and pos < m - 1:
                pos += 1
            disk_pos.add(pos)
        cached_indices = [idx for idx in range(m) if idx not in disk_pos]
        disk_indices = [idx for idx in range(m) if idx in disk_pos]
    else:
        cached_indices = list(range(est_cached))
        disk_indices = list(range(est_cached, m))

    # Enforce EXACT per-layer byte budgets (handles any layer size heterogeneity with zero over-allocation!)
    gpu_l: list[int] = []
    ram_l: list[int] = []
    disk_l: list[int] = [layers[idx] for idx in disk_indices]
    gpu_used = 0
    ram_used = 0

    for idx in cached_indices:
        li = layers[idx]
        sz = sizes[idx]
        if gpu_used + sz <= gpu_budget:
            gpu_l.append(li)
            gpu_used += sz
        elif ram_used + sz <= ram_budget:
            ram_l.append(li)
            ram_used += sz
        else:
            disk_l.append(li)

    gpu_l.sort()
    ram_l.sort()
    disk_l.sort()
    disk_used = sum(int(layer_bytes.get(li, 0)) for li in disk_l)

    return TieredMoEPlacement(
        gpu_layers=tuple(gpu_l),
        ram_layers=tuple(ram_l),
        disk_layers=tuple(disk_l),
        gpu_planned_bytes=gpu_used,
        ram_planned_bytes=ram_used,
        disk_planned_bytes=disk_used,
        placement=placement,
    )
