# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Comprehensive CPU-runnable regression tests for Wave-B GPT-6.3-Astra audit findings.

Covers:
  - P1-06: GPU OOM recovery reference release outside `except` scope, explicit reduced workspace
           (never `None`), single head-buffer slot, and resident-bank recovery.
  - P1-07: Exclusive leased pinned staging buffers in `FITQMHLMoEBank` and `FlagshipHyperConnection`
           preventing cross-call corruption during overlapping executions.
  - P1-08: Independent per-GPU multi-GPU policy & `HeadParallelMoEExecutor` isolation for
           heterogeneous GPUs (e.g. 24 GB primary + 4 GB secondary).
  - P2-04: `MultiGPUHeadCache.shrink()` and `reevaluate_budget()` enforcing individual shard caps.
  - P2-05: `load_mode="auto"` strictly respecting resolved `ram_cache_bytes` & `ram_reserve_bytes`.
  - P2-06: Atomic concurrent GPU cache admission in `StaticGPULayerCache` & `MultiGPUHeadCache`.
  - P2-08: Per-modality 1D vector alpha support & validation in 3D batched modality LoRA.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import weakref

import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    magi2_flagship_config,
)
from magi2_fitq.kernels import fitq2_moe_bank as bank_mod
from magi2_fitq.kernels.fitq2_moe_bank import FITQMHLMoEBank, Fitq2HeadWeights
from magi2_fitq.kernels.head_parallel_moe import HeadParallelMoEExecutor
from magi2_fitq.loader import nvme_streamer as ns_mod
from magi2_fitq.loader.gpu_head_cache import (
    MultiGPUHeadCache,
    StaticGPULayerCache,
    packed_head_bytes,
    packed_layer_bytes,
)
from magi2_fitq.loader.lora import activate_lora_stack, load_magi2_lora_state_dict
from magi2_fitq.loader.model_loader import load_magi2_fitq2_checkpoint
from magi2_fitq.loader.nvme_streamer import Magi2MoELayerStreamer
from magi2_fitq.model import mhc as mhc_mod
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.mhc import (
    AUDIO,
    TEXT,
    VIDEO,
    FlagshipHyperConnection,
    ForwardContext,
    LeasedPinnedBufferPool,
)
from magi2_fitq.model.mhl_moe import MultiHeadMoE, _compute_oom_retry_workspace
from magi2_fitq.nodes import MAGI2ModelLoader
from magi2_fitq.runtime_policy import (
    GiB,
    Magi2RuntimePolicy,
    MiB,
    plan_head_shards,
    resolve_auto_load_mode,
    resolve_multi_gpu_cache_budgets,
    resolve_multi_gpu_worker_policies,
    resolve_runtime_policy,
)
from tests.test_head_parallel_moe import _make_synthetic_head_weights
from tests.test_lora import _make_sample_inputs, _tiny_moe_config
from tests.test_runtime_policy_and_hybrid_cache import _tiny_4moe_cfg, _write_tiny_4moe_checkpoint


def _mini_moe_module(num_heads: int = 2, num_experts: int = 4, d_head: int = 16, d_exp: int = 32) -> MultiHeadMoE:
    cfg = Magi2Config(
        variant="flagship",
        num_layers=4,
        hidden_size=num_heads * d_head,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=1,
        moe=Magi2MoEConfig(
            enabled=True,
            num_experts=num_experts,
            top_k=2,
            route_scale=1.5,
            num_heads=num_heads,
            moe_layers=(1, 2),
            expert_intermediate_size=d_exp,
            shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16,
            split_merge_intermediate_size=num_heads * d_head,
        ),
    )
    torch.manual_seed(17)
    return MultiHeadMoE(cfg, layer_idx=1, allocate_dense_experts=False, dtype=torch.bfloat16).eval()


class _FakeStreamer:
    """Minimal deterministic streamer recording cache membership sync & yielding a known bank."""

    def __init__(self, banks: dict[int, FITQMHLMoEBank]) -> None:
        self._banks = banks
        self.gpu_cached_history: list[set[int]] = []
        self.hit_notifications: list[int] = []
        self.acquire_calls: list[int] = []

    def notify_gpu_cache_hit(self, layer_idx: int) -> None:
        self.hit_notifications.append(int(layer_idx))

    def set_gpu_cached_layers(self, layer_ids: set[int]) -> None:
        self.gpu_cached_history.append(set(layer_ids))

    @contextmanager
    def acquire_layer(self, layer_idx: int):
        self.acquire_calls.append(int(layer_idx))
        yield self._banks[int(layer_idx)]


class TestP106GpuOomRecovery(unittest.TestCase):
    """P1-06: GPU OOM recovery releases failed-bank refs before empty_cache and retries conservatively."""

    def test_compute_oom_retry_workspace_never_none_and_strictly_bounded(self) -> None:
        ws_none = _compute_oom_retry_workspace(None)
        self.assertIsInstance(ws_none, int)
        self.assertGreater(ws_none, 0)
        self.assertLessEqual(ws_none, 256 * MiB)

        self.assertEqual(_compute_oom_retry_workspace(4 * GiB), 256 * MiB)
        self.assertEqual(_compute_oom_retry_workspace(512 * MiB), 256 * MiB)
        self.assertEqual(_compute_oom_retry_workspace(256 * MiB), 128 * MiB)
        self.assertEqual(_compute_oom_retry_workspace(1 * MiB), 512 * 1024)

    def test_oom_during_cache_hit_releases_evicted_ref_before_empty_cache_and_retries(self) -> None:
        moe = _mini_moe_module()
        heads_l1 = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=101)
        src_bank = FITQMHLMoEBank(heads_l1, head_buffer_slots=2)
        layer_sz = packed_layer_bytes(heads_l1)

        gpu_cache = StaticGPULayerCache(
            device=torch.device("cpu"),
            budget_bytes=layer_sz * 2,
            planned_layers=(1,),
        )
        # Admit a distinct cached bank instance (different object from src_bank so we can track its refcount!).
        admitted_bank = gpu_cache.try_admit_layer(1, src_bank, head_buffer_slots=2)
        assert admitted_bank is not None
        self.assertIsNot(admitted_bank, src_bank)
        evicted_ref = weakref.ref(admitted_bank)
        del admitted_bank

        streamer = _FakeStreamer({1: src_bank})
        policy = Magi2RuntimePolicy(
            performance_mode="high_vram",
            high_vram=True,
            gpu_cache_bytes=layer_sz * 2,
            workspace_bytes=4 * GiB,
            workspace_cap_bytes=4 * GiB,
            gemm_autotune=True,
        )
        moe.attach_streamer(streamer)
        moe.attach_gpu_cache(gpu_cache)
        moe.attach_runtime_policy(policy)

        x = torch.randn(10, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            expected = src_bank.forward(
                x.view(10, 2, 16),
                moe.router.weight,
                moe.router.expert_bias,
                top_k=moe.top_k,
                route_scale=moe.route_scale,
                score_func=moe.score_func,
                route_norm=moe.route_norm,
                norm_eps=moe.norm_eps,
                swiglu_alpha=moe.swiglu_alpha,
                swiglu_limit=moe.swiglu_limit,
                swiglu_bias=moe.swiglu_bias,
            ).reshape(10, 32)

        observed_calls: list[dict[str, object]] = []
        ref_alive_at_empty_cache: list[bool] = []
        orig_forward = FITQMHLMoEBank.forward

        def _oom_first_forward(self_bank, *args, **kwargs):
            observed_calls.append(
                {
                    "is_src": self_bank is src_bank,
                    "max_activation_bytes": kwargs.get("max_activation_bytes"),
                    "gemm_autotune": kwargs.get("gemm_autotune"),
                    "head_buffer_slots_override": kwargs.get("head_buffer_slots_override"),
                }
            )
            if len(observed_calls) == 1:
                raise torch.cuda.OutOfMemoryError("Injected OOM on GPU cache hit")
            return orig_forward(self_bank, *args, **kwargs)

        def _spy_empty_cache():
            ref_alive_at_empty_cache.append(evicted_ref() is not None)

        with patch.object(FITQMHLMoEBank, "forward", _oom_first_forward):
            with patch.object(torch.cuda, "empty_cache", side_effect=_spy_empty_cache):
                with torch.no_grad():
                    out = moe(x)

        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(len(observed_calls), 2)
        # First call used cached bank + high-VRAM 4 GiB workspace + autotune=True.
        self.assertFalse(observed_calls[0]["is_src"])
        self.assertEqual(observed_calls[0]["max_activation_bytes"], 4 * GiB)
        self.assertTrue(observed_calls[0]["gemm_autotune"])
        # Evicted cached bank MUST be completely unreferenced BEFORE empty_cache() runs!
        self.assertTrue(ref_alive_at_empty_cache, "empty_cache() was not invoked during OOM recovery")
        self.assertEqual(ref_alive_at_empty_cache, [False], "Evicted cached_bank was still alive at empty_cache()!")
        self.assertIsNone(evicted_ref())
        # Cache membership was synced to streamer!
        self.assertIn(set(), streamer.gpu_cached_history)
        # Retry fell through to streamer with explicit reduced workspace (NEVER None!), autotune=False, 1 head slot!
        self.assertTrue(observed_calls[1]["is_src"])
        self.assertEqual(observed_calls[1]["max_activation_bytes"], 256 * MiB)
        self.assertFalse(observed_calls[1]["gemm_autotune"])
        self.assertEqual(observed_calls[1]["head_buffer_slots_override"], 1)

    def test_oom_during_cache_hit_surviving_half_shrink_and_second_oom_clears_all(self) -> None:
        moe = _mini_moe_module()
        heads_l1 = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=111)
        heads_l2 = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=222)
        bank_l1 = FITQMHLMoEBank(heads_l1, head_buffer_slots=2)
        bank_l2 = FITQMHLMoEBank(heads_l2, head_buffer_slots=2)
        layer_sz = packed_layer_bytes(heads_l1)

        gpu_cache = StaticGPULayerCache(
            device=torch.device("cpu"),
            budget_bytes=layer_sz * 3,
            planned_layers=(1, 2),
        )
        b1 = gpu_cache.try_admit_layer(1, bank_l1, head_buffer_slots=2)
        b2 = gpu_cache.try_admit_layer(2, bank_l2, head_buffer_slots=2)
        assert b1 is not None and b2 is not None
        ref_b1 = weakref.ref(b1)
        ref_b2 = weakref.ref(b2)
        del b1, b2

        streamer = _FakeStreamer({1: bank_l1, 2: bank_l2})
        policy = Magi2RuntimePolicy(
            performance_mode="high_vram",
            high_vram=True,
            gpu_cache_bytes=layer_sz * 3,
            workspace_bytes=1 * GiB,
            workspace_cap_bytes=1 * GiB,
            gemm_autotune=True,
        )
        moe.attach_streamer(streamer)
        moe.attach_gpu_cache(gpu_cache)
        moe.attach_runtime_policy(policy)

        x = torch.randn(8, 32, dtype=torch.bfloat16)
        calls: list[tuple[Optional[int], bool, Optional[int]]] = []
        orig_forward = FITQMHLMoEBank.forward

        def _oom_twice(self_bank, *args, **kwargs):
            calls.append(
                (
                    kwargs.get("max_activation_bytes"),
                    bool(kwargs.get("gemm_autotune")),
                    kwargs.get("head_buffer_slots_override"),
                )
            )
            if len(calls) <= 2:
                raise torch.cuda.OutOfMemoryError(f"Injected OOM #{len(calls)}")
            return orig_forward(self_bank, *args, **kwargs)

        with patch.object(FITQMHLMoEBank, "forward", _oom_twice):
            with torch.no_grad():
                out = moe(x)

        self.assertTrue(torch.isfinite(out).all())
        # Call 1: 1 GiB (autotune=True) -> half-shrink evicts layer 2 (layer 1 survives!)
        # Call 2: 256 MiB (autotune=False, slots=1) -> second OOM clears cache (layer 1 evicted!)
        # Call 3: 128 MiB (autotune=False, slots=1) via streamer -> succeeds!
        self.assertEqual(calls, [(1 * GiB, True, None), (256 * MiB, False, 1), (128 * MiB, False, 1)])
        self.assertIsNone(ref_b2())
        self.assertIsNone(ref_b1())
        self.assertEqual(gpu_cache.used_bytes, 0)
        self.assertEqual(streamer.gpu_cached_history, [{1}, set()])

    def test_oom_during_streamed_admission_releases_admitted_ref_and_retries(self) -> None:
        moe = _mini_moe_module()
        heads_l1 = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=303)
        src_bank = FITQMHLMoEBank(heads_l1, head_buffer_slots=2)
        layer_sz = packed_layer_bytes(heads_l1)

        gpu_cache = StaticGPULayerCache(
            device=torch.device("cpu"),
            budget_bytes=layer_sz * 2,
            planned_layers=(1,),
        )
        streamer = _FakeStreamer({1: src_bank})
        policy = Magi2RuntimePolicy(
            performance_mode="high_vram",
            high_vram=True,
            gpu_cache_bytes=layer_sz * 2,
            workspace_bytes=2 * GiB,
            workspace_cap_bytes=2 * GiB,
            gemm_autotune=True,
        )
        moe.attach_streamer(streamer)
        moe.attach_gpu_cache(gpu_cache)
        moe.attach_runtime_policy(policy)

        x = torch.randn(9, 32, dtype=torch.bfloat16)
        admitted_refs: list[weakref.ReferenceType[FITQMHLMoEBank]] = []
        ref_alive_at_empty_cache: list[bool] = []
        retry_kwargs: list[dict[str, object]] = []
        orig_forward = FITQMHLMoEBank.forward

        def _oom_on_admitted(self_bank, *args, **kwargs):
            if not admitted_refs:
                self.assertIsNot(self_bank, src_bank)
                admitted_refs.append(weakref.ref(self_bank))
                raise torch.cuda.OutOfMemoryError("Injected OOM on newly admitted bank")
            retry_kwargs.append(
                {
                    "is_src": self_bank is src_bank,
                    "max_activation_bytes": kwargs.get("max_activation_bytes"),
                    "gemm_autotune": kwargs.get("gemm_autotune"),
                    "head_buffer_slots_override": kwargs.get("head_buffer_slots_override"),
                }
            )
            return orig_forward(self_bank, *args, **kwargs)

        def _spy_empty_cache():
            if admitted_refs:
                ref_alive_at_empty_cache.append(admitted_refs[0]() is not None)

        with patch.object(FITQMHLMoEBank, "forward", _oom_on_admitted):
            with patch.object(torch.cuda, "empty_cache", side_effect=_spy_empty_cache):
                with torch.no_grad():
                    out = moe(x)

        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(ref_alive_at_empty_cache, [False], "Admitted bank was still alive at empty_cache()!")
        self.assertIsNone(admitted_refs[0]())
        self.assertEqual(gpu_cache.used_bytes, 0)
        self.assertEqual(
            retry_kwargs,
            [
                {
                    "is_src": True,
                    "max_activation_bytes": 256 * MiB,
                    "gemm_autotune": False,
                    "head_buffer_slots_override": 1,
                }
            ],
        )

    def test_oom_during_resident_fitq2_bank_recovers_cleanly(self) -> None:
        moe = _mini_moe_module()
        heads_l1 = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=404)
        res_bank = FITQMHLMoEBank(heads_l1, head_buffer_slots=2)
        layer_sz = packed_layer_bytes(heads_l1)

        gpu_cache = StaticGPULayerCache(
            device=torch.device("cpu"),
            budget_bytes=layer_sz * 2,
            planned_layers=(1,),
        )
        policy = Magi2RuntimePolicy(
            performance_mode="high_vram",
            high_vram=True,
            gpu_cache_bytes=layer_sz * 2,
            workspace_bytes=512 * MiB,
            workspace_cap_bytes=512 * MiB,
            gemm_autotune=True,
        )
        moe.attach_fitq2_bank(res_bank)
        moe.attach_gpu_cache(gpu_cache)
        moe.attach_runtime_policy(policy)

        x = torch.randn(7, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            expected = res_bank.forward(
                x.view(7, 2, 16),
                moe.router.weight,
                moe.router.expert_bias,
                top_k=moe.top_k,
                route_scale=moe.route_scale,
                score_func=moe.score_func,
                route_norm=moe.route_norm,
                norm_eps=moe.norm_eps,
                swiglu_alpha=moe.swiglu_alpha,
                swiglu_limit=moe.swiglu_limit,
                swiglu_bias=moe.swiglu_bias,
            ).reshape(7, 32)

        admitted_refs: list[weakref.ReferenceType[FITQMHLMoEBank]] = []
        alive_at_empty: list[bool] = []
        seen_calls: list[dict[str, object]] = []
        orig_forward = FITQMHLMoEBank.forward

        def _oom_resident(self_bank, *args, **kwargs):
            seen_calls.append(
                {
                    "is_resident": self_bank is res_bank,
                    "max_activation_bytes": kwargs.get("max_activation_bytes"),
                    "gemm_autotune": kwargs.get("gemm_autotune"),
                    "head_buffer_slots_override": kwargs.get("head_buffer_slots_override"),
                }
            )
            if len(seen_calls) == 1:
                admitted_refs.append(weakref.ref(self_bank))
                raise torch.cuda.OutOfMemoryError("Injected OOM on resident bank branch")
            return orig_forward(self_bank, *args, **kwargs)

        def _spy_empty():
            if admitted_refs:
                alive_at_empty.append(admitted_refs[0]() is not None)

        with patch.object(FITQMHLMoEBank, "forward", _oom_resident):
            with patch.object(torch.cuda, "empty_cache", side_effect=_spy_empty):
                with torch.no_grad():
                    out = moe(x)

        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(alive_at_empty, [False])
        self.assertIsNone(admitted_refs[0]())
        self.assertEqual(gpu_cache.used_bytes, 0)
        self.assertEqual(len(seen_calls), 2)
        self.assertTrue(seen_calls[1]["is_resident"])
        self.assertEqual(seen_calls[1]["max_activation_bytes"], 256 * MiB)
        self.assertFalse(seen_calls[1]["gemm_autotune"])
        self.assertEqual(seen_calls[1]["head_buffer_slots_override"], 1)

        # Also test direct resident branch WITHOUT gpu_cache and with workspace_bytes=None (default auto)!
        moe.attach_gpu_cache(None)
        moe.attach_runtime_policy(None)
        seen_no_cache: list[dict[str, object]] = []

        def _oom_no_cache(self_bank, *args, **kwargs):
            seen_no_cache.append(
                {
                    "max_activation_bytes": kwargs.get("max_activation_bytes"),
                    "gemm_autotune": kwargs.get("gemm_autotune"),
                    "head_buffer_slots_override": kwargs.get("head_buffer_slots_override"),
                }
            )
            if len(seen_no_cache) == 1:
                raise torch.cuda.OutOfMemoryError("Injected OOM on direct resident bank")
            return orig_forward(self_bank, *args, **kwargs)

        with patch.object(FITQMHLMoEBank, "forward", _oom_no_cache):
            with torch.no_grad():
                out2 = moe(x)

        self.assertTrue(torch.equal(out2, expected))
        self.assertEqual(len(seen_no_cache), 2)
        self.assertIsNotNone(seen_no_cache[1]["max_activation_bytes"])
        self.assertLessEqual(int(seen_no_cache[1]["max_activation_bytes"]), 256 * MiB)
        self.assertFalse(seen_no_cache[1]["gemm_autotune"])
        self.assertEqual(seen_no_cache[1]["head_buffer_slots_override"], 1)


class _FakeCudaEvent:
    def __init__(self, *, fail_on_sync: bool = False, fail_on_record: bool = False) -> None:
        self.recorded_on = None
        self.synced = False
        self._fail_on_sync = fail_on_sync
        self._fail_on_record = fail_on_record

    def record(self, stream=None) -> None:
        if self._fail_on_record:
            raise RuntimeError("Simulated CUDA event record failure")
        self.recorded_on = stream

    def synchronize(self) -> None:
        if self.recorded_on is None:
            raise AssertionError("BUG: synchronize() called on an unrecorded CUDA event!")
        if self._fail_on_sync:
            raise RuntimeError("Simulated CUDA event sync failure")
        self.synced = True

    def query(self) -> bool:
        return True


class _FakeCudaStream:
    def __init__(self, device=None, *, fail_on_sync: bool = False) -> None:
        self.device = device
        self.synced = False
        self._fail_on_sync = fail_on_sync

    def wait_event(self, ev) -> None:
        pass

    def wait_stream(self, other) -> None:
        pass

    def synchronize(self) -> None:
        if self._fail_on_sync:
            raise RuntimeError("Simulated CUDA stream sync failure")
        self.synced = True


class TestP107LeasedPinnedBuffers(unittest.TestCase):
    """P1-07: Exclusive leased pinned buffers eliminate cross-call corruption during overlapping runs."""

    def test_leased_pinned_pool_exclusive_checkout_reuse_and_unsynced_drop(self) -> None:
        alloc_calls = 0

        def _cpu_alloc(nbytes: int) -> torch.Tensor:
            nonlocal alloc_calls
            alloc_calls += 1
            return torch.empty((nbytes,), dtype=torch.uint8)

        pool = LeasedPinnedBufferPool(max_idle_per_key=4, alloc_fn=_cpu_alloc)
        key = ("cuda:0", "mhc_s", torch.float32)

        l1 = pool.checkout(key, (8, 4), torch.float32)
        l2 = pool.checkout(key, (8, 4), torch.float32)
        assert l1 is not None and l2 is not None
        self.assertEqual(alloc_calls, 2)
        # Concurrent checkouts MUST get disjoint backing buffers!
        self.assertNotEqual(l1.tensor.data_ptr(), l2.tensor.data_ptr())
        l1.tensor.fill_(1.25)
        l2.tensor.fill_(-3.5)
        self.assertTrue(torch.all(l1.tensor == 1.25))
        self.assertTrue(torch.all(l2.tensor == -3.5))

        # Returning l1 safely makes it reusable on next checkout with zero reallocation.
        l1_ptr = l1.tensor.data_ptr()
        l1.release(safe_to_reuse=True)
        self.assertEqual(pool.idle_count(key), 1)
        l3 = pool.checkout(key, (8, 4), torch.float32)
        assert l3 is not None
        self.assertEqual(alloc_calls, 2)
        self.assertEqual(l3.tensor.data_ptr(), l1_ptr)

        # Dropping l2 with safe_to_reuse=False (e.g. unsynced DMA on exception) MUST NOT return it to pool!
        l2.release(safe_to_reuse=False)
        self.assertEqual(pool.idle_count(key), 0)
        l3.release(safe_to_reuse=True)
        self.assertEqual(pool.idle_count(key), 1)

    def test_concurrent_overlapping_mhc_pinned_staging_zero_contamination_and_drop_on_sync_err(self) -> None:
        torch.manual_seed(71)
        n_streams, dim = 4, 16
        mhc = FlagshipHyperConnection(n_streams, dim, num_modality=1, sinkhorn_iters=5).eval()

        # Construct two completely distinct inputs so any buffer aliasing immediately corrupts outputs!
        t_len = 8
        s_a = torch.full((t_len, n_streams, dim), 1.5, dtype=torch.float32)
        s_b = torch.full((t_len, n_streams, dim), -2.25, dtype=torch.float32)
        out_a = torch.full((t_len, dim), 0.75, dtype=torch.float32)
        out_b = torch.full((t_len, dim), -1.25, dtype=torch.float32)
        ctx = ForwardContext(torch.zeros(t_len, dtype=torch.long), t_len)

        with torch.no_grad():
            hp_a_ref, hr_a_ref, mix_a_ref = mhc.pre(s_a, ctx, chunk_rows=4)
            hp_b_ref, hr_b_ref, mix_b_ref = mhc.pre(s_b, ctx, chunk_rows=4)
            post_a_ref = FlagshipHyperConnection.post(s_a, out_a, hp_a_ref, hr_a_ref)
            post_b_ref = FlagshipHyperConnection.post(s_b, out_b, hp_b_ref, hr_b_ref)

        # Simulate two overlapping threads using _MHC_PIN_POOL on a mocked CUDA execution device.
        pool = LeasedPinnedBufferPool(
            max_idle_per_key=8,
            alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
        )
        barrier = threading.Barrier(2)
        leased_ptrs: list[int] = []
        ptrs_lock = threading.Lock()
        orig_checkout = pool.checkout

        def _spy_checkout(key, shape, dtype):
            lease = orig_checkout(key, shape, dtype)
            if lease is not None and key[1] == "mhc_s":
                with ptrs_lock:
                    leased_ptrs.append(lease.tensor.data_ptr())
                barrier.wait(timeout=5.0)
            return lease

        fake_dev = torch.device("cuda:0")
        orig_tensor_to = torch.Tensor.to

        def _fake_to(self_t, *args, **kwargs):
            # Map mocked cuda:0 moves onto CPU while preserving real tensor copy semantics!
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a
                for a in args
            )
            new_kwargs = dict(kwargs)
            dev_kw = new_kwargs.get("device")
            if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                new_kwargs["device"] = torch.device("cpu")
            new_kwargs.pop("non_blocking", None)
            return orig_tensor_to(self_t, *new_args, **new_kwargs)

        orig_module_to = torch.nn.Module.to

        def _fake_mod_to(self_m, *args, **kwargs):
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a
                for a in args
            )
            return orig_module_to(self_m, *new_args, **kwargs)

        results: dict[str, tuple[torch.Tensor, ...]] = {}
        errors: list[BaseException] = []

        def _worker(tag: str, s_in: torch.Tensor, out_in: torch.Tensor) -> None:
            try:
                with torch.no_grad():
                    hp, hr, mix = mhc.pre(s_in, ctx, chunk_rows=4, exec_device=fake_dev)
                    s_work = s_in.clone()
                    FlagshipHyperConnection.post_inplace_chunked(
                        s_work, out_in, hp, hr, chunk_rows=4, exec_device=fake_dev
                    )
                    results[tag] = (hp, hr, mix, s_work)
            except BaseException as exc:
                errors.append(exc)

        with patch.object(mhc_mod, "_MHC_PIN_POOL", pool):
            with patch.object(pool, "checkout", side_effect=_spy_checkout):
                with patch.object(torch.Tensor, "to", _fake_to):
                    with patch.object(torch.nn.Module, "to", _fake_mod_to):
                        with patch.object(torch.cuda, "Event", _FakeCudaEvent):
                            with patch.object(torch.cuda, "current_stream", return_value=_FakeCudaStream(fake_dev)):
                                t1 = threading.Thread(target=_worker, args=("A", s_a, out_a))
                                t2 = threading.Thread(target=_worker, args=("B", s_b, out_b))
                                t1.start()
                                t2.start()
                                t1.join(timeout=10.0)
                                t2.join(timeout=10.0)

        self.assertEqual(errors, [], f"Concurrent mHC worker errors: {errors!r}")
        # First pair of overlapping `pre` checkouts AND second pair of overlapping `post` checkouts MUST be disjoint!
        self.assertEqual(len(leased_ptrs), 4)
        self.assertNotEqual(leased_ptrs[0], leased_ptrs[1])
        self.assertNotEqual(leased_ptrs[2], leased_ptrs[3])
        self.assertTrue(torch.allclose(results["A"][0], hp_a_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["A"][1], hr_a_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["A"][2], mix_a_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["A"][3], post_a_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["B"][0], hp_b_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["B"][1], hr_b_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["B"][2], mix_b_ref, atol=1e-6))
        self.assertTrue(torch.allclose(results["B"][3], post_b_ref, atol=1e-6))
        # All leases cleanly returned after event sync!
        self.assertGreaterEqual(pool.idle_count(("cuda:0", "mhc_s", torch.float32)), 2)

        # Verify failed CUDA event sync during exception path drops the dirty buffer instead of returning it!
        pool_err = LeasedPinnedBufferPool(
            max_idle_per_key=8,
            alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
        )
        with patch.object(mhc_mod, "_MHC_PIN_POOL", pool_err):
            with patch.object(torch.Tensor, "to", _fake_to):
                with patch.object(torch.nn.Module, "to", _fake_mod_to):
                    with patch.object(
                        torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(fail_on_sync=True)
                    ):
                        with patch.object(
                            torch.cuda, "current_stream", return_value=_FakeCudaStream(fake_dev)
                        ):
                            with self.assertRaises(RuntimeError):
                                mhc.pre(s_a, ctx, chunk_rows=4, exec_device=fake_dev)
        # Dirty buffers whose events failed to sync MUST NOT be returned to the pool!
        self.assertEqual(pool_err.idle_count(), 0)

    def test_concurrent_overlapping_moe_cpu_io_leased_pinned_buffers_no_contamination(self) -> None:
        num_heads, num_experts, d_head, d_expert, seq = 4, 4, 16, 32, 6
        heads = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=55)
        bank = FITQMHLMoEBank(heads, head_buffer_slots=2)

        gen = torch.Generator(device="cpu").manual_seed(919)
        x_a = torch.randn((seq, num_heads, d_head), dtype=torch.bfloat16, generator=gen) + 2.0
        x_b = torch.randn((seq, num_heads, d_head), dtype=torch.bfloat16, generator=gen) - 2.0
        rw = torch.randn((num_heads * num_experts, d_head), dtype=torch.float32, generator=gen)
        eb = torch.randn((num_heads * num_experts,), dtype=torch.float32, generator=gen) * 0.1

        ref_a = x_a.clone()
        ref_b = x_b.clone()
        bank.forward_cpu_io_inplace(ref_a, rw, eb, exec_device=torch.device("cpu"), top_k=2, route_scale=1.5)
        bank.forward_cpu_io_inplace(ref_b, rw, eb, exec_device=torch.device("cpu"), top_k=2, route_scale=1.5)

        pool = LeasedPinnedBufferPool(
            max_idle_per_key=8,
            alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
        )
        barrier = threading.Barrier(2)
        xh_ptrs_per_thread: dict[int, list[int]] = {}
        yh_ptrs_per_thread: dict[int, list[int]] = {}
        ptr_lock = threading.Lock()
        orig_checkout = pool.checkout

        def _spy_checkout(key, shape, dtype):
            lease = orig_checkout(key, shape, dtype)
            if lease is not None and key[1] in ("moe_xh", "moe_yh"):
                tid = threading.get_ident()
                with ptr_lock:
                    if key[1] == "moe_xh":
                        xh_ptrs_per_thread.setdefault(tid, []).append(lease.tensor.data_ptr())
                    else:
                        yh_ptrs_per_thread.setdefault(tid, []).append(lease.tensor.data_ptr())
                    all_acquired = (
                        len(xh_ptrs_per_thread.get(tid, ())) == 2
                        and len(yh_ptrs_per_thread.get(tid, ())) == 2
                    )
                # Synchronize AFTER each thread holds ALL input AND output slots simultaneously so neither
                # thread can release `moe_xh` or `moe_yh` before the other thread checks out both (NEW-P2-04)!
                if all_acquired:
                    barrier.wait(timeout=5.0)
            return lease

        fake_dev = torch.device("cuda:0")
        orig_tensor_to = torch.Tensor.to
        orig_hw_to = Fitq2HeadWeights.to

        def _fake_to(self_t, *args, **kwargs):
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a
                for a in args
            )
            new_kwargs = dict(kwargs)
            dev_kw = new_kwargs.get("device")
            if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                new_kwargs["device"] = torch.device("cpu")
            new_kwargs.pop("non_blocking", None)
            return orig_tensor_to(self_t, *new_args, **new_kwargs)

        def _fake_hw_to(self_hw, dev, *, non_blocking=False):
            return orig_hw_to(self_hw, torch.device("cpu"), non_blocking=False)

        @contextmanager
        def _noop_ctx(*args, **kwargs):
            yield

        out_a = x_a.clone()
        out_b = x_b.clone()
        errors: list[BaseException] = []

        def _run(buf: torch.Tensor) -> None:
            try:
                bank.forward_cpu_io_inplace(
                    buf, rw, eb, exec_device=fake_dev, top_k=2, route_scale=1.5
                )
            except BaseException as exc:
                errors.append(exc)

        with patch.object(bank_mod, "_MOE_PIN_POOL", pool):
            with patch.object(pool, "checkout", side_effect=_spy_checkout):
                with patch.object(bank.interop.cuda_rt, "is_v2_inference_runtime_available", return_value=True):
                    with patch.object(torch.cuda, "device", _noop_ctx):
                        with patch.object(torch.cuda, "stream", _noop_ctx):
                            with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
                                with patch.object(torch.cuda, "mem_get_info", return_value=(16 * GiB, 24 * GiB)):
                                    with patch.object(torch.cuda, "memory_reserved", return_value=0):
                                        with patch.object(torch.cuda, "memory_allocated", return_value=0):
                                            with patch.object(
                                                torch.cuda, "current_stream", return_value=_FakeCudaStream(fake_dev)
                                            ):
                                                with patch.object(
                                                    bank_mod, "_get_decode_stream", return_value=_FakeCudaStream(fake_dev)
                                                ):
                                                    with patch.object(
                                                        bank_mod, "_get_d2h_stream", return_value=_FakeCudaStream(fake_dev)
                                                    ):
                                                        with patch.object(torch.cuda, "Event", _FakeCudaEvent):
                                                            with patch.object(torch.Tensor, "record_stream", lambda *a, **k: None):
                                                                with patch.object(Fitq2HeadWeights, "record_stream", lambda *a, **k: None):
                                                                    with patch.object(torch.Tensor, "to", _fake_to):
                                                                        with patch.object(Fitq2HeadWeights, "to", _fake_hw_to):
                                                                            t1 = threading.Thread(target=_run, args=(out_a,))
                                                                            t2 = threading.Thread(target=_run, args=(out_b,))
                                                                            t1.start()
                                                                            t2.start()
                                                                            t1.join(timeout=10.0)
                                                                            t2.join(timeout=10.0)

        self.assertEqual(errors, [], f"Concurrent MoE CPU-IO errors: {errors!r}")
        self.assertEqual(len(xh_ptrs_per_thread), 2)
        all_ptrs = [p for lst in xh_ptrs_per_thread.values() for p in lst]
        # 2 threads x 2 slots = 4 completely distinct backing buffers during overlap!
        self.assertEqual(len(all_ptrs), 4)
        self.assertEqual(len(set(all_ptrs)), 4)
        self.assertTrue(torch.equal(out_a, ref_a))
        self.assertTrue(torch.equal(out_b, ref_b))
        # All 4 xh + 4 yh leases returned cleanly to pool!
        self.assertEqual(pool.idle_count(("cuda:0", "moe_xh", torch.bfloat16)), 4)
        self.assertEqual(pool.idle_count(("cuda:0", "moe_yh", torch.bfloat16)), 4)


class TestP108HeterogeneousMultiGpuPolicy(unittest.TestCase):
    """P1-08: Heterogeneous 24 GB primary + 4 GB secondary isolates workspace, autotune, and buffering."""

    def test_resolve_multi_gpu_worker_policies_24gb_plus_4gb_and_12gb(self) -> None:
        cfg = magi2_flagship_config()
        per_layer_moe = int(3.3 * GiB)
        total_moe = per_layer_moe * 36
        core_bytes = int(12 * GiB)
        cuda0 = torch.device("cuda", 0)
        cuda1 = torch.device("cuda", 1)
        cuda2 = torch.device("cuda", 2)

        pol_24 = resolve_runtime_policy(
            exec_device=cuda0,
            config=cfg,
            core_bytes=core_bytes,
            per_layer_moe_bytes=per_layer_moe,
            total_moe_bytes=total_moe,
            core_offload="layer",
            activation_offload="none",
            core_streaming="resident",
            performance_mode="auto",
            core_already_allocated=True,
            _total_vram_bytes=24 * GiB,
            _free_vram_bytes=22 * GiB,
            _avail_ram_bytes=128 * GiB,
            _total_ram_bytes=192 * GiB,
        )
        self.assertTrue(pol_24.high_vram)
        self.assertTrue(pol_24.gemm_autotune)
        self.assertIsNotNone(pol_24.workspace_bytes)
        self.assertGreaterEqual(int(pol_24.workspace_bytes), 2 * GiB)

        # Mixed 24 GB primary + 4 GB secondary + 12 GB tertiary!
        plan = plan_head_shards(16, [cuda0, cuda1, cuda2])
        mem_info = {
            0: (22 * GiB, 24 * GiB),
            1: (int(3.5 * GiB), 4 * GiB),
            2: (10 * GiB, 12 * GiB),
        }
        worker_policies, agg = resolve_multi_gpu_worker_policies(
            plan=plan,
            primary_device=cuda0,
            primary_policy=pol_24,
            config=cfg,
            per_layer_moe_bytes=per_layer_moe,
            _device_mem_info=mem_info,
        )
        budgets, _, workspaces, agg_compat = resolve_multi_gpu_cache_budgets(
            plan=plan,
            primary_device=cuda0,
            primary_policy=pol_24,
            config=cfg,
            per_layer_moe_bytes=per_layer_moe,
            _device_mem_info=mem_info,
        )
        self.assertEqual(agg, 0)
        self.assertEqual(agg_compat, 0)

        # Primary 24 GB keeps its high-VRAM settings
        self.assertTrue(worker_policies[0].high_vram)
        self.assertTrue(worker_policies[0].gemm_autotune)
        self.assertEqual(worker_policies[0].workspace_bytes, pol_24.workspace_bytes)
        self.assertEqual(worker_policies[0].head_buffer_slots, 2)

        # Secondary 4 GB & tertiary 12 GB MUST be isolated: explicit <= 256 MiB workspace, NO autotune, 1 buffer!
        for idx in (1, 2):
            wp = worker_policies[idx]
            self.assertFalse(wp.high_vram)
            self.assertEqual(wp.gpu_cache_bytes, 0)
            self.assertEqual(budgets[idx], 0)
            self.assertIsNotNone(wp.workspace_bytes, f"Shard {idx} must NEVER get workspace=None!")
            self.assertIsNotNone(workspaces[idx], f"Shard {idx} must NEVER get workspace=None!")
            self.assertLessEqual(int(wp.workspace_bytes), 256 * MiB)
            self.assertLessEqual(int(workspaces[idx]), 256 * MiB)
            self.assertFalse(wp.gemm_autotune)
            self.assertEqual(wp.head_buffer_slots, 1)

    def test_head_parallel_executor_never_forwards_24gb_workspace_or_autotune_to_4gb_secondary(self) -> None:
        cuda0 = torch.device("cuda", 0)
        cuda1 = torch.device("cuda", 1)
        plan = plan_head_shards(8, [cuda0, cuda1])
        mem_info = {0: (22 * GiB, 24 * GiB), 1: (int(3.5 * GiB), 4 * GiB)}

        # Even if a legacy caller passes worker_workspace_bytes=(4 GiB, None) or (4 GiB, 4 GiB),
        # HeadParallelMoEExecutor MUST clamp/isolate the 4 GB secondary independently!
        # Mock torch.cuda.is_available()=False so this CPU test NEVER initializes nonexistent cuda:1 (NEW-P2-03)!
        with patch("torch.cuda.is_available", return_value=False):
            for raw_ws in ((4 * GiB, None), (4 * GiB, 4 * GiB)):
                exec_hp = HeadParallelMoEExecutor(
                    plan,
                    primary_device=cuda0,
                    worker_workspace_bytes=raw_ws,
                    _device_mem_info=mem_info,
                )
                try:
                    self.assertEqual(exec_hp.worker_high_vram, (True, False))
                    self.assertEqual(exec_hp._resolve_shard_workspace(0, cuda0, 4 * GiB), 4 * GiB)
                    sec_ws = exec_hp._resolve_shard_workspace(1, cuda1, 4 * GiB)
                    sec_ws_none = exec_hp._resolve_shard_workspace(1, cuda1, None)
                    self.assertIsNotNone(sec_ws)
                    self.assertIsNotNone(sec_ws_none)
                    self.assertLessEqual(int(sec_ws), 256 * MiB)
                    self.assertLessEqual(int(sec_ws_none), 256 * MiB)

                    self.assertTrue(exec_hp._resolve_shard_autotune(0, True))
                    self.assertFalse(exec_hp._resolve_shard_autotune(1, True))
                    self.assertEqual(exec_hp._resolve_shard_head_buffer_slots(0, 2, None), 2)
                    self.assertEqual(exec_hp._resolve_shard_head_buffer_slots(1, 2, None), 1)
                finally:
                    exec_hp.close()

        # Verify live forward dispatch passes distinct per-shard settings to shard 0 vs shard 1!
        plan_cpu = plan_head_shards(8, [torch.device("cpu"), torch.device("cpu")])
        exec_live = HeadParallelMoEExecutor(
            plan_cpu,
            primary_device=torch.device("cpu"),
            worker_workspace_bytes=(4 * GiB, 128 * MiB),
            worker_gemm_autotune=(True, False),
            worker_head_buffer_slots=(2, 1),
            worker_high_vram=(False, False),
        )
        # Override shard 0 to simulate primary high-VRAM vs shard 1 low-VRAM in CPU-only dispatch test
        exec_live.worker_high_vram = (True, False)
        exec_live.worker_gemm_autotune = (True, False)
        exec_live.worker_head_buffer_slots = (2, 1)
        exec_live.worker_workspace_bytes = (4 * GiB, 128 * MiB)
        # Make primary_device != plan_cpu.devices[1] check trigger via distinct index/override test:
        exec_live.primary_device = torch.device("cuda", 0)
        try:
            heads = _make_synthetic_head_weights(num_heads=8, num_experts=4, d_head=16, d_expert=32, seed=77)
            bank = FITQMHLMoEBank(heads, head_buffer_slots=2)
            x_h = torch.randn(4, 8, 16, dtype=torch.bfloat16)
            rw = torch.randn(32, 16, dtype=torch.float32)
            eb = torch.zeros(32, dtype=torch.float32)

            recorded: list[tuple[int, Optional[int], bool, Optional[int]]] = []
            rec_lock = threading.Lock()
            orig_fwd = FITQMHLMoEBank.forward

            def _spy_fwd(self_b, *args, **kwargs):
                with rec_lock:
                    recorded.append(
                        (
                            self_b.head_buffer_slots,
                            kwargs.get("max_activation_bytes"),
                            bool(kwargs.get("gemm_autotune")),
                            kwargs.get("head_buffer_slots_override"),
                        )
                    )
                return orig_fwd(self_b, *args, **kwargs)

            with patch.object(FITQMHLMoEBank, "forward", _spy_fwd):
                _ = exec_live.forward(
                    bank, x_h, rw, eb, top_k=2, route_scale=1.0, max_activation_bytes=4 * GiB, gemm_autotune=True
                )

            self.assertEqual(len(recorded), 2)
            self.assertIn((2, 4 * GiB, True, 2), recorded)
            self.assertIn((1, 128 * MiB, False, 1), recorded)
        finally:
            exec_live.close()


class TestP204MultiGpuCacheShrinkPerShard(unittest.TestCase):
    """P2-04: MultiGPUHeadCache.shrink() & reevaluate_budget() enforce EVERY shard's individual budget."""

    def test_shrink_enforces_individual_shard_budgets_astra_example(self) -> None:
        # Astra exact scenario: original budgets 2U + 8U (= 10U), 2U used on EACH shard (aggregate 4U).
        # Shrink to 5U -> rescaled budgets 1U + 4U (= 5U).
        # Aggregate usage (4U <= 5U) already fits, BUT shard 0 (2U > 1U) MUST evict down to <= 1U!
        num_heads, num_experts, d_head, d_expert = 8, 4, 16, 32
        heads_l1 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=1)
        heads_l2 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=2)
        bank_l1 = FITQMHLMoEBank(heads_l1, head_buffer_slots=1)
        bank_l2 = FITQMHLMoEBank(heads_l2, head_buffer_slots=1)

        plan = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("cpu")])
        one_layer_per_shard = packed_head_bytes(heads_l1[0]) * 4  # 1U per shard
        u = one_layer_per_shard

        cache = MultiGPUHeadCache(
            plan,
            primary_device=torch.device("cpu"),
            shard_budgets_bytes=(2 * u, 8 * u),
            planned_layers=(1, 2),
        )
        try:
            self.assertIsNotNone(cache.try_admit_layer(1, bank_l1))
            self.assertIsNotNone(cache.try_admit_layer(2, bank_l2))
            self.assertEqual(cache.used_bytes_per_device, (2 * u, 2 * u))
            self.assertEqual(cache.used_bytes, 4 * u)

            evicted = cache.shrink(5 * u)
            self.assertEqual(evicted, 1)
            self.assertEqual(cache.shard_budgets_bytes, [1 * u, 4 * u])
            self.assertEqual(cache.cached_layer_ids, {1})
            self.assertLessEqual(cache.used_bytes_per_device[0], cache.shard_budgets_bytes[0])
            self.assertLessEqual(cache.used_bytes_per_device[1], cache.shard_budgets_bytes[1])
            self.assertEqual(cache.used_bytes_per_device, (1 * u, 1 * u))
        finally:
            cache.close()

    def test_reevaluate_budget_enforces_individual_shard_budgets(self) -> None:
        num_heads, num_experts, d_head, d_expert = 8, 4, 16, 32
        heads_l1 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=3)
        heads_l2 = _make_synthetic_head_weights(num_heads, num_experts, d_head, d_expert, seed=4)
        bank_l1 = FITQMHLMoEBank(heads_l1, head_buffer_slots=1)
        bank_l2 = FITQMHLMoEBank(heads_l2, head_buffer_slots=1)

        plan = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("cpu")])
        u = packed_head_bytes(heads_l1[0]) * 4

        cache = MultiGPUHeadCache(
            plan,
            primary_device=torch.device("cpu"),
            shard_budgets_bytes=(2 * u, 8 * u),
            planned_layers=(1, 2),
        )
        try:
            self.assertIsNotNone(cache.try_admit_layer(1, bank_l1))
            self.assertIsNotNone(cache.try_admit_layer(2, bank_l2))
            evicted = cache.reevaluate_budget(5 * u)
            self.assertEqual(evicted, 1)
            self.assertEqual(cache.shard_budgets_bytes, [1 * u, 4 * u])
            self.assertEqual(cache.used_bytes_per_device, (1 * u, 1 * u))
        finally:
            cache.close()


class TestP205AutoLoadModeRespectsRamBudget(unittest.TestCase):
    """P2-05: load_mode='auto' never bypasses ram_cache_gb / ram_reserve_gb into full resident."""

    def test_resolve_auto_load_mode_matrix(self) -> None:
        total = 40 * GiB
        max_l = 4 * GiB

        # Disabled RAM cache (0) -> nvme_streaming even with 512 GiB free RAM!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=0,
                ram_reserve_bytes=4 * GiB,
                avail_ram_bytes=512 * GiB,
            ),
            "nvme_streaming",
        )
        # Small RAM cache (< max_layer_bytes) -> nvme_streaming!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=2 * GiB,
                ram_reserve_bytes=4 * GiB,
                avail_ram_bytes=512 * GiB,
            ),
            "nvme_streaming",
        )
        # Partial RAM cache (>= max_layer_bytes, < total) -> hybrid!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=16 * GiB,
                ram_reserve_bytes=4 * GiB,
                avail_ram_bytes=512 * GiB,
            ),
            "hybrid",
        )
        # Budget >= total, BUT reserve leaves less than total available -> hybrid (not resident)!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=48 * GiB,
                ram_reserve_bytes=32 * GiB,
                avail_ram_bytes=56 * GiB,  # 56 - 32 = 24 GiB < 40 GiB total, >= 4 GiB max_l
            ),
            "hybrid",
        )
        # Budget >= total AND reserve-adjusted avail >= total -> resident!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=48 * GiB,
                ram_reserve_bytes=8 * GiB,
                avail_ram_bytes=128 * GiB,
            ),
            "resident",
        )

    def test_checkpoint_loader_auto_mode_honors_zero_and_small_ram_cache_gb(self) -> None:
        cfg = _tiny_4moe_cfg()
        with tempfile.TemporaryDirectory() as td:
            _, ckpt_dir = _write_tiny_4moe_checkpoint(Path(td), cfg)
            l1_bytes = (ckpt_dir / "moe_layer_01.safetensors").stat().st_size
            l2_bytes = (ckpt_dir / "moe_layer_02.safetensors").stat().st_size

            # Even with 256 GiB mocked host RAM (> 1.35 * total_bytes!), auto + ram_cache_gb=0 MUST stay nvme_streaming!
            with patch.object(ns_mod, "_available_host_ram_bytes", return_value=256 * GiB):
                h_zero = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="auto",
                    device="cpu",
                    dtype=torch.float32,
                    ram_cache_gb=0.0,
                    ram_reserve_gb=0.0,
                )
                try:
                    self.assertEqual(h_zero.load_mode, "nvme_streaming")
                    assert h_zero.streamer is not None
                    self.assertEqual(h_zero.streamer.mode, "nvme_streaming")
                    self.assertEqual(len(h_zero.streamer._resident_banks), 0)
                finally:
                    h_zero.close()

                # Small explicit ram_cache_gb (2 of 4 layers) under load_mode="auto" -> MUST pick hybrid, NOT resident!
                two_layer_gb = float(l1_bytes + l2_bytes + 64) / float(GiB)
                h_small = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="auto",
                    device="cpu",
                    dtype=torch.float32,
                    ram_cache_gb=two_layer_gb,
                    ram_reserve_gb=0.0,
                )
                try:
                    self.assertEqual(h_small.load_mode, "hybrid")
                    assert h_small.streamer is not None
                    self.assertEqual(h_small.streamer.mode, "hybrid")
                    self.assertEqual(len(h_small.streamer._ram_resident_plan), 2)
                finally:
                    h_small.close()

                # Sub-layer explicit ram_cache_gb (< max_layer_bytes) under load_mode="auto" -> nvme_streaming!
                half_layer_gb = float(max(1, l1_bytes // 2)) / float(GiB)
                h_sub = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="auto",
                    device="cpu",
                    dtype=torch.float32,
                    ram_cache_gb=half_layer_gb,
                    ram_reserve_gb=0.0,
                )
                try:
                    self.assertEqual(h_sub.load_mode, "nvme_streaming")
                finally:
                    h_sub.close()

                # Explicit load_mode="resident" remains an intentional override even when ram_cache_gb=0!
                h_override = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="resident",
                    device="cpu",
                    dtype=torch.float32,
                    ram_cache_gb=0.0,
                    ram_reserve_gb=0.0,
                )
                try:
                    self.assertEqual(h_override.load_mode, "resident")
                    assert h_override.streamer is not None
                    self.assertEqual(len(h_override.streamer._resident_banks), 4)
                finally:
                    h_override.close()

            # Direct streamer check: mode="auto" with ram_cache_bytes=0 never bypasses to resident!
            with patch.object(ns_mod, "_available_host_ram_bytes", return_value=256 * GiB):
                s_direct = Magi2MoELayerStreamer(
                    ckpt_dir,
                    cfg.moe.moe_layers,
                    cfg.moe.num_heads,
                    mode="auto",
                    ram_cache_bytes=0,
                )
                try:
                    self.assertEqual(s_direct.mode, "nvme_streaming")
                finally:
                    s_direct.close()

        # MAGI2ModelLoader rejects non-finite ram_cache_gb / ram_reserve_gb
        loader_node = MAGI2ModelLoader()
        with self.assertRaises(ValueError):
            loader_node.load_model("", "auto", 2, "cpu", "float32", False, ram_cache_gb=float("nan"))
        with self.assertRaises(ValueError):
            loader_node.load_model("", "auto", 2, "cpu", "float32", False, ram_reserve_gb=float("inf"))


class TestP206AtomicGpuCacheAdmission(unittest.TestCase):
    """P2-06: Concurrent admission of the same layer_idx never double-counts used_bytes."""

    def test_static_gpu_cache_concurrent_same_layer_admission(self) -> None:
        heads = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=61)
        src_bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
        layer_sz = packed_layer_bytes(heads)

        cache = StaticGPULayerCache(
            device=torch.device("cpu"),
            budget_bytes=layer_sz * 10,
            planned_layers=(1,),
        )
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        returned: list[Optional[FITQMHLMoEBank]] = []
        ret_lock = threading.Lock()
        errors: list[BaseException] = []

        orig_init = FITQMHLMoEBank.__init__

        def _slow_init(self_b, *args, **kwargs):
            time.sleep(0.01)
            return orig_init(self_b, *args, **kwargs)

        def _worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                b = cache.try_admit_layer(1, src_bank)
                with ret_lock:
                    returned.append(b)
            except BaseException as exc:
                errors.append(exc)

        try:
            with patch.object(FITQMHLMoEBank, "__init__", _slow_init):
                threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)

            self.assertEqual(errors, [])
            self.assertEqual(len(returned), n_threads)
            first = returned[0]
            self.assertIsNotNone(first)
            self.assertTrue(all(b is first for b in returned))
            self.assertEqual(cache.used_bytes, layer_sz)
            self.assertEqual(cache.stats["admitted_layers"], 1)

            # Evicting layer 1 MUST bring used_bytes back to exactly 0!
            self.assertEqual(cache.evict_one(), 1)
            self.assertEqual(cache.used_bytes, 0)
        finally:
            cache.close()

    def test_multi_gpu_head_cache_concurrent_same_layer_admission(self) -> None:
        num_heads = 8
        heads = _make_synthetic_head_weights(num_heads=num_heads, num_experts=4, d_head=16, d_expert=32, seed=62)
        src_bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
        per_shard_sz = packed_head_bytes(heads[0]) * 4
        total_sz = per_shard_sz * 2

        plan = plan_head_shards(num_heads, [torch.device("cpu"), torch.device("cpu")])
        cache = MultiGPUHeadCache(
            plan,
            primary_device=torch.device("cpu"),
            shard_budgets_bytes=(per_shard_sz * 10, per_shard_sz * 10),
            planned_layers=(1,),
        )
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        returned: list[object] = []
        ret_lock = threading.Lock()
        errors: list[BaseException] = []

        from magi2_fitq.loader.gpu_head_cache import ShardedFITQ2LayerBank

        orig_sharded_init = ShardedFITQ2LayerBank.__init__
        init_calls = {"n": 0}

        def _slow_sharded_init(self_sb, *args, **kwargs):
            init_calls["n"] += 1
            time.sleep(0.01)
            return orig_sharded_init(self_sb, *args, **kwargs)

        def _worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                b = cache.try_admit_layer(1, src_bank)
                with ret_lock:
                    returned.append(b)
            except BaseException as exc:
                errors.append(exc)

        try:
            with patch.object(ShardedFITQ2LayerBank, "__init__", _slow_sharded_init):
                threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
                for t in threads:
                    self.assertFalse(t.is_alive())

            self.assertEqual(errors, [])
            self.assertEqual(init_calls["n"], 1)
            self.assertEqual(len(returned), n_threads)
            first = returned[0]
            self.assertIsNotNone(first)
            self.assertTrue(all(b is first for b in returned))
            self.assertEqual(cache.used_bytes, total_sz)
            self.assertEqual(cache.used_bytes_per_device, (per_shard_sz, per_shard_sz))
            self.assertEqual(cache.stats["admitted_layers"], 1)

            self.assertEqual(cache.evict_one(), 1)
            self.assertEqual(cache.used_bytes, 0)
            self.assertEqual(cache.used_bytes_per_device, (0, 0))
        finally:
            cache.close()


class TestP208BatchedModalityLoraVectorAlpha(unittest.TestCase):
    """P2-08: 3D batched modality LoRA preserves per-modality vector alpha & rejects bad shapes."""

    def test_3d_batched_modality_lora_per_modality_vector_alpha_exact_parity(self) -> None:
        torch.manual_seed(808)
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32).eval()
        r = 4
        strength = 0.5
        # Distinct alphas per modality (including 0.0 for modality 2 to verify exact zero scaling!)
        alpha_gu = torch.tensor([2.0, 12.0, 0.0], dtype=torch.float32)
        alpha_dn = torch.tensor([6.0, 4.0, 10.0], dtype=torch.float32)

        a_gu = torch.randn(3, r, 32) * 0.1
        b_gu = torch.randn(3, 32, r) * 0.1
        a_dn = torch.randn(3, r, 16) * 0.1
        b_dn = torch.randn(3, 32, r) * 0.1

        sd = {
            "block.layers.1.mlp.modality_gate_up_proj.lora_A": a_gu,
            "block.layers.1.mlp.modality_gate_up_proj.lora_B": b_gu,
            "block.layers.1.mlp.modality_gate_up_proj.alpha": alpha_gu,
            "block.layers.1.mlp.modality_down_proj.lora_A": a_dn,
            "block.layers.1.mlp.modality_down_proj.lora_B": b_dn,
            "block.layers.1.mlp.modality_down_proj.alpha": alpha_dn,
        }
        stack = load_magi2_lora_state_dict(sd, cfg, strength_model=strength, strict_keys=True)

        # Verify distinct scales were preserved (modality 2 for gate_up had alpha=0 -> skipped!)
        gu_ads = stack.get_linear("block.layers.1.mlp.modality_gate_up_proj")
        dn_ads = stack.get_linear("block.layers.1.mlp.modality_down_proj")
        assert gu_ads is not None and dn_ads is not None
        self.assertEqual({ad.modality_idx: ad.scale for ad in gu_ads}, {0: 0.25, 1: 1.5})
        self.assertEqual({ad.modality_idx: ad.scale for ad in dn_ads}, {0: 0.75, 1: 0.5, 2: 1.25})

        x, text, coords, mod, tf, valid = _make_sample_inputs(cfg, seed=91, dtype=torch.float32)
        with torch.no_grad():
            with activate_lora_stack(stack):
                y_runtime = model(x, text, coords, mod, tf, valid)

            # Compare against exact explicitly merged per-modality weights!
            merged = copy.deepcopy(model)
            gu_w = merged.block.layers[1].mlp.modality_gate_up_proj.weight.data.view(3, 32, 32)
            dn_w = merged.block.layers[1].mlp.modality_down_proj.weight.data.view(3, 32, 16)
            for m in range(3):
                gu_w[m] += (strength * float(alpha_gu[m].item()) / float(r)) * (b_gu[m] @ a_gu[m])
                dn_w[m] += (strength * float(alpha_dn[m].item()) / float(r)) * (b_dn[m] @ a_dn[m])
            y_merged = merged(x, text, coords, mod, tf, valid)

            # Also verify this differs significantly from the buggy first-element-only scaling!
            buggy = copy.deepcopy(model)
            b_gu_w = buggy.block.layers[1].mlp.modality_gate_up_proj.weight.data.view(3, 32, 32)
            b_dn_w = buggy.block.layers[1].mlp.modality_down_proj.weight.data.view(3, 32, 16)
            for m in range(3):
                b_gu_w[m] += (strength * float(alpha_gu[0].item()) / float(r)) * (b_gu[m] @ a_gu[m])
                b_dn_w[m] += (strength * float(alpha_dn[0].item()) / float(r)) * (b_dn[m] @ a_dn[m])
            y_buggy = buggy(x, text, coords, mod, tf, valid)

        self.assertLess((y_runtime - y_merged).abs().max().item(), 1e-5)
        self.assertGreater((y_runtime - y_buggy).abs().max().item(), 1e-3)

    def test_3d_batched_modality_lora_scalar_alpha_compat_and_bad_alpha_rejection(self) -> None:
        cfg = _tiny_moe_config(variant="flagship", swiglu_layout="chunked")
        r = 4
        a_gu = torch.randn(3, r, 32) * 0.1
        b_gu = torch.randn(3, 32, r) * 0.1

        # Backward compatibility: 0D scalar tensor, 1-element 1D tensor, and metadata fallback!
        for alpha_val in (torch.tensor(8.0), torch.tensor([8.0]), None):
            sd = {
                "block.layers.1.mlp.modality_gate_up_proj.lora_A": a_gu,
                "block.layers.1.mlp.modality_gate_up_proj.lora_B": b_gu,
            }
            if alpha_val is not None:
                sd["block.layers.1.mlp.modality_gate_up_proj.alpha"] = alpha_val
            stack = load_magi2_lora_state_dict(
                sd, cfg, strength_model=0.5, metadata={"lora_alpha": "8.0"}, strict_keys=True
            )
            ads = stack.get_linear("block.layers.1.mlp.modality_gate_up_proj")
            assert ads is not None
            self.assertEqual(len(ads), 3)
            self.assertTrue(all(ad.scale == 1.0 for ad in ads))

        # Reject mismatched lengths, >1D shapes, empty tensors, and non-finite elements!
        bad_alphas = [
            torch.tensor([2.0, 4.0]),  # length 2 != 3
            torch.tensor([2.0, 4.0, 6.0, 8.0]),  # length 4 != 3
            torch.ones(3, 1),  # 2D shape
            torch.tensor([]),  # empty
            torch.tensor([2.0, float("nan"), 6.0]),  # non-finite
        ]
        for bad in bad_alphas:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for bad alpha shape {tuple(bad.shape)}"):
                load_magi2_lora_state_dict(
                    {
                        "block.layers.1.mlp.modality_gate_up_proj.lora_A": a_gu,
                        "block.layers.1.mlp.modality_gate_up_proj.lora_B": b_gu,
                        "block.layers.1.mlp.modality_gate_up_proj.alpha": bad,
                    },
                    cfg,
                    strict_keys=True,
                )

        # Single-modality 2D linear also rejects non-scalar alpha tensor!
        with self.assertRaises(ValueError):
            load_magi2_lora_state_dict(
                {
                    "block.layers.1.attention.linear_proj.lora_A.weight": torch.randn(r, 32),
                    "block.layers.1.attention.linear_proj.lora_B.weight": torch.randn(32, r),
                    "block.layers.1.attention.linear_proj.alpha": torch.tensor([4.0, 8.0]),
                },
                cfg,
                strict_keys=True,
            )


class TestRound2AstraInferenceFollowUps(unittest.TestCase):
    """Round-2 Astra follow-up regressions: NEW-P1-03/04/05, NEW-P2-01/02, and P2-06 live VRAM race."""

    def test_new_p1_03_model_loader_propagates_full_worker_policies_to_executor(self) -> None:
        from magi2_fitq.loader import model_loader as ml_mod
        from magi2_fitq.runtime_policy import WorkerDevicePolicy

        cfg = _tiny_4moe_cfg()
        with tempfile.TemporaryDirectory() as td:
            _, ckpt_dir = _write_tiny_4moe_checkpoint(Path(td), cfg)
            cuda0 = torch.device("cuda", 0)
            cuda1 = torch.device("cuda", 1)

            # Construct realistic primary (24 GB, high_vram, autotune=True, slots=2) vs
            # memory-constrained 16 GB secondary (high_vram=True gate OR tight free VRAM -> autotune=False, slots=1)!
            wp0 = WorkerDevicePolicy(
                device=cuda0,
                high_vram=True,
                gpu_cache_bytes=4 * GiB,
                reserve_vram_bytes=2 * GiB,
                workspace_bytes=4 * GiB,
                gemm_autotune=True,
                head_buffer_slots=2,
            )
            wp1 = WorkerDevicePolicy(
                device=cuda1,
                high_vram=True,
                gpu_cache_bytes=0,
                reserve_vram_bytes=2 * GiB,
                workspace_bytes=256 * MiB,
                gemm_autotune=False,
                head_buffer_slots=1,
            )
            captured_hp_kwargs: dict[str, object] = {}
            orig_hp_init = HeadParallelMoEExecutor.__init__

            def _spy_hp_init(self_hp, *args, **kwargs):
                captured_hp_kwargs.update(kwargs)
                kwargs.setdefault("_device_mem_info", {0: (22 * GiB, 24 * GiB), 1: (13 * GiB, 16 * GiB)})
                return orig_hp_init(self_hp, *args, **kwargs)

            with (
                patch.object(ml_mod, "parse_moe_devices", return_value=[cuda0, cuda1]),
                patch.object(ml_mod, "resolve_multi_gpu_worker_policies", return_value=([wp0, wp1], 0)),
                patch.object(HeadParallelMoEExecutor, "__init__", _spy_hp_init),
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.cuda.mem_get_info", return_value=(22 * GiB, 24 * GiB)),
                patch("torch.cuda.memory_reserved", return_value=0),
                patch("torch.cuda.memory_allocated", return_value=0),
                patch.object(
                    ml_mod,
                    "resolve_runtime_policy",
                    return_value=Magi2RuntimePolicy(
                        performance_mode="high_vram",
                        high_vram=True,
                        gpu_cache_bytes=4 * GiB,
                        workspace_bytes=4 * GiB,
                        workspace_cap_bytes=4 * GiB,
                        gemm_autotune=True,
                    ),
                ),
            ):
                handle = load_magi2_fitq2_checkpoint(
                    ckpt_dir,
                    load_mode="nvme_streaming",
                    device=cuda0,
                    dtype=torch.float32,
                    core_offload="layer",
                    performance_mode="high_vram",
                    moe_devices="cuda:0,cuda:1",
                )
                try:
                    hp = handle.head_parallel_executor
                    self.assertIsNotNone(hp)
                    assert hp is not None
                    self.assertIn("worker_policies", captured_hp_kwargs)
                    self.assertEqual(hp.worker_gemm_autotune, (True, False))
                    self.assertEqual(hp.worker_head_buffer_slots, (2, 1))
                    self.assertEqual(hp.worker_workspace_bytes, (4 * GiB, 256 * MiB))
                    self.assertTrue(hp._resolve_shard_autotune(0, True))
                    self.assertFalse(hp._resolve_shard_autotune(1, True))
                    self.assertEqual(hp._resolve_shard_head_buffer_slots(0, 2, None), 2)
                    self.assertEqual(hp._resolve_shard_head_buffer_slots(1, 2, None), 1)
                finally:
                    handle.close()

    def test_new_p1_04_oom_on_smallest_secondary_reduces_secondary_workspace_strictly(self) -> None:
        # Primary has 4 GiB workspace, secondary has 128 MiB workspace, 1 slot, autotune=False.
        # On OOM retry attempt 1, primary drops to 256 MiB, and secondary MUST drop to 64 MiB (NOT repeat 128 MiB)!
        moe = _mini_moe_module(num_heads=4, num_experts=4, d_head=16, d_exp=32)
        heads_l1 = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=505)
        src_bank = FITQMHLMoEBank(heads_l1, head_buffer_slots=2)

        dev_p = torch.device("cpu")
        dev_s = torch.device("cpu")
        plan = plan_head_shards(4, [dev_p, dev_s])
        hp_exec = HeadParallelMoEExecutor(
            plan,
            primary_device=torch.device("cuda", 0),  # distinct from dev_s so shard 1 executes secondary branch!
            worker_workspace_bytes=(4 * GiB, 128 * MiB),
            worker_gemm_autotune=(True, False),
            worker_head_buffer_slots=(2, 1),
            worker_high_vram=(True, False),
        )
        # Re-bind shard 0 as primary_device match via explicit attributes for CPU-only execution:
        hp_exec.worker_high_vram = (True, False)
        hp_exec.worker_workspace_bytes = (4 * GiB, 128 * MiB)
        hp_exec.worker_gemm_autotune = (True, False)
        hp_exec.worker_head_buffer_slots = (2, 1)

        try:
            # Direct unit check of attempt 0 -> 1 -> 2 on secondary shard:
            self.assertEqual(hp_exec._resolve_shard_workspace(1, dev_s, 4 * GiB, oom_fallback=False, oom_retry_attempt=0), 128 * MiB)
            self.assertEqual(hp_exec._resolve_shard_workspace(1, dev_s, 256 * MiB, oom_fallback=True, oom_retry_attempt=1), 64 * MiB)
            self.assertEqual(hp_exec._resolve_shard_workspace(1, dev_s, 128 * MiB, oom_fallback=True, oom_retry_attempt=2), 32 * MiB)

            # End-to-end through MultiHeadMoE.forward() when secondary OOMs at 128 MiB!
            streamer = _FakeStreamer({1: src_bank})
            policy = Magi2RuntimePolicy(
                performance_mode="high_vram",
                high_vram=True,
                workspace_bytes=4 * GiB,
                workspace_cap_bytes=4 * GiB,
                gemm_autotune=True,
            )
            moe.attach_streamer(streamer)
            moe.attach_runtime_policy(policy)
            moe.attach_head_parallel_executor(hp_exec)

            x = torch.randn(6, 64, dtype=torch.bfloat16)
            seen_prim_ws: list[Optional[int]] = []
            seen_sec_ws: list[Optional[int]] = []
            ws_lock = threading.Lock()
            orig_fwd = FITQMHLMoEBank.forward

            def _oom_secondary_once(self_b, *args, **kwargs):
                ws = kwargs.get("max_activation_bytes")
                # Identify primary shard (heads 0,1) vs secondary shard (heads 2,3) by head object identity!
                is_secondary = self_b.heads[0] is src_bank.heads[2]
                with ws_lock:
                    if is_secondary:
                        seen_sec_ws.append(ws)
                        first = len(seen_sec_ws) == 1
                    else:
                        seen_prim_ws.append(ws)
                        first = False
                if is_secondary and first and ws == 128 * MiB:
                    raise torch.cuda.OutOfMemoryError("Secondary 128 MiB OOM")
                return orig_fwd(self_b, *args, **kwargs)

            with patch.object(FITQMHLMoEBank, "forward", _oom_secondary_once):
                with torch.no_grad():
                    out = moe(x)

            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(seen_prim_ws, [4 * GiB, 256 * MiB])
            self.assertEqual(seen_sec_ws, [128 * MiB, 64 * MiB])
        finally:
            hp_exec.close()

    def test_new_p1_05_mhc_event_record_failure_never_syncs_unrecorded_event_and_drops_dirty_lease(self) -> None:
        torch.manual_seed(72)
        n_streams, dim, t_len = 4, 16, 8
        mhc = FlagshipHyperConnection(n_streams, dim, num_modality=1, sinkhorn_iters=5).eval()
        s_a = torch.full((t_len, n_streams, dim), 1.5, dtype=torch.float32)
        out_a = torch.full((t_len, dim), 0.75, dtype=torch.float32)
        ctx = ForwardContext(torch.zeros(t_len, dtype=torch.long), t_len)
        with torch.no_grad():
            hp_ref, hr_ref, _ = mhc.pre(s_a, ctx, chunk_rows=4)

        fake_dev = torch.device("cuda:0")
        orig_tensor_to = torch.Tensor.to
        orig_module_to = torch.nn.Module.to

        def _fake_to(self_t, *args, **kwargs):
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a for a in args
            )
            new_kwargs = dict(kwargs)
            dev_kw = new_kwargs.get("device")
            if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                new_kwargs["device"] = torch.device("cpu")
            new_kwargs.pop("non_blocking", None)
            return orig_tensor_to(self_t, *new_args, **new_kwargs)

        def _fake_mod_to(self_m, *args, **kwargs):
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a for a in args
            )
            return orig_module_to(self_m, *new_args, **kwargs)

        # Case 1: Event.record() fails AND stream.synchronize() ALSO fails -> MUST NOT call event.synchronize()
        # (our _FakeCudaEvent raises AssertionError if unrecorded!) AND MUST drop dirty `mhc_s` lease!
        for op_name in ("pre", "post"):
            pool_drop = LeasedPinnedBufferPool(
                max_idle_per_key=8,
                alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
            )
            bad_stream = _FakeCudaStream(fake_dev, fail_on_sync=True)
            with (
                patch.object(mhc_mod, "_MHC_PIN_POOL", pool_drop),
                patch.object(torch.Tensor, "to", _fake_to),
                patch.object(torch.nn.Module, "to", _fake_mod_to),
                patch.object(torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(fail_on_record=True)),
                patch.object(torch.cuda, "current_stream", return_value=bad_stream),
            ):
                with self.assertRaisesRegex(RuntimeError, "record failure"):
                    if op_name == "pre":
                        mhc.pre(s_a, ctx, chunk_rows=4, exec_device=fake_dev)
                    else:
                        FlagshipHyperConnection.post_inplace_chunked(
                            s_a.clone(), out_a, hp_ref, hr_ref, chunk_rows=4, exec_device=fake_dev
                        )
            # Dirty `mhc_s` lease whose DMA started MUST be discarded (never returned to pool)!
            self.assertEqual(
                pool_drop.idle_count(("cuda:0", "mhc_s", torch.float32)),
                0,
                f"Dirty mhc_s lease leaked back into pool on {op_name} record+sync error",
            )

        # Case 1b: Failure specifically on the SECOND event (`mix_ev` in `pre`, `out_ev` in `post`) drops dirty lease!
        for op_name, dirty_tag in (("pre", "mhc_mix"), ("post", "mhc_out")):
            pool_drop2 = LeasedPinnedBufferPool(
                max_idle_per_key=8,
                alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
            )
            ev_count = {"n": 0}

            def _fail_second_ev():
                ev_count["n"] += 1
                return _FakeCudaEvent(fail_on_record=(ev_count["n"] == 2))

            bad_stream2 = _FakeCudaStream(fake_dev, fail_on_sync=True)
            with (
                patch.object(mhc_mod, "_MHC_PIN_POOL", pool_drop2),
                patch.object(torch.Tensor, "to", _fake_to),
                patch.object(torch.nn.Module, "to", _fake_mod_to),
                patch.object(torch.cuda, "Event", side_effect=_fail_second_ev),
                patch.object(torch.cuda, "current_stream", return_value=bad_stream2),
            ):
                with self.assertRaisesRegex(RuntimeError, "record failure"):
                    if op_name == "pre":
                        mhc.pre(s_a, ctx, chunk_rows=4, exec_device=fake_dev)
                    else:
                        FlagshipHyperConnection.post_inplace_chunked(
                            s_a.clone(), out_a, hp_ref, hr_ref, chunk_rows=4, exec_device=fake_dev
                        )
            self.assertEqual(
                pool_drop2.idle_count(("cuda:0", dirty_tag, torch.float32)),
                0,
                f"Dirty {dirty_tag} lease leaked back into pool on {op_name} record+sync error",
            )

        # Case 2: Event.record() fails BUT stream.synchronize() succeeds -> stream IS synchronized, no unrecorded event sync!
        pool_sync = LeasedPinnedBufferPool(
            max_idle_per_key=8,
            alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
        )
        ok_stream = _FakeCudaStream(fake_dev, fail_on_sync=False)
        with (
            patch.object(mhc_mod, "_MHC_PIN_POOL", pool_sync),
            patch.object(torch.Tensor, "to", _fake_to),
            patch.object(torch.nn.Module, "to", _fake_mod_to),
            patch.object(torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(fail_on_record=True)),
            patch.object(torch.cuda, "current_stream", return_value=ok_stream),
        ):
            with self.assertRaisesRegex(RuntimeError, "record failure"):
                mhc.pre(s_a, ctx, chunk_rows=4, exec_device=fake_dev)
        self.assertTrue(ok_stream.synced)

    def test_p2_06_concurrent_different_layer_admission_respects_live_vram_reserve(self) -> None:
        heads_1 = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=701)
        heads_2 = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=702)
        bank_1 = FITQMHLMoEBank(heads_1, head_buffer_slots=1)
        bank_2 = FITQMHLMoEBank(heads_2, head_buffer_slots=1)
        layer_sz = packed_layer_bytes(heads_1)
        reserve = 1 * GiB
        # Live free VRAM has headroom for ONLY 1 layer (`reserve + 1.5 * layer_sz`), even though budget allows 10!
        tight_free = reserve + layer_sz + (layer_sz // 2)

        # 1. StaticGPULayerCache — deterministic Event coordination (no sleep race!)
        cuda0 = torch.device("cuda", 0)
        cache = StaticGPULayerCache(
            device=cuda0,
            budget_bytes=layer_sz * 10,
            planned_layers=(1, 2),
            reserve_vram_bytes=reserve,
        )
        t1_in_copy = threading.Event()
        release_t1 = threading.Event()
        orig_hw_to = Fitq2HeadWeights.to

        def _coordinated_cpu_to(self_hw, dev, *, non_blocking=False):
            t1_in_copy.set()
            release_t1.wait(timeout=5.0)
            return orig_hw_to(self_hw, torch.device("cpu"), non_blocking=False)

        results: dict[int, Optional[FITQMHLMoEBank]] = {}
        errors: list[BaseException] = []

        def _admit_static(li: int, bk: FITQMHLMoEBank) -> None:
            try:
                results[li] = cache.try_admit_layer(li, bk)
            except BaseException as exc:
                errors.append(exc)

        @contextmanager
        def _noop_ctx(*a, **k):
            yield

        with (
            patch("torch.cuda.mem_get_info", return_value=(tight_free, 24 * GiB)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.device", _noop_ctx),
            patch("torch.cuda.stream", _noop_ctx),
            patch("torch.cuda.current_stream", return_value=_FakeCudaStream(cuda0)),
            patch("torch.cuda.Event", _FakeCudaEvent),
            patch.object(Fitq2HeadWeights, "to", _coordinated_cpu_to),
            patch.object(Fitq2HeadWeights, "record_stream", lambda *a, **k: None),
        ):
            try:
                t1 = threading.Thread(target=_admit_static, args=(1, bank_1))
                t1.start()
                self.assertTrue(t1_in_copy.wait(timeout=5.0), "t1 never entered H2D copy")
                # While t1 deterministically holds an active in-flight reservation, t2 MUST be rejected!
                res2 = cache.try_admit_layer(2, bank_2)
                release_t1.set()
                t1.join(timeout=10.0)
                self.assertEqual(errors, [])
                self.assertIsNotNone(results.get(1))
                self.assertIsNone(res2, "Second concurrent admission violated live reserve while t1 was in-flight!")
                self.assertEqual(cache.used_bytes, layer_sz)
            finally:
                release_t1.set()
                cache.close()

        # 2. MultiGPUHeadCache — deterministic Event coordination & close() INSIDE CUDA mock context!
        cuda1 = torch.device("cuda", 1)
        plan = plan_head_shards(4, [cuda0, cuda1])
        per_shard_sz = packed_head_bytes(heads_1[0]) * 2
        tight_shard_free = reserve + per_shard_sz + (per_shard_sz // 2)
        t1_m_in_copy = threading.Event()
        release_t1_m = threading.Event()

        def _coordinated_m_to(self_hw, dev, *, non_blocking=False):
            t1_m_in_copy.set()
            release_t1_m.wait(timeout=5.0)
            return orig_hw_to(self_hw, torch.device("cpu"), non_blocking=False)

        mresults: dict[int, object] = {}
        merrors: list[BaseException] = []

        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.mem_get_info", return_value=(tight_shard_free, 24 * GiB)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.device", _noop_ctx),
            patch("torch.cuda.stream", _noop_ctx),
            patch("torch.cuda.current_stream", return_value=_FakeCudaStream(cuda0)),
            patch("torch.cuda.Event", _FakeCudaEvent),
            patch.object(Fitq2HeadWeights, "to", _coordinated_m_to),
            patch.object(Fitq2HeadWeights, "record_stream", lambda *a, **k: None),
        ):
            mcache = MultiGPUHeadCache(
                plan,
                primary_device=cuda0,
                shard_budgets_bytes=(per_shard_sz * 10, per_shard_sz * 10),
                shard_reserves_bytes=(reserve, reserve),
                planned_layers=(1, 2),
            )
            try:
                def _admit_multi(li: int, bk: FITQMHLMoEBank) -> None:
                    try:
                        mresults[li] = mcache.try_admit_layer(li, bk)
                    except BaseException as exc:
                        merrors.append(exc)

                t1 = threading.Thread(target=_admit_multi, args=(1, bank_1))
                t1.start()
                self.assertTrue(t1_m_in_copy.wait(timeout=5.0), "MultiGPU t1 never entered H2D copy")
                res2_m = mcache.try_admit_layer(2, bank_2)
                release_t1_m.set()
                t1.join(timeout=10.0)
                self.assertEqual(merrors, [])
                self.assertIsNotNone(mresults.get(1))
                self.assertIsNone(res2_m, "Concurrent MultiGPUHeadCache admission violated live reserve!")
                self.assertEqual(mcache.used_bytes_per_device, (per_shard_sz, per_shard_sz))
            finally:
                release_t1_m.set()
                mcache.close()

    def test_new_p2_01_unknown_host_ram_refuses_resident_and_positive_reserve_hybrid(self) -> None:
        total = 40 * GiB
        max_l = 4 * GiB
        # Unknown avail RAM + nonzero reserve -> MUST refuse BOTH resident AND hybrid (fail closed to nvme_streaming)!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=80 * GiB,
                ram_reserve_bytes=8 * GiB,
                avail_ram_bytes=None,
            ),
            "nvme_streaming",
        )
        # Unknown avail RAM + zero reserve -> still MUST NEVER select automatic resident (caps at hybrid)!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=80 * GiB,
                ram_reserve_bytes=0,
                avail_ram_bytes=None,
            ),
            "hybrid",
        )

    def test_new_p2_02_worker_high_vram_with_unavailable_telemetry_demotes_without_assert(self) -> None:
        cuda0 = torch.device("cuda", 0)
        cuda1 = torch.device("cuda", 1)
        plan = plan_head_shards(8, [cuda0, cuda1])
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.mem_get_info", side_effect=RuntimeError("CUDA query unavailable")),
        ):
            exec_hp = HeadParallelMoEExecutor(
                plan,
                primary_device=cuda0,
                worker_high_vram=(True, True),
                worker_workspace_bytes=(4 * GiB, 4 * GiB),
                _device_mem_info={0: (22 * GiB, 24 * GiB)},  # shard 1 telemetry missing!
            )
            try:
                self.assertEqual(exec_hp.worker_high_vram, (True, False))
                self.assertFalse(exec_hp._resolve_shard_autotune(1, True))
                self.assertEqual(exec_hp._resolve_shard_head_buffer_slots(1, 2, None), 1)
                sec_ws = exec_hp._resolve_shard_workspace(1, cuda1, 4 * GiB)
                self.assertIsNotNone(sec_ws)
                self.assertLessEqual(int(sec_ws), 256 * MiB)
            finally:
                exec_hp.close()

    # ------------------------------------------------------------------
    # Round-3 Astra follow-up regressions (R3-P1-06/07, R3-P2-01/02, P1-06, P2-05)
    # ------------------------------------------------------------------
    def test_r3_p1_06_mhc_never_mutates_proj_device_and_propagates_final_sync_error(self) -> None:
        torch.manual_seed(91)
        mhc = FlagshipHyperConnection(4, 16, num_modality=1, sinkhorn_iters=5).eval()
        s_a = torch.randn(8, 4, 16, dtype=torch.float32)
        ctx = ForwardContext(torch.zeros(8, dtype=torch.long), 8)
        fake_dev = torch.device("cuda:0")

        orig_tensor_to = torch.Tensor.to

        def _fake_to(self_t, *args, **kwargs):
            new_args = tuple(
                torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a for a in args
            )
            new_kwargs = dict(kwargs)
            dev_kw = new_kwargs.get("device")
            if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                new_kwargs["device"] = torch.device("cpu")
            new_kwargs.pop("non_blocking", None)
            return orig_tensor_to(self_t, *new_args, **new_kwargs)

        # 1. `self.proj.to()` MUST NEVER be called (no shared module device migration race)!
        with (
            patch.object(mhc.proj, "to", side_effect=AssertionError("BUG: mhc.proj.to() mutated shared module!")),
            patch.object(torch.Tensor, "to", _fake_to),
            patch.object(torch.cuda, "Event", _FakeCudaEvent),
            patch.object(torch.cuda, "current_stream", return_value=_FakeCudaStream(fake_dev)),
        ):
            hp, hr, mix = mhc.pre(s_a, ctx, chunk_rows=4, exec_device=fake_dev)
            self.assertEqual(mhc.proj.weight.device.type, "cpu")
            self.assertTrue(torch.isfinite(hp).all() and torch.isfinite(hr).all() and torch.isfinite(mix).all())

        # 2. Final cleanup sync error when body succeeded MUST propagate (not be silently swallowed)!
        pool_sync_err = LeasedPinnedBufferPool(
            max_idle_per_key=8,
            alloc_fn=lambda nb: torch.empty((nb,), dtype=torch.uint8),
        )
        ev_n = {"n": 0}

        def _fail_final_s_ev():
            ev_n["n"] += 1
            # On single chunk (chunk_rows=8): ev 1 is s_ev (only synced in finally!), ev 2 is mix_ev (synced in body).
            return _FakeCudaEvent(fail_on_sync=(ev_n["n"] == 1))

        with (
            patch.object(mhc_mod, "_MHC_PIN_POOL", pool_sync_err),
            patch.object(torch.Tensor, "to", _fake_to),
            patch.object(torch.cuda, "Event", side_effect=_fail_final_s_ev),
            patch.object(torch.cuda, "current_stream", return_value=_FakeCudaStream(fake_dev)),
        ):
            with self.assertRaisesRegex(RuntimeError, "event sync failure"):
                mhc.pre(s_a, ctx, chunk_rows=8, exec_device=fake_dev)
        self.assertEqual(pool_sync_err.idle_count(("cuda:0", "mhc_s", torch.float32)), 0)

    def test_r3_p1_07_head_parallel_prioritizes_fatal_error_over_oom_and_safe_close(self) -> None:
        plan = plan_head_shards(4, [torch.device("cpu"), torch.device("cpu")])
        exec_hp = HeadParallelMoEExecutor(plan, primary_device=torch.device("cpu"))
        try:
            heads = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=92)
            bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
            x_h = torch.randn(4, 4, 16, dtype=torch.bfloat16)
            rw = torch.randn(16, 16, dtype=torch.float32)

            def _mixed_errors(self_b, *args, **kwargs):
                if self_b.heads[0] is bank.heads[0]:
                    raise torch.cuda.OutOfMemoryError("Shard 0 recoverable OOM")
                raise RuntimeError("Shard 1 fatal CUDA illegal memory access")

            with patch.object(FITQMHLMoEBank, "forward", _mixed_errors):
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    exec_hp.forward(bank, x_h, rw, None, top_k=2, route_scale=1.0)

            # R4-P1-06: Concurrent close() MUST wait for active forward() to complete gathering cleanly!
            in_fwd = threading.Event()
            release_fwd = threading.Event()
            orig_fwd = FITQMHLMoEBank.forward

            def _paused_fwd(self_b, *a, **kw):
                in_fwd.set()
                release_fwd.wait(timeout=5.0)
                return orig_fwd(self_b, *a, **kw)

            fwd_res: list[object] = []
            fwd_errs: list[BaseException] = []
            close_done = threading.Event()
            with patch.object(FITQMHLMoEBank, "forward", _paused_fwd):
                t_fwd = threading.Thread(
                    target=lambda: (
                        fwd_res.append(exec_hp.forward(bank, x_h, rw, None, top_k=2, route_scale=1.0))
                    )
                )
                t_fwd.start()
                self.assertTrue(in_fwd.wait(timeout=5.0))
                t_cls = threading.Thread(target=lambda: (exec_hp.close(), close_done.set()))
                t_cls.start()
                # close() must stay blocked while forward() is still active!
                self.assertFalse(close_done.wait(timeout=0.05))
                release_fwd.set()
                t_fwd.join(timeout=10.0)
                t_cls.join(timeout=10.0)
                self.assertFalse(t_fwd.is_alive())
                self.assertFalse(t_cls.is_alive())
            self.assertEqual(fwd_errs, [])
            self.assertEqual(len(fwd_res), 1)
            self.assertTrue(close_done.is_set())
        finally:
            exec_hp.close()

    def test_r4_p1_07_low_vram_primary_workspace_never_increases_on_oom_and_r4_p2_09_interop(self) -> None:
        from magi2_fitq import fitq_interop

        # R4-P2-09: `is_v2_encoder_runtime_available` is enforced in quantizer prewarm, not blocking inference interop!
        self.assertNotIn(("cuda_rt", "is_v2_encoder_runtime_available"), fitq_interop._REQUIRED_ATTRS)

        # R4-P1-07: Low-VRAM primary (64 MiB) MUST shrink to 32 MiB on OOM retry (NEVER increase to 128 MiB!)
        # and demoted primary MUST NOT be overridden upward by a caller's 512 MiB workspace!
        cuda0 = torch.device("cuda", 0)
        cuda1 = torch.device("cuda", 1)
        plan = plan_head_shards(4, [cuda0, cuda1])
        with patch("torch.cuda.is_available", return_value=False):
            exec_lo = HeadParallelMoEExecutor(
                plan,
                primary_device=cuda0,
                worker_high_vram=(False, True),
                _device_mem_info={0: (1 * GiB, 4 * GiB), 1: (16 * GiB, 24 * GiB)},
            )
            try:
                self.assertEqual(exec_lo.worker_workspace_bytes[0], 64 * MiB)
                # Normal call with caller's 512 MiB must stay capped at 64 MiB for demoted primary!
                self.assertEqual(exec_lo._resolve_shard_workspace(0, cuda0, 512 * MiB), 64 * MiB)
                # OOM retry with caller passing 128 MiB must shrink 64 MiB -> 32 MiB (NEVER 128 MiB!)
                self.assertEqual(
                    exec_lo._resolve_shard_workspace(0, cuda0, 128 * MiB, oom_fallback=True, oom_retry_attempt=1),
                    32 * MiB,
                )
            finally:
                exec_lo.close()

    def test_r3_p2_01_and_p1_06_gpu_cache_clear_invalidates_inflight_and_propagates_non_oom(self) -> None:
        heads = _make_synthetic_head_weights(num_heads=4, num_experts=4, d_head=16, d_expert=32, seed=93)
        bank = FITQMHLMoEBank(heads, head_buffer_slots=1)
        layer_sz = packed_layer_bytes(heads)
        cuda0 = torch.device("cuda", 0)

        @contextmanager
        def _noop_ctx(*a, **k):
            yield

        # 1. `clear()` during in-flight admission MUST invalidate BOTH the active copier (Caller A) AND
        #    any concurrent waiter (Caller B) via entry generation — B MUST NOT refill the cleared cache!
        in_copy = threading.Event()
        release_copy = threading.Event()
        orig_hw_to = Fitq2HeadWeights.to

        def _paused_to(self_hw, dev, *, non_blocking=False):
            in_copy.set()
            release_copy.wait(timeout=5.0)
            return orig_hw_to(self_hw, torch.device("cpu"), non_blocking=False)

        with (
            patch("torch.cuda.mem_get_info", return_value=(16 * GiB, 24 * GiB)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.device", _noop_ctx),
            patch("torch.cuda.current_stream", return_value=_FakeCudaStream(cuda0)),
            patch.object(Fitq2HeadWeights, "to", _paused_to),
            patch.object(Fitq2HeadWeights, "record_stream", lambda *a, **k: None),
        ):
            cache = StaticGPULayerCache(device=cuda0, budget_bytes=layer_sz * 4, planned_layers=(1,), reserve_vram_bytes=1 * GiB)
            try:
                out_a: list[object] = []
                out_b: list[object] = []
                t_a = threading.Thread(target=lambda: out_a.append(cache.try_admit_layer(1, bank)))
                t_a.start()
                self.assertTrue(in_copy.wait(timeout=5.0))
                # Start Caller B while A holds `_inflight_events[1]`, wait until B is parked on `wait_ev`
                b_started = threading.Event()
                orig_wait = threading.Event.wait
                b_waiting = threading.Event()

                def _spy_wait(self_ev, timeout=None):
                    if threading.current_thread() is t_b:
                        b_waiting.set()
                    return orig_wait(self_ev, timeout)

                with patch.object(threading.Event, "wait", _spy_wait):
                    t_b = threading.Thread(target=lambda: (b_started.set(), out_b.append(cache.try_admit_layer(1, bank))))
                    t_b.start()
                    self.assertTrue(b_started.wait(timeout=5.0))
                    self.assertTrue(b_waiting.wait(timeout=5.0))
                    cache.clear()  # Emergency OOM clear while A is copying & B is waiting!
                    release_copy.set()
                    t_a.join(timeout=10.0)
                    t_b.join(timeout=10.0)
                self.assertFalse(t_a.is_alive())
                self.assertFalse(t_b.is_alive())
                self.assertEqual(out_a, [None], "Stale in-flight admission A committed AFTER clear()!")
                self.assertEqual(out_b, [None], "Waiter B refilled cache AFTER clear()!")
                self.assertEqual(cache.used_bytes, 0)
                self.assertEqual(cache.cached_layer_ids, set())
            finally:
                release_copy.set()
                cache.close()

        # 1b. Same two-caller clear() invalidation on MultiGPUHeadCache (`R4-P1-09`)!
        in_copy_m = threading.Event()
        release_copy_m = threading.Event()

        def _paused_to_m(self_hw, dev, *, non_blocking=False):
            in_copy_m.set()
            release_copy_m.wait(timeout=5.0)
            return orig_hw_to(self_hw, torch.device("cpu"), non_blocking=False)

        plan_mg = plan_head_shards(4, [cuda0, torch.device("cuda", 1)])
        with (
            patch("torch.cuda.mem_get_info", return_value=(16 * GiB, 24 * GiB)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.device", _noop_ctx),
            patch("torch.cuda.current_stream", return_value=_FakeCudaStream(cuda0)),
            patch.object(Fitq2HeadWeights, "to", _paused_to_m),
            patch.object(Fitq2HeadWeights, "record_stream", lambda *a, **k: None),
        ):
            mcache = MultiGPUHeadCache(
                plan_mg,
                primary_device=cuda0,
                shard_budgets_bytes=(layer_sz * 4, layer_sz * 4),
                planned_layers=(1,),
                shard_reserves_bytes=(1 * GiB, 1 * GiB),
            )
            try:
                mout_a: list[object] = []
                mout_b: list[object] = []
                mt_a = threading.Thread(target=lambda: mout_a.append(mcache.try_admit_layer(1, bank)))
                mt_a.start()
                self.assertTrue(in_copy_m.wait(timeout=5.0))
                mb_waiting = threading.Event()
                orig_wait2 = threading.Event.wait

                def _spy_wait_m(self_ev, timeout=None):
                    if threading.current_thread() is mt_b:
                        mb_waiting.set()
                    return orig_wait2(self_ev, timeout)

                with patch.object(threading.Event, "wait", _spy_wait_m):
                    mt_b = threading.Thread(target=lambda: mout_b.append(mcache.try_admit_layer(1, bank)))
                    mt_b.start()
                    self.assertTrue(mb_waiting.wait(timeout=5.0))
                    mcache.clear()
                    release_copy_m.set()
                    mt_a.join(timeout=10.0)
                    mt_b.join(timeout=10.0)
                self.assertFalse(mt_a.is_alive())
                self.assertFalse(mt_b.is_alive())
                self.assertEqual(mout_a, [None])
                self.assertEqual(mout_b, [None])
                self.assertEqual(mcache.used_bytes, 0)
            finally:
                release_copy_m.set()
                mcache.close()

        # 2. Non-OOM RuntimeError during transfer MUST propagate (not silently become a cache miss)!
        with (
            patch("torch.cuda.mem_get_info", return_value=(16 * GiB, 24 * GiB)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.device", _noop_ctx),
            patch("torch.cuda.current_stream", return_value=_FakeCudaStream(cuda0)),
            patch.object(Fitq2HeadWeights, "to", side_effect=RuntimeError("CUDA device-side assert")),
        ):
            cache_err = StaticGPULayerCache(device=cuda0, budget_bytes=layer_sz * 4, planned_layers=(1,))
            try:
                with self.assertRaisesRegex(RuntimeError, "device-side assert"):
                    cache_err.try_admit_layer(1, bank)
            finally:
                cache_err.close()

        # 3. Unavailable live VRAM telemetry with positive reserve MUST fail closed (refuse admission)!
        with (
            patch("torch.cuda.mem_get_info", side_effect=RuntimeError("NVML unavailable")),
            patch("torch.cuda.empty_cache"),
        ):
            cache_no_tel = StaticGPULayerCache(
                device=cuda0, budget_bytes=layer_sz * 4, planned_layers=(1,), reserve_vram_bytes=1 * GiB
            )
            try:
                self.assertIsNone(cache_no_tel.try_admit_layer(1, bank))
            finally:
                cache_no_tel.close()

    def test_r3_p2_02_and_p2_05_gpu_plan_no_bypass_and_concurrent_ram_cache_no_double_count(self) -> None:
        total = 40 * GiB
        max_l = 4 * GiB
        # P2-05 / NEW-P2-01: GPU plan MUST NOT bypass RAM budget or unknown-RAM reserve checks!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=0,
                ram_reserve_bytes=4 * GiB,
                avail_ram_bytes=128 * GiB,
                has_gpu_resident_plan=True,
            ),
            "nvme_streaming",
        )
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=total * 2,
                ram_reserve_bytes=8 * GiB,
                avail_ram_bytes=None,
                has_gpu_resident_plan=True,
            ),
            "nvme_streaming",
        )
        # GPU plan DOES cap `resident -> hybrid` when RAM budget + reserve allow caching!
        self.assertEqual(
            resolve_auto_load_mode(
                total_moe_bytes=total,
                max_layer_bytes=max_l,
                ram_cache_bytes=total * 2,
                ram_reserve_bytes=8 * GiB,
                avail_ram_bytes=128 * GiB,
                has_gpu_resident_plan=True,
            ),
            "hybrid",
        )

        # R3-P2-02: Concurrent callers missing RAM cache outside `_acquire_lock` MUST load once & count bytes once!
        cfg = _tiny_4moe_cfg()
        with tempfile.TemporaryDirectory() as td:
            _, ckpt_dir = _write_tiny_4moe_checkpoint(Path(td), cfg)
            l1_sz = (ckpt_dir / "moe_layer_01.safetensors").stat().st_size

            # 1. Fail closed on unknown host RAM during hybrid admission when reserve > 0!
            with patch.object(ns_mod, "_available_host_ram_bytes", return_value=None):
                s_unk = Magi2MoELayerStreamer(
                    ckpt_dir,
                    cfg.moe.moe_layers,
                    cfg.moe.num_heads,
                    mode="hybrid",
                    ram_cache_bytes=l1_sz * 10,
                    ram_reserve_bytes=1 * GiB,
                )
                try:
                    with s_unk.acquire_layer(1):
                        pass
                    self.assertEqual(s_unk._resident_bytes, 0)
                    self.assertEqual(len(s_unk._resident_banks), 0)
                finally:
                    s_unk.close()

            # 2. Deterministic event-controlled concurrent `acquire_layer(1)` MUST NOT duplicate disk load
            #    or double-count `_resident_bytes`, AND same-thread close/nested acquire MUST NOT deadlock (`R4-P2-05`)!
            with patch.object(ns_mod, "_available_host_ram_bytes", return_value=64 * GiB):
                s_conc = Magi2MoELayerStreamer(
                    ckpt_dir,
                    cfg.moe.moe_layers,
                    cfg.moe.num_heads,
                    mode="hybrid",
                    ram_cache_bytes=l1_sz * 10,
                    ram_reserve_bytes=1 * GiB,
                    prefetch_next=False,
                )
                try:
                    orig_load = s_conc._load_heads_from_disk
                    load_calls = {"n": 0}
                    t1_in_load = threading.Event()
                    release_t1 = threading.Event()

                    def _spy_load(li: int):
                        load_calls["n"] += 1
                        t1_in_load.set()
                        release_t1.wait(timeout=5.0)
                        return orig_load(li)

                    s_conc._load_heads_from_disk = _spy_load  # type: ignore[method-assign]
                    errs_c: list[BaseException] = []
                    t2_ready = threading.Event()

                    def _worker_t1():
                        try:
                            with s_conc.acquire_layer(1):
                                pass
                        except BaseException as exc:
                            errs_c.append(exc)

                    def _worker_t2():
                        try:
                            t2_ready.set()
                            with s_conc.acquire_layer(1):
                                pass
                        except BaseException as exc:
                            errs_c.append(exc)

                    t1 = threading.Thread(target=_worker_t1)
                    t2 = threading.Thread(target=_worker_t2)
                    t1.start()
                    # Wait until t1 is actively inside `_load_heads_from_disk` (holding `_acquire_lock`, miss observed!)
                    self.assertTrue(t1_in_load.wait(timeout=5.0))
                    # Now start t2: t2 observes initial RAM miss outside `_acquire_lock`, then blocks on `_acquire_lock`!
                    t2.start()
                    self.assertTrue(t2_ready.wait(timeout=5.0))
                    # Wait briefly until t2 is waiting on `_acquire_lock` before releasing t1
                    time.sleep(0.02)
                    release_t1.set()
                    t1.join(timeout=10.0)
                    t2.join(timeout=10.0)
                    self.assertFalse(t1.is_alive())
                    self.assertFalse(t2.is_alive())
                    self.assertEqual(errs_c, [])
                    self.assertEqual(load_calls["n"], 1, "Concurrent callers double-loaded same hybrid RAM layer!")
                    self.assertEqual(s_conc._resident_bytes, l1_sz, "Hybrid RAM cache double-counted _resident_bytes!")

                    # R4-P2-05: Nested uncached acquisition & same-thread close() inside yield MUST NOT deadlock!
                    s_conc._load_heads_from_disk = orig_load  # type: ignore[method-assign]
                    with s_conc.acquire_layer(2) as b2:
                        self.assertIsNotNone(b2)
                        with s_conc.acquire_layer(3) as b3:
                            self.assertIsNotNone(b3)
                        s_conc.close()
                finally:
                    release_t1.set()
                    s_conc.close()


if __name__ == "__main__":
    unittest.main()
