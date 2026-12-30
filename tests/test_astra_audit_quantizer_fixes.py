# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Comprehensive CPU-safe regression suite for Wave-A GPT-6.3-Astra static audit findings."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import errno
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from magi2_fitq.config import (
    Magi2Config,
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2SamplingConfig,
    magi2_preview_config,
)
from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.format import CORE_SHARD_NAME, MANIFEST_NAME, _encode_json_u8, sha256_file, verify_manifest
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.quantizer import gptaq_driver, head_ldlq, quantize_magi2, sensitivity_bpw
from magi2_fitq.quantizer.calib_flow import Block0CalibrationSample, build_flow_matching_block0_samples
from scripts import quantize_magi2_cli, quantize_qwen35_fitq2
from tests.test_activation_offload_and_core_streaming import _fast_cpu_quantize_matrix
from tests.test_quantizer_resume import _build_tiny_preview_source, _fake_probe_core


class _NotFoundError(Exception):
    """Simulates huggingface_hub EntryNotFoundError / HTTP 404."""

    def __init__(self, msg: str = "404 Not Found") -> None:
        super().__init__(msg)
        self.response = types.SimpleNamespace(status_code=404)


class TestAstraWaveAQuantizerFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0-01: Exclusive resume directory ownership & non-destructive cleanup
    # ------------------------------------------------------------------
    def test_p0_01_magi2_refuses_unowned_resume_dir_overlap_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            sens = root / "sens.json"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            # 1. Existing populated unrelated directory MUST be refused without deleting a single file!
            unrelated = root / "unrelated_user_data"
            nested = unrelated / "nested_dir"
            nested.mkdir(parents=True)
            keep_file = unrelated / "precious.txt"
            nested_file = nested / "weights.bin"
            keep_file.write_text("DO NOT DELETE", encoding="utf-8")
            nested_file.write_bytes(b"1234567890")

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(ValueError, "ownership marker"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=unrelated,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                with self.assertRaisesRegex(ValueError, "ownership marker"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        None,
                        preset_name="ultra",
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        probe_only=True,
                        save_sensitivity_path=sens,
                        resume_dir=unrelated,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
            self.assertEqual(keep_file.read_text(encoding="utf-8"), "DO NOT DELETE")
            self.assertEqual(nested_file.read_bytes(), b"1234567890")

            # 2. Symlink and overlap with source, out, and auxiliary sensitivity output MUST be refused!
            sym_rdir = root / "sym_resume"
            sym_rdir.symlink_to(unrelated)
            aux_dir = root / "aux_area"
            aux_dir.mkdir()
            aux_sens = aux_dir / "sens.json"
            with self.assertRaisesRegex(ValueError, "symlink"):
                quantize_magi2._claim_owned_resume_dir(src, out, sym_rdir, kind="quantize")
            with self.assertRaisesRegex(ValueError, "overlap source_dir"):
                quantize_magi2._claim_owned_resume_dir(src, out, src / "sub", kind="quantize")
            with self.assertRaisesRegex(ValueError, "overlap output_dir"):
                quantize_magi2._claim_owned_resume_dir(src, out, out / "sub", kind="quantize")
            with self.assertRaisesRegex(ValueError, "overlap auxiliary output"):
                quantize_magi2._claim_owned_resume_dir(
                    src, None, aux_dir, kind="probe", aux_outputs=(aux_sens,)
                )

            # 3. Even if a user drops an unowned file into a legitimately owned resume_dir later,
            #    owned-only cleanup MUST delete only owned artifacts and preserve the foreign file!
            owned_dir = root / "owned_probe.resume"
            quantize_magi2._claim_owned_resume_dir(src, None, owned_dir, kind="probe")
            (owned_dir / "resume_state.json").write_text("{}", encoding="utf-8")
            foreign = owned_dir / "user_notes.txt"
            foreign.write_text("keep me", encoding="utf-8")
            removed_dir = quantize_magi2._cleanup_owned_resume_files(
                owned_dir, ["resume_state.json"], remove_dir_if_empty=True, kind="probe"
            )
            self.assertFalse(removed_dir)
            self.assertFalse((owned_dir / "resume_state.json").exists())
            self.assertTrue(foreign.is_file())
            self.assertEqual(foreign.read_text(encoding="utf-8"), "keep me")

    def test_p0_01_qwen_refuses_unowned_resume_dir_and_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "qwen_src"
            src.mkdir()
            out = root / "qwen_out.safetensors"
            report = out.with_suffix(".report.json")
            unrelated = root / "unrelated_qwen"
            unrelated.mkdir()
            keep = unrelated / "important.safetensors"
            keep.write_bytes(b"precious-model")

            with self.assertRaisesRegex(ValueError, "ownership marker"):
                quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(
                    src, out, unrelated, aux_outputs=(report,)
                )
            self.assertEqual(keep.read_bytes(), b"precious-model")

            # Overlap with source, output, or auxiliary report path
            out_dir_sep = root / "qwen_out_dir"
            out_dir_sep.mkdir()
            out_sep = out_dir_sep / "qwen_out.safetensors"
            report_sep = out_sep.with_suffix(".report.json")
            with self.assertRaisesRegex(ValueError, "overlap source"):
                quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(src, out_sep, src)
            with self.assertRaisesRegex(ValueError, "overlap output"):
                quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(src, out_sep, out_dir_sep)
            with self.assertRaisesRegex(ValueError, "overlap auxiliary output"):
                quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(
                    src, out, out_dir_sep, aux_outputs=(report_sep,)
                )

            # Owned cleanup never deletes foreign files or calls rmtree
            rdir = root / "qwen.resume"
            quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(src, out, rdir, aux_outputs=(report,))
            (rdir / "part_non_layer.safetensors").write_bytes(b"owned")
            foreign = rdir / "foreign.txt"
            foreign.write_text("hands off", encoding="utf-8")
            removed = quantize_qwen35_fitq2._cleanup_qwen_resume_dir(rdir, ["part_non_layer.safetensors"])
            self.assertFalse(removed)
            self.assertFalse((rdir / "part_non_layer.safetensors").exists())
            self.assertTrue(foreign.is_file())

    # ------------------------------------------------------------------
    # P1-01: Multi-GPU allocator sanitizer (--device & --devices) + thread caps
    # ------------------------------------------------------------------
    def test_p1_01_multigpu_env_sanitizer_all_forms_and_inherited_threads(self) -> None:
        cases = [
            ["--devices", "all"],
            ["--devices=all"],
            ["--devices", "cuda:0,cuda:1"],
            ["--devices=cuda:0,cuda:1"],
            ["--device", "all"],
            ["--device=all"],
            ["--device", "cuda:0,cuda:1"],
            ["--device=cuda:0,cuda:1"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                env_patch = {
                    "OMP_NUM_THREADS": "32",
                    "MKL_NUM_THREADS": "64",
                    "OPENBLAS_NUM_THREADS": "32",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:true",
                }
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    quantize_magi2_cli._sanitize_multigpu_env_before_torch_import(argv)
                    self.assertEqual(os.environ["OMP_NUM_THREADS"], "4")
                    self.assertEqual(os.environ["MKL_NUM_THREADS"], "4")
                    self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "4")
                    self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "max_split_size_mb:128")
                    self.assertNotIn("PYTORCH_ALLOC_CONF", os.environ)

        # Single GPU does NOT strip expandable_segments, but STILL enforces thread cap = 4
        with mock.patch.dict(
            os.environ,
            {
                "OMP_NUM_THREADS": "16",
                "MKL_NUM_THREADS": "16",
                "OPENBLAS_NUM_THREADS": "32",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
            clear=False,
        ):
            quantize_magi2_cli._sanitize_multigpu_env_before_torch_import(["--device", "cuda:0"])
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "4")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "4")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "4")
            self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")

        # Verify CLI parser disables abbreviations (allow_abbrev=False rejects `--dev`)
        proc = subprocess.run(
            [sys.executable, str(Path(quantize_magi2_cli.__file__)), "--dev", "all", "--variant", "preview"],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unrecognized arguments: --dev", proc.stderr)

    # ------------------------------------------------------------------
    # P1-02: BF16 parenthesized arithmetic parity in cached MoE propagation
    # ------------------------------------------------------------------
    def test_p1_02_cached_bf16_moe_propagation_matches_forward_mlp_bit_exact(self) -> None:
        torch.manual_seed(17)
        cfg = Magi2Config(
            variant="preview",
            num_layers=2,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=2,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(0, 1),
            use_multimodal_rope=False,
            use_attn_sinks=True,
            swiglu_layout="interleaved",
            has_post_final_norm=True,
            mhc=Magi2MHCConfig(enabled=False, style="none", num_stream=1),
            moe=Magi2MoEConfig(
                enabled=True,
                num_experts=2,
                top_k=1,
                route_scale=1.0,
                num_heads=2,
                moe_layers=(1,),
                expert_intermediate_size=16,
                shared_expert_intermediate_size=16,
                modality_specific_expert_intermediate_size=16,
                split_merge_intermediate_size=None,
            ),
            sampling=Magi2SamplingConfig(vae_stride=(4, 4, 4), z_dim=8, time_channel_dim=16, audio_latent_fps=25.0),
        )
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.bfloat16).eval()
        layer = model.block.layers[1]

        # 1. Exact BF16 catastrophic-cancellation operands: 256 + (1 + -256) == 1.0 vs (256 + 1) + -256 == 0.0!
        s_len, d = 4, 32
        routed_const = torch.full((s_len, d), 256.0, dtype=torch.bfloat16)
        shared_const = torch.full((s_len, d), 1.0, dtype=torch.bfloat16)
        spec_const = torch.full((s_len, d), -256.0, dtype=torch.bfloat16)
        # Verify the BF16 arithmetic divergence directly
        self.assertEqual(float((routed_const + shared_const + spec_const)[0, 0].item()), 0.0)
        self.assertEqual(float((routed_const + (shared_const + spec_const))[0, 0].item()), 1.0)

        sample = Block0CalibrationSample(
            hidden=torch.zeros((s_len, d), dtype=torch.bfloat16),
            rope=torch.zeros((s_len, 16, 2), dtype=torch.float32),
            modality=torch.zeros((s_len,), dtype=torch.long),
            valid=s_len,
            sigma_video=0.5,
            sigma_audio=0.5,
        )
        st_zero = torch.zeros((s_len, d), dtype=torch.bfloat16)
        mlp_in = torch.ones((s_len, d), dtype=torch.bfloat16)
        x_norm = layer.mlp.pre_norm(mlp_in, sample.make_ctx(torch.device("cpu")).sizes)
        post_cache = [(st_zero, None, None, mlp_in, x_norm)]

        with (
            mock.patch.object(layer.mlp.merge_linear, "forward", side_effect=lambda _x: routed_const.clone()),
            mock.patch.object(layer.mlp.shared_down_proj, "forward", side_effect=lambda _x: shared_const.clone()),
            mock.patch.object(layer.mlp.modality_down_proj, "forward", side_effect=lambda _x, _sz: spec_const.clone()),
        ):
            y_cached = quantize_magi2._propagate_layer_samples(
                layer,
                [sample],
                post_attn_cache=post_cache,
                is_moe_layer=True,
                reusable_merge_in_q=[torch.zeros((s_len, d), dtype=torch.bfloat16)],
                reusable_sd_in_q=None,
                dev=torch.device("cpu"),
            )[0]
            y_ref = layer.forward_mlp_from_residual(
                st_zero, None, None, mlp_in, sample.make_ctx(torch.device("cpu"))
            )
        self.assertTrue(torch.equal(y_cached, y_ref), "Cached BF16 propagation diverged from forward_mlp_from_residual")
        self.assertEqual(float(y_cached[0, 0].item()), 1.0)

    # ------------------------------------------------------------------
    # P1-03: Digest-verified HF shard streaming, fail-closed manifest lookup, generation staging
    # ------------------------------------------------------------------
    def test_p1_03_hf_streaming_rejects_stale_shards_and_fails_closed(self) -> None:
        class _FakeOp:
            def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
                self.path_in_repo = path_in_repo
                self.path_or_fileobj = path_or_fileobj

        # 1. Fail-closed _remote_manifest_exists: 404 -> False, transient network error -> raises!
        class _NotFoundApi:
            def file_exists(self, **kw):
                raise _NotFoundError()

        class _BrokenApi:
            def file_exists(self, **kw):
                raise ConnectionError("HF API 503 Service Unavailable")

        self.assertFalse(quantize_magi2_cli._remote_manifest_exists(_NotFoundApi(), "org/repo", "sub", "main"))
        with self.assertRaisesRegex(RuntimeError, "Failed to check remote manifest"):
            quantize_magi2_cli._remote_manifest_exists(_BrokenApi(), "org/repo", "sub", "main")

        # 2. Stale HF shard with IDENTICAL filename must NEVER be trusted without matching digest!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = root / "moe_layer_01.safetensors"
            s2 = root / "moe_layer_02.safetensors"
            s1.write_bytes(b"new-generation-layer-1-bytes")
            s2.write_bytes(b"new-generation-layer-2-bytes")
            sha1 = sha256_file(s1)
            sha2 = sha256_file(s2)

            remote_store: dict[str, tuple[str, int]] = {
                # Stale shard with identical filename & SAME byte length, different SHA-256!
                "sub/.staging-g1/moe_layer_01.safetensors": ("0" * 64, len(b"new-generation-layer-1-bytes")),
                # Exact digest-matching shard (valid for resumed reuse!)
                "sub/.staging-g1/moe_layer_02.safetensors": (sha2, len(b"new-generation-layer-2-bytes")),
            }
            commits: list[list[str]] = []

            class _DigestApi:
                def list_repo_files(self, **kw):
                    return list(remote_store.keys())

                def get_paths_info(self, *, repo_id, paths, repo_type, revision):
                    out = []
                    for p in paths:
                        if p in remote_store:
                            rsha, rsz = remote_store[p]
                            out.append(
                                types.SimpleNamespace(
                                    path=p,
                                    size=rsz,
                                    lfs=types.SimpleNamespace(sha256=rsha, size=rsz),
                                )
                            )
                    return out

                def create_commit(self, *, repo_id, repo_type, operations, commit_message, **kw):
                    commits.append([op.path_in_repo for op in operations])
                    for op in operations:
                        p = Path(op.path_or_fileobj)
                        remote_store[op.path_in_repo] = (sha256_file(p), p.stat().st_size)

            # A. Fresh run (allow_remote_reuse=False): MUST ignore list_repo_files and upload BOTH!
            up_fresh = quantize_magi2_cli._IncrementalHFShardUploader(
                _DigestApi(),
                "org/repo",
                subdir="sub/.staging-g1",
                batch_layers=2,
                max_retries=1,
                base_backoff_s=0.001,
                commit_op_cls=_FakeOp,
                allow_remote_reuse=False,
            )
            self.assertEqual(up_fresh.confirmed_remote_paths, set())
            up_fresh.enqueue_shard(1, s1, s1.name, expected_sha256=sha1, expected_bytes=s1.stat().st_size)
            up_fresh.enqueue_shard(2, s2, s2.name, expected_sha256=sha2, expected_bytes=s2.stat().st_size)
            up_fresh.flush_and_join()
            self.assertEqual(
                commits,
                [["sub/.staging-g1/moe_layer_01.safetensors", "sub/.staging-g1/moe_layer_02.safetensors"]],
            )

            # B. Resumed run (allow_remote_reuse=True): stale shard 1 re-uploaded, exact-digest shard 2 reused!
            commits.clear()
            remote_store["sub/.staging-g1/moe_layer_01.safetensors"] = ("f" * 64, s1.stat().st_size)
            up_res = quantize_magi2_cli._IncrementalHFShardUploader(
                _DigestApi(),
                "org/repo",
                subdir="sub/.staging-g1",
                batch_layers=2,
                max_retries=1,
                base_backoff_s=0.001,
                commit_op_cls=_FakeOp,
                allow_remote_reuse=True,
            )
            up_res.enqueue_shard(1, s1, s1.name, expected_sha256=sha1, expected_bytes=s1.stat().st_size)
            up_res.enqueue_shard(2, s2, s2.name, expected_sha256=sha2, expected_bytes=s2.stat().st_size)
            up_res.flush_and_join()
            self.assertEqual(commits, [["sub/.staging-g1/moe_layer_01.safetensors"]])
            # Final pre-commit verification succeeds now that remote store matches both digests!
            reconciled = up_res.reconcile_expected_shards(
                root,
                [(1, s1.name), (2, s2.name)],
                expected_digests={s1.name: (sha1, s1.stat().st_size), s2.name: (sha2, s2.stat().st_size)},
                verify_remote_before_commit=True,
            )
            self.assertEqual(len(reconciled), 2)

            # C. Tamper with remote store right before final commit -> verify_remote_before_commit MUST fail!
            remote_store["sub/.staging-g1/moe_layer_02.safetensors"] = ("b" * 64, s2.stat().st_size)
            with self.assertRaisesRegex(RuntimeError, "remote shard digest verification failed"):
                up_res.reconcile_expected_shards(
                    root,
                    [(1, s1.name), (2, s2.name)],
                    expected_digests={s1.name: (sha1, s1.stat().st_size), s2.name: (sha2, s2.stat().st_size)},
                    verify_remote_before_commit=True,
                )

            # D. Generation persistence inside claimed owned resume_dir (never external sidecar!)
            rdir = root / "out.resume"
            ext_sidecar = Path(str(rdir) + ".hf_stream_gen.json")
            ext_sidecar.write_text("USER_PRECIOUS_EXTERNAL_FILE", encoding="utf-8")
            quantize_magi2._claim_owned_resume_dir(root / "fake_src", root / "fake_out", rdir, kind="quantize")
            g1, st1, reused1, gfile = quantize_magi2_cli._load_or_create_stream_generation(
                rdir, repo_id="org/repo", revision="main", subdir="sub"
            )
            self.assertFalse(reused1)
            self.assertIn(f".staging-{g1}", st1)
            assert gfile is not None and gfile.is_file()
            self.assertEqual(gfile.parent.resolve(), rdir.resolve())
            self.assertEqual(ext_sidecar.read_text(encoding="utf-8"), "USER_PRECIOUS_EXTERNAL_FILE")
            (rdir / "resume_state.json").write_text("{}", encoding="utf-8")
            g2, st2, reused2, _ = quantize_magi2_cli._load_or_create_stream_generation(
                rdir, repo_id="org/repo", revision="main", subdir="sub"
            )
            self.assertTrue(reused2)
            self.assertEqual((g1, st1), (g2, st2))
            self.assertEqual(ext_sidecar.read_text(encoding="utf-8"), "USER_PRECIOUS_EXTERNAL_FILE")

    # ------------------------------------------------------------------
    # P1-04: Strengthened MAGI resume fingerprint & core-part SHA-256 check
    # ------------------------------------------------------------------
    def test_p1_04_magi_resume_detects_source_weight_calib_config_and_core_part_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            rdir = root / "out.resume"
            cfg, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            # 1. Crash on layer 1 to create a valid resume dir
            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "crash_layer_1"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_moe_shard_written=lambda li, _p, _m: (_ for _ in ()).throw(RuntimeError("crash_layer_1")) if li == 1 else None,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                # 2. Mutate in-memory calibration tensor content with IDENTICAL shape & sigmas -> MUST reject!
                mutated_samples = [
                    Block0CalibrationSample(
                        samples[0].hidden + 0.5,
                        samples[0].rope,
                        samples[0].modality,
                        samples[0].valid,
                        samples[0].sigma_video,
                        samples[0].sigma_audio,
                    )
                ]
                with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=mutated_samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                # 3. Replace source weight contents with IDENTICAL schema, filename, and byte size -> MUST reject!
                src_shard = src / "model.safetensors"
                orig_bytes = src_shard.read_bytes()
                try:
                    with safe_open(str(src_shard), framework="pt", device="cpu") as fh:
                        sd = {k: fh.get_tensor(k).clone() for k in fh.keys()}
                    first_k = next(iter(sd.keys()))
                    sd[first_k] = sd[first_k] + 1.0
                    save_file(sd, str(src_shard))
                    self.assertEqual(src_shard.stat().st_size, len(orig_bytes))
                    with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                        quantize_magi2.quantize_magi2_checkpoint(
                            src,
                            out,
                            preset_name="ultra",
                            core_beam=4,
                            expert_beam=4,
                            rot_in_max=32,
                            calib_samples=samples,
                            gptaq_w2="full",
                            gptaq_alpha=0.0,
                            compute_device="cpu",
                            resume_dir=rdir,
                            _allow_cpu_encoder=True,
                            interop=interop,
                        )
                finally:
                    src_shard.write_bytes(orig_bytes)

                # 4. Same-size corruption of completed core part `.core_part_layer_00.safetensors` -> MUST reject!
                cp0 = rdir / ".core_part_layer_00.safetensors"
                cp0_orig = cp0.read_bytes()
                try:
                    tampered = bytearray(cp0_orig)
                    tampered[-1] ^= 0xFF
                    cp0.write_bytes(bytes(tampered))
                    self.assertEqual(cp0.stat().st_size, len(cp0_orig))
                    with self.assertRaisesRegex(ValueError, "hash/size-mismatched"):
                        quantize_magi2.quantize_magi2_checkpoint(
                            src,
                            out,
                            preset_name="ultra",
                            core_beam=4,
                            expert_beam=4,
                            rot_in_max=32,
                            calib_samples=samples,
                            gptaq_w2="full",
                            gptaq_alpha=0.0,
                            compute_device="cpu",
                            resume_dir=rdir,
                            _allow_cpu_encoder=True,
                            interop=interop,
                        )
                finally:
                    cp0.write_bytes(cp0_orig)

            # 5. Full config dict change (e.g. route_scale) MUST change resume fingerprint
            wmap = quantize_magi2._read_hf_weight_map(src)
            preset = quantize_magi2.QUANT_PRESETS["ultra"]
            fp_a = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=None,
                calib_samples=samples,
                source_dir=src,
            )
            cfg_b = replace(cfg, moe=replace(cfg.moe, route_scale=cfg.moe.route_scale + 1.0))
            fp_b = quantize_magi2._compute_resume_fingerprint(
                config=cfg_b,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=None,
                calib_samples=samples,
                source_dir=src,
            )
            self.assertNotEqual(fp_a, fp_b)

    # ------------------------------------------------------------------
    # P1-05: Late-stage publication failure keeps resume state & recovers with 0 re-encoding
    # ------------------------------------------------------------------
    def test_p1_05_late_stage_failure_preserves_resume_and_recovers_without_reencoding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            rdir = root / "out.resume"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            encode_calls = {"n": 0}

            def _counting_quant(*a, **kw):
                encode_calls["n"] += 1
                return _fast_cpu_quantize_matrix(*a, **kw)

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_counting_quant):
                # 1. Fail right at on_before_publish (AFTER core merge, manifest, verify, and structure check!)
                with self.assertRaisesRegex(RuntimeError, "Simulated late publish callback error"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_before_publish=lambda _st: (_ for _ in ()).throw(
                            RuntimeError("Simulated late publish callback error")
                        ),
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                self.assertGreater(encode_calls["n"], 0)
                self.assertFalse(out.exists())
                # Resume state, core parts, and verified merged core MUST all remain intact!
                self.assertTrue((rdir / "resume_state.json").is_file())
                self.assertTrue((rdir / ".magi2_fitq_resume_owner.json").is_file())
                self.assertTrue((rdir / CORE_SHARD_NAME).is_file())
                self.assertTrue((rdir / ".core_part_layer_00.safetensors").is_file())
                rstate = json.loads((rdir / "resume_state.json").read_text(encoding="utf-8"))
                self.assertEqual(rstate["phase"], "merged_and_verified")

                # 2. Resume cleanly -> MUST NOT re-encode ANY matrix (0 calls!), publishes clean canonical `out`!
                encode_calls["n"] = 0
                replayed_shards: list[int] = []
                quantize_magi2.quantize_magi2_checkpoint(
                    src,
                    out,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    resume_dir=rdir,
                    on_moe_shard_written=lambda li, _p, _m: replayed_shards.append(li),
                    _allow_cpu_encoder=True,
                    interop=interop,
                )

            self.assertEqual(encode_calls["n"], 0, "Resuming from merged_and_verified must not re-encode any layers")
            self.assertEqual(sorted(replayed_shards), [1, 2])
            self.assertTrue(verify_manifest(out, verify_hashes=True)["ok"])
            self.assertFalse(rdir.exists())
            self.assertFalse((out / "resume_state.json").exists())
            self.assertFalse((out / ".magi2_fitq_resume_owner.json").exists())
            self.assertEqual(list(out.glob(".core_part_*")), [])

    # ------------------------------------------------------------------
    # P1-09, P1-10, P2-07: Exact DP optimality, Astra counterexample, infeasibility, zero-centre MoE
    # ------------------------------------------------------------------
    def test_p1_10_exact_dp_solves_astra_counterexample_and_matches_bruteforce(self) -> None:
        # 1. Astra's EXACT counterexample:
        #    A: +524,288 bytes, gain 0.60
        #    B: +524,288 bytes, gain 0.60
        #    C: +1,046,528 bytes, gain 1.00
        #    slack = 1,048,576 bytes -> optimal MUST be A + B = 1.20 (old quantum=10 rounded A+B to 104,858 > 104,857!)
        opts_astra = [
            [(0, 0.0, 0), (524_288, 0.60, 1)],
            [(0, 0.0, 0), (524_288, 0.60, 1)],
            [(0, 0.0, 0), (1_046_528, 1.00, 1)],
        ]
        chosen = sensitivity_bpw._exact_mckp_pareto_dp(opts_astra, slack=1_048_576)
        self.assertEqual(chosen, [1, 1, 0], "Exact DP must pick A+B (gain 1.20) instead of C (gain 1.00)")

        # End-to-end through solve_magi2_fitq2_code_map with exact real storage bytes matching Astra's counterexample!
        # For code fq1 (W=8) -> fq2 (W=16): delta = (N/16)*(K/16)*(16-8)*4 = N*K/8 bytes!
        # - A & B: N=1024, K=4096 => N*K/8 = 524,288 bytes!
        # - C:     N=2044 -> needs multiple of 16: N=2048, K=4096 => 1,048,576, OR N=2032, K=4096 => 1,040,384,
        #          OR N=2048, K=4088 (not /16), OR N=4088 (no), N=4096, K=2044 (no) -> use N=2048, K=4096 with fq1p75 (W=14):
        #          wait: for fq1 (W=8) -> fq2 (W=16), N=1024, K=4096 gives EXACTLY 524,288 bytes!
        #          For C: N=1024, K=8176 => 1024*8176/8 = 1,046,528 bytes EXACTLY!! (both 1024 and 8176 are multiples of 16!)
        stats_astra = {
            "block.layers.1.mlp.a.weight": {
                "numel": 1024 * 4096,
                "shape": [1024, 4096],
                "rot_in": 1024,
                "errors": {"fq1": 1.00, "fq2": 0.40},  # gain = 0.60, db = 524,288
            },
            "block.layers.1.mlp.b.weight": {
                "numel": 1024 * 4096,
                "shape": [1024, 4096],
                "rot_in": 1024,
                "errors": {"fq1": 1.00, "fq2": 0.40},  # gain = 0.60, db = 524,288
            },
            "block.layers.1.mlp.c.weight": {
                "numel": 1024 * 8176,
                "shape": [1024, 8176],
                "rot_in": 16,
                "errors": {"fq1": 1.50, "fq2": 0.50},  # gain = 1.00, db = 1,046,528
            },
        }
        sens_mod = sensitivity_bpw._get_fitq_sensitivity()
        base_bytes = sum(
            int(sens_mod.layer_storage_bytes(v["shape"], "fq1", numel=v["numel"], rot_in=v["rot_in"], rot_out=1))
            for v in stats_astra.values()
        )
        # Verify exact byte deltas match Astra's table to the single byte!
        db_a = int(sens_mod.layer_storage_bytes([1024, 4096], "fq2", rot_in=1024)) - int(
            sens_mod.layer_storage_bytes([1024, 4096], "fq1", rot_in=1024)
        )
        db_c = int(sens_mod.layer_storage_bytes([1024, 8176], "fq2", rot_in=16)) - int(
            sens_mod.layer_storage_bytes([1024, 8176], "fq1", rot_in=16)
        )
        self.assertEqual(db_a, 524_288)
        self.assertEqual(db_c, 1_046_528)

        cmap, summ = sensitivity_bpw.solve_magi2_fitq2_code_map(
            stats_astra,
            max_total_bytes=base_bytes + 1_048_576,
            protected_bytes=0,
            header_overhead_bytes=0,
            allowed_codes=("fq1", "fq2"),
        )
        self.assertEqual(cmap["block.layers.1.mlp.a.weight"], "fq2")
        self.assertEqual(cmap["block.layers.1.mlp.b.weight"], "fq2")
        self.assertEqual(cmap["block.layers.1.mlp.c.weight"], "fq1")
        self.assertEqual(summ["estimated_total_bytes"], base_bytes + 1_048_576)
        self.assertAlmostEqual(summ["total_hessian_error_sum"], 0.40 + 0.40 + 1.50, places=6)

        # 2. Brute-force optimality verification across 15 randomized small multi-choice problems
        #    (including nonpositive-gain upgrades which MUST be pruned!)
        rng = torch.Generator().manual_seed(2026)
        domain = ("fq1", "fq1p5", "fq2", "fq3")
        shapes = [(64, 64), (64, 128), (128, 64), (80, 96), (96, 112)]
        for trial in range(15):
            stats_bf = {}
            costs_bf = {}
            errs_bf = {}
            for i, shp in enumerate(shapes):
                n, k = shp
                name = f"block.layers.{i}.mlp.lin.weight"
                base_e = float(torch.rand(1, generator=rng).item() * 2.0 + 0.5)
                # Deliberately inject a nonpositive upgrade on fq1p5 occasionally!
                e_map = {
                    "fq1": base_e,
                    "fq1p5": base_e + 0.05 if (trial + i) % 4 == 0 else base_e * 0.80,
                    "fq2": base_e * (0.45 + 0.25 * float(torch.rand(1, generator=rng).item())),
                    "fq3": base_e * (0.10 + 0.20 * float(torch.rand(1, generator=rng).item())),
                }
                stats_bf[name] = {
                    "numel": n * k,
                    "shape": [n, k],
                    "rot_in": 16,
                    "errors": e_map,
                }
                costs_bf[name] = {c: int(sens_mod.layer_storage_bytes([n, k], c, rot_in=16)) for c in domain}
                errs_bf[name] = e_map
            names = sorted(stats_bf.keys())
            min_b = sum(costs_bf[n]["fq1"] for n in names)
            max_b = sum(costs_bf[n]["fq3"] for n in names)
            cap = min_b + int((max_b - min_b) * (0.15 + 0.70 * float(torch.rand(1, generator=rng).item())))

            # Brute force over all 4^5 = 1024 assignments
            best_err = float("inf")
            for combo in itertools.product(domain, repeat=len(names)):
                tot_b = sum(costs_bf[n][c] for n, c in zip(names, combo))
                if tot_b <= cap:
                    tot_e = sum(errs_bf[n][c] for n, c in zip(names, combo))
                    if tot_e < best_err:
                        best_err = tot_e

            got_map, got_summ = sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats_bf,
                max_total_bytes=cap,
                protected_bytes=0,
                header_overhead_bytes=0,
                allowed_codes=domain,
            )
            got_bytes = sum(costs_bf[n][got_map[n]] for n in names)
            got_err = sum(errs_bf[n][got_map[n]] for n in names)
            self.assertLessEqual(got_bytes, cap)
            self.assertEqual(got_summ["estimated_total_bytes"], got_bytes)
            self.assertAlmostEqual(got_err, best_err, places=10, msg=f"Trial {trial} diverged from brute-force optimum")
            # Must never select a strictly worse fq1p5 upgrade!
            for i, shp in enumerate(shapes):
                name = f"block.layers.{i}.mlp.lin.weight"
                if (trial + i) % 4 == 0:
                    self.assertNotEqual(got_map[name], "fq1p5")

    def test_p1_09_and_p2_07_infeasible_cap_and_zero_centre_moe_enforcement(self) -> None:
        interop = get_fitq_interop()
        stats = {
            "block.layers.2.attention.linear_qkv.weight": {
                "numel": 256 * 256,
                "shape": [256, 256],
                "rot_in": 64,
                "err_low": 0.05,
                "err_high": 0.005,
            },
            "block.layers.2.mlp.moe_mlp.w13": {
                "numel": 2 * 4 * 128 * 64,
                "shape": [2 * 4 * 128, 64],
                "rot_in": 64,
                "err_low": 0.08,
                "err_high": 0.004,
            },
        }
        # P1-09: Infeasible hard byte cap MUST raise ValueError even when strict_cap=False!
        with self.assertRaisesRegex(ValueError, "Infeasible hard byte cap"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats,
                max_total_bytes=10_000,
                protected_bytes=1_000,
                header_overhead_bytes=500,
                min_attn_code="fq4",
                strict_cap=False,
                interop=interop,
            )
        # Negative overheads & non-positive cap rejected
        with self.assertRaisesRegex(ValueError, "protected_bytes"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(stats, max_total_bytes=1_000_000, protected_bytes=-1)
        with self.assertRaisesRegex(ValueError, "header_overhead_bytes"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(stats, max_total_bytes=1_000_000, header_overhead_bytes=-1)
        with self.assertRaisesRegex(ValueError, "max_total_bytes"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(stats, max_total_bytes=0)

        # CLI solve_magi2_bpw.py MUST fail non-zero and NOT write --out on infeasible cap!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sens_p = root / "sens.json"
            out_p = root / "code_map.json"
            sens_p.write_text(json.dumps({"layer_stats": stats}), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "scripts" / "solve_magi2_bpw.py"),
                    "--sensitivity",
                    str(sens_p),
                    "--max-total-gb",
                    "0.00001",
                    "--protected-bytes",
                    "0",
                    "--header-overhead-mb",
                    "0",
                    "--out",
                    str(out_p),
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertRegex(proc.stderr + proc.stdout, r"(?i)infeasible|max_total_bytes|exceeds|non-positive")
            self.assertFalse(out_p.exists())

        # P2-07: Explicit non-zero-centre moe_allowed_codes MUST raise ValueError!
        with self.assertRaisesRegex(ValueError, "non-zero-centre"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats,
                target_bpw=3.0,
                moe_allowed_codes=("fq2", "fq5"),
                interop=interop,
            )
        with self.assertRaisesRegex(ValueError, "non-zero-centre"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats,
                target_bpw=3.0,
                moe_allowed_codes=("fq5p5",),
                interop=interop,
            )
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats,
                target_bpw=3.0,
                moe_allowed_codes=(),
                interop=interop,
            )
        # Unconstrained high target_bpw with FULL_V2_BUDGET_CODES MUST keep MoE zero-centre (no fq5/fq5p5)!
        cmap_uncon, _ = sensitivity_bpw.solve_magi2_fitq2_code_map(
            stats,
            target_bpw=5.5,
            allowed_codes=sensitivity_bpw.FULL_V2_BUDGET_CODES,
            interop=interop,
        )
        self.assertTrue(interop.is_zero_centre_v2_code(cmap_uncon["block.layers.2.mlp.moe_mlp.w13"]))
        # Domain with only non-zero-centre codes when MoE keys exist -> MUST raise ValueError!
        with self.assertRaisesRegex(ValueError, "No zero-centre"):
            sensitivity_bpw.solve_magi2_fitq2_code_map(
                stats,
                target_bpw=5.5,
                allowed_codes=("fq5", "fq5p5"),
                interop=interop,
            )

    # ------------------------------------------------------------------
    # P1-11 & P2-09: Qwen immutable layer-indexed snapshots, probe sig, parity & staged verification
    # ------------------------------------------------------------------
    def test_p1_11_qwen_interrupted_snapshot_commit_and_probe_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "qwen_src"
            src.mkdir()
            out = root / "qwen.safetensors"
            rdir = root / "qwen.resume"
            quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(src, out, rdir)

            sig = quantize_qwen35_fitq2._build_qwen_resume_sig(
                source=src,
                preset="balanced",
                target_bpw=3.0,
                min_code="fq2",
                protect_edges=True,
                attn_code=None,
                mlp_code=None,
                beam=64,
                rot_in_max=1024,
                keep_visual=False,
                num_layers=4,
                num_prompts=8,
                probe_beam=8,
                probe_low_code="fq2",
                probe_high_code="fq4",
                probe_max_rows=1024,
            )
            # Probe parameters MUST change resume signature!
            for diff_kw in (
                {"probe_beam": 16},
                {"probe_low_code": "fq1p75"},
                {"probe_high_code": "fq4p5"},
                {"probe_max_rows": 512},
            ):
                base_kw = dict(
                    source=src,
                    preset="balanced",
                    target_bpw=3.0,
                    min_code="fq2",
                    protect_edges=True,
                    attn_code=None,
                    mlp_code=None,
                    beam=64,
                    rot_in_max=1024,
                    keep_visual=False,
                    num_layers=4,
                    num_prompts=8,
                    probe_beam=8,
                    probe_low_code="fq2",
                    probe_high_code="fq4",
                    probe_max_rows=1024,
                )
                base_kw.update(diff_kw)
                self.assertNotEqual(sig, quantize_qwen35_fitq2._build_qwen_resume_sig(**base_kw))

            # Commit layer 0 cleanly
            save_file({"embed": torch.zeros(2, 2)}, str(rdir / "part_non_layer.safetensors"))
            save_file({"l0": torch.ones(2, 2)}, str(rdir / "part_layer_00.safetensors"))
            owned = {"resume_state.json", "part_non_layer.safetensors", "part_layer_00.safetensors"}
            h0 = [torch.full((1, 4, 8), 1.25)]
            quantize_qwen35_fitq2._save_qwen_resume_checkpoint(
                rdir,
                layer_idx=0,
                resume_sig=sig,
                hidden_payload={"hidden_list": h0, "ref_hidden_list": h0},
                sqnr_attn=[20.0],
                sqnr_mlp=[18.0],
                quant_count=4,
                owned_files=owned,
            )

            # Simulate crash AFTER writing layer 1 part & layer 1 immutable snapshot, BEFORE committing resume_state.json!
            save_file({"l1": torch.full((2, 2), 2.0)}, str(rdir / "part_layer_01.safetensors"))
            h1_uncommitted = [torch.full((1, 4, 8), 99.0)]
            quantize_qwen35_fitq2._atomic_save_torch_fsync(
                {"layer_idx": 1, "sig": sig, "hidden_list": h1_uncommitted, "ref_hidden_list": h1_uncommitted},
                rdir / quantize_qwen35_fitq2._hidden_snapshot_name(1),
            )

            # Resuming MUST load layer 0's intact snapshot (`hidden_layer_000.pt`), NOT layer 1's uncommitted state!
            loaded = quantize_qwen35_fitq2._load_qwen_resume_checkpoint(rdir, expected_sig=sig, num_layers=4)
            self.assertEqual(loaded["last_completed_layer"], 0)
            self.assertEqual(loaded["start_layer"], 1)
            self.assertTrue(torch.equal(loaded["hidden_data"]["hidden_list"][0], h0[0]))

            # Tampering with committed snapshot MUST raise ValueError (SHA-256 mismatch)!
            snap0 = rdir / quantize_qwen35_fitq2._hidden_snapshot_name(0)
            orig_snap0 = snap0.read_bytes()
            try:
                snap0.write_bytes(orig_snap0 + b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    quantize_qwen35_fitq2._load_qwen_resume_checkpoint(rdir, expected_sig=sig, num_layers=4)
            finally:
                snap0.write_bytes(orig_snap0)

            # Missing committed snapshot MUST refuse immediately (never silently advance start_layer!)
            snap0.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing required hidden snapshot"):
                quantize_qwen35_fitq2._load_qwen_resume_checkpoint(rdir, expected_sig=sig, num_layers=4)

    def test_p2_09_qwen_verification_thresholds_nonempty_and_m3_layer_alignment(self) -> None:
        # 1. _compute_parity_metrics rejects empty, shape-mismatched, and non-finite inputs
        with self.assertRaisesRegex(ValueError, "non-empty"):
            quantize_qwen35_fitq2._compute_parity_metrics([], [])
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            quantize_qwen35_fitq2._compute_parity_metrics([torch.ones(2, 4)], [torch.ones(3, 4)])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            quantize_qwen35_fitq2._compute_parity_metrics([torch.tensor([[1.0, float("nan")]])], [torch.ones(1, 2)])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 2. Saved-file verification MUST fail on 0 quantized tensors (no fake min_roundtrip_cosine=1.0!)
            empty_st = root / "no_quant.safetensors"
            save_file({"model.embed_tokens.weight": torch.randn(4, 4)}, str(empty_st))
            fake_interop = types.SimpleNamespace(
                ops=types.SimpleNamespace(
                    fitq_dequantize=lambda *a: torch.ones(16, 16, dtype=torch.bfloat16),
                    fitq_linear=lambda x, *a: torch.nn.functional.linear(x, torch.ones(16, 16, dtype=torch.bfloat16)),
                )
            )
            with self.assertRaisesRegex(RuntimeError, "0 quantized"):
                quantize_qwen35_fitq2._verify_saved_qwen_safetensors(
                    empty_st, interop=fake_interop, device=torch.device("cpu"), min_roundtrip_cosine=0.99
                )

            # 3. Saved-file verification MUST fail when cosine < threshold or output is non-finite!
            quant_st = root / "one_quant.safetensors"
            save_file(
                {
                    "l0.weight": torch.zeros((1, 8), dtype=torch.int32),
                    "l0.weight_scale": torch.ones((16,), dtype=torch.float32),
                    "l0.comfy_quant": _encode_json_u8(
                        {"format": "fitq2", "version": "2.0", "code": "fq4", "unit": 0.25, "rot_in": 16, "rot_out": 1}
                    ),
                },
                str(quant_st),
            )
            w_true = torch.eye(16, dtype=torch.bfloat16)
            bad_interop = types.SimpleNamespace(
                ops=types.SimpleNamespace(
                    fitq_dequantize=lambda *a: w_true,
                    fitq_linear=lambda x, *a: -x,  # cosine = -1.0!
                )
            )
            with self.assertRaisesRegex(RuntimeError, "failed roundtrip parity"):
                quantize_qwen35_fitq2._verify_saved_qwen_safetensors(
                    quant_st, interop=bad_interop, device=torch.device("cpu"), min_roundtrip_cosine=0.99
                )

            good_interop = types.SimpleNamespace(
                ops=types.SimpleNamespace(
                    fitq_dequantize=lambda *a: w_true,
                    fitq_linear=lambda x, *a: torch.nn.functional.linear(x, w_true),
                )
            )
            rep = quantize_qwen35_fitq2._verify_saved_qwen_safetensors(
                quant_st, interop=good_interop, device=torch.device("cpu"), min_roundtrip_cosine=0.99
            )
            self.assertEqual(rep["sampled_fitq_linear_checked"], 1)
            self.assertGreaterEqual(rep["min_roundtrip_cosine"], 0.9999)

            # 4. External reference cache aligns hidden_states[-3] vs hidden_states[-3] and catches prompt mismatch
            ref_path = root / "ref_cache.pt"
            prompts = ["prompt A", "prompt B"]
            m3_ref = [torch.randn(5, 8), torch.randn(6, 8)]
            torch.save({"prompts": prompts, "text_feat": m3_ref}, str(ref_path))
            res_ext = quantize_qwen35_fitq2._compare_external_ref_cache(
                ref_path, [t.clone() for t in m3_ref], expected_prompts=prompts
            )
            self.assertGreaterEqual(res_ext["min_cosine"], 0.9999)
            with self.assertRaisesRegex(ValueError, "prompts do not match"):
                quantize_qwen35_fitq2._compare_external_ref_cache(
                    ref_path, [t.clone() for t in m3_ref], expected_prompts=["wrong A", "prompt B"]
                )

    # ------------------------------------------------------------------
    # P2-01: Multi-GPU Hessian SYRK worker error propagation, thread-start safety, TF32 restoration
    # ------------------------------------------------------------------
    def test_p2_01_compute_linear_hessian_only_reraises_non_oom_and_restores_tf32(self) -> None:
        x_list = [torch.randn(16, 8), torch.randn(16, 8)]
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True

        # 1. Non-OOM worker error MUST be re-raised (never silently swallowed!) and TF32 restored
        try:
            with (
                mock.patch("torch.cuda.mem_get_info", return_value=(16 << 30, 24 << 30)),
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch("torch.cuda.empty_cache"),
                mock.patch(
                    "torch.zeros",
                    side_effect=lambda *a, **kw: (
                        (_ for _ in ()).throw(RuntimeError("CUDA error: illegal memory access"))
                        if str(kw.get("device", "")).startswith("cuda")
                        else torch.empty(*a, **{k: v for k, v in kw.items() if k != "device"}).zero_()
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    gptaq_driver.compute_linear_hessian_only(
                        x_list,
                        device="cpu",
                        devices=[torch.device("cuda:0"), torch.device("cuda:1")],
                    )
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)

            # 2. Recoverable CUDA OOM in workers logs warning and cleanly falls back to CPU exact result
            orig_zeros = torch.zeros
            with (
                mock.patch("torch.cuda.mem_get_info", return_value=(16 << 30, 24 << 30)),
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch("torch.cuda.empty_cache"),
                mock.patch(
                    "torch.zeros",
                    side_effect=lambda *a, **kw: (
                        (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("simulated OOM"))
                        if str(kw.get("device", "")).startswith("cuda")
                        else orig_zeros(*a, **kw)
                    ),
                ),
            ):
                h_fb = gptaq_driver.compute_linear_hessian_only(
                    x_list,
                    device="cpu",
                    devices=[torch.device("cuda:0"), torch.device("cuda:1")],
                )
            x_all = torch.cat(x_list, dim=0).double()
            h_exact = (x_all.t() @ x_all) / float(x_all.shape[0])
            self.assertTrue(torch.allclose(h_fb, h_exact, atol=1e-6))
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)

            # 3. Thread.start() failure on 2nd thread must NOT call join() on unstarted thread and MUST restore TF32
            start_calls = {"n": 0}
            orig_start = threading.Thread.start

            def _flaky_start(self_t):
                start_calls["n"] += 1
                if start_calls["n"] == 2:
                    raise RuntimeError("can't start new thread")
                return orig_start(self_t)

            with (
                mock.patch("torch.cuda.mem_get_info", return_value=(16 << 30, 24 << 30)),
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch("torch.cuda.empty_cache"),
                mock.patch("torch.zeros", side_effect=lambda *a, **kw: torch.empty(*a, dtype=kw.get("dtype", torch.float32)).zero_()),
                mock.patch.object(threading.Thread, "start", _flaky_start),
            ):
                with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                    gptaq_driver.compute_linear_hessian_only(
                        x_list,
                        device="cpu",
                        devices=[torch.device("cuda:0"), torch.device("cuda:1")],
                    )
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # ------------------------------------------------------------------
    # P2-02: Narrow Cholesky fallback exceptions & isolated batched LDLQ OOM retry scope
    # ------------------------------------------------------------------
    def test_p2_02_cholesky_narrow_exceptions_and_ldlq_provider_oom_retry(self) -> None:
        interop = get_fitq_interop()
        h_good = torch.eye(16, dtype=torch.float64)

        # 1. Non-LinAlg / non-OOM RuntimeError (e.g. CUDA IMA) MUST propagate from batched & single Cholesky!
        with mock.patch("torch.linalg.cholesky_ex", side_effect=RuntimeError("CUDA error: illegal memory access")):
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                head_ldlq._batched_rotated_reverse_cholesky(
                    [h_good, h_good],
                    damp=0.01,
                    rot_in=1,
                    sign_in_gpu=None,
                    gpu=torch.device("cpu"),
                    interop=interop,
                )
        with mock.patch("torch.linalg.cholesky", side_effect=RuntimeError("CUDA error: illegal memory access")):
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                head_ldlq._single_rotated_reverse_cholesky_gpu(
                    h_good,
                    damp=0.01,
                    rot_in=1,
                    sign_in_gpu=None,
                    gpu=torch.device("cpu"),
                    interop=interop,
                )

        # 2. Batched LDLQ OOM inside `hc_provider` MUST be caught inside retry scope, halve batch_e, and succeed!
        w3d = torch.randn(4, 16, 16, dtype=torch.float32) * 0.1
        seen_attempts: list[int] = []
        oom_triggered = {"done": False}

        def _oom_first_provider(e_idx: int):
            seen_attempts.append(e_idx)
            # First attempt starts with batch_e=4 (calls e=0,1,2,3); trigger OOM on e=1 of first attempt!
            if not oom_triggered["done"] and e_idx == 1:
                oom_triggered["done"] = True
                raise torch.cuda.OutOfMemoryError("simulated provider OOM at batch_e=4")
            return torch.eye(16, dtype=torch.float64), None

        fake_spec = interop.spec._spec("fq2")

        def _fake_encode_tiles(spec, norm_tiles, unit, beam, starts=1):
            n_t = norm_tiles.shape[0]
            return (
                torch.zeros((n_t, spec.W), dtype=torch.int32),
                torch.full((n_t, 256), int(spec.centre), dtype=torch.uint8),
            )

        with (
            mock.patch("torch.cuda.empty_cache"),
            mock.patch("torch.cuda.mem_get_info", return_value=(8 << 30, 16 << 30)),
            mock.patch.object(interop.encoder, "_settings", return_value=(fake_spec, 0.25, 4, 1)),
            mock.patch.object(interop.encoder, "encode_tiles", side_effect=_fake_encode_tiles),
        ):
            streams, s_row, unit, _ = head_ldlq._quantize_head_bank_batched_cuda(
                w3d,
                code="fq2",
                rot_in=1,
                sign_u8=None,
                beam=4,
                starts=1,
                h_3d=None,
                c_3d=None,
                hc_provider=_oom_first_provider,
                gptaq_alpha=0.0,
                damp=0.01,
                gptaq_damp=0.05,
                gptaq_max_rel_shift=0.35,
                gpu=torch.device("cpu"),
                interop=interop,
            )
        self.assertTrue(oom_triggered["done"])
        self.assertEqual(tuple(streams.shape), (4, 1, fake_spec.W))
        self.assertEqual(tuple(s_row.shape), (4, 16))
        self.assertEqual(unit, 0.25)
        # Verify e=0 was retried after OOM on e=1 (batch_e halved from 4 -> 2!)
        self.assertEqual(seen_attempts[:2], [0, 1])
        self.assertEqual(seen_attempts[2:], [0, 1, 2, 3])

    # ------------------------------------------------------------------
    # P2-03: Triton warmup covers fused SwiGLU7 + prewarm surfaces FITQ runtime init failures
    # ------------------------------------------------------------------
    def test_p2_03_triton_warmup_covers_fused_swiglu7_and_prewarm_surfaces_errors(self) -> None:
        gemm_calls: list[tuple[bool, torch.dtype]] = []
        fused_calls: list[tuple[bool, torch.dtype]] = []

        def _rec_gemm(a_i8, x_sc, w_s8, w_sc, gather, off, *, out_dtype=torch.float32, **kw):
            gemm_calls.append((gather is not None, out_dtype))
            return torch.zeros((16, w_s8.shape[1]), dtype=out_dtype)

        def _rec_fused(a_i8, x_sc, w_s8, w_sc, gather, off, *, out_dtype=torch.bfloat16, **kw):
            fused_calls.append((gather is not None, out_dtype))
            return torch.zeros((16, w_s8.shape[1] // 2), dtype=out_dtype)

        saved_warmed = set(gptaq_driver._TRITON_WARMED_SHAPES)
        gptaq_driver._TRITON_WARMED_SHAPES.clear()
        try:
            with (
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm", side_effect=_rec_gemm),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm_swiglu7", side_effect=_rec_fused),
            ):
                gptaq_driver._warmup_triton_grouped_int8_once(
                    torch.device("cpu"),
                    32,
                    16,
                    num_experts=4,
                    out_dtype=torch.bfloat16,
                    warm_fused_swiglu7=True,
                )
        finally:
            gptaq_driver._TRITON_WARMED_SHAPES.clear()
            gptaq_driver._TRITON_WARMED_SHAPES.update(saved_warmed)
        self.assertIn((True, torch.bfloat16), fused_calls)
        self.assertIn((False, torch.bfloat16), fused_calls)
        self.assertIn((True, torch.float32), gemm_calls)
        self.assertIn((False, torch.float32), gemm_calls)

        # Required FITQ 2.0 runtime init failure during _prewarm_fitq_cuda_runtime MUST NOT be swallowed!
        broken_interop = types.SimpleNamespace(
            cuda_rt=types.SimpleNamespace(
                is_v2_encoder_runtime_available=lambda _d: (_ for _ in ()).throw(RuntimeError("NVRTC compile failed")),
                is_v2_inference_runtime_available=lambda _d: True,
            )
        )
        with (
            mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
            mock.patch("torch.cuda.synchronize"),
        ):
            with self.assertRaisesRegex(RuntimeError, "NVRTC compile failed"):
                gptaq_driver._prewarm_fitq_cuda_runtime([torch.device("cpu")], broken_interop, beam=32)

    # ------------------------------------------------------------------
    # Round-2 Astra follow-up regressions (P0-01, NEW-P0-01, NEW-P1-01/02, P1-03/04, P2-03)
    # ------------------------------------------------------------------
    def test_r2_p0_01_exception_in_temp_cleanup_and_foreign_tmp_files_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            # 1. Exception raised during initial `_cleanup_stray_resume_temps` MUST NOT rmtree resume_dir!
            rdir = root / "owned_crash.resume"
            quantize_magi2._claim_owned_resume_dir(src, out, rdir, kind="quantize")
            keep = rdir / "user_important.dat"
            keep.write_bytes(b"KEEP-ME-ON-TEMP-CLEANUP-CRASH")
            with (
                mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix),
                mock.patch.object(
                    quantize_magi2, "_cleanup_stray_resume_temps", side_effect=RuntimeError("cleanup crash")
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "cleanup crash"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
            self.assertTrue(rdir.is_dir())
            self.assertEqual(keep.read_bytes(), b"KEEP-ME-ON-TEMP-CLEANUP-CRASH")

            # 2. Foreign files containing `.tmp-` inside owned MAGI resume_dir MUST survive cleanup,
            #    while genuine allowlisted MAGI temp files are cleaned!
            foreign_tmp_1 = rdir / "user_backup.tmp-1234.bin"
            foreign_tmp_2 = rdir / ".custom.tmp-999-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            owned_tmp = rdir / ".resume_state.json.tmp-999-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            foreign_tmp_1.write_text("foreign1", encoding="utf-8")
            foreign_tmp_2.write_text("foreign2", encoding="utf-8")
            owned_tmp.write_text("owned", encoding="utf-8")
            quantize_magi2._cleanup_stray_resume_temps(rdir)
            self.assertFalse(owned_tmp.exists())
            self.assertTrue(foreign_tmp_1.is_file())
            self.assertTrue(foreign_tmp_2.is_file())

            # Injecting foreign filename into `owned_filenames` MUST NOT delete it!
            removed = quantize_magi2._cleanup_owned_resume_files(
                rdir,
                ["user_backup.tmp-1234.bin", "user_important.dat", "../escape.txt"],
                remove_dir_if_empty=True,
                kind="quantize",
            )
            self.assertFalse(removed)
            self.assertTrue(foreign_tmp_1.is_file())
            self.assertTrue(keep.is_file())

            # 3. Same strict allowlist protection for Qwen resume_dir!
            q_src = root / "q_src"
            q_src.mkdir()
            q_out = root / "q_out.safetensors"
            q_rdir = root / "qwen_owned.resume"
            quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(q_src, q_out, q_rdir)
            q_foreign_tmp = q_rdir / "user_notes.tmp-42.txt"
            q_owned_tmp = q_rdir / ".part_layer_00.safetensors.tmp-99-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            q_owned_part = q_rdir / "part_layer_00.safetensors"
            q_foreign_tmp.write_text("keep qwen foreign tmp", encoding="utf-8")
            q_owned_tmp.write_bytes(b"tmp")
            q_owned_part.write_bytes(b"part")
            quantize_qwen35_fitq2._cleanup_qwen_stray_temps(q_rdir)
            self.assertFalse(q_owned_tmp.exists())
            self.assertTrue(q_foreign_tmp.is_file())
            q_removed = quantize_qwen35_fitq2._cleanup_qwen_resume_dir(
                q_rdir, ["part_layer_00.safetensors", "user_notes.tmp-42.txt"]
            )
            self.assertFalse(q_removed)
            self.assertFalse(q_owned_part.exists())
            self.assertTrue(q_foreign_tmp.is_file())

    def test_r2_new_p0_01_hf_gen_refuses_unowned_dir_and_unowned_gen_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            out = root / "out"

            # 1. Unowned existing directory (no owner marker) MUST be refused!
            unowned_dir = root / "unowned.resume"
            unowned_dir.mkdir()
            (unowned_dir / "user.txt").write_text("precious", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unowned|ownership marker"):
                quantize_magi2_cli._load_or_create_stream_generation(
                    unowned_dir, repo_id="org/repo", revision="main", subdir="sub", source_dir=src, out_dir=out
                )
            with self.assertRaisesRegex(ValueError, "unowned"):
                quantize_magi2_cli._load_or_create_stream_generation(
                    unowned_dir, repo_id="org/repo", revision="main", subdir="sub"
                )
            self.assertEqual((unowned_dir / "user.txt").read_text(encoding="utf-8"), "precious")

            # 2. Existing unowned regular file at `.hf_stream_gen.json` inside owned dir MUST NOT be overwritten!
            owned_dir = root / "owned.resume"
            quantize_magi2._claim_owned_resume_dir(src, out, owned_dir, kind="quantize")
            gen_path = owned_dir / ".hf_stream_gen.json"
            gen_path.write_text('{"unrelated": 123}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unowned existing file"):
                quantize_magi2_cli._load_or_create_stream_generation(
                    owned_dir, repo_id="org/repo", revision="main", subdir="sub", source_dir=src, out_dir=out
                )
            self.assertEqual(gen_path.read_text(encoding="utf-8"), '{"unrelated": 123}')

    def test_r2_new_p1_01_and_02_merged_recovery_rejects_missing_or_noncanonical_moe_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            rdir = root / "out.resume"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "stop_before_pub"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_before_publish=lambda _st: (_ for _ in ()).throw(RuntimeError("stop_before_pub")),
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                rstate_path = rdir / "resume_state.json"
                orig_state = json.loads(rstate_path.read_text(encoding="utf-8"))
                self.assertEqual(orig_state["phase"], "merged_and_verified")
                self.assertEqual(len(orig_state["moe_shards_meta"]), 2)

                # Case A: Drop one shard entry from resume_state.json -> MUST refuse (not publish broken ckpt!)
                bad_drop = dict(orig_state)
                bad_drop["moe_shards_meta"] = orig_state["moe_shards_meta"][:1]
                rstate_path.write_text(json.dumps(bad_drop), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "disagrees with verified manifest"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                self.assertFalse(out.exists())

                # Case B: Non-canonical path injection in resume_state.json -> MUST refuse!
                bad_path = dict(orig_state)
                bad_path["moe_shards_meta"] = [
                    {**orig_state["moe_shards_meta"][0], "file": "../escape.safetensors"},
                    orig_state["moe_shards_meta"][1],
                ]
                rstate_path.write_text(json.dumps(bad_path), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-canonical MoE shard filename"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                self.assertFalse(out.exists())

                # Case C: Restore valid state -> resumes cleanly and publishes intact verified checkpoint!
                rstate_path.write_text(json.dumps(orig_state), encoding="utf-8")
                quantize_magi2.quantize_magi2_checkpoint(
                    src,
                    out,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    calib_samples=samples,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    resume_dir=rdir,
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
                self.assertTrue(verify_manifest(out, verify_hashes=True)["ok"])

    def test_r2_p1_04_large_shard_mid_byte_mutation_calib_precedence_and_grid_thw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. >64 MiB shard mutated at 33 MiB (outside header/8-window samples) with preserved mtime MUST change hash!
            big = root / "large_shard.safetensors"
            big_sz = 65 * 1024 * 1024
            with open(big, "wb") as fh:
                fh.truncate(big_sz)
            st0 = big.stat()
            fp0 = quantize_magi2._fingerprint_source_shard(big)
            self.assertEqual(fp0["mode"], "full_sha256")
            with open(big, "r+b") as fh:
                fh.seek(33 * 1024 * 1024 + 137)
                fh.write(b"\x5a")
            os.utime(big, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            fp1 = quantize_magi2._fingerprint_source_shard(big)
            self.assertEqual(fp0["size"], fp1["size"])
            self.assertNotEqual(fp0["sha256"], fp1["sha256"])

            # 2. Simultaneous calib_samples + calib_samples_path: in-memory calib_samples takes precedence!
            src = root / "src"
            cfg, samples = _build_tiny_preview_source(src)
            wmap = quantize_magi2._read_hf_weight_map(src)
            preset = quantize_magi2.QUANT_PRESETS["ultra"]
            cfile = root / "calib.pt"
            cfile.write_bytes(b"calib-v1")

            fp_both_1 = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=cfile,
                calib_samples=samples,
                source_dir=src,
            )
            # Mutate unused cfile while keeping active in-memory `samples` identical -> fingerprint unchanged!
            cfile.write_bytes(b"calib-v2-different")
            fp_both_unused_file_changed = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=cfile,
                calib_samples=samples,
                source_dir=src,
            )
            self.assertEqual(fp_both_1, fp_both_unused_file_changed)

            # Mutate active in-memory `samples` while `cfile` is also passed -> fingerprint MUST change!
            mutated = [
                Block0CalibrationSample(
                    samples[0].hidden + 1.0,
                    samples[0].rope,
                    samples[0].modality,
                    samples[0].valid,
                    samples[0].sigma_video,
                    samples[0].sigma_audio,
                )
            ]
            fp_both_samples_changed = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=cfile,
                calib_samples=mutated,
                source_dir=src,
            )
            self.assertNotEqual(fp_both_1, fp_both_samples_changed)

            # 3. Changing `local_attn_spec.num_frames` or `local_attn_spec.grid_thw` MUST change fingerprint!
            from magi2_fitq.model.attention import LocalAttnSpec

            spec_base = LocalAttnSpec(
                num_video_tokens=int(samples[0].valid),
                num_frames=2,
                mode="block_grid",
                grid_thw=(2, 2, 2),
            )
            spec_nf = LocalAttnSpec(
                num_video_tokens=int(samples[0].valid),
                num_frames=4,
                mode="block_grid",
                grid_thw=(2, 2, 2),
            )
            spec_grid = LocalAttnSpec(
                num_video_tokens=int(samples[0].valid),
                num_frames=2,
                mode="block_grid",
                grid_thw=(2, 4, 4),
            )
            s_base = [replace(samples[0], local_attn_spec=spec_base)]
            s_nf = [replace(samples[0], local_attn_spec=spec_nf)]
            s_grid = [replace(samples[0], local_attn_spec=spec_grid)]
            fp_spec_base = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=None,
                calib_samples=s_base,
                source_dir=src,
            )
            fp_nf = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=None,
                calib_samples=s_nf,
                source_dir=src,
            )
            fp_grid = quantize_magi2._compute_resume_fingerprint(
                config=cfg,
                preset=preset,
                rot_in_max=32,
                starts=1,
                gptaq_alpha=0.0,
                gptaq_w2="full",
                min_tokens_shrink=64.0,
                probe_only=False,
                resolved_code_map=None,
                wmap=wmap,
                calib_samples_path=None,
                calib_samples=s_grid,
                source_dir=src,
            )
            self.assertNotEqual(fp_spec_base, fp_nf)
            self.assertNotEqual(fp_spec_base, fp_grid)

    def test_r2_p1_03_hf_status_precedence_missing_apis_and_pinned_revision_verify(self) -> None:
        # 1. HTTP status_code takes precedence over exception class name!
        class EntryNotFoundError(Exception):
            def __init__(self, status: int) -> None:
                super().__init__(f"HTTP {status}")
                self.response = types.SimpleNamespace(status_code=status)

        self.assertFalse(quantize_magi2_cli._is_hf_not_found_error(EntryNotFoundError(500)))
        self.assertFalse(quantize_magi2_cli._is_hf_not_found_error(EntryNotFoundError(403)))
        self.assertTrue(quantize_magi2_cli._is_hf_not_found_error(EntryNotFoundError(404)))

        # 2. Missing metadata APIs MUST fail closed!
        empty_api = types.SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "lacks both"):
            quantize_magi2_cli._remote_manifest_exists(empty_api, "org/repo", "sub", "main")
        with self.assertRaisesRegex(RuntimeError, "lacks `get_paths_info`"):
            quantize_magi2_cli._fetch_remote_file_digests(empty_api, "org/repo", ["sub/a.safetensors"], "main")

        # 3. `verify_remote_shards` queries the exact pinned commit revision!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = root / "moe_layer_01.safetensors"
            s1.write_bytes(b"pinned-snapshot-bytes")
            sha1 = sha256_file(s1)
            queried_revisions: list[str] = []

            class _PinnedApi:
                def get_paths_info(self, *, repo_id, paths, repo_type, revision):
                    queried_revisions.append(revision)
                    if revision == "deadbeef1234":
                        return [
                            types.SimpleNamespace(
                                path=paths[0],
                                size=s1.stat().st_size,
                                lfs=types.SimpleNamespace(sha256=sha1, size=s1.stat().st_size),
                            )
                        ]
                    return []

            class _FakeOp:
                def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
                    self.path_in_repo = path_in_repo
                    self.path_or_fileobj = path_or_fileobj

            up = quantize_magi2_cli._IncrementalHFShardUploader(
                _PinnedApi(),
                "org/repo",
                subdir="sub/.staging-g1",
                commit_op_cls=_FakeOp,
                allow_remote_reuse=False,
            )
            up.flush_and_join()
            verified = up.verify_remote_shards(
                root,
                [(1, s1.name)],
                expected_digests={s1.name: (sha1, s1.stat().st_size)},
                revision="deadbeef1234",
            )
            self.assertEqual(verified, ["sub/.staging-g1/moe_layer_01.safetensors"])
            self.assertEqual(queried_revisions, ["deadbeef1234"])
            with self.assertRaisesRegex(RuntimeError, "remote shard digest verification failed"):
                up.verify_remote_shards(
                    root,
                    [(1, s1.name)],
                    expected_digests={s1.name: (sha1, s1.stat().st_size)},
                    revision="stale0000",
                )

    def test_r2_p2_03_prewarm_rejects_false_runtime_and_warms_int32_and_int64_offsets(self) -> None:
        # 1. Both int64 and int32 expert_offsets must be warmed!
        gemm_off_dtypes: list[torch.dtype] = []
        fused_off_dtypes: list[torch.dtype] = []

        def _rec_gemm(a_i8, x_sc, w_s8, w_sc, gather, off, *, out_dtype=torch.float32, **kw):
            gemm_off_dtypes.append(off.dtype)
            return torch.zeros((16, w_s8.shape[1]), dtype=out_dtype)

        def _rec_fused(a_i8, x_sc, w_s8, w_sc, gather, off, *, out_dtype=torch.bfloat16, **kw):
            fused_off_dtypes.append(off.dtype)
            return torch.zeros((16, w_s8.shape[1] // 2), dtype=out_dtype)

        saved_warmed2 = set(gptaq_driver._TRITON_WARMED_SHAPES)
        gptaq_driver._TRITON_WARMED_SHAPES.clear()
        try:
            with (
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm", side_effect=_rec_gemm),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm_swiglu7", side_effect=_rec_fused),
            ):
                gptaq_driver._warmup_triton_grouped_int8_once(
                    torch.device("cpu"),
                    32,
                    16,
                    num_experts=4,
                    out_dtype=torch.bfloat16,
                    warm_fused_swiglu7=True,
                )
        finally:
            gptaq_driver._TRITON_WARMED_SHAPES.clear()
            gptaq_driver._TRITON_WARMED_SHAPES.update(saved_warmed2)
        self.assertIn(torch.int32, gemm_off_dtypes)
        self.assertIn(torch.int64, gemm_off_dtypes)
        self.assertIn(torch.int32, fused_off_dtypes)
        self.assertIn(torch.int64, fused_off_dtypes)

        # 2. Returning False from required runtime probes MUST raise RuntimeError!
        false_enc = types.SimpleNamespace(
            cuda_rt=types.SimpleNamespace(
                is_v2_encoder_runtime_available=lambda _d: False,
                is_v2_inference_runtime_available=lambda _d: True,
            )
        )
        false_inf = types.SimpleNamespace(
            cuda_rt=types.SimpleNamespace(
                is_v2_encoder_runtime_available=lambda _d: True,
                is_v2_inference_runtime_available=lambda _d: False,
            )
        )
        with (
            mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
            mock.patch("torch.cuda.synchronize"),
        ):
            with self.assertRaisesRegex(RuntimeError, "is_v2_encoder_runtime_available.*returned False"):
                gptaq_driver._prewarm_fitq_cuda_runtime([torch.device("cpu")], false_enc, beam=32)
            with self.assertRaisesRegex(RuntimeError, "is_v2_inference_runtime_available.*returned False"):
                gptaq_driver._prewarm_fitq_cuda_runtime([torch.device("cpu")], false_inf, beam=32)

    # ------------------------------------------------------------------
    # Round-3 Astra follow-up regressions (R3-P0-01/02, R3-P1-01..05/08, P1-04, P2-03)
    # ------------------------------------------------------------------
    def test_r3_p0_01_fixed_temp_symlinks_never_followed_or_truncated(self) -> None:
        from magi2_fitq.loader.format import write_manifest, write_moe_layer_shard
        from tests.test_head_parallel_moe import _make_synthetic_head_weights

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rdir = root / "owned.resume"
            rdir.mkdir()
            victim_cfg = root / "victim_cfg.txt"
            victim_man = root / "victim_man.txt"
            victim_moe = root / "victim_moe.txt"
            victim_cfg.write_text("DO_NOT_TRUNCATE_CFG", encoding="utf-8")
            victim_man.write_text("DO_NOT_TRUNCATE_MAN", encoding="utf-8")
            victim_moe.write_text("DO_NOT_TRUNCATE_MOE", encoding="utf-8")

            # Pre-plant symlinks at legacy fixed temp filenames inside resume_dir!
            (rdir / "config.json.tmp").symlink_to(victim_cfg)
            (rdir / "magi2_fitq_manifest.json.tmp").symlink_to(victim_man)
            (rdir / "moe_layer_01.safetensors.tmp").symlink_to(victim_moe)

            heads = _make_synthetic_head_weights(num_heads=2, num_experts=4, d_head=16, d_expert=32, seed=9)
            shard_meta = write_moe_layer_shard(rdir, 1, heads, num_experts=4, d_head=16, d_expert=32)
            core_p = rdir / CORE_SHARD_NAME
            save_file({"x": torch.zeros(2, 2)}, str(core_p))
            cfg = magi2_preview_config()
            write_manifest(
                rdir,
                cfg,
                {"file": CORE_SHARD_NAME, "bytes": core_p.stat().st_size, "sha256": sha256_file(core_p)},
                [shard_meta],
            )
            self.assertEqual(victim_cfg.read_text(encoding="utf-8"), "DO_NOT_TRUNCATE_CFG")
            self.assertEqual(victim_man.read_text(encoding="utf-8"), "DO_NOT_TRUNCATE_MAN")
            self.assertEqual(victim_moe.read_text(encoding="utf-8"), "DO_NOT_TRUNCATE_MOE")

    def test_r3_p0_02_layer_resume_rejects_noncanonical_and_symlink_shards_before_callbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            rdir = root / "out.resume"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            # Crash at layer 2 so layer 1 MoE shard is persisted in `phase="layers"`!
            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "crash_layer_2"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_moe_shard_written=lambda li, _p, _m: (_ for _ in ()).throw(RuntimeError("crash_layer_2")) if li == 2 else None,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                secret = root / "external_secret.bin"
                secret.write_bytes(b"TOP_SECRET_LOCAL_FILE")
                rstate_p = rdir / "resume_state.json"
                orig_state = json.loads(rstate_p.read_text(encoding="utf-8"))
                cb_calls: list[Path] = []

                # Case A: Manipulate `moe_shards_meta[0]["file"]` to point outside staging_dir!
                bad_escape = json.loads(json.dumps(orig_state))
                bad_escape["moe_shards_meta"][0]["file"] = "../external_secret.bin"
                bad_escape["moe_shards_meta"][0]["bytes"] = secret.stat().st_size
                bad_escape["moe_shards_meta"][0]["sha256"] = sha256_file(secret)
                rstate_p.write_text(json.dumps(bad_escape), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-canonical MoE shard filename"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        on_moe_shard_written=lambda _li, p, _m: cb_calls.append(p),
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                self.assertEqual(cb_calls, [], "Unvalidated shard reached upload callback!")

                # Case B: Replace canonical `moe_layer_01.safetensors` with a symlink to `secret`!
                rstate_p.write_text(json.dumps(orig_state), encoding="utf-8")
                shard1 = rdir / "moe_layer_01.safetensors"
                shard1_bytes = shard1.read_bytes()
                shard1.unlink()
                shard1.symlink_to(secret)
                bad_sym = json.loads(json.dumps(orig_state))
                bad_sym["moe_shards_meta"][0]["bytes"] = secret.stat().st_size
                bad_sym["moe_shards_meta"][0]["sha256"] = sha256_file(secret)
                rstate_p.write_text(json.dumps(bad_sym), encoding="utf-8")
                try:
                    with self.assertRaisesRegex(ValueError, "symlinked MoE shard"):
                        quantize_magi2.quantize_magi2_checkpoint(
                            src,
                            out,
                            preset_name="ultra",
                            core_beam=4,
                            expert_beam=4,
                            rot_in_max=32,
                            calib_samples=samples,
                            gptaq_w2="full",
                            gptaq_alpha=0.0,
                            compute_device="cpu",
                            resume_dir=rdir,
                            on_moe_shard_written=lambda _li, p, _m: cb_calls.append(p),
                            _allow_cpu_encoder=True,
                            interop=interop,
                        )
                    self.assertEqual(cb_calls, [], "Symlinked shard reached upload callback!")
                finally:
                    shard1.unlink(missing_ok=True)
                    shard1.write_bytes(shard1_bytes)
                    rstate_p.write_text(json.dumps(orig_state), encoding="utf-8")

                # Case C: Tamper with intermediate `.calib_hidden_after_layer_01.safetensors` (P1-04)!
                calib1 = rdir / ".calib_hidden_after_layer_01.safetensors"
                calib1_orig = calib1.read_bytes()
                try:
                    tampered_c = bytearray(calib1_orig)
                    tampered_c[-1] ^= 0xFF
                    calib1.write_bytes(bytes(tampered_c))
                    with self.assertRaisesRegex(ValueError, "SHA-256 verification"):
                        quantize_magi2.quantize_magi2_checkpoint(
                            src,
                            out,
                            preset_name="ultra",
                            core_beam=4,
                            expert_beam=4,
                            rot_in_max=32,
                            calib_samples=samples,
                            gptaq_w2="full",
                            gptaq_alpha=0.0,
                            compute_device="cpu",
                            resume_dir=rdir,
                            on_moe_shard_written=lambda _li, p, _m: cb_calls.append(p),
                            _allow_cpu_encoder=True,
                            interop=interop,
                        )
                    self.assertEqual(cb_calls, [], "Upload callback ran before calibration snapshot verification!")
                finally:
                    calib1.write_bytes(calib1_orig)

    def test_r3_p1_01_02_03_published_local_recovery_exclusive_lock_and_post_callback_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            rdir = root / "out.resume"
            sens_out = root / "sens.json"
            _, samples = _build_tiny_preview_source(src)
            interop = get_fitq_interop()

            # 1. R3-P1-02: Holding exclusive resume lock blocks concurrent quantizer immediately!
            held_fd = quantize_magi2._acquire_resume_dir_lock(rdir)
            try:
                with self.assertRaises(BlockingIOError):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
            finally:
                quantize_magi2._release_resume_dir_lock(held_fd)

            # 2. R3-P1-03: Mutation inside `on_before_publish` MUST be caught by post-callback full verification!
            rdir_mut = root / "mut.resume"
            out_mut = root / "out_mut"

            def _tamper_in_callback(st_dir: Path) -> None:
                cp = st_dir / CORE_SHARD_NAME
                raw = bytearray(cp.read_bytes())
                raw[-1] ^= 0x5A
                cp.write_bytes(bytes(raw))

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "full manifest verification"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out_mut,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir_mut,
                        on_before_publish=_tamper_in_callback,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                self.assertFalse(out_mut.exists())

            # 3. R3-P1-01 + P1-05: Local publish succeeds, `on_after_publish` (HF) fails ->
            #    resume dir + owner marker + `.hf_stream_gen.json` stay intact in `published_local` phase,
            #    staging hardlinks removed (st_nlink == 1), AND retry WITHOUT `--overwrite` (with existing
            #    `save_sensitivity_path`) succeeds with 0 re-encodes and cleans up `rdir` completely!
            encode_calls = {"n": 0}

            def _count_q(*a, **kw):
                encode_calls["n"] += 1
                return _fast_cpu_quantize_matrix(*a, **kw)

            gen_id, _st_sub, _reused, gfile = quantize_magi2_cli._load_or_create_stream_generation(
                rdir,
                repo_id="org/repo",
                revision="main",
                subdir="sub",
                source_dir=src,
                out_dir=out,
                aux_outputs=(sens_out,),
            )
            assert gfile is not None and gfile.is_file()

            def _fake_probe_moe(*a, **kw):
                return {"numel": 1024, "shape": [32, 32], "rot_in": 32, "err_low": 0.1, "err_high": 0.01}

            def _fake_probe_core(*a, **kw):
                return {"numel": 1024, "shape": [32, 32], "rot_in": 32, "err_low": 0.1, "err_high": 0.01}

            with (
                mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_count_q),
                mock.patch.object(sensitivity_bpw, "probe_moe_bank_sensitivity", side_effect=_fake_probe_moe),
                mock.patch.object(sensitivity_bpw, "probe_core_linear_sensitivity", side_effect=_fake_probe_core),
                mock.patch.object(quantize_magi2, "probe_core_linear_sensitivity", side_effect=_fake_probe_core),
            ):
                with self.assertRaisesRegex(RuntimeError, "HF outage after local publish"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        out,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        calib_samples=samples,
                        save_sensitivity_path=sens_out,
                        gptaq_w2="full",
                        gptaq_alpha=0.0,
                        compute_device="cpu",
                        resume_dir=rdir,
                        overwrite=False,
                        on_after_publish=lambda _d: (_ for _ in ()).throw(
                            RuntimeError("HF outage after local publish")
                        ),
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )

                self.assertGreater(encode_calls["n"], 0)
                self.assertTrue(out.is_dir())
                self.assertTrue(sens_out.is_file())
                # Ownership marker, resume_state (`published_local`), and `.hf_stream_gen.json` ALL preserved!
                self.assertTrue((rdir / ".magi2_fitq_resume_owner.json").is_file())
                self.assertTrue(gfile.is_file())
                rstate_pub = json.loads((rdir / "resume_state.json").read_text(encoding="utf-8"))
                self.assertEqual(rstate_pub["phase"], "published_local")
                # Redundant staging hardlink aliases were dropped (no writable alias in `rdir`!).
                self.assertFalse((rdir / CORE_SHARD_NAME).exists())
                self.assertEqual((out / CORE_SHARD_NAME).stat().st_nlink, 1)

                # Generation ID is reused cleanly on retry!
                gen_id2, _, reused2, _ = quantize_magi2_cli._load_or_create_stream_generation(
                    rdir,
                    repo_id="org/repo",
                    revision="main",
                    subdir="sub",
                    source_dir=src,
                    out_dir=out,
                    aux_outputs=(sens_out,),
                )
                self.assertTrue(reused2)
                self.assertEqual(gen_id2, gen_id)

                # Retry WITHOUT `overwrite=True` -> 0 re-encodes, replays shards, runs `on_after_publish` under lock!
                encode_calls["n"] = 0
                after_seen: list[Path] = []

                def _succeed_after(pub_dir: Path) -> None:
                    after_seen.append(pub_dir)
                    gfile.unlink(missing_ok=True)

                quantize_magi2.quantize_magi2_checkpoint(
                    src,
                    out,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    calib_samples=samples,
                    save_sensitivity_path=sens_out,
                    gptaq_w2="full",
                    gptaq_alpha=0.0,
                    compute_device="cpu",
                    resume_dir=rdir,
                    overwrite=False,
                    on_after_publish=_succeed_after,
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
            self.assertEqual(encode_calls["n"], 0)
            self.assertEqual(after_seen, [out])
            self.assertFalse(rdir.exists())
            self.assertTrue(verify_manifest(out, verify_hashes=True)["ok"])

    def test_r3_p1_05_qwen_resume_lock_part_tamper_codemap_and_source_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "qwen_src"
            src.mkdir()
            (src / "config.json").write_text('{"num_hidden_layers": 2}', encoding="utf-8")
            (src / "tokenizer.json").write_text('{"v": 1}', encoding="utf-8")
            save_file({"w": torch.zeros(2, 2)}, str(src / "model.safetensors"))
            out = root / "qwen.safetensors"
            rdir = root / "qwen.resume"

            # 1. Exclusive Qwen resume lock blocks concurrent second lock!
            lfd = quantize_qwen35_fitq2._acquire_qwen_resume_lock(rdir)
            try:
                with self.assertRaises(BlockingIOError):
                    quantize_qwen35_fitq2._acquire_qwen_resume_lock(rdir)
            finally:
                quantize_qwen35_fitq2._release_qwen_resume_lock(lfd)

            # 2. Source weight / tokenizer / prompt changes ALL invalidate `_build_qwen_resume_sig`!
            base_kw = dict(
                source=src,
                preset="balanced",
                target_bpw=3.0,
                min_code="fq2",
                protect_edges=True,
                attn_code=None,
                mlp_code=None,
                beam=64,
                rot_in_max=1024,
                keep_visual=False,
                num_layers=2,
                num_prompts=4,
                probe_beam=8,
                probe_low_code="fq2",
                probe_high_code="fq4",
                probe_max_rows=1024,
            )
            sig0 = quantize_qwen35_fitq2._build_qwen_resume_sig(**base_kw)
            (src / "tokenizer.json").write_text('{"v": 2}', encoding="utf-8")
            sig_tok = quantize_qwen35_fitq2._build_qwen_resume_sig(**base_kw)
            self.assertNotEqual(sig0, sig_tok)
            sig_pr = quantize_qwen35_fitq2._build_qwen_resume_sig(**base_kw, prompts_payload=["changed prompt"])
            self.assertNotEqual(sig_tok, sig_pr)

            # 3. Completed part tampering & missing snapshot digest MUST be rejected!
            quantize_qwen35_fitq2._validate_and_claim_qwen_resume_dir(src, out, rdir)
            save_file({"embed": torch.zeros(2, 2)}, str(rdir / "part_non_layer.safetensors"))
            save_file({"l0": torch.ones(2, 2)}, str(rdir / "part_layer_00.safetensors"))
            h0 = [torch.ones(1, 2, 4)]
            quantize_qwen35_fitq2._save_qwen_resume_checkpoint(
                rdir,
                layer_idx=0,
                resume_sig=sig_tok,
                hidden_payload={"hidden_list": h0, "ref_hidden_list": h0},
                sqnr_attn=[20.0],
                sqnr_mlp=[18.0],
                quant_count=2,
                owned_files={"resume_state.json", "part_non_layer.safetensors", "part_layer_00.safetensors"},
            )
            p0 = rdir / "part_layer_00.safetensors"
            p0_orig = p0.read_bytes()
            try:
                bad_p0 = bytearray(p0_orig)
                bad_p0[-1] ^= 0xFF
                p0.write_bytes(bytes(bad_p0))
                with self.assertRaisesRegex(ValueError, "size or SHA-256 mismatch"):
                    quantize_qwen35_fitq2._load_qwen_resume_checkpoint(rdir, expected_sig=sig_tok, num_layers=2)
            finally:
                p0.write_bytes(p0_orig)

            # Missing `hidden_snapshot_sha256` MUST be rejected (never optional)!
            rs_p = rdir / "resume_state.json"
            rs_doc = json.loads(rs_p.read_text(encoding="utf-8"))
            rs_doc.pop("hidden_snapshot_sha256", None)
            rs_p.write_text(json.dumps(rs_doc), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hidden_snapshot_sha256"):
                quantize_qwen35_fitq2._load_qwen_resume_checkpoint(rdir, expected_sig=sig_tok, num_layers=2)

            # 4. Cached DP code_map validation rejects empty, incomplete, and invalid code maps!
            interop = get_fitq_interop()
            expected_k = {"model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight"}
            with self.assertRaisesRegex(ValueError, "non-empty"):
                quantize_qwen35_fitq2._validate_qwen_dp_code_map({}, expected_k, interop=interop)
            with self.assertRaisesRegex(ValueError, "key mismatch"):
                quantize_qwen35_fitq2._validate_qwen_dp_code_map(
                    {"model.layers.0.mlp.gate_proj.weight": "fq3"}, expected_k, interop=interop
                )
            with self.assertRaisesRegex(ValueError, "Unknown FITQ code|invalid FITQ2 code"):
                quantize_qwen35_fitq2._validate_qwen_dp_code_map(
                    {k: "bogus" for k in expected_k}, expected_k, interop=interop
                )

    def test_r3_p1_08_and_p2_03_hessian_oom_forces_cpu_and_warmup_gt512_experts_and_missing_probe(self) -> None:
        # 1. Single-GPU Hessian OOM fallback MUST execute `_syrk_f64_cpu` on CPU (never re-enter CUDA)!
        x_list = [torch.randn(16, 8)]
        syrk_devs: list[torch.device] = []
        orig_syrk = gptaq_driver._syrk_f64_cpu

        def _spy_syrk(x, *, device=None):
            syrk_devs.append(torch.device("cpu") if device is None else torch.device(device))
            return orig_syrk(x, device=torch.device("cpu"))

        with (
            mock.patch("torch.cuda.mem_get_info", return_value=(16 << 30, 24 << 30)),
            mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch(
                "torch.zeros",
                side_effect=lambda *a, **kw: (
                    (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("single-GPU OOM"))
                    if str(kw.get("device", "")).startswith("cuda")
                    else torch.empty(*a, **{k: v for k, v in kw.items() if k != "device"}).zero_()
                ),
            ),
            mock.patch.object(gptaq_driver, "_syrk_f64_cpu", side_effect=_spy_syrk),
        ):
            h_res = gptaq_driver.compute_linear_hessian_only(x_list, device=torch.device("cuda:0"))
        self.assertEqual(syrk_devs, [torch.device("cpu")], "Hessian OOM fallback re-entered CUDA!")
        x_d = x_list[0].double()
        self.assertTrue(torch.allclose(h_res, (x_d.t() @ x_d) / 16.0, atol=1e-6))

        # 2. Missing/non-callable runtime probe MUST fail closed in `_prewarm_fitq_cuda_runtime`!
        missing_probe_interop = types.SimpleNamespace(cuda_rt=types.SimpleNamespace())
        with (
            mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
            mock.patch("torch.cuda.synchronize"),
        ):
            with self.assertRaisesRegex(RuntimeError, "missing or not callable"):
                gptaq_driver._prewarm_fitq_cuda_runtime([torch.device("cpu")], missing_probe_interop, beam=32)

        # 3. Triton warmup with num_experts > 512 compiles BOTH the standard <=512 replay specialization (1)
        #    AND the large >512 specialization (600), restoring global warmup state cleanly afterwards!
        seen_e_counts: list[int] = []

        def _rec_e(a_i8, x_sc, w_s8, w_sc, gather, off, *, out_dtype=torch.float32, **kw):
            seen_e_counts.append(int(w_s8.shape[0]))
            return torch.zeros((16, w_s8.shape[1]), dtype=out_dtype)

        saved_warmed3 = set(gptaq_driver._TRITON_WARMED_SHAPES)
        gptaq_driver._TRITON_WARMED_SHAPES.clear()
        try:
            with (
                mock.patch("torch.cuda.device", side_effect=lambda _d: nullcontext()),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm", side_effect=_rec_e),
                mock.patch.object(gptaq_driver, "grouped_int8_gemm_swiglu7", side_effect=_rec_e),
            ):
                gptaq_driver._warmup_triton_grouped_int8_once(
                    torch.device("cpu"), 64, 32, num_experts=600, out_dtype=torch.bfloat16, warm_fused_swiglu7=True
                )
        finally:
            gptaq_driver._TRITON_WARMED_SHAPES.clear()
            gptaq_driver._TRITON_WARMED_SHAPES.update(saved_warmed3)
        self.assertIn(1, seen_e_counts)
        self.assertIn(600, seen_e_counts)

        # 4. R3-P1-08: `_syrk_f64_cpu(..., device=cpu)` moves CUDA inputs to CPU BEFORE FP64 matmul!
        if torch.cuda.is_available():
            x_gpu = torch.randn(16, 8, device="cuda:0", dtype=torch.bfloat16)
            h_cpu = gptaq_driver._syrk_f64_cpu(x_gpu, device=torch.device("cpu"))
            self.assertEqual(h_cpu.device.type, "cpu")
            self.assertEqual(h_cpu.dtype, torch.float64)
            x_ref = x_gpu.cpu().double()
            self.assertTrue(torch.allclose(h_cpu, x_ref.t() @ x_ref, atol=1e-6))

    # ------------------------------------------------------------------
    # Round-4 P0/P1/P2 blockers: path collisions, inode-bound cleanup, crash-idempotent publish,
    # descriptor-continuous safetensors writes, strict fsync, Qwen symlink fingerprint & DP budget,
    # empty sensitivity rejection & core floor enforcement.
    # ------------------------------------------------------------------
    def test_r4_p0_01_and_p0_02_comprehensive_path_collision_and_inode_cleanup_safety(self) -> None:
        from magi2_fitq.loader import format as fmt_mod
        from magi2_fitq.quantizer import quantize_magi2

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            rdir = root / "res"
            src.mkdir()
            dst.mkdir()
            rdir.mkdir()
            (src / "model.safetensors").write_bytes(b"source-shard")
            (dst / "core.safetensors").write_bytes(b"existing-core")

            # R4-P0-01A: sensitivity output colliding with existing dst/core.safetensors MUST fail pre-flight!
            with self.assertRaisesRegex(ValueError, "protected directory"):
                quantize_magi2._validate_all_publication_paths(
                    src=src,
                    dst=dst,
                    resume_dir=rdir,
                    save_sensitivity_path=dst / "core.safetensors",
                )

            # R4-P0-01B: unified output colliding with original source dir MUST fail pre-flight & merge!
            with self.assertRaisesRegex(ValueError, "protected directory"):
                quantize_magi2._validate_all_publication_paths(
                    src=src,
                    dst=dst,
                    resume_dir=rdir,
                    save_sensitivity_path=None,
                    extra_output_files=[src / "unified.safetensors"],
                )

            # R4-P0-01C: auxiliary output colliding with publish or resume lockfile MUST fail pre-flight!
            with self.assertRaisesRegex(ValueError, "lockfile"):
                quantize_magi2._validate_all_publication_paths(
                    src=src,
                    dst=dst,
                    resume_dir=rdir,
                    save_sensitivity_path=dst.parent / f".{dst.name}.publish.lock",
                )
            with self.assertRaisesRegex(ValueError, "lockfile"):
                quantize_magi2._validate_all_publication_paths(
                    src=src,
                    dst=dst,
                    resume_dir=rdir,
                    save_sensitivity_path=rdir.parent / f".{rdir.name}.resume.lock",
                )

            # R4-P0-02: unified output inside resume_dir (e.g. resume_dir/core.safetensors) MUST fail pre-flight!
            with self.assertRaisesRegex(ValueError, "protected directory"):
                quantize_magi2._validate_all_publication_paths(
                    src=src,
                    dst=dst,
                    resume_dir=rdir,
                    save_sensitivity_path=None,
                    extra_output_files=[rdir / "core.safetensors"],
                )

            # R4-P0-02 + P0-01: Inode-identity-bound cleanup MUST NOT unlink a replaced file!
            quantize_magi2._atomic_write_json(
                {"owner": "magi2_fitq_resume", "version": 1, "kind": "quantize"},
                rdir / quantize_magi2._RESUME_OWNER_MARKER,
            )
            owned_core = rdir / "core.safetensors"
            owned_core.write_bytes(b"original-owned")
            orig_id = quantize_magi2._stat_file_identity(owned_core)
            self.assertIsNotNone(orig_id)
            # Replace with a distinct inode (external/newly published file at same name)
            replacement = rdir / "external_new.bin"
            replacement.write_bytes(b"precious-user-file")
            os.replace(replacement, owned_core)
            new_id = quantize_magi2._stat_file_identity(owned_core)
            self.assertNotEqual(orig_id, new_id)

            cleaned_dir = quantize_magi2._cleanup_owned_resume_files(
                rdir,
                ["core.safetensors"],
                remove_dir_if_empty=True,
                kind="quantize",
                owned_identities={"core.safetensors": orig_id},  # type: ignore[dict-item]
            )
            self.assertFalse(cleaned_dir)
            self.assertTrue(owned_core.is_file())
            self.assertEqual(owned_core.read_bytes(), b"precious-user-file")

            # R4-P1-02: `_atomic_save_safetensors_exclusive` writes directly through open fd (zero save_file reopen)
            st_out = root / "direct_fd.safetensors"
            tensors_in = {
                "a_bf16": torch.randn(4, 8, dtype=torch.bfloat16),
                "b_i32": torch.arange(12, dtype=torch.int32).reshape(3, 4),
                "c_empty": torch.empty((0, 4), dtype=torch.float32),
            }
            with mock.patch.object(fmt_mod, "save_file", side_effect=AssertionError("must not call pathname save_file")):
                digest, nbytes = fmt_mod._atomic_save_safetensors_exclusive(
                    st_out, tensors_in, metadata={"format": "test"}, overwrite=False
                )
            self.assertEqual(nbytes, st_out.stat().st_size)
            self.assertEqual(digest, fmt_mod.sha256_file(st_out))
            with safe_open(str(st_out), framework="pt", device="cpu") as fh:
                self.assertEqual(fh.metadata(), {"format": "test"})
                for k, v in tensors_in.items():
                    self.assertTrue(torch.equal(fh.get_tensor(k), v))

            # R4-P1-02: `_fsync_fd_strict` propagates EIO (never swallows real I/O errors!)
            with mock.patch("os.fsync", side_effect=OSError(errno.EIO, "disk I/O error")):
                with self.assertRaises(OSError) as cm_io:
                    fmt_mod._fsync_fd_strict(0)
                self.assertEqual(cm_io.exception.errno, errno.EIO)

            # R4-P1-02: `_publish_temp_file_atomic(overwrite=False)` EPERM fallback uses atomic O_CREAT|O_EXCL
            tmp_src = root / "tmp_no_clobber.bin"
            dst_exist = root / "dst_exist.bin"
            tmp_src.write_bytes(b"new-payload")
            dst_exist.write_bytes(b"keep-me")
            with mock.patch("os.link", side_effect=OSError(errno.EPERM, "hardlinks unsupported")):
                with self.assertRaises(FileExistsError):
                    fmt_mod._publish_temp_file_atomic(tmp_src, dst_exist, overwrite=False)
            self.assertEqual(dst_exist.read_bytes(), b"keep-me")

    def test_r4_p1_01_rename_crash_window_and_p1_04_qwen_symlinks_and_p1_11_bpw_empty(self) -> None:
        from magi2_fitq.quantizer import quantize_magi2, sensitivity_bpw
        from scripts import quantize_magi2_cli, quantize_qwen35_fitq2

        interop = get_fitq_interop()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. R4-P1-01: Crash after rename (`phase="publishing_local"`, `dst` already valid) resumes cleanly
            #    WITHOUT `overwrite=True` and executes `on_after_publish`!
            src = root / "src"
            _, _samples = _build_tiny_preview_source(src)
            dst = root / "out_crash_window"
            rdir = root / "res_crash_window"
            # Run once with `on_after_publish` raising right after local publish, then downgrade phase to `publishing_local`
            # to simulate a crash between `os.rename(publish_source_dir, dst)` and writing `phase="published_local"`!
            after_calls = {"n": 0}

            def _fail_first(_p: Path) -> None:
                after_calls["n"] += 1
                if after_calls["n"] == 1:
                    raise RuntimeError("simulated crash after local publish")

            with mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix):
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    quantize_magi2.quantize_magi2_checkpoint(
                        src,
                        dst,
                        preset_name="ultra",
                        core_beam=4,
                        expert_beam=4,
                        rot_in_max=32,
                        compute_device="cpu",
                        overwrite=False,
                        resume_dir=rdir,
                        on_after_publish=_fail_first,
                        _allow_cpu_encoder=True,
                        interop=interop,
                    )
                st_p = rdir / quantize_magi2._RESUME_STATE_NAME
                st_doc = json.loads(st_p.read_text(encoding="utf-8"))
                st_doc["phase"] = "publishing_local"
                st_p.write_text(json.dumps(st_doc), encoding="utf-8")

                # Restart with overwrite=False: MUST recognize `dst` matches `published_manifest_sha256` & succeed!
                res_rec = quantize_magi2.quantize_magi2_checkpoint(
                    src,
                    dst,
                    preset_name="ultra",
                    core_beam=4,
                    expert_beam=4,
                    rot_in_max=32,
                    compute_device="cpu",
                    overwrite=False,
                    resume_dir=rdir,
                    on_after_publish=_fail_first,
                    _allow_cpu_encoder=True,
                    interop=interop,
                )
            self.assertEqual(after_calls["n"], 2)
            self.assertTrue(Path(res_rec["manifest"]).is_file())
            self.assertFalse(rdir.exists())

            # 2. R4-P2-01 & R4-P2-02 & R4-P2-03 & R4-P2-04:
            # Symlinked JSON rejected by `_read_json_nofollow`
            real_j = root / "real.json"
            real_j.write_text("{}", encoding="utf-8")
            link_j = root / "link.json"
            link_j.symlink_to(real_j)
            with self.assertRaisesRegex(ValueError, "symlink"):
                quantize_magi2._read_json_nofollow(link_j)
            # Interrupted core merge temp name matches `_is_allowed_magi2_owned_temp`
            self.assertTrue(quantize_magi2._is_allowed_magi2_owned_temp(".core.safetensors.tmp-abcd1234.safetensors"))
            # `_atomic_write_json` rejects unserializable payload without creating temp file
            before_files = set(p.name for p in root.iterdir())
            with self.assertRaises(TypeError):
                quantize_magi2._atomic_write_json({"bad": object()}, root / "bad.json")
            self.assertEqual(set(p.name for p in root.iterdir()), before_files)
            # `_IncrementalHFShardUploader._send_sentinel_once` keeps `_sentinel_sent=False` if `queue.put` raises
            up_dummy = object.__new__(quantize_magi2_cli._IncrementalHFShardUploader)
            up_dummy._lock = threading.Lock()
            up_dummy._sentinel_sent = False
            up_dummy._q = mock.Mock()
            up_dummy._q.put.side_effect = RuntimeError("queue failure")
            with self.assertRaisesRegex(RuntimeError, "queue failure"):
                up_dummy._send_sentinel_once()
            self.assertFalse(up_dummy._sentinel_sent)

            # 3. R4-P1-04 & R4-P1-05 & R4-P2-10: Qwen symlinked source fingerprint + DP budget/digest + report no-overwrite
            q_blobs = root / "hf_blobs"
            q_snap = root / "hf_snapshot"
            q_blobs.mkdir()
            q_snap.mkdir()
            blob_cfg = q_blobs / "blob_cfg"
            blob_shard = q_blobs / "blob_shard"
            blob_cfg.write_text('{"num_hidden_layers": 2}', encoding="utf-8")
            blob_shard.write_bytes(b"weights-v1")
            (q_snap / "config.json").symlink_to(blob_cfg)
            (q_snap / "model.safetensors").symlink_to(blob_shard)
            fp1 = quantize_qwen35_fitq2._fingerprint_qwen_source_dir(q_snap)
            self.assertIn("config.json", fp1["meta_files"])
            self.assertIn("model.safetensors", fp1["shards"])
            blob_shard.write_bytes(b"weights-v2")
            fp2 = quantize_qwen35_fitq2._fingerprint_qwen_source_dir(q_snap)
            self.assertNotEqual(fp1["shards"], fp2["shards"])

            # DP digest + budget validation
            k_a = "model.layers.1.mlp.gate_proj.weight"
            good_map = {k_a: "fq3"}
            good_sha = quantize_qwen35_fitq2._code_map_digest(good_map)
            quantize_qwen35_fitq2._validate_qwen_dp_code_map(
                good_map, {k_a}, interop=interop, expected_sha256=good_sha,
                allowed_codes=["fq2", "fq3", "fq4"], param_counts={k_a: 1024}, target_bpw=3.5,
            )
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                quantize_qwen35_fitq2._validate_qwen_dp_code_map(
                    {k_a: "fq4"}, {k_a}, interop=interop, expected_sha256=good_sha,
                )
            with self.assertRaisesRegex(ValueError, "exceeds target_bpw"):
                quantize_qwen35_fitq2._validate_qwen_dp_code_map(
                    {k_a: "fq4"}, {k_a}, interop=interop, param_counts={k_a: 1024}, target_bpw=2.5,
                )
            # Report no-overwrite check
            rep_file = root / "existing.report.json"
            rep_file.write_text('{"old": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                quantize_qwen35_fitq2._atomic_write_json_fsync({"new": True}, rep_file, overwrite=False)
            self.assertEqual(json.loads(rep_file.read_text(encoding="utf-8")), {"old": True})

            # 4. R4-P1-11 & R4-P2-07 & R5-P2-06: Empty sensitivity stats rejected; min_attn_code cannot undercut min_core_code!
            with self.assertRaisesRegex(ValueError, "empty sensitivity"):
                sensitivity_bpw.solve_magi2_fitq2_code_map({}, target_bpw=2.0, interop=interop)
            sample_stats = {
                "block.layers.0.attention.linear_qkv.weight": {"numel": 4096, "shape": [64, 64], "err_low": 0.01, "err_high": 0.009},
                "block.layers.0.mlp.dense_w2.weight": {"numel": 4096, "shape": [64, 64], "err_low": 10.0, "err_high": 0.01},
            }
            cm_floor, _ = sensitivity_bpw.solve_magi2_fitq2_code_map(
                sample_stats,
                target_bpw=3.5,
                min_core_code="fq3p5",
                min_attn_code="fq2",  # more permissive than min_core_code -> MUST NOT undercut fq3p5!
                interop=interop,
            )
            self.assertGreaterEqual(
                interop.spec._spec(cm_floor["block.layers.0.attention.linear_qkv.weight"]).bits,
                interop.spec._spec("fq3p5").bits,
            )

    def test_r5_p1_01_02_03_and_p2_01_03_04_end_to_end_recovery_and_hygiene(self) -> None:
        from magi2_fitq.loader import format as fmt_mod
        from magi2_fitq.quantizer import quantize_magi2
        from scripts import quantize_magi2_cli, quantize_qwen35_fitq2

        interop = get_fitq_interop()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            _, _samples = _build_tiny_preview_source(src)
            dst = root / "out_hf_retry"
            rdir = root / "res_hf_retry"
            unified_out = root / "unified_retry.safetensors"

            # 1. R5-P1-01 & R5-P1-03: Full CLI sharded-HF-committed -> unified-HF-failed -> --resume retry!
            #    Verify _commit_with_retry returns exact CommitInfo.oid, Run 2 skips ALL staging re-uploads,
            #    and unified commit pins exact parent_commit == sharded_oid (NOT a racy fallback HEAD)!
            commit_log: list[dict[str, object]] = []
            remote_files: dict[str, tuple[str, int]] = {}
            head_state = {"sha": "sha-initial-000", "fail_unified": True}

            class _FakeOp:
                def __init__(self, **kw):
                    self.__dict__.update(kw)

            class _FakeCopyOp:
                def __init__(self, *, src_path_in_repo: str, path_in_repo: str, src_revision: str | None = None):
                    self.src_path_in_repo = src_path_in_repo
                    self.path_in_repo = path_in_repo
                    self.src_revision = src_revision

            class _FakeDeleteOp:
                def __init__(self, *, path_in_repo: str):
                    self.path_in_repo = path_in_repo

            class _FakeHfApi:
                def __init__(self, token: str | None = None):
                    self.token = token

                def create_repo(self, **kw):
                    return None

                def get_paths_info(self, *, repo_id: str, paths: list[str], repo_type: str = "model", revision: str = "main"):
                    out_info = []
                    for p_r in paths:
                        if p_r in remote_files:
                            sha_r, sz_r = remote_files[p_r]
                            out_info.append({"path": p_r, "lfs": {"sha256": sha_r, "size": sz_r}})
                    return out_info

                def repo_info(self, *, repo_id: str, repo_type: str = "model", revision: str = "main"):
                    return types.SimpleNamespace(sha=head_state["sha"])

                def create_commit(self, **kw):
                    ops = kw["operations"]
                    parent_c = kw.get("parent_commit")
                    if parent_c is not None and parent_c != head_state["sha"]:
                        raise RuntimeError(f"412 Precondition Failed: {parent_c} != {head_state['sha']}")
                    is_unified = len(ops) == 1 and getattr(ops[0], "path_in_repo", "") == "unified/model.safetensors"
                    if is_unified and head_state["fail_unified"]:
                        raise RuntimeError("simulated transient failure on unified upload")
                    for op in ops:
                        if isinstance(op, _FakeDeleteOp):
                            remote_files.pop(op.path_in_repo, None)
                        elif isinstance(op, _FakeCopyOp):
                            remote_files[op.path_in_repo] = remote_files[op.src_path_in_repo]
                        else:
                            fp = Path(op.path_or_fileobj)
                            remote_files[op.path_in_repo] = (sha256_file(fp), int(fp.stat().st_size))
                    new_sha = f"sha-commit-{len(commit_log) + 1}"
                    head_state["sha"] = new_sha
                    commit_log.append(
                        {
                            "parent_commit": parent_c,
                            "oid": new_sha,
                            "paths": [getattr(op, "path_in_repo", "") for op in ops],
                            "is_unified": is_unified,
                        }
                    )
                    return types.SimpleNamespace(oid=new_sha)

            fake_hf_mod = types.SimpleNamespace(
                HfApi=_FakeHfApi,
                CommitOperationAdd=_FakeOp,
                CommitOperationCopy=_FakeCopyOp,
                CommitOperationDelete=_FakeDeleteOp,
            )
            cli_argv = [
                "quantize_magi2_cli.py",
                "--source", str(src),
                "--out", str(dst),
                "--preset", "ultra",
                "--core-beam", "4",
                "--expert-beam", "4",
                "--rot-in-max", "32",
                "--device", "cpu",
                "--resume-dir", str(rdir),
                "--also-merge-single-file", str(unified_out),
                "--hf-stream-repo", "test/magi2-retry",
                "--hf-stream-subdir", "sub",
                "--hf-stream-single-file-path", "unified/model.safetensors",
            ]
            orig_quant_fn = quantize_magi2_cli.quantize_magi2_checkpoint

            def _cpu_quant_wrapper(*a, **kw):
                kw["_allow_cpu_encoder"] = True
                kw["interop"] = interop
                return orig_quant_fn(*a, **kw)

            with (
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_testtoken123456"}),
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod}),
                mock.patch.object(interop.encoder, "quantize_matrix", side_effect=_fast_cpu_quantize_matrix),
                mock.patch.object(quantize_magi2_cli, "quantize_magi2_checkpoint", side_effect=_cpu_quant_wrapper),
                mock.patch.object(quantize_magi2_cli.time, "sleep", return_value=None),
                mock.patch.object(sys, "argv", cli_argv),
            ):
                # Run 1: commits sharded HF (and deletes .staging-*), then fails on unified upload!
                with self.assertRaisesRegex(RuntimeError, "simulated transient failure on unified upload"):
                    quantize_magi2_cli.main()
                commits_after_run1 = len(commit_log)
                sharded_oid = commit_log[-1]["oid"]
                self.assertEqual(head_state["sha"], sharded_oid)
                self.assertFalse(any(".staging-" in p for p in remote_files))

                # Run 2: retries with --resume. MUST NOT re-upload any staging shard, MUST pin exact `sharded_oid`,
                # MUST NOT hit 412, and MUST clean up resume_dir cleanly!
                head_state["fail_unified"] = False
                quantize_magi2_cli.main()
                self.assertEqual(len(commit_log), commits_after_run1 + 1)
                final_commit = commit_log[-1]
                self.assertTrue(final_commit["is_unified"])
                self.assertEqual(final_commit["parent_commit"], sharded_oid)
                self.assertFalse(any(".staging-" in p for p in remote_files))
                self.assertIn("unified/model.safetensors", remote_files)
                self.assertFalse(rdir.exists())

            # 2. R5-P2-01: merge_sharded_to_single_safetensors MUST NOT create directories inside forbidden_dirs!
            nested_bad = dst / "should_never_exist" / "u.safetensors"
            with self.assertRaisesRegex(ValueError, "protected directory"):
                fmt_mod.merge_sharded_to_single_safetensors(dst, nested_bad)
            self.assertFalse((dst / "should_never_exist").exists())

            # 3. R5-P1-02 & R5-P2-04: Qwen published_out peek + dp_code_map_sha256 binding in resume_state.json
            q_src = root / "q_src"
            q_src.mkdir()
            q_out = root / "q_out.safetensors"
            q_out.write_bytes(b"qwen-published-bytes")
            q_sha = sha256_file(q_out)
            q_rdir = root / "q_res"
            q_rdir.mkdir()
            # Unrelated existing output without published_out state -> MUST fail _validate_qwen_out_path(overwrite=False)
            self.assertFalse(quantize_qwen35_fitq2._peek_qwen_published_out(q_rdir, q_out))
            with self.assertRaises(FileExistsError):
                quantize_qwen35_fitq2._validate_qwen_out_path(q_src, q_out, overwrite=False)
            # With matching published_out state -> peek returns True and pre-flight validation passes without --overwrite!
            (q_rdir / quantize_qwen35_fitq2._QWEN_RESUME_STATE_NAME).write_text(
                json.dumps({"phase": "published_out", "published_out_sha256": q_sha}),
                encoding="utf-8",
            )
            self.assertTrue(quantize_qwen35_fitq2._peek_qwen_published_out(q_rdir, q_out))
            quantize_qwen35_fitq2._validate_qwen_out_path(
                q_src, q_out, overwrite=quantize_qwen35_fitq2._peek_qwen_published_out(q_rdir, q_out)
            )
            # _save_qwen_resume_checkpoint persists dp_code_map_sha256 and _load_qwen_resume_checkpoint returns it
            q_rdir2 = root / "q_res2"
            q_rdir2.mkdir()
            p_non = q_rdir2 / "part_non_layer.safetensors"
            p_l0 = q_rdir2 / "part_layer_00.safetensors"
            save_file({"a": torch.zeros(2)}, str(p_non))
            save_file({"b": torch.zeros(2)}, str(p_l0))
            quantize_qwen35_fitq2._save_qwen_resume_checkpoint(
                q_rdir2,
                layer_idx=0,
                resume_sig="sig-dp-bind",
                hidden_payload={"hidden_list": [torch.zeros(1, 2)]},
                sqnr_attn=[20.0],
                sqnr_mlp=[16.0],
                quant_count=2,
                owned_files={"part_non_layer.safetensors", "part_layer_00.safetensors"},
                dp_code_map_sha256="deadbeef1234",
            )
            loaded_q = quantize_qwen35_fitq2._load_qwen_resume_checkpoint(
                q_rdir2, expected_sig="sig-dp-bind", num_layers=2
            )
            self.assertEqual(loaded_q["dp_code_map_sha256"], "deadbeef1234")

            # 4. R5-P2-03: _load_or_create_stream_generation rejects symlink gen_file
            g_rdir = root / "g_res"
            quantize_magi2._claim_owned_resume_dir(src, root / "g_out", g_rdir, kind="quantize")
            real_g = root / "real_gen.json"
            real_g.write_text("{}", encoding="utf-8")
            (g_rdir / ".hf_stream_gen.json").symlink_to(real_g)
            with self.assertRaisesRegex(ValueError, "symlink"):
                quantize_magi2_cli._load_or_create_stream_generation(
                    g_rdir, repo_id="r/x", revision="main", subdir="s"
                )


if __name__ == "__main__":
    unittest.main()
