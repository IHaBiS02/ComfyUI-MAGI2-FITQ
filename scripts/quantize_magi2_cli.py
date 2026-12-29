#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""CLI for planning and streaming FITQ 2.0 quantization of MAGI-2-preview, Refiner, and MAGI-2."""

from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time
from typing import Any, Optional, Sequence
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import magi2_flagship_config, magi2_preview_config, magi2_refiner_config
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    MANIFEST_NAME,
    merge_sharded_to_single_safetensors,
)
from magi2_fitq.quantizer.quantize_magi2 import (
    QUANT_PRESETS,
    estimate_quantized_plan,
    quantize_magi2_checkpoint,
)
from magi2_fitq.quantizer.sensitivity_bpw import load_code_map_json


_SENSITIVE_URL_QUERY_RE = re.compile(r"(https?://[^\s?\"']+)\?[^\s\"']+")
_SENSITIVE_USERINFO_RE = re.compile(r"(https?://)[^\s/@\"']+@")
_SENSITIVE_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)
_SENSITIVE_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_MOE_SHARD_NAME_RE = re.compile(r"^moe_layer_\d+\.safetensors$")


def _sanitize_error_message(exc: BaseException) -> str:
    """Strip query strings, URL userinfo, Bearer headers, and HF tokens from error text before logging."""
    msg = str(exc)
    msg = _SENSITIVE_USERINFO_RE.sub(r"\1<redacted>@", msg)
    msg = _SENSITIVE_URL_QUERY_RE.sub(r"\1?<redacted>", msg)
    msg = _SENSITIVE_BEARER_RE.sub(r"\1<redacted>", msg)
    msg = _SENSITIVE_HF_TOKEN_RE.sub("<redacted_hf_token>", msg)
    return msg


def _repo_join(subdir: str, filename: str) -> str:
    clean_sub = subdir.strip().strip("/")
    clean_file = filename.strip().lstrip("/")
    return f"{clean_sub}/{clean_file}" if clean_sub else clean_file


def _validate_remote_single_file_path(subdir: str, single_file_path: str) -> str:
    """Normalize and reject remote single-file paths that collide with sharded checkpoint artifacts."""
    norm = single_file_path.strip().lstrip("/")
    if not norm or norm.endswith("/"):
        raise ValueError(f"Invalid --hf-stream-single-file-path: {single_file_path!r}")
    clean_sub = subdir.strip().strip("/")
    if clean_sub and norm == clean_sub:
        raise ValueError(
            f"--hf-stream-single-file-path {norm!r} collides with --hf-stream-subdir {clean_sub!r}"
        )
    reserved = {_repo_join(clean_sub, CORE_SHARD_NAME), _repo_join(clean_sub, "config.json"), _repo_join(clean_sub, MANIFEST_NAME)}
    if norm in reserved:
        raise ValueError(
            f"--hf-stream-single-file-path {norm!r} collides with sharded checkpoint artifact in {clean_sub!r}"
        )
    parent, _, base = norm.rpartition("/")
    if parent == clean_sub and _MOE_SHARD_NAME_RE.match(base):
        raise ValueError(
            f"--hf-stream-single-file-path {norm!r} collides with MoE shard filename {base!r} in {clean_sub!r}"
        )
    return norm


def _get_remote_head_sha(api: Any, repo_id: str, revision: str) -> Optional[str]:
    if not hasattr(api, "repo_info"):
        return None
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model", revision=revision)
        sha = getattr(info, "sha", None)
        return str(sha) if sha else None
    except Exception:
        return None


def _remote_manifest_exists(api: Any, repo_id: str, subdir: str, revision: str) -> bool:
    manifest_remote = _repo_join(subdir, MANIFEST_NAME)
    if hasattr(api, "file_exists"):
        try:
            return bool(api.file_exists(repo_id=repo_id, filename=manifest_remote, repo_type="model", revision=revision))
        except Exception:
            return False
    return False


def _commit_with_retry(
    api: Any,
    *,
    repo_id: str,
    operations: list[Any],
    commit_message: str,
    revision: str = "main",
    parent_commit: Optional[str] = None,
    max_retries: int = 5,
    base_backoff_s: float = 5.0,
) -> None:
    last_exc: Optional[BaseException] = None
    for attempt in range(max(1, int(max_retries))):
        try:
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "repo_type": "model",
                "operations": operations,
                "commit_message": commit_message,
            }
            if revision != "main":
                kwargs["revision"] = revision
            if parent_commit is not None:
                kwargs["parent_commit"] = parent_commit
            api.create_commit(**kwargs)
            return
        except Exception as exc:
            last_exc = exc
            # Do not blindly retry non-transient parent_commit conflict errors (412 Precondition Failed).
            if parent_commit is not None and "412" in str(exc):
                raise
            if attempt + 1 < max_retries:
                sleep_s = float(base_backoff_s) * (2 ** attempt)
                logging.warning(
                    "HF commit attempt %d/%d failed (%s: %s); retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    _sanitize_error_message(exc),
                    sleep_s,
                )
                time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def _upload_file_with_retry(
    api: Any,
    *,
    repo_id: str,
    local_path: Path,
    path_in_repo: str,
    commit_message: str,
    revision: str = "main",
    max_retries: int = 5,
    base_backoff_s: float = 5.0,
) -> None:
    last_exc: Optional[BaseException] = None
    for attempt in range(max(1, int(max_retries))):
        try:
            kwargs: dict[str, Any] = {
                "path_or_fileobj": str(local_path),
                "path_in_repo": path_in_repo,
                "repo_id": repo_id,
                "repo_type": "model",
                "commit_message": commit_message,
            }
            if revision != "main":
                kwargs["revision"] = revision
            api.upload_file(**kwargs)
            return
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                sleep_s = float(base_backoff_s) * (2 ** attempt)
                logging.warning(
                    "HF single-file upload attempt %d/%d failed (%s: %s); retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    _sanitize_error_message(exc),
                    sleep_s,
                )
                time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


class _IncrementalHFShardUploader:
    """Single-worker background daemon uploader that commits finished MoE shards in batches to HF Hub.

    Hardening invariants:
      - `CommitOperationAdd` construction runs INSIDE `_commit_batch()`'s try/except so local I/O or
        hashing failures are captured into `failed_items` instead of killing the worker silently.
      - Any unexpected worker crash is captured into `self.fatal_error`; `_done_event` is always set.
      - `flush_and_join()` and `abort_and_join()` separate sentinel submission from worker completion
        and ALWAYS wait for worker termination before returning (safe across re-entrant/interrupted calls).
      - `reconcile_expected_shards()` verifies EVERY expected manifest shard against `confirmed_remote_paths`
        and uploads any missing/failed shard from the published local checkpoint directory before the
        manifest is ever published.
    """

    def __init__(
        self,
        api: Any,
        repo_id: str,
        *,
        subdir: str = "",
        revision: str = "main",
        batch_layers: int = 4,
        max_retries: int = 5,
        base_backoff_s: float = 5.0,
        commit_op_cls: Any = None,
    ) -> None:
        if commit_op_cls is None:
            from huggingface_hub import CommitOperationAdd

            commit_op_cls = CommitOperationAdd
        self.api = api
        self.repo_id = repo_id
        self.subdir = subdir
        self.revision = revision
        self.batch_layers = max(1, int(batch_layers))
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self._commit_op_cls = commit_op_cls

        self._q: queue.Queue[Optional[tuple[int, Path, str]]] = queue.Queue()
        self._abort = threading.Event()
        self._done_event = threading.Event()
        self._lock = threading.Lock()
        self._sentinel_sent = False
        self.uploaded_files: list[str] = []
        self.confirmed_remote_paths: set[str] = set()
        # On --resume, pre-seed confirmed_remote_paths from existing HF repo files so already-uploaded shards skip re-upload!
        if hasattr(api, "list_repo_files"):
            try:
                existing_files = api.list_repo_files(repo_id=repo_id, repo_type="model", revision=revision)
                self.confirmed_remote_paths.update(str(p) for p in existing_files)
            except Exception:
                pass
        self.failed_items: list[tuple[int, str]] = []
        self.errors: list[str] = []
        self.fatal_error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="magi2-hf-shard-stream", daemon=True
        )
        self._thread.start()

    def enqueue_shard(self, layer_idx: int, shard_path: Path, filename: str) -> None:
        if self._abort.is_set():
            return
        remote_path = _repo_join(self.subdir, filename)
        with self._lock:
            if remote_path in self.confirmed_remote_paths:
                logging.info("HF stream resume: skipping already-uploaded shard %s", remote_path)
                return
        self._q.put((int(layer_idx), Path(shard_path), str(filename)))

    def _commit_batch(self, batch: list[tuple[int, Path, str]]) -> None:
        if not batch or self._abort.is_set():
            return
        layer_ids = [li for li, _, _ in batch]
        remote_paths = [_repo_join(self.subdir, fname) for _, _, fname in batch]
        msg = f"Stream MoE shards layers {layer_ids[0]:02d}-{layer_ids[-1]:02d} ({len(batch)} files)"
        try:
            # Construct CommitOperationAdd INSIDE try/except so local file read/hash failures never kill worker!
            ops = [
                self._commit_op_cls(
                    path_in_repo=rpath,
                    path_or_fileobj=str(local_path),
                )
                for (_, local_path, _), rpath in zip(batch, remote_paths)
            ]
            _commit_with_retry(
                self.api,
                repo_id=self.repo_id,
                operations=ops,
                commit_message=msg,
                revision=self.revision,
                max_retries=self.max_retries,
                base_backoff_s=self.base_backoff_s,
            )
            with self._lock:
                self.uploaded_files.extend(fname for _, _, fname in batch)
                self.confirmed_remote_paths.update(remote_paths)
            logging.info("Streamed %d MoE shard(s) to %s: %s", len(batch), self.repo_id, [f for _, _, f in batch])
        except Exception as exc:
            san = _sanitize_error_message(exc)
            logging.error(
                "Background HF shard batch upload failed for layers %s (%s: %s); will retry after local publish",
                layer_ids,
                type(exc).__name__,
                san,
            )
            with self._lock:
                self.failed_items.extend((li, fname) for li, _, fname in batch)
                self.errors.append(f"layers {layer_ids}: {type(exc).__name__}: {san}")

    def _worker_loop(self) -> None:
        pending: list[tuple[int, Path, str]] = []
        try:
            while True:
                item = self._q.get()
                if item is None:
                    if pending and not self._abort.is_set():
                        self._commit_batch(pending)
                    pending.clear()
                    return
                if self._abort.is_set():
                    continue
                pending.append(item)
                if len(pending) >= self.batch_layers:
                    self._commit_batch(pending)
                    pending.clear()
        except BaseException as exc:
            with self._lock:
                self.fatal_error = exc
                self.errors.append(f"worker_fatal: {type(exc).__name__}: {_sanitize_error_message(exc)}")
                for li, _, fname in pending:
                    self.failed_items.append((li, fname))
            pending.clear()
        finally:
            self._done_event.set()

    def _send_sentinel_once(self) -> None:
        with self._lock:
            if not self._sentinel_sent:
                self._sentinel_sent = True
                self._q.put(None)

    def flush_and_join(self) -> None:
        """Drain all queued shard uploads and wait for worker termination before staging moves."""
        self._send_sentinel_once()
        self._thread.join()
        self._done_event.wait()

    def abort_and_join(self) -> None:
        """Stop pending uploads cleanly and ALWAYS wait for worker termination before staging cleanup."""
        self._abort.set()
        self._send_sentinel_once()
        self._thread.join()
        self._done_event.wait()

    def retry_failed_from_dir(self, published_dir: Path) -> None:
        """Retry any failed shards from `published_dir`, removing each item ONLY after commit succeeds."""
        while True:
            with self._lock:
                if not self.failed_items:
                    return
                chunk = list(self.failed_items[: self.batch_layers])
            remote_paths = [_repo_join(self.subdir, fname) for _, fname in chunk]
            ops = []
            for _, fname in chunk:
                fpath = published_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing published MoE shard during HF retry: {fpath}")
                ops.append(
                    self._commit_op_cls(
                        path_in_repo=_repo_join(self.subdir, fname),
                        path_or_fileobj=str(fpath),
                    )
                )
            layer_ids = [li for li, _ in chunk]
            _commit_with_retry(
                self.api,
                repo_id=self.repo_id,
                operations=ops,
                commit_message=f"Retry MoE shards layers {layer_ids[0]:02d}-{layer_ids[-1]:02d}",
                revision=self.revision,
                max_retries=self.max_retries,
                base_backoff_s=self.base_backoff_s,
            )
            with self._lock:
                # Remove committed items ONLY after the commit succeeds!
                del self.failed_items[: len(chunk)]
                self.uploaded_files.extend(fname for _, fname in chunk)
                self.confirmed_remote_paths.update(remote_paths)

    def reconcile_expected_shards(
        self,
        published_dir: Path,
        expected_shards: Sequence[tuple[int, str]],
    ) -> list[str]:
        """Ensure EVERY expected manifest MoE shard is confirmed uploaded before manifest publication.

        Uploads any shard missing from `confirmed_remote_paths` (including items lost to fatal worker crashes
        or partial batches), failing loudly if any shard is missing locally or fails to upload.
        Returns the sorted list of confirmed remote paths for all expected shards.
        """
        self.retry_failed_from_dir(published_dir)
        missing: list[tuple[int, str]] = []
        with self._lock:
            confirmed = set(self.confirmed_remote_paths)
        for l_idx, fname in expected_shards:
            rpath = _repo_join(self.subdir, fname)
            if rpath not in confirmed:
                missing.append((int(l_idx), str(fname)))
        if missing:
            logging.info("Reconciling %d unconfirmed MoE shard(s) from %s before manifest commit", len(missing), published_dir)
            for i in range(0, len(missing), self.batch_layers):
                chunk = missing[i : i + self.batch_layers]
                remote_paths = [_repo_join(self.subdir, fname) for _, fname in chunk]
                ops = []
                for _, fname in chunk:
                    fpath = published_dir / fname
                    if not fpath.is_file():
                        raise FileNotFoundError(f"Expected manifest MoE shard missing on disk: {fpath}")
                    ops.append(
                        self._commit_op_cls(
                            path_in_repo=_repo_join(self.subdir, fname),
                            path_or_fileobj=str(fpath),
                        )
                    )
                layer_ids = [li for li, _ in chunk]
                _commit_with_retry(
                    self.api,
                    repo_id=self.repo_id,
                    operations=ops,
                    commit_message=f"Reconcile MoE shards layers {layer_ids[0]:02d}-{layer_ids[-1]:02d}",
                    revision=self.revision,
                    max_retries=self.max_retries,
                    base_backoff_s=self.base_backoff_s,
                )
                with self._lock:
                    self.uploaded_files.extend(fname for _, fname in chunk)
                    self.confirmed_remote_paths.update(remote_paths)

        with self._lock:
            final_confirmed = set(self.confirmed_remote_paths)
        expected_remote = [_repo_join(self.subdir, fname) for _, fname in expected_shards]
        still_missing = [rp for rp in expected_remote if rp not in final_confirmed]
        if still_missing:
            raise RuntimeError(f"Refusing to publish HF manifest: unconfirmed MoE shard uploads {still_missing[:8]}")
        return expected_remote


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if hasattr(signal, "SIGUSR2"):
        try:
            faulthandler.register(signal.SIGUSR2, all_threads=True)
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Quantize Sand.ai MAGI-2 / MAGI-2-preview to layer-sharded FITQ 2.0.")
    ap.add_argument("--source", type=Path, default=None, help="Source Hugging Face checkpoint directory")
    ap.add_argument("--out", type=Path, default=None, help="Output layer-sharded FITQ 2.0 directory")
    ap.add_argument("--variant", choices=("preview", "refiner", "flagship"), default=None,
                    help="Variant for zero-download --plan-only estimation")
    ap.add_argument("--preset", choices=tuple(QUANT_PRESETS.keys()), default="balanced")
    ap.add_argument("--expert-code", default=None, help="Override routed expert FITQ 2.0 code (e.g., fq2p5, fq3)")
    ap.add_argument("--code-map", type=Path, default=None,
                    help="Optional JSON mapping core linear / MoE bank keys to per-layer FITQ 2.0 codes (e.g., from solve_magi2_bpw.py)")
    ap.add_argument("--save-sensitivity", type=Path, default=None,
                    help="Save measured FITQ 2.0 2-point sensitivity stats JSON during quantization")
    ap.add_argument("--core-beam", type=int, default=None, help="Optional override for core linear Viterbi beam width")
    ap.add_argument("--expert-beam", type=int, default=None, help="Optional override for MoE expert Viterbi beam width")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--starts", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--calib-samples", type=Path, default=None,
                    help="Optional .pt/.safetensors Flow-Matching calibration latents bundle for Sequential GPTAQ")
    ap.add_argument("--gptaq-w2", choices=("full", "rtn"), default="rtn",
                    help="Collect post-SwiGLU7 H_w2/C_w2 per head ('full') or use RTN for W_down ('rtn', low RAM)")
    ap.add_argument("--gptaq-alpha", type=float, default=1.0, help="GPTAQ asymmetric correction strength in [0, 1]")
    ap.add_argument("--min-tokens-shrink", type=float, default=64.0,
                    help="Shrinkage denominator toward head-level H_head for sparse experts")
    ap.add_argument("--device", default=None, help="Primary compute device for GPU trellis encoding (e.g., cuda:0)")
    ap.add_argument("--devices", default=None,
                    help="Multi-GPU head-parallel devices (e.g., 'all' or 'cuda:0,cuda:1,cuda:2,cuda:3')")
    ap.add_argument("--calib-tokens", type=int, default=8192, help="Estimated calibration token count for RAM plan")
    ap.add_argument("--overwrite", action="store_true",
                    help="Explicitly allow replacing an existing MAGI2-FITQ output checkpoint directory")
    ap.add_argument("--keep-backup", action="store_true",
                    help="Keep displaced previous checkpoint backup directory after --overwrite publication")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without encoding weights")
    ap.add_argument("--probe-only", action="store_true",
                    help="Fast sensitivity probe only (routed top-expert/head + core linears, zero shard writes); requires --save-sensitivity")
    ap.add_argument("--resume", action="store_true",
                    help="Persist intermediate per-layer files and resume automatically if interrupted (uses <out>.resume or --resume-dir)")
    ap.add_argument("--resume-dir", type=Path, default=None,
                    help="Explicit directory for atomic per-layer intermediate checkpoints (implies --resume)")
    # Incremental HF streaming upload + unified single-file `.safetensors` export
    ap.add_argument("--hf-stream-repo", default=None,
                    help="Optional Hugging Face model repo ID to stream finished MoE shards to during quantization (reads HF_TOKEN from env)")
    ap.add_argument("--hf-stream-subdir", default="",
                    help="Optional subfolder inside --hf-stream-repo for streamed sharded checkpoint files")
    ap.add_argument("--hf-stream-revision", default="main",
                    help="Target branch/revision inside --hf-stream-repo (default: main)")
    ap.add_argument("--hf-stream-batch-layers", type=int, default=4,
                    help="Number of finished MoE shards batched per background HF Hub commit (default: 4)")
    ap.add_argument("--hf-private", action="store_true",
                    help="Create --hf-stream-repo as private if it does not yet exist")
    ap.add_argument("--also-merge-single-file", type=Path, default=None,
                    help="Optional local path to also assemble a unified single .safetensors file after verification")
    ap.add_argument("--hf-stream-single-file-path", default=None,
                    help="Optional path inside --hf-stream-repo to upload the merged unified single .safetensors file")
    args = ap.parse_args()

    if args.hf_stream_batch_layers < 1:
        ap.error("--hf-stream-batch-layers must be >= 1")
    if args.probe_only and args.save_sensitivity is None:
        ap.error("--probe-only requires --save-sensitivity")
    if args.probe_only and args.source is None:
        ap.error("--probe-only requires --source")
    if args.hf_stream_single_file_path and not args.also_merge_single_file:
        ap.error("--hf-stream-single-file-path requires --also-merge-single-file")
    if args.hf_stream_single_file_path and not args.hf_stream_repo:
        ap.error("--hf-stream-single-file-path requires --hf-stream-repo")

    if args.source is None:
        variant = args.variant or "preview"
        cfg = (
            magi2_preview_config()
            if variant == "preview"
            else magi2_refiner_config()
            if variant == "refiner"
            else magi2_flagship_config()
        )
        plan = estimate_quantized_plan(
            cfg,
            args.preset,
            expert_code_override=args.expert_code,
            calib_tokens=args.calib_tokens,
            rot_in_max=args.rot_in_max,
        )
        print(json.dumps({"plan_only": True, "plan": plan}, indent=2))
        return

    if not args.dry_run and not args.probe_only and args.out is None:
        ap.error("--out is required unless --dry-run or --probe-only is set")

    out_dir = args.out or (args.source.parent / f"{args.source.name}-fitq2")
    resolved_resume_dir: Optional[Path] = None
    if args.resume_dir is not None:
        resolved_resume_dir = args.resume_dir
    elif args.resume:
        if args.probe_only and args.save_sensitivity is not None:
            resolved_resume_dir = Path(str(args.save_sensitivity) + ".resume")
        else:
            resolved_resume_dir = Path(str(out_dir) + ".resume")

    # Validate code_map AND remote path collisions BEFORE creating any background uploader thread!
    loaded_code_map = load_code_map_json(args.code_map) if args.code_map is not None else None
    repo_sf_path: Optional[str] = None
    if args.hf_stream_single_file_path:
        repo_sf_path = _validate_remote_single_file_path(args.hf_stream_subdir, args.hf_stream_single_file_path)

    hf_api: Any = None
    uploader: Optional[_IncrementalHFShardUploader] = None
    remote_staging_subdir: Optional[str] = None
    if args.hf_stream_repo and not args.dry_run and not args.probe_only:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            raise RuntimeError(
                "HF_TOKEN environment variable is required when --hf-stream-repo is set"
            )
        from huggingface_hub import CommitOperationAdd, HfApi

        hf_api = HfApi(token=token)
        hf_api.create_repo(
            repo_id=args.hf_stream_repo,
            repo_type="model",
            private=bool(args.hf_private),
            exist_ok=True,
        )
        # If target subdir already hosts a live remote manifest, stream MoE shards into a unique
        # run-scoped staging subdir so a failed/interrupted run NEVER mixes generations on the live checkpoint!
        if _remote_manifest_exists(hf_api, args.hf_stream_repo, args.hf_stream_subdir, args.hf_stream_revision):
            remote_staging_subdir = _repo_join(args.hf_stream_subdir, f".staging-{uuid.uuid4().hex[:12]}")
            logging.info(
                "Existing remote manifest detected under %s; streaming shards into isolated generation folder %s",
                args.hf_stream_subdir or "/",
                remote_staging_subdir,
            )
        stream_target_subdir = remote_staging_subdir if remote_staging_subdir is not None else args.hf_stream_subdir
        uploader = _IncrementalHFShardUploader(
            hf_api,
            args.hf_stream_repo,
            subdir=stream_target_subdir,
            revision=args.hf_stream_revision,
            batch_layers=int(args.hf_stream_batch_layers),
            commit_op_cls=CommitOperationAdd,
        )

    try:
        result = quantize_magi2_checkpoint(
            args.source,
            out_dir,
            preset_name=args.preset,
            expert_code=args.expert_code,
            code_map=loaded_code_map,
            save_sensitivity_path=args.save_sensitivity,
            core_beam=args.core_beam,
            expert_beam=args.expert_beam,
            rot_in_max=args.rot_in_max,
            starts=args.starts,
            compute_device=args.device,
            compute_devices=args.devices,
            calib_samples_path=args.calib_samples,
            gptaq_w2=args.gptaq_w2,
            gptaq_alpha=args.gptaq_alpha,
            min_tokens_shrink=args.min_tokens_shrink,
            calib_tokens=args.calib_tokens,
            overwrite=args.overwrite,
            keep_backup=args.keep_backup,
            dry_run=args.dry_run,
            probe_only=args.probe_only,
            resume_dir=resolved_resume_dir,
            on_moe_shard_written=(
                None
                if uploader is None
                else (lambda l_idx, sp, meta: uploader.enqueue_shard(l_idx, sp, str(meta["file"])))
            ),
            on_before_publish=(None if uploader is None else (lambda _st_dir: uploader.flush_and_join())),
            on_abort=(None if uploader is None else uploader.abort_and_join),
        )
    except BaseException:
        if uploader is not None:
            uploader.abort_and_join()
        raise

    if not args.dry_run and not args.probe_only:
        # Step 1 (decoupled from remote HF errors): ALWAYS complete local unified single-file merge first
        # with pinned SHA-256 verification so local artifacts are safely persisted even if HF fails!
        if args.also_merge_single_file is not None:
            merge_info = merge_sharded_to_single_safetensors(
                out_dir,
                args.also_merge_single_file,
                overwrite=args.overwrite,
                verify_hashes=True,
                write_sha256_sidecar=True,
            )
            result["unified_single_file"] = merge_info

        # Step 2: Reconcile EVERY expected manifest MoE shard and atomically publish core + manifest LAST!
        if uploader is not None and hf_api is not None:
            from huggingface_hub import CommitOperationAdd

            uploader.flush_and_join()
            manifest_path = out_dir / MANIFEST_NAME
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Published checkpoint missing required {MANIFEST_NAME}: {manifest_path}")
            manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_shards = [
                (int(e["layer_idx"]), str(e["file"]))
                for e in sorted(manifest_doc.get("moe_shards", []), key=lambda s: int(s["layer_idx"]))
            ]
            uploader.reconcile_expected_shards(out_dir, expected_shards)

            # Verify ALL required core files exist locally (NEVER silently skip missing core files!).
            final_ops: list[Any] = []
            if remote_staging_subdir is not None:
                from huggingface_hub import CommitOperationCopy, CommitOperationDelete

                for _, fname in expected_shards:
                    staged_path = _repo_join(remote_staging_subdir, fname)
                    final_path = _repo_join(args.hf_stream_subdir, fname)
                    final_ops.append(CommitOperationCopy(src_path_in_repo=staged_path, path_in_repo=final_path))
                    final_ops.append(CommitOperationDelete(path_in_repo=staged_path))

            for fname in (CORE_SHARD_NAME, "config.json", MANIFEST_NAME):
                fpath = out_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Published checkpoint missing required artifact for HF upload: {fpath}")
                final_ops.append(
                    CommitOperationAdd(
                        path_in_repo=_repo_join(args.hf_stream_subdir, fname),
                        path_or_fileobj=str(fpath),
                    )
                )

            parent_sha = _get_remote_head_sha(hf_api, args.hf_stream_repo, args.hf_stream_revision)
            _commit_with_retry(
                hf_api,
                repo_id=args.hf_stream_repo,
                operations=final_ops,
                commit_message=f"Publish verified MAGI-2 FITQ 2.0 core + manifest ({len(expected_shards)} MoE shards verified)",
                revision=args.hf_stream_revision,
                parent_commit=parent_sha,
            )
            result["hf_stream"] = {
                "repo_id": args.hf_stream_repo,
                "revision": args.hf_stream_revision,
                "subdir": args.hf_stream_subdir,
                "isolated_staging_used": remote_staging_subdir is not None,
                "streamed_moe_shards": len(expected_shards),
                "core_files_uploaded": [CORE_SHARD_NAME, "config.json", MANIFEST_NAME],
            }

            if repo_sf_path is not None and args.also_merge_single_file is not None:
                _upload_file_with_retry(
                    hf_api,
                    repo_id=args.hf_stream_repo,
                    local_path=args.also_merge_single_file,
                    path_in_repo=repo_sf_path,
                    commit_message=f"Upload verified unified single-file checkpoint ({args.also_merge_single_file.name})",
                    revision=args.hf_stream_revision,
                )
                result["unified_single_file"]["hf_repo_path"] = repo_sf_path

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
