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


def _sanitize_multigpu_env_before_torch_import(argv: Sequence[str]) -> None:
    """Guard against PyTorch 2.6 multi-GPU expandable_segments IMA and CPU thread oversubscription before importing torch."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "4"

    devices_arg: Optional[str] = None
    device_arg: Optional[str] = None
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            break
        if tok == "--devices" and i + 1 < n:
            devices_arg = argv[i + 1].strip()
            i += 2
            continue
        if tok.startswith("--devices="):
            devices_arg = tok.split("=", 1)[1].strip()
            i += 1
            continue
        if tok == "--device" and i + 1 < n:
            device_arg = argv[i + 1].strip()
            i += 2
            continue
        if tok.startswith("--device="):
            device_arg = tok.split("=", 1)[1].strip()
            i += 1
            continue
        i += 1

    def _is_multigpu_spec(val: Optional[str]) -> bool:
        return val is not None and (val.lower() == "all" or "," in val)

    triggered_flag: Optional[str] = None
    triggered_val: Optional[str] = None
    if _is_multigpu_spec(devices_arg):
        triggered_flag, triggered_val = "--devices", devices_arg
    elif _is_multigpu_spec(device_arg):
        triggered_flag, triggered_val = "--device", device_arg

    if triggered_flag is None:
        return
    for alloc_var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        raw = os.environ.get(alloc_var)
        if not raw or "expandable_segments" not in raw.lower():
            continue
        kept = [
            part.strip()
            for part in raw.split(",")
            if part.strip() and not part.strip().lower().startswith("expandable_segments")
        ]
        if kept:
            os.environ[alloc_var] = ",".join(kept)
        else:
            os.environ.pop(alloc_var, None)
        print(
            f"[GUARD] Stripped expandable_segments from {alloc_var} for multi-GPU safety ({triggered_flag} {triggered_val})",
            file=sys.stderr,
            flush=True,
        )


_sanitize_multigpu_env_before_torch_import(sys.argv[1:])

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import magi2_flagship_config, magi2_preview_config, magi2_refiner_config
from magi2_fitq.loader.format import (
    CORE_SHARD_NAME,
    MANIFEST_NAME,
    merge_sharded_to_single_safetensors,
    sha256_file,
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


def _is_hf_not_found_error(exc: BaseException) -> bool:
    """Return True strictly for genuine remote 404/not-found errors (HTTP status checked FIRST)."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status is not None:
        return int(status) == 404
    name = type(exc).__name__
    return name in ("EntryNotFoundError", "RemoteEntryNotFoundError", "RevisionNotFoundError", "RepositoryNotFoundError")


def _remote_manifest_exists(api: Any, repo_id: str, subdir: str, revision: str) -> bool:
    """Check whether a remote manifest exists, failing closed on missing APIs or non-404 errors."""
    manifest_remote = _repo_join(subdir, MANIFEST_NAME)
    if hasattr(api, "file_exists"):
        try:
            return bool(api.file_exists(repo_id=repo_id, filename=manifest_remote, repo_type="model", revision=revision))
        except Exception as exc:
            if _is_hf_not_found_error(exc):
                return False
            raise RuntimeError(
                f"Failed to check remote manifest {manifest_remote!r} in {repo_id!r} ({type(exc).__name__}: {_sanitize_error_message(exc)})"
            ) from exc
    if hasattr(api, "get_paths_info"):
        try:
            infos = api.get_paths_info(repo_id=repo_id, paths=[manifest_remote], repo_type="model", revision=revision)
            return bool(infos)
        except Exception as exc:
            if _is_hf_not_found_error(exc):
                return False
            raise RuntimeError(
                f"Failed to query remote manifest {manifest_remote!r} in {repo_id!r} ({type(exc).__name__}: {_sanitize_error_message(exc)})"
            ) from exc
    raise RuntimeError(
        f"HF API client lacks both `file_exists` and `get_paths_info`; cannot fail-closed verify remote manifest {manifest_remote!r}"
    )


def _extract_remote_file_digest_and_size(info: Any) -> tuple[Optional[str], Optional[int]]:
    """Extract `(sha256_lower, size_bytes)` from a Hugging Face `RepoFile` / `paths_info` entry."""
    is_dict = isinstance(info, dict)
    lfs = info.get("lfs") if is_dict else getattr(info, "lfs", None)
    sha: Any = None
    size: Any = None
    if lfs is not None:
        if isinstance(lfs, dict):
            sha = lfs.get("sha256")
            size = lfs.get("size")
        else:
            sha = getattr(lfs, "sha256", None)
            size = getattr(lfs, "size", None)
    if sha is None:
        sha = info.get("sha256") if is_dict else getattr(info, "sha256", None)
    if size is None:
        size = info.get("size") if is_dict else getattr(info, "size", None)
    sha_norm = str(sha).strip().lower() if isinstance(sha, str) and sha.strip() else None
    size_norm = int(size) if size is not None else None
    return sha_norm, size_norm


def _fetch_remote_file_digests(
    api: Any,
    repo_id: str,
    remote_paths: Sequence[str],
    revision: str,
) -> dict[str, tuple[Optional[str], Optional[int]]]:
    """Query HF `get_paths_info` for exact remote `(sha256, size)` metadata; fails closed on missing API or non-404 errors."""
    if not remote_paths:
        return {}
    if not hasattr(api, "get_paths_info"):
        raise RuntimeError(
            f"HF API client lacks `get_paths_info`; refusing to skip remote digest verification for {repo_id!r}"
        )
    out: dict[str, tuple[Optional[str], Optional[int]]] = {}
    unique_paths = list(dict.fromkeys(str(p) for p in remote_paths))
    for idx in range(0, len(unique_paths), 50):
        chunk = unique_paths[idx : idx + 50]
        try:
            infos = api.get_paths_info(
                repo_id=repo_id,
                paths=chunk,
                repo_type="model",
                revision=revision,
            )
        except Exception as exc:
            if _is_hf_not_found_error(exc):
                continue
            raise RuntimeError(
                f"Failed to verify remote shard digests in {repo_id!r} ({type(exc).__name__}: {_sanitize_error_message(exc)})"
            ) from exc
        for info in infos or []:
            rpath = info.get("path") if isinstance(info, dict) else getattr(info, "path", None)
            if rpath:
                out[str(rpath)] = _extract_remote_file_digest_and_size(info)
    return out


_HF_GEN_OWNER_TAG = "magi2_fitq_hf_stream_gen"


def _hf_generation_state_path(resume_dir: Path) -> Path:
    """Store HF stream generation metadata INSIDE the validated owned resume directory (never external sidecars)."""
    return resume_dir / ".hf_stream_gen.json"


def _load_or_create_stream_generation(
    resume_dir: Optional[Path],
    *,
    repo_id: str,
    revision: str,
    subdir: str,
    source_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    aux_outputs: Sequence[Optional[Path]] = (),
) -> tuple[str, str, bool, Optional[Path]]:
    """Create or resume a generation-scoped HF staging prefix strictly inside a claimed, owned `resume_dir`."""
    from magi2_fitq.quantizer.quantize_magi2 import _claim_owned_resume_dir, _fsync_dir

    gen_file: Optional[Path] = None
    if resume_dir is not None:
        if source_dir is not None:
            claimed = _claim_owned_resume_dir(
                source_dir,
                out_dir,
                resume_dir,
                kind="quantize",
                aux_outputs=aux_outputs,
            )
        else:
            from magi2_fitq.quantizer.quantize_magi2 import _verify_resume_owner_marker

            if resume_dir.is_symlink():
                raise ValueError(f"Refusing symlink resume_dir for HF generation metadata: {resume_dir}")
            if not _verify_resume_owner_marker(resume_dir, kind="quantize"):
                raise ValueError(
                    f"Refusing to write HF stream generation metadata in unowned directory {resume_dir}; "
                    f"claim resume_dir first or pass source_dir."
                )
            claimed = resume_dir
        gen_file = _hf_generation_state_path(claimed)
        if gen_file.is_symlink():
            raise ValueError(f"Refusing symlink HF stream generation file: {gen_file}")
        if gen_file.exists() and not gen_file.is_file():
            raise ValueError(f"HF stream generation path exists and is not a regular file: {gen_file}")
        if gen_file.is_file():
            from magi2_fitq.quantizer.quantize_magi2 import _read_json_nofollow

            try:
                doc = _read_json_nofollow(gen_file)
            except Exception as exc:
                raise ValueError(
                    f"Refusing to overwrite non-JSON/corrupt existing file at {gen_file}: {exc}"
                ) from exc
            if not (isinstance(doc, dict) and doc.get("owner") == _HF_GEN_OWNER_TAG and doc.get("version") == 1):
                raise ValueError(
                    f"Refusing to overwrite unowned existing file at {gen_file} (missing owner={_HF_GEN_OWNER_TAG!r})"
                )
            if (
                (claimed / "resume_state.json").is_file()
                and doc.get("repo_id") == repo_id
                and doc.get("revision") == revision
                and doc.get("subdir") == subdir
                and isinstance(doc.get("generation_id"), str)
                and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", doc["generation_id"])
                and isinstance(doc.get("staging_subdir"), str)
                and doc["staging_subdir"] == _repo_join(subdir, f".staging-{doc['generation_id']}")
            ):
                return str(doc["generation_id"]), str(doc["staging_subdir"]), True, gen_file

    generation_id = uuid.uuid4().hex[:12]
    staging_subdir = _repo_join(subdir, f".staging-{generation_id}")
    if gen_file is not None:
        from magi2_fitq.loader.format import _create_exclusive_temp_file, _fsync_fd_strict

        raw = json.dumps(
            {
                "owner": _HF_GEN_OWNER_TAG,
                "version": 1,
                "generation_id": generation_id,
                "repo_id": repo_id,
                "revision": revision,
                "subdir": subdir,
                "staging_subdir": staging_subdir,
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        gen_file.parent.mkdir(parents=True, exist_ok=True)
        fd_tmp, tmp = _create_exclusive_temp_file(gen_file)
        fd_owned = True
        try:
            with os.fdopen(fd_tmp, "wb") as fh:
                fd_owned = False
                fh.write(raw)
                fh.flush()
                _fsync_fd_strict(fh.fileno())
            if gen_file.is_symlink():
                raise ValueError(f"Refusing to replace symlink HF generation file: {gen_file}")
            os.replace(tmp, gen_file)
            _fsync_dir(gen_file.parent)
        except BaseException:
            if fd_owned:
                try:
                    os.close(fd_tmp)
                except OSError:
                    pass
            tmp.unlink(missing_ok=True)
            raise
    return generation_id, staging_subdir, False, gen_file


def _is_sharded_hf_already_committed_in_resume(
    resume_dir: Optional[Path],
    out_dir: Path,
    *,
    stream_gen_id: str,
    repo_id: str,
    subdir: str,
) -> bool:
    """Return True iff `resume_dir` proves local publish + sharded HF commit already succeeded for `stream_gen_id`."""
    if resume_dir is None or not resume_dir.is_dir() or resume_dir.is_symlink():
        return False
    from magi2_fitq.quantizer.quantize_magi2 import _POST_PUBLISH_JOURNAL_NAME, _read_json_nofollow

    rs_path = resume_dir / "resume_state.json"
    j_path = resume_dir / _POST_PUBLISH_JOURNAL_NAME
    man_path = out_dir / MANIFEST_NAME
    if not (rs_path.exists() and j_path.exists() and man_path.is_file() and not man_path.is_symlink()):
        return False
    try:
        rs_doc = _read_json_nofollow(rs_path)
        j_doc = _read_json_nofollow(j_path)
    except Exception:
        return False
    if not (isinstance(rs_doc, dict) and isinstance(j_doc, dict)):
        return False
    if rs_doc.get("phase") not in ("published_local", "publishing_local"):
        return False
    exp_man_sha = rs_doc.get("published_manifest_sha256")
    if not isinstance(exp_man_sha, str) or not exp_man_sha:
        return False
    if sha256_file(man_path) != exp_man_sha:
        return False
    return (
        j_doc.get("manifest_sha256") == exp_man_sha
        and j_doc.get("published_dir") == str(out_dir.resolve())
        and j_doc.get("sharded_hf_committed_gen") == stream_gen_id
        and j_doc.get("sharded_hf_repo") == repo_id
        and j_doc.get("sharded_hf_subdir") == subdir
    )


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
) -> Any:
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
            return api.create_commit(**kwargs)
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
        allow_remote_reuse: bool = False,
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
        self.allow_remote_reuse = bool(allow_remote_reuse)

        self._q: queue.Queue[Optional[tuple[int, Path, str, Optional[str], Optional[int]]]] = queue.Queue()
        self._abort = threading.Event()
        self._done_event = threading.Event()
        self._lock = threading.Lock()
        self._sentinel_sent = False
        self.uploaded_files: list[str] = []
        # NEVER pre-seed confirmed_remote_paths from unverified filenames!
        # Entries are recorded ONLY after verified upload or exact SHA-256 + byte-size verification.
        self.confirmed_remote_paths: set[str] = set()
        self.confirmed_remote_digests: dict[str, tuple[str, int]] = {}
        self.failed_items: list[tuple[int, str]] = []
        self.errors: list[str] = []
        self.fatal_error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="magi2-hf-shard-stream", daemon=True
        )
        self._thread.start()

    def _local_digest_and_size(
        self,
        local_path: Path,
        expected_sha256: Optional[str] = None,
        expected_bytes: Optional[int] = None,
    ) -> tuple[Optional[str], Optional[int]]:
        sha = expected_sha256.strip().lower() if isinstance(expected_sha256, str) and expected_sha256.strip() else None
        sz = int(expected_bytes) if expected_bytes is not None else None
        if (sha is None or sz is None) and local_path.is_file():
            if sz is None:
                sz = int(local_path.stat().st_size)
            if sha is None:
                sha = sha256_file(local_path).lower()
        return sha, sz

    def enqueue_shard(
        self,
        layer_idx: int,
        shard_path: Path,
        filename: str,
        *,
        expected_sha256: Optional[str] = None,
        expected_bytes: Optional[int] = None,
    ) -> None:
        if self._abort.is_set():
            return
        local_path = Path(shard_path)
        remote_path = _repo_join(self.subdir, filename)
        sha, sz = self._local_digest_and_size(local_path, expected_sha256, expected_bytes)

        if sha is not None and sz is not None:
            with self._lock:
                if self.confirmed_remote_digests.get(remote_path) == (sha, sz):
                    logging.info("HF stream: skipping already-verified shard %s (sha256=%s)", remote_path, sha[:12])
                    return
            if self.allow_remote_reuse and hasattr(self.api, "get_paths_info"):
                rem_map = _fetch_remote_file_digests(self.api, self.repo_id, [remote_path], self.revision)
                rem_info = rem_map.get(remote_path)
                if rem_info is not None:
                    rem_sha, rem_sz = rem_info
                    if rem_sha is not None and rem_sha == sha and rem_sz == sz:
                        with self._lock:
                            self.confirmed_remote_paths.add(remote_path)
                            self.confirmed_remote_digests[remote_path] = (sha, sz)
                        logging.info(
                            "HF stream resume: reused digest-verified remote shard %s (sha256=%s, bytes=%d)",
                            remote_path,
                            sha[:12],
                            sz,
                        )
                        return
                    logging.warning(
                        "HF stream resume: remote shard %s digest/size mismatch (remote=%s/%s vs expected=%s/%d); re-uploading",
                        remote_path,
                        rem_sha[:12] if rem_sha else None,
                        rem_sz,
                        sha[:12],
                        sz,
                    )
        self._q.put((int(layer_idx), local_path, str(filename), sha, sz))

    def _commit_batch(self, batch: list[tuple[int, Path, str, Optional[str], Optional[int]]]) -> None:
        if not batch or self._abort.is_set():
            return
        layer_ids = [li for li, _, _, _, _ in batch]
        remote_paths = [_repo_join(self.subdir, fname) for _, _, fname, _, _ in batch]
        msg = f"Stream MoE shards layers {layer_ids[0]:02d}-{layer_ids[-1]:02d} ({len(batch)} files)"
        try:
            # Construct CommitOperationAdd INSIDE try/except so local file read/hash failures never kill worker!
            ops = [
                self._commit_op_cls(
                    path_in_repo=rpath,
                    path_or_fileobj=str(local_path),
                )
                for (_, local_path, _, _, _), rpath in zip(batch, remote_paths)
            ]
            resolved_digests: list[tuple[str, Optional[str], Optional[int]]] = []
            for (_, local_path, _, sha, sz), rpath in zip(batch, remote_paths):
                r_sha, r_sz = self._local_digest_and_size(local_path, sha, sz)
                resolved_digests.append((rpath, r_sha, r_sz))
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
                self.uploaded_files.extend(fname for _, _, fname, _, _ in batch)
                self.confirmed_remote_paths.update(remote_paths)
                for rpath, r_sha, r_sz in resolved_digests:
                    if r_sha is not None and r_sz is not None:
                        self.confirmed_remote_digests[rpath] = (r_sha, r_sz)
            logging.info("Streamed %d MoE shard(s) to %s: %s", len(batch), self.repo_id, [f for _, _, f, _, _ in batch])
        except Exception as exc:
            san = _sanitize_error_message(exc)
            logging.error(
                "Background HF shard batch upload failed for layers %s (%s: %s); will retry after local publish",
                layer_ids,
                type(exc).__name__,
                san,
            )
            with self._lock:
                self.failed_items.extend((li, fname) for li, _, fname, _, _ in batch)
                self.errors.append(f"layers {layer_ids}: {type(exc).__name__}: {san}")

    def _worker_loop(self) -> None:
        pending: list[tuple[int, Path, str, Optional[str], Optional[int]]] = []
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
                for li, _, fname, _, _ in pending:
                    self.failed_items.append((li, fname))
            pending.clear()
        finally:
            self._done_event.set()

    def _send_sentinel_once(self) -> None:
        with self._lock:
            if not self._sentinel_sent:
                self._q.put(None)
                self._sentinel_sent = True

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
            resolved_digests: list[tuple[str, str, int]] = []
            for (_, fname), rpath in zip(chunk, remote_paths):
                fpath = published_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing published MoE shard during HF retry: {fpath}")
                ops.append(
                    self._commit_op_cls(
                        path_in_repo=rpath,
                        path_or_fileobj=str(fpath),
                    )
                )
                resolved_digests.append((rpath, sha256_file(fpath).lower(), int(fpath.stat().st_size)))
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
                for rpath, r_sha, r_sz in resolved_digests:
                    self.confirmed_remote_digests[rpath] = (r_sha, r_sz)

    def reconcile_expected_shards(
        self,
        published_dir: Path,
        expected_shards: Sequence[tuple[int, str]],
        *,
        expected_digests: Optional[dict[str, tuple[str, int]]] = None,
        verify_remote_before_commit: bool = False,
        verify_revision: Optional[str] = None,
    ) -> list[str]:
        """Ensure EVERY expected manifest MoE shard is confirmed uploaded with matching digest before manifest commit.

        Uploads any shard missing or digest-mismatched in `confirmed_remote_digests`, and when
        `verify_remote_before_commit=True` (and `api.get_paths_info` is available), verifies EVERY expected
        remote shard's SHA-256 and byte size directly against the manifest before returning.
        """
        self.retry_failed_from_dir(published_dir)

        expected_meta: dict[str, tuple[int, str, str, int]] = {}
        for l_idx, fname in expected_shards:
            fpath = published_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Expected manifest MoE shard missing on disk: {fpath}")
            local_sz = int(fpath.stat().st_size)
            local_sha = sha256_file(fpath).lower()
            if expected_digests is not None and fname in expected_digests:
                exp_sha, exp_sz = expected_digests[fname]
                exp_sha = str(exp_sha).strip().lower()
                exp_sz = int(exp_sz)
                if local_sha != exp_sha or local_sz != exp_sz:
                    raise ValueError(
                        f"Local MoE shard {fpath} digest/size mismatch vs manifest "
                        f"({local_sha[:12]}/{local_sz} != {exp_sha[:12]}/{exp_sz})"
                    )
            else:
                exp_sha, exp_sz = local_sha, local_sz
            rpath = _repo_join(self.subdir, fname)
            expected_meta[rpath] = (int(l_idx), str(fname), exp_sha, exp_sz)

        # If remote metadata API is available, check any unconfirmed shards (or catch stale remote blobs)
        missing: list[tuple[int, str, str, str, int]] = []
        with self._lock:
            confirmed_digests = dict(self.confirmed_remote_digests)
        for rpath, (l_idx, fname, exp_sha, exp_sz) in expected_meta.items():
            if confirmed_digests.get(rpath) != (exp_sha, exp_sz):
                missing.append((l_idx, fname, rpath, exp_sha, exp_sz))

        if missing:
            logging.info("Reconciling %d unconfirmed MoE shard(s) from %s before manifest commit", len(missing), published_dir)
            for i in range(0, len(missing), self.batch_layers):
                chunk = missing[i : i + self.batch_layers]
                ops = []
                for _, fname, rpath, _, _ in chunk:
                    fpath = published_dir / fname
                    if not fpath.is_file():
                        raise FileNotFoundError(f"Expected manifest MoE shard missing on disk: {fpath}")
                    ops.append(
                        self._commit_op_cls(
                            path_in_repo=rpath,
                            path_or_fileobj=str(fpath),
                        )
                    )
                layer_ids = [li for li, _, _, _, _ in chunk]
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
                    self.uploaded_files.extend(fname for _, fname, _, _, _ in chunk)
                    for _, _, rpath, exp_sha, exp_sz in chunk:
                        self.confirmed_remote_paths.add(rpath)
                        self.confirmed_remote_digests[rpath] = (exp_sha, exp_sz)

        with self._lock:
            final_confirmed = dict(self.confirmed_remote_digests)
        expected_remote = [_repo_join(self.subdir, fname) for _, fname in expected_shards]
        still_missing = [
            rp
            for rp in expected_remote
            if final_confirmed.get(rp) != (expected_meta[rp][2], expected_meta[rp][3])
        ]
        if still_missing:
            raise RuntimeError(
                f"Refusing to publish HF manifest: unconfirmed or digest-mismatched MoE shard uploads {still_missing[:8]}"
            )

        if verify_remote_before_commit and expected_remote:
            verify_rev = verify_revision if verify_revision is not None else self.revision
            self.verify_remote_shards(
                published_dir,
                expected_shards,
                expected_digests=expected_digests,
                revision=verify_rev,
            )
        return expected_remote

    def verify_remote_shards(
        self,
        published_dir: Path,
        expected_shards: Sequence[tuple[int, str]],
        *,
        expected_digests: Optional[dict[str, tuple[str, int]]] = None,
        revision: Optional[str] = None,
    ) -> list[str]:
        """Verify EVERY expected MoE shard's exact `(sha256, bytes)` remotely at immutable `revision`."""
        verify_rev = revision if revision is not None else self.revision
        expected_meta: dict[str, tuple[str, int]] = {}
        expected_remote: list[str] = []
        for _, fname in expected_shards:
            if expected_digests is not None and fname in expected_digests:
                exp_sha, exp_sz = expected_digests[fname]
                exp_sha = str(exp_sha).strip().lower()
                exp_sz = int(exp_sz)
            else:
                fpath = published_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Expected manifest MoE shard missing on disk: {fpath}")
                exp_sha = sha256_file(fpath).lower()
                exp_sz = int(fpath.stat().st_size)
            rp = _repo_join(self.subdir, fname)
            expected_remote.append(rp)
            expected_meta[rp] = (exp_sha, exp_sz)

        if not expected_remote:
            return []
        remote_info = _fetch_remote_file_digests(self.api, self.repo_id, expected_remote, verify_rev)
        mismatches: list[str] = []
        for rp in expected_remote:
            exp_sha, exp_sz = expected_meta[rp]
            got = remote_info.get(rp)
            if got is None:
                mismatches.append(f"{rp}: missing remotely at revision {verify_rev}")
                continue
            rem_sha, rem_sz = got
            if rem_sha is None or rem_sha != exp_sha or rem_sz != exp_sz:
                mismatches.append(
                    f"{rp}: remote={rem_sha[:12] if rem_sha else None}/{rem_sz} != expected={exp_sha[:12]}/{exp_sz}"
                )
        if mismatches:
            raise RuntimeError(
                f"Refusing to publish HF manifest: remote shard digest verification failed: {mismatches[:8]}"
            )
        return expected_remote


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if hasattr(signal, "SIGUSR2"):
        try:
            faulthandler.register(signal.SIGUSR2, all_threads=True)
        except Exception:
            pass
    ap = argparse.ArgumentParser(
        description="Quantize Sand.ai MAGI-2 / MAGI-2-preview to layer-sharded FITQ 2.0.",
        allow_abbrev=False,
    )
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

    # Validate code_map, remote path collisions, and ALL local publication path collisions BEFORE creating
    # any locks or background uploader threads!
    loaded_code_map = load_code_map_json(args.code_map) if args.code_map is not None else None
    repo_sf_path: Optional[str] = None
    if args.hf_stream_single_file_path:
        repo_sf_path = _validate_remote_single_file_path(args.hf_stream_subdir, args.hf_stream_single_file_path)

    from magi2_fitq.loader.format import (
        _atomic_write_text_exclusive,
        acquire_checkpoint_lock,
        release_checkpoint_lock,
        sha256_fd,
        sha256_file,
    )
    from magi2_fitq.quantizer.quantize_magi2 import (
        _POST_PUBLISH_JOURNAL_NAME,
        _acquire_resume_dir_lock,
        _atomic_write_json,
        _read_json_nofollow,
        _release_resume_dir_lock,
        _validate_all_publication_paths,
    )

    extra_output_files: list[Path] = []
    if args.also_merge_single_file is not None:
        extra_output_files.append(args.also_merge_single_file)
        extra_output_files.append(Path(f"{args.also_merge_single_file}.sha256"))

    if not args.dry_run:
        _validate_all_publication_paths(
            src=args.source,
            dst=out_dir,
            resume_dir=resolved_resume_dir,
            save_sensitivity_path=args.save_sensitivity,
            extra_output_files=extra_output_files,
            probe_only=args.probe_only,
        )

    hf_api: Any = None
    uploader: Optional[_IncrementalHFShardUploader] = None
    sharded_hf_precommitted = False
    remote_staging_subdir: Optional[str] = None
    stream_gen_id: Optional[str] = None
    stream_gen_file: Optional[Path] = None
    cli_resume_lock_fd: Optional[int] = None
    post_publish_extras: dict[str, Any] = {}

    if resolved_resume_dir is not None and not args.dry_run:
        cli_resume_lock_fd = _acquire_resume_dir_lock(resolved_resume_dir)

    try:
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
            # Fail closed on remote manifest lookup errors and ALWAYS stream into a generation-specific staging folder
            # so interrupted/stale shards from prior runs can NEVER mix with the new publication!
            existing_manifest = _remote_manifest_exists(
                hf_api, args.hf_stream_repo, args.hf_stream_subdir, args.hf_stream_revision
            )
            stream_gen_id, remote_staging_subdir, reused_gen, stream_gen_file = _load_or_create_stream_generation(
                resolved_resume_dir,
                repo_id=args.hf_stream_repo,
                revision=args.hf_stream_revision,
                subdir=args.hf_stream_subdir,
                source_dir=args.source,
                out_dir=out_dir,
                aux_outputs=tuple(
                    p
                    for p in (
                        args.save_sensitivity,
                        *extra_output_files,
                    )
                    if p is not None
                ),
            )
            sharded_hf_precommitted = reused_gen and _is_sharded_hf_already_committed_in_resume(
                resolved_resume_dir,
                out_dir,
                stream_gen_id=stream_gen_id,
                repo_id=args.hf_stream_repo,
                subdir=args.hf_stream_subdir,
            )
            if sharded_hf_precommitted:
                logging.info(
                    "Resuming post-sharded-HF publication for gen=%s (sharded commit already recorded; skipping shard re-staging)",
                    stream_gen_id,
                )
            else:
                logging.info(
                    "Streaming MoE shards into generation-scoped folder %s (gen=%s, resumed=%s, existing_manifest=%s)",
                    remote_staging_subdir,
                    stream_gen_id,
                    reused_gen,
                    existing_manifest,
                )
                uploader = _IncrementalHFShardUploader(
                    hf_api,
                    args.hf_stream_repo,
                    subdir=remote_staging_subdir,
                    revision=args.hf_stream_revision,
                    batch_layers=int(args.hf_stream_batch_layers),
                    commit_op_cls=CommitOperationAdd,
                    allow_remote_reuse=reused_gen,
                )

        def _post_publish_under_lock(published_dir: Path) -> None:
            """Run idempotent unified merge + pinned HF sharded & unified commits WHILE locks remain held!"""
            manifest_path = published_dir / MANIFEST_NAME
            if not manifest_path.is_file() or manifest_path.is_symlink():
                raise FileNotFoundError(f"Published checkpoint missing required {MANIFEST_NAME}: {manifest_path}")
            manifest_sha256 = sha256_file(manifest_path)

            journal_path = (
                resolved_resume_dir / _POST_PUBLISH_JOURNAL_NAME
                if resolved_resume_dir is not None and resolved_resume_dir.is_dir() and not resolved_resume_dir.is_symlink()
                else None
            )
            journal: dict[str, Any] = {}
            if journal_path is not None and journal_path.exists():
                raw_j = _read_json_nofollow(journal_path)
                if (
                    isinstance(raw_j, dict)
                    and raw_j.get("manifest_sha256") == manifest_sha256
                    and raw_j.get("published_dir") == str(published_dir.resolve())
                ):
                    journal = dict(raw_j)

            def _save_journal() -> None:
                if journal_path is not None:
                    journal["manifest_sha256"] = manifest_sha256
                    journal["published_dir"] = str(published_dir.resolve())
                    _atomic_write_json(journal, journal_path)

            unified_lock_fd: Optional[int] = None
            unified_merge_info: Optional[dict[str, Any]] = None
            try:
                if args.also_merge_single_file is not None:
                    u_path = args.also_merge_single_file
                    u_path.parent.mkdir(parents=True, exist_ok=True)
                    u_res = u_path.parent.resolve() / u_path.name
                    unified_lock_fd = acquire_checkpoint_lock(u_res, exclusive=True)
                    sidecar_path = Path(f"{u_path}.sha256")

                    # Idempotent recovery: if a prior run already merged this exact manifest into `u_path`
                    # and failed later (e.g. during HF upload), verify the pinned file and reuse it cleanly!
                    rec_u_sha = journal.get("unified_sha256")
                    rec_u_target = journal.get("unified_target")
                    reused_unified = False
                    if (
                        isinstance(rec_u_sha, str)
                        and rec_u_sha
                        and rec_u_target == str(u_res)
                        and u_path.is_file()
                        and not u_path.is_symlink()
                    ):
                        nofollow = getattr(os, "O_NOFOLLOW", 0)
                        ufd = os.open(str(u_path), os.O_RDONLY | nofollow)
                        try:
                            cur_u_sha = sha256_fd(ufd)
                            cur_u_bytes = int(os.fstat(ufd).st_size)
                        finally:
                            os.close(ufd)
                        if cur_u_sha == rec_u_sha:
                            sidecar_line = f"{cur_u_sha}  {u_path.name}\n"
                            if not sidecar_path.is_file() or sidecar_path.is_symlink() or sidecar_path.read_text(encoding="utf-8") != sidecar_line:
                                _atomic_write_text_exclusive(sidecar_path, sidecar_line, overwrite=True)
                            unified_merge_info = {
                                "output_file": str(u_path),
                                "sha256": cur_u_sha,
                                "bytes": cur_u_bytes,
                                "sha256_file": str(sidecar_path),
                                "reused_from_journal": True,
                            }
                            reused_unified = True

                    if not reused_unified:
                        forbidden_dirs = [args.source]
                        if resolved_resume_dir is not None:
                            forbidden_dirs.append(resolved_resume_dir)
                        forbidden_files = [args.save_sensitivity] if args.save_sensitivity is not None else []
                        unified_merge_info = merge_sharded_to_single_safetensors(
                            published_dir,
                            u_path,
                            overwrite=args.overwrite,
                            verify_hashes=True,
                            write_sha256_sidecar=True,
                            extra_forbidden_dirs=forbidden_dirs,
                            extra_forbidden_files=forbidden_files,
                            _src_lock_held=True,
                            _dst_lock_held=True,
                        )
                        journal["unified_target"] = str(u_res)
                        journal["unified_sha256"] = str(unified_merge_info["sha256"])
                        journal["unified_bytes"] = int(unified_merge_info["bytes"])
                        _save_journal()
                    post_publish_extras["unified_single_file"] = dict(unified_merge_info)

                if hf_api is not None and (uploader is not None or sharded_hf_precommitted):
                    import inspect as _inspect
                    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

                    manifest_doc = _read_json_nofollow(manifest_path)
                    sorted_moe_entries = sorted(manifest_doc.get("moe_shards", []), key=lambda s: int(s["layer_idx"]))
                    expected_shards = [(int(e["layer_idx"]), str(e["file"])) for e in sorted_moe_entries]
                    expected_digests = {str(e["file"]): (str(e["sha256"]), int(e["bytes"])) for e in sorted_moe_entries}

                    sharded_already_committed = (
                        journal.get("sharded_hf_committed_gen") == stream_gen_id
                        and journal.get("sharded_hf_repo") == args.hf_stream_repo
                        and journal.get("sharded_hf_subdir") == args.hf_stream_subdir
                    )
                    sharded_commit_sha: Optional[str] = (
                        str(journal["sharded_hf_commit_sha"])
                        if isinstance(journal.get("sharded_hf_commit_sha"), str)
                        else None
                    )

                    if not sharded_already_committed:
                        if uploader is None:
                            raise RuntimeError(
                                "HF sharded commit not recorded in journal but background uploader was skipped; refusing inconsistent publish."
                            )
                        uploader.flush_and_join()
                        # Step 2a: Upload any failed or missing shards BEFORE pinning HEAD SHA so the pinned commit
                        # includes every reconciled upload.
                        uploader.reconcile_expected_shards(
                            published_dir,
                            expected_shards,
                            expected_digests=expected_digests,
                            verify_remote_before_commit=False,
                        )
                        # Step 2b: Pin immutable remote HEAD SHA AFTER all shard uploads finish, verify EVERY
                        # staged shard's exact SHA-256 + byte size at that EXACT commit (`revision=parent_sha`),
                        # pin `CommitOperationCopy(src_revision=parent_sha)`, and commit with `parent_commit=parent_sha`!
                        parent_sha = _get_remote_head_sha(hf_api, args.hf_stream_repo, args.hf_stream_revision)
                        if parent_sha is None:
                            raise RuntimeError(
                                f"Refusing to publish HF manifest: failed to resolve immutable parent commit SHA for "
                                f"{args.hf_stream_repo!r}@{args.hf_stream_revision!r}"
                            )
                        uploader.verify_remote_shards(
                            published_dir,
                            expected_shards,
                            expected_digests=expected_digests,
                            revision=parent_sha,
                        )

                        final_ops: list[Any] = []
                        if remote_staging_subdir is not None:
                            copy_params = _inspect.signature(CommitOperationCopy).parameters
                            if "src_revision" not in copy_params:
                                raise RuntimeError(
                                    "Installed huggingface_hub CommitOperationCopy lacks `src_revision`; "
                                    "refusing unpinned staging copy during HF publication."
                                )
                            for _, fname in expected_shards:
                                staged_path = _repo_join(remote_staging_subdir, fname)
                                final_path = _repo_join(args.hf_stream_subdir, fname)
                                final_ops.append(
                                    CommitOperationCopy(
                                        src_path_in_repo=staged_path,
                                        path_in_repo=final_path,
                                        src_revision=parent_sha,
                                    )
                                )
                                final_ops.append(CommitOperationDelete(path_in_repo=staged_path))

                        for fname in (CORE_SHARD_NAME, "config.json", MANIFEST_NAME):
                            fpath = published_dir / fname
                            if not fpath.is_file() or fpath.is_symlink():
                                raise FileNotFoundError(
                                    f"Published checkpoint missing required non-symlink artifact for HF upload: {fpath}"
                                )
                            final_ops.append(
                                CommitOperationAdd(
                                    path_in_repo=_repo_join(args.hf_stream_subdir, fname),
                                    path_or_fileobj=str(fpath),
                                )
                            )

                        commit_res = _commit_with_retry(
                            hf_api,
                            repo_id=args.hf_stream_repo,
                            operations=final_ops,
                            commit_message=f"Publish verified MAGI-2 FITQ 2.0 core + manifest ({len(expected_shards)} MoE shards verified, gen={stream_gen_id})",
                            revision=args.hf_stream_revision,
                            parent_commit=parent_sha,
                        )
                        sharded_commit_sha = (
                            getattr(commit_res, "oid", None)
                            or _get_remote_head_sha(hf_api, args.hf_stream_repo, args.hf_stream_revision)
                        )
                        journal["sharded_hf_committed_gen"] = stream_gen_id
                        journal["sharded_hf_repo"] = args.hf_stream_repo
                        journal["sharded_hf_subdir"] = args.hf_stream_subdir
                        if sharded_commit_sha is not None:
                            journal["sharded_hf_commit_sha"] = str(sharded_commit_sha)
                        _save_journal()

                    post_publish_extras["hf_stream"] = {
                        "repo_id": args.hf_stream_repo,
                        "revision": args.hf_stream_revision,
                        "subdir": args.hf_stream_subdir,
                        "generation_id": stream_gen_id,
                        "isolated_staging_used": remote_staging_subdir is not None,
                        "streamed_moe_shards": len(expected_shards),
                        "core_files_uploaded": [CORE_SHARD_NAME, "config.json", MANIFEST_NAME],
                    }

                    if repo_sf_path is not None and args.also_merge_single_file is not None:
                        unified_already_uploaded = (
                            journal.get("unified_hf_committed_gen") == stream_gen_id
                            and journal.get("unified_hf_path") == repo_sf_path
                        )
                        if not unified_already_uploaded:
                            assert unified_merge_info is not None
                            u_path = args.also_merge_single_file
                            # Pin unified file via O_NOFOLLOW + verify exact SHA-256 matches the locked merge output
                            # and pin the remote parent_commit to the sharded commit SHA for generation consistency!
                            nofollow = getattr(os, "O_NOFOLLOW", 0)
                            u_fd = os.open(str(u_path), os.O_RDONLY | nofollow)
                            try:
                                pinned_sha = sha256_fd(u_fd)
                                if pinned_sha != str(unified_merge_info["sha256"]):
                                    raise RuntimeError(
                                        f"Unified single-file checkpoint changed before HF upload ({pinned_sha} != {unified_merge_info['sha256']})"
                                    )
                            finally:
                                os.close(u_fd)
                            unified_parent_sha = sharded_commit_sha or _get_remote_head_sha(
                                hf_api, args.hf_stream_repo, args.hf_stream_revision
                            )
                            if unified_parent_sha is None:
                                raise RuntimeError(
                                    "Refusing unpinned unified HF upload: failed to resolve immutable parent commit SHA"
                                )
                            _commit_with_retry(
                                hf_api,
                                repo_id=args.hf_stream_repo,
                                operations=[
                                    CommitOperationAdd(
                                        path_in_repo=repo_sf_path,
                                        path_or_fileobj=str(u_path),
                                    )
                                ],
                                commit_message=(
                                    f"Upload verified unified single-file checkpoint ({u_path.name}, gen={stream_gen_id})"
                                ),
                                revision=args.hf_stream_revision,
                                parent_commit=unified_parent_sha,
                            )
                            journal["unified_hf_committed_gen"] = stream_gen_id
                            journal["unified_hf_path"] = repo_sf_path
                            _save_journal()
                        post_publish_extras["unified_single_file"]["hf_repo_path"] = repo_sf_path

                    # Only unlink generation metadata AFTER BOTH sharded and unified HF commits succeed!
                    if stream_gen_file is not None and stream_gen_file.is_file() and not stream_gen_file.is_symlink():
                        try:
                            gdoc = _read_json_nofollow(stream_gen_file)
                            if (
                                isinstance(gdoc, dict)
                                and gdoc.get("owner") == _HF_GEN_OWNER_TAG
                                and gdoc.get("generation_id") == stream_gen_id
                            ):
                                stream_gen_file.unlink(missing_ok=True)
                        except Exception:
                            pass
                # Clean up our post-publish journal once all post-publish steps succeeded so resume_dir rmdirs cleanly.
                if journal_path is not None and journal_path.is_file() and not journal_path.is_symlink():
                    try:
                        j_final = _read_json_nofollow(journal_path)
                        if (
                            isinstance(j_final, dict)
                            and j_final.get("manifest_sha256") == manifest_sha256
                            and j_final.get("published_dir") == str(published_dir.resolve())
                        ):
                            journal_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            finally:
                release_checkpoint_lock(unified_lock_fd)

        need_after_publish = (not args.dry_run and not args.probe_only) and (
            args.also_merge_single_file is not None or uploader is not None or sharded_hf_precommitted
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
                    else (
                        lambda l_idx, sp, meta: uploader.enqueue_shard(
                            l_idx,
                            sp,
                            str(meta["file"]),
                            expected_sha256=meta.get("sha256"),
                            expected_bytes=meta.get("bytes"),
                        )
                    )
                ),
                on_before_publish=(None if uploader is None else (lambda _st_dir: uploader.flush_and_join())),
                on_after_publish=(_post_publish_under_lock if need_after_publish else None),
                on_abort=(None if uploader is None else uploader.abort_and_join),
                extra_output_files=extra_output_files,
                _resume_lock_held=(cli_resume_lock_fd is not None),
            )
        except BaseException:
            if uploader is not None:
                uploader.abort_and_join()
            raise

        result.update(post_publish_extras)
    finally:
        _release_resume_dir_lock(cli_resume_lock_fd)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
