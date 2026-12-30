#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Quantize MAGI-2's Qwen3.5-27B text encoder (`sand-ai/MAGI-2-preview/text_encoder`) to FITQ 2.0.

Produces a single-file ComfyUI-compatible `.safetensors` preserving exact `model.language_model.*`
key prefixes (auto-detected by ComfyUI `TEModel.QWEN35_27B` + `comfyui-fitq` `FITQLayout`),
runs Sequential Block LDLQ over diverse MAGI-2 conditioning prompts via `Qwen3_5TextModel`, and
verifies exact `last_hidden_state` cosine similarity & relative L2 error against BF16!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import errno
import gc
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import time
from typing import Any, Sequence
import uuid

from safetensors import safe_open
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.fitq_interop import get_fitq_interop
from magi2_fitq.loader.format import (
    _atomic_save_safetensors_exclusive,
    _create_exclusive_temp_file,
    _encode_json_u8,
    _fsync_dir,
    _fsync_fd_strict,
    _publish_temp_file_atomic,
    acquire_checkpoint_lock,
    release_checkpoint_lock,
    sha256_file,
)
from magi2_fitq.model.sampling import normalize_preview_prompt
from magi2_fitq.quantizer.gptaq_driver import _syrk_f64_cpu
from magi2_fitq.quantizer.head_ldlq import select_rot_in
from magi2_fitq.quantizer.sensitivity_bpw import (
    FULL_V2_BUDGET_CODES,
    probe_core_linear_sensitivity,
    solve_magi2_fitq2_code_map,
)
from scripts.build_calib_bundle import (
    CALIB_PROMPTS,
    DEFAULT_NEGATIVE_PROMPT,
    FLAGSHIP_QWEN_RULES,
    FLAGSHIP_USER_PROMPT_MARKER,
)

# Strictly held-out out-of-calibration prompts (NEVER used in Hessian/LDLQ calibration) for unbiased parity check!
UNSEEN_EVAL_PROMPTS: list[str] = [
    "A lone astronaut walks across a misty basalt canyon on an exoplanet while twin moons rise behind translucent ice arches, subtle helmet breathing and low wind hum.",
    "Close-up handheld camera tracking an elderly watchmaker assembling microscopic brass gears under a warm desk lamp, crisp ticking chimes and soft workshop ambience.",
]

QWEN35_PRESETS: dict[str, tuple[str, str, int, bool]] = {
    # name -> (attn_code, mlp_code, beam, protect_edges)
    "quality": ("fq6", "fq5", 128, True),
    "balanced": ("fq5", "fq4", 64, True),
    "compact": ("fq4", "fq3p5", 64, True),
    "ultra": ("fq3p5", "fq2p5", 64, True),
}

EXTRA_CALIB_PROMPTS: list[str] = [
    *CALIB_PROMPTS,
    DEFAULT_NEGATIVE_PROMPT,
    "A slow-motion macro shot of crimson ink dispersing in clear water beneath studio rim light, soft underwater rumble and subtle chime resonance.",
    "Wide tracking shot of a steam train curving across a snowy mountain bridge at sunrise, rhythmic locomotive chugging and distant echoing whistle.",
    "Handheld documentary shot inside a bustling night market in Seoul, sizzling street food pans, neon signs glowing through steam, lively chatter.",
    "Aerial drone glide over emerald terraced rice fields in morning mist as golden sunbeams break over ridges, gentle breeze and distant birdsong.",
    "Close-up portrait of a jazz saxophonist performing under warm amber spotlight in a brick club, shimmering brass reflections and expressive melody.",
    "Time-lapse of towering storm clouds building over desert red rock canyons at dusk, crackling distant thunder and gusting wind across sand.",
    "A golden retriever sprinting along a sunlit shoreline splashing through turquoise waves, joyful barking and rhythmic ocean surf.",
    "Interior tracking shot through an antique wooden library with towering bookshelves, flickering fireplace light, soft rain pattering on tall glass windows.",
    "High-speed footage of a racing car taking a wet hairpin corner at twilight, glowing brake discs, tire spray and roaring engine echo.",
    "A glassblower shaping glowing molten amber glass inside a dim artisan studio, crackling furnace flames and crisp metallic tool clinks.",
    "Underwater cinematography of a sea turtle gliding peacefully over a vibrant coral reef illuminated by dancing surface light rays.",
]

# Small fused-kernel gate projections (`in_proj_a`, `in_proj_b`: 48x5120) stay BF16 for ComfyUI DeltaNet compatibility.
_SKIP_LINEAR_SUFFIXES = ("in_proj_a.weight", "in_proj_b.weight")


def _select_qwen35_code(
    key: str,
    shape: tuple[int, ...],
    *,
    layer_prefix: str = "model.language_model.layers.",
    num_layers: int,
    attn_code: str,
    mlp_code: str,
    protect_edges: bool,
) -> str | None:
    if not key.startswith(layer_prefix) or not key.endswith(".weight"):
        return None
    if len(shape) != 2:
        return None
    if key.endswith(_SKIP_LINEAR_SUFFIXES):
        return None
    n, k = int(shape[0]), int(shape[1])
    if n < 16 or k < 32 or (n % 16) != 0 or (k % 16) != 0:
        return None
    rel = key[len(layer_prefix) :]
    l_idx = int(rel.split(".", 1)[0])
    if protect_edges and l_idx in (0, num_layers - 1):
        return None
    if ".mlp." in key:
        return mlp_code
    if ".self_attn." in key or ".linear_attn." in key:
        return attn_code
    return None


def _validate_qwen_out_path(src: Path, out: Path, *, overwrite: bool) -> None:
    if out.is_symlink():
        raise ValueError(f"Refusing to write output to symlink path: {out}")
    if out.exists() and out.is_dir():
        raise ValueError(f"Output path is a directory, expected .safetensors file path: {out}")
    src_res = src.resolve()
    out_res = out.resolve()
    if out_res == src_res:
        raise ValueError(f"Output path must differ from source directory: {out_res}")
    try:
        out_res.relative_to(src_res)
        raise ValueError(f"Refusing to write output inside source directory {src_res}: {out_res}")
    except ValueError as exc:
        if "Refusing to write" in str(exc):
            raise
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output file {out} already exists; pass --overwrite to replace it.")


_QWEN_RESUME_OWNER_MARKER = ".qwen35_fitq_resume_owner.json"
_QWEN_RESUME_STATE_NAME = "resume_state.json"
_QWEN_PROBE_CACHE_NAME = "qwen35_probe_and_codemap.json"
_QWEN_INITIAL_HIDDEN_NAME = "hidden_initial.pt"


def _paths_overlap(a: Path, b: Path) -> bool:
    a_res = a.resolve()
    b_res = b.resolve()
    return a_res == b_res or b_res in a_res.parents or a_res in b_res.parents


def _atomic_write_json_fsync(payload: dict[str, Any], dst_path: Path, *, overwrite: bool = True) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp = _create_exclusive_temp_file(dst_path)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            fh.write(raw)
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        _publish_temp_file_atomic(tmp, dst_path, overwrite=overwrite)
        _fsync_dir(dst_path.parent)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def _atomic_save_torch_fsync(payload: Any, dst_path: Path) -> None:
    fd, tmp = _create_exclusive_temp_file(dst_path)
    fd_owned = True
    try:
        with os.fdopen(fd, "wb") as fh:
            fd_owned = False
            torch.save(payload, fh)
            fh.flush()
            _fsync_fd_strict(fh.fileno())
        if dst_path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink destination: {dst_path}")
        os.replace(tmp, dst_path)
        _fsync_dir(dst_path.parent)
    except BaseException:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def _atomic_save_safetensors_fsync(tensors: dict[str, torch.Tensor], dst_path: Path) -> str:
    digest, _ = _atomic_save_safetensors_exclusive(dst_path, tensors, overwrite=True)
    return digest


def _acquire_qwen_resume_lock(rdir: Path) -> int:
    """Acquire exclusive non-blocking OS lock on sibling `.{rdir.name}.resume.lock`."""
    if rdir.is_symlink():
        raise ValueError(f"Refusing to lock symlink resume_dir: {rdir}")
    rdir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = rdir.parent / f".{rdir.name}.resume.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing to use symlink resume lock path: {lock_path}")
    if sys.platform == "win32":
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"Resume lock path is not a regular file: {lock_path}")
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except BaseException as exc:
            os.close(fd)
            if isinstance(exc, OSError):
                raise BlockingIOError(f"Another Qwen3.5 quantization process holds resume lock {lock_path}") from exc
            raise
        return fd

    import fcntl

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Resume lock path is not a regular file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            raise BlockingIOError(f"Another Qwen3.5 quantization process holds resume lock {lock_path}") from exc
        raise
    return fd


def _release_qwen_resume_lock(fd: int | None) -> None:
    release_checkpoint_lock(fd)


def _hidden_snapshot_name(layer_idx: int) -> str:
    return f"hidden_layer_{int(layer_idx):03d}.pt"


def _verify_qwen_resume_owner_marker(rdir: Path) -> bool:
    if rdir.is_symlink() or not rdir.is_dir():
        return False
    marker = rdir / _QWEN_RESUME_OWNER_MARKER
    if not marker.is_file() or marker.is_symlink():
        return False
    try:
        doc = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(doc, dict) and doc.get("owner") == "qwen35_fitq_resume" and doc.get("version") == 1


def _validate_and_claim_qwen_resume_dir(
    src: Path,
    out: Path,
    rdir: Path,
    *,
    aux_outputs: Sequence[Path | None] = (),
) -> Path:
    """Validate and exclusively claim `rdir`, rejecting symlinks, overlaps, and unowned non-empty dirs."""
    if rdir.is_symlink():
        raise ValueError(f"Refusing symlink resume_dir: {rdir}")
    if rdir.exists() and not rdir.is_dir():
        raise ValueError(f"resume_dir exists and is not a directory: {rdir}")
    if _paths_overlap(rdir, src):
        raise ValueError(f"resume_dir {rdir.resolve()} must not overlap source directory {src.resolve()}")
    if _paths_overlap(rdir, out):
        raise ValueError(f"resume_dir {rdir.resolve()} must not overlap output path {out.resolve()}")
    for aux in aux_outputs:
        if aux is not None and _paths_overlap(rdir, aux):
            raise ValueError(f"resume_dir {rdir.resolve()} must not overlap auxiliary output {aux.resolve()}")
    if rdir.exists():
        entries = list(rdir.iterdir())
        if entries:
            if not _verify_qwen_resume_owner_marker(rdir):
                raise ValueError(
                    f"Refusing to use existing non-empty resume_dir {rdir} without valid ownership marker "
                    f"{_QWEN_RESUME_OWNER_MARKER!r}. Pass a fresh/empty --resume-dir."
                )
        else:
            _atomic_write_json_fsync(
                {"owner": "qwen35_fitq_resume", "version": 1},
                rdir / _QWEN_RESUME_OWNER_MARKER,
            )
    else:
        rdir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json_fsync(
            {"owner": "qwen35_fitq_resume", "version": 1},
            rdir / _QWEN_RESUME_OWNER_MARKER,
        )
    return rdir


_QWEN_OWNED_ARTIFACT_RE = re.compile(
    r"^(?:"
    r"resume_state\.json|"
    r"qwen35_probe_and_codemap\.json|"
    r"hidden_initial\.pt|"
    r"hidden_layer_\d+\.pt|"
    r"part_non_layer\.safetensors|"
    r"part_layer_\d+\.safetensors"
    r")$"
)
_QWEN_OWNED_TEMP_RE = re.compile(
    r"^\.(?:"
    r"\.?qwen35_fitq_resume_owner\.json|"
    r"resume_state\.json|"
    r"qwen35_probe_and_codemap\.json|"
    r"hidden_initial\.pt|"
    r"hidden_layer_\d+\.pt|"
    r"part_non_layer\.safetensors|"
    r"part_layer_\d+\.safetensors"
    r")\.tmp-\d+-[0-9a-f]{32}$"
)


def _is_allowed_qwen_owned_artifact(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and _QWEN_OWNED_ARTIFACT_RE.fullmatch(name) is not None


def _is_allowed_qwen_owned_temp(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and _QWEN_OWNED_TEMP_RE.fullmatch(name) is not None


def _cleanup_qwen_stray_temps(rdir: Path) -> None:
    """Delete strictly owned Qwen temp files; never touch foreign files even if containing `.tmp-`."""
    if not rdir.is_dir() or rdir.is_symlink():
        return
    for child in rdir.iterdir():
        if _is_allowed_qwen_owned_temp(child.name) and child.is_file() and not child.is_symlink():
            child.unlink(missing_ok=True)


def _cleanup_qwen_resume_dir(rdir: Path, owned_filenames: Sequence[str]) -> bool:
    """Delete ONLY explicitly owned canonical regular files in `rdir` and `rmdir()` if empty (never `shutil.rmtree`)."""
    if not _verify_qwen_resume_owner_marker(rdir):
        logging.warning(
            "Refusing to clean up Qwen resume_dir %s because valid ownership marker %s is missing",
            rdir,
            _QWEN_RESUME_OWNER_MARKER,
        )
        return False
    for name in dict.fromkeys(owned_filenames):
        if not _is_allowed_qwen_owned_artifact(str(name)):
            continue
        p = rdir / str(name)
        if p.is_file() and not p.is_symlink():
            p.unlink(missing_ok=True)
    _cleanup_qwen_stray_temps(rdir)
    marker = rdir / _QWEN_RESUME_OWNER_MARKER
    if marker.is_file() and not marker.is_symlink():
        marker.unlink(missing_ok=True)
    try:
        rdir.rmdir()
        return True
    except OSError as exc:
        logging.warning(
            "Leaving Qwen resume_dir %s on disk after owned-file cleanup because it is not empty (%s); refusing recursive delete",
            rdir,
            exc,
        )
        return False


def _fingerprint_qwen_source_dir(source: Path) -> dict[str, Any]:
    """Fingerprint Qwen3.5 source metadata, tokenizer files, and weight shards via full SHA-256.

    Follows read-only symlinks (such as Hugging Face cache snapshot links) so symlink-backed source
    content changes are ALWAYS captured in the resume fingerprint!
    """
    meta_files: dict[str, str] = {}
    for mf in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ):
        mp = source / mf
        if mp.is_file():
            meta_files[mf] = sha256_file(mp.resolve())
    shard_hashes: dict[str, list[Any]] = {}
    idx_path = source / "model.safetensors.index.json"
    shard_entries: list[tuple[str, Path]] = []
    if idx_path.is_file():
        idx_doc = json.loads(idx_path.resolve().read_text(encoding="utf-8"))
        wm = idx_doc.get("weight_map", {})
        if isinstance(wm, dict):
            for rel in sorted(set(str(v) for v in wm.values())):
                sp = source / rel
                if sp.is_file():
                    shard_entries.append((Path(rel).as_posix(), sp.resolve()))
    elif (source / "model.safetensors").is_file():
        shard_entries.append(("model.safetensors", (source / "model.safetensors").resolve()))
    for rel_k, sp_real in shard_entries:
        shard_hashes[rel_k] = [int(sp_real.stat().st_size), sha256_file(sp_real)]
    return {"meta_files": meta_files, "shards": shard_hashes}


def _build_qwen_resume_sig(
    *,
    source: Path,
    preset: str,
    target_bpw: float | None,
    min_code: str | None,
    protect_edges: bool,
    attn_code: str | None,
    mlp_code: str | None,
    beam: int,
    rot_in_max: int,
    keep_visual: bool,
    num_layers: int,
    num_prompts: int,
    probe_beam: int,
    probe_low_code: str,
    probe_high_code: str,
    probe_max_rows: int,
    prompts_payload: Sequence[Any] | None = None,
    source_fingerprint: dict[str, Any] | None = None,
) -> str:
    import hashlib as _hl

    src_fp = source_fingerprint if source_fingerprint is not None else _fingerprint_qwen_source_dir(source)
    p_list = list(prompts_payload) if prompts_payload is not None else (list(EXTRA_CALIB_PROMPTS) + list(UNSEEN_EVAL_PROMPTS))
    prompts_sha = _hl.sha256(json.dumps(p_list, ensure_ascii=False).encode("utf-8")).hexdigest()
    return json.dumps(
        {
            "source": str(source.resolve()),
            "source_fingerprint": src_fp,
            "prompts_sha256": prompts_sha,
            "preset": preset,
            "target_bpw": None if target_bpw is None else round(float(target_bpw), 6),
            "min_code": min_code,
            "protect_edges": bool(protect_edges),
            "attn_code": None if target_bpw is not None else attn_code,
            "mlp_code": None if target_bpw is not None else mlp_code,
            "beam": int(beam),
            "rot_in_max": int(rot_in_max),
            "keep_visual": bool(keep_visual),
            "num_layers": int(num_layers),
            "num_prompts": int(num_prompts),
            "probe_beam": int(probe_beam),
            "probe_low_code": str(probe_low_code),
            "probe_high_code": str(probe_high_code),
            "probe_max_rows": int(probe_max_rows),
        },
        sort_keys=True,
    )


def _code_map_digest(code_map: dict[str, str]) -> str:
    import hashlib as _hl

    return _hl.sha256(json.dumps(code_map, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _validate_qwen_dp_code_map(
    code_map: Any,
    expected_quant_keys: set[str],
    *,
    interop: Any,
    expected_sha256: str | None = None,
    allowed_codes: Sequence[str] | None = None,
    param_counts: dict[str, int] | None = None,
    target_bpw: float | None = None,
    max_bpw_slack: float = 1e-3,
) -> dict[str, str]:
    """Validate that a cached/solved Qwen DP code_map is complete, untampered, uses allowed FITQ2 codes, and respects budget."""
    if not isinstance(code_map, dict) or not code_map:
        raise ValueError("Cached/solved Qwen3.5 DP code_map must be a non-empty dictionary")
    allowed_set = set(str(c) for c in allowed_codes) if allowed_codes is not None else None
    clean: dict[str, str] = {}
    for k, v in code_map.items():
        ks, vs = str(k), str(v)
        if not interop.spec.is_v2_code(vs):
            raise ValueError(f"Qwen3.5 DP code_map[{ks!r}] has invalid FITQ2 code {vs!r}")
        if allowed_set is not None and vs not in allowed_set:
            raise ValueError(f"Qwen3.5 DP code_map[{ks!r}] code {vs!r} is outside allowed codes {sorted(allowed_set)}")
        clean[ks] = vs
    missing = sorted(expected_quant_keys - set(clean.keys()))
    extra = sorted(set(clean.keys()) - expected_quant_keys)
    if missing or extra:
        raise ValueError(
            f"Qwen3.5 DP code_map key mismatch vs model layers: missing={missing[:6]} (total {len(missing)}), "
            f"extra={extra[:6]} (total {len(extra)})"
        )
    if expected_sha256 is not None:
        actual_sha = _code_map_digest(clean)
        if actual_sha != str(expected_sha256):
            raise ValueError(
                f"Qwen3.5 DP code_map digest mismatch ({actual_sha} != {expected_sha256}); refusing tampered cache"
            )
    if target_bpw is not None and param_counts is not None:
        total_params = 0
        total_bits = 0.0
        for k_p, code_p in clean.items():
            pc = int(param_counts.get(k_p, 0))
            if pc <= 0:
                raise ValueError(f"Missing positive parameter count for {k_p!r} during DP budget check")
            total_params += pc
            total_bits += pc * float(interop.spec._spec(code_p).bits)
        if total_params <= 0:
            raise ValueError("Qwen3.5 DP code_map covers zero parameters")
        actual_bpw = total_bits / float(total_params)
        if actual_bpw > float(target_bpw) + float(max_bpw_slack):
            raise ValueError(
                f"Qwen3.5 DP code_map average BPW {actual_bpw:.4f} exceeds target_bpw={float(target_bpw):.4f}"
            )
    return clean


def _read_qwen_json_nofollow(path: Path) -> Any:
    """Read and parse JSON without following symlinks on the final path component."""
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), os.O_RDONLY | nofollow)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlink JSON file: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular JSON file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return json.loads(fh.read().decode("utf-8"))
    finally:
        if fd >= 0:
            os.close(fd)


def _peek_qwen_published_out(rdir_target: Path | None, out_path: Path) -> bool:
    """Return True iff `rdir_target/resume_state.json` proves `out_path` was already published by this resume run."""
    if rdir_target is None or rdir_target.is_symlink() or not rdir_target.is_dir():
        return False
    state_path = rdir_target / _QWEN_RESUME_STATE_NAME
    if not state_path.exists() or state_path.is_symlink():
        return False
    try:
        pk = _read_qwen_json_nofollow(state_path)
    except Exception:
        return False
    if not isinstance(pk, dict) or pk.get("phase") != "published_out":
        return False
    exp_sha = pk.get("published_out_sha256")
    if not isinstance(exp_sha, str) or not exp_sha:
        return False
    if not out_path.is_file() or out_path.is_symlink():
        return False
    try:
        return sha256_file(out_path) == exp_sha
    except Exception:
        return False


def _save_qwen_resume_checkpoint(
    tmp_dir: Path,
    *,
    layer_idx: int,
    resume_sig: str,
    hidden_payload: dict[str, Any],
    sqnr_attn: list[float],
    sqnr_mlp: list[float],
    quant_count: int,
    owned_files: set[str],
    part_sha256: dict[str, str] | None = None,
    part_sizes: dict[str, int] | None = None,
    dp_code_map_sha256: str | None = None,
) -> Path:
    """Atomically persist immutable layer-indexed hidden snapshot FIRST, then commit `resume_state.json` LAST."""
    snap_name = _hidden_snapshot_name(layer_idx)
    snap_path = tmp_dir / snap_name
    payload_with_meta = dict(hidden_payload)
    payload_with_meta["layer_idx"] = int(layer_idx)
    payload_with_meta["sig"] = resume_sig
    _atomic_save_torch_fsync(payload_with_meta, snap_path)
    snap_sha = sha256_file(snap_path)
    owned_files.add(snap_name)

    resolved_sha = dict(part_sha256) if part_sha256 is not None else {}
    resolved_sz = dict(part_sizes) if part_sizes is not None else {}
    expected_parts = ["part_non_layer.safetensors"] + [f"part_layer_{li:02d}.safetensors" for li in range(layer_idx + 1)]
    for pname in expected_parts:
        pp = tmp_dir / pname
        if pp.is_file() and not pp.is_symlink():
            if pname not in resolved_sha:
                resolved_sha[pname] = sha256_file(pp)
            if pname not in resolved_sz:
                resolved_sz[pname] = int(pp.stat().st_size)

    state_doc = {
        "sig": resume_sig,
        "last_completed_layer": int(layer_idx),
        "hidden_snapshot": snap_name,
        "hidden_snapshot_sha256": snap_sha,
        "part_sha256": resolved_sha,
        "part_sizes": resolved_sz,
        "sqnr_attn": [float(v) for v in sqnr_attn],
        "sqnr_mlp": [float(v) for v in sqnr_mlp],
        "quant_count": int(quant_count),
        "dp_code_map_sha256": dp_code_map_sha256,
        "owned_files": sorted(owned_files),
    }
    _atomic_write_json_fsync(state_doc, tmp_dir / _QWEN_RESUME_STATE_NAME)

    if layer_idx > 0:
        prev_snap = tmp_dir / _hidden_snapshot_name(layer_idx - 1)
        if prev_snap.is_file() and not prev_snap.is_symlink():
            prev_snap.unlink(missing_ok=True)
    return snap_path


def _load_qwen_resume_checkpoint(
    tmp_dir: Path,
    *,
    expected_sig: str,
    num_layers: int,
) -> dict[str, Any]:
    """Load and cryptographically verify `resume_state.json`, all part files, and exact layer-indexed hidden snapshot."""
    state_path = tmp_dir / _QWEN_RESUME_STATE_NAME
    if state_path.is_symlink():
        raise ValueError(f"Refusing symlink Qwen3.5 resume_state.json: {state_path}")
    rstate = _read_qwen_json_nofollow(state_path)
    if rstate.get("sig") != expected_sig:
        raise ValueError(f"Qwen3.5 resume_dir {tmp_dir} config mismatch; remove it or pass a fresh --resume-dir.")
    last_l = int(rstate.get("last_completed_layer", -1))
    if not (-1 <= last_l < num_layers):
        raise ValueError(f"Corrupt Qwen3.5 resume state in {tmp_dir}: invalid last_completed_layer={last_l}")

    saved_part_sha = rstate.get("part_sha256")
    saved_part_sz = rstate.get("part_sizes")
    if not isinstance(saved_part_sha, dict) or not isinstance(saved_part_sz, dict):
        raise ValueError(f"Corrupt Qwen3.5 resume state in {tmp_dir}: missing required part_sha256/part_sizes")

    def _verify_part(pname: str) -> Path:
        pp = tmp_dir / pname
        if pp.is_symlink():
            raise ValueError(f"Refusing symlinked Qwen3.5 resume part: {pp}")
        if not pp.is_file():
            raise FileNotFoundError(f"Missing {pp} in resume_dir {tmp_dir}")
        st = os.stat(pp, follow_symlinks=False)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Qwen3.5 resume part is not a regular file: {pp}")
        exp_sz = saved_part_sz.get(pname)
        exp_sha = saved_part_sha.get(pname)
        if exp_sz is None or not isinstance(exp_sha, str) or not exp_sha:
            raise ValueError(f"Qwen3.5 resume state missing size/SHA-256 metadata for {pname}")
        if int(st.st_size) != int(exp_sz) or sha256_file(pp) != exp_sha:
            raise ValueError(f"Corrupt Qwen3.5 resume part {pp}: size or SHA-256 mismatch")
        return pp

    part_paths = [_verify_part("part_non_layer.safetensors")]
    for prev_l in range(last_l + 1):
        part_paths.append(_verify_part(f"part_layer_{prev_l:02d}.safetensors"))

    hdata: dict[str, Any] | None = None
    if last_l >= 0:
        expected_snap = _hidden_snapshot_name(last_l)
        snap_name = str(rstate.get("hidden_snapshot") or "")
        if snap_name != expected_snap:
            raise ValueError(
                f"Invalid hidden_snapshot filename in resume state: {snap_name!r} != {expected_snap!r}"
            )
        snap_path = tmp_dir / snap_name
        if not snap_path.is_file() or snap_path.is_symlink():
            raise FileNotFoundError(
                f"Missing required hidden snapshot {snap_path} for last_completed_layer={last_l}; "
                "refusing to advance start_layer without verified activations."
            )
        exp_sha = rstate.get("hidden_snapshot_sha256")
        if not isinstance(exp_sha, str) or not exp_sha:
            raise ValueError(
                f"Corrupt Qwen3.5 resume state in {tmp_dir}: missing required hidden_snapshot_sha256"
            )
        if sha256_file(snap_path) != exp_sha:
            raise ValueError(
                f"Corrupt hidden snapshot {snap_path}: SHA-256 mismatch against committed resume_state.json"
            )
        hdata = torch.load(str(snap_path), map_location="cpu", weights_only=True)
        if not isinstance(hdata, dict):
            raise ValueError(f"Corrupt hidden snapshot {snap_path}: expected dict")
        if int(hdata.get("layer_idx", -999)) != last_l:
            raise ValueError(
                f"Hidden snapshot {snap_path} layer_idx={hdata.get('layer_idx')} != committed last_completed_layer={last_l}"
            )
        if hdata.get("sig") != expected_sig:
            raise ValueError(f"Hidden snapshot {snap_path} missing or mismatched signature against resume_state.json")

    return {
        "last_completed_layer": last_l,
        "start_layer": last_l + 1,
        "part_paths": part_paths,
        "part_sha256": {p.name: str(saved_part_sha[p.name]) for p in part_paths},
        "part_sizes": {p.name: int(saved_part_sz[p.name]) for p in part_paths},
        "sqnr_attn": [float(v) for v in rstate.get("sqnr_attn", [])],
        "sqnr_mlp": [float(v) for v in rstate.get("sqnr_mlp", [])],
        "quant_count": int(rstate.get("quant_count", 0)),
        "dp_code_map_sha256": rstate.get("dp_code_map_sha256"),
        "owned_files": {
            str(x) for x in rstate.get("owned_files", []) if _is_allowed_qwen_owned_artifact(str(x))
        },
        "hidden_data": hdata,
    }


def _compute_parity_metrics(
    ref_list: Sequence[torch.Tensor],
    q_list: Sequence[torch.Tensor],
    *,
    label: str = "parity",
) -> dict[str, Any]:
    """Compute strict parity metrics requiring non-empty, shape-matched, all-finite inputs and finite outputs."""
    if not ref_list or not q_list:
        raise ValueError(f"{label}: expected non-empty tensor lists, got len(ref)={len(ref_list)}, len(q)={len(q_list)}")
    if len(ref_list) != len(q_list):
        raise ValueError(f"{label}: sequence count mismatch ({len(ref_list)} != {len(q_list)})")
    cos_vals: list[float] = []
    rel_vals: list[float] = []
    for idx, (rf, qf) in enumerate(zip(ref_list, q_list)):
        rf_f = rf.detach().cpu().float()
        qf_f = qf.detach().cpu().float()
        if tuple(rf_f.shape) != tuple(qf_f.shape):
            raise ValueError(f"{label}[{idx}]: shape mismatch {tuple(rf_f.shape)} != {tuple(qf_f.shape)}")
        if rf_f.numel() == 0:
            raise ValueError(f"{label}[{idx}]: empty tensor")
        if not bool(torch.isfinite(rf_f).all()) or not bool(torch.isfinite(qf_f).all()):
            raise ValueError(f"{label}[{idx}]: non-finite activation values detected")
        cos = float(torch.nn.functional.cosine_similarity(rf_f, qf_f, dim=-1).mean().item())
        rel = float(((rf_f - qf_f).norm() / rf_f.norm().clamp_min(1e-12)).item())
        if not math.isfinite(cos) or not math.isfinite(rel):
            raise ValueError(f"{label}[{idx}]: non-finite parity metric (cos={cos!r}, rel={rel!r})")
        cos_vals.append(round(cos, 6))
        rel_vals.append(round(rel, 6))
    return {
        "num_sequences": len(cos_vals),
        "per_seq_cosine": cos_vals,
        "min_cosine": round(min(cos_vals), 6),
        "mean_cosine": round(sum(cos_vals) / len(cos_vals), 6),
        "per_seq_rel_l2": rel_vals,
        "max_rel_l2": round(max(rel_vals), 6),
        "mean_rel_l2": round(sum(rel_vals) / len(rel_vals), 6),
    }


def _compare_external_ref_cache(
    ref_cache_path: Path,
    quant_hs_m3_pos: Sequence[torch.Tensor],
    *,
    expected_prompts: Sequence[str],
) -> dict[str, Any]:
    """Compare quantized `hidden_states[-3]` against external calibration cache `text_feat` (`hidden_states[-3]`)."""
    ref_cache = torch.load(str(ref_cache_path), map_location="cpu", weights_only=True)
    if not isinstance(ref_cache, dict):
        raise ValueError(f"--verify-ref-cache {ref_cache_path} must contain a dict")
    n_ref_pos = len(expected_prompts)
    expected_norm_pos = [normalize_preview_prompt(p) for p in expected_prompts]
    cached_prompts = ref_cache.get("prompts")
    if cached_prompts is not None:
        norm_cached = [normalize_preview_prompt(str(p)) for p in cached_prompts]
        if norm_cached != expected_norm_pos:
            raise ValueError(
                f"--verify-ref-cache {ref_cache_path} prompts do not match CALIB_PROMPTS; "
                "refusing invalid cross-prompt BF16 parity comparison."
            )
    ref_pos_list = [t.float() for t in ref_cache.get("text_feat", [])]
    if len(ref_pos_list) != n_ref_pos:
        raise ValueError(
            f"--verify-ref-cache {ref_cache_path} has {len(ref_pos_list)} positive entries, expected {n_ref_pos}"
        )
    if len(quant_hs_m3_pos) != n_ref_pos:
        raise ValueError(
            f"External ref cache comparison missing quantized hidden_states[-3] entries "
            f"(got {len(quant_hs_m3_pos)}, expected {n_ref_pos})"
        )
    return _compute_parity_metrics(ref_pos_list, quant_hs_m3_pos, label="external_ref_cache_hidden_states_m3")


@torch.no_grad()
def _verify_saved_qwen_safetensors(
    safetensors_path: Path,
    *,
    interop: Any,
    device: torch.device,
    min_roundtrip_cosine: float = 0.99,
    expect_quantized: bool = True,
) -> dict[str, Any]:
    """Reload sample FITQ2 tensors from a staged `.safetensors` file and enforce finite, thresholded roundtrip parity."""
    if not (0.0 < float(min_roundtrip_cosine) <= 1.0):
        raise ValueError(f"min_roundtrip_cosine must be in (0, 1], got {min_roundtrip_cosine}")
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as fh:
        all_saved_keys = list(fh.keys())
        cq_keys = [k for k in all_saved_keys if k.endswith(".comfy_quant")]
        if expect_quantized and not cq_keys:
            raise RuntimeError(
                f"Saved-file verification failed for {safetensors_path}: found 0 quantized `.comfy_quant` tensors"
            )
        sample_indices = sorted({0, len(cq_keys) // 2, len(cq_keys) - 1}) if cq_keys else []
        checked = 0
        min_rt_cos: float | None = None
        gen = torch.Generator(device="cpu").manual_seed(0)
        for idx_c in sample_indices:
            cq_k = cq_keys[idx_c]
            base = cq_k[: -len(".comfy_quant")]
            conf = json.loads(bytes(fh.get_tensor(cq_k).to(torch.uint8).tolist()).decode("utf-8"))
            streams = fh.get_tensor(f"{base}.weight").to(device)
            scale = fh.get_tensor(f"{base}.weight_scale").to(device).float()
            sin_k = f"{base}.weight_sign_in"
            sin = fh.get_tensor(sin_k).to(device) if sin_k in all_saved_keys else None
            w_deq = interop.ops.fitq_dequantize(
                streams,
                scale,
                conf["code"],
                float(conf["unit"]),
                int(conf["rot_in"]),
                int(conf["rot_out"]),
                sin,
                None,
                torch.bfloat16,
            )
            x_probe = torch.randn((32, int(w_deq.shape[1])), generator=gen, dtype=torch.bfloat16).to(device)
            y_fitq = interop.ops.fitq_linear(
                x_probe,
                streams,
                scale,
                conf["code"],
                float(conf["unit"]),
                int(conf["rot_in"]),
                int(conf["rot_out"]),
                sin,
                None,
            )
            y_ref = torch.nn.functional.linear(x_probe, w_deq)
            if not bool(torch.isfinite(y_fitq).all()) or not bool(torch.isfinite(y_ref).all()):
                raise RuntimeError(f"Non-finite output during saved FITQ2 linear verification on {base}")
            cos_rt = float(
                torch.nn.functional.cosine_similarity(y_fitq.float().flatten(), y_ref.float().flatten(), dim=0).item()
            )
            if not math.isfinite(cos_rt):
                raise RuntimeError(f"Non-finite roundtrip cosine on saved FITQ2 linear {base}")
            if cos_rt < float(min_roundtrip_cosine):
                raise RuntimeError(
                    f"Saved FITQ2 linear {base} failed roundtrip parity: cosine={cos_rt:.6f} < threshold={min_roundtrip_cosine:.6f}"
                )
            min_rt_cos = cos_rt if min_rt_cos is None else min(min_rt_cos, cos_rt)
            checked += 1
            del streams, scale, sin, w_deq, x_probe, y_fitq, y_ref
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if expect_quantized and (checked <= 0 or min_rt_cos is None):
            raise RuntimeError(f"Saved-file verification checked 0 tensors in {safetensors_path}")
        return {
            "total_keys": len(all_saved_keys),
            "quantized_comfy_quant_keys": len(cq_keys),
            "sampled_fitq_linear_checked": checked,
            "min_roundtrip_cosine": None if min_rt_cos is None else round(min_rt_cos, 6),
            "min_roundtrip_cosine_threshold": float(min_roundtrip_cosine),
        }


def _merge_safetensors_streaming(
    part_paths: list[Path],
    out_path: Path,
    metadata: dict[str, str],
    *,
    atomic_replace: bool = True,
) -> Path:
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    spans: list[tuple[Path, int, int]] = []
    out_cursor = 0
    for part in part_paths:
        with open(part, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            part_hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
        entries = sorted(((k, v) for k, v in part_hdr.items() if k != "__metadata__"), key=lambda kv: int(kv[1]["data_offsets"][0]))
        for key, info in entries:
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nbytes = s1 - s0
            header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [out_cursor, out_cursor + nbytes]}
            spans.append((part, data_base + s0, nbytes))
            out_cursor += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    tmp_fd, tmp = _create_exclusive_temp_file(out_path)
    fd_owned = True
    try:
        with os.fdopen(tmp_fd, "wb") as out_fh:
            fd_owned = False
            out_fh.write(struct.pack("<Q", len(header_bytes)))
            out_fh.write(header_bytes)
            idx = 0
            while idx < len(spans):
                part = spans[idx][0]
                with open(part, "rb") as in_fh:
                    while idx < len(spans) and spans[idx][0] == part:
                        _, off, rem = spans[idx]
                        in_fh.seek(off)
                        while rem > 0:
                            chunk = in_fh.read(min(8 << 20, rem))
                            if not chunk:
                                raise IOError(f"Unexpected EOF in {part}")
                            out_fh.write(chunk)
                            rem -= len(chunk)
                        idx += 1
            out_fh.flush()
            _fsync_fd_strict(out_fh.fileno())
        if atomic_replace:
            _publish_temp_file_atomic(tmp, out_path, overwrite=True)
            return out_path
        return tmp
    except BaseException:
        if fd_owned:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def _dequant_fitq2_to_bf16(q, n: int, k: int, interop, dev: torch.device) -> torch.Tensor:
    sign_in_dev = None if q.sign_in is None else q.sign_in.to(dev).contiguous()
    return interop.ops.fitq_dequantize(
        q.streams.to(dev),
        q.s_row.to(dev).float(),
        q.code,
        float(q.unit),
        int(q.rot_in),
        1,
        sign_in_dev,
        None,
        torch.bfloat16,
    )


class _QwenResumeAlreadyPublished(Exception):
    pass


@torch.no_grad()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(
        description="Quantize Qwen3.5-27B text encoder to ComfyUI-compatible FITQ 2.0.",
        allow_abbrev=False,
    )
    ap.add_argument("--source", type=Path, required=True, help="Directory containing sand-ai/MAGI-2-preview/text_encoder")
    ap.add_argument("--out", type=Path, required=True, help="Output single-file .safetensors path")
    ap.add_argument("--preset", choices=tuple(QWEN35_PRESETS.keys()), default="balanced")
    ap.add_argument("--target-bpw", type=float, default=None,
                    help="Target global average BPW via 2-point Hessian sensitivity probe + exact DP bit allocation (overrides --preset codes)")
    ap.add_argument("--probe-beam", type=int, default=8, help="Beam width for fast 2-point Hessian sensitivity probing")
    ap.add_argument("--probe-low-code", type=str, default="fq2", help="Low reference code for 2-point sensitivity probe")
    ap.add_argument("--probe-high-code", type=str, default="fq4", help="High reference code for 2-point sensitivity probe")
    ap.add_argument("--probe-max-rows", type=int, default=1024,
                    help="Subsample up to this many output rows per linear during Pass 1 sensitivity probe (unbiased H-weighted ratio, ~10x faster)")
    ap.add_argument("--min-code", type=str, default=None,
                    help="Optional minimum FITQ2 code floor for DP solver (defaults to fq2 when target-bpw >= 2.5 else fq1)")
    ap.add_argument("--no-protect-edges", action="store_true",
                    help="Also quantize layer 0 and final layer instead of keeping them BF16")
    ap.add_argument("--beam", type=int, default=None, help="Override Viterbi beam width")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--keep-visual", action="store_true", help="Keep model.visual.* weights (adds ~0.9 GB)")
    ap.add_argument("--verify-ref-cache", type=Path, default=None,
                    help="Optional qwen35_text_cache.pt to verify exact last_hidden_state cosine similarity vs BF16!")
    ap.add_argument("--verify-saved", action="store_true", default=True,
                    help="Reload sample FITQ2 tensors from staged .safetensors and verify live fitq_linear roundtrip parity BEFORE final publish")
    ap.add_argument("--min-roundtrip-cosine", type=float, default=0.99,
                    help="Minimum required live fitq_linear roundtrip cosine similarity during staged saved-file verification (default: 0.99)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output .safetensors file")
    ap.add_argument("--resume", action="store_true",
                    help="Persist per-layer intermediate files and resume automatically if interrupted")
    ap.add_argument("--resume-dir", type=Path, default=None,
                    help="Explicit directory for per-layer intermediate checkpoints (implies --resume)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    use_resume = bool(args.resume or args.resume_dir is not None)
    rdir_target = (
        (Path(args.resume_dir) if args.resume_dir is not None else Path(str(args.out) + ".resume"))
        if use_resume
        else None
    )
    peek_published_out = _peek_qwen_published_out(rdir_target, args.out)
    _validate_qwen_out_path(args.source, args.out, overwrite=(bool(args.overwrite) or peek_published_out))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    dev = torch.device(args.device)
    interop = get_fitq_interop()
    attn_code, mlp_code, default_beam, preset_protect_edges = QWEN35_PRESETS[args.preset]
    protect_edges = False if args.no_protect_edges else preset_protect_edges
    beam = int(args.beam) if args.beam is not None else default_beam
    use_target_bpw = args.target_bpw is not None
    if use_target_bpw and not (1.0 <= float(args.target_bpw) <= 6.0):
        raise ValueError(f"--target-bpw must be in [1.0, 6.0], got {args.target_bpw}")

    cfg_doc = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_doc.get("text_config", cfg_doc)
    num_layers = int(tcfg["num_hidden_layers"])
    idx_doc = json.loads((args.source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx_doc["weight_map"]
    if any(k.startswith("model.language_model.layers.") for k in wmap):
        layer_prefix = "model.language_model.layers."
    elif any(k.startswith("model.layers.") for k in wmap):
        layer_prefix = "model.layers."
    else:
        raise ValueError(
            f"Unrecognized Qwen3.5 checkpoint key layout in {args.source}: expected 'model.language_model.layers.' or 'model.layers.'"
        )
    if use_target_bpw:
        logging.info(
            "Quantizing Qwen3.5-27B (%d layers, prefix=%s) -> TARGET_BPW=%.3f (2-pt Hessian probe + DP, beam=%d, protect_edges=%s)",
            num_layers, layer_prefix, float(args.target_bpw), beam, protect_edges,
        )
    else:
        logging.info(
            "Quantizing Qwen3.5-27B (%d layers, prefix=%s) -> preset=%s (attn=%s, mlp=%s, beam=%d, protect_edges=%s)",
            num_layers, layer_prefix, args.preset, attn_code, mlp_code, beam, protect_edges,
        )

    # 1. Load Qwen3_5TextModel on CPU (27B BF16 = ~52 GB fits easily in >=64 GB host RAM)
    #    and run layer-by-layer Sequential Block LDLQ on CUDA!
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedModel, Qwen3_5TextModel

    # Guard against transformers 5.x attempting remote HF kernel lookup despite HF_HUB_OFFLINE=1
    if hasattr(PreTrainedModel, "set_use_kernels"):
        PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None  # type: ignore[method-assign]

    tokenizer = AutoTokenizer.from_pretrained(str(args.source), padding_side="right", local_files_only=True)
    cjk_split = pre_tokenizers.Split(
        pattern=Regex(r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"),
        behavior="isolated",
    )
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, tokenizer.backend_tokenizer.pre_tokenizer])

    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "low_cpu_mem_usage": True, "local_files_only": True}
    if "use_kernels" in inspect.signature(Qwen3_5TextModel.from_pretrained).parameters:
        load_kw["use_kernels"] = False
    logging.info("Loading Qwen3_5TextModel on CPU for layer-by-layer Sequential LDLQ...")
    t0 = time.perf_counter()
    model = Qwen3_5TextModel.from_pretrained(str(args.source), **load_kw).eval()
    logging.info("Loaded Qwen3_5TextModel in %.1fs", time.perf_counter() - t0)

    # Tokenize all calibration prompts:
    # - First len(CALIB_PROMPTS) plain entries use `normalize_preview_prompt` so tokenization matches `build_calib_bundle.py`!
    # - Remaining prompts include both plain Preview prompts and Flagship SandAI chat-templated prompts!
    tok_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    plain_pos_idxs: list[int] = []
    has_chat_tmpl = bool(getattr(tokenizer, "chat_template", None))
    for p_idx, p_txt in enumerate(EXTRA_CALIB_PROMPTS):
        norm_txt = normalize_preview_prompt(p_txt) if p_idx < len(CALIB_PROMPTS) else p_txt
        toks = tokenizer([norm_txt], return_tensors="pt", padding="longest", truncation=True, max_length=2048)
        if p_idx < len(CALIB_PROMPTS):
            plain_pos_idxs.append(len(tok_batches))
        tok_batches.append((toks["input_ids"], toks["attention_mask"]))
        if has_chat_tmpl and p_idx < 4:
            msg_text = FLAGSHIP_QWEN_RULES + FLAGSHIP_USER_PROMPT_MARKER + p_txt
            chat_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(chat_ids, list):
                chat_ids = list(chat_ids["input_ids"])
            chat_ids = chat_ids[:2048]
            t_ids = torch.tensor([chat_ids], dtype=torch.long)
            tok_batches.append((t_ids, torch.ones_like(t_ids)))

    # Also tokenize strictly held-out UNSEEN prompts (both plain & Flagship chat-template) — NEVER used in calibration!
    unseen_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for p_txt in UNSEEN_EVAL_PROMPTS:
        toks = tokenizer([p_txt], return_tensors="pt", padding="longest", truncation=True, max_length=2048)
        unseen_batches.append((toks["input_ids"], toks["attention_mask"]))
        if has_chat_tmpl:
            msg_text = FLAGSHIP_QWEN_RULES + FLAGSHIP_USER_PROMPT_MARKER + p_txt
            chat_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": msg_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(chat_ids, list):
                chat_ids = list(chat_ids["input_ids"])
            t_ids = torch.tensor([chat_ids[:2048]], dtype=torch.long)
            unseen_batches.append((t_ids, torch.ones_like(t_ids)))

    # Embed inputs through embed_tokens & compute rotary position embeddings
    embed_dev = model.embed_tokens.to(dev)
    hidden_list: list[torch.Tensor] = []
    pos_emb_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    pos_ids_list: list[torch.Tensor] = []
    attn_masks_list: list[torch.Tensor] = []
    unseen_hidden_bf16: list[torch.Tensor] = []
    unseen_hidden_quant: list[torch.Tensor] = []
    unseen_pos_emb: list[tuple[torch.Tensor, torch.Tensor]] = []
    unseen_pos_ids: list[torch.Tensor] = []
    unseen_amasks: list[torch.Tensor] = []
    rotary = model.rotary_emb.to(dev)
    for ids, amask in tok_batches:
        ids_g = ids.to(dev)
        hs = embed_dev(ids_g)
        pos_ids = torch.arange(hs.shape[1], device=dev).unsqueeze(0)
        pe = rotary(hs, pos_ids)
        hidden_list.append(hs.detach().cpu())
        pos_emb_list.append((pe[0].detach().cpu(), pe[1].detach().cpu()))
        pos_ids_list.append(pos_ids.detach().cpu())
        attn_masks_list.append(amask)
    for ids, amask in unseen_batches:
        ids_g = ids.to(dev)
        hs = embed_dev(ids_g)
        pos_ids = torch.arange(hs.shape[1], device=dev).unsqueeze(0)
        pe = rotary(hs, pos_ids)
        hs_cpu = hs.detach().cpu()
        unseen_hidden_bf16.append(hs_cpu)
        unseen_hidden_quant.append(hs_cpu.clone())
        unseen_pos_emb.append((pe[0].detach().cpu(), pe[1].detach().cpu()))
        unseen_pos_ids.append(pos_ids.detach().cpu())
        unseen_amasks.append(amask)
    model.embed_tokens.to("cpu")
    model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    # Preserve immutable initial layer-0 embeddings separately so Pass 1 NEVER starts from intermediate activations!
    initial_hidden_list: list[torch.Tensor] = [h.clone() for h in hidden_list]

    # Track live BF16 reference trajectory on the first 6 calibration sequences (includes plain + chat-template)
    # AND on all strictly held-out unseen evaluation sequences!
    n_live_ref = min(6, len(hidden_list))
    ref_hidden_list: list[torch.Tensor] = [h.clone() for h in hidden_list[:n_live_ref]]
    bf16_hs_m3: list[torch.Tensor] = []
    quant_hs_m3: list[torch.Tensor] = []
    quant_hs_m3_pos: list[torch.Tensor] = []
    unseen_bf16_m3: list[torch.Tensor] = []
    unseen_quant_m3: list[torch.Tensor] = []
    target_m3_layer = num_layers - 3  # hidden_states[-3]: output of layer (num_layers - 3), e.g., layer 61 of 64!

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.out.with_suffix(".report.json")
    if report_path.is_symlink():
        raise ValueError(f"Refusing to write report to symlink path: {report_path}")
    if report_path.exists() and report_path.is_dir():
        raise ValueError(f"Report path is a directory, expected JSON file path: {report_path}")
    if report_path.resolve() == args.out.resolve():
        raise ValueError(f"Report path {report_path} must differ from output path {args.out}")
    if _paths_overlap(report_path, args.source):
        raise ValueError(f"Refusing to write report inside source directory {args.source}: {report_path}")
    if rdir_target is not None:
        if _paths_overlap(rdir_target, args.source) or _paths_overlap(rdir_target, args.out) or _paths_overlap(rdir_target, report_path):
            raise ValueError(f"resume_dir {rdir_target} must not overlap source, output, or report paths")
    # Build exact production prompt payload (actual tokenized IDs for every calibration & unseen sequence!)
    production_prompts_payload: list[Any] = [
        {"kind": "calib", "ids": ids[0].tolist()} for ids, _ in tok_batches
    ] + [
        {"kind": "unseen", "ids": ids[0].tolist()} for ids, _ in unseen_batches
    ]
    # Validate report no-clobber early (unless overwriting).
    if report_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Report path {report_path} already exists; pass --overwrite to replace."
        )
    if not peek_published_out:
        _validate_qwen_out_path(args.source, args.out, overwrite=bool(args.overwrite))

    # Track ONLY artifacts actually created or verified by this run (never speculative filenames!).
    owned_resume_files: set[str] = set()
    summary: dict[str, Any] = {}
    out_lock_fd: int | None = acquire_checkpoint_lock(args.out, exclusive=True)
    try:
        qwen_resume_lock_fd: int | None = None
        if use_resume:
            assert rdir_target is not None
            qwen_resume_lock_fd = _acquire_qwen_resume_lock(rdir_target)
        try:
            if use_resume:
                assert rdir_target is not None
                tmp_dir = _validate_and_claim_qwen_resume_dir(
                    args.source,
                    args.out,
                    rdir_target,
                    aux_outputs=(report_path,),
                )
                _cleanup_qwen_stray_temps(tmp_dir)
            else:
                tmp_dir = Path(tempfile.mkdtemp(prefix=f".{args.out.stem}_parts_", dir=str(args.out.parent)))
                _atomic_write_json_fsync(
                    {"owner": "qwen35_fitq_resume", "version": 1},
                    tmp_dir / _QWEN_RESUME_OWNER_MARKER,
                )

            resume_sig = _build_qwen_resume_sig(
                source=args.source,
                preset=args.preset,
                target_bpw=args.target_bpw,
                min_code=args.min_code,
                protect_edges=protect_edges,
                attn_code=attn_code,
                mlp_code=mlp_code,
                beam=beam,
                rot_in_max=int(args.rot_in_max),
                keep_visual=bool(args.keep_visual),
                num_layers=num_layers,
                num_prompts=len(tok_batches),
                probe_beam=int(args.probe_beam),
                probe_low_code=str(args.probe_low_code),
                probe_high_code=str(args.probe_high_code),
                probe_max_rows=int(args.probe_max_rows),
                prompts_payload=production_prompts_payload,
            )
            resume_state_path = tmp_dir / _QWEN_RESUME_STATE_NAME
            part_paths: list[Path] = []
            part_sha256: dict[str, str] = {}
            part_sizes: dict[str, int] = {}
            saved_verify: dict[str, Any] = {}
            staged_out_path: Path | None = None
            completed_ok = False
            try:
                # Resumable recovery if checkpoint was already published and report write previously failed:
                if use_resume and resume_state_path.exists():
                    raw_rs = _read_qwen_json_nofollow(resume_state_path)
                    if isinstance(raw_rs, dict) and raw_rs.get("phase") == "published_out":
                        if raw_rs.get("sig") != resume_sig:
                            raise ValueError("Qwen3.5 published_out resume state signature mismatch")
                        exp_out_sha = str(raw_rs.get("published_out_sha256", ""))
                        if not args.out.is_file() or args.out.is_symlink() or not exp_out_sha or sha256_file(args.out) != exp_out_sha:
                            raise ValueError(
                                f"Qwen3.5 published_out checkpoint {args.out} missing or SHA-256 mismatch"
                            )
                        rec_summary = raw_rs.get("summary")
                        if not isinstance(rec_summary, dict):
                            raise ValueError("Qwen3.5 published_out resume state missing summary payload")
                        if isinstance(raw_rs.get("owned_files"), list):
                            owned_resume_files.update(str(fn) for fn in raw_rs["owned_files"])
                        owned_resume_files.add(_QWEN_RESUME_STATE_NAME)
                        summary = dict(rec_summary)
                        if report_path.is_symlink():
                            raise ValueError(f"Refusing to overwrite symlink report path: {report_path}")
                        _atomic_write_json_fsync(summary, report_path, overwrite=bool(args.overwrite))
                        completed_ok = True
                        raise _QwenResumeAlreadyPublished()

                p_non = tmp_dir / "part_non_layer.safetensors"
                sqnr_attn: list[float] = []
                sqnr_mlp: list[float] = []
                quant_count = 0
                start_layer = 0
                dp_code_map_sha256: str | None = None
                resumed_dp_code_map_sha256: str | None = None

                if use_resume and not (tmp_dir / _QWEN_INITIAL_HIDDEN_NAME).is_file():
                    _atomic_save_torch_fsync(
                        {"sig": resume_sig, "initial_hidden_list": initial_hidden_list},
                        tmp_dir / _QWEN_INITIAL_HIDDEN_NAME,
                    )
                    owned_resume_files.add(_QWEN_INITIAL_HIDDEN_NAME)
                elif use_resume and (tmp_dir / _QWEN_INITIAL_HIDDEN_NAME).is_file():
                    owned_resume_files.add(_QWEN_INITIAL_HIDDEN_NAME)

                if use_resume and resume_state_path.is_file():
                    loaded_r = _load_qwen_resume_checkpoint(tmp_dir, expected_sig=resume_sig, num_layers=num_layers)
                    part_paths = list(loaded_r["part_paths"])
                    part_sha256 = dict(loaded_r["part_sha256"])
                    part_sizes = dict(loaded_r["part_sizes"])
                    sqnr_attn = list(loaded_r["sqnr_attn"])
                    sqnr_mlp = list(loaded_r["sqnr_mlp"])
                    quant_count = int(loaded_r["quant_count"])
                    start_layer = int(loaded_r["start_layer"])
                    resumed_dp_code_map_sha256 = loaded_r.get("dp_code_map_sha256")
                    owned_resume_files.add(_QWEN_RESUME_STATE_NAME)
                    owned_resume_files.update(loaded_r["owned_files"])
                    for p_loaded in part_paths:
                        owned_resume_files.add(p_loaded.name)
                    hdata = loaded_r["hidden_data"]
                    if hdata is not None:
                        hidden_list = list(hdata["hidden_list"])
                        ref_hidden_list = list(hdata["ref_hidden_list"])
                        bf16_hs_m3 = list(hdata.get("bf16_hs_m3", []))
                        quant_hs_m3 = list(hdata.get("quant_hs_m3", []))
                        quant_hs_m3_pos = list(hdata.get("quant_hs_m3_pos", []))
                        if "unseen_hidden_bf16" in hdata:
                            unseen_hidden_bf16 = list(hdata["unseen_hidden_bf16"])
                            unseen_hidden_quant = list(hdata["unseen_hidden_quant"])
                            unseen_bf16_m3 = list(hdata.get("unseen_bf16_m3", []))
                            unseen_quant_m3 = list(hdata.get("unseen_quant_m3", []))
                    logging.info("Resuming Qwen3.5-27B FITQ2 from layer %02d/%02d via %s", start_layer + 1, num_layers, tmp_dir)
                else:
                    # Save non-layer tensors (embed_tokens, norm, and optional visual.*)
                    non_layer_out: dict[str, torch.Tensor] = {}
                    by_shard: dict[str, list[str]] = defaultdict(list)
                    for k, sh in wmap.items():
                        if k.startswith(layer_prefix) or k.startswith("lm_head.") or k.startswith("mtp."):
                            continue
                        if k.startswith("model.visual.") and not args.keep_visual:
                            continue
                        by_shard[sh].append(k)
                    for sh, ks in by_shard.items():
                        with safe_open(str(args.source / sh), framework="pt", device="cpu") as fh:
                            for k in ks:
                                non_layer_out[k] = fh.get_tensor(k)
                    p_non_sha = _atomic_save_safetensors_fsync(non_layer_out, p_non)
                    part_paths.append(p_non)
                    part_sha256[p_non.name] = p_non_sha
                    part_sizes[p_non.name] = int(p_non.stat().st_size)
                    owned_resume_files.add(p_non.name)
                    del non_layer_out

                t_q0 = time.perf_counter()

                # Check layer.forward signature once for causal_mask / attention_mask kwargs
                layer0_sig = inspect.signature(model.layers[0].forward).parameters

                def _run_layer(layer_m, hs_cpu, pos_emb_cpu, pos_ids_cpu, amask_cpu):
                    hs_g = hs_cpu.to(dev)
                    pe_g = (pos_emb_cpu[0].to(dev), pos_emb_cpu[1].to(dev))
                    kw: dict[str, Any] = {"position_embeddings": pe_g}
                    if "position_ids" in layer0_sig:
                        kw["position_ids"] = pos_ids_cpu.to(dev)
                    if "attention_mask" in layer0_sig:
                        kw["attention_mask"] = None  # single-sample unpadded causal sequence!
                    out = layer_m(hs_g, **kw)
                    return (out[0] if isinstance(out, tuple) else out).detach().cpu()

                # Enumerate the exact expected set of quantizable linear keys and parameter counts across all layers
                # so cached/solved DP code maps can NEVER omit a linear or violate the requested BPW budget!
                expected_quant_keys: set[str] = set()
                expected_param_counts: dict[str, int] = {}
                for l_idx_e in range(num_layers):
                    pref_e = f"{layer_prefix}{l_idx_e}."
                    for local_k_e, tensor_e in model.layers[l_idx_e].state_dict().items():
                        full_k_e = pref_e + local_k_e
                        if (
                            _select_qwen35_code(
                                full_k_e,
                                tuple(tensor_e.shape),
                                layer_prefix=layer_prefix,
                                num_layers=num_layers,
                                attn_code=attn_code,
                                mlp_code=mlp_code,
                                protect_edges=protect_edges,
                            )
                            is not None
                        ):
                            expected_quant_keys.add(full_k_e)
                            expected_param_counts[full_k_e] = int(tensor_e.numel())

                # Optional Pass 1 (when --target-bpw is specified): fast 2-point Hessian sensitivity probe + exact DP solve!
                dp_code_map: dict[str, str] | None = None
                dp_summary: dict[str, Any] | None = None
                probe_cache_path = tmp_dir / _QWEN_PROBE_CACHE_NAME
                if use_target_bpw:
                    min_c_eff = args.min_code or ("fq2" if float(args.target_bpw) >= 2.5 else "fq1")
                    allowed_codes_expected = [
                        c for c in FULL_V2_BUDGET_CODES
                        if interop.spec._spec(c).bits >= interop.spec._spec(min_c_eff).bits - 1e-6
                    ]
                    if use_resume and probe_cache_path.exists():
                        pdoc = _read_qwen_json_nofollow(probe_cache_path)
                        if pdoc.get("sig") == resume_sig:
                            exp_cm_sha = pdoc.get("code_map_sha256")
                            if not isinstance(exp_cm_sha, str) or not exp_cm_sha:
                                raise ValueError(
                                    f"Cached Qwen3.5 probe map {probe_cache_path} missing required code_map_sha256"
                                )
                            if start_layer > 0:
                                if not isinstance(resumed_dp_code_map_sha256, str) or not resumed_dp_code_map_sha256:
                                    raise ValueError(
                                        "Qwen3.5 resume_state.json missing required dp_code_map_sha256 for --target-bpw resume"
                                    )
                                if exp_cm_sha != resumed_dp_code_map_sha256:
                                    raise ValueError(
                                        f"Qwen3.5 cached DP code_map digest ({exp_cm_sha}) disagrees with committed "
                                        f"resume_state.json dp_code_map_sha256 ({resumed_dp_code_map_sha256}); refusing substituted code_map"
                                    )
                            dp_code_map = _validate_qwen_dp_code_map(
                                pdoc.get("code_map"),
                                expected_quant_keys,
                                interop=interop,
                                expected_sha256=(resumed_dp_code_map_sha256 if start_layer > 0 else exp_cm_sha),
                                allowed_codes=allowed_codes_expected,
                                param_counts=expected_param_counts,
                                target_bpw=float(args.target_bpw),
                            )
                            dp_code_map_sha256 = _code_map_digest(dp_code_map)
                            dp_summary = dict(pdoc.get("dp_summary", {}))
                            owned_resume_files.add(_QWEN_PROBE_CACHE_NAME)
                            logging.info("Loaded verified Qwen3.5 DP code_map (%d linears) from %s", len(dp_code_map), probe_cache_path)

                    if dp_code_map is None and start_layer > 0:
                        raise FileNotFoundError(
                            f"Cannot resume --target-bpw quantization at layer {start_layer} without matching cached DP code_map "
                            f"at {probe_cache_path}; pass a fresh --resume-dir."
                        )

                    if dp_code_map is None:
                        t_p0 = time.perf_counter()
                        logging.info(
                            "=== Pass 1/2: 2-point Hessian sensitivity probing across %d Qwen3.5 layers (low=%s, high=%s, beam=%d) ===",
                            num_layers, args.probe_low_code, args.probe_high_code, int(args.probe_beam),
                        )
                        # ALWAYS start Pass 1 from preserved layer-0 `initial_hidden_list` (NEVER restored intermediate states)!
                        probe_hidden = [h.clone() for h in initial_hidden_list]
                        layer_stats: dict[str, dict[str, Any]] = {}
                        for l_idx in range(num_layers):
                            lt_p = time.perf_counter()
                            layer_m = model.layers[l_idx].to(dev)
                            prefix = f"{layer_prefix}{l_idx}."
                            layer_sd = layer_m.state_dict()
                            cand_mods: list[str] = []
                            for local_k, tensor in layer_sd.items():
                                full_k = prefix + local_k
                                if (
                                    _select_qwen35_code(
                                        full_k,
                                        tuple(tensor.shape),
                                        layer_prefix=layer_prefix,
                                        num_layers=num_layers,
                                        attn_code="fq4",
                                        mlp_code="fq4",
                                        protect_edges=protect_edges,
                                    )
                                    is not None
                                ):
                                    cand_mods.append(local_k[: -len(".weight")])

                            if cand_mods:
                                h_sums_p: dict[str, torch.Tensor] = {}
                                n_toks_p: dict[str, int] = defaultdict(int)
                                hooks_p = []
                                for mod_name in cand_mods:
                                    mod = layer_m.get_submodule(mod_name)
                                    k_in = int(mod.weight.shape[1])
                                    h_sums_p[mod_name] = torch.zeros((k_in, k_in), dtype=torch.float64)

                                    def _mkp(mn: str):
                                        def _hk(_m, inputs):
                                            x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                                            h_sums_p[mn].add_(_syrk_f64_cpu(x2d, device=dev))
                                            n_toks_p[mn] += int(x2d.shape[0])
                                        return _hk

                                    hooks_p.append(mod.register_forward_pre_hook(_mkp(mod_name)))
                                next_probe_h = []
                                try:
                                    for hs_c, pe_c, pi_c, am_c in zip(probe_hidden, pos_emb_list, pos_ids_list, attn_masks_list):
                                        next_probe_h.append(_run_layer(layer_m, hs_c, pe_c, pi_c, am_c))
                                finally:
                                    for hk in hooks_p:
                                        hk.remove()
                                probe_hidden = next_probe_h

                                for mod_name in cand_mods:
                                    mod = layer_m.get_submodule(mod_name)
                                    w_full = mod.weight.detach()
                                    n_full, k_full = int(w_full.shape[0]), int(w_full.shape[1])
                                    max_r = max(16, (int(args.probe_max_rows) // 16) * 16)
                                    if n_full > max_r:
                                        row_idx = torch.linspace(0, n_full - 1, steps=max_r, device=w_full.device).long()
                                        w_probe = w_full.index_select(0, row_idx).contiguous()
                                    else:
                                        w_probe = w_full
                                    h_mat = h_sums_p[mod_name] / float(max(1, n_toks_p[mod_name]))
                                    rec = probe_core_linear_sensitivity(
                                        w_probe,
                                        hessian=h_mat,
                                        low_code=args.probe_low_code,
                                        high_code=args.probe_high_code,
                                        rot_in_max=int(args.rot_in_max),
                                        beam=int(args.probe_beam),
                                        device=dev,
                                        interop=interop,
                                    )
                                    # Restore exact full matrix shape & numel so DP solver accounts for exact full-layer byte budget!
                                    rec["shape"] = [n_full, k_full]
                                    rec["numel"] = int(n_full * k_full)
                                    layer_stats[f"{prefix}{mod_name}.weight"] = rec
                                    del h_mat, w_probe
                                del h_sums_p
                            else:
                                probe_hidden = [
                                    _run_layer(layer_m, hs_c, pe_c, pi_c, am_c)
                                    for hs_c, pe_c, pi_c, am_c in zip(probe_hidden, pos_emb_list, pos_ids_list, attn_masks_list)
                                ]
                            layer_m.to("cpu")
                            torch.cuda.empty_cache()
                            if (l_idx + 1) % 8 == 0 or l_idx in (0, 1, num_layers - 1):
                                logging.info(
                                    "  [Probe] Layer %02d/%02d done in %.1fs (elapsed %.1fm, probed=%d linears)",
                                    l_idx + 1, num_layers, time.perf_counter() - lt_p, (time.perf_counter() - t_p0) / 60.0, len(layer_stats),
                                )
                        del probe_hidden
                        gc.collect()

                        min_code = args.min_code if args.min_code is not None else ("fq2" if float(args.target_bpw) >= 2.5 else "fq1")
                        if min_code not in FULL_V2_BUDGET_CODES:
                            raise ValueError(f"Unsupported --min-code {min_code!r}; expected one of {FULL_V2_BUDGET_CODES}")
                        min_idx = FULL_V2_BUDGET_CODES.index(min_code)
                        allowed_codes = FULL_V2_BUDGET_CODES[min_idx:]
                        dp_code_map, dp_summary = solve_magi2_fitq2_code_map(
                            layer_stats,
                            target_bpw=float(args.target_bpw),
                            allowed_codes=allowed_codes,
                            strict_cap=True,
                            interop=interop,
                        )
                        dp_code_map = _validate_qwen_dp_code_map(
                            dp_code_map,
                            expected_quant_keys,
                            interop=interop,
                            allowed_codes=allowed_codes,
                            param_counts=expected_param_counts,
                            target_bpw=float(args.target_bpw),
                        )
                        dp_code_map_sha256 = _code_map_digest(dp_code_map)
                        code_hist: dict[str, int] = defaultdict(int)
                        for c_val in dp_code_map.values():
                            code_hist[c_val] += 1
                        logging.info(
                            "=== Pass 1/2 DP Solve done in %.1fm | target_bpw=%.3f | summary=%s | code_hist=%s ===",
                            (time.perf_counter() - t_p0) / 60.0,
                            float(args.target_bpw),
                            json.dumps(dp_summary),
                            json.dumps(dict(sorted(code_hist.items()))),
                        )
                        if use_resume:
                            _atomic_write_json_fsync(
                                {
                                    "sig": resume_sig,
                                    "code_map": dp_code_map,
                                    "code_map_sha256": _code_map_digest(dp_code_map),
                                    "dp_summary": dp_summary,
                                    "code_hist": dict(sorted(code_hist.items())),
                                },
                                probe_cache_path,
                            )
                            owned_resume_files.add(_QWEN_PROBE_CACHE_NAME)

                t_q0 = time.perf_counter()
                for l_idx in range(start_layer, num_layers):
                    lt0 = time.perf_counter()
                    layer_m = model.layers[l_idx].to(dev)
                    prefix = f"{layer_prefix}{l_idx}."
                    layer_sd = layer_m.state_dict()
                    layer_out: dict[str, torch.Tensor] = {}

                    # Determine which linears in this layer are quantized
                    quant_mods: dict[str, str] = {}
                    for local_k, tensor in layer_sd.items():
                        full_k = prefix + local_k
                        if dp_code_map is not None:
                            if full_k in expected_quant_keys:
                                if full_k not in dp_code_map:
                                    raise ValueError(
                                        f"Qwen3.5 DP code_map missing expected quantizable linear {full_k!r}; refusing silent dense fallback"
                                    )
                                code = dp_code_map[full_k]
                            else:
                                code = None
                        else:
                            code = _select_qwen35_code(
                                full_k, tuple(tensor.shape), layer_prefix=layer_prefix, num_layers=num_layers,
                                attn_code=attn_code, mlp_code=mlp_code, protect_edges=protect_edges,
                            )
                        if code is None:
                            layer_out[full_k] = tensor.detach().cpu()
                        else:
                            quant_mods[local_k[: -len(".weight")]] = code

                    # Advance live BF16 reference trajectory (in-calib + held-out UNSEEN) BEFORE quantizing layer_m!
                    ref_next: list[torch.Tensor] = []
                    for r_i in range(n_live_ref):
                        ref_next.append(_run_layer(layer_m, ref_hidden_list[r_i], pos_emb_list[r_i], pos_ids_list[r_i], attn_masks_list[r_i]))
                    ref_hidden_list = ref_next
                    unseen_bf16_next: list[torch.Tensor] = []
                    for u_i in range(len(unseen_hidden_bf16)):
                        unseen_bf16_next.append(_run_layer(layer_m, unseen_hidden_bf16[u_i], unseen_pos_emb[u_i], unseen_pos_ids[u_i], unseen_amasks[u_i]))
                    unseen_hidden_bf16 = unseen_bf16_next
                    if l_idx == target_m3_layer:
                        bf16_hs_m3 = [h[0].detach().cpu().float() for h in ref_hidden_list]
                        unseen_bf16_m3 = [h[0].detach().cpu().float() for h in unseen_hidden_bf16]

                    if quant_mods:
                        # Capture inputs to every quantized linear inside this layer in ONE forward pass!
                        h_sums: dict[str, torch.Tensor] = {}
                        n_toks: dict[str, int] = defaultdict(int)
                        hooks = []
                        for mod_name in quant_mods:
                            mod = layer_m.get_submodule(mod_name)
                            k_in = int(mod.weight.shape[1])
                            h_sums[mod_name] = torch.zeros((k_in, k_in), dtype=torch.float64)

                            def _mk(mn: str):
                                def _hk(_m, inputs):
                                    x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                                    h_sums[mn].add_(_syrk_f64_cpu(x2d, device=dev))
                                    n_toks[mn] += int(x2d.shape[0])
                                return _hk

                            hooks.append(mod.register_forward_pre_hook(_mk(mod_name)))
                        try:
                            for hs_c, pe_c, pi_c, am_c in zip(hidden_list, pos_emb_list, pos_ids_list, attn_masks_list):
                                _ = _run_layer(layer_m, hs_c, pe_c, pi_c, am_c)
                        finally:
                            for hk in hooks:
                                hk.remove()

                        # Quantize each selected linear with Block LDLQ & replace layer_m weight with dequantized FITQ2 weight
                        # so next layer receives TRUE Sequential LDLQ activations!
                        for mod_name, code in quant_mods.items():
                            if n_toks[mod_name] <= 0:
                                raise RuntimeError(
                                    f"Calibration hook for layer {l_idx} module {mod_name!r} captured 0 tokens; aborting."
                                )
                            mod = layer_m.get_submodule(mod_name)
                            w = mod.weight.detach()
                            n_out, k_in = int(w.shape[0]), int(w.shape[1])
                            rot_in = select_rot_in(k_in, args.rot_in_max)
                            h_mat = h_sums[mod_name] / float(n_toks[mod_name])
                            q = interop.encoder.quantize_matrix(
                                w,
                                code,
                                H=h_mat,
                                C=None,
                                rot_in=rot_in,
                                rot_out=1,
                                beam=beam,
                                starts=1,
                                damp=0.01,
                                compute_device=dev,
                                output_device="cpu",
                            )
                            full_base = prefix + mod_name
                            streams_i32 = q.streams.view(torch.int32) if q.streams.dtype == torch.uint32 else q.streams
                            layer_out[f"{full_base}.weight"] = streams_i32
                            layer_out[f"{full_base}.weight_scale"] = q.s_row.float()
                            if q.sign_in is not None:
                                layer_out[f"{full_base}.weight_sign_in"] = q.sign_in.view(torch.int32)
                            layer_out[f"{full_base}.comfy_quant"] = _encode_json_u8({
                                "format": "fitq2",
                                "version": "2.0",
                                "code": q.code,
                                "unit": float(q.unit),
                                "rot_in": int(q.rot_in),
                                "rot_out": int(q.rot_out),
                            })
                            # Replace live weight with exact FITQ2 reconstructed weight for sequential propagation + final cosine eval!
                            mod.weight.copy_(_dequant_fitq2_to_bf16(q, n_out, k_in, interop, dev))
                            quant_count += 1
                            if mod_name.startswith("mlp.") or ".mlp." in mod_name:
                                sqnr_mlp.append(float(q.sqnr_db))
                            else:
                                sqnr_attn.append(float(q.sqnr_db))
                            del h_mat, q
                        del h_sums

                    # Propagate quantized activations to layer l_idx + 1 (in-calib + held-out UNSEEN)!
                    next_hidden = []
                    for hs_c, pe_c, pi_c, am_c in zip(hidden_list, pos_emb_list, pos_ids_list, attn_masks_list):
                        next_hidden.append(_run_layer(layer_m, hs_c, pe_c, pi_c, am_c))
                    hidden_list = next_hidden
                    next_unseen_q = []
                    for u_i in range(len(unseen_hidden_quant)):
                        next_unseen_q.append(_run_layer(layer_m, unseen_hidden_quant[u_i], unseen_pos_emb[u_i], unseen_pos_ids[u_i], unseen_amasks[u_i]))
                    unseen_hidden_quant = next_unseen_q
                    if l_idx == target_m3_layer:
                        quant_hs_m3 = [h[0].detach().cpu().float() for h in hidden_list[:n_live_ref]]
                        quant_hs_m3_pos = [hidden_list[idx][0].detach().cpu().float() for idx in plain_pos_idxs]
                        unseen_quant_m3 = [h[0].detach().cpu().float() for h in unseen_hidden_quant]

                    p_layer = tmp_dir / f"part_layer_{l_idx:02d}.safetensors"
                    p_layer_sha = _atomic_save_safetensors_fsync(layer_out, p_layer)
                    part_paths.append(p_layer)
                    part_sha256[p_layer.name] = p_layer_sha
                    part_sizes[p_layer.name] = int(p_layer.stat().st_size)
                    owned_resume_files.add(p_layer.name)
                    layer_m.to("cpu")
                    del layer_out
                    torch.cuda.empty_cache()

                    if use_resume:
                        owned_resume_files.add(_QWEN_RESUME_STATE_NAME)
                        _save_qwen_resume_checkpoint(
                            tmp_dir,
                            layer_idx=l_idx,
                            resume_sig=resume_sig,
                            hidden_payload={
                                "hidden_list": hidden_list,
                                "ref_hidden_list": ref_hidden_list,
                                "bf16_hs_m3": bf16_hs_m3,
                                "quant_hs_m3": quant_hs_m3,
                                "quant_hs_m3_pos": quant_hs_m3_pos,
                                "unseen_hidden_bf16": unseen_hidden_bf16,
                                "unseen_hidden_quant": unseen_hidden_quant,
                                "unseen_bf16_m3": unseen_bf16_m3,
                                "unseen_quant_m3": unseen_quant_m3,
                            },
                            sqnr_attn=sqnr_attn,
                            sqnr_mlp=sqnr_mlp,
                            quant_count=quant_count,
                            owned_files=owned_resume_files,
                            part_sha256=part_sha256,
                            part_sizes=part_sizes,
                            dp_code_map_sha256=dp_code_map_sha256,
                        )

                    dt = time.perf_counter() - lt0
                    el = time.perf_counter() - t_q0
                    eta = (el / (l_idx + 1)) * (num_layers - l_idx - 1)
                    if (l_idx + 1) % 4 == 0 or l_idx in (0, 1, num_layers - 1):
                        logging.info(
                            "Qwen3.5 Layer %02d/%02d done in %.1fs (elapsed %.1fm, ETA %.1fm) | avg SQNR attn=%.2fdB mlp=%.2fdB",
                            l_idx + 1, num_layers, dt, el / 60.0, eta / 60.0,
                            sum(sqnr_attn) / max(1, len(sqnr_attn)), sum(sqnr_mlp) / max(1, len(sqnr_mlp)),
                        )

                # Apply final RMSNorm to quantized & BF16 reference hidden states and report exact parity
                # for BOTH MAGI-2's official `hidden_states[-3]` (layer num_layers-3) and `last_hidden_state`!
                norm_m = model.norm.to(dev)
                q_final_live = [norm_m(h.to(dev))[0].detach().cpu().float() for h in hidden_list[:n_live_ref]]
                bf16_final_live = [norm_m(h.to(dev))[0].detach().cpu().float() for h in ref_hidden_list]
                unseen_q_final = [norm_m(h.to(dev))[0].detach().cpu().float() for h in unseen_hidden_quant]
                unseen_bf16_final = [norm_m(h.to(dev))[0].detach().cpu().float() for h in unseen_hidden_bf16]
                model.norm.to("cpu")

                cosine_report: dict[str, Any] = {
                    "in_calib_hidden_states_m3": _compute_parity_metrics(bf16_hs_m3, quant_hs_m3, label="in_calib_hidden_states_m3"),
                    "in_calib_last_hidden_state": _compute_parity_metrics(bf16_final_live, q_final_live, label="in_calib_last_hidden_state"),
                    "unseen_hidden_states_m3": _compute_parity_metrics(unseen_bf16_m3, unseen_quant_m3, label="unseen_hidden_states_m3"),
                    "unseen_last_hidden_state": _compute_parity_metrics(unseen_bf16_final, unseen_q_final, label="unseen_last_hidden_state"),
                }
                logging.info("Live BF16 vs FITQ2 Qwen3.5-27B parity: %s", json.dumps(cosine_report))

                if args.verify_ref_cache is not None:
                    if not args.verify_ref_cache.is_file():
                        raise FileNotFoundError(f"--verify-ref-cache file not found: {args.verify_ref_cache}")
                    # Exact layer-aligned external cache check: compare quantized `hidden_states[-3]` vs `ref_cache['text_feat']` (`hidden_states[-3]`)!
                    cosine_report["external_ref_cache"] = _compare_external_ref_cache(
                        args.verify_ref_cache,
                        quant_hs_m3_pos,
                        expected_prompts=CALIB_PROMPTS,
                    )

                # Merge parts into a STAGED temp .safetensors file and verify live fitq_linear BEFORE publishing or cleaning up resume!
                meta_doc = {
                    "format": "fitq2",
                    "model": "Qwen3.5-27B-MAGI2",
                    "mode": f"target_bpw_{float(args.target_bpw):.2f}" if use_target_bpw else f"preset_{args.preset}",
                    "ldlq": "sequential",
                }
                if use_target_bpw:
                    meta_doc["target_bpw"] = f"{float(args.target_bpw):.4f}"
                else:
                    meta_doc["preset"] = args.preset
                    meta_doc["attn_code"] = attn_code
                    meta_doc["mlp_code"] = mlp_code
                staged_out_path = _merge_safetensors_streaming(part_paths, args.out, metadata=meta_doc, atomic_replace=False)

                if args.verify_saved:
                    saved_verify = _verify_saved_qwen_safetensors(
                        staged_out_path,
                        interop=interop,
                        device=dev,
                        min_roundtrip_cosine=float(args.min_roundtrip_cosine),
                        expect_quantized=True,
                    )
                    logging.info("Pre-publish staged .safetensors live fitq_linear roundtrip verification PASSED: %s", json.dumps(saved_verify))

                # Re-validate destination & report no-clobber, then publish checkpoint atomically!
                _validate_qwen_out_path(args.source, args.out, overwrite=bool(args.overwrite))
                if report_path.is_symlink():
                    raise ValueError(f"Refusing to overwrite symlink report path: {report_path}")
                if report_path.exists() and not args.overwrite:
                    raise FileExistsError(
                        f"Report path {report_path} already exists; pass --overwrite to replace."
                    )
                _publish_temp_file_atomic(staged_out_path, args.out, overwrite=bool(args.overwrite))
                staged_out_path = None
                published_out_sha = sha256_file(args.out)

                size_gb = args.out.stat().st_size / (1024 ** 3)
                code_hist_final: dict[str, int] = defaultdict(int)
                if dp_code_map is not None:
                    for c_val in dp_code_map.values():
                        code_hist_final[c_val] += 1
                summary = {
                    "out": str(args.out),
                    "size_gb": round(size_gb, 2),
                    "mode": f"target_bpw_{float(args.target_bpw):.2f}" if use_target_bpw else f"preset_{args.preset}",
                    "target_bpw": None if args.target_bpw is None else float(args.target_bpw),
                    "preset": None if use_target_bpw else args.preset,
                    "attn_code": None if use_target_bpw else attn_code,
                    "mlp_code": None if use_target_bpw else mlp_code,
                    "dp_summary": dp_summary,
                    "dp_code_hist": dict(sorted(code_hist_final.items())) if dp_code_map is not None else None,
                    "quantized_linears": quant_count,
                    "mean_sqnr_attn_db": round(sum(sqnr_attn) / max(1, len(sqnr_attn)), 2),
                    "mean_sqnr_mlp_db": round(sum(sqnr_mlp) / max(1, len(sqnr_mlp)), 2),
                    "elapsed_seconds": round(time.perf_counter() - t_q0, 1),
                    "bf16_parity": cosine_report,
                    "saved_roundtrip_verify": saved_verify,
                }
                if use_resume:
                    owned_resume_files.add(_QWEN_RESUME_STATE_NAME)
                    _atomic_write_json_fsync(
                        {
                            "phase": "published_out",
                            "sig": resume_sig,
                            "published_out_sha256": published_out_sha,
                            "summary": summary,
                            "owned_files": sorted(owned_resume_files),
                        },
                        resume_state_path,
                    )
                # Write report atomically respecting --overwrite BEFORE cleaning up resume_dir!
                _atomic_write_json_fsync(summary, report_path, overwrite=bool(args.overwrite))
                completed_ok = True
            except _QwenResumeAlreadyPublished:
                pass
            finally:
                if staged_out_path is not None:
                    staged_out_path.unlink(missing_ok=True)
                if completed_ok or not use_resume:
                    _cleanup_qwen_resume_dir(tmp_dir, sorted(owned_resume_files))
                else:
                    logging.info("Preserved Qwen3.5 intermediate resume directory at %s; re-run with --resume.", tmp_dir)
        finally:
            _release_qwen_resume_lock(qwen_resume_lock_fd)
    finally:
        release_checkpoint_lock(out_lock_fd)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
