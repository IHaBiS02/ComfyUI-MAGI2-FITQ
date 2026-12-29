# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Layer-sharded FITQ 2.0 checkpoint format (`core.safetensors` + `moe_layer_XX.safetensors`)."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Mapping, Optional

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes, save_file
import torch

from ..config import Magi2Config, config_from_dict, require_strict_int
from ..fitq_interop import get_fitq_interop
from ..kernels.fitq2_moe_bank import Fitq2HeadWeights

MANIFEST_NAME = "magi2_fitq_manifest.json"
CORE_SHARD_NAME = "core.safetensors"
FORMAT_VERSION = "magi2-fitq2-v1"


def moe_shard_name(layer_idx: int) -> str:
    return f"moe_layer_{int(layer_idx):02d}.safetensors"


def _safe_shard_path(base_dir: Path, filename: str) -> Path:
    """Resolve `filename` strictly as a direct child of `base_dir` (prevents path traversal)."""
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid shard filename: {filename!r}")
    p = Path(filename)
    if p.is_absolute() or p.name != filename or filename in (".", "..") or "/" in filename or "\\" in filename:
        raise ValueError(f"Unsafe shard filename (must be a plain basename): {filename!r}")
    resolved_base = base_dir.resolve()
    resolved_file = (resolved_base / filename).resolve()
    if resolved_file.parent != resolved_base:
        raise ValueError(f"Shard path escapes checkpoint directory: {filename!r}")
    return base_dir / filename


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_fd(fd: int, chunk_bytes: int = 1 << 23) -> str:
    """Hash a pinned open file descriptor via `os.pread` (does not perturb fd offset)."""
    h = hashlib.sha256()
    size = os.fstat(fd).st_size
    offset = 0
    while offset < size:
        chunk = os.pread(fd, min(chunk_bytes, size - offset), offset)
        if not chunk:
            break
        h.update(chunk)
        offset += len(chunk)
    return h.hexdigest()


def read_fd_bytes(fd: int, *, max_bytes: int = 16 << 20) -> bytes:
    """Read a small regular file descriptor via `os.pread` without perturbing fd offset."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Pinned fd={fd} is not a regular file")
    size = int(st.st_size)
    if size > max_bytes:
        raise ValueError(f"Pinned metadata file fd={fd} exceeds limit ({size} > {max_bytes} bytes)")
    buf = bytearray(size)
    mv = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = os.pread(fd, min(1 << 20, size - offset), offset)
        if not chunk:
            raise EOFError(f"Unexpected short read on fd={fd}: read {offset} of {size} bytes")
        mv[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return bytes(buf)


def acquire_checkpoint_lock(checkpoint_dir: Path, *, exclusive: bool) -> Optional[int]:
    """Acquire non-blocking exclusive (writer) or shared (reader) OS lock on `.{name}.publish.lock`.

    Keeps a stable regular lockfile inode (never unlinked on release) so concurrent readers and
    writers synchronize cleanly without open-before-lock inode races.
    """
    lock_path = checkpoint_dir.parent / f".{checkpoint_dir.name}.publish.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing to use symlink lock path: {lock_path}")
    if sys.platform == "win32":
        if not exclusive:
            return None
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Lock path is not a regular file: {lock_path}")
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except BaseException as exc:
            os.close(fd)
            if isinstance(exc, OSError):
                raise BlockingIOError(
                    f"Another MAGI2-FITQ process holds the publication lock for {checkpoint_dir} ({lock_path})"
                ) from exc
            raise
        return fd

    import fcntl

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if exclusive:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
    else:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | nofollow, 0o600)
        except OSError as exc:
            if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise
            # Read-only filesystem fallback: lock existing lockfile if present, else rely on pinned fds.
            try:
                fd = os.open(str(lock_path), os.O_RDONLY | nofollow)
            except OSError:
                return None

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Lock path is not a regular file: {lock_path}")
        mode = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
        fcntl.flock(fd, mode)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError):
            role = "exclusive publication" if exclusive else "shared reader"
            raise BlockingIOError(
                f"Unable to acquire {role} lock for {checkpoint_dir} ({lock_path}): "
                "another MAGI2-FITQ reader or writer is active on this checkpoint"
            ) from exc
        raise
    return fd


def release_checkpoint_lock(fd: Optional[int]) -> None:
    """Release OS lock by closing the descriptor WITHOUT unlinking the stable lockfile inode."""
    if fd is None:
        return
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _encode_json_u8(obj: dict[str, Any]) -> torch.Tensor:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _decode_json_u8(tensor: torch.Tensor) -> dict[str, Any]:
    return json.loads(bytes(tensor.detach().cpu().to(torch.uint8).tolist()).decode("utf-8"))


def write_moe_layer_shard(
    out_dir: str | Path,
    layer_idx: int,
    heads: list[Fitq2HeadWeights],
    *,
    num_experts: int,
    d_head: int,
    d_expert: int,
) -> dict[str, Any]:
    """Write all `H` heads' FITQ 2.0 3D banks for one MoE layer into `moe_layer_{L:02d}.safetensors`."""
    out_path = Path(out_dir) / moe_shard_name(layer_idx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}

    for h_idx, hw in enumerate(heads):
        p = f"block.layers.{layer_idx}.mlp.heads.{h_idx}"
        tensors[f"{p}.w13.streams"] = hw.w13_streams.detach().cpu().contiguous()
        tensors[f"{p}.w13.s_row"] = hw.w13_s_row.detach().cpu().to(torch.float32).contiguous()
        if hw.w13_sign_in is not None:
            tensors[f"{p}.w13.sign_in"] = hw.w13_sign_in.detach().cpu().to(torch.int32).contiguous()
        tensors[f"{p}.w13.comfy_quant"] = _encode_json_u8({
            "format": "fitq2",
            "version": "2.0",
            "kind": "mhl_moe_bank",
            "code": hw.code_w13,
            "unit": float(hw.unit_w13),
            "rot_in": int(hw.rot_in_w13),
            "rot_out": 1,
            "num_experts": int(num_experts),
            "out_features": int(2 * d_expert),
            "in_features": int(d_head),
        })

        tensors[f"{p}.w2.streams"] = hw.w2_streams.detach().cpu().contiguous()
        tensors[f"{p}.w2.s_row"] = hw.w2_s_row.detach().cpu().to(torch.float32).contiguous()
        if hw.w2_sign_in is not None:
            tensors[f"{p}.w2.sign_in"] = hw.w2_sign_in.detach().cpu().to(torch.int32).contiguous()
        tensors[f"{p}.w2.comfy_quant"] = _encode_json_u8({
            "format": "fitq2",
            "version": "2.0",
            "kind": "mhl_moe_bank",
            "code": hw.code_w2,
            "unit": float(hw.unit_w2),
            "rot_in": int(hw.rot_in_w2),
            "rot_out": 1,
            "num_experts": int(num_experts),
            "out_features": int(d_head),
            "in_features": int(d_expert),
        })

    tmp_path = out_path.with_suffix(".safetensors.tmp")
    try:
        save_file(
            tensors,
            str(tmp_path),
            metadata={
                "format": FORMAT_VERSION,
                "layer_idx": str(layer_idx),
                "num_heads": str(len(heads)),
            },
        )
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return {
        "layer_idx": int(layer_idx),
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
        "num_heads": len(heads),
        "code_w13": heads[0].code_w13 if heads else None,
        "code_w2": heads[0].code_w2 if heads else None,
    }


def _is_power_of_2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def validate_moe_bank_entry(
    label: str,
    conf: dict[str, Any],
    *,
    stream_dtype: str,
    stream_shape: tuple[int, ...],
    s_row: torch.Tensor,
    sign_in_meta: Optional[tuple[str, tuple[int, ...]]],
    interop: Any = None,
    expected_num_experts: Optional[int] = None,
    expected_out_features: Optional[int] = None,
    expected_in_features: Optional[int] = None,
) -> tuple[str, float, int, int, int, int]:
    """Shared strict FITQ2 3D MoE bank validator executed identically by BOTH staging and runtime loading."""
    interop = interop or get_fitq_interop()
    if conf.get("format") != "fitq2" or conf.get("kind") != "mhl_moe_bank":
        raise ValueError(f"Invalid FITQ2 MoE bank metadata at {label}: {conf!r}")
    code = str(conf.get("code", ""))
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"Unsupported FITQ2 code at {label}: {code!r}")
    raw_unit = conf.get("unit", 0.0)
    if isinstance(raw_unit, bool) or not isinstance(raw_unit, (int, float)):
        raise ValueError(f"Invalid unit type at {label}: {raw_unit!r}")
    unit = float(raw_unit)
    if not math.isfinite(unit) or unit <= 0.0:
        raise ValueError(f"Invalid non-positive/non-finite unit at {label}: {unit!r}")
    rot_in = require_strict_int(conf.get("rot_in"), f"{label}.rot_in")
    rot_out = require_strict_int(conf.get("rot_out", 1), f"{label}.rot_out")
    e_exp = require_strict_int(conf.get("num_experts"), f"{label}.num_experts")
    n_exp = require_strict_int(conf.get("out_features"), f"{label}.out_features")
    k_exp = require_strict_int(conf.get("in_features"), f"{label}.in_features")
    if e_exp <= 0 or n_exp <= 0 or k_exp <= 0 or (n_exp % 16) != 0 or (k_exp % 16) != 0:
        raise ValueError(
            f"Corrupt {label} tile dimensions (must be positive multiples of 16): E={e_exp}, N={n_exp}, K={k_exp}"
        )
    if rot_out != 1 or not _is_power_of_2(rot_in) or rot_in > 4096 or (k_exp % rot_in) != 0:
        raise ValueError(f"Invalid rotation at {label}: rot_in={rot_in}, rot_out={rot_out} for K={k_exp}")
    if expected_num_experts is not None and e_exp != expected_num_experts:
        raise ValueError(f"{label}: num_experts {e_exp} != configured {expected_num_experts}")
    if expected_out_features is not None and n_exp != expected_out_features:
        raise ValueError(f"{label}: out_features {n_exp} != configured {expected_out_features}")
    if expected_in_features is not None and k_exp != expected_in_features:
        raise ValueError(f"{label}: in_features {k_exp} != configured {expected_in_features}")

    spec = interop.spec._spec(code)
    expected_words = (k_exp // 16) * int(spec.W)
    if stream_dtype not in ("I32", "U32"):
        raise ValueError(f"Corrupt {label}.streams dtype {stream_dtype} != I32/U32")
    if len(stream_shape) != 3 or tuple(stream_shape) != (e_exp, n_exp // 16, expected_words):
        raise ValueError(
            f"Corrupt {label}.streams shape {tuple(stream_shape)} != {(e_exp, n_exp // 16, expected_words)}"
        )
    if s_row.dtype != torch.float32 or s_row.ndim != 2 or tuple(s_row.shape) != (e_exp, n_exp):
        raise ValueError(
            f"Corrupt {label}.s_row dtype/shape {s_row.dtype} {tuple(s_row.shape)} != float32 {(e_exp, n_exp)}"
        )
    if not torch.isfinite(s_row).all() or bool((s_row <= 0.0).any()):
        raise ValueError(f"Invalid non-finite or non-positive s_row tensor at {label}")

    exp_si = ((k_exp + 31) // 32,)
    if rot_in > 1 and sign_in_meta is None:
        raise ValueError(f"Missing required {label}.sign_in for rot_in={rot_in}")
    if sign_in_meta is not None:
        si_dt, si_shp = sign_in_meta
        if si_dt not in ("I32", "U32") or tuple(si_shp) != exp_si:
            raise ValueError(f"Corrupt {label}.sign_in dtype/shape {si_dt} {si_shp} != I32 {exp_si}")
    return code, unit, rot_in, e_exp, n_exp, k_exp


def _tensor_i32_tag(t: torch.Tensor) -> str:
    if t.dtype == torch.int32:
        return "I32"
    if t.dtype == torch.uint32:
        return "U32"
    return str(t.dtype)


def _parse_heads_from_dict(
    tensors: dict[str, torch.Tensor],
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    heads: list[Fitq2HeadWeights] = []
    interop = get_fitq_interop()
    for h_idx in range(num_heads):
        p = f"block.layers.{layer_idx}.mlp.heads.{h_idx}"
        c13 = _decode_json_u8(tensors[f"{p}.w13.comfy_quant"])
        c2 = _decode_json_u8(tensors[f"{p}.w2.comfy_quant"])
        s13 = tensors[f"{p}.w13.streams"]
        s2 = tensors[f"{p}.w2.streams"]
        r13 = tensors[f"{p}.w13.s_row"]
        r2 = tensors[f"{p}.w2.s_row"]
        si13 = tensors.get(f"{p}.w13.sign_in")
        si2 = tensors.get(f"{p}.w2.sign_in")

        code13, u13, rot13, e13, n13, k13 = validate_moe_bank_entry(
            f"{p}.w13",
            c13,
            stream_dtype=_tensor_i32_tag(s13),
            stream_shape=tuple(s13.shape),
            s_row=r13,
            sign_in_meta=None if si13 is None else (_tensor_i32_tag(si13), tuple(si13.shape)),
            interop=interop,
            expected_num_experts=expected_num_experts,
            expected_out_features=None if expected_d_expert is None else 2 * expected_d_expert,
            expected_in_features=expected_d_head,
        )
        code2, u2, rot2, e2, n2, k2 = validate_moe_bank_entry(
            f"{p}.w2",
            c2,
            stream_dtype=_tensor_i32_tag(s2),
            stream_shape=tuple(s2.shape),
            s_row=r2,
            sign_in_meta=None if si2 is None else (_tensor_i32_tag(si2), tuple(si2.shape)),
            interop=interop,
            expected_num_experts=expected_num_experts,
            expected_out_features=expected_d_head,
            expected_in_features=expected_d_expert,
        )
        if e13 != e2 or n13 != 2 * k2 or k13 != n2:
            raise ValueError(f"Mismatched w13/w2 metadata dimensions at {p}: w13={c13}, w2={c2}")

        if s13.dtype == torch.uint32:
            s13 = s13.view(torch.int32)
        if s2.dtype == torch.uint32:
            s2 = s2.view(torch.int32)

        heads.append(
            Fitq2HeadWeights(
                code_w13=code13,
                unit_w13=u13,
                rot_in_w13=rot13,
                w13_streams=s13,
                w13_s_row=r13.to(torch.float32),
                w13_sign_in=None if si13 is None else si13.view(torch.int32),
                code_w2=code2,
                unit_w2=u2,
                rot_in_w2=rot2,
                w2_streams=s2,
                w2_s_row=r2.to(torch.float32),
                w2_sign_in=None if si2 is None else si2.view(torch.int32),
            )
        )
    return heads


def read_moe_layer_shard(
    path: str | Path,
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    """Read a `moe_layer_{L:02d}.safetensors` shard from disk via `safe_open`."""
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    return _parse_heads_from_dict(
        tensors,
        layer_idx,
        num_heads,
        expected_num_experts=expected_num_experts,
        expected_d_head=expected_d_head,
        expected_d_expert=expected_d_expert,
    )


def read_moe_layer_shard_bytes(
    raw_bytes: bytes,
    layer_idx: int,
    num_heads: int,
    *,
    expected_num_experts: Optional[int] = None,
    expected_d_head: Optional[int] = None,
    expected_d_expert: Optional[int] = None,
) -> list[Fitq2HeadWeights]:
    """Parse an in-memory safetensors shard buffer (used by sequential `pread` NVMe streaming)."""
    tensors = load_safetensors_bytes(raw_bytes)
    return _parse_heads_from_dict(
        tensors,
        layer_idx,
        num_heads,
        expected_num_experts=expected_num_experts,
        expected_d_head=expected_d_head,
        expected_d_expert=expected_d_expert,
    )


def write_manifest(
    out_dir: str | Path,
    config: Magi2Config,
    core_meta: dict[str, Any],
    moe_shards: list[dict[str, Any]],
    *,
    quant_summary: dict[str, Any] | None = None,
) -> Path:
    """Write canonical `magi2_fitq_manifest.json` + companion `config.json` atomically."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    total_moe_bytes = sum(int(s["bytes"]) for s in moe_shards)
    manifest = {
        "format": FORMAT_VERSION,
        "variant": config.variant,
        "model_config": config.to_dict(),
        "core_shard": core_meta,
        "moe_shards": sorted(moe_shards, key=lambda s: int(s["layer_idx"])),
        "total_bytes": int(core_meta["bytes"]) + total_moe_bytes,
        "total_moe_bytes": total_moe_bytes,
        "quant_summary": quant_summary or {},
    }
    man_path = d / MANIFEST_NAME
    tmp = man_path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, man_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    cfg_path = d / "config.json"
    cfg_tmp = cfg_path.with_suffix(".json.tmp")
    cfg_doc = dict(config.to_dict())
    cfg_doc["quantization_config"] = {
        "quant_method": "fitq2_mhl_moe",
        "version": "2.0",
        "manifest": MANIFEST_NAME,
    }
    try:
        cfg_tmp.write_text(json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(cfg_tmp, cfg_path)
    except Exception:
        cfg_tmp.unlink(missing_ok=True)
        raise
    return man_path


def verify_manifest(
    checkpoint_dir: str | Path,
    *,
    verify_hashes: bool = True,
    manifest_doc: Optional[dict[str, Any]] = None,
    pinned_core_fd: Optional[int] = None,
    pinned_moe_fds: Optional[Mapping[int, int]] = None,
    require_pinned: bool = False,
) -> dict[str, Any]:
    """Verify manifest integrity, canonical shard filenames, uniqueness, sizes, and SHA-256 digests.

    Returns `verified_core_path` and `verified_moe_paths` bound directly to the hashed files.
    When `manifest_doc` / `pinned_core_fd` / `pinned_moe_fds` are provided, verification runs
    directly against those pinned snapshots & descriptors (eliminating verify-vs-open races).
    When `require_pinned=True`, missing pinned descriptors fail closed instead of falling back to pathnames.
    """
    d = Path(checkpoint_dir)
    if manifest_doc is not None:
        doc = manifest_doc
    else:
        man_path = d / MANIFEST_NAME
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {d}")
        doc = json.loads(man_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_VERSION:
        raise ValueError(f"Unsupported manifest format {doc.get('format') if isinstance(doc, dict) else type(doc).__name__!r} != {FORMAT_VERSION!r}")
    cfg = config_from_dict(doc["model_config"])
    errors: list[str] = []
    seen_files: set[str] = set()

    def _check_shard(
        entry: Any,
        label: str,
        expected_filename: str,
        pinned_fd: Optional[int] = None,
    ) -> tuple[int, Optional[Path]]:
        if not isinstance(entry, dict):
            errors.append(f"{label}: shard manifest entry must be a dict, got {type(entry).__name__}")
            return 0, None
        fname = entry.get("file", "")
        if fname != expected_filename:
            errors.append(f"{label}: non-canonical filename {fname!r} != {expected_filename!r}")
        if fname in seen_files:
            errors.append(f"{label}: duplicate shard filename {fname!r}")
        seen_files.add(fname)
        try:
            sp = _safe_shard_path(d, fname)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            return 0, None
        if pinned_fd is None:
            if require_pinned:
                errors.append(f"{label}: missing pinned descriptor for {fname} (pathname fallback prohibited)")
                return 0, None
            if not sp.is_file():
                errors.append(f"{label}: missing file {fname}")
                return 0, None
        try:
            expected_bytes = require_strict_int(entry.get("bytes"), f"{label}.bytes", min_val=0)
        except ValueError as exc:
            errors.append(str(exc))
            return 0, None
        sz = os.fstat(pinned_fd).st_size if pinned_fd is not None else sp.stat().st_size
        if sz != expected_bytes:
            errors.append(f"{label}: size {sz} != {expected_bytes}")
        if verify_hashes:
            exp_sha = entry.get("sha256")
            if not isinstance(exp_sha, str) or not exp_sha:
                errors.append(f"{label}: missing or non-string sha256")
            else:
                got = sha256_fd(pinned_fd) if pinned_fd is not None else sha256_file(sp)
                if got != exp_sha:
                    errors.append(f"{label}: sha256 mismatch ({got[:12]} != {exp_sha[:12]})")
        return sz, sp

    core_sz, core_path = _check_shard(doc.get("core_shard"), "core", CORE_SHARD_NAME, pinned_fd=pinned_core_fd)
    moe_entries = doc.get("moe_shards", [])
    if not isinstance(moe_entries, list):
        errors.append(f"moe_shards must be a list, got {type(moe_entries).__name__}")
        moe_entries = []
    seen_layers: set[int] = set()
    moe_paths: dict[int, Path] = {}
    moe_sz_sum = 0
    for idx_e, entry in enumerate(moe_entries):
        if not isinstance(entry, dict):
            errors.append(f"moe_shards[{idx_e}]: expected dict, got {type(entry).__name__}")
            continue
        try:
            l_idx = require_strict_int(entry.get("layer_idx"), f"moe_shards[{idx_e}].layer_idx", min_val=0)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if l_idx in seen_layers:
            errors.append(f"duplicate moe_shards entry for layer {l_idx}")
        seen_layers.add(l_idx)
        p_fd = pinned_moe_fds.get(l_idx) if pinned_moe_fds is not None else None
        sz, sp = _check_shard(entry, f"moe_layer_{l_idx:02d}", moe_shard_name(l_idx), pinned_fd=p_fd)
        moe_sz_sum += sz
        if sp is not None:
            moe_paths[l_idx] = sp
    expected_moe = set(cfg.moe.moe_layers) if cfg.moe.enabled else set()
    if seen_layers != expected_moe:
        errors.append(f"moe layer set {sorted(seen_layers)} != expected {sorted(expected_moe)}")

    expected_total = core_sz + moe_sz_sum
    reported_total = 0
    try:
        reported_total = require_strict_int(doc.get("total_bytes"), "total_bytes", min_val=0)
        if len(errors) == 0 and reported_total != expected_total:
            errors.append(f"total_bytes {reported_total} != actual sum {expected_total}")
    except ValueError as exc:
        errors.append(str(exc))

    return {
        "ok": len(errors) == 0,
        "variant": cfg.variant,
        "checkpoint_dir": str(d),
        "total_bytes": reported_total,
        "num_moe_shards": len(moe_entries),
        "verified_core_path": str(core_path) if core_path is not None else None,
        "verified_moe_paths": {k: str(v) for k, v in sorted(moe_paths.items())},
        "errors": errors,
    }
