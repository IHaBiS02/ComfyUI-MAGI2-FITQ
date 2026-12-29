# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""End-to-end FITQ 2.0 MAGI-2 model loader (integrating `comfyui-fitq` 2D linears + MoE streamer)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Literal, Optional
import weakref

from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
import torch
from torch import nn

from ..config import Magi2Config, config_from_dict, load_config_from_dir
from ..fitq_interop import FitqInterop, get_fitq_interop
from ..model.dit import Magi2Transformer
from ..model.mhc import GroupedLinear
from ..model.rope import freq_bands
from .format import (
    CORE_SHARD_NAME,
    MANIFEST_NAME,
    _is_power_of_2,
    acquire_checkpoint_lock,
    moe_shard_name,
    read_fd_bytes,
    release_checkpoint_lock,
    require_strict_int,
    validate_moe_bank_entry,
    verify_manifest,
)
from .key_mapper import is_protected_non_quant_key
from .nvme_streamer import (
    LoadMode,
    Magi2MoELayerStreamer,
    _PinnedSafeTensorsReader,
    _stat_identity,
)


_SUPPORTS_PREAD: bool = hasattr(os, "pread")
_SUPPORTS_DIRFD_OPEN: bool = (
    _SUPPORTS_PREAD
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
)


class _DictTensorReader:
    """Adapter exposing `.keys()` / `.get_tensor(k)` over an in-memory verified safetensors dict."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._tensors[key]


def _load_verified_safetensors_bytes(path: Path, expected_sha256: str) -> dict[str, torch.Tensor]:
    """Read `path` once, verify SHA-256 over those exact bytes, and parse directly from the verified buffer."""
    h = hashlib.sha256()
    chunks: list[bytes] = []
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
            chunks.append(chunk)
    got_sha = h.hexdigest()
    if got_sha != expected_sha256:
        raise RuntimeError(
            f"Core shard {path.name} failed SHA-256 integrity check on read "
            f"({got_sha[:12]} != {expected_sha256[:12]})"
        )
    raw_bytes = b"".join(chunks)
    del chunks
    tensors = load_safetensors_bytes(raw_bytes)
    del raw_bytes
    return tensors


def _canonicalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _finalize_streamer(streamer: Optional[Magi2MoELayerStreamer]) -> None:
    if streamer is not None:
        try:
            streamer.close()
        except Exception:
            pass


class Fitq2LinearModule(nn.Module):
    """Standalone drop-in linear executing `comfyui-fitq` FITQ 2.0 `fitq_linear` on CPU or CUDA."""

    def __init__(
        self,
        streams: torch.Tensor,
        s_row: torch.Tensor,
        code: str,
        unit: float,
        rot_in: int,
        rot_out: int,
        sign_in: Optional[torch.Tensor],
        sign_out: Optional[torch.Tensor],
        *,
        interop: FitqInterop,
        a8_block_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight_streams", streams)
        self.register_buffer("weight_scale", s_row.to(torch.float32))
        if sign_in is not None:
            self.register_buffer("weight_sign_in", sign_in)
        else:
            self.register_buffer("weight_sign_in", None)
        if sign_out is not None:
            self.register_buffer("weight_sign_out", sign_out)
        else:
            self.register_buffer("weight_sign_out", None)
        self.code = code
        self.unit = float(unit)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.a8_block_size = a8_block_size
        self._interop = interop

    def _apply(self, fn, recurse=True):
        # Preserve normative FITQ 2.0 FP32 row scales across `.half()` / `.bfloat16()` casts
        # while still applying device moves (`.to(device)`).
        res = super()._apply(fn, recurse=recurse)
        if self.weight_scale is not None and self.weight_scale.dtype != torch.float32:
            self.weight_scale = self.weight_scale.to(dtype=torch.float32)
        return res

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        return self._interop.ops.fitq_linear(
            x,
            self.weight_streams,
            self.weight_scale,
            self.code,
            self.unit,
            self.rot_in,
            self.rot_out,
            self.weight_sign_in,
            self.weight_sign_out,
            a8_block_size=self.a8_block_size,
        )


def _try_make_fitq_quantized_tensor(
    streams: torch.Tensor,
    s_row: torch.Tensor,
    orig_dtype: torch.dtype,
    orig_shape: tuple[int, ...],
    code: str,
    unit: float,
    rot_in: int,
    rot_out: int,
    sign_in: Optional[torch.Tensor],
    sign_out: Optional[torch.Tensor],
    a8_blk: Optional[int],
    interop: FitqInterop,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build a `comfy_kitchen` `QuantizedTensor` (`FITQLayout`) if registered, else return None."""
    try:
        from comfy_kitchen.tensor.base import LAYOUTS, QuantizedTensor

        fitq_layout = interop.layout.FITQLayout
        if "FITQLayout" not in LAYOUTS:
            interop.ensure_comfy_bridge_installed()
            if "FITQLayout" not in LAYOUTS:
                return None

        scale_dev = s_row.to(device=device, dtype=torch.float32)
        sign_in_dev = None if sign_in is None else sign_in.to(device=device)
        sign_out_dev = None if sign_out is None else sign_out.to(device=device)
        eff_scale = scale_dev.float() * unit
        eff_c = interop.ops.centered_eff_scale(code, eff_scale)
        eff_ver = None if eff_scale.is_inference() else eff_scale._version
        scale_ver = None if scale_dev.is_inference() else scale_dev._version
        sign_ver = (
            None
            if (sign_in_dev is None or sign_in_dev.is_inference())
            else sign_in_dev._version
        )
        params = fitq_layout.Params(
            scale_dev,
            orig_dtype,
            orig_shape,
            code,
            unit,
            rot_in,
            rot_out,
            sign_in_dev,
            sign_out_dev,
            eff_scale,
            False,
            interop.layout._sign_fingerprint(sign_in_dev),
            eff_c,
            eff_ver,
            scale_ver,
            sign_ver,
            a8_blk,
        )
        return QuantizedTensor(streams.to(device=device), "FITQLayout", params)
    except (ImportError, KeyError, AttributeError, TypeError):
        return None


_FLOAT_SAFETENSOR_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_INT32_SAFETENSOR_DTYPES = frozenset({"I32", "U32"})


def _validate_fitq2_linear_contract(
    module_path: str,
    orig_shape: tuple[int, ...],
    conf: dict[str, Any],
    *,
    stream_dtype: str,
    stream_shape: tuple[int, ...],
    s_row: torch.Tensor,
    sign_in_meta: Optional[tuple[str, tuple[int, ...]]],
    sign_out_meta: Optional[tuple[str, tuple[int, ...]]],
    interop: FitqInterop,
) -> tuple[str, float, int, int, Optional[int]]:
    """Shared strict FITQ2 2D linear validation executed identically by BOTH staging and runtime attachment."""
    if conf.get("format") not in ("fitq", "fitq2"):
        raise ValueError(f"Unsupported .comfy_quant format at {module_path!r}: {conf.get('format')!r}")
    code = str(conf.get("code", ""))
    if not interop.spec.is_v2_code(code):
        raise ValueError(f"Unsupported FITQ2 code at {module_path!r}: {code!r}")
    raw_unit = conf.get("unit", 0.0)
    if isinstance(raw_unit, bool) or not isinstance(raw_unit, (int, float)):
        raise ValueError(f"Invalid unit type at {module_path!r}: {raw_unit!r}")
    unit = float(raw_unit)
    if not math.isfinite(unit) or unit <= 0.0:
        raise ValueError(f"Invalid unit at {module_path!r}: {unit!r}")
    rot_in = require_strict_int(conf.get("rot_in"), f"{module_path}.rot_in")
    rot_out = require_strict_int(conf.get("rot_out"), f"{module_path}.rot_out")
    a8_blk = (
        None
        if conf.get("a8_block_size") is None
        else require_strict_int(conf["a8_block_size"], f"{module_path}.a8_block_size")
    )
    if stream_dtype not in _INT32_SAFETENSOR_DTYPES:
        raise ValueError(f"Invalid streams dtype at {module_path!r}: {stream_dtype} != I32/U32")

    if len(orig_shape) != 2:
        raise ValueError(f"FITQ2 linear target {module_path!r} must be 2D, got shape {orig_shape}")
    n_out, k_in = int(orig_shape[0]), int(orig_shape[1])
    if n_out <= 0 or k_in <= 0 or (n_out % 16) != 0 or (k_in % 16) != 0:
        raise ValueError(f"FITQ2 linear target {module_path!r} shape {orig_shape} not divisible by 16")
    if not _is_power_of_2(rot_in) or rot_in > 4096 or (k_in % rot_in) != 0:
        raise ValueError(f"Invalid rot_in={rot_in} for {module_path!r} with K={k_in}")
    if not _is_power_of_2(rot_out) or rot_out > 128 or (n_out % rot_out) != 0:
        raise ValueError(f"Invalid rot_out={rot_out} for {module_path!r} with N={n_out}")
    if a8_blk is not None:
        if a8_blk < 16 or (a8_blk % 16) != 0 or (k_in % a8_blk) != 0:
            raise ValueError(
                f"Invalid a8_block_size={a8_blk} at {module_path!r} (must be positive multiple of 16 dividing K={k_in})"
            )

    spec = interop.spec._spec(code)
    expected_stream_shape = (n_out // 16, (k_in // 16) * int(spec.W))
    if tuple(stream_shape) != expected_stream_shape:
        raise ValueError(
            f"Corrupt streams shape at {module_path!r}: {tuple(stream_shape)} != {expected_stream_shape}"
        )
    if (
        s_row.dtype != torch.float32
        or tuple(s_row.shape) != (n_out,)
        or not torch.isfinite(s_row).all()
        or bool((s_row <= 0.0).any())
    ):
        raise ValueError(
            f"Corrupt weight_scale at {module_path!r}: dtype={s_row.dtype}, shape={tuple(s_row.shape)}, "
            f"expected strictly-positive finite float32 ({n_out},)"
        )

    exp_sin = ((k_in + 31) // 32,)
    if rot_in > 1 and sign_in_meta is None:
        raise ValueError(f"Missing required weight_sign_in at {module_path!r} for rot_in={rot_in}")
    if sign_in_meta is not None:
        si_dt, si_shp = sign_in_meta
        if si_dt not in _INT32_SAFETENSOR_DTYPES or tuple(si_shp) != exp_sin:
            raise ValueError(f"Corrupt weight_sign_in at {module_path!r}: {si_dt} {si_shp} != I32 {exp_sin}")

    exp_sout = ((n_out + 31) // 32,)
    if rot_out > 1 and sign_out_meta is None:
        raise ValueError(f"Missing required weight_sign_out at {module_path!r} for rot_out={rot_out}")
    if sign_out_meta is not None:
        so_dt, so_shp = sign_out_meta
        if so_dt not in _INT32_SAFETENSOR_DTYPES or tuple(so_shp) != exp_sout:
            raise ValueError(f"Corrupt weight_sign_out at {module_path!r}: {so_dt} {so_shp} != I32 {exp_sout}")

    return code, unit, rot_in, rot_out, a8_blk


def _torch_int32_dtype_tag(t: torch.Tensor) -> str:
    if t.dtype == torch.int32:
        return "I32"
    if t.dtype == torch.uint32:
        return "U32"
    return str(t.dtype)


def _attach_fitq2_linear(
    model: nn.Module,
    module_path: str,
    streams: torch.Tensor,
    s_row: torch.Tensor,
    conf: dict[str, Any],
    sign_in: Optional[torch.Tensor],
    sign_out: Optional[torch.Tensor],
    interop: FitqInterop,
    device: torch.device,
    *,
    prefer_plain_module: bool = False,
) -> None:
    """Validate and attach a quantized 2D linear using `FITQLayout` if registered, else `Fitq2LinearModule`."""
    dev = _canonicalize_device(device)
    if is_protected_non_quant_key(f"{module_path}.weight"):
        raise ValueError(f"Refusing to attach quantized FITQ2 weight to protected module {module_path!r}")
    parent_path, _, attr_name = module_path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    target = getattr(parent, attr_name)
    if isinstance(target, GroupedLinear):
        if target.num_modality != 1:
            raise ValueError(
                f"Cannot attach FITQ2 2D linear to per-modality module {module_path!r} "
                f"(num_modality={target.num_modality} != 1)"
            )
    elif not isinstance(target, nn.Linear):
        raise ValueError(
            f"Unsupported quantized target module {module_path!r} of type {type(target).__name__}"
        )

    orig_dtype = target.weight.dtype if hasattr(target, "weight") and target.weight is not None else torch.bfloat16
    orig_shape = tuple(getattr(target, "_orig_shape", tuple(target.weight.shape)))
    norm_conf = dict(conf)
    if "format" not in norm_conf:
        norm_conf["format"] = "fitq2"
    code, unit, rot_in, rot_out, a8_blk = _validate_fitq2_linear_contract(
        module_path,
        orig_shape,
        norm_conf,
        stream_dtype=_torch_int32_dtype_tag(streams),
        stream_shape=tuple(streams.shape),
        s_row=s_row,
        sign_in_meta=None if sign_in is None else (_torch_int32_dtype_tag(sign_in), tuple(sign_in.shape)),
        sign_out_meta=None if sign_out is None else (_torch_int32_dtype_tag(sign_out), tuple(sign_out.shape)),
        interop=interop,
    )
    if streams.dtype == torch.uint32:
        streams = streams.view(torch.int32)
    if sign_in is not None:
        sign_in = sign_in.view(torch.int32)
    if sign_out is not None:
        sign_out = sign_out.view(torch.int32)

    qt = (
        None
        if prefer_plain_module
        else _try_make_fitq_quantized_tensor(
            streams,
            s_row,
            orig_dtype,
            orig_shape,
            code,
            unit,
            rot_in,
            rot_out,
            sign_in,
            sign_out,
            a8_blk,
            interop,
            dev,
        )
    )
    if qt is not None:
        if hasattr(target, "set_quantized_weight"):
            target.set_quantized_weight(qt)
        else:
            target.weight = nn.Parameter(qt, requires_grad=False)
        return

    adapter = Fitq2LinearModule(
        streams.to(device=dev),
        s_row.to(device=dev),
        code,
        unit,
        rot_in,
        rot_out,
        None if sign_in is None else sign_in.to(device=dev),
        None if sign_out is None else sign_out.to(device=dev),
        interop=interop,
        a8_block_size=a8_blk,
    )
    setattr(parent, attr_name, adapter)


CoreOffloadMode = Literal["auto", "none", "layer"]


def _resolve_core_offload(
    core_offload: CoreOffloadMode,
    exec_device: torch.device,
    core_bytes: int,
    *,
    config: Optional[Magi2Config] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Literal["none", "layer"]:
    if core_offload not in ("auto", "none", "layer"):
        raise ValueError(f"Unsupported core_offload mode: {core_offload!r} (expected 'auto', 'none', or 'layer')")
    if exec_device.type != "cuda":
        return "none"
    if core_offload == "none":
        return "none"
    if core_offload == "layer":
        return "layer"
    # Auto: budget variant-aware activation + MoE scratch headroom and FP32 weight expansion.
    headroom = (
        (5 << 30)
        if (config is not None and config.variant == "flagship")
        else (3 << 30)
        if (config is not None and config.moe.enabled)
        else (2 << 30)
    )
    eff_core_bytes = int(core_bytes) * (2 if dtype == torch.float32 else 1)
    try:
        free_vram, _ = torch.cuda.mem_get_info(exec_device)
        if eff_core_bytes + headroom > int(free_vram):
            return "layer"
    except RuntimeError:
        pass
    return "none"


@dataclass
class Magi2ModelHandle:
    """Loaded MAGI-2 FITQ 2.0 handle returned by `MAGI2ModelLoader`."""

    model: Magi2Transformer
    config: Magi2Config
    streamer: Optional[Magi2MoELayerStreamer]
    checkpoint_dir: Path
    load_mode: str
    core_offload: str = "none"
    _finalizer: Optional[weakref.finalize] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.streamer is not None:
            self._finalizer = weakref.finalize(self, _finalize_streamer, self.streamer)

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
        if self.streamer is not None:
            self.streamer.close()


def _materialize_meta_tensor(
    model: nn.Module,
    full_key: str,
    value: torch.Tensor,
    target_meta: torch.Tensor,
    device: torch.device,
) -> None:
    if tuple(value.shape) != tuple(target_meta.shape):
        raise ValueError(
            f"Core tensor {full_key!r} shape mismatch: checkpoint {tuple(value.shape)} != model {tuple(target_meta.shape)}"
        )
    parent_path, _, attr_name = full_key.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    materialized = value.to(device=device, dtype=target_meta.dtype).contiguous()
    if attr_name in parent._parameters:
        parent._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
    elif attr_name in parent._buffers:
        parent._buffers[attr_name] = materialized
    else:
        raise KeyError(f"Key {full_key!r} is neither a parameter nor a buffer on {parent_path!r}")


def load_magi2_fitq2_checkpoint(
    checkpoint_dir: str | Path,
    *,
    load_mode: LoadMode = "auto",
    core_offload: CoreOffloadMode = "auto",
    head_buffer_slots: int = 2,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    verify_hashes: bool = False,
    strict: bool = True,
    interop: Optional[FitqInterop] = None,
) -> Magi2ModelHandle:
    """Load a layer-sharded MAGI-2 FITQ 2.0 checkpoint (`core.safetensors` + `moe_layer_*.safetensors`).

    Builds the transformer skeleton on `meta` device (~0 bytes RAM/VRAM), attaches FITQ 2.0 weights
    directly onto canonicalized `device`, and materializes only the remaining protected BF16/FP32
    parameters directly onto `device` (avoiding both 39 GB CPU spikes and GPU BF16 OOM).
    """
    d = Path(checkpoint_dir)
    d_resolved = d.resolve()
    interop = interop or get_fitq_interop()
    interop.ensure_comfy_bridge_installed()

    # Hold shared reader lock across manifest verification, core load, and MoE shard pinning
    # (and for the full lifetime of nvme_streaming) so writers cannot replace the checkpoint mid-load.
    shared_lock_fd = acquire_checkpoint_lock(d_resolved, exclusive=False)
    dir_fd: Optional[int] = None
    core_fd: Optional[int] = None
    core_stat: Optional[tuple[int, int, int, int, int]] = None
    pinned_moe_fds: dict[int, int] = {}
    pinned_moe_stats: dict[int, tuple[int, int, int, int, int]] = {}
    expected_core_sha256: Optional[str] = None
    expected_moe_sha256: Optional[dict[int, str]] = None
    lock_transferred = False
    moe_fds_transferred = False

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    use_pinned_fds = _SUPPORTS_PREAD
    use_dirfd = _SUPPORTS_DIRFD_OPEN and use_pinned_fds

    def _open_pinned_regular(name_or_path: str | Path, *, parent_dir_fd: Optional[int] = None) -> tuple[int, tuple[int, int, int, int, int]]:
        if parent_dir_fd is not None:
            fd = os.open(str(name_or_path), os.O_RDONLY | nofollow, dir_fd=parent_dir_fd)
        else:
            fd = os.open(str(name_or_path), os.O_RDONLY | nofollow)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Checkpoint shard is not a regular file: {name_or_path}")
            return fd, _stat_identity(st)
        except BaseException:
            os.close(fd)
            raise

    def _read_json_from_dirfd(parent_dir_fd: int, filename: str) -> Optional[dict[str, Any]]:
        try:
            jfd = os.open(filename, os.O_RDONLY | nofollow, dir_fd=parent_dir_fd)
        except FileNotFoundError:
            return None
        try:
            return json.loads(read_fd_bytes(jfd).decode("utf-8"))
        finally:
            os.close(jfd)

    try:
        dev = _canonicalize_device(device)
        manifest_doc: Optional[dict[str, Any]] = None

        if use_dirfd:
            # Pin ONE directory descriptor so manifest, config, core, and all MoE shards are
            # guaranteed to be resolved from the exact same checkpoint generation.
            dir_fd = os.open(str(d_resolved), os.O_RDONLY | os.O_DIRECTORY)
            manifest_doc = _read_json_from_dirfd(dir_fd, MANIFEST_NAME)
            if manifest_doc is not None:
                if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                    raise ValueError(f"Malformed {MANIFEST_NAME} in {d}: missing 'model_config'")
                config = config_from_dict(manifest_doc["model_config"])
            else:
                cfg_doc = _read_json_from_dirfd(dir_fd, "config.json")
                if cfg_doc is None:
                    raise FileNotFoundError(f"No {MANIFEST_NAME} or config.json found in {d}")
                config = config_from_dict(cfg_doc)

            # Fail closed: once descriptor-based loading starts, every required canonical shard
            # MUST be pinned from this exact `dir_fd` (never tolerate missing shards / pathname fallback).
            try:
                core_fd, core_stat = _open_pinned_regular(CORE_SHARD_NAME, parent_dir_fd=dir_fd)
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Missing {CORE_SHARD_NAME} in {d}") from exc

            if config.moe.enabled and config.moe.moe_layers:
                for l_idx in config.moe.moe_layers:
                    li = int(l_idx)
                    if li in pinned_moe_fds:
                        raise ValueError(f"Duplicate MoE layer index in config.moe.moe_layers: {li}")
                    try:
                        mfd, mst = _open_pinned_regular(moe_shard_name(li), parent_dir_fd=dir_fd)
                    except FileNotFoundError as exc:
                        raise FileNotFoundError(f"Missing {moe_shard_name(li)} in {d}") from exc
                    pinned_moe_fds[li] = mfd
                    pinned_moe_stats[li] = mst

            os.close(dir_fd)
            dir_fd = None
        else:
            # Non-dirfd fallback: read manifest ONCE and never re-read it via config fallback!
            man_path = d / MANIFEST_NAME
            if man_path.is_file():
                manifest_doc = json.loads(man_path.read_text(encoding="utf-8"))
                if not isinstance(manifest_doc, dict) or "model_config" not in manifest_doc:
                    raise ValueError(f"Malformed {MANIFEST_NAME} in {d}: missing 'model_config'")
                config = config_from_dict(manifest_doc["model_config"])
            else:
                cfg_p = d / "config.json"
                if not cfg_p.is_file():
                    raise FileNotFoundError(f"No {MANIFEST_NAME} or config.json found in {d}")
                config = config_from_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
            cand_core = d / CORE_SHARD_NAME
            if not cand_core.is_file() or cand_core.is_symlink():
                raise FileNotFoundError(f"Missing regular {CORE_SHARD_NAME} in {d}")
            if use_pinned_fds:
                core_fd, core_stat = _open_pinned_regular(cand_core)
                if config.moe.enabled and config.moe.moe_layers:
                    for l_idx in config.moe.moe_layers:
                        li = int(l_idx)
                        if li in pinned_moe_fds:
                            raise ValueError(f"Duplicate MoE layer index in config.moe.moe_layers: {li}")
                        cand_moe = d / moe_shard_name(li)
                        if not cand_moe.is_file() or cand_moe.is_symlink():
                            raise FileNotFoundError(f"Missing regular {moe_shard_name(li)} in {d}")
                        mfd, mst = _open_pinned_regular(cand_moe)
                        pinned_moe_fds[li] = mfd
                        pinned_moe_stats[li] = mst

        verified_core_path: Optional[Path] = None
        verified_moe_paths: Optional[dict[int, Path]] = None
        if verify_hashes or manifest_doc is not None:
            if manifest_doc is None:
                raise FileNotFoundError(f"Missing {MANIFEST_NAME} in {d}")
            rep = verify_manifest(
                d,
                verify_hashes=verify_hashes,
                manifest_doc=manifest_doc,
                pinned_core_fd=core_fd,
                pinned_moe_fds=pinned_moe_fds if use_pinned_fds else None,
                require_pinned=use_pinned_fds,
            )
            if not rep["ok"]:
                raise ValueError(f"Checkpoint verification failed: {rep['errors']}")
            if rep.get("verified_core_path"):
                verified_core_path = Path(rep["verified_core_path"])
            if rep.get("verified_moe_paths"):
                verified_moe_paths = {int(k): Path(v) for k, v in rep["verified_moe_paths"].items()}
            if verify_hashes:
                core_entry = manifest_doc.get("core_shard")
                if isinstance(core_entry, dict) and isinstance(core_entry.get("sha256"), str):
                    expected_core_sha256 = core_entry["sha256"]
                expected_moe_sha256 = {
                    int(e["layer_idx"]): str(e["sha256"])
                    for e in manifest_doc.get("moe_shards", [])
                    if isinstance(e, dict) and "layer_idx" in e and isinstance(e.get("sha256"), str)
                }

        with torch.device("meta"):
            model = Magi2Transformer(config, allocate_dense_experts=False, dtype=dtype)

        core_path = verified_core_path if verified_core_path is not None else (d / CORE_SHARD_NAME)
        if core_fd is None and not core_path.is_file():
            raise FileNotFoundError(f"Missing {CORE_SHARD_NAME} in {d}")

        core_bytes = int(os.fstat(core_fd).st_size) if core_fd is not None else int(core_path.stat().st_size)
        actual_core_offload = _resolve_core_offload(
            core_offload, dev, core_bytes, config=config, dtype=dtype
        )
        core_dev = torch.device("cpu") if actual_core_offload == "layer" else dev
        prefer_plain_fitq = actual_core_offload == "layer"

        fitq_prefixes: dict[str, dict[str, Any]] = {}
        core_tensors: dict[str, torch.Tensor] = {}

        def _consume_core_reader(fh: Any) -> None:
            all_keys = list(fh.keys())
            all_key_set = set(all_keys)
            for k in all_keys:
                if k.endswith(".comfy_quant"):
                    raw = fh.get_tensor(k)
                    conf = json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))
                    if conf.get("format") not in ("fitq", "fitq2"):
                        raise ValueError(f"Unsupported .comfy_quant format at {k!r}: {conf.get('format')!r}")
                    fitq_prefixes[k[: -len(".comfy_quant")]] = conf

            consumed: set[str] = set()
            # Materialize outside `torch.inference_mode()` so ComfyUI inference-mode loads never
            # create inference-only parameter tensors that crash later `.to(device)` offload moves.
            with torch.inference_mode(False), torch.no_grad():
                for mod_path, conf in fitq_prefixes.items():
                    w = fh.get_tensor(f"{mod_path}.weight").clone()
                    sc = fh.get_tensor(f"{mod_path}.weight_scale").clone()
                    sin = (
                        fh.get_tensor(f"{mod_path}.weight_sign_in").clone()
                        if f"{mod_path}.weight_sign_in" in all_key_set
                        else None
                    )
                    sout = (
                        fh.get_tensor(f"{mod_path}.weight_sign_out").clone()
                        if f"{mod_path}.weight_sign_out" in all_key_set
                        else None
                    )
                    _attach_fitq2_linear(
                        model, mod_path, w, sc, conf, sin, sout, interop, core_dev, prefer_plain_module=prefer_plain_fitq
                    )
                    consumed.update({
                        f"{mod_path}.weight",
                        f"{mod_path}.weight_scale",
                        f"{mod_path}.weight_sign_in",
                        f"{mod_path}.weight_sign_out",
                        f"{mod_path}.comfy_quant",
                    })
            for k in all_keys:
                if k not in consumed and not k.endswith(".comfy_quant"):
                    core_tensors[k] = fh.get_tensor(k)

        if core_fd is not None and use_pinned_fds:
            pinned_core = _PinnedSafeTensorsReader(core_fd, expected_stat=core_stat)
            _consume_core_reader(pinned_core)
            pinned_core.verify_unchanged()
            os.close(core_fd)
            core_fd = None
        elif expected_core_sha256 is not None:
            # Non-pread platform with `verify_hashes=True`: hash and parse the exact same in-memory byte buffer.
            verified_core_dict = _load_verified_safetensors_bytes(core_path, expected_core_sha256)
            try:
                _consume_core_reader(_DictTensorReader(verified_core_dict))
            finally:
                del verified_core_dict
        else:
            with safe_open(str(core_path), framework="pt", device="cpu") as fh:
                _consume_core_reader(fh)

        fitq_owned_keys: set[str] = set()
        for mod_path in fitq_prefixes:
            fitq_owned_keys.add(f"{mod_path}.weight")
            fitq_owned_keys.add(f"{mod_path}.weight_streams")
            fitq_owned_keys.add(f"{mod_path}.weight_scale")
            fitq_owned_keys.add(f"{mod_path}.weight_sign_in")
            fitq_owned_keys.add(f"{mod_path}.weight_sign_out")

        model_sd = model.state_dict()
        expected_non_fitq = {k for k in model_sd.keys() if k not in fitq_owned_keys}
        loaded_non_fitq: set[str] = set()
        unexpected: list[str] = []

        with torch.inference_mode(False), torch.no_grad():
            for k, val in core_tensors.items():
                if k not in expected_non_fitq:
                    unexpected.append(k)
                    continue
                _materialize_meta_tensor(model, k, val.clone(), model_sd[k], core_dev)
                loaded_non_fitq.add(k)

            missing = sorted(expected_non_fitq - loaded_non_fitq)
            if strict and (missing or unexpected):
                raise ValueError(
                    f"Core checkpoint key mismatch in {core_path}: "
                    f"missing={missing[:8]} (total {len(missing)}), "
                    f"unexpected={unexpected[:8]} (total {len(unexpected)})"
                )
            if not strict and missing:
                # Materialize any unpopulated keys (when strict=False) as zeros on `core_dev` so no meta tensors remain.
                for k in missing:
                    tgt = model_sd[k]
                    _materialize_meta_tensor(model, k, torch.zeros(tgt.shape, dtype=tgt.dtype), tgt, core_dev)

            # Materialize non-persistent buffers (e.g., Flagship `pre_adapter.rope.bands`) without
            # overwriting persistent `bands` already loaded from Preview/Refiner checkpoints.
            rope_mod = model.pre_adapter.rope
            if rope_mod.bands.device.type == "meta":
                rope_mod._buffers["bands"] = freq_bands(rope_mod.rope_dim // 8, device=core_dev)

        if actual_core_offload == "layer":
            model._core_offload_device = dev

        # Final safety guard: verify zero meta tensors remain anywhere on the model.
        leftover_meta = [
            name
            for name, t in list(model.named_parameters()) + list(model.named_buffers())
            if t is not None and t.device.type == "meta"
        ]
        if leftover_meta:
            raise RuntimeError(f"Unmaterialized meta tensors remain after load: {leftover_meta[:8]}")

        streamer: Optional[Magi2MoELayerStreamer] = None
        actual_mode = "dense_only"
        if config.moe.enabled and config.moe.moe_layers:
            streamer = Magi2MoELayerStreamer(
                d,
                config.moe.moe_layers,
                config.moe.num_heads,
                mode=load_mode,
                head_buffer_slots=head_buffer_slots,
                verified_shard_paths=verified_moe_paths,
                pinned_shard_fds=pinned_moe_fds if use_pinned_fds else None,
                pinned_shard_stats=pinned_moe_stats if use_pinned_fds else None,
                expected_shard_sha256=expected_moe_sha256,
                shared_lock_fd=shared_lock_fd,
                expected_num_experts=config.moe.num_experts,
                expected_d_head=config.moe_d_head,
                expected_d_expert=config.moe.expert_intermediate_size,
                interop=interop,
            )
            lock_transferred = True
            moe_fds_transferred = True
            model.attach_moe_streamer(streamer)
            actual_mode = streamer.mode

        model.eval()
        return Magi2ModelHandle(
            model=model,
            config=config,
            streamer=streamer,
            checkpoint_dir=d,
            load_mode=actual_mode,
            core_offload=actual_core_offload,
        )
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        if core_fd is not None:
            try:
                os.close(core_fd)
            except OSError:
                pass
        if not moe_fds_transferred:
            for fd in pinned_moe_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
        if not lock_transferred:
            release_checkpoint_lock(shared_lock_fd)


def validate_checkpoint_structure(
    checkpoint_dir: str | Path,
    *,
    interop: Optional[FitqInterop] = None,
) -> None:
    """Validate complete core + MoE shard structure against a `meta` `Magi2Transformer` with ~0 RAM.

    Inspects safetensors headers (shapes/dtypes) and small metadata/scale tensors without loading
    multi-GB packed streams, rejecting malformed core tensors, invalid FITQ2 metadata/block sizes,
    non-positive scales, or mismatched MoE shard banks before publication or loading.
    """
    d = Path(checkpoint_dir)
    interop = interop or get_fitq_interop()
    rep = verify_manifest(d, verify_hashes=False)
    if not rep["ok"]:
        raise ValueError(f"Checkpoint manifest invalid: {rep['errors']}")

    config = load_config_from_dir(d)
    with torch.device("meta"):
        meta_model = Magi2Transformer(config, allocate_dense_experts=False, dtype=torch.bfloat16)
    meta_sd = meta_model.state_dict()

    core_path = Path(rep["verified_core_path"]) if rep.get("verified_core_path") else (d / CORE_SHARD_NAME)
    with safe_open(str(core_path), framework="pt", device="cpu") as fh:
        all_keys = list(fh.keys())
        all_key_set = set(all_keys)
        fitq_prefixes: dict[str, dict[str, Any]] = {}
        for k in all_keys:
            if k.endswith(".comfy_quant"):
                raw = fh.get_tensor(k)
                conf = json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))
                if conf.get("format") not in ("fitq", "fitq2"):
                    raise ValueError(f"Unsupported .comfy_quant format at {k!r}: {conf.get('format')!r}")
                fitq_prefixes[k[: -len(".comfy_quant")]] = conf

        consumed: set[str] = set()
        fitq_owned_keys: set[str] = set()
        for mod_path, conf in fitq_prefixes.items():
            if is_protected_non_quant_key(f"{mod_path}.weight"):
                raise ValueError(f"Staged core shard quantizes protected module {mod_path!r}")
            parent_path, _, attr_name = mod_path.rpartition(".")
            parent = meta_model.get_submodule(parent_path) if parent_path else meta_model
            if not hasattr(parent, attr_name):
                raise ValueError(f"Staged core shard references unknown module {mod_path!r}")
            target = getattr(parent, attr_name)
            if isinstance(target, GroupedLinear):
                if target.num_modality != 1:
                    raise ValueError(f"Staged core shard quantizes per-modality linear {mod_path!r}")
            elif not isinstance(target, nn.Linear):
                raise ValueError(f"Staged core shard targets non-linear module {mod_path!r}")

            orig_shape = tuple(int(dim) for dim in target.weight.shape)
            w_key = f"{mod_path}.weight"
            s_key = f"{mod_path}.weight_scale"
            sin_key = f"{mod_path}.weight_sign_in"
            sout_key = f"{mod_path}.weight_sign_out"
            if w_key not in all_key_set or s_key not in all_key_set:
                raise ValueError(f"Missing weight/weight_scale for FITQ2 module {mod_path!r}")
            w_sl = fh.get_slice(w_key)
            sr = fh.get_tensor(s_key)
            sin_meta = None
            if sin_key in all_key_set:
                sl_in = fh.get_slice(sin_key)
                sin_meta = (str(sl_in.get_dtype()), tuple(int(dim) for dim in sl_in.get_shape()))
            sout_meta = None
            if sout_key in all_key_set:
                sl_out = fh.get_slice(sout_key)
                sout_meta = (str(sl_out.get_dtype()), tuple(int(dim) for dim in sl_out.get_shape()))
            _validate_fitq2_linear_contract(
                mod_path,
                orig_shape,
                conf,
                stream_dtype=str(w_sl.get_dtype()),
                stream_shape=tuple(int(dim) for dim in w_sl.get_shape()),
                s_row=sr,
                sign_in_meta=sin_meta,
                sign_out_meta=sout_meta,
                interop=interop,
            )

            consumed.update({w_key, s_key, sin_key, sout_key, f"{mod_path}.comfy_quant"})
            fitq_owned_keys.add(w_key)

        expected_non_fitq = {k for k in meta_sd.keys() if k not in fitq_owned_keys}
        seen_non_fitq: set[str] = set()
        unexpected: list[str] = []
        for k in all_keys:
            if k in consumed or k.endswith(".comfy_quant"):
                continue
            if k not in expected_non_fitq:
                unexpected.append(k)
                continue
            sl = fh.get_slice(k)
            got_dtype = str(sl.get_dtype())
            if got_dtype not in _FLOAT_SAFETENSOR_DTYPES:
                raise ValueError(
                    f"Staged ordinary core tensor {k!r} has non-floating dtype {got_dtype!r} "
                    f"(expected one of {sorted(_FLOAT_SAFETENSOR_DTYPES)})"
                )
            got_shape = tuple(int(dim) for dim in sl.get_shape())
            exp_shape = tuple(int(dim) for dim in meta_sd[k].shape)
            if got_shape != exp_shape:
                raise ValueError(f"Staged core tensor {k!r} shape {got_shape} != expected {exp_shape}")
            seen_non_fitq.add(k)
        missing = sorted(expected_non_fitq - seen_non_fitq)
        if missing or unexpected:
            raise ValueError(
                f"Staged core tensor set mismatch in {core_path}: "
                f"missing={missing[:8]} (total {len(missing)}), unexpected={unexpected[:8]} (total {len(unexpected)})"
            )

    if config.moe.enabled and config.moe.moe_layers:
        moe_paths = {int(k): Path(v) for k, v in rep["verified_moe_paths"].items()}
        e_exp = config.moe.num_experts
        d_head = config.moe_d_head
        d_exp = config.moe.expert_intermediate_size
        for l_idx in config.moe.moe_layers:
            sp = moe_paths[int(l_idx)]
            with safe_open(str(sp), framework="pt", device="cpu") as fh:
                shard_keys = set(fh.keys())
                expected_shard_keys: set[str] = set()
                for h_idx in range(config.moe.num_heads):
                    p = f"block.layers.{l_idx}.mlp.heads.{h_idx}"
                    for tag, n_out, k_in in (("w13", 2 * d_exp, d_head), ("w2", d_head, d_exp)):
                        cq_k = f"{p}.{tag}.comfy_quant"
                        st_k = f"{p}.{tag}.streams"
                        sr_k = f"{p}.{tag}.s_row"
                        si_k = f"{p}.{tag}.sign_in"
                        expected_shard_keys.update({cq_k, st_k, sr_k})
                        if cq_k not in shard_keys or st_k not in shard_keys or sr_k not in shard_keys:
                            raise ValueError(f"MoE shard {sp.name} missing required keys for {p}.{tag}")
                        conf = json.loads(bytes(fh.get_tensor(cq_k).to(torch.uint8).tolist()).decode("utf-8"))
                        st_sl = fh.get_slice(st_k)
                        sr = fh.get_tensor(sr_k)
                        si_meta = None
                        if si_k in shard_keys:
                            expected_shard_keys.add(si_k)
                            si_sl = fh.get_slice(si_k)
                            si_meta = (str(si_sl.get_dtype()), tuple(int(dim) for dim in si_sl.get_shape()))
                        validate_moe_bank_entry(
                            f"{p}.{tag}",
                            conf,
                            stream_dtype=str(st_sl.get_dtype()),
                            stream_shape=tuple(int(dim) for dim in st_sl.get_shape()),
                            s_row=sr,
                            sign_in_meta=si_meta,
                            interop=interop,
                            expected_num_experts=e_exp,
                            expected_out_features=n_out,
                            expected_in_features=k_in,
                        )
                extra_shard_keys = sorted(shard_keys - expected_shard_keys)
                if extra_shard_keys:
                    raise ValueError(
                        f"MoE shard {sp.name} contains unexpected keys: {extra_shard_keys[:8]} (total {len(extra_shard_keys)})"
                    )
