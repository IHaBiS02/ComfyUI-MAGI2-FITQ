# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""ComfyUI custom nodes for MAGI-2 & MAGI-2-preview FITQ 2.0 (co-installed with `comfyui-fitq`)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from .config import (
    magi2_flagship_config,
    magi2_preview_config,
    magi2_refiner_config,
    require_strict_int,
)
from .fitq_interop import get_fitq_interop
from .loader.format import CORE_SHARD_NAME, MANIFEST_NAME
from .loader.lora import apply_lora_to_handle
from .loader.model_loader import Magi2ModelHandle, load_magi2_fitq2_checkpoint
from .model.attention import set_attention_backend
from .model.audio_vae import Magi2AudioVAE
from .model.dit import estimate_activation_vram_bytes
from .model.sampling import (
    Magi2References,
    Magi2Sequence,
    denoise_euler,
    denoise_unipc,
    ensure_preview_figure_tokens,
    extract_preview_figure_special_tokens,
    latent_lengths,
    normalize_preview_prompt,
    refine_preview_latent,
    sample_stream_noise,
)
from .model.turbo_vaed import Magi2VideoVAE
from .quantizer.quantize_magi2 import QUANT_PRESETS, estimate_quantized_plan


_CUSTOM_PATH_OPTION = "<custom path>"
_NONE_TURBO_VAED_OPTION = "<none / use wan_vae>"

# Official SandAI MAGI-2 Flagship Qwen3.5 user-turn rules & marker (matches scripts/build_calib_bundle.py).
_FLAGSHIP_QWEN_RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
_FLAGSHIP_USER_PROMPT_LABEL = "User Prompt:"
_FLAGSHIP_USER_PROMPT_MARKER = "User Prompt:\n"


def _resolve_device(device_choice: str) -> torch.device:
    if device_choice == "cpu":
        return torch.device("cpu")
    if device_choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_choice)


def _get_comfy_folder_roots(folder_key: str) -> list[Path]:
    roots: list[Path] = []
    try:
        import folder_paths  # type: ignore

        for raw in folder_paths.get_folder_paths(folder_key):
            p = Path(raw)
            if p.is_dir():
                roots.append(p)
    except Exception:
        pass
    return roots


def _list_magi2_checkpoints() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for root in _get_comfy_folder_roots("diffusion_models"):
        # 1) Direct subdirectories or subdirectories under MAGI-2* containing magi2_fitq_manifest.json / core.safetensors
        try:
            magi_subdirs = [d for d in sorted(root.iterdir()) if d.is_dir() and "magi" in d.name.lower()]
        except OSError:
            continue
        for base in (root, *magi_subdirs):
            if not base.is_dir():
                continue
            try:
                entries = sorted(base.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                if entry.is_dir() and ((entry / MANIFEST_NAME).is_file() or (entry / CORE_SHARD_NAME).is_file()):
                    rel = entry.relative_to(root).as_posix()
                    if rel not in seen:
                        seen.add(rel)
                        found.append(rel)
                elif (
                    entry.is_file()
                    and entry.suffix == ".safetensors"
                    and ("magi" in entry.name.lower() or base != root)
                ):
                    rel = entry.relative_to(root).as_posix()
                    if rel not in seen:
                        seen.add(rel)
                        found.append(rel)
    found.append(_CUSTOM_PATH_OPTION)
    return found


def _resolve_magi2_checkpoint_path(checkpoint_dir: str, custom_checkpoint_path: str = "") -> str:
    explicit = custom_checkpoint_path.strip()
    if explicit:
        return explicit
    selected = checkpoint_dir.strip()
    if not selected or selected == _CUSTOM_PATH_OPTION:
        raise ValueError(
            "MAGI2ModelLoader requires either a discovered checkpoint in `checkpoint_dir` "
            "or an explicit path in `custom_checkpoint_path`."
        )
    if Path(selected).exists():
        return selected
    for root in _get_comfy_folder_roots("diffusion_models"):
        cand = root / selected
        if cand.exists():
            return str(cand)
    return selected


def _list_turbo_vaed_dirs() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for root in _get_comfy_folder_roots("vae"):
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            cfg_p = entry / "config.json"
            w_p = entry / "model.safetensors"
            if cfg_p.is_file() and w_p.is_file():
                is_turbo = "turbo" in entry.name.lower() or "magi" in entry.name.lower()
                if not is_turbo:
                    try:
                        cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                        is_turbo = "decoder_block_out_channels" in cfg_data
                    except Exception:
                        is_turbo = False
                if is_turbo:
                    rel = entry.relative_to(root).as_posix()
                    if rel not in seen:
                        seen.add(rel)
                        found.append(rel)
    found.extend([_NONE_TURBO_VAED_OPTION, _CUSTOM_PATH_OPTION])
    return found


def _resolve_turbo_vaed_path(turbo_vaed: str = "", turbo_vaed_dir: str = "") -> Optional[str]:
    explicit = turbo_vaed_dir.strip()
    if explicit:
        return explicit
    selected = turbo_vaed.strip()
    if selected == _CUSTOM_PATH_OPTION:
        raise ValueError(
            "MAGI2VideoVAELoader: turbo_vaed='<custom path>' requires a non-empty `turbo_vaed_dir` path."
        )
    if not selected or selected == _NONE_TURBO_VAED_OPTION:
        return None
    if Path(selected).exists():
        return selected
    for root in _get_comfy_folder_roots("vae"):
        cand = root / selected
        if cand.exists():
            return str(cand)
    return selected


def _list_audio_vae_paths() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for root in _get_comfy_folder_roots("vae"):
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            is_audio_dir = entry.is_dir() and (
                (entry / "pretrained_weight" / "ear_vae_44k.pyt").is_file()
                or (entry / "model_config.json").is_file()
                or "ear_vae" in entry.name.lower()
                or "stable_audio" in entry.name.lower()
                or "stable-audio" in entry.name.lower()
            )
            is_audio_file = entry.is_file() and (
                entry.suffix == ".pyt"
                or (
                    entry.suffix in (".safetensors", ".ckpt")
                    and ("ear_vae" in entry.name.lower() or "stable_audio" in entry.name.lower())
                )
            )
            if is_audio_dir or is_audio_file:
                rel = entry.relative_to(root).as_posix()
                if rel not in seen:
                    seen.add(rel)
                    found.append(rel)
    found.append(_CUSTOM_PATH_OPTION)
    return found


def _resolve_audio_vae_path(audio_vae_path: str, custom_audio_vae_path: str = "") -> str:
    explicit = custom_audio_vae_path.strip()
    if explicit:
        return explicit
    selected = audio_vae_path.strip()
    if not selected or selected == _CUSTOM_PATH_OPTION:
        raise ValueError(
            "MAGI2AudioVAELoader requires either a discovered Audio VAE in `audio_vae_path` "
            "or an explicit path in `custom_audio_vae_path`."
        )
    if Path(selected).exists():
        return selected
    for root in _get_comfy_folder_roots("vae"):
        cand = root / selected
        if cand.exists():
            return str(cand)
    return selected


def _autodiscover_ear_vae_stats(resolved_audio_path: str, explicit_stats_path: str) -> Optional[str]:
    explicit = explicit_stats_path.strip()
    if explicit:
        return explicit
    p = Path(resolved_audio_path)
    candidates = (
        p / "audio_latent_stats.safetensors",
        p.parent / "audio_latent_stats.safetensors",
        p.parent.parent / "audio_latent_stats.safetensors",
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _check_comfy_interrupted() -> None:
    try:
        import comfy.model_management as _cmm  # type: ignore

        _cmm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _make_comfy_step_callback(total_steps: int) -> Callable[[int, int], None]:
    pbar = None
    try:
        from comfy.utils import ProgressBar  # type: ignore

        pbar = ProgressBar(max(1, int(total_steps)))
    except Exception:
        pbar = None

    def _on_step(step_done: int, total: int) -> None:
        if pbar is not None:
            pbar.update_absolute(int(step_done), max(1, int(total)))
        _check_comfy_interrupted()

    return _on_step


def _find_subseq(seq: list[int], needle: list[int], after: int = 0) -> int:
    if not needle:
        return after
    limit = len(seq) - len(needle) + 1
    for i in range(max(0, after), limit):
        if seq[i : i + len(needle)] == needle:
            return i
    return -1


def _extract_qwen35_hf_tokenizer(clip: Any) -> Optional[Any]:
    """Return the underlying HF tokenizer when `clip` wraps ComfyUI's Qwen3.5 tokenizer, else None."""
    tok_wrapper = getattr(clip, "tokenizer", None)
    if tok_wrapper is None:
        return None
    clip_attr = getattr(tok_wrapper, "clip", None)
    inner = getattr(tok_wrapper, clip_attr, None) if isinstance(clip_attr, str) else None
    hf_tok = getattr(inner, "tokenizer", None) if inner is not None else None
    if hf_tok is None or not hasattr(hf_tok, "encode") or not hasattr(hf_tok, "get_vocab"):
        return None
    # Only engage chat-template slicing on Qwen-style chat tokenizers (with `<|im_start|>` / `llama_template`).
    if not hasattr(tok_wrapper, "llama_template"):
        return None
    try:
        vocab = hf_tok.get_vocab()
        if "<|im_start|>" not in vocab or "<|im_end|>" not in vocab:
            return None
    except Exception:
        return None
    return hf_tok


def _encode_clip_with_magi2_format(
    clip: Any,
    prompt: str,
    *,
    prompt_format: str = "flagship",
    clip_layer: int = -3,
) -> tuple[torch.Tensor, Any]:
    """Encode prompt via ComfyUI `CLIP` matching official SandAI Flagship/Preview conventions."""
    active_clip = clip
    if int(clip_layer) != 0 and hasattr(clip, "clone") and hasattr(clip, "clip_layer"):
        active_clip = clip.clone()
        active_clip.clip_layer(int(clip_layer))

    fmt = str(prompt_format).strip().lower()
    if fmt not in ("flagship", "preview", "raw"):
        raise ValueError(f"Unsupported MAGI2Conditioning prompt_format={prompt_format!r}; expected 'flagship', 'preview', or 'raw'")

    hf_tok = _extract_qwen35_hf_tokenizer(active_clip)
    prompt_start = 0

    if fmt == "flagship" and hf_tok is not None and not prompt.startswith("<|im_start|>"):
        chat_prompt = f"<|im_start|>user\n{_FLAGSHIP_QWEN_RULES}{_FLAGSHIP_USER_PROMPT_MARKER}{prompt}<|im_end|>\n"
        try:
            tokens = active_clip.tokenize(chat_prompt, skip_template=True)
        except TypeError:
            tokens = active_clip.tokenize(chat_prompt)
        if isinstance(tokens, dict) and tokens:
            first_key = next(iter(tokens))
            batch0 = tokens[first_key][0] if tokens[first_key] else []
            token_ids = [int(t[0]) for t in batch0 if isinstance(t, (tuple, list)) and isinstance(t[0], int)]
            label_ids = hf_tok.encode(_FLAGSHIP_USER_PROMPT_LABEL, add_special_tokens=False)
            delim_ids = hf_tok.encode("\n", add_special_tokens=False)
            label_pos = _find_subseq(token_ids, label_ids)
            if label_pos >= 0:
                sep = label_pos + len(label_ids)
                if delim_ids and token_ids[sep : sep + len(delim_ids)] == delim_ids:
                    prompt_start = sep + len(delim_ids)
                else:
                    prompt_start = sep
    elif fmt == "preview":
        norm_prompt = normalize_preview_prompt(prompt)
        if hf_tok is not None:
            try:
                tokens = active_clip.tokenize(norm_prompt, skip_template=True)
            except TypeError:
                tokens = active_clip.tokenize(norm_prompt)
        else:
            tokens = active_clip.tokenize(norm_prompt)
    else:
        tokens = active_clip.tokenize(prompt)

    cond_out = active_clip.encode_from_tokens_scheduled(tokens)
    text_tensor = cond_out[0][0]
    if text_tensor.ndim == 3:
        text_tensor = text_tensor[0]
    if prompt_start > 0 and prompt_start < int(text_tensor.shape[0]):
        text_tensor = text_tensor[prompt_start:]
    return text_tensor, tokens


class MAGI2PlanInfo:
    """Zero-weight-load FITQ 2.0 size, VRAM scratch, and NVMe streaming estimator for MAGI-2 variants."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "variant": (["preview", "flagship", "refiner"], {"default": "preview"}),
                "preset": (list(QUANT_PRESETS.keys()), {"default": "balanced"}),
                "expert_code_override": (
                    ["auto", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq6"],
                    {"default": "auto"},
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("plan_json",)
    FUNCTION = "compute_plan"
    CATEGORY = "MAGI2-FITQ"

    def compute_plan(self, variant: str, preset: str, expert_code_override: str) -> tuple[str]:
        cfg = (
            magi2_preview_config()
            if variant == "preview"
            else magi2_refiner_config()
            if variant == "refiner"
            else magi2_flagship_config()
        )
        override = None if expert_code_override == "auto" else expert_code_override
        plan = estimate_quantized_plan(cfg, preset, expert_code_override=override)
        return (json.dumps(plan, indent=2),)


class MAGI2ModelLoader:
    """Load a layer-sharded MAGI-2 / MAGI-2-preview FITQ 2.0 checkpoint with Resident or NVMe Streaming."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        ckpt_choices = _list_magi2_checkpoints()
        return {
            "required": {
                "checkpoint_dir": (
                    ckpt_choices,
                    {
                        "default": ckpt_choices[0],
                        "tooltip": "Select a discovered MAGI-2 FITQ 2.0 checkpoint directory or single unified .safetensors file (or '<custom path>' + custom_checkpoint_path).",
                    },
                ),
                "load_mode": (
                    ["auto", "hybrid", "nvme_streaming", "resident"],
                    {
                        "default": "auto",
                        "tooltip": "'auto' selects resident/hybrid/nvme_streaming strictly within ram_cache_gb & ram_reserve_gb; explicit 'resident' forces full host-RAM loading.",
                    },
                ),
                "head_buffer_slots": ([2, 1], {"default": 2}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "verify_hashes": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "core_offload": (
                    ["auto", "none", "layer"],
                    {
                        "default": "auto",
                        "tooltip": "CPU-to-GPU per-layer Core offloading for low-VRAM GPUs (e.g. 4-12 GB VRAM). 'auto' enables when core + variant headroom exceeds free VRAM.",
                    },
                ),
                "activation_offload": (
                    ["auto", "none", "cpu"],
                    {
                        "default": "auto",
                        "tooltip": "Keep full-sequence activations and sampling state in host CPU RAM for 4-6 GB VRAM GPUs. 'auto' enables automatically when VRAM is constrained.",
                    },
                ),
                "core_streaming": (
                    ["auto", "resident", "nvme_streaming"],
                    {
                        "default": "auto",
                        "tooltip": "Stream core transformer layers on demand from disk via os.pread to fit Flagship 482B inside 30 GB host RAM. 'auto' enables when host RAM is tight.",
                    },
                ),
                "expected_sha256": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional trusted SHA-256 hex digest for verify_hashes=True on a single unified .safetensors file (or place a sibling <file>.sha256 sidecar next to it).",
                    },
                ),
                "attention_backend": (
                    ["auto", "sage", "flash", "sdpa"],
                    {
                        "default": "auto",
                        "tooltip": "Attention kernel backend ('auto' uses SageAttention 2 on SM80+ when installed, else FlashAttention-2 / SDPA).",
                    },
                ),
                "performance_mode": (
                    ["auto", "legacy", "high_vram"],
                    {
                        "default": "auto",
                        "tooltip": "Execution policy ('legacy' forces original low-VRAM path; 'auto' keeps 4-12GB on legacy VRAM and enables High-VRAM optimizations on >=16GB GPUs).",
                    },
                ),
                "gpu_cache_gb": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 512.0,
                        "step": 0.5,
                        "tooltip": "Static packed MoE GPU VRAM cache budget in GiB (-1 = auto on >=16GB GPUs, 0 = disabled).",
                    },
                ),
                "ram_cache_gb": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1024.0,
                        "step": 1.0,
                        "tooltip": "Host-RAM MoE layer cache budget in GiB (-1 = auto, 0 = disable RAM caching under load_mode='auto', >0 = explicit cap respected by auto & hybrid).",
                    },
                ),
                "ram_reserve_gb": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 256.0,
                        "step": 1.0,
                        "tooltip": "Host RAM safety reserve floor in GiB (-1 = auto; enforced by load_mode='auto' and 'hybrid').",
                    },
                ),
                "moe_workspace_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 32.0,
                        "step": 0.5,
                        "tooltip": "High-VRAM MoE activation workspace cap in GiB (0 = auto smart cap).",
                    },
                ),
                "gemm_autotune": (
                    ["auto", "disabled", "enabled"],
                    {
                        "default": "auto",
                        "tooltip": "Projection-aware Triton Grouped INT8 GEMM autotuning (High-VRAM >=16GB GPUs only; always disabled on 4-12GB Legacy).",
                    },
                ),
                "io_threads": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Parallel os.pread NVMe stripe threads (0 = auto up to 4).",
                    },
                ),
                "cache_placement": (
                    ["spaced", "contiguous"],
                    {
                        "default": "spaced",
                        "tooltip": "Tiered GPU/RAM/SSD layer placement ('spaced' spreads SSD layers evenly to maximize async prefetch overlap).",
                    },
                ),
                "moe_devices": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional single-process Head-Parallel Multi-GPU MoE devices ('' = single GPU, 'auto' = all CUDA GPUs on non-legacy, 'all' = all visible CUDA GPUs, or comma-separated e.g. '0,1' / 'cuda:0,cuda:1,cuda:2,cuda:3').",
                    },
                ),
                "custom_checkpoint_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit path to a layer-sharded checkpoint directory or unified .safetensors file (overrides checkpoint_dir when non-empty).",
                    },
                ),
                "moe_execution_mode": (
                    ["auto", "expert_major", "token_major"],
                    {
                        "default": "auto",
                        "tooltip": "MoE execution backend ('auto' selects hardware-verified Expert-Major policy: D_64 on <=12 GB, D_128 on 16 GB & 2x24 GB multi-GPU, full-head Mode C on 1x24+ GB; 'token_major' forces legacy backend).",
                    },
                ),
                "expert_group_size": (
                    ["auto", "16", "32", "64", "128", "256"],
                    {
                        "default": "auto",
                        "tooltip": "Optional override for Expert-Major grouped decode size ('auto' follows hardware policy).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("magi2_model",)
    FUNCTION = "load_model"
    CATEGORY = "MAGI2-FITQ"

    def load_model(
        self,
        checkpoint_dir: str,
        load_mode: str,
        head_buffer_slots: int,
        device: str,
        dtype: str,
        verify_hashes: bool,
        core_offload: str = "auto",
        activation_offload: str = "auto",
        core_streaming: str = "auto",
        expected_sha256: str = "",
        attention_backend: str = "auto",
        performance_mode: str = "auto",
        gpu_cache_gb: float = -1.0,
        ram_cache_gb: float = -1.0,
        ram_reserve_gb: float = -1.0,
        moe_workspace_gb: float = 0.0,
        gemm_autotune: str = "auto",
        io_threads: int = 0,
        cache_placement: str = "spaced",
        moe_devices: str = "",
        custom_checkpoint_path: str = "",
        moe_execution_mode: str = "auto",
        expert_group_size: str = "auto",
    ) -> tuple[Magi2ModelHandle]:
        set_attention_backend(attention_backend)  # type: ignore[arg-type]
        get_fitq_interop().ensure_comfy_bridge_installed()
        for fname, fval in (
            ("gpu_cache_gb", gpu_cache_gb),
            ("ram_cache_gb", ram_cache_gb),
            ("ram_reserve_gb", ram_reserve_gb),
            ("moe_workspace_gb", moe_workspace_gb),
        ):
            fv = float(fval)
            if not math.isfinite(fv):
                raise ValueError(f"MAGI2ModelLoader.{fname} must be a finite float, got {fval!r}")
        resolved_ckpt = _resolve_magi2_checkpoint_path(checkpoint_dir, custom_checkpoint_path)
        dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
        exp_sha = expected_sha256.strip() or None
        parsed_group: Any = (
            "auto" if str(expert_group_size).strip().lower() == "auto" else int(str(expert_group_size).strip())
        )
        handle = load_magi2_fitq2_checkpoint(
            resolved_ckpt,
            load_mode=load_mode,
            core_offload=core_offload,
            activation_offload=activation_offload,
            core_streaming=core_streaming,
            head_buffer_slots=int(head_buffer_slots),
            device=_resolve_device(device),
            dtype=dt,
            verify_hashes=bool(verify_hashes),
            expected_sha256=exp_sha,
            performance_mode=performance_mode,  # type: ignore[arg-type]
            gpu_cache_gb=float(gpu_cache_gb),
            ram_cache_gb=float(ram_cache_gb),
            ram_reserve_gb=float(ram_reserve_gb),
            moe_workspace_gb=float(moe_workspace_gb),
            gemm_autotune=gemm_autotune,  # type: ignore[arg-type]
            io_threads=None if int(io_threads) <= 0 else int(io_threads),
            placement=cache_placement,  # type: ignore[arg-type]
            moe_devices=moe_devices.strip() or None,
            moe_execution_mode=moe_execution_mode,  # type: ignore[arg-type]
            expert_group_size=parsed_group,
        )
        return (handle,)


_CUSTOM_LORA_OPTION = "<custom path>"


def _list_comfy_loras() -> list[str]:
    options = [_CUSTOM_LORA_OPTION]
    try:
        import folder_paths  # type: ignore

        names = folder_paths.get_filename_list("loras")
        if names:
            options.extend(str(n) for n in names)
    except Exception:
        pass
    return options


def _resolve_lora_path(lora_name: str, lora_path: str) -> str:
    explicit = lora_path.strip()
    if explicit:
        return explicit
    selected = lora_name.strip()
    if not selected or selected == _CUSTOM_LORA_OPTION:
        raise ValueError(
            "MAGI2FITQLoRALoader requires either a LoRA selected in `lora_name` or an explicit `lora_path`."
        )
    try:
        import folder_paths  # type: ignore

        resolved = folder_paths.get_full_path("loras", selected)
        if resolved:
            return str(resolved)
    except Exception:
        pass
    return selected


class MAGI2FITQLoRALoader:
    """Attach a PEFT/Kohya/ComfyUI LoRA at runtime to a MAGI-2 FITQ 2.0 model without dequantizing base weights."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "magi2_model": ("MAGI2_MODEL",),
                "lora_name": (
                    _list_comfy_loras(),
                    {
                        "default": _CUSTOM_LORA_OPTION,
                        "tooltip": "Select a .safetensors LoRA from ComfyUI's models/loras folder, or leave '<custom path>' and specify lora_path below.",
                    },
                ),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "LoRA strength multiplier for core transformer linears (attention, dense MLP, MoE split/merge/shared/modality, adapters).",
                    },
                ),
            },
            "optional": {
                "strength_moe": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "Separate LoRA strength multiplier for routed MoE expert weights (W_gate_up / W_down).",
                    },
                ),
                "lora_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit path to a .safetensors LoRA file (overrides lora_name when non-empty).",
                    },
                ),
                "strict_keys": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Raise an error if the LoRA checkpoint contains unrecognized module keys.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("magi2_model",)
    FUNCTION = "load_lora"
    CATEGORY = "MAGI2-FITQ"

    def load_lora(
        self,
        magi2_model: Magi2ModelHandle,
        lora_name: str,
        strength_model: float,
        strength_moe: float = 1.0,
        lora_path: str = "",
        strict_keys: bool = False,
    ) -> tuple[Magi2ModelHandle]:
        sm = float(strength_model)
        smoe = float(strength_moe)
        if not math.isfinite(sm) or not math.isfinite(smoe):
            raise ValueError(
                f"MAGI2FITQLoRALoader strengths must be finite floats, got strength_model={sm}, strength_moe={smoe}"
            )
        if sm == 0.0 and smoe == 0.0:
            return (magi2_model,)
        resolved_path = _resolve_lora_path(lora_name, lora_path)
        patched = apply_lora_to_handle(
            magi2_model,
            resolved_path,
            strength_model=sm,
            strength_moe=smoe,
            strict_keys=bool(strict_keys),
        )
        if patched.lora_stack is not None:
            summary = patched.lora_stack.summary()
            logging.info(
                "MAGI2FITQLoRALoader applied %s (linear_targets=%d, moe_head_targets=%d, total_mb=%.3f)",
                resolved_path,
                summary["linear_targets"],
                summary["moe_head_targets"],
                summary["total_mb"],
            )
        return (patched,)


class MAGI2VideoVAELoader:
    """Attach ComfyUI's native Wan2.2 VAE (encode/decode) and/or built-in MAGI-2-TurboVAED (fast decode)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        turbo_choices = _list_turbo_vaed_dirs()
        return {
            "required": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
            },
            "optional": {
                "wan_vae": ("VAE",),
                "turbo_vaed": (
                    turbo_choices,
                    {
                        "default": turbo_choices[0],
                        "tooltip": "Select a discovered MAGI-2-TurboVAED folder under models/vae/ (or '<none / use wan_vae>' / '<custom path>' + turbo_vaed_dir).",
                    },
                ),
                "turbo_vaed_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit path to a MAGI-2-TurboVAED directory or model.safetensors (overrides turbo_vaed when non-empty).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_VIDEO_VAE",)
    RETURN_NAMES = ("video_vae",)
    FUNCTION = "load_video_vae"
    CATEGORY = "MAGI2-FITQ"

    def load_video_vae(
        self,
        device: str,
        dtype: str,
        wan_vae: Any = None,
        turbo_vaed: str = _NONE_TURBO_VAED_OPTION,
        turbo_vaed_dir: str = "",
    ) -> tuple[Magi2VideoVAE]:
        dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
        vdir = _resolve_turbo_vaed_path(turbo_vaed, turbo_vaed_dir)
        if wan_vae is None and vdir is None:
            raise ValueError(
                "MAGI2VideoVAELoader requires either a connected `wan_vae` or a selected `turbo_vaed` / `turbo_vaed_dir`."
            )
        vae = Magi2VideoVAE.from_paths(
            wan_vae=wan_vae,
            turbo_vaed_dir=vdir,
            device=_resolve_device(device),
            dtype=dt,
        )
        return (vae,)


class MAGI2AudioVAELoader:
    """Load Stable Audio Open VAE (Preview) or EAR-VAE 44.1 kHz stereo (Flagship) strictly in FP32."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        audio_choices = _list_audio_vae_paths()
        return {
            "required": {
                "audio_vae_path": (
                    audio_choices,
                    {
                        "default": audio_choices[0],
                        "tooltip": "Select a discovered EAR_VAE or Stable Audio Open VAE under models/vae/ (or '<custom path>' + custom_audio_vae_path).",
                    },
                ),
                "vae_type": (["auto", "stable_audio_open", "ear_vae"], {"default": "auto"}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            },
            "optional": {
                "audio_latent_stats_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional path to EAR-VAE audio_latent_stats.safetensors (auto-detected when placed alongside EAR_VAE).",
                    },
                ),
                "custom_audio_vae_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional explicit path to an Audio VAE directory or checkpoint file (overrides audio_vae_path when non-empty).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_AUDIO_VAE",)
    RETURN_NAMES = ("audio_vae",)
    FUNCTION = "load_audio_vae"
    CATEGORY = "MAGI2-FITQ"

    def load_audio_vae(
        self,
        audio_vae_path: str,
        vae_type: str,
        device: str,
        audio_latent_stats_path: str = "",
        custom_audio_vae_path: str = "",
    ) -> tuple[Magi2AudioVAE]:
        resolved_path = _resolve_audio_vae_path(audio_vae_path, custom_audio_vae_path)
        stats_p = _autodiscover_ear_vae_stats(resolved_path, audio_latent_stats_path)
        vae = Magi2AudioVAE.from_checkpoint(
            resolved_path,
            vae_type=vae_type,
            stats_path=stats_p,
            device=_resolve_device(device),
        )
        return (vae,)


class MAGI2EmptyAVLatent:
    """Create initial unified video + audio Gaussian noise latents matching MAGI-2 variant schedules."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "magi2_model": ("MAGI2_MODEL",),
                "width": ("INT", {"default": 896, "min": 64, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 16}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 30.0, "step": 0.5}),
                "fps": ([25.0, 12.5], {"default": 25.0}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "use_model_defaults": ("BOOLEAN", {"default": True}),
                "audio_vae": ("MAGI2_AUDIO_VAE",),
            },
        }

    RETURN_TYPES = ("MAGI2_LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "create_latent"
    CATEGORY = "MAGI2-FITQ"

    def create_latent(
        self,
        magi2_model: Magi2ModelHandle,
        width: int,
        height: int,
        seconds: float,
        fps: float,
        seed: int,
        use_model_defaults: bool = True,
        audio_vae: Magi2AudioVAE | None = None,
    ) -> tuple[dict[str, Any]]:
        cfg = magi2_model.config
        used_fps = float(cfg.sampling.default_fps) if use_model_defaults else float(fps)
        audio_fps = float(audio_vae.latent_fps if audio_vae is not None else cfg.sampling.audio_latent_fps)
        if not math.isfinite(used_fps) or used_fps <= 0.0:
            raise ValueError(f"MAGI2EmptyAVLatent requires positive finite fps, got {used_fps}")
        if not math.isfinite(audio_fps) or audio_fps <= 0.0:
            raise ValueError(f"MAGI2EmptyAVLatent requires positive finite audio_latent_fps, got {audio_fps}")
        stride_t, stride_h, stride_w = cfg.sampling.vae_stride
        vid_t, aud_len = latent_lengths(seconds, used_fps, cfg, audio_latent_fps=audio_fps)
        grid = (vid_t, height // stride_h, width // stride_w)
        video_noise = sample_stream_noise((cfg.video_in_channels, *grid), seed=seed, stream="base_video")
        audio_noise = sample_stream_noise((aud_len, cfg.audio_in_channels), seed=seed, stream="base_audio")
        return (
            {
                "video": video_noise,
                "audio": audio_noise,
                "grid": grid,
                "fps": used_fps,
                "audio_latent_fps": float(audio_fps),
                "width": int(width),
                "height": int(height),
            },
        )


class MAGI2PreviewFigureTokens:
    """Extract SandAI MAGI-2-preview `<Figure N>` special-token embeddings from `CLIP` + `prompt`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 16}),
            }
        }

    RETURN_TYPES = ("STRING", "TENSOR")
    RETURN_NAMES = ("prompt_with_figures", "ref_image_special_tokens")
    FUNCTION = "extract"
    CATEGORY = "MAGI2-FITQ"

    def extract(self, clip: Any, prompt: str, num_images: int) -> tuple[str, torch.Tensor]:
        full_prompt = ensure_preview_figure_tokens(prompt, int(num_images))
        tokens = clip.tokenize(full_prompt)
        cond_out = clip.encode_from_tokens_scheduled(tokens)
        text_tensor = cond_out[0][0]
        if text_tensor.ndim == 3:
            text_tensor = text_tensor[0]
        pooled = extract_preview_figure_special_tokens(
            full_prompt, text_tensor, int(num_images), clip=clip, encoded_tokens=tokens
        )
        return (full_prompt, torch.cat(pooled, dim=0))


class MAGI2Conditioning:
    """Package Qwen3.5 text conditioning + optional I2V first frame & R2V reference latents."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "video_vae": ("MAGI2_VIDEO_VAE",),
                "audio_vae": ("MAGI2_AUDIO_VAE",),
                "first_frame": ("IMAGE",),
                "ref_image": ("IMAGE",),
                "ref_image_special_token_embedding": ("TENSOR",),
                "extract_preview_figure_tokens": ("BOOLEAN", {"default": False}),
                "ref_audio": ("AUDIO",),
                "prompt_format": (
                    ["flagship", "preview", "raw"],
                    {
                        "default": "flagship",
                        "tooltip": "'flagship' applies SandAI MAGI-2 Flagship Qwen3.5 rules wrapper and slices tokens from 'User Prompt:\\n' onward; 'preview' normalizes prompt with skip_template; 'raw' passes prompt unmodified.",
                    },
                ),
                "clip_layer": (
                    "INT",
                    {
                        "default": -3,
                        "min": -64,
                        "max": 0,
                        "step": 1,
                        "tooltip": "Qwen3.5 hidden layer index (-3 = official MAGI-2 Layer 61 / hidden_states[-3]; 0 = leave CLIP unchanged).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    CATEGORY = "MAGI2-FITQ"

    def encode(
        self,
        clip: Any,
        prompt: str,
        video_vae: Magi2VideoVAE | None = None,
        audio_vae: Magi2AudioVAE | None = None,
        first_frame: torch.Tensor | None = None,
        ref_image: torch.Tensor | None = None,
        ref_image_special_token_embedding: torch.Tensor | None = None,
        extract_preview_figure_tokens: bool = False,
        ref_audio: dict[str, Any] | None = None,
        prompt_format: str = "flagship",
        clip_layer: int = -3,
    ) -> tuple[dict[str, Any]]:
        num_ref_imgs = int(ref_image.shape[0]) if ref_image is not None else 0
        used_prompt = (
            ensure_preview_figure_tokens(prompt, num_ref_imgs)
            if (extract_preview_figure_tokens and num_ref_imgs > 0 and ref_image_special_token_embedding is None)
            else prompt
        )
        effective_format = (
            "preview"
            if (extract_preview_figure_tokens and num_ref_imgs > 0 and prompt_format == "flagship")
            else prompt_format
        )
        text_tensor, tokens = _encode_clip_with_magi2_format(
            clip,
            used_prompt,
            prompt_format=effective_format,
            clip_layer=int(clip_layer),
        )

        ff_lat = None
        if first_frame is not None:
            if video_vae is None:
                raise ValueError("`first_frame` was provided to MAGI2Conditioning, but `video_vae` is not connected")
            if first_frame.ndim != 4 or int(first_frame.shape[0]) != 1:
                raise ValueError(
                    f"`first_frame` must be a single image tensor [1, H, W, C], got {tuple(first_frame.shape)}"
                )
            ff_lat = video_vae.encode_images(first_frame)

        refs = Magi2References()
        if ref_image_special_token_embedding is not None and ref_image is None:
            raise ValueError("`ref_image_special_token_embedding` was provided without `ref_image`")
        if ref_image is not None:
            if video_vae is None:
                raise ValueError("`ref_image` was provided to MAGI2Conditioning, but `video_vae` is not connected")
            if ref_image.ndim != 4 or int(ref_image.shape[0]) <= 0:
                raise ValueError(f"`ref_image` must have shape [M, H, W, C] with M >= 1, got {tuple(ref_image.shape)}")
            for i in range(num_ref_imgs):
                refs.images.append(video_vae.encode_images(ref_image[i : i + 1]))

            if ref_image_special_token_embedding is not None:
                tok = ref_image_special_token_embedding.detach().cpu()
                if tok.ndim == 1:
                    tok = tok.unsqueeze(0)
                if (
                    tok.ndim != 2
                    or int(tok.shape[0]) != num_ref_imgs
                    or not tok.is_floating_point()
                    or not torch.isfinite(tok).all()
                    or int(tok.shape[1]) != int(text_tensor.shape[-1])
                ):
                    raise ValueError(
                        f"`ref_image_special_token_embedding` must be a finite float tensor of shape "
                        f"[{num_ref_imgs}, {int(text_tensor.shape[-1])}], "
                        f"got {tok.dtype} {tuple(ref_image_special_token_embedding.shape)}"
                    )
                for i in range(num_ref_imgs):
                    refs.image_special_tokens.append(tok[i : i + 1])
            elif extract_preview_figure_tokens:
                refs.image_special_tokens.extend(
                    extract_preview_figure_special_tokens(
                        used_prompt, text_tensor, num_ref_imgs, clip=clip, encoded_tokens=tokens
                    )
                )
        if ref_audio is not None:
            if audio_vae is None:
                raise ValueError("`ref_audio` was provided to MAGI2Conditioning, but `audio_vae` is not connected")
            wav = ref_audio["waveform"]
            if wav.ndim == 3:
                wav = wav[0]
            if wav.ndim == 1:
                wav = wav.unsqueeze(0)
            if wav.shape[0] == 1:
                wav = wav.repeat(2, 1)
            in_sr = int(ref_audio.get("sample_rate", audio_vae.sample_rate))
            target_sr = int(audio_vae.sample_rate)
            if in_sr != target_sr and wav.shape[-1] > 0:
                new_len = max(1, int(round(wav.shape[-1] * float(target_sr) / float(in_sr))))
                wav = F.interpolate(
                    wav.float().unsqueeze(0), size=new_len, mode="linear", align_corners=False
                ).squeeze(0)
            refs.audios.append(audio_vae.encode(wav))
            refs.audio_parents.append(-1)

        return (
            {
                "text": text_tensor.detach().cpu(),
                "first_frame": None if ff_lat is None else ff_lat.detach().cpu(),
                "refs": refs,
            },
        )


class MAGI2Sampler:
    """Euler Dual-Shift Flow-Matching Sampler for MAGI-2 (CFG-free) and MAGI-2-preview (dual CFG)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "magi2_model": ("MAGI2_MODEL",),
                "positive": ("MAGI2_COND",),
                "av_latent": ("MAGI2_LATENT",),
                "steps": ("INT", {"default": 16, "min": 1, "max": 200}),
                "video_shift": ("FLOAT", {"default": 7.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "video_cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "audio_cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 15.0, "step": 0.1}),
            },
            "optional": {
                "negative": ("MAGI2_COND",),
                "use_model_defaults": ("BOOLEAN", {"default": True}),
                "use_ref_for_uncond": (["auto", "true", "false"], {"default": "auto"}),
                "scheduler": (["euler", "unipc"], {"default": "euler"}),
                "cfg_trick_frames": ("INT", {"default": 0, "min": 0, "max": 256}),
                "cfg_trick_value": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 15.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("MAGI2_LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "sample"
    CATEGORY = "MAGI2-FITQ"

    def sample(
        self,
        magi2_model: Magi2ModelHandle,
        positive: dict[str, Any],
        av_latent: dict[str, Any],
        steps: int,
        video_shift: float,
        audio_shift: float,
        video_cfg: float,
        audio_cfg: float,
        negative: dict[str, Any] | None = None,
        use_model_defaults: bool = True,
        use_ref_for_uncond: str = "auto",
        scheduler: str = "euler",
        cfg_trick_frames: int = 0,
        cfg_trick_value: float = 2.0,
    ) -> tuple[dict[str, Any]]:
        model = magi2_model.model
        cfg = magi2_model.config
        if use_model_defaults:
            steps = cfg.sampling.num_inference_steps
            video_shift = cfg.sampling.video_shift
            audio_shift = cfg.sampling.audio_shift
            video_cfg = cfg.sampling.video_guidance_scale
            audio_cfg = cfg.sampling.audio_guidance_scale

        needs_cfg = (float(video_cfg) != 1.0) or (float(audio_cfg) != 1.0)
        if needs_cfg and negative is None:
            raise ValueError(
                f"video_cfg={video_cfg} / audio_cfg={audio_cfg} requires `negative` conditioning to be connected "
                "(or set both guidance scales to 1.0 for CFG-free sampling)."
            )

        dev = model.sampling_device
        grid = tuple(av_latent["grid"])
        fps = float(av_latent["fps"])
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"av_latent['fps'] must be positive and finite, got {fps}")
        audio_latent_fps = av_latent.get("audio_latent_fps")
        if audio_latent_fps is not None:
            afps_f = float(audio_latent_fps)
            if not math.isfinite(afps_f) or afps_f <= 0.0:
                raise ValueError(f"av_latent['audio_latent_fps'] must be positive and finite, got {audio_latent_fps}")
            audio_latent_fps = afps_f
        video = av_latent["video"].to(dev)
        audio = av_latent["audio"].to(dev)

        first_frame = positive.get("first_frame")
        if first_frame is not None:
            if tuple(first_frame.shape[-2:]) != (int(grid[1]), int(grid[2])):
                raise ValueError(
                    f"first_frame spatial latent shape {tuple(first_frame.shape[-2:])} != av_latent grid {(int(grid[1]), int(grid[2]))}"
                )

        pos_seq = Magi2Sequence(
            cfg,
            grid=grid,
            fps=fps,
            audio_len=int(audio.shape[0]),
            text=positive["text"],
            refs=positive.get("refs"),
            audio_latent_fps=audio_latent_fps,
            device=dev,
        )
        if dev.type == "cuda":
            est_act = estimate_activation_vram_bytes(cfg, pos_seq.total, dtype=model.compute_dtype)
            try:
                free_vram, _ = torch.cuda.mem_get_info(dev)
                if est_act > int(free_vram):
                    logging.warning(
                        "MAGI2Sampler activation estimate (%.2f GiB for %d tokens on %s) exceeds free VRAM (%.2f GiB); "
                        "consider reducing resolution/duration or setting head_buffer_slots=1.",
                        est_act / (1024 ** 3),
                        pos_seq.total,
                        cfg.variant,
                        free_vram / (1024 ** 3),
                    )
            except RuntimeError:
                pass
        neg_seq = None
        if needs_cfg and negative is not None:
            keep_ref_uncond = (
                cfg.sampling.use_ref_for_uncond
                if use_ref_for_uncond == "auto"
                else (use_ref_for_uncond == "true")
            )
            neg_refs = negative.get("refs")
            neg_refs_empty = (
                neg_refs is None
                or (not neg_refs.audios and not neg_refs.images and not neg_refs.videos)
            )
            if keep_ref_uncond and neg_refs_empty:
                neg_refs = positive.get("refs")
            elif not keep_ref_uncond and use_ref_for_uncond == "false":
                neg_refs = None
            neg_seq = Magi2Sequence(
                cfg,
                grid=grid,
                fps=fps,
                audio_len=int(audio.shape[0]),
                text=negative["text"],
                refs=neg_refs,
                audio_latent_fps=audio_latent_fps,
                device=dev,
            )

        _check_comfy_interrupted()
        denoise_fn = denoise_unipc if scheduler == "unipc" else denoise_euler
        out_v, out_a = denoise_fn(
            model,
            pos_seq,
            video=video,
            audio=audio,
            first_frame=first_frame,
            steps=int(steps),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
            neg_seq=neg_seq,
            video_cfg_scale=float(video_cfg),
            audio_cfg_scale=float(audio_cfg),
            video_cfg_trick_frames=int(cfg_trick_frames),
            video_cfg_trick_value=float(cfg_trick_value),
            step_callback=_make_comfy_step_callback(int(steps)),
        )
        return (
            {
                **av_latent,
                "video": out_v.detach().cpu(),
                "audio": out_a.detach().cpu(),
            },
        )


class MAGI2Refiner:
    """Official SandAI Stage-2 MAGI-2-Refiner (2x temporal + spatial upscale + ZeroSNR noise + UniPC)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "refiner_model": ("MAGI2_MODEL",),
                "positive": ("MAGI2_COND",),
                "av_latent": ("MAGI2_LATENT",),
                "refiner_width": ("INT", {"default": 1920, "min": 128, "max": 2048, "step": 16}),
                "refiner_height": ("INT", {"default": 1088, "min": 128, "max": 2048, "step": 16}),
                "steps": ("INT", {"default": 5, "min": 1, "max": 50}),
                "shift": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "noise_value": ("INT", {"default": 220, "min": 0, "max": 999}),
                "video_cfg": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "negative": ("MAGI2_COND",),
                "cfg_trick_frames": ("INT", {"default": 13, "min": 0, "max": 256}),
                "cfg_trick_value": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 15.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("MAGI2_LATENT",)
    RETURN_NAMES = ("av_latent",)
    FUNCTION = "refine"
    CATEGORY = "MAGI2-FITQ"

    def refine(
        self,
        refiner_model: Magi2ModelHandle,
        positive: dict[str, Any],
        av_latent: dict[str, Any],
        refiner_width: int,
        refiner_height: int,
        steps: int,
        shift: float,
        noise_value: int,
        video_cfg: float,
        seed: int,
        negative: dict[str, Any] | None = None,
        cfg_trick_frames: int = 13,
        cfg_trick_value: float = 2.0,
    ) -> tuple[dict[str, Any]]:
        model = refiner_model.model
        cfg = refiner_model.config
        dev = model.sampling_device
        stage1_v = av_latent["video"].to(dev)
        neg_text = None if negative is None else negative["text"]
        _check_comfy_interrupted()
        refined_v = refine_preview_latent(
            model,
            stage1_v,
            pos_text=positive["text"],
            neg_text=neg_text,
            refiner_height=int(refiner_height),
            refiner_width=int(refiner_width),
            steps=int(steps),
            shift=float(shift),
            noise_value=int(noise_value),
            video_cfg_scale=float(video_cfg),
            video_cfg_trick_frames=int(cfg_trick_frames),
            video_cfg_trick_value=float(cfg_trick_value),
            seed=int(seed),
            step_callback=_make_comfy_step_callback(int(steps)),
        )
        t_ref, h_ref, w_ref = int(refined_v.shape[1]), int(refined_v.shape[2]), int(refined_v.shape[3])
        return (
            {
                **av_latent,
                "video": refined_v.detach().cpu(),
                "grid": (t_ref, h_ref, w_ref),
                "fps": float(cfg.sampling.default_fps),
                "width": int(w_ref * cfg.sampling.vae_stride[2]),
                "height": int(h_ref * cfg.sampling.vae_stride[1]),
            },
        )


class MAGI2AVDecode:
    """Decode MAGI-2 unified video + audio latents into ComfyUI `IMAGE` and `AUDIO` outputs."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "av_latent": ("MAGI2_LATENT",),
                "video_vae": ("MAGI2_VIDEO_VAE",),
                "audio_vae": ("MAGI2_AUDIO_VAE",),
                "convert_chunk_frames": (
                    "INT",
                    {
                        "default": 16,
                        "min": 1,
                        "max": 128,
                        "tooltip": "Frame chunk size for output tensor FP32/CPU conversion (not causal VAE decoder tiling).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "decode"
    CATEGORY = "MAGI2-FITQ"

    def decode(
        self,
        av_latent: dict[str, Any],
        video_vae: Magi2VideoVAE,
        audio_vae: Magi2AudioVAE,
        convert_chunk_frames: int = 16,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        fps = float(av_latent.get("fps", 25.0))
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"MAGI2AVDecode requires positive finite av_latent['fps'], got {fps}")
        sample_rate_int = require_strict_int(
            getattr(audio_vae, "sample_rate", None), "audio_vae.sample_rate", min_val=1
        )
        downsampling_ratio_int = require_strict_int(
            getattr(audio_vae, "downsampling_ratio", None), "audio_vae.downsampling_ratio", min_val=1
        )
        try:
            vae_afps = float(audio_vae.latent_fps)
        except Exception as exc:
            raise ValueError(f"MAGI2AVDecode failed to evaluate audio_vae.latent_fps: {exc}") from exc
        if not math.isfinite(vae_afps) or vae_afps <= 0.0:
            raise ValueError(f"MAGI2AVDecode requires positive finite audio_vae.latent_fps, got {vae_afps}")

        lat_afps = av_latent.get("audio_latent_fps")
        if lat_afps is not None:
            afps_f = float(lat_afps)
            if not math.isfinite(afps_f) or afps_f <= 0.0:
                raise ValueError(f"MAGI2AVDecode requires positive finite av_latent['audio_latent_fps'], got {lat_afps}")
            if abs(afps_f - vae_afps) / max(vae_afps, 1e-6) > 0.01:
                logging.warning(
                    "MAGI2AVDecode audio latent rate mismatch before decode: latent audio_latent_fps=%.4f Hz vs "
                    "connected audio_vae.latent_fps=%.4f Hz",
                    afps_f,
                    vae_afps,
                )

        images = video_vae.decode_video(av_latent["video"], convert_chunk_frames=int(convert_chunk_frames))
        waveform = audio_vae.decode(av_latent["audio"])  # [2, S]
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)  # ComfyUI AUDIO format: [B, C, S]
        if images.shape[0] <= 0 or waveform.shape[-1] <= 0:
            raise ValueError(
                f"MAGI2AVDecode produced empty decoded output: video_frames={int(images.shape[0])}, "
                f"audio_samples={int(waveform.shape[-1])}"
            )
        vid_sec = float(images.shape[0]) / fps
        aud_sec = float(waveform.shape[-1]) / float(sample_rate_int)
        tol_sec = (1.0 / fps) + (float(downsampling_ratio_int) / float(sample_rate_int)) + 1e-3
        drift = abs(vid_sec - aud_sec)
        if drift > tol_sec:
            logging.warning(
                "MAGI2AVDecode AV duration mismatch: video=%.3fs (%d frames @ %.2f fps) vs "
                "audio=%.3fs (%d samples @ %d Hz, hop=%d); drift=%.3fs > tol=%.3fs",
                vid_sec,
                int(images.shape[0]),
                fps,
                aud_sec,
                int(waveform.shape[-1]),
                sample_rate_int,
                downsampling_ratio_int,
                drift,
                tol_sec,
            )
        audio_dict = {"waveform": waveform.detach().cpu(), "sample_rate": sample_rate_int}
        return (images, audio_dict)


NODE_CLASS_MAPPINGS = {
    "MAGI2PlanInfo": MAGI2PlanInfo,
    "MAGI2ModelLoader": MAGI2ModelLoader,
    "MAGI2FITQLoRALoader": MAGI2FITQLoRALoader,
    "MAGI2VideoVAELoader": MAGI2VideoVAELoader,
    "MAGI2AudioVAELoader": MAGI2AudioVAELoader,
    "MAGI2EmptyAVLatent": MAGI2EmptyAVLatent,
    "MAGI2PreviewFigureTokens": MAGI2PreviewFigureTokens,
    "MAGI2Conditioning": MAGI2Conditioning,
    "MAGI2Sampler": MAGI2Sampler,
    "MAGI2Refiner": MAGI2Refiner,
    "MAGI2AVDecode": MAGI2AVDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAGI2PlanInfo": "MAGI-2 FITQ2 Plan & Sizing Info",
    "MAGI2ModelLoader": "MAGI-2 FITQ2 Model Loader (Resident / NVMe)",
    "MAGI2FITQLoRALoader": "MAGI-2 FITQ2 LoRA Loader (Runtime Bypass)",
    "MAGI2VideoVAELoader": "MAGI-2 Video VAE Loader (Wan2.2 / TurboVAED)",
    "MAGI2AudioVAELoader": "MAGI-2 Audio VAE Loader (StableAudio / EAR-VAE)",
    "MAGI2EmptyAVLatent": "MAGI-2 Empty Audio+Video Latent",
    "MAGI2PreviewFigureTokens": "MAGI-2 Preview Figure Special Tokens",
    "MAGI2Conditioning": "MAGI-2 Conditioning (Qwen3.5 + I2V/R2V)",
    "MAGI2Sampler": "MAGI-2 Dual-Shift Flow Sampler (Euler / UniPC)",
    "MAGI2Refiner": "MAGI-2 Stage-2 Refiner (720p / 25fps)",
    "MAGI2AVDecode": "MAGI-2 Audio+Video Decode",
}
