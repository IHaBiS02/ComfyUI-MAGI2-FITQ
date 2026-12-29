# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Video VAE handle combining ComfyUI's native Wan2.2 VAE (encode/decode) and MAGI-2-TurboVAED (fast decode).

Strictly kept in BF16/FP16/FP32 (never FITQ quantized).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn


class Magi2VideoVAE:
    """Unified video VAE handle for MAGI-2 & MAGI-2-preview.

    - Encoding (I2V first frame / R2V reference images & videos): delegates to ComfyUI's built-in
      `Wan2.2` VAE (48 latent channels, 16x spatial, 4x temporal).
    - Decoding: uses `MAGI-2-TurboVAED` when loaded via `diffusers` or a registered decoder module,
      or falls back cleanly to ComfyUI's built-in `Wan2.2` VAE decoder.
    """

    def __init__(
        self,
        *,
        wan_vae: Optional[Any] = None,
        turbo_decoder: Optional[nn.Module] = None,
        turbo_config: Optional[dict[str, Any]] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.wan_vae = wan_vae
        self.turbo_decoder = turbo_decoder
        self.turbo_config = turbo_config or {}
        self.dtype = dtype

    @classmethod
    def from_paths(
        cls,
        *,
        wan_vae: Optional[Any] = None,
        turbo_vaed_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Magi2VideoVAE":
        turbo_decoder: Optional[nn.Module] = None
        turbo_cfg: dict[str, Any] = {}
        if turbo_vaed_dir is not None:
            p = Path(turbo_vaed_dir)
            cfg_p = p / "config.json" if p.is_dir() else p.parent / "config.json"
            if cfg_p.is_file():
                turbo_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            # Optional hook: if official SandAI `TurboVAED` is importable in the environment, instantiate it.
            try:
                from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore

                turbo_decoder = get_turbo_vaed(str(p), device=str(device), weight_dtype=dtype)
            except ImportError:
                logging.warning(
                    "turbo_vaed_dir=%s was provided, but `inference.model.turbo_vaed` is not importable; "
                    "falling back to ComfyUI Wan2.2 VAE decoder when attached.",
                    p,
                )
                turbo_decoder = None
        return cls(
            wan_vae=wan_vae,
            turbo_decoder=turbo_decoder,
            turbo_config=turbo_cfg,
            dtype=dtype,
        )

    @torch.no_grad()
    def encode_images(self, images_bhwc: torch.Tensor) -> torch.Tensor:
        """Encode ComfyUI `IMAGE` `[T, H, W, 3]` (0..1) -> `[48, T_lat, H/16, W/16]` latent."""
        if self.wan_vae is None:
            raise RuntimeError("Wan2.2 VAE must be connected to encode I2V/R2V reference frames")
        lat = self.wan_vae.encode(images_bhwc)
        if lat.ndim == 5:
            return lat[0]
        if lat.ndim == 4:
            return lat.unsqueeze(2)[0]
        return lat

    @torch.no_grad()
    def decode_video(
        self,
        latent: torch.Tensor,
        *,
        convert_chunk_frames: int = 16,
        tile_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """Decode `[48, T_lat, H_lat, W_lat]` (or `[1, 48, ...]`) -> ComfyUI `IMAGE` `[T, H, W, 3]` in `[0, 1]`.

        Note: `convert_chunk_frames` (legacy alias `tile_frames`) chunks FP32/CPU output tensor
        conversion after decoding; it does not perform causal temporal tiling inside the VAE decoder.
        """
        chunk_sz = max(1, int(convert_chunk_frames if tile_frames is None else tile_frames))
        z = latent.unsqueeze(0) if latent.ndim == 4 else latent
        if self.turbo_decoder is not None:
            dev = next(self.turbo_decoder.parameters()).device
            vid = self.turbo_decoder.decode(z.to(device=dev, dtype=self.dtype))[0]  # [3, T, H, W] in [-1, 1]
            chunks = []
            for s in range(0, vid.shape[1], chunk_sz):
                c = vid[:, s : s + chunk_sz].float().mul(0.5).add(0.5).clamp(0.0, 1.0)
                chunks.append(c.permute(1, 2, 3, 0).cpu())
            return torch.cat(chunks, dim=0)
        if self.wan_vae is not None:
            out = self.wan_vae.decode(z)
            if out.ndim == 5:
                out = out[0]
            return out.float().clamp(0.0, 1.0).cpu()
        raise RuntimeError("Neither TurboVAED nor ComfyUI Wan2.2 VAE is attached for video decoding")
