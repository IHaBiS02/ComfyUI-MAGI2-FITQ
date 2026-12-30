# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ComfyUI-MAGI2-FITQ contributors
"""Unit & integration tests for ComfyUI UX upgrades:
1. Built-in pure-PyTorch TurboVAED decoder + chunked offload
2. MAGI2Conditioning official Flagship/Preview prompt formatting & auto clip_layer=-3
3. Dropdown auto-discovery + custom path overrides + EAR-VAE sibling stats auto-detection
4. MAGI2Sampler / MAGI2Refiner ComfyUI ProgressBar + interrupt cancellation
5. Shipped workflow JSON schema & link integrity
"""

from __future__ import annotations

import json
from pathlib import Path
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_fitq.config import Magi2Config, Magi2MHCConfig, Magi2MoEConfig, Magi2SamplingConfig
from magi2_fitq.loader.model_loader import Magi2ModelHandle
from magi2_fitq.model.dit import Magi2Transformer
from magi2_fitq.model.turbo_vaed import Magi2VideoVAE, TurboVAED, _WanResample, load_turbo_vaed
from magi2_fitq.nodes import (
    MAGI2AudioVAELoader,
    MAGI2Conditioning,
    MAGI2EmptyAVLatent,
    MAGI2ModelLoader,
    MAGI2Sampler,
    MAGI2VideoVAELoader,
    NODE_CLASS_MAPPINGS,
    _autodiscover_ear_vae_stats,
    _list_audio_vae_paths,
    _list_magi2_checkpoints,
    _list_turbo_vaed_dirs,
    _resolve_audio_vae_path,
    _resolve_magi2_checkpoint_path,
    _resolve_turbo_vaed_path,
)


class _TinyQwenHFTokenizer:
    """Minimal deterministic tokenizer mimicking Qwen3.5 BPE for unit testing Flagship slicing."""

    def __init__(self) -> None:
        self._vocab = {
            "<|im_start|>": 100,
            "<|im_end|>": 101,
            "User Prompt:": 200,
            "\n": 201,
        }

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "User Prompt:":
            return [200]
        if text == "\n":
            return [201]
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in (("<|im_start|>", 100), ("<|im_end|>", 101), ("User Prompt:", 200), ("\n", 201)):
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(1000 + (ord(text[i]) % 97))
                i += 1
        return out


class _MockQwenClip:
    """Mimics ComfyUI `CLIP` wrapping `Qwen35ImageTokenizer` with `clone()` and `clip_layer()`."""

    def __init__(self, hidden_dim: int = 32) -> None:
        self.hidden_dim = hidden_dim
        self.layer_calls: list[int] = []
        self.tokenize_calls: list[tuple[str, dict]] = []
        self._hf = _TinyQwenHFTokenizer()

        inner = types.SimpleNamespace(tokenizer=self._hf)
        self.tokenizer = types.SimpleNamespace(
            clip="qwen35_27b",
            qwen35_27b=inner,
            llama_template="<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        )

    def clone(self) -> "_MockQwenClip":
        c = _MockQwenClip(hidden_dim=self.hidden_dim)
        c.layer_calls = self.layer_calls
        c.tokenize_calls = self.tokenize_calls
        return c

    def clip_layer(self, layer_idx: int) -> None:
        self.layer_calls.append(int(layer_idx))

    def tokenize(self, text: str, **kwargs):
        self.tokenize_calls.append((text, dict(kwargs)))
        ids = self._hf.encode(text, add_special_tokens=False)
        return {"qwen35_27b": [[(tid, 1.0) for tid in ids]]}

    def encode_from_tokens_scheduled(self, tokens):
        ids = [t[0] for t in tokens["qwen35_27b"][0]]
        # Encode token ID directly into column 0 so slicing can be verified bit-for-bit
        emb = torch.zeros(1, len(ids), self.hidden_dim, dtype=torch.float32)
        for idx, tid in enumerate(ids):
            emb[0, idx, 0] = float(tid)
        return [[emb]]


class TestBuiltInTurboVAED(unittest.TestCase):
    """Verify pure-PyTorch built-in TurboVAED decoder + chunked sliding window + strict safetensors load."""

    def test_wan_resample_3d_matches_reference_interleaving(self) -> None:
        torch.manual_seed(7)
        mod = _WanResample(dim=4, mode="upsample3d", upsample_out_dim=4).eval()
        x = torch.randn(1, 4, 3, 4, 4)
        out_first = mod(x, is_first_chunk=True)
        out_next = mod(x, is_first_chunk=False)
        # First chunk trims frame 0 (2*3 - 1 = 5), subsequent chunks keep 2*3 = 6; spatial 2x -> 8x8
        self.assertEqual(tuple(out_first.shape), (1, 4, 5, 8, 8))
        self.assertEqual(tuple(out_next.shape), (1, 4, 6, 8, 8))
        self.assertTrue(torch.isfinite(out_first).all() and torch.isfinite(out_next).all())

    def test_tiny_turbo_vaed_save_load_and_sliding_window_lengths(self) -> None:
        torch.manual_seed(11)
        cfg = {
            "out_channels": 3,
            "latent_channels": 48,
            "decoder_block_out_channels": [8, 8, 8, 16],
            "decoder_layers_per_block": [1, 1, 1, 1, 1],
            "decoder_spatio_temporal_scaling": [False, True, True, True],
            "decoder_spatio_only": [False, True, False, False],
            "decoder_is_dw_conv": [False, False, False, False, False],
            "decoder_dw_kernel_size": 3,
            "patch_size": 2,
            "patch_size_t": 1,
            "resnet_norm_eps": 1e-6,
            "decoder_causal": False,
            "spatial_compression_ratio": 16,
            "temporal_compression_ratio": 4,
            "first_chunk_size": 3,
            "step_size": 2,
            "use_unpatchify": True,
        }
        model = TurboVAED.from_config(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "MAGI-2-TurboVAED"
            tdir.mkdir()
            (tdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tdir / "model.safetensors"))

            vae = Magi2VideoVAE.from_paths(turbo_vaed_dir=tdir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(vae.turbo_decoder, TurboVAED)

            # Test shorter-than-first-chunk (T=2 -> 5 frames), exact (T=3 -> 9), multi-chunk (T=6 -> 21)
            for t_lat, exp_frames in ((2, 5), (3, 9), (6, 21)):
                z = torch.randn(48, t_lat, 2, 2)
                imgs = vae.decode_video(z, convert_chunk_frames=4)
                self.assertEqual(tuple(imgs.shape), (exp_frames, 32, 32, 3))
                self.assertTrue(torch.isfinite(imgs).all())
                self.assertGreaterEqual(float(imgs.min()), 0.0)
                self.assertLessEqual(float(imgs.max()), 1.0)

            # Zero latent frames fails closed cleanly instead of crashing inside Conv3d
            with self.assertRaisesRegex(ValueError, "at least 1 latent frame"):
                vae.decode_video(torch.randn(48, 0, 2, 2), convert_chunk_frames=4)

            # Missing weights fails closed
            (tdir / "model.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                load_turbo_vaed(tdir, device="cpu", dtype=torch.float32)

    def test_real_local_turbo_vaed_strict_load_and_decode_if_present(self) -> None:
        raw_dir = os.environ.get("MAGI2_TURBO_VAED_DIR", "").strip()
        if not raw_dir:
            self.skipTest("Set MAGI2_TURBO_VAED_DIR to run real MAGI-2-TurboVAED decode smoke")
        local_dir = Path(raw_dir)
        if not (local_dir / "model.safetensors").is_file():
            self.skipTest(f"MAGI-2-TurboVAED checkpoint not present at {local_dir}")
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        vae = Magi2VideoVAE.from_paths(turbo_vaed_dir=local_dir, device=dev, dtype=dtype)
        # Small 8-latent-frame (= 29 pixel frames) 128x128 latent verifies multi-chunk decode (> first_chunk_size=7)
        z = torch.randn(48, 8, 8, 8)
        imgs = vae.decode_video(z, convert_chunk_frames=8)
        self.assertEqual(tuple(imgs.shape), (29, 128, 128, 3))
        self.assertEqual(imgs.device.type, "cpu")
        self.assertTrue(torch.isfinite(imgs).all())


class TestConditioningFormattingAndLayer(unittest.TestCase):
    """Verify MAGI2Conditioning auto clip_layer=-3, Flagship rules slicing, Preview skip_template, and raw mode."""

    def test_flagship_sets_layer_minus3_and_slices_after_user_prompt_marker(self) -> None:
        clip = _MockQwenClip(hidden_dim=16)
        (cond,) = MAGI2Conditioning().encode(clip, "A fox", prompt_format="flagship", clip_layer=-3)
        self.assertEqual(clip.layer_calls, [-3])
        self.assertEqual(len(clip.tokenize_calls), 1)
        sent_text, sent_kw = clip.tokenize_calls[0]
        self.assertTrue(sent_text.startswith("<|im_start|>user\n"))
        self.assertIn("User Prompt:\nA fox<|im_end|>\n", sent_text)
        self.assertNotIn("<think>", sent_text)
        self.assertEqual(sent_kw, {"skip_template": True})

        # Verify sliced token IDs correspond strictly to "A fox<|im_end|>\n"
        got_ids = [int(v) for v in cond["text"][:, 0].tolist()]
        expected_ids = clip._hf.encode("A fox<|im_end|>\n", add_special_tokens=False)
        self.assertEqual(got_ids, expected_ids)

    def test_preview_uses_skip_template_and_clip_layer_zero_skips_clip_layer_call(self) -> None:
        clip = _MockQwenClip(hidden_dim=16)
        (cond,) = MAGI2Conditioning().encode(clip, "Hello   world", prompt_format="preview", clip_layer=0)
        self.assertEqual(clip.layer_calls, [])
        sent_text, sent_kw = clip.tokenize_calls[0]
        self.assertEqual(sent_kw.get("skip_template"), True)
        self.assertNotIn("<|im_start|>", sent_text)
        self.assertEqual(int(cond["text"].shape[1]), 16)

    def test_raw_mode_leaves_prompt_untouched(self) -> None:
        clip = _MockQwenClip(hidden_dim=16)
        (cond,) = MAGI2Conditioning().encode(clip, "raw text", prompt_format="raw", clip_layer=-3)
        self.assertEqual(clip.layer_calls, [-3])
        sent_text, sent_kw = clip.tokenize_calls[0]
        self.assertEqual(sent_text, "raw text")
        self.assertEqual(sent_kw, {})
        self.assertEqual(int(cond["text"].shape[0]), len(clip._hf.encode("raw text")))


class TestDropdownDiscoveryAndProgressBar(unittest.TestCase):
    """Verify folder dropdown discovery, EAR-VAE stats auto-discovery, ProgressBar + Cancel, and workflow schema."""

    def test_dropdown_discovery_and_ear_vae_stats_autodiscovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            diff_dir = root / "diffusion_models"
            vae_dir = root / "vae"
            (diff_dir / "MAGI-2-FITQ" / "2.25bpw").mkdir(parents=True)
            (diff_dir / "MAGI-2-FITQ" / "2.25bpw" / "magi2_fitq_manifest.json").write_text("{}", encoding="utf-8")
            (diff_dir / "MAGI-2-FITQ" / "1.35bpw").mkdir(parents=True)
            (diff_dir / "MAGI-2-FITQ" / "1.35bpw" / "core.safetensors").write_bytes(b"x")

            turbo_d = vae_dir / "MAGI-2-TurboVAED"
            turbo_d.mkdir(parents=True)
            (turbo_d / "config.json").write_text("{}", encoding="utf-8")
            (turbo_d / "model.safetensors").write_bytes(b"x")

            ear_d = vae_dir / "EAR_VAE"
            (ear_d / "pretrained_weight").mkdir(parents=True)
            (ear_d / "pretrained_weight" / "ear_vae_44k.pyt").write_bytes(b"x")
            stats_f = ear_d / "audio_latent_stats.safetensors"
            stats_f.write_bytes(b"x")

            fake_fp = types.SimpleNamespace(
                get_folder_paths=lambda key: [str(diff_dir)] if key == "diffusion_models" else [str(vae_dir)]
            )
            with patch.dict(sys.modules, {"folder_paths": fake_fp}):
                ckpts = _list_magi2_checkpoints()
                self.assertIn("MAGI-2-FITQ/1.35bpw", ckpts)
                self.assertIn("MAGI-2-FITQ/2.25bpw", ckpts)
                self.assertEqual(
                    _resolve_magi2_checkpoint_path("MAGI-2-FITQ/2.25bpw"),
                    str(diff_dir / "MAGI-2-FITQ" / "2.25bpw"),
                )
                self.assertEqual(
                    _resolve_magi2_checkpoint_path("<custom path>", "/explicit/ckpt"),
                    "/explicit/ckpt",
                )

                turbos = _list_turbo_vaed_dirs()
                self.assertEqual(turbos[0], "MAGI-2-TurboVAED")
                self.assertEqual(_resolve_turbo_vaed_path("MAGI-2-TurboVAED"), str(turbo_d))
                self.assertIsNone(_resolve_turbo_vaed_path("<none / use wan_vae>"))
                with self.assertRaisesRegex(ValueError, "turbo_vaed_dir"):
                    _resolve_turbo_vaed_path("<custom path>", "")
                from magi2_fitq.nodes import MAGI2VideoVAELoader
                with self.assertRaisesRegex(ValueError, "wan_vae"):
                    MAGI2VideoVAELoader().load_video_vae("cpu", "float32", wan_vae=None, turbo_vaed="<none / use wan_vae>", turbo_vaed_dir="")

                auds = _list_audio_vae_paths()
                self.assertEqual(auds[0], "EAR_VAE")
                resolved_ear = _resolve_audio_vae_path("EAR_VAE")
                self.assertEqual(resolved_ear, str(ear_d))
                self.assertEqual(_autodiscover_ear_vae_stats(resolved_ear, ""), str(stats_f))

    def test_sampler_progress_bar_and_interrupt_support(self) -> None:
        cfg = Magi2Config(
            variant="flagship",
            num_layers=1,
            hidden_size=32,
            head_dim=16,
            num_heads_q=2,
            num_heads_kv=1,
            video_in_channels=8,
            audio_in_channels=8,
            text_in_channels=16,
            intermediate_size=32,
            mm_layers=(),
            use_multimodal_rope=True,
            use_attn_sinks=True,
            mhc=Magi2MHCConfig(enabled=False),
            moe=Magi2MoEConfig(enabled=False),
            sampling=Magi2SamplingConfig(
                num_inference_steps=6,
                video_shift=7.0,
                audio_shift=3.0,
                video_guidance_scale=1.0,
                audio_guidance_scale=1.0,
                default_fps=25.0,
                vae_stride=(4, 16, 16),
                audio_latent_fps=50.0,
                time_pos_fps=25.0,
                time_channel_dim=32,
            ),
        )
        model = Magi2Transformer(cfg, allocate_dense_experts=True, dtype=torch.float32)
        handle = Magi2ModelHandle(model=model, config=cfg, streamer=None, checkpoint_dir=Path("."), load_mode="dense_only")
        (lat,) = MAGI2EmptyAVLatent().create_latent(handle, width=16, height=16, seconds=0.5, fps=25.0, seed=1)
        pos = {"text": torch.randn(2, 16), "first_frame": None, "refs": None}

        updates: list[tuple[int, int]] = []
        interrupt_checks = {"count": 0}

        class _FakeProgressBar:
            def __init__(self, total: int) -> None:
                self.total = total

            def update_absolute(self, value: int, total: int) -> None:
                updates.append((value, total))

        class _CancelExc(RuntimeError):
            pass

        def _check_ok() -> None:
            interrupt_checks["count"] += 1

        fake_comfy_utils = types.SimpleNamespace(ProgressBar=_FakeProgressBar)
        fake_comfy_mm = types.SimpleNamespace(throw_exception_if_processing_interrupted=_check_ok)
        fake_comfy = types.SimpleNamespace(utils=fake_comfy_utils, model_management=fake_comfy_mm)

        with patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.utils": fake_comfy_utils, "comfy.model_management": fake_comfy_mm}):
            MAGI2Sampler().sample(handle, pos, lat, steps=3, video_shift=7.0, audio_shift=3.0, video_cfg=1.0, audio_cfg=1.0, use_model_defaults=False)
        self.assertEqual(updates, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(interrupt_checks["count"], 4)  # 1 pre-loop + 3 per-step

        # Verify interrupt on step 2 aborts early
        calls = {"n": 0}

        def _abort_on_second() -> None:
            calls["n"] += 1
            if calls["n"] >= 3:  # pre-loop (1), step 1 (2), step 2 (3) -> raise!
                raise _CancelExc("user cancelled")

        fake_comfy_mm.throw_exception_if_processing_interrupted = _abort_on_second
        with patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.utils": fake_comfy_utils, "comfy.model_management": fake_comfy_mm}):
            with self.assertRaises(_CancelExc):
                MAGI2Sampler().sample(handle, pos, lat, steps=4, video_shift=7.0, audio_shift=3.0, video_cfg=1.0, audio_cfg=1.0, use_model_defaults=False)

    def test_shipped_workflow_json_matches_node_schemas(self) -> None:
        wf_path = ROOT / "workflows" / "magi2_flagship_fitq2_t2av.json"
        self.assertTrue(wf_path.is_file())
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in wf["nodes"]}
        for lid, oid, oslot, tid, tslot, ltype in wf["links"]:
            self.assertEqual(nodes[oid]["outputs"][oslot]["type"], ltype)
            self.assertIn(lid, nodes[oid]["outputs"][oslot]["links"])
            self.assertEqual(nodes[tid]["inputs"][tslot]["type"], ltype)
            self.assertEqual(nodes[tid]["inputs"][tslot]["link"], lid)

        widget_types = {"STRING", "INT", "FLOAT", "BOOLEAN"}
        for n in wf["nodes"]:
            t = n["type"]
            if t not in NODE_CLASS_MAPPINGS:
                continue
            cls = NODE_CLASS_MAPPINGS[t]
            itypes = cls.INPUT_TYPES()
            exp_widgets: list[str] = []
            exp_inputs: list[tuple[str, str]] = []
            for sec in ("required", "optional"):
                for k, spec in itypes.get(sec, {}).items():
                    kind = spec[0]
                    if isinstance(kind, list) or kind in widget_types:
                        exp_widgets.append(k)
                        if k == "seed":
                            exp_widgets.append("control_after_generate")
                    else:
                        exp_inputs.append((k, kind))
            self.assertEqual(list(n["widgets_values_named"].keys()), exp_widgets, f"Widget mismatch on {t}")
            self.assertEqual(len(n["widgets_values"]), len(exp_widgets), f"widgets_values length mismatch on {t}")
            self.assertEqual([(i["name"], i["type"]) for i in n["inputs"]], exp_inputs, f"Inputs mismatch on {t}")
            self.assertEqual([o["type"] for o in n["outputs"]], list(cls.RETURN_TYPES), f"Outputs mismatch on {t}")


if __name__ == "__main__":
    unittest.main()
