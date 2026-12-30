# ComfyUI-MAGI2-FITQ

Standalone ComfyUI custom nodes, high-performance inference runtime (4 GB VRAM to multi-GPU), and offline **FITQ 2.0** quantizer for **Sand.ai MAGI-2 (482B A27B Flagship)**, **MAGI-2-preview (114B A6B + Stage-2 Refiner)**, and **Qwen3.5-27B Text Encoder** — co-installed cleanly alongside **[ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)** with zero edits to ComfyUI core.

## Pre-Quantized Checkpoints (Hugging Face)

- **MAGI-2 (482B Flagship + Qwen3.5-27B TE)**: [IHaBiS/MAGI-2-FITQ](https://huggingface.co/IHaBiS/MAGI-2-FITQ) — `2.25bpw` DiT (152.26 GB unified & sharded) and `Qwen3.5-27B 3.5bpw` Text Encoder (14.42 GB, unseen Layer-61 cosine `0.9958`) available now; `1.35bpw` DiT (< 100 GB byte-capped mixed precision) & reusable calibration/sensitivity bundles
- **MAGI-2-preview (114B + Refiner)**: [IHaBiS/MAGI-2-preview-FITQ](https://huggingface.co/IHaBiS/MAGI-2-preview-FITQ)

## Highlights

- **Zero-Edit Co-Installation with [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)**: Dynamically locates sibling `ComfyUI-FITQ` (or `comfyui-fitq` / `COMFYUI_FITQ_DIR`) under `ComfyUI/custom_nodes/` and reuses its FITQ 2.0 codec, `FITQLayout`, SM80+ NVRTC CUDA kernels, GPU trellis encoders, and Block LDLQ/GPTAQ math.
- **482B MAGI-2 on 4 GB VRAM + 32 GB RAM + NVMe SSD**:
  - Combines descriptor-pinned `os.pread` NVMe streaming (`load_mode="nvme_streaming"`), layer-wise core offload (`core_offload="layer"`), NVMe core streaming (`core_streaming="nvme_streaming"`), and CPU activation offload (`activation_offload="cpu"`).
  - Live-verified generating audio+video on an **RTX 3050 4 GB Laptop** alongside bounded-VRAM sliding-window **TurboVAED** decoding (~2.6 GB peak VRAM).
- **High-VRAM, Hybrid RAM Tiering & Triton Autotuning (`16–48 GB+` VRAM)**:
  - `load_mode="auto"` automatically adapts to available VRAM and system RAM: enabling Static GPU Layer Cache, Hybrid RAM Tiering (`ram_cache_gb`), async double-buffered `os.pread` prefetch, and Triton INT8 grouped-GEMM tile autotuning on high-VRAM GPUs while strictly preserving bounded low-VRAM execution on 4–12 GB GPUs.
- **Single-Process Multi-GPU Head-Parallel MoE**:
  - Set `moe_devices="all"` or e.g. `"cuda:0,cuda:1"` to distribute MAGI-2's 16 MoE routing heads across any number of GPUs (including odd counts or heterogeneous VRAM mixes such as 24 GB + 4 GB) with per-device sharded VRAM budgets and automatic OOM shrink/recovery.
- **SageAttention 2 & Fused SwiGLU7**:
  - `attention_backend="auto"` automatically accelerates attention with **SageAttention 2** on SM80+ GPUs when installed (optional — falls back cleanly to PyTorch SDPA with exact attention-sink preservation), paired with Triton fused SwiGLU7 and head-shared `sign_in` zero-centre INT8 Triton grouped MoE GEMM.
- **Zero-Dequant Runtime LoRA Bypass**:
  - Attach PEFT / Kohya / ComfyUI LoRAs — including 3D batched per-modality **DMD2 6-step distilled LoRAs** — directly at runtime via `MAGI2FITQLoRALoader` without dequantizing FITQ 2.0 weights.
- **Built-in Pure-PyTorch `TurboVAED` & Turnkey ComfyUI UX**:
  - Self-contained pure-PyTorch `TurboVAED` decoder (`strict=True` safetensors load, zero external `diffusers`/`einops` dependency, bounded-VRAM temporal chunking).
  - `MAGI2Conditioning` automatically applies official Qwen3.5 Layer 61 (`clip_layer=-3`) and the Flagship prompt template (`prompt_format="flagship"`).
  - Auto-discovering dropdown selectors (with `<custom path>` override) for checkpoints, Video VAEs, and Audio VAEs (including automatic sibling `audio_latent_stats.safetensors` lookup), live ComfyUI `ProgressBar` & cancel/interrupt support, and a ready-to-import workflow in [`workflows/magi2_flagship_fitq2_t2av.json`](workflows/magi2_flagship_fitq2_t2av.json).
- **Offline Causal Block-Wise GPTAQ/LDLQ Quantizer & Byte-Capped BPW Solver**:
  - Supports `sand-ai/MAGI-2` (482B Flagship), `sand-ai/MAGI-2-preview` (114B + 30L Refiner), and `Qwen/Qwen3.5-27B` text encoder.
  - Exact dynamic-programming bit allocator (`scripts/solve_magi2_bpw.py`) supporting both `--target-bpw` and hard byte caps (`--max-total-gb` / `--max-total-gib`) with per-group protection floors (`--min-attn-code`, `--min-shared-code`, `--min-core-code`, `--min-moe-code`).
  - Crash-resumable sharded & unified single-file `.safetensors` output with SHA-256 verification and optional incremental Hugging Face shard upload.

## Included ComfyUI Nodes

| Node Class | ComfyUI Display Name | Purpose |
|---|---|---|
| `MAGI2ModelLoader` | `MAGI-2 FITQ2 Model Loader (Resident / NVMe)` | Load sharded directory or unified `.safetensors` checkpoint (auto / NVMe / hybrid RAM / resident, single or multi-GPU MoE, SageAttention 2). |
| `MAGI2FITQLoRALoader` | `MAGI-2 FITQ2 LoRA Loader (Runtime Bypass)` | Attach PEFT / Kohya / ComfyUI LoRAs (incl. DMD2 6-step LoRA) with zero weight dequantization. |
| `MAGI2VideoVAELoader` | `MAGI-2 Video VAE Loader (Wan2.2 / TurboVAED)` | Load Wan2.2 VAE or built-in pure-PyTorch `TurboVAED` with bounded-VRAM temporal decode. |
| `MAGI2AudioVAELoader` | `MAGI-2 Audio VAE Loader (StableAudio / EAR-VAE)` | Load EAR-VAE (44.1 kHz stereo, auto `audio_latent_stats.safetensors`) or Stable Audio Open VAE. |
| `MAGI2Conditioning` | `MAGI-2 Conditioning (Qwen3.5 + I2V/R2V)` | Encode text via Qwen3.5 (auto Layer 61 `-3` & Flagship prompt wrapper) plus optional I2V / R2V visual/audio references. |
| `MAGI2EmptyAVLatent` | `MAGI-2 Empty Audio+Video Latent` | Allocate matched video + audio flow-matching latent pair. |
| `MAGI2Sampler` | `MAGI-2 Dual-Shift Flow Sampler (Euler / UniPC)` | CFG-free or CFG dual-shift flow sampling with ComfyUI `ProgressBar` and interrupt support. |
| `MAGI2Refiner` | `MAGI-2 Stage-2 Refiner (720p / 25fps)` | Stage-2 Preview Refiner upscaling with progress bar and interrupt support. |
| `MAGI2AVDecode` | `MAGI-2 Audio+Video Decode` | Decode video frames + synchronized stereo audio waveform. |
| `MAGI2PreviewFigureTokens` | `MAGI-2 Preview Figure Special Tokens` | Helper for Preview figure reference tokens. |
| `MAGI2PlanInfo` | `MAGI-2 FITQ2 Plan & Sizing Info` | Inspect variant dimensions, estimated VRAM footprint, and size budgets. |

## Installation

Install both **[ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)** (commit `361d629` or later with FITQ 2.0 support) and **`ComfyUI-MAGI2-FITQ`** into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IHaBiS02/ComfyUI-FITQ.git ComfyUI-FITQ
git clone https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ.git ComfyUI-MAGI2-FITQ
```

Optional speedups (recommended on SM80+ GPUs, not required):

```bash
pip install sageattention
```

Restart ComfyUI, place your quantized checkpoint under `ComfyUI/models/diffusion_models/MAGI-2-FITQ/` (or select `<custom path>`), and drag-and-drop [`workflows/magi2_flagship_fitq2_t2av.json`](workflows/magi2_flagship_fitq2_t2av.json) into ComfyUI.

### Recommended Loader Settings by Hardware

| Hardware Tier | `load_mode` | `core_offload` | `activation_offload` | `core_streaming` | `moe_devices` |
|---|---|---|---|---|---|
| **4–6 GB VRAM + 32 GB RAM + NVMe** | `nvme_streaming` | `layer` | `cpu` | `nvme_streaming` | `auto` |
| **8–12 GB VRAM + 32–64 GB RAM + NVMe** | `nvme_streaming` | `layer` | `auto` | `auto` | `auto` |
| **16–48 GB+ VRAM (Single GPU)** | `auto` | `auto` | `auto` | `auto` | `auto` |
| **Multi-GPU (2+ GPUs)** | `auto` | `auto` | `auto` | `auto` | `all` (or `cuda:0,cuda:1`) |

## Offline Quantization CLI

### 1. Solve a Target-BPW or Byte-Capped Mixed-Precision Code Map

```bash
# Example: Byte-capped sub-100 GB Flagship 482B code map (~1.35 bpw) with protected Core/Attention/Shared Experts
python scripts/solve_magi2_bpw.py \
    --sensitivity calib_and_probe/flagship_sensitivity.json \
    --max-total-gb 99.5 \
    --min-attn-code fq4 \
    --min-shared-code fq4 \
    --min-core-code fq3 \
    --min-moe-code fq1 \
    --out flagship_code_map_1p35bpw.json
```

### 2. Quantize MAGI-2 (482B Flagship / 114B Preview / Refiner)

```bash
python scripts/quantize_magi2_cli.py \
    --source /path/to/MAGI-2 \
    --out /path/to/out/1.35bpw \
    --code-map flagship_code_map_1p35bpw.json \
    --calib-samples calib_and_probe/flagship_real6_5s_3sigma.pt \
    --gptaq-w2 full \
    --devices all \
    --resume \
    --also-merge-single-file /path/to/out/magi2_flagship_fitq2_1p35bpw.safetensors
```

### 3. Quantize Qwen3.5-27B Text Encoder (FITQ 2.0)

```bash
python scripts/quantize_qwen35_fitq2.py \
    --source /path/to/Qwen3.5-27B \
    --out /path/to/qwen35_27b_magi2_fitq2_3p5bpw.safetensors \
    --target-bpw 3.5 \
    --resume
```

## Running Tests

```bash
# CPU-only regression suite (safe alongside active GPU jobs)
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p "test_*.py" -v

# Full CPU + CUDA regression suite (including real FITQ 2.0 encoders, Triton grouped MoE, and TurboVAED)
MAGI2_RUN_CUDA_TESTS=1 python -m unittest discover -s tests -p "test_*.py" -v
```

## License

Apache-2.0. See [NOTICE](NOTICE) for third-party attributions (`Morrowmake/fitq`, `ComfyUI-FITQ`, `SandAI-org/MAGI-2`, `EAR_VAE`, `stable-audio-tools`, `Wan2.2`, `Qwen3.5`).
