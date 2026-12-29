# ComfyUI-MAGI2-FITQ

Standalone ComfyUI custom node and offline FITQ 2.0 quantizer for **Sand.ai MAGI-2-preview (114B A6B + Refiner)** and **MAGI-2 (482B A27B)** unified video + audio Diffusion Transformers — co-installed cleanly alongside [`comfyui-fitq`](https://github.com/IHaBiS02/ComfyUI-FITQ) with zero edits to ComfyUI core or `comfyui-fitq`.

## Highlights

- **Zero-Edit Co-Installation with `comfyui-fitq`**: Dynamically locates sibling `comfyui-fitq` (`ComfyUI-FITQ`) under `ComfyUI/custom_nodes/` (or `COMFYUI_FITQ_DIR`) and reuses its FITQ 2.0 codec, `FITQLayout`, NVRTC SM80+ kernels (`dequant_s8_centered`, `fwht_quant_i8`), GPU Trellis encoders, and Block LDLQ/GPTAQ math.
- **Unified Config-Driven Backbone (Preview + Refiner + Flagship)**:
  - `sand-ai/MAGI-2-preview` (114B A6B: `hidden=3072`, 40L, 12 heads × 256 experts, top-6, `d_head=256`, `d_expert=1280`, Preview mHC, interleaved `swiglu7`, Stable Audio Open VAE + Refiner 30L).
  - `sand-ai/MAGI-2` (482B A27B: `hidden=6144`, 40L, 16 heads × 256 experts, top-8, `split_merge=8192`, `d_head=512`, `d_expert=2048`, fused mHC, chunked `swiglu7`, EAR-VAE 44.1 kHz stereo + TurboVAED).
- **Head-Shared `sign_in` + Zero-Centre INT8 Triton Grouped MoE**: Packs routed experts into head-major 3D FITQ 2.0 banks with one shared Hadamard `sign_in` per routing head, decoding one head at a time with token-chunked activation scratch and optional async double-buffering (estimated fixed double-buffered weight + chunk workspace `~2.0 GB` on 482B, `~0.84 GB` on 114B Preview, excluding sequence-dependent output tensors; see `MAGI2PlanInfo` `peak_vram_double_buf_mb`).
- **Dual-Mode Sharded Loader**: Supports both **Resident RAM** and **Bounded Sharded NVMe Streaming** (`core.safetensors` loaded via `meta`-device skeleton with `FITQLayout` 2D linears + `moe_layer_02..37.safetensors` eager-materialized streaming with best-effort `POSIX_FADV_SEQUENTIAL` / `POSIX_FADV_DONTNEED` page-cache eviction) so 114B Preview and 482B Flagship run even on 32–64 GB RAM consumer workstations.
- **Zero-Full-Model Flow-Matching Causal Block-Wise GPTAQ Quantizer**: Generates on-manifold flow-matching $z_t = (1-\sigma_t)z_0 + \sigma_t\epsilon$ audio-visual calibration samples and quantizes layers `0..39` sequentially one head and one expert Hessian at a time (causal `attention -> split/shared -> MoE W13 -> chunked runtime-dtype W13 replay -> causal MoE W2 -> merge`), with zero retained `[T, I]` W2 activation matrices and incremental per-layer core serialization merged via O(1)-RAM streaming assembly.

## Installation

Install both `comfyui-fitq` (FITQ 2.0 build) and `ComfyUI-MAGI2-FITQ` under `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
ln -s ../../comfyui-fitq comfyui-fitq
ln -s ../../ComfyUI-MAGI2-FITQ ComfyUI-MAGI2-FITQ
```

## Quick Verification (CPU-Only, Safe Alongside Active GPU Jobs)

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

## License

Apache-2.0. See [NOTICE](NOTICE) for third-party attributions (`Morrowmake/fitq`, `SandAI-org/MAGI-2`, `comfyui-fitq`, `EAR_VAE`, `stable-audio-tools`).
