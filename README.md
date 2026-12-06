# `Ferrite-DiT` — Local-Silicon & Windows-Portable Optimization for `FLUX.2` / `FLUX.3` (`P2.8`)

Extreme local-GPU inference toolkit & standalone engine blueprint targeting:
- **Tier-1:** `RTX 5060 Ti 16GB` (`sm_120`/`sm_120a`, Blackwell GDDR7, native `INT8` & `NVFP4` Tensor Cores)
- **Tier-2:** `RTX 3060 12GB / 8GB` (`sm_86`, Ampere GDDR6, native `INT8 m16n8k32` & `INT4 m16n8k64` Tensor Cores)
- **OS Portability:** Linux + Windows 10/11 (`MSVC`/`clang-cl` + `nvcc` `.dll`/`.pyd`/`.exe`)

## Safety & Local GPU Sharing
- Original `/home/kari/ComfyUI-latest` and `.safetensors` checkpoints are **100% read-only**.
- Heavy outputs, folded checkpoints, and `.fcond` caches live under `/home/kari/.cache/ferrite-dit/`.
- Every GPU command uses `scripts/gpu_run.sh` (`flock -w 300 /tmp/local_5060ti.lock` + automatic yield to `/tmp/local_5060ti.want_ferrite` + process exit freeing VRAM `< 200 MiB`).

## Milestones
- **Phase A (Python / ComfyUI-compatible):**
  1. Real baseline measurement (`FLUX.3 Image Klein` INT8 ConvRot + `distil-4step` LoRA, verifying `comfy/ops.py:476-481` dequant fallback).
  2. `ROI #1`: Exact Regular-Hadamard (`H_4^{\otimes 4} / 16`, `convrot_groupsize=256`) LoRA fold merging split `q/k/v_proj` into fused rotated `qkv` `I8` + per-row `F32 weight_scale` (zero extra VRAM, 100% native `INT8` Tensor Core GEMM).
  3. `ROI #2`: Strict 3-Stage Zero-Swap (`Qwen3-VL-4B INT8` -> `FLUX.3 DiT` -> GroupNorm-Synced 2D-Hann Tiled `BF16` VAE with `FP32` global stats).
  4. `ROI #3`: `comfy-kitchen` INT8 / `sol_attn` / `W4A4` (`convrot_w4a4` / `svdquant_w4a4`) + `1024² -> 1536² -> 2048² -> 3072²` + `8 GiB` / `12 GiB` VRAM fraction verification.
- **Phase B (Standalone `Rust + CUDA` / `C++ + CUDA`):**
  - Dual-arch `sm_86` + `sm_120a` portable `.dll`/`.pyd`/`.exe` with zero Python/PyTorch `~2.5 GiB` CUDA context overhead, radix-4 regular-Hadamard butterfly (`FWHT-4^4`), and `PinnedRing` double-buffered PCIe block streaming for `RTX 3060 8GB` WDDM.
