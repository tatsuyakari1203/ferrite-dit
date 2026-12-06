# Changelog

All notable verified milestones for Ferrite-DiT are recorded here. Detailed interleaved A/B logs live in [BENCHMARK_RESULTS_2026-12-06.md](BENCHMARK_RESULTS_2026-12-06.md) and [STRESS_AND_BENCHMARK_REPORT.md](STRESS_AND_BENCHMARK_REPORT.md).

## Unreleased — Open-Source Release Prep & Universal FLUX Foundations (`c0edc7a`+)

### Added
- **Windows Native Performance & Portability (`#ifdef _WIN32` / `win32`):**
  - Multi-threaded per-handle Win32 `ReadFile` + `4×16 MiB` pinned staging ring + WDDM `cudaStreamQuery` flush in `FditFlux3Engine` and zero-mmap decoder loading in `FditFlux2Vae`, cutting Windows RTX 3060 (`sm_86`) cold checkpoint load by **`3.2–3.5×`** (`FLUX.3 INT8`: `~2.39 s → ~0.67 s`; `W4A8`: `~1.45 s → ~0.46 s`) and eliminating `~0.7–1.0 s` `UnmapViewOfFile` stalls (opt-out `FDIT_WIN_MMAP_LOAD=1`).
  - WDDM cross-stream `cudaStreamQuery` flushes in `fdit_pinned_ring.hpp` and multi-tile `fdit_flux2_vae.cu` D2H overlap loops.
  - Windows Python 3.8+ `os.add_dll_directory` CUDA toolkit auto-resolution in `src/fdit_cuda_ext.py` and `src/quantize_mixed_nvfp4.py`, plus `FILE_TYPE_DISK` hardening in `fdit_safetensors.hpp` and auto-discovery (`vswhere`, CUDA `>= 12.8`, exact `50/50` `dumpbin /exports` gate) in `scripts/build_windows.ps1`.
  - Clean `0`-warning MSVC 2022 `/W4` + CUDA 12.8 triple-arch (`sm_80;86;120`) build (`124/124` `LOCAL:0`, `124/124` `STACK:0` on `sm_80`/`sm_86`).
- **`FLUX.3 SD` (`flow_map=1`) Multi-Step `d_txt_in_cache` & CUDA Graph Support** (`cuda/src/fdit_flux3_engine.cpp`): Caches `txt_in` projection across steps when `reuse_txt != 0` (fixing `rc=-16` on steps `1..N-1` when `txt_bf16 == nullptr`) and runs `txt_mode_blocks` inside the capturable step body so `FDIT_CUDA_GRAPH=1` works on `flow_map` checkpoints with 0-ULP bit-exact parity.
- **Universal FLUX Quantizer Depth Auto-Detection** (`src/quantize_mixed_nvfp4.py`, `src/quantize_mixed_w4a8.py`): Replaced hardcoded `single_blocks.{23,27}` with dynamic `num_single - 1` / `num_single - 2` detection supporting `FLUX.2 [klein] 4B` (`5d/20s`), `FLUX.2 [klein] 9B` / `9B KV` (`8d/24s`), `FLUX.3` (`5d/28s`), and `FLUX.2 [dev] 32B` (`8d/48s`), plus protection for `time_in`, `guidance_in`, and `vector_in`.
- **Optional `guidance_in` Support for `FDIT_ARCH_FLUX2`** (`cuda/src/fdit_flux3_engine.cpp`): Loads `guidance_in.{in,out}_layer.weight` when present in `.safetensors` headers (default `4.0`, controlled via `FDIT_GUIDANCE` or CLI `--guidance`), unlocking `FLUX.2 [dev] 32B` without altering the 50-symbol C ABI.
- **Native CLI Image-to-Image (I2I)** (`cuda/tests/test_flux3_engine.cpp`): Added `--init-latent <x0.bin>` and `--denoise <float>` (`(0, 1]`) for rectified-flow latent blending (`x_init = (1-d)*x0 + d*eps`, Euler `d -> 0`), 0-ULP identical to T2I when omitted.
- **Verified `FLUX.2 [klein] 9B KV` (`INT8 ConvRot`)** native inference (`1024²` deterministic, `0` schema errors).
- **Documentation & Live Showcase Gallery:** Publication-grade English `README.md`, `docs/ARCHITECTURE.md`, `docs/CUDA_KERNELS.md`, `docs/BUILD_AND_USAGE.md`, `docs/STRESS_AND_BENCHMARK_REPORT.md`, `docs/CONTRIBUTING.md`, and live-rendered `docs/assets/showcase/` gallery.

## Phase K-22 (`e5930a7 .. ebd6b92`) — Sub-1.0s Resident `0.993 s`, `127.27 ms` `1K` VAE (`4.48×` PyTorch), `+1.00 dB` PSNR

- **`K-22d` (`e5930a7`):** Vectorized `float4` GroupNorm + fast-SiLU (FP16 Winograd only) and `uint4` 128-bit sparse Winograd `3×3` upsample input transform (`1K` FP16 VAE `127.27 ms`, `BF16` `157.37–158.00 ms`, `4K 7×7 (44/8)` `3,027.3 ms`).
- **`K-22b` (`7d86bee`):** 0-ULP bit-exact fused NVFP4 1-pass quantization epilogue in `sage_attn_int8_kernel` using warp-private `8×128` BF16 tiles inside dead `smem_raw` at full `2 CTAs/SM` (`FLUX.3` S1..3 `-2.04..-3.33 ms`, `sm_80/86 100% STACK:0`).
- **`K-22a` (`ca7c3b0`):** Step-0 1-pass speculative power-of-2 `ts0=0.5f` SwiGLU / Concat+SwiGLU quantization with zero-host-sync GPU overflow fallback (`FDIT_NO_SPEC_SWIGLU=1` opt-out) — `-6.48 ms` `FLUX.3` S0, `-14.90 ms` `FLUX.2 9B` S0, **`+1.00 dB` higher PNG PSNR vs BF16-FA2 (`28.41` vs `27.41 dB`)**.
- **`K-22b2` (`95838af`):** Reused fused `sage_attn→NVFP4` epilogue on `FLUX.2 Klein 9B` single blocks + `nvfp4_swiglu_quant_coloff_kernel` (skips `4.15 GB` of `d_attn` BF16 traffic, `-2.1 ms` S1..3, bit-exact).

## Phase K-21 (`868f405 .. 4ebc911`) — Sub-1.0s Resident Milestone (`0.998 s`), Sub-1.6s Cold-to-PNG (`1.589 s`), A100 `sm_80` Cert (`71.88 ms` VAE)

- **`K-21a` (`868f405`) & `K-21d` (`336f0e7`):** Ported zero-atomic producer-fused GroupNorm-32 epilogue to `BF16` Winograd (`-7.87 ms`) and `igemm` `Cout=128` (`+0 B` SMEM reuse, `-3.68 ms`), closing `100%` (`3.50 GB`) of GN-32 DRAM re-reads on `sm_80` & `sm_86`.
- **`K-21b` (`73b0da7`):** Cleaned dynamic symbol table to **exact `50/50` `FDIT_API` exports** and removed redundant default-stream sync on async VAE upload.
- **`K-21c-1` (`49c5624`) & `K-21c-4` (`ad82d7f`):** Bit-exact fused `gated_residual_add + AdaLN` for both NVFP4 1-pass and BF16 (`adaln_bf16_vec8_kernel`, `REG=40 STACK:0`).
- **`K-21c-3` (`330464c`):** Bit-exact in-place INT8 `Q` pre-quantization inside `qknorm_rope_4d_qkv_sage_stats_q_kernel` (`-3.41 GB` DRAM, `-8.8..-11.3 ms` `FLUX.3`, eliminated `sm_120` SOL `STACK` spill `8 → 0`).
- **Datacenter Certification (`NVIDIA A100-SXM4-40GB`, `sm_80`, `1410 MHz` locked, `4ebc911`):** `1024²` BF16 VAE **`71.88 ms`** (`1.85×` vs baseline `132.62 ms`), `4096² 5×5` **`1,909.44 ms`**, `SageAttn-2` **`193.9 TFLOP/s`**, `fwht256` **`1,220.9 GB/s`**, `6/6` unfiltered `compute-sanitizer memcheck --leak-check full` (`0 errors / 0 B leaked`).

## Phase K-17 .. K-20 — `FP16 C16F` Consumer VAE, In-Place Upsample, Async `munmap`, Fused FP16 GN-32

- **`K-20` (`4193f49`):** Zero-atomic producer-fused GroupNorm-32 epilogue on FP16 Winograd (`1K` VAE `129.00 ms`, `4K 7×7` `3.09 s`, `FLUX.2 9B` `2.471 s`, `+0 MiB` VRAM).
- **`K-19` (`a373b79`):** In-place bottom-to-top `upsample_conv3x3` (`-96.3%` D2D copy), arch-scoped `vae_lt_warmup` (`-137.6 MiB` VRAM, `4K` down to `641.6 MiB`), deferred Step-2 async `munmap` (`-83.6 ms` cold-to-PNG).
- **`K-18` (`4fed059`):** Shared-memory slack tuning (`P=384 → 768`), breaking `140 ms` `1K` VAE (`139.23 ms`).
- **`K-17` (`4ddbc08`):** Consumer `FP16 C16F` Winograd & `mid.attn_1` (`+1.14 dB` higher PSNR than BF16, `14.3%` faster), disk-cached NVFP4 `cuBLASLt` tuning (`nvfp4_lt_v1.txt`), overlapped background VAE weight preload & destroy.

## Earlier Foundations (Phases A – K-16)

- Parallel zero-dependency RFC-2083 PNG writer (slice-by-8 IEEE CRC-32 + chunked Adler-32 combine, `4K` PNG in `~16–32 ms`).
- Standalone zero-cuDNN Hann-tiled `FLUX.2`/`FLUX.3` VAE decoder with strided FP32 Global GroupNorm sync.
- Native `sm_120` NVFP4 (`W4A4 E2M1 + UE4M3 g16`) engine with intra-`g16` RMS SmoothQuant and 1-pass cached tensor scales.
- Native deterministic `SageAttn-2` (`INT8` `QK^T` + `FP16`-inner `PV`) with `Sol-Attn` and `SpargeAttn` sparse modes.
- Regular Hadamard `FWHT-256` ConvRot fused kernels, `W4A8` / `W6A8` in-register fused GEMM, First-Block Cache, `fdit_pinned_ring` async block streaming, and opt-in ComfyUI custom nodes.
