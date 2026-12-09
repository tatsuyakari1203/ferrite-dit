# Build, Installation & Usage Guide

## Prerequisites

- **GPU:** NVIDIA Ampere (`sm_80`, `sm_86`), Ada (`sm_89`), Hopper (`sm_90`), or Blackwell (`sm_120`).
  - *Native `NVFP4` (W4A4 E2M1) GEMM requires Blackwell (`sm_120+`). On Ampere/Ada (`sm_80/86/89`), use `INT8 ConvRot`, `W6A8`, or `W4A8` checkpoints.*
- **CUDA Toolkit:** `12.8+` or `13.x` (`13.0+` recommended for `sm_120` NVFP4 support).
- **Compiler:** GCC `11+` / Clang `15+` (Linux) or MSVC 2022 / `clang-cl` (Windows 10/11).
- **CMake:** `>= 3.22`.
- **Runtime Dependencies:** Only `CUDA::cudart` and `CUDA::cublasLt` (zero Python, PyTorch, cuDNN, or libpng needed for `ferrite_dit_cli` / `libferrite_dit`).
- **Optional Python Helpers:** Python `3.10+`, `torch`, `safetensors`, `numpy`, `Pillow` (only needed for offline checkpoint re-quantization and ComfyUI custom nodes — prompt encoding via the native C++/CUDA Qwen3 TE and I2I source-image encoding via the native FLUX.2 VAE Encoder are zero-Python).

---

## Building from Source

Always build **out-of-source** so the repository checkout stays clean.

### Linux (GCC / Clang)

```bash
# Default dual-arch: sm_86 (RTX 3060) + sm_120 (RTX 5060 Ti)
cmake -S cuda -B build/ferrite-dit-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;120"

cmake --build build/ferrite-dit-build -j"$(nproc)"
```

To include datacenter Ampere (`sm_80`, e.g. A100):

```bash
cmake -S cuda -B build/ferrite-dit-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;120"

cmake --build build/ferrite-dit-build -j"$(nproc)"
```

Build outputs are placed under `<build_dir>/bin/`:
- `libferrite_dit.so` — Shared library exporting exactly **`385`** `FDIT_API` C ABI functions across **`55` public headers** compiled from **`63` pure-CUDA/C++ sources** (`cuda/include/*.h`, incl. `fdit_qwen21_tokenizer.h`, `fdit_qwen3vl_te.h`, `fdit_qwen21_vae.h`, `fdit_qwen21_dit.h`, `fdit_qwen21_fun_ctrl.h`, `fdit_qwen21_pipeline.h`, `fdit_optical_sculpt.h`, `fdit_dodge_burn_v2.h`, and the Wave FD-W25 `fdit_skin_blotch_v8.h` / `fdit_roi_chain_lock.h` / `fdit_lens_match.h`; parity gate `w2_full_ffi_parity.rs`: `385/385`, `0` missing, `0` leaked symbols).

> **Zero-Python `Qwen-Image-2.1` E2E stack (`FD-Q21-W1..W5d`, verified 2026-12-09):** the same library ships the complete pure-CUDA/C++ pipeline — `fdit_qwen21_tokenizer.cpp` (zero-dep Qwen3-VL BPE tokenizer + chat template), `fdit_qwen3vl_te.cu` (Qwen3-VL-8B streaming TE), `fdit_qwen21_vae.cu` (WanVAE / Texture-Fix VAE), `fdit_qwen21_dit.cu` (7B INT8-ConvRot DiT + bit-exact Prefix KV Cache), `fdit_qwen21_fun_ctrl.cu` (IMMA FunControlNet), and `fdit_qwen21_pipeline.cu` (sequential orchestrator): **512×512** 8-step Turbo E2E **9.05 s @ 7.23 GiB** peak VRAM (**4.55 s** warm at **256×256**), live FunControlNet E2E **7.57 GiB**, **0 B** leak — zero Python / PyTorch / ComfyUI. The Wave-19..24 Pro Color/Retouch suite (`fdit_auto_balance.cu` … `fdit_white_balance.cu`, incl. Optical Sculpt **8.11 ms @ 26MP** and Dodge & Burn v2 **3.33 ms @ 26MP**) shares the same ABI surface (**385** exports total, incl. the FD-Q21-W7 zero-reload batch export `fdit_qwen21_pipeline_run_batch_f32` and the Wave FD-W25 skin-blotch-v8 / ROI chain-lock / lens-match exports).
- `ferrite_dit_cli` — Standalone zero-Python T2I / I2I / VAE-only CLI (`RFC-2083` PNG & `P6` PPM output).
- `test_fwht256` — Unit parity & HBM bandwidth benchmark for Regular FWHT-256 ConvRot kernels.
- `test_samplers` — Unified sampler/scheduler/guidance unit suite (8 samplers · 7 schedulers · CFG-Zero\* / APG / FreSca).
- `test_optical_v4` — Optical V4.1/V4.2 pipeline & rubric unit suite.

### Windows 10 / 11 (MSVC 2022 + CUDA 12.8+/13.x)

```powershell
# Runs directly from standard PowerShell or Developer PowerShell (auto-locates VS 2022 CMake/dumpbin & CUDA >= 12.8)
.\scripts\build_windows.ps1 -Archs "86;120" -Config Release
```

Produces `ferrite_dit.dll`, `ferrite_dit_cli.exe`, `test_fwht256.exe`, `test_samplers.exe`, and `test_optical_v4.exe` in the same `bin\Release` directory (no `PATH` changes needed) and verifies `dumpbin /exports` contains exact **`385 / 385`** (`ExpectedExports=385`) `fdit_*` entry points. Optional flags: `-BuildDir <path>`, `-Generator Ninja`, `-CudaVersion 12.8`.

#### Windows Silicon Tuning Guide (WDDM & ComfyUI)

To extract maximum silicon performance and minimize WDDM overhead on Windows 10/11:

1. **Hardware-Accelerated GPU Scheduling (HAGS):**
   - Enable in *Settings → System → Display → Graphics → Default graphics settings → Hardware-accelerated GPU scheduling* (registry `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\HwSchMode = 2`, reboot required). Reduces WDDM kernel-submission latency across multi-step DiT and tiled VAE workloads.
2. **NVIDIA Control Panel — Prevent Silent Sysmem Fallback & Clock Throttling:**
   - Open *NVIDIA Control Panel → Manage 3D settings*:
     - **CUDA - Sysmem Fallback Policy:** set to **`Prefer No Sysmem Fallback`** (prevents Windows WDDM from silently spilling tensors over PCIe into system RAM near the VRAM limit, avoiding `5–10×` slowdowns; pair with `FDIT_LOW_VRAM=1` or `FDIT_STREAM_BLOCKS=1/2` for deterministic low-VRAM execution).
     - **Power management mode:** set to **`Prefer maximum performance`** (per-app for `ferrite_dit_cli.exe` / `python.exe` or global) to avoid P2/P8 clock ramp delays between steps.
3. **Match CUDA Toolkit Major Version with PyTorch in ComfyUI (`-200..400 MiB` VRAM):**
   - If your ComfyUI Python environment uses `torch+cu130` (CUDA 13.x), build `ferrite_dit.dll` with **CUDA 13.x** (`-CudaVersion 13.0` or newer) rather than CUDA 12.8 so the process loads only a single `cublasLt64_*.dll` instance instead of both `cublasLt64_12.dll` and `cublasLt64_13.dll` (saving `~200–400 MiB` of resident CUDA context VRAM inside ComfyUI).
4. **Tight-RAM Systems (`<= 16 GB` Host RAM) & Multi-Model Switching:**
   - By default on Windows, Ferrite-DiT uses a multi-threaded `ReadFile` + reusable process-wide pinned staging ring (`WinStagingPool`) + single-slab `WeightArena` (`-256 MiB` VRAM vs multi-slab on checkpoints carrying unused conditioning tensors).
   - Set `FDIT_WIN_DIRECT_IO=1` when switching large models on tight-RAM systems to bypass the Windows File Cache (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP) with `0 B` Standby List growth. Leave unset (`0`) when sufficient RAM is available to benefit from warm page-cache loads (`~7+ GiB/s`).

---

## Offline Checkpoint Preparation

Ferrite-DiT keeps original checkpoints strictly read-only and writes re-quantized `.safetensors` files to your cache directory (e.g. `~/.cache/ferrite-dit/folded/`).

### SmoothQuant Mixed-Precision `NVFP4` (Blackwell `sm_120+`)

Automatically detects `single_blocks` depth (`20` for `FLUX.2 [klein] 4B`, `24` for `FLUX.2 [klein] 9B` / `9B KV`, `28` for `FLUX.3`, `48` for `FLUX.2 [dev] 32B`) and protects first/last boundary blocks plus embedding, modulation, `guidance_in`, and output head layers in higher precision.

```bash
# Optional: calibrate per-channel raw activation max(|X_j|) on 4 steps
python src/quantize_mixed_nvfp4.py \
  --src /path/to/flux3_int8_convrot.safetensors \
  --run-calib \
  --cond ~/.cache/ferrite-dit/conds/flux3_default_cond.pt \
  --noise ~/.cache/ferrite-dit/calib/noise.pt \
  --calib ~/.cache/ferrite-dit/calib/flux3_act_max.pt

# Export SmoothQuant NVFP4 (intra-g16 RMS equalization, alpha=0.85 for FLUX.3 / 0.65 for FLUX.2 9B)
python src/quantize_mixed_nvfp4.py \
  --src /path/to/flux3_int8_convrot.safetensors \
  --out ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal.safetensors \
  --profile balanced \
  --alpha 0.85 \
  --calib ~/.cache/ferrite-dit/calib/flux3_act_max.pt
```

> **Wave FD-QFP (opt-in):** `src/quantize_mixed_nvfp4.py --smooth-mode g16_fp` enables Fixed-Point Smoothing over g16 UE4M3 micro-blocks (arXiv:2612.05140): +`0.827 dB` simulated NVFP4 PSNR over the default g16_rms, `<5 ms`/layer CPU cost, `15/15` tests PASS. The default g16_rms behavior is unchanged.

### Mixed-Precision `W4A8` / `W6A8` (Ampere `sm_80/86`, Ada `sm_89`, Blackwell `sm_120`)

```bash
python src/quantize_mixed_w4a8.py \
  --src /path/to/model_int8_convrot.safetensors \
  --out ~/.cache/ferrite-dit/folded/model_w4a8.safetensors \
  --profile balanced --bits 4
```

---

## Standalone C++ CLI (`ferrite_dit_cli`)

### 1. Text-to-Image (T2I) — `FLUX.3 NVFP4` (`1024×1024`, 4 steps)

```bash
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4_bal.safetensors \
  --txt-bin /path/to/prompt_bf16.bin \
  --seed 42 \
  --lat-h 64 --lat-w 64 \
  --steps 4 --prog-ramp \
  --vae /path/to/flux2-vae.safetensors \
  --vae-tile 64 --vae-overlap 12 --vae-sync-gn 0 \
  --out-png out_1024.png
```

> **Resolution alignment:** Latent dimensions use patchified `16×` spatial downsampling (`width = lat_w * 16`, `height = lat_h * 16`). For example, `1344×768` is `--lat-w 84 --lat-h 48`, and the nearest 16-aligned 1080p size (`1920×1088`) is `--lat-w 120 --lat-h 68`.

### 2. Text-to-Image (T2I) — `FLUX.2 Klein 9B` (`NVFP4` or `INT8 ConvRot` / `9B KV`)

```bash
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors /path/to/flux2_klein9b_nvfp4_bal.safetensors \
  --txt-bin /path/to/prompt_f2_bf16.bin \
  --seed 42 \
  --lat-h 64 --lat-w 64 \
  --steps 4 --attn sol --sol-tau 0.25 \
  --vae /path/to/flux2-vae.safetensors \
  --out-png out_f2_1024.png
```

For `FLUX.2 [dev]` checkpoints carrying `guidance_in`, pass `--guidance 4.0` (or set `FDIT_GUIDANCE=4.0`).

### 3. Image-to-Image (I2I) — Latent Denoise Blending

Pass a `[1, 128, lat_h, lat_w]` raw BF16 latent (`--init-latent`) encoded by `flux2-vae.safetensors` (or saved via `--save-latent`) together with `--denoise <strength>` in `(0, 1]`:

```bash
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4_bal.safetensors \
  --init-latent source_lat_bf16.bin \
  --denoise 0.55 \
  --txt-bin /path/to/edit_prompt_bf16.bin \
  --seed 2027 \
  --lat-h 52 --lat-w 76 \
  --steps 4 --prog-sparge \
  --vae /path/to/flux2-vae.safetensors \
  --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1 \
  --out-png out_i2i_055.png
```

### 4. Standalone `4K` (`4096×4096`) Zero-cuDNN Hann-Tiled VAE Decode

```bash
# 5x5 Hann grid (tile=64, overlap=12, sync_gn=1) — ~1.05 GiB VRAM on RTX 5060 Ti
./bin/ferrite_dit_cli --vae-only \
  --vae /path/to/flux2-vae.safetensors \
  --latent-bin lat_256x256_bf16.bin \
  --lat-h 256 --lat-w 256 \
  --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1 \
  --out-png out_4k.png

# Ultra-low-VRAM 7x7 Hann grid (tile=44, overlap=8, sync_gn=1) — ~642 MiB VRAM!
./bin/ferrite_dit_cli --vae-only \
  --vae /path/to/flux2-vae.safetensors \
  --latent-bin lat_256x256_bf16.bin \
  --lat-h 256 --lat-w 256 \
  --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 \
  --out-png out_4k_lowvram.png
```

### 5. Low-VRAM Consumer GPUs (6–8 GB VRAM)

Enable async double-buffered PCIe block streaming (`fdit_pinned_ring`):

```bash
# Stream single_blocks only (keeps double/early blocks resident)
FDIT_NVFP4_1PASS=1 FDIT_STREAM_BLOCKS=1 ./bin/ferrite_dit_cli ...

# Stream ALL transformer blocks (lowest peak VRAM)
FDIT_NVFP4_1PASS=1 FDIT_STREAM_BLOCKS=2 ./bin/ferrite_dit_cli ...

# Fine-grained control: keep N single_blocks resident in VRAM
FDIT_NVFP4_1PASS=1 FDIT_RESIDENT_BLOCKS=8 ./bin/ferrite_dit_cli ...
```

### 6. CLI Flag Reference

| Flag | Default | Description |
|---|---|---|
| `--safetensors <path>` | required | Path to `FLUX.2` or `FLUX.3` `.safetensors` (`INT8`/`W6A8`/`W4A8`/`NVFP4`) |
| `--txt-bin <path>` | constant stub | Raw BF16 prompt embedding `[txt_len, txt_in_dim]` |
| `--noise-bin <path>` | seeded | Raw BF16 Gaussian noise `[1, 128, lat_h, lat_w]` |
| `--seed <u64>` | `42` | Deterministic SplitMix64 Box-Muller seed |
| `--init-latent <path>` | none | Raw BF16 source latent `[1, 128, lat_h, lat_w]` for I2I (implies `--euler`) |
| `--denoise <float>` | `1.0` | I2I denoise strength in `(0, 1]` |
| `--guidance <float>` | `4.0` (if present) | Embedded guidance scale for `FLUX.2` models with `guidance_in` |
| `--lat-h / --lat-w <int>` | `64 / 64` | Latent height / width (`pixels = lat * 16`, range `1..1024`) |
| `--steps <int>` | `4` | Euler denoising steps |
| `--flux3-shift` | auto (`flow_map=1`) | Apply official ComfyUI `Flux3` `ModelSamplingFlux` shift ($\mu = \ln(6.93) = 1.93586$); auto-enabled for `FLUX.3 SD` (`flow_map=1`) checkpoints |
| `--flux2-shift` | off | Apply official `Flux2Scheduler` empirical-$\mu$ time-SNR shifted sigmas (recommended for `FLUX.2` 4-step T2I & I2I) |
| `--shift <float>` | auto | Explicit custom time-SNR shift $\mu \ge 0$ (`--shift 0` forces unshifted linear sigmas even on `flow_map=1`) |
| `--attn <mode>` | `sage` | `bf16` (FA-2) \| `sage` (INT8) \| `sol` (sparse) \| `sparge` (edge-guarded sparse) |
| `--prog-ramp` | off | Progressive Sol-Attn ramp (Step 0 dense, Steps `1..N-1` `tau: -0.50 → +0.50`) |
| `--prog-sparge` | off | Progressive SpargeAttn ramp (adds `k_sim` edge guard) |
| `--sol-tau <float>` | `0.50` | Sol-Attn pruning threshold (`mean + tau * std`) |
| `--sparge-sim <float>` | `0.55` | SpargeAttn K-tile self-similarity force-keep threshold |
| `--sol-keep-boundary <0\|1>` | `1` | Keep first 2 and last 2 `single_blocks` dense |
| `--fbc-thr <float>` | `0.0` | First-Block Cache relative L1 skip threshold (`<= 0` disabled) |
| `--fbc-max <int>` | `1` | Max consecutive FBC skipped steps |
| `--save-latent <path>` | none | Save final BF16 latent `[1, 128, lat_h, lat_w]` |
| `--vae <path>` | none | Path to `flux2-vae.safetensors` for stage-2 decode |
| `--vae-only` | off | Skip DiT; decode `--latent-bin` directly |
| `--vae-tile / --vae-overlap` | `64 / 12` | Latent tile size and overlap (`tile=48` or `44` for 4–8 GB VRAM) |
| `--vae-sync-gn <0\|1>` | `1` | Global FP32 GroupNorm statistics sync across tiles |
| `--vae-gn-alpha <float>` | `1.0` | GroupNorm sync blend factor `[0.0, 1.0]` |
| `--out-png / --out-ppm` | none | Output RGB8 image path (zero-dep RFC-2083 PNG or P6 PPM) |
| `--verify-dump <dir>` | none | Verify single-step cosine/RMSE against PyTorch oracle (`meta.txt`, `x.bin`, `txt.bin`, `ref_out.bin`) |
| `--te-model <path>` | none | Native C++/CUDA Qwen3 TE (`4B` / `8B` / `32B AWQ`); encodes prompts without Python (`--te-only` mode) |
| `--ref-latent <path> <h> <w>` | none | Reference latent for Ref-KV / reference-conditioned generation |
| `--dype` (+`--dype-base/-strength/-exp/-reset`) | off | Dynamic y-PE positional scaling |
| `--untwist <beta>` (+`--untwist-hf`) | `0.0` / `1.0` | Untwist RoPE reference correction |
| `--nag-scale <float>` | `0.0` | NAG (Normalized Attention Guidance) scale |
| `--detail-daemon` | off | Detail Daemon high-frequency refinement (`--detail-amount 0.03` default) |
| `--diff-mask <path>` | none | Diffusion mask for masked editing (implies Euler mode) |
| `--save-ref-kv <path>` / `--load-ref-kv <path>` | none | Save / load `.fditkv` reference KV bank |

---

## Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `FDIT_NVFP4_1PASS` | `0` | `1` enables 1-pass cached NVFP4 tensor scales on Steps `1..N-1` |
| `FDIT_NO_SPEC_SWIGLU` | `0` | `1` disables Step-0 speculative `ts0=0.5f` 1-pass SwiGLU (restores 2-pass exact bit parity) |
| `FDIT_SPEC_SWIGLU_TS` | `0.5` | Override Step-0 speculative power-of-2 tensor scale |
| `FDIT_NO_FUSE_ATTN_NVFP4` | `0` | `1` disables fused NVFP4 output epilogue in `sage_attn_int8_kernel` |
| `FDIT_NO_FUSE_SAGE_Q` | `0` | `1` disables in-place INT8 `Q` pre-quantization inside QKNorm+RoPE |
| `FDIT_NO_FUSE_RES_ADALN` | `0` | `1` disables fused gated-residual + AdaLN |
| `FDIT_NO_FUSE_ROPE_KMEAN` | `0` | `1` disables fused RoPE + K-mean/V-max stats |
| `FDIT_NO_ASYNC_UNMAP` | `0` | `1` disables deferred Step-2 async `munmap` |
| `FDIT_WIN_MMAP_LOAD` | `0` | Windows only: `1` forces legacy `MapViewOfFile` loading instead of the multi-threaded `ReadFile` + pinned staging ring fast path |
| `FDIT_NO_SINGLE_SLAB` | `0` | Windows only: `1` disables single-slab resident `WeightArena` pre-allocation (reverts to `256 MiB` multi-slab allocator) |
| `FDIT_NO_PIN_CACHE` | `0` | Windows only: `1` disables the process-wide reusable pinned staging ring (`WinStagingPool`) across consecutive engine loads |
| `FDIT_WIN_DIRECT_IO` | `0` | Windows only: `1` enables opt-in `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED` + IOCP direct NVMe loading (`0 B` Windows Standby List growth on tight-RAM multi-model hosts) |
| `FDIT_NO_PRELOAD_VAE` | `0` | `1` disables overlapped background VAE weight preload & teardown |
| `FDIT_NO_LT_WARMUP` | `0` | `1` skips overlapped `cuBLASLt` warmup thread |
| `FDIT_NO_WEIGHT_ARENA` | `0` | `1` allocates weights individually instead of single contiguous arena |
| `FDIT_STREAM_BLOCKS` | `0` | `1` stream single blocks, `2` stream all blocks via `fdit_pinned_ring` (`PinnedHostArena` single-slab pinned allocation) |
| `FDIT_RESIDENT_BLOCKS` | `-1` | Explicit count of resident `single_blocks` (`-1` = auto) |
| `FDIT_CUDA_GRAPH` | `0` | `1` enables 2-slot LRU CUDA Graph capture with `d_sol_tau` device-scalar replay across `--prog-ramp` / `--prog-sparge` steps and multi-image batches |
| `FDIT_VAE_CUDA_GRAPH` | `auto` | Per-tile VAE CUDA Graph cache: `0` = off, `1` = on for all tiles, unset (`auto`) = ON for multi-tile (`2K`/`4K`) decodes and OFF for single-tile `1K` |
| `FDIT_LOW_VRAM` | `0` | `1` enables conservative scratch/workspace sizing |
| `FDIT_GUIDANCE` | `4.0` | Embedded guidance scale when checkpoint contains `guidance_in` |
| `FDIT_NVFP4_ALGO_CACHE` | `~/.cache/ferrite-dit/nvfp4_lt_v1.txt` | Disk cache path for tuned NVFP4 `cuBLASLt` algorithm IDs |
| `FDIT_VAE_CONV_MODE` | `auto` | `auto` \| `wino` \| `igemm` \| `im2col` |
| `FDIT_VAE_WINO_FP16` | auto | `0` forces BF16 `C32F` Winograd on consumer GPUs (auto `1` on `sm_86/89/120+`, `0` on `sm_80`) |
| `FDIT_VAE_MID_FP16` | auto | `0` forces BF16 `C32F` on `mid.attn_1` |
| `FDIT_VAE_NO_FUSED_GN` | `0` | `1` disables producer-fused GroupNorm-32 epilogues (restores standalone GN pass) |
| `FDIT_VAE_NO_WINO_U4` | `0` | `1` disables `uint4` sparse Winograd upsample transform |
| `FDIT_VAE_NO_INPLACE_UP` | `0` | `1` disables in-place bottom-to-top upsample convolution |
| `FDIT_VAE_LT_NO_TUNE` | `0` | `1` skips first-run VAE `cuBLASLt` heuristic sweep |
| `FDIT_VAE_ALGO_CACHE` | `~/.cache/ferrite-dit/vae_lt_v1.txt` | Disk cache path for tuned VAE `cuBLASLt` algorithm IDs |

### Restoring Golden Bit-Exact Reference Output (`BF16` VAE + 2-Pass SwiGLU)

```bash
FDIT_NVFP4_1PASS=1 FDIT_NO_SPEC_SWIGLU=1 \
FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0 FDIT_VAE_NO_FUSED_GN=1 \
./bin/ferrite_dit_cli --safetensors flux3_nvfp4_bal.safetensors ...
```

---

## ComfyUI Integration (Opt-In Custom Nodes)

Copy or symlink `comfy_node/` into `<ComfyUI>/custom_nodes/ferrite_dit` (requires **zero** edits to ComfyUI core):

```bash
ln -s /path/to/ferrite-dit/comfy_node /path/to/ComfyUI/custom_nodes/ferrite_dit
```

**`17` nodes** appear under the **`Ferrite-DiT`** category — `4` legacy Local-CUDA nodes plus `13` production nodes spanning Local CUDA and Remote Server SSE backends:

*Local CUDA nodes:*
1. **`FerriteDiTFlux3SampleStandalone`** — Standalone C++/CUDA `FLUX.2`/`FLUX.3` Euler sampler (`INT8`/`W6A8`/`W4A8`/`NVFP4`, 1-pass NVFP4, Sol/SpargeAttn, FBC, TaylorSeer, `fdit_pinned_ring` streaming).
2. **`FerriteDiTVAEDecodeCpp`** — Direct zero-cuDNN C++/CUDA Hann-tiled VAE decoder (`~642–1,052 MiB` VRAM at `4K`).
3. **`FerriteDiTVAEDecodeHannTiled`** — Hann-tiled VAE decoder with selectable `cpp_zero_cudnn` or `pytorch_bf16` backend.
4. **`FerriteDiTLoraFoldConvRot`** — Single-rotation Regular Hadamard LoRA folding or exact rank-$r$ BF16 bypass.

*Production nodes (Local CUDA + Remote Server SSE):*
5. **`FerriteRemoteServerConfig`** — Remote `ferrite-server` connection config (URL, Bearer token).
6. **`FerriteLoadModel`** — Load Model (Remote / Local) with live VRAM reporting.
7. **`FerriteQwen3TextEncode`** — Native C++/CUDA Qwen3 TE text encoding (`4B` / `8B` / `32B AWQ`).
8. **`FerriteRefKVAttach`** — Attach `.fditkv` reference KV bank for reference-conditioned generation.
9. **`FerriteGenerate`** — Generate (T2I / Ref-KV / NAG / DyPE) with SSE step progress & cancel.
10. **`FerriteEditE1v2c`** — E1-v2c Edit (Inpaint / Outpaint / Attentive Eraser / LanPaint-RF) — **remote-only** (requires a connected `ferrite-server`; runs as an `expand_inpaint` job with SSE progress).
11. **`FerriteDarkroomFX`** — Darkroom Post-FX (Optical V4.2 chain, binary `/v1/darkroom/render`).
12. **`FerriteSeedVR2Upscale`** — SeedVR2 `3B` / `7B-sharp` 1-step super-resolution (4K–8K).
13. **`FerriteAlphaAnything`** — AlphaAnything + MLFE RGBA matting / defringe.
14. **`FerriteMiniMaxH3Generate`** — MiniMax H3 `20B W4A8` image T2I generation.
15. **`FerriteZImageGenerate`** — Z-Image-Turbo / Base / Edit 6B S3-DiT generation (Wave FD-W7d live-verified).
16. **`FerriteDepthMoGe2`** — MoGe-2-ViT-S metric depth estimation (`fdit_depth_moge2.cu`; Wave FD-W10a/b/c).
17. **`FerriteDepthBokeh`** — Physical linear-light optical bokeh from depth (CUDA-Graph zero-alloc; Wave FD-W10a/b/c).

Set `FERRITE_DIT_LIB=/path/to/libferrite_dit.so` (or `.dll` on Windows) if the library is built outside `~/.cache/ferrite-dit/cuda-build/bin/` or `cuda/build/bin/`.

---

## Rust Workspace (`studio/Cargo.toml`)

The Rust workspace ships three binaries plus the headless core library:

```bash
# Build everything (ferrite-studio-core, ferrite-server, ferrite CLI, ferrite-mcp)
cargo build --manifest-path studio/Cargo.toml --release

# Full workspace gate: fmt + clippy (-D warnings) + tests
cargo fmt --manifest-path studio/Cargo.toml --check
cargo clippy --manifest-path studio/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path studio/Cargo.toml
```

- **`ferrite-server`** — Unified networked server: `/v1/*` HTTP/SSE/WS routes, SHA-256 constant-time Bearer auth, content-addressed `/v1/assets`, single-writer async GPU job queue with mid-step cancellation, binary `/v1/darkroom/render`, safe `/v1/export`, `/v1/mcp` JSON-RPC 2.0 endpoint (17-tool MCP catalog incl. `ferrite_skin_blotch_v8` / `ferrite_lens_match` / `ferrite_roi_chain_lock`), the 3 V8 HTTP POST routes (`/v1/v8/skin-blotch`, `/v1/v8/lens-match`, `/v1/v8/roi-chain-lock`), and `--serve-ui` static bundle serving.
- **`ferrite` CLI** — Dual-mode: local CUDA `StudioService` mode or remote `--server /v1/*` mode (`health`, `models`, `generate`, `edit`, `upscale`, `darkroom`, `depth`, `matting`, `lora`, `optical-sculpt`, `qwen21-run`, `qwen21-batch`, `skin-blotch-v8`, `roi-chain-lock`, `lens-match`, `serve`).
- **`ferrite-mcp`** — Dual-mode MCP server: `--stdio` JSON-RPC 2.0 or the server's `/v1/mcp` endpoint; the current `ferrite-server` MCP tool catalog is **17 tools** (incl. `ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`).

> **Waves FD-W24c / FD-W24d (master `acf6df9`) — zero-Python Rust commands:** `ferrite optical-sculpt --input <in> --output <out> [--preset off|d2|d3] [--opacity 0..1] [--lib-path <lib>]` runs the V7 zero-silhouette-mask optical sculpt natively (~**147 ms** live, default preset `d2`). `ferrite qwen21-run --prompt <text> --output <out> --dit <ckpt> --te <ckpt> --vae <ckpt> --tokenizer-dir <dir> [--uncond <text>] [--lora ...] [--fun-ctrl ...] [--lib-path <lib>]` runs the full zero-Python Qwen-Image-2.1 E2E pipeline via the safe RAII wrapper in `ferrite-studio-core/qwen21_sculpt.rs`. `ferrite qwen21-batch --manifest <jobs.json> --dit <ckpt> --te <ckpt> --vae <ckpt> --tokenizer-dir <dir> [--lora ...] [--fun-ctrl ...] [--lib-path <lib>]` runs 1..=64 photos through ONE zero-reload `fdit_qwen21_pipeline_run_batch_f32` call (**2.04×–2.74×** throughput, 4/4 bit-exact parity incl. `CFG=2.0`, **0 B** leak).

> **Wave FD-W25 (HEAD `6eef915`) — optical finishing & ROI commands:** `ferrite skin-blotch-v8 --input <in> --out <out> [--preset off|standard|angel-tan] [--opacity 0..1] [--protect-mask <path>] [--chain-mask <path>] [--linear] [--lib-path <lib>]` runs the pure-CUDA V8 3-band OKLab optical skin-blotch evening (He & Sun `s=4` Fast Guided Filter, exact `0-ULP` chain shield; **15.32 ms @ 26MP**, **104/104** PASS, **9/9** kernels `STACK:0/LOCAL:0`, **0 B** leak). `ferrite roi-chain-lock --composited <in> --orig <ref> --out <out> [--chain-mask <path>] [--chain-threshold 0.15] [--rect x0,y0,x1,y1[,feather]] [--ellipse cx,cy,rx,ry,angle[,feather]] [--normalized] [--lib-path <lib>]` runs the pure-CUDA `0-ULP` post-composite chain with the 16-shape (rect + rotated ellipse) ROI restorer and feathered protect mask (**0.85–2.37 ms @ 26MP**, **76/76** PASS, CUDA Graph PASS). Combined CLI suite: **29/29** tests PASS. The matching zero-Python Rust RAII API lives in `ferrite-studio-core/src/v8_skin_roi.rs` (`ferrite_studio_core::v8_skin_roi`: **14/14** live GPU PASS), alongside the 4-stage `13→27mm` optical lens match (`fdit_lens_match_apply_rgb_f32`: **12.98 ms @ 26MP**, **119/119** PASS, `1.6e-6` CPU golden parity; superseded by FD-W25m: **12.975 ms @ 26MP**, **123/123** PASS).

> **Waves FD-W25i / FD-W25n (master `b808acb`) — lens-match Rust API & CLI:** `ferrite lens-match -i <in> -o <out> [--preset off|wide-13to27|pro|subtle|natural] [--opacity 0..1] [--linear] [--dry-run] [--lib-path <lib>]` runs the zero-Python 4-stage optical lens match natively (default preset `wide-13to27`; aliases: `pro` -> `wide-13to27`, `natural` -> `subtle`; `--dry-run` validates args and emits a JSON summary without loading the GPU or writing output; runs locally against the probed C ABI engine OR remotely via `--server`). The matching safe RAII zero-Python Rust API lives in `ferrite-studio-core/src/lens_match.rs` (`LensMatchPreset`, `lens_match_config_for_preset`, `apply_lens_match_rgb_f32`: **13/13** live GPU + unit tests PASS); the CLI adds **12/12** offline tests PASS. Kernel fix FD-W25m (`8c1104c`) splits the `fd_lm_atan2` domain fold at `tan(pi/8)` eliminating axis hue drift (**12.975 ms @ 26MP**, **123/123** checks PASS, all 6 kernels `STACK:0 / LOCAL:0`).

> **Wave FD-W25l-v2 (master `dcd6e6e`) — ferrite-server V8 HTTP + MCP endpoints:** 3 new HTTP POST routes — `POST /v1/v8/skin-blotch` (`image_sha256`, `preset`: `off|natural|standard|editorial|angel-tan`, `opacity`, `linear`, `dry_run`), `POST /v1/v8/lens-match` (`image_sha256`, `preset`: `off|wide-13to27|pro|subtle|natural`, `opacity`, `linear`, `dry_run`), and `POST /v1/v8/roi-chain-lock` (`source_sha256`, `edited_sha256`, `shapes` tagged by `kind`: `rect` / `rotated_ellipse`, `dry_run`) — plus 3 matching MCP tools in `studio/crates/ferrite-server/src/mcp.rs` (`ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`), bringing the total MCP tool catalog to **17 tools** (up from 14). Server test suite: **32/32** tests PASS; `cargo clippy -- -D warnings`: 0 warnings.

> **Wave FD-W25p (master `2cc6b36`) — ferrite-cli remote `--server` V8 mode:** wired `--server` remote HTTP execution for all three V8 CLI commands — `ferrite skin-blotch-v8`, `ferrite lens-match` (both live execution and `--dry-run`), and `ferrite roi-chain-lock`. Upfront client-side validation (`--opacity` finite `[0, 1]`, preset name, shape syntax; `--protect-mask` / `--chain-mask` rejected upfront in remote mode because mask planes are local-only) runs BEFORE any HTTP upload traffic. Uploads inputs to `POST /v1/assets`, posts JSON to `/v1/v8/{skin-blotch,lens-match,roi-chain-lock}`, downloads `asset_sha256` from `GET /v1/assets/{sha}` (skipped on `--dry-run`), and writes `--out` atomically. Combined CLI suite: **67/67** tests PASS (`11` unit + `21` `cli_e2e` + `18` `w25h_cli_v8` + `12` `w25n_cli_lens_match` + `5` `w25p_cli_v8_remote`); `cargo clippy -p ferrite-cli --all-targets -- -D warnings`: 0 warnings. All three V8 commands run locally against the probed C ABI engine OR remotely via `--server`; mask planes (`--protect-mask` / `--chain-mask`) are supported in local mode only.

> **Wave FD-W6b–W9 status (historical, 2026-12-08):** Studio/Server/CLI/ComfyUI wiring is complete for MiniMax H3 (`fdit_minimax_h3.cu` / `fdit_minimax_vae.cu`, `20B W4A8` + Qwen3-VL-32B TE + 24L ViT VAE), E1-v2c edit ops, Optical V4.2 Face-ROI (BlazeFaceFullRange, IoU `0.9981`), AlphaAnything RGBA matting, Sovereign Guidance (CFG-Zero\* / APG / FreSca), Step-Caching (TaylorSeer / MagCache / FBC), High-Order Samplers & Schedules (Heun\+\+, `res_3s`, GITS), `.fditkv` multi-ref KV persistence, and SeedVR2 options (`color_fix` / `latent_noise` / `tile_overlap`). The Z-Image-Turbo 6B S3-DiT engine (`fdit_zimage.cu`) is bound at full FFI parity with the native 16-ch FLUX.1/Z-Image VAE and was live-verified in Wave FD-W7d (`e19af39`, `5ae1a0a`: resident INT8 ConvRot + NVFP4 Schema A/B TC GEMM — `0.998 s` warm load, `3.91 s` DiT, `6.66 GiB` VRAM). Wave FD-W10a/b/c adds MoGe-2-ViT-S metric depth + physical linear-light optical bokeh (`fdit_depth.h`, `fdit_depth_moge2.cu`, `fdit_depth_bokeh.cu`) wired in Studio Core (`depth_estimate`/`depth_bokeh`) and ComfyUI (`FerriteDepthMoGe2`, `FerriteDepthBokeh`); Server/CLI/MCP depth routes are in progress.

### Studio UI & `--serve-ui`

```bash
cd studio
npm ci && npm run build          # Vite production bundle -> studio/dist
```

Launch the server with the bundled UI:

```bash
ferrite-server --serve-ui --api-key <Bearer token>
# Serves the Studio Web UI at http://127.0.0.1:<port>/ with Bearer auth
# (API key also via FERRITE_API_KEY; SSE/WS use ?token= query auth)
```

The Studio Web/Tauri v2 UI supports Light/Dark themes, a Server Switcher (Local/Remote), Job Queue drawer with live SSE step progress & mid-step cancel, and responsive layout from `390 px` mobile to `2560 px` ultrawide.

---

## Verification & Self-Tests

```bash
# 1. FWHT-256 bit-exact parity & HBM bandwidth test
./bin/test_fwht256

# 2. Repeated-cycle VAE VRAM leak & determinism test
python tests/stress_test_ferrite_dit.py vae

# 3. Unfiltered CUDA memory safety & leak check
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 ./bin/test_fwht256
```
