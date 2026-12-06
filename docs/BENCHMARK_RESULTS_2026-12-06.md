# `Ferrite-DiT` Real-Silicon Benchmark Report (`2026-12-06`)

- **Hardware Measured:** `NVIDIA GeForce RTX 5060 Ti 16GB` (`sm_120`, `448 GB/s` GDDR7, `15,849.8 MiB` usable CUDA) + hard VRAM caps mimicking `RTX 3060 8GB` Windows WDDM (`--mem-frac 0.45` = `7.13 GiB`) and `6 GB` laptop GPUs (`--mem-frac 0.35` = `5.55 GiB`).
- **Software Stack:** PyTorch `2.14.1+cu132`, `triton 3.8.0`, `nvcc 13.2.86`, ComfyUI-latest `v0.46.0` (100% read-only!), `comfy_kitchen` CUDA backend.
- **GPU Sharing Hygiene:** Every GPU invocation ran under `scripts/gpu_run.sh` (`flock -w 300 /tmp/local_5060ti.lock` + `/tmp/local_5060ti.want_ferrite` yield). Yielded automatically **`4/4` times** to `Ferrite-MoE` with **0 collisions, 0 OOMs**, returning VRAM to **`2 MiB / 16,311 MiB`** after every burst.
- **Checkpoints & Seed:** Fixed prompt cached in `.fcond`, fixed noise `seed=42`, `CFG=1.0`. All original `.safetensors` files left untouched; folded/quantized copies live in `/home/kari/.cache/ferrite-dit/folded/`.

---

## 1. Key Forensic Discoveries (Proved on Real Silicon)

1. **`ConvRot` is Regular Hadamard $H_4^{\otimes 4}/16$, NOT Sylvester $H_2^{\otimes 8}$:**
   Verified in `comfy_kitchen/tensor/int8_utils.py`: $H_4 = J_4 - 2\cdot\text{anti-diag}(I_4)$ (symmetric orthogonal, $H^T = H, H^2 = I$).
2. **`0.063 LSB` Vanishing-Delta Trap for `distil-4step` LoRA:**
   `flux3-klein-distil-4step.safetensors` (`160.9 MiB`, `271` rank-`32` `BF16` adapters, split `q/k/v_proj` -> fused `qkv`) has `rms(|ΔW|) / INT8_step = 0.063`. Nearest-rounding erases **`99.96%` of `INT8` elements** (`lat_cos=0.5728`, nearly identical to `no_lora=0.5309`).
   - **Fix (`ROI #1` `hadamard_sr`):** Single-rotation Regular-Hadamard fold directly in rotated space (`W_rot + s * B @ (A @ H_256^T)`) + deterministic **unbiased stochastic rounding** beats `stock_comfy`'s double-rotation (`dequant -> BF16 -> +BA -> requant`) by **`+1.15 dB` PSNR** (`26.68` vs `25.53 dB` vs exact rank-32 `BF16` bypass), with **`0` `qt_dequantize` calls** and **`0` extra VRAM**.
   - **Stacked Multi-LoRA:** `distil-4step:1.0 + consistency:0.75` maps **`529/529` adapters (`0` unmapped)** into `172` `I8` + `13` `BF16` layers (`min_weight_cos = 0.999962`, `5,807,427,339 B` exact same disk size, `9.62s` fold).
3. **`comfy_kitchen` Embedded Attention & Grouped `W4A8`/`W6A8`:**
   `FLUX.3` checkpoints embed `33× {"attention":"comfy_kitchen_int8"}`. `comfy_kitchen` also compiles native `sm_80+` CUDA kernels (`RTX 3060 sm_86` + `RTX 5060 Ti sm_120`!) for **`sol_attn`** (sparse top-K `INT8` attention) and **`asym_w4a8_int8` / `w6a8_int8`** (Lloyd-Max 4-bit / uniform 6-bit weights + `A8` ConvRot activations).

---

## 2. `ROI #1` — 5-Way LoRA Accuracy & Speed Showdown (`1024×1024`, `4st`, `euler/simple`)

| Arm | `steady ms/step` | `peak alloc` / `nvidia-smi` | `qt_dequant` | `lat_cos` vs `BF16 oracle` | `vs bypass_exact` (`cos` / `PSNR` / `SSIM` / `MAE`) |
|---|---:|---:|---:|---:|---|
| **`oracle_bf16`** (`W+BA` in `BF16`) | `811.8 ms` (`2.61×` slower) | `10,975 / 11,364 MiB` | `0` | `1.00000` | `0.8941 / 23.11 dB / 0.8157 / 8.44` *(A8 noise)* |
| **`stock_comfy` (co-resident TE+DiT)** | `310.5 ms` (`step0 4,013 ms`) | `10,605 / 11,112 MiB` | `172` | `0.90725` | `0.9487 / 25.53 dB / 0.8835 / 5.57` |
| **`stock_comfy` (isolated DiT)** | `311.3 ms` (`step0 2,599 ms`) | `5,950 / 6,430 MiB` | `172` | `0.90725` | `0.9487 / 25.53 dB / 0.8835 / 5.57` |
| **`hadamard_nearest`** *(ablation)* | `311.5 ms` | `6,036 / 6,474 MiB` | `0` | `0.57277` *(erased!)* | `0.5583 / 18.06 dB / 0.5670 / 20.82` *(vs stock)* |
| **`hadamard_sr` (`ROI #1` winner)** | **`311.7 ms` (`2.60×` vs BF16)** | **`6,036 / 6,474 MiB` (`-4,638 MiB`)** | **`0`** | **`0.88179`** | **`0.9589 / 26.68 dB / 0.9024 / 4.83` (`+1.15 dB`!)** |
| **`bypass_exact`** (rank-32 `BF16`) | `456.2 ms` (`+145 ms` eager) | `6,441 / 7,222 MiB` | `0` | `0.89414` | `1.0000 / ∞ / 1.0000 / 0.00` |
| **`no_lora_base`** *(sanity)* | `311.4 ms` | `6,036 / 6,474 MiB` | `0` | `0.53090` | — |

---

## 3. `ROI #2` — Strict 3-Stage Zero-Swap + GroupNorm-Synced 2D-Hann Tiled `BF16` VAE

### Tiled VAE Accuracy vs Full Stock `FP32` `flux2-vae` (`1024×1024`, dropping encoder: `320.6 -> 94.6 MiB` = `3.39×` smaller!)
| Mode | Tiles | Decode `s` | `peak alloc` / `smi` | `PSNR` (dB) | `SSIM` | `MAE` (`/255`) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16_full_1tile` | `1×1` | `0.560 s` | `775.0 / 1,118 MiB` | **`52.44 dB`** | **`0.99776`** | **`0.363`** |
| `bf16_2x2_local_gn` *(naive tiled)* | `2×2` (`tile=40, ov=12`) | `0.511 s` | `430.3 / 754 MiB` | `35.98 dB` | `0.99215` | `3.140` |
| `bf16_2x2_sync_gn (alpha=0.70)` | `2×2` (`tile=40, ov=12`) | `0.585 s` | `430.4 / 802 MiB` | `37.66 dB` | `0.99357` | `2.563` |
| **`bf16_2x2_sync_gn (alpha=1.00)`** | `2×2` (`tile=40, ov=12`) | **`0.581 s`** | **`430.4 / 802 MiB`** | **`38.45 dB` (`+2.47 dB`!)** | **`0.99400`** | **`2.324`** |

### Full 3-Stage Subprocess Isolation under `--mem-frac 0.45` (`7.13 GiB` = `RTX 3060 8GB` WDDM cap)
- **Stage 1 (`Qwen3-VL-4B INT8` TE):** `5,098 MiB` `smi` (`4,798 MiB` alloc), `1.07 s` encode (`4.04 s` cold) -> `.fcond` -> exit (`2 MiB`).
- **Stage 2 (`FLUX.3 INT8` `hadamard_sr`):** `6,474 MiB` `smi` (`6,036 MiB` alloc), `312.2 ms/step` -> `latent.pt` -> exit (`2 MiB`).
- **Stage 3 (`Hann Tiled BF16 VAE`):** `802 MiB` `smi` (`430.4 MiB` alloc), `0.58–0.84 s` decode -> `image.png` -> exit (`2 MiB`).
- **Peak VRAM vs stock co-resident (`11,112 MiB`):** **`-4,638 MiB` (`-41.7%`)** for `INT8`, **`-5,360 MiB` (`-48.2%`)** for `W6A8`, **`-6,580 MiB` (`-59.2%`)** for `W4A8`!

---

## 4. `ROI #3 / #4 / #5` — Attention Microbench, Mixed-Precision Pareto, High-Res `1024² → 3072²`, & `TaylorSeer`

### Direct Attention Kernel Benchmark (`H=24, D=128`, `BF16` I/O on `RTX 5060 Ti`)
| Resolution (`N` tokens) | `PyTorch SDPA (BF16)` | `ck.int8_attention` (Dense INT8) | `ck.sol_attn (tau=0.85)` (Sparse Top-K INT8) |
|---|---:|---:|---:|
| **`2048×2048` (`16,640`)** | `75.95 ms` (`1.00×`) | **`25.42 ms` (`2.99×`, `cos=0.99986`)** | **`7.84 ms` (`9.68×` vs SDPA!)** |
| **`3072×3072` (`37,120`)** | `377.00 ms` (`1.00×`) | **`122.43 ms` (`3.08×`)** | **`32.73 ms` (`11.52×` vs SDPA!)** |

### End-to-End Resolution & Mixed-Precision Pareto (`FLUX.3` `4-step`, keeping `image.0, image_cond.0, single.0, single.27` in `INT8`!)
| Config (Disk Size, VRAM Cap) | Resolution | `steady ms/step` | `DiT 4st` / `VAE tiled` | `DiT alloc` / `smi peak` | `VAE alloc` / `smi` | Fidelity vs `INT8` (`lat_cos` / `PSNR` / `SSIM`) |
|---|---|---:|---:|---:|---:|---|
| `INT8 ConvRot` (`5.41 GiB`, `8GB cap`) | `1024²` (`1.0 MP`) | **`312.2 ms`** | `4.46 s` / `0.58 s` | `6,036 / 6,474 MiB` | `430 / 802 MiB` | `1.0000` *(ref)* |
| **`W6A8` mixed** (`4.57 GiB`, `8GB cap`) | `1024²` (`1.0 MP`) | `332.0 ms` | `3.37 s` / `0.80 s` | `5,107 / 5,752 MiB` | `462 / 802 MiB` | **`0.8957 / 22.81 dB / 0.8031`** (`wt_err 0.021`) |
| **`W4A8` mixed** (`3.46 GiB`, **`5.55G cap`**) | `1024²` (`1.0 MP`) | `329.7 ms` | `3.10 s` / `0.66 s` | **`4,035 / 4,532 MiB`** | `462 / 802 MiB` | `0.8615 / 22.29 dB / 0.7739` (`wt_err 0.073`) |
| `INT8 ConvRot` (`5.41 GiB`) | `1536²` (`2.36 MP`) | `848.5 ms` | `4.56 s` / `1.87 s` | `6,510 / 7,170 MiB` | `570 / 802 MiB` | — |
| `INT8 ConvRot` (`5.41 GiB`) | `2048²` (`4.19 MP`) | `1,851.5 ms` | `8.53 s` / `3.34 s` | `7,167 / 8,064 MiB` | `540 / 1,032 MiB` | `1.0000` *(ref)* |
| **`W4A8` dense** (`3.46 GiB`, **`8GB cap`**) | `2048²` (`4.19 MP`) | `1,862.7 ms` | `9.79 s` / `3.34 s` | **`5,163 / 6,070 MiB`** | `540 / 1,032 MiB` | **`0.8557`** (`0` swap in `7.13 GiB`!) |
| **`W4A8 + sol_attn`** (`tau=0.85`, **`8GB cap`**) | `2048²` (`4.19 MP`) | **`1,278.8 ms` (`1.46×`)** | **`7.18 s`** / `3.34 s` | **`5,276 / 6,234 MiB`** | `540 / 1,032 MiB` | `0.7519` *(vs `W4A8` dense)* |
| **`W4A8` dense** (`3.46 GiB`, fits `12GB`!) | **`3072²` (`9.44 MP`)** | `6,328.5 ms` | `26.17 s` / `4.88 s` | **`7,049 / 8,712 MiB`** | **`538 / 912 MiB`** | `1.0000` *(3K ref)* |
| **`W4A8 + sol_attn`** (`tau=0.85`, fits `12GB`!) | **`3072²` (`9.44 MP`)** | **`3,496.2 ms` (`1.81×`!)** | **`14.79 s` / `4.88 s`** | **`7,314 / 9,086 MiB`** | **`538 / 912 MiB`** | **`0.8263`** *(vs `W4A8` dense; **`19.7s` total 9.44 MP!**)* |

### `16-Step FLUX.3 SD` (`er_sde/simple`, `1024²`): Middle-Step 2nd-Order `TaylorSeer`
- **Exact `16/16` evals:** `320.3 ms/step`, `dit_sample = 8.40 s` (`total = 11.12 s`, `6,492 MiB`).
- **`TaylorSeer` (`12` exact + `4` predicted @ `2.38 ms/step`):** **`235.1 ms/step` (`1.36×` faster)**, `dit_sample = 4.97 s` (`total = 7.60 s`, `lat_cos = 0.8879`, `img_cos = 0.9947`).

---

## 5. Phase B — Standalone Dual-Arch CUDA Library & Zero-Python `Flux3` Engine (`sm_86` + `sm_120`, Win `.dll` + Linux `.so`)

Built `bin/libferrite_dit.so` (**`584 KB`**, `4` cubins: `2× sm_86` `RTX 3060` + `2× sm_120` `RTX 5060 Ti`, **`0` warnings** under `-Wall -Wextra`, `18` exported `extern "C"` `FDIT_API` symbols) + `bin/ferrite_dit_cli` (**`27 KB`**, zero Python / zero PyTorch!).

### 5.1 `#263` Cold-Eyes Hardening & Non-Compressible Random-Data `FWHT-256` Re-Verification
All `#263` findings resolved (`P0`: trailing `__syncthreads()` in `block_reduce_sum/max` closing `s_red` WAR race; `P1-1`: capture-safe per-device `std::atomic<int>[16]` `cudaFuncSetAttribute` cache + `INT_MAX`/opt-in SMEM bounds; `P1-2`: `eps > 0 && isfinite(eps)` + `!isfinite` guard in `quant_i8_round`; `P1-3`: `fdit_pinned_ring.hpp` `SIZE_MAX-255` guard, `!h2d_stream_||n_bytes==0`, `prefetched_[]`, `cudaStreamSynchronize` in `destroy()`; `P2-1..4`: in-place `fdit_fwht256_f32`, aligned doc comment, unified `bin/` output dir for Windows DLL lookup, **non-compressible pseudo-random `BF16` benchmark input**):

| Kernel (`2048²` shape `M = 16,640`, random `BF16`) | Accuracy vs `FP64` Dense $H_{256}$ | Time (`ms`) | Effective BW (`GB/s`) | `%` of `448 GB/s` GDDR7 Peak |
|---|---|---:|---:|---:|
| `fdit_fwht256_f32` (`K=3072`, in-place safe) | **`max_abs_err = 0.000e+00`** | — | — | Bit-exact! |
| `fdit_convrot_quant_i8_bf16` (`K=3072`) | Bit-exact | **`0.384 ms`** | **`399.2 GB/s`** | **`89.1%`** |
| **`fdit_adaln_convrot_quant_i8_bf16`** *(3-fused, `K=3072`)* | **`max_qdiff = 0, cos = 1.000000000`** | **`0.388 ms`** | **`395.1 GB/s`** | **`88.2%`** *(+4 µs for AdaLN!)* |
| **`fdit_swiglu_convrot_quant_i8_bf16`** *(3-fused, `K=9216`)* | **`max_qdiff = 0, cos = 1.000000000`** | **`1.884 ms`** | **`407.1 GB/s`** | **`90.9%`** |

### 5.2 Standalone PTX `mma.sync.m16n8k16` FlashAttention-2 & Per-Op Parity (`H=24, D=128`)
- `fdit_qknorm_rope_4d_qkv_bf16` vs ComfyUI `EmbedND + RMSNorm + _apply_rope1`: **`Q cos = 0.9999974`, `K cos = 0.9999973`** (`N=130`, unaligned non-pow2).
- `fdit_flash_attn_qkv_bf16` (register-only online softmax via `exp2f`, zero SMEM for `S/P/O`, `Bc=64`, `34 KiB` SMEM, `2` CTAs/SM):
  - **`N=130`:** `0.03 ms` (`cos = 0.9999975`, `max_abs = 0.00391`).
  - **`N=4,176` (`1024²`):** **`6.03 ms`** (`5.10×` faster than initial `30.78 ms` WMMA prototype, `81%` of PyTorch cuDNN SDPA `4.88 ms`, **`cos = 0.9999955`, `max_abs = 0.00098`**!).

### 5.3 Standalone Zero-Python `ferrite_dit_cli` (`FLUX.3` 38 Active t2i Blocks, `152` `I8` + `10` `BF16` Layers)
- **Full 38-block single-step parity (`t=0.75` exact in `BF16`, `1024×1024`, `txt_len=80`):**
  - vs PyTorch `Flux3` (`BF16 SDPA`): **`cosine = 0.986798`** (`rel_frob = 0.1621`, `rmse = 0.1268`) *(remaining `0.013` is higher-precision `FP32` intermediate inside our triple-fused `AdaLN+FWHT-256` vs ComfyUI's `BF16` intermediate!)*.
  - vs PyTorch `Flux3` (`ck.int8_attention`): **`cosine = 0.976641`** (native FA2) / **`0.979770`** (`ck.int8_attention` C ABI callback).
- **Cold Load:** **`731–742 ms`** (vs ComfyUI `2,715–4,013 ms` = **`3.7×–5.5×` faster cold load!**).

| Resolution | Standalone `ferrite_dit_cli` (Naive WMMA -> **`mma.sync` FA2**) | C++ Engine + `ck.int8_attn` callback | ComfyUI `INT8` | Standalone VRAM (`cudaMemGetInfo` total) vs ComfyUI `smi` |
|---|---:|---:|---:|---|
| **`1024×1024`** | `1,349.3` -> **`533.5 ms/st` (`2.53×`!)** *(cold 4st: **`2.93s`** vs `6.3s` ComfyUI!)* | **`410.4 ms/st`** | `311.7 ms/st` | **`5,794 MiB`** (`5,656` delta) vs `6,474 MiB` (**`-680 MiB`!**) |
| **`1536×1536`** | `5,761.7` -> **`1,713.1 ms/st` (`3.36×`!)** | — | `848.5 ms/st` | **`6,520 MiB`** (`6,382` delta) vs `7,170 MiB` (**`-650 MiB`!**) |
| **`2048×2048`** | `16,910.9` -> **`4,328.7 ms/st` (`3.91×`!)** | **`2,255.7 ms/st`** | `1,851.5 ms/st` | **`7,130 MiB`** (`6,992` delta) vs `8,064 MiB` (**`-934 MiB`!**) |

---

## 6. `W6A8` Hybrid-Boundary `sol_attn` `tau` Sweep (`19` Dense Boundary + `24` Sparse Interior Blocks)

Previews (`1024px`) saved under `/home/kari/.cache/ferrite-dit/previews/`.

| Run Tag | Resolution | `steady ms/st` | Speedup vs Dense | `alloc` / `smi` (`MiB`) | `lat_cos` | Image Metrics vs `3072²` Dense |
|---|---|---:|---:|---:|---:|---|
| **`w6a8_2048_dense`** | `2048²` | `1,860.0 ms` | `1.00×` | `6,238 / 7,300` | **`0.96077`** *(vs `INT8`!)* | Near-lossless `INT8` match! |
| `w6a8_2048_sol_hb_0.50` | `2048²` | `1,490.9 ms` | `1.25×` | `6,264 / 7,300` | `0.81260` | — |
| `w6a8_2048_sol_hb_0.25` | `2048²` | `1,540.2 ms` | `1.21×` | `6,264 / 7,300` | `0.84050` | — |
| `w6a8_2048_sol_hb_0.05` | `2048²` | `1,583.7 ms` | `1.17×` | `6,264 / 7,300` | `0.85888` | — |
| `w6a8_3072_dense` | `3072²` | `6,323.3 ms` | `1.00×` | `7,952 / 9,762` | `1.00000` | *(ref; VAE `5.17s`, `538 / 912 MiB`)* |
| `w6a8_3072_sol_hb_0.85` | `3072²` | **`4,274.4 ms`** | **`1.48×`** | `8,008 / 9,762` | `0.83666` | *(up from `0.8263` all-block sparse)* |
| **`w6a8_3072_sol_hb_0.50`** | `3072²` | **`4,581.1 ms`** | **`1.38×`** | `8,008 / 9,762` | **`0.86614`** | `full_PSNR=22.91 dB` · `1K=23.70 dB` · `SSIM=0.8383` · `cos=0.99678` |
| **`w6a8_3072_sol_hb_0.25`** | `3072²` | **`4,863.3 ms`** | **`1.30×`** | `8,008 / 9,902` | **`0.88015`** | **`full_PSNR=23.37 dB` · `1K=24.15 dB` · `SSIM=0.8557` · `cos=0.99711`** |

---

## 7. `FLUX.2 Klein 9B` (`8.792 GiB`) Anatomy & Mixed-Precision `W6A8` / `W4A8` (`1024²`, `4st`)

- **Anatomy:** `flux-2-klein-9b-kv-int8_convrot-civitai.safetensors` (`425` tensors: `112` `I8` per-row `F32 weight_scale` + `convrot_groupsize=256`, `8 double_blocks + 24 single_blocks`, `H=4096`, `0` embedded attention configs). Kept `12` boundary `I8` layers (`double_blocks.0`, `single_blocks.{0,23}`) + `9` `BF16` layers untouched; converted `100` interior `I8` layers.
- **Stage-1 TE Note (`qwen_3_8b_fp8mixed.safetensors`):** `8,600 MiB` alloc / `9,118 MiB` `smi` (`2.06s` encode) — **on `RTX 3060 8GB sm_86`, offload or quantize TE to `INT8/W4A8` first** (no native FP8 Tensor Cores on `sm_86`).

| `FLUX.2 Klein 9B` Arm (`1024²`, `4st`) | Disk Size | Weight `rel_frob_err` | `steady ms/st` | `DiT alloc` / `smi` | Fidelity vs `INT8` |
|---|---:|---:|---:|---:|---|
| `INT8 ConvRot` *(orig read-only)* | `8.792 GiB` | — | `800.2 ms` | `9,585 / 10,222 MiB` | `1.00000` *(ref)* |
| **`W6A8` mixed (`12GB cap` `0.68`)** | **`7.420 GiB` (`-1.37G`)** | **`0.02124`** | `831.2 ms` (`+3.9%`) | **`8,248 / 8,848 MiB`** | **`lat_cos=0.91004` · `SSIM=0.7893` · `img_cos=0.9897`** |
| **`W4A8` mixed (`8GB cap` `0.45`!)** | **`5.592 GiB` (`-3.20G`)** | `0.07317` | `827.5 ms` (`+3.4%`) | **`6,382 / 7,116 MiB` (`0` swap!)** | `lat_cos=0.80298` · `SSIM=0.6525` · `img_cos=0.9799` |

---

## 8. Windows Build Readiness Audit (`scripts/build_windows.ps1`)
- `FDIT_API` exports all `23` C ABI symbols via `__declspec(dllexport)` / `__declspec(dllimport)` under `#ifdef _WIN32`.
- Zero unguarded POSIX headers (`<fcntl.h>`, `<sys/mman.h>`, `<unistd.h>` strictly inside `#else` of `#ifdef _WIN32` matching Win32 `CreateFileW` + `CreateFileMappingW` + `MapViewOfFile`).
- Zero GNU-only extensions; `CMAKE_RUNTIME_OUTPUT_DIRECTORY = ${CMAKE_BINARY_DIR}/bin` co-locates `ferrite_dit.dll` next to `ferrite_dit_cli.exe` & `test_fwht256.exe`; `_CRT_SECURE_NO_WARNINGS` guarded for MSVC.
- Also shipped: `cuda/include/fdit_pinned_ring.hpp`, `src/fdit_cuda_ext.py`, `src/quantize_qwen3_te_w4a8.py`, `comfy_node/`, `scripts/run_3stage_zeroswap.py`, `benchmarks/dump_flux3_step_oracle.py`.

---

## 9. Phase C — Pure C++/CUDA `SageAttention INT8`, Fused `IMMA INT8 GEMM`, `W6A8`/`W4A8` Standalone, & Full `RTX 3060 8GB` `FLUX.2 Klein 9B` E2E (`#280` + `#283`)

**Build:** Dual-arch **`8` cubins (`4× sm_86 + 4× sm_120`)**, **`0` compiler warnings**, `libferrite_dit.so` `1.1 MiB`, `ferrite_dit_cli` `31 KiB`, `test_fwht256` `39 KiB`. Zero external deps (no CUTLASS, no PyTorch, no Python).

### 9.1 `#282` Cold-Eyes Fixes & Negative Safety Regressions (`PASS`)
- **`P1-1`:** 3 distinct `d_temb[3]` device buffers + `cudaHostAllocPortable` `h_temb_pinned[3]` with `cudaMemcpyAsync` (eliminates NonBlocking stream race).
- **`P1-2`:** Safetensors JSON `skip_value(depth <= 64)`, wrap-free `info.end > file_size - data_base_off`, `d <= INT32_MAX`, `uint64_t` expected-byte checks, strict per-block/mod shape validation (`H % 256 == 0`, `mlp_h % 256 == 0`, `H <= 65536`).
- **`P2-1..4`:** `ws_bytes` added to `GemmKey`; `int64_t` grid bounds in `silu`/`add`/`gated_residual_add`; `x_bf16 == out_bf16` & `isfinite(eps)` guard in `fdit_adaln_bf16`; `try/catch (...)` + `new (std::nothrow)` in `extern "C"` entry points (`fdit_flux3_create`, `fdit_flux3_forward`).
- **Verified negative tests:** `fdit_adaln_bf16` alias (`x == out`) & `eps=+Inf` rejected; `depth=100` nested `__metadata__` (`rc=-3`); `data_offsets` `1<<63 + 16` wrap (`rc=-3`); `sol_tau=NaN` rejected.

### 9.2 Native Phase C CUDA Microbenchmarks (`RTX 5060 Ti 16GB`, `sm_120`)
- **`fdit_unpack_w4a8_to_i8` / `fdit_unpack_w6a8_to_i8` (`cuda/src/fdit_sage_attn.cu`, bit-exact vs `comfy_kitchen` eager):**
  - `W4A8` (`3072×3072`): **`max_qdiff = 0`, `0 / 9,437,184` mismatch, `0.020 ms`** · (`18432×3072`): **`0 / 56,623,104`, `0.235 ms`**.
  - `W6A8` (`3072×9216`): **`max_qdiff = 0`, `0 / 28,311,552` mismatch, `0.133 ms`** · (`18432×3072`): **`0 / 56,623,104`, `0.268 ms`**.
- **Fused-Epilogue IMMA INT8 GEMM (`cuda/src/fdit_int8_gemm.cu`, `BM=BN=128, BK=64`, 3-stage `cp.async.cg`, XOR-swizzled `48 KiB` SMEM, `ldmatrix.x4`, L2 `group_m=8`, `STACK:0 LOCAL:0` on `sm_86` & `sm_120`, ZERO `INT32` global buffer!):**
  - `×33` active `FLUX.3` blocks @ `M=4176`: **`255.9 ms` (`cublasLt` + `dequant`) -> `210.3 ms` (`160–167 TOPS`, `-45.6 ms` + saves `288–558 MiB` `d_i32_acc` VRAM!)** *(vs `comfy_kitchen` `cutlass_int8_dequant` `182.2 ms`)*.
- **RoPE LUT (`fdit_flux3_ops.cu`):** Host-precomputed `16`-float `omega` LUT (removes `422M` GeForce FP64 `exp()` calls/step!) + `uint4` (`vec8`) `gated_residual_add_bf16`. Combined w/ fused GEMM, `BF16-FA2` standalone dropped **`533.5 -> 452.02 ms/st` (`-81.5 ms`)**.
- **Native `INT8` `SageAttention` FA2 (`cuda/src/fdit_sage_attn.cu`, `Br=128, Bc=64, 8 warps`, `K`-mean smoothing, 2-stage `cp.async.cg`, `ldmatrix.x4` / `x4.trans`, `ex2.approx.ftz`, direct FP16 `o_reg` w/ invariant `m`-shift overflow guard + optional `Sol-Attn` pooled block-skip):**

| Seq `N` (`H=24, D=128`) | `cos` vs PyTorch SDPA *(w/ `2.5` K-bias!)* | Old `fdit` BF16 FA2 | **`fdit` Sage INT8 (dense)** | **`fdit` Sol `tau=0.00`** | **`fdit` Sol `tau=0.50`** | `ck.int8_attention` *(ref)* |
|---:|---:|---:|---:|---:|---:|---:|
| `31 / 64 / 77 / 130` | **`0.999986–0.999987`** | `0.02–0.03 ms` | **`0.01–0.03 ms`** | — | — | `0.05–0.11 ms` |
| `4,096` | **`0.999983`** | — | **`2.64 ms`** | `1.93 ms` | **`1.66 ms`** | `1.66 ms` |
| `4,176` (`1024²`) | **`0.999983`** | `6.05 ms` | **`2.74 ms` (`2.21×`!)** | `2.04 ms` | **`1.74 ms`** | `1.76 ms` |
| `16,640` (`2048²`) | **`0.999975`** | `92.22 ms` | **`37.47 ms` (`2.46×`!)** | **`25.05 ms`** | **`20.26 ms` (`1.25×` < `ck`!)** | `25.37 ms` |

### 9.3 Standalone Zero-Python `ferrite_dit_cli` Matrix (`INT8`, `W6A8`, `W4A8`)

| Res (`lat`, `N`) | Format | Layers (`I8/W6/W4/BF16`) | Attn Mode | `steady ms/st` | vs `a3ad496` `BF16-FA2` | 1-step `cos` vs PyTorch SDPA | VRAM `used` (`delta`) |
|---|---|---|---:|---:|---:|---:|---|
| `1024²` (`64×64, 4176`) | `INT8` (`4,844M`) | `152/0/0/10` | `bf16` | `452.02 ms` | `1.18×` (`-81.5 ms`) | `0.986735` | `5,557.6 MiB` (`5,420`) |
| **`1024²`** | **`INT8`** | `152/0/0/10` | **`sage` dense** | **`350.33 ms`** | **`1.52×` (`-183.2 ms`!)** | **`0.9856–0.9882`** *(`0.9724` vs `ck`)* | **`5,557.6 MiB`** *(**-916M** vs ComfyUI!)* |
| `1024²` | `INT8` | `152/0/0/10` | `sol -1.00 / -0.50` | `348.54 /` **`340.48 ms`** | `1.53× / 1.57×` | `0.9849 /` **`0.9677`** | `5,557.6 MiB` |
| `1024²` | `INT8` | `152/0/0/10` | `sol 0.00 / +0.50` | **`328.66 / 323.19 ms`** | `1.62× / 1.65×` | `0.8832 / 0.7581` | `5,557.6 MiB` |
| **`1024²`** | **`W6A8`** (`4,076M`) | `12/140/0/10` | **`sage` dense** | **`365.09 ms`** | `1.46×` | **`0.977903`** | **`5,125.6 MiB`** (`4,864`) |
| **`1024²`** | **`W4A8`** (`3,052M`) | `12/0/140/10` | **`sage` dense** | **`364.01 ms`** *(`476 ms` load!)* | `1.47×` | **`0.933726`** | **`3,881.6 MiB`** (`3,744`, **3.79 GiB!**) |
| **`1536²`** (`96×96, 9296`) | **`INT8`** | `152/0/0/10` | **`sage` dense** | **`974.87 ms`** *(sub-1s!)* | **`1.76×`** *(was `1,713 ms`)* | — | **`6,171.6 MiB`** (`6,034`) |
| **`2048²`** (`128×128, 16464`) | **`INT8`** | `152/0/0/10` | **`sage` dense** | **`2,228.98 ms`** *(< old `ck` cb!)* | **`1.94×`** *(was `4,329 ms`)* | — | **`6,755.2 MiB`** (`6,618`, **-1,309M** vs Comfy!) |
| `2048²` | `INT8` | `152/0/0/10` | `sol -0.50 / 0.00 / 0.50` | **`2,053 / 1,936 / 1,815 ms`** | **`2.11× / 2.24× / 2.39×`** | — | `6,849.6 MiB` |
| **`2048²`** | **`W6A8`** | `12/140/0/10` | **`sage` dense** | **`2,274.56 ms`** | `1.90×` | — | **`6,287.6 MiB`** (**6.14 GiB**, fits 8GB!) |
| **`2048²`** | **`W4A8`** | `12/0/140/10` | **`sage` dense** | **`2,255.97 ms`** | `1.92×` | — | **`5,171.6 MiB`** (`5,034`, **5.05 GiB!**) |
| **`2048²`** | **`W4A8`** | `12/0/140/10` | **`sol 0.00` hb** | **`1,950.20 ms`** | **`2.22×`** | — | **`5,047.6 MiB`** (`4,910`, **4.93 GiB!**) |

### 9.4 `qwen_3_8b` TE `W4A8` Compression & Full 3-Stage `RTX 3060 8GB` `FLUX.2 Klein 9B` E2E (`src/quantize_qwen3_te_w4a8.py`)
- Source `qwen_3_8b_fp8mixed.safetensors` (`8.070 GiB`, `141 FP8 + 85 NVFP4 + 26 BF16` linears + `BF16 embed_tokens [151936, 4096]`) → **`qwen_3_8b_w4a8_int8.safetensors` (`4.225 GiB`, `-3.845 GiB = 1.91×`, `6.56s`, `mean_rel_frob_err = 0.07314`)**: all `252` linears converted to `asym_w4a8_int8` (`g16`, Lloyd-Max) + `embed_tokens` to `int8_tensorwise convrot=256`.
- **Full 3-stage `FLUX.2 Klein 9B` `1024²` E2E under `--mem-frac 0.45` (`7.13 GiB` cap, `0` OOM, `0` swap!):**
  - **Stage-1 TE (`W4A8`):** **`5,620 MiB` `smi`** (down from `9,118 MiB` = **`-3,498 MiB`!**), `7.69s`, **`pos cos = 0.996047`**, **`neg cos = 0.997330`**.
  - **Stage-2 DiT (`W4A8`):** **`6,992 MiB` `smi`**, `824.9 ms/st` (`8.65s`).
  - **Stage-3 Hann Tiled VAE (`BF16`):** **`802 MiB` `smi`**, `3.45s`.
  - Preview: `/home/kari/.cache/ferrite-dit/previews/flux2_1024_full8g_w4a8_te.png`.

### 9.5 Opt-In `comfy_node/` 6× Consecutive Zero-Leak Verification
- Added `FditFlux3Runner` (RAII `fdit_flux3_destroy`) + `sage_attn_qkv_bf16` in `src/fdit_cuda_ext.py` and `FerriteDiTFlux3SampleStandalone` in `comfy_node/nodes.py`.
- Executed **6 consecutive `1024²` generations** (`INT8+VAE` → `W6A8+VAE` → `W4A8+VAE` → `3× INT8 4-step` @ **`2.22s / 2.22s / 2.23s`** including cold load + 4 steps + teardown):
  - Post-run PyTorch `memory_allocated` = **`0 B`**, `memory_reserved` = **`0 B`** across all `6/6` runs.
  - Post-run `cudaMemGetInfo` used = **`173.6 MiB`** exact (`0.0 MiB` drift across all `6/6` runs!), `nvidia-smi` = **`174 MiB`** exact, and **`2 / 16,311 MiB`** after process exit.
  - Preview: `/home/kari/.cache/ferrite-dit/previews/flux3_1024_comfynode_cpp_sage.png`.

---

## 10. Phase D — Standalone C++/CUDA `FLUX.2 Klein 9B`, `3072²` (`9.44 MP`) `FLUX.3` CLI, `#322` Fixes & Production Docs (`#318` + `#322`)

**Build:** Dual-arch **`8` cubins (`4× sm_86 + 4× sm_120`)**, **`0` warnings**, `libferrite_dit.so` `1.2 MiB` (`24` `FDIT_API` exports incl. `fdit_concat_swiglu_convrot_quant_i8_bf16`), `ferrite_dit_cli` `31 KiB`.

### 10.1 `#322` Cold-Eyes Fixes Closed (`1/1 P1 + 5/5 P2`)
- **`P1` (`cudaStreamNonBlocking`):** Added `cudaStreamSynchronize(nullptr)` at end of `fdit_flux3_create()` (guards `<= 64 KB` default-stream H2D copies); changed `d_pos_joint`/`d_pos_txt` uploads to `cudaMemcpyAsync(..., stream) + cudaStreamSynchronize(stream)`. Verified live on `torch.cuda.Stream()` (`cudaStreamNonBlocking`) for both `FLUX.3` (`348.13 ms/st`, `cos0=0.986821 / cos1=0.987523`) and `FLUX.2` (`584.53 ms/st`, `cos0=0.988644 / cos1=0.988892`).
- **`P2-1`:** Compacted `sage_attn_int8_kernel<false>` dense loop (`sm_120` `STACK: 72 -> 64 B`, `<true>` `STACK: 0`, accurate comment noting `REG:128` 2 CTAs/SM outperforms `REG:183` 1 CTA/SM `STACK:0` by `+14%` dense / `+32%` Sol!).
- **`P2-2`:** Added `qkv_bf16 == out_bf16` guard in `fdit_sage_attn_qkv_bf16` and `attn == q_out || mlp_gu == q_out` in `fdit_concat_swiglu_convrot_quant_i8_bf16` (both verified rejecting alias!).
- **`P2-3`:** Moved `ensure_dense_optin_smem()` before `cudaMemsetAsync` (0 partial launch); gated `k_summary`/`v_summary` writes strictly on `do_sol = (enable_sol && n_kt > 6)`.
- **`P2-4`:** Added RAII `SyncOnEarlyExit` guard in `fdit_flux3_forward()` draining `stream` on any early error after `embed_time()` (prevents freeing in-flight `h_temb_pinned`).
- **`P2-5`:** Added `"memory"` clobber to all `cp.async.cg` PTX asm statements (`fdit_int8_gemm.cu`, `fdit_sage_attn.cu`); widened `(M + kGM - 1) / kGM` and `grp << {2,3,4}` to `int64_t`.

### 10.2 Standalone Zero-Python `FLUX.2 Klein 9B` (`8 double + 24 single`, `H=4096, 32 heads, theta=2000, [txt, img]`)
- New triple-fused `fdit_concat_swiglu_convrot_quant_i8_bf16` (`REG: 44/48, STACK: 0, LOCAL: 0` on `sm_86`/`sm_120`): **`max_qdiff = 0, max_sc_diff = 0.00e+00`** vs F32 `FWHT-256` (`M=32, H=4096, mlp=12288`); eliminates `[M, 16384]` BF16 concat buffer!
- Zero-copy row-slicing of `single_blocks.i.linear1 [36864, 4096]` -> `qkv [12288, 4096]` + `mlp [24576, 4096]` cuts `d_w_unpack` `144 -> 96 MiB` (`-48 MiB`).
- **Apples-to-apples PyTorch ComfyUI `INT8` oracle (`1024²`, `txt_len=128`, `t=0.75` exact in BF16):** ComfyUI steady = **`716.3 ms/st`**, `alloc = 9,511.9 MiB` (`smi ~10,222 MiB`).

| Res (`lat`, `txt_len`) | Format | Layers (`I8/W6/W4/BF16`) | Attn Mode | Standalone C++ `ms/st` | vs ComfyUI | 1-step `cos` vs ComfyUI `INT8` | VRAM `used` (`delta`) |
|---|---|---|---:|---:|---:|---:|---|
| **`1024²` (`64×64, 128`)** | **`INT8`** (`9,003M`) | `112/0/0/9` | **`sage` dense** | **`557.34 ms`** | **`1.29×` faster!** *(`-159 ms`)* | **`0.998937`** *(`max=0.164`)* | **`9,759.6 MiB`** (`9,622`, `-462M`) |
| `1024²` (`64×64, 128`) | `INT8` | `112/0/0/9` | `bf16` | `682.65 ms` | `1.05×` faster | `0.998716` *(`max=0.215`)* | `9,759.6 MiB` |
| **`1024²` (`64×64, 128`)** | **`W6A8`** (`7,599M`) | `12/100/0/9` | **`sage` dense** | **`589.59 ms`** | **`1.41×` faster** *(vs `831 ms`)* | **`0.997894`** *(`max=0.250`)* | **`8,501.6 MiB`** (`8,364`, fits 12GB!) |
| **`1024²` (`64×64, 128`)** | **`W4A8`** (`5,727M`) | `12/0/100/9` | **`sage` dense** | **`585.68 ms`** | **`1.41×` faster** | **`0.988262`** | **`6,629.6 MiB`** (`6,492`, **6.47 GiB!**) |
| **`1024²` (`64×64, 512`)** | **`W4A8`** | `12/0/100/9` | **`sage` dense** | **`632.11 ms`** | **`1.31×` faster** *(vs `828 ms`)* | — | **`6,685.6 MiB`** (`6,548`, **-430M** vs Comfy!) |
| **`2048²` (`128×128, 128`)** | **`W4A8`** | `12/0/100/9` | `sage` / `sol 0.00` | `3,295.25` / **`2,845.62 ms`** | — | — | **`8,229.6 MiB`** (`8,092`, fits 12GB!) |

- **Sol-Attn text guard updated:** `kt < 2 || kt >= n_kt - 2` protects both `FLUX.2` leading `[txt, img]` and `FLUX.3` trailing `[img, txt]` tokens.

### 10.3 Standalone `3072×3072` (`9.44 MP`, `192×192`, `N=36,944`) `FLUX.3` CLI

| Format | Attn Mode | Standalone C++ `ms/st` | Standalone VRAM `used` (`delta`) | vs ComfyUI Python VRAM (`smi`) |
|---|---|---:|---:|---:|
| **`W4A8`** (`3,052M`, `484 ms` load!) | `sage` dense | `8,164.85 ms` | **`6,995.6 MiB`** (`6,858`, **6.83 GiB — fits 8GB!**) | **`-2,090 MiB` vs `9,086 MiB`!** |
| **`W4A8`** | `sol 0.00` hybrid-bnd | `6,664.05 ms` | **`7,119.6 MiB`** (`6,982`, **6.95 GiB!**) | **`-1,966 MiB`!** |
| **`W4A8`** | `sol 0.50` hybrid-bnd | **`6,104.61 ms`** | **`7,115.6 MiB`** (`6,978`, **6.95 GiB!**) | **`-1,970 MiB`!** |
| **`W6A8`** (`4,076M`) | `sage` dense | `8,252.03 ms` | **`8,115.6 MiB`** (`7,978`, **7.93 GiB!**) | **`-1,646 MiB` vs `9,762 MiB`!** |
| **`W6A8`** | `sol 0.00` hybrid-bnd | **`6,708.68 ms`** | **`8,115.6 MiB`** (`7,978`, **7.93 GiB!**) | **`-1,646 MiB`!** |

*(3-stage `FLUX.3 3072² W4A8` stays `< 7.0 GiB` DiT + `912 MiB` Hann Tiled VAE — zero tiling artifact, zero swap on 8 GB GPUs!)*

---

## 11. Phase E — Beyond-Roofline Optimization, `4096²` (`16.78 MP`) Zero-Swap & Full Edge-Case/Fuzz Stress Suite (`#331` + `#335` + `#337`)

**Build:** Dual-arch **`8` cubins (`4× sm_86 + 4× sm_120`)**, **`0` warnings**, **`0` GNU builtins**, **`0` unguarded POSIX**, `libferrite_dit.so` `1.7 MiB` (`26` `FDIT_API` exports incl. `fdit_w4a8_gemm_bf16` & `fdit_w6a8_gemm_bf16`), `ferrite_dit_cli` `31 KiB`.

### 11.1 `#335` Cold-Eyes P2 Nits Closed (`2/2`)
- **`P2-1` (`sage_attn` `sm_86` resource accounting):** Verified via `cuobjdump --dump-resource-usage`:
  - `sm_86`: `sage_attn_int8_kernel<true>` (Sol) = `REG:128, STACK:8, LOCAL:0`; `<false>` (dense) = `REG:128, STACK:40, LOCAL:0`.
  - `sm_120`: `<true>` = `REG:128, STACK:0, LOCAL:0`; `<false>` = `REG:128, STACK:64, LOCAL:0`.
  - Deliberate `__launch_bounds__(256, 2)` (`2` CTAs/SM) trade-off verified **`+14%` faster dense / `+32%` faster Sol** vs `__launch_bounds__(256, 1)` (`REG:183, STACK:0`).
- **`P2-2` (`slice_i8_rows` dispatch):** Replaced `if/else if` with explicit `switch (base.kind)` handling `kInt8` / `kW4A8` / `kW6A8` in `cuda/src/fdit_flux3_engine.cpp`.

### 11.2 Tuned `fdit_int8_gemm.cu` + Fused In-Register `W4A8`/`W6A8` IMMA GEMMs (`sm_86 + sm_120`)
- **`int8_gemm_bf16_fused_kernel` upgrades:** Added `.L2::128B` cache hint on `cp.async.cg`, explicit 2-deep **`b0..b3` register-pipelined `ldmatrix.x4`** B-fragment prefetch (zero `bf_cur=bf_nxt` `MOV`s), and XOR-swizzled SMEM-staged coalesced `uint4` (`16-B / 8-BF16`) epilogue aliasing dead `s_a+s_b` (`0` extra SMEM, `kAlign16Out=false` 4-B fallback).
  - **`cuobjdump`:** `sm_86` ALL `8/8` kernels `REG <= 128, STACK: 0, LOCAL: 0`. `sm_120` ALL `4/4` `wxa8` + BOTH hot `int8_gemm<*, true>` `REG: 128, STACK: 0, LOCAL: 0` (rare unaligned `<*, false>` fallback: `REG: 128, STACK: 16, LOCAL: 0`).
  - **Tile sweep A/B (`sm_120`, `M=4176`, 4-lin × 33, constant `memset(1)` input):** `128×128×64 3-stage (2 CTAs/SM)` **`192.9 ms`** vs `256×128×64 2/3/4-stage (1 CTA/SM)` `227.1 / 232.8 / 225.7 ms` vs `128×128×128 2-stage (1 CTA/SM)` `231.8 ms` -> kept `128×128×64` `2 CTAs/SM` (`-32.8 ms` faster!).
  - **Honest random-input `torch.randint(-127, 128)` microbench (`M=4176`, 4-lin × 33):** **`210.3 ms` (`c56532b`) → `204.0 ms` (`bf_cur`) → `202.7 ms` (`b0..b3`, `164.0–175.6 TOPS = 86.5–92.6%` dense INT8 peak!)**.
- **Fused in-register `fdit_w4a8_gemm_bf16` & `fdit_w6a8_gemm_bf16` (`max_d == 0.0` BIT-EXACT!):**
  - 2-stage `32 KiB` SMEM (`MaxShared` carveout -> `2 CTAs/SM`), aligned `uint2`/`uint32_t` `__ldg` loads overlapped with `32` `IMMA` ops, FP8 E4M3 `0x7F/0xFF` NaN-safe (`-> 0`).
  - Verified bit-exact (`max_d = 0.0`) vs `unpack + fdit_int8_gemm_bf16` across odd `M = 17, 77, 257, 513, 4176`, `nores / res / inplace` alias, and FP8 NaN scales.
  - **Measured silicon crossover (`18432×3072`, `sm_120` — `IMMA : FP32 = 8 : 1`!):**

| `M` | `w4_unp` (`ms`) | **`w4_fused` (`ms`)** | `W4` Speedup | `w6_unp` (`ms`) | **`w6_fused` (`ms`)** | `W6` Speedup | Engine Default Dispatch |
|---:|---:|---:|---:|---:|---:|---:|---|
| **`64`** | `0.351` | **`0.179`** | **`1.96×`** | `0.383` | **`0.339`** | **`1.13×`** | **Fused** (`W4` & `W6`) |
| **`77`** *(FLUX.3 txt)* | `0.360` | **`0.174`** | **`2.06×`** | `0.393` | **`0.341`** | **`1.15×`** | **Fused** (`W4` & `W6`) |
| **`128`** *(FLUX.2 txt)* | `0.387` | **`0.197`** | **`1.96×`** | `0.419` | **`0.347`** | **`1.21×`** | **Fused** (`W4` & `W6`) |
| **`256`** | `0.399` | **`0.346`** | **`1.15×`** | **`0.432`** | `0.449` | `0.96×` | **Fused `W4`** / `unp W6` |
| **`4176`** *(1024² img)* | **`3.122`** | `6.469` *(pre-`__ldg`)* | `unp` wins | **`3.203`** | `7.319` | `unp` wins | **`1× unpack + IMMA`** *(or fused if `FDIT_LOW_VRAM=1`!)* |

  - **Smart Hybrid Engine Dispatch + `FDIT_LOW_VRAM=1` Zero-Buffer Mode:**
    - Default uses fused in-register `wxa8` for small `M` (`W4 <= 256`, `W6 <= 128` -> `FLUX.3` `txt_early` drops **`18.68 -> 4.54 ms` (`4.1×` faster!)**) and `1× unpack + 3-stage IMMA` for large `M`.
    - Setting **`FDIT_LOW_VRAM=1`** (or automatic OOM fallback on `cudaMalloc(&d_w_unpack)`) eliminates `d_w_unpack` completely (**`-54.0 MiB` `FLUX.3` / `-96.0 MiB` `FLUX.2 9B`**).

- **Updated Standalone Zero-Python CLI Speeds (`1024²`, `sage` dense, vs `c56532b`):**

| Model & Format | `c56532b` `ms/st` | **Phase E `ms/st`** | Gain | vs ComfyUI | 1-step `cos` | VRAM `used` (`scratch`) |
|---|---:|---:|---:|---:|---:|---|
| **`FLUX.3` `INT8`** | `349.50` | **`337.53 ms`** | **`-12.0 ms`** | — | `0.986949` | `5,557.6 MiB` (`444.9M`) |
| **`FLUX.3` `W6A8`** | `365.09` | **`352.29 ms`** | **`-12.8 ms`** | — | `0.977133` | `5,001.6 MiB` (`498.9M`, `txt=5.60ms`) |
| **`FLUX.3` `W4A8`** | `364.01` | **`350.59 ms`** | **`-13.4 ms`** | — | `0.933659` | **`3,881.6 MiB`** (`498.9M`, `txt=4.54ms`) |
| `FLUX.3` `W4A8` (`FDIT_LOW_VRAM=1`) | — | `503.84 ms` | **`-54.0 MiB` VRAM** | — | `0.933990` | **`3,827.6 MiB`** (`444.9M` = **3.74 GiB!**) |
| **`FLUX.2 9B` `INT8`** (`txt=128`) | `557.34` | **`538.26 ms`** | **`-19.1 ms`** | **`1.33×` faster** *(vs `716.3`)* | **`0.998912`** | `9,759.6 MiB` (`605.2M`) |
| **`FLUX.2 9B` `W6A8`** (`txt=128`) | `589.59` | **`571.31 ms`** | **`-18.3 ms`** | **`1.45×` faster** *(vs `831`)* | **`0.997475`** | `8,501.6 MiB` (`701.2M`) |
| **`FLUX.2 9B` `W4A8`** (`txt=128`) | `585.68` | **`564.87 ms`** | **`-20.8 ms`** | **`1.47×` faster** | **`0.989157`** | **`6,629.6 MiB`** (`701.2M` = **6.47 GiB!**) |
| `FLUX.2 9B` `W4A8` (`FDIT_LOW_VRAM=1`) | — | `801.51 ms` | **`-96.0 MiB` VRAM** | — | `0.989269` | **`6,533.6 MiB`** (`605.2M` = **6.38 GiB!**) |

### 11.3 Step-Progressive `Sol-Attn` Schedule (`+7.95 dB` PSNR / `+0.1606` SSIM!!)
Forcing **Step `0` (`t = 1.0`, pure noise) dense** preserves global layout before enabling sparse pooled block-skip on Steps `1..3` (standalone `libferrite_dit.so`, `FLUX.3 1024²`, 4 steps; wired into `comfy_node/nodes.py` as `progressive_sol_hq` & `progressive_sol_ramp`!):

| Schedule (`[step0, step1, step2, step3]`) | 4-Step Total `ms` | `lat_cos` vs Dense | **PSNR (`dB`)** | **SSIM** | `img_cos` |
|---|---:|---:|---:|---:|---:|
| `ALL_DENSE` `[D, D, D, D]` | `1,461.3 ms` | `1.00000` | `∞` | `1.0000` | `1.00000` |
| `ALL_SOL_0.00` `[S0, S0, S0, S0]` *(static)* | `1,304.8 ms` | `0.88770` | `24.25 dB` | `0.8011` | — |
| `ALL_SOL_-0.50` `[S-0.5 × 4]` *(static)* | `1,358.4 ms` | `0.97294` | `30.00 dB` | `0.9319` | — |
| **`PROG_RAMP` `[D, S-0.5, S0.0, S+0.5]`** | **`1,337.4 ms`** | **`0.98741`** | **`32.20 dB (+7.95 dB!)`** | **`0.9617 (+0.1606!)`** | **`0.99958`** |
| **`PROG_D1_S0.00` `[D, S0, S0, S0]`** | `1,383.9 ms` | **`0.98606`** | **`32.18 dB (+7.93 dB!)`** | **`0.9564 (+0.1553!)`** | **`0.99960`** |
| **`PROG_D2_S0.00` `[D, D, S0, S0]`** | `1,355.2 ms` | **`0.98961`** | **`33.44 dB`** | **`0.9664`** | **`0.99968`** |
| **`PROG_D1_S-0.50` `[D, S-0.5, S-0.5, S-0.5]`** | `1,407.2 ms` | **`0.99012`** | **`34.15 dB`** | **`0.9697`** | **`0.99972`** |

### 11.4 Native `sm_120` `NVFP4 (W4A4)` & `SVDQuant` R&D (`CUDA 13.2` `E2M1 + UE4M3 g16`)
- **`FLUX.3` `single_blocks.10` real weights + `8×` outlier activations (`M=4176`, ×33 blocks):**
  - `BF16`: `675.7 ms` | `fdit_i8`: `211.5 ms` (`cos=0.99995`) | `ck_cutlass_i8`: `182.8 ms`
  - **`NVFP4` raw (`ck.scaled_mm_nvfp4` / `cuBLASLt VEC16_UE4M3`):** **`105.2 ms` raw MM (`302–347 TOPS`, `2.01×` < `fdit_i8`, `1.74×` < CUTLASS `INT8`, `6.42×` < `BF16`!)** · `121.7 ms` E2E · **`cos = 0.99114–0.99125`**.
  - **Negative findings (honest!):** `convrot_w4a4_linear` (`INT4 g64`) = **`258.9 ms` (SLOWER than `INT8`!)** & lower `cos = 0.9864–0.9882`. Rotating `NVFP4` with `FWHT-256` **hurt** both quality & speed (`g16` `UE4M3` scales already isolate per-channel outliers natively — `FWHT-256` smears 1 outlier across `16` micro-blocks!).
- **`FLUX.3 1024²` REAL 4-step E2E `NVFP4` & weight-only `SVDQuant` sweep** (`/home/kari/.cache/ferrite-dit/previews/flux3_1024_nvfp4_*.png`):

| Config | Python `ms/st` | Peak `alloc` | `lat_cos` vs `INT8` | PSNR (`dB`) | SSIM | `img_cos` |
|---|---:|---:|---:|---:|---:|---:|
| `INT8 REF` | `314.0 ms` | `6,017.3 MiB` | `1.00000` | `∞` | `1.0000` | `1.00000` |
| `NVFP4_all172_raw` (`172 FP4 / 0 I8`) | **`283.4 ms`** | **`3,920.5 MiB`** | `0.85630` | `22.55` | `0.7743` | `0.99614` |
| **`NVFP4_140_raw` (`160 FP4 / 12 I8`)** | **`286.4 ms`** | **`4,079.3 MiB`** | **`0.86650`** *(> `W4A8` `0.8615`!)* | `22.81` | `0.7897` | `0.99628` |
| **`NVFP4_96_mid_raw` (`96 FP4 / 76 I8`)** | **`290.9 ms`** | `4,915.7 MiB` | **`0.89529`** *(matches `W6A8` `0.8957`!)* | **`24.01`** | **`0.8110`** | **`0.99720`** |
| `NVFP4_140_rot` (`FWHT-256`, rejected) | `405.0 ms` | `4,079.3 MiB` | `0.86549` | `22.65` | `0.7778` | — |
| `NVFP4_140_svd32` *(weight-only rSVD, unfused)* | `386.6 ms` | `4,427.4 MiB` | `0.87064` | `23.28` *(`+0.47 dB`)* | `0.7731` | `0.99666` |
| `NVFP4_140_svd64` *(weight-only rSVD, unfused)* | `386.1 ms` | `4,598.1 MiB` | `0.86239` | `22.77` | `0.7742` | — |

  *(Insight: weight-only rSVD adds only `+0.47 dB` because dynamic activation `E2M1` quantization dominates — Phase F `NVFP4` needs SmoothQuant activation migration + fused epilogue via CUDA 13.2 `cuBLASLt` `CUDA_R_4F_E2M1 = 33` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 1`.)*
- **`FLUX.2 Klein 9B` (`H=4096, M=4224`, all `80` image GEMMs = `8×4 double + 24×2 single`, `8×` outlier activations):**
  - `BF16`: `1,178.6 ms` | **`fdit_int8_gemm_bf16`: `363.3 ms` (`3.24×` < BF16)** | **`NVFP4` raw MM: `216.5 ms` (`300–341 TOPS` on `K=4096/12288`, `200 TOPS` on `sgl_lin2 K=16384`; `1.68×` < `fdit_i8`, `5.44×` < `BF16`!)** · E2E w/ `quantize_nvfp4`: **`242.0 ms`** (`-121.3 ms/st` savings, `cos = 0.99119`).

### 11.5 `4096×4096` (`16.78 MP`!! `256×256` latent, `N = 65,616`) Zero-Swap Ceiling
- **Stage-2 Standalone C++ `FLUX.3` DiT (`sol tau=0.00, keep_boundary=1`):**
  - **`W4A8`:** load `2,750.6 ms` | `step0 18,022.78 ms` | **`steady 17,922.04 ms/st`** (`scratch=6,303.2 MiB`) | **`VRAM = 9,715.6 MiB` (`9.49 GiB` — fits `RTX 3060 12GB`!!)**
  - **`W6A8`:** load `3,599.8 ms` | **`step0 18,021.87 ms`** | **`VRAM = 10,835.6 MiB` (`10.58 GiB` — fits `RTX 3060 12GB`!!)**
- **Stage-3 `Hann Tiled BF16 VAE` Decode (`5×5 = 25` tiles, `tile=64, overlap=12`, FP32 global GroupNorm sync):**
  - **`vae_decode_s = 9.217 s`** (`vae_wall_s = 9.902 s` incl. `0.685 s` load) | **`peak_alloc = 778.4 MiB`** (`peak_reserved = 1,086.0 MiB` = **`1.06 GiB` for `16.78 MP`!!**) | `0` swap, `0` OOM, `0` seams!

### 11.6 Comprehensive Edge-Case, Fuzz & `50×` Zero-Leak Stress Suite (`tests/stress_test_ferrite_dit.py`)
Executed live on `RTX 5060 Ti 16GB` (`36.13 s` total, **`100% PASS`**, post-exit GPU **`2 / 16,311 MiB`**; note `compute-sanitizer` is not installed in the host CUDA toolkit):
- **`test_safetensors_fuzz`:** **`17/17` malformed/truncated/overflow/NaN-header `.safetensors` inputs cleanly rejected** (`0` crash, `0` leak).
- **`test_cabi_guards_and_fp8_nan`:** **PASS** — `fdit_adaln_bf16` alias & bad `eps` (`0, -1e-6, ±inf, nan`), `fdit_sage_attn_qkv_bf16` dense `need-1` & sol `need-1` (`N=512`), `nan/inf tau`, misalignment, `fdit_concat_swiglu_convrot_quant_i8_bf16` alias & mod-256, `fdit_unpack_w{4,6}a8_to_i8` AND `fdit_w{4,6}a8_gemm_bf16` null/align/dim + **FP8 E4M3 `0x7F/0xFF` NaN scales → exact `0` output**.
- **`test_aspect_ratios_txt_lens_and_bad_args`:** **PASS** — `8` non-square/ultrawide/odd aspects + `6` `txt_len`s (`1..1024`) + `7` bad-arg guards.
- **`test_determinism_multistream_and_hotswap`:** **PASS** — `BF16-FA2` **`max_diff = 0.0e+00` (bit-exact!)**; `Sage INT8` **`cos = 0.998636`**; `3×` `cudaStreamNonBlocking` multi-stream + **`5×` `FLUX.3 <-> FLUX.2` hot-swap** (`post-snaps = [(0, 0, 231.56 MiB)] × 5`, `0.00 MiB` drift!).
- **`test_50x_consecutive_zero_leak`:** **PASS** — **`50×` consecutive steps** (`4.93 s`, steady `3,697.6 MiB`, **`0.00 MiB` drift**) + **`10×` full create/destroy** (**`231.6 MiB` exact, `0 B` PyTorch leak**).
- **`test_fwht256`:** **PASS** — `0.000e+00, max_qdiff=0, cos=1.000000000`, `399.3 / 395.1 / 408.1 GB/s`.
- See also Phase E R&D blueprint: [BEYOND_ROOFLINE_RD_2026-12-06.md](BEYOND_ROOFLINE_RD_2026-12-06.md) (remaining Phase F candidates: native C++ `sm_120a` `NVFP4` `cuBLASLt` / SmoothQuant+Nunchaku rank-32 epilogue, `SpargeAttn` `k_sim` self-similarity guard, `SpeCa` block-0 TaylorSeer for `>= 8` steps).

---

## 12. Phase F — Native C++ `sm_120` `NVFP4 (W4A4)` + Intra-`g16` RMS SmoothQuant, `373 TOPS` `cuBLASLt` Mini-Autotune & `SpargeAttn` `k_sim` Guard (`#367` + `#370` `FM-23`)

**Build:** Dual-arch **`10` cubins (`5× sm_86 + 5× sm_120`)**, **`0` warnings**, **`0` GNU builtins**, **`0` unguarded POSIX**, `libferrite_dit.so` `2.1 MiB` (**`34/34` `FDIT_API` exports** matched 1:1 with `nm -D`), `ferrite_dit_cli` `31 KiB`.

### 12.1 `#370` Cold-Eyes P2 Nits Closed (`3/3`)
- **`P2-1` (`aligned_fused` in `fdit_flux3_engine.cpp`):** Added `(qx & 15u) == 0u` and `(lin.scale & 7u) == 0u` checks matching `fdit_w{4,6}a8_gemm_bf16` preconditions.
- **`P2-2` (`all_packed_fuseable`):** Tracked `(out_f & 127) == 0 && (in_f & 63) == 0` across every actual packed `W4A8`/`W6A8` layer (incl. zero-copy `FLUX.2` `linear1` slices) instead of only `H` & `mlp_h`.
- **`P2-3` (`env_flag_enabled`):** Tightened to exact `strcmp(v, "1") == 0` (Win32: `n == 1 && buf[0] == '1'`); verified live that `FDIT_LOW_VRAM="10"` keeps `d_w_unpack` while `"1"` frees exact `54.0 MiB` (`18432×3072 B`).

### 12.2 Pure C++ `cuda/src/fdit_nvfp4.cu` (`cuBLASLt CUDA_R_4F_E2M1 + VEC16_UE4M3`, Zero Host Sync!)
- **Kernels (`8/8` × `2` archs = **`16/16` `STACK:0, LOCAL:0`**, `REG: 12–64`):** dynamic `fdit_nvfp4_quant_bf16` (`0.058 ms` @ `4176×3072` = `440 GB/s` L2-hot!), fused `fdit_swiglu_nvfp4_quant_bf16`, fused `fdit_concat_swiglu_nvfp4_quant_bf16`, `fdit_nvfp4_bscale_bytes`, `fdit_nvfp4_is_supported`, and `fdit_nvfp4_gemm_bf16` (`CUBLASLT_POINTER_MODE_DEVICE`, zero host sync, in-place `residual == out`, `NaN/±Inf -> 0` sanitization, **runtime `cc >= 120` guard cleanly returning `cudaErrorNotSupported` / `-11` on `RTX 3060 sm_86`!**).
  - *Portable PTX note:* `cvt.rn.satfinite.e2m1x2.f32` requires `sm_120a`; guarded under `__CUDA_ARCH_FEAT_SM100_ALL || __CUDA_ARCH_FEAT_SM120_ALL` with exact branchless IEEE ties-to-even fallback compiling cleanly for both `sm_86` and `sm_120`.
- **Breakthrough — One-Time Capture-Safe `cuBLASLt` Heuristic Mini-Autotune (`201 -> 373 TOPS`!!):**
  - On `FLUX.2 Klein 9B` `single_blocks.linear2` (`4224×4096×16384`), NVIDIA's default `heuristic[0]` returned **`2.826 ms` (`201 TOPS`)**, while **`heuristic[2]` runs `1.522 ms` (`373 TOPS = 98.4%` of `RTX 5060 Ti`'s `379 TOPS` dense FP4 peak, `1.86×` faster, `0 MiB` workspace!!)**.
  - Added capture-safe (`cudaStreamCaptureStatusNone`), non-aliasing (`residual != out`) first-call timing over top-8 heuristics for `M >= 512 && K >= 8192`, cached permanently per `(dev, M, N, K, has_res)`. Shaved **`-27.4 ms/step`** off `FLUX.2 Klein 9B` (`424.30 -> 396.94 ms/step`!) with **`STEP 0` itself getting faster (`548.6 -> 526.6 ms`)**!
- **Pure C++ GEMM totals (zero Python/PyTorch/CUTLASS, beats `comfy_kitchen`):**
  - `FLUX.3` (`×33`, `M=4176`): **`102.1 ms`** (`312–360 TOPS`, vs `ck` `105.2 ms`, CUTLASS `INT8` `182.8 ms` = `1.79×`, `fdit_i8` `202.7 ms` = **`1.99×`**, `BF16` `675.7 ms` = **`6.62×`**).
  - `FLUX.2 9B` (`80` img GEMMs, `M=4224`): **`212.8 ms` (`h0`) → `~181.5 ms` (autotuned `373 TOPS` `lin2`)**, **`2.00×` faster than `fdit_i8` (`363.3 ms`)** and **`6.49×` faster than `BF16` (`1,178.6 ms`)**!
- **Zero-extra-VRAM engine integration (`fdit_flux3_engine.cpp`):** Reuses dead `d_out [M, H]` for `AdaLN`, shares `1×` `NVFP4` quant across `qkv + mlp_in` (`shared_in_nvfp4_smooth` byte-verified on load) & zero-copy `FLUX.2` `linear1` slices (`(row_off & 127) == 0` exact `512-B` `128×4` tile slice!), only `~4.1 MiB` extra `d_nv_bs`, **zero `d_w_unpack` (`-54 MiB` `FLUX.3` / `-96 MiB` `FLUX.2 9B`!)**.

### 12.3 Offline SmoothQuant (`src/quantize_mixed_nvfp4.py`) — Crucial Intra-`g16` RMS Discovery!
Real 4-step calibration captured `162/162` `FLUX.3` (`5.99 s`) & `121/121` `FLUX.2 9B` (`10.57 s`) activation vectors (un-rotated raw space — **NO `FWHT-256`**!). Un-rotated outlier check revealed `FLUX.3 single_blocks.10.mlp_out` has **`1,730×` `amax` (`433.5×` RMS, `max(amax/rms)=128.5×`)** vs milder `FLUX.2 single_blocks.10.linear2` (`59.6×` `amax`, `24.3×` RMS).

| SmoothQuant Mode (`FLUX.3 bal 140 FP4 / 12 I8`, `1024²` `t=0.75`) | 1-Step `cos` vs Oracle | `rel_frob` | `ms/st` | Diagnosis |
|---|---:|---:|---:|---|
| Classic global `amax` `a=0.65` (`clip=16`) | `0.853288` | `0.5421` | `263.2` | Single-token spikes blow up global `tscale_w`! |
| Classic global `amax` `a=0.50` (`clip=16`) | `0.865620` | `0.5186` | `262.9` | Pushes neighboring `UE4M3` blocks to subnormals |
| Classic global `amax` `a=0.35` (`clip=16`) | `0.882860` | `0.4863` | `262.2` | `a^0.35 / w^0.65` over-scales small weights |
| Global `rms` `a=0.50` (`clip=4`) | `0.893306` | `0.4604` | `262.1` | `+0.028` over `amax`, still shifts global `tscale_w` |
| Raw `NVFP4` (`a=0.00`, no `smooth_inv`) | `0.906232` | `0.4337` | `261.8` | Strong baseline (preserves `g16` outlier isolation) |
| **`g16_rms` intra-block `a=0.50` (`clip=4`)** | **`0.908524`** | `0.4268` | `261.8` | Normalizing `s` per `g16` preserves global `tscale_w`! |
| **`g16_rms` intra-block `a=0.85` (`clip=4`)** | **`0.912116`** | **`0.4226`** | **`261.4`** | **`+0.0059` vs raw, `+0.0465` vs global `amax` (`0` speed cost!)** |
| `g16_rms` intra-block `a=1.00` (`clip=4`) | `0.894507` | `0.4605` | `261.5` | Slight over-migration |

### 12.4 Standalone Zero-Python C++ `NVFP4` & `SpargeAttn` (`k_sim`) Real-Silicon E2E Benchmarks (`RTX 5060 Ti`)

**A. `FLUX.3` `1024×1024` 4-Step E2E (`libferrite_dit.so` + Hann Tiled BF16 VAE, previews in `/home/kari/.cache/ferrite-dit/previews/`):**

| Config (`FLUX.3 1024²`) | 4-Step Total | Steady `ms/st` | VRAM `used` | `lat_cos` vs `I8` | **PSNR (`dB`)** | **SSIM** | `img_cos` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `INT8` dense (`REF`) | `1,459.1 ms` | `338.4 ms` | `5,557.6 MiB` | `1.00000` | `∞` | `1.0000` | `1.00000` |
| **`NVFP4 bal` `g16_rms` dense (`140 FP4 / 12 I8`)** | `1,174.3 ms` | **`261.7 ms`** *(`1.29×`)* | **`3,833.6 MiB`** *(3.74 GiB!)* | **`0.87999`** *(raw `0.8665`)* | **`24.00`** *(`+1.19 dB`!)* | **`0.8270`** *(`+0.037`!)* | **`0.99713`** |
| **`NVFP4 bal` `g16_rms` + `prog_ramp`** | **`986.8 ms` (`< 1s`!!)** | **`241.5 ms`** *(`1.40×`)* | **`3,833.6 MiB`** | `0.87978` | **`24.26`** | `0.8217` | **`0.99729`** |
| **`NVFP4 mid96` `g16_rms` dense (`96 FP4 / 56 I8`)** | `1,110.4 ms` | **`277.6 ms`** *(`1.22×`)* | **`4,377.6 MiB`** *(4.28 GiB)* | **`0.90313`** *(> `W6A8` `0.8957`!)* | **`25.08`** *(`+1.07 dB`!)* | **`0.8353`** *(`+0.024`!)* | **`0.99777`** |
| `INT8` static `sol 0.00` (`k_sim = 0.0`) | `1,265.0 ms` | `316.7 ms` | `5,557.6 MiB` | `0.89159` | `24.60` | `0.8187` | `0.99755` |
| `INT8` static **`sparge 0.00 (k_sim=0.35)`** | `1,299.3 ms` | `326.1 ms` | `5,557.6 MiB` | `0.92948` | **`26.38`** *(`+1.78 dB`)* | `0.8667` | `0.99833` |
| `INT8` static **`sparge 0.00 (k_sim=0.55)`** | `1,373.6 ms` | `347.2 ms` | `5,557.6 MiB` | **`0.97725`** | **`30.25`** *(`+5.65 dB`!)* | **`0.9453`** *(`+0.127`!)* | `0.99932` |
| `INT8` `progressive_sol_ramp` | `1,368.9 ms` | `338.9 ms` | `5,557.6 MiB` | `0.98843` | `33.69` | `0.9641` | `0.99970` |
| **`INT8` `progressive_sparge (k_sim=0.55)`** | **`1,346.5 ms`** | **`336.2 ms`** | `5,557.6 MiB` | **`0.98793`** | **`34.00`** *(`+9.40 dB`!)* | **`0.9662`** *(`+0.148`!)* | **`0.99971`** |

*(Single-step `FLUX.3` `2048×2048` `4.19 MP` `NVFP4 bal`: **`5,131.6 MiB` (`5.01 GiB`, `-1,624 MiB` vs `INT8` `6,755M`!)** — `dense` **`1,920.6 ms`** vs `INT8` `2,229 ms`, `sol 0.0` **`1,588.2 ms`** (`cos=0.9739`), **`sparge 0.35` `1,647.8 ms` (`cos=0.9757`)**, **`sparge 0.55` `1,794.4 ms` (`cos=0.9773`)**.)*

**B. `FLUX.2 Klein 9B` `1024×1024` Standalone C++ CLI (`txt=128`) & 4-Step E2E (`txt=512`):**
- **`txt_len = 128` CLI (`oracle_flux2_t075`, `100 FP4 / 12 I8`, `6,535.6 MiB = 6.38 GiB` total, `scratch=609.3M`):** **`396.94 ms/step`** (**`1.805×` faster than ComfyUI `INT8` `716.3 ms`**, **`2.086×` faster than ComfyUI `W4A8` `828 ms`**, **`1.356×` faster than C++ `INT8` `538.3 ms`**, **`cos = 0.976131`**!).
- **`txt_len = 512` real 4-step E2E (vs `f2_i8_dense` `2,440.2 ms` / `589.3 ms/st`):**
  - `f2_w4a8_dense`: `2,465.7 ms` (`617.7 ms/st`) · `lat_cos=0.91438` · `PSNR=18.17 dB` · `SSIM=0.7934` · `img_cos=0.98979`
  - **`f2_nvfp4_raw_dense`:** **`1,839.8 ms` (`436.7 ms/st`)** · **`lat_cos=0.87517` · `PSNR=16.80 dB` · `SSIM=0.7246` · `img_cos=0.98593`** *(beats `g16_rms a=0.65` `0.8662 / 16.49 dB` slightly on 4-step trajectory because `FLUX.2` RMS outliers are `18×` milder than `FLUX.3` — use `g16_rms a=0.85` for `FLUX.3` and `raw` for `FLUX.2`!)*
  - **`f2_nvfp4_g16_pramp`:** **`1,644.3 ms` (`403.0 ms/st` @ `txt=512`!)** · `lat_cos=0.88119` · `PSNR=16.55 dB` · `SSIM=0.7264`
  - **`f2_nvfp4_g16_psparge (k_sim=0.55)`:** **`1,714.6 ms` (`426.3 ms/st`)** · **`lat_cos=0.88250` · `PSNR=16.91 dB` · `SSIM=0.7319` · `img_cos=0.98618`**!
- **Saved PNG previews (`/home/kari/.cache/ferrite-dit/previews/`):** `f3_nvfp4_bal_dense_1024.png`, `f3_nvfp4_mid96_dense_1024.png`, `f3_i8_sparge0_055_1024.png`, `f3_i8_prog_sparge055_1024.png`, `f2_nvfp4_raw_dense_1024.png`, `f2_nvfp4_g16_dense_1024.png`, `f2_nvfp4_g16_psparge_1024.png`.

### 12.5 `SpargeAttn` Kernel Resource Usage & Expanded Stress Suite (`tests/stress_test_ferrite_dit.py`)
- **`cuobjdump` (`fdit_sage_attn.cu.o`):** `sage_prep_kv_kernel` `REG:54, STACK:0, LOCAL:0` (`sm_86` & `sm_120`); `sage_attn_int8_kernel<true>` `REG:128, STACK:8, LOCAL:0` (`2` CTAs/SM preserved on both archs). Note: `k_sim_thr >= 1.0f` automatically routes to the 2-stage double-buffered dense kernel.
- **Expanded Stress Suite (`100% PASS`, post-exit GPU `2 / 16,311 MiB`):**
  - **`22/22` malformed `.safetensors` fuzz rejected** (incl. `5` targeted `.qdata_nvfp4` stubs: missing `bscale`, negative `tscale`, `NaN` `tscale`, wrong `bscale` len, bad `smooth_inv` dtype).
  - **All C-ABI guards + NaN safety:** `AdaLN`, `Sage`, **`SpargeAttn` (`k_sim ∉ [0,1]`, `NaN/Inf`, single-layer `k_sim=0.9999` vs dense `cos >= 0.99999`!)**, `Concat+SwiGLU`, `W4/W6` unpack & fused GEMM (FP8 `0x7F/0xFF -> 0`), and **`NVFP4` quant/SwiGLU/Concat/GEMM (`NaN/±Inf -> finite`)**.
  - **`FDIT_LOW_VRAM` strict `"1"` check (`#370 P2-3`):** `"10"` keeps `d_w_unpack`, `"1"` frees exact `54.0 MiB` (`18432×3072 B`).
  - **`8` aspects + `6` `txt_len`s (`1..1024`) + `7` bad args** · **`BF16-FA2` `0.0` bit-exact determinism on BOTH `INT8` & `NVFP4`!** (`Sage` `cos=0.998667`) · `3× cudaStreamNonBlocking` on both `INT8` & `NVFP4` · **`5× I8/W6/W4` (`231.56 MiB × 5`) + `4× FLUX.3↔FLUX.2 NVFP4` hot-swap (`231.6 MiB × 4`, `0 B` PyTorch leak!)** · **`50× W4A8` (`4.94 s`, `0.00 MiB` drift) + `50× NVFP4+Sparge` (`2.68 s`, `3,703.6 MiB`, `0.00 MiB` drift) + `10×` create/destroy (`231.6 MiB` exact, `0 B` leak!)**.

---

## 13. Phase G — Standalone Zero-cuDNN C++ Hann Tiled BF16 VAE, Async `fdit_pinned_ring` Block Streaming, `CudaGraph`, `1-Pass NVFP4` (`#404`) & `Qwen3-8B NVFP4` TE (`#393` + `#395` `FM-24`)

**Build:** Dual-arch **`12` cubins (`6× sm_86 + 6× sm_120`)**, **`0` warnings**, **`0` GNU builtins**, **`0` unguarded POSIX**, **`42/42` `FDIT_API` exports** matched 1:1 with `nm -D`. Shared `#282`-hardened Win32+POSIX safetensors loader extracted to `cuda/include/fdit_safetensors.hpp`. All **`28/28` `vae_*` kernels** (`14 sm_86 + 14 sm_120`, `REG 10–44`) and **`18/18` `nvfp4_*` kernels** (`9 sm_86 + 9 sm_120`, `REG 12–64`) compile **`STACK:0, LOCAL:0`**.

### 13.1 `#395` Cold-Eyes Audit (`ferrite-dit@39811fa`: `1 P1 + 4 P2`) — Closed `5/5`!
- **`P1` (`fdit_nvfp4.cu` `4096×4096` `gridDim.y > 65535`!):** Swapped launch grid from `dim3(gx, m_pad128)` to **`dim3(m_pad128, gx)`** (`r = blockIdx.x`, max `2^31 - 1`) across all 3 NVFP4 quant kernels (`quant`, `swiglu_quant`, `concat_swiglu_quant`).
  - **Real-silicon `FLUX.3 NVFP4 4096×4096` (`16.78 MP`, `M = 65,616 → m_pad128 = 65,664`, `sol 0.0`):** `step0 (2-pass + txt=22.5 ms)` = **`16.601 s`**, **`step1 (1-pass)` = `16.397 s/st`** (**`-1.525 s/st` faster than `W4A8` `17.922 s/st`!**), **`tot_vram = 9,334.5 MiB` (`9.12 GiB`, `-381 MiB` vs `W4A8` `9,715.6 MiB`!)**, `nvsmi = 9,778 MiB`, `0` OOM, `0` error!
- **`P2-1` (`Nvfp4CachedAlgo`):** Cache now stores `{algo, ws_size}` and requires `it->second.ws_size <= ws_cap`; added `(void)cudaGetLastError()` after any failed mini-autotune probe.
- **`P2-2` (`FditFlux3Stats`):** Verified C header & `src/fdit_cuda_ext.py` `ctypes.Structure` exact 1:1 sync (`nvfp4_layers` intact).
- **`P2-3` (Bounds & alias guards):** Enforced `M, N <= 16,777,216`, `K <= 1,048,576`, 64-bit `H + mlp_h` & `round_up_i32`, plus `inv_smooth` alias checks against `q_out` & `bscale_out`.
- **`P2-4` (`fdit_sage_attn.cu:307`):** Documented that `k_sim` measures dispersion on `K`-mean-subtracted keys relative to head mean.

### 13.2 Standalone Zero-Python / Zero-cuDNN C++/CUDA Hann Tiled BF16 VAE (`cuda/src/fdit_flux2_vae.cu`)
NHWC channels-last execution (`~94.7 MiB` decoder+bn BF16 weights), 2-pass exact FP32 `GroupNorm(32, eps=1e-6)` with strided Global GroupNorm `(mean, var)` sync, row-chunked `(GN+SiLU slab -> uint4 im2col)` `3×3` convs (`48 MiB` fixed cap), fused `2×` nearest-upsample `im2col` (zero full-res upsample buffer!), disjoint `d_im2col`-staged in-place `nin_shortcut` overwrite, tiled online-softmax `cuBLASLt` BF16 Tensor Core `mid.attn_1` (`D=512`, `14 MiB` fixed for any `N`), and host 2D raised-cosine Hann ramp accumulation.

| Resolution & Tile | Tiles | Load | **Decode Time** | Weight VRAM | Scratch VRAM | **Total Engine VRAM** | `nvidia-smi` *(incl. PyTorch)* | vs PyTorch+cuDNN |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`1024²` `1T` (`tile=64`)** | `1×1` | **`62 ms`** *(6.4×!)* | **`416.5 ms`** | `94.7 MiB` | `837.0 MiB` | `931.7 MiB` | `1,140 MiB` | **`1.37×` faster dec / `2.02×` wall** (`569 / 967 ms`) |
| **`1024²` `MT` (`tile=40/8`)** | `2×2` | `62 ms` | `737.6 ms` | `94.7 MiB` | *(reused)* | — | — | PyTorch `622 ms` (pageable D2H + CPU Hann) |
| **`2048²` (`tile=64/12`)** | `3×3` | `62 ms` | `4.027 s` | `94.7 MiB` | `837.0 MiB` | `931.7 MiB` | `1,104 MiB` | `< 1 GiB`, 0 cuDNN |
| **`2048²` (`tile=48/10`)** | `4×4` | `63 ms` | **`3.891 s`** | `94.7 MiB` | **`495.3 MiB`** | **`590.0 MiB` (`0.58 GiB`!)** | **`762 MiB`** | Fits `4 GB` GPU! |
| **`4096²` (`tile=64/12`, `16.78 MP`)** | `5×5` | **`61 ms`** | **`10.759 s`** | `94.7 MiB` | `837.0 MiB` | **`931.7 MiB` (`0.91 GiB`!)** | `1,104 MiB` | PyTorch `9.22 s`, `1,086 MiB` resv (`-122M` delta!) |
| **`4096²` (`tile=48/10`, `16.78 MP`)** | `7×7` | **`56 ms`** | `11.591 s` | `94.7 MiB` | **`495.3 MiB`** | **`590.0 MiB` (`0.58 GiB`!)** | **`762 MiB`** | **`-45.7%` VRAM vs PyTorch `1,086 MiB`!** |

- **Exact Parity vs PyTorch `decode_flux2_vae_hann_tiled` (`FLUX.3 1024²` real latent, previews `f3_cpp_vae*_1024.png`):**
  - `1T (64)`: **`PSNR = 50.80 dB` · `SSIM = 0.99985` · `cos = 0.999996` · `MAE = 0.522 / 255`**
  - `MT (40/8, sync GN alpha=1.0)`: **`PSNR = 40.41 dB` · `SSIM = 0.99801` · `cos = 0.999939` · `MAE = 1.868 / 255`**
  - `device ptr` vs `host ptr`: `max_diff = 3 / 255` (FP32 `atomicAdd` BF16 1-ULP rounding across 15 ResBlocks).

### 13.3 Async Double-Buffered `fdit_pinned_ring` Block Streaming (PCIe Gen4 x4 `7.2 GB/s`!)
Wired `cuda/include/fdit_pinned_ring.hpp` (plus `reset_idle()` early-exit drain!) into `fdit_flux3_engine.cpp` for **all 4 formats (`INT8 / W6A8 / W4A8 / NVFP4`)** on **both `FLUX.3` & `FLUX.2`**: `FDIT_STREAM_BLOCKS=1` (stream `single_blocks`), `=2` (stream ALL early/double + single blocks), `FDIT_RESIDENT_BLOCKS=<N>` (keep first `N` single blocks resident), `FDIT_STREAM_SYNC=1` (sequential non-overlapped ablation).
- **Deterministic `BF16-FA2` Parity vs Full-Resident:** **`FLUX.3 INT8` `s1/s2 max_diff = 0.000000` · `FLUX.2 9B NVFP4` `s1/s2 max_diff = 0.000000` (100% BIT-EXACT!!)**

| Model (`1024²`, `sage`) | Mode | Weight VRAM | Total Engine VRAM | `nvidia-smi` | **Steady `ms/st`** | Overlap Speedup vs `sync` |
|---|---|---:|---:|---:|---:|---|
| **`FLUX.3 INT8`** | Full resident | `4,843.9 MiB` | `5,288.9 MiB` | `5,576 MiB` | `339.98 ms` | baseline |
| `FLUX.3 INT8` | `RESIDENT_BLOCKS=14` | `3,438.4 MiB` | `3,883.3 MiB` *(`-1.41G`)* | `4,132 MiB` | **`416.83 ms`** | `1.23×` vs resident |
| **`FLUX.3 INT8`** | **`STREAM_BLOCKS=1` async** | `1,798.6 MiB` | **`2,243.5 MiB` (`2.19 GiB`!)** | `2,454 MiB` | **`512.70 ms`** | **`1.54×` < sync (`789.66 ms`, `-277 ms` hidden!)** |
| **`FLUX.3 INT8`** | **`STREAM_BLOCKS=2` async** | **`627.3 MiB`** | **`1,072.2 MiB` (`1.05 GiB`!)** | **`1,254 MiB`** | **`581.53 ms`** | **`-79.7%` VRAM** (fits `2 GB` GPU!) |
| **`FLUX.3 NVFP4 bal`** | Full resident | `3,049.1 MiB` | `3,496.3 MiB` | `3,852 MiB` | `264.24 ms` | baseline |
| **`FLUX.3 NVFP4 bal`** | **`STREAM_BLOCKS=1` async** | `1,337.0 MiB` | **`1,784.3 MiB` (`1.74 GiB`!)** | `2,014 MiB` | **`318.00 ms`** | **`1.66×` < sync (`527.16 ms`) — faster than resident `INT8`!** |
| **`FLUX.3 NVFP4 bal`** | **`STREAM_BLOCKS=2` async** | **`627.3 MiB`** | **`1,074.5 MiB` (`1.05 GiB`!)** | **`1,256 MiB`** | **`357.29 ms`** | **`-69.3%` VRAM** |
| **`FLUX.2 9B NVFP4`** | Full resident (`txt=128`) | `5,720.7 MiB` | `6,330.0 MiB` | `6,554 MiB` | `397.29 ms` | baseline |
| **`FLUX.2 9B NVFP4`** | **`STREAM_BLOCKS=1` async** | `3,146.7 MiB` | **`3,756.0 MiB` (`3.67 GiB`!)** | **`3,968 MiB`** | **`525.24 ms`** | **`1.52×` < sync (`798.77 ms`) — fits `4 GB` GPU!** |
| `FLUX.2 9B NVFP4` | `STREAM_BLOCKS=2` async | `1,508.7 MiB` | **`2,118.0 MiB` (`2.07 GiB`!)** | `3,069 MiB` | `836.35 ms` | **`-66.5%` VRAM** |
| **`FLUX.2 9B INT8`** | Full resident (`txt=128`) | `9,002.5 MiB` | `9,607.7 MiB` | `9,782 MiB` | `541.50 ms` | baseline (OOM on `8 GB`!) |
| **`FLUX.2 9B INT8`** | **`STREAM_BLOCKS=1` async** | `4,423.1 MiB` | **`5,028.3 MiB` (`4.91 GiB`!)** | **`5,216 MiB`** | **`838.29 ms`** | **`-47.7%` VRAM** (fits `6–8 GB` zero quant loss!) |
| **`FLUX.2 9B INT8`** | **`STREAM_BLOCKS=2` async** | **`1,508.7 MiB`** | **`2,113.9 MiB` (`2.06 GiB`!)** | **`2,306 MiB`** | `1,228.35 ms` | **`-78.0%` VRAM** (`-7.49 GiB`!) |

### 13.4 Beyond-Roofline Probes: `FDIT_CUDA_GRAPH=1` & `FDIT_NVFP4_1PASS=1` (`#404` `W-MINED-015`!)
- **Pointer-Invariant 1-Step `CUDA Graph` (`FDIT_CUDA_GRAPH=1`, `0 B` extra VRAM!):** Keeps `embed_time` + input/output `fdit_transpose_2d_bf16` around `d_patch_tmp` outside capture, so caller `x_in`/`out` pointers and `timestep` vary freely every step (`BF16-FA2` **bit-exact `max_diff = 0.0000`** across `t=0.75/0.50/0.25`, routes stream `0` via reusable internal `cudaStreamNonBlocking`!).
  - *Honest finding:* At `1024²` (`M=4096`), individual GEMMs take `0.8–1.8 ms` (`98.4%` TC peak), so GPU is **100% compute-bound with ~0 launch bubbles** (`F3 INT8 340.3 -> 341.6 ms`, `F3 NVFP4 263.5 -> 263.8 ms`, `F2 NVFP4 399.5 -> 399.1 ms`, `F3 512² 53.77 -> 53.40 ms`).
- **1-Pass Cached `act_tscale` NVFP4 (`FDIT_NVFP4_1PASS=1`, opt-in, `#404`!):** Step 0 runs exact 2-pass dynamic `tscale` and copies `tscale * 1.25f` headroom per layer on GPU (`560 B` VRAM, zero host sync); Steps 1..N launch **1 quant kernel instead of 4** (`-50%` activation DRAM read!).
  - **`FLUX.3 NVFP4 bal 1024² dense`:** `263.49 →` **`252.56 ms/st` (`-10.93 ms = -4.15%`!)** · 4-step `1,056.8 →` **`1,024.1 ms`**
  - **`FLUX.3 NVFP4 bal 1024² prog_ramp`:** `970.4 →` **`937.8 ms` TOTAL 4-STEP (`221.63 ms/st` steady, `-5.22%`! NEW RECORD!)**
  - **`FLUX.2 9B NVFP4 1024² (txt=128)`:** `399.50 →` **`383.92 ms/st` (`-15.58 ms = -3.90%` w/ `g=1, 1p=1`, `1.87×` < ComfyUI `INT8` `716.3 ms`, `2.16×` < ComfyUI `W4A8` `828 ms`!)**
  - **`FLUX.3 NVFP4 512²`:** `53.77 →` **`50.24 ms/st` (`-6.57%`)** · **`2048²`:** `1,930.1 →` **`1,881.9 ms/st` (`-48.2 ms`)** · **`4096²`:** `16.601 →` **`16.397 s/st` (`-204 ms`)**
  - **Quality (honest!):** On deterministic `BF16-FA2`, 4-step `1-pass` vs `2-pass` latent cosine is **`0.99442`**! Under non-deterministic `Sage` (`atomicAdd` noise amplified by E2M1 edges across 4 steps): `2-pass vs I8 = 24.66 dB / 0.8922` vs `1-pass vs I8 = 23.68 dB / 0.8690` (`1-pass vs 2-pass = 26.77 dB / 0.9107`). Kept **opt-in (`FDIT_NVFP4_1PASS=1`)** so default 2-pass keeps max quality!

### 13.5 Native Blackwell `NVFP4` for `qwen_3_8b` Text Encoder (`src/quantize_qwen3_te_nvfp4.py`)
Read-only conversion (`5.89 s` convert + `4.16 s` save) passing through `85` existing `nvfp4` layers **bit-exact**, converting `141 float8_e4m3fn` + `26 BF16` LLM linears (`252/252` = `36L × 7`!) to native ComfyUI `nvfp4` (`mean_rel_frob_err = 0.09401`), and `embed_tokens [151936, 4096]` to `int8_tensorwise convrot=256` (`0.58 GiB`; ComfyUI's `mixed_precision_ops.Embedding` rejects block-scaled NVFP4). *Physical Shannon floor for 8B (`6.95B × 0.5625 B = 3.64 GiB` + `0.58 GiB` I8 embed) = **`4.22 GiB`** (`~2.6 GiB` in `FM-24` only fits 4B).*

| `Qwen-3 8B` TE Checkpoint (`512 × 12,288`, ComfyUI live) | File Size | Load | Cold `enc1` | Steady `enc2` | `peak_alloc` | **`nvidia-smi`** | **`pos_cos`** | **`neg_cos`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_3_8b_fp8mixed` *(orig)* | `8.070 GiB` | `3.82 s` | `2,060.2 ms` | `1,326.7 ms` | `8,600 MiB` | `9,118 MiB` | `1.00000` | `1.00000` |
| `qwen_3_8b_w4a8_int8` *(sm_86+)* | `4.225 GiB` | `4.52 s` | `1,965.0 ms` | `1,952.0 ms` | `4,909 MiB` | `5,620 MiB` | `0.99575` | `0.99746` |
| **`qwen_3_8b_nvfp4` *(NEW, sm_120!)*** | **`4.220 GiB`** | **`3.06 s`** | **`1,314.8 ms`** *(`1.57×`!)* | **`1,335.5 ms`** *(`1.46×` < W4!)* | **`4,806 MiB`** | **`5,530 MiB`** *(`-3.59G`!)* | **`0.99865`** | **`0.99906`** |

*(Strictly dominates `w4a8_int8` on Blackwell: **`3.1×` lower `pos` cosine error**, **`1.48×` faster load**, **`1.46×` faster steady encode**, **`-90 MiB` VRAM**!)*

### 13.6 Phase G Expanded Stress Suite (`tests/stress_test_ferrite_dit.py`, `9/9` Sections)
- **`test_fwht256`:** `max_abs_err=0.0, max_qdiff=0, cos=1.000000000`, `399.7 / 394.8 / 407.8 GB/s`.
- **`test_phase_g_nvfp4_p1_and_1pass`:** `M=65,616` (`m_pad128=65,664 > 65,535` `#395 P1`!) across all `3×2` (`2-pass` + `1-pass`) NVFP4 quant kernels (`1-pass` **BIT-EXACT** to `2-pass` with same `tscale`!), alias/bound guards, `fdit_nvfp4_scale_copy_dev` `NaN/Inf/<=0` reject + exact `1.25×`.
- **`test_phase_g_cpp_vae`:** **`9/9` malformed `.safetensors` fuzz** (incl. negative `bn.running_var`, `NaN` `bn.running_mean`, deep-nested JSON) + `5/5` bad-arg guards + non-square/odd/multi-tile/host+device ptr + **`8×` lifecycle (`161.6 MiB` exact, `0 B` leak!)**.
- **`test_phase_g_graph_and_streaming`:** `FDIT_CUDA_GRAPH=1` **`BF16-FA2 diff = 0.0`** across `t=0.75/0.50/0.25` w/ fresh caller pointers, live timestep verify, mode/aspect invalidation, non-blocking stream, **`20×` consecutive graph replays (`5,331.6 MiB`, `0.00 MiB` drift)** + **`FDIT_STREAM_BLOCKS=1,2` & `RESIDENT_BLOCKS=14` `BF16-FA2 diff = 0.0` (`255.6 MiB` exact, `0 B` leak!)**.
- **Full Phase E+F regression (`fuzz cabi aspects det leak50 nvfp4`):** verified green right alongside Phase G.

---

## 14. Phase H (`FM-26`): First-Block Cache (`FBC`), `TaylorSeer-1`, Zero-Python E2E `PNG` CLI, ComfyUI Phase G/H Nodes & Audit Fixes (`4d130c2`+)

### 14.1 Dual-Arch Build, C-ABI & `#460` / `4d130c2` Cold-Eyes Audit Fixes
- **Build (`sm_86 + sm_120`, CUDA `13.2.86`):** `0` warnings, `12` cubins (`6× sm_86 + 6× sm_120`), `libferrite_dit.so` `2.5 MiB`, **`48/48` `FDIT_API` exports** (matches `ferrite_dit_api.h` + `scripts/build_windows.ps1` `dumpbin` guard).
- **New FBC kernels (`cuobjdump -res-usage`, `ALL LOCAL:0`):**
  - `sm_86`: `fbc_delta_l1_kernel` `REG:19 STACK:0 SHARED:64 LOCAL:0` · `sub_bf16_kernel` `REG:10 STACK:0 SHARED:0 LOCAL:0`
  - `sm_120`: `fbc_delta_l1_kernel` `REG:48 STACK:0 SHARED:1088 LOCAL:0` · `sub_bf16_kernel` `REG:12 STACK:0 SHARED:0 LOCAL:0`
- **`#460` P2 fixes (`4/4` closed in `4d130c2`):** removed dangling caller `graph_last_stream` sync, rejected duplicate `.safetensors` keys + non-regular files (`!S_ISREG`), locked `rb.shortcut.c_in >= rb.shortcut.c_out` disjoint overwrite invariant, documented VAE multi-tile host RAM cap (`lat_h/lat_w <= 1024`).
- **Post-`4d130c2` audit fixes (`1` P1 + `3` P2):**
  1. **P1 (`fdit_flux3_engine.cpp`):** guarded `fbc_eval_after_b0` with `!eng->nv_1pass_record` so toggling `FDIT_NVFP4_1PASS=1` mid-run cannot skip `single_blocks[1..N-1]` before all `d_nv_layer_ts` slots are recorded.
  2. **P2 (`fdit_flux3_engine.cpp`):** `fdit_flux3_set_fbc(eng, <=0)` now invalidates `fbc_valid`/`fbc_consec` (preventing stale cache reuse if re-enabled mid-run) while preserving `fbc_total_skips`/`fbc_last_l1` for post-loop queries.
  3. **P2 (`fdit_flux3_engine.cpp`):** `ensure_fbc()` clears CUDA's sticky error (`(void)cudaGetLastError()`) on `cudaMalloc` fallback.
  4. **P2 (`test_flux3_engine.cpp`):** validated `lat_h/lat_w in 1..1024`, `steps/txt_len > 0`, rejected `--vae` + `--verify-dump` combo (`rc=2`), switched Euler D2H copy to `cudaMemcpyAsync(..., stream)` + sync, added teardown on non-Euler step error, removed dead `crc32_ieee`, reserved `(n_blks + 1) * 5` for exact `65535`-byte DEFLATE multiples.

### 14.2 `FBC` & `TaylorSeer-1` Step-Caching Benchmarks (`FLUX.3 1024²`, `4d130c2` Full-Clock Run)
- **Distil-4step:** `b0 rel_l1 = [1.364, 0.645]` — velocity changes too sharply on 4-step distilled schedules; keep all 4 steps dense (`fbc_threshold = 0`, `taylor_interval = 1`).
- **BASE multi-step (`FLUX.3 1024²`, `rc=0`, previews: `f3_base20_{ref,fbc010,taylor2}_1024.png`):**

| Schedule / Mode | Baseline | Skipped Steps | Speedup | **PSNR (`dB`)** | **SSIM** | Notes |
|---|---:|---:|---:|---:|---:|---|
| BASE 8-step `TaylorSeer-1 (i=2)` | 8 dense | `2/8` | **`1.32×`** | **`45.54`** | **`0.9954`** | 1st-order velocity extrap, never first 2 / last |
| BASE 20-step `FBC 0.15` | `6,876 ms` | `5/20` | **`1.25×`** | **`45.10`** | **`0.9980`** | Pure C++ `fbc_delta_l1_bf16` + `0 B` when off |
| BASE 20-step `TeaCache-0` *(ref)* | `6,876 ms` | `8/20` | `~1.66×` | `32.96` | — | 0th-order baseline |
| BASE 20-step **`TaylorSeer-1 (i=2)`** | `6,876 ms` | `8/20` | **`1.66×`** | **`37.41`** | **`0.9874`** | **`+4.45 dB` vs `TeaCache-0`!** |
| BASE 20-step **`TaylorSeer-1 (i=3)`** | `6,876 ms` | `11/20` | **`2.21×`** | **`32.05`** | **`0.9607`** | Max speed draft mode |

### 14.3 Standalone Zero-Python E2E `ferrite_dit_cli --vae --out-png` Verification (`FLUX.3 NVFP4 bal 1024²`)
Strict 2-stage zero-swap (`fdit_flux3_destroy` before `fdit_flux2_vae_create`), real prompt conditioning (`oracle_step/txt.bin`, `txt_len=80`, `--seed 42`, `--prog-ramp`, `--steps 4`, `--vae-tile 64 --vae-overlap 12`). Saved under `/home/kari/.cache/ferrite-dit/previews/` (`0` repo pollution):

| CLI Run (`1024×1024`, zero-dep RFC-2083 PNG) | Load | DiT 4-Step | VAE Load / Dec | E2E Wall | Peak DiT / VAE VRAM | PNG SHA-256 (16 hex) | Pixel Stats (`min/max/mean/std`) |
|---|---:|---:|---:|---:|---:|---|---|
| 2-pass `prog_ramp` (`f3_cli_e2e_1024.png`) | `3,015.5 ms` *(cold)* | `2,215.7 ms` | `230.9 / 899.2 ms` | `6,571.8 ms` | `3,973.2 / 1,245.2 MiB` | `94781a1c2306d3c6` | `13 / 255 / 210.74 / 22.03` |
| `FDIT_NVFP4_1PASS=1` (`f3_cli_e2e_1pass_1024.png`) | `689.9 ms` *(warm)* | `2,112.0 ms` | `232.3 / 888.1 ms` | `4,139.2 ms` | `3,973.2 / 1,245.2 MiB` | `c3a6e9284b86f4f6` | `15 / 255 / 209.51 / 22.36` |
| `--vae-only` (`f3_cli_vaeonly_1024.png`) | — | — | `363.9 / 962.5 ms` | `1,356.9 ms` | `— / 1,243.2 MiB` | `fca9bbc17d99b0f4` | `13 / 255 / 210.74 / 22.03` |

- **RFC-2083 integrity:** signature `\x89PNG\r\n\x1a\n`, `IHDR(13)` (`1024×1024`, 8-bit RGB) + `IDAT(3,147,003)` + `IEND(0)` (`3,147,060 B` total), valid IEEE CRC-32 & zlib Adler-32, `PIL.Image.verify()` PASS, **`PNG == P6 PPM` bit-exact (`0` diff across `3,145,728` bytes)**, `E2E` vs `--vae-only` `PSNR = 59.51 dB` (`max_diff = 3`, FP32 `atomicAdd` in VAE GroupNorm), `1-pass` vs `2-pass` `PSNR = 28.60 dB`. Bad-arg CLI guards (`--steps 0`, `--lat-h 0`, `--vae` + `--verify-dump`) all exit `rc=2`.
- *Clock note:* Verification run executed with host GPU in `~0.48×` effective memory bandwidth state (`test_fwht256` measured `183.5 / 191.5 / 195.7 GB/s` vs `399.7 / 394.8 / 407.8 GB/s` at full `P0` in Sec. 13.6; idle compositor baseline `144 / 16,311 MiB`). Full-clock DiT/VAE timings are unchanged from Sec. 13 (`937.8 ms` 4-step + `416.5 ms` VAE).

### 14.4 Stress Suite v3 (`tests/stress_test_ferrite_dit.py phase_h` + Regression)
- **`test_phase_h_fbc_stream2048_and_nodes` (`17.16 s`, `rc=0`):**
  - `#460` P2-2: duplicate `.safetensors` key, directory path, and `/dev/null` cleanly rejected (`rc != 0`).
  - FBC C-ABI & engine: `fdit_sub_bf16` / `fdit_fbc_delta_l1_bf16` null/zero/misaligned guards + exact FP32 parity; identical-step skip (`fbc_skips=1`, `0 <= rel_l1 < 0.01`, `cos > 0.9999`), `max_consec=1` reset (`fbc_last_l1=-2.0`), **`nv_1pass_record` guard prevents FBC skip when toggling `FDIT_NVFP4_1PASS=1` mid-run**, `set_fbc(0.0)` invalidates `fbc_valid` while preserving `fbc_skips`, `reset_fbc()` zeroes state.
  - **`2048²` (`128×128` latent, `4.19 MP`) `FLUX.3 NVFP4` async pinned-ring streaming + `FBC`:**
    - `s=1` (single blocks streamed): **`3,551 MiB` total VRAM** (vs `5,132 MiB` resident), `full = 3,997 ms`, **`fbc = 755 ms` (`5.29×` skip speedup!)**.
    - `s=2` (all blocks streamed): **`2,795 MiB` total VRAM (`2.73 GiB`!)**, `full = 4,067 ms`, **`fbc = 786 ms` (`5.17×` skip speedup!)**.
    - Zero-leak proof: `pre = 303.25 MiB -> post = [303.25, 303.25] MiB` (**`0.00 MiB` exact drift, `0 B` PyTorch leak**).
  - **ComfyUI `comfy_node/nodes.py` mock (`4/4` nodes):** `FerriteDiTLoraFoldConvRot`, `FerriteDiTVAEDecodeHannTiled` (`backend="cpp_zero_cudnn"`), `FerriteDiTVAEDecodeCpp`, and `FerriteDiTFlux3SampleStandalone` (`nvfp4_1pass`, `low_vram`, `stream_mode="single_blocks (s=1)"`, `fbc_threshold=0.15`, `taylor_interval=2`, `steps=8`, `cuda_graph=True`, `_scoped_env` sentinel restored, VAE `cos > 0.9995`, `0 B` PyTorch leak, `post = 307.2 MiB`).
- **Regression (`test_fwht256` + `fuzz p1 vae graph`, `19.36 s`, `rc=0`):** `test_fwht256` `max_abs_err=0.0, max_qdiff=0, cos=1.000000000`; `fuzz` `22/22`; `p1` `M=65616` `3×2` BIT-EXACT; `vae` `9/9` fuzz + `5/5` bad-arg + `8×` lifecycle (`301.2 MiB` exact, `0 B` leak); `graph`/`stream` FA2 `diff=0.0` + `20×` replay (`5,471.2 MiB`, `0.00 MiB` drift) + `s=1,2 & res=14` (`395.2 MiB` exact, `0 B` leak).
- **Post-exit VRAM:** `144 / 16,311 MiB` (`< 200 MiB`, `41–48°C`).

---

## 15. Phase I (`FM-28`): Deterministic `SageAttention`, `315.8 ms` L2-Resident Zero-cuDNN VAE, Zero-Spill RoPE/INT8 & Stress v4 (`d8ce4c3 .. c190369`)

Clean uncontested `RTX 5060 Ti` `P0` baseline verified (`test_fwht256`: `399.7 / 396.3 / 407.2 GB/s`, idle `2 / 16,311 MiB`, `48/48` `FDIT_API`, `12` cubins `6× sm_86 + 6× sm_120`, `0` warnings, `ALL LOCAL:0`). Every wave passed Cold-Eyes static audit + live silicon A/B (`gpu_run_5060ti.sh --priority bg`).

### 15.1 Merged Phase I Commits (`master`, `6` verified commits)

| Wave | Commit | Scope | Key Verified Silicon Result |
|---|---|---|---|
| **I-1** | `d8ce4c3` | Deterministic 2-stage `SageAttention` `k_mean` (`fdit_sage_attn.cu`, `+35/-8`, no `atomicAdd`) | **`FLUX.2 Klein 9B NVFP4 1024²` FBC unlocked:** identical-step `rel_l1` **`0.1817–0.2580 (skips=0) → 0.001027 (-99.6%!, skips=1, cos=0.999995)`**, skip latency **`397.9 → 122.9 ms` (`3.24×`)**; `5×` `SAGE_INT8` repeatability **`max_diff = 0.0`** on both `F3` (`260.44 ms/st`) & `F2-9B` (`396.32` 2-pass / `375.98–381.01 ms/st` 1-pass); **`Sparge(k_sim=1.0)` vs dense `SAGE`: `cos ~0.95 → 1.000000000` (`max_diff = 0.0`)**; `CudaGraph + SAGE` `diff = 0.0`; `6/6` edge `N ∈ {1..65616}` poisoned-ws `max_diff = 0.0`. `STACK:0 LOCAL:0`. |
| **I-3** | `b9a086d` | RoPE `STACK:64 → 0` (`rope_omega_at` switch), `vec8` `silu/add/sub/fbc_delta_l1`, fast PNG CRC-32 LUT + deferred Adler-32 (`NMAX=5552`), stress v4 `phase_i` (`+266/-17`) | `qknorm_rope_4d_qkv_kernel`: **`STACK:64 → STACK:0 LOCAL:0`** (`sm_86 REG:23`, `sm_120 REG:26`), saving `~5.0 ms/st` on `F3 NVFP4 1024²` (`1,074.4 → 1,049.0 ms` 4-step, full-step `BF16_FA2 max_diff = 0.0`); `9/9` aligned/odd/unaligned + in-place `vec8` bit-exact; isolated PNG write overhead `36.1 →` **`16.5 ms` (`>2.2×` even writing PNG+PPM!)** (`PNG == PPM` 0 diff); `phase_i` extreme aspects (`512×2048..16×16`) + `20×` multi-seed (`3,627.6 MiB`, **`0.00 MiB` drift**) + `5×` lifecycle (**`0 B` leak**). |
| **I-2** | `10d91ae` | Zero-cuDNN VAE fused `CUBLASLT_EPILOGUE_BIAS`, cached `cuBLASLt` descriptors, deterministic `double` GN32 (`float` 32-px inner flush), `uint4` bitmask apply (`fdit_flux2_vae.cu`, `+352/-128`) | `1024²` warm `415.9 →` **`362.6 ms`** (`-12.8%`), cold `530.0 → 362.1 ms` (`1.46×`), `2×2` tiled `1,021.1 → 888.7 ms`, `4096²` `7×7` tiled `11.59 →` **`10.062 s`** (`590.1 MiB`); **2× fresh-process CLI PNG SHA-256 bit-exact** (`max_diff = 0`, was `59.51 dB` / `228,645` diff px), `PSNR = 54.66 dB` vs `b9a086d`. Integrated `I1+I2+I3` E2E `FLUX.3 NVFP4 1024²` cold-start-to-PNG: **2-pass `2,373.4 → 2,201.4 ms`**, **1-pass `2,467.9 → 2,154.4 ms`** (step 4 **`215.77 ms`!**). |
| **I-4** | `4c8c9f4` | SMEM-staged XOR-swizzled `store_epilogue_u32` reusing dead `smem.epi` (`fdit_int8_gemm.cu`, `+51/-32`) | **`int8_gemm_bf16_fused_kernel`: `STACK:16 → STACK:0 LOCAL:0` across all `8/8`** (**`16/16`** in `fdit_int8_gemm.cu` w/ `wxa8`, `__launch_bounds__(256, 2)` kept, `0` extra SMEM); `30/30` parity (`align16={T,F}`, `res={none,sep,inplace}`, odd `M`, OOB sentinels) **`max_diff = 0.0`**; `4096×3072×3072` `align16=F res=F` **`0.478 → 0.457 ms` (`+4.7%`, `169.3 TOPS`)**, `align16=T res=F` `0.449 ms` (`172.3 TOPS`); `F3 INT8 1024²` E2E **`max_diff = 0.0`**. |
| **I-2c** | `7a6d1f3` | Inverse `24 MiB` L2-resident `im2col` slab + coalesced NHWC `vae_gn32_stats_coalesced_kernel` (`C ∈ {128, 256}`, per-group `sh_s[8][32]`, `+85/-8`) | `1024²` warm `363.1 →` **`320.9 ms`** (`[320.9, 320.9, 320.9]`, `-11.6%`), cold `435.7 → 320.6 ms` (`1.36×`), CLI `--vae-only` `494.2 → 388.3 ms` (`wall 701.9 → 589.7 ms`), `2×2` `890.2 → 791.1 ms`, **`4096²` `7×7` `10.064 → 8.942 s` (sub-9s!)**, **`-24 MiB` VRAM** (`813.0M` @ 1K, **`566.1 MiB = 0.55 GiB`** @ 4K). 2× CLI PNG SHA-256 bit-exact, `PSNR = 59.39 dB`. |
| **I-2d** | `c190369` | Extend coalesced NHWC `vae_gn32_stats_coalesced_kernel` to `C = 512` (`tpr=64`, `shfl_down(1)` even/odd pair, `+18/-5`; `24 MiB` locked `> 14.01 MiB` `run_mid_attn` floor) | **`1024²` warm `321.6 → 315.8 ms`** (`[316.0, 315.4, 315.9]`, **`1.32×` vs Phase G `416.5 ms`, `1.81×` vs PyTorch+cuDNN `570 ms`!**), `2×2` `791.1 →` **`777.8 ms`**, **`4096²` `7×7` `8.953 → 8.818 s`** (**`-2.77 s` / `1.31×` vs Phase G `11.59 s`, `566.1 MiB` `-24 MiB`!**), `4/4` bit-exact (`PSNR = 59.52 dB` vs `7a6d1f3`), `vae` stress `8×` `139.6 MiB` exact (`0 B` leak). |

### 15.2 Zero-cuDNN VAE Progression & `RTX 5060 Ti` (`32 MiB` L2) Slab Scaling Curve

| `im2col` Slab Cap (w/ coalesced GN32) | `1024²` `1×1` warm | `1024²` `scr` | `1024²` `2×2` (`48/10 sync`) | `4096²` `7×7` (`48/10 sync`) | Status |
|---|---:|---:|---:|---:|---|
| `16 MiB` | `332.2 ms` | `805.0 MiB` | `803.7 ms` (`558.1M`) | — | Excess halo/launch overhead |
| `20 MiB` | `329.5 ms` | `809.0 MiB` | `790.9 ms` (`562.1M`) | — | Sub-optimal split |
| **`24 MiB` *(locked `c190369`!)*** | **`315.8 ms`** *(vs `416.5` Ph.G)* | **`813.0 MiB`** | **`777.8 ms`** (`566.1M`) | **`8.818 s`** (`566.1M`) | **Sharp global L2 optimum (`> 14.01M` `mid_attn`)** |
| `32 MiB` | `331.7 ms` | `821.0 MiB` | `803.1 ms` (`574.1M`) | — | Exceeds L2 w/ weights + out |
| `48 MiB` (`10d91ae` / `4c8c9f4`) | `363.1 ms` | `837.0 MiB` | `890.2 ms` (`590.1M`) | `10.064 s` (`590.1M`) | Partial L2 eviction |
| `96 / 160 MiB` *(rejected `I-2b`)* | `396.5 ms` | `973.0 MiB` | `945.6 ms` (`662.1M`) | `10.714 s` (`662.1M`) | Dropped (`+6.2..+9.5%` slower, `+72..136M`) |

- **`A100-SXM4-40GB` (`sm_80`) cross-arch certification:** **`140.31 ms`** @ `1024²` warm (142-tensor synthetic), `diff = 0` bit-exact, **`compute-sanitizer --tool memcheck = 0 errors`**.
- **Empirically rejected / closed waves (disciplined gating, not merged):** `I-2b` (`160/96 MiB` `im2col` + `32 MiB` `lt_ws` dropped after live A/B showed `+6.2..+9.5%` L2-eviction regression & `+72..136 MiB` VRAM); `I-5` (`sage_attn_int8_kernel` `REG:128`, `STACK:8/40` `sm_86` / `8/64` `sm_120` is at hardware 128-reg saturation under `__launch_bounds__(256, 2)` — only remaining non-zero `STACK` kernel across the entire `.so`); `FM_VAE_IM2COL_CAP_MIB` env hook dropped in `I-2d` after sweep caught `cap < 15 MiB` under-allocating `run_mid_attn`'s `14.01 MiB` partition (`rc = -11/-13`).
- **E2E `1024²` cold-start-to-PNG (`I1+I2+I3` baseline):** `2,154.4 ms` (`1-pass`) / `2,201.4 ms` (`2-pass`) before `I-2c/d` (`-47 ms` further VAE reduction in `c190369` → `~2.10 s` effective). Idle post-exit VRAM: **`2 / 16,311 MiB`**.

---

## 16. Phase J: Zero-cuDNN VAE Roofline & DiT/CLI Summary (`a4faaf2 .. 347b892`)

All kernels verified **`STACK:0 LOCAL:0`** across triple-arch **`sm_80 + sm_86 + sm_120`**, `0` warnings, `48/48` `FDIT_API` exports, `12` cubins (`6× sm_86 + 6× sm_120`), `0 B` leak (`stress_test_ferrite_dit.py vae` `8×` lifecycle `139.6 MiB` exact).

### 16.1 Merged Phase J Commits (`master`)
- **`J-1` (`a4faaf2`, `+14/-2`):** L2-adaptive `im2col` slab cap (`cudaGetDevice` + `cudaDevAttrL2CacheSize`, safe fallback to `24 MiB` on error / `l2 <= 0`, zero env vars, always `>= 24 MiB > 14.01 MiB` `run_mid_attn` floor): selects **`24 MiB`** for `< 40 MiB` L2 (`RTX 5060 Ti 32 MiB` → `315.4 ms`, `scr=813.0 MiB`, bit-exact `aca6f8b8bf1dff5f..`) and **`48 MiB`** for `>= 40 MiB` L2 (auto-recovers `140.31 ms` on `A100-40GB` / `RTX PRO 5000` / `H100`).
- **`J-2b` (`a38276b`, `+112/-11`):** Zero-div structured-grid `vae_im2col_3x3_{slab,upsample2x}_struct_kernel` (`blockIdx.z = dy`, `blockIdx.y*256+tid = (ox<<cvsh)|c_idx`, unrolled `k=0..8`, eliminating 6× 64-bit integer divisions per `uint4`, `sm_120 REG:32 STACK:0`) + Windows MSVC-portable `ctz_pow2_i32` (`cvv > 0`, `yblk64 <= 65535` guards) + fast MUFU `__expf` in `silu_f32`:
  - **`1024²` `1×1` warm (`3×`):** `316.5 →` **`304.3 ms`** (`[304.4, 304.2, 304.3]`, **`1.37×` vs Phase G `416.5 ms`**, **`1.87×` vs PyTorch+cuDNN `570 ms`**, ZERO cuDNN!)
  - **`1024²` `1×1` cold (runner) / CLI `--vae-only`:** `407.9 → 305.7 ms` · CLI `dec 401.4 → 391.0 ms` (`wall 656.3 → 596.9 ms`)
  - **`1024²` `2×2` tiled (`48/10 sync`):** `776.5 →` **`750.3–752.8 ms`** (`566.1 MiB` w+scr)
  - **`4096²` `7×7` tiled (`48/10 sync`, `16.78 MP`):** `8.814 →` **`8.541 s`** (**`1.36×` / `-3.05 s` vs Phase G `11.59 s`**, **`566.1 MiB = 0.55 GiB`**, `-24 MiB`!)
  - **Accuracy / determinism:** **`PSNR = ∞ dB` (`max_diff = 0, 0` differing pixels out of `3,145,728`)** vs `a4faaf2` on **BOTH `1×1` AND `2×2` tiled** (identical SHA-256 `c0b23705ca0b6fe2..` / raw `aca6f8b8bf1dff5f..`!).

### 16.2 Rejected Phase J A/B Experiments (`im2col + cuBLASLt` Roofline Proof)

| Probe | Change Tested | Measured Result vs `master` | Verdict / Lesson |
|---|---|---|---|
| **`J-2`** | Dest-driven fused `GN+SiLU+im2col_3x3` (`+72/-5`, `PSNR 60.39 dB`, bit-exact) | `1024²` `315.4 → 352.7 ms` (**`+11.8%` slower**); `4K` `8.802 → 9.987 s` (`+13.5%`) | **Rejected:** `9×` redundant `expf(SiLU)` per pixel outweighs already L2-hot `~2 MiB` `norm_slab`. |
| **`J-3` / `J-3b`** | `J-3`: vec4 fallback `vae_add_bias_bf16` (`+28/-0`); `J-3b`: 36-tile non-overlap Pass-1 (`+18/-14`) | `J-3`: `304.4 vs 304.4 ms` (`0.0 ms`, `EPILOGUE_BIAS` hits 100%); `J-3b`: `36×` Pass-1 + `mode==1` overwrite | **Rejected statically:** `a38276b` already uses **`1` strided proxy tile** (`~140 ms` = `1.6%` of 4K); `L356-360` overwrites `global_mean/var`. |
| **`J-4`** | One-shot `cuBLASLt` top-8 timed autotune (`+70/-6`, `beta==0`, alias/capture guarded) | `1024²` warm **`304.3 vs 304.3 ms` (`0.0 ms` tie)**, cold **`+91.5..129 ms`**; `4K` `8.541 → 8.716 s` (`+0.175 s`) | **Rejected:** CUDA `13.2` heuristic `#0` already hits optimal BF16 `cuBLASLt` tile. |

- **Conclusion:** BF16 `im2col + cuBLASLt` zero-cuDNN VAE has reached its hardware roofline at **`304.3 ms` (`1024²`) / `8.541 s` (`4096²`, `566.1 MiB`)**; breaking substantially below `300 ms` requires an algorithmic shift (implicit-GEMM or Winograd `F(2×2, 3×3)` eliminating `9×` `im2col` DRAM writes).

### 16.3 Phase J DiT/CLI Completions (`735533e .. 347b892`)
- **`J-5` (`735533e`, `+131/-12`, `49/49` `FDIT_API` exports):** Fused GPU-resident Euler step `fdit_euler_step_f32_bf16` (`9/9` kernels `STACK:0 LOCAL:0` across `sm_80/86/120`, raw-byte misalignment guard `rc=716`, `memcpy` strict-aliasing safe, `ExpectedExports=49` in `scripts/build_windows.ps1`). Inter-step Euler overhead dropped **`7.50 → 0.82 ms` (`9.1×`)**, setting a new cold-start-to-PNG E2E record for **`FLUX.3 NVFP4` 1-pass `1024²`: `2.067 s`** (`F3-INT8` PNG `PSNR = ∞ dB`). Cross-arch **`A100-SXM4-40GB` (`1410 MHz` locked):** VAE **`132.62 ms`**, Euler **`79.52 us` (`1,265.8 GB/s`)**, `compute-sanitizer --tool memcheck = 0` errors.
- **`J-6` (`347b892`, `+189/-9` in `cuda/src/fdit_nvfp4.cu`):** Persistent validated `cuBLASLt` NVFP4 algo-index disk cache (`FDIT_NVFP4_LT_V1`, keyed by `(cc, sm_count, cublasLtGetVersion, CUDART_VERSION, M, N, K, flags, n_ret)` + FNV-1a algo signature, `g_disk_mu`-serialized atomic rename w/ Win32 `MoveFileExA`, `want_tune`/`did_tune` guard preventing cache poisoning on small `K < 8192` or aliased `residual == out`, `idx <= INT_MAX`, non-short-circuit `fflush`+`fclose`, `27/27` kernels `STACK:0 LOCAL:0` across `sm_80/86/120`). **`FLUX.2 Klein 9B NVFP4 1024²` (1-pass):** **`STEP 0: 529.6 → 465.2 ms` (`-64.4 ms`)**, steady **`368.5–370.5 ms/step`**; **`FLUX.3 NVFP4` dense `--euler --attn sage`:** `0` unnecessary disk writes and fresh-process **SHA-256 bit-exact** PNG (`2 / 16,311 MiB` idle VRAM).

### 16.4 Phase K (`K-1` + `K-2`: `d44ec6f .. 7bb51d2`)
- **`K-1` (`d44ec6f`, `+38/-30` in `cuda/src/fdit_sage_attn.cu`):** Eliminated all remaining SMEM FP32 `atomicAdd` races in `SOL`/`Sparge` centroid builders (`sage_prep_kv_kernel` per-warp `[4][128]` ascending reduce, `STACK:0`, `sm_86 REG 54→48`; `sage_attn_int8_kernel<true>` aliases dead `smem_raw[16384..20480)` for `[8][128]`, **`0` extra dynamic SMEM**). Fixes `--attn sol` (`cos=0.9232 / max=4.94 → ∞ dB` bit-exact) & `--prog-ramp` (`PSNR 41.3 dB → ∞ dB` bit-exact), slightly faster (`sol_0.5: 1.734 → 1.720 ms`), and unlocks reproducible **`FLUX.2 Klein 9B NVFP4 1024²` 1-pass `--attn sol`: `331.1–335.3 ms/step`** (`-41 ms/st` vs dense, **`2.15×` vs ComfyUI `INT8`**, `STEP 0: 495.7 → 428.9 ms` warm cache, 4-step DiT `1,431.3 ms`, `2×` fresh-proc SHA-256 bit-exact `3cf20f6ed79d150b`).
- **`K-2` (`7bb51d2`, `+357/-2` in `cuda/src/fdit_flux2_vae.cu`):** L2-slab-tiled Lavin & Gray `Winograd F(2×2, 3×3)` (FP32 transforms + strided-batched `cuBLASLt` BF16 `batch=16`, reusing `d_im2col`, **`+0.0 MiB` VRAM**, ZERO cuDNN, `63/63` kernels `STACK:0 LOCAL:0` across triple-arch `sm_80;86;120`). **`1024²` `1×1` warm: `304.6 → 274.3 ms`** (`-30.3 ms`, **`2.08×` vs PyTorch+cuDNN `570 ms`**, **`PSNR = 58.49 dB`**, `max_diff=5`); **`2×2` tiled: `751.7 → 676.0 ms`** (`-75.7 ms`, `PSNR = 58.75 dB`); **`4096²` `7×7`: `8.649 → 7.772 s`** (`-0.877 s`, `566.1 MiB` exact, `PSNR = 58.44 dB`); `stress_test vae` `0 B` leak (`139.6 MiB` exact).
- **Combined `K-1 + K-2` E2E record (`sm_80;86;120`, `18` cubins, `49/49` `FDIT_API`, `0` warnings):** **`FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` cold-start-to-PNG = `2,016.2 ms` (`2.016 s`!)** (`LOAD 477.0` + `DiT 995.5–999.1 ms` [sub-1s 4-step DiT!, step 4 `213.82 ms`] + `VAE load 52.8 / cold dec 296.6 ms` [sub-300ms cold!]), **`3/3` fresh-process PNGs 100% SHA-256 bit-exact** (`d819fd0e66351dc0..`), post-exit VRAM `2 / 16,311 MiB`.

### 16.5 Phase K-2b / K-3 (`722a23e .. 3e9c306`)
- **`K-2b` (`722a23e`, `+213/-194` in `cuda/src/fdit_flux2_vae.cu`):** Row-streamed `bf16x2` (`__nv_bfloat162`) Winograd `F(2×2, 3×3)` transforms + zero-div `ctz_pow2_i32` structured grids; registers slashed `~3×` (`sm_120`: `input 156→56`, `output 86→48`, `filter 96→44`; `sm_86`: `58/48/38`; `sm_80`: `62/48/32`, `63/63` `STACK:0 LOCAL:0`). **`1024²` `1×1` warm: `273.4 → 268.5 ms`** (`[267.7, 268.7, 268.9]`, **`2.12×` vs PyTorch+cuDNN `570 ms`!**), **`2×2`: `673.0 → 662.2 ms`**, **`4096²` `7×7`: `7.641 s` best (`7.674` vs `7.700 s` ABBA tie, `566.1 MiB` exact)**, **`PSNR_vs_K2 = ∞ dB (max_diff = 0)`** across all sizes (`0 B` leak).
- **`K-3` (`3e9c306`, `+367/-10`, `50/50` `FDIT_API` exports):** Fused 1-pass `fdit_adaln_nvfp4_quant_1pass_bf16` w/ optional 2nd modulation span (`scale1/shift1/span0_len`, 1 kernel launch replacing 3 on `FLUX.3` joint blocks at any resolution, `33/33` `STACK:0 LOCAL:0` across `sm_80;86;120`, `ExpectedExports=50`). Cold-L2 kernel: **`2.03×`** (`F3 [4176,3072]`: `0.219→0.108 ms`), **`2.21×`** (`F2 [4224,4096]`: `0.297→0.134 ms`). **`FLUX.2 Klein 9B NVFP4 1024²` 1-pass `--attn sol`: `330.41 → 325.45 ms/step`** (`-4.96 ms/st`, **`2.20×` vs ComfyUI `INT8`!**); **`FLUX.3 NVFP4` 4-step DiT: `993.3 ms`** (**step 4 `210.34 ms`!**), cold VAE **`290.9 ms`**, **resident `DiT+VAE` = `1.26 s` (`2,021.8 ms` cold-start-to-PNG wall incl. ctx init)**, **`3/3` PNGs SHA-256 bit-exact & byte-identical to `4ab7040` (`d819fd0e66351dc0..`, `max_diff = 0.0`!)**.

### 16.6 Phase K-5 / K-4b (`317801f .. 3282656`)
- **`K-5` (`317801f`, `+67/-14` in `cuda/src/fdit_flux3_ops.cu`):** Eliminated the final 4 global FP32 `atomicAdd`s in `fdit_fbc_delta_l1_bf16` via a static 8-slot × 512-block `.bss` ring (`32 KiB`, zero `cudaMalloc`, drops `cudaMemsetAsync`) + 32-lane warp ascending `double` reduction (`60/60` kernels `STACK:0 LOCAL:0`). **`grep -rn "atomicAdd(" cuda/src/` = `0` matches library-wide!** `7/7` shapes `10×` poisoned-output bit-exact (`rel_err <= 4.37e-8`), `CUDAGraph` bit-exact, `1.0060×` latency (`0.2396→0.2411 ms` @ `16.78M`).
- **`K-4b` (`3282656`, `+272/-2` in `cuda/src/fdit_flux2_vae.cu`):** Custom `mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + 2-stage `cp.async.cg.16` XOR-swizzled (`32 KiB` SMEM) BF16 Implicit-GEMM `3×3` conv (`66/66` `STACK:0 LOCAL:0`, `sm_80/86 REG:120`, `sm_120 REG:128`, `PSNR = 59.45 dB max=3` vs `im2col`, **`-21.3 ms` vs `im2col+cuBLASLt`** `304.6→283.3 ms`) with dynamic `FDIT_VAE_CONV_MODE=auto|igemm|wino|im2col`. On `RTX 5060 Ti` (measured **`50.4 TFLOPS`** BF16-f32 TC peak), empirical 7-mode cutoff sweep confirmed `auto` (`IGEMM` on BW-bound `128→128` `up0_res`, `Winograd F(2×2,3×3)` on math-bound `>= 256`) is the global optimum: **`1024²` `1×1` warm `266.9 → 265.1 ms`** (`-39.4 ms` vs `im2col`, **`2.15×` vs PyTorch+cuDNN**, `PSNR = 58.61 dB`), **`2×2` tiled `661.9 → 654.7 ms` (`-7.2 ms`, `PSNR = 58.85 dB`)**, **`4096²` `7×7` `7.580 → 7.416 s` (`-0.165 s`, `-4.17 s / 1.56×` vs Ph.G, `566.1 MiB` exact!)**, `2×` fresh CLI PNG bit-exact (`6dd5f78a74b4e597`), `0 B` leak.

### 16.7 Phase K-6: 9-Batch Sparse Upsample-2× + Winograd (`0d3e083`) — **SUB-2.0s COLD-START-TO-PNG!**
- **`K-6` (`0d3e083`, `+300/-2` in `cuda/src/fdit_flux2_vae.cu`):** Exact algebraic sparsity in `2×` nearest-upsample + Lavin & Gray `F(2×2, 3×3)` (since `row1==row2` and `col1==col2`, `d2-d1 == 0` eliminates 7 of 16 Winograd batches; absorbing `2×` into `G_u` yields exact `{-1, 0, +1}` integer-only `3×3` matrices, verified `max_err = 3.553e-15` incl. borders): **`4.0×` fewer FLOPs (`2.79 → 0.70 TFLOP`)**, 9 source loads instead of 16, `[9, P, C]` scratch (`-44%`, `+0.0 MiB` VRAM, distinct `run_gemm` cache-key bit5 `32`), all 3 `vae_wino23_up_*` kernels `REG = 32..40`, **`75/75` `STACK:0 LOCAL:0`** across `sm_80;86;120` (`FDIT_VAE_CONV_MODE=im2col` exact `aca6f8b8bf1d`).
- **`RTX 5060 Ti` verified numbers:** **`1024²` `1×1` warm: `264.2 → 228.8 ms`** (`[228.5, 228.9, 228.9]`, **`-35.4 ms`, `1.82×` vs Ph.G `416.5 ms`, `2.49×` vs PyTorch+cuDNN `570 ms` — ZERO cuDNN!**), **`PSNR_im2col = 58.01 dB (max=5)`** · **`2×2` tiled: `654.7 → 553.4 ms` (`-101.3 ms / 1.183×`, `PSNR = 58.27 dB`)** · **`4096²` `7×7` (`16.78 MP`): `7.494 → 6.291 s` (`-1.203 s / 1.191×`, `-5.30 s / 1.84×` vs Ph.G, `566.1 MiB` exact!)** · `stress_test vae` `0 B` leak (`139.6 MiB` exact).
- **ALL-TIME `FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` E2E RECORD (`3/3` consecutive fresh procs SUB-2.000s!):** `1,999.3 / 1,998.7 /` **`1,991.1 ms` (`1.991 s` cold-start-to-PNG!)** (`LOAD 478.0`, `DiT 993.4–997.2 ms`, cold VAE **`253.8–255.4 ms`**, **resident `DiT + warm VAE = 1.22 s`!**), **`3/3` PNGs 100% SHA-256 bit-exact** (`a0788dc69e48a8b5`), `2 / 16,311 MiB` idle VRAM.
- **Locked `1410 MHz` `A100-SXM4-40GB` (`sm_80`, `312 TFLOPS`) certification of `b4605f7` (`K-5 + K-4b + K-6`) — SUB-100ms ZERO-cuDNN VAE + `12/12` UNFILTERED TRIPLE-SANITIZER CLEAN:**
  - `auto` hybrid `1024²` VAE: **`96.81 ms` min / `97.01 ms` med** (`stats.decode_ms 96.78 ms`, **`-19.34 ms / -16.65%`** vs `K-2b` `116.15 ms`, **`1.44×`** vs `im2col` `139.30 ms`, beating both pure `wino 104.08 ms` and pure `igemm 105.74 ms`!, exact `48.00 MiB` L2 slab, `5× r1_vs_r2_nz = 0`, `PSNR 47.06 dB` synth Xavier).
  - `K-5` deterministic FBC delta-L1: **`60.641 us`** (**`1,245.0 GB/s = 80.1%` HBM2e peak**), `12×` poisoned `out_nz = 0`, single-ULP FP64 match.
  - **`12/12` unfiltered `compute-sanitizer` (`memcheck` / `synccheck` / `racecheck`, `--error-exitcode 99`):** `fbc_k5`, `vae_auto`, `vae_wino`, `vae_igemm` ALL **`0 errors / 0 hazards`**.

### 16.8 Phase K-7: Warp Split-K BF16 TC Direct `conv_out` & On-GPU `rgb8` Pack (`0e0a382`) — **`219.1 ms` `1K` / `1.969 s` E2E!**
- **`K-7` (`0e0a382`, `+202/-10` in `cuda/src/fdit_flux2_vae.cu`):** Replaces `conv_out` (`128→3`) `im2col` + skinny `N=8` GEMM with direct fused `GN+SiLU + 3×3 conv` warp split-K BF16 Tensor Core kernel (`vae_conv_out_3x3_direct_kernel`, reusing `ig_mma_m16n8k16_bf16`, `8` warps × `16` ch/warp, `18` preloaded weight regs, **0 B `sW` SMEM**, `DR=32` sliding rows, 3-slot bank-conflict-free `sIn[3][8][18][9]` ring, race-free 2-barrier double-buffered `sRed[2][8][16][3]`, `19,648 B` SMEM, BF16 round before `bias3` matching `pad8` 1:1) **+** single-tile `!multi_tile` on-GPU `rgb8` pack reusing `d_rgb_tile` (**`+0.0 MiB` VRAM**, `12→3 MiB` D2H, drops `h_rgb_tile` alloc & CPU `nearbyintf` loop; `vae_conv_out_rgb_u8_kernel` keeps `FDIT_VAE_CONV_MODE=im2col` golden `aca6f8b8bf1dff5f` 100% bit-exact!). Triple-arch `sm_80;86;120`: `0` warnings, **`50/50` `FDIT_API`**, **`81/81` `STACK:0 LOCAL:0`**, `sm_80/86 REG:64`, **`sm_120 REG:54`**, **`LDG.E.U8=0 LDG.E.128=3 HMMA.16816=9`**, `0` `atomicAdd(` library-wide.
- **`RTX 5060 Ti` verified numbers:** **`1024²` `1×1` warm: `229.1 → 219.8 ms`** (`219.2 ms` `[219.1, 219.2, 219.2]` gate, **`-9.3..-9.6 ms`, `2.59–2.60×` vs PyTorch+cuDNN `570 ms`!**; even pure `im2col` `304.8→299.7 ms`), **`PSNR_im2col = 58.01 dB (m=5)`**, **`PSNR_vs_K6 = 88.70 dB (m=1, 276/3,145,728 ch)`** · **`2×2` tiled: `553.9 → 543.4 ms` (`-10.6 ms`, `PSNR_im=58.27`, `PSNR_K6=88.93 dB`)** · **`4096²` `7×7`: `6.285 → 6.173 s` (`-111.9 ms`, `1.88×` vs Ph.G, `566.1 MiB` exact, `PSNR_K6=88.92 dB`)** · odd/non-sq `4/4` PASS (`max<=1`) · `stress_test vae` PASS (`139.6 MiB`, `0 B` leak).
- **NEW ALL-TIME `FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` E2E RECORD:** **`1,968.9 ms` (`1.969 s` cold-start-to-PNG!)** (`1,987.4` 2nd warm; `LOAD 480.2–483.2`, **`DiT 980.4–983.1 ms`**, **sub-240 ms cold VAE `238.9 / 239.5 / 239.7 ms`** vs `K-6` `250.3 ms`, **resident `DiT + warm VAE = 1.200 s`!**), **`3/3` PNGs 100% SHA-256 bit-exact** (`409b79a3e8a94e49..`, **`PSNR_vs_K6 = 88.73 dB max=1`**, `274/3,145,728` ch), idle VRAM `2 / 16,311 MiB`.
- **Locked `1410 MHz` `A100-SXM4-40GB` (`sm_80`) certification (`bafd966` / `0e0a382`):** **`78.01 ms` min** (`77.99 ms` `stats`, **`-18.80 ms / -19.42%`** vs `K-6` `96.81 ms`, **`1.70×`** vs `132.62 ms`; `wino 84.86`, `igemm 86.69`, `im2col 124.91`; `48.00 MiB` exact slab; `sm_80` SASS `LDG.E.U8=0 LDG.E.128=3 HMMA=9`; **`12/12` full unfiltered triple-sanitizer `0 errors / 0 hazards`**).

### 16.9 Phase K-8: Strided-Batched `cuBLASLt` Heuristic Autotune & `norm_slab | M` Aliasing (`7671768`) — **`173.6 ms` `auto` / `167.6 ms` `wino` (`3.40×` PyTorch+cuDNN!), SUB-5.0s `4096²`, `∞ dB` BIT-EXACT!**
- **Profiling discovery (`K-7` `218.8 ms` `1K` / `6.15 s` `4K`):** `4K` was `95.2%` GPU `decode_tile` (`5.855 s`), and on `sm_120` CUDA 13.2, `cuBLASLt` strided-batched heuristics (`batch=16` & `batch=9`, `117.65 ms` = `54%` of `1K` VAE!) returned `heur[0] = id=21 tile=11 stg=13` (**`25.9–28.5 TFLOPS`**) while `heur[1] = id=21 tile=15 stg=12` hits **`41.9–47.7 TFLOPS`** (`93%` dense peak, **`1.58×–1.71×` faster**, `ws=0 KB`, `max_diff=0.00000` bit-exact!).
- **`K-8` (`7671768`, `+76/-23` in `cuda/src/fdit_flux2_vae.cu`):** (1) Self-adapting `batch > 1` micro-benchmark autotune (up to `8` valid heuristic candidates, `1` warmup + `2` timed runs, deterministic `3%` hysteresis, `cudaStreamIsCapturing`-safe, `FDIT_VAE_LT_NO_TUNE=1` escape hatch, `batch==1` untouched, cached in existing `VaeCachedAlgo` slot; zero hardcoded tile IDs); (2) Zero-VRAM `[U][V][shared(norm_slab | M)]` layout in `run_conv3x3_winograd23` (`norm_slab` dead before `run_gemm(V,U,M)` writes `M`, expanding `th_chunk` `+20–33%`, `-4.0 ms` alone on `2×2`). Triple-arch `sm_80;86;120`: `0` warnings, `50/50` `FDIT_API`, `81/81` `STACK:0 LOCAL:0`, `0` `atomicAdd(`, `+0.0 MiB` VRAM.
- **`RTX 5060 Ti` verified numbers (`∞ dB` bit-exact vs `K-7` `auto`!):**
  - **`1024²` `1×1` warm:** **`219.2 → 173.6 ms`** `auto` (`[173.5, 173.7, 173.7]`, cold `179.5 ms`, **`-45.5 ms`, `1.262×`, `3.28×` vs PyTorch+cuDNN `570 ms`**, `PSNR_K7 = ∞ dB max=0`, `PSNR_im = 58.01 dB`) · **`168.0 ms`** `wino` (**`167.6 ms` best**, cold `174.0 ms`, **`-51.1 ms`, `3.40×` vs PyTorch+cuDNN!**, `PSNR_im = 57.94 dB max=4`) · `im2col` golden **`aca6f8b8bf1dff5f`** exact.
  - **`1024²` `2×2` `sync_gn=1`:** **`543.2 → 430.0 ms`** `auto` (**`-113.1 ms`, `1.263×`**, `PSNR_K7 = ∞ dB`) · **`417.1 ms`** `wino` (`-126.1 ms`).
  - **`4096²` `7×7` (`16.78 MP`, `566.1 MiB` exact!):** **`6.150 → 4.902 s`** `auto` (`cold 4.941 s`, **`-1.248 s`, `1.255×`, `2.36×` vs Ph.G `11.59 s`**, **`0 / 50,331,648` diff ch = `∞ dB`**, `39f3656c59b55d01`) · **`4.800 s`** (`4.799 s` best) `wino` (**`-1.350 s`, `2.41×` vs Ph.G!**, `62.08 dB max=1`).
  - **NEW ALL-TIME `FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` E2E RECORD:** **`1,954.6 ms`** `auto` (`1,955.9/1,954.6/1,973.6`, **cold VAE `205.4–207.2 ms`, `-33.5 ms`**, **3/3 byte-identical PNG to `K-7` `409b79a3e8a94e49..`!**) · **`1,950.6 ms`** `wino` (**`1.951 s`**, **cold VAE `201.3–202.2 ms`**, **resident `DiT + warm VAE = 1.15 s`!**) · `4/4` odd shapes `∞ dB (max=0)` · `5×` fresh handles exact (`ead7ec2689055828`) · `stress_test vae` PASS (`139.6 MiB`, `0 B` leak) · idle VRAM `2 / 16,311 MiB`.
- **Locked `1410 MHz` `A100-SXM4-40GB` (`sm_80`) certification (`a026625` / `7671768`):** **`76.64 ms`** (**`1.73×`** vs `132.62 ms`; **`auto` beats `wino` by `-7.52 ms` on `sm_80`** vs `wino` beating `auto` by `-5.7 ms` on `sm_120`, validating hybrid `auto` `128→128 IGEMM` + `FDIT_VAE_CONV_MODE`!).
- **Ruled-out `K-9b` (`0bf39b69`, NOT merged):** Fused 1-pass `uint4` SMEM `GN+SiLU + wino23_input` (`NT=7/NX=16/C=128/SLIDE=4`, `silu_fast_f32` `__fdividef` exact on `65,533/65,536` BF16 values, `84/84 STACK:0`, `LDG.E.U8=0 LDG.E.128=4`, `PSNR_K8 = ∞ dB max=0 nz=0`) regressed E2E **`+4.1 ms` `auto` (`173.4→177.5 ms`) / `+6.9 ms` `wino` (`167.8→174.7 ms`)** on `RTX 5060 Ti` because the 2-half `STG.E.32` spill-avoidance loop still hit `sm_120 REG:126` (`33%` occupancy) with `1.143×` horizontal halo, while `K-8`'s `[U][V][shared(norm_slab|M)]` already keeps `norm_slab` L2-resident with zero `th_chunk` penalty. Discarded cleanly.

### 16.10 Phase K-10: Per-Arch `auto` + `4K` Overlap + `WeightArena` + Slice-by-8 PNG (`e01bcd6 .. 660bde2`) — **SUB-1.90s COLD-START-TO-PNG (`1.897 s`!), `166.0 ms` `1K` (`3.43×`!), `4.582 s` `4K`, `-156 MiB` VRAM!**
- **`K-10a` (`e01bcd6`, `+213/-29` in `cuda/src/fdit_flux2_vae.cu`):** (1) Per-instance CC-aware `auto` `128→128` routing (`cc_major >= 12` → `Winograd`, `cc_major < 12` → keeps `IGEMM` **`76.64 ms` on `A100`!**; `FDIT_VAE_CONV_MODE` preserved); (2) `4K` `multi_tile` double-buffered pinned D2H (`d2h_stream`) + FIFO single-thread overlapped CPU Hann blend (`std::atomic<bool>` error, locked `stop`, idempotent `guard.finish()` join before finalize, `cudaStreamWaitEvent` before `conv_out`, `+0.0 MiB` GPU VRAM!) + `calloc` zero-init + 4-thread parallel `f_to_u8`; (3) Zero-copy `nin_shortcut` direct writes for disjoint tail chunks (`p0 > 0, cp <= p0`). **`RTX 5060 Ti` (`∞ dB max=0` vs `K-8 wino` across ALL sizes!):** **`1024²` `1×1` warm `166.2 ms` (`166.0 ms` best, `3.43×` vs PyTorch+cuDNN `570 ms`!)** · **`2×2` `407.0 ms` fresh / `409.6 ms` (`-23.0 ms` vs `K-8 auto`)** · **`4096²` `7×7` `4,581.5 ms` (`4.582 s` fresh @ `566.1 MiB` exact!, `-320.2 ms` vs `K-8 auto`, `-189.4 ms` vs `wino`, `2.53×` vs Ph.G `11.59 s`!, `0 / 50,331,648` diff bytes)** · `im2col` golden `aca6f8b8bf1dff5f` (`297.8 ms`).
- **`K-10b` (`9227d85`, `+133/-15` in `cuda/src/fdit_flux3_engine.cpp`):** First-fit multi-slab 256B-aligned **`WeightArena`** (`256 MiB` slabs, `64 MiB` when streaming, `total_hint` cap, OOM exact-size fallback, `SIZE_MAX - 255` guard) + async H2D `upload_stream` (strict `[mf_lo, mf_hi)` lifetime check, `MappedFile` outside `try`, drained in `~FditFlux3Engine()` & destroyed on return, `FDIT_NO_WEIGHT_ARENA=1` escape hatch). **`FLUX.3`:** `LOAD 481.0 → 453.0–453.5 ms (-28 ms!)`, `destroy 15.4 → 9.3–10.8 ms (-5..6 ms!)`, **real GPU VRAM `3,833.6 → 3,677.6 MiB (-156.0 MiB!!)`**, `0 B` leak across `ARENA`, `NOARENA`, & `3× FDIT_STREAM_BLOCKS=1`. **`FLUX.2 Klein 9B`:** warm `LOAD 859.0 → 843.3 ms (-15.7 ms)`, **`STEP 1 = 322.93 ms` (`2.22×` ComfyUI `INT8`!)**, VRAM `6,541.6 MiB` (`+6.0 MiB`).
- **`K-10c` (`660bde2`, `+44/-11` in `cuda/tests/test_flux3_engine.cpp`):** Sarwate slice-by-8 IEEE CRC-32 PNG writer (100% RFC-2083 byte-identical on `1K` & odd `272×368`, `png = 3.7–3.8 ms`), uninitialized `std::unique_ptr<uint8_t[]>` RGB buffer, and `[TIMING] dit_free/vae_free/png` breakdown line.
- **COMBINED `K-10` ALL-TIME `FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` E2E RECORD (`3×` fresh procs, `81/81` VAE `STACK:0`, `50/50` `FDIT_API`, `18` cubins, `0` warnings, `0` `atomicAdd(`):** **`1,940.8 / 1,911.1 / 1,897.3 ms` (`1.897 s` SUB-1.90s COLD-START-TO-PNG!!)** (`LOAD 453.0`, `DiT 994.8`, **sub-200ms COLD VAE `197.9 / 198.5 ms`!**, `dit_free 10.8`, `vae_free 3.6`, `png 3.7 ms`, **resident `DiT + warm VAE = 1.16 s`!**), **`3/3` PNGs 100% bit-exact** (`7c1770d14a12414a..`), `stress_test vae` PASS (`139.6 MiB`, `0 B` leak), idle VRAM `2 / 16,311 MiB`.
- *(Ruled-out `K-10d` `0256a1a2`, NOT merged: 2D `nvfp4` absmax + hoisted `inv_ts6` + `__fdividef` yielded `0.0 ms` steady-step gain [`211.33 vs 211.42 ms` — quant already saturated at `415 GB/s` DRAM peak] while cascading 1-ULP FP4 scale flips to `PSNR=28.08 dB`.)*

### 16.11 Phases K-11 + K-12 + K-13a/b: Fast VAE Load + Overlapped `cuBLASLt` Warmup + `FDIT_VAE_LT_V1` + Bit-Exact SOL Barrier Elimination (`0e8c100 .. 003d9b6`) — **`1.809 s` COLD-START-TO-PNG, `914.6 ms` 4-Step `FLUX.3`, `314.67 ms/st` `FLUX.2 9B` (`2.28×`!), 100% BIT-EXACT!**
All 6 commits verified triple-arch **`sm_80;86;120`**: `0` user warnings, **`50/50` `FDIT_API` exports**, **`18` cubins**, **`237/237` kernels clean** (`0 LOCAL` everywhere; `231` helpers/VAE/ops/NVFP4/INT8/FWHT `STACK:0`, `6` `sage_attn_int8_kernel` within baseline `<= 16/64`), **`0` `atomicAdd(` library-wide**, **`0` `__builtin_*`**, idle VRAM **`2 / 16,311 MiB`**.
- **`K-11a` (`0e8c100`, `+193/-43` in `cuda/src/fdit_flux2_vae.cu`):** 2-phase deferred reservation `VaeBlobPacker` (`1` uninit host blob + `1` `cudaMalloc` + `1` `cudaMemcpy` + `1` `cudaFree`, replacing `~150` pairs & `199 MB` `read_as_f32` alloc) + single 8-thread worker pool doing direct-from-`mmap` sequential `F32`/`BF16` `OIHW→OHWI` transpose (`F16` fallback, `off > SIZE_MAX - nb` & `total_bytes > SIZE_MAX - kAlign` guards, worker `try/catch`) + `mid.attn_1` `k0==0` direct `d_o_acc` write (skips `cudaMemsetAsync` + `accum`) + vectorized `float4` `vae_attn_accum_kernel` (`4×` smaller grid, `D > 0` guard). **`VAE load 52.6–56.2 → 29.1–30.8 ms (-21.8..-25.0 ms, 1.8× faster!)`**, `free 3.8–4.0 → 2.6–2.8 ms`, **real VAE GPU VRAM `1,081.6 → 1,053.6 MiB (-28.0 MiB!)`**, `∞ dB (max=0, nz=0)` across `1K`/`2×2`/`4K` & exact `im2col aca6f8b8bf1dff5f`.
- **`K-11b` (`a5f63b8`, `+12/-0` in `cuda/include/fdit_safetensors.hpp`):** POSIX best-effort `posix_fadvise(POSIX_FADV_SEQUENTIAL)` + `madvise(MADV_SEQUENTIAL)` matching Win32 `FILE_FLAG_SEQUENTIAL_SCAN`, plus bounded `out_map.reserve(clamp(hdr_len/96, 64, 16384))` preserving `#282 P1-2` untrusted-header safety.
- **`K-12d` (`911cff5`, `+47/-0` in `cuda/src/fdit_flux3_engine.cpp`):** Sub-stage profiling exposed **`66.6–75.1 ms`** lazy `libcublasLt` BF16 cubin init on the very first `fdit_bf16_gemm_bf16` call (vs `0.0 ms` on call 2!). Added one-time per-device (`std::atomic<uint64_t>` `fetch_or` bitmask, `dev_id < 64`) dummy `1×16×16` BF16 warmup on `std::thread lt_warmup_thread` (reusing `eng->lt_ws`, `+0` allocs, joined FIRST in `~FditFlux3Engine()` & on happy path, `FDIT_NO_LT_WARMUP=1` escape hatch), overlapped 100% behind the `454 ms` / `844 ms` OCuLink PCIe 4.0 x4 (`7.06 GB/s` saturated!) weight DMA. **`FLUX.3` `EULER 1/4: ~339 → 266.59 ms` (`DIT TOTAL 994.8 → 929.9 ms, -64.9 ms!`)**, **`FLUX.2 Klein 9B` `STEP 0: 453.32 → 381.69 ms (-71.63 ms!)`**, `LOAD` delta `+0 ms`, `0 B` leak (`2×` lifecycle).
- **`K-12b` (`ecc6c16`, `+168/-89` in `cuda/tests/test_flux3_engine.cpp`):** Zero-copy single-pass DEFLATE assembly (`unique_ptr<uint8_t[]>`, back-patched 5B stored-block headers, overflow-guarded) + 8-byte weighted branch-free NMAX-chunked Adler-32 (`1K png 3.8–6.3 → 2.9–3.3 ms`, `4K 48 MiB png 55.8 → 51.5 ms`) + RAII `JoinGuard` `std::thread` overlapping pure-host `noise_bin`/`txt_bin`/`dump_dir`/`fill_gaussian_bf16` & Euler `x_f32` conversion with CUDA ctx init + `fdit_flux3_create` (`1K`, odd `272×368`, and `4K` PNGs 100% byte-identical).
- **`K-13a` (`3e74dc9`, `+205/-28` in `cuda/src/fdit_flux2_vae.cu`):** Persistent validated `batch > 1` strided-batched `cuBLASLt` algo-index disk + process-wide in-memory cache (**`FDIT_VAE_LT_V1`**, mirroring `J-6` safety: `(cc_maj, cc_min, sm_count, cublasLtGetVersion, CUDART_VERSION, batch, M, N, K, flags, n_ret)` + FNV-1a `algo_sig`, `g_vae_disk_mu`, 1 `fopen` per path change, `4096`-line cap, `idx <= INT_MAX`, `did_tune`-only atomic temp+rename, Win32 `MoveFileExA`, `FDIT_VAE_ALGO_CACHE=0|off|<path>`, corrupt-cache resilient). Fresh-proc cold VAE decode **`203.0 → 193.3–195.5 ms (-7.5..-9.7 ms)`**; in-proc `1K_1x1` cold **`166.8 ms` vs `166.7 ms` warm (`0.1 ms` cold tax!)**.
- **`K-13b` (`003d9b6`, `+105/-43` in `cuda/src/fdit_sage_attn.cu`):** Replaced sequential `4`-warp SOL prologue + redundant main-loop `k_summary` dot products (**`~276` `__syncthreads()` barriers/CTA!**) with parallel `8`-warp exact 4-strip dot (`p0+p1+p2+p3`, **1 barrier**!) + SMEM `s_pscore[512]` (`kSmemSolBytes 25,888 → 27,968 B`, `<< 48 KiB`, keeps 2 CTAs/SM!) + strict ascending `s_pscore[0..n_kt-1]` sum (`N > 32,768` fallback intact), plus vectorized `uint2` `LDG.E.64` `sage_k_mean_parallel_kernel` (`4` chunks/CTA, per-element `isfinite`, **`LDG.E.U8=0 LDG.E.64=14`**), `float4` `sage_k_mean_reduce_kernel`, and `.L2::128B` hint on `cp_async_cg_16`. **`FLUX.3` 4-step `DIT TOTAL -15.0 ms` (`996.2→981.2 ms` isolated), `F3_SOL_PSNR = ∞ dB (max_diff=0, nz=0)`, `K13B_DENSE_BIT_EXACT = PASS`, `FLUX.2 Klein 9B` steady `-7.25..-8.26 ms/step`!**
- **COMBINED `003d9b6` ALL-TIME RECORDS (`RTX 5060 Ti`, `100.000%` BIT-EXACT VS `K-10`!):**
  - **`FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` cold-start-to-PNG (`3×` fresh procs):** `1,817.3 / 1,826.5 /` **`1,808.5 ms` (`1.809 s`, `-88.8 ms` vs `K-10 1.897 s`, `-182.6 ms` vs `K-6 1.991 s`!)** · **`DIT TOTAL = 914.6 ms` (`[915.5, 915.3, 914.6]`, `-80.2 ms`!)** · `VAE load = 29.1–30.7 ms` (`-25 ms`, `-28 MiB` VRAM!) · `cold VAE dec = 193.3 ms` · `vae_free = 2.6 ms` · `png = 2.9 ms` · **resident `DiT + warm VAE = 1.081 s`!** · **`3/3` PNGs 100% byte-identical to `K-10` (`7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`)!**
  - **`FLUX.2 Klein 9B NVFP4 1024²` 1-pass `--attn sol` (`tau=0.5`):** `txt=128` steady **`314.67 ms/step`** (`-8.26 ms/st` vs `K-10 322.93`, **`2.28×` vs ComfyUI `INT8`!**) · `txt=512` steady **`341.61 ms/step`** (`-7.39 ms/st`), `STEP 0` **`381.69 ms`** (`-71.63 ms`!).
  - **VAE exact parity:** `im2col` `298.1 ms` (`aca6f8b8bf1dff5f`), `1K_1x1` cold `166.8` / warm **`166.7 ms`** (`576d62131fca2010`), `1K_2x2` **`408.9 ms`** (`6e7f78a8fe7c09a1`), `4K_7x7` **`4.600 s`** @ `566.1 MiB` (`51a8b272fe1e6034`, `0` diff bytes), `stress_test vae` PASS in `1.30s` (`139.6 MiB exact, 0 B leak`).
- **Hardware Roofline Proofs & Ruled-Out `K-11c` (`0fc1c763`, NOT merged):**
  - `K-11c` (`fdit_flux3_ops.cu` `+196/-43` 2D no-div grids): discarded (`+0.6..+2.4 ms` tie/slowdown — `qknorm_rope` is already **`415 GB/s` = `92.6%` DRAM peak**, `gated_res` is **`496 GB/s`** L2-assisted, `transpose_2d` is `0.07 ms/step`, plus Cold-Eyes caught uncoalesced `out[c*rows+r]` store in tile transpose).
  - **NVFP4 `cuBLASLt` probe (`heur[0..31]`):** All `FLUX.3` & `FLUX.2 9B` shapes already run at **`319–370 TOPS`** (`79–92%` of Blackwell `403 TOPS` peak; only `F2_dbl_gu` `4096×24576×4096` had `-0.104 ms` on `heur[4]`).
  - **Custom fused INT8 IMMA (`fdit_int8_gemm.cu`) probe:** Hits **`175.3–182.3 TOPS`** (`87–90.4%` of `201.6 TOPS` peak **including fused FP32 dequant + BF16 epilogue**) vs raw `cuBLASLt INT8→INT32` `179–192 TOPS` (excl. dequant).
  - **PCIe weight load:** Host OCuLink link is `16.0 GT/s × 4` (PCIe 4.0 x4, `8.0 GB/s` raw); `3,049 MiB / 0.453 s =` **`7.06 GB/s`** = **~100% PCIe 4.0 x4 payload saturation**.

### 16.12 Phase K-14: Zero-SMEM Staggered `K/V` Overlap & Overlapped `BF16→F32` `cuBLASLt` Warmup (`6026f8a .. c818ead`) — **`1.768 s` COLD-START-TO-PNG (`3/3` SUB-1.781s!), `233/237` `STACK:0`, BIT-EXACT ACROSS 9 COMMITS!**
- **`K-14a` (`6026f8a`, `+170/-36` in `cuda/src/fdit_sage_attn.cu`):** Split `sage_compute_tile` into `sage_compute_qk_softmax` (touches `s_k`/`s_ksc` only) & `sage_compute_pv` (touches `s_v`/`p_reg` only) and staggered `issue_k` (`8 KiB`) / `issue_v` (`16 KiB`) in `sage_attn_int8_kernel<true>` (SOL/Sparge, `n_kt <= 512` fast path + untouched `n_kt > 512` fallback): streams `V(e_i)` behind `QK^T+softmax(e_i)` and prefetches `K(e_{i+1})` behind `PV(e_i)` + intervening skipped `v_summary` tiles using **the exact same 2 `__syncthreads()`/tile & `+0 B` SMEM (`27,968 B`, 2 CTAs/SM!)**. Eliminated **100% of `STACK` spills on `sm_80` (`16→0`) & `sm_86` (`8→0`)** (`233/237` kernels `STACK:0`, `237/237` `LOCAL:0` library-wide!). Isolated A/B: `FLUX.3` `DIT TOTAL 917.7→913.8 ms (-3.9 ms)` / `917.0→915.2 ms (-1.8 ms)`, `FLUX.2 9B` `-0.35 ms/st`, **`cmp` 100% bit-exact across dense, SOL, & Sparge!**
- **`K-14b` (`7b456e5`, `+102/-5` in `cuda/src/fdit_flux3_engine.cpp`):** Profiling pinpointed the remaining `26 ms` fresh-proc cold VAE decode gap (`193.3` vs `166.2 ms`) to lazy `cuBLASLt` **`BF16×BF16→F32` (`30.77 ms`) + `EPILOGUE_BIAS` (`2.29 ms`)** cubin loading. Extended `lt_warmup_thread` (non-overlapping zeroed slices inside existing `eng->lt_ws`, `+0 B` VRAM, `+0 ms LOAD`, `BIAS_DATA_TYPE=CUDA_R_16BF`, unconditional `cudaStreamSynchronize` before `cudaStreamDestroy`, `FDIT_NO_LT_WARMUP=1`). **`FLUX.3` cold VAE decode `197.7 → 171.7 ms (-26.0 ms!)`**, isolated **`E2E 1,821.5 → 1,787.2 ms (-34.3 ms!)`**, `0 B` leak (`2×` lifecycle).
- **`K-14c` (`c818ead`, `+118/-0` in `cuda/src/fdit_flux2_vae.cu`):** Matching one-time per-device (`std::atomic<uint64_t>` `fetch_or` bitmask, `cudaSetDevice(dev)`, `cudaMemsetAsync` zero-init, `cudaStreamSynchronize(wst)` before destroy, joined FIRST in `~FditFlux2Vae()` & on happy path, `FDIT_NO_LT_WARMUP=1`) overlapped `cuBLASLt` warmup inside `fdit_flux2_vae_create` reusing `vae->lt_ws` (`+0.0 MiB` VRAM). **Standalone `--vae-only` fresh-proc cold decode `249.9–284.2 → 169.1–169.7 ms (-81..-115 ms!)`, total cold E2E `423.8–469.4 → 412.1 ms` (`0.412 s`!)**; `im2col` cold `387.5 → 301.2 ms`.
- **COMBINED `c818ead` ALL-TIME RECORDS (`RTX 5060 Ti`, triple-arch `sm_80;86;120`, `0` warn, `50/50` `FDIT_API`, `18` cubins, `233/237` `STACK:0`, `0` `atomicAdd(`):**
  - **`FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` cold-start-to-PNG (`3/3` consecutive fresh procs SUB-1.781s!!):** **`1,768.1 ms` (`1.768 s`!)** / `1,780.4` / `1,775.8 ms` (**`-129.2 ms`** vs `K-10 1.897 s`, **`-223.0 ms`** vs `K-6 1.991 s`, **`-386.3 ms`** vs Ph.I `2.154 s`!) · `LOAD 454.7–455.0 ms` · `DIT 915.5–918.0 ms` · `VAE load 29.9–30.0 ms` · **`cold VAE dec 172.5 ms`** · `dit_free 10.7` · `vae_free 2.6` · `png 2.9 ms` · **`3/3` PNGs 100% byte-identical across 9 consecutive commits (`7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`)!**
  - **`FLUX.2 Klein 9B NVFP4 1024²` (`--attn sol --sol-tau 0.5`):** `txt=128` **`STEP 0 = 349.74 ms` (sub-350ms!)**, steady `315.51 ms/st` (`LOAD 844.1 ms`, `6,543.6 MiB`) · `txt=512` **`STEP 0 = 374.09 ms` (`-79.2 ms` vs `453.32`!)**, steady `342.38 ms/st` (`LOAD 843.6 ms`, `6,599.6 MiB`).
  - **VAE exact SHAs & leak test:** `im2col aca6f8b8bf1dff5f`, `1K_1x1 576d62131fca2010`, `1K_2x2 6e7f78a8fe7c09a1`, `4K_7x7 51a8b272fe1e6034` (`4/4` EXACT!), `stress_test vae` PASS in `1.21s` (`139.6 MiB exact, 0 B leak`), idle VRAM `2 / 16,311 MiB`.

### 16.13 Phases K-15 + K-16: Dense Staggered `K/V`, 8-Thread Overlapped PNG, Fused RoPE+`k_mean`/`v_max`, `uint2` Winograd & `100%` `sm_80`/`sm_86` `STACK:0` (`3b0e3c1 .. 02347c0`) — **`885.7 ms` `FLUX.3` 4-STEP DiT (SUB-890ms!), `312.99 ms/st` `FLUX.2 9B` (`2.29×` ComfyUI INT8!), `4K` PNG `49→16.3 ms`, `100%` BIT-EXACT ACROSS 14 COMMITS!**
- **`K-15a` (`3b0e3c1`, `+34/-91` net `-57` LOC in `cuda/src/fdit_sage_attn.cu`, sha `fdc6f13f6b753de4`):** Applied 1-stage zero-SMEM staggered `K`/`V` `cp.async` to **dense** `sage_attn_int8_kernel<false>` (`kBufs=1`, SMEM **`50,176 → 25,344 B` `-49.5%`**, removed `ensure_dense_optin_smem()`, guaranteed `2 CTAs/SM`, `sm_80/86` dense `STACK` `48/40 → 8`). Isolated: `FLUX.3` `--prog-ramp` **`911.9/914.0 → 895.9/896.8 ms` (`-16..-17 ms`, first sub-900ms 4-step `FLUX.3`!)**, `EULER 1/4 265.58→254.61 ms` · `FLUX.2 9B` dense `--attn sage`: `txt=128` **`363.17→351.89 ms/st (-11.28!)`**, `txt=512` **`399.88→386.01 ms/st (-13.87!)`**, `cmp` 100% bit-exact.
- **`K-15b` (`d144498`, `+269/-102` in `cuda/tests/test_flux3_engine.cpp`, sha `08998b9fceebe288` + 1-line `if (len > 0u)` `IEND` guard):** 8-thread parallel `memcpy` + NMAX-chunked 8-byte weighted `Adler32Acc` (`adler32_combine_u32` mod 65521, `raw_total >= 8 MiB`, exact empty final block when `raw_total % 65535 == 0`) + overlapped main-thread `fwrite` with 8-thread slice-by-8 IEEE `CRC-32` (`crc32_combine_u32` zlib GF(2), `len >= 4 MiB`, RAII `JoinAllGuard`, `try/catch` sequential fallback; `1K` stays single-threaded `2.9 ms`) + async `cudaMemcpyAsync` for `dx`/`dtxt`. Microbench `4096²` (`48 MiB`) PNG: **`/dev/shm` `48.96 → 16.33 ms` (`17.75 ms` med, `2.76–3.00×`!)**, `/tmp` ext4 `64.52 → 36.78 ms` (`46.15→26.92 ms` min), `odd_big` `2736×1808` **`12.1 → 4.7 ms` (`2.57×`!)**; `4/4` resolutions `cmp` bit-exact + `PIL.verify()` PASS.
- **`K-16a` (`c70e134`, `+407/-41` in `cuda/src/fdit_sage_attn.cu` & `cuda/src/fdit_flux3_engine.cpp`, sha `a2379143866eb28a` + `int64_t` idx cast):** Fused `qknorm_rope_4d_qkv_sage_stats_kernel` (`64` thr/block = `2` warps/CTA -> `216` CTAs = `6.0/SM` exact on `F3`, `288` CTAs = `8.0/SM` exact on `F2 9B`, `REG=56/64 STACK:0 LOCAL:0`) via hidden internal C++ `namespace fdit_detail` (keeps exact **`50/50` `FDIT_API` exports!**): eliminates `K` DRAM re-read (`0.85 GB/st` `F3`, `1.21 GB/st` `F2`), halves `pos4` + `__sincosf` SFU calls, merges double-block `txt`+`img` RoPE launches (branch-free `split` at `n_txt`), and replaces `cudaMemsetAsync` + `atomicMax` on `v_max_u32` with deterministic `partial_v_max[32, H]` (`+3–4 KiB`, `0` `atomicMax` & `0` `cudaMemsetAsync` in `fdit_sage_attn.cu`!). `FDIT_NO_FUSE_ROPE_KMEAN=1` exact `"1"` fallback. `100%` bit-exact across `F3` golden PNG, `F2 9B` `txt=128` (`1,048,576 B`), `txt=512` (`1,048,576 B`), odd `17×23 txt=77` Sparge (`100,096 B`), & `F3` odd `272×368`; `F3` `4/4` faster (`889.6 ms`, `-1.6..-4.5 ms` fused + `partial_v_max` = `-6.3 ms` vs `K-15a`), `F2 9B` `-1.23..-2.42 ms/st`.
- **`K-16b` (`4971ec9`, `+350/-4` in `cuda/src/fdit_flux2_vae.cu`, sha `63e12b8549e6cfe2` + hoisted `allow_u2` once per conv):** Vectorized `uint2` (`4× bf16`, `LDG.E.64` / `STG.E.64`) `vae_wino23_input_u2_kernel` (`raw[4][4]` `uint2` lo/hi split `REG=60`, hoisted branch-free `interior` fast path), `vae_wino23_output_u2_kernel<HasRes>` (`REG=44/52`, `float4` bias), `vae_wino23_up_input_u2_kernel` (`REG=40`), `vae_wino23_up_output_u2_kernel` (`REG=48`); `96/96` VAE kernels `STACK:0 LOCAL:0`, `+0.0 MiB` VRAM, `FDIT_VAE_NO_WINO_U2=1` toggle, **0 diff bytes** vs `bf16x2` across `im2col`, `1K_1x1`, `1K_2x2`, odd `272×368`, and `4K_7x7`. Speedup (`u2` vs `no_u2`): `1K_1x1` `-0.31..-0.71 ms` (zero-jitter `4/4` `168.5 ms`), `1K_2x2` **`-1.79..-2.59 ms`**, `4K_7x7` (`44, ov=8`) **`3,898.1 → 3,871.1 ms (-27.0 ms!)`**, `4K_7x7` (`48, ov=12`) **`4,644.36 → 4,602.29 ms (-42.07 ms!)`**.
- **`K-16c` (`02347c0`, `+17/-20` net `-3` LOC in `cuda/src/fdit_sage_attn.cu`, sha `666ed7f6173a3b20` extracted from Qwen4 `fix1` `2ebcaac8eafc5ad0`):** Replaced looped `cp_async_cg_16` calls in `issue_k`/`issue_v` with single-base compile-time immediate-offset `cp_async_cg_16_off<0,4096,8192,12288>` exploiting `swz8(r, c) = c ^ (r & 7)` mod-8 periodicity (`16 % 8 == 0`, `32 % 8 == 0`) — stops `nvcc` hoisting 4× 64-bit global pointers + 4× 32-bit SMEM offsets across `for (kt)`! **Eliminated 100% of `STACK` spills on `sm_80` (`85/85` `STACK:0`!) AND `sm_86` (`85/85` `STACK:0`!), cut `sm_120` dense `STACK` `64 → 32` (`-50%`!), library total `253/255` `STACK:0` & `255/255` `LOCAL:0`!** `FLUX.3` `DIT TOTAL` dropped to **`885.7 / 888.9 / 889.3 ms` (`3/3` sub-890ms!)**, exact golden PNG.
- **COMBINED `02347c0` VERIFICATION (`RTX 5060 Ti`, triple-arch `sm_80;86;120`, `0` user warnings, `50/50` `FDIT_API`, `18` cubins, `253/255` `STACK:0` [`85/85` `sm_80`, `85/85` `sm_86`, `83/85` `sm_120`], `255/255` `LOCAL:0`, `0` `atomicAdd(`, `0` `__builtin_*`, idle VRAM `2 / 16,311 MiB`):**
  - **`FLUX.3 NVFP4 1024²` 1-pass `--prog-ramp` (`3/3` fresh procs):** **`DIT TOTAL = 886.7 ms`** (`886.9 / 886.7 / 892.0 ms`, min **`885.7 ms`** in `K-16c` gate — **`-28.8 ms`** vs `K-14 915.5`, **`-109.5 ms`** vs `K-3 996.2`!) · `EULER 1/4=253.45`, `2/4=220.20`, `3/4=209.37`, `4/4=202.61 ms` · `VAE load=30.0 ms`, `cold VAE dec=172.1 ms` (`1053.6 MiB`), `png=2.9 ms` · sum of timed stages **`1,564.6 ms` (`-31.4 ms` vs `K-14`!)**; resident `DiT+VAE ≈ 1.053 s` (`E2E WALL 1,797.4 ms` under concurrent host CPU build load) · **`3/3` PNGs 100% byte-identical across 14 consecutive commits (`7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`)!**
  - **`FLUX.2 Klein 9B NVFP4 1024²` (`--attn sol --sol-tau 0.5`):** `txt=128` **`STEP 0 = 347.57 ms`**, **`STEP 1 = 312.99 ms` (`2.29×` ComfyUI `INT8`!)**, steady `314.95 ms/st` (`6,543.6 MiB`) · `txt=512` **`STEP 0 = 372.06 ms` (`-81.3 ms` vs `K-10 453.32`!)**, `STEP 1 = 342.34 ms`, steady `343.07 ms/st` (`6,599.6 MiB`).
  - **`FLUX.2 Klein 9B NVFP4 1024²` dense (`--attn sage`):** `txt=128` `STEP 1 = 352.76 ms` (`-10.4 ms/st` vs `K-14 363.17`) · `txt=512` `STEP 1 = 387.68 ms` (`-12.2 ms/st` vs `K-14 399.88`). `FA2` (`--attn bf16`) & `test_fwht256` (`410.5 GB/s`) PASS.
  - **VAE & `4K` CLI:** `stress_test_ferrite_dit.py vae` PASS in `1.30s` (`139.6 MiB exact, 0 B leak`); standalone `4096²` `--vae-only` (`5×5`, `tile=64, ov=12, sg=1`) -> **`dec = 4,315.1 ms`**, **`png = 18.0 ms`** (`50,339,688 B`, `/dev/shm`, `PIL.verify=PASS`), **`E2E WALL = 4,560.8 ms` (`4.561 s` cold-start-to-`4K`-PNG!)**.
- **Empirical `1K` VAE Profile, Slab U-Curve & Ruled-Out Approaches (NOT merged):**
  - **`1K` VAE per-kernel GPU event breakdown (`164.54 / 168.46 ms` = `97.7%` accounted):** `lt_batched 97.10 ms (59.0%, 1573 calls)` · `mid.attn_1 total 20.39 ms (12.4%)` [`lt_single 18.14 ms`, `vae_online_softmax 2.27 ms`, `accum 0.32 ms`, `finalize 0.19 ms`] · `wino23_input 19.11 ms (11.6%, 1390 calls)` · `wino23_output 12.45 ms (7.6%, 1390 calls)` · `gn32_stats_coalesced 9.02 ms (5.5%, 30 calls)` · `wino23_up_input 3.05 ms` · `wino23_up_output 1.71 ms` · `up_d2d_copy 1.06 ms`.
  - **`im2col` slab U-curve (`RTX 5060 Ti`, `32 MiB` L2, `1K_1x1` min ms):** `12M: 214.1` · `16M: 179.7` · `20M: 169.7` · **`24M: 168.7` (exact global optimum!)** · `28M: 170.6` · `32M: 173.9` · `48M: 195.1` · `64M: 213.7` (spills `32 MiB` L2).
  - **`K-15c` (`d32d7015`, discarded):** Persistent-CTA fused `wino23_output_gn` (`+6.4..+14.6 ms` regression) — `gn_stats` is only `9.02 ms` total while `24 MiB` L2-resident chunking creates `1,390` tiny strip calls (`th_t=3..5`), unable to amortize `psum += ts` SMEM reductions across persistent CTAs.
  - **`K-16d` (`84633428`, discarded):** Custom split-D (`4` warps × `128` dims) `mma.m16n8k16` FlashAttention-2 `D=512` for `mid.attn_1` (`REG=128 STACK:0`, `Br=64/Bc=32`, `512` thr, staggered `cp.async`, `ex2.approx.ftz.f32`) still took `26.5 ms` (`+6.67 ms` vs `19.8 ms` `cuBLASLt`) due to `2,048` 512-thread cross-D `BAR.SYNC` barriers + `s_part` SMEM round-trips every 32 K rows. (Next candidate: `K-17` `batch=1` `cuBLASLt` `mid.attn_1` autotune / tiling / FP16-acc `PV`!)

### 16.14 Phase K-17: GeForce 2:1 `FP16 C16F` VAE (`144.6 ms` `1K` = `3.94×` PyTorch+cuDNN, `3.39 s` `4K`, `59.01 dB`!), Wide-`N` NVFP4 Autotune & Overlapped VAE Preload (`4a0d280 .. 40118c6`) — **`1.736 s` `FLUX.3` COLD-START-TO-PNG & `308.00 ms` `FLUX.2 9B` STEP!**
- **`K-17b` (`4a0d280`, `+8/-6` net `+2` LOC in `cuda/src/fdit_nvfp4.cu`, sha `3050c4c94a6e2430`):** Expanded persistent disk-cached NVFP4 `cuBLASLt` mini-autotune to `res[16]`, `want_tune = (n_ret > 1 && M >= 512 && (K >= 8192 || N >= 9216))`, strict **`3%` hysteresis** (`best_ms == 1e30f || ms < best_ms * 0.97f`). Discovered `heur[4]` on `4096×24576×4096` (`dbl_gu`) and `heur[2]` on `512×12288×4096` (`txt_qkv`); `nvfp4_lt_v1.txt` `4 → 16` entries, **`max_diff=0.000000, nz=0` bit-exact** (`8/8` `F2 9B` steps faster in isolated gate: `1301.4→1299.6 ms` `txt=128`, `1405.9→1403.2 ms` `txt=512`).
- **`K-17d` (`c0fddbb`, `+69/-4` in `cuda/tests/test_flux3_engine.cpp`, sha `ad6c72494de1d618`):** RAII `VaePreloadState` (declared after `vae_path`, joins & destroys on any early return, `free_vram >= 2 GiB` guard, `cudaSetDevice(cur_dev)`) overlaps `fdit_flux2_vae_create` (`94.8 MiB` weights + `vae_lt_warmup`, zero scratch) behind the DiT Euler loop, plus RAII `JoinGuard` overlaps `fdit_flux2_vae_destroy` behind `write_png_rgb8`/`write_ppm_rgb8` (`FDIT_NO_PRELOAD_VAE=1` exact `"1"` opt-out). Isolated A/B: **`1,774.4 → 1,736.4 ms (-38.0 ms min, -28.1 ms med vs preload=OFF!)`**, `BAD_VAE_RC=1`, bit-exact PNG.
- **`K-17a` (`40118c6`, `+937/-36` in `cuda/src/fdit_flux2_vae.cu`, sha `6abe95e78d33b3b4`):** Full GeForce/RTX 2:1 **`FP16` (`CUBLAS_COMPUTE_16F`, `CUDA_R_16F`)** Tensor Core path for Winograd F(2×2,3×3), sparse 9-batch Upsample2x (`kWinoScale=0.25f` in `U`/`V`, `kWinoUnscale=16.0f` in `output` — exact power-of-2 exponent shift, `uint2` `LDG/STG.E.64`), and overflow-proof device-scaled **`mid.attn_1`** (`kQBlk=1024, kKBlk=4096`, `|Q_h|,|K_h|<=8`, `|V_h|<=4`, zero host sync, zero `atomicAdd`, exact `align_up` slab fit guard, `isnan->0.0f` & `±65504` clamp, `16B` `float4` alignment guard). Isolated cache keys via `flags |= 64` (bit 6, distinct from `want_bias` bit 3) in both `algo_cache` & `vae_lt_v1.txt` (`87 → 195` entries); raw `uint16_t` `0x3c00u`/`0x0000u` scalars in `vae_lt_warmup` & `run_gemm` (MSVC 2022 + GCC clean). Arch gate `is_fp16_fast_arch`: `(cc_major == 8 && cc_minor >= 6) || (cc_major >= 12)` — datacenter 1:1 archs (`sm_80` A100, `sm_90` H100, `sm_100` B200) remain on `BF16 C32F`! `im2col` golden reference untouched; independent runtime toggles `FDIT_VAE_WINO_FP16=0|1` & `FDIT_VAE_MID_FP16=0|1`. All `135/135` VAE kernels `STACK:0 LOCAL:0`, `+0.0 MiB` VRAM (`907.8 MiB` exact).
  - **Higher accuracy than `BF16` Winograd (10-bit FP16 vs 7-bit BF16 mantissa!):**
    - Real denoised `FLUX.3` `1024²` latent vs `im2col`: `BF16 = 57.87 dB (max_px=5)` → **`FP16 = 59.01 dB (max_px=3)` (`+1.14 dB`!)** (`FP16 vs BF16 = 57.82 dB, max_px=5`).
    - `oracle_step/x.bin` noise vs `im2col`: `BF16 = 57.20 dB (max_px=5)` → **`FP16 = 58.26 dB (max_px=4)` (`+1.06 dB`!)**.
    - `4×` extreme odd latent (`fp16 vs bf16`): **`57.50 dB (max_px=3)`** · `4K_7x7` (`fp16 vs bf16`): **`57.91 dB (max_px=6)`**.
    - Isolated component breakdown (`1K_1x1`): `BF16 168.64 ms` → `MID_FP16 163.33 ms (-5.31 ms, 57.85 dB)` → `WINO_FP16 149.94 ms (-18.70 ms, 59.04 dB)` → **`BOTH_FP16 144.84 ms (-23.80 ms, 59.01 dB)`**.
- **COMBINED `40118c6` VERIFICATION (`RTX 5060 Ti` `sm_120`, triple-arch `sm_80;86;120`, `0` user warnings, `50/50` `FDIT_API`, `18` cubins, `292/294` `STACK:0` [`99.32%`: `98/98` `sm_80`, `98/98` `sm_86`, `96/98` `sm_120`], `294/294` `LOCAL:0`, `0` `atomicAdd(`, `0` `__builtin_*`, idle VRAM `2 / 16,311 MiB`):**
  - **Resident VAE `1K_1x1`:** `im2col 299.18 ms` · `BF16 168.71 ms` → **`FP16 144.64 ms` (`-24.07 ms / -14.3%`, `2.07×` `im2col`, `3.94×` PyTorch+cuDNN!)** · `1K_2x2` (`36, ov=8`): `BF16 206.45 ms` → **`FP16 180.51 ms` (`-25.94 ms / -12.6%`)**.
  - **Standalone `4K` (`4096²`) `--vae-only` CLI (`/dev/shm` `50.3 MB` PNG, `PIL.verify=PASS`):**
    - `5×5` (`tile=64, ov=12, sg=1`, `used=1187.2 MiB`): `BF16 dec=4,320.5 ms (E2E 4,572.0)` → **`FP16 dec=3,827.7 ms (-492.8 ms!), E2E=4,078.3 ms`**.
    - `7×7` (`tile=48, ov=12, sg=1`, `used=847.2 MiB`): `BF16 dec=4,621.7 ms` → **`FP16 dec=3,998.9 ms (3,983.6 ms res, -638.1 ms!), E2E=4,248.6 ms`**.
    - `7×7` (`tile=44, ov=8, sg=1`, `used=777.2 MiB`): `BF16 dec=3,871.0 ms` → **`FP16 dec=3,391.7 ms (-479.3 ms!), E2E=3,634.2 ms` (sub-3.4s `4K` decode!)**.
  - **`FLUX.3 NVFP4 1024²` cold-start-to-PNG (`FDIT_NVFP4_1PASS=1 --euler --steps 4 --prog-ramp`):** **`1,736.4 ms` (`1.736 s`!)** (`1,749.0` / `1,747.0` / `1,736.4 ms` fresh procs; `preload=OFF 1,774.4 ms`; `vdec=147.4–147.9 ms`, `3/3` det SHA `9d3a90826fc67c0b..`). Setting `FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0` restores **100% byte-identical golden PNG `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`!**
  - **`FLUX.2 Klein 9B NVFP4 1024²` (`FDIT_NVFP4_1PASS=1`):**
    - SOL (`--sol-tau 0.5`): `txt=128` **`S0=344.87 / S1=308.00 ms` (`steady 308.99 ms/st`, `2.33×` ComfyUI `INT8`!)** · `txt=512` **`S0=367.62 / S1=334.30 ms` (`steady 335.20 ms/st`)**.
    - Dense (`--attn sage`): `txt=128` **`S1=348.18 ms` (`steady 348.64`)** · `txt=512` **`S1=380.69 ms` (`steady 381.27`)**.
  - **Stress & unit tests:** `tests/stress_test_ferrite_dit.py vae` PASS in `1.57s` (`9/9 fuzz + 5/5 bad-arg`, `8×` lifecycle `141.6 MiB exact, 0 B leak`, `+2 MiB` driver FP16 cubin ctx); `test_fwht256` PASS (`407.1 GB/s`).
- **Ruled-Out / Discarded in `K-17` (NOT merged):**
  - **`K-17c` (`3abe858a`, discarded):** `uint4` (`128-bit`) `sage_prep_kv_u4_kernel` (`+166/-2` LOC, bit-exact `LDG.E.128=4`) — exact `0.0 ms` tie (`F2 128 1100.1 vs 1100.1`, `F2 512 1196.8 vs 1196.7`, `sol 1060.3 vs 1060.6`; already 100% DRAM-BW saturated at `415–450 GB/s`).
  - **`K-17e` (discarded):** Eliminating the final `2/98` `sm_120` spills (`sage_attn_int8_kernel<false>` `STACK:32`, `<true>` `STACK:8`). Pure `__forceinline__` `asm volatile` `read_tid_nolicm()` + `read_hbase_nolicm()` (`%tid.x` / `%ctaid.y`, zero `__noinline__`, zero extra `CALL`) **did** achieve **`255/255` (`100%`) `STACK:0 LOCAL:0`** (`STL=0 LDL=0`) across `sm_80;86;120` with exact golden PNG — **however**, interleaved `3×3` `FLUX.3` measured **`891.3 → 893.0 ms min (+1.70 ms), 892.5 → 893.6 ms med (+1.10 ms)`** because `ptxas`'s prologue-only spills (`4 STL` dense / `1 STL` SOL outside the inner K/V loop -> L1-hit `LDL`) beat per-tile `S2R + IMAD.WIDE` address recomputation on Blackwell `sm_120`! *(Note: Qwen4's attempt-2 `__noinline__` `opaque_u32/ptr` was also rejected by Cold-Eyes SASS audit for emitting `CALL.REL.NOINC`.)*

### 16.15 Phase K-18 (`fac26b7 .. f9cfe7b`) + `A100 sm_80` Cert (`02347c0`) — **SUB-140ms `1K` VAE (`139.23 ms` = `4.09×` PyTorch+cuDNN!!), `3.60 s` `4K 5×5` (`3.31 s` `7×7`), `1.731 s` `FLUX.3` E2E (`5/5` ZERO-SPIKE `LOAD`)!**
- **`A100-SXM4-40GB` (`sm_80`) Official Cert (`02347c0`, `GREEN`):**
  - **`1024²` Zero-cuDNN VAE:** **`76.02 ms`** (new A100 record!) · **SageAttn INT8:** **`195.4 TFLOPS` (`1.82×` FA-2!)** · **`test_fwht256`:** **`1,220.3 GB/s`** · **Memcheck:** **`5/5` `0 errors / 0 B leak`**.
- **Empirical `RTX 5060 Ti` (`sm_120`, `32 MiB` L2) `K-18` Roofline Probe:**
  - `cuBLASLt` `FP16 C16F` returns only `n=5` algos for strided-batched (`b=9/16`) and `n=8` for `b=1` (`kMaxCand=64` saves `0.00 ms` — existing `kMaxCand=8` already searches 100% of heuristic candidates; `AlgoGetIds` tile search tested `6` ids, all slower `26–34 TF`).
  - **Root cause found — `4 KiB` `slack` wave-tail cliff on `512→512` Winograd:** With `d_im2col = 24.0 MiB`, `u_bytes = 8.0 MiB`, `slack = 4096u`, `avail = 15.996 MiB` missed `P=512` (`V=8M+M=8M = 16.000 MiB`) by **`4 KiB`**, trapping `up2` (`6` convs) & `mid+up3` (`10` convs) at **`P=384` (`51.6–51.9 TF`)** instead of **`P=512` (`66.9 TF`)** / **`P=768` (`71.8 TF`, `U+V+M = 32 MiB` exact L2 fit!)**.
  - Full-VAE `512→512` slab U-curve on `32 MiB` L2 (`1K_1x1_FP16`, `+0.0 MiB` VRAM via dead tail of `d_buf_a`): `24M (no_tail): 143.81` · `25M: 141.71` · **`32M: 141.21 (all-shapes) / 139.23 ms (512-only!!)`** · `40M: 143.50` · `72M: 146.72 ms` (evicts `V` from `32 MiB` L2). Keeping `up0`/`up1` (`128/256`) at `24 MiB` (`512-only`) beat `TAIL_ALL` on **both** `1K_1x1` (`139.23` vs `140.83 ms`, `-1.60 ms`) **and** `1K_2x2` (`179.63` vs `180.79 ms`, `-1.16 ms`).
  - `conv1x1` `BF16` vs `FP16 C16F` probe: `mid_qkv_proj` (`0.72→0.48, -0.24 ms`), `up1_nin` (`1.42→1.02, -0.40 ms`), `up0_nin` (`1.79→1.59, -0.20 ms`) — skipped (total raw `0.84 ms` minus `BF16→FP16` conversion).
- **`K-18b` (`fac26b7`, `+24/-8` in `cuda/src/fdit_flux3_engine.cpp`, sha `233e9935c0cc11be`):** Added optional `bool fp16_c16f = false` (raw IEEE-754 `0x3c00u`/`0x0000u` scalars, MSVC 2022 + GCC portable) to `warm_cublaslt_bf16_variant` for `sm_86/89/120+` (`sm_80`/`90`/`100` untouched).
- **`K-18a+c` (`f9cfe7b`, `+300/-51` in `cuda/src/fdit_flux2_vae.cu` + `cuda/src/fdit_flux3_engine.cpp`):**
  1. **`uintptr_t`-ordered `pick_disjoint_tail_slab` (`+0.0 MiB` VRAM!):** Borrows `32 MiB + 16 KiB` from the unused tail of `d_buf_a` / `d_buf_b` for **`Cin==512 && Cout==512` `FP16 C16F` Winograd** when `im2col_bytes < 40 MiB` (leaves `sm_80` A100 `48 MiB` & `BF16` fallback 100% untouched! `FDIT_VAE_NO_TAIL_SLAB=1` & `FDIT_VAE_WINO_SLAB_512_MB` toggles). Deduplicated the FP16 Winograd chunk loop (single loop, `-55` net lines vs raw worker patch).
  2. **Vectorized `uint4` (`8` elems/thread, `LDG/STG.E.128`) `mid.attn_1` FP16 kernels:** `vae_online_softmax_f16_kernel` (`1.542 → 0.819 ms`, post-max single `eff_scale` mul + `exp2f(fmaf(v, sc2, -nm2))`), `vae_bf16_amax_stage1_kernel`, `vae_bf16_to_scaled_f16_inplace_kernel` (with `isnan->0.0f` & `±65504` clamp + odd-length scalar fallbacks), plus `kQBlkF = 2048` (`38.1 MiB` from dead `d_buf_b` tail) on exact `2048`-multiple `N >= 8192` tiles.
  3. **Zero-contention overlapped VAE preload & arch-scoped warmup (`K-18c`):** Replaced synchronous default-stream `cudaMemcpy(d_blob, ...)` in `fdit_flux2_vae_create` with `cudaMemcpyAsync` on a `cudaStreamNonBlocking` stream (`vload` jitter collapsed `45–181 → 30.9–41.1 ms`!). Added hidden `fdit_detail::vae_mark_lt_warmed(dev_id)` (`__attribute__((visibility("hidden")))`, `50/50` `FDIT_API` intact) so `fdit_flux2_vae_create` skips duplicate `vae_lt_warmup` on top of DiT Step 0. Narrowed `lt_warmup_thread` on `sm_86/89/120+` to **`w0 (BF16+bias) + f0 (FP16 C16F)`** only (eliminating `+135 ms` `LOAD` spike `591–610 → 457.2–459.0 ms` across `5/5` runs!).
- **COMBINED `f9cfe7b` VERIFICATION (`RTX 5060 Ti` `sm_120`, triple-arch `sm_80;86;120`, `0` user warnings, `50/50` `FDIT_API`, `18` cubins, `292/294` `STACK:0` [`99.32%`: `98/98` `sm_80`, `98/98` `sm_86`, `96/98` `sm_120`], `294/294` `LOCAL:0`, `0` `atomicAdd(`, `0` `__builtin_*`, idle VRAM `2 / 16,311 MiB`):**
  - **Resident VAE `1K_1x1`:** `BF16 168.79` · `K-17a 144.64` → **`139.23 ms` (`-5.41 ms` vs `K-17a`, `-29.56 ms` vs `BF16`, **`4.09×` PyTorch+cuDNN (`570 ms`)!!**, `PSNR = 59.00 dB, max_px=5` vs `im2col`, `NOISE = 58.27 dB, max_px=4`, `+0.0 MiB` VRAM `907.8 MiB`)!**
  - **Resident VAE `1K_2x2` (`36, ov=8`):** `180.85 →` **`179.63 ms` (`-1.22 ms`, sub-180ms!)**.
  - **Standalone `4K` (`4096²`) `--vae-only` CLI (`/dev/shm` `50.3 MB` PNG, `PIL.verify=PASS`):**
    - `5×5` (`64, ov=12, sg=1`, `1189.2 MiB`): `3,827.7 →` **`3,602.8 ms (-224.9 ms!)`**, **`E2E 3,843.8 ms (-234.5 ms vs K-17a, -728.2 ms vs BF16!)`**.
    - `7×7` (`48, ov=12, sg=1`, `849.2 MiB`): `3,998.9 →` **`3,925.8 ms (-73.1 ms!)`**, `E2E 4,161.5 ms` (`999.00 dB / max_px=0` bit-exact vs `no_tail`!).
    - `7×7` (`44, ov=8, sg=1`, `779.2 MiB`): `3,391.7 →` **`3,309.4 ms (-82.3 ms!)`**, **`E2E 3,547.7 ms`** (`-561.6 ms` vs `K-16`, `-2.98 s` vs `K-6`!).
  - **`FLUX.3 NVFP4 1024²` cold-start-to-PNG (`5/5` consecutive fresh procs):** **`1,730.7 ms` (`1.731 s` ALL-TIME RECORD!)**, `med = 1,741.5 ms` (`1730.7 / 1734.1 / 1744.2 / 1761.6 / 1741.5 ms`), **`LOAD = 457.2–459.0 ms` (`5/5` ZERO spikes!)**, **`DIT = 888.9 ms` min**, **`vload = 30.9–41.1 ms`**, **cold `vdec = 141.2–141.5 ms` (`4.04×` PyTorch+cuDNN even cold!)**, `DET = 5/5` (`d61d58bfa35e7e2d`), resident `DiT+VAE = 1.028 s`! **`FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0` restores exact golden PNG `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`!**
  - **Stress test:** `tests/stress_test_ferrite_dit.py vae` PASS in **`1.25s`** (`139.6 MiB exact, 0 B leak!`). `vae_lt_v1.txt`: `295` cached entries.

### 16.16 Phase K-19 (`7436a8a .. a373b79`): **SUB-1.65s `FLUX.3` COLD-START-TO-PNG (`1.647 s`!! `-83.6 ms`!), `136.47 ms` `1K` VAE (`4.18×` PyTorch+cuDNN!), `3.18 s` `4K` DECODE (`-138 MiB` CTX VRAM!), 100% BIT-EXACT!**
- **`K-19a` (`7436a8a`, `+123/-17` in `cuda/src/fdit_flux2_vae.cu`, sha `183d5dee12757435`):**
  1. **In-place bottom-to-top `run_upsample_conv3x3` (`FDIT_VAE_NO_INPLACE_UP=1` opt-out, `+0.0 MiB` VRAM, `5/5` 0-byte bit-exact!):** Reverses exact forward chunk indices (`idx = n_chunks - 1 .. 0`, preserving exact `P` & `cuBLASLt` cache keys). In input-row units (`row_out = 2*row_in`, `oy0 = 2*ty0`), `write_lo = 4*ty0 >= read_hi = min(H, ty0+th_t+1)` holds strictly for every `idx >= 1`; only the tiny top `prefix_rows` (`idx == 0`, `~7.6 MiB` total vs `208 MiB` = **`96.3%` D2D copy eliminated!**) is snapshotted to `d_buf_b`. Explicit error propagation (`-1`), `prefix_b <= buf_b_bytes`, and `if (ci == 0) return 0;` first-chunk guard. **Isolated `5/5` bit-exact (`EXACT=True`, `0` diff bytes):**
     - `1K_1x1_FP16`: `137.83 →` **`136.47 ms (-1.36 ms, 4.18× PyTorch+cuDNN!)`** *(post-merge real latent `136.97 ms`)*
     - `1K_1x1_BF16`: `167.26 →` **`166.01 ms (-1.25 ms!)`** *(post-merge `166.86 ms` — also speeds up `A100 sm_80`!)*
     - `1K_2x2_FP16`: `177.49 →` **`176.46 ms (-1.03 ms!)`** · `ODD_17x23`: `13.62 → 13.58 ms`
     - `4K_7x7 (44, ov=8)` resident: `3,202.2 →` **`3,178.6 ms (-23.6 ms, sub-3.18 s!)`**
  2. **Arch-scoped `vae_lt_warmup` (`-137.6 MiB` peak VRAM + `-81.6 ms` standalone `1K` E2E!):** Skips unused `BF16→F32` `mid.attn_1` warmup entries on `is_fp16_fast_arch` (`sm_86/89/120+`, unless `FDIT_VAE_*_FP16=0` or `im2col` forced) and skips unused `FP16 C16F` on datacenter `sm_80/90/100`. Prevents `cuBLASLt` from loading unused `BF16→F32` cubins into VRAM (**`-137.6 MiB` driver ctx savings!**):
     - Standalone `1K` `--vae-only` CLI: **`load 181.0 ms, dec 138.9 ms, E2E = 330.5 ms` (`0.331 s` vs `K-14 412.1 ms`, `-81.6 ms`!)**
     - Standalone `4K 5×5` (`64, ov=12, sg=1`): **`dec = 3,542.3 ms (-60.5 ms vs K-18!)`**, `E2E = 3,807.1 ms`, **`used = 1,051.6 MiB` (`-137.6 MiB`!)**
     - Standalone `4K 7×7` (`48, ov=12, sg=1`): **`dec = 3,865.9 ms (-59.9 ms!)`**, `E2E = 4,114.3 ms`, **`used = 711.6 MiB` (`-137.6 MiB`!)**
     - Standalone `4K 7×7` (`44, ov=8, sg=1`): **`dec = 3,261.0 ms (-48.4 ms!)`**, `E2E = 3,520.7 ms`, **`used = 641.6 MiB` (`-137.6 MiB`!)** (`PIL.verify=PASS`).
- **`K-19c` (`a373b79`, `+27/-1` in `cuda/src/fdit_flux3_engine.cpp`, sha `b163d2d9f6fa446a`):**
  - **Root cause of the `240 ms` E2E gap discovered via `[PROF]`:** `ctx_init` (`cuCtxCreate` inside `libcuda.so`) = `235.3 ms` (driver floor) **PLUS** **`88–100.22 ms` of UNMEASURED synchronous `::munmap(3,538 MiB)`** TLB shootdown inside `~MappedFile()` right at `return 0;` of `fdit_flux3_create` (after `eng->load_ms` stopped!).
  - **Linux `mm->mmap_lock` scheduling progression (`FLUX.3` `1024²` cold-start-to-PNG):**
    - `sync_unmap` (`FDIT_NO_ASYNC_UNMAP=1`): `E2E = 1,728.4 ms` (`L=457.8, D=892.7, vd=140.0, df=10.9`)
    - Async at `create()` (`Step 0`): `D` jumped `+87 ms` (`889→976 ms`, `mmap_lock` vs `ensure_scratch` & `K-17d` `mmap(vae)`) -> only `-24.3 ms`
    - Async at `Step 1`: `D` jumped `+35 ms` (`889→924 ms`, `--prog-ramp` first `SOL` cubin load) -> `1,673.5 ms` (`-54.9 ms`)
    - **Async at `Step 2` (`forward_calls >= 2`, shipped!):** **`D = 888.1–894.1 ms` (`0.0 ms` stall!), `L = 457.4–459.3 ms`, cold `vd = 140.1–140.3 ms`, `df = 11.0–11.3 ms` -> `E2E = 1,647.1 ms` (`1.647 s`!! `1647.1 / 1648.1 / 1650.1 ms` warm, **`-83.6 ms` vs `K-18 1,730.7 ms`, **`-507.3 ms` vs Phase I `2,154.4 ms`!!****)**! RAII `pending_unmap` + `unmap_thread.join()` in `~FditFlux3Engine()` -> `0` detached threads, `0` FD leak, Windows MSVC `UnmapViewOfFile` clean, `FDIT_NO_ASYNC_UNMAP=1` opt-out.
  - **Bit-exactness & hygiene:** `FP16` PNG `d61d58bfa35e7e2d` **100% byte-identical** vs `K-18`; `FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0` = **exact golden `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`!** Triple-arch `sm_80;86;120`, `0` warn, `50/50` `FDIT_API`, `18` cubins, `292/294 STACK:0` (`98/98 sm_80`, `98/98 sm_86`, `96/98 sm_120`), `294/294 LOCAL:0`, `stress_test vae` PASS (`139.6 MiB exact, 0 B leak`), idle VRAM `2 / 16,311 MiB`.
- **Discarded in `K-19`:** **`K-19b` (`d1968e99`, `test_flux3_engine.cpp` `+91/-17`):** Overlapping `fdit_flux3_destroy(eng)` behind `fdit_flux2_vae_decode_hann_rgb8` shifted `11.2 ms` of `cudaFree` global context mutex contention straight into `vdec` (`141.2 → 152.4 ms`, net `~0 ms` tie; Cold-Eyes also noted non-euler `dx` leak). Its `[PROF]` instrumentation caught the `100.22 ms` `munmap` win (`K-19c`) and was cleanly removed with zero code bloat.

### 16.17 Phase K-20 (`b16e4ad .. b550e21`): **SUB-130ms `1K` VAE (`129.00 ms`!! `4.42×` PyTorch+cuDNN!), `3.09 s` `4K 7×7` / `3.37 s` `4K 5×5` (`-165..-180 ms`!), `+0.0 MiB` VRAM, `FLUX.2 9B` `2.471 s` (`-46.3 ms`!), MSVC/C11 Hygiene!**
- **Roofline Kernel Audit (`RTX 5060 Ti` `sm_120`, `32 MiB` L2, `448 GB/s` DRAM):**
  - `vae_wino23_input_u2_f16_kernel`: `3.39 GB` read + `13.56 GB` write (`16.95 GB`) in `19.1 ms` = **`887 GB/s` (`2.0×` DRAM peak — already L2-BW saturated!)**.
  - `vae_wino23_output_u2_f16_kernel`: `16.43 GB` in `12.45 ms` = **`1,320 GB/s` (`2.95×` DRAM peak — already L2-BW saturated!)**.
  - `vae_gn32_stats_coalesced_kernel`: **`3.504 GB` DRAM re-read** across 29 GroupNorm-32 calls (`8.20 ms` roofline floor, actual `9.02 ms` = `91%` DRAM peak) -> **primary target eliminated by `K-20a`!**
- **`K-20a` (`b550e21`, `+399/-101` in `cuda/src/fdit_flux2_vae.cu` ONLY, sha `10537d8367f756b2`):**
  - **Zero-atomic, deterministic producer-fused GroupNorm-32 epilogue (`+0.0 MiB` VRAM, `FDIT_VAE_NO_FUSED_GN=1` opt-out):**
    - `vae_wino23_output_u2_f16_kernel<HasRes, EmitGn>` (`sm_120`: `<0,1>` `REG=44 STACK:0`, `<1,1>` `REG=40 STACK:0`, `3 KiB` SMEM) & `vae_wino23_up_output_u2_f16_kernel<EmitGn>` (`<1>` `REG=39 STACK:0`, `3 KiB` SMEM) accumulate the **exact rounded BF16 values** (`__floats2bfloat162_rn` -> `__bfloat1622float2`) stored to `out`, with deadlock-free partial-tile guard (`if (!EmitGn && tx >= tw) return;`), warp-shuffle + `2 KiB` SMEM per-CTA reduction (`Cout in {128, 256, 512}`), and coalesced `[cta_id * 32 + g]` `(sum, sq)` emission.
    - **`try_alloc_gn_slab` (`+0.0 MiB` VRAM):** prefers dead tails of `d_buf_a` / `d_buf_b` (keeping `K-10a` prior-tile async `d_rgb_tile` D2H overlap intact) and falls back to `d_rgb_tile` only when full (waiting `pending_rgb_ev` once before reuse). Extended `pick_disjoint_tail_slab` with optional 4th exclusion `(p3, n3)` so `512→512` `32 MiB` Winograd slabs never alias `[gn_sum_cta, gn_sum_cta + gn_bytes)`.
    - **Cold-Eyes hardening (`sm_80` / `BF16` isolation):** all 3 `try_alloc_gn_slab` call sites require `vae_use_wino_fp16(cc_major, cc_minor)`, so `sm_80` A100 and `FDIT_VAE_WINO_FP16=0` never allocate GN slabs or consume `pending_rgb_ev` early. `want_gn = false` on `bi == 2 && has_upsample`; `clear_gn_stat()` on `decode_tile` entry, `free_scratch()`, `prepare_gn` hit, `run_mid_attn`, `run_conv1x1` (`out == gn_stat_ptr`), fallback, and `!emitted`.
    - `vae_gn32_reduce_cta_stage1_kernel` (`REG=40 STACK:0`) reduces per-CTA FP32 partials in fixed ascending `double` order into `d_gn_psum` / `d_gn_psq`, feeding existing `vae_gn32_reduce_kernel` + `vae_gn32_affine_kernel` identically across `gn_mode in {0, 1, 2}` (including `4K` `sync_groupnorm=1` Pass 1 & Pass 2).
  - **Verified Post-Merge (`RTX 5060 Ti` `sm_120`, triple-arch `sm_80;86;120`, `0` user warnings, `50/50` `^fdit_` `FDIT_API` C exports [plus internal C++ TU helper `fdit_launch_int8_gemm_fused_bf16`], `18` cubins, `304/306` `STACK:0` [`102/102` `sm_80`, `102/102` `sm_86`, `100/102` `sm_120` — only the 2 `sage_attn_int8_kernel` prologue spills `32`/`8`], `306/306` `LOCAL:0`, `0` `atomicAdd(`, `0` `__builtin_*`, idle VRAM `2 / 16,311 MiB`):**
    - **Resident `1K_1x1` (real latent, `907.8 / 907.8 MiB`, `+0.0 MiB` VRAM):** `136.89 / 137.09 ms` -> **`129.00 ms` min / `129.47 ms` med (`-7.89 ms`!! **`4.42×` PyTorch+cuDNN (`570 ms`)!!**)** | `vs_im = 59.055 dB (m=3)` vs `off = 59.058 dB (m=4)` | `vs_off = 59.17 dB (m=3)` *(matches intrinsic 1-ULP FP64-vs-FP32 GN BF16 rounding sensitivity `59.10 dB m=4` across 28 stacked ResBlocks)* | `NOISE 1K vs_off = 58.37 dB (m=5)`.
    - **Resident `1K_2x2` (`tile=36, ov=8`):** `sg=0`: `177.21 ->` **`167.81 ms (-9.40 ms, beats old 1×1 BF16!)`** | `sg=1`: `209.81 ->` **`198.90 ms (-10.91 ms, sub-200ms!)`**, `vs_off = 59.08 dB (m=4)`.
    - **Resident `ODD 17×23` (partial edge CTAs `tx >= tw`):** `vs_im: off = 57.63 dB (m=2) -> on = 57.64 dB (m=2)` (zero deadlock; worker latent `55.70(m=11) -> 55.70(m=10)`).
    - **Resident `1K_1x1_BF16` (`FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0`):** `166.66 ms` min / `166.70 ms` med, **`bit_exact_vs_off = True` (`0` diff bytes)**.
    - **Standalone `--vae-only` CLI (`/dev/shm` PNG, `PIL.verify=PASS`, ZERO Python / PyTorch / cuDNN):**
      - `1K 1×1` (`64, ov=0, sg=0`): **`dec = 131.7 ms` (`4.33×` PyTorch cold!)**, `used = 1,051.6 MiB`, `E2E WALL = 392.3 ms` *(load=247.1 ms)*.
      - `4K 5×5` (`64, ov=12, sg=1`): `3,542.3 ->` **`dec = 3,370.0 ms (-172.3 ms vs K-19!, -232.8 ms vs K-18!, -457.7 ms vs K-17!)`**, `E2E WALL = 3,630.7 ms`, `used = 1,051.6 MiB` *(resident gate `3,369.0 ms`, `vs_off = 58.49 dB m=6`)*.
      - `4K 7×7` (`48, ov=12, sg=1`): `3,865.9 ->` **`dec = 3,685.5 ms (-180.4 ms vs K-19!)`**, **`E2E WALL = 3,968.4 ms` (sub-4.0s!)**, `used = 711.6 MiB`.
      - `4K 7×7` (`44, ov=8, sg=1`): `3,261.0 ->` **`dec = 3,095.6 ms (-165.4 ms vs K-19!, -3.19 s vs K-6!)`**, **`E2E WALL = 3,359.9 ms`**, **`used = 641.6 MiB`** *(resident gate `3,085.9 ms`, `vs_off = 58.39 dB m=6`)*.
    - **`FLUX.3 NVFP4 1024²` CLI:** **cold `vdec` dropped `140.4 -> 132.0–132.6 ms (-8.2 ms cold!, 4.32× PyTorch)`**, `DIT = 888.2 ms` min (**resident `DiT+VAE = 1.017 s`!**), `DET = 10/10` (`b758074157e83ab3`), `used = 1,053.6 MiB` *(host load noise raised `[LOAD]` to `584–624 ms` vs `457 ms` quiet, giving `[E2E WALL] = 1,772.4–1,774.8 ms` during this run)*.
    - **Opt-outs & stress test:** `FDIT_VAE_NO_FUSED_GN=1` restores byte-identical `K-18/K-19` `FP16` PNG (`d61d58bfa35e7e2d`); `FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0` restores exact golden `BF16` PNG (`7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`, unchanged across 20+ commits!); `tests/stress_test_ferrite_dit.py vae` PASS in **`1.18s`** (`139.6 MiB exact, 0 B leak!`).
- **`FLUX.2 Klein 9B` (`5.72 GiB`) Async `munmap` Verification (`K-19c` reuse — 0 extra LOC!):**
  - Both models share `fdit_flux3_create` / `fdit_flux3_forward`, so `Step 2` deferred `munmap` already accelerates `FLUX.2 Klein 9B` (`--attn sol --sol-tau 0.5 --txt-len 128`, 4-step Euler + `1024²` VAE + PNG):
  - `r1`: `SYNC 2,488.2 -> ASYNC 2,472.7 ms (-15.5 ms)`; **`r2` (matched steady clock): `SYNC 2,517.2 (D=1,321.4) -> ASYNC 2,470.9 ms (2.471 s!, L=844.4, D=1,321.3, vd=139.6, df=19.8) = -46.3 ms`**, `0.0 ms` `mmap_lock` stall, **bit-exact PNG `6a704c462966`!**
- **`K-20b` (`b16e4ad`, `+5/-1` in `cuda/CMakeLists.txt`):**
  - Defined `_CRT_SECURE_NO_WARNINGS`, `NOMINMAX`, `WIN32_LEAN_AND_MEAN` on `ferrite_dit` (previously only on `ferrite_dit_cli`, preventing MSVC `/W4` `C4996` on `std::getenv`/`fopen`) and enabled `/W4 /EHsc` (MSVC) / `-Wall -Wextra` (GCC/Clang) on `ferrite_dit_cli`.
  - Audited `ferrite_dit_api.h` (`0` warnings under strict `gcc -std=c11 -Wall -Wextra -Wpedantic` & `g++ -std=c++17 -Wall -Wextra -Wpedantic`), `50/50` header-to-`nm -D` `^fdit_` bijection, `0` unguarded POSIX/GCC-isms across `cuda/{src,include,tests}`.

### 16.18 Phase K-21 (`868f405 .. 330464c`): **SUB-1.000s RESIDENT `FLUX.3 1024² DiT+VAE` (`0.998 s`!!), SUB-1.60s COLD-START-TO-PNG (`1.589 s`!!), `100%` BIT-EXACT `DiT` FUSIONS (`-19.2 ms` F3 / `-25.1 ms` F2 9B!), `100%` VAE GN-32 DRAM READS CLOSED ON `A100 sm_80` & `sm_86`, EXACT `50/50` TOTAL `T` EXPORTS!**
- **`K-21a` (`868f405`, `+172/-132` net `+40` LOC in `cuda/src/fdit_flux2_vae.cu`, sha `74cc8c2eec6494da`):**
  - Extracted shared `__device__ __forceinline__` `vae_accum_rounded_bf16x4` & `vae_wino_emit_gn32_cta` (`2 KiB` SMEM), reused across BOTH `FP16` and **`BF16`** Winograd (`vae_wino23_output_u2_kernel<HasRes, EmitGn>` & `vae_wino23_up_output_u2_kernel<EmitGn>`), default-ON (`FDIT_VAE_NO_FUSED_GN=1` restores exact golden `BF16` PNG `7c1770d14a12414a...`). Wired BF16 chunk loops with `chunks_run > 0 && all_emitted` and gated all 3 `try_alloc_gn_slab` call sites with `(!vae_no_wino_u2() || vae_use_wino_fp16(cc_major, cc_minor))`.
  - **`RTX 5060 Ti` (`sm_120`):** `BF16_1K_1x1` `166.63/166.68 ->` **`158.56/159.19 ms (-8.08 ms)`** *(post-merge `330464c`: `166.05 ->` **`158.18 ms min / 158.43 ms med [-7.87 ms]`**, `907.8 MiB` `+0.0 MiB` VRAM)* | `vs_im = 57.927 dB (m=6)` [off `57.939 (m=4)`] | `vs_off = 58.11 dB (m=4)` | `BF16_1K_2x2_sg1`: `242.65 ->` **`231.08 ms (-11.57 ms)`** | `ODD 17x23`: `57.07 -> 57.08 dB (m=3)` | `BF16_NO_WINO_U2_EXACT = True` | `sm_80` `out<0,1>/<1,1>/up<1>` all `REG=40 STACK:0 SH=2048`.
- **`K-21b` (`73b0da7`, `+9/-3` across `fdit_int8_gemm.cu`, `fdit_flux3_ops.cu`, `fdit_flux2_vae.cu`):**
  - Marked internal C++ TU-to-TU helper `fdit_launch_int8_gemm_fused_bf16` `__attribute__((visibility("hidden")))` (`#if defined(__GNUC__) || defined(__clang__)`) -> **exact `50/50` TOTAL dynamic `T` exports (`0` non-`fdit_*` `T` symbols!)**.
  - Guarded `cudaStreamSynchronize(nullptr)` in `fdit_flux2_vae_create` with `used_default_stream` (eliminates unnecessary stall behind default-stream DiT during overlapped `K-17d` preload when `up_st` `cudaStreamNonBlocking` already synced).
  - Diagnosed `[LOAD]` jitter (`457 ms` vs `584-624 ms`): proved NOT `lt_warmup_thread` (`FDIT_NO_LT_WARMUP=1` still hit `571.2 ms` and regressed `DIT` `+71.6 ms` `886.4 -> 958.0 ms`); pure host page-cache/DRAM traffic (quiet resident `[LOAD]` = **`455.2-456.6 ms`** rock-steady!).
- **`K-21d` (`336f0e7`, `+131/-23` in `cuda/src/fdit_flux2_vae.cu`, sha `e01b1b48b5e6ed7f`):**
  - Added `template <bool EmitGn = false>` zero-atomic, **`+0 B` SMEM (`sA` reuse, `1,024 B << 16 KiB`), `+0 B` VRAM** fused GN-32 epilogue to `vae_conv3x3_igemm_bf16_kernel` (`Cout == 128`, `gridDim.y == 1`; `ni` outer / `mi` inner, `2` scalar regs, `shfl_xor_sync(1, 4, 8, 16)`, fixed ascending 4-warp sum). **Closes the final `1.28 GB` (`36.5%`) — now `100%` (`3.50/3.50 GB`) of VAE GN-32 DRAM reads eliminated on `A100 sm_80` & `RTX 3060 sm_86`!**
  - `sm_80`/`sm_86`: `REG=115 STACK:0 SH=32768` (`+0` regs / `+0 B` SMEM vs `<false>`!) | `sm_120`: `REG=120 STACK:0 SH=33792` (`-8` regs vs `<false>`!).
  - `IGEMM_1K_1x1` (`5060 Ti`): `214.83 ->` **`211.15 ms (-3.68 ms)`** | `vs_im = 59.20 dB` (`0.00 dB` delta!) | `vs_off = 60.33 dB (m=2)` | `ODD 17x23 = 60.14 dB (m=1)` | `1K_2x2_sg1 = 60.12 dB (m=2)`.
- **`prof_k21c` Complete `RTX 5060 Ti` (`sm_120`, 448 GB/s, 32 MiB L2) `FLUX.3 NVFP4` Breakdown (`222.30 ms/st` vs actual `219.94 ms/st`):**
  - `nvfp4_gemm` (`30x`): `92.98 ms/st` (`qkv 20.34 [346T] + mlp_in 44.52 [319T] + attn_out 6.86 [346T] + mlp_out+res 21.26 [337T]`; `heur[0..63]` all probed — `heur[0]` already optimal `<= 0.003 ms`).
  - `i8_gemm` (`3x`): `17.37 ms/st` (`175-180 TOPS` = `95%` peak `~190 TOPS`).
  - `sage_attn` (`33x`): `79.12 ms/st` dense (`2.398 ms`), `30.72 ms` (`29x`) SOL `tau=0.5` (`1.059 ms`).
  - `swiglu_nvfp4_quant` (`30x`): `12.75 ms/st` 1-pass (`413 GB/s` = `92%` peak), `23.48 ms` S0 2-pass (`393 GB/s`).
  - `qknorm_rope_4d_qkv` (`33x`): `8.73 ms/st` (`388 GB/s`) · `gated_residual_add` (`33x`): `4.79 ms/st` · `adaln_nvfp4_quant_1pass` (`30x`): `3.15 ms/st` (`313 GB/s`; S0 `adaln_bf16 4.77 ms @ 322 GB/s`) · `nvfp4_quant_1pass attn_out`: `1.43 ms/st` (`687 GB/s`, L2 hit).
- **`K-21c-1` (`49c5624`, `+223` `fdit_nvfp4.cu` + `+115/-17` `fdit_flux3_engine.cpp`, sha `8a520dff488d30d7`):**
  - Hidden `fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16` (`REG=44 STACK:0 SH=9248` `sm_120`, `REG=47 STACK:0 SH=8224` `sm_80`): fuses `x += out * gate` (staged in `8 KiB` `__shared__ __nv_bfloat16 s_x[4096]`) + **0-ULP bit-exact stride-256 two-pass LayerNorm** (discovered contiguous `v[0..15]` sum shifted 1-ULP E2M1 rounding to `lat_cos=0.9969`, whereas `s_x[4096]` stride-256 achieves **0 diff bytes!**) + optional dual-span `(scale1, shift1, gate1)` + AdaLN + `inv_smooth` + NVFP4 1-pass quant. Stateless `consume_prev_res` / `defer_res` (CUDA-Graph-safe, covers `30/30` NVFP4 blocks on `FLUX.3` & `35` transitions on `FLUX.2 Klein 9B`; opt-out `FDIT_NO_FUSE_RES_ADALN=1`).
  - Isolated A/B: `FLUX.3` `S1..S3` **`-3.11 / -4.41 / -5.66 ms` (`-1.89 ms/st`, 110% of `0.77 GB / 448 GB/s` roofline!)**, **`0 / 3,145,728` diff bytes**; `FLUX.2 Klein 9B` `S1..S3` **`-4.89..-7.58 ms` (`-2.53 ms/st` steady!)**, **`0 / 1,048,576` diff bytes (`02724409aa92b040`)**.
- **`K-21c-4` (`ad82d7f`, `+301` `fdit_flux3_ops.cu` + `+64/-5` `fdit_flux3_engine.cpp`, sha `16e41dc9b7fa4072`):**
  - Added bit-exact vectorized `adaln_bf16_vec8_kernel` and hidden `fdit_detail::gated_res_adaln_bf16` (`gated_res_adaln_bf16_vec8_kernel`, both `REG=40 STACK:0 SH=9248` `sm_120`, `REG=34 STACK:0 SH=8224` `sm_80`, `8 KiB` `s_x[4096]` exact stride-256 reduction, no `__restrict__` on in-place `out`) for Step 0 (`!nv_1pass_active`), 2-pass NVFP4 (`FDIT_NVFP4_1PASS=0`), and all `fdit_adaln_bf16` callers (16B aligned `K <= 4096, K % 16 == 0`).
  - Isolated A/B vs `49c5624`: `FLUX.3` 1-pass `S0` **`-2.02 / -2.20 ms`** steady (`r0 -8.57 ms`, `0` diff bytes `0f3008c0abd9a4ef`); **`FLUX.3` 2-pass: `936.3 -> 927.6 ms (-8.7 ms = -2.18 ms/st!)`**, `0` diff bytes (`33581675ffcd0ffa`); **`FLUX.2 Klein 9B` 1-pass `S0`: `347.37 -> 344.19 ms (-3.18 ms)`**, `0` diff bytes (`02724409aa92b040`).
- **`K-21c-3` (`330464c`, `+338/-68` in `cuda/src/fdit_sage_attn.cu`, sha `cd9208bb027cba62`):**
  - Fused in-place INT8 `Q` pre-quantization (`128 B` vs `256 B` per token-head slot -> **`-3.41 GB` DRAM** across 4-step `FLUX.3`, `+1.16 MiB` single-pointer `q_meta` workspace for `q_scale` + zero-atomic left/right `q_summary` slots, opt-out `FDIT_NO_FUSE_SAGE_Q=1`) inside `qknorm_rope_4d_qkv_sage_stats_q_kernel` (`__launch_bounds__(64, 14)`, packed `uint2` bf162 scales + parallel `qraw+kraw+vraw` loads for full DRAM MLP -> **`sm_80 REG=61 STK=0`**, **`sm_120 REG=72 STK=0`**). Keeps the exact `t_per = ceil(N / n_chunks)` chunk split (`t_per >= 129 > kSG_Br=128` whenever `n_chunks > 1`, so at most 2 chunks touch any 128-token Q-tile -> zero-atomic `qs_l`/`qs_r`, **0-ULP bit-exact `k_mean`/`v_max`/`q_i8`/`q_scale` for ALL `N`!**).
  - `sage_attn_int8_kernel<kUseSol, kPreQuantQ>` loads pre-quantized INT8 `Q` via `4x LDG.E.128` (`uint4`) + `STS.128` (`#pragma unroll`), coalesced `s_qsc` / `s_qmean`, and defers `qsc0/qsc1` loads past the SOL prologue — **eliminating baseline `sm_120` SOL `STK=8 -> STK=0` (BOTH SOL `<1,0>` & `<1,1>` are now `STK=0` across all 3 archs!) and halving dense `sm_120` `<0,1>` `STK=32 -> STK=16`!**
  - Isolated A/B: `S1..S3` **`-6.20..-7.59 ms` (`-8.8..-11.3 ms` total, `886.1 -> 873.7-874.8 ms`, `S3 = 198.96 ms`)**, **`lat_cos = 0.9999999, png_psnr = ∞ dB (max_px = 0)`, exact `b758074157e8`**, `ODD_30x30 (N=980): max_diff = 0.00000`.
- **Final Stacked Post-Merge Verification on `master` (`330464c`, `RTX 5060 Ti` `sm_120`, triple-arch `sm_80;86;120`):**
  - **Static gates:** `0` user warnings, **exact `50/50` TOTAL dynamic `T` exports (`0` non-`fdit_*`)**, `18` cubins, **`334/336` `STACK:0`** (`sm_80` **`112/112`**, `sm_86` **`112/112`**, `sm_120` **`110/112`** — ONLY dense `sage_attn_int8_kernel<false,false>` `32` & `<false,true>` `16`), **`336/336` `LOCAL:0`**, `0` `atomicAdd(`, `0` `atomicMax(`/ `cudaMemsetAsync(` in `fdit_sage_attn.cu`, `0` `__builtin_*`, idle VRAM **`2 / 16,311 MiB`**.
  - **`FLUX.3 NVFP4 1024²` 4-step `--prog-ramp` (ALL `K-21` opts default-ON):**
    - **`DIT TOTAL`:** **`869.7 ms` min / `871.5 ms` med** (`4` runs: `869.7, 871.0, 874.1, 872.0 ms`; best steps **`[249.51, 215.87, 205.46, 197.90] ms`**, `S0` min `249.39 ms`, `S3` min `197.90 ms` — **`-19.2 ms` vs `K-18` `888.9 ms`!**).
    - **Resident `1K_1x1` VAE (`907.8 MiB`, `+0.0 MiB`):** **`128.64 ms` min / `129.09 ms` med (`4.43×` PyTorch+cuDNN!)**, exact `67f3da74dfb30623` · `BF16_wino_gn`: **`158.18 ms` min / `158.43 ms` med** (vs `166.05 ms` opt-out = **`-7.87 ms`**).
    - **Resident `FLUX.3 1024² DiT + VAE`:** **`869.7 + 128.64 = 998.34 ms` (`0.998 s` — SUB-1.000 SECOND!!)** (`med+med = 1,000.6 ms`).
    - **Cold-start-to-PNG `[E2E WALL]`:** **`1,589.0 ms` (`1.589 s` — SUB-1.600 SECOND!!)** (`LOAD = 455.2 ms`, VAE `load = 30.2 ms`, `dec = 132.7 ms`, `png = 2.9 ms`; `4`-run batch `1,607.0 ms` min / `1,614.8 ms` med — **`-58.1 ms` vs `K-19` `1,647.1 ms`, `-565.4 ms` vs Phase I!**).
    - **Bit-exactness:** `4/4` deterministic FP16 PNG **`b758074157e83ab3`**; Golden `BF16` PNG (**with ALL `K-21c-1 + K-21c-3 + K-21c-4` DiT opts DEFAULT-ON**, VAE `BF16` opt-out): **exact `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`!**
  - **`FLUX.2 Klein 9B` (`5.72 GiB`) `1024²` 4-step SOL (`txt=128, seed=42`):** **`LOAD = 847.1 ms`**, **`DIT = 1,273.1 ms` min (`[339.71, 309.38, 310.94, 312.21]`, `-25.1 ms` vs `K-20` `1,298.2 ms`!)**, **`[E2E WALL] = 2,438.2 ms` (`2.438 s` ALL-TIME RECORD!, `-32.7 ms` vs `K-20` `2,470.9 ms`!)**, **`SOL` bit-exact `02724409aa92b040`**, `dense --attn sage` bit-exact `58c6611d5d440fc5`!
  - **Tests:** `tests/stress_test_ferrite_dit.py vae` PASS in `1.21s` (`139.6 MiB exact, 0 B leak`); `test_fwht256` ALL PASSED (`adaln+convrot+quant_i8 0.390 ms @ 393.5 GB/s`, `swiglu+convrot+quant_i8 1.883 ms @ 407.2 GB/s`).
- **Discarded / Ruled-Out in Phase K-21 (kept out of `master`):**
  - *VAE `MappedFile` async `munmap` during `lt_warmup_thread`:* `+5.9 ms` regression (`361.7 -> 367.6 ms`, `mm->mmap_lock` contention; two-phase loader never faults `225 MiB` encoder so only `~2-3 ms` unmap remains).
  - *`K-21c-2` per-tile `v_tile_sc` `hmul2(p_reg, vr_h2)` in `fdit_sage_attn.cu`:* FP16 subnormal underflow under sink tokens (`lat_cos = 0.925`, `1step_dense = 0.776`, `psnr = 28.6 dB`).
  - *`K-21c-2` speculative `kSpecVScale = 8.0f` `V` fusion:* `+11.6..+12.7 ms` regression (`REG=93` + outlier misses rewriting `v_f16` twice).
  - *`FLUX.3` NVFP4 `heur[0..63]` expansion & `FDIT_CUDA_GRAPH=1` on `--prog-ramp`:* `<= 0.003 ms` tie / `+0.4 ms` tie (`cur_gkey` invalidated by per-step `attn_mode`/`sol_tau`).
  - *Serialized `kraw`/`vraw` loads in `qknorm_rope_4d_qkv_sage_stats_q_kernel`:* regressed `+11.1 ms` (`874.8 -> 885.9 ms`) from losing DRAM MLP; replaced with packed `uint2` bf162 scales + parallel `qraw+kraw+vraw` loads (`873.7 ms`, `sm_120 REG=72 STK=0`).


### 16.19 Phase K-22 (`e5930a7 .. 95838af`): **Resident `FLUX.3` `0.993 s` (`993.17 ms`), `1K` VAE `127.27 ms` (`4.48×` PyTorch+cuDNN!), `+1.00 dB` Higher `PNG_PSNR` (`28.41` vs `27.41 dB`), `4K 7×7` `3.027 s`, Fused `SageAttn→NVFP4` on Both `FLUX.3` & `FLUX.2 9B`!**
- **`K-22d` (`e5930a7`, `+152/-20` in `cuda/src/fdit_flux2_vae.cu`):**
  - Vectorized `vae_apply_gn_rows_u4_kernel<bool FastSilu = false>` (`2× float4` `LDG.E.128` `eff_scale`/`eff_bias`, `memcpy` `bf16x2`, `make_bfloat162`; `silu_fast_f32` `__fdividef(x, 1 + __expf(-x))` enabled strictly on the FP16 Winograd site, `FastSilu=false` for BF16/`im2col`/golden; `sm_80 REG=32/34 STK=0`, `sm_120 REG=44/46 STK=0`).
  - Added `vae_wino23_up_input_u4_f16_kernel` (`3×3` sparse upsample `uint4` 128-bit `LDG.E.128` + `STG.E.128`, `sm_80 REG=61 STK=0`, `sm_120 REG=53 STK=0`, opt-out `FDIT_VAE_NO_WINO_U4=1`).
  - Interleaved A/B vs `4ebc911` (`RTX 5060 Ti`, `sm_120`): **`FP16_1K` `128.97 → 127.27 ms` (`-1.70 ms`, `4.48×` PyTorch+cuDNN, exact `67f3da74dfb30623`)** · **`BF16_1K` `159.15 → 158.00 ms` (`-1.15 ms`, exact `f1d376e5006cc9d5`)** · **`4K 7×7 (44, ov=8, sg=1)` `3,058.5 → 3,027.3 ms` (`-31.2 ms` r0, `-27.6 ms` r1)**.
- **`K-22b` (`7d86bee`, `+329/-45` in `fdit_sage_attn.cu` + `fdit_flux3_engine.cpp`):**
  - **0-ULP bit-exact** fused NVFP4 1-pass quantization epilogue in `sage_attn_int8_kernel<kUseSol, kPreQuantQ, kEmitNvfp4>` using 8 warp-private `8×128` BF16 tiles (`2,048 B/warp = 16,384 B <= 24,576 B`) inside dead `smem_raw` at full `2 CTAs/SM` (`__launch_bounds__(256, 2)`). Hidden `fdit_detail::sage_attn_qkv_nvfp4_bf16` supports arbitrary `out_ng` (opt-out `FDIT_NO_FUSE_ATTN_NVFP4=1`).
  - Wired on `FLUX.3` `run_block` (Steps 1–3, skips 90 kernel launches): **`-2.04..-3.33 ms` S1..3 (`626.48 → 624.06 ms` min)**, `EXACT=True` on `ODD_30x30_prog`, `DENSE_32x32`, `SPARGE_32x32`, `b758074157e8`, and golden BF16 `7c1770d1...`. Zero extra stack bytes (`sm_80/86 116/116 STACK:0`, `sm_120` 4/4 SOL `STK=0`).
- **`K-22a` (`ca7c3b0`, `+434/-46` in `fdit_nvfp4.cu` + `fdit_flux3_engine.cpp`):**
  - Division-free 2D row/col grid-stride on 2-pass `nvfp4_swiglu_absmax_kernel` & `nvfp4_concat_swiglu_absmax_kernel` (0-ULP identical).
  - Hidden `fdit_detail::swiglu_nvfp4_quant_spec_bf16` & `concat_swiglu_nvfp4_quant_spec_bf16`: Step-0 **1-pass speculative power-of-2 `ts0`** (default **`0.5f = 1/2`**, covers `amax <= 1,344.0f`, env override `FDIT_SPEC_SWIGLU_TS`, opt-out `FDIT_NO_SPEC_SWIGLU=1` restoring exact golden `7c1770d1...` & `b7580741...`). Simultaneous CTA-wide `warp_max_f32` + `s_w[8]` + 1 `atomic_max_pos_f32`/CTA records exact `d_nv_layer_ts[slot] = true_ts * 1.25f` for Steps 1..3 + zero-host-sync GPU overflow fallback kernel (verified bit-exact at `ts0=1e-5`). `sm_120 REG=60/52 STK=0`.
  - Isolated Step-0 win & **higher quality vs BF16-FA2**: `FLUX.3` S0 `248.36 → 241.88 ms (-6.48 ms)`, `vs_bf16 cos 0.9158 → 0.9217 (+0.0059)`, **`PNG_PSNR` `27.41 → 28.41 dB (+1.00 dB!)`** · `FLUX.2 Klein 9B` S0 `342.36 → 327.46 ms (-14.90 ms)`, `vs_bf16 cos 0.9691 → 0.9762 (+0.0070)`.
- **`K-22b2` (`95838af`, `+152/-30` in `fdit_nvfp4.cu` + `fdit_flux3_engine.cpp`):**
  - Added `nvfp4_swiglu_quant_coloff_kernel` (`sm_80 REG=65 STK=0`, `sm_120 REG=63 STK=0`) and reused `K-22b` `sage_attn_qkv_nvfp4_bf16` (`out_ng = (H+mlp_h)>>4`) on `FLUX.2 Klein 9B` single blocks (`run_f2_single_block`), eliminating `4.15 GB` of `d_attn` BF16 write+read across Steps 1–3.
  - Isolated A/B (`FDIT_NO_SPEC_SWIGLU=1`): `r0: 927.20 → 925.06 ms (-2.14 ms)`, `r1: 929.96 → 927.91 ms (-2.05 ms)`, **`EXACT=True (02724409aa92b040)`**.
- **Stacked Post-Merge Gate on `master` (`95838af`, `RTX 5060 Ti 16GB`, triple-arch `sm_80;86;120`):**
  - **Static gates:** `0` warnings, **exact `50/50` TOTAL dynamic `T` exports (`0` non-`fdit_*`)**, `18` cubins, **`368/372 STACK:0`** (`sm_80` **`124/124`**, `sm_86` **`124/124`**, `sm_120` **`120/124`** — only dense `sage_attn_int8_kernel<false,*,*>` `32/16`; 4/4 SOL `STK=0`), **`372/372 LOCAL:0`**, `0 B` leak (`stress_test vae PASS 1.23s, 139.6 MiB exact`), `test_fwht256 ALL PASSED`.
  - **`FLUX.3 NVFP4 1024²` 4-step `--prog-ramp` (ALL_ON):** `DIT = 865.6 ms` min (`[242.41, 217.44, 206.32, 198.62]`), `vdec = 130.5 ms`, `WALL = 1,608.0 ms` (`3/3` exact `746c00512298665a`), **`PNG_PSNR vs BF16-FA2 = 28.41 dB`** (`+1.00 dB` vs 2-pass `27.41 dB`!). **`RESIDENT F3 DiT+VAE = 993.17 ms (0.9932 s) min / 994.45 ms med`**!
  - **`FLUX.3` bit-exact opt-out (`FDIT_NO_SPEC_SWIGLU=1`):** `DIT = 875.2 ms`, `sha = b758074157e83ab3` (`EXACT` vs `K-20/21`); plus VAE BF16 opt-out (`FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0 FDIT_VAE_NO_FUSED_GN=1`): **exact golden `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`**.
  - **Resident VAE `1K_1x1` (`907.8 MiB`):** `FP16_1K` `127.57 ms` (`127.27 ms` isolated = **`4.48×` PyTorch+cuDNN**), `sha = 67f3da74dfb30623` · `BF16_1K` **`157.37 ms`** (`sha = f1d376e5006cc9d5`).
  - **`FLUX.2 Klein 9B` stacked (`--vae`, `ALL_ON`):** `DIT = 1,274.0 ms` (`2/2` exact `9617954d92367100`), `WALL = 2,549.8 ms` (cold page cache + concurrent VAE warmup; isolated S0 `-14.90 ms`, S1..3 `-2.14 ms`).
- **Discarded in `K-22`:** `K-22c` (`sage_prep_kv_kernel` hoisted `vraw`, `REG 51→54`, `+0.1..+1.7 ms` tie); `K-22d` `4×4` `vae_wino23_input_u4_f16_kernel` (`sm_120 REG=128`, `33%` occ, `+0.52 ms 1K / +18.9 ms 4K`).

### 16.20 Datacenter Certification — `NVIDIA A100-SXM4-40GB` (`sm_80`, `1410 MHz` locked, `4ebc911`)
- **Toolchain:** CUDA `13.0.88`, GCC `13.3.0`, Driver `580.82.07`, single-arch `sm_80` Release build (`0` warnings, `50/50 FDIT_API`, **`112/112 STACK:0 & LOCAL:0`**).
- **`test_fwht256` (`2048²`, `3/3 PASS`, `max_qdiff=0, cos=1.000000000`):** `convrot_quant_i8` `0.126 ms` (**`1,220.9 GB/s`**, `78.5%` HBM2), `adaln` `0.207 ms` (`742.6 GB/s`), `swiglu(K=9216)` `0.649 ms` (**`1,181.1 GB/s`**, `76.0%` HBM2).
- **`SageAttn-2` (`1410 MHz`):** `N=4608, H=24`: **`1.346 ms` (`193.9 TFLOP/s`, `1.82×` vs FA-2 `2.443 ms`, `cos=0.999987`)** · `N=4608, H=32`: **`1.816 ms` (`191.6 TFLOP/s`, `1.79×` vs FA-2 `3.252 ms`, `cos=0.999987`)** · `0` NaN, `0` diff `r1 vs r2`.
- **Zero-cuDNN BF16 VAE (`1410 MHz`, synthetic seed-42 Xavier BF16 weights `94.76 MiB`, auto `BF16 C32F`):**
  - `1024² 1×1 auto` (tuned): **`71.88 ms` min** / `71.90 ms` med (`1,373.9 MiB` peak, **`1.85×`** vs baseline `132.62 ms`); `NO_TUNE=1`: **`72.46 ms`** (cold `86.99 ms`, `0/3,145,728` diff bytes vs tuned & forced BF16!).
  - `1024² wino` (tuned): **`78.43 ms`** · `1024² igemm` (tuned, fused GN-32): **`83.74 ms`**.
  - `4096² 5×5 auto Hann (64, ov=12)`: **`1,909.44 ms` min** (`1,387.9 MiB` peak) · `4096² 7×7 auto Hann (48, ov=12)`: **`2,027.37 ms` min** (**`1,047.9 MiB` peak**, `-340 MiB` vs `5×5`).
- **Unfiltered `compute-sanitizer --tool memcheck` (`6/6 PASS`):** `fwht256`, `sage_smoke`, `vae_auto`, `vae_wino`, `vae_igemm`, `vae_leak3_full` (`--leak-check full`: **`0 errors, 0 bytes leaked in 0 allocations`**, repeat cycles 2 & 3 `delta = 0 B`).
