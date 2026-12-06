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

## 5. Phase B — Standalone Dual-Arch CUDA Library (`sm_86` + `sm_120`, Windows `.dll` + Linux `.so`)

Built `libferrite_dit.so` (`1.3 MB`, **0 warnings**, `cuobjdump -lelf`: `sm_86` `RTX 3060` + `sm_120` `RTX 5060 Ti`), using our register-only warp-shuffle radix-4 Regular Hadamard identity (`3 - q == q ^ 3` -> only **2 `__shfl_xor_sync`** per cross-lane stage, **0 bytes SMEM** for the 256-pt transform!):

| Kernel (`2048²` shape `M = 16,640`) | Numerical Accuracy vs `FP64` Dense $H_{256}$ | Time (`ms`) | Effective BW (`GB/s`) | `%` of `448 GB/s` GDDR7 Peak |
|---|---|---:|---:|---:|
| `fdit_fwht256_f32` (`K=3072`) | **`max_abs_err = 0.000e+00`** | — | — | Bit-exact! |
| `fdit_convrot_quant_i8_bf16` (`K=3072`) | Bit-exact | **`0.384 ms`** | **`399.5 GB/s`** | **`89.2%`** |
| **`fdit_adaln_convrot_quant_i8_bf16`** *(3-fused, `K=3072`)* | **`max_qdiff = 0, cos = 1.000000000`** | **`0.392 ms`** | **`391.2 GB/s`** | **`87.3%`** *(+8 µs for AdaLN!)* |
| **`fdit_swiglu_convrot_quant_i8_bf16`** *(3-fused, `K=9216`)* | **`max_qdiff = 0, cos = 1.000000000`** | **`1.868 ms`** | **`410.5 GB/s`** | **`91.6%`** |

Also shipped:
- `cuda/include/fdit_pinned_ring.hpp` — portable Windows WDDM + Linux async double-buffered PCIe block streamer (`cudaHostAllocPortable` + non-blocking H2D stream + event ping-pong).
- `src/fdit_cuda_ext.py` — zero-build-dep Python `ctypes` wrapper (`ferrite_dit.dll` / `libferrite_dit.so`).
- `comfy_node/` — opt-in ComfyUI custom nodes (`FerriteDiTLoraFoldConvRot`, `FerriteDiTVAEDecodeHannTiled`).
- `scripts/run_3stage_zeroswap.py` — Windows + Linux 3-stage zero-swap CLI.
