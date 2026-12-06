# CUDA Kernels Reference

All CUDA kernels in `cuda/src/` compile cleanly with zero warnings across `sm_80` (Ampere datacenter), `sm_86` (Ampere consumer), and `sm_120` (Blackwell consumer) using C++17 / CUDA 17 with only `CUDA::cudart` and `CUDA::cublasLt`.

## Static Resource Audit (`cuobjdump -res-usage`, triple-arch `sm_80;86;120`)

| Architecture | Target GPUs | Kernel Functions | `STACK:0` | `LOCAL:0` | Notes |
|---|---|---:|---:|---:|---|
| `sm_80` | A100-SXM4-40GB / 80GB | `124` | **`124 / 124` (100%)** | **`124 / 124` (100%)** | Zero spills across all kernels |
| `sm_86` | RTX 3060 / 3080 / 3090 | `124` | **`124 / 124` (100%)** | **`124 / 124` (100%)** | Zero spills across all kernels |
| `sm_120` | RTX 5060 Ti / 5070 / 5080 / 5090 | `124` | **`120 / 124` (96.8%)** | **`124 / 124` (100%)** | 4/4 Sol/SpargeAttn `STACK:0`; only dense `sage_attn_int8_kernel<false,*,*>` uses 16–32 B |

Dynamic symbol table (`nm -D --defined-only libferrite_dit.so`): **exact `50 / 50` `FDIT_API` `T` symbols** (`0` leaked internal symbols), `18` device cubins.

---

## Module Breakdown

### 1. Regular Hadamard ConvRot (`fdit_convrot_fwht256.cu`)
Implements the orthonormal Regular Hadamard basis $H_{256} = H_4^{\otimes 4} / 16$ where $H_4 = J_4 - 2\,\text{anti\_diag}(I_4)$ ($H_{256}^{-1} = H_{256}$, self-inverse).

- **`fdit_fwht256_f32`:** Exact in-place F32 FWHT-256 (`max_abs_err = 0.000e+00`).
- **`fdit_convrot_quant_i8_bf16`:** Vectorized BF16 → Regular FWHT-256 → rowwise symmetric INT8 + FP32 scale.
  - Verified HBM2 bandwidth (`2048²`, `M=16640, K=3072`): **`1,220.9 GB/s` (`78.5%` peak on A100)** at `max_qdiff = 0, cos = 1.0`.
- **`fdit_adaln_convrot_quant_i8_bf16`:** Triple-fused LayerNorm + affine modulation `(1+scale)*nv + shift` → FWHT-256 → INT8, eliminating 2 full `[M, K]` DRAM passes per block.
- **`fdit_swiglu_convrot_quant_i8_bf16` & `fdit_concat_swiglu_convrot_quant_i8_bf16`:** Triple-fused SwiGLU (and FLUX.2 `[attn | silu(gate)*up]` concat) → FWHT-256 → INT8 (`407.2 GB/s` on RTX 5060 Ti `90.9%` of `448 GB/s` peak; `1,181.1 GB/s` on A100 `76.0%` peak).

### 2. Native `sm_120` NVFP4 (`fdit_nvfp4.cu`)
Targets Blackwell's native `CUDA_R_4F_E2M1` (W4A4) tensor cores with 16-element `UE4M3` micro-block scales (`32×4×4` cuBLASLt swizzle) and offline intra-`g16` RMS SmoothQuant migration (`smooth_inv[K]`). **No FWHT-256 rotation** is applied on NVFP4 weights so each `g16` scale isolates per-channel outliers natively.

- **2-Pass Dynamic Quantizers:** `fdit_nvfp4_quant_bf16`, `fdit_swiglu_nvfp4_quant_bf16`, `fdit_concat_swiglu_nvfp4_quant_bf16` (division-free 2D row/col grid-stride `absmax` reduction).
- **1-Pass Cached Tensor-Scale Quantizers (`FDIT_NVFP4_1PASS=1`):** Reuses Step-0 recorded per-layer `tensor_scale * 1.25f` on Steps `1..N-1` (1 launch, 1× DRAM read, zero host sync):
  - `fdit_nvfp4_quant_1pass_bf16`
  - `fdit_swiglu_nvfp4_quant_1pass_bf16`
  - `fdit_concat_swiglu_nvfp4_quant_1pass_bf16`
  - `fdit_adaln_nvfp4_quant_1pass_bf16` (dual-span `[img, txt]` AdaLN + SmoothQuant + 1-pass NVFP4 in a single launch at arbitrary resolutions)
  - `fdit_detail::gated_res_adaln_nvfp4_quant_1pass_bf16` (0-ULP bit-exact fused `gated_residual_add + AdaLN + SmoothQuant + 1-pass NVFP4`)
  - `fdit_detail::swiglu_nvfp4_quant_1pass_coloff_bf16` (writes `[H/16 .. (H+mlp_h)/16)` directly beside fused `sage_attn` NVFP4 columns on FLUX.2 single blocks, skipping `4.15 GB` of `d_attn` BF16 traffic).
- **Step-0 Speculative 1-Pass SwiGLU Quantization (`default ON`, opt-out `FDIT_NO_SPEC_SWIGLU=1`):**
  - Quantizes Step-0 SwiGLU / Concat+SwiGLU in 1 pass using a power-of-2 speculative `ts0` (default **`0.5f = 1/2`**, covering `amax <= 1,344.0f` while preserving exact 3-bit FP8 E4M3 mantissas; override via `FDIT_SPEC_SWIGLU_TS`).
  - Simultaneously accumulates true row/CTA max via `warp_max_f32` + `s_w[8]` + 1 `atomic_max_pos_f32`/CTA to record exact `d_nv_layer_ts[slot] = true_ts * 1.25f` for subsequent steps.
  - Followed by a zero-host-sync GPU overflow fallback kernel (`if (!(ts > ts0)) return;`).
  - Saves `6.5 ms` (`FLUX.3`) / `14.9 ms` (`FLUX.2 Klein 9B`) on Step 0 **and improves PNG PSNR vs BF16-FA2 by `+1.00 dB`** (`27.41 → 28.41 dB`).
- **Persistent Disk-Cached `cuBLASLt` Autotune:** Sweeps `heur[0..15]` for large shapes (`M >= 512`, `K >= 8192 || N >= 9216`) with a strict `3%` hysteresis threshold and caches best algorithm IDs to `nvfp4_lt_v1.txt` (override path with `FDIT_NVFP4_ALGO_CACHE`).

### 3. Deterministic `SageAttn-2` + Sol/SpargeAttn (`fdit_sage_attn.cu`)
Zero-dependency, deterministic FlashAttention-2 with quantized inner loops (`head_dim == 128`, `0` floating-point `atomicAdd`):

- **`QK^T`:** `mma.sync.aligned.m16n8k32.s8` (K-mean smoothed, per-token INT8 `Q`/`K` scales).
- **`PV`:** `2×`-rate FP16-inner `mma.sync.m16n8k16` with overflow-guarded FP32 outer accumulator (`cos = 0.999987–0.999993` vs BF16 FlashAttention-2).
- **Throughput (`A100-SXM4-40GB`, `1410 MHz`):** `N=4608, H=24`: **`193.9 TFLOP/s` (`1.346 ms`, `1.82×` vs FA-2)**; `N=4608, H=32`: **`191.6 TFLOP/s` (`1.816 ms`, `1.79×` vs FA-2)**.
- **Fused QKNorm + 4D RoPE + In-Place INT8 `Q` Pre-Quantization (`qknorm_rope_4d_qkv_sage_stats_q_kernel`):**
  - Pre-quantizes `Q` in place (`128 B` vs `256 B` per token-head, saving `3.41 GB` DRAM over 4-step `FLUX.3`) while simultaneously computing `k_mean`, `v_max`, and zero-atomic left/right `q_summary` chunks (`t_per = ceil(N / n_chunks)` guarantees at most 2 chunks overlap any 128-token Q-tile → 0-ULP bit-exact for all `N`).
  - Parallel `qraw + kraw + vraw` loads preserve full DRAM MLP (`sm_80 REG=61 STK=0`, `sm_120 REG=72 STK=0`). Opt-out: `FDIT_NO_FUSE_SAGE_Q=1`.
- **0-ULP Fused NVFP4 1-Pass Output Epilogue (`sage_attn_int8_kernel<kUseSol, kPreQuantQ, kEmitNvfp4>`):**
  - Repurposes dead `smem_raw` as 8 warp-private `8×128` BF16 staging tiles (`2,048 B/warp = 16 KiB <= 24 KiB`) so all 32 lanes emit coalesced 64-byte `uint2` NVFP4 outputs and swizzled `UE4M3` block scales directly from attention at full **`2 CTAs/SM`** (`__launch_bounds__(256, 2)`).
  - Supports arbitrary output stride `out_ng` (`H/16` for `FLUX.3`, `(H+mlp_h)/16` for `FLUX.2` single blocks). Opt-out: `FDIT_NO_FUSE_ATTN_NVFP4=1`.
- **Sparse Modes:**
  - `FDIT_ATTN_SAGE_INT8_SOL`: Coarse block-skip when pooled score `< mean + sol_tau * std` (boundary blocks kept dense by default).
  - `FDIT_ATTN_SAGE_INT8_SPARGE`: Adds per-K-tile self-similarity guard (`||mean(K)|| / mean(||K||) < k_sim_thr`) to protect sharp ink lines, fine text, and architectural edges from false pruning.

### 4. Transformer Ops, BF16 FA-2 & W4A8/W6A8 (`fdit_flux3_ops.cu`, `fdit_int8_gemm.cu`)
- Pure BF16 `mma.sync.m16n8k16` FlashAttention-2 reference kernel (`fdit_flash_attn_qkv_bf16`).
- Vectorized `adaln_bf16_vec8_kernel` (`REG=40 STACK:0`) + hidden `gated_res_adaln_bf16`.
- Fused in-register `W4A8` (4-bit Lloyd-Max + FP8 `g16`) and `W6A8` (6-bit uniform + FP8 `g16`) dequant + IMMA INT8 GEMM (zero global unpack buffer when shapes are fuseable).
- `cuBLASLt` IMMA INT8 GEMM (`fdit_int8_gemm_bf16`) and hidden fused INT8-to-BF16 epilogue kernel.
- Capture-safe GPU-resident Euler integrator (`fdit_euler_step_f32_bf16`) and First-Block Cache L1 delta reducer (`fdit_fbc_delta_l1_bf16`).

### 5. Zero-cuDNN FLUX.2/3 VAE Decoder (`fdit_flux2_vae.cu`)
- **Winograd $F(2\times2, 3\times3)$ (`vae_wino23_*`):**
  - `FP16` (`C16F`) default-ON on consumer `sm_86/89/120+` (`+1.14 dB` higher PSNR vs BF16, `14.3%` faster); `BF16` (`C32F`) default-ON on datacenter `sm_80/90/100`.
  - `uint4` (`128-bit`) vectorized sparse `3×3` upsample input transform (`vae_wino23_up_input_u4_f16_kernel`, `sm_80 REG=61 STK=0`, `sm_120 REG=53 STK=0`, opt-out `FDIT_VAE_NO_WINO_U4=1`).
  - `float4` vectorized GroupNorm apply + optional fast SiLU on FP16 Winograd (`vae_apply_gn_rows_u4_kernel<FastSilu>`, `sm_120 REG=44/46 STK=0`).
  - Zero-atomic producer-fused GroupNorm-32 epilogues (`<HasRes, EmitGn>`) on **both** `FP16` and `BF16` Winograd output transforms (accumulate exact rounded BF16 outputs, `3 KiB` SMEM, deadlock-free partial-tile guard).
- **Implicit GEMM (`vae_conv3x3_igemm_bf16_kernel`):** Zero-atomic `+0 B` SMEM (`sA` reuse) fused GroupNorm-32 epilogue for `Cout=128`, closing `100%` (`3.50/3.50 GB`) of GN-32 DRAM re-reads at `1024²`.
- **In-Place Bottom-to-Top Upsample:** Eliminates `96.3%` (`~7.6 MiB` prefix vs `208 MiB` @ `1K`) of temporary D2D copy traffic (`FDIT_VAE_NO_INPLACE_UP=1` opts out).
- **Persistent Disk-Cached `cuBLASLt` Tuning:** Saves best batched Winograd / `mid.attn_1` algorithms to `vae_lt_v1.txt` (`FDIT_VAE_LT_NO_TUNE=1` skips warmup tuning for lowest cold-start).
- **Mode Selection (`FDIT_VAE_CONV_MODE`):** `auto` (default, mixes `wino` + `igemm` per layer shape) | `wino` | `igemm` | `im2col`.
