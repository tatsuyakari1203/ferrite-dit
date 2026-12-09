# CUDA Kernels Reference

All CUDA kernels in `cuda/src/` compile cleanly with zero warnings across `sm_80` (Ampere datacenter), `sm_86` (Ampere consumer), `sm_89` (Ada), and `sm_120` (Blackwell consumer) using C++17 / CUDA 17 with only `CUDA::cudart` and `CUDA::cublasLt`.

## Static Resource Audit (`cuobjdump -res-usage`, quad-arch `sm_80;86;89;120`)

| Architecture | Target GPUs | Kernel Instances | `LOCAL:0` | Notes |
|---|---|---:|---:|---|
| `sm_80;86;89;120` (quad-arch, `5d22da7`) | A100 · RTX 30 / 40 / 50 series | **`1716`** | **`1716 / 1716` (100%)** | Zero local-memory spills across all kernel instances |
| Historical triple-arch audit (`c0edc7a`, `sm_80;86;120`) | A100 · RTX 30 · RTX 50 | `128` | `128 / 128` (100%) | `STACK:0`: `128/128` on `sm_80` & `sm_86`; `122/128` on `sm_120` (`12/12` GEMM + `3/4` Sol/SpargeAttn `STACK:0`) |

Dynamic symbol table (`nm -D --defined-only libferrite_dit.so`): **exact `385 / 385` `FDIT_API` `T` symbols** across `55` public headers compiled from `63` pure-CUDA/C++ sources (incl. the Qwen-Image-2.1 stack headers `fdit_qwen21_tokenizer.h`, `fdit_qwen3vl_te.h`, `fdit_qwen21_vae.h`, `fdit_qwen21_dit.h`, `fdit_qwen21_fun_ctrl.h`, `fdit_qwen21_pipeline.h`, plus `fdit_optical_sculpt.h`, `fdit_dodge_burn_v2.h`, and the Wave FD-W25 `fdit_skin_blotch_v8.h` / `fdit_roi_chain_lock.h` / `fdit_lens_match.h`; `0` leaked internal symbols; Rust parity gate `w2_full_ffi_parity.rs`: `385/385`, `0` missing, `0` local/stack spills), `1716 / 1716 LOCAL:0` kernel instances on `sm_80;86;89;120`.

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
- **FP8-PV QMMA variant (Wave FD-W12a, `bb0fe6e`, #352-r2):** `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` FP8-PV path with `S_P=64`, `S_V=4`, m-shift for `l>64`, and `8×` packed `cvt_f32x4_e4m3x4`. Live RTX 5060 Ti ABBA (`D=128`):

| Config | Baseline → FP8-PV (`ms`) | Throughput | Speedup |
|---|---|---:|---:|
| `N=1024 H=24 sol=0` | `0.255 → 0.188` | `68.4 TFLOP/s` | **`1.355×`** |
| `N=2048 H=24 sol=0` | `0.720 → 0.598` | `86.1 TFLOP/s` | **`1.203×`** |
| `N=4096 H=24 sol=0` | `2.378 → 1.875` | `109.9 TFLOP/s` | **`1.268×`** |
| `N=8192 H=24 sol=0` | `8.543 → 6.549` | `125.9 TFLOP/s` | **`1.304×`** |
| `N=4096 H=30 sol=0` | `2.932 → 2.310` | `111.6 TFLOP/s` | **`1.269×`** |
| `N=4096 H=24 sol=1` (SOL sparse) | `1.448 → 1.261` | `163.5 TFLOP/s` | **`1.148×`** |

  Accuracy `cos = 0.9993–1.000000`, `0 B` leak, `LOCAL:0` across all `164` kernel variants on `sm_80;86;89;120`; `STACK:0` on all dense `sm_120`/`sm_80`/`sm_86` variants.
- **Throughput (`A100-SXM4-40GB`, `1410 MHz`):** `N=4608, H=24`: **`193.9 TFLOP/s` (`1.346 ms`, `1.82×` vs FA-2)**; `N=4608, H=32`: **`191.6 TFLOP/s` (`1.816 ms`, `1.79×` vs FA-2)**.
- **Fused QKNorm + 4D RoPE + In-Place INT8 `Q` Pre-Quantization (`qknorm_rope_4d_qkv_sage_stats_q_kernel`):**
  - Pre-quantizes `Q` in place (`128 B` vs `256 B` per token-head, saving `3.41 GB` DRAM over 4-step `FLUX.3`) while simultaneously computing `k_mean`, `v_max`, and zero-atomic left/right `q_summary` chunks (`t_per = ceil(N / n_chunks)` guarantees at most 2 chunks overlap any 128-token Q-tile → 0-ULP bit-exact for all `N`).
  - Parallel `qraw + kraw + vraw` loads preserve full DRAM MLP (`sm_80 REG=61 STK=0`, `sm_120 REG=72 STK=0`). Opt-out: `FDIT_NO_FUSE_SAGE_Q=1`.
- **0-ULP Fused NVFP4 1-Pass Output Epilogue (`sage_attn_int8_kernel<kUseSol, kPreQuantQ, kEmitNvfp4>`):**
  - Repurposes dead `smem_raw` as 8 warp-private `8×128` BF16 staging tiles (`2,048 B/warp = 16 KiB <= 24 KiB`) so all 32 lanes emit coalesced 64-byte `uint2` NVFP4 outputs and swizzled `UE4M3` block scales directly from attention at full **`2 CTAs/SM`** (`__launch_bounds__(256, 2)`).
  - Supports arbitrary output stride `out_ng` (`H/16` for `FLUX.3`, `(H+mlp_h)/16` for `FLUX.2` single blocks). Opt-out: `FDIT_NO_FUSE_ATTN_NVFP4=1`.
- **Sparse Modes (`d_sol_tau` CUDA Graph-Compatible):**
  - `FDIT_ATTN_SAGE_INT8_SOL`: Coarse block-skip when pooled score `< mean + eff_tau * std` (boundary blocks kept dense by default). Accepts optional device scalar `d_sol_tau` (`__ldg(d_sol_tau)`) via hidden `fdit_detail` helpers so progressive ramps (`--prog-ramp` / `--prog-sparge`) replay a single captured CUDA Graph across varying `sol_tau` steps.
  - `FDIT_ATTN_SAGE_INT8_SPARGE`: Adds per-K-tile self-similarity guard (`||mean(K)|| / mean(||K||) < k_sim_thr`) to protect sharp ink lines, fine text, and architectural edges from false pruning.

### 4. Transformer Ops, BF16 FA-2 & W4A8/W6A8 (`fdit_flux3_ops.cu`, `fdit_int8_gemm.cu`)
- Pure BF16 `mma.sync.m16n8k16` FlashAttention-2 reference kernel (`fdit_flash_attn_qkv_bf16`).
- Vectorized `adaln_bf16_vec8_kernel` (`REG=40 STACK:0`) + hidden `gated_res_adaln_bf16`.
- **Fused In-Register `W4A8` & `W6A8` IMMA GEMMs (`w4a8_gemm_bf16_fused_kernel`, `w6a8_gemm_bf16_fused_kernel`, `FDIT_LOW_VRAM=1`):**
  - `W4A8` precomputes an exact 4 KiB SMEM LUT `s_lut[256][16]` once per CTA using warp-register shuffle codebook lookup (zero `s_cb` bank conflicts; eliminates FP8 decode, FMUL, FRND, F2I, and per-element `isfinite` from the K-loop), then unpacks 4 nibbles in 6 ALU ops (`3× prmt.b32 + shl + 2× lop3.b32 0xE4`) overlapped inside the IMMA K-loop on `sm_80/86` (`36 KiB` SMEM → `2 CTAs/SM`, `12/12` GEMM kernels `REG<=128 STACK:0 LOCAL:0` across `sm_80;86;120`).
  - `W6A8` uses branchless bit-exact `fp8_e4m3_to_f32` + zero-`I2FP` IEEE-754 `2^23` magic + exact `fmaf` + `cvt.rni.s32.f32` + `__byte_perm` packing with consecutive B-register `ldmatrix` layout.
  - Verified on RTX 3060 `sm_86`: **`70.2 TOPS`** (`4608×16384×4096`), **`1.77×`** faster on `4096³` (`1.972 ms` vs `3.488 ms`), **`1.36×`** faster E2E 4-step FLUX.3 W4A8 DiT (`3,953 → 2,914 ms`, within `+6.5%` of `d_w_unpack` while saving `54–96 MiB` VRAM, **0-ULP bit-exact**).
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
- **Per-Tile CUDA Graph Cache (`FDIT_VAE_CUDA_GRAPH`):** 8-entry LRU graph cache keyed by tile geometry, GroupNorm mode/alpha, output mode, and runtime env signature; warms `cuBLASLt` `algo_cache` eagerly on tile 0, hoists prior-tile `ev_d2h_done` wait outside capture, and automatically accelerates multi-tile 4K decodes (`-114..-119 ms` on RTX 3060 WDDM, `0 B` extra VRAM, 100% bit-exact; unset = auto multi-tile only, `1` = all tiles, `0` = off).
- **Mode Selection (`FDIT_VAE_CONV_MODE`):** `auto` (default, mixes `wino` + `igemm` per layer shape) | `wino` | `igemm` | `im2col`.

---

## New Kernel Modules (Waves 1–9, `5d22da7` .. `988d181`)

Quad-arch build (`sm_80;86;89;120`), exact `385/385` `FDIT_API` exports across `55` public headers compiled from `63` pure-CUDA/C++ sources (parity gate `w2_full_ffi_parity.rs`, `0` missing), `1716/1716 LOCAL:0` (quad-arch audit at `5d22da7`; Waves FD-W7–W9 kernels keep `STACK:0`/`LOCAL:0`):

| Module | File(s) | Role |
|---|---|---|
| `fdit_qwen3_te` | `fdit_qwen3_te.cu` | Native zero-Python Qwen3 TE (`4B` / `8B` / `32B AWQ`; NVFP4/FP8/BF16/W4A8, resident + `<300 MiB` stream) |
| `fdit_seedvr2` + `fdit_seedvr2_vae` | `fdit_seedvr2.cu`, `fdit_seedvr2_vae.cu` | SeedVR2 `3B` / `7B-sharp` 1-step super-resolution DiT + VAE |
| `fdit_minimax_h3` + `fdit_minimax_vae` | `fdit_minimax_h3.cu`, `fdit_minimax_vae.cu` | MiniMax H3 `20B W4A8` Image T2I DiT + 24L ViT VAE |
| `fdit_darkroom_fx` | `fdit_darkroom_fx.cu` | Darkroom Post-FX, Optical V4.1/V4.2 chain, VAE Despike, anti-plastic rubric |
| `fdit_optical_v4` | (via `fdit_darkroom_fx.cu`, `fdit_optical_v4.h`) | Optical V4.2 3D-Pop finishes & rubric exports |
| `fdit_optical_latents` | `fdit_optical_latents.cu` | FK Steering, FluxSpace, ConceptAttention latent kernels |
| `fdit_edit_ops` | `fdit_edit_ops.cu` | E1-v2c Inpaint / Outpaint / Attentive Eraser / LanPaint-RF |
| `fdit_alpha_decoder` | `fdit_alpha_decoder.cu` | AlphaAnything + MLFE matting decoder (FP16 NHWC) |
| `fdit_samplers` | `fdit_samplers.cu` | 8 samplers / 7 schedulers / CFG-Zero* / APG / FreSca guidance + TaylorSeer / MagCache step-cache + Heun\+\+ / `res_3s` / GITS (Wave FD-W9) |
| `fdit_face_roi` | `fdit_face_roi.cu` | BlazeFaceFullRange face+landmark detector & Optical V4.2 Face-ROI emitter (IoU `0.9981`, `STACK:0`) |
| `fdit_zimage` | `fdit_zimage.cu` | Z-Image-Turbo / Base / Edit 6B S3-DiT engine (Apache-2.0; Wave FD-W7d live-verified: resident INT8 ConvRot + NVFP4 Schema A/B TC GEMM, `0.998 s` warm load, `3.91 s` DiT, `6.66 GiB` VRAM) |
| `fdit_depth` | `fdit_depth_moge2.cu`, `fdit_depth_bokeh.cu` | MoGe-2-ViT-S metric depth + physical linear-light optical bokeh (Wave FD-W10a/b/c; CUDA-Graph zero-alloc bokeh, `STACK:0`/`LOCAL:0`, `0 B` leak; Wave FD-W12b `e0a8b9f`: zero-trig half-plane polygonal bokeh, tiered compile-time unroll `4/8/16/32`, `sqrtf(t2)` removal — live RTX 5060 Ti ABBA **`2.51×`** @ `r=18 blades=6` (`17.488 → 6.977 ms`, `-60.1%`) & **`2.49×`** @ `r=64 blades=6` (`217.124 → 87.110 ms`, `-59.9%`), `max_abs <= 2.98e-7`, `96/96 PASS`, `LOCAL:0` across `sm_80;86;89;120`, `0 B` VRAM leak) |
| `fdit_lora_fold` | `fdit_lora_fold.cpp` | ConvRot LoRA folder runtime |
| `fdit_ben3` | `fdit_ben3.cu`, `fdit_ben3.h` | PramaLLC/BEN3 DINOv3+DPT multi-hypothesis foreground matting (Wave FD-W11; 4 exports, 253 → 257) |
| (edit/sampler extensions) | `fdit_edit_ops.cu`, `fdit_samplers.cu` | Training-free flow-matching edit & self-localized editing — FCEdit & DecFlowEdit (Wave FD-W12; 257 → 263) |
| (darkroom extensions) | `fdit_darkroom_fx.cu` | 1D Wasserstein OT histogram tone transfer + 3D pixel relighting upgrades (Wave FD-W13; 263 → 267) |
| `fdit_helmlab` | `fdit_helmlab.cu`, `fdit_helmlab.h` | 15-stage analytical uniform perceptual color space + Rust FFI (Wave FD-W14; 267 → 271) |
| `fdit_pore_graft` | `fdit_pore_graft.cu`, `fdit_pore_graft.h` | Band-0 UHF pore graft + COFb chroma-gated Oklch + Rust FFI (Waves FD-W15a/b; 271 → 277; live RTX 5060 Ti **41.86 ms** @ 26 MP Pore Graft, **2.41 ms** @ 26 MP COFb) |
| (MoGe-2 encoder) | MoGe-2 projection | Coalesced 16×16 SMEM tiling for MoGe-2 encoder projection (Wave FD-W15c) |
| `fdit_halo_3d` | `fdit_halo_3d.cu`, `fdit_halo_3d.h` | Pure-CUDA 3D angel-halo + Rust FFI (Wave FD-W16a; 277 → 279; live RTX 5060 Ti **0.381 ms** @ 26 MP, 0-ULP outside ROI, 11/11 FFI parity) |
| (MoGe-2 convt) | MoGe-2 k_convt2x2 | Coalesced 16×16 `[16][17]`-padded smem GEMM, grid.z=4, 0 spills (Wave FD-W16d, #402 `de926e4`; **96/96** live RTX 5060 Ti test_depth_bokeh PASS, depth_cos=1.000000) |
| (Z-Image CFG) | Z-Image sampler loop | Persistent d_zero_cap: zero per-step cudaMalloc/cudaFree inside fdit_zimage_sample_f32 CFG loop (Wave FD-W16e, #399 `709b928`; test_zimage PASS) |
| `fdit_qwen21_tokenizer` | `fdit_qwen21_tokenizer.cpp`, `.h` | Zero-dep pure-C++17 Qwen3-VL BPE tokenizer + chat template/vision-span packer (FD-Q21-W5d; 5 exports; 41.4 ms load, 0.22 ms/320-tok encode, 52/52 HF/ComfyUI parity, 15/15 vision-grid match) |
| `fdit_qwen3vl_te` | `fdit_qwen3vl_te.cu` | Pure-CUDA Qwen3-VL-8B 27L ViT + DeepStack + 36L LLM streaming TE (FD-Q21-W4; 5 exports; 1.36 s text / 1.75 s vis+txt @ 152–156 MiB, 16×–35× faster than ComfyUI, cos≥0.999519, 0 B leak) |
| `fdit_qwen21_vae` | `fdit_qwen21_vae.cu` | Pure-CUDA 64-ch 16× RGBA WanVAE & Texture-Fix VAE (FD-Q21-W1; 5 exports; rFID 2.06, encode 30.2 ms cos=0.999986, decode 105.4 ms cos=0.999869, 1520 MiB, 0 B leak) |
| `fdit_qwen21_dit` | `fdit_qwen21_dit.cu` | Pure-CUDA 7B INT8-ConvRot 32-layer DiT (FD-Q21-W2/W5c; 6 exports; Base cos=0.998422, Turbo cos=0.998737, Prefix KV Cache bit-exact HIT==MISS 0.000e+00, 72.6 ms/step cached, 7346 MiB, FditQwen21BlockHookFn) |
| `fdit_qwen21_fun_ctrl` | `fdit_qwen21_fun_ctrl.cu` | Pure-CUDA 129-ch FunControlNet Union Inpaint + ControlNet (FD-Q21-W3/W3b; 6 exports; IMMA TC 651×, 12.28 ms all 16 blocks vs PyTorch 17.31 ms = 1.41×, cos=0.999631, 254 MiB streaming) |
| `fdit_qwen21_pipeline` | `fdit_qwen21_pipeline.cu` | Zero-Python E2E orchestrator + LoRA fold + live FunControlNet + zero-reload batch (FD-Q21-W5b/W5c/W7; 4 exports; 512×512 8-step Turbo 9.05 s @ 7.23 GiB, 256×256 warm 4.55 s, FCN E2E 7.57 GiB peak, 0 B leak; `fdit_qwen21_pipeline_run_batch_f32`: 2.04×–2.74× throughput, 4/4 bit-exact parity incl. CFG=2.0) |
| `fdit_optical_sculpt` | `fdit_optical_sculpt.cu`, `.h` | Zero-silhouette-mask optical 3D sculpt (FD-W24a; 2 exports; 8.11 ms @ 26MP = 220× faster than PyTorch, 2.10× fabric-fold relief, CUDA Graph replay PASS, 0 B leak) |
| `fdit_dodge_burn_v2` | `fdit_dodge_burn_v2.cu`, `.h` | Zero-halo OKLab Dodge & Burn v2 with fixed-L gamut bisection (FD-W21d-v2; 2 exports; 3.33 ms @ 26MP) |
| (Wave-19..23 pro suite) | `fdit_auto_balance.cu` … `fdit_white_balance.cu` | Pro Color/Retouch suite incl. dehaze_clarity **12.65 ms**, guided_diff_mask **14.89 ms**, local_tonemap **8.57 ms**, skin_retouch **8.69 ms** @ 26MP |
| `fdit_skin_blotch_v8` | `fdit_skin_blotch_v8.cu`, `.h` | Pure-CUDA V8 3-band OKLab optical skin-blotch evening with He & Sun `s=4` Fast Guided Filter & exact `0-ULP` chain shield (Wave FD-W25; 2 exports; **15.32 ms @ 26MP**, **104/104** PASS, **9/9** kernels `STACK:0/LOCAL:0`, **0 B** leak) |
| `fdit_roi_chain_lock` | `fdit_roi_chain_lock.cu`, `.h` | Pure-CUDA `0-ULP` post-composite chain & 16-shape (rect + rotated ellipse) ROI restorer + feathered protect mask (Wave FD-W25; 3 exports; **0.85–2.37 ms @ 26MP**, **76/76** PASS, **3/3** `STACK:0/LOCAL:0`, CUDA Graph PASS) |
| `fdit_lens_match` | `fdit_lens_match.cu`, `.h` | Pure-CUDA 4-stage `13→27mm` optical lens match (Wave FD-W25; 2 exports; **12.975 ms @ 26MP**, **123/123** PASS, **6/6** kernels `STACK:0 / LOCAL:0`, `1.6e-6` CPU golden parity; FD-W25m `8c1104c`: split `fd_lm_atan2` domain fold at `tan(pi/8)` eliminating axis hue drift — `max|out-in| = 2.086e-6` zero-op, `1.967e-6` vs true `std::atan2`) |
| (MoGe-2 convt fused) | MoGe-2 k_convt2x2 | Fused 4-parity SMEM register-tiled optimization (Wave FD-W25k, `980b245`; `cuda/tests/test_moge2_convt2x2.cpp`): live RTX 5060 Ti ABBA **2.86×** @ `74×74 Ci=256 Co=128` (`1.034 → 0.362 ms`) & **2.92×** @ `148×148 Ci=128 Co=64` (`1.039 → 0.356 ms`), `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS |
| (MoGe-2 conv3x3) | MoGe-2 k_conv3x3 | SMEM halo-tiled optimization: **4.21×** @ `148×148 Ci=128 Co=128` & **4.12×** @ `296×296 Ci=64 Co=64` on RTX 5060 Ti (Wave FD-W25; **300/300** PASS, `STACK:0/LOCAL:0`, MSVC-portable) |
| (MoGe-2 gemm TF32 TC) | MoGe-2 k_gemm | Pure-PTX TF32 tensor-core optimization (Wave FD-W25q, `a3a2589`; `cuda/tests/test_moge2_gemm.cpp`): replaces the `64x64x8` FP32 scalar-tiled `k_gemm` (195 calls/inference) with `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`BM=BN=64, BK=16`, `128` threads / `4` warps `2x2`, pre-converted `uint32_t` TF32 SMEM, hoisted warp fragments, FP32 accumulation) — live RTX 5060 Ti interleaved ABBA **1.99×** @ `1370x1536x384` (`mode=1` GELU, `0.205 → 0.103 ms`) & **1.96×** @ `1370x384x1536` (`mode=2` LayerScale+Res, `0.221 → 0.113 ms`), `70` regs, `10,240 B` SMEM, `0 B` stack/spills (`STACK:0/LOCAL:0`), **479/479** checks PASS, E2E vs PyTorch GT `depth_cosine = 1.000000` / `mask_mae = 5.605e-07` |
| (depth bokeh SoL) | fdit_depth_bokeh | Silicon speed-of-light optimization (Wave FD-W26a, `da5a2ac`; `cuda/tests/test_depth_bokeh_sol.cpp`): zero ABI / zero workspace-size change (`fdit_depth_bokeh_ws_bytes(w, h) = w * h * 4 * sizeof(float)`) — linear `{r, g, b, coc}` packed into `float4` workspace (`LDG.128` single-load taps), `dim3(32, 4)` warp-row gather tiling, exact circular chord `xspan` loop, pre-load polygonal iris rejection, `proj_max_n<3, true>` for 6-blade apertures, `__all_sync` warp-uniform in-focus fast path, exact 4-way quadrant symmetry `(+-dx, +-dy)` — live RTX 5060 Ti interleaved ABBA **1.86×** (`1.858×`) @ `1920x1080 r=18 blades=6` (`9.229 → 4.967 ms`) & **2.35×** (`2.349×`) @ `1024x1024 r=24 blades=0` (`6.473 → 2.756 ms`), `48` regs (down from `60`), `0 B` stack/spills (`STACK:0/LOCAL:0`), **95/95** SoL checks + **96/96** full depth/bokeh integration suite PASS |
| (MoGe-2 enc-proj TF32 TC) | MoGe-2 k_enc_proj | Pure-PTX TF32 tensor-core fused dual-GEMM (Wave FD-W26c, `178a03a`; `cuda/tests/test_moge2_encproj.cpp`): one `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` fused dual-GEMM replacing the pre-FD-W26c `16x16` baseline path — live RTX 5060 Ti interleaved ABBA **5.87×** @ `P=576` (`0.246 → 0.042 ms`) & **10.58×** @ `P=1369` (`0.589 → 0.056 ms`), `63` regs, `10,240 B` SMEM, `0 B` stack/spills (`STACK:0/LOCAL:0`), **57/57** checks PASS (exact-integer `0.0`, CLS-row NaN isolation, poisoned CUDA Graph replay) |
| (MoGe-2 flash attn TF32 TC) | MoGe-2 k_moge2_flash_attn | Pure-PTX TF32 tensor-core fused Multi-Head FlashAttention-2 (Wave FD-W26d, `345f148`; `cuda/tests/test_moge2_flash_attn.cpp`): replaces the per-ViT-block 19-kernel sequence (`k_split_qkv` + `6` heads × [`Q@K^T` GEMM + `k_softmax` + `P@V` GEMM]) with ONE single `cudaLaunchKernel` and ZERO `T x T` DRAM score-matrix traffic (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P` into MMA A fragments, `Ks_u32[32][68]` + transposed `Vs_T_u32[64][36]` = `17,920 B` SMEM with 0-way bank conflicts, `sm<80` scalar fallback) — live RTX 5060 Ti interleaved ABBA vs VERBATIM 19-kernel TF32 ref **5.23×** @ `T=577` (`0.276 → 0.053 ms`) & **3.67×** @ `T=1370` (`0.704 → 0.192 ms`), `125` regs, `0 B` stack/spills (`STACK:0/LOCAL:0`), **122/122** checks PASS, E2E vs PyTorch GT `depth_cosine = 1.000000` / `mask_mae = 8.637e-07` |
| (MoGe-2 conv3x3 TF32 TC) | MoGe-2 k_conv3x3 | Pure-PTX TF32 tensor-core halo-tiled implicit-GEMM (Wave FD-W26f, `226aff8`; `cuda/tests/test_moge2_conv3x3_tf32.cpp`): upgrades the FD-W25b halo-tiled `k_conv3x3` to `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`dim3(128)` = `4` warps, M=64 8x8 spatial tile x N=32 Co x BK=16 Ci, `sIn[10][10][20]` + `sW[32][9][20]` = `31,040 B` SMEM with 0-way bank conflicts, `float4` fast path, `sm<80` scalar fallback) — live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26f FD-W25b baseline **2.07×** @ `148x148 Ci=128 Co=128` (`1.086 → 0.526 ms`, ~`8.7×` over original naive kernel) & **1.93×** @ `296x296 Ci=64 Co=64` (`1.109 → 0.573 ms`, ~`8.0×` over original naive kernel), `64` regs, `0 B` stack/spills (`STACK:0/LOCAL:0`), **215/215** checks PASS (160/160 exact-integer `0.0` across all 8 relu/add_res/pre_relu combos, NaN 3x3 neighborhood isolation, poisoned CUDA Graph replay), E2E vs PyTorch GT `depth_cosine = 1.000000` / `mask_mae = 8.523e-07` |
| (MoGe-2 convt TF32 TC) | MoGe-2 k_convt2x2 | Pure-PTX TF32 tensor-core fused 4-parity GEMM (Wave FD-W26g, `946f0a3`; `cuda/tests/test_moge2_convt2x2_tf32.cpp`): upgrades the FD-W25k 4-parity scalar `k_convt2x2` to `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`dim3(128)` = `4` warps with 1 warp per parity s=0..3, TM=32 x TN=32 x TK=16, shared `sA[32][20]` + `sW[4][32][20]` = `12,800 B` SMEM with 0-way bank conflicts, hoisted `af[2][4]`/`bf[4][2]`, `sm<80` scalar fallback) — live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26g FD-W25k scalar baseline **3.47×** @ `74x74 Ci=256 Co=128` (`0.357 → 0.103 ms`, ~`10.1×` over original grid.z=4 kernel) & **3.28×** @ `148x148 Ci=128 Co=64` (`0.354 → 0.108 ms`, ~`9.4×` over original grid.z=4 kernel), `80` regs, `0 B` stack/spills (`STACK:0/LOCAL:0`), **70/70** checks PASS (w25k bridge bit-exact, 24/24 exact-integer `0.0`, exact 2x2 NaN block isolation, poisoned CUDA Graph replay), E2E vs PyTorch GT `depth_cosine = 1.000000` / `mask_mae = 8.635e-07` |
| (BEN3 flash attn TF32 TC) | BEN3 k_attn | Pure-PTX TF32 tensor-core FlashAttention-2 (Wave FD-W26i, `ad028e5`; `cuda/tests/test_ben3_flash_attn.cpp`): replaces the scalar per-thread FMA `k_attn` with `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P`, `17,920 B` SMEM down from `39,296 B`, 0-way bank conflicts, `sm<80` fallback) — live RTX 5060 Ti ABBA vs verbatim pre-FD-W26i scalar SMEM `k_attn_ref` **4.24×** @ `T=1029` (12 heads × 64d, `0.943 → 0.222 ms`) & **4.66×** @ `T=4101` (full `1024x1024` DINOv3 ViT-B/16, `13.618 → 2.925 ms`), `127` regs, `0 B` stack/spills (`STACK:0/LOCAL:0`), `0` leaked global symbols, **31/31** checks PASS (bit-exact integer parity, boundary `T=1..65`, NaN isolation, poisoned CUDA Graph replay), E2E vs PyTorch GT `alpha cosine = 1.000000` / `mae = 0.000005` |
| (BEN3 TF32 cuBLASLt GEMM) | BEN3 gemm_bias / gemm_nobias | cuBLASLt TF32 tensor-core GEMMs (Wave FD-W26k, `e60c1b7`; `cuda/tests/test_ben3_tf32_gemm.cpp`): upgrades BOTH `gemm_bias()` (all 12 DINOv3 ViT-B/16 encoder blocks) and `gemm_nobias()` (DPT conv-as-GEMMs) to `CUBLAS_COMPUTE_32F_FAST_TF32` on SM>=80 with automatic per-plan fallback to `CUBLAS_COMPUTE_32F` on pre-Ampere GPUs or unsupported shapes plus runtime exact-FP32 opt-out `FDIT_BEN3_FP32_EXACT=1` — live RTX 5060 Ti interleaved ABBA (8 timed runs/mode on non-blocking stream) warm E2E `1024x1024` **358.21 → 278.42 ms** (**1.287×** on top of FD-W26i; ~**1.86×** vs pre-FD-W26i `516.9 ms`), cold first-infer E2E **516.9 → 405.0 → 324.2 ms**, **53/53** checks PASS, accuracy vs PyTorch GT `alpha cosine = 1.000000` / `mae = 0.000012`, dual `0x5A`/`0xA5` cutout poison audit `0/0`, `cutout alpha cosine = 0.998021`, `0 B` stack/spills (`STACK:0/LOCAL:0`) |
| (BEN3 decoder DPT/mask-head opt) | BEN3 decoder DPT & mask head | Decoder memory-bottleneck elimination (Wave FD-W26n, `1a504eb`; `cuda/tests/test_ben3_decoder_opt.cpp`): coalesced `t`-innermost `k_col_build_coal` (`32` regs, `0 B` stack/spills) writing col-major `[T, R]` `ld=T` paired with `TRANSA=N` cuBLASLt TF32 GEMMs (`cplans` keyed by `{Trows, R, Co, ldC, transA}`) + zero-`im2col` direct `Conv1x1` fast path (`TRANSA=N` directly on NCHW `src`, zero `S_GCOL` scratch) covering all 4 FFB `out_conv` layers (`64^2..512^2`) and `mask_heads.2` (`1024^2`) + exact load-time `#4p` weight repacking + single-`3x3` coalesced gather + cuBLASLt GEMM + fused `k_pixel_shuffle_2x2_bias_relu` (`28` regs, `0 B` stack/spills) replacing the `8.59 GB` 75%-zero `ConvT4x4 s2 p1` im2col in `seg_head.mask_head.upsample_2x.0` (`7.1×` less COL DRAM traffic) + fused trailing mask_head ReLUs (`upsample_2x.2` and `mask_heads.0` via `relu_out=1`) with runtime A/B opt-out `FDIT_BEN3_DECODER_LEGACY=1` — live RTX 5060 Ti interleaved ABBA (8 timed runs/mode on non-blocking stream) warm E2E `1024x1024` **277.01 → 202.05 ms** (**1.371×** on top of FD-W26k; **2.56×** total vs pre-FD-W26i `516.9 ms`), cold first-infer E2E **516.9 → 405.0 → 324.2 → 244.5 ms**, **33/33** + **32/32** checks PASS, `fast_vs_legacy cosine = 1.00000000` / `mae = 0.00000049`, accuracy vs PyTorch GT `alpha cosine = 1.000000` / `mae = 0.000012`, dual `0x5A`/`0xA5` cutout poison audit `0/0`, `cutout alpha cosine = 0.998021`, all kernels `STACK:0/LOCAL:0`, **0 B** VRAM leak |

Plus: **S=4608 token-chunked SwiGLU MLP** scratch (Wave 2B, `kMlpChunkRows=4608` across FLUX.3/FLUX.2 double, single, and Ref-KV blocks; `1024²` stays unchunked, bit-exact), native **VAE encoder**, and **O(1) 8K row-strip** streaming (`0.889 GiB`).
