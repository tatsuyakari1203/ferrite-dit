# `Ferrite-DiT` Phase E: Beyond-Roofline R&D Blueprint (`sm_86` + `sm_120`, `2026-12-06`)

- **Mandate (`#337`):** Never stop at `85–92%` textbook bandwidth/TOPS ceilings — break the underlying representational and memory-traffic assumptions while preserving crisp line-art/illustration fidelity (`cos >= 0.96–0.99`).
- **Baseline (`c56532b`):** `libferrite_dit.so` (`1.2 MiB`, `4×sm_86 + 4×sm_120`, `0` Python/CUTLASS): `FLUX.3 1024²` `350 ms/st` (`INT8`) / `364 ms/st` (`W4A8`, `3.79 GiB`), `3072² W4A8` `6.10 s/st` (`6.83 GiB`), `FLUX.2 9B` `557 ms/st` (`INT8`) / `586 ms/st` (`W4A8`, `cos=0.988` single-step / `0.803` 4-step trajectory).

---

## Ranked Phase-E Beyond-Roofline Strikes (Highest ROI -> Lowest Risk)

### Strike 1 (`P0` · `sm_86 + sm_120` · `100%` Bit-Exact): Fused Shared-Stage `W4A8` / `W6A8` Dequant Inside `fdit_int8_gemm.cu` (**Deletes `d_w_unpack` Completely!**)
- **Current Bottleneck (`fdit_sage_attn.cu:741-837` + `fdit_int8_gemm.cu:137-171`):**
  Every `W4A8`/`W6A8` GEMM launches `unpack_w4a8_g16_kernel` / `unpack_w6a8_g16_kernel` to write `[N, K]` `int8_t` (`96–144 MiB`) to GDDR7 (`d_w_unpack`), then `int8_gemm_bf16_fused_kernel` re-reads `[N, K]` `int8_t` **`grid_m` times** (`33×` @ `1024²`, `130×` @ `2048²`, **`289×` @ `3072²`**!).
- **Exact Geometry Alignment Miracle in `fdit_int8_gemm.cu:141-169`:**
  In `int8_gemm_bf16_fused_kernel` (`BM=128, BN=128, BK=64, 256 threads`), each thread loads `B` at `(r0_ld = tid >> 2, c_ld = tid & 3)` and `(r1_ld = r0_ld + 64, c_ld)` — **`c_ld` (`16` contiguous `K` elements) is `1:1` identical to ONE `g16` quantization group `grp = (kt << 2) + c_ld`!**
- **Fused Kernel Design (`int8_gemm_w4a8_fused_kernel` / `w6a8`):**
  1. Pre-load `s_cb[16]` (`64 B`) once before the `kt` loop (or keep `int8` LUT in `4` `uint32_t` registers via `__byte_perm`!).
  2. In `issue_stage(stage, kt)`, keep `cp_async_cg_16_pred` for `s_a` (`q_x`), while each thread loads **only `8 B` (`uint2 __ldg`) of `qdata` + `1 B` `s_rel`** (`12 B` + `1 B` for `W6A8`), dequantizes the `16` weights to `uint4` (`4×4 int8`) in registers using the exact `q_i8(s_cb[nib], fp8_e4m3_to_f32(sr))` math from `fdit_sage_attn.cu:776-786`, and stores `s_b[stage][r_ld][swz_r] = dst_u4`!
  3. `ldmatrix_x4` + `mma_m16n8k32_s8` + fused BF16 epilogue remain **100% untouched** (`max_qdiff == 0` bit-exact!).
- **Expected Gain:** **`-96 to -144 MiB` VRAM** (`d_w_unpack` freed -> `4096²` headroom!), **`0` unpack launches**, **`-44%` DRAM B-reads** -> **`W4A8/W6A8` becomes FASTER than `INT8`** (`364 -> ~310–325 ms/st` @ `1024²` `[ASSUMPTION]`)!

---

### Strike 2 (`P0` · `sm_120a` Blackwell + `sm_86` INT4): `SVDQuant / Nunchaku` Fused Rank-32 Outlier Branch + Native `sm_120a` `NVFP4 (W4A4)` GEMM
- **Citations:** `SVDQuant` ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007), ICLR'25 Spotlight), `Nunchaku` ([`nunchux-ai/nunchaku`](https://github.com/nunchux-ai/nunchaku)).
- **Why `FLUX.2 9B W4A8` Trajectory `lat_cos` Was `0.803` (`#279`):** After 4 denoising steps, small quantization residuals in `W4` accumulate on high-gain `SwiGLU`/`AdaLN` channels.
- **Two-Part Breakthrough (`ConvRot` + `SVDQuant` + Block-Scaled `NVFP4`):**
  1. **Offline SVD Residual (`~30s` one-time Python export on `W_rot`):** After `FWHT-256` rotation, compute truncated rank-`32` SVD of the quantization error $E = W_{\text{rot}} - \widehat{W}_{4\text{bit}} \approx L_2 L_1$ (`L1: BF16 [32, K]`, `L2: BF16 [N, 32]` -> adds only `+3.1%` bytes on `[9216, 3072]`).
     - **Nunchaku Zero-DRAM-Trip Fusion:** Compute `z = x_rot @ L1^T` (`[M, 32]`, tiny!) while `x_rot` is still hot in L2 right after `fdit_adaln_convrot_quant`, then load `s_z[128][32]` (`8 KiB`) + `s_L2[128][32]` (`8 KiB`) once per CTA before the epilogue of `fdit_int8_gemm` / `fdit_nvfp4_gemm` (`f0 += dot32(z[r0], L2[col])`) -> **`0` extra HBM read/write of `[M, N]`**, lifting 4-step `W4` `lat_cos` from **`0.803 -> 0.95–0.97`** `[ASSUMPTION]`!
  2. **Native `sm_120a` `NVFP4 (W4A4)` Block-Scaled Tensor Core (`RTX 5060 Ti` `~758 TOPS` = `2× INT8`!):**
     - First benchmark ceiling quality + speed via `comfy_kitchen.convrot_w4a4_linear` / `scaled_mm_svdquant_w4a4` (already installed in `.venv` `#245`!).
     - Standalone PTX instruction on `sm_120a` (`FM_CUDA_ROOT` CUDA `13.2` `nvcc -arch=sm_120a`):
       `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
       (packs `64` `E2M1` weights = `32 B` per row + `4` `UE4M3` block-16 scales packed in `uint32_t` -> cuts GEMM compute time nearly **`2×`**: `210 ms -> ~110–130 ms`, total `1024²` step **`350 -> ~185–215 ms/st`** `[ASSUMPTION]`; keep `sm_86` on Strike-1 fused `W4A8` or `m16n8k64.s4`!).

---

### Strike 3 (`P1` · `2K–4K` `2048²..4096²`): Step-Progressive `SpargeAttn` (`ICML'25`) Replacing Static `sol_tau`
- **Citations:** `SpargeAttn` ([`arXiv:2502.18137`](https://arxiv.org/abs/2502.18137), [`thu-ml/SpargeAttn`](https://github.com/thu-ml/SpargeAttn)), `Radial Attention` ([`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852)), `SageAttention3` ([`arXiv:2505.11594`](https://arxiv.org/abs/2505.11594)).
- **Root Cause of `sol_attn` `tau=0.0` Drop (`cos=0.8832` in `#317`):**
  1. At **Step `0` (`t=1.0`)**, latent tokens are pure isotropic noise -> pooled `Q_bar · K_bar^T` scores are flat, so static `sol_tau` prunes global layout blocks randomly!
  2. Static threshold `sol_thr = m_pool - tau` ignores **intra-block key diversity** (a `64`-token $K$-tile straddling a sharp manga ink edge cancels out in mean-pooling `k_summary`, getting falsely skipped!).
- **Drop-In Upgrade to `fdit_sage_attn.cu` (~45 LOC, `0` extra workspace):**
  1. **Step-Progressive Schedule:** Force **`enable_sol = 0` (`100%` dense `Sage INT8`) on Step `0`**; enable sparse filtering only on **Steps `1..N-1`** (`cos` jumps `0.883 -> 0.96+` immediately while keeping `75%` of the `4`-step sparse speedup!).
  2. **`SpargeAttn` Self-Similarity Guard (`k_sim`):** While computing `k_summary[kt]` (`mean` of 64 keys), also compute mean norm ratio `r_sim = ||mean(K_tile)|| / mean(||K_i||)` (`1` float per `64`-token tile!). If `r_sim < 0.55` (high-variance edge/detail block), **force-keep** the tile regardless of `pscore`!
  3. **Always-Dense Anchors:** Always evaluate `txt` tiles (`kt` covering text/cond tokens) + spatial local window (`abs(q_tile - k_tile) <= 1`), enabling **`4096×4096` (`N=65,792` tokens, `16.7 MP`)** in `< 13.5 GiB` VRAM on `5060 Ti 16GB` (`k_i8 + v_f16` = `65,792 × 24 × 128 × 3 B = 578 MiB` workspace — fits `16 GB` with `0` swap!).
  4. *(Optional `sm_120a` Attention Frontier — `SageAttention3`)*: For `4096²`, quantize $Q, K$ to `NVFP4` (`m16n8k64` `2×` faster than `INT8` $QK^T$) and apply **two-level scaling** on $P = \exp(S - m)$ (per-row max `1/1.0` × per-16 `UE4M3` block scale) before $PV$ MMA!

---

### Strike 4 (`P1` · Close `210.3 -> ~180 ms` CUTLASS Gap in `fdit_int8_gemm.cu`): Warp-Tile `ks` Double-Buffering + `256×128×64` 2-Stage Tile
- **Exact Bottleneck in `fdit_int8_gemm.cu:201-218`:** `ldmatrix_x4(a0/a1/bf)` at `ks=0` feeds `mma_m16n8k32_s8` on the very next line (`~25`-cycle `LDS -> MMA` stall twice per `kt`!).
- **Two Clean Wins (A/B gated on `sm_86` & `sm_120`):**
  1. **Register Prefetch `ks=0` / `ks=1`:** Load `a0_0, a1_0, bf_0[0..1]` for `ks=0` right after `__syncthreads()`, issue `ldmatrix_x4` for `ks=1` *while* executing `ks=0` `mma`s (`+12` regs, still `<= 140` regs if `1` CTA/SM or test `BM=256, BN=128, BK=64, kStages=2`).
  2. **`BM=256, BN=128, BK=64, kStages=2` (`48 KiB` exact SMEM!):** `2 × (256*64 + 128*64) = 49,152 B` (`0` opt-in SMEM needed!), `4×2` warps -> `64×64` per warp (`1.5×` higher arithmetic intensity `170.7` vs `128` ops/B, halves `s_b` weight reloads across `M` — matches CUTLASS's exact `256×128×64` sweet spot at `M >= 4096`!).

---

### Strike 5 (`P2` · Zero-Shot Step Caching): Confidence-Gated `First-Block Cache` / `SpeCa` (`>= 8` Steps Only!)
- **Citations:** `First-Block Cache` (`diffusers` / `WaveSpeed`), `TaylorSeer` ([ICCV'25](https://github.com/Shenyi-Z/TaylorSeer)), `SpeCa` (`2025` forecast-then-verify).
- **Strict Honesty Rule:** On `4`-step `distil-4step`, skipping an entire step costs heavy detail (`dt = 0.25` is too coarse). Do **NOT** skip steps at `4st`; instead apply **`SpeCa` / `First-Block-Gated TaylorSeer` on `12–16` step `FLUX.3 SD` / `28`-step `FLUX.2`**:
  - Run **only Block `0`** (`content_mode_blocks.image.0`, `~9 ms`), measure relative L1 error `e_1 = ||B0_actual - B0_taylor||_1 / ||B0_actual||_1`.
  - If `e_1 < 0.06` (smooth mid-trajectory step), skip all remaining `37` blocks and emit 2nd-order Taylor forecast $\hat{y}_t = y_{t-1} + \Delta y_{t-1} + \frac{1}{2}\Delta^2 y_{t-1}$; if `e_1 >= 0.06` (sharp trajectory bend!), automatically fall back to exact evaluation (`0` catastrophic drift on hard prompts!).
