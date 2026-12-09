<div align="center">

<a href="https://github.com/tatsuyakari1203/ferrite-dit">
  <img src="docs/assets/logo.svg" alt="Ferrite-DiT" width="420" />
</a>

### Pure C++/CUDA FLUX Inference for Consumer GPUs

*Sub-second `1024×1024` generation · Seamless `4K` decoding in `0.63 GiB` VRAM · Zero Python, PyTorch, or cuDNN during diffusion &amp; image decoding.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-F97316?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-Ampere%20%7C%20Ada%20%7C%20Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/CUDA_KERNELS.md)
[![Platforms](https://img.shields.io/badge/OS-Linux%20%7C%20Windows-38BDF8?style=flat-square)](docs/BUILD_AND_USAGE.md)
[![Runtime](https://img.shields.io/badge/DiT%20%2B%20VAE-Zero%20Python%20%2F%20cuDNN-0F172A?style=flat-square)](docs/ARCHITECTURE.md)
[![Determinism](https://img.shields.io/badge/Output-100%25%20Deterministic-34D399?style=flat-square)](docs/STRESS_AND_BENCHMARK_REPORT.md)

<p>
  <a href="#showcase-gallery">Gallery</a> &nbsp;·&nbsp;
  <a href="#performance--memory">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#which-gpu-do-i-need">Which GPU?</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#supported-models--roadmap">Models</a> &nbsp;·&nbsp;
  <a href="#documentation">Docs</a>
</p>

<img src="docs/assets/hero_banner.jpg" alt="Ferrite-DiT Live Showcase — Editorial Portrait, Parisian Café at Dusk, Porcelain Kintsugi Bowl, Classic Silver Grand Tourer" width="100%" />

<sub>All images above generated <strong>100% live</strong> on an RTX 5060 Ti (16 GiB) with <strong>FLUX.2 9B</strong> (4 steps): <strong>1.69–1.81 s</strong> warm in 4-bit <code>NVFP4</code> (zero LoRA; square / widescreen / base portrait), with Panel 1 hi-res refined to <code>1152×1664</code> in 8-bit <code>INT8</code> + algebraic <code>ConvRot</code> Apache-2.0 detail LoRA (<strong>FLUX.3</strong> hits <strong>0.99 s</strong> at <code>1024×1024</code>). Diffusion, image decoding, and PNG writing use zero Python, PyTorch, or cuDNN.</sub>

</div>

<br />

<div align="center">
<table>
  <tr>
    <td align="center" width="25%">
      <h2><code>0.99 s</code></h2>
      <sub><strong>Warm 1024×1024 speed</strong><br/>Model in VRAM · <code>1.59 s</code> best cold CLI</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>4.5×</code></h2>
      <sub><strong>Faster image decoder (VAE)</strong><br/><code>0.13 s</code> vs <code>0.57 s</code> PyTorch + cuDNN</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>0.63 GiB</code></h2>
      <sub><strong>Seamless 4K decode</strong><br/>16.8 MP in <code>3.0 s</code> · zero tile seams</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>1.26 GiB</code></h2>
      <sub><strong>Low-VRAM streaming</strong><br/>Fits 4–6 GiB consumer GPUs</sub>
    </td>
  </tr>
</table>
</div>

## Why Ferrite-DiT?

- **One tiny standalone inference core** — Links only `cudart` and `cublasLt` (`libferrite_dit.so` / `ferrite_dit.dll` + `ferrite_dit_cli`), with built-in parallel PNG writing and zero Python, PyTorch, or cuDNN during diffusion and VAE decoding.
- **Native zero-Python text encoder & VAE** — C++/CUDA **Qwen3 TE** (`4B` / `8B` / `32B AWQ`, ~`25×` faster than PyTorch) plus a native **FLUX.2 VAE Encoder + Decoder** with `8K` O(1) row-strip streaming (`0.889 GiB`) and 16-bit OpenEXR export — no Python required for TE or I2I.
- **Full editing & finishing stack** — C++ ConvRot LoRA folder, Darkroom Post-FX + Optical `V4.2` + VAE Despike, SeedVR2 `3B`/`7B-sharp` 1-step SR, MiniMax H3 `20B W4A8`, E1-v2c Outpaint / Inpaint / Attentive Eraser / LanPaint-RF, AlphaAnything + MLFE matting, ConceptAttention / FK Steering / FluxSpace, and `8` samplers / `7` schedulers with CFG-Zero\*, APG &amp; FreSca guidance.
- **Complete zero-Python `Qwen-Image-2.1` E2E stack (`FD-Q21-W1..W5d`)** — Pure-C++/CUDA BPE tokenizer, `Qwen3-VL-8B` streaming TE (`16×–35×` faster than ComfyUI), WanVAE / Texture-Fix VAE, 7B INT8-ConvRot DiT with bit-exact Prefix KV Cache, IMMA Tensor-Core FunControlNet (`1.41×` faster than PyTorch), and a sequential orchestrator: `512×512` 8-step Turbo E2E in **`9.05 s @ 7.23 GiB`** peak VRAM (**`4.55 s`** warm at `256×256`) with **`0 B` leak** — zero Python / zero PyTorch / zero ComfyUI. Waves FD-W24b–FD-W24d add a safe RAII zero-Python Rust API (`ferrite-studio-core/qwen21_sculpt.rs`), a zero-reload 4-stage batch choreography (`fdit_qwen21_pipeline_run_batch_f32`: **2.04×–2.74×** throughput, 4/4 bit-exact parity incl. `CFG=2.0`, **7.57 GiB** peak VRAM, **0 B** leak), and zero-Python CLI commands `ferrite optical-sculpt` / `qwen21-run` / `qwen21-batch`.
- **Wave FD-W25 optical finishing & ROI suite (HEAD `6eef915`, extended to master `b808acb`)** — Pure-CUDA V8 3-band OKLab optical skin-blotch evening with He & Sun `s=4` Fast Guided Filter & exact `0-ULP` chain shield (**`15.32 ms @ 26MP`**, **104/104** PASS, **9/9** kernels `STACK:0/LOCAL:0`, **0 B** leak), pure-CUDA `0-ULP` post-composite chain & 16-shape (rect + rotated ellipse) ROI restorer with feathered protect mask (**0.85–2.37 ms @ 26MP**, **76/76** PASS, **3/3** `STACK:0/LOCAL:0`, CUDA Graph PASS), pure-CUDA 4-stage `13→27mm` optical lens match (**12.975 ms @ 26MP**, **123/123** PASS, **6/6** `STACK:0/LOCAL:0`, `1.6e-6` CPU golden parity), and MoGe-2 `k_conv3x3` SMEM halo-tiled optimization (**4.21×** @ `148×148 Ci=128 Co=128`, **4.12×** @ `296×296 Ci=64 Co=64`, **300/300** PASS, MSVC-portable) — plus a zero-Python Rust RAII API (`ferrite_studio_core::v8_skin_roi`, **14/14** live GPU PASS) and Rust CLI subcommands `ferrite skin-blotch-v8` / `roi-chain-lock` (**29/29** PASS). Waves FD-W25k–FD-W25n add a fused 4-parity SMEM register-tiled MoGe-2 `k_convt2x2` (**2.86×–2.92×** live RTX 5060 Ti ABBA, `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS), safe RAII lens-match Rust wrappers (`ferrite_studio_core::lens_match`: **13/13** live GPU + unit PASS), an `fd_lm_atan2` domain-fold split at `tan(pi/8)` eliminating axis hue drift (**123/123** PASS), and the zero-Python CLI subcommand `ferrite lens-match` (**12/12** offline tests PASS).
- **Waves FD-W25l-v2 / FD-W25p (master `2cc6b36`) — V8 server endpoints & remote CLI execution:** `ferrite-server` adds 3 HTTP POST routes (`POST /v1/v8/skin-blotch`, `POST /v1/v8/lens-match`, `POST /v1/v8/roi-chain-lock`) and 3 matching MCP tools (`ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`) — MCP tool catalog now **17 tools** (up from 14); server suite **32/32** PASS, clippy 0 warnings. `ferrite-cli` wires remote `--server` HTTP execution for all three V8 commands (`skin-blotch-v8`, `lens-match`, `roi-chain-lock`) with upfront client-side validation before any upload traffic; combined CLI suite **67/67** PASS. All three run locally against the probed C ABI engine OR remotely via `--server` (mask planes `--protect-mask` / `--chain-mask` remain local-only).
- **Waves FD-W25q / FD-W26a (master `da5a2ac`) — Pure-PTX TF32 Tensor-Core MoGe-2 GEMM & Silicon Speed-of-Light Bokeh:** FD-W25q (`a3a2589`) replaces the `64x64x8` FP32 scalar-tiled MoGe-2 `k_gemm` (195 calls/inference) with pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` tensor cores (`BM=BN=64, BK=16`, `128` threads / `4` warps `2x2`, pre-converted `uint32_t` TF32 SMEM, hoisted warp fragments, FP32 accumulation) — live RTX 5060 Ti interleaved ABBA **`1.99x`** @ `1370x1536x384` (`mode=1` GELU, `0.205 ms -> 0.103 ms`) and **`1.96x`** @ `1370x384x1536` (`mode=2` LayerScale+Res, `0.221 ms -> 0.113 ms`), `70` regs, `10,240 B` SMEM, `0 B` stack/spills, **479/479** checks PASS, live end-to-end MoGe-2 inference vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 5.605e-07` (**96/96** PASS, `0 B` leak). FD-W26a (`da5a2ac`) takes the optical depth bokeh to silicon speed-of-light with zero ABI / zero workspace-size change (`float4` `{r, g, b, coc}` packing with `LDG.128` single-load taps, `dim3(32, 4)` warp-row gather tiling, exact circular chord `xspan` loop, pre-load polygonal iris rejection, `proj_max_n<3, true>` 6-blade apertures, `__all_sync` warp-uniform in-focus fast path, exact 4-way quadrant symmetry `(+-dx, +-dy)`) — live RTX 5060 Ti interleaved ABBA **`1.86x`** @ `1920x1080 r=18 blades=6` (`9.229 ms -> 4.967 ms`) and **`2.35x`** @ `1024x1024 r=24 blades=0` (`6.473 ms -> 2.756 ms`), `48` regs (down from `60`), `0 B` stack/spills, **95/95** SoL checks + **96/96** full depth/bokeh integration suite PASS — C ABI surface unchanged at **385/385**, both kernels `STACK:0/LOCAL:0`, `0 B` leaks.
- **Waves FD-W26c / FD-W26d (HEAD `345f148`) — Pure-PTX TF32 Tensor-Core MoGe-2 Fused Enc-Proj Dual-GEMM & FlashAttention-2:** FD-W26c (`178a03a`) fuses the MoGe-2 encoder projection into one pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` dual-GEMM `k_enc_proj` (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_encproj.cpp`, `63` regs, `10,240 B` SMEM, `0 B` stack/spills) — live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26c `16x16` baseline **`5.87x`** @ `P=576` (`0.246 ms -> 0.042 ms`) and **`10.58x`** @ `P=1369` (`0.589 ms -> 0.056 ms`), **57/57** checks PASS (exact-integer `0.0`, CLS-row NaN isolation, poisoned CUDA Graph replay, `0 B` VRAM leak). FD-W26d (`345f148`) replaces the per-ViT-block 19-kernel attention sequence (`k_split_qkv` + `6` heads x [`Q@K^T` GEMM + `k_softmax` + `P@V` GEMM]) with ONE single `cudaLaunchKernel` pure-PTX TF32 Tensor-Core fused Multi-Head FlashAttention-2 `k_moge2_flash_attn` and ZERO `T x T` DRAM score-matrix traffic (`cuda/tests/test_moge2_flash_attn.cpp`, `Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P` into MMA A fragments, `Ks_u32[32][68]` + transposed `Vs_T_u32[64][36]` = `17,920 B` SMEM with 0-way bank conflicts, `125` regs, `0 B` stack/spills, `sm<80` scalar fallback) — live RTX 5060 Ti interleaved ABBA vs VERBATIM 19-kernel TF32 ref **`5.23x`** @ `T=577` (`0.276 ms -> 0.053 ms`) and **`3.67x`** @ `T=1370` (`0.704 ms -> 0.192 ms`), **122/122** checks PASS (parity sweeps incl. extreme `[-20,+20]` logits, lossless pow2 `<= 1e-6`, multi-head & single-head NaN isolation, poisoned CUDA Graph replay), live end-to-end MoGe-2 inference vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 8.637e-07` (**96/96** PASS, `0 B` leak) — C ABI surface unchanged at **385/385**, both kernels file-scope `static __global__`, `STACK:0/LOCAL:0`, `0 B` leaks.
- **Waves FD-W26f / FD-W26g (HEAD `946f0a3`) — Pure-PTX TF32 Tensor-Core MoGe-2 Halo-Tiled Conv3x3 Implicit-GEMM & Fused 4-Parity Convt2x2 GEMM (100% TF32 across EVERY compute kernel):** FD-W26f (`226aff8`) upgrades the halo-tiled MoGe-2 `k_conv3x3` to a pure-PTX TF32 Tensor-Core implicit-GEMM (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_conv3x3_tf32.cpp`, `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, `dim3(128)` = `4` warps, M=64 8x8 spatial tile x N=32 Co x BK=16 Ci, `sIn[10][10][20]` + `sW[32][9][20]` = `31,040 B` SMEM with 0-way bank conflicts, `float4` fast path, `sm<80` scalar fallback, `64` regs, `0 B` stack/spills) — live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26f FD-W25b halo-tiled baseline **`2.07x`** @ `148x148 Ci=128 Co=128` (`1.086 ms -> 0.526 ms`, ~`8.7x` over the original naive kernel) and **`1.93x`** @ `296x296 Ci=64 Co=64` (`1.109 ms -> 0.573 ms`, ~`8.0x` over the original naive kernel), **215/215** checks PASS (160/160 exact-integer `0.0` across all 8 relu/add_res/pre_relu combos, NaN 3x3 neighborhood isolation, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak), live E2E MoGe-2 vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 8.523e-07` (**96/96** PASS, `0 B` leak). FD-W26g (`946f0a3`) upgrades the fused 4-parity MoGe-2 `k_convt2x2` to a pure-PTX TF32 Tensor-Core GEMM (`cuda/tests/test_moge2_convt2x2_tf32.cpp`, one warp per parity s=0..3, TM=32 x TN=32 x TK=16, shared `sA[32][20]` + `sW[4][32][20]` = `12,800 B` SMEM with 0-way bank conflicts, hoisted `af[2][4]`/`bf[4][2]`, `sm<80` scalar fallback, `80` regs, `0 B` stack/spills) — live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26g FD-W25k 4-parity scalar baseline **`3.47x`** @ `74x74 Ci=256 Co=128` (`0.357 ms -> 0.103 ms`, ~`10.1x` over the original grid.z=4 kernel) and **`3.28x`** @ `148x148 Ci=128 Co=64` (`0.354 ms -> 0.108 ms`, ~`9.4x` over the original grid.z=4 kernel), **70/70** checks PASS (w25k bridge bit-exact, 24/24 exact-integer `0.0`, exact 2x2 NaN block isolation, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak), live 100%-TF32 E2E MoGe-2 inference vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 8.635e-07` (**96/96** PASS, `0 B` leak) — C ABI surface unchanged at **385/385** exact dynamic exports in `libferrite_dit.so`, both kernels file-scope `static __global__`, `STACK:0/LOCAL:0`, `0 B` leaks — completing 100% Pure-PTX TF32 Tensor-Core acceleration across EVERY compute kernel in MoGe-2.
- **Waves FD-W26i / FD-W26k (HEAD `e60c1b7`) — BEN3 Pure-PTX TF32 Tensor-Core FlashAttention-2 & cuBLASLt TF32 GEMMs:** FD-W26i (`ad028e5`) replaces the scalar per-thread FMA `k_attn` with a Pure-PTX TF32 Tensor-Core FlashAttention-2 (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_flash_attn.cpp`, `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, `Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P`, `17,920 B` SMEM down from `39,296 B`, 0-way bank conflicts, `127` regs, `0 B` stack/spills, `sm<80` fallback, `0` leaked global symbols) — live RTX 5060 Ti ABBA vs verbatim pre-FD-W26i scalar SMEM `k_attn_ref` **`4.24x`** @ `T=1029` (12 heads × 64d, `0.943 ms -> 0.222 ms`) and **`4.66x`** @ `T=4101` (full `1024x1024` DINOv3 ViT-B/16, `13.618 ms -> 2.925 ms`), standalone suite **`31/31`** PASS (bit-exact integer parity, boundary `T=1..65`, NaN isolation, poisoned CUDA Graph replay, `0 B` VRAM leak), live E2E `test_ben3` (`ben3_base.safetensors`, `1024x1024`) vs PyTorch GT **`516.9 ms -> 405.0 ms`** (**`1.28x`**, `-111.9 ms`), `alpha cosine = 1.000000`, `mae = 0.000005`, **`32/32`** PASS, `0 B` VRAM leak. FD-W26k (`e60c1b7`) upgrades BOTH `gemm_bias()` (all 12 DINOv3 ViT-B/16 encoder blocks) and `gemm_nobias()` (DPT conv-as-GEMMs) to `CUBLAS_COMPUTE_32F_FAST_TF32` on SM>=80 with automatic per-plan fallback to `CUBLAS_COMPUTE_32F` on pre-Ampere GPUs or unsupported shapes plus runtime exact-FP32 opt-out `FDIT_BEN3_FP32_EXACT=1` (`cuda/tests/test_ben3_tf32_gemm.cpp`, **`53/53`** PASS, interleaved ABBA with 8 timed runs/mode on a non-blocking stream) — warm E2E `1024x1024` (`FDIT_BEN3_FP32_EXACT=1` vs default TF32) **`358.21 ms -> 278.42 ms`** (**`1.287x`** on top of FD-W26i; **`~1.86x`** vs pre-FD-W26i `516.9 ms`), cold first-infer E2E `test_ben3` **`516.9 ms -> 405.0 ms (FD-W26i) -> 324.2 ms (FD-W26k)`** (**`32/32`** PASS), accuracy vs PyTorch GT `alpha cosine = 1.000000`, `mae = 0.000012` (vs `3e-3` bar; `tf32_vs_fp32 cosine = 1.000000, mae = 0.000012`), dual `0x5A`/`0xA5` cutout poison audit `0/0`, `cutout alpha cosine = 0.998021`, `0 B` stack/spills, `0 B` VRAM leak — C ABI surface unchanged at **385/385** dynamic exports (`0` leaked symbols).
- **Wave FD-W26n (HEAD `1a504eb`) — BEN3 Decoder DPT & Mask-Head Memory-Bottleneck Elimination:** eliminates the BEN3 DPT & mask-head memory bottlenecks while keeping 100% cuBLASLt TF32 Tensor Cores and exact zero-padding (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_decoder_opt.cpp`): coalesced `t`-innermost `k_col_build_coal` (`32` regs, `0 B` stack/spills) writing col-major `[T, R]` `ld=T` paired with `TRANSA=N` cuBLASLt TF32 GEMMs (`cplans` keyed by `{Trows, R, Co, ldC, transA}`), zero-`im2col` direct `Conv1x1` fast path (`TRANSA=N` directly on NCHW `src`, zero `S_GCOL` scratch) covering all 4 FFB `out_conv` layers (`64^2..512^2`) and `mask_heads.2` (`1024^2`), exact load-time `#4p` weight repacking + single-`3x3` coalesced gather + cuBLASLt GEMM + fused `k_pixel_shuffle_2x2_bias_relu` (`28` regs, `0 B` stack/spills) replacing the `8.59 GB` 75%-zero `ConvT4x4 s2 p1` im2col in `seg_head.mask_head.upsample_2x.0` (`7.1x` less COL DRAM traffic), and fused trailing `mask_head` ReLUs (`upsample_2x.2` and `mask_heads.0` via `relu_out=1`) plus runtime A/B opt-out `FDIT_BEN3_DECODER_LEGACY=1` — live RTX 5060 Ti interleaved ABBA warm E2E `1024x1024` **`277.01 ms -> 202.05 ms`** (**`1.371x`** on top of FD-W26k; **`2.56x`** total speedup vs pre-FD-W26i `516.9 ms`), cold first-infer E2E **`516.9 ms -> 405.0 ms (FD-W26i) -> 324.2 ms (FD-W26k) -> 244.5 ms (FD-W26n)`**, suites **33/33** + **32/32** PASS, `fast_vs_legacy cosine = 1.00000000` / `mae = 0.00000049`, vs PyTorch GT `alpha cosine = 1.000000` / `mae = 0.000012`, dual `0x5A`/`0xA5` cutout poison bit-identical (`cutout alpha cosine = 0.998021`), all kernels `STACK:0/LOCAL:0`, **0 B** VRAM leak, public C ABI unchanged at **385/385** exact dynamic exports.
- **Wave FD-W26p (HEAD `935938e`) — BEN3 BF16 Tensor-Core GEMM Ladder:** adds a BF16 Tensor-Core GEMM ladder (`CUDA_R_16BF x CUDA_R_16BF -> CUDA_R_32F`, `CUBLAS_COMPUTE_32F` FP32 accumulate + FP32 `CUBLASLT_EPILOGUE_BIAS` via `CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = CUDA_R_32F`) across the ViT encoder, projections, DPT convolutions, direct `Conv1x1`, and the `3x3` pixel-shuffle `ConvT4x4`, backed by a 16B-aligned `arena_bf16` mirror (`k_f32_to_bf16`, `12` regs, `0 B` stack/spills) and BF16-coalesced `k_col_build_coal_bf16` (`32` regs, `0 B` stack/spills, `2x` smaller COL DRAM + `2x` `Tcap`), exposing runtime precision switch `FDIT_BEN3_PRECISION=bf16|tf32|fp32` (default `bf16` on SM>=80) while preserving `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_DECODER_LEGACY=1`, per-plan TF32/FP32 fallback, and `0 B` OOM cleanup (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_bf16_gemm.cpp`) — live RTX 5060 Ti (`sm_120`, CUDA `13.2`) interleaved ABBA warm E2E `1024x1024` **`201.70 ms -> 157.14 ms`** (**`1.284x`** on top of FD-W26n; **`3.29x`** total speedup vs pre-FD-W26i `516.9 ms`), cold first-infer E2E **`516.9 ms -> 405.0 ms (FD-W26i) -> 324.2 ms (FD-W26k) -> 244.5 ms (FD-W26n) -> 219.6 ms (FD-W26p)`**, all 4 BEN3 suites **`185/185`** PASS (`test_ben3_bf16_gemm` **`67/67`**, `test_ben3` **`32/32`**, `test_ben3_tf32_gemm` **`53/53`** at **`1.645x`** vs FP32 exact, `test_ben3_decoder_opt` **`33/33`** at **`1.679x`** vs legacy decoder), vs PyTorch GT `alpha cosine = 0.999998` / `mae = 0.000057` (`bf16_vs_tf32 cosine = 0.999998`, `mae = 0.000060`; `fast_vs_legacy cosine = 0.99999999`, `mae = 6.91e-6`), dual `0x5A`/`0xA5` cutout poison bit-identical (`cutout alpha cosine = 0.998022`), all kernels `STACK:0/LOCAL:0`, **0 B** VRAM leak across 3 create/infer/destroy cycles, public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols).
- **Waves FD-W26q / FD-W26t (master `bbd83a9`) — BEN3 Pure-PTX BF16 `m16n8k16` FlashAttention-2 & 26MP Pore Grafting Fast Blurs + Epilogue Fusion:** FD-W26q (`bbd83a9`) replaces the TF32 attention path with a Pure-PTX BF16 FlashAttention-2 kernel `k_attn_bf16` (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_bf16_flash_attn.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `101` regs, `0 B` spills, `9,728 B` SMEM down from `17,920 B`, zero-shuffle `P` repack, `NM_GLOBAL_CLEAN`), auto-selected under the default BF16 ladder on SM >= 80 with TF32 `k_attn` retained for `FDIT_BEN3_PRECISION=tf32|fp32` — live RTX 5060 Ti (`sm_120`) microkernel ABBA vs TF32 `k_attn`: **`1.486x`** @ `T=1029` (`0.2198 -> 0.1480 ms`, **`6.37x`** vs original scalar `0.943 ms`) and **`1.565x`** @ `T=4101` real BEN3 (`2.9213 -> 1.8668 ms`, **`7.30x`** vs original scalar `13.618 ms`); full `1024x1024` BEN3 E2E (116M-param DINOv3+DPT) warm median **`157.14 -> 145.20 ms`** (**`3.56x`** cumulative vs pre-FD-W26i `516.9 ms`!), cold infer **`193.1 ms`**, `alpha cosine = 0.999996`, `mae = 0.000066`, `0/0` cutout poison, **`223/223`** PASS across all 5 BEN3 test suites (`test_ben3_bf16_flash_attn` **`60/60`**, `test_ben3_bf16_gemm` **`67/67`**, `test_ben3_decoder_opt` **`33/33`**, `test_ben3` **`32/32`**, `test_ben3_flash_attn` **`31/31`**), **0 B** VRAM leak. FD-W26t (`a32fc84`) lands 26MP Pure-CUDA Pore Grafting fast blurs & epilogue fusion (`cuda/src/fdit_pore_graft.cu` + `cuda/tests/test_pore_graft_opt.cpp`): planar SMEM horizontal blur (`pg_k_blur_h_fast_ch3` `6,660 B` SMEM, `pg_k_blur_h_fast_ch1` `4,612 B` SMEM) with once-staged weights, coalesced loads, interior reflect-free fast path, zero 64-bit divisions, and symmetric Gaussian tap folding; warp-blocked `TH=128 x TC=32` vertical blur (`pg_k_blur_v_fast`, `33,284 B` SMEM, cutting R=43 halo waste 73% -> 40%, 4-row register blocking); fused vertical blur + `delta_eff` (`pg_k_blur_v_delta_eff_fused`, `-208 MB` DRAM @ 26MP) and fused vertical blur + `composite` (`pg_k_blur_v_composite_fused`, `R_sp <= 24`, `-622 MB` DRAM @ 26MP) with runtime opt-out `FDIT_PORE_GRAFT_LEGACY=1` and 100% ABI & workspace compatibility (**385** dynamic exports unchanged) — live RTX 5060 Ti **`1,984/1,984`** PASS (`test_pore_graft_opt` **`1,361/1,361`** + `test_pore_graft` **`623/623`**), `0 B` spills, `NM_GLOBAL_CLEAN`, **0 B** VRAM leak, `max_abs = 0.000e+00`, bitwise `protect >= 1.0f` lock, 26MP (`6240x4160`) ABBA `bandpass_gate=1`: **`42.76 -> 29.16 ms`** (**`1.47x`**, `28.11 ms` in compat), `bandpass_gate=0`: **`16.99 -> 12.74 ms`** (**`1.33x`**).
- **Wave FD-W26s (HEAD `f28282b`) — BEN3 DPT `resize_layers.{0,1}` Direct Zero-`im2col` 1×1 GEMMs + Coalesced Pixel Shuffle:** exploits zero neighbor overlap (`K == stride`, `pad == 0`) in DPT `seg_head.resize_layers.0` (`ConvT 4x4 s4 p0`, `256->256`, `64^2 -> 256^2`, previously `15/16`-zero `im2col`) and `seg_head.resize_layers.1` (`ConvT 2x2 s2 p0`, `512->512`, `64^2 -> 128^2`, previously `3/4`-zero `im2col`) via load-time 16B-aligned `#ps` weight repacking (`[Co*S*S, Ci]`, automatically mirrored in `arena_bf16`) + `gemm_nobias_bf16(..., transA=1)` directly on `ptok [4096, Ci]` (skipping `k_tokens_to_nchw` AND `launch_convt` `im2col` completely) + coalesced `k_tokens_pixel_shuffle_bias` (`0 B` spills, `STACK:0/LOCAL:0`), preserving the `FDIT_BEN3_DECODER_LEGACY=1` opt-out and **385/385** exact public C ABI exports (`0` leaked symbols) (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_resize_ps.cpp`) — verified live on RTX 5060 Ti (`sm_120`): FP32 exact algebraic identity fast vs legacy cosine = `1.00000000`, mae = `0.00000000` (exact); BF16 default E2E `1024x1024` 116M-param DINOv3+DPT warm median **`145.20 -> 137.22 ms`** (**`3.77x`** cumulative vs pre-FD-W26i `516.9 ms`; **`1.837x`** vs full `FDIT_BEN3_DECODER_LEGACY=1` `252.10 ms`; TF32 `201.72 -> 189.86 ms`), cold infer **`184.3 ms`**, `alpha cosine = 0.999996`, `mae = 0.000066`, `0/0` dual `0x5A`/`0xA5` cutout poison (`cutout alpha cosine = 0.997621`), **0 B** VRAM leak across 3 cycles, **177/177** PASS across 4 live BEN3 suites (`test_ben3_resize_ps` **45/45**, `test_ben3_decoder_opt` **33/33**, `test_ben3_bf16_gemm` **67/67**, `test_ben3` **32/32**).
- **Wave FD-W27a (HEAD `5b0c976`) — MoGe-2 Pure-PTX BF16 Tensor-Core FlashAttention-2:** replaces the TF32 MoGe-2 attention path with a Pure-PTX BF16 Tensor-Core FlashAttention-2 kernel `k_moge2_flash_attn_bf16` (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_bf16_flash_attn.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, same `Br=64, Bc=32`, `dim3(ceildiv(T, 64), 6) x dim3(128)` geometry on fused `qkv [T, 1152]` -> `att [T, 384]` (`6` heads x `64`d), pre-packed `bf16x2` SMEM `Ks_u32[32][36]` + transposed `Vs_T_u32[64][20]` = **`9,728 B`** SMEM down from `17,920 B` TF32, zero-shuffle `P` repack, `lane^4` V-pair shuffle, `4+2` k-steps (half of TF32), `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_ATTN_TF32=1`, `fdit_w26d_*` TF32 bridge untouched, **`96` registers** down from `125`, **`0 B` stack frame / `0 B` spills** (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`, public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols)) — live RTX 5060 Ti (`sm_120`, CUDA `13.2`) interleaved ABBA microkernel vs TF32 `k_moge2_flash_attn`: **`T=1370`** (real MoGe-2 `37x37+1`) **`0.191 -> 0.124 ms`** (**`1.545x`** vs TF32; **`5.64x`** vs pre-FD-W26d 19-kernel TF32 ref `0.699 ms`) and **`T=4097`** (high-res MoGe-2) **`1.484 -> 0.933 ms`** (**`1.591x`** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518x518) warm median **`41.98 -> 38.85 ms`** (`FDIT_MOGE2_ATTN_TF32=1` vs default BF16), `depth_cosine = 1.000000`, `normal_cosine = 0.999999`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles, **177/177** PASS (`test_moge2_bf16_flash_attn` **55/55** + `test_moge2_flash_attn` **122/122**).
- **Wave FD-W27b (HEAD `7c86947`) — MoGe-2 Pure-PTX BF16 Tensor-Core GEMM:** replaces the TF32 MoGe-2 GEMM path with a Pure-PTX BF16 Tensor-Core GEMM kernel `k_gemm_bf16` (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_bf16_gemm.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) — same `64x64` output tile, `dim3(128)` `2x2` warp grid, `acc[2][4][4]` FP32 accumulators, and identical **`10,240 B`** SMEM (`As/Ws[64][20]`, pad-4 = 0-way bank conflicts) as TF32 `k_gemm`, but `BK = 32` BF16 elements packed into 16 `uint32_t` `bf16x2` words per row (`moge2_pack_bf16x2` single file-scope definition via `cvt.rn.bf16x2.f32`), halving `__syncthreads()` barriers and doubling Tensor-Core throughput across all 48 ViT GEMMs + `scale_head` + neck/head projections; all 5 epilogue modes (`0..4`), nullable bias/gamma/res, `ldc > N` guard preservation, `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_GEMM_TF32=1`, `fdit_w25q_*` and `fdit_w26d_*` TF32 bridges untouched, **`72` registers**, **`0 B` stack frame / `0 B` spills** (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`, public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols)) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA microkernel vs TF32 `k_gemm`: `mlp-fc1` (`1370x1536x384 mode=1` GELU) **`0.1038 -> 0.0748 ms`** (**`1.387×`** vs TF32; **`2.74×`** vs pre-FD-W25q FP32 `0.205 ms`), `mlp-fc2` (`1370x384x1536 mode=2` LayerScale+Res) **`0.1132 -> 0.0748 ms`** (**`1.512×`** vs TF32; **`2.95×`** vs pre-FD-W25q FP32 `0.221 ms`), `qkv` (`1370x1152x384 mode=0`) **`0.0770 -> 0.0540 ms`** (**`1.426×`** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518x518) warm median **`38.64 -> 37.34 ms`** (`FDIT_MOGE2_GEMM_TF32=1` vs default BF16; cumulative `41.98 -> 38.85 (FD-W27a) -> 37.34 ms (FD-W27b)`), `depth_cosine = 1.000000`, `normal_cosine = 1.000000`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles, **1,477/1,477** PASS (`test_moge2_bf16_gemm` **998/998** + `test_moge2_gemm` **479/479**).
- **Wave FD-W27c (HEAD `54306a6`) — MoGe-2 Pure-PTX BF16 Tensor-Core Halo-Tiled Conv3x3 Implicit-GEMM:** replaces the TF32 MoGe-2 Conv3x3 path with a Pure-PTX BF16 Tensor-Core kernel `k_conv3x3_bf16` (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_bf16_conv3x3.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) — same `dim3(ceildiv(Co,32), ceildiv(Ww,8), ceildiv(Hh,8))` x `dim3(128)` (4 warps) geometry, `acc[4][4]` FP32 accumulators, and identical **`31,040 B`** SMEM (`sIn[10][10][20]` + `sW[32][9][20]`, pad-4 = 0-way bank conflicts) as TF32 `k_conv3x3`, but `BK = 32` BF16 elements packed into 16 `uint32_t` `bf16x2` words per row (`moge2_pack_bf16x2` promoted to single file-scope definition beside `cvt_tf32`), halving `__syncthreads()` barriers and doubling Tensor-Core throughput across all neck & head Conv3x3 layers; all 8 `(relu, add_res, pre_relu)` combos, `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_CONV3X3_TF32=1`, `fdit_w25b_*` and `fdit_w26f_*` TF32 bridges untouched, **`62` registers** (down from `64` TF32), **`0 B` stack frame / `0 B` spills** (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`, public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols)) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA microkernel vs TF32 `k_conv3x3`: `148x148 Ci=128 Co=128` **`0.5185 -> 0.3906 ms`** (**`1.327×`** vs TF32; **`~11.6×`** vs original naive kernel), `296x296 Ci=64 Co=64` **`0.5714 -> 0.4579 ms`** (**`1.248×`** vs TF32; **`~10.0×`** vs original naive kernel), `592x592 Ci=32 Co=32` **`0.6941 -> 0.5996 ms`** (**`1.158×`** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518x518) warm median **`37.50 -> 31.26 ms`** (`FDIT_MOGE2_CONV3X3_TF32=1` vs default BF16; cumulative `41.98 -> 38.85 (FD-W27a) -> 37.34 (FD-W27b) -> 31.26 ms (FD-W27c)`), `depth_cosine = 1.000000`, `normal_cosine = 1.000000`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles, **665/665** PASS (`test_moge2_bf16_conv3x3` **450/450** + `test_moge2_conv3x3_tf32` **215/215**).
- **Wave FD-W27d (HEAD `5fb43ee`) — MoGe-2 Pure-PTX BF16 Tensor-Core Transposed-Conv2x2 + Fused Dual-GEMM Encoder Projection:** replaces the TF32 MoGe-2 transposed-conv and encoder-projection paths with Pure-PTX BF16 Tensor-Core kernels `k_convt2x2_bf16` (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_bf16_convt_encproj.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `32x64` output tile = `4` sub-phases x `16` output rows x `64` spatial cells, `dim3(ceildiv(Co,16), ceildiv(Hw*Ww,64))` x `dim3(128)` (4 warps), identical **`12,800 B`** SMEM as TF32 `k_convt2x2`, **`80`** regs, **`0 B`** stack/spills) and `k_enc_proj_bf16` (same pure-PTX MMA, `64x64` output tile, `dim3(ceildiv(Co,64), ceildiv(P,64))` x `dim3(128)`, fused dual-GEMM spatial patch tokens + broadcast CLS token + bias, identical **`10,240 B`** SMEM as TF32 `k_enc_proj`, **`68`** regs, **`0 B`** stack/spills) — both with `BK = 32` BF16 packed into `bf16x2`, `sm<80` scalar fallback, runtime opt-outs `FDIT_MOGE2_CONVT_TF32=1` / `FDIT_MOGE2_ENCPROJ_TF32=1`, `fdit_w25k_*`, `fdit_w26g_*`, and `fdit_w26c_*` TF32 bridges untouched, completing 100% Pure-PTX BF16 Tensor-Core coverage across all 5 MoGe-2 compute kernels (`k_moge2_flash_attn_bf16`, `k_gemm_bf16`, `k_conv3x3_bf16`, `k_convt2x2_bf16`, `k_enc_proj_bf16`), `NM_GLOBAL_CLEAN`, public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA vs TF32: `k_convt2x2_bf16` **0.1006 → 0.0693 ms** (**1.451×** vs TF32; ~**5.1×** vs W25k ref `0.359 ms`) @ `74x74 Ci=256 Co=128` & **0.1096 → 0.0751 ms** (**1.460×** vs TF32; ~**4.7×** vs W25k ref `0.354 ms`) @ `148x148 Ci=128 Co=64`; `k_enc_proj_bf16` **0.0423 → 0.0274 ms** (**1.542×** vs TF32; ~**8.9×** vs pre-W26c ref `0.245 ms`) @ `P=576` & **0.0555 → 0.0376 ms** (**1.474×** vs TF32; ~**15.5×** vs pre-W26c ref `0.584 ms`) @ `P=1369`; full MoGe-2 E2E (`moge2_vits_fp16.safetensors`, 518×518) warm median **39.56 → 30.80 ms** (**1.284×** vs all-TF32; cumulative `41.98 → 38.85 (FD-W27a) → 37.34 (FD-W27b) → 31.26 (FD-W27c) → 30.80 ms (FD-W27d)`), `depth_cosine = 1.000000`, `normal_cosine = 0.999999` [BF16 vs TF32-all], `depth_cosine = 1.000000` / `normal_cosine = 1.000000` [BF16 vs CONVT-only], `0` NaN/Inf, **0 B** VRAM leak across 3 cycles, **260/260** PASS (`test_moge2_bf16_convt_encproj` **133/133** + `test_moge2_convt2x2_tf32` **70/70** + `test_moge2_encproj` **57/57**).
- **Wave FD-W28a (HEAD `3ef95e9`) — BEN3 Zero-`im2col` Pure-PTX BF16 `m16n8k16` Halo-Tiled Implicit-GEMM NCHW Conv3x3:** replaces the `k_col_build_coal_bf16` + `cublasLt` BF16 GEMM + `k_bias_relu` chain across all 21 BEN3 decoder `Conv3x3 (K=3, s=1, p=1)` layers (`scratch.layer{1..4}_rn`, 7× `FFB` `RCU1`/`RCU2` `conv1`/`conv2`, `mask_head.output_conv1`, `mask_head.upsample_2x.2` `1024^2 64->64`, `mask_head.mask_heads.{best}.0` `1024^2 64->32`) with a single Pure-PTX kernel `k_ben3_conv3x3_bf16` (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_bf16_conv3x3.cpp`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `32` Co × `8` H × `16` W (`128` pixels/block) output tile, `dim3(256)` = `8` warps — 1 full 16-pixel tile row per warp, `acc[4][4]` FP32 accumulators), eliminating ~5.5 GB/frame of `im2col` DRAM traffic and fusing `relu_in`, bias, and `relu_out` directly into one kernel — `100%` coalesced NCHW input loads into `sIn[10][18][20]` (`14,400 B`, zero padding, NaN-safe `relu_in`) + `100%` coalesced BF16 weight loads from `w_bf16_of` into `u.sW[32][9][20]` unioned with `u.sOut[32][8][17]` (`23,040 B`) = **`37,440 B`** total static SMEM for `100%` coalesced NCHW output writes, **`104`** registers, **`0 B`** stack frame / **`0 B`** spills (`STACK:0/LOCAL:0`), `sm<80` scalar fallback, quad-arch `sm_80` + `sm_120` verified, runtime opt-out `FDIT_BEN3_CONV3X3_LEGACY=1` (while preserving `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16|tf32|fp32`), public C ABI unchanged at **385/385** exact dynamic exports (`0` leaked symbols) in rebuilt `libferrite_dit.so` — live RTX 5060 Ti (`sm_120`, CUDA 13.2) sustained microkernel throughput: `1024x1024 64->64` **5.38 ms** (**14.34 TFLOP/s**), `1024x1024 64->32` **2.77 ms** (**13.95 TFLOP/s**), `512x512 256->128` **10.09 ms** (**15.32 TFLOP/s**), `256x256 256->256` **5.02 ms** (**15.38 TFLOP/s**); live BEN3 `1024x1024` 116M-param DINOv3+DPT warm E2E ABBA (`FDIT_BEN3_CONV3X3_LEGACY=1` vs default `0`) **`137.34 → 117.62 ms`** (**`-19.72 ms` / `1.168×`** over FD-W26s; cumulative **`4.39×`** vs pre-FD-W26i `516.9 ms`; **`2.136×`** vs full `FDIT_BEN3_DECODER_LEGACY=1` `252.04 ms`), `alpha cosine = 1.000000` (vs legacy), `mae = 0.000001`, fast vs GT cosine `0.999996` / mae `0.000066`, FP32 exact identity cosine `1.00000000` / mae `0.00000000`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles, **579/579** PASS (`test_ben3_bf16_conv3x3` **534/534** incl. 384/384 exact-integer + 112/112 BF16-rounded + NaN isolation + CUDA Graph replay + E2E ABBA; `test_ben3_resize_ps` **45/45**).
- **Wave FD-W28c (HEAD `2591bf4`) — BEN3 Sub-100ms Breakthrough: 64-Co Pure-PTX BF16 Tensor-Core Conv3x3 (`k_ben3_conv3x3_bf16_co64`):** upgrades the FD-W28a 32-Co kernel to a `64` Co × `8` H × `16` W output tile (`__launch_bounds__(256, 2)`, `K_chunk=16`, **`24,192 B`** SMEM = `5,760 B` `sIn[10][18][8]` + `18,432 B` union `sW[9][64][8]/sOut[32][8][17]` with 1-bit XOR bank-conflict-free swizzle, `128` regs, `0 B` stack/spills, `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`) plus load-time `#c3` `[Co, 9, Ci]` zero-division coalesced repack of all 22 `Co > 32` decoder Conv3x3 tensors (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_bf16_conv3x3_co64.cpp`, opt-out `FDIT_BEN3_CONV3X3_CO64_OFF=1`) — live RTX 5060 Ti ABBA vs FD-W28a 32-Co: `1024x1024 64->64` **5.3731 → 3.2976 ms** (**1.629×**, 23.4 TFLOP/s), `512x512 256->128` **10.0714 → 5.6962 ms** (**1.768×**, 27.1 TFLOP/s), `256x256 256->256` **5.0285 → 2.7917 ms** (**1.801×**, 27.7 TFLOP/s), `128x128 256->256` **1.1777 → 0.6799 ms** (**1.732×**, 28.4 TFLOP/s); live BEN3 `1024x1024` warm E2E ABBA **117.75 → 96.05 ms** (**-21.70 ms**, **1.226×** over FD-W28a, **1.429×** over im2col legacy `137.29 ms`, cumulative **5.38×** vs original `516.9 ms`) — breaking the **100 ms** barrier on consumer RTX 5060 Ti; **593/593** PASS (384/384 exact-integer `0.0` vs FP64 golden, `alpha cosine=1.000000`, `mae=0.000001` vs both `co32` and legacy, **0 B** VRAM leak across 3 create/infer/destroy cycles), public C ABI unchanged at **385/385** exact dynamic exports.
- **Wave FD-W28d (HEAD `66112b1`) — BEN3 DINOv3 ViT Fused BF16 Pipeline:** adds load-time fused `[3*kD, kD]` QKV weights & `[3*kD]` biases (`qkv#w` / `qkv#b`, 16B-aligned in `arena`/`arena_bf16`, **`0 B`** extra VRAM, `S_UP` reused as the QKV output buffer) plus 4 zero-spill fused kernels (`SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`, `STACK:0/LOCAL:0`) — `k_ln_to_bf16` (`25` regs, `3,088 B` SMEM, fused LayerNorm → direct BF16), `k_resid_scale_ln_bf16` (`25` regs, `3,088 B` SMEM, fused residual-add + layer-scale + LayerNorm → FP32 `x_out` + BF16 `ln_bf16`), `k_qkv_split_rope` (`24` regs, `0` barriers, `dim3(T) x dim3(384)`, zero div/mod, fused `[T, 3*kD]` split + 2D RoPE on patch tokens `[5..T)`), and `k_gelu_to_bf16` (`16` regs, fused exact `erff` GELU → direct BF16) — plus `gemm_bias_precast_bf16` sharing cached `{M,K,N}` BF16 cuBLASLt plans with zero redundant `k_f32_to_bf16` launches across all 11 ViT layers (~`2.0 GB` DRAM round-trips eliminated; opt-out `FDIT_BEN3_VIT_FUSED_OFF=1`; `cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_vit_fused_bf16.cpp`) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) BEN3 `1024x1024` E2E ABBA warm median **95.84 → 92.58 ms** (**-3.26 ms**, **1.035×** over FD-W28c, cumulative **5.58×** vs original `516.9 ms`); **95/95** PASS (unit parity of all 4 fused kernels vs FP64 CPU ref across `T in {1,5,17,4101}`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000002`, **0 B** VRAM leak across 3 create/infer/destroy cycles); public C ABI unchanged at **385/385** exact dynamic exports.
- **Wave FD-W28e (HEAD `3883b53`) — BEN3 64-Co4 XOR-Swizzled Fused BF16 ConvT4x4 + 2x2 PixelShuffle (`k_ben3_convt4_ps_bf16_co64`):** replaces the im2col `ConvTranspose2d(k=4,s=2,p=1)` + scratch pixel-shuffle chain for `mask_head.upsample_2x.0` (`512x512`, `Ci=128 -> Co=64`, `Co4=256`) with a high-throughput 64-Co4 XOR-swizzled Pure-PTX BF16 `m16n8k16` zero-`im2col` fused kernel combining transposed conv + `2x2` Pixel-Shuffle + Bias + ReLU in one pass (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_bf16_convt4_co64.cpp`, `__launch_bounds__(256, 2)`, `128` regs / `2 blocks/SM`, `24,192 B` SMEM with `u.sOut[8][16][33]` 128-byte full-warp coalesced flush, `0 B` stack/local spills (`STACK:0/LOCAL:0`), `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`) with load-time `#4p3` `[Co4, 9, Ci]` BF16 weight repack reusing `h->w3x3_bf16` and opt-out `FDIT_BEN3_CONVT4_PS_LEGACY=1` (also clears `-Wcomment` warnings in `fdit_ben3.cu`) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) standalone **5.7464 ms** (**26.9 TFLOP/s** sustained BF16→FP32 roofline), eliminating **`1.48 GB`** DRAM traffic and cutting **`141 MB`** peak scratch VRAM (`S_GCOL` `128 -> 18.8 MB`, `S_UPS_TMP` `32 -> 0 MB`); standalone ABBA warm E2E **92.81 → 92.74 ms** (**1.001×**), and rebuilt `libferrite_dit.so` `test_ben3_resize_ps` (`45/45` PASS) warm median **89.46 ms** (**2.777×** vs legacy `248.40 ms`, cumulative **5.78×** vs original `516.9 ms`); **297/297** PASS (`264/264` exact-integer `0.0` error, FP64 ref parity, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000000`, **0 B** VRAM leak); public C ABI unchanged at **385/385** exact dynamic exports (zero compiler warnings).
- **Wave FD-W28f (HEAD `c9490d3`) — BEN3 Head-Major BF16-IO FlashAttention-2 (`k_qkv_split_rope_bf16` + `k_attn_bf16_io`) & Precast BF16 `o_proj`:** eliminates the LAST 11 FP32→BF16 activation casts (`o_proj`) across all 11 DINOv3 ViT layers (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_attn_bf16_io.cpp`) — `k_qkv_split_rope_bf16` (`dim3(T) x dim3(384)`, `18` regs on `sm_120` / `20` regs on `sm_80`, `0` barriers, `0 B` spills) writes **head-major `[kHeads, T, kHd]` BF16** (`128 B` cache-line contiguous per row, `1.05 MB` K+V per head 100% L2-resident instead of `3 KB` strided thrashing); `k_attn_bf16_io` (`__launch_bounds__(128, 5)`, `96` regs / `5 blocks/SM`, `9,728 B` SMEM, `0 B` stack/local spills on BOTH `sm_80` and `sm_120`, `NM_GLOBAL_CLEAN`) loads K via raw `uint4` with zero FP32 conversion, transposes V with half the shuffles (`8` `lane^4` shuffles streamed through 1 scalar temp register + `__byte_perm`), runs single-instruction `exp2f` online softmax via `kAttnScaleLog2E` Q preload, and writes token-major `[T, kD]` BF16 directly into `actb` (`S_ACT_BF16`) feeding `gemm_bias_precast_bf16(o_proj)` (`S_O` never allocated at all; `S_Q/S_K/S_V` halved to BF16; opt-out `FDIT_BEN3_ATTN_BF16_IO_OFF=1`, also respects `FDIT_BEN3_VIT_FUSED_OFF=1`) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) standalone attention microbenchmark (`T=4101`) `k_attn_bf16` **1.869 → 1.412 ms** (**1.324×**, 11-layer equiv **20.56 → 15.53 ms**, **-5.03 ms**); BEN3 `1024x1024` E2E ABBA warm median **89.21 → 82.90 ms** (**-6.31 ms**, **1.076×** over FD-W28e, cumulative **6.24×** vs original `516.9 ms`!); rebuilt `libferrite_dit.so` (`0` warnings, **385/385** exact dynamic C ABI exports) `test_ben3_resize_ps` (`45/45` PASS) warm median **83.13 ms** (**2.9228×** vs legacy `242.97 ms`, `fast vs GT cosine=0.999999`, `mae=0.000041`); peak scratch VRAM saved **33,554,432 B (~32.00 MiB)** (`3,420,061,696 → 3,386,507,264 B`), **0 B** VRAM leak across 3 create/infer/destroy cycles; **131/131** PASS (unit parity across `T in {1,5,17,31,32,33,63,64,65,129,4101}`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000005`).
- **Wave FD-W28g (HEAD `7aab9db`) — BEN3 4-Pillar Fusion Pack (Inter-Layer ViT `resid+LN`, FFB `k_add_resize_to_bf16`, `k_conv1x1_c32_to_1_sigmoid`, 2-Blocks/SM `k_ben3_conv3x3_bf16_co32_fast`):** four zero-spill fused pillars in one wave (`cuda/src/fdit_ben3.cu` + `cuda/tests/test_ben3_sub80ms_fusion.cpp`, opt-out `FDIT_BEN3_W28G_OFF=1`, zero compiler warnings, `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`, `STACK:0/LOCAL:0`) — (1) inter-layer ViT `k_resid_scale_ln_bf16` fusion across layers `0..9` (reuses existing kernel, `-10` launches, `-252 MB` DRAM); (2) `k_add_resize_to_bf16` (`30` regs on `sm_120` / `31` regs on `sm_80`, `0` barriers, `0 B` spills) fusing FFB `cur + tmpC` add + bilinear resize + BF16 cast straight into `S_ACT_BF16` feeding precast `out_conv` (`-8` launches, ~`900 MB` DRAM eliminated, **`S_RSZ` cut from `268.4 → 67.1 MB` = `-192.00 MiB` (`201,326,592 B`) peak scratch VRAM saved!**); (3) `k_conv1x1_c32_to_1_sigmoid` (`34` regs on `sm_120` / `32` regs on `sm_80`, `132 B` SMEM, `0 B` spills) fusing `mask_heads.{best}.2` (`32 → 1 @ 1024x1024`) + bias + sigmoid (`-3` launches, `-200 MB` DRAM); (4) 2-blocks/SM `k_ben3_conv3x3_bf16_co32_fast` (`__launch_bounds__(256, 2)`, `32 Co x 16 H x 16 W` XOR-swizzled, `127` regs on `sm_120` / `106` regs on `sm_80`, **27,776 B** SMEM, `0 B` spills, `#c3` repack of `mask_heads.{0,1,2}.0.weight` `Ci=64, Co=32`) accelerating `1024x1024 64→32` from **2.771 → 2.311 ms** (**1.199×**, `13.95 → 16.73 TFLOP/s`) — live RTX 5060 Ti (`sm_120`, CUDA 13.2) BEN3 `1024x1024` E2E ABBA warm median (`FDIT_BEN3_W28G_OFF=1` vs default `0`) **83.06 → 80.57 ms** (**-2.49 ms**, **1.031×** over FD-W28f, cumulative **6.42×** vs original `516.9 ms`!), rebuilt `libferrite_dit.so` (`0` warnings, **385/385** exact dynamic C ABI exports) `test_ben3_resize_ps` (`45/45` PASS) warm median **80.78 ms** (**2.9996×** vs legacy `242.31 ms`, `fast vs GT cosine=0.999999`, `mae=0.000041`), peak scratch VRAM saved **201,326,592 B (~192.00 MiB)** (`3,386,441,728 → 3,185,115,136 B`, cumulative **~365 MiB** scratch cut across W28e+W28f+W28g!), **0 B** VRAM leak across 3 create/infer/destroy cycles; **357/357** PASS (`275/275` exact-integer `0.0`, `63/63` random parity, `15/15` `k_add_resize_to_bf16`, `35/35` `k_conv1x1_c32_to_1_sigmoid`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000001`).
- **Wave FD-W29a (HEAD `71ba7bb`) — MoGe-2 Load-Time Pre-Packed BF16 Weight Arena + `exp2f` FlashAttention-2:** pre-packs the full MoGe-2 weight set into a BF16 mirror arena (`arena_bf16`) once at load time (`cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_bf16_weights_exp2.cpp`, `8`-element `16 B`-aligned offsets, `O(1)` pointer arithmetic via `w_bf16_of`, **`0 B`** VRAM leak) so every weight-consuming kernel reads raw BF16 with zero runtime FP32→BF16 conversion and halved weight DRAM traffic — `k_gemm_bf16` (raw `W_bf16` `uint4` loads; **`qkv` `1.176×`**, **`fc1` `1.054×`**, **`fc2` `1.014×`**), `k_conv3x3_bf16_w16` (`56` regs on `sm_120`, `uint2` loads; **`1.023–1.042×`**), `k_convt2x2_bf16_w16` (`79` regs, `uint4` loads; **`1.231×`** @ `74×74 256→128`, **`1.101×`** @ `148×148 128→64`); plus `k_moge2_flash_attn_bf16` with preloaded `Q * (0.125 * log2(e))`, single-instruction `exp2f` online softmax, and scalar V shuffle (`__launch_bounds__(128, 5)`, **`0 B`** spills on BOTH `sm_80` and `sm_120`) and runtime opt-out `FDIT_MOGE2_BF16_WEIGHTS_OFF=1` for honest same-binary ABBA — live RTX 5060 Ti (`sm_120`) verification **30/30** PASS (`depth_cosine=1.0000000`, `normal_cosine=1.0000000`, `mask_mae=0.000e+00`, **`0 B`** VRAM leak), E2E ABBA warm median **31.558 → 30.505 ms** (**-1.053 ms**, **1.035×**); public C ABI unchanged at **385/385** exact dynamic exports.
- **Built for real consumer GPUs (4–16 GiB)** — Frees the diffusion generator before decoding and streams layers asynchronously over PCIe when VRAM is tight, preventing system-RAM swap stalls.
- **Native 4-bit, 6-bit &amp; 8-bit quantization** — Loads read-only `.safetensors` checkpoints directly with Blackwell 4-bit (`NVFP4`) on RTX 50 series and fast 4/6/8-bit kernels on RTX 30/40 series, delivering sharper results than naive two-pass quantization.
- **100% reproducible, zero memory leaks** — Repeat runs produce byte-for-byte identical PNGs (`39/39` multi-res stress cases verified) with `0 B` leaked VRAM across repeated cycles.
- **Drop-in ComfyUI support** — Includes optional custom nodes (`comfy_node/`) that handle text and image encoding automatically for artists, alongside the C++ CLI and a clean **`385`-function C API** exported across **`55` public headers** compiled from **`63` pure-CUDA/C++ sources** (`cuda/include/*.h`, verified `385/385` by `w2_full_ffi_parity.rs` with `0` missing, `0` leaked symbols, and `STACK:0`/`LOCAL:0` on real RTX 5060 Ti 16GB (`sm_120`) + `sm_80`, verified 2026-12-09 and re-verified at HEAD `6eef915`).

---

## Showcase Gallery

Every image below was rendered **live** on an **NVIDIA GeForce RTX 5060 Ti (16 GiB)** with `ferrite_dit_cli` (4 steps, `CFG 1.0`, narrative prompts pre-encoded once with `Qwen3` in Python). Warm times measure **diffusion + image decode** with the model loaded in VRAM.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/showcase/automotive_studio.jpg" alt="Classic Silver Grand Tourer Studio Photo" width="100%" /><br/>
      <sub><strong>Classic Grand Tourer</strong> · FLUX.2 9B (4-bit) · 1344×768 · <code>1.81 s</code> warm</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/showcase/cafe_dusk_paris.jpg" alt="Parisian Cafe Luna at Blue Hour" width="100%" /><br/>
      <sub><strong>Café Luna at Dusk</strong> · FLUX.2 9B (4-bit) · 1344×768 · <code>1.81 s</code> warm</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/showcase/glass_caustics_macro.jpg" alt="Venetian Amber and Cobalt Glass Caustics Macro" width="100%" /><br/>
      <sub><strong>Venetian Glass Caustics</strong> · FLUX.3 (4-bit) · 1024×1024 · <code>1.05 s</code> warm</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/showcase/porcelain_kintsugi.jpg" alt="Celadon Ceramic Kintsugi Bowl Still Life" width="100%" /><br/>
      <sub><strong>Celadon Kintsugi</strong> · FLUX.2 9B (4-bit) · 1024×1024 · <code>1.69 s</code> warm</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="31.9%" align="center">
      <img src="docs/assets/showcase/editorial_portrait.jpg" alt="Dark-Luxury East Asian Beauty Editorial Portrait" width="100%" /><br/>
      <sub><strong>Editorial Portrait</strong> · FLUX.2 9B KV (<code>INT8</code> + LoRA fold) · 1152×1664 · <code>1.76 s</code> base → <code>6.29 s</code> hi-res</sub>
    </td>
    <td width="68.1%" align="center">
      <img src="docs/assets/showcase/architecture_pavilion.jpg" alt="Minimalist Japanese Lake Pavilion at Sunrise" width="100%" /><br/>
      <sub><strong>Misty Lake Pavilion</strong> · FLUX.2 9B (4-bit) · 1216×832 · <code>1.76 s</code> warm</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/showcase/solarpunk_conservatory.jpg" alt="Cathedral-Scale Victorian Botanical Conservatory" width="100%" /><br/>
  <sub><strong>Victorian Botanical Conservatory</strong> · FLUX.2 9B (4-bit) · 1344×768 · <code>1.81 s</code> warm</sub>
</p>

### Image-to-Image Transformation (`--init-latent --denoise --flux2-shift`)

*Note: `--init-latent` reads a BF16 latent `.bin`. The standalone C++ library now ships the native **FLUX.2 VAE Encoder + Decoder** (plus `8K` O(1) row-strip streaming and 16-bit OpenEXR export), so RGB photos can be encoded natively — or reuse a latent saved via `--save-latent`.*

<p align="center">
  <img src="docs/assets/showcase/i2i_transform.jpg" alt="Warm Sunrise Pavilion to Snow-Covered Winter Dusk I2I Transformation" width="100%" /><br/>
  <sub><strong>Sunrise → Winter Twilight</strong> · Single-pass restyling from the pavilion above · FLUX.2 9B (4-bit) · 1216×832 · <code>1.76–1.81 s</code> per strength</sub>
</p>

### Seamless `4K` (`4096×4096` · 16.8 MP) Tiled Image Decoder

<p align="center">
  <img src="docs/assets/showcase/vae_4k_crop.jpg" alt="4096x4096 5x5 Tiled VAE Zero-Seam Native Zoom" width="100%" /><br/>
  <sub><strong>Zero-Seam 4K Decode</strong> · Full <code>4096×4096</code> overview with <code>5×5</code> tile grid (left) and unmodified <code>1:1</code> crop across a 4-tile boundary marked by outer edge ticks (right) · <code>3.32 s</code> in <code>1.03 GiB</code> VRAM (<code>0.63 GiB</code> in low-VRAM mode)</sub>
</p>

<details>
<summary><strong>Full Prompts, Seeds, Flags &amp; Exact Hashes (click to expand)</strong></summary>

All raw lossless PNG outputs were checked for determinism; JPEGs shown above are lightweight quality-92 exports. These showcase images predate the native text encoder and were encoded once in Python/PyTorch via `Qwen3-VL-4B INT8` (`FLUX.3`: `~0.16–0.20 s` warm for `80–160` tokens, `~0.23–0.28 s` for `240`-token long narrative prompts; cold load `~3.0 s`, `4.7 GiB` peak alloc) or `Qwen3-8B FP8` (`FLUX.2`: `~0.67 s` warm for `512` tokens; cold load `~5.0 s`, `8.4 GiB` peak alloc). Prompt encoding is now fully native: the C++/CUDA **Qwen3 TE** (`4B` / `8B` / `32B AWQ`) runs ~`25×` faster than PyTorch with zero Python.

1. **Classic Grand Tourer** (`automotive_studio.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=42` · `--attn sage --flux2-shift` · DiT `1,543.1 ms` + VAE `262.0 ms` · cold `2.81 s` · `6,705.6 MiB` · SHA `d3d316ad52a2`
   > *A classic 1960s silver metallic European grand tourer sports car parked at a confident three-quarter angle across dark wet volcanic slate tiles inside a vast minimalist architectural concrete studio. Framed low and wide from the front fender with generous negative space along the moody dark background wall, allowing the sculpted curved roofline, polished chrome grille slats, spoked wire wheels, and glass headlamp domes to command the composition. Photographed on a Phase One IQ4 150MP medium format camera with an 80mm lens at f/5.6, crisp edge-to-edge optical clarity and completely clean digital tonal gradation with zero noise. Illuminated by a single monumental overhead softbox light strip that sweeps an unbroken liquid specular highlight along the brushed aluminum hood and fenders, balanced against soft cool slate fill reflected cleanly in the shallow water film on the floor. Every surface shows immaculate physical detail: fine metallic silver lacquer, machined chrome bevels, supple saddle-tan leather glimpsed through clean glass, and damp mineral pores in the dark stone.*
2. **Café Luna at Dusk** (`cafe_dusk_paris.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=88` · `--attn sage --flux2-shift` · DiT `1,548.0 ms` + VAE `262.5 ms` · cold `2.82 s` · `6,705.6 MiB` · SHA `0d82fac24d0c`
   > *A quiet Parisian corner bistro at blue-hour dusk just after a gentle evening rain. Above the tall arched brass-framed glass windows stretches a crisp cream canvas awning featuring clean dark serif gold-trimmed lettering that reads "CAFE LUNA". Inside the inviting windows, warm amber tungsten globe lamps illuminate marble-topped bistro tables, bentwood chairs, and shimmering glassware, while two empty woven rattan chairs rest beneath the shelter of the awning beside a small potted olive tree. Captured slightly off-center at eye level on a Leica SL3 with a 50mm lens at f/1.8, rendering clean sharpness across the storefront lettering and gentle silky background blur down the historic Haussmann limestone street. Cool deep cobalt twilight overhead contrasts richly with the glowing golden amber interior light spilling across dark wet granite cobblestones in smooth mirrored reflections. Crisp carved limestone moldings, damp woven awning fabric, brushed warm brass door handles, and pristine clean smooth shadows.*
3. **Venetian Glass Caustics** (`glass_caustics_macro.jpg`) — `FLUX.3 NVFP4` · `1024×1024` (`lat=64×64`) · `seed=55` · `--prog-ramp --flux2-shift` · DiT `916.7 ms` + VAE `130.8 ms` · cold `1.66 s` · `3,805.6 MiB` · SHA `78df9bf4af08`
   > *A sculptural hand-blown Venetian art glass vessel with sweeping organic ripples of translucent honey-amber and deep cobalt blue resting alone on a slab of pale honed Roman travertine stone against a quiet warm cream plaster wall. Composed tightly in a balanced square frame with generous clean negative space allowing the projected light pattern to flow across the right foreground. Photographed on a 100mm f/4 macro lens with immaculate focus along the curved glass rim and crisp projected caustics, smooth clean digital tonal transitions and zero noise. A single intense diagonal shaft of late-afternoon sunlight pierces through the blown glass body, igniting glowing internal amber highlights and throwing intricate, razor-sharp ribbons of golden, sapphire, and prismatic rainbow refractive caustics across the matte pitted travertine surface. Delicate tiny micro-bubbles suspended inside thick optical glass and crisp mineral stone pores.*
4. **Celadon Kintsugi** (`porcelain_kintsugi.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1024×1024` (`lat=64×64`) · `seed=8888` · `--attn sage` · DiT `1,559.3 ms` + VAE `130.7 ms` · cold `2.97 s` · `6,705.6 MiB` · SHA `28e6076324e6`
   > *Fine-art studio still life photograph of a handmade matte celadon ceramic tea bowl repaired with luminous 24k gold kintsugi seams, resting on a weathered dark charred-cedar slab beside a single white camellia blossom with fine dewdrops, soft directional window light emerging from deep obsidian shadows, subtle glaze crackle micro-texture, tranquil Japanese wabi-sabi composition, medium format*
5. **Editorial Portrait** (`editorial_portrait.jpg`) — **2-stage pure C++/CUDA beauty workflow:** Stage 1 base `FLUX.2 [klein] 9B NVFP4` (`832×1216`, `seed=2026`, `4` steps, zero LoRA, DiT `1,509.5 ms` + VAE `254.9 ms` = **`1.76 s`** warm, SHA `f89673ba4903`) → Stage 2 hi-res skin refine **`FLUX.2 [klein] 9B KV INT8`** (`1152×1664`, `1.92 MP`, `lat=104×72`, `seed=2026`, `4` steps, I2I `denoise=0.40` + `--ref-latent` KV-cache lock, `--attn sage --flux2-shift --vae-sync-gn 1`) with [`dx8152/Flux2-Klein-9B-Enhanced-Details`](https://huggingface.co/dx8152/Flux2-Klein-9B-Enhanced-Details) (`realistic.safetensors`, rank `64`, `strength=0.70`, **Apache-2.0**) algebraically folded via `FWHT-256 ConvRot` (`112/112` layers mapped, `min_cos=0.999917`, `0 ms` runtime overhead) · KV prefill `474.9 ms` + DiT `5,248.6 ms` + VAE `564.4 ms` (`6,287.9 ms` = **`6.29 s`** warm) · cold `11.97 s` · `13,345.6 MiB` · SHA `bae62e1d03d3`
   > *realistic, Unretouched Hasselblad X2D 100C 90mm f/2.5 studio beauty campaign photograph at f/4 of the exact same young Korean woman in her early twenties, preserving her serene symmetrical face, gentle direct gaze, sleek jet-black low chignon with curved romantic temple tendrils, delicate diamond and white-gold stud ear cuff, structured ivory-trimmed black velvet sleeveless couture top, and deep midnight-slate dark velvet curtain backdrop. Hyper-detailed authentic human skin texture with ultra-fine natural pores visible across the nose bridge, inner cheeks, forehead, and chin; delicate microscopic skin grain and subtle natural sebum sheen on the nose tip and cheekbones instead of airbrushed matte powder; fine soft translucent peach-fuzz vellus hair catching the cool rim light along the cheeks and jawline; authentic faint natural under-eye skin texture and delicate clavicle and neck skin grain; fine vertical lip micro-lines and glossy natural moisture under sheer satin rose-berry lip tint, with softer subtle cheek blush rather than heavy studio paint. Razor-sharp individual eyelashes, feathered natural eyebrow micro-hairs, intricate dark-brown iris fiber detail around crisp round beauty-dish catchlights, and tactile brushed black velvet fabric weave with finely stitched ivory trim. Keep her face youthful, luminous, refined East Asian high-beauty — genuinely alive and real, not aged, no heavy blemishes, no harsh over-sharpened HDR, no waxy airbrushing.*
6. **Misty Lake Pavilion** (`architecture_pavilion.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1216×832` (`lat=52×76`) · `seed=77` · `--attn sage --flux2-shift` · DiT `1,514.1 ms` + VAE `249.4 ms` · cold `2.78 s` · `6,695.6 MiB` · SHA `e6646a34006c`
   > *A serene contemporary Japanese pavilion constructed from warm horizontal cedar timber, pale honed travertine stone, and floor-to-ceiling frameless glass, cantilevered effortlessly over a mirror-still misty mountain lake at early sunrise. The low architectural silhouette sits centered in a calm symmetrical composition with dark cypress silhouettes receding into soft silver valley mist across the far shore and a smooth pale sky gradient above. Shot on a medium format camera with a 24mm tilt-shift lens at f/8, guaranteeing ruler-straight vertical mullions and tack-sharp architectural geometry across the entire frame. Low warm amber morning sunlight breaks obliquely across the lake, carving crisp diagonal light shafts across the travertine terrace and kissing the water surface with soft rose-gold warmth against cool misty slate reflections. Rich tactile details include pale porous travertine stone blocks, fine natural cedar woodgrain, minimal blackened steel roof fascia, and serene glassy reflections.*
7. **Victorian Botanical Conservatory** (`solarpunk_conservatory.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=99` · `--attn sage --flux2-shift` · DiT `1,551.6 ms` + VAE `262.8 ms` · cold `2.82 s` · `6,705.6 MiB` · SHA `99b24ec5ea9a`
   > *Interior of a breathtaking cathedral-scale Victorian botanical conservatory built from soaring arched white-painted wrought iron ribs and towering crystalline glass vaults. Lush giant tree ferns, glossy monstera fronds, cascading emerald mosses, and blooming white orchids frame a winding pale limestone path crossing a low stone bridge over a crystal-clear turquoise koi pond fed by a delicate sunlit waterfall dropping from a mossy stone grotto. Shot symmetrically down the soaring central nave on a full-frame camera with a 24mm lens at f/4, emphasizing majestic vertical height, delicate iron filigree, and layered botanical depth. Brilliant golden late-morning sunbeams angle cleanly through the bright glass roof panes, lighting translucent emerald leaves from behind against cool deep forest shadows below. Immaculate surfaces of limestone pavers, riveted ironwork, shimmering water revealing smooth river pebbles and vibrant orange-and-white koi, and crisp veined foliage.*
8. **I2I Winter Twilight** (`i2i_transform.jpg`) — Source: `architecture_pavilion.jpg` latent · `seed=108` · `--attn sage --flux2-shift` · `d=0.56` (`1,555.9 ms` DiT + `256.5 ms` VAE, first cold-disk run, SHA `ac155d3978cd`) · `d=0.70` (`1,510.2 ms` DiT + `247.7 ms` VAE, warm cache, SHA `b69a5e3d3c2f`).
   > *The same minimalist Japanese cedar, travertine, and glass pavilion cantilevered over the calm mountain lake, transformed into a quiet winter twilight evening during deep cobalt blue hour. A thin, perfectly flat, uniform layer of fresh white snow rests evenly along the razor-flat horizontal cantilevered roof fascia with crisp straight architectural lines and zero piled mounds or domes. A light delicate dusting of fresh white snow and crisp frost patches coats the foreground pale travertine stone boardwalk planks and terrace edges, while pine trees and distant mountain peaks are blanketed in white winter snow under softly falling snowflakes. Warm glowing amber paper lanterns float gently on the dark mirror-still lake beside the terrace, casting rich golden reflections across the icy water. Inside the floor-to-ceiling glass walls, a cozy warm hearth glows bright amber-gold against the deep indigo winter evening sky. Crisp medium-format tilt-shift architectural photography with ruler-straight horizontal roofline, clean smooth shadows, and vivid blue-and-gold contrast.*
9. **4K Zero-Seam Crop** (`vae_4k_crop.jpg`) — Source: `cafe_dusk_paris` generated at native `1536×1536` (`seed=88`, `4,299.9 ms` DiT + `599.2 ms` VAE, SHA `9fb1aa32f994`), upscaled &amp; tiled-encoded to `[1, 128, 256, 256]` via `flux2-vae`, decoded standalone with `--vae-only --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1` (`3,323.1 ms` decode, `16.5 ms` PNG write, `w=94.8 MiB + scr=813.0 MiB`, standalone peak `1,051.6 MiB` = `1.03 GiB` VRAM, SHA `e6823daed368`; unmodified `1024×1024` crop centered on the `(1760, 2592)` 4-tile overlap intersection).

</details>

---

## Performance & Memory

> **What is timed?** Benchmarks measure **4-step image diffusion + VAE image decoding** on an **NVIDIA GeForce RTX 5060 Ti (16 GiB)** using cached prompt embeddings. *Cold CLI launch* includes starting the process, loading weights into VRAM, running all 4 steps, decoding, and writing the PNG. Separate one-time prompt encoding in Python/PyTorch takes `~0.16–0.20 s` warm (`Qwen3-VL-4B`, `FLUX.3`, `80–160` tok; cold load `~3.0 s`, `4.7 GiB` alloc) or `~0.67 s` warm (`Qwen3-8B`, `FLUX.2`, `512` tok; cold load `~5.0 s`, `8.4 GiB` alloc) — run sequentially and unload before diffusion on 4–8 GiB GPUs. Memory reports real peak GPU VRAM (`cudaMemGetInfo`; `1 GiB = 1,024 MiB ≈ 1.07 GB`).

<p align="center">
  <img src="docs/assets/charts/chart_headline_speed.png" alt="Headline 1024x1024 Generation Speed and Image Decoder Speedup" width="100%" /><br/>
  <sub><strong>FLUX.3 (4-bit)</strong> finishes a <code>1024×1024</code> image in <strong>0.99 s warm</strong> (<code>1.60 s</code> cold in stress matrix; best <code>1.59 s</code>). The custom FP16 image decoder runs <strong>4.5× faster</strong> than PyTorch + cuDNN and is <code>+1.14 dB</code> PSNR sharper than our BF16 decoder.</sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_resolution_scaling.png" alt="Multi-Resolution T2I Latency and VRAM Scaling from 512x512 to 2048x2048" width="100%" /><br/>
  <sub>Even at native <strong>2048×2048 (4.2 MP)</strong>, peak VRAM stays under <strong>4.9 GiB</strong> (<code>4.85 GiB</code>) on FLUX.3 and under <strong>8.2 GiB</strong> (<code>8.13 GiB</code>) on FLUX.2 9B. <em>Note: <code>1344×768</code> exceeds a single <code>1024px</code> decoder tile, so it uses <code>2×1</code> overlapping tiles (<code>+0.13 s</code> vs <code>1024×1024</code>).</em></sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_low_vram.png" alt="Peak GPU VRAM Footprint across Consumer GPUs from 4 GiB to 16 GiB" width="100%" /><br/>
  <sub><strong>Low-VRAM Streaming Mode</strong> cuts <code>1024×1024</code> diffusion peak memory to <strong>1.26 GiB</strong> (FLUX.3, <code>1.5 s</code> DiT) and <strong>4.10 GiB</strong> (FLUX.2 9B, <code>2.1 s</code> DiT), while seamless <strong>4K decoding</strong> needs as little as <strong>0.63 GiB</strong>.</sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_optimization_journey.png" alt="Optimization Trajectory from Baseline to Sub-Second Inference" width="100%" /><br/>
  <sub>Cumulative verified speedup across 22 optimization phases (zero-anchored axes): decoder cut from <strong>569 → 127 ms</strong> (<code>−78%</code>) and cold CLI launch from <strong>2.47 → 1.59 s</strong> (<code>−0.88 s</code> best; <code>1.60 s</code> in multi-res matrix).</sub>
</p>

<details>
<summary><strong>Detailed Benchmark Tables — Linux (RTX 5060 Ti), Windows 11 (RTX 3060) &amp; A100 Reference (click to expand)</strong></summary>

Full Linux (`39`-case) and Windows 11 (`RTX 3060 12 GiB`) T2I, I2I, `4K` tiled VAE, `20×` continuous soak, bit-exact SHA-256 hashes, PyTorch `BF16` oracle parity, and leak telemetry live in **[docs/STRESS_AND_BENCHMARK_REPORT.md](docs/STRESS_AND_BENCHMARK_REPORT.md)**. Windows WDDM Phase 1–2 interleaved A/B results live in **[docs/WINDOWS_OPTIMIZATION_PLAN.md](docs/WINDOWS_OPTIMIZATION_PLAN.md)**; kernel-level metrics (`FWHT-256`, register/stack audits, oracle hashes) live in **[docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md)** and **[docs/BENCHMARK_RESULTS_2026-12-06.md](docs/BENCHMARK_RESULTS_2026-12-06.md)**.

#### 1. Multi-Resolution T2I Matrix — `RTX 5060 Ti 16 GiB` (`4` steps, `2×` runs, `100%` deterministic)

| Resolution | `FLUX.3` (4-bit, `txt=80`) Warm | `FLUX.3` Cold | `FLUX.3` VRAM | `FLUX.2 9B` (4-bit, `txt=512`) Warm | `FLUX.2 9B` Cold | `FLUX.2 9B` VRAM | VAE Tiles |
|---|---:|---:|---:|---:|---:|---:|---|
| `512×512` | `0.24 s` (`242 ms`) | `0.85 s` | `3.41 GiB` (`3,490 MiB`) | `0.46 s` (`464 ms`) | `1.48 s` | `6.15 GiB` (`6,302 MiB`) | `1×1` |
| `768×768` | `0.52 s` (`519 ms`) | `1.13 s` | `3.52 GiB` (`3,608 MiB`) | `0.88 s` (`879 ms`) | `1.89 s` | `6.32 GiB` (`6,472 MiB`) | `1×1` |
| `1024×1024` | **`0.99 s`** (`993 ms`) | `1.60 s` *(best `1.59 s`)* | `3.70 GiB` (`3,786 MiB`) | **`1.53 s`** *(`1.42 s` @ `txt=128`)* | `2.55 s` *(`2.45 s` @ `txt=128`; best `2.44 s`†)* | `6.55 GiB` (`6,706 MiB`) | `1×1` |
| `832×1216` | `1.09 s` (`1,085 ms`) | `1.71 s` | `3.68 GiB` (`3,770 MiB`) | `1.62 s` (`1,617 ms`) | `2.63 s` | `6.54 GiB` (`6,696 MiB`) | `1×2` |
| `1216×832` | `1.08 s` (`1,079 ms`) | `1.69 s` | `3.68 GiB` (`3,770 MiB`) | `1.61 s` (`1,610 ms`) | `2.62 s` | `6.54 GiB` (`6,696 MiB`) | `2×1` |
| `1344×768` | `1.12 s` (`1,124 ms`) | `1.75 s` | `3.70 GiB` (`3,786 MiB`) | `1.66 s` (`1,662 ms`) | `2.67 s` | `6.55 GiB` (`6,706 MiB`) | `2×1` |
| `1920×1088`* | `2.94 s` (`2,941 ms`) | `3.56 s` | `4.08 GiB` (`4,176 MiB`) | `3.91 s` (`3,912 ms`) | `4.93 s` | `7.08 GiB` (`7,246 MiB`) | `3×2` |
| `1536×1536` | `3.08 s` (`3,076 ms`) | `3.85 s` | `4.18 GiB` (`4,280 MiB`) | `4.18 s` (`4,182 ms`) | `5.20 s` | `7.21 GiB` (`7,386 MiB`) | `2×2` |
| `2048×2048` | `7.04 s` (`7,045 ms`) | `7.97 s` | `4.85 GiB` (`4,962 MiB`) | `8.77 s` (`8,767 ms`) | — | `8.13 GiB` (`8,324 MiB`) | `3×3` |

*\*Nearest multiple-of-16 latent resolution to `1920×1080` (`120×68` patches). †`2,438.2 ms` (`2.44 s`) measured at `txt=128` in Phase K-21; `txt=128` stress-matrix peak VRAM is `6.49 GiB` (`6,649.6 MiB`). `FLUX.2 [klein] 9B KV` (`INT8`, `1024²`, `txt=512`): `2.24 s` warm (`2,112.4 ms` DiT + `130.8 ms` VAE), `3.77 s` cold, `10.60 GiB` (`10,857.6 MiB`) VRAM.*

#### 2. Standalone `4096×4096` (16.78 MP) Hann-Tiled VAE (`RTX 5060 Ti`, `--vae-sync-gn 1`)

| Grid | Tile / Overlap | Decode (`ms`) | PNG Write (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| `5×5` Hann | `64 / 12` | `3,316.3` | `41.3` *(stress; `16.5–25.6` photo)* | `3,593.2` *(stress; `3,512–3,597` photo)* | `1.03 GiB` (`1,051.6 MiB`) |
| `7×7` Hann | `48 / 12` | `3,636.5` | `32.3` | `3,908.7` | `0.69 GiB` (`711.6 MiB`) |
| `7×7` Hann (low-VRAM) | `44 / 8` | **`3,046.1`** *(iso: `3,027.3`)* | `30.6` | **`3,314.6`** | **`0.63 GiB`** (`641.6 MiB`) |

#### 3. Windows 11 WDDM Reference — `RTX 3060 12 GiB` (`sm_86`, MSVC `19.38` + CUDA `12.8`, Standalone CLI)

Verified natively on Windows 11 WDDM (`HwSchMode=1`, zero Python / PyTorch / ComfyUI / cuDNN during DiT + VAE + PNG) with **`3.3×`** faster Win32 `ReadFile` + pinned ring loading (`2,171 → 648 ms`), `-256 MiB` single-slab `WeightArena`, `1.77×` `4 KiB` PRMT-LUT `W4A8` (`70.2 TOPS` `sm_86`), and automatic `--flux3-shift` ($\mu = 1.93586$) on `FLUX.3 SD` (`flow_map=1`):

| Model &amp; Mode (`4` steps) | Resolution | Load | DiT | VAE | Warm `DiT+VAE` | Cold-to-PNG | VRAM Delta | Notes / Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `FLUX.3 SD INT8` (`--prog-sparge`, `GRAPH=1`) | `1024×1024` | `0.65 s` | **`2.63 s`** | `0.35 s` (`1×1`) | **`2.98 s`** | **`3.82 s`** | `5.32 GiB` (`5,446 MiB`) | `100%` det · **`25.81 dB`** (`bf16`) vs `BF16` |
| `FLUX.3 SD INT8` (`--attn sage`, `GRAPH=1`) | `832×1216` | `0.64 s` | **`2.59 s`** | `0.88 s` (`1×2`) | **`3.47 s`** | **`4.29 s`** | `5.30 GiB` (`5,430 MiB`) | **`32.91 dB`** vs PyTorch `BF16` (`31.15 dB` vs `KSampler`) |
| `FLUX.3 SD W4A8` (`LOW_VRAM=1` W-6 + `GRAPH=1`) | `1344×768` | **`0.45 s`** | **`3.01 s`** | `0.76 s` (`2×1`) | **`3.77 s`** | **`4.36 s`** | **`3.57 GiB`** (`3,654 MiB`) | `1.36×` faster vs pre-W-6 (`3.95 → 2.91 s` `1K`) |
| `FLUX.3 SD INT8` (I2I `d = 0.35 / 0.55 / 0.72`) | `1024×1024` | `0.65 s` | **`2.62–2.76 s`** | `0.34 s` (`1×1`) | **`2.96 s`** | **`3.77–3.93 s`** | `5.31 GiB` (`5,442 MiB`) | Monotonic `cos`: `0.947 → 0.920 → 0.792`, bit-exact |
| `FLUX.3 SD INT8` (FHD, W-4 multi-tile graph) | `1920×1088` | `0.67 s` | `6.68 s` | `2.07 s` (`3×2`) | `8.75 s` | **`9.59 s`** | `5.69 GiB` (`5,828 MiB`) | Seam-free `3×2` Hann sync-GN |
| `FLUX.3 SD INT8` (`STREAM_BLOCKS=2` W-5) | `2048×2048` | `1.33 s` | `18.06 s` | `3.27 s` (`3×3`) | `21.33 s` | `23.10 s` | **`2.43 GiB`** (`2,486 MiB`) | `5.43 GiB` model rendering native `2K` in `< 2.5 GiB` |
| `FLUX.2 9B INT8` (`STREAM_BLOCKS=1`, `--flux2-shift`) | `1024²` / `832×1216` | `1.83–2.10 s` | **`4.99–5.13 s`** | `0.35–0.67 s` | **`5.48–5.65 s`** | **`8.08–8.21 s`** | **`5.36 GiB`** (`5,488 MiB`) | `9.44 GB` 9B model inside half of 12 GiB VRAM |
| Standalone `4K` VAE (`7×7 44/8`, `--vae-sync-gn 1`) | `4096×4096` | `0.05 s` | — | **`7.17 s`** | **`7.17 s`** | **`7.49 s`** | **`~0.52 GiB`** *(delta)* | W-4 auto multi-tile graph (`-114 ms`), `100%` det |

*Continuous Windows stability: **20-image mixed-res soak** (`65.56 s`, `80` DiT steps + `20` VAE decodes) passed **`20/20` bit-exact**, **`0.0 MiB` steady VRAM drift** (`7,291.5 MiB` flat), `57 → 66 °C` (`1,927–1,965 MHz`, zero throttling); **10-cycle `INT8 ↔ W4A8` swap** passed with **`0 B` VRAM drift**; `compute-sanitizer --tool memcheck --leak-check full` passed with **`0 errors · 0 bytes leaked`**.*

#### 4. Certified Datacenter Reference — `A100-SXM4-40GB` (`sm_80`, `1410 MHz` locked, `4ebc911`)

| Benchmark | Result | Peak VRAM / Throughput | Verification |
|---|---|---|---|
| `1024²` Zero-cuDNN BF16 VAE (`auto`) | **`71.88 ms`** (`1.85×` vs baseline) | `1.34 GiB` (`1,373.9 MiB`) | `0/3,145,728` diff bytes vs untuned |
| `4096²` Hann `5×5` / `7×7` | **`1.91 s`** / `2.03 s` | `1.36` / `1.02 GiB` | `100%` bitwise identical repeat |
| `SageAttn-2` (`N=4608, H=24` / `32`) | **`1.35 ms`** / `1.82 ms` | **`193.9`** / `191.6 TFLOP/s` (`1.82×` FA-2) | `cos = 0.999987` |
| `compute-sanitizer memcheck` | **`6 / 6` PASS** | `--leak-check full` | **`0 errors · 0 bytes leaked`** |

</details>

---

## Which GPU Do I Need?

Ferrite-DiT supports **NVIDIA RTX 30 / 40 / 50 series** and **Ampere+ datacenter GPUs** (`CUDA 12.8+`). Native 4-bit `NVFP4` runs on RTX 50 series (Blackwell); RTX 30/40 series use fast `W4A8`, `W6A8`, or `INT8` weights (`1 GiB = 1,024 MiB ≈ 1.07 GB`).

| Your GPU VRAM | Example Cards | Recommended Mode | Peak VRAM (`1024²`)* | Est. Relative Speed (`1024²`)† | `4K` Decode |
|---|---|---|---:|---|---|
| **4 – 6 GiB** | RTX 3050 · Laptop 3060 / 4050 | `FLUX.3` + **Streaming** (`FDIT_STREAM_BLOCKS=2`) | **`1.26 GiB`** | `~0.6×` full speed (`1.5 s` DiT on 5060 Ti) | `0.63 GiB` (`tile=44`) |
| **8 GiB** | RTX 3060 8G · 3070 · 4060 · 5060 | `FLUX.3` full **or** `FLUX.2 9B` streaming (`=1`) | **`3.70 – 4.10 GiB`** | `1.0×` (`FLUX.3`) / `~0.65×` (`9B` stream) | `0.63 GiB` (`tile=44`) |
| **12 GiB** | RTX 3060 12G · 4070 · 5070 | `FLUX.3` full (`INT8`/`W4A8`) · `FLUX.2 9B` (`4-bit` full / `INT8` `stream=1`) up to **`2048²`** | **`3.57 – 8.13 GiB`** | `2.98 s` (`F3 INT8`) · `5.48 s` (`F2 9B` stream) measured on **RTX 3060 12G Win11** | `0.52–1.03 GiB` |
| **16 GiB+** | RTX 4060 Ti 16G · 5060 Ti 16G · 4080 · 5090 | All models full speed (`NVFP4` &amp; `INT8`) | **`3.70 – 10.60 GiB`** | `0.99 s` (`F3`) · `1.42–1.53 s` (`F2 9B`) | `1.03 GiB` (`tile=64`) |

*\*DiT + VAE stage only. On **4–8 GiB GPUs**, run the one-time `Qwen3` text encoder sequentially (and unload it before launching DiT), or offload to CPU / use ComfyUI automatic memory management. †Speeds scale with GPU tensor-core throughput; `W4A8`/`INT8` on RTX 30/40 runs slightly slower than native Blackwell `NVFP4`.*

---

## Quick Start

### 1. Build (Linux or Windows)

```bash
git clone https://github.com/tatsuyakari1203/ferrite-dit.git
cd ferrite-dit

# Linux (GCC/Clang + CUDA 12.8/13.x + CMake >= 3.22)
# Archs: 80=A100, 86=RTX 30, 89=RTX 40, 120=RTX 50 (or use -DCMAKE_CUDA_ARCHITECTURES=native)
cmake -S cuda -B build/ferrite-dit-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;86;89;120"
cmake --build build/ferrite-dit-build -j"$(nproc)"
```

```powershell
# Windows 10/11 (MSVC 2022 Developer PowerShell)
.\scripts\build_windows.ps1 -Archs "86;89;120" -Config Release
```

### 2. Prepare Weights &amp; Prompt *(One-Time Setup)*

> **Tip for ComfyUI users:** Skip manual prompt/image `.bin` export — jump straight to [Step 4 (`comfy_node/`)](#4-comfyui-drop-in-custom-nodes-optional), which handles text encoding and I2I image encoding automatically once `libferrite_dit.so` / `ferrite_dit.dll` is built.

Download upstream weights (`flux2-vae.safetensors`, `Qwen3` text encoder, and a compatible `INT8 ConvRot` `.safetensors` diffusion checkpoint — see [black-forest-labs on Hugging Face](https://huggingface.co/black-forest-labs) and [docs/BUILD_AND_USAGE.md](docs/BUILD_AND_USAGE.md)), then optionally pack to 4-bit:

```bash
# RTX 50 series (Blackwell) — offline mixed NVFP4 packing from INT8 ConvRot source
python3 src/quantize_mixed_nvfp4.py \
  --src /path/to/flux2_klein9b_int8_convrot.safetensors \
  --out /path/to/flux2_klein9b_nvfp4.safetensors \
  --profile balanced --flux2 --alpha 0.65

# RTX 30 / 40 series (Ampere / Ada) — offline W4A8 packing (or --bits 6 for W6A8)
python3 src/quantize_mixed_w4a8.py \
  --src /path/to/flux2_klein9b_int8_convrot.safetensors \
  --out /path/to/flux2_klein9b_w4a8.safetensors \
  --profile balanced --bits 4
```

Export any `Qwen3` conditioning tensor `cond` (`[1, T, D]`, e.g. `[1, 512, 12288]` for `FLUX.2 9B`) as raw `bfloat16` bytes:

```python
import torch
# Encode once via ComfyUI / Transformers, then save raw BF16 bytes for zero-Python CLI runs:
cond.to(torch.bfloat16).contiguous().view(torch.uint8).cpu().numpy().tofile("prompt_bf16.bin")
```

### 3. Generate Images *(Zero-Python DiT + VAE Runtime)*

Latent dimensions are pixel size divided by 16: `--lat-h (height / 16) --lat-w (width / 16)` (e.g., `64×64` = `1024×1024`, `52×76` = `1216×832`). Pass `--flux2-shift` for `FLUX.2` checkpoints or `--flux3-shift` for `FLUX.3` (auto-enabled on `FLUX.3 SD` `flow_map=1`), and `--prog-ramp` / `--prog-sparge` for progressive sparse attention.

```bash
# Text-to-Image (1024x1024, 4 steps, shifted FLUX.2 schedule)
FDIT_NVFP4_1PASS=1 build/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux2_klein9b_nvfp4.safetensors \
  --txt-bin prompt_bf16.bin \
  --seed 42 --lat-h 64 --lat-w 64 --steps 4 --attn sage --flux2-shift \
  --vae /path/to/flux2-vae.safetensors \
  --out-png output.png

# Image-to-Image (restyle a pre-encoded 1216x832 latent [lat=52x76] at strength 0.56)
FDIT_NVFP4_1PASS=1 build/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux2_klein9b_nvfp4.safetensors \
  --init-latent source_lat_bf16.bin --denoise 0.56 --seed 108 \
  --txt-bin edit_prompt_bf16.bin \
  --lat-h 52 --lat-w 76 --steps 4 --attn sage --flux2-shift \
  --vae /path/to/flux2-vae.safetensors --vae-sync-gn 1 \
  --out-png edited.png

# Low-VRAM Streaming Mode (fits 4-6 GiB GPUs: 1.26 GiB peak DiT VRAM)
FDIT_NVFP4_1PASS=1 FDIT_STREAM_BLOCKS=2 build/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4.safetensors \
  --txt-bin prompt_bf16.bin --seed 55 --steps 4 --prog-ramp --flux2-shift \
  --vae /path/to/flux2-vae.safetensors --vae-tile 44 --vae-overlap 8 --out-png out_lowvram.png

# Seamless 4K (4096x4096, lat=256x256) standalone decode in 0.63 GiB VRAM
build/ferrite-dit-build/bin/ferrite_dit_cli --vae-only \
  --vae /path/to/flux2-vae.safetensors --latent-bin lat_256x256.bin \
  --lat-h 256 --lat-w 256 --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 --out-png out_4k.png
```

```powershell
# Windows 11 standalone CLI (RTX 3060 12 GiB: 3.82 s cold / 2.98 s warm, ZERO Python/ComfyUI/cuDNN)
$env:FDIT_CUDA_GRAPH = "1"
.\build-win\bin\Release\ferrite_dit_cli.exe `
  --safetensors .\models\flux3_image_klein_sd_int8_convrot.safetensors `
  --txt-bin .\prompt_bf16.bin --seed 42 --lat-h 64 --lat-w 64 --steps 4 --prog-sparge `
  --vae .\models\flux2-vae.safetensors --vae-sync-gn 1 --out-png output_win.png
```

### 4. ComfyUI Drop-In Custom Nodes *(Optional)*

```bash
ln -s /path/to/ferrite-dit/comfy_node /path/to/ComfyUI/custom_nodes/ferrite_dit
```

Adds **`17` nodes** under **`Ferrite-DiT`** — `4` legacy Local-CUDA nodes (standalone sampler, C++ tiled VAE decoder, hybrid VAE decoder, Hadamard LoRA folder) plus `13` production nodes spanning Local CUDA and Remote Server SSE backends (`FerriteRemoteServerConfig`, `FerriteLoadModel`, `FerriteQwen3TextEncode`, `FerriteRefKVAttach`, `FerriteGenerate`, `FerriteEditE1v2c`, `FerriteDarkroomFX`, `FerriteSeedVR2Upscale`, `FerriteAlphaAnything`, `FerriteMiniMaxH3Generate`, `FerriteZImageGenerate`, `FerriteDepthMoGe2`, `FerriteDepthBokeh`) — with **zero changes to ComfyUI core** and automatic text/image encoding.

See **[docs/BUILD_AND_USAGE.md](docs/BUILD_AND_USAGE.md)** for all `17` node descriptions, the Rust workspace (`ferrite-server`, `ferrite` CLI, `ferrite-mcp`), full offline quantization instructions, every CLI flag, and all runtime environment toggles.

---

## Unified Ecosystem

One C ABI, four first-class clients. `libferrite_dit.so` / `ferrite_dit.dll` exports **`385` C ABI functions** across **`55` public headers** (compiled from **`63` pure-CUDA/C++ sources**); `ferrite-studio-core` (Rust) binds all `385/385` symbols; `ferrite-server` exposes them over HTTP/SSE/WS; and four clients consume the stack.

```mermaid
flowchart LR
    subgraph Core["C++/CUDA Core"]
        DLL["libferrite_dit.so / ferrite_dit.dll<br/>385 C ABI exports · 55 public headers · 63 CUDA/C++ sources<br/>Flux2/3 · Z-Image DiT · Qwen-Image-2.1 E2E · Qwen3 TE · VAE Enc+Dec<br/>SeedVR2 · MiniMax H3 · Face-ROI · MoGe-2 Depth · Darkroom · Edit Ops"]
    end
    subgraph Rust["Rust Workspace (studio/)"]
        SC["ferrite-studio-core<br/>385/385 FFI bindings<br/>RAII CUDA pipeline · ShotStore<br/>pure-Rust HF Tokenizer · safe Qwen-Image-2.1 API"]
        SV["ferrite-server<br/>/v1/* HTTP·SSE·WS · Bearer auth<br/>/v1/assets · async GPU job queue + cancel<br/>binary Darkroom · --serve-ui · /v1/mcp · 17 MCP tools"]
    end
    subgraph Clients["4 First-Class Clients"]
        UI["Ferrite Studio<br/>Web / Tauri v2 UI<br/>Light·Dark · 390–2560px<br/>Server Switcher · Job Queue"]
        CU["ComfyUI<br/>17 Local CUDA +<br/>Remote Server SSE nodes"]
        CLI["ferrite CLI<br/>dual-mode: local CUDA<br/>or remote --server /v1/*"]
        MCP["ferrite-mcp<br/>--stdio JSON-RPC 2.0<br/>+ /v1/mcp endpoint"]
    end
    DLL --> SC --> SV
    SC --> UI
    SC --> CLI
    SC --> MCP
    SV --> UI
    SV --> CU
    SV --> CLI
    SV --> MCP
```

---

## Architecture

```mermaid
flowchart LR
    P["Native Qwen3 TE (C++/CUDA)<br/>4B / 8B / 32B AWQ<br/>~25x faster than PyTorch"] --> E["Transformer Engine<br/>(FLUX.2 / FLUX.3 Auto-Detect)<br/>4-bit / 6-bit / 8-bit"]
    W["Checkpoint (.safetensors)<br/>mmap + Async PCIe Streaming"] --> E
    E <--> L["GPU Sampler Loop<br/>8 samplers · 7 schedulers<br/>T2I &amp; I2I (Shifted Schedule)"]
    L -- "Frees generator<br/>before decoding" --> V["Native FLUX.2 VAE<br/>Encoder + Decoder<br/>Hann Tiling · 8K O(1) Strip · EXR16"]
    V --> O["Built-In Parallel<br/>PNG / PPM Writer"]
```

<details>
<summary><strong>Under-the-Hood CUDA Engineering Details (click to expand)</strong></summary>

- **Zero-Spill Multi-Arch Kernels (`sm_80;86;89;120`):** `0` compiler warnings (GCC + MSVC `/W4`), `1716/1716 LOCAL:0` across all 4 archs (quad-arch audit at `5d22da7`; Waves FD-W7–W10 kernels keep `STACK:0`/`LOCAL:0`, Z-Image engine live-verified and MoGe-2 depth suite passing), exact `385/385` exported `FDIT_API` C ABI symbols across `55` public headers compiled from `63` pure-CUDA/C++ sources (parity gate `w2_full_ffi_parity.rs`, `0` missing, `0` leaked symbols; Waves FD-W11–W16e landed BEN3 matting, FCEdit/DecFlowEdit, OT tone mapping, Helmlab color space, Pore Graft/COFb, and 3D Angel-Halo, Waves FD-Q21-W1–W5d / FD-W19–W24d / FD-Q21-W7–W7b land the zero-Python Qwen-Image-2.1 E2E stack, zero-reload batch pipeline, Optical Sculpt, safe Rust API, and Pro Color/Retouch suite, and Wave FD-W25 lands V8 skin blotch, ROI chain lock, lens match & MoGe-2 `k_conv3x3` SMEM halo tiling — verified 2026-12-09, re-verified at master `acf6df9`, and re-verified at HEAD `6eef915` on RTX 5060 Ti `sm_120` + `sm_80`, `STACK:0`/`LOCAL:0`).
- **Attention:** Custom deterministic `SageAttn-2` (`mma.sync.m16n8k32.s8` INT8 `QK^T` + `2×`-rate FP16-inner `PV` with FP32 outer accumulator), optional `Sol-Attn` / edge-guarded `SpargeAttn` with device-scalar `d_sol_tau` for 2-slot LRU CUDA Graph replay across progressive sparsity steps, fused QKNorm + 4D RoPE + in-place INT8 `Q` pre-quantization (`-3.41 GB` DRAM), and 0-ULP fused NVFP4 output epilogue in dead shared memory at `2 CTAs/SM`. Wave FD-W12a adds a **SageAttention-2++ FP8-PV** QMMA path (`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`, `S_P=64`, `S_V=4`, m-shift `l>64`, `8×` packed `cvt_f32x4_e4m3x4`) live-benchmarked on RTX 5060 Ti ABBA: up to **`1.355×`** (`N=1024 H=24`: `0.255 → 0.188 ms`, `68.4 TFLOP/s`) and **`1.304×`** at `N=8192 H=24` (`8.543 → 6.549 ms`, **`125.9 TFLOP/s`**; SOL-sparse peak **`163.5 TFLOP/s`**), accuracy `cos = 0.9993–1.000000`, `LOCAL:0` across all `164` kernel variants.
- **Quantization:** Native Blackwell `CUDA_R_4F_E2M1` + swizzled `UE4M3 g16` with offline intra-group RMS SmoothQuant, Step-0 speculative 1-pass `ts0=0.5` SwiGLU quantization (`+1.00 dB` PNG PSNR vs 2-pass) with zero-host-sync GPU overflow fallback, `4 KiB` PRMT-LUT `W4A8` (`70.2 TOPS` on `sm_86`, `1.77×` `4096³`, `1.36×` faster `FDIT_LOW_VRAM=1` DiT) & zero-`I2FP` `W6A8` fused IMMA GEMMs, and Regular Hadamard `FWHT-256` ConvRot (`1,220.9 GB/s` on A100).
- **Zero-cuDNN VAE:** Winograd $F(2\times2, 3\times3)$ + Implicit GEMM with zero-atomic producer-fused GroupNorm-32 epilogues (`3.50 GB` DRAM reads eliminated), `uint4` sparse upsample transforms, in-place bottom-to-top upsample (`-96.3%` D2D copy, `~7.6 MiB` prefix vs `208 MiB`), per-tile CUDA Graph cache (`FDIT_VAE_CUDA_GRAPH=auto`, `-114..-119 ms` on `4K`), consumer `FP16 C16F` accumulation (auto `BF16 C32F` on `sm_80`), and deferred Step-2 async `munmap` (`-83.6 ms` cold start).
- **Windows WDDM Native Runtime (`#ifdef _WIN32`):** Multi-threaded per-handle Win32 `ReadFile` + reusable process-wide `WinStagingPool` (`3.3×` faster cold load vs `MapViewOfFile`), single-slab resident `WeightArena` (`-256 MiB` VRAM), opt-in unbuffered overlapped NVMe IOCP loader (`FDIT_WIN_DIRECT_IO=1`, `0 B` Standby RAM growth), single-slab `PinnedHostArena` for block streaming (`-210 ms` load, `-78.9 ms` teardown), and WDDM `cudaStreamQuery` command-queue flushes.

</details>

---

## Supported Models & Roadmap

| Model | Variant | Precision | Status |
|---|---|---|---|
| **FLUX.3** | Distilled / Base / SD (`flow_map`) | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Supported** (T2I · I2I · 4K · Edit Ops) |
| **FLUX.2** | `[klein] 9B` | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Supported** (T2I · I2I · 4K · Ref-KV) |
| **FLUX.2** | `[klein] 9B KV` | `INT8` (`NVFP4` via quantizer) | **Supported** (Ref-KV attach · hi-res refine) |
| **FLUX.2** | `[klein] 4B` *(Apache-2.0)* | Auto-depth + quantizer | **Supported** |
| **SeedVR2** | `3B` / `7B-sharp` 1-step SR | Native CUDA engine | **Supported** (4K–8K upscale) |
| **MiniMax H3** | `20B` Image T2I | `W4A8` + `INT8` + `BF16` | **Supported** (Qwen3-VL-32B TE + 24L ViT VAE; Studio/Server/CLI wired) |
| **Z-Image-Turbo / Base / Edit** | `6B` S3-DiT (Apache-2.0) | Native zero-cuDNN CUDA engine (`fdit_zimage.cu`) + native 16-ch FLUX.1/Z-Image VAE | **Supported** — Wave FD-W7d live-verified on RTX 5060 Ti: resident INT8 ConvRot + NVFP4 Schema A/B TC GEMM, `0.998 s` warm load (`14.1×` faster), `3.91 s` DiT (`2.34×` faster), `6.66 GiB` VRAM (`-46%`) |
| **Qwen-Image-2.1** | Zero-Python E2E stack (`FD-Q21-W1..W5d`) | Pure-CUDA/C++ tokenizer + TE + VAE + DiT + FunControlNet + pipeline | **Supported** — live RTX 5060 Ti: TE `cos=0.999623`, VAE rFID `2.06`, DiT Base `cos=0.998422` / Turbo `cos=0.998737`, FunControlNet IMMA `651×` (`1.41×` vs PyTorch), Turbo E2E `9.05 s @ 7.23 GiB`, `0 B` leak; zero-reload batch (`FD-Q21-W7`): `2.04×–2.74×` throughput, 4/4 bit-exact parity, plus safe Rust API & `ferrite qwen21-run` / `qwen21-batch` CLI (`FD-W24b/c/d`) |
| **MoGe-2-ViT-S metric depth + optical bokeh** | Monocular depth → physical linear-light bokeh | Native CUDA engine (`fdit_depth_moge2.cu`, `fdit_depth_bokeh.cu`, `fdit_depth.h`) | **Supported** — Wave FD-W10a/b/c live-verified on RTX 5060 Ti (`depth_cosine=1.000000`, `normal_mean_cos=1.000000`, `mask_mae=8.727e-07`, `96/96 PASS`, `STACK:0`/`LOCAL:0`, `0 B` leak, CUDA-Graph zero-alloc bokeh); Wave FD-W10c2 (`de69ddb`) exposes depth + bokeh across ALL 5 surfaces (`253` C ABI · ferrite-studio-core · ferrite-server HTTP · ferrite-mcp stdio · ferrite-cli · `17` ComfyUI nodes; `225/225` Studio Rust tests PASS, `0` clippy warnings); Wave FD-W12b (`e0a8b9f`) zero-trig half-plane bokeh kernel with tiered unroll (`4/8/16/32`) is **`2.51×`** faster at `r=18 blades=6` (`17.488 → 6.977 ms`, `-60.1%`, `max_abs <= 2.98e-7`, `96/96 PASS`, `0 B` leak); Wave FD-W25k (`980b245`) fuses the 4-parity SMEM register-tiled `k_convt2x2` (**2.86×–2.92×** live ABBA, `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS) |
| **BlazeFaceFullRange Face-ROI** | Optical V4.2 skin/eye protection | Native CUDA detector (`fdit_face_roi.cu`, `STACK:0`) | **Live-benchmarked** (IoU `0.9981`) |
| **FLUX.2** | `[dev] 32B` | `guidance_in` + quantizer ready *(untested on real weights)* | **Planned (Phase L-2)** *(low-VRAM streaming)* |
| **FLUX.1** | `schnell` · `dev` · `Kontext` · `Fill` · `Krea` | `12B` + 16-ch tiled `ae.safetensors` VAE | **Planned (Phase L-3)** |

### Upcoming Roadmap (High-ROI)

| Item | Value |
|---|---|
| **BEN2 cutout** | Background-erased transparent cutouts |
| **SageAttn-3** | Next-generation sparse attention backend |

> **Shipped in Waves FD-W26c / FD-W26d (HEAD `345f148`):** Pure-PTX TF32 Tensor-Core fused MoGe-2 encoder-projection dual-GEMM `k_enc_proj` (FD-W26c, `178a03a`; `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_encproj.cpp`) — one pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` fused dual-GEMM replacing the pre-FD-W26c `16x16` baseline path: live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26c baseline **5.87×** @ `P=576` (`0.246 → 0.042 ms`) and **10.58×** @ `P=1369` (`0.589 → 0.056 ms`), `63` regs, `10,240 B` SMEM, `0 B` stack/spills (`STACK:0/LOCAL:0`), **57/57** checks PASS (exact-integer `0.0`, CLS-row NaN isolation, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak). Pure-PTX TF32 Tensor-Core fused Multi-Head FlashAttention-2 `k_moge2_flash_attn` (FD-W26d, `345f148`; `cuda/tests/test_moge2_flash_attn.cpp`) — replaces the per-ViT-block 19-kernel attention sequence (`k_split_qkv` + `6` heads × [`Q@K^T` GEMM + `k_softmax` + `P@V` GEMM]) with ONE single `cudaLaunchKernel` and ZERO `T x T` DRAM score-matrix traffic (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P` into MMA A fragments, `Ks_u32[32][68]` + transposed `Vs_T_u32[64][36]` = `17,920 B` SMEM with 0-way bank conflicts, `sm<80` scalar fallback): live RTX 5060 Ti interleaved ABBA vs VERBATIM 19-kernel TF32 ref **5.23×** @ `T=577` (`0.276 → 0.053 ms`) and **3.67×** @ `T=1370` (`0.704 → 0.192 ms`), **122/122** checks PASS (parity sweeps incl. extreme `[-20,+20]` logits, lossless pow2 `<= 1e-6`, multi-head & single-head NaN isolation, poisoned CUDA Graph bit-exact replay), live end-to-end MoGe-2 inference vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 8.637e-07`, `0 B` VRAM leak (**96/96** PASS) — C ABI surface unchanged at **385/385** (file-scope `static __global__`, zero symbol leaks).

> **Shipped in Waves FD-W25q / FD-W26a (master `da5a2ac`):** Pure-PTX TF32 Tensor-Core MoGe-2 `k_gemm` (FD-W25q, `a3a2589`; `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_gemm.cpp`) — replaces the `64x64x8` FP32 scalar-tiled `k_gemm` (195 calls/inference) with pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`BM=BN=64, BK=16`, `128` threads / `4` warps `2x2`, pre-converted `uint32_t` TF32 SMEM, hoisted warp fragments, FP32 accumulation): live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W25q baseline **1.99×** @ `1370x1536x384` (`mode=1` GELU, `0.205 → 0.103 ms`) and **1.96×** @ `1370x384x1536` (`mode=2` LayerScale+Res, `0.221 → 0.113 ms`), `70` regs, `10,240 B` SMEM, `0 B` stack/spills (`STACK:0/LOCAL:0`), **479/479** checks PASS (incl. `12/12` exact-integer `0.0` checks, poisoned CUDA Graph bit-exact replay), live end-to-end MoGe-2 inference vs PyTorch GT `depth_cosine = 1.000000` / `normal_mean_cos = 1.000000` / `mask_mae = 5.605e-07`, `0 B` VRAM leak (**96/96** PASS). Silicon Speed-of-Light Optical Depth Bokeh (FD-W26a, `da5a2ac`; `cuda/src/fdit_depth_bokeh.cu` + `cuda/tests/test_depth_bokeh_sol.cpp`) — zero ABI / zero workspace-size change (`fdit_depth_bokeh_ws_bytes(w, h) = w * h * 4 * sizeof(float)`): linear `{r, g, b, coc}` packed into `float4` workspace (`LDG.128` single-load taps), `dim3(32, 4)` warp-row gather tiling, exact circular chord `xspan` loop, pre-load polygonal iris rejection, `proj_max_n<3, true>` for 6-blade apertures, warp-uniform in-focus fast path (`__all_sync`), and exact 4-way quadrant symmetry `(+-dx, +-dy)` for circular/even-blade apertures: live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26a baseline **1.86×** (`1.858×`) @ `1920x1080 r=18 blades=6` (`9.229 → 4.967 ms`) and **2.35×** (`2.349×`) @ `1024x1024 r=24 blades=0` (`6.473 → 2.756 ms`), `48` regs (down from `60`), `0 B` stack/spills (`STACK:0/LOCAL:0`), **95/95** SoL checks (`<= 1.13e-6` parity, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak) + **96/96** full depth/bokeh integration suite PASS — C ABI surface unchanged at **385/385** (file-scope `static __global__` + `FDIT_W25B_HIDDEN` / `FDIT_W26A_HIDDEN`, zero symbol leaks).

> **Shipped in Waves FD-W25l-v2 / FD-W25p (master `2cc6b36`):** `ferrite-server` V8 HTTP + MCP endpoints (`dcd6e6e`) — 3 new HTTP POST routes (`POST /v1/v8/skin-blotch` with `image_sha256`, `preset`: `off|natural|standard|editorial|angel-tan`, `opacity`, `linear`, `dry_run`; `POST /v1/v8/lens-match` with `image_sha256`, `preset`: `off|wide-13to27|pro|subtle|natural`, `opacity`, `linear`, `dry_run`; `POST /v1/v8/roi-chain-lock` with `source_sha256`, `edited_sha256`, `shapes` tagged by `kind`: `rect` / `rotated_ellipse`, `dry_run`) plus 3 matching MCP tools in `studio/crates/ferrite-server/src/mcp.rs` (`ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`) bringing the MCP tool catalog to **17 tools** (up from 14) — server test suite **32/32** PASS, `cargo clippy -- -D warnings` 0 warnings. Remote `--server` V8 mode in `ferrite-cli` (`2cc6b36`) — all three V8 commands (`ferrite skin-blotch-v8`, `ferrite lens-match` incl. `--dry-run`, `ferrite roi-chain-lock`) execute remotely over HTTP with upfront client-side validation (`--opacity` finite `[0, 1]`, preset name, shape syntax; `--protect-mask` / `--chain-mask` rejected upfront in remote mode because mask planes are local-only) BEFORE any upload traffic, uploading inputs to `POST /v1/assets`, posting JSON to `/v1/v8/{skin-blotch,lens-match,roi-chain-lock}`, downloading `asset_sha256` from `GET /v1/assets/{sha}` (skipped on `--dry-run`), and writing `--out` atomically — combined CLI suite **67/67** PASS (`11` unit + `21` `cli_e2e` + `18` `w25h_cli_v8` + `12` `w25n_cli_lens_match` + `5` `w25p_cli_v8_remote`), clippy 0 warnings.

> **Shipped in Waves FD-W25k–FD-W25n (master `b808acb`):** Fused 4-parity SMEM register-tiled MoGe-2 `k_convt2x2` (`cuda/src/fdit_depth_moge2.cu`; live RTX 5060 Ti ABBA **2.86×** @ `74×74 Ci=256 Co=128` and **2.92×** @ `148×148 Ci=128 Co=64`, `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS), safe RAII zero-Python Rust lens-match wrappers (`ferrite-studio-core/src/lens_match.rs`: `LensMatchPreset` / `lens_match_config_for_preset` / `apply_lens_match_rgb_f32`, **13/13** live GPU + unit PASS), split `fd_lm_atan2` domain fold at `tan(pi/8)` eliminating axis hue drift (`max|out-in| = 2.086e-6` zero-op, `1.967e-6` vs true `std::atan2`, **123/123** checks PASS, **12.975 ms @ 26MP**, all 6 kernels `STACK:0 / LOCAL:0`), and the zero-Python CLI subcommand `ferrite lens-match` with flags `-i/--input`, `-o/--out`, `--preset off|wide-13to27|pro|subtle|natural`, `--opacity`, `--linear`, `--dry-run`, `--lib-path` (**12/12** offline tests PASS) — C ABI surface unchanged at **385** exports.

> **Shipped in Waves FD-W24b / FD-Q21-W7 / FD-W24c / FD-Q21-W7b / FD-W24d (master `acf6df9`):** Safe RAII zero-Python Rust API in `ferrite-studio-core` (`qwen21_sculpt.rs`: Qwen3-VL tokenizer + Qwen-Image-2.1 E2E + V7 optical sculpt; `45/45` unit + `12/12` FFI tests PASS), zero-reload 4-stage batch choreography `fdit_qwen21_pipeline_run_batch_f32` (Stage 1 VLM encode → Stage 2 VAE encode → Stage 3 DiT denoise → Stage 4 VAE decode, each stage loaded once per batch: **2.04×–2.74×** throughput, **4/4** bit-exact parity vs single-item path incl. `CFG=2.0`, **7.57 GiB** peak VRAM on RTX 5060 Ti 16GB, **0 B** leak), zero-Python Rust CLI commands `ferrite optical-sculpt` (~**147 ms** live) / `qwen21-run` (`27/27` tests PASS, `0 B` leak) / `qwen21-batch` JSON manifest runner (`32/32` tests PASS, live 2-item batch `0 B` leak), and Rust FFI `FditQwen21BatchItem` + `run_qwen21_batch_rgb_f32` — total C ABI surface now **`385` exports across `55` headers from `63` sources** with **385/385** live `dlsym` parity (Wave FD-W25 adds the V8 skin-blotch / ROI chain-lock / lens-match exports on top of this wave's surface).

> **Shipped in Waves FD-Q21-W1–W5d / FD-W19–W24a (verified 2026-12-09):** Complete zero-Python `Qwen-Image-2.1` E2E stack — tokenizer (`52/52` bit-exact HF/ComfyUI parity, `15/15` vision-grid match), Qwen3-VL-8B streaming TE (`1.36 s` text @ `152–156 MiB`, `16×–35×` faster than ComfyUI), WanVAE / Texture-Fix VAE (rFID `2.06`), 7B INT8-ConvRot DiT (Prefix KV Cache bit-exact `HIT==MISS 0.000e+00`, `72.6 ms/step` cached), IMMA FunControlNet (`cos=0.999631`, `254 MiB` streaming), and pipeline (`512×512` 8-step Turbo E2E `9.05 s @ 7.23 GiB`, `4.55 s` warm `256×256`, FCN E2E `7.57 GiB`, `0 B` leak) — plus Pure-CUDA Optical Sculpt (**`8.11 ms @ 26MP`**, `220×` faster than PyTorch) and the Wave-19..23 Pro Color/Retouch suite (D&B v2 `3.33 ms`, local tonemap `8.57 ms`, skin retouch `8.69 ms`, dehaze/clarity `12.65 ms`, guided-diff mask `14.89 ms` @ 26MP): **`377` C ABI exports across `52` headers from `60` sources, `STACK:0`/`LOCAL:0`, `0 B` leaks**.

> **Shipped in Waves FD-W10c2 / FD-W12a–b (master `bb0fe6e`):** MoGe-2 Metric Depth + Physical Optical Bokeh across ALL 5 surfaces (`de69ddb`; `225/225` Studio Rust tests PASS, `0` clippy warnings), zero-trig half-plane polygonal bokeh kernel with tiered compile-time unroll (`e0a8b9f`; up to `2.51×`, `-60.1%`), SageAttention-2++ FP8-PV QMMA attention (`bb0fe6e`; up to `1.355×`, SOL-sparse peak `163.5 TFLOP/s`, `cos = 0.9993–1.000000`, `LOCAL:0` across all `164` kernel variants), plus ferrite-server `--tokenizer` fail-fast validation (`ca685ec`; `24/24` PASS).

> **Shipped in Waves FD-W7d / FD-W10a–c / FD-QFP:** Z-Image-Turbo live verification (resident INT8 ConvRot + NVFP4 Schema A/B TC GEMM), MoGe-2-ViT-S metric depth + physical linear-light optical bokeh (`fdit_depth.h`, `fdit_depth_moge2.cu`, `fdit_depth_bokeh.cu`; `253/253` FFI parity), and opt-in Fixed-Point Smoothing (`src/quantize_mixed_nvfp4.py --smooth-mode g16_fp`, arXiv:2612.05140).

> **Shipped in Waves FD-W6b–W9 (2026-12-08):** Z-Image-Turbo 6B S3-DiT native engine, BlazeFaceFullRange Face-ROI (IoU `0.9981`), AlphaAnything + Germer 2020 MLFE + He 2013 Guided Filter RGBA matting, Sovereign Guidance (CFG-Zero\*, APG, FreSca), Step-Caching (TaylorSeer, MagCache, FBC), High-Order Samplers & Schedules (Heun\+\+, `res_3s`, GITS), `.fditkv` multi-ref KV persistence, and full ferrite-server (`/v1/*` + `/v1/mcp` + path-traversal guards) + ferrite-mcp + ferrite-cli + ComfyUI nodes + Studio Web/Tauri UI.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [Build &amp; Usage](docs/BUILD_AND_USAGE.md) | Linux/Windows builds, offline quantizers, full CLI &amp; env-var reference, ComfyUI nodes |
| [Architecture](docs/ARCHITECTURE.md) | Two-stage zero-swap memory lifecycle, PCIe block streaming, I2I math, Hann-tiled VAE |
| [CUDA Kernels](docs/CUDA_KERNELS.md) | Register/stack spill audits, FWHT-256, NVFP4, SageAttn-2, and Winograd VAE internals |
| [Stress &amp; Benchmark Report](docs/STRESS_AND_BENCHMARK_REPORT.md) | Full Linux (`RTX 5060 Ti`), Windows 11 (`RTX 3060`), and `A100` T2I, I2I, `4K`, soak, parity &amp; zero-leak reports |
| [Windows Optimization Plan](docs/WINDOWS_OPTIMIZATION_PLAN.md) | Deep Windows WDDM Phase 1–2 silicon design (`W-1..W-7`), verified anti-patterns &amp; interleaved A/B results |
| [Optimization Log](docs/BENCHMARK_RESULTS_2026-12-06.md) | Historical interleaved A/B log across Phases A → K-22 |
| [Changelog](docs/CHANGELOG.md) · [Contributing](docs/CONTRIBUTING.md) | Release milestones, static build gates, determinism &amp; PR checklist |

---

## Contributing

Contributions are welcome — see **[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)** for build requirements, static gates (`0` warnings, `385` C ABI exports across `55` headers from `63` sources, `STACK:0`/`LOCAL:0`, Rust workspace clippy/fmt/test), determinism rules, and `compute-sanitizer` checks.

## License

Ferrite-DiT is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

Model weights (`FLUX.1`, `FLUX.2`, `FLUX.3`, `Qwen3`, `flux2-vae`) are **not** bundled and remain subject to their respective upstream model licenses (e.g., Apache-2.0 for `FLUX.1 [schnell]` and `FLUX.2 [klein] 4B`, and the FLUX Non-Commercial License for `FLUX.2 [klein] 9B` and `[dev]`).
