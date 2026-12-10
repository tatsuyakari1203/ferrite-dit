# Ferrite-DiT Stress Test & Multi-Resolution Benchmark Report

Reproducible end-to-end telemetry verified on real silicon with **zero Python, zero PyTorch, and zero cuDNN** in the DiT and VAE runtime (`libferrite_dit.so` / `ferrite_dit_cli`).

## Test Platforms

| Platform | Role | GPU | Arch | VRAM | Memory BW | Toolchain | Commit |
|---|---|---|---|---:|---:|---|---|
| **Consumer Workstation (Linux)** | Full T2I + I2I + 4K Hann + Streaming Matrix | NVIDIA GeForce RTX 5060 Ti | `sm_120` | 16 GB GDDR7 | 448 GB/s | CUDA `13.2`, GCC `13.3` | `c0edc7a` (`K-22`+) |
| **Consumer Workstation (Windows 11 WDDM)** | Native Win32 I/O + W-1..W-6 + T2I/I2I/4K + 20× Soak + PyTorch Oracle Parity | NVIDIA GeForce RTX 3060 | `sm_86` | 12 GB GDDR6 | 360 GB/s | CUDA `12.8`, MSVC `19.38` | `feat/windows-native-perf` |
| **Datacenter Reference (Bonus)** | Certified `sm_80` BF16 VAE, SageAttn-2, FWHT-256, `memcheck` | NVIDIA A100-SXM4-40GB (`1410 MHz` locked) | `sm_80` | 40 GB HBM2 | 1,555 GB/s | CUDA `13.0.88`, GCC `13.3.0` | `4ebc911` (`K-21`) |

> **Static Build Gate (historical, `5d22da7`, quad-arch `sm_80;86;89;120`):** `0` compiler warnings · exact **`229 / 229`** dynamic `T` `FDIT_API` exports across `11` public headers (`0` leaked internal symbols) · **`1716 / 1716` `LOCAL:0` (100%)** kernel instances.
>
> **Current HEAD build gate (HEAD `6eef915`, extended to master `da5a2ac` by FD-W25q/FD-W26a):** exact **`385 / 385`** `FDIT_API` exports across **`55` public headers** compiled from **`63` pure-CUDA/C++ sources** (`0` leaked symbols) · Rust FFI parity **`385/385`** (`w2_full_ffi_parity.rs`, `0` missing, live `dlsym`) · Windows `scripts/build_windows.ps1` `ExpectedExports=385` · **`STACK:0 / LOCAL:0`** on real RTX 5060 Ti 16GB (`sm_120`) + `sm_80`.

---

## Summary Verdict

- **Multi-Resolution T2I Matrix:** **`20 / 20` PASS** (`512×512` → `2048×2048`, square + portrait + landscape + widescreen + FHD; `100%` bitwise deterministic `run1 == run2`, `0` NaN/Inf).
- **4K (`4096×4096`, `16.78 MP`) Hann-Tiled VAE Matrix:** **`3 / 3` PASS** (`5×5` & `7×7` grids, `641.6–1,051.6 MiB` VRAM, `100%` deterministic).
- **Multi-Resolution I2I Matrix (`denoise = 0.35 / 0.55 / 0.75`):** **`16 / 16` PASS** (real `flux2-vae` encode → `--init-latent --denoise` → zero-cuDNN VAE decode; `100%` deterministic, monotonic cosine decay vs source latent, `0` NaN/Inf).
- **Low-VRAM Block Streaming (`fdit_pinned_ring`):** **`2 / 2` PASS** (`1,289.6 MiB` peak for `FLUX.3 NVFP4` `stream=2`, `4,195.6 MiB` for `FLUX.2 9B NVFP4` `stream=1`).
- **In-Process 3-Cycle VRAM Leak Check:** **`0 B` leaked** on cycles 2 & 3 for both `FditFlux3Engine` and `FditFlux2Vae`; idle VRAM returns to `2 / 16,311 MiB` on process exit.
- **Datacenter `compute-sanitizer --tool memcheck --leak-check full` (`sm_80`, `4ebc911`):** **`6 / 6` PASS** (`0 errors, 0 bytes leaked in 0 allocations`).

> **Resolution Alignment Note:** The FLUX.2 / FLUX.3 VAE uses `2×2`-patchified `8×` latent compression (`16×` total spatial downsampling). Every pixel dimension must be divisible by `16`. For 1080p aspect ratios (`1920×1080`, where `1080 / 16 = 67.5`), the nearest aligned resolution is **`1920×1088`** (`120×68` latent tokens).

---

## Wave FD-W12 Kernel ABBA Verification — `RTX 5060 Ti 16GB` (master `bb0fe6e`)

Interleaved A/B (ABBA) verification of the Wave FD-W12 kernel commits just landed on master; all runs deterministic with zero leaks.

### Zero-Trig Half-Plane Polygonal Bokeh (`e0a8b9f`, #344-r2, `cuda/src/fdit_depth_bokeh.cu`)

Tiered compile-time unroll (`4/8/16/32`) + `sqrtf(t2)` removal:

| Config | Baseline (`ms`) | Zero-Trig (`ms`) | Speedup | Delta |
|---|---:|---:|---:|---:|
| `r=18 blades=6` | `17.488` | **`6.977`** | **`2.51×`** | `-60.1%` |
| `r=64 blades=6` | `217.124` | **`87.110`** | **`2.49×`** | `-59.9%` |

`STACK:0`/`LOCAL:0` across `sm_80;86;89;120`, `max_abs <= 2.98e-7`, **`96/96 PASS`**, **`0 B`** VRAM leak.

### SageAttention-2++ FP8-PV QMMA (`bb0fe6e`, #352-r2, `cuda/src/fdit_sage_attn.cu`, `D=128`)

`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` with `S_P=64`, `S_V=4`, m-shift for `l>64`, and `8×` packed `cvt_f32x4_e4m3x4`:

| Config | Baseline (`ms`) | FP8-PV (`ms`) | Throughput | Speedup |
|---|---:|---:|---:|---:|
| `N=1024 H=24 sol=0` | `0.255` | **`0.188`** | `68.4 TFLOP/s` | **`1.355×`** |
| `N=2048 H=24 sol=0` | `0.720` | **`0.598`** | `86.1 TFLOP/s` | **`1.203×`** |
| `N=4096 H=24 sol=0` | `2.378` | **`1.875`** | `109.9 TFLOP/s` | **`1.268×`** |
| `N=8192 H=24 sol=0` | `8.543` | **`6.549`** | `125.9 TFLOP/s` | **`1.304×`** |
| `N=4096 H=30 sol=0` | `2.932` | **`2.310`** | `111.6 TFLOP/s` | **`1.269×`** |
| `N=4096 H=24 sol=1` (SOL sparse) | `1.448` | **`1.261`** | `163.5 TFLOP/s` | **`1.148×`** |

Accuracy `cos = 0.9993–1.000000`, **`0 B`** leak, `LOCAL:0` across all **`164`** kernel variants on `sm_80;86;89;120`; `STACK:0` on all dense `sm_120`/`sm_80`/`sm_86` variants.

> **Server hygiene (`ca685ec`, #353):** ferrite-server `--tokenizer` fail-fast validation — **`24/24 PASS`**. Wave FD-W10c2 (`de69ddb`, #347-r2) additionally exposes MoGe-2 Metric Depth + Physical Optical Bokeh across ALL 5 surfaces (`253/253` C ABI parity, Studio Rust tests **`225/225 PASS`**, **`0` clippy warnings**).

---

## Waves FD-Q21-W1–W5d / FD-W19–W24a Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) + `sm_80` (verified 2026-12-09)

Complete zero-Python `Qwen-Image-2.1` E2E stack and Pro Color/Retouch suite — **zero Python / zero PyTorch / zero ComfyUI**, `STACK:0`/`LOCAL:0`, all runs with **0 B** VRAM leak:

| Wave | Module (exports) | Verified Result |
|---|---|---|
| FD-Q21-W5d | Tokenizer (`fdit_qwen21_tokenizer.cpp`, 5) | **41.4 ms** load, **0.22 ms** / 320-tok encode, **52/52** bit-exact HF/ComfyUI parity (EN/ZH/VI/emojis/0..4 refs), **15/15** vision-grid match |
| FD-Q21-W4 | Qwen3-VL-8B TE (`fdit_qwen3vl_te.cu`, 5) | **1.36 s** text / **1.75 s** vis+txt @ **152–156 MiB** VRAM (**16×–35×** faster than ComfyUI **22.2–48.4 s**), cos=**0.999623** text / **0.999519** vis+txt, **0 B** leak |
| FD-Q21-W1 | WanVAE / Texture-Fix VAE (`fdit_qwen21_vae.cu`, 5) | rFID **2.06**; encode **30.2 ms** cos=**0.999986**, decode **105.4 ms** cos=**0.999869**, **1520 MiB** VRAM, **0 B** leak |
| FD-Q21-W2/W5c | DiT (`fdit_qwen21_dit.cu`, 6) | Base cos=**0.998422**, Turbo cos=**0.998737**, Prefix KV Cache bit-exact (**HIT==MISS 0.000e+00**), **72.6 ms/step** cached, **7346 MiB** VRAM |
| FD-Q21-W3/W3b | FunControlNet (`fdit_qwen21_fun_ctrl.cu`, 6) | IMMA Tensor-Core **651×**; **12.28 ms** all 16 blocks vs ComfyUI PyTorch **17.31 ms** (**1.41×** faster), cos=**0.999631**, **254 MiB** streaming VRAM |
| FD-Q21-W5b/W5c | Pipeline (`fdit_qwen21_pipeline.cu`, 3) | **512×512** 8-step Turbo E2E **9.05 s @ 7.23 GiB**; **256×256** 4-step warm **4.55 s**; live FCN E2E **7.57 GiB** peak; **0 B** leak |
| FD-W24a | Optical Sculpt (`fdit_optical_sculpt.cu`, 2) | **8.11 ms @ 26MP** (**220×** faster than PyTorch **1.8 s**), **2.10×** fabric-fold relief, **0.0076–0.0090 EV** halo, **0.0008°** BG hue drift, **0%** clip, CUDA Graph replay PASS |
| FD-W21d-v2 | Dodge & Burn v2 (`fdit_dodge_burn_v2.cu`, 2) | **3.33 ms @ 26MP** zero-halo OKLab D&B with fixed-L gamut bisection |
| Wave-19..23 | Pro Color/Retouch suite (18 modules) | dehaze_clarity **12.65 ms**, guided_diff_mask **14.89 ms**, local_tonemap **8.57 ms**, skin_retouch **8.69 ms** @ 26MP; plus auto_balance · color_match · color_wheels · dodge_burn · freq_sep · highlight_recovery · hsl_selective · layer_stack · lens_optics · normal_masks · output_sharpen · skin_harmonize · tone_curve · white_balance |

Final state: **377** `FDIT_API` C ABI exports across **52** public headers compiled from **60** pure-CUDA/C++ sources, Rust FFI parity **377/377**, Windows `ExpectedExports=377`, **0** leaked symbols, `STACK:0`/`LOCAL:0` on `sm_120` + `sm_80`.

---

## Waves FD-W24b–FD-W24d / FD-Q21-W7–W7b Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (master `acf6df9`)

Safe Rust API, zero-reload batch choreography & zero-Python Rust CLI on top of the verified Qwen-Image-2.1 stack — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W24b (`d08ba80`) | Safe RAII Rust API (`qwen21_sculpt.rs`) | Qwen3-VL tokenizer + Qwen-Image-2.1 E2E + V7 optical sculpt wrappers; **45/45** unit + **12/12** FFI tests PASS |
| FD-Q21-W7 (`093eb40`) | Zero-reload batch (`fdit_qwen21_pipeline_run_batch_f32`) | 4-stage batch (VLM encode → VAE encode → DiT denoise → VAE decode) loads each stage once per batch: **2.04×–2.74×** throughput speedup, **4/4** bit-exact parity vs single-item path (incl. `CFG=2.0`), **7.57 GiB** peak VRAM, **0 B** leak |
| FD-W24c (`26e9395`) | Rust CLI (`ferrite optical-sculpt` / `qwen21-run`) | ~**147 ms** live optical sculpt, **27/27** tests PASS, **0 B** leak |
| FD-Q21-W7b (`3e457ab`) | Rust FFI (`FditQwen21BatchItem` / `run_qwen21_batch_rgb_f32`) | Full live `dlsym` parity at landing (surface since grown to `385` in Wave FD-W25) |
| FD-W24d (`acf6df9`) | Rust CLI manifest runner (`ferrite qwen21-batch`) | **32/32** tests PASS, live 2-item RTX 5060 Ti batch **0 B** leak |

Final state at landing: full `FDIT_API` C ABI parity across **52** public headers compiled from **60** pure-CUDA/C++ sources, matched Rust FFI parity, matched Windows `ExpectedExports`, **0** leaked symbols — superseded by Wave FD-W25 (**385** exports, **385/385** parity, `ExpectedExports=385`).

---

## Wave FD-W25 Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `6eef915`, extended to master `b808acb` by FD-W25k/i/m/n and to master `2cc6b36` by FD-W25l-v2/p)

Pure-CUDA optical finishing & ROI suite on top of the verified stack — all runs with **0 B** VRAM leak:

| Module | Exports | Verified Result |
|---|---|---|
| V8 Optical Skin Blotch (`fdit_skin_blotch_v8`) | 2 (`fdit_skin_blotch_v8_default_config`, `fdit_skin_blotch_v8_apply_rgb_f32`) | Pure-CUDA V8 3-band OKLab evening with He & Sun `s=4` Fast Guided Filter & exact `0-ULP` chain shield: **15.32 ms @ 26MP**, **104/104** PASS, **9/9** kernels `STACK:0/LOCAL:0`, **0 B** leak |
| ROI Chain Lock (`fdit_roi_chain_lock`) | 3 (`fdit_roi_chain_lock_restore_u8`, `fdit_roi_chain_lock_restore_f32`, `fdit_roi_protect_mask_f32`) | Pure-CUDA `0-ULP` post-composite chain & 16-shape (rect + rotated ellipse) ROI restorer + feathered protect mask: **0.85–2.37 ms @ 26MP**, **76/76** PASS, **3/3** `STACK:0/LOCAL:0`, CUDA Graph PASS |
| Optical Lens Match (`fdit_lens_match`) | 2 (`fdit_lens_match_default_config`, `fdit_lens_match_apply_rgb_f32`) | Pure-CUDA 4-stage `13→27mm` lens match: **12.975 ms @ 26MP**, **123/123** PASS, **6/6** `STACK:0/LOCAL:0`, `1.6e-6` CPU golden parity; FD-W25m (`8c1104c`) splits the `fd_lm_atan2` domain fold at `tan(pi/8)` eliminating axis hue drift (`max|out-in| = 2.086e-6` zero-op, `1.967e-6` vs true `std::atan2`) |
| MoGe-2 `k_conv3x3` SMEM halo tiling | — | **4.21×** @ `148×148 Ci=128 Co=128` & **4.12×** @ `296×296 Ci=64 Co=64` on RTX 5060 Ti, **300/300** PASS, `STACK:0/LOCAL:0`, MSVC-portable |
| MoGe-2 `k_convt2x2` fused 4-parity SMEM register tiling (FD-W25k, `980b245`) | — | Live RTX 5060 Ti ABBA: **2.86×** @ `74×74 Ci=256 Co=128` (`1.034 → 0.362 ms`) & **2.92×** @ `148×148 Ci=128 Co=64` (`1.039 → 0.356 ms`), `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS |
| Zero-Python Rust RAII API (`ferrite_studio_core::v8_skin_roi`) | — | Safe RAII wrappers over the W25 surface: **14/14** live GPU PASS |
| Safe RAII lens-match Rust API (`ferrite_studio_core::lens_match`, FD-W25i, `3ce1b60`) | — | `LensMatchPreset` / `lens_match_config_for_preset` / `apply_lens_match_rgb_f32`: **13/13** live GPU + unit tests PASS |
| Rust CLI subcommands (`ferrite skin-blotch-v8` / `roi-chain-lock`) | — | **29/29** tests PASS |
| Rust CLI subcommand `ferrite lens-match` (FD-W25n, `b808acb`) | — | Flags `-i/--input`, `-o/--out`, `--preset off\|wide-13to27\|pro\|subtle\|natural`, `--opacity`, `--linear`, `--dry-run`, `--lib-path`: **12/12** offline tests PASS |
| ferrite-server V8 HTTP + MCP endpoints (FD-W25l-v2, `dcd6e6e`) | — | 3 HTTP POST routes (`/v1/v8/skin-blotch`, `/v1/v8/lens-match`, `/v1/v8/roi-chain-lock`) + 3 MCP tools (`ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`) — MCP tool catalog **17 tools** (up from 14); server suite **32/32** tests PASS, `cargo clippy -- -D warnings` 0 warnings |
| ferrite-cli remote `--server` V8 mode (FD-W25p, `2cc6b36`) | — | Remote HTTP execution for `ferrite skin-blotch-v8` / `lens-match` / `roi-chain-lock` with upfront client-side validation before any upload traffic; combined CLI suite **67/67** tests PASS (`11` unit + `21` `cli_e2e` + `18` `w25h_cli_v8` + `12` `w25n_cli_lens_match` + `5` `w25p_cli_v8_remote`), `cargo clippy -p ferrite-cli --all-targets -- -D warnings` 0 warnings |

Final state: **385** `FDIT_API` C ABI exports across **55** public headers compiled from **63** pure-CUDA/C++ sources, Rust FFI parity **385/385**, Windows `ExpectedExports=385`, **0** leaked symbols.

---

## Waves FD-W25q / FD-W26a Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (master `da5a2ac`)

Pure-PTX TF32 Tensor-Core MoGe-2 GEMM & silicon speed-of-light optical depth bokeh — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W25q (`a3a2589`) | MoGe-2 `k_gemm` pure-PTX TF32 tensor core (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_gemm.cpp`) | Replaces the `64x64x8` FP32 scalar-tiled `k_gemm` (195 calls/inference) with pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`BM=BN=64, BK=16`, `128` threads / `4` warps `2x2`, pre-converted `uint32_t` TF32 SMEM, hoisted warp fragments, FP32 accumulation). Interleaved ABBA vs VERBATIM pre-FD-W25q baseline: **1.99×** @ `1370x1536x384` (`mode=1` GELU, `0.205 → 0.103 ms`) & **1.96×** @ `1370x384x1536` (`mode=2` LayerScale+Res, `0.221 → 0.113 ms`). `70` regs, `10,240 B` SMEM, `STACK:0/LOCAL:0`. **479/479** checks PASS (incl. `12/12` exact-integer `0.0` checks, poisoned CUDA Graph bit-exact replay); live end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 5.605e-07`, **96/96** PASS |
| FD-W26a (`da5a2ac`) | Optical depth bokeh silicon speed-of-light (`cuda/src/fdit_depth_bokeh.cu`, `cuda/tests/test_depth_bokeh_sol.cpp`) | Zero ABI / zero workspace-size change (`fdit_depth_bokeh_ws_bytes(w, h) = w * h * 4 * sizeof(float)`): linear `{r, g, b, coc}` packed into `float4` workspace (`LDG.128` single-load taps), `dim3(32, 4)` warp-row gather tiling, exact circular chord `xspan` loop, pre-load polygonal iris rejection, `proj_max_n<3, true>` for 6-blade apertures, warp-uniform in-focus fast path (`__all_sync`), exact 4-way quadrant symmetry `(+-dx, +-dy)` for circular/even-blade apertures. Interleaved ABBA vs VERBATIM pre-FD-W26a baseline: **1.86×** (`1.858×`) @ `1920x1080 r=18 blades=6` (`9.229 → 4.967 ms`) & **2.35×** (`2.349×`) @ `1024x1024 r=24 blades=0` (`6.473 → 2.756 ms`). `48` regs (down from `60`), `STACK:0/LOCAL:0`. **95/95** SoL checks (`<= 1.13e-6` parity, poisoned CUDA Graph bit-exact replay) + **96/96** full depth/bokeh integration suite PASS |

Final state: C ABI surface unchanged by both waves — **385** `FDIT_API` exports across **55** public headers compiled from **63** pure-CUDA/C++ sources, Rust FFI parity **385/385**, **0** leaked symbols (file-scope `static __global__` + `FDIT_W25B_HIDDEN` / `FDIT_W26A_HIDDEN`).

---

## Waves FD-W26c / FD-W26d Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `345f148`)

Pure-PTX TF32 Tensor-Core fused MoGe-2 encoder-projection dual-GEMM & fused Multi-Head FlashAttention-2 — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26c (`178a03a`) | MoGe-2 `k_enc_proj` pure-PTX TF32 tensor-core fused dual-GEMM (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_encproj.cpp`) | One pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` fused dual-GEMM replacing the pre-FD-W26c `16x16` baseline path. Interleaved ABBA vs VERBATIM pre-FD-W26c baseline: **5.87×** @ `P=576` (`0.246 → 0.042 ms`) & **10.58×** @ `P=1369` (`0.589 → 0.056 ms`). `63` regs, `10,240 B` SMEM, `STACK:0/LOCAL:0`. **57/57** checks PASS (exact-integer `0.0`, CLS-row NaN isolation, poisoned CUDA Graph bit-exact replay) |
| FD-W26d (`345f148`) | MoGe-2 `k_moge2_flash_attn` pure-PTX TF32 tensor-core fused Multi-Head FlashAttention-2 (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_flash_attn.cpp`) | Replaces the per-ViT-block 19-kernel attention sequence (`k_split_qkv` + `6` heads × [`Q@K^T` GEMM + `k_softmax` + `P@V` GEMM]) with ONE single `cudaLaunchKernel` and ZERO `T x T` DRAM score-matrix traffic (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P` into MMA A fragments, `Ks_u32[32][68]` + transposed `Vs_T_u32[64][36]` = `17,920 B` SMEM with 0-way bank conflicts, `sm<80` scalar fallback). Interleaved ABBA vs VERBATIM 19-kernel TF32 ref: **5.23×** @ `T=577` (`0.276 → 0.053 ms`) & **3.67×** @ `T=1370` (`0.704 → 0.192 ms`). `125` regs, `STACK:0/LOCAL:0`. **122/122** checks PASS (parity sweeps incl. extreme `[-20,+20]` logits, lossless pow2 `<= 1e-6`, multi-head & single-head NaN isolation, poisoned CUDA Graph bit-exact replay); live end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 8.637e-07`, **96/96** PASS |

Final state: C ABI surface unchanged by both waves — **385** exact dynamic `FDIT_API` exports in `libferrite_dit.so` across **55** public headers compiled from **63** pure-CUDA/C++ sources at HEAD `345f148`, Rust FFI parity **385/385**, **0** leaked symbols (file-scope `static __global__`).

---

## Waves FD-W26f / FD-W26g Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `946f0a3`)

Pure-PTX TF32 Tensor-Core halo-tiled MoGe-2 conv3x3 implicit-GEMM & fused 4-parity convt2x2 GEMM — completing 100% Pure-PTX TF32 Tensor-Core acceleration across EVERY compute kernel in MoGe-2; all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26f (`226aff8`) | MoGe-2 `k_conv3x3` pure-PTX TF32 tensor-core halo-tiled implicit-GEMM (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_conv3x3_tf32.cpp`) | Upgrades the pre-FD-W26f FD-W25b halo-tiled baseline to pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`dim3(128)` = `4` warps, M=64 8x8 spatial tile x N=32 Co x BK=16 Ci, `sIn[10][10][20]` + `sW[32][9][20]` = `31,040 B` SMEM with 0-way bank conflicts, `float4` fast path, `sm<80` scalar fallback). Interleaved ABBA vs VERBATIM pre-FD-W26f FD-W25b halo-tiled baseline: **2.07×** @ `148x148 Ci=128 Co=128` (`1.086 → 0.526 ms`, ~`8.7×` over the original naive kernel) & **1.93×** @ `296x296 Ci=64 Co=64` (`1.109 → 0.573 ms`, ~`8.0×` over the original naive kernel). `64` regs, `STACK:0/LOCAL:0`. **215/215** checks PASS (160/160 exact-integer `0.0` across all 8 relu/add_res/pre_relu combos, NaN 3x3 neighborhood isolation, poisoned CUDA Graph bit-exact replay); live end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 8.523e-07`, **96/96** PASS |
| FD-W26g (`946f0a3`) | MoGe-2 `k_convt2x2` pure-PTX TF32 tensor-core fused 4-parity GEMM (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_convt2x2_tf32.cpp`) | Upgrades the pre-FD-W26g FD-W25k 4-parity scalar baseline to pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`dim3(128)` = `4` warps with 1 warp per parity s=0..3, TM=32 x TN=32 x TK=16, shared `sA[32][20]` + `sW[4][32][20]` = `12,800 B` SMEM with 0-way bank conflicts, hoisted `af[2][4]`/`bf[4][2]`, `sm<80` scalar fallback). Interleaved ABBA vs VERBATIM pre-FD-W26g FD-W25k 4-parity scalar baseline: **3.47×** @ `74x74 Ci=256 Co=128` (`0.357 → 0.103 ms`, ~`10.1×` over the original grid.z=4 kernel) & **3.28×** @ `148x148 Ci=128 Co=64` (`0.354 → 0.108 ms`, ~`9.4×` over the original grid.z=4 kernel). `80` regs, `STACK:0/LOCAL:0`. **70/70** checks PASS (w25k bridge bit-exact, 24/24 exact-integer `0.0`, exact 2x2 NaN block isolation, poisoned CUDA Graph bit-exact replay); live 100%-TF32 end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 8.635e-07`, **96/96** PASS |

Final state: C ABI surface unchanged by both waves — **385** exact dynamic `FDIT_API` exports in `libferrite_dit.so` across **55** public headers compiled from **63** pure-CUDA/C++ sources at HEAD `946f0a3`, Rust FFI parity **385/385**, **0** leaked symbols (file-scope `static __global__`).

---

## Waves FD-W26i / FD-W26k Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `e60c1b7`)

BEN3 Pure-PTX TF32 Tensor-Core FlashAttention-2 & cuBLASLt TF32 tensor-core GEMMs — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26i (`ad028e5`) | BEN3 `k_attn` pure-PTX TF32 tensor-core FlashAttention-2 (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_flash_attn.cpp`) | Replaces the scalar per-thread FMA `k_attn` with pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P`, `17,920 B` SMEM down from `39,296 B`, 0-way bank conflicts, `sm<80` fallback). ABBA vs verbatim pre-FD-W26i scalar SMEM `k_attn_ref`: **4.24×** @ `T=1029` (12 heads × 64d, `0.943 → 0.222 ms`) & **4.66×** @ `T=4101` (full `1024x1024` DINOv3 ViT-B/16, `13.618 → 2.925 ms`). `127` regs, `STACK:0/LOCAL:0`, `0` leaked global symbols. Standalone suite **31/31** checks PASS (bit-exact integer parity, boundary `T=1..65`, NaN isolation, poisoned CUDA Graph bit-exact replay); live E2E `test_ben3` (`ben3_base.safetensors`, `1024x1024`) vs PyTorch GT: `516.9 → 405.0 ms` (**1.28×**, `-111.9 ms`), `alpha cosine = 1.000000`, `mae = 0.000005`, **32/32** PASS |
| FD-W26k (`e60c1b7`) | BEN3 TF32 tensor-core cuBLASLt GEMMs (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_tf32_gemm.cpp`) | Upgrades BOTH `gemm_bias()` (all 12 DINOv3 ViT-B/16 encoder blocks) and `gemm_nobias()` (DPT conv-as-GEMMs) to `CUBLAS_COMPUTE_32F_FAST_TF32` on SM>=80 with automatic per-plan fallback to `CUBLAS_COMPUTE_32F` on pre-Ampere GPUs or unsupported shapes plus runtime exact-FP32 opt-out `FDIT_BEN3_FP32_EXACT=1`. Interleaved ABBA (8 timed runs/mode on non-blocking stream): warm E2E `1024x1024` (`FDIT_BEN3_FP32_EXACT=1` vs default TF32) **358.21 → 278.42 ms** (**1.287×** on top of FD-W26i; ~**1.86×** vs pre-FD-W26i `516.9 ms`); cold first-infer E2E `test_ben3` **516.9 → 405.0 ms (FD-W26i) → 324.2 ms (FD-W26k)**. **53/53** checks PASS; accuracy vs PyTorch GT: `alpha cosine = 1.000000`, `mae = 0.000012` (vs `3e-3` bar; `tf32_vs_fp32 cosine = 1.000000, mae = 0.000012`), dual `0x5A`/`0xA5` cutout poison audit `0/0`, `cutout alpha cosine = 0.998021`. `STACK:0/LOCAL:0`; cold first-infer E2E **32/32** PASS |

Final state: Public C ABI unchanged by both waves — **385** exact dynamic `FDIT_API` exports in `libferrite_dit.so` across **55** public headers compiled from **63** pure-CUDA/C++ sources at HEAD `e60c1b7`, Rust FFI parity **385/385**, **0** leaked symbols (`0` leaked global symbols from the new FD-W26i kernel).

---

## Wave FD-W26n Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `1a504eb`)

BEN3 decoder DPT & mask-head memory-bottleneck elimination — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26n (`1a504eb`) | BEN3 decoder DPT & mask-head memory-bottleneck elimination (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_decoder_opt.cpp`) | Eliminates the BEN3 DPT & mask-head memory bottlenecks while keeping 100% cuBLASLt TF32 Tensor Cores and exact zero-padding: coalesced `t`-innermost `k_col_build_coal` (`32` regs, `0 B` stack/spills) writing col-major `[T, R]` `ld=T` paired with `TRANSA=N` cuBLASLt TF32 GEMMs (`cplans` keyed by `{Trows, R, Co, ldC, transA}`); zero-`im2col` direct `Conv1x1` fast path (`TRANSA=N` directly on NCHW `src`, zero `S_GCOL` scratch) covering all 4 FFB `out_conv` layers (`64^2..512^2`) and `mask_heads.2` (`1024^2`); exact load-time `#4p` weight repacking + single-`3x3` coalesced gather + cuBLASLt GEMM + fused `k_pixel_shuffle_2x2_bias_relu` (`28` regs, `0 B` stack/spills) replacing the `8.59 GB` 75%-zero `ConvT4x4 s2 p1` im2col in `seg_head.mask_head.upsample_2x.0` (`7.1×` less COL DRAM traffic); fused trailing `mask_head` ReLUs (`upsample_2x.2` and `mask_heads.0` via `relu_out=1`) + runtime A/B opt-out `FDIT_BEN3_DECODER_LEGACY=1`. Interleaved ABBA (`test_ben3_decoder_opt`, 8 timed runs/mode on non-blocking stream): warm E2E `1024x1024` **277.01 → 202.05 ms** (**1.371×** on top of FD-W26k; **2.56×** total speedup vs pre-FD-W26i `516.9 ms`). Cold first-infer E2E `test_ben3`: **516.9 → 405.0 ms (FD-W26i) → 324.2 ms (FD-W26k) → 244.5 ms (FD-W26n)**. **33/33** + **32/32** checks PASS; accuracy: `fast_vs_legacy cosine = 1.00000000`, `mae = 0.00000049`; vs PyTorch GT: `alpha cosine = 1.000000`, `mae = 0.000012`; dual `0x5A`/`0xA5` cutout poison passes bit-identical (`0` poison), `cutout alpha cosine = 0.998021`. All kernels `STACK:0/LOCAL:0`; **0 B** VRAM leak. |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols.

---

## Wave FD-W26p Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `935938e`)

BEN3 BF16 Tensor-Core GEMM ladder — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26p (`935938e`) | BEN3 BF16 Tensor-Core GEMM ladder (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_bf16_gemm.cpp`) | Adds a BF16 Tensor-Core GEMM ladder (`CUDA_R_16BF x CUDA_R_16BF -> CUDA_R_32F`, `CUBLAS_COMPUTE_32F` FP32 accumulate + FP32 `CUBLASLT_EPILOGUE_BIAS` via `CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = CUDA_R_32F`) across the ViT encoder, projections, DPT convolutions, direct `Conv1x1`, and the `3x3` pixel-shuffle `ConvT4x4`, backed by a 16B-aligned `arena_bf16` mirror (`k_f32_to_bf16`, `12` regs, `0 B` stack/spills) and BF16-coalesced `k_col_build_coal_bf16` (`32` regs, `0 B` stack/spills, `2×` smaller COL DRAM + `2×` `Tcap`); exposes runtime precision switch `FDIT_BEN3_PRECISION=bf16\|tf32\|fp32` (default `bf16` on SM>=80) while preserving `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_DECODER_LEGACY=1`, per-plan TF32/FP32 fallback, and `0 B` OOM cleanup. Live RTX 5060 Ti (`sm_120`, CUDA `13.2`) interleaved ABBA warm E2E `1024x1024` **201.70 → 157.14 ms** (**1.284×** on top of FD-W26n; **3.29×** total vs pre-FD-W26i `516.9 ms`), cold first-infer E2E **516.9 → 405.0 → 324.2 → 244.5 → 219.6 ms**, all 4 BEN3 suites **185/185** PASS (`0` fail): `test_ben3_bf16_gemm` **67/67**, `test_ben3` **32/32**, `test_ben3_tf32_gemm` **53/53** at **1.645×** vs FP32 exact, `test_ben3_decoder_opt` **33/33** at **1.679×** vs legacy decoder; accuracy vs PyTorch GT `alpha cosine = 0.999998` / `mae = 0.000057`, `bf16_vs_tf32 cosine = 0.999998` / `mae = 0.000060`, `fast_vs_legacy cosine = 0.99999999` / `mae = 6.91e-6`, dual `0x5A`/`0xA5` cutout poison audit `0/0`, `cutout alpha cosine = 0.998022`, all kernels `STACK:0/LOCAL:0`, **0 B** VRAM leak across 3 create/infer/destroy cycles |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols.

---

## Waves FD-W26q / FD-W26t Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (master `bbd83a9`)

BEN3 Pure-PTX BF16 `m16n8k16` FlashAttention-2 & 26MP Pure-CUDA Pore Grafting fast blurs + epilogue fusion — all runs with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26q (`bbd83a9`) | BEN3 `k_attn_bf16` pure-PTX BF16 FlashAttention-2 (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_bf16_flash_attn.cpp`) | Pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` attention kernel (`101` regs, `0 B` spills, `9,728 B` SMEM down from `17,920 B`, zero-shuffle `P` repack, `NM_GLOBAL_CLEAN`), auto-selected under the default BF16 ladder on SM>=80 with TF32 `k_attn` retained for `FDIT_BEN3_PRECISION=tf32\|fp32`. Live RTX 5060 Ti (`sm_120`) microkernel ABBA vs TF32 `k_attn`: **T=1029** `0.2198 → 0.1480 ms` (**1.486×**; **6.37×** vs original scalar `0.943 ms`) & **T=4101** (real BEN3) `2.9213 → 1.8668 ms` (**1.565×** vs TF32; **7.30×** vs original scalar `13.618 ms`). Full `1024x1024` BEN3 E2E (116M-param DINOv3+DPT): warm median **157.14 → 145.20 ms** (**3.56×** cumulative vs pre-FD-W26i `516.9 ms`!), cold infer **193.1 ms**, accuracy vs PyTorch GT `alpha cosine = 0.999996`, `mae = 0.000066`, dual cutout poison audit `0/0`; all 5 BEN3 suites **223/223** PASS (`test_ben3_bf16_flash_attn` **60/60**, `test_ben3_bf16_gemm` **67/67**, `test_ben3_decoder_opt` **33/33**, `test_ben3` **32/32**, `test_ben3_flash_attn` **31/31**), **0 B** VRAM leak |
| FD-W26t (`a32fc84`) | Pore Graft fast blurs & epilogue fusion (`cuda/src/fdit_pore_graft.cu`, `cuda/tests/test_pore_graft_opt.cpp`) | Planar SMEM horizontal blur (`pg_k_blur_h_fast_ch3` `6,660 B` SMEM, `pg_k_blur_h_fast_ch1` `4,612 B` SMEM) with once-staged weights, coalesced loads, interior reflect-free fast path, zero 64-bit divisions, and symmetric Gaussian tap folding; warp-blocked `TH=128 x TC=32` vertical blur (`pg_k_blur_v_fast`, `33,284 B` SMEM, cutting R=43 halo waste 73% → 40%, 4-row register blocking); fused vertical blur + `delta_eff` (`pg_k_blur_v_delta_eff_fused`, `-208 MB` DRAM @ 26MP) and fused vertical blur + `composite` (`pg_k_blur_v_composite_fused`, `R_sp <= 24`, `-622 MB` DRAM @ 26MP); runtime opt-out `FDIT_PORE_GRAFT_LEGACY=1`; 100% ABI & workspace compatibility (**385** dynamic exports unchanged). Live RTX 5060 Ti **1,984/1,984** PASS (`test_pore_graft_opt` **1,361/1,361** + `test_pore_graft` **623/623**), `0 B` spills, `NM_GLOBAL_CLEAN`, **0 B** VRAM leak, `max_abs = 0.000e+00`, bitwise `protect >= 1.0f` lock; 26MP (`6240x4160`) ABBA: `bandpass_gate=1` **42.76 → 29.16 ms** (**1.47×**; `28.11 ms` in compat mode), `bandpass_gate=0` **16.99 → 12.74 ms** (**1.33×**) |

Final state: Public C ABI unchanged by both waves — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; Pore Grafting keeps 100% ABI & workspace compatibility.

---

## Wave FD-W26s Verified Milestones — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `f28282b`)

BEN3 DPT `resize_layers.{0,1}` direct zero-`im2col` 1×1 GEMMs + coalesced pixel shuffle — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W26s (`f28282b`) | BEN3 resize_layers direct zero-`im2col` GEMMs + pixel shuffle (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_resize_ps.cpp`) | Exploits zero neighbor overlap (`K == stride`, `pad == 0`) in DPT `seg_head.resize_layers.0` (`ConvT 4×4 s4 p0`, `256→256`, `64²→256²`, previously `15/16`-zero `im2col`) and `seg_head.resize_layers.1` (`ConvT 2×2 s2 p0`, `512→512`, `64²→128²`, previously `3/4`-zero `im2col`) via load-time 16B-aligned `#ps` weight repacking (`[Co*S*S, Ci]`, automatically mirrored in `arena_bf16`) + `gemm_nobias_bf16(..., transA=1)` directly on `ptok [4096, Ci]` (skipping `k_tokens_to_nchw` AND `launch_convt` `im2col` completely) + coalesced `k_tokens_pixel_shuffle_bias` (`0 B` spills, `STACK:0/LOCAL:0`), preserving the `FDIT_BEN3_DECODER_LEGACY=1` opt-out. Live RTX 5060 Ti (`sm_120`): FP32 exact algebraic identity fast vs legacy cosine = **1.00000000**, mae = **0.00000000** (exact); BF16 default E2E (`1024×1024` 116M-param DINOv3+DPT) warm median **145.20 → 137.22 ms** (**3.77×** cumulative vs pre-FD-W26i `516.9 ms`; **1.837×** vs full `FDIT_BEN3_DECODER_LEGACY=1` `252.10 ms`; TF32 **201.72 → 189.86 ms**), cold infer **184.3 ms**, accuracy vs PyTorch GT `alpha cosine = 0.999996`, `mae = 0.000066`, dual `0x5A`/`0xA5` cutout poison audit `0/0` (`cutout alpha cosine = 0.997621`), **0 B** VRAM leak across 3 cycles; **177/177** PASS across 4 live BEN3 suites (`test_ben3_resize_ps` **45/45**, `test_ben3_decoder_opt` **33/33**, `test_ben3_bf16_gemm` **67/67**, `test_ben3` **32/32**) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_BEN3_DECODER_LEGACY=1` opt-out preserved.

---

## Wave FD-W27a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `5b0c976`)

MoGe-2 Pure-PTX BF16 Tensor-Core FlashAttention-2 — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W27a (`5b0c976`) | MoGe-2 Pure-PTX BF16 Tensor-Core FlashAttention-2 (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_bf16_flash_attn.cpp`) | Replaces the TF32 MoGe-2 attention path with pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel `k_moge2_flash_attn_bf16`: same `Br=64, Bc=32`, `dim3(ceildiv(T, 64), 6) x dim3(128)` geometry on fused `qkv [T, 1152]` → `att [T, 384]` (`6` heads × `64`d), pre-packed `bf16x2` SMEM `Ks_u32[32][36]` + transposed `Vs_T_u32[64][20]` = **9,728 B** SMEM (down from 17,920 B TF32), zero-shuffle `P` repack, `lane^4` V-pair shuffle, `4+2` k-steps (half of TF32), `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_ATTN_TF32=1`, `fdit_w26d_*` TF32 bridge untouched, **96** registers (down from 125 TF32), **0 B** stack frame / **0 B** spills (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`. Live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA microkernel vs TF32 `k_moge2_flash_attn`: **T=1370** (real MoGe-2 `37×37+1`) **0.191 → 0.124 ms** (**1.545×** vs TF32; **5.64×** vs pre-FD-W26d 19-kernel TF32 ref `0.699 ms**) and **T=4097** (high-res MoGe-2) **1.484 → 0.933 ms** (**1.591×** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518×518) warm median **41.98 → 38.85 ms** (`FDIT_MOGE2_ATTN_TF32=1` vs default BF16), `depth_cosine = 1.000000`, `normal_cosine = 0.999999`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles; **177/177** PASS (`test_moge2_bf16_flash_attn` **55/55** + `test_moge2_flash_attn` **122/122**) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_MOGE2_ATTN_TF32=1` opt-out preserved, `fdit_w26d_*` TF32 bridge untouched.

---

## Wave FD-W27b Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `7c86947`)

MoGe-2 Pure-PTX BF16 Tensor-Core GEMM — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W27b (`7c86947`) | MoGe-2 Pure-PTX BF16 Tensor-Core GEMM (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_bf16_gemm.cpp`) | Replaces the TF32 MoGe-2 GEMM path with pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel `k_gemm_bf16`: same `64x64` output tile, `dim3(128)` `2x2` warp grid, `acc[2][4][4]` FP32 accumulators, and identical **10,240 B** SMEM (`As/Ws[64][20]`, pad-4 = 0-way bank conflicts) as TF32 `k_gemm`, but `BK = 32` BF16 elements packed into 16 `uint32_t` `bf16x2` words per row (`moge2_pack_bf16x2` single file-scope definition via `cvt.rn.bf16x2.f32`), halving `__syncthreads()` barriers and doubling Tensor-Core throughput across all 48 ViT GEMMs + `scale_head` + neck/head projections; all 5 epilogue modes (`0..4`), nullable bias/gamma/res, `ldc > N` guard preservation, `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_GEMM_TF32=1`, `fdit_w25q_*` and `fdit_w26d_*` TF32 bridges untouched, **72** registers, **0 B** stack frame / **0 B** spills (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`. Live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA microkernel vs TF32 `k_gemm`: `mlp-fc1` (`1370x1536x384 mode=1` GELU) **0.1038 → 0.0748 ms** (**1.387×** vs TF32; **2.74×** vs pre-FD-W25q FP32 `0.205 ms`), `mlp-fc2` (`1370x384x1536 mode=2` LayerScale+Res) **0.1132 → 0.0748 ms** (**1.512×** vs TF32; **2.95×** vs pre-FD-W25q FP32 `0.221 ms`), `qkv` (`1370x1152x384 mode=0`) **0.0770 → 0.0540 ms** (**1.426×** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518×518) warm median **38.64 → 37.34 ms** (`FDIT_MOGE2_GEMM_TF32=1` vs default BF16; cumulative `41.98 → 38.85 (FD-W27a) → 37.34 ms (FD-W27b)`), `depth_cosine = 1.000000`, `normal_cosine = 1.000000`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles; **998/998** PASS (`test_moge2_bf16_gemm`) + **479/479** PASS (`test_moge2_gemm`) = **1,477/1,477** total. |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_MOGE2_GEMM_TF32=1` opt-out preserved, `fdit_w25q_*` and `fdit_w26d_*` TF32 bridges untouched.

---

## Wave FD-W30l Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `3bc7d2a`)

4-Kernel O(1) Guided Mask Feather & SMEM Morph (collapses the legacy 8-launch chain in `fdit_mask_feather_f32` into 4 O(1) kernels when `choke_px==0`, exact ABI preserved with exact **3/3** C ABI exports and exact `8*n*sizeof(float)` caller workspace, dynamic per-call `FDIT_MASK_FEATHER_LEGACY=1` opt-out) — verified with **426/426** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30l (`3bc7d2a`) | 4-Kernel O(1) Guided Mask Feather & SMEM Morph (`cuda/src/fdit_mask_feather.cu`, `cuda/tests/test_mask_feather_sol.cpp`) | Collapses the legacy 8-launch chain in `fdit_mask_feather_f32` into 4 O(1) kernels when `choke_px==0`: `fd_mf_h4_sanitize_sol` / `fd_mf_h4_planes_sol` TJ=512 chunk-3 SoA Q25 uint32 warp prefix scans with magic-reciprocal Q25 means (STG.128) & fused Ibuf emit (**-208 MB** DRAM); `fd_mf_vab_sol_t32` 32-col dynamic-SMEM (**40 KiB**) O(1) +1/-1 vertical slide fusing V1a + V1b + ab into 1 launch (float2 STG.64); `fd_mf_h2_sol` TJ=512 chunk-3 int64 Q28 warp prefix scan (`__float2ll_rn`, pure FP32 scaling) & `fd_mf_v2_post_sol` (32x32 <=24 KiB SMEM fusing V2+post); SMEM-tiled separable morph (`fd_mf_morph_h_sol` / `fd_mf_morph_v_sol`, R<=12); exact ABI preserved — exact **3/3** C ABI exports, exact `8*n*sizeof(float)` caller workspace (**0 B** extra VRAM, **ZERO** `cudaMalloc`, **100%** CUDA-Graph capture/replay bit-exact, 16B-aligned internal plane offsets safe even for 4B-aligned caller workspaces), **385/385** `libferrite_dit.so`, **0 B** local stack spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: **0 B** local stack spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_mask_feather.cpp`: PASS (26MP worst latency **7.50 ms**); `cuda/tests/test_mask_feather_sol.cpp`: **426/426** PASS (**0 failures**, CUDA Graph bit-exact, **0 B** VRAM leak across 3 cycles); interleaved ABBA @ `6240x4160` (26MP): R=12 choke=0 **11.05 -> 7.46 ms** (**1.481×**), R=12 choke=-6 **12.29 -> 9.36 ms** (**1.313×**), R=32 choke=0 **17.69 -> 10.56 ms** (**1.675×**, O(1) radius invariance).

---

## Wave FD-W31x Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `ea072bf`)

MiniMax H3 VAE Pure-PTX FP16 Tensor-Core FlashAttention-2 & Fused Norm/SwiGLU (internal static `__global__` SoL kernels: ONE unified Pure-PTX FP16 `mma.sync.aligned.m16n8k16` FlashAttention-2 `h3_vae_attn_fa2_sol_kernel` (`D=64`, `Br=64xBc=32`, **18,944 B** SMEM, **104 regs** sm_120, direct `[B*L,1024]` output with fused `nan_to_num`, `sm<80` scalar fallback) replacing the 4-kernel Q@K^T+softmax+P@V+transpose (`L<=512`) and scalar warp-per-query fallback (`L>512`); skips `O(L^2)` `S`/`P` scratch allocation in SoL + caches cuBLASLt FP16 GEMM plans in `FditMinimaxH3Vae` + adds `uint4` RMSNorm (`h3_vae_rmsnorm1024_sol_kernel`) and `half2` SwiGLU (`h3_vae_bias_swiglu_sol_kernel`); exact **6/6** C ABI exports, dynamic per-call `FDIT_MINIMAX_VAE_LEGACY=1` opt-out) — verified with golden `test_minimax_h3 --unit` PASS (`fails=0`, SoL & LEGACY=1) + `test_minimax_vae_sol` ALL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31x (`ea072bf`) | MiniMax H3 VAE Pure-PTX FP16 Tensor-Core FlashAttention-2 & Fused Norm/SwiGLU (`cuda/src/fdit_minimax_vae.cu`, `cuda/tests/test_minimax_vae_sol.cpp`) | ONE unified Pure-PTX FP16 `mma.sync.aligned.m16n8k16` FlashAttention-2 `h3_vae_attn_fa2_sol_kernel` (`D=64`, `Br=64xBc=32`, **18,944 B** SMEM, **104 regs** sm_120, direct `[B*L,1024]` output with fused `nan_to_num`) replacing the 4-kernel Q@K^T+softmax+P@V+transpose (`L<=512`) and scalar warp-per-query fallback (`L>512`); skips `O(L^2)` `S`/`P` scratch allocation in SoL + caches cuBLASLt FP16 GEMM plans in `FditMinimaxH3Vae` + adds `uint4` RMSNorm (`h3_vae_rmsnorm1024_sol_kernel`) and `half2` SwiGLU (`h3_vae_bias_swiglu_sol_kernel`); exact **6/6** C ABI exports (**388/388** total `libferrite_dit.so`), dynamic per-call `FDIT_MINIMAX_VAE_LEGACY=1` opt-out; **0** compiler warnings, **0 B** spills on BOTH `sm_80` and `sm_120`, `sm<80` scalar fallback |

Final state: Public C ABI unchanged by this wave — exact **6/6** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification with MiniMax H3 FP16 VAE: golden `test_minimax_h3 --unit` PASS (`fails=0`) under BOTH SoL (`sc=27.9 MiB`, **24.2 ms**) and LEGACY=1 (`sc=32.2 MiB`, **27.4 ms**); `test_minimax_vae_sol` ALL PASS (`tile_px=256` `512^2 L=261` cos=**1.000000**, `rel_l2=2.261e-4`, `max_abs=8.701e-4`, scratch **46.48 -> 39.69 MB (-14.6%)**, ABBA **59.45 -> 52.68 ms = 1.13×**; `tile_px=512` `512^2 L=1029` cos=**1.000000**, `rel_l2=2.529e-4`, ABBA **118.50 -> 24.90 ms = 4.76×**; **0 B** VRAM leak x3; `MODE_RESIDENT == MODE_STREAM` **0 diff** of **786,432**).

---

## Wave FD-W31y Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `4c14d20`)

Darkroom FX MKS2021 0-ULP Fused 2D Sharpen & SMEM-Cached Vertical/Horizontal Passes (internal static `__global__` SoL kernels upgrading `launch_mks2021_internal`: 0-ULP bit-exact `v4_mks_sharp_2d_ar_sol_kernel` fusing `v4_mks_sharp_h_kernel` + `v4_mks_sharp_v_ar_kernel` into one **32x16** 2D SMEM tile (**25,824 B** SMEM, **37 regs** sm_120), `v4_mks_vert_sol_kernel` (SMEM-cached per-row Magic weights for `nc<=32`), `v4_mks_horiz_sol_kernel` (warp-reduced span SMEM row staging for `<=256 px`), and `v4_copy_clamp01_rgb4_kernel` (`float4` aligned identity copy); unchanged workspace ABI — CUDA Graph 0-alloc compatible, dynamic per-call `FDIT_MKS2021_LEGACY=1` opt-out) — verified with golden `test_optical_v4` **114/114** PASS (SoL & LEGACY=1) + `test_mks2021_sol` **440/440** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31y (`4c14d20`) | Darkroom FX MKS2021 0-ULP Fused 2D Sharpen & SMEM-Cached Vertical/Horizontal Passes (`cuda/src/fdit_darkroom_fx.cu`, `cuda/tests/test_mks2021_sol.cpp`) | 0-ULP bit-exact `v4_mks_sharp_2d_ar_sol_kernel` (fusing `v4_mks_sharp_h_kernel` + `v4_mks_sharp_v_ar_kernel` into one **32x16** 2D SMEM tile, **25,824 B** SMEM, **37 regs** sm_120, eliminating the `sh_h` DRAM round-trip **-623 MB @ 26MP** and computing `v4_lin_to_oklab` once per pixel into `sLab[18][34][3]` for **~7.5×** fewer `cbrtf` calls), `v4_mks_vert_sol_kernel` (SMEM-cached per-row Magic weights for `nc<=32`), `v4_mks_horiz_sol_kernel` (warp-reduced span SMEM row staging for `<=256 px`), and `v4_copy_clamp01_rgb4_kernel` (`float4` aligned identity copy); unchanged workspace ABI (CUDA Graph 0-alloc compatible), exact **388/388** C ABI exports, dynamic per-call `FDIT_MKS2021_LEGACY=1` opt-out; **0** warnings, **0 B** spills on BOTH `sm_80` and `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2, exact CMake IEEE flags) verification: golden `test_optical_v4` **114/114** PASS (SoL & LEGACY=1, `P7 MKS2021 2880x4144->6MP` **2.005 -> 1.506 ms = 1.331×**); `test_mks2021_sol` **440/440** PASS with ALL **19** parity cases `max_abs = 0.000e+00` (**0-ULP** bit-exact!), CUDA Graph **0-bit-diff**, **0 B** VRAM leak x3; interleaved ABBA: `4K->26MP` up **6.177 -> 4.045 ms (1.527×)**, `26MP->4K` down **3.758 -> 3.022 ms (1.244×)**, `26MP->2K` down **1.782 -> 1.600 ms (1.113×)**.

---

## Wave FD-W32j Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `552aa30`)

Qwen3-8B FP8 Text Encoder Zero-Materialization Pure-PTX 2-Stage cp.async + 4B SWAR W8A16 Tensor-Core GEMM & 2D SoL Kernels (5 file-scope static `__global__` SoL kernels OUTSIDE anonymous namespace: `q3_fp8_gemm_bf16_smallm_sol_kernel`, `q3_fp8_gemm_bf16_128x64_sol_kernel`, `q3_dequant_fp8_to_bf16_sol_kernel`, `q3_add_bias_bf16_sol_kernel`, `q3_pack_extract_layer_bf16_sol_kernel`; exact **5/5** C ABI exports, dynamic per-call `FDIT_QWEN3_TE_SOL_LEGACY=1` rollback + once-per-handle SM major cache) — verified with `test_qwen3_te_sol` ALL PASS:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32j (`552aa30`) | Qwen3-8B FP8 Text Encoder Zero-Materialization Pure-PTX 2-Stage cp.async + 4B SWAR W8A16 Tensor-Core GEMM & 2D SoL Kernels (`cuda/src/fdit_qwen3_te.cu`, `cuda/tests/test_qwen3_te_sol.cpp`) | Adds 5 file-scope static `__global__` SoL kernels OUTSIDE anonymous namespace: `q3_fp8_gemm_bf16_smallm_sol_kernel` (`M<=32`, BM=16 BN=64 BK=64, 2-stage `cp.async.cg` **14,848 B** SMEM, **36/55** regs sm_80/sm_120, reads **1 B/weight** directly = **5x** weight DRAM reduction vs dequant+cuBLASLt), `q3_fp8_gemm_bf16_128x64_sol_kernel` (`32<M<=256`, BM=128 BN=64 BK=32, 2x2 warps 4x4 MMA, 2-stage `cp.async.cg` **26,624 B** SMEM 16B-aligned `sB[2][64][48]`, **113/138** regs, lossless FP8 E4M3FN->BF16 4B SWAR NaN mask + single FP32 epilogue scaling), `q3_dequant_fp8_to_bf16_sol_kernel` (`M>256` 2D zero-division SWAR dequant + cuBLASLt, **30/38** regs), `q3_add_bias_bf16_sol_kernel` (2D uint4, **24/23** regs), and `q3_pack_extract_layer_bf16_sol_kernel` (2D uint4, **14/14** regs); dynamic per-call `FDIT_QWEN3_TE_SOL_LEGACY=1` rollback + once-per-handle SM major cache; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **5/5** exports (**388/388** total in rebuilt `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **5/5** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification on real **8.1 GB** Qwen3-8B FP8 checkpoint: `test_qwen3_te_sol` ALL PASS — RESIDENT M=16/64/128/256 cos=**0.999999/0.999993/0.999988/0.999983**, M=512 exact cos=**1.000000**/rel_l2=**0.000000** (**0-bit-diff**), STREAM M=64 cos=**0.999998**, **0-bit-diff** determinism across all 5 shapes, **0 B** VRAM leak x3; palindromic ABBA: M=16 **49.180 -> 22.609 ms** (**2.175x**), M=64 **51.233 -> 41.809 ms** (**1.225x**), M=128 **55.816 -> 44.439 ms** (**1.256x**), M=256 **83.651 -> 76.978 ms** (**1.087x**), M=512 **140.678 -> 140.852 ms** (**0.999x**).

---

## Wave FD-W32l Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `67ec458`)

NVFP4 Register-Resident Zero-Re-Read AdaLN, Zero-SMEM Gated-Res & Coalesced STG.32 Quantization SoL (7 file-scope static `__global__` SoL kernels OUTSIDE anonymous namespace: `nvfp4_adaln_quant_1pass_reg_sol_kernel`, `nvfp4_gated_res_adaln_quant_1pass_reg_sol_kernel`, `nvfp4_adaln_quant_1pass_wide_sol_kernel`, `nvfp4_absmax_bf16_sol_kernel<kHasInvS>`, `nvfp4_quant_bf16_sol_kernel`, `nvfp4_swiglu_quant_sol_kernel`, `nvfp4_concat_swiglu_quant_sol_kernel`; exact **11/11** C ABI exports, dynamic per-call `FDIT_NVFP4_SOL_LEGACY=1` rollback, 100% CUDA-Graph safe) — verified with `test_nvfp4_sol` **1062/1062** PASS:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32l (`67ec458`) | NVFP4 Register-Resident Zero-Re-Read AdaLN, Zero-SMEM Gated-Res & Coalesced STG.32 Quantization SoL (`cuda/src/fdit_nvfp4.cu`, `cuda/tests/test_nvfp4_sol.cpp`) | Adds 7 file-scope static `__global__` SoL kernels OUTSIDE anonymous namespace: `nvfp4_adaln_quant_1pass_reg_sol_kernel` (`K<=4096`, **45/44** regs sm_80/sm_120, **72 B** disjoint SMEM, **3x->1x** DRAM reads via register-resident 2-pass LayerNorm), `nvfp4_gated_res_adaln_quant_1pass_reg_sol_kernel` (**44/44** regs, eliminates **8 KiB** `s_x[4096]` SMEM -> **72 B** = **114x** reduction), `nvfp4_adaln_quant_1pass_wide_sol_kernel` (`K>4096`, **40/40** regs, uint4 Pass 1+2), templated division-free `nvfp4_absmax_bf16_sol_kernel<kHasInvS>` (**18-24/32-40** regs), and 4-lane warp-shuffle STG.32 coalesced `nvfp4_quant_bf16_sol_kernel` (**40/39** regs), `nvfp4_swiglu_quant_sol_kernel` (**52/46** regs, 2x8 half-loop register cut), `nvfp4_concat_swiglu_quant_sol_kernel` (**48/40** regs) with power-of-2 SM-balanced blockDim; dynamic per-call `FDIT_NVFP4_SOL_LEGACY=1` rollback; 100% CUDA-Graph safe; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **11/11** exports (**388/388** total in rebuilt `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **11/11** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_nvfp4_sol` **1062/1062** PASS (exact **0-bit-diff** quant/swiglu/concat 2-pass & 1-pass across K={256,768,3072,3840,4096,6144} and M={1,17,129,1024} w/ hostile NaN/Inf/subnormal BF16, **0-bit-diff** det & 3x poisoned CUDA Graph replay, **0 B** VRAM leak x3); M=4096 palindromic ABBA: adaln_1pass K=3072 **0.108 -> 0.084 ms** (**1.286x**, **385 GB/s** = **86%** GDDR7), K=4096 **0.133 -> 0.103 ms** (**1.295x**, **417 GB/s** = **93%** GDDR7), K=6144 **0.331 -> 0.175 ms** (**1.892x**); swiglu_quant **1.033-1.050x**; concat_swiglu_quant **1.042-1.069x**.

---

## Wave FD-W32k Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `ab5322d`)

0-BIT-DIFF Zero-Dynamic-SMEM Register-Resident ConvRot FWHT-256 & SwiGLU/Concat INT8 SoL (register-resident `template<int kGPW>` replacing **36-82 KiB** dynamic `s_rot[K]` SMEM across all widths `K<=24,576` + occupancy-tuned `sol_kgpw()`; exact **5/5** C ABI exports, dynamic per-call `FDIT_CONVROT_SOL_LEGACY=1` rollback) — verified with `test_convrot_fwht_sol` **550/550** PASS:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32k (`ab5322d`) | 0-BIT-DIFF Zero-Dynamic-SMEM Register-Resident ConvRot FWHT-256 & SwiGLU/Concat INT8 SoL (`cuda/src/fdit_convrot_fwht256.cu`, `cuda/tests/test_convrot_fwht_sol.cpp`) | Replaces **36-82 KiB** dynamic `s_rot[K]` SMEM across all widths `K<=24,576` with register-resident `template<int kGPW>` (`kGPW` in {1,2,3}, explicit scalar `v0[8]`/`v1[8]`/`v2[8]`, **144 B** static SMEM, **0 B** dynamic SMEM, zero `cudaFuncSetAttribute` opt-in) + occupancy-tuned `sol_kgpw()` (<=16->1, <=40->2, <=48->3, <=64->2, >64->3 for 32-42 warps/SM under 65,536 regs/SM); dynamic per-call `FDIT_CONVROT_SOL_LEGACY=1` rollback; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **5/5** exports (**388/388** total in rebuilt `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **5/5** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_convrot_fwht_sol` **550/550** PASS (EXACT **0-BIT-DIFF** on `q_out` & `scale_out`, hostile NaN/Inf/subnormal BF16, 3x poisoned CUDA Graph replay, **0 B** VRAM leak x3); palindromic ABBA (M=2048 & 4096, zero regressions across all **18** configs): swiglu K=14336 **1.952 -> 1.285 ms** (**1.52x**), K=16384 **2.001 -> 1.387 ms** (**1.44x**), K=9216 **0.850 -> 0.713 ms** (**1.19x**); concat (4096,16384) **2.132 -> 1.706 ms** (**1.25x**); convrot K=16384 **0.561 -> 0.498 ms** (**1.13x**, **404 GB/s** = **90%** GDDR7 peak).

---

## Wave FD-W32i Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `074e1de`)

MiniMax-H3 DiT 0-BIT-DIFF Fused Gate-Add+RMSNorm+AdaLN+FWHT256+INT8 & 2D Vectorized SoL Kernels (internal static `__global__` SoL kernels: `h3_mod_gate_add_rmsnorm_adaln_convrot_quant_i8_sol_kernel`, `h3_mod_gate_add_sol_kernel`, `h3_adaln_curve_proj_sol_kernel`, `h3_swiglu_bf16_sol_kernel`, `h3_add_bias_{bf16,f32_to_bf16,f32}_sol_kernel`, `h3_blend_pdd_f32_sol_kernel`; exact **13/13** C ABI exports, dynamic per-call `FDIT_H3_DIT_LEGACY=1` opt-out) — verified with `test_minimax_h3_sol` ALL PASS and exact **0-BIT-DIFF**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32i (`074e1de`) | MiniMax-H3 DiT 0-BIT-DIFF Fused Gate-Add+RMSNorm+AdaLN+FWHT256+INT8 & 2D Vectorized SoL Kernels (`cuda/src/fdit_minimax_h3.cu`, `cuda/tests/test_minimax_h3_sol.cpp`) | Adds 7 internal static `__global__` 0-BIT-DIFF SoL kernels: `h3_mod_gate_add_rmsnorm_adaln_convrot_quant_i8_sol_kernel` (36 regs sm_80 / 40 regs sm_120, 88 B SMEM, 672 threads, fuses Step-5e MSA gated residual slot 2 with Step-5f MLP RMSNorm+AdaLN+FWHT-256+INT8 quant slots 3,4 using exact register-side BF16 round-trip, eliminating 32 launches and 32 full `[cm, 5376]` BF16 DRAM reads per step), `h3_mod_gate_add_sol_kernel` (28/31 regs), `h3_adaln_curve_proj_sol_kernel` (24/24 regs, uint4 8xFP16 weights), `h3_swiglu_bf16_sol_kernel` (32/31 regs, uint4), `h3_add_bias_{bf16,f32_to_bf16,f32}_sol_kernel` (37-38 regs, 2D grids killing all 64-bit `idx/D` and `idx%D` divisions), and `h3_blend_pdd_f32_sol_kernel` (48 regs, float4 vectorized PDD head blending); dynamic per-call `FDIT_H3_DIT_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **13/13** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **13/13** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification on real 32-layer W4A8 checkpoint: `test_minimax_h3_sol` ALL PASS with EXACT **0-BIT-DIFF** (`diff_bits=0`, `cos=1.000000`, `rel_l2=0.000e+00`, 0 NaNs) across `refine_text`, multi-chunk `SAGE-INT8` & `FA2` (`mlp_chunk=128`), and 1-shot production `SAGE-INT8` (`mlp_chunk=2048`); **0-bit-diff** determinism; **0 B** VRAM leak across 3 full create/refine/forward/destroy cycles; palindromic ABBA (1-shot `SAGE-INT8`): lat 32x32 **136.750 -> 136.370 ms**, lat 64x64 **422.734 -> 421.223 ms** (**-1.51 ms**).

---

## Wave FD-W32h Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `4774c51`)

FLUX.2/3 VAE P5 STAGE0_V4 Despike & TPDF U8 Quantizer Speed-of-Light (26MP) (internal static `__global__` SoL kernels: `p5_rgb_to_oklab_planar_sol_kernel`, `p5_oklab_med3_impulse_sol_kernel`, `p5_oklab_med5_to_rgb_sol_kernel`, `p5_quantize_tpdf_sol_kernel` + scalar fallback; exact **18/18** C ABI exports, unchanged `fdit_vae_despike_ws_bytes` ABI, dynamic per-call `FDIT_VAE_P5_LEGACY=1` opt-out) — verified with `test_vae_p5_despike_quant_sol` **1605/1605** PASS and golden `test_optical_v4` **114/114** PASS:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32h (`4774c51`) | FLUX.2/3 VAE P5 STAGE0_V4 Despike & TPDF U8 Quantizer Speed-of-Light (26MP) (`cuda/src/fdit_flux2_vae.cu`, `cuda/tests/test_vae_p5_despike_quant_sol.cpp`) | Adds 5 internal static `__global__` SoL kernels (exact **18/18** exports, **388/388** total `libferrite_dit.so`, unchanged `fdit_vae_despike_ws_bytes` ABI, 100% CUDA-Graph capture safe, dynamic per-call `FDIT_VAE_P5_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills): `p5_rgb_to_oklab_planar_sol_kernel` (32/33 regs, 4-px coalesced 3xfloat4 RGB -> float4 L/a/b with SFU+Halley cbrt and EX2/LG2 sRGB), `p5_oklab_med3_impulse_sol_kernel` (40/37 regs, 4084 B SMEM, 32x8 tile with 1-px clamped halo SMEM and CTA-reduced `d_cnt` atomicAdd), `p5_oklab_med5_to_rgb_sol_kernel` (32/34 regs, 6532 B SMEM, fuses 2x `p5_med5_horiz` + `p5_oklab_med5_vert_apply` + `p5_oklab_planar_to_rgb` into ONE 32x8 SMEM-tiled kernel cutting STAGE0_V4 from **7 -> 4** launches and eliminating **624 MB** intermediate DRAM traffic at 26MP), and `p5_quantize_tpdf_sol_kernel` / scalar fallback (28/29 and 20/21 regs, 4-px 3xfloat4 -> 3xuint32 coalesced RGB U8 packing at **411 GB/s = 92%** GDDR7 peak) |

Final state: Public C ABI unchanged by this wave — exact **18/18** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_vae_p5_despike_quant_sol` **1605/1605** PASS (odd/aligned, in-place/out-of-place, sRGB/linear, all 3 dither modes, **0-bit-diff** NONE/PHILOX sRGB, CUDA-Graph 3x poisoned replay, **0-bit-diff** determinism, **0 B** VRAM leak x3); 26MP (6240x4160) palindromic ABBA: STAGE0_V4 sRGB **8.919 -> 6.340 ms** (**1.41x**), linear **8.931 -> 6.300 ms** (**1.42x**), quant TPDF **0.960-0.971 -> 0.950-0.960 ms**; golden `test_optical_v4` **114/114** PASS (SoL & LEGACY=1).

---

## Wave FD-W32g Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `73c882e`)

FLUX.3 SMEM-Tiled BF16 Transpose & 2D Masked Euler Speed-of-Light (internal static `__global__` SoL kernels: `transpose_2d_bf16_sol_kernel` + `euler_step_masked_sol_kernel`; exact **13/13** C ABI exports, dynamic per-call `FDIT_FLUX3_OPS_LEGACY=1` opt-out) — verified with `test_flux3_transpose_euler_sol` **987/987** PASS and exact **0-BIT-DIFF**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32g (`73c882e`) | FLUX.3 SMEM-Tiled BF16 Transpose & 2D Masked Euler Speed-of-Light (`cuda/src/fdit_flux3_ops.cu`, `cuda/tests/test_flux3_transpose_euler_sol.cpp`) | Adds internal static `__global__` SoL kernels `transpose_2d_bf16_sol_kernel` (32x32 tile, padded `sm[32][33]` SMEM 2112 B, raw `uint16_t` bit copy preserving NaN/subnormal/Inf payloads, 22 regs sm_80 / 26 regs sm_120, 0 B spills, 100% coalesced R/W) and `euler_step_masked_sol_kernel` (2D grid owning pixel `p` across an 8-channel slice `[c0, c1)`, zero 64-bit `i % hw` modulo, 1 mask load per 8 channels, 30 regs sm_80 / 48 regs sm_120, 0 B spills, byte-for-byte identical FP32 FMA expressions); dynamic per-call `FDIT_FLUX3_OPS_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **13/13** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **13/13** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_flux3_transpose_euler_sol` **987/987** PASS (exact **0-BIT-DIFF** on 7 transpose shapes incl. primes & hostile bit patterns + 9 masked Euler configs, CUDA Graph poisoned replay, determinism, NaN hygiene, **0 B** VRAM leak x3); palindromic ABBA: transpose 4096x4096 **0.856 -> 0.178 ms** (**4.82x**), 4096x12288 **2.564 -> 0.583 ms** (**4.40x**); euler_masked 128x4096 **0.013 -> 0.011 ms** (**1.18x**), 128x16384 **0.047 -> 0.034 ms** (**1.37x**).

---

## Wave FD-W32f Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `0ae8edf`)

Tile-Culled Speed-of-Light Super-Ellipse Face Mask (26MP) (internal static `__global__` SoL kernel: `bf_mask_sol_kernel` backed by host-precomputed `MaskFacePrep` records in a single 49,152 B constant-memory union `CMaskMem`; exact **7/7** C ABI exports, dynamic per-call `FDIT_FACE_ROI_MASK_LEGACY=1` opt-out) — verified with golden `test_face_roi` **31/31** PASS (SoL & LEGACY=1), `test_face_roi_cuda_graph` **99/99** PASS + `test_face_roi_mask_sol` **395/395** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32f (`0ae8edf`) | Tile-Culled Speed-of-Light Super-Ellipse Face Mask (26MP) (`cuda/src/fdit_face_roi.cu`, `cuda/tests/test_face_roi_mask_sol.cpp`) | Adds internal static `__global__` SoL kernel `bf_mask_sol_kernel` (32x8 pixel tiles, 28 regs sm_80 / 29 regs sm_120, 1028 B SMEM, 0 B spills) backed by host-precomputed `MaskFacePrep` records (eye-line roll cos/sin once per face, conservative 1.10x rotated AABBs, global union AABB, eye/mouth cutout flags) uploaded into a single 49,152 B constant-memory union `CMaskMem` (<= 64 KiB, zero device alloc, CUDA Graph safe); Stage 0 global union-AABB early-out zeroes non-face tiles with 0 barriers (430 GB/s = 96% GDDR7 peak at 26MP count=1); Stage 1 cooperatively culls per-tile faces in SMEM; Stage 2 runs exact super-ellipse + smoothstep + cutout eval over culled faces only; dynamic per-call `FDIT_FACE_ROI_MASK_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **7/7** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **7/7** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_face_roi_mask_sol` **395/395** PASS (cos>=**0.999999**, max_abs<=**1e-5**, **0-bit-diff** determinism, exact 0.0f outside AABBs, empty count=0 & NaN/degenerate guards, **0 B** VRAM leak x3); 26MP (6240x4160) palindromic ABBA: count=1 **0.751 -> 0.242 ms** (**3.10x**), count=8 **5.046 -> 0.632 ms** (**7.99x**), count=32 **20.089 -> 2.137 ms** (**9.40x**); golden `test_face_roi` **31/31** PASS (SoL & LEGACY=1) and `test_face_roi_cuda_graph` **99/99** PASS.

---

## Wave FD-W32e Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `08da306`)

Qwen-Image-2.1 DiT Speed-of-Light QKV 3x->1x Prequant Dedup & Fused uint4/Warp Kernels (QKV prequant dedup + 7 internal static `__global__` SoL kernels; exact **6/6** C ABI exports, dynamic per-call `FDIT_Q21_DIT_OPS_LEGACY=1` opt-out independent of `FDIT_Q21_DIT_ATTN_LEGACY`) — verified with golden `test_qwen21_dit` PASS (SoL & LEGACY=1), `test_qwen21_dit_fa2` PASS with Ops SoL active + `test_qwen21_dit_sol` ALL PASS on real 32-layer INT8-ConvRot Base & Turbo checkpoints:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32e (`08da306`) | Qwen-Image-2.1 DiT Speed-of-Light QKV 3x->1x Prequant Dedup & Fused uint4/Warp Kernels (`cuda/src/fdit_qwen21_dit.cu`, `cuda/tests/test_qwen21_dit_sol.cpp`) | Eliminates **64** redundant full-sequence FWHT-256 + INT8 ConvRot quant launches per step via QKV 3x->1x prequant dedup (`lin_i8` on `to_q` -> `lin_i8_prequant` on `to_k` & `to_v`, **0-bit-diff**), plus 7 internal static `__global__` SoL kernels: `q21_residual_gate_ln_mod_u4_sol_kernel` (40 regs sm_120, 64 B SMEM, fused MSA residual gate + MLP LN with exact intermediate BF16 rounding), `q21_qknorm_rope_warp_sol_kernel` (26 regs, 0 B SMEM, 0 barriers, **0-bit-diff**, eliminates 64 launches/step), `q21_ln_mod_u4_sol_kernel` (38 regs, 64 B SMEM, block + output head), `q21_zcrmsnorm_u4_sol_kernel` (34 regs, 64 B SMEM), `q21_residual_gate_u4_sol_kernel` (39 regs, **0-bit-diff**), `q21_concat_qkv_u4_sol_kernel` (22 regs), and `q21_gelu_tanh_u4_sol_kernel` (40 regs, **0-bit-diff**); dynamic per-call `FDIT_Q21_DIT_OPS_LEGACY=1` opt-out (independent of `FDIT_Q21_DIT_ATTN_LEGACY`); compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **6/6** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **6/6** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification on real 32-layer INT8-ConvRot Base & Turbo checkpoints: `test_qwen21_dit_sol` ALL PASS (Base MISS 32x32+512ref+128txt cos=**0.999728** rel_l2=**2.333e-2**, ABBA **220.306 -> 212.596 ms** (**1.04x**); Base HIT cos=**0.999728**, ABBA **138.810 -> 132.955 ms** (**1.04x**); hit-vs-miss=**0.000e+00**; **0-bit-diff** det; **0 B** VRAM leak x3; Turbo Sage 32x32 cos=**0.999289** rel_l2=**3.773e-2**, ABBA **124.381 -> 117.859 ms** (**1.06x**)); golden `test_qwen21_dit` PASS (SoL & LEGACY=1); `test_qwen21_dit_fa2` PASS with Ops SoL active (32x32 MISS 3.61x / HIT 4.48x, 64x64 MISS 9.64x / HIT 10.56x, **0 B** leak x3).

---

## Wave FD-W32d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `f88b278`)

Z-Image S3-DiT Fused uint4 & Warp-Per-Head Speed-of-Light Kernels (7 internal static `__global__` SoL kernels; exact **8/8** C ABI exports, dynamic per-call `FDIT_ZIMAGE_LEGACY=1` opt-out) — verified with golden `test_zimage` PASS (SoL & LEGACY=1) + `test_zimage_sol` **47/47** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32d (`f88b278`) | Z-Image S3-DiT Fused uint4 & Warp-Per-Head Speed-of-Light Kernels (`cuda/src/fdit_zimage.cu`, `cuda/tests/test_zimage_sol.cpp`) | Adds 7 internal static `__global__` SoL kernels (`zi_rmsnorm_mod_u4_sol_kernel` 46 regs / 128 B SMEM, `zi_sandwich_rmsnorm_gate_add_u4_sol_kernel` 48 regs / 128 B SMEM with exact intermediate BF16 rounding, `zi_ln_mod_u4_sol_kernel` 54 regs / 256 B SMEM disjoint reductions, `zi_qk_headnorm_rope3d_warp_sol_kernel` 26 regs / 0 B SMEM / 0 barriers with exact intermediate BF16 rounding before RoPE, `zi_silu_mul_u4_sol_kernel` 31 regs, `zi_concat_qkv_u4_sol_kernel` 22 regs, `zi_bias_add_qkv_trio_u4_sol_kernel` 30 regs skipping null bias spans, `zi_bias_add_u4_sol_kernel` 22 regs); dynamic per-call `FDIT_ZIMAGE_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **8/8** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **8/8** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_zimage_sol` **47/47** PASS (pure BF16 + FLASH_BF16 cos=**0.999975-0.999980** rel_l2=**6.30e-3-7.13e-3**; NVFP4 Schema B 25-linear + SAGE_INT8 cos=**0.9942-0.9988** rel_l2=**4.92e-2-1.08e-1**; **0-bit-diff** det; **0 B** VRAM leak x3; E2E ABBA lat 32x32 **3.337 -> 2.988 ms** (**1.117x**), 64x64 **7.694 -> 6.878 ms** (**1.119x**), 128x128 **31.724 -> 29.894 ms** (**1.061x**)); golden `test_zimage` PASS (SoL & LEGACY=1).

---

## Wave FD-W32c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `7223987`)

SeedVR2 0-ULP Bit-Exact Multi-Threaded Mitchell-Netravali Resize Speed-of-Light (internal SoL: `svr2_resize_sol` with exception-safe parallel row-stripe runner + uninitialized tmp staging across identity/horizontal/vertical separable Mitchell-Netravali passes preserving exact legacy evaluation order; exact **16/16** C ABI exports, dynamic per-call `FDIT_SVR2_RESIZE_LEGACY=1` opt-out) — verified with golden `test_seedvr2 --unit` PASS (SoL & LEGACY=1) + `test_seedvr2_resize_sol` **63/63** PASS and **0-ULP** bit-exact:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32c (`7223987`) | SeedVR2 0-ULP Bit-Exact Multi-Threaded Mitchell-Netravali Resize Speed-of-Light (`cuda/src/fdit_seedvr2.cu`, `cuda/tests/test_seedvr2_resize_sol.cpp`) | `svr2_resize_sol` with exception-safe parallel row-stripe runner (up to **8** `std::thread`s, inline fallback `< 32,768 px`) and uninitialized `std::unique_ptr<float[]>` tmp staging (eliminates multi-tens-of-MB zero-fill memset) across identity, horizontal, and vertical separable Mitchell-Netravali passes preserving exact legacy evaluation order -> **0-ULP** uint32 bit-identical; dynamic per-call `FDIT_SVR2_RESIZE_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **16/16** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **16/16** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_seedvr2_resize_sol` **63/63** PASS (**0-ULP** bit-exact across all modes/shapes; ABBA 1080p->4K upscale **202.023 -> 46.318 ms = 4.362×**, 4K->1080p downscale **119.161 -> 27.820 ms = 4.283×**, 4K identity **8.491 -> 7.222 ms = 1.176×**); golden `test_seedvr2 --unit` PASS (SoL & LEGACY=1).

---

## Wave FD-W32b Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `8acba37`)

SeedVR2 VAE Pure-PTX FP16 Split-D FlashAttention-2 (D=512) & Cached cuBLASLt Plans (internal static `__global__` SoL kernel: Pure-PTX FP16 `mma.sync.aligned.m16n8k16` Tensor-Core Split-D FlashAttention-2 `svr2_vae_attn_fa2_sol_kernel` for mid-block single-head Attention(512); cached cuBLASLt GEMM plans in `FditSeedVr2Vae`; exact **6/6** C ABI exports, dynamic per-call `FDIT_SVR2_VAE_LEGACY=1` opt-out) — verified with golden `test_seedvr2 --unit` PASS (SoL & LEGACY=1) + `test_seedvr2_vae_sol` **17/17** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32b (`8acba37`) | SeedVR2 VAE Pure-PTX FP16 Split-D FlashAttention-2 (D=512) & Cached cuBLASLt Plans (`cuda/src/fdit_seedvr2_vae.cu`, `cuda/tests/test_seedvr2_vae_sol.cpp`) | Adds internal static `__global__` SoL kernel `svr2_vae_attn_fa2_sol_kernel` (Pure-PTX FP16 `mma.sync.aligned.m16n8k16` Tensor-Core Split-D FlashAttention-2 for mid-block single-head Attention(512), `Br=16xBc=16`, 4 warps x 128 cols, **39,680 B** static SMEM < 48 KB with zero opt-in, **152 regs** sm_80 / **158 regs** sm_120, **0 B** spills, exact `sm<80` scalar fallback); skips allocating `attn_s`/`attn_p`/`attn_o`/`attn_rm`/`attn_rs` in `VaeScratch::alloc` on SoL path (**-2.63 MB** scratch VRAM); caches cuBLASLt GEMM plans (desc+layouts+algo keyed on `(m,n,k,trans_b,out_f32)`) in `FditSeedVr2Vae` with clean destroy before `cublasLtDestroy`; dynamic per-call `FDIT_SVR2_VAE_LEGACY=1` opt-out; compiled `sm_80`+`sm_120`: **0** warnings, **0 B** spills, exact **6/6** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **6/6** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_seedvr2_vae_sol` **17/17** PASS (encode 128x128 & 256x256 cos=**1.000000** rel_l2=**4.85e-4–5.89e-4**; decode lat 16x16 & 32x32 cos=**0.999994–0.999995** rel_l2=**3.21e-3–3.35e-3**; scratch **69.93 -> 67.31 MB** (**-2.63 MB**); **0 B** VRAM leak x3; **0-bit-diff** determinism; ABBA lat 48x48 **55.004 -> 54.894 ms**); golden `test_seedvr2 --unit` PASS (SoL & LEGACY=1).

---

## Wave FD-W31z Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `56adce3`)

AlphaAnything mid_stage NHWC-direct Pure-PTX FP16 Tensor-Core FlashAttention-2 (internal static `__global__` SoL kernel: Pure-PTX FP16 `mma.sync.aligned.m16n8k16` Tensor-Core FlashAttention-2 `ad_cross_attn_fa2_sol_kernel<32|64>` (`Br=64xBc=32`, NHWC-direct `uint4` loads/stores with zero transposes, zero `s_qh`/`s_kh`/`s_vht`/`s_attn_s`/`s_attn_p` scratch allocations, single launch for all heads, any `N>=1` including odd `N`, exact scalar fallback for `sm<80`, `hd!=32/64` unchanged); exact **16/16** C ABI exports, dynamic per-call `FDIT_ALPHA_ATTN_LEGACY=1` opt-out) — verified with golden `test_alpha_matting` **157/157** PASS (SoL & LEGACY=1) + `test_alpha_decoder_fa2` PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31z (`56adce3`) | AlphaAnything mid_stage NHWC-direct Pure-PTX FP16 Tensor-Core FlashAttention-2 (`cuda/src/fdit_alpha_decoder.cu`, `cuda/tests/test_alpha_decoder_fa2.cpp`) | Pure-PTX FP16 `mma.sync.aligned.m16n8k16` Tensor-Core FlashAttention-2 `ad_cross_attn_fa2_sol_kernel<32|64>` (`Br=64xBc=32`, NHWC-direct `uint4` loads/stores with zero transposes, zero `s_qh`/`s_kh`/`s_vht`/`s_attn_s`/`s_attn_p` scratch allocations, single launch for all heads, any `N>=1` including odd `N`, exact scalar fallback for `sm<80`, `hd!=32/64` unchanged); exact **16/16** C ABI exports (**388/388** total `libferrite_dit.so`), dynamic per-call `FDIT_ALPHA_ATTN_LEGACY=1` opt-out; compiled `sm_80`+`sm_120` (exact CMake IEEE flags): **0** warnings, **0 B** spills (**hd=32**: **69 regs** sm_120 / **74 regs** sm_80, **12,800 B** SMEM; **hd=64**: **101 regs** sm_120 / **103 regs** sm_80, **18,944 B** SMEM) |

Final state: Public C ABI unchanged by this wave — exact **16/16** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2, exact CMake IEEE flags) verification: `test_alpha_decoder_fa2` PASS (**0 failures** — `hd=32/64` x `13x17/32x32` alpha cos=**0.99999913–0.99999931**, `max_abs=4.05e-3–6.48e-3`, score_cos=**0.99999560–0.99999656**; **0 B** VRAM leak x3; **0-bit-diff** determinism; `hd=16` fallback clean; E2E ABBA `N0=225` **4.465 -> 4.380 ms = 1.019×**, `N0=1024 hd=32` **15.294 -> 15.152 ms = 1.009×**, `N0=4096` **60.177 -> 58.836 ms = 1.023×** E2E); golden `test_alpha_matting` **157/157** PASS (SoL & LEGACY=1).

---

## Wave FD-W32a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `96bf5e6`)

SeedVR2 color_fix Speed-of-Light Fused 2D SMEM Wavelet, 3-Thread AdaIN & GPU LAB Histogram Match (internal SoL kernels: WAVELET linearity identity `content-F(content)+F(style)=content+F(style-content)` with hoisted uninitialized host diff staging + fused 2D SMEM a-trous `svr2_wavelet_2d_sol_kernel`; ADAIN exception-safe 3-thread CPU `run_adain_cpu_sol`; LAB pooled GPU sRGB<->D65 CIELAB kernels `svr2_rgb01_to_lab_sol_kernel` / `svr2_lab_to_rgb01_sol_kernel` + concurrent `std::thread` quantile histogram match; exact **16/16** C ABI exports, dynamic per-call `FDIT_SVR2_COLORFIX_LEGACY=1` opt-out) — verified with golden `test_seedvr2 --unit` PASS (SoL & LEGACY=1) + `test_seedvr2_colorfix_sol` **86/86** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W32a (`96bf5e6`) | SeedVR2 color_fix Speed-of-Light Fused 2D SMEM Wavelet, 3-Thread AdaIN & GPU LAB Histogram Match (`cuda/src/fdit_seedvr2.cu`, `cuda/tests/test_seedvr2_colorfix_sol.cpp`) | WAVELET: linearity identity `content-F(content)+F(style)=content+F(style-content)` with hoisted uninitialized host diff staging (**-33%** PCIe, **-50%** VRAM via single 2-buffer pool `[d_a|d_b]`) + fused 2D SMEM a-trous `svr2_wavelet_2d_sol_kernel` (**5** launches vs **21** legacy; **32 regs** sm_80 / **38 regs** sm_120, **15,360 B** SMEM, **0 B** spills); ADAIN: exception-safe 3-thread CPU `run_adain_cpu_sol` (exact two-pass FP64 mean + `sum((x-cm)^2)` + NaN/Inf/`3e38f` sanitize -> **0-ULP** bit-exact, **0 B** VRAM, **0** PCIe); LAB: SoL wavelet + pooled GPU sRGB<->D65 CIELAB kernels (`svr2_rgb01_to_lab_sol_kernel` **22/23 regs**, `svr2_lab_to_rgb01_sol_kernel` **20/22 regs**, **0 B** spills) + exception-safe concurrent `std::thread` quantile histogram match on a/b(+L); dynamic per-call `FDIT_SVR2_COLORFIX_LEGACY=1` opt-out; **0** warnings, **0 B** spills on BOTH `sm_80` and `sm_120`, exact **16/16** exports (**388/388** total `libferrite_dit.so`) |

Final state: Public C ABI unchanged by this wave — exact **16/16** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: `test_seedvr2_colorfix_sol` **86/86** PASS (**0 B** VRAM leak x3; 4MP `2048x2048` ABBA WAVELET **24.852 -> 23.914 ms = 1.039×**, ADAIN **22.171 -> 12.484 ms = 1.776×**, LAB **701.773 -> 217.401 ms = 3.228×**); golden `test_seedvr2 --unit` PASS (`fails=0`, in-place bit-exact=**1**, leaks=`[0,0,0]` B, SoL & LEGACY=1).

---

## Wave FD-W31v Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `c1c6591`)

Qwen3-VL Text Encoder Pure-PTX BF16 Tensor-Core GEMM + FlashAttention-2 (internal static `__global__` SoL kernels: pure-PTX BF16 `mma.sync.aligned.m16n8k16` GEMM `qv_gemm_bf16_64x128_sol_kernel` + small-M `qv_gemm_bf16_16x128_sol_kernel`, and FlashAttention-2 `qv_attn_fa2_sol_kernel` for both `D=128` LLM GQA and `D=72` ViT bidirectional attention; exact **5/5** C ABI exports, dynamic per-call `FDIT_QWEN3VL_TE_LEGACY=1` opt-out) — verified with golden `test_qwen3vl_te` PASS (SoL & Legacy) + `test_qwen3vl_te_sol` ALL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31v (`c1c6591`) | Qwen3-VL Text Encoder Pure-PTX BF16 Tensor-Core GEMM + FlashAttention-2 (`cuda/src/fdit_qwen3vl_te.cu`, `cuda/tests/test_qwen3vl_te_sol.cpp`) | Pure-PTX BF16 `mma.sync.aligned.m16n8k16` GEMM `qv_gemm_bf16_64x128_sol_kernel` + small-M `qv_gemm_bf16_16x128_sol_kernel`, and FlashAttention-2 `qv_attn_fa2_sol_kernel` for both `D=128` LLM GQA and `D=72` ViT bidirectional attention; exact **5/5** C ABI exports (**388/388** total `libferrite_dit.so`), dynamic per-call `FDIT_QWEN3VL_TE_LEGACY=1` opt-out; **0 B** spills on BOTH `sm_80` and `sm_120`, `sm<80` scalar fallback |

Final state: Public C ABI unchanged by this wave — exact **5/5** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification with Qwen3-VL-8B INT8-ConvRot: golden `test_qwen3vl_te` PASS (SoL & Legacy); `test_qwen3vl_te_sol` ALL PASS (`text S=16` cos=**0.999947**, `text S=128` cos=**0.999985**, `vision+text keep=0` cos=**0.999958**, `keep=1` 63-layer cos=**0.996893**, **0 B** VRAM leak x3); interleaved ABBA `text S=128` **1981.8 -> 1175.8 ms** (**1.685×**) incl. 8.8 GB H2D streaming, `vision 128x128 + text` **1528.1 -> 1355.5 ms** (**1.127×**), `vision 256x256 + text` **2052.5 -> 1361.1 ms** (**1.508×**; **+5.6 ms** vs **+524.4 ms** legacy).

---

## Wave FD-W31w Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `6eb38dc`)

Qwen-Image-2.1 FunControlNet Pure-PTX TF32 Tensor-Core FlashAttention-2 & Fused Control Path (internal static `__global__` SoL kernels: pure-PTX TF32 `mma.sync.aligned.m16n8k8` FlashAttention-2 `k_attention_tf32_fa2_sol`, TF32 `control_img_in` `k_gemm_bias_tf32_sol` + small-M, 1-pass SMEM LayerNorm+modulate `k_ln_modulate_sol`, and `float4` elementwise `k_swiglu_sol` / `k_gate_tanh_add_sol` / `k_scaled_add_sol`; exact **6/6** C ABI exports, dynamic per-call `FDIT_QWEN21_FUN_CTRL_LEGACY=1` opt-out) — verified with golden `test_qwen21_fun_ctrl` **13,005/13,005** PASS (SoL & Legacy) + `test_qwen21_fun_ctrl_sol` **588/588** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31w (`6eb38dc`) | Qwen-Image-2.1 FunControlNet Pure-PTX TF32 Tensor-Core FlashAttention-2 & Fused Control Path (`cuda/src/fdit_qwen21_fun_ctrl.cu`, `cuda/tests/test_qwen21_fun_ctrl_sol.cpp`) | Pure-PTX TF32 `mma.sync.aligned.m16n8k8` FlashAttention-2 `k_attention_tf32_fa2_sol` (eliminating the 32-head sequential loop & `O(T^2)` `scores_row` DRAM storm), TF32 `control_img_in` (`k_gemm_bias_tf32_sol` + small-M variant), 1-pass SMEM LayerNorm+modulate (`k_ln_modulate_sol`), and `float4` elementwise (`k_swiglu_sol`, `k_gate_tanh_add_sol`, `k_scaled_add_sol`); exact **6/6** C ABI exports (**388/388** total `libferrite_dit.so`), dynamic per-call `FDIT_QWEN21_FUN_CTRL_LEGACY=1` opt-out; **0 B** spills on BOTH `sm_80` and `sm_120`, `sm<80` fallback |

Final state: Public C ABI unchanged by this wave — exact **6/6** C ABI exports, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification with Qwen-Image-2.1 FunControlNet Union INT8-ConvRot: golden `test_qwen21_fun_ctrl` **13,005/13,005** PASS (SoL & Legacy); `test_qwen21_fun_ctrl_sol` **588/588** PASS (single-block cos=**0.9999973–0.9999995**, 16-block cos=**0.9999540–0.9999889**, prefix-mutation invariance 0-bit-diff, **0 B** VRAM leak x3); interleaved ABBA across 16 blocks: `T=256` streaming **567.0 -> 553.3 ms** (**1.025×**), `T=1024` streaming **908.5 -> 701.3 ms** (**1.295×**), `T=1024` resident **379.5 -> 172.5 ms** (**2.200×**), `T=2048` resident **1184.5 -> 449.0 ms** (**2.638×**).

---

## Wave FD-W31t Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `c8a4219`)

Qwen-Image-2.1 64-Ch 16x RGBA WanVAE Pure-PTX TF32 Tensor-Core SGEMM (internal static `__global__` `qv_sgemm_tf32_sol_kernel<opA,opB>` via inline-PTX `cvt.rna.tf32.f32` + `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, 64x128 tile, 256 threads / 8 warps, bank-conflict-free double-buffered `As[2][16][72]` + `Bs[2][16][136]`, safe `Cc==resid` aliasing; exact **5-symbol** C ABI preserved, dynamic per-call `FDIT_QWEN21_VAE_FP32=1` opt-out alongside `FDIT_QWEN21_VAE_LEGACY=1`) — verified with golden `test_qwen21_vae` **5/5** PASS + `test_qwen21_vae_sol` **6/6** PASS under FP32=1 + `test_qwen21_vae_tf32` **6/6** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31t (`c8a4219`) | Qwen-Image-2.1 64-Ch 16x RGBA WanVAE Pure-PTX TF32 Tensor-Core SGEMM (`cuda/src/fdit_qwen21_vae.cu`, `test_qwen21_vae_tf32`) | Internal static `__global__` `qv_sgemm_tf32_sol_kernel<opA,opB>` via inline-PTX `cvt.rna.tf32.f32` + `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (**64x128** tile, **256 threads / 8 warps**, bank-conflict-free double-buffered `As[2][16][72]` + `Bs[2][16][136]`, safe `Cc==resid` aliasing); exact **5-symbol** C ABI preserved, dynamic per-call `FDIT_QWEN21_VAE_FP32=1` opt-out alongside `FDIT_QWEN21_VAE_LEGACY=1`; **0 B** spills on BOTH `sm_80` and `sm_120`, **91 regs** sm_120, `sm<80` fallback |

Final state: Public C ABI unchanged by this wave — exact **5-symbol** C ABI preserved; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: golden `test_qwen21_vae` **5/5** PASS; `test_qwen21_vae_sol` **6/6** PASS under `FDIT_QWEN21_VAE_FP32=1`; `test_qwen21_vae_tf32` **6/6** PASS (**5x** poisoned CUDA Graph **0-ULP**, **3-cycle 0 B** leak); 3-way ABBA vs Legacy / FP32 SoL: untiled 256² enc **67.43 -> 42.40 -> 27.90 ms** (**2.42×** / **1.52×**), dec **265.08 -> 201.32 -> 134.86 ms** (**1.97×** / **1.49×**); untiled 512² enc **206.62 -> 157.33 -> 103.70 ms** (**1.99×** / **1.52×**), dec **959.26 -> 801.79 -> 536.49 ms** (**1.79×** / **1.49×**); tiled 512² enc **466.61 -> 287.88 -> 189.09 ms** (**2.47×** / **1.52×**), dec **1748.90 -> 1280.97 -> 852.03 ms** (**2.05×** / **1.50×**); real 512² checkpoint cos=**0.9999995** (enc) / **0.9999991** (dec), **1.99×** enc / **1.79×** dec.

---

## Wave FD-W31u Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `cbb559d`)

Qwen-Image-2.1 7B DiT Pure-PTX BF16 Tensor-Core FlashAttention-2 (`q21_attn_causal_fa2_sol` & `q21_attn_cachehit_fa2_sol` replacing scalar 1-warp-per-token attention via inline-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, Br=64 4-warp blocks, Bc=32 KV tiles, reused 26 KB SMEM, unified single-loop `[0..prefix_len+Nt)` KV walk with 0-ULP HIT==MISS parity; exact **6-symbol** C ABI preserved, dynamic per-call `FDIT_Q21_DIT_ATTN_LEGACY=1` opt-out) — verified with golden `test_qwen21_dit` ALL PASS (FA2 & Legacy) + `test_qwen21_dit_fa2` ALL PASS on real 7B Base & Turbo checkpoints and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31u (`cbb559d`) | Qwen-Image-2.1 7B DiT Pure-PTX BF16 Tensor-Core FlashAttention-2 (`cuda/src/fdit_qwen21_dit.cu`, `test_qwen21_dit_fa2`) | `q21_attn_causal_fa2_sol` & `q21_attn_cachehit_fa2_sol` replace scalar 1-warp-per-token attention via inline-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (**Br=64** 4-warp blocks, **Bc=32** KV tiles, reused **26 KB** SMEM); unified single-loop `[0..prefix_len+Nt)` KV walk in `q21_attn_cachehit_fa2_sol` matches causal tile boundaries identically for **0.000e+00** (0-ULP) HIT==MISS parity across every `prefix_len`; exact **6-symbol** C ABI preserved, dynamic per-call `FDIT_Q21_DIT_ATTN_LEGACY=1` opt-out; **0 B** spills on BOTH `sm_80` and `sm_120`, **127–136 regs** sm_120, `sm<80` fallback |

Final state: Public C ABI unchanged by this wave — exact **6-symbol** C ABI preserved; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification on real 7B Base & Turbo checkpoints: golden `test_qwen21_dit` ALL PASS (FA2 & Legacy, **0.000e+00** HIT==MISS), `test_qwen21_dit_fa2` ALL PASS Base & Turbo, **0 B** VRAM leak across **3 cycles**; ABBA end-to-end step timing: Base 32x32+512ref+128txt MISS **778.23 -> 221.71 ms** (**3.51×**), HIT **608.78 -> 139.88 ms** (**4.35×**); Base 64x64+256txt MISS **7082.40 -> 757.86 ms** (**9.35×**), HIT **7472.66 -> 727.65 ms** (**10.27×**); Turbo 32x32+512ref+128txt MISS **3.51×** / HIT **4.36×**; Turbo 64x64+256txt MISS **9.32×** / HIT **10.24×**.

---

## Wave FD-W31r Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `21304e4`)

Speed-of-Light Optical V4 Fused 2D H+V SMEM & 144-CTA Privatized Histograms (internal static `__global__` SoL kernels fusing **28** launches -> **14** across all **5** hot stages of `fdit_darkroom_optical_v4_f32`: input & resize Structure Tensor `v4_gderiv_2d_sol_kernel` & `v4_st_eigen_2d_sol_kernel`, `v4_atrous_2d_sol_kernel<1|2|4>`, grid-stride privatized 256-bin SMEM histograms up to **144 CTAs** (`v4_hist_e_flat_sol_kernel` & `v4_hist_mad_q25_sol_kernel`), guided filter `v4_guided_ab_2d_sol_kernel` & `v4_guided_apply_2d_sol_kernel`, RL ratio/update `v4_rl_ratio_2d_sol_kernel` & `v4_rl_update_2d_sol_kernel`; Public C ABI & workspace unchanged) — verified with golden `test_optical_v4` **114/114** PASS (SoL & Legacy) + golden `test_darkroom_fx` PASS + **4,336/4,336** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31r (`21304e4`) | Speed-of-Light Optical V4 Fused 2D H+V SMEM & 144-CTA Privatized Histograms (`cuda/src/fdit_darkroom_fx.cu`, `cuda/tests/test_optical_v4_sol.cpp`) | Internal static `__global__` SoL kernels fusing **28** launches -> **14** across all **5** hot stages of `fdit_darkroom_optical_v4_f32` (~**5 GB/frame** intermediate DRAM eliminated @ 26MP): input & resize Structure Tensor `v4_gderiv_2d_sol_kernel` (**26 regs**, **14.8 KB** SMEM) & `v4_st_eigen_2d_sol_kernel` (**40 regs**, **21.4 KB** SMEM), `v4_atrous_2d_sol_kernel<1|2|4>` (**21 regs**, **5.6–10.5 KB** SMEM), grid-stride privatized 256-bin SMEM histograms up to **144 CTAs** (`v4_hist_e_flat_sol_kernel` & `v4_hist_mad_q25_sol_kernel`, **29–30 regs**), guided filter `v4_guided_ab_2d_sol_kernel` & `v4_guided_apply_2d_sol_kernel` (**40–45 regs**, **17.5 KB** SMEM), RL ratio/update `v4_rl_ratio_2d_sol_kernel` & `v4_rl_update_2d_sol_kernel` (**22–26 regs**, **10.1 KB** SMEM); Public C ABI & workspace unchanged — exact **32** `FDIT_API` exports / **78** total global `T` symbols, **388/388** in rebuilt `libferrite_dit.so`, dynamic per-call `FDIT_OPTICAL_V4_LEGACY=1` opt-out, **0 B** stack/spills on BOTH `sm_80` and `sm_120` (**21–45 regs**), **0 B** VRAM leak |

Final state: Public C ABI & workspace unchanged by this wave — exact **32** `FDIT_API` exports / **78** total global `T` symbols, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: golden `test_optical_v4` **114/114** PASS (SoL & Legacy — `P7 V3+V4.2 1x 6MP`: **10.148 -> 7.877 ms** = **1.29×**, `P7 V4.1 1.4x 12MP->6MP`: **21.477 -> 15.283 ms** = **1.41×**, `P7 V4.2-balanced 1.4x`: **22.145 -> 15.971 ms** = **1.39×**); golden `test_darkroom_fx` PASS; `cuda/tests/test_optical_v4_sol`: **4,336/4,336** PASS (**0 failures** — strict **0.000e+00** / **0-ULP** bit-exact parity, determinism & **5/5** poisoned CUDA Graph replay under `FDIT_SKIN_OFF`, full `FDIT_SKIN_AUTO_WB` parity & **5/5** graph replay PASS, **3-cycle 0 B** VRAM leak); interleaved ABBA (**0 regressions** across all **5** shapes): 1MP **1.230 -> 1.163 ms** (**1.058×**), 4MP **6.950 -> 5.815 ms** (**1.195×**), 4K **14.958 -> 11.826 ms** (**1.265×**), 26MP **47.034 -> 37.330 ms** (**1.260×**), 4K->1080p **12.072 -> 9.622 ms** (**1.255×**).

---

## Wave FD-W31s Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `1b116f5`)

Speed-of-Light Pure-CUDA Qwen-Image-2.1 64-Ch 16x RGBA WanVAE (internal static `__global__` SoL kernels: double-buffered 64x128x16 `LDS.128` FP32 SGEMM `qv_sgemm_64x128_sol_kernel<opA,opB>` + small-tile `qv_sgemm_32x64_sol_kernel`, pixel-coalesced fused RMS+SiLU `qv_rms_sol_kernel<FUSE_SILU>`, coalesced 2D stencil `qv_im2col_3x3_sol_kernel` & `qv_im2col_upnearest_sol_kernel`, warp-shuffle `qv_softmax_rows_sol_kernel`, tile-bounded `qv_blend_accum_sol_kernel` + 2D/float4 utility kernels; Public C ABI unchanged) — verified with golden `test_qwen21_vae` **5/5** suites PASS (SoL & Legacy) + **6/6** SoL suites PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31s (`1b116f5`) | Speed-of-Light Pure-CUDA Qwen-Image-2.1 64-Ch 16x RGBA WanVAE (`cuda/src/fdit_qwen21_vae.cu`, `cuda/tests/test_qwen21_vae_sol.cpp`) | Internal static `__global__` SoL kernels — 16-aligned chunking (`chunk &= ~15u`) + double-buffered 64x128x16 `LDS.128` FP32 SGEMM `qv_sgemm_64x128_sol_kernel<opA,opB>` (**89–93 regs** sm_120, **25.6 KB** SMEM, coalesced float4 + coalesced scalar fallback, fused `+ bias` and `+ resid` epilogue) + small-tile `qv_sgemm_32x64_sol_kernel` (**60–64 regs**); pixel-coalesced `qv_rms_sol_kernel<FUSE_SILU>` (**40 regs**, **0 SMEM** for HW>=512, **32x8** for HW<512, fusing RMS+SiLU across ResBlocks & heads); coalesced 2D stencil `qv_im2col_3x3_sol_kernel` & `qv_im2col_upnearest_sol_kernel` (**34–36 regs**); warp-shuffle `qv_softmax_rows_sol_kernel` (**19 regs**, **1 block/row**); tile-bounded `qv_blend_accum_sol_kernel` (**29 regs**) + 2D/float4 utility kernels; Public C ABI unchanged — exact **5/5** `FDIT_API` / global `T` symbols, **388/388** in rebuilt `libferrite_dit.so`, zero external libraries (cudart only), dynamic per-call `FDIT_QWEN21_VAE_LEGACY=1` opt-out, strict 23-bit IEEE-754 FP32 (no TF32 truncation), **0 B** stack/spills on BOTH `sm_80` and `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **5/5** `FDIT_API` / global `T` symbols, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: golden `test_qwen21_vae` **5/5** suites PASS (SoL & Legacy, incl. real 64-ch BF16 VAE checkpoint); `cuda/tests/test_qwen21_vae_sol`: **6/6** suites PASS (**0 check failures** — parity cos=**1.000000000** across all untiled/tiled/real cases, max_abs **2.38e-7..1.40e-6** synthetic & **5.34e-5** enc / **2.03e-5** dec real checkpoint, **5x** canonical-NaN poisoned CUDA Graph **0-ULP** bit-exact, **3-cycle 0 B** VRAM leak); interleaved ABBA (**0 regressions** across all **8** configs): untiled enc 256x256 **67.477 -> 42.395 ms** (**1.59×**), dec 256x256 **265.179 -> 201.356 ms** (**1.32×**), enc 512x512 **206.800 -> 157.367 ms** (**1.31×**), dec 512x512 **958.546 -> 802.988 ms** (**1.19×**), tiled enc 512x512 **466.657 -> 287.738 ms** (**1.62×**), tiled dec 512x512 **1747.144 -> 1280.776 ms** (**1.36×**), real checkpoint untiled 512x512 enc **207.307 -> 157.349 ms** (**1.32×**), dec **959.930 -> 802.602 ms** (**1.20×**).

---

## Wave FD-W31q Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `16efee4`)

Speed-of-Light Samplers: FC-Edit Chain & Guidance / vel_to_x0 (pure-FP32 `fcedit_prep_sol_kernel`, 4-row shared-trig symmetry-folded `fcedit_row_dct_sol_kernel`, fused coalesced bank-conflict-free tiled `fcedit_col_dct_wiener_idct_sol_kernel<32|16>` with row-warp `__shfl_sync` trig broadcast + overflow-free FP32 log-ratio Wiener + exact FP64 underflow boundary, single-pass FP32 `fcedit_gate_update_sol_kernel` with near-collinear cancellation guard; flat 40-reg `__launch_bounds__(256, 6)` FP32-chunked->FP64 `gd_cfg_zero_reduce1_sol_kernel` & `gd_apg_reduce1_sol_kernel<true>` with NaN-safe `!(fabsf(...) <= 1e16f)` guard and zero `__ldg` on mutable `mom`, 24-reg `gd_apg_apply_sol_kernel<true>` skipping `vu` load when momentum active, and 2-elem `uint32_t` `__bfloat1622float2` BF16 `smp_vel_to_x0_sol_kernel`; Public C ABI unchanged) — verified with all **4** golden suites PASS (SoL & Legacy) + **6,313,700/6,313,700** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31q (`16efee4`) | Speed-of-Light Samplers: FC-Edit Chain & Guidance / vel_to_x0 (`cuda/src/fdit_samplers.cu`, `cuda/tests/test_samplers_sol.cpp`) | Pure-FP32 `fcedit_prep_sol_kernel`, 4-row shared-trig symmetry-folded `fcedit_row_dct_sol_kernel`, fused coalesced bank-conflict-free tiled `fcedit_col_dct_wiener_idct_sol_kernel<32|16>` (row-warp `__shfl_sync` trig broadcast, overflow-free FP32 log-ratio Wiener + exact FP64 underflow boundary), single-pass FP32 `fcedit_gate_update_sol_kernel` (near-collinear cancellation guard); flat 40-reg `__launch_bounds__(256, 6)` FP32-chunked->FP64 `gd_cfg_zero_reduce1_sol_kernel` & `gd_apg_reduce1_sol_kernel<true>` (NaN-safe `!(fabsf(...) <= 1e16f)` guard, zero `__ldg` on mutable `mom`), 24-reg `gd_apg_apply_sol_kernel<true>` (skips `vu` load when momentum active), and 2-elem `uint32_t` `__bfloat1622float2` BF16 `smp_vel_to_x0_sol_kernel`; Public C ABI unchanged — exact **29** `FDIT_API` exports / **55** total global `T` symbols, **388/388** in rebuilt `libferrite_dit.so`, zero ABI or scratch changes, dynamic per-call `FDIT_SAMPLERS_LEGACY=1` opt-out, **0 B** stack/spills on BOTH `sm_80` and `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **29** `FDIT_API` exports / **55** total global `T` symbols, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: all **4** golden suites PASS (SoL & Legacy) — `test_fcedit` **4,216/4,216** (**0.159 vs 0.397 ms** = **2.50×**), `test_samplers` **21,400/21,400**, `test_decflow` **200/200**, `test_e1v2c_lanpaint` **1,032/1,032**; `cuda/tests/test_samplers_sol`: **6,313,700/6,313,700** PASS (CUDA Graph 5x poisoned replay 0-ULP, **0 B** VRAM leak across 3 cycles); interleaved ABBA (0 regressions across all **8** configs): fcedit 16x64x64 **0.3926 -> 0.1586 ms** (**2.476×**), 32x128x128 **2.8119 -> 1.1163 ms** (**2.519×**), 16x256x256 **5.6429 -> 2.3922 ms** (**2.359×**); apg (mom) 16M **1.3375 -> 1.3084 ms** (**1.022×**), apg (no-mom) 16M **1.1015 -> 1.1012 ms** (**1.000×**); cfg_zero* 16M **0.8838 -> 0.8861 ms** (**0.997×**, 361 GB/s roofline); vel_to_x0 BF16 16M **0.4305 -> 0.4255 ms** (**1.012×**), vel_to_x0 FP32 16M **0.5085 -> 0.5086 ms** (**1.000×**, 378 GB/s roofline).

---

## Wave FD-W31p Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `5af4233`)

Speed-of-Light Edit Ops (adds **14** file-scope `static __global__` SoL kernels: vectorized `uint2`->`float4` FP16<->FP32 RGB bridge & MUFU sRGB EOTF/OETF + strict 0-ULP `mask<=0` lock finalize, parallel-weight SMEM-tiled separable mask dilate/Gauss & outpaint blur, fused single-pass SMEM 5-tap Burt-Adelson pyramid downsample & SMEM-cached collapse step, fused 3-step SMEM ping-pong JFA, packed checkerboard multigrid RBGS + warp-shuffle MUFU Halley OKLab, channel-specialized register-accumulating crop/resize; Public C ABI unchanged) — verified with **68/68** golden PASS (SoL & legacy) + **517/517** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31p (`5af4233`) | Speed-of-Light Edit Ops (`cuda/src/fdit_edit_ops.cu`, `cuda/tests/test_edit_ops_sol.cpp`) | Adds **14** file-scope `static __global__` SoL kernels with Public C ABI unchanged — exact **12/12** `FDIT_API` / **94** total global `T` symbols, **388/388** in rebuilt `libferrite_dit.so`, dynamic per-call `FDIT_EDIT_OPS_LEGACY=1` opt-out: vectorized `uint2`->`float4` FP16<->FP32 RGB bridge & MUFU sRGB EOTF/OETF + strict 0-ULP `mask<=0` lock finalize (non-restrict in-place safe); parallel-weight SMEM-tiled separable mask dilate/Gauss & outpaint blur; fused single-pass SMEM 5-tap Burt-Adelson pyramid downsample (RGB + zero-anchored mask, zero `tmp_r0` DRAM traffic) & SMEM-cached collapse step; fused 3-step SMEM ping-pong JFA (`step=4,2,1` -> 1 launch, OOB-guarded 0-ULP exact); packed checkerboard 100%-active multigrid RBGS + warp-shuffle MUFU Halley OKLab; channel-specialized register-accumulating crop/resize (`ch=1,3,4`); **0 B** stack/spills on BOTH `sm_80` and `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **12/12** `FDIT_API` / **94** total global `T` symbols, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti 16GB (`sm_120`, CUDA 13.2) verification: golden `test_e1_v2_edit` **68/68** PASS (SoL & legacy); `cuda/tests/test_edit_ops_sol`: **517/517** PASS (CUDA Graph 5x poisoned replay 0-ULP, **0 B** VRAM leak); interleaved ABBA (0 regressions across all **11** configs): `feather(16,32)` 4K **3.509 -> 1.793 ms** (**1.957×**), 26MP (`6240x4160`) **10.275 -> 5.249 ms** (**1.957×**); `laplacian6` 2K **4.422 -> 3.683 ms** (**1.201×**), 4K **10.364 -> 8.822 ms** (**1.175×**); `compose_MultiBand` 4K **16.945 -> 15.207 ms** (**1.114×**), 2K **7.116 -> 6.477 ms** (**1.099×**); `compose_Poisson` 2K **6.885 -> 6.236 ms** (**1.104×**), 4K **16.392 -> 15.749 ms** (**1.041×**); `outpaint MIRROR_BLUR` **0.674 -> 0.612 ms** (**1.102×**); `outpaint HARMONIC` **1.625 -> 1.523 ms** (**1.067×**); `crop_resize` 4K->1K `ch=3` **0.145 -> 0.134 ms** (**1.084×**).

---

## Wave FD-W31o Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `03d98d8`)

Speed-of-Light Optical Latents Guided Upsample & Vectorized Fuse/x0_hat (fuses the 15-launch ConceptAttention guided filter upsample into **4** pure-FP32 SoL kernels with zero device FP64 bypassing Blackwell 1/64-rate FP64 + O(1)-per-pixel running-sum vertical strips with exact hostile-value fallback + host-adaptive `strip_h` + `blockDim(64,1)` for full SM saturation across **512..4K**, plus aligned `float4`/`uint2` vectorized kernels for `fdit_concept_fuse_face_masks_f32` and `fdit_fk_x0_hat_f32` (FP32 + BF16), Public C ABI unchanged) — verified with **1,120/1,120** golden PASS (SoL & legacy) + **649/649** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31o (`03d98d8`) | Speed-of-Light Optical Latents Guided Upsample & Vectorized Fuse/x0_hat (`cuda/src/fdit_optical_latents.cu`, `cuda/tests/test_optical_latents_sol.cpp`) | Fuses the 15-launch ConceptAttention guided filter upsample into **4** pure-FP32 SoL kernels (`guided_prep_h4_sol_kernel`, `guided_v4_ab_sol_kernel`, `guided_h2_ab_sol_kernel`, `guided_v2_apply_sol_kernel`) with zero device FP64 (bypassing Blackwell 1/64-rate FP64) + O(1)-per-pixel running-sum vertical strips with exact hostile-value fallback + host-adaptive `strip_h` (**32** for `out_h<=1024 && rad<=24`, **128** otherwise) + `blockDim(64,1)` for full SM saturation across **512..4K**, plus aligned `float4`/`uint2` vectorized kernels for `fdit_concept_fuse_face_masks_f32` and `fdit_fk_x0_hat_f32` (FP32 + BF16); Public C ABI unchanged — exact **12/12** `FDIT_API` / **55** total global `T` symbols, **388/388** in rebuilt `libferrite_dit.so`, dynamic per-call `FDIT_OPTICAL_LATENTS_LEGACY=1` opt-out, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **12/12** `FDIT_API` / **55** total global `T` symbols, **388/388** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden `test_optical_latents` **1,120/1,120** PASS (SoL & legacy), graph(accum+guided512) **0.135 -> 0.102 ms** (**1.32×**); `cuda/tests/test_optical_latents_sol`: **649/649** PASS (0-ULP fuse & x0_hat, CUDA Graph 5x poisoned replay, **0 B** VRAM leak); interleaved ABBA: guided 2048x2048 r=64 **5.787 -> 1.180 ms** (**4.905×**), r=32 **3.347 -> 1.276 ms** (**2.623×**), r=16 **2.171 -> 1.204 ms** (**1.803×**); 4096x2160 r=32 **7.248 -> 2.848 ms** (**2.545×**), r=16 **4.811 -> 2.695 ms** (**1.785×**); fuse 26MP **1.582 -> 1.577 ms** (**1.003×**); x0_hat FP32 16M **0.508 -> 0.504 ms** (**1.009×**); x0_hat BF16 16M **0.429 -> 0.425 ms** (**1.011×**).

---

## Wave FD-W31m Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `4b54cf9`)

Speed-of-Light Tile-Culled Host-Precomputed ROI Chain Lock & Protect Mask (host-precomputed `ShapePackSoL` + 2D `uint16_t tile_mask` shape culling + union-bbox sub-rect launch for `dst==comp` no-mask + zero-read/write skip on `!keep` + 4-px/thread aligned `float4` protect mask + Cody-Waite quadrant-folded Horner legacy sin/cos eliminating the `sm_80` **32 B** trig stack frame, Public C ABI unchanged) — verified with **76/76** golden PASS (SoL & legacy) + **434/434** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31m (`4b54cf9`) | Speed-of-Light Tile-Culled Host-Precomputed ROI Chain Lock & Protect Mask (`cuda/src/fdit_roi_chain_lock.cu`, `cuda/tests/test_roi_chain_lock_sol.cpp`) | Host-precomputed `ShapePackSoL` + 2D `uint16_t tile_mask` shape culling + union-bbox sub-rect launch for `dst==comp` no-mask + zero-read/write skip on `!keep` + 4-px/thread aligned `float4` protect mask + Cody-Waite quadrant-folded Horner legacy sin/cos (eliminating `sm_80` **32 B** trig stack frame), plus latent fixes (`restore_f32` `img_bytes = total_pixels * 3u * sizeof(float)` overlap check, non-restrict aliased pointers, `size_t` RGB indexing); Public C ABI unchanged — exact **3/3** `FDIT_API` exports, dynamic per-call `FDIT_ROI_CHAIN_LOCK_LEGACY=1` opt-out, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **3/3** `FDIT_API` exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden `test_roi_chain_lock` **76/76** PASS (SoL & legacy); `cuda/tests/test_roi_chain_lock_sol`: **434/434** PASS (CUDA Graph 5x poisoned replay 0-ULP, **0 B** VRAM leak); interleaved ABBA @ 26MP: protect_mask 8 portraits **1.670 -> 0.239 ms** (**6.98×**), 16 full-frame ellipses **4.051 -> 0.661 ms** (**6.13×**), restore_f32 in-place **1.633 -> 0.267 ms** (**6.13×**), restore_u8 in-place **1.254 -> 0.248 ms** (**5.06×**), restore_u8 in-place + 5% mask **2.974 -> 0.794 ms** (**3.74×**), restore_u8 OOP **1.157 -> 0.630 ms** (**1.84×**).

---

## Wave FD-W31n Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `4024fe8`)

Speed-of-Light Separable-SMEM + Warp-Tiled + Compact-IRLS Optical Fingerprint (2-pass separable G1/D1 SMEM with symmetry folding + MUFU split-exponent sRGB + warp-per-cell 19x19 cooperative load + single-load R+B CA bilinear sampling + single-pass compacted SMEM IRLS + fixed-stride double-buffered multi-value reductions + 1-eval/iter golden-section + 2D 4-px/thread aligned `float4` signed-CoC writer, Public C ABI unchanged) — verified with **300/300** SoL PASS + golden PASS (SoL & legacy) and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31n (`4024fe8`) | Speed-of-Light Separable-SMEM + Warp-Tiled + Compact-IRLS Optical Fingerprint (`cuda/src/fdit_optical_fingerprint.cu`, `cuda/tests/test_optical_fingerprint_sol.cpp`) | 2-pass separable G1/D1 SMEM (**10,832 B**) with symmetry folding + MUFU split-exponent sRGB + warp-per-cell 19x19 cooperative load (**12,160 B sY**) + single-load R+B CA bilinear sampling + single-pass compacted SMEM IRLS (**47,440 B**) + fixed-stride double-buffered multi-value reductions (1 barrier/iter vs 33) + 1-eval/iter golden-section (18 vs 48 calls) + 2D 4-px/thread aligned `float4` signed-CoC writer; Public C ABI unchanged — exact **2/2** `FDIT_API` exports, dynamic per-call `FDIT_OPTICAL_FINGERPRINT_LEGACY=1` opt-out, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **2/2** `FDIT_API` exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden `test_optical_fingerprint` PASS (SoL & legacy); `cuda/tests/test_optical_fingerprint_sol`: **300/300** PASS (CUDA Graph 5x poisoned replay 0-ULP, **0 B** VRAM leak); interleaved ABBA @ 26MP (geomean **1.646×**): sRGB result-only **3.157 -> 1.680 ms** (**1.879×**), sRGB+CoC **3.729 -> 2.181 ms** (**1.710×**), linear result-only **2.376 -> 1.512 ms** (**1.571×**), linear+CoC **2.925 -> 2.010 ms** (**1.455×**).

---

## Wave FD-W31l Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `0d4121b`)

Speed-of-Light FP32-Chunked + MUFU + 512-CTA Vision Metrics (FP32-chunked 64-px -> FP64 flush bypassing the 1/64-rate Blackwell FP64 pipe + FP64 skin-hue `rsqrt` preserving < **1e-3** deg constant-hue circular-spread golden precision + MUFU EOTF/OETF/cbrt across **8** template specializations with a **512**-CTA cap, exact ABI preserved) — verified with **1,883/1,883** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31l (`0d4121b`) | Speed-of-Light FP32-Chunked + MUFU + 512-CTA Vision Metrics (`cuda/src/fdit_vision_metrics.cu`, `cuda/tests/test_vision_metrics_sol.cpp`) | FP32-chunked 64-px -> FP64 flush + FP64 skin-hue `rsqrt` (< **1e-3** deg constant-hue circular-spread golden precision) + MUFU EOTF/OETF/cbrt, **8** template specializations, **512**-CTA cap; exact ABI preserved — exact **2/2** exports (**388/388** in rebuilt `libferrite_dit.so`), dynamic per-call `FDIT_VISION_METRICS_LEGACY=1` opt-out, **0 B** stack/spills across all **8** templates on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **2/2** exports (**388/388** dynamic exports in rebuilt `libferrite_dit.so`); live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS SoL (**2.274 ms**) & legacy (**3.585 ms**); `cuda/tests/test_vision_metrics_sol`: **1,883/1,883** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): sRGB masked **10.104 -> 5.195 ms** (**1.94×**), sRGB nomask **3.589 -> 2.276 ms** (**1.58×**), linear nomask **7.094 -> 4.437 ms** (**1.60×**), linear masked **10.921 -> 9.143 ms** (**1.19×**).

---

## Wave FD-W31k Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `1a73ea4`)

Speed-of-Light MUFU + Mask-First + D2D Dodge/Burn (MUFU split-exponent sRGB + Halley cbrt + Horner/FMA gamut bisection + mask-first early bypass + host D2D zero-effect fast path guarded for in-place, exact ABI preserved) — verified with full SoL + golden PASS (SoL & legacy) and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31k (`1a73ea4`) | Speed-of-Light MUFU + Mask-First + D2D Dodge/Burn (`cuda/src/fdit_dodge_burn.cu`, `cuda/tests/test_dodge_burn_sol.cpp`) | MUFU split-exponent sRGB + Halley cbrt + Horner/FMA gamut bisection + mask-first early bypass + host D2D zero-effect fast path (guarded for in-place); exact ABI preserved — exact **2/2** exports, dynamic per-call `FDIT_DODGE_BURN_LEGACY=1` opt-out, **28–29 regs** sm_120, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **2/2** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: full SoL + golden PASS (SoL & legacy); interleaved ABBA @ `6240x4160` (26MP): sparse_15_ip **1.406 -> 0.903 ms** (**1.56×**), dense_srgb_oop **3.494 -> 2.689 ms** (**1.30×**), opacity0_d2d **2.132 -> 1.620 ms** (**1.32×**).

---

## Wave FD-W31i Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `d1f04fc`)

Speed-of-Light Constant-Anchor Trig + MUFU 3D Halo Renderer (`__constant__` Q1 **17**-anchor cos/sin tables eliminating **17** per-pixel `sincosf` calls + fallback endpoint trig + host-precomputed `Halo3DKParamsSoL` + **8**-way templated `halo3d_roi_kernel_sol<kLinear, kHasDepth, kHasOcc>` with MUFU `__expf`/`__logf`/`__sincosf` + `__ldg` + vectorized 128-bit `uint4` kernel-only `halo3d_copy_kernel_sol`, exact ABI preserved) — verified with **524/524** SoL PASS + golden **170/170** PASS (SoL & legacy) and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31i (`d1f04fc`) | Speed-of-Light Constant-Anchor Trig + MUFU 3D Halo Renderer (`cuda/src/fdit_halo_3d.cu`, `cuda/tests/test_halo_3d_sol.cpp`) | `__constant__` Q1 **17**-anchor cos/sin tables eliminating **17** per-pixel `sincosf` calls + fallback endpoint trig + host-precomputed `Halo3DKParamsSoL` + **8**-way templated `halo3d_roi_kernel_sol<kLinear, kHasDepth, kHasOcc>` with MUFU `__expf`/`__logf`/`__sincosf` + `__ldg` + vectorized 128-bit `uint4` kernel-only `halo3d_copy_kernel_sol`; exact ABI preserved — exact **3/3** exports, dynamic per-call `FDIT_HALO_3D_LEGACY=1` opt-out, eliminated the **32 B** stack frame: **0 B** stack/spills on `sm_80` (**42–43 regs** vs 56) & `sm_120` (**45 regs** vs 56), **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS **170/170** (SoL & legacy); `cuda/tests/test_halo_3d_sol`: **524/524** SoL PASS; CUDA Graph PASS; interleaved ABBA @ `6240x4160` (26MP): golden portrait **0.384 -> 0.246 ms** (**1.56×**), in-place render-dominant **0.843 -> 0.601 ms** (**1.40×**), full-frame portrait ROI **4.691 -> 3.765 ms** (**1.25×**), large ROI OOP **2.238 ms** (**1.11×**) / OOP copy **1.651 ms** (**1.02×**).

---

## Wave FD-W31j Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `61be711`)

Speed-of-Light Mode-Specialized MUFU Layer Compositor (`fdit_layer_composite_sol_kernel<kMode, kLinear>` + dedicated `opacity==0` sanitize kernel reading ONLY `base_rgb`; sparse-mask & Blend-If early bypass before reading `top_rgb`, host-precomputed Blend-If flags/inv widths, MUFU sRGB + Halley cbrt + partial OKLab rows (L-only/AB-only), fail-closed sanitization preserved, exact ABI preserved) — verified with **7,131/7,131** SoL PASS + golden **268/268** PASS (SoL & legacy) and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31j (`61be711`) | Speed-of-Light Mode-Specialized MUFU Layer Compositor (`cuda/src/fdit_layer_stack.cu`, `cuda/tests/test_layer_stack_sol.cpp`) | `fdit_layer_composite_sol_kernel<kMode, kLinear>` + dedicated `opacity==0` sanitize kernel reading ONLY `base_rgb`; sparse-mask & Blend-If early bypass before reading `top_rgb`, host-precomputed Blend-If flags/inv widths, MUFU sRGB + Halley cbrt + partial OKLab rows (L-only/AB-only), fail-closed sanitization preserved; exact ABI preserved — exact **2/2** exports, dynamic per-call `FDIT_LAYER_STACK_LEGACY=1` opt-out, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **2/2** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS **268/268** (SoL & legacy); `cuda/tests/test_layer_stack_sol`: **7,131/7,131** SoL PASS; CUDA Graph PASS; interleaved ABBA @ `6240x4160` (26MP): NORMAL/OVERLAY/LUMINOSITY/COLOR **2.347 ms** (**398 GB/s** roofline), sparse-mask 10% LUMINOSITY **2.677 -> 1.997 ms** (**1.34×**), opacity==0 sanitize **2.403 -> 1.613 ms** (**1.49×**).

---

## Wave FD-W31h Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `41516a6`)

Speed-of-Light FP32-Chunked Key-Light Fit & MUFU Normal Masks (`fdit_fit_key_light_sol_kernel` with 12 symmetric FP32 accumulators flushed to FP64 every 64 valid px + MUFU split-exponent sRGB + `rsqrtf` + warp-shuffle into **960 B** SMEM down from **30,720 B** = **-96.9%** + 256-CTA cap; `fdit_light_masks_sol_kernel` with `rsqrtf` + fused MUFU `__powf` + `mask_gamma==1` skip + per-output NULL skip, **28 regs** sm_120 down from 38 = **-26%**; exact ABI preserved) — verified with **2,136/2,136** SoL PASS + golden PASS (SoL & legacy) and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31h (`41516a6`) | Speed-of-Light FP32-Chunked Key-Light Fit & MUFU Normal Masks (`cuda/src/fdit_normal_masks.cu`, `cuda/tests/test_normal_masks_sol.cpp`) | `fdit_fit_key_light_sol_kernel` (12 symmetric FP32 accumulators flushed to FP64 every 64 valid px, MUFU split-exponent sRGB, `rsqrtf`, warp-shuffle into **960 B** SMEM down from **30,720 B** = **-96.9%**, 256-CTA cap) + `fdit_light_masks_sol_kernel` (`rsqrtf`, fused MUFU `__powf`, `mask_gamma==1` skip, per-output NULL skip, **28 regs** sm_120 down from 38 = **-26%**); exact ABI preserved — exact **3/3** exports, dynamic per-call `FDIT_NORMAL_MASKS_LEGACY=1` opt-out, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS (SoL & legacy); `cuda/tests/test_normal_masks_sol`: **2,136/2,136** SoL PASS; CUDA Graph PASS; interleaved ABBA @ `6240x4160` (26MP): fit_key_light linear nomask **3.309 -> 1.592 ms** (**2.08×**, ~**391 GB/s**), light_masks all-4 **2.162 ms** / single **1.025 ms** (**100%** GDDR7 roofline).

---

## Wave FD-W31g Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `a6590ef`)

Speed-of-Light MUFU + Host-Folded Mask Bank (SoL twins for all **4** mask-bank kernels — `__expf`/`__logf`/`__powf`/`rsqrtf` + Halley cbrt + Horner/FMA gamut bisection, host-folded constants, guarded `opacity<=0` D2D fast path, 0-ULP in-place passthrough store skip, exact ABI preserved) — verified with **909/909** PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31g (`a6590ef`) | Speed-of-Light MUFU + Host-Folded Mask Bank (`cuda/src/fdit_mask_bank.cu`, `cuda/tests/test_mask_bank_sol.cpp`) | SoL twins for all **4** mask-bank kernels (`__expf`/`__logf`/`__powf`/`rsqrtf` + Halley cbrt + Horner/FMA gamut bisection, host-folded constants, guarded `opacity<=0` D2D fast path, 0-ULP in-place passthrough store skip); exact ABI preserved — exact **5/5** exports, dynamic per-call `FDIT_MASK_BANK_LEGACY=1` rollback, **12–25 regs** sm_120, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **5/5** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **909/909** PASS; CUDA Graph replay PASS; interleaved ABBA @ `6240x4160` (26MP): luma_mask **1.340 -> 1.026 ms** (**1.305×**), color_qualifier **1.173 -> 1.027 ms** (**1.141×**), mask_algebra **0.782 -> 0.783 ms** (**399 GB/s** roofline), masked_grade **1.994 -> 1.616 ms** (**1.234×**).

---

## Wave FD-W31f Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `c4ec760`)

Pure-CUDA Exact IEEE-754 uint8<->float32 Bridge (**3** zero-workspace CUDA-Graph-safe `FDIT_API` exports added across `cuda/include/fdit_u8_f32_bridge.h` + `cuda/src/fdit_u8_f32_bridge.cu` + `cuda/tests/test_u8_f32_bridge.cpp`, `CMakeLists.txt`, `scripts/build_windows.ps1` ExpectedExports=388, `studio/crates/ferrite-studio-core/src/ffi.rs` + `tests/w2_full_ffi_parity.rs`) — verified with **388/388** live Rust dlsym FFI parity PASS and **0 B** VRAM leak x3:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31f (`c4ec760`) | Pure-CUDA Exact IEEE-754 uint8<->float32 Bridge (`cuda/include/fdit_u8_f32_bridge.h`, `cuda/src/fdit_u8_f32_bridge.cu`, `cuda/tests/test_u8_f32_bridge.cpp`) | Adds **3** zero-workspace CUDA-Graph-safe `FDIT_API` exports (**385 -> 388** across 56 public headers / 64 pure-CUDA/C++ sources): `fdit_u8_to_f32_div255` (256-entry `__shared__` `__fdiv_rn` LUT, **0**-bit-diff vs IEEE u/255 for all 256 bytes, vectorized uchar4->float4, **15 regs** sm_120, **1.085 ms** / **359.0 GB/s** @ 26MP RGB), `fdit_f32_to_u8_rint_clip` (round-half-to-even `rintf(f*255)` clamp [0,255], NaN->0, -Inf->0, +Inf->255, **14 regs** sm_120, **0.968 ms** / **402.3 GB/s** @ 26MP RGB), `fdit_u8_mask_gt0_to_f32` ((u>0)?1.0f:0.0f, **14 regs** sm_120, **0.351 ms** / **369.3 GB/s** @ 26MP mask); strict C11 header clean — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak x3 |

Final state: Public C ABI extended by this wave to **388/388** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: CUDA Graph x5 poisoned replays PASS; `cuda/tests/test_u8_f32_bridge`: ALL PASS; **388/388** live Rust dlsym parity PASS.

---

## Wave FD-W31e Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `8db62a9`)

Speed-of-Light Shared Tetrahedral Simplex Spatial LUT (shared pre-scaled tetrahedral simplex across unrolled K=1..4 LUTs + single-read masks + `__ldg` + 3-op MUFU `__powf` + non-restrict in-place + host zero-effect D2D fast path, exact ABI preserved) — verified with **576/576** combos **0 fails** and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31e (`8db62a9`) | Speed-of-Light Shared Tetrahedral Simplex Spatial LUT (`cuda/src/fdit_spatial_lut.cu`, `cuda/tests/test_spatial_lut_sol.cpp`) | Shared pre-scaled tetrahedral simplex across unrolled K=1..4 LUTs + single-read masks + `__ldg` + 3-op MUFU `__powf` + non-restrict in-place + host zero-effect D2D fast path; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_spatial_lut_sol`: **576/576** combos **0 fails** (worst **1.37e-6** leg / **1.55e-6** vs FP64 ref); golden **3.026 -> 2.818 ms** (**1.074×**); interleaved ABBA @ `6240x4160` (26MP): K=4 **1.05×**, K=1 **1.01×**.

---

## Wave FD-W31d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `1ed2c79`)

Speed-of-Light Cached CIE CMF Table MUFU White Balance (cached 471-sample host CIE CMF / lam^-5 table eliminating **8,478** host transcendentals per call + **23–28 reg** (**-42%**) MUFU `__expf`/`__logf` + `__fdividef` kernel, exact ABI preserved) — verified with **1,162/1,162** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31d (`1ed2c79`) | Speed-of-Light Cached CIE CMF Table MUFU White Balance (`cuda/src/fdit_white_balance.cu`, `cuda/tests/test_white_balance_sol.cpp`) | Cached 471-sample host CIE CMF / lam^-5 table eliminating **8,478** host transcendentals per call + **23–28 reg** (**-42%**) MUFU `__expf`/`__logf` + `__fdividef` kernel; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_white_balance_sol`: **1,162/1,162** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): **4/4** win at **100%** GDDR7 roofline (**1.609–1.867 ms**).

---

## Wave FD-W31c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `92c28d5`)

Speed-of-Light Split Composed-SMEM RGB + MUFU Chroma Tone Curve (split **12 KiB** composed-SMEM RGB vec kernel (**0** `powf`) + **4 KiB** MUFU `__powf` chroma kernel + host D2D fast path, exact ABI preserved) — verified with **28,957/28,957** SoL + **178/178** golden PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31c (`92c28d5`) | Speed-of-Light Split Composed-SMEM RGB + MUFU Chroma Tone Curve (`cuda/src/fdit_tone_curve.cu`, `cuda/tests/test_tone_curve_sol.cpp`) | Split **12 KiB** composed-SMEM RGB vec kernel (**0** `powf`) + **4 KiB** MUFU `__powf` chroma kernel + host D2D fast path; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS **178/178**; `cuda/tests/test_tone_curve_sol`: **28,957/28,957** SoL PASS (**1.630 vs 1.780 ms** = **1.092×**); interleaved ABBA @ `6240x4160` (26MP): **1.03×–1.07×** (**99%** GDDR7 roofline).

---

## Wave FD-W31b Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `deedf3e`)

Speed-of-Light 4 KiB Interleaved Float4 SMEM LUT HSL Selective (**4 KiB** interleaved `float4` SMEM LUT + 1024-block grid-stride eliminating cmem warp replay, exact ABI preserved) — verified with **428/428** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31b (`deedf3e`) | Speed-of-Light 4 KiB Interleaved Float4 SMEM LUT HSL Selective (`cuda/src/fdit_hsl_selective.cu`, `cuda/tests/test_hsl_selective_sol.cpp`) | **4 KiB** interleaved `float4` SMEM LUT + 1024-block grid-stride eliminating cmem warp replay (**30–34 regs** sm_120); exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_hsl_selective_sol`: **428/428** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): moderate sRGB **8.032 -> 2.616 ms** (**3.070×**), hue sRGB **7.351 -> 2.844 ms** (**2.584×**), extreme **4.102 -> 2.900 ms** (**1.414×**).

---

## Wave FD-W31a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `9c1e7f3`)

Speed-of-Light Full-Occupancy SFU + Halley + Horner Gamut Highlight Recovery (1-px/thread full occupancy, SFU + Halley OKLab, Horner gamut probes, host D2D fast path, exact ABI preserved) — verified with **442/442** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W31a (`9c1e7f3`) | Speed-of-Light Full-Occupancy SFU + Halley + Horner Gamut Highlight Recovery (`cuda/src/fdit_highlight_recovery.cu`, `cuda/tests/test_highlight_recovery_sol.cpp`) | 1-px/thread full occupancy (**32/27 regs** sm_80/sm_120), SFU + Halley OKLab, Horner gamut probes, host D2D fast path; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_highlight_recovery_sol`: **442/442** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): **1.23×–1.36×** speedup (**3.599 -> 2.661 ms**, **2.499 -> 2.034 ms**).

---

## Wave FD-W30z Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `580ab37`)

Speed-of-Light 9,476 B L-Only SMEM + Norelief Flat Crystal Grade (32x16 **9,476 B** L-only SMEM + `sSpat[17]` + dedicated norelief flat kernel + early protect skip + MUFU `__expf`/`__logf` + Horner, exact ABI preserved) — verified with **414/414** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30z (`580ab37`) | Speed-of-Light 9,476 B L-Only SMEM + Norelief Flat Crystal Grade (`cuda/src/fdit_crystal_grade.cu`, `cuda/tests/test_crystal_grade_sol.cpp`) | 32x16 **9,476 B** L-only SMEM + `sSpat[17]` + dedicated norelief flat kernel + early protect skip + MUFU `__expf`/`__logf` + Horner (**34/40 regs** sm_120); exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_crystal_grade_sol`: **414/414** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): relief=0 flat **9.680 -> 2.801 ms** (**3.456×**), protect-50% **9.712 -> 4.781 ms** (**2.031×**), r=4 **9.635 -> 7.418 ms** (**1.299×**), r=8 **19.538 -> 15.234 ms** (**1.283×**).

---

## Wave FD-W30y Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `ff59e83`)

Speed-of-Light Two-Tier Early Sparse Bypass Dodge/Burn V2 (2-tier early sparse bypass skipping skin/guard/metal loads when `dev==bev==0 && k_toe<=0`, exact ABI preserved) — verified with **496/496** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30y (`ff59e83`) | Speed-of-Light Two-Tier Early Sparse Bypass Dodge/Burn V2 (`cuda/src/fdit_dodge_burn_v2.cu`, `cuda/tests/test_dodge_burn_v2_sol.cpp`) | 2-tier early sparse bypass skipping skin/guard/metal loads when `dev==bev==0 && k_toe<=0` (**31/30 regs** sm_80/sm_120); exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_dodge_burn_v2_sol`: **496/496** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): sparse bypass **2.956 -> 2.359 ms** (**1.253×**), default masked **3.341 -> 3.138 ms** (**1.065×**), nomask **1.613 ms** (at the **1.611 ms** D2D roofline).

---

## Wave FD-W30x Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `5535886`)

Speed-of-Light Full-Occupancy SFU + Halley + Horner Editorial Grade (1-px/thread full occupancy, SFU + Halley OKLab + Horner gamut probes, exact ABI preserved) — verified with **411/411** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30x (`5535886`) | Speed-of-Light Full-Occupancy SFU + Halley + Horner Editorial Grade (`cuda/src/fdit_editorial_grade.cu`, `cuda/tests/test_editorial_grade_sol.cpp`) | 1-px/thread full occupancy (**26/28 regs** sm_80/sm_120), SFU + Halley OKLab + Horner gamut probes; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS; `cuda/tests/test_editorial_grade_sol`: **411/411** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): **1.45×–1.56×** speedup (**3.739 -> 2.403 ms**).

---

## Wave FD-W30w Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `3091450`)

Speed-of-Light SFU + Halley OKLab Skin Harmonize with **-97.4%** SMEM reduction (**640 B**, exact ABI preserved) — verified with **132/132** SoL + **94/94** golden PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30w (`3091450`) | Speed-of-Light SFU + Halley OKLab Skin Harmonize (`cuda/src/fdit_skin_harmonize.cu`, `cuda/tests/test_skin_harmonize_sol.cpp`) | SFU + Halley OKLab with **-97.4%** SMEM (**640 B**); exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS **94/94**; `cuda/tests/test_skin_harmonize_sol`: **132/132** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): **1.44×–2.78×** speedup (apply in-place sparse **1.853 -> 0.666 ms**).

---

## Wave FD-W30v Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `a1ab655`)

Speed-of-Light SFU Minkowski Auto Balance (SFU `exp2f`/`log2f` sRGB transfer + integer-p Minkowski multiply chains, exact ABI preserved with exact **3/3** C exports, dynamic per-call `FDIT_AUTO_BALANCE_LEGACY=1` opt-out) — verified with **38,555/38,555** SoL parity PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30v (`a1ab655`) | Speed-of-Light SFU Minkowski Auto Balance (`cuda/src/fdit_auto_balance.cu`, `cuda/tests/test_auto_balance_sol.cpp`) | ROI-first measure skip + FP32-chunked 64-px flush + warp-shuffle + deterministic per-block partials (**zero FP64 atomics**) + pinned host staging, coalesced 4-pixel `float4` LDG/STG apply + guarded `opacity<=0` D2D fast path; exact ABI preserved — exact **3/3** C exports, CUDA-Graph safe (**100%**), **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak across 3 cycles |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS (SoL + legacy); `cuda/tests/test_auto_balance_sol`: **38,555/38,555** SoL parity PASS (worst **2.98e-7** vs FP64 ref); interleaved ABBA @ `6240x4160` (26MP): solve **0.965 ms** (**1.215×**), masked solve **1.258 ms** (**1.332×**), apply sRGB out-of-place **1.604 ms** (**1.158×**, **389 GB/s** roofline), full pair **2.534 ms** (**1.179×**).

---

## Wave FD-W30u Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `55e95c5`)

Speed-of-Light Shift-Centered OKLab Color Match with **-77.5%** SMEM reduction (exact ABI preserved with exact **3/3** C exports, dynamic per-call `FDIT_COLOR_MATCH_LEGACY=1` opt-out) — verified with **4,211/4,211** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30u (`55e95c5`) | Speed-of-Light Shift-Centered OKLab Color Match (`cuda/src/fdit_color_match.cu`, `cuda/tests/test_color_match_sol.cpp`) | Shift-centered FP32-chunked 64-px moment accumulation (exact **0.0** variance on 1x1), SFU sRGB/cbrt OKLab + two-stage warp-shuffle into **512 B** SMEM (**-77.5%** SMEM: **20,480 -> 4,608 B**), coalesced 4-pixel `float4` measure + deterministic per-block partials + pinned staging, hoisted gamut bisection + coalesced `float4` apply + guarded `opacity<=0` D2D fast path; exact ABI preserved — exact **3/3** C exports, **100%** CUDA-Graph safe, **0 B** stack/spills on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: golden PASS **206/206** (SoL + legacy); `cuda/tests/test_color_match_sol`: **4,211/4,211** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): measure sRGB **0.937 ms** (**2.452×**), masked measure **1.074 ms** (**2.146×**), measure linear **0.780 ms** (**2.958×**, **400 GB/s** roofline), full pair **2.951 ms** (**1.401×**).

---

## Wave FD-W30t Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `67610e0`)

Speed-of-Light SFU + Hoisted Cubic Horner Gamut Float4 Color Wheels (exact ABI preserved, dynamic per-call `FDIT_COLOR_WHEELS_LEGACY=1` opt-out) — verified with **547/547** PASS and **0 B** spills on both arches:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30t (`67610e0`) | Speed-of-Light SFU + Hoisted Cubic Horner Gamut Float4 Color Wheels (`cuda/src/fdit_color_wheels.cu`, `cuda/tests/test_color_wheels_sol.cpp`) | SFU sRGB/OKLab transfer helpers (`cw_srgb_to_linear_sol` / `cw_linear_to_srgb_sol` / `cw_pow_sol` / `cw_cbrt_sol`), hoisted cubic Horner gamut probes (each bisection probe costs only three Horner terms), vectorized float4 SoL kernel `fdit_color_wheels_kernel_sol` alongside scalar fallback `fdit_color_wheels_kernel_sol_scalar`; exact ABI preserved — **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **547/547** PASS; interleaved ABBA @ `6240x4160` (26MP): **1.41×–1.65×** speedup across verified configs.

---

## Wave FD-W30s Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `f70ad2b`)

Fused Planar-SMEM Speed-of-Light Pore Graft & Cofb OKLab (exact ABI preserved with exact **4/4** C exports, dynamic per-call `FDIT_PORE_GRAFT_LEGACY=0/1/2` dispatch) — verified with **1,361/1,361** golden + **2,810/2,810** SoL PASS and **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30s (`f70ad2b`) | Fused Planar-SMEM Speed-of-Light Pore Graft & Cofb OKLab (`cuda/src/fdit_pore_graft.cu`, `cuda/tests/test_pore_graft_sol.cpp`) | Parallel 4-warp half-LUT fill (`pg_k_fill_luts_sol`) hoisted for gate=0 & gate=1; fused Lab-diff + dual-radius horizontal blur (`pg_k_b1_lab_h_dual_sol`, 1x Lab/px) + TH=64 fused vertical blur & delta combine (`pg_k_b1_v_delta_fused_sol`, **48 regs** sm_120); fused absdiff+meso_h (gate=0), fused vertical meso+delta_eff, fused RGB-diff+sigma_pore_h + fused vertical pore blur+composite (kills intermediate LABD/LFD/D_meso DRAM round-trips); SFU sRGB/cbrt/exp2 + aligned float4 `cf_k_mix_sol`; exact ABI preserved — exact **4/4** C exports, **0 B** stack/spills on ALL **9** `*_sol` kernels on `sm_80` & `sm_120`, **0 B** VRAM leak |

Final state: Public C ABI unchanged by this wave — exact **4/4** C ABI exports; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: golden PASS **1,361/1,361**; `cuda/tests/test_pore_graft_sol`: **2,810/2,810** SoL PASS; interleaved ABBA @ `6240x4160` (26MP): gate=1 prot=1 **42.846/29.184 -> 20.191 ms** (**1.445×** prev / **2.122×** legacy), gate=1 prot=0 **41.870/28.222 -> 19.945 ms** (**1.415×** prev / **2.099×** legacy), gate=0 prot=1 **17.019/12.745 -> 9.388 ms** (**1.358×** prev / **1.813×** legacy).

---

## Wave FD-W30r Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `e3234b9`)

32x32 Dynamic-SMEM Speed-of-Light Kodak Vision3 Film Grain (single-launch 32x32 dynamic-SMEM kernel, exact ABI preserved with exact **2/2** C exports and **0 B** workspace, dynamic per-call `FDIT_VISION3_GRAIN_LEGACY=1` opt-out) — verified with **960/960** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30r (`e3234b9`) | 32x32 Dynamic-SMEM Speed-of-Light Kodak Vision3 Film Grain (`cuda/src/fdit_vision3_grain.cu`, `cuda/tests/test_vision3_grain_sol.cpp`) | Single-launch 32x32 dynamic-SMEM kernel (**span_max<=72**, default **24.5 KiB**, max **39.7 KiB <= 48 KiB**), `blockDim=(32,8)` with 4 rows/thread held in scalar registers, exact chroma skip when `a_c==0`, interior-tile reflect skip, SFU Box-Muller (`log2f`), symmetric Gaussian pair H+V blur, fused single-`exp2f` H&D Beta envelope, tighter SFU sRGB decode/encode, UB-free in-place (removed `__restrict__`), guarded identity copy; exact ABI preserved — exact **2/2** C exports, **0 B** workspace, CUDA-Graph safe, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **2/2** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **0 B** stack/spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_vision3_grain`: PASS (golden, **6.62 ms** @ 26MP); `cuda/tests/test_vision3_grain_sol`: ALL PASS (**960 combos**, FP64 ref, CUDA Graph, **0 B** warm leak); interleaved ABBA @ `6240x4160` (26MP): default color (size=1.65 chroma=0.35) **15.72 -> 6.77 ms** (**2.32×**), monochrome **5.18 -> 2.42 ms** (**2.14×**), zero-chroma color (chroma_ratio=0.0) **15.76 -> 2.43 ms** (**6.49×**), heavy large grain (size=4.5 in-place+gray50+mask) **37.67 -> 16.85 ms** (**2.24×**).

---

## Wave FD-W30q Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `4e629cd`)

Zero-Spill SFU Speed-of-Light Helmlab Perceptual Color & Grading (eliminates 32 B stack frames on both SoL kernels, exact ABI preserved with exact **7/7** C exports and **0 B** workspace, dynamic per-call `FDIT_HELMLAB_LEGACY=1` opt-out) — verified with **4,353/4,353** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30q (`4e629cd`) | Zero-Spill SFU Speed-of-Light Helmlab Perceptual Color & Grading (`cuda/src/fdit_helmlab.cu`, `cuda/tests/test_helmlab_sol.cpp`) | Eliminates 32 B stack frames -> **0 B** stack/spills on BOTH `fdit_helmlab_k_delta_e_sol` (**37/38 regs**) and `fdit_helmlab_k_grade_sol` (**34/36 regs**) across `sm_80` & `sm_120`: host-precomputed `cosf`/`sinf(hue_rotate_deg)`, SFU GF2 cubic transfer + 1 Halley step, O(1) uniform pin + 5-step branchless pout search, early GF6/GI2 skip on u in {0,1}, `rintf` wrap, early-exit Halley, tighter SFU sRGB decode/encode, UB-free in-place grade, guarded strength==0 copy; exact ABI preserved — exact **7/7** C exports, **0 B** workspace, CUDA-Graph safe, **385/385** `libferrite_dit.so` |

Final state: Public C ABI unchanged by this wave — exact **7/7** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **0 B** stack/spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_helmlab`: **316/316** PASS (deltaE **2.999 ms**, grade **3.383 ms**); `cuda/tests/test_helmlab_sol`: **4,353/4,353** PASS (CUDA-Graph memcmp==0, **0 B** warm leak); interleaved ABBA @ `6240x4160` (26MP): delta_e sRGB **5.332 -> 2.907 ms** (**1.834×**), delta_e linear **4.066 -> 2.353 ms** (**1.728×**), grade sRGB full **7.055 -> 3.461 ms** (**2.038×**), grade linear in-place **5.630 -> 2.716 ms** (**2.073×**).

---

## Wave FD-W30p Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `d862433`)

2-Kernel O(1) Dual-Scale Speed-of-Light Output Sharpen & -80% VRAM Pool (collapses the legacy 6 launches + 5 planes into 2 O(1) kernels + 1-2 planes, exact ABI preserved with exact **2/2** C exports, dynamic per-call `FDIT_OUTPUT_SHARPEN_LEGACY=1` opt-out) — verified with **3,596/3,596** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30p (`d862433`) | 2-Kernel O(1) Dual-Scale Speed-of-Light Output Sharpen & -80% VRAM Pool (`cuda/src/fdit_output_sharpen.cu`, `cuda/tests/test_output_sharpen_sol.cpp`) | Collapses the legacy 6 launches + 5 planes (**492 MiB**) into 2 O(1) kernels + 1-2 planes: `fd_os_h_dual_sol` (**2.2 KiB** static SMEM, single Q25 scan emitting both h_micro & h_macro with no Ybuf); `fd_os_v_dual_apply_sol` (32x32 tile, <=**12.3 KiB** SMEM, O(1) +1/-1 slides + inline Yc + SFU sRGB); mutex held across launches + `std::atexit` cleanup cutting VRAM by **-80.5%** for macro=0 (**96 vs 492 MiB** @ 26MP) and **-60.2%** / **-296 MiB** for macro>0 (**196 vs 492 MiB**), **0 B** warm 3-cycle leak; exact ABI preserved — exact **2/2** C exports, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **2/2** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: **0 B** stack/spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_output_sharpen`: PASS (golden, **6.09 -> 3.77 ms**); `cuda/tests/test_output_sharpen_sol`: **3,596/3,596** PASS (**864 combos**, worst **2.68e-7** vs FP64 ref, **2.42e-7** vs legacy, **0 B** warm leak); interleaved ABBA @ `6240x4160` (26MP): default **6.284 -> 3.977 ms** (**1.58×**), micro-only **4.806 -> 3.434 ms** (**1.40×**), heavy R=4/12 in-place **6.698 -> 3.971 ms** (**1.69×**).

---

## Wave FD-W30n Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `e1cd922`)

2-Kernel O(1) Cascaded Speed-of-Light Frequency Separation (collapses the legacy 6 launches by exploiting exact replicate-padded separable box associativity `V_Rv(H_Rv(V_Rp(H_Rp))) == V_Rv(V_Rp(H_Rv(H_Rp)))`, exact ABI preserved with exact **3/3** C exports and exact `4*n` caller workspace, dynamic per-call `FDIT_FREQ_SEP_LEGACY=1` opt-out) — verified with **1,373/1,373** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30n (`e1cd922`) | 2-Kernel O(1) Cascaded Speed-of-Light Frequency Separation (`cuda/src/fdit_freq_sep.cu`, `cuda/tests/test_freq_sep_sol.cpp`) | Exploits exact replicate-padded separable box associativity `V_Rv(H_Rv(V_Rp(H_Rp))) == V_Rv(V_Rp(H_Rv(H_Rp)))` collapsing the legacy 6 launches into 2 O(1) kernels: `fd_fs_h_cascade_sol` TJ=512 chunk-3 Q25 `uint32` Hillis-Steele warp prefix scans (**4.7 KiB** static SMEM) fusing sanitize + H_Rp + H_Rv; `fd_fs_v_cascade_recon_sol` (32x32 tile, <=32 KiB dynamic SMEM) O(1) +1/-1 vertical Pass-1 slide fusing V_Rp + V_Rv + reconstruction; exact ABI preserved — exact **3/3** C exports, exact `4*n` caller workspace (**0 B** extra VRAM, **ZERO** `cudaMalloc`, **100%** CUDA-Graph capture/replay bit-exact), exact 0-ULP opacity==0.0f fast path, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **3/3** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **0 B** stack/spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_freq_sep.cpp`: PASS (golden, **4.446 ms** @ 26MP, **0 B** VRAM delta); `cuda/tests/test_freq_sep_sol.cpp`: **1,373/1,373** PASS (**352 combos**, worst **2.29e-6** vs FP64 ref, **1.31e-5** vs legacy, CUDA-Graph memcmp==0, **0 B** warm 3-cycle VRAM leak); interleaved ABBA @ `6240x4160` (26MP): Rp=3 Rv=16 out-of-place **6.868 -> 4.832 ms** (**1.42×**), skin+prot in-place **6.881 -> 4.823 ms** (**1.43×**), Rp=8 Rv=32 out-of-place **8.027 -> 5.881 ms** (**1.37×**).

---

## Wave FD-W30o Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `3f0c4a1`)

2-Kernel Fused Joint-Bilateral + Inline Pore-Box Speed-of-Light Skin Retouch & -50% VRAM Pool (collapses the legacy 3 launches into 2 kernels eliminating `fd_sr_box_v_kernel` and the `Dbox` plane, exact ABI preserved with exact **2/2** C exports, dynamic per-call `FDIT_SKIN_RETOUCH_LEGACY=1` opt-out) — verified with **1,595/1,595** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30o (`3f0c4a1`) | 2-Kernel Fused Joint-Bilateral + Inline Pore-Box Speed-of-Light Skin Retouch & -50% VRAM Pool (`cuda/src/fdit_skin_retouch.cu`, `cuda/tests/test_skin_retouch_sol.cpp`) | Collapses the legacy 3 launches into 2 kernels eliminating `fd_sr_box_v_kernel` and the `Dbox` plane: `fd_sr_h_sol` stages r|g|b + precomputed Rec.709 luma sl[cols] in ~4.7 KiB dynamic SMEM with d=0 unrolled + symmetric (-d,+d) pairs sharing wsp[R+d], SFU exp2f/log2f range weights & gamma decode; `fd_sr_bilat_v_fused_sol` (32x32 tiles, 4 rows/thread, <=32.9 KiB SMEM) with early w<=0 skip before ALL bilateral/pore work, inline __ldg pore-box V accumulation + blend + shine suppression + SFU gamma encode; compact alloc-once scratch pool with std::atexit cleanup cutting VRAM by **-50.3%** for do_box=0 (**586 vs 1,180 MiB** @ 26MP), **-25.3%** / **-298 MiB** for do_box=1 (**882 vs 1,180 MiB**), **0 B** warm 3-cycle leak; exact ABI preserved — exact **2/2** C exports, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **2/2** C ABI exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: **0 B** stack/spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_skin_retouch.cpp`: PASS (golden, worst **7.08 ms** @ 26MP, T8 pore **1.646** / blotch **0.135**); `cuda/tests/test_skin_retouch_sol.cpp`: **1,595/1,595** PASS (special-value worst **4.06e-7** vs FP64 ref, **4.94e-7** vs legacy, **0 B** warm leak); interleaved ABBA @ `6240x4160` (26MP): default R=6 pr=2 unmasked **8.171 -> 6.556 ms** (**1.246×**), default with 25% skin_mask **7.859 -> 6.329 ms** (**1.242×**), heavy R=16 pr=4 unmasked **8.843 -> 7.454 ms** (**1.186×**).

---

## Wave FD-W30m Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `a861dc9`)

2-Kernel O(1) Cascaded Double-Box Halation & -80% VRAM Pool 26MP Lens Optics (collapses the legacy 7-launch halation chain in `fdit_lens_optics_apply_f32` into 2 O(1) kernels exploiting exact matrix associativity `V_R(H_R(V_R(H_R(x)))) == V_R(V_R(H_R(H_R(x)))))`, exact ABI preserved with exact **2/2** C exports, runtime per-call `FDIT_LENS_OPTICS_LEGACY=1` opt-out) — verified with **1,238/1,238** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30m (`a861dc9`) | 2-Kernel O(1) Cascaded Double-Box Halation & -80% VRAM Pool 26MP Lens Optics (`cuda/src/fdit_lens_optics.cu`, `cuda/tests/test_lens_optics_sol.cpp`) | Exploits exact matrix associativity `V_R(H_R(V_R(H_R(x)))) == V_R(V_R(H_R(H_R(x)))))` (exact for all W,H>=1 and R in [1..32] including replicate boundaries) to collapse the legacy 7-launch halation chain in `fdit_lens_optics_apply_f32` into 2 O(1) kernels: `fd_lo_h2_spec_sol` fuses prep + specular + double horizontal box blur via TJ=512 Q25 `uint32` Hillis-Steele warp prefix scans (**4.9 KiB** static SMEM, emits s3 only when CA or dst==src needs it, skipping G/B decode when s3==NULL); `fd_lo_v2_main_sol` fuses double vertical O(1) +1/-1 slide (32x32 tile, <=32 KiB dynamic SMEM) + main pixel math (CA/vignette/halation/mask/sRGB); compact scratch pool with atexit cleanup cutting VRAM by **-80.8%** for !CA out-of-place (**94.0 MiB** vs **490.0 MiB** legacy @ 26MP), **-20%** for CA/in-place; exact ABI preserved — exact **2/2** C exports, **385/385** `libferrite_dit.so`, **0 B** local stack spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **2/2** `fdit_lens_optics_*` C exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: **0 B** local stack spills on BOTH `sm_80` and `sm_120`; `cuda/tests/test_lens_optics.cpp`: PASS (26MP vignette+CA **1.64 ms**, halation worst **3.92 ms**); `cuda/tests/test_lens_optics_sol.cpp`: **1,238/1,238** PASS (FP64 parity worst **3.596e-7**, legacy parity worst **2.384e-7**, **0 B** warm 3-cycle VRAM leak); interleaved ABBA @ `6240x4160` (26MP): halation R=6 out-of-place **7.168 -> 2.921 ms** (**2.45×**), halation R=16 + CA in-place **8.132 -> 3.860 ms** (**2.11×**), halation R=32 out-of-place **9.999 -> 3.078 ms** (**3.25×**, O(1) radius invariance).

---

## Wave FD-W30j Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `ea2c07b`)

Speed-of-Light O(1) Prefix Scans, u32 Q16 Veil & -50% VRAM Pool 26MP Dehaze+Clarity (replaces the legacy dehaze+clarity ladder with Speed-of-Light O(1) kernels for `fdit_dehaze_clarity_apply_f32`, exact ABI preserved with exact **2/2** C exports, runtime per-call `FDIT_DEHAZE_CLARITY_LEGACY=1` opt-out read per call) — verified with **8,425/8,425** PASS and **0 B** warm 3-cycle VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30j (`ea2c07b`) | Speed-of-Light O(1) Prefix Scans, u32 Q16 Veil & -50% VRAM Pool 26MP Dehaze+Clarity (`cuda/src/fdit_dehaze_clarity.cu`, `cuda/tests/test_dehaze_clarity_sol.cpp`) | Overflow-proof 32-bit u32 Q16 SMEM veil histogram `fd_dc_k_sanitize_veil_sol` (**8 KiB** SMEM, zero 64-bit SMEM atomics); single-pass TJ=512 chunk-3 SoA u32/i64 warp prefix scans `fd_dc_k_h1f_sol` & `fd_dc_k_h2_sol` with hardware `__float2uint_rn`/`__float2int_rn`/`__float2ll_rn`, pure FP32 scaling, and coalesced float4 LDG.128/STG.128; `fd_dc_k_vab_sol_t32` (R<=24, dynamic-SMEM 32x48 sliding tile) & `fd_dc_k_vab_sol` (R>24) + 0-SMEM high-occupancy `fd_dc_k_recon_sol`; unified `g_dc_ws`/`g_dc_ws_cap` scratch pool with atexit cleanup cutting cold-pool 26MP VRAM delta by **-50.4%** (**688.0 MiB / 721,420,288 B** vs **1,386 MiB** legacy); exact ABI preserved — exact **2/2** C exports, **385/385** `libferrite_dit.so`, **0 B** local stack spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **2/2** `fdit_dehaze_clarity_*` C exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: `cuda/tests/test_dehaze_clarity.cpp`: PASS (worst latency **11.49 ms** @ 26MP); `cuda/tests/test_dehaze_clarity_sol.cpp`: **8,425/8,425** PASS (**0 failures**, **0 B** warm 3-cycle VRAM leak); interleaved ABBA: `2048x2048` R=16 av=1 **2.240 -> 1.866 ms** (**1.200×**), `4160x6240` (26MP) R=16 av=1 **12.478 -> 11.613 ms** (**1.074×**), `4160x6240` (26MP) R=16 av=0 **12.151 -> 10.392 ms** (**1.169×**), `4160x6240` (26MP) R=48 av=1 **35.701 -> 13.152 ms** (**2.714×**, O(1) radius invariance).

---

## Wave FD-W30k Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `6e255d9`)

O(1) Modular-Q25 / i64-Q28 Fused-V4+coeffs & V2+finalize 26MP Guided Diff Mask (replaces the legacy guided-diff-mask ladder with O(1) kernels for `fdit_guided_diff_mask_f32`, exact ABI preserved with exact `7*n*sizeof(float)` caller workspace, runtime per-call `FDIT_GUIDED_DIFF_MASK_LEGACY=1` opt-out read per call) — verified against CPU FP64 golden parity (`max_abs_err = 6.855e-7` @ `128x96`, `0.000e+00` @ `16x16`):

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30k (`6e255d9`) | O(1) Modular-Q25 / i64-Q28 Fused-V4+coeffs & V2+finalize 26MP Guided Diff Mask (`cuda/src/fdit_guided_diff_mask.cu`, `cuda/tests/test_guided_diff_mask_sol.cpp`) | Keeps the OKLab L guide (`pI`) alive in plane 0 so finalize never re-reads `base_rgb` (**-311 MB** @ 26MP) or recomputes sRGB/cbrt; SMEM-tiled edge-stopped dilation (`r<=12`); single-pass chunk-2 warp prefix scans `k_gdm_h4_sol` (Q25 `uint4`) & `k_gdm_h2_sol` (i64 Q28) with hardware `__float2uint_rn`/`__float2ll_rn` and pure FP32 scaling; fused `k_gdm_vab_sol` (V4+coeffs) and `k_gdm_v2_finalize_sol` (V2+finalize); exact ABI preserved — exact **3/3** C exports, exact `7*n*sizeof(float)` caller workspace (**0 B** extra VRAM, **ZERO** `cudaMalloc`, **100%** CUDA-Graph capture/replay bit-exact), **385/385** `libferrite_dit.so`, **0 B** local stack spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **3/3** `fdit_guided_diff_mask_*` C exports, **385/385** dynamic exports in rebuilt `libferrite_dit.so`; live RTX 5060 Ti (`sm_80`+`sm_120`, CUDA 13.2) verification: `cuda/tests/test_guided_diff_mask_sol.cpp`: **1,304/1,304** PASS + existing golden regression `cuda/tests/test_guided_diff_mask.cpp`: **51/51** PASS (CPU FP64 parity `max_abs_err = 6.855e-7` @ `128x96`, `0.000e+00` @ `16x16`, CUDA Graph capture/replay bit-exact, **0 B** VRAM leak across 3 cycles); interleaved ABBA @ `6240x4160` (26MP): R=16 **14.85 -> 11.92 ms** (**1.25×**), R=32 **19.44 -> 12.02 ms** (**1.62×**, O(1) radius invariance).

---

## Wave FD-W30i Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `0c529a8`)

4-Kernel O(1) Modular-Q25+tile32 26MP Local Tonemap & 4-Plane Compact Scratch Pool (replaces the legacy local-tonemap ladder with 4 O(1) kernels + a compact dynamic 4-plane scratch pool, runtime per-call `FDIT_LOCAL_TONEMAP_LEGACY=1` opt-out) — verified against CPU golden parity (`max_abs` `4.50e-6..2.31e-5`, worst `4.24e-5` vs legacy):

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30i (`0c529a8`) | 4-Kernel O(1) Modular-Q25+tile32 26MP Local Tonemap & 4-Plane Compact Scratch Pool (`cuda/src/fdit_local_tonemap.cu`, `cuda/tests/test_local_tonemap_sol.cpp`) | Affine-invariant guided filter on `u=(log2(max(Y,1e-4))+14)/14` in `[0,1]` (`var(u)=var(L)/196`, `eps_u=eps/196`) with exact modular `uint32` Q25 (`2^25=33,554,432`; exact mod-2^32 prefix diff since `(2R+1)*2^25 < 2^31`): fused dual-plane in-place Q25 warp prefix scan pair `fd_lt_k_hl_src_sol` & `fd_lt_k_boxh_ab_sol` (eliminating the sanitize kernel & PL plane) + 32x64 SMEM Q25 `uint2` slide-tile pair `fd_lt_k_boxv_ab_sol` & `fd_lt_k_boxv_recon_sol` (`256 thr = 32x8`, 8 rows/thr O(1) slide, <=32 KiB SMEM, inline mask/protect sanitize with zero D2D copy for device masks, `mean_a`/`mean_b_u` in registers); compact dynamic 4-plane scratch pool allocating praw/pout/PM/PP ONLY for host-resident pointers **-892 MiB / -69.2%** peak VRAM @ 26MP device-resident (`1,288 -> 396 MiB`, 318 MiB cold-pool delta); header untouched, exact **2/2** `FDIT_API` exports, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **385/385** `FDIT_API` exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: `cuda/tests/test_local_tonemap_sol.cpp`: **1,344/1,344** parity combos **0 failures** (worst max_abs **4.24e-5** vs legacy, **0 B** VRAM leak across 3 cycles) + existing golden regression `cuda/tests/test_local_tonemap.cpp`: **0 failures** (default lin=0 **4.50e-6**, r4 lin=1 **2.31e-5**, r32 lin=0 **6.67e-7**, in-place **0.00e+00**, 26MP best **6.007 ms**); interleaved ABBA: `2048x2048` R=16 **1.387 -> 0.974 ms** (**1.42×**), `4160x6240` (26MP) R=16 **8.617 -> 6.045 ms** (**1.43×**), R=32 **12.829 -> 6.230 ms** (**2.06×**, O(1) radius invariance).

---

## Wave FD-W30h Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `816d097`)

4-Kernel O(1) Q23+tile32 26MP Optical Sculpt & 5-Plane Compact Scratch Pool (replaces the legacy optical-sculpt ladder with 4 O(1) kernels + a compact 5-plane scratch pool, runtime per-call `FDIT_OPTICAL_SCULPT_LEGACY=1` opt-out) — verified against CPU FP64 golden parity (`1.94e-6..6.46e-6`):

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30h (`816d097`) | 4-Kernel O(1) Q23+tile32 26MP Optical Sculpt & 5-Plane Compact Scratch Pool (`cuda/src/fdit_optical_sculpt.cu`, `cuda/tests/test_optical_sculpt_sol.cpp`) | Fused dual-plane in-place Q23 `uint32` warp prefix scan pair `fd_os_k_hl_src_sol` & `fd_os_k_boxh_ab_sol` (`[2,624 B]` SMEM, 2 barriers) + 32x64 SMEM Q23 `uint2` slide-tile pair `fd_os_k_boxv_varab_sol` & `fd_os_k_boxv_final_sol` (`256 thr = 32x8`, 8 rows/thr O(1) slide, <=32 KiB SMEM, `mean_a`/`mean_b` in registers, inline V7 reconstruct); compact 5-plane scratch pool **-396.8 MiB / -44.4%** peak VRAM @ 26MP (`892.8 -> 496.0 MiB`); header untouched, exact **2/2** `FDIT_API` exports, **385/385** `libferrite_dit.so`, **0 B** stack/spills on `sm_80` & `sm_120` |

Final state: Public C ABI unchanged by this wave — exact **385/385** `FDIT_API` exports; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: `cuda/tests/test_optical_sculpt_sol.cpp`: **881/881** PASS + existing golden regression `cuda/tests/test_optical_sculpt.cpp`: **87/87** PASS (CPU FP64 golden parity `1.94e-6..6.46e-6`, CUDA Graph capture/replay PASS, **0 B** VRAM leak across 3 cycles); interleaved ABBA: `2048x2048` R=16 **1.313 -> 1.029 ms** (**1.276×**), `4160x6240` (26MP) R=16 **8.162 -> 6.234 ms** (**1.309×**, golden bench **6.224 ms**), R=32 **12.140 -> 6.401 ms** (**1.897×**, O(1) radius invariance).

---

## Wave FD-W30g Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `7396643`)

4.36× BlazeFaceFullRange Trunk Fusion + Resolution- & Pointer-Independent Full-Trunk CUDA Graph + Pinned Host Readback (replaces the eager BlazeFaceFullRange trunk launch ladder with static specialized 0-bit-diff trunk kernels + a resolution- and pointer-independent full-trunk CUDA Graph + pinned host readback, runtime per-call toggles `FDIT_FACE_ROI_LEGACY=1` / `FDIT_FACE_ROI_GRAPH_OFF=1`) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30g (`7396643`) | 4.36× BlazeFaceFullRange Trunk Fusion + Resolution- & Pointer-Independent Full-Trunk CUDA Graph + Pinned Host Readback (`cuda/src/fdit_face_roi.cu`, `cuda/tests/test_face_roi_cuda_graph.cpp`) | Replaces the eager BlazeFaceFullRange trunk launch ladder with static specialized 0-bit-diff trunk kernels outside anon ns (`bf_stem3x3_s2`, `bf_dw3x3<1|2>` with 2D zero-div/mod `(16,16,C)`/`(8,8,C)` grids + branchless interior path, `bf_pw1x1_c1`/`bf_pw1x1_c4` with outer-`ci` 4-channel register tiling, fused `bf_pw2_res` FRBlock pointwise+residual+ReLU, and fused `bf_lat_fuse` FPN lateral+ReLU+add), eliminating 23 standalone `bf_add_relu_kernel` launches and DRAM round-trips; resolution- and pointer-independent full-trunk CUDA Graph capture/replay (`trunk_graph_exec` captured once on a lazily created non-blocking `graph_stream` with `cudaStreamCaptureModeThreadLocal`, replayed on any caller stream including legacy `nullptr`; outer-capture fail-fast returning `FDIT_FACE_ROI_ERR_CUDA` without corrupting caller capture); 156 KiB pinned host readback (`cudaHostAlloc` with automatic pageable vector fallback) + zero-copy FPN taps (backbone blocks 4/7/10 write `tap0/tap1/tap2` directly, eliminating 3 D2D `cudaMemcpyAsync` calls); runtime per-call toggles `FDIT_FACE_ROI_LEGACY=1` (verbatim pre-fusion eager reference) and `FDIT_FACE_ROI_GRAPH_OFF=1` (fused eager path), zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — exact 385/385 `FDIT_API` exports (`7/7` `fdit_face_roi_*`), 0 new leaked global kernel symbols; `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: `cuda/tests/test_face_roi_cuda_graph.cpp`: **99/99** PASS (exact `uint32_t` 0-bit-diff vs BOTH `LEGACY=1` and `GRAPH_OFF=1` across `{640x480, 1280x720, 1920x1080, 2048x1536}` × `srgb={0,1}` × 2 device ptrs × non-null/null streams with black-image pinned-buffer refresh; outer-capture fail-fast; **0 B** VRAM leak across 3 full `create -> 3x detect -> destroy` cycles); existing golden regression `cuda/tests/test_face_roi.cpp`: **31/31** PASS; interleaved ABBA @ `1920x1080` (5 warmup + 30 timed iters): non-null stream **1.584 -> 0.363 ms** (**4.36×**, fused eager **0.368 ms**), legacy `nullptr` **1.584 -> 0.363 ms** (**4.36×**, fused eager **0.369 ms**).

---

## Wave FD-W30f Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `e7d2574`)

0-BIT-DIFF Overlapped-Halo SMEM Multi-Step Fused MLFE + Compact Peak VRAM (replaces the legacy per-level upsample + 4 stride-2 RB-GS + finalize ladder in `run_mlfe_impl<kOverhang>`, accelerating BOTH `fdit_alpha_estimate_foreground_ml_f16` and `fdit_alpha_defringe_f16`, runtime per-call `FDIT_ALPHA_MLFE_LEGACY=1` opt-out) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30f (`e7d2574`) | 0-BIT-DIFF Overlapped-Halo SMEM Multi-Step Fused MLFE + Compact Peak VRAM (`cuda/src/fdit_alpha_decoder.cu`, `cuda/tests/test_alpha_mlfe_fused.cpp`) | Replaces the legacy per-level upsample + 4 stride-2 RB-GS + finalize ladder in `run_mlfe_impl<kOverhang>` (accelerating BOTH `fdit_alpha_estimate_foreground_ml_f16` and `fdit_alpha_defringe_f16`, runtime per-call `FDIT_ALPHA_MLFE_LEGACY=1` opt-out, `static __global__` outside anon ns, `NM_GLOBAL_CLEAN`, zero public C ABI changes) — (1) `ad_mlfe_level_fused_kernel<kOverhang, kFinalize, kIters={1,2}>` (`40` regs `sm_80` / `47` regs `sm_120`, `17,760–23,616 B` SMEM, **`0 B`** stack/spills) fuses bilinear upsample + `2*kIters` onion-peel RB-GS half-steps using `ahw = aw >> 1` stride-2 100%-active-warp indexing (zero 50%-idle checkerboard divergence) + (at level 0 when `n_it_0 in {1,2}`) inline finalize straight from SMEM, eliminating level-0 `F0`/`B0` DRAM round-trips; (2) vectorized 64-bit `uint2` load/store fast paths (guarded by `((uintptr_t)ptr & 7u) == 0u` with 4x `uint16_t` fallback) in `ad_mlfe_ingest_kernel`, `ad_mlfe_finalize_kernel`, and fused finalize; (3) compact owned-workspace sizing (`d_ws_opt == nullptr`) shrinking BOTH `F0` and `B0` from `lv[0]` to `lv[2]` (`-2*delta`), reducing 26MP (`4160x6240`) peak workspace from **759.2 -> 387.8 MiB** (**-371.3 MiB / -48.9% peak VRAM!**) and `2048x2048` from **122.7 -> 62.7 MiB** (**-60.0 MiB / -48.9%**). |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: `NM_GLOBAL_CLEAN`, `libferrite_dit.so` rebuilt at exact **385/385** `FDIT_API` exports; `cuda/tests/test_alpha_mlfe_fused.cpp`: **2,885/2,885** PASS (`528/528` = `480` estimate + `48` defringe **EXACT 0-BIT-DIFF** vs legacy across `{33x16, 17x35, 64x64, 127x93, 513x389, 1024x1024}` × `srgb` × `out_bg_rgb` × `d_ws_opt` × in-place/out-of-place × `{n_big_iters=1/2/3, sor_omega=1.25, small_size=128}`; CUDA Graph capture/replay `0-bit-diff` & `0 B` VRAM delta across 3 cycles; `0 B` owned-ws leak across 3 cycles); existing golden regression `cuda/tests/test_alpha_matting.cu`: **157/157** PASS (`[0, 0, 0] B` leak; standalone medians: `1024x1024` **0.382 ms**, `2048x2048` **1.149 ms**, `3840x2160` 4K **2.158 ms**); interleaved ABBA (2 warmup + 6 timed iters each, `FDIT_ALPHA_MLFE_LEGACY=1` vs fused): `1024x1024` **0.417 -> 0.390 ms** (**1.068×**), `2048x2048` **2.776 -> 1.179 ms** (**2.356×**), `4160x6240` (26MP) **19.425 -> 6.681 ms** (**2.908×** — sub-7ms @ 26MP!).

---

## Wave FD-W30e Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `7cb384e`)

3-Kernel Speed-of-Light 26MP Lens Match (collapses the 9-launch `fdit_lens_match_apply_rgb_f32` pipeline into 3 Speed-of-Light CUDA kernels, runtime per-call `FDIT_LENS_MATCH_LEGACY=1` opt-out) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30e (`7cb384e`) | 3-Kernel Speed-of-Light 26MP Lens Match (`cuda/src/fdit_lens_match.cu`, `cuda/tests/test_lens_match_sol.cpp`) | Collapses the 9-launch `fdit_lens_match_apply_rgb_f32` pipeline into 3 Speed-of-Light CUDA kernels (`static __global__`, `NM_GLOBAL_CLEAN`, zero public C ABI changes, runtime per-call `FDIT_LENS_MATCH_LEGACY=1` opt-out) — (1) `fd_lm_k_stage123_fused` (`40` regs `sm_80` / `30` regs `sm_120`, **`0 B`** spills) fusing Stages 1+2+3 in registers on a 2D grid (**-1.25 GB** DRAM @ 26MP, zero 64-bit integer div, exact Stage-2->3 math, bitwise `+0.0f` black frame); (2) `fd_lm_k_boxh_dual_smem` (`32` regs `sm_80` / `39` regs `sm_120`, **`0 B`** spills) single-pass dual-radius SMEM row window computing both `r_fine` and `r_coarse` horizontal replicate-padded means in exact ascending tap order (**0-ULP** vs legacy, guarded at `<= 45,056 B` dynamic SMEM); (3) `fd_lm_k_boxv_dual_mtf_final` (`30` regs `sm_80` / `28` regs `sm_120`, **`0 B`** spills) coalesced 2D column-strip Knuth TwoSum `Df32` (zero FP64) vertical sliding window fused with Stage-4 mid-MTF and Stage-5 gamut-safe reconstruct, eliminating `pLf`/`pLc` (**6 -> 5** scratch planes, **-99.2 MiB** / **-16.7%** peak scratch VRAM @ 26MP: **595.2 -> 496.0 MiB**) and skipping `d_src` reads when `opacity == 1.0f` (**-311.5 MB** DRAM @ 26MP). |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: exact **2/2** object exports (`libferrite_dit.so` rebuilt at exact **385/385** `FDIT_API` exports); `cuda/tests/test_lens_match_sol.cpp`: **200/200** PASS (`max_abs = 0.000e+00..4.888e-6 <= 5e-6` across `320x240` sRGB/linear/opacity-0.63, `7x5` all-10 hostile patterns `3.551e-9`, `1x1` `0.0`, `513x37`, `1920x1080`, `1024x768` max-radius `r=96`, `3840x3584`, bitwise `+0.0f` black frame, exact `0-bit-diff` `opacity=0` passthrough, in-place == out-of-place `opacity={1.0, 0.65}`, CUDA Graph capture/replay on `0xFF`-poisoned dst, **496.0 MiB** cold-pool 26MP scratch, **0 B** VRAM leak across 3 cycles); existing golden regression `cuda/tests/test_lens_match.cpp`: **123/123** PASS (`parity A = 1.967e-6`, `parity B = 3.457e-6`, `zero-op = 2.086e-6`, standalone 26MP bench **12.975 -> 5.454 ms** = **2.38×**!); interleaved ABBA (2 warmup + 10 timed iters each, `FDIT_LENS_MATCH_LEGACY=1` vs SoL): `6240x4160` (26MP) `opacity=1.0` **13.014 -> 6.515 ms** (**2.00×**), `opacity=0.7` **13.020 -> 7.344 ms** (**1.77×**), `1920x1080` (2K) **0.671 -> 0.530 ms** (**1.27×**).

---

## Wave FD-W30d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `90c66aa`)

5-Pillar Speed-of-Light 26MP Skin-Blotch V8 (adds a 5-pillar Speed-of-Light fast path for `mn >= 256 && r_mid >= 16 && r_broad >= 16` in `fdit_skin_blotch_v8_apply_rgb_f32`, runtime opt-out `FDIT_SKIN_BLOTCH_LEGACY=1` preserving the verbatim 24-plane legacy path) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30d (`90c66aa`) | 5-Pillar Speed-of-Light 26MP Skin-Blotch V8 (`cuda/src/fdit_skin_blotch_v8.cu`, `cuda/tests/test_skin_blotch_v8_sol.cpp`) | Adds a 5-pillar Speed-of-Light fast path for `mn >= 256 && r_mid >= 16 && r_broad >= 16` in `fdit_skin_blotch_v8_apply_rgb_f32` (runtime opt-out `FDIT_SKIN_BLOTCH_LEGACY=1` preserves the verbatim 24-plane legacy path; `NM_GLOBAL_CLEAN`, zero public C ABI changes) — (1) SMEM-staged `fd_sb_k_gauss_h_smem` (`32` regs `sm_80` / `39` regs `sm_120`, `1,808 B` SMEM, **`0 B`** spills) + coalesced 64-row strip `fd_sb_k_gauss_v_fast` (`30` regs `sm_80` / `37` regs `sm_120`, `400 B` SMEM, **`0 B`** spills) eliminating per-pixel `p / W` & `p % W` integer division and global tap re-reads; (2) single-pass 3-plane 4x4 `fd_sb_k_downsample3` (`32` regs `sm_80` / `42` regs `sm_120`, **`0 B`** spills) reading `pLS/pA0/pB0` ONCE instead of 4 separate downsamples; (3) shared `r_broad` quarter-res guide stats `(qHU_b, qHU2_b)` computed ONCE and reused across broad-luma + chroma-a + chroma-b (`3 -> 1`); (4) direct quarter-res bilinear sampling inside `fd_sb_k_final_q` (`48` regs `sm_80` / `40` regs `sm_120`, **`0 B`** spills) eliminating ALL 4 full-res `fd_sb_k_upsample` passes (**-1.66 GB** DRAM @ 26MP) + bit-exact skip of all 8 quarter-res fetches when `w_skin == 0.0f`; (5) compact 7-full + 19-quarter scratch layout reducing 26MP (`4160x6240`) peak scratch pool from **2,493,513,728 B (`2,378.0 MiB` / `2.3223 GiB`) -> 851,443,712 B (`812.0 MiB` / `0.7930 GiB`)**, saving **1,642,070,016 B (`1,566.0 MiB` / `1.5293 GiB` / -65.9% peak VRAM!)** |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads across all 4 new kernels on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification: `cuda/tests/test_skin_blotch_v8_sol.cpp` **68,391,405 checks, 0 failures** (`{256x256, 513x389, 1024x1024, 2048x1536}` × `is_angel_tan {0,1}` × `input_is_linear {0,1}` × `opacity {0.5,1.0}` × `protect_mask` × `chain_mask`, out-of-place & true in-place `d_dst == d_src`, `max_abs <= 5e-6` FMA parity vs legacy, **0-BIT-DIFF** on in-place == out-of-place, `chain_shield` 0-ULP raw bits, `128x96` fallback, and CUDA Graph capture/replay on `0xFF`-poisoned outputs, **0 B** VRAM leak across 3 warm cycles); existing golden regression `cuda/tests/test_skin_blotch_v8.cpp`: **104/104** PASS (`0` failed; `parity C max_diff = 4.113e-6` vs FP64 CPU golden, `18,100/18,100` exact 0-ULP chain shield, `pore HP ratio = 1.0000`, standalone 26MP bench **9.980 ms** sub-10ms!); interleaved ABBA (8 reps each, `FDIT_SKIN_BLOTCH_LEGACY=1` vs SoL): `2048x2048` **2.969 -> 2.214 ms** (**1.341×**), `4160x6240` (26MP) **15.268 -> 10.035 ms** (**1.521×**, standalone **9.980 ms** sub-10ms!).

---

## Wave FD-W30c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `ca9da9e`)

4-Kernel L2-Band-Tiled Fused Color Guided Filter (collapses the legacy 36-kernel color guided filter ladder in `fdit_alpha_guided_refine_f32` into 4 `static __global__` (`__launch_bounds__(256, 2)`) L2-band-tiled kernels per horizontal band, row-interleaved band layout killing TLB/DRAM thrash) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30c (`ca9da9e`) | 4-Kernel L2-Band-Tiled Fused Color Guided Filter (`cuda/src/fdit_alpha_decoder.cu`, `cuda/tests/test_alpha_gf_fused.cpp`) | Collapses the legacy 36-kernel color guided filter ladder in `fdit_alpha_guided_refine_f32` into 4 `static __global__` (`__launch_bounds__(256, 2)`) L2-band-tiled kernels per horizontal band (`B = min(H, 512)`, shrinking `{256, 128, 64}` on small `H` with large `r`, row-interleaved `[H_h][13][align64(W)]` & `[H_ab][4][align64(W)]` band layout killing TLB/DRAM thrash, 128-row vertical strips, `NM_GLOBAL_CLEAN`) — (1) `ad_gf_box_h13_kernel` (`32` regs `sm_80` / `36` regs `sm_120`, `2,112 B` SMEM, **`0 B`** spills) loads `(r, g, b, alpha)` ONCE per pixel (cutting guide DRAM reads & sRGB->linear decodes by 13x) and runs 13 sequential `Df32` prefix-sum horizontal box scans via shared helper `ad_gf_scan_store_h`; (2) `ad_gf_box_v13_solve_kernel` (`61` regs `sm_80` / `64` regs `sm_120`, **`0 B`** spills) holds all 13 named scalar `Df32` vertical sliding sums in registers + fuses the exact symmetric cofactor 3x3 SPD solve (`(a_r, a_g, a_b, b)` with exact `/ cnt` division), eliminating 13 intermediate full-frame plane writes + reads; (3) `ad_gf_box_h4_kernel` (`29` regs `sm_80` / `34` regs `sm_120`, `2,112 B` SMEM, **`0 B`** spills) box-filters `(a_r, a_g, a_b, b)` back into the dead head of `h_base`; (4) `ad_gf_box_v4_apply_kernel` (`47` regs `sm_80` / `40` regs `sm_120`, **`0 B`** spills) slides 4 named `Df32` sums + applies `fmaf` with a single guide read directly to `alpha_out_f32`; plus multi-band in-place aliasing protection (`alpha_in == alpha_out` one-shot D2D snapshot into reserved workspace tail), reduced owned-workspace allocation when `d_ws_opt == nullptr` (**1,453.7 -> 160.8 MB = -1,292.9 MB / -88.9% VRAM at 26MP `4160x6240 r=16`**; **234.9 -> 79.2 MB = -155.7 MB / -66.3% VRAM at `2048x2048 r=16`**), and runtime opt-out `FDIT_ALPHA_GF_LEGACY=1`; zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads across all 4 new kernels on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **1,648/1,648** PASS (`0` failed): **400/400** parity cases PASS (`{17x19, 128x96, 512x512, 1024x1024, 2048x2048}` × `r in {1, 8, 16, 32, 64}` × `gch in {3, 4}` × `srgb in {0, 1}` × out-of-place/in-place × null/non-null `d_ws_opt`, `max_abs <= 1e-5`, `0` NaN/Inf on `0xFF`-poisoned outputs), CUDA Graph capture/replay **0-bit-diff** (`uint32_t` bitwise equality), **0 B** VRAM leak across 3 owned-workspace cycles; interleaved ABBA (8 reps each, `FDIT_ALPHA_GF_LEGACY=1` vs fused): `2048x2048 r=16` **5.898 -> 4.595 ms** (**1.284×**), `2048x2048 r=32` **5.848 -> 5.058 ms** (**1.156×**), `4160x6240 r=16` (26MP) **42.127 -> 28.563 ms** (**1.475×**, **-13.56 ms/frame**).

---

## Wave FD-W30b Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `83cffbe`)

BEN3 Zero-Bubble Stage-1A Trunk CUDA Graph Capture/Replay (fixed 4-slot LRU `cudaGraphExec_t` cache, zero-alloc captured region, zero-bubble `ev_cls` overlap preserved behind the 3 best-independent `mask_head` trunk layers) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30b (`83cffbe`) | BEN3 Zero-Bubble Stage-1A Trunk CUDA Graph Capture/Replay (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_cuda_graph.cpp`) | Captures the entire BEN3 Stage-1A trunk (preprocessing + DINOv3 ViT-B/16 encoder + DPT-FPN RefineNet + classifier head + async pinned-logits D2H) into replayable `cudaGraphExec_t` instances while preserving the zero-bubble `ev_cls` overlap behind the 3 best-independent `mask_head` trunk layers (`output_conv1`, `upsample_2x.0`, `upsample_2x.2`) — (1) fixed 4-slot LRU cache in `FditBen3` keyed on `(w, hgt, srgb, mode_bits, d_rgb_hwc, scratch_gen, plans_count, cplans_count)` where `mode_bits` packs all 13 runtime/handle toggles (`use_tf32`, `use_bf16`, `use_fast_decoder`, `fused_vit`, `attn_bf16_io`, `w28g`, `w28h`, `w28i`, `w28j`, `conv3x3_legacy`, `conv3x3_co64_off`, `convt4_ps_legacy`, `w28k_off`) so dynamic `setenv`/`unsetenv` never replays a stale graph, `scratch_gen` invalidates entries whenever `ensure()` reallocates any scratch slot, and a 1-call warm-up runs directly per `mode_bits` so zero `cudaMalloc` or cuBLASLt heuristic queries ever occur inside stream capture; (2) hoisted `S_P4`/`S_P3`/`S_P2`/`S_P1`/`S_VEC`/`h_logits_pinned`/`ev_cls` allocations before `launch_trunk`, lazy non-blocking `graph_stream` + `graph_ev` chaining for legacy `stream == nullptr` callers, clean fail-fast (`FDIT_BEN3_ERR_CUDA`) when an outer `cudaStreamIsCapturing` capture is active, `*out = nullptr` zeroed on early `FDIT_BEN3_ERR_ARG` in `fdit_ben3_create`, and full `cudaGraphExecDestroy`/`graph_stream`/`graph_ev` teardown in `destroy_impl()`; (3) runtime opt-out `FDIT_BEN3_GRAPH_OFF=1` for honest same-binary ABBA benchmarking |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **42/42** PASS (`0` failed; **6/6** offline null/arg smoke + clean SKIP exit 0 without weights): 0-bit-diff (`uint32_t` bitwise equality across all `1024x1024` alpha pixels + identical `best` hypothesis) between `FDIT_BEN3_GRAPH_OFF=1` and default `GRAPH=ON` warm replay on `0xFF`-poisoned buffers for BOTH non-null `cudaStream_t` and legacy `nullptr`, dynamic `FDIT_BEN3_ATTN_BC64_OFF` & alt-pointer invalidation 0-bit-diff, **0 B** VRAM leak across 3 full `create -> 3x infer -> destroy` cycles; interleaved ABBA (`1024x1024`, 8 reps each): non-null stream **75.683 → 75.660 ms** (**1.000×**), legacy `nullptr` **75.704 → 75.687 ms** (**1.000×**), collapsing ~150 Stage-1A host kernel/cuBLASLt launches and `std::string`/`unordered_map` lookups into a single `cudaGraphLaunch` (eliminating host-thread launch jitter, especially beneficial on high-launch-overhead drivers like Windows WDDM).

---

## Wave FD-W30a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `c960b92`)

MoGe-2 Full-Body CUDA Graph Capture/Replay + Pinned LM Readback (fixed 4-slot LRU `cudaGraphExec_t` cache, zero-alloc captured region, pinned LM readback) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W30a (`c960b92`) | MoGe-2 Full-Body CUDA Graph Capture/Replay + Pinned LM Readback (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_cuda_graph.cpp`) | Captures the entire MoGe-2 body launch sequence into replayable `cudaGraphExec_t` instances — (1) fixed 4-slot LRU cache keyed on `(h, w, bh, bw, input_is_srgb, want_normal, want_mask, mode_bits, d_rgb_hwc, d_out_normal_f32_opt, d_out_mask_f32_opt, scratch_gen)` where `mode_bits` packs all 10 runtime env-var toggles so dynamic `setenv`/`unsetenv` never replays a stale graph and `scratch_gen` invalidates entries whenever `ensure()` reallocates any scratch slot; (2) hoisted `S_MASK_TMP` allocation before capture (zero `cudaMalloc` inside captured region), local `cur_xa`/`cur_xb` ping-pong pointers inside `launch_body`, lazy non-blocking `graph_stream` + `graph_ev` for legacy `stream == nullptr` callers, clean fail-fast (`FDIT_DEPTH_ERR_CUDA`) when an outer `cudaStreamIsCapturing` capture is active so the caller's outer graph stays valid, and pinned `64x64` LM readback buffers (`cudaHostAlloc` with graceful vector fallback) freed in `destroy_impl()`; (3) runtime opt-out `FDIT_MOGE2_GRAPH_OFF=1` for honest same-binary ABBA benchmarking |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **69/69** PASS (`0` failed): 0-bit-diff (`uint32_t` bitwise equality) across depth, normal, and mask at `592x592` for both non-null `cudaStream_t` and legacy `nullptr` (capture + warm replay on `0xFF`-poisoned buffers), dynamic `FDIT_MOGE2_W29E_OFF` cache invalidation, alt-pointer & `want_mask=false` (`S_MASK_TMP`) bit-exactness, outer-capture safety, **0 B** VRAM leak across 3 full `create -> 3x infer -> destroy` cycles; interleaved ABBA (`592x592`, 10 reps each): non-null stream **20.026 → 19.965 ms** (**1.003×**), legacy `nullptr` **19.970 → 19.954 ms** (**1.001×**), eliminating per-frame host `std::string` / `unordered_map` / ~300-kernel launch overhead (especially impactful on high-launch-overhead drivers like Windows WDDM).

---

## Wave FD-W29f Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `9585292`)

P0 Shared-Memory WAR Reduction Race Elimination (disjoint reduction slots for two-pass warp-block reductions in MoGe-2 LayerNorm/softmax, alpha-decoder row softmax, Z-Image LN-mod, and optical-fingerprint sum) — verified with **0 differing bits**:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29f (`9585292`) | P0 Shared-Memory WAR Reduction Race Elimination (`cuda/src/fdit_depth_moge2.cu`, `cuda/src/fdit_alpha_decoder.cu`, `cuda/src/fdit_zimage.cu`, `cuda/src/fdit_optical_fingerprint.cu`, `cuda/tests/test_moge2_smem_war_determinism.cpp`) | Eliminates shared-memory Write-After-Read (WAR) data races in two-pass warp-block reductions where Warp 0 could overwrite slot `[0]` in pass 2 before other warps finished reading the pass-1 broadcast (causing ~1-in-20 full-image non-determinism on `sm_120`) — (1) `k_ln` uses disjoint unused `red[4..7]` for pass-2 variance reduction (**0 extra barriers**, **0 B** extra SMEM, `22` regs, **0 B** spills on BOTH `sm_80` and `sm_120`); `k_softmax` uses disjoint `red_sum[8]` in both register fast path and general SMEM path (**0 extra barriers**, `64` B SMEM, `32/40` regs, **0 B** spills on both arches); (2) `ad_row_softmax_f32_to_f16_kernel` uses disjoint `s_sum[8]` (**0 extra barriers**, `31/32` regs, `64` B SMEM, **0 B** spills on both arches); (3) `zi_ln_mod_bf16` uses disjoint `red_var[32]` (**0 extra barriers**, `18/28` regs, `256` B SMEM, **0 B** spills on both arches); (4) `fp_sum256` captures `red[0]` followed by `__syncthreads()` so back-to-back `fp_sum256` calls in `fp_candidate_k` cannot race |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); `-Wall -Wextra -Werror` clean; **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **53/53** PASS (200/200 bit-exact `k_ln` launches at `T=1370, D=384`, `max_abs=3.337e-7` vs CPU FP64 + 40/40 consecutive live `592x592` MoGe-2 inferences after 256 MiB VRAM poison/free with 0 differing bits on depth, normal, and mask, 0 NaN/Inf, **0 B** VRAM leak across 3 create/infer/destroy cycles); multi-mode determinism stress against rebuilt `libferrite_dit.so` (**385/385**): **180/180** live `592x592` MoGe-2 inferences across all 6 modes (default, W29E_OFF, W29D_OFF, W29C_OFF, GEMM_TF32, ATTN_TF32 × 30 iters each) → **0 differing bits** (`0/174` diffs).

---

## Wave FD-W29e Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `9a9181c`)

MoGe-2 Sub-20ms Algebraic Level-4 Contraction Pack (exact-FP32 algebraic level-4 head contraction, fused bilinear resize + head post-op, packed uint32 BF16x2 epilogue stores) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29e (`9a9181c`) | MoGe-2 Sub-20ms Algebraic Level-4 Contraction Pack (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_sub18ms_pack.cpp`) | Three zero-spill pillars: (1) exact-FP32 algebraic level-4 head contraction `k_head_l4_fused_out` (**784 B** SMEM, `255` regs on `sm_80` / `182` regs on `sm_120`, **`0 B`** spills, **0.2240 ms** @ `P=350464 cout=3` = ~420 GB/s DRAM roofline) contracting `input_blocks.4` + `output_blocks.4` straight from `nout[4]` + `rtb` into raw, eliminating 3x level-4 GEMMs and `S_HX4` (**-42.78 MiB** at `592x592`); (2) fused bilinear resize + head post-op `k_resize_post_out` (`32` regs on `sm_80` / `37` regs on `sm_120`, **`0 B`** spills, `post_mode 0=remap_points / 1=normalize_l2 / 2=sigmoid` with exact same-size identity fast path) replacing 3x `k_resize_out` + post-op kernel pairs; plus dead `S_QH/S_KH/S_VH/S_SC` scratch elimination (**-13.9 MiB** at `592x592`); (3) packed uint32 BF16x2 epilogue stores via `moge2_pack_bf16x2` in `convt2x2_bf16_w16_impl<true>` / `k_convt2x2_bf16_w16_to_bf16` (`67` regs on `sm_80` / `80` regs on `sm_120`, **12,800 B** SMEM, **`0 B`** spills), halving BF16 epilogue store transactions with identical RN-to-even bits — ALL **`0 B`** stack frame / spill stores / spill loads on BOTH `sm_80` and `sm_120`; runtime opt-out `FDIT_MOGE2_W29E_OFF=1`, `-Wall -Wextra -Werror` clean, zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **47/47** PASS (head_l4 parity across `cout in {1,3}` × `P in {17,1024,350464}`, all 3 resize_post modes identity + bilinear, CUDA Graph capture/replay bit-exact on poisoned buffers, **0 B** VRAM leak across 3 create/infer/destroy cycles); MoGe-2 `592x592` E2E ABBA warm median **20.67 → 19.94 ms** (`20.6667 → 19.9393 ms`, **-0.73 ms**, **1.036×** over FD-W29d, **sub-20ms milestone achieved**, **2.105×** cumulative vs pre-W27 `41.98 ms`) with `depth_cosine = 1.0000000`, `normal_cosine = 1.0000000`, `mask_mae = 7.476e-5`; peak scratch VRAM **536 → 474 MiB** (**-62.00 MiB**, **-148.00 MiB** cumulative across W29c+W29d+W29e); runtime opt-out `FDIT_MOGE2_W29E_OFF=1` for honest same-binary ABBA.

---

## Wave FD-W29d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `f50aa38`)

MoGe-2 Sub-21ms Breakthrough Pack (fused resize + ImageNet normalize + im2col patch-embed feeding `k_gemm_bf16`, BF16-IO neck/head conv kernels) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29d (`f50aa38`) | MoGe-2 Sub-21ms Breakthrough Pack (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_sub20ms_pack.cpp`) | Fused resize + ImageNet normalize + im2col patch-embed `k_resize_norm_patch_im2col` (`40` regs on `sm_80` / `38` regs on `sm_120`, **`0 B`** spills) feeding directly into `k_gemm_bf16` (replaces the scalar stride-588 `k_patch_embed` loop); BF16-IO neck/head conv kernels — `k_convt2x2_bf16_w16_to_bf16` (`67` regs on `sm_80` / `79` regs on `sm_120`, **12,800 B** SMEM), `k_conv3x3_bf16_co64_w16_bf16_out` (`86` regs on `sm_80` / `96` regs on `sm_120`, **21,632 B** SMEM), `k_conv3x3_bf16_co64_w16_bf16_in` (`80` regs on `sm_80` / `97` regs on `sm_120`, **21,632 B** SMEM) — ALL **`0 B`** spills on BOTH `sm_80` and `sm_120`; runtime opt-out `FDIT_MOGE2_W29D_OFF=1`, zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes (**385/385** exact dynamic exports); live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **112/112** PASS (`16/16` im2col parity, `94/94` BF16-IO conv parity incl. exact bit-parity on unaligned `Ci=24`, CUDA Graph capture/replay bit-exact, **0 B** VRAM leak); MoGe-2 E2E ABBA warm median **23.93 → 20.96 ms** (**-2.97 ms**, **1.142×** over FD-W29c, **sub-21ms target MET**, **2.003×** cumulative vs pre-W27 `41.98 ms`) with `depth_cosine = 1.0000000`, `normal_cosine = 0.9999997`, `mask_mae = 3.798e-3`; peak scratch VRAM **560 → 538 MiB** (**-22.00 MiB**, **-86.00 MiB** cumulative across W29c+W29d); runtime opt-out `FDIT_MOGE2_W29D_OFF=1` for honest same-binary ABBA.

---

## Wave FD-W28k Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `214cfc9`)

BEN3 `Br=128, Bc=64` Pure-PTX BF16-IO FlashAttention-2 (`k_attn_bf16_io_bc64`: 8-warp, half the CTAs & KV iterations vs `Br=64, Bc=32`) — verified with **0 B** leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28k (`214cfc9`) | BEN3 `Br=128, Bc=64` BF16-IO FlashAttention-2 (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_attn_br128_bc64.cpp`) | 8-warp `Br=128, Bc=64` Pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` FlashAttention-2 (`dim3((T+127)/128, 12)` × `dim3(256)` — half the CTAs, half the KV iterations & online-softmax rescaling rounds vs `Br=64, Bc=32`), **18,432 B** SMEM, `121` regs on `sm_80` / `128` regs on `sm_120`, **`0 B`** spills on both arches, `sm < 80` scalar fallback; runtime opt-out `FDIT_BEN3_ATTN_BC64_OFF=1`, zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **65/65** PASS (`T in {17, 64, 65, 128, 129, 1029, 4101}`, exact OOB guard, CUDA Graph capture/replay bit-exact, **0 B** leak); standalone attention microbench (`T=4101`) **1.382 → 1.356 ms** (**1.019×**; 11-layer equiv **15.20 → 14.92 ms**); BEN3 `1024x1024` E2E ABBA warm median **75.81 → 75.58 ms** (**-0.23 ms**, cumulative **6.84×** vs original `516.9 ms`) with `alpha cosine = 0.9999999`, `mae = 0.0000037`; runtime opt-out `FDIT_BEN3_ATTN_BC64_OFF=1` added alongside preserved prior BEN3 opt-outs.

---

## Wave FD-W28j Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `e97f293`)

BEN3 RefineNet BF16 `S_P1` + BF16 RCU `S_RSZ` + `float4` `k_add3_vec4` (BF16 stage-1 output GEMM + raw-BF16 `output_conv1`, templated BF16→FP32 conv3x3, vectorized residual add) — verified with **0 B** leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28j (`e97f293`) | BEN3 RefineNet BF16 `S_P1` + BF16 RCU `S_RSZ` + `float4` `k_add3_vec4` (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_p1_rcu_bf16.cpp`) | Three zero-spill pillars (opt-out `FDIT_BEN3_P1_RCU_BF16_OFF=1`, zero public C ABI changes) — (1) RefineNet stage-1 BF16 output: `gemm_nobias_bf16_out_bf16` (`CUDA_R_16BF` output cached under `cplans key[5]=2`) + `uint4` 8-BF16 `k_bias_and_avgpool_bf16_vec4` (`30` regs on `sm_80` / `40` regs on `sm_120`, **`0 B`** spills) writing raw BF16 `output_conv1` (**-128.00 MiB** on `S_P1`); (2) `relu_out=1` conv1 + templated `<true,false>` `k_ben3_conv3x3_bf16_co64_bf16_to_f32` (`relu_in=0`, **-32.00 MiB** on `S_RSZ`); (3) vectorized `float4` `k_add3_vec4` (`25` regs on `sm_80` / `40` regs on `sm_120`, **`0 B`** spills) |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **60/60** PASS (**38/38** exact-int `0.0`, CUDA Graph capture/replay bit-exact, **0 B** leak); BEN3 `1024x1024` E2E ABBA warm median **77.72 → 75.83 ms** (**-1.89 ms**, **1.025×** over FD-W28i, cumulative **6.82×** vs original `516.9 ms`) with `alpha cosine = 1.000000`, `mae = 0.000001`; peak scratch VRAM **-160.00 MiB** (**-933 MiB** cumulative across W28e+f+g+h+i+j!); runtime opt-out `FDIT_BEN3_P1_RCU_BF16_OFF=1` added alongside preserved prior BEN3 opt-outs.

---

## Wave FD-W29c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `18e06e6`)

MoGe-2 Level-4 Fusion Pack (fused bilinear 2x upsample + XOR-swizzled pre-packed BF16 Conv3x3, exact-FP32 `float4` `k_uv_proj_add`, zero-`k_copy` level-4 head dispatch + exact-FP32 `float4` `k_head_out_c32`) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29c (`18e06e6`) | MoGe-2 Level-4 Fusion Pack (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_level4_fusion.cpp`) | Three fusion pillars (opt-out `FDIT_MOGE2_W29C_OFF=1`, `SM_80`+`SM_120`, `-Wall -Werror` clean, zero public C ABI changes) — (1) fused bilinear 2x upsample + XOR-swizzled pre-packed BF16 Conv3x3 `k_up2_conv3x3_bf16_co32_w16` (**12,416 B** SMEM, `62` regs on `sm_120` / `96` regs on `sm_80`, **`0 B`** spills) eliminating 4x `k_up2` passes (**-720 MB** DRAM/frame), shrinking `S_RTA` by **-64.00 MiB**, **2.229×** faster (`0.549 ms` vs `1.224 ms` @ `592x592`); (2) exact-FP32 `float4` `k_uv_proj_add` (`32` regs on BOTH `sm_80`/`sm_120`, **`0 B`** spills) replacing the `K=2` neck `input_blocks.{1..4}` GEMMs & eliminating neck level-4 `k_copy`; (3) zero-`k_copy` level-4 head dispatch + exact-FP32 `float4` `k_head_out_c32` (**`0 B`** spills) replacing 3x `95–98%`-empty `K=32, Cout in {1,3}` head output GEMMs |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **54/54** PASS (exact-int `0`-mismatch across 4 shapes incl. `296x296->592x592`, CUDA Graph capture/replay bit-exact, **0 B** VRAM leak); MoGe-2 E2E ABBA warm median **26.94 → 23.90 ms** (**-3.04 ms**, **1.127×** over FD-W29b, **1.76×** cumulative vs pre-W27 `41.98 ms`) with `depth_cosine = 0.9999999`, `normal_cosine = 0.9999999`, `mask_mae = 2.042e-4`; peak VRAM `811,139,072 → 744,030,208 B` (**-64.00 MiB**); **`0 B`** stack/local spills on BOTH `sm_80` and `sm_120`; runtime opt-out `FDIT_MOGE2_W29C_OFF=1` for honest same-binary ABBA.

---

## Wave FD-W28i Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `0793459`)

BEN3 End-to-End BF16-IO Mask-Head Pipeline (all 4 `mask_head` scratch buffers FP32 → raw `__nv_bfloat16` via zero-duplication templated conv helpers + `k_conv1x1_c32_to_1_sigmoid_bf16`) — verified with **0 B** leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28i (`0793459`) | BEN3 End-to-End BF16-IO Mask-Head Pipeline (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_maskhead_bf16_io.cpp`) | Switches all 4 BEN3 `mask_head` scratch buffers (`S_OC1`, `S_UPS`, `S_MH2`, `S_MH3`) from FP32 to raw `__nv_bfloat16` via zero-duplication templated helpers (`ben3_conv3x3_bf16_co64_impl`, `ben3_convt4_ps_bf16_co64_impl`, `ben3_conv3x3_bf16_co32_fast_impl`) + `k_conv1x1_c32_to_1_sigmoid_bf16` (`29` regs on `sm_80` / `32` regs on `sm_120`, **`0 B`** spills across all 5 new kernels on BOTH `sm_80` and `sm_120`) — opt-out `FDIT_BEN3_MASKHEAD_BF16_OFF=1`, `-Wall -Werror` clean, zero public C ABI changes |

Final state: Public C ABI unchanged by this wave — zero public C ABI changes; live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **82/82** PASS (**56/56** exact-int `0.0` bit-parity, CUDA Graph bit-exact on poisoned outputs, **0 B** leak); BEN3 `1024x1024` E2E ABBA warm median **79.28 → 77.71 ms** (**-1.57 ms**, **1.020×** over FD-W28h, cumulative **6.65×** vs original `516.9 ms`) with `alpha cosine = 1.000000`, `mae = 0.000000`, best 0 vs 0; peak scratch VRAM `3,159,949,312 → 2,757,296,128 B` (**-402,653,184 B = -384.00 MiB**, **-773 MiB** cumulative across W28e+f+g+h+i!); runtime opt-out `FDIT_BEN3_MASKHEAD_BF16_OFF=1` added alongside preserved prior BEN3 opt-outs.

---

## Wave FD-W29b Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `900b082`)

MoGe-2 High-Occupancy 64-Co XOR-Swizzled Pre-Packed BF16 Conv3x3 (`k_conv3x3_bf16_co64_w16`: `__launch_bounds__(256, 2)`, `4x2` warp grid, **`21,632 B`** SMEM down from `31,040 B`, 0-way bank-conflicted XOR swizzle, `uint4` raw-BF16 weight loads straight from `arena_bf16`) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29b (`900b082`) | MoGe-2 high-occupancy 64-Co BF16 Conv3x3 (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_conv3x3_co64.cpp`) | New `k_conv3x3_bf16_co64_w16` (`__launch_bounds__(256, 2)`, `4x2` warp grid, `BK=16` BF16 = `8` bf16x2 words per row, **`21,632 B`** SMEM down from `31,040 B`, mathematically 0-way bank-conflicted XOR swizzle `w ^ (hx & 4)` and `w ^ (cl & 4)`, `uint4` raw-BF16 weight loads straight from the FD-W29a `arena_bf16`, halved CTAs & halo DRAM traffic for `Co >= 64`) — **`0 B`** stack/local spills on BOTH `sm_80` (`86` regs) and `sm_120` (`90` regs); runtime opt-out `FDIT_MOGE2_CONV3X3_CO64_OFF=1` for honest same-binary ABBA |

Final state: Public C ABI unchanged by this wave — rebuilt `libferrite_dit.so` **385/385** exact dynamic C ABI exports (`0` compiler warnings); live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **75/75** PASS (`42/42` exact-integer `0.0` bit-parity across all 8 `(relu, add_res, pre_relu)` combos + tail shapes, `16/16` random-float sweep `mae <= 1e-6` / `max_abs <= 1e-5`, CUDA Graph capture/replay bit-exact, **`0 B`** VRAM leak across 3 create/infer/destroy cycles); standalone microbench vs `k_conv3x3_bf16_w16` **`1.206×`** (`74x74 256->256` `0.3599 -> 0.2985 ms`), **`1.226×`** (`148x148 128->128` `0.3271 -> 0.2669 ms`), **`1.296×`** (`296x296 64->64` `0.3679 -> 0.2839 ms`); MoGe-2 E2E ABBA warm median **29.8401 → 26.8888 ms** (**-2.95 ms**, **1.110×** over FD-W29a, **1.56×** cumulative vs pre-W27 `41.98 ms`) with `depth_cosine=1.0000000`, `normal_cosine=1.0000000`, `mask_mae=1.056e-04`.

---

## Wave FD-W28h Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `099a2cb`)

BEN3 Zero-Bubble Sub-80ms Completion Pack (zero-bubble async classifier head, 128-bit `float4` `k_bias_relu_vec4`, fused `k_pre_im2col_bf16`) — verified with **0 B** host/event/VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28h (`099a2cb`) | BEN3 Zero-Bubble Sub-80ms Completion Pack (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_zero_bubble_sub80ms.cpp`) | Three zero-spill pillars (opt-out `FDIT_BEN3_W28H_OFF=1`, zero compiler warnings, `SM_80`+`SM_120`, `NM_GLOBAL_T_CLEAN`, `STACK:0/LOCAL:0`) — (1) zero-bubble async classifier head: `k_bias_and_avgpool_vec4` (`40` regs on `sm_120`) fusing `refinenet1.out_conv.bias` + spatial avgpool in one `float4` pass while skipping the separate `268 MB` bias pass in `ffb`, plus single-block `k_classifier_head_3` (`42` regs) replacing 2 `M=1` cuBLASLt GEMMs + casts + ReLU, with pinned-host `h_logits_pinned` and `cudaEventRecord`/`cudaEventSynchronize` overlapped behind ~`14.7 ms` of `best`-independent `mask_head` trunk layers (`output_conv1` + `upsample_2x.0` + `upsample_2x.2`); (2) 128-bit `float4` `k_bias_relu_vec4` (`34` regs) for direct Conv1x1 outputs + gating of the redundant `k_add_kernel` in `ffb` under `!w28g`; (3) fused `k_pre_im2col_bf16` (`39` regs) writing the BF16 patch-embed directly from `d_rgb_hwc` into `S_ACT_BF16` feeding the precast BF16 GEMM (`S_IMG` & `S_PATCHES` never allocated → **`25,165,824 B (~24.00 MiB)`** peak scratch VRAM saved, **~389 MiB** cumulative across W28e+f+g+h!) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols (zero compiler warnings); live RTX 5060 Ti (`sm_120`, CUDA 13.2) verification **54/54** PASS (`alpha cosine=1.000000`, `mae=0.000000`, **0 B** host/event/VRAM leak); BEN3 `1024x1024` E2E ABBA warm median **80.57 → 79.35 ms** (**sub-80ms target MET**, vs W28g-with-add-gate `80.02 ms`, cumulative **6.51×** vs original `516.9 ms`); rebuilt `libferrite_dit.so` `test_ben3_resize_ps` **45/45** PASS warm median **79.44 ms** (**3.0525×** vs legacy `242.48 ms`, `fast vs GT cosine=0.999999`, `mae=0.000041`, **0 B** VRAM leak); **0 B** stack/local spills on BOTH `sm_80` and `sm_120`; runtime opt-out `FDIT_BEN3_W28H_OFF=1` added alongside preserved prior BEN3 opt-outs.

---

## Wave FD-W29a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `71ba7bb`)

MoGe-2 Load-Time Pre-Packed BF16 Weight Arena + `exp2f` FlashAttention-2 (load-time `arena_bf16` mirror with O(1) `w_bf16_of` offsets + raw-BF16 weight tensor-core kernels + single-instruction `exp2f` online softmax) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W29a (`71ba7bb`) | MoGe-2 BF16 weight arena + exp2f FlashAttention-2 (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_bf16_weights_exp2.cpp`) | Full MoGe-2 weight set pre-packed once at load time into a BF16 mirror arena (`arena_bf16`, `8`-element `16 B`-aligned offsets, `O(1)` pointer arithmetic via `w_bf16_of`, **`0 B`** VRAM leak) — zero runtime FP32→BF16 weight conversion & halved weight DRAM traffic; raw-BF16 weight tensor-core kernels: `k_gemm_bf16` (raw `W_bf16` `uint4` loads; **`qkv` `1.176×`**, **`fc1` `1.054×`**, **`fc2` `1.014×`**), `k_conv3x3_bf16_w16` (`56` regs on `sm_120`, `uint2` loads; **`1.023–1.042×`**), `k_convt2x2_bf16_w16` (`79` regs, `uint4` loads; **`1.231×`** @ `74×74 256→128`, **`1.101×`** @ `148×148 128→64`); plus `k_moge2_flash_attn_bf16` with preloaded `Q * (0.125 * log2(e))`, single-instruction `exp2f` online softmax, and scalar V shuffle (`__launch_bounds__(128, 5)`, **`0 B`** spills on BOTH `sm_80` and `sm_120`) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; live RTX 5060 Ti (`sm_120`) verification **30/30** PASS (`depth_cosine=1.0000000`, `normal_cosine=1.0000000`, `mask_mae=0.000e+00`, **`0 B`** VRAM leak); MoGe-2 E2E ABBA warm median (`FDIT_MOGE2_BF16_WEIGHTS_OFF=1` vs default `0`) **31.558 → 30.505 ms** (**-1.053 ms**, **1.035×**) with runtime opt-out `FDIT_MOGE2_BF16_WEIGHTS_OFF=1` for honest same-binary ABBA

---

## Wave FD-W28g Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `7aab9db`)

BEN3 4-Pillar Fusion Pack (Inter-Layer ViT `resid+LN`, FFB `k_add_resize_to_bf16`, `k_conv1x1_c32_to_1_sigmoid`, 2-Blocks/SM `k_ben3_conv3x3_bf16_co32_fast`) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28g (`7aab9db`) | BEN3 4-Pillar Fusion Pack (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_sub80ms_fusion.cpp`) | Four zero-spill fused pillars (opt-out `FDIT_BEN3_W28G_OFF=1`, zero compiler warnings, `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`, `STACK:0/LOCAL:0`) — inter-layer ViT `k_resid_scale_ln_bf16` fusion across layers `0..9` (reuses existing kernel, `-10` launches, `-252 MB` DRAM); `k_add_resize_to_bf16` (`30` regs on `sm_120` / `31` regs on `sm_80`, `0` barriers, `0 B` spills) fusing FFB `cur + tmpC` add + bilinear resize + BF16 cast straight into `S_ACT_BF16` feeding precast `out_conv` (`-8` launches, ~`900 MB` DRAM eliminated, **`S_RSZ` cut from `268.4 → 67.1 MB` = `-192.00 MiB` (`201,326,592 B`) peak scratch VRAM saved!**); `k_conv1x1_c32_to_1_sigmoid` (`34` regs on `sm_120` / `32` regs on `sm_80`, `132 B` SMEM, `0 B` spills) fusing `mask_heads.{best}.2` (`32 → 1 @ 1024x1024`) + bias + sigmoid (`-3` launches, `-200 MB` DRAM); 2-blocks/SM `k_ben3_conv3x3_bf16_co32_fast` (`__launch_bounds__(256, 2)`, `32 Co x 16 H x 16 W` XOR-swizzled, `127` regs on `sm_120` / `106` regs on `sm_80`, **27,776 B** SMEM, `0 B` spills, `#c3` repack of `mask_heads.{0,1,2}.0.weight` `Ci=64, Co=32`) accelerating `1024x1024 64→32` from **2.771 → 2.311 ms** (**1.199×**, `13.95 → 16.73 TFLOP/s`) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols (zero compiler warnings); **357/357** PASS (`275/275` exact-integer `0.0`, `63/63` random parity, `15/15` `k_add_resize_to_bf16`, `35/35` `k_conv1x1_c32_to_1_sigmoid`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000001`, **0 B** VRAM leak across 3 create/infer/destroy cycles); BEN3 `1024x1024` E2E ABBA warm median **83.06 → 80.57 ms** (**-2.49 ms**, **1.031×** over FD-W28f, cumulative **6.42×** vs original `516.9 ms`), rebuilt `libferrite_dit.so` `test_ben3_resize_ps` (`45/45` PASS) warm median **80.78 ms** (**2.9996×** vs legacy `242.31 ms`, `fast vs GT cosine=0.999999`, `mae=0.000041`), peak scratch VRAM saved **201,326,592 B (~192.00 MiB)** (`3,386,441,728 → 3,185,115,136 B`, cumulative **~365 MiB** scratch cut across W28e+W28f+W28g!); opt-out `FDIT_BEN3_W28G_OFF=1` added alongside preserved `FDIT_BEN3_ATTN_BF16_IO_OFF=1`, `FDIT_BEN3_VIT_FUSED_OFF=1`, `FDIT_BEN3_CONVT4_PS_LEGACY=1`, `FDIT_BEN3_CONV3X3_CO64_OFF=1`, `FDIT_BEN3_CONV3X3_LEGACY=1`, `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16\|tf32\|fp32`

---

## Wave FD-W28f Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `c9490d3`)

BEN3 Head-Major BF16-IO FlashAttention-2 (`k_qkv_split_rope_bf16` + `k_attn_bf16_io`) & Precast BF16 `o_proj` — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28f (`c9490d3`) | BEN3 Head-Major BF16-IO FlashAttention-2 & Precast BF16 `o_proj` (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_attn_bf16_io.cpp`) | Eliminates the LAST 11 FP32→BF16 activation casts (`o_proj`) across all 11 DINOv3 ViT layers; `k_qkv_split_rope_bf16` (`dim3(T) x dim3(384)`, `18` regs on `sm_120` / `20` regs on `sm_80`, `0` barriers, `0 B` spills) writes **head-major `[kHeads, T, kHd]` BF16** (`128 B` cache-line contiguous per row, `1.05 MB` K+V per head 100% L2-resident instead of `3 KB` strided thrashing); `k_attn_bf16_io` (`__launch_bounds__(128, 5)`, `96` regs / `5 blocks/SM`, **9,728 B** SMEM, `0 B` stack/local spills on BOTH `sm_80` and `sm_120`, `NM_GLOBAL_CLEAN`) loads K via raw `uint4` with zero FP32 conversion, transposes V with half the shuffles (`8` `lane^4` shuffles streamed through 1 scalar temp register + `__byte_perm`), runs single-instruction `exp2f` online softmax via `kAttnScaleLog2E` Q preload, and writes token-major `[T, kD]` BF16 directly into `actb` (`S_ACT_BF16`) feeding `gemm_bias_precast_bf16(o_proj)` (`S_O` never allocated at all; `S_Q/S_K/S_V` halved to BF16); live RTX 5060 Ti standalone attention microbenchmark (`T=4101`) **1.869 → 1.412 ms** (**1.324×**, 11-layer equiv **20.56 → 15.53 ms**, **-5.03 ms**), BEN3 `1024x1024` E2E ABBA warm median **89.21 → 82.90 ms** (**-6.31 ms**, **1.076×** over FD-W28e, cumulative **6.24×** vs original `516.9 ms`!), rebuilt `libferrite_dit.so` `test_ben3_resize_ps` (`45/45` PASS) warm median **83.13 ms** (**2.9228×** vs legacy `242.97 ms`, `fast vs GT cosine=0.999999`, `mae=0.000041`), peak scratch VRAM saved **33,554,432 B (~32.00 MiB)** (`3,420,061,696 → 3,386,507,264 B`) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols (zero compiler warnings); **131/131** PASS (unit parity across `T in {1,5,17,31,32,33,63,64,65,129,4101}`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000005`, **0 B** VRAM leak across 3 create/infer/destroy cycles); opt-out `FDIT_BEN3_ATTN_BF16_IO_OFF=1` added alongside preserved `FDIT_BEN3_VIT_FUSED_OFF=1`, `FDIT_BEN3_CONVT4_PS_LEGACY=1`, `FDIT_BEN3_CONV3X3_CO64_OFF=1`, `FDIT_BEN3_CONV3X3_LEGACY=1`, `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16\|tf32\|fp32`

---

## Wave FD-W28e Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `3883b53`)

BEN3 64-Co4 XOR-Swizzled Fused BF16 ConvT4x4 + 2x2 PixelShuffle (`k_ben3_convt4_ps_bf16_co64`) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28e (`3883b53`) | BEN3 64-Co4 XOR-Swizzled Fused BF16 ConvT4x4 + 2x2 PixelShuffle (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_bf16_convt4_co64.cpp`) | High-throughput 64-Co4 XOR-swizzled Pure-PTX BF16 `m16n8k16` zero-`im2col` fused kernel combining `ConvTranspose2d(k=4,s=2,p=1)` + `2x2` Pixel-Shuffle + Bias + ReLU for BEN3 `mask_head.upsample_2x.0` (`512x512`, `Ci=128 → Co=64`, `Co4=256`) (`__launch_bounds__(256, 2)`, `128` regs / `2 blocks/SM`, **24,192 B** SMEM with `u.sOut[8][16][33]` 128-byte full-warp coalesced flush, `0 B` stack/local spills (`STACK:0/LOCAL:0`), `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`) with load-time `#4p3` `[Co4, 9, Ci]` BF16 weight repack reusing `h->w3x3_bf16`; live RTX 5060 Ti standalone **5.7464 ms** (**26.9 TFLOP/s** sustained BF16→FP32 roofline), eliminating **1.48 GB** DRAM traffic and cutting **141 MB** peak scratch VRAM (`S_GCOL` `128 → 18.8 MB`, `S_UPS_TMP` `32 → 0 MB`); standalone ABBA warm E2E **92.81 → 92.74 ms** (**1.001×**), rebuilt `libferrite_dit.so` `test_ben3_resize_ps` (`45/45` PASS) warm median **89.46 ms** (**2.777×** vs legacy `248.40 ms`, cumulative **5.78×** vs original `516.9 ms`) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols (zero compiler warnings); **297/297** PASS (`264/264` exact-integer `0.0` error, FP64 ref parity, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000000`, **0 B** VRAM leak); opt-out `FDIT_BEN3_CONVT4_PS_LEGACY=1` added alongside preserved `FDIT_BEN3_VIT_FUSED_OFF=1`, `FDIT_BEN3_CONV3X3_CO64_OFF=1`, `FDIT_BEN3_CONV3X3_LEGACY=1`, `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16\|tf32\|fp32`; also clears `-Wcomment` warnings in `fdit_ben3.cu`

---

## Wave FD-W28d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `66112b1`)

BEN3 DINOv3 ViT Fused BF16 Pipeline (load-time fused QKV weights/biases + 4 zero-spill fused kernels + shared cached BF16 cuBLASLt plans) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28d (`66112b1`) | BEN3 DINOv3 ViT Fused BF16 Pipeline (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_vit_fused_bf16.cpp`) | Load-time fused `[3*kD, kD]` QKV weights & `[3*kD]` biases (`qkv#w` / `qkv#b`, 16B-aligned in `arena`/`arena_bf16`, **0 B** extra VRAM, `S_UP` reused as QKV output buffer); 4 zero-spill fused kernels (`SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`, `STACK:0/LOCAL:0`) — `k_ln_to_bf16` (25 regs, 3,088 B SMEM), `k_resid_scale_ln_bf16` (25 regs, 3,088 B SMEM), `k_qkv_split_rope` (24 regs, 0 barriers, `dim3(T) x dim3(384)`, zero div/mod), `k_gelu_to_bf16` (16 regs); `gemm_bias_precast_bf16` shares cached `{M,K,N}` BF16 cuBLASLt plans with zero redundant `k_f32_to_bf16` launches across all 11 ViT layers (~2.0 GB DRAM round-trips eliminated); live RTX 5060 Ti BEN3 `1024x1024` warm E2E ABBA **95.84 → 92.58 ms** (**-3.26 ms**, **1.035×** over FD-W28c unfused ViT, cumulative **5.58×** vs original `516.9 ms`) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; **95/95** PASS (unit parity of all 4 fused kernels vs FP64 CPU ref across `T in {1,5,17,4101}`, CUDA Graph capture/replay bit-exact, `alpha cosine=1.000000`, `mae=0.000002`, **0 B** VRAM leak across 3 create/infer/destroy cycles); opt-out `FDIT_BEN3_VIT_FUSED_OFF=1` added alongside preserved `FDIT_BEN3_CONV3X3_CO64_OFF=1`, `FDIT_BEN3_CONV3X3_LEGACY=1`, `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16|tf32|fp32`

---

## Wave FD-W28c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `2591bf4`)

BEN3 Sub-100ms Breakthrough — 64-Co Pure-PTX BF16 Tensor-Core Conv3x3 (`k_ben3_conv3x3_bf16_co64`) — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28c (`2591bf4`) | BEN3 64-Co Pure-PTX BF16 Tensor-Core Conv3x3 (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_bf16_conv3x3_co64.cpp`) | `64` Co × `8` H × `16` W tile (`__launch_bounds__(256, 2)`, `K_chunk=16`, `24,192 B` SMEM, 1-bit XOR bank-conflict-free swizzle, `128` regs, `0 B` stack/spills, `SM_80`+`SM_120`, `NM_GLOBAL_CLEAN`) + load-time `#c3` `[Co, 9, Ci]` zero-division coalesced repack of all 22 `Co > 32` decoder Conv3x3 tensors; ABBA microkernel vs FD-W28a 32-Co: `1024x1024 64->64` **5.3731 → 3.2976 ms** (**1.629×**, 23.4 TFLOP/s), `512x512 256->128` **10.0714 → 5.6962 ms** (**1.768×**, 27.1 TFLOP/s), `256x256 256->256` **5.0285 → 2.7917 ms** (**1.801×**, 27.7 TFLOP/s), `128x128 256->256` **1.1777 → 0.6799 ms** (**1.732×**, 28.4 TFLOP/s); live BEN3 `1024x1024` warm E2E ABBA **117.75 → 96.05 ms** (**-21.70 ms**, **1.226×** over FD-W28a, **1.429×** over im2col legacy `137.29 ms`, cumulative **5.38×** vs original `516.9 ms`) — sub-**100 ms** on consumer RTX 5060 Ti; **593/593** PASS (384/384 exact-integer `0.0` vs FP64 golden, `alpha cosine=1.000000`, `mae=0.000001` vs both `co32` and legacy, **0 B** leak across 3 create/infer/destroy cycles) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; opt-out `FDIT_BEN3_CONV3X3_CO64_OFF=1` added alongside preserved `FDIT_BEN3_CONV3X3_LEGACY=1`, `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, `FDIT_BEN3_PRECISION=bf16|tf32|fp32`

---

## Wave FD-W28a Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `3ef95e9`)

BEN3 Zero-`im2col` Pure-PTX BF16 `m16n8k16` Halo-Tiled Implicit-GEMM NCHW Conv3x3 — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W28a (`3ef95e9`) | BEN3 Zero-`im2col` Pure-PTX BF16 Halo-Tiled Implicit-GEMM NCHW Conv3x3 (`cuda/src/fdit_ben3.cu`, `cuda/tests/test_ben3_bf16_conv3x3.cpp`) | Replaces the `k_col_build_coal_bf16` + `cublasLt` BF16 GEMM + `k_bias_relu` chain across all 21 BEN3 decoder `Conv3x3 (K=3, s=1, p=1)` layers (`scratch.layer{1..4}_rn`, 7× `FFB` `RCU1`/`RCU2` `conv1`/`conv2`, `mask_head.output_conv1`, `mask_head.upsample_2x.2` `1024^2 64->64`, `mask_head.mask_heads.{best}.0` `1024^2 64->32`) with pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel `k_ben3_conv3x3_bf16`, eliminating ~5.5 GB/frame of `im2col` DRAM traffic and fusing `relu_in`, bias, and `relu_out` directly into one kernel: `32` Co × `8` H × `16` W (`128` pixels/block) output tile, `dim3(256)` (`8` warps — 1 full 16-pixel tile row per warp, `acc[4][4]` FP32 accumulators), `100%` coalesced NCHW input loads into `sIn[10][18][20]` (`14,400 B`, zero padding, NaN-safe `relu_in`) + `100%` coalesced BF16 weight loads from `w_bf16_of` into `u.sW[32][9][20]` unioned with `u.sOut[32][8][17]` (`23,040 B`) = **37,440 B** total static SMEM for `100%` coalesced NCHW output writes, **104** registers, **0 B** stack frame / **0 B** spills (`STACK:0/LOCAL:0`), `sm<80` scalar fallback, quad-arch `sm_80` + `sm_120` verified — live RTX 5060 Ti sustained microkernel throughput: `1024x1024 64->64` **5.38 ms** (**14.34 TFLOP/s**), `1024x1024 64->32` **2.77 ms** (**13.95 TFLOP/s**), `512x512 256->128` **10.09 ms** (**15.32 TFLOP/s**), `256x256 256->256` **5.02 ms** (**15.38 TFLOP/s**); live BEN3 `1024x1024` 116M-param DINOv3+DPT warm E2E ABBA (`FDIT_BEN3_CONV3X3_LEGACY=1` vs default `0`) **137.34 → 117.62 ms** (**-19.72 ms / 1.168×** over FD-W26s; cumulative **4.39×** vs pre-FD-W26i `516.9 ms`; **2.136×** vs full `FDIT_BEN3_DECODER_LEGACY=1` `252.04 ms`), `alpha cosine = 1.000000` (vs legacy), `mae = 0.000001`, fast vs GT cosine `0.999996` / mae `0.000066`, FP32 exact identity cosine `1.00000000` / mae `0.00000000`, `0` NaN/Inf, **579/579** PASS (`test_ben3_bf16_conv3x3` **534/534** incl. 384/384 exact-integer + 112/112 BF16-rounded + NaN isolation + CUDA Graph replay + E2E ABBA; `test_ben3_resize_ps` **45/45**) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_BEN3_CONV3X3_LEGACY=1` opt-out preserved alongside `FDIT_BEN3_DECODER_LEGACY=1`, `FDIT_BEN3_FP32_EXACT=1`, and `FDIT_BEN3_PRECISION=bf16|tf32|fp32`.

---

## Wave FD-W27d Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `5fb43ee`)

MoGe-2 Pure-PTX BF16 Tensor-Core Transposed-Conv2x2 + Fused Dual-GEMM Encoder Projection — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W27d (`5fb43ee`) | MoGe-2 Pure-PTX BF16 Tensor-Core Transposed-Conv2x2 + Fused Dual-GEMM Encoder Projection (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_bf16_convt_encproj.cpp`) | Replaces the TF32 MoGe-2 transposed-conv and encoder-projection paths with pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernels `k_convt2x2_bf16` (`32x64` output tile = `4` sub-phases x `16` output rows x `64` spatial cells, `dim3(ceildiv(Co,16), ceildiv(Hw*Ww,64))` x `dim3(128)` (4 warps), `BK = 32` BF16 packed into `bf16x2`, identical **12,800 B** SMEM as TF32 `k_convt2x2`, **80** regs, **0 B** stack/spills) and `k_enc_proj_bf16` (fused dual-GEMM spatial patch tokens + broadcast CLS token + bias, `64x64` output tile, `dim3(ceildiv(Co,64), ceildiv(P,64))` x `dim3(128)`, `BK = 32` BF16 packed into `bf16x2`, identical **10,240 B** SMEM as TF32 `k_enc_proj`, **68** regs, **0 B** stack/spills), completing 100% Pure-PTX BF16 Tensor-Core coverage across all 5 MoGe-2 compute kernels (`k_moge2_flash_attn_bf16`, `k_gemm_bf16`, `k_conv3x3_bf16`, `k_convt2x2_bf16`, `k_enc_proj_bf16`); both with `sm<80` scalar fallback, runtime opt-outs `FDIT_MOGE2_CONVT_TF32=1` / `FDIT_MOGE2_ENCPROJ_TF32=1`, `fdit_w25k_*`, `fdit_w26g_*`, and `fdit_w26c_*` TF32 bridges untouched — live RTX 5060 Ti (`sm_120`, CUDA 13.2, 2026-12-10) interleaved ABBA vs TF32: `k_convt2x2_bf16` **0.1006 → 0.0693 ms** (**1.451×**; ~**5.1×** vs W25k ref `0.359 ms`) @ `74x74 Ci=256 Co=128` & **0.1096 → 0.0751 ms** (**1.460×**; ~**4.7×** vs W25k ref `0.354 ms`) @ `148x148 Ci=128 Co=64`; `k_enc_proj_bf16` **0.0423 → 0.0274 ms** (**1.542×**; ~**8.9×** vs pre-W26c ref `0.245 ms`) @ `P=576` & **0.0555 → 0.0376 ms** (**1.474×**; ~**15.5×** vs pre-W26c ref `0.584 ms`) @ `P=1369`; live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518×518) warm median **39.56 → 30.80 ms** (**1.284×** vs all-TF32; cumulative `41.98 → 38.85 (FD-W27a) → 37.34 (FD-W27b) → 31.26 (FD-W27c) → 30.80 ms (FD-W27d)`), `depth_cosine = 1.000000`, `normal_cosine = 0.999999` [BF16 vs TF32-all], `depth_cosine = 1.000000` / `normal_cosine = 1.000000` [BF16 vs CONVT-only], `0` NaN/Inf, **0 B** VRAM leak across 3 cycles; **260/260** PASS (`test_moge2_bf16_convt_encproj` **133/133** + `test_moge2_convt2x2_tf32` **70/70** + `test_moge2_encproj` **57/57**) |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_MOGE2_CONVT_TF32=1` and `FDIT_MOGE2_ENCPROJ_TF32=1` opt-outs preserved, `fdit_w25k_*`, `fdit_w26g_*`, and `fdit_w26c_*` TF32 bridges untouched.

---

## Wave FD-W27c Verified Milestone — Live RTX 5060 Ti 16GB (`sm_120`) (HEAD `54306a6`)

MoGe-2 Pure-PTX BF16 Tensor-Core Halo-Tiled Conv3x3 Implicit-GEMM — verified with **0 B** VRAM leak:

| Wave | Module | Verified Result |
|---|---|---|
| FD-W27c (`54306a6`) | MoGe-2 Pure-PTX BF16 Tensor-Core Halo-Tiled Conv3x3 Implicit-GEMM (`cuda/src/fdit_depth_moge2.cu`, `cuda/tests/test_moge2_bf16_conv3x3.cpp`) | Replaces the TF32 MoGe-2 Conv3x3 path with pure-PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel `k_conv3x3_bf16`: same `dim3(ceildiv(Co,32), ceildiv(Ww,8), ceildiv(Hh,8))` x `dim3(128)` (4 warps) geometry, `acc[4][4]` FP32 accumulators, and identical **31,040 B** SMEM (`sIn[10][10][20]` + `sW[32][9][20]`, pad-4 = 0-way bank conflicts) as TF32 `k_conv3x3`, but `BK = 32` BF16 elements packed into 16 `uint32_t` `bf16x2` words per row (`moge2_pack_bf16x2` promoted to single file-scope definition beside `cvt_tf32`), halving `__syncthreads()` barriers and doubling Tensor-Core throughput across all neck & head Conv3x3 layers; all 8 `(relu, add_res, pre_relu)` combos, `sm<80` scalar fallback, runtime opt-out `FDIT_MOGE2_CONV3X3_TF32=1`, `fdit_w25b_*` and `fdit_w26f_*` TF32 bridges untouched, **62** registers (down from 64 TF32), **0 B** stack frame / **0 B** spills (`STACK:0/LOCAL:0`), `NM_GLOBAL_CLEAN`. Live RTX 5060 Ti (`sm_120`, CUDA 13.2) interleaved ABBA microkernel vs TF32 `k_conv3x3`: `148x148 Ci=128 Co=128` **0.5185 → 0.3906 ms** (**1.327×** vs TF32; **~11.6×** vs original naive kernel), `296x296 Ci=64 Co=64` **0.5714 → 0.4579 ms** (**1.248×** vs TF32; **~10.0×** vs original naive kernel), `592x592 Ci=32 Co=32` **0.6941 → 0.5996 ms** (**1.158×** vs TF32); live E2E MoGe-2 (`moge2_vits_fp16.safetensors`, 518×518) warm median **37.50 → 31.26 ms** (`FDIT_MOGE2_CONV3X3_TF32=1` vs default BF16; cumulative `41.98 → 38.85 (FD-W27a) → 37.34 (FD-W27b) → 31.26 ms (FD-W27c)`), `depth_cosine = 1.000000`, `normal_cosine = 1.000000`, `0` NaN/Inf, **0 B** VRAM leak across 3 cycles; **450/450** PASS (`test_moge2_bf16_conv3x3`) + **215/215** PASS (`test_moge2_conv3x3_tf32`) = **665/665** total. |

Final state: Public C ABI unchanged by this wave — **385/385** exact dynamic `FDIT_API` exports in rebuilt `libferrite_dit.so`, **0** leaked symbols; `FDIT_MOGE2_CONV3X3_TF32=1` opt-out preserved, `fdit_w25b_*` and `fdit_w26f_*` TF32 bridges untouched.

---

## 1. Multi-Resolution T2I Matrix — `RTX 5060 Ti 16GB` (`sm_120`)

All cases run **2 independent cold-process executions** (`--seed 42`, `4` Euler steps, `FDIT_NVFP4_1PASS=1`, real Qwen3 prompt embeddings, zero-dep RFC-2083 PNG output). Times report `min(run1, run2)`; SHA-256 compares the full output PNG file byte-for-byte.

### 1.1 `FLUX.3 NVFP4` (`3.5 GiB`, `--prog-ramp`, `txt_len=80`)

| Resolution | Latent (`H×W`) | Img Tokens | VAE Tiles | DiT (`ms`) | VAE Decode (`ms`) | Resident `DiT+VAE` (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM (`MiB`) | PNG Write (`ms`) | Det (`r1==r2`) | NaN/Inf | PNG SHA-256 (`[0:12]`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| `512x512` | `32×32` | `1,024` | `1x1` | `208.9` | `33.4` | **`242.3`** | `846.2` | `3,489.6` | `0.8` | PASS | `0` | `2a6384e690ce` |
| `768x768` | `48×48` | `2,304` | `1x1` | `445.4` | `74.0` | **`519.4`** | `1,130.5` | `3,607.6` | `1.8` | PASS | `0` | `6c88eb9ae123` |
| `1024x1024` | `64×64` | `4,096` | `1x1` | `862.5` | `130.5` | **`993.0`** | `1,602.0` | `3,785.6` | `2.9` | PASS | `0` | `ae6f84a9d3f9` |
| `832x1216` | `76×52` | `3,952` | `1x2` | `830.3` | `255.0` | **`1,085.3`** | `1,709.2` | `3,769.6` | `2.4` | PASS | `0` | `89e6af3ad715` |
| `1216x832` | `52×76` | `3,952` | `2x1` | `829.9` | `249.3` | **`1,079.2`** | `1,686.5` | `3,769.6` | `2.4` | PASS | `0` | `d7c0d48f50df` |
| `1344x768` | `48×84` | `4,032` | `2x1` | `860.1` | `263.8` | **`1,123.9`** | `1,748.3` | `3,785.6` | `2.6` | PASS | `0` | `7646456c6beb` |
| `1920x1088` | `68×120` | `8,160` | `3x2` | `2,102.3` | `838.7` | **`2,941.0`** | `3,556.7` | `4,175.6` | `10.1` | PASS | `0` | `33405253878d` |
| `1536x1536` | `96×96` | `9,216` | `2x2` | `2,475.3` | `600.5` | **`3,075.8`** | `3,853.8` | `4,279.6` | `10.7` | PASS | `0` | `645e9cc313f4` |
| `2048x2048` | `128×128` | `16,384` | `3x3` | `5,801.0` | `1,243.6` | **`7,044.6`** | `7,972.0` | `4,961.6` | `9.9` | PASS | `0` | `d9e675bf01dd` |

*Note on resident `1024×1024` oracle benchmark (`K-22` stacked, pre-warmed resident VAE): `865.6 ms` DiT + `127.57 ms` VAE = **`993.17 ms` (`0.993 s`)**; isolated `FP16` VAE min **`127.27 ms` (`4.48×` PyTorch+cuDNN)**, `BF16` VAE min **`157.37 ms`**; best cold-to-PNG recorded **`1,589.0 ms` (`1.589 s`)** (`K-21`).*

### 1.2 `FLUX.2 [klein] 9B NVFP4` (`5.6 GiB`) & `9B KV INT8 ConvRot` (`8.8 GiB`, `--attn sol --sol-tau 0.25`)

| Model | Resolution | `txt` | Latent (`H×W`) | VAE Tiles | DiT (`ms`) | VAE Decode (`ms`) | Resident `DiT+VAE` (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM (`MiB`) | Det (`r1==r2`) | NaN/Inf | PNG SHA-256 (`[0:12]`) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| `FLUX.2 9B NVFP4` | `1024x1024` | `128` | `64×64` | `1x1` | `1,284.5` | `130.8` | **`1,415.3`** | `2,454.7` | `6,649.6` | PASS | `0` | `0c09fa96f722` |
| `FLUX.2 9B NVFP4` | `512x512` | `512` | `32×32` | `1x1` | `430.8` | `33.0` | **`463.8`** | `1,481.4` | `6,301.6` | PASS | `0` | `3f1305174bee` |
| `FLUX.2 9B NVFP4` | `768x768` | `512` | `48×48` | `1x1` | `805.1` | `74.0` | **`879.1`** | `1,886.1` | `6,471.6` | PASS | `0` | `14b537428dc4` |
| `FLUX.2 9B NVFP4` | `1024x1024` | `512` | `64×64` | `1x1` | `1,402.2` | `130.8` | **`1,533.0`** | `2,553.1` | `6,705.6` | PASS | `0` | `6f79930474dc` |
| `FLUX.2 9B NVFP4` | `832x1216` | `512` | `76×52` | `1x2` | `1,361.9` | `255.3` | **`1,617.2`** | `2,628.4` | `6,695.6` | PASS | `0` | `b57d671bbd94` |
| `FLUX.2 9B NVFP4` | `1216x832` | `512` | `52×76` | `2x1` | `1,361.8` | `248.0` | **`1,609.8`** | `2,623.2` | `6,695.6` | PASS | `0` | `95142442b72b` |
| `FLUX.2 9B NVFP4` | `1344x768` | `512` | `48×84` | `2x1` | `1,399.7` | `262.7` | **`1,662.4`** | `2,673.1` | `6,705.6` | PASS | `0` | `c98093f64c07` |
| `FLUX.2 9B NVFP4` | `1920x1088` | `512` | `68×120` | `3x2` | `3,077.2` | `834.3` | **`3,911.5`** | `4,925.8` | `7,245.6` | PASS | `0` | `bfefff3eaf95` |
| `FLUX.2 9B NVFP4` | `1536x1536` | `512` | `96×96` | `2x2` | `3,581.8` | `600.0` | **`4,181.8`** | `5,196.0` | `7,385.6` | PASS | `0` | `d00700b284df` |
| `FLUX.2 9B KV INT8` | `1024x1024` | `512` | `64×64` | `1x1` | `2,112.4` | `130.8` | **`2,243.2`** | `3,767.7` | `10,857.6` | PASS | `0` | `9dca9a8e98e6` |
| `FLUX.2 9B NVFP4` | `2048x2048` | `512` | `128×128` | `3x3` | `7,525.0` | `1,242.1` | **`8,767.1`** | — | `8,323.6` | PASS | `0` | `6652fc2b8416` |

*`FLUX.2 [klein] 9B KV` (`INT8 ConvRot`, `425` tensors, `I8=112, BF16=9`, `9,002.5 MiB` weights) loads and runs natively out of the box via `FDIT_ARCH_FLUX2` (`2.11 s` DiT, `3.77 s` cold-to-PNG, bit-exact deterministic). Multi-reference KV-cache editing is now supported natively via Ref-KV attach (`--ref-latent` / `.fditkv` banks; see README showcase #5).*

### 1.3 `4096×4096` (`16.78 MP`) Zero-cuDNN Hann-Tiled VAE Matrix (`RTX 5060 Ti`)

Decoded from a `[1, 128, 256, 256]` BF16 latent with global FP32 GroupNorm sync (`--vae-sync-gn 1`), `2×` independent runs:

| Grid Config | Tile / Overlap (latent) | Decode (`ms`) | PNG Write (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM (`MiB`) | Det (`r1==r2`) | PNG SHA-256 (`[0:12]`) |
|---|---|---:|---:|---:|---:|:---:|---|
| `5x5` Hann | `64 / 12` | **`3,316.3`** | `41.3` | `3,593.2` | **`1,051.6`** | PASS | `8676c24333a3` |
| `7x7` Hann | `48 / 12` | **`3,636.5`** | `32.3` | `3,908.7` | **`711.6`** | PASS | `88f4a20bcc61` |
| `7x7` Hann | `44 / 8` | **`3,046.1`** | `30.6` | `3,314.6` | **`641.6`** | PASS | `b00c97186cd7` |

*Isolated resident `7×7 (44/8)` `K-22d` benchmark reached **`3,027.3 ms`** (`-31.2 ms` vs `K-21`). `7×7 (44/8)` cuts peak VRAM to **`641.6 MiB`** (`-410 MiB` vs `5×5`), fitting comfortably on 4–6 GB GPUs.*

### 1.4 Optional Stage-1 Text Encoder Telemetry (Python / ComfyUI, Isolated Subprocess)

| Family | Text Encoder Checkpoint | Output Shape | Load (`ms`) | Steady Encode (`ms`) | Peak Torch Alloc (`MiB`) |
|---|---|---|---:|---:|---:|
| `FLUX.3` | `qwen3vl_4b_int8_convrot.safetensors` (`4.6 GiB`) | `[1, 80..160, 20480]` | `3,015.0` | `157.9 – 201.9` | `4,817.5` |
| `FLUX.2` | `qwen_3_8b_fp8mixed.safetensors` (`8.1 GiB`) | `[1, 512, 12288]` | `5,030.1` | `665.4 – 688.1` | `8,600.3` |

---

## 2. Multi-Resolution Image-to-Image (I2I) Stress Matrix (`RTX 5060 Ti 16GB`)

Source RGB image encoded with `flux2-vae.safetensors` (PyTorch reference encoder, unloaded prior to C++ stage) → `ferrite_dit_cli --init-latent <x0.bin> --denoise <d> --steps 4 --seed 42` → zero-cuDNN C++ Hann-tiled VAE decode (`2×` deterministic runs per case).

> **Note on VAE-Encode:** The standalone C++ library now ships the native FLUX.2 VAE **Encoder + Decoder** (`86.5 ms` encode, `cos = 0.9999` vs PyTorch reference; `8K` O(1) row-strip streaming at `0.889 GiB`). Historical runs above encoded source images in PyTorch `flux2-vae` (`~165 ms` warm at `1216×832`, `~479 ms` at `1536²`, `~1,089 ms` at `2048²`) or reused latents from `--save-latent`; both paths remain supported.

| Model | Resolution | Denoise | VAE Enc (`ms`)* | DiT (`ms`) | VAE Dec (`ms`) | Resident `DiT+Dec` (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM (`MiB`) | `cos(out, x0)` | Det | NaN/Inf | PNG SHA-256 (`[0:12]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---|
| `FLUX.3 NVFP4` | `1024x1024` | `0.35` | `504.5` | `865.7` | `130.5` | **`996.2`** | `1,560.8` | `3,953.2` | `0.9793` | PASS | `0` | `d96c4f36eff8` |
| `FLUX.3 NVFP4` | `1024x1024` | `0.55` | `504.5` | `868.9` | `130.7` | **`999.6`** | `1,566.4` | `3,953.2` | `0.9688` | PASS | `0` | `00af5a04d044` |
| `FLUX.3 NVFP4` | `1024x1024` | `0.75` | `504.5` | `869.9` | `130.9` | **`1,000.8`** | `1,572.3` | `3,953.2` | `0.9483` | PASS | `0` | `07d0ff072df1` |
| `FLUX.3 NVFP4` | `1216x832` | `0.35` | `165.0` | `831.6` | `248.8` | **`1,080.4`** | `1,645.9` | `3,937.2` | `0.9023` | PASS | `0` | `5cedcb1ac503` |
| `FLUX.3 NVFP4` | `1216x832` | `0.55` | `165.0` | `831.3` | `249.3` | **`1,080.6`** | `1,648.3` | `3,937.2` | `0.7682` | PASS | `0` | `0ef85b27d8a2` |
| `FLUX.3 NVFP4` | `1216x832` | `0.75` | `165.0` | `833.0` | `249.8` | **`1,082.8`** | `1,647.8` | `3,937.2` | `0.5921` | PASS | `0` | `2429c0e76298` |
| `FLUX.3 NVFP4` | `1536x1536` | `0.35` | `478.3` | `2,478.5` | `599.5` | **`3,078.0`** | `3,649.3` | `4,447.2` | `0.8993` | PASS | `0` | `f45978245a62` |
| `FLUX.3 NVFP4` | `1536x1536` | `0.55` | `478.3` | `2,483.5` | `600.4` | **`3,083.9`** | `3,652.4` | `4,447.2` | `0.7654` | PASS | `0` | `97aaa7ab8c12` |
| `FLUX.3 NVFP4` | `1536x1536` | `0.75` | `478.3` | `2,486.5` | `600.3` | **`3,086.8`** | `3,657.0` | `4,447.2` | `0.5985` | PASS | `0` | `6b5e9fc103e4` |
| `FLUX.3 NVFP4` | `2048x2048` | `0.55` | `1088.7` | `5,790.5` | `1,241.5` | **`7,032.0`** | `7,611.4` | `5,129.2` | `0.7698` | PASS | `0` | `ab7f50e54420` |
| `FLUX.2 9B NVFP4` | `1024x1024` | `0.35` | `349.5` | `1,411.9` | `130.4` | **`1,542.3`** | `2,506.4` | `6,873.2` | `0.9764` | PASS | `0` | `c041f58672ad` |
| `FLUX.2 9B NVFP4` | `1024x1024` | `0.55` | `349.5` | `1,413.8` | `130.3` | **`1,544.1`** | `2,516.3` | `6,873.2` | `0.9591` | PASS | `0` | `b26a69dbf521` |
| `FLUX.2 9B NVFP4` | `1024x1024` | `0.75` | `349.5` | `1,412.4` | `130.4` | **`1,542.8`** | `2,509.6` | `6,873.2` | `0.9280` | PASS | `0` | `31cd45ac1b0d` |
| `FLUX.2 9B NVFP4` | `1216x832` | `0.35` | `165.0` | `1,368.9` | `248.7` | **`1,617.6`** | `2,585.3` | `6,863.2` | `0.9030` | PASS | `0` | `aa1b0f943c07` |
| `FLUX.2 9B NVFP4` | `1216x832` | `0.55` | `165.0` | `1,369.6` | `247.3` | **`1,616.9`** | `2,585.4` | `6,863.2` | `0.7631` | PASS | `0` | `0d0083b9eaed` |
| `FLUX.2 9B NVFP4` | `1216x832` | `0.75` | `165.0` | `1,365.4` | `248.6` | **`1,614.0`** | `2,582.3` | `6,863.2` | `0.5904` | PASS | `0` | `8931641d6a84` |

*`1024×1024` VAE-encode (`349.5–504.5 ms`) includes initial first-call PyTorch cuDNN autotune; subsequent `1216×832` (`~1.01 MP`, same pixel count) measures `165.0 ms` warm.*

*Monotonic latent fidelity: `cos(out, x0)` decreases smoothly with `denoise` across every resolution (e.g. `1216×832`: `0.9023 → 0.7682 → 0.5921` on `FLUX.3`, `0.9030 → 0.7631 → 0.5904` on `FLUX.2 9B`), and all 3 strengths produce distinct SHA-256 outputs while each strength is `100%` bitwise reproducible across repeats.*

---

## 3. Low-VRAM PCIe Block Streaming (`fdit_pinned_ring`, `1024×1024`, 4-Step SOL)

Measured on `RTX 5060 Ti` (`FDIT_NVFP4_1PASS=1`) simulating 4–8 GB consumer GPUs:

| Configuration | Env Flag | DiT 4-Step (`ms`) | Peak DiT VRAM (`MiB`) | Target GPU Tier |
|---|---|---:|---:|---|
| `FLUX.3 NVFP4 stream=2 (all blocks)` | `FDIT_STREAM_BLOCKS=2` | `1,504.9` | **`1,289.6`** | 4–6 GB GPUs |
| `FLUX.2 9B NVFP4 stream=1 (single blocks)` | `FDIT_STREAM_BLOCKS=1` | `2,075.8` | **`4,195.6`** | 6–8 GB GPUs |

---

## 4. Memory Safety & Repeated-Cycle Zero-Leak Verification

### 4.1 In-Process 3-Cycle `cudaMemGetInfo` Audit (`RTX 5060 Ti 16GB`, `c0edc7a`)

| Component | Cycle 1 Delta | Cycle 2 Delta | Cycle 3 Delta | Used After (`MiB`) |
|---|---:|---:|---:|---:|
| `FditFlux3Engine` (`create → forward → destroy`) | `+4,194,304 B` *(1-time cuBLASLt init)* | **`0 B`** | **`0 B`** | `167.56` |
| `FditFlux2Vae` (`create → decode → destroy`) | **`0 B`** | **`0 B`** | **`0 B`** | `165.56` |

### 4.2 Unfiltered `compute-sanitizer --tool memcheck` (`A100-SXM4-40GB`, `sm_80`, `4ebc911`)

| Test | Flags | Elapsed | Result |
|---|---|---:|---|
| `fwht256` | `--error-exitcode 99` | `6.58 s` | `ERROR SUMMARY: 0 errors` |
| `sage_smoke` (`N=256, 300`) | `--error-exitcode 99` | `0.75 s` | `ERROR SUMMARY: 0 errors` |
| `vae_auto` (`64×64`) | `--error-exitcode 99` | `2.38 s` | `ERROR SUMMARY: 0 errors` |
| `vae_wino` (`64×64`) | `--error-exitcode 99` | `2.38 s` | `ERROR SUMMARY: 0 errors` |
| `vae_igemm` (`64×64`) | `--error-exitcode 99` | `2.48 s` | `ERROR SUMMARY: 0 errors` |
| `vae_leak3_full` (`64×64` ×3) | `--leak-check full` | `2.53 s` | **`0 errors · 0 bytes leaked in 0 allocations`** |

---

## 5. Certified Datacenter Reference — `NVIDIA A100-SXM4-40GB` (`sm_80`, `1410 MHz` locked, `4ebc911`)

Single-arch `sm_80` Release build (`0` warnings, exact `FDIT_API` export count, **`112/112 STACK:0 & LOCAL:0`**). Runtime auto-selects `BF16 C32F` (`cc=8.0`). All runs deterministic (`r1_vs_r2_nz = 0`).

### 5.1 Zero-cuDNN BF16 VAE (Synthetic Seed-42 Xavier BF16 Weights, `94.76 MiB`)

| Mode / Resolution | Tiles | Cold (`ms`) | Min (`ms`) | Med (`ms`) | Scratch (`MiB`) | Peak VRAM (`MiB`) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| `1024² auto` (tuned) | `1×1` | `142.62` | **`71.88`** | `71.90` | `837.0` | `1,373.9` | **`1.85×`** *(vs `132.62 ms`)* |
| `1024² auto` (`NO_TUNE=1`) | `1×1` | `86.99` | **`72.46`** | `72.53` | `837.0` | `1,371.9` | `0/3,145,728` diff bytes |
| `1024² wino` (tuned) | `1×1` | `122.97` | `78.43` | `78.47` | `837.0` | `1,373.9` | — |
| `1024² igemm` (tuned, fused GN-32) | `1×1` | `112.15` | `83.74` | `84.11` | `837.0` | `1,373.9` | — |
| `4096² 5×5 auto Hann` (`64/12`) | `5×5` | `1,958.50` | **`1,909.44`** | `1,922.28` | `837.0` | `1,387.9` | — |
| `4096² 7×7 auto Hann` (`48/12`) | `7×7` | `2,089.76` | **`2,027.37`** | `2,028.17` | `495.3` | **`1,047.9`** | `-340.0 MiB` vs `5×5` |

### 5.2 Kernel Microbenchmarks (`1410 MHz` locked)

| Kernel | Shape | Latency (`ms`) | Throughput / BW | Quality / Parity |
|---|---|---:|---:|---|
| `SageAttn-2` (`fdit_sage_attn_qkv_bf16`) | `N=4608, H=24` | **`1.346`** | **`193.9 TFLOP/s`** (`1.82×` vs FA-2 `2.443 ms`) | `cos=0.999987`, `0` NaN |
| `SageAttn-2` (`fdit_sage_attn_qkv_bf16`) | `N=4608, H=32` | **`1.816`** | **`191.6 TFLOP/s`** (`1.79×` vs FA-2 `3.252 ms`) | `cos=0.999987`, `0` NaN |
| `convrot_quant_i8` | `M=16640, K=3072` | `0.126` | **`1,220.9 GB/s`** (`78.5%` HBM2) | `max_qdiff=0, cos=1.0` |
| `adaln+convrot+quant_i8` (3-fused) | `M=16640, K=3072` | `0.207` | `742.6 GB/s` (`47.8%` HBM2) | `max_qdiff=0, cos=1.0` |
| `swiglu+convrot+quant_i8` (3-fused) | `M=16640, K=9216` | `0.649` | **`1,181.1 GB/s`** (`76.0%` HBM2) | `max_qdiff=0, cos=1.0` |

---

## 6. Windows 11 WDDM Real-World Verification — `RTX 3060 12GB` (`sm_86`)

Verified natively on Windows 11 WDDM (`NVIDIA GeForce RTX 3060 12 GB`, `sm_86`, 28 SMs, 360 GB/s GDDR6, `HwSchMode=1`, MSVC `19.38 /W4` + CUDA `12.8` triple-arch `sm_80;86;120`) using standalone **`ferrite_dit_cli.exe`** (`0` Python, `0` PyTorch, `0` ComfyUI, `0` cuDNN during DiT + VAE + PNG) with **`FLUX.3 SD` (`flow_map=1`)** (`INT8 ConvRot` `5.43 GiB` and mixed `W4A8` `3.48 GiB`) and automatic **`--flux3-shift` ($\mu = \ln(6.93) = 1.93586$)**.

> **Windows Static & Dynamic Release Gate (historical `c0edc7a` era, kept separate from the current quad-arch gate):** `0` compiler warnings (`sm_80;86;120`) · exact `FDIT_API` DLL exports of that era · `cuobjdump`: **`128/128 LOCAL:0`** across all 3 archs, **`128/128 STACK:0`** on `sm_80` & `sm_86`, `122/128 STACK:0` on `sm_120` (`12/12` GEMM kernels `STACK:0`) · `compute-sanitizer --tool memcheck --leak-check full` (`test_fwht256.exe` + `W-1` repeated lifecycle): **`0 errors, 0 bytes leaked`** · full `tests/stress_test_ferrite_dit.py` (`fuzz cabi aspects leak50 p1 vae graph phase_h phase_i`, real `flux2-vae.safetensors` under `auto` & `FDIT_VAE_CUDA_GRAPH=1`): **ALL PASS, `0` skips, `0 B` VRAM leak, `0.00 MiB` drift, `4/4` ComfyUI nodes OK**.

### 6.1 Multi-Prompt & Multi-Resolution Standalone T2I Matrix (`--prog-sparge`, `--seed 42`, Auto `flux3-shift`)

Diverse real prompts (`Qwen3-VL-4B` pre-encoded `[1, 80, 20480]` BF16), covering serif typography, human editorial portrait, anime illustration, traditional wood architecture, brutalist FHD widescreen, and native `2048×2048` horology macro:

| Case / Prompt Domain | Quant & Runtime Flags | Resolution | VAE Tiles | Load (`ms`) | DiT (`ms`) | VAE (`ms`) | Cold-to-PNG (`ms`) | DiT VRAM Delta (`MiB`) | Det (`r1==r2`) | PNG SHA-256 (`[0:12]`) |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| Typography (`'FERRITE COFFEE'`) | `INT8` (`CUDA_GRAPH=1`, 4 st) | `1024×1024` | `1×1` | `658.4` | **`2,634.1`** | `356.9` | **`3,822.0`** | `5,446.0` | **PASS** | `0501BF06E726` |
| Editorial Neon Portrait | `INT8` (4 st) | `768×1344` | `1×2` | `647.8` | **`2,672.1`** | `792.2` | **`4,273.5`** | `5,442.0` | **PASS** | `60A64EDA0A25` |
| Anime Sky-Island Shrine | `W4A8` (`LOW_VRAM=1` W-6 + `GRAPH=1`, 4 st) | `1344×768` | `2×1` | **`445.2`** | **`3,011.5`** | `756.5` | **`4,359.3`** | **`3,654.0`** | **PASS** | `57AD3212E565` |
| Kyoto Autumn Pavilion | `INT8` (`CUDA_GRAPH=1`, 4 st) | `1024×1024` | `1×1` | `648.6` | **`2,693.2`** | `348.0` | **`3,862.1`** | `5,446.0` | **PASS** | `0A6132710697` |
| Kyoto Autumn Pavilion (HQ) | `INT8` (`CUDA_GRAPH=1` W-3, **8 st**) | `1024×1024` | `1×1` | `671.8` | `6,519.5` | `410.2` | `7,769.8` | `5,446.0` | `1×` | `A82DF5BB5775` |
| Alpine Brutalist Museum | `INT8` (4 st, W-4 multi-tile VAE graph) | `1920×1088` | `3×2` | `667.7` | `6,680.7` | `2,071.8` | `9,590.8` | `5,828.0` | `1×` | `61B566DB19C8` |
| Tourbillon Watch Macro (`2K`) | `W4A8` (`LOW_VRAM=1` W-6, 4 st) | `2048×2048` | `3×3` | **`448.1`** | `17,643.6` | `3,277.0` | `21,526.5` | **`4,818.0`** | `1×` | `4192A523EAE4` |
| Tourbillon Watch Macro (`2K`) | `INT8` (**`STREAM_BLOCKS=2` W-5**, 4 st) | `2048×2048` | `3×3` | `1,331.3` | `18,062.8` | `3,270.8` | `23,104.0` | **`2,486.0`** | `1×` | `BA04C38A30BA` |
| Editorial Studio Portrait (`FLUX.3 SD`) | `INT8` (`--attn sage`, `CUDA_GRAPH=1`, 4 st) | `832×1216` | `1×2` | `637.5` | **`2,591.6`** | `884.0` | **`4,285.1`** | `5,430.0` | `1×` | — |
| Editorial Studio Portrait (**`FLUX.2 9B`**) | `INT8` (`STREAM_BLOCKS=1`, `--flux2-shift`, 4 st) | `832×1216` | `1×2` | `1,826.2` | **`4,985.9`** | `667.4` | **`8,077.9`** | **`5,488.0`** | `1×` | — |
| Watercolor Manga (**`FLUX.2 9B`**) | `INT8` (`STREAM_BLOCKS=1`, `--flux2-shift`, 4 st) | `1024×1024` | `1×1` | `2,099.9` | **`5,129.5`** | `345.6` | **`8,213.0`** | **`5,498.0`** | `1×` | — |

*Highlight: On `T2I-6b`, `FDIT_STREAM_BLOCKS=2` (`W-5 PinnedHostArena`) renders a native **`2048×2048` (`16,384` tokens)** image from a **`5.43 GiB` INT8 checkpoint** inside just **`2,486.0 MiB`** DiT VRAM delta (`< 2.5 GiB`) on Windows WDDM without swapping; `FLUX.2 [klein] 9B INT8` (`9.44 GB` file) runs natively with `FDIT_STREAM_BLOCKS=1` in **`5,488 MiB`** delta (`~5.0 s` DiT), matching Linux `FLUX.2 9B` portrait & anime visual fidelity.*

### 6.2 Multi-Prompt Windows I2I Matrix (`--init-latent --denoise`, Auto `flux3-shift`)

Source latents saved via `--save-latent` → standalone `ferrite_dit_cli.exe --init-latent --denoise <d> --steps 4 --prog-sparge --seed 42` → zero-cuDNN Hann-tiled VAE decode:

| Transformation | Quant | Resolution | Denoise | `cos(out, x0)` | DiT (`ms`) | VAE (`ms`) | Cold-to-PNG (`ms`) | VRAM Delta (`MiB`) | Det (`r1==r2`) | PNG SHA-256 (`[0:12]`) |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| Kyoto Autumn → Winter Snow | `INT8` | `1024×1024` | `0.35` | `0.9472` | `2,757.6` | `340.0` | `3,934.3` | `5,442.0` | `1×` | `D40BC3D4E3B7` |
| Kyoto Autumn → Winter Snow | `INT8` | `1024×1024` | `0.55` | `0.9200` | `2,623.7` | `334.9` | **`3,766.1`** | `5,442.0` | `1×` | `EE64AFF57E04` |
| Kyoto Autumn → Winter Snow | `INT8` | `1024×1024` | `0.72` | `0.7916` | `2,725.6` | `336.8` | `3,914.4` | `5,442.0` | **PASS** | `CD6F7443927B` |
| Kyoto Photo → Ghibli Watercolor | `W4A8` (`LV=1`) | `1024×1024` | `0.65` | `0.8782` | `3,087.6` | `354.5` | `4,044.4` | **`3,650.0`** | **PASS** | `89D09CB5C792` |
| Tokyo Neon Night → Kyoto Sakura | `INT8` | `768×1344` | `0.68` | `0.8324` | `2,785.4` | `661.3` | `4,299.4` | `5,442.0` | **PASS** | `4D7EFDA1EDB8` |

*Monotonic latent cosine decay (`0.9472 → 0.9200 → 0.7916` across `denoise = 0.35 / 0.55 / 0.72`) confirms smooth, controllable single-pass restyling under `flux3-shift` ($\mu = 1.93586$), with `100%` bitwise determinism.*

### 6.3 `4096×4096` (`16.78 MP`) Zero-cuDNN Hann-Tiled VAE on Windows WDDM (`W-4` Auto Multi-Tile Graph)

Decoded from a real `[1, 128, 256, 256]` BF16 latent (`--vae-sync-gn 1`, `2×` independent runs, W-4 auto per-tile CUDA Graph ON):

| Grid Config | Tile / Overlap (latent) | Decode min (`ms`) | PNG Write (`ms`) | Cold-to-PNG (`ms`) | Process+Desktop VRAM (`MiB`) | Det (`r1==r2`) | PNG SHA-256 (`[0:12]`) |
|---|---|---:|---:|---:|---:|:---:|---|
| `5×5` Hann | `64 / 12` | **`7,852.3`** | `38.1` | `8,182.5` | `1,985.5` *(~`950` MiB delta)* | **PASS** | `D31F565FB21F` |
| `7×7` Hann | `48 / 12` | `8,469.6` | `38.1` | `8,792.3` | `1,635.5` *(~`600` MiB delta)* | **PASS** | `14E975387D8B` |
| `7×7` Hann | `44 / 8` | **`7,168.1`** | `39.9` | **`7,491.0`** | **`1,563.5`** *(~`528` MiB delta)* | **PASS** | `2CE945239114` |

### 6.4 Continuous 20-Image Persistent Soak & 10-Cycle Model-Swap Stress (`RTX 3060 12GB`, WDDM)

- **20-Image Mixed-Resolution Persistent Soak (`FDIT_CUDA_GRAPH=1`, resident DiT + VAE):** Cycled `5×` across 4 configurations (`1024² --prog-ramp`, `1344×768 --prog-sparge`, `768×1344 --prog-ramp`, `1024² --prog-sparge`) — **80 DiT steps + 20 VAE decodes in `65.56 s` wall time**:
  - **Latency:** DiT `min / med / max = 2,593.5 / 2,837.9 / 3,064.0 ms`; VAE `med = 347.1 ms`.
  - **Determinism:** **`20 / 20` BIT-EXACT** (`5/5` identical output SHA-256 digests per resolution/attention configuration).
  - **Memory Stability:** Flat **`7,291.5 MiB`** steady-state co-resident VRAM across all 20 images (**`0.0 MiB` drift**); post-teardown delta `4,194,304 B` (one-time `cuBLASLt` context init).
  - **Thermal & Clock Telemetry:** GPU temperature stabilized at **`57 → 66 °C`**, power `166.3–169.0 W`, boost clock **`1,927–1,965 MHz`** (zero throttling).
- **10-Cycle Alternating Model-Swap Stress (`INT8 5.43 GiB ↔ W4A8 3.48 GiB`, `W-1` `WinStagingPool`):**
  - Median load: `INT8` `894.2 ms`, `W4A8` `552.9 ms` (`FDIT_WIN_DIRECT_IO=1` unbuffered NVMe `1,314.2 ms` with `0 B` Standby List growth); **post-swap VRAM drift = `0 B`**.

### 6.5 PyTorch ComfyUI Oracle Parity & `FLUX.3` Sigma Schedule Verification

Direct parity audit on Windows against stock ComfyUI PyTorch (`flux3_image_klein_sd_bf16.safetensors` `11.09 GB` & `flux3_image_klein_sd_int8_convrot.safetensors` `5.43 GiB`, identical `seed=42` noise & `[1, 80, 20480]` Qwen3-VL-4B prompt):

| Verification Benchmark (`4` steps, `flow_map=1`) | Metric vs Oracle | Result |
|---|---|---|
| Text Encoder `qwen3vl_4b_int8_convrot` vs `qwen3vl_4b_bf16` (`8.27 GB`) | Cosine / `rel_frob` (4 prompts) | **`1.000`** / `0.0064` |
| Single-step velocity parity (`1024²` &amp; non-square `832×1216`, `768×1344`, `1344×768`) | Step-0 Cosine vs PyTorch `INT8` | **`0.9995–0.9998`** |
| `flow_map=1` `reuse_txt=True` vs `reuse_txt=False` (`d_txt_in_cache`) | Max abs latent diff (4 steps) | **`0.00000000`** *(0-ULP)* |
| Standalone C++ zero-cuDNN VAE vs PyTorch VAE (identical latent) | Output RGB8 PSNR | **`53.98 dB`** |
| Close-Up Portrait (`832×1216`): Ferrite-DiT `INT8` vs PyTorch `BF16` (`10.34 GB` + `BF16` TE) | 4-step RGB8 PSNR | **`32.91 dB`** (`31.15 dB` vs unmodified `KSampler`) |
| Typography (`1024²`): Stock PyTorch `INT8` (`shift=1.93586`) vs PyTorch `BF16` | 4-step RGB8 PSNR | `24.32 dB` *(baseline)* |
| **Typography (`1024²`): Ferrite-DiT `INT8` (`--flux3-shift`, `--attn bf16`) vs PyTorch `BF16`** | 4-step RGB8 PSNR | **`25.81 dB`** *(beats PT `INT8`!)* |
| **Typography (`1024²`): Ferrite-DiT `INT8` (`--flux3-shift`, `--prog-sparge`) vs PyTorch `BF16`** | 4-step RGB8 PSNR | **`23.50 dB`** (`24.09 dB` vs PT `INT8`) |
| Typography (`1024²`): Ferrite-DiT `W4A8` (`--flux3-shift`, 4-bit) vs PyTorch `BF16` | 4-step RGB8 PSNR | **`21.43 dB`** |
| Unshifted linear sigmas (`--shift 0`, `[1.0, 0.75, 0.50, 0.25, 0.0]`) vs PyTorch `BF16` | 4-step RGB8 PSNR | `18.01 dB` *(`-7.8 dB` drop — why auto `flux3-shift` is required for `flow_map=1`!)* |

---

## 7. Bit-Exact Reproduction Commands

```bash
# FLUX.3 NVFP4 1024x1024 T2I (default K-22 fast path, +1.00 dB PSNR vs 2-pass)
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal_g16_a085.safetensors \
  --noise-bin ~/.cache/ferrite-dit/oracle_step/x.bin \
  --txt-bin ~/.cache/ferrite-dit/oracle_step/txt.bin \
  --lat-h 64 --lat-w 64 --steps 4 --prog-ramp \
  --vae flux2-vae.safetensors \
  --out-png out_f3_k22.png
# Expected SHA-256 prefix: 746c00512298665a (PNG PSNR vs BF16-FA2: 28.41 dB)

# Exact Golden BF16 reference opt-out (2-pass SwiGLU + BF16 C32F VAE + standalone GN)
FDIT_NVFP4_1PASS=1 FDIT_NO_SPEC_SWIGLU=1 \
FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0 FDIT_VAE_NO_FUSED_GN=1 \
./bin/ferrite_dit_cli \
  --safetensors ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal_g16_a085.safetensors \
  --noise-bin ~/.cache/ferrite-dit/oracle_step/x.bin \
  --txt-bin ~/.cache/ferrite-dit/oracle_step/txt.bin \
  --lat-h 64 --lat-w 64 --steps 4 --prog-ramp \
  --vae flux2-vae.safetensors \
  --out-png out_f3_golden_bf16.png
# Expected SHA-256: 7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16

# Image-to-Image (1216x832, denoise=0.55)
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal_g16_a085.safetensors \
  --init-latent source_52x76_bf16.bin --denoise 0.55 --seed 42 \
  --txt-bin prompt_bf16.bin --lat-h 52 --lat-w 76 --steps 4 --prog-ramp \
  --vae flux2-vae.safetensors --vae-sync-gn 1 \
  --out-png out_i2i.png

# 4096x4096 Ultra-Low-VRAM 7x7 Hann VAE Decode (641.6 MiB peak VRAM)
./bin/ferrite_dit_cli --vae-only \
  --vae flux2-vae.safetensors \
  --latent-bin lat_256x256_bf16.bin --lat-h 256 --lat-w 256 \
  --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 --out-png out_4k.png
```

```powershell
# Windows 11 Standalone CLI — FLUX.3 SD INT8 1024x1024 (auto --flux3-shift, ZERO Python/ComfyUI/cuDNN)
$env:FDIT_CUDA_GRAPH = "1"
.\build-win\bin\Release\ferrite_dit_cli.exe `
  --safetensors .\models\flux3_image_klein_sd_int8_convrot.safetensors `
  --txt-bin .\prompts\prompt_bf16.bin `
  --lat-h 64 --lat-w 64 --steps 4 --prog-sparge --seed 42 `
  --vae .\models\flux2-vae.safetensors --vae-sync-gn 1 `
  --out-png out_win_1024.png

# Windows 11 Low-VRAM 2048x2048 from 5.43 GiB INT8 in < 2.5 GiB VRAM (W-5 PinnedHostArena)
$env:FDIT_STREAM_BLOCKS = "2"
.\build-win\bin\Release\ferrite_dit_cli.exe `
  --safetensors .\models\flux3_image_klein_sd_int8_convrot.safetensors `
  --txt-bin .\prompts\prompt_bf16.bin `
  --lat-h 128 --lat-w 128 --steps 4 --prog-sparge --seed 42 `
  --vae .\models\flux2-vae.safetensors --vae-sync-gn 1 `
  --out-png out_win_2048_stream2.png
```

---

## Wave FD-W11–W17b Verified Milestones — Live RTX 5060 Ti 16GB (`0 B` VRAM leak)

Verified export-count progression and benchmark milestones for Waves FD-W11 through FD-W17b:

| Wave | Scope | Exports | Verified Result |
|---|---|---|---|
| FD-W11 | BEN3 Matting (`fdit_ben3.cu` / `fdit_ben3.h`, 4 exports) | `253 → 257` | live-verified |
| FD-W12 | FCEdit & DecFlowEdit | `257 → 263` | live-verified |
| FD-W13 | OT Tone Mapping | `263 → 267` | live-verified |
| FD-W14 | Helmlab 15-Stage Color Space (`fdit_helmlab.cu` / `fdit_helmlab.h`) | `267 → 271` | live-verified |
| FD-W15a/b | Pore Graft + COFb (`fdit_pore_graft.cu` / `fdit_pore_graft.h`) | `271 → 277` | Pore Graft **`41.86 ms`** @ `26 MP`; COFb **`2.41 ms`** @ `26 MP` |
| FD-W16a | Pure-CUDA 3D Angel-Halo (`fdit_halo_3d.cu` / `fdit_halo_3d.h`) | `277 → 279` | **`0.381 ms`** @ `26 MP`, **0-ULP** outside ROI, **`11/11`** FFI parity |
| FD-W16d/W17b | MoGe-2 k_convt2x2 #402 & k_conv3x3 #405 (16×16 `[16][17]`-padded smem GEMMs) | — | **0 spills** sm_80/sm_120; **96/96** live RTX 5060 Ti `test_depth_bokeh PASS` (`depth_cos=1.000000`, `normal_cos=1.000000`, `mask_mae=8.727e-07`, **0 B** leak) |
| FD-W16e | Z-Image CFG persistent d_zero_cap #399 | — | `test_zimage PASS`, **0** per-step cudaMalloc/cudaFree |

Final state: **279** C ABI exports across **18** public headers, Rust FFI parity **279/279**, Windows `ExpectedExports=279`, all runs with **0 B** VRAM leak on the live RTX 5060 Ti 16GB.

---

## 8. Verified Ecosystem Summary (Waves 1–6, `5d22da7`)

Verified facts from the repo (no fabricated numbers):

| Area | Verified Result |
|---|---|
| **Qwen3 TE (native C++/CUDA)** | `16.8 ms` / `25.9 ms` encode latency (`4B` / `8B` class), ~`25×` faster than PyTorch; right-pad RoPE position_ids parity fixed (`0.6773 → 0.9975` pad cosine) |
| **FLUX.2 VAE Encoder (native)** | `86.5 ms` encode, `cos = 0.9999` vs PyTorch reference |
| **8K O(1) row-strip VAE** | `5.85 s` UHD / `12.92 s` 8K2 decode at `0.889 GiB` peak VRAM |
| **Darkroom Post-FX** | `0.131 ms` @ `1K` / `2.66 ms` @ `4K` |
| **Optical V4.2** | `0` fireflies, `13–15×` moire drop, ESF `0.97–1.19 px` |
| **Wave 6 4-client RTX 5060 Ti E2E soak** | `0 B` VRAM leak across Studio UI / ComfyUI / CLI / MCP clients |
| **Rust workspace tests** | `191/191` PASS + live 5-viewport Playwright QC (`0` errors, `0` overflow) |
| **C ABI** | Historical (`5d22da7`): `229/229` exports across `11` public headers; current HEAD (`6eef915`): **`385/385`** exports across **`55` public headers** compiled from **`63` pure-CUDA/C++ sources**, Rust FFI parity `385/385`, Windows `ExpectedExports=385`; `STACK:0`/`LOCAL:0` on RTX 5060 Ti `sm_120` + `sm_80` |
| **ComfyUI nodes** | `14/14` nodes OK (`19/19` ComfyUI venv tests PASS) |

> **Klein 9B KV note:** `FLUX.2 [klein] 9B KV` runs natively via `--ref-latent` Ref-KV attach (KV prefill `474.9 ms`, hi-res refine `6.29 s` warm at `1152×1664`, see README showcase #5).
> **VAE encoder note:** The standalone library now ships the native FLUX.2 VAE **Encoder + Decoder** (not decoder-only); I2I source latents can be encoded without Python.
