# Changelog

All notable verified milestones for Ferrite-DiT are recorded here. Detailed interleaved A/B logs live in [BENCHMARK_RESULTS_2026-12-06.md](BENCHMARK_RESULTS_2026-12-06.md) and [STRESS_AND_BENCHMARK_REPORT.md](STRESS_AND_BENCHMARK_REPORT.md).

## Waves FD-W26c / FD-W26d — Pure-PTX TF32 Tensor-Core MoGe-2 Fused Enc-Proj Dual-GEMM & FlashAttention-2 (HEAD `345f148`)

### Added
- **FD-W26c (`178a03a`) — Pure-PTX TF32 Tensor-Core fused MoGe-2 encoder-projection dual-GEMM `k_enc_proj`:** `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_encproj.cpp` — one pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` fused dual-GEMM kernel replacing the pre-FD-W26c `16x16` baseline path. Live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26c baseline: **`5.87x`** @ `P=576` (`0.246 ms -> 0.042 ms`) and **`10.58x`** @ `P=1369` (`0.589 ms -> 0.056 ms`). Resource footprint (`sm_120`): `63` registers, `10,240 B` SMEM, `0 B` stack frame / `0 B` spills (`STACK:0/LOCAL:0`). Verification: **57/57** checks PASS (exact-integer `0.0`, CLS-row NaN isolation, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak).
- **FD-W26d (`345f148`) — Pure-PTX TF32 Tensor-Core fused Multi-Head FlashAttention-2 `k_moge2_flash_attn`:** `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_flash_attn.cpp` — replaces the per-ViT-block 19-kernel attention sequence (`k_split_qkv` + `6` heads × [`Q@K^T` GEMM + `k_softmax` + `P@V` GEMM]) with ONE single `cudaLaunchKernel` and ZERO `T x T` DRAM score-matrix traffic (`Br=64, Bc=32`, `4` warps = `128` threads, single-pass online softmax + fused register-only shuffle repack of `P` into MMA A fragments, `Ks_u32[32][68]` + transposed `Vs_T_u32[64][36]` = `17,920 B` SMEM with 0-way bank conflicts, `sm<80` scalar fallback). Live RTX 5060 Ti interleaved ABBA vs VERBATIM 19-kernel TF32 ref: **`5.23x`** @ `T=577` (`0.276 ms -> 0.053 ms`) and **`3.67x`** @ `T=1370` (`0.704 ms -> 0.192 ms`). Resource footprint (`sm_120`): `125` registers, `17,920 B` SMEM, `0 B` stack frame / `0 B` spills (`STACK:0/LOCAL:0`). Verification: **122/122** checks PASS (parity sweeps incl. extreme `[-20,+20]` logits, lossless pow2 `<= 1e-6`, multi-head & single-head NaN isolation, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak); live end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 8.637e-07`, **96/96** PASS, `0 B` VRAM leak.

### Verified
- Both kernels use file-scope `static __global__` (FD-W26c under the existing `FDIT_W25B_HIDDEN` guard) with zero symbol leaks — C ABI surface unchanged by these waves: **385/385** exact dynamic exports in `libferrite_dit.so` across **55** public headers compiled from **63** pure-CUDA/C++ sources at HEAD `345f148`.

## Waves FD-W25q / FD-W26a — Pure-PTX TF32 Tensor-Core MoGe-2 GEMM & Silicon Speed-of-Light Bokeh (master `da5a2ac`)

### Added
- **FD-W25q (`a3a2589`) — Pure-PTX TF32 Tensor-Core MoGe-2 `k_gemm`:** `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_gemm.cpp` — replaces the `64x64x8` FP32 scalar-tiled `k_gemm` (195 calls/inference) with pure-PTX `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`BM=BN=64, BK=16`, `128` threads / `4` warps `2x2`, pre-converted `uint32_t` TF32 SMEM, hoisted warp fragments, FP32 accumulation). Live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W25q baseline: **`1.99x`** @ `1370x1536x384` (`mode=1` GELU, `0.205 ms -> 0.103 ms`) and **`1.96x`** @ `1370x384x1536` (`mode=2` LayerScale+Res, `0.221 ms -> 0.113 ms`). Resource footprint (`sm_120`): `70` registers, `10,240 B` SMEM, `0 B` stack frame / `0 B` spills (`STACK:0/LOCAL:0`). Verification: **479/479** checks PASS (incl. `12/12` exact-integer `0.0` checks, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak); live end-to-end MoGe-2 inference vs PyTorch GT: `depth_cosine = 1.000000`, `normal_mean_cos = 1.000000`, `mask_mae = 5.605e-07`, `0 B` VRAM leak (**96/96** PASS).
- **FD-W26a (`da5a2ac`) — Silicon Speed-of-Light Optical Depth Bokeh:** `cuda/src/fdit_depth_bokeh.cu` + `cuda/tests/test_depth_bokeh_sol.cpp` — zero ABI / zero workspace-size change (`fdit_depth_bokeh_ws_bytes(w, h) = w * h * 4 * sizeof(float)`): packs linear `{r, g, b, coc}` into `float4` workspace (`LDG.128` single-load taps), switches gather to `dim3(32, 4)` warp-row tiling, exact circular chord `xspan` loop, pre-load polygonal iris rejection, `proj_max_n<3, true>` for 6-blade apertures, warp-uniform in-focus fast path (`__all_sync`), and exact 4-way quadrant symmetry `(+-dx, +-dy)` for circular/even-blade apertures. Live RTX 5060 Ti interleaved ABBA vs VERBATIM pre-FD-W26a baseline: **`1.86x`** (`1.858x`) @ `1920x1080 r=18 blades=6` (`9.229 ms -> 4.967 ms`) and **`2.35x`** (`2.349x`) @ `1024x1024 r=24 blades=0` (`6.473 ms -> 2.756 ms`). Resource footprint (`sm_120`): `48` registers (down from `60`), `0 B` stack frame / `0 B` spills (`STACK:0/LOCAL:0`). Verification: **95/95** SoL checks (`<= 1.13e-6` parity, poisoned CUDA Graph bit-exact replay, `0 B` VRAM leak) + **96/96** full depth/bokeh integration suite PASS.

### Verified
- Both kernels use file-scope `static __global__` with hidden-symbol guards (`FDIT_W25B_HIDDEN` / `FDIT_W26A_HIDDEN`) and zero symbol leaks — C ABI surface unchanged by these waves: **385/385** exports across **55** public headers compiled from **63** pure-CUDA/C++ sources.

## Waves FD-W25l-v2 / FD-W25p — V8 Server HTTP + MCP Endpoints & Remote `--server` CLI Execution (master `2cc6b36`)

### Added
- **FD-W25l-v2 (`dcd6e6e`) — ferrite-server V8 HTTP + MCP endpoints:** 3 new HTTP POST routes — `POST /v1/v8/skin-blotch` (`image_sha256`, `preset`: `off|natural|standard|editorial|angel-tan`, `opacity`, `linear`, `dry_run`), `POST /v1/v8/lens-match` (`image_sha256`, `preset`: `off|wide-13to27|pro|subtle|natural`, `opacity`, `linear`, `dry_run`), and `POST /v1/v8/roi-chain-lock` (`source_sha256`, `edited_sha256`, `shapes` tagged by `kind`: `rect` / `rotated_ellipse`, `dry_run`) — plus 3 matching MCP tools in `studio/crates/ferrite-server/src/mcp.rs` (`ferrite_skin_blotch_v8`, `ferrite_lens_match`, `ferrite_roi_chain_lock`), bringing the total MCP tool catalog to **17 tools** (up from 14). Server test suite: **32/32** tests PASS; `cargo clippy -- -D warnings`: 0 warnings.
- **FD-W25p (`2cc6b36`) — ferrite-cli remote `--server` V8 mode:** wired `--server` remote HTTP execution for all three V8 CLI commands — `ferrite skin-blotch-v8`, `ferrite lens-match` (both live execution and `--dry-run`), and `ferrite roi-chain-lock`. Upfront client-side validation (`--opacity` finite `[0, 1]`, preset name, shape syntax; `--protect-mask` / `--chain-mask` rejected upfront in remote mode because mask planes are local-only) runs BEFORE any HTTP upload traffic. Uploads inputs to `POST /v1/assets`, posts JSON to `/v1/v8/{skin-blotch,lens-match,roi-chain-lock}`, downloads `asset_sha256` from `GET /v1/assets/{sha}` (skipped on `--dry-run`), and writes `--out` atomically. Combined CLI suite: **67/67** tests PASS (`11` unit + `21` `cli_e2e` + `18` `w25h_cli_v8` + `12` `w25n_cli_lens_match` + `5` `w25p_cli_v8_remote`); `cargo clippy -p ferrite-cli --all-targets -- -D warnings`: 0 warnings.

### Changed
- All three V8 CLI commands (`ferrite skin-blotch-v8`, `ferrite lens-match`, `ferrite roi-chain-lock`) now run locally against the probed C ABI engine OR remotely via `--server`; the earlier "pure-local GPU command — rejects `--server`" restriction is lifted (mask planes `--protect-mask` / `--chain-mask` remain supported in local mode only).

## Waves FD-W25k–FD-W25n — Fused MoGe-2 `k_convt2x2`, Lens-Match Rust API & CLI, atan2 Domain Fold (master `b808acb`)

### Added
- **FD-W25k (`980b245`) — Fused 4-parity SMEM register-tiled MoGe-2 `k_convt2x2`:** `cuda/src/fdit_depth_moge2.cu` + `cuda/tests/test_moge2_convt2x2.cpp` — live RTX 5060 Ti ABBA benchmark: **2.86×** (`1.034 ms -> 0.362 ms` @ `74×74 Ci=256 Co=128`) and **2.92×** (`1.039 ms -> 0.356 ms` @ `148×148 Ci=128 Co=64`), `48` regs, `10,880 B` SMEM, `0 B` stack/spills, **76/76** checks PASS.
- **FD-W25i (`3ce1b60`) — Safe RAII zero-Python Rust lens-match wrappers:** `studio/crates/ferrite-studio-core/src/lens_match.rs` + `tests/w25i_lens_match.rs` — `LensMatchPreset`, `lens_match_config_for_preset`, `apply_lens_match_rgb_f32`: **13/13** live GPU + unit tests PASS.
- **FD-W25m (`8c1104c`) — Split `fd_lm_atan2` domain fold at `tan(pi/8)`:** `cuda/src/fdit_lens_match.cu` + `cuda/tests/test_lens_match.cpp` — eliminates axis hue drift: `max|out-in| = 2.086e-6` zero-op, `1.967e-6` vs true `std::atan2`, **123/123** checks PASS, **12.975 ms @ 26MP**, all 6 kernels `STACK:0 / LOCAL:0`.
- **FD-W25n (`b808acb`) — Zero-Python Rust CLI subcommand `ferrite lens-match`:** `studio/crates/ferrite-cli/src/{cli,lib,local}.rs` + `tests/w25n_cli_lens_match.rs` — exact flags `-i/--input`, `-o/--out`, `--preset off|wide-13to27|pro|subtle|natural`, `--opacity`, `--linear`, `--dry-run`, `--lib-path`: **12/12** offline tests PASS.

### Verified
- C ABI surface unchanged by these waves (kernel fusion, Rust wrappers, kernel fix, and CLI only — no new exports): **`385` `FDIT_API` exports across `55` public headers** compiled from **`63` pure-CUDA/C++ sources**, **385/385** Rust FFI parity maintained.

## Wave FD-W25 — V8 Skin Blotch, ROI Chain Lock, Lens Match & MoGe-2 SMEM Halo Tiling (HEAD `6eef915`, historical)

### Added
- **FD-W25 — V8 Optical Skin Blotch (`fdit_skin_blotch_v8`, 2 exports: `fdit_skin_blotch_v8_default_config`, `fdit_skin_blotch_v8_apply_rgb_f32`):** pure-CUDA V8 3-band OKLab optical skin-blotch evening with He & Sun `s=4` Fast Guided Filter & exact `0-ULP` chain shield — **15.32 ms @ 26MP** on RTX 5060 Ti, **104/104** PASS, **9/9** kernels `STACK:0/LOCAL:0`, **0 B** leak.
- **FD-W25 — ROI Chain Lock (`fdit_roi_chain_lock`, 3 exports: `fdit_roi_chain_lock_restore_u8`, `fdit_roi_chain_lock_restore_f32`, `fdit_roi_protect_mask_f32`):** pure-CUDA `0-ULP` post-composite chain & 16-shape (rect + rotated ellipse) ROI restorer + feathered protect mask — **0.85–2.37 ms @ 26MP**, **76/76** PASS, **3/3** kernels `STACK:0/LOCAL:0`, CUDA Graph PASS.
- **FD-W25 — Optical Lens Match (`fdit_lens_match`, 2 exports: `fdit_lens_match_default_config`, `fdit_lens_match_apply_rgb_f32`):** pure-CUDA 4-stage `13→27mm` optical lens match — **12.98 ms @ 26MP**, **119/119** PASS, **6/6** kernels `STACK:0/LOCAL:0`, `1.6e-6` CPU golden parity (superseded by FD-W25m: **12.975 ms @ 26MP**, **123/123** PASS).
- **FD-W25 — MoGe-2 `k_conv3x3` SMEM halo-tiled optimization:** **4.21×** @ `148×148 Ci=128 Co=128` and **4.12×** @ `296×296 Ci=64 Co=64` on RTX 5060 Ti, **300/300** PASS, `STACK:0/LOCAL:0`, MSVC-portable.
- **FD-W25 — Zero-Python Rust RAII API & CLI subcommands:** `ferrite_studio_core::v8_skin_roi` safe RAII wrappers (**14/14** live GPU PASS) and Rust CLI subcommands `ferrite skin-blotch-v8` / `ferrite roi-chain-lock` (**29/29** tests PASS).

### Verified
- Total C ABI surface: **`385` `FDIT_API` exports across `55` public headers** compiled from **`63` pure-CUDA/C++ sources** (up from `378`; added the 7 Wave FD-W25 exports above), **385/385** Rust FFI parity via `w2_full_ffi_parity.rs` (live `dlsym`), Windows `scripts/build_windows.ps1` ExpectedExports=385, **0** leaked symbols, `STACK:0`/`LOCAL:0` on real RTX 5060 Ti 16GB (`sm_120`).

## Waves FD-W24b–FD-W24d / FD-Q21-W7–W7b — Safe Rust API, Zero-Reload Batch Pipeline & Zero-Python Rust CLI (master `acf6df9`, historical)

### Added
- **FD-W24b (`d08ba80`) — Safe RAII Zero-Python Rust API:** `studio/crates/ferrite-studio-core/src/qwen21_sculpt.rs` — safe Rust wrappers over the Qwen3-VL tokenizer (`Qwen21Tokenizer`), the full Qwen-Image-2.1 E2E pipeline (`run_qwen21_pipeline_rgb_f32`), and V7 optical sculpt (`apply_optical_sculpt_rgb_f32`): **45/45** unit + **12/12** FFI tests PASS.
- **FD-Q21-W7 (`093eb40`) — Zero-Reload 4-Stage Batch Choreography:** `fdit_qwen21_pipeline_run_batch_f32` (`cuda/include/fdit_qwen21_pipeline.h`, 4th pipeline export) loads each stage once across a batch (Stage 1 VLM encode → Stage 2 VAE encode → Stage 3 DiT denoise → Stage 4 VAE decode), delivering **2.04×–2.74×** throughput speedup, **4/4** bit-exact parity vs the single-item path (including `CFG=2.0`), **7.57 GiB** peak VRAM on RTX 5060 Ti 16GB, **0 B** VRAM leak.
- **FD-W24c (`26e9395`) — Zero-Python Rust CLI Commands:** `ferrite optical-sculpt` (~**147 ms** live) and `ferrite qwen21-run` in `studio/crates/ferrite-cli`: **27/27** tests PASS, **0 B** leak.
- **FD-Q21-W7b (`3e457ab`) — Rust FFI & Safe Wrapper:** `FditQwen21BatchItem` + `run_qwen21_batch_rgb_f32` bound to `fdit_qwen21_pipeline_run_batch_f32` with full live `dlsym` parity at landing (surface since grown to `385` in Wave FD-W25).
- **FD-W24d (`acf6df9`) — Zero-Python Rust CLI Manifest Runner:** `ferrite qwen21-batch` (JSON manifest, 1..=64 jobs in one zero-reload batch call): **32/32** tests PASS, live 2-item RTX 5060 Ti batch **0 B** leak.

### Changed
- Total C ABI surface at landing: **`378`** total exports across `52` public headers compiled from **`60` pure-CUDA/C++ sources** (up from `377`; added `fdit_qwen21_pipeline_run_batch_f32` in FD-Q21-W7), full Rust FFI parity via `w2_full_ffi_parity.rs` (live `dlsym`), Windows `scripts/build_windows.ps1` ExpectedExports matched, **0** leaked symbols — superseded by Wave FD-W25 (**385** exports).

## Waves FD-Q21-W1–W5d / FD-W19–W24a — Zero-Python Qwen-Image-2.1 E2E Stack & Pro Color/Retouch Suite (verified 2026-12-09)

### Added
- **FD-Q21-W5d — Qwen-Image-2.1 Tokenizer:** `cuda/src/fdit_qwen21_tokenizer.cpp` / `cuda/include/fdit_qwen21_tokenizer.h` — zero-dependency pure-C++17 Qwen3-VL BPE tokenizer + chat template & vision-span packer (**5** exports; **41.4 ms** load, **0.22 ms** / 320-tok encode, **52/52** bit-exact HF/ComfyUI parity across EN/ZH/VI/emojis/0..4 refs, **15/15** vision-grid match).
- **FD-Q21-W4 — Qwen3-VL-8B Streaming TE:** `cuda/src/fdit_qwen3vl_te.cu` (**5** exports) — pure-CUDA 27L ViT + DeepStack + 36L LLM streaming encoder: **1.36 s** text / **1.75 s** vis+txt @ **152–156 MiB** VRAM (**16×–35×** faster than ComfyUI **22.2–48.4 s**), cos=**0.999623** text / **0.999519** vis+txt, **0 B** leak.
- **FD-Q21-W1 — WanVAE / Texture-Fix VAE:** `cuda/src/fdit_qwen21_vae.cu` (**5** exports) — pure-CUDA 64-ch `16×` RGBA WanVAE & Texture-Fix VAE (rFID **2.06**; encode **30.2 ms** cos=**0.999986**, decode **105.4 ms** cos=**0.999869**, **1520 MiB** VRAM, **0 B** leak).
- **FD-Q21-W2 + W5c — 7B DiT:** `cuda/src/fdit_qwen21_dit.cu` (**6** exports) — pure-CUDA 7B INT8-ConvRot 32-layer DiT (Base cos=**0.998422**, Turbo cos=**0.998737**, Prefix KV Cache bit-exact `HIT==MISS 0.000e+00`, **72.6 ms/step** cached, **7346 MiB** VRAM, decoupled `FditQwen21BlockHookFn` callback).
- **FD-Q21-W3/W3b — FunControlNet:** `cuda/src/fdit_qwen21_fun_ctrl.cu` (**6** exports) — pure-CUDA 129-ch `QwenImage21FunControl` Union Inpaint + ControlNet with IMMA Tensor-Core **651×** speedup (**12.28 ms** for all 16 blocks vs ComfyUI PyTorch **17.31 ms** = **1.41×** faster), cos=**0.999631**, **254 MiB** streaming VRAM.
- **FD-Q21-W5b/W5c — E2E Pipeline:** `cuda/src/fdit_qwen21_pipeline.cu` (**3** exports) — full sequential zero-Python orchestrator + optional `fdit_lora_fold_convrot` + live 16-block FunControlNet: **512×512** 8-step Turbo E2E **9.05 s @ 7.23 GiB** peak VRAM, **256×256** 4-step warm **4.55 s**, live FunControlNet E2E **7.57 GiB** peak VRAM, **0 B** VRAM leak.
- **FD-W24a — Optical Sculpt:** `cuda/src/fdit_optical_sculpt.cu` (**2** exports) — pure-optical zero-silhouette-mask He guided filter + geometric `Cos^4` vignette + physics-derived `2R` `mean_a` edge guard: **8.11 ms @ 26MP** (**220×** faster than PyTorch **1.8 s**), **2.10×** fabric-fold 3D relief, **0.0076–0.0090 EV** both-polarity halo, **0.0008°** BG hue drift, **0%** clip, CUDA Graph replay PASS, **0 B** leak.
- **FD-W21d-v2 — Dodge & Burn v2:** `cuda/src/fdit_dodge_burn_v2.cu` (**2** exports) — **3.33 ms @ 26MP** zero-halo OKLab D&B with fixed-L gamut bisection.
- **Wave-19..23 Pro Color/Retouch Suite:** `fdit_auto_balance`, `fdit_color_match`, `fdit_color_wheels`, `fdit_dehaze_clarity` (**12.65 ms @ 26MP**), `fdit_dodge_burn`, `fdit_freq_sep`, `fdit_guided_diff_mask` (**14.89 ms @ 26MP**), `fdit_highlight_recovery`, `fdit_hsl_selective`, `fdit_layer_stack`, `fdit_lens_optics`, `fdit_local_tonemap` (**8.57 ms @ 26MP**), `fdit_normal_masks`, `fdit_output_sharpen`, `fdit_skin_harmonize`, `fdit_skin_retouch` (**8.69 ms @ 26MP**), `fdit_tone_curve`, `fdit_white_balance`.

### Verified
- Total C ABI surface: **`377` `FDIT_API` exports across `52` public headers** compiled from **`60` pure-CUDA/C++ sources** (`377/377` Rust FFI parity via `w2_full_ffi_parity.rs`, `scripts/build_windows.ps1` ExpectedExports=377), **0** leaked symbols, `STACK:0`/`LOCAL:0` verified on real RTX 5060 Ti 16GB (`sm_120`) + `sm_80` (2026-12-09). Zero Python / zero PyTorch / zero ComfyUI in the Qwen-Image-2.1 runtime path.

## Wave FD-W11 – FD-W16e — BEN3 Matting, Flow-Matching Edits, OT Tone Mapping, Helmlab Color, Pore Graft/COFb, 3D Angel-Halo (HEAD `de926e4`)

### Added
- **FD-W11 — BEN3 Foreground Matting:** `cuda/src/fdit_ben3.cu` / `cuda/include/fdit_ben3.h` — PramaLLC/BEN3 DINOv3+DPT multi-hypothesis foreground matting (4 exports; 253 → 257).
- **FD-W12 — FCEdit & DecFlowEdit:** `cuda/src/fdit_edit_ops.cu` / `cuda/src/fdit_samplers.cu` — training-free flow-matching edit & self-localized editing (257 → 263).
- **FD-W13 — OT Tone Mapping + Pixel Relighting:** `cuda/src/fdit_darkroom_fx.cu` — 1D Wasserstein OT histogram transfer & 3D relight upgrades (263 → 267).
- **FD-W14 — Helmlab Perceptual Color Space:** `cuda/src/fdit_helmlab.cu` / `cuda/include/fdit_helmlab.h` — 15-stage analytical uniform perceptual color space + Rust FFI (267 → 271).
- **FD-W15a/b — Band-0 UHF Pore Graft + COFb Chroma-Gated Oklch:** `cuda/src/fdit_pore_graft.cu` / `cuda/include/fdit_pore_graft.h` + Rust FFI (271 → 277; live RTX 5060 Ti **41.86 ms** @ 26 MP Pore Graft, **2.41 ms** @ 26 MP COFb).
- **FD-W15c — MoGe-2 k_enc_proj SMEM Tiling:** coalesced 16×16 SMEM tiling for MoGe-2 encoder projection.
- **FD-W16a — Pure-CUDA 3D Angel-Halo:** `cuda/src/fdit_halo_3d.cu` / `cuda/include/fdit_halo_3d.h` + Rust FFI (277 → 279; live RTX 5060 Ti **0.381 ms** @ 26 MP, 0-ULP outside ROI, 11/11 FFI parity).
- **FD-W16d — MoGe-2 k_convt2x2 SMEM GEMM (#402, `de926e4`):** coalesced 16×16 `[16][17]`-padded smem GEMM (grid.z=4), **0 spills**, **96/96** live RTX 5060 Ti test_depth_bokeh PASS, depth_cos=1.000000.
- **FD-W16e — Z-Image CFG Persistent d_zero_cap (#399, `709b928`):** zero per-step cudaMalloc/cudaFree inside `fdit_zimage_sample_f32` CFG loop; test_zimage PASS.

### Verified
- Total C ABI surface: **`279` `FDIT_API` exports across `18` public headers** (`279/279` Rust FFI parity via `w2_full_ffi_parity.rs`, `scripts/build_windows.ps1` ExpectedExports=279), `STACK:0`/`LOCAL:0` on quad-arch `sm_80;86;89;120` at HEAD `de926e4`.

## Wave FD-W10c2 / FD-W12a–b — Depth & Bokeh Full-Surface Exposure, Zero-Trig Bokeh Kernel, SageAttention-2++ FP8-PV (`de69ddb`, `e0a8b9f`, `bb0fe6e`, `ca685ec`; master `bb0fe6e`)

### Added
- **FD-W10c2 — MoGe-2 Metric Depth + Physical Optical Bokeh across ALL 5 surfaces (`de69ddb`, #347-r2):** Exposed across the `253` C ABI exports, `ferrite-studio-core`, ferrite-server HTTP, ferrite-mcp stdio, ferrite-cli, and `17` ComfyUI nodes; **`225/225` Studio Rust tests PASS**, **`0` clippy warnings**.
- **FD-W12b — Zero-trig half-plane polygonal bokeh (`e0a8b9f`, #344-r2):** `cuda/src/fdit_depth_bokeh.cu` rewritten with tiered compile-time unroll (`4/8/16/32`) + `sqrtf(t2)` removal. Live RTX 5060 Ti ABBA: **`2.51×`** speedup at `r=18 blades=6` (`17.488 → 6.977 ms`, `-60.1%`) and **`2.49×`** at `r=64 blades=6` (`217.124 → 87.110 ms`, `-59.9%`).
- **FD-W12a — SageAttention-2++ FP8-PV QMMA (`bb0fe6e`, #352-r2):** `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` FP8-PV path in `cuda/src/fdit_sage_attn.cu` (`S_P=64`, `S_V=4`, m-shift for `l>64`, `8×` packed `cvt_f32x4_e4m3x4`). Live RTX 5060 Ti ABBA (`D=128`) up to **`1.355×`** (`N=1024 H=24 sol=0`: `0.255 → 0.188 ms`, `68.4 TFLOP/s`) and **`1.304×`** at `N=8192 H=24 sol=0` (`8.543 → 6.549 ms`, `125.9 TFLOP/s`; SOL-sparse peak `163.5 TFLOP/s`) — full matrix in [STRESS_AND_BENCHMARK_REPORT.md](STRESS_AND_BENCHMARK_REPORT.md) (Wave FD-W12 section).
- **ferrite-server `--tokenizer` fail-fast validation (`ca685ec`, #353):** Server exits immediately when the tokenizer fails to load; **`24/24` PASS**.

### Verified
- FD-W12b bokeh: `STACK:0`/`LOCAL:0` across `sm_80;86;89;120`, `max_abs <= 2.98e-7`, **`96/96 PASS`**, **`0 B`** VRAM leak.
- FD-W12a attention: accuracy `cos = 0.9993–1.000000`, **`0 B`** leak, `LOCAL:0` across all **`164`** kernel variants on `sm_80;86;89;120`; `STACK:0` on all dense `sm_120`/`sm_80`/`sm_86` variants.

## Wave FD-W7d / FD-W10a–c / FD-QFP — Z-Image Live Verification, MoGe-2 Depth & Bokeh, Fixed-Point NVFP4 Smoothing (`e19af39` .. `df01533`)

### Added
- **FD-W7d — Z-Image-Turbo live verification (`e19af39` / `5ae1a0a`):** Resident INT8 ConvRot + NVFP4 Schema A/B TC GEMM live-benchmarked on RTX 5060 Ti: `0.998 s` warm load (`14.1×` faster), `3.91 s` DiT (`2.34×` faster), `6.66 GiB` VRAM (`-46%`); `test_zimage` W7d synthetic suite + Windows temp/TempGuard hygiene.
- **FD-W10a/b/c — MoGe-2 metric depth & physical optical bokeh (`4138229`, `88e464e`, `678c193`, `df01533`):** MoGe-2-ViT-S metric depth + physical linear-light optical bokeh moved from Roadmap to Supported Models (`fdit_depth.h`, `fdit_depth_moge2.cu`, `fdit_depth_bokeh.cu`). Live RTX 5060 Ti: `depth_cosine=1.000000`, `normal_mean_cos=1.000000`, `mask_mae=8.727e-07`, `96/96 PASS`, `STACK:0`/`LOCAL:0`, `0 B` leak, CUDA-Graph zero-alloc bokeh; `253/253` FFI parity; Studio Core `depth_estimate`/`depth_bokeh`; ComfyUI `FerriteDepthMoGe2` & `FerriteDepthBokeh`. Server/CLI/MCP depth routes subsequently shipped in FD-W10c2 (`de69ddb`; see above).
- **FD-QFP — Fixed-Point Smoothing (`99a1dda`, arXiv:2612.05140):** opt-in `src/quantize_mixed_nvfp4.py --smooth-mode g16_fp` Fixed-Point Smoothing over g16 UE4M3 micro-blocks (+`0.827 dB` simulated NVFP4 PSNR over g16_rms, `<5 ms`/layer CPU, `15/15` tests; default g16_rms unchanged).

### Verified
- C ABI surface: **`253` `FDIT_API` exports across `14` public headers** (incl. `cuda/include/fdit_depth.h`), `253/253` Rust FFI parity via `w2_full_ffi_parity.rs`, `0` missing, `STACK:0`/`LOCAL:0` on quad-arch `sm_80;86;89;120`.
- ComfyUI node count: **`17` nodes** (added `FerriteZImageGenerate`, `FerriteDepthMoGe2`, `FerriteDepthBokeh`).

## Wave FD-W6b – FD-W9 — Full Surface Sync & Native Engines (2026-12-08, `9a518d4` .. `988d181`)

### Added
- **FD-W6b — Studio-core wiring (`9a518d4` / `298bced` / `88e9427`):** Real I2I renoise, Optical V4.2 / Despike / TPDF, SeedVR2 options (`color_fix` / `latent_noise` / `tile_overlap`), MiniMax H3 STREAM TE; E1-v2c inpaint / eraser / outpaint, AlphaAnything RGBA & BlazeFace FFI; Sovereign Guidance (CFG-Zero\* / APG / FreSca), Step-Cache, Samplers, Detail Daemon, `.fditkv` multi-ref KV persistence.
- **FD-W6c — Server & MCP exposure (`988d181`):** ferrite-server `/v1/*` + `/v1/mcp` expose guidance / step-cache / samplers / E1-v2c / Alpha / SeedVR2-opt with path-traversal guards and recipe validation (`reject_write_traversal`, percent-decode traversal defense).
- **FD-W6d — ComfyUI & CLI exposure (`f52f098`):** `comfy_node/nodes.py` and `ferrite-cli` expose the same guidance / step-cache / sampler / edit / Alpha / SeedVR2-opt surface.
- **FD-W7a1 — Native 16-ch VAE (`9b397db`):** Native zero-cuDNN 16-channel FLUX.1 / Z-Image-Turbo VAE decode / encode / strip support inside `fdit_flux2_vae.cu`.
- **FD-W7a2 — Z-Image-Turbo engine (`141fd0a`):** Native zero-cuDNN CUDA Z-Image-Turbo / Base / Edit 6B S3-DiT engine (`fdit_zimage.cu`, Tongyi-MAI Apache-2.0; dim=3840, 30 layers + 2 refiner layers, 3D RoPE `[32,48,48]`, RF Euler with static shift `3.0`, 8 Turbo CFG-free steps). Native engine + synthetic/unit parity verified; official-weight live bench on RTX 5060 Ti pending.
- **FD-W7b — Studio-core Z-Image binding (`537e0d4`):** `ferrite-studio-core` binds the full C ABI at full FFI parity (`w2_full_ffi_parity.rs`, `0` missing) incl. Z-Image-Turbo 6B S3-DiT, Qwen3-4B TE, 16-ch VAE, and Darkroom.
- **FD-W8 — BlazeFaceFullRange Face-ROI (`67b3b2b`):** Native zero-cuDNN CUDA BlazeFaceFullRange detector & Optical V4.2 Face-ROI emitter (`fdit_face_roi.cu`; IoU `0.9981`, `STACK:0`, zero per-call allocations in steady state).
- **FD-W9 — Step-cache & high-order samplers (`3a34393`):** TaylorSeer / MagCache zero-training multi-step caching + GITS / Heun\+\+ / `res_3s` samplers & schedules; bound in studio-core at `239/239` FFI parity (`fcb0683`) before the final parity gate.

### Verified
- C ABI surface at wave close: full `FDIT_API` export parity with `0` local/stack spills on quad-arch `sm_80;86;89;120` (superseded by Wave FD-W10: **`253` exports across `14` public headers**, `253/253` Rust FFI parity).
- Five native zero-cuDNN model families: (a) FLUX.2 Klein 4B / 9B / 9B-KV Multi-Ref (NVFP4/W4A8/W6A8/INT8), (b) FLUX.3 Klein / Klein-SD flow_map / E1-v2c Inpaint-Eraser-Outpaint, (c) MiniMax H3 20B (W4A8 + Qwen3-VL-32B TE + 24L ViT VAE), (d) SeedVR2 3B & 7B-sharp 2K/4K Upscaler, (e) Z-Image-Turbo / Base / Edit 6B S3-DiT + native 16-ch FLUX.1/Z-Image VAE.
- Live-benchmarked on RTX 5060 Ti with official weights: FLUX.2 Klein 4B/9B/KV, FLUX.3 Klein/SD, MiniMax H3 20B, SeedVR2 3B/7B, BlazeFaceFullRange (IoU `0.9981`). Z-Image-Turbo 6B S3-DiT was subsequently live-verified on RTX 5060 Ti in Wave FD-W7d (see above).

## Wave 1–6 — Unified Ecosystem (`c0edc7a` .. `5d22da7`)

### Added
- **Stage B Waves 1–6 (Windows merge + sync):** Integrated `origin/feat/windows-native-perf` with zero Linux WDDM leaks & CUDA-Graph parity (`c543d47`); synced Windows native perf gems and fixed `d_sol_tau` LSE forwarding (`c6664a5`: Qwen3-VL right-pad RoPE position_ids parity `0.6773 → 0.9975`, opt-in `FDIT_FLUX2_REF_MODE=bidir`, scoped zero-mutation LoRA bypass; verified `sm_86;120` 0 warnings, `229/229` exports, `19/19` ComfyUI tests, live RTX 5060 Ti TE + bidir + 8192-tok chunked MLP, `0 B` VRAM leak).
- **S=4608 token-chunked SwiGLU MLP scratch (Wave 2B, `26384e5`):** Chunked MLP activations at `kMlpChunkRows=4608` across FLUX.3/FLUX.2 double, single, and Ref-KV blocks; `1024²` stays on the fast unchunked path (`0 B` overhead, bit-exact).
- **229/229 Rust FFI + live pipeline (Wave 2C, `554587b` / `701e975` / `b9b27fe`):** Bound all `229/229` Ferrite-DiT C ABI exports with gcc-verified `repr(C)` parity; RAII `CudaRuntime`+`DeviceBuf` and `256 MiB` LRU `ShotStore`; real RAII CUDA GPU pipeline replacing all `StudioService` stubs (real Qwen3 TE, FLUX.2/FLUX.3 denoising with Euler/RES-2S/RES-2M/ER-SDE/DPM++2M, DyPE, NAG, Ref-KV, Hann FP16 VAE decode, GPU Darkroom, PNG8/JPG95/EXR16 export, SeedVR2 upscale, MiniMax H3; live RTX 5060 Ti E2E `268.6 ms` warm, `6.3 ms` darkroom, `0 B` VRAM leak).
- **ferrite-server (Wave 3, `ebf269f`):** Unified networked server (`/v1/*` + legacy `/api/*`, SHA-256 constant-time Bearer auth, content-addressed `/v1/assets`, single-writer GPU job queue with mid-step cancellation and live progress SSE/WS, binary `/v1/darkroom/render`, safe `/v1/export`, `--serve-ui`, `/v1/mcp` JSON-RPC 2.0 endpoint).
- **Studio UI redesign (Wave 4A/4B, `0647952` / `df42228`):** Networked `/v1/*` remote client, server store, SSE & binary Darkroom API; clean zero-jargon UI/UX redesign with Light/Dark themes, Server Switcher, Job Queue, and live 5-viewport Playwright visual & interactive QC (`1366/1920/2560` light, `1920` dark, `390` mobile, `0` errors, `0` overflow).
- **14 ComfyUI nodes (Wave 5A, `b0571ea`):** Zero-dependency stdlib HTTP/SSE client (`comfy_node/client.py`) with Bearer auth, `/v1/assets` upload/download, streaming SSE ProgressBar updates, and strict 4xx error propagation; preserved all `4` legacy nodes verbatim and added `10` production nodes = `14` total `NODE_CLASS_MAPPINGS`.
- **Dual-mode ferrite CLI (Wave 5B, `5cc55fe`):** `studio/crates/ferrite-cli` (`health`, `models`, `generate`, `edit`, `upscale`, `darkroom`, `lora`, `serve`) with local CUDA `StudioService` mode and remote `--server /v1/*` mode (strict URL validation, redirect guard, redacted `Debug api_key`, raw-byte UTF-8 SSE streaming + poll fallback, real `DarkroomSliders` & 16-bit EXR export); `184/184` workspace tests PASS.
- **Dual-mode ferrite-mcp (Wave 5C, `5d22da7`):** `studio/crates/ferrite-mcp` stdio JSON-RPC 2.0 server alongside the `/v1/mcp` HTTP endpoint.

## Unreleased — Open-Source Release Prep & Universal FLUX Foundations (`c0edc7a`+)

### Added
- **Windows Deep Silicon & WDDM Phase 2 Optimizations (`feat/windows-native-perf`, interleaved A/B verified on RTX 3060 `sm_86`):**
  - **W-1 — Single-Slab Resident `WeightArena` & `WinStagingPool`** (`cuda/src/fdit_flux3_engine.cpp`, `#ifdef _WIN32`, opt-outs `FDIT_NO_SINGLE_SLAB=1`, `FDIT_NO_PIN_CACHE=1`): Exact loaded-tensor key pre-pass collapses ~20 `cudaMalloc`/`cudaFree` WDDM VidMm calls to **1 contiguous slab** (saving **`-256.0 MiB` VRAM** on FLUX.3 checkpoints carrying unused conditioning tensors: `5,698 → 5,442 MiB`), paired with a device-keyed process-wide reusable pinned staging pool (`-15.2 ms` CLI load, `0 B` leak across repeated cycles, safe `std::atexit` teardown).
  - **W-2 — Opt-In Direct Unbuffered Overlapped NVMe Async Loader** (`cuda/include/fdit_safetensors.hpp`, `cuda/src/fdit_flux3_engine.cpp`, `#ifdef _WIN32`, `FDIT_WIN_DIRECT_IO=1`): `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (`QD=8`, 2 MiB sector-aligned chunks, zero extra CPU copy, automatic buffered fallback) delivering **`0 B` Windows Standby List growth** for tight-RAM multi-model hosts.
  - **W-3 — Device-Scalar `d_sol_tau` & 2-Slot LRU DiT CUDA Graph Cache** (`cuda/src/fdit_sage_attn.cu`, `cuda/src/fdit_flux3_engine.cpp`, `FDIT_CUDA_GRAPH=1`): Feeds `sol_tau` via `__ldg(d_sol_tau)` (hidden `fdit_detail` helpers, exact C ABI parity) so `--prog-ramp` and `--prog-sparge` replay one captured graph across varying `sol_tau` steps (`-39 ms/img` on 3× 4-step persistent batches, `-74..158 ms` on 8-step `--prog-ramp`, `-14.6 ms` on 4-step `--prog-sparge`, 0-ULP bit-exact; also eliminated 3 `sm_120` `STACK` spills).
  - **W-4 — Per-Tile CUDA Graph Cache for Zero-cuDNN FLUX.2 VAE** (`cuda/src/fdit_flux2_vae.cu`, `FDIT_VAE_CUDA_GRAPH=auto|1|0`): 8-entry LRU tile graph cache with hoisted prior-tile `ev_d2h_done` wait and eager tile-0 `cuBLASLt` warmup, cutting 4K tiled decode by **`-118.7 ms`** (`5×5`) and **`-114.1 ms`** (`7×7`) with `0 B` extra VRAM and bit-exact SHA-256 parity.
  - **W-5 — Single-Slab Contiguous `PinnedHostArena`** (`cuda/include/fdit_pinned_ring.hpp`, `cuda/src/fdit_flux3_engine.cpp`): Consolidates 38–43 per-block `cudaHostAlloc`/`cudaFreeHost` calls in `FDIT_STREAM_BLOCKS=1/2` into 1 contiguous pinned slab (`-210 ms` / `-13.1%` load, `-78.9 ms` / `-16.7%` teardown on Windows WDDM, cross-platform Windows + Linux).
  - **W-6 — 4 KiB PRMT-LUT `W4A8` & Zero-`I2FP` `W6A8` Fused IMMA GEMMs** (`cuda/src/fdit_int8_gemm.cu`): Precomputes CTA-local 4 KiB FP8×codebook SMEM LUT via warp-register shuffle and unpacks 4 nibbles in 6 ALU ops (`PRMT+LOP3`) overlapped with IMMA on `sm_80/86` (`70.2 TOPS`, **`1.77×`** `4096³` GEMM, **`1.36×` / `-1,039 ms`** faster 4-step `FDIT_LOW_VRAM=1` W4A8 DiT `3,953 → 2,914 ms` while saving `54–96 MiB` VRAM, 0-ULP bit-exact, `12/12` GEMM kernels `STACK:0 LOCAL:0` across `sm_80;86;120`).
  - **W-7 — Windows Silicon Tuning Guide, FLUX.3 Shift Schedule & Full Real-World Stress Report**: Added [WINDOWS_OPTIMIZATION_PLAN.md](WINDOWS_OPTIMIZATION_PLAN.md), Windows Silicon Tuning Guide in [BUILD_AND_USAGE.md](BUILD_AND_USAGE.md), and Section 6 (RTX 3060 12 GB WDDM T2I/I2I/4K/20× Soak/10× Swap/PyTorch BF16 Oracle Parity) in [STRESS_AND_BENCHMARK_REPORT.md](STRESS_AND_BENCHMARK_REPORT.md).
- **Official `FLUX.3` `ModelSamplingFlux` Shift Schedule (`--flux3-shift` / `--shift <mu>`) & ComfyUI Node Auto-Schedule** (`cuda/tests/test_flux3_engine.cpp`, `comfy_node/nodes.py`): Added `--flux3-shift` ($\mu = \ln(6.93) = 1.93586$, matching ComfyUI `supported_models.Flux3`) and custom `--shift <mu>` (`--shift 0` forces linear), auto-enabled on `FLUX.3 SD` (`flow_map=1`) checkpoints while keeping `flow_map=0` defaults bit-identical (recovering **`+5.5 to +7.8 dB` PSNR** vs PyTorch BF16: `18.01 → 23.50..25.81 dB`, and added optional `sigma_schedule="auto"` to `FerriteDiTFlux3SampleStandalone`).
- **Windows Native Performance & Portability (`#ifdef _WIN32` / `win32`):**
  - Multi-threaded per-handle Win32 `ReadFile` + `4×16 MiB` pinned staging ring + WDDM `cudaStreamQuery` flush in `FditFlux3Engine` and zero-mmap decoder loading in `FditFlux2Vae`, cutting Windows RTX 3060 (`sm_86`) cold checkpoint load by **`3.2–3.5×`** (`FLUX.3 INT8`: `~2.39 s → ~0.67 s`; `W4A8`: `~1.45 s → ~0.46 s`) and eliminating `~0.7–1.0 s` `UnmapViewOfFile` stalls (opt-out `FDIT_WIN_MMAP_LOAD=1`).
  - WDDM cross-stream `cudaStreamQuery` flushes in `fdit_pinned_ring.hpp` and multi-tile `fdit_flux2_vae.cu` D2H overlap loops.
  - Windows Python 3.8+ `os.add_dll_directory` CUDA toolkit auto-resolution in `src/fdit_cuda_ext.py` and `src/quantize_mixed_nvfp4.py`, plus `FILE_TYPE_DISK` hardening in `fdit_safetensors.hpp` and auto-discovery (`vswhere`, CUDA `>= 12.8`, exact export-count `dumpbin /exports` gate) in `scripts/build_windows.ps1`.
  - Clean `0`-warning MSVC 2022 `/W4` + CUDA 12.8 triple-arch (`sm_80;86;120`) build (`124/124` `LOCAL:0`, `124/124` `STACK:0` on `sm_80`/`sm_86`).
- **`FLUX.3 SD` (`flow_map=1`) Multi-Step `d_txt_in_cache` & CUDA Graph Support** (`cuda/src/fdit_flux3_engine.cpp`): Caches `txt_in` projection across steps when `reuse_txt != 0` (fixing `rc=-16` on steps `1..N-1` when `txt_bf16 == nullptr`) and runs `txt_mode_blocks` inside the capturable step body so `FDIT_CUDA_GRAPH=1` works on `flow_map` checkpoints with 0-ULP bit-exact parity.
- **Universal FLUX Quantizer Depth Auto-Detection** (`src/quantize_mixed_nvfp4.py`, `src/quantize_mixed_w4a8.py`): Replaced hardcoded `single_blocks.{23,27}` with dynamic `num_single - 1` / `num_single - 2` detection supporting `FLUX.2 [klein] 4B` (`5d/20s`), `FLUX.2 [klein] 9B` / `9B KV` (`8d/24s`), `FLUX.3` (`5d/28s`), and `FLUX.2 [dev] 32B` (`8d/48s`), plus protection for `time_in`, `guidance_in`, and `vector_in`.
- **Optional `guidance_in` Support for `FDIT_ARCH_FLUX2`** (`cuda/src/fdit_flux3_engine.cpp`): Loads `guidance_in.{in,out}_layer.weight` when present in `.safetensors` headers (default `4.0`, controlled via `FDIT_GUIDANCE` or CLI `--guidance`), unlocking `FLUX.2 [dev] 32B` without altering the C ABI.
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
- **`K-21b` (`73b0da7`):** Cleaned dynamic symbol table to **exact `FDIT_API` export count** and removed redundant default-stream sync on async VAE upload.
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
