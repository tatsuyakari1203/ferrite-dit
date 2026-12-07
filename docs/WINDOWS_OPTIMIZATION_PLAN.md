# Ferrite-DiT Windows Deep Silicon & WDDM Optimization Plan

**Target Branch:** `feat/windows-native-perf` (isolated from `master` for independent Linux verification)  
**Hardware Reference:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs, 360 GB/s GDDR6, PCIe Gen4 x16, measured pinned H2D ceiling `22.80 GiB/s` / `208.3 ms` per `4.86 GiB`)  
**Toolchain:** MSVC 19.38 (`/W4 /EHsc`), CUDA Toolkit 12.8 (`sm_80;86;120`), Windows 11 WDDM (`HwSchMode=1` baseline)  
**Engineering Mandate:** Extract maximum silicon utilization on Windows WDDM without regressing Linux performance, compile cleanliness (`-Wall -Wextra`), C ABI hygiene (exact `50/50` exported `fdit_*` symbols), register hygiene (`100% LOCAL:0` across `sm_80;86;120`, `100% STACK:0` on `sm_80`/`sm_86`), determinism (`SHA-256` bitwise parity), or VRAM budget (`0 B` leak across repeated cycles). Every change is gated by **interleaved A/B benchmarks** on the same hardware, prompt, seed, and thermal regime; changes that tie within noise or regress peak VRAM without a clear throughput gain are discarded per [`docs/CONTRIBUTING.md`](CONTRIBUTING.md).

---

## 1. Phase 1 Baseline (Landed in `d7efb68` + `67daec5`)

Phase 1 established a `0`-warning triple-arch Windows build, Windows DLL discovery, WDDM command-buffer flushes (`cudaStreamQuery`), a 4-thread per-handle Win32 `ReadFile` + `4×16 MiB` pinned staging ring loader (`3.2×` faster than `MapViewOfFile`), and `flow_map=1` `txt_in` caching (`FDIT_CUDA_GRAPH=1` enabled on FLUX.3 SD).

| Workload (`1024×1024`, 4 steps, `--prog-ramp`, RTX 3060 12 GB WDDM) | Before Phase 1 (`mmap`) | Phase 1 Baseline (`67daec5`) | Golden Output SHA-256 |
|---|---:|---:|---|
| FLUX.3 SD `INT8` (`5.43 GiB` file, `4,863.4 MiB` weights) — `[LOAD]` | `2,171 ms` | **`669–670 ms`** | `629989D7F710C83E...` |
| FLUX.3 SD `INT8` — DiT 4 steps (`--prog-ramp`) | `2,550 ms` | `2,544–2,656 ms` | `629989D7F710C83E...` |
| FLUX.3 SD `INT8` — VAE decode (`1024×1024`, `auto_fp16`) | `346 ms` | `344–349 ms` | — |
| FLUX.3 SD `INT8` — E2E Wall (`dit_free = 37–42 ms`) | `5,226–5,337 ms` | **`3,704–3,829 ms`** | `629989D7F710C83E...` |
| FLUX.3 SD `W4A8` (`3.48 GiB`, `FDIT_LOW_VRAM=0`) — `[LOAD]` / E2E | `1,394 ms` / `4,498 ms` | **`446–463 ms`** / **`3,557–3,574 ms`** | `9C28F2C0C6F9E421...` |
| FLUX.3 SD `W4A8` (`FDIT_LOW_VRAM=1`, fused in-register, `--attn sage`) — DiT | `5,170 ms` | `5,170 ms` | `14C20A91...` (verify) |
| FLUX.3 SD `INT8` Low-VRAM Streaming (`FDIT_STREAM_BLOCKS=2`) — `[LOAD]` / DiT / `dit_free` | — | `1,442 ms` / `3,214 ms` / `494.5 ms` (`+1,318 MiB` VRAM) | — |
| Standalone Zero-cuDNN VAE `1024×1024` (`auto_fp16`) | `355 ms` | `344–364 ms` (`908 MiB` vs PyTorch `673.4 ms` / `2,363 MiB`) | — |
| Standalone Zero-cuDNN VAE `4096×4096` Tiled (`sync_gn=1`, `5×5` `64/12`) | — | `8,904 ms` (`813 MiB` scratch) | `E7BAF17C104B7DFA...` |
| Standalone Zero-cuDNN VAE `4096×4096` Tiled (`sync_gn=1`, `7×7` `44/8`) | — | `7,874 ms` (`401 MiB` scratch) | `95B2C7B056D2BAE4...` |

### Verified Windows Anti-Patterns (Do Not Repeat)

Microbenchmarks during Phase 1 proved the following approaches **regress** Windows WDDM performance and must never be reintroduced:

1. **`cudaHostAlloc` / `cudaFreeHost` on a concurrent background thread (`fdit_flux2_vae_create`)**: Calling `cudaHostAlloc(94.8 MiB)` + `cudaFreeHost` inside the `vae_pre` thread overlapped with DiT Steps 0–1 triggers two global WDDM VidMm sync stalls (`2 × ~720 ms`), regressing VAE preload to `1,448–1,770 ms` and stalling DiT by `+700 ms`. Keep `new uint8_t[]` in `fdit_flux2_vae_create`.
2. **`FILE_FLAG_SEQUENTIAL_SCAN` on multi-threaded `ReadFile`**: Serializes Windows Cache Manager prefetch across threads (`833 ms` vs `547 ms` with plain `FILE_ATTRIBUTE_NORMAL`).
3. **`cudaHostAllocWriteCombined` for upload staging rings**: Slower (`766 ms`) than `cudaHostAllocDefault` (`547 ms`) because `ReadFile` / cache-line transfers suffer WC flush penalties.
4. **Sliding `MapViewOfFile` views (`8 MiB`)**: Causes heavy kernel section-view churn (`1,802 ms`).

---

## 2. Phase 2 Deep Optimization Workstreams (W-1 through W-7)

Work is partitioned across three parallel swarm engineering tracks with disjoint file ownership, followed by sequential single-GPU interleaved A/B gating by the coordinator:

| ID | Workstream | Priority | Target Files | Swarm Owner | Expected Mechanism |
|---|---|---|---|---|---|
| **W-1** | Single-slab resident `WeightArena` + reusable process-wide pinned staging pool | P0 | `cuda/src/fdit_flux3_engine.cpp` | `win-io-arena` | Collapse ~20 `cudaMalloc`/`cudaFree` VidMm round-trips to 1 slab; reuse `4×16 MiB` pinned staging ring across repeated `fdit_flux3_create` loads (ComfyUI/batch/server). |
| **W-2** | Direct unbuffered overlapped NVMe async loader (`FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`) | P0 | `cuda/include/fdit_safetensors.hpp`, `cuda/src/fdit_flux3_engine.cpp` | `win-io-arena` | Opt-in (`FDIT_WIN_DIRECT_IO=1`) 4 KB-aligned overlapped NVMe DMA straight into pinned staging slots, bypassing OS page cache & CPU `CcCopyRead` for cold-disk / low-RAM / multi-model switching. |
| **W-3** | Device-scalar `d_sol_tau` for CUDA Graph capture & replay on `--prog-ramp` / `--prog-sparge` | P1 | `cuda/src/fdit_sage_attn.cu`, `cuda/src/fdit_flux3_engine.cpp` | `wddm-graphs` | Read `sol_tau` from an asynchronously updated 4-byte device scalar (`__ldg(d_sol_tau)`) so `StepGraphKey` is `sol_tau`-invariant, enabling one-shot CUDA Graph capture & replay across all sparse steps (`1..N-1`) on Windows WDDM and Linux. |
| **W-4** | Per-tile CUDA Graph cache for zero-cuDNN FLUX.2 VAE decoder | P1 | `cuda/src/fdit_flux2_vae.cu` | `wddm-graphs` | Cache captured `cudaGraphExec_t` per `(th, tw, gn_mode, gn_alpha, need_rgb, opt_rgb8_mode)` after tile-0 `cuBLASLt` warmup; hoist prior-tile `ev_d2h_done` wait outside capture so 4K (`25–49` tiles) collapses `~8,500–10,000` WDDM launches to 1 graph launch per tile. |
| **W-5** | Single-slab contiguous `PinnedHostArena` for low-VRAM block streaming (`FDIT_STREAM_BLOCKS=1/2`) | P2 | `cuda/include/fdit_pinned_ring.hpp`, `cuda/src/fdit_flux3_engine.cpp` | `win-io-arena` | Replace 38–43 separate `cudaHostAlloc`/`cudaFreeHost` calls (~`495 ms` teardown, `1,442 ms` load) with 1 contiguous pinned slab sliced across streamed blocks (with chunked/per-block OOM fallback). |
| **W-6** | Register-shuffle LUT optimization for `wxa8_gemm_bf16_fused_kernel` (`FDIT_LOW_VRAM=1`, `sm_86`) | P3 | `cuda/src/fdit_int8_gemm.cu` | `sm86-w4a8-kernel` | Replace 32×/K-tile bank-conflicting SMEM `s_cb[nib]` loads with warp-register `__shfl_sync(0xFFFFFFFFu, reg_cb, nib, 16)`, hoist finite-checks per 16-element group, and use PTX `cvt.rni.s32.f32` + `__byte_perm` for `0-ULP` bit-exact dequantization with `LOCAL:0` / `STACK:0`. |
| **W-7** | Windows Silicon Tuning Guide, final interleaved A/B report & release gates | P0 | `docs/WINDOWS_OPTIMIZATION_PLAN.md`, `docs/BUILD_AND_USAGE.md`, `docs/CHANGELOG.md` | `coordinator` | Document HAGS (`HwSchMode=2`), NVIDIA Control Panel (`Prefer Maximum Performance`, `No Sysmem Fallback`), CUDA 13.x alignment with PyTorch `cu130` (`-200..400 MiB` duplicate cuBLASLt VRAM), all new env toggles, and final verified numbers. |

---

## 3. Detailed Technical Designs & Safety Invariants

### W-1: Single-Slab Resident `WeightArena` + Process-Wide `WinStagingPool`
- **Single-Slab `WeightArena` (`#ifdef _WIN32`, opt-out `FDIT_NO_SINGLE_SLAB=1`)**:
  - When `!no_weight_arena && !arena.stream_active && env_res_single < 0`, pre-compute exact resident aligned bytes from the parsed safetensors header (`sum(align256(end - begin))` across resident tensors, excluding 4-byte `*.tscale_nvfp4` CPU scalars) and call `arena.reserve_single_slab(exact_bytes)`.
  - If single-slab `cudaMalloc` fails (fragmented VRAM), seamlessly fall back to the existing `256 MiB` first-fit multi-slab allocator (`0` regressions on tight VRAM).
  - Exact `0 B` VRAM waste vs multi-slab (typically saves `1–16 MiB` of slab tail rounding while collapsing ~20 `cudaMalloc` + ~20 `cudaFree` WDDM VidMm calls to **1**).
- **Reusable `WinStagingPool` (`#ifdef _WIN32`, opt-out `FDIT_NO_PIN_CACHE=1`)**:
  - Thread-safe singleton (`std::mutex`) holding one reusable `4×16 MiB` pinned host staging ring + 4 `cudaEventDisableTiming` events bound to `dev_id`.
  - Checkout borrows the cached ring (`in_use = true`); concurrent callers fall back to a temporary per-call `StagingRing`.
  - Clean exit via `std::atexit` (runs *before* `DllMain(DLL_PROCESS_DETACH)` while CUDA runtime is still alive, ignoring `cudaErrorCudartUnloading`), preventing both `DllMain` teardown deadlocks and `compute-sanitizer --leak-check full` false leaks.

### W-2: Direct Unbuffered Overlapped NVMe Async Loader (`FDIT_WIN_DIRECT_IO=1`)
- **Why Opt-In**: Warm Windows Page Cache reads from RAM at `~7–10 GiB/s`, whereas `FILE_FLAG_NO_BUFFERING` always reads from physical NVMe (`~2–6 GiB/s` depending on drive). Direct I/O shines on **cold-disk loads**, **multi-model ComfyUI switching** (zero Windows Standby List pollution), and **tight-RAM hosts**.
- **Sector-Alignment Contract**:
  - Query volume physical/logical sector size via `GetDiskFreeSpaceW` (default `4096`; if `> 4096` or non-power-of-two, fall back automatically to buffered `WinFileReader`).
  - Open handle with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`.
  - For each contiguous tensor batch span `[f0, f0 + flen)`, compute `f0_aln = f0 & ~(sector - 1)`, `lead = f0 - f0_aln`, `rlen_aln = align_up(lead + flen, sector)`.
  - Slice each pinned staging slot (with `+2 * sector` alignment headroom) into sector-aligned sub-requests (`2–4 MiB` chunks) submitted asynchronously via overlapped `ReadFile` + IOCP (`CreateIoCompletionPort`, queue depth `4–8`) straight into the pinned staging slot, then enqueue `cudaMemcpyAsync` from `slot_buf + pin_aln + lead` (`0` extra CPU copy).
  - Automatic transparent fallback to buffered `WinFileReader` on any `CreateFileW` or sector precondition failure.

### W-3: Device-Scalar `d_sol_tau` for Progressive-Sparsity CUDA Graphs
- In `cuda/src/fdit_sage_attn.cu`:
  - Add optional trailing parameter `const float* __restrict__ d_sol_tau = nullptr` to `sage_attn_int8_kernel` and `launch_sage_attn_impl`.
  - Compute `const float eff_tau = (d_sol_tau != nullptr) ? __ldg(d_sol_tau) : sol_tau;` right before `sol_thr = mean_p + eff_tau * sqrtf(var_p);`.
  - Expose `d_sol_tau` ONLY through `namespace fdit_detail` (`FDIT_DETAIL_HIDDEN`), preserving exact **`50/50` exported `fdit_*` C ABI symbols**.
- In `cuda/src/fdit_flux3_engine.cpp`:
  - Allocate a 4-byte device scalar `d_sol_tau` + 4-byte pinned host `h_sol_tau_pinned` in `FditFlux3Engine` (freed cleanly in `~FditFlux3Engine`).
  - Remove `sol_tau_bits` from `StepGraphKey` and stop calling `invalidate_graph()` in `fdit_flux3_set_attn_mode` when only `sol_tau` changes.
  - Before graph capture/launch in `fdit_flux3_forward`, asynchronously copy `*h_sol_tau_pinned = eng->sol_tau` to `d_sol_tau` on `stream` (outside graph capture, identical to `d_temb`).
  - Maintain a compact 2-entry graph cache (dense + sparse) so multi-image ComfyUI batches replay Step 0 *and* Steps 1..N-1 with zero re-capture.

### W-4: Per-Tile CUDA Graph Cache for Zero-cuDNN FLUX.2 VAE
- In `cuda/src/fdit_flux2_vae.cu`:
  - Audit confirmed `decode_tile` contains **zero** `cudaMalloc`, **zero** `cudaStreamSynchronize`, and **zero** `cudaFuncSetAttribute` once tile-0 warms `algo_cache`.
  - Key per-tile graph cache (`max 8 entries`) by `{th, tw, gn_mode, float_bits(gn_alpha), need_rgb, opt_rgb8_mode}` (with `opt_rgb8_out` pointer validation).
  - **Multi-Tile Sync Safety**: Hoist `cudaStreamWaitEvent(stream, prev_d2h_ev, 0)` immediately *before* launching/capturing the tile graph and pass `wait_rgb_free_ev = nullptr` inside capture, avoiding illegal external event waits inside a reusable graph while keeping `d_rgb_tile` 100% race-free (`0.55 ms` D2H vs `~350` WDDM launches eliminated per tile).
  - Handle legacy `stream == nullptr` via a reusable internal non-blocking `graph_stream` + `graph_sync_ev` (cleaned up in `free_scratch()` / `~FditFlux2Vae()`), and skip capture when `cudaStreamIsCapturing` is already active.
  - Controlled via `FDIT_VAE_CUDA_GRAPH` (`0` = off, `1` = force on; default determined by interleaved A/B gate).

### W-5: Single-Slab Contiguous `PinnedHostArena` (`FDIT_STREAM_BLOCKS=1/2`)
- In `cuda/include/fdit_pinned_ring.hpp`:
  - Add non-owning slice support (`bool owns_ptr`) to `PinnedHostBlock` and a `PinnedHostArena` RAII owner holding 1 contiguous `cudaHostAlloc(..., cudaHostAllocPortable)` slab (or fallback slabs).
- In `cuda/src/fdit_flux3_engine.cpp`:
  - Declare `PinnedHostArena stream_host_arena` BEFORE `DoubleBufBlockStreamer streamer` in `FditFlux3Engine` so `streamer` always drains H2D DMA before `cudaFreeHost`.
  - Collect all streamed block `BlockPacker` recipes first, allocate ONE contiguous pinned slab for the exact aligned sum, slice each block into it, and populate via multi-threaded `WinHostRead` (Windows) or `memcpy` (Linux). Graceful fallback to chunked/per-block allocation if contiguous lock fails.

### W-6: Register-Shuffle LUT `wxa8_gemm_bf16_fused_kernel` (`sm_86`, `FDIT_LOW_VRAM=1`)
- In `cuda/src/fdit_int8_gemm.cu`:
  - Eliminate `__shared__ float s_cb[16]` and its `__syncthreads()` completely: each lane holds `float reg_cb = codebook ? codebook[lane & 15] : (static_cast<float>(lane & 15) - 8.0f);` in 1 register, plus warp-uniform `bool cb_all_finite = __all_sync(0xFFFFFFFFu, isfinite(reg_cb));`.
  - In `unpack_w4_group16`: replace 16× bank-conflicting `s_cb[nib]` reads with `__shfl_sync(0xFFFFFFFFu, reg_cb, nib, 16)` (`SHFL.IDX` width 16).
  - Hoist `isfinite(sr)` once per 16-element group: on the finite fast path (`cb_all_finite && isfinite(sr)`), compute `cvt.rni.s32.f32` + integer clamp `[-127, 127]` + `__byte_perm` packing (exact `0-ULP` bit-for-bit match to `q_i8_safe` across all finite inputs); fall back to exact `q_i8_safe` only when `!cb_all_finite || !isfinite(sr)`.
  - Apply the same hoisted `isfinite(sr)` + `cvt.rni.s32.f32` + `__byte_perm` fast path to `unpack_w6_group16`.
  - Verify `0-ULP` exact parity across all `256` FP8 E4M3 codes × all codebook entries, `LOCAL:0`, and `STACK:0` on `sm_80`/`sm_86`.

---

## 4. Interleaved A/B Benchmark Results (Phase 2 — Verified on RTX 3060 12 GB WDDM)

> *All measurements below were collected sequentially on the idle RTX 3060 12 GB (`sm_86`, Windows 11 WDDM, `HwSchMode=1`) under identical prompt (`real_prompt_bf16.bin`, 80 tokens), seed (`42`), resolution (`1024×1024` / `4096×4096`), and thermal regime using interleaved A/B rounds comparing Phase 1 (`67daec5`) vs Phase 2 (`HEAD`).*

| Workstream | Benchmark Workload | Phase 1 Baseline (`67daec5`) | Phase 2 Result | Measured Delta / Speedup | Peak VRAM Delta | Verdict |
|---|---|---:|---:|---:|---:|---|
| **W-1** Single-Slab `WeightArena` + `WinStagingPool` | FLUX.3 SD `INT8` (`5.43 GiB`) 4× create/destroy + CLI `[LOAD]` | `c0=679.1 ms`, `rep=630.9 ms`, CLI `673.4 ms`, `free=38.1 ms`, `5,164 MiB` | **`c0=665.0 ms`**, **`rep=626.9 ms`**, CLI **`658.2 ms`**, `free=35.5 ms`, **`4,908 MiB`** | **`-15.2 ms`** CLI load, **`-8.8 ms`** vs `NO_PIN_CACHE`, **`0 B` drift** | **`-256.0 MiB` saved** (`5,698 → 5,442 MiB` E2E) | **KEEP (default ON)** |
| **W-2** Direct Unbuffered Overlapped NVMe (`FDIT_WIN_DIRECT_IO=1`) | `INT8` (`5.43 GiB`) & `W4A8` (`3.48 GiB`) cold-disk vs warm-RAM load | Warm RAM: `775 / 552 ms` (`7.0 / 6.3 GiB/s`); Cold buffered: `1,405 / 974 ms` (`3.86 / 3.57 GiB/s`) | Direct NVMe: `2,293 / 1,238 ms` (`2.37 / 2.81 GiB/s`, best `1,979 / 1,217 ms`) | Slower than OS-prefetched buffered `ReadFile`, **`0 B` OS Standby RAM growth** | `0 B` VRAM, **`-3.5..-5.4 GiB` OS Standby RAM saved** | **KEEP OPT-IN (`default 0`)** for tight-RAM multi-model hosts |
| **W-3** Device-Scalar `d_sol_tau` + 2-Slot LRU Graph Cache (`FDIT_CUDA_GRAPH=1`) | 3× `1024²` 4-st `--prog-ramp` batch; 8-st `--prog-ramp`; 4-st `--prog-sparge` | Batch: `2,550 ms/img`; 8-st: `5,162.0 ms`; 4-st sparge: `2,681.2 ms` | Batch: **`2,511.6 ms/img`**; 8-st: **`5,088.2 ms`** (best `5,024 ms`); sparge: **`2,666.6 ms`** | **`-39 ms/img`** batch, **`-74 ms`** (up to `-158 ms`) 8-st, **`-14.6 ms`** sparge, **bit-exact** | `+4 MiB` graph handles when `=1` (`0 B` when off) | **KEEP OPT-IN (`FDIT_CUDA_GRAPH=1`)**; also dropped 3 `sm_120` `STACK` spills to `0` |
| **W-4** Per-Tile VAE CUDA Graph (`FDIT_VAE_CUDA_GRAPH`) | 4K `5×5 (64/12, sync_gn=1)` & `7×7 (44/8, sync_gn=1)`; 1K 4× repeat | 4K `5×5`: `8,212.3 ms`; 4K `7×7`: `7,402.9 ms`; 1K r1..3: `308.5–313.1 ms` | 4K `5×5`: **`8,093.6 ms`**; 4K `7×7`: **`7,288.7 ms`**; 1K capture tax `+35 ms` on r1 | **`-118.7 ms` (`-1.4%`)** 4K `5×5`, **`-114.1 ms` (`-1.5%`)** 4K `7×7`, **bit-exact** | **`0 B` extra VRAM** | **KEEP AUTO ON for multi-tile** (`unset` = multi-tile only; `=1` all tiles; `=0` off) |
| **W-5** Single-Slab `PinnedHostArena` (`FDIT_STREAM_BLOCKS=2`) | FLUX.3 SD `INT8` `1024²` 4-st `--prog-ramp` (`+1,318 MiB` VRAM) | `[LOAD] = 1,600.2 ms`, `dit_free = 473.3 ms`, `DiT = 3,009.1 ms` | **`[LOAD] = 1,390.3 ms`**, **`dit_free = 394.4 ms`**, **`DiT = 2,995.8 ms`** | **`-210 ms` (`-13.1%`)** load, **`-78.9 ms` (`-16.7%`)** teardown, **bit-exact** | **`0 B`** (`1,318.0 MiB` steady) | **KEEP (default ON, Win + Linux)** |
| **W-6** 4 KiB PRMT-LUT `w4a8_gemm` + Zero-I2FP `w6a8_gemm` (`FDIT_LOW_VRAM=1`) | FLUX.3 SD `W4A8` `1024²` 4-st `--attn sage` (`0` unpack buffer) + `4096³` GEMM | DiT `3,952.7 ms` (E2E `4,883 ms`); `4096³` `3.488 ms` (`39.4 TOPS`) | DiT **`2,913.8 ms`** (E2E **`3,818 ms`**); `4096³` **`1.972 ms` (`69.7 TOPS`, `70.2 TOPS` MLP)** | **`-1,038.8 ms` (`1.36×`)** E2E DiT, **`1.77×`** GEMM, within `+6.5%` of `LV0` (`2,735 ms`), **0-ULP bit-exact** | **`-54 MiB` VRAM vs `LV0`** (`3,650 vs 3,704 MiB`) | **KEEP (default ON, Win + Linux)**; `12/12` GEMM kernels `STACK:0` on `sm_80/86/120` |
| **Combined E2E** | `1024²` 4-st `--prog-ramp` (`INT8` & `W4A8 LV0`) | `INT8`: `3,701.7 ms` (`5,698 MiB`); `W4A8`: `3,545.8 ms` (`3,704 MiB`) | `INT8`: **`3,698.9 ms` (`5,442 MiB`)**; `W4A8`: **`3,522.6 ms` (`3,704 MiB`)** | **`-256 MiB` VRAM** (`INT8`), **`-23.2 ms`** (`W4A8`), **100% golden SHA-256** | **`-256 MiB` (`INT8`) / `0 B` (`W4A8`)** | **ALL GATES PASSED** |

---

## 5. Verification & Release Gate Checklist (`docs/CONTRIBUTING.md`)

- [x] Clean out-of-source triple-arch build (`80;86;120`): **`0` warnings** (MSVC `/W4 /EHsc` + NVCC 12.8).
- [x] `dumpbin /exports`: exact **`50` `fdit_*` / `50` total** exported symbols.
- [x] `cuobjdump -res-usage`: **`100% LOCAL:0`** across `sm_80;86;120` (`128/128`), **`100% STACK:0`** on `sm_80` & `sm_86` (`128/128`), reduced `STACK` spills on `sm_120` (`10 → 6`, `12/12` GEMM kernels `STACK:0`).
- [x] `test_fwht256.exe`: PASS (`max_abs_err=0.0`, `max_qdiff=0`, `cos=1.0`, `303.9 GB/s`).
- [x] `compute-sanitizer --tool memcheck --leak-check full`: **`0` errors / `0 B` leaked**.
- [x] `tests/stress_test_ferrite_dit.py` (`fuzz cabi aspects leak50 p1 vae graph phase_h phase_i`, including `FDIT_VAE_CUDA_GRAPH=1` and real `flux2-vae.safetensors`): ALL PASS (`0 B` VRAM leak, `0.00 MiB` drift, 4/4 ComfyUI nodes OK).
- [x] Bit-exact golden SHA-256 parity across `INT8`, `W4A8` (normal + `FDIT_LOW_VRAM=1`), `FDIT_WIN_DIRECT_IO=1`, `FDIT_STREAM_BLOCKS=2`, `--prog-ramp` / `--prog-sparge` + `FDIT_CUDA_GRAPH=1`, and VAE `1K` / `4K` (`5×5`, `7×7`).
- [x] Full Linux `-Wall -Wextra` & `!defined(_WIN32)` static code audit on entire diff (`0` personal paths/secrets).
- [x] Clean commits (Conventional Commits) pushed to **`feat/windows-native-perf`** only (`master` untouched).
