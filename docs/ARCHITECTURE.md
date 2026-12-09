# Ferrite-DiT Architecture

Ferrite-DiT is a standalone, cross-platform C++17 / CUDA 17 inference library and CLI for open-weight FLUX diffusion transformers (`FLUX.2` and `FLUX.3`, with `FLUX.1` planned on the roadmap), plus native Qwen3 TE, FLUX.2 VAE Encoder + Decoder (with native 16-ch FLUX.1/Z-Image-Turbo VAE support), SeedVR2 SR, MiniMax H3, BlazeFaceFullRange Face-ROI, and Z-Image-Turbo / Base / Edit 6B S3-DiT engines. Its runtime links **only** `libcudart` and `libcublasLt` — no Python interpreter, no PyTorch, no cuDNN, no zlib/libpng, and no runtime shader compiler are required.

## System Overview

Ferrite-DiT is a **4-tier architecture**: the C++/CUDA core (`385` C ABI exports across `55` public headers compiled from `63` pure-CUDA/C++ sources, verified `385/385` by `w2_full_ffi_parity.rs` with `0` missing, `0` leaked symbols, and `STACK:0`/`LOCAL:0` on real RTX 5060 Ti 16GB (`sm_120`) + `sm_80`, verified 2026-12-09, re-verified at master `acf6df9`, and re-verified at HEAD `6eef915`) → `ferrite-studio-core` (Rust, `385/385` FFI bindings) → `ferrite-server` (`/v1/*` HTTP/SSE/WS) → four first-class clients (Studio Web/Tauri v2 UI, `17` ComfyUI nodes, dual-mode `ferrite` CLI, `ferrite-mcp`).

```mermaid
flowchart LR
    subgraph Offline["Stage 1: Conditioning & Optional Quantization"]
        TE["Native C++/CUDA Qwen3 TE<br/>(4B / 8B / 32B AWQ)<br/>or cached BF16 .bin"]
        QUANT["Offline Re-Quantizer<br/>(FWHT-256 ConvRot / SmoothQuant NVFP4)"]
        IMG["Optional Init Image<br/>Native VAE Encoder -> x0.bin (I2I)"]
    end

    subgraph Runtime["Zero-Python C++/CUDA Runtime (libferrite_dit.so / .dll)"]
        MMAP["mmap Safetensors Loader<br/>+ Async H2D Upload<br/>+ Step-2 Async munmap"]
        RING["Optional fdit_pinned_ring<br/>Double-Buffered PCIe<br/>Block Streamer (6-8 GB GPUs)"]
        DIT["FditFlux3Engine<br/>(FLUX.2 & FLUX.3 Auto-Detect)<br/>AdaLN + QKNorm+RoPE +<br/>SageAttn-2 / Sol / Sparge +<br/>NVFP4 / W4A8 / W6A8 / INT8 GEMM"]
        EULER["GPU-Resident FP32 Euler Loop<br/>(fdit_euler_step_f32_bf16)<br/>T2I & I2I (denoise in (0,1])"]
        VAE["FditFlux2Vae<br/>Native Encoder + Decoder<br/>Zero-cuDNN Winograd F(2,3) & IGEMM<br/>Hann Tiling · 8K O(1) Strip · EXR16"]
        PNG["Parallel Zero-Dep<br/>RFC-2083 PNG / P6 PPM Writer<br/>(Slice-by-8 CRC-32 + Adler-32)"]
    end

    TE --> DIT
    QUANT --> MMAP
    IMG --> EULER
    MMAP --> DIT
    MMAP -. low-VRAM .-> RING
    RING -.-> DIT
    DIT <--> EULER
    EULER -- "strict 2-stage teardown<br/>(free DiT before VAE scratch)" --> VAE
    VAE --> PNG
```

## Supported Transformer Families

Checkpoint architecture is auto-detected from the `.safetensors` header at load time:

| Architectural Property | `FDIT_ARCH_FLUX3` (`FLUX.3`) | `FDIT_ARCH_FLUX2` (`FLUX.2`) |
|---|---|---|
| Detection key | Default when `double_stream_modulation_img` absent | `double_stream_modulation_img.lin.weight` |
| Sequence ordering | `[img, txt]` (image tokens first) | `[txt, img]` (text tokens first) |
| RoPE 4-axis base $\theta$ / scale | $\theta = 10000$, spatial scale $0.5$ | $\theta = 2000$, spatial scale $1.0$ |
| Early / double blocks | `content_mode_blocks.image` + `txt_mode_blocks` (auto-counted) | `double_blocks.0..(nd-1)` (auto-counted: 5 / 8 / ...) |
| Single-stream blocks | `single_blocks.0..(ns-1)` (auto-counted: 28 / ...) | `single_blocks.0..(ns-1)` (auto-counted: 20 / 24 / 48 / ...) |
| Text input projection | `txt_in` (20480 → H, cached across steps) | `txt_in` (7680 / 12288 / 15360 → H, cached across steps) |
| Modulation vectors | `time_in(t)`, `time_in(0)`, optional `ref_time_in(next_sigma)` | `time_in(t)` + optional `guidance_in(g)` (`FDIT_GUIDANCE`, default `4.0`) |
| Single-block MLP concat | Separate `qkv`/`mlp_in` (shared AdaLN) | Fused `linear1` (`3H + 2*mlp_h`), `linear2` (`H + mlp_h`) |
| Mixed quantization per layer | Auto-dispatched per linear: `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | Auto-dispatched per linear: `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` |

## Memory Management & Cold-Start Pipeline

Consumer GPUs (8–16 GB VRAM) suffer severe latency cliffs if text encoders, transformers, and VAE scratch buffers co-reside in VRAM. Ferrite-DiT eliminates PCIe thrashing through four cooperating mechanisms:

1. **Strict Two-Stage Zero-Swap Execution:** In `ferrite_dit_cli`, `FditFlux3Engine` allocates a single weight arena plus dynamic per-resolution scratch. After the final Euler step copies the compact `[1, 128, H/16, W/16]` BF16 latent (`1 MiB` at `1024²`), the engine and all scratch buffers are freed before VAE scratch is allocated. On GPUs with `>= 2 GiB` free VRAM, the lightweight `94.8 MiB` VAE decoder weights (without scratch) preload asynchronously on a background thread during the Euler loop (`FDIT_NO_PRELOAD_VAE=1` disables).
2. **Deferred Async `munmap` (`Step 2`):** Unmapping a `3.5–5.7 GiB` memory-mapped checkpoint triggers `~80–100 ms` of OS kernel TLB shootdowns (`mm->mmap_lock`). Scheduling `munmap` on a RAII-joined background thread at `forward_calls >= 2` (after Step 0 scratch setup and Step 1 sparse-attention cubin init) hides the full shootdown with zero step stall (`FDIT_NO_ASYNC_UNMAP=1` opts out).
3. **Async Double-Buffered PCIe Block Streaming (`fdit_pinned_ring`):** Setting `FDIT_STREAM_BLOCKS=1` (stream single blocks), `FDIT_STREAM_BLOCKS=2` (stream all blocks), or `FDIT_RESIDENT_BLOCKS=N` keeps a contiguous packed weight block in page-locked host memory and overlaps `cudaMemcpyAsync` H2D for block `i+1` behind compute of block `i` using two device staging slots. This allows `FLUX.3` and `FLUX.2` to run within **1.2–4.2 GiB VRAM** on 6–8 GB laptops and desktop GPUs.
4. **Two-Phase VAE Loader & Arch-Scoped `cuBLASLt` Warmup:** `fdit_flux2_vae_create` parses the safetensors JSON header and faults **only** the `94.8 MiB` decoder + batch-norm tensors (never paging in the `~225 MiB` encoder weights). `cuBLASLt` heuristic warmup runs concurrently on a background thread and compiles only the compute mode active for the current GPU architecture (`FP16 C16F` on `sm_86/89/120+`, `BF16 C32F` on `sm_80/90/100`), saving `137.6 MiB` of CUDA driver context memory.

## Image-to-Image (I2I) Rectified-Flow Pipeline

`ferrite_dit_cli` supports latent-space image-to-image transformation via `--init-latent <x0.bin> --denoise <strength>` (`strength` $\in (0, 1]$):

1. Encode an input RGB image to `[1, 128, H/16, W/16]` BF16 latent `x0` using `flux2-vae.safetensors` (matching ComfyUI's standard latent normalization).
2. Blend in FP32 with deterministic SplitMix64 Box-Muller Gaussian noise (or `--noise-bin`):
   $$x_{\text{init}} = (1 - d)\,x_0 + d\,\varepsilon, \qquad d = \text{denoise}$$
3. Integrate `steps` rectified-flow Euler steps over the linearly spaced schedule $\sigma_s = d\,(1 - s/\text{steps}) \to 0$ on the GPU-resident FP32 latent via `fdit_euler_step_f32_bf16`.
4. Decode the resulting latent through the zero-cuDNN Hann-tiled VAE.

When `--init-latent` is omitted and `--denoise == 1.0`, the code path executes the unmodified T2I schedule with 0-ULP identity.

## Zero-cuDNN Hann-Tiled VAE Decoder

The FLUX.2 / FLUX.3 VAE uses 128 latent channels (32 channels × 2×2 patchify with running batch-norm statistics, spatial factor `16×`). Ferrite-DiT's standalone decoder replaces cuDNN with custom CUDA kernels:

- **Winograd $F(2\times2, 3\times3)$ (`auto` / `wino`):** `2.25×` arithmetic reduction on `3×3` convolutions with vectorized `uint2`/`uint4` transforms and batched `cuBLASLt` GEMM (`16` independent frequency slices). On consumer GPUs (`sm_86/89/120+`), `FP16` tensor-core accumulation (`C16F`) executes at `2×` peak throughput vs `FP32` accumulation with **higher** PSNR vs FP64/FP32 reference (`+1.14 dB` over BF16 due to 10-bit vs 7-bit mantissa). Datacenter GPUs (`sm_80/90/100`) automatically retain `BF16 C32F`.
- **Implicit GEMM (`igemm`):** Used in `auto` mode for small/high-resolution shapes where Winograd transform overhead is suboptimal, featuring a zero-atomic `+0 B` SMEM-reusing fused GroupNorm-32 epilogue (`Cout=128`).
- **Producer-Fused GroupNorm-32 Epilogue:** Both FP16 and BF16 Winograd outputs and `igemm` accumulate the exact rounded BF16 output values into per-tile partial `(sum, sum_sq)` sums during store, eliminating `3.50 GB` of GroupNorm DRAM re-reads at `1024²` (`0` extra VRAM, `0` global atomics, deterministic bitwise reproducibility; opt-out via `FDIT_VAE_NO_FUSED_GN=1`).
- **In-Place Bottom-to-Top `upsample_conv3x3`:** Eliminates `96.3%` (`~7.6 MiB` prefix vs `208 MiB` at `1K`) of temporary upsample D2D copies.
- **Border-Aware 2D Raised-Cosine Hann Blending + Global GroupNorm Sync:** Any resolution (`512²` through `4096²` and arbitrary non-square multiples of 16) is tiled over `tile_latent × tile_latent` regions (`default 64`, or `48`/`44` for 4–8 GB GPUs) with `overlap_latent` (`default 12`). When `tiles > 1`, an optional strided FP32 global GroupNorm statistics pass (`sync_groupnorm=1`, blend factor `gn_blend_alpha`) locks tile luminance and contrast together, completely removing visible grid seams while keeping `4096²` peak VRAM down to **`641.6–1,051.6 MiB`**.

## C ABI Stability Contract

The public C ABI spans **`55` headers** in `cuda/include/` (`ferrite_dit_api.h`, `fdit_vae_ext.h`, …, the zero-Python Qwen-Image-2.1 stack headers `fdit_qwen21_tokenizer.h`, `fdit_qwen3vl_te.h`, `fdit_qwen21_vae.h`, `fdit_qwen21_dit.h`, `fdit_qwen21_fun_ctrl.h`, `fdit_qwen21_pipeline.h`, plus the pro-suite headers incl. `fdit_optical_sculpt.h`, `fdit_dodge_burn_v2.h`, the Wave-19..23 color/retouch headers, and the Wave FD-W25 optical finishing headers (`fdit_skin_blotch_v8.h`, `fdit_roi_chain_lock.h`, `fdit_lens_match.h`) compiled from **`63` pure-CUDA/C++ sources** in `cuda/src/`, exposing **exactly `385`** `extern "C"` `FDIT_API` symbols — verified by the `w2_full_ffi_parity.rs` gate (`385/385`, `0` missing, all bound verbatim in `src/ffi.rs`; zero leaked internal symbols). All internal fused helpers reside in `namespace fdit_detail` with `FDIT_DETAIL_HIDDEN` (`__attribute__((visibility("hidden")))` on ELF, omitted `__declspec(dllexport)` on Windows PE).

## Repository Layout

```text
ferrite-dit/
├── cuda/
│   ├── CMakeLists.txt           # Quad-arch CUDA build (links only cudart + cublasLt)
│   ├── include/                 # 55 public headers · 385 exported C ABI entry points
│   │   ├── ferrite_dit_api.h    # Core DiT/TE/VAE/sampler API
│   │   ├── fdit_vae_ext.h       # VAE encoder / EXR / 8K strip extensions
│   │   ├── fdit_darkroom_fx.h   # Darkroom Post-FX + Optical V4.2 + Despike
│   │   ├── fdit_lora_fold.h     # ConvRot LoRA folder
│   │   ├── fdit_optical_v4.h    # Optical V4.1/V4.2 chain & rubric
│   │   ├── fdit_optical_latents.h # FK Steering / FluxSpace / ConceptAttention latents
│   │   ├── fdit_edit_ops.h      # E1-v2c Inpaint/Outpaint/Eraser/LanPaint-RF
│   │   ├── fdit_seedvr2.h       # SeedVR2 3B/7B-sharp 1-step SR
│   │   ├── fdit_minimax_h3.h    # MiniMax H3 20B W4A8 engine
│   │   ├── fdit_alpha_decoder.h # AlphaAnything + MLFE matting
│   │   ├── fdit_samplers.h      # 8 samplers / 7 schedulers / CFG-Zero* / APG / FreSca
│   │   ├── fdit_face_roi.h      # BlazeFaceFullRange detector & Optical V4.2 Face-ROI
│   │   ├── fdit_zimage.h        # Z-Image-Turbo/Base/Edit 6B S3-DiT engine
│   │   ├── fdit_depth.h         # MoGe-2-ViT-S metric depth & physical optical bokeh
│   │   ├── fdit_ben3.h          # PramaLLC/BEN3 DINOv3+DPT foreground matting (Wave FD-W11)
│   │   ├── fdit_helmlab.h       # Helmlab perceptual color space (Wave FD-W14)
│   │   ├── fdit_pore_graft.h    # Band-0 UHF pore graft + COFb chroma-gated Oklch (FD-W15a/b)
│   │   ├── fdit_halo_3d.h       # Pure-CUDA 3D angel-halo (Wave FD-W16a)
│   │   ├── fdit_qwen21_tokenizer.h # Zero-dep Qwen3-VL BPE tokenizer & chat template (FD-Q21-W5d)
│   │   ├── fdit_qwen3vl_te.h    # Qwen3-VL-8B streaming text encoder (FD-Q21-W4)
│   │   ├── fdit_qwen21_vae.h    # WanVAE / Texture-Fix VAE (FD-Q21-W1)
│   │   ├── fdit_qwen21_dit.h    # 7B INT8-ConvRot DiT + Prefix KV Cache (FD-Q21-W2/W5c)
│   │   ├── fdit_qwen21_fun_ctrl.h # FunControlNet Union Inpaint + ControlNet (FD-Q21-W3/W3b)
│   │   ├── fdit_qwen21_pipeline.h # Zero-Python E2E orchestrator + zero-reload batch (FD-Q21-W5b/W5c/W7)
│   │   ├── fdit_optical_sculpt.h  # Zero-silhouette-mask optical 3D sculpt (FD-W24a)
│   │   └── (Wave-19..24 pro-suite headers) # auto_balance … white_balance + dodge_burn_v2
│   │   ├── fdit_pinned_ring.hpp # (internal) double-buffered PCIe block streamer
│   │   └── fdit_safetensors.hpp # (internal) mmap safetensors loader
│   ├── src/
│   │   ├── fdit_convrot_fwht256.cu  # Regular FWHT-256 & triple-fused AdaLN/SwiGLU INT8 quant
│   │   ├── fdit_flux3_ops.cu        # AdaLN, QKNorm+4D RoPE, FlashAttn-2 BF16, Euler, W4/W6
│   │   ├── fdit_int8_gemm.cu        # cuBLASLt IMMA INT8 / BF16 GEMM & fused epilogues
│   │   ├── fdit_nvfp4.cu            # Native sm_120 NVFP4 (W4A4 E2M1 + UE4M3 g16) & speculative S0
│   │   ├── fdit_sage_attn.cu        # Deterministic INT8 SageAttn-2 + Sol/Sparge + NVFP4 epilogue
│   │   ├── fdit_flux2_vae.cu        # Zero-cuDNN Winograd/IGEMM Hann-tiled VAE decoder + encoder
│   │   ├── fdit_qwen3_te.cu         # Native zero-Python Qwen3 TE (4B/8B/32B AWQ)
│   │   ├── fdit_seedvr2.cu          # SeedVR2 DiT (1-step SR)
│   │   ├── fdit_seedvr2_vae.cu      # SeedVR2 VAE
│   │   ├── fdit_minimax_h3.cu       # MiniMax H3 20B W4A8 DiT
│   │   ├── fdit_minimax_vae.cu      # MiniMax H3 24L ViT VAE
│   │   ├── fdit_darkroom_fx.cu      # Darkroom Post-FX + Optical V4.1/V4.2 + Despike
│   │   ├── fdit_optical_latents.cu  # FK Steering / FluxSpace / ConceptAttention latents
│   │   ├── fdit_edit_ops.cu         # E1-v2c edit ops (Inpaint/Outpaint/Eraser/LanPaint)
│   │   ├── fdit_alpha_decoder.cu    # AlphaAnything + MLFE matting decoder
│   │   ├── fdit_samplers.cu         # Unified samplers/schedulers/guidance kernels
│   │   ├── fdit_face_roi.cu         # BlazeFaceFullRange face+landmark detector (Wave FD-W8)
│   │   ├── fdit_zimage.cu           # Z-Image-Turbo/Base/Edit 6B S3-DiT engine (Wave FD-W7a2)
│   │   ├── fdit_qwen21_tokenizer.cpp # Pure-C++17 Qwen3-VL BPE tokenizer (FD-Q21-W5d)
│   │   ├── fdit_qwen3vl_te.cu        # Qwen3-VL-8B ViT+DeepStack+LLM streaming TE (FD-Q21-W4)
│   │   ├── fdit_qwen21_vae.cu        # WanVAE / Texture-Fix VAE (FD-Q21-W1)
│   │   ├── fdit_qwen21_dit.cu        # 7B INT8-ConvRot 32-layer DiT (FD-Q21-W2/W5c)
│   │   ├── fdit_qwen21_fun_ctrl.cu   # IMMA FunControlNet Union Inpaint + ControlNet (FD-Q21-W3/W3b)
│   │   ├── fdit_qwen21_pipeline.cu   # Zero-Python E2E orchestrator + zero-reload batch (FD-Q21-W5b/W5c/W7)
│   │   ├── fdit_optical_sculpt.cu    # Optical 3D sculpt (FD-W24a) & fdit_dodge_burn_v2.cu (FD-W21d-v2)
│   │   └── (Wave-19..23 pro-suite)   # fdit_auto_balance.cu … fdit_white_balance.cu
│   │   ├── fdit_lora_fold.cpp       # ConvRot LoRA folder runtime
│   │   └── fdit_flux3_engine.cpp    # Opaque FLUX.2/FLUX.3 runtime, mmap loader, pinned ring
│   └── tests/                       # test_fwht256, test_samplers, test_optical_v4, ferrite_dit_cli, ...
├── studio/                      # Rust workspace (studio/Cargo.toml)
│   ├── crates/
│   │   ├── ferrite-studio-core/ # 385/385 FFI bindings, RAII CUDA pipeline, ShotStore, tokenizer, safe Qwen-Image-2.1 Rust API (qwen21_sculpt.rs), V8 skin/ROI/lens-match RAII API (v8_skin_roi)
│   │   ├── ferrite-server/      # /v1/* HTTP/SSE/WS server, jobs, assets, Darkroom, MCP, --serve-ui
│   │   ├── ferrite-cli/         # Dual-mode `ferrite` CLI (local CUDA + remote --server; optical-sculpt / qwen21-run / qwen21-batch)
│   │   └── ferrite-mcp/         # Dual-mode ferrite-mcp (--stdio JSON-RPC 2.0)
│   ├── src/                     # React 19 + TypeScript Studio Web UI (Light/Dark, 390–2560px)
│   └── src-tauri/               # Tauri v2 desktop shell
├── comfy_node/                  # 17 ComfyUI nodes (nodes.py) + zero-dep HTTP/SSE client (client.py)
├── src/                         # Python bindings, offline quantizers (NVFP4/W4A8/TE), LoRA fold
├── scripts/                     # Windows PowerShell build, 3-stage zero-swap runner
├── benchmarks/                  # Step oracle dumper & multi-stage benchmark driver
├── tests/                       # VRAM leak & determinism stress suite + ComfyUI node tests
└── docs/                        # Architecture, kernels, build guide, benchmarks, showcase assets
```
