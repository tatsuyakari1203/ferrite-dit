# `Ferrite-DiT` — Standalone C++/CUDA & ComfyUI Toolkit for `FLUX.2` / `FLUX.3` (`P2.8`)

**`Ferrite-DiT`** là bộ engine suy luận **thuần C++/CUDA (`2.5 MiB` `.so`/`.dll`, 0 Python · 0 PyTorch · 0 cuDNN · 0 CUTLASS · 0 external deps)** kèm custom node opt-in cho ComfyUI, tối ưu chuyên sâu cho GPU tiêu dùng **Ampere (`sm_86`: RTX 3060 8GB/12GB)** và **Blackwell (`sm_120`: RTX 5060 Ti 16GB)** trên cả **Windows 10/11** và **Linux**.

*Standalone zero-dependency C++/CUDA (`2.5 MiB` `.dll`/`.so`) inference engine + zero-cuDNN Hann tiled VAE + opt-in ComfyUI custom nodes for **FLUX.3 Image Klein** & **FLUX.2 Klein 9B** (auto-detected `INT8 ConvRot` / mixed `W6A8` / mixed `W4A8` / native `sm_120` `NVFP4 W4A4`), targeting **RTX 3060 8GB/12GB (`sm_86`)** and **RTX 5060 Ti 16GB (`sm_120`)** on **Windows & Linux**.*

---

## Điểm nổi bật / Key Highlights (Real-Silicon Verified on `RTX 5060 Ti 16GB`)

- **Auto-detect cả `FLUX.3` & `FLUX.2` (Klein 4B/9B/Dev) + Standalone Zero-cuDNN VAE** trong đúng 1 thư viện `libferrite_dit.so` / `ferrite_dit.dll` (`42` C ABI exports, `12` dual-arch cubins `6× sm_86 + 6× sm_120`, `0` compiler warnings).
- **Standalone Zero-Python / Zero-cuDNN C++ Hann Tiled BF16 VAE (`cuda/src/fdit_flux2_vae.cu`):** `28/28` kernels `STACK:0 LOCAL:0`, `NHWC` fused `GN+SiLU` slab + fused `2×` upsample `im2col` + tiled FP32 online-softmax `mid.attn_1` (`14 MiB` cố định). **`1024²` `62 ms` load (`6.4×`!) + `416.5 ms` decode (`1.37×` < PyTorch+cuDNN, `PSNR=50.80 dB / cos=0.999996`!)** · **`4096×4096` (`16.78 MP`!) chỉ `590 MiB` (`tile=48`, `-45.7%` VRAM vs PyTorch `1,086 MiB`!) hoặc `931.7 MiB` (`tile=64`, `10.76 s`)!**
- **Async Double-Buffered `fdit_pinned_ring` Block Streaming (`FDIT_STREAM_BLOCKS=1|2`, `FDIT_RESIDENT_BLOCKS=N`):** `0.000000` bit-exact trên `BF16-FA2`, chạy **cả 4 format (`INT8/W6/W4/NVFP4`)**! Trên PCIe Gen4 x4 (`7.2 GB/s`): **`FLUX.3 INT8` `1024²` tụt `5.29 → 2.19 GiB` (`512.7 ms`, `1.54×` < sync) / `1.05 GiB` (`s=2`, lọt GPU `2 GB`!)** · **`FLUX.3 NVFP4` `1.74 GiB` (`318.0 ms`, nhanh hơn `INT8` full-resident!)** · **`FLUX.2 9B NVFP4` `3.67 GiB` (`525.2 ms`, lọt GPU `4 GB`!)** · **`FLUX.2 9B INT8` `9.61 → 4.91 GiB` (`s=1`, lọt `RTX 3060 8GB` 0 mất chất!) / `2.06 GiB` (`s=2`, `-78%` VRAM!)**.
- **Native Blackwell `sm_120` `NVFP4 (W4A4 E2M1 + UE4M3 g16)` + Intra-`g16` RMS SmoothQuant + Opt-In `1-Pass` (`FDIT_NVFP4_1PASS=1`) & `CudaGraph` (`FDIT_CUDA_GRAPH=1`):** `cuBLASLt` mini-autotune **`373 TOPS = 98.4%` peak**, guard `cc >= 120` an toàn trên `sm_86`, đã vá `#395 P1` chạy tới **`4096×4096` (`16.78 MP`: `16.40 s/st`, `9.12 GiB` VRAM!)**.
  - **`FLUX.3 1024²`:** **`261.7 ms/st`** (`252.6 ms` `1-pass`), **`986.8 ms` → `937.8 ms` TỔNG 4 BƯỚC (`221.6 ms/st`!)** với `prog_ramp + 1-pass`! (`FA2` 4-step `1-pass cos=0.99442`.)
  - **`FLUX.2 Klein 9B 1024²`:** **`396.9 ms/st` → `383.9 ms/st`** (`1-pass + graph`, **`1.87×` < ComfyUI `INT8` `716.3 ms`, `2.16×` < ComfyUI `W4A8` `828 ms`, `6.38 GiB` VRAM!**)
- **Native `Qwen-3 8B NVFP4` Text Encoder (`src/quantize_qwen3_te_nvfp4.py`):** **`8.07 → 4.22 GiB` (`5,530 MiB smi`, `-3.59 GiB`!)**, **`pos_cos=0.99865 / neg_cos=0.99906`** (`3.1×` ít sai số hơn `w4a8_int8` `0.99575`!), load **`3.06 s`** (`1.48×`!), encode **`1,315–1,336 ms`** (`1.46×` < `w4a8`!).
- **Native `SageAttention INT8` FA2 + Step-Progressive `Sol-Attn` + `SpargeAttn` `k_sim` Guard:** **`cos = 0.999975–0.999987`** vs SDPA; `SpargeAttn` `k_sim < 0.55` bảo vệ nét mảnh/chữ hồi phục **`+5.65 dB` PSNR** ngay cả khi chạy static (`24.60 -> 30.25 dB`), và **`progressive_sparge` đạt `34.00 dB (+9.40 dB!) / SSIM 0.9662`**.
- **Fused-Epilogue `IMMA INT8 GEMM` & Fused In-Register `W4A8`/`W6A8` GEMMs:** `BM=BN=128, BK=64`, 3-stage `cp.async.cg.L2::128B`, 2-deep `b0..b3` `ldmatrix.x4` prefetch, XOR-swizzled SMEM `uint4` epilogue (`164–176 TOPS` = `87–93%` dense INT8 peak, hot path `STACK:0 LOCAL:0`, xóa buffer `INT32` `-288..558 MiB`). `fdit_w{4,6}a8_gemm_bf16` bit-exact (`max_d=0.0`) nhanh **`1.96–2.06×`** cho `txt` stream (`M<=128/256`) và bật zero-buffer **`FDIT_LOW_VRAM=1`** (`-54 MiB` `FLUX.3` / `-96 MiB` `FLUX.2 9B`!) khi thiếu VRAM.
- **Triple-Fused Regular-Hadamard `FWHT-256` (`H_4^{⊗4}/16`):** `AdaLN+FWHT+INT8` (`395.1 GB/s`), `SwiGLU+FWHT+INT8` (`408.1 GB/s` = `91.1%` peak GDDR7), và `Concat+SwiGLU+FWHT+INT8` cho `FLUX.2 SingleStreamBlock` (**bit-exact `max_qdiff = 0`**, **0 buffer concat BF16**).
- **Lọt `RTX 3060 8GB` (tới `3K`) & `12GB` (tới `4K×4K` `16.78 MP`!) ZERO SWAP:** `FLUX.3 1024² W4A8` **`3.79 GiB`** (`3.74 GiB` với `FDIT_LOW_VRAM=1`), **`3072² (9.44 MP)` `6.83 GiB`**, **`4096² (16.78 MP!)` `9.49 GiB` (`W4A8`) / `10.58 GiB` (`W6A8`) + Hann Tiled VAE chỉ `778 MiB` alloc (`1.06 GiB` reserved, `9.22 s`)!** `FLUX.2 Klein 9B` 3-stage chạy 0 OOM dưới `7.13 GiB`.
- **`FLUX.2 Klein 9B` thuần C++ nhanh hơn ComfyUI `1.33×–1.47×`:** **`538.3 ms/st`** (`INT8`, **`cos = 0.998912`** vs ComfyUI `716.3 ms/st`), **`571.3 ms/st`** (`W6A8`, **`cos = 0.997475`**), **`564.9 ms/st`** @ `txt=128` (`W4A8`, `cos = 0.9892`, **`6.47 GiB`**, `6.38 GiB` với `FDIT_LOW_VRAM=1`). `FLUX.3 1024²` đạt **`337.5 ms/st`** (`INT8`) / **`350.6 ms/st`** (`W4A8`).
- **Hadamard LoRA Fold (`ROI #1`) & GroupNorm-Synced 2D-Hann Tiled VAE (`ROI #2`):** gộp LoRA `distil-4step` (kể cả multi-LoRA stack) bằng deterministic stochastic rounding trong không gian `FWHT-256` (`0` dequant runtime, `+1.15 dB` PSNR vs ComfyUI); decode VAE tới `4096²` chỉ tốn **`778–1,086 MiB`**.
- **Edge-Case, Fuzz & `50×` Zero-Leak Verified:** `tests/stress_test_ferrite_dit.py` (`22/22` corrupted `.safetensors` incl. `5` `.qdata_nvfp4` stubs rejected, C-ABI/FP8/NVFP4/Sparge NaN guards, `FDIT_LOW_VRAM` exact `-54 MiB`, `8` aspects, `6` `txt_len`s `1..1024`, `BF16-FA2` `0.0` determinism trên cả `INT8` & `NVFP4`, `3×` non-blocking streams, `5×` `I8/W6/W4` + `4×` `NVFP4` hot-swap, `50× W4A8` + `50× NVFP4+Sparge` + `10×` create/destroy **`0.00 MiB` drift / `0 B` leak**).

---

## 3 Preset Khuyến Nghị / Recommended Presets by GPU VRAM

| Preset | Format | Target GPU VRAM | `FLUX.3` `1024²` *(C++ `ms/st` · VRAM · `cos`)* | `FLUX.3` `2048²` / `3072²` *(VRAM)* | `FLUX.2 Klein 9B` `1024²` *(C++ `ms/st` · VRAM · `cos`)* |
|---|---|---|---|---|---|
| **1. Max Quality (`INT8`)** | Native `INT8 ConvRot` | **12–16 GB** *(FLUX.3: 8GB OK)* | **`337.5 ms`** · `5.43 GiB` · `0.987` | `6.60 GiB` *(2K)* / — | **`538.3 ms`** · `9.53 GiB` · **`0.9989`** |
| **2. Balanced (`W6A8`)** | `12 I8` boundary + `W6A8` interior | **8–12 GB** *(RTX 3060 12GB)* | **`352.3 ms`** · `4.88 GiB` · **`0.977`** | `6.14 GiB` *(2K)* / `7.93 GiB` *(3K)* / `10.58 GiB` *(4K!)* | **`571.3 ms`** · `8.30 GiB` · **`0.9975`** |
| **3. Ultra-Low-VRAM (`W4A8`)** | `12 I8` boundary + `W4A8` Lloyd-Max | **4–6 GB** *(FLUX.3)* / **8 GB** *(FLUX.2 9B)* (`sm_86+`) | **`350.6 ms`** · **`3.79 GiB`** *(`3.74` `LOW_VRAM`)* · `0.934` | **`5.05 GiB`** *(2K)* / **`6.83 GiB`** *(3K)* / **`9.49 GiB`** *(4K!)* | **`564.9–618 ms`** · **`6.47 GiB`** *(`6.38` `LOW_VRAM`)* · **`0.9892`** |
| **4. Blackwell Turbo (`NVFP4`)** | `12 I8` bnd + native `E2M1+UE4M3 g16` | **8–16 GB `sm_120+`** *(RTX 5060 Ti)* | **`261.7 ms`** *(`241.5` pramp = **`<1s`/4st!**)* · **`3.74 GiB`** | **`5.01 GiB`** *(`1.59–1.92 s/st` 2K!)* | **`396.9 ms`** *(`1.80×` vs Comfy!)* · **`6.38 GiB`** · `0.976` |

> **Ghi chú `RTX 3060 8GB` với `FLUX.2 Klein 9B`:** Dùng kèm Text Encoder đã nén **`qwen_3_8b_w4a8_int8.safetensors` (`4.225 GiB`, `5,620 MiB smi`, `pos cos = 0.9960`, `neg cos = 0.9973`)** chạy 3-stage zero-swap: Stage-1 TE (`5.49 GiB`) → thoát/xả → Stage-2 DiT `W4A8` (`6.47–6.83 GiB`) → thoát/xả → Stage-3 Hann Tiled VAE (`0.78 GiB`).
>
> **Attention flag `--attn`:** Mặc định **`sage`** (dense exact INT8, `cos >= 0.99997`). Khi chạy `2048²`/`3072²` cần tăng tốc thêm, dùng **`--attn sol --sol-tau -0.50`** *(cân bằng đẹp, `cos=0.968`)* hoặc **`--sol-tau 0.00`** *(nhanh hơn `15–20%`, luôn giữ nguyên dense cho các block biên `--sol-keep-boundary 1`)*.

---

## Cài Đặt & Build / Installation & Build

### 1. Windows 10 / 11 (MSVC 2022 + CUDA 12.x / 13.x Toolkit + CMake >= 3.22)
Mở **Developer PowerShell for VS 2022** (hoặc PowerShell đã có `cmake` & `nvcc` trong `PATH`):
```powershell
cd ferrite-dit
# Build dual-arch sm_86 (RTX 3060) + sm_120 (RTX 5060 Ti). Đổi -Archs "86" nếu chỉ dùng RTX 3060.
.\scripts\build_windows.ps1 -Archs "86;120" -BuildDir "build-win" -Config "Release"

# Kiểm tra bit-exact FWHT-256 & băng thông VRAM:
.\build-win\bin\Release\test_fwht256.exe

# Chạy standalone CLI (0 Python / 0 PyTorch! Tự nhận FLUX.2 & FLUX.3, INT8/W6A8/W4A8):
.\build-win\bin\Release\ferrite_dit_cli.exe `
    --safetensors C:\models\flux3_distil4_w4a8.safetensors `
    --attn sage --lat-h 64 --lat-w 64 --txt-len 80 --steps 4
```
*Lưu ý Windows:* `ferrite_dit.dll` được đặt **cùng thư mục** với `ferrite_dit_cli.exe` và `test_fwht256.exe` (không cần chỉnh `PATH`). Đặt biến môi trường `FERRITE_DIT_LIB` nếu bạn copy `ferrite_dit.dll` sang thư mục riêng.

### 2. Linux (GCC/Clang + CUDA 12.x / 13.x + CMake >= 3.22)
```bash
cmake -S cuda -B ~/.cache/ferrite-dit/cuda-build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="86;120"
cmake --build ~/.cache/ferrite-dit/cuda-build --parallel 8

# Unit test FWHT-256 (0 warn, max_qdiff=0):
~/.cache/ferrite-dit/cuda-build/bin/test_fwht256

# Standalone CLI — FLUX.3 (1024^2 / 2048^2 / 3072^2) hoặc FLUX.2 Klein 9B (auto-detect!):
~/.cache/ferrite-dit/cuda-build/bin/ferrite_dit_cli \
    --safetensors /path/to/flux2_or_flux3.safetensors \
    --attn sage --lat-h 64 --lat-w 64 --txt-len 128 --steps 4

# High-res 2048^2 với hybrid-boundary Sol-Attn:
~/.cache/ferrite-dit/cuda-build/bin/ferrite_dit_cli \
    --safetensors /path/to/flux3_w4a8.safetensors \
    --attn sol --sol-tau 0.00 --sol-keep-boundary 1 \
    --lat-h 128 --lat-w 128 --txt-len 80 --steps 4
```

### 3. Cài ComfyUI Custom Node (Opt-In, KHÔNG sửa core ComfyUI!)
```bash
# Linux (symlink khuyến nghị — Windows dùng mklink /J hoặc copy thư mục ferrite-dit/comfy_node):
ln -s /path/to/ferrite-dit/comfy_node /path/to/ComfyUI/custom_nodes/ferrite_dit
```
3 node xuất hiện dưới category **`Ferrite-DiT`**:
1. **`Ferrite-DiT: Standalone C++/CUDA FLUX.2/3 Sampler`** (`FerriteDiTFlux3SampleStandalone`) — gọi thẳng `libferrite_dit.so` / `ferrite_dit.dll` qua `ctypes` RAII (**đã verify `6×` liên tiếp `FLUX.3` + `3×` liên tiếp `FLUX.2`: `0 B` PyTorch leak, `0.0 MiB` CUDA driver drift!**).
2. **`Ferrite-DiT: Hadamard ConvRot LoRA Fold`** (`FerriteDiTLoraFoldConvRot`) — gộp LoRA trong không gian Regular Hadamard `FWHT-256` (`hadamard_sr_single_rot`) hoặc exact rank-`r` bypass (`bypass_exact_bf16`).
3. **`Ferrite-DiT: GroupNorm-Synced Hann Tiled VAE Decode`** (`FerriteDiTVAEDecodeHannTiled`) — decode BF16 `FLUX.2/3` VAE đồng bộ GroupNorm toàn cục bằng `FP32`, `< 915 MiB` VRAM tới `3072²`.

---

## Chuẩn Bị Checkpoint Offline / Offline Checkpoint Preparation (Read-Only on Originals!)

> Mọi file `.safetensors` gốc chỉ được **đọc (read-only)**; file nén/fold được ghi ra thư mục output riêng (khuyến nghị `~/.cache/ferrite-dit/folded/`).

```bash
# 1. Fold LoRA vào FLUX.3 INT8 ConvRot (unbiased stochastic rounding trong không gian FWHT-256):
python src/fold_lora_convrot.py --help

# 2. Nén FLUX.3 hoặc FLUX.2 Klein 9B INT8 -> mixed W6A8 / W4A8 (giữ 12 boundary layers ở INT8):
python src/quantize_mixed_w4a8.py --help

# 3. Nén Qwen-3 8B FP8-mixed TE (8.07 GiB -> 4.23 GiB W4A8, 9,118 -> 5,620 MiB smi cho 8GB GPU!):
python src/quantize_qwen3_te_w4a8.py --help

# 4. Chạy pipeline 3-stage zero-swap E2E (TE -> DiT -> Hann Tiled VAE):
python scripts/run_3stage_zeroswap.py --help
```

---

## Cấu Trúc Thư Mục / Repository Layout

```text
ferrite-dit/
├── cuda/
│   ├── CMakeLists.txt                # Dual-arch sm_86;120 Win/Linux shared lib + CLIs
│   ├── include/
│   │   ├── ferrite_dit_api.h         # 42 FDIT_API C ABI symbols (portable Win32/POSIX)
│   │   ├── fdit_pinned_ring.hpp      # Double-buffered PCIe block streaming helper
│   │   └── fdit_safetensors.hpp      # Shared hardened Win32/POSIX safetensors loader
│   ├── src/
│   │   ├── fdit_convrot_fwht256.cu   # Radix-4 regular FWHT-256 + AdaLN/SwiGLU/Concat fused
│   │   ├── fdit_int8_gemm.cu         # 3-stage cp.async IMMA INT8 + fused in-register W4/W6 GEMMs
│   │   ├── fdit_nvfp4.cu             # Native sm_120 cuBLASLt NVFP4 + 373-TOPS + 1-pass quant
│   │   ├── fdit_sage_attn.cu         # Native SageAttention INT8 FA2 + Sol/SpargeAttn + W4/W6 unpack
│   │   ├── fdit_flux2_vae.cu         # Standalone zero-cuDNN Hann Tiled BF16 VAE decoder
│   │   ├── fdit_flux3_ops.cu         # RoPE LUT, BF16 FA2, cuBLASLt fallback, vec8 residual
│   │   └── fdit_flux3_engine.cpp     # FLUX.3 & FLUX.2 engine + CudaGraph + block streaming
│   └── tests/
│       ├── test_fwht256.cu           # Bit-exact FWHT-256 + GDDR7 bandwidth microbench
│       └── test_flux3_engine.cpp     # ferrite_dit_cli (benchmark + PyTorch oracle verify)
├── src/
│   ├── fdit_cuda_ext.py              # Zero-dep ctypes + FditFlux3Runner + FditFlux2VaeRunner
│   ├── fold_lora_convrot.py          # Single-rotation Regular Hadamard LoRA folding
│   ├── lora_bypass_int8.py           # Exact BF16 rank-r LoRA bypass reference
│   ├── quantize_mixed_w4a8.py        # Mixed-precision W6A8 / W4A8 DiT converter (sm_86 + sm_120)
│   ├── quantize_mixed_nvfp4.py       # Offline SmoothQuant (g16_rms) NVFP4 converter (sm_120)
│   ├── quantize_qwen3_te_w4a8.py     # Qwen-3 8B TE W4A8 converter (8.07 -> 4.23 GiB, sm_86+)
│   ├── quantize_qwen3_te_nvfp4.py    # Qwen-3 8B TE NVFP4 converter (8.07 -> 4.22 GiB, sm_120!)
│   ├── tiled_vae_flux2.py            # Python Global-GroupNorm 2D-Hann tiled BF16 VAE reference
│   └── metrics.py                    # PSNR / SSIM / cosine helpers
├── comfy_node/                       # Opt-in ComfyUI custom nodes (0 leak verified)
├── scripts/
│   ├── build_windows.ps1             # Native Windows MSVC + CUDA build script
│   ├── gpu_run.sh                    # Local RTX 5060 Ti flock + want_ferrite wrapper
│   └── run_3stage_zeroswap.py        # Strict 3-stage zero-swap subprocess runner
├── benchmarks/                       # Reproducible FLUX.3 benchmark & step oracle dumper
├── tests/stress_test_ferrite_dit.py  # 9-section fuzz/C-ABI/VAE/CudaGraph/stream/50x 0-leak suite
└── docs/
    ├── BENCHMARK_RESULTS_2026-12-06.md  # Full Phase A–G measured tables (RTX 5060 Ti)
    └── BEYOND_ROOFLINE_RD_2026-12-06.md # Beyond-roofline R&D blueprint (sm_86 + sm_120)
```

---

## Chi Tiết Số Đo / Full Benchmarks & Safety
- Toàn bộ bảng số đo thật Phase A → Phase G (parity, PSNR/SSIM, VRAM `alloc`/`smi`/`cudaMemGetInfo`, cold-eyes audit `#263`/`#282`/`#322`/`#335`/`#370`/`#395`, standalone zero-cuDNN C++ VAE, `fdit_pinned_ring` block streaming, `CudaGraph`, `1-pass NVFP4`, `Qwen3-8B NVFP4` TE, `4096²` `16.78 MP`, zero-leak runs): xem **[docs/BENCHMARK_RESULTS_2026-12-06.md](docs/BENCHMARK_RESULTS_2026-12-06.md)**.
- **Runtime env flags (opt-in):** `FDIT_LOW_VRAM=1` (bỏ `d_w_unpack` `-54/-96 MiB`), `FDIT_STREAM_BLOCKS=1|2` / `FDIT_RESIDENT_BLOCKS=<N>` (stream block async PCIe), `FDIT_CUDA_GRAPH=1` (1-step capture/replay), `FDIT_NVFP4_1PASS=1` (1-pass cached `act_tscale ×1.25`, `-4..6.6%` ms/st).
- Chạy full stress suite: `PYTHONPATH=. python tests/stress_test_ferrite_dit.py` (bọc qua `gpu_run_5060ti.sh --priority bg --timeout 90 -- ...`). Đặt `FDIT_LOW_VRAM=1` để bỏ buffer `d_w_unpack` (`-54 MiB` `FLUX.3` / `-96 MiB` `FLUX.2 9B`) bằng kernel fused in-register `fdit_w{4,6}a8_gemm_bf16`.
- Khi chia sẻ local `RTX 5060 Ti` với `Ferrite-MoE`, luôn bọc lệnh GPU qua `gpu_run_5060ti.sh --priority bg --timeout 90 -- <cmd>` (tự nhường `/tmp/local_5060ti.want_ferrite`, thoát process trả VRAM `< 200 MiB`).
