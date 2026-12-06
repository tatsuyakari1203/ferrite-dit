# `Ferrite-DiT` — Standalone C++/CUDA & ComfyUI Toolkit for `FLUX.2` / `FLUX.3` (`P2.8`)

**`Ferrite-DiT`** là bộ engine suy luận **thuần C++/CUDA (`1.2 MiB` `.so`/`.dll`, 0 Python · 0 PyTorch · 0 CUTLASS · 0 external deps)** kèm custom node opt-in cho ComfyUI, tối ưu chuyên sâu cho GPU tiêu dùng **Ampere (`sm_86`: RTX 3060 8GB/12GB)** và **Blackwell (`sm_120`: RTX 5060 Ti 16GB)** trên cả **Windows 10/11** và **Linux**.

*Standalone zero-dependency C++/CUDA (`1.2 MiB` `.dll`/`.so`) inference engine + opt-in ComfyUI custom nodes for **FLUX.3 Image Klein** & **FLUX.2 Klein 9B** (auto-detected `INT8 ConvRot` / mixed `W6A8` / mixed `W4A8`), targeting **RTX 3060 8GB/12GB (`sm_86`)** and **RTX 5060 Ti 16GB (`sm_120`)** on **Windows & Linux**.*

---

## Điểm nổi bật / Key Highlights (Real-Silicon Verified on `RTX 5060 Ti 16GB`)

- **Auto-detect cả `FLUX.3` & `FLUX.2` (Klein 4B/9B/Dev)** trong đúng 1 thư viện `libferrite_dit.so` / `ferrite_dit.dll` (`24` C ABI exports, `8` dual-arch cubins `4× sm_86 + 4× sm_120`, `0` compiler warnings).
- **Native `SageAttention INT8` FlashAttention-2** (`mma.sync.m16n8k32.s8` $QK^T$ + `K`-mean smoothing + 2-stage `cp.async.cg` + `ldmatrix.x4{.trans}` + `ex2.approx.ftz` + direct FP16 `o_reg` với invariant `m`-shift guard + tùy chọn `Sol-Attn` hybrid-boundary block skip): **`cos = 0.999975–0.999987`** vs PyTorch SDPA; ở `2048²` (`N=16,640`) `sol 0.50` đạt **`20.26 ms` (`1.25×` nhanh hơn `comfy_kitchen.int8_attention` `25.37 ms`!)**.
- **Fused-Epilogue `IMMA INT8 GEMM`** (`BM=BN=128, BK=64`, 3-stage `cp.async.cg`, `48 KiB` XOR-swizzled SMEM, L2 `group_m=8`, `STACK:0 LOCAL:0`): fuse `(sx * sw) [+ residual] -> BF16` ngay trong thanh ghi, xóa bỏ hoàn toàn buffer `INT32` `[M, N]` (**`-288..558 MiB` VRAM**).
- **Triple-Fused Regular-Hadamard `FWHT-256` (`H_4^{⊗4}/16`):** `AdaLN+FWHT+INT8` (`395.7 GB/s`), `SwiGLU+FWHT+INT8` (`408.5 GB/s` = `91.2%` peak GDDR7), và `Concat+SwiGLU+FWHT+INT8` cho `FLUX.2 SingleStreamBlock` (**bit-exact `max_qdiff = 0`**, **0 buffer concat BF16**).
- **Bit-exact on-GPU `W6A8` & `W4A8` unpack (`max_qdiff = 0` vs `comfy_kitchen` eager):** `FLUX.3 1024² W4A8` chỉ tốn **`3.79 GiB` VRAM tổng**, **`FLUX.3 3072² (9.44 MP!) W4A8` chỉ tốn `6.83 GiB` tổng (lọt `RTX 3060 8GB`!)**, và **`FLUX.2 Klein 9B` trọn gói 3-stage (TE `W4A8` + DiT `W4A8` + Hann Tiled VAE) chạy 0 OOM / 0 swap dưới giới hạn `7.13 GiB` (`RTX 3060 8GB`)!**
- **`FLUX.2 Klein 9B` thuần C++ nhanh hơn ComfyUI `1.29×–1.41×`:** `557.3 ms/st` (`INT8`, **`cos = 0.998937`** vs ComfyUI `716.3 ms/st`), `589.6 ms/st` (`W6A8`, **`cos = 0.997894`**), `585.7 ms/st` @ `txt=128` / `632.1 ms/st` @ `txt=512` (`W4A8`, `cos = 0.9883`, **`6.47–6.53 GiB`** vs ComfyUI `827.5 ms / 7.12 GiB`).
- **Hadamard LoRA Fold (`ROI #1`) & GroupNorm-Synced 2D-Hann Tiled VAE (`ROI #2`):** gộp LoRA `distil-4step` (kể cả multi-LoRA stack) bằng deterministic stochastic rounding trong không gian `FWHT-256` (`0` dequant runtime, `+1.15 dB` PSNR vs ComfyUI); decode VAE tới `3072²` chỉ tốn **`802–912 MiB` `smi`**.

---

## 3 Preset Khuyến Nghị / Recommended Presets by GPU VRAM

| Preset | Format | Target GPU VRAM | `FLUX.3` `1024²` *(C++ `ms/st` · VRAM · `cos`)* | `FLUX.3` `2048²` / `3072²` *(VRAM)* | `FLUX.2 Klein 9B` `1024²` *(C++ `ms/st` · VRAM · `cos`)* |
|---|---|---|---|---|---|
| **1. Max Quality (`INT8`)** | Native `INT8 ConvRot` | **12–16 GB** *(FLUX.3: 8GB OK)* | **`348–350 ms`** · `5.43 GiB` · `0.987` | `6.60 GiB` *(2K)* / — | **`557 ms`** · `9.53 GiB` · **`0.9989`** |
| **2. Balanced (`W6A8`)** | `12 I8` boundary + `W6A8` interior | **8–12 GB** *(RTX 3060 12GB)* | **`365 ms`** · `5.01 GiB` · **`0.978`** | `6.14 GiB` *(2K)* / `7.93 GiB` *(3K)* | **`590 ms`** · `8.30 GiB` · **`0.9979`** |
| **3. Ultra-Low-VRAM (`W4A8`)** | `12 I8` boundary + `W4A8` Lloyd-Max | **4–6 GB** *(FLUX.3)* / **8 GB** *(FLUX.2 9B)* | **`364 ms`** · **`3.79 GiB`** · `0.934` | **`5.05 GiB`** *(2K)* / **`6.83 GiB`** *(3K!)* | **`586–632 ms`** · **`6.47–6.53 GiB`** · **`0.9883`** |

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
│   │   ├── ferrite_dit_api.h         # 24 FDIT_API C ABI symbols (portable Win32/POSIX)
│   │   └── fdit_pinned_ring.hpp      # Double-buffered PCIe block streaming helper
│   ├── src/
│   │   ├── fdit_convrot_fwht256.cu   # Radix-4 regular FWHT-256 + AdaLN/SwiGLU/Concat fused
│   │   ├── fdit_int8_gemm.cu         # 3-stage cp.async fused-epilogue IMMA INT8 GEMM
│   │   ├── fdit_sage_attn.cu         # Native SageAttention INT8 FA2 + Sol-Attn + W4/W6 unpack
│   │   ├── fdit_flux3_ops.cu         # RoPE LUT, BF16 FA2, cuBLASLt fallback, vec8 residual
│   │   └── fdit_flux3_engine.cpp     # Auto-detect FLUX.3 & FLUX.2 zero-Python engine
│   └── tests/
│       ├── test_fwht256.cu           # Bit-exact FWHT-256 + GDDR7 bandwidth microbench
│       └── test_flux3_engine.cpp     # ferrite_dit_cli (benchmark + PyTorch oracle verify)
├── src/
│   ├── fdit_cuda_ext.py              # Zero-dep Python ctypes + RAII FditFlux3Runner
│   ├── fold_lora_convrot.py          # Single-rotation Regular Hadamard LoRA folding
│   ├── lora_bypass_int8.py           # Exact BF16 rank-r LoRA bypass reference
│   ├── quantize_mixed_w4a8.py        # Mixed-precision W6A8 / W4A8 DiT converter
│   ├── quantize_qwen3_te_w4a8.py     # Qwen-3 8B TE W4A8 converter (8.07 -> 4.23 GiB)
│   ├── tiled_vae_flux2.py            # Global-GroupNorm 2D-Hann tiled BF16 VAE decoder
│   └── metrics.py                    # PSNR / SSIM / cosine helpers
├── comfy_node/                       # Opt-in ComfyUI custom nodes (0 leak verified)
├── scripts/
│   ├── build_windows.ps1             # Native Windows MSVC + CUDA build script
│   ├── gpu_run.sh                    # Local RTX 5060 Ti flock + want_ferrite wrapper
│   └── run_3stage_zeroswap.py        # Strict 3-stage zero-swap subprocess runner
├── benchmarks/                       # Reproducible FLUX.3 benchmark & step oracle dumper
└── docs/BENCHMARK_RESULTS_2026-12-06.md  # Full Phase A–D measured tables (RTX 5060 Ti)
```

---

## Chi Tiết Số Đo / Full Benchmarks & Safety
- Toàn bộ bảng số đo thật Phase A → Phase D (parity, PSNR/SSIM, VRAM `alloc`/`smi`/`cudaMemGetInfo`, cold-eyes audit `#263`/`#282`/`#322`, negative regressions, zero-leak runs): xem **[docs/BENCHMARK_RESULTS_2026-12-06.md](docs/BENCHMARK_RESULTS_2026-12-06.md)**.
- Khi chia sẻ local `RTX 5060 Ti` với `Ferrite-MoE`, luôn bọc lệnh GPU qua `gpu_run_5060ti.sh --priority bg --timeout 90 -- <cmd>` (tự nhường `/tmp/local_5060ti.want_ferrite`, thoát process trả VRAM `< 200 MiB`).
