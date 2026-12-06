# Ferrite-DiT Stress Test & Multi-Resolution Benchmark Report

Reproducible end-to-end telemetry verified on real silicon with **zero Python, zero PyTorch, and zero cuDNN** in the DiT and VAE runtime (`libferrite_dit.so` / `ferrite_dit_cli`).

## Test Platforms

| Platform | Role | GPU | Arch | VRAM | Memory BW | Toolchain | Commit |
|---|---|---|---|---:|---:|---|---|
| **Consumer Workstation (Primary)** | Full T2I + I2I + 4K Hann + Streaming Matrix | NVIDIA GeForce RTX 5060 Ti | `sm_120` | 16 GB GDDR7 | 448 GB/s | CUDA `13.2`, GCC `13.3` | `c0edc7a` (`K-22`+) |
| **Datacenter Reference (Bonus)** | Certified `sm_80` BF16 VAE, SageAttn-2, FWHT-256, `memcheck` | NVIDIA A100-SXM4-40GB (`1410 MHz` locked) | `sm_80` | 40 GB HBM2 | 1,555 GB/s | CUDA `13.0.88`, GCC `13.3.0` | `4ebc911` (`K-21`) |

> **Static Build Gate (`c0edc7a`, triple-arch `sm_80;86;120`):** `0` compiler warnings · exact **`50 / 50`** dynamic `T` `FDIT_API` exports (`0` leaked internal symbols) · `18` device cubins · **`368 / 372` `STACK:0`** (`sm_80`: **`124/124`**, `sm_86`: **`124/124`**, `sm_120`: `120/124` — 4/4 Sol/SpargeAttn `STACK:0`) · **`372 / 372` `LOCAL:0` (100%)**.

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

*`FLUX.2 [klein] 9B KV` (`INT8 ConvRot`, `425` tensors, `I8=112, BF16=9`, `9,002.5 MiB` weights) loads and runs natively out of the box via `FDIT_ARCH_FLUX2` (`2.11 s` DiT, `3.77 s` cold-to-PNG, bit-exact deterministic). Multi-reference KV-cache editing is scheduled for Phase L-1.*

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

> **Note on VAE-Encode:** Ferrite-DiT's standalone C++ library provides the zero-cuDNN VAE **decoder** (`fdit_flux2_vae_decode_hann_rgb8`, loading only the `94.8 MiB` decoder weights). For I2I, initial image encoding runs in PyTorch `flux2-vae` (`~165 ms` warm at `1216×832`, `~479 ms` at `1536²`, `~1,089 ms` at `2048²`) or directly reuses any latent from `--save-latent`.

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

Single-arch `sm_80` Release build (`0` warnings, `50/50 FDIT_API`, **`112/112 STACK:0 & LOCAL:0`**). Runtime auto-selects `BF16 C32F` (`cc=8.0`). All runs deterministic (`r1_vs_r2_nz = 0`).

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

## 6. Bit-Exact Reproduction Commands

```bash
# FLUX.3 NVFP4 1024x1024 T2I (default K-22 fast path, +1.00 dB PSNR vs 2-pass)
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal_g16_a085.safetensors \
  --noise-bin ~/.cache/ferrite-dit/oracle_step/x.bin \
  --txt-bin ~/.cache/ferrite-dit/oracle_step/txt.bin \
  --lat-h 64 --lat-w 64 --steps 4 --prog-ramp \
  --vae ~/ComfyUI/models/vae/flux2-vae.safetensors \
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
  --vae ~/ComfyUI/models/vae/flux2-vae.safetensors \
  --out-png out_f3_golden_bf16.png
# Expected SHA-256: 7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16

# Image-to-Image (1216x832, denoise=0.55)
FDIT_NVFP4_1PASS=1 ./bin/ferrite_dit_cli \
  --safetensors ~/.cache/ferrite-dit/folded/flux3_nvfp4_bal_g16_a085.safetensors \
  --init-latent source_52x76_bf16.bin --denoise 0.55 --seed 42 \
  --txt-bin prompt_bf16.bin --lat-h 52 --lat-w 76 --steps 4 --prog-ramp \
  --vae ~/ComfyUI/models/vae/flux2-vae.safetensors --vae-sync-gn 1 \
  --out-png out_i2i.png

# 4096x4096 Ultra-Low-VRAM 7x7 Hann VAE Decode (641.6 MiB peak VRAM)
./bin/ferrite_dit_cli --vae-only \
  --vae ~/ComfyUI/models/vae/flux2-vae.safetensors \
  --latent-bin lat_256x256_bf16.bin --lat-h 256 --lat-w 256 \
  --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 --out-png out_4k.png
```
