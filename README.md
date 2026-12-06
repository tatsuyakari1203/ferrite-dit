# Ferrite-DiT

**Standalone, zero-dependency C++/CUDA inference engine for open-weight FLUX diffusion transformers (`FLUX.2` & `FLUX.3`, with `FLUX.1` on the roadmap).**

![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%7C%20sm__86%20%7C%20sm__120-76B900?logo=nvidia&logoColor=white)
![Standard](https://img.shields.io/badge/C%2B%2B17%20%2F%20CUDA%2017-0%20warnings-00599C)
![Runtime](https://img.shields.io/badge/Runtime-Zero%20Python%20%7C%20PyTorch%20%7C%20cuDNN-1F6FEB)
![ABI](https://img.shields.io/badge/C%20ABI-50%20exports%20%7C%20Linux%20%26%20Windows-2EA44F)
![Determinism](https://img.shields.io/badge/Output-100%25%20Bitwise%20Deterministic-6F42C1)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Ferrite-DiT compiles to a single portable shared library (`libferrite_dit.so` / `ferrite_dit.dll`) and standalone CLI (`ferrite_dit_cli`) linking **only** `libcudart` and `libcublasLt`. It brings consumer 4–16 GB GPUs sub-second `1024×1024` diffusion inference, native Blackwell `NVFP4` (`W4A4 E2M1 + UE4M3 g16`) with intra-group SmoothQuant, deterministic `SageAttn-2` (`Sol-Attn` / `SpargeAttn`), async PCIe block streaming (`fdit_pinned_ring`), and a zero-cuDNN Hann-tiled `4K` VAE decoder in **`642 MiB` VRAM**.

---

## Key Highlights

- **Sub-1.0s Resident `1024×1024` Generation (`RTX 5060 Ti 16GB`):** `FLUX.3 NVFP4` 4-step DiT + zero-cuDNN VAE in **`993.0 ms` (`0.993 s`)** (`862.5 ms` DiT + `130.5 ms` cold-process VAE; `127.27 ms` resident VAE) and **`1.589–1.602 s`** cold-start-to-PNG using **`3.70 GiB`** VRAM.
- **`4.48×` Faster Zero-cuDNN VAE (`127.27 ms` `1K`):** Custom Winograd $F(2,3)$ & Implicit GEMM with zero-atomic producer-fused GroupNorm-32 epilogues (`3.50 GB` DRAM reads eliminated), `uint4` sparse upsample transforms, and consumer `FP16 C16F` accumulation (**`+1.14 dB` higher PSNR than BF16**). Reaches **`71.88 ms`** on `A100-SXM4-40GB` (`BF16 C32F`, `1.85×` over initial custom baseline).
- **Seamless `4K` (`4096×4096`, `16.78 MP`) in `641.6 MiB` VRAM:** Border-aware 2D raised-cosine Hann tiling with strided FP32 global GroupNorm sync decodes `4K` in **`3.03–3.32 s`** with zero grid seams and writes a valid RFC-2083 PNG in **`16.6–30.6 ms`** (zero `libpng`/`zlib` dependency).
- **Runs on 4–8 GB Consumer GPUs:** Strict 2-stage zero-swap execution plus double-buffered `fdit_pinned_ring` PCIe block streaming runs `FLUX.3 NVFP4` in **`1,289.6 MiB` (`1.26 GiB`)** VRAM and `FLUX.2 [klein] 9B NVFP4` in **`4,195.6 MiB` (`4.10 GiB`)**.
- **Native Multi-Precision Quantization:** Auto-dispatches per-layer `NVFP4` (`sm_120+`), fused in-register `W4A8` / `W6A8`, `INT8 ConvRot` (Regular Hadamard `FWHT-256`), and `BF16` from unmodified `.safetensors` layouts.
- **Step-0 Speculative 1-Pass `NVFP4` SwiGLU:** Cuts Step-0 latency by `6.5 ms` (`FLUX.3`) / `14.9 ms` (`FLUX.2 9B`) while **improving PNG PSNR vs BF16 FlashAttention-2 by `+1.00 dB`** (`27.41 → 28.41 dB`), with exact bit-level opt-out (`FDIT_NO_SPEC_SWIGLU=1`).
- **Deterministic & Memory-Safe:** `39 / 39` multi-resolution T2I, I2I, and `4K` Hann stress cases pass `100%` bitwise reproducible (`SHA-256(run1) == SHA-256(run2)`), `0` NaN/Inf, `0 B` VRAM leak across repeated cycles, `372/372 LOCAL:0`, and `100% STACK:0` on `sm_80` (`124/124`) & `sm_86` (`124/124`).
- **Zero-Touch ComfyUI Integration:** Drop-in optional custom nodes (`comfy_node/`) alongside standalone C++ CLI and clean `50`-symbol C ABI (`ferrite_dit_api.h`).

---

## Live Showcase Gallery

**Every image below was generated 100% live on an `NVIDIA GeForce RTX 5060 Ti 16GB` (`sm_120`)** by `ferrite_dit_cli` (4-bit `NVFP4` weights, 4 Euler steps, `CFG = 1.0`, zero Python/PyTorch/cuDNN during DiT + VAE decode, real Qwen3 text embeddings). Displayed JPEGs are lightweight (`212–583 KB`) quality-92 exports of the raw lossless RFC-2083 PNG outputs.

### Text-to-Image (T2I) — Diverse Genres & Aspect Ratios

| | |
|---|---|
| ![Shinjuku Neon Rain Alley](docs/assets/showcase/01_neon_rain_tokyo.jpg)<br>**1. Neon Rain Alley (Tokyo)** — `FLUX.2 [klein] 9B NVFP4` · `1344×768` · `4` steps · `--attn sage` · seed `1024`<br>DiT `1,524.6 ms` + VAE `262.6 ms` = **`1.787 s` resident** · cold `8.60 s` *(cold disk)* · `6,706 MiB` · SHA `6a4852ea8713` | ![Golden-Hour Brutalist Museum](docs/assets/showcase/02_brutalist_golden.jpg)<br>**2. Brutalist Museum at Golden Hour** — `FLUX.3 NVFP4` · `1216×832` · `4` steps · `--prog-sparge` · seed `2026`<br>DiT `884.2 ms` + VAE `247.7 ms` = **`1.132 s` resident** · cold `4.74 s` *(cold disk)* · `3,792 MiB` · SHA `e6deca532120` |
| ![Studio Editorial Portrait](docs/assets/showcase/03_editorial_portrait.jpg)<br>**3. Studio Editorial Portrait** — `FLUX.2 [klein] 9B NVFP4` · `832×1216` · `4` steps · `--attn sage` · seed `3141`<br>DiT `1,509.5 ms` + VAE `253.6 ms` = **`1.763 s` resident** · cold **`2.97 s`** · `6,696 MiB` · SHA `aa5113b87fbd` | ![Ukiyo-e Sumi-e Crane](docs/assets/showcase/06_ukiyoe_sumie_crane.jpg)<br>**4. Ukiyo-e & Sumi-e Red-Crowned Crane** — `FLUX.2 [klein] 9B NVFP4` · `832×1216` · `4` steps · `--attn sage` · seed `101`<br>DiT `1,506.9 ms` + VAE `254.2 ms` = **`1.761 s` resident** · cold **`3.34 s`** · `6,696 MiB` · SHA `9851a377f815` |
| ![Botanical Dewdrop Macro](docs/assets/showcase/04_botanical_macro.jpg)<br>**5. Morning Dewdrop Botanical Macro** — `FLUX.3 NVFP4` · `1024×1024` · `4` steps · `--prog-ramp` · seed `4096`<br>DiT `950.8 ms` + VAE `131.0 ms` = **`1.082 s` resident** · cold **`1.69 s`** · `3,796 MiB` · SHA `bfab44975d43` | ![Celadon Kintsugi Tea Bowl](docs/assets/showcase/07_porcelain_kintsugi.jpg)<br>**6. Celadon Kintsugi Still Life** — `FLUX.2 [klein] 9B NVFP4` · `1024×1024` · `4` steps · `--attn sage` · seed `8888`<br>DiT `1,559.3 ms` + VAE `130.7 ms` = **`1.690 s` resident** · cold **`2.97 s`** · `6,706 MiB` · SHA `28e6076324e6` |

![Alpine Valley Oil Painting](docs/assets/showcase/05_alpine_oil_painting.jpg)
**7. Luminous Alpine Valley Oil Painting** — `FLUX.2 [klein] 9B NVFP4` · `1344×768` · `4` steps · `--attn sage` · seed `5555` · DiT `1,548.4 ms` + VAE `263.1 ms` = **`1.812 s` resident** · cold **`3.08 s`** · `6,706 MiB` · SHA `0ee3b30b8b6f`

### Image-to-Image (I2I) Progressive Denoise (`--init-latent --denoise`)

![I2I Brutalist Overgrown Grid](docs/assets/showcase/08_i2i_brutalist_overgrown_grid.jpg)
**8. Sunlit Concrete → Overgrown Wisteria & Floating Lanterns (`FLUX.3 NVFP4`, `1216×832`, 4 steps, `--attn sage`, seed `2029`):** Preserves the exact cantilevered museum architecture from image #2 while progressively introducing hanging emerald moss, blooming wisteria, and warm floating pool lanterns at `denoise = 0.70` (`883.0 ms` DiT, `1.69 s` E2E), `0.84` (`883.8 ms`), and `0.92` (`885.6 ms`, `3.7 GiB` VRAM).

### `4096×4096` (`16.78 MP`) Zero-cuDNN `5×5` Hann-Tiled VAE — Zero-Seam Crop

![4K 5x5 Hann Zero-Seam Crop](docs/assets/showcase/09_4k_hann_5x5_zero_seam.jpg)
**9. Seamless `4096×4096` (`16.78 MP`) Decode in `1,051.6 MiB` VRAM:** Native `1536×1536` `FLUX.2 [klein] 9B NVFP4` alpine oil painting re-encoded to a `[1, 128, 256, 256]` latent and decoded standalone via `ferrite_dit_cli --vae-only --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1`. **Left:** full `4K` overview with `5×5` Hann tile centerlines (`cyan`) and crop region (`gold`). **Right:** unmodified **1:1 native pixel crop (`768×768`)** centered directly on the 4-tile Hann intersection `(1760, 1760)` — zero luminance drift, zero grid seams. Decode **`3,318.2 ms`**, zero-dep PNG write **`16.6 ms`**, cold E2E **`3,566.3 ms`**, peak VRAM **`1,051.6 MiB`** (or **`641.6 MiB`** using `7×7` `tile=44, ov=8`).

<details>
<summary><strong>Exact Prompts & Reproducible Metadata (click to expand)</strong></summary>

1. **`01_neon_rain_tokyo`** (`FLUX.2 Klein 9B NVFP4`, `1344×768`, `lat=48×84`, `steps=4`, `cfg=1.0`, `seed=1024`, `--attn sage`, TE `Qwen3-8B FP8` `688.1 ms`):
   > *Cinematic 35mm night photograph of a narrow rain-slicked Tokyo back alley in Shinjuku, glowing amber and cyan neon lanterns reflecting crisply in dark asphalt puddles, gentle rising steam from a warm wooden ramen shop doorway, lone traveler with a clear umbrella walking into the distance, shallow depth of field, subtle film grain, moody teal-and-amber color grading, ultra-sharp reflections*
2. **`02_brutalist_golden`** (`FLUX.3 NVFP4`, `1216×832`, `lat=52×76`, `steps=4`, `cfg=1.0`, `seed=2026`, `--prog-sparge`, TE `Qwen3-VL-4B INT8` `957.6 ms` cold):
   > *Editorial architectural photograph of a monumental raw board-formed concrete brutalist museum cantilevered above a calm dark reflecting pool at golden hour, dramatic warm raking sunlight casting razor-sharp geometric shadows across textured concrete walls and vertical timber slats, clear deep cerulean sky transitioning to soft peach near the horizon, shot on Phase One medium format 28mm tilt-shift lens, pristine vertical lines, museum-grade dynamic range*
3. **`03_editorial_portrait`** (`FLUX.2 Klein 9B NVFP4`, `832×1216`, `lat=76×52`, `steps=4`, `cfg=1.0`, `seed=3141`, `--attn sage`, TE `668.5 ms`):
   > *Dramatic studio editorial portrait of a young East Asian woman wearing a sculpted matte charcoal wool coat and a delicate brushed gold ear cuff, soft Rembrandt key light illuminating natural skin texture, crisp catchlights in dark expressive eyes, gentle warm rim light tracing loose wisps of hair against a textured deep slate-gray canvas backdrop, shot on Hasselblad 80mm f/2.8, quiet intensity*
4. **`06_ukiyoe_sumie_crane`** (`FLUX.2 Klein 9B NVFP4`, `832×1216`, `lat=76×52`, `steps=4`, `cfg=1.0`, `seed=101`, `--attn sage`):
   > *Minimalist Japanese woodblock ukiyo-e and sumi-e ink illustration of a single white red-crowned crane gracefully gliding sideways in profile over stylized indigo ocean waves beneath a large pale vermilion sun, both slender black legs tucked straight back in flight, sweeping calligraphic black ink pine branch framing the upper corner, generous negative space on warm aged handmade washi paper texture, crisp carved woodblock lines, serene museum print aesthetic*
5. **`04_botanical_macro`** (`FLUX.3 NVFP4`, `1024×1024`, `lat=64×64`, `steps=4`, `cfg=1.0`, `seed=4096`, `--prog-ramp`, TE `201.9 ms`):
   > *Hyper-detailed macro photograph of a crystal-clear morning dewdrop balanced delicately on the iridescent emerald tip of a curling fern frond, refracted golden sunrise light inside the droplet and soft glowing bokeh orbs floating in a deep forest-green background, translucent water caustics, fine botanical hairs and cellular leaf veins tack-sharp, shot on 100mm f/2.8 macro lens*
6. **`07_porcelain_kintsugi`** (`FLUX.2 Klein 9B NVFP4`, `1024×1024`, `lat=64×64`, `steps=4`, `cfg=1.0`, `seed=8888`, `--attn sage`, TE `665.4 ms`):
   > *Fine-art studio still life photograph of a handmade matte celadon ceramic tea bowl repaired with luminous 24k gold kintsugi seams, resting on a weathered dark charred-cedar slab beside a single white camellia blossom with fine dewdrops, soft directional window light emerging from deep obsidian shadows, subtle glaze crackle micro-texture, tranquil Japanese wabi-sabi composition, medium format*
7. **`05_alpine_oil_painting`** (`FLUX.2 Klein 9B NVFP4`, `1344×768`, `lat=48×84`, `steps=4`, `cfg=1.0`, `seed=5555`, `--attn sage`, TE `667.7 ms`):
   > *Atmospheric luminous oil painting in the style of the Hudson River School depicting a towering mist-draped alpine valley at sunrise, jagged snow-capped granite peaks catching rose-gold alpenglow, winding turquoise glacial river cutting through ancient dark pine forest, lone stone watchtower on a mossy cliffside, rich visible impasto brushwork, dramatic volumetric clouds, museum canvas texture*
8. **`08_i2i_brutalist_overgrown_grid`** (`FLUX.3 NVFP4`, `1216×832`, `steps=4`, `seed=2029`, `--attn sage`, `denoise = 0.70 / 0.84 / 0.92`, TE `157.9 ms`):
   > *Monumental raw concrete brutalist museum overgrown with lush hanging emerald moss, cascading ivy vines, and blooming violet wisteria reflected in a misty twilight pool glowing with warm floating paper lanterns, soft blue-hour ambient light and golden reflections on water, cinematic editorial architectural photography, shot on medium format 28mm lens*
9. **`09_4k_hann_5x5_zero_seam`** (Source: `05_alpine_oil_painting` prompt rendered at native `1536×1536`, `lat=96×96`, `4,299.8 ms` DiT + `600.2 ms` VAE, `7,385.6 MiB`, tiled-encoded to `256×256` latent and decoded at `4096×4096` with `--vae-only --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1`).

</details>

---

## Verified Hardware Benchmarks

Full tables, SHA-256 hashes, I2I runs (`0.35 / 0.55 / 0.75`), and exact reproduction commands are archived in **[docs/STRESS_AND_BENCHMARK_REPORT.md](docs/STRESS_AND_BENCHMARK_REPORT.md)** and **[docs/BENCHMARK_RESULTS_2026-12-06.md](docs/BENCHMARK_RESULTS_2026-12-06.md)**.

### Primary Target — `NVIDIA GeForce RTX 5060 Ti 16GB` (`sm_120`, `448 GB/s`, CUDA `13.2`)

#### Headline `1024×1024` & Low-VRAM Streaming (4 Euler steps, `FDIT_NVFP4_1PASS=1`)

| Workload | Mode | DiT (`ms`) | VAE (`ms`) | Resident `DiT+VAE` | Cold-to-PNG | Peak VRAM | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **`FLUX.3 NVFP4` (`3.5 GiB`)** | `--prog-ramp`, `txt=80` | **`862.5`** | **`130.5`** *(res: `127.27`)* | **`0.993 s`** | **`1.602 s`** *(best `1.589 s`)* | `3,785.6 MiB` | `28.41 dB` PSNR (`+1.00 dB` vs 2-pass) |
| **`FLUX.2 [klein] 9B NVFP4` (`5.6 GiB`)** | `--attn sol (0.25)`, `txt=128` | **`1,284.5`** | `130.8` | **`1.415 s`** | **`2.455 s`** *(best `2.438 s`)* | `6,649.6 MiB` | **`2.33×`** faster than PyTorch INT8 |
| **`FLUX.2 [klein] 9B NVFP4` (`5.6 GiB`)** | `--attn sol (0.25)`, `txt=512` | `1,402.2` | `130.8` | `1.533 s` | `2.553 s` | `6,705.6 MiB` | Full 512-token Qwen3-8B prompt |
| **`FLUX.2 [klein] 9B KV INT8` (`8.8 GiB`)** | `--attn sol (0.25)`, `txt=512` | `2,112.4` | `130.8` | `2.243 s` | `3.768 s` | `10,857.6 MiB` | Native out-of-the-box (`det=True`) |
| **`FLUX.3 NVFP4` (`stream=2`)** | `FDIT_STREAM_BLOCKS=2` | `1,504.9` | — | — | — | **`1,289.6 MiB`** | Fits **4–6 GB** GPUs |
| **`FLUX.2 9B NVFP4` (`stream=1`)** | `FDIT_STREAM_BLOCKS=1` | `2,075.8` | — | — | — | **`4,195.6 MiB`** | Fits **6–8 GB** GPUs |
| **Standalone `1K` VAE (`FP16 C16F`)** | `1×1` resident, fused GN-32 | — | **`127.27`** | — | `330.5 ms` | `907.8 MiB` | **`4.48×` PyTorch+cuDNN** (`+1.14 dB` vs BF16) |
| **Standalone `1K` VAE (`BF16 C32F`)** | `1×1` resident, fused GN-32 | — | **`157.37`** | — | — | `907.8 MiB` | `100%` GN-32 DRAM reads fused |

#### Multi-Resolution T2I Matrix (`4` steps, `2×` runs per cell, `100%` bitwise deterministic, `0` NaN/Inf)

| Resolution | `FLUX.3` DiT+VAE | `FLUX.3` Cold E2E | `FLUX.3` VRAM | `FLUX.2 9B` (`txt=512`) DiT+VAE | `FLUX.2 9B` Cold E2E | `FLUX.2 9B` VRAM | VAE Tiles |
|---|---:|---:|---:|---:|---:|---:|---|
| `512×512` | **`242.3 ms`** | `0.846 s` | `3,489.6 MiB` | **`463.8 ms`** | `1.481 s` | `6,301.6 MiB` | `1×1` |
| `768×768` | **`519.4 ms`** | `1.131 s` | `3,607.6 MiB` | **`879.1 ms`** | `1.886 s` | `6,471.6 MiB` | `1×1` |
| `1024×1024` | **`993.0 ms`** | `1.602 s` | `3,785.6 MiB` | **`1,533.0 ms`** | `2.553 s` | `6,705.6 MiB` | `1×1` |
| `832×1216` | `1,085.3 ms` | `1.709 s` | `3,769.6 MiB` | `1,617.2 ms` | `2.628 s` | `6,695.6 MiB` | `1×2` |
| `1216×832` | `1,079.2 ms` | `1.687 s` | `3,769.6 MiB` | `1,609.8 ms` | `2.623 s` | `6,695.6 MiB` | `2×1` |
| `1344×768` | `1,123.9 ms` | `1.748 s` | `3,785.6 MiB` | `1,662.4 ms` | `2.673 s` | `6,705.6 MiB` | `2×1` |
| `1920×1088`* | `2,941.0 ms` | `3.557 s` | `4,175.6 MiB` | `3,911.5 ms` | `4.926 s` | `7,245.6 MiB` | `3×2` |
| `1536×1536` | `3,075.8 ms` | `3.854 s` | `4,279.6 MiB` | `4,181.8 ms` | `5.196 s` | `7,385.6 MiB` | `2×2` |
| `2048×2048` | `7,044.6 ms` | `7.972 s` | **`4,961.6 MiB`** | `8,767.1 ms` | — | `8,323.6 MiB` | `3×3` |

*\*Nearest `/16`-aligned latent resolution to `1920×1080` (`120×68` latent patches).*

#### `4096×4096` (`16.78 MP`) Standalone Hann-Tiled VAE (`--vae-sync-gn 1`, `RTX 5060 Ti`)

| Grid | Tile / Overlap | Decode (`ms`) | PNG Write (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM | Det (`r1==r2`) |
|---|---|---:|---:|---:|---:|:---:|
| **`5×5` Hann** | `64 / 12` | **`3,316.3`** | `16.6 – 41.3` | `3,566 – 3,593` | `1,051.6 MiB` | `PASS` |
| **`7×7` Hann** | `48 / 12` | `3,636.5` | `32.3` | `3,908.7` | `711.6 MiB` | `PASS` |
| **`7×7` Hann (fast low-VRAM)** | `44 / 8` | **`3,046.1`** *(iso: `3,027.3`)* | `30.6` | **`3,314.6`** | **`641.6 MiB`** | `PASS` |

### Bonus Certified Datacenter Reference — `NVIDIA A100-SXM4-40GB` (`sm_80`, `1410 MHz` locked, `4ebc911`)

Single-arch `sm_80` build (`0` warnings, `50/50` exports, **`112/112 STACK:0 & LOCAL:0`**; auto-selects `BF16 C32F`).

| Benchmark | Result | Peak VRAM / BW | Parity / Safety |
|---|---|---|---|
| `1024²` Zero-cuDNN BF16 VAE (`auto`, tuned) | **`71.88 ms`** (`1.85×` vs `132.62 ms`) | `1,373.9 MiB` | `0/3,145,728` diff bytes vs `NO_TUNE` (`72.46 ms`) |
| `4096² 5×5` Hann (`64/12`) / `7×7` (`48/12`) | **`1,909.44 ms`** / `2,027.37 ms` | `1,387.9` / **`1,047.9 MiB`** | Deterministic (`r1_vs_r2_nz = 0`) |
| `SageAttn-2` (`N=4608, H=24` / `H=32`) | **`1.346 ms`** / `1.816 ms` | **`193.9`** / `191.6 TFLOP/s` (`1.82×` FA-2) | `cos = 0.999987`, `0` NaN |
| `fwht256` (`convrot_i8` / `swiglu K=9216`) | `0.126 ms` / `0.649 ms` | **`1,220.9`** / `1,181.1 GB/s` (`78.5%` HBM2) | `max_qdiff = 0, cos = 1.0` |
| `compute-sanitizer memcheck --leak-check full` | **`6 / 6` PASS** | — | **`0 errors · 0 bytes leaked`** |

> **Bit-Exact Golden Parity (`FLUX.3` `1024²` oracle):** Default `K-22` path produces deterministic SHA-256 prefix `746c00512298665a` (`28.41 dB` PNG PSNR vs BF16-FA2). Adding `FDIT_NO_SPEC_SWIGLU=1` restores exact `K-20/21` `b758074157e83ab3`; adding `FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0 FDIT_VAE_NO_FUSED_GN=1` reproduces exact golden BF16 **`7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`**.

---

## Model Support Matrix & Roadmap

| Model Family | Variant | Dims (`H`, blocks, `txt`) | Quant Formats | Status |
|---|---|---|---|---|
| **FLUX.3** | `FLUX.3` Distilled / Base / SD (`flow_map`) | `H=3072`, `5e/28s`, `txt=20480` | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Verified** (T2I + I2I + 4K VAE) |
| **FLUX.2** | `FLUX.2 [klein] 9B` (Distilled) | `H=4096`, `8d/24s`, `txt=12288` | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Verified** (T2I + I2I + 4K VAE) |
| **FLUX.2** | `FLUX.2 [klein] 9B KV` | `H=4096`, `8d/24s`, `txt=12288` | `INT8 ConvRot` (+ `NVFP4` via quantizer) | **Verified T2I** *(multi-ref KV edit: Phase L-1)* |
| **FLUX.2** | `FLUX.2 [klein] 4B` / `4B Base` / `9B Base` | `H=3072`, `5d/20s`, `txt=7680` | Auto-depth quantizer + engine ready | **Phase L-1** *(real-weight parity & bench)* |
| **FLUX.2** | `FLUX.2 [dev] 32B` | `H=6144`, `8d/48s`, `txt=15360` | Optional `guidance_in` + quantizer ready | **Phase L-2** *(streaming on 16 GB GPUs + direct BF16/FP8 loader)* |
| **FLUX.1** | `schnell` / `dev` / `Krea` / `Kontext` / `Fill` / `Depth` / `Canny` / `Redux` | `12B`, 3D RoPE, CLIP-L + T5, 16-ch VAE | Planned (`FDIT_ARCH_FLUX1` + `ae.safetensors`) | **Phase L-3** |

---

## Architecture Overview

```mermaid
flowchart LR
    TE["Text Encoder (offline/cached)<br/>Qwen3-VL-4B / Qwen3-8B -> .bin"] --> DIT
    IMG["Optional Source Image (I2I)<br/>VAE Encode -> x0.bin"] --> EULER
    CKPT[".safetensors (read-only)<br/>mmap + Step-2 async munmap"] --> DIT["FditFlux3Engine (FLUX.2 / FLUX.3)<br/>AdaLN + QKNorm/RoPE + SageAttn-2<br/>NVFP4 / W4A8 / W6A8 / INT8"]
    CKPT -. low-VRAM .-> RING["fdit_pinned_ring<br/>Double-Buffered PCIe Streamer"] -.-> DIT
    DIT <--> EULER["GPU FP32 Euler Loop<br/>T2I & I2I (denoise in 0..1)"]
    EULER -- "strict 2-stage teardown<br/>(free DiT before VAE)" --> VAE["Zero-cuDNN FditFlux2Vae<br/>Winograd F(2,3) / IGEMM + Fused GN-32<br/>2D-Hann Tiling + Sync GroupNorm"]
    VAE --> PNG["Parallel RFC-2083 PNG<br/>(zero libpng/zlib)"]
```

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for full memory lifecycle & design details, and **[docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md)** for kernel-level register audits, fusion mechanics, and SMEM layouts.

---

## Build & Quick Start

### 1. Build (Out-of-Source)

**Linux (GCC/Clang + CUDA 12.8/13.x + CMake ≥ 3.22):**
```bash
cmake -S cuda -B /tmp/ferrite-dit-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;120"   # add 80 for A100: "80;86;120"

cmake --build /tmp/ferrite-dit-build -j"$(nproc)"
```

**Windows 10/11 (MSVC 2022 Developer PowerShell):**
```powershell
.\scripts\build_windows.ps1 -Archs "86;120" -Config Release
```

### 2. Run Standalone T2I (`1024×1024`, 4 steps, zero Python)

```bash
FDIT_NVFP4_1PASS=1 /tmp/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4_bal.safetensors \
  --txt-bin /path/to/prompt_bf16.bin \
  --seed 42 --lat-h 64 --lat-w 64 --steps 4 --prog-ramp \
  --vae /path/to/flux2-vae.safetensors \
  --out-png output_1024.png
```

### 3. Run Standalone I2I (`--init-latent --denoise`)

```bash
FDIT_NVFP4_1PASS=1 /tmp/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4_bal.safetensors \
  --init-latent source_lat_bf16.bin --denoise 0.84 \
  --txt-bin /path/to/edit_prompt_bf16.bin \
  --seed 2029 --lat-h 52 --lat-w 76 --steps 4 --attn sage \
  --vae /path/to/flux2-vae.safetensors --vae-sync-gn 1 \
  --out-png output_i2i.png
```

### 4. Standalone `4K` Hann-Tiled VAE (`642 MiB` VRAM)

```bash
/tmp/ferrite-dit-build/bin/ferrite_dit_cli --vae-only \
  --vae /path/to/flux2-vae.safetensors \
  --latent-bin lat_256x256_bf16.bin --lat-h 256 --lat-w 256 \
  --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 \
  --out-png output_4k.png
```

### 5. ComfyUI Custom Nodes (Opt-In)

```bash
ln -s /path/to/ferrite-dit/comfy_node /path/to/ComfyUI/custom_nodes/ferrite_dit
```

Adds `FerriteDiTFlux3SampleStandalone`, `FerriteDiTVAEDecodeCpp`, `FerriteDiTVAEDecodeHannTiled`, and `FerriteDiTLoraFoldConvRot` without modifying ComfyUI core.

Full CLI flags, offline NVFP4/W4A8 quantizer usage, and all 25+ `FDIT_*` runtime toggles are documented in **[docs/BUILD_AND_USAGE.md](docs/BUILD_AND_USAGE.md)**.

---

## Documentation Index

| Document | Contents |
|---|---|
| [docs/BUILD_AND_USAGE.md](docs/BUILD_AND_USAGE.md) | Linux/Windows builds, offline quantizers, full CLI & `FDIT_*` env reference, ComfyUI setup |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine auto-detection, two-stage zero-swap memory model, `fdit_pinned_ring`, I2I, Hann VAE |
| [docs/CUDA_KERNELS.md](docs/CUDA_KERNELS.md) | `cuobjdump` register/stack audits (`sm_80;86;120`), FWHT-256, NVFP4, SageAttn-2, VAE kernels |
| [docs/STRESS_AND_BENCHMARK_REPORT.md](docs/STRESS_AND_BENCHMARK_REPORT.md) | Complete 39-case T2I + I2I + 4K + streaming + leak report (`RTX 5060 Ti` + `A100` ref) |
| [docs/BENCHMARK_RESULTS_2026-12-06.md](docs/BENCHMARK_RESULTS_2026-12-06.md) | Full historical interleaved A/B optimization log (Phases A → K-22) |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Milestone release history |
| [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) | Static gates, determinism discipline, `compute-sanitizer` & PR checklist |

---

## Contributing

Contributions are welcome — please review the build, `50`-symbol ABI, `STACK:0`/`LOCAL:0`, determinism, and `compute-sanitizer` requirements in **[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)**.

---

## License

Ferrite-DiT is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

Model weights (`FLUX.1`, `FLUX.2`, `FLUX.3`, `Qwen3`, `flux2-vae`) are **not** bundled and remain subject to their respective upstream model licenses (e.g., Apache-2.0 for `FLUX.1 [schnell]` / `FLUX.2 [klein] 4B`, and the FLUX Non-Commercial License for `FLUX.2 [klein] 9B` / `[dev]`).
