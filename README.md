<div align="center">

<a href="https://github.com/tatsuyakari1203/ferrite-dit">
  <img src="docs/assets/logo.svg" alt="Ferrite-DiT" width="420" />
</a>

### Pure C++/CUDA FLUX Inference for Consumer GPUs

*Sub-second `1024×1024` generation · Seamless `4K` decoding in `0.63 GB` VRAM · Zero Python, PyTorch, or cuDNN at runtime.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-F97316?style=flat-square)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-Ampere%20%7C%20Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/CUDA_KERNELS.md)
[![Platforms](https://img.shields.io/badge/OS-Linux%20%7C%20Windows-38BDF8?style=flat-square)](docs/BUILD_AND_USAGE.md)
[![Runtime](https://img.shields.io/badge/Runtime-Zero%20Python%20%2F%20cuDNN-0F172A?style=flat-square)](docs/ARCHITECTURE.md)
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

<img src="docs/assets/hero_banner.jpg" alt="Ferrite-DiT Live Showcase — Editorial Portrait, Parisian Café at Dusk, Victorian Botanical Conservatory, Classic Silver Grand Tourer" width="100%" />

<sub>All images above generated <strong>100% live</strong> on an RTX 5060 Ti (16 GB) using 4-bit weights in <strong>1.76–1.81 s</strong> warm speed (4 steps, zero Python/PyTorch/cuDNN).</sub>

</div>

<br />

<div align="center">
<table>
  <tr>
    <td align="center" width="25%">
      <h2><code>0.99 s</code></h2>
      <sub><strong>Warm 1024×1024 speed</strong><br/>Model in VRAM · <code>1.59 s</code> cold CLI → PNG</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>4.5×</code></h2>
      <sub><strong>Faster image decoder (VAE)</strong><br/><code>0.13 s</code> vs <code>0.57 s</code> PyTorch + cuDNN</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>0.63 GB</code></h2>
      <sub><strong>Seamless 4K decode</strong><br/>16.8 MP in <code>3.0 s</code> · zero tile seams</sub>
    </td>
    <td align="center" width="25%">
      <h2><code>1.3 GB</code></h2>
      <sub><strong>Low-VRAM streaming</strong><br/>Fits 4–6 GB consumer GPUs</sub>
    </td>
  </tr>
</table>
</div>

## Why Ferrite-DiT?

- **One tiny standalone runtime** — Links only `cudart` and `cublasLt` (`libferrite_dit.so` / `ferrite_dit.dll` + `ferrite_dit_cli`), with built-in parallel PNG writing and zero Python, PyTorch, or cuDNN dependencies.
- **Built for real consumer GPUs (4–16 GB)** — Frees the generator before decoding and streams layers asynchronously over PCIe when VRAM is tight, preventing system-RAM swap stalls.
- **Native 4-bit & 8-bit quantization** — Runs Blackwell 4-bit (`NVFP4`), mixed `W4A8`/`W6A8`, `INT8`, and `BF16` directly from read-only `.safetensors` checkpoints with sharper quality than naive 2-pass quantization (`+1.0 dB` PSNR).
- **100% reproducible, zero memory leaks** — Repeat runs produce byte-for-byte identical PNGs (`39/39` multi-res stress cases verified) with `0 B` leaked VRAM across repeated cycles.
- **Drop-in ComfyUI support** — Includes optional custom nodes (`comfy_node/`) for artists alongside the C++ CLI and a clean 50-function C API (`ferrite_dit_api.h`).

---

## Showcase Gallery

Every image below was rendered **live** on an **NVIDIA GeForce RTX 5060 Ti (16 GB)** with `ferrite_dit_cli` (4 steps, `CFG 1.0`, narrative prompts encoded with `Qwen3`). Warm times measure **diffusion + image decode** with the model loaded in VRAM.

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
      <img src="docs/assets/showcase/editorial_portrait.jpg" alt="Studio Editorial Portrait" width="100%" /><br/>
      <sub><strong>Editorial Portrait</strong> · FLUX.2 9B (4-bit) · 832×1216 · <code>1.76 s</code> warm</sub>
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

<p align="center">
  <img src="docs/assets/showcase/i2i_transform.jpg" alt="Warm Sunrise Pavilion to Snow-Covered Winter Dusk I2I Transformation" width="100%" /><br/>
  <sub><strong>Sunrise → Winter Twilight</strong> · Single-pass restyling from the pavilion above · FLUX.2 9B (4-bit) · 1216×832 · <code>1.76 s</code> per strength</sub>
</p>

### Seamless `4K` (`4096×4096` · 16.8 MP) Tiled Image Decoder

<p align="center">
  <img src="docs/assets/showcase/vae_4k_crop.jpg" alt="4096x4096 5x5 Tiled VAE Zero-Seam Native Zoom" width="100%" /><br/>
  <sub><strong>Zero-Seam 4K Decode</strong> · Full <code>4096×4096</code> overview (left) and unmodified <code>1:1</code> crop across a 4-tile boundary (right) · <code>3.32 s</code> in <code>1.03 GB</code> VRAM (<code>0.63 GB</code> in low-VRAM mode)</sub>
</p>

<details>
<summary><strong>Full Prompts, Seeds, Flags &amp; Exact Hashes (click to expand)</strong></summary>

All raw lossless PNG outputs were checked for determinism; JPEGs shown above are lightweight (`212–557 KB`) quality-92 exports. Optional one-time prompt encoding runs with `Qwen3-8B FP8` (`~0.67 s` steady) for `FLUX.2` or `Qwen3-VL-4B INT8` (`~0.23–0.28 s` steady) for `FLUX.3`.

1. **Classic Grand Tourer** (`automotive_studio.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=42` · `--attn sage --flux2-shift` · DiT `1,543.1 ms` + VAE `262.0 ms` · cold `2.81 s` · `6,705.6 MiB` · SHA `d3d316ad52a2`
   > *A classic 1960s silver metallic European grand tourer sports car parked at a confident three-quarter angle across dark wet volcanic slate tiles inside a vast minimalist architectural concrete studio. Framed low and wide from the front fender with generous negative space along the moody dark background wall, allowing the sculpted curved roofline, polished chrome grille slats, spoked wire wheels, and glass headlamp domes to command the composition. Photographed on a Phase One IQ4 150MP medium format camera with an 80mm lens at f/5.6, crisp edge-to-edge optical clarity and completely clean digital tonal gradation with zero noise. Illuminated by a single monumental overhead softbox light strip that sweeps an unbroken liquid specular highlight along the brushed aluminum hood and fenders, balanced against soft cool slate fill reflected cleanly in the shallow water film on the floor. Every surface shows immaculate physical detail: fine metallic silver lacquer, machined chrome bevels, supple saddle-tan leather glimpsed through clean glass, and damp mineral pores in the dark stone.*
2. **Café Luna at Dusk** (`cafe_dusk_paris.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=88` · `--attn sage --flux2-shift` · DiT `1,548.0 ms` + VAE `262.5 ms` · cold `2.82 s` · `6,705.6 MiB` · SHA `0d82fac24d0c`
   > *A quiet Parisian corner bistro at blue-hour dusk just after a gentle evening rain. Above the tall arched brass-framed glass windows stretches a crisp cream canvas awning featuring clean dark serif gold-trimmed lettering that reads "CAFE LUNA". Inside the inviting windows, warm amber tungsten globe lamps illuminate marble-topped bistro tables, bentwood chairs, and shimmering glassware, while two empty woven rattan chairs rest beneath the shelter of the awning beside a small potted olive tree. Captured slightly off-center at eye level on a Leica SL3 with a 50mm lens at f/1.8, rendering clean sharpness across the storefront lettering and gentle silky background blur down the historic Haussmann limestone street. Cool deep cobalt twilight overhead contrasts richly with the glowing golden amber interior light spilling across dark wet granite cobblestones in smooth mirrored reflections. Crisp carved limestone moldings, damp woven awning fabric, brushed warm brass door handles, and pristine clean smooth shadows.*
3. **Venetian Glass Caustics** (`glass_caustics_macro.jpg`) — `FLUX.3 NVFP4` · `1024×1024` (`lat=64×64`) · `seed=55` · `--prog-ramp --flux2-shift` · DiT `916.7 ms` + VAE `130.8 ms` · cold `1.66 s` · `3,805.6 MiB` · SHA `78df9bf4af08`
   > *A sculptural hand-blown Venetian art glass vessel with sweeping organic ripples of translucent honey-amber and deep cobalt blue resting alone on a slab of pale honed Roman travertine stone against a quiet warm cream plaster wall. Composed tightly in a balanced square frame with generous clean negative space allowing the projected light pattern to flow across the right foreground. Photographed on a 100mm f/4 macro lens with immaculate focus along the curved glass rim and crisp projected caustics, smooth clean digital tonal transitions and zero noise. A single intense diagonal shaft of late-afternoon sunlight pierces through the blown glass body, igniting glowing internal amber highlights and throwing intricate, razor-sharp ribbons of golden, sapphire, and prismatic rainbow refractive caustics across the matte pitted travertine surface. Delicate tiny micro-bubbles suspended inside thick optical glass and crisp mineral stone pores.*
4. **Celadon Kintsugi** (`porcelain_kintsugi.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1024×1024` (`lat=64×64`) · `seed=8888` · `--attn sage` · DiT `1,559.3 ms` + VAE `130.7 ms` · cold `2.97 s` · `6,705.6 MiB` · SHA `28e6076324e6`
   > *Fine-art studio still life photograph of a handmade matte celadon ceramic tea bowl repaired with luminous 24k gold kintsugi seams, resting on a weathered dark charred-cedar slab beside a single white camellia blossom with fine dewdrops, soft directional window light emerging from deep obsidian shadows, subtle glaze crackle micro-texture, tranquil Japanese wabi-sabi composition, medium format*
5. **Editorial Portrait** (`editorial_portrait.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `832×1216` (`lat=76×52`) · `seed=3141` · `--attn sage` · DiT `1,509.5 ms` + VAE `253.6 ms` · cold `2.97 s` · `6,695.6 MiB` · SHA `aa5113b87fbd`
   > *Dramatic studio editorial portrait of a young East Asian woman wearing a sculpted matte charcoal wool coat and a delicate brushed gold ear cuff, soft Rembrandt key light illuminating natural skin texture, crisp catchlights in dark expressive eyes, gentle warm rim light tracing loose wisps of hair against a textured deep slate-gray canvas backdrop, shot on Hasselblad 80mm f/2.8, quiet intensity*
6. **Misty Lake Pavilion** (`architecture_pavilion.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1216×832` (`lat=52×76`) · `seed=77` · `--attn sage --flux2-shift` · DiT `1,514.1 ms` + VAE `249.4 ms` · cold `2.78 s` · `6,695.6 MiB` · SHA `e6646a34006c`
   > *A serene contemporary Japanese pavilion constructed from warm horizontal cedar timber, pale honed travertine stone, and floor-to-ceiling frameless glass, cantilevered effortlessly over a mirror-still misty mountain lake at early sunrise. The low architectural silhouette sits centered in a calm symmetrical composition with dark cypress silhouettes receding into soft silver valley mist across the far shore and a smooth pale sky gradient above. Shot on a medium format camera with a 24mm tilt-shift lens at f/8, guaranteeing ruler-straight vertical mullions and tack-sharp architectural geometry across the entire frame. Low warm amber morning sunlight breaks obliquely across the lake, carving crisp diagonal light shafts across the travertine terrace and kissing the water surface with soft rose-gold warmth against cool misty slate reflections. Rich tactile details include pale porous travertine stone blocks, fine natural cedar woodgrain, minimal blackened steel roof fascia, and serene glassy reflections.*
7. **Victorian Botanical Conservatory** (`solarpunk_conservatory.jpg`) — `FLUX.2 [klein] 9B NVFP4` · `1344×768` (`lat=48×84`) · `seed=99` · `--attn sage --flux2-shift` · DiT `1,551.6 ms` + VAE `262.8 ms` · cold `2.82 s` · `6,705.6 MiB` · SHA `99b24ec5ea9a`
   > *Interior of a breathtaking cathedral-scale Victorian botanical conservatory built from soaring arched white-painted wrought iron ribs and towering crystalline glass vaults. Lush giant tree ferns, glossy monstera fronds, cascading emerald mosses, and blooming white orchids frame a winding pale limestone path crossing a low stone bridge over a crystal-clear turquoise koi pond fed by a delicate sunlit waterfall dropping from a mossy stone grotto. Shot symmetrically down the soaring central nave on a full-frame camera with a 24mm lens at f/4, emphasizing majestic vertical height, delicate iron filigree, and layered botanical depth. Brilliant golden late-morning sunbeams angle cleanly through the bright glass roof panes, lighting translucent emerald leaves from behind against cool deep forest shadows below. Immaculate surfaces of limestone pavers, riveted ironwork, shimmering water revealing smooth river pebbles and vibrant orange-and-white koi, and crisp veined foliage.*
8. **I2I Winter Twilight** (`i2i_transform.jpg`) — Source: `architecture_pavilion.jpg` latent · `seed=770` · `--attn sage --flux2-shift` · `d=0.58` (`1,508.1 ms` DiT + `250.5 ms` VAE, SHA `eee6fa581eb4`) · `d=0.72` (`1,508.0 ms` DiT + `247.5 ms` VAE, SHA `d442d8985d26`).
   > *The same minimalist Japanese cedar, travertine, and glass pavilion cantilevered over the calm mountain lake, completely transformed into a hushed snow-covered winter evening during deep cobalt blue-hour twilight. Thick pristine fresh white snow blankets the flat overhanging roof, stone terrace steps, surrounding pine trees, and far snowy mountain peaks, while delicate snowflakes drift softly through the crisp cold air. Warm glowing amber paper lanterns float gently along the dark glassy water and line the wooden porch, casting rich shimmering golden reflections across the partly frosted mirror lake. Inside the floor-to-ceiling glass walls, cozy warm fireplace light glows bright amber-gold against the deep indigo winter twilight sky. Crisp architectural photography with clean smooth gradients, sharp snow edges, and dramatic blue-and-gold contrast.*
9. **4K Zero-Seam Crop** (`vae_4k_crop.jpg`) — Source: `solarpunk_conservatory` generated at native `1536×1536` (`4,303.2 ms` DiT + `597.7 ms` VAE, SHA `387dfadc6a05`), tiled-encoded to `[1, 128, 256, 256]` via `flux2-vae`, decoded standalone with `--vae-only --vae-tile 64 --vae-overlap 12 --vae-sync-gn 1` (`3,316.1 ms` decode, `25.6 ms` PNG write, `1,051.6 MiB` VRAM).

</details>

---

## Performance & Memory

> **What is timed?** Benchmarks measure **4-step image diffusion + VAE image decoding** on an **NVIDIA GeForce RTX 5060 Ti (16 GB)** using cached prompt embeddings. *Cold CLI launch* includes starting the process, loading the weights into VRAM, running all 4 steps, decoding, and writing the PNG to disk. Optional one-time text encoding takes `~0.2 s` (`Qwen3-VL-4B`, `FLUX.3`) or `~0.67 s` (`Qwen3-8B`, `FLUX.2`). Memory values report real peak GPU VRAM (`cudaMemGetInfo`, in GiB).

<p align="center">
  <img src="docs/assets/charts/chart_headline_speed.png" alt="Headline 1024x1024 Generation Speed and Image Decoder Speedup" width="100%" /><br/>
  <sub><strong>FLUX.3 (4-bit)</strong> finishes a <code>1024×1024</code> image in <strong>0.99 s warm</strong> (<code>1.60 s</code> cold; best <code>1.59 s</code>). The custom image decoder runs <strong>4.5× faster</strong> than PyTorch + cuDNN with <code>+1.1 dB</code> higher accuracy than BF16.</sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_resolution_scaling.png" alt="Multi-Resolution T2I Latency and VRAM Scaling from 512x512 to 2048x2048" width="100%" /><br/>
  <sub>Even at native <strong>2048×2048 (4.2 MP)</strong>, peak VRAM stays under <strong>4.9 GB</strong> on FLUX.3 and <strong>8.1 GB</strong> on FLUX.2 9B. <em>Note: <code>1344×768</code> exceeds a single <code>1024px</code> decoder tile, so it uses <code>2×1</code> overlapping tiles (<code>+0.13 s</code> vs <code>1024×1024</code>).</em></sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_low_vram.png" alt="Peak GPU VRAM Footprint across Consumer GPUs from 4 GB to 16 GB" width="100%" /><br/>
  <sub><strong>Low-VRAM Streaming Mode</strong> cuts <code>1024×1024</code> peak memory down to <strong>1.26 GB</strong> (FLUX.3) and <strong>4.10 GB</strong> (FLUX.2 9B), while seamless <strong>4K decoding</strong> needs as little as <strong>0.63 GB</strong>.</sub>
</p>

<p align="center">
  <img src="docs/assets/charts/chart_optimization_journey.png" alt="Optimization Trajectory from Baseline to Sub-Second Inference" width="100%" /><br/>
  <sub>Cumulative verified speedup across 22 optimization phases: decoder cut from <strong>569 → 127 ms</strong> (<code>-78%</code>) and cold CLI launch from <strong>2.47 → 1.59 s</strong> (<code>-0.88 s</code>).</sub>
</p>

<details>
<summary><strong>Detailed Benchmark Tables, A100 Reference &amp; Bit-Exact Hashes (click to expand)</strong></summary>

Complete 39-case T2I, I2I (`0.35 / 0.55 / 0.75`), 4K tiled VAE, and leak telemetry live in **[docs/STRESS_AND_BENCHMARK_REPORT.md](docs/STRESS_AND_BENCHMARK_REPORT.md)**.

#### 1. Multi-Resolution T2I Matrix — `RTX 5060 Ti 16GB` (`4` steps, `2×` runs, `100%` deterministic)

| Resolution | `FLUX.3 NVFP4` Warm | `FLUX.3` Cold | `FLUX.3` VRAM | `FLUX.2 9B NVFP4` (`txt=512`) Warm | `FLUX.2 9B` Cold | `FLUX.2 9B` VRAM | VAE Tiles |
|---|---:|---:|---:|---:|---:|---:|---|
| `512×512` | `242.3 ms` | `846.2 ms` | `3,489.6 MiB` | `463.8 ms` | `1,481.4 ms` | `6,301.6 MiB` | `1×1` |
| `768×768` | `519.4 ms` | `1,130.5 ms` | `3,607.6 MiB` | `879.1 ms` | `1,886.1 ms` | `6,471.6 MiB` | `1×1` |
| `1024×1024` | **`993.0 ms`** | `1,602.0 ms` *(best `1,589.0`)* | `3,785.6 MiB` | **`1,533.0 ms`** *(`1,415.3` @ `t=128`)* | `2,553.1 ms` *(best `2,438.2`)* | `6,705.6 MiB` | `1×1` |
| `832×1216` | `1,085.3 ms` | `1,709.2 ms` | `3,769.6 MiB` | `1,617.2 ms` | `2,628.4 ms` | `6,695.6 MiB` | `1×2` |
| `1216×832` | `1,079.2 ms` | `1,686.5 ms` | `3,769.6 MiB` | `1,609.8 ms` | `2,623.2 ms` | `6,695.6 MiB` | `2×1` |
| `1344×768` | `1,123.9 ms` | `1,748.3 ms` | `3,785.6 MiB` | `1,662.4 ms` | `2,673.1 ms` | `6,705.6 MiB` | `2×1` |
| `1920×1088`* | `2,941.0 ms` | `3,556.7 ms` | `4,175.6 MiB` | `3,911.5 ms` | `4,925.8 ms` | `7,245.6 MiB` | `3×2` |
| `1536×1536` | `3,075.8 ms` | `3,853.8 ms` | `4,279.6 MiB` | `4,181.8 ms` | `5,196.0 ms` | `7,385.6 MiB` | `2×2` |
| `2048×2048` | `7,044.6 ms` | `7,972.0 ms` | `4,961.6 MiB` | `8,767.1 ms` | — | `8,323.6 MiB` | `3×3` |

*\*Nearest multiple-of-16 latent resolution to `1920×1080` (`120×68` patches). `FLUX.2 [klein] 9B KV INT8` (`1024²`, `txt=512`): `2,112.4 ms` DiT + `130.8 ms` VAE = `2,243.2 ms` warm, `3,767.7 ms` cold, `10,857.6 MiB` VRAM.*

#### 2. Standalone `4096×4096` (16.78 MP) Hann-Tiled VAE (`RTX 5060 Ti`, `--vae-sync-gn 1`)

| Grid | Tile / Overlap | Decode (`ms`) | PNG Write (`ms`) | Cold-to-PNG (`ms`) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| `5×5` Hann | `64 / 12` | `3,316.3` | `16.6 – 41.3` | `3,566 – 3,593` | `1,051.6 MiB` |
| `7×7` Hann | `48 / 12` | `3,636.5` | `32.3` | `3,908.7` | `711.6 MiB` |
| `7×7` Hann (low-VRAM) | `44 / 8` | **`3,046.1`** *(iso: `3,027.3`)* | `30.6` | **`3,314.6`** | **`641.6 MiB`** |

#### 3. Certified Datacenter Reference — `A100-SXM4-40GB` (`sm_80`, `1410 MHz` locked, `4ebc911`)

| Benchmark | Result | Peak VRAM / BW | Safety / Parity |
|---|---|---|---|
| `1024²` Zero-cuDNN BF16 VAE (`auto`) | **`71.88 ms`** (`1.85×` vs `132.62 ms`) | `1,373.9 MiB` | `0/3,145,728` diff bytes vs `NO_TUNE` (`72.46 ms`) |
| `4096²` Hann `5×5` / `7×7` | **`1,909.44 ms`** / `2,027.37 ms` | `1,387.9` / `1,047.9 MiB` | `r1_vs_r2_nz = 0` |
| `SageAttn-2` (`N=4608, H=24` / `32`) | **`1.346 ms`** / `1.816 ms` | **`193.9`** / `191.6 TFLOP/s` (`1.82×` FA-2) | `cos = 0.999987` |
| `fwht256` (`convrot_i8` / `swiglu`) | `0.126 ms` / `0.649 ms` | **`1,220.9`** / `1,181.1 GB/s` | `max_qdiff = 0, cos = 1.0` |
| `compute-sanitizer memcheck` | **`6 / 6` PASS** | `--leak-check full` | **`0 errors · 0 bytes leaked`** |

#### 4. Bit-Exact Oracle Verification (`FLUX.3` `1024²` fixed seed)
- **Default fast path:** SHA-256 prefix `746c00512298665a` (`28.41 dB` PNG PSNR vs BF16 FA-2, `+1.00 dB` higher than 2-pass).
- **2-pass exact opt-out (`FDIT_NO_SPEC_SWIGLU=1`):** SHA-256 prefix `b758074157e83ab3`.
- **Golden BF16 opt-out (`+ FDIT_VAE_WINO_FP16=0 FDIT_VAE_MID_FP16=0 FDIT_VAE_NO_FUSED_GN=1`):** `7c1770d14a12414a538d8cc8c9cb0909acfdfcc0e4ff00a296acce57b9174b16`.

</details>

---

## Which GPU Do I Need?

Ferrite-DiT supports **NVIDIA RTX 30 / 40 / 50 series** and **Ampere+ datacenter GPUs** (`CUDA 12.8+`). Native 4-bit `NVFP4` runs on RTX 50 series (Blackwell); RTX 30/40 series use `W4A8`, `W6A8`, or `INT8`.

| Your GPU VRAM | Example Cards | Recommended Mode | Peak VRAM (`1024²`) | `4K` Decode |
|---|---|---|---:|---|
| **4 – 6 GB** | RTX 3050 · Laptop 3060 / 4050 | `FLUX.3` + **Low-VRAM Streaming** (`FDIT_STREAM_BLOCKS=2`) | **~1.3 GB** | `0.63 GB` (`tile=44`) |
| **8 GB** | RTX 3060 8G · 3070 · 4060 · 5060 | `FLUX.3` full speed **or** `FLUX.2 9B` streaming (`FDIT_STREAM_BLOCKS=1`) | **3.7 – 4.1 GB** | `0.63 GB` (`tile=44`) |
| **12 GB** | RTX 3060 12G · 4070 · 5070 | `FLUX.2 9B` (4-bit) full speed up to **`2048×2048`** | **6.5 – 8.1 GB** | `1.03 GB` (`tile=64`) |
| **16 GB+** | RTX 4060 Ti 16G · 5060 Ti 16G · 4080 · 5090 | All models full speed (`NVFP4` & `INT8`), **`4K`** tiled decode | **3.7 – 10.6 GB** | `1.03 GB` (`tile=64`) |

---

## Quick Start

### 1. Build (Linux or Windows)

```bash
git clone https://github.com/tatsuyakari1203/ferrite-dit.git
cd ferrite-dit

# Linux (GCC/Clang + CUDA 12.8/13.x + CMake >= 3.22)
cmake -S cuda -B /tmp/ferrite-dit-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;120"
cmake --build /tmp/ferrite-dit-build -j"$(nproc)"
```

```powershell
# Windows 10/11 (MSVC 2022 Developer PowerShell)
.\scripts\build_windows.ps1 -Archs "86;120" -Config Release
```

### 2. Generate Images (Zero Python)

```bash
# Text-to-Image (1024x1024, 4 steps, shifted FLUX.2 schedule)
FDIT_NVFP4_1PASS=1 /tmp/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux2_klein9b_nvfp4.safetensors \
  --txt-bin /path/to/prompt_bf16.bin \
  --seed 42 --lat-h 64 --lat-w 64 --steps 4 --attn sage --flux2-shift \
  --vae /path/to/flux2-vae.safetensors \
  --out-png output.png

# Image-to-Image (restyle an encoded latent at strength 0.58)
FDIT_NVFP4_1PASS=1 /tmp/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux2_klein9b_nvfp4.safetensors \
  --init-latent source_lat_bf16.bin --denoise 0.58 --seed 770 \
  --txt-bin /path/to/edit_prompt_bf16.bin \
  --lat-h 52 --lat-w 76 --steps 4 --attn sage --flux2-shift \
  --vae /path/to/flux2-vae.safetensors --vae-sync-gn 1 \
  --out-png edited.png

# Low-VRAM Streaming Mode (fits 4-6 GB GPUs: ~1.3 GB peak VRAM)
FDIT_NVFP4_1PASS=1 FDIT_STREAM_BLOCKS=2 /tmp/ferrite-dit-build/bin/ferrite_dit_cli \
  --safetensors /path/to/flux3_nvfp4.safetensors \
  --txt-bin /path/to/prompt_bf16.bin --seed 55 --steps 4 --prog-ramp --flux2-shift \
  --vae /path/to/flux2-vae.safetensors --vae-tile 44 --vae-overlap 8 --out-png out_lowvram.png

# Seamless 4K (4096x4096) standalone decode in 0.63 GB VRAM
/tmp/ferrite-dit-build/bin/ferrite_dit_cli --vae-only \
  --vae /path/to/flux2-vae.safetensors --latent-bin lat_256x256.bin \
  --lat-h 256 --lat-w 256 --vae-tile 44 --vae-overlap 8 --vae-sync-gn 1 --out-png out_4k.png
```

### 3. ComfyUI Drop-In Custom Nodes (Optional)

```bash
ln -s /path/to/ferrite-dit/comfy_node /path/to/ComfyUI/custom_nodes/ferrite_dit
```

Adds four nodes under **`Ferrite-DiT`** (standalone sampler, C++ tiled VAE decoder, hybrid VAE decoder, and Hadamard LoRA folder) with **zero changes to ComfyUI core**.

See **[docs/BUILD_AND_USAGE.md](docs/BUILD_AND_USAGE.md)** for offline quantization (`quantize_mixed_nvfp4.py`, `quantize_mixed_w4a8.py`), every CLI flag, and all runtime environment toggles.

---

## Architecture

```mermaid
flowchart LR
    P["Cached Prompt (.bin)<br/>&amp; Optional Init Image"] --> E["Transformer Engine<br/>(FLUX.2 / FLUX.3 Auto-Detect)<br/>4-bit / 8-bit Quantized"]
    W["Checkpoint (.safetensors)<br/>mmap + Async PCIe Streaming"] --> E
    E <--> L["GPU Euler Loop<br/>T2I &amp; I2I (Shifted Schedule)"]
    L -- "Frees generator<br/>before decoding" --> V["Zero-cuDNN Tiled VAE<br/>Seamless 2D-Hann Blending<br/>&amp; Global Tone Sync"]
    V --> O["Built-In Parallel<br/>PNG / PPM Writer"]
```

<details>
<summary><strong>Under-the-Hood CUDA Engineering Details (click to expand)</strong></summary>

- **Zero-Spill Multi-Arch Kernels (`sm_80;86;120`):** `0` compiler warnings, `372/372 LOCAL:0`, `124/124 STACK:0` on both `sm_80` and `sm_86` (`120/124` on `sm_120`, `4/4` sparse attention `STACK:0`), exact `50/50` exported `FDIT_API` C ABI symbols (`18` cubins).
- **Attention:** Custom deterministic `SageAttn-2` (`mma.sync.m16n8k32.s8` INT8 `QK^T` + `2×`-rate FP16-inner `PV` with FP32 outer accumulator), optional `Sol-Attn` / edge-guarded `SpargeAttn`, fused QKNorm + 4D RoPE + in-place INT8 `Q` pre-quantization (`-3.41 GB` DRAM), and 0-ULP fused NVFP4 output epilogue in dead shared memory at `2 CTAs/SM`.
- **Quantization:** Native Blackwell `CUDA_R_4F_E2M1` + swizzled `UE4M3 g16` with offline intra-group RMS SmoothQuant, Step-0 speculative 1-pass `ts0=0.5` SwiGLU quantization with zero-host-sync GPU overflow fallback, fused in-register `W4A8` / `W6A8` GEMM, and Regular Hadamard `FWHT-256` ConvRot (`1,220.9 GB/s` on A100).
- **Zero-cuDNN VAE:** Winograd $F(2\times2, 3\times3)$ + Implicit GEMM with zero-atomic producer-fused GroupNorm-32 epilogues (`3.50 GB` DRAM reads eliminated), `uint4` sparse upsample transforms, in-place bottom-to-top upsample (`-99.3%` D2D copy), consumer `FP16 C16F` accumulation (auto `BF16 C32F` on `sm_80`), and deferred Step-2 async `munmap` (`-83.6 ms` cold start).

</details>

---

## Supported Models & Roadmap

| Model | Variant | Precision | Status |
|---|---|---|---|
| **FLUX.3** | Distilled / Base / SD (`flow_map`) | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Supported** (T2I · I2I · 4K) |
| **FLUX.2** | `[klein] 9B` | `NVFP4`, `W4A8`, `W6A8`, `INT8`, `BF16` | **Supported** (T2I · I2I · 4K) |
| **FLUX.2** | `[klein] 9B KV` | `INT8` (`NVFP4` via quantizer) | **T2I Supported** · *Multi-ref KV editing next (Phase L-1)* |
| **FLUX.2** | `[klein] 4B` / `4B Base` / `9B Base` *(Apache-2.0)* | Auto-depth engine + quantizer ready | **Next (Phase L-1)** |
| **FLUX.2** | `[dev] 32B` | `guidance_in` + quantizer ready | **Planned (Phase L-2)** *(low-VRAM streaming)* |
| **FLUX.1** | `schnell` · `dev` · `Kontext` · `Fill` · `Krea` | `12B` + 16-ch tiled `ae.safetensors` VAE | **Planned (Phase L-3)** |

---

## Documentation

| Guide | What's Inside |
|---|---|
| [Build &amp; Usage](docs/BUILD_AND_USAGE.md) | Linux/Windows builds, offline quantizers, full CLI &amp; env-var reference, ComfyUI nodes |
| [Architecture](docs/ARCHITECTURE.md) | Two-stage zero-swap memory lifecycle, PCIe block streaming, I2I math, Hann-tiled VAE |
| [CUDA Kernels](docs/CUDA_KERNELS.md) | Register/stack spill audits, FWHT-256, NVFP4, SageAttn-2, and Winograd VAE internals |
| [Stress &amp; Benchmark Report](docs/STRESS_AND_BENCHMARK_REPORT.md) | Full 39-case T2I, I2I, 4K, streaming, and zero-leak verification report |
| [Optimization Log](docs/BENCHMARK_RESULTS_2026-12-06.md) | Historical interleaved A/B log across Phases A → K-22 |
| [Changelog](docs/CHANGELOG.md) · [Contributing](docs/CONTRIBUTING.md) | Release milestones, static build gates, determinism &amp; PR checklist |

---

## Contributing

Contributions are welcome — see **[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)** for build requirements, static gates (`0` warnings, `50` C ABI exports, `STACK:0`/`LOCAL:0`), determinism rules, and `compute-sanitizer` checks.

## License

Ferrite-DiT is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

Model weights (`FLUX.1`, `FLUX.2`, `FLUX.3`, `Qwen3`, `flux2-vae`) are **not** bundled and remain subject to their respective upstream model licenses (e.g., Apache-2.0 for `FLUX.1 [schnell]` and `FLUX.2 [klein] 4B`, and the FLUX Non-Commercial License for `FLUX.2 [klein] 9B` and `[dev]`).
