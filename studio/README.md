# Ferrite Studio (MVP · Phase S1-c)

Standalone **Windows & Linux** desktop darkroom for **Ferrite-DiT** (`Tauri v2` `~15 MB` installer using native WebView2) — **zero ComfyUI node wiring, zero Python / PyTorch runtime**.

## Architecture

- **`crates/ferrite-studio-core/`** — Pure-Rust, GUI-free headless backend (`#![deny(clippy::all)]`, compiles & tests on headless Linux without GTK/WebKit):
  - `ffi.rs`: Exact 1:1 `#[repr(C)]` bindings and dynamic `libloading` loader for `ferrite_dit.dll` / `libferrite_dit.so` covering all 4 public headers (`ferrite_dit_api.h`, `fdit_vae_ext.h`, `fdit_darkroom_fx.h`, `fdit_lora_fold.h`). Optional extensions are probed gracefully via `EngineCapabilities`. Falls back transparently to `engine_mode: "offline"` when no DLL is present (never fakes GPU latency).
  - `prompt_cache.rs`: Bounded byte-budgeted **Prompt Embedding LRU Cache** (`256 MiB` default, keyed by `(te_model_id, extract_layers, normalized_prompt, seq_len)`).
  - `tokenizer.rs`: Pure-Rust HuggingFace `tokenizer.json` bridge (`tokenizers` with `fancy-regex` — zero `onig` C compile on MSVC) applying the official FLUX.2 Klein Qwen3 chat template (`enable_thinking=False`, right-padded to `seq_len=512`).
  - `recipe.rs`: Versioned `.ferrite.json` reproducible camera recipe + smart drag-and-drop file classifier (inspects `.safetensors` headers on disk; handles Windows `C:\...`, UNC, and Unicode/Vietnamese paths).
  - `server.rs`: Embedded `127.0.0.1` local JSON/HTTP API sharing the exact same `StudioService` used by Tauri IPC commands (`/api/health`, `/api/capabilities`, `/api/models`, `/api/classify`, `/api/generate`, `/api/darkroom/preview`, `/api/lora/dry-run`, `/api/lora/fold`, `/api/recipe/export`, `/api/recipe/import`, `/api/export`).
- **`src-tauri/`** — Thin Tauri v2 desktop shell (`1360×860`, `#0D1117`, NSIS + MSI Windows bundler, native drag-and-drop). Set `FERRITE_STUDIO_API_PORT=7865` to expose the local HTTP API while the app runs.
- **`src/`** — React 19 + TypeScript + Vite single-window `#0D1117` Darkroom UI:
  - Top bar (`48 px`), draggable Before/After Split-Wipe viewer (`1:1` zoom & pan, grid `G`, EXIF HUD `I`, split `\`), 4-up history filmstrip, floating Prompt Bar (`Enter` = Shoot), HTML5 inpaint mask overlay, and `280 px` hairline Right Rail with **3 primary Darkroom sliders** (`Texture`, `Atmosphere`, `Film Grade`), 6 Film Stocks + `.cube` LUT drop, Skin Preset, References & `Fold ConvRot 0ms` LoRA tray, and collapsed `Advanced` accordion.

## Runtime Library Discovery

`ferrite-studio-core` searches for `ferrite_dit.dll` (Windows) or `libferrite_dit.so` (Linux) in order:

1. `FERRITE_DIT_LIB` environment variable (explicit file path)
2. Next to the `ferrite-studio` executable (and `resources/`)
3. `../cuda/build/bin/` and `../cuda/build/`
4. System library search path (`PATH` / `LD_LIBRARY_PATH`)

You can also drag-and-drop `ferrite_dit.dll` / `libferrite_dit.so` directly onto the running desktop window.

## Development & Build

### Browser UI Preview (No WebKit / GTK required)

```bash
cd studio
npm install
npm run dev
# Opens http://127.0.0.1:1420 (drag any photo onto the canvas to test live Before/After Darkroom grading)
```

### Headless Rust Core Tests & Lint

```bash
cargo clippy --manifest-path studio/Cargo.toml -p ferrite-studio-core --all-targets -- -D warnings
cargo test --manifest-path studio/Cargo.toml -p ferrite-studio-core
```

### Production Desktop Installer (Windows x64)

Prerequisites: **Node.js 24**, **Rust stable (`x86_64-pc-windows-msvc`)**, **Tauri CLI v2** (`cargo install tauri-cli --version "^2"`), and optionally `ferrite_dit.dll` placed at `studio/src-tauri/resources/ferrite_dit.dll`.

```powershell
cd studio
npm ci
npm run build
cargo tauri build --bundles nsis,msi
```

### Desktop Build (Linux)

Prerequisites: `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`.

```bash
cd studio
npm ci
npm run build
cargo tauri build
```

## CI

See [`../.github/workflows/windows-studio.yml`](../.github/workflows/windows-studio.yml) for the automated `windows-2022` workflow (`workflow_dispatch` supports optional `build_cuda_dll=true` to compile & bundle `ferrite_dit.dll` with CUDA Toolkit + MSVC).
