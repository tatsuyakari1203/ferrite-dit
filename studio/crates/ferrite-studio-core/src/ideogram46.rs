//! Wave FD-W33d — safe, RAII-guarded, 100% zero-Python Rust wrapper over the native
//! Ideogram 4.6 Dev ("ideogram-4.6-dev") text-to-image stack:
//!
//! * [`run_ideogram46_pipeline_rgb_f32`] — end-to-end orchestrator mirroring the Qwen-Image-2.1
//!   pipeline cleanly (`fdit_qwen3vl_te_*` + `fdit_ideogram46_*` + `fdit_flux2_vae_decode_raw32_hann_rgb8`).
//! * [`ideogram46_snapback_rgb8`] — safe helper wrapping `fdit_ideogram46_snapback_rgb8`.
//!
//! On 16 GB GPUs the sequential phase lifecycle inside the pipeline is MANDATORY:
//! TE load -> encode -> **FREE** (~8.8 GB reclaimed), then DiT load -> sample -> **FREE**
//! (~9.4 GB reclaimed), then VAE load -> decode -> **FREE** (peak <= 9.6 GB). Every phase handle
//! is wrapped in a private RAII guard whose `Drop` frees the C handle unconditionally — zero leaks
//! on normal, error, and cancel paths alike. All public entry points validate arguments UP FRONT
//! (before any engine / CUDA acquisition) and return clean `Result<_, String>` errors — they never
//! panic on bad input.

use std::ffi::CString;
use std::path::Path;

use crate::cuda_rt::{DeviceBuf, global_cuda_runtime};
use crate::ffi::{
    CoreDitSymbols, DynamicEngine, FDIT_IDO46_SAMPLER_AB2, FDIT_IDO46_SAMPLER_AUTO,
    FDIT_IDO46_SAMPLER_EULER, FditFlux2Vae, FditIdeogram46, FditIdeogram46Config, FditQwen3VlTe,
    FditQwen3VlTeConfig, Ideogram46Symbols, Qwen21StackSymbols,
};
use crate::qwen21_sculpt::Qwen21Tokenizer;

/// Minimum output dimension accepted by the Ideogram 4.6 Dev pipeline (per axis).
pub const IDEGRAM46_MIN_DIM: u32 = 256;

/// The exact 13-layer Ideogram 4.6 hidden-state tap set extracted from the 36-layer Qwen3-VL-8B
/// trunk by `fdit_qwen3vl_te_encode_multilayer_f32` (layers must lie within [0, 35]).
pub const IDEGRAM46_TAP_LAYERS: [i32; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// Qwen3-VL hidden dim per tap layer (`FDIT_QWEN3VL_TE_HIDDEN_DIM`).
const IDEGRAM46_HIDDEN_DIM: usize = 4096;

/// Total LLM feature width per token: 13 taps * 4096 == 53248 (`llm_features_dim`).
const IDEGRAM46_LLM_FEATURE_DIM: usize = IDEGRAM46_TAP_LAYERS.len() * IDEGRAM46_HIDDEN_DIM;

/// Raw-32ch VAE output scale: RGB output is `(lat_h * 8) x (lat_w * 8)` pixels.
const IDEGRAM46_VAE_SCALE: i32 = 8;

/// Output packing patch size: the token grid is half the raw-32ch latent grid per axis.
const IDEGRAM46_PATCH: i32 = 2;

/// DiT output token width (32 channels * 2 * 2 patch slots).
const IDEGRAM46_TOKEN_DIM: usize = 128;

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

/// Convert a filesystem path into a NUL-free UTF-8 [`CString`] for C ABI consumption.
fn path_to_cstr(path: &Path) -> Result<CString, String> {
    let text = path
        .to_str()
        .ok_or_else(|| format!("path is not valid UTF-8: {}", path.to_string_lossy()))?;
    CString::new(text).map_err(|_| format!("path contains an interior NUL byte: {text:?}"))
}

/// Human-readable message for `fdit_ideogram46_*` / `fdit_qwen3vl_te_*` negative return codes.
fn rc_msg(func: &str, rc: i32) -> String {
    let meaning = match rc {
        0 => "ok",
        -1 => "invalid argument (NULL pointer / out-of-range)",
        -2 => "safetensors file missing or unreadable",
        -3 => "header parse failure / malformed tensor keys",
        -4 => "CUDA driver / kernel / copy failure",
        -5 => "device allocation failure (OOM)",
        _ => "unknown engine error",
    };
    format!("{func} failed (rc={rc}): {meaning}")
}

/// Mutable f32 slice reinterpreted as bytes (caller guarantees `len == elems.len() * 4`).
unsafe fn f32_slice_as_u8_mut(elems: &mut [f32]) -> &mut [u8] {
    // SAFETY: caller contract above — byte length is exactly `elems.len() * 4`.
    unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr() as *mut u8, elems.len() * 4) }
}

// ---------------------------------------------------------------------------
// RAII phase guards — Drop frees the C handle unconditionally (zero leaks)
// ---------------------------------------------------------------------------

/// RAII guard over a loaded Qwen3-VL-8B TE context (`fdit_qwen3vl_te_free` on drop).
struct TeGuard<'a> {
    syms: &'a Qwen21StackSymbols,
    raw: *mut FditQwen3VlTe,
}

impl Drop for TeGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` was produced by `fdit_qwen3vl_te_load` on this same library and is freed
        // exactly once here; the C side tolerates no double-free because the guard is linear.
        unsafe { (self.syms.te_free)(self.raw) };
    }
}

/// RAII guard over a loaded Ideogram 4.6 Dev DiT engine (`fdit_ideogram46_destroy` on drop).
struct DitGuard<'a> {
    syms: &'a Ideogram46Symbols,
    raw: *mut FditIdeogram46,
}

impl Drop for DitGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` was produced by `fdit_ideogram46_create` on this same library; destroy is
        // NULL-safe and idempotent on the C side, but the guard still runs exactly once.
        unsafe { (self.syms.destroy)(self.raw) };
    }
}

/// RAII guard over a loaded FLUX.2 VAE handle (`fdit_flux2_vae_destroy` on drop).
struct VaeGuard<'a> {
    syms: &'a CoreDitSymbols,
    raw: *mut FditFlux2Vae,
}

impl Drop for VaeGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` was produced by `fdit_flux2_vae_create` on this same library; destroy is
        // NULL-safe and the guard runs exactly once.
        unsafe { (self.syms.flux2_vae_destroy)(self.raw) };
    }
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// Resolve the Ideogram 4.6 Dev VAE path from an explicit override or the
/// `FERRITE_DIT_IDEOGRAM46_VAE` environment variable (Wave FD-W33d).
pub fn resolve_ideogram46_vae(explicit: Option<&str>) -> Option<String> {
    explicit
        .map(str::to_string)
        .or_else(|| std::env::var("FERRITE_DIT_IDEOGRAM46_VAE").ok())
}

/// Resolve the Ideogram 4.6 Dev text encoder (Qwen3-VL-8B TE): falls back to the shared
/// Qwen-Image-2.1 TE slot (`qwen21_te_path` / `FERRITE_DIT_QWEN21_TE`) when no dedicated
/// checkpoint is registered.
pub fn resolve_ideogram46_te(qwen21_te: Option<&str>) -> Option<String> {
    qwen21_te.map(str::to_string)
}

/// Resolve the Ideogram 4.6 Dev tokenizer directory: falls back to the shared Qwen-Image-2.1
/// tokenizer slot (`qwen21_tokenizer_path` / `FERRITE_DIT_QWEN21_TOKENIZER`) — the same
/// Qwen3-VL tokenizer family.
pub fn resolve_ideogram46_tokenizer(qwen21_tokenizer: Option<&str>) -> Option<String> {
    qwen21_tokenizer.map(str::to_string)
}

/// Owned checkpoint locations for the end-to-end Ideogram 4.6 Dev pipeline. All four paths are
/// required and validated to exist BEFORE any engine / CUDA acquisition.
#[derive(Debug, Clone)]
pub struct Ideogram46ModelPaths {
    /// Ideogram 4.6 Dev DiT `.safetensors` checkpoint (INT8 ConvRot or BF16 layout).
    pub dit: std::path::PathBuf,
    /// Qwen3-VL-8B TE `.safetensors` checkpoint (shared with Qwen-Image-2.1).
    pub te: std::path::PathBuf,
    /// Ideogram 4.6 VAE `.safetensors` checkpoint (`ideogram46_vae_bf16.safetensors`).
    pub vae: std::path::PathBuf,
    /// Qwen3-VL tokenizer directory (`vocab.json` + `merges.txt`).
    pub tokenizer_dir: std::path::PathBuf,
}

/// Validate every argument UP FRONT — before any engine symbol / CUDA runtime acquisition — so bad
/// input yields clean errors even on an offline host.
fn validate_args(
    width: u32,
    height: u32,
    steps: i32,
    paths: &Ideogram46ModelPaths,
) -> Result<(), String> {
    if width < IDEGRAM46_MIN_DIM || height < IDEGRAM46_MIN_DIM {
        return Err(format!(
            "ideogram-4.6-dev dims {}x{} must be at least {IDEGRAM46_MIN_DIM}x{IDEGRAM46_MIN_DIM}",
            width, height
        ));
    }
    if !width.is_multiple_of(16) || !height.is_multiple_of(16) {
        return Err(format!(
            "ideogram-4.6-dev dims {}x{} must be multiples of 16",
            width, height
        ));
    }
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err("ideogram-4.6-dev dims exceed the i32 C ABI limit".to_string());
    }
    if steps < 1 {
        return Err(format!("ideogram-4.6-dev steps={steps} must be >= 1"));
    }
    if steps > 100 {
        return Err(format!("ideogram-4.6-dev steps={steps} must be <= 100"));
    }
    for (label, p, want_file) in [
        ("dit", &paths.dit, true),
        ("te", &paths.te, true),
        ("vae", &paths.vae, true),
        ("tokenizer_dir", &paths.tokenizer_dir, false),
    ] {
        let ok = if want_file { p.is_file() } else { p.is_dir() };
        if !ok {
            return Err(format!(
                "ideogram-4.6-dev {label} path does not exist: {}",
                p.display()
            ));
        }
    }
    Ok(())
}

/// Run the full native Zero-Python Ideogram 4.6 Dev pipeline and return linear RGB f32 pixels in
/// `[0, 1]` (`width * height * 3` elements, row-major HWC) — the exact sRGB->linear conversion the
/// Studio darkroom pipeline uses, applied to the VAE's RGB8 output.
///
/// Sequential phase lifecycle (MANDATORY on 16 GB GPUs): TE load -> encode -> FREE, then DiT load ->
/// sample -> FREE, then VAE load -> decode -> FREE. Every phase handle is RAII-guarded so VRAM is
/// reclaimed before the next phase loads and nothing leaks on any error path.
pub fn run_ideogram46_pipeline_rgb_f32(
    engine: &DynamicEngine,
    paths: &Ideogram46ModelPaths,
    width: u32,
    height: u32,
    steps: i32,
    seed: u64,
    prompt_utf8: &str,
) -> Result<Vec<f32>, String> {
    run_ideogram46_pipeline_ex_rgb_f32(
        engine,
        paths,
        width,
        height,
        steps,
        seed,
        FDIT_IDO46_SAMPLER_AUTO,
        prompt_utf8,
    )
}

/// Extended Ideogram 4.6 Dev pipeline entry point with explicit sampler selection
/// (`FDIT_IDO46_SAMPLER_AUTO`, `FDIT_IDO46_SAMPLER_EULER`, or `FDIT_IDO46_SAMPLER_AB2`).
#[allow(clippy::too_many_arguments)]
pub fn run_ideogram46_pipeline_ex_rgb_f32(
    engine: &DynamicEngine,
    paths: &Ideogram46ModelPaths,
    width: u32,
    height: u32,
    steps: i32,
    seed: u64,
    sampler_mode: i32,
    prompt_utf8: &str,
) -> Result<Vec<f32>, String> {
    if !matches!(
        sampler_mode,
        FDIT_IDO46_SAMPLER_AUTO | FDIT_IDO46_SAMPLER_EULER | FDIT_IDO46_SAMPLER_AB2
    ) {
        return Err(format!(
            "ideogram-4.6-dev invalid sampler_mode={sampler_mode} (expected -1, 0, or 1)"
        ));
    }
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    validate_args(width, height, steps, paths)?;

    let stack = engine
        .qwen21_stack()
        .map_err(|e| format!("qwen3vl TE symbols unavailable: {e}"))?;
    let ido = engine
        .ideogram46()
        .map_err(|e| format!("ideogram46 symbols unavailable: {e}"))?;
    let core = engine
        .core_dit()
        .map_err(|e| format!("core DiT / FLUX.2 VAE symbols unavailable: {e}"))?;
    let r32 = engine
        .raw32_vae_decode()
        .map_err(|e| format!("raw-32ch VAE decode symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime()
        .ok_or("no CUDA runtime available for the ideogram-4.6-dev pipeline")?;

    // ---- Tokenize via the RAII Qwen3-VL tokenizer guard ----
    // Official Ideogram4_6Pipeline text-only (num_refs == 0) chat template appends the
    // `<|im_start|>assistant\n` turn header (IDEO-1 parity vs ComfyUI Ideogram4TEModel).
    let tokenizer = Qwen21Tokenizer::load(engine, &paths.tokenizer_dir)?;
    let formatted = format!("<|im_start|>user\n{prompt_utf8}<|im_end|>\n<|im_start|>assistant\n");
    let token_ids = tokenizer.encode_raw(&formatted)?;
    if token_ids.is_empty() {
        return Err("ideogram-4.6-dev prompt encoded to zero tokens".to_string());
    }
    let n_tok = i32::try_from(token_ids.len())
        .map_err(|_| "ideogram-4.6-dev token count exceeds the i32 C ABI limit".to_string())?;

    // ---- Phase 1: TE load -> multilayer encode -> FREE (reclaims ~8.8 GB before DiT) ----
    let features = {
        let te_c = path_to_cstr(&paths.te)?;
        let mut cfg = FditQwen3VlTeConfig {
            stream_llm_layers: 1,
            offload_vit_after_encode: 1,
            keep_vision_tokens: 0,
            reserved: [0; 5],
        };
        // SAFETY: `te_default_config` fills every field of a valid out-param; NULL is never passed.
        unsafe { (stack.te_default_config)(&mut cfg) };

        let mut ctx: *mut FditQwen3VlTe = std::ptr::null_mut();
        // SAFETY: `te_c` is a live NUL-terminated C string; `cfg` is a stack struct pinned by this
        // scope; `ctx` is a valid out-param the C side leaves untouched on failure.
        let rc = unsafe { (stack.te_load)(te_c.as_ptr(), &cfg, &mut ctx) };
        if rc != 0 || ctx.is_null() {
            return Err(rc_msg("fdit_qwen3vl_te_load", rc));
        }
        let te = TeGuard {
            syms: stack,
            raw: ctx,
        };

        let feat_elems = token_ids
            .len()
            .checked_mul(IDEGRAM46_LLM_FEATURE_DIM)
            .ok_or("ideogram-4.6-dev feature buffer overflows the element budget")?;
        let feat_bytes = feat_elems
            .checked_mul(4)
            .ok_or("ideogram-4.6-dev feature buffer overflows this address space")?;
        let mut d_feat = DeviceBuf::alloc(rt.clone(), feat_bytes)
            .map_err(|e| format!("ideogram-4.6-dev TE feature allocation failed: {e}"))?;

        // SAFETY: `token_ids` / tap array / device buffer are all live for the call; layout_mode 0
        // yields [num_tokens, 4096, num_taps] (feature-major, tap-fastest); NULL stream == default.
        let rc = unsafe {
            (stack.te_encode_multilayer_f32)(
                te.raw,
                token_ids.as_ptr(),
                n_tok,
                IDEGRAM46_TAP_LAYERS.as_ptr(),
                IDEGRAM46_TAP_LAYERS.len() as i32,
                0,
                d_feat.as_mut_ptr() as *mut f32,
                n_tok,
                std::ptr::null_mut(),
            )
        };
        // Synchronize BEFORE any error branch / buffer drop so cudaFree never races in-flight work.
        rt.device_synchronize()
            .map_err(|e| format!("ideogram-4.6-dev TE device synchronize failed: {e}"))?;
        if rc != 0 {
            return Err(rc_msg("fdit_qwen3vl_te_encode_multilayer_f32", rc));
        }

        let mut feats = vec![0.0f32; feat_elems];
        d_feat
            .copy_to_host(unsafe { f32_slice_as_u8_mut(&mut feats) })
            .map_err(|e| format!("ideogram-4.6-dev TE feature D2H copy failed: {e}"))?;
        feats // TeGuard drops HERE -> fdit_qwen3vl_te_free reclaims the TE's VRAM before DiT loads.
    };

    // Latent geometry: raw-32ch spatial dims are width/8 x height/8; the DiT token grid is half per axis.
    let lat_h = (height / IDEGRAM46_VAE_SCALE as u32) as i32;
    let lat_w = (width / IDEGRAM46_VAE_SCALE as u32) as i32;
    let gh = lat_h / IDEGRAM46_PATCH;
    let gw = lat_w / IDEGRAM46_PATCH;
    let num_img = (gh as usize)
        .checked_mul(gw as usize)
        .ok_or("ideogram-4.6-dev token grid overflows the element budget")?;

    // ---- Phase 2: DiT load -> conditioning -> sample -> unpack -> FREE (~9.4 GB reclaimed) ----
    let latent = {
        let dit_c = path_to_cstr(&paths.dit)?;
        let mut cfg = FditIdeogram46Config {
            steps: 0,
            mu: 0.0,
            std_: 0.0,
            alpha: 0.0,
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL is never passed.
        unsafe { (ido.default_config)(&mut cfg) };
        cfg.steps = steps;

        let mut e: *mut FditIdeogram46 = std::ptr::null_mut();
        // SAFETY: `dit_c` live NUL-terminated C string; `cfg` stack-pinned; `e` valid out-param.
        let rc = unsafe { (ido.create)(dit_c.as_ptr(), &cfg, &mut e) };
        if rc != 0 || e.is_null() {
            return Err(rc_msg("fdit_ideogram46_create", rc));
        }
        let dit = DitGuard { syms: ido, raw: e };

        // Text-only conditioning (no reference images): host [num_txt, 53248] F32 features.
        // SAFETY: `features` owns the host buffer for the whole call; NULL ref pointers with zeroed
        // ref counts per the C contract; NULL stream == default.
        let rc = unsafe {
            (ido.set_conditioning)(
                dit.raw,
                features.as_ptr(),
                n_tok,
                std::ptr::null(),
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
            )
        };
        rt.device_synchronize()
            .map_err(|e| format!("ideogram-4.6-dev conditioning synchronize failed: {e}"))?;
        if rc != 0 {
            return Err(rc_msg("fdit_ideogram46_set_conditioning", rc));
        }

        // Full V4_6_TURBO_12 sampling loop (CFG-free), seeded Gaussian when z_init == NULL.
        // Uses `sample_ex_f32` when exported (enabling damped 2nd-order AB2 multistep), with
        // graceful fallback to `sample_f32` on older 12-symbol builds.
        let mut z = vec![
            0.0f32;
            num_img
                .checked_mul(IDEGRAM46_TOKEN_DIM)
                .ok_or("ideogram-4.6-dev sample buffer overflows the element budget",)?
        ];
        let (sample_fn_name, rc) = if let Some(sample_ex) = ido.sample_ex_f32 {
            // SAFETY: `z` holds num_img * 128 floats; `sampler_mode` validated above.
            let rc = unsafe {
                sample_ex(
                    dit.raw,
                    std::ptr::null(),
                    gh,
                    gw,
                    seed as u32,
                    sampler_mode,
                    z.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ("fdit_ideogram46_sample_ex_f32", rc)
        } else {
            // SAFETY: `z` holds exactly num_img * 128 floats; NULL z_init triggers seeded Gaussian.
            let rc = unsafe {
                (ido.sample_f32)(
                    dit.raw,
                    std::ptr::null(),
                    gh,
                    gw,
                    seed as u32,
                    z.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ("fdit_ideogram46_sample_f32", rc)
        };
        rt.device_synchronize()
            .map_err(|e| format!("ideogram-4.6-dev sample synchronize failed: {e}"))?;
        if rc != 0 {
            return Err(rc_msg(sample_fn_name, rc));
        }

        // Inverse 2x2 output packing: denormalized raw [32, lat_h, lat_w] NCHW host latent.
        let latent_elems = 32usize
            .checked_mul(lat_h as usize)
            .and_then(|c| c.checked_mul(lat_w as usize))
            .ok_or("ideogram-4.6-dev latent buffer overflows the element budget")?;
        let mut latent = vec![0.0f32; latent_elems];
        // SAFETY: `z` holds num_img * 128 floats and `latent` holds 32 * (gh*2) * (gw*2) floats per
        // the unpack contract; both live for the whole call.
        let rc = unsafe { (ido.unpack_out_latent_f32)(z.as_ptr(), gh, gw, latent.as_mut_ptr()) };
        if rc != 0 {
            return Err(rc_msg("fdit_ideogram46_unpack_out_latent_f32", rc));
        }
        latent // DitGuard drops HERE -> fdit_ideogram46_destroy reclaims the DiT's VRAM before VAE loads.
    };

    // ---- Phase 3: VAE load -> raw-32ch Hann decode -> FREE ----
    let rgb8 = {
        let vae_c = path_to_cstr(&paths.vae)?;
        let mut v: *mut FditFlux2Vae = std::ptr::null_mut();
        // SAFETY: `vae_c` live NUL-terminated C string; `v` valid out-param.
        let rc = unsafe { (core.flux2_vae_create)(vae_c.as_ptr(), &mut v) };
        if rc != 0 || v.is_null() {
            return Err(format!(
                "fdit_flux2_vae_create failed (rc={rc}) for the ideogram-4.6-dev VAE checkpoint"
            ));
        }
        let vae = VaeGuard { syms: core, raw: v };

        let px = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or("ideogram-4.6-dev RGB output overflows the element budget")?;
        let mut out_rgb8 = vec![0u8; px];
        // SAFETY: `latent` is a live host [32, lat_h, lat_w] F32 buffer (is_device_ptr = 0); `out_rgb8`
        // holds width*height*3 bytes; tile 128 (max clamp) / overlap 12 are within the documented
        // clamp ranges and sync_groupnorm = 1 enables the fixed 0.5 Hann GN blend for exact parity;
        // NULL stream == default. Stream-async, synchronized below before reading the pixels.
        let rc = unsafe {
            (r32.decode_raw32_hann_rgb8)(
                vae.raw,
                latent.as_ptr(),
                0,
                lat_h,
                lat_w,
                128,
                12,
                1,
                out_rgb8.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        rt.device_synchronize()
            .map_err(|e| format!("ideogram-4.6-dev VAE decode synchronize failed: {e}"))?;
        if rc != 0 {
            return Err(rc_msg("fdit_flux2_vae_decode_raw32_hann_rgb8", rc));
        }
        out_rgb8 // VaeGuard drops HERE -> fdit_flux2_vae_destroy reclaims the VAE's VRAM.
    };

    // ---- Exact sRGB->linear conversion matching the Studio darkroom pipeline ----
    crate::shot_store::srgb_rgb8_to_f32_linear(&rgb8, width, height)
        .map_err(|e| format!("ideogram-4.6-dev RGB8 -> linear conversion failed: {e}"))
}

/// Safe helper wrapping `fdit_ideogram46_snapback_rgb8`: exact diff-snapback semantics (mean abs diff
/// -> Gaussian blur -> threshold -> distance-transform feather -> optional Lab shade shift -> blend).
/// All images are `width * height * 3` bytes RGB8; `dst` may alias either input on the C side but is
/// returned as a fresh owned buffer here. `change_thr` is a u8-scale mean-abs-diff threshold in
/// `[0, 255]`. Validates dims / lengths / finite parameters UP FRONT.
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_snapback_rgb8(
    engine: &DynamicEngine,
    out_rgb8: &[u8],
    ref_rgb8: &[u8],
    width: u32,
    height: u32,
    change_thr: f32,
    blur_sigma: f32,
    feather_px: f32,
    shade_match: bool,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("ideogram46_snapback_rgb8: dims must be non-zero".to_string());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .ok_or("ideogram46_snapback_rgb8: dims overflow the element budget")?;
    if out_rgb8.len() != expected {
        return Err(format!(
            "ideogram46_snapback_rgb8: out slice len {} but expected width*height*3 = {}",
            out_rgb8.len(),
            expected
        ));
    }
    if ref_rgb8.len() != expected {
        return Err(format!(
            "ideogram46_snapback_rgb8: ref slice len {} but expected width*height*3 = {}",
            ref_rgb8.len(),
            expected
        ));
    }
    if !change_thr.is_finite() || !(0.0..=255.0).contains(&change_thr) {
        return Err(format!(
            "ideogram46_snapback_rgb8: change_thr={change_thr} must be finite and within [0, 255]"
        ));
    }
    if !blur_sigma.is_finite() || blur_sigma < 0.0 {
        return Err(format!(
            "ideogram46_snapback_rgb8: blur_sigma={blur_sigma} must be finite and >= 0"
        ));
    }
    if !feather_px.is_finite() || feather_px < 0.0 {
        return Err(format!(
            "ideogram46_snapback_rgb8: feather_px={feather_px} must be finite and >= 0"
        ));
    }

    let syms = engine
        .ideogram46()
        .map_err(|e| format!("ideogram46 symbols unavailable: {e}"))?;

    let mut dst = vec![0u8; expected];
    // SAFETY: both input slices hold exactly `expected` bytes and `dst` exactly `expected` bytes;
    // all scalars passed the finite gates above; the C side never writes past width*height*3.
    let rc = unsafe {
        (syms.snapback_rgb8)(
            out_rgb8.as_ptr(),
            ref_rgb8.as_ptr(),
            width as i32,
            height as i32,
            change_thr,
            blur_sigma,
            feather_px,
            i32::from(shade_match),
            dst.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(rc_msg("fdit_ideogram46_snapback_rgb8", rc));
    }
    Ok(dst)
}

/// Safe helper wrapping `fdit_ideogram46_snapback_ex_rgb8`: supports optional binary/greyscale
/// `mask_u8` (`width * height` bytes) and optional `change_ref_rgb8` (`width * height * 3` bytes).
#[allow(clippy::too_many_arguments)]
pub fn ideogram46_snapback_ex_rgb8(
    engine: &DynamicEngine,
    out_rgb8: &[u8],
    ref_rgb8: &[u8],
    mask_u8: Option<&[u8]>,
    change_ref_rgb8: Option<&[u8]>,
    width: u32,
    height: u32,
    change_thr: f32,
    blur_sigma: f32,
    feather_px: f32,
    shade_match: bool,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("ideogram46_snapback_ex_rgb8: dims must be non-zero".to_string());
    }
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("ideogram46_snapback_ex_rgb8: dims overflow the element budget")?;
    let expected_rgb = px_count
        .checked_mul(3)
        .ok_or("ideogram46_snapback_ex_rgb8: RGB byte size overflows the element budget")?;
    if out_rgb8.len() != expected_rgb || ref_rgb8.len() != expected_rgb {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: out/ref len ({}/{}) must equal width*height*3 = {}",
            out_rgb8.len(),
            ref_rgb8.len(),
            expected_rgb
        ));
    }
    if let Some(m) = mask_u8
        && m.len() != px_count
    {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: mask_u8 len {} must equal width*height = {}",
            m.len(),
            px_count
        ));
    }
    if let Some(cr) = change_ref_rgb8
        && cr.len() != expected_rgb
    {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: change_ref_rgb8 len {} must equal width*height*3 = {}",
            cr.len(),
            expected_rgb
        ));
    }
    if !change_thr.is_finite() || !(0.0..=255.0).contains(&change_thr) {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: change_thr={change_thr} must be finite and within [0, 255]"
        ));
    }
    if !blur_sigma.is_finite() || blur_sigma < 0.0 {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: blur_sigma={blur_sigma} must be finite and >= 0"
        ));
    }
    if !feather_px.is_finite() || feather_px < 0.0 {
        return Err(format!(
            "ideogram46_snapback_ex_rgb8: feather_px={feather_px} must be finite and >= 0"
        ));
    }

    let syms = engine
        .ideogram46()
        .map_err(|e| format!("ideogram46 symbols unavailable: {e}"))?;
    let snapback_ex = syms
        .snapback_ex_rgb8
        .ok_or_else(|| "fdit_ideogram46_snapback_ex_rgb8 symbol unavailable".to_string())?;

    let mut dst = vec![0u8; expected_rgb];
    // SAFETY: slice lengths and scalar bounds are validated above.
    let rc = unsafe {
        snapback_ex(
            out_rgb8.as_ptr(),
            ref_rgb8.as_ptr(),
            mask_u8.map_or(std::ptr::null(), <[u8]>::as_ptr),
            change_ref_rgb8.map_or(std::ptr::null(), <[u8]>::as_ptr),
            width as i32,
            height as i32,
            change_thr,
            blur_sigma,
            feather_px,
            i32::from(shade_match),
            dst.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(rc_msg("fdit_ideogram46_snapback_ex_rgb8", rc));
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tap_layers_match_contract() {
        assert_eq!(IDEGRAM46_TAP_LAYERS.len(), 13);
        assert_eq!(IDEGRAM46_LLM_FEATURE_DIM, 53248);
        for &l in IDEGRAM46_TAP_LAYERS.iter() {
            assert!((0..=35).contains(&l));
        }
    }

    #[test]
    fn validate_args_rejects_bad_dims_steps_and_paths() {
        let paths = Ideogram46ModelPaths {
            dit: std::path::PathBuf::from("/nonexistent/ido46_dit.safetensors"),
            te: std::path::PathBuf::from("/nonexistent/qwen3vl_te.safetensors"),
            vae: std::path::PathBuf::from("/nonexistent/ido46_vae.safetensors"),
            tokenizer_dir: std::path::PathBuf::from("/nonexistent/tokenizer"),
        };
        assert!(validate_args(255, 1024, 12, &paths).is_err()); // below minimum dim
        assert!(validate_args(1024, 255, 12, &paths).is_err()); // below minimum dim (other axis)
        assert!(validate_args(1032, 1024, 12, &paths).is_err()); // not a multiple of 16
        assert!(validate_args(1024, 1024, 0, &paths).is_err()); // steps < 1
        assert!(validate_args(1024, 1024, 101, &paths).is_err()); // steps > 100
        let err = validate_args(1024, 1024, 12, &paths).unwrap_err();
        assert!(err.contains("does not exist"), "got: {err}");
    }

    #[test]
    fn snapback_validates_lengths_and_params_upfront() {
        let engine = DynamicEngine::offline("w33d-unit");
        let px = vec![7u8; 16 * 16 * 3];
        let err =
            ideogram46_snapback_rgb8(&engine, &px, &px, 0, 16, 0.1, 1.0, 2.0, false).unwrap_err();
        assert!(err.contains("non-zero"), "got: {err}");
        let err = ideogram46_snapback_rgb8(&engine, &px, &px[..10], 16, 16, 0.1, 1.0, 2.0, false)
            .unwrap_err();
        assert!(err.contains("expected width*height*3"), "got: {err}");
        let err = ideogram46_snapback_rgb8(&engine, &px, &px, 16, 16, f32::NAN, 1.0, 2.0, false)
            .unwrap_err();
        assert!(err.contains("change_thr"), "got: {err}");
        let err =
            ideogram46_snapback_rgb8(&engine, &px, &px, 16, 16, 0.1, -1.0, 2.0, false).unwrap_err();
        assert!(err.contains("blur_sigma"), "got: {err}");
        let err =
            ideogram46_snapback_rgb8(&engine, &px, &px, 16, 16, 0.1, 1.0, f32::INFINITY, false)
                .unwrap_err();
        assert!(err.contains("feather_px"), "got: {err}");
    }

    #[test]
    fn pipeline_offline_engine_fails_gracefully_after_validation() {
        let engine = DynamicEngine::offline("w33d-unit");
        let dir = std::env::temp_dir();
        let paths = Ideogram46ModelPaths {
            dit: dir.join("nope_dit.safetensors"),
            te: dir.join("nope_te.safetensors"),
            vae: dir.join("nope_vae.safetensors"),
            tokenizer_dir: dir.join("nope_tok"),
        };
        // Bad args error BEFORE any engine acquisition (works on a purely offline host).
        let err =
            run_ideogram46_pipeline_rgb_f32(&engine, &paths, 255, 1024, 12, 7, "hi").unwrap_err();
        assert!(err.contains("at least"), "got: {err}");
    }
}
