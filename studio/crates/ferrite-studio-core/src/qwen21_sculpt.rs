//! Wave FD-W24b — safe, RAII-guarded, 100% zero-Python Rust wrappers over the three
//! newly-landed pure-C++/pure-CUDA engines:
//!
//! * [`Qwen21Tokenizer`] — FD-Q21-W5d byte-level BPE tokenizer + Qwen-Image-2.1 chat-template /
//!   vision-span packer (`fdit_qwen21_tokenizer_*`, pure C++).
//! * [`OpticalSculptPreset`] + [`apply_optical_sculpt_rgb_f32`] — FD-W24a/FD-W24 V7 zero-silhouette-
//!   mask optical 3D sculpt (`fdit_optical_sculpt_*`, pure CUDA device-resident RGB).
//! * [`run_qwen21_pipeline_rgb_f32`] — FD-Q21-W5b/W5c end-to-end Qwen-Image-2.1 + FunControlNet
//!   pipeline orchestrator (`fdit_qwen21_pipeline_run_with_ctrl_f32`, pure CUDA).
//!
//! Every wrapper reuses the EXACT existing [`crate::ffi::DynamicEngine`] symbol resolution and the
//! [`crate::cuda_rt`] RAII [`DeviceBuf`] allocations: zero host/device leaks on every path
//! (normal, error, and cancel alike), zero Python, zero `unsafe` leakage past this module's
//! private FFI boundary. All public entry points validate arguments UP FRONT (before any engine /
//! CUDA acquisition) and return clean `Result<_, String>` errors — they never panic on bad input.

use std::ffi::CString;
use std::path::Path;

use crate::cuda_rt::{DeviceBuf, global_cuda_runtime};
use crate::ffi::{
    DynamicEngine, FDIT_Q21_TOK_ERR_ARG, FDIT_Q21_TOK_ERR_FORMAT, FDIT_Q21_TOK_ERR_IO,
    FDIT_Q21_TOK_ERR_OOM, FDIT_Q21_TOK_ERR_OVERFLOW, FDIT_Q21_TOK_OK, FDIT_QWEN21_PIPE_ERR_ARG,
    FDIT_QWEN21_PIPE_ERR_CUDA, FDIT_QWEN21_PIPE_ERR_FORMAT, FDIT_QWEN21_PIPE_ERR_IO,
    FDIT_QWEN21_PIPE_ERR_OOM, FDIT_QWEN21_PIPE_INTERNAL, FDIT_QWEN21_PIPE_OK,
    FditOpticalSculptConfig, FditQwen21BatchItem, FditQwen21PipelineConfig,
    FditQwen21PipelineControlInput, FditQwen21PipelinePaths, FditQwen21PipelineRefImage,
    FditQwen21Tokenizer,
};

/// Maximum reference images accepted by `fdit_qwen21_tokenizer_encode_qwen21_prompt`
/// (mirrors the C-side `num_refs <= 16` contract).
pub const QWEN21_MAX_REFS: usize = 16;

/// Maximum reference images accepted by the E2E pipeline itself (`num_refs <= 4`, enforced by
/// `fdit_qwen21_pipeline.cu` before any file I/O / CUDA work). The tokenizer accepts up to 16,
/// but the pipeline orchestrator only stages 0..4 edit references.
const QWEN21_PIPELINE_MAX_REFS: usize = 4;

/// Upper bound on a single vision-grid dimension accepted by the tokenizer/CUDA stack (8192 px).
const VISION_GRID_MAX_DIM: i32 = 8192;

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

/// Human-readable message for `fdit_qwen21_tokenizer_*` return codes.
fn tok_rc_msg(func: &str, rc: i32) -> String {
    let meaning = match rc {
        FDIT_Q21_TOK_OK => "ok",
        FDIT_Q21_TOK_ERR_ARG => "invalid argument (NULL pointer / out-of-range)",
        FDIT_Q21_TOK_ERR_IO => "vocab.json / merges.txt missing or unreadable",
        FDIT_Q21_TOK_ERR_FORMAT => "malformed JSON / merges / token stream",
        FDIT_Q21_TOK_ERR_OVERFLOW => "out_ids buffer smaller than required length (overflow)",
        FDIT_Q21_TOK_ERR_OOM => "host allocation failure",
        _ => "unknown tokenizer error",
    };
    format!("{func} failed (rc={rc}): {meaning}")
}

/// Human-readable message for `fdit_qwen21_pipeline_*` return codes.
fn pipe_rc_msg(rc: i32) -> String {
    let meaning = match rc {
        FDIT_QWEN21_PIPE_OK => "ok",
        FDIT_QWEN21_PIPE_ERR_ARG => "invalid argument / out-of-range config field",
        FDIT_QWEN21_PIPE_ERR_IO => "safetensors file missing or unreadable",
        FDIT_QWEN21_PIPE_ERR_FORMAT => "header parse failure / malformed tensor keys",
        FDIT_QWEN21_PIPE_ERR_CUDA => "CUDA driver / kernel / copy failure",
        FDIT_QWEN21_PIPE_ERR_OOM => "device allocation failure (OOM)",
        FDIT_QWEN21_PIPE_INTERNAL => "inconsistent internal state",
        _ => "unknown pipeline error",
    };
    format!("fdit_qwen21_pipeline_run_with_ctrl_f32 failed (rc={rc}): {meaning}")
}

// ---------------------------------------------------------------------------
// 1. Qwen21Tokenizer<'a> — RAII handle with Drop (zero leaks)
// ---------------------------------------------------------------------------

/// RAII handle over the pure-C++ FD-Q21-W5d byte-level BPE tokenizer + Qwen-Image-2.1 chat-template
/// packer. [`Drop`] calls `fdit_qwen21_tokenizer_free` unconditionally — zero leaks on every path.
pub struct Qwen21Tokenizer<'a> {
    syms: &'a crate::ffi::Qwen21TokenizerSymbols,
    raw: *mut FditQwen21Tokenizer,
}

impl<'a> Qwen21Tokenizer<'a> {
    /// Load `vocab.json` + `merges.txt` (+ optional `tokenizer_config.json`) from `tokenizer_dir`.
    /// Validates the UTF-8/CString path and rejects NULL handles / negative return codes cleanly.
    pub fn load(engine: &'a DynamicEngine, tokenizer_dir: &Path) -> Result<Self, String> {
        let syms = engine
            .qwen21_tokenizer()
            .map_err(|e| format!("qwen21 tokenizer symbols unavailable: {e}"))?;
        let dir_cstr = path_to_cstr(tokenizer_dir)?;

        let mut out: *mut FditQwen21Tokenizer = std::ptr::null_mut();
        // SAFETY: `dir_cstr` is a live NUL-terminated C string; `out` is a valid out-param; the
        // C side writes nothing on failure and never leaks a partial handle (documented contract).
        let rc = unsafe { (syms.tokenizer_load)(dir_cstr.as_ptr(), &mut out) };
        if rc != FDIT_Q21_TOK_OK || out.is_null() {
            return Err(tok_rc_msg("fdit_qwen21_tokenizer_load", rc));
        }
        Ok(Self { syms, raw: out })
    }

    /// Exact W4 vision-grid sizing for `(img_w, img_h)`: returns `(grid_w, grid_h)` — each axis is
    /// the input resized to the nearest multiple of 32 (floor 32, round-half-up), then divided by
    /// the 2x2 spatial-merge factor. Rejects dims <= 0 or > 8192 upfront.
    pub fn compute_vision_grid(&self, img_w: i32, img_h: i32) -> Result<(i32, i32), String> {
        if img_w <= 0 || img_h <= 0 || img_w > VISION_GRID_MAX_DIM || img_h > VISION_GRID_MAX_DIM {
            return Err(format!(
                "compute_vision_grid: dims {img_w}x{img_h} must be in [1, {VISION_GRID_MAX_DIM}]"
            ));
        }
        let mut merged_h: i32 = 0;
        let mut merged_w: i32 = 0;
        // SAFETY: both out-params are live stack integers; `self.raw` is a live tokenizer handle.
        let rc = unsafe {
            (self.syms.tokenizer_compute_vision_grid)(img_w, img_h, &mut merged_h, &mut merged_w)
        };
        if rc != FDIT_Q21_TOK_OK {
            return Err(tok_rc_msg("fdit_qwen21_tokenizer_compute_vision_grid", rc));
        }
        Ok((merged_w, merged_h))
    }

    /// Encode raw UTF-8 text with byte-level BPE (special tokens recognized literally). Uses the
    /// documented query-then-fill contract: first call with `(null_mut(), 0)` to obtain the exact
    /// `out_len`, then allocate and fill. Zero-length results yield an empty `Vec`.
    pub fn encode_raw(&self, utf8_text: &str) -> Result<Vec<i32>, String> {
        let text = CString::new(utf8_text)
            .map_err(|_| "encode_raw: text contains an interior NUL byte".to_string())?;

        let mut out_len: i32 = 0;
        // SAFETY: query mode — `out_ids == null_mut()` && `max_out_ids == 0` per the C contract;
        // only `out_len` is written. `self.raw` and `text` are live.
        let rc = unsafe {
            (self.syms.tokenizer_encode_raw)(
                self.raw,
                text.as_ptr(),
                std::ptr::null_mut(),
                0,
                &mut out_len,
            )
        };
        if rc != FDIT_Q21_TOK_OK {
            return Err(tok_rc_msg("fdit_qwen21_tokenizer_encode_raw(query)", rc));
        }
        if out_len < 0 {
            return Err(format!(
                "encode_raw: C ABI returned negative length {out_len}"
            ));
        }
        if out_len == 0 {
            return Ok(Vec::new());
        }

        let mut ids = vec![0i32; out_len as usize];
        // SAFETY: `ids` holds exactly `out_len` elements as promised by the query call above; the
        // overflow contract guarantees no write past `max_out_ids`.
        let rc = unsafe {
            (self.syms.tokenizer_encode_raw)(
                self.raw,
                text.as_ptr(),
                ids.as_mut_ptr(),
                out_len,
                &mut out_len,
            )
        };
        if rc != FDIT_Q21_TOK_OK {
            return Err(tok_rc_msg("fdit_qwen21_tokenizer_encode_raw(fill)", rc));
        }
        Ok(ids)
    }

    /// Format the EXACT Qwen-Image-2.1 chat template and emit ready-to-run token IDs. Rejects more
    /// than [`QWEN21_MAX_REFS`] references or non-positive / oversized reference dimensions upfront,
    /// then applies the same query-then-fill contract as [`Self::encode_raw`].
    pub fn encode_qwen21_prompt(
        &self,
        user_prompt_utf8: &str,
        ref_sizes: &[(i32, i32)],
    ) -> Result<Vec<i32>, String> {
        if ref_sizes.len() > QWEN21_MAX_REFS {
            return Err(format!(
                "encode_qwen21_prompt: {} refs exceeds the maximum of {QWEN21_MAX_REFS}",
                ref_sizes.len()
            ));
        }
        for &(w, h) in ref_sizes {
            if w <= 0 || h <= 0 || w > VISION_GRID_MAX_DIM || h > VISION_GRID_MAX_DIM {
                return Err(format!(
                    "encode_qwen21_prompt: ref dims {w}x{h} must be in [1, {VISION_GRID_MAX_DIM}]"
                ));
            }
        }

        let prompt = CString::new(user_prompt_utf8).map_err(|_| {
            "encode_qwen21_prompt: prompt contains an interior NUL byte".to_string()
        })?;
        let widths: Vec<i32> = ref_sizes.iter().map(|&(w, _)| w).collect();
        let heights: Vec<i32> = ref_sizes.iter().map(|&(_, h)| h).collect();

        let mut out_len: i32 = 0;
        // SAFETY: query mode per the C contract (`out_ids == null_mut()`, `max_out_ids == 0`); the
        // ref arrays are either NULL+0 (empty) or live parallel slices of validated dims.
        let rc = unsafe {
            (self.syms.tokenizer_encode_qwen21_prompt)(
                self.raw,
                prompt.as_ptr(),
                if widths.is_empty() {
                    std::ptr::null()
                } else {
                    widths.as_ptr()
                },
                if heights.is_empty() {
                    std::ptr::null()
                } else {
                    heights.as_ptr()
                },
                widths.len() as i32,
                std::ptr::null_mut(),
                0,
                &mut out_len,
            )
        };
        if rc != FDIT_Q21_TOK_OK {
            return Err(tok_rc_msg(
                "fdit_qwen21_tokenizer_encode_qwen21_prompt(query)",
                rc,
            ));
        }
        if out_len < 0 {
            return Err(format!(
                "encode_qwen21_prompt: C ABI returned negative length {out_len}"
            ));
        }
        if out_len == 0 {
            return Ok(Vec::new());
        }

        let mut ids = vec![0i32; out_len as usize];
        // SAFETY: identical to the query call except `ids` now holds exactly `out_len` slots.
        let rc = unsafe {
            (self.syms.tokenizer_encode_qwen21_prompt)(
                self.raw,
                prompt.as_ptr(),
                if widths.is_empty() {
                    std::ptr::null()
                } else {
                    widths.as_ptr()
                },
                if heights.is_empty() {
                    std::ptr::null()
                } else {
                    heights.as_ptr()
                },
                widths.len() as i32,
                ids.as_mut_ptr(),
                out_len,
                &mut out_len,
            )
        };
        if rc != FDIT_Q21_TOK_OK {
            return Err(tok_rc_msg(
                "fdit_qwen21_tokenizer_encode_qwen21_prompt(fill)",
                rc,
            ));
        }
        Ok(ids)
    }

    /// Borrow the raw (opaque) C handle — advanced callers only; ownership stays with this guard.
    pub fn raw_handle(&self) -> *mut FditQwen21Tokenizer {
        self.raw
    }
}

impl Drop for Qwen21Tokenizer<'_> {
    fn drop(&mut self) {
        // SAFETY: `raw` was produced by `tokenizer_load` and has not been freed yet; the C-side
        // free is NULL-safe and idempotent per its documented contract. Unconditional => zero leaks.
        unsafe { (self.syms.tokenizer_free)(self.raw) };
    }
}

// ---------------------------------------------------------------------------
// 2. OpticalSculptPreset & apply_optical_sculpt_rgb_f32 (FD-W24a V7 sculpt)
// ---------------------------------------------------------------------------

/// Editorial optical-sculpt presets layered on top of `fdit_optical_sculpt_default_config`. Every
/// parameter set is strictly inside `fd_os_validate_cfg`'s closed ranges (see `fdit_optical_sculpt.cu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpticalSculptPreset {
    /// Exact 0-ULP passthrough (`opacity = 0.0`): defaults preserved, kernel never touches pixels.
    Off,
    /// Gentle D2 editorial grade: mild vignette + soft midtone lift + restrained relief.
    D2Editorial,
    /// Dramatic D3 grade: deep vignette + stronger midtone/relief + wider guided radius.
    D3Dramatic,
}

/// Exact CPU mirror of `fdit_optical_sculpt_default_config` (fdit_optical_sculpt.cu), used when the
/// shared library is absent so preset construction stays deterministic and testable offline.
const SCULPT_DEFAULT_MIRROR: FditOpticalSculptConfig = FditOpticalSculptConfig {
    vignette_ev: -0.22,
    vignette_cx: 0.5,
    vignette_cy: 0.45,
    vignette_sigma: 0.70,
    global_mid_ev: 0.032,
    k_toe: 0.11,
    relief_strength: 1.15,
    guided_eps: 0.0028,
    var_edge_lo: 0.0014,
    var_edge_hi: 0.0060,
    l_knee: 0.775,
    l_max: 0.966,
    opacity: 1.0,
    guided_radius: 16,
    input_is_linear: 0,
    reserved0: 0,
};

/// Rust mirror of `fd_os_validate_cfg` (fdit_optical_sculpt.cu): every documented closed range plus
/// the finite gates and the two ordering guards (`var_edge_lo < var_edge_hi`, `l_knee < l_max`).
fn validate_sculpt_cfg(cfg: &FditOpticalSculptConfig) -> Result<(), String> {
    let ranges: [(&str, f32, f32, f32); 13] = [
        ("vignette_ev", cfg.vignette_ev, -1.5, 0.0),
        ("vignette_cx", cfg.vignette_cx, 0.0, 1.0),
        ("vignette_cy", cfg.vignette_cy, 0.0, 1.0),
        ("vignette_sigma", cfg.vignette_sigma, 0.30, 1.50),
        ("global_mid_ev", cfg.global_mid_ev, -0.30, 0.30),
        ("k_toe", cfg.k_toe, 0.0, 0.30),
        ("relief_strength", cfg.relief_strength, 0.0, 2.0),
        ("guided_eps", cfg.guided_eps, 1e-4, 0.05),
        ("var_edge_lo", cfg.var_edge_lo, 1e-4, 0.02),
        ("var_edge_hi", cfg.var_edge_hi, 5e-4, 0.05),
        ("l_knee", cfg.l_knee, 0.55, 0.90),
        ("l_max", cfg.l_max, 0.85, 0.995),
        ("opacity", cfg.opacity, 0.0, 1.0),
    ];
    for (name, v, lo, hi) in ranges {
        if !v.is_finite() || v < lo || v > hi {
            return Err(format!(
                "optical sculpt config: {name}={v} outside [{lo}, {hi}]"
            ));
        }
    }
    if !(4..=32).contains(&cfg.guided_radius) {
        return Err(format!(
            "optical sculpt config: guided_radius={} outside [4, 32]",
            cfg.guided_radius
        ));
    }
    if cfg.input_is_linear != 0 && cfg.input_is_linear != 1 {
        return Err(format!(
            "optical sculpt config: input_is_linear={} must be 0 or 1",
            cfg.input_is_linear
        ));
    }
    if cfg.reserved0 != 0 {
        return Err("optical sculpt config: reserved0 must be 0".to_string());
    }
    // All floats above passed the finite gates, so plain total-order comparisons are exact here.
    if cfg.var_edge_lo >= cfg.var_edge_hi {
        return Err(format!(
            "optical sculpt config: var_edge_lo={} must be strictly below var_edge_hi={}",
            cfg.var_edge_lo, cfg.var_edge_hi
        ));
    }
    if cfg.l_knee >= cfg.l_max {
        return Err(format!(
            "optical sculpt config: l_knee={} must be strictly below l_max={}",
            cfg.l_knee, cfg.l_max
        ));
    }
    Ok(())
}

/// Seed defaults from the live `fdit_optical_sculpt_default_config` ABI when the engine exposes it,
/// otherwise fall back to the exact CPU mirror above (same pattern as the other `*_default_config`
/// resolvers in [`crate::ffi`]).
fn seed_sculpt_defaults(engine: &DynamicEngine) -> FditOpticalSculptConfig {
    let mut cfg = SCULPT_DEFAULT_MIRROR;
    if let Ok(syms) = engine.photo_color_optics() {
        // SAFETY: `default_config` fills every field of a valid out-param; NULL is never passed.
        unsafe { (syms.optical_sculpt_default_config)(&mut cfg) };
    }
    cfg
}

/// Build a calibrated [`FditOpticalSculptConfig`] for `preset`: defaults seeded from the C ABI (or
/// the exact CPU mirror offline), then D2/D3 overrides applied strictly inside `fd_os_validate_cfg`'s
/// bounds. `opacity` must be finite and within `[0.0, 1.0]`; `input_is_linear` maps to the C flag.
pub fn optical_sculpt_config_for_preset(
    engine: &DynamicEngine,
    preset: OpticalSculptPreset,
    opacity: f32,
    input_is_linear: bool,
) -> Result<FditOpticalSculptConfig, String> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!(
            "optical sculpt opacity {opacity} must be finite and within [0.0, 1.0]"
        ));
    }

    let mut cfg = seed_sculpt_defaults(engine);
    match preset {
        OpticalSculptPreset::Off => {
            // Exact passthrough: keep documented defaults but force zero opacity so the kernel's
            // bitwise-copy fast path engages (never touches the sculpt pipeline).
            cfg.opacity = 0.0;
        }
        OpticalSculptPreset::D2Editorial => {
            cfg.vignette_ev = -0.18;
            cfg.global_mid_ev = 0.05;
            cfg.k_toe = 0.13;
            cfg.relief_strength = 0.9;
            cfg.var_edge_lo = 0.0016;
            cfg.var_edge_hi = 0.0075;
            cfg.l_knee = 0.76;
            cfg.l_max = 0.962;
            cfg.guided_radius = 16;
        }
        OpticalSculptPreset::D3Dramatic => {
            cfg.vignette_ev = -0.45;
            cfg.global_mid_ev = 0.08;
            cfg.k_toe = 0.18;
            cfg.relief_strength = 1.6;
            cfg.var_edge_lo = 0.002;
            cfg.var_edge_hi = 0.012;
            cfg.l_knee = 0.72;
            cfg.l_max = 0.985;
            cfg.guided_radius = 24;
        }
    }
    // Off is an exact passthrough regardless of the requested opacity; other presets honor it.
    cfg.opacity = if preset == OpticalSculptPreset::Off {
        0.0
    } else {
        opacity
    };
    cfg.input_is_linear = i32::from(input_is_linear);
    cfg.reserved0 = 0;

    validate_sculpt_cfg(&cfg)?;
    Ok(cfg)
}

/// Run the V7 zero-silhouette-mask optical 3D sculpt over a host `[H, W, 3]` f32 RGB image and
/// download the sculped result back to host. Validates slice lengths upfront, stages HtoD through
/// RAII [`DeviceBuf`] allocations (zero VRAM leak on error!), invokes `fdit_optical_sculpt_apply_rgb_f32`,
/// synchronizes BEFORE any device free, and returns `[H, W, 3]` f32. `face_dodge_opt` is an optional
/// `[H, W]` interior-only face-highlight EV plane (`None` == absent). Requires a live CUDA runtime.
pub fn apply_optical_sculpt_rgb_f32(
    engine: &DynamicEngine,
    src_rgb_hwc: &[f32],
    width: u32,
    height: u32,
    cfg: &FditOpticalSculptConfig,
    face_dodge_opt: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    if width == 0 || height == 0 {
        return Err(format!(
            "optical sculpt: dims {width}x{height} must both be > 0"
        ));
    }
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err("optical sculpt: dims exceed the i32 C ABI limit".to_string());
    }
    let px = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or("optical sculpt: width * height overflows")?;
    let rgb_elems = px
        .checked_mul(3)
        .ok_or("optical sculpt: pixel count overflows the element budget")?;
    let rgb_bytes = px
        .checked_mul(12) // 3 channels * sizeof(f32) == 4 bytes each (explicit product)
        .and_then(|b| usize::try_from(b).ok())
        .ok_or("optical sculpt: image too large for this address space")?;
    if src_rgb_hwc.len() as u64 != rgb_elems {
        return Err(format!(
            "optical sculpt: src_rgb_hwc.len()={} but width*height*3={}",
            src_rgb_hwc.len(),
            rgb_elems
        ));
    }
    let dodge_bytes = match face_dodge_opt {
        Some(dodge) => {
            if dodge.len() as u64 != px {
                return Err(format!(
                    "optical sculpt: face_dodge_opt.len()={} but width*height={}",
                    dodge.len(),
                    px
                ));
            }
            Some(
                px.checked_mul(4)
                    .and_then(|b| usize::try_from(b).ok())
                    .ok_or("optical sculpt: dodge plane too large for this address space")?,
            )
        }
        None => None,
    };

    validate_sculpt_cfg(cfg)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("optical sculpt symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for optical sculpt")?;

    // ---- HtoD staging via RAII device buffers (dropped exactly once on every path) ----
    let mut d_src = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("optical sculpt: src allocation failed: {e}"))?;
    d_src
        .copy_from_host(unsafe { f32_slice_as_u8(src_rgb_hwc) })
        .map_err(|e| format!("optical sculpt: src HtoD copy failed: {e}"))?;

    let d_dodge = match (face_dodge_opt, dodge_bytes) {
        (Some(dodge), Some(bytes)) => {
            let mut buf = DeviceBuf::alloc(rt.clone(), bytes)
                .map_err(|e| format!("optical sculpt: dodge allocation failed: {e}"))?;
            buf.copy_from_host(unsafe { f32_slice_as_u8(dodge) })
                .map_err(|e| format!("optical sculpt: dodge HtoD copy failed: {e}"))?;
            Some(buf)
        }
        _ => None,
    };

    let mut d_dst = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("optical sculpt: dst allocation failed: {e}"))?;

    // SAFETY: all three pointers are live device allocations of the validated sizes; cfg is a live
    // validated stack struct; NULL stream == default stream (documented as permitted). The kernel is
    // launched asynchronously, so we synchronize BELOW before inspecting rc or letting any buffer drop.
    let rc = unsafe {
        (syms.optical_sculpt_apply_rgb_f32)(
            d_src.as_ptr() as *const f32,
            d_dodge
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
            d_dst.as_mut_ptr() as *mut f32,
            width as i32,
            height as i32,
            cfg,
            std::ptr::null_mut(),
        )
    };
    // Synchronize BEFORE any error branch / buffer drop so the free can never race in-flight work.
    rt.device_synchronize()
        .map_err(|e| format!("optical sculpt: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(format!(
            "fdit_optical_sculpt_apply_rgb_f32 failed (rc={rc}): {}",
            match rc {
                -1 => "NULL required argument",
                -2 => "invalid config / dims / buffer overlap",
                -3 => "CUDA copy or kernel failure",
                _ => "unknown error",
            }
        ));
    }

    // ---- D2H download straight into the returned Vec<f32> ----
    let n_elems = rgb_bytes / 4;
    let mut out = vec![0.0f32; n_elems];
    d_dst
        .copy_to_host(unsafe { f32_slice_as_u8_mut(&mut out) })
        .map_err(|e| format!("optical sculpt: dst D2H copy failed: {e}"))?;
    Ok(out)
}

/// Reinterpret an f32 slice as bytes for [`DeviceBuf`] transfers. f32 and u8 have identical layout,
/// size, and alignment requirements here — the same pattern used across `pipeline.rs`.
///
/// # Safety
/// Caller guarantees `bytes.len() == elems.len() * 4` (enforced by every call site above).
unsafe fn f32_slice_as_u8(elems: &[f32]) -> &[u8] {
    // SAFETY: caller contract above — byte length is exactly `elems.len() * 4`.
    unsafe { std::slice::from_raw_parts(elems.as_ptr() as *const u8, elems.len() * 4) }
}

/// Mutable counterpart of [`f32_slice_as_u8`]. Same safety contract.
unsafe fn f32_slice_as_u8_mut(elems: &mut [f32]) -> &mut [u8] {
    // SAFETY: caller contract above — byte length is exactly `elems.len() * 4`.
    unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr() as *mut u8, elems.len() * 4) }
}

// ---------------------------------------------------------------------------
// 3. Qwen21RunRequest & run_qwen21_pipeline_rgb_f32 (FD-Q21-W5b/W5c E2E pipeline)
// ---------------------------------------------------------------------------

/// Owned checkpoint locations for the end-to-end Qwen-Image-2.1 pipeline. `dit` / `te` / `vae` /
/// `tokenizer_dir` are required; `lora` and `fun_ctrl` are optional (NULL == absent on the C side).
#[derive(Debug, Clone)]
pub struct Qwen21ModelPaths {
    pub dit: std::path::PathBuf,
    pub te: std::path::PathBuf,
    pub vae: std::path::PathBuf,
    pub lora: Option<std::path::PathBuf>,
    pub fun_ctrl: Option<std::path::PathBuf>,
    pub tokenizer_dir: std::path::PathBuf,
}

/// One edit reference image: `[H, W, 3]` f32 RGB in `[0, 1]`, host-resident (`is_device = 0` is set
/// by the wrapper — the pipeline stages it HtoD itself with sizeof-multiplied byte counts).
#[derive(Debug, Clone, Copy)]
pub struct Qwen21RefImage<'a> {
    pub rgb_hwc_f32: &'a [f32],
    pub width: u32,
    pub height: u32,
}

/// Optional live FunControlNet inpaint/control conditioning at OUTPUT pixel resolution. Inpaint src
/// and mask must BOTH be present if either is; `control_rgb_opt` alone is also a valid control input.
#[derive(Debug, Clone, Copy)]
pub struct Qwen21ControlInput<'a> {
    pub inpaint_src_rgb_opt: Option<&'a [f32]>,
    pub inpaint_mask_hw_opt: Option<&'a [f32]>,
    pub control_rgb_opt: Option<&'a [f32]>,
    pub start_percent: f32,
    pub end_percent: f32,
}

/// Full pipeline configuration mirroring `FditQwen21PipelineConfig` (validated field-by-field below).
#[derive(Debug, Clone, Copy)]
pub struct Qwen21RunParams {
    pub width: u32,
    pub height: u32,
    pub num_steps: i32,
    pub out_channels: i32,  // {3 = RGB, 4 = RGBA}
    pub cfg_scale: f32,     // [1.0, 10.0]; 1.0 skips the uncond forward pass entirely
    pub shift: f32,         // FlowMatch shift (> 0, finite)
    pub lora_strength: f32, // [-2.0, 2.0] (used iff paths.lora is Some)
    pub ctrl_strength: f32, // [0.0, 2.0] (used iff paths.fun_ctrl is Some)
    pub seed: u64,
    pub use_prefix_cache: bool,
    pub vae_tile_size_px: u32, // 0 == untiled; > 0 must be a multiple of 16
    pub is_turbo: bool,
}

/// Validate `params` against the documented `fdit_qwen21_pipeline.h` config contract.
fn validate_run_params(params: &Qwen21RunParams) -> Result<(), String> {
    if params.width == 0
        || params.height == 0
        || !params.width.is_multiple_of(16)
        || !params.height.is_multiple_of(16)
    {
        return Err(format!(
            "pipeline dims {}x{} must be non-zero multiples of 16",
            params.width, params.height
        ));
    }
    // Guard BEFORE any `as i32` conversion into the C ABI config struct.
    if params.width > i32::MAX as u32 || params.height > i32::MAX as u32 {
        return Err("pipeline dims exceed the i32 C ABI limit".to_string());
    }
    if !(1..=100).contains(&params.num_steps) {
        return Err(format!(
            "num_steps={} must be within [1, 100]",
            params.num_steps
        ));
    }
    if params.out_channels != 3 && params.out_channels != 4 {
        return Err(format!(
            "out_channels={} must be 3 (RGB) or 4 (RGBA)",
            params.out_channels
        ));
    }
    if !params.cfg_scale.is_finite() || !(1.0..=10.0).contains(&params.cfg_scale) {
        return Err(format!(
            "cfg_scale={} must be finite and within [1.0, 10.0]",
            params.cfg_scale
        ));
    }
    if !params.shift.is_finite() || params.shift <= 0.0 {
        return Err(format!("shift={} must be finite and > 0", params.shift));
    }
    if !params.lora_strength.is_finite() || !(-2.0..=2.0).contains(&params.lora_strength) {
        return Err(format!(
            "lora_strength={} must be finite and within [-2.0, 2.0]",
            params.lora_strength
        ));
    }
    if !params.ctrl_strength.is_finite() || !(0.0..=2.0).contains(&params.ctrl_strength) {
        return Err(format!(
            "ctrl_strength={} must be finite and within [0.0, 2.0]",
            params.ctrl_strength
        ));
    }
    if params.vae_tile_size_px > i32::MAX as u32 {
        return Err("vae_tile_size_px exceeds the i32 C ABI limit".to_string());
    }
    if params.vae_tile_size_px != 0 && !params.vae_tile_size_px.is_multiple_of(16) {
        return Err(format!(
            "vae_tile_size_px={} must be 0 (untiled) or a multiple of 16",
            params.vae_tile_size_px
        ));
    }
    Ok(())
}

/// Validate the optional FunControlNet input against the output-resolution slice contracts and the
/// "at least one conditioning source" rule from `fdit_qwen21_pipeline.h`.
fn validate_control_input(
    ctrl: &Qwen21ControlInput<'_>,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let px = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or("control input: width * height overflows")?;
    let rgb_elems = px
        .checked_mul(3)
        .ok_or("control input: pixel count overflows the element budget")?;

    match (ctrl.inpaint_src_rgb_opt, ctrl.inpaint_mask_hw_opt) {
        (Some(_), None) | (None, Some(_)) => {
            return Err(
                "control input: inpaint src and mask must BOTH be present if either is".into(),
            );
        }
        (Some(src), Some(mask)) => {
            if src.len() as u64 != rgb_elems {
                return Err(format!(
                    "control input: inpaint src len {} but expected {}",
                    src.len(),
                    rgb_elems
                ));
            }
            if mask.len() as u64 != px {
                return Err(format!(
                    "control input: inpaint mask len {} but expected {}",
                    mask.len(),
                    px
                ));
            }
        }
        (None, None) => {}
    }
    if let Some(ctrl_rgb) = ctrl.control_rgb_opt.filter(|c| c.len() as u64 != rgb_elems) {
        return Err(format!(
            "control input: control rgb len {} but expected {}",
            ctrl_rgb.len(),
            rgb_elems
        ));
    }
    if ctrl.inpaint_src_rgb_opt.is_none() && ctrl.control_rgb_opt.is_none() {
        return Err(
            "control input: at least one of (inpaint src + mask) or control rgb must be supplied"
                .into(),
        );
    }
    for (name, v) in [
        ("start_percent", ctrl.start_percent),
        ("end_percent", ctrl.end_percent),
    ] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "control input: {name}={v} must be finite and within [0.0, 1.0]"
            ));
        }
    }
    if ctrl.start_percent > ctrl.end_percent {
        return Err(format!(
            "control input: start_percent={} must not exceed end_percent={}",
            ctrl.start_percent, ctrl.end_percent
        ));
    }
    Ok(())
}

/// Run the full zero-Python Qwen-Image-2.1 E2E pipeline (+ optional FunControlNet residual injection)
/// over host f32 data and download the `[H, W, out_channels]` RGB(A) result to host. Every argument is
/// validated UP FRONT (dims % 16, slice lengths, CFG uncond requirement, control-input pairing); the
/// tokenizer is loaded through the RAII [`Qwen21Tokenizer`] guard; the device output buffer is an RAII
/// [`DeviceBuf`] — zero B leak on every path. Requires a live CUDA runtime and the FD-Q21 stack.
#[allow(clippy::too_many_arguments)]
pub fn run_qwen21_pipeline_rgb_f32(
    engine: &DynamicEngine,
    paths: &Qwen21ModelPaths,
    params: &Qwen21RunParams,
    prompt_utf8: &str,
    uncond_opt: Option<&str>,
    refs: &[Qwen21RefImage<'_>],
    ctrl_opt: Option<&Qwen21ControlInput<'_>>,
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation #1: run params ----
    validate_run_params(params)?;

    // ---- Upfront validation #2: refs (pipeline cap is 4, stricter than the tokenizer's 16) ----
    if refs.len() > QWEN21_PIPELINE_MAX_REFS {
        return Err(format!(
            "pipeline received {} refs; maximum is {QWEN21_PIPELINE_MAX_REFS}",
            refs.len()
        ));
    }
    for (i, r) in refs.iter().enumerate() {
        if r.width == 0
            || r.height == 0
            || !r.width.is_multiple_of(16)
            || !r.height.is_multiple_of(16)
            || r.width > i32::MAX as u32
            || r.height > i32::MAX as u32
        {
            return Err(format!(
                "ref[{i}] dims {}x{} must be non-zero multiples of 16 within the i32 ABI limit",
                r.width, r.height
            ));
        }
        let expected = u64::from(r.width)
            .checked_mul(u64::from(r.height))
            .and_then(|p| p.checked_mul(3))
            .ok_or(format!("ref[{i}] dims overflow the element budget"))?;
        if r.rgb_hwc_f32.len() as u64 != expected {
            return Err(format!(
                "ref[{i}] rgb slice len {} but expected width*height*3 = {}",
                r.rgb_hwc_f32.len(),
                expected
            ));
        }
    }

    // ---- Upfront validation #3: control input + FunControlNet wiring ----
    if let Some(ctrl) = ctrl_opt {
        validate_control_input(ctrl, params.width, params.height)?;
    }
    if ctrl_opt.is_some() && paths.fun_ctrl.is_none() {
        return Err("control input supplied but paths.fun_ctrl is absent \
             (the FunControlNet checkpoint path is required for residual injection)"
            .to_string());
    }

    // ---- Upfront validation #4: CFG uncond requirement ----
    let needs_uncond = params.cfg_scale > 1.001;
    if needs_uncond && uncond_opt.is_none() {
        return Err(format!(
            "cfg_scale={} > 1.001 requires an unconditional prompt (uncond_opt)",
            params.cfg_scale
        ));
    }

    // ---- Engine symbols + CUDA runtime (only after ALL arg validation passed) ----
    let stack = engine
        .qwen21_stack()
        .map_err(|e| format!("qwen21 pipeline symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for the qwen21 pipeline")?;

    // ---- Tokenize via the RAII tokenizer guard ----
    let tokenizer = Qwen21Tokenizer::load(engine, &paths.tokenizer_dir)?;
    let ref_dims: Vec<(i32, i32)> = refs
        .iter()
        .map(|r| (r.width as i32, r.height as i32))
        .collect();

    CString::new(prompt_utf8).map_err(|_| "prompt contains an interior NUL byte".to_string())?; // validate early for a clean error
    let prompt_ids = tokenizer.encode_qwen21_prompt(prompt_utf8, &ref_dims)?;

    let uncond_ids: Vec<i32> = match uncond_opt {
        Some(text) => {
            CString::new(text)
                .map_err(|_| "uncond prompt contains an interior NUL byte".to_string())?;
            if needs_uncond {
                // The unconditional branch is text-only: NO vision spans / ref dims are embedded,
                // matching the C-side TE contract (uncond tokens feed the hook-free CFG branch).
                tokenizer.encode_qwen21_prompt(text, &[])?
            } else {
                Vec::new() // cfg_scale <= 1.001: uncond branch never runs; keep it empty/NULL.
            }
        }
        None => Vec::new(),
    };

    // ---- Path CStrings (kept alive for the entire FFI call) ----
    let dit_c = path_to_cstr(&paths.dit)?;
    let te_c = path_to_cstr(&paths.te)?;
    let vae_c = path_to_cstr(&paths.vae)?;
    let lora_c = match &paths.lora {
        Some(p) => Some(path_to_cstr(p)?),
        None => None,
    };
    let fun_ctrl_c = match &paths.fun_ctrl {
        Some(p) => Some(path_to_cstr(p)?),
        None => None,
    };

    let c_paths = FditQwen21PipelinePaths {
        dit_path: dit_c.as_ptr(),
        te_path: te_c.as_ptr(),
        vae_path: vae_c.as_ptr(),
        lora_path_opt: lora_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        fun_ctrl_path_opt: fun_ctrl_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
    };

    let mut c_cfg = FditQwen21PipelineConfig {
        width: params.width as i32,
        height: params.height as i32,
        num_steps: params.num_steps,
        out_channels: params.out_channels,
        cfg_scale: params.cfg_scale,
        shift: params.shift,
        lora_strength: params.lora_strength,
        ctrl_strength: params.ctrl_strength,
        seed: params.seed,
        use_prefix_cache: i32::from(params.use_prefix_cache),
        vae_tile_size_px: params.vae_tile_size_px as i32,
        is_turbo: i32::from(params.is_turbo),
        reserved0: 0,
        reserved1: 0,
    };

    // ---- Reference image descriptors (host pointers, is_device = 0) ----
    let ref_images: Vec<FditQwen21PipelineRefImage> = refs
        .iter()
        .map(|r| FditQwen21PipelineRefImage {
            rgb_hwc_ptr: r.rgb_hwc_f32.as_ptr(),
            width: r.width as i32,
            height: r.height as i32,
            is_device: 0,
        })
        .collect();

    // ---- Control input descriptor (host pointers, is_device = 0) ----
    let c_ctrl = ctrl_opt.map(|ctrl| FditQwen21PipelineControlInput {
        inpaint_src_rgb_opt: ctrl
            .inpaint_src_rgb_opt
            .map_or(std::ptr::null(), |s| s.as_ptr()),
        inpaint_mask_hw_opt: ctrl
            .inpaint_mask_hw_opt
            .map_or(std::ptr::null(), |m| m.as_ptr()),
        control_rgb_opt: ctrl
            .control_rgb_opt
            .map_or(std::ptr::null(), |c| c.as_ptr()),
        is_device: 0,
        start_percent: ctrl.start_percent,
        end_percent: ctrl.end_percent,
        reserved: [0, 0],
    });

    // ---- RAII device output buffer ----
    let out_px = u64::from(params.width)
        .checked_mul(u64::from(params.height))
        .ok_or("pipeline output pixel count overflows")?;
    let out_bytes = out_px
        .checked_mul(u64::from(params.out_channels.unsigned_abs()))
        .and_then(|b| b.checked_mul(4))
        .and_then(|b| usize::try_from(b).ok())
        .ok_or("pipeline output too large for this address space")?;
    let mut d_out = DeviceBuf::alloc(rt.clone(), out_bytes)
        .map_err(|e| format!("pipeline output allocation failed: {e}"))?;

    // ---- Invoke the E2E pipeline ----
    // SAFETY: every pointer above is live and validated; `prompt_ids` / `uncond_ids` own their token
    // buffers for the whole call; `c_cfg`/`c_paths`/`c_ctrl` are stack structs pinned by locals; NULL
    // stream == default stream. The call is stream-async, so we synchronize BELOW before checking rc.
    let rc = unsafe {
        (stack.pipeline_run_with_ctrl_f32)(
            &c_paths,
            &mut c_cfg,
            prompt_ids.as_ptr(),
            prompt_ids.len() as i32,
            if uncond_ids.is_empty() {
                std::ptr::null()
            } else {
                uncond_ids.as_ptr()
            },
            uncond_ids.len() as i32,
            if ref_images.is_empty() {
                std::ptr::null()
            } else {
                ref_images.as_ptr()
            },
            ref_images.len() as i32,
            c_ctrl.as_ref().map_or(std::ptr::null(), |c| {
                c as *const FditQwen21PipelineControlInput
            }),
            d_out.as_mut_ptr() as *mut f32,
            std::ptr::null_mut(),
        )
    };
    // Synchronize BEFORE any error branch / buffer drop so cudaFree can never race in-flight work.
    rt.device_synchronize()
        .map_err(|e| format!("pipeline device synchronize failed: {e}"))?;
    if rc != FDIT_QWEN21_PIPE_OK {
        return Err(pipe_rc_msg(rc));
    }

    // ---- D2H download straight into the returned Vec<f32> ----
    let n_elems = out_bytes / 4;
    let mut out = vec![0.0f32; n_elems];
    d_out
        .copy_to_host(unsafe { f32_slice_as_u8_mut(&mut out) })
        .map_err(|e| format!("pipeline output D2H copy failed: {e}"))?;
    Ok(out)
}

/// Maximum number of jobs accepted by one zero-reload batch call (`fdit_qwen21_pipeline_run_batch_f32`
/// validates `num_items` within `[1..64]` before ANY model load / CUDA work).
const QWEN21_BATCH_MAX_ITEMS: usize = 64;

/// One job inside a zero-reload multi-image batch (FD-Q21-W7): per-item pipeline config, prompts,
/// optional edit references and optional FunControlNet input. Mirrors the arguments of
/// [`run_qwen21_pipeline_rgb_f32`] so every job is validated with the exact same contracts.
#[derive(Debug, Clone, Copy)]
pub struct Qwen21BatchJob<'a> {
    pub params: Qwen21RunParams,
    pub prompt_utf8: &'a str,
    pub uncond_opt: Option<&'a str>,
    pub refs: &'a [Qwen21RefImage<'a>],
    pub ctrl_opt: Option<&'a Qwen21ControlInput<'a>>,
}

/// Run the FD-Q21-W7 zero-reload batch orchestrator over N jobs (1..=64) in ONE call to
/// `fdit_qwen21_pipeline_run_batch_f32` — ZERO engine reloads across all jobs (the C side loads TE /
/// VAE / DiT / texture-fix VAE once per stage and denoises every item with its prefix cache cleared
/// between items). EVERY job is validated UP FRONT (params, refs <= 4 + dims % 16 + slice lengths,
/// control-input pairing + `paths.fun_ctrl` wiring, CFG uncond requirement, checked output element
/// budget) BEFORE any engine / CUDA / tokenizer acquisition; the tokenizer is loaded ONCE and every
/// job's cond (+ text-only uncond when `cfg_scale > 1.001`) is encoded against it. Output buffers are
/// plain host `Vec<f32>` (`out_is_device = 0` — the pipeline stages them HtoD/D2H itself), returned
/// as `Vec<Vec<f32>>` in job order. Requires a live CUDA runtime and the FD-Q21 stack.
pub fn run_qwen21_batch_rgb_f32(
    engine: &DynamicEngine,
    paths: &Qwen21ModelPaths,
    jobs: &[Qwen21BatchJob<'_>],
) -> Result<Vec<Vec<f32>>, String> {
    // ---- Upfront validation #0: batch size (C contract: num_items within [1..64]) ----
    if jobs.is_empty() || jobs.len() > QWEN21_BATCH_MAX_ITEMS {
        return Err(format!(
            "batch received {} jobs; num_items must be within [1, {QWEN21_BATCH_MAX_ITEMS}]",
            jobs.len()
        ));
    }

    // ---- Upfront validation #1..#5: EVERY job before any engine / CUDA / tokenizer work ----
    let mut out_elems: Vec<usize> = Vec::with_capacity(jobs.len());
    for (i, job) in jobs.iter().enumerate() {
        validate_run_params(&job.params).map_err(|e| format!("job[{i}]: {e}"))?;
        if job.refs.len() > QWEN21_PIPELINE_MAX_REFS {
            return Err(format!(
                "job[{i}] received {} refs; maximum is {QWEN21_PIPELINE_MAX_REFS}",
                job.refs.len()
            ));
        }
        for (r, rref) in job.refs.iter().enumerate() {
            if rref.width == 0
                || rref.height == 0
                || !rref.width.is_multiple_of(16)
                || !rref.height.is_multiple_of(16)
                || rref.width > i32::MAX as u32
                || rref.height > i32::MAX as u32
            {
                return Err(format!(
                    "job[{i}] ref[{r}] dims {}x{} must be non-zero multiples of 16 within the i32 ABI limit",
                    rref.width, rref.height
                ));
            }
            let expected = u64::from(rref.width)
                .checked_mul(u64::from(rref.height))
                .and_then(|p| p.checked_mul(3))
                .ok_or(format!(
                    "job[{i}] ref[{r}] dims overflow the element budget"
                ))?;
            if rref.rgb_hwc_f32.len() as u64 != expected {
                return Err(format!(
                    "job[{i}] ref[{r}] rgb slice len {} but expected width*height*3 = {}",
                    rref.rgb_hwc_f32.len(),
                    expected
                ));
            }
        }
        if let Some(ctrl) = job.ctrl_opt {
            validate_control_input(ctrl, job.params.width, job.params.height)
                .map_err(|e| format!("job[{i}]: {e}"))?;
        }
        if job.ctrl_opt.is_some() && paths.fun_ctrl.is_none() {
            return Err(format!(
                "job[{i}]: control input supplied but paths.fun_ctrl is absent \
                 (the FunControlNet checkpoint path is required for residual injection)"
            ));
        }
        if job.params.cfg_scale > 1.001 && job.uncond_opt.is_none() {
            return Err(format!(
                "job[{i}]: cfg_scale={} > 1.001 requires an unconditional prompt (uncond_opt)",
                job.params.cfg_scale
            ));
        }
        // Checked output element budget (host buffer size; no wraparound possible). Reused below
        // when the per-job host output buffer is allocated.
        let px = u64::from(job.params.width)
            .checked_mul(u64::from(job.params.height))
            .ok_or(format!("job[{i}]: output pixel count overflows"))?;
        let elems = px
            .checked_mul(u64::from(job.params.out_channels.unsigned_abs()))
            .and_then(|b| usize::try_from(b).ok())
            .ok_or(format!("job[{i}]: output too large for this address space"))?;
        out_elems.push(elems);
    }

    // ---- Engine symbols + CUDA runtime (only after ALL arg validation passed) ----
    let stack = engine
        .qwen21_stack()
        .map_err(|e| format!("qwen21 batch symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for the qwen21 batch")?;

    // ---- Tokenizer loaded ONCE for the entire batch (RAII guard frees it exactly once) ----
    let tokenizer = Qwen21Tokenizer::load(engine, &paths.tokenizer_dir)?;

    // ---- Path CStrings (kept alive for the entire FFI call) ----
    let dit_c = path_to_cstr(&paths.dit)?;
    let te_c = path_to_cstr(&paths.te)?;
    let vae_c = path_to_cstr(&paths.vae)?;
    let lora_c = match &paths.lora {
        Some(p) => Some(path_to_cstr(p)?),
        None => None,
    };
    let fun_ctrl_c = match &paths.fun_ctrl {
        Some(p) => Some(path_to_cstr(p)?),
        None => None,
    };

    let c_paths = FditQwen21PipelinePaths {
        dit_path: dit_c.as_ptr(),
        te_path: te_c.as_ptr(),
        vae_path: vae_c.as_ptr(),
        lora_path_opt: lora_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        fun_ctrl_path_opt: fun_ctrl_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
    };

    // ---- Per-job descriptors: configs, tokens, ref/control structs, host output buffers ----
    let mut c_cfgs: Vec<FditQwen21PipelineConfig> = Vec::with_capacity(jobs.len());
    let mut cond_tokens: Vec<Vec<i32>> = Vec::with_capacity(jobs.len());
    let mut uncond_tokens: Vec<Vec<i32>> = Vec::with_capacity(jobs.len());
    let mut ref_images_per_job: Vec<Vec<FditQwen21PipelineRefImage>> =
        Vec::with_capacity(jobs.len());
    let mut c_ctrls: Vec<Option<FditQwen21PipelineControlInput>> = Vec::with_capacity(jobs.len());
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(jobs.len());

    for (i, job) in jobs.iter().enumerate() {
        let params = &job.params;
        c_cfgs.push(FditQwen21PipelineConfig {
            width: params.width as i32,
            height: params.height as i32,
            num_steps: params.num_steps,
            out_channels: params.out_channels,
            cfg_scale: params.cfg_scale,
            shift: params.shift,
            lora_strength: params.lora_strength,
            ctrl_strength: params.ctrl_strength,
            seed: params.seed,
            use_prefix_cache: i32::from(params.use_prefix_cache),
            vae_tile_size_px: params.vae_tile_size_px as i32,
            is_turbo: i32::from(params.is_turbo),
            reserved0: 0,
            reserved1: 0,
        });

        // cond tokens embed the job's vision spans; uncond is TEXT-ONLY (no ref dims), matching the
        // C-side TE contract for the hook-free CFG branch.
        let ref_dims: Vec<(i32, i32)> = job
            .refs
            .iter()
            .map(|r| (r.width as i32, r.height as i32))
            .collect();
        cond_tokens.push(
            tokenizer
                .encode_qwen21_prompt(job.prompt_utf8, &ref_dims)
                .map_err(|e| format!("job[{i}]: {e}"))?,
        );
        uncond_tokens.push(match job.uncond_opt {
            Some(text) if params.cfg_scale > 1.001 => tokenizer
                .encode_qwen21_prompt(text, &[])
                .map_err(|e| format!("job[{i}] uncond: {e}"))?,
            _ => Vec::new(), // cfg_scale <= 1.001: uncond branch never runs; keep it empty/NULL.
        });

        ref_images_per_job.push(
            job.refs
                .iter()
                .map(|r| FditQwen21PipelineRefImage {
                    rgb_hwc_ptr: r.rgb_hwc_f32.as_ptr(),
                    width: r.width as i32,
                    height: r.height as i32,
                    is_device: 0,
                })
                .collect(),
        );

        c_ctrls.push(job.ctrl_opt.map(|ctrl| {
            FditQwen21PipelineControlInput {
                inpaint_src_rgb_opt: ctrl
                    .inpaint_src_rgb_opt
                    .map_or(std::ptr::null(), |s| s.as_ptr()),
                inpaint_mask_hw_opt: ctrl
                    .inpaint_mask_hw_opt
                    .map_or(std::ptr::null(), |m| m.as_ptr()),
                control_rgb_opt: ctrl
                    .control_rgb_opt
                    .map_or(std::ptr::null(), |c| c.as_ptr()),
                is_device: 0,
                start_percent: ctrl.start_percent,
                end_percent: ctrl.end_percent,
                reserved: [0, 0],
            }
        }));

        // Host output buffer ([height, width, out_channels] f32; out_is_device = 0 => the pipeline
        // stages it HtoD itself and D2H-writes the decode result back into this exact allocation).
        outs.push(vec![0.0f32; out_elems[i]]);
    }

    // ---- Batch item array (all pointers reference already-finalized heap buffers above) ----
    let items: Vec<FditQwen21BatchItem> = (0..jobs.len())
        .map(|i| FditQwen21BatchItem {
            cfg: &c_cfgs[i],
            cond_token_ids: cond_tokens[i].as_ptr(),
            cond_len: cond_tokens[i].len() as i32,
            uncond_token_ids_opt: if uncond_tokens[i].is_empty() {
                std::ptr::null()
            } else {
                uncond_tokens[i].as_ptr()
            },
            uncond_len: uncond_tokens[i].len() as i32,
            ref_images_opt: if ref_images_per_job[i].is_empty() {
                std::ptr::null()
            } else {
                ref_images_per_job[i].as_ptr()
            },
            num_refs: ref_images_per_job[i].len() as i32,
            ctrl_opt: c_ctrls[i].as_ref().map_or(std::ptr::null(), |c| {
                c as *const FditQwen21PipelineControlInput
            }),
            out_img_hwc_ptr: outs[i].as_mut_ptr(),
            out_is_device: 0,
            reserved0: 0,
        })
        .collect();

    // ---- ONE batch call for ALL N jobs (zero engine reloads across the batch) ----
    // SAFETY: every pointer above is live and validated; `c_cfgs` / `cond_tokens` / `uncond_tokens`
    // / `ref_images_per_job` / `c_ctrls` / `outs` own their buffers for the whole call and are not
    // mutated afterwards; `items` is a finalized slice of stack-independent descriptors; NULL stream
    // == default stream.
    let rc = unsafe {
        (stack.pipeline_run_batch_f32)(
            &c_paths,
            items.as_ptr(),
            items.len() as i32,
            std::ptr::null_mut(),
        )
    };
    // Synchronize BEFORE any error branch / buffer drop so no in-flight work can race the host
    // output buffers (the C side syncs its stream, this is belt-and-braces parity with the
    // single-run wrapper).
    rt.device_synchronize()
        .map_err(|e| format!("batch device synchronize failed: {e}"))?;
    if rc != FDIT_QWEN21_PIPE_OK {
        return Err(pipe_rc_msg(rc));
    }
    Ok(outs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{
        DynamicEngine, FDIT_Q21_TOK_ENDOFTEXT, FDIT_Q21_TOK_IM_END, FDIT_Q21_TOK_IM_START,
        FDIT_Q21_TOK_IMAGE_PAD, FDIT_Q21_TOK_VISION_END, FDIT_Q21_TOK_VISION_START,
    };

    const LIVE_LIB_PATH: &str = "/home/kari/project/ferrite-dit/build/libferrite_dit.so";
    const LIVE_TOK_DIR: &str = "/home/kari/ComfyUI/comfy/text_encoders/qwen25_tokenizer";

    /// Probe the live shared library; returns `None` when absent (CI skips cleanly). Also requires the
    /// FD-Q21-W5d tokenizer symbol group to be resolved.
    fn live_engine() -> Option<DynamicEngine> {
        let path = std::path::Path::new(LIVE_LIB_PATH);
        if !path.exists() {
            eprintln!("skip: live library absent at {LIVE_LIB_PATH}");
            return None;
        }
        let engine = DynamicEngine::probe_explicit(path);
        if engine.qwen21_tokenizer().is_err() {
            eprintln!("skip: loaded library lacks qwen21_tokenizer symbols");
            return None;
        }
        Some(engine)
    }

    fn test_params(width: u32, height: u32) -> Qwen21RunParams {
        Qwen21RunParams {
            width,
            height,
            num_steps: 8,
            out_channels: 3,
            cfg_scale: 1.0,
            shift: 3.0,
            lora_strength: 0.8,
            ctrl_strength: 1.0,
            seed: 42,
            use_prefix_cache: true,
            vae_tile_size_px: 0,
            is_turbo: true,
        }
    }

    fn dummy_paths() -> Qwen21ModelPaths {
        Qwen21ModelPaths {
            dit: std::path::PathBuf::from("/nonexistent/dit.safetensors"),
            te: std::path::PathBuf::from("/nonexistent/te.safetensors"),
            vae: std::path::PathBuf::from("/nonexistent/vae.safetensors"),
            lora: None,
            fun_ctrl: None,
            tokenizer_dir: std::path::PathBuf::from(LIVE_TOK_DIR),
        }
    }

    // ------------------------------------------------------------------
    // Preset config bounds (pure CPU — always run, no GPU required)
    // ------------------------------------------------------------------

    #[test]
    fn sculpt_presets_respect_fd_os_validate_cfg_bounds() {
        let engine = DynamicEngine::offline("preset-bounds-test");
        for preset in [
            OpticalSculptPreset::Off,
            OpticalSculptPreset::D2Editorial,
            OpticalSculptPreset::D3Dramatic,
        ] {
            for opacity in [0.0f32, 0.37, 1.0] {
                for linear in [false, true] {
                    let cfg = optical_sculpt_config_for_preset(&engine, preset, opacity, linear)
                        .unwrap_or_else(|e| panic!("{preset:?} opacity={opacity}: {e}"));

                    // The two ordering guards + closed ranges mirrored from fd_os_validate_cfg.
                    assert!(cfg.l_knee < cfg.l_max, "{preset:?}: l_knee >= l_max");
                    assert!(
                        cfg.var_edge_lo < cfg.var_edge_hi,
                        "{preset:?}: var_edge_lo >= var_edge_hi"
                    );
                    assert!(cfg.opacity.is_finite() && (0.0..=1.0).contains(&cfg.opacity));
                    assert_eq!(cfg.reserved0, 0);
                    assert_eq!(cfg.input_is_linear, i32::from(linear));
                    assert!((4..=32).contains(&cfg.guided_radius));

                    // Off is an exact passthrough regardless of requested opacity.
                    if preset == OpticalSculptPreset::Off {
                        assert_eq!(cfg.opacity, 0.0);
                    } else {
                        assert_eq!(cfg.opacity, opacity);
                    }

                    // Full mirror validation must pass on every produced config.
                    validate_sculpt_cfg(&cfg).unwrap_or_else(|e| panic!("{preset:?}: {e}"));

                    // Cross-check the range table field-by-field (explicit, reviewable).
                    assert!(cfg.vignette_ev >= -1.5 && cfg.vignette_ev <= 0.0);
                    assert!(cfg.vignette_cx >= 0.0 && cfg.vignette_cx <= 1.0);
                    assert!(cfg.vignette_cy >= 0.0 && cfg.vignette_cy <= 1.0);
                    assert!(cfg.vignette_sigma >= 0.30 && cfg.vignette_sigma <= 1.50);
                    assert!(cfg.global_mid_ev >= -0.30 && cfg.global_mid_ev <= 0.30);
                    assert!(cfg.k_toe >= 0.0 && cfg.k_toe <= 0.30);
                    assert!(cfg.relief_strength >= 0.0 && cfg.relief_strength <= 2.0);
                    assert!(cfg.guided_eps >= 1e-4 && cfg.guided_eps <= 0.05);
                    assert!(cfg.var_edge_lo >= 1e-4 && cfg.var_edge_lo <= 0.02);
                    assert!(cfg.var_edge_hi >= 5e-4 && cfg.var_edge_hi <= 0.05);
                    assert!(cfg.l_knee >= 0.55 && cfg.l_knee <= 0.90);
                    assert!(cfg.l_max >= 0.85 && cfg.l_max <= 0.995);
                }
            }
        }

        // D2 and D3 must actually differ (no silent preset collapse).
        let d2 =
            optical_sculpt_config_for_preset(&engine, OpticalSculptPreset::D2Editorial, 1.0, false)
                .unwrap();
        let d3 =
            optical_sculpt_config_for_preset(&engine, OpticalSculptPreset::D3Dramatic, 1.0, false)
                .unwrap();
        assert_ne!(d2.vignette_ev, d3.vignette_ev);
        assert_ne!(d2.relief_strength, d3.relief_strength);
    }

    #[test]
    fn sculpt_preset_rejects_invalid_opacity() {
        let engine = DynamicEngine::offline("opacity-reject-test");
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            let err = optical_sculpt_config_for_preset(
                &engine,
                OpticalSculptPreset::D2Editorial,
                bad,
                false,
            )
            .expect_err("invalid opacity must be rejected");
            assert!(err.contains("opacity"), "unexpected error: {err}");
        }
    }

    // ------------------------------------------------------------------
    // Arg / slice-length / dim rejection (pure CPU — upfront validation runs before any CUDA)
    // ------------------------------------------------------------------

    #[test]
    fn sculpt_apply_rejects_bad_dims_and_slice_lengths() {
        let engine = DynamicEngine::offline("sculpt-reject-test");
        let cfg = optical_sculpt_config_for_preset(&engine, OpticalSculptPreset::Off, 1.0, false)
            .unwrap();

        // width = 0 -> rejected before any engine/CUDA acquisition.
        let err = apply_optical_sculpt_rgb_f32(&engine, &[], 0, 16, &cfg, None).unwrap_err();
        assert!(err.contains("> 0"), "unexpected error: {err}");

        // height = 0 likewise.
        let err = apply_optical_sculpt_rgb_f32(&engine, &[], 16, 0, &cfg, None).unwrap_err();
        assert!(err.contains("> 0"), "unexpected error: {err}");

        // Wrong src_rgb_hwc.len() (must be exactly width * height * 3).
        let src = vec![0.5f32; 16 * 16 * 3];
        let err = apply_optical_sculpt_rgb_f32(&engine, &src[..src.len() - 1], 16, 16, &cfg, None)
            .unwrap_err();
        assert!(err.contains("src_rgb_hwc.len()"), "unexpected error: {err}");

        // Wrong dodge plane length (must be exactly width * height when present).
        let dodge = vec![0.25f32; 16 * 16];
        let err = apply_optical_sculpt_rgb_f32(
            &engine,
            &src,
            16,
            16,
            &cfg,
            Some(&dodge[..dodge.len() - 1]),
        )
        .unwrap_err();
        assert!(
            err.contains("face_dodge_opt.len()"),
            "unexpected error: {err}"
        );

        // Invalid cfg is rejected even with valid buffers.
        let mut bad_cfg = cfg;
        bad_cfg.reserved0 = 7;
        let err = apply_optical_sculpt_rgb_f32(&engine, &src, 16, 16, &bad_cfg, None).unwrap_err();
        assert!(err.contains("reserved0"), "unexpected error: {err}");
    }

    #[test]
    fn pipeline_rejects_bad_dims_slices_and_uncond() {
        let engine = DynamicEngine::offline("pipeline-reject-test");
        let paths = dummy_paths();

        // width % 16 != 0 -> rejected upfront.
        let mut params = test_params(1000, 1024); // 1000 % 16 == 8
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("multiples of 16"), "unexpected error: {err}");

        // width = 0 likewise.
        params = test_params(0, 1024);
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("multiples of 16"), "unexpected error: {err}");

        // Missing uncond when cfg_scale > 1.001.
        params = test_params(1024, 1024);
        params.cfg_scale = 4.0;
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("unconditional"), "unexpected error: {err}");

        // Wrong ref slice length (needs w*h*3 floats).
        params.cfg_scale = 1.0;
        let bad_ref = Qwen21RefImage {
            rgb_hwc_f32: &[0.5f32; 64],
            width: 16,
            height: 16,
        }; // needs 768
        let err =
            run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[bad_ref], None)
                .unwrap_err();
        assert!(err.contains("rgb slice len"), "unexpected error: {err}");

        // Ref dims not multiples of 16.
        let bad_dim_ref = Qwen21RefImage {
            rgb_hwc_f32: &[0.5f32; 17 * 17 * 3],
            width: 17,
            height: 17,
        };
        let err =
            run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[bad_dim_ref], None)
                .unwrap_err();
        assert!(err.contains("multiples of 16"), "unexpected error: {err}");

        // Half-missing inpaint src/mask must be rejected.
        let ctrl_src_only = Qwen21ControlInput {
            inpaint_src_rgb_opt: Some(&[0.5f32; 1024 * 1024 * 3]),
            inpaint_mask_hw_opt: None,
            control_rgb_opt: None,
            start_percent: 0.0,
            end_percent: 0.85,
        };
        let err = run_qwen21_pipeline_rgb_f32(
            &engine,
            &paths,
            &params,
            "hi",
            None,
            &[],
            Some(&ctrl_src_only),
        )
        .unwrap_err();
        assert!(err.contains("BOTH"), "unexpected error: {err}");

        // Control input without a fun_ctrl checkpoint path is rejected upfront.
        let mut paths_no_fc = dummy_paths();
        paths_no_fc.fun_ctrl = None;
        let ctrl_rgb_ok = Qwen21ControlInput {
            inpaint_src_rgb_opt: None,
            inpaint_mask_hw_opt: None,
            control_rgb_opt: Some(&vec![0.5f32; 1024 * 1024 * 3]),
            start_percent: 0.0,
            end_percent: 0.85,
        };
        let err = run_qwen21_pipeline_rgb_f32(
            &engine,
            &paths_no_fc,
            &params,
            "hi",
            None,
            &[],
            Some(&ctrl_rgb_ok),
        )
        .unwrap_err();
        assert!(err.contains("fun_ctrl"), "unexpected error: {err}");

        // Control input with no conditioning source at all.
        let ctrl_empty = Qwen21ControlInput {
            inpaint_src_rgb_opt: None,
            inpaint_mask_hw_opt: None,
            control_rgb_opt: None,
            start_percent: 0.0,
            end_percent: 0.85,
        };
        let err = run_qwen21_pipeline_rgb_f32(
            &engine,
            &paths,
            &params,
            "hi",
            None,
            &[],
            Some(&ctrl_empty),
        )
        .unwrap_err();
        assert!(err.contains("at least one"), "unexpected error: {err}");

        // Control plane with wrong slice length.
        let ctrl_bad_rgb = Qwen21ControlInput {
            inpaint_src_rgb_opt: None,
            inpaint_mask_hw_opt: None,
            control_rgb_opt: Some(&[0.5f32; 10]),
            start_percent: 0.0,
            end_percent: 0.85,
        };
        let err = run_qwen21_pipeline_rgb_f32(
            &engine,
            &paths,
            &params,
            "hi",
            None,
            &[],
            Some(&ctrl_bad_rgb),
        )
        .unwrap_err();
        assert!(err.contains("control rgb len"), "unexpected error: {err}");

        // start_percent > end_percent rejected.
        let ctrl_inverted = Qwen21ControlInput {
            inpaint_src_rgb_opt: None,
            inpaint_mask_hw_opt: None,
            control_rgb_opt: Some(&vec![0.5f32; 1024 * 1024 * 3]),
            start_percent: 0.9,
            end_percent: 0.1,
        };
        let err = run_qwen21_pipeline_rgb_f32(
            &engine,
            &paths,
            &params,
            "hi",
            None,
            &[],
            Some(&ctrl_inverted),
        )
        .unwrap_err();
        assert!(err.contains("start_percent"), "unexpected error: {err}");
    }

    #[test]
    fn pipeline_rejects_invalid_run_params() {
        let engine = DynamicEngine::offline("params-reject-test");
        let paths = dummy_paths();

        let mut params = test_params(1024, 1024);
        params.out_channels = 5;
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("out_channels"), "unexpected error: {err}");

        params = test_params(1024, 1024);
        params.num_steps = 0;
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("num_steps"), "unexpected error: {err}");

        params = test_params(1024, 1024);
        params.vae_tile_size_px = 17; // not a multiple of 16 and not 0
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("vae_tile_size_px"), "unexpected error: {err}");

        params = test_params(1024, 1024);
        params.shift = -1.0;
        let err = run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None)
            .unwrap_err();
        assert!(err.contains("shift"), "unexpected error: {err}");

        // More than the pipeline cap (4) of refs rejected upfront — note this is stricter than the
        // tokenizer's own 16-ref limit.
        params = test_params(1024, 1024);
        let many_refs: Vec<Qwen21RefImage<'_>> = (0..=QWEN21_PIPELINE_MAX_REFS)
            .map(|_| Qwen21RefImage {
                rgb_hwc_f32: &[0.5f32; 16 * 16 * 3],
                width: 16,
                height: 16,
            })
            .collect();
        let err =
            run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &many_refs, None)
                .unwrap_err();
        assert!(err.contains("maximum"), "unexpected error: {err}");
    }

    #[test]
    fn batch_rejects_zero_and_over_cap_jobs_upfront() {
        let engine = DynamicEngine::offline("batch-count-test");
        let paths = dummy_paths();

        // 0 jobs rejected before any engine / CUDA / tokenizer acquisition.
        let err = run_qwen21_batch_rgb_f32(&engine, &paths, &[]).unwrap_err();
        assert!(err.contains("jobs"), "unexpected error: {err}");

        // 65 jobs (> the C-side [1..64] cap) rejected upfront as well.
        let jobs: Vec<Qwen21BatchJob<'_>> = (0..=QWEN21_BATCH_MAX_ITEMS)
            .map(|_| Qwen21BatchJob {
                params: test_params(64, 64),
                prompt_utf8: "hi",
                uncond_opt: None,
                refs: &[],
                ctrl_opt: None,
            })
            .collect();
        let err = run_qwen21_batch_rgb_f32(&engine, &paths, &jobs).unwrap_err();
        assert!(err.contains("65"), "unexpected error: {err}");
        assert!(err.contains("jobs"), "unexpected error: {err}");
    }

    #[test]
    fn batch_rejects_invalid_second_job_upfront() {
        let engine = DynamicEngine::offline("batch-job2-test");
        let paths = dummy_paths();

        // Job #2 (index 1) carries an invalid num_steps; the whole batch must be rejected BEFORE
        // any engine symbol / CUDA runtime / tokenizer load happens (offline engine proves it).
        let mut bad_params = test_params(1024, 1024);
        bad_params.num_steps = 0;
        let jobs = vec![
            Qwen21BatchJob {
                params: test_params(64, 64),
                prompt_utf8: "first",
                uncond_opt: None,
                refs: &[],
                ctrl_opt: None,
            },
            Qwen21BatchJob {
                params: bad_params,
                prompt_utf8: "second",
                uncond_opt: None,
                refs: &[],
                ctrl_opt: None,
            },
        ];
        let err = run_qwen21_batch_rgb_f32(&engine, &paths, &jobs).unwrap_err();
        assert!(err.contains("job[1]"), "unexpected error: {err}");
        assert!(err.contains("num_steps"), "unexpected error: {err}");

        // A control input on any job without a fun_ctrl checkpoint path is also rejected upfront.
        let ctrl = Qwen21ControlInput {
            inpaint_src_rgb_opt: Some(&[0.5f32; 64 * 64 * 3]),
            inpaint_mask_hw_opt: Some(&[0.5f32; 64 * 64]),
            control_rgb_opt: None,
            start_percent: 0.0,
            end_percent: 0.85,
        };
        let jobs = vec![Qwen21BatchJob {
            params: test_params(64, 64),
            prompt_utf8: "ctrl",
            uncond_opt: None,
            refs: &[],
            ctrl_opt: Some(&ctrl),
        }];
        let err = run_qwen21_batch_rgb_f32(&engine, &paths, &jobs).unwrap_err();
        assert!(err.contains("job[0]"), "unexpected error: {err}");
        assert!(err.contains("fun_ctrl"), "unexpected error: {err}");
    }

    // ------------------------------------------------------------------
    // Live DynamicEngine CPU tokenizer test (skips cleanly when assets absent)
    // ------------------------------------------------------------------

    #[test]
    fn live_tokenizer_vision_grid_encode_and_prompt_packing() {
        let Some(engine) = live_engine() else { return };
        let tok_dir = std::path::Path::new(LIVE_TOK_DIR);
        if !tok_dir.is_dir() {
            eprintln!("skip: tokenizer dir absent at {LIVE_TOK_DIR}");
            return;
        }

        // RAII load + Drop must both succeed without GPU involvement.
        let tokenizer = Qwen21Tokenizer::load(&engine, tok_dir)
            .unwrap_or_else(|e| panic!("live tokenizer load failed: {e}"));

        // compute_vision_grid(1344, 896): both axes are exact multiples of 32 -> grids 42 x 28.
        let (gw, gh) = tokenizer
            .compute_vision_grid(1344, 896)
            .expect("vision grid query");
        assert_eq!((gw, gh), (42, 28), "unexpected vision grid for 1344x896");

        // Round-half-up behavior on non-multiples: 100 -> nearest multiple of 32 is 96 -> grid 3.
        let (gw2, gh2) = tokenizer
            .compute_vision_grid(100, 60)
            .expect("vision grid query 2");
        assert_eq!((gw2, gh2), (3, 2), "unexpected vision grid for 100x60");

        // Invalid dims rejected cleanly by the wrapper.
        assert!(tokenizer.compute_vision_grid(0, 64).is_err());
        assert!(tokenizer.compute_vision_grid(9000, 64).is_err());

        // encode_raw on EN / ZH / VI text: non-empty and every id in the valid token range.
        for text in [
            "a young astronaut holding a glowing lantern", // EN
            "一位年轻的宇航员手持发光的灯笼",              // ZH
            "một phi hành gia trẻ cầm một chiếc đèn lồng phát sáng", // VI
        ] {
            let ids = tokenizer
                .encode_raw(text)
                .unwrap_or_else(|e| panic!("encode_raw({text:?}): {e}"));
            assert!(
                !ids.is_empty(),
                "encode_raw produced no tokens for {text:?}"
            );
            assert!(
                ids.iter().all(|&id| (0..152_000).contains(&id)),
                "out-of-range token id in {text:?}"
            );
        }

        // Empty text is legal and yields zero tokens (query-then-fill short-circuit path).
        assert!(tokenizer.encode_raw("").expect("empty encode").is_empty());

        // encode_qwen21_prompt with 0 refs: chat template must contain im_start/im_end boundaries.
        let zero_ref_ids = tokenizer
            .encode_qwen21_prompt("describe the scene", &[])
            .expect("prompt encode (0 refs)");
        assert!(!zero_ref_ids.is_empty());
        assert!(zero_ref_ids.contains(&FDIT_Q21_TOK_IM_START));
        assert!(
            zero_ref_ids.contains(&FDIT_Q21_TOK_ENDOFTEXT)
                || zero_ref_ids.contains(&FDIT_Q21_TOK_IM_END)
        );

        // encode_qwen21_prompt with 2 refs: vision spans must be embedded (vision_start present),
        // and the sequence must be longer than the 0-ref variant (two extra vision blocks).
        let two_ref_ids = tokenizer
            .encode_qwen21_prompt("compare these images", &[(512, 512), (256, 384)])
            .expect("prompt encode (2 refs)");
        assert!(
            two_ref_ids.contains(&FDIT_Q21_TOK_VISION_START),
            "missing <|vision_start|> span"
        );
        assert!(
            two_ref_ids.contains(&FDIT_Q21_TOK_VISION_END),
            "missing <|vision_end|> span"
        );
        assert!(
            two_ref_ids.contains(&FDIT_Q21_TOK_IMAGE_PAD),
            "missing <|image_pad|> tokens"
        );
        assert!(
            two_ref_ids.len() > zero_ref_ids.len(),
            "ref prompt should exceed plain prompt"
        );

        // Upfront ref validation: > 16 refs and non-positive dims rejected without touching C ABI.
        let sixteen_bad_dims = vec![(-1, 64); QWEN21_MAX_REFS + 1];
        assert!(
            tokenizer
                .encode_qwen21_prompt("x", &sixteen_bad_dims)
                .is_err()
        );
        let too_many_refs: Vec<(i32, i32)> = vec![(64, 64); QWEN21_MAX_REFS + 1];
        let err = tokenizer
            .encode_qwen21_prompt("x", &too_many_refs)
            .unwrap_err();
        assert!(err.contains("maximum"), "unexpected error: {err}");

        // Dropping the guard frees the handle exactly once (no leak, no double-free crash).
    }

    #[test]
    fn live_tokenizer_load_rejects_missing_dir() {
        let Some(engine) = live_engine() else { return };
        let missing = std::path::Path::new("/nonexistent/qwen25_tokenizer_dir_xyz");
        let err = match Qwen21Tokenizer::load(&engine, missing) {
            Ok(_) => panic!("loading a missing tokenizer dir must fail"),
            Err(e) => e,
        };
        assert!(
            err.contains("fdit_qwen21_tokenizer_load"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn offline_engine_reports_clean_errors_without_panics() {
        let engine = DynamicEngine::offline("unit-test");
        let paths = dummy_paths();
        let params = test_params(1024, 1024);

        // Validation errors surface as clean Strings; capability errors never panic.
        assert!(
            run_qwen21_pipeline_rgb_f32(&engine, &paths, &params, "hi", None, &[], None).is_err()
        );

        let err = apply_optical_sculpt_rgb_f32(
            &engine,
            &[0.0f32; 16 * 16 * 3],
            16,
            16,
            &optical_sculpt_config_for_preset(&engine, OpticalSculptPreset::Off, 1.0, false)
                .unwrap(),
            None,
        )
        .unwrap_err();
        // Offline engine => symbols unavailable (not a dims/length error).
        assert!(
            err.contains("unavailable") || err.contains("CUDA"),
            "unexpected error: {err}"
        );

        // Non-UTF-8-ish path handling: interior NUL rejected cleanly.
        let nul_path = std::path::Path::new("/tmp\0bad");
        assert!(Qwen21Tokenizer::load(&engine, nul_path).is_err());
    }
}
