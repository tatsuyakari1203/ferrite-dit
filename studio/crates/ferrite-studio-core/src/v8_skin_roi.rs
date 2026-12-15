//! Wave FD-W25f — safe, RAII-guarded, zero-Python Rust wrappers over the five
//! Wave FD-W25e pure-CUDA C ABI exports bound in [`crate::ffi::PhotoColorOpticsSymbols`]:
//!
//! * [`SkinBlotchV8Preset`] + [`skin_blotch_v8_config_for_preset`] + [`apply_skin_blotch_v8_rgb_f32`]
//!   — the V8 3-band OKLab optical skin-blotch evening & chain-shielded frequency equalizer
//!   (`fdit_skin_blotch_v8_default_config` / `fdit_skin_blotch_v8_apply_rgb_f32`).
//! * [`FDIT_ROI_MAX_SHAPES`] + [`ProtectedShape`] + [`restore_roi_chain_lock_u8`] /
//!   [`restore_roi_chain_lock_f32`] / [`generate_roi_protect_mask_f32`] — the ultra-fast 0-ULP
//!   post-composite chain & multi-ROI restorer plus feathered protect-mask generator
//!   (`fdit_roi_chain_lock_restore_u8` / `_f32` / `fdit_roi_protect_mask_f32`).
//!
//! Every wrapper reuses the EXACT existing [`crate::ffi::DynamicEngine`] symbol resolution and the
//! [`crate::cuda_rt`] RAII [`DeviceBuf`] allocations: zero host/device leaks on every path
//! (normal, error, and cancel alike), zero Python, zero `unsafe` leakage past this module's
//! private FFI boundary. All public entry points validate arguments UP FRONT (before any engine /
//! CUDA acquisition) and return clean `Result<_, String>` errors — they never panic on bad input.

use crate::cuda_rt::{DeviceBuf, global_cuda_runtime};
use crate::ffi::{DynamicEngine, FditProtectedShape, FditSkinBlotchV8Config};

/// Maximum number of protected shapes per call — exact mirror of `FDIT_ROI_MAX_SHAPES`
/// (fdit_roi_chain_lock.h).
pub const FDIT_ROI_MAX_SHAPES: usize = 16;

// ---------------------------------------------------------------------------
// 1. SkinBlotchV8Preset & skin_blotch_v8_config_for_preset (FD-W25a V8 skin blotch)
// ---------------------------------------------------------------------------

/// Editorial skin-blotch presets layered on top of `fdit_skin_blotch_v8_default_config`. Every
/// parameter set stays strictly inside `fd_sb_validate_cfg`'s closed ranges (fdit_skin_blotch_v8.cu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinBlotchV8Preset {
    /// Exact 0-ULP passthrough (`opacity = 0.0`): defaults preserved, kernel bit-copies source.
    Off,
    /// Standard skin gates (`is_angel_tan = 0`): sunken-blotch lift + meso-chroma evening.
    Standard,
    /// Angel-tan gates (`is_angel_tan = 1`): tan gates plus the cool a/b chroma shift.
    AngelTan,
}

/// Exact CPU mirror of `fdit_skin_blotch_v8_default_config` (fdit_skin_blotch_v8.cu), used when the
/// shared library is absent so preset construction stays deterministic and testable offline.
const SKIN_BLOTCH_V8_DEFAULT_MIRROR: FditSkinBlotchV8Config = FditSkinBlotchV8Config {
    luma_lift_strength: 0.50,
    chroma_even_strength: 0.34,
    max_dl_lift: 0.055,
    sigma_uhf_4k: 1.6,
    r_mid_4k: 52.0,
    r_broad_4k: 136.0,
    eps_mid: 0.0075,
    eps_broad: 0.0120,
    eps_chroma: 0.0060,
    edge_var_lo: 0.0035,
    edge_var_hi: 0.0140,
    max_lin: 0.985,
    opacity: 1.0,
    is_angel_tan: 0,
    input_is_linear: 0,
    reserved: 0,
};

/// Rust mirror of `fd_sb_validate_cfg` (fdit_skin_blotch_v8.cu): every documented closed range plus
/// the finite gates, the `{0,1}` flag gates, `reserved == 0`, and the ordering guard
/// `edge_var_lo < edge_var_hi`.
fn validate_skin_blotch_v8_cfg(cfg: &FditSkinBlotchV8Config) -> Result<(), String> {
    let ranges: [(&str, f32, f32, f32); 13] = [
        ("luma_lift_strength", cfg.luma_lift_strength, 0.0, 1.5),
        ("chroma_even_strength", cfg.chroma_even_strength, 0.0, 1.5),
        ("max_dl_lift", cfg.max_dl_lift, 0.0, 0.25),
        ("sigma_uhf_4k", cfg.sigma_uhf_4k, 0.5, 6.0),
        ("r_mid_4k", cfg.r_mid_4k, 4.0, 160.0),
        ("r_broad_4k", cfg.r_broad_4k, 8.0, 320.0),
        ("eps_mid", cfg.eps_mid, 1e-5, 0.5),
        ("eps_broad", cfg.eps_broad, 1e-5, 0.5),
        ("eps_chroma", cfg.eps_chroma, 1e-5, 0.5),
        ("edge_var_lo", cfg.edge_var_lo, 1e-6, 0.5),
        ("edge_var_hi", cfg.edge_var_hi, 1e-6, 0.5),
        ("max_lin", cfg.max_lin, 0.5, 1.0),
        ("opacity", cfg.opacity, 0.0, 1.0),
    ];
    for (name, value, lo, hi) in ranges {
        if !value.is_finite() || value < lo || value > hi {
            return Err(format!(
                "skin blotch v8 config: {name}={value} must be finite and within [{lo}, {hi}]"
            ));
        }
    }
    if cfg.is_angel_tan != 0 && cfg.is_angel_tan != 1 {
        return Err(format!(
            "skin blotch v8 config: is_angel_tan={} must be {{0, 1}}",
            cfg.is_angel_tan
        ));
    }
    if cfg.input_is_linear != 0 && cfg.input_is_linear != 1 {
        return Err(format!(
            "skin blotch v8 config: input_is_linear={} must be {{0, 1}}",
            cfg.input_is_linear
        ));
    }
    if cfg.reserved != 0 {
        return Err(format!(
            "skin blotch v8 config: reserved={} must be 0 (future ABI)",
            cfg.reserved
        ));
    }
    if cfg.edge_var_lo >= cfg.edge_var_hi {
        return Err(format!(
            "skin blotch v8 config: edge_var_lo={} must be strictly below edge_var_hi={}",
            cfg.edge_var_lo, cfg.edge_var_hi
        ));
    }
    Ok(())
}

/// Seed defaults from the live `fdit_skin_blotch_v8_default_config` ABI when the engine exposes it,
/// otherwise fall back to the exact CPU mirror above (same pattern as the other `*_default_config`
/// resolvers in [`crate::ffi`]).
fn seed_skin_blotch_v8_defaults(engine: &DynamicEngine) -> FditSkinBlotchV8Config {
    let mut cfg = SKIN_BLOTCH_V8_DEFAULT_MIRROR;
    if let Ok(syms) = engine.photo_color_optics() {
        // SAFETY: `default_config` fills every field of a valid out-param; NULL is never passed.
        unsafe { (syms.skin_blotch_v8_default_config)(&mut cfg) };
    }
    cfg
}

/// Build a calibrated [`FditSkinBlotchV8Config`] for `preset`: defaults seeded from the C ABI (or
/// the exact CPU mirror offline), then preset overrides applied strictly inside `fd_sb_validate_cfg`'s
/// bounds. `Off` forces `opacity = 0.0` (exact passthrough); `Standard` sets `is_angel_tan = 0`;
/// `AngelTan` sets `is_angel_tan = 1`. `opacity` must be finite and within `[0.0, 1.0]`;
/// `input_is_linear` maps to the C flag.
pub fn skin_blotch_v8_config_for_preset(
    engine: &DynamicEngine,
    preset: SkinBlotchV8Preset,
    opacity: f32,
    input_is_linear: bool,
) -> Result<FditSkinBlotchV8Config, String> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!(
            "skin blotch v8 opacity {opacity} must be finite and within [0.0, 1.0]"
        ));
    }

    let mut cfg = seed_skin_blotch_v8_defaults(engine);
    match preset {
        SkinBlotchV8Preset::Off => {
            // Exact passthrough: keep documented defaults but force zero opacity so the kernel's
            // raw uint32 bit-copy fast path engages (never touches the pipeline).
            cfg.opacity = 0.0;
        }
        SkinBlotchV8Preset::Standard => {
            cfg.is_angel_tan = 0;
        }
        SkinBlotchV8Preset::AngelTan => {
            cfg.is_angel_tan = 1;
        }
    }
    // Off is an exact passthrough regardless of the requested opacity; other presets honor it.
    cfg.opacity = if preset == SkinBlotchV8Preset::Off {
        0.0
    } else {
        opacity
    };
    cfg.input_is_linear = i32::from(input_is_linear);
    cfg.reserved = 0;

    validate_skin_blotch_v8_cfg(&cfg)?;
    Ok(cfg)
}

// ---------------------------------------------------------------------------
// 2. apply_skin_blotch_v8_rgb_f32 (FD-W25a V8 device-resident RGB pipeline)
// ---------------------------------------------------------------------------

/// Run the V8 skin-blotch evening over a host `[H, W, 3]` f32 HWC-interleaved RGB image and download
/// the result back to host. Validates dims / slice lengths / `cfg` upfront, stages HtoD through RAII
/// [`DeviceBuf`] allocations (zero VRAM leak on error!), invokes `fdit_skin_blotch_v8_apply_rgb_f32`,
/// synchronizes BEFORE any device free, and returns `[H, W, 3]` f32. `protect_mask` is an optional
/// `[H, W]` plane in `[0, 1]`; `chain_mask` is an optional `[H, W]` plane whose pixels `> 0.15`
/// receive the exact 0-ULP raw bit copy of the source (`None` == absent). Requires a live CUDA runtime.
pub fn apply_skin_blotch_v8_rgb_f32(
    engine: &DynamicEngine,
    rgb: &[f32],
    width: usize,
    height: usize,
    protect_mask: Option<&[f32]>,
    chain_mask: Option<&[f32]>,
    cfg: &FditSkinBlotchV8Config,
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    let (px, w, h) = validate_dims("skin blotch v8", width, height)?;
    let rgb_elems = px
        .checked_mul(3)
        .ok_or_else(|| "skin blotch v8: pixel count overflows the element budget".to_string())?;
    let rgb_bytes = plane_bytes(rgb_elems)?;
    if rgb.len() != rgb_elems {
        return Err(format!(
            "skin blotch v8: rgb.len()={} but width*height*3={rgb_elems}",
            rgb.len()
        ));
    }
    let plane_bytes_opt = |name: &str, plane: Option<&[f32]>| -> Result<Option<usize>, String> {
        match plane {
            Some(p) => {
                if p.len() != px {
                    return Err(format!(
                        "skin blotch v8: {name}.len()={} but width*height={px}",
                        p.len()
                    ));
                }
                Ok(Some(plane_bytes(px)?))
            }
            None => Ok(None),
        }
    };
    let protect_bytes = plane_bytes_opt("protect_mask", protect_mask)?;
    let chain_bytes = plane_bytes_opt("chain_mask", chain_mask)?;

    validate_skin_blotch_v8_cfg(cfg)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("skin blotch v8 symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for skin blotch v8")?;

    // ---- HtoD staging via RAII device buffers (dropped exactly once on every path) ----
    let mut d_src = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("skin blotch v8: src allocation failed: {e}"))?;
    d_src
        .copy_from_host(f32_slice_as_u8(rgb))
        .map_err(|e| format!("skin blotch v8: src HtoD copy failed: {e}"))?;

    let d_protect = match (protect_mask, protect_bytes) {
        (Some(plane), Some(bytes)) => {
            let mut buf = DeviceBuf::alloc(rt.clone(), bytes)
                .map_err(|e| format!("skin blotch v8: protect mask allocation failed: {e}"))?;
            buf.copy_from_host(f32_slice_as_u8(plane))
                .map_err(|e| format!("skin blotch v8: protect mask HtoD copy failed: {e}"))?;
            Some(buf)
        }
        _ => None,
    };
    let d_chain = match (chain_mask, chain_bytes) {
        (Some(plane), Some(bytes)) => {
            let mut buf = DeviceBuf::alloc(rt.clone(), bytes)
                .map_err(|e| format!("skin blotch v8: chain mask allocation failed: {e}"))?;
            buf.copy_from_host(f32_slice_as_u8(plane))
                .map_err(|e| format!("skin blotch v8: chain mask HtoD copy failed: {e}"))?;
            Some(buf)
        }
        _ => None,
    };

    let mut d_dst = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| format!("skin blotch v8: dst allocation failed: {e}"))?;

    // SAFETY: all pointers are live device allocations of the validated sizes (or NULL == absent);
    // cfg is a live validated stack struct; NULL stream == default stream (documented as permitted).
    // The kernel is launched asynchronously, so we synchronize BELOW before inspecting rc or letting
    // any buffer drop.
    let rc = unsafe {
        (syms.skin_blotch_v8_apply_rgb_f32)(
            d_src.as_ptr() as *const f32,
            d_dst.as_mut_ptr() as *mut f32,
            d_protect
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
            d_chain
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
            w,
            h,
            cfg,
            std::ptr::null_mut(),
        )
    };
    // Synchronize BEFORE any error branch / buffer drop so the free can never race in-flight work.
    rt.device_synchronize()
        .map_err(|e| format!("skin blotch v8: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(map_rc("fdit_skin_blotch_v8_apply_rgb_f32", rc));
    }

    // ---- D2H download straight into the returned Vec<f32> ----
    let mut out = vec![0.0f32; rgb_elems];
    d_dst
        .copy_to_host(f32_slice_as_u8_mut(&mut out))
        .map_err(|e| format!("skin blotch v8: dst D2H copy failed: {e}"))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. ProtectedShape & FDIT_ROI_MAX_SHAPES (FD-W25c ROI chain lock)
// ---------------------------------------------------------------------------

/// Ergonomic protected-shape enum mirroring `FditProtectedShape` (fdit_roi_chain_lock.h): up to
/// [`FDIT_ROI_MAX_SHAPES`] axis-aligned rects / rotated ellipses per restore or mask call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProtectedShape {
    /// Axis-aligned rect (`kind = 0`): `p0=x0, p1=y0, p2=x1, p3=y1, p4=feather_px, p5=0.0`.
    Rect {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        feather_px: f32,
        normalized: bool,
    },
    /// Rotated ellipse (`kind = 1`): `p0=cx, p1=cy, p2=rx, p3=ry, p4=angle_rad, p5=feather_px`.
    RotatedEllipse {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        angle_rad: f32,
        feather_px: f32,
        normalized: bool,
    },
}

impl ProtectedShape {
    /// Convert to the exact `FditProtectedShape` C POD, validating every float finite plus the
    /// geometric guards (`x1 > x0 && y1 > y0` for rects, `rx > 0.0 && ry > 0.0` for ellipses,
    /// `feather_px >= 0.0`). `flags` bit 0 carries `normalized`.
    pub fn to_ffi(&self) -> Result<FditProtectedShape, String> {
        match self {
            ProtectedShape::Rect {
                x0,
                y0,
                x1,
                y1,
                feather_px,
                normalized,
            } => {
                for (name, value) in [
                    ("x0", *x0),
                    ("y0", *y0),
                    ("x1", *x1),
                    ("y1", *y1),
                    ("feather_px", *feather_px),
                ] {
                    if !value.is_finite() {
                        return Err(format!(
                            "protected shape rect: {name}={value} must be finite"
                        ));
                    }
                }
                if !(*x1 > *x0 && *y1 > *y0) {
                    return Err(format!(
                        "protected shape rect: ({x0}, {y0})-({x1}, {y1}) must satisfy x1 > x0 && y1 > y0"
                    ));
                }
                if *feather_px < 0.0 {
                    return Err(format!(
                        "protected shape rect: feather_px={feather_px} must be >= 0.0"
                    ));
                }
                Ok(FditProtectedShape {
                    kind: 0,
                    p0: *x0,
                    p1: *y0,
                    p2: *x1,
                    p3: *y1,
                    p4: *feather_px,
                    p5: 0.0,
                    flags: u32::from(*normalized),
                })
            }
            ProtectedShape::RotatedEllipse {
                cx,
                cy,
                rx,
                ry,
                angle_rad,
                feather_px,
                normalized,
            } => {
                for (name, value) in [
                    ("cx", *cx),
                    ("cy", *cy),
                    ("rx", *rx),
                    ("ry", *ry),
                    ("angle_rad", *angle_rad),
                    ("feather_px", *feather_px),
                ] {
                    if !value.is_finite() {
                        return Err(format!(
                            "protected shape ellipse: {name}={value} must be finite"
                        ));
                    }
                }
                if !(*rx > 0.0 && *ry > 0.0) {
                    return Err(format!(
                        "protected shape ellipse: rx={rx}, ry={ry} must both be > 0.0"
                    ));
                }
                if *feather_px < 0.0 {
                    return Err(format!(
                        "protected shape ellipse: feather_px={feather_px} must be >= 0.0"
                    ));
                }
                Ok(FditProtectedShape {
                    kind: 1,
                    p0: *cx,
                    p1: *cy,
                    p2: *rx,
                    p3: *ry,
                    p4: *angle_rad,
                    p5: *feather_px,
                    flags: u32::from(*normalized),
                })
            }
        }
    }
}

/// Validate the shape count and convert every [`ProtectedShape`] to its C POD upfront.
fn stage_shapes(shapes: &[ProtectedShape]) -> Result<Vec<FditProtectedShape>, String> {
    if shapes.len() > FDIT_ROI_MAX_SHAPES {
        return Err(format!(
            "roi chain lock: {} shapes exceeds FDIT_ROI_MAX_SHAPES={FDIT_ROI_MAX_SHAPES}",
            shapes.len()
        ));
    }
    shapes.iter().map(ProtectedShape::to_ffi).collect()
}

/// Raw pointer + count pair for the C ABI: NULL when empty so the shape array is passed cleanly.
fn shapes_ffi_ptr(shapes: &[FditProtectedShape]) -> (*const FditProtectedShape, i32) {
    if shapes.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (shapes.as_ptr(), shapes.len() as i32)
    }
}

// ---------------------------------------------------------------------------
// 4. restore_roi_chain_lock_u8 / _f32 & generate_roi_protect_mask_f32 (FD-W25c)
// ---------------------------------------------------------------------------

/// 0-ULP uint8 post-composite chain & multi-ROI restore over host HWC `[H, W, 3]` uint8 buffers.
/// Wherever `chain_mask[p] > chain_threshold` OR the pixel center lies inside any protected shape,
/// the output receives the exact `orig` byte; otherwise the exact `composited` byte. Validates dims /
/// slice lengths / threshold / shapes upfront, stages through RAII [`DeviceBuf`] allocations, and
/// synchronizes BEFORE any device free. Requires a live CUDA runtime.
#[allow(clippy::too_many_arguments)] // mirrors the C ABI surface exactly (9 params incl. engine).
pub fn restore_roi_chain_lock_u8(
    engine: &DynamicEngine,
    composited: &[u8],
    orig: &[u8],
    width: usize,
    height: usize,
    chain_mask: Option<&[f32]>,
    chain_threshold: f32,
    shapes: &[ProtectedShape],
) -> Result<Vec<u8>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    let (px, w, h) = validate_dims("roi chain lock u8", width, height)?;
    // uint8 HWC buffer: exactly ONE byte per element (NOT the f32 `plane_bytes` 4x budget).
    let bytes = px
        .checked_mul(3)
        .ok_or_else(|| "roi chain lock u8: pixel count overflows the element budget".to_string())?;
    if composited.len() != bytes || orig.len() != bytes {
        return Err(format!(
            "roi chain lock u8: composited.len()={} and orig.len()={} but width*height*3={bytes}",
            composited.len(),
            orig.len()
        ));
    }
    let chain_buf = stage_chain_plane("roi chain lock u8", px, chain_mask)?;
    if !chain_threshold.is_finite() {
        return Err(format!(
            "roi chain lock u8: chain_threshold={chain_threshold} must be finite"
        ));
    }
    let ffi_shapes = stage_shapes(shapes)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("roi chain lock symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for roi chain lock")?;

    // ---- HtoD staging via RAII device buffers (dropped exactly once on every path) ----
    let mut d_comp = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock u8: composited allocation failed: {e}"))?;
    d_comp
        .copy_from_host(composited)
        .map_err(|e| format!("roi chain lock u8: composited HtoD copy failed: {e}"))?;
    let mut d_orig = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock u8: orig allocation failed: {e}"))?;
    d_orig
        .copy_from_host(orig)
        .map_err(|e| format!("roi chain lock u8: orig HtoD copy failed: {e}"))?;
    let d_chain = match chain_buf {
        Some((plane, buf_bytes)) => {
            let mut buf = DeviceBuf::alloc(rt.clone(), buf_bytes)
                .map_err(|e| format!("roi chain lock u8: chain mask allocation failed: {e}"))?;
            buf.copy_from_host(f32_slice_as_u8(plane))
                .map_err(|e| format!("roi chain lock u8: chain mask HtoD copy failed: {e}"))?;
            Some(buf)
        }
        None => None,
    };
    let mut d_dst = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock u8: dst allocation failed: {e}"))?;

    let (h_shapes, num_shapes) = shapes_ffi_ptr(&ffi_shapes);
    // SAFETY: all pointers are live device allocations of the validated sizes (or NULL == absent);
    // h_shapes is a live host stack Vec valid for the synchronous call (the C side copies it by value
    // into the POD kernel argument); NULL stream == default stream. Synchronize BELOW before reading rc.
    let rc = unsafe {
        (syms.roi_chain_lock_restore_u8)(
            d_comp.as_ptr() as *const u8,
            d_orig.as_ptr() as *const u8,
            d_dst.as_mut_ptr() as *mut u8,
            d_chain
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
            chain_threshold,
            h_shapes,
            num_shapes,
            w,
            h,
            std::ptr::null_mut(),
        )
    };
    rt.device_synchronize()
        .map_err(|e| format!("roi chain lock u8: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(map_rc("fdit_roi_chain_lock_restore_u8", rc));
    }

    let mut out = vec![0u8; bytes];
    d_dst
        .copy_to_host(&mut out)
        .map_err(|e| format!("roi chain lock u8: dst D2H copy failed: {e}"))?;
    Ok(out)
}

/// Same contract as [`restore_roi_chain_lock_u8`] for host HWC `[H, W, 3]` f32 RGB using an exact raw
/// uint32 bit copy — 0-ULP even for NaN / Inf / subnormal / signed-zero payloads. Requires a live CUDA runtime.
#[allow(clippy::too_many_arguments)] // mirrors the C ABI surface exactly (9 params incl. engine).
pub fn restore_roi_chain_lock_f32(
    engine: &DynamicEngine,
    composited: &[f32],
    orig: &[f32],
    width: usize,
    height: usize,
    chain_mask: Option<&[f32]>,
    chain_threshold: f32,
    shapes: &[ProtectedShape],
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    let (px, w, h) = validate_dims("roi chain lock f32", width, height)?;
    let elems = px.checked_mul(3).ok_or_else(|| {
        "roi chain lock f32: pixel count overflows the element budget".to_string()
    })?;
    let bytes = plane_bytes(elems)?;
    if composited.len() != elems || orig.len() != elems {
        return Err(format!(
            "roi chain lock f32: composited.len()={} and orig.len()={} but width*height*3={elems}",
            composited.len(),
            orig.len()
        ));
    }
    let chain_buf = stage_chain_plane("roi chain lock f32", px, chain_mask)?;
    if !chain_threshold.is_finite() {
        return Err(format!(
            "roi chain lock f32: chain_threshold={chain_threshold} must be finite"
        ));
    }
    let ffi_shapes = stage_shapes(shapes)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("roi chain lock symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for roi chain lock")?;

    // ---- HtoD staging via RAII device buffers (dropped exactly once on every path) ----
    let mut d_comp = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock f32: composited allocation failed: {e}"))?;
    d_comp
        .copy_from_host(f32_slice_as_u8(composited))
        .map_err(|e| format!("roi chain lock f32: composited HtoD copy failed: {e}"))?;
    let mut d_orig = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock f32: orig allocation failed: {e}"))?;
    d_orig
        .copy_from_host(f32_slice_as_u8(orig))
        .map_err(|e| format!("roi chain lock f32: orig HtoD copy failed: {e}"))?;
    let d_chain = match chain_buf {
        Some((plane, buf_bytes)) => {
            let mut buf = DeviceBuf::alloc(rt.clone(), buf_bytes)
                .map_err(|e| format!("roi chain lock f32: chain mask allocation failed: {e}"))?;
            buf.copy_from_host(f32_slice_as_u8(plane))
                .map_err(|e| format!("roi chain lock f32: chain mask HtoD copy failed: {e}"))?;
            Some(buf)
        }
        None => None,
    };
    let mut d_dst = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi chain lock f32: dst allocation failed: {e}"))?;

    let (h_shapes, num_shapes) = shapes_ffi_ptr(&ffi_shapes);
    // SAFETY: all pointers are live device allocations of the validated sizes (or NULL == absent);
    // h_shapes is a live host stack Vec valid for the synchronous call (the C side copies it by value
    // into the POD kernel argument); NULL stream == default stream. Synchronize BELOW before reading rc.
    let rc = unsafe {
        (syms.roi_chain_lock_restore_f32)(
            d_comp.as_ptr() as *const f32,
            d_orig.as_ptr() as *const f32,
            d_dst.as_mut_ptr() as *mut f32,
            d_chain
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
            chain_threshold,
            h_shapes,
            num_shapes,
            w,
            h,
            std::ptr::null_mut(),
        )
    };
    rt.device_synchronize()
        .map_err(|e| format!("roi chain lock f32: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(map_rc("fdit_roi_chain_lock_restore_f32", rc));
    }

    let mut out = vec![0.0f32; elems];
    d_dst
        .copy_to_host(f32_slice_as_u8_mut(&mut out))
        .map_err(|e| format!("roi chain lock f32: dst D2H copy failed: {e}"))?;
    Ok(out)
}

/// Generate a smooth `[0, 1]` union protect mask (`[H, W]` f32) over up to [`FDIT_ROI_MAX_SHAPES`]
/// rects / rotated ellipses using signed distance + cubic smoothstep over `feather_px` (feather 0 ==
/// crisp binary 1/0; zero shapes == exact zeros). Validates dims / shape count / every shape field
/// upfront, stages through RAII [`DeviceBuf`], and synchronizes BEFORE any device free. Requires a live CUDA runtime.
pub fn generate_roi_protect_mask_f32(
    engine: &DynamicEngine,
    width: usize,
    height: usize,
    shapes: &[ProtectedShape],
) -> Result<Vec<f32>, String> {
    // ---- Upfront validation (before ANY engine / CUDA acquisition) ----
    let (px, w, h) = validate_dims("roi protect mask", width, height)?;
    let bytes = plane_bytes(px)?;
    let ffi_shapes = stage_shapes(shapes)?;

    let syms = engine
        .photo_color_optics()
        .map_err(|e| format!("roi protect mask symbols unavailable: {e}"))?;
    let rt = global_cuda_runtime().ok_or("no CUDA runtime available for roi protect mask")?;

    let mut d_out = DeviceBuf::alloc(rt.clone(), bytes)
        .map_err(|e| format!("roi protect mask: output allocation failed: {e}"))?;

    let (h_shapes, num_shapes) = shapes_ffi_ptr(&ffi_shapes);
    // SAFETY: d_out is a live device allocation of the validated size; h_shapes is a live host stack
    // Vec valid for the synchronous call (the C side copies it by value into the POD kernel argument);
    // NULL stream == default stream. Synchronize BELOW before reading rc or letting the buffer drop.
    let rc = unsafe {
        (syms.roi_protect_mask_f32)(
            d_out.as_mut_ptr() as *mut f32,
            h_shapes,
            num_shapes,
            w,
            h,
            std::ptr::null_mut(),
        )
    };
    rt.device_synchronize()
        .map_err(|e| format!("roi protect mask: device synchronize failed: {e}"))?;
    if rc != 0 {
        return Err(map_rc("fdit_roi_protect_mask_f32", rc));
    }

    let mut out = vec![0.0f32; px];
    d_out
        .copy_to_host(f32_slice_as_u8_mut(&mut out))
        .map_err(|e| format!("roi protect mask: D2H copy failed: {e}"))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Private helpers (dims / byte budgets / rc mapping / f32<->u8 reinterpretation)
// ---------------------------------------------------------------------------

/// Validate `width`/`height` (> 0, fits i32) and return `(pixel_count, width_i32, height_i32)`.
fn validate_dims(tag: &str, width: usize, height: usize) -> Result<(usize, i32, i32), String> {
    if width == 0 || height == 0 {
        return Err(format!("{tag}: dims {width}x{height} must both be > 0"));
    }
    if width > i32::MAX as usize || height > i32::MAX as usize {
        return Err(format!("{tag}: dims exceed the i32 C ABI limit"));
    }
    let px = width
        .checked_mul(height)
        .ok_or_else(|| format!("{tag}: width * height overflows"))?;
    Ok((px, width as i32, height as i32))
}

/// Byte budget for `elems` f32 elements (4 bytes each), rejected when it exceeds this address space.
fn plane_bytes(elems: usize) -> Result<usize, String> {
    elems
        .checked_mul(4)
        .ok_or_else(|| "buffer too large for this address space".to_string())
}

/// Validate an optional `[H, W]` f32 chain-mask plane and return `(plane, byte_budget)` when present.
fn stage_chain_plane<'a>(
    tag: &str,
    px: usize,
    chain_mask: Option<&'a [f32]>,
) -> Result<Option<(&'a [f32], usize)>, String> {
    match chain_mask {
        Some(plane) => {
            if plane.len() != px {
                return Err(format!(
                    "{tag}: chain_mask.len()={} but width*height={px}",
                    plane.len()
                ));
            }
            Ok(Some((plane, plane_bytes(px)?)))
        }
        None => Ok(None),
    }
}

/// Map a C ABI return code to a descriptive error string.
fn map_rc(name: &str, rc: i32) -> String {
    format!(
        "{name} failed (rc={rc}): {}",
        match rc {
            -1 => "NULL required argument",
            -2 => "invalid dims / config / buffer overlap / shape fields",
            -3 => "CUDA runtime failure",
            _ => "unknown error",
        }
    )
}

/// Reinterpret an f32 slice as bytes for [`DeviceBuf`] transfers. f32 and u8 have identical layout,
/// size, and alignment requirements here — the same pattern used across `pipeline.rs`.
fn f32_slice_as_u8(elems: &[f32]) -> &[u8] {
    // SAFETY: byte length is exactly `elems.len() * 4`; f32/u8 share layout, size, and alignment.
    unsafe { std::slice::from_raw_parts(elems.as_ptr() as *const u8, elems.len() * 4) }
}

/// Mutable counterpart of [`f32_slice_as_u8`]. Same safety contract.
fn f32_slice_as_u8_mut(elems: &mut [f32]) -> &mut [u8] {
    // SAFETY: byte length is exactly `elems.len() * 4`; f32/u8 share layout, size, and alignment.
    unsafe { std::slice::from_raw_parts_mut(elems.as_mut_ptr() as *mut u8, elems.len() * 4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_mirror_matches_header_defaults() {
        let eng = DynamicEngine::offline("unit test");
        let cfg = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::Standard, 1.0, false)
            .expect("standard preset builds offline");
        assert_eq!(cfg.luma_lift_strength, 0.50);
        assert_eq!(cfg.chroma_even_strength, 0.34);
        assert_eq!(cfg.max_dl_lift, 0.055);
        assert_eq!(cfg.sigma_uhf_4k, 1.6);
        assert_eq!(cfg.r_mid_4k, 52.0);
        assert_eq!(cfg.r_broad_4k, 136.0);
        assert_eq!(cfg.eps_mid, 0.0075);
        assert_eq!(cfg.eps_broad, 0.0120);
        assert_eq!(cfg.eps_chroma, 0.0060);
        assert_eq!(cfg.edge_var_lo, 0.0035);
        assert_eq!(cfg.edge_var_hi, 0.0140);
        assert_eq!(cfg.max_lin, 0.985);
        assert_eq!(cfg.opacity, 1.0);
        assert_eq!(cfg.is_angel_tan, 0);
        assert_eq!(cfg.input_is_linear, 0);
        assert_eq!(cfg.reserved, 0);

        let off = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::Off, 0.8, true)
            .expect("off preset builds offline");
        assert_eq!(off.opacity, 0.0);
        let tan = skin_blotch_v8_config_for_preset(&eng, SkinBlotchV8Preset::AngelTan, 0.5, true)
            .expect("angel tan preset builds offline");
        assert_eq!(tan.is_angel_tan, 1);
        assert_eq!(tan.input_is_linear, 1);
    }

    #[test]
    fn shape_to_ffi_layout_and_validation() {
        let rect = ProtectedShape::Rect {
            x0: 1.0,
            y0: 2.0,
            x1: 4.0,
            y1: 6.0,
            feather_px: 3.0,
            normalized: true,
        };
        let ffi = rect.to_ffi().expect("valid rect");
        assert_eq!(ffi.kind, 0);
        assert_eq!(
            (ffi.p0, ffi.p1, ffi.p2, ffi.p3, ffi.p4, ffi.p5),
            (1.0, 2.0, 4.0, 6.0, 3.0, 0.0)
        );
        assert_eq!(ffi.flags, 1);

        let ellipse = ProtectedShape::RotatedEllipse {
            cx: 8.0,
            cy: 9.0,
            rx: 2.5,
            ry: 1.5,
            angle_rad: 0.7,
            feather_px: 0.0,
            normalized: false,
        };
        let ffi = ellipse.to_ffi().expect("valid ellipse");
        assert_eq!(ffi.kind, 1);
        assert_eq!(ffi.flags, 0);

        // Inverted / degenerate rects rejected.
        assert!(
            ProtectedShape::Rect {
                x0: 4.0,
                y0: 0.0,
                x1: 4.0,
                y1: 2.0,
                feather_px: 0.0,
                normalized: false
            }
            .to_ffi()
            .is_err()
        );
        // Non-positive radii rejected.
        assert!(
            ProtectedShape::RotatedEllipse {
                cx: 0.0,
                cy: 0.0,
                rx: 0.0,
                ry: 1.0,
                angle_rad: 0.0,
                feather_px: 0.0,
                normalized: false
            }
            .to_ffi()
            .is_err()
        );
        // NaN / Inf fields rejected.
        assert!(
            ProtectedShape::Rect {
                x0: f32::NAN,
                y0: 0.0,
                x1: 1.0,
                y1: 1.0,
                feather_px: 0.0,
                normalized: false
            }
            .to_ffi()
            .is_err()
        );
    }

    #[test]
    fn too_many_shapes_rejected_offline() {
        let eng = DynamicEngine::offline("unit test");
        let shapes: Vec<ProtectedShape> = (0..=FDIT_ROI_MAX_SHAPES)
            .map(|i| ProtectedShape::Rect {
                x0: i as f32,
                y0: 0.0,
                x1: i as f32 + 1.0,
                y1: 1.0,
                feather_px: 0.0,
                normalized: false,
            })
            .collect();
        assert!(
            restore_roi_chain_lock_u8(&eng, &[0u8; 3], &[1u8; 3], 1, 1, None, 0.5, &shapes)
                .is_err()
        );
        assert!(generate_roi_protect_mask_f32(&eng, 1, 1, &shapes).is_err());
    }
}
