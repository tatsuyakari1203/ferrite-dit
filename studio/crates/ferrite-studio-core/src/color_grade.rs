//! Wave FD-S1 — Pro Color Grading engine: the full pro darkroom / color / portrait CUDA stack
//! exposed as one declarative [`ProColorGrade`] DTO plus safe RAII GPU runners over the exact
//! [`crate::ffi::PhotoColorOpticsSymbols`] / [`crate::ffi::DarkroomFxSymbols`] /
//! [`crate::ffi::OpticalV4Symbols`] C ABI exports (388 bound symbols, zero new Cargo deps).
//!
//! * [`ProColorGrade`] — every white-balance / exposure / tone-curve / HSL / wheels / color-match /
//!   crystal / editorial / portrait-optics knob, `Default` = exact identity, `#[serde(default)]` on
//!   EVERY field so partial JSON deserializes cleanly, fail-closed [`ProColorGrade::validate`].
//! * [`compute_rgb_histogram`] — live 256-bin RGB + luma histogram with clipping statistics.
//! * [`apply_pro_color_grade_gpu`] — uploads linear RGB f32 ONCE into a ping-pong RAII
//!   [`DeviceBuf`](crate::cuda_rt::DeviceBuf) pair, runs ONLY active stages in photographic order,
//!   downloads ONCE (zero host/device leaks on every path).
//! * [`apply_pro_color_grade_cpu_fallback`] — honest pure-CPU offline preview approximation.
//! * [`solve_auto_balance_gpu`] — 1-click Auto Balance via `fdit_auto_balance_solve_f32`.

use serde::{Deserialize, Serialize};

use crate::cuda_rt::{DeviceBuf, global_cuda_runtime};
use crate::ffi::{
    DynamicEngine, EngineMode, FDIT_TONE_CURVE_MAX_KNOTS, FditColorMatchConfig,
    FditColorMatchStats, FditColorWheelsConfig, FditCrystalGradeConfig, FditDehazeClarityConfig,
    FditEditorialGradeConfig, FditFreqSepConfig, FditHighlightRecoveryConfig,
    FditHslSelectiveConfig, FditLensOpticsConfig, FditLocalTonemapConfig, FditOutputSharpenConfig,
    FditSkinRetouchConfig, FditToneCurveConfig, FditVision3GrainConfig, FditWhiteBalanceConfig,
};
use crate::lens_match::{LensMatchPreset, lens_match_config_for_preset};
use crate::qwen21_sculpt::{OpticalSculptPreset, optical_sculpt_config_for_preset};
use crate::v8_skin_roi::{SkinBlotchV8Preset, skin_blotch_v8_config_for_preset};

// ---------------------------------------------------------------------------
// 1. ProColorGrade DTO (exact identity default + partial-JSON serde)
// ---------------------------------------------------------------------------

const fn d_one() -> f32 {
    1.0
}

const fn d_6500() -> f32 {
    6500.0
}

const fn d_chroma_scale_8() -> [f32; 8] {
    [1.0; 8]
}

const fn d_unit_3() -> [f32; 3] {
    [1.0; 3]
}

const fn d_cm_luma() -> f32 {
    0.8
}

const fn d_cm_chroma() -> f32 {
    0.85
}

const fn d_cm_contrast() -> f32 {
    0.7
}

const fn d_grain_size() -> f32 {
    1.4
}

/// Full pro darkroom grade: white balance, exposure & light, master/R/G/B tone curves, 8-band
/// OKLCh HSL selective, 3-way ASC-CDL color wheels + split tone, reference-shot color match,
/// crystal/editorial grades, and the complete portrait/sculpt/optics chain. `Default` is the exact
/// identity/no-op grade; every field carries `#[serde(default = ...)]` so partial JSON works.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProColorGrade {
    // ---- White Balance ----
    #[serde(default)]
    pub wb_enabled: bool,
    #[serde(default = "d_6500")]
    pub src_kelvin: f32,
    #[serde(default = "d_6500")]
    pub dst_kelvin: f32,
    #[serde(default)]
    pub tint_duv: f32,
    #[serde(default = "d_one")]
    pub wb_preserve_luma: f32,
    #[serde(default = "d_one")]
    pub wb_opacity: f32,
    // ---- Exposure & Light ----
    #[serde(default)]
    pub exposure_ev: f32,
    #[serde(default = "d_one")]
    pub contrast: f32,
    #[serde(default = "d_one")]
    pub saturation: f32,
    #[serde(default)]
    pub highlight_compress: f32,
    #[serde(default)]
    pub shadow_lift: f32,
    #[serde(default)]
    pub dehaze_strength: f32,
    #[serde(default)]
    pub clarity_strength: f32,
    #[serde(default)]
    pub local_shadow_recover: f32,
    #[serde(default)]
    pub local_highlight_recover: f32,
    #[serde(default)]
    pub local_detail_boost: f32,
    // ---- Tone Curve (Master / R / G / B) ----
    #[serde(default)]
    pub curve_enabled: bool,
    #[serde(default)]
    pub curve_master: Vec<[f32; 2]>,
    #[serde(default)]
    pub curve_red: Vec<[f32; 2]>,
    #[serde(default)]
    pub curve_green: Vec<[f32; 2]>,
    #[serde(default)]
    pub curve_blue: Vec<[f32; 2]>,
    #[serde(default)]
    pub curve_preserve_chroma: bool,
    #[serde(default = "d_one")]
    pub curve_opacity: f32,
    // ---- 8-Band OKLCh HSL Selective ----
    #[serde(default)]
    pub hsl_enabled: bool,
    #[serde(default)]
    pub hsl_hue_shift_deg: [f32; 8],
    #[serde(default = "d_chroma_scale_8")]
    pub hsl_chroma_scale: [f32; 8],
    #[serde(default)]
    pub hsl_luma_shift: [f32; 8],
    #[serde(default = "d_one")]
    pub hsl_opacity: f32,
    // ---- 3-Way Color Wheels (ASC-CDL + Split Tone) ----
    #[serde(default)]
    pub wheels_enabled: bool,
    #[serde(default = "d_unit_3")]
    pub slope: [f32; 3],
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default = "d_unit_3")]
    pub power: [f32; 3],
    #[serde(default)]
    pub shadow_tint: [f32; 2],
    #[serde(default)]
    pub mid_tint: [f32; 2],
    #[serde(default)]
    pub high_tint: [f32; 2],
    #[serde(default)]
    pub split_balance: f32,
    #[serde(default = "d_one")]
    pub wheels_opacity: f32,
    // ---- Color Match (Reference Shot) ----
    #[serde(default)]
    pub color_match_ref_shot_id: Option<String>,
    #[serde(default = "d_cm_luma")]
    pub color_match_luma: f32,
    #[serde(default = "d_cm_chroma")]
    pub color_match_chroma: f32,
    #[serde(default = "d_cm_contrast")]
    pub color_match_contrast: f32,
    #[serde(default)]
    pub color_match_opacity: f32,
    // ---- Editorial & Crystal Grade ----
    #[serde(default)]
    pub crystal_strength: f32,
    #[serde(default)]
    pub editorial_strength: f32,
    // ---- Portrait, Sculpt & Optics ----
    #[serde(default)]
    pub optical_sculpt_preset: Option<String>,
    #[serde(default)]
    pub optical_sculpt_opacity: f32,
    #[serde(default)]
    pub freq_sep_smooth: f32,
    #[serde(default)]
    pub freq_sep_clarity: f32,
    #[serde(default)]
    pub skin_retouch_smooth: f32,
    #[serde(default)]
    pub skin_retouch_shine: f32,
    #[serde(default)]
    pub skin_blotch_preset: Option<String>,
    #[serde(default)]
    pub skin_blotch_opacity: f32,
    #[serde(default)]
    pub lens_match_preset: Option<String>,
    #[serde(default)]
    pub lens_match_opacity: f32,
    #[serde(default)]
    pub vignette_amount: f32,
    #[serde(default)]
    pub ca_red_cyan: f32,
    #[serde(default)]
    pub ca_blue_yellow: f32,
    #[serde(default)]
    pub halation_strength: f32,
    #[serde(default)]
    pub sharpen_micro: f32,
    #[serde(default)]
    pub sharpen_macro: f32,
    #[serde(default)]
    pub grain_amount: f32,
    #[serde(default = "d_grain_size")]
    pub grain_size_px: f32,
}

impl Default for ProColorGrade {
    /// Exact identity / no-op grade (every stage inactive or neutral).
    fn default() -> Self {
        Self {
            wb_enabled: false,
            src_kelvin: 6500.0,
            dst_kelvin: 6500.0,
            tint_duv: 0.0,
            wb_preserve_luma: 1.0,
            wb_opacity: 1.0,
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            highlight_compress: 0.0,
            shadow_lift: 0.0,
            dehaze_strength: 0.0,
            clarity_strength: 0.0,
            local_shadow_recover: 0.0,
            local_highlight_recover: 0.0,
            local_detail_boost: 0.0,
            curve_enabled: false,
            curve_master: Vec::new(),
            curve_red: Vec::new(),
            curve_green: Vec::new(),
            curve_blue: Vec::new(),
            curve_preserve_chroma: false,
            curve_opacity: 1.0,
            hsl_enabled: false,
            hsl_hue_shift_deg: [0.0; 8],
            hsl_chroma_scale: [1.0; 8],
            hsl_luma_shift: [0.0; 8],
            hsl_opacity: 1.0,
            wheels_enabled: false,
            slope: [1.0; 3],
            offset: [0.0; 3],
            power: [1.0; 3],
            shadow_tint: [0.0; 2],
            mid_tint: [0.0; 2],
            high_tint: [0.0; 2],
            split_balance: 0.0,
            wheels_opacity: 1.0,
            color_match_ref_shot_id: None,
            color_match_luma: 0.8,
            color_match_chroma: 0.85,
            color_match_contrast: 0.7,
            color_match_opacity: 0.0,
            crystal_strength: 0.0,
            editorial_strength: 0.0,
            optical_sculpt_preset: None,
            optical_sculpt_opacity: 0.0,
            freq_sep_smooth: 0.0,
            freq_sep_clarity: 0.0,
            skin_retouch_smooth: 0.0,
            skin_retouch_shine: 0.0,
            skin_blotch_preset: None,
            skin_blotch_opacity: 0.0,
            lens_match_preset: None,
            lens_match_opacity: 0.0,
            vignette_amount: 0.0,
            ca_red_cyan: 0.0,
            ca_blue_yellow: 0.0,
            halation_strength: 0.0,
            sharpen_micro: 0.0,
            sharpen_macro: 0.0,
            grain_amount: 0.0,
            grain_size_px: 1.4,
        }
    }
}

/// Fail-closed single-range gate: rejects NaN / Inf before any comparison (NaN comparisons are
/// always false) and enforces the closed `[lo, hi]` window.
fn check_range(name: &str, value: f32, lo: f32, hi: f32) -> Result<(), crate::ServiceError> {
    if !value.is_finite() || value < lo || value > hi {
        return Err(crate::ServiceError::InvalidRequest(format!(
            "pro color grade: {name}={value} must be finite and within [{lo}, {hi}]"
        )));
    }
    Ok(())
}

impl ProColorGrade {
    /// `true` when every field equals the exact identity default (no stage can alter pixels).
    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }

    /// Fail-closed validation of the ENTIRE grade: every float must be finite and inside its
    /// documented closed range; tone-curve knot lists must satisfy the C ABI contract (2..=16 knots,
    /// strictly increasing x with endpoints exactly `{0, 1}`, y in `[0, 1]`). Rejects NaN / Inf /
    /// out-of-range values so no bad config ever reaches the CUDA kernels.
    pub fn validate(&self) -> Result<(), crate::ServiceError> {
        check_range("src_kelvin", self.src_kelvin, 2000.0, 25000.0)?;
        check_range("dst_kelvin", self.dst_kelvin, 2000.0, 25000.0)?;
        check_range("tint_duv", self.tint_duv, -0.05, 0.05)?;
        check_range("wb_preserve_luma", self.wb_preserve_luma, 0.0, 1.0)?;
        check_range("wb_opacity", self.wb_opacity, 0.0, 1.0)?;
        check_range("exposure_ev", self.exposure_ev, -8.0, 8.0)?;
        check_range("contrast", self.contrast, 0.25, 2.5)?;
        check_range("saturation", self.saturation, 0.0, 2.5)?;
        check_range("highlight_compress", self.highlight_compress, 0.0, 1.0)?;
        check_range("shadow_lift", self.shadow_lift, -0.5, 0.5)?;
        check_range("dehaze_strength", self.dehaze_strength, -1.0, 1.0)?;
        check_range("clarity_strength", self.clarity_strength, 0.0, 1.0)?;
        check_range("local_shadow_recover", self.local_shadow_recover, 0.0, 1.0)?;
        check_range(
            "local_highlight_recover",
            self.local_highlight_recover,
            0.0,
            1.0,
        )?;
        check_range("local_detail_boost", self.local_detail_boost, 0.0, 1.0)?;
        check_range("curve_opacity", self.curve_opacity, 0.0, 1.0)?;
        for (i, v) in self.hsl_hue_shift_deg.iter().enumerate() {
            check_range(&format!("hsl_hue_shift_deg[{i}]"), *v, -45.0, 45.0)?;
        }
        for (i, v) in self.hsl_chroma_scale.iter().enumerate() {
            check_range(&format!("hsl_chroma_scale[{i}]"), *v, 0.0, 2.0)?;
        }
        for (i, v) in self.hsl_luma_shift.iter().enumerate() {
            check_range(&format!("hsl_luma_shift[{i}]"), *v, -0.30, 0.30)?;
        }
        check_range("hsl_opacity", self.hsl_opacity, 0.0, 1.0)?;
        for (i, v) in self.slope.iter().enumerate() {
            check_range(&format!("slope[{i}]"), *v, 0.2, 4.0)?;
        }
        for (i, v) in self.offset.iter().enumerate() {
            check_range(&format!("offset[{i}]"), *v, -0.5, 0.5)?;
        }
        for (i, v) in self.power.iter().enumerate() {
            check_range(&format!("power[{i}]"), *v, 0.2, 4.0)?;
        }
        for (name, pair) in [
            ("shadow_tint", self.shadow_tint),
            ("mid_tint", self.mid_tint),
            ("high_tint", self.high_tint),
        ] {
            for (j, v) in pair.iter().enumerate() {
                check_range(&format!("{name}[{j}]"), *v, -1.0, 1.0)?;
            }
        }
        check_range("split_balance", self.split_balance, -1.0, 1.0)?;
        check_range("wheels_opacity", self.wheels_opacity, 0.0, 1.0)?;
        check_range("color_match_luma", self.color_match_luma, 0.0, 1.0)?;
        check_range("color_match_chroma", self.color_match_chroma, 0.0, 1.0)?;
        check_range("color_match_contrast", self.color_match_contrast, 0.0, 1.0)?;
        check_range("color_match_opacity", self.color_match_opacity, 0.0, 1.0)?;
        check_range("crystal_strength", self.crystal_strength, 0.0, 2.0)?;
        check_range("editorial_strength", self.editorial_strength, 0.0, 1.0)?;
        check_range(
            "optical_sculpt_opacity",
            self.optical_sculpt_opacity,
            0.0,
            1.0,
        )?;
        check_range("freq_sep_smooth", self.freq_sep_smooth, 0.0, 1.0)?;
        check_range("freq_sep_clarity", self.freq_sep_clarity, 0.0, 1.0)?;
        check_range("skin_retouch_smooth", self.skin_retouch_smooth, 0.0, 1.0)?;
        check_range("skin_retouch_shine", self.skin_retouch_shine, 0.0, 1.0)?;
        check_range("skin_blotch_opacity", self.skin_blotch_opacity, 0.0, 1.0)?;
        check_range("lens_match_opacity", self.lens_match_opacity, 0.0, 1.0)?;
        check_range("vignette_amount", self.vignette_amount, -1.0, 1.0)?;
        check_range("ca_red_cyan", self.ca_red_cyan, -1.0, 1.0)?;
        check_range("ca_blue_yellow", self.ca_blue_yellow, -1.0, 1.0)?;
        check_range("halation_strength", self.halation_strength, 0.0, 1.0)?;
        check_range("sharpen_micro", self.sharpen_micro, 0.0, 3.0)?;
        check_range("sharpen_macro", self.sharpen_macro, 0.0, 2.0)?;
        check_range("grain_amount", self.grain_amount, 0.0, 2.0)?;
        check_range("grain_size_px", self.grain_size_px, 0.5, 5.0)?;

        validate_curve("curve_master", &self.curve_master)?;
        validate_curve("curve_red", &self.curve_red)?;
        validate_curve("curve_green", &self.curve_green)?;
        validate_curve("curve_blue", &self.curve_blue)?;
        Ok(())
    }
}

/// Validate one tone-curve knot list against the `fdit_tone_curve.h` contract: 2..=16 knots, all
/// finite, x strictly increasing with endpoints exactly `{0, 1}`, y inside `[0, 1]`.
fn validate_curve(name: &str, knots: &[[f32; 2]]) -> Result<(), crate::ServiceError> {
    if knots.is_empty() {
        return Ok(());
    }
    if knots.len() > FDIT_TONE_CURVE_MAX_KNOTS {
        return Err(crate::ServiceError::InvalidRequest(format!(
            "pro color grade: {name} has {} knots (> {FDIT_TONE_CURVE_MAX_KNOTS})",
            knots.len()
        )));
    }
    let mut prev_x = f32::NEG_INFINITY;
    for (i, k) in knots.iter().enumerate() {
        if !k[0].is_finite() || !k[1].is_finite() {
            return Err(crate::ServiceError::InvalidRequest(format!(
                "pro color grade: {name}[{i}] contains NaN/Inf"
            )));
        }
        if k[0] <= prev_x {
            return Err(crate::ServiceError::InvalidRequest(format!(
                "pro color grade: {name} x must be strictly increasing at knot {i}"
            )));
        }
        prev_x = k[0];
        if !(0.0..=1.0).contains(&k[1]) {
            return Err(crate::ServiceError::InvalidRequest(format!(
                "pro color grade: {name}[{i}] y={} must be within [0, 1]",
                k[1]
            )));
        }
    }
    if knots.first().is_none_or(|k| k[0] != 0.0) || knots.last().is_none_or(|k| k[0] != 1.0) {
        return Err(crate::ServiceError::InvalidRequest(format!(
            "pro color grade: {name} endpoints must be exactly x[0]=0 and x[N-1]=1"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Live 256-bin RGB histogram
// ---------------------------------------------------------------------------

/// Live 256-bin per-channel + luma histogram of an sRGB u8 image with clipping statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbHistogram256 {
    #[serde(with = "hist_arr")]
    pub r: [u32; 256],
    #[serde(with = "hist_arr")]
    pub g: [u32; 256],
    #[serde(with = "hist_arr")]
    pub b: [u32; 256],
    #[serde(with = "hist_arr")]
    pub luma: [u32; 256],
    /// Mean Rec.709 luma over all pixels (0 when empty).
    pub mean_luma: f32,
    /// Percent of pixels whose three channels are ALL `<= 1` (crushed blacks).
    pub clipped_black_pct: f32,
    /// Percent of pixels whose three channels are ALL `>= 254` (blown whites).
    pub clipped_white_pct: f32,
}

impl Default for RgbHistogram256 {
    fn default() -> Self {
        Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
            luma: [0; 256],
            mean_luma: 0.0,
            clipped_black_pct: 0.0,
            clipped_white_pct: 0.0,
        }
    }
}

/// Serde shim for the four `[u32; 256]` histogram bins (serde only implements arrays up to 32):
/// serialized as plain JSON sequences, deserialized fail-closed into exactly-256 arrays.
mod hist_arr {
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    pub fn serialize<S: Serializer>(v: &[u32; 256], s: S) -> Result<S::Ok, S::Error> {
        v.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u32; 256], D::Error> {
        let v = Vec::<u32>::deserialize(d)?;
        v.try_into()
            .map_err(|_| Error::custom("histogram bin array must have exactly 256 entries"))
    }
}

/// Compute the live 256-bin RGB + Rec.709 luma histogram over interleaved sRGB u8 pixels (any whole
/// number of RGB triples; trailing partial triples are ignored). Luma bins use rounded Rec.709.
pub fn compute_rgb_histogram(rgb8: &[u8]) -> RgbHistogram256 {
    let mut hist = RgbHistogram256::default();
    let px = rgb8.len() / 3;
    if px == 0 {
        return hist;
    }
    let mut luma_sum = 0f64;
    let mut black_clip = 0u32;
    let mut white_clip = 0u32;
    for chunk in rgb8.as_chunks::<3>().0 {
        let r = chunk[0];
        let g = chunk[1];
        let b = chunk[2];
        hist.r[r as usize] += 1;
        hist.g[g as usize] += 1;
        hist.b[b as usize] += 1;
        let luma = (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b))
            .round()
            .clamp(0.0, 255.0) as usize;
        hist.luma[luma] += 1;
        luma_sum += luma as f64;
        if r <= 1 && g <= 1 && b <= 1 {
            black_clip += 1;
        }
        if r >= 254 && g >= 254 && b >= 254 {
            white_clip += 1;
        }
    }
    hist.mean_luma = (luma_sum / px as f64) as f32;
    let total = px as f32;
    hist.clipped_black_pct = 100.0 * black_clip as f32 / total;
    hist.clipped_white_pct = 100.0 * white_clip as f32 / total;
    hist
}

// ---------------------------------------------------------------------------
// 3. DTOs for the render / auto-balance surfaces
// ---------------------------------------------------------------------------

/// Result of the GPU Auto Balance solver (`fdit_auto_balance_solve_f32`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoBalanceResult {
    /// Per-channel Bradford white-balance gains actually applied by the solver.
    pub wb_gain: [f32; 3],
    /// Multiplicative exposure scale the solver recommends.
    pub exposure_scale: f32,
    /// `log2(exposure_scale)` in stops (0.0 when the scale is non-positive / non-finite).
    pub exposure_ev_suggested: f32,
    pub measured_p05: f32,
    pub measured_p50: f32,
    pub measured_p95_skin: f32,
    pub valid_pixels: i32,
    pub skin_pixels: i32,
    /// Real wall latency of the solve (never faked offline).
    pub elapsed_ms: f64,
}

/// Encoded binary result of a full Pro Color Grade render pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProGradeRenderResponse {
    pub bytes: Vec<u8>,
    /// MIME type matching the requested [`PreviewFormat`](crate::PreviewFormat).
    pub content_type: &'static str,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub engine_mode: EngineMode,
    pub histogram: RgbHistogram256,
    /// Names of the stages that actually ran, in photographic order.
    pub stages_run: Vec<String>,
}

/// Linear-f32 output of [`apply_pro_color_grade_gpu`] plus the stage trace.
#[derive(Debug, Clone)]
pub struct ProGradeGpuOutput {
    pub rgb_f32: Vec<f32>,
    pub stages_run: Vec<String>,
}

// ---------------------------------------------------------------------------
// 4. GPU runner (ping-pong RAII device buffers, single upload / single download)
// ---------------------------------------------------------------------------

/// Ping-pong pair of device buffers: every stage reads `cur` and writes `alt`, then swaps.
struct PingPongBufs {
    cur: DeviceBuf,
    alt: DeviceBuf,
}

impl PingPongBufs {
    fn src_ptr(&self) -> *const f32 {
        self.cur.as_ptr() as *const f32
    }

    fn dst_ptr(&mut self) -> *mut f32 {
        self.alt.as_mut_ptr() as *mut f32
    }

    fn swap(&mut self) {
        std::mem::swap(&mut self.cur, &mut self.alt);
    }

    fn download(&self, elems: usize) -> Result<Vec<f32>, crate::ServiceError> {
        let mut out = vec![0.0f32; elems];
        // SAFETY: byte length is exactly `elems * 4`; f32/u8 share layout, size, alignment.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, elems * 4) };
        self.cur
            .copy_to_host(bytes)
            .map_err(|e| crate::ServiceError::Engine(format!("dst D2H copy failed: {e}")))?;
        Ok(out)
    }
}

/// Map a C ABI return code to a typed [`crate::ServiceError`].
fn map_rc(name: &str, rc: i32) -> crate::ServiceError {
    crate::ServiceError::Engine(format!(
        "{name} failed (rc={rc}): {}",
        match rc {
            -1 => "NULL required argument",
            -2 => "invalid dims / config / buffer overlap / alignment",
            -3 => "CUDA runtime failure",
            _ => "unknown error",
        }
    ))
}

/// Validate `(width, height, linear_rgb_f32)` and return `(pixels, w_i32, h_i32, rgb_bytes)`.
fn validate_image(
    tag: &str,
    linear_rgb_f32: &[f32],
    width: u32,
    height: u32,
) -> Result<(usize, i32, i32, usize), crate::ServiceError> {
    if width == 0 || height == 0 {
        return Err(crate::ServiceError::InvalidRequest(format!(
            "{tag}: dims {width}x{height} must both be > 0"
        )));
    }
    let px_total = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            crate::ServiceError::InvalidRequest(format!("{tag}: width * height overflows"))
        })?;
    let px = usize::try_from(px_total).map_err(|_| {
        crate::ServiceError::InvalidRequest(format!("{tag}: dims exceed address space"))
    })?;
    let rgb_elems = px.checked_mul(3).ok_or_else(|| {
        crate::ServiceError::InvalidRequest(format!("{tag}: pixel count overflows"))
    })?;
    if linear_rgb_f32.len() != rgb_elems {
        return Err(crate::ServiceError::InvalidRequest(format!(
            "{tag}: rgb len {} != width*height*3 {rgb_elems}",
            linear_rgb_f32.len()
        )));
    }
    let rgb_bytes = rgb_elems.checked_mul(4).ok_or_else(|| {
        crate::ServiceError::InvalidRequest(format!(
            "{tag}: image too large for this address space"
        ))
    })?;
    Ok((px, width as i32, height as i32, rgb_bytes))
}

/// Reinterpret an f32 slice as bytes for [`DeviceBuf`] transfers.
fn f32_slice_as_u8(elems: &[f32]) -> &[u8] {
    // SAFETY: byte length is exactly `elems.len() * 4`; f32/u8 share layout, size, alignment.
    unsafe { std::slice::from_raw_parts(elems.as_ptr() as *const u8, elems.len() * 4) }
}

/// Normalize a preset string (lowercase, separators stripped) for fail-closed preset matching.
fn normalize_preset(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn optical_sculpt_preset_for(name: &str) -> Result<OpticalSculptPreset, crate::ServiceError> {
    match normalize_preset(name).as_str() {
        "off" => Ok(OpticalSculptPreset::Off),
        "d2editorial" | "editorial" => Ok(OpticalSculptPreset::D2Editorial),
        "d3dramatic" | "dramatic" => Ok(OpticalSculptPreset::D3Dramatic),
        other => Err(crate::ServiceError::InvalidRequest(format!(
            "unknown optical sculpt preset '{other}'"
        ))),
    }
}

fn lens_match_preset_for(name: &str) -> Result<LensMatchPreset, crate::ServiceError> {
    match normalize_preset(name).as_str() {
        "off" => Ok(LensMatchPreset::Off),
        "wide13to27pro" | "wide13to27" => Ok(LensMatchPreset::Wide13To27Pro),
        "subtlenatural" => Ok(LensMatchPreset::SubtleNatural),
        other => Err(crate::ServiceError::InvalidRequest(format!(
            "unknown lens match preset '{other}'"
        ))),
    }
}

fn skin_blotch_preset_for(name: &str) -> Result<SkinBlotchV8Preset, crate::ServiceError> {
    match normalize_preset(name).as_str() {
        "off" => Ok(SkinBlotchV8Preset::Off),
        "standard" => Ok(SkinBlotchV8Preset::Standard),
        "angeltan" => Ok(SkinBlotchV8Preset::AngelTan),
        other => Err(crate::ServiceError::InvalidRequest(format!(
            "unknown skin blotch preset '{other}'"
        ))),
    }
}

/// Build a [`FditToneCurveConfig`] channel from a validated knot list (padded to the ABI array).
/// An EMPTY knot list yields the identity 2-knot channel with `enabled = 0`: `fdit_channel_valid`
/// requires `num_knots >= 2` even for disabled channels (rc=-2 otherwise on the live engine).
fn curve_channel(knots: &[[f32; 2]], enabled: bool) -> crate::ffi::FditCurveChannel {
    if knots.is_empty() {
        let mut x = [0.0f32; FDIT_TONE_CURVE_MAX_KNOTS];
        let mut y = [0.0f32; FDIT_TONE_CURVE_MAX_KNOTS];
        x[1] = 1.0;
        y[1] = 1.0;
        return crate::ffi::FditCurveChannel {
            num_knots: 2,
            x,
            y,
            enabled: 0,
        };
    }
    let mut x = [0.0f32; FDIT_TONE_CURVE_MAX_KNOTS];
    let mut y = [0.0f32; FDIT_TONE_CURVE_MAX_KNOTS];
    for (i, k) in knots.iter().enumerate().take(FDIT_TONE_CURVE_MAX_KNOTS) {
        x[i] = k[0];
        y[i] = k[1];
    }
    crate::ffi::FditCurveChannel {
        num_knots: i32::try_from(knots.len()).unwrap_or(0),
        x,
        y,
        enabled: i32::from(enabled && !knots.is_empty()),
    }
}

/// Run the full Pro Color Grade chain on the GPU: ONE HtoD upload of the linear RGB f32 into a
/// ping-pong RAII [`DeviceBuf`] pair (plus an optional reference-shot linear RGB buffer for color
/// match), ONLY active stages in photographic order via the exact C ABI symbols (every stage seeds
/// its config through `*_default_config` first and sets `input_is_linear` / `is_linear = 1`), then
/// ONE D2H download. Zero host/device leaks on every path (normal, error, cancel alike).
pub fn apply_pro_color_grade_gpu(
    engine: &DynamicEngine,
    linear_rgb_f32: &[f32],
    width: u32,
    height: u32,
    grade: &ProColorGrade,
    ref_shot_linear: Option<(&[f32], u32, u32)>,
) -> Result<ProGradeGpuOutput, crate::ServiceError> {
    grade.validate()?;
    let (px, w, h, rgb_bytes) = validate_image("pro color grade", linear_rgb_f32, width, height)?;

    let pc = engine.photo_color_optics()?;
    let rt = global_cuda_runtime()
        .ok_or_else(|| crate::ServiceError::Engine("no CUDA runtime available".into()))?;

    // ---- Single HtoD upload into the ping-pong pair ----
    let mut pp = PingPongBufs {
        cur: DeviceBuf::alloc(rt.clone(), rgb_bytes)
            .map_err(|e| crate::ServiceError::Engine(format!("src alloc failed: {e}")))?,
        alt: DeviceBuf::alloc(rt.clone(), rgb_bytes)
            .map_err(|e| crate::ServiceError::Engine(format!("dst alloc failed: {e}")))?,
    };
    pp.cur
        .copy_from_host(f32_slice_as_u8(linear_rgb_f32))
        .map_err(|e| crate::ServiceError::Engine(format!("src HtoD copy failed: {e}")))?;

    // Optional reference-shot buffer for color match (independent dims; measured with its own w/h).
    let mut d_ref: Option<DeviceBuf> = None;
    let mut ref_dims: Option<(i32, i32)> = None;
    let color_match_active =
        grade.color_match_ref_shot_id.is_some() && grade.color_match_opacity > 0.0;
    if color_match_active {
        let (ref_rgb, ref_w, ref_h) = ref_shot_linear.ok_or_else(|| {
            crate::ServiceError::MissingAsset("color match reference shot linear RGB".into())
        })?;
        let (_rpx, rw, rh, ref_bytes) =
            validate_image("pro color grade ref", ref_rgb, ref_w, ref_h)?;
        let mut buf = DeviceBuf::alloc(rt.clone(), ref_bytes)
            .map_err(|e| crate::ServiceError::Engine(format!("ref alloc failed: {e}")))?;
        buf.copy_from_host(f32_slice_as_u8(ref_rgb))
            .map_err(|e| crate::ServiceError::Engine(format!("ref HtoD copy failed: {e}")))?;
        d_ref = Some(buf);
        ref_dims = Some((rw, rh));
    }

    let mut stages_run: Vec<String> = Vec::new();

    // SAFETY contract for every launch below: both device pointers are live allocations of the
    // validated size, every cfg is a live validated stack struct seeded through its C ABI
    // `*_default_config`, NULL stream == default stream, and optional mask planes are NULL. All
    // kernels run in-order on the default stream; a single `device_synchronize` BELOW orders them
    // before the D2H download and before any buffer drop.

    // ---- Stage 1: White Balance (Bradford CAT16) ----
    if grade.wb_enabled && grade.wb_opacity > 0.0 {
        let mut cfg = FditWhiteBalanceConfig {
            src_kelvin: 0.0,
            dst_kelvin: 0.0,
            tint_duv: 0.0,
            preserve_luma: 0.0,
            highlight_desat: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 2],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.white_balance_default_config)(&mut cfg) };
        cfg.src_kelvin = grade.src_kelvin;
        cfg.dst_kelvin = grade.dst_kelvin;
        cfg.tint_duv = grade.tint_duv;
        cfg.preserve_luma = grade.wb_preserve_luma;
        cfg.opacity = grade.wb_opacity;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.white_balance_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_white_balance_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("white_balance".into());
    }

    // ---- Stage 2: Exposure EV + Contrast + Saturation (+ merged wheels when enabled) ----
    let ev_gain = if grade.exposure_ev != 0.0 {
        grade.exposure_ev.exp2()
    } else {
        1.0
    };
    let wheels_active = grade.wheels_enabled && grade.wheels_opacity > 0.0;
    let light_active = grade.exposure_ev != 0.0 || grade.contrast != 1.0 || grade.saturation != 1.0;
    if wheels_active || light_active {
        let mut cfg = FditColorWheelsConfig {
            slope: [0.0; 3],
            offset: [0.0; 3],
            power: [0.0; 3],
            saturation: 0.0,
            contrast: 0.0,
            pivot: 0.0,
            shadow_tint_a: 0.0,
            shadow_tint_b: 0.0,
            mid_tint_a: 0.0,
            mid_tint_b: 0.0,
            high_tint_a: 0.0,
            high_tint_b: 0.0,
            split_balance: 0.0,
            opacity: 0.0,
            protect_thresh: 0.0,
            invert_mask: 0,
            input_is_linear: 0,
            reserved: 0,
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.color_wheels_default_config)(&mut cfg) };
        for i in 0..3 {
            // Exposure EV gain multiplies the slope; clamp into the C ABI's [0.1, 4.0] window.
            cfg.slope[i] =
                ((if wheels_active { grade.slope[i] } else { 1.0 }) * ev_gain).clamp(0.1, 4.0);
            cfg.power[i] = if wheels_active { grade.power[i] } else { 1.0 };
            cfg.offset[i] = if wheels_active { grade.offset[i] } else { 0.0 };
        }
        // Split-tone tints map the DTO's [-1, 1] window into the C ABI's [-0.15, 0.15] window.
        cfg.shadow_tint_a = if wheels_active {
            grade.shadow_tint[0] * 0.15
        } else {
            cfg.shadow_tint_a
        };
        cfg.shadow_tint_b = if wheels_active {
            grade.shadow_tint[1] * 0.15
        } else {
            cfg.shadow_tint_b
        };
        cfg.mid_tint_a = if wheels_active {
            grade.mid_tint[0] * 0.15
        } else {
            cfg.mid_tint_a
        };
        cfg.mid_tint_b = if wheels_active {
            grade.mid_tint[1] * 0.15
        } else {
            cfg.mid_tint_b
        };
        cfg.high_tint_a = if wheels_active {
            grade.high_tint[0] * 0.15
        } else {
            cfg.high_tint_a
        };
        cfg.high_tint_b = if wheels_active {
            grade.high_tint[1] * 0.15
        } else {
            cfg.high_tint_b
        };
        // split_balance must stay inside the C ABI's [0.15, 0.85] window: keep the default when
        // inactive, else map the DTO's [-1, 1] onto (0.5 +/- 0.35).
        cfg.split_balance = if wheels_active {
            (0.5 + 0.35 * grade.split_balance).clamp(0.15, 0.85)
        } else {
            cfg.split_balance
        };
        cfg.saturation = grade.saturation;
        cfg.contrast = grade.contrast;
        cfg.opacity = if wheels_active {
            grade.wheels_opacity
        } else {
            1.0
        };
        cfg.input_is_linear = 1;
        let rc = unsafe {
            (pc.color_wheels_apply_rgb_f32)(
                pp.src_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                pp.dst_ptr(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_color_wheels_apply_rgb_f32", rc));
        }
        pp.swap();
        stages_run.push("exposure_light".into());
    }

    // ---- Stage 3: Highlight compress + Shadow lift ----
    if grade.highlight_compress != 0.0 || grade.shadow_lift != 0.0 {
        let mut cfg = FditHighlightRecoveryConfig {
            highlight_compress: 0.0,
            highlight_pivot: 0.0,
            rolloff_knee: 0.0,
            shadow_lift: 0.0,
            shadow_pivot: 0.0,
            shadow_hue_deg: 0.0,
            shadow_sat: 0.0,
            highlight_hue_deg: 0.0,
            highlight_sat: 0.0,
            split_balance: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 3],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.highlight_recovery_default_config)(&mut cfg) };
        cfg.highlight_compress = grade.highlight_compress;
        cfg.shadow_lift = grade.shadow_lift;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.highlight_recovery_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_highlight_recovery_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("highlight_recovery".into());
    }

    // ---- Stage 4: Dehaze + Clarity ----
    if grade.dehaze_strength != 0.0 || grade.clarity_strength != 0.0 {
        let mut cfg = FditDehazeClarityConfig {
            dehaze_strength: 0.0,
            local_contrast: 0.0,
            radius_px: 0,
            guided_eps: 0.0,
            airlight_override: 0.0,
            min_transmission: 0.0,
            highlight_protect: 0.0,
            shadow_protect: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 1],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.dehaze_clarity_default_config)(&mut cfg) };
        cfg.dehaze_strength = grade.dehaze_strength;
        cfg.local_contrast = grade.clarity_strength;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.dehaze_clarity_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_dehaze_clarity_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("dehaze_clarity".into());
    }

    // ---- Stage 5: Local tonemap (shadow / highlight recover + detail boost) ----
    if grade.local_shadow_recover != 0.0
        || grade.local_highlight_recover != 0.0
        || grade.local_detail_boost != 0.0
    {
        let mut cfg = FditLocalTonemapConfig {
            shadow_recover: 0.0,
            highlight_recover: 0.0,
            detail_boost: 0.0,
            radius_px: 0,
            guided_eps: 0.0,
            black_anchor: 0.0,
            chroma_preserve: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 2],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.local_tonemap_default_config)(&mut cfg) };
        cfg.shadow_recover = grade.local_shadow_recover;
        cfg.highlight_recover = grade.local_highlight_recover;
        cfg.detail_boost = grade.local_detail_boost;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.local_tonemap_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_local_tonemap_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("local_tonemap".into());
    }

    // ---- Stage 6: Tone curve (Master / R / G / B) ----
    let curve_any = !grade.curve_master.is_empty()
        || !grade.curve_red.is_empty()
        || !grade.curve_green.is_empty()
        || !grade.curve_blue.is_empty();
    if grade.curve_enabled && grade.curve_opacity > 0.0 && curve_any {
        let mut cfg = FditToneCurveConfig {
            master: curve_channel(&[], false),
            red: curve_channel(&[], false),
            green: curve_channel(&[], false),
            blue: curve_channel(&[], false),
            opacity: 0.0,
            protect_thresh: 0.0,
            preserve_chroma: 0,
            invert_mask: 0,
            input_is_linear: 0,
            reserved: 0,
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.tone_curve_default_config)(&mut cfg) };
        cfg.master = curve_channel(&grade.curve_master, true);
        cfg.red = curve_channel(&grade.curve_red, true);
        cfg.green = curve_channel(&grade.curve_green, true);
        cfg.blue = curve_channel(&grade.curve_blue, true);
        cfg.opacity = grade.curve_opacity;
        cfg.preserve_chroma = i32::from(grade.curve_preserve_chroma);
        cfg.input_is_linear = 1;
        let rc = unsafe {
            (pc.tone_curve_apply_rgb_f32)(
                pp.src_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                pp.dst_ptr(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_tone_curve_apply_rgb_f32", rc));
        }
        pp.swap();
        stages_run.push("tone_curve".into());
    }

    // ---- Stage 7: 8-band OKLCh HSL selective ----
    if grade.hsl_enabled && grade.hsl_opacity > 0.0 {
        let mut cfg = FditHslSelectiveConfig {
            hue_shift_deg: [0.0; 8],
            chroma_scale: [0.0; 8],
            luma_shift: [0.0; 8],
            chroma_gate_lo: 0.0,
            chroma_gate_hi: 0.0,
            hk_density_k: 0.0,
            opacity: 0.0,
            protect_thresh: 0.0,
            invert_mask: 0,
            input_is_linear: 0,
            reserved: 0,
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.hsl_selective_default_config)(&mut cfg) };
        cfg.hue_shift_deg = grade.hsl_hue_shift_deg;
        cfg.chroma_scale = grade.hsl_chroma_scale;
        cfg.luma_shift = grade.hsl_luma_shift;
        cfg.opacity = grade.hsl_opacity;
        cfg.input_is_linear = 1;
        let rc = unsafe {
            (pc.hsl_selective_apply_rgb_f32)(
                pp.src_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                pp.dst_ptr(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_hsl_selective_apply_rgb_f32", rc));
        }
        pp.swap();
        stages_run.push("hsl_selective".into());
    }

    // ---- Stage 8: Color match against the reference shot (measured at its OWN dims) ----
    if color_match_active {
        let (rw, rh) = ref_dims.ok_or_else(|| {
            crate::ServiceError::Engine("color match reference dims missing".into())
        })?;
        let zero_stats = || FditColorMatchStats {
            mean_l: 0.0,
            std_l: 0.0,
            mean_a: 0.0,
            std_a: 0.0,
            mean_b: 0.0,
            std_b: 0.0,
            p05_l: 0.0,
            p50_l: 0.0,
            p95_l: 0.0,
            valid_pixels: 0,
            reserved: [0; 2],
        };
        let mut src_stats = zero_stats();
        let mut ref_stats = zero_stats();
        let rc_src = unsafe {
            (pc.color_match_measure_f32)(
                pp.src_ptr(),
                std::ptr::null(),
                w,
                h,
                1,
                0,
                &mut src_stats,
                std::ptr::null_mut(),
            )
        };
        if rc_src != 0 {
            return Err(map_rc("fdit_color_match_measure_f32(src)", rc_src));
        }
        let rc_ref = unsafe {
            (pc.color_match_measure_f32)(
                d_ref
                    .as_ref()
                    .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32),
                std::ptr::null(),
                rw,
                rh,
                1,
                0,
                &mut ref_stats,
                std::ptr::null_mut(),
            )
        };
        if rc_ref != 0 {
            return Err(map_rc("fdit_color_match_measure_f32(ref)", rc_ref));
        }
        let mut cfg = FditColorMatchConfig {
            luma_strength: 0.0,
            chroma_strength: 0.0,
            contrast_strength: 0.0,
            max_std_ratio: 0.0,
            preserve_blacks: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 2],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.color_match_default_config)(&mut cfg) };
        cfg.luma_strength = grade.color_match_luma;
        cfg.chroma_strength = grade.color_match_chroma;
        cfg.contrast_strength = grade.color_match_contrast;
        cfg.opacity = grade.color_match_opacity;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.color_match_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                w,
                h,
                &src_stats,
                &ref_stats,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_color_match_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("color_match".into());
    }

    // ---- Stage 9: Frequency separation (smooth / clarity) ----
    if grade.freq_sep_smooth != 0.0 || grade.freq_sep_clarity != 0.0 {
        let mut cfg = FditFreqSepConfig {
            pore_radius: 0,
            volume_radius: 0,
            low_smooth: 0.0,
            mid_clarity: 0.0,
            high_gain: 0.0,
            halo_clamp: 0.0,
            skin_mid_scale: 0.0,
            opacity: 0.0,
            protect_thresh: 0.0,
            input_is_linear: 0,
            reserved0: 0,
            reserved1: 0,
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.freq_sep_default_config)(&mut cfg) };
        cfg.low_smooth = grade.freq_sep_smooth;
        cfg.mid_clarity = grade.freq_sep_clarity;
        cfg.opacity = grade.freq_sep_smooth.max(grade.freq_sep_clarity);
        cfg.input_is_linear = 1;
        let ws_bytes = unsafe { (pc.freq_sep_workspace_bytes)(w, h) };
        let mut d_ws: Option<DeviceBuf> = if ws_bytes > 0 {
            Some(DeviceBuf::alloc(rt.clone(), ws_bytes).map_err(|e| {
                crate::ServiceError::Engine(format!("freq sep ws alloc failed: {e}"))
            })?)
        } else {
            None
        };
        let ws_ptr = d_ws
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32);
        let rc = unsafe {
            (pc.freq_sep_apply_rgb_f32)(
                pp.src_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                pp.dst_ptr(),
                ws_ptr,
                ws_bytes,
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_freq_sep_apply_rgb_f32", rc));
        }
        drop(d_ws);
        pp.swap();
        stages_run.push("freq_sep".into());
    }

    // ---- Stage 10: Optical sculpt preset (skipped when Off or zero opacity) ----
    if let Some(name) = &grade.optical_sculpt_preset {
        let preset = optical_sculpt_preset_for(name)?;
        if preset != OpticalSculptPreset::Off && grade.optical_sculpt_opacity > 0.0 {
            let cfg = optical_sculpt_config_for_preset(
                engine,
                preset,
                grade.optical_sculpt_opacity,
                true,
            )
            .map_err(crate::ServiceError::Engine)?;
            let rc = unsafe {
                (pc.optical_sculpt_apply_rgb_f32)(
                    pp.src_ptr(),
                    std::ptr::null(),
                    pp.dst_ptr(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_optical_sculpt_apply_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("optical_sculpt".into());
        }
    }

    // ---- Stage 11: Skin retouch (smooth + shine suppress; apply returns void) ----
    if grade.skin_retouch_smooth != 0.0 || grade.skin_retouch_shine != 0.0 {
        let mut cfg = FditSkinRetouchConfig {
            smooth_strength: 0.0,
            spatial_radius_px: 0,
            range_sigma: 0.0,
            pore_preserve: 0.0,
            pore_radius_px: 0,
            shine_suppress: 0.0,
            shine_threshold: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 2],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.skin_retouch_default_config)(&mut cfg) };
        cfg.smooth_strength = grade.skin_retouch_smooth;
        cfg.shine_suppress = grade.skin_retouch_shine;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        // SAFETY: `skin_retouch_apply_f32` returns void (documented in fdit_skin_retouch.h).
        unsafe {
            (pc.skin_retouch_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        pp.swap();
        stages_run.push("skin_retouch".into());
    }

    // ---- Stage 12: Skin blotch V8 preset (skipped when Off or zero opacity) ----
    if let Some(name) = &grade.skin_blotch_preset {
        let preset = skin_blotch_preset_for(name)?;
        if preset != SkinBlotchV8Preset::Off && grade.skin_blotch_opacity > 0.0 {
            let cfg =
                skin_blotch_v8_config_for_preset(engine, preset, grade.skin_blotch_opacity, true)
                    .map_err(crate::ServiceError::Engine)?;
            let rc = unsafe {
                (pc.skin_blotch_v8_apply_rgb_f32)(
                    pp.src_ptr(),
                    pp.dst_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_skin_blotch_v8_apply_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("skin_blotch_v8".into());
        }
    }

    // ---- Stage 13: Lens match preset (skipped when Off or zero opacity) ----
    if let Some(name) = &grade.lens_match_preset {
        let preset = lens_match_preset_for(name)?;
        if preset != LensMatchPreset::Off && grade.lens_match_opacity > 0.0 {
            let cfg = lens_match_config_for_preset(engine, preset, grade.lens_match_opacity, true)
                .map_err(crate::ServiceError::Engine)?;
            let rc = unsafe {
                (pc.lens_match_apply_rgb_f32)(
                    pp.src_ptr(),
                    pp.dst_ptr(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_lens_match_apply_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("lens_match".into());
        }
    }

    // ---- Stage 14: Lens optics (vignette / CA / halation) ----
    if grade.vignette_amount != 0.0
        || grade.ca_red_cyan != 0.0
        || grade.ca_blue_yellow != 0.0
        || grade.halation_strength != 0.0
    {
        let mut cfg = FditLensOpticsConfig {
            vignette_amount: 0.0,
            vignette_midpoint: 0.0,
            vignette_roundness: 0.0,
            vignette_feather: 0.0,
            vignette_highlight_protect: 0.0,
            center_x: 0.0,
            center_y: 0.0,
            ca_red_cyan: 0.0,
            ca_blue_yellow: 0.0,
            halation_strength: 0.0,
            halation_threshold: 0.0,
            halation_radius_px: 0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0.0; 1],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.lens_optics_default_config)(&mut cfg) };
        cfg.vignette_amount = grade.vignette_amount;
        // Chromatic aberration maps the DTO's [-1, 1] window into the C ABI's [-0.01, 0.01].
        cfg.ca_red_cyan = grade.ca_red_cyan * 0.01;
        cfg.ca_blue_yellow = grade.ca_blue_yellow * 0.01;
        cfg.halation_strength = grade.halation_strength;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.lens_optics_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_lens_optics_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("lens_optics".into());
    }

    // ---- Stages 15-17: Crystal grade / Editorial grade / Vision3 grain (OpticalV4Symbols) ----
    let needs_ov4 = grade.crystal_strength != 0.0
        || grade.editorial_strength != 0.0
        || grade.grain_amount != 0.0;
    if needs_ov4 {
        let ov4 = engine.optical_v4()?;
        if grade.crystal_strength != 0.0 {
            let mut cfg = FditCrystalGradeConfig {
                black_veil_rgb: [0.0; 3],
                black_anchor: 0.0,
                white_ceiling: 0.0,
                contrast_s: 0.0,
                highlight_pop: 0.0,
                shadow_depth: 0.0,
                relief_3d_strength: 0.0,
                chroma_punch: 0.0,
                skin_chroma_gain: 0.0,
                skin_luma_ceiling: 0.0,
                skin_protect: 0.0,
                opacity: 0.0,
                relief_radius_px: 0,
                input_is_linear: 0,
            };
            // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
            unsafe { (ov4.crystal_grade_default_config)(&mut cfg) };
            cfg.opacity = grade.crystal_strength.clamp(0.0, 1.0);
            cfg.input_is_linear = 1;
            let rc = unsafe {
                (ov4.crystal_grade_rgb_f32)(
                    pp.src_ptr(),
                    pp.dst_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_crystal_grade_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("crystal_grade".into());
        }
        if grade.editorial_strength != 0.0 {
            let mut cfg = FditEditorialGradeConfig {
                toe_black_lift: 0.0,
                toe_knee_l: 0.0,
                skin_l_ceil: 0.0,
                skin_l_knee: 0.0,
                bg_l_gain: 0.0,
                bg_l_gamma: 0.0,
                chroma_scale: 0.0,
                hk_density_k: 0.0,
                hl_chroma_taper: 0.0,
                contour_burn: 0.0,
                crest_dodge: 0.0,
                skin_hue_shift_deg: 0.0,
                bg_hue_shift_deg: 0.0,
                protect_thresh: 0.0,
                input_is_linear: 0,
                reserved: 0,
            };
            // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
            unsafe { (ov4.editorial_grade_default_config)(&mut cfg) };
            // Strength linearly interpolates the calibrated look toward its documented defaults at
            // strength == 1 (the config carries no opacity field), then clamps every scaled field
            // into its exact C ABI validation window.
            let s = grade.editorial_strength;
            cfg.toe_black_lift = (cfg.toe_black_lift * s).clamp(-0.15, 0.15);
            cfg.bg_l_gain = (1.0 + (cfg.bg_l_gain - 1.0) * s).clamp(0.5, 2.0);
            cfg.bg_l_gamma = (1.0 + (cfg.bg_l_gamma - 1.0) * s).clamp(0.5, 2.0);
            cfg.chroma_scale = (1.0 + (cfg.chroma_scale - 1.0) * s).clamp(0.0, 2.0);
            cfg.contour_burn = (cfg.contour_burn * s).clamp(0.0, 0.35);
            cfg.crest_dodge = (cfg.crest_dodge * s).clamp(0.0, 0.25);
            cfg.input_is_linear = 1;
            let rc = unsafe {
                (ov4.editorial_grade_rgb_f32)(
                    pp.src_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    pp.dst_ptr(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_editorial_grade_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("editorial_grade".into());
        }
        if grade.grain_amount != 0.0 {
            let mut cfg = FditVision3GrainConfig {
                amount: 0.0,
                strength: 0.0,
                size_px: 0.0,
                roughness: 0.0,
                chroma_ratio: 0.0,
                size_scale_rgb: [0.0; 3],
                mtf_sigma_px: 0.0,
                env_l0: 0.0,
                env_alpha: 0.0,
                env_beta: 0.0,
                opacity: 0.0,
                monochrome: 0,
                seed: 0,
                tile_y0: 0,
                tile_x0: 0,
                full_h: 0,
                full_w: 0,
                input_is_linear: 0,
            };
            // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
            unsafe { (ov4.vision3_grain_default_config)(&mut cfg) };
            cfg.amount = grade.grain_amount;
            cfg.size_px = grade.grain_size_px;
            cfg.input_is_linear = 1;
            let rc = unsafe {
                (ov4.vision3_grain_rgb_f32)(
                    pp.src_ptr(),
                    pp.dst_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    w,
                    h,
                    &cfg,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(map_rc("fdit_vision3_grain_rgb_f32", rc));
            }
            pp.swap();
            stages_run.push("vision3_grain".into());
        }
    }

    // ---- Stage 18: Output sharpen (micro + macro) ----
    if grade.sharpen_micro != 0.0 || grade.sharpen_macro != 0.0 {
        let mut cfg = FditOutputSharpenConfig {
            micro_amount: 0.0,
            micro_radius_px: 0,
            macro_amount: 0.0,
            macro_radius_px: 0,
            noise_threshold: 0.0,
            halo_clamp_pos: 0.0,
            halo_clamp_neg: 0.0,
            highlight_rolloff: 0.0,
            shadow_rolloff: 0.0,
            opacity: 0.0,
            is_linear: 0,
            invert_mask: 0,
            reserved: [0; 2],
        };
        // SAFETY: `default_config` fills every field of a valid out-param; NULL never passed.
        unsafe { (pc.output_sharpen_default_config)(&mut cfg) };
        cfg.micro_amount = grade.sharpen_micro;
        cfg.macro_amount = grade.sharpen_macro;
        cfg.opacity = 1.0;
        cfg.is_linear = 1;
        let rc = unsafe {
            (pc.output_sharpen_apply_f32)(
                pp.src_ptr(),
                pp.dst_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                w,
                h,
                &cfg,
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(map_rc("fdit_output_sharpen_apply_f32", rc));
        }
        pp.swap();
        stages_run.push("output_sharpen".into());
    }

    // ---- Single synchronize before download / any device free ----
    rt.device_synchronize()
        .map_err(|e| crate::ServiceError::Engine(format!("device synchronize failed: {e}")))?;

    Ok(ProGradeGpuOutput {
        rgb_f32: pp.download(px * 3)?,
        stages_run,
    })
}

/// Solve the GPU Auto Balance for a linear RGB f32 image (1-click Auto Balance). Uploads once, runs
/// `fdit_auto_balance_solve_f32` with default targets and NULL skin/ROI masks, downloads nothing but
/// the host-side solution struct, and reports honest wall latency. Requires a live CUDA runtime.
pub fn solve_auto_balance_gpu(
    engine: &DynamicEngine,
    linear_rgb_f32: &[f32],
    width: u32,
    height: u32,
) -> Result<AutoBalanceResult, crate::ServiceError> {
    let (_px, w, h, rgb_bytes) = validate_image("auto balance", linear_rgb_f32, width, height)?;
    let pc = engine.photo_color_optics()?;
    let rt = global_cuda_runtime()
        .ok_or_else(|| crate::ServiceError::Engine("no CUDA runtime available".into()))?;

    let started = std::time::Instant::now();
    let mut d_src = DeviceBuf::alloc(rt.clone(), rgb_bytes)
        .map_err(|e| crate::ServiceError::Engine(format!("src alloc failed: {e}")))?;
    d_src
        .copy_from_host(f32_slice_as_u8(linear_rgb_f32))
        .map_err(|e| crate::ServiceError::Engine(format!("src HtoD copy failed: {e}")))?;

    let mut targets = crate::ffi::FditAutoBalanceTargets {
        target_p05_luma: 0.0,
        target_p50_luma: 0.0,
        target_p95_skin: 0.0,
        wb_strength: 0.0,
        wb_p_norm: 0.0,
        max_ev_shift: 0.0,
        max_wb_gain: 0.0,
        protect_thresh: 0.0,
        opacity: 0.0,
        input_is_linear: 0,
        reserved0: 0,
        reserved1: 0,
    };
    // SAFETY: `default_targets` fills every field of a valid out-param; NULL never passed.
    unsafe { (pc.auto_balance_default_targets)(&mut targets) };
    targets.input_is_linear = 1;

    let mut sol = crate::ffi::FditAutoBalanceSolution {
        wb_gain: [0.0; 3],
        exposure_scale: 0.0,
        toe_offset: 0.0,
        skin_knee: 0.0,
        skin_ceil: 0.0,
        measured_p05: 0.0,
        measured_p50: 0.0,
        measured_p95_skin: 0.0,
        valid_pixels: 0,
        skin_pixels: 0,
    };
    // SAFETY: all pointers are live device/host values of validated sizes; NULL stream == default.
    let rc = unsafe {
        (pc.auto_balance_solve_f32)(
            d_src.as_ptr() as *const f32,
            std::ptr::null(),
            std::ptr::null(),
            w,
            h,
            &targets,
            &mut sol,
            std::ptr::null_mut(),
        )
    };
    rt.device_synchronize()
        .map_err(|e| crate::ServiceError::Engine(format!("device synchronize failed: {e}")))?;
    if rc != 0 {
        return Err(map_rc("fdit_auto_balance_solve_f32", rc));
    }

    let exposure_ev_suggested = if sol.exposure_scale.is_finite() && sol.exposure_scale > 0.0 {
        sol.exposure_scale.log2()
    } else {
        0.0
    };
    Ok(AutoBalanceResult {
        wb_gain: sol.wb_gain,
        exposure_scale: sol.exposure_scale,
        exposure_ev_suggested,
        measured_p05: sol.measured_p05,
        measured_p50: sol.measured_p50,
        measured_p95_skin: sol.measured_p95_skin,
        valid_pixels: sol.valid_pixels,
        skin_pixels: sol.skin_pixels,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

// ---------------------------------------------------------------------------
// 5. Pure-CPU offline fallback (honest approximation, never fakes GPU timing)
// ---------------------------------------------------------------------------

/// Approximate Bradford white-balance channel gains from source/destination Kelvin + Duv tint.
/// Documented approximation of the Planckian locus ratio (not the full CAT16 matrix): warm sources
/// get boosted red / cut blue and vice versa; the Duv tint nudges green. Gains clamp to [0.25, 4].
fn wb_approx_gains(src_kelvin: f32, dst_kelvin: f32, tint_duv: f32) -> [f32; 3] {
    let s = src_kelvin.max(1000.0);
    let d = dst_kelvin.max(1000.0);
    let r = ((d / s).powf(0.6)).clamp(0.25, 4.0);
    let b = ((s / d).powf(0.6)).clamp(0.25, 4.0);
    let g = (1.0 - tint_duv * 2.0).clamp(0.25, 4.0);
    [r, g, b]
}

/// Clean offline CPU preview of the Pro Color Grade chain: Exposure EV + Contrast + Saturation +
/// White Balance approximation applied in linear light over the exact same input buffer. Used when
/// the CUDA engine is offline so UI/tests always produce valid pixels honestly marked
/// [`EngineMode::Offline`](crate::ffi::EngineMode::Offline) — never fakes GPU kernel timing.
pub fn apply_pro_color_grade_cpu_fallback(
    linear_rgb_f32: &[f32],
    width: u32,
    height: u32,
    grade: &ProColorGrade,
) -> Result<Vec<f32>, crate::ServiceError> {
    grade.validate()?;
    let (px, _w, _h, _bytes) =
        validate_image("pro color grade cpu", linear_rgb_f32, width, height)?;

    let mut out = linear_rgb_f32.to_vec();

    // ---- White balance approximation (luma-preserving channel gain + rescale) ----
    if grade.wb_enabled && grade.wb_opacity > 0.0 {
        let gains = wb_approx_gains(grade.src_kelvin, grade.dst_kelvin, grade.tint_duv);
        let preserve = grade.wb_preserve_luma.clamp(0.0, 1.0);
        for chunk in out.as_chunks_mut::<3>().0 {
            let old_luma = 0.2126 * chunk[0] + 0.7152 * chunk[1] + 0.0722 * chunk[2];
            let g = [
                chunk[0] * gains[0],
                chunk[1] * gains[1],
                chunk[2] * gains[2],
            ];
            let new_luma = (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]).max(1e-6);
            // preserve == 1.0 rescales the graded RGB back to the ORIGINAL luma (never collapses to
            // grayscale); preserve == 0.0 leaves the raw channel gains untouched.
            let scale = 1.0 + (old_luma / new_luma - 1.0) * preserve;
            for i in 0..3 {
                let out_c = g[i] * scale;
                chunk[i] += (out_c - chunk[i]) * grade.wb_opacity;
            }
        }
    }

    // ---- Exposure EV ----
    if grade.exposure_ev != 0.0 {
        let gain = grade.exposure_ev.exp2();
        for v in out.iter_mut() {
            *v *= gain;
        }
    }

    // ---- Contrast around linear mid pivot ----
    if grade.contrast != 1.0 {
        const PIVOT: f32 = 0.18; // linear mid-gray pivot (documented approximation)
        for v in out.iter_mut() {
            *v = PIVOT + (*v - PIVOT) * grade.contrast;
        }
    }

    // ---- Saturation around Rec.709 luma ----
    if grade.saturation != 1.0 {
        for chunk in out.as_chunks_mut::<3>().0 {
            let luma = 0.2126 * chunk[0] + 0.7152 * chunk[1] + 0.0722 * chunk[2];
            for v in chunk.iter_mut() {
                *v = luma + (*v - luma) * grade.saturation;
            }
        }
    }

    debug_assert_eq!(out.len(), px * 3);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_grade_is_identity_and_validates() {
        let g = ProColorGrade::default();
        assert!(g.is_identity());
        assert!(g.validate().is_ok());
    }

    #[test]
    fn partial_json_deserializes_to_defaults() {
        let g: ProColorGrade =
            serde_json::from_str(r#"{"exposure_ev": 1.5}"#).expect("partial json");
        assert!(!g.is_identity());
        assert_eq!(g.exposure_ev, 1.5);
        assert_eq!(g.src_kelvin, 6500.0);
        assert_eq!(g.hsl_chroma_scale, [1.0; 8]);
        assert_eq!(g.slope, [1.0; 3]);
        assert_eq!(g.grain_size_px, 1.4);
        assert!(g.validate().is_ok());

        let empty: ProColorGrade = serde_json::from_str("{}").expect("empty json");
        assert!(empty.is_identity());
    }

    #[test]
    fn validate_rejects_nan_inf_and_ranges() {
        let nan = ProColorGrade {
            exposure_ev: f32::NAN,
            ..Default::default()
        };
        assert!(nan.validate().is_err());
        let inf = ProColorGrade {
            exposure_ev: f32::INFINITY,
            ..Default::default()
        };
        assert!(inf.validate().is_err());
        let too_big = ProColorGrade {
            exposure_ev: 9.0,
            ..Default::default()
        }; // outside [-8, 8]
        assert!(too_big.validate().is_err());

        let bad_kelvin = ProColorGrade {
            src_kelvin: f32::NAN,
            ..Default::default()
        };
        assert!(bad_kelvin.validate().is_err());

        let mut bad_chroma = ProColorGrade::default();
        bad_chroma.hsl_chroma_scale[3] = f32::NEG_INFINITY;
        assert!(bad_chroma.validate().is_err());

        // Not strictly increasing x.
        let bad_curve = ProColorGrade {
            curve_master: vec![[0.5, 0.5], [0.2, 0.3]],
            ..Default::default()
        };
        assert!(bad_curve.validate().is_err());

        // y out of range.
        let bad_y = ProColorGrade {
            curve_master: vec![[0.0, 0.0], [1.0, 1.2]],
            ..Default::default()
        };
        assert!(bad_y.validate().is_err());

        let ok_curve = ProColorGrade {
            curve_enabled: true,
            curve_master: vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
            ..Default::default()
        };
        assert!(ok_curve.validate().is_ok());
    }

    #[test]
    fn histogram_counts_and_clipping() {
        // 2x2 image: pure black, pure white, mid gray, pure red.
        let rgb8 = vec![
            0, 0, 0, // black clip
            255, 255, 255, // white clip
            128, 128, 128, // mid gray
            255, 0, 0, // red
        ];
        let h = compute_rgb_histogram(&rgb8);
        assert_eq!(h.r[255], 2);
        assert_eq!(h.g[255], 1);
        assert_eq!(h.b[255], 1);
        assert_eq!(h.r[0], 1);
        let total: u32 = h.r.iter().sum();
        assert_eq!(total, 4);
        assert_eq!(h.clipped_black_pct, 25.0);
        assert_eq!(h.clipped_white_pct, 25.0);
        // Mid-gray luma bin ~128.
        assert!(h.luma[128] >= 1);
        let empty = compute_rgb_histogram(&[]);
        assert_eq!(empty.mean_luma, 0.0);
    }

    #[test]
    fn cpu_fallback_matches_identity_on_default_grade() {
        let input = vec![0.5f32; 3 * 4];
        let out = apply_pro_color_grade_cpu_fallback(&input, 2, 2, &ProColorGrade::default())
            .expect("identity fallback");
        for (a, b) in out.iter().zip(input.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn cpu_fallback_exposure_and_saturation_move_pixels() {
        let input = vec![0.25f32, 0.5, 0.75, 0.1, 0.2, 0.3];
        let bright = apply_pro_color_grade_cpu_fallback(
            &input,
            2,
            1,
            &ProColorGrade {
                exposure_ev: 1.0,
                ..Default::default()
            },
        )
        .expect("exposure");
        assert!((bright[0] - 0.5).abs() < 1e-6);

        let desat = apply_pro_color_grade_cpu_fallback(
            &input,
            2,
            1,
            &ProColorGrade {
                saturation: 0.0,
                ..Default::default()
            },
        )
        .expect("desat");
        // Saturation 0 collapses every pixel to its luma (all channels equal).
        assert!((desat[0] - desat[1]).abs() < 1e-6);
        assert!((desat[1] - desat[2]).abs() < 1e-6);
    }

    #[test]
    fn cpu_fallback_wb_preserves_luma_without_grayscale_collapse() {
        // Warm pixel graded toward daylight with the DEFAULT wb_preserve_luma = 1.0 must shift
        // color warmth (red up / blue down) WITHOUT collapsing the pixel to grayscale.
        let input = vec![1.0f32, 0.6, 0.3];
        let warm = ProColorGrade {
            wb_enabled: true,
            src_kelvin: 4000.0,
            dst_kelvin: 6500.0,
            ..Default::default()
        };
        assert_eq!(warm.wb_preserve_luma, 1.0);
        let out = apply_pro_color_grade_cpu_fallback(&input, 1, 1, &warm).expect("wb fallback");
        // Still a colored pixel: channels remain distinct.
        assert!((out[0] - out[1]).abs() > 1e-4);
        assert!((out[1] - out[2]).abs() > 1e-4);
        // Warmth shifted: red boosted, blue cut relative to the source.
        assert!(out[0] > input[0]);
        assert!(out[2] < input[2]);
        // Luma preserved (preserve == 1.0): Rec.709 luma matches the source within tolerance.
        let src_luma = 0.2126 * input[0] + 0.7152 * input[1] + 0.0722 * input[2];
        let out_luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
        assert!((out_luma - src_luma).abs() < 1e-4);
    }

    #[test]
    fn preset_strings_normalize_fail_closed() {
        assert!(optical_sculpt_preset_for("D2_Editorial").is_ok());
        assert!(lens_match_preset_for("wide-13-to-27-pro").is_ok());
        assert!(skin_blotch_preset_for("AngelTan").is_ok());
        assert!(optical_sculpt_preset_for("nope").is_err());
    }
}
