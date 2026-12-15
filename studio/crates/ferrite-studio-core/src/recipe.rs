//! Versioned `.ferrite.json` reproducible camera recipe + smart drag-and-drop file classifier.
//!
//! Handles Windows (`C:\...`, `\\server\share\...`), POSIX (`/home/...`), and full Unicode
//! filenames (including Vietnamese diacritics) cleanly without normalizing away original strings.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ffi::{
    FDIT_EDIT_BLEND_MULTIBAND, FDIT_EDIT_BLEND_POISSON, FDIT_NOISE_PINK, FDIT_NOISE_WHITE,
    FDIT_OPT_PRESET_V41_LEGACY, FDIT_OPT_PRESET_V42_BALANCED, FDIT_OPT_PRESET_V42_LEICA_POP,
    FDIT_OUTPAINT_PAD_GRAY_808080, FDIT_OUTPAINT_PAD_HARMONIC, FDIT_OUTPAINT_PAD_MIRROR_BLUR,
    FDIT_SAMPLER_DPMPP_2M, FDIT_SAMPLER_ER_SDE, FDIT_SAMPLER_EULER, FDIT_SAMPLER_GRAD_EST,
    FDIT_SAMPLER_HEUN_PP, FDIT_SAMPLER_RES_2M, FDIT_SAMPLER_RES_2S, FDIT_SAMPLER_RES_3S,
    FDIT_SCHED_BETA, FDIT_SCHED_BETA57, FDIT_SCHED_BONG_TANGENT, FDIT_SCHED_FLUX2, FDIT_SCHED_GITS,
    FDIT_SCHED_KL_OPTIMAL, FDIT_SCHED_LINEAR_QUADRATIC, FDIT_STOCK_AGX_NEUTRAL,
    FDIT_STOCK_PORTRA_400, FDIT_STOCK_PROVIA_100F, FDIT_STOCK_TRIX_400, FDIT_STOCK_VISION3_250D,
    FDIT_STOCK_VISION3_500T,
};

/// Current `.ferrite.json` camera recipe schema version.
pub const RECIPE_SCHEMA_VERSION: u32 = 1;

/// Official minimum pixel count for MiniMax H3 (`2048 × 2048` = 4 MP = 4,096 latent tokens).
pub const MINIMAX_H3_MIN_PIXELS: u64 = 2048 * 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StudioMode {
    #[default]
    Create,
    EditRef,
    ExpandInpaint,
    Upscale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FilmStock {
    #[default]
    AgxNeutral,
    Portra400,
    Vision3_250d,
    Vision3_500t,
    Provia100f,
    Trix400,
}

impl FilmStock {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::AgxNeutral => FDIT_STOCK_AGX_NEUTRAL,
            Self::Portra400 => FDIT_STOCK_PORTRA_400,
            Self::Vision3_250d => FDIT_STOCK_VISION3_250D,
            Self::Vision3_500t => FDIT_STOCK_VISION3_500T,
            Self::Provia100f => FDIT_STOCK_PROVIA_100F,
            Self::Trix400 => FDIT_STOCK_TRIX_400,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::AgxNeutral => "AgX Neutral",
            Self::Portra400 => "Portra 400",
            Self::Vision3_250d => "Vision3 250D",
            Self::Vision3_500t => "Vision3 500T",
            Self::Provia100f => "Provia 100F",
            Self::Trix400 => "Tri-X 400",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BeautyPreset {
    #[default]
    EditorialBeauty,
    RawMacro,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VramMode {
    #[default]
    Auto,
    Resident,
    Stream,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColorFixMode {
    #[default]
    Lab,
    Wavelet,
    Adain,
}

/// V4.1 / V4.2 3D-Pop optical depth preset (`FditOpticalPreset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OpticalPreset {
    #[default]
    #[serde(rename = "v42_balanced")]
    V42Balanced,
    #[serde(rename = "v42_leica_pop")]
    V42LeicaPop,
    #[serde(rename = "v41_legacy")]
    V41Legacy,
}

impl OpticalPreset {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::V42Balanced => FDIT_OPT_PRESET_V42_BALANCED,
            Self::V42LeicaPop => FDIT_OPT_PRESET_V42_LEICA_POP,
            Self::V41Legacy => FDIT_OPT_PRESET_V41_LEGACY,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::V42Balanced => "V4.2 Balanced",
            Self::V42LeicaPop => "V4.2 Leica Pop",
            Self::V41Legacy => "V4.1 Legacy",
        }
    }
}

/// Unified flow-matching ODE/SDE sampler (`FditSamplerType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SamplerKind {
    #[default]
    #[serde(rename = "euler")]
    Euler,
    #[serde(rename = "res_2m")]
    Res2m,
    #[serde(rename = "res_2s")]
    Res2s,
    #[serde(rename = "er_sde")]
    ErSde,
    #[serde(rename = "grad_est")]
    GradEst,
    #[serde(rename = "dpmpp_2m")]
    Dpmpp2m,
    #[serde(rename = "heun_pp")]
    HeunPp,
    #[serde(rename = "res_3s")]
    Res3s,
    /// Wave FD-W34: 1-NFE/step damped 2nd-order Adams-Bashforth multistep (`FDIT_IDO46_SAMPLER_AB2`
    /// on Ideogram 4.6; maps to 2nd-order `FDIT_SAMPLER_DPMPP_2M` on FLUX.2/3).
    #[serde(rename = "ab2")]
    Ab2,
}

impl SamplerKind {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::Euler => FDIT_SAMPLER_EULER,
            Self::Res2m => FDIT_SAMPLER_RES_2M,
            Self::Res2s => FDIT_SAMPLER_RES_2S,
            Self::ErSde => FDIT_SAMPLER_ER_SDE,
            Self::GradEst => FDIT_SAMPLER_GRAD_EST,
            Self::Dpmpp2m | Self::Ab2 => FDIT_SAMPLER_DPMPP_2M,
            Self::HeunPp => FDIT_SAMPLER_HEUN_PP,
            Self::Res3s => FDIT_SAMPLER_RES_3S,
        }
    }

    /// `RES-2S` (2 NFE/step explicit RK-EI) and `HEUN_PP` (2 NFE/step predictor-corrector) are
    /// disabled on 4-step distilled runs; `RES-3S` is a 1 NFE/step exponential integrator and
    /// stays compatible.
    pub const fn is_distilled_compatible(self) -> bool {
        !matches!(self, Self::Res2s | Self::HeunPp)
    }
}

/// Sigma schedule curve (`FditSchedulerType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SchedulerKind {
    #[default]
    #[serde(rename = "flux2")]
    Flux2,
    #[serde(rename = "beta57")]
    Beta57,
    #[serde(rename = "beta")]
    Beta,
    #[serde(rename = "bong_tangent")]
    BongTangent,
    #[serde(rename = "linear_quadratic")]
    LinearQuadratic,
    #[serde(rename = "kl_optimal")]
    KlOptimal,
    #[serde(rename = "gits")]
    Gits,
}

impl SchedulerKind {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::Flux2 => FDIT_SCHED_FLUX2,
            Self::Beta57 => FDIT_SCHED_BETA57,
            Self::Beta => FDIT_SCHED_BETA,
            Self::BongTangent => FDIT_SCHED_BONG_TANGENT,
            Self::LinearQuadratic => FDIT_SCHED_LINEAR_QUADRATIC,
            Self::KlOptimal => FDIT_SCHED_KL_OPTIMAL,
            Self::Gits => FDIT_SCHED_GITS,
        }
    }
}

/// Wave FD-W9 step-cache modes (`fdit_flux3_set_step_cache` `mode` arg + FBC side channel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StepCacheMode {
    #[default]
    #[serde(rename = "none")]
    None,
    #[serde(rename = "fbc")]
    Fbc,
    #[serde(rename = "taylorseer")]
    Taylorseer,
    #[serde(rename = "magcache")]
    Magcache,
}

impl StepCacheMode {
    /// Mode argument for `fdit_flux3_set_step_cache` (FBC rides the separate `flux3_set_fbc`
    /// export, so it maps to `FDIT_STEP_CACHE_OFF` here).
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::None => crate::ffi::FDIT_STEP_CACHE_OFF,
            Self::Fbc => crate::ffi::FDIT_STEP_CACHE_OFF,
            Self::Taylorseer => crate::ffi::FDIT_STEP_CACHE_TAYLOR_SEER,
            Self::Magcache => crate::ffi::FDIT_STEP_CACHE_MAG_CACHE,
        }
    }

    /// True when the First-Block Cache side channel (`fdit_flux3_set_fbc`) should be engaged.
    pub const fn is_fbc(self) -> bool {
        matches!(self, Self::Fbc)
    }
}

/// Training-free guidance operator for multi-step undistilled Base/Dev models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GuidanceMode {
    #[default]
    #[serde(rename = "standard")]
    Standard,
    #[serde(rename = "cfg_zero_star")]
    CfgZeroStar,
    #[serde(rename = "apg")]
    Apg,
    #[serde(rename = "fresca")]
    Fresca,
}

impl GuidanceMode {
    /// Multi-pass CFG variants (`CFG-Zero*`, `APG`, `FreSca`) are disabled on 4-step distilled models.
    pub const fn is_distilled_compatible(self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// Initial latent noise spectrum (`FditNoiseColorMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum NoiseColorMode {
    #[default]
    #[serde(rename = "white")]
    White,
    #[serde(rename = "pink")]
    Pink,
}

impl NoiseColorMode {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::White => FDIT_NOISE_WHITE,
            Self::Pink => FDIT_NOISE_PINK,
        }
    }
}

/// Active Expand / Inpaint sub-task (selects recommended default seam blend mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EditTaskMode {
    #[default]
    #[serde(rename = "outpaint")]
    Outpaint,
    #[serde(rename = "object_removal")]
    ObjectRemoval,
}

impl EditTaskMode {
    /// Default seamless composer blend mode: `MG Poisson` for outpaint, `Multi-Band` for object removal.
    pub const fn default_blend_mode(self) -> EditBlendMode {
        match self {
            Self::Outpaint => EditBlendMode::Poisson,
            Self::ObjectRemoval => EditBlendMode::Multiband,
        }
    }
}

/// Seamless optical composer blend mode (`FDIT_EDIT_BLEND_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EditBlendMode {
    #[serde(rename = "multiband")]
    Multiband,
    #[default]
    #[serde(rename = "poisson")]
    Poisson,
}

impl EditBlendMode {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::Multiband => FDIT_EDIT_BLEND_MULTIBAND,
            Self::Poisson => FDIT_EDIT_BLEND_POISSON,
        }
    }
}

/// Outpaint canvas padding fill mode (`FDIT_OUTPAINT_PAD_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutpaintPadMode {
    #[default]
    #[serde(rename = "gray_808080")]
    Gray808080,
    #[serde(rename = "harmonic")]
    Harmonic,
    #[serde(rename = "mirror_blur")]
    MirrorBlur,
}

impl OutpaintPadMode {
    pub const fn to_c_enum(self) -> i32 {
        match self {
            Self::Gray808080 => FDIT_OUTPAINT_PAD_GRAY_808080,
            Self::Harmonic => FDIT_OUTPAINT_PAD_HARMONIC,
            Self::MirrorBlur => FDIT_OUTPAINT_PAD_MIRROR_BLUR,
        }
    }
}

const fn default_true() -> bool {
    true
}

const fn default_guided_radius() -> u32 {
    10
}

const fn default_guided_eps() -> f32 {
    0.0004
}

pub const fn default_pop_strength() -> f32 {
    1.0
}

/// Transparent RGBA edge cleanup settings (Germer MLFE v2 color defringe + He Guided Filter).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MattingSettings {
    #[serde(default = "default_true")]
    pub defringe_mlfe: bool,
    #[serde(default = "default_true")]
    pub guided_refine: bool,
    #[serde(default = "default_guided_radius")]
    pub guided_radius: u32,
    #[serde(default = "default_guided_eps")]
    pub guided_eps: f32,
}

impl Default for MattingSettings {
    fn default() -> Self {
        Self {
            defringe_mlfe: true,
            guided_refine: true,
            guided_radius: default_guided_radius(),
            guided_eps: default_guided_eps(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraEntry {
    pub path: String,
    pub name: String,
    pub strength: f32,
    #[serde(default)]
    pub folded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefEntry {
    pub path: String,
    pub name: String,
    pub kind: RefKind,
    #[serde(default = "default_ref_weight")]
    pub weight: f32,
}

const fn default_ref_weight() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    Image,
    FditKv,
}

/// Exact 3 primary Darkroom sliders per Council R2 consensus (`0..=100` UI range).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DarkroomSliders {
    pub texture: f32,
    pub atmosphere: f32,
    pub film_grade: f32,
}

impl Default for DarkroomSliders {
    fn default() -> Self {
        Self {
            texture: 35.0,
            atmosphere: 30.0,
            film_grade: 35.0,
        }
    }
}

impl DarkroomSliders {
    /// Normalized `[0.0, 1.0]` triplet for `fdit_darkroom_params_from_studio`.
    pub fn normalized(self) -> (f32, f32, f32) {
        (
            (self.texture / 100.0).clamp(0.0, 1.0),
            (self.atmosphere / 100.0).clamp(0.0, 1.0),
            (self.film_grade / 100.0).clamp(0.0, 1.0),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdvancedSettings {
    #[serde(default)]
    pub dype: bool,
    /// `Untwist RoPE` structure <-> style slider (`0.0` = lock structure, `1.0` = free style).
    #[serde(default)]
    pub untwist: f32,
    /// Clamped 4-step `Detail Daemon` delta (`[-0.04, 0.04]`, steps 2-3 only).
    #[serde(default)]
    pub detail_daemon: f32,
    #[serde(default)]
    pub circular_pbr: bool,
    #[serde(default)]
    pub alpha_rgba: bool,
    #[serde(default)]
    pub vram_mode: VramMode,
    #[serde(default)]
    pub color_fix: ColorFixMode,
    #[serde(default)]
    pub sampler: SamplerKind,
    #[serde(default)]
    pub scheduler: SchedulerKind,
    #[serde(default)]
    pub guidance: GuidanceMode,
    #[serde(default)]
    pub noise_color: NoiseColorMode,
    /// Multi-scale `1/f` pink noise blend weight in `[0.0, 0.20]` (0.0 when white).
    #[serde(default)]
    pub noise_color_strength: f32,
    #[serde(default)]
    pub edit_task: EditTaskMode,
    #[serde(default)]
    pub edit_blend: EditBlendMode,
    #[serde(default)]
    pub outpaint_pad: OutpaintPadMode,
    #[serde(default)]
    pub matting: MattingSettings,
    // ---- Wave FD-W6b3b: guidance tuning (CFG-Zero* / APG / FreSca) -----------------------------
    /// CFG-Zero* zero-init step budget (`0` = pure projection variant).
    #[serde(default)]
    pub cfg_zero_init_steps: u32,
    /// APG momentum beta in `[0.0, 1.0]` (`0.0` = no momentum buffer).
    #[serde(default)]
    pub apg_momentum: f32,
    /// APG projection norm cap (`0.0` = uncapped).
    #[serde(default)]
    pub apg_norm_threshold: f32,
    /// FreSca low-frequency scale.
    #[serde(default = "default_fresca_scale")]
    pub fresca_scale_low: f32,
    /// FreSca high-frequency scale.
    #[serde(default = "default_fresca_scale")]
    pub fresca_scale_high: f32,
    // ---- Wave FD-W6b3b: step cache (FBC / TaylorSeer / MagCache) -------------------------------
    #[serde(default)]
    pub step_cache_mode: StepCacheMode,
    /// MagCache magnitude-ratio skip threshold / FBC relative-L1 threshold.
    #[serde(default)]
    pub step_cache_threshold: f32,
    /// Cache cadence (`>= 1`).
    #[serde(default = "default_step_cache_interval")]
    pub step_cache_interval: i32,
    /// Steps below which the cache always bypasses (`>= 0`).
    #[serde(default)]
    pub step_cache_warmup: i32,
    // ---- Wave FD-W6b3b: Detail Daemon schedule -------------------------------------------------
    /// First daemon-refined step index (inclusive).
    #[serde(default = "default_daemon_start")]
    pub detail_daemon_start: u32,
    /// Last daemon-refined step index (inclusive).
    #[serde(default = "default_daemon_end")]
    pub detail_daemon_end: u32,
    /// Daemon blend bias.
    #[serde(default)]
    pub detail_daemon_bias: f32,
    /// Daemon high-frequency exponent.
    #[serde(default = "default_daemon_exponent")]
    pub detail_daemon_exponent: f32,
}

const fn default_fresca_scale() -> f32 {
    1.0
}

const fn default_step_cache_interval() -> i32 {
    1
}

const fn default_daemon_start() -> u32 {
    2
}

const fn default_daemon_end() -> u32 {
    3
}

const fn default_daemon_exponent() -> f32 {
    1.0
}

impl Default for AdvancedSettings {
    fn default() -> Self {
        Self {
            dype: false,
            untwist: 0.0,
            detail_daemon: -0.025,
            circular_pbr: false,
            alpha_rgba: false,
            vram_mode: VramMode::Auto,
            color_fix: ColorFixMode::Lab,
            sampler: SamplerKind::Euler,
            scheduler: SchedulerKind::Flux2,
            guidance: GuidanceMode::Standard,
            noise_color: NoiseColorMode::White,
            noise_color_strength: 0.0,
            edit_task: EditTaskMode::Outpaint,
            edit_blend: EditBlendMode::Poisson,
            outpaint_pad: OutpaintPadMode::Gray808080,
            matting: MattingSettings::default(),
            cfg_zero_init_steps: 0,
            apg_momentum: 0.0,
            apg_norm_threshold: 0.0,
            fresca_scale_low: default_fresca_scale(),
            fresca_scale_high: default_fresca_scale(),
            step_cache_mode: StepCacheMode::None,
            step_cache_threshold: 0.0,
            step_cache_interval: default_step_cache_interval(),
            step_cache_warmup: 0,
            detail_daemon_start: default_daemon_start(),
            detail_daemon_end: default_daemon_end(),
            detail_daemon_bias: 0.0,
            detail_daemon_exponent: default_daemon_exponent(),
        }
    }
}

/// Versioned `.ferrite.json` reproducible camera recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FerriteRecipe {
    pub schema_version: u32,
    pub model: String,
    pub quant: String,
    #[serde(default)]
    pub loras: Vec<LoraEntry>,
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub denoise: f32,
    #[serde(default)]
    pub mode: StudioMode,
    #[serde(default)]
    pub refs: Vec<RefEntry>,
    #[serde(default)]
    pub sliders: DarkroomSliders,
    #[serde(default)]
    pub film_stock: FilmStock,
    #[serde(default)]
    pub beauty_preset: BeautyPreset,
    #[serde(default)]
    pub optical_preset: OpticalPreset,
    /// V4.2 3D-Pop master strength slider (`[0.0, 1.5]`, default `1.0`). Ignored on `v41_legacy`.
    #[serde(default = "default_pop_strength")]
    pub pop_strength: f32,
    #[serde(default)]
    pub lut_cube: Option<String>,
    #[serde(default)]
    pub advanced: AdvancedSettings,
    /// Optional RGB8 init image for real I2I refinement (`denoise < 1.0`). `None` keeps the
    /// pure text-to-image path byte-exact.
    #[serde(default)]
    pub init_image_path: Option<String>,
    /// Opt-in Optical V4.2 restoration chain on the live darkroom path (default off).
    #[serde(default)]
    pub optical_v4_apply: bool,
    /// Opt-in FLUX.2 VAE firefly despiking before decode (default off).
    #[serde(default)]
    pub vae_despike: bool,
    /// Opt-in TPDF dithered 8-bit quantization of the graded output (default off).
    #[serde(default)]
    pub tpdf_quantize: bool,
    /// Optional L8 mask for E1-v2c edits (`inpaint` / `eraser`). NEVER stuffed into generic
    /// FLUX.2 reference latents — consumed only by the real E1-v2c ROI / LanPaint-RF / composer
    /// path inside `run_flux_pipeline`.
    #[serde(default)]
    pub mask_path: Option<String>,
    /// E1-v2c edit mode selector: `"inpaint" | "outpaint" | "eraser"`. `None` with a bound mask
    /// defaults to `"inpaint"`; `None` without a mask keeps the pure text-to-image path.
    #[serde(default)]
    pub edit_mode: Option<String>,
    /// Optional `.fditkv` reference KV bank to LOAD before the run (`flux2_load_ref_kv`).
    #[serde(default)]
    pub kv_cache_load_path: Option<String>,
    /// Optional `.fditkv` reference KV bank to SAVE after the run (`flux2_save_ref_kv`).
    #[serde(default)]
    pub kv_cache_save_path: Option<String>,
    /// Multi-reference image paths (FLUX.3 `image_cond` / Klein-9B KV-ref conditioning).
    #[serde(default)]
    pub ref_images: Vec<String>,
}

/// Real E1-v2c edit mode parsed from [`FerriteRecipe::edit_mode`] (`"inpaint" | "outpaint" |
/// "eraser"`). Strict lowercase match — unknown strings fail closed via [`RecipeError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum E1v2cEditMode {
    Inpaint,
    Outpaint,
    Eraser,
}

impl E1v2cEditMode {
    /// Parse one of the three canonical E1-v2c mode strings (trimmed, case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, RecipeError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "inpaint" => Ok(Self::Inpaint),
            "outpaint" => Ok(Self::Outpaint),
            "eraser" => Ok(Self::Eraser),
            other => Err(RecipeError::InvalidField(format!(
                "edit_mode '{other}' must be one of \"inpaint\", \"outpaint\", \"eraser\""
            ))),
        }
    }

    /// Canonical wire label (round-trips through [`parse`]).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inpaint => "inpaint",
            Self::Outpaint => "outpaint",
            Self::Eraser => "eraser",
        }
    }
}

impl Default for FerriteRecipe {
    fn default() -> Self {
        Self {
            schema_version: RECIPE_SCHEMA_VERSION,
            model: "klein-4b".into(),
            quant: "nvfp4".into(),
            loras: Vec::new(),
            prompt: String::new(),
            negative_prompt: String::new(),
            seed: 42_071,
            width: 1024,
            height: 1024,
            steps: 4,
            denoise: 1.0,
            mode: StudioMode::Create,
            refs: Vec::new(),
            sliders: DarkroomSliders::default(),
            film_stock: FilmStock::AgxNeutral,
            beauty_preset: BeautyPreset::EditorialBeauty,
            optical_preset: OpticalPreset::V42Balanced,
            pop_strength: default_pop_strength(),
            lut_cube: None,
            advanced: AdvancedSettings::default(),
            init_image_path: None,
            optical_v4_apply: false,
            vae_despike: false,
            tpdf_quantize: false,
            mask_path: None,
            edit_mode: None,
            kv_cache_load_path: None,
            kv_cache_save_path: None,
            ref_images: Vec::new(),
        }
    }
}

#[derive(Debug, Error)]
pub enum RecipeError {
    #[error("unsupported recipe schema_version {0} (max supported: {RECIPE_SCHEMA_VERSION})")]
    UnsupportedVersion(u32),
    #[error("invalid recipe field: {0}")]
    InvalidField(String),
    #[error("recipe JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl FerriteRecipe {
    /// Resolve the optional E1-v2c edit mode. `None` stays `None` (pure T2I / I2I path); a bound
    /// `edit_mode` string is parsed strictly and fails closed on unknown values.
    pub fn e1v2c_edit_mode(&self) -> Result<Option<E1v2cEditMode>, RecipeError> {
        match self.edit_mode.as_deref() {
            None => Ok(None),
            Some(raw) => Ok(Some(E1v2cEditMode::parse(raw)?)),
        }
    }

    pub fn validate(&self) -> Result<(), RecipeError> {
        if self.schema_version == 0 || self.schema_version > RECIPE_SCHEMA_VERSION {
            return Err(RecipeError::UnsupportedVersion(self.schema_version));
        }
        if self.model.trim().is_empty() {
            return Err(RecipeError::InvalidField("model cannot be empty".into()));
        }
        if self.width < 64 || self.height < 64 || self.width > 16_384 || self.height > 16_384 {
            return Err(RecipeError::InvalidField(format!(
                "dimensions {}x{} out of range [64, 16384]",
                self.width, self.height
            )));
        }
        if !self.width.is_multiple_of(16) || !self.height.is_multiple_of(16) {
            return Err(RecipeError::InvalidField(format!(
                "dimensions {}x{} must be multiples of 16",
                self.width, self.height
            )));
        }
        if self.steps == 0 || self.steps > 100 {
            return Err(RecipeError::InvalidField(format!(
                "steps {} out of range [1, 100]",
                self.steps
            )));
        }
        if !self.denoise.is_finite() || !(0.0..=1.0).contains(&self.denoise) {
            return Err(RecipeError::InvalidField(
                "denoise must be in [0, 1]".into(),
            ));
        }
        if !self.sliders.texture.is_finite()
            || !self.sliders.atmosphere.is_finite()
            || !self.sliders.film_grade.is_finite()
        {
            return Err(RecipeError::InvalidField("sliders must be finite".into()));
        }
        if !self.advanced.untwist.is_finite() {
            return Err(RecipeError::InvalidField(
                "advanced.untwist must be finite".into(),
            ));
        }
        if !self.advanced.detail_daemon.is_finite() {
            return Err(RecipeError::InvalidField(
                "detail_daemon must be finite".into(),
            ));
        }
        if !self.advanced.apg_momentum.is_finite()
            || !(0.0..=1.0).contains(&self.advanced.apg_momentum)
        {
            return Err(RecipeError::InvalidField(
                "advanced.apg_momentum must be in [0.0, 1.0]".into(),
            ));
        }
        if !self.advanced.apg_norm_threshold.is_finite() || self.advanced.apg_norm_threshold < 0.0 {
            return Err(RecipeError::InvalidField(
                "advanced.apg_norm_threshold must be >= 0".into(),
            ));
        }
        if !self.advanced.fresca_scale_low.is_finite()
            || !self.advanced.fresca_scale_high.is_finite()
        {
            return Err(RecipeError::InvalidField(
                "fresca scales must be finite".into(),
            ));
        }
        if self.advanced.step_cache_interval < 1 {
            return Err(RecipeError::InvalidField(
                "advanced.step_cache_interval must be >= 1".into(),
            ));
        }
        if self.advanced.step_cache_warmup < 0 {
            return Err(RecipeError::InvalidField(
                "advanced.step_cache_warmup must be >= 0".into(),
            ));
        }
        if !self.advanced.step_cache_threshold.is_finite()
            || self.advanced.step_cache_threshold < 0.0
        {
            return Err(RecipeError::InvalidField(
                "advanced.step_cache_threshold must be finite and >= 0".into(),
            ));
        }
        if !self.advanced.detail_daemon_bias.is_finite() {
            return Err(RecipeError::InvalidField(
                "detail_daemon_bias must be finite".into(),
            ));
        }
        if !self.advanced.detail_daemon_exponent.is_finite()
            || self.advanced.detail_daemon_exponent <= 0.0
        {
            return Err(RecipeError::InvalidField(
                "detail_daemon_exponent must be finite and > 0".into(),
            ));
        }
        if self.advanced.detail_daemon_start > self.advanced.detail_daemon_end {
            return Err(RecipeError::InvalidField(
                "detail_daemon_start must be <= detail_daemon_end".into(),
            ));
        }
        if !self.pop_strength.is_finite() || !(0.0..=1.5).contains(&self.pop_strength) {
            return Err(RecipeError::InvalidField(
                "pop_strength must be in [0.0, 1.5]".into(),
            ));
        }
        if !self.advanced.noise_color_strength.is_finite()
            || !(0.0..=0.20).contains(&self.advanced.noise_color_strength)
        {
            return Err(RecipeError::InvalidField(
                "advanced.noise_color_strength must be in [0.0, 0.20]".into(),
            ));
        }
        if !(1..=64).contains(&self.advanced.matting.guided_radius) {
            return Err(RecipeError::InvalidField(
                "advanced.matting.guided_radius must be in [1, 64]".into(),
            ));
        }
        if !self.advanced.matting.guided_eps.is_finite()
            || self.advanced.matting.guided_eps <= 0.0
            || self.advanced.matting.guided_eps > 1.0
        {
            return Err(RecipeError::InvalidField(
                "advanced.matting.guided_eps must be in (0.0, 1.0]".into(),
            ));
        }
        for (idx, lora) in self.loras.iter().enumerate() {
            if !lora.strength.is_finite() {
                return Err(RecipeError::InvalidField(format!(
                    "loras[{idx}].strength must be finite"
                )));
            }
        }
        for (idx, r) in self.refs.iter().enumerate() {
            if !r.weight.is_finite() {
                return Err(RecipeError::InvalidField(format!(
                    "refs[{idx}].weight must be finite"
                )));
            }
        }
        // E1-v2c edit mode: strictly parse when bound (fail closed on unknown strings).
        if let Some(raw) = self.edit_mode.as_deref()
            && E1v2cEditMode::parse(raw).is_err()
        {
            return Err(RecipeError::InvalidField(
                "edit_mode must be one of \"inpaint\", \"outpaint\", \"eraser\"".into(),
            ));
        }
        Ok(())
    }

    /// True when running a fast `T <= 4` distilled schedule where `RES-2S` and multi-pass
    /// guidance (`CFG-Zero*`, `APG`, `FreSca`) must be disabled.
    pub const fn is_distilled_four_step(&self) -> bool {
        self.steps <= 4
    }

    /// Resolve effective sampler (falls back `RES-2S -> Euler` on `T <= 4` distilled runs).
    pub const fn effective_sampler(&self) -> SamplerKind {
        if self.is_distilled_four_step() && !self.advanced.sampler.is_distilled_compatible() {
            SamplerKind::Euler
        } else {
            self.advanced.sampler
        }
    }

    /// Resolve effective guidance (falls back to `Standard` on `T <= 4` distilled runs).
    pub const fn effective_guidance(&self) -> GuidanceMode {
        if self.is_distilled_four_step() && !self.advanced.guidance.is_distilled_compatible() {
            GuidanceMode::Standard
        } else {
            self.advanced.guidance
        }
    }

    /// True if MiniMax H3 is configured below its official `2048 × 2048` (4 MP) minimum.
    pub fn minimax_h3_below_min_resolution(&self) -> bool {
        self.model == "minimax-h3"
            && (self.width as u64).saturating_mul(self.height as u64) < MINIMAX_H3_MIN_PIXELS
    }

    pub fn to_json_pretty(&self) -> Result<String, RecipeError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, RecipeError> {
        let recipe: Self = serde_json::from_str(raw)?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), RecipeError> {
        let body = self.to_json_pretty()?;
        std::fs::write(path, body)?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, RecipeError> {
        const MAX_RECIPE_FILE_BYTES: u64 = 4 * 1024 * 1024;
        let f = File::open(path)?;
        if let Ok(meta) = f.metadata()
            && meta.len() > MAX_RECIPE_FILE_BYTES
        {
            return Err(RecipeError::InvalidField(
                "recipe file exceeds 4 MiB limit".into(),
            ));
        }
        let mut buf = Vec::new();
        f.take(MAX_RECIPE_FILE_BYTES + 1).read_to_end(&mut buf)?;
        if buf.len() as u64 > MAX_RECIPE_FILE_BYTES {
            return Err(RecipeError::InvalidField(
                "recipe file exceeds 4 MiB limit".into(),
            ));
        }
        let raw = String::from_utf8(buf)
            .map_err(|_| RecipeError::InvalidField("recipe file must be valid UTF-8".into()))?;
        Self::from_json_str(&raw)
    }
}

// ---- Smart Drag-and-Drop File Classifier ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroppedFileKind {
    ModelCheckpoint,
    LoraAdapter,
    TextEncoder,
    VaeCheckpoint,
    RefKvBank,
    LutCube,
    ImageReference,
    Recipe,
    Tokenizer,
    EngineLibrary,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassifiedFile {
    pub path: String,
    pub file_name: String,
    pub kind: DroppedFileKind,
    pub confidence: String,
    pub detail: String,
}

/// Extract the final filename component across BOTH POSIX (`/`) and Windows (`\`) separators so
/// Linux unit tests & cross-platform payloads handle `C:\Thư mục\ảnh.png` seamlessly.
pub fn portable_file_name(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['/', '\\']);
    match trimmed.rfind(['/', '\\']) {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    }
}

/// Inspect a `.safetensors` header on disk (reads ONLY the JSON header, max 4 MiB) to accurately
/// distinguish LoRA adapters, Text Encoders, VAEs, and DiT base models.
fn inspect_safetensors_header(path: &Path) -> Option<(DroppedFileKind, String)> {
    let mut f = File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 4 * 1024 * 1024 {
        return None;
    }
    let mut hdr = vec![0u8; header_len as usize];
    f.read_exact(&mut hdr).ok()?;
    let text = std::str::from_utf8(&hdr).ok()?;
    let val: serde_json::Value = serde_json::from_str(text).ok()?;
    let obj = val.as_object()?;
    let tensor_count = obj.keys().filter(|k| k.as_str() != "__metadata__").count();

    let mut lora_hits = 0usize;
    let mut te_hits = 0usize;
    let mut vae_hits = 0usize;
    let mut dit_hits = 0usize;
    for k in obj.keys() {
        if k == "__metadata__" {
            continue;
        }
        if k.contains("lora_A")
            || k.contains("lora_B")
            || k.contains("lora_down")
            || k.contains("lora_up")
            || k.ends_with(".alpha")
        {
            lora_hits += 1;
        } else if k.starts_with("model.layers.") || k.contains("embed_tokens") {
            te_hits += 1;
        } else if k.starts_with("decoder.")
            || k.starts_with("encoder.")
            || k.starts_with("post_quant_conv")
            || k.starts_with("quant_conv")
        {
            vae_hits += 1;
        } else if k.starts_with("double_blocks.")
            || k.starts_with("single_blocks.")
            || k.starts_with("transformer_blocks.")
            || k.contains("img_in.")
        {
            dit_hits += 1;
        }
    }

    if lora_hits >= 2 && dit_hits == 0 {
        Some((
            DroppedFileKind::LoraAdapter,
            format!("safetensors header: {lora_hits} LoRA keys ({tensor_count} tensors)"),
        ))
    } else if te_hits >= 2 && dit_hits == 0 {
        Some((
            DroppedFileKind::TextEncoder,
            format!("safetensors header: {te_hits} Qwen3/Llama keys ({tensor_count} tensors)"),
        ))
    } else if vae_hits >= 2 && dit_hits == 0 {
        Some((
            DroppedFileKind::VaeCheckpoint,
            format!("safetensors header: {vae_hits} VAE keys ({tensor_count} tensors)"),
        ))
    } else if dit_hits >= 1 {
        Some((
            DroppedFileKind::ModelCheckpoint,
            format!("safetensors header: {dit_hits} DiT keys ({tensor_count} tensors)"),
        ))
    } else {
        None
    }
}

/// Classify a dropped file path (uses header inspection when a `.safetensors` file is readable on
/// disk, plus robust filename/extension heuristics for Windows & Unicode paths).
pub fn classify_dropped_file(raw_path: &str) -> ClassifiedFile {
    let file_name = portable_file_name(raw_path).to_string();
    let lower = file_name.to_lowercase();
    let path_lower = raw_path.to_lowercase();

    if lower.ends_with(".ferrite.json") {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::Recipe,
            confidence: "exact".into(),
            detail: "Ferrite reproducible camera recipe".into(),
        };
    }
    if lower == "tokenizer.json" || lower.ends_with("_tokenizer.json") {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::Tokenizer,
            confidence: "exact".into(),
            detail: "HuggingFace tokenizer.json".into(),
        };
    }
    if lower.ends_with(".fditkv") {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::RefKvBank,
            confidence: "exact".into(),
            detail: "Cached multi-ref KV-bank snapshot".into(),
        };
    }
    if lower.ends_with(".cube") {
        let meta = parse_cube_metadata(Path::new(raw_path))
            .map(|m| format!("Adobe .cube {}^3 3D LUT", m.size))
            .unwrap_or_else(|| "Adobe .cube 3D LUT".into());
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::LutCube,
            confidence: "exact".into(),
            detail: meta,
        };
    }
    if crate::raw_import::is_raw_extension(&file_name) {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::ImageReference,
            confidence: "exact".into(),
            detail: "Camera RAW photograph".into(),
        };
    }
    if lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
        || lower.ends_with(".exr")
    {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::ImageReference,
            confidence: "exact".into(),
            detail: "Reference / source image".into(),
        };
    }
    if lower == "ferrite_dit.dll" || lower == "libferrite_dit.so" || lower == "libferrite_dit.dylib"
    {
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind: DroppedFileKind::EngineLibrary,
            confidence: "exact".into(),
            detail: "Ferrite-DiT native CUDA runtime library".into(),
        };
    }
    if lower.ends_with(".safetensors") {
        if let Some((kind, detail)) = inspect_safetensors_header(Path::new(raw_path)) {
            return ClassifiedFile {
                path: raw_path.to_string(),
                file_name,
                kind,
                confidence: "header".into(),
                detail,
            };
        }
        // Heuristic fallback for virtual / remote / test paths.
        let is_lora = lower.contains("lora")
            || lower.contains("lycoris")
            || lower.contains("ultrareal")
            || lower.contains("dx8152")
            || lower.contains("srx_detail")
            || lower.contains("outpaint")
            || path_lower.contains("/loras/")
            || path_lower.contains("\\loras\\");
        let is_vae = lower.contains("vae") || lower.starts_with("ae.");
        let is_te = lower.contains("qwen3")
            || lower.contains("qwen_3")
            || lower.contains("mistral")
            || lower.contains("text_encoder")
            || lower.contains("llama");
        let (kind, detail) = if is_lora {
            (
                DroppedFileKind::LoraAdapter,
                "Inferred LoRA adapter (filename/path heuristic)".into(),
            )
        } else if is_vae {
            (
                DroppedFileKind::VaeCheckpoint,
                "Inferred VAE checkpoint (filename heuristic)".into(),
            )
        } else if is_te {
            (
                DroppedFileKind::TextEncoder,
                "Inferred text encoder checkpoint (filename heuristic)".into(),
            )
        } else {
            (
                DroppedFileKind::ModelCheckpoint,
                "Inferred DiT model checkpoint (.safetensors)".into(),
            )
        };
        return ClassifiedFile {
            path: raw_path.to_string(),
            file_name,
            kind,
            confidence: "heuristic".into(),
            detail,
        };
    }

    ClassifiedFile {
        path: raw_path.to_string(),
        file_name,
        kind: DroppedFileKind::Unknown,
        confidence: "none".into(),
        detail: "Unsupported file extension".into(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CubeLutMeta {
    pub title: Option<String>,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

/// Lightweight header-only parser for Adobe `.cube` 3D LUT metadata (`LUT_3D_SIZE 2..=129`).
pub fn parse_cube_metadata(path: &Path) -> Option<CubeLutMeta> {
    let f = File::open(path).ok()?;
    let reader = BufReader::new(f.take(64 * 1024));
    let mut title = None;
    let mut size: Option<u32> = None;
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];

    for line in reader.lines().take(64) {
        let line = line.ok()?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("TITLE") {
            title = Some(rest.trim().trim_matches('"').to_string());
        } else if let Some(rest) = t.strip_prefix("LUT_3D_SIZE") {
            let n: u32 = rest.split_whitespace().next()?.parse().ok()?;
            if (2..=129).contains(&n) {
                size = Some(n);
            } else {
                return None;
            }
        } else if let Some(rest) = t.strip_prefix("DOMAIN_MIN") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if nums.len() == 3 {
                domain_min = [nums[0], nums[1], nums[2]];
            }
        } else if let Some(rest) = t.strip_prefix("DOMAIN_MAX") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if nums.len() == 3 {
                domain_max = [nums[0], nums[1], nums[2]];
            }
        }
    }

    Some(CubeLutMeta {
        title,
        size: size?,
        domain_min,
        domain_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_json_roundtrip_and_validation() {
        let mut r = FerriteRecipe {
            prompt: "Áo dài lụa trắng dưới ánh nắng chiều Hội An, Leica M11 50mm f/1.4".into(),
            negative_prompt: "airbrushed, waxy skin".into(),
            width: 1152,
            height: 1664,
            seed: 987654321,
            film_stock: FilmStock::Portra400,
            mode: StudioMode::EditRef,
            lut_cube: Some(r"C:\Người dùng\Kari\LUTs\Kodak_2383.cube".into()),
            ..FerriteRecipe::default()
        };
        r.loras.push(LoraEntry {
            path: r"C:\Models\LoRAs\dx8152_apache.safetensors".into(),
            name: "dx8152_apache".into(),
            strength: 0.70,
            folded: true,
        });
        r.refs.push(RefEntry {
            path: r"C:\Ảnh\lookbook_01.fditkv".into(),
            name: "lookbook_01.fditkv".into(),
            kind: RefKind::FditKv,
            weight: 1.0,
        });

        let json = r.to_json_pretty().expect("serialize");
        let parsed = FerriteRecipe::from_json_str(&json).expect("deserialize");
        assert_eq!(parsed, r);

        let mut bad = r.clone();
        bad.schema_version = 99;
        assert!(matches!(
            bad.validate(),
            Err(RecipeError::UnsupportedVersion(99))
        ));

        let mut bad_dim = r;
        bad_dim.width = 1000; // not multiple of 16
        assert!(bad_dim.validate().is_err());
    }

    #[test]
    fn drag_drop_classifier_handles_windows_and_vietnamese_unicode_paths() {
        let cases = [
            (
                r"C:\Người dùng\Kari\Models\flux2_klein_4b_nvfp4.safetensors",
                DroppedFileKind::ModelCheckpoint,
            ),
            (
                r"D:\Thư viện\LoRAs\chân_dung_tự_nhiên_lora.safetensors",
                DroppedFileKind::LoraAdapter,
            ),
            (
                r"C:\Models\LoRAs\phong_cách_sài_gòn.safetensors",
                DroppedFileKind::LoraAdapter,
            ),
            (
                r"C:\Models\qwen3_8b_nvfp4.safetensors",
                DroppedFileKind::TextEncoder,
            ),
            (
                r"C:\Models\flux2-vae.safetensors",
                DroppedFileKind::VaeCheckpoint,
            ),
            (
                r"\\NAS\Campaign\mẫu_ảnh_01.fditkv",
                DroppedFileKind::RefKvBank,
            ),
            (r"C:\LUTs\phim_nhựa_250D.cube", DroppedFileKind::LutCube),
            (
                r"C:\Ảnh gốc\hội_an_hoàng_hôn.PNG",
                DroppedFileKind::ImageReference,
            ),
            (
                "/home/kari/ảnh/negative_16bit.exr",
                DroppedFileKind::ImageReference,
            ),
            (
                r"C:\Dự án\công_thức_màu.ferrite.json",
                DroppedFileKind::Recipe,
            ),
            (
                r"C:\Models\Qwen3\tokenizer.json",
                DroppedFileKind::Tokenizer,
            ),
            (
                r"C:\Program Files\Ferrite Studio\ferrite_dit.dll",
                DroppedFileKind::EngineLibrary,
            ),
            (r"C:\tmp\readme.txt", DroppedFileKind::Unknown),
        ];

        for (path, expected) in cases {
            let res = classify_dropped_file(path);
            assert_eq!(res.kind, expected, "path={path} got={res:?}");
            assert!(!res.file_name.is_empty());
        }
    }

    #[test]
    fn safetensors_header_inspection_overrides_generic_filename() {
        let dir =
            std::env::temp_dir().join(format!("ferrite-studio-st-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lora_path = dir.join("mysterious_weights.safetensors");
        let hdr = br#"{"double_blocks.0.img_attn.qkv.lora_A.weight":{"dtype":"BF16","shape":[16,3072],"data_offsets":[0,0]},"double_blocks.0.img_attn.qkv.lora_B.weight":{"dtype":"BF16","shape":[9216,16],"data_offsets":[0,0]}}"#;
        let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hdr);
        std::fs::write(&lora_path, raw).unwrap();

        let classified = classify_dropped_file(lora_path.to_str().unwrap());
        assert_eq!(classified.kind, DroppedFileKind::LoraAdapter);
        assert_eq!(classified.confidence, "header");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recipe_validation_rejects_non_finite_and_oversized_files() {
        let mut r = FerriteRecipe::default();
        r.advanced.untwist = f32::NAN;
        assert!(r.validate().is_err());

        let mut r2 = FerriteRecipe::default();
        r2.loras.push(LoraEntry {
            path: "a.safetensors".into(),
            name: "a".into(),
            strength: f32::INFINITY,
            folded: false,
        });
        assert!(r2.validate().is_err());

        let mut r3 = FerriteRecipe::default();
        r3.refs.push(RefEntry {
            path: "ref.png".into(),
            name: "ref".into(),
            kind: RefKind::Image,
            weight: f32::NEG_INFINITY,
        });
        assert!(r3.validate().is_err());

        let dir =
            std::env::temp_dir().join(format!("ferrite-studio-big-recipe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let big = dir.join("huge.ferrite.json");
        std::fs::write(&big, vec![b' '; 4 * 1024 * 1024 + 16]).unwrap();
        let err = FerriteRecipe::load_from_file(&big).unwrap_err();
        assert!(err.to_string().contains("4 MiB"), "unexpected err: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_v1_recipe_json_deserializes_with_w2e_defaults() {
        let legacy = r#"{
            "schema_version": 1,
            "model": "klein-4b",
            "quant": "nvfp4",
            "prompt": "editorial portrait",
            "seed": 42,
            "width": 1024,
            "height": 1024,
            "steps": 4,
            "denoise": 1.0
        }"#;
        let r = FerriteRecipe::from_json_str(legacy).expect("legacy recipe must load");
        assert_eq!(r.optical_preset, OpticalPreset::V42Balanced);
        assert_eq!(r.pop_strength, 1.0);
        assert_eq!(r.advanced.sampler, SamplerKind::Euler);
        assert_eq!(r.advanced.scheduler, SchedulerKind::Flux2);
        assert_eq!(r.advanced.guidance, GuidanceMode::Standard);
        assert_eq!(r.advanced.noise_color, NoiseColorMode::White);
        assert_eq!(r.advanced.noise_color_strength, 0.0);
        assert_eq!(r.advanced.edit_task, EditTaskMode::Outpaint);
        assert_eq!(r.advanced.edit_blend, EditBlendMode::Poisson);
        assert_eq!(r.advanced.outpaint_pad, OutpaintPadMode::Gray808080);
        assert!(r.advanced.matting.defringe_mlfe);
        assert!(r.advanced.matting.guided_refine);
        assert_eq!(r.advanced.matting.guided_radius, 10);
        assert!((r.advanced.matting.guided_eps - 0.0004).abs() < 1e-7);
    }

    #[test]
    fn w2e_validation_distilled_guard_and_enum_c_mappings() {
        // Explicit serde names match TypeScript union literals verbatim.
        assert_eq!(
            serde_json::to_string(&SamplerKind::Res2m).unwrap(),
            "\"res_2m\""
        );
        assert_eq!(
            serde_json::to_string(&SamplerKind::Res2s).unwrap(),
            "\"res_2s\""
        );
        assert_eq!(
            serde_json::to_string(&SamplerKind::Dpmpp2m).unwrap(),
            "\"dpmpp_2m\""
        );
        assert_eq!(
            serde_json::to_string(&SchedulerKind::Beta57).unwrap(),
            "\"beta57\""
        );
        assert_eq!(
            serde_json::to_string(&OpticalPreset::V42Balanced).unwrap(),
            "\"v42_balanced\""
        );
        assert_eq!(
            serde_json::to_string(&OutpaintPadMode::Gray808080).unwrap(),
            "\"gray_808080\""
        );

        // Default blend modes: MG Poisson for outpaint, Multi-Band for object removal.
        assert_eq!(
            EditTaskMode::Outpaint.default_blend_mode(),
            EditBlendMode::Poisson
        );
        assert_eq!(
            EditTaskMode::ObjectRemoval.default_blend_mode(),
            EditBlendMode::Multiband
        );

        // T=4 distilled guard falls back RES-2S -> Euler and CFG-Zero*/APG -> Standard.
        let mut r = FerriteRecipe {
            steps: 4,
            ..FerriteRecipe::default()
        };
        r.advanced.sampler = SamplerKind::Res2s;
        r.advanced.guidance = GuidanceMode::CfgZeroStar;
        assert_eq!(r.effective_sampler(), SamplerKind::Euler);
        assert_eq!(r.effective_guidance(), GuidanceMode::Standard);

        r.steps = 20;
        assert_eq!(r.effective_sampler(), SamplerKind::Res2s);
        assert_eq!(r.effective_guidance(), GuidanceMode::CfgZeroStar);

        // MiniMax H3 4 MP soft warning predicate.
        let mut h3 = FerriteRecipe {
            model: "minimax-h3".into(),
            width: 1024,
            height: 1024,
            ..FerriteRecipe::default()
        };
        assert!(h3.minimax_h3_below_min_resolution());
        h3.width = 2048;
        h3.height = 2048;
        assert!(!h3.minimax_h3_below_min_resolution());

        // Range validation rejects out-of-bounds / NaN inputs.
        let mut bad_pop = FerriteRecipe {
            pop_strength: 1.8,
            ..FerriteRecipe::default()
        };
        assert!(bad_pop.validate().is_err());
        bad_pop.pop_strength = f32::NAN;
        assert!(bad_pop.validate().is_err());

        let mut bad_pink = FerriteRecipe::default();
        bad_pink.advanced.noise_color_strength = 0.25;
        assert!(bad_pink.validate().is_err());

        let mut bad_rad = FerriteRecipe::default();
        bad_rad.advanced.matting.guided_radius = 0;
        assert!(bad_rad.validate().is_err());

        let mut bad_eps = FerriteRecipe::default();
        bad_eps.advanced.matting.guided_eps = 0.0;
        assert!(bad_eps.validate().is_err());

        // C enum mappings match headers.
        assert_eq!(
            OpticalPreset::V42Balanced.to_c_enum(),
            FDIT_OPT_PRESET_V42_BALANCED
        );
        assert_eq!(
            OpticalPreset::V42LeicaPop.to_c_enum(),
            FDIT_OPT_PRESET_V42_LEICA_POP
        );
        assert_eq!(
            OpticalPreset::V41Legacy.to_c_enum(),
            FDIT_OPT_PRESET_V41_LEGACY
        );
        assert_eq!(EditBlendMode::Poisson.to_c_enum(), FDIT_EDIT_BLEND_POISSON);
        assert_eq!(
            EditBlendMode::Multiband.to_c_enum(),
            FDIT_EDIT_BLEND_MULTIBAND
        );
        assert_eq!(
            OutpaintPadMode::Gray808080.to_c_enum(),
            FDIT_OUTPAINT_PAD_GRAY_808080
        );
        assert_eq!(
            OutpaintPadMode::Harmonic.to_c_enum(),
            FDIT_OUTPAINT_PAD_HARMONIC
        );
        assert_eq!(
            OutpaintPadMode::MirrorBlur.to_c_enum(),
            FDIT_OUTPAINT_PAD_MIRROR_BLUR
        );
    }

    #[test]
    fn w6b3b_new_fields_serde_defaults_and_round_trip() {
        // Minimal legacy JSON still parses (backward compatibility).
        let minimal = r#"{
            "schema_version": 1, "model": "klein-4b", "quant": "nvfp4",
            "prompt": "p", "seed": 7, "width": 1024, "height": 1024,
            "steps": 4, "denoise": 1.0
        }"#;
        let r = FerriteRecipe::from_json_str(minimal).expect("minimal parse");
        assert_eq!(r.advanced.step_cache_mode, StepCacheMode::None);
        assert_eq!(r.advanced.step_cache_interval, 1);
        assert_eq!(r.advanced.detail_daemon_start, 2);
        assert_eq!(r.advanced.detail_daemon_end, 3);
        assert_eq!(r.advanced.fresca_scale_low, 1.0);
        assert!(r.kv_cache_load_path.is_none());
        assert!(r.kv_cache_save_path.is_none());
        assert!(r.ref_images.is_empty());

        // New variants + fields round-trip through serde.
        let full = r#"{
            "schema_version": 1, "model": "flux3", "quant": "nvfp4",
            "prompt": "p", "seed": 7, "width": 1024, "height": 1024,
            "steps": 8, "denoise": 1.0,
            "advanced": {
                "sampler": "heun_pp", "scheduler": "gits",
                "guidance": "apg", "cfg_zero_init_steps": 2,
                "apg_momentum": 0.5, "apg_norm_threshold": 1.25,
                "fresca_scale_low": 0.8, "fresca_scale_high": 1.4,
                "step_cache_mode": "taylorseer", "step_cache_threshold": 0.3,
                "step_cache_interval": 2, "step_cache_warmup": 1,
                "detail_daemon_start": 3, "detail_daemon_end": 6,
                "detail_daemon_bias": -0.1, "detail_daemon_exponent": 1.5
            },
            "kv_cache_load_path": "/tmp/a.fditkv",
            "kv_cache_save_path": "/tmp/b.fditkv",
            "ref_images": ["/tmp/r1.png", "/tmp/r2.png"]
        }"#;
        let r2 = FerriteRecipe::from_json_str(full).expect("full parse");
        assert_eq!(r2.advanced.sampler, SamplerKind::HeunPp);
        assert_eq!(r2.advanced.scheduler, SchedulerKind::Gits);
        assert_eq!(r2.advanced.guidance, GuidanceMode::Apg);
        assert_eq!(r2.advanced.step_cache_mode, StepCacheMode::Taylorseer);
        assert_eq!(r2.advanced.detail_daemon_end, 6);
        assert_eq!(r2.kv_cache_load_path.as_deref(), Some("/tmp/a.fditkv"));
        assert_eq!(r2.ref_images.len(), 2);
        let json = serde_json::to_value(&r2).unwrap();
        assert_eq!(json["advanced"]["sampler"], "heun_pp");
        assert_eq!(json["advanced"]["scheduler"], "gits");
        assert_eq!(json["advanced"]["step_cache_mode"], "taylorseer");

        // C enum mappings for the new variants.
        assert_eq!(SamplerKind::HeunPp.to_c_enum(), FDIT_SAMPLER_HEUN_PP);
        assert_eq!(SamplerKind::Res3s.to_c_enum(), FDIT_SAMPLER_RES_3S);
        assert_eq!(SchedulerKind::Gits.to_c_enum(), FDIT_SCHED_GITS);
        assert!(SamplerKind::Res3s.is_distilled_compatible());
        assert!(!SamplerKind::HeunPp.is_distilled_compatible());

        // Validation rejects bad daemon windows.
        let mut bad = r.clone();
        bad.advanced.detail_daemon_start = 5;
        bad.advanced.detail_daemon_end = 2;
        assert!(bad.validate().is_err());
    }
}
