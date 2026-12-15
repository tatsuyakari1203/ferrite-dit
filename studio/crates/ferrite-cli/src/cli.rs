//! Clap command-line surface for `ferrite`.

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

/// Unified dual-mode CLI for Ferrite-DiT.
#[derive(Parser)]
#[command(
    name = "ferrite",
    about = "Unified dual-mode CLI for Ferrite-DiT (local StudioService or remote ferrite-server)"
)]
pub struct Cli {
    /// Remote `ferrite-server` base URL (`http://` or `https://` only).
    #[arg(long, env = "FERRITE_SERVER", global = true, value_name = "URL")]
    pub server: Option<String>,
    /// Bearer API key for remote mode (never logged).
    #[arg(long, env = "FERRITE_API_KEY", global = true)]
    pub api_key: Option<String>,
    /// Emit machine-readable JSON on stdout (progress/status logs go to stderr).
    #[arg(long, global = true)]
    pub json: bool,
    /// Path to the `ferrite_dit` C ABI library.
    #[arg(long, env = "FERRITE_DIT_LIB", global = true)]
    pub lib: Option<PathBuf>,
    /// Register a model checkpoint (`ID=PATH`, repeatable).
    #[arg(long = "register-model", value_name = "ID=PATH", global = true)]
    pub models: Vec<String>,
    /// VAE checkpoint path.
    #[arg(long, global = true)]
    pub vae: Option<PathBuf>,
    /// Text-encoder checkpoint path.
    #[arg(long, global = true)]
    pub te: Option<PathBuf>,
    /// HuggingFace tokenizer directory/file path.
    #[arg(long, global = true)]
    pub tokenizer: Option<PathBuf>,
    /// SeedVR2 VAE checkpoint path.
    #[arg(long = "seedvr2-vae", global = true)]
    pub seedvr2_vae: Option<PathBuf>,
    /// MiniMax VAE checkpoint path.
    #[arg(long = "minimax-vae", global = true)]
    pub minimax_vae: Option<PathBuf>,
    /// MoGe-2 depth checkpoint path (registered into the local service's AuxPaths).
    #[arg(long, global = true)]
    pub moge2: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

/// Custom `Debug` so the plaintext bearer key is never printed.
impl std::fmt::Debug for Cli {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cli")
            .field("server", &self.server)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("json", &self.json)
            .field("lib", &self.lib)
            .field("models", &self.models)
            .field("vae", &self.vae)
            .field("te", &self.te)
            .field("tokenizer", &self.tokenizer)
            .field("seedvr2_vae", &self.seedvr2_vae)
            .field("minimax_vae", &self.minimax_vae)
            .field("moge2", &self.moge2)
            .field("command", &self.command)
            .finish()
    }
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Print a health snapshot (local service or remote `/v1/health`).
    Health,
    /// Model registry operations.
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Text-to-image generation.
    Generate(GenArgs),
    /// Reference-image edit generation.
    Edit(EditArgs),
    /// SeedVR2 upscale.
    Upscale(UpscaleArgs),
    /// Darkroom grade a stored shot.
    Darkroom(DarkroomArgs),
    /// MoGe-2 metric depth estimate / physical optical bokeh (Wave FD-W10c2).
    Depth {
        #[command(subcommand)]
        cmd: DepthCmd,
    },
    /// PramaLLC/BEN3 foreground matting (Wave FD-W11d).
    Matting {
        #[command(subcommand)]
        cmd: MattingCmd,
    },
    /// LoRA dry-run / fold.
    Lora {
        #[command(subcommand)]
        cmd: LoraCmd,
    },
    /// V7 zero-silhouette-mask optical 3D sculpt over an input image (Wave FD-W24c).
    OpticalSculpt(OpticalSculptArgs),
    /// Zero-Python Qwen-Image-2.1 text-to-image run via the native FD-Q21 pipeline (Wave FD-W24c).
    Qwen21Run(Qwen21RunArgs),
    /// Zero-Python Qwen-Image-2.1 zero-reload multi-photo batch via a JSON manifest (Wave FD-W24d).
    Qwen21Batch(Qwen21BatchArgs),
    /// V8 3-band OKLab optical skin-blotch evening with chain shield (Wave FD-W25h).
    SkinBlotchV8(SkinBlotchV8Args),
    /// Zero-Python 0-ULP post-composite chain & multi-ROI restore (Wave FD-W25h).
    RoiChainLock(RoiChainLockArgs),
    /// Zero-Python 4-stage optical lens match, wide 13mm f/1.4 -> 27mm f/1.2 Pro character (Wave FD-W25n).
    LensMatch(LensMatchArgs),
    /// Run the ferrite-server HTTP API in-process.
    Serve(ServeArgs),
}

#[derive(Subcommand, Debug)]
pub enum ModelsCmd {
    /// List registered models.
    List,
    /// Load/register a model asset.
    Load {
        /// Model slot: `dit` (default), `vae`, `te`, `tokenizer`, `library`, `seedvr2_vae`, `minimax_vae`, or `moge2`.
        #[arg(long, default_value_t = String::from("dit"))]
        kind: String,
        /// Checkpoint path.
        #[arg(long)]
        path: PathBuf,
        /// Optional model id (defaults to the file stem).
        #[arg(long)]
        id: Option<String>,
    },
    /// Unload all loaded models.
    Unload,
}

#[derive(Subcommand, Debug)]
pub enum LoraCmd {
    /// Dry-run LoRA compatibility against a base model.
    DryRun {
        /// LoRA checkpoint path.
        #[arg(long)]
        path: PathBuf,
        /// LoRA strength scale.
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Base model id.
        #[arg(long)]
        model: Option<String>,
    },
    /// Fold LoRA weights into a base checkpoint.
    Fold {
        /// LoRA checkpoint path.
        #[arg(long)]
        path: PathBuf,
        /// LoRA strength scale.
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        /// Base model id.
        #[arg(long)]
        model: Option<String>,
        /// Output folded checkpoint path (defaults to `<path>.folded.safetensors`).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Image output format for generate/edit/upscale.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    #[value(name = "png")]
    Png,
    #[value(name = "jpg")]
    Jpg,
    #[value(name = "exr")]
    Exr,
}

/// Darkroom render format.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DarkroomFormat {
    #[default]
    #[value(name = "png")]
    Png,
    #[value(name = "jpg")]
    Jpg,
    #[value(name = "webp")]
    Webp,
    #[value(name = "exr")]
    Exr,
}

impl DarkroomFormat {
    /// Server-side `preview_format` name (`jpeg` for jpg).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpg => "jpeg",
            Self::Webp => "webp",
            Self::Exr => "exr",
        }
    }
}

/// Sampler choice mapped onto `FerriteRecipe`'s `SamplerKind` serde names.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum SamplerArg {
    #[default]
    #[value(name = "euler")]
    Euler,
    #[value(name = "res2s")]
    Res2s,
    #[value(name = "res2m")]
    Res2m,
    #[value(name = "er_sde")]
    ErSde,
    #[value(name = "grad_est")]
    GradEst,
    #[value(name = "dpmpp2m")]
    Dpmpp2m,
    /// Wave FD-W6b: 2 NFE/step predictor-corrector Heun++ sampler.
    #[value(name = "heun_pp")]
    HeunPp,
    /// Wave FD-W6b: 1 NFE/step exponential-integrator RES-3S sampler.
    #[value(name = "res_3s")]
    Res3s,
    /// Wave FD-W34: 1-NFE/step damped 2nd-order Adams-Bashforth multistep (Ideogram 4.6 AB2).
    #[value(name = "ab2")]
    Ab2,
}

impl SamplerArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::Res2s => "res_2s",
            Self::Res2m => "res_2m",
            Self::ErSde => "er_sde",
            Self::GradEst => "grad_est",
            Self::Dpmpp2m => "dpmpp_2m",
            Self::HeunPp => "heun_pp",
            Self::Res3s => "res_3s",
            Self::Ab2 => "ab2",
        }
    }
}

/// Sigma schedule choice mapped onto `FerriteRecipe`'s `SchedulerKind` serde names.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum ScheduleArg {
    #[default]
    #[value(name = "flux2")]
    Flux2,
    #[value(name = "beta57")]
    Beta57,
    #[value(name = "beta")]
    Beta,
    #[value(name = "bong_tangent")]
    BongTangent,
    #[value(name = "linear_quadratic")]
    LinearQuadratic,
    #[value(name = "kl_optimal")]
    KlOptimal,
    /// Wave FD-W6b GITs sigma schedule.
    #[value(name = "gits")]
    Gits,
}

impl ScheduleArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flux2 => "flux2",
            Self::Beta57 => "beta57",
            Self::Beta => "beta",
            Self::BongTangent => "bong_tangent",
            Self::LinearQuadratic => "linear_quadratic",
            Self::KlOptimal => "kl_optimal",
            Self::Gits => "gits",
        }
    }
}

/// Guidance operator mapped onto `FerriteRecipe`'s `GuidanceMode` serde names.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum GuidanceModeArg {
    #[default]
    #[value(name = "standard")]
    Standard,
    #[value(name = "cfg_zero_star")]
    CfgZeroStar,
    #[value(name = "apg")]
    Apg,
    #[value(name = "fresca")]
    Fresca,
}

impl GuidanceModeArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::CfgZeroStar => "cfg_zero_star",
            Self::Apg => "apg",
            Self::Fresca => "fresca",
        }
    }
}

/// Step-cache mode mapped onto `FerriteRecipe`'s `StepCacheMode` serde names.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum StepCacheArg {
    #[default]
    #[value(name = "none")]
    None,
    #[value(name = "fbc")]
    Fbc,
    #[value(name = "taylorseer")]
    Taylorseer,
    #[value(name = "magcache")]
    Magcache,
}

impl StepCacheArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fbc => "fbc",
            Self::Taylorseer => "taylorseer",
            Self::Magcache => "magcache",
        }
    }
}

/// Color-fix mode mapped onto `FerriteRecipe`'s `ColorFixMode` serde names.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum ColorFixArg {
    #[default]
    #[value(name = "lab")]
    Lab,
    #[value(name = "wavelet")]
    Wavelet,
    #[value(name = "adain")]
    Adain,
}

impl ColorFixArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lab => "lab",
            Self::Wavelet => "wavelet",
            Self::Adain => "adain",
        }
    }
}

/// E1-v2c edit mode selector (`FerriteRecipe::edit_mode` wire strings).
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum EditModeArg {
    #[value(name = "inpaint")]
    Inpaint,
    #[value(name = "eraser")]
    Eraser,
    #[value(name = "outpaint")]
    Outpaint,
}

impl EditModeArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inpaint => "inpaint",
            Self::Eraser => "eraser",
            Self::Outpaint => "outpaint",
        }
    }
}

/// Alpha handling for masked edits (`FerriteRecipe::alpha_mode` wire strings).
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum AlphaModeArg {
    #[value(name = "straight")]
    Straight,
    #[value(name = "premultiplied")]
    Premultiplied,
}

impl AlphaModeArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Straight => "straight",
            Self::Premultiplied => "premultiplied",
        }
    }
}

/// Upscale factor.
#[derive(ValueEnum, Clone, Copy, Debug, Default)]
pub enum ScaleArg {
    #[value(name = "2")]
    #[default]
    Two,
    #[value(name = "4")]
    Four,
}

impl ScaleArg {
    pub fn multiplier(self) -> u32 {
        match self {
            Self::Two => 2,
            Self::Four => 4,
        }
    }
}

#[derive(clap::Args, Debug)]
pub struct GenArgs {
    /// Prompt text.
    #[arg(long)]
    pub prompt: String,
    /// Negative prompt text.
    #[arg(long, default_value_t = String::new())]
    pub negative: String,
    /// Model id (e.g. klein-4b, flux3, z-image-turbo, z-image-base, z-image-edit).
    #[arg(long, default_value_t = String::from("klein-4b"))]
    pub model: String,
    /// Z-Image 16-ch VAE checkpoint override (for z-image-* models).
    #[arg(long = "zimage-vae-path", value_name = "PATH")]
    pub zimage_vae_path: Option<PathBuf>,
    /// Output width in pixels.
    #[arg(long, default_value_t = 1024)]
    pub width: u32,
    /// Output height in pixels.
    #[arg(long, default_value_t = 1024)]
    pub height: u32,
    /// Denoising steps.
    #[arg(long, default_value_t = 4)]
    pub steps: u32,
    /// Classifier-free guidance scale.
    #[arg(long, default_value_t = 3.5)]
    pub cfg: f32,
    /// Deterministic seed.
    #[arg(long, default_value_t = 42_071)]
    pub seed: u64,
    /// Sampler.
    #[arg(long, value_enum, default_value_t = SamplerArg::Euler)]
    pub sampler: SamplerArg,
    /// Sigma schedule (`gits` added by Wave FD-W6b).
    #[arg(long, value_enum, default_value_t = ScheduleArg::Flux2)]
    pub schedule: ScheduleArg,
    /// Guidance operator (CFG-Zero* / APG / FreSca).
    #[arg(long = "guidance-mode", value_enum, default_value_t = GuidanceModeArg::Standard)]
    pub guidance_mode: GuidanceModeArg,
    /// CFG-Zero* zero-init step budget.
    #[arg(long = "cfg-zero-init-steps", default_value_t = 0)]
    pub cfg_zero_init_steps: u32,
    /// APG momentum beta in `[0.0, 1.0]`.
    #[arg(long = "apg-momentum", default_value_t = 0.0)]
    pub apg_momentum: f32,
    /// FreSca low-frequency scale.
    #[arg(long = "fresca-scale-low", default_value_t = 1.0)]
    pub fresca_scale_low: f32,
    /// FreSca high-frequency scale.
    #[arg(long = "fresca-scale-high", default_value_t = 1.0)]
    pub fresca_scale_high: f32,
    /// Step-cache mode (FBC / TaylorSeer / MagCache).
    #[arg(long = "step-cache", value_enum, default_value_t = StepCacheArg::None)]
    pub step_cache: StepCacheArg,
    /// Step-cache skip threshold (MagCache magnitude ratio / FBC relative-L1).
    #[arg(long = "step-cache-threshold", default_value_t = 0.0)]
    pub step_cache_threshold: f32,
    /// Step-cache cadence (`>= 1`).
    #[arg(long = "step-cache-interval", default_value_t = 1)]
    pub step_cache_interval: i32,
    /// Steps below which the cache always bypasses (`>= 0`).
    #[arg(long = "step-cache-warmup", default_value_t = 0)]
    pub step_cache_warmup: i32,
    /// Clamped Detail Daemon delta (steps 2-3 only; omitted = recipe default).
    #[arg(long = "detail-daemon")]
    pub detail_daemon: Option<f32>,
    /// `.fditkv` reference KV bank to LOAD before the run.
    #[arg(long = "kv-load", value_name = "PATH")]
    pub kv_load: Option<PathBuf>,
    /// `.fditkv` reference KV bank to SAVE after the run.
    #[arg(long = "kv-save", value_name = "PATH")]
    pub kv_save: Option<PathBuf>,
    /// Multi-reference image path (repeatable; FLUX.3 `image_cond` conditioning).
    #[arg(long = "ref-image", value_name = "PATH")]
    pub ref_images: Vec<PathBuf>,
    /// Apply the V4 optical depth pass.
    #[arg(long = "optical-v4")]
    pub optical_v4: bool,
    /// VAE despike post-pass.
    #[arg(long = "vae-despike")]
    pub vae_despike: bool,
    /// Color-fix mode.
    #[arg(long = "color-fix", value_enum, default_value_t = ColorFixArg::Lab)]
    pub color_fix: ColorFixArg,
    /// Reference image (repeatable).
    #[arg(long = "ref", value_name = "PATH")]
    pub refs: Vec<PathBuf>,
    /// Mask image.
    #[arg(long)]
    pub mask: Option<PathBuf>,
    /// Output format.
    #[arg(long, value_enum, default_value_t = Format::Png)]
    pub format: Format,
    /// Output file path (atomic write).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

impl Default for GenArgs {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            model: String::from("klein-4b"),
            zimage_vae_path: None,
            width: 1024,
            height: 1024,
            steps: 4,
            cfg: 3.5,
            seed: 42_071,
            sampler: SamplerArg::Euler,
            schedule: ScheduleArg::Flux2,
            guidance_mode: GuidanceModeArg::Standard,
            cfg_zero_init_steps: 0,
            apg_momentum: 0.0,
            fresca_scale_low: 1.0,
            fresca_scale_high: 1.0,
            step_cache: StepCacheArg::None,
            step_cache_threshold: 0.0,
            step_cache_interval: 1,
            step_cache_warmup: 0,
            detail_daemon: None,
            kv_load: None,
            kv_save: None,
            ref_images: Vec::new(),
            optical_v4: false,
            vae_despike: false,
            color_fix: ColorFixArg::Lab,
            refs: Vec::new(),
            mask: None,
            format: Format::Png,
            output: None,
        }
    }
}

#[derive(clap::Args, Debug, Default)]
pub struct EditArgs {
    /// Input reference image.
    #[arg(long)]
    pub input: PathBuf,
    /// Prompt text.
    #[arg(long)]
    pub prompt: String,
    /// Mask image.
    #[arg(long)]
    pub mask: Option<PathBuf>,
    /// Model id.
    #[arg(long, default_value_t = String::from("klein-4b"))]
    pub model: String,
    /// Output width in pixels.
    #[arg(long, default_value_t = 1024)]
    pub width: u32,
    /// Output height in pixels.
    #[arg(long, default_value_t = 1024)]
    pub height: u32,
    /// Denoising steps.
    #[arg(long, default_value_t = 4)]
    pub steps: u32,
    /// Classifier-free guidance scale.
    #[arg(long, default_value_t = 3.5)]
    pub cfg: f32,
    /// Deterministic seed.
    #[arg(long, default_value_t = 42_071)]
    pub seed: u64,
    /// Sampler.
    #[arg(long, value_enum, default_value_t = SamplerArg::Euler)]
    pub sampler: SamplerArg,
    /// Sigma schedule (`gits` added by Wave FD-W6b).
    #[arg(long, value_enum, default_value_t = ScheduleArg::Flux2)]
    pub schedule: ScheduleArg,
    /// Guidance operator (CFG-Zero* / APG / FreSca).
    #[arg(long = "guidance-mode", value_enum, default_value_t = GuidanceModeArg::Standard)]
    pub guidance_mode: GuidanceModeArg,
    /// CFG-Zero* zero-init step budget.
    #[arg(long = "cfg-zero-init-steps", default_value_t = 0)]
    pub cfg_zero_init_steps: u32,
    /// APG momentum beta in `[0.0, 1.0]`.
    #[arg(long = "apg-momentum", default_value_t = 0.0)]
    pub apg_momentum: f32,
    /// FreSca low-frequency scale.
    #[arg(long = "fresca-scale-low", default_value_t = 1.0)]
    pub fresca_scale_low: f32,
    /// FreSca high-frequency scale.
    #[arg(long = "fresca-scale-high", default_value_t = 1.0)]
    pub fresca_scale_high: f32,
    /// Step-cache mode (FBC / TaylorSeer / MagCache).
    #[arg(long = "step-cache", value_enum, default_value_t = StepCacheArg::None)]
    pub step_cache: StepCacheArg,
    /// Step-cache skip threshold (MagCache magnitude ratio / FBC relative-L1).
    #[arg(long = "step-cache-threshold", default_value_t = 0.0)]
    pub step_cache_threshold: f32,
    /// Step-cache cadence (`>= 1`).
    #[arg(long = "step-cache-interval", default_value_t = 1)]
    pub step_cache_interval: i32,
    /// Steps below which the cache always bypasses (`>= 0`).
    #[arg(long = "step-cache-warmup", default_value_t = 0)]
    pub step_cache_warmup: i32,
    /// Clamped Detail Daemon delta (steps 2-3 only; omitted = recipe default).
    #[arg(long = "detail-daemon")]
    pub detail_daemon: Option<f32>,
    /// E1-v2c edit mode (`inpaint` with a bound mask is the server default).
    #[arg(long = "edit-mode", value_enum)]
    pub edit_mode: Option<EditModeArg>,
    /// Alpha handling for masked edits.
    #[arg(long = "alpha-mode", value_enum)]
    pub alpha_mode: Option<AlphaModeArg>,
    /// `.fditkv` reference KV bank to LOAD before the run.
    #[arg(long = "kv-load", value_name = "PATH")]
    pub kv_load: Option<PathBuf>,
    /// `.fditkv` reference KV bank to SAVE after the run.
    #[arg(long = "kv-save", value_name = "PATH")]
    pub kv_save: Option<PathBuf>,
    /// Multi-reference image path (repeatable; FLUX.3 `image_cond` conditioning).
    #[arg(long = "ref-image", value_name = "PATH")]
    pub ref_images: Vec<PathBuf>,
    /// Apply the V4 optical depth pass.
    #[arg(long = "optical-v4")]
    pub optical_v4: bool,
    /// VAE despike post-pass.
    #[arg(long = "vae-despike")]
    pub vae_despike: bool,
    /// Color-fix mode.
    #[arg(long = "color-fix", value_enum, default_value_t = ColorFixArg::Lab)]
    pub color_fix: ColorFixArg,
    /// Output format.
    #[arg(long, value_enum, default_value_t = Format::Png)]
    pub format: Format,
    /// Output file path (atomic write).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

#[derive(clap::Args, Debug, Default)]
pub struct UpscaleArgs {
    /// Input image.
    #[arg(long)]
    pub input: PathBuf,
    /// Upscale factor.
    #[arg(long, value_enum, default_value_t = ScaleArg::Two)]
    pub scale: ScaleArg,
    /// Model id.
    #[arg(long, default_value_t = String::from("seedvr2-7b-sharp"))]
    pub model: String,
    /// Deterministic seed.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Color-fix mode (routed through the optical-optimized `upscale_seedvr2_opt` path).
    #[arg(long = "color-fix", value_enum, default_value_t = ColorFixArg::Lab)]
    pub color_fix: ColorFixArg,
    /// Output file path (atomic write).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

#[derive(clap::Args, Debug, Default)]
pub struct DarkroomArgs {
    /// Stored shot id.
    #[arg(long)]
    pub shot_id: String,
    /// Texture slider (server-modelled; default 35).
    #[arg(long)]
    pub texture: Option<f32>,
    /// Atmosphere slider (server-modelled; default 30).
    #[arg(long)]
    pub atmosphere: Option<f32>,
    /// Film-grade slider (server-modelled; default 35).
    #[arg(long)]
    pub film_grade: Option<f32>,
    /// Film stock (`agx_neutral`, `portra_400`, `vision3_250d`, `vision3_500t`, `provia_100f`, `trix_400`).
    #[arg(long)]
    pub film_stock: Option<String>,
    /// Output format.
    #[arg(long, value_enum, default_value_t = DarkroomFormat::Png)]
    pub format: DarkroomFormat,
    /// Output file path (atomic write).
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

impl DarkroomArgs {
    /// Build the `DarkroomPreviewRequest` JSON body (extra sliders are passed through;
    /// the server ignores fields it does not model).
    pub fn to_request_json(&self) -> serde_json::Value {
        let mut request = serde_json::json!({
            "sliders": {
                "texture": self.texture.unwrap_or(35.0),
                "atmosphere": self.atmosphere.unwrap_or(30.0),
                "film_grade": self.film_grade.unwrap_or(35.0),
            },
            "pop_strength": 1.0,
        });
        // `DarkroomPreviewRequest.film_stock` has no serde default, so always send one
        // (the CLI default matches `FilmStock::AgxNeutral`).
        let stock = self
            .film_stock
            .clone()
            .unwrap_or_else(|| String::from("agx_neutral"));
        if let Some(obj) = request.as_object_mut() {
            obj.insert("film_stock".to_string(), serde_json::json!(stock));
        }
        request
    }
}

#[derive(clap::Args, Debug, Default)]
pub struct ServeArgs {
    /// Bind address (`host:port`).
    #[arg(long, default_value_t = String::from("127.0.0.1:7865"))]
    pub bind: String,
    /// Serve a static UI directory (SPA fallback to `index.html`).
    #[arg(long)]
    pub serve_ui: Option<PathBuf>,
    /// Content-addressed asset store directory.
    #[arg(long)]
    pub asset_dir: Option<PathBuf>,
    /// Asset store byte cap in MiB.
    #[arg(long, default_value_t = 512)]
    pub max_asset_mb: usize,
    /// CORS origin (repeatable; empty = allow any).
    #[arg(long = "cors-origin")]
    pub cors_origins: Vec<String>,
}

/// Wave FD-W10c2 depth modes: MoGe-2 metric depth estimate and physical optical bokeh.
#[derive(Subcommand, Debug)]
pub enum DepthCmd {
    /// Estimate MoGe-2 metric depth (+ optional normal/mask assets) from an input image.
    Estimate(DepthEstimateArgs),
    /// Apply physical linear-light optical depth bokeh to an input image.
    Bokeh(DepthBokehArgs),
}

#[derive(clap::Args, Debug)]
pub struct DepthEstimateArgs {
    /// Input image path (PNG/JPEG/WebP).
    #[arg(long)]
    pub input: PathBuf,
    /// Write the normalized depth preview PNG here.
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
    /// Also request an L2-normal surface-normal PNG asset.
    #[arg(long)]
    pub normal: bool,
    /// Also request a sigmoid confidence-mask PNG asset.
    #[arg(long)]
    pub mask: bool,
}

#[derive(clap::Args, Debug)]
pub struct DepthBokehArgs {
    /// Input image path (PNG/JPEG/WebP).
    #[arg(long)]
    pub input: PathBuf,
    /// Write the bokeh preview PNG here.
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
    /// Metric depth plane rendered sharp (m); server default 2.0 when unset.
    #[arg(long = "focus-depth")]
    pub focus_depth: Option<f32>,
    /// Max |CoC| radius in pixels (cap 128); server default 18 when unset.
    #[arg(long = "aperture-radius-px")]
    pub aperture_radius_px: Option<f32>,
    /// CoC slope for depth < focus_depth; server default 18 when unset.
    #[arg(long = "near-scale")]
    pub near_scale: Option<f32>,
    /// CoC slope for depth > focus_depth; server default 24 when unset.
    #[arg(long = "far-scale")]
    pub far_scale: Option<f32>,
    /// Polygonal iris blades; 0 => circular; server default 6 when unset.
    #[arg(long)]
    pub blades: Option<i32>,
    /// Specular boost multiplier; server default 1.5 when unset.
    #[arg(long = "highlight-gain")]
    pub highlight_gain: Option<f32>,
    /// Linear-light luma threshold for the specular boost; server default 0.8 when unset.
    #[arg(long = "highlight-thresh")]
    pub highlight_thresh: Option<f32>,
}

/// Wave FD-W24c optical sculpt preset selector (maps onto
/// [`ferrite_studio_core::OpticalSculptPreset`]).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OpticalSculptPresetArg {
    /// Exact passthrough (zero opacity; kernel never touches pixels).
    #[value(name = "off")]
    Off,
    /// Gentle D2 editorial grade (default).
    #[value(name = "d2")]
    #[default]
    D2,
    /// Dramatic D3 grade.
    #[value(name = "d3")]
    D3,
}

/// Wave FD-W24c: native zero-Python optical sculpt over a stored image.
#[derive(clap::Args, Debug)]
pub struct OpticalSculptArgs {
    /// Input image path (PNG/JPEG/WebP).
    #[arg(long)]
    pub input: PathBuf,
    /// Output image path (PNG/JPG by extension; atomic write).
    #[arg(short = 'o', long)]
    pub output: PathBuf,
    /// Sculpt grade preset.
    #[arg(long, value_enum, default_value_t = OpticalSculptPresetArg::D2)]
    pub preset: OpticalSculptPresetArg,
    /// Sculpt blend opacity in `[0.0, 1.0]`.
    #[arg(long, default_value_t = 1.0)]
    pub opacity: f32,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W25h skin-blotch preset selector (maps onto
/// [`ferrite_studio_core::SkinBlotchV8Preset`]).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SkinBlotchV8PresetArg {
    /// Exact 0-ULP passthrough (opacity forced to 0.0; kernel bit-copies source).
    #[value(name = "off")]
    Off,
    /// Standard skin gates (`is_angel_tan = 0`; default).
    #[value(name = "standard")]
    #[default]
    Standard,
    /// Angel-tan gates (`is_angel_tan = 1`) plus the cool a/b chroma shift.
    #[value(name = "angel-tan")]
    AngelTan,
}

/// Wave FD-W25h: native zero-Python V8 skin-blotch evening over an input image.
#[derive(clap::Args, Debug)]
pub struct SkinBlotchV8Args {
    /// Input image path (PNG/JPG).
    #[arg(long, value_name = "PATH")]
    pub input: PathBuf,
    /// Output image path (PNG/JPG by extension; atomic write).
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,
    /// Skin-blotch preset.
    #[arg(long, value_enum, default_value_t = SkinBlotchV8PresetArg::Standard)]
    pub preset: SkinBlotchV8PresetArg,
    /// Blend opacity in `[0.0, 1.0]`.
    #[arg(long, default_value_t = 1.0)]
    pub opacity: f32,
    /// Optional grayscale protect mask (PNG/JPG; must match --input dims).
    #[arg(long = "protect-mask", value_name = "PATH")]
    pub protect_mask: Option<PathBuf>,
    /// Optional grayscale chain-shield mask (PNG/JPG; must match --input dims).
    #[arg(long = "chain-mask", value_name = "PATH")]
    pub chain_mask: Option<PathBuf>,
    /// Treat the input as linear light (`input_is_linear = 1`).
    #[arg(long)]
    pub linear: bool,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W25h: native zero-Python 0-ULP post-composite chain & multi-ROI restore.
#[derive(clap::Args, Debug)]
pub struct RoiChainLockArgs {
    /// Composited image path (PNG/JPG).
    #[arg(long, value_name = "PATH")]
    pub composited: PathBuf,
    /// Original reference image path (PNG/JPG; must match --composited dims).
    #[arg(long, value_name = "PATH")]
    pub orig: PathBuf,
    /// Output image path (lossless PNG unless `.jpg`/`.jpeg`; atomic write).
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,
    /// Optional grayscale chain mask (PNG/JPG; must match --composited dims).
    #[arg(long = "chain-mask", value_name = "PATH")]
    pub chain_mask: Option<PathBuf>,
    /// Chain-mask threshold; pixels above it receive the exact original byte.
    #[arg(long = "chain-threshold", default_value_t = 0.15)]
    pub chain_threshold: f32,
    /// Axis-aligned rect `x0,y0,x1,y1[,feather]` (repeatable; <= 16 shapes total).
    #[arg(long, value_name = "SPEC")]
    pub rect: Vec<String>,
    /// Rotated ellipse `cx,cy,rx,ry,angle_rad[,feather]` (repeatable; <= 16 shapes total).
    #[arg(long, value_name = "SPEC")]
    pub ellipse: Vec<String>,
    /// Mark --rect/--ellipse coordinates as normalized `[0..1]`.
    #[arg(long)]
    pub normalized: bool,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W25n: native zero-Python 4-stage optical lens match over an input image.
#[derive(clap::Args, Debug)]
pub struct LensMatchArgs {
    /// Input image path (PNG/JPEG/etc.; loaded as RGB f32 `[0, 1]`).
    #[arg(short = 'i', long, value_name = "PATH")]
    pub input: PathBuf,
    /// Output image path (PNG/JPG by extension; atomic write).
    #[arg(short = 'o', long, value_name = "PATH")]
    pub out: PathBuf,
    /// Lens-match preset: `off`, `wide-13to27` (alias `pro`), `subtle` (alias `natural`).
    #[arg(long, default_value_t = String::from("wide-13to27"))]
    pub preset: String,
    /// Blend opacity in `[0.0, 1.0]`.
    #[arg(long, default_value_t = 1.0)]
    pub opacity: f32,
    /// Treat the input as linear light (`input_is_linear = 1`).
    #[arg(long)]
    pub linear: bool,
    /// Validate args + build the config and emit a JSON summary without loading GPU or writing output.
    #[arg(long = "dry-run")]
    pub dry_run: bool,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W24c: native zero-Python Qwen-Image-2.1 E2E pipeline run.
#[derive(clap::Args, Debug)]
pub struct Qwen21RunArgs {
    /// UTF-8 prompt text (EN/ZH/VI supported).
    #[arg(long)]
    pub prompt: String,
    /// Negative/unconditional prompt (required when `--cfg-scale > 1.001`).
    #[arg(long)]
    pub uncond: Option<String>,
    /// Output image path (PNG/JPG by extension; atomic write).
    #[arg(short = 'o', long)]
    pub output: PathBuf,
    /// DiT safetensors checkpoint path.
    #[arg(long)]
    pub dit: PathBuf,
    /// Text-encoder safetensors checkpoint path.
    #[arg(long)]
    pub te: PathBuf,
    /// VAE safetensors checkpoint path.
    #[arg(long)]
    pub vae: PathBuf,
    /// HuggingFace tokenizer directory path.
    #[arg(long = "tokenizer-dir", value_name = "PATH")]
    pub tokenizer_dir: PathBuf,
    /// Optional LoRA checkpoint path.
    #[arg(long)]
    pub lora: Option<PathBuf>,
    /// Optional FunControlNet checkpoint path.
    #[arg(long = "fun-ctrl", value_name = "PATH")]
    pub fun_ctrl: Option<PathBuf>,
    /// Edit reference image (repeatable; maximum 4).
    #[arg(long = "ref", value_name = "PATH")]
    pub refs: Vec<PathBuf>,
    /// Output width in pixels (multiple of 16).
    #[arg(long, default_value_t = 1024)]
    pub width: u32,
    /// Output height in pixels (multiple of 16).
    #[arg(long, default_value_t = 1024)]
    pub height: u32,
    /// Denoising steps in `[1, 100]`.
    #[arg(long, default_value_t = 8)]
    pub steps: i32,
    /// Classifier-free guidance scale in `[1.0, 10.0]`.
    #[arg(long = "cfg-scale", default_value_t = 1.0)]
    pub cfg_scale: f32,
    /// FlowMatch shift (> 0).
    #[arg(long, default_value_t = 3.0)]
    pub shift: f32,
    /// LoRA strength scale in `[-2.0, 2.0]`.
    #[arg(long = "lora-strength", default_value_t = 0.80)]
    pub lora_strength: f32,
    /// FunControlNet residual strength in `[0.0, 2.0]`.
    #[arg(long = "ctrl-strength", default_value_t = 1.0)]
    pub ctrl_strength: f32,
    /// Deterministic seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Disable Turbo mode (`is_turbo = false`; default is Turbo).
    #[arg(long)]
    pub base: bool,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W24d: native zero-Python Qwen-Image-2.1 zero-reload batch run (1..=64 photos
/// in ONE `fdit_qwen21_pipeline_run_batch_f32` call — no redundant model reloads).
#[derive(clap::Args, Debug)]
pub struct Qwen21BatchArgs {
    /// JSON manifest file containing an array of 1..=64 job objects.
    #[arg(long, value_name = "PATH")]
    pub manifest: PathBuf,
    /// DiT safetensors checkpoint path.
    #[arg(long)]
    pub dit: PathBuf,
    /// Text-encoder safetensors checkpoint path.
    #[arg(long)]
    pub te: PathBuf,
    /// VAE safetensors checkpoint path.
    #[arg(long)]
    pub vae: PathBuf,
    /// HuggingFace tokenizer directory path.
    #[arg(long = "tokenizer-dir", value_name = "PATH")]
    pub tokenizer_dir: PathBuf,
    /// Optional LoRA checkpoint path.
    #[arg(long)]
    pub lora: Option<PathBuf>,
    /// Optional FunControlNet checkpoint path.
    #[arg(long = "fun-ctrl", value_name = "PATH")]
    pub fun_ctrl: Option<PathBuf>,
    /// Override path to `libferrite_dit.so` / `ferrite_dit.dll`.
    #[arg(long = "lib-path", value_name = "PATH")]
    pub lib_path: Option<PathBuf>,
}

/// Wave FD-W11d matting modes: PramaLLC/BEN3 foreground matting.
#[derive(Subcommand, Debug)]
pub enum MattingCmd {
    /// Run PramaLLC/BEN3 foreground matting on an input image.
    Ben3(MattingBen3Args),
}

#[derive(clap::Args, Debug)]
pub struct MattingBen3Args {
    /// Input image path (PNG/JPEG/WebP).
    #[arg(long)]
    pub input: PathBuf,
    /// Write the alpha matte PNG here.
    #[arg(short = 'o', long = "output-alpha")]
    pub output_alpha: Option<PathBuf>,
    /// Also write the straight-alpha RGBA cutout PNG here.
    #[arg(long = "output-rgba")]
    pub output_rgba: Option<PathBuf>,
    /// Explicit BEN3 checkpoint override (service-resolved checkpoint when unset).
    #[arg(long = "model-path")]
    pub model_path: Option<PathBuf>,
    /// Run Color Guided Filter edge refine on the matte inside the cutout pass.
    #[arg(long = "refine-guided")]
    pub refine_guided: bool,
    /// Run Germer 2020 multi-level foreground estimation before packing RGBA.
    #[arg(long = "estimate-fg-ml")]
    pub estimate_fg_ml: bool,
}
