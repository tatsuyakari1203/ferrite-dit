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
    #[arg(long = "model", value_name = "ID=PATH", global = true)]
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
    /// LoRA dry-run / fold.
    Lora {
        #[command(subcommand)]
        cmd: LoraCmd,
    },
    /// Run the ferrite-server HTTP API in-process.
    Serve(ServeArgs),
}

#[derive(Subcommand, Debug)]
pub enum ModelsCmd {
    /// List registered models.
    List,
    /// Load/register a model asset.
    Load {
        /// Model slot: `dit` (default), `vae`, `te`, `tokenizer`, `library`, `seedvr2_vae`, `minimax_vae`.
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
    #[value(name = "dpmpp2m")]
    Dpmpp2m,
}

impl SamplerArg {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::Res2s => "res_2s",
            Self::Res2m => "res_2m",
            Self::ErSde => "er_sde",
            Self::Dpmpp2m => "dpmpp_2m",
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
            width: 1024,
            height: 1024,
            steps: 4,
            cfg: 3.5,
            seed: 42_071,
            sampler: SamplerArg::Euler,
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
