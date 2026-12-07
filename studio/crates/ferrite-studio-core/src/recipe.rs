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
    FDIT_STOCK_AGX_NEUTRAL, FDIT_STOCK_PORTRA_400, FDIT_STOCK_PROVIA_100F, FDIT_STOCK_TRIX_400,
    FDIT_STOCK_VISION3_250D, FDIT_STOCK_VISION3_500T,
};

/// Current `.ferrite.json` camera recipe schema version.
pub const RECIPE_SCHEMA_VERSION: u32 = 1;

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
    pub lut_cube: Option<String>,
    #[serde(default)]
    pub advanced: AdvancedSettings,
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
            lut_cube: None,
            advanced: AdvancedSettings::default(),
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
        Ok(())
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
}
