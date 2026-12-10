//! Bounded LRU [`ShotStore`] + pure-Rust PNG/JPEG/WebP codecs (Wave 2C-1).
//!
//! Stores [`StoredShot`] entries (raw **pre-darkroom** linear RGB f32 + sRGB u8 preview + recipe +
//! SHA-256) under a byte budget (default [`DEFAULT_SHOT_STORE_BYTES`] = 256 MiB) with deterministic
//! LRU eviction. All arithmetic is checked/saturating — no panics on overflow.

use std::collections::{HashMap, VecDeque};

use base64::Engine;
use image::{ImageBuffer, ImageFormat};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::recipe::FerriteRecipe;

/// Default byte budget: 256 MiB (preserves dev host RAM headroom).
pub const DEFAULT_SHOT_STORE_BYTES: usize = 256 * 1024 * 1024;

/// Typed error surface for ShotStore + image codec operations.
#[derive(Debug, Error)]
pub enum ShotError {
    /// Zero or overflowing width/height.
    #[error("invalid dimensions: width and height must be non-zero and not overflow")]
    InvalidDimensions,
    /// Buffer length does not match `width * height * 3`.
    #[error("buffer size mismatch")]
    BufferSizeMismatch,
    /// Encoder failed.
    #[error("encode failed: {0}")]
    EncodeFailed(String),
    /// Decoder failed.
    #[error("decode failed: {0}")]
    DecodeFailed(String),
    /// Requested id is absent from the store.
    #[error("not found: {0}")]
    NotFound(String),
}

/// Validate `(width, height)` for an interleaved RGB8 buffer; returns `width * height * 3`.
/// Strictly uses `checked_mul` — rejects zero dims and overflow.
pub fn validate_rgb_dims(width: u32, height: u32) -> Result<usize, ShotError> {
    if width == 0 || height == 0 {
        return Err(ShotError::InvalidDimensions);
    }
    let pixels = width
        .checked_mul(height)
        .ok_or(ShotError::InvalidDimensions)?;
    let bytes = usize::try_from(pixels)
        .ok()
        .and_then(|p| p.checked_mul(3))
        .ok_or(ShotError::InvalidDimensions)?;
    Ok(bytes)
}

/// A stored shot: pre-darkroom raw linear RGB (so Darkroom & Export never double-grade), an sRGB
/// u8 preview, the producing recipe, and a SHA-256 of the preview bytes.
#[derive(Debug, Clone)]
pub struct StoredShot {
    pub id: String,
    pub width: u32,
    pub height: u32,
    /// Pre-darkroom **raw linear** RGB (one f32 per channel). `None` when only a preview exists.
    pub raw_linear_rgb_f32: Option<Vec<f32>>,
    pub preview_rgb8: Vec<u8>,
    pub recipe: FerriteRecipe,
    /// Hex SHA-256 of `preview_rgb8`; filled by [`ShotStore::insert`] when empty.
    pub sha256: String,
    pub created_unix_ms: u64,
}

impl StoredShot {
    /// Build a shot with an empty `sha256` (filled deterministically on [`ShotStore::insert`]).
    pub fn new(
        id: impl Into<String>,
        width: u32,
        height: u32,
        raw_linear_rgb_f32: Option<Vec<f32>>,
        preview_rgb8: Vec<u8>,
        recipe: FerriteRecipe,
        created_unix_ms: u64,
    ) -> Self {
        Self {
            id: id.into(),
            width,
            height,
            raw_linear_rgb_f32,
            preview_rgb8,
            recipe,
            sha256: String::new(),
            created_unix_ms,
        }
    }

    /// Approximate resident byte size (saturating across all components).
    pub fn byte_len(&self) -> usize {
        let raw = self
            .raw_linear_rgb_f32
            .as_ref()
            .map_or(0, |v| v.len().saturating_mul(4));
        raw.saturating_add(self.preview_rgb8.len())
    }
}

/// Bounded LRU shot store with deterministic eviction.
///
/// # Oversized-shot policy (documented & tested)
/// When a single shot's [`StoredShot::byte_len`] exceeds `max_bytes`, the store evicts every older
/// entry and **keeps that one latest shot** rather than dropping it or looping forever — the store
/// degrades gracefully to holding exactly one oversized entry.
pub struct ShotStore {
    max_bytes: usize,
    map: HashMap<String, StoredShot>,
    /// Oldest-first ordering of ids (back == most recently touched/inserted).
    order: VecDeque<String>,
}

impl ShotStore {
    /// New store with the given byte budget.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Default-budget store (256 MiB).
    pub fn default_sized() -> Self {
        Self::new(DEFAULT_SHOT_STORE_BYTES)
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Sum of [`StoredShot::byte_len`] across all entries (saturating).
    pub fn used_bytes(&self) -> usize {
        self.map
            .values()
            .map(StoredShot::byte_len)
            .fold(0usize, |acc, n| acc.saturating_add(n))
    }

    /// Insert (or replace) a shot: fills an empty `sha256` from `preview_rgb8`, moves the id to the
    /// most-recent slot, then evicts oldest entries until `used_bytes() <= max_bytes` — never
    /// evicting the most recently inserted shot (oversized-shot policy above).
    pub fn insert(&mut self, mut shot: StoredShot) -> Option<&StoredShot> {
        if shot.sha256.is_empty() {
            shot.sha256 = sha256_hex(&shot.preview_rgb8);
        }
        let id = shot.id.clone();
        // Replace-in-place accounting: drop any previous entry for this id first.
        if self.map.remove(&id).is_some()
            && let Some(pos) = self.order.iter().position(|o| o == &id)
        {
            self.order.remove(pos);
        }
        self.order.push_back(id.clone());
        self.map.insert(id.clone(), shot);
        while self.used_bytes() > self.max_bytes && self.order.len() > 1 {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            }
        }
        // The eviction loop stops while `order.len() == 1`, and our freshly pushed id sits at the
        // back — so it can never be evicted; `get` is total here, but stays fallible to keep the
        // zero-`expect` invariant in `src/`.
        self.map.get(&id)
    }

    /// Lookup with LRU touch (moves the id to the most-recent slot).
    pub fn get(&mut self, id: &str) -> Option<&StoredShot> {
        if !self.map.contains_key(id) {
            return None;
        }
        if let Some(pos) = self.order.iter().position(|o| o == id) {
            self.order.remove(pos);
            self.order.push_back(id.to_string());
        }
        self.map.get(id)
    }

    /// Remove an entry by id.
    pub fn remove(&mut self, id: &str) -> Option<StoredShot> {
        if let Some(pos) = self.order.iter().position(|o| o == id) {
            self.order.remove(pos);
        }
        self.map.remove(id)
    }

    /// Ids in LRU order (oldest first).
    pub fn ids_lru_order(&self) -> Vec<String> {
        self.order.iter().cloned().collect()
    }
}

/// Hex SHA-256 of arbitrary bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

// ---- Pure-Rust image codecs (image crate: png / zune-jpeg / image-webp — zero C deps) ----

fn rgb8_buffer(
    buf: &[u8],
    width: u32,
    height: u32,
) -> Result<ImageBuffer<image::Rgb<u8>, Vec<u8>>, ShotError> {
    let expected = validate_rgb_dims(width, height)?;
    if buf.len() != expected {
        return Err(ShotError::BufferSizeMismatch);
    }
    ImageBuffer::from_raw(width, height, buf.to_vec())
        .ok_or_else(|| ShotError::DecodeFailed("rgb8 buffer shape mismatch".to_string()))
}

fn encode_with_format(
    buf: &[u8],
    width: u32,
    height: u32,
    format: ImageFormat,
) -> Result<Vec<u8>, ShotError> {
    let img = rgb8_buffer(buf, width, height)?;
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), format)
        .map_err(|e| ShotError::EncodeFailed(e.to_string()))?;
    Ok(out)
}

/// Encode interleaved sRGB u8 pixels as PNG.
pub fn encode_png_rgb8(buf: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ShotError> {
    encode_with_format(buf, width, height, ImageFormat::Png)
}

/// Encode interleaved sRGB u8 pixels as JPEG at the given quality (clamped to 1..=100).
pub fn encode_jpeg_rgb8(
    buf: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, ShotError> {
    let img = rgb8_buffer(buf, width, height)?;
    let mut out = Vec::new();
    let encoder =
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100));
    image::ImageEncoder::write_image(
        encoder,
        img.as_raw(),
        width,
        height,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| ShotError::EncodeFailed(e.to_string()))?;
    Ok(out)
}

/// Encode interleaved sRGB u8 pixels as JPEG at the given quality via the named HQ-quality entry
/// point used by the Wave FD-S1 `Jpg100` maximum-quality export path.
pub fn encode_jpeg_rgb8_quality(
    buf: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<Vec<u8>, ShotError> {
    encode_jpeg_rgb8(buf, width, height, quality)
}

/// Encode interleaved sRGB u8 pixels as WebP (lossless VP8L — exact roundtrip; the `image` crate
/// ships only the lossless encoder, so no libwebp C dependency is pulled in).
pub fn encode_webp_rgb8(buf: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ShotError> {
    encode_with_format(buf, width, height, ImageFormat::WebP)
}

/// Decode any supported image to interleaved sRGB u8 pixels + dimensions.
pub fn decode_image_rgb8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ShotError> {
    let img = image::load_from_memory(bytes).map_err(|e| ShotError::DecodeFailed(e.to_string()))?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((w, h, rgb.into_raw()))
}

/// Decode any supported image to a single-channel L8 luma buffer + dimensions (E1-v2c masks).
/// Strictly rejects zero dimensions so callers never plan an empty ROI against a blank mask.
pub fn decode_image_luma8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ShotError> {
    let img = image::load_from_memory(bytes).map_err(|e| ShotError::DecodeFailed(e.to_string()))?;
    let gray = img.to_luma8();
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return Err(ShotError::InvalidDimensions);
    }
    Ok((w, h, gray.into_raw()))
}

/// PNG-encode then base64-encode (standard alphabet) — convenient for JSON/IPC payloads.
pub fn encode_png_b64(buf: &[u8], width: u32, height: u32) -> Result<String, ShotError> {
    let png = encode_png_rgb8(buf, width, height)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(png))
}

// ---- sRGB <-> linear helpers (strict length validation via validate_rgb_dims) ----

/// Clamp NaN to 0.0 and saturate to `[0.0, 1.0]`.
fn clamp01(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// sRGB (normalized [0,1]) -> linear light. NaN-safe, clamped.
pub fn srgb_to_linear_f32(srgb: f32) -> f32 {
    let s = clamp01(srgb);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear light -> sRGB u8 (0..=255). NaN -> 0, Inf -> 255, -Inf -> 0 (clamped).
pub fn linear_to_srgb_u8(linear: f32) -> u8 {
    let l = clamp01(linear);
    let s = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Linear f32 RGB (len == w*h*3) -> sRGB u8 RGB (len == w*h*3).
pub fn f32_linear_to_srgb_rgb8(
    linear: &[f32],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, ShotError> {
    let expected = validate_rgb_dims(width, height)?;
    if linear.len() != expected {
        return Err(ShotError::BufferSizeMismatch);
    }
    Ok(linear.iter().copied().map(linear_to_srgb_u8).collect())
}

/// sRGB u8 RGB (len == w*h*3) -> linear f32 RGB (len == w*h*3).
pub fn srgb_rgb8_to_f32_linear(
    rgb8: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<f32>, ShotError> {
    let expected = validate_rgb_dims(width, height)?;
    if rgb8.len() != expected {
        return Err(ShotError::BufferSizeMismatch);
    }
    Ok(rgb8
        .iter()
        .map(|&v| srgb_to_linear_f32(v as f32 / 255.0))
        .collect())
}
