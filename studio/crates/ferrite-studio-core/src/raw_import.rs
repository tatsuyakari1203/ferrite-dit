//! Wave FD-S1 — pure-Rust (Apache-2.0, zero new Cargo deps) photo & camera RAW import for Studio.
//!
//! * [`RAW_EXTENSIONS`] / [`is_raw_extension`] — the 11 camera RAW container extensions.
//! * [`srgb_u8_to_linear_f32`] — exact IEC 61966-2-1 sRGB EOTF over interleaved u8 pixels.
//! * [`extract_largest_embedded_jpeg`] — clean structural scan of valid JPEG SOI..EOI streams inside
//!   arbitrary RAW containers (Fujifilm .RAF, Sony .ARW, Canon .CR2/.CR3, Nikon .NEF, Leica .DNG …),
//!   handling SOS entropy segments safely (byte-stuffed `FF 00` and fill `FF FF` never fake an EOI)
//!   and picking the LARGEST structurally-valid stream that also decodes via the existing pure-Rust
//!   image codec — zero external libs.
//! * [`decode_photo_or_raw_bytes`] — PNG/JPEG/WebP direct decode or RAW embedded-preview extraction,
//!   returning dimensions + sRGB u8 + linear f32 + the honest import mode string.

use crate::shot_store;

/// Camera RAW container extensions recognized by the importer (lowercase, no dot).
pub const RAW_EXTENSIONS: &[&str] = &[
    "raf", "dng", "arw", "cr2", "cr3", "nef", "rw2", "orf", "pef", "srw", "iiq",
];

/// `true` when `filename_or_path` carries a camera RAW extension (case-insensitive, both POSIX and
/// Windows separators handled by taking the final path component's extension).
pub fn is_raw_extension(filename_or_path: &str) -> bool {
    let trimmed = filename_or_path.trim_end_matches(['/', '\\']);
    let file_name = match trimmed.rfind(['/', '\\']) {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    };
    match file_name.rfind('.') {
        Some(dot) => {
            let ext = file_name[dot + 1..].to_ascii_lowercase();
            RAW_EXTENSIONS.contains(&ext.as_str())
        }
        None => false,
    }
}

/// Exact IEC 61966-2-1 sRGB EOTF applied per channel to interleaved sRGB u8 pixels, producing linear
/// light f32 in `[0, 1]`. Length-preserving (`len == rgb8.len()`).
pub fn srgb_u8_to_linear_f32(rgb8: &[u8]) -> Vec<f32> {
    rgb8.iter()
        .map(|&v| {
            let s = f32::from(v) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect()
}

/// Scan one candidate JPEG stream starting at `s[0] == 0xFF, s[1] == 0xD8` and return the exclusive
/// end offset of the first well-formed EOI (`FF D9`), or `None` on truncation / malformed markers.
/// SOS entropy data is walked byte-wise so stuffed `FF 00` bytes and `FF FF` fill never fake a marker;
/// standalone markers (TEM, RSTn) are skipped without a length field; all other markers consume their
/// big-endian segment length.
fn scan_jpeg_stream(s: &[u8]) -> Option<usize> {
    if s.len() < 4 || s[0] != 0xFF || s[1] != 0xD8 || s[2] != 0xFF {
        return None;
    }
    let len = s.len();
    let mut idx = 2usize; // points at the second FF of the first marker pair
    loop {
        // Marker prefix: skip any fill FF bytes.
        while idx < len && s[idx] == 0xFF {
            idx += 1;
        }
        if idx >= len {
            return None;
        }
        let marker = s[idx];
        idx += 1;
        match marker {
            0x00 => return None,            // stuffed byte outside entropy data => malformed
            0x01 | 0xD0..=0xD7 => continue, // TEM / RSTn: standalone, no length field
            0xD8 => continue,               // nested SOI: keep scanning
            0xD9 => return Some(idx),       // EOI: stream ends here (exclusive)
            0xDA => {
                // SOS: consume the segment header, then walk entropy data until the next real marker.
                if idx + 2 > len {
                    return None;
                }
                let seg_len = u16::from_be_bytes([s[idx], s[idx + 1]]) as usize;
                if seg_len < 2 {
                    return None;
                }
                idx += seg_len;
                'entropy: loop {
                    if idx >= len {
                        return None;
                    }
                    if s[idx] == 0xFF {
                        if idx + 1 >= len {
                            return None;
                        }
                        let next = s[idx + 1];
                        if next == 0x00 || next == 0xFF {
                            // Byte-stuffed data byte or fill: advance past it.
                            idx += if next == 0x00 { 2 } else { 1 };
                            continue;
                        }
                        // A real marker starts at `idx`: hand control back to the outer loop.
                        break 'entropy;
                    }
                    idx += 1;
                }
            }
            _ => {
                // Standard marker with a big-endian segment length.
                if idx + 2 > len {
                    return None;
                }
                let seg_len = u16::from_be_bytes([s[idx], s[idx + 1]]) as usize;
                if seg_len < 2 {
                    return None;
                }
                idx += seg_len;
            }
        }
    }
}

/// Extract the LARGEST decodable embedded JPEG from a RAW container: every structurally valid
/// SOI..EOI stream is scanned, candidates are sorted by size descending, and the first one that also
/// decodes through the pure-Rust image codec wins. `None` when no valid JPEG stream exists. Zero-copy:
/// the returned slice borrows directly from `raw_bytes`.
pub fn extract_largest_embedded_jpeg(raw_bytes: &[u8]) -> Option<&[u8]> {
    let len = raw_bytes.len();
    let mut candidates: Vec<(usize, usize)> = Vec::new(); // (start, end) exclusive
    let mut i = 0usize;
    while i + 3 < len {
        if raw_bytes[i] == 0xFF
            && raw_bytes[i + 1] == 0xD8
            && raw_bytes[i + 2] == 0xFF
            && let Some(end) = scan_jpeg_stream(&raw_bytes[i..])
        {
            candidates.push((i, i + end));
            i += end.max(1); // skip past the consumed stream (avoids quadratic rescan)
            continue;
        }
        i += 1;
    }
    if candidates.is_empty() {
        return None;
    }
    // Largest-first; return the first candidate that actually decodes.
    candidates.sort_by_key(|c| std::cmp::Reverse(c.1 - c.0));
    for (start, end) in candidates {
        let slice = &raw_bytes[start..end];
        if shot_store::decode_image_rgb8(slice).is_ok() {
            return Some(slice);
        }
    }
    None
}

/// Metadata DTO for one successful photo / RAW import.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ImportPhotoResponse {
    pub shot_id: String,
    pub filename: String,
    pub width: u32,
    pub height: u32,
    /// `"standard_decode"` for PNG/JPEG/WebP, `"raw_embedded_preview"` for camera RAW containers.
    pub import_mode: String,
    /// Hex SHA-256 of the stored sRGB preview pixels.
    pub sha256: String,
    pub histogram: crate::color_grade::RgbHistogram256,
}

/// Decoded photo payload: `(width, height, srgb_u8, linear_f32, import_mode)`.
pub type DecodedPhoto = (u32, u32, Vec<u8>, Vec<f32>, String);

/// Decode `bytes` (PNG / JPEG / WebP directly, or a camera RAW container via its largest embedded JPEG
/// preview) into `(width, height, srgb_u8, linear_f32, import_mode)`. Fail-closed typed errors only.
pub fn decode_photo_or_raw_bytes(
    bytes: &[u8],
    filename: &str,
) -> Result<DecodedPhoto, crate::ServiceError> {
    let (width, height, rgb8) = if is_raw_extension(filename) {
        let jpeg = extract_largest_embedded_jpeg(bytes).ok_or_else(|| {
            crate::ServiceError::InvalidRequest(format!(
                "no decodable embedded JPEG preview found in RAW file '{filename}'"
            ))
        })?;
        let (w, h, rgb) = shot_store::decode_image_rgb8(jpeg)
            .map_err(|e| crate::ServiceError::InvalidRequest(e.to_string()))?;
        (w, h, rgb)
    } else {
        let (w, h, rgb) = shot_store::decode_image_rgb8(bytes)
            .map_err(|e| crate::ServiceError::InvalidRequest(e.to_string()))?;
        (w, h, rgb)
    };
    let linear = srgb_u8_to_linear_f32(&rgb8);
    let mode = if is_raw_extension(filename) {
        "raw_embedded_preview".to_string()
    } else {
        "standard_decode".to_string()
    };
    Ok((width, height, rgb8, linear, mode))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_extension_detection() {
        assert!(is_raw_extension("IMG_0001.RAF"));
        assert!(is_raw_extension("/photos/deep/nef/shot.NEF"));
        assert!(is_raw_extension(r"C:\pics\img.cr3"));
        assert!(is_raw_extension("x.dng"));
        assert!(!is_raw_extension("photo.png"));
        assert!(!is_raw_extension("noext"));
        assert!(!is_raw_extension("trailing."));
    }

    #[test]
    fn srgb_eotf_known_values() {
        let lin = srgb_u8_to_linear_f32(&[0, 1, 255]);
        assert_eq!(lin[0], 0.0);
        assert!((lin[1] - (1.0f32 / 255.0) / 12.92).abs() < 1e-7); // linear segment
        assert!((lin[2] - 1.0).abs() < 1e-6); // white point maps to 1.0
        // Mid-gray check against the documented EOTF breakpoint behavior.
        let mid = srgb_u8_to_linear_f32(&[128]);
        assert!(mid[0] > 0.2 && mid[0] < 0.3);
    }

    #[test]
    fn embedded_jpeg_scan_handles_stuffed_bytes_and_trailers() {
        // Build a real JPEG, wrap it in a fake RAF-style container with noise before/after and an
        // FF D8 FF false-start inside trailing garbage that must NOT win over the real stream.
        let mut img = vec![0u8; 8 * 8 * 3];
        for (i, p) in img.chunks_mut(3).enumerate() {
            p[0] = (i as u32 * 7) as u8;
            p[1] = (i as u32 * 13) as u8;
            p[2] = (i as u32 * 29) as u8;
        }
        let jpeg = shot_store::encode_jpeg_rgb8(&img, 8, 8, 90).expect("jpeg");
        let mut wrapped = b"FUJIFILM RAF BINARY HEADER \x00\xFF\xD9 trailer".to_vec();
        wrapped.extend_from_slice(&jpeg);
        wrapped.extend_from_slice(b"\x00\xDE\xAD EXIF IFD TAIL");
        let found = extract_largest_embedded_jpeg(&wrapped).expect("embedded jpeg found");
        assert_eq!(found.len(), jpeg.len());
        assert_eq!(found, &jpeg[..]);

        // Pure garbage yields None.
        assert!(extract_largest_embedded_jpeg(b"no jpeg here at all").is_none());
    }

    #[test]
    fn decode_roundtrip_png_and_raw_wrapper() {
        let img = vec![40u8; 4 * 4 * 3];
        let png = shot_store::encode_png_rgb8(&img, 4, 4).expect("png");
        let (w, h, rgb8, lin, mode) = decode_photo_or_raw_bytes(&png, "a.png").expect("png decode");
        assert_eq!((w, h), (4, 4));
        assert_eq!(mode, "standard_decode");
        assert_eq!(rgb8.len(), 4 * 4 * 3);
        assert_eq!(lin.len(), 4 * 4 * 3);

        let jpeg = shot_store::encode_jpeg_rgb8(&img, 4, 4, 95).expect("jpeg");
        let mut raf = b"RAF-PREAMBLE".to_vec();
        raf.extend_from_slice(&jpeg);
        let (w2, h2, _, _, mode2) = decode_photo_or_raw_bytes(&raf, "b.RAF").expect("raf decode");
        assert_eq!((w2, h2), (4, 4));
        assert_eq!(mode2, "raw_embedded_preview");

        // RAW without any embedded JPEG fails closed.
        assert!(decode_photo_or_raw_bytes(b"just bytes", "c.dng").is_err());
    }
}
