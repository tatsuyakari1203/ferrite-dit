//! Wave 2C-1 acceptance tests: `cuda_rt` + `shot_store` foundational modules.

use std::sync::Arc;

use ferrite_studio_core::cuda_rt::{CudaRtError, DeviceBuf, global_cuda_runtime};
use ferrite_studio_core::recipe::FerriteRecipe;
use ferrite_studio_core::shot_store::{
    DEFAULT_SHOT_STORE_BYTES, ShotError, ShotStore, StoredShot, decode_image_rgb8,
    encode_jpeg_rgb8, encode_png_b64, encode_png_rgb8, encode_webp_rgb8, f32_linear_to_srgb_rgb8,
    linear_to_srgb_u8, sha256_hex, srgb_rgb8_to_f32_linear, srgb_to_linear_f32, validate_rgb_dims,
};

fn sample_shot(id: &str, byte_payload: usize) -> StoredShot {
    // preview_rgb8 of `byte_payload` bytes (raw f32 omitted -> byte_len == payload).
    StoredShot::new(
        id.to_string(),
        1,
        1,
        None,
        vec![7u8; byte_payload],
        FerriteRecipe::default(),
        1_700_000_000_000,
    )
}

// ---- validate_rgb_dims ----

#[test]
fn validate_rgb_dims_rejects_zero_dims() {
    assert!(matches!(
        validate_rgb_dims(0, 5),
        Err(ShotError::InvalidDimensions)
    ));
    assert!(matches!(
        validate_rgb_dims(7, 0),
        Err(ShotError::InvalidDimensions)
    ));
    assert!(matches!(
        validate_rgb_dims(0, 0),
        Err(ShotError::InvalidDimensions)
    ));
}

#[test]
fn validate_rgb_dims_rejects_overflow() {
    assert!(matches!(
        validate_rgb_dims(u32::MAX, u32::MAX),
        Err(ShotError::InvalidDimensions)
    ));
    assert_eq!(validate_rgb_dims(1, 1).unwrap(), 3);
    assert_eq!(validate_rgb_dims(4, 3).unwrap(), 36);
}

// ---- ShotStore LRU / eviction / SHA-256 ----

#[test]
fn shot_store_evicts_oldest_until_within_budget() {
    let mut store = ShotStore::new(100);
    store.insert(sample_shot("a", 40));
    store.insert(sample_shot("b", 40));
    assert_eq!(store.len(), 2);
    store.insert(sample_shot("c", 40)); // 120 > 100 -> evict "a"
    assert_eq!(store.len(), 2);
    assert!(store.get("a").is_none());
    assert!(store.get("b").is_some());
    assert!(store.get("c").is_some());
    assert!(store.used_bytes() <= 100);
}

#[test]
fn shot_store_touch_on_get_reorders_lru() {
    let mut store = ShotStore::new(100);
    store.insert(sample_shot("a", 40));
    store.insert(sample_shot("b", 40));
    assert!(store.get("a").is_some()); // touch "a" -> now most recent
    store.insert(sample_shot("c", 40)); // evicts "b" (oldest), not "a"
    assert!(store.get("b").is_none());
    assert!(store.get("a").is_some());
    assert!(store.get("c").is_some());
    assert_eq!(
        store.ids_lru_order(),
        vec!["a".to_string(), "c".to_string()]
    );
}

#[test]
fn shot_store_single_oversized_shot_kept_without_looping() {
    let mut store = ShotStore::new(10);
    store.insert(sample_shot("small", 5));
    store.insert(sample_shot("huge", 50)); // larger than max_bytes
    // Deterministic policy: older entries evicted; the single latest oversized shot is kept.
    assert_eq!(store.len(), 1);
    assert!(store.get("huge").is_some());
    assert_eq!(store.used_bytes(), 50);
}

#[test]
fn shot_store_sha256_determinism_and_fill() {
    let mut store = ShotStore::new(DEFAULT_SHOT_STORE_BYTES);
    let s1 = sample_shot("x", 16);
    let s2 = sample_shot("y", 16);
    assert!(s1.sha256.is_empty());
    let sha_x = store.insert(s1).unwrap().sha256.clone();
    let sha_y = store.insert(s2).unwrap().sha256.clone();
    assert!(!sha_x.is_empty());
    assert_eq!(sha_x, sha_y); // same preview bytes -> same digest
    assert_eq!(sha_x, sha256_hex(&[7u8; 16]));
    // Known-answer sanity: SHA-256 of empty input.
    assert_eq!(
        sha256_hex(&[]),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn stored_shot_byte_len_saturates() {
    let mut shot = sample_shot("z", 10);
    shot.raw_linear_rgb_f32 = Some(vec![0.0f32; 3]);
    assert_eq!(shot.byte_len(), 10 + 3 * 4);
}

// ---- Image codecs ----

fn rgb8_fixture() -> (u32, u32, Vec<u8>) {
    let (w, h) = (4u32, 2u32);
    let buf: Vec<u8> = (0..(w * h * 3) as u8).collect();
    (w, h, buf)
}

#[test]
fn png_roundtrip_preserves_dims_and_magic() {
    let (w, h, buf) = rgb8_fixture();
    let png = encode_png_rgb8(&buf, w, h).unwrap();
    assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    let (dw, dh, back) = decode_image_rgb8(&png).unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(back, buf);
}

#[test]
fn jpeg_roundtrip_preserves_dims_and_magic() {
    let (w, h, buf) = rgb8_fixture();
    let jpeg = encode_jpeg_rgb8(&buf, w, h, 90).unwrap();
    assert_eq!(&jpeg[0..3], &[0xFF, 0xD8, 0xFF]);
    let (dw, dh, _) = decode_image_rgb8(&jpeg).unwrap();
    assert_eq!((dw, dh), (w, h));
}

#[test]
fn webp_roundtrip_preserves_dims_and_magic() {
    let (w, h, buf) = rgb8_fixture();
    let webp = encode_webp_rgb8(&buf, w, h).unwrap();
    assert_eq!(&webp[0..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");
    let (dw, dh, back) = decode_image_rgb8(&webp).unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(back, buf); // lossless VP8L roundtrip is exact
}

#[test]
fn codecs_reject_bad_buffer_lengths() {
    let (w, h, _) = rgb8_fixture();
    assert!(matches!(
        encode_png_rgb8(&[0u8; 5], w, h),
        Err(ShotError::BufferSizeMismatch)
    ));
    assert!(matches!(
        encode_jpeg_rgb8(&[0u8; 5], w, h, 80),
        Err(ShotError::BufferSizeMismatch)
    ));
    assert!(matches!(
        encode_webp_rgb8(&[0u8; 5], w, h),
        Err(ShotError::BufferSizeMismatch)
    ));
    assert!(matches!(
        encode_png_rgb8(&[0u8; 24], 0, h),
        Err(ShotError::InvalidDimensions)
    ));
}

#[test]
fn png_b64_matches_png_bytes() {
    use base64::Engine;
    let (w, h, buf) = rgb8_fixture();
    let b64 = encode_png_b64(&buf, w, h).unwrap();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&b64)
        .unwrap();
    assert_eq!(decoded, encode_png_rgb8(&buf, w, h).unwrap());
}

// ---- sRGB <-> linear helpers ----

#[test]
fn srgb_linear_roundtrip_accurate() {
    for v in [0.0f32, 0.1, 0.25, 0.5, 0.75, 1.0] {
        let lin = srgb_to_linear_f32(v);
        assert!(
            lin.is_finite() && (0.0..=1.0).contains(&lin),
            "v={v} lin={lin}"
        );
        let back_u8 = linear_to_srgb_u8(lin);
        let back = back_u8 as f32 / 255.0;
        assert!((back - v).abs() < 0.01, "v={v} back={back}");
    }
    assert_eq!(srgb_to_linear_f32(0.0), 0.0);
    assert_eq!(linear_to_srgb_u8(0.0), 0);
    assert_eq!(linear_to_srgb_u8(1.0), 255);
}

#[test]
fn srgb_linear_clamps_nan_and_inf() {
    assert!(srgb_to_linear_f32(f32::NAN).is_finite());
    assert_eq!(srgb_to_linear_f32(f32::NAN), 0.0);
    assert_eq!(srgb_to_linear_f32(f32::INFINITY), 1.0);
    assert_eq!(srgb_to_linear_f32(f32::NEG_INFINITY), 0.0);
    assert_eq!(linear_to_srgb_u8(f32::NAN), 0);
    assert_eq!(linear_to_srgb_u8(f32::INFINITY), 255);
    assert_eq!(linear_to_srgb_u8(f32::NEG_INFINITY), 0);
}

#[test]
fn linear_rgb8_helpers_validate_lengths() {
    let (w, h, _buf) = rgb8_fixture();
    let lin = vec![0.5f32; (w * h * 3) as usize];
    let rgb8 = f32_linear_to_srgb_rgb8(&lin, w, h).unwrap();
    assert_eq!(rgb8.len(), (w * h * 3) as usize);
    let back = srgb_rgb8_to_f32_linear(&rgb8, w, h).unwrap();
    assert_eq!(back.len(), lin.len());
    assert!(matches!(
        f32_linear_to_srgb_rgb8(&lin, w, h - 1),
        Err(ShotError::BufferSizeMismatch)
    ));
    assert!(matches!(
        srgb_rgb8_to_f32_linear(&rgb8, 0, h),
        Err(ShotError::InvalidDimensions)
    ));
}

// ---- CUDA runtime probe + DeviceBuf ----

#[test]
fn global_cuda_runtime_probe_never_panics() {
    // Cached OnceLock probe: repeated calls must not panic and must stay consistent.
    let rt1 = global_cuda_runtime();
    let rt2 = global_cuda_runtime();
    assert_eq!(rt1.is_some(), rt2.is_some());
    if let Some(rt) = rt1.as_ref() {
        // vram_info must not re-dlopen or panic; Ok or a clean CudaError both acceptable.
        let _ = rt.vram_info();
        let _ = rt.device_synchronize();
    }
}

#[test]
fn device_buf_rejects_zero_size_before_malloc() {
    if let Some(rt) = global_cuda_runtime() {
        assert!(matches!(
            DeviceBuf::alloc(Arc::clone(&rt), 0),
            Err(CudaRtError::ZeroSize)
        ));
    }
}

#[test]
fn device_buf_roundtrip_and_rejections_when_cuda_present() {
    let Some(rt) = global_cuda_runtime() else {
        return; // headless / no GPU: probe-only contract already covered above.
    };
    // No CUDA device present (e.g. headless CI): probe-only contract already covered above.
    let Ok(mut buf) = DeviceBuf::alloc(Arc::clone(&rt), 64) else {
        return;
    };
    assert_eq!(buf.byte_len(), 64);
    buf.zero().unwrap();
    let host_in: Vec<u8> = (0..64u8).collect();
    buf.copy_from_host(&host_in).unwrap();
    let mut host_out = vec![0u8; 64];
    buf.copy_to_host(&mut host_out).unwrap();
    assert_eq!(host_out, host_in);

    // Empty transfers short-circuit.
    buf.copy_from_host(&[]).unwrap();
    buf.copy_to_host(&mut []).unwrap();

    // OOB rejections.
    assert!(matches!(
        buf.copy_from_host(&[0u8; 65]),
        Err(CudaRtError::LengthMismatch { .. })
    ));
    assert!(matches!(
        buf.copy_to_host(&mut [0u8; 65]),
        Err(CudaRtError::LengthMismatch { .. })
    ));

    // Self-overlap D2D rejection + valid D2D copy into a fresh buffer.
    // Build a NON-owning alias over `buf`'s pointer via a raw-pointer round-trip: `ManuallyDrop`
    // suppresses the second `cudaFree`, and `copy_from_device` rejects identical pointers before
    // any device access — no `&mut`/`&` aliasing of the same `DeviceBuf` value ever occurs.
    // SAFETY: `buf.as_mut_ptr()` is a live allocation of 64 bytes owned by `buf` (produced by
    // `DeviceBuf::alloc` on this runtime); wrapping in `ManuallyDrop` keeps ownership with `buf`,
    // so the alias never frees it.
    let alias = std::mem::ManuallyDrop::new(unsafe {
        DeviceBuf::from_raw_parts(Arc::clone(&rt), buf.as_mut_ptr(), 64)
    });
    assert!(matches!(
        buf.copy_from_device(&alias, 16),
        Err(CudaRtError::SelfOverlap)
    ));
    let mut src = DeviceBuf::alloc(Arc::clone(&rt), 32).unwrap();
    src.copy_from_host(&[9u8; 32]).unwrap();
    let mut dst = DeviceBuf::alloc(Arc::clone(&rt), 32).unwrap();
    dst.copy_from_device(&src, 32).unwrap();
    let mut check = vec![0u8; 32];
    dst.copy_to_host(&mut check).unwrap();
    assert_eq!(check, [9u8; 32]);
    // Zero-length D2D short-circuits (distinct pointers).
    dst.copy_from_device(&src, 0).unwrap();
    // Drop frees all three allocations (no VRAM leak).
}

// ---- Source hygiene: zero unwrap/expect in src modules ----

#[test]
fn src_modules_have_no_unwrap_or_expect() {
    for file in ["src/cuda_rt.rs", "src/shot_store.rs"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains(".unwrap()"), "{file} contains .unwrap()");
        assert!(!text.contains(".expect("), "{file} contains .expect(");
        if text.contains("unsafe") {
            assert!(
                text.contains("// SAFETY:"),
                "{file} missing // SAFETY: annotations"
            );
        }
    }
}
