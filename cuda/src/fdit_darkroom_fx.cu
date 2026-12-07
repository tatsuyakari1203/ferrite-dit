/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase S1-a: Fused Linear Darkroom Post-FX + Zero-Dep 16-Bit OpenEXR +
 *             Adobe .cube 3D LUT (Tetrahedral) + Spectral Anti-Plastic Rubric.
 */
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
  #define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
  #define NOMINMAX
#endif
#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
  #define _FILE_OFFSET_BITS 64
#endif

#include "fdit_darkroom_fx.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#define FDIT_DEV __device__ __forceinline__

namespace {

static constexpr int32_t kMaxImageDim = 65536;

/* ---- Portable Host Helpers ---- */
static inline float clampf_h(float v, float lo, float hi) {
    if (!std::isfinite(v)) {
        return (lo > 0.0f) ? lo : ((hi < 0.0f) ? hi : 0.0f);
    }
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline bool ptr_ranges_overlap(const void* a, size_t abytes, const void* b, size_t bbytes) {
    if (!a || !b || abytes == 0u || bbytes == 0u) return false;
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bp = reinterpret_cast<uintptr_t>(b);
    const uintptr_t maxp = std::numeric_limits<uintptr_t>::max();
    if (abytes > maxp - ap || bbytes > maxp - bp) return true;
    return (ap < bp + bbytes) && (bp < ap + abytes);
}

static inline bool valid_lut_domain(const float dmin[3], const float dmax[3]) {
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(dmin[c]) || !std::isfinite(dmax[c])) return false;
        const float span = dmax[c] - dmin[c];
        if (!(span > 0.0f) || !std::isfinite(span)) return false;
        const float inv = 1.0f / span;
        if (!std::isfinite(inv)) return false;
    }
    return true;
}

static inline size_t align256(size_t x) {
    return (x + 255u) & ~static_cast<size_t>(255u);
}

static inline FILE* portable_fopen(const char* path, const char* mode) {
    if (!path || !mode) return nullptr;
#if defined(_MSC_VER)
    FILE* f = nullptr;
    if (fopen_s(&f, path, mode) != 0) return nullptr;
    return f;
#else
    return std::fopen(path, mode);
#endif
}

static inline int portable_fseek64(FILE* f, uint64_t offset) {
#if defined(_WIN32)
    if (offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return -1;
    return _fseeki64(f, static_cast<int64_t>(offset), SEEK_SET);
#else
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return -1;
    return fseeko(f, static_cast<off_t>(offset), SEEK_SET);
#endif
}

static inline bool portable_ftell64(FILE* f, uint64_t* out_pos) {
    if (!f || !out_pos) return false;
#if defined(_WIN32)
    int64_t p = _ftelli64(f);
    if (p < 0) return false;
    *out_pos = static_cast<uint64_t>(p);
    return true;
#else
    off_t p = ftello(f);
    if (p < 0) return false;
    *out_pos = static_cast<uint64_t>(p);
    return true;
#endif
}

static inline void put_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static inline void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void put_u64_le(uint8_t* dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

static inline uint16_t get_u16_le(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

static inline uint32_t get_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

static inline uint64_t get_u64_le(const uint8_t* src) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

static inline float srgb_to_linear_h(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c <= 0.04045f) return c / 12.92f;
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static inline float3 rgb_to_oklab_h(float r, float g, float b) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = std::cbrt(l);
    const float m_ = std::cbrt(m);
    const float s_ = std::cbrt(s);
    float3 o;
    o.x = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    o.y = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    o.z = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
    return o;
}

/* ---- Packed half4 in uint2 (8 bytes, zero aliasing UB) ---- */
FDIT_DEV float clamp_f16_safe(float x) {
    /* Guard NaN/Inf explicitly: CUDA fmaxf(NaN, -65000) returns -65000 (black crater!). */
    return isfinite(x) ? fminf(fmaxf(x, -65000.0f), 65000.0f) : 0.0f;
}

FDIT_DEV float sanitize_hdr_chan(float x) {
    if (isfinite(x)) return x;
    return (x > 0.0f) ? 65000.0f : 0.0f; /* +Inf -> bright finite HDR; NaN/-Inf -> 0 */
}

FDIT_DEV uint2 pack_h4(float x, float y, float z, float w) {
    const __half2 h0 = __floats2half2_rn(clamp_f16_safe(x), clamp_f16_safe(y));
    const __half2 h1 = __floats2half2_rn(clamp_f16_safe(z), clamp_f16_safe(w));
    uint2 u;
    memcpy(&u.x, &h0, 4);
    memcpy(&u.y, &h1, 4);
    return u;
}

FDIT_DEV float4 unpack_h4(uint2 u) {
    __half2 h0, h1;
    memcpy(&h0, &u.x, 4);
    memcpy(&h1, &u.y, 4);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

FDIT_DEV float4 sample_bilinear_h4(const uint2* __restrict__ tex, int w, int h, float fx, float fy) {
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(w - 1));
    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(h - 1));
    const int x0 = static_cast<int>(floorf(cx));
    const int y0 = static_cast<int>(floorf(cy));
    const int x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);

    const size_t row0 = static_cast<size_t>(y0) * static_cast<size_t>(w);
    const size_t row1 = static_cast<size_t>(y1) * static_cast<size_t>(w);
    const float4 c00 = unpack_h4(__ldg(&tex[row0 + static_cast<size_t>(x0)]));
    const float4 c10 = unpack_h4(__ldg(&tex[row0 + static_cast<size_t>(x1)]));
    const float4 c01 = unpack_h4(__ldg(&tex[row1 + static_cast<size_t>(x0)]));
    const float4 c11 = unpack_h4(__ldg(&tex[row1 + static_cast<size_t>(x1)]));

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    return make_float4(
        w00 * c00.x + w10 * c10.x + w01 * c01.x + w11 * c11.x,
        w00 * c00.y + w10 * c10.y + w01 * c01.y + w11 * c11.y,
        w00 * c00.z + w10 * c10.z + w01 * c01.z + w11 * c11.z,
        w00 * c00.w + w10 * c10.w + w01 * c01.w + w11 * c11.w);
}

/* ---- Device Color Transfer & Oklab ---- */
FDIT_DEV float srgb_to_linear_d(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    return exp2f(2.4f * log2f((c + 0.055f) * (1.0f / 1.055f)));
}

FDIT_DEV float linear_to_srgb_d(float c) {
    if (c <= 0.0f) return 0.0f;
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * exp2f((1.0f / 2.4f) * log2f(c)) - 0.055f;
}

FDIT_DEV float3 rgb_to_oklab_d(float3 rgb) {
    const float l = 0.4122214708f * rgb.x + 0.5363325363f * rgb.y + 0.0514459929f * rgb.z;
    const float m = 0.2119034982f * rgb.x + 0.6806995451f * rgb.y + 0.1073969566f * rgb.z;
    const float s = 0.0883024619f * rgb.x + 0.2817188376f * rgb.y + 0.6299787005f * rgb.z;
    const float l_ = cbrtf(l);
    const float m_ = cbrtf(m);
    const float s_ = cbrtf(s);
    return make_float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

FDIT_DEV float3 oklab_to_rgb_d(float3 lab) {
    const float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    const float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    const float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    const float l = l_ * l_ * l_;
    const float m = m_ * m_ * m_;
    const float s = s_ * s_ * s_;
    return make_float3(
         4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

/* Soft-knee highlight excess above threshold (linear luminance). */
FDIT_DEV float soft_knee_excess(float lum, float thresh, float knee) {
    const float k = fmaxf(knee, 1e-4f);
    const float x = lum - (thresh - k);
    if (x <= 0.0f) return 0.0f;
    if (x < 2.0f * k) return (x * x) / (4.0f * k);
    return lum - thresh;
}

FDIT_DEV float smoothstep_d(float e0, float e1, float x) {
    const float t = fminf(fmaxf((x - e0) / (e1 - e0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* ---- Deterministic Counter-Based Philox/PCG 2D+Seed Gaussian RNG ---- */
FDIT_DEV uint2 philox_hash2(uint32_t x, uint32_t y, uint32_t seed) {
    uint32_t c0 = x ^ (seed * 0x9E3779B1u);
    uint32_t c1 = y ^ ((seed + 0x85EBCA77u) * 0xC2B2AE3Du);
    uint32_t k0 = seed ^ 0xD2511F53u;
    uint32_t k1 = (seed * 0x165667B1u) ^ 0xCD9E8D57u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t hi = __umulhi(0xD256D193u, c0);
        const uint32_t lo = 0xD256D193u * c0;
        c0 = hi ^ c1 ^ k0;
        c1 = lo ^ k1;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint2(c0, c1);
}

FDIT_DEV float gaussian_sample(int32_t gx, int32_t gy, uint32_t seed) {
    const uint2 h = philox_hash2(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), seed);
    /* Map to (0, 1] avoiding log(0); u2 in (0, 1] keeps 2*pi*u2 in (0, 2*pi]
     * so hardware __cosf / __logf are accurate to ~1e-6 with STACK:0. */
    const float u1 = (static_cast<float>(h.x >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float u2 = (static_cast<float>(h.y >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float mag = sqrtf(fmaxf(-2.0f * __logf(u1), 0.0f));
    const float z = mag * __cosf(6.28318530718f * u2);
    return fminf(fmaxf(z, -4.0f), 4.0f);
}

/* Fitzpatrick I-VI safe Weber-bounded Oklab L-only grain sigma:
 *   sigma(L) = sigma0 * min(max(L, 0), max(1-L, 0))^0.75 * hi_fade(L)
 * smoothly clamped to exact 0.0 above L > 0.88 specular highlights. */
FDIT_DEV float grain_sigma_weber(float L, float sigma0) {
    const float t = fminf(fmaxf(L, 0.0f), fmaxf(1.0f - L, 0.0f));
    if (t <= 0.0f || L >= 0.88f) return 0.0f;
    /* t^0.75 = sqrt(t * sqrt(t)) -> exact, zero powf/stack overhead */
    const float env = sqrtf(t * sqrtf(t));
    const float hi_fade = 1.0f - smoothstep_d(0.78f, 0.88f, L);
    return sigma0 * env * hi_fade;
}

/* ---- Pivoted C1 Filmic Curve (fixes middle gray 0.18 -> low skin delta-E) ---- */
FDIT_DEV float filmic_channel(float x, float toe, float contrast, float shoulder_start) {
    if (!isfinite(x)) return (x > 0.0f) ? 1.0f : 0.0f;
    const float xc = fmaxf(x, 0.0f);
    float m;
    if (contrast == 1.0f) {
        m = xc;
    } else if (xc <= 1e-7f) {
        m = 0.0f;
    } else {
        m = 0.18f * exp2f(contrast * log2f(xc * (1.0f / 0.18f)));
    }
    const float t = (toe > 0.0f) ? (m + toe / (1.0f + 16.0f * m)) : m;
    if (!isfinite(t)) return 1.0f;
    if (t <= shoulder_start) return t;
    const float d = t - shoulder_start;
    const float h = 1.0f - shoulder_start;
    return shoulder_start + h * (d / (d + h));
}

FDIT_DEV float3 mat3_mul(float3 v,
                         float m00, float m01, float m02,
                         float m10, float m11, float m12,
                         float m20, float m21, float m22) {
    return make_float3(
        m00 * v.x + m01 * v.y + m02 * v.z,
        m10 * v.x + m11 * v.y + m12 * v.z,
        m20 * v.x + m21 * v.y + m22 * v.z);
}

/* ---- 6 Spectrally Calibrated Film Stocks (linear light -> linear light) ---- */
FDIT_DEV float3 apply_film_stock(float3 rgb, int32_t stock) {
    const float r = fmaxf(rgb.x, 0.0f);
    const float g = fmaxf(rgb.y, 0.0f);
    const float b = fmaxf(rgb.z, 0.0f);
    float3 c = make_float3(r, g, b);

    if (stock == FDIT_STOCK_AGX_NEUTRAL) {
        /* AgX-inspired inset -> C1 filmic shoulder -> partial outset (smooth white roll-off). */
        float3 ins = mat3_mul(c,
            0.856f, 0.101f, 0.043f,
            0.068f, 0.876f, 0.056f,
            0.036f, 0.094f, 0.870f);
        ins.x = filmic_channel(ins.x, 0.0f, 1.02f, 0.68f);
        ins.y = filmic_channel(ins.y, 0.0f, 1.02f, 0.68f);
        ins.z = filmic_channel(ins.z, 0.0f, 1.02f, 0.68f);
        /* Partial outset preserves midtone chroma while keeping bright highlights gently muted. */
        float3 out = mat3_mul(ins,
             1.148f, -0.111f, -0.037f,
            -0.077f,  1.132f, -0.055f,
            -0.033f, -0.107f,  1.140f);
        return make_float3(fmaxf(out.x, 0.0f), fmaxf(out.y, 0.0f), fmaxf(out.z, 0.0f));
    }
    if (stock == FDIT_STOCK_PORTRA_400) {
        /* Warm luminous portrait negative: refined pastel skin, slightly softened greens, open toe. */
        float3 m = mat3_mul(c,
            0.945f, 0.048f, 0.007f,
            0.022f, 0.948f, 0.030f,
            0.012f, 0.048f, 0.940f);
        m.x = filmic_channel(m.x * 1.018f, 0.0032f, 0.97f, 0.66f);
        m.y = filmic_channel(m.y * 1.003f, 0.0028f, 0.97f, 0.66f);
        m.z = filmic_channel(m.z * 0.974f, 0.0024f, 0.98f, 0.68f);
        return m;
    }
    if (stock == FDIT_STOCK_VISION3_250D) {
        /* Daylight cinema negative: balanced foliage greens, deep clean toe, natural warm highs. */
        float3 m = mat3_mul(c,
            0.972f, 0.034f, -0.006f,
            0.014f, 0.976f,  0.010f,
           -0.008f, 0.032f,  0.976f);
        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float hi = smoothstep_d(0.30f, 0.95f, lum);
        m.x = filmic_channel(m.x * (1.0f + 0.024f * hi), 0.0018f, 1.03f, 0.65f);
        m.y = filmic_channel(m.y * (1.0f + 0.008f * hi), 0.0020f, 1.02f, 0.65f);
        m.z = filmic_channel(m.z * (1.0f - 0.020f * hi), 0.0028f, 1.02f, 0.66f);
        return m;
    }
    if (stock == FDIT_STOCK_VISION3_500T) {
        /* Tungsten cinema negative: cool teal-blue shadows, warm amber-gold highlights. */
        float3 m = mat3_mul(c,
            0.955f, 0.045f,  0.000f,
            0.010f, 0.962f,  0.028f,
           -0.015f, 0.045f,  0.970f);
        const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float sh = 1.0f / (1.0f + 10.0f * lum);
        const float hi = smoothstep_d(0.28f, 0.95f, lum);
        m.x = filmic_channel(fmaxf(m.x * (1.0f + 0.055f * hi) - 0.0020f * sh, 0.0f), 0.0015f, 1.01f, 0.62f);
        m.y = filmic_channel(m.y * (1.0f + 0.015f * hi) + 0.0012f * sh, 0.0024f, 1.01f, 0.63f);
        m.z = filmic_channel(m.z * (1.0f - 0.048f * hi) + 0.0048f * sh, 0.0040f, 1.00f, 0.65f);
        return m;
    }
    if (stock == FDIT_STOCK_PROVIA_100F) {
        /* Daylight slide transparency: crisp S-curve contrast, vivid color separation, clean whites. */
        float3 m = mat3_mul(c,
             1.068f, -0.048f, -0.020f,
            -0.026f,  1.058f, -0.032f,
            -0.018f, -0.042f,  1.060f);
        m.x = filmic_channel(m.x * 0.996f, 0.0f, 1.11f, 0.72f);
        m.y = filmic_channel(m.y * 1.000f, 0.0f, 1.11f, 0.72f);
        m.z = filmic_channel(m.z * 1.012f, 0.0f, 1.10f, 0.72f);
        return m;
    }
    if (stock == FDIT_STOCK_TRIX_400) {
        /* Kodak Tri-X 400 panchromatic B&W with subtle warm silver-gelatin paper base. */
        const float y_raw = 0.33f * r + 0.55f * g + 0.12f * b;
        const float y = filmic_channel(y_raw, 0.0015f, 1.16f, 0.66f);
        return make_float3(y * 1.006f, y * 1.000f, y * 0.986f);
    }
    return c;
}

/* ---- GPU Exact Tetrahedral 3D LUT Interpolation ---- */
FDIT_DEV float3 lut3d_tetrahedral(
    const float4* __restrict__ lut,
    int32_t N,
    float3 dmin,
    float3 inv_span,
    float3 rgb) {
    const float scale = static_cast<float>(N - 1);
    const float nr = (rgb.x - dmin.x) * inv_span.x;
    const float ng = (rgb.y - dmin.y) * inv_span.y;
    const float nb = (rgb.z - dmin.z) * inv_span.z;
    const float xr = (isfinite(nr) ? fminf(fmaxf(nr, 0.0f), 1.0f) : ((nr > 0.0f) ? 1.0f : 0.0f)) * scale;
    const float xg = (isfinite(ng) ? fminf(fmaxf(ng, 0.0f), 1.0f) : ((ng > 0.0f) ? 1.0f : 0.0f)) * scale;
    const float xb = (isfinite(nb) ? fminf(fmaxf(nb, 0.0f), 1.0f) : ((nb > 0.0f) ? 1.0f : 0.0f)) * scale;

    const int32_t r0 = min(static_cast<int32_t>(floorf(xr)), N - 2);
    const int32_t g0 = min(static_cast<int32_t>(floorf(xg)), N - 2);
    const int32_t b0 = min(static_cast<int32_t>(floorf(xb)), N - 2);
    const float fr = xr - static_cast<float>(r0);
    const float fg = xg - static_cast<float>(g0);
    const float fb = xb - static_cast<float>(b0);

    const int32_t stride_g = N;
    const int32_t stride_b = N * N;
    const int32_t base = b0 * stride_b + g0 * stride_g + r0;

    const float4 c000 = __ldg(&lut[base]);
    const float4 c111 = __ldg(&lut[base + stride_b + stride_g + 1]);

    float4 ca, cb;
    float w0, wa, wb, w1;
    if (fr >= fg) {
        if (fg >= fb) {
            /* fr >= fg >= fb */
            ca = __ldg(&lut[base + 1]);
            cb = __ldg(&lut[base + stride_g + 1]);
            w0 = 1.0f - fr; wa = fr - fg; wb = fg - fb; w1 = fb;
        } else if (fr >= fb) {
            /* fr >= fb > fg */
            ca = __ldg(&lut[base + 1]);
            cb = __ldg(&lut[base + stride_b + 1]);
            w0 = 1.0f - fr; wa = fr - fb; wb = fb - fg; w1 = fg;
        } else {
            /* fb > fr >= fg */
            ca = __ldg(&lut[base + stride_b]);
            cb = __ldg(&lut[base + stride_b + 1]);
            w0 = 1.0f - fb; wa = fb - fr; wb = fr - fg; w1 = fg;
        }
    } else {
        if (fb >= fg) {
            /* fb >= fg > fr */
            ca = __ldg(&lut[base + stride_b]);
            cb = __ldg(&lut[base + stride_b + stride_g]);
            w0 = 1.0f - fb; wa = fb - fg; wb = fg - fr; w1 = fr;
        } else if (fb >= fr) {
            /* fg > fb >= fr */
            ca = __ldg(&lut[base + stride_g]);
            cb = __ldg(&lut[base + stride_b + stride_g]);
            w0 = 1.0f - fg; wa = fg - fb; wb = fb - fr; w1 = fr;
        } else {
            /* fg > fr > fb */
            ca = __ldg(&lut[base + stride_g]);
            cb = __ldg(&lut[base + stride_g + 1]);
            w0 = 1.0f - fg; wa = fg - fr; wb = fr - fb; w1 = fb;
        }
    }
    return make_float3(
        w0 * c000.x + wa * ca.x + wb * cb.x + w1 * c111.x,
        w0 * c000.y + wa * ca.y + wb * cb.y + w1 * c111.y,
        w0 * c000.z + wa * ca.z + wb * cb.z + w1 * c111.z);
}

/* ---- Templated Pixel Load/Store Traits (FP32 / FP16) ---- */
template <typename PixT>
FDIT_DEV float3 load_rgb(const PixT* __restrict__ p, size_t idx3);

template <>
FDIT_DEV float3 load_rgb<float>(const float* __restrict__ p, size_t idx3) {
    return make_float3(__ldg(&p[idx3]), __ldg(&p[idx3 + 1u]), __ldg(&p[idx3 + 2u]));
}

template <>
FDIT_DEV float3 load_rgb<uint16_t>(const uint16_t* __restrict__ p, size_t idx3) {
    __half hr, hg, hb;
    const uint16_t ur = __ldg(&p[idx3]);
    const uint16_t ug = __ldg(&p[idx3 + 1u]);
    const uint16_t ub = __ldg(&p[idx3 + 2u]);
    memcpy(&hr, &ur, 2);
    memcpy(&hg, &ug, 2);
    memcpy(&hb, &ub, 2);
    return make_float3(__half2float(hr), __half2float(hg), __half2float(hb));
}

template <typename PixT>
FDIT_DEV void store_rgb(PixT* __restrict__ p, size_t idx3, float3 v);

template <>
FDIT_DEV void store_rgb<float>(float* __restrict__ p, size_t idx3, float3 v) {
    p[idx3]      = v.x;
    p[idx3 + 1u] = v.y;
    p[idx3 + 2u] = v.z;
}

template <>
FDIT_DEV void store_rgb<uint16_t>(uint16_t* __restrict__ p, size_t idx3, float3 v) {
    const __half hr = __float2half_rn(v.x);
    const __half hg = __float2half_rn(v.y);
    const __half hb = __float2half_rn(v.z);
    uint16_t ur, ug, ub;
    memcpy(&ur, &hr, 2);
    memcpy(&ug, &hg, 2);
    memcpy(&ub, &hb, 2);
    p[idx3]      = ur;
    p[idx3 + 1u] = ug;
    p[idx3 + 2u] = ub;
}

/* ---- Compile-Time Normalized Gaussian Weights (zero dynamic indexing -> LOCAL:0) ---- */
template <int R>
FDIT_DEV float gauss_w(int k);

template <>
FDIT_DEV float gauss_w<2>(int k) {
    /* sigma = 1.0, sum = 1.000000 */
    return (k == 0) ? 0.387740f : ((k == 1) ? 0.244770f : 0.061360f);
}

template <>
FDIT_DEV float gauss_w<4>(int k) {
    /* sigma = 2.0, sum = 1.000000 */
    switch (k) {
        case 0: return 0.202362f;
        case 1: return 0.179044f;
        case 2: return 0.124009f;
        case 3: return 0.067234f;
        default: return 0.028532f;
    }
}

template <>
FDIT_DEV float gauss_w<6>(int k) {
    /* sigma = 2.5, sum = 1.000000 */
    switch (k) {
        case 0: return 0.161004f;
        case 1: return 0.148625f;
        case 2: return 0.116912f;
        case 3: return 0.078369f;
        case 4: return 0.044765f;
        case 5: return 0.021789f;
        default: return 0.009038f;
    }
}

/* ---- Kernel 1: Fused 2x2 Downsample -> Oklab half4 + Thresholded Highlight half4 ---- */
template <typename PixT>
__global__ static __launch_bounds__(256) void k_prep_ds2(
    const PixT* __restrict__ in_rgb,
    uint2* __restrict__ ok_ds2,
    uint2* __restrict__ hl_ds2,
    int32_t W, int32_t H,
    int32_t w2, int32_t h2,
    int32_t input_is_srgb,
    int32_t need_ok,
    int32_t need_hl,
    float bloom_thresh,
    float bloom_knee,
    float hal_thresh) {
    const int32_t dx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= w2 || dy >= h2) return;

    const int32_t x0 = dx * 2;
    const int32_t y0 = dy * 2;
    const int32_t x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    const int32_t y1 = (y0 + 1 < H) ? (y0 + 1) : y0;

    float3 ok_sum = make_float3(0.0f, 0.0f, 0.0f);
    float4 hl_sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int32_t xs[2] = {x0, x1};
    const int32_t ys[2] = {y0, y1};
    #pragma unroll
    for (int iy = 0; iy < 2; ++iy) {
        const size_t row = static_cast<size_t>(ys[iy]) * static_cast<size_t>(W);
        #pragma unroll
        for (int ix = 0; ix < 2; ++ix) {
            float3 c = load_rgb(in_rgb, (row + static_cast<size_t>(xs[ix])) * 3u);
            c.x = sanitize_hdr_chan(c.x);
            c.y = sanitize_hdr_chan(c.y);
            c.z = sanitize_hdr_chan(c.z);
            if (input_is_srgb) {
                c.x = srgb_to_linear_d(c.x);
                c.y = srgb_to_linear_d(c.y);
                c.z = srgb_to_linear_d(c.z);
            }
            if (need_ok) {
                const float3 lab = rgb_to_oklab_d(c);
                ok_sum.x += lab.x;
                ok_sum.y += lab.y;
                ok_sum.z += lab.z;
            }
            if (need_hl) {
                const float r = fmaxf(c.x, 0.0f);
                const float g = fmaxf(c.y, 0.0f);
                const float b = fmaxf(c.z, 0.0f);
                const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                const float ex_b = soft_knee_excess(lum, bloom_thresh, bloom_knee);
                const float sc_b = !isfinite(lum) ? 1.0f : ((lum > 1e-6f) ? (ex_b / lum) : 0.0f);
                const float ex_h = soft_knee_excess(lum, hal_thresh, bloom_knee * 0.6f);
                hl_sum.x += r * sc_b;
                hl_sum.y += g * sc_b;
                hl_sum.z += b * sc_b;
                hl_sum.w += ex_h; /* scalar halation highlight energy in .w */
            }
        }
    }

    const size_t oidx = static_cast<size_t>(dy) * static_cast<size_t>(w2) + static_cast<size_t>(dx);
    if (need_ok) {
        ok_ds2[oidx] = pack_h4(ok_sum.x * 0.25f, ok_sum.y * 0.25f, ok_sum.z * 0.25f, 0.0f);
    }
    if (need_hl) {
        hl_ds2[oidx] = pack_h4(hl_sum.x * 0.25f, hl_sum.y * 0.25f, hl_sum.z * 0.25f, hl_sum.w * 0.25f);
    }
}

/* ---- Kernel 2: 2x2 Box Downsample on half4 Pyramid ---- */
__global__ static __launch_bounds__(256) void k_ds2_h4(
    const uint2* __restrict__ src,
    uint2* __restrict__ dst,
    int32_t sw, int32_t sh,
    int32_t dw, int32_t dh) {
    const int32_t dx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t x0 = dx * 2;
    const int32_t y0 = dy * 2;
    const int32_t x1 = (x0 + 1 < sw) ? (x0 + 1) : x0;
    const int32_t y1 = (y0 + 1 < sh) ? (y0 + 1) : y0;
    const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(sw);
    const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(sw);
    const float4 a = unpack_h4(__ldg(&src[r0 + static_cast<size_t>(x0)]));
    const float4 b = unpack_h4(__ldg(&src[r0 + static_cast<size_t>(x1)]));
    const float4 c = unpack_h4(__ldg(&src[r1 + static_cast<size_t>(x0)]));
    const float4 d = unpack_h4(__ldg(&src[r1 + static_cast<size_t>(x1)]));
    dst[static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)] = pack_h4(
        (a.x + b.x + c.x + d.x) * 0.25f,
        (a.y + b.y + c.y + d.y) * 0.25f,
        (a.z + b.z + c.z + d.z) * 0.25f,
        (a.w + b.w + c.w + d.w) * 0.25f);
}

/* ---- Kernel 3: SMEM-Tiled Separable Horizontal Gaussian (half4) ---- */
template <int R>
__global__ static __launch_bounds__(256) void k_blur_h_h4(
    const uint2* __restrict__ src,
    uint2* __restrict__ dst,
    int32_t W, int32_t H) {
    constexpr int TILE_X = 256;
    __shared__ uint2 sm[TILE_X + 2 * R];
    const int32_t y = static_cast<int32_t>(blockIdx.y);
    if (y >= H) return;
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t bx = static_cast<int32_t>(blockIdx.x) * TILE_X;
    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);

    for (int32_t i = tx; i < TILE_X + 2 * R; i += TILE_X) {
        int32_t gx = bx + i - R;
        if (gx < 0) gx = 0;
        if (gx >= W) gx = W - 1;
        sm[i] = __ldg(&src[row + static_cast<size_t>(gx)]);
    }
    __syncthreads();

    const int32_t gx = bx + tx;
    if (gx >= W) return;
    const float w0 = gauss_w<R>(0);
    const float4 c0 = unpack_h4(sm[tx + R]);
    float sx = c0.x * w0, sy = c0.y * w0, sz = c0.z * w0, sw = c0.w * w0;
    #pragma unroll
    for (int k = 1; k <= R; ++k) {
        const float wk = gauss_w<R>(k);
        const float4 cl = unpack_h4(sm[tx + R - k]);
        const float4 cr = unpack_h4(sm[tx + R + k]);
        sx += (cl.x + cr.x) * wk;
        sy += (cl.y + cr.y) * wk;
        sz += (cl.z + cr.z) * wk;
        sw += (cl.w + cr.w) * wk;
    }
    dst[row + static_cast<size_t>(gx)] = pack_h4(sx, sy, sz, sw);
}

/* ---- Kernel 4: SMEM-Tiled Separable Vertical Gaussian (half4, coalesced X) ---- */
template <int R>
__global__ static __launch_bounds__(256) void k_blur_v_h4(
    const uint2* __restrict__ src,
    uint2* __restrict__ dst,
    int32_t W, int32_t H) {
    constexpr int BX = 32;
    constexpr int BY = 8;
    constexpr int TILE_Y = 32; /* 4 output rows per thread */
    __shared__ uint2 sm[TILE_Y + 2 * R][BX];
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t gx = static_cast<int32_t>(blockIdx.x) * BX + tx;
    const int32_t by = static_cast<int32_t>(blockIdx.y) * TILE_Y;
    const int32_t gx_c = (gx < W) ? gx : (W - 1);

    for (int32_t ly = ty; ly < TILE_Y + 2 * R; ly += BY) {
        int32_t gy = by + ly - R;
        if (gy < 0) gy = 0;
        if (gy >= H) gy = H - 1;
        sm[ly][tx] = __ldg(&src[static_cast<size_t>(gy) * static_cast<size_t>(W) +
                                static_cast<size_t>(gx_c)]);
    }
    __syncthreads();

    if (gx >= W) return;
    #pragma unroll
    for (int step = 0; step < TILE_Y / BY; ++step) {
        const int32_t ly = ty + step * BY;
        const int32_t gy = by + ly;
        if (gy >= H) return;
        const float w0 = gauss_w<R>(0);
        const float4 c0 = unpack_h4(sm[ly + R][tx]);
        float sx = c0.x * w0, sy = c0.y * w0, sz = c0.z * w0, sw = c0.w * w0;
        #pragma unroll
        for (int k = 1; k <= R; ++k) {
            const float wk = gauss_w<R>(k);
            const float4 cu = unpack_h4(sm[ly + R - k][tx]);
            const float4 cd = unpack_h4(sm[ly + R + k][tx]);
            sx += (cu.x + cd.x) * wk;
            sy += (cu.y + cd.y) * wk;
            sz += (cu.z + cd.z) * wk;
            sw += (cu.w + cd.w) * wk;
        }
        dst[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)] =
            pack_h4(sx, sy, sz, sw);
    }
}

/* ---- Kernel 5: Combine Multi-Radius Pro-Mist Bloom + Red-Layer Spectral Halation ---- */
__global__ static __launch_bounds__(256) void k_combine_glow_ds2(
    const uint2* __restrict__ hl2,
    const uint2* __restrict__ hl4,
    const uint2* __restrict__ hl8,
    const uint2* __restrict__ hl16,
    uint2* __restrict__ out_glow2,
    int32_t w2, int32_t h2,
    int32_t w4, int32_t h4,
    int32_t w8, int32_t h8,
    int32_t w16, int32_t h16,
    float bloom_strength,
    float halation_strength) {
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w2 || y >= h2) return;

    const float4 g2 = unpack_h4(__ldg(&hl2[static_cast<size_t>(y) * static_cast<size_t>(w2) +
                                           static_cast<size_t>(x)]));
    const float fx = static_cast<float>(x) + 0.5f;
    const float fy = static_cast<float>(y) + 0.5f;
    const float4 g4 = sample_bilinear_h4(hl4, w4, h4, fx * 0.5f - 0.5f, fy * 0.5f - 0.5f);
    const float4 g8 = sample_bilinear_h4(hl8, w8, h8, fx * 0.25f - 0.5f, fy * 0.25f - 0.5f);
    const float4 g16 = sample_bilinear_h4(hl16, w16, h16, fx * 0.125f - 0.5f, fy * 0.125f - 0.5f);

    /* Black Pro-Mist: layered soft tight + medium + atmospheric wide halo in linear RGB. */
    float gr = bloom_strength * (0.20f * g2.x + 0.30f * g4.x + 0.30f * g8.x + 0.20f * g16.x);
    float gg = bloom_strength * (0.20f * g2.y + 0.30f * g4.y + 0.30f * g8.y + 0.20f * g16.y);
    float gb = bloom_strength * (0.20f * g2.z + 0.30f * g4.z + 0.30f * g8.z + 0.20f * g16.z);

    /* Red-layer spectral halation: tight crisp red fringe + broader warm amber scatter. */
    const float hal_e = halation_strength * (0.50f * g2.w + 0.35f * g4.w + 0.15f * g8.w);
    gr += hal_e * 1.00f;
    gg += hal_e * 0.21f;
    gb += hal_e * 0.03f;

    out_glow2[static_cast<size_t>(y) * static_cast<size_t>(w2) + static_cast<size_t>(x)] =
        pack_h4(gr, gg, gb, 0.0f);
}

/* ---- Device Param Bundle (compact, passed by value in cmem[0]) ---- */
struct DarkroomDevCfg {
    float    high_boost;
    float    mid_atten;
    float    mid_chroma_atten;
    float    grain_strength;
    float    grain_softness;
    uint32_t grain_seed;
    int32_t  use_freq_sep;
    int32_t  use_glow;
    int32_t  film_stock;
    float    film_grade;
    int32_t  lut_size;
    float    lut_strength;
    float3   lut_dmin;
    float3   lut_inv_span;
    int32_t  input_is_srgb;
    int32_t  output_is_srgb;
    int32_t  clamp_output;
};

/* ---- Kernel 6: Single-Pass Massively Fused Final Composite ---- */
template <typename PixT>
__global__ static __launch_bounds__(256) void k_final_composite(
    const PixT* __restrict__ in_rgb,
    PixT* __restrict__ out_rgb,
    const float* __restrict__ mask_f32,
    const uint2* __restrict__ ok_fine2,
    const uint2* __restrict__ ok_coarse8,
    const uint2* __restrict__ glow2,
    const float4* __restrict__ lut_rgba,
    int32_t W,
    int32_t w2, int32_t h2,
    int32_t w8, int32_t h8,
    int32_t y_global_offset,
    int32_t out_y_start,
    int32_t out_y_count,
    DarkroomDevCfg cfg) {
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t oy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= W || oy >= out_y_count) return;

    const int32_t iy = out_y_start + oy;
    const size_t in_pidx = static_cast<size_t>(iy) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const size_t out_pidx = static_cast<size_t>(oy) * static_cast<size_t>(W) + static_cast<size_t>(x);

    float3 rgb = load_rgb(in_rgb, in_pidx * 3u);
    rgb.x = sanitize_hdr_chan(rgb.x);
    rgb.y = sanitize_hdr_chan(rgb.y);
    rgb.z = sanitize_hdr_chan(rgb.z);
    if (cfg.input_is_srgb) {
        rgb.x = srgb_to_linear_d(rgb.x);
        rgb.y = srgb_to_linear_d(rgb.y);
        rgb.z = srgb_to_linear_d(rgb.z);
    }

    float w_mask = 1.0f;
    if (mask_f32) {
        const float rm = __ldg(&mask_f32[in_pidx]);
        w_mask = isfinite(rm) ? fminf(fmaxf(rm, 0.0f), 1.0f) : 0.0f;
    }

    /* 1. Oklab 3-band linear frequency separation + Fitzpatrick I-VI safe L-only grain. */
    if ((cfg.use_freq_sep || cfg.grain_strength > 0.0f) && w_mask > 0.0f) {
        float3 lab = rgb_to_oklab_d(rgb);

        if (cfg.use_freq_sep) {
            const float fx = static_cast<float>(x) + 0.5f;
            const float fy = static_cast<float>(iy) + 0.5f;
            const float4 fine = sample_bilinear_h4(ok_fine2, w2, h2, fx * 0.5f - 0.5f, fy * 0.5f - 0.5f);
            const float4 coarse = sample_bilinear_h4(ok_coarse8, w8, h8, fx * 0.125f - 0.5f, fy * 0.125f - 0.5f);

            const float mid_L = fine.x - coarse.x;
            const float hi_L  = lab.x - fine.x;
            const float dL = w_mask * (cfg.high_boost * hi_L - cfg.mid_atten * mid_L);
            lab.x = fmaxf(lab.x + dL, 0.0f);

            if (cfg.mid_chroma_atten != 0.0f) {
                const float mid_a = fine.y - coarse.y;
                const float mid_b = fine.z - coarse.z;
                const float mc = w_mask * cfg.mid_chroma_atten;
                lab.y -= mc * mid_a;
                lab.z -= mc * mid_b;
            }
        }

        if (cfg.grain_strength > 0.0f) {
            const float sig = grain_sigma_weber(lab.x, cfg.grain_strength);
            if (sig > 0.0f) {
                const int32_t gy = y_global_offset + iy;
                float z = gaussian_sample(x, gy, cfg.grain_seed);
                if (cfg.grain_softness > 0.0f) {
                    const float a = 0.35f * cfg.grain_softness;
                    const float z_nb =
                        gaussian_sample(x - 1, gy, cfg.grain_seed) +
                        gaussian_sample(x + 1, gy, cfg.grain_seed) +
                        gaussian_sample(x, gy - 1, cfg.grain_seed) +
                        gaussian_sample(x, gy + 1, cfg.grain_seed);
                    const float inv_norm = rsqrtf(1.0f + 4.0f * a * a);
                    z = (z + a * z_nb) * inv_norm;
                }
                /* Strictly L-only: ZERO chroma (a, b) noise! */
                lab.x = fmaxf(lab.x + w_mask * sig * z, 0.0f);
            }
        }

        rgb = oklab_to_rgb_d(lab);
    }

    /* 2. Linear-light optical effects (Pro-Mist bloom + red-layer halation) BEFORE tone-map! */
    if (cfg.use_glow) {
        const float fx = static_cast<float>(x) + 0.5f;
        const float fy = static_cast<float>(iy) + 0.5f;
        const float4 gw = sample_bilinear_h4(glow2, w2, h2, fx * 0.5f - 0.5f, fy * 0.5f - 0.5f);
        rgb.x += gw.x;
        rgb.y += gw.y;
        rgb.z += gw.z;
    }

    /* 3. Spectrally calibrated film stock matrix + pivoted filmic curve. */
    if (cfg.film_grade > 0.0f) {
        const float3 graded = apply_film_stock(rgb, cfg.film_stock);
        const float fg = cfg.film_grade;
        if (fg >= 1.0f) {
            rgb = graded;
        } else {
            rgb.x += fg * (graded.x - rgb.x);
            rgb.y += fg * (graded.y - rgb.y);
            rgb.z += fg * (graded.z - rgb.z);
        }
    }

    /* 4. Optional Adobe .cube 3D LUT (exact tetrahedral interpolation). */
    if (lut_rgba && cfg.lut_strength > 0.0f) {
        const float3 lv = lut3d_tetrahedral(lut_rgba, cfg.lut_size, cfg.lut_dmin, cfg.lut_inv_span, rgb);
        const float ls = cfg.lut_strength;
        rgb.x += ls * (lv.x - rgb.x);
        rgb.y += ls * (lv.y - rgb.y);
        rgb.z += ls * (lv.z - rgb.z);
    }

    /* 5. Optional Linear -> sRGB encode & clamp. */
    if (cfg.output_is_srgb) {
        rgb.x = linear_to_srgb_d(rgb.x);
        rgb.y = linear_to_srgb_d(rgb.y);
        rgb.z = linear_to_srgb_d(rgb.z);
    }
    if (cfg.clamp_output) {
        rgb.x = fminf(fmaxf(rgb.x, 0.0f), 1.0f);
        rgb.y = fminf(fmaxf(rgb.y, 0.0f), 1.0f);
        rgb.z = fminf(fmaxf(rgb.z, 0.0f), 1.0f);
    }

    store_rgb(out_rgb, out_pidx * 3u, rgb);
}

/* ---- Standalone Identity / Fast Transfer Kernel ---- */
template <typename PixT>
__global__ static __launch_bounds__(256) void k_passthrough(
    const PixT* __restrict__ in_rgb,
    PixT* __restrict__ out_rgb,
    int32_t W,
    int32_t out_y_start,
    int32_t out_y_count,
    int32_t in_srgb,
    int32_t out_srgb,
    int32_t clamp_out) {
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t oy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= W || oy >= out_y_count) return;
    const size_t i3 = (static_cast<size_t>(out_y_start + oy) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    const size_t o3 = (static_cast<size_t>(oy) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    if (in_srgb == out_srgb && !clamp_out) {
        out_rgb[o3]      = in_rgb[i3];
        out_rgb[o3 + 1u] = in_rgb[i3 + 1u];
        out_rgb[o3 + 2u] = in_rgb[i3 + 2u];
        return;
    }
    float3 c = load_rgb(in_rgb, i3);
    if (in_srgb != out_srgb) {
        if (in_srgb) {
            c.x = srgb_to_linear_d(c.x);
            c.y = srgb_to_linear_d(c.y);
            c.z = srgb_to_linear_d(c.z);
        } else {
            c.x = linear_to_srgb_d(c.x);
            c.y = linear_to_srgb_d(c.y);
            c.z = linear_to_srgb_d(c.z);
        }
    }
    if (clamp_out) {
        c.x = fminf(fmaxf(c.x, 0.0f), 1.0f);
        c.y = fminf(fmaxf(c.y, 0.0f), 1.0f);
        c.z = fminf(fmaxf(c.z, 0.0f), 1.0f);
    }
    store_rgb(out_rgb, o3, c);
}

/* ---- Standalone 3D LUT Kernel ---- */
__global__ static __launch_bounds__(256) void k_lut3d_only_f32(
    const float* __restrict__ in_rgb,
    float* __restrict__ out_rgb,
    size_t npix,
    const float4* __restrict__ lut,
    int32_t N,
    float3 dmin,
    float3 inv_span,
    float strength) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= npix) return;
    const size_t i3 = idx * 3u;
    const float3 rgb = load_rgb(in_rgb, i3);
    const float3 lv = lut3d_tetrahedral(lut, N, dmin, inv_span, rgb);
    store_rgb(out_rgb, i3, make_float3(
        rgb.x + strength * (lv.x - rgb.x),
        rgb.y + strength * (lv.y - rgb.y),
        rgb.z + strength * (lv.z - rgb.z)));
}

/* ---- Workspace Layout Partitioning ---- */
struct WsLayout {
    int32_t w2, h2, w4, h4, w8, h8, w16, h16;
    size_t off_ok2_a, off_ok2_b;
    size_t off_ok4;
    size_t off_ok8_a, off_ok8_b;
    size_t off_hl2_a, off_hl2_b;
    size_t off_hl4_a, off_hl4_b;
    size_t off_hl8_a, off_hl8_b;
    size_t off_hl16_a, off_hl16_b;
    size_t total;
};

static WsLayout compute_ws_layout(int32_t W, int32_t H) {
    WsLayout L{};
    L.w2  = (W + 1) / 2;     L.h2  = (H + 1) / 2;
    L.w4  = (L.w2 + 1) / 2;  L.h4  = (L.h2 + 1) / 2;
    L.w8  = (L.w4 + 1) / 2;  L.h8  = (L.h4 + 1) / 2;
    L.w16 = (L.w8 + 1) / 2;  L.h16 = (L.h8 + 1) / 2;
    const size_t b2  = static_cast<size_t>(L.w2)  * static_cast<size_t>(L.h2)  * sizeof(uint2);
    const size_t b4  = static_cast<size_t>(L.w4)  * static_cast<size_t>(L.h4)  * sizeof(uint2);
    const size_t b8  = static_cast<size_t>(L.w8)  * static_cast<size_t>(L.h8)  * sizeof(uint2);
    const size_t b16 = static_cast<size_t>(L.w16) * static_cast<size_t>(L.h16) * sizeof(uint2);
    size_t cur = 0u;
    auto alloc = [&](size_t sz) -> size_t {
        size_t o = cur;
        cur = align256(cur + sz);
        return o;
    };
    L.off_ok2_a  = alloc(b2);
    L.off_ok2_b  = alloc(b2);
    L.off_ok4    = alloc(b4);
    L.off_ok8_a  = alloc(b8);
    L.off_ok8_b  = alloc(b8);
    L.off_hl2_a  = alloc(b2);
    L.off_hl2_b  = alloc(b2);
    L.off_hl4_a  = alloc(b4);
    L.off_hl4_b  = alloc(b4);
    L.off_hl8_a  = alloc(b8);
    L.off_hl8_b  = alloc(b8);
    L.off_hl16_a = alloc(b16);
    L.off_hl16_b = alloc(b16);
    L.total = cur;
    return L;
}

template <int R>
static inline void run_blur_h4(uint2* src, uint2* tmp, int32_t w, int32_t h, cudaStream_t st) {
    const uint64_t wu = static_cast<uint64_t>(w);
    const uint64_t hu = static_cast<uint64_t>(h);
    dim3 gh(static_cast<unsigned>((wu + 255u) / 256u), static_cast<unsigned>(hu));
    k_blur_h_h4<R><<<gh, 256, 0, st>>>(src, tmp, w, h);
    dim3 gv(static_cast<unsigned>((wu + 31u) / 32u), static_cast<unsigned>((hu + 31u) / 32u));
    k_blur_v_h4<R><<<gv, dim3(32, 8), 0, st>>>(tmp, src, w, h);
}

static inline bool params_all_finite(const fdit_darkroom_params_t* p) {
    return std::isfinite(p->high_boost) &&
           std::isfinite(p->mid_atten) &&
           std::isfinite(p->mid_chroma_atten) &&
           std::isfinite(p->grain_strength) &&
           std::isfinite(p->grain_softness) &&
           std::isfinite(p->bloom_strength) &&
           std::isfinite(p->bloom_threshold) &&
           std::isfinite(p->bloom_knee) &&
           std::isfinite(p->halation_strength) &&
           std::isfinite(p->halation_threshold) &&
           std::isfinite(p->film_grade) &&
           std::isfinite(p->lut_strength);
}

template <typename PixT>
static cudaError_t apply_darkroom_impl(
    const PixT* in_rgb,
    PixT* out_rgb,
    const float* mask_f32,
    int32_t W,
    int32_t H,
    int32_t y_global_offset,
    int32_t out_y_start,
    int32_t out_y_count,
    const fdit_darkroom_params_t* p,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!in_rgb || !out_rgb || !p) return cudaErrorInvalidValue;
    if (W <= 0 || H <= 0 || W > kMaxImageDim || H > kMaxImageDim) return cudaErrorInvalidValue;
    if (out_y_start < 0 || out_y_count <= 0 || out_y_start >= H || out_y_count > H - out_y_start) {
        return cudaErrorInvalidValue;
    }
    if (!params_all_finite(p)) return cudaErrorInvalidValue;
    if (in_rgb == out_rgb && (out_y_start != 0 || out_y_count != H)) {
        return cudaErrorInvalidValue;
    }
    const size_t in_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u * sizeof(PixT);
    const size_t out_bytes = static_cast<size_t>(out_y_count) * static_cast<size_t>(W) * 3u * sizeof(PixT);
    const size_t mask_bytes = mask_f32
        ? (static_cast<size_t>(H) * static_cast<size_t>(W) * sizeof(float))
        : 0u;
    if (in_rgb != out_rgb && ptr_ranges_overlap(in_rgb, in_bytes, out_rgb, out_bytes)) {
        return cudaErrorInvalidValue;
    }
    if (mask_f32 && ptr_ranges_overlap(mask_f32, mask_bytes, out_rgb, out_bytes)) {
        return cudaErrorInvalidValue;
    }
    if (p->film_stock < 0 || p->film_stock >= FDIT_STOCK_COUNT) {
        return cudaErrorInvalidValue;
    }
    const bool use_lut = (p->lut != nullptr && p->lut_strength > 0.0f);
    if (use_lut) {
        if (!p->lut->dev_rgba || p->lut->size < 2 || p->lut->size > 129) {
            return cudaErrorInvalidValue;
        }
        if (!valid_lut_domain(p->lut->domain_min, p->lut->domain_max)) {
            return cudaErrorInvalidValue;
        }
    }

    const float high_boost       = clampf_h(p->high_boost, -0.5f, 1.5f);
    const float mid_atten        = clampf_h(p->mid_atten, -0.5f, 0.8f);
    const float mid_chroma_atten = clampf_h(p->mid_chroma_atten, 0.0f, 0.8f);
    const float grain_strength   = clampf_h(p->grain_strength, 0.0f, 0.25f);
    const float grain_softness   = clampf_h(p->grain_softness, 0.0f, 1.0f);
    const float bloom_strength   = clampf_h(p->bloom_strength, 0.0f, 2.0f);
    const float hal_strength     = clampf_h(p->halation_strength, 0.0f, 2.0f);
    const float film_grade       = clampf_h(p->film_grade, 0.0f, 1.0f);
    const float lut_strength     = use_lut ? clampf_h(p->lut_strength, 0.0f, 1.0f) : 0.0f;

    const bool need_freq = (high_boost != 0.0f) || (mid_atten != 0.0f) || (mid_chroma_atten != 0.0f);
    const bool need_glow = (bloom_strength > 0.0f) || (hal_strength > 0.0f);
    const bool is_identity = !need_freq && !need_glow && grain_strength == 0.0f &&
                             film_grade == 0.0f && lut_strength == 0.0f;

    const dim3 blk(32, 8);
    const dim3 grid_out(static_cast<unsigned>((static_cast<uint64_t>(W) + 31u) / 32u),
                        static_cast<unsigned>((static_cast<uint64_t>(out_y_count) + 7u) / 8u));

    if (is_identity) {
        if (in_rgb == out_rgb && (p->input_is_srgb != 0) == (p->output_is_srgb != 0) && !p->clamp_output) {
            return cudaSuccess;
        }
        k_passthrough<PixT><<<grid_out, blk, 0, stream>>>(
            in_rgb, out_rgb, W, out_y_start, out_y_count,
            p->input_is_srgb ? 1 : 0, p->output_is_srgb ? 1 : 0, p->clamp_output ? 1 : 0);
        return cudaGetLastError();
    }

    const WsLayout L = compute_ws_layout(W, H);
    if (L.h2 > 65535) return cudaErrorInvalidValue;
    uint2* ok2_a = nullptr;
    uint2* ok8_a = nullptr;
    uint2* glow2 = nullptr;

    if (need_freq || need_glow) {
        if (!workspace || workspace_bytes < L.total) return cudaErrorInvalidValue;
        if ((reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u) return cudaErrorInvalidValue;
        if (ptr_ranges_overlap(workspace, L.total, in_rgb, in_bytes) ||
            ptr_ranges_overlap(workspace, L.total, out_rgb, out_bytes) ||
            (mask_f32 && ptr_ranges_overlap(workspace, L.total, mask_f32, mask_bytes))) {
            return cudaErrorInvalidValue;
        }
        uint8_t* ws = static_cast<uint8_t*>(workspace);
        ok2_a          = reinterpret_cast<uint2*>(ws + L.off_ok2_a);
        uint2* ok2_b   = reinterpret_cast<uint2*>(ws + L.off_ok2_b);
        uint2* ok4     = reinterpret_cast<uint2*>(ws + L.off_ok4);
        ok8_a          = reinterpret_cast<uint2*>(ws + L.off_ok8_a);
        uint2* ok8_b   = reinterpret_cast<uint2*>(ws + L.off_ok8_b);
        uint2* hl2_a   = reinterpret_cast<uint2*>(ws + L.off_hl2_a);
        uint2* hl2_b   = reinterpret_cast<uint2*>(ws + L.off_hl2_b);
        uint2* hl4_a   = reinterpret_cast<uint2*>(ws + L.off_hl4_a);
        uint2* hl4_b   = reinterpret_cast<uint2*>(ws + L.off_hl4_b);
        uint2* hl8_a   = reinterpret_cast<uint2*>(ws + L.off_hl8_a);
        uint2* hl8_b   = reinterpret_cast<uint2*>(ws + L.off_hl8_b);
        uint2* hl16_a  = reinterpret_cast<uint2*>(ws + L.off_hl16_a);
        uint2* hl16_b  = reinterpret_cast<uint2*>(ws + L.off_hl16_b);

        const dim3 g2(static_cast<unsigned>((L.w2 + 31) / 32), static_cast<unsigned>((L.h2 + 7) / 8));
        k_prep_ds2<PixT><<<g2, blk, 0, stream>>>(
            in_rgb, ok2_a, hl2_a, W, H, L.w2, L.h2,
            p->input_is_srgb ? 1 : 0, need_freq ? 1 : 0, need_glow ? 1 : 0,
            p->bloom_threshold, p->bloom_knee, p->halation_threshold);

        if (need_freq) {
            /* Fine blur (sigma_eff ~ 2.14 px): separates High (1-3 px) from Mid+Low. */
            run_blur_h4<2>(ok2_a, ok2_b, L.w2, L.h2, stream);
            /* Downsample 1/2 -> 1/4 -> 1/8 and apply 13-tap Gaussian (sigma_eff ~ 20 px) for Low (>24 px). */
            const dim3 g4(static_cast<unsigned>((L.w4 + 31) / 32), static_cast<unsigned>((L.h4 + 7) / 8));
            const dim3 g8(static_cast<unsigned>((L.w8 + 31) / 32), static_cast<unsigned>((L.h8 + 7) / 8));
            k_ds2_h4<<<g4, blk, 0, stream>>>(ok2_a, ok4, L.w2, L.h2, L.w4, L.h4);
            k_ds2_h4<<<g8, blk, 0, stream>>>(ok4, ok8_a, L.w4, L.h4, L.w8, L.h8);
            run_blur_h4<6>(ok8_a, ok8_b, L.w8, L.h8, stream);
        }

        if (need_glow) {
            const dim3 g4(static_cast<unsigned>((L.w4 + 31) / 32), static_cast<unsigned>((L.h4 + 7) / 8));
            const dim3 g8(static_cast<unsigned>((L.w8 + 31) / 32), static_cast<unsigned>((L.h8 + 7) / 8));
            const dim3 g16(static_cast<unsigned>((L.w16 + 31) / 32), static_cast<unsigned>((L.h16 + 7) / 8));
            /* Build clean multi-scale highlight pyramid BEFORE blurring finer levels in place. */
            k_ds2_h4<<<g4, blk, 0, stream>>>(hl2_a, hl4_a, L.w2, L.h2, L.w4, L.h4);
            k_ds2_h4<<<g8, blk, 0, stream>>>(hl4_a, hl8_a, L.w4, L.h4, L.w8, L.h8);
            k_ds2_h4<<<g16, blk, 0, stream>>>(hl8_a, hl16_a, L.w8, L.h8, L.w16, L.h16);

            run_blur_h4<4>(hl2_a, hl2_b, L.w2, L.h2, stream);     /* sigma ~ 4 px (crisp halation fringe) */
            run_blur_h4<4>(hl4_a, hl4_b, L.w4, L.h4, stream);     /* sigma ~ 8 px (tight Pro-Mist + amber) */
            run_blur_h4<6>(hl8_a, hl8_b, L.w8, L.h8, stream);     /* sigma ~ 20 px (wide Pro-Mist) */
            run_blur_h4<4>(hl16_a, hl16_b, L.w16, L.h16, stream); /* sigma ~ 34 px (atmospheric veil) */

            glow2 = hl2_b; /* reuse scratch hl2_b as final combined 1/2-res glow */
            k_combine_glow_ds2<<<g2, blk, 0, stream>>>(
                hl2_a, hl4_a, hl8_a, hl16_a, glow2,
                L.w2, L.h2, L.w4, L.h4, L.w8, L.h8, L.w16, L.h16,
                bloom_strength, hal_strength);
        }
    }

    DarkroomDevCfg cfg{};
    cfg.high_boost       = high_boost;
    cfg.mid_atten        = mid_atten;
    cfg.mid_chroma_atten = mid_chroma_atten;
    cfg.grain_strength   = grain_strength;
    cfg.grain_softness   = grain_softness;
    cfg.grain_seed       = p->grain_seed;
    cfg.use_freq_sep     = need_freq ? 1 : 0;
    cfg.use_glow         = need_glow ? 1 : 0;
    cfg.film_stock       = p->film_stock;
    cfg.film_grade       = film_grade;
    cfg.lut_size         = use_lut ? p->lut->size : 0;
    cfg.lut_strength     = lut_strength;
    if (use_lut) {
        cfg.lut_dmin = make_float3(p->lut->domain_min[0], p->lut->domain_min[1], p->lut->domain_min[2]);
        cfg.lut_inv_span = make_float3(
            1.0f / (p->lut->domain_max[0] - p->lut->domain_min[0]),
            1.0f / (p->lut->domain_max[1] - p->lut->domain_min[1]),
            1.0f / (p->lut->domain_max[2] - p->lut->domain_min[2]));
    }
    cfg.input_is_srgb  = p->input_is_srgb ? 1 : 0;
    cfg.output_is_srgb = p->output_is_srgb ? 1 : 0;
    cfg.clamp_output   = p->clamp_output ? 1 : 0;

    const float4* lut_ptr = use_lut ? reinterpret_cast<const float4*>(p->lut->dev_rgba) : nullptr;
    k_final_composite<PixT><<<grid_out, blk, 0, stream>>>(
        in_rgb, out_rgb, mask_f32, ok2_a, ok8_a, glow2, lut_ptr,
        W, L.w2, L.h2, L.w8, L.h8,
        y_global_offset, out_y_start, out_y_count, cfg);
    return cudaGetLastError();
}

template <typename PixT>
static cudaError_t process_host_striped_impl(
    const PixT* host_in_rgb,
    PixT* host_out_rgb,
    const float* host_mask_f32,
    int32_t W,
    int32_t H,
    int32_t strip_rows,
    const fdit_darkroom_params_t* params,
    size_t* out_peak_vram_bytes,
    cudaStream_t stream) {
    if (!host_in_rgb || !host_out_rgb || !params ||
        W <= 0 || H <= 0 || W > kMaxImageDim || H > kMaxImageDim) {
        return cudaErrorInvalidValue;
    }
    if (!params_all_finite(params)) return cudaErrorInvalidValue;
    const size_t full_rgb_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 3u * sizeof(PixT);
    if (ptr_ranges_overlap(host_in_rgb, full_rgb_bytes, host_out_rgb, full_rgb_bytes)) {
        return cudaErrorInvalidValue; /* overlapped strip writes would corrupt subsequent strip halos */
    }
    int32_t halo = (params->strip_halo_rows > 0) ? params->strip_halo_rows : 64;
    if (halo > H) halo = H;
    const int32_t srows = (strip_rows > 0) ? ((strip_rows < H) ? strip_rows : H) : ((H < 320) ? H : 320);
    /* Align padded start down to a multiple of 16 for full 1/2..1/16 pyramid phase invariance. */
    const int64_t pad64 = static_cast<int64_t>(srows) + 2LL * static_cast<int64_t>(halo) + 16LL;
    const int32_t max_pad_h = (pad64 < static_cast<int64_t>(H)) ? static_cast<int32_t>(pad64) : H;

    const size_t row_rgb_bytes = static_cast<size_t>(W) * 3u * sizeof(PixT);
    const size_t in_bytes   = static_cast<size_t>(max_pad_h) * row_rgb_bytes;
    const size_t out_bytes  = static_cast<size_t>(srows) * row_rgb_bytes;
    const size_t mask_bytes = host_mask_f32
        ? (static_cast<size_t>(max_pad_h) * static_cast<size_t>(W) * sizeof(float))
        : 0u;
    const size_t ws_bytes   = fdit_darkroom_ws_bytes(W, max_pad_h);

    PixT* d_in = nullptr;
    PixT* d_out = nullptr;
    float* d_mask = nullptr;
    void* d_ws = nullptr;

    cudaError_t err = cudaMalloc(&d_in, in_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_out, out_bytes);
    if (err == cudaSuccess && mask_bytes > 0u) err = cudaMalloc(&d_mask, mask_bytes);
    if (err == cudaSuccess && ws_bytes > 0u) err = cudaMalloc(&d_ws, ws_bytes);

    if (out_peak_vram_bytes) {
        *out_peak_vram_bytes = (err == cudaSuccess) ? (in_bytes + out_bytes + mask_bytes + ws_bytes) : 0u;
    }

    for (int32_t y0 = 0; err == cudaSuccess && y0 < H; ) {
        const int32_t out_cnt = (srows <= H - y0) ? srows : (H - y0);
        int32_t in_y0 = (y0 > halo) ? (y0 - halo) : 0;
        in_y0 &= ~15; /* keep mod-16 (1/2..1/16) downsample grid identical to full-frame */
        const int64_t y1_64 = static_cast<int64_t>(y0) + static_cast<int64_t>(out_cnt) + static_cast<int64_t>(halo);
        const int32_t in_y1 = (y1_64 < static_cast<int64_t>(H)) ? static_cast<int32_t>(y1_64) : H;
        const int32_t in_h = in_y1 - in_y0;
        const int32_t rel_start = y0 - in_y0;

        const size_t copy_in_bytes = static_cast<size_t>(in_h) * row_rgb_bytes;
        err = cudaMemcpyAsync(d_in,
                              host_in_rgb + static_cast<size_t>(in_y0) * static_cast<size_t>(W) * 3u,
                              copy_in_bytes, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess && d_mask) {
            err = cudaMemcpyAsync(d_mask,
                                  host_mask_f32 + static_cast<size_t>(in_y0) * static_cast<size_t>(W),
                                  static_cast<size_t>(in_h) * static_cast<size_t>(W) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream);
        }
        if (err == cudaSuccess) {
            err = apply_darkroom_impl<PixT>(
                d_in, d_out, d_mask, W, in_h, in_y0, rel_start, out_cnt,
                params, d_ws, ws_bytes, stream);
        }
        if (err == cudaSuccess) {
            err = cudaMemcpyAsync(host_out_rgb + static_cast<size_t>(y0) * static_cast<size_t>(W) * 3u,
                                  d_out, static_cast<size_t>(out_cnt) * row_rgb_bytes,
                                  cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(stream);
        }
        y0 += out_cnt;
    }

    if (d_ws)   cudaFree(d_ws);
    if (d_mask) cudaFree(d_mask);
    if (d_out)  cudaFree(d_out);
    if (d_in)   cudaFree(d_in);
    return err;
}

/* ---- OpenEXR v2 Header Writer / Parser Helpers ---- */
static void exr_append_attr(std::vector<uint8_t>& buf,
                            const char* name,
                            const char* type,
                            const void* data,
                            uint32_t size) {
    const size_t nlen = std::strlen(name) + 1u;
    const size_t tlen = std::strlen(type) + 1u;
    const uint8_t* nb = reinterpret_cast<const uint8_t*>(name);
    const uint8_t* tb = reinterpret_cast<const uint8_t*>(type);
    buf.insert(buf.end(), nb, nb + nlen);
    buf.insert(buf.end(), tb, tb + tlen);
    uint8_t s4[4];
    put_u32_le(s4, size);
    buf.insert(buf.end(), s4, s4 + 4);
    if (size > 0u) {
        const uint8_t* db = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), db, db + size);
    }
}

static void exr_build_header(std::vector<uint8_t>& hdr, int32_t W, int32_t H) {
    hdr.clear();
    hdr.reserve(512);
    /* Magic number: 0x76, 0x2f, 0x31, 0x01 (OpenEXR spec decimal 20000630). */
    const uint8_t magic[4] = {0x76u, 0x2Fu, 0x31u, 0x01u};
    hdr.insert(hdr.end(), magic, magic + 4);
    /* Version = 2, single-part scanline flags = 0. */
    uint8_t ver[4];
    put_u32_le(ver, 2u);
    hdr.insert(hdr.end(), ver, ver + 4);

    /* channels (chlist): MUST be strictly alphabetical: B, G, R! */
    std::vector<uint8_t> chlist;
    const char* ch_names[3] = {"B", "G", "R"};
    for (int i = 0; i < 3; ++i) {
        chlist.push_back(static_cast<uint8_t>(ch_names[i][0]));
        chlist.push_back(0u);
        uint8_t pt[4], xs[4], ys[4];
        put_u32_le(pt, 1u); /* 1 = HALF */
        put_u32_le(xs, 1u);
        put_u32_le(ys, 1u);
        chlist.insert(chlist.end(), pt, pt + 4);
        chlist.push_back(0u); /* pLinear */
        chlist.push_back(0u); chlist.push_back(0u); chlist.push_back(0u); /* reserved */
        chlist.insert(chlist.end(), xs, xs + 4);
        chlist.insert(chlist.end(), ys, ys + 4);
    }
    chlist.push_back(0u); /* end of chlist */
    exr_append_attr(hdr, "channels", "chlist", chlist.data(), static_cast<uint32_t>(chlist.size()));

    const uint8_t comp = 0u; /* NO_COMPRESSION */
    exr_append_attr(hdr, "compression", "compression", &comp, 1u);

    uint8_t box[16];
    put_u32_le(box + 0, 0u);
    put_u32_le(box + 4, 0u);
    put_u32_le(box + 8, static_cast<uint32_t>(W - 1));
    put_u32_le(box + 12, static_cast<uint32_t>(H - 1));
    exr_append_attr(hdr, "dataWindow", "box2i", box, 16u);
    exr_append_attr(hdr, "displayWindow", "box2i", box, 16u);

    const uint8_t line_order = 0u; /* INCREASING_Y */
    exr_append_attr(hdr, "lineOrder", "lineOrder", &line_order, 1u);

    uint32_t f1_bits = 0u, f0_bits = 0u;
    const float f1 = 1.0f, f0 = 0.0f;
    std::memcpy(&f1_bits, &f1, 4);
    std::memcpy(&f0_bits, &f0, 4);
    uint8_t fbuf[4];
    put_u32_le(fbuf, f1_bits);
    exr_append_attr(hdr, "pixelAspectRatio", "float", fbuf, 4u);

    uint8_t v2[8];
    put_u32_le(v2 + 0, f0_bits);
    put_u32_le(v2 + 4, f0_bits);
    exr_append_attr(hdr, "screenWindowCenter", "v2f", v2, 8u);
    exr_append_attr(hdr, "screenWindowWidth", "float", fbuf, 4u);

    const char* sw = "Ferrite-DiT S1-a Darkroom";
    exr_append_attr(hdr, "software", "string", sw, static_cast<uint32_t>(std::strlen(sw)));

    hdr.push_back(0u); /* end of header */
}

static bool exr_read_cstr(FILE* f, std::string& out, size_t max_len) {
    out.clear();
    for (size_t i = 0; i <= max_len; ++i) {
        int ch = std::fgetc(f);
        if (ch == EOF) return false;
        if (ch == 0) return true;
        out.push_back(static_cast<char>(ch));
    }
    return false;
}

struct ExrParsedHeader {
    int32_t width;
    int32_t height;
    int32_t x_min;
    int32_t y_min;
    uint64_t offset_table_pos;
    std::vector<uint64_t> offsets;
};

static int32_t exr_parse_and_validate_header(FILE* f, ExrParsedHeader& out) {
    uint8_t preamble[8];
    if (std::fread(preamble, 1, 8, f) != 8u) return -10;
    if (preamble[0] != 0x76u || preamble[1] != 0x2Fu ||
        preamble[2] != 0x31u || preamble[3] != 0x01u) return -11;
    const uint32_t ver = get_u32_le(preamble + 4);
    if ((ver & 0xFFu) != 2u || (ver >> 8) != 0u) return -12;

    bool got_ch = false, got_comp = false, got_dw = false, got_dispw = false, got_lo = false;
    bool got_hdr_end = false;
    int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
    int32_t dx0 = 0, dy0 = 0, dx1 = -1, dy1 = -1;

    for (int attr_idx = 0; attr_idx < 1024; ++attr_idx) {
        std::string name;
        if (!exr_read_cstr(f, name, 255u)) return -13;
        if (name.empty()) { got_hdr_end = true; break; }
        std::string type;
        if (!exr_read_cstr(f, type, 255u)) return -14;
        uint8_t s4[4];
        if (std::fread(s4, 1, 4, f) != 4u) return -15;
        const uint32_t sz = get_u32_le(s4);
        if (sz > (1u << 24)) return -16;
        std::vector<uint8_t> val(sz);
        if (sz > 0u && std::fread(val.data(), 1, sz, f) != sz) return -17;

        if (name == "channels" && type == "chlist") {
            size_t pos = 0u;
            bool saw_nul = false;
            std::vector<std::string> ch_names;
            while (pos < sz) {
                if (val[pos] == 0u) { saw_nul = true; ++pos; break; }
                std::string cn;
                while (pos < sz && val[pos] != 0u) cn.push_back(static_cast<char>(val[pos++]));
                if (pos >= sz || val[pos] != 0u) return -18;
                ++pos;
                if (pos + 16u > sz) return -19;
                const uint32_t pt = get_u32_le(val.data() + pos);
                const uint32_t xs = get_u32_le(val.data() + pos + 8);
                const uint32_t ys = get_u32_le(val.data() + pos + 12);
                if (pt != 1u || xs != 1u || ys != 1u) return -20; /* HALF, 1x1 sampling */
                ch_names.push_back(cn);
                pos += 16u;
            }
            if (!saw_nul || pos != sz) return -21; /* missing terminator or trailing garbage */
            if (ch_names.size() != 3u || ch_names[0] != "B" || ch_names[1] != "G" || ch_names[2] != "R") {
                return -21; /* must be alphabetical B, G, R */
            }
            got_ch = true;
        } else if (name == "compression" && type == "compression" && sz == 1u) {
            if (val[0] != 0u) return -22; /* NO_COMPRESSION */
            got_comp = true;
        } else if (name == "dataWindow" && type == "box2i" && sz == 16u) {
            x0 = static_cast<int32_t>(get_u32_le(val.data() + 0));
            y0 = static_cast<int32_t>(get_u32_le(val.data() + 4));
            x1 = static_cast<int32_t>(get_u32_le(val.data() + 8));
            y1 = static_cast<int32_t>(get_u32_le(val.data() + 12));
            got_dw = true;
        } else if (name == "displayWindow" && type == "box2i" && sz == 16u) {
            dx0 = static_cast<int32_t>(get_u32_le(val.data() + 0));
            dy0 = static_cast<int32_t>(get_u32_le(val.data() + 4));
            dx1 = static_cast<int32_t>(get_u32_le(val.data() + 8));
            dy1 = static_cast<int32_t>(get_u32_le(val.data() + 12));
            if (dx1 < dx0 || dy1 < dy0) return -25;
            got_dispw = true;
        } else if (name == "lineOrder" && type == "lineOrder" && sz == 1u) {
            if (val[0] != 0u) return -23;
            got_lo = true;
        }
    }
    if (!got_hdr_end) return -32;
    if (!got_ch || !got_comp || !got_dw || !got_dispw || !got_lo) return -24;
    if (x1 < x0 || y1 < y0) return -25;
    const int64_t w64 = static_cast<int64_t>(x1) - static_cast<int64_t>(x0) + 1;
    const int64_t h64 = static_cast<int64_t>(y1) - static_cast<int64_t>(y0) + 1;
    if (w64 <= 0 || h64 <= 0 || w64 > kMaxImageDim || h64 > kMaxImageDim) return -26;

    out.width = static_cast<int32_t>(w64);
    out.height = static_cast<int32_t>(h64);
    out.x_min = x0;
    out.y_min = y0;
    if (!portable_ftell64(f, &out.offset_table_pos)) return -33;

    const size_t h_sz = static_cast<size_t>(out.height);
    std::vector<uint8_t> raw_off(h_sz * 8u);
    if (std::fread(raw_off.data(), 1, raw_off.size(), f) != raw_off.size()) return -27;
    out.offsets.resize(h_sz);
    const uint64_t data_start = out.offset_table_pos + static_cast<uint64_t>(h_sz) * 8u;
    const uint64_t chunk_bytes = 8u + static_cast<uint64_t>(out.width) * 6u;
    for (size_t y = 0; y < h_sz; ++y) {
        const uint64_t off = get_u64_le(raw_off.data() + y * 8u);
        if (off != data_start + static_cast<uint64_t>(y) * chunk_bytes) return -28;
        out.offsets[y] = off;
    }
    return 0;
}

/* ---- Rubric Helpers: Exact Radix-2 2D FFT, Exact CIEDE2000, Box-Iterated Gaussian ---- */
static void fft1d_inplace(std::vector<double>& re, std::vector<double>& im, size_t n) {
    /* Bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * pi / static_cast<double>(len);
        const double wlen_r = std::cos(ang);
        const double wlen_i = std::sin(ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static double compute_radial_psd_beta(const std::vector<float>& lum, int32_t W, int32_t H) {
    const int32_t mdim = (W < H) ? W : H;
    if (mdim < 32) return 0.0;
    size_t N = 32u;
    while ((N << 1) <= static_cast<size_t>(mdim) && (N << 1) <= 512u) N <<= 1;

    /* Collect up to 4 well-spaced tiles (1 if image < 2*N in both dims). */
    std::vector<std::pair<int32_t, int32_t>> origins;
    const int32_t ni = static_cast<int32_t>(N);
    if (W >= ni * 2 && H >= ni * 2) {
        origins.push_back({(W / 4) - (ni / 2), (H / 4) - (ni / 2)});
        origins.push_back({(3 * W / 4) - (ni / 2), (H / 4) - (ni / 2)});
        origins.push_back({(W / 4) - (ni / 2), (3 * H / 4) - (ni / 2)});
        origins.push_back({(3 * W / 4) - (ni / 2), (3 * H / 4) - (ni / 2)});
    } else if (H >= ni * 2) {
        origins.push_back({(W - ni) / 2, (H / 4) - (ni / 2)});
        origins.push_back({(W - ni) / 2, (3 * H / 4) - (ni / 2)});
    } else if (W >= ni * 2) {
        origins.push_back({(W / 4) - (ni / 2), (H - ni) / 2});
        origins.push_back({(3 * W / 4) - (ni / 2), (H - ni) / 2});
    } else {
        origins.push_back({(W - ni) / 2, (H - ni) / 2});
    }

    const double pi = 3.14159265358979323846;
    std::vector<double> hann(N);
    for (size_t i = 0; i < N; ++i) {
        hann[i] = 0.5 * (1.0 - std::cos(2.0 * pi * static_cast<double>(i) / static_cast<double>(N - 1u)));
    }

    const size_t half = N >> 1;
    std::vector<double> psum(half + 1u, 0.0);
    std::vector<size_t> pcnt(half + 1u, 0u);
    std::vector<double> grid_r(N * N), grid_i(N * N);
    std::vector<double> line_r(N), line_i(N);

    for (const auto& org : origins) {
        const int32_t ox = (org.first < 0) ? 0 : ((org.first + ni > W) ? (W - ni) : org.first);
        const int32_t oy = (org.second < 0) ? 0 : ((org.second + ni > H) ? (H - ni) : org.second);
        double mean = 0.0;
        for (size_t y = 0; y < N; ++y) {
            const float* row = &lum[static_cast<size_t>(oy + static_cast<int32_t>(y)) * static_cast<size_t>(W) +
                                    static_cast<size_t>(ox)];
            for (size_t x = 0; x < N; ++x) mean += static_cast<double>(row[x]);
        }
        mean /= static_cast<double>(N * N);

        /* Row FFTs */
        for (size_t y = 0; y < N; ++y) {
            const float* row = &lum[static_cast<size_t>(oy + static_cast<int32_t>(y)) * static_cast<size_t>(W) +
                                    static_cast<size_t>(ox)];
            const double wy = hann[y];
            for (size_t x = 0; x < N; ++x) {
                line_r[x] = (static_cast<double>(row[x]) - mean) * wy * hann[x];
                line_i[x] = 0.0;
            }
            fft1d_inplace(line_r, line_i, N);
            for (size_t x = 0; x < N; ++x) {
                grid_r[y * N + x] = line_r[x];
                grid_i[y * N + x] = line_i[x];
            }
        }
        /* Column FFTs */
        for (size_t x = 0; x < N; ++x) {
            for (size_t y = 0; y < N; ++y) {
                line_r[y] = grid_r[y * N + x];
                line_i[y] = grid_i[y * N + x];
            }
            fft1d_inplace(line_r, line_i, N);
            for (size_t y = 0; y < N; ++y) {
                const int64_t fy = (y <= half) ? static_cast<int64_t>(y) : (static_cast<int64_t>(y) - static_cast<int64_t>(N));
                const int64_t fx = (x <= half) ? static_cast<int64_t>(x) : (static_cast<int64_t>(x) - static_cast<int64_t>(N));
                const double r = std::sqrt(static_cast<double>(fx * fx + fy * fy));
                const size_t rb = static_cast<size_t>(r + 0.5);
                if (rb >= 1u && rb <= half) {
                    psum[rb] += line_r[y] * line_r[y] + line_i[y] * line_i[y];
                    pcnt[rb] += 1u;
                }
            }
        }
    }

    /* Weighted log-log OLS (weight = 1/r for uniform decade representation) over [N/16, 3N/8]. */
    const size_t r_lo = (N / 16u > 4u) ? (N / 16u) : 4u;
    const size_t r_hi = (N * 3u / 8u > r_lo + 4u) ? (N * 3u / 8u) : (half - 1u);
    double sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (size_t r = r_lo; r <= r_hi && r <= half; ++r) {
        if (pcnt[r] == 0u) continue;
        const double p = psum[r] / static_cast<double>(pcnt[r]);
        if (!(p > 0.0)) continue;
        const double w = 1.0 / static_cast<double>(r);
        const double lx = std::log(static_cast<double>(r));
        const double ly = std::log(p);
        sw  += w;
        sx  += w * lx;
        sy  += w * ly;
        sxx += w * lx * lx;
        sxy += w * lx * ly;
    }
    const double denom = sw * sxx - sx * sx;
    if (denom <= 1e-18) return 0.0;
    const double slope = (sw * sxy - sx * sy) / denom;
    return -slope; /* P(f) ~ 1 / f^beta => log P = a - beta * log f */
}

static inline double lab_f_xyz(double t) {
    const double eps = 216.0 / 24389.0;
    const double kap = 24389.0 / 27.0;
    return (t > eps) ? std::cbrt(t) : ((kap * t + 16.0) / 116.0);
}

static inline void linear_rgb_to_cielab(double r, double g, double b,
                                        double& L, double& a, double& bk) {
    /* sRGB D65 -> XYZ (normalized to D65 white Xn=0.95047, Yn=1.0, Zn=1.08883) */
    const double x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const double y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
    const double z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    const double fx = lab_f_xyz(x < 0.0 ? 0.0 : x);
    const double fy = lab_f_xyz(y < 0.0 ? 0.0 : y);
    const double fz = lab_f_xyz(z < 0.0 ? 0.0 : z);
    L  = 116.0 * fy - 16.0;
    a  = 500.0 * (fx - fy);
    bk = 200.0 * (fy - fz);
}

/* Exact CIEDE2000 color difference (Sharma et al. 2005, kL=kC=kH=1). */
static double ciede2000(double L1, double a1, double b1, double L2, double a2, double b2) {
    const double pi = 3.14159265358979323846;
    const double d2r = pi / 180.0;
    const double r2d = 180.0 / pi;

    const double C1 = std::sqrt(a1 * a1 + b1 * b1);
    const double C2 = std::sqrt(a2 * a2 + b2 * b2);
    const double Cbar = 0.5 * (C1 + C2);
    const double Cbar7 = std::pow(Cbar, 7.0);
    const double G = 0.5 * (1.0 - std::sqrt(Cbar7 / (Cbar7 + 6103515625.0))); /* 25^7 */
    const double a1p = (1.0 + G) * a1;
    const double a2p = (1.0 + G) * a2;
    const double C1p = std::sqrt(a1p * a1p + b1 * b1);
    const double C2p = std::sqrt(a2p * a2p + b2 * b2);

    auto hp_fn = [&](double ap, double bp) -> double {
        if (ap == 0.0 && bp == 0.0) return 0.0;
        double h = std::atan2(bp, ap) * r2d;
        return (h < 0.0) ? (h + 360.0) : h;
    };
    const double h1p = hp_fn(a1p, b1);
    const double h2p = hp_fn(a2p, b2);

    const double dLp = L2 - L1;
    const double dCp = C2p - C1p;
    double dhp = 0.0;
    if (C1p * C2p != 0.0) {
        double dh = h2p - h1p;
        if (dh > 180.0) dh -= 360.0;
        else if (dh < -180.0) dh += 360.0;
        dhp = dh;
    }
    const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(0.5 * dhp * d2r);

    const double Lbp = 0.5 * (L1 + L2);
    const double Cbp = 0.5 * (C1p + C2p);
    double hbp = h1p + h2p;
    if (C1p * C2p != 0.0) {
        if (std::fabs(h1p - h2p) <= 180.0) hbp = 0.5 * (h1p + h2p);
        else if (h1p + h2p < 360.0) hbp = 0.5 * (h1p + h2p + 360.0);
        else hbp = 0.5 * (h1p + h2p - 360.0);
    }

    const double T = 1.0
        - 0.17 * std::cos((hbp - 30.0) * d2r)
        + 0.24 * std::cos((2.0 * hbp) * d2r)
        + 0.32 * std::cos((3.0 * hbp + 6.0) * d2r)
        - 0.20 * std::cos((4.0 * hbp - 63.0) * d2r);

    const double dtheta = 30.0 * std::exp(-std::pow((hbp - 275.0) / 25.0, 2.0));
    const double Cbp7 = std::pow(Cbp, 7.0);
    const double RC = 2.0 * std::sqrt(Cbp7 / (Cbp7 + 6103515625.0));
    const double L50 = (Lbp - 50.0) * (Lbp - 50.0);
    const double SL = 1.0 + (0.015 * L50) / std::sqrt(20.0 + L50);
    const double SC = 1.0 + 0.045 * Cbp;
    const double SH = 1.0 + 0.015 * Cbp * T;
    const double RT = -std::sin(2.0 * dtheta * d2r) * RC;

    const double tL = dLp / SL;
    const double tC = dCp / SC;
    const double tH = dHp / SH;
    const double v = tL * tL + tC * tC + tH * tH + RT * tC * tH;
    return (v > 0.0) ? std::sqrt(v) : 0.0;
}

/* Fast O(1)/px 3-pass separable box blur approximating Gaussian on host float plane. */
static void box_blur_plane_3x(const std::vector<float>& src,
                              std::vector<float>& dst,
                              std::vector<float>& tmp,
                              int32_t W, int32_t H, int32_t rad) {
    dst = src;
    tmp.resize(src.size());
    if (rad <= 0 || W <= 1 || H <= 1) return;
    const double inv = 1.0 / static_cast<double>(2 * rad + 1);
    for (int pass = 0; pass < 3; ++pass) {
        /* Horizontal */
        for (int32_t y = 0; y < H; ++y) {
            const float* sr = &dst[static_cast<size_t>(y) * static_cast<size_t>(W)];
            float* dr = &tmp[static_cast<size_t>(y) * static_cast<size_t>(W)];
            double acc = 0.0;
            for (int32_t k = -rad; k <= rad; ++k) {
                const int32_t x = (k < 0) ? 0 : ((k >= W) ? (W - 1) : k);
                acc += static_cast<double>(sr[x]);
            }
            dr[0] = static_cast<float>(acc * inv);
            for (int32_t x = 1; x < W; ++x) {
                const int32_t xo = (x - rad - 1 < 0) ? 0 : (x - rad - 1);
                const int32_t xi = (x + rad >= W) ? (W - 1) : (x + rad);
                acc += static_cast<double>(sr[xi]) - static_cast<double>(sr[xo]);
                dr[x] = static_cast<float>(acc * inv);
            }
        }
        /* Vertical */
        for (int32_t x = 0; x < W; ++x) {
            double acc = 0.0;
            for (int32_t k = -rad; k <= rad; ++k) {
                const int32_t y = (k < 0) ? 0 : ((k >= H) ? (H - 1) : k);
                acc += static_cast<double>(tmp[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
            }
            dst[static_cast<size_t>(x)] = static_cast<float>(acc * inv);
            for (int32_t y = 1; y < H; ++y) {
                const int32_t yo = (y - rad - 1 < 0) ? 0 : (y - rad - 1);
                const int32_t yi = (y + rad >= H) ? (H - 1) : (y + rad);
                acc += static_cast<double>(tmp[static_cast<size_t>(yi) * static_cast<size_t>(W) + static_cast<size_t>(x)])
                     - static_cast<double>(tmp[static_cast<size_t>(yo) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
                dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
                    static_cast<float>(acc * inv);
            }
        }
    }
}

} // namespace

/* ---- Streaming OpenEXR Definition ---- */
struct fdit_exr_stream {
    FILE*                fp;
    int32_t              width;
    int32_t              height;
    int32_t              written_rows;
    std::vector<uint8_t> row_buf; /* 8 B chunk header + 6*W B planar B, G, R */
};

/* ============================================================================
 * Public C ABI Implementation
 * ============================================================================ */

extern "C" {

FDIT_API fdit_darkroom_params_t fdit_darkroom_identity_params(void) {
    fdit_darkroom_params_t p;
    std::memset(&p, 0, sizeof(p));
    p.bloom_threshold    = 0.72f;
    p.bloom_knee         = 0.25f;
    p.halation_threshold = 0.80f;
    p.film_stock         = FDIT_STOCK_AGX_NEUTRAL;
    p.grain_seed         = 1337u;
    p.strip_halo_rows    = 64;
    return p;
}

FDIT_API fdit_darkroom_params_t fdit_darkroom_params_from_studio(
    float texture,
    float atmosphere,
    float film_grade,
    fdit_film_stock_t stock) {
    fdit_darkroom_params_t p = fdit_darkroom_identity_params();
    const float t = clampf_h(texture, 0.0f, 1.0f);
    const float a = clampf_h(atmosphere, 0.0f, 1.0f);
    const float g = clampf_h(film_grade, 0.0f, 1.0f);

    p.texture    = t;
    p.atmosphere = a;
    p.film_grade = g;
    p.film_stock = (stock >= 0 && stock < FDIT_STOCK_COUNT)
        ? static_cast<int32_t>(stock)
        : static_cast<int32_t>(FDIT_STOCK_AGX_NEUTRAL);

    /* Subtle editorial calibration: micro-detail boost, mid-band blotch calming, low delta-E grain. */
    p.high_boost       = 0.24f * t;
    p.mid_atten        = 0.14f * t;
    p.mid_chroma_atten = 0.12f * t;
    p.grain_strength   = 0.014f * t;
    p.grain_softness   = (t > 0.0f) ? 0.25f : 0.0f;

    /* Linear-light Pro-Mist + emulsion halation (extra warm halation for Vision3 500T). */
    const float hal_mult = (p.film_stock == FDIT_STOCK_VISION3_500T) ? 1.35f : 1.0f;
    p.bloom_strength     = 0.16f * a;
    p.bloom_threshold    = 0.72f;
    p.bloom_knee         = 0.25f;
    p.halation_strength  = 0.16f * a * hal_mult;
    p.halation_threshold = 0.80f;
    return p;
}

FDIT_API fdit_darkroom_params_t fdit_darkroom_default_params(void) {
    return fdit_darkroom_params_from_studio(0.35f, 0.30f, 0.35f, FDIT_STOCK_AGX_NEUTRAL);
}

FDIT_API size_t fdit_darkroom_ws_bytes(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) return 0u;
    return compute_ws_layout(width, height).total;
}

FDIT_API cudaError_t fdit_darkroom_apply_f32(
    const float*                  in_rgb,
    float*                        out_rgb,
    const float*                  mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       y_global_offset,
    int32_t                       out_y_start,
    int32_t                       out_y_count,
    const fdit_darkroom_params_t* params,
    void*                         workspace,
    size_t                        workspace_bytes,
    cudaStream_t                  stream) {
    return apply_darkroom_impl<float>(
        in_rgb, out_rgb, mask_f32, width, height,
        y_global_offset, out_y_start, out_y_count,
        params, workspace, workspace_bytes, stream);
}

FDIT_API cudaError_t fdit_darkroom_apply_f16(
    const uint16_t*               in_rgb_f16,
    uint16_t*                     out_rgb_f16,
    const float*                  mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       y_global_offset,
    int32_t                       out_y_start,
    int32_t                       out_y_count,
    const fdit_darkroom_params_t* params,
    void*                         workspace,
    size_t                        workspace_bytes,
    cudaStream_t                  stream) {
    return apply_darkroom_impl<uint16_t>(
        in_rgb_f16, out_rgb_f16, mask_f32, width, height,
        y_global_offset, out_y_start, out_y_count,
        params, workspace, workspace_bytes, stream);
}

FDIT_API cudaError_t fdit_darkroom_process_host_striped_f32(
    const float*                  host_in_rgb,
    float*                        host_out_rgb,
    const float*                  host_mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       strip_rows,
    const fdit_darkroom_params_t* params,
    size_t*                       out_peak_vram_bytes,
    cudaStream_t                  stream) {
    return process_host_striped_impl<float>(
        host_in_rgb, host_out_rgb, host_mask_f32,
        width, height, strip_rows, params, out_peak_vram_bytes, stream);
}

FDIT_API cudaError_t fdit_darkroom_process_host_striped_f16(
    const uint16_t*               host_in_rgb_f16,
    uint16_t*                     host_out_rgb_f16,
    const float*                  host_mask_f32,
    int32_t                       width,
    int32_t                       height,
    int32_t                       strip_rows,
    const fdit_darkroom_params_t* params,
    size_t*                       out_peak_vram_bytes,
    cudaStream_t                  stream) {
    return process_host_striped_impl<uint16_t>(
        host_in_rgb_f16, host_out_rgb_f16, host_mask_f32,
        width, height, strip_rows, params, out_peak_vram_bytes, stream);
}

/* ---- Adobe .cube 3D LUT Loader ---- */
FDIT_API int32_t fdit_lut3d_load_cube(const char* path, fdit_lut3d_t* out_lut) {
    if (!path || !out_lut) return -1;
    std::memset(out_lut, 0, sizeof(*out_lut));
    out_lut->domain_min[0] = out_lut->domain_min[1] = out_lut->domain_min[2] = 0.0f;
    out_lut->domain_max[0] = out_lut->domain_max[1] = out_lut->domain_max[2] = 1.0f;

    FILE* fp = portable_fopen(path, "rb");
    if (!fp) return -2;

    try {
        constexpr size_t kMaxCubeEntries = static_cast<size_t>(129u) * 129u * 129u * 4u;
        int32_t lut_size = 0;
        size_t expected = 0u;
        std::vector<float> entries;
        char line[1024];
        int32_t rc = 0;

        auto drain_line = [&]() {
            int ch;
            while ((ch = std::fgetc(fp)) != EOF && ch != '\n') {}
        };

        while (std::fgets(line, static_cast<int>(sizeof(line)), fp)) {
            const size_t len = std::strlen(line);
            const bool truncated = (len == sizeof(line) - 1u && line[len - 1u] != '\n');
            char* s = line;
            while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
            if (*s == '\0') {
                if (truncated) { rc = -13; break; }
                continue;
            }
            if (*s == '#') {
                if (truncated) drain_line();
                continue;
            }
            if (std::strncmp(s, "TITLE", 5) == 0 &&
                (s[5] == ' ' || s[5] == '\t' || s[5] == '"' || s[5] == '\0')) {
                if (truncated) drain_line();
                continue;
            }
            /* Reject overlong non-comment/non-TITLE lines instead of splitting tokens silently. */
            if (truncated) { rc = -13; break; }
            if (std::strncmp(s, "LUT_1D_SIZE", 11) == 0) { rc = -3; break; }
            if (std::strncmp(s, "LUT_3D_SIZE", 11) == 0) {
                if (lut_size != 0) { rc = -14; break; } /* duplicate LUT_3D_SIZE */
                int n = 0;
                if (std::sscanf(s + 11, "%d", &n) != 1 || n < 2 || n > 129) { rc = -4; break; }
                lut_size = static_cast<int32_t>(n);
                expected = static_cast<size_t>(lut_size) * static_cast<size_t>(lut_size) *
                           static_cast<size_t>(lut_size) * 4u;
                if (entries.size() > expected) { rc = -11; break; }
                entries.reserve(expected);
                continue;
            }
            if (std::strncmp(s, "DOMAIN_MIN", 10) == 0) {
                float a = 0.0f, b = 0.0f, c = 0.0f;
                if (std::sscanf(s + 10, "%f %f %f", &a, &b, &c) != 3 ||
                    !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) { rc = -5; break; }
                out_lut->domain_min[0] = a; out_lut->domain_min[1] = b; out_lut->domain_min[2] = c;
                continue;
            }
            if (std::strncmp(s, "DOMAIN_MAX", 10) == 0) {
                float a = 0.0f, b = 0.0f, c = 0.0f;
                if (std::sscanf(s + 10, "%f %f %f", &a, &b, &c) != 3 ||
                    !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) { rc = -6; break; }
                out_lut->domain_max[0] = a; out_lut->domain_max[1] = b; out_lut->domain_max[2] = c;
                continue;
            }
            if (std::strncmp(s, "LUT_3D_INPUT_RANGE", 18) == 0) {
                float lo = 0.0f, hi = 1.0f;
                if (std::sscanf(s + 18, "%f %f", &lo, &hi) != 2 ||
                    !std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo)) { rc = -6; break; }
                for (int c = 0; c < 3; ++c) {
                    out_lut->domain_min[c] = lo;
                    out_lut->domain_max[c] = hi;
                }
                continue;
            }
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (std::sscanf(s, "%f %f %f", &r, &g, &b) == 3) {
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) { rc = -7; break; }
                const size_t cap = (lut_size > 0) ? expected : kMaxCubeEntries;
                if (entries.size() >= cap) { rc = -11; break; }
                entries.push_back(r);
                entries.push_back(g);
                entries.push_back(b);
                entries.push_back(0.0f);
            } else {
                rc = -8;
                break;
            }
        }
        std::fclose(fp);
        fp = nullptr;
        if (rc != 0) return rc;
        if (lut_size < 2) return -9;
        if (!valid_lut_domain(out_lut->domain_min, out_lut->domain_max)) return -10;
        if (entries.size() != expected) return -11;

        float* buf = static_cast<float*>(std::malloc(expected * sizeof(float)));
        if (!buf) return -12;
        std::memcpy(buf, entries.data(), expected * sizeof(float));
        out_lut->size = lut_size;
        out_lut->host_rgba = buf;
        out_lut->dev_rgba = nullptr;
        return 0;
    } catch (...) {
        if (fp) std::fclose(fp);
        return -12;
    }
}

FDIT_API cudaError_t fdit_lut3d_upload(fdit_lut3d_t* lut, cudaStream_t stream) {
    if (!lut || !lut->host_rgba || lut->size < 2 || lut->size > 129) {
        return cudaErrorInvalidValue;
    }
    const size_t bytes = static_cast<size_t>(lut->size) * static_cast<size_t>(lut->size) *
                         static_cast<size_t>(lut->size) * 4u * sizeof(float);
    if (!lut->dev_rgba) {
        cudaError_t e = cudaMalloc(&lut->dev_rgba, bytes);
        if (e != cudaSuccess) return e;
    }
    return cudaMemcpyAsync(lut->dev_rgba, lut->host_rgba, bytes, cudaMemcpyHostToDevice, stream);
}

FDIT_API void fdit_lut3d_free(fdit_lut3d_t* lut) {
    if (!lut) return;
    if (lut->dev_rgba) cudaFree(lut->dev_rgba);
    if (lut->host_rgba) std::free(lut->host_rgba);
    std::memset(lut, 0, sizeof(*lut));
}

FDIT_API cudaError_t fdit_lut3d_apply_f32(
    const float*        in_rgb,
    float*              out_rgb,
    int32_t             width,
    int32_t             height,
    const fdit_lut3d_t* lut,
    float               strength,
    cudaStream_t        stream) {
    if (!in_rgb || !out_rgb || !lut || !lut->dev_rgba ||
        width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim ||
        lut->size < 2 || lut->size > 129 || !std::isfinite(strength)) {
        return cudaErrorInvalidValue;
    }
    if (!valid_lut_domain(lut->domain_min, lut->domain_max)) {
        return cudaErrorInvalidValue;
    }
    const uint64_t npix64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const uint64_t grid64 = (npix64 + 255u) / 256u;
    if (grid64 > 0x7FFFFFFFu) return cudaErrorInvalidValue;
    const size_t npix = static_cast<size_t>(npix64);
    const size_t rgb_bytes = npix * 3u * sizeof(float);
    if (in_rgb != out_rgb && ptr_ranges_overlap(in_rgb, rgb_bytes, out_rgb, rgb_bytes)) {
        return cudaErrorInvalidValue;
    }
    const float3 dmin = make_float3(lut->domain_min[0], lut->domain_min[1], lut->domain_min[2]);
    const float3 inv_span = make_float3(
        1.0f / (lut->domain_max[0] - lut->domain_min[0]),
        1.0f / (lut->domain_max[1] - lut->domain_min[1]),
        1.0f / (lut->domain_max[2] - lut->domain_min[2]));
    k_lut3d_only_f32<<<static_cast<unsigned>(grid64), 256, 0, stream>>>(
        in_rgb, out_rgb, npix, reinterpret_cast<const float4*>(lut->dev_rgba),
        lut->size, dmin, inv_span, clampf_h(strength, 0.0f, 1.0f));
    return cudaGetLastError();
}

/* ---- Portable IEEE-754 binary32 <-> binary16 (round-to-nearest-even) ---- */
FDIT_API uint16_t fdit_f32_to_f16_bits(float v) {
    uint32_t x = 0u;
    std::memcpy(&x, &v, 4);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t frac = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u); /* Inf */
        uint16_t q = static_cast<uint16_t>(frac >> 13);
        return static_cast<uint16_t>(sign | 0x7E00u | (q ? q : 1u));  /* qNaN */
    }
    int32_t hexp = static_cast<int32_t>(exp) - 127 + 15;
    if (hexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); /* overflow -> Inf */
    if (hexp <= 0) {
        if (hexp < -10) return sign; /* underflow -> signed 0 */
        const uint32_t mant = frac | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - hexp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & rem_mask;
        uint32_t res = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t res = (static_cast<uint32_t>(hexp) << 10) | (frac >> 13);
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) ++res;
    return static_cast<uint16_t>(sign | res);
}

FDIT_API float fdit_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            uint32_t m = frac;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (frac << 13);
    } else {
        out = sign | ((exp - 15u + 127u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

/* ---- Zero-Dep 16-Bit Half OpenEXR v2 Scanline Writer ---- */
FDIT_API fdit_exr_stream_t* fdit_exr_stream_open(
    const char* path,
    int32_t     width,
    int32_t     height) {
    if (!path || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        return nullptr;
    }
    const uint64_t row_payload = static_cast<uint64_t>(width) * 6u;
    if (row_payload > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return nullptr;

    FILE* fp = portable_fopen(path, "wb");
    if (!fp) return nullptr;
    fdit_exr_stream_t* st = nullptr;

    try {
        std::vector<uint8_t> hdr;
        exr_build_header(hdr, width, height);
        if (std::fwrite(hdr.data(), 1, hdr.size(), fp) != hdr.size()) {
            std::fclose(fp);
            return nullptr;
        }

        /* NO_COMPRESSION has exact fixed chunk size -> write complete 64-bit offset table upfront! */
        const size_t h_sz = static_cast<size_t>(height);
        const uint64_t data_start = static_cast<uint64_t>(hdr.size()) + static_cast<uint64_t>(h_sz) * 8u;
        const uint64_t chunk_bytes = 8u + row_payload;
        std::vector<uint8_t> otab(h_sz * 8u);
        for (size_t y = 0; y < h_sz; ++y) {
            put_u64_le(otab.data() + y * 8u, data_start + static_cast<uint64_t>(y) * chunk_bytes);
        }
        if (std::fwrite(otab.data(), 1, otab.size(), fp) != otab.size()) {
            std::fclose(fp);
            return nullptr;
        }

        st = new (std::nothrow) fdit_exr_stream_t();
        if (!st) {
            std::fclose(fp);
            return nullptr;
        }
        st->fp = fp;
        st->width = width;
        st->height = height;
        st->written_rows = 0;
        st->row_buf.resize(static_cast<size_t>(chunk_bytes));
        return st;
    } catch (...) {
        if (st) {
            delete st;
        }
        if (fp) std::fclose(fp);
        return nullptr;
    }
}

FDIT_API int32_t fdit_exr_stream_write_rows(
    fdit_exr_stream_t* st,
    const uint16_t*    rgb_f16,
    int32_t            num_rows) {
    if (!st || !st->fp || !rgb_f16 || num_rows < 0) return -1;
    if (num_rows == 0) return 0;
    if (st->written_rows < 0 || st->written_rows > st->height ||
        num_rows > st->height - st->written_rows) return -2;

    const size_t W = static_cast<size_t>(st->width);
    const uint32_t payload = static_cast<uint32_t>(W * 6u);
    uint8_t* buf = st->row_buf.data();
    uint8_t* dst_b = buf + 8u;
    uint8_t* dst_g = dst_b + W * 2u;
    uint8_t* dst_r = dst_g + W * 2u;

    for (int32_t r = 0; r < num_rows; ++r) {
        const int32_t y = st->written_rows;
        put_u32_le(buf + 0, static_cast<uint32_t>(y));
        put_u32_le(buf + 4, payload);
        const uint16_t* src = rgb_f16 + static_cast<size_t>(r) * W * 3u;
        /* OpenEXR channels stored planar in alphabetical order: B, G, R. */
        for (size_t x = 0; x < W; ++x) {
            put_u16_le(dst_r + x * 2u, src[x * 3u + 0u]);
            put_u16_le(dst_g + x * 2u, src[x * 3u + 1u]);
            put_u16_le(dst_b + x * 2u, src[x * 3u + 2u]);
        }
        if (std::fwrite(buf, 1, st->row_buf.size(), st->fp) != st->row_buf.size()) {
            return -3;
        }
        st->written_rows += 1;
    }
    return 0;
}

FDIT_API int32_t fdit_exr_stream_write_rows_f32(
    fdit_exr_stream_t* st,
    const float*       rgb_f32,
    int32_t            num_rows) {
    if (!st || !st->fp || !rgb_f32 || num_rows < 0) return -1;
    if (num_rows == 0) return 0;
    if (st->written_rows < 0 || st->written_rows > st->height ||
        num_rows > st->height - st->written_rows) return -2;

    const size_t W = static_cast<size_t>(st->width);
    const uint32_t payload = static_cast<uint32_t>(W * 6u);
    uint8_t* buf = st->row_buf.data();
    uint8_t* dst_b = buf + 8u;
    uint8_t* dst_g = dst_b + W * 2u;
    uint8_t* dst_r = dst_g + W * 2u;

    for (int32_t r = 0; r < num_rows; ++r) {
        put_u32_le(buf + 0, static_cast<uint32_t>(st->written_rows));
        put_u32_le(buf + 4, payload);
        const float* src = rgb_f32 + static_cast<size_t>(r) * W * 3u;
        for (size_t x = 0; x < W; ++x) {
            put_u16_le(dst_r + x * 2u, fdit_f32_to_f16_bits(src[x * 3u + 0u]));
            put_u16_le(dst_g + x * 2u, fdit_f32_to_f16_bits(src[x * 3u + 1u]));
            put_u16_le(dst_b + x * 2u, fdit_f32_to_f16_bits(src[x * 3u + 2u]));
        }
        if (std::fwrite(buf, 1, st->row_buf.size(), st->fp) != st->row_buf.size()) {
            return -3;
        }
        st->written_rows += 1;
    }
    return 0;
}

FDIT_API int32_t fdit_exr_stream_close(fdit_exr_stream_t* st) {
    if (!st) return -1;
    int32_t rc = 0;
    if (st->written_rows != st->height) rc = -2;
    if (st->fp) {
        if (std::fclose(st->fp) != 0) rc = -3;
        st->fp = nullptr;
    }
    delete st;
    return rc;
}

FDIT_API int32_t fdit_exr_write_f16(
    const char*     path,
    const uint16_t* rgb_f16,
    int32_t         width,
    int32_t         height) {
    if (!path || !rgb_f16 || width <= 0 || height <= 0) return -1;
    fdit_exr_stream_t* st = fdit_exr_stream_open(path, width, height);
    if (!st) return -2;
    int32_t rc = fdit_exr_stream_write_rows(st, rgb_f16, height);
    int32_t crc = fdit_exr_stream_close(st);
    return (rc != 0) ? rc : crc;
}

FDIT_API int32_t fdit_exr_write_f32_as_f16(
    const char*  path,
    const float* rgb_f32,
    int32_t      width,
    int32_t      height) {
    if (!path || !rgb_f32 || width <= 0 || height <= 0) return -1;
    fdit_exr_stream_t* st = fdit_exr_stream_open(path, width, height);
    if (!st) return -2;
    int32_t rc = fdit_exr_stream_write_rows_f32(st, rgb_f32, height);
    int32_t crc = fdit_exr_stream_close(st);
    return (rc != 0) ? rc : crc;
}

FDIT_API int32_t fdit_exr_read_f16(
    const char* path,
    int32_t*    out_width,
    int32_t*    out_height,
    uint16_t*   out_rgb_f16,
    size_t      out_elems) {
    if (!path) return -1;
    FILE* fp = portable_fopen(path, "rb");
    if (!fp) return -2;
    try {
        ExrParsedHeader hdr{};
        int32_t rc = exr_parse_and_validate_header(fp, hdr);
        if (rc != 0) { std::fclose(fp); return rc; }
        if (out_width) *out_width = hdr.width;
        if (out_height) *out_height = hdr.height;

        const size_t W = static_cast<size_t>(hdr.width);
        const size_t H = static_cast<size_t>(hdr.height);
        if (out_rgb_f16) {
            if (out_elems < W * H * 3u) { std::fclose(fp); return -3; }
            std::vector<uint8_t> row_buf(8u + W * 6u);
            for (size_t y = 0; y < H; ++y) {
                if (portable_fseek64(fp, hdr.offsets[y]) != 0) { std::fclose(fp); return -29; }
                if (std::fread(row_buf.data(), 1, row_buf.size(), fp) != row_buf.size()) {
                    std::fclose(fp);
                    return -30;
                }
                const int32_t sy = static_cast<int32_t>(get_u32_le(row_buf.data()));
                const uint32_t psz = get_u32_le(row_buf.data() + 4);
                if (sy != hdr.y_min + static_cast<int32_t>(y) || psz != static_cast<uint32_t>(W * 6u)) {
                    std::fclose(fp);
                    return -31;
                }
                const uint8_t* sb = row_buf.data() + 8u;
                const uint8_t* sg = sb + W * 2u;
                const uint8_t* sr = sg + W * 2u;
                uint16_t* dst = out_rgb_f16 + y * W * 3u;
                for (size_t x = 0; x < W; ++x) {
                    dst[x * 3u + 0u] = get_u16_le(sr + x * 2u);
                    dst[x * 3u + 1u] = get_u16_le(sg + x * 2u);
                    dst[x * 3u + 2u] = get_u16_le(sb + x * 2u);
                }
            }
        }
        std::fclose(fp);
        fp = nullptr;
        return 0;
    } catch (...) {
        if (fp) std::fclose(fp);
        return -34;
    }
}

FDIT_API int32_t fdit_exr_read_row_f16(
    const char* path,
    int32_t     y,
    int32_t*    out_width,
    int32_t*    out_height,
    uint16_t*   out_row_rgb_f16,
    size_t      out_row_elems) {
    if (!path || !out_row_rgb_f16 || y < 0) return -1;
    FILE* fp = portable_fopen(path, "rb");
    if (!fp) return -2;
    try {
        ExrParsedHeader hdr{};
        int32_t rc = exr_parse_and_validate_header(fp, hdr);
        if (rc != 0) { std::fclose(fp); return rc; }
        if (y >= hdr.height) { std::fclose(fp); return -3; }
        const size_t W = static_cast<size_t>(hdr.width);
        if (out_row_elems < W * 3u) { std::fclose(fp); return -4; }
        if (out_width) *out_width = hdr.width;
        if (out_height) *out_height = hdr.height;

        std::vector<uint8_t> row_buf(8u + W * 6u);
        if (portable_fseek64(fp, hdr.offsets[static_cast<size_t>(y)]) != 0) {
            std::fclose(fp);
            return -29;
        }
        if (std::fread(row_buf.data(), 1, row_buf.size(), fp) != row_buf.size()) {
            std::fclose(fp);
            return -30;
        }
        const int32_t sy = static_cast<int32_t>(get_u32_le(row_buf.data()));
        const uint32_t psz = get_u32_le(row_buf.data() + 4);
        std::fclose(fp);
        fp = nullptr;
        if (sy != hdr.y_min + y || psz != static_cast<uint32_t>(W * 6u)) return -31;

        const uint8_t* sb = row_buf.data() + 8u;
        const uint8_t* sg = sb + W * 2u;
        const uint8_t* sr = sg + W * 2u;
        for (size_t x = 0; x < W; ++x) {
            out_row_rgb_f16[x * 3u + 0u] = get_u16_le(sr + x * 2u);
            out_row_rgb_f16[x * 3u + 1u] = get_u16_le(sg + x * 2u);
            out_row_rgb_f16[x * 3u + 2u] = get_u16_le(sb + x * 2u);
        }
        return 0;
    } catch (...) {
        if (fp) std::fclose(fp);
        return -34;
    }
}

/* ---- Automated Anti-Plastic Spectral & Color Quality Rubric ---- */
FDIT_API int32_t fdit_rubric_eval_rgb_f32(
    const float*          src_rgb_f32,
    const float*          dst_rgb_f32,
    const float*          skin_mask,
    const float*          bokeh_mask,
    int32_t               width,
    int32_t               height,
    int32_t               is_srgb,
    fdit_rubric_result_t* out_res) {
    if (!src_rgb_f32 || !dst_rgb_f32 || !out_res ||
        width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) return -1;
    std::memset(out_res, 0, sizeof(*out_res));

    try {
        const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
        std::vector<float> src_Y(npix), dst_Y(npix);
        std::vector<float> src_L(npix), dst_L(npix);

        auto fin_h = [](float v) -> float {
            if (std::isfinite(v)) return v;
            return (v > 0.0f) ? 65000.0f : 0.0f;
        };

        /* Subsample delta-E stride only if > 2M skin pixels to stay crisp on 8K frames. */
        const size_t de_stride = (npix > 2097152u) ? (npix / 1048576u) : 1u;
        std::vector<float> de_vals;
        de_vals.reserve(npix / de_stride + 1u);
        double de_sum = 0.0;
        double ok_de_sum = 0.0;
        size_t de_cnt = 0u;

        for (size_t i = 0; i < npix; ++i) {
            const size_t i3 = i * 3u;
            float sr = fin_h(src_rgb_f32[i3 + 0u]);
            float sg = fin_h(src_rgb_f32[i3 + 1u]);
            float sb = fin_h(src_rgb_f32[i3 + 2u]);
            float dr = fin_h(dst_rgb_f32[i3 + 0u]);
            float dg = fin_h(dst_rgb_f32[i3 + 1u]);
            float db = fin_h(dst_rgb_f32[i3 + 2u]);
            if (is_srgb) {
                sr = srgb_to_linear_h(sr); sg = srgb_to_linear_h(sg); sb = srgb_to_linear_h(sb);
                dr = srgb_to_linear_h(dr); dg = srgb_to_linear_h(dg); db = srgb_to_linear_h(db);
            }
            src_Y[i] = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
            dst_Y[i] = 0.2126f * dr + 0.7152f * dg + 0.0722f * db;
            const float3 sok = rgb_to_oklab_h(sr, sg, sb);
            const float3 dok = rgb_to_oklab_h(dr, dg, db);
            src_L[i] = std::isfinite(sok.x) ? sok.x : 0.0f;
            dst_L[i] = std::isfinite(dok.x) ? dok.x : 0.0f;

            if ((i % de_stride) == 0u && (!skin_mask || (std::isfinite(skin_mask[i]) && skin_mask[i] > 0.5f))) {
                double L1, a1, b1, L2, a2, b2;
                linear_rgb_to_cielab(sr, sg, sb, L1, a1, b1);
                linear_rgb_to_cielab(dr, dg, db, L2, a2, b2);
                const double de = ciede2000(L1, a1, b1, L2, a2, b2);
                if (std::isfinite(de)) {
                    de_sum += de;
                    de_vals.push_back(static_cast<float>(de));
                    const double dl = static_cast<double>(dok.x - sok.x);
                    const double da = static_cast<double>(dok.y - sok.y);
                    const double dbk = static_cast<double>(dok.z - sok.z);
                    const double okde = 100.0 * std::sqrt(dl * dl + da * da + dbk * dbk);
                    ok_de_sum += std::isfinite(okde) ? okde : 0.0;
                    ++de_cnt;
                }
            }
        }

        if (de_cnt > 0u) {
            out_res->skin_delta_e_mean = de_sum / static_cast<double>(de_cnt);
            out_res->skin_oklab_de_mean = ok_de_sum / static_cast<double>(de_cnt);
            const size_t p95_idx = (de_cnt * 95u) / 100u;
            const size_t clamped = (p95_idx < de_vals.size()) ? p95_idx : (de_vals.size() - 1u);
            std::nth_element(de_vals.begin(), de_vals.begin() + static_cast<ptrdiff_t>(clamped), de_vals.end());
            out_res->skin_delta_e_p95 = static_cast<double>(de_vals[clamped]);
        }

        /* Radial 1/f^beta log-log PSD slope on luminance Y. */
        out_res->src_psd_beta = compute_radial_psd_beta(src_Y, width, height);
        out_res->dst_psd_beta = compute_radial_psd_beta(dst_Y, width, height);

        /* Mid-band (4-16 px) variance delta % and High-freq bokeh variance delta %. */
        std::vector<float> s_f, s_c, d_f, d_c, tmp;
        box_blur_plane_3x(src_L, s_f, tmp, width, height, 2);
        box_blur_plane_3x(src_L, s_c, tmp, width, height, 10);
        box_blur_plane_3x(dst_L, d_f, tmp, width, height, 2);
        box_blur_plane_3x(dst_L, d_c, tmp, width, height, 10);

        double sm_s = 0.0, sm_ss = 0.0, dm_s = 0.0, dm_ss = 0.0;
        size_t mc = 0u;
        for (size_t i = 0; i < npix; ++i) {
            if (skin_mask && !(std::isfinite(skin_mask[i]) && skin_mask[i] > 0.5f)) continue;
            const double sm = static_cast<double>(s_f[i] - s_c[i]);
            const double dm = static_cast<double>(d_f[i] - d_c[i]);
            sm_s += sm; sm_ss += sm * sm;
            dm_s += dm; dm_ss += dm * dm;
            ++mc;
        }
        if (mc > 0u) {
            const double n = static_cast<double>(mc);
            const double sv = (sm_ss / n) - (sm_s / n) * (sm_s / n);
            const double dv = (dm_ss / n) - (dm_s / n) * (dm_s / n);
            out_res->mid_var_delta_pct = (sv > 1e-12) ? (100.0 * (dv - sv) / sv) : 0.0;
        }

        /* Bokeh variance delta %: explicit bokeh_mask or auto bottom-20% local gradient energy. */
        std::vector<uint8_t> auto_bk;
        if (!bokeh_mask) {
            out_res->bokeh_mask_auto = 1;
            std::vector<float> energy(npix, 0.0f);
            for (int32_t y = 1; y + 1 < height; ++y) {
                for (int32_t x = 1; x + 1 < width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
                    const float gx = s_f[idx + 1u] - s_f[idx - 1u];
                    const float gy = s_f[idx + static_cast<size_t>(width)] - s_f[idx - static_cast<size_t>(width)];
                    const float e = gx * gx + gy * gy;
                    energy[idx] = std::isfinite(e) ? e : 0.0f;
                }
            }
            std::vector<float> ecopy = energy;
            const size_t q20 = (npix / 5u < ecopy.size()) ? (npix / 5u) : (ecopy.size() - 1u);
            std::nth_element(ecopy.begin(), ecopy.begin() + static_cast<ptrdiff_t>(q20), ecopy.end());
            const float eth = ecopy[q20];
            auto_bk.assign(npix, 0u);
            for (size_t i = 0; i < npix; ++i) {
                if (energy[i] <= eth) auto_bk[i] = 1u;
            }
        }

        double sb_s = 0.0, sb_ss = 0.0, db_s = 0.0, db_ss = 0.0;
        size_t bc = 0u;
        for (size_t i = 0; i < npix; ++i) {
            const bool is_bk = bokeh_mask
                ? (std::isfinite(bokeh_mask[i]) && bokeh_mask[i] > 0.5f)
                : (auto_bk[i] != 0u);
            if (!is_bk) continue;
            const double sh = static_cast<double>(src_L[i] - s_f[i]);
            const double dh = static_cast<double>(dst_L[i] - d_f[i]);
            sb_s += sh; sb_ss += sh * sh;
            db_s += dh; db_ss += dh * dh;
            ++bc;
        }
        if (bc > 0u) {
            const double n = static_cast<double>(bc);
            const double sv = (sb_ss / n) - (sb_s / n) * (sb_s / n);
            const double dv = (db_ss / n) - (db_s / n) * (db_s / n);
            if (sv > 1e-12) {
                out_res->bokeh_var_delta_pct = 100.0 * (dv - sv) / sv;
            } else {
                out_res->bokeh_var_delta_pct = (dv > 1e-12) ? 100.0 : 0.0;
            }
        }

        out_res->pass_beta    = (out_res->dst_psd_beta >= 2.05 && out_res->dst_psd_beta <= 2.30) ? 1 : 0;
        out_res->pass_delta_e = (out_res->skin_delta_e_mean <= 2.5) ? 1 : 0;
        out_res->pass_mid     = (out_res->mid_var_delta_pct <= 10.0) ? 1 : 0;
        out_res->pass_bokeh   = (out_res->bokeh_var_delta_pct <= 5.0) ? 1 : 0;
        out_res->pass_all     = (out_res->pass_beta && out_res->pass_delta_e &&
                                 out_res->pass_mid && out_res->pass_bokeh) ? 1 : 0;
        return 0;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
