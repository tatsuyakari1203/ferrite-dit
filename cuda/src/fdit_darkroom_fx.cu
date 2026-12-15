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
#include "fdit_optical_v4.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

/* ---- Pivoted C1 Filmic Curve (fixes middle gray 0.18 -> low skin delta-E) ----
 * [FM-36] Extended-Reinhard white-point normalization anchored at SDR white x = 1.0:
 *   g(u) = u * (1 + u / u1^2) / (1 + u),  u = (t - sh) / h,  u1 = (t(1.0) - sh) / h.
 * Guarantees exact C1 continuity at shoulder_start (g(0)=0, g'(0)=1), leaves all midtones
 * t <= shoulder_start (incl. 0.18 middle gray & skin) 100% unchanged, and maps x = 1.0 -> 1.0
 * (255/255 sRGB instead of dull 233..243/255!) while staying strictly bounded in [0, 1]. */
FDIT_DEV float filmic_channel(float x, float toe, float contrast, float shoulder_start) {
    if (!isfinite(x)) return (x > 0.0f) ? 1.0f : 0.0f;
    const float xc = fmaxf(x, 0.0f);
    auto eval_pt = [&](float v) -> float {
        float mv;
        if (contrast == 1.0f) {
            mv = v;
        } else if (v <= 1e-7f) {
            mv = 0.0f;
        } else {
            mv = 0.18f * exp2f(contrast * log2f(v * (1.0f / 0.18f)));
        }
        return (toe > 0.0f) ? (mv + toe / (1.0f + 16.0f * mv)) : mv;
    };
    const float t = eval_pt(xc);
    if (!isfinite(t)) return 1.0f;
    if (t <= shoulder_start) return t;
    const float d = t - shoulder_start;
    const float h = fmaxf(1.0f - shoulder_start, 1e-5f);
    const float t1 = eval_pt(1.0f);
    if (isfinite(t1) && t1 > shoulder_start + 1e-5f) {
        const float u1 = (t1 - shoulder_start) / h;
        const float u  = d / h;
        if (u >= u1) return 1.0f;
        const float g = (u * (1.0f + u / (u1 * u1))) / (1.0f + u);
        return fminf(shoulder_start + h * g, 1.0f);
    }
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

    /* 4. Optional Linear -> sRGB encode BEFORE Adobe .cube 3D LUT ([FM-36]: standard .cube LUTs
     * expect sRGB when output_is_srgb=1; linear EXR pipelines with output_is_srgb=0 stay linear!). */
    if (cfg.output_is_srgb) {
        rgb.x = linear_to_srgb_d(rgb.x);
        rgb.y = linear_to_srgb_d(rgb.y);
        rgb.z = linear_to_srgb_d(rgb.z);
    }

    /* 5. Optional Adobe .cube 3D LUT (exact tetrahedral interpolation). */
    if (lut_rgba && cfg.lut_strength > 0.0f) {
        const float3 lv = lut3d_tetrahedral(lut_rgba, cfg.lut_size, cfg.lut_dmin, cfg.lut_inv_span, rgb);
        const float ls = cfg.lut_strength;
        rgb.x += ls * (lv.x - rgb.x);
        rgb.y += ls * (lv.y - rgb.y);
        rgb.z += ls * (lv.z - rgb.z);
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
    int32_t halo = (params->strip_halo_rows > 0) ? params->strip_halo_rows : 112;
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
    p.strip_halo_rows    = 112;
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

/* ============================================================================
 * Wave 1 Lane A (P7): Native CUDA V3 (1x) + V4.1 (1.4x Supersample) Optical
 *                     Pipeline, Linear MKS2021 Resampler & Objective Rubric
 *
 * Incorporates all 7 verified V4.1 visual-forensics fixes:
 *   1. Corner/orthogonal cross-hatch weave protection (lam2 + P_ortho) +
 *      lowest-25% energy quantile MAD sigma_n + single-pass d2 (no dup post-MKS)
 *   2. 2-step Oklab chroma-safe bipyramid + bisection gamut projection on EVERY
 *      L*-modified writeback + soft linear highlight shoulder above Y = 0.90
 *   3. FditSkinMode (OFF / AUTO_WB / FACE_ROI) with tight hue [0.42,0.96] rad,
 *      chroma [0.022,0.085], a >= 0.016, smoothness gate & 0.32 area damper
 *   4. De-stacked MKS2021 ar_lim_L=0.014 + RL (sigma=0.45, iters=2) +
 *      contrast-proportional halo clamp min(0.028, 0.14*loc_span) + steep hair damp
 *   5. Porcelain-free skin gains (d2=0.24, d3=0.18, d1=0.0) + perceptually
 *      calibrated Bayer shot noise (sigma_0=0.0068, Y^0.62, <=8% chroma)
 *   6. Tight sig_low=9*scale chroma lock, sat_loc max w/ med3, moire floor=0.60,
 *      and generalized 3x3 chroma-region accent protection (<3% loss on 5x5 accents)
 *   7. True isolated 3x3 cross-channel opposite-sign firefly metric +
 *      halo_overshoot_p90 & clip_hi_frac in FditOpticalRubric
 *
 * All kernels are static and strictly register-only (STACK:0 LOCAL:0).
 * Zero host syncs when caller provides d_ws -> CUDA-Graph capture-safe!
 * ============================================================================ */
namespace {

static constexpr int32_t kV4MaxDim  = 32768;
static constexpr int32_t kV4MaxRois = 64;
static constexpr int32_t kV4HistBins = 256;
static constexpr float   kV4HistMaxE = 0.06f;
static constexpr float   kV4HistMaxD = 0.06f;

struct V4Gauss5 {
    float w0, w1, w2;
};

struct V4Gauss7 {
    float w0, w1, w2, w3;
};

static inline bool v4_safe_mul(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

static inline bool v4_safe_add(size_t a, size_t b, size_t& out) {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

static inline bool v4_safe_align256(size_t v, size_t& out) {
    size_t t = 0u;
    if (!v4_safe_add(v, 255u, t)) return false;
    out = t & ~static_cast<size_t>(255u);
    return true;
}

static inline V4Gauss5 make_gauss5(float sigma) {
    if (sigma <= 1e-4f) return {1.0f, 0.0f, 0.0f};
    const float inv2 = -0.5f / (sigma * sigma);
    const float w0 = 1.0f;
    const float w1 = std::exp(1.0f * inv2);
    const float w2 = std::exp(4.0f * inv2);
    const float inv_s = 1.0f / (w0 + 2.0f * (w1 + w2));
    return {w0 * inv_s, w1 * inv_s, w2 * inv_s};
}

static inline V4Gauss7 make_gauss7(float sigma) {
    if (sigma <= 1e-4f) return {1.0f, 0.0f, 0.0f, 0.0f};
    const float inv2 = -0.5f / (sigma * sigma);
    const float w0 = 1.0f;
    const float w1 = std::exp(1.0f * inv2);
    const float w2 = std::exp(4.0f * inv2);
    const float w3 = std::exp(9.0f * inv2);
    const float inv_s = 1.0f / (w0 + 2.0f * (w1 + w2 + w3));
    return {w0 * inv_s, w1 * inv_s, w2 * inv_s, w3 * inv_s};
}

/* 1D Gaussian first-derivative weights (order=1, antisymmetric: -d2, -d1, 0, +d1, +d2). */
static inline void make_gderiv5(float sigma, float& d1, float& d2) {
    const float s = std::max(sigma, 0.35f);
    const float s2 = s * s;
    const float g0 = 1.0f;
    const float g1 = std::exp(-0.5f / s2);
    const float g2 = std::exp(-2.0f / s2);
    const float norm = 1.0f / (g0 + 2.0f * (g1 + g2));
    /* scipy gaussian_filter(order=1): derivative matches slope 1 on ramp f(x)=x */
    const float r1 = (1.0f / s2) * g1 * norm;
    const float r2 = (2.0f / s2) * g2 * norm;
    const float ramp_resp = 2.0f * (1.0f * r1 + 2.0f * r2);
    const float sc = (ramp_resp > 1e-6f) ? (1.0f / ramp_resp) : 1.0f;
    d1 = r1 * sc;
    d2 = r2 * sc;
}

/* [Wave FD-W31r] Dynamic per-call opt-out of the fused 2D H+V SMEM SoL path.
 * Read on EVERY API call (NEVER cached in a static bool): FDIT_OPTICAL_V4_LEGACY=1
 * routes to the verbatim legacy v4_* kernels; anything else uses the SoL path. */
static inline bool fdit_optical_v4_use_legacy() {
    const char* env = std::getenv("FDIT_OPTICAL_V4_LEGACY");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

/* [Wave FD-W31y] Dynamic per-call opt-out of the Speed-of-Light MKS2021 path.
 * Read on EVERY launch_mks2021_internal call (NEVER cached in a static bool):
 * FDIT_MKS2021_LEGACY=1 routes to the verbatim legacy v4_mks_* kernels; anything
 * else uses the SoL path (SMEM-cached Magic weights + fused 2D Sharp/AR kernel).
 * The workspace layout from fdit_resize_mks2021_ws_bytes is IDENTICAL for both
 * paths so caller-supplied d_ws works seamlessly and CUDA Graph capture/replay
 * stays 100% zero-allocation. */
static inline bool v4_mks_use_legacy() {
    const char* env = std::getenv("FDIT_MKS2021_LEGACY");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
}

FDIT_DEV float v4_clamp01(float v) {
    if (!isfinite(v)) return (v > 0.0f) ? 1.0f : 0.0f;
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

FDIT_DEV float v4_smoothstep(float lo, float hi, float x) {
    const float d = fmaxf(hi - lo, 1e-8f);
    const float t = fminf(fmaxf((x - lo) / d, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

FDIT_DEV float3 v4_lin_to_oklab(float r, float g, float b) {
    const float l = fmaxf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f);
    const float m = fmaxf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f);
    const float s = fmaxf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f);
    const float l_ = cbrtf(l);
    const float m_ = cbrtf(m);
    const float s_ = cbrtf(s);
    return make_float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

FDIT_DEV float3 v4_oklab_to_lin_raw(float L, float a, float b) {
    const float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    const float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    const float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = l_ * l_ * l_;
    const float m = m_ * m_ * m_;
    const float s = s_ * s_ * s_;
    return make_float3(
         4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

/* [V4.1 Fix #2] 2-step Oklab chroma-safe gamut projection (bipyramid pre-scale + bisection).
 * Holds L_out AND exact Oklab hue angle atan2(b, a) while eliminating negative/clipped fringes! */
FDIT_DEV float3 v4_oklab_to_lin_gamut_safe(float L_out, float L0, float a0, float b0) {
    L_out = v4_clamp01(L_out);
    L0    = v4_clamp01(L0);
    if (!isfinite(a0)) a0 = 0.0f;
    if (!isfinite(b0)) b0 = 0.0f;
    if (L_out <= 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    if (L_out >= 1.0f) return make_float3(1.0f, 1.0f, 1.0f);
    const float s_lo = L_out / fmaxf(L0, 1e-4f);
    const float s_hi = (1.0f - L_out) / fmaxf(1.0f - L0, 1e-4f);
    const float s_bipy = fminf(1.0f, fminf(s_lo, s_hi));
    const float w_c = 0.25f + 0.75f * s_bipy;
    const float a1 = a0 * w_c;
    const float b1 = b0 * w_c;
    float3 rgb = v4_oklab_to_lin_raw(L_out, a1, b1);
    const float mn = fminf(rgb.x, fminf(rgb.y, rgb.z));
    const float mx = fmaxf(rgb.x, fmaxf(rgb.y, rgb.z));
    if (mn < 0.0f || mx > 1.0f) {
        float lo = 0.0f, hi = 1.0f;
        #pragma unroll
        for (int bi = 0; bi < 7; ++bi) {
            const float mid = 0.5f * (lo + hi);
            const float3 c = v4_oklab_to_lin_raw(L_out, a1 * mid, b1 * mid);
            if (fminf(c.x, fminf(c.y, c.z)) >= 0.0f && fmaxf(c.x, fmaxf(c.y, c.z)) <= 1.0f) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        rgb = v4_oklab_to_lin_raw(L_out, a1 * lo, b1 * lo);
    }
    return make_float3(v4_clamp01(rgb.x), v4_clamp01(rgb.y), v4_clamp01(rgb.z));
}

FDIT_DEV void v4_cswap(float& a, float& b) {
    const float lo = fminf(a, b);
    const float hi = fmaxf(a, b);
    a = lo; b = hi;
}

FDIT_DEV float v4_median8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    v4_cswap(v0, v1); v4_cswap(v2, v3); v4_cswap(v4, v5); v4_cswap(v6, v7);
    v4_cswap(v0, v2); v4_cswap(v1, v3); v4_cswap(v4, v6); v4_cswap(v5, v7);
    v4_cswap(v1, v2); v4_cswap(v5, v6);
    v4_cswap(v0, v4); v4_cswap(v1, v5); v4_cswap(v2, v6); v4_cswap(v3, v7);
    v4_cswap(v2, v4); v4_cswap(v3, v5);
    v4_cswap(v1, v2); v4_cswap(v3, v4); v4_cswap(v5, v6);
    return 0.5f * (v3 + v4);
}

FDIT_DEV float v4_median9(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7, float v8)
{
    v4_cswap(v0, v1); v4_cswap(v2, v3); v4_cswap(v4, v5); v4_cswap(v6, v7);
    v4_cswap(v0, v2); v4_cswap(v1, v3); v4_cswap(v4, v6); v4_cswap(v5, v7);
    v4_cswap(v1, v2); v4_cswap(v5, v6);
    v4_cswap(v0, v4); v4_cswap(v1, v5); v4_cswap(v2, v6); v4_cswap(v3, v7);
    v4_cswap(v2, v4); v4_cswap(v3, v5);
    v4_cswap(v1, v2); v4_cswap(v3, v4); v4_cswap(v5, v6);
    return fminf(fmaxf(v8, v3), v4);
}

FDIT_DEV float v4_sample_bilinear_f32(const float* __restrict__ p, int32_t W, int32_t H, float fx, float fy) {
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(H - 1));
    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const int32_t x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    const int32_t y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(W);
    const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(W);
    const float a = __ldg(&p[r0 + static_cast<size_t>(x0)]);
    const float b = __ldg(&p[r0 + static_cast<size_t>(x1)]);
    const float c = __ldg(&p[r1 + static_cast<size_t>(x0)]);
    const float d = __ldg(&p[r1 + static_cast<size_t>(x1)]);
    return (a + tx * (b - a)) * (1.0f - ty) + (c + tx * (d - c)) * ty;
}

/* Quadratic B-spline Magic Kernel (John Costella). */
FDIT_DEV float v4_magic_weight(float u) {
    u = fabsf(u);
    if (u <= 0.5f) return 0.75f - u * u;
    if (u < 1.5f) {
        const float t = 1.5f - u;
        return 0.5f * t * t;
    }
    return 0.0f;
}

/* ---- Stage 7: Linear-Light Magic Kernel Sharp 2021 (MKS2021) Kernels ---- */
__global__ static void v4_mks_vert_kernel(
    const float* __restrict__ src, int32_t W, int32_t H_in,
    float* __restrict__ dst, int32_t H_out)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H_out) return;
    const float ratio = static_cast<float>(H_in) / static_cast<float>(H_out);
    const float fs = fmaxf(1.0f, ratio);
    const float inv_fs = 1.0f / fs;
    const float cy = (static_cast<float>(y) + 0.5f) * ratio - 0.5f;
    const float rad = 1.5f * fs;
    const int32_t k0 = static_cast<int32_t>(floorf(cy - rad));
    const int32_t k1 = static_cast<int32_t>(ceilf(cy + rad));
    float w_lo = 0.0f, w_hi = 0.0f;
    for (int32_t k = k0; k < 0; ++k) {
        w_lo += v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
    }
    for (int32_t k = H_in; k <= k1; ++k) {
        w_hi += v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
    }
    const int32_t c0 = max(k0, 0);
    const int32_t c1 = min(k1, H_in - 1);
    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    for (int32_t k = c0; k <= c1; ++k) {
        float wk = v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
        if (k == 0) wk += w_lo;
        if (k == H_in - 1) wk += w_hi;
        if (wk > 0.0f) {
            const size_t p3 = (static_cast<size_t>(k) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            r = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 0u])), r);
            g = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 1u])), g);
            b = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 2u])), b);
            ws += wk;
        }
    }
    const float inv = (ws > 1e-8f) ? (1.0f / ws) : 1.0f;
    const size_t d3 = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    dst[d3 + 0u] = r * inv;
    dst[d3 + 1u] = g * inv;
    dst[d3 + 2u] = b * inv;
}

__global__ static void v4_mks_horiz_kernel(
    const float* __restrict__ src, int32_t W_in, int32_t H,
    float* __restrict__ dst, int32_t W_out)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W_out || y >= H) return;
    const float ratio = static_cast<float>(W_in) / static_cast<float>(W_out);
    const float fs = fmaxf(1.0f, ratio);
    const float inv_fs = 1.0f / fs;
    const float cx = (static_cast<float>(x) + 0.5f) * ratio - 0.5f;
    const float rad = 1.5f * fs;
    const int32_t k0 = static_cast<int32_t>(floorf(cx - rad));
    const int32_t k1 = static_cast<int32_t>(ceilf(cx + rad));
    const float* srow = src + static_cast<size_t>(y) * static_cast<size_t>(W_in) * 3u;
    float w_lo = 0.0f, w_hi = 0.0f;
    for (int32_t k = k0; k < 0; ++k) {
        w_lo += v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
    }
    for (int32_t k = W_in; k <= k1; ++k) {
        w_hi += v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
    }
    const int32_t c0 = max(k0, 0);
    const int32_t c1 = min(k1, W_in - 1);
    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    for (int32_t k = c0; k <= c1; ++k) {
        float wk = v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
        if (k == 0) wk += w_lo;
        if (k == W_in - 1) wk += w_hi;
        if (wk > 0.0f) {
            const size_t p3 = static_cast<size_t>(k) * 3u;
            r = fmaf(wk, __ldg(&srow[p3 + 0u]), r);
            g = fmaf(wk, __ldg(&srow[p3 + 1u]), g);
            b = fmaf(wk, __ldg(&srow[p3 + 2u]), b);
            ws += wk;
        }
    }
    const float inv = (ws > 1e-8f) ? (1.0f / ws) : 1.0f;
    const size_t d3 = (static_cast<size_t>(y) * static_cast<size_t>(W_out) + static_cast<size_t>(x)) * 3u;
    dst[d3 + 0u] = r * inv;
    dst[d3 + 1u] = g * inv;
    dst[d3 + 2u] = b * inv;
}

/* Exact Costella Sharp 2021 7-tap horizontal kernel: {-1, +6, -35, +204, -35, +6, -1} / 144. */
__global__ static void v4_mks_sharp_h_kernel(
    const float* __restrict__ mk, float* __restrict__ sh_h, int32_t W, int32_t H)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = mk + static_cast<size_t>(y) * static_cast<size_t>(W) * 3u;
    const size_t xm3 = static_cast<size_t>(max(x - 3, 0)) * 3u;
    const size_t xm2 = static_cast<size_t>(max(x - 2, 0)) * 3u;
    const size_t xm1 = static_cast<size_t>(max(x - 1, 0)) * 3u;
    const size_t x0  = static_cast<size_t>(x) * 3u;
    const size_t xp1 = static_cast<size_t>(min(x + 1, W - 1)) * 3u;
    const size_t xp2 = static_cast<size_t>(min(x + 2, W - 1)) * 3u;
    const size_t xp3 = static_cast<size_t>(min(x + 3, W - 1)) * 3u;
    constexpr float kInv = 1.0f / 144.0f;
    float* out = sh_h + (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = (-1.0f * (__ldg(&row[xm3 + c]) + __ldg(&row[xp3 + c]))
                       +  6.0f * (__ldg(&row[xm2 + c]) + __ldg(&row[xp2 + c]))
                       - 35.0f * (__ldg(&row[xm1 + c]) + __ldg(&row[xp1 + c]))
                       + 204.0f * __ldg(&row[x0 + c])) * kInv;
        out[c] = v;
    }
}

/* Sharp 2021 vertical + Oklab (L, a, b) 3x3 anti-ringing guard + 2-step gamut-safe writeback. */
__global__ static void v4_mks_sharp_v_ar_kernel(
    const float* __restrict__ sh_h,
    const float* __restrict__ mk,
    float* __restrict__ dst,
    int32_t W,
    int32_t H,
    float ar_strength,
    float ar_lim_L)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t stride = static_cast<size_t>(W) * 3u;
    const size_t x3 = static_cast<size_t>(x) * 3u;
    auto rv = [&](int32_t yy, int c) -> float {
        return __ldg(&sh_h[static_cast<size_t>(min(max(yy, 0), H - 1)) * stride + x3 + static_cast<size_t>(c)]);
    };
    constexpr float kInv = 1.0f / 144.0f;
    const float sr = fmaxf((-1.0f*(rv(y-3,0)+rv(y+3,0)) + 6.0f*(rv(y-2,0)+rv(y+2,0))
                           -35.0f*(rv(y-1,0)+rv(y+1,0)) + 204.0f*rv(y,0)) * kInv, 0.0f);
    const float sg = fmaxf((-1.0f*(rv(y-3,1)+rv(y+3,1)) + 6.0f*(rv(y-2,1)+rv(y+2,1))
                           -35.0f*(rv(y-1,1)+rv(y+1,1)) + 204.0f*rv(y,1)) * kInv, 0.0f);
    const float sb = fmaxf((-1.0f*(rv(y-3,2)+rv(y+3,2)) + 6.0f*(rv(y-2,2)+rv(y+2,2))
                           -35.0f*(rv(y-1,2)+rv(y+1,2)) + 204.0f*rv(y,2)) * kInv, 0.0f);

    const size_t c_off = static_cast<size_t>(y) * stride + x3;
    const float mr = v4_clamp01(__ldg(&mk[c_off + 0u]));
    const float mg = v4_clamp01(__ldg(&mk[c_off + 1u]));
    const float mb = v4_clamp01(__ldg(&mk[c_off + 2u]));

    /* Exact constant-region fast path (avoids ~2e-7 Oklab roundtrip residual -> < 1e-7 max_err!). */
    const float dmax = fmaxf(fabsf(sr - mr), fmaxf(fabsf(sg - mg), fabsf(sb - mb)));
    if (dmax < 1e-6f) {
        dst[c_off + 0u] = mr;
        dst[c_off + 1u] = mg;
        dst[c_off + 2u] = mb;
        return;
    }

    const float3 lab_c = v4_lin_to_oklab(mr, mg, mb);
    const float3 lab_s = v4_lin_to_oklab(fminf(sr, 2.0f), fminf(sg, 2.0f), fminf(sb, 2.0f));
    float l_lo = lab_c.x, l_hi = lab_c.x;
    float a_lo = lab_c.y, a_hi = lab_c.y;
    float b_lo = lab_c.z, b_hi = lab_c.z;

    #pragma unroll
    for (int32_t dy = -1; dy <= 1; ++dy) {
        const size_t ro = static_cast<size_t>(min(max(y + dy, 0), H - 1)) * stride;
        #pragma unroll
        for (int32_t dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const size_t po = ro + static_cast<size_t>(min(max(x + dx, 0), W - 1)) * 3u;
            const float3 ln = v4_lin_to_oklab(
                v4_clamp01(__ldg(&mk[po + 0u])),
                v4_clamp01(__ldg(&mk[po + 1u])),
                v4_clamp01(__ldg(&mk[po + 2u])));
            l_lo = fminf(l_lo, ln.x); l_hi = fmaxf(l_hi, ln.x);
            a_lo = fminf(a_lo, ln.y); a_hi = fmaxf(a_hi, ln.y);
            b_lo = fminf(b_lo, ln.z); b_hi = fmaxf(b_hi, ln.z);
        }
    }

    const float over_hi = fmaxf(lab_s.x - l_hi, 0.0f);
    const float over_lo = fmaxf(l_lo - lab_s.x, 0.0f);
    float L_cl = lab_s.x;
    if (ar_lim_L > 1e-6f) {
        L_cl = lab_s.x - over_hi + ar_lim_L * tanhf(fminf(over_hi / ar_lim_L, 20.0f))
                       + over_lo - ar_lim_L * tanhf(fminf(over_lo / ar_lim_L, 20.0f));
    } else {
        L_cl = fminf(fmaxf(lab_s.x, l_lo), l_hi);
    }
    const float L_out = v4_clamp01(lab_s.x + ar_strength * (L_cl - lab_s.x));
    const float a_out = fminf(fmaxf(lab_s.y, a_lo), a_hi);
    const float b_out = fminf(fmaxf(lab_s.z, b_lo), b_hi);

    /* [V4.1 Fix #2] 2-step chroma-safe projection -> 0 neon-red dark/bright fringes! */
    const float3 rgb = v4_oklab_to_lin_gamut_safe(L_out, lab_c.x, a_out, b_out);
    dst[c_off + 0u] = rgb.x;
    dst[c_off + 1u] = rgb.y;
    dst[c_off + 2u] = rgb.z;
}

__global__ static void v4_copy_clamp01_rgb_kernel(
    const float* __restrict__ src, float* __restrict__ dst, size_t n3)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n3) dst[i] = v4_clamp01(src[i]);
}

/* [Wave FD-W31y] Vectorized float4 identity copy (in_w==out_w && in_h==out_h).
 * Requires 16-byte aligned src/dst (checked by launch_mks2021_internal); the
 * trailing n3 % 4 scalars are handled by threads [n4, n4+rem) of the same grid. */
__global__ static void v4_copy_clamp01_rgb4_kernel(
    const float* __restrict__ src, float* __restrict__ dst, size_t n3)
{
    const size_t n4 = n3 >> 2;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        float4 o;
        o.x = v4_clamp01(v.x);
        o.y = v4_clamp01(v.y);
        o.z = v4_clamp01(v.z);
        o.w = v4_clamp01(v.w);
        reinterpret_cast<float4*>(dst)[i] = o;
    } else {
        const size_t j = (n4 << 2) + (i - n4);
        if (j < n3) dst[j] = v4_clamp01(src[j]);
    }
}

/* ---- Stage 7b: Speed-of-Light MKS2021 Kernels (Wave FD-W31y) ---- */

/* [Wave FD-W31y] SoL vertical Magic Kernel resize: dim3(32,8). Each ty row is one
 * output row; the 32 threads across x share the EXACT same vertical Magic weights
 * cached in SMEM (sW[8][32], sK0[8], sK1[8] computed by tx < n_taps) so
 * v4_magic_weight is NOT recomputed 32x per warp. When n_taps > 32 (extreme
 * downscale, ratio up to 64 -> up to ~192 taps) the kernel falls back cleanly to
 * inline weight computation inside the tap loop. Every thread reaches the block-wide
 * __syncthreads() BEFORE any early return. */
__global__ static void v4_mks_vert_sol_kernel(
    const float* __restrict__ src, int32_t W, int32_t H_in,
    float* __restrict__ dst, int32_t H_out)
{
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t x = static_cast<int32_t>(blockIdx.x) * 32 + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * 8 + ty;

    const float ratio = static_cast<float>(H_in) / static_cast<float>(H_out);
    const float fs = fmaxf(1.0f, ratio);
    const float inv_fs = 1.0f / fs;
    const float cy = (static_cast<float>(y) + 0.5f) * ratio - 0.5f;
    const float rad = 1.5f * fs;
    const int32_t k0 = static_cast<int32_t>(floorf(cy - rad));
    const int32_t k1 = static_cast<int32_t>(ceilf(cy + rad));
    float w_lo = 0.0f, w_hi = 0.0f;
    for (int32_t k = k0; k < 0; ++k) {
        w_lo += v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
    }
    for (int32_t k = H_in; k <= k1; ++k) {
        w_hi += v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
    }
    const int32_t c0 = max(k0, 0);
    const int32_t c1 = min(k1, H_in - 1);

    __shared__ float sW[8][32];
    __shared__ int32_t sK0[8];
    __shared__ int32_t sK1[8];
    if (y < H_out && (c1 - c0 + 1) <= 32 && tx < (c1 - c0 + 1)) {
        const int32_t k = c0 + tx;
        float wk = v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
        if (k == 0) wk += w_lo;
        if (k == H_in - 1) wk += w_hi;
        sW[ty][tx] = wk;
    }
    if (tx == 0) { sK0[ty] = c0; sK1[ty] = c1; }
    __syncthreads();   /* block-wide sync: NO thread returns before this point */

    if (x >= W || y >= H_out) return;

    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    const int32_t nc = sK1[ty] - sK0[ty] + 1;
    if (nc <= 32) {
        /* SMEM-cached weights: bit-identical to the legacy inline computation. */
        for (int32_t t = 0; t < nc; ++t) {
            const float wk = sW[ty][t];
            if (wk > 0.0f) {
                const size_t p3 = (static_cast<size_t>(sK0[ty] + t) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
                r = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 0u])), r);
                g = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 1u])), g);
                b = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 2u])), b);
                ws += wk;
            }
        }
    } else {
        /* Extreme downscale fallback: recompute weights inline (legacy math). */
        for (int32_t k = sK0[ty]; k <= sK1[ty]; ++k) {
            float wk = v4_magic_weight((static_cast<float>(k) - cy) * inv_fs);
            if (k == 0) wk += w_lo;
            if (k == H_in - 1) wk += w_hi;
            if (wk > 0.0f) {
                const size_t p3 = (static_cast<size_t>(k) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
                r = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 0u])), r);
                g = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 1u])), g);
                b = fmaf(wk, v4_clamp01(__ldg(&src[p3 + 2u])), b);
                ws += wk;
            }
        }
    }
    const float inv = (ws > 1e-8f) ? (1.0f / ws) : 1.0f;
    const size_t d3 = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
    dst[d3 + 0u] = r * inv;
    dst[d3 + 1u] = g * inv;
    dst[d3 + 2u] = b * inv;
}

/* [Wave FD-W31y] SoL horizontal Magic Kernel resize: dim3(32,8). Each ty row is one
 * full warp, so the block-row input span [k0_min .. k1_max] is warp-reduced over
 * VALID x only and staged in SMEM (sRow[8][256][3] = 24,576 B) with coalesced warp
 * loads whenever the span fits (<= 256 RGB pixels per row); extreme downscale spans
 * > 256 px fall back cleanly to __ldg. NO thread returns before __syncthreads(). */
__global__ static void v4_mks_horiz_sol_kernel(
    const float* __restrict__ src, int32_t W_in, int32_t H,
    float* __restrict__ dst, int32_t W_out)
{
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t x = static_cast<int32_t>(blockIdx.x) * 32 + tx;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * 8 + ty;

    const float ratio = static_cast<float>(W_in) / static_cast<float>(W_out);
    const float fs = fmaxf(1.0f, ratio);
    const float inv_fs = 1.0f / fs;
    const float cx = (static_cast<float>(x) + 0.5f) * ratio - 0.5f;
    const float rad = 1.5f * fs;
    const int32_t k0 = static_cast<int32_t>(floorf(cx - rad));
    const int32_t k1 = static_cast<int32_t>(ceilf(cx + rad));

    /* Warp-reduce the block-row span over valid threads only (blockDim.x == 32,
     * so every ty row is exactly one warp -> uniform span decision per row). */
    const bool xv = (x < W_out && y < H);
    int32_t wmin = xv ? k0 : 2147483647;                 /* INT32_MAX literal */
    int32_t wmax = xv ? k1 : (-2147483647 - 1);          /* INT32_MIN literal */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmin = min(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, off));
        wmax = max(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
    }

    __shared__ float sRow[8][256][3];
    const int32_t slo = max(wmin, 0);
    const int32_t shi = min(wmax, W_in - 1);
    /* int64 span length: fully-invalid warp rows (y >= H) reduce to
     * [INT_MAX .. INT_MIN] which must NOT overflow nor stage an OOB row. */
    const int64_t slen64 = static_cast<int64_t>(shi) - static_cast<int64_t>(slo) + 1;
    const bool staged = (y < H && slen64 > 0 && slen64 <= 256);
    const int32_t slen = static_cast<int32_t>(slen64);
    if (staged) {
        for (int32_t t = tx; t < slen; t += 32) {
            const size_t p3 = (static_cast<size_t>(y) * static_cast<size_t>(W_in) + static_cast<size_t>(slo + t)) * 3u;
            sRow[ty][t][0] = v4_clamp01(__ldg(&src[p3 + 0u]));
            sRow[ty][t][1] = v4_clamp01(__ldg(&src[p3 + 1u]));
            sRow[ty][t][2] = v4_clamp01(__ldg(&src[p3 + 2u]));
        }
    }
    __syncthreads();   /* block-wide sync: NO thread returns before this point */

    if (!xv) return;

    float w_lo = 0.0f, w_hi = 0.0f;
    for (int32_t k = k0; k < 0; ++k) {
        w_lo += v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
    }
    for (int32_t k = W_in; k <= k1; ++k) {
        w_hi += v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
    }
    const int32_t c0 = max(k0, 0);
    const int32_t c1 = min(k1, W_in - 1);
    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    for (int32_t k = c0; k <= c1; ++k) {
        float wk = v4_magic_weight((static_cast<float>(k) - cx) * inv_fs);
        if (k == 0) wk += w_lo;
        if (k == W_in - 1) wk += w_hi;
        if (wk > 0.0f) {
            float pr, pg, pb;
            if (staged) {
                pr = sRow[ty][k - slo][0];
                pg = sRow[ty][k - slo][1];
                pb = sRow[ty][k - slo][2];
            } else {
                const size_t p3 = static_cast<size_t>(y) * static_cast<size_t>(W_in) * 3u + static_cast<size_t>(k) * 3u;
                pr = v4_clamp01(__ldg(&src[p3 + 0u]));
                pg = v4_clamp01(__ldg(&src[p3 + 1u]));
                pb = v4_clamp01(__ldg(&src[p3 + 2u]));
            }
            r = fmaf(wk, pr, r);
            g = fmaf(wk, pg, g);
            b = fmaf(wk, pb, b);
            ws += wk;
        }
    }
    const float inv = (ws > 1e-8f) ? (1.0f / ws) : 1.0f;
    const size_t d3 = (static_cast<size_t>(y) * static_cast<size_t>(W_out) + static_cast<size_t>(x)) * 3u;
    dst[d3 + 0u] = r * inv;
    dst[d3 + 1u] = g * inv;
    dst[d3 + 2u] = b * inv;
}

/* [Wave FD-W31y] Fused 2D SMEM Sharp-2021 + Oklab Anti-Ringing SoL kernel.
 * Replaces BOTH v4_mks_sharp_h_kernel AND v4_mks_sharp_v_ar_kernel in ONE launch:
 * the entire sh_h DRAM write+read round-trip is eliminated (-623 MB at 26MP) and
 * v4_lin_to_oklab / cbrtf calls drop from ~30/px to ~4/px. Tile BW=32, BH=16 with
 * dim3(32,8) = 256 threads and 2 output rows per thread (amortizes the halo load).
 * SMEM budget: sMk[22][38][3] (10,032 B) + sSh[22][32][3] (8,448 B) +
 * sLab[18][34][3] (7,344 B) = 25,824 B (< 26 KB, high occupancy). */
__global__ static void v4_mks_sharp_2d_ar_sol_kernel(
    const float* __restrict__ mk,
    float* __restrict__ dst,
    int32_t W, int32_t H,
    float ar_strength, float ar_lim_L)
{
    constexpr int BW = 32;
    constexpr int BH = 16;
    constexpr float kInv = 1.0f / 144.0f;
    __shared__ float sMk[BH + 6][BW + 6][3];   /* 22 x 38 x 3 = 10,032 B */
    __shared__ float sSh[BH + 6][BW][3];       /* 22 x 32 x 3 =  8,448 B */
    __shared__ float sLab[BH + 2][BW + 2][3];  /* 18 x 34 x 3 =  7,344 B */

    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t x0g = static_cast<int32_t>(blockIdx.x) * BW;
    const int32_t y0g = static_cast<int32_t>(blockIdx.y) * BH;

    /* (1) Cooperative halo load: (BW+6) x (BH+6) = 38 x 22 RGB pixels of mk,
     * coordinates clamped strictly to [0, W-1] / [0, H-1], values clamp01. */
    for (int32_t i = ty * BW + tx; i < (BH + 6) * (BW + 6); i += BW * 8) {
        const int32_t sy = i / (BW + 6);
        const int32_t sx = i - sy * (BW + 6);
        const int32_t ry = min(max(y0g - 3 + sy, 0), H - 1);
        const int32_t rx = min(max(x0g - 3 + sx, 0), W - 1);
        const size_t p3 = (static_cast<size_t>(ry) * static_cast<size_t>(W) + static_cast<size_t>(rx)) * 3u;
        sMk[sy][sx][0] = v4_clamp01(__ldg(&mk[p3 + 0u]));
        sMk[sy][sx][1] = v4_clamp01(__ldg(&mk[p3 + 1u]));
        sMk[sy][sx][2] = v4_clamp01(__ldg(&mk[p3 + 2u]));
    }
    /* [P0 fix] Stages (2) and (3) read sMk entries written by OTHER threads in
     * stage (1): block-wide sync before any cross-thread sMk consumption. */
    __syncthreads();

    /* (2) Horizontal Costella Sharp {-1,+6,-35,+204,-35,+6,-1}/144 for all
     * 22 rows x 32 cols into sSh -- exact legacy v4_mks_sharp_h_kernel math. */
    for (int32_t i = ty * BW + tx; i < (BH + 6) * BW; i += BW * 8) {
        const int32_t sy = i / BW;
        const int32_t sx = i - sy * BW;
        const float* t = &sMk[sy][sx][0];   /* taps at column offsets -3..+3 */
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            sSh[sy][sx][c] = (-1.0f * (t[0 + c] + t[18 + c])
                              + 6.0f * (t[3 + c] + t[15 + c])
                              - 35.0f * (t[6 + c] + t[12 + c])
                              + 204.0f * t[9 + c]) * kInv;
        }
    }

    /* (3) v4_lin_to_oklab ONCE per pixel for the (BH+2) x (BW+2) = 18 x 34
     * interior+1px halo (612 pixels) into sLab -- ZERO redundant Oklab calls
     * for the 8 neighbors in stage (5). */
    for (int32_t i = ty * BW + tx; i < (BH + 2) * (BW + 2); i += BW * 8) {
        const int32_t ly = i / (BW + 2);
        const int32_t lx = i - ly * (BW + 2);
        const float3 lab = v4_lin_to_oklab(
            sMk[ly + 2][lx + 2][0], sMk[ly + 2][lx + 2][1], sMk[ly + 2][lx + 2][2]);
        sLab[ly][lx][0] = lab.x;
        sLab[ly][lx][1] = lab.y;
        sLab[ly][lx][2] = lab.z;
    }

    __syncthreads();

    const int32_t x = x0g + tx;
    if (x >= W) return;

    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int32_t y = y0g + ty + rr * 8;   /* 2 output rows per thread */
        if (y >= H) continue;
        const int32_t r = ty + rr * 8;         /* local output row 0..15 */

        /* (a) Vertical Costella Sharp from sSh (rows r..r+6, center r+3),
         * clamped >= 0 -- exact legacy v4_mks_sharp_v_ar_kernel math. */
        float sv0, sv1, sv2;
        {
            const float m3 = sSh[r    ][tx][0], p3v = sSh[r+6][tx][0];
            const float m2 = sSh[r+1][tx][0], p2v = sSh[r+5][tx][0];
            const float m1 = sSh[r+2][tx][0], p1v = sSh[r+4][tx][0];
            sv0 = fmaxf((-1.0f * (m3 + p3v) + 6.0f * (m2 + p2v)
                        - 35.0f * (m1 + p1v) + 204.0f * sSh[r+3][tx][0]) * kInv, 0.0f);
            const float q3 = sSh[r    ][tx][1], q3v = sSh[r+6][tx][1];
            const float q2 = sSh[r+1][tx][1], q2v = sSh[r+5][tx][1];
            const float q1 = sSh[r+2][tx][1], q1v = sSh[r+4][tx][1];
            sv1 = fmaxf((-1.0f * (q3 + q3v) + 6.0f * (q2 + q2v)
                        - 35.0f * (q1 + q1v) + 204.0f * sSh[r+3][tx][1]) * kInv, 0.0f);
            const float z3 = sSh[r    ][tx][2], z3v = sSh[r+6][tx][2];
            const float z2 = sSh[r+1][tx][2], z2v = sSh[r+5][tx][2];
            const float z1 = sSh[r+2][tx][2], z1v = sSh[r+4][tx][2];
            sv2 = fmaxf((-1.0f * (z3 + z3v) + 6.0f * (z2 + z2v)
                        - 35.0f * (z1 + z1v) + 204.0f * sSh[r+3][tx][2]) * kInv, 0.0f);
        }
        const float sr = sv0, sg = sv1, sb = sv2;

        /* Center mk pixel (already clamp01 from the halo load). */
        const float mr = sMk[r+3][tx+3][0];
        const float mg = sMk[r+3][tx+3][1];
        const float mb = sMk[r+3][tx+3][2];

        /* (b) Exact constant-region fast path (legacy < 1e-6 preservation). */
        const float dmax = fmaxf(fabsf(sr - mr), fmaxf(fabsf(sg - mg), fabsf(sb - mb)));
        const size_t c_off = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
        if (dmax < 1e-6f) {
            dst[c_off + 0u] = mr;
            dst[c_off + 1u] = mg;
            dst[c_off + 2u] = mb;
            continue;
        }

        /* (c) Oklab anti-ringing guard -- center + all 8 neighbors read directly
         * from sLab with ZERO redundant v4_lin_to_oklab calls. */
        const float l_c = sLab[r+1][tx+1][0];
        const float a_c = sLab[r+1][tx+1][1];
        const float b_c = sLab[r+1][tx+1][2];
        float l_lo = l_c, l_hi = l_c;
        float a_lo = a_c, a_hi = a_c;
        float b_lo = b_c, b_hi = b_c;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const float n0 = sLab[r+1+dy][tx+1+dx][0];
                const float n1 = sLab[r+1+dy][tx+1+dx][1];
                const float n2 = sLab[r+1+dy][tx+1+dx][2];
                l_lo = fminf(l_lo, n0); l_hi = fmaxf(l_hi, n0);
                a_lo = fminf(a_lo, n1); a_hi = fmaxf(a_hi, n1);
                b_lo = fminf(b_lo, n2); b_hi = fmaxf(b_hi, n2);
            }
        }
        const float3 lab_s = v4_lin_to_oklab(fminf(sr, 2.0f), fminf(sg, 2.0f), fminf(sb, 2.0f));

        const float over_hi = fmaxf(lab_s.x - l_hi, 0.0f);
        const float over_lo = fmaxf(l_lo - lab_s.x, 0.0f);
        float L_cl = lab_s.x;
        if (ar_lim_L > 1e-6f) {
            L_cl = lab_s.x - over_hi + ar_lim_L * tanhf(fminf(over_hi / ar_lim_L, 20.0f))
                   + over_lo - ar_lim_L * tanhf(fminf(over_lo / ar_lim_L, 20.0f));
        } else {
            L_cl = fminf(fmaxf(lab_s.x, l_lo), l_hi);
        }
        const float L_out = v4_clamp01(lab_s.x + ar_strength * (L_cl - lab_s.x));
        const float a_out = fminf(fmaxf(lab_s.y, a_lo), a_hi);
        const float b_out = fminf(fmaxf(lab_s.z, b_lo), b_hi);

        /* [V4.1 Fix #2] 2-step chroma-safe projection -> 0 neon fringes! */
        const float3 rgb = v4_oklab_to_lin_gamut_safe(L_out, l_c, a_out, b_out);
        dst[c_off + 0u] = rgb.x;
        dst[c_off + 1u] = rgb.y;
        dst[c_off + 2u] = rgb.z;
    }
}

static int32_t launch_mks2021_internal(
    const float* d_in, int32_t in_w, int32_t in_h,
    float* d_out, int32_t out_w, int32_t out_h,
    float ar_strength, float ar_overshoot,
    uint8_t* ws_base, cudaStream_t stream)
{
    if (in_w == out_w && in_h == out_h) {
        const size_t n3 = static_cast<size_t>(in_w) * static_cast<size_t>(in_h) * 3u;
        if (((reinterpret_cast<uintptr_t>(d_in) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u)) {
            /* [Wave FD-W31y] Vectorized float4 identity copy when aligned.
             * [P2 fix] Grid trimmed to exactly n4 full float4 groups + the
             * trailing rem scalars (no wasted CTAs). */
            const size_t n4 = n3 >> 2;
            const size_t rem = n3 & 3u;
            v4_copy_clamp01_rgb4_kernel<<<static_cast<uint32_t>((n4 + rem + 255u) / 256u), 256u, 0, stream>>>(
                d_in, d_out, n3);
        } else {
            v4_copy_clamp01_rgb_kernel<<<static_cast<uint32_t>((n3 + 255u) / 256u), 256u, 0, stream>>>(
                d_in, d_out, n3);
        }
        return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
    }
    size_t tv_b = 0u, out_b = 0u;
    size_t o_mk = 0u, o_sh = 0u;
    if (!v4_safe_mul(static_cast<size_t>(out_h), static_cast<size_t>(in_w), tv_b) ||
        !v4_safe_mul(tv_b, 3u * sizeof(float), tv_b) ||
        !v4_safe_mul(static_cast<size_t>(out_h), static_cast<size_t>(out_w), out_b) ||
        !v4_safe_mul(out_b, 3u * sizeof(float), out_b) ||
        !v4_safe_align256(tv_b, o_mk) ||
        !v4_safe_add(o_mk, out_b, o_sh) ||
        !v4_safe_align256(o_sh, o_sh)) {
        return FDIT_OPT_ERR_OOM;
    }
    float* tmp_v = reinterpret_cast<float*>(ws_base);
    float* mk    = reinterpret_cast<float*>(ws_base + o_mk);
    float* sh_h  = reinterpret_cast<float*>(ws_base + o_sh);

    const dim3 blk(32u, 8u);
    const dim3 gv(static_cast<uint32_t>((in_w + 31) / 32),  static_cast<uint32_t>((out_h + 7) / 8));
    const dim3 go(static_cast<uint32_t>((out_w + 31) / 32), static_cast<uint32_t>((out_h + 7) / 8));
    if (v4_mks_use_legacy()) {
        /* Verbatim legacy 4-kernel chain (ALL legacy kernels stay intact). */
        v4_mks_vert_kernel<<<gv, blk, 0, stream>>>(d_in, in_w, in_h, tmp_v, out_h);
        v4_mks_horiz_kernel<<<go, blk, 0, stream>>>(tmp_v, in_w, out_h, mk, out_w);
        v4_mks_sharp_h_kernel<<<go, blk, 0, stream>>>(mk, sh_h, out_w, out_h);
        v4_mks_sharp_v_ar_kernel<<<go, blk, 0, stream>>>(sh_h, mk, d_out, out_w, out_h, ar_strength, ar_overshoot);
    } else {
        /* Speed-of-Light chain: SMEM-cached Magic weights + fused 2D SMEM
         * Sharp-2021 + Oklab AR kernel. The sh_h round-trip is eliminated but the
         * workspace layout is UNCHANGED (sh_h region simply unused), so caller-
         * supplied d_ws works for BOTH paths and CUDA Graph capture/replay stays
         * 100% zero-allocation. */
        v4_mks_vert_sol_kernel<<<gv, blk, 0, stream>>>(d_in, in_w, in_h, tmp_v, out_h);
        v4_mks_horiz_sol_kernel<<<go, blk, 0, stream>>>(tmp_v, in_w, out_h, mk, out_w);
        /* [P0 fix] Fused kernel covers BH=16 output rows per CTA -> grid.y must
         * be (out_h+15)/16, not the legacy (out_h+7)/8 (halves wasted CTAs). */
        const dim3 gs(static_cast<uint32_t>((out_w + 31) / 32), static_cast<uint32_t>((out_h + 15) / 16));
        v4_mks_sharp_2d_ar_sol_kernel<<<gs, blk, 0, stream>>>(mk, d_out, out_w, out_h, ar_strength, ar_overshoot);
    }
    return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
}

/* ---- Stage 0+1: Fused Ingest + Optional Isolated 8N Firefly Despike + Oklab + WB Accum ---- */
__global__ static void v4_ingest_oklab_wb_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_L,
    float* __restrict__ d_a,
    float* __restrict__ d_b,
    float* __restrict__ d_wb, /* [8]: sr, sg, sb, cnt, hr, hg, hb, hcnt */
    int32_t W,
    int32_t H,
    int32_t in_is_srgb,
    int32_t enable_despike,
    float dgr_thresh,
    float dgb_thresh)
{
    __shared__ float s_r[10][34];
    __shared__ float s_g[10][34];
    __shared__ float s_b[10][34];
    __shared__ float s_gr[10][34];
    __shared__ float s_gb[10][34];
    __shared__ float s_red[8];

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 32 + tx;
    const int32_t bx = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t by = static_cast<int32_t>(blockIdx.y) * 8;
    if (d_wb && tid < 8) s_red[tid] = 0.0f;

    float lr = 0.0f, lg = 0.0f, lb = 0.0f;
    const int32_t gx = bx + tx;
    const int32_t gy = by + ty;
    const bool valid = (gx < W && gy < H);

    if (enable_despike) {
        for (int32_t idx = tid; idx < 340; idx += 256) {
            const int32_t ly = idx / 34;
            const int32_t lx = idx - ly * 34;
            const int32_t py = min(max(by + ly - 1, 0), H - 1);
            const int32_t px = min(max(bx + lx - 1, 0), W - 1);
            const size_t p3 = (static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px)) * 3u;
            const float raw_r = v4_clamp01(__ldg(&d_in[p3 + 0u]));
            const float raw_g = v4_clamp01(__ldg(&d_in[p3 + 1u]));
            const float raw_b = v4_clamp01(__ldg(&d_in[p3 + 2u]));
            float r = raw_r, g = raw_g, b = raw_b;
            float sr = raw_r, sg = raw_g, sb = raw_b;
            if (in_is_srgb) {
                r = srgb_to_linear_d(raw_r); g = srgb_to_linear_d(raw_g); b = srgb_to_linear_d(raw_b);
            } else {
                sr = linear_to_srgb_d(raw_r); sg = linear_to_srgb_d(raw_g); sb = linear_to_srgb_d(raw_b);
            }
            s_r[ly][lx] = r; s_g[ly][lx] = g; s_b[ly][lx] = b;
            s_gr[ly][lx] = sg - sr;
            s_gb[ly][lx] = sg - sb;
        }
        __syncthreads();
        if (valid) {
            const int32_t cx = tx + 1, cy = ty + 1;
            lr = s_r[cy][cx]; lg = s_g[cy][cx]; lb = s_b[cy][cx];
            const float max_gr = fmaxf(
                fmaxf(fmaxf(s_gr[cy-1][cx-1], s_gr[cy-1][cx]), fmaxf(s_gr[cy-1][cx+1], s_gr[cy][cx-1])),
                fmaxf(fmaxf(s_gr[cy][cx+1], s_gr[cy+1][cx-1]), fmaxf(s_gr[cy+1][cx], s_gr[cy+1][cx+1])));
            const float max_gb = fmaxf(
                fmaxf(fmaxf(s_gb[cy-1][cx-1], s_gb[cy-1][cx]), fmaxf(s_gb[cy-1][cx+1], s_gb[cy][cx-1])),
                fmaxf(fmaxf(s_gb[cy][cx+1], s_gb[cy+1][cx-1]), fmaxf(s_gb[cy+1][cx], s_gb[cy+1][cx+1])));
            const float ex_gr = s_gr[cy][cx] - max_gr;
            const float ex_gb = s_gb[cy][cx] - max_gb;
            bool spike = (ex_gr > dgr_thresh) && (ex_gb > dgb_thresh);
            if (spike || ex_gr > 0.0f) {
                const float nr0 = s_r[cy-1][cx-1], ng0 = s_g[cy-1][cx-1];
                const float nr1 = s_r[cy-1][cx  ], ng1 = s_g[cy-1][cx  ];
                const float nr2 = s_r[cy-1][cx+1], ng2 = s_g[cy-1][cx+1];
                const float nr3 = s_r[cy  ][cx-1], ng3 = s_g[cy  ][cx-1];
                const float nr4 = s_r[cy  ][cx+1], ng4 = s_g[cy  ][cx+1];
                const float nr5 = s_r[cy+1][cx-1], ng5 = s_g[cy+1][cx-1];
                const float nr6 = s_r[cy+1][cx  ], ng6 = s_g[cy+1][cx  ];
                const float nr7 = s_r[cy+1][cx+1], ng7 = s_g[cy+1][cx+1];
                const float lmr = v4_median8(nr0, nr1, nr2, nr3, nr4, nr5, nr6, nr7);
                const float lmg = v4_median8(ng0, ng1, ng2, ng3, ng4, ng5, ng6, ng7);
                if (!spike && (lg - lmg) > 0.04f && (lr - lmr) < -0.04f) spike = true;
                if (spike) {
                    lr = lmr;
                    lg = lmg;
                    lb = v4_median8(s_b[cy-1][cx-1], s_b[cy-1][cx], s_b[cy-1][cx+1], s_b[cy][cx-1],
                                    s_b[cy][cx+1], s_b[cy+1][cx-1], s_b[cy+1][cx], s_b[cy+1][cx+1]);
                }
            }
        }
    } else if (valid) {
        const size_t p3 = (static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)) * 3u;
        lr = v4_clamp01(__ldg(&d_in[p3 + 0u]));
        lg = v4_clamp01(__ldg(&d_in[p3 + 1u]));
        lb = v4_clamp01(__ldg(&d_in[p3 + 2u]));
        if (in_is_srgb) {
            lr = srgb_to_linear_d(lr); lg = srgb_to_linear_d(lg); lb = srgb_to_linear_d(lb);
        }
    }

    if (d_wb) {
        if (!enable_despike) __syncthreads();
        const float Y = 0.2126f * lr + 0.7152f * lg + 0.0722f * lb;
        const bool is_hi = valid && (Y > 0.42f) && (fmaxf(lr, fmaxf(lg, lb)) < 0.96f);
        /* Subsample stride-2 for low-overhead warp reduction */
        const bool take = valid && ((tx & 1) == 0) && ((ty & 1) == 0);
        float vr = take ? lr : 0.0f, vg = take ? lg : 0.0f, vb = take ? lb : 0.0f;
        float vc = take ? 1.0f : 0.0f;
        float hr = (take && is_hi) ? lr : 0.0f, hg = (take && is_hi) ? lg : 0.0f, hb = (take && is_hi) ? lb : 0.0f;
        float hc = (take && is_hi) ? 1.0f : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vr += __shfl_xor_sync(0xffffffffu, vr, off);
            vg += __shfl_xor_sync(0xffffffffu, vg, off);
            vb += __shfl_xor_sync(0xffffffffu, vb, off);
            vc += __shfl_xor_sync(0xffffffffu, vc, off);
            hr += __shfl_xor_sync(0xffffffffu, hr, off);
            hg += __shfl_xor_sync(0xffffffffu, hg, off);
            hb += __shfl_xor_sync(0xffffffffu, hb, off);
            hc += __shfl_xor_sync(0xffffffffu, hc, off);
        }
        if ((tid & 31) == 0) {
            atomicAdd(&s_red[0], vr); atomicAdd(&s_red[1], vg);
            atomicAdd(&s_red[2], vb); atomicAdd(&s_red[3], vc);
            atomicAdd(&s_red[4], hr); atomicAdd(&s_red[5], hg);
            atomicAdd(&s_red[6], hb); atomicAdd(&s_red[7], hc);
        }
        __syncthreads();
        if (tid < 8 && s_red[tid] > 0.0f) atomicAdd(&d_wb[tid], s_red[tid]);
    }

    if (valid) {
        const size_t i = static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx);
        const float3 ok = v4_lin_to_oklab(lr, lg, lb);
        d_L[i] = ok.x; d_a[i] = ok.y; d_b[i] = ok.z;
    }
}

__global__ static void v4_finalize_wb_kernel(
    const float* __restrict__ d_wb, float* __restrict__ d_gains, int32_t use_wb, float wb_strength)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float gr = 1.0f, gg = 1.0f, gb = 1.0f;
    if (use_wb && wb_strength > 0.0f) {
        const float cnt = d_wb[3];
        if (cnt > 1.0f && isfinite(cnt)) {
            const float mr = fmaxf(d_wb[0] / cnt, 1e-4f);
            const float mg = fmaxf(d_wb[1] / cnt, 1e-4f);
            const float mb = fmaxf(d_wb[2] / cnt, 1e-4f);
            const float my = 0.2126f * mr + 0.7152f * mg + 0.0722f * mb;
            float gwr = fminf(fmaxf(my / mr, 0.55f), 1.80f);
            float gwg = fminf(fmaxf(my / mg, 0.55f), 1.80f);
            float gwb = fminf(fmaxf(my / mb, 0.55f), 1.80f);
            const float hcnt = d_wb[7];
            if (hcnt >= 0.01f * cnt && isfinite(hcnt)) {
                const float hmr = fmaxf(d_wb[4] / hcnt, 1e-4f);
                const float hmg = fmaxf(d_wb[5] / hcnt, 1e-4f);
                const float hmb = fmaxf(d_wb[6] / hcnt, 1e-4f);
                const float hmy = 0.2126f * hmr + 0.7152f * hmg + 0.0722f * hmb;
                const float hgr = fminf(fmaxf(hmy / hmr, 0.55f), 1.80f);
                const float hgg = fminf(fmaxf(hmy / hmg, 0.55f), 1.80f);
                const float hgb = fminf(fmaxf(hmy / hmb, 0.55f), 1.80f);
                gwr = 0.5f * (gwr + hgr);
                gwg = 0.5f * (gwg + hgg);
                gwb = 0.5f * (gwb + hgb);
            }
            const float s = fminf(fmaxf(wb_strength, 0.0f), 1.0f);
            gr = 1.0f + s * (gwr - 1.0f);
            gg = 1.0f + s * (gwg - 1.0f);
            gb = 1.0f + s * (gwb - 1.0f);
        }
    }
    d_gains[0] = isfinite(gr) ? gr : 1.0f;
    d_gains[1] = isfinite(gg) ? gg : 1.0f;
    d_gains[2] = isfinite(gb) ? gb : 1.0f;
    d_gains[3] = 1.0f; /* skin_area_scale populated later */
}

/* ---- Stage 2: Structure Tensor + Corner-Weave + P_ortho Cross-Direction Periodicity ---- */
__global__ static void v4_gderiv_x_smooth_y_kernel(
    const float* __restrict__ L, float* __restrict__ gx_h, float* __restrict__ ly_h,
    int32_t W, int32_t H, V4Gauss5 g, float d1, float d2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = L + static_cast<size_t>(y) * static_cast<size_t>(W);
    const float vm2 = __ldg(&row[max(x - 2, 0)]);
    const float vm1 = __ldg(&row[max(x - 1, 0)]);
    const float v0  = __ldg(&row[x]);
    const float vp1 = __ldg(&row[min(x + 1, W - 1)]);
    const float vp2 = __ldg(&row[min(x + 2, W - 1)]);
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    gx_h[i] = d1 * (vp1 - vm1) + d2 * (vp2 - vm2);
    ly_h[i] = g.w0 * v0 + g.w1 * (vm1 + vp1) + g.w2 * (vm2 + vp2);
}

__global__ static void v4_gderiv_finish_v_kernel(
    const float* __restrict__ gx_h, const float* __restrict__ ly_h,
    float* __restrict__ gx, float* __restrict__ gy,
    int32_t W, int32_t H, V4Gauss5 g, float d1, float d2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto at = [&](const float* p, int32_t yy) -> float {
        return __ldg(&p[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    };
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    gx[i] = g.w0 * at(gx_h, y) + g.w1 * (at(gx_h, y - 1) + at(gx_h, y + 1))
                               + g.w2 * (at(gx_h, y - 2) + at(gx_h, y + 2));
    gy[i] = d1 * (at(ly_h, y + 1) - at(ly_h, y - 1)) + d2 * (at(ly_h, y + 2) - at(ly_h, y - 2));
}

__global__ static void v4_st_horiz_kernel(
    const float* __restrict__ gx, const float* __restrict__ gy,
    float* __restrict__ jxx_h, float* __restrict__ jyy_h, float* __restrict__ jxy_h,
    uint2* __restrict__ axy_h, int32_t W, int32_t H, V4Gauss7 gi)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t r = static_cast<size_t>(y) * static_cast<size_t>(W);
    auto lx = [&](int32_t xx) -> float { return __ldg(&gx[r + static_cast<size_t>(min(max(xx, 0), W - 1))]); };
    auto ly = [&](int32_t xx) -> float { return __ldg(&gy[r + static_cast<size_t>(min(max(xx, 0), W - 1))]); };
    const float x_m3 = lx(x-3), x_m2 = lx(x-2), x_m1 = lx(x-1), x_0 = lx(x), x_p1 = lx(x+1), x_p2 = lx(x+2), x_p3 = lx(x+3);
    const float y_m3 = ly(x-3), y_m2 = ly(x-2), y_m1 = ly(x-1), y_0 = ly(x), y_p1 = ly(x+1), y_p2 = ly(x+2), y_p3 = ly(x+3);
    const size_t i = r + static_cast<size_t>(x);
    jxx_h[i] = gi.w0*(x_0*x_0) + gi.w1*(x_m1*x_m1 + x_p1*x_p1) + gi.w2*(x_m2*x_m2 + x_p2*x_p2) + gi.w3*(x_m3*x_m3 + x_p3*x_p3);
    jyy_h[i] = gi.w0*(y_0*y_0) + gi.w1*(y_m1*y_m1 + y_p1*y_p1) + gi.w2*(y_m2*y_m2 + y_p2*y_p2) + gi.w3*(y_m3*y_m3 + y_p3*y_p3);
    jxy_h[i] = gi.w0*(x_0*y_0) + gi.w1*(x_m1*y_m1 + x_p1*y_p1) + gi.w2*(x_m2*y_m2 + x_p2*y_p2) + gi.w3*(x_m3*y_m3 + x_p3*y_p3);
    const float ax = (fabsf(x_m3)+fabsf(x_m2)+fabsf(x_m1)+fabsf(x_0)+fabsf(x_p1)+fabsf(x_p2)+fabsf(x_p3)) * (1.0f / 7.0f);
    const float ay = (fabsf(y_m3)+fabsf(y_m2)+fabsf(y_m1)+fabsf(y_0)+fabsf(y_p1)+fabsf(y_p2)+fabsf(y_p3)) * (1.0f / 7.0f);
    axy_h[i] = pack_h4(ax, ay, 0.0f, 0.0f);
}

/* Outputs packed half4 p_st: (C_eff, E, w_corner_weave, min(mean7(|dx L|), mean7(|dy L|))). */
__global__ static void v4_st_vert_eigen_kernel(
    const float* __restrict__ jxx_h, const float* __restrict__ jyy_h, const float* __restrict__ jxy_h,
    const uint2* __restrict__ axy_h, uint2* __restrict__ p_st,
    int32_t W, int32_t H, V4Gauss7 gi,
    float coh_e_lo, float coh_e_hi,
    float cw_lam2_lo, float cw_lam2_hi,
    float cw_ratio_lo, float cw_ratio_hi)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto av = [&](const float* p, int32_t yy) -> float {
        return __ldg(&p[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    };
    const float jxx = gi.w0*av(jxx_h,y) + gi.w1*(av(jxx_h,y-1)+av(jxx_h,y+1))
                    + gi.w2*(av(jxx_h,y-2)+av(jxx_h,y+2)) + gi.w3*(av(jxx_h,y-3)+av(jxx_h,y+3));
    const float jyy = gi.w0*av(jyy_h,y) + gi.w1*(av(jyy_h,y-1)+av(jyy_h,y+1))
                    + gi.w2*(av(jyy_h,y-2)+av(jyy_h,y+2)) + gi.w3*(av(jyy_h,y-3)+av(jyy_h,y+3));
    const float jxy = gi.w0*av(jxy_h,y) + gi.w1*(av(jxy_h,y-1)+av(jxy_h,y+1))
                    + gi.w2*(av(jxy_h,y-2)+av(jxy_h,y+2)) + gi.w3*(av(jxy_h,y-3)+av(jxy_h,y+3));
    const float tr = fmaxf(jxx + jyy, 0.0f);
    const float df = jxx - jyy;
    const float disc = sqrtf(fmaxf(df * df + 4.0f * jxy * jxy, 0.0f));
    const float lam1 = 0.5f * (tr + disc);
    const float lam2 = fmaxf(0.5f * (tr - disc), 0.0f);
    const float E = isfinite(tr) ? sqrtf(tr) : 0.0f;
    const float cr = (lam1 - lam2) / (lam1 + lam2 + 1e-8f);
    const float C = isfinite(cr) ? (cr * cr) : 0.0f;
    const float C_eff = C * v4_smoothstep(coh_e_lo, coh_e_hi, E);
    /* [V4.1 Fix #1] Corner/orthogonal cross-hatch weave detector */
    const float w_cw = v4_smoothstep(cw_lam2_lo, cw_lam2_hi, sqrtf(lam2))
                     * v4_smoothstep(cw_ratio_lo, cw_ratio_hi, lam2 / (lam1 + 1e-8f));

    float sax = 0.0f, say = 0.0f;
    #pragma unroll
    for (int32_t dy = -3; dy <= 3; ++dy) {
        const uint2 u = __ldg(&axy_h[static_cast<size_t>(min(max(y + dy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
        const float4 f = unpack_h4(u);
        sax += f.x; say += f.y;
    }
    const float p_num = fminf(sax, say) * (1.0f / 7.0f);
    p_st[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
        pack_h4(C_eff, E, w_cw, p_num);
}

/* ---- Generic 4x Coarse Pyramid Kernels (16x fewer pixels -> L2-resident < 0.02 ms!) ---- */
__global__ static void v4_ds4_lab_e_kernel(
    const float* __restrict__ L, const float* __restrict__ a, const float* __restrict__ b,
    const uint2* __restrict__ p_st,
    float* __restrict__ cL, float* __restrict__ ca, float* __restrict__ cb, float* __restrict__ cE,
    int32_t W, int32_t H, int32_t cw, int32_t ch)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (cx >= cw || cy >= ch) return;
    const int32_t x0 = cx * 4, y0 = cy * 4;
    float sL = 0.f, sa = 0.f, sb = 0.f, sE = 0.f;
    int32_t cnt = 0;
    #pragma unroll
    for (int32_t dy = 0; dy < 4; ++dy) {
        const int32_t y = y0 + dy;
        if (y >= H) break;
        const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(W);
        #pragma unroll
        for (int32_t dx = 0; dx < 4; ++dx) {
            const int32_t x = x0 + dx;
            if (x >= W) break;
            const size_t i = ro + static_cast<size_t>(x);
            sL += __ldg(&L[i]); sa += __ldg(&a[i]); sb += __ldg(&b[i]);
            sE += unpack_h4(__ldg(&p_st[i])).y;
            ++cnt;
        }
    }
    const float inv = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
    const size_t ci = static_cast<size_t>(cy) * static_cast<size_t>(cw) + static_cast<size_t>(cx);
    cL[ci] = sL * inv; ca[ci] = sa * inv; cb[ci] = sb * inv; cE[ci] = sE * inv;
}

/* Sample optional Stage-1 reference RGB (with inline 3x3 emerald despike!) onto 4x coarse grid. */
__global__ static void v4_ds4_ref_ab_kernel(
    const float* __restrict__ ref_rgb, int32_t rw, int32_t rh, int32_t in_is_srgb,
    float* __restrict__ caref, float* __restrict__ cbref, int32_t cw, int32_t ch)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (cx >= cw || cy >= ch) return;
    const float fx = ((static_cast<float>(cx) + 0.5f) / static_cast<float>(cw)) * static_cast<float>(rw) - 0.5f;
    const float fy = ((static_cast<float>(cy) + 0.5f) / static_cast<float>(ch)) * static_cast<float>(rh) - 0.5f;
    const int32_t rx = min(max(static_cast<int32_t>(rintf(fx)), 0), rw - 1);
    const int32_t ry = min(max(static_cast<int32_t>(rintf(fy)), 0), rh - 1);
    /* 3x3 median in Oklab (a, b) ensures zero Stage-1 firefly chroma leaks into low-freq lock! */
    float a0, a1, a2, a3, a4, a5, a6, a7, a8;
    float b0, b1, b2, b3, b4, b5, b6, b7, b8;
    auto load_ab = [&](int32_t yy, int32_t xx, float& oa, float& ob) {
        const size_t p3 = (static_cast<size_t>(min(max(yy, 0), rh - 1)) * static_cast<size_t>(rw) +
                           static_cast<size_t>(min(max(xx, 0), rw - 1))) * 3u;
        float r = v4_clamp01(__ldg(&ref_rgb[p3 + 0u]));
        float g = v4_clamp01(__ldg(&ref_rgb[p3 + 1u]));
        float b = v4_clamp01(__ldg(&ref_rgb[p3 + 2u]));
        if (in_is_srgb) { r = srgb_to_linear_d(r); g = srgb_to_linear_d(g); b = srgb_to_linear_d(b); }
        const float3 ok = v4_lin_to_oklab(r, g, b);
        oa = ok.y; ob = ok.z;
    };
    load_ab(ry-1, rx-1, a0, b0); load_ab(ry-1, rx, a1, b1); load_ab(ry-1, rx+1, a2, b2);
    load_ab(ry,   rx-1, a3, b3); load_ab(ry,   rx, a4, b4); load_ab(ry,   rx+1, a5, b5);
    load_ab(ry+1, rx-1, a6, b6); load_ab(ry+1, rx, a7, b7); load_ab(ry+1, rx+1, a8, b8);
    const size_t ci = static_cast<size_t>(cy) * static_cast<size_t>(cw) + static_cast<size_t>(cx);
    caref[ci] = v4_median9(a0, a1, a2, a3, a5, a6, a7, a8, a4);
    cbref[ci] = v4_median9(b0, b1, b2, b3, b5, b6, b7, b8, b4);
}

__global__ static void v4_gauss_coarse_h_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t W, int32_t H, int32_t rad, float inv_2s2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(W);
    float acc = __ldg(&row[x]), ws = 1.0f;
    for (int32_t k = 1; k <= rad; ++k) {
        const float fk = static_cast<float>(k);
        const float w = expf(fk * fk * inv_2s2);
        acc = fmaf(w, __ldg(&row[max(x - k, 0)]) + __ldg(&row[min(x + k, W - 1)]), acc);
        ws += 2.0f * w;
    }
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = acc / ws;
}

__global__ static void v4_gauss_coarse_v_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t W, int32_t H, int32_t rad, float inv_2s2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float acc = __ldg(&src[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)]), ws = 1.0f;
    for (int32_t k = 1; k <= rad; ++k) {
        const float fk = static_cast<float>(k);
        const float w = expf(fk * fk * inv_2s2);
        const float u = __ldg(&src[static_cast<size_t>(max(y - k, 0)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
        const float d = __ldg(&src[static_cast<size_t>(min(y + k, H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
        acc = fmaf(w, u + d, acc);
        ws += 2.0f * w;
    }
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = acc / ws;
}

static cudaError_t launch_gauss_coarse(
    const float* src, float* tmp, float* dst, int32_t W, int32_t H, float sigma, cudaStream_t stream)
{
    if (!std::isfinite(sigma)) sigma = 32.0f;
    if (sigma <= 0.15f) {
        if (src != dst) {
            return cudaMemcpyAsync(dst, src, static_cast<size_t>(W) * static_cast<size_t>(H) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream);
        }
        return cudaSuccess;
    }
    const float rad_f = std::ceil(std::min(2.5f * std::min(sigma, 32.0f), 32.0f));
    const int32_t rad = std::min(32, std::max(1, static_cast<int32_t>(rad_f)));
    const double sd = static_cast<double>(sigma);
    const float inv_2s2 = (sd > 1e6) ? 0.0f : static_cast<float>(-0.5 / (sd * sd));
    const dim3 blk(16u, 16u);
    const dim3 grd(static_cast<uint32_t>((W + 15) / 16), static_cast<uint32_t>((H + 15) / 16));
    v4_gauss_coarse_h_kernel<<<grd, blk, 0, stream>>>(src, tmp, W, H, rad, inv_2s2);
    v4_gauss_coarse_v_kernel<<<grd, blk, 0, stream>>>(tmp, dst, W, H, rad, inv_2s2);
    return cudaGetLastError();
}

/* Coarse gradient magnitude (scaled back to native pixel units by /4) for CoC focus envelope. */
__global__ static void v4_coarse_focus_grad_kernel(
    const float* __restrict__ cL, const float* __restrict__ cE,
    float* __restrict__ g_ms, int32_t cw, int32_t ch, float scale)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= cw || y >= ch) return;
    auto at = [&](int32_t yy, int32_t xx) -> float {
        return __ldg(&cL[static_cast<size_t>(min(max(yy, 0), ch - 1)) * static_cast<size_t>(cw) +
                         static_cast<size_t>(min(max(xx, 0), cw - 1))]);
    };
    const float gx = 0.5f * (at(y, x + 1) - at(y, x - 1)) * (0.25f * scale);
    const float gy = 0.5f * (at(y + 1, x) - at(y - 1, x)) * (0.25f * scale);
    const float gm = hypotf(gx, gy);
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(cw) + static_cast<size_t>(x);
    /* Preserve fine bright orthogonal weave (which averages out in 4x4 box) as in-focus! */
    const float lval = __ldg(&cL[i]);
    const float eval = __ldg(&cE[i]);
    const float fine_weave_g = eval * v4_smoothstep(0.011f, 0.022f, eval) * v4_smoothstep(0.28f, 0.52f, lval);
    g_ms[i] = fmaxf(gm * 1.15f, fine_weave_g);
}

__global__ static void v4_coarse_focus_combine_kernel(
    const float* __restrict__ env1, const float* __restrict__ env2,
    const float* __restrict__ cL_sm, const float* __restrict__ cE,
    float* __restrict__ m_focus, int32_t n)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float ge = fmaxf(env1[i], 0.72f * env2[i]);
    const float mg = v4_smoothstep(0.0024f, 0.0080f, ge);
    const float ml = v4_smoothstep(0.11f, 0.22f, cL_sm[i]);
    float mf = fminf(fmaxf(mg * (0.20f + 0.80f * ml), 0.0f), 1.0f);
    /* Strong local sharp edges or bright fine linen weave count as in-focus! */
    const float e = cE[i];
    mf = fmaxf(mf, v4_smoothstep(0.018f, 0.038f, e) * v4_smoothstep(0.20f, 0.42f, cL_sm[i]));
    m_focus[i] = v4_smoothstep(0.16f, 0.72f, mf);
}

/* [V4.1 Fix #3] Coarse skin mask: OFF / AUTO_WB (tight hue [0.42,0.96] rad, C [0.022,0.085],
 * a >= 0.016, smoothness prior) / FACE_ROI (soft ellipse or rounded box). */
__global__ static void v4_coarse_skin_raw_kernel(
    const float* __restrict__ cL, const float* __restrict__ ca, const float* __restrict__ cb,
    const float* __restrict__ cE, const float* __restrict__ d_wb_gains,
    const FditFaceRoi* __restrict__ d_rois, int32_t num_rois,
    float* __restrict__ c_skin, float* __restrict__ d_skin_sum,
    int32_t cw, int32_t ch, int32_t in_w, int32_t in_h, int32_t out_w, int32_t out_h,
    int32_t skin_mode)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (cx >= cw || cy >= ch) return;
    const size_t i = static_cast<size_t>(cy) * static_cast<size_t>(cw) + static_cast<size_t>(cx);
    float w = 0.0f;
    if (skin_mode == FDIT_SKIN_FACE_ROI && d_rois && num_rois > 0) {
        const float px = ((static_cast<float>(cx) * 4.0f + 2.0f) / static_cast<float>(in_w)) * static_cast<float>(out_w);
        const float py = ((static_cast<float>(cy) * 4.0f + 2.0f) / static_cast<float>(in_h)) * static_cast<float>(out_h);
        for (int32_t r = 0; r < num_rois; ++r) {
            const FditFaceRoi roi = d_rois[r];
            const float rx = 0.5f * (roi.x1 - roi.x0);
            const float ry = 0.5f * (roi.y1 - roi.y0);
            const float rcx = 0.5f * (roi.x0 + roi.x1);
            const float rcy = 0.5f * (roi.y0 + roi.y1);
            if (!(rx > 0.0f && ry > 0.0f && roi.weight > 0.0f) ||
                !isfinite(rx) || !isfinite(ry) || !isfinite(rcx) || !isfinite(rcy) || !isfinite(roi.weight)) {
                continue;
            }
            const float dx = (px - rcx) / rx;
            const float dy = (py - rcy) / ry;
            const float dist = roi.is_box ? fmaxf(fabsf(dx), fabsf(dy)) : hypotf(dx, dy);
            if (!isfinite(dist)) continue;
            const float wr = (1.0f - v4_smoothstep(0.82f, 1.02f, dist)) * fminf(fmaxf(roi.weight, 0.0f), 1.0f);
            w = fmaxf(w, wr);
        }
    } else if (skin_mode == FDIT_SKIN_AUTO_WB) {
        const float gr = d_wb_gains[0], gg = d_wb_gains[1], gb = d_wb_gains[2];
        float3 rgb = v4_oklab_to_lin_raw(cL[i], ca[i], cb[i]);
        rgb.x = v4_clamp01(rgb.x * gr);
        rgb.y = v4_clamp01(rgb.y * gg);
        rgb.z = v4_clamp01(rgb.z * gb);
        const float3 ok = v4_lin_to_oklab(rgb.x, rgb.y, rgb.z);
        const float Lw = ok.x, aw = ok.y, bw = ok.z;
        const float cab = hypotf(aw, bw);
        const float hue = atan2f(bw, aw);
        const float w_L   = v4_smoothstep(0.40f, 0.56f, Lw) * (1.0f - v4_smoothstep(0.92f, 0.98f, Lw));
        const float w_hue = v4_smoothstep(0.36f, 0.44f, hue) * (1.0f - v4_smoothstep(0.92f, 1.02f, hue));
        const float w_cab = v4_smoothstep(0.016f, 0.024f, cab) * (1.0f - v4_smoothstep(0.080f, 0.098f, cab));
        const float w_a   = v4_smoothstep(0.012f, 0.020f, aw);
        const float w_sm  = 1.0f - v4_smoothstep(0.012f, 0.028f, cE[i]);
        w = w_L * w_hue * w_cab * w_a * w_sm;
        if (d_skin_sum && w > 0.0f) atomicAdd(d_skin_sum, w);
    }
    c_skin[i] = w;
}

__global__ static void v4_skin_area_damp_kernel(
    float* __restrict__ c_skin, const float* __restrict__ d_skin_sum, int32_t n, float area_cap)
{
    const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float mean_w = (n > 0) ? (d_skin_sum[0] / static_cast<float>(n)) : 0.0f;
    const float sc = (area_cap > 0.0f && mean_w > area_cap && isfinite(mean_w)) ? (area_cap / mean_w) : 1.0f;
    c_skin[i] *= sc;
}

/* ---- Stage 5: 3-Level A-Trous B3-Spline [1,4,6,4,1]/16 Wavelet + Q25 MAD BayesShrink ---- */
__global__ static void v4_atrous_h_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t W, int32_t H, int32_t step)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(W);
    const float s2 = __ldg(&row[max(x - 2 * step, 0)]) + __ldg(&row[min(x + 2 * step, W - 1)]);
    const float s1 = __ldg(&row[max(x - step, 0)])     + __ldg(&row[min(x + step, W - 1)]);
    const float s0 = __ldg(&row[x]);
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
        (s2 + 4.0f * s1 + 6.0f * s0) * (1.0f / 16.0f);
}

__global__ static void v4_atrous_v_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t W, int32_t H, int32_t step)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto av = [&](int32_t yy) -> float {
        return __ldg(&src[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    };
    const float s2 = av(y - 2 * step) + av(y + 2 * step);
    const float s1 = av(y - step)     + av(y + step);
    const float s0 = av(y);
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
        (s2 + 4.0f * s1 + 6.0f * s0) * (1.0f / 16.0f);
}

/* [V4.1 Fix #1] Stride-2 histogram of E on flat_sel to find lowest-25% energy quantile E_q25. */
__global__ static void v4_hist_e_flat_kernel(
    const float* __restrict__ L0, const uint2* __restrict__ p_st,
    uint32_t* __restrict__ h_e, uint32_t* __restrict__ h_e_all,
    int32_t W, int32_t H, float edge_e_lo, float edge_e_hi)
{
    const int32_t x = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    const int32_t y = (static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y) * 2;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float4 st = unpack_h4(__ldg(&p_st[i]));
    const float wf = (1.0f - st.x) * (1.0f - v4_smoothstep(edge_e_lo, edge_e_hi, st.y));
    const int32_t bin = min(max(static_cast<int32_t>((st.y / kV4HistMaxE) * (kV4HistBins - 1)), 0), kV4HistBins - 1);
    atomicAdd(&h_e_all[bin], 1u);
    if (wf > 0.65f && __ldg(&L0[i]) > 0.04f) {
        atomicAdd(&h_e[bin], 1u);
    }
}

__global__ static void v4_solve_eq25_kernel(
    const uint32_t* __restrict__ h_e, const uint32_t* __restrict__ h_e_all, float* __restrict__ d_sigmas)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t tot = 0u;
    for (int b = 0; b < kV4HistBins; ++b) tot += h_e[b];
    const uint32_t* src = (tot >= 64u) ? h_e : h_e_all;
    if (tot < 64u) {
        tot = 0u;
        for (int b = 0; b < kV4HistBins; ++b) tot += h_e_all[b];
    }
    const uint32_t target = max(1u, tot / 4u); /* lowest-25% energy quantile! */
    uint32_t acc = 0u;
    int32_t qbin = 0;
    for (int b = 0; b < kV4HistBins; ++b) {
        acc += src[b];
        if (acc >= target) { qbin = b; break; }
    }
    d_sigmas[0] = (static_cast<float>(qbin) + 1.0f) * (kV4HistMaxE / static_cast<float>(kV4HistBins - 1));
}

__global__ static void v4_hist_mad_q25_kernel(
    const float* __restrict__ L0, const float* __restrict__ c1,
    const float* __restrict__ c2, const float* __restrict__ c3,
    const uint2* __restrict__ p_st, const float* __restrict__ c_focus,
    const float* __restrict__ d_sigmas,
    uint32_t* __restrict__ hd1, uint32_t* __restrict__ hd2,
    uint32_t* __restrict__ hd3, uint32_t* __restrict__ hd2_bk,
    uint32_t* __restrict__ hd1_bk, uint32_t* __restrict__ hd3_bk,
    int32_t W, int32_t H, int32_t cw, int32_t ch, float edge_e_lo, float edge_e_hi)
{
    const int32_t x = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    const int32_t y = (static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y) * 2;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float4 st = unpack_h4(__ldg(&p_st[i]));
    const float eq25 = d_sigmas[0];
    const float w_edge = v4_smoothstep(edge_e_lo, edge_e_hi, st.y);
    const float l0 = __ldg(&L0[i]), v1 = __ldg(&c1[i]), v2 = __ldg(&c2[i]), v3 = __ldg(&c3[i]);
    const float a1 = fabsf(l0 - v1), a2 = fabsf(v1 - v2), a3 = fabsf(v2 - v3);
    auto to_bin = [](float v) -> int32_t {
        return min(max(static_cast<int32_t>((v / kV4HistMaxD) * (kV4HistBins - 1)), 0), kV4HistBins - 1);
    };
    if (st.y <= eq25 && w_edge < 0.35f) {
        atomicAdd(&hd1[to_bin(a1)], 1u);
        atomicAdd(&hd2[to_bin(a2)], 1u);
        atomicAdd(&hd3[to_bin(a3)], 1u);
    }
    const float mf = __ldg(&c_focus[static_cast<size_t>(min(y >> 2, ch - 1)) * static_cast<size_t>(cw) +
                                    static_cast<size_t>(min(x >> 2, cw - 1))]);
    if (mf < 0.25f && w_edge < 0.25f) {
        atomicAdd(&hd2_bk[to_bin(a2)], 1u);
        atomicAdd(&hd1_bk[to_bin(a1)], 1u);
        atomicAdd(&hd3_bk[to_bin(a3)], 1u);
    }
}

__global__ static void v4_solve_mad_sigmas_kernel(
    const uint32_t* __restrict__ hd1, const uint32_t* __restrict__ hd2,
    const uint32_t* __restrict__ hd3, const uint32_t* __restrict__ hd2_bk,
    const uint32_t* __restrict__ hd1_bk, const uint32_t* __restrict__ hd3_bk,
    float* __restrict__ d_sigmas)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto hist_sigma = [](const uint32_t* h, float fallback) -> float {
        uint32_t tot = 0u;
        for (int b = 0; b < kV4HistBins; ++b) tot += h[b];
        if (tot < 16u) return fallback;
        const uint32_t half = tot >> 1;
        uint32_t acc = 0u;
        for (int b = 0; b < kV4HistBins; ++b) {
            acc += h[b];
            if (acc >= half) {
                const float med = (static_cast<float>(b) + 0.5f) * (kV4HistMaxD / static_cast<float>(kV4HistBins - 1));
                return fmaxf(med * (1.0f / 0.67448975f), 1e-4f);
            }
        }
        return fallback;
    };
    const float s1 = hist_sigma(hd1, 0.001f);
    const float s2 = hist_sigma(hd2, 0.001f);
    const float s3 = hist_sigma(hd3, 0.001f);
    const float s2_bk = hist_sigma(hd2_bk, s2);
    const float s1_bk = hist_sigma(hd1_bk, s1);
    const float s3_bk = hist_sigma(hd3_bk, s3);
    d_sigmas[1] = s1;
    d_sigmas[2] = s2;
    d_sigmas[3] = s3;
    d_sigmas[4] = fmaxf(s1_bk, s1 * 0.8f);
    d_sigmas[5] = fmaxf(s2_bk, s2);
    d_sigmas[6] = fmaxf(s3_bk, s3);
}

__global__ static void v4_ds4_bandvar_kernel(
    const float* __restrict__ L0, const float* __restrict__ c1,
    const float* __restrict__ c2, const float* __restrict__ c3,
    float* __restrict__ vd1, float* __restrict__ vd2, float* __restrict__ vd3,
    int32_t W, int32_t H, int32_t cw, int32_t ch)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (cx >= cw || cy >= ch) return;
    float s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int32_t cnt = 0;
    #pragma unroll
    for (int32_t dy = 0; dy < 4; ++dy) {
        const int32_t y = cy * 4 + dy;
        if (y >= H) break;
        const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(W);
        #pragma unroll
        for (int32_t dx = 0; dx < 4; ++dx) {
            const int32_t x = cx * 4 + dx;
            if (x >= W) break;
            const size_t i = ro + static_cast<size_t>(x);
            const float l0 = __ldg(&L0[i]), b1 = __ldg(&c1[i]), b2 = __ldg(&c2[i]), b3 = __ldg(&c3[i]);
            const float d1 = l0 - b1, d2 = b1 - b2, d3 = b2 - b3;
            s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
            ++cnt;
        }
    }
    const float inv = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
    const size_t ci = static_cast<size_t>(cy) * static_cast<size_t>(cw) + static_cast<size_t>(cx);
    vd1[ci] = s1 * inv; vd2[ci] = s2 * inv; vd3[ci] = s3 * inv;
}

FDIT_DEV float v4_bayes_soft(float d, float var_y, float sig_n, float mult, float t_cap) {
    const float sn = sig_n * mult;
    const float sn2 = sn * sn;
    const float sig_x = sqrtf(fmaxf(var_y - sn2, 0.0f));
    const float T = fminf(sn2 / fmaxf(sig_x, 1e-5f), t_cap);
    const float ad = fabsf(d);
    return (ad > T) ? copysignf(ad - T, d) : 0.0f;
}

__global__ static void v4_wavelet_reconstruct_kernel(
    const float* __restrict__ L0, const float* __restrict__ c1,
    const float* __restrict__ c2, const float* __restrict__ c3,
    const uint2* __restrict__ p_st,
    const float* __restrict__ c_focus, const float* __restrict__ c_skin,
    const float* __restrict__ c_vd1, const float* __restrict__ c_vd2, const float* __restrict__ c_vd3,
    const float* __restrict__ d_sigmas,
    float* __restrict__ L_clean,
    int32_t W, int32_t H, int32_t cw, int32_t ch,
    float edge_e_lo, float edge_e_hi,
    float weave_o_lo, float weave_o_hi,
    float d2_mult, float d2_tcap,
    float subj_d2_gain, float subj_d2_cap, float skin_d2_gain, float bokeh_d2_max,
    float subj_d3_gain, float skin_d3_gain, float bokeh_d3_max,
    float skin_d1_gain, float bokeh_d1_gain)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float fx = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;
    const float fy = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;

    const float mf = v4_sample_bilinear_f32(c_focus, cw, ch, fx, fy);
    const float ws = v4_sample_bilinear_f32(c_skin,  cw, ch, fx, fy);
    const float vd1 = v4_sample_bilinear_f32(c_vd1,  cw, ch, fx, fy);
    const float vd2 = v4_sample_bilinear_f32(c_vd2,  cw, ch, fx, fy);
    const float vd3 = v4_sample_bilinear_f32(c_vd3,  cw, ch, fx, fy);

    const float4 st = unpack_h4(__ldg(&p_st[i]));
    const float C_eff = st.x;
    const float E = st.y;
    const float w_cw_raw = st.z;
    const float p_num = st.w;

    const float sig_d1 = d_sigmas[1];
    const float sig_d2 = d_sigmas[2];
    const float sig_d3 = d_sigmas[3];
    const float sig_d1_bk = d_sigmas[4];
    const float sig_d2_bk = d_sigmas[5];
    const float sig_d3_bk = d_sigmas[6];

    const float l0 = __ldg(&L0[i]), b1 = __ldg(&c1[i]), b2 = __ldg(&c2[i]), b3 = __ldg(&c3[i]);
    const float d1 = l0 - b1, d2 = b1 - b2, d3 = b2 - b3;

    /* [V4.1 Fix #1] Orthogonal weave + corner protection */
    const float w_edge = v4_smoothstep(edge_e_lo, edge_e_hi, E);
    const float P_ortho = p_num / (sig_d1 + 1e-5f);
    const float w_weave = v4_smoothstep(weave_o_lo, weave_o_hi, P_ortho) * mf * (1.0f - ws);
    /* Prevent deep-dark bokeh noise blobs from activating low-threshold corner weave. */
    const float w_cw = w_cw_raw * fmaxf(mf, v4_smoothstep(0.28f, 0.52f, l0));
    const float w_struct = fminf(1.0f, fmaxf(fmaxf(C_eff, w_edge), fmaxf(0.85f * w_weave, 0.70f * w_cw)));
    const float w_flat = 1.0f - w_struct;
    const float w_bokeh = 1.0f - mf;

    /* d2 (2-4 px SeedVR2 worm band): capped <= 0.55 on subject, strong <= 0.94 strictly in bokeh! */
    const float d2_shr_s = v4_bayes_soft(d2, vd2, sig_d2, d2_mult, d2_tcap);
    const float d2_shr_b = v4_bayes_soft(d2, vd2, sig_d2_bk, fmaxf(d2_mult, 1.85f), fmaxf(d2_tcap, 0.060f));
    const float g_d2_subj = fminf(w_flat * (subj_d2_gain * (1.0f - ws) + skin_d2_gain * ws), subj_d2_cap);
    const float g_d2_bk   = w_bokeh * bokeh_d2_max * (1.0f - 0.85f * w_edge) * (1.0f - 0.85f * w_weave);
    const float d2_subj = d2 - g_d2_subj * (d2 - d2_shr_s);
    const float d2_out  = d2_subj * (1.0f - g_d2_bk) + d2_shr_b * g_d2_bk;

    /* d3 (4-8 px macro mottle/worms): gentle on skin (0.18), strong in smooth bokeh via sig_d3_bk! */
    const float d3_shr_s = v4_bayes_soft(d3, vd3, sig_d3, 1.15f, 0.040f);
    const float d3_shr_b = v4_bayes_soft(d3, vd3, sig_d3_bk, 1.85f, 0.060f);
    const float g_d3_s = mf * w_flat * (subj_d3_gain * (1.0f - ws) + skin_d3_gain * ws);
    const float g_d3_b = w_bokeh * bokeh_d3_max * (1.0f - 0.85f * w_edge) * (1.0f - 0.85f * w_weave);
    const float d3_subj = d3 - g_d3_s * (d3 - d3_shr_s);
    const float d3_out  = d3_subj * (1.0f - g_d3_b) + d3_shr_b * g_d3_b;

    /* d1 (1-2 px micro-pores): skin_d1_gain == 0.0 -> 100% untouched on cheeks! */
    const float d1_shr_s = v4_bayes_soft(d1, vd1, sig_d1, 0.70f, 0.020f);
    const float d1_shr_b = v4_bayes_soft(d1, vd1, sig_d1_bk, 1.50f, 0.025f);
    const float g_d1_s = mf * w_flat * (0.14f * (1.0f - ws) + skin_d1_gain * ws);
    const float d1_s = d1 - g_d1_s * (d1 - d1_shr_s);
    const float g_d1_b = bokeh_d1_gain * w_bokeh * (1.0f - w_edge) * (1.0f - w_weave);
    const float d1_out = d1_s * (1.0f - g_d1_b) + d1_shr_b * g_d1_b;

    L_clean[i] = v4_clamp01(b3 + d3_out + d2_out + d1_out);
}

/* ---- Stage 3 & 4: O(1) Separable Box Self-Guided Filter + Low-Freq Chroma Lock ---- */
__global__ static void v4_sub_coarse_kernel(
    const float* __restrict__ a0, const float* __restrict__ b0,
    const float* __restrict__ ca_low, const float* __restrict__ cb_low,
    float* __restrict__ ra, float* __restrict__ rb,
    int32_t W, int32_t H, int32_t cw, int32_t ch)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float fx = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;
    const float fy = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    ra[i] = __ldg(&a0[i]) - v4_sample_bilinear_f32(ca_low, cw, ch, fx, fy);
    rb[i] = __ldg(&b0[i]) - v4_sample_bilinear_f32(cb_low, cw, ch, fx, fy);
}

__global__ static void v4_guided_box_h_kernel(
    const float* __restrict__ I, const float* __restrict__ p,
    uint2* __restrict__ h_stats, int32_t W, int32_t H, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t r = static_cast<size_t>(y) * static_cast<size_t>(W);
    float sI = 0.f, sP = 0.f, sII = 0.f, sIP = 0.f;
    for (int32_t dx = -rad; dx <= rad; ++dx) {
        const size_t k = r + static_cast<size_t>(min(max(x + dx, 0), W - 1));
        const float iv = __ldg(&I[k]);
        const float pv = __ldg(&p[k]);
        sI += iv; sP += pv; sII += iv * iv; sIP += iv * pv;
    }
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    h_stats[r + static_cast<size_t>(x)] = pack_h4(sI * inv, sP * inv, sII * inv, sIP * inv);
}

__global__ static void v4_guided_ab_v_kernel(
    const uint2* __restrict__ h_stats, float* __restrict__ ak, float* __restrict__ bk,
    int32_t W, int32_t H, int32_t rad, float eps)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float sI = 0.f, sP = 0.f, sII = 0.f, sIP = 0.f;
    for (int32_t dy = -rad; dy <= rad; ++dy) {
        const size_t k = static_cast<size_t>(min(max(y + dy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x);
        const float4 f = unpack_h4(__ldg(&h_stats[k]));
        sI += f.x; sP += f.y; sII += f.z; sIP += f.w;
    }
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    const float mI = sI * inv, mP = sP * inv;
    const float vI = fmaxf(sII * inv - mI * mI, 0.0f);
    const float cIP = sIP * inv - mI * mP;
    const float a = cIP / (vI + fmaxf(eps, 1e-6f));
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    ak[i] = isfinite(a) ? a : 0.0f;
    bk[i] = isfinite(mP - a * mI) ? (mP - a * mI) : mP;
}

__global__ static void v4_box2_h_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    uint2* __restrict__ out_h, int32_t W, int32_t H, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t r = static_cast<size_t>(y) * static_cast<size_t>(W);
    float sa = 0.f, sb = 0.f;
    for (int32_t dx = -rad; dx <= rad; ++dx) {
        const size_t k = r + static_cast<size_t>(min(max(x + dx, 0), W - 1));
        sa += __ldg(&a[k]); sb += __ldg(&b[k]);
    }
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    out_h[r + static_cast<size_t>(x)] = pack_h4(sa * inv, sb * inv, 0.0f, 0.0f);
}

__global__ static void v4_guided_apply_v_kernel(
    const float* __restrict__ I, const uint2* __restrict__ ab_h,
    float* __restrict__ q, int32_t W, int32_t H, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float sa = 0.f, sb = 0.f;
    for (int32_t dy = -rad; dy <= rad; ++dy) {
        const size_t k = static_cast<size_t>(min(max(y + dy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x);
        const float4 f = unpack_h4(__ldg(&ab_h[k]));
        sa += f.x; sb += f.y;
    }
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    q[i] = fmaf(sa * inv, __ldg(&I[i]), sb * inv);
}

/* Combine guided chroma + low-freq ref lock + Fix #6 small-accent protection + Fix #2 gamut-safe RGB. */
__global__ static void v4_stage2_combine_rgb_kernel(
    const float* __restrict__ L0, const float* __restrict__ L_clean,
    const float* __restrict__ a0, const float* __restrict__ b0,
    const float* __restrict__ ra_g, const float* __restrict__ rb_g,
    const float* __restrict__ caref_low, const float* __restrict__ cbref_low,
    const float* __restrict__ c_focus, const float* __restrict__ c_skin,
    float* __restrict__ dst_rgb,
    int32_t W, int32_t H, int32_t cw, int32_t ch,
    int32_t enable_chroma_filter,
    float moire_strength, float moire_floor, float accent_protect)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float l0 = __ldg(&L0[i]);
    const float lc = __ldg(&L_clean[i]);
    const float ac = __ldg(&a0[i]);
    const float bc = __ldg(&b0[i]);

    float a_out = ac, b_out = bc;
    if (enable_chroma_filter) {
        const float fx = (static_cast<float>(x) + 0.5f) * 0.25f - 0.5f;
        const float fy = (static_cast<float>(y) + 0.5f) * 0.25f - 0.5f;
        const float a_ls = v4_sample_bilinear_f32(caref_low, cw, ch, fx, fy);
        const float b_ls = v4_sample_bilinear_f32(cbref_low, cw, ch, fx, fy);
        const float mf = v4_sample_bilinear_f32(c_focus, cw, ch, fx, fy);
        const float ws = v4_sample_bilinear_f32(c_skin,  cw, ch, fx, fy);

        auto at2 = [&](const float* p, int32_t yy, int32_t xx) -> float {
            return __ldg(&p[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) +
                            static_cast<size_t>(min(max(xx, 0), W - 1))]);
        };
        const float na0 = at2(a0,y-1,x-1), na1 = at2(a0,y-1,x), na2 = at2(a0,y-1,x+1);
        const float na3 = at2(a0,y,  x-1),                      na4 = at2(a0,y,  x+1);
        const float na5 = at2(a0,y+1,x-1), na6 = at2(a0,y+1,x), na7 = at2(a0,y+1,x+1);
        const float nb0 = at2(b0,y-1,x-1), nb1 = at2(b0,y-1,x), nb2 = at2(b0,y-1,x+1);
        const float nb3 = at2(b0,y,  x-1),                      nb4 = at2(b0,y,  x+1);
        const float nb5 = at2(b0,y+1,x-1), nb6 = at2(b0,y+1,x), nb7 = at2(b0,y+1,x+1);

        const float ma3 = v4_median9(na0, na1, na2, na3, na4, na5, na6, na7, ac);
        const float mb3 = v4_median9(nb0, nb1, nb2, nb3, nb4, nb5, nb6, nb7, bc);

        /* [V4.1 Fix #6] sat_loc = max(hypot(low_s1), hypot(med3(sr))) + generalized 3x3 accent guard! */
        const float sat_med = hypotf(ma3, mb3);
        const float sat_loc = fmaxf(hypotf(a_ls, b_ls), sat_med);
        const float w_neutral = 1.0f - v4_smoothstep(0.018f, 0.048f, sat_loc);
        const float w_bokeh = 1.0f - mf;

        /* Count matching-chroma pixels in 3x3 (tol = 0.025 -> >= 3 protects 5x5 iris/neon/lip/leaf!) */
        constexpr float kTol2 = 0.025f * 0.025f;
        auto sim = [&](float av, float bv) -> int32_t {
            const float da = av - ac, db = bv - bc;
            return ((da * da + db * db) < kTol2) ? 1 : 0;
        };
        const int32_t sim_cnt = 1 + sim(na0, nb0) + sim(na1, nb1) + sim(na2, nb2) + sim(na3, nb3)
                                  + sim(na4, nb4) + sim(na5, nb5) + sim(na6, nb6) + sim(na7, nb7);
        const float w_accent = ((sim_cnt >= 3) ? 1.0f : 0.0f)
                             * v4_smoothstep(0.036f, 0.072f, sat_med)
                             * fminf(fmaxf(accent_protect, 0.0f), 1.0f);

        const float w_moire = fminf((w_neutral * moire_strength + w_bokeh * 0.90f) * (1.0f - w_accent), 0.92f);
        const float keep = (1.0f - w_moire) + w_moire * moire_floor; /* Fix #6 floor = 0.60! */
        const float skin_damp = 1.0f - 0.30f * ws * (1.0f - w_accent);
        const float ra_c = __ldg(&ra_g[i]) * keep * skin_damp;
        const float rb_c = __ldg(&rb_g[i]) * keep * skin_damp;

        const float a_filt = a_ls + ra_c;
        const float b_filt = b_ls + rb_c;
        a_out = a_filt + w_accent * (ac - a_filt);
        b_out = b_filt + w_accent * (bc - b_filt);
    }

    /* [V4.1 Fix #2] 2-step chroma-safe gamut projection */
    const float3 rgb = v4_oklab_to_lin_gamut_safe(lc, l0, a_out, b_out);
    const size_t p3 = i * 3u;
    dst_rgb[p3 + 0u] = rgb.x;
    dst_rgb[p3 + 1u] = rgb.y;
    dst_rgb[p3 + 2u] = rgb.z;
}

/* ---- Stage 8 & 9: Damped Linear RL + Calibrated Bayer Shot Noise + Soft Shoulder ---- */
__global__ static void v4_extract_y_l_kernel(
    const float* __restrict__ rgb, float* __restrict__ Y_obs, float* __restrict__ Y_k,
    float* __restrict__ L0, int32_t W, int32_t H)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    if (i >= n) return;
    const float r = v4_clamp01(__ldg(&rgb[i * 3u + 0u]));
    const float g = v4_clamp01(__ldg(&rgb[i * 3u + 1u]));
    const float b = v4_clamp01(__ldg(&rgb[i * 3u + 2u]));
    const float y = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, 1e-5f);
    Y_obs[i] = y;
    Y_k[i] = y;
    L0[i] = v4_lin_to_oklab(r, g, b).x;
}

/* [V4.1 Fix #4] Build RL damping weight w_rl with steep-edge hair attenuation & noise gate. */
__global__ static void v4_build_wrl_kernel(
    const float* __restrict__ L0, const uint2* __restrict__ p_st_out,
    const float* __restrict__ c_focus, const float* __restrict__ c_skin,
    const float* __restrict__ d_sigmas,
    float* __restrict__ w_rl_out,
    int32_t W, int32_t H, int32_t cw, int32_t ch,
    float n_lo_mult, float n_hi_mult, float rl_strength)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float lc = __ldg(&L0[i]);
    float lo = lc, hi = lc;
    #pragma unroll
    for (int32_t dy = -1; dy <= 1; ++dy) {
        const size_t ro = static_cast<size_t>(min(max(y + dy, 0), H - 1)) * static_cast<size_t>(W);
        #pragma unroll
        for (int32_t dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const float v = __ldg(&L0[ro + static_cast<size_t>(min(max(x + dx, 0), W - 1))]);
            lo = fminf(lo, v); hi = fmaxf(hi, v);
        }
    }
    const float span = hi - lo;
    const float4 st = unpack_h4(__ldg(&p_st_out[i]));
    const float C_eff = st.x, E = st.y;

    const float fx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W)) * static_cast<float>(cw) - 0.5f;
    const float fy = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * static_cast<float>(ch) - 0.5f;
    const float mf = v4_sample_bilinear_f32(c_focus, cw, ch, fx, fy);
    const float ws = v4_sample_bilinear_f32(c_skin,  cw, ch, fx, fy);

    const float sig_n = fmaxf(d_sigmas[1], 1e-4f);
    const float w_noise = v4_smoothstep(n_lo_mult * sig_n, n_hi_mult * sig_n, E);
    const float w_foc = v4_smoothstep(0.20f, 0.60f, mf);
    const float w_coh = fmaxf(v4_smoothstep(0.18f, 0.48f, C_eff), v4_smoothstep(0.030f, 0.065f, E));
    const float w_con = v4_smoothstep(0.024f, 0.075f, span);
    const float w_sk  = 1.0f - 0.80f * ws * (1.0f - v4_smoothstep(0.030f, 0.065f, E));
    /* [V4.1 Fix #4] Attenuate RL on already-steep hair / aliased highlights! */
    const float w_steep = 1.0f - 0.60f * v4_smoothstep(0.18f, 0.42f, span);
    w_rl_out[i] = rl_strength * w_foc * w_noise * w_coh * w_con * w_sk * w_steep;
}

__global__ static void v4_gauss5_h_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t W, int32_t H, V4Gauss5 g)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(W);
    dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] =
        g.w0 * __ldg(&row[x])
      + g.w1 * (__ldg(&row[max(x - 1, 0)]) + __ldg(&row[min(x + 1, W - 1)]))
      + g.w2 * (__ldg(&row[max(x - 2, 0)]) + __ldg(&row[min(x + 2, W - 1)]));
}

__global__ static void v4_rl_ratio_v_kernel(
    const float* __restrict__ y_obs, const float* __restrict__ y_bh,
    float* __restrict__ ratio, int32_t W, int32_t H, V4Gauss5 g)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto av = [&](int32_t yy) -> float {
        return __ldg(&y_bh[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    };
    const float blur = fmaxf(g.w0 * av(y) + g.w1 * (av(y - 1) + av(y + 1)) + g.w2 * (av(y - 2) + av(y + 2)), 1e-5f);
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float r = __ldg(&y_obs[i]) / blur;
    ratio[i] = isfinite(r) ? fminf(fmaxf(r, 0.25f), 4.0f) : 1.0f;
}

__global__ static void v4_rl_update_v_kernel(
    const float* __restrict__ y_k, const float* __restrict__ r_bh,
    const float* __restrict__ w_rl, float* __restrict__ y_next,
    int32_t W, int32_t H, V4Gauss5 g)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto av = [&](int32_t yy) -> float {
        return __ldg(&r_bh[static_cast<size_t>(min(max(yy, 0), H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    };
    const float corr = g.w0 * av(y) + g.w1 * (av(y - 1) + av(y + 1)) + g.w2 * (av(y - 2) + av(y + 2));
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const float y0 = __ldg(&y_k[i]);
    const float upd = y0 + __ldg(&w_rl[i]) * (y0 * corr - y0);
    y_next[i] = isfinite(upd) ? fminf(fmaxf(upd, 1e-5f), 1.0f) : y0;
}

/* ============================================================================
 * Wave FD-W31r (v2 -- Fused 2D H+V SMEM): Speed-of-Light kernels for all 5 hot
 * stages of fdit_darkroom_optical_v4_f32. Each kernel fuses one legacy horizontal
 * + one legacy vertical pass into a SINGLE 2D SMEM-tiled launch (dim3(32,8) =
 * 256 threads): Phase 1 loads the clamped halo tile, Phase 2 runs the exact
 * legacy horizontal pass into padded SMEM, Phase 3 runs the exact legacy vertical
 * pass writing final output -- eliminating ~5 GB/frame of intermediate-plane
 * DRAM traffic and halving launch count with ZERO extra workspace and 0-ULP /
 * <=1e-5 bit-identity vs the verbatim legacy kernels. All static __global__ at
 * file scope (outside extern "C"): nm -C keeps exact TOTAL_T=78 / FDIT_API=32.
 * CUDA-Graph capture safe; __launch_bounds__(256, 2) keeps 0 B stack / spills on
 * BOTH sm_80 and sm_120.
 * ========================================================================= */

static inline dim3 gv4_tile_grid(int32_t W, int32_t H, int32_t TH) {
    return dim3(static_cast<uint32_t>((W + 31) / 32), static_cast<uint32_t>((H + TH - 1) / TH));
}

/* Clamped-halo 2D tile load for dim3(32,8) blocks: linear tid = ty*32+tx (0..255),
 * strided loop so EVERY halo cell [0..tile_h-1][0..tile_w-1] is filled exactly once. */
template <typename T>
FDIT_DEV void v4_tile_load(const T* __restrict__ src, T* dst,
                           int32_t W, int32_t H, int32_t x0, int32_t y0,
                           int32_t tile_w, int32_t tile_h, int32_t stride) {
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int n = tile_h * tile_w;
    for (int i = tid; i < n; i += 256) {
        const int r = i / tile_w;
        const int c = i - r * tile_w;
        const int xx = min(max(x0 + c, 0), W - 1);
        const int yy = min(max(y0 + r, 0), H - 1);
        dst[r * stride + c] = src[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)];
    }
}

/* Stage 2a fused: v4_gderiv_x_smooth_y_kernel + v4_gderiv_finish_v_kernel (R=2,
 * 32x32 output tile). Loads L -> s_in[36][37]; horizontal gx_h/ly_h -> s_gx/s_ly
 * [36][33]; vertical gx/gy written DIRECTLY to p_t4/p_t5 (kills p_t1/p_t2 traffic!). */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_gderiv_2d_sol_kernel(
    const float* __restrict__ L, float* __restrict__ gx, float* __restrict__ gy,
    int32_t W, int32_t H, V4Gauss5 g, float d1, float d2)
{
    constexpr int OUT_W = 32, OUT_H = 32, R = 2;
    constexpr int IW = OUT_W + 2 * R;          /* 36 */
    constexpr int IH = OUT_H + 2 * R;          /* 36 */
    constexpr int TW = IW + 1;                 /* 37 */
    __shared__ float s_in[IH][TW];
    __shared__ float s_gx[IH][OUT_W + 1];      /* 33 */
    __shared__ float s_ly[IH][OUT_W + 1];      /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(L, &s_in[0][0], W, H, x0 - R, y0 - R, IW, IH, TW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    /* Horizontal pass only needs output columns [0..OUT_W): the legacy vertical
     * finish_v re-reads gx_h/ly_h at the SAME x (no horizontal shift). */
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        const float vm2 = s_in[r][c];
        const float vm1 = s_in[r][c + 1];
        const float v0  = s_in[r][c + 2];
        const float vp1 = s_in[r][c + 3];
        const float vp2 = s_in[r][c + 4];
        s_gx[r][c] = d1 * (vp1 - vm1) + d2 * (vp2 - vm2);
        s_ly[r][c] = g.w0 * v0 + g.w1 * (vm1 + vp1) + g.w2 * (vm2 + vp2);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + R;
        auto atx = [&](int yy) -> float { return s_gx[yy][lx]; };
        auto aty = [&](int yy) -> float { return s_ly[yy][lx]; };
        const float gxv = g.w0 * atx(ry) + g.w1 * (atx(ry - 1) + atx(ry + 1))
                                   + g.w2 * (atx(ry - 2) + atx(ry + 2));
        const float gyv = d1 * (aty(ry + 1) - aty(ry - 1)) + d2 * (aty(ry + 2) - aty(ry - 2));
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            gx[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)] = gxv;
            gy[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)] = gyv;
        }
    }
}

/* Stage 2b fused: v4_st_horiz_kernel + v4_st_vert_eigen_kernel (R=3, 32x16 output
 * tile). Loads gx/gy -> s_gx/s_gy[22][39]; horizontal jxx/jyy/jxy_h (float[22][33])
 * + pack_h4(ax, ay, 0, 0) -> uint2 s_axy[22][33] (exact legacy FP16 rounding!);
 * vertical 7-tap + eigen + corner/weave + p_num -> p_st directly (kills p_t1..p_t3
 * and p_st_tmp DRAM traffic completely!). */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_st_eigen_2d_sol_kernel(
    const float* __restrict__ gx, const float* __restrict__ gy,
    uint2* __restrict__ p_st,
    int32_t W, int32_t H, V4Gauss7 gi,
    float coh_e_lo, float coh_e_hi,
    float cw_lam2_lo, float cw_lam2_hi,
    float cw_ratio_lo, float cw_ratio_hi)
{
    constexpr int OUT_W = 32, OUT_H = 16, R = 3;
    constexpr int IW = OUT_W + 2 * R;          /* 38 */
    constexpr int IH = OUT_H + 2 * R;          /* 22 */
    constexpr int TW = IW + 1;                 /* 39 */
    __shared__ float s_gx[IH][TW];
    __shared__ float s_gy[IH][TW];
    __shared__ float s_jxx[IH][OUT_W + 1];     /* 33 */
    __shared__ float s_jyy[IH][OUT_W + 1];     /* 33 */
    __shared__ float s_jxy[IH][OUT_W + 1];     /* 33 */
    __shared__ uint2 s_axy[IH][OUT_W + 1];     /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(gx, &s_gx[0][0], W, H, x0 - R, y0 - R, IW, IH, TW);
    v4_tile_load(gy, &s_gy[0][0], W, H, x0 - R, y0 - R, IW, IH, TW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    /* Horizontal pass only needs output columns [0..OUT_W): the legacy vertical
     * eigen pass re-reads jxx_h/jyy_h/jxy_h/axy_h at the SAME x. */
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        auto lx = [&](int cc) -> float { return s_gx[r][cc]; };
        auto ly = [&](int cc) -> float { return s_gy[r][cc]; };
        const float x_m3 = lx(c),     x_m2 = lx(c + 1), x_m1 = lx(c + 2), x_0 = lx(c + 3),
                    x_p1 = lx(c + 4), x_p2 = lx(c + 5), x_p3 = lx(c + 6);
        const float y_m3 = ly(c),     y_m2 = ly(c + 1), y_m1 = ly(c + 2), y_0 = ly(c + 3),
                    y_p1 = ly(c + 4), y_p2 = ly(c + 5), y_p3 = ly(c + 6);
        s_jxx[r][c] = gi.w0*(x_0*x_0) + gi.w1*(x_m1*x_m1 + x_p1*x_p1) + gi.w2*(x_m2*x_m2 + x_p2*x_p2) + gi.w3*(x_m3*x_m3 + x_p3*x_p3);
        s_jyy[r][c] = gi.w0*(y_0*y_0) + gi.w1*(y_m1*y_m1 + y_p1*y_p1) + gi.w2*(y_m2*y_m2 + y_p2*y_p2) + gi.w3*(y_m3*y_m3 + y_p3*y_p3);
        s_jxy[r][c] = gi.w0*(x_0*y_0) + gi.w1*(x_m1*y_m1 + x_p1*y_p1) + gi.w2*(x_m2*y_m2 + x_p2*y_p2) + gi.w3*(x_m3*y_m3 + x_p3*y_p3);
        const float ax = (fabsf(x_m3)+fabsf(x_m2)+fabsf(x_m1)+fabsf(x_0)+fabsf(x_p1)+fabsf(x_p2)+fabsf(x_p3)) * (1.0f / 7.0f);
        const float ay = (fabsf(y_m3)+fabsf(y_m2)+fabsf(y_m1)+fabsf(y_0)+fabsf(y_p1)+fabsf(y_p2)+fabsf(y_p3)) * (1.0f / 7.0f);
        s_axy[r][c] = pack_h4(ax, ay, 0.0f, 0.0f);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + R;
        constexpr int HW = OUT_W + 1; /* row stride of s_jxx/s_jyy/s_jxy */
        auto avj = [&](const float* p, int yy) -> float { return p[yy * HW + lx]; };
        const float jxx = gi.w0*avj(&s_jxx[0][0], ry) + gi.w1*(avj(&s_jxx[0][0], ry-1)+avj(&s_jxx[0][0], ry+1))
                        + gi.w2*(avj(&s_jxx[0][0], ry-2)+avj(&s_jxx[0][0], ry+2)) + gi.w3*(avj(&s_jxx[0][0], ry-3)+avj(&s_jxx[0][0], ry+3));
        const float jyy = gi.w0*avj(&s_jyy[0][0], ry) + gi.w1*(avj(&s_jyy[0][0], ry-1)+avj(&s_jyy[0][0], ry+1))
                        + gi.w2*(avj(&s_jyy[0][0], ry-2)+avj(&s_jyy[0][0], ry+2)) + gi.w3*(avj(&s_jyy[0][0], ry-3)+avj(&s_jyy[0][0], ry+3));
        const float jxy = gi.w0*avj(&s_jxy[0][0], ry) + gi.w1*(avj(&s_jxy[0][0], ry-1)+avj(&s_jxy[0][0], ry+1))
                        + gi.w2*(avj(&s_jxy[0][0], ry-2)+avj(&s_jxy[0][0], ry+2)) + gi.w3*(avj(&s_jxy[0][0], ry-3)+avj(&s_jxy[0][0], ry+3));
        const float tr = fmaxf(jxx + jyy, 0.0f);
        const float df = jxx - jyy;
        const float disc = sqrtf(fmaxf(df * df + 4.0f * jxy * jxy, 0.0f));
        const float lam1 = 0.5f * (tr + disc);
        const float lam2 = fmaxf(0.5f * (tr - disc), 0.0f);
        const float E = isfinite(tr) ? sqrtf(tr) : 0.0f;
        const float cr = (lam1 - lam2) / (lam1 + lam2 + 1e-8f);
        const float C = isfinite(cr) ? (cr * cr) : 0.0f;
        const float C_eff = C * v4_smoothstep(coh_e_lo, coh_e_hi, E);
        /* [V4.1 Fix #1] Corner/orthogonal cross-hatch weave detector */
        const float w_cw = v4_smoothstep(cw_lam2_lo, cw_lam2_hi, sqrtf(lam2))
                         * v4_smoothstep(cw_ratio_lo, cw_ratio_hi, lam2 / (lam1 + 1e-8f));

        float sax = 0.0f, say = 0.0f;
        #pragma unroll
        for (int32_t dy = -3; dy <= 3; ++dy) {
            const float4 f = unpack_h4(s_axy[ry + dy][lx]);
            sax += f.x; say += f.y;
        }
        const float p_num = fminf(sax, say) * (1.0f / 7.0f);
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            p_st[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)] =
                pack_h4(C_eff, E, w_cw, p_num);
        }
    }
}

/* Stage 5 fused: v4_atrous_h_kernel + v4_atrous_v_kernel per A-Trous level
 * (kStep = 1, 2, 4; R = 2*kStep; 32x16 output tile). Max input tile
 * [16+4*kStep][32+4*kStep+1] = [32][49] = 6.3 KB + s_h[32][33] = 4.2 KB
 * -> total <= 10.5 KB SMEM! Exact horizontal B3-spline into s_h, exact vertical
 * B3-spline written directly to c1/c2/c3 (kills p_t4 DRAM traffic completely!). */
template <int kStep>
__global__ static __launch_bounds__(256, 2) void v4_atrous_2d_sol_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t W, int32_t H)
{
    constexpr int kR = 2 * kStep;
    constexpr int OUT_W = 32, OUT_H = 16;
    constexpr int IW = OUT_W + 4 * kStep;      /* <= 32 */
    constexpr int IH = OUT_H + 4 * kStep;      /* <= 32 */
    constexpr int TW = IW + 1;                 /* <= 49 */
    __shared__ float s_in[IH][TW];
    __shared__ float s_h[IH][OUT_W + 1];       /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(src, &s_in[0][0], W, H, x0 - kR, y0 - kR, IW, IH, TW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        const float s2 = s_in[r][c] + s_in[r][c + 4 * kStep];
        const float s1 = s_in[r][c + kStep] + s_in[r][c + 3 * kStep];
        const float s0 = s_in[r][c + 2 * kStep];
        s_h[r][c] = (s2 + 4.0f * s1 + 6.0f * s0) * (1.0f / 16.0f);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + kR;
        const float s2 = s_h[ry - 2 * kStep][lx] + s_h[ry + 2 * kStep][lx];
        const float s1 = s_h[ry - kStep][lx] + s_h[ry + kStep][lx];
        const float s0 = s_h[ry][lx];
        const float v = (s2 + 4.0f * s1 + 6.0f * s0) * (1.0f / 16.0f);
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            dst[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)] = v;
        }
    }
}

/* Stage 5 privatized SMEM histogram (256-bin): single 256-thread block over the
 * EXACT legacy stride-2 pixel set {x=0,2,.. < W} x {y=0,2,.. < H} via a linear
 * strided sweep (identical pixel multiset -> 0-ULP exact integer counts), flushed
 * once per block through global atomics. */
template <int kDummy>
__global__ static __launch_bounds__(256, 1) void v4_hist_e_flat_sol_kernel(
    const float* __restrict__ L0, const uint2* __restrict__ p_st,
    uint32_t* __restrict__ h_e, uint32_t* __restrict__ h_e_all,
    int32_t W, int32_t H, float edge_e_lo, float edge_e_hi)
{
    extern __shared__ uint32_t smem[];
    uint32_t* sh_all = smem;
    uint32_t* sh_flat = smem + kV4HistBins;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kV4HistBins) { sh_all[tid] = 0u; sh_flat[tid] = 0u; }
    __syncthreads();
    /* Grid-stride across up to 144 CTAs (spread over all SMs); each block still
     * flushes its private histogram exactly once -> identical integer counts. */
    const int nx = (W + 1) / 2;
    const int ny = (H + 1) / 2;
    for (int p = static_cast<int>(blockIdx.x) * 256 + tid; p < nx * ny; p += static_cast<int>(gridDim.x) * 256) {
        const int py = p / nx;
        const int px = p - py * nx;
        const int32_t x = px * 2, y = py * 2;
        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
        const float4 st = unpack_h4(__ldg(&p_st[i]));
        const float wf = (1.0f - st.x) * (1.0f - v4_smoothstep(edge_e_lo, edge_e_hi, st.y));
        const int32_t bin = min(max(static_cast<int32_t>((st.y / kV4HistMaxE) * (kV4HistBins - 1)), 0), kV4HistBins - 1);
        atomicAdd(&sh_all[bin], 1u);
        if (wf > 0.65f && __ldg(&L0[i]) > 0.04f) {
            atomicAdd(&sh_flat[bin], 1u);
        }
    }
    __syncthreads();
    if (tid < kV4HistBins) {
        if (sh_all[tid] != 0u) atomicAdd(&h_e_all[tid], sh_all[tid]);
        if (sh_flat[tid] != 0u) atomicAdd(&h_e[tid], sh_flat[tid]);
    }
}

template <int kDummy>
__global__ static __launch_bounds__(256, 1) void v4_hist_mad_q25_sol_kernel(
    const float* __restrict__ L0, const float* __restrict__ c1,
    const float* __restrict__ c2, const float* __restrict__ c3,
    const uint2* __restrict__ p_st, const float* __restrict__ c_focus,
    const float* __restrict__ d_sigmas,
    uint32_t* __restrict__ hd1, uint32_t* __restrict__ hd2,
    uint32_t* __restrict__ hd3, uint32_t* __restrict__ hd2_bk,
    uint32_t* __restrict__ hd1_bk, uint32_t* __restrict__ hd3_bk,
    int32_t W, int32_t H, int32_t cw, int32_t ch, float edge_e_lo, float edge_e_hi)
{
    extern __shared__ uint32_t smem[];
    uint32_t* sh1 = smem;
    uint32_t* sh2 = smem + kV4HistBins;
    uint32_t* sh3 = smem + 2 * kV4HistBins;
    uint32_t* sh2bk = smem + 3 * kV4HistBins;
    uint32_t* sh1bk = smem + 4 * kV4HistBins;
    uint32_t* sh3bk = smem + 5 * kV4HistBins;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kV4HistBins) {
        sh1[tid] = 0u; sh2[tid] = 0u; sh3[tid] = 0u;
        sh2bk[tid] = 0u; sh1bk[tid] = 0u; sh3bk[tid] = 0u;
    }
    __syncthreads();
    /* Grid-stride across up to 144 CTAs (spread over all SMs); each block still
     * flushes its private histograms exactly once -> identical integer counts. */
    const int nx = (W + 1) / 2;
    const int ny = (H + 1) / 2;
    for (int p = static_cast<int>(blockIdx.x) * 256 + tid; p < nx * ny; p += static_cast<int>(gridDim.x) * 256) {
        const int py = p / nx;
        const int px = p - py * nx;
        const int32_t x = px * 2, y = py * 2;
        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
        const float4 st = unpack_h4(__ldg(&p_st[i]));
        const float eq25 = d_sigmas[0];
        const float w_edge = v4_smoothstep(edge_e_lo, edge_e_hi, st.y);
        const float l0 = __ldg(&L0[i]), v1 = __ldg(&c1[i]), v2 = __ldg(&c2[i]), v3 = __ldg(&c3[i]);
        const float a1 = fabsf(l0 - v1), a2 = fabsf(v1 - v2), a3 = fabsf(v2 - v3);
        auto to_bin = [](float v) -> int32_t {
            return min(max(static_cast<int32_t>((v / kV4HistMaxD) * (kV4HistBins - 1)), 0), kV4HistBins - 1);
        };
        if (st.y <= eq25 && w_edge < 0.35f) {
            atomicAdd(&sh1[to_bin(a1)], 1u);
            atomicAdd(&sh2[to_bin(a2)], 1u);
            atomicAdd(&sh3[to_bin(a3)], 1u);
        }
        const float mf = __ldg(&c_focus[static_cast<size_t>(min(y >> 2, ch - 1)) * static_cast<size_t>(cw) +
                                        static_cast<size_t>(min(x >> 2, cw - 1))]);
        if (mf < 0.25f && w_edge < 0.25f) {
            atomicAdd(&sh2bk[to_bin(a2)], 1u);
            atomicAdd(&sh1bk[to_bin(a1)], 1u);
            atomicAdd(&sh3bk[to_bin(a3)], 1u);
        }
    }
    __syncthreads();
    if (tid < kV4HistBins) {
        if (sh1[tid] != 0u) atomicAdd(&hd1[tid], sh1[tid]);
        if (sh2[tid] != 0u) atomicAdd(&hd2[tid], sh2[tid]);
        if (sh3[tid] != 0u) atomicAdd(&hd3[tid], sh3[tid]);
        if (sh2bk[tid] != 0u) atomicAdd(&hd2_bk[tid], sh2bk[tid]);
        if (sh1bk[tid] != 0u) atomicAdd(&hd1_bk[tid], sh1bk[tid]);
        if (sh3bk[tid] != 0u) atomicAdd(&hd3_bk[tid], sh3bk[tid]);
    }
}

/* Stage 3/4 fused guided chroma: v4_guided_box_h_kernel + v4_guided_ab_v_kernel
 * (32x16 output tile, g_rad clamped in [1..6]). s_I/s_P[28][45] + uint2 s_h[28][33]
 * = 17.5 KB SMEM. Horizontal pack_h4(accI*inv, accP*inv, accII*inv, accIP*inv)
 * into s_h; vertical ak/bk written directly (kills p_st_tmp DRAM traffic!). */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_guided_ab_2d_sol_kernel(
    const float* __restrict__ I, const float* __restrict__ p,
    float* __restrict__ ak, float* __restrict__ bk,
    int32_t W, int32_t H, int32_t rad, float eps)
{
    constexpr int OUT_W = 32, OUT_H = 16;
    constexpr int IH = OUT_H + 12;             /* 28 */
    constexpr int IW = OUT_W + 12 + 1;         /* 45 */
    __shared__ float s_I[IH][IW];
    __shared__ float s_P[IH][IW];
    __shared__ uint2 s_h[IH][OUT_W + 1];       /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(I, &s_I[0][0], W, H, x0 - rad, y0 - rad, IW, IH, IW);
    v4_tile_load(p, &s_P[0][0], W, H, x0 - rad, y0 - rad, IW, IH, IW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    /* Horizontal pass only needs output columns [0..OUT_W): the legacy vertical
     * ab_v pass re-reads h_stats at the SAME x (no horizontal shift). */
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        float sI = 0.f, sP = 0.f, sII = 0.f, sIP = 0.f;
        for (int32_t dx = -rad; dx <= rad; ++dx) {
            const float iv = s_I[r][c + rad + dx];
            const float pv = s_P[r][c + rad + dx];
            sI += iv; sP += pv; sII += iv * iv; sIP += iv * pv;
        }
        s_h[r][c] = pack_h4(sI * inv, sP * inv, sII * inv, sIP * inv);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + rad;
        float sI = 0.f, sP = 0.f, sII = 0.f, sIP = 0.f;
        for (int32_t dy = -rad; dy <= rad; ++dy) {
            const float4 f = unpack_h4(s_h[ry + dy][lx]);
            sI += f.x; sP += f.y; sII += f.z; sIP += f.w;
        }
        const float mI = sI * inv, mP = sP * inv;
        const float vI = fmaxf(sII * inv - mI * mI, 0.0f);
        const float cIP = sIP * inv - mI * mP;
        const float a = cIP / (vI + fmaxf(eps, 1e-6f));
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            const size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx);
            ak[idx] = isfinite(a) ? a : 0.0f;
            bk[idx] = isfinite(mP - a * mI) ? (mP - a * mI) : mP;
        }
    }
}

/* Stage 3/4 fused guided apply: v4_box2_h_kernel + v4_guided_apply_v_kernel
 * (32x16 output tile). s_A/s_B/s_I[28][45] + uint2 s_h[28][33] = 17.5 KB SMEM.
 * Horizontal pack_h4(accA*inv, accB*inv, 0, 0) into s_h; vertical
 * q = fmaf(sa*inv, I[i], sb*inv) written directly! */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_guided_apply_2d_sol_kernel(
    const float* __restrict__ I, const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ q,
    int32_t W, int32_t H, int32_t rad)
{
    constexpr int OUT_W = 32, OUT_H = 16;
    constexpr int IH = OUT_H + 12;             /* 28 */
    constexpr int IW = OUT_W + 12 + 1;         /* 45 */
    __shared__ float s_A[IH][IW];
    __shared__ float s_B[IH][IW];
    __shared__ uint2 s_h[IH][OUT_W + 1];       /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(a, &s_A[0][0], W, H, x0 - rad, y0 - rad, IW, IH, IW);
    v4_tile_load(b, &s_B[0][0], W, H, x0 - rad, y0 - rad, IW, IH, IW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const float inv = 1.0f / static_cast<float>(2 * rad + 1);
    /* Horizontal pass only needs output columns [0..OUT_W): the legacy vertical
     * apply_v pass re-reads ab_h at the SAME x. */
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        float sa = 0.f, sb = 0.f;
        for (int32_t dx = -rad; dx <= rad; ++dx) {
            sa += s_A[r][c + rad + dx]; sb += s_B[r][c + rad + dx];
        }
        s_h[r][c] = pack_h4(sa * inv, sb * inv, 0.0f, 0.0f);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + rad;
        float sa = 0.f, sb = 0.f;
        for (int32_t dy = -rad; dy <= rad; ++dy) {
            const float4 f = unpack_h4(s_h[ry + dy][lx]);
            sa += f.x; sb += f.y;
        }
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            q[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)] =
                fmaf(sa * inv, __ldg(&I[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)]), sb * inv);
        }
    }
}

/* Stage 8 fused RL ratio: v4_gauss5_h_kernel + v4_rl_ratio_v_kernel (R=2,
 * 32x32 output tile). s_in[36][37] + s_h[36][33] = 10.1 KB SMEM: exact 5x5 blur
 * + ratio written directly to p_t2 (kills p_t1 DRAM traffic!). */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_rl_ratio_2d_sol_kernel(
    const float* __restrict__ src, const float* __restrict__ y_obs,
    float* __restrict__ ratio, int32_t W, int32_t H, V4Gauss5 g)
{
    constexpr int OUT_W = 32, OUT_H = 32, R = 2;
    constexpr int IW = OUT_W + 2 * R;          /* 36 */
    constexpr int IH = OUT_H + 2 * R;          /* 36 */
    constexpr int TW = IW + 1;                 /* 37 */
    __shared__ float s_in[IH][TW];
    __shared__ float s_h[IH][OUT_W + 1];       /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(src, &s_in[0][0], W, H, x0 - R, y0 - R, IW, IH, TW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        s_h[r][c] =
            g.w0 * s_in[r][c + 2]
          + g.w1 * (s_in[r][c + 1] + s_in[r][c + 3])
          + g.w2 * (s_in[r][c] + s_in[r][c + 4]);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + R;
        const float blur = fmaxf(g.w0 * s_h[ry][lx] + g.w1 * (s_h[ry - 1][lx] + s_h[ry + 1][lx])
                                       + g.w2 * (s_h[ry - 2][lx] + s_h[ry + 2][lx]), 1e-5f);
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            const size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx);
            const float r = __ldg(&y_obs[idx]) / blur;
            ratio[idx] = isfinite(r) ? fminf(fmaxf(r, 0.25f), 4.0f) : 1.0f;
        }
    }
}

/* Stage 8 fused RL update: v4_gauss5_h_kernel + v4_rl_update_v_kernel (R=2,
 * 32x32 output tile). s_in[36][37] + s_h[36][33] = 10.1 KB SMEM: exact 5x5 blur
 * of the ratio plane + damped update written directly to y_nxt! */
template <int kDummy>
__global__ static __launch_bounds__(256, 2) void v4_rl_update_2d_sol_kernel(
    const float* __restrict__ y_k, const float* __restrict__ src,
    const float* __restrict__ w_rl, float* __restrict__ y_next,
    int32_t W, int32_t H, V4Gauss5 g)
{
    constexpr int OUT_W = 32, OUT_H = 32, R = 2;
    constexpr int IW = OUT_W + 2 * R;          /* 36 */
    constexpr int IH = OUT_H + 2 * R;          /* 36 */
    constexpr int TW = IW + 1;                 /* 37 */
    __shared__ float s_in[IH][TW];
    __shared__ float s_h[IH][OUT_W + 1];       /* 33 */
    const int x0 = static_cast<int>(blockIdx.x) * OUT_W;
    const int y0 = static_cast<int>(blockIdx.y) * OUT_H;
    v4_tile_load(src, &s_in[0][0], W, H, x0 - R, y0 - R, IW, IH, TW);
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.y) * 32 + static_cast<int>(threadIdx.x);
    for (int i = tid; i < IH * OUT_W; i += 256) {
        const int r = i / OUT_W;
        const int c = i - r * OUT_W;
        s_h[r][c] =
            g.w0 * s_in[r][c + 2]
          + g.w1 * (s_in[r][c + 1] + s_in[r][c + 3])
          + g.w2 * (s_in[r][c] + s_in[r][c + 4]);
    }
    __syncthreads();
    for (int i = tid; i < OUT_H * OUT_W; i += 256) {
        const int ly = i / OUT_W;
        const int lx = i - ly * OUT_W;
        const int ry = ly + R;
        const float corr = g.w0 * s_h[ry][lx] + g.w1 * (s_h[ry - 1][lx] + s_h[ry + 1][lx])
                                    + g.w2 * (s_h[ry - 2][lx] + s_h[ry + 2][lx]);
        const int xx = x0 + lx, yy = y0 + ly;
        if (xx < W && yy < H) {
            const size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx);
            const float y0v = __ldg(&y_k[idx]);
            const float upd = y0v + __ldg(&w_rl[idx]) * (y0v * corr - y0v);
            y_next[idx] = isfinite(upd) ? fminf(fmaxf(upd, 1e-5f), 1.0f) : y0v;
        }
    }
}

FDIT_DEV float2 v4_box_muller(uint32_t gx, uint32_t gy, uint32_t seed) {
    const uint2 h = philox_hash2(gx, gy, seed);
    const float u1 = fmaxf((static_cast<float>(h.x >> 8) + 0.5f) * (1.0f / 16777216.0f), 1e-7f);
    const float u2 = (static_cast<float>(h.y >> 8)) * (1.0f / 16777216.0f);
    const float rad = sqrtf(-2.0f * logf(u1));
    const float ang = 6.283185307179586f * u2;
    return make_float2(rad * __cosf(ang), rad * __sinf(ang));
}

/* ---- Stage 8b: V4.2 3D-Pop Native CUDA Kernels (<= 0.8 ms @ 6 MP, 0 extra VRAM, STACK:0) ---- */
struct V4Gauss11 {
    float w0, w1, w2, w3, w4, w5;
    int32_t rad;
};

static inline V4Gauss11 make_gauss11(float sigma, int32_t rad) {
    V4Gauss11 k{1.f, 0.f, 0.f, 0.f, 0.f, 0.f, std::min(5, std::max(0, rad))};
    if (!std::isfinite(sigma) || sigma <= 0.1f || k.rad == 0) return k;
    const double inv = -0.5 / (static_cast<double>(sigma) * static_cast<double>(sigma));
    double ws[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double sum = 1.0;
    for (int32_t i = 1; i <= k.rad; ++i) {
        ws[i] = std::exp(static_cast<double>(i * i) * inv);
        sum += 2.0 * ws[i];
    }
    k.w0 = static_cast<float>(ws[0] / sum);
    k.w1 = static_cast<float>(ws[1] / sum);
    k.w2 = static_cast<float>(ws[2] / sum);
    k.w3 = static_cast<float>(ws[3] / sum);
    k.w4 = static_cast<float>(ws[4] / sum);
    k.w5 = static_cast<float>(ws[5] / sum);
    return k;
}

__global__ static void v42_extract_L_rgb_kernel(
    const float* __restrict__ rgb_in, float* __restrict__ L_out, int32_t W, int32_t H)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const size_t p3 = i * 3u;
    const float r = v4_clamp01(__ldg(&rgb_in[p3 + 0u]));
    const float g = v4_clamp01(__ldg(&rgb_in[p3 + 1u]));
    const float b = v4_clamp01(__ldg(&rgb_in[p3 + 2u]));
    L_out[i] = v4_lin_to_oklab(r, g, b).x;
}

/* Fused single-pass 32x16 SMEM kernel: computes full-res g1 (sigma=1.0), hf = |L - g1|,
 * Ls (sigma=0.9), central diffs (gx, gy), emits 2x2 box-averaged (h_L, h_jxx, h_jyy, h_jxy)
 * AND inline 4x4 box-averaged q_hf (eliminating h_hf DRAM plane & extra downsample launch!).
 * Zero divergent barriers/shuffles; 12.1 KB SMEM total, STACK:0 LOCAL:0. */
__global__ static void v42_hf_grad_ds2_smem_kernel(
    const float* __restrict__ L_in,
    float* __restrict__ h_L,
    float* __restrict__ q_hf,
    float* __restrict__ h_jxx,
    float* __restrict__ h_jyy,
    float* __restrict__ h_jxy,
    int32_t W, int32_t H, int32_t hw, int32_t hh, int32_t qw, int32_t qh,
    V4Gauss7 g1k, V4Gauss7 lsk)
{
    __shared__ float s_in[24][40];   /* 960 floats: global [x0-4..x0+35] x [y0-4..y0+19] */
    __shared__ float s_g1h[22][32];  /* 704 floats: global [x0..x0+31]   x [y0-3..y0+18] */
    __shared__ float s_lsh[24][34];  /* 816 floats: global [x0-1..x0+32] x [y0-4..y0+19] */
    __shared__ float s_lsv[18][34];  /* 612 floats: global [x0-1..x0+32] x [y0-1..y0+16] */

    const int32_t tx = static_cast<int32_t>(threadIdx.x); /* 0..31 */
    const int32_t ty = static_cast<int32_t>(threadIdx.y); /* 0..15 */
    const int32_t tid = ty * 32 + tx;                     /* 0..511 */
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 16;

    for (int32_t idx = tid; idx < 24 * 40; idx += 512) {
        const int32_t sy = idx / 40;
        const int32_t sx = idx - sy * 40;
        const int32_t gy = min(max(y0 + sy - 4, 0), H - 1);
        const int32_t gx = min(max(x0 + sx - 4, 0), W - 1);
        const float v = __ldg(&L_in[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)]);
        s_in[sy][sx] = isfinite(v) ? v : 0.0f;
    }
    __syncthreads();

    for (int32_t idx = tid; idx < 22 * 32; idx += 512) {
        const int32_t sy_g = idx >> 5;
        const int32_t sx_g = idx & 31;
        const int32_t sy = sy_g + 1;
        const int32_t sx = sx_g + 4;
        s_g1h[sy_g][sx_g] = g1k.w0 * s_in[sy][sx]
                          + g1k.w1 * (s_in[sy][sx - 1] + s_in[sy][sx + 1])
                          + g1k.w2 * (s_in[sy][sx - 2] + s_in[sy][sx + 2])
                          + g1k.w3 * (s_in[sy][sx - 3] + s_in[sy][sx + 3]);
    }
    for (int32_t idx = tid; idx < 24 * 34; idx += 512) {
        const int32_t sy = idx / 34;
        const int32_t sx_l = idx - sy * 34;
        const int32_t sx = sx_l + 3;
        s_lsh[sy][sx_l] = lsk.w0 * s_in[sy][sx]
                        + lsk.w1 * (s_in[sy][sx - 1] + s_in[sy][sx + 1])
                        + lsk.w2 * (s_in[sy][sx - 2] + s_in[sy][sx + 2])
                        + lsk.w3 * (s_in[sy][sx - 3] + s_in[sy][sx + 3]);
    }
    __syncthreads();

    for (int32_t idx = tid; idx < 18 * 34; idx += 512) {
        const int32_t sy_v = idx / 34;
        const int32_t sx_l = idx - sy_v * 34;
        const int32_t sy = sy_v + 3;
        s_lsv[sy_v][sx_l] = lsk.w0 * s_lsh[sy][sx_l]
                          + lsk.w1 * (s_lsh[sy - 1][sx_l] + s_lsh[sy + 1][sx_l])
                          + lsk.w2 * (s_lsh[sy - 2][sx_l] + s_lsh[sy + 2][sx_l])
                          + lsk.w3 * (s_lsh[sy - 3][sx_l] + s_lsh[sy + 3][sx_l]);
    }
    __syncthreads();

    const int32_t x = x0 + tx;
    const int32_t y = y0 + ty;
    const float valid = (x < W && y < H) ? 1.0f : 0.0f;
    const float lv = s_in[ty + 4][tx + 4];
    const float g1 = g1k.w0 * s_g1h[ty + 3][tx]
                   + g1k.w1 * (s_g1h[ty + 2][tx] + s_g1h[ty + 4][tx])
                   + g1k.w2 * (s_g1h[ty + 1][tx] + s_g1h[ty + 5][tx])
                   + g1k.w3 * (s_g1h[ty + 0][tx] + s_g1h[ty + 6][tx]);
    const float hf = fabsf(lv - g1);
    const float gx = (x > 0 && x + 1 < W) ? (0.5f * (s_lsv[ty + 1][tx + 2] - s_lsv[ty + 1][tx])) : 0.0f;
    const float gy = (y > 0 && y + 1 < H) ? (0.5f * (s_lsv[ty + 2][tx + 1] - s_lsv[ty][tx + 1])) : 0.0f;

    float vL  = lv * valid;
    float vH  = hf * valid;
    float vXX = (gx * gx) * valid;
    float vYY = (gy * gy) * valid;
    float vXY = (gx * gy) * valid;
    float vC  = valid;

    vL  += __shfl_xor_sync(0xffffffffu, vL,  1);
    vXX += __shfl_xor_sync(0xffffffffu, vXX, 1);
    vYY += __shfl_xor_sync(0xffffffffu, vYY, 1);
    vXY += __shfl_xor_sync(0xffffffffu, vXY, 1);
    vC  += __shfl_xor_sync(0xffffffffu, vC,  1);
    /* Inline 4-wide horizontal sum for 1/4-res q_hf */
    vH  += __shfl_xor_sync(0xffffffffu, vH,  1);
    float qH = vH + __shfl_xor_sync(0xffffffffu, vH, 2);
    float qC = vC + __shfl_xor_sync(0xffffffffu, vC, 2);
    __syncthreads();

    /* Reuse dead s_in (960 floats): [0..639] for 2x2 odd rows (8*16*5=640), [640..895] for 4x4 q_hf (16*8*2=256). */
    float* s_red = &s_in[0][0];
    if ((tx & 1) == 0 && (ty & 1) == 1) {
        const int32_t slot = ((ty >> 1) * 16 + (tx >> 1)) * 5;
        s_red[slot + 0] = vL;
        s_red[slot + 1] = vXX;
        s_red[slot + 2] = vYY;
        s_red[slot + 3] = vXY;
        s_red[slot + 4] = vC;
    }
    if ((tx & 3) == 0) {
        const int32_t qslot = 640 + (ty * 8 + (tx >> 2)) * 2;
        s_red[qslot + 0] = qH;
        s_red[qslot + 1] = qC;
    }
    __syncthreads();

    if ((tx & 1) == 0 && (ty & 1) == 0) {
        const int32_t hx = (x0 >> 1) + (tx >> 1);
        const int32_t hy = (y0 >> 1) + (ty >> 1);
        if (hx < hw && hy < hh) {
            const int32_t slot = ((ty >> 1) * 16 + (tx >> 1)) * 5;
            const float tot_c = vC + s_red[slot + 4];
            const float inv_c = (tot_c > 0.0f) ? (1.0f / tot_c) : 0.0f;
            const size_t hi = static_cast<size_t>(hy) * static_cast<size_t>(hw) + static_cast<size_t>(hx);
            h_L[hi]   = (vL  + s_red[slot + 0]) * inv_c;
            h_jxx[hi] = (vXX + s_red[slot + 1]) * inv_c;
            h_jyy[hi] = (vYY + s_red[slot + 2]) * inv_c;
            h_jxy[hi] = (vXY + s_red[slot + 3]) * inv_c;
        }
    }
    if ((tx & 3) == 0 && (ty & 3) == 0) {
        const int32_t qx = (x0 >> 2) + (tx >> 2);
        const int32_t qy = (y0 >> 2) + (ty >> 2);
        if (qx < qw && qy < qh) {
            const int32_t qb = 640 + (ty * 8 + (tx >> 2)) * 2;
            const float sh = s_red[qb + 0] + s_red[qb + 16] + s_red[qb + 32] + s_red[qb + 48];
            const float sc = s_red[qb + 1] + s_red[qb + 17] + s_red[qb + 33] + s_red[qb + 49];
            q_hf[static_cast<size_t>(qy) * static_cast<size_t>(qw) + static_cast<size_t>(qx)] =
                (sc > 0.0f) ? (sh / sc) : 0.0f;
        }
    }
}

/* Fused single-pass 32x16 SMEM 2D separable Gaussian (rad <= 5, zero DRAM intermediate!).
 * When kDs2=true, also emits an inline 2x2 box-downsampled dst_ds2[dw x dh] in the same pass! */
template <bool kDs2>
__global__ static void v42_gauss11_smem_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    float* __restrict__ dst_ds2,
    int32_t W, int32_t H, int32_t dw, int32_t dh, V4Gauss11 k)
{
    __shared__ float s_in[26][42]; /* 1092 floats: (16 + 2*5) x (32 + 2*5) */
    __shared__ float s_h[26][32];  /*  832 floats */
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 32 + tx;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 16;

    for (int32_t idx = tid; idx < 26 * 42; idx += 512) {
        const int32_t sy = idx / 42;
        const int32_t sx = idx - sy * 42;
        const int32_t gy = min(max(y0 + sy - 5, 0), H - 1);
        const int32_t gx = min(max(x0 + sx - 5, 0), W - 1);
        s_in[sy][sx] = __ldg(&src[static_cast<size_t>(gy) * static_cast<size_t>(W) + static_cast<size_t>(gx)]);
    }
    __syncthreads();

    for (int32_t idx = tid; idx < 26 * 32; idx += 512) {
        const int32_t sy = idx >> 5;
        const int32_t sx_o = idx & 31;
        const int32_t sx = sx_o + 5;
        float acc = k.w0 * s_in[sy][sx];
        if (k.rad >= 1) acc = fmaf(k.w1, s_in[sy][sx - 1] + s_in[sy][sx + 1], acc);
        if (k.rad >= 2) acc = fmaf(k.w2, s_in[sy][sx - 2] + s_in[sy][sx + 2], acc);
        if (k.rad >= 3) acc = fmaf(k.w3, s_in[sy][sx - 3] + s_in[sy][sx + 3], acc);
        if (k.rad >= 4) acc = fmaf(k.w4, s_in[sy][sx - 4] + s_in[sy][sx + 4], acc);
        if (k.rad >= 5) acc = fmaf(k.w5, s_in[sy][sx - 5] + s_in[sy][sx + 5], acc);
        s_h[sy][sx_o] = acc;
    }
    __syncthreads();

    const int32_t x = x0 + tx;
    const int32_t y = y0 + ty;
    const int32_t syc = ty + 5;
    float out_v = k.w0 * s_h[syc][tx];
    if (k.rad >= 1) out_v = fmaf(k.w1, s_h[syc - 1][tx] + s_h[syc + 1][tx], out_v);
    if (k.rad >= 2) out_v = fmaf(k.w2, s_h[syc - 2][tx] + s_h[syc + 2][tx], out_v);
    if (k.rad >= 3) out_v = fmaf(k.w3, s_h[syc - 3][tx] + s_h[syc + 3][tx], out_v);
    if (k.rad >= 4) out_v = fmaf(k.w4, s_h[syc - 4][tx] + s_h[syc + 4][tx], out_v);
    if (k.rad >= 5) out_v = fmaf(k.w5, s_h[syc - 5][tx] + s_h[syc + 5][tx], out_v);

    const bool inside = (x < W && y < H);
    if (inside) {
        dst[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = out_v;
    }
    if constexpr (kDs2) {
        float vc = inside ? 1.0f : 0.0f;
        float vs = inside ? out_v : 0.0f;
        vs += __shfl_xor_sync(0xffffffffu, vs, 1);
        vc += __shfl_xor_sync(0xffffffffu, vc, 1);
        __syncthreads();
        float* s_red = &s_in[0][0]; /* 1092 floats >= 8 * 16 * 2 = 256 floats */
        if ((tx & 1) == 0 && (ty & 1) == 1) {
            const int32_t slot = ((ty >> 1) * 16 + (tx >> 1)) * 2;
            s_red[slot + 0] = vs;
            s_red[slot + 1] = vc;
        }
        __syncthreads();
        if ((tx & 1) == 0 && (ty & 1) == 0) {
            const int32_t dx = (x0 >> 1) + (tx >> 1);
            const int32_t dy = (y0 >> 1) + (ty >> 1);
            if (dx < dw && dy < dh) {
                const int32_t slot = ((ty >> 1) * 16 + (tx >> 1)) * 2;
                const float tc = vc + s_red[slot + 1];
                dst_ds2[static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)] =
                    (tc > 0.0f) ? ((vs + s_red[slot + 0]) / tc) : 0.0f;
            }
        }
    } else {
        (void)dst_ds2; (void)dw; (void)dh;
    }
}

/* Fused single-pass 32x16 SMEM 9-tap separable blur of (Jxx, Jyy, Jxy) + focus/structure/anti-halo gate. */
__global__ static void v42_st_gate_smem_kernel(
    const float* __restrict__ p_jxx,
    const float* __restrict__ p_jyy,
    const float* __restrict__ p_jxy,
    const float* __restrict__ q_hf_env,
    float* __restrict__ h_gate,
    int32_t hw, int32_t hh, int32_t qw, int32_t qh, V4Gauss11 k)
{
    __shared__ float s_in[24][40]; /* 6.9 KB SMEM total */
    __shared__ float s_h[24][32];
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 32 + tx;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 16;

    auto blur_plane = [&](const float* __restrict__ src) -> float {
        for (int32_t idx = tid; idx < 24 * 40; idx += 512) {
            const int32_t sy = idx / 40;
            const int32_t sx = idx - sy * 40;
            const int32_t gy = min(max(y0 + sy - 4, 0), hh - 1);
            const int32_t gx = min(max(x0 + sx - 4, 0), hw - 1);
            s_in[sy][sx] = __ldg(&src[static_cast<size_t>(gy) * static_cast<size_t>(hw) + static_cast<size_t>(gx)]);
        }
        __syncthreads();
        for (int32_t idx = tid; idx < 24 * 32; idx += 512) {
            const int32_t sy = idx >> 5;
            const int32_t sx_o = idx & 31;
            const int32_t sx = sx_o + 4;
            float acc = k.w0 * s_in[sy][sx];
            acc = fmaf(k.w1, s_in[sy][sx - 1] + s_in[sy][sx + 1], acc);
            acc = fmaf(k.w2, s_in[sy][sx - 2] + s_in[sy][sx + 2], acc);
            acc = fmaf(k.w3, s_in[sy][sx - 3] + s_in[sy][sx + 3], acc);
            acc = fmaf(k.w4, s_in[sy][sx - 4] + s_in[sy][sx + 4], acc);
            s_h[sy][sx_o] = acc;
        }
        __syncthreads();
        const int32_t syc = ty + 4;
        float v = k.w0 * s_h[syc][tx];
        v = fmaf(k.w1, s_h[syc - 1][tx] + s_h[syc + 1][tx], v);
        v = fmaf(k.w2, s_h[syc - 2][tx] + s_h[syc + 2][tx], v);
        v = fmaf(k.w3, s_h[syc - 3][tx] + s_h[syc + 3][tx], v);
        v = fmaf(k.w4, s_h[syc - 4][tx] + s_h[syc + 4][tx], v);
        __syncthreads();
        return v;
    };

    const float jxx = blur_plane(p_jxx);
    const float jyy = blur_plane(p_jyy);
    const float jxy = blur_plane(p_jxy);
    const int32_t x = x0 + tx;
    const int32_t y = y0 + ty;
    if (x >= hw || y >= hh) return;

    const float tr = fmaxf(jxx + jyy, 0.0f);
    const float df = jxx - jyy;
    const float disc = sqrtf(fmaxf(df * df + 4.0f * jxy * jxy, 0.0f));
    const float lam2 = fmaxf(0.5f * (tr - disc), 0.0f);
    const float E = isfinite(tr) ? sqrtf(tr) : 0.0f;
    const float coh = isfinite(disc) ? (disc / (tr + 1e-8f)) : 0.0f;
    const float m_energy = v4_smoothstep(0.0035f, 0.015f, E);
    const float m_tex_or_coh = fmaxf(coh, v4_smoothstep(0.0018f, 0.007f, sqrtf(lam2)));
    const float m_struct = m_energy * (0.35f + 0.65f * m_tex_or_coh);
    const float m_anti_halo = 1.0f - 0.68f * v4_smoothstep(0.065f, 0.155f, E);

    const float qx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
    const float qy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
    const float hf_env = v4_sample_bilinear_f32(q_hf_env, qw, qh, qx, qy);
    const float m_focus = v4_smoothstep(0.0028f, 0.0095f, hf_env);

    const float g_val = m_focus * m_struct * m_anti_halo;
    h_gate[static_cast<size_t>(y) * static_cast<size_t>(hw) + static_cast<size_t>(x)] =
        isfinite(g_val) ? fminf(fmaxf(g_val, 0.0f), 1.0f) : 0.0f;
}

__global__ static void v42_combine_raw_dl_kernel(
    const float* __restrict__ h_gate,
    const float* __restrict__ h_g2,
    const float* __restrict__ h_g4,
    const float* __restrict__ q_g8,
    float* __restrict__ h_raw_dl,
    int32_t hw, int32_t hh, int32_t qw, int32_t qh,
    float kb3_eff, float kb4_eff)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= hw || y >= hh) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(hw) + static_cast<size_t>(x);
    const float g = __ldg(&h_gate[i]);
    if (g <= 0.0f) {
        h_raw_dl[i] = 0.0f;
        return;
    }
    const float v2 = __ldg(&h_g2[i]);
    const float v4 = __ldg(&h_g4[i]);
    const float qx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
    const float qy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
    const float v8 = v4_sample_bilinear_f32(q_g8, qw, qh, qx, qy);
    const float raw = g * (kb3_eff * (v2 - v4) + kb4_eff * (v4 - v8));
    h_raw_dl[i] = isfinite(raw) ? raw : 0.0f;
}

/* Final fused kernel: RL contrast-proportional halo clamp + optional V4.2 3D-Pop mid-band relief
 * & shadow toe (0-ULP skipped when enable_3dpop==0!) + gamut-safe Oklab writeback +
 * perceptually calibrated 1-px Bayer shot noise (Y^0.62, <=8% chroma) + soft highlight shoulder.
 * Note: rgb_in and rgb_out may legally alias (e.g. V4.1 supersample writes MKS2021 output into
 * d_out and finishes in-place pointwise), so neither carries __restrict__ or uses __ldg. */
__global__ static void v4_finish_kernel(
    const float* rgb_in,
    const float* __restrict__ Y_obs,
    const float* __restrict__ Y_k,
    const float* __restrict__ L0_plane,
    const float* __restrict__ c_focus,
    const float* __restrict__ c_skin,
    const float* __restrict__ h_raw_dl,
    float* rgb_out,
    int32_t W, int32_t H, int32_t cw, int32_t ch, int32_t pop_hw, int32_t pop_hh,
    int32_t did_rl, float rl_halo_cap, float rl_halo_span_frac,
    int32_t enable_3dpop, float pop_toe_eff, float pop_halo_cap, float pop_skin_mult,
    int32_t enable_noise, float sigma_0, float gamma_y, float read_floor,
    float gain_r, float gain_g, float gain_b, float luma_frac,
    float bokeh_mult, float skin_mult, uint32_t seed, int32_t x_off, int32_t y_off,
    int32_t shoulder_en, float shoulder_knee, int32_t out_as_srgb)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
    const size_t p3 = i * 3u;
    float r = v4_clamp01(rgb_in[p3 + 0u]);
    float g = v4_clamp01(rgb_in[p3 + 1u]);
    float b = v4_clamp01(rgb_in[p3 + 2u]);

    if (did_rl) {
        const float yo = __ldg(&Y_obs[i]);
        const float yk = __ldg(&Y_k[i]);
        const float gain = fminf(fmaxf(yk / fmaxf(yo, 1e-5f), 0.45f), 2.2f);
        if (fabsf(gain - 1.0f) > 1e-6f) {
            const float3 lab0 = v4_lin_to_oklab(r, g, b);
            const float lc = __ldg(&L0_plane[i]);
            float lo = lc, hi = lc;
            #pragma unroll
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const size_t ro = static_cast<size_t>(min(max(y + dy, 0), H - 1)) * static_cast<size_t>(W);
                #pragma unroll
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const float v = __ldg(&L0_plane[ro + static_cast<size_t>(min(max(x + dx, 0), W - 1))]);
                    lo = fminf(lo, v); hi = fmaxf(hi, v);
                }
            }
            const float span = hi - lo;
            /* Linear ratio-scaled luminance -> exact L_rl = L0 * cbrt(gain) before clamping! */
            const float L_rl = v4_clamp01(lab0.x * cbrtf(gain));
            /* [V4.1 Fix #4] Contrast-proportional halo clamp: lim_px = min(0.028, 0.14 * loc_span)! */
            const float lim_px = fminf(rl_halo_cap, rl_halo_span_frac * span);
            const float over_hi = fmaxf(L_rl - hi, 0.0f);
            const float over_lo = fmaxf(lo - L_rl, 0.0f);
            float L_out = L_rl;
            if (lim_px > 1e-6f) {
                L_out = L_rl - over_hi + lim_px * tanhf(fminf(over_hi / lim_px, 20.0f))
                             + over_lo - lim_px * tanhf(fminf(over_lo / lim_px, 20.0f));
            } else {
                L_out = fminf(fmaxf(L_rl, lo), hi);
            }
            /* [V4.1 Fix #2] Exact homogeneous linear luminance ratio k = (L_out / L0)^3 whenever
             * in-gamut (always true when L_out <= L0 -> 0 neon-red dark fringes + exact <1e-6 rad
             * Oklab hue & CIE xy chromaticity!); falls back to 2-step Oklab bisection if clipping >1! */
            const float r_l = (lab0.x > 1e-5f) ? (L_out / lab0.x) : 0.0f;
            const float k_lin = r_l * r_l * r_l;
            const float sr = r * k_lin, sg = g * k_lin, sb = b * k_lin;
            if (isfinite(k_lin) && fmaxf(sr, fmaxf(sg, sb)) <= 1.0f) {
                r = v4_clamp01(sr); g = v4_clamp01(sg); b = v4_clamp01(sb);
            } else {
                const float3 c = v4_oklab_to_lin_gamut_safe(L_out, lab0.x, lab0.y, lab0.z);
                r = c.x; g = c.y; b = c.z;
            }
        }
    }

    /* [V4.2 Stage 8b] Coherence/focus-gated mid-band Oklab L* 3D-Pop relief + C^inf shadow toe.
     * Completely skipped when enable_3dpop==0 (or pop_strength==0.0f) -> 0-ULP bit-exact V4.1! */
    if (enable_3dpop) {
        const float3 lab_p = v4_lin_to_oklab(r, g, b);
        const float L0p = lab_p.x;
        float L1 = L0p;
        if (h_raw_dl != nullptr && pop_halo_cap > 0.0f) {
            const float hx = (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f;
            const float hy = (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f;
            const float raw_base = v4_sample_bilinear_f32(h_raw_dl, pop_hw, pop_hh, hx, hy);
            const float fx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W)) * static_cast<float>(cw) - 0.5f;
            const float fy = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * static_cast<float>(ch) - 0.5f;
            const float ws = fminf(fmaxf(v4_sample_bilinear_f32(c_skin, cw, ch, fx, fy), 0.0f), 1.0f);
            const float g_skin = 1.0f - (1.0f - pop_skin_mult) * ws;
            const float m_tone = v4_smoothstep(0.03f, 0.14f, L0p) * (1.0f - v4_smoothstep(0.84f, 0.95f, L0p));
            const float raw_dl = raw_base * g_skin * m_tone;
            const float hc = fmaxf(pop_halo_cap, 1e-5f);
            const float dl = pop_halo_cap * tanhf(fminf(fmaxf(raw_dl / hc, -20.0f), 20.0f));
            L1 = v4_clamp01(L0p + (isfinite(dl) ? dl : 0.0f));
        }
        float L2 = L1;
        if (pop_toe_eff > 0.0f && L1 > 0.0f && L1 < 1.0f) {
            const float pull = pop_toe_eff * L1 * exp2f(2.4f * log2f(fmaxf(1.0f - L1, 1e-7f)));
            L2 = v4_clamp01(L1 - (isfinite(pull) ? pull : 0.0f));
        }
        if (L2 != L0p) {
            const float c_ratio = (L0p > 1e-4f) ? fminf(fmaxf(L2 / fmaxf(L0p, 1e-4f), 0.92f), 1.04f) : 1.0f;
            /* Pass L0 = L2 so in-gamut pixels keep exact (a*c_ratio, b*c_ratio) while OOB pixels
             * undergo exact L2- and hue-preserving Oklab bipyramid chroma bisection. */
            const float3 c_out = v4_oklab_to_lin_gamut_safe(L2, L2, lab_p.y * c_ratio, lab_p.z * c_ratio);
            r = c_out.x; g = c_out.y; b = c_out.z;
        }
    }

    /* [V4.1 Fix #5] Perceptually calibrated 1-px Linear-RGB Poisson-Gaussian Bayer shot noise */
    if (enable_noise && sigma_0 > 0.0f) {
        const float fx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W)) * static_cast<float>(cw) - 0.5f;
        const float fy = ((static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * static_cast<float>(ch) - 0.5f;
        const float mf = v4_sample_bilinear_f32(c_focus, cw, ch, fx, fy);
        const float ws = v4_sample_bilinear_f32(c_skin,  cw, ch, fx, fy);

        const float Y_raw = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f);
        const float Y_eff = fmaxf(Y_raw, fmaxf(read_floor, 1e-5f));
        const float amp = sigma_0 * exp2f(gamma_y * log2f(Y_eff));
        const float reg_m = (1.0f - mf) * bokeh_mult + mf * (1.0f + ws * (skin_mult - 1.0f));
        const float sh_guard = 0.25f + 0.75f * v4_smoothstep(0.0005f, 0.008f, Y_raw);
        const float hl_roll = 0.35f + 0.65f * (1.0f - v4_smoothstep(0.92f, 1.0f, Y_raw));
        const float scale_n = amp * reg_m * sh_guard * hl_roll;

        const uint32_t gx = static_cast<uint32_t>(static_cast<int64_t>(x) + static_cast<int64_t>(x_off));
        const uint32_t gy = static_cast<uint32_t>(static_cast<int64_t>(y) + static_cast<int64_t>(y_off));
        const float2 z0 = v4_box_muller(gx, gy, seed ^ 0x9E3779B9u);
        const float2 z1 = v4_box_muller(gx, gy, seed ^ 0x517CC1B7u);
        const float ny = z0.x;
        const float nr = z0.y, ng = z1.x, nb = z1.y;
        const float n_ry = 0.2126f * nr + 0.7152f * ng + 0.0722f * nb;

        const float lf = fminf(fmaxf(luma_frac, 0.0f), 1.0f);
        const float w_luma = sqrtf(lf);
        const float w_chrm = sqrtf(fmaxf(1.0f - lf, 0.0f)) * (0.28f + 0.72f * v4_smoothstep(0.008f, 0.075f, Y_raw));
        r = v4_clamp01(r + scale_n * (w_luma * ny + w_chrm * (nr - n_ry) * gain_r));
        g = v4_clamp01(g + scale_n * (w_luma * ny + w_chrm * (ng - n_ry) * gain_g));
        b = v4_clamp01(b + scale_n * (w_luma * ny + w_chrm * (nb - n_ry) * gain_b));
    }

    /* [V4.1 Fix #2] Soft linear highlight shoulder above Y = knee (default 0.90), preserving hue! */
    if (shoulder_en && shoulder_knee > 0.0f && shoulder_knee < 1.0f) {
        const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        if (Y > shoulder_knee) {
            const float head = fmaxf(1.0f - shoulder_knee, 1e-4f);
            const float Y_s = shoulder_knee + head * tanhf(fminf((Y - shoulder_knee) / head, 20.0f));
            const float sc = Y_s / fmaxf(Y, 1e-6f);
            r = v4_clamp01(r * sc);
            g = v4_clamp01(g * sc);
            b = v4_clamp01(b * sc);
        }
    }

    if (out_as_srgb) {
        r = v4_clamp01(linear_to_srgb_d(r));
        g = v4_clamp01(linear_to_srgb_d(g));
        b = v4_clamp01(linear_to_srgb_d(b));
    }
    rgb_out[p3 + 0u] = r;
    rgb_out[p3 + 1u] = g;
    rgb_out[p3 + 2u] = b;
}

/* ---- Host Helpers for Upgraded Objective Optical Quality Rubric ---- */
static void host_gauss_sep_f32(
    const std::vector<float>& src, std::vector<float>& dst, std::vector<float>& tmp,
    int32_t W, int32_t H, float sigma)
{
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    dst.resize(n);
    if (sigma <= 0.1f) { dst = src; return; }
    const int32_t rad = std::min(48, std::max(1, static_cast<int32_t>(std::ceil(3.0f * sigma))));
    std::vector<float> kw(static_cast<size_t>(rad + 1));
    const float inv = -0.5f / (sigma * sigma);
    float sum = 1.0f;
    kw[0] = 1.0f;
    for (int32_t k = 1; k <= rad; ++k) {
        kw[static_cast<size_t>(k)] = std::exp(static_cast<float>(k * k) * inv);
        sum += 2.0f * kw[static_cast<size_t>(k)];
    }
    for (int32_t k = 0; k <= rad; ++k) kw[static_cast<size_t>(k)] /= sum;
    tmp.resize(n);
    for (int32_t y = 0; y < H; ++y) {
        const float* sr = src.data() + static_cast<size_t>(y) * static_cast<size_t>(W);
        float* dr = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int32_t x = 0; x < W; ++x) {
            float acc = kw[0] * sr[x];
            for (int32_t k = 1; k <= rad; ++k) {
                acc += kw[static_cast<size_t>(k)] * (sr[std::max(x - k, 0)] + sr[std::min(x + k, W - 1)]);
            }
            dr[x] = acc;
        }
    }
    for (int32_t y = 0; y < H; ++y) {
        float* dr = dst.data() + static_cast<size_t>(y) * static_cast<size_t>(W);
        for (int32_t x = 0; x < W; ++x) {
            float acc = kw[0] * tmp[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)];
            for (int32_t k = 1; k <= rad; ++k) {
                const float u = tmp[static_cast<size_t>(std::max(y - k, 0)) * static_cast<size_t>(W) + static_cast<size_t>(x)];
                const float d = tmp[static_cast<size_t>(std::min(y + k, H - 1)) * static_cast<size_t>(W) + static_cast<size_t>(x)];
                acc += kw[static_cast<size_t>(k)] * (u + d);
            }
            dr[x] = acc;
        }
    }
}

static inline float host_median9(float v[9]) {
    std::nth_element(v, v + 4, v + 9);
    return v[4];
}

static inline float host_smoothstep(float lo, float hi, float x) {
    if (!std::isfinite(x)) return 0.0f;
    const float d = std::max(hi - lo, 1e-8f);
    const float t = std::min(std::max((x - lo) / d, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline bool v4_valid_face_roi(const FditFaceRoi& roi) {
    return std::isfinite(roi.x0) && std::isfinite(roi.y0) &&
           std::isfinite(roi.x1) && std::isfinite(roi.y1) &&
           std::isfinite(roi.weight) &&
           (roi.x1 > roi.x0) && (roi.y1 > roi.y0) &&
           (roi.weight >= 0.0f) && (roi.weight <= 1.0f);
}

static inline float host_sample_bilinear(const std::vector<float>& img, int32_t W, int32_t H, float fx, float fy) {
    fx = std::min(std::max(fx, 0.0f), static_cast<float>(W - 1));
    fy = std::min(std::max(fy, 0.0f), static_cast<float>(H - 1));
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const int32_t x1 = std::min(x0 + 1, W - 1);
    const int32_t y1 = std::min(y0 + 1, H - 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const float a = img[static_cast<size_t>(y0) * static_cast<size_t>(W) + static_cast<size_t>(x0)];
    const float b = img[static_cast<size_t>(y0) * static_cast<size_t>(W) + static_cast<size_t>(x1)];
    const float c = img[static_cast<size_t>(y1) * static_cast<size_t>(W) + static_cast<size_t>(x0)];
    const float d = img[static_cast<size_t>(y1) * static_cast<size_t>(W) + static_cast<size_t>(x1)];
    return (a + tx * (b - a)) * (1.0f - ty) + (c + tx * (d - c)) * ty;
}

static double host_nyquist_pct(const std::vector<float>& hp, int32_t W, int32_t H) {
    const int32_t mdim = std::min(W, H);
    size_t N = 16u;
    while (N * 2u <= static_cast<size_t>(mdim) && N * 2u <= 256u) N *= 2u;
    if (mdim < 16) return 0.0;
    const int32_t x0 = (W - static_cast<int32_t>(N)) / 2;
    const int32_t y0 = (H - static_cast<int32_t>(N)) / 2;
    std::vector<double> win(N, 1.0);
    constexpr double kPi = 3.14159265358979323846;
    for (size_t i = 0u; i < N; ++i) {
        win[i] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(N - 1u)));
    }
    std::vector<double> re(N * N, 0.0), im(N * N, 0.0);
    for (size_t y = 0u; y < N; ++y) {
        for (size_t x = 0u; x < N; ++x) {
            const float v = hp[static_cast<size_t>(y0 + static_cast<int32_t>(y)) * static_cast<size_t>(W) +
                               static_cast<size_t>(x0 + static_cast<int32_t>(x))];
            re[y * N + x] = static_cast<double>(std::isfinite(v) ? v : 0.0f) * win[y] * win[x];
        }
    }
    std::vector<double> lr(N), li(N);
    for (size_t y = 0u; y < N; ++y) {
        for (size_t x = 0u; x < N; ++x) { lr[x] = re[y * N + x]; li[x] = im[y * N + x]; }
        fft1d_inplace(lr, li, N);
        for (size_t x = 0u; x < N; ++x) { re[y * N + x] = lr[x]; im[y * N + x] = li[x]; }
    }
    for (size_t x = 0u; x < N; ++x) {
        for (size_t y = 0u; y < N; ++y) { lr[y] = re[y * N + x]; li[y] = im[y * N + x]; }
        fft1d_inplace(lr, li, N);
        for (size_t y = 0u; y < N; ++y) { re[y * N + x] = lr[y]; im[y * N + x] = li[y]; }
    }
    const double invN = 1.0 / static_cast<double>(N);
    double e_tot = 0.0, e_nyq = 0.0;
    for (size_t y = 0u; y < N; ++y) {
        const double fy = (y <= N / 2u ? static_cast<double>(y) : static_cast<double>(y) - static_cast<double>(N)) * invN;
        for (size_t x = 0u; x < N; ++x) {
            const double fx = (x <= N / 2u ? static_cast<double>(x) : static_cast<double>(x) - static_cast<double>(N)) * invN;
            const double fr = std::hypot(fx, fy);
            const double pw = re[y * N + x] * re[y * N + x] + im[y * N + x] * im[y * N + x];
            if (!std::isfinite(pw)) continue;
            if (fr >= 0.05 && fr <= 0.50) e_tot += pw;
            if (fr >= 0.30 && fr <= 0.48) e_nyq += pw;
        }
    }
    return (e_tot > 1e-12) ? (100.0 * e_nyq / e_tot) : 0.0;
}

static bool compute_v4_ws_layout(
    int32_t in_w, int32_t in_h, int32_t out_w, int32_t out_h,
    size_t& o_planes, size_t& plane_b, size_t& o_st, size_t& o_st_tmp,
    size_t& o_rgb_mid, size_t& o_coarse, size_t& cplane_b,
    size_t& o_stats, size_t& mks_ws, size_t& total_bytes)
{
    if (in_w <= 0 || in_h <= 0 || out_w <= 0 || out_h <= 0 ||
        in_w > kV4MaxDim || in_h > kV4MaxDim || out_w > kV4MaxDim || out_h > kV4MaxDim) {
        return false;
    }
    size_t np_in = 0u, np_out = 0u;
    if (!v4_safe_mul(static_cast<size_t>(in_w), static_cast<size_t>(in_h), np_in) ||
        !v4_safe_mul(static_cast<size_t>(out_w), static_cast<size_t>(out_h), np_out)) {
        return false;
    }
    const size_t np_max = std::max(np_in, np_out);
    size_t pb_raw = 0u, stb_raw = 0u, stb = 0u;
    if (!v4_safe_mul(np_max, sizeof(float), pb_raw) || !v4_safe_align256(pb_raw, plane_b) ||
        !v4_safe_mul(np_max, sizeof(uint2), stb_raw) || !v4_safe_align256(stb_raw, stb)) {
        return false;
    }
    /* 9 FP32 planes + 2 uint2 (half4) planes — also aliases mks_ws cleanly during Stage 7! */
    size_t p_region = 0u;
    if (!v4_safe_mul(plane_b, 9u, p_region)) return false;
    o_planes = 0u;
    o_st = p_region;
    if (!v4_safe_add(o_st, stb, o_st_tmp)) return false;
    size_t end_planes = 0u;
    if (!v4_safe_add(o_st_tmp, stb, end_planes)) return false;

    const bool do_resize = (in_w != out_w || in_h != out_h);
    mks_ws = do_resize ? fdit_resize_mks2021_ws_bytes(in_w, in_h, out_w, out_h) : 0u;
    if (do_resize && mks_ws == 0u) return false;
    const size_t shared_region = std::max(end_planes, mks_ws);

    size_t cur = 0u;
    if (!v4_safe_align256(shared_region, cur)) return false;
    o_rgb_mid = cur;
    size_t rgb_mid_raw = 0u, rgb_mid_b = 0u;
    if (!v4_safe_mul(np_in, 3u * sizeof(float), rgb_mid_raw) || !v4_safe_align256(rgb_mid_raw, rgb_mid_b) ||
        !v4_safe_add(cur, rgb_mid_b, cur)) {
        return false;
    }

    const int32_t cw = std::max(1, (in_w + 3) / 4);
    const int32_t ch = std::max(1, (in_h + 3) / 4);
    size_t nc = 0u, cpb_raw = 0u, c_tot = 0u;
    if (!v4_safe_mul(static_cast<size_t>(cw), static_cast<size_t>(ch), nc) ||
        !v4_safe_mul(nc, sizeof(float), cpb_raw) || !v4_safe_align256(cpb_raw, cplane_b) ||
        !v4_safe_mul(cplane_b, 13u, c_tot)) {
        return false;
    }
    o_coarse = cur;
    if (!v4_safe_add(cur, c_tot, cur)) return false;
    o_stats = cur;
    /* Stats block: wb(32B) + gains(16B) + 7 histograms (7*1024B) + sigmas(32B) + skin_sum(16B) + 64 ROIs */
    const size_t stats_b = 16384u;
    if (!v4_safe_add(cur, stats_b, cur) || !v4_safe_align256(cur, total_bytes)) return false;
    return true;
}

} /* namespace */

extern "C" {

FDIT_API void fdit_optical_v4_default_config(FditOpticalV4Config* cfg, int32_t preset) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    const bool is_v3 = (preset == FDIT_OPT_PRESET_V3_FAST);

    cfg->input_is_srgb             = 0;
    cfg->output_as_srgb            = 0;
    cfg->x_offset                  = 0;
    cfg->y_offset                  = 0;

    cfg->enable_despike            = 1;
    cfg->despike_dgr_thresh        = 14.0f / 255.0f;
    cfg->despike_dgb_thresh        = 6.0f / 255.0f;

    /* [V4.1 Fix #1] Structure tensor + orthogonal weave/corner thresholds */
    cfg->st_sigma_d                = 0.7f;
    cfg->st_sigma_i                = 1.6f;
    cfg->coh_e_lo                  = 0.008f;
    cfg->coh_e_hi                  = 0.026f;
    cfg->edge_e_lo                 = 0.022f;
    cfg->edge_e_hi                 = 0.052f;
    cfg->corner_lam2_lo            = 0.0022f;
    cfg->corner_lam2_hi            = 0.0075f;
    cfg->corner_ratio_lo           = 0.28f;
    cfg->corner_ratio_hi           = 0.55f;
    cfg->weave_ortho_lo            = 1.35f;
    cfg->weave_ortho_hi            = 2.40f;

    /* [V4.1 Fix #6] Guided chroma NR + low-freq lock sig_low=9.0 + moire floor=0.60 */
    cfg->enable_chroma_filter      = 1;
    cfg->guided_radius             = 3;
    cfg->guided_eps                = 0.0018f;
    cfg->chroma_lock_sigma         = 9.0f;
    cfg->chroma_moire_strength     = 0.85f;
    cfg->chroma_moire_floor        = 0.60f;
    cfg->chroma_accent_protect     = 1.0f;

    /* [V4.1 Fix #1 & #5] Single-pass A-Trous BayesShrink + porcelain-free skin gains */
    cfg->enable_wavelet_denoise    = 1;
    cfg->d2_sigma_mult             = 1.15f;
    cfg->d2_thresh_cap             = 0.045f;
    cfg->subject_d2_gain           = 0.55f;
    cfg->subject_d2_cap            = 0.55f;
    cfg->skin_d2_gain              = 0.24f;
    cfg->skin_d3_gain              = 0.18f;
    cfg->skin_d1_gain              = 0.0f;
    cfg->bokeh_d2_max              = 0.95f;
    cfg->d1_bokeh_gain             = 0.08f;
    cfg->subject_d3_gain           = 0.35f;
    cfg->bokeh_d3_max              = 0.95f;

    /* [V4.1 Fix #3] Auto-WB skin wedge + 0.32 area damper */
    cfg->skin_mode                 = FDIT_SKIN_AUTO_WB;
    cfg->skin_wb_strength          = 0.85f;
    cfg->skin_area_cap             = 0.32f;
    cfg->face_rois                 = nullptr;
    cfg->num_face_rois             = 0;

    /* [V4.1 Fix #4] De-stacked MKS2021 + RL defaults */
    cfg->mks_ar_strength           = 1.0f;
    cfg->mks_ar_overshoot          = 0.014f;

    cfg->enable_rl                 = 1;
    cfg->rl_iters                  = 2;
    cfg->rl_sigma                  = is_v3 ? 0.58f : 0.45f;
    cfg->rl_noise_lo_mult          = 2.0f;
    cfg->rl_noise_hi_mult          = 5.0f;
    cfg->rl_halo_cap               = 0.028f;
    cfg->rl_halo_span_frac         = 0.14f;
    cfg->rl_strength               = 1.0f;

    /* [V4.1 Fix #5] Perceptually calibrated Bayer shot noise (Y^0.62, <=8% chroma) */
    cfg->enable_bayer_noise        = 1;
    cfg->noise_sigma_0             = 0.0068f;
    cfg->noise_gamma               = 0.62f;
    cfg->noise_read_floor          = 0.004f;
    cfg->noise_gain_r              = 1.05f;
    cfg->noise_gain_g              = 0.70f;
    cfg->noise_gain_b              = 1.25f;
    cfg->noise_luma_frac           = 0.92f;
    cfg->noise_bokeh_mult          = 0.75f;
    cfg->noise_skin_mult           = 1.10f;
    cfg->noise_seed                = 101u;

    /* [V4.1 Fix #2] Soft linear highlight shoulder above Y = 0.90 */
    cfg->highlight_shoulder_enable = 1;
    cfg->highlight_shoulder_knee   = 0.90f;

    /* [V4.2] Baked V4.2-balanced 3D-Pop default; V4.2-leica-pop preset; V41_LEGACY = 0-ULP V4.1! */
    const bool is_leica  = (preset == FDIT_OPT_PRESET_V42_LEICA_POP);
    const bool is_legacy = (preset == FDIT_OPT_PRESET_V41_LEGACY);
    cfg->enable_3dpop              = is_legacy ? 0 : 1;
    cfg->pop_strength              = is_legacy ? 0.0f : 1.0f;
    cfg->pop_k_b3                  = is_leica ? 0.4719f : 0.2866f;
    cfg->pop_k_b4                  = is_leica ? 0.1239f : 0.0681f;
    cfg->pop_toe_s                 = is_leica ? 0.0891f : 0.0781f;
    cfg->pop_halo_cap              = is_leica ? 0.048f  : 0.040f;
    cfg->pop_skin_mult             = 0.25f;
}

FDIT_API size_t fdit_resize_mks2021_ws_bytes(int32_t in_w, int32_t in_h, int32_t out_w, int32_t out_h) {
    if (in_w <= 0 || in_h <= 0 || out_w <= 0 || out_h <= 0 ||
        in_w > kV4MaxDim || in_h > kV4MaxDim || out_w > kV4MaxDim || out_h > kV4MaxDim) {
        return 0u;
    }
    if (static_cast<int64_t>(in_w) > 64LL * static_cast<int64_t>(out_w) ||
        static_cast<int64_t>(in_h) > 64LL * static_cast<int64_t>(out_h)) {
        return 0u;
    }
    if (in_w == out_w && in_h == out_h) return 256u;
    size_t tv_b = 0u, out_b = 0u, a0 = 0u, a1 = 0u, tot = 0u;
    if (!v4_safe_mul(static_cast<size_t>(out_h), static_cast<size_t>(in_w), tv_b) ||
        !v4_safe_mul(tv_b, 3u * sizeof(float), tv_b) ||
        !v4_safe_mul(static_cast<size_t>(out_h), static_cast<size_t>(out_w), out_b) ||
        !v4_safe_mul(out_b, 3u * sizeof(float), out_b) ||
        !v4_safe_align256(tv_b, a0) ||
        !v4_safe_add(a0, out_b, a1) ||
        !v4_safe_align256(a1, a1) ||
        !v4_safe_add(a1, out_b, tot) ||
        !v4_safe_align256(tot, tot)) {
        return 0u;
    }
    return tot;
}

FDIT_API int32_t fdit_resize_mks2021_linear_f32(
    const float* d_in_rgb_f32,
    int32_t in_w,
    int32_t in_h,
    float* d_out_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    float ar_strength,
    float ar_overshoot,
    void* d_ws,
    size_t ws_bytes,
    cudaStream_t stream)
{
    try {
        if (!d_in_rgb_f32 || !d_out_rgb_f32) return FDIT_OPT_ERR_ARG;
        if ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(d_out_rgb_f32) & 3u) != 0u ||
            (d_ws != nullptr && (reinterpret_cast<uintptr_t>(d_ws) & 15u) != 0u)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (!std::isfinite(ar_strength) || ar_strength < 0.0f || ar_strength > 1.0f ||
            !std::isfinite(ar_overshoot) || ar_overshoot < 0.0f) {
            return FDIT_OPT_ERR_ARG;
        }
        const size_t need = fdit_resize_mks2021_ws_bytes(in_w, in_h, out_w, out_h);
        if (need == 0u) return FDIT_OPT_ERR_ARG;
        size_t in_b = 0u, out_b = 0u;
        if (!v4_safe_mul(static_cast<size_t>(in_w), static_cast<size_t>(in_h), in_b) ||
            !v4_safe_mul(in_b, 3u * sizeof(float), in_b) ||
            !v4_safe_mul(static_cast<size_t>(out_w), static_cast<size_t>(out_h), out_b) ||
            !v4_safe_mul(out_b, 3u * sizeof(float), out_b)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (ptr_ranges_overlap(d_in_rgb_f32, in_b, d_out_rgb_f32, out_b)) return FDIT_OPT_ERR_ARG;

        void* owned = nullptr;
        struct WsGuard {
            void*& p; cudaStream_t s; bool synced;
            ~WsGuard() {
                if (p) {
                    if (!synced) (void)cudaStreamSynchronize(s);
                    cudaFree(p); p = nullptr;
                }
            }
        } wg{owned, stream, false};

        uint8_t* base = nullptr;
        if (d_ws) {
            if (ws_bytes < need) return FDIT_OPT_ERR_ARG;
            if (ptr_ranges_overlap(d_ws, need, d_in_rgb_f32, in_b) ||
                ptr_ranges_overlap(d_ws, need, d_out_rgb_f32, out_b)) {
                return FDIT_OPT_ERR_ARG;
            }
            base = static_cast<uint8_t*>(d_ws);
        } else if (in_w != out_w || in_h != out_h) {
            if (cudaMalloc(&owned, need) != cudaSuccess) return FDIT_OPT_ERR_OOM;
            base = static_cast<uint8_t*>(owned);
        }

        const int32_t rc = launch_mks2021_internal(
            d_in_rgb_f32, in_w, in_h, d_out_rgb_f32, out_w, out_h,
            ar_strength, ar_overshoot, base, stream);
        if (owned) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            wg.synced = true;
            if (rc != FDIT_OPT_OK) return rc;
            if (se != cudaSuccess) return FDIT_OPT_ERR_CUDA;
        }
        return rc;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

FDIT_API size_t fdit_darkroom_optical_v4_ws_bytes(
    int32_t in_w, int32_t in_h, int32_t out_w, int32_t out_h)
{
    size_t o_p, pb, o_st, o_stt, o_rm, o_c, cpb, o_s, mks, tot = 0u;
    if (!compute_v4_ws_layout(in_w, in_h, out_w, out_h,
                              o_p, pb, o_st, o_stt, o_rm, o_c, cpb, o_s, mks, tot)) {
        return 0u;
    }
    return tot;
}

FDIT_API int32_t fdit_darkroom_optical_v4_f32(
    const float* d_in_rgb_f32,
    int32_t in_w,
    int32_t in_h,
    const float* d_optional_ref_rgb_f32,
    int32_t ref_w,
    int32_t ref_h,
    float* d_out_rgb_f32,
    int32_t out_w,
    int32_t out_h,
    const FditOpticalV4Config* cfg_in,
    void* d_ws,
    size_t ws_bytes,
    cudaStream_t stream)
{
    try {
        if (!d_in_rgb_f32 || !d_out_rgb_f32) return FDIT_OPT_ERR_ARG;
        if ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(d_out_rgb_f32) & 3u) != 0u ||
            (d_optional_ref_rgb_f32 != nullptr && (reinterpret_cast<uintptr_t>(d_optional_ref_rgb_f32) & 3u) != 0u) ||
            (d_ws != nullptr && (reinterpret_cast<uintptr_t>(d_ws) & 15u) != 0u)) {
            return FDIT_OPT_ERR_ARG;
        }
        const bool do_resize = (in_w != out_w || in_h != out_h);
        size_t o_p = 0u, pb = 0u, o_st = 0u, o_stt = 0u, o_rm = 0u;
        size_t o_c = 0u, cpb = 0u, o_s = 0u, mks_ws = 0u, need = 0u;
        if (!compute_v4_ws_layout(in_w, in_h, out_w, out_h,
                                  o_p, pb, o_st, o_stt, o_rm, o_c, cpb, o_s, mks_ws, need)) {
            return FDIT_OPT_ERR_ARG;
        }
        size_t in_b = 0u, out_b = 0u, ref_b = 0u;
        if (!v4_safe_mul(static_cast<size_t>(in_w), static_cast<size_t>(in_h), in_b) ||
            !v4_safe_mul(in_b, 3u * sizeof(float), in_b) ||
            !v4_safe_mul(static_cast<size_t>(out_w), static_cast<size_t>(out_h), out_b) ||
            !v4_safe_mul(out_b, 3u * sizeof(float), out_b)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (d_in_rgb_f32 != d_out_rgb_f32 &&
            ptr_ranges_overlap(d_in_rgb_f32, in_b, d_out_rgb_f32, out_b)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (do_resize && d_in_rgb_f32 == d_out_rgb_f32) return FDIT_OPT_ERR_ARG;
        if (d_optional_ref_rgb_f32) {
            if (ref_w <= 0 || ref_h <= 0 || ref_w > kV4MaxDim || ref_h > kV4MaxDim) return FDIT_OPT_ERR_ARG;
            if (!v4_safe_mul(static_cast<size_t>(ref_w), static_cast<size_t>(ref_h), ref_b) ||
                !v4_safe_mul(ref_b, 3u * sizeof(float), ref_b)) {
                return FDIT_OPT_ERR_ARG;
            }
            if (ptr_ranges_overlap(d_optional_ref_rgb_f32, ref_b, d_out_rgb_f32, out_b)) {
                return FDIT_OPT_ERR_ARG;
            }
        }

        FditOpticalV4Config cfg{};
        fdit_optical_v4_default_config(
            &cfg, do_resize ? FDIT_OPT_PRESET_V41_SUPERSAMPLE : FDIT_OPT_PRESET_V3_FAST);
        if (cfg_in) cfg = *cfg_in;

        /* Validate all scalar floats for finiteness & safe ranges. */
        if (!std::isfinite(cfg.despike_dgr_thresh) || !std::isfinite(cfg.despike_dgb_thresh) ||
            !std::isfinite(cfg.st_sigma_d) || !std::isfinite(cfg.st_sigma_i) ||
            !std::isfinite(cfg.coh_e_lo) || !std::isfinite(cfg.coh_e_hi) ||
            !std::isfinite(cfg.edge_e_lo) || !std::isfinite(cfg.edge_e_hi) ||
            !std::isfinite(cfg.corner_lam2_lo) || !std::isfinite(cfg.corner_lam2_hi) ||
            !std::isfinite(cfg.corner_ratio_lo) || !std::isfinite(cfg.corner_ratio_hi) ||
            !std::isfinite(cfg.weave_ortho_lo) || !std::isfinite(cfg.weave_ortho_hi) ||
            !std::isfinite(cfg.guided_eps) || !std::isfinite(cfg.chroma_lock_sigma) ||
            !std::isfinite(cfg.chroma_moire_strength) || !std::isfinite(cfg.chroma_moire_floor) ||
            !std::isfinite(cfg.chroma_accent_protect) ||
            !std::isfinite(cfg.d2_sigma_mult) || !std::isfinite(cfg.d2_thresh_cap) ||
            !std::isfinite(cfg.subject_d2_gain) || !std::isfinite(cfg.subject_d2_cap) ||
            !std::isfinite(cfg.skin_d2_gain) || !std::isfinite(cfg.skin_d3_gain) ||
            !std::isfinite(cfg.skin_d1_gain) || !std::isfinite(cfg.bokeh_d2_max) ||
            !std::isfinite(cfg.d1_bokeh_gain) || !std::isfinite(cfg.subject_d3_gain) ||
            !std::isfinite(cfg.bokeh_d3_max) || !std::isfinite(cfg.skin_wb_strength) ||
            !std::isfinite(cfg.skin_area_cap) ||
            !std::isfinite(cfg.mks_ar_strength) || !std::isfinite(cfg.mks_ar_overshoot) ||
            !std::isfinite(cfg.rl_sigma) || !std::isfinite(cfg.rl_noise_lo_mult) ||
            !std::isfinite(cfg.rl_noise_hi_mult) || !std::isfinite(cfg.rl_halo_cap) ||
            !std::isfinite(cfg.rl_halo_span_frac) || !std::isfinite(cfg.rl_strength) ||
            !std::isfinite(cfg.noise_sigma_0) || !std::isfinite(cfg.noise_gamma) ||
            !std::isfinite(cfg.noise_read_floor) ||
            !std::isfinite(cfg.noise_gain_r) || !std::isfinite(cfg.noise_gain_g) ||
            !std::isfinite(cfg.noise_gain_b) || !std::isfinite(cfg.noise_luma_frac) ||
            !std::isfinite(cfg.noise_bokeh_mult) || !std::isfinite(cfg.noise_skin_mult) ||
            !std::isfinite(cfg.highlight_shoulder_knee) ||
            !std::isfinite(cfg.pop_strength) || !std::isfinite(cfg.pop_k_b3) ||
            !std::isfinite(cfg.pop_k_b4) || !std::isfinite(cfg.pop_toe_s) ||
            !std::isfinite(cfg.pop_halo_cap) || !std::isfinite(cfg.pop_skin_mult)) {
            return FDIT_OPT_ERR_ARG;
        }
        if (cfg.despike_dgr_thresh < 0.0f || cfg.despike_dgb_thresh < 0.0f ||
            cfg.st_sigma_d < 0.0f || cfg.st_sigma_i < 0.0f ||
            cfg.coh_e_lo < 0.0f || cfg.coh_e_hi < 0.0f ||
            cfg.edge_e_lo < 0.0f || cfg.edge_e_hi < 0.0f ||
            cfg.corner_lam2_lo < 0.0f || cfg.corner_lam2_hi < 0.0f ||
            cfg.corner_ratio_lo < 0.0f || cfg.corner_ratio_hi < 0.0f ||
            cfg.weave_ortho_lo < 0.0f || cfg.weave_ortho_hi < 0.0f ||
            cfg.guided_eps < 0.0f || cfg.chroma_lock_sigma < 0.0f ||
            cfg.chroma_moire_strength < 0.0f || cfg.chroma_moire_floor < 0.0f ||
            cfg.chroma_accent_protect < 0.0f ||
            cfg.d2_sigma_mult < 0.0f || cfg.d2_thresh_cap < 0.0f ||
            cfg.subject_d2_gain < 0.0f || cfg.subject_d2_cap < 0.0f ||
            cfg.skin_d2_gain < 0.0f || cfg.skin_d3_gain < 0.0f ||
            cfg.skin_d1_gain < 0.0f || cfg.bokeh_d2_max < 0.0f ||
            cfg.d1_bokeh_gain < 0.0f || cfg.subject_d3_gain < 0.0f ||
            cfg.bokeh_d3_max < 0.0f || cfg.skin_wb_strength < 0.0f ||
            cfg.skin_area_cap < 0.0f ||
            cfg.rl_sigma < 0.0f || cfg.rl_noise_lo_mult < 0.0f ||
            cfg.rl_noise_hi_mult < 0.0f || cfg.rl_halo_cap < 0.0f ||
            cfg.rl_halo_span_frac < 0.0f || cfg.rl_strength < 0.0f ||
            cfg.noise_sigma_0 < 0.0f || cfg.noise_gamma < 0.0f || cfg.noise_gamma > 4.0f ||
            cfg.noise_read_floor < 0.0f ||
            cfg.noise_gain_r < 0.0f || cfg.noise_gain_g < 0.0f || cfg.noise_gain_b < 0.0f ||
            cfg.noise_luma_frac < 0.0f || cfg.noise_bokeh_mult < 0.0f || cfg.noise_skin_mult < 0.0f ||
            cfg.highlight_shoulder_knee < 0.0f ||
            cfg.pop_strength < 0.0f || cfg.pop_strength > 2.0f ||
            cfg.pop_k_b3 < 0.0f || cfg.pop_k_b4 < 0.0f ||
            cfg.pop_toe_s < 0.0f || cfg.pop_toe_s > 0.5f ||
            cfg.pop_halo_cap < 0.0f ||
            cfg.pop_skin_mult < 0.0f || cfg.pop_skin_mult > 1.0f) {
            return FDIT_OPT_ERR_ARG;
        }
        if (cfg.skin_mode < FDIT_SKIN_OFF || cfg.skin_mode > FDIT_SKIN_FACE_ROI) return FDIT_OPT_ERR_ARG;
        if (cfg.skin_mode == FDIT_SKIN_FACE_ROI) {
            if (cfg.num_face_rois < 0 || cfg.num_face_rois > kV4MaxRois) return FDIT_OPT_ERR_ARG;
            if (cfg.num_face_rois > 0 && !cfg.face_rois) return FDIT_OPT_ERR_ARG;
            for (int32_t r = 0; r < cfg.num_face_rois; ++r) {
                if (!v4_valid_face_roi(cfg.face_rois[r])) return FDIT_OPT_ERR_ARG;
            }
        }
        if (cfg.rl_iters < 0 || cfg.rl_iters > 8) return FDIT_OPT_ERR_ARG;
        if (cfg.mks_ar_strength < 0.0f || cfg.mks_ar_strength > 1.0f || cfg.mks_ar_overshoot < 0.0f) {
            return FDIT_OPT_ERR_ARG;
        }
        const int32_t g_rad = std::min(6, std::max(1, cfg.guided_radius));

        void* owned = nullptr;
        struct WsGuard {
            void*& p; cudaStream_t s; bool synced;
            ~WsGuard() {
                if (p) {
                    if (!synced) (void)cudaStreamSynchronize(s);
                    cudaFree(p); p = nullptr;
                }
            }
        } wg{owned, stream, false};

        uint8_t* base = nullptr;
        if (d_ws) {
            if (ws_bytes < need) return FDIT_OPT_ERR_ARG;
            if (ptr_ranges_overlap(d_ws, need, d_in_rgb_f32, in_b) ||
                ptr_ranges_overlap(d_ws, need, d_out_rgb_f32, out_b) ||
                (d_optional_ref_rgb_f32 && ptr_ranges_overlap(d_ws, need, d_optional_ref_rgb_f32, ref_b))) {
                return FDIT_OPT_ERR_ARG;
            }
            base = static_cast<uint8_t*>(d_ws);
        } else {
            if (cudaMalloc(&owned, need) != cudaSuccess) return FDIT_OPT_ERR_OOM;
            base = static_cast<uint8_t*>(owned);
        }

        /* Slice workspace pointers (zero aliasing across live ranges!). */
        auto pf = [&](size_t idx) -> float* { return reinterpret_cast<float*>(base + o_p + idx * pb); };
        float* p_L0 = pf(0u);
        float* p_a0 = pf(1u);
        float* p_b0 = pf(2u);
        float* p_t1 = pf(3u);
        float* p_t2 = pf(4u);
        float* p_t3 = pf(5u);
        float* p_t4 = pf(6u);
        float* p_t5 = pf(7u);
        float* p_t6 = pf(8u);
        uint2* p_st     = reinterpret_cast<uint2*>(base + o_st);
        uint2* p_st_tmp = reinterpret_cast<uint2*>(base + o_stt);
        float* p_rgb_mid = reinterpret_cast<float*>(base + o_rm);

        auto cf = [&](size_t idx) -> float* { return reinterpret_cast<float*>(base + o_c + idx * cpb); };
        float* c_L     = cf(0u);
        float* c_a     = cf(1u);
        float* c_b     = cf(2u);
        float* c_E     = cf(3u);
        float* c_aref  = cf(4u);
        float* c_bref  = cf(5u);
        float* c_focus = cf(6u);
        float* c_skin  = cf(7u);
        float* c_tmp1  = cf(8u);
        float* c_tmp2  = cf(9u);
        float* c_vd1   = cf(10u);
        float* c_vd2   = cf(11u);
        float* c_vd3   = cf(12u);

        uint8_t* sb = base + o_s;
        float*    d_wb       = reinterpret_cast<float*>(sb + 0u);     /* 32 B */
        float*    d_wb_gains = reinterpret_cast<float*>(sb + 256u);   /* 16 B */
        float*    d_sigmas   = reinterpret_cast<float*>(sb + 512u);   /* 32 B */
        float*    d_skin_sum = reinterpret_cast<float*>(sb + 768u);   /* 16 B */
        uint32_t* d_he       = reinterpret_cast<uint32_t*>(sb + 1024u);
        uint32_t* d_he_all   = reinterpret_cast<uint32_t*>(sb + 2048u);
        uint32_t* d_hd1      = reinterpret_cast<uint32_t*>(sb + 3072u);
        uint32_t* d_hd2      = reinterpret_cast<uint32_t*>(sb + 4096u);
        uint32_t* d_hd3      = reinterpret_cast<uint32_t*>(sb + 5120u);
        uint32_t* d_hd2_bk   = reinterpret_cast<uint32_t*>(sb + 6144u);
        uint32_t* d_hd1_bk   = reinterpret_cast<uint32_t*>(sb + 7168u);
        uint32_t* d_hd3_bk   = reinterpret_cast<uint32_t*>(sb + 8192u);
        FditFaceRoi* d_rois  = reinterpret_cast<FditFaceRoi*>(sb + 9216u);

        if (cudaMemsetAsync(sb, 0, 9216u, stream) != cudaSuccess) return FDIT_OPT_ERR_CUDA;
        if (cfg.skin_mode == FDIT_SKIN_FACE_ROI && cfg.num_face_rois > 0) {
            if (cudaMemcpyAsync(d_rois, cfg.face_rois,
                                static_cast<size_t>(cfg.num_face_rois) * sizeof(FditFaceRoi),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
        }

        const int32_t cw = std::max(1, (in_w + 3) / 4);
        const int32_t ch = std::max(1, (in_h + 3) / 4);
        const int32_t nc = cw * ch;
        const float scale = static_cast<float>(in_w) / static_cast<float>(out_w);

        const dim3 b32x8(32u, 8u);
        const dim3 g_in(static_cast<uint32_t>((in_w + 31) / 32), static_cast<uint32_t>((in_h + 7) / 8));
        const dim3 g_out(static_cast<uint32_t>((out_w + 31) / 32), static_cast<uint32_t>((out_h + 7) / 8));
        const dim3 b16(16u, 16u);
        const dim3 g_c(static_cast<uint32_t>((cw + 15) / 16), static_cast<uint32_t>((ch + 15) / 16));

        /* Stage 0+1: Ingest linear RGB + optional inline isolated 8N despike + Oklab + WB sums. */
        v4_ingest_oklab_wb_kernel<<<g_in, b32x8, 0, stream>>>(
            d_in_rgb_f32, p_L0, p_a0, p_b0,
            (cfg.skin_mode == FDIT_SKIN_AUTO_WB) ? d_wb : nullptr,
            in_w, in_h, cfg.input_is_srgb != 0 ? 1 : 0, cfg.enable_despike != 0 ? 1 : 0,
            cfg.despike_dgr_thresh, cfg.despike_dgb_thresh);
        v4_finalize_wb_kernel<<<1u, 1u, 0, stream>>>(
            d_wb, d_wb_gains, cfg.skin_mode == FDIT_SKIN_AUTO_WB ? 1 : 0, cfg.skin_wb_strength);

        /* Stage 2: Structure Tensor (sigma_d, sigma_i) + corner-weave + P_ortho numerator. */
        const V4Gauss5 gd_k = make_gauss5(std::max(cfg.st_sigma_d, 0.35f));
        float dd1 = 0.0f, dd2 = 0.0f;
        make_gderiv5(cfg.st_sigma_d, dd1, dd2);
        const V4Gauss7 gi_k = make_gauss7(std::max(cfg.st_sigma_i, 0.5f));
        if (fdit_optical_v4_use_legacy()) {
            v4_gderiv_x_smooth_y_kernel<<<g_in, b32x8, 0, stream>>>(p_L0, p_t1, p_t2, in_w, in_h, gd_k, dd1, dd2);
            v4_gderiv_finish_v_kernel<<<g_in, b32x8, 0, stream>>>(p_t1, p_t2, p_t4, p_t5, in_w, in_h, gd_k, dd1, dd2);
            v4_st_horiz_kernel<<<g_in, b32x8, 0, stream>>>(p_t4, p_t5, p_t1, p_t2, p_t3, p_st_tmp, in_w, in_h, gi_k);
            v4_st_vert_eigen_kernel<<<g_in, b32x8, 0, stream>>>(
                p_t1, p_t2, p_t3, p_st_tmp, p_st, in_w, in_h, gi_k,
                cfg.coh_e_lo, cfg.coh_e_hi,
                cfg.corner_lam2_lo, cfg.corner_lam2_hi,
                cfg.corner_ratio_lo, cfg.corner_ratio_hi);
        } else {
            /* [W31r] Fused 2D H+V SMEM: 4 launches -> 2 (kills p_t1..p_t3/p_st_tmp traffic!). */
            const dim3 g_st(gv4_tile_grid(in_w, in_h, 32));
            v4_gderiv_2d_sol_kernel<0><<<g_st, b32x8, 0, stream>>>(p_L0, p_t4, p_t5, in_w, in_h, gd_k, dd1, dd2);
            const dim3 g_ste(gv4_tile_grid(in_w, in_h, 16));
            v4_st_eigen_2d_sol_kernel<0><<<g_ste, b32x8, 0, stream>>>(
                p_t4, p_t5, p_st, in_w, in_h, gi_k,
                cfg.coh_e_lo, cfg.coh_e_hi,
                cfg.corner_lam2_lo, cfg.corner_lam2_hi,
                cfg.corner_ratio_lo, cfg.corner_ratio_hi);
        }

        /* Stage 2b: Coarse 4x pyramid -> m_focus, w_skin (Fix #3), low-freq chroma (Fix #6). */
        v4_ds4_lab_e_kernel<<<g_c, b16, 0, stream>>>(p_L0, p_a0, p_b0, p_st, c_L, c_a, c_b, c_E, in_w, in_h, cw, ch);
        /* CoC focus envelope */
        v4_coarse_focus_grad_kernel<<<g_c, b16, 0, stream>>>(c_L, c_E, c_vd1, cw, ch, scale);
        if (launch_gauss_coarse(c_vd1, c_tmp1, c_vd2, cw, ch, 5.0f * scale, stream) != cudaSuccess ||
            launch_gauss_coarse(c_vd1, c_tmp1, c_vd3, cw, ch, 12.0f * scale, stream) != cudaSuccess ||
            launch_gauss_coarse(c_L,   c_tmp1, c_tmp2, cw, ch, 4.0f * scale, stream) != cudaSuccess) {
            return FDIT_OPT_ERR_CUDA;
        }
        v4_coarse_focus_combine_kernel<<<static_cast<uint32_t>((nc + 255) / 256), 256u, 0, stream>>>(
            c_vd2, c_vd3, c_tmp2, c_E, c_focus, nc);

        /* Skin mask (OFF / AUTO_WB / FACE_ROI) + auto-fallback 0.32 area damper */
        v4_coarse_skin_raw_kernel<<<g_c, b16, 0, stream>>>(
            c_L, c_a, c_b, c_E, d_wb_gains, d_rois, cfg.num_face_rois,
            c_tmp2, (cfg.skin_mode == FDIT_SKIN_AUTO_WB) ? d_skin_sum : nullptr,
            cw, ch, in_w, in_h, out_w, out_h, cfg.skin_mode);
        if (cfg.skin_mode == FDIT_SKIN_AUTO_WB) {
            if (launch_gauss_coarse(c_tmp2, c_tmp1, c_skin, cw, ch, 1.125f * scale, stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
            v4_skin_area_damp_kernel<<<static_cast<uint32_t>((nc + 255) / 256), 256u, 0, stream>>>(
                c_skin, d_skin_sum, nc, cfg.skin_area_cap);
        } else {
            if (cudaMemcpyAsync(c_skin, c_tmp2, static_cast<size_t>(nc) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
        }

        /* Stage 5: 3-level A-Trous B3-spline wavelet + Q25 MAD BayesShrink (single pass!). */
        const double sig_d_low_cd = (static_cast<double>(cfg.chroma_lock_sigma) * static_cast<double>(scale)) * 0.25;
        const float sig_d_low_c = std::max(0.25f, static_cast<float>(std::min(sig_d_low_cd, 1e38)));
        /* Always compute sig_d1..d3 so RL noise gate gets true image noise floor even if wavelet=0! */
        if (fdit_optical_v4_use_legacy()) {
            v4_atrous_h_kernel<<<g_in, b32x8, 0, stream>>>(p_L0, p_t4, in_w, in_h, 1);
            v4_atrous_v_kernel<<<g_in, b32x8, 0, stream>>>(p_t4, p_t1, in_w, in_h, 1); /* c1 */
            v4_atrous_h_kernel<<<g_in, b32x8, 0, stream>>>(p_t1, p_t4, in_w, in_h, 2);
            v4_atrous_v_kernel<<<g_in, b32x8, 0, stream>>>(p_t4, p_t2, in_w, in_h, 2); /* c2 */
            v4_atrous_h_kernel<<<g_in, b32x8, 0, stream>>>(p_t2, p_t4, in_w, in_h, 4);
            v4_atrous_v_kernel<<<g_in, b32x8, 0, stream>>>(p_t4, p_t3, in_w, in_h, 4); /* c3 */
        } else {
            /* [W31r] Fused 2D H+V SMEM A-Trous: 6 launches -> 3 (kills p_t4 traffic!). */
            const dim3 g_at(gv4_tile_grid(in_w, in_h, 16));
            v4_atrous_2d_sol_kernel<1><<<g_at, b32x8, 0, stream>>>(p_L0, p_t1, in_w, in_h); /* c1 */
            v4_atrous_2d_sol_kernel<2><<<g_at, b32x8, 0, stream>>>(p_t1, p_t2, in_w, in_h); /* c2 */
            v4_atrous_2d_sol_kernel<4><<<g_at, b32x8, 0, stream>>>(p_t2, p_t3, in_w, in_h); /* c3 */
        }

        const dim3 g_in_h2(static_cast<uint32_t>(((in_w + 1) / 2 + 31) / 32),
                           static_cast<uint32_t>(((in_h + 1) / 2 + 7) / 8));
        if (fdit_optical_v4_use_legacy()) {
            v4_hist_e_flat_kernel<<<g_in_h2, b32x8, 0, stream>>>(
                p_L0, p_st, d_he, d_he_all, in_w, in_h, cfg.edge_e_lo, cfg.edge_e_hi);
            v4_solve_eq25_kernel<<<1u, 1u, 0, stream>>>(d_he, d_he_all, d_sigmas);
            v4_hist_mad_q25_kernel<<<g_in_h2, b32x8, 0, stream>>>(
                p_L0, p_t1, p_t2, p_t3, p_st, c_focus, d_sigmas,
                d_hd1, d_hd2, d_hd3, d_hd2_bk, d_hd1_bk, d_hd3_bk,
                in_w, in_h, cw, ch, cfg.edge_e_lo, cfg.edge_e_hi);
        } else {
            /* [W31r] Privatized SMEM histograms: grid-stride across up to 144
             * CTAs over the exact legacy stride-2 pixel set -> 0-ULP exact
             * integer counts, flushed once per block. */
            const uint32_t nh_e = static_cast<uint32_t>(((in_w + 1) / 2) * ((in_h + 1) / 2));
            const uint32_t g_hist_e = std::min((nh_e + 4095u) / 4096u, 144u);
            v4_hist_e_flat_sol_kernel<0><<<g_hist_e, 256u,
                static_cast<size_t>(2u * kV4HistBins) * sizeof(uint32_t), stream>>>(
                p_L0, p_st, d_he, d_he_all, in_w, in_h, cfg.edge_e_lo, cfg.edge_e_hi);
            v4_solve_eq25_kernel<<<1u, 1u, 0, stream>>>(d_he, d_he_all, d_sigmas);
            v4_hist_mad_q25_sol_kernel<0><<<g_hist_e, 256u,
                static_cast<size_t>(6u * kV4HistBins) * sizeof(uint32_t), stream>>>(
                p_L0, p_t1, p_t2, p_t3, p_st, c_focus, d_sigmas,
                d_hd1, d_hd2, d_hd3, d_hd2_bk, d_hd1_bk, d_hd3_bk,
                in_w, in_h, cw, ch, cfg.edge_e_lo, cfg.edge_e_hi);
        }
        v4_solve_mad_sigmas_kernel<<<1u, 1u, 0, stream>>>(
            d_hd1, d_hd2, d_hd3, d_hd2_bk, d_hd1_bk, d_hd3_bk, d_sigmas);

        float* p_L_clean = p_t4;
        if (cfg.enable_wavelet_denoise) {
            v4_ds4_bandvar_kernel<<<g_c, b16, 0, stream>>>(p_L0, p_t1, p_t2, p_t3, c_vd1, c_vd2, c_vd3, in_w, in_h, cw, ch);
            if (launch_gauss_coarse(c_vd1, c_tmp1, c_vd1, cw, ch, 0.90f, stream) != cudaSuccess ||
                launch_gauss_coarse(c_vd2, c_tmp1, c_vd2, cw, ch, 1.40f, stream) != cudaSuccess ||
                launch_gauss_coarse(c_vd3, c_tmp1, c_vd3, cw, ch, 2.25f, stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
            v4_wavelet_reconstruct_kernel<<<g_in, b32x8, 0, stream>>>(
                p_L0, p_t1, p_t2, p_t3, p_st, c_focus, c_skin, c_vd1, c_vd2, c_vd3, d_sigmas,
                p_L_clean, in_w, in_h, cw, ch,
                cfg.edge_e_lo, cfg.edge_e_hi, cfg.weave_ortho_lo, cfg.weave_ortho_hi,
                cfg.d2_sigma_mult, cfg.d2_thresh_cap,
                cfg.subject_d2_gain, cfg.subject_d2_cap, cfg.skin_d2_gain, cfg.bokeh_d2_max,
                cfg.subject_d3_gain, cfg.skin_d3_gain, cfg.bokeh_d3_max,
                cfg.skin_d1_gain, cfg.d1_bokeh_gain);
        } else {
            p_L_clean = p_L0;
        }

        /* Stage 3 & 4: Low-freq chroma lock (sig_low=9*scale) + L-guided chroma NR. */
        if (cfg.enable_chroma_filter) {
            if (launch_gauss_coarse(c_a, c_tmp1, c_a, cw, ch, sig_d_low_c, stream) != cudaSuccess ||
                launch_gauss_coarse(c_b, c_tmp1, c_b, cw, ch, sig_d_low_c, stream) != cudaSuccess) {
                return FDIT_OPT_ERR_CUDA;
            }
            if (d_optional_ref_rgb_f32) {
                v4_ds4_ref_ab_kernel<<<g_c, b16, 0, stream>>>(
                    d_optional_ref_rgb_f32, ref_w, ref_h, cfg.input_is_srgb != 0 ? 1 : 0,
                    c_aref, c_bref, cw, ch);
                if (launch_gauss_coarse(c_aref, c_tmp1, c_aref, cw, ch, sig_d_low_c, stream) != cudaSuccess ||
                    launch_gauss_coarse(c_bref, c_tmp1, c_bref, cw, ch, sig_d_low_c, stream) != cudaSuccess) {
                    return FDIT_OPT_ERR_CUDA;
                }
            } else {
                c_aref = c_a;
                c_bref = c_b;
            }
            /* Compute chroma residuals ra -> p_t1, rb -> p_t2 */
            v4_sub_coarse_kernel<<<g_in, b32x8, 0, stream>>>(p_a0, p_b0, c_a, c_b, p_t1, p_t2, in_w, in_h, cw, ch);
            if (fdit_optical_v4_use_legacy()) {
                /* Guided filter a residual (p_t1 -> p_t5) using L_clean (p_L_clean) */
                v4_guided_box_h_kernel<<<g_in, b32x8, 0, stream>>>(p_L_clean, p_t1, p_st_tmp, in_w, in_h, g_rad);
                v4_guided_ab_v_kernel<<<g_in, b32x8, 0, stream>>>(p_st_tmp, p_t3, p_t6, in_w, in_h, g_rad, cfg.guided_eps);
                v4_box2_h_kernel<<<g_in, b32x8, 0, stream>>>(p_t3, p_t6, p_st_tmp, in_w, in_h, g_rad);
                v4_guided_apply_v_kernel<<<g_in, b32x8, 0, stream>>>(p_L_clean, p_st_tmp, p_t5, in_w, in_h, g_rad);
                /* Guided filter b residual (p_t2 -> p_t6) using L_clean (p_L_clean) */
                v4_guided_box_h_kernel<<<g_in, b32x8, 0, stream>>>(p_L_clean, p_t2, p_st_tmp, in_w, in_h, g_rad);
                v4_guided_ab_v_kernel<<<g_in, b32x8, 0, stream>>>(p_st_tmp, p_t3, p_t1, in_w, in_h, g_rad, cfg.guided_eps);
                v4_box2_h_kernel<<<g_in, b32x8, 0, stream>>>(p_t3, p_t1, p_st_tmp, in_w, in_h, g_rad);
                v4_guided_apply_v_kernel<<<g_in, b32x8, 0, stream>>>(p_L_clean, p_st_tmp, p_t6, in_w, in_h, g_rad);
            } else {
                /* [W31r] Fused 2D H+V SMEM guided chroma: 8 launches -> 4 (kills p_st_tmp traffic!). */
                const dim3 g_gd(gv4_tile_grid(in_w, in_h, 16));
                v4_guided_ab_2d_sol_kernel<0><<<g_gd, b32x8, 0, stream>>>(p_L_clean, p_t1, p_t3, p_t6, in_w, in_h, g_rad, cfg.guided_eps);
                v4_guided_apply_2d_sol_kernel<0><<<g_gd, b32x8, 0, stream>>>(p_L_clean, p_t3, p_t6, p_t5, in_w, in_h, g_rad);
                v4_guided_ab_2d_sol_kernel<0><<<g_gd, b32x8, 0, stream>>>(p_L_clean, p_t2, p_t3, p_t1, in_w, in_h, g_rad, cfg.guided_eps);
                v4_guided_apply_2d_sol_kernel<0><<<g_gd, b32x8, 0, stream>>>(p_L_clean, p_t3, p_t1, p_t6, in_w, in_h, g_rad);
            }
        }

        const bool bypass_stage2_rgb =
            (!cfg.enable_despike) && (!cfg.enable_wavelet_denoise) &&
            (!cfg.enable_chroma_filter) && (!cfg.input_is_srgb);
        const float* stage2_rgb_out = d_in_rgb_f32;
        if (!bypass_stage2_rgb) {
            v4_stage2_combine_rgb_kernel<<<g_in, b32x8, 0, stream>>>(
                p_L0, p_L_clean, p_a0, p_b0, p_t5, p_t6, c_aref, c_bref, c_focus, c_skin,
                p_rgb_mid, in_w, in_h, cw, ch,
                cfg.enable_chroma_filter != 0 ? 1 : 0,
                cfg.chroma_moire_strength, cfg.chroma_moire_floor, cfg.chroma_accent_protect);
            stage2_rgb_out = p_rgb_mid;
        }

        /* Stage 7: Linear-light MKS2021 downsample (active ONLY when in != out; NO dup post-MKS d2!). */
        const float* stage8_rgb_in = stage2_rgb_out;
        if (do_resize) {
            /* Alias MKS2021 scratch on freed p_L0..p_st_tmp region (disjoint from stage2_rgb_out & d_out!). */
            const int32_t mrc = launch_mks2021_internal(
                stage2_rgb_out, in_w, in_h, d_out_rgb_f32, out_w, out_h,
                cfg.mks_ar_strength, cfg.mks_ar_overshoot, base, stream);
            if (mrc != FDIT_OPT_OK) return mrc;
            stage8_rgb_in = d_out_rgb_f32;
        }

        /* Stage 8: Damped Linear-Light Richardson-Lucy Deconvolution (Fix #4 + Fix #2). */
        const bool do_rl = (cfg.enable_rl != 0) && (cfg.rl_iters > 0) &&
                           (cfg.rl_sigma > 0.05f) && (cfg.rl_strength > 0.0f);
        float* y_cur = p_b0;
        if (do_rl) {
            const size_t np_out = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
            v4_extract_y_l_kernel<<<static_cast<uint32_t>((np_out + 255u) / 256u), 256u, 0, stream>>>(
                stage8_rgb_in, p_L0, p_b0, p_a0, out_w, out_h);
            if (do_resize) {
                /* Recompute structure tensor on target grid (since MKS2021 reused p_st!). */
                if (fdit_optical_v4_use_legacy()) {
                    v4_gderiv_x_smooth_y_kernel<<<g_out, b32x8, 0, stream>>>(p_a0, p_t1, p_t2, out_w, out_h, gd_k, dd1, dd2);
                    v4_gderiv_finish_v_kernel<<<g_out, b32x8, 0, stream>>>(p_t1, p_t2, p_t4, p_t5, out_w, out_h, gd_k, dd1, dd2);
                    v4_st_horiz_kernel<<<g_out, b32x8, 0, stream>>>(p_t4, p_t5, p_t1, p_t2, p_t3, p_st_tmp, out_w, out_h, gi_k);
                    v4_st_vert_eigen_kernel<<<g_out, b32x8, 0, stream>>>(
                        p_t1, p_t2, p_t3, p_st_tmp, p_st, out_w, out_h, gi_k,
                        cfg.coh_e_lo, cfg.coh_e_hi,
                        cfg.corner_lam2_lo, cfg.corner_lam2_hi,
                        cfg.corner_ratio_lo, cfg.corner_ratio_hi);
                } else {
                    const dim3 g_sto(gv4_tile_grid(out_w, out_h, 32));
                    v4_gderiv_2d_sol_kernel<0><<<g_sto, b32x8, 0, stream>>>(p_a0, p_t4, p_t5, out_w, out_h, gd_k, dd1, dd2);
                    const dim3 g_steo(gv4_tile_grid(out_w, out_h, 16));
                    v4_st_eigen_2d_sol_kernel<0><<<g_steo, b32x8, 0, stream>>>(
                        p_t4, p_t5, p_st, out_w, out_h, gi_k,
                        cfg.coh_e_lo, cfg.coh_e_hi,
                        cfg.corner_lam2_lo, cfg.corner_lam2_hi,
                        cfg.corner_ratio_lo, cfg.corner_ratio_hi);
                }
            }
            v4_build_wrl_kernel<<<g_out, b32x8, 0, stream>>>(
                p_a0, p_st, c_focus, c_skin, d_sigmas, p_t6,
                out_w, out_h, cw, ch, cfg.rl_noise_lo_mult, cfg.rl_noise_hi_mult, cfg.rl_strength);

            const V4Gauss5 rk = make_gauss5(cfg.rl_sigma);
            float* y_nxt = p_t3;
            for (int32_t it = 0; it < cfg.rl_iters; ++it) {
                if (fdit_optical_v4_use_legacy()) {
                    v4_gauss5_h_kernel<<<g_out, b32x8, 0, stream>>>(y_cur, p_t1, out_w, out_h, rk);
                    v4_rl_ratio_v_kernel<<<g_out, b32x8, 0, stream>>>(p_L0, p_t1, p_t2, out_w, out_h, rk);
                    v4_gauss5_h_kernel<<<g_out, b32x8, 0, stream>>>(p_t2, p_t1, out_w, out_h, rk);
                    v4_rl_update_v_kernel<<<g_out, b32x8, 0, stream>>>(y_cur, p_t1, p_t6, y_nxt, out_w, out_h, rk);
                } else {
                    /* [W31r] Fused 2D H+V SMEM RL: 4 launches/iter -> 2 (kills p_t1 traffic!). */
                    const dim3 g_rl(gv4_tile_grid(out_w, out_h, 32));
                    v4_rl_ratio_2d_sol_kernel<0><<<g_rl, b32x8, 0, stream>>>(y_cur, p_L0, p_t2, out_w, out_h, rk);
                    v4_rl_update_2d_sol_kernel<0><<<g_rl, b32x8, 0, stream>>>(y_cur, p_t2, p_t6, y_nxt, out_w, out_h, rk);
                }
                std::swap(y_cur, y_nxt);
            }
        }

        /* Stage 8b: Optional V4.2 3D-Pop mid-band Oklab L* relief + C^inf shadow toe (0 extra VRAM!).
         * When enable_3dpop==0 or pop_strength==0.0f, skipped completely for 0-ULP V4.1 bit-neutrality. */
        const float pop_kb3_eff = cfg.pop_strength * cfg.pop_k_b3;
        const float pop_kb4_eff = cfg.pop_strength * cfg.pop_k_b4;
        const float pop_toe_eff = cfg.pop_strength * cfg.pop_toe_s;
        const bool do_pop_bands = (cfg.enable_3dpop != 0) && (cfg.pop_strength > 0.0f) &&
                                  (cfg.pop_halo_cap > 0.0f) &&
                                  (pop_kb3_eff > 0.0f || pop_kb4_eff > 0.0f);
        const bool do_3dpop = do_pop_bands ||
                              ((cfg.enable_3dpop != 0) && (pop_toe_eff > 0.0f));
        const int32_t pop_hw = std::max(1, (out_w + 1) / 2);
        const int32_t pop_hh = std::max(1, (out_h + 1) / 2);
        float* h_raw_dl_ptr = nullptr;
        if (do_pop_bands) {
            const int32_t pop_qw = std::max(1, (pop_hw + 1) / 2);
            const int32_t pop_qh = std::max(1, (pop_hh + 1) / 2);
            const dim3 b32x16(32u, 16u);
            const dim3 g_out16(static_cast<uint32_t>((out_w + 31) / 32), static_cast<uint32_t>((out_h + 15) / 16));
            const dim3 g_ph(static_cast<uint32_t>((pop_hw + 31) / 32), static_cast<uint32_t>((pop_hh + 7) / 8));
            const dim3 g_ph16(static_cast<uint32_t>((pop_hw + 31) / 32), static_cast<uint32_t>((pop_hh + 15) / 16));
            const dim3 g_pq16(static_cast<uint32_t>((pop_qw + 31) / 32), static_cast<uint32_t>((pop_qh + 15) / 16));
            float* y_free = (y_cur == p_b0) ? p_t3 : p_b0;
            float* h_L     = p_t2;
            float* h_jxx   = p_t5;
            float* h_jyy   = p_t6;
            float* h_jxy   = y_free;
            float* s_tmp0  = reinterpret_cast<float*>(p_st);     /* >= np_max floats, 256B aligned */
            float* s_tmp1  = reinterpret_cast<float*>(p_st_tmp); /* >= np_max floats, 256B aligned */

            /* Zero-copy reuse of already-computed Stage-8 Oklab L* plane (p_a0) when do_rl==true!
             * RL (sigma=0.45 px, halo-clamped) only affects 1-px Nyquist edges (b3/b4 passband
             * transfer = 1.000 +- 0.002), saving 96 MB DRAM + preventing RL micro-overshoot boost.
             * When !do_rl, extract exact L* from stage8_rgb_in (1:1 FP64 parity cos=0.999994). */
            const float* L_src = p_a0;
            if (!do_rl) {
                v42_extract_L_rgb_kernel<<<g_out, b32x8, 0, stream>>>(
                    stage8_rgb_in, p_t1, out_w, out_h);
                L_src = p_t1;
            }
            const V4Gauss7 k_g1 = make_gauss7(1.0f);
            const V4Gauss7 k_ls = make_gauss7(0.9f);
            v42_hf_grad_ds2_smem_kernel<<<g_out16, b32x16, 0, stream>>>(
                L_src, h_L, s_tmp0, h_jxx, h_jyy, h_jxy, out_w, out_h, pop_hw, pop_hh, pop_qw, pop_qh, k_g1, k_ls);

            /* hf_env (sigma_full=7.0 -> 1/4-res sigma=1.7275, R=5): single-pass 32x16 SMEM blur! */
            const V4Gauss11 k_hf = make_gauss11(1.7275f, 5);
            v42_gauss11_smem_kernel<false><<<g_pq16, b32x16, 0, stream>>>(
                s_tmp0, s_tmp1, nullptr, pop_qw, pop_qh, 0, 0, k_hf);

            /* Structure tensor J (sigma_full=2.5 -> 1/2-res sigma=1.2247, R=4): single-pass 32x16 SMEM! */
            const V4Gauss11 k_st = make_gauss11(1.2247f, 4);
            float* h_gate = p_t4; /* disjoint from h_jxx/h_jyy/h_jxy & Stage-8 p_L0/p_a0/y_cur! */
            v42_st_gate_smem_kernel<<<g_ph16, b32x16, 0, stream>>>(
                h_jxx, h_jyy, h_jxy, s_tmp1, h_gate, pop_hw, pop_hh, pop_qw, pop_qh, k_st);

            /* Mid-band octaves: g2 (sigma=2.0), g4 (sigma=4.0)+inline q_g4, g8 (sigma=8.0) via 32x16 SMEM! */
            const V4Gauss11 k_g2   = make_gauss11(0.9682f, 3); /* sqrt(4 - 0.25)/2 */
            const V4Gauss11 k_g2t4 = make_gauss11(1.7321f, 5); /* sqrt(16 - 4)/2   */
            const V4Gauss11 k_g4t8 = make_gauss11(1.7139f, 5); /* sqrt(64 - 16 - 1)/4 */
            float* h_g2 = p_t5; /* h_jxx is dead */
            float* h_g4 = p_t6; /* h_jyy is dead */
            v42_gauss11_smem_kernel<false><<<g_ph16, b32x16, 0, stream>>>(
                h_L, h_g2, nullptr, pop_hw, pop_hh, 0, 0, k_g2);
            v42_gauss11_smem_kernel<true><<<g_ph16, b32x16, 0, stream>>>(
                h_g2, h_g4, s_tmp0, pop_hw, pop_hh, pop_qw, pop_qh, k_g2t4);
            v42_gauss11_smem_kernel<false><<<g_pq16, b32x16, 0, stream>>>(
                s_tmp0, s_tmp1, nullptr, pop_qw, pop_qh, 0, 0, k_g4t8);

            h_raw_dl_ptr = p_t1; /* disjoint from p_L0, p_a0, y_cur! */
            v42_combine_raw_dl_kernel<<<g_ph, b32x8, 0, stream>>>(
                h_gate, h_g2, h_g4, s_tmp1, h_raw_dl_ptr,
                pop_hw, pop_hh, pop_qw, pop_qh, pop_kb3_eff, pop_kb4_eff);
        }

        /* Stage 9: Fused RL halo-clamp + V4.2 3D-Pop + Bayer shot noise + soft linear highlight shoulder. */
        v4_finish_kernel<<<g_out, b32x8, 0, stream>>>(
            stage8_rgb_in, p_L0, y_cur, p_a0, c_focus, c_skin, h_raw_dl_ptr, d_out_rgb_f32,
            out_w, out_h, cw, ch, pop_hw, pop_hh,
            do_rl ? 1 : 0, cfg.rl_halo_cap, cfg.rl_halo_span_frac,
            do_3dpop ? 1 : 0, pop_toe_eff, cfg.pop_halo_cap, cfg.pop_skin_mult,
            cfg.enable_bayer_noise != 0 ? 1 : 0,
            cfg.noise_sigma_0, cfg.noise_gamma, cfg.noise_read_floor,
            cfg.noise_gain_r, cfg.noise_gain_g, cfg.noise_gain_b, cfg.noise_luma_frac,
            cfg.noise_bokeh_mult, cfg.noise_skin_mult,
            cfg.noise_seed, cfg.x_offset, cfg.y_offset,
            cfg.highlight_shoulder_enable != 0 ? 1 : 0,
            cfg.highlight_shoulder_knee,
            cfg.output_as_srgb != 0 ? 1 : 0);
        if (cudaGetLastError() != cudaSuccess) return FDIT_OPT_ERR_CUDA;

        if (owned) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            wg.synced = true;
            if (se != cudaSuccess) return FDIT_OPT_ERR_CUDA;
        }
        return FDIT_OPT_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_OPT_ERR_OOM;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

/* [V4.1 Fix #7] Upgraded Objective Optical Quality Rubric (finite on all-0, all-1, NaN/Inf!). */
FDIT_API int32_t fdit_optical_rubric_eval_rgb_f32(
    const float* host_rgb_f32,
    int32_t width,
    int32_t height,
    int32_t input_is_srgb,
    const int32_t roi_xyxy[4],
    int32_t skin_mode,
    const FditFaceRoi* face_rois,
    int32_t num_face_rois,
    FditOpticalRubric* out_rubric)
{
    try {
        if (!host_rgb_f32 || !out_rubric ||
            (reinterpret_cast<uintptr_t>(host_rgb_f32) & 3u) != 0u ||
            width <= 0 || height <= 0 ||
            width > kV4MaxDim || height > kV4MaxDim) {
            return FDIT_OPT_ERR_ARG;
        }
        if (skin_mode < FDIT_SKIN_OFF || skin_mode > FDIT_SKIN_FACE_ROI) return FDIT_OPT_ERR_ARG;
        if (skin_mode == FDIT_SKIN_FACE_ROI) {
            if (num_face_rois < 0 || num_face_rois > kV4MaxRois ||
                (num_face_rois > 0 && !face_rois)) {
                return FDIT_OPT_ERR_ARG;
            }
            for (int32_t r = 0; r < num_face_rois; ++r) {
                if (!v4_valid_face_roi(face_rois[r])) return FDIT_OPT_ERR_ARG;
            }
        }
        int32_t x0 = 0, y0 = 0, x1 = width, y1 = height;
        if (roi_xyxy) {
            x0 = std::max(0, std::min(width,  roi_xyxy[0]));
            y0 = std::max(0, std::min(height, roi_xyxy[1]));
            x1 = std::max(0, std::min(width,  roi_xyxy[2]));
            y1 = std::max(0, std::min(height, roi_xyxy[3]));
            if (x1 <= x0 || y1 <= y0) return FDIT_OPT_ERR_ARG;
        }
        std::memset(out_rubric, 0, sizeof(*out_rubric));
        const int32_t rw = x1 - x0;
        const int32_t rh = y1 - y0;
        const size_t n = static_cast<size_t>(rw) * static_cast<size_t>(rh);

        std::vector<float> lr(n), lg(n), lb(n), L(n), A(n), B(n);
        double sr = 0.0, sg = 0.0, sb = 0.0, hr = 0.0, hg = 0.0, hb = 0.0;
        size_t hcnt = 0u, clip_hi = 0u;
        for (int32_t y = 0; y < rh; ++y) {
            const float* row = host_rgb_f32 + (static_cast<size_t>(y0 + y) * static_cast<size_t>(width) +
                                               static_cast<size_t>(x0)) * 3u;
            for (int32_t x = 0; x < rw; ++x) {
                const size_t i = static_cast<size_t>(y) * static_cast<size_t>(rw) + static_cast<size_t>(x);
                float r = clampf_h(row[static_cast<size_t>(x) * 3u + 0u], 0.0f, 1.0f);
                float g = clampf_h(row[static_cast<size_t>(x) * 3u + 1u], 0.0f, 1.0f);
                float b = clampf_h(row[static_cast<size_t>(x) * 3u + 2u], 0.0f, 1.0f);
                if (std::max(r, std::max(g, b)) >= 0.998f) ++clip_hi;
                if (input_is_srgb) {
                    r = srgb_to_linear_h(r); g = srgb_to_linear_h(g); b = srgb_to_linear_h(b);
                }
                lr[i] = r; lg[i] = g; lb[i] = b;
                sr += r; sg += g; sb += b;
                const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                if (Y > 0.42f && std::max(r, std::max(g, b)) < 0.96f) {
                    hr += r; hg += g; hb += b; ++hcnt;
                }
                const float3 ok = rgb_to_oklab_h(r, g, b);
                L[i] = std::isfinite(ok.x) ? ok.x : 0.0f;
                A[i] = std::isfinite(ok.y) ? ok.y : 0.0f;
                B[i] = std::isfinite(ok.z) ? ok.z : 0.0f;
            }
        }
        out_rubric->clip_hi_frac = (n > 0u) ? (static_cast<double>(clip_hi) / static_cast<double>(n)) : 0.0;

        /* 1. True isolated 3x3 cross-channel opposite-sign firefly count (0 FP on vivid leaves/neon!). */
        int64_t ff_cnt = 0;
        if (rw >= 3 && rh >= 3) {
            constexpr float kTol2 = 0.025f * 0.025f;
            for (int32_t y = 1; y + 1 < rh; ++y) {
                for (int32_t x = 1; x + 1 < rw; ++x) {
                    const size_t ci = static_cast<size_t>(y) * static_cast<size_t>(rw) + static_cast<size_t>(x);
                    const float ac = A[ci], bc = B[ci];
                    int32_t sim = 0;
                    float rv[9], gv[9], bv[9];
                    int k = 0;
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        const size_t ro = static_cast<size_t>(y + dy) * static_cast<size_t>(rw);
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            const size_t j = ro + static_cast<size_t>(x + dx);
                            const float da = A[j] - ac, db = B[j] - bc;
                            if (da * da + db * db < kTol2) ++sim;
                            rv[k] = lr[j]; gv[k] = lg[j]; bv[k] = lb[j]; ++k;
                        }
                    }
                    if (sim >= 3) continue; /* Real colored accent (maple leaf, neon, lip, iris) -> skip! */
                    const float mr = host_median9(rv);
                    const float mg = host_median9(gv);
                    const float mb = host_median9(bv);
                    const float dr = lr[ci] - mr;
                    const float dg = lg[ci] - mg;
                    const float db = lb[ci] - mb;
                    const bool opp_emerald = (dg > 0.04f && dr < -0.04f);
                    const bool opp_magenta = (dg < -0.04f && (dr > 0.04f || db > 0.04f));
                    const bool opp_cyan    = (dr < -0.04f && db > 0.04f);
                    if (opp_emerald || opp_magenta || opp_cyan) ++ff_cnt;
                }
            }
        }
        out_rubric->firefly_cnt = ff_cnt;

        /* 2. High-pass chroma moire_ab_std (sigma=8). */
        std::vector<float> a_lp, b_lp, tmp;
        host_gauss_sep_f32(A, a_lp, tmp, rw, rh, 8.0f);
        host_gauss_sep_f32(B, b_lp, tmp, rw, rh, 8.0f);
        double ma_s = 0.0, ma_ss = 0.0, mb_s = 0.0, mb_ss = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double da = static_cast<double>(A[i] - a_lp[i]);
            const double db = static_cast<double>(B[i] - b_lp[i]);
            ma_s += da; ma_ss += da * da;
            mb_s += db; mb_ss += db * db;
        }
        const double inv_n = (n > 0u) ? (1.0 / static_cast<double>(n)) : 0.0;
        const double va = std::max(ma_ss * inv_n - (ma_s * inv_n) * (ma_s * inv_n), 0.0);
        const double vb = std::max(mb_ss * inv_n - (mb_s * inv_n) * (mb_s * inv_n), 0.0);
        out_rubric->moire_ab_std = std::sqrt(0.5 * (va + vb));

        /* 3. Flat RMS (sigma=12 ramp removed), clump(1.4..4.2)/fine(<1.4), ac1_h, ac1_v, nyquist_pct. */
        std::vector<float> b12, b14, b42;
        host_gauss_sep_f32(L, b12, tmp, rw, rh, 12.0f);
        host_gauss_sep_f32(L, b14, tmp, rw, rh, 1.4f);
        host_gauss_sep_f32(L, b42, tmp, rw, rh, 4.2f);
        std::vector<float> hp(n), res(n);
        double hp_s = 0.0, hp_ss = 0.0, fn_s = 0.0, fn_ss = 0.0, cl_s = 0.0, cl_ss = 0.0, r_s = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const float hv = L[i] - b12[i];
            const float fv = L[i] - b14[i];
            const float cv = b14[i] - b42[i];
            const float rv = L[i] - b42[i];
            hp[i] = hv; res[i] = rv;
            hp_s += hv; hp_ss += static_cast<double>(hv) * hv;
            fn_s += fv; fn_ss += static_cast<double>(fv) * fv;
            cl_s += cv; cl_ss += static_cast<double>(cv) * cv;
            r_s  += rv;
        }
        const double v_hp = std::max(hp_ss * inv_n - (hp_s * inv_n) * (hp_s * inv_n), 0.0);
        const double v_fn = std::max(fn_ss * inv_n - (fn_s * inv_n) * (fn_s * inv_n), 0.0);
        const double v_cl = std::max(cl_ss * inv_n - (cl_s * inv_n) * (cl_s * inv_n), 0.0);
        const double std_fn = std::sqrt(v_fn);
        const double std_cl = std::sqrt(v_cl);
        out_rubric->flat_rms = std::sqrt(v_hp);
        out_rubric->clump_fine_ratio = (std_fn > 1e-7) ? (std_cl / std_fn) : 0.0;

        const double r_mean = r_s * inv_n;
        double nh = 0.0, dh0 = 0.0, dh1 = 0.0;
        for (int32_t y = 0; y < rh; ++y) {
            const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 0; x + 1 < rw; ++x) {
                const double u = static_cast<double>(res[ro + static_cast<size_t>(x)]) - r_mean;
                const double v = static_cast<double>(res[ro + static_cast<size_t>(x + 1)]) - r_mean;
                nh += u * v; dh0 += u * u; dh1 += v * v;
            }
        }
        out_rubric->ac1_h = (dh0 > 1e-14 && dh1 > 1e-14) ? (nh / std::sqrt(dh0 * dh1)) : 0.0;
        double nv = 0.0, dv0 = 0.0, dv1 = 0.0;
        for (int32_t y = 0; y + 1 < rh; ++y) {
            const size_t r0 = static_cast<size_t>(y) * static_cast<size_t>(rw);
            const size_t r1 = r0 + static_cast<size_t>(rw);
            for (int32_t x = 0; x < rw; ++x) {
                const double u = static_cast<double>(res[r0 + static_cast<size_t>(x)]) - r_mean;
                const double v = static_cast<double>(res[r1 + static_cast<size_t>(x)]) - r_mean;
                nv += u * v; dv0 += u * u; dv1 += v * v;
            }
        }
        out_rubric->ac1_v = (dv0 > 1e-14 && dv1 > 1e-14) ? (nv / std::sqrt(dv0 * dv1)) : 0.0;
        out_rubric->nyquist_pct = host_nyquist_pct(hp, rw, rh);

        /* 4. Gradients on G_0.7(L) -> weave_hf_energy, ESF 10%-90%, halo_overshoot_p90. */
        std::vector<float> L_g07;
        host_gauss_sep_f32(L, L_g07, tmp, rw, rh, 0.7f);
        std::vector<float> gx(n, 0.0f), gy(n, 0.0f), gm(n, 0.0f);
        double wv_ss = 0.0;
        for (int32_t y = 1; y + 1 < rh; ++y) {
            const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 1; x + 1 < rw; ++x) {
                const size_t i = ro + static_cast<size_t>(x);
                const float dx = 0.5f * (L_g07[i + 1u] - L_g07[i - 1u]);
                const float dy = 0.5f * (L_g07[i + static_cast<size_t>(rw)] - L_g07[i - static_cast<size_t>(rw)]);
                gx[i] = dx; gy[i] = dy;
                const float m = std::hypot(dx, dy);
                gm[i] = m;
                const float u = std::min(std::fabs(dx), std::fabs(dy));
                wv_ss += static_cast<double>(u) * u;
            }
        }
        out_rubric->weave_hf_energy = std::sqrt(wv_ss * inv_n);

        /* Halo overshoot p90 around strong edges (overshoot outside 3x3 envelope of b14). */
        std::vector<float> overs;
        if (rw >= 5 && rh >= 5) {
            for (int32_t y = 2; y + 2 < rh; ++y) {
                const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(rw);
                for (int32_t x = 2; x + 2 < rw; ++x) {
                    const size_t i = ro + static_cast<size_t>(x);
                    if (gm[i] < 0.025f) continue;
                    float lo = b14[i], hi = b14[i];
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        const size_t r2 = static_cast<size_t>(y + dy) * static_cast<size_t>(rw);
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            const float v = b14[r2 + static_cast<size_t>(x + dx)];
                            lo = std::min(lo, v); hi = std::max(hi, v);
                        }
                    }
                    const float ov = std::max(0.0f, std::max(L[i] - hi, lo - L[i]));
                    overs.push_back(ov);
                }
            }
        }
        if (!overs.empty()) {
            const size_t idx90 = std::min(overs.size() - 1u, (overs.size() * 90u) / 100u);
            std::nth_element(overs.begin(), overs.begin() + static_cast<ptrdiff_t>(idx90), overs.end());
            out_rubric->halo_overshoot_p90 = static_cast<double>(overs[idx90]);
        }

        /* ESF 10%-90% rise width (matching run_v4_optical.measure_esf_10_90). */
        const int32_t margin = 7;
        if (rw > 2 * margin + 2 && rh > 2 * margin + 2) {
            std::vector<float> sub_gm;
            sub_gm.reserve(static_cast<size_t>(rw - 2 * margin) * static_cast<size_t>(rh - 2 * margin));
            for (int32_t y = margin; y < rh - margin; ++y) {
                const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(rw);
                for (int32_t x = margin; x < rw - margin; ++x) sub_gm.push_back(gm[ro + static_cast<size_t>(x)]);
            }
            const size_t p91 = std::min(sub_gm.size() - 1u, (sub_gm.size() * 91u) / 100u);
            std::nth_element(sub_gm.begin(), sub_gm.begin() + static_cast<ptrdiff_t>(p91), sub_gm.end());
            const float thr = std::max(sub_gm[p91], 0.025f);
            struct Cand { int32_t y, x; float nx, ny; };
            std::vector<Cand> cands;
            for (int32_t y = margin; y < rh - margin; ++y) {
                const size_t ro = static_cast<size_t>(y) * static_cast<size_t>(rw);
                for (int32_t x = margin; x < rw - margin; ++x) {
                    const float g0 = gm[ro + static_cast<size_t>(x)];
                    if (g0 < thr) continue;
                    const float nx = gx[ro + static_cast<size_t>(x)] / std::max(g0, 1e-8f);
                    const float ny = gy[ro + static_cast<size_t>(x)] / std::max(g0, 1e-8f);
                    const float gp = host_sample_bilinear(gm, rw, rh, static_cast<float>(x) + nx, static_cast<float>(y) + ny);
                    const float gn = host_sample_bilinear(gm, rw, rh, static_cast<float>(x) - nx, static_cast<float>(y) - ny);
                    if (g0 >= gp && g0 >= gn) cands.push_back({y, x, nx, ny});
                }
            }
            const size_t max_c = 400u;
            const size_t step = (cands.size() > max_c) ? (cands.size() / max_c) : 1u;
            std::vector<float> widths;
            float prof[111];
            for (size_t ci = 0u; ci < cands.size(); ci += step) {
                const Cand& cd = cands[ci];
                for (int k = 0; k < 111; ++k) {
                    const float t = -5.5f + 0.1f * static_cast<float>(k);
                    prof[k] = host_sample_bilinear(L, rw, rh, static_cast<float>(cd.x) + t * cd.nx,
                                                   static_cast<float>(cd.y) + t * cd.ny);
                }
                int il = 55, ih = 55;
                while (il > 2 && prof[il - 1] <= prof[il] + 1e-4f) --il;
                while (ih < 108 && prof[ih + 1] >= prof[ih] - 1e-4f) ++ih;
                const float vlo = prof[il], vhi = prof[ih];
                const float jump = vhi - vlo;
                if (jump < 0.08f) continue;
                const float l10 = vlo + 0.10f * jump;
                const float l90 = vlo + 0.90f * jump;
                auto interp_t = [&](float lv) -> float {
                    for (int k = il; k < ih; ++k) {
                        if (prof[k + 1] >= lv) {
                            const float dn = prof[k + 1] - prof[k];
                            const float frac = (dn > 1e-7f) ? ((lv - prof[k]) / dn) : 0.0f;
                            return -5.5f + 0.1f * (static_cast<float>(k) + std::min(std::max(frac, 0.0f), 1.0f));
                        }
                    }
                    return -5.5f + 0.1f * static_cast<float>(ih);
                };
                const float w_px = interp_t(l90) - interp_t(l10);
                if (w_px >= 0.3f && w_px <= 9.0f) widths.push_back(w_px);
            }
            out_rubric->esf_edge_count = static_cast<int32_t>(widths.size());
            if (widths.size() >= 3u) {
                std::sort(widths.begin(), widths.end());
                out_rubric->esf_10_90_p20_px = static_cast<double>(widths[(widths.size() * 20u) / 100u]);
                out_rubric->esf_10_90_med_px = static_cast<double>(widths[widths.size() / 2u]);
            }
        }

        /* 5. Skin mask fraction under selected FditSkinMode (exact match to GPU Fix #3!). */
        if (skin_mode == FDIT_SKIN_FACE_ROI && face_rois && num_face_rois > 0) {
            size_t scnt = 0u;
            for (int32_t y = 0; y < rh; ++y) {
                const float py = static_cast<float>(y0 + y) + 0.5f;
                for (int32_t x = 0; x < rw; ++x) {
                    const float px = static_cast<float>(x0 + x) + 0.5f;
                    float w = 0.0f;
                    for (int32_t r = 0; r < num_face_rois; ++r) {
                        const FditFaceRoi& roi = face_rois[r];
                        const float rx = 0.5f * (roi.x1 - roi.x0);
                        const float ry = 0.5f * (roi.y1 - roi.y0);
                        const float rcx = 0.5f * (roi.x0 + roi.x1);
                        const float rcy = 0.5f * (roi.y0 + roi.y1);
                        if (!(rx > 0.0f && ry > 0.0f && roi.weight > 0.0f) ||
                            !std::isfinite(rx) || !std::isfinite(ry) ||
                            !std::isfinite(rcx) || !std::isfinite(rcy) || !std::isfinite(roi.weight)) {
                            continue;
                        }
                        const float dx = (px - rcx) / rx;
                        const float dy = (py - rcy) / ry;
                        const float dist = roi.is_box ? std::max(std::fabs(dx), std::fabs(dy)) : std::hypot(dx, dy);
                        if (!std::isfinite(dist)) continue;
                        const float wr = (1.0f - host_smoothstep(0.82f, 1.02f, dist)) *
                                         std::min(std::max(roi.weight, 0.0f), 1.0f);
                        w = std::max(w, wr);
                    }
                    if (w > 0.5f) ++scnt;
                }
            }
            out_rubric->skin_mask_frac = static_cast<double>(scnt) * inv_n;
        } else if (skin_mode == FDIT_SKIN_AUTO_WB && n > 0u) {
            const float mr = std::max(static_cast<float>(sr * inv_n), 1e-4f);
            const float mg = std::max(static_cast<float>(sg * inv_n), 1e-4f);
            const float mb = std::max(static_cast<float>(sb * inv_n), 1e-4f);
            const float my = 0.2126f * mr + 0.7152f * mg + 0.0722f * mb;
            float gwr = clampf_h(my / mr, 0.55f, 1.80f);
            float gwg = clampf_h(my / mg, 0.55f, 1.80f);
            float gwb = clampf_h(my / mb, 0.55f, 1.80f);
            if (static_cast<double>(hcnt) >= 0.01 * static_cast<double>(n)) {
                const float hmr = std::max(static_cast<float>(hr / static_cast<double>(hcnt)), 1e-4f);
                const float hmg = std::max(static_cast<float>(hg / static_cast<double>(hcnt)), 1e-4f);
                const float hmb = std::max(static_cast<float>(hb / static_cast<double>(hcnt)), 1e-4f);
                const float hmy = 0.2126f * hmr + 0.7152f * hmg + 0.0722f * hmb;
                gwr = 0.5f * (gwr + clampf_h(hmy / hmr, 0.55f, 1.80f));
                gwg = 0.5f * (gwg + clampf_h(hmy / hmg, 0.55f, 1.80f));
                gwb = 0.5f * (gwb + clampf_h(hmy / hmb, 0.55f, 1.80f));
            }
            constexpr float kWbStr = 0.85f;
            const float gr = 1.0f + kWbStr * (gwr - 1.0f);
            const float gg = 1.0f + kWbStr * (gwg - 1.0f);
            const float gb = 1.0f + kWbStr * (gwb - 1.0f);
            std::vector<float> wsk(n, 0.0f);
            double wsum = 0.0;
            for (size_t i = 0u; i < n; ++i) {
                const float3 ok = rgb_to_oklab_h(
                    clampf_h(lr[i] * gr, 0.0f, 1.0f),
                    clampf_h(lg[i] * gg, 0.0f, 1.0f),
                    clampf_h(lb[i] * gb, 0.0f, 1.0f));
                const float cab = std::hypot(ok.y, ok.z);
                const float hue = std::atan2(ok.z, ok.y);
                const float w = host_smoothstep(0.40f, 0.56f, ok.x) * (1.0f - host_smoothstep(0.92f, 0.98f, ok.x))
                              * host_smoothstep(0.36f, 0.44f, hue)  * (1.0f - host_smoothstep(0.92f, 1.02f, hue))
                              * host_smoothstep(0.016f, 0.024f, cab)* (1.0f - host_smoothstep(0.080f, 0.098f, cab))
                              * host_smoothstep(0.012f, 0.020f, ok.y)
                              * (1.0f - host_smoothstep(0.012f, 0.028f, gm[i]));
                wsk[i] = w;
                wsum += w;
            }
            const double wmean = wsum * inv_n;
            const float damp = (wmean > 0.32) ? static_cast<float>(0.32 / wmean) : 1.0f;
            size_t scnt = 0u;
            for (size_t i = 0u; i < n; ++i) {
                if (wsk[i] * damp > 0.5f) ++scnt;
            }
            out_rubric->skin_mask_frac = static_cast<double>(scnt) * inv_n;
        }

        /* Final finiteness guarantee across every single output double! */
        auto zf = [](double& v) { if (!std::isfinite(v)) v = 0.0; };
        zf(out_rubric->moire_ab_std);
        zf(out_rubric->flat_rms);
        zf(out_rubric->clump_fine_ratio);
        zf(out_rubric->ac1_h);
        zf(out_rubric->ac1_v);
        zf(out_rubric->esf_10_90_p20_px);
        zf(out_rubric->esf_10_90_med_px);
        zf(out_rubric->nyquist_pct);
        zf(out_rubric->weave_hf_energy);
        zf(out_rubric->skin_mask_frac);
        zf(out_rubric->halo_overshoot_p90);
        zf(out_rubric->clip_hi_frac);
        return FDIT_OPT_OK;
    } catch (const std::bad_alloc&) {
        return FDIT_OPT_ERR_OOM;
    } catch (...) {
        return FDIT_OPT_ERR_INTERNAL;
    }
}

} // extern "C"

/* ============================================================================
 * Wave FD-W13b: AutoLumNet (arXiv:2608.19860) Monotone Optimal Transport Tone Curve
 *     + Bounded Local Residual -- zero-dependency pure-CUDA single-pass operator.
 * Static __global__ kernels live at file scope (outside every anonymous namespace);
 * the three FDIT_API entry points re-open extern "C" below. STACK:0 LOCAL:0 across
 * sm_80/86/89/120 via fixed __shared__ float[260] knot/tangent staging (K <= 256).
 * ============================================================================ */

namespace {

/* FP64 numerically stable softplus: log1p(exp(-|x|)) + max(x, 0). */
static inline double ot_tone_softplus_stable(double x) {
    return std::log1p(std::exp(-std::fabs(x))) + std::fmax(x, 0.0);
}

} // namespace

FDIT_DEV float ot_tone_clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

FDIT_DEV float ot_tone_sanitize(float v) {
    return isfinite(v) ? ot_tone_clamp01(v) : 0.0f;
}

/* Evaluate the monotone tone curve T at y in [0,1] from staged knots/tangents.
 * Knot values s_knots[0..K] are strictly increasing; domain knots are uniform i/K. */
FDIT_DEV float ot_tone_eval_curve(const float* s_knots, const float* s_m, int K, int interp_mode, float y) {
    const float yk = y * static_cast<float>(K);
    int i = static_cast<int>(yk);
    if (i < 0) i = 0;
    if (i > K - 1) i = K - 1;
    const float t = yk - static_cast<float>(i);
    const float v0 = s_knots[i];
    const float v1 = s_knots[i + 1];
    if (interp_mode == 0) {
        return v0 + t * (v1 - v0);
    }
    /* Monotone cubic Hermite with precomputed Fritsch-Carlson tangents (s_m). */
    const float dx = 1.0f / static_cast<float>(K);
    const float t2 = t * t;
    const float h00 = t2 * (2.0f * t - 3.0f) + 1.0f;
    const float h10 = t * (t - 1.0f) * (t - 1.0f);
    const float h01 = t2 * (3.0f - 2.0f * t);
    const float h11 = t2 * (t - 1.0f);
    return h00 * v0 + h01 * v1 + dx * (h10 * s_m[i] + h11 * s_m[i + 1]);
}

static __global__ void fdit_ot_tone_curve_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    const float* __restrict__ d_knots,
    const float* __restrict__ d_resid,
    int res_w, int res_h,
    const float* __restrict__ d_skin,
    int width, int height,
    FditOtToneCurveConfig cfg) {
    __shared__ float s_knots[260];   /* K+1 <= 257 entries */
    __shared__ float s_m[260];       /* Fritsch-Carlson tangents (PCHIP mode only) */

    const int K = cfg.num_knots;     /* validated to [4,256] host-side */
    const int tid = threadIdx.x;

    for (int i = tid; i <= K; i += blockDim.x) {
        s_knots[i] = d_knots[i];
    }
    __syncthreads();

    if (cfg.interp_mode == 1 && tid == 0) {
        const float inv_dx = static_cast<float>(K);   /* uniform domain spacing dx = 1/K */
        for (int i = 0; i <= K; ++i) {                /* initial Fritsch-Carlson slopes */
            if (i == 0) {
                s_m[i] = inv_dx * (s_knots[1] - s_knots[0]);
            } else if (i == K) {
                s_m[i] = inv_dx * (s_knots[K] - s_knots[K - 1]);
            } else {
                const float dl = inv_dx * (s_knots[i] - s_knots[i - 1]);
                const float dr = inv_dx * (s_knots[i + 1] - s_knots[i]);
                s_m[i] = (dl * dr > 0.0f) ? (0.5f * (dl + dr)) : 0.0f;
            }
        }
        for (int i = 0; i < K; ++i) {                 /* monotonicity limiter (alpha^2+beta^2 <= 9) */
            const float dsec = inv_dx * (s_knots[i + 1] - s_knots[i]);
            if (dsec == 0.0f) { s_m[i] = 0.0f; s_m[i + 1] = 0.0f; continue; }
            const float phi = s_m[i] / dsec;
            const float psi = s_m[i + 1] / dsec;
            const float r2 = phi * phi + psi * psi;
            if (r2 > 9.0f) {
                const float tau = 3.0f / sqrtf(r2);
                s_m[i]     = tau * phi * dsec;
                s_m[i + 1] = tau * psi * dsec;
            }
        }
    }
    __syncthreads();

    const int64_t total = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int xpix = static_cast<int>(idx % width);
        const int ypix = static_cast<int>(idx / width);
        const int64_t p = idx * 3;

        /* Read-before-write: exact in-place aliasing (d_in == d_out) is safe. */
        const float orig_r = ot_tone_sanitize(d_in[p]);
        const float orig_g = ot_tone_sanitize(d_in[p + 1]);
        const float orig_b = ot_tone_sanitize(d_in[p + 2]);

        /* Bounded local residual r(p): half-pixel-center bilinear sampling. */
        float rres = 0.0f;
        if (d_resid != nullptr) {
            float fx = (static_cast<float>(xpix) + 0.5f) * static_cast<float>(res_w) / static_cast<float>(width) - 0.5f;
            float fy = (static_cast<float>(ypix) + 0.5f) * static_cast<float>(res_h) / static_cast<float>(height) - 0.5f;
            fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(res_w - 1));   /* edge-clamp BEFORE floor */
            fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(res_h - 1));
            const float flx = floorf(fx);
            const float fly = floorf(fy);
            int ix0 = static_cast<int>(flx); if (ix0 < 0) ix0 = 0; if (ix0 > res_w - 1) ix0 = res_w - 1;
            int iy0 = static_cast<int>(fly); if (iy0 < 0) iy0 = 0; if (iy0 > res_h - 1) iy0 = res_h - 1;
            const int ix1 = (ix0 + 1 < res_w) ? (ix0 + 1) : (res_w - 1);
            const int iy1 = (iy0 + 1 < res_h) ? (iy0 + 1) : (res_h - 1);
            const float txw = fx - flx;
            const float tyw = fy - fly;
            const float r00 = d_resid[iy0 * res_w + ix0];
            const float r10 = d_resid[iy0 * res_w + ix1];
            const float r01 = d_resid[iy1 * res_w + ix0];
            const float r11 = d_resid[iy1 * res_w + ix1];
            const float ra = r00 + (r10 - r00) * txw;
            const float rb = r01 + (r11 - r01) * txw;
            rres = ra + (rb - ra) * tyw;
            rres = fminf(fmaxf(isfinite(rres) ? rres : 0.0f, -cfg.residual_bound), cfg.residual_bound);
        }

        /* Input domain conversion to linear RGB. */
        float lr, lg, lb;
        if (cfg.input_is_linear == 0) {
            lr = srgb_to_linear_d(orig_r); lg = srgb_to_linear_d(orig_g); lb = srgb_to_linear_d(orig_b);
        } else {
            lr = orig_r; lg = orig_g; lb = orig_b;
        }

        float graded_r, graded_g, graded_b;   /* graded result stays in the linear domain */
        if (cfg.color_mode == 0) {
            /* Rec.709 luminance-ratio optimal-transport tone curve. */
            const float Y = ot_tone_clamp01(0.2126f * lr + 0.7152f * lg + 0.0722f * lb);
            const float T_Y = ot_tone_eval_curve(s_knots, s_m, K, cfg.interp_mode, Y);
            const float Y_out = ot_tone_clamp01(T_Y + rres);
            const float scale = Y_out / fmaxf(Y, cfg.eps_ratio);
            graded_r = fminf(fmaxf(lr * scale, 0.0f), 1.0f);
            graded_g = fminf(fmaxf(lg * scale, 0.0f), 1.0f);
            graded_b = fminf(fmaxf(lb * scale, 0.0f), 1.0f);
        } else {
            /* Oklab L* warp with gamut-safe chroma scaling (hue preserving). */
            const float3 lab = rgb_to_oklab_d(make_float3(lr, lg, lb));
            const float Lc = ot_tone_clamp01(lab.x);
            const float T_L = ot_tone_eval_curve(s_knots, s_m, K, cfg.interp_mode, Lc);
            const float L_out = ot_tone_clamp01(T_L + rres);
            const float c_scale = fminf(1.0f, L_out / fmaxf(lab.x, cfg.eps_ratio));
            const float3 lab2 = make_float3(L_out, lab.y * c_scale, lab.z * c_scale);
            const float3 rgbl = oklab_to_rgb_d(lab2);
            graded_r = ot_tone_clamp01(rgbl.x); graded_g = ot_tone_clamp01(rgbl.y); graded_b = ot_tone_clamp01(rgbl.z);
        }

        /* Encode back to the display domain when the input was sRGB. */
        if (cfg.input_is_linear == 0) {
            graded_r = linear_to_srgb_d(graded_r);
            graded_g = linear_to_srgb_d(graded_g);
            graded_b = linear_to_srgb_d(graded_b);
        }

        /* Skin protection & dry/wet blend against the original samples. */
        float skinv = 0.0f;
        if (d_skin != nullptr) { skinv = ot_tone_sanitize(d_skin[idx]); }
        const float wgt = cfg.strength * (1.0f - skinv);
        d_out[p]     = orig_r + (graded_r - orig_r) * wgt;
        d_out[p + 1] = orig_g + (graded_g - orig_g) * wgt;
        d_out[p + 2] = orig_b + (graded_b - orig_b) * wgt;
    }
}

extern "C" {

FDIT_API void fdit_ot_tone_curve_default_config(FditOtToneCurveConfig* out_cfg) {
    if (out_cfg == nullptr) return;
    out_cfg->num_knots = 16;
    out_cfg->eps_density = 1e-3f;
    out_cfg->eps_ratio = 1e-4f;
    out_cfg->residual_bound = 0.15f;
    out_cfg->interp_mode = 1;      /* monotone Fritsch-Carlson PCHIP */
    out_cfg->color_mode = 0;       /* Rec.709 luminance ratio */
    out_cfg->input_is_linear = 0;  /* sRGB input domain */
    out_cfg->strength = 1.0f;
}

FDIT_API int32_t fdit_ot_tone_curve_build_knots_f32(
    const float* logits_k, int32_t num_knots, float eps_density, float* out_knots_kp1) {
    if (logits_k == nullptr || out_knots_kp1 == nullptr) return -1;
    if (num_knots < 4 || num_knots > 256) return -2;
    if (!std::isfinite(eps_density) || eps_density <= 0.0f) return -2;
    for (int32_t i = 0; i < num_knots; ++i) {
        if (!std::isfinite(logits_k[i])) return -2;
    }
    std::vector<double> wgt(static_cast<size_t>(num_knots), 0.0);
    double total = 0.0;
    for (int32_t i = 0; i < num_knots; ++i) {
        wgt[i] = ot_tone_softplus_stable(static_cast<double>(logits_k[i])) + static_cast<double>(eps_density);
        total += wgt[i];
    }
    if (!(total > 0.0)) return -2;   /* defensive: unreachable for validated finite inputs */

    const int32_t K = num_knots;
    std::vector<float> kv(static_cast<size_t>(K) + 1u, 0.0f);
    kv[0] = 0.0f;                    /* c_0 == 0 exactly */
    double acc = 0.0;
    for (int32_t i = 1; i < K; ++i) {          /* interior knots only */
        acc += wgt[static_cast<size_t>(i - 1)] / total;
        kv[i] = static_cast<float>(acc);
    }
    kv[K] = 1.0f;                              /* c_K == 1 exactly */
    for (int32_t i = 1; i < K; ++i) {          /* enforce strict f32 increase */
        if (!(kv[i] > kv[i - 1])) {
            kv[i] = std::nextafterf(kv[i - 1], 1.0f);
            if (!(kv[i] > kv[i - 1])) return -2;   /* defensive saturation guard */
        }
    }
    if (!(kv[K - 1] < kv[K])) return -2;       /* defensive: never triggers for K <= 256 */
    for (int32_t i = 0; i <= K; ++i) out_knots_kp1[i] = kv[i];
    return FDIT_OPT_OK;
}

FDIT_API int32_t fdit_ot_tone_curve_rgb_f32(
    const float* d_in_rgb_f32, float* d_out_rgb_f32, int32_t width, int32_t height,
    const float* d_knots_kp1, const float* d_local_residual_hw, int32_t res_w, int32_t res_h,
    const float* d_skin_protect_hw, const FditOtToneCurveConfig* cfg, cudaStream_t stream) {
    if (d_in_rgb_f32 == nullptr || d_out_rgb_f32 == nullptr || d_knots_kp1 == nullptr || cfg == nullptr) return -2;
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) return -2;

    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t img_bytes = npix * 3u * sizeof(float);

    /* 4-byte alignment for every device float pointer. */
    if ((reinterpret_cast<uintptr_t>(d_in_rgb_f32) & 3u) != 0u) return -2;
    if ((reinterpret_cast<uintptr_t>(d_out_rgb_f32) & 3u) != 0u) return -2;
    if ((reinterpret_cast<uintptr_t>(d_knots_kp1) & 3u) != 0u) return -2;
    if (d_local_residual_hw != nullptr && (reinterpret_cast<uintptr_t>(d_local_residual_hw) & 3u) != 0u) return -2;
    if (d_skin_protect_hw != nullptr && (reinterpret_cast<uintptr_t>(d_skin_protect_hw) & 3u) != 0u) return -2;

    /* Exact full aliasing (in-place) accepted; partial overlap rejected. */
    if (d_in_rgb_f32 != d_out_rgb_f32 && ptr_ranges_overlap(d_in_rgb_f32, img_bytes, d_out_rgb_f32, img_bytes)) return -2;

    /* Residual dimensions validated only when the residual buffer is provided. */
    if (d_local_residual_hw != nullptr &&
        (res_w <= 0 || res_h <= 0 || res_w > kMaxImageDim || res_h > kMaxImageDim)) return -2;

    /* Fail-closed cfg validation. */
    if (cfg->num_knots < 4 || cfg->num_knots > 256) return -2;
    if (!std::isfinite(cfg->eps_density) || cfg->eps_density <= 0.0f) return -2;
    if (!std::isfinite(cfg->eps_ratio) || cfg->eps_ratio <= 0.0f) return -2;
    if (!std::isfinite(cfg->residual_bound) || cfg->residual_bound < 0.0f) return -2;
    if (cfg->interp_mode != 0 && cfg->interp_mode != 1) return -2;
    if (cfg->color_mode != 0 && cfg->color_mode != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (!std::isfinite(cfg->strength) || cfg->strength < 0.0f || cfg->strength > 1.0f) return -2;

    /* Reject d_out overlapping any auxiliary device buffer (-2). */
    if (ptr_ranges_overlap(d_out_rgb_f32, img_bytes, d_knots_kp1, (static_cast<size_t>(cfg->num_knots) + 1u) * sizeof(float))) return -2;
    if (d_local_residual_hw != nullptr && ptr_ranges_overlap(d_out_rgb_f32, img_bytes, d_local_residual_hw, static_cast<size_t>(res_w) * static_cast<size_t>(res_h) * sizeof(float))) return -2;
    if (d_skin_protect_hw != nullptr && ptr_ranges_overlap(d_out_rgb_f32, img_bytes, d_skin_protect_hw, npix * sizeof(float))) return -2;

    dim3 block(256);
    const int64_t total = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    unsigned grid_blocks = static_cast<unsigned>((total + 255LL) / 256LL);
    if (grid_blocks > 4096u) grid_blocks = 4096u;   /* cap grid; grid-stride loop covers the rest */
    const unsigned grid = grid_blocks;

    fdit_ot_tone_curve_kernel<<<grid, block, 0, stream>>>(
        d_in_rgb_f32, d_out_rgb_f32, d_knots_kp1, d_local_residual_hw, res_w, res_h,
        d_skin_protect_hw, width, height, *cfg);
    return (cudaGetLastError() == cudaSuccess) ? FDIT_OPT_OK : FDIT_OPT_ERR_CUDA;
}

} // extern "C"

