/*
 * fdit_tone_curve.cu -- Wave FD-W21b (ferrite-dit)
 *
 * Pure-CUDA monotonic Fritsch-Carlson cubic Hermite parametric tone curve with
 * per-channel RGB / luminance-preserving masked curve engine.
 * Design constraints honored here:
 *   - ZERO internal cudaMalloc / cudaFree / cudaDeviceSynchronize / cudaMemcpy:
 *     every pointer reaches the kernel as a launch parameter => fully CUDA-Graph
 *     capture/replay safe (100% graph safe).
 *   - Fritsch-Carlson monotonic tangents m[i] are precomputed ON THE HOST in
 *     FP64 (zero spline solve on GPU) and passed by value in the kernel params
 *     struct (constant memory): zero device allocation for spline data.
 *   - Each CTA (256 threads) cooperatively bakes 4 x 512-entry FP32 LUTs into
 *     __shared__ float sLut[4][512] (8 KiB SMEM) ONCE, then every pixel is
 *     evaluated via linear interpolation in SMEM in a grid-stride loop.
 *   - Exact 3x uint32_t 0-ULP passthrough guarded by `if (dst != src)` when
 *     protect >= protect_thresh OR opacity <= 0 OR effective mask <= 0.
 *   - No __restrict__ on src/dst (in-place allowed); finite RGB clamped [0,1];
 *     size_t indexing (3*(size_t)i) so 1e38f inputs never overflow indices.
 *   - All kernels/helpers are static at file scope => `nm -g` exports ONLY the
 *     two FDIT_API C symbols declared in fdit_tone_curve.h.
 */

#include "fdit_tone_curve.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#define FDIT_TONE_LUT_SIZE 512

/* ------------------------------------------------------------------ */
/* Kernel parameter structs (passed BY VALUE => constant memory)      */
/* ------------------------------------------------------------------ */

struct FditCurveKernelData {
    int32_t num_knots;   /* [2,16]; enabled flag folded below            */
    int32_t enabled;     /* {0 = identity LUT baked, 1 = active curve}   */
    float   x[FDIT_TONE_CURVE_MAX_KNOTS];
    float   y[FDIT_TONE_CURVE_MAX_KNOTS];
    float   m[FDIT_TONE_CURVE_MAX_KNOTS]; /* Fritsch-Carlson tangents   */
};

struct FditToneKernelParams {
    FditCurveKernelData ch[4];   /* [master, red, green, blue]           */
    float   opacity;             /* [0,1]                                */
    float   protect_thresh;      /* [0.5,1]                              */
    int32_t preserve_chroma;     /* {0,1}                                */
    int32_t invert_mask;         /* {0,1}                                */
    int32_t input_is_linear;     /* {0 = sRGB domain, 1 = linear}        */
    int32_t identity_only;       /* {0,1}: all curves identity => 0-ULP fast path */
};

/* ------------------------------------------------------------------ */
/* Device helpers                                                      */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fdit_clamp01(float v) {
    /* NaN/Inf never pass through as NaN RGB: map all non-finite to 0. */
    if (!isfinite(v)) return 0.0f;
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* IEC 61966-2-1 sRGB transfer functions (mirrored exactly on host FP64 ref). */
static __device__ __forceinline__ float fdit_linear_to_srgb(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ float fdit_srgb_to_linear(float c) {
    c = fdit_clamp01(c);
    if (c <= 0.04045f) return c / 12.92f;
    float t = (c + 0.055f) / 1.055f;
    return powf(t, 2.4f);
}

/* Exact monotonic cubic Hermite evaluation of one channel's Fritsch-Carlson
 * spline at t in [0,1]. Reads only the by-value param struct (constant bank). */
static __device__ float fdit_hermite_eval(const FditCurveKernelData& c, float t) {
    if (!c.enabled || c.num_knots < 2) return t; /* identity fallback */
    t = fdit_clamp01(t);
    const int n = c.num_knots;
    int i = 0;
    while (i + 1 < n && c.x[i + 1] < t) ++i;      /* segment search     */
    if (i > n - 2) i = n - 2;                     /* clamp to last seg  */
    const float x0 = c.x[i], x1 = c.x[i + 1];
    const float h = x1 - x0;
    float s = (h > 0.0f) ? (t - x0) / h : 0.0f;
    if (s < 0.0f) s = 0.0f; else if (s > 1.0f) s = 1.0f;
    const float s2 = s * s, s3 = s2 * s;
    const float h00 = 2.0f * s3 - 3.0f * s2 + 1.0f;
    const float h10 = s3 - 2.0f * s2 + s;
    const float h01 = -2.0f * s3 + 3.0f * s2;
    const float h11 = s3 - s2;
    const float m0h = c.m[i] * h, m1h = c.m[i + 1] * h;
    return fdit_clamp01(c.y[i] * h00 + m0h * h10 + c.y[i + 1] * h01 + m1h * h11);
}

/* Linear interpolation inside a baked SMEM LUT (domain [0,1] -> value). */
static __device__ __forceinline__ float fdit_lut_sample(const float* lut, float v) {
    v = fdit_clamp01(v);
    const float f = v * (float)(FDIT_TONE_LUT_SIZE - 1);
    int i = (int)f;
    if (i > FDIT_TONE_LUT_SIZE - 2) i = FDIT_TONE_LUT_SIZE - 2;
    const float fr = f - (float)i;
    return lut[i] + fr * (lut[i + 1] - lut[i]);
}

/* ------------------------------------------------------------------ */
/* Main kernel: bake SMEM LUTs once per CTA, grid-stride over pixels.  */
/* ------------------------------------------------------------------ */

static __global__ void fdit_tone_curve_kernel(
    const float* src,
    const float* mask_opt,
    const float* protect_opt,
    float* dst,
    size_t total_pixels,
    const FditToneKernelParams P)
{
    __shared__ float sLut[4][FDIT_TONE_LUT_SIZE]; /* exactly 8 KiB */

    /* Cooperative LUT bake: entry j <-> domain t = j/511.
     * Skipped entirely on the identity-only fast path (uniform control flow:
     * __syncthreads() below is reached by every thread either way). */
    if (!P.identity_only) {
        for (int idx = (int)threadIdx.x; idx < 4 * FDIT_TONE_LUT_SIZE; idx += (int)blockDim.x) {
            const int c = idx >> 9;          /* idx / 512 */
            const int e = idx & (FDIT_TONE_LUT_SIZE - 1);
            const float t = (float)e / (float)(FDIT_TONE_LUT_SIZE - 1);
            sLut[c][e] = P.ch[c].enabled ? fdit_hermite_eval(P.ch[c], t) : t;
        }
    }
    __syncthreads();

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_pixels; i += stride) {
        const size_t base = 3u * i; /* size_t indexing: no overflow on huge images */

        /* ---- effective blend weight & protect gate ---- */
        float m_val = 1.0f;
        if (mask_opt != nullptr) {
            const float raw = mask_opt[i];
            m_val = isfinite(raw) ? raw : 0.0f;   /* NaN/Inf mask => skip effect */
        }
        if (P.invert_mask) m_val = 1.0f - m_val;
        m_val = fdit_clamp01(m_val);

        float p_val = 0.0f;
        if (protect_opt != nullptr) {
            const float raw = protect_opt[i];
            p_val = isfinite(raw) ? raw : 0.0f;   /* NaN/Inf protect => no protect */
        }

        const float t_eff = P.opacity * m_val;
        /* Identity-curve fast path joins the exact 0-ULP passthrough gate. */
        const bool passthrough = P.identity_only || (p_val >= P.protect_thresh) || (t_eff <= 0.0f);

        if (passthrough) {
            /* Exact 0-ULP bitwise passthrough of the source RGB triple. */
            if (dst != src) {
                const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
                uint32_t* db = reinterpret_cast<uint32_t*>(dst);
                db[base + 0u] = sb[base + 0u];
                db[base + 1u] = sb[base + 1u];
                db[base + 2u] = sb[base + 2u];
            }
            continue;
        }

        /* ---- sanitize finite RGB into [0,1] ---- */
        const float r0 = fdit_clamp01(src[base + 0u]);
        const float g0 = fdit_clamp01(src[base + 1u]);
        const float b0 = fdit_clamp01(src[base + 2u]);

        float ro, go, bo;
        const bool srgb_dom = (P.input_is_linear == 0);

        if (P.preserve_chroma) {
            /* Luminance-preserving mode: decode to linear, scale RGB ratio by f(Y)/Y,
             * with a smoothstep toe blend below Y_TOE that preserves lifted blacks
             * (no step cliff at the boundary, no f(Y)/Y blow-up near black). */
            const float rl = srgb_dom ? fdit_srgb_to_linear(r0) : r0;
            const float gl = srgb_dom ? fdit_srgb_to_linear(g0) : g0;
            const float bl = srgb_dom ? fdit_srgb_to_linear(b0) : b0;
            const float Y = fdit_clamp01(0.2126f * rl + 0.7152f * gl + 0.0722f * bl);
            const float fy = fdit_lut_sample(sLut[0], Y);

            const float Y_TOE = 0.05f;
            float w = Y / Y_TOE;                       /* smoothstep toe weight */
            w = w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
            w = w * w * (3.0f - 2.0f * w);

            float ratio_hi = (Y > 1e-6f) ? (fy / Y)    /* hue/chroma preserving scale */
                                         : (P.ch[0].enabled ? P.ch[0].m[0] : 1.0f);
            if (!(ratio_hi >= 0.0f)) ratio_hi = 0.0f;  /* NaN guard */

            /* Toe target: master curve applied per channel keeps lifted blacks finite. */
            const float tr = fdit_lut_sample(sLut[0], rl);
            const float tg = fdit_lut_sample(sLut[0], gl);
            const float tb = fdit_lut_sample(sLut[0], bl);

            ro = fdit_clamp01(tr + (rl * ratio_hi - tr) * w);
            go = fdit_clamp01(tg + (gl * ratio_hi - tg) * w);
            bo = fdit_clamp01(tb + (bl * ratio_hi - tb) * w);
            if (srgb_dom) {
                ro = fdit_linear_to_srgb(ro);
                go = fdit_linear_to_srgb(go);
                bo = fdit_linear_to_srgb(bo);
            }
        } else {
            /* Per-channel RGB curves: master applied FIRST, then each channel's own curve. */
            auto eval_chain = [&](float v, int own_lut) -> float {
                if (!P.ch[0].enabled && own_lut < 0) return v; /* pure identity: no domain round-trip */
                float x = srgb_dom ? fdit_srgb_to_linear(v) : v;
                if (P.ch[0].enabled) x = fdit_lut_sample(sLut[0], x);
                if (own_lut >= 0) x = fdit_lut_sample(sLut[own_lut], x);
                return srgb_dom ? fdit_linear_to_srgb(x) : x;
            };
            ro = eval_chain(r0, P.ch[1].enabled ? 1 : -1);
            go = eval_chain(g0, P.ch[2].enabled ? 2 : -1);
            bo = eval_chain(b0, P.ch[3].enabled ? 3 : -1);
        }

        /* ---- mask/opacity blend in encoded domain ---- */
        dst[base + 0u] = r0 + (ro - r0) * t_eff;
        dst[base + 1u] = g0 + (go - g0) * t_eff;
        dst[base + 2u] = b0 + (bo - b0) * t_eff;
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (static => not exported)                               */
/* ------------------------------------------------------------------ */

/* Fritsch-Carlson monotonic tangents in FP64 (pchip-style weighted harmonic
 * mean; guarantees zero overshoot/ringing on monotone knot data). */
static void fdit_fc_tangents_fp64(const FditCurveChannel& ch, double* m_out) {
    const int n = ch.num_knots;
    if (n < 2) return;
    double dx[FDIT_TONE_CURVE_MAX_KNOTS];
    double dy[FDIT_TONE_CURVE_MAX_KNOTS];
    double d[FDIT_TONE_CURVE_MAX_KNOTS];
    for (int i = 0; i + 1 < n; ++i) {
        dx[i] = (double)ch.x[i + 1] - (double)ch.x[i];
        dy[i] = (double)ch.y[i + 1] - (double)ch.y[i];
        d[i] = dy[i] / dx[i];
    }
    m_out[0] = d[0];
    m_out[n - 1] = d[n - 2];
    for (int i = 1; i + 1 < n; ++i) {
        const double dl = d[i - 1], dr = d[i];
        if (dl * dr <= 0.0) { m_out[i] = 0.0; continue; }
        const double hl = dx[i - 1], hr = dx[i];
        const double w1 = 2.0 * hr + hl;   /* paired with left slope  */
        const double w2 = hr + 2.0 * hl;   /* paired with right slope */
        m_out[i] = (w1 + w2) / (w1 / dl + w2 / dr);
    }
}

static bool fdit_channel_valid(const FditCurveChannel& c) {
    if (c.enabled != 0 && c.enabled != 1) return false;
    const int n = c.num_knots;
    if (n < 2 || n > FDIT_TONE_CURVE_MAX_KNOTS) return false;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(c.x[i]) || !std::isfinite(c.y[i])) return false;
        if (c.x[i] < 0.0f || c.x[i] > 1.0f) return false;
        if (c.y[i] < 0.0f || c.y[i] > 1.0f) return false;
    }
    if (c.x[0] != 0.0f || c.x[n - 1] != 1.0f) return false;
    for (int i = 0; i + 1 < n; ++i) {
        if (!(c.x[i + 1] > c.x[i])) return false; /* strictly increasing */
    }
    return true;
}

static int32_t fdit_validate_cfg(const FditToneCurveConfig* cfg) {
    if (!fdit_channel_valid(cfg->master)) return -2;
    if (!fdit_channel_valid(cfg->red)) return -2;
    if (!fdit_channel_valid(cfg->green)) return -2;
    if (!fdit_channel_valid(cfg->blue)) return -2;
    if (!std::isfinite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return -2;
    if (!std::isfinite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->preserve_chroma != 0 && cfg->preserve_chroma != 1) return -2;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    if (cfg->reserved != 0) return -2;
    return 0;
}

static void fdit_fill_kernel_params(FditToneKernelParams& P, const FditToneCurveConfig* cfg) {
    const FditCurveChannel* src_ch[4] = { &cfg->master, &cfg->red, &cfg->green, &cfg->blue };
    double m_buf[FDIT_TONE_CURVE_MAX_KNOTS];
    for (int c = 0; c < 4; ++c) {
        const FditCurveChannel& sc = *src_ch[c];
        FditCurveKernelData& kd = P.ch[c];
        kd.num_knots = sc.num_knots;
        kd.enabled = sc.enabled;
        for (int i = 0; i < FDIT_TONE_CURVE_MAX_KNOTS; ++i) {
            kd.x[i] = sc.x[i];
            kd.y[i] = sc.y[i];
            kd.m[i] = 0.0f;
        }
        if (sc.enabled && sc.num_knots >= 2) {
            fdit_fc_tangents_fp64(sc, m_buf);           /* FP64 on HOST only */
            for (int i = 0; i < sc.num_knots; ++i) kd.m[i] = (float)m_buf[i];
        }
    }
    P.opacity = cfg->opacity;
    P.protect_thresh = cfg->protect_thresh;
    P.preserve_chroma = cfg->preserve_chroma;
    P.invert_mask = cfg->invert_mask;
    P.input_is_linear = cfg->input_is_linear;
    auto ident_ch = [](const FditCurveChannel& c) {
        return !c.enabled ||
               (c.num_knots == 2 && c.x[0] == 0.0f && c.x[1] == 1.0f &&
                c.y[0] == 0.0f && c.y[1] == 1.0f);
    };
    P.identity_only = (!cfg->preserve_chroma) && ident_ch(cfg->master) && ident_ch(cfg->red) &&
                      ident_ch(cfg->green) && ident_ch(cfg->blue);
}

/* Wrap-safe byte-range overlap test; conservative (true) on pointer wrap. */
static bool fdit_ranges_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (an == 0 || bn == 0) return false;
    const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    const uintptr_t umax = ~(uintptr_t)0;
    if (ap > umax - (an - 1u)) return true; /* end would wrap => assume overlap */
    if (bp > umax - (bn - 1u)) return true;
    const uintptr_t ae = ap + (an - 1u), be = bp + (bn - 1u);
    return !(ae < bp || be < ap);
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

void fdit_tone_curve_default_config(FditToneCurveConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    std::memset(out_cfg, 0, sizeof(*out_cfg));
    FditCurveChannel ident{};
    ident.num_knots = 2;
    ident.x[0] = 0.0f; ident.x[1] = 1.0f;
    ident.y[0] = 0.0f; ident.y[1] = 1.0f;
    ident.enabled = 1;
    out_cfg->master = ident;
    out_cfg->red = ident;
    out_cfg->green = ident;
    out_cfg->blue = ident;
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->preserve_chroma = 0;
    out_cfg->invert_mask = 0;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved = 0;
}

int32_t fdit_tone_curve_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_mask_hw_opt,
    const float* d_protect_hw_opt,
    float* d_dst_rgb_hwc,
    int32_t width, int32_t height,
    const FditToneCurveConfig* cfg,
    cudaStream_t stream)
{
    /* ---- required pointers ---- */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) return -1;

    /* ---- dims & overflow ---- */
    if (width <= 0 || height <= 0) return -2;
    const size_t total_pixels = (size_t)(uint32_t)width * (size_t)(uint32_t)height;
    if (total_pixels > ((SIZE_MAX - 2u) / 3u)) return -2; /* base+2 index overflow guard */

    /* ---- alignment (<4B rejected) ---- */
    auto aligned4 = [](const void* p) { return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u; };
    if (!aligned4(d_src_rgb_hwc) || !aligned4(d_dst_rgb_hwc) || !aligned4(cfg)) return -2;
    if (d_mask_hw_opt != nullptr && !aligned4(d_mask_hw_opt)) return -2;
    if (d_protect_hw_opt != nullptr && !aligned4(d_protect_hw_opt)) return -2;

    /* ---- partial overlap guards (wrap-safe byte ranges) ---- */
    const size_t src_bytes = total_pixels * 3u * sizeof(float);
    const size_t plane_bytes = total_pixels * sizeof(float);
    /* dst==src exact aliasing (in-place) allowed; PARTIAL src/dst overlap rejected. */
    if (d_dst_rgb_hwc != d_src_rgb_hwc &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_src_rgb_hwc, src_bytes)) return -2;
    /* Any dst/mask or dst/protect overlap rejected (includes exact aliasing). */
    if (d_mask_hw_opt != nullptr &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_mask_hw_opt, plane_bytes)) return -2;
    if (d_protect_hw_opt != nullptr &&
        fdit_ranges_overlap(d_dst_rgb_hwc, src_bytes, d_protect_hw_opt, plane_bytes)) return -2;

    /* ---- config validation ---- */
    const int32_t vrc = fdit_validate_cfg(cfg);
    if (vrc != 0) return vrc;

    /* ---- build by-value kernel params (host FP64 tangents -> FP32) ---- */
    FditToneKernelParams P{};
    fdit_fill_kernel_params(P, cfg);

    /* ---- launch: zero allocations, zero syncs => graph-capture safe ---- */
    const unsigned blocks = (unsigned)((total_pixels + 255u) / 256u);
    const unsigned capped = blocks > 2048u ? 2048u : blocks;
    cudaGetLastError(); /* clear stale error state so we only report OUR launch */
    fdit_tone_curve_kernel<<<capped, 256, 0, stream>>>(
        d_src_rgb_hwc, d_mask_hw_opt, d_protect_hw_opt, d_dst_rgb_hwc, total_pixels, P);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
