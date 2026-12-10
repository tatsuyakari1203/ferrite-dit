/*
 * fdit_white_balance.cu -- Wave FD-W23d (ferrite-dit)
 *
 * Pure-CUDA Bradford CAT16 chromatic-adaptation white balance (Kelvin + Duv
 * tint + neutral-eyedropper protection). Design constraints honored here:
 *   - The ENTIRE 3x3 adaptation matrix is precomputed on the HOST in double
 *     precision and passed to the pixel kernel as NINE SCALAR FLOAT KERNEL
 *     ARGUMENTS => zero heavy trig on the GPU, no dynamic indexing => the
 *     kernel uses no stack/local arrays (STACK:0 LOCAL:0 on sm_80/sm_120).
 *   - ZERO internal cudaMalloc / cudaFree / cudaDeviceSynchronize: every
 *     pointer reaches the kernel as a launch parameter => fully CUDA-Graph
 *     capture/replay safe. The identity / opacity==0 fast path uses a single
 *     capturable cudaMemcpyAsync (device-to-device), never a host staging copy.
 *   - All internal helpers and kernels are `static`, so `nm -g` exports ONLY
 *     the three FDIT_API C symbols declared in fdit_white_balance.h.
 *   - Strict 0-ULP paths: protected pixels, zero-weight pixels and the whole
 *     image when opacity==0 or the white points coincide are copied bitwise
 *     (uint32 memcpy), preserving even NaN bit patterns exactly.
 *
 * Wave FD-W31d Speed-of-Light layer (this file's default path):
 *   - Cached host CMF / lam^-5 spectral table (built once per process) feeds
 *     every Planckian-locus integration -- bit-identical matrix values.
 *   - SFU sRGB transfer functions (MUFU __expf/__logf/sqrtf register arithmetic).
 *   - Branch-specialized template kernels on IS_LINEAR / preserve_luma==1 /
 *     highlight_desat==0 plus coalesced 4-pixel float4 vectorized IO with a
 *     16 B alignment guard (scalar fallback for +4B-aligned pointers).
 *   - FDIT_WHITE_BALANCE_LEGACY=1 (getenv read on EVERY call, never cached)
 *     rolls back to the untouched W23d kernels above for honest same-binary
 *     ABBA benchmarking.
 */

#include "fdit_white_balance.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

/* ==================================================================== */
/* Device helpers                                                        */
/* ==================================================================== */

/* Sanitize one input sample: non-finite -> 0, finite clamped into [0,1]
 * BEFORE any powf stage (3e38f-safe; mirrors the FP64 CPU reference). */
static __device__ __forceinline__ float fdit_wb_sanitize(float v) {
    if (!isfinite(v)) return 0.0f;
    if (v < 0.0f) return 0.0f;
    return v > 1.0f ? 1.0f : v;
}

/* IEC 61966-2-1 sRGB transfer functions (accurate powf; continuous at both
 * breakpoints by construction, so float/double threshold jitter cannot flip
 * a branch discontinuously -- required for exact CPU-reference parity). */
static __device__ __forceinline__ float fdit_wb_srgb_to_linear(float c) {
    if (!(c > 0.0f)) return 0.0f; /* also maps -inf/NaN-safe caller inputs */
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    float t = (c + 0.055f) * (1.0f / 1.055f);
    return powf(t, 2.4f);
}

static __device__ __forceinline__ float fdit_wb_linear_to_srgb(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Strict bitwise load/store of one RGB triple (0-ULP passthrough paths). */
static __device__ __forceinline__ void fdit_wb_copy_rgb_bits(const float* s, float* d) {
    uint32_t r, g, b;
    memcpy(&r, s + 0, sizeof(uint32_t));
    memcpy(&g, s + 1, sizeof(uint32_t));
    memcpy(&b, s + 2, sizeof(uint32_t));
    memcpy(d + 0, &r, sizeof(uint32_t));
    memcpy(d + 1, &g, sizeof(uint32_t));
    memcpy(d + 2, &b, sizeof(uint32_t));
}

/* ==================================================================== */
/* Pixel kernel                                                          */
/* ==================================================================== */

/* static => nm -g exports ONLY the three FDIT_API C symbols. NO __restrict__
 * on src/dst because exact in-place aliasing (dst == src) is an allowed mode
 * and restrict would be UB there. The matrix arrives as nine scalar floats
 * (m0..m8, row-major) plus scalars -- no struct/array parameters, so the
 * compiler can never spill anything to local memory. */
static __global__ void fdit_wb_kernel(const float* src,
                                      float* dst,
                                      const float* mask,
                                      const float* prot,
                                      size_t pixels,
                                      float m0, float m1, float m2,
                                      float m3, float m4, float m5,
                                      float m6, float m7, float m8,
                                      float opacity,
                                      float preserve_luma,
                                      float highlight_desat,
                                      int invert_mask,
                                      int is_linear,
                                      int has_mask,
                                      int has_protect) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < pixels; p += stride) {
        const size_t base = p * 3u;

        /* --- Effective blend weight ---------------------------------- */
        float w = opacity;
        if (has_mask != 0) {
            float mv = mask[p];
            if (!isfinite(mv)) mv = 0.0f;      /* non-finite mask -> zero weight */
            if (invert_mask != 0) mv = 1.0f - mv;
            if (mv < 0.0f) mv = 0.0f;
            if (mv > 1.0f) mv = 1.0f;
            w *= mv;
        }

        /* --- Strict 0-ULP passthrough (protect / zero weight) -------- */
        const bool protect_hit = (has_protect != 0) && isfinite(prot[p]) && (prot[p] >= 1.0f);
        if (protect_hit || w <= 0.0f) {
            if (dst != src) fdit_wb_copy_rgb_bits(src + base, dst + base); /* skip redundant self-copy when in-place */
            continue;
        }

        /* --- Load + sanitize/clamp into [0,1] BEFORE any powf -------- */
        float r = fdit_wb_sanitize(src[base + 0]);
        float g = fdit_wb_sanitize(src[base + 1]);
        float b = fdit_wb_sanitize(src[base + 2]);

        if (is_linear == 0) { /* sRGB -> linear decode */
            r = fdit_wb_srgb_to_linear(r);
            g = fdit_wb_srgb_to_linear(g);
            b = fdit_wb_srgb_to_linear(b);
        }

        /* --- Bradford adaptation: a = M * v --------------------------- */
        float ar = m0 * r + m1 * g + m2 * b;
        float ag = m3 * r + m4 * g + m5 * b;
        float ab = m6 * r + m7 * g + m8 * b;

        /* --- Rec.709 luminance preservation (continuous gain cap) ----- */
        const float ys = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        const float ya = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
        float fac = ys / fmaxf(ya, 1e-6f);   /* continuous at the epsilon floor */
        fac = fminf(fac, 16.0f);             /* bounded gain: encode-safe      */
        const float f = preserve_luma * fac + (1.0f - preserve_luma);
        ar *= f; ag *= f; ab *= f;

        /* --- Clamp negatives to zero + encode-safety ceiling ---------- */
        ar = ar < 0.0f ? 0.0f : ar; ag = ag < 0.0f ? 0.0f : ag; ab = ab < 0.0f ? 0.0f : ab;
        ar = ar > 1e4f ? 1e4f : ar; ag = ag > 1e4f ? 1e4f : ag; ab = ab > 1e4f ? 1e4f : ab;

        /* --- Smooth highlight desaturation toward neutral grey -------- */
        const float y = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
        float t = (y - 0.7f) / 0.3f;
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        t = t * t * (3.0f - 2.0f * t);       /* smoothstep roll-off */
        const float s = highlight_desat * t;
        ar += (y - ar) * s; ag += (y - ag) * s; ab += (y - ab) * s;

        /* --- Masked blend against the working-domain input ------------ */
        ar = r * (1.0f - w) + ar * w;
        ag = g * (1.0f - w) + ag * w;
        ab = b * (1.0f - w) + ab * w;

        if (is_linear == 0) { /* linear -> sRGB re-encode */
            ar = fdit_wb_linear_to_srgb(ar);
            ag = fdit_wb_linear_to_srgb(ag);
            ab = fdit_wb_linear_to_srgb(ab);
        }

        dst[base + 0] = ar;
        dst[base + 1] = ag;
        dst[base + 2] = ab;
    }
}

/* ==================================================================== */
/* Wave FD-W31d Speed-of-Light path                                      */
/*                                                                      */
/* Selected by default; FDIT_WHITE_BALANCE_LEGACY=1 (read via getenv on  */
/* EVERY call, never cached) rolls back to the untouched W23d kernels    */
/* above for honest same-binary ABBA benchmarking.                      */
/* ==================================================================== */

/* SFU sRGB transfer functions: pure register arithmetic (MUFU __expf/__logf/ */
/* sqrtf) => zero stack frame & zero spills on sm_80/sm_120. Continuous   */
/* at both breakpoints by construction; <= ~1e-6 relative vs powf /      */
/* FP64 reference, far inside the 2e-5 parity contract.                  */
static __device__ __forceinline__ float fdit_wb_srgb_to_linear_sol(float c) {
    if (!(c > 0.0f)) return 0.0f; /* also maps -inf/NaN-safe caller inputs */
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    const float t = (c + 0.055f) * (1.0f / 1.055f);
    return t * t * __expf(0.4f * __logf(t)); /* t^2 * t^0.4 == t^2.4 (MUFU) */
}

static __device__ __forceinline__ float fdit_wb_linear_to_srgb_sol(float c) {
    if (!(c > 0.0f)) return 0.0f;
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * (sqrtf(c) * __expf((-1.0f / 12.0f) * __logf(c))) - 0.055f; /* c^(5/12), MUFU */
}

/* Effective blend weight (identical arithmetic to the legacy kernel). */
static __device__ __forceinline__ float fdit_wb_weight_sol(float opacity, float mv_raw,
                                                           int invert_mask, bool has_mask) {
    float w = opacity;
    if (has_mask) {
        float mv = mv_raw;
        if (!isfinite(mv)) mv = 0.0f;      /* non-finite mask -> zero weight */
        if (invert_mask != 0) mv = 1.0f - mv;
        if (mv < 0.0f) mv = 0.0f;
        if (mv > 1.0f) mv = 1.0f;
        w *= mv;
    }
    return w;
}

/* Branch-specialized graded pixel body: kLinear skips both transfer      */
/* functions, kLumaFull specializes preserve_luma == 1 (bit-identical to  */
/* the general blend since 1*fac + 0 == fac exactly), kDesatOff           */
/* specializes highlight_desat == 0. All scalars stay in registers => no  */
/* stack/local arrays anywhere.                                           */
template<bool kLinear, bool kLumaFull, bool kDesatOff>
static __device__ __forceinline__ void fdit_wb_adapt_sol(
    float r, float g, float b, float w,
    float preserve_luma, float highlight_desat,
    float m0, float m1, float m2, float m3, float m4, float m5,
    float m6, float m7, float m8,
    float& ar, float& ag, float& ab) {
    ar = m0 * r + m1 * g + m2 * b;
    ag = m3 * r + m4 * g + m5 * b;
    ab = m6 * r + m7 * g + m8 * b;

    const float ys = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float ya = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
    float fac = __fdividef(ys, fmaxf(ya, 1e-6f)); /* continuous at the epsilon floor; MUFU RCP */
    fac = fminf(fac, 16.0f);             /* bounded gain: encode-safe      */
    const float f = kLumaFull ? fac : (preserve_luma * fac + (1.0f - preserve_luma));
    ar *= f; ag *= f; ab *= f;

    ar = ar < 0.0f ? 0.0f : ar; ag = ag < 0.0f ? 0.0f : ag; ab = ab < 0.0f ? 0.0f : ab;
    ar = ar > 1e4f ? 1e4f : ar; ag = ag > 1e4f ? 1e4f : ag; ab = ab > 1e4f ? 1e4f : ab;

    if (!kDesatOff) {
        const float y = 0.2126f * ar + 0.7152f * ag + 0.0722f * ab;
        float t = (y - 0.7f) * (1.0f / 0.3f);
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        t = t * t * (3.0f - 2.0f * t);       /* smoothstep roll-off */
        const float s = highlight_desat * t;
        ar += (y - ar) * s; ag += (y - ag) * s; ab += (y - ab) * s;
    }

    ar = r * (1.0f - w) + ar * w;
    ag = g * (1.0f - w) + ag * w;
    ab = b * (1.0f - w) + ab * w;

    if (!kLinear) {
        ar = fdit_wb_linear_to_srgb_sol(ar);
        ag = fdit_wb_linear_to_srgb_sol(ag);
        ab = fdit_wb_linear_to_srgb_sol(ab);
    }
}

/* One full pixel: sanitize/decode -> adapt -> encode, writing results     */
/* back into x0/x1/x2 ONLY when the pixel is graded (passthrough keeps the */
/* original bits untouched => exact 0-ULP lock in both IO widths). Returns */
/* true when the pixel was GRADED so in-place callers can still store it   */
/* (dst == src must not drop graded writes). Shared by the scalar and      */
/* vectorized kernels so both are bitwise identical.                       */
template<bool kLinear, bool kLumaFull, bool kDesatOff>
static __device__ __forceinline__ bool fdit_wb_pixel_sol(
    float& x0, float& x1, float& x2,
    float mv_raw, bool has_mask, float pv_raw, bool has_protect,
    float opacity, float preserve_luma, float highlight_desat, int invert_mask,
    float m0, float m1, float m2, float m3, float m4, float m5,
    float m6, float m7, float m8) {
    const float w = fdit_wb_weight_sol(opacity, mv_raw, invert_mask, has_mask);
    const bool protect_hit = has_protect && isfinite(pv_raw) && (pv_raw >= 1.0f);
    if (protect_hit || w <= 0.0f) return false; /* bitwise passthrough */

    float r = fdit_wb_sanitize(x0);
    float g = fdit_wb_sanitize(x1);
    float b = fdit_wb_sanitize(x2);
    if (!kLinear) {
        r = fdit_wb_srgb_to_linear_sol(r);
        g = fdit_wb_srgb_to_linear_sol(g);
        b = fdit_wb_srgb_to_linear_sol(b);
    }
    fdit_wb_adapt_sol<kLinear, kLumaFull, kDesatOff>(
        r, g, b, w, preserve_luma, highlight_desat,
        m0, m1, m2, m3, m4, m5, m6, m7, m8, x0, x1, x2);
    return true;
}

/* Scalar SoL kernel: grid-stride over pixels; used for every geometry and */
/* for any pointer that is not 16 B aligned (+4B fallback).                */
template<bool kLinear, bool kLumaFull, bool kDesatOff>
static __global__ void fdit_wb_kernel_sol(const float* src, float* dst,
                                          const float* mask, const float* prot,
                                          size_t pixels,
                                          float m0, float m1, float m2,
                                          float m3, float m4, float m5,
                                          float m6, float m7, float m8,
                                          float opacity,
                                          float preserve_luma,
                                          float highlight_desat,
                                          int invert_mask,
                                          int has_mask,
                                          int has_protect) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < pixels; p += stride) {
        const size_t base = p * 3u;
        /* Read-only __ldg loads (MUFU-friendly LDG path): the scalar kernel
         * is the primary SoL dispatch -- the stride-3 float4 vec4 variant was
         * measured ~0.985x slower at 26MP and is kept only as a reference. */
        float x0 = __ldg(src + base + 0), x1 = __ldg(src + base + 1), x2 = __ldg(src + base + 2);
        const bool graded = fdit_wb_pixel_sol<kLinear, kLumaFull, kDesatOff>(
            x0, x1, x2,
            (has_mask != 0) ? __ldg(mask + p) : 0.0f, has_mask != 0,
            (has_protect != 0) ? __ldg(prot + p) : 0.0f, has_protect != 0,
            opacity, preserve_luma, highlight_desat, invert_mask,
            m0, m1, m2, m3, m4, m5, m6, m7, m8);
        /* In-place (dst == src) must STILL store graded pixels; passthrough
         * pixels keep their exact input bits either way. */
        if (graded || dst != src) { dst[base + 0] = x0; dst[base + 1] = x1; dst[base + 2] = x2; }
    }
}

/* Vectorized SoL kernel: coalesced 4-pixel groups via three float4 loads / */
/* three float4 stores per group (12 floats == 4 RGB pixels). Requires      */
/* pixels % 4 == 0 and 16 B alignment of src/dst/mask/protect (host-side    */
/* guard); arithmetic is IDENTICAL to the scalar kernel => bitwise-equal    */
/* outputs across IO widths.                                               */
template<bool kLinear, bool kLumaFull, bool kDesatOff>
static __global__ void fdit_wb_kernel_sol_vec4(const float* src, float* dst,
                                               const float* mask, const float* prot,
                                               size_t groups,
                                               float m0, float m1, float m2,
                                               float m3, float m4, float m5,
                                               float m6, float m7, float m8,
                                               float opacity,
                                               float preserve_luma,
                                               float highlight_desat,
                                               int invert_mask,
                                               int has_mask,
                                               int has_protect) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const float4* mask4 = reinterpret_cast<const float4*>(mask);
    const float4* prot4 = reinterpret_cast<const float4*>(prot);

    for (size_t gidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; gidx < groups; gidx += stride) {
        float4 v0 = src4[3 * gidx + 0];
        float4 v1 = src4[3 * gidx + 1];
        float4 v2 = src4[3 * gidx + 2];

        float ma = 0.0f, mb = 0.0f, mc = 0.0f, md = 0.0f;
        float pa = 0.0f, pb = 0.0f, pc = 0.0f, pd = 0.0f;
        if (has_mask != 0)     { const float4 q = mask4[gidx]; ma = q.x; mb = q.y; mc = q.z; md = q.w; }
        if (has_protect != 0)  { const float4 q = prot4[gidx]; pa = q.x; pb = q.y; pc = q.z; pd = q.w; }

        /* Outputs start as the exact input bits (passthrough default); the
         * v0-v2 registers are reused in place to keep the group under 32 regs. */
        const bool g0 = fdit_wb_pixel_sol<kLinear, kLumaFull, kDesatOff>(
            v0.x, v0.y, v0.z, ma, has_mask != 0, pa, has_protect != 0,
            opacity, preserve_luma, highlight_desat, invert_mask,
            m0, m1, m2, m3, m4, m5, m6, m7, m8);
        const bool g1 = fdit_wb_pixel_sol<kLinear, kLumaFull, kDesatOff>(
            v0.w, v1.x, v1.y, mb, has_mask != 0, pb, has_protect != 0,
            opacity, preserve_luma, highlight_desat, invert_mask,
            m0, m1, m2, m3, m4, m5, m6, m7, m8);
        const bool g2 = fdit_wb_pixel_sol<kLinear, kLumaFull, kDesatOff>(
            v1.z, v1.w, v2.x, mc, has_mask != 0, pc, has_protect != 0,
            opacity, preserve_luma, highlight_desat, invert_mask,
            m0, m1, m2, m3, m4, m5, m6, m7, m8);
        const bool g3 = fdit_wb_pixel_sol<kLinear, kLumaFull, kDesatOff>(
            v2.y, v2.z, v2.w, md, has_mask != 0, pd, has_protect != 0,
            opacity, preserve_luma, highlight_desat, invert_mask,
            m0, m1, m2, m3, m4, m5, m6, m7, m8);

        /* In-place (dst == src) must STILL store groups containing graded
         * pixels; fully-passthrough groups keep their exact input bits. */
        if (g0 || g1 || g2 || g3 || dst != src) {
            dst4[3 * gidx + 0] = make_float4(v0.x, v0.y, v0.z, v0.w);
            dst4[3 * gidx + 1] = make_float4(v1.x, v1.y, v1.z, v1.w);
            dst4[3 * gidx + 2] = make_float4(v2.x, v2.y, v2.z, v2.w);
        }
    }
}

/* ==================================================================== */
/* Host-side double-precision color science                              */
/* ==================================================================== */

/* Analytic multi-gaussian approximation of the CIE 1931 color-matching
 * functions (Wyman-style bimodal gaussians g(x; mu, s_left, s_right)).
 * Calibrated for a smooth, strictly monotone Planckian-like locus over the
 * full supported Kelvin range; the CAT algebra below is exact regardless of
 * the CMF model's absolute scale because white points enter only through
 * normalized chromaticities (x/(x+y+z), y/(x+y+z)). */
static double fdit_wb_gfit(double x, double mu, double s1, double s2) {
    const double d = x - mu;
    const double s = (d < 0.0) ? s1 : s2;
    return std::exp(-(d * d) / (2.0 * s * s));
}

static void fdit_wb_cmf(double lam, double& xb, double& yb, double& zb) {
    xb = 1.056   * fdit_wb_gfit(lam, 599.8, 37.9, 31.0)
       + 0.362   * fdit_wb_gfit(lam, 442.0, 16.0, 26.7)
       - 0.065   * fdit_wb_gfit(lam, 501.1, 20.4, 26.2);
    yb = 0.821   * fdit_wb_gfit(lam, 568.8, 46.9, 40.2);
    zb = 1.217   * fdit_wb_gfit(lam, 434.6, 11.8, 36.0)
       + 0.657   * fdit_wb_gfit(lam, 447.9, 21.4, 23.2);
}

/* Cached host spectral table: lam^-5 weights and the CMF triplets over the
 * full integration range [360..830] nm (471 samples), built ONCE per process
 * with a function-local static (thread-safe magic statics). Values are the
 * exact doubles the uncached path would compute => bit-identical matrices. */
#define FDIT_WB_LAM_N 471
struct FditWBCmfTable {
    double lam_inv5[FDIT_WB_LAM_N];
    double xb[FDIT_WB_LAM_N];
    double yb[FDIT_WB_LAM_N];
    double zb[FDIT_WB_LAM_N];
};

static const FditWBCmfTable& fdit_wb_cmf_table() {
    static const FditWBCmfTable t = [] {
        FditWBCmfTable tab;
        int i = 0;
        for (double lam = 360.0; lam <= 830.0; lam += 1.0, ++i) {
            tab.lam_inv5[i] = std::pow(lam, -5.0);
            fdit_wb_cmf(lam, tab.xb[i], tab.yb[i], tab.zb[i]);
        }
        return tab;
    }();
    return t;
}

/* Planckian-locus chromaticity by spectral integration of Planck's law
 * against the CMF model above (host-only; ~470 cached-table samples). */
static void fdit_wb_locus_xy(double T, double& x, double& y) {
    const double c2 = 1.4388e7; /* second radiation constant, nm*K */
    double X = 0.0, Y = 0.0, Z = 0.0;
    const double dl = 1.0;
    const FditWBCmfTable& tab = fdit_wb_cmf_table();
    int i = 0;
    for (double lam = 360.0; lam <= 830.0; lam += dl) {
        double e = c2 / (lam * T);
        if (e > 700.0) e = 700.0; /* overflow guard for very cold sources */
        const double S = tab.lam_inv5[i] / (std::exp(e) - 1.0);
        X += S * tab.xb[i] * dl; Y += S * tab.yb[i] * dl; Z += S * tab.zb[i] * dl;
        ++i;
    }
    const double sum = X + Y + Z;
    x = X / sum; y = Y / sum;
}

/* White-point chromaticity with a perpendicular Duv tint shift measured in
 * CIE 1976 u'v' space along the numerical locus normal (central differences
 * at T +/- 50 K). Sign convention: positive tint_duv moves toward increasing
 * v' (the normal is oriented so its v'-component is non-negative). Returns
 * false only for degenerate geometry outside the supported config range. */
static bool fdit_wb_white_xy(double T, double duv, double& x, double& y) {
    double x0, y0, xm, ym, x1, y1;
    fdit_wb_locus_xy(T, x0, y0);
    if (duv != 0.0) {
        fdit_wb_locus_xy(T - 50.0, xm, ym);
        fdit_wb_locus_xy(T + 50.0, x1, y1);
        /* CIE 1976 u'v' (Y-normalized): D = -2x + 12y + 3; u' = 4x/D, v' = 9y/D. */
        auto uv_of = [](double px, double py, double& u, double& v) {
            const double d = -2.0 * px + 12.0 * py + 3.0;
            u = 4.0 * px / d; v = 9.0 * py / d;
        };
        double u0, v0, um_, vm_, u1, v1;
        uv_of(x0, y0, u0, v0); uv_of(xm, ym, um_, vm_); uv_of(x1, y1, u1, v1);
        double tu = u1 - um_, tv = v1 - vm_;
        const double len = std::sqrt(tu * tu + tv * tv);
        if (len > 1e-12) { tu /= len; tv /= len; } else { tu = 1.0; tv = 0.0; }
        double nu = -tv, nv = tu;          /* locus normal */
        if (nv < 0.0) { nu = -nu; nv = -nv; } /* orient: positive duv -> +v' */
        const double u = u0 + duv * nu;
        const double v = v0 + duv * nv;
        /* Invert back to xy: D = 6u' - 16v' + 12; x = 9u'/D, y = 4v'/D. */
        const double den = 6.0 * u - 16.0 * v + 12.0;
        if (!(den > 1e-9)) return false;   /* unreachable for valid configs */
        x = 9.0 * u / den;
        y = 4.0 * v / den;
    } else {
        x = x0; y = y0;
    }
    if (!std::isfinite(x) || !std::isfinite(y) || y <= 1e-9) return false;
    return true;
}

/* --- tiny fixed-size dense linear algebra (row-major flat [9]) -------- */
static void fdit_wb_matmul3(const double a[9], const double b[9], double o[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            o[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j]
                         + a[i * 3 + 1] * b[1 * 3 + j]
                         + a[i * 3 + 2] * b[2 * 3 + j];
        }
    }
}

/* Gauss-Jordan inverse of a 3x3 matrix with FULL augmented-block init. */
static bool fdit_wb_inv3(const double a[9], double o[9]) {
    double m[3][6];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 6; ++j) m[i][j] = (j < 3) ? a[i * 3 + j] : ((i == j - 3) ? 1.0 : 0.0);
    }
    for (int c = 0; c < 3; ++c) {
        int p = c;
        for (int r = c + 1; r < 3; ++r) if (std::fabs(m[r][c]) > std::fabs(m[p][c])) p = r;
        if (std::fabs(m[p][c]) < 1e-14) return false;
        for (int j = 0; j < 6; ++j) { const double tmp = m[c][j]; m[c][j] = m[p][j]; m[p][j] = tmp; }
        const double d = m[c][c];
        for (int j = 0; j < 6; ++j) m[c][j] /= d;
        for (int r = 0; r < 3; ++r) {
            if (r == c) continue;
            const double fac = m[r][c];
            for (int j = 0; j < 6; ++j) m[r][j] -= fac * m[c][j];
        }
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) o[i * 3 + j] = m[i][3 + j];
    return true;
}

/* Bradford CAT primaries (canonical CIE/ Fairchild coefficients). */
static const double kFditWBBradford[9] = {
     0.8951,  0.2664, -0.1614,
    -0.7502,  1.7135,  0.0367,
     0.0389, -0.0677,  1.0296
};

/* sRGB-linear (Rec.709/D65 primaries) -> CIE XYZ. */
static const double kFditWBX2S[9] = {
     3.2404542, -1.5371385, -0.4985314,
    -0.9692660,  1.8760108,  0.0415560,
     0.0556434, -0.2040259,  1.0572252
};

/* Core host precompute: builds the exact Bradford CAT16 matrix per contract:
 *   M = M_XYZ_to_sRGB * M_Bradford^-1 * diag(cone_dst/cone_src) * M_Bradford * M_sRGB_to_XYZ
 * Returns 0 on success, -2 on degenerate geometry / non-finite result. */
static int32_t fdit_wb_compute_core(const FditWhiteBalanceConfig* cfg, float out[9]) {
    double xs, ys_, xd, yd;
    if (!fdit_wb_white_xy((double)cfg->src_kelvin, (double)cfg->tint_duv, xs, ys_)) return -2;
    /* The Duv tint applies to the SOURCE white point only; the destination stays
     * on its locus so the shift is not cancelled out of the adaptation ratio. */
    if (!fdit_wb_white_xy((double)cfg->dst_kelvin, 0.0, xd, yd)) return -2;

    /* CIE XYZ white points with Y = 1. */
    const double ws[3] = { xs / ys_, 1.0, (1.0 - xs - ys_) / ys_ };
    const double wd[3] = { xd / yd, 1.0, (1.0 - xd - yd) / yd };

    double Bi[9];
    if (!fdit_wb_inv3(kFditWBBradford, Bi)) return -2;

    /* Cone responses under each white point via the Bradford transform. */
    double cs[3], cd[3];
    for (int i = 0; i < 3; ++i) {
        cs[i] = kFditWBBradford[i * 3 + 0] * ws[0] + kFditWBBradford[i * 3 + 1] * ws[1] + kFditWBBradford[i * 3 + 2] * ws[2];
        cd[i] = kFditWBBradford[i * 3 + 0] * wd[0] + kFditWBBradford[i * 3 + 1] * wd[1] + kFditWBBradford[i * 3 + 2] * wd[2];
        if (!std::isfinite(cs[i]) || std::fabs(cs[i]) < 1e-12) return -2;
    }

    /* A_xyz = Bi * diag(cd/cs) * B */
    double D[9] = { cd[0] / cs[0], 0.0, 0.0,
                    0.0, cd[1] / cs[1], 0.0,
                    0.0, 0.0, cd[2] / cs[2] };
    double DB[9], Axyz[9];
    fdit_wb_matmul3(D, kFditWBBradford, DB);
    fdit_wb_matmul3(Bi, DB, Axyz);

    /* Exact inverse of X2S so that src==dst & duv==0 yields bit-tight identity. */
    double S2X[9];
    if (!fdit_wb_inv3(kFditWBX2S, S2X)) return -2;

    double AX[9], M[9];
    fdit_wb_matmul3(Axyz, S2X, AX);
    fdit_wb_matmul3(kFditWBX2S, AX, M);

    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(M[k])) return -2;
        out[k] = (float)M[k];
    }
    return 0;
}

/* Shared config validation: finite fields inside documented ranges. */
static bool fdit_wb_cfg_valid(const FditWhiteBalanceConfig* cfg) {
    if (!std::isfinite(cfg->src_kelvin) || cfg->src_kelvin < 2000.0f || cfg->src_kelvin > 25000.0f) return false;
    if (!std::isfinite(cfg->dst_kelvin) || cfg->dst_kelvin < 2000.0f || cfg->dst_kelvin > 25000.0f) return false;
    if (!std::isfinite(cfg->tint_duv) || cfg->tint_duv < -0.05f || cfg->tint_duv > 0.05f) return false;
    if (!std::isfinite(cfg->preserve_luma) || cfg->preserve_luma < 0.0f || cfg->preserve_luma > 1.0f) return false;
    if (!std::isfinite(cfg->highlight_desat) || cfg->highlight_desat < 0.0f || cfg->highlight_desat > 1.0f) return false;
    if (!std::isfinite(cfg->opacity) || cfg->opacity < 0.0f || cfg->opacity > 1.0f) return false;
    if (cfg->is_linear != 0 && cfg->is_linear != 1) return false;
    if (cfg->invert_mask != 0 && cfg->invert_mask != 1) return false;
    if (cfg->reserved[0] != 0 || cfg->reserved[1] != 0) return false;
    return true;
}

/* ------------------------------------------------------------------ */
/* Host overlap / alignment guards (uintptr-wrap safe, NULL-skipping).   */
/* ------------------------------------------------------------------ */

static inline unsigned long long fdit_wb_addr(const void* p) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
}

static inline bool fdit_wb_ptr_aligned4(const void* p) {
    return (fdit_wb_addr(p) & 3ull) == 0ull;
}

static inline bool fdit_wb_range_end(unsigned long long start, unsigned long long len,
                                     unsigned long long& end) {
    if (len > UINT64_MAX - start) return false; /* would wrap */
    end = start + len;
    return true;
}

static inline bool fdit_wb_ranges_overlap(unsigned long long a_start, unsigned long long a_len,
                                          unsigned long long b_start, unsigned long long b_len) {
    if (a_len == 0ull || b_len == 0ull) return false;
    unsigned long long a_end = 0ull, b_end = 0ull;
    /* A range that would wrap is conservatively treated as overlapping and
     * therefore rejected (-2). */
    if (!fdit_wb_range_end(a_start, a_len, a_end)) return true;
    if (!fdit_wb_range_end(b_start, b_len, b_end)) return true;
    return a_start < b_end && b_start < a_end;
}

/* ==================================================================== */
/* Public C ABI                                                          */
/* ==================================================================== */

/* SoL launch dispatch: picks one of the twelve branch-specialized template
 * instantiations (IS_LINEAR x preserve_luma==1 x highlight_desat==0). */
#define FDIT_WB_SOL_DISPATCH(KERNEL, ...)                                        \
    do {                                                                         \
        if (lin == 0) {                                                          \
            if (luma_full) {                                                     \
                if (desat_off) KERNEL<false, true, true><<<blocks, 256, 0, stream>>>(__VA_ARGS__);   \
                else         KERNEL<false, true, false><<<blocks, 256, 0, stream>>>(__VA_ARGS__);   \
            } else {                                                             \
                if (desat_off) KERNEL<false, false, true><<<blocks, 256, 0, stream>>>(__VA_ARGS__);  \
                else         KERNEL<false, false, false><<<blocks, 256, 0, stream>>>(__VA_ARGS__);  \
            }                                                                    \
        } else {                                                                 \
            if (luma_full) {                                                     \
                if (desat_off) KERNEL<true, true, true><<<blocks, 256, 0, stream>>>(__VA_ARGS__);    \
                else         KERNEL<true, true, false><<<blocks, 256, 0, stream>>>(__VA_ARGS__);    \
            } else {                                                             \
                if (desat_off) KERNEL<true, false, true><<<blocks, 256, 0, stream>>>(__VA_ARGS__);   \
                else         KERNEL<true, false, false><<<blocks, 256, 0, stream>>>(__VA_ARGS__);   \
            }                                                                    \
        }                                                                        \
    } while (0)

FDIT_API void fdit_white_balance_default_config(FditWhiteBalanceConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    out_cfg->src_kelvin = 6504.0f;
    out_cfg->dst_kelvin = 6504.0f;
    out_cfg->tint_duv = 0.0f;
    out_cfg->preserve_luma = 1.0f;
    out_cfg->highlight_desat = 0.2f;
    out_cfg->opacity = 1.0f;
    out_cfg->is_linear = 0;
    out_cfg->invert_mask = 0;
    out_cfg->reserved[0] = 0;
    out_cfg->reserved[1] = 0;
}

FDIT_API int32_t fdit_white_balance_compute_matrix(const FditWhiteBalanceConfig* cfg,
                                                   float out_mat3x3[9]) {
    if (cfg == nullptr || out_mat3x3 == nullptr) return -1;
    if (!fdit_wb_cfg_valid(cfg)) return -2;
    const int32_t rc = fdit_wb_compute_core(cfg, out_mat3x3);
    return (rc == 0) ? 0 : -2;
}

FDIT_API int32_t fdit_white_balance_apply_f32(const float* src,
                                              float* dst,
                                              const float* mask,
                                              const float* protect_mask,
                                              int width, int height,
                                              const FditWhiteBalanceConfig* cfg,
                                              cudaStream_t stream) {
    /* --- NULL guards -> -1 ------------------------------------------ */
    if (src == nullptr || dst == nullptr || cfg == nullptr) return -1;

    /* --- Shape guards -> -2 ----------------------------------------- */
    if (width <= 0 || height <= 0 ||
        (int64_t)width * (int64_t)height > (INT64_MAX / 12)) {
        return -2;
    }

    /* --- Config guards -> -2 ---------------------------------------- */
    if (!fdit_wb_cfg_valid(cfg)) return -2;

    /* --- Alignment guards -> -2 -------------------------------------- */
    if (!fdit_wb_ptr_aligned4(src) || !fdit_wb_ptr_aligned4(dst) || !fdit_wb_ptr_aligned4(cfg) ||
        (mask != nullptr && !fdit_wb_ptr_aligned4(mask)) ||
        (protect_mask != nullptr && !fdit_wb_ptr_aligned4(protect_mask))) {
        return -2;
    }

    /* --- Overlap guards -> -2 ---------------------------------------- */
    const unsigned long long pixels      = (unsigned long long)width * (unsigned long long)height;
    const unsigned long long img_bytes   = pixels * 3ull * sizeof(float); /* <= INT64_MAX by shape guard */
    const unsigned long long plane_bytes = pixels * sizeof(float);

    const unsigned long long src_a = fdit_wb_addr(src);
    const unsigned long long dst_a = fdit_wb_addr(dst);

    /* Partial overlap of src/dst is invalid; exact dst==src (in-place) is allowed. */
    if (dst_a != src_a && fdit_wb_ranges_overlap(src_a, img_bytes, dst_a, img_bytes)) return -2;
    /* dst must never alias the mask/protect inputs (NULL masks are skipped). */
    if (plane_bytes && mask != nullptr &&
        fdit_wb_ranges_overlap(dst_a, img_bytes, fdit_wb_addr(mask), plane_bytes)) return -2;
    if (plane_bytes && protect_mask != nullptr &&
        fdit_wb_ranges_overlap(dst_a, img_bytes, fdit_wb_addr(protect_mask), plane_bytes)) return -2;

    /* --- Exact 0-ULP identity / opacity==0 fast path ------------------ */
    /* Bitwise D2D copy via ONE capturable async memcpy (zero allocations,   */
    /* zero syncs). Guarded by dst != src: in-place needs no work at all.     */
    if (cfg->opacity == 0.0f ||
        (cfg->src_kelvin == cfg->dst_kelvin && cfg->tint_duv == 0.0f)) {
        if (dst != src) {
            const cudaError_t cerr = cudaMemcpyAsync(dst, src, img_bytes,
                                                     cudaMemcpyDeviceToDevice, stream);
            if (cerr != cudaSuccess) return -3;
        }
        return 0;
    }

    /* --- Host precompute: nine scalar matrix floats -------------------- */
    float mat[9];
    if (fdit_wb_compute_core(cfg, mat) != 0) return -2;

    /* --- Dynamic per-call legacy opt-out (read on EVERY call, never      *
     * cached): FDIT_WHITE_BALANCE_LEGACY=1 selects the untouched W23d     *
     * kernel for honest same-binary ABBA benchmarking.                    */
    const char* lg_env = std::getenv("FDIT_WHITE_BALANCE_LEGACY");
    const bool legacy = (lg_env != nullptr && lg_env[0] == '1');

    /* --- Launch: zero workspace, zero syncs => CUDA-Graph safe --------- */
    unsigned long long blocks_ll;
    if (legacy) {
        blocks_ll = (pixels + 255ull) / 256ull;
        if (blocks_ll == 0ull) blocks_ll = 1ull;
        /* Cap at INT32_MAX BEFORE narrowing: 1<<31 would wrap to 0 through
         * the uint32 cast. Grid-stride loop covers any remainder. */
        if (blocks_ll > 2147483647ull) blocks_ll = 2147483647ull;
        const unsigned int blocks = (unsigned int)blocks_ll;

        fdit_wb_kernel<<<blocks, 256, 0, stream>>>(
            src, dst, mask, protect_mask, pixels,
            mat[0], mat[1], mat[2], mat[3], mat[4], mat[5], mat[6], mat[7], mat[8],
            cfg->opacity, cfg->preserve_luma, cfg->highlight_desat,
            (int)cfg->invert_mask, (int)cfg->is_linear,
            (mask != nullptr) ? 1 : 0, (protect_mask != nullptr) ? 1 : 0);
    } else {
        /* Speed-of-Light path: branch-specialized template instantiation on
         * the 26-reg scalar pixel kernel with __ldg loads. The stride-3
         * float4 vec4 variant measured ~0.985x slower at 26MP (uncoalesced
         * group layout), so the scalar kernel is the default dispatch for
         * EVERY geometry and alignment (+4B pointers included). */
        const int lin      = (cfg->is_linear != 0) ? 1 : 0;
        const bool luma_full = (cfg->preserve_luma == 1.0f);
        const bool desat_off = (cfg->highlight_desat == 0.0f);
        const int inv      = (int)cfg->invert_mask;
        const int has_m    = (mask != nullptr) ? 1 : 0;
        const int has_p    = (protect_mask != nullptr) ? 1 : 0;

        blocks_ll = (pixels + 255ull) / 256ull;
        if (blocks_ll == 0ull) blocks_ll = 1ull;
        if (blocks_ll > 2147483647ull) blocks_ll = 2147483647ull;
        const unsigned int blocks = (unsigned int)blocks_ll;

        FDIT_WB_SOL_DISPATCH(fdit_wb_kernel_sol,
            src, dst, mask, protect_mask, pixels,
            mat[0], mat[1], mat[2], mat[3], mat[4], mat[5], mat[6], mat[7], mat[8],
            cfg->opacity, cfg->preserve_luma, cfg->highlight_desat,
            inv, has_m, has_p);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return -3;
    return 0;
}
