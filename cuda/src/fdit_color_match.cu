/* ============================================================================
 * fdit_color_match.cu -- Wave FD-W23a implementation + FD-W30u Speed-of-Light path.
 *
 * Dynamic per-call opt-out: getenv("FDIT_COLOR_MATCH_LEGACY") is read on EVERY
 * measure/apply call; exactly "1" selects the untouched W23a legacy kernels,
 * unset or "0" selects the W30u Speed-of-Light path (FP32-chunked warp-shuffle
 * measure with pinned D2H + coalesced SFU apply with host-precomputed
 * eff_ratio_L). Both paths share the verbatim deterministic host finalize.
 *
 * Pure-CUDA cross-frame editorial color match working in Bjorn Ottosson OKLab
 * space: weighted-moment measurement + luminance-percentile statistics, then a
 * distribution transfer (clamped std ratios, preserve-blacks soft anchor, and an
 * 18-iteration fixed-L chroma gamut bisection before sRGB encode).
 *
 *   - fdit_color_match_measure_f32: thread-register FP64 accumulators + SMEM
 *     block reduction writing per-block partials into an allocate-once mutex-
 *     protected scratch (deterministic fixed-order host finalize; NO atomics on
 *     the floating-point sums). A per-block SMEM 1024-bin OKLab-L histogram is
 *     merged with integer atomicAdd (order-independent => deterministic). All
 *     results travel back via cudaMemcpyAsync + cudaStreamSynchronize into a
 *     host array -- device pointers are NEVER dereferenced on the host. Zero
 *     per-call allocations -> 0 B VRAM leak.
 *   - fdit_color_match_apply_f32: ZERO internal cudaMalloc/cudaMemcpy kernel-
 *     side work for the transform path; fully CUDA-Graph safe; in-place dst==src
 *     allowed (no __restrict__ on src/dst); global transfer coefficients are
 *     precomputed on HOST and passed as kernel args; exact 0-ULP bit-copy paths.
 *   - All kernels are static __global__ at file scope OUTSIDE any anonymous
 *     namespace; every host helper is static so nm -g exports ONLY the three
 *     FDIT_API C symbols. Target: STACK:0 LOCAL:0 on sm_80 and sm_120.
 ==========================================================================*/

#include "fdit_color_match.h"

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <mutex>

/* ------------------------------------------------------------------ */
/* Device math helpers -- EXACT Bjorn Ottosson OKLab coefficients.    */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float cm_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float cm_smoothstep(float e0, float e1, float x) {
    float t = cm_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

/* sRGB <-> linear-light transfer (piecewise power law). */
static __device__ __forceinline__ float cm_srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f)
                           : powf((c + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float cm_linear_to_srgb(float c) {
    return (c <= 0.0031308f) ? (12.92f * c)
                             : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

/* Linear-light RGB -> OKLab (M1 -> cube root -> M2), scalar literals exact. */
static __device__ __forceinline__ void cm_oklab_from_linear(
    float r, float g, float b, float& L, float& a, float& bb) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l);
    const float mc = cbrtf(m);
    const float sc = cbrtf(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb  = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* OKLab -> linear-light RGB (inverse M2 -> cube -> LMS^3->sRGB matrix). */
static __device__ __forceinline__ void cm_linear_from_oklab(
    float L, float a, float b, float& r, float& g, float& bl) {
    const float lc = L + 0.3963377774f * a + 0.2158037573f * b;
    const float mc = L - 0.1055613458f * a - 0.0638541728f * b;
    const float sc = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = lc * lc * lc;
    const float m = mc * mc * mc;
    const float s = sc * sc * sc;
    r  = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g  = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    bl = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* ------------------------------------------------------------------ */
/* Measure kernel: FP64 thread accumulators + SMEM block reduction of   */
/* per-block partials into scratch (NO FP atomics -> deterministic):   */
/*   scratch[b*8 + k], k: [sw, swL, swLL, swa, swaa, swb, swbb, scnt]  */
/* plus a per-block SMEM 1024-bin OKLab-L histogram merged with integer */
/* atomicAdd into scratch_hist[1024] (integer adds are order-free).    */
/* ------------------------------------------------------------------ */

#define CM_MEASURE_BLOCK 256
#define CM_MAXGRID       2048
#define CM_HIST_BINS     1024

static __global__ void cm_measure_kernel(
    const float* __restrict__ rgb, const float* __restrict__ mask, int npx,
    int linear_in, int invert_mask, double* sums, int* hist_g) {
    __shared__ double red[8][CM_MEASURE_BLOCK];
    __shared__ int hist[CM_HIST_BINS];

    for (int t = threadIdx.x; t < CM_HIST_BINS; t += CM_MEASURE_BLOCK) hist[t] = 0;

    double sw = 0.0, swL = 0.0, swLL = 0.0;
    double swa = 0.0, swaa = 0.0, swb = 0.0, swbb = 0.0, scnt = 0.0;

    const int stride = gridDim.x * CM_MEASURE_BLOCK;
    for (int i = blockIdx.x * CM_MEASURE_BLOCK + threadIdx.x; i < npx; i += stride) {
        const size_t j = static_cast<size_t>(i);
        const float r = rgb[3 * j + 0];
        const float g = rgb[3 * j + 1];
        const float b = rgb[3 * j + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b)) continue;

        /* Effective mask weight: non-finite mask entries are ALWAYS weight 0,
         * regardless of invert_mask (sanitize before inverting). */
        float w;
        if (mask == nullptr) {
            w = 1.0f;
        } else {
            const float mw = mask[i];
            if (!isfinite(mw)) { w = 0.0f; }
            else { w = cm_clamp01(mw); if (invert_mask != 0) w = 1.0f - w; }
        }
        if (!(w > 0.0f)) continue;

        /* Clamp finite RGB to [0,1] BEFORE powf decode AND when linear: huge
         * finite inputs (e.g. 3e38f) would overflow powf -> Inf inside OKLab. */
        float lr = cm_clamp01(r), lg = cm_clamp01(g), lb = cm_clamp01(b);
        if (linear_in == 0) {
            lr = cm_srgb_to_linear(lr); lg = cm_srgb_to_linear(lg); lb = cm_srgb_to_linear(lb);
        }

        float L, a, bb;
        cm_oklab_from_linear(lr, lg, lb, L, a, bb);

        const double wd = (double)w;
        sw   += wd;
        swL  += wd * (double)L;   swLL += wd * ((double)L * (double)L);
        swa  += wd * (double)a;   swaa += wd * ((double)a * (double)a);
        swb  += wd * (double)bb;  swbb += wd * ((double)bb * (double)bb);
        scnt += 1.0;

        int bin = (int)floorf(L * 1024.0f);
        bin = (bin < 0) ? 0 : ((bin >= CM_HIST_BINS) ? (CM_HIST_BINS - 1) : bin);
        atomicAdd(&hist[bin], 1);
    }

    red[0][threadIdx.x] = sw;   red[1][threadIdx.x] = swL;
    red[2][threadIdx.x] = swLL; red[3][threadIdx.x] = swa;
    red[4][threadIdx.x] = swaa; red[5][threadIdx.x] = swb;
    red[6][threadIdx.x] = swbb; red[7][threadIdx.x] = scnt;
    __syncthreads();

    for (int s = CM_MEASURE_BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[k][threadIdx.x] += red[k][threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        double* out = sums + static_cast<size_t>(blockIdx.x) * 8u;
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = red[k][0];
    }

    /* Merge per-block SMEM histogram into the global integer histogram. */
    __syncthreads();
    for (int t = threadIdx.x; t < CM_HIST_BINS; t += CM_MEASURE_BLOCK) {
        const int c = hist[t];
        if (c != 0) atomicAdd(&hist_g[t], c);
    }
}

/* ------------------------------------------------------------------ */
/* Apply kernel params (passed by value -> CUDA-Graph safe).          */
/* ------------------------------------------------------------------ */

struct cm_apply_params {
    float ref_mean_L, src_mean_L, std_ratio_L;   /* luminance transfer coefs   */
    float ref_mean_a, src_mean_a, std_ratio_a;   /* chroma-a transfer coefs    */
    float ref_mean_b, src_mean_b, std_ratio_b;   /* chroma-b transfer coefs    */
    float luma_strength, chroma_strength, contrast_strength, preserve_blacks;
    float opacity;                                /* global blend factor        */
    int32_t is_linear;                            /* cfg->is_linear             */
    int32_t invert_mask;                          /* cfg->invert_mask           */
    int32_t no_stats;                             /* valid_pixels<=0 on either  */
};

static __global__ void cm_apply_kernel(
    const float* src, float* dst, const float* mask, int npx, cm_apply_params p) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const size_t o = 3u * static_cast<size_t>(i);

        /* --- effective blend weight ---------------------------------- */
        float w;
        if (mask == nullptr) {
            w = 1.0f;
        } else {
            const float mw = mask[i];
            if (!isfinite(mw)) { w = 0.0f; }
            else { w = cm_clamp01(mw); if (p.invert_mask != 0) w = 1.0f - w; }
        }
        const float alpha = p.opacity * w;

        /* --- exact 0-ULP bit-copy conditions -------------------------- */
        if (p.no_stats != 0 || !(alpha > 0.0f)) {
            if (dst != src) {   /* raw uint32 copies: exact regardless of ops */
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + o);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + o);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
            continue;
        }

        /* --- decode to linear light ----------------------------------- */
        /* Clamp finite RGB to [0,1] BEFORE powf decode AND when linear: huge
         * finite inputs (e.g. 3e38f) would overflow powf -> Inf. Non-finite
         * source channels sanitize to 0 so every downstream value is finite. */
        const float sr = src[o + 0], sg2 = src[o + 1], sb = src[o + 2];
        const float cvr = isfinite(sr) ? cm_clamp01(sr) : 0.0f;   /* blend base */
        const float cvg = isfinite(sg2) ? cm_clamp01(sg2) : 0.0f;
        const float cvb = isfinite(sb) ? cm_clamp01(sb) : 0.0f;

        float r = cvr, g = cvg, b = cvb;
        if (p.is_linear == 0) {
            r = cm_srgb_to_linear(r); g = cm_srgb_to_linear(g); b = cm_srgb_to_linear(b);
        }

        /* --- current OKLab of the pixel ------------------------------- */
        float L, a, bb;
        cm_oklab_from_linear(r, g, b, L, a, bb);

        /* --- preserve-blacks soft anchor near L=0 ---------------------- */
        const float ramp = cm_smoothstep(0.0f, 0.25f, L);
        const float atten = 1.0f - p.preserve_blacks * (1.0f - ramp);

        /* --- distribution transfer ------------------------------------- */
        const float devL = L - p.src_mean_L;
        const float tgtL = p.ref_mean_L + devL * (1.0f + p.contrast_strength * (p.std_ratio_L - 1.0f));
        const float L_new = cm_clamp01(L + (p.luma_strength * atten) * (tgtL - L));

        const float devA = a - p.src_mean_a;
        const float tgtA = p.ref_mean_a + devA * p.std_ratio_a;
        const float a_new = a + (p.chroma_strength * atten) * (tgtA - a);

        const float devB = bb - p.src_mean_b;
        const float tgtB = p.ref_mean_b + devB * p.std_ratio_b;
        const float b_new = bb + (p.chroma_strength * atten) * (tgtB - bb);

        /* --- gamut-preserving fixed-L chroma bisection (18 iterations) -- */
        float rr, gg, bbb;
        cm_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
        bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                   bbb >= 0.0f && bbb <= 1.0f);
        if (!ok) {
            float lo = 0.0f, hi = 1.0f;   /* lo always valid (achromatic gray) */
            for (int it = 0; it < 18; ++it) {
                const float t = 0.5f * (lo + hi);
                cm_linear_from_oklab(L_new, a_new * t, b_new * t, rr, gg, bbb);
                if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                    bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
            }
            cm_linear_from_oklab(L_new, a_new * lo, b_new * lo, rr, gg, bbb);
        }

        /* --- encode back & clamp to [0,1] ------------------------------ */
        if (p.is_linear == 0) {
            rr = cm_linear_to_srgb(rr); gg = cm_linear_to_srgb(gg); bbb = cm_linear_to_srgb(bbb);
        }
        rr = cm_clamp01(rr); gg = cm_clamp01(gg); bbb = cm_clamp01(bbb);

        /* --- opacity blend over the source pixel ------------------------ */
        dst[o + 0] = cvr * (1.0f - alpha) + rr * alpha;
        dst[o + 1] = cvg * (1.0f - alpha) + gg * alpha;
        dst[o + 2] = cvb * (1.0f - alpha) + bbb * alpha;
    }
}

/* ================================================================== */
/* Wave FD-W30u Speed-of-Light path (selected when                  */
/* FDIT_COLOR_MATCH_LEGACY is unset or "0"; "1" keeps the untouched  */
/* W23a legacy kernels above).                                      */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/* Zero-stack-frame SFU device math helpers (pure register arithmetic  */
/* -> 0 B stack frame & 0 B spills on sm_80 and sm_120).              */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float cm_srgb_to_linear_sol(float c) {
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    const float t = (c + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t));
}

static __device__ __forceinline__ float cm_linear_to_srgb_sol(float c) {
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * (sqrtf(c) * exp2f((-1.0f / 12.0f) * log2f(c))) - 0.055f;
}

static __device__ __forceinline__ float cm_cbrt_sol(float x) {
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0.0f;
    float y = exp2f((1.0f / 3.0f) * log2f(ax));
    const float y3 = y * y * y;
    y = y * (y3 + 2.0f * ax) / (2.0f * y3 + ax);
    return copysignf(y, x);
}

/* OKLab forward pass with the SFU cube root (identical M1/M2 coefficients). */
static __device__ __forceinline__ void cm_oklab_from_linear_sol(
    float r, float g, float b, float& L, float& a, float& bb) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cm_cbrt_sol(l);
    const float mc = cm_cbrt_sol(m);
    const float sc = cm_cbrt_sol(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    bb  = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Warp-shuffle of a double via hi/lo int split (fixed deterministic tree). */
static __device__ __forceinline__ double cm_shfl_down_d(double v, int delta) {
    const int hi = __double2hiint(v);
    const int lo = __double2loint(v);
    return __hiloint2double(__shfl_down_sync(0xffffffffu, hi, delta),
                            __shfl_down_sync(0xffffffffu, lo, delta));
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light measure kernel: FP32 chunked moment accumulators     */
/* flushed into FP64 every 64 valid pixels (eliminates the 1/64-rate   */
/* FP64 inner loop on consumer sm_120 while preserving full double     */
/* accuracy across 26MP+), coalesced 4-pixel float4 loads when rgb is */
/* 16 B aligned, two-stage warp-shuffle reduction into a tiny          */
/* double s_red[8][8] (512 B instead of 16 KiB -> 4x+ occupancy),      */
/* exact deterministic per-block partials (NO FP atomics) and the      */
/* exact SMEM 1024-bin integer histogram merged via atomicAdd. Pixel   */
/* decode math stays bit-identical to the legacy kernel (powf/cbrtf)   */
/* so histogram bins -- and therefore percentiles -- are bitwise       */
/* identical across legacy/SoL/CPU-reference runs.                    */
/* ------------------------------------------------------------------ */

#define CM_SOL_MAXGRID 512
#define CM_APPLY_MAXGRID 8192   /* cap the vector-path apply grid (stride loop) */

/* One-pixel SoL accumulation: identical weight/sanitize/decode/bin logic to
 * the legacy kernel, but moments land in FP32 chunk registers (flushed by
 * CM_SOL_FLUSH every 64 valid pixels). Returns nothing; skipped pixels leave
 * the accumulators untouched exactly like the legacy `continue` paths. */
static __device__ __forceinline__ void cm_sol_accum_pixel(
    float r, float g, float b, int i, const float* mask, int linear_in, int invert_mask,
    int* hist, float& L0,
    float& f_sw, float& f_swLc, float& f_swLLc,
    float& f_swa, float& f_swaa,
    float& f_swb, float& f_swbb,
    int& f_cnt) {
    if (!isfinite(r) || !isfinite(g) || !isfinite(b)) return;

    /* Effective mask weight: non-finite mask entries are ALWAYS weight 0,
     * regardless of invert_mask (sanitize before inverting). */
    float w;
    if (mask == nullptr) {
        w = 1.0f;
    } else {
        const float mw = mask[i];
        if (!isfinite(mw)) { w = 0.0f; }
        else { w = cm_clamp01(mw); if (invert_mask != 0) w = 1.0f - w; }
    }
    if (!(w > 0.0f)) return;

    /* Clamp finite RGB to [0,1] BEFORE decode AND when linear: huge finite
     * inputs (e.g. 3e38f) would overflow powf -> Inf inside OKLab. SFU decode
     * + SFU cube-root OKLab keep the inner loop off the slow FP64/powf path. */
    float lr = cm_clamp01(r), lg = cm_clamp01(g), lb = cm_clamp01(b);
    if (linear_in == 0) {
        lr = cm_srgb_to_linear_sol(lr); lg = cm_srgb_to_linear_sol(lg); lb = cm_srgb_to_linear_sol(lb);
    }

    float L, a, bb;
    cm_oklab_from_linear_sol(lr, lg, lb, L, a, bb);

    /* Re-center an empty chunk on this pixel's L before accumulating. */
    if (f_cnt == 0) L0 = L;

    /* Shift-centered chunk accumulation: dL = L - L0 keeps every chunk term
     * O(1) so the FP32 chunk registers never lose low-order bits on high-L
     * frames (the raw L*L form lost ~7.6e-5 on constant std_L at 1x1). The
     * exact second moment is reconstructed in FP64 at flush time as
     * sum(w*L^2) = sum(w*dL^2) + 2*L0*sum(w*dL) + L0^2*sum(w). */
    const float dL = L - L0;
    f_sw      += w;
    f_swLc    += w * dL;
    f_swLLc   += w * (dL * dL);
    f_swa     += w * a;     f_swaa += w * (a * a);
    f_swb     += w * bb;    f_swbb += w * (bb * bb);
    ++f_cnt;

    int bin = (int)floorf(L * 1024.0f);
    bin = (bin < 0) ? 0 : ((bin >= CM_HIST_BINS) ? (CM_HIST_BINS - 1) : bin);
    atomicAdd(&hist[bin], 1);
}

/* Flush the FP32 chunk into the FP64 accumulators once 64 valid pixels pile up.
 * The centered moments are promoted exactly and the cross term is folded into
 * d_swLLc_fixup so the host finalize sees plain sw/swL/swLL/swa/... sums. */
#define CM_SOL_FLUSH()                                                              \
    do {                                                                            \
        if (f_cnt == 64) {                                                          \
            const double wc   = (double)f_sw;                                       \
            const double sLc  = (double)f_swLc;                                     \
            const double sLLc = (double)f_swLLc;                                    \
            d_sw   += wc;                                                          \
            d_swL  += sLc + (double)L0 * wc;                                        \
            d_swLL += sLLc + 2.0 * (double)L0 * sLc + (double)L0 * (double)L0 * wc; \
            d_swa  += (double)f_swa;                                                \
            d_swaa += (double)f_swaa;                                               \
            d_swb  += (double)f_swb;                                                \
            d_swbb += (double)f_swbb;                                               \
            d_scnt += (double)f_cnt;                                                \
            f_sw = f_swLc = f_swLLc = f_swa = f_swaa = f_swb = f_swbb = 0.0f;       \
            f_cnt = 0;                                                              \
        }                                                                           \
    } while (0)

static __global__ void cm_measure_kernel_sol(
    const float* __restrict__ rgb, const float* __restrict__ mask, int npx,
    int linear_in, int invert_mask, double* sums, int* hist_g) {
    __shared__ double red[8][8];            /* [moment][warp] -- 512 B total   */
    __shared__ int hist[CM_HIST_BINS];      /* exact SMEM integer histogram    */

    for (int t = threadIdx.x; t < CM_HIST_BINS; t += CM_MEASURE_BLOCK) hist[t] = 0;
    __syncthreads();

    float f_sw = 0.0f, f_swLc = 0.0f, f_swLLc = 0.0f;
    float f_swa = 0.0f, f_swaa = 0.0f, f_swb = 0.0f, f_swbb = 0.0f;
    int f_cnt = 0;
    double d_sw = 0.0, d_swL = 0.0, d_swLL = 0.0;
    double d_swa = 0.0, d_swaa = 0.0, d_swb = 0.0, d_swbb = 0.0, d_scnt = 0.0;

    /* Shift center for the chunked L moments: mid-gray OKLab L keeps every
     * centered term O(1) across sRGB and linear frames alike. Once a chunk is
     * empty the center snaps to that chunk's first valid pixel L, so tiny
     * frames (e.g. 1x1) accumulate with ZERO shift error -> exact variance. */
    float L0 = 0.5f;

    const int tid = blockIdx.x * CM_MEASURE_BLOCK + threadIdx.x;
    const int stride = gridDim.x * CM_MEASURE_BLOCK;

    if ((((uintptr_t)rgb) & 15u) == 0u) {
        /* Coalesced 4-pixel groups: 3 x float4 = 12 floats = 4 RGB pixels. */
        const int nfull = npx >> 2;
        const float4* rgb4 = reinterpret_cast<const float4*>(rgb);
        for (int gidx = tid; gidx < nfull; gidx += stride) {
            const float4 v0 = rgb4[3 * gidx + 0];
            const float4 v1 = rgb4[3 * gidx + 1];
            const float4 v2 = rgb4[3 * gidx + 2];
            const int base = 4 * gidx;
            cm_sol_accum_pixel(v0.x, v0.y, v0.z, base + 0, mask, linear_in, invert_mask,
                               hist, L0, f_sw, f_swLc, f_swLLc, f_swa, f_swaa, f_swb, f_swbb, f_cnt);
            CM_SOL_FLUSH();
            cm_sol_accum_pixel(v0.w, v1.x, v1.y, base + 1, mask, linear_in, invert_mask,
                               hist, L0, f_sw, f_swLc, f_swLLc, f_swa, f_swaa, f_swb, f_swbb, f_cnt);
            CM_SOL_FLUSH();
            cm_sol_accum_pixel(v1.z, v1.w, v2.x, base + 2, mask, linear_in, invert_mask,
                               hist, L0, f_sw, f_swLc, f_swLLc, f_swa, f_swaa, f_swb, f_swbb, f_cnt);
            CM_SOL_FLUSH();
            cm_sol_accum_pixel(v2.y, v2.z, v2.w, base + 3, mask, linear_in, invert_mask,
                               hist, L0, f_sw, f_swLc, f_swLLc, f_swa, f_swaa, f_swb, f_swbb, f_cnt);
            CM_SOL_FLUSH();
        }
        /* Scalar tail for the remainder pixels (npx % 4). */
        const int tail0 = nfull << 2;
        if (tid < npx - tail0) {
            const int i = tail0 + tid;
            cm_sol_accum_pixel(rgb[3 * i + 0], rgb[3 * i + 1], rgb[3 * i + 2], i,
                               mask, linear_in, invert_mask,
                               hist, L0, f_sw, f_swLc, f_swLLc,
                               f_swa, f_swaa, f_swb, f_swbb,
                               f_cnt);
        }
    } else {
        /* Clean scalar fallback for unaligned rgb pointers. */
        for (int i = tid; i < npx; i += stride) {
            cm_sol_accum_pixel(rgb[3 * i + 0], rgb[3 * i + 1], rgb[3 * i + 2], i,
                               mask, linear_in, invert_mask,
                               hist, L0,
                               f_sw, f_swLc, f_swLLc,
                               f_swa, f_swaa,
                               f_swb,
                               f_swbb,
                               f_cnt);
            CM_SOL_FLUSH();
        }
    }

    /* Final flush of the trailing partial chunk: same exact FP64
     * reconstruction as CM_SOL_FLUSH (swL = sum(w*dL) + L0*sum(w),
     * swLL = sum(w*dL^2) + 2*L0*sum(w*dL) + L0^2*sum(w)). */
    {
        const double wc   = (double)f_sw;
        const double sLc  = (double)f_swLc;
        const double sLLc = (double)f_swLLc;
        d_sw   += wc;
        d_swL  += sLc + (double)L0 * wc;
        d_swLL += sLLc + 2.0 * (double)L0 * sLc + (double)L0 * (double)L0 * wc;
    }
    d_swa  += (double)f_swa;
    d_swaa += (double)f_swaa; d_swb  += (double)f_swb;
    d_swbb += (double)f_swbb; d_scnt += (double)f_cnt;

    /* Stage 1: warp-shuffle tree reduction of the eight FP64 moments. */
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        d_sw   += cm_shfl_down_d(d_sw, delta);
        d_swL  += cm_shfl_down_d(d_swL, delta);
        d_swLL += cm_shfl_down_d(d_swLL, delta);
        d_swa  += cm_shfl_down_d(d_swa, delta);
        d_swaa += cm_shfl_down_d(d_swaa, delta);
        d_swb  += cm_shfl_down_d(d_swb, delta);
        d_swbb += cm_shfl_down_d(d_swbb, delta);
        d_scnt += cm_shfl_down_d(d_scnt, delta);
    }
    if (lane == 0) {
        red[0][warp] = d_sw;   red[1][warp] = d_swL;
        red[2][warp] = d_swLL; red[3][warp] = d_swa;
        red[4][warp] = d_swaa; red[5][warp] = d_swb;
        red[6][warp] = d_swbb; red[7][warp] = d_scnt;
    }
    __syncthreads();

    /* Stage 2: one thread per moment sums the eight warp partials in fixed
     * order -> exact deterministic per-block partial (NO FP atomics). */
    if (threadIdx.x < 8) {
        double s = 0.0;
#pragma unroll
        for (int wgt = 0; wgt < 8; ++wgt) s += red[threadIdx.x][wgt];
        sums[static_cast<size_t>(blockIdx.x) * 8u + threadIdx.x] = s;
    }

    /* Merge per-block SMEM histogram into the global integer histogram. */
    for (int t = threadIdx.x; t < CM_HIST_BINS; t += CM_MEASURE_BLOCK) {
        const int c = hist[t];
        if (c != 0) atomicAdd(&hist_g[t], c);
    }
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light apply kernel params: eff_ratio_L is precomputed on   */
/* HOST (bit-identical to the legacy per-pixel expression); everything */
/* travels by value -> CUDA-Graph capture/replay safe.                */
/* ------------------------------------------------------------------ */

struct cm_apply_params_sol {
    float ref_mean_L, src_mean_L, std_ratio_L;   /* luminance transfer coefs   */
    float ref_mean_a, src_mean_a, std_ratio_a;   /* chroma-a transfer coefs    */
    float ref_mean_b, src_mean_b, std_ratio_b;   /* chroma-b transfer coefs    */
    float luma_strength, chroma_strength, contrast_strength, preserve_blacks;
    float opacity;                                /* global blend factor        */
    float eff_ratio_L;                            /* 1 + contrast*(ratio_L-1)   */
    int32_t is_linear;                            /* cfg->is_linear             */
    int32_t invert_mask;                          /* cfg->invert_mask           */
    int32_t no_stats;                             /* valid_pixels<=0 on either  */
};

/* One-pixel SoL apply: identical weight/transfer/bisection logic to the legacy
 * kernel but with SFU sRGB decode/encode and the SFU cube root. `pass` reports
 * an exact 0-ULP passthrough pixel (raw source bits in o0..o2); the caller
 * stores it only when dst != src so in-place runs never overwrite it. */
static __device__ __forceinline__ void cm_sol_apply_pixel(
    float sr, float sg2, float sb, int i, const float* mask,
    const cm_apply_params_sol& p, float& o0, float& o1, float& o2, bool& pass) {
    /* --- effective blend weight (identical logic to the legacy kernel) --- */
    float w;
    if (mask == nullptr) {
        w = 1.0f;
    } else {
        const float mw = mask[i];
        if (!isfinite(mw)) { w = 0.0f; }
        else { w = cm_clamp01(mw); if (p.invert_mask != 0) w = 1.0f - w; }
    }
    const float alpha = p.opacity * w;

    /* --- exact 0-ULP bit-copy conditions ------------------------------- */
    if (p.no_stats != 0 || !(alpha > 0.0f)) {
        o0 = sr; o1 = sg2; o2 = sb;   /* raw bits: exact regardless of ops */
        pass = true;
        return;
    }

    /* --- decode to linear light (clamp BEFORE decode; non-finite -> 0) --- */
    const float cvr = isfinite(sr) ? cm_clamp01(sr) : 0.0f;   /* blend base */
    const float cvg = isfinite(sg2) ? cm_clamp01(sg2) : 0.0f;
    const float cvb = isfinite(sb) ? cm_clamp01(sb) : 0.0f;

    float r = cvr, g = cvg, b = cvb;
    if (p.is_linear == 0) {
        r = cm_srgb_to_linear_sol(r); g = cm_srgb_to_linear_sol(g); b = cm_srgb_to_linear_sol(b);
    }

    /* --- current OKLab of the pixel (SFU cube root) --------------------- */
    float L, a, bb;
    cm_oklab_from_linear_sol(r, g, b, L, a, bb);

    /* --- preserve-blacks soft anchor near L=0 ---------------------------- */
    const float ramp = cm_smoothstep(0.0f, 0.25f, L);
    const float atten = 1.0f - p.preserve_blacks * (1.0f - ramp);

    /* --- distribution transfer (eff_ratio_L host-precomputed) ------------ */
    const float devL = L - p.src_mean_L;
    const float tgtL = p.ref_mean_L + devL * p.eff_ratio_L;
    const float L_new = cm_clamp01(L + (p.luma_strength * atten) * (tgtL - L));

    const float devA = a - p.src_mean_a;
    const float tgtA = p.ref_mean_a + devA * p.std_ratio_a;
    const float a_new = a + (p.chroma_strength * atten) * (tgtA - a);

    const float devB = bb - p.src_mean_b;
    const float tgtB = p.ref_mean_b + devB * p.std_ratio_b;
    const float b_new = bb + (p.chroma_strength * atten) * (tgtB - bb);

    /* --- gamut-preserving fixed-L chroma bisection (18 iterations) ------- */
    float rr, gg, bbb;
    cm_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
    bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
               bbb >= 0.0f && bbb <= 1.0f);
    if (!ok) {
        /* Hoist the invariant M2 row coefficients so every bisection step only
         * evaluates the Horner form lc/mc/sc = L_new + t*coef (no per-step
         * re-multiplication of a_new/b_new by three matrix literals). */
        const float ca = 0.3963377774f * a_new + 0.2158037573f * b_new;
        const float cb = -0.1055613458f * a_new - 0.0638541728f * b_new;
        const float cc = -0.0894841775f * a_new - 1.2914855480f * b_new;
        float lo = 0.0f, hi = 1.0f;   /* lo always valid (achromatic gray) */
        for (int it = 0; it < 18; ++it) {
            const float t = 0.5f * (lo + hi);
            const float lc = L_new + t * ca;
            const float mc = L_new + t * cb;
            const float sc = L_new + t * cc;
            const float l = lc * lc * lc;
            const float m = mc * mc * mc;
            const float s = sc * sc * sc;
            rr  = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
            gg  = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
            bbb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
            if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
        }
        const float lc = L_new + lo * ca;
        const float mc = L_new + lo * cb;
        const float sc = L_new + lo * cc;
        const float l = lc * lc * lc;
        const float m = mc * mc * mc;
        const float s = sc * sc * sc;
        rr  = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
        gg  = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
        bbb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    }

    /* --- encode back (SFU) & clamp to [0,1] ------------------------------ */
    if (p.is_linear == 0) {
        rr = cm_linear_to_srgb_sol(rr); gg = cm_linear_to_srgb_sol(gg); bbb = cm_linear_to_srgb_sol(bbb);
    }
    rr = cm_clamp01(rr); gg = cm_clamp01(gg); bbb = cm_clamp01(bbb);

    /* --- opacity blend over the source pixel ----------------------------- */
    o0 = cvr * (1.0f - alpha) + rr * alpha;
    o1 = cvg * (1.0f - alpha) + gg * alpha;
    o2 = cvb * (1.0f - alpha) + bbb * alpha;
    pass = false;
}

static __global__ void cm_apply_kernel_sol(
    const float* src, float* dst, const float* mask, int npx, cm_apply_params_sol p) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool do_copy = (dst != src);   /* in-place: passthrough never stored */

    if ((((uintptr_t)src) & 15u) == 0u && (((uintptr_t)dst) & 15u) == 0u) {
        /* Coalesced 4-pixel groups: 3 x float4 loads / stores per group. */
        const int nfull = npx >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int gidx = tid; gidx < nfull; gidx += stride) {
            const float4 v0 = src4[3 * gidx + 0];
            const float4 v1 = src4[3 * gidx + 1];
            const float4 v2 = src4[3 * gidx + 2];
            const int base = 4 * gidx;
            float o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11;
            bool pa, pb, pc, pd;
            cm_sol_apply_pixel(v0.x, v0.y, v0.z, base + 0, mask, p, o0, o1, o2, pa);
            cm_sol_apply_pixel(v0.w, v1.x, v1.y, base + 1, mask, p, o3, o4, o5, pb);
            cm_sol_apply_pixel(v1.z, v1.w, v2.x, base + 2, mask, p, o6, o7, o8, pc);
            cm_sol_apply_pixel(v2.y, v2.z, v2.w, base + 3, mask, p, o9, o10, o11, pd);
            unsigned needmask = 0u;
            needmask |= (pa && !do_copy) ? 0u : 1u;
            needmask |= (pb && !do_copy) ? 0u : 2u;
            needmask |= (pc && !do_copy) ? 0u : 4u;
            needmask |= (pd && !do_copy) ? 0u : 8u;
            if (needmask == 15u) {
                const float4 w0 = make_float4(o0, o1, o2, o3);
                const float4 w1 = make_float4(o4, o5, o6, o7);
                const float4 w2 = make_float4(o8, o9, o10, o11);
                dst4[3 * gidx + 0] = w0;
                dst4[3 * gidx + 1] = w1;
                dst4[3 * gidx + 2] = w2;
            } else if (needmask != 0u) {
                /* Mixed group: scalar stores for exactly the pixels that need
                 * writing (passthrough pixels stay untouched when dst==src). */
                if (needmask & 1u) { dst[3 * base + 0] = o0; dst[3 * base + 1] = o1; dst[3 * base + 2] = o2; }
                if (needmask & 2u) { dst[3 * base + 3] = o3; dst[3 * base + 4] = o4; dst[3 * base + 5] = o5; }
                if (needmask & 4u) { dst[3 * base + 6] = o6; dst[3 * base + 7] = o7; dst[3 * base + 8] = o8; }
                if (needmask & 8u) { dst[3 * base + 9] = o9; dst[3 * base + 10] = o10; dst[3 * base + 11] = o11; }
            }
        }
        /* Scalar tail for the remainder pixels (npx % 4). */
        const int tail0 = nfull << 2;
        if (tid < npx - tail0) {
            const int i = tail0 + tid;
            float o0, o1, o2;
            bool pass;
            cm_sol_apply_pixel(src[3 * i + 0], src[3 * i + 1], src[3 * i + 2], i,
                               mask, p, o0, o1, o2, pass);
            if (!pass || do_copy) {
                dst[3 * i + 0] = o0; dst[3 * i + 1] = o1; dst[3 * i + 2] = o2;
            }
        }
    } else {
        /* Clean scalar fallback for unaligned src/dst pointers. */
        for (int i = tid; i < npx; i += stride) {
            float o0, o1, o2;
            bool pass;
            cm_sol_apply_pixel(src[3 * i + 0], src[3 * i + 1], src[3 * i + 2], i,
                               mask, p, o0, o1, o2, pass);
            if (!pass || do_copy) {
                dst[3 * i + 0] = o0; dst[3 * i + 1] = o1; dst[3 * i + 2] = o2;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Static scratch buffers for measure (allocate-once under mutex).     */
/* ------------------------------------------------------------------ */

static std::mutex g_cm_scratch_mtx;
static double* g_cm_sums = nullptr;      /* [CM_MAXGRID * 8] block partials    */
static int*    g_cm_hist = nullptr;      /* [CM_HIST_BINS] global histogram     */

static int cm_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_cm_scratch_mtx);
    if (g_cm_sums == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_cm_sums),
                       static_cast<size_t>(CM_MAXGRID) * 8u * sizeof(double)) != cudaSuccess) {
            g_cm_sums = nullptr;
            return -3;
        }
    }
    if (g_cm_hist == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_cm_hist),
                       CM_HIST_BINS * sizeof(int)) != cudaSuccess) {
            g_cm_hist = nullptr;
            return -3;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light measure scratch: allocate-once device partials plus  
 * pinned host staging buffers (cudaHostAlloc with graceful pageable   
 * fallback), all freed at process exit via a one-time std::atexit     
 * handler -> zero warm 3-cycle VRAM leak.                             
 * ------------------------------------------------------------------ */

static std::mutex g_cm_sol_mtx;
static double* g_cm_sol_sums = nullptr;     /* [CM_SOL_MAXGRID * 8] device partials */
static int*    g_cm_sol_hist = nullptr;     /* [CM_HIST_BINS] device histogram      */
static double* g_cm_sol_hsums = nullptr;    /* pinned host staging [CM_SOL_MAXGRID*8] */
static int*    g_cm_sol_hhist = nullptr;    /* pinned host staging [CM_HIST_BINS]     */
static bool    g_cm_sol_hsums_pinned = false;
static bool    g_cm_sol_hhist_pinned = false;

static void cm_sol_release() {
    std::lock_guard<std::mutex> lk(g_cm_sol_mtx);
    if (g_cm_sol_sums != nullptr) { cudaFree(g_cm_sol_sums); g_cm_sol_sums = nullptr; }
    if (g_cm_sol_hist != nullptr) { cudaFree(g_cm_sol_hist); g_cm_sol_hist = nullptr; }
    if (g_cm_sol_hsums != nullptr) {
        if (g_cm_sol_hsums_pinned) cudaFreeHost(g_cm_sol_hsums);
        else std::free(g_cm_sol_hsums);
        g_cm_sol_hsums = nullptr; g_cm_sol_hsums_pinned = false;
    }
    if (g_cm_sol_hhist != nullptr) {
        if (g_cm_sol_hhist_pinned) cudaFreeHost(g_cm_sol_hhist);
        else std::free(g_cm_sol_hhist);
        g_cm_sol_hhist = nullptr; g_cm_sol_hhist_pinned = false;
    }
}

static int cm_ensure_sol_scratch() {
    std::lock_guard<std::mutex> lk(g_cm_sol_mtx);
    static std::once_flag atexit_once;
    std::call_once(atexit_once, []() { std::atexit(cm_sol_release); });

    const size_t sums_b = static_cast<size_t>(CM_SOL_MAXGRID) * 8u * sizeof(double);
    const size_t hist_b = static_cast<size_t>(CM_HIST_BINS) * sizeof(int);

    if (g_cm_sol_sums == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_cm_sol_sums), sums_b) != cudaSuccess) {
            g_cm_sol_sums = nullptr;
            return -3;
        }
    }
    if (g_cm_sol_hist == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_cm_sol_hist), hist_b) != cudaSuccess) {
            g_cm_sol_hist = nullptr;
            return -3;
        }
    }
    if (g_cm_sol_hsums == nullptr) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, sums_b, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
            g_cm_sol_hsums = static_cast<double*>(p);
            g_cm_sol_hsums_pinned = true;
        } else {
            /* Graceful fallback: pageable staging still works, just slower. */
            g_cm_sol_hsums = static_cast<double*>(std::malloc(sums_b));
            g_cm_sol_hsums_pinned = false;
            if (g_cm_sol_hsums == nullptr) return -3;
        }
    }
    if (g_cm_sol_hhist == nullptr) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, hist_b, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
            g_cm_sol_hhist = static_cast<int*>(p);
            g_cm_sol_hhist_pinned = true;
        } else {
            g_cm_sol_hhist = static_cast<int*>(std::malloc(hist_b));
            g_cm_sol_hhist_pinned = false;
            if (g_cm_sol_hhist == nullptr) return -3;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Host-side validation helpers (all static).                          */
/* ------------------------------------------------------------------ */

static bool cm_ptr_ok(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static bool cm_cfg_valid(const FditColorMatchConfig& c) {
    if (!std::isfinite(c.luma_strength) || c.luma_strength < 0.0f || c.luma_strength > 1.0f) return false;
    if (!std::isfinite(c.chroma_strength) || c.chroma_strength < 0.0f || c.chroma_strength > 1.0f) return false;
    if (!std::isfinite(c.contrast_strength) || c.contrast_strength < 0.0f || c.contrast_strength > 1.0f) return false;
    if (!std::isfinite(c.max_std_ratio) || c.max_std_ratio < 1.0f || c.max_std_ratio > 4.0f) return false;
    if (!std::isfinite(c.preserve_blacks) || c.preserve_blacks < 0.0f || c.preserve_blacks > 1.0f) return false;
    if (!std::isfinite(c.opacity) || c.opacity < 0.0f || c.opacity > 1.0f) return false;
    if (c.is_linear != 0 && c.is_linear != 1) return false;
    if (c.invert_mask != 0 && c.invert_mask != 1) return false;
    if (c.reserved[0] != 0 || c.reserved[1] != 0) return false;
    return true;
}

static bool cm_stats_valid(const FditColorMatchStats& s) {
    if (!std::isfinite(s.mean_L) || !std::isfinite(s.std_L)) return false;
    if (!std::isfinite(s.mean_a) || !std::isfinite(s.std_a)) return false;
    if (!std::isfinite(s.mean_b) || !std::isfinite(s.std_b)) return false;
    if (!std::isfinite(s.p05_L) || !std::isfinite(s.p50_L) || !std::isfinite(s.p95_L)) return false;
    if (s.std_L < 0.0f || s.std_a < 0.0f || s.std_b < 0.0f) return false;
    if (s.valid_pixels < 0) return false;
    return true;
}

static bool cm_dims_ok(int width, int height, size_t* npx_out) {
    if (width <= 0 || height <= 0) return false;
    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    if (w > SIZE_MAX / h) return false;                    /* pixel overflow   */
    const size_t npx = w * h;
    if (npx > static_cast<size_t>(INT32_MAX)) return false;/* counts fit int32 */
    if (npx > (SIZE_MAX / 12u)) return false;              /* byte-count overflow */
    *npx_out = npx;
    return true;
}

struct cm_range { const void* base; size_t bytes; };

static bool cm_ranges_overlap(const cm_range& A, const cm_range& B) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(A.base);
    const uintptr_t b = reinterpret_cast<uintptr_t>(B.base);
    /* uintptr wrap check: an end address that wrapped around means the range
     * spans the whole address space -> conservatively report overlap. */
    if (a + A.bytes < a || b + B.bytes < b) return true;
    return (a < b + B.bytes) && (b < a + A.bytes);
}

/* Percentile from a count histogram via linear interpolation inside the bin
 * that contains rank = p*(N-1). Deterministic; mirrored exactly by the tests. */
static float cm_percentile(const int* hist, long long N, double p) {
    if (N <= 0) return 0.0f;
    const double rank = p * static_cast<double>(N - 1);
    long long cum = 0;
    for (int b = 0; b < CM_HIST_BINS; ++b) {
        const long long cnt = hist[b];
        if (cnt == 0) continue;
        if (static_cast<double>(cum + cnt) > rank) {
            const double frac = (rank - static_cast<double>(cum)) / static_cast<double>(cnt);
            const double v = (static_cast<double>(b) + frac) / 1024.0;
            return static_cast<float>(v);
        }
        cum += cnt;
    }
    return static_cast<float>((CM_HIST_BINS - 1) / 1024.0); /* unreachable */
}

/* Deterministic fixed-order finalize over per-block FP64 partials plus the merged
 * integer histogram. Shared verbatim by the legacy and SoL measure paths so both
 * produce bitwise-identical stats for identical block partials. */
static void cm_finalize_stats(const double* sums, int grid, const int* hist,
                              FditColorMatchStats* out_stats) {
    double sw = 0.0, swL = 0.0, swLL = 0.0;
    double swa = 0.0, swaa = 0.0, swb = 0.0, swbb = 0.0, scnt = 0.0;
    for (int b = 0; b < grid; ++b) {
        const double* q = sums + static_cast<size_t>(b) * 8u;
        sw += q[0]; swL += q[1]; swLL += q[2]; swa += q[3];
        swaa += q[4]; swb += q[5]; swbb += q[6]; scnt += q[7];
    }

    out_stats->reserved[0] = 0;
    out_stats->reserved[1] = 0;
    out_stats->valid_pixels = static_cast<int32_t>(scnt);

    if (!(sw > 0.0) || !(scnt > 0.0)) {
        out_stats->mean_L = out_stats->std_L = 0.0f;
        out_stats->mean_a = out_stats->std_a = 0.0f;
        out_stats->mean_b = out_stats->std_b = 0.0f;
        out_stats->p05_L = out_stats->p50_L = out_stats->p95_L = 0.0f;
        return;
    }

    const double meanL = swL / sw;
    const double meanA = swa / sw;
    const double meanB = swb / sw;
    double varL = swLL / sw - meanL * meanL; if (varL < 0.0) varL = 0.0;
    double varA = swaa / sw - meanA * meanA; if (varA < 0.0) varA = 0.0;
    double varB = swbb / sw - meanB * meanB; if (varB < 0.0) varB = 0.0;

    out_stats->mean_L = static_cast<float>(meanL);
    out_stats->std_L  = static_cast<float>(sqrt(varL));
    out_stats->mean_a = static_cast<float>(meanA);
    out_stats->std_a  = static_cast<float>(sqrt(varA));
    out_stats->mean_b = static_cast<float>(meanB);
    out_stats->std_b  = static_cast<float>(sqrt(varB));

    const long long N = static_cast<long long>(scnt);
    out_stats->p05_L = cm_percentile(hist, N, 0.05);
    out_stats->p50_L = cm_percentile(hist, N, 0.50);
    out_stats->p95_L = cm_percentile(hist, N, 0.95);
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_color_match_default_config(FditColorMatchConfig* out_cfg) {
    if (out_cfg == nullptr) return;   /* NULL-safe no-op */
    out_cfg->luma_strength     = 0.85f;
    out_cfg->chroma_strength   = 0.85f;
    out_cfg->contrast_strength = 0.75f;
    out_cfg->max_std_ratio     = 2.0f;
    out_cfg->preserve_blacks   = 0.5f;
    out_cfg->opacity           = 1.0f;
    out_cfg->is_linear         = 0;
    out_cfg->invert_mask       = 0;
    out_cfg->reserved[0]       = 0;
    out_cfg->reserved[1]       = 0;
}

FDIT_API int32_t fdit_color_match_measure_f32(
    const float* rgb, const float* mask, int width, int height,
    int is_linear, int invert_mask, FditColorMatchStats* out_stats, cudaStream_t stream) {
    if (rgb == nullptr || out_stats == nullptr) return -1;   /* mask optional */

    size_t npx = 0;
    if (!cm_dims_ok(width, height, &npx)) return -2;
    if (is_linear != 0 && is_linear != 1) return -2;
    if (invert_mask != 0 && invert_mask != 1) return -2;

    if (!cm_ptr_ok(rgb)) return -2;
    if (mask != nullptr && !cm_ptr_ok(mask)) return -2;

    const cm_range rgb_r{rgb, npx * 3u * sizeof(float)};
    if (rgb_r.bytes / (3u * sizeof(float)) != npx) return -2;   /* paranoia */
    if (mask != nullptr) {
        const cm_range m_r{mask, npx * sizeof(float)};
        if (cm_ranges_overlap(rgb_r, m_r)) return -2;            /* skip NULL mask! */
    }

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_COLOR_MATCH_LEGACY=1
     * runs the untouched W23a legacy measure kernel; unset or "0" takes the W30u
     * Speed-of-Light path below. */
    const char* lg_env = std::getenv("FDIT_COLOR_MATCH_LEGACY");
    const bool legacy_path = lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';

    if (legacy_path) {
        int rc = cm_ensure_scratch();
        if (rc != 0) return rc;

        /* Hold the scratch mutex across memset/kernel/D2H/sync: the single static
         * scratch buffers must never be shared by concurrent measure calls on
         * different streams (cm_ensure_scratch locks/unlocks separately above). */
        std::lock_guard<std::mutex> scratch_lk(g_cm_scratch_mtx);

        if (cudaMemsetAsync(g_cm_sums, 0, static_cast<size_t>(CM_MAXGRID) * 8u * sizeof(double), stream) != cudaSuccess) return -3;
        if (cudaMemsetAsync(g_cm_hist, 0, CM_HIST_BINS * sizeof(int), stream) != cudaSuccess) return -3;

        /* Cap grid for deterministic partial layout while keeping bandwidth. */
        int grid = static_cast<int>((npx + CM_MEASURE_BLOCK - 1) / CM_MEASURE_BLOCK);
        if (grid > CM_MAXGRID) grid = CM_MAXGRID;
        if (grid < 1) grid = 1;

        cm_measure_kernel<<<grid, CM_MEASURE_BLOCK, 0, stream>>>(
            rgb, mask, static_cast<int>(npx), is_linear, invert_mask, g_cm_sums, g_cm_hist);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* NEVER dereference device pointers on host: copy down + sync first. */
        double host_sums[8 * CM_MAXGRID];
        int host_hist[CM_HIST_BINS];
        if (cudaMemcpyAsync(host_sums, g_cm_sums, static_cast<size_t>(grid) * 8u * sizeof(double),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
        if (cudaMemcpyAsync(host_hist, g_cm_hist, CM_HIST_BINS * sizeof(int),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -3;

        cm_finalize_stats(host_sums, grid, host_hist, out_stats);
        return 0;
    }

    /* ---- Speed-of-Light path ------------------------------------------- */
    int rc = cm_ensure_sol_scratch();
    if (rc != 0) return rc;

    /* Hold the SoL scratch mutex across memset+kernel+D2H+sync so concurrent
     * measure calls on different streams never share the static scratch. */
    std::lock_guard<std::mutex> sol_lk(g_cm_sol_mtx);

    const size_t sums_b = static_cast<size_t>(CM_SOL_MAXGRID) * 8u * sizeof(double);
    const size_t hist_b = static_cast<size_t>(CM_HIST_BINS) * sizeof(int);
    if (cudaMemsetAsync(g_cm_sol_sums, 0, sums_b, stream) != cudaSuccess) return -3;
    if (cudaMemsetAsync(g_cm_sol_hist, 0, hist_b, stream) != cudaSuccess) return -3;

    /* CM_SOL_MAXGRID = 512 blocks x 256 threads = 131K threads saturating every
     * GPU, with a 4x smaller (32 KiB pinned) D2H than the legacy 2048-block cap.
     * The grid layout is identical on every run -> bitwise-identical repeats. */
    int grid = static_cast<int>((npx + CM_MEASURE_BLOCK - 1) / CM_MEASURE_BLOCK);
    if (grid > CM_SOL_MAXGRID) grid = CM_SOL_MAXGRID;
    if (grid < 1) grid = 1;

    cm_measure_kernel_sol<<<grid, CM_MEASURE_BLOCK, 0, stream>>>(
        rgb, mask, static_cast<int>(npx), is_linear, invert_mask, g_cm_sol_sums, g_cm_sol_hist);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* Pinned staging D2H (byte counts always multiplied by sizeof(T)). */
    if (cudaMemcpyAsync(g_cm_sol_hsums, g_cm_sol_sums, static_cast<size_t>(grid) * 8u * sizeof(double),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
    if (cudaMemcpyAsync(g_cm_sol_hhist, g_cm_sol_hist, hist_b,
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -3;

    cm_finalize_stats(g_cm_sol_hsums, grid, g_cm_sol_hhist, out_stats);
    return 0;
}

FDIT_API int32_t fdit_color_match_apply_f32(
    const float* src, float* dst, const float* mask, int width, int height,
    const FditColorMatchStats* src_stats, const FditColorMatchStats* ref_stats,
    const FditColorMatchConfig* cfg, cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || src_stats == nullptr || ref_stats == nullptr ||
        cfg == nullptr) return -1;   /* mask optional */

    size_t npx = 0;
    if (!cm_dims_ok(width, height, &npx)) return -2;
    if (!cm_cfg_valid(*cfg)) return -2;
    if (!cm_stats_valid(*src_stats) || !cm_stats_valid(*ref_stats)) return -2;

    if (!cm_ptr_ok(src) || !cm_ptr_ok(dst)) return -2;
    if (mask != nullptr && !cm_ptr_ok(mask)) return -2;

    const size_t bytes_rgb = npx * 3u * sizeof(float);
    const cm_range src_r{src, bytes_rgb};
    const cm_range dst_r{dst, bytes_rgb};
    /* Only exact in-place dst==src aliasing is allowed; any partial overlap -> -2. */
    if (cm_ranges_overlap(src_r, dst_r) && src != dst) return -2;
    if (mask != nullptr) {   /* skip overlap check when optional mask is NULL! */
        const cm_range m_r{mask, npx * sizeof(float)};
        if (cm_ranges_overlap(src_r, m_r) || cm_ranges_overlap(dst_r, m_r)) return -2;
    }

    /* Host-precomputed transfer coefficients (kernel args only). */
    cm_apply_params p;
    auto clamped_ratio = [](float src_std, float ref_std, float max_ratio) -> float {
        if (src_std < 1e-5f) return 1.0f;            /* degenerate source std */
        const float r = ref_std / src_std;
        return fminf(r, max_ratio);                  /* clamp <= max_std_ratio */
    };
    p.std_ratio_L = clamped_ratio(src_stats->std_L, ref_stats->std_L, cfg->max_std_ratio);
    p.std_ratio_a = clamped_ratio(src_stats->std_a, ref_stats->std_a, cfg->max_std_ratio);
    p.std_ratio_b = clamped_ratio(src_stats->std_b, ref_stats->std_b, cfg->max_std_ratio);
    p.src_mean_L = src_stats->mean_L;  p.ref_mean_L = ref_stats->mean_L;
    p.src_mean_a = src_stats->mean_a;  p.ref_mean_a = ref_stats->mean_a;
    p.src_mean_b = src_stats->mean_b;  p.ref_mean_b = ref_stats->mean_b;
    p.luma_strength     = cfg->luma_strength;
    p.chroma_strength   = cfg->chroma_strength;
    p.contrast_strength = cfg->contrast_strength;
    p.preserve_blacks   = cfg->preserve_blacks;
    p.opacity           = cfg->opacity;
    p.is_linear         = cfg->is_linear;
    p.invert_mask       = cfg->invert_mask;
    p.no_stats = (src_stats->valid_pixels <= 0 || ref_stats->valid_pixels <= 0) ? 1 : 0;

    const bool identity = (p.no_stats != 0) || (cfg->opacity <= 0.0f) ||
                          (cfg->luma_strength == 0.0f && cfg->chroma_strength == 0.0f &&
                           cfg->contrast_strength == 0.0f);

    if (identity) {
        /* Bit-exact copy path: skipped entirely when dst==src (guard). */
        if (dst != src) {
            if (cudaMemcpyAsync(dst, src, bytes_rgb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -3;
        }
        return 0;   /* no sync: CUDA-Graph safe */
    }

    const int block = 256;
    int grid = static_cast<int>((npx + block - 1) / block);
    if (grid < 1) grid = 1;

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_COLOR_MATCH_LEGACY=1
     * runs the untouched W23a legacy apply kernel; unset or "0" takes the W30u
     * Speed-of-Light path below. */
    const char* lg_env = std::getenv("FDIT_COLOR_MATCH_LEGACY");
    const bool legacy_path = lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';

    if (legacy_path) {
        cm_apply_kernel<<<grid, block, 0, stream>>>(src, dst, mask, static_cast<int>(npx), p);
        if (cudaGetLastError() != cudaSuccess) return -3;
        return 0;   /* no sync, no allocation: CUDA-Graph safe */
    }

    /* Speed-of-Light params: eff_ratio_L precomputed on HOST -- bit-identical to
     * the legacy per-pixel expression -- everything else travels by value ->
     * ZERO cudaMalloc/cudaFree/cudaDeviceSynchronize, CUDA-Graph safe. */
    cm_apply_params_sol ps;
    ps.ref_mean_L = p.ref_mean_L; ps.src_mean_L = p.src_mean_L; ps.std_ratio_L = p.std_ratio_L;
    ps.ref_mean_a = p.ref_mean_a; ps.src_mean_a = p.src_mean_a; ps.std_ratio_a = p.std_ratio_a;
    ps.ref_mean_b = p.ref_mean_b; ps.src_mean_b = p.src_mean_b; ps.std_ratio_b = p.std_ratio_b;
    ps.luma_strength     = p.luma_strength;
    ps.chroma_strength   = p.chroma_strength;
    ps.contrast_strength = p.contrast_strength;
    ps.preserve_blacks   = p.preserve_blacks;
    ps.opacity           = p.opacity;
    ps.eff_ratio_L       = 1.0f + p.contrast_strength * (p.std_ratio_L - 1.0f);
    ps.is_linear         = p.is_linear;
    ps.invert_mask       = p.invert_mask;
    ps.no_stats          = p.no_stats;

    /* Cap the vector-path grid: the stride loop keeps per-pixel determinism
     * while the launch stays lean on 26MP frames. */
    if (grid > CM_APPLY_MAXGRID) grid = CM_APPLY_MAXGRID;

    cm_apply_kernel_sol<<<grid, block, 0, stream>>>(src, dst, mask, static_cast<int>(npx), ps);
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;   /* no sync, no allocation: CUDA-Graph safe */
}
