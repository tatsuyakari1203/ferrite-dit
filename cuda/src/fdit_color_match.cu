/* ============================================================================
 * fdit_color_match.cu -- Wave FD-W23a implementation.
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

    /* Deterministic fixed-order finalize over block partials. */
    double sw = 0.0, swL = 0.0, swLL = 0.0;
    double swa = 0.0, swaa = 0.0, swb = 0.0, swbb = 0.0, scnt = 0.0;
    for (int b = 0; b < grid; ++b) {
        const double* q = host_sums + static_cast<size_t>(b) * 8u;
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
        return 0;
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
    out_stats->p05_L = cm_percentile(host_hist, N, 0.05);
    out_stats->p50_L = cm_percentile(host_hist, N, 0.50);
    out_stats->p95_L = cm_percentile(host_hist, N, 0.95);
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

    cm_apply_kernel<<<grid, block, 0, stream>>>(src, dst, mask, static_cast<int>(npx), p);
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;   /* no sync, no allocation: CUDA-Graph safe */
}
