/*
 * Ferrite-DiT Wave FD-W20b — Pure-CUDA Closed-Loop Mathematical Auto-Balance & Target Exposure/WB/Toe Solver.
 *
 * Measurement pass: ONE grid-stride kernel (<= 256 CTAs, block=256) builds a block-shared-memory 1024-bin luma
 * histogram (global + skin-restricted), atomically reduces it into a mutex-protected scratch buffer alongside a
 * Minkowski p-norm per-channel accumulator (sum of x^p over ROI-valid pixels), then D2H-copies the scratch and
 * solves wb_gain[3], exposure_scale, toe_offset and skin_knee/ceil analytically on host from exact quantiles.
 * Apply pass: pure pixel-wise CUDA-Graph-safe kernel with zero internal cudaMalloc; supports in-place dst==src and
 * exact 0-ULP protect passthrough. All kernels are static __global__ at file scope OUTSIDE any anonymous namespace;
 * all host helpers are static so nm -g --defined-only exports ONLY the three FDIT_API C symbols. STACK:0 LOCAL:0 on
 * sm_80 and sm_120 (scalar-only kernel state, no local arrays). size_t indexing throughout; RGB/masks sanitized via
 * isfinite + clamp [0,1] BEFORE powf so 1e38f never overflows to NaN.
 *
 * Wave FD-W30v — Speed-of-Light path (selected dynamically per call unless
 * FDIT_AUTO_BALANCE_LEGACY=1): SFU exp2/log2 sRGB transfer helpers, integer-p
 * Minkowski multiply chains, ROI-first measurement that skips the entire RGB
 * load + decode + pow for out-of-ROI pixels, FP32-chunked warp-shuffle
 * reduction with deterministic per-block partials summed on host (zero FP64
 * SMEM/global atomicAdd), coalesced 4-pixel float4 LDG/STG vector kernels for
 * BOTH measure and apply (grid up to 512 CTAs measure / min(n_items/256,
 * 65535) apply vs legacy's 256-CTA cap), a guarded opacity<=0 D2D fast path,
 * host-precomputed inv_skin_span/has_toe, and an allocate-once device scratch
 * pool plus pinned host staging buffer (cudaHostAlloc with pageable fallback)
 * freed by a std::atexit hook — zero per-call cudaMalloc/cudaFree/cudaDevice-
 * Synchronize on the apply path, 100% CUDA-Graph capture/replay safe.
 */

#include "fdit_auto_balance.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>

/* ================================================================== */
/* Internal host helpers (static — never exported).                    */
/* ================================================================== */

static std::mutex g_fdit_ab_mutex;
static unsigned char* g_fdit_ab_scratch = nullptr; /* alloc-once process-lifetime scratch (zero per-call VRAM churn) */

/* Wave FD-W30v Speed-of-Light scratch pool: allocate-once device buffer plus a
 * pinned host staging mirror (cudaHostAlloc with a pageable malloc fallback).
 * Both are freed by the process-exit atexit hook registered below. */
static unsigned char* g_fdit_ab_scratch_sol = nullptr;
static void* g_fdit_ab_pin_sol = nullptr; /* pinned host staging mirror of the SoL scratch */
static int g_fdit_ab_pin_pinned = 1;     /* 1 => cudaFreeHost, 0 => std::free (pageable fallback) */

/* Process-exit cleanup hook: zero bytes leaked from the persistent pools. */
static void fdit_ab_atexit_cleanup() {
    if (g_fdit_ab_scratch != nullptr)     { cudaFree(g_fdit_ab_scratch); g_fdit_ab_scratch = nullptr; }
    if (g_fdit_ab_scratch_sol != nullptr) { cudaFree(g_fdit_ab_scratch_sol); g_fdit_ab_scratch_sol = nullptr; }
    if (g_fdit_ab_pin_sol != nullptr) {
        if (g_fdit_ab_pin_pinned != 0) cudaFreeHost(g_fdit_ab_pin_sol);
        else std::free(g_fdit_ab_pin_sol);
        g_fdit_ab_pin_sol = nullptr;
    }
}
struct FdAbAtExitReg { FdAbAtExitReg() { std::atexit(fdit_ab_atexit_cleanup); } };
static FdAbAtExitReg g_fdit_ab_atexit_reg; /* registered before main() runs */

/* Scratch layout (bytes): [double acc[3] @0][u32 hist_global @32][u32 hist_skin @32+4096]
 * [u32 cnt_valid @32+8192][u32 cnt_skin @32+8196]. Total 8200 B; cudaMalloc gives >=256B alignment. */
#define FDIT_AB_SCRATCH_BYTES (32u + 2u * 1024u * 4u + 2u * 4u)

static inline int fdit_ab_is_aligned4(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static inline int fdit_ab_ranges_partial_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    if (pa == pb && ab == bb) return 0; /* full identity allowed (in-place dst==src) */
    const uintptr_t ea = pa + ab, eb = pb + bb;
    if (ea < pa || eb < pb) return 1; /* address-space wrap -> conservatively reject */
    return (pa < eb) && (pb < ea);
}

/* Reject dimensions whose pixel count cannot safely address 3-channel float RGB plus masks. */
static inline int fdit_ab_dims_overflow(int width, int height) {
    if (width <= 0 || height <= 0) return 1;
    const uint64_t npx = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    return (npx > static_cast<uint64_t>(INT64_MAX) / 12u) ? 1 : 0; /* headroom for 3ch bytes + masks */
}

static int fdit_ab_validate_targets(const FditAutoBalanceTargets* t) {
    if (!isfinite(t->target_p05_luma) || t->target_p05_luma < 0.0f || t->target_p05_luma > 0.15f) return -2;
    if (!isfinite(t->target_p50_luma) || t->target_p50_luma < 0.15f || t->target_p50_luma > 0.75f) return -2;
    if (!isfinite(t->target_p95_skin) || t->target_p95_skin < 0.55f || t->target_p95_skin > 0.90f) return -2;
    if (!isfinite(t->wb_strength) || t->wb_strength < 0.0f || t->wb_strength > 1.0f) return -2;
    if (!isfinite(t->wb_p_norm) || t->wb_p_norm < 1.0f || t->wb_p_norm > 6.0f) return -2;
    if (!isfinite(t->max_ev_shift) || t->max_ev_shift < 0.0f || t->max_ev_shift > 3.0f) return -2;
    if (!isfinite(t->max_wb_gain) || t->max_wb_gain < 1.0f || t->max_wb_gain > 2.5f) return -2;
    if (!isfinite(t->protect_thresh) || t->protect_thresh < 0.5f || t->protect_thresh > 1.0f) return -2;
    if (!isfinite(t->opacity) || t->opacity < 0.0f || t->opacity > 1.0f) return -2;
    if (t->input_is_linear != 0 && t->input_is_linear != 1) return -2;
    if (t->reserved0 != 0 || t->reserved1 != 0) return -2;
    return 0;
}

static int fdit_ab_validate_solution(const FditAutoBalanceSolution* s) {
    for (int c = 0; c < 3; ++c) {
        if (!isfinite(s->wb_gain[c]) || s->wb_gain[c] <= 0.0f) return -2;
    }
    if (!isfinite(s->exposure_scale) || s->exposure_scale <= 0.0f) return -2;
    if (!isfinite(s->toe_offset)) return -2;
    if (!isfinite(s->skin_knee) || s->skin_knee < 0.0f || s->skin_knee > 1.0f) return -2;
    if (!isfinite(s->skin_ceil) || s->skin_ceil <= s->skin_knee || s->skin_ceil > 1.0f) return -2;
    if (!isfinite(s->measured_p05) || !isfinite(s->measured_p50) || !isfinite(s->measured_p95_skin)) return -2;
    if (s->valid_pixels < 0 || s->skin_pixels < 0) return -2;
    return 0;
}

/* Histogram quantile with within-bin linear interpolation over the unit interval [0,1). */
static double fdit_ab_quantile(const unsigned* hist, unsigned long long total, double q) {
    if (total == 0ull) return 0.0;
    const double pos = q * static_cast<double>(total);
    unsigned long long cum = 0ull;
    for (int b = 0; b < 1024; ++b) {
        const unsigned long long c = hist[b];
        if (c > 0ull && static_cast<double>(cum) + static_cast<double>(c) >= pos) {
            double frac = (pos - static_cast<double>(cum)) / static_cast<double>(c);
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            return (static_cast<double>(b) + frac) / 1024.0;
        }
        cum += c;
    }
    return 1.0;
}

/* ================================================================== */
/* Device helpers — inlined float literals only (zero kernel stack).   */
/* ================================================================== */

__device__ __forceinline__ float fdit_ab_sanitize(float v) {
    if (!isfinite(v)) return 0.0f; /* NaN / +-Inf -> black before any powf/multiply */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

__device__ __forceinline__ float fdit_ab_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b; /* Rec.709 weights on sanitized RGB */
}

/* Exact sRGB transfer functions (IEC 61966-2-1): decode sRGB-domain input to linear light and
 * re-encode solved linear output back to the sRGB display domain when input_is_linear == 0. */
__device__ __forceinline__ float fdit_ab_srgb_to_lin(float x) {
    return x <= 0.04045f ? x * (1.0f / 12.92f) : powf((x + 0.055f) * (1.0f / 1.055f), 2.4f);
}
__device__ __forceinline__ float fdit_ab_lin_to_srgb(float x) {
    return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

/* ================================================================== */
/* Measure kernel: block-SMEM histogram + Minkowski p-norm accumulator. */
/* ================================================================== */

static __global__ void fdit_ab_measure_kernel(const float* d_rgb, const float* d_skin, const float* d_roi,
                                              size_t npx, float p_norm, int is_linear, unsigned* g_hist_global,
                                              unsigned* g_hist_skin, double* g_acc, unsigned* g_cnt) {
    __shared__ unsigned hist[1024];
    __shared__ unsigned shist[1024];
    __shared__ double sacc[3];
    __shared__ unsigned scnt[2];

    const unsigned tid = threadIdx.x;
    for (unsigned k = tid; k < 1024u; k += blockDim.x) { hist[k] = 0u; shist[k] = 0u; }
    if (tid < 3u) sacc[tid] = 0.0;
    if (tid < 2u) scnt[tid] = 0u;
    __syncthreads();

    double ar = 0.0, ag = 0.0, ab = 0.0; /* scalar accumulators -> registers, never local memory */
    unsigned cnt = 0u, csk = 0u;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < npx; i += stride) {
        float r = fdit_ab_sanitize(d_rgb[(size_t)3 * i]);
        float g = fdit_ab_sanitize(d_rgb[(size_t)3 * i + 1]);
        float b = fdit_ab_sanitize(d_rgb[(size_t)3 * i + 2]);
        if (!is_linear) { r = fdit_ab_srgb_to_lin(r); g = fdit_ab_srgb_to_lin(g); b = fdit_ab_srgb_to_lin(b); }
        const float roi_v = (d_roi != nullptr) ? fdit_ab_sanitize(d_roi[i]) : 1.0f;
        if (roi_v <= 0.5f) continue; /* outside ROI: excluded from every statistic */
        ++cnt;

        const float y = fdit_ab_luma(r, g, b);
        unsigned bin = static_cast<unsigned>(y * 1024.0f);
        if (bin > 1023u) bin = 1023u;
        atomicAdd(&hist[bin], 1u);

        const float sm = (d_skin != nullptr) ? fdit_ab_sanitize(d_skin[i]) : 0.0f;
        if (sm > 0.5f) { atomicAdd(&shist[bin], 1u); ++csk; }

        /* Minkowski p-norm Shades-of-Gray accumulator: sum x^p per channel (sanitized+clamped BEFORE powf). */
        ar += static_cast<double>(powf(r, p_norm));
        ag += static_cast<double>(powf(g, p_norm));
        ab += static_cast<double>(powf(b, p_norm));
    }

    atomicAdd(&sacc[0], ar);
    atomicAdd(&sacc[1], ag);
    atomicAdd(&sacc[2], ab);
    atomicAdd(&scnt[0], cnt); /* block-reduce counts through SMEM before the single global atomics */
    atomicAdd(&scnt[1], csk);
    __syncthreads();

    if (tid < 3u && sacc[tid] != 0.0) atomicAdd(g_acc + tid, sacc[tid]); /* flush block sums to scratch */
    if (tid == 0u) {
        if (scnt[0] != 0u) atomicAdd(g_cnt + 0, scnt[0]);
        if (scnt[1] != 0u) atomicAdd(g_cnt + 1, scnt[1]);
    }
    __syncthreads();

    for (unsigned k = tid; k < 1024u; k += blockDim.x) {
        if (hist[k] != 0u) atomicAdd(g_hist_global + k, hist[k]);
        if (shist[k] != 0u) atomicAdd(g_hist_skin + k, shist[k]);
    }
}

/* ================================================================== */
/* Apply kernel: pure pixel-wise WB/exposure/toe/skin/blend pipeline.   */
/* ================================================================== */

static __global__ void fdit_ab_apply_kernel(const float* src, const float* skin, const float* protect, float* dst,
                                            size_t npx, float sc0, float sc1, float sc2, float toe_offset,
                                            float skin_knee, float skin_ceil, float protect_thresh, float opacity,
                                            int is_linear) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const size_t o = (size_t)3 * i;

        /* Exact 0-ULP passthrough when protect >= thresh or opacity <= 0 (bit-copy guarded by dst != src). */
        const bool locked = (opacity <= 0.0f) || (protect != nullptr && fdit_ab_sanitize(protect[i]) >= protect_thresh);
        if (locked) {
            if (dst != src) {
                uint32_t* d = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
                d[o] = s[o]; d[o + 1] = s[o + 1]; d[o + 2] = s[o + 2];
            }
            continue;
        }

        const float or_ = fdit_ab_sanitize(src[o]);
        const float og_ = fdit_ab_sanitize(src[o + 1]);
        const float ob_ = fdit_ab_sanitize(src[o + 2]);

        /* Work in linear light when the caller declared an sRGB-domain input. */
        float ir_ = or_, ig_ = og_, ib_ = ob_;
        if (!is_linear) { ir_ = fdit_ab_srgb_to_lin(or_); ig_ = fdit_ab_srgb_to_lin(og_); ib_ = fdit_ab_srgb_to_lin(ob_); }

        /* Linear RGB * wb_gain[3] * exposure_scale (host pre-multiplies gain*exposure into sc*). */
        float r = ir_ * sc0;
        float g = ig_ * sc1;
        float b = ib_ * sc2;

        /* Smooth per-channel toe clearance: toe_offset * smoothstep(0.35, 0.0, y)^2. */
        const float y_toe = fdit_ab_luma(r, g, b);
        float t = (y_toe - 0.35f) * (-1.0f / 0.35f); /* smoothstep(0.35 -> 0.0) parameterization */
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        const float ss = t * t * (3.0f - 2.0f * t);
        const float add = toe_offset * ss * ss;
        r += add; g += add; b += add;
        if (r < 0.0f) r = 0.0f;
        if (g < 0.0f) g = 0.0f;
        if (b < 0.0f) b = 0.0f;

        /* Skin-gated hyperbolic highlight compression preserving RGB chromaticity ratio. */
        const float sm = (skin != nullptr) ? fdit_ab_sanitize(skin[i]) : 0.0f;
        if (sm > 0.0f) {
            const float y2 = fdit_ab_luma(r, g, b);
            if (y2 > skin_knee) {
                const float d = y2 - skin_knee;
                const float f = d / (1.0f + d / (skin_ceil - skin_knee)); /* asymptotes to skin_ceil */
                const float yn = skin_knee + f;
                float rho = yn / y2;                 /* uniform scale keeps chromaticity ratios exact */
                rho = 1.0f + sm * (rho - 1.0f);      /* smooth mask gating */
                r *= rho; g *= rho; b *= rho;
            }
        }

        /* Blend with opacity against the decoded source; re-encode to sRGB domain; clamp [0,1]. */
        r = ir_ + opacity * (r - ir_);
        g = ig_ + opacity * (g - ig_);
        b = ib_ + opacity * (b - ib_);
        if (!is_linear) { r = fdit_ab_lin_to_srgb(r); g = fdit_ab_lin_to_srgb(g); b = fdit_ab_lin_to_srgb(b); }
        dst[o]     = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        dst[o + 1] = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
        dst[o + 2] = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
    }
}

/* ================================================================== */
/* Wave FD-W30v Speed-of-Light device helpers (SFU math, zero stack).  */
/* ================================================================== */

/* Fast sRGB decode: t^2.4 via t*t*exp2f(0.4*log2f(t)) — 2 SFU ops + 1 mul vs powf. */
__device__ __forceinline__ float ab_srgb_to_lin_sol(float x) {
    if (x <= 0.04045f) return x * (1.0f / 12.92f);
    const float t = (x + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t));
}

/* Fast sRGB encode: x^(5/12) via sqrtf(x)*exp2f((-1/12)*log2f(x)) — exact same exponent split. */
__device__ __forceinline__ float ab_lin_to_srgb_sol(float x) {
    if (x <= 0.0031308f) return x * 12.92f;
    return 1.055f * (sqrtf(x) * exp2f((-1.0f / 12.0f) * log2f(x))) - 0.055f;
}

/* Fast Minkowski v^p: host detects exact integer p in {1..6} -> pure multiply chain
 * (default p=4 -> v2=v*v; return v2*v2! 2 muls vs powf!), else SFU exp2(p*log2(v)). */
__device__ __forceinline__ float ab_pow_p_sol(float v, float p_norm, int p_int) {
    switch (p_int) {
        case 1: return v;
        case 2: return v * v;
        case 3: return v * v * v;
        case 4: { const float v2 = v * v; return v2 * v2; }
        case 5: { const float v2 = v * v; return v2 * v2 * v; }
        case 6: { const float v2 = v * v; return v2 * v2 * v2; }
        default: return v > 0.0f ? exp2f(p_norm * log2f(v)) : 0.0f;
    }
}

/* ================================================================== */
/* Speed-of-Light measure kernel: ROI-first + FP32-chunked Minkowski   */
/* accumulation + two-stage warp-shuffle reduction + deterministic     */
/* per-block partials (zero FP64 SMEM/global atomicAdd).               */
/* ================================================================== */

/* Per-pixel measurement body on pre-loaded raw RGB values (vec path). */
__device__ __forceinline__ void ab_measure_px_vals_sol(float rr, float rg, float rb, float smv, bool has_skin,
                                                       float p_norm, int p_int, int is_linear,
                                                       unsigned* hist, unsigned* shist,
                                                       double& dar, double& dag, double& dab,
                                                       float& far, float& fag, float& fab, unsigned& fvalid,
                                                       unsigned& cnt, unsigned& csk) {
    float r = fdit_ab_sanitize(rr), g = fdit_ab_sanitize(rg), b = fdit_ab_sanitize(rb);
    if (!is_linear) { r = ab_srgb_to_lin_sol(r); g = ab_srgb_to_lin_sol(g); b = ab_srgb_to_lin_sol(b); }
    ++cnt;

    const float y = fdit_ab_luma(r, g, b);
    unsigned bin = static_cast<unsigned>(y * 1024.0f);
    if (bin > 1023u) bin = 1023u;
    atomicAdd(&hist[bin], 1u);

    if (has_skin) {
        const float sm = fdit_ab_sanitize(smv);
        if (sm > 0.5f) { atomicAdd(&shist[bin], 1u); ++csk; }
    }

    /* Minkowski p-norm Shades-of-Gray accumulator: FP32 chunk sums flushed into FP64
     * every 64 valid pixels -> eliminates the 1/64-rate FP64 inner loop on sm_120. */
    far += ab_pow_p_sol(r, p_norm, p_int);
    fag += ab_pow_p_sol(g, p_norm, p_int);
    fab += ab_pow_p_sol(b, p_norm, p_int);
    if (++fvalid == 64u) { dar += far; dag += fag; dab += fab; far = 0.0f; fag = 0.0f; fab = 0.0f; fvalid = 0u; }
}

/* Per-pixel measurement body loading straight from global memory (scalar path).
 * ROI is checked BEFORE reading/decoding RGB: out-of-ROI pixels skip the entire
 * RGB load + sRGB decode + Minkowski pow. */
__device__ __forceinline__ void ab_measure_px_ptr_sol(const float* d_rgb, const float* d_skin, const float* d_roi,
                                                      size_t i, bool has_roi, bool has_skin,
                                                      float p_norm, int p_int, int is_linear,
                                                      unsigned* hist, unsigned* shist,
                                                      double& dar, double& dag, double& dab,
                                                      float& far, float& fag, float& fab, unsigned& fvalid,
                                                      unsigned& cnt, unsigned& csk) {
    if (has_roi && fdit_ab_sanitize(d_roi[i]) <= 0.5f) return; /* outside ROI: excluded from every statistic */
    const float smv = has_skin ? d_skin[i] : 0.0f;
    ab_measure_px_vals_sol(d_rgb[(size_t)3 * i], d_rgb[(size_t)3 * i + 1], d_rgb[(size_t)3 * i + 2], smv, has_skin,
                           p_norm, p_int, is_linear, hist, shist, dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
}

static __global__ void fdit_ab_measure_kernel_sol(const float* d_rgb, const float* d_skin, const float* d_roi,
                                                  size_t npx, float p_norm, int p_int, int is_linear, int use_vec,
                                                  unsigned* g_hist_global, unsigned* g_hist_skin,
                                                  double* g_acc_part, unsigned* g_cnt_part) {
    __shared__ unsigned hist[1024];
    __shared__ unsigned shist[1024];
    __shared__ double s_red[3][8];   /* tiny warp-sum staging: ZERO FP64 SMEM atomicAdd */
    __shared__ unsigned s_cnt[2][8];

    const unsigned tid = threadIdx.x;
    for (unsigned k = tid; k < 1024u; k += blockDim.x) hist[k] = 0u;
    if (d_skin != nullptr) { /* unmasked: skin histogram zero/flush overhead is exactly 0 */
        for (unsigned k = tid; k < 1024u; k += blockDim.x) shist[k] = 0u;
    }
    __syncthreads();

    const bool has_skin = (d_skin != nullptr);
    const bool has_roi = (d_roi != nullptr);
    double dar = 0.0, dag = 0.0, dab = 0.0;   /* FP64 chunk sums -> registers */
    float far = 0.0f, fag = 0.0f, fab = 0.0f; /* FP32 chunk accumulators */
    unsigned fvalid = 0u;
    unsigned cnt = 0u, csk = 0u;              /* exact per-thread counts */

    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if (use_vec != 0) {
        /* Coalesced 4-pixel float4 reads: one group = 12 floats = three LDG.128. */
        const size_t ngroups = npx >> 2;
        const float4* rgb4 = reinterpret_cast<const float4*>(d_rgb);
        for (size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; g < ngroups; g += stride) {
            const size_t i0 = g << 2;
            bool roi_all = true;
            if (has_roi) { /* check all 4 ROI masks together before any RGB load */
                roi_all = (fdit_ab_sanitize(d_roi[i0]) > 0.5f) && (fdit_ab_sanitize(d_roi[i0 + 1]) > 0.5f) &&
                          (fdit_ab_sanitize(d_roi[i0 + 2]) > 0.5f) && (fdit_ab_sanitize(d_roi[i0 + 3]) > 0.5f);
            }
            if (!roi_all) { /* mixed/out-of-ROI group: per-pixel scalar handling skips out-of-ROI loads */
                for (int k = 0; k < 4; ++k) {
                    ab_measure_px_ptr_sol(d_rgb, d_skin, d_roi, i0 + static_cast<size_t>(k), has_roi, has_skin,
                                          p_norm, p_int, is_linear, hist, shist,
                                          dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
                }
                continue;
            }
            const float4 a = rgb4[3 * g], b = rgb4[3 * g + 1], c = rgb4[3 * g + 2];
            const float sm0 = has_skin ? d_skin[i0] : 0.0f;
            const float sm1 = has_skin ? d_skin[i0 + 1] : 0.0f;
            const float sm2 = has_skin ? d_skin[i0 + 2] : 0.0f;
            const float sm3 = has_skin ? d_skin[i0 + 3] : 0.0f;
            ab_measure_px_vals_sol(a.x, a.y, a.z, sm0, has_skin, p_norm, p_int, is_linear, hist, shist,
                                   dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
            ab_measure_px_vals_sol(a.w, b.x, b.y, sm1, has_skin, p_norm, p_int, is_linear, hist, shist,
                                   dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
            ab_measure_px_vals_sol(b.z, b.w, c.x, sm2, has_skin, p_norm, p_int, is_linear, hist, shist,
                                   dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
            ab_measure_px_vals_sol(c.y, c.z, c.w, sm3, has_skin, p_norm, p_int, is_linear, hist, shist,
                                   dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
        }
        /* Scalar tail: block 0 handles the up-to-3 leftover pixels. */
        const size_t tail_start = ngroups << 2;
        if (blockIdx.x == 0u && tid < (npx - tail_start)) {
            ab_measure_px_ptr_sol(d_rgb, d_skin, d_roi, tail_start + tid, has_roi, has_skin,
                                  p_norm, p_int, is_linear, hist, shist,
                                  dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
        }
    } else {
        /* Unaligned fallback: scalar grid-stride with ROI-first skipping. */
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < npx; i += stride) {
            ab_measure_px_ptr_sol(d_rgb, d_skin, d_roi, i, has_roi, has_skin,
                                  p_norm, p_int, is_linear, hist, shist,
                                  dar, dag, dab, far, fag, fab, fvalid, cnt, csk);
        }
    }

    /* Final FP32 chunk flush into the FP64 accumulators. */
    dar += far; dag += fag; dab += fab;

    /* Stage 1: warp-shuffle reduction (__shfl_down_sync with +=). */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dar += __shfl_down_sync(0xffffffffu, dar, off);
        dag += __shfl_down_sync(0xffffffffu, dag, off);
        dab += __shfl_down_sync(0xffffffffu, dab, off);
        cnt += __shfl_down_sync(0xffffffffu, cnt, off);
        csk += __shfl_down_sync(0xffffffffu, csk, off);
    }
    const unsigned lane = tid & 31u, wid = tid >> 5u;
    if (lane == 0u) { /* Stage 2: tiny SMEM staging of the 8 warp sums (no FP64 atomics) */
        s_red[0][wid] = dar; s_red[1][wid] = dag; s_red[2][wid] = dab;
        s_cnt[0][wid] = cnt; s_cnt[1][wid] = csk;
    }
    __syncthreads();
    if (tid == 0u) { /* single thread writes the deterministic per-block partials */
        double sr0 = 0.0, sr1 = 0.0, sr2 = 0.0;
        unsigned sc0 = 0u, sc1 = 0u;
        #pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) {
            sr0 += s_red[0][w]; sr1 += s_red[1][w]; sr2 += s_red[2][w];
            sc0 += s_cnt[0][w]; sc1 += s_cnt[1][w];
        }
        g_acc_part[(size_t)blockIdx.x * 3u + 0u] = sr0;
        g_acc_part[(size_t)blockIdx.x * 3u + 1u] = sr1;
        g_acc_part[(size_t)blockIdx.x * 3u + 2u] = sr2;
        g_cnt_part[(size_t)blockIdx.x * 2u + 0u] = sc0;
        g_cnt_part[(size_t)blockIdx.x * 2u + 1u] = sc1;
    }
    __syncthreads();

    /* Histogram flush: integer atomics are order-independent => bitwise deterministic. */
    for (unsigned k = tid; k < 1024u; k += blockDim.x) {
        if (hist[k] != 0u) atomicAdd(g_hist_global + k, hist[k]);
        if (has_skin && shist[k] != 0u) atomicAdd(g_hist_skin + k, shist[k]);
    }
}

/* ================================================================== */
/* Speed-of-Light apply kernels: coalesced float4 vector path + clean  */
/* scalar fallback. NO __restrict__ on src/dst (in-place dst==src is   */
/* allowed and bitwise-identical to out-of-place).                     */
/* ================================================================== */

/* Per-pixel apply math mirroring the legacy pipeline exactly, with SFU transfer
 * helpers, host-precomputed inv_skin_span and the has_toe gate (toe_offset==0
 * adds an exact +-0.0 that never changes any bit). */
__device__ __forceinline__ void ab_apply_core_sol(float sr_, float sg_, float sb_, float smv, bool has_skin,
                                                  float sc0, float sc1, float sc2, float toe_offset, int has_toe,
                                                  float skin_knee, float inv_skin_span, float opacity, int is_linear,
                                                  float& r_out, float& g_out, float& b_out) {
    const float or_ = fdit_ab_sanitize(sr_);
    const float og_ = fdit_ab_sanitize(sg_);
    const float ob_ = fdit_ab_sanitize(sb_);

    /* Work in linear light when the caller declared an sRGB-domain input. */
    float ir_ = or_, ig_ = og_, ib_ = ob_;
    if (!is_linear) { ir_ = ab_srgb_to_lin_sol(or_); ig_ = ab_srgb_to_lin_sol(og_); ib_ = ab_srgb_to_lin_sol(ob_); }

    /* Linear RGB * wb_gain[3] * exposure_scale (host pre-multiplies gain*exposure into sc*). */
    float r = ir_ * sc0;
    float g = ig_ * sc1;
    float b = ib_ * sc2;

    /* Smooth per-channel toe clearance: toe_offset * smoothstep(0.35, 0.0, y)^2. */
    if (has_toe != 0) {
        const float y_toe = fdit_ab_luma(r, g, b);
        float t = (y_toe - 0.35f) * (-1.0f / 0.35f);
        t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        const float ss = t * t * (3.0f - 2.0f * t);
        const float add = toe_offset * ss * ss;
        r += add; g += add; b += add;
        if (r < 0.0f) r = 0.0f;
        if (g < 0.0f) g = 0.0f;
        if (b < 0.0f) b = 0.0f;
    }

    /* Skin-gated hyperbolic highlight compression preserving RGB chromaticity ratio. */
    if (has_skin) {
        const float sm = fdit_ab_sanitize(smv);
        if (sm > 0.0f) {
            const float y2 = fdit_ab_luma(r, g, b);
            if (y2 > skin_knee) {
                const float d = y2 - skin_knee;
                const float f = d / (1.0f + d * inv_skin_span); /* asymptotes to skin_ceil */
                const float yn = skin_knee + f;
                float rho = yn / y2;                /* uniform scale keeps chromaticity ratios exact */
                rho = 1.0f + sm * (rho - 1.0f);     /* smooth mask gating */
                r *= rho; g *= rho; b *= rho;
            }
        }
    }

    /* Blend with opacity against the decoded source; re-encode to sRGB domain; clamp [0,1]. */
    r = ir_ + opacity * (r - ir_);
    g = ig_ + opacity * (g - ig_);
    b = ib_ + opacity * (b - ib_);
    if (!is_linear) { r = ab_lin_to_srgb_sol(r); g = ab_lin_to_srgb_sol(g); b = ab_lin_to_srgb_sol(b); }
    r_out = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
    g_out = g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
    b_out = b < 0.0f ? 0.0f : (b > 1.0f ? 1.0f : b);
}

static __global__ void fdit_ab_apply_kernel_sol_vec(const float* src, const float* skin, const float* protect, float* dst,
                                                    size_t ngroups, size_t npx,
                                                    float sc0, float sc1, float sc2, float toe_offset, int has_toe,
                                                    float skin_knee, float inv_skin_span, float protect_thresh,
                                                    float opacity, int is_linear) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool op_locked = (opacity <= 0.0f);

    for (size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < ngroups; g += stride) {
        const size_t i0 = g << 2;
        const size_t o = g * 12u;

        /* Per-pixel locked determination (protect >= thresh or opacity <= 0). */
        bool lck[4];
        int nlocked = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            lck[k] = op_locked || (protect != nullptr && fdit_ab_sanitize(protect[i0 + static_cast<size_t>(k)]) >= protect_thresh);
            nlocked += lck[k] ? 1 : 0;
        }

        if (nlocked == 4) { /* fully locked group: strict uint32 bit-copy via three uint4 LDG/STG */
            if (dst != src) {
                const uint4* s4 = reinterpret_cast<const uint4*>(src);
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                d4[3 * g] = s4[3 * g]; d4[3 * g + 1] = s4[3 * g + 1]; d4[3 * g + 2] = s4[3 * g + 2];
            }
            continue; /* dst == src: never overwrite passthrough pixels */
        }

        /* Coalesced 4-pixel load: three LDG.128 covering the 12 source floats. */
        const float4 a = reinterpret_cast<const float4*>(src)[3 * g];
        const float4 b = reinterpret_cast<const float4*>(src)[3 * g + 1];
        const float4 c = reinterpret_cast<const float4*>(src)[3 * g + 2];
        float rr[4], rg[4], rb[4], oo_r[4], oo_g[4], oo_b[4];
        rr[0] = a.x; rg[0] = a.y; rb[0] = a.z; rr[1] = a.w;
        rg[1] = b.x; rb[1] = b.y; rr[2] = b.z; rg[2] = b.w;
        rb[2] = c.x; rr[3] = c.y; rg[3] = c.z; rb[3] = c.w;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (lck[k]) {
                oo_r[k] = rr[k]; oo_g[k] = rg[k]; oo_b[k] = rb[k]; /* raw-bit passthrough */
            } else {
                const float smv = (skin != nullptr) ? skin[i0 + static_cast<size_t>(k)] : 0.0f;
                ab_apply_core_sol(rr[k], rg[k], rb[k], smv, skin != nullptr, sc0, sc1, sc2, toe_offset, has_toe,
                                  skin_knee, inv_skin_span, opacity, is_linear, oo_r[k], oo_g[k], oo_b[k]);
            }
        }

        if (dst == src && nlocked != 0) {
            /* In-place mixed group: store ONLY unlocked pixels — never touch locked ones. */
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (!lck[k]) { dst[o + static_cast<size_t>(3 * k)] = oo_r[k]; dst[o + static_cast<size_t>(3 * k) + 1u] = oo_g[k]; dst[o + static_cast<size_t>(3 * k) + 2u] = oo_b[k]; }
            }
        } else { /* three STG.128 repacking the processed (or raw-bit) floats */
            float4* d4 = reinterpret_cast<float4*>(dst);
            d4[3 * g]     = make_float4(oo_r[0], oo_g[0], oo_b[0], oo_r[1]);
            d4[3 * g + 1] = make_float4(oo_g[1], oo_b[1], oo_r[2], oo_g[2]);
            d4[3 * g + 2] = make_float4(oo_b[2], oo_r[3], oo_g[3], oo_b[3]);
        }
    }

    /* Scalar tail: block 0 handles the up-to-3 leftover pixels. */
    const size_t tail_start = ngroups << 2;
    if (blockIdx.x == 0u && threadIdx.x < (npx - tail_start)) {
        const size_t i = tail_start + threadIdx.x;
        const size_t o = i * 3u;
        const bool locked = op_locked || (protect != nullptr && fdit_ab_sanitize(protect[i]) >= protect_thresh);
        if (locked) {
            if (dst != src) {
                uint32_t* d = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
                d[o] = s[o]; d[o + 1] = s[o + 1]; d[o + 2] = s[o + 2];
            }
        } else {
            const float smv = (skin != nullptr) ? skin[i] : 0.0f;
            float r, g, b;
            ab_apply_core_sol(src[o], src[o + 1], src[o + 2], smv, skin != nullptr, sc0, sc1, sc2, toe_offset, has_toe,
                              skin_knee, inv_skin_span, opacity, is_linear, r, g, b);
            dst[o] = r; dst[o + 1] = g; dst[o + 2] = b;
        }
    }
}

static __global__ void fdit_ab_apply_kernel_sol_scalar(const float* src, const float* skin, const float* protect, float* dst,
                                                       size_t npx,
                                                       float sc0, float sc1, float sc2, float toe_offset, int has_toe,
                                                       float skin_knee, float inv_skin_span, float protect_thresh,
                                                       float opacity, int is_linear) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool op_locked = (opacity <= 0.0f);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const size_t o = i * 3u;
        const bool locked = op_locked || (protect != nullptr && fdit_ab_sanitize(protect[i]) >= protect_thresh);
        if (locked) { /* exact 0-ULP passthrough guarded by dst != src */
            if (dst != src) {
                uint32_t* d = reinterpret_cast<uint32_t*>(dst);
                const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
                d[o] = s[o]; d[o + 1] = s[o + 1]; d[o + 2] = s[o + 2];
            }
            continue;
        }
        const float smv = (skin != nullptr) ? skin[i] : 0.0f;
        float r, g, b;
        ab_apply_core_sol(src[o], src[o + 1], src[o + 2], smv, skin != nullptr, sc0, sc1, sc2, toe_offset, has_toe,
                          skin_knee, inv_skin_span, opacity, is_linear, r, g, b);
        dst[o] = r; dst[o + 1] = g; dst[o + 2] = b;
    }
}

/* ================================================================== */
/* Wave FD-W30v Speed-of-Light host paths.                             */
/* ================================================================== */

#define FDIT_AB_GRID_MAX_SOL   512u
#define FDIT_AB_ACC_BYTES_SOL  (FDIT_AB_GRID_MAX_SOL * 3u * sizeof(double))   /* 12288 B per-block FP64 partials */
#define FDIT_AB_CNT_BYTES_SOL  (FDIT_AB_GRID_MAX_SOL * 2u * sizeof(unsigned)) /* 4096 B  per-block count partials */
#define FDIT_AB_HIST_BYTES_SOL (2u * 1024u * sizeof(unsigned))                /* 8192 B  global+skin histograms */
#define FDIT_AB_SCRATCH_SOL_BYTES (FDIT_AB_ACC_BYTES_SOL + FDIT_AB_CNT_BYTES_SOL + FDIT_AB_HIST_BYTES_SOL) /* 24576 B */

static int fdit_ab_solve_sol(const float* d_rgb_hwc, const float* d_skin_mask_opt, const float* d_roi_mask_opt,
                             size_t npx, const FditAutoBalanceTargets* targets, FditAutoBalanceSolution* out_host_sol,
                             cudaStream_t stream) {
    /* Mutex held across the ENTIRE memset + kernel launch + D2H copy + sync so concurrent callers on
     * other streams never share the scratch pool. Device scratch and pinned host staging are allocated
     * ONCE per process under the mutex and freed by the atexit hook: zero per-call VRAM churn/leak. */
    std::lock_guard<std::mutex> lock(g_fdit_ab_mutex);

    if (g_fdit_ab_scratch_sol == nullptr) {
        const cudaError_t a_err = cudaMalloc(reinterpret_cast<void**>(&g_fdit_ab_scratch_sol), FDIT_AB_SCRATCH_SOL_BYTES);
        if (a_err != cudaSuccess || g_fdit_ab_scratch_sol == nullptr) return -2;
    }
    if (g_fdit_ab_pin_sol == nullptr) {
        void* np = nullptr;
        if (cudaHostAlloc(&np, FDIT_AB_SCRATCH_SOL_BYTES, cudaHostAllocDefault) == cudaSuccess && np != nullptr) {
            g_fdit_ab_pin_sol = np;                                             /* freed by the atexit hook */
            g_fdit_ab_pin_pinned = 1;
        } else {
            np = std::malloc(FDIT_AB_SCRATCH_SOL_BYTES);                        /* pageable fallback */
            if (np == nullptr) return -2;
            g_fdit_ab_pin_sol = np;
            g_fdit_ab_pin_pinned = 0;
        }
    }

    unsigned char* scratch = g_fdit_ab_scratch_sol;
    double* g_acc_part = reinterpret_cast<double*>(scratch);                                        /* @0     */
    unsigned* g_cnt_part = reinterpret_cast<unsigned*>(scratch + FDIT_AB_ACC_BYTES_SOL);             /* @12288 */
    unsigned* g_hist_global = reinterpret_cast<unsigned*>(scratch + FDIT_AB_ACC_BYTES_SOL + FDIT_AB_CNT_BYTES_SOL); /* @16384 */
    unsigned* g_hist_skin = reinterpret_cast<unsigned*>(scratch + FDIT_AB_ACC_BYTES_SOL + FDIT_AB_CNT_BYTES_SOL + 4096u); /* @20480 */

    int rc = 0;
    do {
        if (cudaMemsetAsync(scratch, 0, FDIT_AB_SCRATCH_SOL_BYTES, stream) != cudaSuccess) { rc = -2; break; }

        unsigned grid = static_cast<unsigned>((npx + 255u) / 256u);
        if (grid > FDIT_AB_GRID_MAX_SOL) grid = FDIT_AB_GRID_MAX_SOL; /* SoL: up to 512 CTAs vs legacy 256 */
        if (grid == 0u) grid = 1u;

        /* Host-side exact integer p-norm detection: {1..6} -> multiply chain; else SFU exp2/log2. */
        int p_int = 0;
        const float pn = targets->wb_p_norm;
        if (pn == 1.0f) p_int = 1; else if (pn == 2.0f) p_int = 2; else if (pn == 3.0f) p_int = 3;
        else if (pn == 4.0f) p_int = 4; else if (pn == 5.0f) p_int = 5; else if (pn == 6.0f) p_int = 6;

        const int use_vec = ((((uintptr_t)d_rgb_hwc) & 15u) == 0u) ? 1 : 0;

        fdit_ab_measure_kernel_sol<<<grid, 256, 0, stream>>>(d_rgb_hwc, d_skin_mask_opt, d_roi_mask_opt, npx,
                                                             pn, p_int, targets->input_is_linear, use_vec,
                                                             g_hist_global, g_hist_skin, g_acc_part, g_cnt_part);
        if (cudaGetLastError() != cudaSuccess) { rc = -2; break; }

        /* ONE D2H into the persistent pinned staging buffer + ONE stream sync. */
        if (cudaMemcpyAsync(g_fdit_ab_pin_sol, scratch, FDIT_AB_SCRATCH_SOL_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) { rc = -2; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { rc = -2; break; }

        const unsigned char* pin = static_cast<const unsigned char*>(g_fdit_ab_pin_sol);
        const double* acc_part = reinterpret_cast<const double*>(pin);
        const unsigned* cnt_part = reinterpret_cast<const unsigned*>(pin + FDIT_AB_ACC_BYTES_SOL);
        const unsigned* hist_g = reinterpret_cast<const unsigned*>(pin + FDIT_AB_ACC_BYTES_SOL + FDIT_AB_CNT_BYTES_SOL);
        const unsigned* hist_s = reinterpret_cast<const unsigned*>(pin + FDIT_AB_ACC_BYTES_SOL + FDIT_AB_CNT_BYTES_SOL + 4096u);

        /* Deterministic host-side sum of the per-block partials: guarantees bitwise determinism on
         * repeated calls AND avoids any FP64 global atomicAdd in the kernel. */
        double acc[3] = {0.0, 0.0, 0.0};
        unsigned long long valid_pixels = 0ull, skin_pixels = 0ull;
        for (unsigned b = 0u; b < grid; ++b) {
            acc[0] += acc_part[(size_t)b * 3u + 0u];
            acc[1] += acc_part[(size_t)b * 3u + 1u];
            acc[2] += acc_part[(size_t)b * 3u + 2u];
            valid_pixels += cnt_part[(size_t)b * 2u + 0u];
            skin_pixels += cnt_part[(size_t)b * 2u + 1u];
        }
        if (valid_pixels == 0ull) { rc = -2; break; } /* no ROI-valid pixels to measure */

        /* --- Shades-of-Gray WB: Minkowski p-norm channel means -> geometric-mean-neutral gains --- */
        const double p = static_cast<double>(targets->wb_p_norm);
        const double n_inv = 1.0 / static_cast<double>(valid_pixels);
        double m[3];
        for (int c = 0; c < 3; ++c) m[c] = pow(acc[c] * n_inv, 1.0 / p);
        const double gm = cbrt(m[0] * m[1] * m[2]);
        const double lo = 1.0 / static_cast<double>(targets->max_wb_gain);
        const double hi = static_cast<double>(targets->max_wb_gain);
        const double s_wb = static_cast<double>(targets->wb_strength);
        FditAutoBalanceSolution sol;
        if (!(gm > 1e-8)) { /* degenerate (all-black ROI): neutral WB fallback */
            sol.wb_gain[0] = sol.wb_gain[1] = sol.wb_gain[2] = 1.0f;
        } else {
            double base[3];
            for (int c = 0; c < 3; ++c) {
                base[c] = gm / m[c];               /* INVERT the cast: an over-bright channel gets gain < 1 */
                if (base[c] < lo) base[c] = lo;    /* clamp per-channel ratio ... */
                if (base[c] > hi) base[c] = hi;    /* ... then renormalize so geo-mean stays exactly 1.0 */
            }
            const double gmn = cbrt(base[0] * base[1] * base[2]);
            if (gmn > 1e-12) { for (int c = 0; c < 3; ++c) base[c] /= gmn; }
            for (int c = 0; c < 3; ++c) sol.wb_gain[c] = static_cast<float>(pow(base[c], s_wb));
        }

        /* --- Exact quantiles from the 1024-bin histogram --- */
        const double p05_meas = fdit_ab_quantile(hist_g, valid_pixels, 0.005);
        const double p50_meas = fdit_ab_quantile(hist_g, valid_pixels, 0.5);
        const double p95_skin_meas = (skin_pixels > 0ull) ? fdit_ab_quantile(hist_s, skin_pixels, 0.95)
                                                          : fdit_ab_quantile(hist_g, valid_pixels, 0.95);

        /* --- Exposure: log2 key error clamped to +-max_ev_shift stops --- */
        double ev = log2(static_cast<double>(targets->target_p50_luma) / std::max(p50_meas, 1e-6));
        const double ev_cap = static_cast<double>(targets->max_ev_shift);
        if (ev > ev_cap) ev = ev_cap;
        if (ev < -ev_cap) ev = -ev_cap;
        sol.exposure_scale = static_cast<float>(exp2(ev));

        /* --- Toe clearance: close the shadow-floor deficit left by the exposure scale. Compensate the ss^2
         * gate evaluated AT the measured shadow quantile y05 (kernel applies toe_offset * smoothstep(0.35, 0.0, y)^2),
         * clamped so very dark frames never over-scale the offset. --- */
        double tt = (p05_meas - 0.35) * (-1.0 / 0.35); /* smoothstep(0.35 -> 0.0) parameterization */
        if (tt < 0.0) tt = 0.0; else if (tt > 1.0) tt = 1.0;
        const double ssq = tt * tt * (3.0 - 2.0 * tt);
        double comp = ssq * ssq; /* matches the kernel's ss^2 gate at y = p05 */
        if (comp < 0.25) comp = 0.25;
        if (comp > 1.0) comp = 1.0;
        double toe = (static_cast<double>(targets->target_p05_luma) - p05_meas * static_cast<double>(sol.exposure_scale)) / comp;
        if (toe > 0.35) toe = 0.35;
        if (toe < -0.35) toe = -0.35;
        sol.toe_offset = static_cast<float>(toe);

        /* --- Skin hyperbolic ceiling: knee below target p95 skin, ceil == target --- */
        double knee = static_cast<double>(targets->target_p95_skin) * 0.85;
        if (knee < 0.25) knee = 0.25;
        if (knee > 0.88) knee = 0.88;
        double ceil_ = static_cast<double>(targets->target_p95_skin);
        if (ceil_ < knee + 0.01) ceil_ = knee + 0.01;
        if (ceil_ > 0.98) ceil_ = 0.98;
        sol.skin_knee = static_cast<float>(knee);
        sol.skin_ceil = static_cast<float>(ceil_);

        sol.measured_p05 = static_cast<float>(p05_meas);
        sol.measured_p50 = static_cast<float>(p50_meas);
        sol.measured_p95_skin = static_cast<float>(p95_skin_meas);
        sol.valid_pixels = static_cast<int32_t>(valid_pixels > 2147483647ull ? 2147483647ull : valid_pixels);
        sol.skin_pixels = static_cast<int32_t>(skin_pixels > 2147483647ull ? 2147483647ull : skin_pixels);

        *out_host_sol = sol;
    } while (false);

    return rc; /* allocate-once pool + pinned staging: zero per-call cudaMalloc/cudaFree churn, zero VRAM leak */
}

static int fdit_ab_apply_sol(const float* d_src_rgb_hwc, const float* d_skin_mask_opt, const float* d_protect_mask_opt,
                             float* d_dst_rgb_hwc, size_t npx, const FditAutoBalanceSolution* sol,
                             const FditAutoBalanceTargets* targets, cudaStream_t stream) {
    const size_t rgb_bytes = npx * 3u * sizeof(float);

    /* Guarded host-side opacity <= 0 fast path: the grade reduces to a bitwise-exact full-image
     * passthrough. In-place => zero launches, zero traffic; out-of-place => one D2D copy on the
     * caller's stream (exact 0-ULP, CUDA-Graph capture/replay safe). */
    if (targets->opacity <= 0.0f) {
        if (d_dst_rgb_hwc == d_src_rgb_hwc) return 0;
        const cudaError_t cerr = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, rgb_bytes, cudaMemcpyDeviceToDevice, stream);
        return (cerr == cudaSuccess) ? 0 : -2;
    }

    /* Host-precomputed Speed-of-Light params passed by value (zero extra launches). */
    const float sc0 = sol->wb_gain[0] * sol->exposure_scale;
    const float sc1 = sol->wb_gain[1] * sol->exposure_scale;
    const float sc2 = sol->wb_gain[2] * sol->exposure_scale;
    const float inv_skin_span = 1.0f / (sol->skin_ceil - sol->skin_knee);
    const int has_toe = (sol->toe_offset != 0.0f) ? 1 : 0;

    const size_t ngroups = npx >> 2;
    if ((((uintptr_t)d_src_rgb_hwc) & 15u) == 0u && (((uintptr_t)d_dst_rgb_hwc) & 15u) == 0u && ngroups > 0u) {
        /* Coalesced float4 vector path: grid capped at min(n_items/256, 65535) — fixes legacy's
         * 256-CTA under-saturation on large frames. */
        unsigned grid = static_cast<unsigned>((ngroups + 255u) / 256u);
        if (grid > 65535u) grid = 65535u;
        if (grid == 0u) grid = 1u;
        fdit_ab_apply_kernel_sol_vec<<<grid, 256, 0, stream>>>(d_src_rgb_hwc, d_skin_mask_opt, d_protect_mask_opt,
                                                               d_dst_rgb_hwc, ngroups, npx, sc0, sc1, sc2,
                                                               sol->toe_offset, has_toe, sol->skin_knee, inv_skin_span,
                                                               targets->protect_thresh, targets->opacity,
                                                               targets->input_is_linear);
    } else {
        /* Clean scalar fallback for unaligned pointers / sub-4-pixel frames. */
        unsigned grid = static_cast<unsigned>((npx + 255u) / 256u);
        if (grid > 65535u) grid = 65535u;
        if (grid == 0u) grid = 1u;
        fdit_ab_apply_kernel_sol_scalar<<<grid, 256, 0, stream>>>(d_src_rgb_hwc, d_skin_mask_opt, d_protect_mask_opt,
                                                                  d_dst_rgb_hwc, npx, sc0, sc1, sc2,
                                                                  sol->toe_offset, has_toe, sol->skin_knee, inv_skin_span,
                                                                  targets->protect_thresh, targets->opacity,
                                                                  targets->input_is_linear);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2; /* zero internal cudaMalloc: CUDA-Graph capture safe */
}

/* ================================================================== */
/* Public C API                                                        */
/* ================================================================== */

FDIT_API void fdit_auto_balance_default_targets(FditAutoBalanceTargets* out_t) {
    if (out_t == nullptr) return; /* NULL-safe no-op */
    out_t->target_p05_luma = 0.008f;
    out_t->target_p50_luma = 0.42f;
    out_t->target_p95_skin = 0.74f;
    out_t->wb_strength = 0.65f;
    out_t->wb_p_norm = 4.0f;
    out_t->max_ev_shift = 1.5f;
    out_t->max_wb_gain = 1.35f;
    out_t->protect_thresh = 0.999f;
    out_t->opacity = 1.0f;
    out_t->input_is_linear = 0;
    out_t->reserved0 = 0;
    out_t->reserved1 = 0;
}

FDIT_API int32_t fdit_auto_balance_solve_f32(const float* d_rgb_hwc, const float* d_skin_mask_opt,
                                             const float* d_roi_mask_opt, int32_t width, int32_t height,
                                             const FditAutoBalanceTargets* targets,
                                             FditAutoBalanceSolution* out_host_sol, cudaStream_t stream) {
    if (d_rgb_hwc == nullptr || targets == nullptr || out_host_sol == nullptr) return -1;
    if (fdit_ab_dims_overflow(width, height)) return -1;
    if (!fdit_ab_is_aligned4(d_rgb_hwc) || !fdit_ab_is_aligned4(targets) || !fdit_ab_is_aligned4(out_host_sol)) return -1;
    if (d_skin_mask_opt != nullptr && !fdit_ab_is_aligned4(d_skin_mask_opt)) return -1;
    if (d_roi_mask_opt != nullptr && !fdit_ab_is_aligned4(d_roi_mask_opt)) return -1;

    const int vtargets = fdit_ab_validate_targets(targets);
    if (vtargets != 0) return vtargets;

    const size_t npx = static_cast<size_t>(width) * static_cast<size_t>(height);

    /* Dynamic per-call env opt-out: FDIT_AUTO_BALANCE_LEGACY=1 selects the untouched legacy
     * measure kernel; unset or any other value selects the Wave FD-W30v Speed-of-Light path. */
    const char* legacy_env = std::getenv("FDIT_AUTO_BALANCE_LEGACY");
    if (legacy_env == nullptr || strcmp(legacy_env, "1") != 0) {
        return fdit_ab_solve_sol(d_rgb_hwc, d_skin_mask_opt, d_roi_mask_opt, npx, targets, out_host_sol, stream);
    }

    /* Hold the mutex across the ENTIRE scratch memset + kernel launch + D2H copy + sync so concurrent callers on
     * other streams never share the scratch buffer. All device work is async on `stream`; the final sync makes the
     * D2H result visible before the host solve. Scratch is allocated ONCE per process under the mutex and kept for
     * the process lifetime: zero per-call cudaMalloc/cudaFree churn and zero per-call VRAM leak. */
    std::lock_guard<std::mutex> lock(g_fdit_ab_mutex);

    if (g_fdit_ab_scratch == nullptr) {
        const cudaError_t a_err = cudaMalloc(reinterpret_cast<void**>(&g_fdit_ab_scratch), FDIT_AB_SCRATCH_BYTES);
        if (a_err != cudaSuccess || g_fdit_ab_scratch == nullptr) return -2;
    }
    unsigned char* scratch = g_fdit_ab_scratch;

    double* g_acc = reinterpret_cast<double*>(scratch);                       /* @0   */
    unsigned* g_hist_global = reinterpret_cast<unsigned*>(scratch + 32);      /* @32  */
    unsigned* g_hist_skin = reinterpret_cast<unsigned*>(scratch + 32 + 4096); /* @4128 */
    unsigned* g_cnt = reinterpret_cast<unsigned*>(scratch + 32 + 8192);       /* @8224: valid, skin */

    int rc = 0;
    do {
        if (cudaMemsetAsync(scratch, 0, FDIT_AB_SCRATCH_BYTES, stream) != cudaSuccess) { rc = -2; break; }

        unsigned grid = static_cast<unsigned>((npx + 255u) / 256u);
        if (grid > 256u) grid = 256u; /* contract: <= 256 grid-stride CTAs */
        if (grid == 0u) grid = 1u;
        fdit_ab_measure_kernel<<<grid, 256, 0, stream>>>(d_rgb_hwc, d_skin_mask_opt, d_roi_mask_opt, npx,
                                                         targets->wb_p_norm, targets->input_is_linear, g_hist_global,
                                                         g_hist_skin, g_acc, g_cnt);
        if (cudaGetLastError() != cudaSuccess) { rc = -2; break; }

        unsigned char host_buf[FDIT_AB_SCRATCH_BYTES];
        if (cudaMemcpyAsync(host_buf, scratch, FDIT_AB_SCRATCH_BYTES, cudaMemcpyDeviceToHost, stream) != cudaSuccess) { rc = -2; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { rc = -2; break; }

        const unsigned* cnt_host = reinterpret_cast<const unsigned*>(host_buf + 32 + 8192); /* @8224: valid, skin */
        const unsigned long long valid_pixels = static_cast<unsigned long long>(cnt_host[0]);
        const unsigned long long skin_pixels = static_cast<unsigned long long>(cnt_host[1]);
        if (valid_pixels == 0ull) { rc = -2; break; } /* no ROI-valid pixels to measure */

        const double* acc = reinterpret_cast<const double*>(host_buf);
        const unsigned* hist_g = reinterpret_cast<const unsigned*>(host_buf + 32);
        const unsigned* hist_s = reinterpret_cast<const unsigned*>(host_buf + 32 + 4096);

        /* --- Shades-of-Gray WB: Minkowski p-norm channel means -> geometric-mean-neutral gains --- */
        const double p = static_cast<double>(targets->wb_p_norm);
        const double n_inv = 1.0 / static_cast<double>(valid_pixels);
        double m[3];
        for (int c = 0; c < 3; ++c) m[c] = pow(acc[c] * n_inv, 1.0 / p);
        const double gm = cbrt(m[0] * m[1] * m[2]);
        const double lo = 1.0 / static_cast<double>(targets->max_wb_gain);
        const double hi = static_cast<double>(targets->max_wb_gain);
        const double s_wb = static_cast<double>(targets->wb_strength);
        FditAutoBalanceSolution sol;
        if (!(gm > 1e-8)) { /* degenerate (all-black ROI): neutral WB fallback */
            sol.wb_gain[0] = sol.wb_gain[1] = sol.wb_gain[2] = 1.0f;
        } else {
            double base[3];
            for (int c = 0; c < 3; ++c) {
                base[c] = gm / m[c];               /* INVERT the cast: an over-bright channel gets gain < 1 */
                if (base[c] < lo) base[c] = lo;    /* clamp per-channel ratio ... */
                if (base[c] > hi) base[c] = hi;    /* ... then renormalize so geo-mean stays exactly 1.0 */
            }
            const double gmn = cbrt(base[0] * base[1] * base[2]);
            if (gmn > 1e-12) { for (int c = 0; c < 3; ++c) base[c] /= gmn; }
            for (int c = 0; c < 3; ++c) sol.wb_gain[c] = static_cast<float>(pow(base[c], s_wb));
        }

        /* --- Exact quantiles from the 1024-bin histogram --- */
        const double p05_meas = fdit_ab_quantile(hist_g, valid_pixels, 0.005);
        const double p50_meas = fdit_ab_quantile(hist_g, valid_pixels, 0.5);
        const double p95_skin_meas = (skin_pixels > 0ull) ? fdit_ab_quantile(hist_s, skin_pixels, 0.95)
                                                          : fdit_ab_quantile(hist_g, valid_pixels, 0.95);

        /* --- Exposure: log2 key error clamped to +-max_ev_shift stops --- */
        double ev = log2(static_cast<double>(targets->target_p50_luma) / std::max(p50_meas, 1e-6));
        const double ev_cap = static_cast<double>(targets->max_ev_shift);
        if (ev > ev_cap) ev = ev_cap;
        if (ev < -ev_cap) ev = -ev_cap;
        sol.exposure_scale = static_cast<float>(exp2(ev));

        /* --- Toe clearance: close the shadow-floor deficit left by the exposure scale. Compensate the ss^2
         * gate evaluated AT the measured shadow quantile y05 (kernel applies toe_offset * smoothstep(0.35, 0.0, y)^2),
         * clamped so very dark frames never over-scale the offset. --- */
        double tt = (p05_meas - 0.35) * (-1.0 / 0.35); /* smoothstep(0.35 -> 0.0) parameterization */
        if (tt < 0.0) tt = 0.0; else if (tt > 1.0) tt = 1.0;
        const double ssq = tt * tt * (3.0 - 2.0 * tt);
        double comp = ssq * ssq; /* matches the kernel's ss^2 gate at y = p05 */
        if (comp < 0.25) comp = 0.25;
        if (comp > 1.0) comp = 1.0;
        double toe = (static_cast<double>(targets->target_p05_luma) - p05_meas * static_cast<double>(sol.exposure_scale)) / comp;
        if (toe > 0.35) toe = 0.35;
        if (toe < -0.35) toe = -0.35;
        sol.toe_offset = static_cast<float>(toe);

        /* --- Skin hyperbolic ceiling: knee below target p95 skin, ceil == target --- */
        double knee = static_cast<double>(targets->target_p95_skin) * 0.85;
        if (knee < 0.25) knee = 0.25;
        if (knee > 0.88) knee = 0.88;
        double ceil_ = static_cast<double>(targets->target_p95_skin);
        if (ceil_ < knee + 0.01) ceil_ = knee + 0.01;
        if (ceil_ > 0.98) ceil_ = 0.98;
        sol.skin_knee = static_cast<float>(knee);
        sol.skin_ceil = static_cast<float>(ceil_);

        sol.measured_p05 = static_cast<float>(p05_meas);
        sol.measured_p50 = static_cast<float>(p50_meas);
        sol.measured_p95_skin = static_cast<float>(p95_skin_meas);
        sol.valid_pixels = static_cast<int32_t>(valid_pixels > 2147483647ull ? 2147483647ull : valid_pixels);
        sol.skin_pixels = static_cast<int32_t>(skin_pixels > 2147483647ull ? 2147483647ull : skin_pixels);

        *out_host_sol = sol;
    } while (false);

    return rc; /* process-lifetime scratch: zero per-call cudaMalloc/cudaFree churn, zero per-call VRAM leak */
}

FDIT_API int32_t fdit_auto_balance_apply_rgb_f32(const float* d_src_rgb_hwc, const float* d_skin_mask_opt,
                                                 const float* d_protect_mask_opt, float* d_dst_rgb_hwc,
                                                 int32_t width, int32_t height,
                                                 const FditAutoBalanceSolution* sol, const FditAutoBalanceTargets* targets,
                                                 cudaStream_t stream) {
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || sol == nullptr || targets == nullptr) return -1;
    if (fdit_ab_dims_overflow(width, height)) return -1;
    if (!fdit_ab_is_aligned4(d_src_rgb_hwc) || !fdit_ab_is_aligned4(d_dst_rgb_hwc) || !fdit_ab_is_aligned4(sol) ||
        !fdit_ab_is_aligned4(targets)) return -1;
    if (d_skin_mask_opt != nullptr && !fdit_ab_is_aligned4(d_skin_mask_opt)) return -1;
    if (d_protect_mask_opt != nullptr && !fdit_ab_is_aligned4(d_protect_mask_opt)) return -1;

    const size_t npx_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(float);
    const size_t rgb_bytes = npx_bytes * 3u;
    /* dst must not partially overlap src itself nor any mask buffer; full dst==src identity IS allowed (in-place). */
    if (fdit_ab_ranges_partial_overlap(d_src_rgb_hwc, rgb_bytes, d_dst_rgb_hwc, rgb_bytes)) return -1;
    if (d_skin_mask_opt != nullptr && fdit_ab_ranges_partial_overlap(d_dst_rgb_hwc, rgb_bytes, d_skin_mask_opt, npx_bytes)) return -1;
    if (d_protect_mask_opt != nullptr && fdit_ab_ranges_partial_overlap(d_dst_rgb_hwc, rgb_bytes, d_protect_mask_opt, npx_bytes)) return -1;

    const int vtargets = fdit_ab_validate_targets(targets);
    if (vtargets != 0) return vtargets;
    const int vsol = fdit_ab_validate_solution(sol);
    if (vsol != 0) return vsol;

    const size_t npx = static_cast<size_t>(width) * static_cast<size_t>(height);

    /* Dynamic per-call env opt-out: FDIT_AUTO_BALANCE_LEGACY=1 selects the untouched legacy
     * apply kernel; unset or any other value selects the Wave FD-W30v Speed-of-Light path. */
    const char* legacy_env = std::getenv("FDIT_AUTO_BALANCE_LEGACY");
    if (legacy_env == nullptr || strcmp(legacy_env, "1") != 0) {
        return fdit_ab_apply_sol(d_src_rgb_hwc, d_skin_mask_opt, d_protect_mask_opt, d_dst_rgb_hwc, npx, sol, targets, stream);
    }

    unsigned grid = static_cast<unsigned>((npx + 255u) / 256u);
    if (grid > 256u) grid = 256u;
    if (grid == 0u) grid = 1u;

    const float sc0 = sol->wb_gain[0] * sol->exposure_scale;
    const float sc1 = sol->wb_gain[1] * sol->exposure_scale;
    const float sc2 = sol->wb_gain[2] * sol->exposure_scale;

    fdit_ab_apply_kernel<<<grid, 256, 0, stream>>>(d_src_rgb_hwc, d_skin_mask_opt, d_protect_mask_opt, d_dst_rgb_hwc,
                                                   npx, sc0, sc1, sc2, sol->toe_offset, sol->skin_knee, sol->skin_ceil,
                                                   targets->protect_thresh, targets->opacity, targets->input_is_linear);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2; /* zero internal cudaMalloc: CUDA-Graph capture safe */
}
