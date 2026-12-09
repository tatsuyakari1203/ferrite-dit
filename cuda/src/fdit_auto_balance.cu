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
 */

#include "fdit_auto_balance.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <mutex>

/* ================================================================== */
/* Internal host helpers (static — never exported).                    */
/* ================================================================== */

static std::mutex g_fdit_ab_mutex;
static unsigned char* g_fdit_ab_scratch = nullptr; /* alloc-once process-lifetime scratch (zero per-call VRAM churn) */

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
