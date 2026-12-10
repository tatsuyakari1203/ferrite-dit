/* ============================================================================
 * fdit_skin_harmonize.cu -- Wave FD-W19c implementation.
 *
 * Pure-CUDA perceptual face-to-body skin tone harmonizer & redness
 * neutralizer working in Bjorn Ottosson OKLab space with exact 0-ULP
 * eyes/lips/jewelry protection via an optional protect mask.
 *
 *   - fdit_skin_measure_stats_f32: thread-register FP64 accumulators + block
 *     SMEM reduction + one atomicAdd per block per accumulator into a
 *     mutex-protected allocate-once device scratch (zero per-pixel global
 *     atomics, zero per-call allocations -> 0 B VRAM leak).
 *   - fdit_skin_harmonize_apply_f32: ZERO internal cudaMalloc/cudaMemcpy,
 *     fully CUDA-Graph safe; in-place dst==src allowed (no __restrict__ on
 *     src/dst); global shift vector precomputed on HOST and passed as kernel
 *     args; gamut-preserving chroma binary clamp (18 iterations).
 *   - All kernels are static __global__ at file scope OUTSIDE any anonymous
 *     namespace; every host helper is static so nm -g exports ONLY the three
 *     FDIT_API C symbols. Target: STACK:0 LOCAL:0 on sm_80 and sm_120.
 *
 * Wave FD-W30w Speed-of-Light overlay (selected when
 * FDIT_SKIN_HARMONIZE_LEGACY is unset or "0"; "1" keeps the untouched W19c
 * legacy kernels above, read dynamically on EVERY call on BOTH measure AND
 * apply):
 *   - sh_measure_kernel_sol: mask-first early-skip (no RGB load unless a mask
 *     hits), ONE OKLab evaluation shared when both masks hit, SFU exp2f/log2f
 *     sRGB + cbrt, FP32-chunked accumulators flushed into FP64 every 64 valid
 *     pixels, warp-shuffle tree reduction, exact deterministic per-block FP64
 *     partials with ZERO global atomicAdd, pinned host staging D2H freed via
 *     std::atexit.
 *   - sh_apply_kernel_sol_vec / sh_apply_kernel_sol_scalar: guarded no_stats
 *     D2D/no-op fast path on the host, coalesced 4-pixel float4/uint4 groups
 *     with a mask-first 4-lane all-passthrough skip, SFU sRGB/cbrt, exact
 *     hoisted Horner-form cubic gamut bisection, 0-ULP uint32 bit preservation.
 ==========================================================================*/

#include "fdit_skin_harmonize.h"

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <mutex>

/* ------------------------------------------------------------------ */
/* Device math helpers -- EXACT Bjorn Ottosson OKLab coefficients.    */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float sh_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float sh_smoothstep(float e0, float e1, float x) {
    float t = sh_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

/* sRGB <-> linear-light transfer (piecewise power law). */
static __device__ __forceinline__ float sh_srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f)
                           : powf((c + 0.055f) / 1.055f, 2.4f);
}

static __device__ __forceinline__ float sh_linear_to_srgb(float c) {
    return (c <= 0.0031308f) ? (12.92f * c)
                             : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

/* Linear-light RGB -> OKLab (M1 -> cube root -> M2), scalar literals exact. */
static __device__ __forceinline__ void sh_oklab_from_linear(
    float r, float g, float b, float& L, float& a, float& oob) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l);
    const float mc = cbrtf(m);
    const float sc = cbrtf(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    oob = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* OKLab -> linear-light RGB (inverse M2 -> cube -> inverse M1). */
static __device__ __forceinline__ void sh_linear_from_oklab(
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
/* Measure kernel: FP64 thread accumulators + SMEM block reduction +  */
/* one atomicAdd per block per accumulator into g_scratch (double[12]):*/
/*   [0..3] face sum w*L / w*a / w*b / w ; [4..7] body same ;         */
/*   [8] face count ; [9] body count (as double).                     */
/* ------------------------------------------------------------------ */

#define SH_MEASURE_BLOCK 256
#define SH_SCRATCH_N 12

static __global__ void sh_measure_kernel(
    const float* __restrict__ rgb, const float* __restrict__ fmask,
    const float* __restrict__ bmask, int npx, float thr, int linear_in,
    double* scratch) {
    __shared__ double red[SH_SCRATCH_N][SH_MEASURE_BLOCK];

    double fwl = 0.0, fwa = 0.0, fwb = 0.0, fw = 0.0;
    double bwl = 0.0, bwa = 0.0, bwb = 0.0, bw = 0.0;
    double fc = 0.0, bc = 0.0;

    const int stride = gridDim.x * SH_MEASURE_BLOCK;
    for (int i = blockIdx.x * SH_MEASURE_BLOCK + threadIdx.x; i < npx; i += stride) {
        const size_t j = static_cast<size_t>(i);
        const float r = rgb[3 * j + 0];
        const float g = rgb[3 * j + 1];
        const float b = rgb[3 * j + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b)) continue;
        /* clamp to [0,1] BEFORE sRGB decode AND when input_is_linear==1:
         * huge finite inputs (e.g. 3e38f) would overflow powf -> Inf inside
         * OKLab; clamping first keeps every downstream value finite. */
        float lr = sh_clamp01(r), lg = sh_clamp01(g), lb = sh_clamp01(b);
        if (linear_in == 0) {
            lr = sh_srgb_to_linear(lr); lg = sh_srgb_to_linear(lg); lb = sh_srgb_to_linear(lb);
        }

        const float fm = fmask[i];
        if (isfinite(fm) && fm >= thr) {
            float L, a, oob;
            sh_oklab_from_linear(lr, lg, lb, L, a, oob);
            const double w = (double)sh_clamp01(fm);
            fwl += w * (double)L; fwa += w * (double)a; fwb += w * (double)oob;
            fw  += w; fc += 1.0;
        }
        const float bm = bmask[i];
        if (isfinite(bm) && bm >= thr) {
            float L, a, oob;
            sh_oklab_from_linear(lr, lg, lb, L, a, oob);
            const double w = (double)sh_clamp01(bm);
            bwl += w * (double)L; bwa += w * (double)a; bwb += w * (double)oob;
            bw  += w; bc += 1.0;
        }
    }

    red[0][threadIdx.x] = fwl; red[1][threadIdx.x] = fwa; red[2][threadIdx.x] = fwb;
    red[3][threadIdx.x] = fw;  red[4][threadIdx.x] = bwl; red[5][threadIdx.x] = bwa;
    red[6][threadIdx.x] = bwb; red[7][threadIdx.x] = bw;  red[8][threadIdx.x] = fc;
    red[9][threadIdx.x] = bc;  red[10][threadIdx.x] = 0.0; red[11][threadIdx.x] = 0.0;
    __syncthreads();

    for (int s = SH_MEASURE_BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
#pragma unroll
            for (int k = 0; k < SH_SCRATCH_N; ++k) red[k][threadIdx.x] += red[k][threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int k = 0; k < SH_SCRATCH_N; ++k) {
            if (red[k][0] != 0.0) atomicAdd(&scratch[k], red[k][0]);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Apply kernel params (passed by value -> CUDA-Graph safe).          */
/* ------------------------------------------------------------------ */

struct sh_apply_params {
    float da, db, dL;          /* host-precomputed clamped global shifts   */
    float face_a;              /* stats->face_a (for local redness tame)   */
    float redness_tame;        /* cfg->redness_tame                        */
    float shadow_guard_l;      /* cfg->shadow_guard_l                      */
    float highlight_guard_l;   /* cfg->highlight_guard_l                   */
    float protect_thresh;      /* cfg->protect_thresh                      */
    int32_t input_is_linear;   /* cfg->input_is_linear                     */
    int32_t no_stats;          /* stats->face_pixels<=0 || body_pixels<=0  */
};

static __global__ void sh_apply_kernel(
    const float* src, const float* __restrict__ bmask, const float* __restrict__ pmap,
    float* dst, int npx, sh_apply_params p) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const size_t o = 3u * static_cast<size_t>(i);

        /* --- exact 0-ULP passthrough conditions ---------------------- */
        const float sr = src[o + 0], sg2 = src[o + 1], sb = src[o + 2];
        bool passthrough = false;
        if (!isfinite(sr) || !isfinite(sg2) || !isfinite(sb)) passthrough = true; /* sanitize NaN/Inf */
        const float bm = bmask[i];
        if (!isfinite(bm) || bm <= 0.0f) passthrough = true;
        if (pmap != nullptr) {
            const float pm = pmap[i];
            if (isfinite(pm) && pm >= p.protect_thresh) passthrough = true;
        }
        if (p.no_stats) passthrough = true;

        if (passthrough) {           /* bit-for-bit copy, then done */
            if (dst != src) {
                /* raw uint32 copies: exact 0-ULP regardless of any float op */
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + o);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + o);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            } else {
                dst[o + 0] = sr; dst[o + 1] = sg2; dst[o + 2] = sb;
            }
            continue;
        }

        /* --- decode to linear light ---------------------------------- */
        /* clamp to [0,1] BEFORE sRGB decode AND when input_is_linear==1:
         * huge finite inputs (e.g. 3e38f) would overflow powf -> Inf; clamping
         * first keeps every downstream value finite. */
        float r = sh_clamp01(sr), g = sh_clamp01(sg2), b = sh_clamp01(sb);
        if (p.input_is_linear == 0) {
            r = sh_srgb_to_linear(r); g = sh_srgb_to_linear(g); b = sh_srgb_to_linear(b);
        }

        /* --- current OKLab of the pixel ------------------------------- */
        float L, a, bb;
        sh_oklab_from_linear(r, g, b, L, a, bb);

        /* --- tone envelope weight ------------------------------------- */
        const float env = sh_smoothstep(0.0f, p.shadow_guard_l, L) *
                         (1.0f - sh_smoothstep(p.highlight_guard_l, 1.0f, L));
        const float w = sh_clamp01(bm) * env;

        /* --- harmonized target ---------------------------------------- */
        const float excess_a = fmaxf(0.0f, a - p.face_a);
        const float a_new = a + w * (p.da - p.redness_tame * excess_a * 0.5f);
        const float b_new = bb + w * p.db;
        const float L_new = sh_clamp01(L + w * p.dL);

        /* --- gamut-preserving chroma binary clamp (18 iterations) ----- */
        float rr, gg, bbb;
        sh_linear_from_oklab(L_new, a_new, b_new, rr, gg, bbb);
        bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                   bbb >= 0.0f && bbb <= 1.0f);
        if (!ok) {
            float lo = 0.0f, hi = 1.0f;   /* lo always valid (achromatic) */
            for (int it = 0; it < 18; ++it) {
                const float t = 0.5f * (lo + hi);
                sh_linear_from_oklab(L_new, a_new * t, b_new * t, rr, gg, bbb);
                if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                    bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
            }
            sh_linear_from_oklab(L_new, a_new * lo, b_new * lo, rr, gg, bbb);
        }

        /* --- encode back & clamp to [0,1] ------------------------------ */
        if (p.input_is_linear == 0) {
            rr = sh_linear_to_srgb(rr); gg = sh_linear_to_srgb(gg); bbb = sh_linear_to_srgb(bbb);
        }
        dst[o + 0] = sh_clamp01(rr);
        dst[o + 1] = sh_clamp01(gg);
        dst[o + 2] = sh_clamp01(bbb);
    }
}

/* ================================================================== */
/* Wave FD-W30w Speed-of-Light path (selected when                  */
/* FDIT_SKIN_HARMONIZE_LEGACY is unset or "0"; "1" keeps the untouched */
/* W19c legacy kernels above).                                      */
/* ================================================================== */

/* ------------------------------------------------------------------ */
/* Zero-stack-frame SFU device math helpers (pure register arithmetic  */
/* -> 0 B stack frame & 0 B spills on sm_80 and sm_120).              */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float sh_srgb_to_linear_sol(float c) {
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    const float t = (c + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t));
}

static __device__ __forceinline__ float sh_linear_to_srgb_sol(float c) {
    if (c <= 0.0031308f) return 12.92f * c;
    return 1.055f * (sqrtf(c) * exp2f((-1.0f / 12.0f) * log2f(c))) - 0.055f;
}

static __device__ __forceinline__ float sh_cbrt_sol(float x) {
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0.0f;
    float y = exp2f((1.0f / 3.0f) * log2f(ax));
    const float y3 = y * y * y;
    y = y * (y3 + 2.0f * ax) / (2.0f * y3 + ax);
    return copysignf(y, x);
}

/* OKLab forward pass with the SFU cube root (identical M1/M2 coefficients). */
static __device__ __forceinline__ void sh_oklab_from_linear_sol(
    float r, float g, float b, float& L, float& a, float& oob) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = sh_cbrt_sol(l);
    const float mc = sh_cbrt_sol(m);
    const float sc = sh_cbrt_sol(s);
    L   = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    a   = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    oob = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* Warp-shuffle of a double via hi/lo int split (fixed deterministic tree). */
static __device__ __forceinline__ double sh_shfl_down_d(double v, int delta) {
    const int hi = __double2hiint(v);
    const int lo = __double2loint(v);
    return __hiloint2double(__shfl_down_sync(0xffffffffu, hi, delta),
                            __shfl_down_sync(0xffffffffu, lo, delta));
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light measure kernel: mask-first early-skip (no RGB load   */
/* unless a mask hits), ONE OKLab evaluation shared when both masks    */
/* hit, SFU exp2f/log2f sRGB + cbrt, FP32-chunked accumulators flushed */
/* into FP64 every 64 valid pixels per side, warp-shuffle tree into a  */
/* tiny double s_red[10][8] (640 B instead of 20 KiB -> higher         */
/* occupancy), exact deterministic per-block partials with ZERO global */
/* atomicAdd.                                                         */
/* ------------------------------------------------------------------ */

#define SH_SOL_MAXGRID 512
#define SH_APPLY_MAXGRID 8192   /* cap the stride-loop apply grid */
#define SH_SOL_N 10             /* per-block partials: face wL/wa/wb/w, body same, fc, bc */

static __global__ void sh_measure_kernel_sol(
    const float* __restrict__ rgb, const float* __restrict__ fmask,
    const float* __restrict__ bmask, int npx, float thr, int linear_in,
    double* sums) {
    __shared__ double red[SH_SOL_N][8];   /* [moment][warp] -- 640 B total */

    float f_wl = 0.0f, f_wa = 0.0f, f_wb = 0.0f, f_w = 0.0f; int f_cnt = 0;
    float b_wl = 0.0f, b_wa = 0.0f, b_wb = 0.0f, b_w = 0.0f; int b_cnt = 0;
    double d_fwl = 0.0, d_fwa = 0.0, d_fwb = 0.0, d_fw = 0.0, d_fc = 0.0;
    double d_bwl = 0.0, d_bwa = 0.0, d_bwb = 0.0, d_bw = 0.0, d_bc = 0.0;

    const int tid = blockIdx.x * SH_MEASURE_BLOCK + threadIdx.x;
    const int stride = gridDim.x * SH_MEASURE_BLOCK;

    for (int i = tid; i < npx; i += stride) {
        /* Mask-first early skip: neither mask hits -> no RGB load at all. */
        const float fm = fmask[i];
        const float bm = bmask[i];
        const bool fh = isfinite(fm) && fm >= thr;
        const bool bh = isfinite(bm) && bm >= thr;
        if (!fh && !bh) continue;

        const size_t j = static_cast<size_t>(i);
        const float r = rgb[3 * j + 0];
        const float g = rgb[3 * j + 1];
        const float b = rgb[3 * j + 2];
        if (!isfinite(r) || !isfinite(g) || !isfinite(b)) continue;

        /* Clamp to [0,1] BEFORE sRGB decode AND when linear_in==1: huge finite
         * inputs (e.g. 3e38f) would overflow the SFU power path -> Inf inside
         * OKLab; clamping first keeps every downstream value finite. */
        float lr = sh_clamp01(r), lg = sh_clamp01(g), lb = sh_clamp01(b);
        if (linear_in == 0) {
            lr = sh_srgb_to_linear_sol(lr); lg = sh_srgb_to_linear_sol(lg); lb = sh_srgb_to_linear_sol(lb);
        }

        /* Single OKLab evaluation shared by BOTH masks when both hit. */
        float L, a, oob;
        sh_oklab_from_linear_sol(lr, lg, lb, L, a, oob);

        if (fh) {
            const float w = sh_clamp01(fm);
            f_wl += w * L; f_wa += w * a; f_wb += w * oob; f_w += w; ++f_cnt;
            if (f_cnt == 64) {   /* FP32-chunked flush into FP64 every 64 px */
                d_fwl += (double)f_wl; d_fwa += (double)f_wa; d_fwb += (double)f_wb;
                d_fw  += (double)f_w;  d_fc  += (double)f_cnt;
                f_wl = f_wa = f_wb = f_w = 0.0f; f_cnt = 0;
            }
        }
        if (bh) {
            const float w = sh_clamp01(bm);
            b_wl += w * L; b_wa += w * a; b_wb += w * oob; b_w += w; ++b_cnt;
            if (b_cnt == 64) {
                d_bwl += (double)b_wl; d_bwa += (double)b_wa; d_bwb += (double)b_wb;
                d_bw  += (double)b_w;  d_bc  += (double)b_cnt;
                b_wl = b_wa = b_wb = b_w = 0.0f; b_cnt = 0;
            }
        }
    }

    /* Final flush of the trailing partial chunks on both sides. */
    d_fwl += (double)f_wl; d_fwa += (double)f_wa; d_fwb += (double)f_wb;
    d_fw  += (double)f_w;  d_fc  += (double)f_cnt;
    d_bwl += (double)b_wl; d_bwa += (double)b_wa; d_bwb += (double)b_wb;
    d_bw  += (double)b_w;  d_bc  += (double)b_cnt;

    /* Stage 1: warp-shuffle tree reduction of the ten FP64 accumulators.
     * Unconditional -- warp shuffles never sit inside a conditional. */
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        d_fwl += sh_shfl_down_d(d_fwl, delta);
        d_fwa += sh_shfl_down_d(d_fwa, delta);
        d_fwb += sh_shfl_down_d(d_fwb, delta);
        d_fw  += sh_shfl_down_d(d_fw, delta);
        d_fc  += sh_shfl_down_d(d_fc, delta);
        d_bwl += sh_shfl_down_d(d_bwl, delta);
        d_bwa += sh_shfl_down_d(d_bwa, delta);
        d_bwb += sh_shfl_down_d(d_bwb, delta);
        d_bw  += sh_shfl_down_d(d_bw, delta);
        d_bc  += sh_shfl_down_d(d_bc, delta);
    }
    if (lane == 0) {
        red[0][warp] = d_fwl; red[1][warp] = d_fwa; red[2][warp] = d_fwb;
        red[3][warp] = d_fw;  red[4][warp] = d_fc;
        red[5][warp] = d_bwl; red[6][warp] = d_bwa; red[7][warp] = d_bwb;
        red[8][warp] = d_bw;  red[9][warp] = d_bc;
    }
    __syncthreads();

    /* Stage 2: one thread per moment sums the eight warp partials in fixed
     * order -> exact deterministic per-block partial (ZERO global atomicAdd). */
    if (threadIdx.x < SH_SOL_N) {
        double s = 0.0;
#pragma unroll
        for (int wgt = 0; wgt < 8; ++wgt) s += red[threadIdx.x][wgt];
        sums[static_cast<size_t>(blockIdx.x) * SH_SOL_N + threadIdx.x] = s;
    }
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light apply: one-pixel helper + vector/scalar kernels.     */
/* ------------------------------------------------------------------ */

/* Mask-only passthrough predicate (decided BEFORE any RGB load): a pixel is
 * a GUARANTEED passthrough when its body mask alone forces one, regardless of
 * the source bits -- non-finite src can only ADD passthroughs, never remove
 * them, so an all-mask-pass group skips the float4 loads and all math. */
static __device__ __forceinline__ bool sh_lane_mask_pass(
    float bm, bool has_pm, float pm, const sh_apply_params& p) {
    if (p.no_stats != 0) return true;
    if (!isfinite(bm) || bm <= 0.0f) return true;
    if (has_pm && isfinite(pm) && pm >= p.protect_thresh) return true;
    return false;
}

/* One-pixel SoL apply: identical weight/sanitize/shift logic to the legacy
 * kernel but with SFU sRGB decode/encode + SFU cube root and the hoisted
 * Horner-form gamut bisection. `pass` reports an exact 0-ULP passthrough
 * pixel (raw source bits in o0..o2); the caller stores it only when dst != src. */
static __device__ __forceinline__ void sh_sol_apply_pixel(
    float sr, float sg2, float sb, float bm, bool has_pm, float pm,
    const sh_apply_params& p, float& o0, float& o1, float& o2, bool& pass) {
    /* --- exact 0-ULP bit-copy conditions (identical to legacy) --------- */
    pass = false;
    if (!isfinite(sr) || !isfinite(sg2) || !isfinite(sb)) pass = true; /* sanitize NaN/Inf */
    if (!isfinite(bm) || bm <= 0.0f) pass = true;
    if (has_pm) { if (isfinite(pm) && pm >= p.protect_thresh) pass = true; }
    if (p.no_stats != 0) pass = true;
    if (pass) { o0 = sr; o1 = sg2; o2 = sb; return; } /* raw bits: exact regardless of ops */

    /* --- decode to linear light (clamp BEFORE decode) ------------------- */
    float r = sh_clamp01(sr), g = sh_clamp01(sg2), b = sh_clamp01(sb);
    if (p.input_is_linear == 0) {
        r = sh_srgb_to_linear_sol(r); g = sh_srgb_to_linear_sol(g); b = sh_srgb_to_linear_sol(b);
    }

    /* --- current OKLab of the pixel (SFU cube root) --------------------- */
    float L, a, bb;
    sh_oklab_from_linear_sol(r, g, b, L, a, bb);

    /* --- tone envelope weight ------------------------------------------- */
    const float env = sh_smoothstep(0.0f, p.shadow_guard_l, L) *
                     (1.0f - sh_smoothstep(p.highlight_guard_l, 1.0f, L));
    const float w = sh_clamp01(bm) * env;

    /* --- harmonized target ------------------------------------------------ */
    const float excess_a = fmaxf(0.0f, a - p.face_a);
    const float a_new = a + w * (p.da - p.redness_tame * excess_a * 0.5f);
    const float b_new = bb + w * p.db;
    const float L_new = sh_clamp01(L + w * p.dL);

    /* --- gamut-preserving chroma bisection (18 iterations) with the M2 row
     * coefficients HOISTED into an EXACT cubic polynomial in t per output
     * channel: each step evaluates rr/gg/bbb via the Horner form
     * ((c3*t + c2)*t + c1)*t + c0 -- the expanded M1 . (L_new + t*c)^3 -- so
     * no per-step cube, no per-step M2 row multiply and no M1_inv re-evaluation.
     * The initial in-gamut probe is the same polynomial at t=1 (one Horner
     * evaluation); the post-loop result reuses the last evaluated t only when
     * it equals lo, otherwise one final Horner evaluation at lo. ---------- */
    const float ca = 0.3963377774f * a_new + 0.2158037573f * b_new;
    const float cb = -0.1055613458f * a_new - 0.0638541728f * b_new;
    const float cc = -0.0894841775f * a_new - 1.2914855480f * b_new;

    const float ca2 = ca * ca, cb2 = cb * cb, cc2 = cc * cc;
    const float ca3 = ca2 * ca, cb3 = cb2 * cb, cc3 = cc2 * cc;
    const float L2 = L_new * L_new, L3 = L2 * L_new;

    /* Per-channel exact cubic coefficients of M1 . (L_new + t*c)^3 in t. */
    const float r3 = 4.0767416621f * ca3 - 3.3077115913f * cb3 + 0.2309699292f * cc3;
    const float r2 = 3.0f * L_new * (4.0767416621f * ca2 - 3.3077115913f * cb2 + 0.2309699292f * cc2);
    const float r1 = 3.0f * L2 * (4.0767416621f * ca - 3.3077115913f * cb + 0.2309699292f * cc);
    const float r0 = L3 * (4.0767416621f - 3.3077115913f + 0.2309699292f);
    const float g3 = -1.2684380046f * ca3 + 2.6097574011f * cb3 - 0.3413193965f * cc3;
    const float g2 = 3.0f * L_new * (-1.2684380046f * ca2 + 2.6097574011f * cb2 - 0.3413193965f * cc2);
    const float g1 = 3.0f * L2 * (-1.2684380046f * ca + 2.6097574011f * cb - 0.3413193965f * cc);
    const float g0 = L3 * (-1.2684380046f + 2.6097574011f - 0.3413193965f);
    const float b3 = -0.0041960863f * ca3 - 0.7034186147f * cb3 + 1.7076147010f * cc3;
    const float b2 = 3.0f * L_new * (-0.0041960863f * ca2 - 0.7034186147f * cb2 + 1.7076147010f * cc2);
    const float b1 = 3.0f * L2 * (-0.0041960863f * ca - 0.7034186147f * cb + 1.7076147010f * cc);
    const float b0 = L3 * (-0.0041960863f - 0.7034186147f + 1.7076147010f);

#define SH_GAMUT_HORNER(c3, c2, c1, c0, t) ((((c3) * (t)) + (c2)) * (t) + (c1)) * (t) + (c0)

    /* Initial in-gamut probe at full chroma (t = 1): one Horner evaluation per
     * channel replaces the legacy lc^3 / M1_inv block entirely. */
    float rr = SH_GAMUT_HORNER(r3, r2, r1, r0, 1.0f);
    float gg = SH_GAMUT_HORNER(g3, g2, g1, g0, 1.0f);
    float bbb = SH_GAMUT_HORNER(b3, b2, b1, b0, 1.0f);
    const bool ok = (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                     bbb >= 0.0f && bbb <= 1.0f);
    if (!ok) {
        float lo = 0.0f, hi = 1.0f;   /* lo always valid (achromatic gray) */
        float t_probe = 1.0f;         /* t of the most recent polynomial evaluation */
        for (int it = 0; it < 18; ++it) {
            const float t = 0.5f * (lo + hi);
            t_probe = t;
            rr  = SH_GAMUT_HORNER(r3, r2, r1, r0, t);
            gg  = SH_GAMUT_HORNER(g3, g2, g1, g0, t);
            bbb = SH_GAMUT_HORNER(b3, b2, b1, b0, t);
            if (rr >= 0.0f && rr <= 1.0f && gg >= 0.0f && gg <= 1.0f &&
                bbb >= 0.0f && bbb <= 1.0f) lo = t; else hi = t;
        }
        /* Final result at lo: reuse the last evaluated value when the loop's last
         * probe already sat exactly at lo; otherwise one cheap Horner evaluation. */
        if (!(t_probe == lo)) {                   /* NaN-safe: false when equal */
            rr  = SH_GAMUT_HORNER(r3, r2, r1, r0, lo);
            gg  = SH_GAMUT_HORNER(g3, g2, g1, g0, lo);
            bbb = SH_GAMUT_HORNER(b3, b2, b1, b0, lo);
        }
    }
#undef SH_GAMUT_HORNER

    /* --- encode back (SFU) & clamp to [0,1] ------------------------------ */
    if (p.input_is_linear == 0) {
        rr = sh_linear_to_srgb_sol(rr); gg = sh_linear_to_srgb_sol(gg); bbb = sh_linear_to_srgb_sol(bbb);
    }
    o0 = sh_clamp01(rr); o1 = sh_clamp01(gg); o2 = sh_clamp01(bbb);
}

/* Coalesced 4-pixel vector kernel: 3 x float4 loads / stores per group with a
 * mask-first all-passthrough group skip (uint4 bit-copy when dst != src). */
static __global__ void sh_apply_kernel_sol_vec(
    const float* src, const float* __restrict__ bmask, const float* __restrict__ pmap,
    float* dst, int npx, sh_apply_params p) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool do_copy = (dst != src);   /* in-place: passthrough never stored */
    const bool has_pm = (pmap != nullptr);

    const int nfull = npx >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    /* Coalesced mask loads when both mask planes are 16 B aligned; otherwise a
     * clean scalar fallback. Either way the four samples are read ONCE per group. */
    const bool al_m = (((uintptr_t)bmask) & 15u) == 0u &&
                      (!has_pm || (((uintptr_t)pmap) & 15u) == 0u);
    for (int gidx = tid; gidx < nfull; gidx += stride) {
        const size_t pbase = static_cast<size_t>(gidx) << 2;      /* first pixel of the group */
        const size_t bo = 3u * pbase;                             /* first RGB float of the group */

        /* Mask-first: load the four body-mask samples (and protect samples)
         * BEFORE touching RGB so an all-passthrough group skips the float4
         * loads and the entire per-pixel math path. */
        float bm0, bm1, bm2, bm3, pm0 = 0.0f, pm1 = 0.0f, pm2 = 0.0f, pm3 = 0.0f;
        if (al_m) {
            const float4 bm4 = reinterpret_cast<const float4*>(bmask)[gidx];
            bm0 = bm4.x; bm1 = bm4.y; bm2 = bm4.z; bm3 = bm4.w;
            if (has_pm) {
                const float4 pm4 = reinterpret_cast<const float4*>(pmap)[gidx];
                pm0 = pm4.x; pm1 = pm4.y; pm2 = pm4.z; pm3 = pm4.w;
            }
        } else {
            bm0 = bmask[pbase + 0]; bm1 = bmask[pbase + 1];
            bm2 = bmask[pbase + 2]; bm3 = bmask[pbase + 3];
            if (has_pm) {
                pm0 = pmap[pbase + 0]; pm1 = pmap[pbase + 1];
                pm2 = pmap[pbase + 2]; pm3 = pmap[pbase + 3];
            }
        }

        const bool ma = sh_lane_mask_pass(bm0, has_pm, pm0, p);
        const bool mb = sh_lane_mask_pass(bm1, has_pm, pm1, p);
        const bool mc = sh_lane_mask_pass(bm2, has_pm, pm2, p);
        const bool md = sh_lane_mask_pass(bm3, has_pm, pm3, p);

        if (ma && mb && mc && md) {
            /* All four lanes passthrough: bit-exact uint4 D2D copy when the
             * destination differs; nothing at all when dst == src. */
            if (do_copy) {
                /* Exactly 3 x uint4 = 48 B = 12 floats = 4 RGB pixels. */
                const uint4* s4 = reinterpret_cast<const uint4*>(src + bo);
                uint4* d4 = reinterpret_cast<uint4*>(dst + bo);
                d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2];
            }
            continue;
        }

        const float4 v0 = src4[3 * gidx + 0];
        const float4 v1 = src4[3 * gidx + 1];
        const float4 v2 = src4[3 * gidx + 2];

        float o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11;
        bool pa, pb, pc, pd;
        sh_sol_apply_pixel(v0.x, v0.y, v0.z, bm0, has_pm, pm0,
                           p, o0, o1, o2, pa);
        sh_sol_apply_pixel(v0.w, v1.x, v1.y, bm1, has_pm, pm1,
                           p, o3, o4, o5, pb);
        sh_sol_apply_pixel(v1.z, v1.w, v2.x, bm2, has_pm, pm2,
                           p, o6, o7, o8, pc);
        sh_sol_apply_pixel(v2.y, v2.z, v2.w, bm3, has_pm, pm3,
                           p, o9, o10, o11, pd);

        if (!pa && !pb && !pc && !pd) {
            /* Fully processed group: coalesced float4 stores. */
            dst4[3 * gidx + 0] = make_float4(o0, o1, o2, o3);
            dst4[3 * gidx + 1] = make_float4(o4, o5, o6, o7);
            dst4[3 * gidx + 2] = make_float4(o8, o9, o10, o11);
        } else {
            /* Mixed group: exactly the lanes that need writing get stored --
             * processed lanes as floats, passthrough lanes as raw uint32 bits
             * (only when dst != src; in-place passthrough stays untouched). */
            if (!pa)      { dst[bo + 0] = o0; dst[bo + 1] = o1; dst[bo + 2] = o2; }
            else if (do_copy) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + bo + 0);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + bo + 0);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
            if (!pb)      { dst[bo + 3] = o3; dst[bo + 4] = o4; dst[bo + 5] = o5; }
            else if (do_copy) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + bo + 3);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + bo + 3);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
            if (!pc)      { dst[bo + 6] = o6; dst[bo + 7] = o7; dst[bo + 8] = o8; }
            else if (do_copy) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + bo + 6);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + bo + 6);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
            if (!pd)      { dst[bo + 9] = o9; dst[bo + 10] = o10; dst[bo + 11] = o11; }
            else if (do_copy) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + bo + 9);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + bo + 9);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        }
    }

    /* Scalar tail for the remainder pixels (npx % 4), mask-first skip. */
    const int tail0 = nfull << 2;
    if (tid < npx - tail0) {
        const size_t i = static_cast<size_t>(tail0) + static_cast<size_t>(tid);
        const float bm = bmask[i];
        const float pm = has_pm ? pmap[i] : 0.0f;
        if (sh_lane_mask_pass(bm, has_pm, pm, p)) {
            if (do_copy) {   /* exact 0-ULP uint32 bit preservation */
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + 3 * i);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + 3 * i);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        } else {
            float o0, o1, o2; bool pass;
            sh_sol_apply_pixel(src[3 * i + 0], src[3 * i + 1], src[3 * i + 2],
                               bm, has_pm, pm, p, o0, o1, o2, pass);
            if (!pass) { dst[3 * i + 0] = o0; dst[3 * i + 1] = o1; dst[3 * i + 2] = o2; }
            else if (do_copy) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + 3 * i);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + 3 * i);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        }
    }
}

/* Clean scalar kernel for unaligned src/dst pointers: stride loop with the
 * same mask-first early skip and 0-ULP uint32 bit preservation. */
static __global__ void sh_apply_kernel_sol_scalar(
    const float* src, const float* __restrict__ bmask, const float* __restrict__ pmap,
    float* dst, int npx, sh_apply_params p) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool do_copy = (dst != src);
    const bool has_pm = (pmap != nullptr);

    for (int i_i = tid; i_i < npx; i_i += stride) {
        const size_t i = static_cast<size_t>(i_i);
        /* Mask-first early skip: no RGB load when the masks alone force a
         * passthrough (non-finite src can only add passthroughs). */
        const float bm = bmask[i];
        const float pm = has_pm ? pmap[i] : 0.0f;
        if (sh_lane_mask_pass(bm, has_pm, pm, p)) {
            if (do_copy) {   /* exact 0-ULP uint32 bit preservation */
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + 3 * i);
                uint32_t* dp = reinterpret_cast<uint32_t*>(dst + 3 * i);
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
            continue;
        }
        float o0, o1, o2; bool pass;
        sh_sol_apply_pixel(src[3 * i + 0], src[3 * i + 1], src[3 * i + 2],
                           bm, has_pm, pm, p, o0, o1, o2, pass);
        if (!pass) { dst[3 * i + 0] = o0; dst[3 * i + 1] = o1; dst[3 * i + 2] = o2; }
        else if (do_copy) {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + 3 * i);
            uint32_t* dp = reinterpret_cast<uint32_t*>(dst + 3 * i);
            dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
        }
    }
}

/* ------------------------------------------------------------------ */
/* Static scratch buffer for measure (allocate-once under mutex).     */
/* ------------------------------------------------------------------ */

static std::mutex g_sh_scratch_mtx;
static double* g_sh_scratch = nullptr;

static int sh_ensure_scratch() {
    std::lock_guard<std::mutex> lk(g_sh_scratch_mtx);
    if (g_sh_scratch == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_sh_scratch),
                       SH_SCRATCH_N * sizeof(double)) != cudaSuccess) {
            g_sh_scratch = nullptr;
            return -3;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Speed-of-Light measure scratch: allocate-once device per-block FP64 */
/* partials plus a pinned host staging buffer (cudaHostAlloc with     */
/* graceful pageable fallback), all freed at process exit via a       */
/* one-time std::atexit handler -> zero warm 3-cycle VRAM leak.       */
/* ------------------------------------------------------------------ */

static std::mutex g_sh_sol_mtx;
static double* g_sh_sol_sums = nullptr;   /* [SH_SOL_MAXGRID * SH_SOL_N] device partials */
static double* g_sh_sol_hsums = nullptr;  /* pinned host staging (same layout)           */
static bool    g_sh_sol_hsums_pinned = false;

static void sh_sol_release() {
    std::lock_guard<std::mutex> lk(g_sh_sol_mtx);
    /* Also retire the legacy W19c atomic scratch so the atexit handler leaves no
     * device allocation behind on either path. */
    if (g_sh_scratch != nullptr) { cudaFree(g_sh_scratch); g_sh_scratch = nullptr; }
    if (g_sh_sol_sums != nullptr) { cudaFree(g_sh_sol_sums); g_sh_sol_sums = nullptr; }
    if (g_sh_sol_hsums != nullptr) {
        if (g_sh_sol_hsums_pinned) cudaFreeHost(g_sh_sol_hsums);
        else std::free(g_sh_sol_hsums);
        g_sh_sol_hsums = nullptr; g_sh_sol_hsums_pinned = false;
    }
}

static int sh_ensure_sol_scratch() {
    std::lock_guard<std::mutex> lk(g_sh_sol_mtx);
    static std::once_flag atexit_once;
    std::call_once(atexit_once, []() { std::atexit(sh_sol_release); });

    const size_t sums_b = static_cast<size_t>(SH_SOL_MAXGRID) * SH_SOL_N * sizeof(double);

    if (g_sh_sol_sums == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&g_sh_sol_sums), sums_b) != cudaSuccess) {
            g_sh_sol_sums = nullptr;
            return -3;
        }
    }
    if (g_sh_sol_hsums == nullptr) {
        void* q = nullptr;
        if (cudaHostAlloc(&q, sums_b, cudaHostAllocDefault) == cudaSuccess && q != nullptr) {
            g_sh_sol_hsums = static_cast<double*>(q);
            g_sh_sol_hsums_pinned = true;
        } else {
            /* Graceful fallback: pageable staging still works, just slower. */
            g_sh_sol_hsums = static_cast<double*>(std::malloc(sums_b));
            g_sh_sol_hsums_pinned = false;
            if (g_sh_sol_hsums == nullptr) return -3;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Host-side validation helpers (all static).                          */
/* ------------------------------------------------------------------ */

static bool sh_ptr_ok(const void* p) {
    return ((reinterpret_cast<uintptr_t>(p)) & 3u) == 0u;
}

static bool sh_cfg_valid(const FditSkinHarmonizeConfig& c) {
    if (!std::isfinite(c.chroma_match) || c.chroma_match < 0.0f || c.chroma_match > 1.0f) return false;
    if (!std::isfinite(c.luma_match) || c.luma_match < 0.0f || c.luma_match > 0.7f) return false;
    if (!std::isfinite(c.max_delta_ab) || c.max_delta_ab < 0.0f || c.max_delta_ab > 0.12f) return false;
    if (!std::isfinite(c.max_delta_l) || c.max_delta_l < 0.0f || c.max_delta_l > 0.20f) return false;
    if (!std::isfinite(c.redness_tame) || c.redness_tame < 0.0f || c.redness_tame > 1.0f) return false;
    if (!std::isfinite(c.shadow_guard_l) || c.shadow_guard_l < 0.05f || c.shadow_guard_l > 0.50f) return false;
    if (!std::isfinite(c.highlight_guard_l) || c.highlight_guard_l < 0.60f || c.highlight_guard_l > 0.98f) return false;
    if (!std::isfinite(c.mask_threshold) || c.mask_threshold < 0.05f || c.mask_threshold > 0.95f) return false;
    if (!std::isfinite(c.protect_thresh) || c.protect_thresh < 0.5f || c.protect_thresh > 1.0f) return false;
    if (c.input_is_linear != 0 && c.input_is_linear != 1) return false;
    if (c.reserved0 != 0 || c.reserved1 != 0) return false;
    return true;
}

static bool sh_dims_ok(int32_t w, int32_t h, size_t* npx_out) {
    if (w <= 0 || h <= 0) return false;
    const size_t npx = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (npx > static_cast<size_t>(INT32_MAX)) return false;      /* counts must fit int32 */
    if (npx > (SIZE_MAX / 12u)) return false;                     /* byte-count overflow   */
    *npx_out = npx;
    return true;
}

struct sh_range { const void* base; size_t bytes; };

static bool sh_ranges_overlap(const sh_range& A, const sh_range& B) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(A.base);
    const uintptr_t b = reinterpret_cast<uintptr_t>(B.base);
    /* uintptr wrap check: an end address that wrapped around means the range
     * spans the whole address space -> conservatively report overlap. */
    if (a + A.bytes < a || b + B.bytes < b) return true;
    return (a < b + B.bytes) && (b < a + A.bytes);
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_skin_harmonize_default_config(FditSkinHarmonizeConfig* out_cfg) {
    if (out_cfg == nullptr) return;   /* NULL-safe no-op */
    out_cfg->chroma_match      = 0.85f;
    out_cfg->luma_match        = 0.25f;
    out_cfg->max_delta_ab      = 0.045f;
    out_cfg->max_delta_l       = 0.06f;
    out_cfg->redness_tame      = 0.40f;
    out_cfg->shadow_guard_l    = 0.22f;
    out_cfg->highlight_guard_l = 0.88f;
    out_cfg->mask_threshold    = 0.35f;
    out_cfg->protect_thresh    = 0.999f;
    out_cfg->input_is_linear   = 0;
    out_cfg->reserved0         = 0;
    out_cfg->reserved1         = 0;
}

FDIT_API int32_t fdit_skin_measure_stats_f32(
    const float* d_rgb_hwc, const float* d_face_mask_hw, const float* d_body_mask_hw,
    int32_t width, int32_t height, const FditSkinHarmonizeConfig* cfg,
    FditSkinToneStats* out_host_stats, cudaStream_t stream) {
    if (d_rgb_hwc == nullptr || d_face_mask_hw == nullptr || d_body_mask_hw == nullptr ||
        cfg == nullptr || out_host_stats == nullptr) return -1;

    size_t npx = 0;
    if (!sh_dims_ok(width, height, &npx)) return -2;
    if (!sh_cfg_valid(*cfg)) return -2;

    const sh_range rgb_r{d_rgb_hwc, npx * 3 * sizeof(float)};
    const sh_range fm_r{d_face_mask_hw, npx * sizeof(float)};
    const sh_range bm_r{d_body_mask_hw, npx * sizeof(float)};
    if (sh_ranges_overlap(rgb_r, fm_r) || sh_ranges_overlap(rgb_r, bm_r) ||
        sh_ranges_overlap(fm_r, bm_r)) return -2;

    if (!sh_ptr_ok(d_rgb_hwc) || !sh_ptr_ok(d_face_mask_hw) || !sh_ptr_ok(d_body_mask_hw)) return -2;

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_SKIN_HARMONIZE_LEGACY=1
     * runs the untouched W19c legacy measure kernel; unset or "0" takes the W30w
     * Speed-of-Light path below. */
    const char* lg_env = std::getenv("FDIT_SKIN_HARMONIZE_LEGACY");
    const bool legacy_path = lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';

    if (legacy_path) {
        int rc = sh_ensure_scratch();
        if (rc != 0) return rc;

        /* Hold the scratch mutex across memset/kernel/D2H/sync: the single static
         * scratch buffer must never be shared by concurrent measure calls on
         * different streams (sh_ensure_scratch locks/unlocks separately above). */
        std::lock_guard<std::mutex> scratch_lk(g_sh_scratch_mtx);

        if (cudaMemsetAsync(g_sh_scratch, 0, SH_SCRATCH_N * sizeof(double), stream) != cudaSuccess) return -3;

        double host_scratch[SH_SCRATCH_N];

        /* Cap grid for atomic contention while keeping full bandwidth. */
        const int cap = 4096;
        int grid = static_cast<int>((npx + SH_MEASURE_BLOCK - 1) / SH_MEASURE_BLOCK);
        if (grid > cap) grid = cap;
        if (grid < 1) grid = 1;

        sh_measure_kernel<<<grid, SH_MEASURE_BLOCK, 0, stream>>>(
            d_rgb_hwc, d_face_mask_hw, d_body_mask_hw, static_cast<int>(npx),
            cfg->mask_threshold, cfg->input_is_linear, g_sh_scratch);
        if (cudaGetLastError() != cudaSuccess) return -3;

        if (cudaMemcpyAsync(host_scratch, g_sh_scratch, SH_SCRATCH_N * sizeof(double),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -3;

        const double fw = host_scratch[3], bw = host_scratch[7];
        out_host_stats->face_L = (fw > 0.0) ? static_cast<float>(host_scratch[0] / fw) : 0.0f;
        out_host_stats->face_a = (fw > 0.0) ? static_cast<float>(host_scratch[1] / fw) : 0.0f;
        out_host_stats->face_b = (fw > 0.0) ? static_cast<float>(host_scratch[2] / fw) : 0.0f;
        out_host_stats->body_L = (bw > 0.0) ? static_cast<float>(host_scratch[4] / bw) : 0.0f;
        out_host_stats->body_a = (bw > 0.0) ? static_cast<float>(host_scratch[5] / bw) : 0.0f;
        out_host_stats->body_b = (bw > 0.0) ? static_cast<float>(host_scratch[6] / bw) : 0.0f;
        out_host_stats->face_pixels = static_cast<int32_t>(host_scratch[8]);
        out_host_stats->body_pixels = static_cast<int32_t>(host_scratch[9]);
        return 0;
    }

    /* ---- Speed-of-Light path ------------------------------------------ */
    int rc = sh_ensure_sol_scratch();
    if (rc != 0) return rc;

    /* Hold the SoL scratch mutex across kernel+D2H+sync so concurrent measure
     * calls on different streams never share the static staging buffers. */
    std::lock_guard<std::mutex> sol_lk(g_sh_sol_mtx);

    /* SH_SOL_MAXGRID = 512 blocks x 256 threads saturating every GPU with a tiny
     * 40 KiB D2H. The grid layout is identical on every run and each block writes
     * its own partial slot -> bitwise-identical repeats, ZERO global atomicAdd. */
    int grid = static_cast<int>((npx + SH_MEASURE_BLOCK - 1) / SH_MEASURE_BLOCK);
    if (grid > SH_SOL_MAXGRID) grid = SH_SOL_MAXGRID;
    if (grid < 1) grid = 1;

    sh_measure_kernel_sol<<<grid, SH_MEASURE_BLOCK, 0, stream>>>(
        d_rgb_hwc, d_face_mask_hw, d_body_mask_hw, static_cast<int>(npx),
        cfg->mask_threshold, cfg->input_is_linear, g_sh_sol_sums);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* Pinned staging D2H (byte count always multiplied by sizeof(T)). */
    if (cudaMemcpyAsync(g_sh_sol_hsums, g_sh_sol_sums,
                        static_cast<size_t>(grid) * SH_SOL_N * sizeof(double),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -3;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -3;

    /* Deterministic fixed-order finalize over the per-block FP64 partials. */
    double fwl = 0.0, fwa = 0.0, fwb = 0.0, fw = 0.0, fc = 0.0;
    double bwl = 0.0, bwa = 0.0, bwb = 0.0, bw = 0.0, bc = 0.0;
    for (int b = 0; b < grid; ++b) {
        const double* q = g_sh_sol_hsums + static_cast<size_t>(b) * SH_SOL_N;
        fwl += q[0]; fwa += q[1]; fwb += q[2]; fw += q[3]; fc += q[4];
        bwl += q[5]; bwa += q[6]; bwb += q[7]; bw += q[8]; bc += q[9];
    }

    out_host_stats->face_L = (fw > 0.0) ? static_cast<float>(fwl / fw) : 0.0f;
    out_host_stats->face_a = (fw > 0.0) ? static_cast<float>(fwa / fw) : 0.0f;
    out_host_stats->face_b = (fw > 0.0) ? static_cast<float>(fwb / fw) : 0.0f;
    out_host_stats->body_L = (bw > 0.0) ? static_cast<float>(bwl / bw) : 0.0f;
    out_host_stats->body_a = (bw > 0.0) ? static_cast<float>(bwa / bw) : 0.0f;
    out_host_stats->body_b = (bw > 0.0) ? static_cast<float>(bwb / bw) : 0.0f;
    out_host_stats->face_pixels = static_cast<int32_t>(fc);
    out_host_stats->body_pixels = static_cast<int32_t>(bc);
    return 0;
}

FDIT_API int32_t fdit_skin_harmonize_apply_f32(
    const float* d_src_rgb_hwc, const float* d_body_mask_hw, const float* d_protect_hw_opt,
    float* d_dst_rgb_hwc, int32_t width, int32_t height, const FditSkinToneStats* stats,
    const FditSkinHarmonizeConfig* cfg, cudaStream_t stream) {
    if (d_src_rgb_hwc == nullptr || d_body_mask_hw == nullptr || d_dst_rgb_hwc == nullptr ||
        stats == nullptr || cfg == nullptr) return -1;

    size_t npx = 0;
    if (!sh_dims_ok(width, height, &npx)) return -2;
    if (!sh_cfg_valid(*cfg)) return -2;

    if (!std::isfinite(stats->face_L) || !std::isfinite(stats->face_a) || !std::isfinite(stats->face_b) ||
        !std::isfinite(stats->body_L) || !std::isfinite(stats->body_a) || !std::isfinite(stats->body_b)) return -2;
    if (stats->face_pixels < 0 || stats->body_pixels < 0) return -2;

    if (!sh_ptr_ok(d_src_rgb_hwc) || !sh_ptr_ok(d_body_mask_hw) || !sh_ptr_ok(d_dst_rgb_hwc)) return -2;
    if (d_protect_hw_opt != nullptr && !sh_ptr_ok(d_protect_hw_opt)) return -2;

    const sh_range src_r{d_src_rgb_hwc, npx * 3 * sizeof(float)};
    const sh_range dst_r{d_dst_rgb_hwc, npx * 3 * sizeof(float)};
    const sh_range bm_r{d_body_mask_hw, npx * sizeof(float)};
    /* Only exact in-place dst==src aliasing is allowed; any partial overlap -> -2. */
    if (sh_ranges_overlap(src_r, dst_r) && d_src_rgb_hwc != d_dst_rgb_hwc) return -2;
    if (d_protect_hw_opt != nullptr) {
        const sh_range pm_r{d_protect_hw_opt, npx * sizeof(float)};
        if (sh_ranges_overlap(src_r, pm_r) || sh_ranges_overlap(dst_r, pm_r) ||
            sh_ranges_overlap(bm_r, pm_r)) return -2;
    }
    if (sh_ranges_overlap(src_r, bm_r) || sh_ranges_overlap(dst_r, bm_r)) return -2;

    /* Host-precomputed clamped global shift vector (kernel args only). */
    sh_apply_params p;
    const float da_raw = (stats->face_a - stats->body_a) * cfg->chroma_match;
    const float db_raw = (stats->face_b - stats->body_b) * cfg->chroma_match;
    const float norm = sqrtf(da_raw * da_raw + db_raw * db_raw);
    const float scale = (norm > cfg->max_delta_ab && norm > 0.0f) ? (cfg->max_delta_ab / norm) : 1.0f;
    p.da = da_raw * scale;
    p.db = db_raw * scale;
    float dL = (stats->face_L - stats->body_L) * cfg->luma_match;
    dL = fminf(fmaxf(dL, -cfg->max_delta_l), cfg->max_delta_l);
    p.dL = dL;
    p.face_a = stats->face_a;
    p.redness_tame = cfg->redness_tame;
    p.shadow_guard_l = cfg->shadow_guard_l;
    p.highlight_guard_l = cfg->highlight_guard_l;
    p.protect_thresh = cfg->protect_thresh;
    p.input_is_linear = cfg->input_is_linear;
    p.no_stats = (stats->face_pixels <= 0 || stats->body_pixels <= 0) ? 1 : 0;

    const size_t bytes_rgb = npx * 3u * sizeof(float);

    /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_SKIN_HARMONIZE_LEGACY=1
     * runs the untouched W19c legacy apply kernel; unset or "0" takes the W30w
     * Speed-of-Light path below. */
    const char* lg_env = std::getenv("FDIT_SKIN_HARMONIZE_LEGACY");
    const bool legacy_path = lg_env != nullptr && lg_env[0] == '1' && lg_env[1] == '\0';

    const int block = 256;
    int grid = static_cast<int>((npx + block - 1) / block);
    if (grid < 1) grid = 1;

    if (legacy_path) {
        sh_apply_kernel<<<grid, block, 0, stream>>>(
            d_src_rgb_hwc, d_body_mask_hw, d_protect_hw_opt, d_dst_rgb_hwc, static_cast<int>(npx), p);
        if (cudaGetLastError() != cudaSuccess) return -3;
        return 0;   /* no sync, no allocation: CUDA-Graph safe */
    }

    /* Guarded no_stats fast path: every pixel is a passthrough, so the whole frame
     * is a bit-exact D2D copy -- or a pure no-op when dst == src. No kernel launch. */
    if (p.no_stats != 0) {
        if (d_dst_rgb_hwc != d_src_rgb_hwc) {
            if (cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, bytes_rgb,
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -3;
        }
        return 0;   /* no sync: CUDA-Graph safe */
    }

    /* Cap the stride-loop grid: per-pixel determinism is preserved while the
     * launch stays lean on 26MP frames. */
    if (grid > SH_APPLY_MAXGRID) grid = SH_APPLY_MAXGRID;

    if ((((uintptr_t)d_src_rgb_hwc) & 15u) == 0u && (((uintptr_t)d_dst_rgb_hwc) & 15u) == 0u) {
        /* Vector path strides over 4-pixel groups: size the grid on the GROUP
         * count ((npx+3)>>2), not the raw pixel count. */
        const int nfull = static_cast<int>((static_cast<size_t>(npx) + 3u) >> 2);
        int grid_v = static_cast<int>((static_cast<size_t>(nfull) + block - 1) / block);
        if (grid_v < 1) grid_v = 1;
        if (grid_v > SH_APPLY_MAXGRID) grid_v = SH_APPLY_MAXGRID;
        sh_apply_kernel_sol_vec<<<grid_v, block, 0, stream>>>(
            d_src_rgb_hwc, d_body_mask_hw, d_protect_hw_opt, d_dst_rgb_hwc, static_cast<int>(npx), p);
    } else {
        sh_apply_kernel_sol_scalar<<<grid, block, 0, stream>>>(
            d_src_rgb_hwc, d_body_mask_hw, d_protect_hw_opt, d_dst_rgb_hwc, static_cast<int>(npx), p);
    }
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;   /* no sync, no allocation: CUDA-Graph safe */
}
