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
 ==========================================================================*/

#include "fdit_skin_harmonize.h"

#include <cmath>
#include <cstdint>
#include <cstddef>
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

    const int block = 256;
    int grid = static_cast<int>((npx + block - 1) / block);
    if (grid < 1) grid = 1;

    sh_apply_kernel<<<grid, block, 0, stream>>>(
        d_src_rgb_hwc, d_body_mask_hw, d_protect_hw_opt, d_dst_rgb_hwc, static_cast<int>(npx), p);
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;   /* no sync, no allocation: CUDA-Graph safe */
}
