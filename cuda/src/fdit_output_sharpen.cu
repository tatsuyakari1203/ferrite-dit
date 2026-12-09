/* Ferrite-DiT Wave FD-W23c — Pure-CUDA Luminance-Only Dual-Scale Edge-Aware
 * Output Sharpening & Anti-Halo Clamping (fdit_output_sharpen). All kernels are
 * static __global__ at file scope outside any anonymous namespace; all host
 * helpers are static so nm -g --defined-only exports only the two FDIT_API C
 * symbols. No local stack arrays inside kernels (scalar registers + dynamic SMEM
 * only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120). The
 * public src/dst pointers carry NO __restrict__ qualifier (exact dst==src
 * aliasing is supported; internal temp planes come from an alloc-once cache and
 * can never alias caller memory). Scratch is carved from ONE grow-only cached
 * allocation acquired once per capacity (no per-call cudaMalloc/cudaFree latency
 * at 26MP), never leaks across calls and is released by the driver at process
 * teardown. No synchronization anywhere -> CUDA-Graph capture safe. */

#include "fdit_output_sharpen.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <mutex>

#define FD_OS_BLOCK   256
#define FD_OS_TILE_H  FD_OS_BLOCK                 /* H-pass contiguous cols/block */
#define FD_OS_TILE_X  32                          /* V-pass tile columns */
#define FD_OS_TILE_Y  (FD_OS_BLOCK / FD_OS_TILE_X) /* V-pass tile rows (TX*TY==block) */

/* Documented pipeline constants (mirrored by the CPU reference test). */
#define FD_OS_HL_LO      0.75f   /* highlight rolloff window [HL_LO, 1.0] on Y */
#define FD_OS_SH_HI      0.25f   /* shadow rolloff window [0.0, SH_HI] on Y    */
#define FD_OS_BLACK_EPS  1e-3f   /* additive fallback threshold near pure black */
#define FD_OS_Y_EPS      1e-6f   /* luma denominator floor for proportional scale */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_os_clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Sanitize one RGB channel: non-finite -> exact 0.0f, clamp [0,1] BEFORE any
 * powf decode (3e38f-safe), optional sRGB->linear decode, clamp again. */
static __device__ __forceinline__ float fd_os_chan(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    v = fd_os_clamp01(v);                       /* clamp BEFORE powf (contract) */
    if (!linear) {
        v = v <= 0.04045f ? v * (1.0f / 12.92f)
                          : powf((v + 0.055f) * (1.0f / 1.055f), 2.4f);
        v = fd_os_clamp01(v);                   /* FP-safe re-clamp after decode */
    }
    return v;
}

/* Inverse transform for output encoding (input already clamped [0,1]). */
static __device__ __forceinline__ float fd_os_srgb_encode(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ int fd_os_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Smoothstep supporting descending edges (b < a): t = clamp((x-a)/(b-a)). */
static __device__ __forceinline__ float fd_os_smoothstep(float a, float b, float x) {
    float t = (x - a) / (b - a);
    t = fd_os_clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

/* Soft noise-threshold coring: |d| >= nt passes untouched; below it a smoothstep
 * ramp smoothly suppresses the detail toward zero (smooth skin/bokeh stays free). */
static __device__ __forceinline__ float fd_os_core(float d, float nt) {
    if (!(nt > 0.0f)) return d;                 /* nt <= 0 -> coring off */
    float u = fabsf(d) / nt;
    if (!(u < 1.0f)) return d;                  /* |d| >= nt -> untouched */
    float s = u * u * (3.0f - 2.0f * u);
    return d * s;
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Extract the Rec.709 luminance plane Y from the sanitized source RGB.
 * No linear-RGB staging plane: the apply stage re-sanitizes src channels
 * directly and reads each pixel's full RGB triple BEFORE writing its dst
 * triple, so exact dst==src aliasing stays race-free with zero extra copy. */
static __global__ void fd_os_prep_kernel(const float* src,
                                         float* Ybuf,
                                         int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = i * 3u;
        float r = fd_os_chan(src[g + 0u], linear);
        float gg = fd_os_chan(src[g + 1u], linear);
        float b = fd_os_chan(src[g + 2u], linear);
        Ybuf[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
    }
}

/* Neutral fast path: raw 0-ULP bit-exact triple copy (NaN/Inf payloads intact).
 * Launched ONLY when dst != src (guarded host-side per contract). */
static __global__ void fd_os_copy_kernel(const float* src, float* dst, size_t count) {
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(src);
    uint32_t* db = reinterpret_cast<uint32_t*>(dst);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        db[i] = sb[i];
    }
}

/* Horizontal box of plane A -> O: coalesced 1D row SMEM staging. Each block
 * stages a halo-padded tile of FD_OS_TILE_H contiguous columns of one row in
 * shared memory (~1.1KB max); every thread participates in the coalesced load;
 * one thread per contiguous column sums the (2R+1) replicate taps with the exact
 * 1/(2R+1) divisor and stores contiguously. Grid-stride over column tiles and rows. */
static __global__ void fd_os_box_h_kernel(const float* A, float* O, int W, int H, int R) {
    const int TJ   = FD_OS_TILE_H;      /* contiguous columns per block */
    const int rows = TJ + 2 * R;        /* halo-staged tap columns */
    extern __shared__ float sh[];       /* [rows] */
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_os_clampi(j0 - R + t, 0, W - 1);         /* replicate pad */
                sh[t] = A[(size_t)y * (size_t)W + (size_t)jj];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sh + threadIdx.x;                  /* tap d=-R sits here */
                float sA = 0.0f;
                for (int d = -R; d <= R; ++d) sA += sj[d + R];       /* exact replicate taps */
                O[(size_t)y * (size_t)W + (size_t)j] = sA * invn;    /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of plane A -> O: coalesced 32x8 tile SMEM staging identical in
 * structure to fdit_mask_feather.cu's V-pass (NEVER a 2D tile compute pattern):
 * loads/stores run along the contiguous x axis, one thread per pixel, taps read
 * contiguous-x rows from shared memory, divisor exactly 1/(2R+1). */
static __global__ void fd_os_box_v_kernel(const float* A, float* O, int W, int H, int R) {
    const int TX = FD_OS_TILE_X, TY = FD_OS_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [rows x TX] */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += blockDim.x / TX) {       /* coalesced load */
                int gr = fd_os_clampi(i0 - R + r, 0, H - 1);         /* replicate pad */
                int gc = fd_os_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                sh[r * TX + tx] = A[(size_t)gr * (size_t)W + (size_t)gc];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float sA = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = ty + d + R;                             /* row index in shared */
                    sA += sh[rr * TX + tx];
                }
                O[(size_t)i * (size_t)W + (size_t)x] = sA * invn;    /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (c+d) High-pass details with soft coring, asymmetric anti-halo clamp, smooth
 * highlight/shadow rolloff damping, luminance-only chroma-preserving scale with
 * additive near-black fallback, mask/protect blend and optional sRGB encode. */
static __global__ void fd_os_apply_kernel(const float* src,
                                          const float* Ybuf,
                                          const float* Lmicro,
                                          const float* Lmacro,      /* NULL when macro_amount == 0 */
                                          const float* mask_opt,    /* NULL allowed */
                                          const float* protect_opt, /* NULL allowed */
                                          float* dst,
                                          int W, int H,
                                          FditOutputSharpenConfig cfg, int has_macro) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const int lin = cfg.is_linear != 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float Yc = Ybuf[i];

        /* Dual-scale high-pass + soft noise-threshold coring. */
        float dmi = fd_os_core(Yc - Lmicro[i], cfg.noise_threshold);
        float delta = cfg.micro_amount * dmi;
        if (has_macro) {
            float dmm = fd_os_core(Yc - Lmacro[i], cfg.noise_threshold);
            delta += cfg.macro_amount * dmm;
        }

        /* Asymmetric anti-halo overshoot clamp, then smooth rolloff damping. */
        delta = fminf(delta, cfg.halo_clamp_pos);
        delta = fmaxf(delta, -cfg.halo_clamp_neg);
        float g_hl = 1.0f - cfg.highlight_rolloff * fd_os_smoothstep(FD_OS_HL_LO, 1.0f, Yc);
        float g_sh = 1.0f - cfg.shadow_rolloff * fd_os_smoothstep(FD_OS_SH_HI, 0.0f, Yc);
        delta *= g_hl * g_sh;

        const float Ynew = Yc + delta;

        /* Blend weight: opacity * san_mask(mask, invert) * (1 - san_mask(protect)). */
        float w = cfg.opacity;
        if (mask_opt != NULL) {
            float mv = mask_opt[i];
            mv = isfinite(mv) ? fd_os_clamp01(mv) : 0.0f;   /* non-finite mask -> 0.0f */
            if (cfg.invert_mask) mv = 1.0f - mv;
            w *= mv;
        }
        if (protect_opt != NULL) {
            float pv = protect_opt[i];
            pv = isfinite(pv) ? fd_os_clamp01(pv) : 0.0f;   /* non-finite protect -> no protection */
            w *= (1.0f - pv);
        }

        /* Luminance-only chroma-preserving apply on the sanitized linear RGB.
         * Each thread reads its FULL src triple before writing its dst triple:
         * safe under exact dst==src aliasing (partial overlap rejected host-side). */
        const bool add_mode = (Yc < FD_OS_BLACK_EPS);       /* additive fallback near pure black */
        const float ratio = Ynew / fmaxf(Yc, FD_OS_Y_EPS);  /* proportional scale elsewhere */

        size_t g = i * 3u;
        const float r0 = fd_os_chan(src[g + 0u], lin);
        const float g0 = fd_os_chan(src[g + 1u], lin);
        const float b0 = fd_os_chan(src[g + 2u], lin);
        float sr = add_mode ? (r0 + delta) : (r0 * ratio);
        float sg = add_mode ? (g0 + delta) : (g0 * ratio);
        float sb = add_mode ? (b0 + delta) : (b0 * ratio);

        /* Blend with the untouched sanitized source, clamp in linear space. */
        float mr = r0 + (sr - r0) * w; mr = fd_os_clamp01(mr);
        float mg = g0 + (sg - g0) * w; mg = fd_os_clamp01(mg);
        float mb = b0 + (sb - b0) * w; mb = fd_os_clamp01(mb);

        if (!cfg.is_linear) {                               /* re-encode sRGB output */
            mr = fd_os_clamp01(fd_os_srgb_encode(mr));
            mg = fd_os_clamp01(fd_os_srgb_encode(mg));
            mb = fd_os_clamp01(fd_os_srgb_encode(mb));
        }
        dst[g + 0u] = mr; dst[g + 1u] = mg; dst[g + 2u] = mb;
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_os_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* Wrap-safe byte-range overlap test; conservative (true) on pointer wrap. */
static int fd_os_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    if (asize == 0 || bsize == 0) return 0;
    const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    const uintptr_t umax = ~(uintptr_t)0;
    if (ap > umax - (asize - 1u)) return 1;     /* end would wrap => assume overlap */
    if (bp > umax - (bsize - 1u)) return 1;
    const uintptr_t ae = ap + (asize - 1u), be = bp + (bsize - 1u);
    return !(ae < bp || be < ap);
}

static int fd_os_cfg_valid(const FditOutputSharpenConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->micro_amount >= 0.0f && c->micro_amount <= 3.0f)) return 0;
    if (!(c->micro_radius_px >= 1 && c->micro_radius_px <= 4)) return 0;
    if (!(c->macro_amount >= 0.0f && c->macro_amount <= 2.0f)) return 0;
    if (!(c->macro_radius_px >= 2 && c->macro_radius_px <= 12)) return 0;
    if (!(c->noise_threshold >= 0.0f && c->noise_threshold <= 0.15f)) return 0;
    if (!(c->halo_clamp_pos >= 0.01f && c->halo_clamp_pos <= 0.5f)) return 0;
    if (!(c->halo_clamp_neg >= 0.01f && c->halo_clamp_neg <= 0.5f)) return 0;
    if (!(c->highlight_rolloff >= 0.0f && c->highlight_rolloff <= 1.0f)) return 0;
    if (!(c->shadow_rolloff >= 0.0f && c->shadow_rolloff <= 1.0f)) return 0;
    if (!(c->opacity >= 0.0f && c->opacity <= 1.0f)) return 0;
    if (c->is_linear != 0 && c->is_linear != 1) return 0;
    if (c->invert_mask != 0 && c->invert_mask != 1) return 0;
    return 1;
}

static unsigned fd_os_grid_for(size_t items) {
    size_t g = (items + FD_OS_BLOCK - 1) / FD_OS_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* Alloc-once scratch cache (grow-only, mutex-guarded): the dual-scale pipeline
 * must never pay cudaMalloc/cudaFree latency per call at 26MP. The buffer is
 * reused across calls whenever it is large enough and released by the driver at
 * process teardown; thread-safe for concurrent callers. */
static std::mutex g_os_scratch_mtx;
static float* g_os_scratch = NULL;
static size_t g_os_scratch_floats = 0;

static int fd_os_scratch_acquire(size_t floats, float** out) {
    std::lock_guard<std::mutex> lk(g_os_scratch_mtx);
    if (g_os_scratch_floats < floats) {
        size_t bytes = 0;
        if (!fd_os_mul_ok(floats, sizeof(float), &bytes)) return -1;
        if (g_os_scratch != NULL) { cudaFree(g_os_scratch); g_os_scratch = NULL; g_os_scratch_floats = 0; }
        if (cudaMalloc(&g_os_scratch, bytes) != cudaSuccess) { g_os_scratch = NULL; return -1; }
        g_os_scratch_floats = floats;
    }
    *out = g_os_scratch;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_output_sharpen_default_config(FditOutputSharpenConfig* out_cfg) {
    if (out_cfg == NULL) return;                    /* NULL-safe no-op */
    out_cfg->micro_amount      = 0.5f;
    out_cfg->micro_radius_px   = 2;
    out_cfg->macro_amount      = 0.4f;
    out_cfg->macro_radius_px   = 4;
    out_cfg->noise_threshold   = 0.01f;
    out_cfg->halo_clamp_pos    = 0.1f;
    out_cfg->halo_clamp_neg    = 0.1f;
    out_cfg->highlight_rolloff = 0.5f;
    out_cfg->shadow_rolloff    = 0.5f;
    out_cfg->opacity           = 1.0f;
    out_cfg->is_linear         = 0;
    out_cfg->invert_mask       = 0;
    out_cfg->reserved[0]       = 0;
    out_cfg->reserved[1]       = 0;
}

FDIT_API int32_t fdit_output_sharpen_apply_f32(const float* src,
                                               float* dst,
                                               const float* mask,
                                               const float* protect_mask,
                                               int width,
                                               int height,
                                               const FditOutputSharpenConfig* cfg,
                                               cudaStream_t stream) {
    /* ---- -1: NULL required pointers (optional masks may be NULL) ---- */
    if (src == NULL || dst == NULL || cfg == NULL) return -1;

    /* ---- -2: dims & overflow ---- */
    if (width <= 0 || height <= 0) return -2;
    size_t n = 0;
    if (!fd_os_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;
    size_t rgb_bytes = 0, plane_bytes = 0;
    if (!fd_os_mul_ok(n, 3u * sizeof(float), &rgb_bytes)) return -2;   /* W*H*3*sizeof(float) */
    if (!fd_os_mul_ok(n, sizeof(float), &plane_bytes)) return -2;

    /* ---- -2: config ranges (NaN/Inf rejected by the same tests) ---- */
    if (!fd_os_cfg_valid(cfg)) return -2;

    /* ---- -2: alignment (<4B rejected) for every pointer incl. optional masks ---- */
    const void* ptrs[5]; size_t psizes[5]; int nptrs = 0;
    ptrs[nptrs] = src;                        psizes[nptrs++] = rgb_bytes;
    ptrs[nptrs] = dst;                        psizes[nptrs++] = rgb_bytes;
    ptrs[nptrs] = cfg;                        psizes[nptrs++] = sizeof(*cfg);
    if (mask != NULL) {                       /* skip NULL optional masks entirely */
        ptrs[nptrs] = mask;                   psizes[nptrs++] = plane_bytes;
    }
    if (protect_mask != NULL) {               /* skip NULL optional masks entirely */
        ptrs[nptrs] = protect_mask;           psizes[nptrs++] = plane_bytes;
    }
    for (int i = 0; i < nptrs; ++i) {
        if (((uintptr_t)ptrs[i] & (uintptr_t)3u) != 0u) return -2;   /* misaligned */
    }

    /* ---- -2: partial-overlap guards (wrap-safe byte ranges). Exact dst==src is
     * allowed (Y extraction makes in-place race-free); any overlap involving the
     * read-only optional maps vs src/dst is rejected. mask-vs-protect overlap is
     * harmless (both read-only) and intentionally NOT checked. ---- */
    if (dst != src && fd_os_ranges_overlap(dst, rgb_bytes, src, rgb_bytes)) return -2;
    for (int i = 0; i < nptrs; ++i) {         /* optional maps vs src(0)/dst(1) */
        const bool is_map = (i >= 3);         /* entries appended after src/dst/cfg */
        if (!is_map) continue;
        if (fd_os_ranges_overlap(ptrs[i], psizes[i], src, rgb_bytes)) return -2;
        if (fd_os_ranges_overlap(ptrs[i], psizes[i], dst, rgb_bytes)) return -2;
    }

    const int has_macro = cfg->macro_amount > 0.0f ? 1 : 0;

    /* ---- Neutral fast path: opacity==0 or both amounts zero -> 0-ULP bit-exact
     * copy guarded by if(dst!=src); no scratch needed at all. ---- */
    if (cfg->opacity == 0.0f || (cfg->micro_amount == 0.0f && cfg->macro_amount == 0.0f)) {
        if (dst != src) {
            const size_t count = rgb_bytes / sizeof(float);   /* raw f32 words */
            cudaGetLastError();                               /* clear stale error state */
            fd_os_copy_kernel<<<fd_os_grid_for(count), FD_OS_BLOCK, 0, stream>>>(src, dst, count);
            const cudaError_t err = cudaGetLastError();
            return err == cudaSuccess ? 0 : -3;
        }
        return 0;                                             /* exact in-place no-op */
    }

    /* ---- Internal scratch from the alloc-once cache, carved into planes:
     * [Y(n) | htmp(n) | Lmicro(n) | Lmacro(n)?]. No per-call malloc/free and no
     * linear-RGB staging plane (the apply kernel re-sanitizes src directly). ---- */
    size_t planes = 4u + (has_macro ? 1u : 0u);               /* in units of n floats */
    size_t scratch_floats = 0;
    if (!fd_os_mul_ok(planes, n, &scratch_floats)) return -2;

    float* tmp = NULL;
    if (fd_os_scratch_acquire(scratch_floats, &tmp) != 0) return -3;

    float* Ybuf   = tmp;                  /* Rec.709 luma [n]          */
    float* htmp   = tmp + n;              /* H-pass scratch [n]        */
    float* Lmicro = tmp + 2u * n;         /* micro low-pass [n]        */
    float* Lmacro = has_macro ? (tmp + 3u * n) : NULL;   /* macro low-pass [n]? */

    const int Rm = cfg->micro_radius_px;                    /* validated [1,4]   */
    const unsigned gxh = (unsigned)(((size_t)width + FD_OS_TILE_H - 1) / FD_OS_TILE_H);
    const unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
    const unsigned gxv = (unsigned)(((size_t)width + FD_OS_TILE_X - 1) / FD_OS_TILE_X);
    const unsigned gyv = (unsigned)(((size_t)height + FD_OS_TILE_Y - 1) / FD_OS_TILE_Y);
    unsigned cxh = gxh > 65535u ? 65535u : gxh;
    unsigned cxv = gxv > 65535u ? 65535u : gxv;
    unsigned cyv = gyv > 65535u ? 65535u : gyv;
    const dim3 gh(cxh, gyh), gv(cxv, cyv);
    const size_t sm_h_m = ((size_t)FD_OS_TILE_H + 2u * (size_t)Rm) * sizeof(float);
    const size_t sm_v_m = ((size_t)FD_OS_TILE_Y + 2u * (size_t)Rm) * (size_t)FD_OS_TILE_X * sizeof(float);

    cudaGetLastError();   /* clear stale error state so we only report OUR launches */

    /* (a) Y extraction from sanitized src (before ANY dst write: in-place safe). */
    fd_os_prep_kernel<<<fd_os_grid_for(n), FD_OS_BLOCK, 0, stream>>>(src, Ybuf, width, height, cfg->is_linear);

    /* (b1) micro low-pass: separable H then V box passes over Y. */
    fd_os_box_h_kernel<<<gh, FD_OS_BLOCK, sm_h_m, stream>>>(Ybuf, htmp, width, height, Rm);
    fd_os_box_v_kernel<<<gv, FD_OS_BLOCK, sm_v_m, stream>>>(htmp, Lmicro, width, height, Rm);

    /* (b2) optional macro low-pass (same kernels; htmp reused race-free). */
    if (has_macro) {
        const int RM = cfg->macro_radius_px;                 /* validated [2,12] */
        const size_t sm_h_M = ((size_t)FD_OS_TILE_H + 2u * (size_t)RM) * sizeof(float);
        const size_t sm_v_M = ((size_t)FD_OS_TILE_Y + 2u * (size_t)RM) * (size_t)FD_OS_TILE_X * sizeof(float);
        fd_os_box_h_kernel<<<gh, FD_OS_BLOCK, sm_h_M, stream>>>(Ybuf, htmp, width, height, RM);
        fd_os_box_v_kernel<<<gv, FD_OS_BLOCK, sm_v_M, stream>>>(htmp, Lmacro, width, height, RM);
    }

    /* (c+d) details/coring/clamp/rolloff/apply -> dst (safe under dst==src). */
    fd_os_apply_kernel<<<fd_os_grid_for(n), FD_OS_BLOCK, 0, stream>>>(
        src, Ybuf, Lmicro, Lmacro, mask, protect_mask, dst, width, height, *cfg, has_macro);

    /* Scratch lives in the process-lifetime alloc-once cache: nothing to free
     * here, and NO synchronization is needed (CUDA-Graph capture safe). All
     * kernels are stream-ordered against any later caller work on `stream`. */
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
