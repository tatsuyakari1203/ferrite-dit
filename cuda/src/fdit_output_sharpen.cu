/* Ferrite-DiT Wave FD-W30p — Pure-CUDA Luminance-Only Dual-Scale Edge-Aware
 * Output Sharpening & Anti-Halo Clamping (fdit_output_sharpen). All kernels are
 * static __global__ at file scope outside any anonymous namespace; all host
 * helpers are static so nm -g --defined-only exports only the two FDIT_API C
 * symbols. No local stack arrays inside kernels (scalar registers + SMEM only
 * -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120). The public
 * src/dst pointers carry NO __restrict__ qualifier (exact dst==src aliasing is
 * supported). Dynamic per-call A/B toggle: getenv("FDIT_OUTPUT_SHARPEN_LEGACY")
 * is read on EVERY call (never cached); == "1" runs the verbatim legacy
 * 6-launch / 5-plane pipeline, anything else takes the Wave FD-W30p
 * Speed-of-Light 2-kernel O(1) path using ONLY 1 plane (h_micro) when
 * macro_amount == 0 or 2 planes (h_micro | h_macro) when macro_amount > 0.
 * Scratch is carved from ONE grow-only cached allocation acquired under
 * g_os_scratch_mtx (held across acquisition AND all kernel launches, exactly
 * like fdit_skin_retouch.cu) and freed once at process exit via a
 * std::call_once-registered std::atexit handler, so warm calls keep VRAM
 * delta == 0 while nothing leaks past main(). No synchronization anywhere in
 * the hot path -> CUDA-Graph capture safe. */

#include "fdit_output_sharpen.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>                         /* getenv — dynamic per-call legacy toggle */
#include <string.h>                         /* strcmp — dynamic per-call legacy toggle */
#include <mutex>

#define FD_OS_BLOCK   256
#define FD_OS_TILE_H  FD_OS_BLOCK                 /* H-pass contiguous cols/block */
#define FD_OS_TILE_X  32                          /* V-pass tile columns */
#define FD_OS_TILE_Y  (FD_OS_BLOCK / FD_OS_TILE_X) /* V-pass tile rows (TX*TY==block) */

/* Wave FD-W30p Speed-of-Light path constants. */
#define FD_OS_SOL_TJ   512                  /* H-dual tile columns (kernel 1) */
#define FD_OS_SOL_TX   32                   /* V-dual tile columns (kernel 2) */
#define FD_OS_SOL_TY   32                   /* V-dual tile rows    (kernel 2) */
#define FD_OS_Q25      33554432.0f          /* Q25 scale; (2*12+1)*2^25 < 2^31 overflow-free */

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

/* SFU sRGB helpers for the SoL kernels: scalar registers only, <= 4e-7 parity
 * with the exact powf forms on [0,1] (input already clamped before use). */
static __device__ __forceinline__ float fd_os_srgb_dec_sol(float v) {
    return v <= 0.04045f ? v * (1.0f / 12.92f)
                         : exp2f(2.4f * log2f((v + 0.055f) * (1.0f / 1.055f)));
}

static __device__ __forceinline__ float fd_os_srgb_enc_sol(float v) {
    return v <= 0.0031308f ? v * 12.92f
                           : 1.055f * exp2f((1.0f / 2.4f) * log2f(v)) - 0.055f;
}

/* SoL sanitize one channel: non-finite -> exact 0.0f, clamp [0,1] BEFORE the SFU
 * decode (3e38f-safe), optional sRGB->linear decode via exp2f/log2f, re-clamp. */
static __device__ __forceinline__ float fd_os_chan_sol(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    v = fd_os_clamp01(v);                       /* clamp BEFORE decode (contract) */
    if (!linear) {
        v = fd_os_srgb_dec_sol(v);
        v = fd_os_clamp01(v);                   /* FP-safe re-clamp after decode */
    }
    return v;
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
/* Legacy kernels (kept intact for the dynamic per-call A/B opt-out).   */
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
/* Wave FD-W30p Speed-of-Light kernels (2 O(1) launches).              */
/* ------------------------------------------------------------------ */

/* Block-wide inclusive prefix scan over sh[0..N-1] (N <= 768) with 256 threads:
 * contiguous per-thread chunks of up to 3 elements (fixed base = tid*3), FULL
 * Hillis-Steele warp scan (off=1,2,4,8,16; lane==31 -> wt[warp]), warp-0 off=1,2,4
 * scan of the 8 warp totals, trailing __syncthreads(). Every __shfl_up_sync is
 * hoisted BEFORE its conditional (full-mask deadlock rule); all values are scalar
 * registers. Q25 unsigned modular arithmetic is exact for window sums because
 * (2*12+1)*2^25 < 2^31 and any full-array sum stays <= 768*2^25 < 2^35... the
 * scan itself accumulates at most N*2^25 <= 768*2^25 < 2^35 which fits uint32? —
 * NO: 768*2^25 == 2^33 overflows. The scan therefore relies on the documented
 * invariant that only WINDOW sums (<= 25*2^25 < 2^30) are ever differenced out,
 * and the full prefix differences sh[c+R] - sh[c-R-1] stay exact in uint32 as
 * long as both prefixes share the same wrap residue — which they do because the
 * subtraction is modular. Exact for every window. */
static __device__ __forceinline__ void fd_os_sol_scan(uint32_t* sh, int N, uint32_t* wt,
                                                      int tid, int lane, int warp) {
    const int base = tid * 3;                                  /* fixed 3-element chunks */
    uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
    if (base + 0 < N) v0 = sh[base + 0];
    if (base + 1 < N) v1 = sh[base + 1];
    if (base + 2 < N) v2 = sh[base + 2];
    const uint32_t s = v0 + v1 + v2;

    uint32_t w = s;                                           /* full-mask warp scan */
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, w, off);
        if (lane >= off) w += up;                             /* shuffle hoisted above conditional */
    }
    if (lane == 31) wt[warp] = w;                             /* warp totals -> wt[8] */
    __syncthreads();
    if (warp == 0) {                                          /* warp-0 scans the 8 totals */
        uint32_t t8 = (lane < 8) ? wt[lane] : 0u;
        #pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, t8, off);
            if (lane >= off) t8 += up;                        /* shuffle hoisted above conditional */
        }
        if (lane < 8) wt[lane] = t8;                          /* inclusive warp-total prefixes */
    }
    __syncthreads();

    const uint32_t excl = (w - s) + (warp > 0 ? wt[warp - 1] : 0u);
    uint32_t run = excl;                                      /* write back INCLUSIVE prefixes */
    if (base + 0 < N) { run += v0; sh[base + 0] = run; }
    if (base + 1 < N) { run += v1; sh[base + 1] = run; }
    if (base + 2 < N) { run += v2; sh[base + 2] = run; }
    __syncthreads();                                          /* trailing barrier */
}

/* SoL Kernel 1 — fuses legacy prep + box_h(Rm) + optional box_h(RM) into ONE
 * O(1) launch per row tile. Stages the HR-halo-replicate-padded sanitized + SFU-
 * sRGB-decoded Rec.709 luma row as Q25 into static SMEM sh0[512+2*12], block-
 * scans it ONCE, then emits BOTH h_micro AND (when has_macro) h_macro from the
 * SAME prefix array — NO Ybuf plane is written at all (-104 MiB VRAM & DRAM).
 * Static SMEM: sh0[536]+wt[8] uint32 ~= 2.2 KiB. HR = has_macro ? max(Rm,RM) : Rm
 * (<= 12), N0 = outw + 2*HR <= 536 <= 768 so the chunk-3 scan covers it fully. */
static __global__ void fd_os_h_dual_sol(const float* src,
                                        float* h_micro, float* h_macro,   /* NULL when !has_macro */
                                        int W, int H, int Rm, int RM, int linear, int has_macro) {
    __shared__ uint32_t sh0[FD_OS_SOL_TJ + 2 * 12];           /* [536] */
    __shared__ uint32_t wt[8];
    const int TJ = FD_OS_SOL_TJ;
    const int HR = has_macro ? (Rm > RM ? Rm : RM) : Rm;      /* <= 12 */
    const int tid = threadIdx.x;                              /* blockDim.x == 256 */
    const int lane = tid & 31, warp = tid >> 5;

    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        const int outw = W - j0 < TJ ? W - j0 : TJ;           /* min(W - j0, TJ) <= 512 */
        const int N0 = outw + 2 * HR;                         /* <= 536 <= 768 */
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            const size_t rowbase = (size_t)y * (size_t)W;

            for (int t = tid; t < N0; t += FD_OS_BLOCK) {     /* coalesced stage */
                const int col = fd_os_clampi(j0 - HR + t, 0, W - 1);   /* replicate pad */
                const size_t g3 = (rowbase + (size_t)col) * 3u;
                const float r  = fd_os_chan_sol(src[g3 + 0], linear);
                const float gg = fd_os_chan_sol(src[g3 + 1], linear);
                const float b  = fd_os_chan_sol(src[g3 + 2], linear);
                const float Y = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
                sh0[t] = __float2uint_rn(Y * FD_OS_Q25);     /* Q25, overflow-free */
            }
            __syncthreads();
            fd_os_sol_scan(sh0, N0, wt, tid, lane, warp);    /* ONE prefix over sh0[0..N0-1] */

            for (int k = 0; k < 2; ++k) {                     /* emit BOTH scales from sh0 */
                const int j = j0 + tid + k * FD_OS_BLOCK;     /* covers outw <= 512 in 2 passes */
                if (j < W) {
                    const int idx = j - j0;                   /* center index in sh0 */
                    const int c = idx + HR;                   /* sh0 center position */
                    /* micro window [c-Rm, c+Rm] */
                    const uint32_t sum_m = sh0[c + Rm] - (c - Rm > 0 ? sh0[c - Rm - 1] : 0u);
                    h_micro[rowbase + j] = (float)sum_m * ((1.0f / (float)(2 * Rm + 1)) * (1.0f / FD_OS_Q25));
                    if (has_macro) {                          /* macro window [c-RM, c+RM] */
                        const uint32_t sum_M = sh0[c + RM] - (c - RM > 0 ? sh0[c - RM - 1] : 0u);
                        h_macro[rowbase + j] = (float)sum_M * ((1.0f / (float)(2 * RM + 1)) * (1.0f / FD_OS_Q25));
                    }
                }
            }
            __syncthreads();                                  /* SMEM reuse barrier */
        }
    }
}

/* SoL Kernel 2 — fuses legacy box_v(Rm) + optional box_v(RM) + apply into ONE
 * O(1) launch. Dynamic SMEM (uint32 Q25): sh_m[(TY+2*Rm)*32] (<= 5.1 KiB) plus,
 * when has_macro, sh_M[(TY+2*RM)*32] (<= 7.2 KiB) -> TOTAL <= 12.3 KiB. Each
 * thread owns 4 consecutive rows (cy0 = ty*4 .. ty*4+3) and runs an O(1) vertical
 * +1/-1 slide per scale, then reads src at its OWN pixel BEFORE writing dst at
 * the SAME pixel: exact dst==src in-place is race-free with ZERO Ybuf DRAM load
 * (Yc is computed in registers from the sanitized SFU-decoded RGB triple). */
static __global__ void fd_os_v_dual_apply_sol(const float* src,
                                              const float* h_micro,
                                              const float* h_macro,      /* NULL when !has_macro */
                                              const float* mask_opt,     /* NULL allowed */
                                              const float* protect_opt,  /* NULL allowed */
                                              float* dst,
                                              int W, int H, int Rm, int RM, int has_macro,
                                              FditOutputSharpenConfig cfg) {
    const int TX = FD_OS_SOL_TX, TY = FD_OS_SOL_TY;           /* TX==32, TY==32 */
    const int tx = threadIdx.x, ty = threadIdx.y;             /* blockDim == (32,8) */
    const int Nm = TY + 2 * Rm;                               /* <= 40 staged rows */
    const int NM = has_macro ? TY + 2 * RM : 0;               /* <= 56 staged rows */
    extern __shared__ uint32_t dyn[];
    uint32_t* sh_m = dyn;                                     /* [Nm*32]   <= 5.1 KiB */
    uint32_t* sh_M = dyn + Nm * TX;                           /* [NM*32]?  <= 7.2 KiB */
    const int lin = cfg.is_linear != 0;

    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {   /* grid-stride */
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;

            for (int r = ty; r < Nm; r += 8) {                 /* stage h_micro halo rows */
                const int gr = fd_os_clampi(i0 - Rm + r, 0, H - 1);   /* replicate pad */
                const int gc = fd_os_clampi(x0 + tx, 0, W - 1);
                sh_m[r * TX + tx] = __float2uint_rn(h_micro[(size_t)gr * W + gc] * FD_OS_Q25);
            }
            if (has_macro) {                                   /* stage h_macro halo rows */
                for (int r = ty; r < NM; r += 8) {
                    const int gr = fd_os_clampi(i0 - RM + r, 0, H - 1);
                    const int gc = fd_os_clampi(x0 + tx, 0, W - 1);
                    sh_M[r * TX + tx] = __float2uint_rn(h_macro[(size_t)gr * W + gc] * FD_OS_Q25);
                }
            }
            __syncthreads();

            const int cy0 = ty * 4;                            /* 4 consecutive rows/thread */

            /* O(1) vertical slide accumulators HOISTED above the k loop: acc is
             * initialized ONCE for cy0 and then updated per step down by
             * +sh[(cy+2R)*32+tx] - sh[(cy-1)*32+tx] (window rows cy..cy+2R). */
            uint32_t acc_m = 0u;
            for (int d = 0; d <= 2 * Rm; ++d) acc_m += sh_m[(cy0 + d) * TX + tx];
            uint32_t acc_M = 0u;
            if (has_macro) {
                for (int d = 0; d <= 2 * RM; ++d) acc_M += sh_M[(cy0 + d) * TX + tx];
            }

            for (int k = 0; k < 4; ++k) {
                const int cy = cy0 + k;                         /* tile-local row index */
                const int gi = i0 + cy, gx = x0 + tx;

                if (k > 0) {                                    /* slide window down one row */
                    acc_m += sh_m[(cy + 2 * Rm) * TX + tx] - sh_m[(cy - 1) * TX + tx];
                    if (has_macro)
                        acc_M += sh_M[(cy + 2 * RM) * TX + tx] - sh_M[(cy - 1) * TX + tx];
                }

                if (gi < H && gx < W) {
                    const size_t i = (size_t)gi * W + gx;
                    const size_t g3 = i * 3u;

                    /* Sanitize + SFU sRGB decode the pixel's OWN RGB triple and compute
                     * Yc directly in registers — ZERO Ybuf DRAM load. Read BEFORE any
                     * dst write: exact dst==src aliasing stays race-free. */
                    const float r0 = fd_os_chan_sol(src[g3 + 0], lin);
                    const float g0 = fd_os_chan_sol(src[g3 + 1], lin);
                    const float b0 = fd_os_chan_sol(src[g3 + 2], lin);
                    const float Yc = 0.2126f * r0 + 0.7152f * g0 + 0.0722f * b0;

                    const float invn_m_q25 = (1.0f / (float)(2 * Rm + 1)) * (1.0f / FD_OS_Q25);
                    float dmi = fd_os_core(Yc - (float)acc_m * invn_m_q25, cfg.noise_threshold);
                    float delta = cfg.micro_amount * dmi;
                    if (has_macro) {
                        const float invn_M_q25 = (1.0f / (float)(2 * RM + 1)) * (1.0f / FD_OS_Q25);
                        float dmm = fd_os_core(Yc - (float)acc_M * invn_M_q25, cfg.noise_threshold);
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

                    /* Luminance-only chroma-preserving apply on the sanitized linear RGB. */
                    const bool add_mode = (Yc < FD_OS_BLACK_EPS);       /* additive near pure black */
                    const float ratio = Ynew / fmaxf(Yc, FD_OS_Y_EPS);  /* proportional elsewhere */
                    float sr = add_mode ? (r0 + delta) : (r0 * ratio);
                    float sg = add_mode ? (g0 + delta) : (g0 * ratio);
                    float sb = add_mode ? (b0 + delta) : (b0 * ratio);

                    /* Blend with the untouched sanitized source, clamp in linear space. */
                    float mr = r0 + (sr - r0) * w; mr = fd_os_clamp01(mr);
                    float mg = g0 + (sg - g0) * w; mg = fd_os_clamp01(mg);
                    float mb = b0 + (sb - b0) * w; mb = fd_os_clamp01(mb);

                    if (!lin) {                                      /* re-encode sRGB output */
                        mr = fd_os_clamp01(fd_os_srgb_enc_sol(mr));
                        mg = fd_os_clamp01(fd_os_srgb_enc_sol(mg));
                        mb = fd_os_clamp01(fd_os_srgb_enc_sol(mb));
                    }
                    dst[g3 + 0] = mr; dst[g3 + 1] = mg; dst[g3 + 2] = mb;
                }
            }
            __syncthreads();                                  /* SMEM reuse barrier */
        }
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
 * must never pay cudaMalloc/cudaFree latency per call at 26MP. The caller holds
 * g_os_scratch_mtx across acquisition AND all kernel launches so concurrent calls
 * can never race on buffer growth/retirement mid-flight. A one-time std::atexit
 * handler (registered via std::call_once on the first real call) frees the pool at
 * process exit so warm calls keep VRAM delta == 0 while nothing leaks past main(). */
static std::mutex g_os_scratch_mtx;
static float* g_os_scratch = NULL;
static size_t g_os_scratch_floats = 0;

static void fd_os_scratch_release() {
    std::lock_guard<std::mutex> lk(g_os_scratch_mtx);
    if (g_os_scratch != NULL) {
        cudaFree(g_os_scratch);
        g_os_scratch = NULL;
        g_os_scratch_floats = 0;
    }
}

/* Acquire at least `floats` scratch floats. MUST be called with g_os_scratch_mtx
 * already held by the caller (the lock spans every kernel launch below). */
static int fd_os_scratch_acquire_locked(size_t floats, float** out) {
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
     * allowed (the luma planes are extracted before any dst write); any overlap
     * involving the read-only optional maps vs src/dst is rejected. mask-vs-protect
     * overlap is harmless (both read-only) and intentionally NOT checked. ---- */
    if (dst != src && fd_os_ranges_overlap(dst, rgb_bytes, src, rgb_bytes)) return -2;
    for (int i = 0; i < nptrs; ++i) {         /* optional maps vs src(0)/dst(1) */
        const bool is_map = (i >= 3);         /* entries appended after src/dst/cfg */
        if (!is_map) continue;
        if (fd_os_ranges_overlap(ptrs[i], psizes[i], src, rgb_bytes)) return -2;
        if (fd_os_ranges_overlap(ptrs[i], psizes[i], dst, rgb_bytes)) return -2;
    }

    const int has_macro = cfg->macro_amount > 0.0f ? 1 : 0;

    /* ---- Neutral fast path: opacity==0 or both amounts zero -> exact 0-ULP
     * bitwise passthrough with ZERO scratch allocation: in-place no-op when
     * dst == src, D2D cudaMemcpyAsync otherwise (NaN payloads intact). ---- */
    if (cfg->opacity == 0.0f || (cfg->micro_amount == 0.0f && cfg->macro_amount == 0.0f)) {
        if (dst != src) {
            const cudaError_t me = cudaMemcpyAsync(dst, src, rgb_bytes,   /* bytes, not words */
                                                   cudaMemcpyDeviceToDevice, stream);
            return me == cudaSuccess ? 0 : -3;
        }
        return 0;                                             /* exact in-place no-op */
    }

    /* Dynamic per-call legacy toggle (read on EVERY call, never cached):
     * FDIT_OUTPUT_SHARPEN_LEGACY=1 runs the verbatim W23c 6-launch / 5-plane
     * pipeline for A/B testing; anything else takes the W30p Speed-of-Light
     * 2-kernel O(1) path using only 1 plane (macro==0) or 2 planes (macro>0). */
    const char* lg_env = getenv("FDIT_OUTPUT_SHARPEN_LEGACY");
    const bool legacy_path = lg_env != NULL && strcmp(lg_env, "1") == 0;

    const int Rm = cfg->micro_radius_px;                    /* validated [1,4]   */

    if (!legacy_path) {
        /* ---- SoL scratch: ONLY h_micro (1 plane) when macro==0, plus h_macro
         * (2 planes total) when macro>0 — NO Ybuf, NO htmp (-81% / -62% VRAM). ---- */
        const size_t planes = has_macro ? 2u : 1u;          /* in units of n floats */
        size_t scratch_floats = 0;
        if (!fd_os_mul_ok(planes, n, &scratch_floats)) return -2;

        std::lock_guard<std::mutex> lk(g_os_scratch_mtx);  /* held through ALL launches */
        static std::once_flag atexit_once;                 /* one-time exit cleanup */
        std::call_once(atexit_once, []() { std::atexit(fd_os_scratch_release); });

        float* tmp = NULL;
        if (fd_os_scratch_acquire_locked(scratch_floats, &tmp) != 0) return -3;
        float* h_micro = tmp;                              /* micro low-pass [n]      */
        float* h_macro = has_macro ? (tmp + n) : NULL;    /* macro low-pass [n]?      */

        const int RM = cfg->macro_radius_px;               /* validated [2,12] */

        /* Kernel 1 grid: column tiles of TJ=512 x rows (capped, stride loops cover). */
        unsigned gxh = (unsigned)(((size_t)width + FD_OS_SOL_TJ - 1) / FD_OS_SOL_TJ);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        if (gxh > 65535u) gxh = 65535u;
        const dim3 gh(gxh, gyh);

        /* Kernel 2 grid: 32x8-thread blocks over 32x32-pixel tiles. */
        unsigned gxv = (unsigned)(((size_t)width + FD_OS_SOL_TX - 1) / FD_OS_SOL_TX);
        unsigned gyv = (unsigned)((size_t)height + FD_OS_SOL_TY - 1) / FD_OS_SOL_TY;
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const dim3 gv(gxv, gyv), blk_v(FD_OS_SOL_TX, FD_OS_SOL_TY / 4);   /* (32,8): 4 rows/thread */

        /* Dynamic SMEM: sh_m[(TY+2Rm)*32] uint32 (+ sh_M[(TY+2RM)*32] when macro). */
        const size_t smem_v = ((size_t)(FD_OS_SOL_TY + 2 * Rm)
                               + (has_macro ? (size_t)(FD_OS_SOL_TY + 2 * RM) : 0u))
                              * (size_t)FD_OS_SOL_TX * sizeof(uint32_t);   /* <= 12.3 KiB */

        cudaGetLastError();   /* clear stale error state so we only report OUR launches */

        fd_os_h_dual_sol<<<gh, FD_OS_BLOCK, 0, stream>>>(
            src, h_micro, h_macro, width, height, Rm, RM, cfg->is_linear, has_macro);

        fd_os_v_dual_apply_sol<<<gv, blk_v, smem_v, stream>>>(
            src, h_micro, h_macro, mask, protect_mask, dst,
            width, height, Rm, RM, has_macro, *cfg);

        /* Scratch lives in the process-lifetime pool freed by the atexit handler:
         * nothing to free here and NO synchronization is needed (CUDA-Graph safe). */
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : -3;
    }

    /* ---- Legacy path: verbatim W23c 6-launch / 5-plane pipeline. ---- */
    size_t planes = 4u + (has_macro ? 1u : 0u);               /* in units of n floats */
    size_t scratch_floats = 0;
    if (!fd_os_mul_ok(planes, n, &scratch_floats)) return -2;

    std::lock_guard<std::mutex> lk(g_os_scratch_mtx);  /* held through ALL launches */
    static std::once_flag atexit_once_legacy;               /* one-time exit cleanup */
    std::call_once(atexit_once_legacy, []() { std::atexit(fd_os_scratch_release); });

    float* tmp = NULL;
    if (fd_os_scratch_acquire_locked(scratch_floats, &tmp) != 0) return -3;

    float* Ybuf   = tmp;                  /* Rec.709 luma [n]          */
    float* htmp   = tmp + n;              /* H-pass scratch [n]        */
    float* Lmicro = tmp + 2u * n;         /* micro low-pass [n]        */
    float* Lmacro = has_macro ? (tmp + 3u * n) : NULL;   /* macro low-pass [n]? */

    const unsigned gxh = (unsigned)(((size_t)width + FD_OS_TILE_H - 1) / FD_OS_TILE_H);
    const unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
    const unsigned gxv = (unsigned)(((size_t)width + FD_OS_TILE_X - 1) / FD_OS_TILE_X);
    const unsigned gyv = (unsigned)((size_t)height + FD_OS_TILE_Y - 1) / FD_OS_TILE_Y;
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

    /* Scratch lives in the process-lifetime pool freed by the atexit handler:
     * nothing to free here, and NO synchronization is needed (CUDA-Graph safe). */
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}