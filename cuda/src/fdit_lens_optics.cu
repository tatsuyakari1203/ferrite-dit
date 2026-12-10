/* Ferrite-DiT Wave FD-W22b — Pure-CUDA Physical Lens Optics (fdit_lens_optics):
 * Cos^4-style smoothstep radial vignette with highlight protection, lateral CA via
 * bilinear radial channel resampling, and subtle red-orange film halation bloom.
 * All kernels are static __global__ at file scope outside any anonymous namespace;
 * all host/device helpers are static so nm -g --defined-only exports only the two
 * FDIT_API C symbols. No local stack arrays inside kernels (scalar registers +
 * dynamic shared memory only -> ptxas reports 0 bytes stack frame / 0 spills on
 * sm_80 & sm_120). No __restrict__ on user-aliasable src/dst/mask pointers; the
 * identity fast path is a raw bit-exact D2D copy guarded by if(dst != src). */

#include "fdit_lens_optics.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <cstdlib>
#include <mutex>

#define FD_LO_BLOCK   256
#define FD_LO_TILE_H  FD_LO_BLOCK                /* horizontal box tile == blockDim.x: SMEM width is
                                                  * exactly 256 + 2*R taps so ALL 256 threads compute
                                                  * inside the staged halo (a narrower tile would make
                                                  * threads >= tile-width read shared memory OOB). */
#define FD_LO_TILE_X  32                         /* vertical box tile columns */
#define FD_LO_TILE_Y  (FD_LO_BLOCK / FD_LO_TILE_X)  /* vertical box tile rows (TX*TY == block) */

/* SoL cascade constants (Wave FD-W30m): kernel-1 horizontal tile width and the
 * Q25 specular quantization scale (spec in [0,0.5] -> q <= 2^24, overflow-free). */
#define FD_LO_SOL_TJ   512
#define FD_LO_SOL_TY   32                          /* SoL kernel-2 vertical tile rows (4 rows/thread over ty in [0,8)) */
#define FD_LO_Q25_SCALE 33554432.0f               /* 2^25 */

/* Warm red-orange halation bloom color. */
#define FD_LO_HALO_R  1.0f
#define FD_LO_HALO_G  0.28f
#define FD_LO_HALO_B  0.04f

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_lo_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf -> exact 0.0f (3e38f-safe) */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_lo_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_lo_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

/* Inverse sRGB transfer (encode): re-encodes processed linear light back to sRGB
 * display space when the pipeline was fed an sRGB source (is_linear == 0). */
static __device__ __forceinline__ float fd_lo_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one source channel: non-finite -> exact 0, clamp to [0,1] BEFORE any powf
 * decode (finite-but-huge inputs such as 3e38f saturate to white instead of overflowing
 * the decode to Inf -> 0), then optional sRGB->linear decode. Decode of [0,1] stays
 * in [0,1]; the trailing clamp is a defensive no-op guard. */
static __device__ __forceinline__ float fd_lo_chan(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);      /* clamp BEFORE decode */
    if (!linear) v = fd_lo_srgb_to_linear(v);
    return fd_lo_clamp01(v);
}

/* Final output stage: clamp the blended value to [0,1] (non-finite -> 0), then re-encode
 * linear -> sRGB when the source domain was sRGB (is_linear == 0) so the output matches
 * the input color space; the encoded result is clamped again defensively. */
static __device__ __forceinline__ float fd_lo_encode_out(float v, int linear) {
    v = fd_lo_clamp01(v);
    if (!linear) v = fd_lo_linear_to_srgb(v);
    return fd_lo_clamp01(v);
}

static __device__ __forceinline__ float fd_lo_smoothstep(float lo, float hi, float x) {
    float t = fd_lo_clamp01((x - lo) / (hi - lo));   /* hi-lo == feather >= 0.05 */
    return t * t * (3.0f - 2.0f * t);
}

/* Radial vignette factor fac = 1 - dark_eff for normalized radius rr in [0,1] and
 * sanitized base channels (br,bg,bb) used for the Rec.709 highlight luma. Purely
 * algebraic (no sinf/cosf/powf): roundness warp + smoothstep band -> STACK:0. */
static __device__ __forceinline__ float fd_lo_vignette_factor(float rr, float br, float bg,
                                                              float bb, FditLensOpticsConfig cfg) {
    const float w = cfg.vignette_roundness;
    const float rw = rr + w * 0.25f * (rr * rr - rr);     /* monotone warp for |w|<=1, rr in [0,1] */
    const float lo = cfg.vignette_midpoint - cfg.vignette_feather * 0.5f;
    const float hi = cfg.vignette_midpoint + cfg.vignette_feather * 0.5f;
    const float t = fd_lo_smoothstep(lo, hi, rw);
    float dark = cfg.vignette_amount * t;                 /* [-1,1] */
    if (dark > 0.0f && cfg.vignette_highlight_protect > 0.0f) {
        const float lum = fd_lo_clamp01(0.2126f * br + 0.7152f * bg + 0.0722f * bb);
        dark *= 1.0f - cfg.vignette_highlight_protect * lum;   /* highlights keep exposure */
    }
    return 1.0f - dark;
}

/* Bilinear tap of channel `ch` from an interleaved RGB plane with replicate-clamped
 * taps (identical semantics to the CPU reference in the test suite). When `san` is set
 * each tap is sanitized inline (non-finite -> 0, clamp-before-decode, optional sRGB
 * decode), so raw-src sampling matches the pre-sanitized-plane semantics exactly. */
static __device__ __forceinline__ float fd_lo_sample_rgb(const float* img3, int W, int H,
                                                         float sx, float sy, int ch,
                                                         int san, int linear) {
    const int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    const float fx = sx - (float)x0, fy = sy - (float)y0;
    const int xi0 = fd_lo_clampi(x0, 0, W - 1),     xi1 = fd_lo_clampi(x0 + 1, 0, W - 1);
    const int yi0 = fd_lo_clampi(y0, 0, H - 1),     yi1 = fd_lo_clampi(y0 + 1, 0, H - 1);
    const size_t r0 = (size_t)yi0 * (size_t)W, r1 = (size_t)yi1 * (size_t)W;
    const float v00 = san ? fd_lo_chan(img3[(r0 + (size_t)xi0) * 3u + (size_t)ch], linear)
                          : img3[(r0 + (size_t)xi0) * 3u + (size_t)ch];
    const float v10 = san ? fd_lo_chan(img3[(r0 + (size_t)xi1) * 3u + (size_t)ch], linear)
                          : img3[(r0 + (size_t)xi1) * 3u + (size_t)ch];
    const float v01 = san ? fd_lo_chan(img3[(r1 + (size_t)xi0) * 3u + (size_t)ch], linear)
                          : img3[(r1 + (size_t)xi0) * 3u + (size_t)ch];
    const float v11 = san ? fd_lo_chan(img3[(r1 + (size_t)xi1) * 3u + (size_t)ch], linear)
                          : img3[(r1 + (size_t)xi1) * 3u + (size_t)ch];
    const float a = v00 + (v10 - v00) * fx;
    const float b = v01 + (v11 - v01) * fx;
    return a + (b - a) * fy;
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* Sanitize raw src RGB -> interleaved scratch plane (spatial-sampling paths only). */
static __global__ void fd_lo_prep_kernel(const float* src, float* __restrict__ out3,
                                         int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t g = i * 3u;
        out3[g]     = fd_lo_chan(src[g], linear);
        out3[g + 1] = fd_lo_chan(src[g + 1], linear);
        out3[g + 2] = fd_lo_chan(src[g + 2], linear);
    }
}

/* Specular red excess above threshold -> 1-channel plane (halation stage a). */
static __global__ void fd_lo_specular_kernel(const float* __restrict__ s3,
                                             float* __restrict__ spec, int W, int H, float thr) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        spec[i] = fmaxf(0.0f, s3[i * 3u] - thr);   /* sanitized R in [0,1] -> excess in [0,1-thr] */
    }
}

/* Separable box blur passes over one plane: exact replicate-padded window semantics
 *   mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)],
 * i.e., the divisor is exactly (2R+1): every replicated boundary tap counts as its
 * own term (NOT hi-lo+1). Coalesced contiguous-x staging through dynamic shared
 * memory; source/destination planes are disjoint per launch (race-free). */

/* Horizontal pass: each block stages a halo-padded tile of FD_LO_TILE_H contiguous
 * columns of one row; one thread per contiguous column sums the (2R+1) taps. */
static __global__ void fd_lo_box_h_kernel(const float* __restrict__ A, float* __restrict__ B,
                                          int W, int H, int R) {
    const int TJ = FD_LO_TILE_H;
    const int rows = TJ + 2 * R;                    /* halo-staged tap columns */
    extern __shared__ float sh[];                   /* [rows] */
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_lo_clampi(j0 - R + t, 0, W - 1);
                sh[t] = A[(size_t)y * (size_t)W + (size_t)jj];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sh + threadIdx.x;                  /* tap d=-R sits here */
                float s = 0.0f;
                for (int d = -R; d <= R; ++d) s += sj[d + R];        /* contiguous-x taps */
                B[(size_t)y * (size_t)W + (size_t)j] = s * invn;     /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical pass: each block stages a halo-padded tile of FD_LO_TILE_Y rows x
 * FD_LO_TILE_X contiguous columns; loads/stores run along the contiguous x axis. */
static __global__ void fd_lo_box_v_kernel(const float* __restrict__ A, float* __restrict__ B,
                                          int W, int H, int R) {
    const int TX = FD_LO_TILE_X, TY = FD_LO_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [rows * TX] */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    const int rstep = blockDim.x / TX;                /* rows staged per iteration */
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += rstep) {                 /* coalesced load */
                int gr = fd_lo_clampi(i0 - R + r, 0, H - 1);
                int gc = fd_lo_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                sh[r * TX + tx] = A[(size_t)gr * (size_t)W + (size_t)gc];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float s = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = ty + d + R;                             /* row index in shared */
                    s += sh[rr * TX + tx];
                }
                B[(size_t)i * (size_t)W + (size_t)x] = s * invn;     /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Full spatial-sampling pass: reads the pre-sanitized scratch plane (+ optional blurred
 * specular bloom plane), applies CA resampling / vignette / halation blend, writes dst.
 * No __restrict__ on mask/dst (user pointers may alias each other or src). */
/* `san` selects inline sanitization of every loaded channel: set when the kernel reads
 * RAW src directly (no prep pass / no scratch — only legal when dst != src and halation
 * is off, since spatial sampling then never races writes); cleared when reading the
 * pre-sanitized scratch plane. */
static __global__ void fd_lo_main_kernel(const float* __restrict__ s3,
                                         const float* __restrict__ bloom,
                                         const float* mask, float* dst,
                                         int W, int H, FditLensOpticsConfig cfg,
                                         float inv_rmax, int ca_active, int halo_active, int san) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int y = (int)(i / (size_t)W);
        const int x = (int)(i - (size_t)y * (size_t)W);

        /* Normalized coordinates (single-row/column images use 0.5). */
        const float u = (W > 1) ? (float)x / (float)(W - 1) : 0.5f;
        const float v = (H > 1) ? (float)y / (float)(H - 1) : 0.5f;

        /* Effect weight: non-finite mask -> 0, optional invert, times opacity. */
        float m = (mask != NULL) ? fd_lo_clamp01(mask[i]) : 1.0f;
        if (cfg.invert_mask) m = 1.0f - m;
        const float w = cfg.opacity * m;

        const size_t g = i * 3u;
        const float br = san ? fd_lo_chan(s3[g], cfg.is_linear) : s3[g];
        const float bg = san ? fd_lo_chan(s3[g + 1], cfg.is_linear) : s3[g + 1];
        const float bb = san ? fd_lo_chan(s3[g + 2], cfg.is_linear) : s3[g + 2];   /* sanitized base */

        /* Radial geometry in normalized space. */
        const float dx = u - cfg.center_x, dy = v - cfg.center_y;
        const float ddx = dx * inv_rmax, ddy = dy * inv_rmax;     /* |(ddx,ddy)| == r in [0,1] */
        const float rr = sqrtf(ddx * ddx + ddy * ddy);

        float pr = br, pg = bg, pb = bb;

        /* Lateral CA: bilinear radial resampling of R and B from the sanitized plane. */
        if (ca_active && rr > 1e-6f) {                            /* dir undefined at exact center */
            const float K = (float)(W < H ? W : H);
            const float dirx = ddx / rr, diry = ddy / rr;         /* unit radial direction */
            const float sr = cfg.ca_red_cyan * K;                 /* outward red shift [px] */
            const float sb = cfg.ca_blue_yellow * K;              /* opposite-signed blue shift [px] */
            pr = fd_lo_sample_rgb(s3, W, H, (float)x + dirx * sr, (float)y + diry * sr, 0, san, cfg.is_linear);
            pb = fd_lo_sample_rgb(s3, W, H, (float)x - dirx * sb, (float)y - diry * sb, 2, san, cfg.is_linear);
        }

        /* Cos^4-style smoothstep vignette with highlight protection. */
        const float fac = fd_lo_vignette_factor(rr, br, bg, bb, cfg);
        pr *= fac; pg *= fac; pb *= fac;

        /* Halation bloom: warm red-orange additive glow attenuated by mask & opacity. */
        if (halo_active) {
            const float bl = bloom[i];
            pr += FD_LO_HALO_R * cfg.halation_strength * bl;
            pg += FD_LO_HALO_G * cfg.halation_strength * bl;
            pb += FD_LO_HALO_B * cfg.halation_strength * bl;
        }

        /* Masked blend + final clamp to [0,1], then sRGB re-encode when is_linear==0. */
        dst[g]     = fd_lo_encode_out(br + (pr - br) * w, cfg.is_linear);
        dst[g + 1] = fd_lo_encode_out(bg + (pg - bg) * w, cfg.is_linear);
        dst[g + 2] = fd_lo_encode_out(bb + (pb - bb) * w, cfg.is_linear);
    }
}

/* Vignette-only active path: pointwise kernel reading raw src — ZERO internal
 * allocations, safe for dst == src in-place execution. Same math as the main kernel's
 * vignette/blend stages (no CA sampling, no halation). No __restrict__ on src/dst/mask. */
static __global__ void fd_lo_vig_only_kernel(const float* src, const float* mask, float* dst,
                                             int W, int H, FditLensOpticsConfig cfg, float inv_rmax) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const int linear = cfg.is_linear;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int y = (int)(i / (size_t)W);
        const int x = (int)(i - (size_t)y * (size_t)W);

        const float u = (W > 1) ? (float)x / (float)(W - 1) : 0.5f;
        const float v = (H > 1) ? (float)y / (float)(H - 1) : 0.5f;

        float m = (mask != NULL) ? fd_lo_clamp01(mask[i]) : 1.0f;
        if (cfg.invert_mask) m = 1.0f - m;
        const float w = cfg.opacity * m;

        const size_t g = i * 3u;
        const float br = fd_lo_chan(src[g], linear);
        const float bg = fd_lo_chan(src[g + 1], linear);
        const float bb = fd_lo_chan(src[g + 2], linear);

        const float dx = u - cfg.center_x, dy = v - cfg.center_y;
        const float ddx = dx * inv_rmax, ddy = dy * inv_rmax;
        const float rr = sqrtf(ddx * ddx + ddy * ddy);

        const float fac = fd_lo_vignette_factor(rr, br, bg, bb, cfg);

        dst[g]     = fd_lo_encode_out(br + (br * fac - br) * w, linear);
        dst[g + 1] = fd_lo_encode_out(bg + (bg * fac - bg) * w, linear);
        dst[g + 2] = fd_lo_encode_out(bb + (bb * fac - bb) * w, linear);
    }
}

/* ------------------------------------------------------------------ */
/* SoL cascade kernels (Wave FD-W30m): collapse the legacy 7-launch halation
 * chain (prep + specular + H,V,H,V box + main) into TWO O(1) launches.
 * Mathematical identity (exact for ALL W,H >= 1 and R in [1..32], replicate
 * boundaries included): separable replicate-padded box blur H_R acts row-wise
 * (X -> X A^T) and V_R column-wise (X -> C X), so associativity gives
 *   V_R(H_R(V_R(H_R(spec)))) == V_R(V_R(H_R(H_R(spec)))).
 * All Q25 arithmetic is uint32 modular (sums <= 65*2^24 < 2^31); no FP64 and no
 * llroundf anywhere — only hardware __float2uint_rn and pure FP32 scaling.
 * Zero local stack arrays in both kernels (scalar registers + SMEM only).
 * Warp rule: every __shfl_up_sync is hoisted BEFORE any ternary use. */
/* In-place inclusive prefix scan over sh[0..cnt-1] (uint32 Q25), chunk-3 per
 * thread with a Hillis-Steele warp scan (offsets 1,2,4,8,16; lane==31 carries the
 * warp total) relayed through an 8-entry warp-total array scanned by warp 0 with
 * offsets 1,2,4. Called uniformly by all blockDim.x threads with identical cnt
 * (no divergent sync). Every __shfl_up_sync is hoisted BEFORE any conditional use. */
static __device__ __forceinline__ void fd_lo_q25_incl_scan(uint32_t* sh, int cnt, uint32_t* wt) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int e0 = tid * 3;
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u;
    if (e0 < cnt) {
        c0 = sh[e0];
        c1 = (e0 + 1 < cnt) ? sh[e0 + 1] : 0u;
        c2 = (e0 + 2 < cnt) ? sh[e0 + 2] : 0u;
    }
    const uint32_t local = c0 + c1 + c2;
    /* Hillis-Steele inclusive warp scan: offsets 1,2,4,8,16. */
    uint32_t wincl = local;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const uint32_t send = __shfl_up_sync(0xffffffffu, wincl, off);   /* hoisted BEFORE conditional */
        if (lane >= off) wincl += send;
    }
    if (lane == 31) wt[warp] = wincl;                     /* warp total via lane 31 */
    __syncthreads();
    if (warp == 0) {                                      /* scan the 8 warp totals */
        uint32_t wtot = (lane < 8) ? wt[lane] : 0u;
        #pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            const uint32_t send = __shfl_up_sync(0xffffffffu, wtot, off);   /* hoisted BEFORE conditional */
            if (lane >= off) wtot += send;
        }
        if (lane < 8) wt[lane] = wtot;                    /* inclusive prefix of warp totals */
    }
    __syncthreads();
    const uint32_t woff = (warp == 0) ? 0u : wt[warp - 1];   /* exclusive warp offset */
    const uint32_t base = wincl - local + woff;                   /* exclusive prefix */
    if (e0 < cnt) {
        sh[e0] = base + c0;
        if (e0 + 1 < cnt) sh[e0 + 1] = base + c0 + c1;
        if (e0 + 2 < cnt) sh[e0 + 2] = base + c0 + c1 + c2;
    }
    __syncthreads();                                              /* scanned sh[] visible to callers */
}

/* SoL kernel 1 — fuses legacy prep + specular + box_h1 + box_h2 into ONE O(1)
 * launch. Grid strides over horizontal tiles of FD_LO_SOL_TJ columns and rows;
 * per row y and tile [j0, min(W, j0+TJ)) it stages the halo-padded tap window
 * N0 = K + 2R <= 640 into static SMEM, quantizes spec to Q25, runs two O(1)
 * prefix-scan box passes (double horizontal blur), and writes the final bloom
 * plane t0. When s3 != NULL it ALSO emits the sanitized RGB plane as a side
 * product of the load stage (each in-tile pixel written exactly once), which
 * eliminates fd_lo_prep_kernel entirely. Static SMEM ~4.8 KiB (high occupancy). */
static __global__ void fd_lo_h2_spec_sol(const float* __restrict__ src, float* s3,
                                         float* __restrict__ t0, int W, int H, int R,
                                         float thr, int linear) {
    __shared__ uint32_t sh0[FD_LO_SOL_TJ + 4 * 32];   /* N0 <= TJ + 4R <= 640 */
    __shared__ uint32_t sh1[FD_LO_SOL_TJ + 2 * 32];   /* K   <= TJ + 2R <= 576 */
    __shared__ uint32_t wt[8];                        /* warp totals (blockDim/32) */
    const int tid = threadIdx.x;
    const float invn_f = 1.0f / (float)(2 * R + 1);
    const float invn_q = invn_f * (1.0f / FD_LO_Q25_SCALE);   /* Q25 sum -> float bloom */
    for (int jb = blockIdx.x; (size_t)jb * FD_LO_SOL_TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * FD_LO_SOL_TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            const int k_lo = (j0 - R < 0) ? 0 : j0 - R;
            int k_hi = j0 + FD_LO_SOL_TJ - 1 + R;
            if (k_hi > W - 1) k_hi = W - 1;
            const int K = k_hi - k_lo + 1;               /* [1, TJ+2R] */
            const int N0 = K + 2 * R;                    /* [1+2R, TJ+4R] <= 640 */
            const size_t rowbase = (size_t)y * (size_t)W;
            /* Load stage: coalesced halo taps; sanitize once; Q25-quantize spec;
             * optionally emit the sanitized RGB plane for the in-tile pixels. */
            for (int t = tid; t < N0; t += blockDim.x) {
                const int gx = k_lo - R + t;
                int col = gx < 0 ? 0 : (gx > W - 1 ? W - 1 : gx);
                const size_t g3 = (rowbase + (size_t)col) * 3u;
                const float rr = fd_lo_chan(src[g3], linear);
                const float spec = fmaxf(0.0f, rr - thr);          /* [0, 0.5] */
                sh0[t] = __float2uint_rn(spec * FD_LO_Q25_SCALE);  /* <= 2^24 */
                if (s3 != NULL && gx >= j0 && gx < W && gx < j0 + FD_LO_SOL_TJ) {
                    const float gg = fd_lo_chan(src[g3 + 1], linear);
                    const float bb = fd_lo_chan(src[g3 + 2], linear);
                    const size_t o3 = (rowbase + (size_t)gx) * 3u;
                    s3[o3] = rr; s3[o3 + 1] = gg; s3[o3 + 2] = bb;
                }
            }
            __syncthreads();
            /* Pass 1: O(1) prefix scan -> exact Q25 horizontal mean h1 into sh1. */
            fd_lo_q25_incl_scan(sh0, N0, wt);
            for (int t = tid; t < K; t += blockDim.x) {
                const uint32_t hi_v = sh0[t + 2 * R];
                const uint32_t lo_v = (t > 0) ? sh0[t - 1] : 0u;
                const uint32_t sum1 = hi_v - lo_v;                 /* <= 65*2^24 < 2^31 */
                sh1[t] = __float2uint_rn((float)sum1 * invn_f);    /* Q25 mean */
            }
            __syncthreads();
            /* Pass 2 gather: replicate-padded window of the h1 plane into sh0. */
            const int N1 = ((W - j0 < FD_LO_SOL_TJ) ? W - j0 : FD_LO_SOL_TJ) + 2 * R;
            for (int t = tid; t < N1; t += blockDim.x) {
                int c = j0 - R + t;
                c = c < 0 ? 0 : (c > W - 1 ? W - 1 : c);           /* inside [k_lo,k_hi] */
                sh0[t] = sh1[c - k_lo];
            }
            __syncthreads();
            /* Pass 2: O(1) prefix scan -> final double-horizontal-blur bloom. */
            fd_lo_q25_incl_scan(sh0, N1, wt);
            for (int k = 0; k < 2; ++k) {                          /* 2 outputs/thread */
                const int j = j0 + tid + k * blockDim.x;
                if (j < W) {
                    const int idx = j - j0;
                    const uint32_t hi_v = sh0[idx + 2 * R];
                    const uint32_t lo_v = (idx > 0) ? sh0[idx - 1] : 0u;
                    t0[rowbase + (size_t)j] = (float)(hi_v - lo_v) * invn_q;
                }
            }
            __syncthreads();                                       /* next-row barrier */
        }
    }
}

/* SoL kernel 2 — fuses legacy box_v1 + box_v2 + main into ONE O(1) launch.
 * TX x TY = 32 x 8 block (4 rows/thread), dynamic SMEM sh0[N0max*32] +
 * sh1[Kmax*32] <= 32 KiB even at R=32 (no cudaFuncSetAttribute). Per tile it
 * loads the bloom plane t0 as Q25, runs two O(1) vertical +1/-1 slide passes
 * (double vertical blur), then inline main pixel math (CA / vignette / halation
 * blend / mask / clamp+sRGB encode) with (x,y) known directly from tile coords
 * — no 64-bit i/W div/mod. s3 == NULL selects raw-src inline sanitization
 * (case A: !ca_active && dst != src, ZERO extra planes); s3 != NULL reads the
 * pre-sanitized plane emitted by kernel 1 (case B). */
static __global__ void fd_lo_v2_main_sol(const float* __restrict__ src, const float* __restrict__ s3,
                                         const float* __restrict__ bloom, const float* mask, float* dst,
                                         int W, int H, FditLensOpticsConfig cfg, float inv_rmax,
                                         int ca_active) {
    extern __shared__ uint32_t shm[];
    const int TX = FD_LO_TILE_X;                           /* 32 columns; ty in [0,8) stages/slides */
    const int TY = FD_LO_SOL_TY;                           /* 32 tile rows; pass 2 covers ty*4..ty*4+3 */
    uint32_t* sh0 = shm;                                 /* [N0max * TX] */
    const int R = cfg.halation_radius_px;
    const int Kmax = (H < TY + 2 * R) ? H : (TY + 2 * R);   /* <= 96 */
    const int N0max = Kmax + 2 * R;                        /* <= 160 */
    uint32_t* sh1 = sh0 + (size_t)N0max * TX;              /* [Kmax * TX] */
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    const float invn_f = 1.0f / (float)(2 * R + 1);
    const float invn_q = invn_f * (1.0f / FD_LO_Q25_SCALE);
    const int linear = cfg.is_linear;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            const int k_lo = (i0 - R < 0) ? 0 : i0 - R;
            int k_hi = i0 + TY - 1 + R;
            if (k_hi > H - 1) k_hi = H - 1;
            const int K = k_hi - k_lo + 1;                 /* <= TY+2R <= 96 */
            const int N0 = K + 2 * R;                      /* <= 160 */
            /* Load stage: coalesced halo-padded bloom taps -> Q25 in sh0. */
            for (int r = ty; r < N0; r += 8) {
                int gr = k_lo - R + r;
                gr = gr < 0 ? 0 : (gr > H - 1 ? H - 1 : gr);
                int gc = x0 + tx;
                if (gc > W - 1) gc = W - 1;
                const float v = bloom[(size_t)gr * (size_t)W + (size_t)gc];
                sh0[(size_t)r * TX + tx] = __float2uint_rn(v * FD_LO_Q25_SCALE);
            }
            __syncthreads();
            /* Pass 1: O(1) vertical +1/-1 slide over sh0 -> Q25 means in sh1.
             * Each thread owns a contiguous sub-strip of K rows. */
            {
                const int step = (K + 7) / 8;
                const int r_start = ty * step;
                if (r_start < K) {
                    const int r_end = (r_start + step < K) ? r_start + step : K;
                    uint32_t acc = 0u;
                    for (int d = 0; d <= 2 * R; ++d) acc += sh0[(size_t)(r_start + d) * TX + tx];
                    sh1[(size_t)r_start * TX + tx] = __float2uint_rn((float)acc * invn_f);
                    for (int r = r_start + 1; r < r_end; ++r) {
                        acc += sh0[(size_t)(r + 2 * R) * TX + tx] - sh0[(size_t)(r - 1) * TX + tx];
                        sh1[(size_t)r * TX + tx] = __float2uint_rn((float)acc * invn_f);
                    }
                }
            }
            __syncthreads();
            /* Pass 2: O(1) vertical +1/-1 slide over sh1 with replicate-clamped
             * row indices, plus the inline main pixel math for 4 rows/thread. */
            {
                const int cy0 = ty * 4;
                const int gi0 = i0 + cy0;
                uint32_t acc = 0u;
                for (int d = -R; d <= R; ++d) {
                    int g = gi0 + d;
                    g = g < 0 ? 0 : (g > H - 1 ? H - 1 : g);
                    acc += sh1[(size_t)(g - k_lo) * TX + tx];
                }
                for (int k = 0; k < 4; ++k) {
                    const int gi = i0 + cy0 + k;
                    const int x = x0 + tx;
                    if (gi < H && x < W) {
                        const size_t i = (size_t)gi * (size_t)W + (size_t)x;
                        const float u = (W > 1) ? (float)x / (float)(W - 1) : 0.5f;
                        const float v = (H > 1) ? (float)gi / (float)(H - 1) : 0.5f;
                        float m = (mask != NULL) ? fd_lo_clamp01(mask[i]) : 1.0f;
                        if (cfg.invert_mask) m = 1.0f - m;
                        const float w = cfg.opacity * m;
                        const size_t g3 = i * 3u;
                        float br, bg, bb;
                        if (s3 != NULL) {                     /* pre-sanitized plane */
                            br = s3[g3]; bg = s3[g3 + 1]; bb = s3[g3 + 2];
                        } else {                              /* raw src inline sanitize */
                            br = fd_lo_chan(src[g3], linear);
                            bg = fd_lo_chan(src[g3 + 1], linear);
                            bb = fd_lo_chan(src[g3 + 2], linear);
                        }
                        const float dx = u - cfg.center_x, dy = v - cfg.center_y;
                        const float ddx = dx * inv_rmax, ddy = dy * inv_rmax;
                        const float rr = sqrtf(ddx * ddx + ddy * ddy);
                        float pr = br, pg = bg, pb = bb;
                        if (ca_active && rr > 1e-6f) {        /* dir undefined at center */
                            const float Kc = (float)(W < H ? W : H);
                            const float dirx = ddx / rr, diry = ddy / rr;
                            const float sr = cfg.ca_red_cyan * Kc;
                            const float sb = cfg.ca_blue_yellow * Kc;
                            const float* img = (s3 != NULL) ? s3 : src;
                            pr = fd_lo_sample_rgb(img, W, H, (float)x + dirx * sr,
                                                  (float)gi + diry * sr, 0, s3 == NULL, linear);
                            pb = fd_lo_sample_rgb(img, W, H, (float)x - dirx * sb,
                                                  (float)gi - diry * sb, 2, s3 == NULL, linear);
                        }
                        const float fac = fd_lo_vignette_factor(rr, br, bg, bb, cfg);
                        pr *= fac; pg *= fac; pb *= fac;
                        const float bl = (float)acc * invn_q;   /* double-vertical bloom */
                        pr += FD_LO_HALO_R * cfg.halation_strength * bl;
                        pg += FD_LO_HALO_G * cfg.halation_strength * bl;
                        pb += FD_LO_HALO_B * cfg.halation_strength * bl;
                        dst[g3]     = fd_lo_encode_out(br + (pr - br) * w, linear);
                        dst[g3 + 1] = fd_lo_encode_out(bg + (pg - bg) * w, linear);
                        dst[g3 + 2] = fd_lo_encode_out(bb + (pb - bb) * w, linear);
                    }
                    if (k < 3) {                              /* slide window by one row */
                        int ga = gi + R + 1;
                        ga = ga > H - 1 ? H - 1 : ga;         /* gi+R+1 >= 0 always */
                        int gb = gi - R;
                        gb = gb < 0 ? 0 : (gb > H - 1 ? H - 1 : gb);
                        acc += sh1[(size_t)(ga - k_lo) * TX + tx] - sh1[(size_t)(gb - k_lo) * TX + tx];
                    }
                }
            }
            __syncthreads();                                  /* next-tile barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_lo_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static unsigned fd_lo_grid_for(size_t n) {
    size_t b = (n + FD_LO_BLOCK - 1) / FD_LO_BLOCK;   /* grid-stride kernels cover the rest */
    if (b > 65535u) b = 65535u;
    return (unsigned)b;
}

/* Wrap-safe byte-range intersection test: returns 1 iff [a,a+asize) and [b,b+bsize)
 * intersect under true integer arithmetic (partial overlaps included). Ranges whose
 * end would wrap the address space are reported as overlapping — a conservative
 * rejection of pathological pointers rather than a silent accept. */
static int fd_lo_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    if (asize == 0 || bsize == 0) return 0;
    const uintptr_t maxu = ~(uintptr_t)0;
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    if (maxu - pa < asize - 1u) return 1;               /* a-range wraps -> conservative hit */
    if (maxu - pb < bsize - 1u) return 1;               /* b-range wraps -> conservative hit */
    const uintptr_t ea = pa + asize, eb = pb + bsize;   /* now guaranteed wrap-free */
    return pa < eb && pb < ea;                          /* half-open interval intersection */
}

/* Process-wide scratch cache for spatial-sampling paths (alloc-once, mutex-guarded):
 * repeated vignette+CA / halation calls reuse one device block instead of paying a
 * per-call cudaMalloc/cudaFree round trip (which alone can exceed the <3ms budget at
 * 26MP). The buffer only grows; it is never freed while the process lives. */
struct FditLoScratchCache {
    std::mutex mtx;
    float* buf = NULL;         /* NSDMI: deterministic static initialization */
    size_t bytes = 0;
};
static FditLoScratchCache g_lo_scratch;

/* Process-teardown cleanup: free the cached scratch block under the mutex so
 * repeated warm calls keep a 0-byte VRAM delta and teardown is clean. */
static void fd_lo_scratch_cleanup() {
    std::lock_guard<std::mutex> lk(g_lo_scratch.mtx);
    if (g_lo_scratch.buf != NULL) {
        cudaFree(g_lo_scratch.buf);
        g_lo_scratch.buf = NULL;
        g_lo_scratch.bytes = 0;
    }
}

/* Acquire (or grow-and-replace) the cached scratch block; NULL on allocation failure.
 * Caller MUST hold g_lo_scratch.mtx. The grow path allocates the new block FIRST and
 * releases the old one only after the new allocation succeeded, so a failed grow can
 * never orphan or shrink live VRAM. */
static float* fd_lo_scratch_get(size_t need_bytes) {
    if (g_lo_scratch.buf != NULL && g_lo_scratch.bytes >= need_bytes) return g_lo_scratch.buf;
    static bool registered = false;                  /* called under g_lo_scratch.mtx */
    if (!registered) { registered = true; std::atexit(fd_lo_scratch_cleanup); }
    float* p = NULL;
    cudaError_t e = cudaMalloc(&p, need_bytes);
    if (e != cudaSuccess || p == NULL) return NULL;     /* keep old cache intact on failure */
    if (g_lo_scratch.buf != NULL) cudaFree(g_lo_scratch.buf);   /* replace: old freed after new OK */
    g_lo_scratch.buf = p; g_lo_scratch.bytes = need_bytes;
    return p;
}

static int fd_lo_f32_in_range(float v, double lo, double hi) {
    return isfinite((double)v) && (double)v >= lo && (double)v <= hi;
}

static int fd_lo_cfg_valid(const FditLensOpticsConfig* c) {
    if (!fd_lo_f32_in_range(c->vignette_amount, -1.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->vignette_midpoint, 0.05, 0.95)) return 0;
    if (!fd_lo_f32_in_range(c->vignette_roundness, -1.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->vignette_feather, 0.05, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->vignette_highlight_protect, 0.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->center_x, 0.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->center_y, 0.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->ca_red_cyan, -0.01, 0.01)) return 0;
    if (!fd_lo_f32_in_range(c->ca_blue_yellow, -0.01, 0.01)) return 0;
    if (!fd_lo_f32_in_range(c->halation_strength, 0.0, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->halation_threshold, 0.5, 1.0)) return 0;
    if (!fd_lo_f32_in_range(c->opacity, 0.0, 1.0)) return 0;
    if (c->halation_radius_px < 1 || c->halation_radius_px > 32) return 0;
    if (c->is_linear != 0 && c->is_linear != 1) return 0;
    if (c->invert_mask != 0 && c->invert_mask != 1) return 0;
    return 1;                                        /* reserved[] ignored by design */
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_lens_optics_default_config(FditLensOpticsConfig* out_cfg) {
    if (out_cfg == NULL) return;                     /* NULL-safe no-op */
    out_cfg->vignette_amount = 0.35f;
    out_cfg->vignette_midpoint = 0.62f;
    out_cfg->vignette_roundness = 0.0f;
    out_cfg->vignette_feather = 0.45f;
    out_cfg->vignette_highlight_protect = 0.7f;
    out_cfg->center_x = 0.5f;
    out_cfg->center_y = 0.5f;
    out_cfg->ca_red_cyan = 0.0f;
    out_cfg->ca_blue_yellow = 0.0f;
    out_cfg->halation_strength = 0.0f;               /* halation disabled by default */
    out_cfg->halation_threshold = 0.85f;
    out_cfg->halation_radius_px = 6;
    out_cfg->opacity = 1.0f;
    out_cfg->is_linear = 0;
    out_cfg->invert_mask = 0;
    out_cfg->reserved[0] = 0.0f;
}

/* Legacy implementation (Wave FD-W22b): kept verbatim for A/B testing behind the
 * dynamic FDIT_LENS_OPTICS_LEGACY=1 env toggle — 7 halation launches over a 5*n
 * scratch block. */
static int32_t fd_lo_apply_legacy(const float* src, float* dst, const float* mask,
                                  int width, int height,
                                  const FditLensOpticsConfig* cfg, cudaStream_t stream) {
    if (src == NULL || dst == NULL || cfg == NULL) return -1;
    if (width <= 0 || height <= 0) return -2;

    size_t n = 0, bytes3 = 0, bytes5 = 0;
    if (!fd_lo_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;
    if (!fd_lo_mul_ok(n, 3u * sizeof(float), &bytes3)) return -2;   /* RGB planes */
    if (!fd_lo_mul_ok(n, 5u * sizeof(float), &bytes5)) return -2;   /* + blur ping-pong */

    if (!fd_lo_cfg_valid(cfg)) return -2;

    /* Byte-range overlap rejection between dst and mask: partial overlaps are rejected
     * too (not just exact pointer equality), with wrap-safe uintptr range arithmetic.
     * A NULL mask skips the check entirely. */
    if (mask != NULL && fd_lo_ranges_overlap(dst, bytes3, mask, n * sizeof(float))) return -2;

    /* Reject partial src/dst byte-range overlap as well: any overlapping-but-unequal
     * RGB ranges are undefined sampling/copy behavior. Exact dst == src in-place stays
     * legal (handled by the staged/pointwise paths below). */
    if (dst != src && fd_lo_ranges_overlap(src, bytes3, dst, bytes3)) return -2;

    const int ca_active = (cfg->ca_red_cyan != 0.0f || cfg->ca_blue_yellow != 0.0f);
    const int halo_active = (cfg->halation_strength > 0.0f);

    /* Identity fast path: opacity == 0 or fully neutral config -> raw bit-exact copy
     * (never sanitizes/masks), guarded by if(dst != src); dst == src is a no-op. */
    const int neutral = (cfg->opacity == 0.0f) ||
                        (!ca_active && !halo_active && cfg->vignette_amount == 0.0f);
    if (neutral) {
        if (dst == src) return 0;                    /* already bit-identical */
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes3, cudaMemcpyDeviceToDevice, stream);
        return e == cudaSuccess ? 0 : -3;
    }

    /* Optical-center normalization: rmax = max corner distance in [0,1]^2 space (>0). */
    const double cx = (double)cfg->center_x, cy = (double)cfg->center_y;
    double rmax = 0.0;
    for (int cu = 0; cu < 2; ++cu) {
        for (int cv = 0; cv < 2; ++cv) {
            const double ddx = (double)cu - cx, ddy = (double)cv - cy;
            const double d = sqrt(ddx * ddx + ddy * ddy);
            if (d > rmax) rmax = d;
        }
    }
    const float inv_rmax = (float)(1.0 / rmax);

    const unsigned blocks = fd_lo_grid_for(n);

    /* Vignette-only active path: pointwise, zero internal allocations, in-place safe. */
    if (!ca_active && !halo_active) {
        fd_lo_vig_only_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, mask, dst, width, height, *cfg, inv_rmax);
        cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? 0 : -3;
    }

    /* CA-only out-of-place fast path: with halation off and dst != src the main kernel
     * can sanitize raw src inline per tap — NO prep pass and NO scratch allocation at
     * all (spatial sampling never races writes here). Saves the full extra sanitize
     * pass over the image (~26MP latency win). */
    if (!halo_active && dst != src) {
        fd_lo_main_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, NULL, mask, dst,
                                                              width, height, *cfg, inv_rmax,
                                                              ca_active /* == 1 */, 0, 1);
        cudaError_t e0 = cudaGetLastError();
        return e0 == cudaSuccess ? 0 : -3;
    }

    /* Spatial-sampling paths: sanitized RGB copy (3n floats) plus optional blur
     * ping-pong planes (2n floats), acquired from the alloc-once mutex-guarded cache
     * above. The lock is held across the whole launch sequence so a concurrent grow
     * can never free a buffer an in-flight launch still references. */
    const size_t need = halo_active ? bytes5 : bytes3;
    std::lock_guard<std::mutex> lk(g_lo_scratch.mtx);
    float* base = fd_lo_scratch_get(need);              /* NULL on allocation failure */
    if (base == NULL) return -3;                        /* cache untouched: no leak */

    float* s3 = base;                                   /* sanitized RGB scratch */
    float* t0 = halo_active ? base + 3 * n : NULL;      /* specular / blur plane A */
    float* t1 = halo_active ? t0 + n : NULL;            /* blur ping-pong plane B */

    fd_lo_prep_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, s3, width, height, cfg->is_linear);

    if (halo_active) {
        const int R = cfg->halation_radius_px;          /* [1,32] validated above */
        fd_lo_specular_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(s3, t0, width, height, cfg->halation_threshold);

        /* int64-safe tile counts capped at 65535 — kernels' stride loops cover the rest. */
        unsigned gxh = (unsigned)(((size_t)width + FD_LO_TILE_H - 1) / FD_LO_TILE_H);
        unsigned gyh = (size_t)height < 65535u ? (unsigned)height : 65535u;
        unsigned gxv = (unsigned)(((size_t)width + FD_LO_TILE_X - 1) / FD_LO_TILE_X);
        unsigned gyv = (unsigned)(((size_t)height + FD_LO_TILE_Y - 1) / FD_LO_TILE_Y);
        if (gxh > 65535u) gxh = 65535u;
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const size_t sm_h = ((size_t)FD_LO_TILE_H + 2u * (size_t)R) * sizeof(float);
        const size_t sm_v = ((size_t)FD_LO_TILE_Y + 2u * (size_t)R) * (size_t)FD_LO_TILE_X * sizeof(float);
        const dim3 gh(gxh, gyh), gv(gxv, gyv);

        /* Two H+V iterations (4 coalesced SMEM box passes, divisor exactly 2R+1 each)
         * approximate a Gaussian; planes stay disjoint per launch (t0<->t1 ping-pong). */
        fd_lo_box_h_kernel<<<gh, FD_LO_BLOCK, sm_h, stream>>>(t0, t1, width, height, R);
        fd_lo_box_v_kernel<<<gv, FD_LO_BLOCK, sm_v, stream>>>(t1, t0, width, height, R);
        fd_lo_box_h_kernel<<<gh, FD_LO_BLOCK, sm_h, stream>>>(t0, t1, width, height, R);
        fd_lo_box_v_kernel<<<gv, FD_LO_BLOCK, sm_v, stream>>>(t1, t0, width, height, R);
    }

    fd_lo_main_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(s3, halo_active ? t0 : NULL, mask, dst,
                                                          width, height, *cfg, inv_rmax,
                                                          ca_active, halo_active, 0 /* scratch pre-sanitized */);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;                 /* scratch stays cached (no per-call free) */
}

/* SoL implementation (Wave FD-W30m): identical validation / error-code / edge-case
 * semantics as the legacy path, but the halation cascade collapses to TWO O(1)
 * kernel launches over a compacted scratch pool:
 *   Case A (!ca_active && dst != src): 1*n floats (t0 only)  -> -80% VRAM vs 5*n.
 *   Case B ( ca_active ||  dst == src): 4*n floats (s3+t0)   -> -20% VRAM vs 5*n.
 * Kernel 1 emits the sanitized plane as a side product when s3 is needed, so no
 * separate prep pass exists. */
static int32_t fd_lo_apply_sol(const float* src, float* dst, const float* mask,
                               int width, int height,
                               const FditLensOpticsConfig* cfg, cudaStream_t stream) {
    if (src == NULL || dst == NULL || cfg == NULL) return -1;
    if (width <= 0 || height <= 0) return -2;

    size_t n = 0, bytes3 = 0;
    if (!fd_lo_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;
    if (!fd_lo_mul_ok(n, 3u * sizeof(float), &bytes3)) return -2;   /* RGB planes */

    if (!fd_lo_cfg_valid(cfg)) return -2;

    /* Byte-range overlap rejection between dst and mask (partial overlaps included,
     * wrap-safe uintptr arithmetic; NULL mask skips the check). */
    if (mask != NULL && fd_lo_ranges_overlap(dst, bytes3, mask, n * sizeof(float))) return -2;

    /* Reject partial src/dst byte-range overlap; exact dst == src in-place stays legal. */
    if (dst != src && fd_lo_ranges_overlap(src, bytes3, dst, bytes3)) return -2;

    const int ca_active = (cfg->ca_red_cyan != 0.0f || cfg->ca_blue_yellow != 0.0f);
    const int halo_active = (cfg->halation_strength > 0.0f);

    /* Identity fast path: opacity == 0 or fully neutral config -> raw bit-exact copy
     * (never sanitizes/masks), guarded by if(dst != src); dst == src is a no-op. */
    const int neutral = (cfg->opacity == 0.0f) ||
                        (!ca_active && !halo_active && cfg->vignette_amount == 0.0f);
    if (neutral) {
        if (dst == src) return 0;                    /* already bit-identical */
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes3, cudaMemcpyDeviceToDevice, stream);
        return e == cudaSuccess ? 0 : -3;
    }

    /* Optical-center normalization: rmax = max corner distance in [0,1]^2 space (>0). */
    const double cx = (double)cfg->center_x, cy = (double)cfg->center_y;
    double rmax = 0.0;
    for (int cu = 0; cu < 2; ++cu) {
        for (int cv = 0; cv < 2; ++cv) {
            const double ddx = (double)cu - cx, ddy = (double)cv - cy;
            const double d = sqrt(ddx * ddx + ddy * ddy);
            if (d > rmax) rmax = d;
        }
    }
    const float inv_rmax = (float)(1.0 / rmax);

    const unsigned blocks = fd_lo_grid_for(n);

    /* Vignette-only active path: pointwise, zero internal allocations, in-place safe. */
    if (!ca_active && !halo_active) {
        fd_lo_vig_only_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, mask, dst, width, height, *cfg, inv_rmax);
        cudaError_t e = cudaGetLastError();
        return e == cudaSuccess ? 0 : -3;
    }

    /* CA-only out-of-place fast path: unchanged from legacy (inline sanitize per tap,
     * NO scratch at all — spatial sampling never races writes here). */
    if (!halo_active && dst != src) {
        fd_lo_main_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, NULL, mask, dst,
                                                              width, height, *cfg, inv_rmax,
                                                              ca_active /* == 1 */, 0, 1);
        cudaError_t e0 = cudaGetLastError();
        return e0 == cudaSuccess ? 0 : -3;
    }

    /* CA-only in-place path: halation off with dst == src — stage the sanitized RGB
     * plane (3n floats) through the shared cache, then run the legacy main kernel
     * reading it pre-sanitized (spatial sampling would otherwise race raw-src writes). */
    if (!halo_active && dst == src) {
        std::lock_guard<std::mutex> lk(g_lo_scratch.mtx);
        float* base = fd_lo_scratch_get(bytes3);          /* NULL on allocation failure */
        if (base == NULL) return -3;                      /* cache untouched: no leak */
        fd_lo_prep_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(src, base, width, height, cfg->is_linear);
        fd_lo_main_kernel<<<blocks, FD_LO_BLOCK, 0, stream>>>(base, NULL, mask, dst,
                                                              width, height, *cfg, inv_rmax,
                                                              ca_active /* == 1 */, 0, 0);
        cudaError_t e1 = cudaGetLastError();
        return e1 == cudaSuccess ? 0 : -3;
    }

    /* Halation-active paths: the SoL 2-kernel cascade over the compacted pool.
     * The lock is held across the whole launch sequence so a concurrent grow can
     * never free a buffer an in-flight launch still references. */
    const int R = cfg->halation_radius_px;                 /* [1,32] validated above */
    const int case_b = ca_active || (dst == src);
    const size_t need = case_b ? (bytes3 + n * sizeof(float))   /* s3[3n] + t0[1n] */
                               : (n * sizeof(float));           /* t0 only: -80% VRAM */
    std::lock_guard<std::mutex> lk(g_lo_scratch.mtx);
    float* base = fd_lo_scratch_get(need);              /* NULL on allocation failure */
    if (base == NULL) return -3;                        /* cache untouched: no leak */

    float* s3 = case_b ? base : NULL;                   /* sanitized RGB scratch plane */
    float* t0 = case_b ? base + 3 * n : base;           /* bloom plane (double-boxed spec) */

    /* Kernel 1: fused prep + specular + double horizontal box blur (+ optional s3 emit). */
    unsigned gxh = (unsigned)(((size_t)width + FD_LO_SOL_TJ - 1) / FD_LO_SOL_TJ);
    unsigned gyh = (size_t)height < 65535u ? (unsigned)height : 65535u;
    if (gxh > 65535u) gxh = 65535u;
    fd_lo_h2_spec_sol<<<dim3(gxh, gyh), FD_LO_BLOCK, 0, stream>>>(src, s3, t0,
                                                                 width, height, R,
                                                                 cfg->halation_threshold,
                                                                 cfg->is_linear);

    /* Kernel 2: fused double vertical box blur + main pixel math. Dynamic SMEM is
     * sized for the worst-case tile (Kmax <= min(H, TY+2R), N0max = Kmax+2R):
     * <= 32 KiB even at R=32 — no cudaFuncSetAttribute needed. */
    unsigned gxv = (unsigned)(((size_t)width + FD_LO_TILE_X - 1) / FD_LO_TILE_X);
    unsigned gyv = (unsigned)(((size_t)height + FD_LO_SOL_TY - 1) / FD_LO_SOL_TY);
    if (gxv > 65535u) gxv = 65535u;
    if (gyv > 65535u) gyv = 65535u;
    const int Kmax = (height < FD_LO_SOL_TY + 2 * R) ? height : (FD_LO_SOL_TY + 2 * R);
    const size_t smem = ((size_t)(Kmax + 2 * R) * FD_LO_TILE_X + (size_t)Kmax * FD_LO_TILE_X)
                        * sizeof(uint32_t);
    fd_lo_v2_main_sol<<<dim3(gxv, gyv), FD_LO_BLOCK, smem, stream>>>(src, s3, t0, mask, dst,
                                                                     width, height, *cfg,
                                                                     inv_rmax, ca_active);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;                 /* scratch stays cached (no per-call free) */
}

/* Public entry point: the FDIT_LENS_OPTICS_LEGACY env toggle is read on EVERY call —
 * "1" runs the legacy 7-launch kernels verbatim (A/B testing), anything else runs the
 * SoL 2-kernel cascade. Both paths share identical validation and error codes. */
FDIT_API int32_t fdit_lens_optics_apply_f32(const float* src, float* dst, const float* mask,
                                            int width, int height,
                                            const FditLensOpticsConfig* cfg, cudaStream_t stream) {
    const char* legacy_env = getenv("FDIT_LENS_OPTICS_LEGACY");
    if (legacy_env != NULL && legacy_env[0] == '1' && legacy_env[1] == '\0')
        return fd_lo_apply_legacy(src, dst, mask, width, height, cfg, stream);
    return fd_lo_apply_sol(src, dst, mask, width, height, cfg, stream);
}
