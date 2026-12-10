/*
 * Ferrite-DiT Wave FD-W15a — Pore Grafting + COFb OKLCH Mix (pure CUDA).
 *
 *   Algorithm 1: `fdit_pore_graft_rgb_f32` — Exact Band-1 bandpass change-gated pore grafting
 *   (3P `imaging_io.py:1432`). Separable horizontal + vertical Gaussian kernels with exact
 *   BORDER_REFLECT_101 folding (period-2(W-1) reflection, safe for tiny W/H), truncated radius
 *   R = min(max(1, ceil(3*sigma)), 64), normalized kernel weights computed once per sigma into a
 *   small device LUT carved from the caller workspace (no per-thread local arrays -> no spills).
 *   Low-frequency split at sigma_pore; optional CIE Lab Band-1 bandpass difference gate
 *   (IEC 61966-2-1 sRGB EOTF -> D65 XYZ -> Lab L in [0,100]); meso-scale delta smoothing with
 *   boost; smoothstep change gate; high-frequency recombination; optional protect-map lock.
 *   Gaussian-blur linearity is exploited on the orig/ai difference planes (Lab diff for the gate,
 *   RGB diff for the LF/HF split), cutting the separable-blur count from 7 pairs to 4 and shrinking
 *   the workspace; the horizontal pass is staged through shared memory.
 *   All temporaries are carved from the caller-provided 256B-aligned workspace with 256B-aligned
 *   offsets — zero hidden cudaMalloc, zero cudaMemcpy inside the hot path, CUDA-Graph capture safe.
 *   Non-finite input pixels are sanitized to 0.0f at every read so outputs are always finite.
 *
 *   Algorithm 2: `fdit_cofb_oklch_mix_rgb_f32` — COFb (arXiv:2606.15352) continuous chroma-gated
 *   OKLCH <-> Oklab interpolation. Single-pass kernel, 0 B workspace. Björn Ottosson exact Oklab
 *   forward/inverse; per-pixel blend of linear-Oklab lerp and shortest-arc polar OKLCH lerp gated by
 *   w = C_eff^n / (C_eff^n + sigma^n), C_eff = min(C_a, C_b), evaluated stably via r = C_eff/sigma;
 *   w = 1/(1+pow(r,-n)) for r > 0 else 0. t <= 0 / t >= 1 emit bitwise copies of A / B.
 *
 * Error codes (house style): NULL required pointer -> -1; bad dims/flag/cfg/overlap/misalignment/
 * insufficient workspace -> -2. Exact full aliasing where documented is allowed; partial overlap is
 * rejected. Kernels are grid-stride (grid <= 4096, block = 256) with int64_t element indexing and
 * are declared `static __global__` outside any anonymous namespace.
 */

#include "fdit_pore_graft.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* ================================================================== */
/* Small shared helpers (file scope, internal linkage).               */
/* ================================================================== */

static inline bool pg_ptr_aligned4(const void* p) {
    return ((uintptr_t)p & (uintptr_t)3u) == 0u;
}

static inline uintptr_t pg_range_end(uintptr_t base, size_t n) {
    uintptr_t e = base + n;
    if (e < base) e = ~(uintptr_t)0;   /* saturate on wrap: wrap-free ranges */
    return e;
}

static inline bool pg_overlap(const void* pa, size_t na, const void* pb, size_t nb) {
    const uintptr_t a = (uintptr_t)pa, b = (uintptr_t)pb;
    return a < pg_range_end(b, nb) && b < pg_range_end(a, na);
}

static inline unsigned pg_grid(int64_t n) {
    int64_t g = (n + 255) / 256;
    return g < 4096 ? (unsigned)g : 4096u;         /* grid <= 4096 per house contract */
}

/* Wave FD-W30s tiled-kernel grid: one block per tile (clamped to [1, 4096]). NEVER feed n_tiles
 * to pg_grid(), which divides by 256 and would under-launch every *_sol tiled kernel. */
static inline unsigned pg_tile_grid(int64_t n_tiles) {
    unsigned g = (unsigned)(n_tiles < 4096 ? n_tiles : 4096);
    return g < 1u ? 1u : g;
}

static inline int64_t pg_align256(int64_t v) {
    return (v + 255) & ~((int64_t)255);
}

/* ================================================================== */
/* Device helpers.                                                     */
/* ================================================================== */

static __device__ __forceinline__ float pg_fin(float v) {
    return isfinite(v) ? v : 0.0f;                 /* sanitize non-finite to 0.0f */
}

static __device__ __forceinline__ float pg_clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

/* BORDER_REFLECT_101 index folding for arbitrary |i| and tiny n: period p = 2*(n-1). */
static __device__ __forceinline__ int pg_refl(int64_t i, int n) {
    if (n <= 1) return 0;
    const int64_t p = (int64_t)2 * (n - 1);
    int64_t r = i % p;
    if (r < 0) r += p;
    if (r > (int64_t)(n - 1)) r = p - r;
    return (int)r;
}

static __device__ __forceinline__ float pg_srgb_decode_f(float c) {
    if (!(c > 0.04045f)) return c * (1.0f / 12.92f);
    return powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float pg_srgb_encode_f(float c) {
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* IEC 61966-2-1 sRGB EOTF + D65 XYZ -> CIE Lab (L in [0,100]). */
static __device__ __forceinline__ void pg_rgb_to_lab_f(float r, float g, float b, int lin,
                                       float& L, float& A, float& Bc) {
    if (!lin) {
        r = pg_srgb_decode_f(r); g = pg_srgb_decode_f(g); b = pg_srgb_decode_f(b);
        r = pg_fin(r); g = pg_fin(g); b = pg_fin(b);      /* pow domain guard */
    }
    const float X = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
    const float Y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
    const float Z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;
    const float eps = 216.0f / 24389.0f;                  /* 6^6/29^3 */
    const float kappa = 24389.0f / 27.0f;                 /* 29^3/3^3 */
    const float rx = X / 0.95047f, ry = Y / 1.0f, rz = Z / 1.08883f;   /* D65 white */
    const float fx = (rx > eps) ? cbrtf(rx) : (kappa * rx + 16.0f) * (1.0f / 116.0f);
    const float fy = (ry > eps) ? cbrtf(ry) : (kappa * ry + 16.0f) * (1.0f / 116.0f);
    const float fz = (rz > eps) ? cbrtf(rz) : (kappa * rz + 16.0f) * (1.0f / 116.0f);
    L  = 116.0f * fy - 16.0f;
    A  = 500.0f * (fx - fy);
    Bc = 200.0f * (fy - fz);
}

/* ================================================================== */
/* Wave FD-W30s Speed-of-Light device helpers (SFU-only transcendentals,
 * zero stack frame).                                                   */
/* ================================================================== */

static __device__ __forceinline__ float pg_srgb_decode_sol(float c) {
    if (!(c > 0.04045f)) return c * (1.0f / 12.92f);
    const float t = (c + 0.055f) * (1.0f / 1.055f);
    return t * t * exp2f(0.4f * log2f(t));                 /* t^2 * t^0.4 == t^2.4 */
}

static __device__ __forceinline__ float pg_srgb_encode_sol(float c) {
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * (sqrtf(c) * exp2f((-1.0f / 12.0f) * log2f(c))) - 0.055f;   /* c^(5/12) */
}

static __device__ __forceinline__ float pg_cbrt_sol(float x) {
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0.0f;                          /* also sanitizes NaN -> 0 */
    float y = exp2f((1.0f / 3.0f) * log2f(ax));             /* SFU cube-root seed */
    const float y3 = y * y * y;
    y = y * (y3 + 2.0f * ax) / (2.0f * y3 + ax);            /* one Newton step: O(seed^2) */
    return copysignf(y, x);
}

/* IEC 61966-2-1 sRGB EOTF + D65 XYZ -> CIE Lab (L in [0,100]), SFU transcoders / SFU cbrt. */
static __device__ __forceinline__ void pg_rgb_to_lab_sol(float r, float g, float b, int lin,
                                         float& L, float& A, float& Bc) {
    if (!lin) {
        r = pg_srgb_decode_sol(r); g = pg_srgb_decode_sol(g); b = pg_srgb_decode_sol(b);
        r = pg_fin(r); g = pg_fin(g); b = pg_fin(b);      /* pow domain guard */
    }
    const float X = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
    const float Y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
    const float Z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;
    const float eps = 216.0f / 24389.0f;                  /* 6^6/29^3 */
    const float kappa = 24389.0f / 27.0f;                 /* 29^3/3^3 */
    const float rx = X / 0.95047f, ry = Y / 1.0f, rz = Z / 1.08883f;   /* D65 white */
    const float fx = (rx > eps) ? pg_cbrt_sol(rx) : (kappa * rx + 16.0f) * (1.0f / 116.0f);
    const float fy = (ry > eps) ? pg_cbrt_sol(ry) : (kappa * ry + 16.0f) * (1.0f / 116.0f);
    const float fz = (rz > eps) ? pg_cbrt_sol(rz) : (kappa * rz + 16.0f) * (1.0f / 116.0f);
    L  = 116.0f * fy - 16.0f;
    A  = 500.0f * (fx - fy);
    Bc = 200.0f * (fy - fz);
}

/* Björn Ottosson exact Oklab forward (SFU cbrt form). */
static __device__ __forceinline__ void pg_oklab_fwd_sol(float r, float g, float b,
                                        float& L, float& A, float& Bc) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = pg_cbrt_sol(l), m_ = pg_cbrt_sol(m), s_ = pg_cbrt_sol(s);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    Bc = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

/* Björn Ottosson exact Oklab forward / inverse (FP32 device form). */
static __device__ __forceinline__ void pg_oklab_fwd_f(float r, float g, float b,
                                      float& L, float& A, float& Bc) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = cbrtf(l), m_ = cbrtf(m), s_ = cbrtf(s);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    A  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    Bc = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ __forceinline__ void pg_oklab_inv_f(float L, float A, float Bc,
                                      float& r, float& g, float& b) {
    const float l_ = L + 0.3963377774f * A + 0.2158037573f * Bc;
    const float m_ = L - 0.1055613458f * A - 0.0638541728f * Bc;
    const float s_ = L - 0.0894841775f * A - 1.2914855480f * Bc;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* ================================================================== */
/* __global__ kernels — static, file scope, outside anonymous names.   */
/* ================================================================== */

/* Normalized truncated-Gaussian kernel weights for k in [-R, R] into kw[0 .. 2R]. */
static __global__ void pg_k_fill_lut(float* __restrict__ kw, float sigma, int R) {
    /* Single thread: two-pass recompute keeps LOCAL:0 (no per-thread weight array). */
    const float s2 = 2.0f * sigma * sigma;
    float sum = 0.0f;
    for (int k = -R; k <= R; ++k) {
        const float d = (float)k;
        sum += expf(-(d * d) / s2);
    }
    const float inv = 1.0f / sum;
    for (int k = -R; k <= R; ++k) {
        const float d = (float)k;
        kw[k + R] = expf(-(d * d) / s2) * inv;
    }
}

/* Horizontal Gaussian pass staged through shared memory: each block tiles TH rows x TW columns; the
 * halo [x0-R, x0+TW+R) is loaded once per staged row with BORDER_REFLECT_101 folding applied at load
 * time, so the inner accumulation is mod-free smem reads (kw is staged into smem too). Requires
 * R <= 64 and ch <= 3 (guaranteed by radius_of and every call site). */
static __global__ void pg_k_blur_h_smem(const float* __restrict__ src, float* __restrict__ dst,
                                        int W, int H, int ch, int R, const float* __restrict__ kw) {
    const int TW = 64;
    const int TH = 8;
    const int SW = TW + 2 * R;                          /* slots staged per row */
    __shared__ float s_tile[TH * (TW + 128) * 3];       /* worst case R=64, ch=3 -> 18 KB */
    __shared__ float s_kw[129];                         /* worst case 2R+1 = 129 */

    const int tiles_x = (W + TW - 1) / TW;
    const int64_t n_tiles = (int64_t)tiles_x * ((H + TH - 1) / TH);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {   /* one tile per block iteration */
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
        const int64_t slot_ch = (int64_t)SW * ch;
        const int64_t n_load = (int64_t)rows * slot_ch;
        for (int64_t j = threadIdx.x; j < n_load; j += blockDim.x) {
            const int r    = (int)(j / slot_ch);
            const int rem  = (int)(j - (int64_t)r * slot_ch);
            const int slot = rem / ch;
            const int ci   = rem - slot * ch;
            const int sx   = pg_refl((int64_t)x0 - R + slot, W);
            s_tile[(r * SW + slot) * ch + ci] = pg_fin(src[((int64_t)(y0 + r) * W + sx) * ch + ci]);
        }
        __syncthreads();
        const int64_t pix_ch = (int64_t)TW * ch;
        const int64_t n_out = (int64_t)rows * pix_ch;
        for (int64_t j = threadIdx.x; j < n_out; j += blockDim.x) {
            const int r   = (int)(j / pix_ch);
            const int rem = (int)(j - (int64_t)r * pix_ch);
            const int cx  = rem / ch;
            const int ci  = rem - cx * ch;
            const int x   = x0 + cx;
            if (x >= W) continue;
            float acc = 0.0f;
            /* Slot of tap k=0 is cx + R: staged slot s holds column x0 - R + s (see load loop), so
             * column x + k = x0 + cx + k lives at slot cx + R + k. The +R offset was previously
             * missing -> reads drifted into the previous row / outside the halo (OOB smem). */
            const int64_t rowbase = (int64_t)r * SW + cx + R;
            for (int k = -R; k <= R; ++k) {
                acc += s_kw[k + R] * s_tile[(rowbase + k) * ch + ci];
            }
            dst[((int64_t)(y0 + r) * W + x) * ch + ci] = acc;
        }
        __syncthreads();                                           /* smem reuse guard for next tile */
    }
}

/* Vertical Gaussian pass staged through shared memory over the flattened [H, W*ch] grid: each block
 * tiles TH rows x TC columns; the halo [y0-R, y0+TH+R) is loaded once per staged column with
 * BORDER_REFLECT_101 folding applied at load time (no horizontal halo is needed: the blur runs along
 * rows), so the inner accumulation is mod-free smem reads (kw is staged into smem too). Requires
 * R <= 64 (guaranteed by radius_of). */
static __global__ void pg_k_blur_v_smem(const float* __restrict__ src, float* __restrict__ dst,
                                        int Wch, int H, int R, const float* __restrict__ kw) {
    const int TC = 32;                          /* columns per tile over the W*ch axis */
    const int TH = 32;                          /* rows per tile */
    const int SH = TH + 2 * R;                  /* staged rows incl. halo (R <= 64 -> SH <= 160) */
    __shared__ float s_tile[(TH + 128) * TC];   /* worst case R=64 -> 20 KB */
    __shared__ float s_kw[129];                 /* worst case 2R+1 = 129 */

    const int tiles_x = (Wch + TC - 1) / TC;
    const int64_t n_tiles = (int64_t)tiles_x * ((H + TH - 1) / TH);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {   /* one tile per block iteration */
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (Wch - c0) < TC ? (Wch - c0) : TC;
        for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
        const int64_t n_load = (int64_t)SH * TC;
        for (int64_t j = threadIdx.x; j < n_load; j += blockDim.x) {
            const int r  = (int)(j / TC);
            const int c  = (int)(j - (int64_t)r * TC);
            const int sy = pg_refl((int64_t)y0 - R + r, H);
            s_tile[r * TC + c] = ((c0 + c) < Wch) ? pg_fin(src[(int64_t)sy * Wch + c0 + c]) : 0.0f;
        }
        __syncthreads();
        const int64_t n_out = (int64_t)rows * TC;
        for (int64_t j = threadIdx.x; j < n_out; j += blockDim.x) {
            const int r = (int)(j / TC);
            const int c = (int)(j - (int64_t)r * TC);
            if (c >= cols) continue;
            float acc = 0.0f;
            for (int k = -R; k <= R; ++k) {
                /* staged slot s holds source row y0 - R + s (see load loop), so row y0+r+k
                 * lives at staged index r + k + R; range [0, SH) for r < rows. */
                acc += s_kw[k + R] * s_tile[((r + k + R) * TC) + c];
            }
            dst[(int64_t)(y0 + r) * Wch + c0 + c] = acc;
        }
        __syncthreads();                                           /* smem reuse guard for next tile */
    }
}

/* Fast horizontal Gaussian pass over interleaved RGB [H,W,3]: TW=128 columns x TH=2 rows per tile,
 * blockDim.x = 256 (thread = row tid>>7 x column tid&127). Kernel weights are staged into smem ONCE
 * before the tile loop; pixel loops use power-of-2 bitshifts/masks instead of integer division;
 * interior tiles skip BORDER_REFLECT_101 folding entirely; symmetric Gaussian taps share one weight
 * load per pair over planar stride-256 smem rows (zero stride-3 bank conflicts). Requires R <= 64
 * so SW = TW + 2R <= 256 slots fit the fixed-stride staging rows. */
static __global__ void pg_k_blur_h_fast_ch3(const float* __restrict__ src, float* __restrict__ dst,
                                            int W, int H, int R, const float* __restrict__ kw) {
    const int TW = 128;
    const int SW = TW + 2 * R;                          /* <= 256 slots staged per row */
    __shared__ float s_kw[129];                         /* worst case 2R+1 = 129 */
    __shared__ float s_ch[3][2 * 256];                  /* planar channels, stride-256 rows */

    for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
    __syncthreads();                                    /* weights live for the whole tile loop */

    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 1) / 2;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);              /* one div per tile, never per pixel */
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 2;
        const int rows = (H - y0) < 2 ? (H - y0) : 2;
        const bool interior = (x0 >= R) && (x0 + TW + R <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int i = tid; i < SW * 3; i += 256) {   /* linear coalesced RGB load into planar smem */
                    const int s = i / 3;
                    const int c = i - s * 3;
                    s_ch[c][r * 256 + s] = pg_fin(src[(grow + x0 - R + s) * 3 + c]);
                }
            } else {
                for (int s = tid; s < SW; s += 256) {   /* sanitized reflect-folded halo load */
                    const int sx = pg_refl((int64_t)x0 - R + s, W);
                    const float* g = src + (grow + sx) * 3;
                    s_ch[0][r * 256 + s] = pg_fin(g[0]);
                    s_ch[1][r * 256 + s] = pg_fin(g[1]);
                    s_ch[2][r * 256 + s] = pg_fin(g[2]);
                }
            }
        }
        __syncthreads();
        const int r  = tid >> 7;                        /* output row within tile (bitshift, no div) */
        const int cx = tid & 127;                       /* output column within tile (mask, no div) */
        const int x  = x0 + cx;
        if (r < rows && x < W) {
            const int rowbase = r * 256 + cx + R;      /* tap k lives at rowbase +- k */
            float acc0 = s_kw[R] * s_ch[0][rowbase];
            float acc1 = s_kw[R] * s_ch[1][rowbase];
            float acc2 = s_kw[R] * s_ch[2][rowbase];
            for (int k = 1; k <= R; ++k) {             /* symmetric fold: one wk per tap pair */
                const float wk = s_kw[R + k];
                acc0 = fmaf(wk, s_ch[0][rowbase - k] + s_ch[0][rowbase + k], acc0);
                acc1 = fmaf(wk, s_ch[1][rowbase - k] + s_ch[1][rowbase + k], acc1);
                acc2 = fmaf(wk, s_ch[2][rowbase - k] + s_ch[2][rowbase + k], acc2);
            }
            float* d = dst + ((int64_t)(y0 + r) * W + x) * 3;
            d[0] = acc0; d[1] = acc1; d[2] = acc2;
        }
        __syncthreads();                               /* smem reuse guard for next tile */
    }
}

/* Fast horizontal Gaussian pass over a single channel [H,W]: TW=128 columns x TH=4 rows per tile,
 * blockDim.x = 256 with each thread owning TWO output rows along the row axis (rows rbase and
 * rbase+2, rbase = tid>>7), so one symmetric weight load wk is shared across both rows. Same
 * once-staged kw, bitshift/mask coordinates, interior fast path and stride-256 planar staging as
 * pg_k_blur_h_fast_ch3. Requires R <= 64 so SW = TW + 2R <= 256. */
static __global__ void pg_k_blur_h_fast_ch1(const float* __restrict__ src, float* __restrict__ dst,
                                            int W, int H, int R, const float* __restrict__ kw) {
    const int TW = 128;
    const int SW = TW + 2 * R;
    __shared__ float s_kw[129];
    __shared__ float s_tile[4 * 256];                  /* 4 staged rows, stride-256 */

    for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
    __syncthreads();

    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 3) / 4;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);              /* one div per tile, never per pixel */
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 4;
        const int rows = (H - y0) < 4 ? (H - y0) : 4;
        const bool interior = (x0 >= R) && (x0 + TW + R <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int s = tid; s < SW; s += 256) s_tile[r * 256 + s] = pg_fin(src[grow + x0 - R + s]);
            } else {
                for (int s = tid; s < SW; s += 256)
                    s_tile[r * 256 + s] = pg_fin(src[grow + pg_refl((int64_t)x0 - R + s, W)]);
            }
        }
        __syncthreads();
        const int cx    = tid & 127;                   /* output column within tile */
        const int rbase = tid >> 7;                    /* this thread owns rows rbase and rbase+2 */
        const int x     = x0 + cx;
        if (x < W) {
            const int b0 = rbase * 256 + cx + R;
            const int b2 = (rbase + 2) * 256 + cx + R;
            float a0 = s_kw[R] * s_tile[b0];
            float a2 = s_kw[R] * s_tile[b2];
            for (int k = 1; k <= R; ++k) {             /* one wk shared across both rows */
                const float wk = s_kw[R + k];
                a0 = fmaf(wk, s_tile[b0 - k] + s_tile[b0 + k], a0);
                a2 = fmaf(wk, s_tile[b2 - k] + s_tile[b2 + k], a2);
            }
            if (rbase < rows)     dst[(int64_t)(y0 + rbase) * W + x]     = a0;
            if (rbase + 2 < rows) dst[(int64_t)(y0 + rbase + 2) * W + x] = a2;
        }
        __syncthreads();                               /* smem reuse guard for next tile */
    }
}

/* Fast vertical Gaussian pass over the flattened [H, Wch] grid: TC=32 columns x TH=128 rows per
 * tile, blockDim.x = 256 = 8 warps x 32 lanes (lane = tid&31 is the column, warp = tid>>5 owns
 * output rows warp*16 .. warp*16+15 in four register-blocked groups of 4 consecutive rows). SH =
 * TH + 2R <= 256 for R <= 64 drops the halo waste from 73% to 40% at R=43. kw is staged once before
 * the tile loop; staging uses coalesced bitshift/mask indexing; interior tiles skip pg_refl; each
 * symmetric tap pair shares one wk load across all four register accumulators. */
static __global__ void pg_k_blur_v_fast(const float* __restrict__ src, float* __restrict__ dst,
                                        int Wch, int H, int R, const float* __restrict__ kw) {
    const int TC = 32;
    const int TH = 128;
    __shared__ float s_tile[256 * TC];                 /* 32 KB static smem, fixed stride-32 rows */
    __shared__ float s_kw[129];

    for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
    __syncthreads();

    const int tiles_x = (Wch + TC - 1) / TC;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;                         /* staged/computed column */
    const int warp = tid >> 5;                         /* owns output rows warp*16 .. +15 */
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);              /* one div per tile, never per pixel */
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (Wch - c0) < TC ? (Wch - c0) : TC;
        const bool interior = (y0 >= R) && (y0 + TH + R <= H);
        const int SH = TH + 2 * R;
        for (int j = tid; j < SH * TC; j += 256) {      /* coalesced 128B warp reads */
            const int r = j >> 5;
            const int c = j & 31;
            const int sy = interior ? (y0 - R + r) : pg_refl((int64_t)y0 - R + r, H);
            s_tile[r * TC + c] = ((c0 + c) < Wch) ? pg_fin(src[(int64_t)sy * Wch + c0 + c]) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {                   /* four groups of 4 consecutive rows */
            const int r0 = warp * 16 + g * 4;
            const int b0 = (r0 + R) * TC + lane;       /* tap k lives at b0 +- k*TC */
            float a0 = s_kw[R] * s_tile[b0];
            float a1 = s_kw[R] * s_tile[b0 + TC];
            float a2 = s_kw[R] * s_tile[b0 + 2 * TC];
            float a3 = s_kw[R] * s_tile[b0 + 3 * TC];
            for (int k = 1; k <= R; ++k) {             /* one wk shared across all four rows */
                const float wk = s_kw[R + k];
                a0 = fmaf(wk, s_tile[b0 - k * TC] + s_tile[b0 + k * TC], a0);
                a1 = fmaf(wk, s_tile[b0 + TC - k * TC] + s_tile[b0 + TC + k * TC], a1);
                a2 = fmaf(wk, s_tile[b0 + 2 * TC - k * TC] + s_tile[b0 + 2 * TC + k * TC], a2);
                a3 = fmaf(wk, s_tile[b0 + 3 * TC - k * TC] + s_tile[b0 + 3 * TC + k * TC], a3);
            }
            if (r0 < rows     && lane < cols) dst[(int64_t)(y0 + r0) * Wch + c0 + lane]         = a0;
            if (r0 + 1 < rows && lane < cols) dst[(int64_t)(y0 + r0 + 1) * Wch + c0 + lane]     = a1;
            if (r0 + 2 < rows && lane < cols) dst[(int64_t)(y0 + r0 + 2) * Wch + c0 + lane]     = a2;
            if (r0 + 3 < rows && lane < cols) dst[(int64_t)(y0 + r0 + 3) * Wch + c0 + lane]     = a3;
        }
        __syncthreads();                               /* smem reuse guard for next tile */
    }
}

/* Fused vertical blur + delta_eff: identical TC=32 x TH=128 warp-blocked vertical pass over the
 * meso row scratch D_row, but instead of writing a separate D_meso plane the store updates
 * delta_raw in place as max(fin(delta_raw[idx]), fin(a)*meso_boost) — exactly the pg_k_delta_eff
 * formula with the blurred value inlined. Each idx is read and written by exactly one thread, so
 * the in-place update is race-free; eliminates the D_meso write+read (-208 MB @ 26MP). */
static __global__ void pg_k_blur_v_delta_eff_fused(const float* __restrict__ src,
                                                   float* __restrict__ dst_raw,
                                                   int Wch, int H, int R, const float* __restrict__ kw,
                                                   float meso_boost) {
    const int TC = 32;
    const int TH = 128;
    __shared__ float s_tile[256 * TC];                 /* 32 KB static smem */
    __shared__ float s_kw[129];

    for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
    __syncthreads();

    const int tiles_x = (Wch + TC - 1) / TC;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (Wch - c0) < TC ? (Wch - c0) : TC;
        const bool interior = (y0 >= R) && (y0 + TH + R <= H);
        const int SH = TH + 2 * R;
        for (int j = tid; j < SH * TC; j += 256) {
            const int r = j >> 5;
            const int c = j & 31;
            const int sy = interior ? (y0 - R + r) : pg_refl((int64_t)y0 - R + r, H);
            s_tile[r * TC + c] = ((c0 + c) < Wch) ? pg_fin(src[(int64_t)sy * Wch + c0 + c]) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int r0 = warp * 16 + g * 4;
            const int b0 = (r0 + R) * TC + lane;
            float a0 = s_kw[R] * s_tile[b0];
            float a1 = s_kw[R] * s_tile[b0 + TC];
            float a2 = s_kw[R] * s_tile[b0 + 2 * TC];
            float a3 = s_kw[R] * s_tile[b0 + 3 * TC];
            for (int k = 1; k <= R; ++k) {
                const float wk = s_kw[R + k];
                a0 = fmaf(wk, s_tile[b0 - k * TC] + s_tile[b0 + k * TC], a0);
                a1 = fmaf(wk, s_tile[b0 + TC - k * TC] + s_tile[b0 + TC + k * TC], a1);
                a2 = fmaf(wk, s_tile[b0 + 2 * TC - k * TC] + s_tile[b0 + 2 * TC + k * TC], a2);
                a3 = fmaf(wk, s_tile[b0 + 3 * TC - k * TC] + s_tile[b0 + 3 * TC + k * TC], a3);
            }
            if (r0 < rows     && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a0) * meso_boost);
            }
            if (r0 + 1 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 1) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a1) * meso_boost);
            }
            if (r0 + 2 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 2) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a2) * meso_boost);
            }
            if (r0 + 3 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 3) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a3) * meso_boost);
            }
        }
        __syncthreads();
    }
}

/* Fused vertical blur + composite over the sigma_pore low-frequency split of the RGB diff plane.
 * Since sigma_pore <= 8.0f the radius is always R_sp <= 24 (host guards and falls back to the
 * unfused path otherwise), so TP=32 pixels x TH=48 output rows per tile with SH = TH + 2R <= 96
 * planar channels fit in 36,864 B of static smem. Each warp owns output rows warp, warp+8, ...;
 * lf0/lf1/lf2 are computed with symmetric tap folding sharing one wk load, then delta_eff, the raw
 * diff plane, d_ai, orig_img and protect_opt are read at exactly the pixel index written, so exact
 * full aliasing (d_out == d_ai / d_out == d_orig) stays race-free against the disjoint T_SCR
 * workspace. The smoothstep gate, clamp, finite sanitization and bitwise p >= 1.0f protect lock are
 * expression-identical to pg_k_composite. */
static __global__ void pg_k_blur_v_composite_fused(const float* __restrict__ diff_rgb,
                                                   const float* __restrict__ src,
                                                   const float* __restrict__ orig_img,
                                                   const float* __restrict__ ai_img,
                                                   const float* __restrict__ delta_eff,
                                                   const float* __restrict__ protect_opt,
                                                   float* __restrict__ out_img,
                                                   int W, int H, int R, const float* __restrict__ kw,
                                                   float defect_thresh, float pore_strength) {
    const int TP = 32;                                  /* pixels per tile column */
    const int TH = 48;                                  /* output rows per tile */
    __shared__ float s_ch[3][96 * 32];                  /* 36,864 B planar halo staging */
    __shared__ float s_kw[129];

    for (int j = (int)threadIdx.x; j < 2 * R + 1; j += (int)blockDim.x) s_kw[j] = kw[j];
    __syncthreads();

    const int tiles_x = (W + TP - 1) / TP;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int px   = tid & 31;                          /* pixel lane within tile */
    const int warp = tid >> 5;                          /* owns output rows warp, warp+8, ... */
    const float lo = 0.5f * defect_thresh;
    const float hi = 1.5f * defect_thresh;
    const float inv_span = 1.0f / fmaxf(hi - lo, 1e-6f);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);              /* one div per tile, never per pixel */
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TP;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const bool interior = (y0 >= R) && (y0 + TH + R <= H);   /* reflect only along y; x is guarded by x < W */
        const int SH = TH + 2 * R;                      /* <= 96 for R <= 24 */
        const bool full_x = (x0 + TP <= W);             /* no right-edge pixel guard needed */
        if (interior && full_x) {                       /* fully linear coalesced RGB load */
            for (int i = tid; i < SH * TP * 3; i += 256) {
                const int row = i / (TP * 3);
                const int rem = i - row * (TP * 3);
                const int pxc = rem / 3;
                const int c   = rem - pxc * 3;
                s_ch[c][row * TP + pxc] = pg_fin(src[((int64_t)(y0 - R + row) * W + x0) * 3 + rem]);
            }
        } else {
            for (int c = 0; c < 3; ++c) {               /* planar coalesced halo load */
                for (int i = tid; i < SH * TP; i += 256) {
                    const int row = i >> 5;
                    const int pxc = i & 31;
                    const int x   = x0 + pxc;
                    const int sy  = interior ? (y0 - R + row) : pg_refl((int64_t)y0 - R + row, H);
                    s_ch[c][row * TP + pxc] = (x < W) ? pg_fin(src[((int64_t)sy * W + x) * 3 + c]) : 0.0f;
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < rows; r += 8) {          /* six rows per warp */
            const int x = x0 + px;
            if (x >= W) continue;
            const int rowbase = (r + R) * TP + px;     /* tap k lives at rowbase +- k*TP */
            float lf0 = s_kw[R] * s_ch[0][rowbase];
            float lf1 = s_kw[R] * s_ch[1][rowbase];
            float lf2 = s_kw[R] * s_ch[2][rowbase];
            for (int k = 1; k <= R; ++k) {             /* symmetric fold: one wk per tap pair */
                const float wk = s_kw[R + k];
                lf0 = fmaf(wk, s_ch[0][rowbase - k * TP] + s_ch[0][rowbase + k * TP], lf0);
                lf1 = fmaf(wk, s_ch[1][rowbase - k * TP] + s_ch[1][rowbase + k * TP], lf1);
                lf2 = fmaf(wk, s_ch[2][rowbase - k * TP] + s_ch[2][rowbase + k * TP], lf2);
            }
            const int64_t pix = (int64_t)(y0 + r) * W + x;
            const int64_t o   = pix * 3;
            const float de = pg_fin(delta_eff[pix]);
            float tt = (de - lo) * inv_span;
            tt = pg_clamp01(tt);
            const float m_cleaned = tt * tt * (3.0f - 2.0f * tt);      /* smoothstep */
            const float ks = (1.0f - m_cleaned) * pore_strength;       /* gate */
            const float has_prot = (protect_opt != nullptr) ? 1.0f : 0.0f;
            const float hf0 = pg_fin(diff_rgb[o])     - pg_fin(lf0);
            const float hf1 = pg_fin(diff_rgb[o + 1]) - pg_fin(lf1);
            const float hf2 = pg_fin(diff_rgb[o + 2]) - pg_fin(lf2);
            float v0 = pg_clamp01(pg_fin(pg_fin(ai_img[o])     + ks * hf0));
            float v1 = pg_clamp01(pg_fin(pg_fin(ai_img[o + 1]) + ks * hf1));
            float v2 = pg_clamp01(pg_fin(pg_fin(ai_img[o + 2]) + ks * hf2));
            if (has_prot > 0.5f) {
                const float p   = pg_clamp01(pg_fin(protect_opt[pix]));
                const float os0 = pg_fin(orig_img[o]);
                const float os1 = pg_fin(orig_img[o + 1]);
                const float os2 = pg_fin(orig_img[o + 2]);
                v0 = (p >= 1.0f) ? os0 : (v0 * (1.0f - p) + os0 * p);  /* bitwise lock copy */
                v1 = (p >= 1.0f) ? os1 : (v1 * (1.0f - p) + os1 * p);
                v2 = (p >= 1.0f) ? os2 : (v2 * (1.0f - p) + os2 * p);
            }
            out_img[o]     = pg_fin(v0);
            out_img[o + 1] = pg_fin(v1);
            out_img[o + 2] = pg_fin(v2);
        }
        __syncthreads();                               /* smem reuse guard for next tile */
    }
}

/* Lab difference plane: lab_diff = lab(fin(orig)) - lab(fin(ai)) per pixel/channel. Gaussian blur
 * is linear, so blurring this single plane yields G(lo/hi)(orig_lab) - G(lo/hi)(ai_lab) and halves
 * the Band-1 gate blur work. Inputs are sanitized exactly like the per-image conversion path. */
static __global__ void pg_k_lab_diff(const float* __restrict__ orig, const float* __restrict__ ai,
                                     float* __restrict__ lab_diff, int64_t npx, int lin) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float r0 = pg_fin(orig[o]), g0 = pg_fin(orig[o + 1]), b0 = pg_fin(orig[o + 2]);
        const float r1 = pg_fin(ai[o]), g1 = pg_fin(ai[o + 1]), b1v = pg_fin(ai[o + 2]);
        float L0, A0, B0, L1, A1, B1;
        pg_rgb_to_lab_f(r0, g0, b0, lin, L0, A0, B0);
        pg_rgb_to_lab_f(r1, g1, b1v, lin, L1, A1, B1);
        lab_diff[o]     = L0 - L1;
        lab_diff[o + 1] = A0 - A1;
        lab_diff[o + 2] = B0 - B1;
    }
}

/* delta_raw[p] = sqrt(sum_c ((G_hi(diff_lab) - G_lo(diff_lab))*0.01)^2). By blur linearity this
 * equals the two-image bandpass difference magnitude ((glo_a-ghi_a) - (glo_o-ghi_o))*0.01 up to FP
 * rounding (the sign flip inside the square is immaterial). */
static __global__ void pg_k_b1_delta(const float* __restrict__ glo_d, const float* __restrict__ ghi_d,
                                     float* __restrict__ delta, int64_t npx) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float d = (ghi_d[o + c] - glo_d[o + c]) * 0.01f;
            acc += d * d;
        }
        delta[i] = sqrtf(acc + 1e-10f);
    }
}

/* bandpass_gate == 0 path: delta_raw[p] = max_c |orig - ai| over RGB. */
static __global__ void pg_k_absdiff_max(const float* __restrict__ orig, const float* __restrict__ ai,
                                        float* __restrict__ delta, int64_t npx) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        float m0 = fabsf(pg_fin(orig[o]) - pg_fin(ai[o]));
        float m1 = fabsf(pg_fin(orig[o + 1]) - pg_fin(ai[o + 1]));
        float m2 = fabsf(pg_fin(orig[o + 2]) - pg_fin(ai[o + 2]));
        delta[i] = fmaxf(m0, fmaxf(m1, m2));
    }
}

/* delta_eff[p] = max(delta_raw[p], delta_meso[p] * meso_boost), in-place on delta_raw. */
static __global__ void pg_k_delta_eff(float* __restrict__ delta_raw,
                                      const float* __restrict__ delta_meso,
                                      int64_t npx, float meso_boost) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        delta_raw[i] = fmaxf(pg_fin(delta_raw[i]), pg_fin(delta_meso[i]) * meso_boost);
    }
}

/* diff_rgb[p,c] = fin(orig[p,c]) - fin(ai[p,c]): the single source for the sigma_pore low-frequency
 * split. By blur linearity G_sp(diff_rgb) == lf_orig - lf_ai and diff_rgb - G_sp(diff_rgb) ==
 * hf_orig - hf_ai, so one blurred plane replaces the per-image LF/HF quartet. */
static __global__ void pg_k_rgb_diff(const float* __restrict__ orig, const float* __restrict__ ai,
                                     float* __restrict__ dst, int64_t n3) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n3; i += stride) {
        dst[i] = pg_fin(orig[i]) - pg_fin(ai[i]);
    }
}

/* Final composite: smoothstep change gate over delta_eff plus high-frequency recombination via the
 * linearity identities lf_ai + hfa == ai and hf_orig - hf_ai == diff_rgb - G_sp(diff_rgb), so the
 * base image d_ai is read at exactly the pixel index it is written (exact full-aliasing safe).
 * Protect-map lock copies orig bitwise when p >= 1.0f (no FMA blend rounding). */
static __global__ void pg_k_composite(const float* __restrict__ d_ai, const float* __restrict__ diff_rgb,
                                      const float* __restrict__ lf_diff, const float* __restrict__ delta_eff,
                                      const float* __restrict__ orig_img, const float* __restrict__ protect_opt,
                                      float* __restrict__ out_img, int64_t npx,
                                      float defect_thresh, float pore_strength) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float lo = 0.5f * defect_thresh;
    const float hi = 1.5f * defect_thresh;
    const float inv_span = 1.0f / fmaxf(hi - lo, 1e-6f);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float de = pg_fin(delta_eff[i]);
        float t = (de - lo) * inv_span;
        t = pg_clamp01(t);
        const float m_cleaned = t * t * (3.0f - 2.0f * t);      /* smoothstep */
        const float ks = (1.0f - m_cleaned) * pore_strength;    /* gate */
        const float has_prot = (protect_opt != nullptr) ? 1.0f : 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float hf = pg_fin(diff_rgb[o + c]) - pg_fin(lf_diff[o + c]);
            float v = pg_clamp01(pg_fin(pg_fin(d_ai[o + c]) + ks * hf));
            if (has_prot > 0.5f) {
                const float p = pg_clamp01(pg_fin(protect_opt[i]));
                const float os = pg_fin(orig_img[o + c]);
                v = (p >= 1.0f) ? os : (v * (1.0f - p) + os * p);   /* bitwise lock copy when locked */
            }
            out_img[o + c] = pg_fin(v);
        }
    }
}

/* COFb single-pass continuous chroma-gated OKLCH <-> Oklab mix. */
static __global__ void cf_k_mix(const float* __restrict__ A, const float* __restrict__ Bimg,
                                const float* __restrict__ tmap_opt, float* __restrict__ out_img,
                                int64_t npx, float t_scalar, float chroma_n, float chroma_sigma,
                                int lin) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float raw_t = (tmap_opt != nullptr) ? pg_fin(tmap_opt[i]) : t_scalar;

        /* Exact endpoint invariants: bitwise copies for finite inputs (sanitized otherwise). */
        if (!(raw_t > 0.0f)) {                       /* t <= 0 or NaN -> copy A */
            out_img[o]     = pg_fin(A[o]);
            out_img[o + 1] = pg_fin(A[o + 1]);
            out_img[o + 2] = pg_fin(A[o + 2]);
            continue;
        }
        if (raw_t >= 1.0f) {                         /* t >= 1 -> copy B */
            out_img[o]     = pg_fin(Bimg[o]);
            out_img[o + 1] = pg_fin(Bimg[o + 1]);
            out_img[o + 2] = pg_fin(Bimg[o + 2]);
            continue;
        }

        const float tc = raw_t;                      /* already in (0, 1) */
        float ar = pg_fin(A[o]), ag = pg_fin(A[o + 1]), ab = pg_fin(A[o + 2]);
        float br = pg_fin(Bimg[o]), bg = pg_fin(Bimg[o + 1]), bb = pg_fin(Bimg[o + 2]);
        if (!lin) {
            ar = pg_fin(pg_srgb_decode_f(ar)); ag = pg_fin(pg_srgb_decode_f(ag)); ab = pg_fin(pg_srgb_decode_f(ab));
            br = pg_fin(pg_srgb_decode_f(br)); bg = pg_fin(pg_srgb_decode_f(bg)); bb = pg_fin(pg_srgb_decode_f(bb));
        }

        float La, Aa, Ba, Lb, Ab_, Bb;               /* Bb shadows blue channel name; fine locally */
        pg_oklab_fwd_f(ar, ag, ab, La, Aa, Ba);
        pg_oklab_fwd_f(br, bg, bb, Lb, Ab_, Bb);

        /* Linear Oklab interpolation. */
        const float L_lin  = La + tc * (Lb - La);
        const float a_lin  = Aa + tc * (Ab_ - Aa);
        const float b_lin  = Ba + tc * (Bb - Ba);

        /* Polar OKLCH interpolation along the shortest angular arc. */
        const float Ca = sqrtf(Aa * Aa + Ba * Ba);
        const float Cb = sqrtf(Ab_ * Ab_ + Bb * Bb);
        const float ha = atan2f(Ba, Aa);
        const float hb = atan2f(Bb, Ab_);
        const float dh = remainderf(hb - ha, 6.283185307179586f);   /* shortest arc: wrap to [-pi, pi] */
        const float C_pol = Ca + tc * (Cb - Ca);
        const float h_pol = ha + tc * dh;
        const float a_pol = C_pol * __cosf(h_pol);          /* SFU trig: zero-stack-frame form */
        const float b_pol = C_pol * __sinf(h_pol);

        /* Continuous differentiable chroma gate: w = C_eff^n / (C_eff^n + sigma^n), stable form. */
        const float C_eff = fminf(Ca, Cb);           /* achromatic endpoint -> w -> 0 smoothly */
        const float r = C_eff / chroma_sigma;
        const float w = (r > 0.0f) ? (1.0f / (1.0f + powf(r, -chroma_n))) : 0.0f;

        /* L_pol = lerp(L_a, L_b, t) is bitwise identical to the linear-Oklab L lerp, so only
           (a, b) need the gated blend. */
        const float a_out  = w * a_pol + (1.0f - w) * a_lin;
        const float b_outv = w * b_pol + (1.0f - w) * b_lin;

        float rr, gg, bb2;
        pg_oklab_inv_f(L_lin, a_out, b_outv, rr, gg, bb2);
        rr = pg_clamp01(pg_fin(rr)); gg = pg_clamp01(pg_fin(gg)); bb2 = pg_clamp01(pg_fin(bb2));
        if (!lin) {
            rr = pg_srgb_encode_f(rr); gg = pg_srgb_encode_f(gg); bb2 = pg_srgb_encode_f(bb2);
            rr = pg_fin(rr); gg = pg_fin(gg); bb2 = pg_fin(bb2);
        }
        out_img[o]     = rr;
        out_img[o + 1] = gg;
        out_img[o + 2] = bb2;
    }
}

/* ================================================================== */
/* Wave FD-W30s Speed-of-Light kernels (zero stack frame, zero spills). */
/* ================================================================== */

/* Single parallel 4-warp half-LUT fill into the existing 192-float (768 B) LUT slot:
 *   LUT_LO   = LUT+0   (R_lo <= 5,  8 floats)
 *   LUT_HI   = LUT+8   (R_hi <= 64, 68 floats)
 *   LUT_MESO = LUT+76  (R_meso <= 48, 52 floats)
 *   LUT_SP   = LUT+128 (R_sp <= 24, 28 floats)
 * Each warp w fills region w with the SYMMETRIC half-LUT w[k], k = 0..R (Gaussian symmetry lets
 * every consumer index taps by |k|). Lane l owns taps k0 = l and k1 = l+32; every store is guarded
 * by `k <= R` (plus lane 0 handles k == 64 when R == 64) so warp 0 NEVER overwrites LUT_HI.
 * Must be launched BEFORE the gate branch so BOTH gate==1 AND gate==0 get initialized halves. */
static __global__ void pg_k_fill_luts_sol(float* __restrict__ LUT, float s_lo, int R_lo,
                                          float s_hi, int R_hi, float s_meso, int R_meso,
                                          float s_sp, int R_sp) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    float sigma; int R; float* base;
    switch (warp) {
        case 0:  sigma = s_lo;   R = R_lo;   base = LUT + 0;   break;
        case 1:  sigma = s_hi;   R = R_hi;   base = LUT + 8;   break;
        case 2:  sigma = s_meso; R = R_meso; base = LUT + 76;  break;
        default: sigma = s_sp;   R = R_sp;   base = LUT + 128; break;
    }
    const float s2 = 2.0f * sigma * sigma;
    const int k0 = lane;
    const int k1 = lane + 32;
    const float w0 = (k0 <= R) ? expf(-(float)(k0 * k0) / s2) : 0.0f;
    const float w1 = (k1 <= R) ? expf(-(float)(k1 * k1) / s2) : 0.0f;
    float half_sum = w0 + w1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) half_sum += __shfl_down_sync(0xFFFFFFFFu, half_sum, off);
    half_sum = __shfl_sync(0xFFFFFFFFu, half_sum, 0);
    const float w_zero = __shfl_sync(0xFFFFFFFFu, w0, 0);      /* weight at k == 0 */
    const float w64 = (R == 64) ? expf(-(64.0f * 64.0f) / s2) : 0.0f;   /* k == 64 tail tap */
    /* Symmetric kernel carries BOTH -64 and +64 taps when R == 64: count w64 twice. */
    const float total = 2.0f * half_sum - w_zero + 2.0f * w64; /* w(0) + 2*sum_{k>=1} w(k) + 2*w(64) */
    const float inv_sum = 1.0f / total;
    if (k0 <= R) base[k0] = w0 * inv_sum;
    if (k1 <= R) base[k1] = w1 * inv_sum;
    if (lane == 0 && R == 64) base[64] = w64 * inv_sum;
}

/* Fused Lab-diff + horizontal Band-1 blur at BOTH radii over interleaved RGB [H,W,3]: TW=256 x
 * TH=2 per tile, planar halo staging s_ch[3][2*384] (SW = TW + 2*R_hi <= 384). Writes PLANAR
 * [3][H][W] G_LO & G_HI so the vertical pass can stage one plane-channel at a time. No __restrict__
 * on orig/ai (potentially aliasing image pointers). */
static __global__ void pg_k_b1_lab_h_dual_sol(const float* orig, const float* ai,
                                              float* __restrict__ G_LO, float* __restrict__ G_HI,
                                              int W, int H, int R_lo, int R_hi,
                                              const float* __restrict__ LUT, int lin) {
    const int TW = 256;
    const int SW = TW + 2 * R_hi;                             /* <= 384 slots staged per row */
    __shared__ float s_ch[3][2 * 384];                        /* 9 KiB planar halo staging */
    const float* __restrict__ LUT_LO = LUT + 0;
    const float* __restrict__ LUT_HI = LUT + 8;
    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 1) / 2;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);                    /* one div per tile, never per pixel */
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 2;
        const int rows = (H - y0) < 2 ? (H - y0) : 2;
        const bool interior = (x0 >= R_hi) && (x0 + TW + R_hi <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int i = tid; i < SW; i += 256) {         /* one Lab conversion per pixel */
                    const int s = i;
                    const int64_t gi = (grow + x0 - R_hi + s) * 3;   /* pixel base; channels at gi+0..2 */
                    float L0, A0, B0, L1, A1, B1;
                    pg_rgb_to_lab_sol(orig[gi], orig[gi + 1], orig[gi + 2], lin, L0, A0, B0);
                    pg_rgb_to_lab_sol(ai[gi], ai[gi + 1], ai[gi + 2], lin, L1, A1, B1);
                    s_ch[0][r * 384 + s] = L0 - L1;
                    s_ch[1][r * 384 + s] = A0 - A1;
                    s_ch[2][r * 384 + s] = B0 - B1;
                }
            } else {
                for (int s = tid; s < SW; s += 256) {         /* sanitized reflect-folded halo load */
                    const int sx = pg_refl((int64_t)x0 - R_hi + s, W);
                    const int64_t gi = (grow + sx) * 3;
                    float L0, A0, B0, L1, A1, B1;
                    pg_rgb_to_lab_sol(orig[gi], orig[gi + 1], orig[gi + 2], lin, L0, A0, B0);
                    pg_rgb_to_lab_sol(ai[gi], ai[gi + 1], ai[gi + 2], lin, L1, A1, B1);
                    s_ch[0][r * 384 + s] = L0 - L1;
                    s_ch[1][r * 384 + s] = A0 - A1;
                    s_ch[2][r * 384 + s] = B0 - B1;
                }
            }
        }
        __syncthreads();
        const int cx = tid;                                   /* output column within tile */
        const int x = x0 + cx;
        if (x < W) {
            const int64_t HW = (int64_t)H * W;
            for (int r = 0; r < rows; ++r) {
                const int rowbase = r * 384 + cx + R_hi;      /* tap k lives at rowbase +- k */
                for (int c = 0; c < 3; ++c) {
                    const float* sc = s_ch[c];
                    float alo = LUT_LO[0] * sc[rowbase];
                    float ahi = LUT_HI[0] * sc[rowbase];
                    for (int k = 1; k <= R_lo; ++k) {         /* symmetric fold: one wk per pair */
                        const float wk = LUT_LO[k];
                        alo = fmaf(wk, sc[rowbase - k] + sc[rowbase + k], alo);
                    }
                    for (int k = 1; k <= R_hi; ++k) {
                        const float wk = LUT_HI[k];
                        ahi = fmaf(wk, sc[rowbase - k] + sc[rowbase + k], ahi);
                    }
                    const int64_t pix = (int64_t)(y0 + r) * W + x;
                    G_LO[(int64_t)c * HW + pix] = alo;
                    G_HI[(int64_t)c * HW + pix] = ahi;
                }
            }
        }
        __syncthreads();                                      /* smem reuse guard for next tile */
    }
}

/* Fused vertical blur (both Band-1 radii) + delta combine over the PLANAR [3][H][W] G_LO/G_HI pair:
 * TC=32 columns x TH=64 rows per tile, blockDim.x = 256 = 8 warps x 32 lanes (lane = column, warp
 * owns output rows warp*8 .. warp*8+7 in two register-blocked groups of 4). Each channel is staged
 * twice into the single s_tile[192*TC] buffer (G_LO halo first, then G_HI halo), so the whole pass
 * needs only one 24 KiB static smem tile. Delta combine is expression-identical to pg_k_b1_delta:
 * sqrt(sum_c ((G_hi - G_lo)*0.01)^2 + 1e-10). */
static __global__ void pg_k_b1_v_delta_fused_sol(const float* __restrict__ G_LO,
                                                 const float* __restrict__ G_HI,
                                                 float* __restrict__ D_raw,
                                                 int W, int H, int R_lo, int R_hi,
                                                 const float* __restrict__ LUT) {
    const int TC = 32;
    const int TH = 64;
    __shared__ float s_tile[192 * TC];                         /* 24 KB static smem */
    const float* __restrict__ LUT_LO = LUT + 0;
    const float* __restrict__ LUT_HI = LUT + 8;
    const int tiles_x = (W + TC - 1) / TC;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (W - c0) < TC ? (W - c0) : TC;
        const bool interior = (y0 >= R_hi) && (y0 + TH + R_hi <= H);   /* implies LO interior too */
        const int SH_lo = TH + 2 * R_lo;                        /* <= 138 */
        const int SH_hi = TH + 2 * R_hi;                        /* <= 256 */
        const int r0 = warp * 8;                                /* first owned output row */
        float acc[8];                                           /* per-owned-row delta sums */
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const int64_t pbase = (int64_t)c * ((int64_t)H * W);
            for (int j = tid; j < SH_lo * TC; j += 256) {       /* stage G_LO[c] halo rows */
                const int r = j >> 5;
                const int cc = j & 31;
                const int sy = interior ? (y0 - R_lo + r) : pg_refl((int64_t)y0 - R_lo + r, H);
                s_tile[r * TC + cc] = ((c0 + cc) < W) ? pg_fin(G_LO[pbase + (int64_t)sy * W + c0 + cc]) : 0.0f;
            }
            __syncthreads();
            float lo[8];
            #pragma unroll
            for (int g = 0; g < 2; ++g) {                       /* two groups of 4 consecutive rows */
                const int bL = (r0 + g * 4 + R_lo) * TC + lane; /* tap k lives at bL +- k*TC */
                float a0 = LUT_LO[0] * s_tile[bL];
                float a1 = LUT_LO[0] * s_tile[bL + TC];
                float a2 = LUT_LO[0] * s_tile[bL + 2 * TC];
                float a3 = LUT_LO[0] * s_tile[bL + 3 * TC];
                for (int k = 1; k <= R_lo; ++k) {               /* symmetric fold: one wk per pair */
                    const float wk = LUT_LO[k];
                    a0 = fmaf(wk, s_tile[bL - k * TC] + s_tile[bL + k * TC], a0);
                    a1 = fmaf(wk, s_tile[bL + TC - k * TC] + s_tile[bL + TC + k * TC], a1);
                    a2 = fmaf(wk, s_tile[bL + 2 * TC - k * TC] + s_tile[bL + 2 * TC + k * TC], a2);
                    a3 = fmaf(wk, s_tile[bL + 3 * TC - k * TC] + s_tile[bL + 3 * TC + k * TC], a3);
                }
                lo[g * 4] = a0; lo[g * 4 + 1] = a1; lo[g * 4 + 2] = a2; lo[g * 4 + 3] = a3;
            }
            __syncthreads();                                    /* reads done before re-stage */
            for (int j = tid; j < SH_hi * TC; j += 256) {       /* stage G_HI[c] halo rows */
                const int r = j >> 5;
                const int cc = j & 31;
                const int sy = interior ? (y0 - R_hi + r) : pg_refl((int64_t)y0 - R_hi + r, H);
                s_tile[r * TC + cc] = ((c0 + cc) < W) ? pg_fin(G_HI[pbase + (int64_t)sy * W + c0 + cc]) : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int bH = (r0 + g * 4 + R_hi) * TC + lane;
                float h0 = LUT_HI[0] * s_tile[bH];
                float h1 = LUT_HI[0] * s_tile[bH + TC];
                float h2 = LUT_HI[0] * s_tile[bH + 2 * TC];
                float h3 = LUT_HI[0] * s_tile[bH + 3 * TC];
                for (int k = 1; k <= R_hi; ++k) {
                    const float wk = LUT_HI[k];
                    h0 = fmaf(wk, s_tile[bH - k * TC] + s_tile[bH + k * TC], h0);
                    h1 = fmaf(wk, s_tile[bH + TC - k * TC] + s_tile[bH + TC + k * TC], h1);
                    h2 = fmaf(wk, s_tile[bH + 2 * TC - k * TC] + s_tile[bH + 2 * TC + k * TC], h2);
                    h3 = fmaf(wk, s_tile[bH + 3 * TC - k * TC] + s_tile[bH + 3 * TC + k * TC], h3);
                }
                const float d0 = (h0 - lo[g * 4])     * 0.01f;
                const float d1 = (h1 - lo[g * 4 + 1]) * 0.01f;
                const float d2 = (h2 - lo[g * 4 + 2]) * 0.01f;
                const float d3 = (h3 - lo[g * 4 + 3]) * 0.01f;
                acc[g * 4]     += d0 * d0; acc[g * 4 + 1] += d1 * d1;
                acc[g * 4 + 2] += d2 * d2; acc[g * 4 + 3] += d3 * d3;
            }
            __syncthreads();                                    /* guard re-staging for next channel */
        }
        if (lane < cols) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (r0 + j < rows)
                    D_raw[(int64_t)(y0 + r0 + j) * W + c0 + lane] = sqrtf(acc[j] + 1e-10f);
            }
        }
    }
}

/* gate==0 fused abs-diff max + meso horizontal blur: TW=256 x TH=2 per tile with s_tile[2*384]
 * staging (SW = TW + 2*R_meso <= 352). One staged pass writes BOTH the raw delta plane D_raw and
 * its horizontally blurred meso row scratch D_row (LUT_MESO half-LUT taps indexed by |k|). */
static __global__ void pg_k_absdiff_meso_h_sol(const float* orig, const float* ai,
                                               float* __restrict__ D_raw, float* __restrict__ D_row,
                                               int W, int H, int R, const float* __restrict__ LUT) {
    const int TW = 256;
    const int SW = TW + 2 * R;                                  /* <= 352 for R <= 48 */
    __shared__ float s_tile[2 * 384];                           /* 3 KiB staged halo */
    const float* __restrict__ w_lut = LUT + 76;
    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 1) / 2;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 2;
        const int rows = (H - y0) < 2 ? (H - y0) : 2;
        const bool interior = (x0 >= R) && (x0 + TW + R <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int s = tid; s < SW; s += 256) {
                    const int64_t gi = (grow + x0 - R + s) * 3;
                    const float m0 = fabsf(pg_fin(orig[gi])     - pg_fin(ai[gi]));
                    const float m1 = fabsf(pg_fin(orig[gi + 1]) - pg_fin(ai[gi + 1]));
                    const float m2 = fabsf(pg_fin(orig[gi + 2]) - pg_fin(ai[gi + 2]));
                    s_tile[r * 384 + s] = fmaxf(m0, fmaxf(m1, m2));
                }
            } else {
                for (int s = tid; s < SW; s += 256) {
                    const int sx = pg_refl((int64_t)x0 - R + s, W);
                    const int64_t gi = (grow + sx) * 3;
                    const float m0 = fabsf(pg_fin(orig[gi])     - pg_fin(ai[gi]));
                    const float m1 = fabsf(pg_fin(orig[gi + 1]) - pg_fin(ai[gi + 1]));
                    const float m2 = fabsf(pg_fin(orig[gi + 2]) - pg_fin(ai[gi + 2]));
                    s_tile[r * 384 + s] = fmaxf(m0, fmaxf(m1, m2));
                }
            }
        }
        __syncthreads();
        const int cx = tid;
        const int x = x0 + cx;
        if (x < W) {
            for (int r = 0; r < rows; ++r) {
                const int rowbase = r * 384 + cx + R;           /* tap k lives at rowbase +- k */
                const float d0 = s_tile[rowbase];
                D_raw[(int64_t)(y0 + r) * W + x] = d0;
                float acc = w_lut[0] * d0;
                for (int k = 1; k <= R; ++k) {
                    const float wk = w_lut[k];
                    acc += wk * (s_tile[rowbase - k] + s_tile[rowbase + k]);
                }
                D_row[(int64_t)(y0 + r) * W + x] = acc;
            }
        }
        __syncthreads();
    }
}

/* gate==1 meso horizontal blur: reads the Band-1 delta plane D_raw -> D_row with the LUT_MESO
 * half-LUT. TW=256 x TH=4 per tile with s_tile[4*384] staging. */
static __global__ void pg_k_meso_h_sol(const float* __restrict__ D_raw, float* __restrict__ D_row,
                                       int W, int H, int R, const float* __restrict__ LUT) {
    const int TW = 256;
    const int SW = TW + 2 * R;                                  /* <= 352 for R <= 48 */
    __shared__ float s_tile[4 * 384];                           /* 6 KiB staged halo */
    const float* __restrict__ w_lut = LUT + 76;
    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 3) / 4;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 4;
        const int rows = (H - y0) < 4 ? (H - y0) : 4;
        const bool interior = (x0 >= R) && (x0 + TW + R <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int s = tid; s < SW; s += 256)
                    s_tile[r * 384 + s] = pg_fin(D_raw[grow + x0 - R + s]);
            } else {
                for (int s = tid; s < SW; s += 256)
                    s_tile[r * 384 + s] = pg_fin(D_raw[grow + pg_refl((int64_t)x0 - R + s, W)]);
            }
        }
        __syncthreads();
        const int cx = tid;
        const int x = x0 + cx;
        if (x < W) {
            for (int r = 0; r < rows; ++r) {
                const int rowbase = r * 384 + cx + R;           /* tap k lives at rowbase +- k */
                float acc = w_lut[0] * s_tile[rowbase];
                for (int k = 1; k <= R; ++k) {
                    const float wk = w_lut[k];
                    acc += wk * (s_tile[rowbase - k] + s_tile[rowbase + k]);
                }
                D_row[(int64_t)(y0 + r) * W + x] = acc;
            }
        }
        __syncthreads();
    }
}

/* Fused vertical meso blur + delta_eff over the single-channel D_row scratch: TC=32 x TH=128 warp-
 * blocked pass (SH = TH + 2*R_meso <= 224 fits the fixed s_tile[256*TC] buffer); the store updates
 * D_raw in place as max(fin(D_raw[idx]), fin(a)*meso_boost) — expression-identical to pg_k_delta_eff
 * with the blurred value inlined. Each idx is read and written by exactly one thread -> race-free. */
static __global__ void pg_k_blur_v_delta_eff_fused_sol(const float* __restrict__ src,
                                                       float* __restrict__ dst_raw,
                                                       int Wch, int H, int R,
                                                       const float* __restrict__ LUT,
                                                       float meso_boost) {
    const int TC = 32;
    const int TH = 128;
    __shared__ float s_tile[256 * TC];                          /* 32 KB static smem */
    const float* __restrict__ w_lut = LUT + 76;
    const int tiles_x = (Wch + TC - 1) / TC;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const int cols = (Wch - c0) < TC ? (Wch - c0) : TC;
        const bool interior = (y0 >= R) && (y0 + TH + R <= H);
        const int SH = TH + 2 * R;                              /* <= 224 for R <= 48 */
        for (int j = tid; j < SH * TC; j += 256) {
            const int r = j >> 5;
            const int c = j & 31;
            const int sy = interior ? (y0 - R + r) : pg_refl((int64_t)y0 - R + r, H);
            s_tile[r * TC + c] = ((c0 + c) < Wch) ? pg_fin(src[(int64_t)sy * Wch + c0 + c]) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < 4; ++g) {                           /* four groups of 4 consecutive rows */
            const int r0 = warp * 16 + g * 4;
            const int b0 = (r0 + R) * TC + lane;                /* tap k lives at b0 +- k*TC */
            float a0 = w_lut[0] * s_tile[b0];
            float a1 = w_lut[0] * s_tile[b0 + TC];
            float a2 = w_lut[0] * s_tile[b0 + 2 * TC];
            float a3 = w_lut[0] * s_tile[b0 + 3 * TC];
            for (int k = 1; k <= R; ++k) {                      /* symmetric fold: one wk per pair */
                const float wk = w_lut[k];
                a0 = fmaf(wk, s_tile[b0 - k * TC] + s_tile[b0 + k * TC], a0);
                a1 = fmaf(wk, s_tile[b0 + TC - k * TC] + s_tile[b0 + TC + k * TC], a1);
                a2 = fmaf(wk, s_tile[b0 + 2 * TC - k * TC] + s_tile[b0 + 2 * TC + k * TC], a2);
                a3 = fmaf(wk, s_tile[b0 + 3 * TC - k * TC] + s_tile[b0 + 3 * TC + k * TC], a3);
            }
            if (r0     < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a0) * meso_boost);
            }
            if (r0 + 1 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 1) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a1) * meso_boost);
            }
            if (r0 + 2 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 2) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a2) * meso_boost);
            }
            if (r0 + 3 < rows && lane < cols) {
                const int64_t idx = (int64_t)(y0 + r0 + 3) * Wch + c0 + lane;
                dst_raw[idx] = fmaxf(pg_fin(dst_raw[idx]), pg_fin(a3) * meso_boost);
            }
        }
        __syncthreads();                                        /* smem reuse guard for next tile */
    }
}

/* Fused RGB diff + sigma_pore horizontal blur over interleaved RGB [H,W,3]: TW=256 x TH=2 per tile
 * with planar staging s_ch[3][2*320] (SW = TW + 2*R_sp <= 304). Writes PLANAR [3][H][W] T_SCR —
 * eliminates the separate pg_k_rgb_diff plane write and the LABD reuse entirely. */
static __global__ void pg_k_rgb_diff_h_sol(const float* orig, const float* ai,
                                           float* __restrict__ T_SCR,
                                           int W, int H, int R, const float* __restrict__ LUT) {
    const int TW = 256;
    const int SW = TW + 2 * R;                                  /* <= 304 for R <= 24 */
    __shared__ float s_ch[3][2 * 320];                          /* 7.5 KiB planar halo staging */
    const float* __restrict__ w_lut = LUT + 128;
    const int tiles_x = (W + TW - 1) / TW;
    const int tiles_y = (H + 1) / 2;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid = (int)threadIdx.x;
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int x0 = tx * TW;
        const int y0 = ty * 2;
        const int rows = (H - y0) < 2 ? (H - y0) : 2;
        const bool interior = (x0 >= R) && (x0 + TW + R <= W);
        for (int r = 0; r < rows; ++r) {
            const int64_t grow = (int64_t)(y0 + r) * W;
            if (interior) {
                for (int i = tid; i < SW * 3; i += 256) {       /* linear coalesced RGB load */
                    const int s = i / 3;
                    const int c = i - s * 3;
                    const int64_t gi = (grow + x0 - R + s) * 3 + c;
                    s_ch[c][r * 320 + s] = pg_fin(orig[gi]) - pg_fin(ai[gi]);
                }
            } else {
                for (int s = tid; s < SW; s += 256) {           /* sanitized reflect-folded halo load */
                    const int sx = pg_refl((int64_t)x0 - R + s, W);
                    const int64_t gi = (grow + sx) * 3;
                    s_ch[0][r * 320 + s] = pg_fin(orig[gi])     - pg_fin(ai[gi]);
                    s_ch[1][r * 320 + s] = pg_fin(orig[gi + 1]) - pg_fin(ai[gi + 1]);
                    s_ch[2][r * 320 + s] = pg_fin(orig[gi + 2]) - pg_fin(ai[gi + 2]);
                }
            }
        }
        __syncthreads();
        const int cx = tid;
        const int x = x0 + cx;
        if (x < W) {
            const int64_t HW = (int64_t)H * W;
            for (int r = 0; r < rows; ++r) {
                const int rowbase = r * 320 + cx + R;           /* tap k lives at rowbase +- k */
                float a0 = w_lut[0] * s_ch[0][rowbase];
                float a1 = w_lut[0] * s_ch[1][rowbase];
                float a2 = w_lut[0] * s_ch[2][rowbase];
                for (int k = 1; k <= R; ++k) {                  /* symmetric fold: one wk per pair */
                    const float wk = w_lut[k];
                    a0 = fmaf(wk, s_ch[0][rowbase - k] + s_ch[0][rowbase + k], a0);
                    a1 = fmaf(wk, s_ch[1][rowbase - k] + s_ch[1][rowbase + k], a1);
                    a2 = fmaf(wk, s_ch[2][rowbase - k] + s_ch[2][rowbase + k], a2);
                }
                const int64_t pix = (int64_t)(y0 + r) * W + x;
                T_SCR[pix]          = a0;
                T_SCR[HW + pix]     = a1;
                T_SCR[2 * HW + pix] = a2;
            }
        }
        __syncthreads();
    }
}

/* Fused vertical sigma_pore blur + final composite over the PLANAR [3][H][W] T_SCR low-frequency
 * split: TC=32 x TH=64 per tile with s_tile[112*TC] staging (SH = TH + 2*R_sp <= 112 for R_sp <=
 * 24). Each warp owns output rows warp*8 .. +7; the three planar channels are staged sequentially
 * into the single buffer, keeping the per-row low-pass values in registers. hf is recomputed as
 * fin(orig) - fin(ai) - lf (blur linearity: identical FP expression to the stored diff minus lf),
 * and orig/ai/out are read/written at exactly the pixel index written, so exact full aliasing
 * (d_out == d_ai / d_out == d_orig) stays race-free. NO __restrict__ on orig_img/ai_img/out_img.
 * The smoothstep gate, clamp, finite sanitization and bitwise p >= 1.0f protect lock are
 * expression-identical to pg_k_composite. */
static __global__ void pg_k_blur_v_composite_fused_sol(const float* __restrict__ T_SCR,
                                                       const float* orig_img, const float* ai_img,
                                                       const float* __restrict__ D_raw,
                                                       const float* __restrict__ protect_opt,
                                                       float* out_img,
                                                       int W, int H, int R, const float* __restrict__ LUT,
                                                       float defect_thresh, float pore_strength) {
    const int TC = 32;
    const int TH = 64;
    __shared__ float s_tile[112 * TC];                          /* 14 KB static smem */
    const float* __restrict__ w_lut = LUT + 128;
    const int tiles_x = (W + TC - 1) / TC;
    const int tiles_y = (H + TH - 1) / TH;
    const int64_t n_tiles = (int64_t)tiles_x * tiles_y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;                                  /* owns output rows warp*8 .. +7 */
    const float lo = 0.5f * defect_thresh;
    const float hi = 1.5f * defect_thresh;
    const float inv_span = 1.0f / fmaxf(hi - lo, 1e-6f);
    for (int64_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const int tx = (int)(t % tiles_x);
        const int ty = (int)(t / tiles_x);
        const int c0 = tx * TC;
        const int y0 = ty * TH;
        const int rows = (H - y0) < TH ? (H - y0) : TH;
        const bool interior = (y0 >= R) && (y0 + TH + R <= H);
        const int SH = TH + 2 * R;                              /* <= 112 for R <= 24 */
        float lf0[8], lf1[8], lf2[8];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int64_t pbase = (int64_t)c * ((int64_t)H * W);
            for (int j = tid; j < SH * TC; j += 256) {          /* stage channel c halo rows */
                const int r = j >> 5;
                const int cc = j & 31;
                const int sy = interior ? (y0 - R + r) : pg_refl((int64_t)y0 - R + r, H);
                const int x = c0 + cc;
                s_tile[r * TC + cc] = (x < W) ? pg_fin(T_SCR[pbase + (int64_t)sy * W + x]) : 0.0f;
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 8; ++g) {                       /* eight owned output rows */
                const int r = warp * 8 + g;
                const int b = (r + R) * TC + lane;              /* tap k lives at b +- k*TC */
                float acc = w_lut[0] * s_tile[b];
                for (int k = 1; k <= R; ++k) {                  /* symmetric fold: one wk per pair */
                    const float wk = w_lut[k];
                    acc = fmaf(wk, s_tile[b - k * TC] + s_tile[b + k * TC], acc);
                }
                if (c == 0)      lf0[g] = acc;
                else if (c == 1) lf1[g] = acc;
                else             lf2[g] = acc;
            }
            __syncthreads();                                    /* reads done before re-stage */
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int r = warp * 8 + g;
            if (r >= rows) continue;
            const int x = c0 + lane;
            if (x >= W) continue;
            const int64_t pix = (int64_t)(y0 + r) * W + x;
            const int64_t o = pix * 3;
            const float de = pg_fin(D_raw[pix]);
            float tt = (de - lo) * inv_span;
            tt = pg_clamp01(tt);
            const float m_cleaned = tt * tt * (3.0f - 2.0f * tt);      /* smoothstep */
            const float ks = (1.0f - m_cleaned) * pore_strength;       /* gate */
            const float has_prot = (protect_opt != nullptr) ? 1.0f : 0.0f;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float lfc = (c == 0) ? lf0[g] : (c == 1) ? lf1[g] : lf2[g];
                const float hf = pg_fin(orig_img[o + c]) - pg_fin(ai_img[o + c]) - lfc;
                float v = pg_clamp01(pg_fin(pg_fin(ai_img[o + c]) + ks * hf));
                if (has_prot > 0.5f) {
                    const float p   = pg_clamp01(pg_fin(protect_opt[pix]));
                    const float os  = pg_fin(orig_img[o + c]);
                    v = (p >= 1.0f) ? os : (v * (1.0f - p) + os * p);  /* bitwise lock copy */
                }
                out_img[o + c] = pg_fin(v);
            }
        }
    }
}

/* Wave FD-W30s Speed-of-Light COFb mix: SFU sRGB transcoders, SFU cbrt Oklab forward, rintf
 * shortest-arc wrap, __cosf/__sinf polar reconstruction and the exp2f/log2f chroma gate — zero
 * stack frame. NO __restrict__ on A/Bimg/out_img so exact full aliasing stays UB-free; endpoint
 * invariants (bitwise copies of A / B) are expression-identical to cf_k_mix. The interior fast
 * path processes FOUR pixels per iteration with 16B-aligned float4 loads/stores (A/B/out only —
 * tmap stays scalar); the tail loop covers the remaining pixels with the scalar path. */
static __global__ void cf_k_mix_sol(const float* A, const float* Bimg,
                                    const float* __restrict__ tmap_opt, float* out_img,
                                    int64_t npx, float t_scalar, float chroma_n, float chroma_sigma,
                                    int lin, int vec4_ok) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    /* vec4_ok: host-verified that A/Bimg/out_img are all simultaneously 16B aligned, so every
     * float4 group load/store below is alignment-legal. Otherwise the scalar path handles all
     * pixels. */
    const int64_t npx4 = vec4_ok ? (npx >> 2) : (int64_t)0;      /* full float4 pixel groups */
    for (int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i4 < npx4; i4 += stride) {
        const int64_t o = i4 * 12;                               /* 4 pixels x 3 floats */
        /* 16B-aligned vector loads: every group starts on a pixel boundary (o % 4 == 0). */
        const float4 va0 = *reinterpret_cast<const float4*>(A + o);
        const float4 va1 = *reinterpret_cast<const float4*>(A + o + 4);
        const float4 va2 = *reinterpret_cast<const float4*>(A + o + 8);
        const float4 vb0 = *reinterpret_cast<const float4*>(Bimg + o);
        const float4 vb1 = *reinterpret_cast<const float4*>(Bimg + o + 4);
        const float4 vb2 = *reinterpret_cast<const float4*>(Bimg + o + 8);
        float ra[12], rb[12];                                      /* sanitized A / B channels */
        ra[0]=pg_fin(va0.x); ra[1]=pg_fin(va0.y); ra[2]=pg_fin(va0.z); ra[3]=pg_fin(va0.w);
        ra[4]=pg_fin(va1.x); ra[5]=pg_fin(va1.y); ra[6]=pg_fin(va1.z); ra[7]=pg_fin(va1.w);
        ra[8]=pg_fin(va2.x); ra[9]=pg_fin(va2.y); ra[10]=pg_fin(va2.z); ra[11]=pg_fin(va2.w);
        rb[0]=pg_fin(vb0.x); rb[1]=pg_fin(vb0.y); rb[2]=pg_fin(vb0.z); rb[3]=pg_fin(vb0.w);
        rb[4]=pg_fin(vb1.x); rb[5]=pg_fin(vb1.y); rb[6]=pg_fin(vb1.z); rb[7]=pg_fin(vb1.w);
        rb[8]=pg_fin(vb2.x); rb[9]=pg_fin(vb2.y); rb[10]=pg_fin(vb2.z); rb[11]=pg_fin(vb2.w);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t pi = i4 * 4 + p;
            const float raw_t = (tmap_opt != nullptr) ? pg_fin(tmap_opt[pi]) : t_scalar;
            if (!(raw_t > 0.0f)) {                               /* t <= 0 or NaN -> copy A */
                out_img[o + p * 3 + 0] = ra[p * 3 + 0];
                out_img[o + p * 3 + 1] = ra[p * 3 + 1];
                out_img[o + p * 3 + 2] = ra[p * 3 + 2];
                continue;
            }
            if (raw_t >= 1.0f) {                                 /* t >= 1 -> copy B */
                out_img[o + p * 3 + 0] = rb[p * 3 + 0];
                out_img[o + p * 3 + 1] = rb[p * 3 + 1];
                out_img[o + p * 3 + 2] = rb[p * 3 + 2];
                continue;
            }
            const float tc = raw_t;                              /* already in (0, 1) */
            float ar = ra[p * 3], ag = ra[p * 3 + 1], ab = ra[p * 3 + 2];
            float br = rb[p * 3], bg = rb[p * 3 + 1], bb = rb[p * 3 + 2];
            if (!lin) {
                ar = pg_fin(pg_srgb_decode_sol(ar)); ag = pg_fin(pg_srgb_decode_sol(ag)); ab = pg_fin(pg_srgb_decode_sol(ab));
                br = pg_fin(pg_srgb_decode_sol(br)); bg = pg_fin(pg_srgb_decode_sol(bg)); bb = pg_fin(pg_srgb_decode_sol(bb));
            }
            float La, Aa, Ba, Lb, Ab_, Bb;
            pg_oklab_fwd_sol(ar, ag, ab, La, Aa, Ba);
            pg_oklab_fwd_sol(br, bg, bb, Lb, Ab_, Bb);
            const float L_lin  = La + tc * (Lb - La);
            const float a_lin  = Aa + tc * (Ab_ - Aa);
            const float b_lin  = Ba + tc * (Bb - Ba);
            const float Ca = sqrtf(Aa * Aa + Ba * Ba);
            const float Cb = sqrtf(Ab_ * Ab_ + Bb * Bb);
            const float ha = atan2f(Ba, Aa);
            const float hb = atan2f(Bb, Ab_);
            float dh = hb - ha;                                  /* shortest arc: wrap to [-pi, pi] */
            dh -= 6.283185307179586f * rintf(dh * 0.15915494309189535f);
            const float C_pol = Ca + tc * (Cb - Ca);
            const float h_pol = ha + tc * dh;
            const float a_pol = C_pol * __cosf(h_pol);
            const float b_pol = C_pol * __sinf(h_pol);
            const float C_eff = fminf(Ca, Cb);
            const float r = C_eff / chroma_sigma;
            const float w = (r > 0.0f) ? (1.0f / (1.0f + exp2f(-chroma_n * log2f(r)))) : 0.0f;
            const float a_out  = w * a_pol + (1.0f - w) * a_lin;
            const float b_outv = w * b_pol + (1.0f - w) * b_lin;
            float rr, gg, bb2;
            pg_oklab_inv_f(L_lin, a_out, b_outv, rr, gg, bb2);
            rr = pg_clamp01(pg_fin(rr)); gg = pg_clamp01(pg_fin(gg)); bb2 = pg_clamp01(pg_fin(bb2));
            if (!lin) {
                rr = pg_srgb_encode_sol(rr); gg = pg_srgb_encode_sol(gg); bb2 = pg_srgb_encode_sol(bb2);
                rr = pg_fin(rr); gg = pg_fin(gg); bb2 = pg_fin(bb2);
            }
            out_img[o + p * 3 + 0] = rr;
            out_img[o + p * 3 + 1] = gg;
            out_img[o + p * 3 + 2] = bb2;
        }
    }
    /* Scalar tail for the remaining npx % 4 pixels (expression-identical to the scalar path). */
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + npx4 * 4; i < npx; i += stride) {
        const int64_t o = i * 3;
        const float raw_t = (tmap_opt != nullptr) ? pg_fin(tmap_opt[i]) : t_scalar;

        /* Exact endpoint invariants: bitwise copies for finite inputs (sanitized otherwise). */
        if (!(raw_t > 0.0f)) {                       /* t <= 0 or NaN -> copy A */
            out_img[o]     = pg_fin(A[o]);
            out_img[o + 1] = pg_fin(A[o + 1]);
            out_img[o + 2] = pg_fin(A[o + 2]);
            continue;
        }
        if (raw_t >= 1.0f) {                         /* t >= 1 -> copy B */
            out_img[o]     = pg_fin(Bimg[o]);
            out_img[o + 1] = pg_fin(Bimg[o + 1]);
            out_img[o + 2] = pg_fin(Bimg[o + 2]);
            continue;
        }

        const float tc = raw_t;                      /* already in (0, 1) */
        float ar = pg_fin(A[o]), ag = pg_fin(A[o + 1]), ab = pg_fin(A[o + 2]);
        float br = pg_fin(Bimg[o]), bg = pg_fin(Bimg[o + 1]), bb = pg_fin(Bimg[o + 2]);
        if (!lin) {
            ar = pg_fin(pg_srgb_decode_sol(ar)); ag = pg_fin(pg_srgb_decode_sol(ag)); ab = pg_fin(pg_srgb_decode_sol(ab));
            br = pg_fin(pg_srgb_decode_sol(br)); bg = pg_fin(pg_srgb_decode_sol(bg)); bb = pg_fin(pg_srgb_decode_sol(bb));
        }

        float La, Aa, Ba, Lb, Ab_, Bb;               /* Bb shadows blue channel name; fine locally */
        pg_oklab_fwd_sol(ar, ag, ab, La, Aa, Ba);
        pg_oklab_fwd_sol(br, bg, bb, Lb, Ab_, Bb);

        /* Linear Oklab interpolation. */
        const float L_lin  = La + tc * (Lb - La);
        const float a_lin  = Aa + tc * (Ab_ - Aa);
        const float b_lin  = Ba + tc * (Bb - Ba);

        /* Polar OKLCH interpolation along the shortest angular arc (rintf wrap). */
        const float Ca = sqrtf(Aa * Aa + Ba * Ba);
        const float Cb = sqrtf(Ab_ * Ab_ + Bb * Bb);
        const float ha = atan2f(Ba, Aa);
        const float hb = atan2f(Bb, Ab_);
        float dh = hb - ha;                          /* shortest arc: wrap to [-pi, pi] */
        dh -= 6.283185307179586f * rintf(dh * 0.15915494309189535f);
        const float C_pol = Ca + tc * (Cb - Ca);
        const float h_pol = ha + tc * dh;
        const float a_pol = C_pol * __cosf(h_pol);
        const float b_pol = C_pol * __sinf(h_pol);

        /* Continuous differentiable chroma gate: w = C_eff^n / (C_eff^n + sigma^n), stable form
         * w = 1/(1 + r^-n) with r^-n evaluated on the SFU as exp2f(-n*log2f(r)). */
        const float C_eff = fminf(Ca, Cb);           /* achromatic endpoint -> w -> 0 smoothly */
        const float r = C_eff / chroma_sigma;
        const float w = (r > 0.0f) ? (1.0f / (1.0f + exp2f(-chroma_n * log2f(r)))) : 0.0f;

        /* L_pol = lerp(L_a, L_b, t) is bitwise identical to the linear-Oklab L lerp, so only
           (a, b) need the gated blend. */
        const float a_out  = w * a_pol + (1.0f - w) * a_lin;
        const float b_outv = w * b_pol + (1.0f - w) * b_lin;

        float rr, gg, bb2;
        pg_oklab_inv_f(L_lin, a_out, b_outv, rr, gg, bb2);
        rr = pg_clamp01(pg_fin(rr)); gg = pg_clamp01(pg_fin(gg)); bb2 = pg_clamp01(pg_fin(bb2));
        if (!lin) {
            rr = pg_srgb_encode_sol(rr); gg = pg_srgb_encode_sol(gg); bb2 = pg_srgb_encode_sol(bb2);
            rr = pg_fin(rr); gg = pg_fin(gg); bb2 = pg_fin(bb2);
        }
        out_img[o]     = rr;
        out_img[o + 1] = gg;
        out_img[o + 2] = bb2;
    }
}

/* ================================================================== */
/* Workspace layout — shared by fdit_pore_graft_workspace_bytes and    */
/* fdit_pore_graft_rgb_f32 so query and carve can never disagree.      */
/* ================================================================== */

/* Region plan (all offsets/sizes are byte counts relative to the workspace base):
 *   5 x [W*H*3 floats] planes: LABD (Lab-diff plane, later reused as the RGB-diff plane), T_SCR
 *     (separable-blur scratch), G_LO / G_HI (blurred Lab-diff bandpasses), LFD (low-pass of the RGB
 *     diff). Linearity of the Gaussian blur collapses the old per-image LF/HF/Lab quartet layout
 *     (9 RGB planes) down to 5.
 *   3 x [W*H floats]   buffers: delta_raw/delta_eff, delta_meso, delta_row (meso blur scratch)
 *   1 x Gaussian kernel LUT region (max 2*64+1 = 129 floats -> 516 B -> 768 B aligned)
 * Every region starts at a 256B-aligned offset relative to the base. Returns false on overflow. */
struct PgWorkspaceLayout {
    int64_t off[9];       /* byte offsets of the 9 regions */
    int64_t total_bytes;
};

static bool pg_layout(int64_t u, PgWorkspaceLayout& lay) {
    if (u <= 0 || u > (INT64_MAX / 128)) return false;          /* overflow guard */
    const int64_t rgb_sz = pg_align256((int64_t)u * 3 * (int64_t)sizeof(float));
    const int64_t d_sz   = pg_align256((int64_t)u * (int64_t)sizeof(float));
    const int64_t lut_sz = pg_align256(129 * (int64_t)sizeof(float));
    int64_t cur = 0;
    for (int i = 0; i < 5; ++i) { lay.off[i] = cur; cur += rgb_sz; }   /* LABD..LFD */
    for (int i = 0; i < 3; ++i) { lay.off[5 + i] = cur; cur += d_sz; } /* D_raw, D_meso, D_row */
    lay.off[8] = cur; cur += lut_sz;                                 /* LUT */
    if (cur < lay.off[8]) return false;                              /* wrap guard */
    lay.total_bytes = cur;
    return true;
}

/* ================================================================== */
/* Public API                                                          */
/* ================================================================== */

FDIT_API void fdit_pore_graft_default_config(FditPoreGraftConfig* out_cfg) {
    if (!out_cfg) return;                                   /* NULL-safe no-op */
    out_cfg->sigma_pore      = 1.8f;
    out_cfg->pore_strength   = 0.85f;
    out_cfg->defect_thresh   = 0.045f;
    out_cfg->meso_boost      = 1.35f;
    out_cfg->bandpass_gate   = 1;
    out_cfg->input_is_linear = 0;
    out_cfg->b1_lo_mult      = 0.56f;
    out_cfg->b1_hi_mult      = 7.8f;
}

FDIT_API int64_t fdit_pore_graft_workspace_bytes(int32_t width, int32_t height, int32_t bandpass_gate) {
    if (width <= 0 || height <= 0) return -2;
    if (bandpass_gate != 0 && bandpass_gate != 1) return -2;
    const int64_t u = (int64_t)width * (int64_t)height;
    PgWorkspaceLayout lay;
    if (!pg_layout(u, lay)) return -2;                      /* dims too large for a sane workspace */
    return lay.total_bytes;
}

FDIT_API int32_t fdit_pore_graft_rgb_f32(const float* d_orig_rgb_hwc, const float* d_ai_rgb_hwc,
                                         const float* d_protect_hw_opt, float* d_out_rgb_hwc,
                                         void* d_workspace, int64_t workspace_bytes,
                                         int32_t width, int32_t height,
                                         const FditPoreGraftConfig* cfg, cudaStream_t stream) {
    if (!d_orig_rgb_hwc || !d_ai_rgb_hwc || !d_out_rgb_hwc || !d_workspace || !cfg) return -1;
    if (width <= 0 || height <= 0) return -2;

    /* cfg validation: finite and inside documented ranges. */
    const float sp   = cfg->sigma_pore;
    const float ps   = cfg->pore_strength;
    const float thr  = cfg->defect_thresh;
    const float boost = cfg->meso_boost;
    if (!isfinite(sp) || !isfinite(ps) || !isfinite(thr) || !isfinite(boost)
        || !isfinite(cfg->b1_lo_mult) || !isfinite(cfg->b1_hi_mult)) return -2;
    if (sp < 0.6f || sp > 8.0f || ps < 0.0f || ps > 1.0f || thr < 1e-4f || thr > 1.0f
        || boost < 0.0f || boost > 4.0f || cfg->bandpass_gate != 0 && cfg->bandpass_gate != 1
        || cfg->input_is_linear != 0 && cfg->input_is_linear != 1
        || cfg->b1_lo_mult < 0.1f || cfg->b1_lo_mult > 2.0f
        || cfg->b1_hi_mult < 2.0f || cfg->b1_hi_mult > 16.0f) return -2;

    /* Alignment: images/protect/out at least 4B aligned; workspace must be 256B aligned so every
       carved interior buffer lands on a 256B boundary. */
    if (!pg_ptr_aligned4(d_orig_rgb_hwc) || !pg_ptr_aligned4(d_ai_rgb_hwc)
        || !pg_ptr_aligned4(d_out_rgb_hwc) || !pg_ptr_aligned4(d_workspace)) return -2;
    if (((uintptr_t)d_workspace & (uintptr_t)255u) != 0u) return -2;
    if (d_protect_hw_opt && !pg_ptr_aligned4(d_protect_hw_opt)) return -2;

    const int64_t u = (int64_t)width * (int64_t)height;
    PgWorkspaceLayout lay;
    if (!pg_layout(u, lay)) return -2;
    if (workspace_bytes < lay.total_bytes) return -2;       /* insufficient caller workspace */

    /* Overlap policy: exact full aliasing is allowed ONLY between equally sized buffers (the 3-channel
       RGB images); a cross-size alias such as d_out == d_protect races a 3ch write against a 1ch read
       and is rejected. Any overlap with the caller workspace is likewise rejected. */
    const size_t rgb_bytes = (size_t)u * 3 * sizeof(float);
    const size_t d_bytes   = (size_t)u * sizeof(float);
    const float* imgs[4] = { d_orig_rgb_hwc, d_ai_rgb_hwc, d_protect_hw_opt, d_out_rgb_hwc };
    const size_t img_sz[4] = { rgb_bytes, rgb_bytes, d_protect_hw_opt ? d_bytes : 0, rgb_bytes };
    for (int i = 0; i < 4; ++i) {
        if (!imgs[i]) continue;
        if (pg_overlap(imgs[i], img_sz[i], d_workspace, (size_t)workspace_bytes)) return -2;
        for (int j = i + 1; j < 4; ++j) {
            if (!imgs[j]) continue;
            if (imgs[i] == imgs[j]) {                       /* exact aliasing OK only at equal size */
                if (img_sz[i] != img_sz[j]) return -2;      /* e.g. d_out == d_protect: 3ch vs 1ch race */
                continue;
            }
            if (pg_overlap(imgs[i], img_sz[i], imgs[j], img_sz[j])) return -2;
        }
    }

    /* Derived Gaussian sigmas / radii (R capped at 64 -> max 129 taps fits the LUT region). */
    const float s_b1_lo = fminf(fmaxf(sp * cfg->b1_lo_mult, 0.8f), 1.5f);
    const float s_b1_hi = fminf(fmaxf(sp * cfg->b1_hi_mult, 8.0f), 20.0f);
    const float meso_sigma = fmaxf(2.5f, sp * 2.0f);
    auto radius_of = [](float sigma) {
        int R = (int)ceilf(3.0f * sigma);
        if (R < 1) R = 1;
        if (R > 64) R = 64;
        return R;
    };
    const int R_sp   = radius_of(sp);
    const int R_lo   = radius_of(s_b1_lo);
    const int R_hi   = radius_of(s_b1_hi);
    const int R_meso = radius_of(meso_sigma);

    /* Carve the workspace (all offsets are 256B aligned relative to the base). */
    unsigned char* ws_base = reinterpret_cast<unsigned char*>(d_workspace);
    float* LABD  = reinterpret_cast<float*>(ws_base + lay.off[0]);   /* Lab-diff plane; reused as RGB-diff plane */
    float* T_SCR = reinterpret_cast<float*>(ws_base + lay.off[1]);   /* separable-blur scratch */
    float* G_LO  = reinterpret_cast<float*>(ws_base + lay.off[2]);   /* G_lo(Lab diff) */
    float* G_HI  = reinterpret_cast<float*>(ws_base + lay.off[3]);   /* G_hi(Lab diff) */
    float* LFD   = reinterpret_cast<float*>(ws_base + lay.off[4]);   /* G_sp(RGB diff) low-pass */
    float* D_raw  = reinterpret_cast<float*>(ws_base + lay.off[5]);   /* delta_raw -> delta_eff */
    float* D_meso = reinterpret_cast<float*>(ws_base + lay.off[6]);
    float* D_row  = reinterpret_cast<float*>(ws_base + lay.off[7]);  /* meso blur row scratch */
    float* LUT    = reinterpret_cast<float*>(ws_base + lay.off[8]);

    const int lin = cfg->input_is_linear;
    const int gate = cfg->bandpass_gate;

    /* Host-side separable blur pair: smem-staged h(src -> tmp), v(tmp -> dst), filling the LUT first. */
    auto blur_pair = [&](const float* src, float* tmp, float* dst, int ch, int R, float sigma) {
        pg_k_fill_lut<<<1, 1, 0, stream>>>(LUT, sigma, R);
        const int64_t n_el = (int64_t)width * (int64_t)height * ch;
        pg_k_blur_h_smem<<<pg_grid(n_el), 256, 0, stream>>>(src, tmp, width, height, ch, R, LUT);
        pg_k_blur_v_smem<<<pg_grid(n_el), 256, 0, stream>>>(tmp, dst, (int)((int64_t)width * ch), height, R, LUT);
    };

    /* Wave FD-W30s dynamic per-call env dispatch: FDIT_PORE_GRAFT_LEGACY unset or "0" -> new
     * Speed-of-Light fused path (default); "1" -> Wave-15a legacy smem path; "2" -> Wave-15b
     * previous fast path (enables direct SoL vs prev-fast ABBA). The host-side getenv runs before
     * any launch, so it is CUDA-Graph capture safe. */
    const char* legacy_env = getenv("FDIT_PORE_GRAFT_LEGACY");
    int mode = 0;
    if (legacy_env && legacy_env[0] == '1')      mode = 1;   /* Wave-15a legacy smem path */
    else if (legacy_env && legacy_env[0] == '2') mode = 2;   /* Wave-15b previous fast path */

    if (mode == 0) {
        /* Single parallel 4-warp half-LUT fill of all four radii at once, launched BEFORE the gate
         * branch so BOTH gate==1 AND gate==0 get initialized half-LUTs. */
        pg_k_fill_luts_sol<<<1, 128, 0, stream>>>(LUT, s_b1_lo, R_lo, s_b1_hi, R_hi,
                                                  meso_sigma, R_meso, sp, R_sp);
    }

    /* Fast separable blur pair: symmetric-tap planar-smem h pass + warp-blocked v pass. */
    auto blur_h_fast = [&](const float* src, float* tmp, int ch, int R, float sigma) {
        pg_k_fill_lut<<<1, 1, 0, stream>>>(LUT, sigma, R);
        const int64_t n_el = (int64_t)width * (int64_t)height * ch;
        if (ch == 3) pg_k_blur_h_fast_ch3<<<pg_grid(n_el), 256, 0, stream>>>(src, tmp, width, height, R, LUT);
        else         pg_k_blur_h_fast_ch1<<<pg_grid(n_el), 256, 0, stream>>>(src, tmp, width, height, R, LUT);
    };
    auto blur_v_fast = [&](const float* tmp, float* dst, int ch, int R) {
        pg_k_blur_v_fast<<<pg_grid((int64_t)width * height * ch), 256, 0, stream>>>(
            tmp, dst, (int)((int64_t)width * ch), height, R, LUT);
    };

    if (gate == 1) {
        /* --- Band-1 bandpass difference gate in CIE Lab via blur linearity on lab_diff (4 blurs total
         *     for the whole pipeline instead of 7): G_lo/G_hi of the single diff plane replace the
         *     per-image lo/hi blur pairs. --- */
        if (mode == 0) {
            /* Fused Lab-diff + dual-radius horizontal blur -> PLANAR G_LO/G_HI, then fused dual-radius
             * vertical blur + delta combine -> D_raw in one pass each. */
            const int hx = (width + 255) / 256;                 /* TW=256 x TH=2 tiles */
            const int hy = (height + 1) / 2;
            pg_k_b1_lab_h_dual_sol<<<pg_tile_grid((int64_t)hx * hy), 256, 0, stream>>>(
                d_orig_rgb_hwc, d_ai_rgb_hwc, G_LO, G_HI, width, height, R_lo, R_hi, LUT, lin);
            const int vx = (width + 31) / 32;                   /* TC=32 x TH=64 tiles */
            const int vy = (height + 63) / 64;
            pg_k_b1_v_delta_fused_sol<<<pg_tile_grid((int64_t)vx * vy), 256, 0, stream>>>(
                G_LO, G_HI, D_raw, width, height, R_lo, R_hi, LUT);
        } else if (mode == 1) {
            pg_k_lab_diff<<<pg_grid(u), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u, lin);
            blur_pair(LABD, T_SCR, G_LO, 3, R_lo, s_b1_lo);      /* G_lo(orig_lab - ai_lab) */
            blur_pair(LABD, T_SCR, G_HI, 3, R_hi, s_b1_hi);      /* G_hi(orig_lab - ai_lab) */
            pg_k_b1_delta<<<pg_grid(u), 256, 0, stream>>>(G_LO, G_HI, D_raw, u);
        } else {
            pg_k_lab_diff<<<pg_grid(u), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u, lin);
            blur_h_fast(LABD, T_SCR, 3, R_lo, s_b1_lo);          /* G_lo(orig_lab - ai_lab) */
            blur_v_fast(T_SCR, G_LO, 3, R_lo);
            blur_h_fast(LABD, T_SCR, 3, R_hi, s_b1_hi);          /* G_hi(orig_lab - ai_lab) */
            blur_v_fast(T_SCR, G_HI, 3, R_hi);
            pg_k_b1_delta<<<pg_grid(u), 256, 0, stream>>>(G_LO, G_HI, D_raw, u);
        }
    } else if (mode == 0) {
        /* --- RGB abs-diff gate fused with the meso horizontal blur: one staged pass writes both
         *     the raw delta plane and its horizontally blurred meso row scratch. --- */
        const int hx = (width + 255) / 256;                     /* TW=256 x TH=2 tiles */
        const int hy = (height + 1) / 2;
        pg_k_absdiff_meso_h_sol<<<pg_tile_grid((int64_t)hx * hy), 256, 0, stream>>>(
            d_orig_rgb_hwc, d_ai_rgb_hwc, D_raw, D_row, width, height, R_meso, LUT);
    } else {
        /* --- RGB abs-diff gate --- */
        pg_k_absdiff_max<<<pg_grid(u), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, D_raw, u);
    }

    /* --- Meso-scale delta smoothing + boost --- */
    if (mode == 0) {
        if (gate == 1) {                                        /* horizontal meso pass only */
            const int hx = (width + 255) / 256;                 /* TW=256 x TH=4 tiles */
            const int hy = (height + 3) / 4;
            pg_k_meso_h_sol<<<pg_tile_grid((int64_t)hx * hy), 256, 0, stream>>>(
                D_raw, D_row, width, height, R_meso, LUT);
        }
        const int vx = (width + 31) / 32;                       /* TC=32 x TH=128 tiles */
        const int vy = (height + 127) / 128;
        pg_k_blur_v_delta_eff_fused_sol<<<pg_tile_grid((int64_t)vx * vy), 256, 0, stream>>>(
            D_row, D_raw, width, height, R_meso, LUT, boost);   /* in-place max into D_raw */
    } else if (mode == 1) {
        blur_pair(D_raw, D_row, D_meso, 1, R_meso, meso_sigma);
        pg_k_delta_eff<<<pg_grid(u), 256, 0, stream>>>(D_raw, D_meso, u, boost);
    } else {
        /* Fused vertical blur + delta_eff: in-place max into D_raw kills the D_meso round trip. */
        blur_h_fast(D_raw, D_row, 1, R_meso, meso_sigma);
        pg_k_blur_v_delta_eff_fused<<<pg_grid(u), 256, 0, stream>>>(
            D_row, D_raw, width, height, R_meso, LUT, boost);
    }

    /* --- Low-frequency split at sigma_pore on the single RGB diff plane (the LABD region is dead
     *     after the gate combine and is reused as the diff plane; one blurred plane replaces the
     *     per-image LF/HF quartet by linearity). --- */
    if (mode == 0) {
        /* Fused RGB diff + sigma_pore horizontal blur -> PLANAR T_SCR (eliminates pg_k_rgb_diff &
         * LABD), then fused vertical blur + composite with exact bitwise protect lock. */
        const int hx = (width + 255) / 256;                     /* TW=256 x TH=2 tiles */
        const int hy = (height + 1) / 2;
        pg_k_rgb_diff_h_sol<<<pg_tile_grid((int64_t)hx * hy), 256, 0, stream>>>(
            d_orig_rgb_hwc, d_ai_rgb_hwc, T_SCR, width, height, R_sp, LUT);
        const int vx = (width + 31) / 32;                       /* TC=32 x TH=64 tiles */
        const int vy = (height + 63) / 64;
        pg_k_blur_v_composite_fused_sol<<<pg_tile_grid((int64_t)vx * vy), 256, 0, stream>>>(
            T_SCR /*planar lf*/, d_orig_rgb_hwc, d_ai_rgb_hwc,
            D_raw /*delta_eff*/, d_protect_hw_opt,
            d_out_rgb_hwc, width, height, R_sp, LUT,
            thr, ps);
    } else if (mode == 1) {
        pg_k_rgb_diff<<<pg_grid(u * 3), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u * 3);
        blur_pair(LABD /*diff*/, T_SCR, LFD, 3, R_sp, sp);       /* G_sp(orig - ai) == lf_orig - lf_ai */

        /* --- Final composite (reads d_ai/diff/lf-diff only at the pixel index it writes -> exact full
         *     aliasing safe) --- */
        pg_k_composite<<<pg_grid(u), 256, 0, stream>>>(d_ai_rgb_hwc, LABD /*diff*/, LFD, D_raw,
                                                       d_orig_rgb_hwc, d_protect_hw_opt,
                                                       d_out_rgb_hwc, u, thr, ps);
    } else if (R_sp <= 24) {
        /* sigma_pore <= 8.0f guarantees R_sp = ceil(3*sigma_pore) <= 24; fused vertical blur +
         * composite reads/writes each pixel index exactly once -> exact full aliasing safe. */
        pg_k_rgb_diff<<<pg_grid(u * 3), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u * 3);
        blur_h_fast(LABD /*diff*/, T_SCR, 3, R_sp, sp);
        pg_k_blur_v_composite_fused<<<pg_grid(u), 256, 0, stream>>>(LABD /*diff_rgb*/, T_SCR /*lf*/, 
                                                    d_orig_rgb_hwc, d_ai_rgb_hwc,
                                                    D_raw /*delta_eff*/, d_protect_hw_opt,
                                                    d_out_rgb_hwc, width, height, R_sp, LUT,
                                                    thr, ps);
    } else {
        /* Defensive fallback (never hit while sigma_pore <= 8.0f): unfused v pass + composite. */
        pg_k_rgb_diff<<<pg_grid(u * 3), 256, 0, stream>>>(d_orig_rgb_hwc, d_ai_rgb_hwc, LABD, u * 3);
        blur_h_fast(LABD /*diff*/, T_SCR, 3, R_sp, sp);
        blur_v_fast(T_SCR, LFD, 3, R_sp);
        pg_k_composite<<<pg_grid(u), 256, 0, stream>>>(d_ai_rgb_hwc, LABD /*diff*/, LFD, D_raw,
                                                       d_orig_rgb_hwc, d_protect_hw_opt,
                                                       d_out_rgb_hwc, u, thr, ps);
    }
    return 0;                                                 /* no sync / no alloc: graph-capture safe */
}

FDIT_API int32_t fdit_cofb_oklch_mix_rgb_f32(const float* d_rgb_a_hwc, const float* d_rgb_b_hwc,
                                             const float* d_t_hw_opt, float* d_out_rgb_hwc,
                                             int32_t width, int32_t height,
                                             float t_scalar, float chroma_n, float chroma_sigma,
                                             int32_t input_is_linear, cudaStream_t stream) {
    if (!d_rgb_a_hwc || !d_rgb_b_hwc || !d_out_rgb_hwc) return -1;
    if (width <= 0 || height <= 0) return -2;
    if (!isfinite(t_scalar) || !isfinite(chroma_n) || !isfinite(chroma_sigma)) return -2;
    if (chroma_n < 1.0f || chroma_n > 12.0f) return -2;
    if (chroma_sigma < 1e-4f || chroma_sigma > 0.5f) return -2;
    if (input_is_linear != 0 && input_is_linear != 1) return -2;
    if (!pg_ptr_aligned4(d_rgb_a_hwc) || !pg_ptr_aligned4(d_rgb_b_hwc) || !pg_ptr_aligned4(d_out_rgb_hwc)) return -2;
    if (d_t_hw_opt && !pg_ptr_aligned4(d_t_hw_opt)) return -2;

    const int64_t npx = (int64_t)width * (int64_t)height;
    const size_t rgb_bytes = (size_t)npx * 3 * sizeof(float);
    const size_t t_bytes   = (size_t)npx * sizeof(float);

    /* Exact full aliasing among A/B/out allowed only at equal size (single pass reads each pixel
       before writing); a cross-size alias such as d_out == d_t_hw_opt races a 3ch write against a 1ch
       read and is rejected; partial overlap rejected. */
    const float* bufs[4] = { d_rgb_a_hwc, d_rgb_b_hwc, d_t_hw_opt ? d_t_hw_opt : nullptr, d_out_rgb_hwc };
    const size_t bufs_sz[4] = { rgb_bytes, rgb_bytes, d_t_hw_opt ? t_bytes : 0, rgb_bytes };
    for (int i = 0; i < 4; ++i) {
        if (!bufs[i]) continue;
        for (int j = i + 1; j < 4; ++j) {
            if (!bufs[j]) continue;
            if (bufs[i] == bufs[j]) {                       /* exact aliasing OK only at equal size */
                if (bufs_sz[i] != bufs_sz[j]) return -2;    /* e.g. d_out == d_t_hw_opt: 3ch vs 1ch race */
                continue;
            }
            if (pg_overlap(bufs[i], bufs_sz[i], bufs[j], bufs_sz[j])) return -2;
        }
    }

    /* Wave FD-W30s: default Speed-of-Light SFU mix; FDIT_PORE_GRAFT_LEGACY=1 keeps the original
     * cf_k_mix for exact ABBA comparison. The host-side getenv runs before any launch, so it is
     * CUDA-Graph capture safe. */
    const char* cf_env = getenv("FDIT_PORE_GRAFT_LEGACY");
    if (cf_env && cf_env[0] == '1') {
        cf_k_mix<<<pg_grid(npx), 256, 0, stream>>>(d_rgb_a_hwc, d_rgb_b_hwc, d_t_hw_opt, d_out_rgb_hwc,
                                                   npx, t_scalar, chroma_n, chroma_sigma, (int)input_is_linear);
    } else {
        /* vec4 fast path is legal only when A/Bimg/out_img are ALL simultaneously 16B aligned:
         * each buffer is read/written at identical offsets, so one shared alignment class covers
         * every float4 group access. Otherwise fall back to the fully scalar kernel. */
        const uintptr_t ab = ((uintptr_t)d_rgb_a_hwc | (uintptr_t)d_rgb_b_hwc | (uintptr_t)d_out_rgb_hwc);
        const int vec4_ok = ((ab & (uintptr_t)15u) == 0u) ? 1 : 0;
        cf_k_mix_sol<<<pg_grid(npx), 256, 0, stream>>>(d_rgb_a_hwc, d_rgb_b_hwc, d_t_hw_opt, d_out_rgb_hwc,
                                                       npx, t_scalar, chroma_n, chroma_sigma,
                                                       (int)input_is_linear, vec4_ok);
    }
    return 0;                                                 /* no sync / no alloc: graph-capture safe */
}
