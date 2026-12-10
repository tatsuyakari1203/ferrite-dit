/* Ferrite-DiT Wave FD-W18d — Pure-CUDA Edge-Aware Guided Mask Refinement,
 * Choke/Expand & Soft Feather (fdit_mask_feather). Zero internal allocations,
 * CUDA-Graph capture safe (kernel launches only on the caller stream). All
 * kernels are static __global__ at file scope outside any anonymous namespace;
 * all host helpers are static so nm -g --defined-only exports only the three
 * FDIT_API C symbols. No local stack arrays inside kernels (scalar registers
 * only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120). */

#include "fdit_mask_feather.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>   /* getenv: dynamic per-call FDIT_MASK_FEATHER_LEGACY toggle */

#define FD_MF_BLOCK 256
#define FD_MF_SEG   128   /* per-thread run length for sliding-window box passes */
#define FD_MF_TILE_H FD_MF_BLOCK          /* horizontal box tile: contiguous cols/block */
#define FD_MF_TILE_X 32                   /* vertical box tile columns */
#define FD_MF_TILE_Y (FD_MF_BLOCK / FD_MF_TILE_X)  /* vertical box tile rows (TX*TY==block) */

/* SoL (speed-of-light O(1)) path constants (Wave FD-W30l). */
#define FD_MF_SOL_TJ   512          /* horizontal tile columns for the SoL H-stages */
#define FD_MF_SOL_Q25  33554432.0f  /* Q25 scale: 2^25 = 33554432 (exact in FP32)   */
#define FD_MF_SOL_Q28  268435456.0f /* Q28 scale: 2^28 = 268435456 (exact in FP32)  */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_mf_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_mf_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_mf_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

/* Sanitize one guide channel: non-finite -> 0, optional sRGB decode, clamp [0,1]. */
static __device__ __forceinline__ float fd_mf_chan(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    if (!linear) v = fd_mf_srgb_to_linear(v);
    return fd_mf_clamp01(v);
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Sanitize guide RGB -> luma plane I, and raw mask -> plane p. */
static __global__ void fd_mf_sanitize_kernel(const float* __restrict__ guide,
                                             const float* __restrict__ raw,
                                             float* __restrict__ Ibuf,
                                             float* __restrict__ pbuf,
                                             int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        size_t g = ((size_t)y * (size_t)W + (size_t)x) * 3u;
        float r = fd_mf_chan(guide[g + 0], linear);
        float gg = fd_mf_chan(guide[g + 1], linear);
        float b = fd_mf_chan(guide[g + 2], linear);
        Ibuf[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
        float m = raw[i];
        pbuf[i] = isfinite(m) ? fd_mf_clamp01(m) : 0.0f;
    }
}

/* (b) Separable morphological choke/expand passes (replicate-padded taps). */
static __global__ void fd_mf_morph_h_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int W, int H, int R, int isMin) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        const float* row = src + (size_t)y * (size_t)W;
        float acc = row[fd_mf_clampi(x - R, 0, W - 1)];
        for (int d = -R + 1; d <= R; ++d) {
            float v = row[fd_mf_clampi(x + d, 0, W - 1)];
            acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
        }
        dst[i] = acc;
    }
}

static __global__ void fd_mf_morph_v_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int W, int H, int R, int isMin) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int y = (int)(i / (size_t)W);
        int x = (int)(i - (size_t)y * (size_t)W);
        float acc = src[(size_t)fd_mf_clampi(y - R, 0, H - 1) * (size_t)W + (size_t)x];
        for (int d = -R + 1; d <= R; ++d) {
            float v = src[(size_t)fd_mf_clampi(y + d, 0, H - 1) * (size_t)W + (size_t)x];
            acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
        }
        dst[i] = acc;
    }
}

/* Guided-filter box passes: exact separable sliding-window means over the
 * replicate-padded window semantics
 *   mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)],
 * i.e., the divisor is exactly (2R+1): every replicated boundary tap counts as
 * its own term (windows are NOT normalized by distinct-index count).
 * All three passes are coalesced across contiguous x/y tiles staged through
 * shared memory (global loads/stores run along the contiguous axis), and all
 * index arithmetic is int64-safe ((size_t)/(long long) offsets) for 26MP+.
 * Source and destination planes are always disjoint per launch (race-free). */

/* Horizontal box of A, B, A*A, A*B -> four output planes (stage H1).
 * Coalesced: each block stages a halo-padded tile of FD_MF_TILE_H contiguous
 * columns of one row in shared memory; one thread per contiguous column sums
 * the (2R+1) replicate taps and stores contiguously. */
static __global__ void fd_mf_box_h4_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ MA,
                                           float* __restrict__ MB,
                                           float* __restrict__ MAA,
                                           float* __restrict__ MAB,
                                           int W, int H, int R) {
    const int TJ   = FD_MF_TILE_H;      /* contiguous columns per block */
    const int rows = TJ + 2 * R;        /* halo-staged tap rows */
    extern __shared__ float sh[];       /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_mf_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                float av = A[o], bv = B[o];
                sa[t] = av; sb[t] = bv;
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;                  /* tap d=-R sits here */
                const float* bj = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f, sAA = 0.0f, sAB = 0.0f;
                for (int d = -R; d <= R; ++d) {
                    float av = sj[d + R], bv = bj[d + R];
                    sA += av; sB += bv; sAA += av * av; sAB += av * bv;
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                MA[o] = sA * invn; MB[o] = sB * invn; MAA[o] = sAA * invn; MAB[o] = sAB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of two independent planes A,B -> OA,OB (stages V1a/V1b/V2).
 * Coalesced: each block stages a halo-padded tile of FD_MF_TILE_Y rows x
 * FD_MF_TILE_X contiguous columns in shared memory; loads and stores run along
 * the contiguous x axis (one thread per pixel). */
static __global__ void fd_mf_box_v2_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ OA,
                                           float* __restrict__ OB,
                                           int W, int H, int R) {
    const int TX = FD_MF_TILE_X, TY = FD_MF_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [A|B] x rows x TX */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += blockDim.x / TX) {       /* coalesced load */
                int gr = fd_mf_clampi(i0 - R + r, 0, H - 1);
                int gc = fd_mf_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[r * TX + tx] = A[o];
                sh[(rows + r) * TX + tx] = B[o];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = ty + d + R;                             /* row index in shared */
                    sA += sh[rr * TX + tx]; sB += sh[(rows + rr) * TX + tx];
                }
                size_t o = (size_t)i * (size_t)W + (size_t)x;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Horizontal box of two independent planes A,B -> OA,OB (stage H2).
 * Coalesced tile staging identical to fd_mf_box_h4_kernel. */
static __global__ void fd_mf_box_h2_kernel(const float* __restrict__ A,
                                           const float* __restrict__ B,
                                           float* __restrict__ OA,
                                           float* __restrict__ OB,
                                           int W, int H, int R) {
    const int TJ   = FD_MF_TILE_H;
    const int rows = TJ + 2 * R;
    extern __shared__ float sh[];                     /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_mf_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                sa[t] = A[o]; sb[t] = B[o];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;
                const float* bj = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {
                    sA += sj[d + R]; sB += bj[d + R];
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (c2) Per-pixel guided-filter coefficients a,b from the four box means. */
static __global__ void fd_mf_ab_kernel(const float* __restrict__ mI,
                                       const float* __restrict__ mP,
                                       const float* __restrict__ mII,
                                       const float* __restrict__ mIP,
                                       float* __restrict__ Aout,
                                       float* __restrict__ Bout,
                                       int W, int H, float eps) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float Iv = mI[i], Pv = mP[i];
        float var_I = fmaxf(0.0f, mII[i] - Iv * Iv);
        float cov_Ip = mIP[i] - Iv * Pv;
        float a = cov_Ip / (var_I + eps);
        Aout[i] = a;
        Bout[i] = Pv - a * Iv;
    }
}

/* (d) Post-refine feather & fail-closed locks. */
static __global__ void fd_mf_post_kernel(const float* __restrict__ Ibuf,
                                         const float* __restrict__ pbuf,
                                         const float* __restrict__ ma,
                                         const float* __restrict__ mb,
                                         const float* __restrict__ prot,
                                         float* __restrict__ out,
                                         int W, int H,
                                         FditMaskFeatherConfig cfg, int guided) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float q = guided ? ma[i] * Ibuf[i] + mb[i] : pbuf[i];
        q = fd_mf_clamp01(q);
        if (cfg.feather_gamma != 1.0f && q > 0.0f && q < 1.0f) q = powf(q, cfg.feather_gamma);
        if (q < cfg.noise_floor) q = 0.0f;
        else if (q > 1.0f - cfg.ceil_snap) q = 1.0f;
        if (prot != NULL) {
            float pr = prot[i];
            if (isfinite(pr) && pr >= cfg.protect_thresh) q = 0.0f;   /* fail-closed 0-ULP */
        }
        out[i] = q;
    }
}

/* ------------------------------------------------------------------ */
/* SoL (speed-of-light O(1)) path — Wave FD-W30l.                       */
/*                                                                     */
/* Collapses the legacy launch chain into 4 O(1) launches when         */
/* choke_px == 0 && guided (7 with morph). Plane layout inside the     */
/* caller ws[8*n] (n >= 8, ws only validated 4B-aligned):              */
/*   Ibuf   [0 .. n)                 float luma I in [0,1]             */
/*   P_q25  [off_q25 .. +4n)         16B-aligned uint4[n]: horizontal- */
/*           mean Q25 of (I, p, I*I, I*p); every quantity in [0,1],    */
/*           R <= 32 => (2R+1)*2^25 <= 65*2^25 = 2.18e9 < 2^31, so     */
/*           modular uint32 prefix diffs are 100% EXACT, zero overflow.*/
/*   P_ab   [off_ab .. +2n)          16B-aligned float2[n] (a, b)      */
/*   P_h2   == P_q25 region          reused after VAB kills P_q25      */
/*   choke != 0: pbuf = ws+off_ab, morph_tmp = ws+off_ab+n (disjoint   */
/*           from Ibuf/P_q25, dead before VAB writes P_ab).            */
/* off_q25 = align16_f(ws, n) <= n+3; off_ab = align16_f(ws, off_q25+  */
/* 4n) <= 5n+6; total <= 7n+6 <= 8n whenever n >= 8 — guarantees 100%  */
/* 16B-aligned uint4/float2 global accesses even with a 4B-aligned ws. */
/* ------------------------------------------------------------------ */

/* Q25 quantization of a value in [0,1] via hardware rounding. */
static __device__ __forceinline__ uint32_t fd_mf_q25(float v) {
    return __float2uint_rn(v * FD_MF_SOL_Q25);
}

/* Exact-ish Q25 mean of a modular uint32 window sum: round(sum / d) through
 * the host-provided magic reciprocal recip = floor(2^32/d)+1 — one 64-bit
 * multiply-add-shift, zero integer division, zero FP64. Worst-case error is
 * 1 Q25 ULP (~3e-8), far inside the 2e-5 parity budget. */
static __device__ __forceinline__ uint32_t fd_mf_q25_mean(uint32_t sum, uint32_t recip) {
    return (uint32_t)(((uint64_t)sum * (uint64_t)recip + (1ULL << 31)) >> 32);
}

/* Shared H1 block scan: four independent uint32 modular prefix scans over the
 * per-thread chunk values (up to 3 elements each, invalid slots zeroed).
 * Writes inclusive prefixes into SoA pref[4][N1] at pref[ch*N1 + e + 1];
 * slot 0 of every channel is zeroed. CRITICAL WARP DEADLOCK RULE: every
 * __shfl_up_sync is hoisted out of ternaries; the cross-warp offset is a
 * redundant 8-wide scan executed by EVERY warp (no conditional shuffle). */
static __device__ __forceinline__ void fd_mf_h4_scan4(
    uint32_t* __restrict__ pref, uint32_t* __restrict__ wsum,
    uint32_t a0, uint32_t a1, uint32_t a2,
    uint32_t b0, uint32_t b1, uint32_t b2,
    uint32_t c0, uint32_t c1, uint32_t c2,
    uint32_t d0, uint32_t d1, uint32_t d2,
    int cnt, int e0, int tid, int lane, int warp, int N1)
{
    if (tid == 0) { pref[0] = 0u; pref[N1] = 0u; pref[2 * N1] = 0u; pref[3 * N1] = 0u; }
    /* channel A (I) */
    {
        const uint32_t tot = a0 + a1 + a2;
        uint32_t run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0u;
        }
        if (lane == 31) wsum[warp] = run;
        __syncthreads();
        uint32_t w = (lane < 8) ? wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0u;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        uint32_t r = run - tot + ((warp > 0) ? iprev : 0u);
        if (cnt > 0) {
            r += a0; pref[e0 + 1] = r;
            if (cnt > 1) { r += a1; pref[e0 + 2] = r; }
            if (cnt > 2) { r += a2; pref[e0 + 3] = r; }
        }
    }
    /* channel B (p) */
    {
        const uint32_t tot = b0 + b1 + b2;
        uint32_t run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0u;
        }
        if (lane == 31) wsum[8 + warp] = run;
        __syncthreads();
        uint32_t w = (lane < 8) ? wsum[8 + lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0u;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        uint32_t r = run - tot + ((warp > 0) ? iprev : 0u);
        if (cnt > 0) {
            r += b0; pref[N1 + e0 + 1] = r;
            if (cnt > 1) { r += b1; pref[N1 + e0 + 2] = r; }
            if (cnt > 2) { r += b2; pref[N1 + e0 + 3] = r; }
        }
    }
    /* channel C (I*I) */
    {
        const uint32_t tot = c0 + c1 + c2;
        uint32_t run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0u;
        }
        if (lane == 31) wsum[16 + warp] = run;
        __syncthreads();
        uint32_t w = (lane < 8) ? wsum[16 + lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0u;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        uint32_t r = run - tot + ((warp > 0) ? iprev : 0u);
        if (cnt > 0) {
            r += c0; pref[2 * N1 + e0 + 1] = r;
            if (cnt > 1) { r += c1; pref[2 * N1 + e0 + 2] = r; }
            if (cnt > 2) { r += c2; pref[2 * N1 + e0 + 3] = r; }
        }
    }
    /* channel D (I*p) */
    {
        const uint32_t tot = d0 + d1 + d2;
        uint32_t run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0u;
        }
        if (lane == 31) wsum[24 + warp] = run;
        __syncthreads();
        uint32_t w = (lane < 8) ? wsum[24 + lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0u;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        uint32_t r = run - tot + ((warp > 0) ? iprev : 0u);
        if (cnt > 0) {
            r += d0; pref[3 * N1 + e0 + 1] = r;
            if (cnt > 1) { r += d1; pref[3 * N1 + e0 + 2] = r; }
            if (cnt > 2) { r += d2; pref[3 * N1 + e0 + 3] = r; }
        }
    }
    __syncthreads();   /* all cross-thread pref[] writes visible before the output phase reads them */
}

/* Shared H2 block scan: two independent int64 prefix scans over the per-thread
 * chunk values (up to 3 Q28 elements each). Same deadlock-rule discipline as
 * fd_mf_h4_scan4. int64 prefixes never wrap here (576 * 250 * 2^28 << INT64_MAX). */
static __device__ __forceinline__ void fd_mf_h2_scan2(
    long long* __restrict__ pref, long long* __restrict__ wsum,
    long long a0, long long a1, long long a2,
    long long b0, long long b1, long long b2,
    int cnt, int e0, int tid, int lane, int warp, int N1)
{
    if (tid == 0) { pref[0] = 0; pref[N1] = 0; }
    /* channel A (a) */
    {
        const long long tot = a0 + a1 + a2;
        long long run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0LL;
        }
        if (lane == 31) wsum[warp] = run;
        __syncthreads();
        long long w = (lane < 8) ? wsum[lane] : 0LL;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0LL;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        long long r = run - tot + ((warp > 0) ? iprev : 0LL);
        if (cnt > 0) {
            r += a0; pref[e0 + 1] = r;
            if (cnt > 1) { r += a1; pref[e0 + 2] = r; }
            if (cnt > 2) { r += a2; pref[e0 + 3] = r; }
        }
    }
    /* channel B (b) */
    {
        const long long tot = b0 + b1 + b2;
        long long run = tot;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, run, off);
            run += (lane >= off) ? up : 0LL;
        }
        if (lane == 31) wsum[8 + warp] = run;
        __syncthreads();
        long long w = (lane < 8) ? wsum[8 + lane] : 0LL;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const auto up = __shfl_up_sync(0xffffffffu, w, off);
            w += (lane >= off) ? up : 0LL;
        }
        const auto iprev = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
        long long r = run - tot + ((warp > 0) ? iprev : 0LL);
        if (cnt > 0) {
            r += b0; pref[N1 + e0 + 1] = r;
            if (cnt > 1) { r += b1; pref[N1 + e0 + 2] = r; }
            if (cnt > 2) { r += b2; pref[N1 + e0 + 3] = r; }
        }
    }
    __syncthreads();   /* all cross-thread pref[] writes visible before the output phase reads them */
}

/* Stage H1-fused (choke_px == 0 && guided): reads d_guide_rgb_hwc + raw mask
 * DIRECTLY (eliminates the entire legacy sanitize launch / -208 MB DRAM),
 * writes Ibuf[o] for in-tile pixels while computing (I, p, I*I, I*p) in
 * registers, then one TJ=512 single-pass horizontal box mean per row tile:
 * chunk-3 SoA staging, shared uint32 modular prefix scan, magic-reciprocal
 * Q25 means stored as uint4 (STG.128). */
static __global__ void fd_mf_h4_sanitize_sol(const float* __restrict__ guide,
                                             const float* __restrict__ raw,
                                             float* __restrict__ Ibuf,
                                             uint4* __restrict__ Pq,
                                             int W, int H, int R, uint32_t recip, int linear) {
    const int TJ = FD_MF_SOL_TJ;
    const int N = TJ + 2 * R;                    /* <= 576 staged taps */
    const int N1 = N + 1;
    extern __shared__ uint32_t sh_u32[];         /* [4][N1] prefixes + [4][8] warp sums */
    uint32_t* pref = sh_u32;
    uint32_t* wsum = sh_u32 + 4 * N1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = 3 * tid;
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            /* load + sanitize + quantize a chunk of up to 3 staged columns */
            uint32_t a0=0u,a1=0u,a2=0u,b0=0u,b1=0u,b2=0u,c0=0u,c1=0u,c2=0u,d0=0u,d1=0u,d2=0u;
            int cnt = 0;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int e = e0 + k;
                if (e < N) {
                    const int x  = j0 - R + e;                  /* unclamped staged column */
                    const int gj = fd_mf_clampi(x, 0, W - 1);   /* replicate pad tap */
                    const size_t o = (size_t)y * W + gj;
                    const size_t g = o * 3u;
                    const float rr = fd_mf_chan(guide[g + 0], linear);
                    const float gg = fd_mf_chan(guide[g + 1], linear);
                    const float bb = fd_mf_chan(guide[g + 2], linear);
                    const float I = 0.2126f * rr + 0.7152f * gg + 0.0722f * bb;
                    const float m = raw[o];
                    const float p = isfinite(m) ? fd_mf_clamp01(m) : 0.0f;
                    if (x >= j0 && x < j0 + TJ && x < W) Ibuf[(size_t)y * W + x] = I;   /* in-tile only */
                    const uint32_t qI = fd_mf_q25(I), qP = fd_mf_q25(p);
                    const uint32_t qII = fd_mf_q25(I * I), qIP = fd_mf_q25(I * p);
                    if (k == 0)      { a0=qI; b0=qP; c0=qII; d0=qIP; }
                    else if (k == 1) { a1=qI; b1=qP; c1=qII; d1=qIP; }
                    else             { a2=qI; b2=qP; c2=qII; d2=qIP; }
                    ++cnt;
                }
            }
            fd_mf_h4_scan4(pref, wsum, a0,a1,a2,b0,b1,b2,c0,c1,c2,d0,d1,d2,
                           cnt, e0, tid, lane, warp, N1);
            /* output phase: 2 columns per thread, STG.128 uint4 Q25 means */
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int u = 2 * tid + k;
                const int x = j0 + u;
                if (x < W) {
                    const uint32_t sI  = pref[u + 2*R + 1] - pref[u];
                    const uint32_t sP  = pref[N1 + u + 2*R + 1] - pref[N1 + u];
                    const uint32_t sII = pref[2*N1 + u + 2*R + 1] - pref[2*N1 + u];
                    const uint32_t sIP = pref[3*N1 + u + 2*R + 1] - pref[3*N1 + u];
                    Pq[(size_t)y * W + x] = make_uint4(fd_mf_q25_mean(sI, recip),
                                                       fd_mf_q25_mean(sP, recip),
                                                       fd_mf_q25_mean(sII, recip),
                                                       fd_mf_q25_mean(sIP, recip));
                }
            }
            __syncthreads();   /* trailing: next row iteration reuses pref/wsum */
        }
    }
}

/* Stage H1-planes (choke_px != 0 && guided): reads Ibuf + pbuf -> P_q25.
 * Identical single-pass TJ=512 chunk-3 SoA staging / prefix scan / magic Q25
 * store as fd_mf_h4_sanitize_sol, sharing the exact device scan helper. */
static __global__ void fd_mf_h4_planes_sol(const float* __restrict__ Ibuf,
                                           const float* __restrict__ pbuf,
                                           uint4* __restrict__ Pq,
                                           int W, int H, int R, uint32_t recip) {
    const int TJ = FD_MF_SOL_TJ;
    const int N = TJ + 2 * R;
    const int N1 = N + 1;
    extern __shared__ uint32_t sh_u32[];
    uint32_t* pref = sh_u32;
    uint32_t* wsum = sh_u32 + 4 * N1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = 3 * tid;
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            uint32_t a0=0u,a1=0u,a2=0u,b0=0u,b1=0u,b2=0u,c0=0u,c1=0u,c2=0u,d0=0u,d1=0u,d2=0u;
            int cnt = 0;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int e = e0 + k;
                if (e < N) {
                    const int gj = fd_mf_clampi(j0 - R + e, 0, W - 1);
                    const size_t o = (size_t)y * W + gj;
                    const float I = Ibuf[o], p = pbuf[o];
                    const uint32_t qI = fd_mf_q25(I), qP = fd_mf_q25(p);
                    const uint32_t qII = fd_mf_q25(I * I), qIP = fd_mf_q25(I * p);
                    if (k == 0)      { a0=qI; b0=qP; c0=qII; d0=qIP; }
                    else if (k == 1) { a1=qI; b1=qP; c1=qII; d1=qIP; }
                    else             { a2=qI; b2=qP; c2=qII; d2=qIP; }
                    ++cnt;
                }
            }
            fd_mf_h4_scan4(pref, wsum, a0,a1,a2,b0,b1,b2,c0,c1,c2,d0,d1,d2,
                           cnt, e0, tid, lane, warp, N1);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int u = 2 * tid + k;
                const int x = j0 + u;
                if (x < W) {
                    const uint32_t sI  = pref[u + 2*R + 1] - pref[u];
                    const uint32_t sP  = pref[N1 + u + 2*R + 1] - pref[N1 + u];
                    const uint32_t sII = pref[2*N1 + u + 2*R + 1] - pref[2*N1 + u];
                    const uint32_t sIP = pref[3*N1 + u + 2*R + 1] - pref[3*N1 + u];
                    Pq[(size_t)y * W + x] = make_uint4(fd_mf_q25_mean(sI, recip),
                                                       fd_mf_q25_mean(sP, recip),
                                                       fd_mf_q25_mean(sII, recip),
                                                       fd_mf_q25_mean(sIP, recip));
                }
            }
            __syncthreads();
        }
    }
}

/* SMEM-tiled separable morph (choke_px != 0, R = |choke_px| <= 12).
 * Horizontal pass: TJ=512 row tile staged in SMEM (TJ+2R floats <= 2.1 KiB)
 * -> coalesced 1x global read per pixel, no 64-bit div/mod. */
static __global__ void fd_mf_morph_h_sol(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int W, int H, int R, int isMin) {
    const int TJ = FD_MF_SOL_TJ;
    const int N = TJ + 2 * R;
    extern __shared__ float sh[];                /* [N] */
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < N; t += FD_MF_BLOCK) {   /* coalesced load */
                const int jj = fd_mf_clampi(j0 - R + t, 0, W - 1);
                sh[t] = src[(size_t)y * W + jj];
            }
            __syncthreads();
            for (int u = threadIdx.x; u < TJ; u += FD_MF_BLOCK) {  /* 2 outputs/thread */
                const int x = j0 + u;
                if (x < W) {
                    const float* sj = sh + u;                      /* tap d=-R sits here */
                    float acc = sj[0];
                    for (int dd = -R + 1; dd <= R; ++dd) {
                        const float v = sj[dd + R];
                        acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
                    }
                    dst[(size_t)y * W + x] = acc;
                }
            }
            __syncthreads();
        }
    }
}

/* Vertical morph pass: 32x32 tile staged in SMEM ((32+2R)*32 floats <= 7 KiB
 * at R <= 12) -> coalesced 1x global read per pixel. */
static __global__ void fd_mf_morph_v_sol(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int W, int H, int R, int isMin) {
    const int rows = 32 + 2 * R;
    extern __shared__ float sh[];                /* [rows * 32] */
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;   /* 32 cols x 8 row-lanes */
    for (int xb = blockIdx.x; (size_t)xb * 32u < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * 32;
        for (int yb = blockIdx.y; (size_t)yb * 32u < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * 32;
            for (int t = threadIdx.x; t < rows * 32; t += FD_MF_BLOCK) {  /* coalesced load */
                const int r = t >> 5, cc = t & 31;
                const int gr = fd_mf_clampi(i0 - R + r, 0, H - 1);
                const int gc = fd_mf_clampi(x0 + cc, 0, W - 1);
                sh[r * 32 + cc] = src[(size_t)gr * W + gc];
            }
            __syncthreads();
            for (int tr = ty; tr < 32; tr += 8) {                   /* 4 rows per lane */
                const int gi = i0 + tr, x = x0 + tx;
                if (gi < H && x < W) {
                    const float* sc = sh + tr * 32 + tx;            /* tap d=-R sits here */
                    float acc = sc[0];
                    for (int dd = -R + 1; dd <= R; ++dd) {
                        const float v = sc[(dd + R) * 32];
                        acc = isMin ? fminf(acc, v) : fmaxf(acc, v);
                    }
                    dst[(size_t)gi * W + x] = acc;
                }
            }
            __syncthreads();
        }
    }
}

/* Stage V1+AB fused: collapses legacy V1a + V1b + ab (3 launches, 1.25 GB DRAM)
 * into ONE kernel. 32-col x TY-row dynamic-SMEM vertical sliding tile
 * (blockDim 256 = 32x8, chunk rows per lane), O(1) +1/-1 sliding sums in
 * uint32 Q25 — ZERO overflow since 65 * 2^25 < 2^31. TY=32 when R<=24 and
 * TY=16 when R>24: BOTH keep SMEM at exactly 40 KiB <= 48 KiB default limit,
 * zero cudaFuncSetAttribute needed, 100% CUDA-Graph safe. Emits float2(a,b)
 * to P_ab (STG.64). */
static __global__ void fd_mf_vab_sol_t32(const uint4* __restrict__ Pq,
                                         float2* __restrict__ Pab,
                                         int W, int H, int R, int TY,
                                         float eps, float invn_q25_f) {
    const int c = threadIdx.x & 31;          /* column in tile */
    const int l = threadIdx.x >> 5;          /* row lane (8 lanes) */
    const int chunk = TY >> 3;               /* consecutive rows per lane */
    const int tr0 = l * chunk;
    const int rows = TY + 2 * R;             /* staged halo rows */
    extern __shared__ uint4 sh_u4[];           /* [rows * 32] */
    for (int xb = blockIdx.x; (size_t)xb * 32u < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * 32;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int t = threadIdx.x; t < rows * 32; t += FD_MF_BLOCK) {   /* coalesced stage */
                const int r = t >> 5, cc = t & 31;
                const int gr = fd_mf_clampi(i0 - R + r, 0, H - 1);
                const int gc = fd_mf_clampi(x0 + cc, 0, W - 1);
                sh_u4[r * 32 + cc] = Pq[(size_t)gr * W + gc];
            }
            __syncthreads();
            const uint4* colp = sh_u4 + tr0 * 32 + c;
            uint32_t sx = 0u, sy = 0u, sz = 0u, sw = 0u;
            for (int r = 0; r <= 2 * R; ++r) {                 /* O(R) window init */
                const uint4 v = colp[r * 32];
                sx += v.x; sy += v.y; sz += v.z; sw += v.w;    /* modular uint32: exact */
            }
            for (int k = 0; k < chunk; ++k) {                  /* O(1) slide per row */
                const int tr = tr0 + k;
                const int gi = i0 + tr;
                const int x = x0 + c;
                if (gi < H && x < W) {
                    const float mI  = (float)sx * invn_q25_f;   /* pure FP32 scaling */
                    const float mP  = (float)sy * invn_q25_f;
                    const float mII = (float)sz * invn_q25_f;
                    const float mIP = (float)sw * invn_q25_f;
                    const float varI = fmaxf(0.0f, mII - mI * mI);
                    const float a = (mIP - mI * mP) / (varI + eps);
                    const float b = mP - a * mI;
                    Pab[(size_t)gi * W + x] = make_float2(a, b);          /* STG.64 */
                }
                if (k + 1 < chunk) {
                    const uint4 vnew = colp[(k + 1 + 2 * R) * 32];
                    const uint4 vold = colp[k * 32];
                    sx += vnew.x - vold.x; sy += vnew.y - vold.y;
                    sz += vnew.z - vold.z; sw += vnew.w - vold.w;
                }
            }
            __syncthreads();
        }
    }
}

/* Stage H2: horizontal box of a,b with int64 Q28 staging (hardware
 * __float2ll_rn quantization, scale 2^28; |a| <= 250, |b| <= 251 =>
 * 251 * 576 * 2^28 << INT64_MAX with 3.7e-9 resolution). Single-pass
 * TJ=512, chunk-3 SoA prefixes, pure FP32 output scaling, coalesced
 * float2 LDG.64/STG.64 (P_ab -> P_h2 reusing the dead P_q25 region). */
static __global__ void fd_mf_h2_sol(const float2* __restrict__ Pab,
                                    float2* __restrict__ Ph2,
                                    int W, int H, int R, float invn_q28_f) {
    const int TJ = FD_MF_SOL_TJ;
    const int N = TJ + 2 * R;
    const int N1 = N + 1;
    extern __shared__ long long sh_i64[];      /* [2][N1] prefixes + [2][8] warp sums */
    long long* pref = sh_i64;
    long long* wsum = sh_i64 + 2 * N1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = 3 * tid;
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            long long a0=0,a1=0,a2=0,b0=0,b1=0,b2=0;
            int cnt = 0;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int e = e0 + k;
                if (e < N) {
                    const int gj = fd_mf_clampi(j0 - R + e, 0, W - 1);
                    const float2 ab = Pab[(size_t)y * W + gj];
                    const long long qa = __float2ll_rn(ab.x * FD_MF_SOL_Q28);   /* hardware Q28 */
                    const long long qb = __float2ll_rn(ab.y * FD_MF_SOL_Q28);
                    if (k == 0)      { a0=qa; b0=qb; }
                    else if (k == 1) { a1=qa; b1=qb; }
                    else             { a2=qa; b2=qb; }
                    ++cnt;
                }
            }
            fd_mf_h2_scan2(pref, wsum, a0,a1,a2,b0,b1,b2, cnt, e0, tid, lane, warp, N1);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int u = 2 * tid + k;
                const int x = j0 + u;
                if (x < W) {
                    const long long da = pref[u + 2*R + 1] - pref[u];
                    const long long db = pref[N1 + u + 2*R + 1] - pref[N1 + u];
                    Ph2[(size_t)y * W + x] = make_float2((float)da * invn_q28_f,   /* pure FP32 */
                                                         (float)db * invn_q28_f);   /* STG.64 */
                }
            }
            __syncthreads();
        }
    }
}

/* Stage V2+Post fused: collapses legacy V2 + fd_mf_post_kernel (2 launches)
 * into ONE kernel. Dynamic-SMEM 32x32 vertical tile of float2
 * ((32+2R)*32*8 <= 24 KiB even at R=32 => 2+ blocks/SM). O(1) +1/-1 sliding
 * vertical sums in int64 Q28 (hardware __float2ll_rn requantization of the
 * P_h2 floats, pure FP32 scaling), reads Ibuf[o] and optional prot[o],
 * applies exact q = ma*I + mb, clamp01, feather_gamma powf, noise_floor,
 * ceil_snap and the fail-closed 0-ULP protect_thresh lock, writes out. */
static __global__ void fd_mf_v2_post_sol(const float2* __restrict__ Ph2,
                                         const float* __restrict__ Ibuf,
                                         const float* __restrict__ prot,
                                         float* __restrict__ out,
                                         int W, int H, int R, float invn_q28_f,
                                         FditMaskFeatherConfig cfg) {
    const int rows = 32 + 2 * R;               /* <= 96 staged rows */
    extern __shared__ float2 sh_f2[];          /* [rows * 32] <= 24 KiB */
    const int c = threadIdx.x & 31, l = threadIdx.x >> 5;
    const int tr0 = l * 4;                     /* 4 consecutive rows per lane */
    for (int xb = blockIdx.x; (size_t)xb * 32u < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * 32;
        for (int yb = blockIdx.y; (size_t)yb * 32u < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * 32;
            for (int t = threadIdx.x; t < rows * 32; t += FD_MF_BLOCK) {   /* coalesced stage */
                const int r = t >> 5, cc = t & 31;
                const int gr = fd_mf_clampi(i0 - R + r, 0, H - 1);
                const int gc = fd_mf_clampi(x0 + cc, 0, W - 1);
                sh_f2[r * 32 + cc] = Ph2[(size_t)gr * W + gc];
            }
            __syncthreads();
            const float2* colp = sh_f2 + tr0 * 32 + c;
            long long sa = 0, sb = 0;
            for (int r = 0; r <= 2 * R; ++r) {                 /* O(R) window init */
                const float2 v = colp[r * 32];
                sa += __float2ll_rn(v.x * FD_MF_SOL_Q28);
                sb += __float2ll_rn(v.y * FD_MF_SOL_Q28);
            }
            for (int k = 0; k < 4; ++k) {                      /* O(1) slide per row */
                const int tr = tr0 + k;
                const int gi = i0 + tr;
                const int x = x0 + c;
                if (gi < H && x < W) {
                    const float ma = (float)sa * invn_q28_f;   /* pure FP32 scaling */
                    const float mb = (float)sb * invn_q28_f;
                    const size_t o = (size_t)gi * W + x;
                    float q = ma * Ibuf[o] + mb;
                    q = fd_mf_clamp01(q);
                    if (cfg.feather_gamma != 1.0f && q > 0.0f && q < 1.0f) q = powf(q, cfg.feather_gamma);
                    if (q < cfg.noise_floor) q = 0.0f;
                    else if (q > 1.0f - cfg.ceil_snap) q = 1.0f;
                    if (prot != NULL) {
                        const float pr = prot[o];
                        if (isfinite(pr) && pr >= cfg.protect_thresh) q = 0.0f;   /* fail-closed 0-ULP */
                    }
                    out[o] = q;
                }
                if (k < 3) {
                    const float2 vnew = colp[(k + 1 + 2 * R) * 32];
                    const float2 vold = colp[k * 32];
                    sa += __float2ll_rn(vnew.x * FD_MF_SOL_Q28) - __float2ll_rn(vold.x * FD_MF_SOL_Q28);
                    sb += __float2ll_rn(vnew.y * FD_MF_SOL_Q28) - __float2ll_rn(vold.y * FD_MF_SOL_Q28);
                }
            }
            __syncthreads();
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_mf_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* Exact workspace requirement: 8 float planes of W*H elements. 0 on invalid/overflow. */
static size_t fd_mf_workspace_required(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    size_t n = 0;
    if (!fd_mf_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return 0;
    size_t r = 0;
    if (!fd_mf_mul_ok(n, 8u * sizeof(float), &r)) return 0;   /* 8 planes x 4 bytes */
    return r;
}

static int fd_mf_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    uintptr_t ae = as + asize, be = bs + bsize;   /* sizes << address space: no wrap */
    return as < be && bs < ae;
}

static int fd_mf_cfg_valid(const FditMaskFeatherConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->choke_px >= -12 && c->choke_px <= 12)) return 0;
    if (!(c->guided_radius >= 0 && c->guided_radius <= 32)) return 0;
    if (!(c->guided_eps >= 1e-6f && c->guided_eps <= 1.0f)) return 0;
    if (!(c->feather_gamma >= 0.25f && c->feather_gamma <= 4.0f)) return 0;
    if (!(c->noise_floor >= 0.0f && c->noise_floor <= 0.25f)) return 0;
    if (!(c->ceil_snap >= 0.0f && c->ceil_snap <= 0.25f)) return 0;
    if (!(c->protect_thresh >= 0.5f && c->protect_thresh <= 1.0f)) return 0;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return 0;
    return 1;
}

static unsigned fd_mf_grid_for(size_t items) {
    size_t g = (items + FD_MF_BLOCK - 1) / FD_MF_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* Smallest m >= k such that ws + 4*m is 16B-aligned. ws is validated 4B-aligned
 * by the caller contract, so the pad is always in {0,1,2,3} floats. */
static size_t fd_mf_align16_f(const float* ws, size_t k) {
    const uintptr_t a = (uintptr_t)(ws + k);
    return k + (((16u - ((unsigned)(a & 15u))) & 15u) >> 2);
}

/* SoL O(1) guided-mask schedule: 4 launches when choke_px == 0 && guided,
 * 7 when a morph is requested. Zero internal allocations, kernel launches only
 * on the caller stream => 100% CUDA-Graph capture/replay bit-exact. */
static int fd_mf_sol_run(const float* guide, const float* raw, const float* prot,
                         float* out, float* ws, size_t n, int W, int H,
                         const FditMaskFeatherConfig* cfg, cudaStream_t stream) {
    const int R = cfg->guided_radius;                 /* [1,32] validated */
    const unsigned d = (unsigned)(2 * R + 1);         /* odd window size [3,65] */
    const size_t off_q25 = fd_mf_align16_f(ws, n);               /* <= n+3   */
    const size_t off_ab  = fd_mf_align16_f(ws, off_q25 + 4u * n); /* <= 5n+6 */
    uint4*  Pq  = reinterpret_cast<uint4*>(ws + off_q25);
    float2* Pab = reinterpret_cast<float2*>(ws + off_ab);
    float2* Ph2 = reinterpret_cast<float2*>(ws + off_q25);       /* dead P_q25 after VAB */
    const uint32_t recip = (uint32_t)((0xFFFFFFFFULL / (uint64_t)d) + 1ULL);   /* floor(2^32/d)+1 */
    const float invn_q25_f = 1.0f / ((float)d * FD_MF_SOL_Q25);
    const float invn_q28_f = 1.0f / ((float)d * FD_MF_SOL_Q28);

    const int TJh = FD_MF_SOL_TJ;                     /* 512 */
    const int N1h = TJh + 2 * R + 1;                  /* prefix stride, <= 577 */
    const size_t sm_h1 = (size_t)4u * N1h * sizeof(uint32_t) + (size_t)4u * 8u * sizeof(uint32_t);
    const size_t sm_h2 = (size_t)2u * N1h * sizeof(int64_t)  + (size_t)2u * 8u * sizeof(int64_t);

    unsigned gxh = (unsigned)(((size_t)W + TJh - 1) / TJh);
    unsigned gyh = (unsigned)((size_t)H < 65535u ? (size_t)H : 65535u);
    if (gxh > 65535u) gxh = 65535u;
    const dim3 gh(gxh, gyh);

    const int TYv = R <= 24 ? 32 : 16;                /* both keep SMEM at 40 KiB */
    const size_t sm_vab = (size_t)(TYv + 2 * R) * 32u * sizeof(uint4);
    unsigned gxv = (unsigned)(((size_t)W + 31u) / 32u);
    unsigned gyv = (unsigned)(((size_t)H + TYv - 1) / TYv);
    unsigned gy2 = (unsigned)(((size_t)H + 31u) / 32u);
    if (gxv > 65535u) gxv = 65535u;
    if (gyv > 65535u) gyv = 65535u;
    if (gy2 > 65535u) gy2 = 65535u;
    const dim3 gvab(gxv, gyv), gv2(gxv, gy2);
    const size_t sm_v2 = (size_t)(32 + 2 * R) * 32u * sizeof(float2);   /* <= 24 KiB */

    if (cfg->choke_px == 0) {
        /* Fused sanitize+H1: never re-reads the guide RGB after this launch. */
        fd_mf_h4_sanitize_sol<<<gh, FD_MF_BLOCK, sm_h1, stream>>>(
            guide, raw, ws, Pq, W, H, R, recip, cfg->input_is_linear);
    } else {
        const int Rm = cfg->choke_px < 0 ? -cfg->choke_px : cfg->choke_px;   /* <=12 */
        const int isMin = cfg->choke_px < 0 ? 1 : 0;                         /* <0 erode=min */
        float* pbuf = ws + off_ab;                /* disjoint from Ibuf & P_q25 */
        float* mtmp = ws + off_ab + n;            /* dead before VAB writes P_ab */
        fd_mf_sanitize_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(
            guide, raw, ws, pbuf, W, H, cfg->input_is_linear);
        const size_t sm_mh = (size_t)(TJh + 2 * Rm) * sizeof(float);
        const dim3 gmh(gxh, gyh);
        fd_mf_morph_h_sol<<<gmh, FD_MF_BLOCK, sm_mh, stream>>>(pbuf, mtmp, W, H, Rm, isMin);
        const size_t sm_mv = (size_t)(32 + 2 * Rm) * 32u * sizeof(float);
        const dim3 gmv(gxv, gy2);
        fd_mf_morph_v_sol<<<gmv, FD_MF_BLOCK, sm_mv, stream>>>(mtmp, pbuf, W, H, Rm, isMin);
        fd_mf_h4_planes_sol<<<gh, FD_MF_BLOCK, sm_h1, stream>>>(ws, pbuf, Pq, W, H, R, recip);
    }

    fd_mf_vab_sol_t32<<<gvab, FD_MF_BLOCK, sm_vab, stream>>>(
        Pq, Pab, W, H, R, TYv, cfg->guided_eps, invn_q25_f);
    fd_mf_h2_sol<<<gh, FD_MF_BLOCK, sm_h2, stream>>>(Pab, Ph2, W, H, R, invn_q28_f);
    fd_mf_v2_post_sol<<<gv2, FD_MF_BLOCK, sm_v2, stream>>>(
        Ph2, ws, prot, out, W, H, R, invn_q28_f, *cfg);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_mask_feather_default_config(FditMaskFeatherConfig* out_cfg) {
    if (out_cfg == NULL) return;                    /* NULL-safe no-op */
    out_cfg->choke_px = 0;
    out_cfg->guided_radius = 12;
    out_cfg->guided_eps = 1e-3f;
    out_cfg->feather_gamma = 1.0f;
    out_cfg->noise_floor = 0.002f;
    out_cfg->ceil_snap = 0.002f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
}

FDIT_API size_t fdit_mask_feather_workspace_bytes(int32_t width, int32_t height) {
    return fd_mf_workspace_required(width, height);
}

FDIT_API int32_t fdit_mask_feather_f32(const float* d_guide_rgb_hwc,
                                       const float* d_raw_mask_hw,
                                       const float* d_protect_hw_opt,
                                       float* d_out_mask_hw,
                                       float* d_workspace_f32,
                                       size_t workspace_bytes,
                                       int32_t width,
                                       int32_t height,
                                       const FditMaskFeatherConfig* cfg,
                                       cudaStream_t stream) {
    /* -1: NULL required pointers. */
    if (d_guide_rgb_hwc == NULL || d_raw_mask_hw == NULL || d_out_mask_hw == NULL || cfg == NULL)
        return -1;

    /* -2: dims / overflow. */
    if (width <= 0 || height <= 0) return -2;
    size_t n = 0;
    if (!fd_mf_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;

    /* -2: config ranges (NaN/Inf rejected by the same tests). */
    if (!fd_mf_cfg_valid(cfg)) return -2;

    /* Exact workspace requirement (>0 since dims are valid; 0 => overflow). */
    size_t req = fd_mf_workspace_required(width, height);
    if (req == 0) return -2;

    /* -2: guide byte count must not overflow either. */
    {
        size_t gbytes = 0;
        if (!fd_mf_mul_ok(n, 3u * sizeof(float), &gbytes)) return -2;
    }

    /* -2: workspace must be present and at least the exact requirement. */
    if (d_workspace_f32 == NULL || workspace_bytes < req) return -2;

    /* Plane byte ranges for alignment + overlap checks:
     * [guide(3n), raw(n), out(n), protect?(n), workspace(req)]. */
    const void* ptrs[5]; size_t psizes[5]; int nptrs = 0;
    ptrs[nptrs] = d_guide_rgb_hwc;   psizes[nptrs++] = n * 3u * sizeof(float);
    ptrs[nptrs] = d_raw_mask_hw;     psizes[nptrs++] = n * sizeof(float);
    ptrs[nptrs] = d_out_mask_hw;     psizes[nptrs++] = n * sizeof(float);
    if (d_protect_hw_opt != NULL) { ptrs[nptrs] = d_protect_hw_opt; psizes[nptrs++] = n * sizeof(float); }
    ptrs[nptrs] = d_workspace_f32;   psizes[nptrs] = req; ++nptrs;

    for (int i = 0; i < nptrs; ++i) {
        if (((uintptr_t)ptrs[i] & (uintptr_t)3u) != 0u) return -2;   /* misaligned (<4B) */
    }

    const int ws_i = nptrs - 1;                     /* workspace entry index */
    for (int i = 0; i < nptrs - 1; ++i) {           /* inputs/out vs workspace */
        if (fd_mf_ranges_overlap(ptrs[i], psizes[i], ptrs[ws_i], psizes[ws_i])) return -2;
    }
    for (int i = 0; i < nptrs - 1; ++i) {           /* out (index 2) vs every input */
        if (i == 2) continue;
        if (fd_mf_ranges_overlap(ptrs[2], psizes[2], ptrs[i], psizes[i])) return -2;
    }

    /* Dynamic per-call env toggle: FDIT_MASK_FEATHER_LEGACY == "1" runs the
     * legacy kernel schedule verbatim (A/B testing & small/fallback cases).
     * Read on EVERY call — never cached. */
    const char* legacy_env = getenv("FDIT_MASK_FEATHER_LEGACY");
    const int legacy_run = (legacy_env != NULL && legacy_env[0] == '1' && legacy_env[1] == '\0');

    /* SoL O(1) path: guided refinement on n >= 8 pixels collapses the legacy
     * launch chain into 4 (choke==0) or 7 (with morph) static kernels sharing
     * the caller workspace through exact 16B-aligned internal plane offsets.
     * n < 8 routes to the legacy schedule (plane offsets would not fit). */
    if (!legacy_run && cfg->guided_radius > 0 && n >= 8u) {
        return fd_mf_sol_run(d_guide_rgb_hwc, d_raw_mask_hw, d_protect_hw_opt,
                             d_out_mask_hw, d_workspace_f32, n, width, height, cfg, stream);
    }

    /* Plane schedule inside the caller workspace (8 planes of n floats), with a
     * race-free read/write partition per launch:
     *   [0]=I luma            [1]=p mask          (sanitize/morph stage)
     *   H1: read {0,1} -> write {2,3,4,5} = box_h(I,p,I*p,I*p... I^2, I*p)
     *   V1a: read {2,3} -> write {6,7}   = mI,mP          ({4,5} still live)
     *   V1b: read {4,5} -> write {2,3}   = mII,mIP        (mI,mP now in {6,7})
     *   ab: read {6,7,2,3} -> write {4,5} = a,b           (means all dead after)
     *   H2: read {4,5} -> write {6,7}   = h_a,h_b         (old mI,mP dead)
     *   V2: read {6,7} -> write {2,3}   = mean_a,mean_b   (h_a,h_b dead)
     *   post: read {0},{2},{3},prot? -> out.  Morph scratch uses {6,7}. */
    float* ws      = d_workspace_f32;
    float* Ibuf    = ws;             float* pbuf     = ws + n;
    float* P2      = ws + 2 * n;     float* P3       = ws + 3 * n;
    float* P4      = ws + 4 * n;     float* P5       = ws + 5 * n;
    float* P6      = ws + 6 * n;     float* P7       = ws + 7 * n;

    const int guided = cfg->guided_radius > 0 ? 1 : 0;

    fd_mf_sanitize_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(
        d_guide_rgb_hwc, d_raw_mask_hw, Ibuf, pbuf, width, height, cfg->input_is_linear);

    if (cfg->choke_px != 0) {
        int R = cfg->choke_px < 0 ? -cfg->choke_px : cfg->choke_px;   /* <=12 validated */
        int isMin = cfg->choke_px < 0 ? 1 : 0;                        /* <0 erode=min */
        fd_mf_morph_h_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(pbuf, P6, width, height, R, isMin);
        fd_mf_morph_v_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(P6, pbuf, width, height, R, isMin);
    }

    if (guided) {
        int R = cfg->guided_radius;   /* <=32 validated */
        /* int64-safe tile counts (width/height near INT32_MAX cannot overflow
         * the size_t numerator); grid dims capped at 65535 — the kernels' tile
         * stride loops cover the remainder. */
        unsigned gxh = (unsigned)(((size_t)width + FD_MF_TILE_H - 1) / FD_MF_TILE_H);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        unsigned gxv = (unsigned)(((size_t)width + FD_MF_TILE_X - 1) / FD_MF_TILE_X);
        unsigned gyv = (unsigned)(((size_t)height + FD_MF_TILE_Y - 1) / FD_MF_TILE_Y);
        if (gxh > 65535u) gxh = 65535u;
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const size_t sm_h = (size_t)2 * ((size_t)FD_MF_TILE_H + 2u * (size_t)R) * sizeof(float);
        const size_t sm_v = (size_t)2 * ((size_t)FD_MF_TILE_Y + 2u * (size_t)R)
                                * (size_t)FD_MF_TILE_X * sizeof(float);
        const dim3 gh(gxh, gyh), gv(gxv, gyv);
        /* H1: horizontal boxes of I, p, I*I, I*p. */
        fd_mf_box_h4_kernel<<<gh, FD_MF_BLOCK, sm_h, stream>>>(Ibuf, pbuf, P2, P3, P4, P5, width, height, R);
        /* V1a: vertical boxes of hI,hP -> mI,mP. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P2, P3, P6, P7, width, height, R);
        /* V1b: vertical boxes of hII,hIP -> mII,mIP. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P4, P5, P2, P3, width, height, R);
        /* a,b pointwise from the four means. */
        fd_mf_ab_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(P6, P7, P2, P3, P4, P5, width, height, cfg->guided_eps);
        /* H2: horizontal boxes of a,b -> h_a,h_b. */
        fd_mf_box_h2_kernel<<<gh, FD_MF_BLOCK, sm_h, stream>>>(P4, P5, P6, P7, width, height, R);
        /* V2: vertical boxes of h_a,h_b -> mean_a,mean_b. */
        fd_mf_box_v2_kernel<<<gv, FD_MF_BLOCK, sm_v, stream>>>(P6, P7, P2, P3, width, height, R);
    }

    fd_mf_post_kernel<<<fd_mf_grid_for(n), FD_MF_BLOCK, 0, stream>>>(
        Ibuf, pbuf, guided ? P2 : NULL, guided ? P3 : NULL,
        d_protect_hw_opt, d_out_mask_hw, width, height, *cfg, guided);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
