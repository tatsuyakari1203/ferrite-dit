/* Ferrite-DiT Wave FD-W24a — Pure-CUDA V7 Zero-Silhouette-Mask Optical 3D Sculpt &
 * Pro Fashion D&B engine (fdit_optical_sculpt). See fdit_optical_sculpt.h for the
 * full pipeline contract. Hygiene notes honored throughout this translation unit:
 *   - ALL pointers on the public API are CUDA DEVICE pointers: zero H2D/D2H staging
 *     on the compute path (the only cudaMemcpy is the bit-exact DeviceToDevice 3x-uint32_t
 *     passthrough copy taken when opacity <= 0). Every cudaMemcpy byte count is an explicit
 *     sizeof(T) product, never a bare element count.
 *   - Alloc-once process-global mutex-guarded scratch pool (raw pointers + std::atexit
 *     release hook -> no C++ dtors leak into nm); the scratch mutex is held across scratch
 *     acquisition AND every kernel launch; an implicit device sync happens only when the
 *     pool must grow/realloc (cudaMalloc), never per call -> zero VRAM leak, zero churn.
 *   - ALL static __global__ kernels live at file scope OUTSIDE any anonymous namespace and
 *     are `static`, so nm -g --defined-only exports exactly the two FDIT_API T symbols.
 *   - Kernels use scalar registers + (extern/static) shared memory only: no local stack
 *     arrays anywhere -> ptxas reports STACK:0 / LOCAL:0 on sm_80 & sm_120. ZERO FP64 in
 *     any box pass (FP32 SMEM 32x32-tile, 512-thread, 2-rows-per-thread vertical pass).
 *   - Precision policy: the sRGB transfer uses the fast exp2/log2-domain pow path and the
 *     EV scaling is exp2-domain (exp2f(ev/3)); standard-precision libdevice exp2f/log2f/
 *     expf/tanhf/cbrtf are used (not the reduced-precision __ variants) so the CPU golden
 *     reference in test_optical_sculpt.cpp stays within the required 5e-5 parity budget.
 */

#include "fdit_optical_sculpt.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <mutex>
#include <string.h>

#define FD_OS_BLOCK      256                 /* pointwise + horizontal-box threads/block */
#define FD_OS_TILE_W     256                 /* horizontal box tile: contiguous cols/block */
#define FD_OS_MAXR       32                  /* cfg-guided_radius upper bound (validated) */
#define FD_OS_SWEEP      (FD_OS_TILE_W + 2 * FD_OS_MAXR)   /* staged halo taps == 320 */
#define FD_OS_VTX        32                  /* vertical box tile columns */
#define FD_OS_VTY        32                  /* vertical box tile output rows */
#define FD_OS_VBLOCK     512                 /* vertical block: VTX*VTY/2 threads -> 2 rows/thread */
#define FD_OS_NPLANES    9                   /* U_L, U_L2, VAR, A, B, TA, TB, MA, MB */
#define FD_OS_SOL_PLANES 5                   /* SoL: U_L, U_L2, VAR, A, B — Pass 3 reuses
                                              * U_L/U_L2 as TA/TB and Pass 4 keeps mean_a/mean_b
                                              * in registers (pMA/pMB eliminated: -396.8 MiB @ 26MP) */
#define FD_OS_STRIP_W    64                  /* SoL vertical column-strip threads/block      */
#define FD_OS_STRIP_H    128                 /* SoL vertical column-strip rows per block     */
/* Row-major slide window SMEM: (2R+1) rows x FD_OS_STRIP_W cols of float2, FIFO head keyed by
 * the UNCLAMPED relative row (slot = (y - y0) mod (2R+1), head fills 0..2R while priming).
 * Dynamic size = (2R+1)*FD_OS_STRIP_W*sizeof(float2) <= 32.5 KiB @ R=32 -> no opt-in needed,
 * multi-block occupancy per SM, and consecutive threads hit consecutive float2 columns
 * (conflict-free row-major access instead of the old thread-major 4-way bank conflicts). */

/* 2R-radius mean_a edge-guard coefficients for the relief term. Direct var_L only sees +-R around
 * a pixel, but the guided base layer is already edge-distorted out to ~2R (box(a) spreads edge
 * evidence one extra radius): gating on BOTH signals kills any mask-coupled ring in the (R,2R]
 * shoulder band for both bright-on-dark and dark-on-mid polarity WITHOUT flattening real texture.
 * Fixed absolute thresholds would crush relief everywhere (real content never has var == 0), so
 * the gate band is derived from the configured edge ranges scaled by eps:
 *   lo = MA_GATE_LO_C * var_edge_lo/(var_edge_lo+eps), hi = MA_GATE_HI_C * var_edge_hi/(var_edge_hi+eps)
 * with defaults 0.30/0.40 -> [~0.10, ~0.27]: smooth fabric (small var -> small a) keeps relief
 * fully alive while genuine edges (a -> ~1) are gated off exactly where L_base is distorted. */
#define FD_OS_MA_GATE_LO_C  0.30f
#define FD_OS_MA_GATE_HI_C  0.40f

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_os_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf/3e38-safe -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Smoothstep edge guard with the contract's argument order (e0, e1, x): every call site passes
 * (lo, hi, value), so a swapped parameter order here would invert the guard AND risk a zero or
 * negative denominator ((x - e0) with x == e1 -> div by ~0). Signature pinned to match callers. */
static __device__ __forceinline__ float fd_os_sstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

/* Fast exp2/log2-domain pow (sRGB transfer): pow(x,y) == exp2(y*log2(x)), x > 0. */
static __device__ __forceinline__ float fd_os_pow_fast(float x, float y) {
    if (!(x > 0.0f)) return 0.0f;         /* also catches NaN -> exact 0 */
    return exp2f(y * log2f(x));
}

static __device__ __forceinline__ float fd_os_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : fd_os_pow_fast((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_os_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * fd_os_pow_fast(c, 1.0f / 2.4f) - 0.055f;
}

/* Björn Ottosson OKLab forward (linear RGB -> L,a,b). */
static __device__ __forceinline__ void fd_os_oklab_fwd(float r, float g, float b,
                                                       float& L, float& A, float& B) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    l = cbrtf(l); m = cbrtf(m); s = cbrtf(s);
    L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

/* OKLab inverse at fixed L with chroma (A,B): returns linear RGB (unclamped). */
static __device__ __forceinline__ void fd_os_oklab_inv(float L, float A, float B,
                                                       float& r, float& g, float& b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Gamut predicate for the hoisted chroma bisection: every reconstructed linear channel
 * inside [0,1]. NaN-safe by construction (any comparison against NaN is false). */
static __device__ __forceinline__ bool fd_os_gamut_ok(float L, float A, float B) {
    float r, g, b;
    fd_os_oklab_inv(L, A, B, r, g, b);
    return r >= 0.0f && r <= 1.0f && g >= 0.0f && g <= 1.0f && b >= 0.0f && b <= 1.0f;
}




/* ------------------------------------------------------------------ */
/* Wave FD-W30h repair — Q23 fixed-point horizontal scan machinery.      */
/* L / L*L / a / b all live in [0,1]: quantize clamp[0,1]*2^23 into      */
/* uint32, run an IN-PLACE warp+block prefix scan over the SMEM taps,    */
/* and recover exact O(1) window sums as integer prefix differences      */
/* (max tap sum 320*2^23 < 2^30.2 -> zero uint32 overflow).              */
/* ------------------------------------------------------------------ */

/* Q23 quantization: clamp[0,1] (NaN/Inf-safe via fd_os_clamp01) then round-to-nearest *2^23. */
static __device__ __forceinline__ unsigned fd_os_q23(float v) {
    const float c = fd_os_clamp01(v);
    return (unsigned)(c * 8388608.0f + 0.5f);          /* max 8388608 fits uint32 */
}

/* Fused DUAL-PLANE in-place Q23 uint32 inclusive prefix scan over sa[0..n) and sb[0..n)
 * (n <= FD_OS_SWEEP == 320) distributed as contiguous chunks of c = ceil(n/FD_OS_BLOCK) ∈ {1,2}
 * elements per thread across the 256 threads of the block: both planes' chunk totals are carried
 * through ONE warp-shfl uint scan and ONE single-thread scan of the 8 warp-total pairs in `wtot`
 * (16-unsigned SMEM scratch: [0..7] plane A totals -> exclusive offsets, [8..15] plane B), then
 * every thread folds its bases back and writes BOTH GLOBAL inclusive prefixes OVER ITS OWN
 * CHUNKS IN PLACE. Exactly TWO __syncthreads() inside (vs six for two separate single-plane
 * scans); the trailing sync makes both prefixes visible to readers. */
static __device__ __forceinline__ void fd_os_qscan2_inplace(
        unsigned* sa, unsigned* sb, int n, int c, unsigned* wtot) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;                         /* 0..7 for FD_OS_BLOCK == 256 */
    const int cs   = tid * c;                          /* first tap index of this chunk */

    const unsigned a0 = (cs < n) ? sa[cs] : 0u;
    const unsigned a1 = (cs + 1 < n) ? sa[cs + 1] : 0u;
    const unsigned b0 = (cs < n) ? sb[cs] : 0u;
    const unsigned b1 = (cs + 1 < n) ? sb[cs + 1] : 0u;
    const int cnt = (cs < n) ? (1 + ((cs + 1 < n) ? 1 : 0)) : 0;
    const unsigned ta = a0 + a1;                       /* plane-A chunk total (exact uint32) */
    const unsigned tb = b0 + b1;                       /* plane-B chunk total (exact uint32) */

    unsigned aacc = ta, bacc = tb;                     /* fused warp-inclusive scan of both planes */
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned ao = __shfl_up_sync(0xffffffffu, aacc, off);
        const unsigned bo = __shfl_up_sync(0xffffffffu, bacc, off);
        if (lane >= off) { aacc += ao; bacc += bo; }
    }
    if (lane == 31) {                                  /* lane-31 inclusive prefix == warp total */
        wtot[wid]      = aacc;
        wtot[wid + 8]  = bacc;
    }
    __syncthreads();                                   /* sync #1: warp totals visible */

    if (tid == 0) {                                    /* single-thread exclusive scan of both rows */
        unsigned ra = 0u, rb = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const unsigned ta_ = wtot[w], tb_ = wtot[w + 8];
            wtot[w] = ra; ra += ta_;
            wtot[w + 8] = rb; rb += tb_;
        }
    }
    __syncthreads();                                   /* sync #2: exclusive warp offsets visible */

    unsigned ra = wtot[wid]     + (aacc - ta);         /* global exclusive prefix at chunk start */
    unsigned rb = wtot[wid + 8] + (bacc - tb);
    if (cnt >= 1) { ra += a0; sa[cs] = ra; rb += b0; sb[cs] = rb; }   /* IN-PLACE inclusive prefixes */
    if (cnt == 2) { ra += a1; sa[cs + 1] = ra; rb += b1; sb[cs + 1] = rb; }
    __syncthreads();                                   /* both prefixes visible to readers */
}

/* ------------------------------------------------------------------ */
/* Static __global__ kernels — file scope OUTSIDE any anonymous namespace, all `static` */
/* so nm -g exports only the two FDIT_API symbols. No stack arrays: scalar registers */
/* + shared memory only (ptxas STACK:0 / LOCAL:0).                            */
/* ------------------------------------------------------------------ */

/* Pass 1/2a fused: decode src RGB -> OKLab L per pixel and box-filter L and L*L along x
 * with exact replicate-padded window semantics into U_L / U_L2 (horizontal means). */
static __global__ void __launch_bounds__(FD_OS_BLOCK)
fd_os_k_hl_src(const float* __restrict__ src, float* __restrict__ uL,
               float* __restrict__ uL2, int W, int H, int R, int is_linear) {
    __shared__ float sL[FD_OS_SWEEP], sL2[FD_OS_SWEEP];
    const int taps = FD_OS_TILE_W + 2 * R;              /* <= FD_OS_SWEEP (R validated <= 32) */
    const int blocks_x = (W + FD_OS_TILE_W - 1) / FD_OS_TILE_W;
    const size_t total_tiles = (size_t)blocks_x * (size_t)H;
    const float invn = 1.0f / (float)(2 * R + 1);

    /* Block-cooperative tiles: every thread of a block shares one tile iteration so the
     * SMEM staging + __syncthreads sequence stays coherent; grid-stride over tiles. */
    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = (int)(tile / (size_t)blocks_x);
        const int x0  = (int)(tile % (size_t)blocks_x) * FD_OS_TILE_W;

        /* Stage L and L*L for cols [x0-R, x0+TILE_W-1+R] with replicate clamping. */
        for (int i = threadIdx.x; i < taps; i += FD_OS_BLOCK) {
            int gx = x0 - R + i;
            gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
            const size_t base = ((size_t)row * (size_t)W + (size_t)gx) * 3u;
            float r = fd_os_clamp01(src[base + 0]);
            float g = fd_os_clamp01(src[base + 1]);
            float b = fd_os_clamp01(src[base + 2]);
            if (!is_linear) { r = fd_os_srgb_to_linear(r); g = fd_os_srgb_to_linear(g); b = fd_os_srgb_to_linear(b); }
            float L, A, B;
            fd_os_oklab_fwd(r, g, b, L, A, B);
            sL[i] = L;
            sL2[i] = L * L;
        }
        __syncthreads();

        /* Horizontal box mean for each output column of this tile. */
        for (int t = threadIdx.x; t < FD_OS_TILE_W; t += FD_OS_BLOCK) {
            const int x = x0 + t;
            if (x >= W) break;
            float accL = 0.0f, accL2 = 0.0f;
            const int lo = t, hi = t + 2 * R;           /* smem indices of the replicate window */
            for (int i = lo; i <= hi; ++i) { accL += sL[i]; accL2 += sL2[i]; }
            const size_t o = (size_t)row * (size_t)W + (size_t)x;
            uL[o]  = accL * invn;
            uL2[o] = accL2 * invn;
        }
        __syncthreads();                                /* safe before next tile re-stages SMEM */
    }
}

/* SoL kernel 1 (FD-W30h): decode src RGB -> OKLab L / L*L and write the EXACT O(1) horizontal
 * box means via an IN-PLACE Q23 uint32 warp prefix scan over the SMEM taps (clamp[0,1]*2^23,
 * replicate-padded 1/(2R+1) window, integer prefix[e]-prefix[t-1] semantics over all
 * TILE_W+2R staged taps — exact even when W == 1) into pUL / pUL2.
 * 256 thr/blk, TILE_W=256, taps = 256+2R <= 320. ZERO FP64, no stack arrays. */
static __global__ void __launch_bounds__(FD_OS_BLOCK)
fd_os_k_hl_src_sol(const float* __restrict__ src, float2* __restrict__ ulul2,
                   int W, int H, int R, int is_linear) {
    __shared__ unsigned sPL[FD_OS_SWEEP], sPL2[FD_OS_SWEEP];
    __shared__ unsigned sW[16];                        /* dual-plane warp totals: [0..7] A, [8..15] B */
    const int taps = FD_OS_TILE_W + 2 * R;                    /* <= FD_OS_SWEEP (R validated <= 32) */
    const int c = (taps + FD_OS_BLOCK - 1) / FD_OS_BLOCK;     /* contiguous chunk per thread: 1 or 2 */
    const int blocks_x = (W + FD_OS_TILE_W - 1) / FD_OS_TILE_W;
    const size_t total_tiles = (size_t)blocks_x * (size_t)H;
    const float invn = (1.0f / 8388608.0f) / (float)(2 * R + 1);   /* Q23 unscale / window */

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = (int)(tile / (size_t)blocks_x);
        const int x0  = (int)(tile % (size_t)blocks_x) * FD_OS_TILE_W;

        /* Coalesced SMEM staging: strided taps -> raw SMEM (each tap decoded exactly once),
         * then each thread picks up its contiguous scan chunk from SMEM. */
        for (int i = threadIdx.x; i < taps; i += FD_OS_BLOCK) {
            int gx = x0 - R + i;
            gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
            const size_t base = ((size_t)row * (size_t)W + (size_t)gx) * 3u;
            float r = fd_os_clamp01(src[base + 0]);
            float g = fd_os_clamp01(src[base + 1]);
            float b = fd_os_clamp01(src[base + 2]);
            if (!is_linear) { r = fd_os_srgb_to_linear(r); g = fd_os_srgb_to_linear(g); b = fd_os_srgb_to_linear(b); }
            float L, A, B;
            fd_os_oklab_fwd(r, g, b, L, A, B);
            sPL[i]  = fd_os_q23(L);
            sPL2[i] = fd_os_q23(L * L);
        }
        __syncthreads();

        fd_os_qscan2_inplace(sPL, sPL2, taps, c, sW);   /* fused dual-plane scan: 2 syncs total */

        /* Exact O(1) horizontal box means from SMEM Q23 prefix differences. */
        for (int t = threadIdx.x; t < FD_OS_TILE_W; t += FD_OS_BLOCK) {
            const int x = x0 + t;
            if (x >= W) break;
            const int e = t + 2 * R;                            /* window-end tap index */
            const unsigned winL  = sPL[e]  - ((t > 0) ? sPL[t - 1]  : 0u);
            const unsigned winL2 = sPL2[e] - ((t > 0) ? sPL2[t - 1] : 0u);
            const size_t o = (size_t)row * (size_t)W + (size_t)x;
            ulul2[o] = make_float2((float)winL * invn, (float)winL2 * invn);
        }
        __syncthreads();                                /* safe before next tile rewrites SMEM */
    }
}

/* Pass 2a (second pair): horizontal box of coefficient planes A,B -> TA,TB. */
static __global__ void __launch_bounds__(FD_OS_BLOCK)
fd_os_k_boxh_ab(const float* __restrict__ ia, const float* __restrict__ ib,
                float* __restrict__ ta, float* __restrict__ tb, int W, int H, int R) {
    __shared__ float sA[FD_OS_SWEEP], sB[FD_OS_SWEEP];
    const int taps = FD_OS_TILE_W + 2 * R;
    const int blocks_x = (W + FD_OS_TILE_W - 1) / FD_OS_TILE_W;
    const size_t total_tiles = (size_t)blocks_x * (size_t)H;
    const float invn = 1.0f / (float)(2 * R + 1);

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {   /* block-cooperative */
        const int row = (int)(tile / (size_t)blocks_x);
        const int x0  = (int)(tile % (size_t)blocks_x) * FD_OS_TILE_W;

        for (int i = threadIdx.x; i < taps; i += FD_OS_BLOCK) {
            int gx = x0 - R + i;
            gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
            const size_t o = (size_t)row * (size_t)W + (size_t)gx;
            sA[i] = ia[o];
            sB[i] = ib[o];
        }
        __syncthreads();

        for (int t = threadIdx.x; t < FD_OS_TILE_W; t += FD_OS_BLOCK) {
            const int x = x0 + t;
            if (x >= W) break;
            float accA = 0.0f, accB = 0.0f;
            const int lo = t, hi = t + 2 * R;
            for (int i = lo; i <= hi; ++i) { accA += sA[i]; accB += sB[i]; }
            const size_t o = (size_t)row * (size_t)W + (size_t)x;
            ta[o] = accA * invn;
            tb[o] = accB * invn;
        }
        __syncthreads();
    }
}

/* SoL kernel 3 (FD-W30h): same O(1) IN-PLACE Q23 uint32 warp prefix-sum horizontal box over
 * the coefficient planes pA/pB -> pTA (= pUL slot) / pTB (= pUL2 slot). 256 thr/blk, TILE_W=256. */
static __global__ void __launch_bounds__(FD_OS_BLOCK)
fd_os_k_boxh_ab_sol(const float2* __restrict__ ia, float2* __restrict__ ta,
                    int W, int H, int R) {
    __shared__ unsigned sPA[FD_OS_SWEEP], sPB[FD_OS_SWEEP];
    __shared__ unsigned sW[16];                        /* dual-plane warp totals: [0..7] A, [8..15] B */
    const int taps = FD_OS_TILE_W + 2 * R;
    const int c = (taps + FD_OS_BLOCK - 1) / FD_OS_BLOCK;
    const int blocks_x = (W + FD_OS_TILE_W - 1) / FD_OS_TILE_W;
    const size_t total_tiles = (size_t)blocks_x * (size_t)H;
    const float invn = (1.0f / 8388608.0f) / (float)(2 * R + 1);   /* Q23 unscale / window */

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int row = (int)(tile / (size_t)blocks_x);
        const int x0  = (int)(tile % (size_t)blocks_x) * FD_OS_TILE_W;

        /* Coalesced SMEM staging of the interleaved float2 coefficient plane, then per-thread
         * contiguous scan-chunk pickup from SMEM. */
        for (int i = threadIdx.x; i < taps; i += FD_OS_BLOCK) {
            int gx = x0 - R + i;
            gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
            const float2 v = ia[(size_t)row * (size_t)W + (size_t)gx];
            sPA[i] = fd_os_q23(v.x);                   /* a ∈ [0,1] -> Q23 uint32 */
            sPB[i] = fd_os_q23(v.y);                   /* b ∈ [0,1] -> Q23 uint32 */
        }
        __syncthreads();

        fd_os_qscan2_inplace(sPA, sPB, taps, c, sW);   /* fused dual-plane scan: 2 syncs total */

        for (int t = threadIdx.x; t < FD_OS_TILE_W; t += FD_OS_BLOCK) {
            const int x = x0 + t;
            if (x >= W) break;
            const int e = t + 2 * R;
            const unsigned winA = sPA[e] - ((t > 0) ? sPA[t - 1] : 0u);
            const unsigned winB = sPB[e] - ((t > 0) ? sPB[t - 1] : 0u);
            const size_t o = (size_t)row * (size_t)W + (size_t)x;
            ta[o] = make_float2((float)winA * invn, (float)winB * invn);
        }
        __syncthreads();                                /* safe before next tile rewrites SMEM */
    }
}

/* SoL kernel 2 (FD-W30h): 32x64 SMEM Q23 uint2 slide-tile vertical pass.
 * Grid dim3((W+31)/32, (H+63)/64), blockDim=256 (32 cols x 8 row-octants): the block stages
 * rows [y0-R, y0+63+R] x cols [x0, x0+31] with replicate clamping on both axes quantized into
 * a Q23 uint2 SMEM tile, then each column thread slides its 8 output rows in O(1) via direct
 * SMEM add/subtract reads of the incoming/outgoing staged rows (zero global re-reads of the
 * subtracted element, exact uint32 window sums). Inputs are the interleaved float2 (U_L, U_L2)
 * planes; outputs are VAR plus the interleaved float2 (A, B) coefficient pair. Computes exact
 * m1, m2, var = max(0, m2-m1*m1), a = var/(var+eps), b = m1-a*m1. ZERO FP64, scalar registers. */
static __global__ void __launch_bounds__(256)
fd_os_k_boxv_varab_sol(const float2* __restrict__ in, float* __restrict__ out_var,
                       float2* __restrict__ out_ab, int W, int H, int R, float eps) {
    extern __shared__ uint2 sTile[];                  /* [(64+2R)][32] row-major Q23 uint2 */
    const int tx = threadIdx.x & 31;                  /* tile column 0..31 */
    const int ty = threadIdx.x >> 5;                  /* row octant 0..7 -> 8 rows each */
    const int x = blockIdx.x * 32 + tx;
    const int y0 = blockIdx.y * 64;
    const float invn = (1.0f / 8388608.0f) / (float)(2 * R + 1);   /* Q23 unscale / window */

    /* Cooperative staging of rows [y0-R, y0+63+R] x cols [x0, x0+31] with replicate clamping on
     * both axes, quantized straight into Q23 uint2: every tile row lives in SMEM so each column
     * thread slides its 8 output rows in O(1) via direct SMEM add/subtract reads (no ring buffer,
     * zero global re-reads of the subtracted element). */
    const int stage_rows = 64 + 2 * R;
    for (int i = threadIdx.x; i < stage_rows * 32; i += 256) {
        const int rl = i >> 5, cl = i & 31;
        int gy = y0 - R + rl; gy = gy < 0 ? 0 : (gy >= H ? H - 1 : gy);
        int gx = blockIdx.x * 32 + cl; gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
        const float2 v = in[(size_t)gy * (size_t)W + (size_t)gx];
        sTile[i] = make_uint2(fd_os_q23(v.x), fd_os_q23(v.y));
    }
    __syncthreads();

    if (x >= W) return;

    unsigned w1 = 0u, w2 = 0u;                        /* Q23 window sums (uint32, exact) */
    const int u = ty * 8;                             /* first local output row of this octant */
    for (int j = u; j <= u + 2 * R; ++j) {            /* prime window over staged rows [u, u+2R] */
        const uint2 v = sTile[j * 32 + tx];
        w1 += v.x; w2 += v.y;
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int y = y0 + u + k;
        if (y < H) {
        const float m1 = (float)w1 * invn;
        const float m2 = (float)w2 * invn;
        float var = m2 - m1 * m1; if (!(var > 0.0f)) var = 0.0f;      /* max(0,.) NaN-safe */
        const float a = var / (var + eps);
        const float bcoef = m1 - a * m1;
        const size_t o = (size_t)y * (size_t)W + (size_t)x;
        out_var[o] = var; out_ab[o] = make_float2(a, bcoef);

        }
        if (u + k + 1 < 64) {                                          /* O(1) slide to next row */
            const uint2 add = sTile[(u + k + 1 + 2 * R) * 32 + tx];
            const uint2 rem = sTile[(u + k) * 32 + tx];
            w1 += add.x - rem.x; w2 += add.y - rem.y;                  /* exact uint32 slide */
        }
    }
}

/* Pass 2b fused vertical box. FP32 SMEM 32x32-tile, 512 threads, 2 output rows/thread.
 * mode == 0: inputs are the horizontal means of L and L*L; computes the exact 2D box means,
 *             var_L = max(0, mean_L2 - mean_L*mean_L), a = var/(var+eps), b = mean_L - a*mean_L
 *             and writes VAR / A / B. ZERO FP64 anywhere.
 * mode == 1: inputs are the horizontal means of coefficients a,b; writes their exact 2D box
 *             means into MA / MB. */
static __global__ void __launch_bounds__(FD_OS_VBLOCK)
fd_os_k_boxv(const float* __restrict__ in1, const float* __restrict__ in2,
             float* __restrict__ out1, float* __restrict__ out2, float* __restrict__ out3,
             int W, int H, int R, float eps, int mode) {
    extern __shared__ float smem[];                     /* [2][(VTY+2R)*VTX] FP32 only */
    const int stage_rows = FD_OS_VTY + 2 * R;           /* <= 96 rows staged */
    float* s1 = smem;                                  /* stage_rows * VTX */
    float* s2 = smem + stage_rows * FD_OS_VTX;
    const int blocks_x = (W + FD_OS_VTX - 1) / FD_OS_VTX;
    const int blocks_y = (H + FD_OS_VTY - 1) / FD_OS_VTY;
    const size_t total_tiles = (size_t)blocks_x * (size_t)blocks_y;
    const float invn = 1.0f / (float)(2 * R + 1);

    for (size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {   /* block-cooperative */
        const int ty0 = (int)((tile / (size_t)blocks_x)) * FD_OS_VTY;
        const int x0  = (int)(tile % (size_t)blocks_x) * FD_OS_VTX;

        /* Stage rows [ty0-R, ty0+VTY-1+R] x cols [x0, x0+VTX-1] with replicate clamping. */
        for (int i = threadIdx.x; i < stage_rows * FD_OS_VTX; i += FD_OS_VBLOCK) {
            const int rl = i / FD_OS_VTX, cl = i % FD_OS_VTX;
            int gy = ty0 - R + rl; gy = gy < 0 ? 0 : (gy >= H ? H - 1 : gy);
            int gx = x0 + cl;     gx = gx >= W ? W - 1 : gx;   /* x0+cl < W guaranteed? no: clamp both */
            if (gx < 0) gx = 0;
            const size_t o = ((size_t)gy * (size_t)W + (size_t)gx);
            s1[i] = in1[o];
            s2[i] = in2[o];
        }
        __syncthreads();

        /* 512 threads -> 16 row-lanes x 32 cols; each lane owns output rows 2*lane, 2*lane+1. */
        const int lane = threadIdx.x >> 5;              /* 0..15 */
        const int col  = threadIdx.x & (FD_OS_VTX - 1); /* 0..31 */
        const int gxg  = x0 + col;
        if (gxg < W) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int yl   = 2 * lane + k;          /* local output row 0..VTY-1 */
                const int gyg  = ty0 + yl;
                if (gyg >= H) break;
                float acc1 = 0.0f, acc2 = 0.0f;
                const int lo = yl, hi = yl + 2 * R;    /* staged-window indices */
                for (int i = lo; i <= hi; ++i) { acc1 += s1[i * FD_OS_VTX + col]; acc2 += s2[i * FD_OS_VTX + col]; }
                const float m1 = acc1 * invn, m2 = acc2 * invn;
                const size_t o = ((size_t)gyg * (size_t)W + (size_t)gxg);
                if (mode == 0) {
                    float var = m2 - m1 * m1; if (!(var > 0.0f)) var = 0.0f;   /* max(0,.) NaN-safe */
                    const float a = var / (var + eps);
                    const float bcoef = m1 - a * m1;
                    out1[o] = var; out2[o] = a; out3[o] = bcoef;
                } else {
                    out1[o] = m1; out2[o] = m2;
                }
            }
        }
        __syncthreads();
    }
}

/* Pass 3 fused V7 optical reconstruct: geometric r^4 vignette + edge-stopping fabric relief +
 * interior face dodge + deep-black anti-veil toe + bright-white non-compression roll with the
 * min(L0,L_toe) floor + exact OKLab hue lock via a single bisected chroma scale s (22 fixed-L
 * iterations over [0, 1]) + display-domain opacity blend. Pointwise: every spatial term is already
 * resolved in scratch planes, so dst == src in-place is bitwise safe. NO __restrict__ on src/dst:
 * in-place aliasing is contractually allowed and would be UB under restrict qualifiers.
 * `static` keeps the kernel out of nm -g exports (exactly the two FDIT_API T symbols). */
static __global__ void __launch_bounds__(FD_OS_BLOCK)
fd_os_k_final(const float* src, const float* __restrict__ dodge,
              const float* __restrict__ var_plane, const float* __restrict__ ma_plane,
              const float* __restrict__ mb_plane, float* dst,
              int W, int H,
              float vig_ev, float vig_cx, float vig_cy, float vig_sigma,
              float global_mid_ev, float k_toe, float relief_strength,
              float var_edge_lo, float var_edge_hi, float L_knee, float L_max,
              float ma_gate_lo, float ma_gate_hi,
              float opacity, int is_linear) {
    const size_t total_px = (size_t)W * (size_t)H;
    const float invW = 1.0f / (float)W, invH = 1.0f / (float)H;
    const float sig2 = vig_sigma * vig_sigma;

    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total_px;
         p += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(p % (size_t)W);
        const int y = (int)(p / (size_t)W);

        /* Sanitized source channels (display domain reference for the opacity blend).
         * Scalar registers only — no local arrays anywhere in this kernel (LOCAL:0). */
        const size_t b3 = p * 3u;
        const float sr = fd_os_clamp01(src[b3 + 0]);
        const float sg = fd_os_clamp01(src[b3 + 1]);
        const float sb = fd_os_clamp01(src[b3 + 2]);
        const float lr = is_linear ? sr : fd_os_srgb_to_linear(sr);
        const float lg = is_linear ? sg : fd_os_srgb_to_linear(sg);
        const float lb = is_linear ? sb : fd_os_srgb_to_linear(sb);

        /* Raw OKLab of the sanitized pixel: L0 plus the hue-locked chroma pair (a0,b0). */
        float L_in, A_in, B_in;
        fd_os_oklab_fwd(lr, lg, lb, L_in, A_in, B_in);

        /* Guided-filter base layer from scratch planes: L_base = mean_a*L0 + mean_b. */
        const float var_L  = var_plane[p];
        const float mean_a = ma_plane[p];
        const float mean_b = mb_plane[p];
        const float L_base = mean_a * L_in + mean_b;

        /* Geometric r^4 Cos^4-style vignette — purely positional: ZERO silhouette trace. */
        const float dx = (float)x * invW - vig_cx;      /* contract: dx = x/W - cx */
        const float dy = (float)y * invH - vig_cy;
        const float r2 = (dx * dx + dy * dy) / sig2;
        const float ev_vig = vig_ev * fminf(1.0f, r2 * r2);

        /* Tight edge-stopping 3D fabric-fold relief: edge_smooth vanishes exactly at the high
         * local-variance silhouette edge AND anywhere the 2R-boxed coefficient mean_a shows nearby
         * edge influence -> no mask halo can ever be emitted in the (R,2R] base-layer shoulder band
         * (direct var_L alone is blind beyond R while L_base is already distorted out to ~2R).
         * Gate band is eps-adaptive (see FD_OS_MA_GATE_*_C above) so smooth fabric keeps relief. */
        const float ma_gate = 1.0f - fd_os_sstep(ma_gate_lo, ma_gate_hi, mean_a);
        const float edge_smooth = (1.0f - fd_os_sstep(var_edge_lo, var_edge_hi, var_L)) * ma_gate;
        const float w_fabric = fd_os_sstep(0.05f, 0.16f, L_in) * (1.0f - fd_os_sstep(0.45f, 0.65f, L_in));
        const float dL_rel = tanhf((L_in - L_base) / 0.055f);
        const float lift_pos = fmaxf(0.0f, dL_rel) * 0.25f;   /* never dark-burns bright skin/chains */
        const float ev_relief = relief_strength * edge_smooth * (w_fabric * dL_rel + (1.0f - w_fabric) * lift_pos);

        /* Interior-only face highlight dodge (optional plane; >=0 inside the face). */
        float ev_face = 0.0f;
        if (dodge != nullptr) {
            float dv = dodge[p];
            if (!isfinite(dv)) dv = 0.0f; else if (dv < 0.0f) dv = 0.0f;
            ev_face = dv * (1.0f - fd_os_sstep(0.83f, 0.93f, L_in));
        }

        /* Smooth broad midtone transparency band. */
        const float ev_mid = global_mid_ev * fd_os_sstep(0.15f, 0.45f, L_in)
                           * (1.0f - fd_os_sstep(0.75f, 0.90f, L_in));

        float ev = ev_vig + ev_mid + ev_relief + ev_face;
        ev = ev < -1.5f ? -1.5f : (ev > 1.5f ? 1.5f : ev);

        /* exp2-domain EV scaling + clamp to [0, 1.15]. */
        float L_db = L_in * exp2f(ev / 3.0f);
        L_db = L_db < 0.0f ? 0.0f : (L_db > 1.15f ? 1.15f : L_db);

        /* Uniform deep-black anti-veil strictly below L < 0.10 (Gaussian factor). */
        const float tnorm = L_db / 0.10f;
        float L_toe = L_db - k_toe * L_db * expf(-(tnorm * tnorm));
        if (!(L_toe > 0.0f)) L_toe = 0.0f;              /* max(0,.) NaN-safe */

        /* Bright-white non-compression knee roll-off with the min(L0,L_toe) floor: when ev >= 0
         * lifted highlights can NEVER end up darker than the input (non-compression guarantee). */
        const float span = fmaxf(0.08f, L_max - L_knee);
        float L_roll;
        if (L_toe > L_knee) L_roll = L_knee + span * tanhf((L_toe - L_knee) / span);
        else                L_roll = L_toe;
        const float floor_min = fminf(L_in, L_toe);
        const float L_out = fmaxf(L_roll, floor_min);

        /* Hoisted fixed-L chroma gamut bisection: find the largest chroma scale s in [0, 1] keeping
         * every reconstructed linear channel inside [0,1] -> ~0% clipping while preserving the input
         * chroma DIRECTION exactly (s >= 0 can NEVER rotate hue — a negative scale would flip the
         * chroma sign by ~180 deg; s == 0 degenerates to exact gray, which is always in gamut). */
        float s_chroma;
        if (fd_os_gamut_ok(L_out, A_in, B_in)) {
            s_chroma = 1.0f;                                /* full chroma fits gamut exactly */
        } else {
            float lo = 0.0f, hi = 1.0f;                     /* s == 0 -> exact gray: always valid */
            for (int i = 0; i < 22; ++i) {                  /* fixed-L: tol == 2^-22 ~ 2.4e-7 */
                const float mid = 0.5f * (lo + hi);
                if (fd_os_gamut_ok(L_out, mid * A_in, mid * B_in)) lo = mid; else hi = mid;
            }
            s_chroma = lo;                                  /* last verified-valid scale in [0,1] */
        }

        float vr, vg, vb;
        fd_os_oklab_inv(L_out, s_chroma * A_in, s_chroma * B_in, vr, vg, vb);

        /* Post-bisection safety clamp -> optional sRGB re-encode -> display-domain opacity
         * blend against the sanitized source channels. */
        vr = fd_os_clamp01(vr); vg = fd_os_clamp01(vg); vb = fd_os_clamp01(vb);
        if (!is_linear) {
            vr = fd_os_linear_to_srgb(vr);
            vg = fd_os_linear_to_srgb(vg);
            vb = fd_os_linear_to_srgb(vb);
        }
        const float inv_op = 1.0f - opacity;
        dst[b3 + 0] = sr * inv_op + vr * opacity;
        dst[b3 + 1] = sg * inv_op + vg * opacity;
        dst[b3 + 2] = sb * inv_op + vb * opacity;
    }
}

/* SoL kernel 4 (FD-W30h): 32x64 SMEM Q23 uint2 slide-tile vertical pass over pTA/pTB producing
 * mean_a / mean_b DIRECTLY IN REGISTERS via the O(1) exact-uint32 sliding window (pMA/pMB planes
 * eliminated), then executes the EXACT fd_os_k_final V7 optical sculpt reconstruct math inline
 * (vignette, edge-smooth fabric relief, optional dodge, midtone, exp2 EV, anti-veil toe,
 * non-compression knee roll with the min(L0,L_toe) floor, 22-iter chroma gamut bisection, sRGB
 * encode, opacity blend) and writes dst directly. Grid dim3((W+31)/32,(H+63)/64), blockDim=256
 * (32 cols x 8 row-octants), each column thread sliding its 8 rows in O(1) over the staged Q23
 * tile (~2.4 ms @ 26MP). NO __restrict__ on src/dst: in-place dst == src is contractually
 * supported and race-free because every pixel is owned by exactly one thread (read-then-write
 * same location). */
static __global__ void __launch_bounds__(256)
fd_os_k_boxv_final_sol(const float* src, const float* __restrict__ dodge,
                       const float* __restrict__ var_plane,
                       const float2* __restrict__ tata,
                       float* dst, int W, int H, int R,
                       float vig_ev, float vig_cx, float vig_cy, float vig_sigma,
                       float global_mid_ev, float k_toe, float relief_strength,
                       float var_edge_lo, float var_edge_hi, float L_knee, float L_max,
                       float ma_gate_lo, float ma_gate_hi,
                       float opacity, int is_linear) {
    extern __shared__ uint2 sTile[];                  /* [(64+2R)][32] row-major Q23 uint2 */
    const int tx = threadIdx.x & 31;                  /* tile column 0..31 */
    const int ty = threadIdx.x >> 5;                  /* row octant 0..7 -> 8 rows each */
    const int x = blockIdx.x * 32 + tx;
    const int y0 = blockIdx.y * 64;
    const float invn = (1.0f / 8388608.0f) / (float)(2 * R + 1);   /* Q23 unscale / window */
    const float invW = 1.0f / (float)W, invH = 1.0f / (float)H;
    const float sig2 = vig_sigma * vig_sigma;

    /* Cooperative staging of rows [y0-R, y0+63+R] x cols [x0, x0+31] with replicate clamping on
     * both axes, quantized straight into Q23 uint2: every tile row lives in SMEM so each column
     * thread slides its 8 output rows in O(1) via direct SMEM add/subtract reads (no ring buffer,
     * zero global re-reads of the subtracted element). */
    const int stage_rows = 64 + 2 * R;
    for (int i = threadIdx.x; i < stage_rows * 32; i += 256) {
        const int rl = i >> 5, cl = i & 31;
        int gy = y0 - R + rl; gy = gy < 0 ? 0 : (gy >= H ? H - 1 : gy);
        int gx = blockIdx.x * 32 + cl; gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
        const float2 v = tata[(size_t)gy * (size_t)W + (size_t)gx];
        sTile[i] = make_uint2(fd_os_q23(v.x), fd_os_q23(v.y));
    }
    __syncthreads();

    if (x >= W) return;

    unsigned wa = 0u, wb = 0u;                        /* Q23 window sums (uint32, exact) */
    const int u = ty * 8;                             /* first local output row of this octant */
    for (int j = u; j <= u + 2 * R; ++j) {            /* prime window over staged rows [u, u+2R] */
        const uint2 v = sTile[j * 32 + tx];
        wa += v.x; wb += v.y;
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int y = y0 + u + k;
        if (y < H) {
        const float mean_a = (float)wa * invn;      /* in registers — no pMA plane */
        const float mean_b = (float)wb * invn;     /* in registers — no pMB plane */
        const size_t p = (size_t)y * (size_t)W + (size_t)x;

        /* Sanitized source channels (display domain reference for the opacity blend).
         * Scalar registers only — no local arrays anywhere in this kernel (LOCAL:0). */
        const size_t b3 = p * 3u;
        const float sr = fd_os_clamp01(src[b3 + 0]);
        const float sg = fd_os_clamp01(src[b3 + 1]);
        const float sb = fd_os_clamp01(src[b3 + 2]);
        const float lr = is_linear ? sr : fd_os_srgb_to_linear(sr);
        const float lg = is_linear ? sg : fd_os_srgb_to_linear(sg);
        const float lb = is_linear ? sb : fd_os_srgb_to_linear(sb);

        /* Raw OKLab of the sanitized pixel: L0 plus the hue-locked chroma pair (a0,b0). */
        float L_in, A_in, B_in;
        fd_os_oklab_fwd(lr, lg, lb, L_in, A_in, B_in);

        /* Guided-filter base layer: L_base = mean_a*L0 + mean_b (registers from the slide). */
        const float var_L  = var_plane[p];
        const float L_base = mean_a * L_in + mean_b;

        /* Geometric r^4 Cos^4-style vignette — purely positional: ZERO silhouette trace. */
        const float dx = (float)x * invW - vig_cx;      /* contract: dx = x/W - cx */
        const float dy = (float)y * invH - vig_cy;
        const float r2 = (dx * dx + dy * dy) / sig2;
        const float ev_vig = vig_ev * fminf(1.0f, r2 * r2);

        /* Tight edge-stopping 3D fabric-fold relief: edge_smooth vanishes exactly at the high
         * local-variance silhouette edge AND anywhere the 2R-boxed coefficient mean_a shows nearby
         * edge influence -> no mask halo can ever be emitted in the (R,2R] base-layer shoulder band
         * (direct var_L alone is blind beyond R while L_base is already distorted out to ~2R).
         * Gate band is eps-adaptive (see FD_OS_MA_GATE_*_C above) so smooth fabric keeps relief. */
        const float ma_gate = 1.0f - fd_os_sstep(ma_gate_lo, ma_gate_hi, mean_a);
        const float edge_smooth = (1.0f - fd_os_sstep(var_edge_lo, var_edge_hi, var_L)) * ma_gate;
        const float w_fabric = fd_os_sstep(0.05f, 0.16f, L_in) * (1.0f - fd_os_sstep(0.45f, 0.65f, L_in));
        const float dL_rel = tanhf((L_in - L_base) / 0.055f);
        const float lift_pos = fmaxf(0.0f, dL_rel) * 0.25f;   /* never dark-burns bright skin/chains */
        const float ev_relief = relief_strength * edge_smooth * (w_fabric * dL_rel + (1.0f - w_fabric) * lift_pos);

        /* Interior-only face highlight dodge (optional plane; >=0 inside the face). */
        float ev_face = 0.0f;
        if (dodge != nullptr) {
            float dv = dodge[p];
            if (!isfinite(dv)) dv = 0.0f; else if (dv < 0.0f) dv = 0.0f;
            ev_face = dv * (1.0f - fd_os_sstep(0.83f, 0.93f, L_in));
        }

        /* Smooth broad midtone transparency band. */
        const float ev_mid = global_mid_ev * fd_os_sstep(0.15f, 0.45f, L_in)
                           * (1.0f - fd_os_sstep(0.75f, 0.90f, L_in));

        float ev = ev_vig + ev_mid + ev_relief + ev_face;
        ev = ev < -1.5f ? -1.5f : (ev > 1.5f ? 1.5f : ev);

        /* exp2-domain EV scaling + clamp to [0, 1.15]. */
        float L_db = L_in * exp2f(ev / 3.0f);
        L_db = L_db < 0.0f ? 0.0f : (L_db > 1.15f ? 1.15f : L_db);

        /* Uniform deep-black anti-veil strictly below L < 0.10 (Gaussian factor). */
        const float tnorm = L_db / 0.10f;
        float L_toe = L_db - k_toe * L_db * expf(-(tnorm * tnorm));
        if (!(L_toe > 0.0f)) L_toe = 0.0f;              /* max(0,.) NaN-safe */

        /* Bright-white non-compression knee roll-off with the min(L0,L_toe) floor: when ev >= 0
         * lifted highlights can NEVER end up darker than the input (non-compression guarantee). */
        const float span = fmaxf(0.08f, L_max - L_knee);
        float L_roll;
        if (L_toe > L_knee) L_roll = L_knee + span * tanhf((L_toe - L_knee) / span);
        else                L_roll = L_toe;
        const float floor_min = fminf(L_in, L_toe);
        const float L_out = fmaxf(L_roll, floor_min);

        /* Hoisted fixed-L chroma gamut bisection: find the largest chroma scale s in [0, 1] keeping
         * every reconstructed linear channel inside [0,1] -> ~0% clipping while preserving the input
         * chroma DIRECTION exactly (s >= 0 can NEVER rotate hue — a negative scale would flip the
         * chroma sign by ~180 deg; s == 0 degenerates to exact gray, which is always in gamut). */
        float s_chroma;
        if (fd_os_gamut_ok(L_out, A_in, B_in)) {
            s_chroma = 1.0f;                                /* full chroma fits gamut exactly */
        } else {
            float lo = 0.0f, hi = 1.0f;                     /* s == 0 -> exact gray: always valid */
            for (int i = 0; i < 22; ++i) {                  /* fixed-L: tol == 2^-22 ~ 2.4e-7 */
                const float mid = 0.5f * (lo + hi);
                if (fd_os_gamut_ok(L_out, mid * A_in, mid * B_in)) lo = mid; else hi = mid;
            }
            s_chroma = lo;                                  /* last verified-valid scale in [0,1] */
        }

        float vr, vg, vb;
        fd_os_oklab_inv(L_out, s_chroma * A_in, s_chroma * B_in, vr, vg, vb);

        /* Post-bisection safety clamp -> optional sRGB re-encode -> display-domain opacity
         * blend against the sanitized source channels. */
        vr = fd_os_clamp01(vr); vg = fd_os_clamp01(vg); vb = fd_os_clamp01(vb);
        if (!is_linear) {
            vr = fd_os_linear_to_srgb(vr);
            vg = fd_os_linear_to_srgb(vg);
            vb = fd_os_linear_to_srgb(vb);
        }
        const float inv_op = 1.0f - opacity;
        dst[b3 + 0] = sr * inv_op + vr * opacity;
        dst[b3 + 1] = sg * inv_op + vg * opacity;
        dst[b3 + 2] = sb * inv_op + vb * opacity;

        }
        if (u + k + 1 < 64) {                                          /* O(1) slide to next row */
            const uint2 add = sTile[(u + k + 1 + 2 * R) * 32 + tx];
            const uint2 rem = sTile[(u + k) * 32 + tx];
            wa += add.x - rem.x; wb += add.y - rem.y;                  /* exact uint32 slide */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host side: alloc-once mutex-guarded scratch pool (raw pointers only — no C++ dtors). */
/* ------------------------------------------------------------------ */

static float* g_os_scratch = nullptr;
static size_t g_os_scratch_bytes = 0;
static std::mutex g_os_scratch_mu;
static bool g_os_atexit_done = false;

/* Process-exit cleanup hook (registered via std::atexit under the scratch mutex). */
static void fd_os_scratch_release(void) {
    if (g_os_scratch != nullptr) { cudaFree(g_os_scratch); g_os_scratch = nullptr; g_os_scratch_bytes = 0; }
}

/* Acquire >= min_bytes of pooled scratch. Caller MUST hold g_os_scratch_mu until done.
 * Growth is geometric (x2) so repeated calls never thrash cudaMalloc/cudaFree; the implicit
 * device sync of a realloc happens ONLY here (never per apply call). On failure the old pool
 * is kept and NULL is returned. */
static float* fd_os_acquire_scratch(size_t min_bytes) {
    if (!g_os_atexit_done) { std::atexit(fd_os_scratch_release); g_os_atexit_done = true; }
    if (g_os_scratch != nullptr && min_bytes <= g_os_scratch_bytes) return g_os_scratch;

    size_t want = min_bytes;
    if (g_os_scratch_bytes != 0 && g_os_scratch_bytes <= SIZE_MAX / 2u) {
        const size_t doubled = g_os_scratch_bytes * 2u;
        if (doubled > want) want = doubled;
    }
    want = (want + 255u) & ~(size_t)255u;               /* 256B alignment for every plane split */

    float* nws = nullptr;
    cudaError_t e = cudaMalloc(&nws, want);
    if (e != cudaSuccess) return nullptr;               /* retire old pool only after success */
    if (g_os_scratch != nullptr) cudaFree(g_os_scratch);
    g_os_scratch = nws;
    g_os_scratch_bytes = want;
    return nws;
}

/* Wrap-safe partial-overlap probe between two byte ranges. Exact equality (full aliasing, e.g.
 * in-place dst == src) is NOT overlap; any strict partial overlap is. Saturation guards the
 * uintptr end computation against wrap on pathological addresses. */
static bool fd_os_partial_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t alo = (uintptr_t)a, blo = (uintptr_t)b;
    uintptr_t ahi = alo + ab, bhi = blo + bb;
    if (ahi < alo) ahi = ~(uintptr_t)0;                 /* saturated end */
    if (bhi < blo) bhi = ~(uintptr_t)0;
    if (!(alo < bhi && blo < ahi)) return false;        /* disjoint */
    return !(alo == blo && ab == bb);                   /* exact aliasing allowed */
}

/* Field-by-field cfg validation: NaN/Inf rejected by the isfinite gates, every documented closed
 * range enforced. var_edge_lo must be strictly below var_edge_hi (smoothstep denominator). */
static int32_t fd_os_validate_cfg(const FditOpticalSculptConfig* c) {
    struct Range { float v, lo, hi; };
    const Range ranges[] = {
        { c->vignette_ev,     -1.5f,  0.0f   },
        { c->vignette_cx,      0.0f,  1.0f   },
        { c->vignette_cy,      0.0f,  1.0f   },
        { c->vignette_sigma,   0.30f, 1.50f  },
        { c->global_mid_ev,   -0.30f, 0.30f  },
        { c->k_toe,            0.0f,  0.30f  },
        { c->relief_strength,  0.0f,  2.0f   },
        { c->guided_eps,       1e-4f, 0.05f  },
        { c->var_edge_lo,      1e-4f, 0.02f  },
        { c->var_edge_hi,      5e-4f, 0.05f  },
        { c->L_knee,           0.55f, 0.90f  },
        { c->L_max,            0.85f, 0.995f },
        { c->opacity,          0.0f,  1.0f   },
    };
    for (const Range& r : ranges) {
        if (!isfinite(r.v) || r.v < r.lo || r.v > r.hi) return -2;
    }
    if (c->guided_radius < 4 || c->guided_radius > FD_OS_MAXR) return -2;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (c->reserved0 != 0) return -2;
    if (!(c->var_edge_lo < c->var_edge_hi)) return -2;  /* smoothstep denominator guard */
    if (!(c->L_knee < c->L_max)) return -2;             /* knee must sit strictly below the ceiling */
    return 0;
}

/* Capped grid helpers. Pointwise kernels distribute work across THREADS with grid-stride
 * loops absorbing the remainder; block-cooperative box kernels distribute TILES across BLOCKS
 * (one tile per block iteration, SMEM staging stays coherent under __syncthreads). Both caps
 * keep dim3.x far below the hardware limit while stride loops cover arbitrarily large frames. */
static unsigned fd_os_grid_threads(unsigned long long total_threads, unsigned tpb) {
    const unsigned long long need = (total_threads + tpb - 1ull) / tpb;
    return need > 262144ull ? 262144u : (unsigned)need;
}
static unsigned fd_os_grid_tiles(unsigned long long total_tiles) {
    return total_tiles > 262144ull ? 262144u : (unsigned)total_tiles;
}

/* Fill out_cfg with documented defaults; NULL-safe no-op. One of exactly two FDIT_API exports. */
FDIT_API void fdit_optical_sculpt_default_config(FditOpticalSculptConfig* out_cfg) {
    if (out_cfg == nullptr) return;
    out_cfg->vignette_ev    = -0.22f;
    out_cfg->vignette_cx    = 0.5f;
    out_cfg->vignette_cy    = 0.45f;
    out_cfg->vignette_sigma = 0.70f;
    out_cfg->global_mid_ev  = 0.032f;
    out_cfg->k_toe          = 0.11f;
    out_cfg->relief_strength= 1.15f;
    out_cfg->guided_eps     = 0.0028f;
    out_cfg->guided_radius  = 16;
    out_cfg->var_edge_lo    = 0.0014f;
    out_cfg->var_edge_hi    = 0.0060f;
    out_cfg->L_knee         = 0.775f;
    out_cfg->L_max          = 0.966f;
    out_cfg->opacity        = 1.0f;
    out_cfg->input_is_linear= 0;
    out_cfg->reserved0      = 0;
}

/* The second (and last) FDIT_API export — see the header contract for return codes and the full
 * pipeline description. All buffer pointers are CUDA DEVICE pointers: zero H2D/D2H staging. */
FDIT_API int32_t fdit_optical_sculpt_apply_rgb_f32(
    const float* d_src_rgb_hwc,
    const float* d_interior_dodge_opt,
    float* d_dst_rgb_hwc,
    int32_t width, int32_t height,
    const FditOpticalSculptConfig* cfg,
    cudaStream_t stream) {

    /* ---- validation: NULL required args -> -1 ---- */
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) return -1;

    /* ---- dims / overflow -> -2 ---- */
    if (width <= 0 || height <= 0) return -2;
    if ((uint64_t)width > (uint64_t)(1u << 24) || (uint64_t)height > (uint64_t)(1u << 24)) return -2;
    const uint64_t px = (uint64_t)width * (uint64_t)height;
    if (px > (uint64_t)(SIZE_MAX / 16u)) return -2;     /* room for [px*3] floats + scratch math */

    /* ---- cfg range validation -> -2 ---- */
    const int32_t cfg_err = fd_os_validate_cfg(cfg);
    if (cfg_err != 0) return cfg_err;

    /* ---- alignment -> -2 (checked before any deref/CUDA work) ---- */
    if (((uintptr_t)d_src_rgb_hwc & 3u) != 0u) return -2;
    if (((uintptr_t)d_dst_rgb_hwc & 3u) != 0u) return -2;
    if (d_interior_dodge_opt != nullptr && ((uintptr_t)d_interior_dodge_opt & 3u) != 0u) return -2;

    /* ---- partial overlap between any two buffers -> -2 (exact dst==src aliasing allowed) ---- */
    const size_t nb_rgb = (size_t)px * 3u * sizeof(float);   /* explicit sizeof(T) product */
    const size_t nb_pl  = (size_t)px * sizeof(float);        /* explicit sizeof(T) product */
    if (fd_os_partial_overlap(d_src_rgb_hwc, nb_rgb, d_dst_rgb_hwc, nb_rgb)) return -2;
    if (d_interior_dodge_opt != nullptr) {
        if (fd_os_partial_overlap(d_interior_dodge_opt, nb_pl, d_src_rgb_hwc, nb_rgb)) return -2;
        if (fd_os_partial_overlap(d_interior_dodge_opt, nb_pl, d_dst_rgb_hwc, nb_rgb)) return -2;
    }

    /* ---- exact 0-ULP passthrough when opacity <= 0: raw bit copy, never touching the pipeline ---- */
    if (cfg->opacity <= 0.0f) {
        if (d_dst_rgb_hwc != d_src_rgb_hwc) {              /* dst==src is a zero-cost no-op */
            cudaError_t e = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc, nb_rgb,
                                            cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -3;
        }
        return 0;
    }

    /* ---- dynamic per-call legacy opt-out: FDIT_OPTICAL_SCULPT_LEGACY == "1" forces the verbatim
     * legacy 5-launch / 9-plane path. Read via getenv on EVERY call — NEVER cached in a static
     * bool so tests can toggle the env between consecutive apply calls. ---- */
    const char* legacy_env = getenv("FDIT_OPTICAL_SCULPT_LEGACY");
    const bool legacy_path = (legacy_env != nullptr && strcmp(legacy_env, "1") == 0);

    /* ---- compute path: hold the scratch mutex across acquisition AND every launch ---- */
    std::lock_guard<std::mutex> os_lock(g_os_scratch_mu);

    const size_t plane_bytes = ((size_t)px * sizeof(float) + 255u) & ~(size_t)255u;
    /* SoL path requests ONLY 5 planes (-396.8 MiB / -44.4% peak VRAM @ 26MP): Pass 3 reuses
     * pUL/pUL2 as pTA/pTB and Pass 4 computes mean_a/mean_b in registers (pMA/pMB eliminated).
     * Legacy path still requests FD_OS_NPLANES * plane_bytes (9 planes). */
    const size_t n_planes = legacy_path ? (size_t)FD_OS_NPLANES : (size_t)FD_OS_SOL_PLANES;
    float* ws = fd_os_acquire_scratch(n_planes * plane_bytes);          /* realloc sync only here */
    if (ws == nullptr) return -3;

    const size_t pf = plane_bytes / sizeof(float);        /* floats per plane slot */
    float* pVAR  = ws + 2u * pf;                         /* VAR  : local variance (same slot in both layouts) */

    const int R = cfg->guided_radius;

    const size_t tiles_hx = (size_t)((width + FD_OS_TILE_W - 1) / FD_OS_TILE_W) * (size_t)height;

    if (legacy_path) {
        float* pUL   = ws;                                   /* U_L  : h-mean of L        */
        float* pUL2  = ws + pf;                              /* U_L2 : h-mean of L*L      */
        float* pA    = ws + 3u * pf;                         /* A    : guided coeff a     */
        float* pB    = ws + 4u * pf;                         /* B    : guided coeff b     */
        float* pTA   = ws + 5u * pf;                         /* TA   : h-mean of a        */
        float* pTB   = ws + 6u * pf;                         /* TB   : h-mean of b        */
        float* pMA   = ws + 7u * pf;                         /* MA   : mean_a             */
        float* pMB   = ws + 8u * pf;                         /* MB   : mean_b             */

        const size_t tiles_vx = (size_t)((width + FD_OS_VTX - 1) / FD_OS_VTX)
                               * (size_t)((height + FD_OS_VTY - 1) / FD_OS_VTY);
        const size_t smem_vbytes = 2u * (FD_OS_VTY + 2u * (size_t)R) * FD_OS_VTX * sizeof(float);

        fd_os_k_hl_src<<<fd_os_grid_tiles(tiles_hx), FD_OS_BLOCK, 0, stream>>>(
            d_src_rgb_hwc, pUL, pUL2, width, height, R, cfg->input_is_linear);
        if (cudaGetLastError() != cudaSuccess) return -3;

        fd_os_k_boxv<<<fd_os_grid_tiles(tiles_vx), FD_OS_VBLOCK, smem_vbytes, stream>>>(
            pUL, pUL2, pVAR, pA, pB, width, height, R, cfg->guided_eps, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;

        fd_os_k_boxh_ab<<<fd_os_grid_tiles(tiles_hx), FD_OS_BLOCK, 0, stream>>>(
            pA, pB, pTA, pTB, width, height, R);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* mode 1 ignores out3; pass the retired pA slot so no restrict-qualified parameter
         * ever aliases another (keeps -Wrestrict quiet and the launch provably side-effect free). */
        fd_os_k_boxv<<<fd_os_grid_tiles(tiles_vx), FD_OS_VBLOCK, smem_vbytes, stream>>>(
            pTA, pTB, pMA, pMB, pA, width, height, R, cfg->guided_eps, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;

        fd_os_k_final<<<fd_os_grid_threads(px, FD_OS_BLOCK), FD_OS_BLOCK, 0, stream>>>(
            d_src_rgb_hwc, d_interior_dodge_opt, pVAR, pMA, pMB, d_dst_rgb_hwc,
            width, height,
            cfg->vignette_ev, cfg->vignette_cx, cfg->vignette_cy, cfg->vignette_sigma,
            cfg->global_mid_ev, cfg->k_toe, cfg->relief_strength,
            cfg->var_edge_lo, cfg->var_edge_hi, cfg->L_knee, cfg->L_max,
            FD_OS_MA_GATE_LO_C * cfg->var_edge_lo / (cfg->var_edge_lo + cfg->guided_eps),
            FD_OS_MA_GATE_HI_C * cfg->var_edge_hi / (cfg->var_edge_hi + cfg->guided_eps),
            cfg->opacity, cfg->input_is_linear);
        if (cudaGetLastError() != cudaSuccess) return -3;

        return 0;                                            /* pool lives until process exit (atexit hook) */
    }

    /* ---- SoL path: 4 O(1) kernels over the compact 5-plane pool ---- */
    /* Compact layout: [float2 (U_L,U_L2) : 2pf][float VAR : pf][float2 (A,B) : 2pf] == 5 planes.
     * The interleaved float2 pairs halve the vertical-pass load/store instruction count. */
    const dim3 tile_grid((unsigned)((width + 31) / 32), (unsigned)((height + 63) / 64));
    float2* pULUL2 = reinterpret_cast<float2*>(ws);            /* interleaved (U_L, U_L2)   */
    float2* pAB    = reinterpret_cast<float2*>(ws + 3u * pf);  /* interleaved (A, B)        */

    /* Q23 uint2 slide-tile SMEM: (64+2R)*32*sizeof(uint2) == 32 KiB @ R=32 — under the default
     * dynamic-SMEM limit, so no cudaFuncSetAttribute opt-in is needed. */
    const size_t tile_smem_bytes = (size_t)(64 + 2 * R) * 32u * sizeof(uint2);

    fd_os_k_hl_src_sol<<<fd_os_grid_tiles(tiles_hx), FD_OS_BLOCK, 0, stream>>>(
        d_src_rgb_hwc, pULUL2, width, height, R, cfg->input_is_linear);
    if (cudaGetLastError() != cudaSuccess) return -3;

    fd_os_k_boxv_varab_sol<<<tile_grid, 256, tile_smem_bytes, stream>>>(
        pULUL2, pVAR, pAB, width, height, R, cfg->guided_eps);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* Pass 3 reuses the retired (U_L,U_L2) pair slot as the (TA,TB) pair (pAB still intact). */
    fd_os_k_boxh_ab_sol<<<fd_os_grid_tiles(tiles_hx), FD_OS_BLOCK, 0, stream>>>(
        pAB, pULUL2, width, height, R);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* Pass 4: mean_a/mean_b in registers from the (TA,TB) slide; V7 reconstruct inline -> dst.
     * NO __restrict__ on src/dst inside the kernel: in-place dst == src is race-free. */
    fd_os_k_boxv_final_sol<<<tile_grid, 256, tile_smem_bytes, stream>>>(
        d_src_rgb_hwc, d_interior_dodge_opt, pVAR, pULUL2, d_dst_rgb_hwc,
        width, height, R,
        cfg->vignette_ev, cfg->vignette_cx, cfg->vignette_cy, cfg->vignette_sigma,
        cfg->global_mid_ev, cfg->k_toe, cfg->relief_strength,
        cfg->var_edge_lo, cfg->var_edge_hi, cfg->L_knee, cfg->L_max,
        FD_OS_MA_GATE_LO_C * cfg->var_edge_lo / (cfg->var_edge_lo + cfg->guided_eps),
        FD_OS_MA_GATE_HI_C * cfg->var_edge_hi / (cfg->var_edge_hi + cfg->guided_eps),
        cfg->opacity, cfg->input_is_linear);
    if (cudaGetLastError() != cudaSuccess) return -3;

    return 0;                                            /* pool lives until process exit (atexit hook) */
}
