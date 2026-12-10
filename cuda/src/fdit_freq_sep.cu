/* Ferrite-DiT Wave FD-W21c — Pure-CUDA 3-Band Frequency Separation &
 * Pore-Preserving Local 3D Clarity Engine (fdit_freq_sep). Zero internal
 * allocations, CUDA-Graph capture safe (kernel launches only on the caller
 * stream). All kernels are static __global__ at file scope outside any anonymous
 * namespace; all host helpers are static so nm -g --defined-only exports only
 * the three FDIT_API C symbols. No local stack arrays inside kernels (scalar
 * registers only -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 &
 * sm_120). */

#include "fdit_freq_sep.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>                         /* getenv — dynamic per-call legacy toggle */
#include <string.h>                         /* strcmp — dynamic per-call legacy toggle */

#define FD_FS_BLOCK 256
#define FD_FS_TILE_H FD_FS_BLOCK            /* horizontal box tile: contiguous cols/block */
#define FD_FS_TILE_X 32                     /* vertical box tile columns */
#define FD_FS_TILE_Y (FD_FS_BLOCK / FD_FS_TILE_X)  /* vertical box tile rows (TX*TY==block) */

/* Wave FD-W30n Speed-of-Light cascaded path constants. */
#define FD_FS_SOL_TJ   512                  /* H-cascade tile columns (kernel 1) */
#define FD_FS_SOL_TX   32                   /* V-cascade tile columns (kernel 2) */
#define FD_FS_SOL_TY   32                   /* V-cascade tile rows    (kernel 2) */
#define FD_FS_Q25      33554432.0f          /* Q25 scale; (2*32+1)*2^25 < 2^31 overflow-free */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_fs_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_fs_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_fs_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_fs_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one source channel: non-finite -> 0, clamp finite [0,1] FIRST (so huge
 * values like 1e38 cannot overflow powf to +Inf), then optional sRGB->linear
 * decode (which maps [0,1] -> [0,1]). */
static __device__ __forceinline__ float fd_fs_chan(float c, int linear) {
    float v = fd_fs_clamp01(c);
    if (!linear) v = fd_fs_srgb_to_linear(v);
    return fd_fs_clamp01(v);
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Sanitize source RGB -> Rec.709 luma plane L_src. */
static __global__ void fd_fs_sanitize_kernel(const float* src,
                                             float* Lsrc,
                                             int W, int H, int linear) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = (size_t)i * 3u;                       /* size_t indexing for 26MP+ */
        float r = fd_fs_chan(src[g + 0], linear);
        float gg = fd_fs_chan(src[g + 1], linear);
        float b = fd_fs_chan(src[g + 2], linear);
        Lsrc[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
    }
}

/* Replicate-padded separable box blur passes. Divisor is exactly (2R+1): every
 * replicated boundary tap counts as its own term, so flat images have zero
 * border error. Coalesced across contiguous x/y tiles staged through shared
 * memory; all index arithmetic is size_t-safe for 26MP+. Source and destination
 * planes are always disjoint per launch (race-free). */

/* Horizontal box of one plane: stage halo-padded row tile in shared memory; one
 * thread per contiguous column sums the (2R+1) replicate taps and stores contiguously. */
static __global__ void fd_fs_box_h_kernel(const float* src, float* dst,
                                          int W, int H, int R) {
    const int TJ   = FD_FS_TILE_H;      /* contiguous columns per block */
    const int rows = TJ + 2 * R;        /* halo-staged tap columns */
    extern __shared__ float sh[];       /* [rows] */
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_fs_clampi(j0 - R + t, 0, W - 1);         /* replicate padding */
                sh[t] = src[(size_t)y * (size_t)W + (size_t)jj];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sh + threadIdx.x;                  /* tap d=-R sits here */
                float acc = 0.0f;
                for (int d = -R; d <= R; ++d) acc += sj[d + R];      /* divisor exactly (2R+1) */
                dst[(size_t)y * (size_t)W + (size_t)j] = acc * invn; /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of one plane: stage halo-padded tile of FD_FS_TILE_Y rows x
 * FD_FS_TILE_X contiguous columns in shared memory; loads/stores run along the
 * contiguous x axis (one thread per pixel). */
static __global__ void fd_fs_box_v_kernel(const float* src, float* dst,
                                          int W, int H, int R) {
    const int TX = FD_FS_TILE_X, TY = FD_FS_TILE_Y;   /* TX*TY == blockDim.x */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [rows x TX] */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += blockDim.x / TX) {       /* coalesced load */
                int gr = fd_fs_clampi(i0 - R + r, 0, H - 1);         /* replicate padding */
                int gc = fd_fs_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                sh[r * TX + tx] = src[(size_t)gr * (size_t)W + (size_t)gc];
            }
            __syncthreads();
            const int i = i0 + ty, x = x0 + tx;                      /* one thread per pixel */
            if (i < H && x < W) {
                float acc = 0.0f;
                for (int d = -R; d <= R; ++d)                        /* contiguous-x taps */
                    acc += sh[(ty + d + R) * TX + tx];               /* divisor exactly (2R+1) */
                dst[(size_t)i * (size_t)W + (size_t)x] = acc * invn; /* coalesced store */
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (e) Band decomposition + pore-preserving local clarity reconstruction. No
 * __restrict__ on src/dst: in-place dst==src is allowed and guarded by an exact
 * bitwise passthrough path (3x uint32_t copy only when dst != src). */
static __global__ void fd_fs_reconstruct_kernel(const float* src,
                                                const float* Lsrc,
                                                const float* Lfine,
                                                const float* Lcoarse,
                                                const float* skin,
                                                const float* prot,
                                                float* dst,
                                                int W, int H, FditFreqSepConfig cfg) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = (size_t)i * 3u;                       /* size_t indexing for 26MP+ */

        /* Exact 0-ULP passthrough: protect lock OR opacity <= 0. Bitwise copy of
         * the original 3 channels when dst differs from src (in-place needs none). */
        int passthru = cfg.opacity <= 0.0f ? 1 : 0;
        if (!passthru && prot != NULL) {
            float pv = prot[i];
            if (isfinite(pv) && pv >= cfg.protect_thresh) passthru = 1;
        }
        if (passthru) {
            if (dst != src) {                            /* exact bitwise passthrough */
                const uint32_t* su = (const uint32_t*)src;
                uint32_t* du = (uint32_t*)dst;
                du[g + 0] = su[g + 0]; du[g + 1] = su[g + 1]; du[g + 2] = su[g + 2];
            }
            continue;
        }

        float sm = 0.0f;                                 /* sanitized skin mask value */
        if (skin != NULL) {
            float sv = skin[i];
            sm = isfinite(sv) ? fd_fs_clamp01(sv) : 0.0f;
        }

        const float Ls = Lsrc[i], Lf = Lfine[i], Lc = Lcoarse[i];
        const float High = Ls - Lf;                      /* natural pores & eyelashes */
        const float Mid  = Lf - Lc;                      /* contour relief */

        const float eff_mid_gain = cfg.mid_clarity * (1.0f - sm + sm * cfg.skin_mid_scale);
        float delta_mid = Mid * eff_mid_gain;            /* hard clamp vs edge haloing */
        delta_mid = fminf(fmaxf(delta_mid, -cfg.halo_clamp), cfg.halo_clamp);

        float Lnew = Lc + Mid + delta_mid                /* Low + Mid (+ clamped boost) */
                   - cfg.low_smooth * sm * Mid * 0.5f   /* extra-smooth Low blotch blend */
                   + High * cfg.high_gain;              /* untouched 1.0x pores at gain=1 */
        Lnew = fd_fs_clamp01(Lnew);

        for (int c = 0; c < 3; ++c) {                    /* proportional RGB rescale */
            const float cv = fd_fs_chan(src[g + (size_t)c], cfg.input_is_linear);
            float tgt;
            if (Ls >= 1e-3f) tgt = cv * (Lnew / fmaxf(Ls, 1e-5f));   /* proportional */
            else             tgt = cv + (Lnew - Ls);                 /* additive near black */
            float outv = cv + cfg.opacity * (tgt - cv);              /* opacity blend */
            outv = fd_fs_clamp01(outv);                              /* clamp [0,1] */
            if (!cfg.input_is_linear) outv = fd_fs_linear_to_srgb(outv); /* re-encode sRGB output */
            dst[g + (size_t)c] = fd_fs_clamp01(outv);                /* clamp [0,1] */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Wave FD-W30n Speed-of-Light cascaded kernels (SoL path).             */
/* ------------------------------------------------------------------ */

/* Block-wide inclusive prefix scan over sh[0..N-1] (N <= 768) with 256 threads:
 * contiguous per-thread chunks of up to 3 elements, FULL Hillis-Steele warp scan
 * (off=1,2,4,8,16; lane==31 -> wt[warp]), warp-0 off=1,2,4 scan of the 8 warp
 * totals, trailing __syncthreads(). Every __shfl_up_sync is hoisted BEFORE its
 * conditional (full-mask deadlock rule); all values are scalar registers. */
static __device__ __forceinline__ void fd_fs_sol_scan(uint32_t* sh, int N, uint32_t* wt,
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

/* Kernel 1 — fuses legacy sanitize + box_h(Rp) + box_h(Rv) into ONE O(1) launch.
 * Per row y and column tile [j0, min(W, j0+TJ)): stages the Rp-halo-replicate-
 * padded Rec.709 luma row as Q25 into static SMEM sh0[592], block-scans it, then
 * pass 1 emits H_Rp(L_src) (Q25 into sh1[576], float into h_fine) and pass 2
 * gathers the Rv halo and block-scans again to emit H_Rv(H_Rp(L_src)) into
 * h_coarse. In-tile pixels write L_src exactly ONCE (eliminates the legacy
 * sanitize launch). Static SMEM: sh0[592]+sh1[576]+wt[8] uint32 ~= 4.7 KiB.
 * Matrix identity: V_Rv(H_Rv(V_Rp(H_Rp(x)))) == V_Rv(V_Rp(H_Rv(H_Rp(x)))). */
static __global__ void fd_fs_h_cascade_sol(const float* src, float* Lsrc,
                                           float* hfine, float* hcoarse,
                                           int W, int H, int Rp, int Rv, int linear) {
    __shared__ uint32_t sh0[FD_FS_SOL_TJ + 2 * 32 + 2 * 8];   /* [592] */
    __shared__ uint32_t sh1[FD_FS_SOL_TJ + 2 * 32];           /* [576] */
    __shared__ uint32_t wt[8];
    const int TJ = FD_FS_SOL_TJ;
    const int tid = threadIdx.x;                              /* blockDim.x == 256 */
    const int lane = tid & 31, warp = tid >> 5;
    const float invn_p_q25 = (1.0f / (float)(2 * Rp + 1)) * (1.0f / FD_FS_Q25);
    const float invn_v_q25 = (1.0f / (float)(2 * Rv + 1)) * (1.0f / FD_FS_Q25);

    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            const int k_lo = j0 - Rv < 0 ? 0 : j0 - Rv;
            const int k_hi = fd_fs_clampi(j0 + TJ - 1 + Rv, 0, W - 1);
            const int K = k_hi - k_lo + 1;                    /* <= TJ + 2*Rv <= 576 */
            const int N0 = K + 2 * Rp;                        /* <= 592 */
            const size_t rowbase = (size_t)y * (size_t)W;

            for (int t = tid; t < N0; t += FD_FS_BLOCK) {     /* coalesced load stage */
                const int gx = k_lo - Rp + t;
                const int col = fd_fs_clampi(gx, 0, W - 1);  /* replicate padding */
                const size_t g3 = ((size_t)y * (size_t)W + (size_t)col) * 3u;
                const float r  = fd_fs_chan(src[g3 + 0], linear);
                const float gg = fd_fs_chan(src[g3 + 1], linear);
                const float b  = fd_fs_chan(src[g3 + 2], linear);
                const float L = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
                sh0[t] = __float2uint_rn(L * FD_FS_Q25);      /* Q25, overflow-free */
                if (gx >= j0 && gx < W && gx < j0 + TJ)       /* in-tile pixel once */
                    Lsrc[rowbase + gx] = L;
            }
            __syncthreads();
            fd_fs_sol_scan(sh0, N0, wt, tid, lane, warp);     /* prefix over sh0[0..N0-1] */

            for (int t = tid; t < K; t += FD_FS_BLOCK) {      /* pass 1: H_Rp window */
                const uint32_t sum1 = sh0[t + 2 * Rp] - (t > 0 ? sh0[t - 1] : 0u);
                sh1[t] = __float2uint_rn((float)sum1 * (1.0f / (float)(2 * Rp + 1)));
                const int col = k_lo + t;
                if (col >= j0 && col < j0 + TJ && col < W)
                    hfine[rowbase + col] = (float)sum1 * invn_p_q25;
            }
            __syncthreads();

            const int outw = W - j0 < TJ ? W - j0 : TJ;       /* min(W-j0, TJ) */
            const int N1 = outw + 2 * Rv;                     /* <= 576 */
            for (int t = tid; t < N1; t += FD_FS_BLOCK) {     /* pass 2 gather */
                const int c = fd_fs_clampi(j0 - Rv + t, 0, W - 1);   /* inside [k_lo,k_hi] */
                sh0[t] = sh1[c - k_lo];
            }
            __syncthreads();
            fd_fs_sol_scan(sh0, N1, wt, tid, lane, warp);     /* prefix over sh0[0..N1-1] */

            for (int k = 0; k < 2; ++k) {                     /* pass 2 emit: H_Rv(H_Rp) */
                const int j = j0 + tid + k * FD_FS_BLOCK;
                if (j < W) {
                    const int idx = j - j0;
                    const uint32_t sum2 = sh0[idx + 2 * Rv] - (idx > 0 ? sh0[idx - 1] : 0u);
                    hcoarse[rowbase + j] = (float)sum2 * invn_v_q25;
                }
            }
            __syncthreads();                                  /* SMEM reuse barrier */
        }
    }
}

/* Kernel 2 — fuses legacy box_v(Rp) + box_v(Rv) + reconstruct into ONE O(1)
 * launch. Dynamic SMEM (uint32): sh_f[Nfmax*32] stages halo-replicate-padded
 * h_fine rows, sh0[N0max*32] stages h_coarse rows, sh1[Kmax*32] holds the V_Rp
 * slide results; total <= (48+112+96)*32*4 == 32 KiB at max Rp=8, Rv=32.
 * Pass 1 runs an O(1) vertical +1/-1 slide over sh0 (window 2Rp+1, each ty owns
 * a contiguous sub-strip of K rows, step=(K+7)/8). Pass 2 runs simultaneous
 * O(1) slides for 4 consecutive rows per thread (cy0 = ty*4 .. ty*4+3): acc_f
 * over sh_f (window 2Rp+1 -> L_fine), acc_c over sh1 (window 2Rv+1 with
 * replicate clamp -> L_coarse), then the exact band reconstruction inline
 * (exact 0-ULP protect/opacity passthrough, skin mask, proportional/additive
 * RGB rescale, opacity blend, clamp + sRGB encode). No __restrict__ on src/dst:
 * exact in-place dst==src is valid. */
static __global__ void fd_fs_v_cascade_recon_sol(const float* src, const float* Lsrc,
                                                 const float* hfine, const float* hcoarse,
                                                 const float* skin, const float* prot,
                                                 float* dst, int W, int H,
                                                 int Rp, int Rv, FditFreqSepConfig cfg) {
    const int TX = FD_FS_SOL_TX, TY = FD_FS_SOL_TY;           /* TX==32, TY==32 */
    const int tx = threadIdx.x, ty = threadIdx.y;             /* blockDim == (32,8) */
    const int Kmax = fd_fs_clampi(TY + 2 * Rv, 1, H);         /* min(H, TY+2Rv) <= 96 */
    const int N0max = Kmax + 2 * Rp;                          /* <= 112 */
    const int Nfmax = TY + 2 * Rp;                            /* <= 48 */
    extern __shared__ uint32_t dyn[];
    uint32_t* sh_f = dyn;                                     /* [Nfmax*32] */
    uint32_t* sh0  = dyn + Nfmax * TX;                        /* [N0max*32] */
    uint32_t* sh1  = dyn + (Nfmax + N0max) * TX;              /* [Kmax*32] */
    const float invn_p     = 1.0f / (float)(2 * Rp + 1);      /* Q25-mean divisor (no 2^-25) */
    const float invn_p_q25 = invn_p * (1.0f / FD_FS_Q25);
    const float invn_v_q25 = (1.0f / (float)(2 * Rv + 1)) * (1.0f / FD_FS_Q25);

    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {   /* grid-stride */
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            const int k_lo = i0 - Rv < 0 ? 0 : i0 - Rv;
            const int k_hi = fd_fs_clampi(i0 + TY - 1 + Rv, 0, H - 1);
            const int K = k_hi - k_lo + 1;

            for (int r = ty; r < Nfmax; r += 8) {             /* stage h_fine halo rows */
        const int gr = fd_fs_clampi(i0 - Rp + r, 0, H - 1);   /* replicate padding */
        const int gc = fd_fs_clampi(x0 + tx, 0, W - 1);
        sh_f[r * TX + tx] = __float2uint_rn(hfine[(size_t)gr * W + gc] * FD_FS_Q25);
    }
    for (int r = ty; r < N0max; r += 8) {                     /* stage h_coarse halo rows */
        const int gr = fd_fs_clampi(k_lo - Rp + r, 0, H - 1);
        const int gc = fd_fs_clampi(x0 + tx, 0, W - 1);
        sh0[r * TX + tx] = __float2uint_rn(hcoarse[(size_t)gr * W + gc] * FD_FS_Q25);
    }
            __syncthreads();

            /* Pass 1: O(1) vertical +1/-1 slide over sh0 (window 2Rp+1); each ty owns a
             * contiguous sub-strip of K rows, step=(K+7)/8. sh1 holds Q25 means. */
            const int step = (K + 7) / 8;
            const int r_beg = ty * step;
            const int r_end = (ty + 1) * step < K ? (ty + 1) * step : K;
            if (r_beg < r_end) {
                uint32_t acc = 0u;                            /* window rows r_beg..r_beg+2Rp */
                for (int d = 0; d <= 2 * Rp; ++d) acc += sh0[(r_beg + d) * TX + tx];
                for (int r = r_beg; r < r_end; ++r) {
                    sh1[r * TX + tx] = __float2uint_rn((float)acc * invn_p);   /* Q25 mean */
                    if (r + 1 < r_end) {                      /* O(1) slide to row r+1 */
                        acc += sh0[(r + 1 + 2 * Rp) * TX + tx];
                        acc -= sh0[r * TX + tx];
                    }
                }
            }
            __syncthreads();

            const int cy0 = ty * 4;                           /* pass 2: 4 rows/thread */
    for (int k = 0; k < 4; ++k) {
        const int cy = cy0 + k;                               /* tile-local row index */
        const int gi = i0 + cy, gx = x0 + tx;
        uint32_t acc_f = 0u;
        for (int d = -Rp; d <= Rp; ++d) acc_f += sh_f[(cy + d + Rp) * TX + tx];
        const float Lfine = (float)acc_f * invn_p_q25;
        uint32_t acc_c = 0u;
        for (int d = -Rv; d <= Rv; ++d)
            acc_c += sh1[(fd_fs_clampi(gi + d, 0, H - 1) - k_lo) * TX + tx];
        const float Lcoarse = (float)acc_c * invn_v_q25;

        if (gi < H && gx < W) {
            const size_t i = (size_t)gi * W + gx;
            const size_t g3 = i * 3u;

            /* Exact 0-ULP passthrough: protect lock OR opacity <= 0. Bitwise copy
             * of the original 3 channels when dst differs from src. */
            int passthru = cfg.opacity <= 0.0f ? 1 : 0;
            if (!passthru && prot != NULL) {
                const float pv = prot[i];
                if (isfinite(pv) && pv >= cfg.protect_thresh) passthru = 1;
            }
            if (passthru) {
                if (dst != src) {                             /* exact bitwise passthrough */
                    const uint32_t* su = (const uint32_t*)src;
                    uint32_t* du = (uint32_t*)dst;
                    du[g3 + 0] = su[g3 + 0]; du[g3 + 1] = su[g3 + 1]; du[g3 + 2] = su[g3 + 2];
                }
                continue;
            }

            float sm = 0.0f;                                  /* sanitized skin mask value */
            if (skin != NULL) {
                const float sv = skin[i];
                sm = isfinite(sv) ? fd_fs_clamp01(sv) : 0.0f;
            }

            const float Ls = Lsrc[i];
            const float High = Ls - Lfine;                    /* natural pores & eyelashes */
            const float Mid  = Lfine - Lcoarse;               /* contour relief */

            const float eff_mid_gain = cfg.mid_clarity * (1.0f - sm + sm * cfg.skin_mid_scale);
            float delta_mid = Mid * eff_mid_gain;             /* hard clamp vs edge haloing */
            delta_mid = fminf(fmaxf(delta_mid, -cfg.halo_clamp), cfg.halo_clamp);

            float Lnew = Lcoarse + Mid + delta_mid            /* Low + Mid (+ clamped boost) */
                       - cfg.low_smooth * sm * Mid * 0.5f    /* extra-smooth Low blotch blend */
                       + High * cfg.high_gain;               /* untouched 1.0x pores at gain=1 */
            Lnew = fd_fs_clamp01(Lnew);

            for (int c = 0; c < 3; ++c) {                     /* proportional RGB rescale */
                const float cv = fd_fs_chan(src[g3 + c], cfg.input_is_linear);
                float tgt;
                if (Ls >= 1e-3f) tgt = cv * (Lnew / fmaxf(Ls, 1e-5f));   /* proportional */
                else             tgt = cv + (Lnew - Ls);                 /* additive near black */
                float outv = cv + cfg.opacity * (tgt - cv);              /* opacity blend */
                outv = fd_fs_clamp01(outv);                              /* clamp [0,1] */
                if (!cfg.input_is_linear) outv = fd_fs_linear_to_srgb(outv); /* re-encode sRGB output */
                dst[g3 + c] = fd_fs_clamp01(outv);                        /* clamp [0,1] */
            }
        }
    }
            __syncthreads();                                  /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_fs_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* Exact workspace requirement: 4 float planes of W*H elements. 0 on invalid/overflow. */
static size_t fd_fs_workspace_required(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    size_t n = 0;
    if (!fd_fs_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return 0;
    size_t r = 0;
    if (!fd_fs_mul_ok(n, 4u * sizeof(float), &r)) return 0;   /* 4 planes x 4 bytes */
    return r;
}

static int fd_fs_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    /* Address-range wrap guard: an end pointer that would wrap treats the range
     * as overlapping everything (fail-closed rejection). */
    if (asize > UINTPTR_MAX - as || bsize > UINTPTR_MAX - bs) return 1;
    uintptr_t ae = as + asize, be = bs + bsize;
    return as < be && bs < ae;
}

static int fd_fs_cfg_valid(const FditFreqSepConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->pore_radius >= 1 && c->pore_radius <= 8)) return 0;
    if (!(c->volume_radius > c->pore_radius && c->volume_radius <= 32)) return 0;
    if (!(c->low_smooth >= 0.0f && c->low_smooth <= 1.0f)) return 0;
    if (!(c->mid_clarity >= -1.0f && c->mid_clarity <= 2.0f)) return 0;
    if (!(c->high_gain >= 0.0f && c->high_gain <= 2.0f)) return 0;
    if (!(c->halo_clamp >= 0.02f && c->halo_clamp <= 0.50f)) return 0;
    if (!(c->skin_mid_scale >= 0.0f && c->skin_mid_scale <= 1.5f)) return 0;
    if (!(c->opacity >= 0.0f && c->opacity <= 1.0f)) return 0;
    if (!(c->protect_thresh >= 0.5f && c->protect_thresh <= 1.0f)) return 0;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return 0;
    if (c->reserved0 != 0 || c->reserved1 != 0) return 0;
    return 1;
}

static unsigned fd_fs_grid_for(size_t items) {
    size_t g = (items + FD_FS_BLOCK - 1) / FD_FS_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_freq_sep_default_config(FditFreqSepConfig* out_cfg) {
    if (out_cfg == NULL) return;                    /* NULL-safe no-op */
    out_cfg->pore_radius = 3;                       /* preserves natural pores */
    out_cfg->volume_radius = 16;                    /* 3D contour relief */
    out_cfg->low_smooth = 0.0f;
    out_cfg->mid_clarity = 0.35f;
    out_cfg->high_gain = 1.0f;                      /* exact untouched pores */
    out_cfg->halo_clamp = 0.12f;
    out_cfg->skin_mid_scale = 0.55f;                /* sculpted yet smooth */
    out_cfg->opacity = 1.0f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->input_is_linear = 0;
    out_cfg->reserved0 = 0;
    out_cfg->reserved1 = 0;
}

FDIT_API size_t fdit_freq_sep_workspace_bytes(int32_t width, int32_t height) {
    return fd_fs_workspace_required(width, height);
}

FDIT_API int32_t fdit_freq_sep_apply_rgb_f32(const float* d_src_rgb_hwc,
                                             const float* d_skin_mask_opt,
                                             const float* d_protect_mask_opt,
                                             float* d_dst_rgb_hwc,
                                             float* d_workspace_f32,
                                             size_t workspace_bytes,
                                             int32_t width,
                                             int32_t height,
                                             const FditFreqSepConfig* cfg,
                                             cudaStream_t stream) {
    /* -1: NULL required pointers (skin/protect are optional). */
    if (d_src_rgb_hwc == NULL || d_dst_rgb_hwc == NULL || cfg == NULL)
        return -1;

    /* -2: dims / overflow. */
    if (width <= 0 || height <= 0) return -2;
    size_t n = 0;
    if (!fd_fs_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;

    /* -2: config ranges (NaN/Inf rejected by the same tests). */
    if (!fd_fs_cfg_valid(cfg)) return -2;

    /* Exact workspace requirement (>0 since dims are valid; 0 => overflow). */
    size_t req = fd_fs_workspace_required(width, height);
    if (req == 0) return -2;

    /* -2: RGB byte counts must not overflow either. */
    {
        size_t sbytes = 0, dbytes = 0;
        if (!fd_fs_mul_ok(n, 3u * sizeof(float), &sbytes)) return -2;
        if (!fd_fs_mul_ok(n, 3u * sizeof(float), &dbytes)) return -2;
    }

    /* -2: workspace must be present and at least the exact requirement. */
    if (d_workspace_f32 == NULL || workspace_bytes < req) return -2;

    /* Plane byte ranges for alignment + overlap checks:
     * [src(3n), dst(3n), skin?(n), protect?(n), workspace(req)]. */
    const void* ptrs[5]; size_t psizes[5]; int nptrs = 0;
    ptrs[nptrs] = d_src_rgb_hwc;      psizes[nptrs++] = n * 3u * sizeof(float);
    ptrs[nptrs] = d_dst_rgb_hwc;      psizes[nptrs++] = n * 3u * sizeof(float);
    if (d_skin_mask_opt != NULL) { ptrs[nptrs] = d_skin_mask_opt; psizes[nptrs++] = n * sizeof(float); }
    if (d_protect_mask_opt != NULL) { ptrs[nptrs] = d_protect_mask_opt; psizes[nptrs++] = n * sizeof(float); }
    ptrs[nptrs] = d_workspace_f32;    psizes[nptrs] = req; ++nptrs;

    for (int i = 0; i < nptrs; ++i) {
        if (((uintptr_t)ptrs[i] & (uintptr_t)3u) != 0u) return -2;   /* misaligned (<4B) */
    }

    const int ws_i = nptrs - 1;                     /* workspace entry index */
    for (int i = 0; i < nptrs - 1; ++i) {           /* every input/out vs workspace */
        if (fd_fs_ranges_overlap(ptrs[i], psizes[i], ptrs[ws_i], psizes[ws_i])) return -2;
    }

    /* Output-vs-inputs: EXACT in-place dst==src is allowed (luma L_src is
     * extracted into the workspace before any destination write), but ANY other
     * output aliasing — including partial overlaps with src/skin/protect — is
     * rejected. Entry indices: src=0, dst=1 always. */
    {
        int dst_i = 1;                              /* dst is always index 1 here */
        for (int i = 0; i < nptrs - 1; ++i) {       /* every plane except workspace(last) */
            if (i == dst_i) continue;
            if (i == 0 && ptrs[dst_i] == ptrs[0]) continue;   /* exact in-place only */
            if (fd_fs_ranges_overlap(ptrs[dst_i], psizes[dst_i], ptrs[i], psizes[i])) return -2;
        }
    }

    /* Plane schedule inside the caller workspace (4 planes of n floats):
     *   [0]=L_src luma     [1]=L_tmp scratch     [2]=L_fine     [3]=L_coarse.
     * Race-free per launch: H/V boxes always read one plane and write another. */
    float* ws      = d_workspace_f32;
    float* L_src   = ws;             float* L_tmp   = ws + n;
    float* L_fine  = ws + 2 * n;     float* L_coarse = ws + 3 * n;

    const int Rp = cfg->pore_radius;      /* validated [1,8] */
    const int Rv = cfg->volume_radius;    /* validated (Rp,32] */

    /* Dynamic per-call legacy toggle: getenv on EVERY call, never cached.
     * FDIT_FREQ_SEP_LEGACY=1 runs the verbatim legacy 6-launch path; anything
     * else takes the Wave FD-W30n Speed-of-Light 2-kernel cascaded path. */
    const char* fs_legacy_env = getenv("FDIT_FREQ_SEP_LEGACY");
    const int legacy_path = (fs_legacy_env != NULL && strcmp(fs_legacy_env, "1") == 0);

    if (!legacy_path) {
        /* Opacity == 0.0f fast path: exact 0-ULP bitwise passthrough of all
         * 3n floats (NaN payloads included), 100% CUDA-Graph safe. */
        if (cfg->opacity == 0.0f) {
            if (d_dst_rgb_hwc == d_src_rgb_hwc) return 0;     /* in-place no-op */
            cudaError_t me = cudaMemcpyAsync(d_dst_rgb_hwc, d_src_rgb_hwc,
                                             n * 3u * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream);
            return me == cudaSuccess ? 0 : -3;
        }

        /* SoL: TWO O(1) kernel launches replace the legacy six.
         * Kernel 1 writes L_src, h_fine (=H_Rp(L_src)) and h_coarse
         * (=H_Rv(H_Rp(L_src))) into workspace planes [0],[2],[3]; kernel 2
         * runs both vertical cascades and the exact reconstruction. */
        unsigned gxh = (unsigned)(((size_t)width + FD_FS_SOL_TJ - 1) / FD_FS_SOL_TJ);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        unsigned gxv = (unsigned)(((size_t)width + FD_FS_SOL_TX - 1) / FD_FS_SOL_TX);
        unsigned gyv = (unsigned)((size_t)height + FD_FS_SOL_TY - 1) / FD_FS_SOL_TY;
        if (gxh > 65535u) gxh = 65535u;
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const int Kmax_v = height < FD_FS_SOL_TY + 2 * Rv ? height : FD_FS_SOL_TY + 2 * Rv;
        const int Nfmax_v = FD_FS_SOL_TY + 2 * Rp;
        const int N0max_v = Kmax_v + 2 * Rp;
        const size_t smem_v = ((size_t)Nfmax_v + (size_t)N0max_v + (size_t)Kmax_v)
                              * (size_t)FD_FS_SOL_TX * sizeof(uint32_t);   /* <= 32 KiB */
        const dim3 gh(gxh, gyh), gv(gxv, gyv), blk_v(FD_FS_SOL_TX, FD_FS_SOL_TY / 4);

        fd_fs_h_cascade_sol<<<gh, FD_FS_BLOCK, 0, stream>>>(
            d_src_rgb_hwc, L_src, L_fine, L_coarse, width, height, Rp, Rv, cfg->input_is_linear);
        fd_fs_v_cascade_recon_sol<<<gv, blk_v, smem_v, stream>>>(
            d_src_rgb_hwc, L_src, L_fine, L_coarse,
            d_skin_mask_opt, d_protect_mask_opt, d_dst_rgb_hwc, width, height, Rp, Rv, *cfg);

        cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : -3;
    }

    /* int64-safe tile counts; grid dims capped at 65535 — kernels' tile stride
     * loops cover the remainder. */
    unsigned gxh = (unsigned)(((size_t)width + FD_FS_TILE_H - 1) / FD_FS_TILE_H);
    unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
    unsigned gxv = (unsigned)(((size_t)width + FD_FS_TILE_X - 1) / FD_FS_TILE_X);
    unsigned gyv = (unsigned)(((size_t)height + FD_FS_TILE_Y - 1) / FD_FS_TILE_Y);
    if (gxh > 65535u) gxh = 65535u;
    if (gxv > 65535u) gxv = 65535u;
    if (gyv > 65535u) gyv = 65535u;
    const size_t sm_h = ((size_t)FD_FS_TILE_H + 2u * (size_t)Rv) * sizeof(float);
    const size_t sm_v = ((size_t)FD_FS_TILE_Y + 2u * (size_t)Rv)
                        * (size_t)FD_FS_TILE_X * sizeof(float);
    const dim3 gh(gxh, gyh), gv(gxv, gyv);

    fd_fs_sanitize_kernel<<<fd_fs_grid_for(n), FD_FS_BLOCK, 0, stream>>>(
        d_src_rgb_hwc, L_src, width, height, cfg->input_is_linear);

    /* b) pore_radius blur: L_src -> L_tmp (H) -> L_fine (V). */
    fd_fs_box_h_kernel<<<gh, FD_FS_BLOCK, sm_h, stream>>>(L_src, L_tmp, width, height, Rp);
    fd_fs_box_v_kernel<<<gv, FD_FS_BLOCK, sm_v, stream>>>(L_tmp, L_fine, width, height, Rp);

    /* c) volume_radius blur: L_fine -> L_tmp (H) -> L_coarse (V). */
    fd_fs_box_h_kernel<<<gh, FD_FS_BLOCK, sm_h, stream>>>(L_fine, L_tmp, width, height, Rv);
    fd_fs_box_v_kernel<<<gv, FD_FS_BLOCK, sm_v, stream>>>(L_tmp, L_coarse, width, height, Rv);

    /* e) band decomposition + clarity reconstruction into dst. */
    fd_fs_reconstruct_kernel<<<fd_fs_grid_for(n), FD_FS_BLOCK, 0, stream>>>(
        d_src_rgb_hwc, L_src, L_fine, L_coarse,
        d_skin_mask_opt, d_protect_mask_opt, d_dst_rgb_hwc, width, height, *cfg);

    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : -3;
}
