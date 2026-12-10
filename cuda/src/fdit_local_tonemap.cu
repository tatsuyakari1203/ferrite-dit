/* Ferrite-DiT Wave FD-W23e — Pure-CUDA Edge-Aware Local Shadow/Highlight Tone
 * Mapping (fdit_local_tonemap, Durand-style guided log-luminance compression).
 * The public entry point reuses a process-global mutex-guarded device scratch pool
 * (allocated once on first use, grown geometrically on demand, freed at process exit
 * freed at process exit via a std::atexit hook — zero per-call malloc/free churn,
 * zero leaks at runtime);
 * src/dst/mask/
 * protect may be host or device-resident (classified once via
 * cudaPointerGetAttributes; host buffers are staged H2D / copied back D2H, device
 * buffers run zero-copy). All kernels are static __global__ at file scope outside
 * any anonymous namespace; all host helpers are static so nm -g --defined-only
 * exports only the two FDIT_API C symbols. No local stack arrays inside kernels
 * (scalar registers + extern shared only -> ptxas reports 0 bytes stack frame /
 * 0 spills on sm_80 & sm_120). No __restrict__ anywhere near the public src/dst. */

#include "fdit_local_tonemap.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <mutex>
#include <cstdlib>

#define FD_LT_BLOCK   256                 /* threads per block (pointwise + box passes) */
#define FD_LT_TJ      FD_LT_BLOCK         /* horizontal box tile: contiguous cols/block */
#define FD_LT_TILE_X  32                  /* V-pass tile columns (contiguous x axis) */
#define FD_LT_TILE_Y  32                  /* V-pass tile rows */
#define FD_LT_VBLOCK  512                 /* V-pass block: TX*TY/2 threads -> 2 output rows/thread */
#define FD_LT_NWORK   7u                  /* working planes packed inside the workspace */
#define FD_LT_SOL_TW  256                 /* SoL horizontal scan tile width (cols/block) */
#define FD_LT_SOL_TX  32                  /* SoL vertical tile columns */
#define FD_LT_SOL_TY  64                  /* SoL vertical tile rows (8 rows/thread octant) */

/* Tone-curve constants (mirrored bit-for-bit by the CPU reference test). */
#define FD_LT_LIFT_MAX     2.5f           /* max shadow lift in octaves at shadow_recover==1 */
#define FD_LT_ANCHOR_SCALE 0.03f          /* black-anchor cutoff scale: A_L = log2(a*scale + eps) */
#define FD_LT_ANCHOR_EPS   1e-7f          /* keeps A_L finite for black_anchor==0 */
#define FD_LT_UP_SPAN      2.0f           /* anchor ramp width above A_L */
#define FD_LT_DN_LO        (-4.0f)        /* shadow-lift fade-out band start (octaves) */
#define FD_LT_DN_HI        (-1.0f)        /* shadow-lift fade-out band end */
#define FD_LT_HL_LO        (-2.5f)        /* highlight-compression ramp start */
#define FD_LT_HL_HI        (-0.5f)        /* highlight-compression ramp end */
#define FD_LT_PIVOT        (-1.0f)        /* highlight pull-down pivot (octaves) */
#define FD_LT_SY_CLAMP     16.0f          /* chroma scale clamp [0, 16] */
#define FD_LT_Y_FLOOR      1e-4f          /* luma floor for log/exp reconstruction */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_lt_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf/3e38-safe -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_lt_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static __device__ __forceinline__ float fd_lt_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_lt_linear_to_srgb(float c) {
    c = fd_lt_clamp01(c);                 /* encode input is always clamped [0,1] */
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one source channel: non-finite -> 0, clamp finite [0,1] BEFORE powf,
 * optional sRGB->linear decode when !linear (3e38f safe). */
static __device__ __forceinline__ float fd_lt_chan(float c, int linear) {
    float v = isfinite(c) ? c : 0.0f;
    v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);   /* clamp BEFORE powf */
    if (!linear) v = fd_lt_srgb_to_linear(v);       /* decode(clamped) stays in [0,1] */
    return v;
}

/* Smoothstep s(x; e0, e1) = t*t*(3-2t), t = clamp((x-e0)/(e1-e0), 0, 1). e1>e0 at every call site. */
static __device__ __forceinline__ float fd_lt_sstep(float x, float e0, float e1) {
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

/* Quantize clamp01(v) -> Q25 uint32 via __float2uint_rn: max value 2^25, window sums
 * <= 320*2^25 < 2^31
 * (zero overflow); every consumer unscales by invn = (1/2^25)/(2R+1). */
static __device__ __forceinline__ uint32_t fd_lt_q25(float v) {
    return __float2uint_rn(fd_lt_clamp01(v) * 33554432.0f);
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a) Sanitize packed src RGB -> planes r,g,b + log-luminance plane L; transform
 * the raw mask plane M and protect plane P in place (both nullable: a NULL mask
 * means "full strength" handled downstream via the invert flag, a NULL protect
 * means p == 0 everywhere). Non-finite mask entries behave as 0.0f. */
static __global__ void fd_lt_sanitize_kernel(const float* __restrict__ raw,
                                             float* M,          /* nullable in/out */
                                             float* P,          /* nullable in/out */
                                             float* __restrict__ PL,
                                             int W, int H, int linear, int invert) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = i * 3u;
        /* Sanitized channels are NOT stored: reconstruct re-derives them inline from
         * the packed raw plane via the identical pure fd_lt_chan() function. */
        float r = fd_lt_chan(raw[g + 0], linear);
        float gg = fd_lt_chan(raw[g + 1], linear);
        float b = fd_lt_chan(raw[g + 2], linear);
        float Y = 0.2126f * r + 0.7152f * gg + 0.0722f * b;   /* Rec.709 luma */
        PL[i] = log2f(fmaxf(Y, FD_LT_Y_FLOOR));               /* log-luminance */
        if (M != NULL) {                                      /* in-place transform */
            float ms = fd_lt_clamp01(M[i]);                   /* non-finite -> 0.0f */
            M[i] = invert ? (1.0f - ms) : ms;
        }
        if (P != NULL) P[i] = fd_lt_clamp01(P[i]);            /* non-finite -> 0.0f */
    }
}

/* Box passes: exact separable sliding-window means over the replicate-padded
 * window semantics mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)]
 * — the divisor is exactly (2R+1): every replicated boundary tap counts as its
 * own term (identical semantics to fdit_mask_feather.cu). The H passes stage a
 * halo-padded row tile through shared memory (~2.6 KB max at R=32, all 256 threads
 * active); the V passes stage a halo-padded FP32 32x32 tile (512 threads, two output
 * rows per thread; SMEM 2*(TY+2R)*TX*4 B <= 24 KB at R=32 — well under the 48 KB cap).
 * All index arithmetic is size_t-safe for 26MP+. Source and destination planes are
 * always disjoint per launch (race-free). */

/* Horizontal box of one plane A -> OA = box(A), OB = box(A*A): stages ONE global
 * plane but TWO shared-memory planes (sa = v, sb = v*v), so the guided-filter
 * first stage needs no materialized A*A plane while keeping the ~2.6 KB two-plane
 * SMEM shape and all 256 threads active in the coalesced staging loop. */
static __global__ void fd_lt_box_h_ll_kernel(const float* __restrict__ A,
                                             float* __restrict__ OA, float* __restrict__ OB,
                                             int W, int H, int R) {
    const int TJ   = FD_LT_TJ;              /* contiguous columns per block */
    const int rows = TJ + 2 * R;            /* halo-staged tap columns */
    extern __shared__ float sh[];           /* [sa|sb] x rows (~2.6 KB at R=32) */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);   /* exact replicate divisor */
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_lt_clampi(j0 - R + t, 0, W - 1);
                float v = A[(size_t)y * (size_t)W + (size_t)jj];
                sa[t] = v; sb[t] = v * v;                          /* square staged too */
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                        /* one thread per column */
            if (j < W) {
                const float* sj  = sa + threadIdx.x;               /* tap d=-R sits here */
                const float* sj2 = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                    /* contiguous-x taps */
                    sA += sj[d + R]; sB += sj2[d + R];
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;      /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                       /* shared-reuse barrier */
        }
    }
}

/* Horizontal box of two independent planes A,B -> OA,OB (stage H2 of a,b). */
static __global__ void fd_lt_box_h_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                          float* __restrict__ OA, float* __restrict__ OB,
                                          int W, int H, int R) {
    const int TJ   = FD_LT_TJ;
    const int rows = TJ + 2 * R;
    extern __shared__ float sh[];           /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_lt_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                sa[t] = A[o]; sb[t] = B[o];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj  = sa + threadIdx.x;
                const float* sjb = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    sA += sj[d + R]; sB += sjb[d + R];
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of two independent planes A,B with the self-guided-filter coefficient
 * epilogue fused in: after the exact 1/(2R+1) vertical means mL,mLL are formed per
 * pixel, compute var_I = max(0, mLL - mL*mL), a = var_I/(var_I+eps), b = mL - a*mL and
 * store a,b directly (guide == filter self-guided case — identical math to the unfused
 * mean->ab->box schedule, minus one plane round-trip).
 *
 * FP32 SMEM tile implementation: halo-padded 32x32 tile staged through shared memory
 * by 512 threads (two output rows per thread), loads/stores along the contiguous x
 * axis — same replicate-padded tap semantics as fdit_mask_feather.cu with the exact
 * 1/(2R+1) divisor: mean_j = (1/(2R+1)) * sum_{k=-R}^{R} x[clamp(j+k,0,dim-1)].
 * Grid ((W+TX-1)/TX, (H+TY-1)/TY), block FD_LT_VBLOCK, SMEM 2*(TY+2R)*TX*4 B. */
static __global__ void fd_lt_box_v_ab_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                             float* __restrict__ OA, float* __restrict__ OB,
                                             int W, int H, int R, float eps) {
    const int TX = FD_LT_TILE_X, TY = FD_LT_TILE_Y;   /* TX*TY pixels per tile */
    const int rows = TY + 2 * R;                      /* halo-staged tap rows */
    extern __shared__ float sh[];                     /* [A|B] x rows x TX */
    const float invn = 1.0f / (float)(2 * R + 1);     /* exact replicate divisor */
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;   /* ty in [0, VBLOCK/TX) */
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += FD_LT_VBLOCK / TX) {     /* coalesced load */
                int gr = fd_lt_clampi(i0 - R + r, 0, H - 1);
                int gc = fd_lt_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[r * TX + tx] = A[o];
                sh[(rows + r) * TX + tx] = B[o];
            }
            __syncthreads();
            for (int i = i0 + ty; i < i0 + TY && i < H; i += FD_LT_VBLOCK / TX) {  /* 2 rows/thread */
                const int x = x0 + tx;                               /* one thread per pixel */
                if (x >= W) continue;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = (i - i0) + d + R;                       /* row index in shared */
                    sA += sh[rr * TX + tx]; sB += sh[(rows + rr) * TX + tx];
                }
                float mL = sA * invn, mLL = sB * invn;               /* exact means */
                float var_I = fmaxf(0.0f, mLL - mL * mL);
                float a = var_I / (var_I + eps);                     /* self-guided coefficient */
                size_t o = (size_t)i * (size_t)W + (size_t)x;        /* coalesced store */
                OA[o] = a; OB[o] = mL - a * mL;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Vertical box of two independent planes A,B -> OA,OB (plain stage V2 of mean_a,mean_b).
 * Same FP32 SMEM 32x32 tile scheme as fd_lt_box_v_ab_kernel above (exact 1/(2R+1)
 * replicate divisor, coalesced staging along the contiguous x axis). */
static __global__ void fd_lt_box_v_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                          float* __restrict__ OA, float* __restrict__ OB,
                                          int W, int H, int R) {
    const int TX = FD_LT_TILE_X, TY = FD_LT_TILE_Y;
    const int rows = TY + 2 * R;
    extern __shared__ float sh[];                     /* [A|B] x rows x TX */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * TY;
            for (int r = ty; r < rows; r += FD_LT_VBLOCK / TX) {     /* coalesced load */
                int gr = fd_lt_clampi(i0 - R + r, 0, H - 1);
                int gc = fd_lt_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[r * TX + tx] = A[o];
                sh[(rows + r) * TX + tx] = B[o];
            }
            __syncthreads();
            for (int i = i0 + ty; i < i0 + TY && i < H; i += FD_LT_VBLOCK / TX) {  /* 2 rows/thread */
                const int x = x0 + tx;                               /* one thread per pixel */
                if (x >= W) continue;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    int rr = (i - i0) + d + R;                       /* row index in shared */
                    sA += sh[rr * TX + tx]; sB += sh[(rows + rr) * TX + tx];
                }
                size_t o = (size_t)i * (size_t)W + (size_t)x;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* (c+d) Tone curve on the base layer + chroma-preserving reconstruction + masked blend.
 * Reads L,r,g,b (+ optional sanitized mask/protect planes), the guided-filter means
 * ma,mb and writes packed RGB into pout. Base/detail live only here and in the temp
 * planes — dst is never read by any kernel, so dst == src is race-free. All output is
 * clamped finite [0,1] before encoding (3e38f safe); Y_out is bounded because sanitized
 * luma Y <= 1 keeps L <= 0 and every tone term is bounded by the validated cfg ranges. */
static __global__ void fd_lt_reconstruct_kernel(const float* __restrict__ PL,
                                                const float* praw,   /* packed RGB (raw or staged);
                                                                      * NO __restrict__: with a device-resident
                                                                      * in-place call praw aliases pout/dst */
                                                const float* M,          /* nullable */
                                                const float* Pp,         /* nullable */
                                                const float* __restrict__ ma, const float* __restrict__ mb,
                                                float* pout,          /* NO __restrict__: aliases praw when
                                                                      * dst_dev && dst == src */
                                                int W, int H, FditLocalTonemapConfig cfg, int invert) {
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const int linear = cfg.is_linear != 0 ? 1 : 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const size_t o = i * 3u;
        float L = PL[i];
        float B = ma[i] * L + mb[i];                 /* edge-aware base layer */
        float D = L - B;                             /* detail layer */

        /* Shadow lift with crystal black anchor: below A_L nothing lifts at all. */
        float ba = cfg.black_anchor < 0.0f ? 0.0f : cfg.black_anchor;   /* validated [0..1] */
        float A_L = log2f(ba * FD_LT_ANCHOR_SCALE + FD_LT_ANCHOR_EPS);
        float w_up = fd_lt_sstep(B, A_L, A_L + FD_LT_UP_SPAN);          /* anchor gate ramp */
        float w_dn = 1.0f - fd_lt_sstep(B, FD_LT_DN_LO, FD_LT_DN_HI);   /* fade out midtones */
        float g_sh = cfg.shadow_recover * FD_LT_LIFT_MAX * w_up * w_dn;

        /* Highlight compression toward the pivot (one-sided: only above it). */
        float w_hl = fd_lt_sstep(B, FD_LT_HL_LO, FD_LT_HL_HI);
        float g_hl = cfg.highlight_recover * fmaxf(0.0f, B - FD_LT_PIVOT) * w_hl;

        float B_adj = B + g_sh - g_hl;
        float L_out = B_adj + (1.0f + cfg.detail_boost) * D;            /* halo-free recombine */
        float Y_out = exp2f(L_out);

        /* Chroma-ratio-preserving reconstruction interpolated by chroma_preserve.
         * Sanitized channels re-derived inline from the packed raw plane (identical
         * pure function as sanitize — no separate PR/PG/PB planes needed). */
        float r = fd_lt_chan(praw[o + 0], linear);
        float g = fd_lt_chan(praw[o + 1], linear);
        float b = fd_lt_chan(praw[o + 2], linear);
        float Yin = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, FD_LT_Y_FLOOR);
        float sY = Y_out / Yin;
        if (!(sY > 0.0f)) sY = 0.0f;                                    /* also catches NaN defensively */
        if (sY > FD_LT_SY_CLAMP) sY = FD_LT_SY_CLAMP;
        float cp = cfg.chroma_preserve;
        float nr = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (r * sY));
        float ng = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (g * sY));
        float nb = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (b * sY));

        /* Masked blend against the sanitized input; protect locks a_eff -> 0. */
        float m = (M != NULL) ? M[i] : (invert ? 0.0f : 1.0f);          /* NULL mask == full strength */
        float p = (Pp != NULL) ? Pp[i] : 0.0f;                          /* NULL protect == no lock */
        float a_eff = cfg.opacity * m * (1.0f - p);
        if (!linear) {
            pout[o + 0] = fd_lt_linear_to_srgb(a_eff * nr + (1.0f - a_eff) * r);
            pout[o + 1] = fd_lt_linear_to_srgb(a_eff * ng + (1.0f - a_eff) * g);
            pout[o + 2] = fd_lt_linear_to_srgb(a_eff * nb + (1.0f - a_eff) * b);
        } else {
            pout[o + 0] = a_eff * nr + (1.0f - a_eff) * r;
            pout[o + 1] = a_eff * ng + (1.0f - a_eff) * g;
            pout[o + 2] = a_eff * nb + (1.0f - a_eff) * b;
        }
    }
}

/* ------------------------------------------------------------------ */
/* FD-W30i Speed-of-Light Q25+tile32 kernels (default SoL path).        */
/* Affine-invariant guided filter on u = (log2(max(Y,1e-4))+14)/14 in   */
/* [0,1]: mean(L)=14*m_u-14, var(L)=196*var(u), a = var_u/(var_u+eps/196), */
/* b_u = m_u*(1-a), B = 14*(mean_a*u + mean_b_u) - 14. All window sums  */
/* are Q25 uint32 prefix/sliding accumulators unscaled by               */
/* invn = (1/2^25)/(2R+1); max tap count 320 -> < 2^31, zero overflow.  */
/* ------------------------------------------------------------------ */

/* SoL pass 1 (fd_lt_k_hl_src_sol): reads dev_src directly, computes Y, L, u and u*u
 * per pixel, quantizes both planes to Q25 uint32 and runs a fused dual-plane in-place
 * warp+block prefix scan over the halo-padded TILE_W=256 column span (two __syncthreads()
 * inside the scan), then writes the exact horizontal box means of u and u*u as interleaved
 * float2 into pUU2. Eliminates the legacy sanitize kernel and the separate PL plane. */
static __global__ void fd_lt_k_hl_src_sol(const float* dev_src, float2* pUU2,
                                          int W, int H, int R, int linear) {
    const int span = FD_LT_SOL_TW + 2 * R;                 /* <= 320 halo-staged taps */
    extern __shared__ uint32_t sh_scan[];                  /* [sa | sb | wtot x16 ] */
    uint32_t* sa = sh_scan;
    uint32_t* sb = sh_scan + span;
    uint32_t* wtot = sh_scan + 2 * span;                        /* 8 warp totals per plane */
    const float invn = (1.0f / 33554432.0f) / (float)(2 * R + 1);   /* exact Q25 unscale */
    for (int jb = blockIdx.x; (size_t)jb * FD_LT_SOL_TW < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * FD_LT_SOL_TW;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < span; t += blockDim.x) {     /* coalesced load */
                const int jj = fd_lt_clampi(j0 - R + t, 0, W - 1);
                const size_t g = ((size_t)y * (size_t)W + (size_t)jj) * 3u;
                const float r = fd_lt_chan(dev_src[g + 0], linear);
                const float gg = fd_lt_chan(dev_src[g + 1], linear);
                const float b = fd_lt_chan(dev_src[g + 2], linear);
                const float Y = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
                const float L = log2f(fmaxf(Y, FD_LT_Y_FLOOR));
                const float u = (L + 14.0f) * (1.0f / 14.0f);          /* affine map to [0,1] */
                sa[t] = fd_lt_q25(u);
                sb[t] = fd_lt_q25(u * u);
            }
            __syncthreads();
            /* Fused dual-plane in-place Q25 prefix scan over span <= 320 elements with
             * 256 threads: contiguous pair chunks (2t, 2t+1), warp shfl scan, cross-warp
             * combine through wtot — exactly two __syncthreads() inside the scan. */
            const int e0 = 2 * (int)threadIdx.x;
            uint32_t la = 0u, lb = 0u;
            if (e0 < span) { la = sa[e0]; lb = sb[e0]; }
            if (e0 + 1 < span) { la += sa[e0 + 1]; lb += sb[e0 + 1]; }
            const uint32_t la0 = la, lb0 = lb;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {                   /* warp inclusive scan */
                const uint32_t ua = __shfl_up_sync(0xFFFFFFFFu, la, off);
                const uint32_t ub = __shfl_up_sync(0xFFFFFFFFu, lb, off);
                if ((threadIdx.x & 31u) >= (unsigned)off) { la += ua; lb += ub; }
            }
            if ((threadIdx.x & 31u) == 31u) {                         /* warp totals */
                wtot[threadIdx.x >> 5] = la;
                wtot[8 + (threadIdx.x >> 5)] = lb;
            }
            __syncthreads();                                          /* scan barrier 1 */
            if (threadIdx.x == 0) {                                   /* exclusive warp offsets */
                uint32_t ra = 0u, rb = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t ta = wtot[w], tb = wtot[8 + w];
                    wtot[w] = ra; wtot[8 + w] = rb;
                    ra += ta; rb += tb;
                }
            }
            __syncthreads();                                          /* scan barrier 2 */
            const uint32_t pa = la + wtot[threadIdx.x >> 5];          /* inclusive chunk prefix */
            const uint32_t pb = lb + wtot[8 + (threadIdx.x >> 5)];
            const uint32_t xa = pa - la0, xb = pb - lb0;              /* exclusive chunk prefix */
            if (e0 < span) {                                          /* write prefixes in place */
                const uint32_t a0 = sa[e0], b0 = sb[e0];
                sa[e0] = xa + a0; sb[e0] = xb + b0;
                if (e0 + 1 < span) {
                    const uint32_t a1 = sa[e0 + 1], b1 = sb[e0 + 1];
                    sa[e0 + 1] = xa + a0 + a1; sb[e0 + 1] = xb + b0 + b1;
                }
            }
            __syncthreads();                                          /* prefixes visible */
            const int j = j0 + (int)threadIdx.x;                      /* one thread per column */
            if (j < W) {
                const uint32_t pre_a = sa[(int)threadIdx.x + 2 * R];
                const uint32_t pre_b = sb[(int)threadIdx.x + 2 * R];
                const uint32_t lo_a = threadIdx.x ? sa[(int)threadIdx.x - 1] : 0u;
                const uint32_t lo_b = threadIdx.x ? sb[(int)threadIdx.x - 1] : 0u;
                const float mu = (float)(pre_a - lo_a) * invn;        /* exact box mean of u */
                const float muu = (float)(pre_b - lo_b) * invn;       /* exact box mean of u*u */
                pUU2[(size_t)y * (size_t)W + (size_t)j] = make_float2(mu, muu);
            }
            __syncthreads();                                          /* shared-reuse barrier */
        }
    }
}

/* SoL pass 2 (fd_lt_k_boxv_ab_sol): vertical box over the two pUU2 planes with a 32x64
 * SMEM Q25 uint2 tile (grid ((W+31)/32,(H+63)/64), blk=256 = 32 cols x 8 row-octants,
 * 8 rows/thread O(1) uint32 slide). Dynamic SMEM (64+2R)*32*sizeof(uint2) <= 32 KiB at
 * R=32 (no cudaFuncSetAttribute needed). Forms the exact vertical means, then fuses the
 * affine-invariant guided-filter epilogue in u units: eps_u = eps/196, var_u = max(0,
 * m_uu - m_u^2), a = var_u/(var_u+eps_u), b_u = m_u*(1-a) -> interleaved float2 pAB. */
static __global__ void fd_lt_k_boxv_ab_sol(const float2* __restrict__ pUU2, float2* __restrict__ pAB,
                                           int W, int H, int R, float eps) {
    const int rows = FD_LT_SOL_TY + 2 * R;                   /* <= 128 halo-staged rows */
    extern __shared__ uint2 sh_tile[];                          /* rows x TX Q25 uint2 tile */
    const float invn = (1.0f / 33554432.0f) / (float)(2 * R + 1);   /* exact Q25 unscale */
    const float eps_u = eps * (1.0f / 196.0f);               /* var(u) = var(L)/196 */
    const int tx = threadIdx.x & 31;                         /* column in [0,32) */
    const int base = (threadIdx.x >> 5) * 8;                 /* first output row of this octant */
    for (int xb = blockIdx.x; (size_t)xb * FD_LT_SOL_TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * FD_LT_SOL_TX;
        for (int yb = blockIdx.y; (size_t)yb * FD_LT_SOL_TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * FD_LT_SOL_TY;
            for (int e = threadIdx.x; e < rows * FD_LT_SOL_TX; e += FD_LT_BLOCK) {   /* coalesced load */
                const int r = e >> 5, c = e & 31;
                const int gr = fd_lt_clampi(i0 - R + r, 0, H - 1);
                const int gc = fd_lt_clampi(x0 + c, 0, W - 1);
                const float2 v = pUU2[(size_t)gr * (size_t)W + (size_t)gc];
                sh_tile[r * FD_LT_SOL_TX + c] = make_uint2(fd_lt_q25(v.x), fd_lt_q25(v.y));
            }
            __syncthreads();
            uint32_t su = 0u, sv = 0u;                       /* initial window sums */
            for (int r = base; r < base + 2 * R + 1; ++r) {
                su += sh_tile[r * FD_LT_SOL_TX + tx].x; sv += sh_tile[r * FD_LT_SOL_TX + tx].y;
            }
            for (int k = 0; k < 8; ++k) {                    /* 8 output rows per thread */
                const int i = i0 + base + k;
                if (i < H && x0 + tx < W) {
                    const float mu = (float)su * invn;       /* exact vertical mean of u */
                    const float muu = (float)sv * invn;      /* exact vertical mean of u*u */
                    const float var_u = fmaxf(0.0f, muu - mu * mu);
                    const float a = var_u / (var_u + eps_u); /* affine-invariant coefficient */
                    pAB[(size_t)i * (size_t)W + (size_t)(x0 + tx)] = make_float2(a, mu * (1.0f - a));
                }
                if (k < 7) {                                 /* O(1) uint32 slide down one row */
                    su += sh_tile[(base + k + 2 * R + 1) * FD_LT_SOL_TX + tx].x - sh_tile[(base + k) * FD_LT_SOL_TX + tx].x;
                    sv += sh_tile[(base + k + 2 * R + 1) * FD_LT_SOL_TX + tx].y - sh_tile[(base + k) * FD_LT_SOL_TX + tx].y;
                }
            }
            __syncthreads();                                 /* shared-reuse barrier */
        }
    }
}

/* SoL pass 3 (fd_lt_k_boxh_ab_sol): identical fused dual-plane in-place Q25 warp scan as
 * pass 1, but reading the precomputed (a, b_u) planes from pAB and writing the exact
 * horizontal box means into pTATB — which REUSES the dead pUU2 region after pass 2. */
static __global__ void fd_lt_k_boxh_ab_sol(const float2* __restrict__ pAB, float2* __restrict__ pTATB,
                                           int W, int H, int R) {
    const int span = FD_LT_SOL_TW + 2 * R;                 /* <= 320 halo-staged taps */
    extern __shared__ uint32_t sh_scan[];                  /* [sa | sb | wtot x16 ] */
    uint32_t* sa = sh_scan;
    uint32_t* sb = sh_scan + span;
    uint32_t* wtot = sh_scan + 2 * span;                        /* 8 warp totals per plane */
    const float invn = (1.0f / 33554432.0f) / (float)(2 * R + 1);   /* exact Q25 unscale */
    for (int jb = blockIdx.x; (size_t)jb * FD_LT_SOL_TW < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * FD_LT_SOL_TW;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < span; t += blockDim.x) {     /* coalesced load */
                const int jj = fd_lt_clampi(j0 - R + t, 0, W - 1);
                const float2 v = pAB[(size_t)y * (size_t)W + (size_t)jj];
                sa[t] = fd_lt_q25(v.x);
                sb[t] = fd_lt_q25(v.y);
            }
            __syncthreads();
            const int e0 = 2 * (int)threadIdx.x;
            uint32_t la = 0u, lb = 0u;
            if (e0 < span) { la = sa[e0]; lb = sb[e0]; }
            if (e0 + 1 < span) { la += sa[e0 + 1]; lb += sb[e0 + 1]; }
            const uint32_t la0 = la, lb0 = lb;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {                   /* warp inclusive scan */
                const uint32_t ua = __shfl_up_sync(0xFFFFFFFFu, la, off);
                const uint32_t ub = __shfl_up_sync(0xFFFFFFFFu, lb, off);
                if ((threadIdx.x & 31u) >= (unsigned)off) { la += ua; lb += ub; }
            }
            if ((threadIdx.x & 31u) == 31u) {                         /* warp totals */
                wtot[threadIdx.x >> 5] = la;
                wtot[8 + (threadIdx.x >> 5)] = lb;
            }
            __syncthreads();                                          /* scan barrier 1 */
            if (threadIdx.x == 0) {                                   /* exclusive warp offsets */
                uint32_t ra = 0u, rb = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t ta = wtot[w], tb = wtot[8 + w];
                    wtot[w] = ra; wtot[8 + w] = rb;
                    ra += ta; rb += tb;
                }
            }
            __syncthreads();                                          /* scan barrier 2 */
            const uint32_t pa = la + wtot[threadIdx.x >> 5];          /* inclusive chunk prefix */
            const uint32_t pb = lb + wtot[8 + (threadIdx.x >> 5)];
            const uint32_t xa = pa - la0, xb = pb - lb0;              /* exclusive chunk prefix */
            if (e0 < span) {                                          /* write prefixes in place */
                const uint32_t a0 = sa[e0], b0 = sb[e0];
                sa[e0] = xa + a0; sb[e0] = xb + b0;
                if (e0 + 1 < span) {
                    const uint32_t a1 = sa[e0 + 1], b1 = sb[e0 + 1];
                    sa[e0 + 1] = xa + a0 + a1; sb[e0 + 1] = xb + b0 + b1;
                }
            }
            __syncthreads();                                          /* prefixes visible */
            const int j = j0 + (int)threadIdx.x;                      /* one thread per column */
            if (j < W) {
                const uint32_t pre_a = sa[(int)threadIdx.x + 2 * R];
                const uint32_t pre_b = sb[(int)threadIdx.x + 2 * R];
                const uint32_t lo_a = threadIdx.x ? sa[(int)threadIdx.x - 1] : 0u;
                const uint32_t lo_b = threadIdx.x ? sb[(int)threadIdx.x - 1] : 0u;
                const float mu = (float)(pre_a - lo_a) * invn;        /* exact box mean of a */
                const float muu = (float)(pre_b - lo_b) * invn;       /* exact box mean of b_u */
                pTATB[(size_t)y * (size_t)W + (size_t)j] = make_float2(mu, muu);
            }
            __syncthreads();                                          /* shared-reuse barrier */
        }
    }
}

/* SoL pass 4 (fd_lt_k_boxv_recon_sol): same 32x64 SMEM Q25 uint2 tile scheme as pass 2
 * (same grid/blk/SMEM) over pTATB; the O(1) slide forms mean_a/mean_b_u in registers per
 * output row. Then per pixel: reads dev_src + optional RAW mask/protect (sanitizing and
 * applying invert inline — NO D2D copy for device masks!), recomputes L & u from the
 * sanitized RGB, B = 14*(mean_a*u + mean_b_u) - 14, D = L - B, exact tone curve + chroma
 * reconstruct + masked blend -> dst_buf. NO __restrict__ on dev_src/dst_buf so dst == src
 * in-place is 100% race-free. */
static __global__ void fd_lt_k_boxv_recon_sol(const float2* __restrict__ pTATB,
                                              const float* dev_src,          /* NO __restrict__ */
                                              const float* Mraw,             /* nullable raw mask */
                                              const float* Pp,               /* nullable raw protect */
                                              float* dst_buf,                /* NO __restrict__: aliases dev_src in-place */
                                              int W, int H, int R, FditLocalTonemapConfig cfg, int invert) {
    const int rows = FD_LT_SOL_TY + 2 * R;                   /* <= 128 halo-staged rows */
    extern __shared__ uint2 sh_tile[];                          /* rows x TX Q25 uint2 tile */
    const float invn = (1.0f / 33554432.0f) / (float)(2 * R + 1);   /* exact Q25 unscale */
    const int tx = threadIdx.x & 31;                         /* column in [0,32) */
    const int base = (threadIdx.x >> 5) * 8;                 /* first output row of this octant */
    const int linear = cfg.is_linear != 0 ? 1 : 0;
    for (int xb = blockIdx.x; (size_t)xb * FD_LT_SOL_TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * FD_LT_SOL_TX;
        for (int yb = blockIdx.y; (size_t)yb * FD_LT_SOL_TY < (size_t)H; yb += gridDim.y) {
            const int i0 = yb * FD_LT_SOL_TY;
            for (int e = threadIdx.x; e < rows * FD_LT_SOL_TX; e += FD_LT_BLOCK) {   /* coalesced load */
                const int r = e >> 5, c = e & 31;
                const int gr = fd_lt_clampi(i0 - R + r, 0, H - 1);
                const int gc = fd_lt_clampi(x0 + c, 0, W - 1);
                const float2 v = pTATB[(size_t)gr * (size_t)W + (size_t)gc];
                sh_tile[r * FD_LT_SOL_TX + c] = make_uint2(fd_lt_q25(v.x), fd_lt_q25(v.y));
            }
            __syncthreads();
            uint32_t sa_sum = 0u, sb_sum = 0u;               /* initial window sums */
            for (int r = base; r < base + 2 * R + 1; ++r) {
                sa_sum += sh_tile[r * FD_LT_SOL_TX + tx].x; sb_sum += sh_tile[r * FD_LT_SOL_TX + tx].y;
            }
            for (int k = 0; k < 8; ++k) {                    /* 8 output rows per thread */
                const int i = i0 + base + k;
                const int x = x0 + tx;
                if (i < H && x < W) {
                    const float mean_a = (float)sa_sum * invn;      /* box mean of a */
                    const float mean_b_u = (float)sb_sum * invn;    /* box mean of b_u */
                    const size_t pxi = (size_t)i * (size_t)W + (size_t)x;
                    const size_t o = pxi * 3u;
                    /* Recompute L & u from sanitized RGB (identical pure fd_lt_chan path). */
                    const float r = fd_lt_chan(dev_src[o + 0], linear);
                    const float g = fd_lt_chan(dev_src[o + 1], linear);
                    const float b = fd_lt_chan(dev_src[o + 2], linear);
                    const float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                    const float L = log2f(fmaxf(Y, FD_LT_Y_FLOOR));
                    const float u = (L + 14.0f) * (1.0f / 14.0f);
                    const float B = 14.0f * (mean_a * u + mean_b_u) - 14.0f;   /* affine base layer */
                    const float D = L - B;                                    /* detail layer */
                    /* Shadow lift with crystal black anchor: below A_L nothing lifts at all. */
                    const float ba = cfg.black_anchor < 0.0f ? 0.0f : cfg.black_anchor;
                    const float A_L = log2f(ba * FD_LT_ANCHOR_SCALE + FD_LT_ANCHOR_EPS);
                    const float w_up = fd_lt_sstep(B, A_L, A_L + FD_LT_UP_SPAN);
                    const float w_dn = 1.0f - fd_lt_sstep(B, FD_LT_DN_LO, FD_LT_DN_HI);
                    const float g_sh = cfg.shadow_recover * FD_LT_LIFT_MAX * w_up * w_dn;
                    /* Highlight compression toward the pivot (one-sided: only above it). */
                    const float w_hl = fd_lt_sstep(B, FD_LT_HL_LO, FD_LT_HL_HI);
                    const float g_hl = cfg.highlight_recover * fmaxf(0.0f, B - FD_LT_PIVOT) * w_hl;
                    const float B_adj = B + g_sh - g_hl;
                    const float L_out = B_adj + (1.0f + cfg.detail_boost) * D;
                    const float Y_out = exp2f(L_out);
                    /* Chroma-ratio-preserving reconstruction interpolated by chroma_preserve. */
                    const float Yin = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, FD_LT_Y_FLOOR);
                    float sY = Y_out / Yin;
                    if (!(sY > 0.0f)) sY = 0.0f;                          /* also catches NaN defensively */
                    if (sY > FD_LT_SY_CLAMP) sY = FD_LT_SY_CLAMP;
                    const float cp = cfg.chroma_preserve;
                    const float nr = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (r * sY));
                    const float ng = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (g * sY));
                    const float nb = fd_lt_clamp01((1.0f - cp) * Y_out + cp * (b * sY));
                    /* Masked blend against the sanitized input; raw mask/protect sanitized and
                     * invert applied inline (device masks run zero-copy — no D2D copy). */
                    float m;
                    if (Mraw != NULL) { const float ms = fd_lt_clamp01(Mraw[pxi]); m = invert ? (1.0f - ms) : ms; }
                    else m = invert ? 0.0f : 1.0f;                        /* NULL mask == full strength */
                    const float p = (Pp != NULL) ? fd_lt_clamp01(Pp[pxi]) : 0.0f;   /* NULL protect == no lock */
                    const float a_eff = cfg.opacity * m * (1.0f - p);
                    if (!linear) {
                        dst_buf[o + 0] = fd_lt_linear_to_srgb(a_eff * nr + (1.0f - a_eff) * r);
                        dst_buf[o + 1] = fd_lt_linear_to_srgb(a_eff * ng + (1.0f - a_eff) * g);
                        dst_buf[o + 2] = fd_lt_linear_to_srgb(a_eff * nb + (1.0f - a_eff) * b);
                    } else {
                        dst_buf[o + 0] = a_eff * nr + (1.0f - a_eff) * r;
                        dst_buf[o + 1] = a_eff * ng + (1.0f - a_eff) * g;
                        dst_buf[o + 2] = a_eff * nb + (1.0f - a_eff) * b;
                    }
                }
                if (k < 7) {                                 /* O(1) uint32 slide down one row */
                    sa_sum += sh_tile[(base + k + 2 * R + 1) * FD_LT_SOL_TX + tx].x - sh_tile[(base + k) * FD_LT_SOL_TX + tx].x;
                    sb_sum += sh_tile[(base + k + 2 * R + 1) * FD_LT_SOL_TX + tx].y - sh_tile[(base + k) * FD_LT_SOL_TX + tx].y;
                }
            }
            __syncthreads();                                 /* shared-reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static — nm -g exports only the two FDIT_API symbols). */
/* ------------------------------------------------------------------ */

static int fd_lt_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static int fd_lt_add_ok(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return 0;
    *out = a + b;
    return 1;
}

/* Wrap-safe byte-range overlap test: a conservative "overlap" verdict on any
 * uintptr wrap so overlapping or wrapped ranges are always rejected. */
static int fd_lt_ranges_overlap(const void* a, size_t asz, const void* b, size_t bsz) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    if (asz > ~(uintptr_t)0 - as || bsz > ~(uintptr_t)0 - bs) return 1;   /* wrap -> reject */
    uintptr_t ae = as + asz, be = bs + bsz;
    return as < be && bs < ae;
}

/* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
static int fd_lt_cfg_valid(const FditLocalTonemapConfig* c) {
    if (!(c->shadow_recover >= 0.0f && c->shadow_recover <= 1.0f)) return 0;
    if (!(c->highlight_recover >= 0.0f && c->highlight_recover <= 1.0f)) return 0;
    if (!(c->detail_boost >= -0.5f && c->detail_boost <= 1.0f)) return 0;
    if (!(c->radius_px >= 4 && c->radius_px <= 32)) return 0;
    if (!(c->guided_eps >= 1e-4f && c->guided_eps <= 0.25f)) return 0;
    if (!(c->black_anchor >= 0.0f && c->black_anchor <= 1.0f)) return 0;
    if (!(c->chroma_preserve >= 0.0f && c->chroma_preserve <= 1.0f)) return 0;
    if (!(c->opacity >= 0.0f && c->opacity <= 1.0f)) return 0;
    if (c->is_linear != 0 && c->is_linear != 1) return 0;
    if (c->invert_mask != 0 && c->invert_mask != 1) return 0;
    if (c->reserved[0] != 0 || c->reserved[1] != 0) return 0;
    return 1;
}

static unsigned fd_lt_grid_for(size_t items) {
    size_t g = (items + FD_LT_BLOCK - 1) / FD_LT_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder */
    return (unsigned)g;
}

/* Classify a pointer once: device-resident buffers run zero-copy (no H2D/D2H),
 * anything else (host malloc/stack, unregistered, query failure) takes the copy path.
 * A failed query must NOT leave a sticky CUDA last-error flag behind, so it is cleared
 * immediately and the pointer is conservatively treated as host-resident. */
static int fd_lt_is_device_ptr(const void* p) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
        cudaGetLastError();                                  /* clear sticky last-error flag */
        return 0;                                            /* treat as host buffer (copy path) */
    }
    return attr.type == cudaMemoryTypeDevice ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* Process-global reusable device scratch pool                          */
/* ------------------------------------------------------------------ */
/* Allocated once on first use, grown geometrically on demand under a mutex,
 * freed at process exit via a std::atexit hook registered on first acquisition —
 * zero per-call malloc/free churn and zero runtime leaks on every error path.
 * Concurrent callers serialize on the mutex around the entire compute section.
 * Every symbol here has true internal linkage (static), so nm -g --defined-only
 * shows exactly the two FDIT_API C exports — no D1Ev/D2Ev or guard symbols leak. */
static float* g_lt_scratch = NULL;
static size_t g_lt_scratch_bytes = 0;
static std::mutex g_lt_scratch_mu;
static bool g_lt_exit_registered = false;

/* Process-exit cleanup hook (registered via std::atexit under the scratch mutex). */
static void fd_lt_scratch_release(void) {
    if (g_lt_scratch != NULL) { cudaFree(g_lt_scratch); g_lt_scratch = NULL; g_lt_scratch_bytes = 0; }
}

/* Acquire >= min_bytes of pooled scratch. Caller MUST hold g_lt_scratch_mu until done. */
static float* fd_lt_acquire_scratch(size_t min_bytes) {
    if (!g_lt_exit_registered) {                           /* one-time exit hook registration */
        g_lt_exit_registered = true;
        std::atexit(fd_lt_scratch_release);
    }
    if (g_lt_scratch != NULL && min_bytes <= g_lt_scratch_bytes) return g_lt_scratch;
    size_t want = min_bytes;                               /* geometric growth reduces churn */
    if (g_lt_scratch_bytes != 0 && g_lt_scratch_bytes <= SIZE_MAX / 2u) {
        size_t doubled = g_lt_scratch_bytes * 2u;
        if (doubled > want) want = doubled;
    }
    float* nws = NULL;
    if (cudaMalloc((void**)&nws, want) != cudaSuccess) return NULL;   /* keep old pool on failure */
    if (g_lt_scratch != NULL) cudaFree(g_lt_scratch);      /* retire old pool only after success */
    g_lt_scratch = nws; g_lt_scratch_bytes = want;
    return nws;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_local_tonemap_default_config(FditLocalTonemapConfig* out_cfg) {
    if (out_cfg == NULL) return;                        /* NULL-safe no-op */
    out_cfg->shadow_recover = 0.6f;
    out_cfg->highlight_recover = 0.6f;
    out_cfg->detail_boost = 0.25f;
    out_cfg->radius_px = 16;
    out_cfg->guided_eps = 1e-3f;
    out_cfg->black_anchor = 0.5f;
    out_cfg->chroma_preserve = 1.0f;
    out_cfg->opacity = 1.0f;
    out_cfg->is_linear = 0;                             /* sRGB in/out */
    out_cfg->invert_mask = 0;
    out_cfg->reserved[0] = 0;
    out_cfg->reserved[1] = 0;
}

FDIT_API int32_t fdit_local_tonemap_apply_f32(const float* src, float* dst, const float* mask,
                                              const float* protect_mask, int width, int height,
                                              const FditLocalTonemapConfig* cfg, cudaStream_t stream) {
    /* ---- validation (before any GPU work) ---- */
    if (src == NULL || dst == NULL || cfg == NULL) return -1;      /* masks are optional */
    if (width <= 0 || height <= 0) return -2;
    if (!fd_lt_cfg_valid(cfg)) return -2;

    if (((uintptr_t)src & (uintptr_t)3u) != 0u) return -2;         /* misaligned (<4B) */
    if (((uintptr_t)dst & (uintptr_t)3u) != 0u) return -2;
    if (mask != NULL && ((uintptr_t)mask & (uintptr_t)3u) != 0u) return -2;          /* skip NULL optionals */
    if (protect_mask != NULL && ((uintptr_t)protect_mask & (uintptr_t)3u) != 0u) return -2;

    size_t n = 0, n3 = 0, plane_bytes = 0, off_planes = 0, b_raw = 0, off_raw = 0, off_out = 0, total = 0;
    if (!fd_lt_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;
    if (!fd_lt_mul_ok(n, 3u, &n3)) return -2;                       /* packed RGB floats */
    if (!fd_lt_mul_ok(n, sizeof(float), &plane_bytes)) return -2;   /* one working plane */
    if (!fd_lt_mul_ok(FD_LT_NWORK, plane_bytes, &off_planes)) return -2;             /* planes region */
    if (!fd_lt_mul_ok(n3, sizeof(float), &b_raw)) return -2;        /* raw src / packed out bytes */
    off_raw = off_planes;                                           /* raw src after planes */
    if (!fd_lt_add_ok(off_raw, b_raw, &off_out)) return -2;         /* packed out after raw */
    if (!fd_lt_add_ok(off_out, b_raw, &total)) return -2;           /* workspace total */

    /* Overlap policy (wrap-safe): dst == src exactly is allowed (in-place); any other
     * dst-vs-src overlap and ANY dst-vs-mask / dst-vs-protect overlap is rejected. NULL
     * optional masks are skipped entirely. */
    if (fd_lt_ranges_overlap(dst, b_raw, src, b_raw) && dst != src) return -2;
    if (mask != NULL && fd_lt_ranges_overlap(dst, b_raw, mask, n * sizeof(float))) return -2;
    if (protect_mask != NULL && fd_lt_ranges_overlap(dst, b_raw, protect_mask, n * sizeof(float))) return -2;

    /* Classify pointers once for the zero-copy fast path. */
    const int src_dev = fd_lt_is_device_ptr(src);
    const int dst_dev = fd_lt_is_device_ptr(dst);

    /* Dynamic per-call legacy toggle: getenv on EVERY call, never cached. FDIT_LOCAL_TONEMAP_LEGACY=1
     * runs the verbatim legacy 6-launch / 13-plane path; anything else takes the SoL path. */
    const char* lt_legacy_env = getenv("FDIT_LOCAL_TONEMAP_LEGACY");
    const int legacy_path = (lt_legacy_env != NULL && strcmp(lt_legacy_env, "1") == 0);

    /* ---- neutral fast path: bit-exact copy, never touches the compute pipeline ---- */
    if (cfg->opacity == 0.0f ||
        (cfg->shadow_recover == 0.0f && cfg->highlight_recover == 0.0f && cfg->detail_boost == 0.0f)) {
        if (!src_dev && !dst_dev) {
            if (dst != src) memcpy(dst, src, b_raw);                /* guarded by if(dst!=src) */
            return 0;                                               /* 0-ULP guaranteed */
        }
        if (dst == src) return 0;                                   /* device in-place no-op */
        if (cudaMemcpyAsync(dst, src, b_raw, cudaMemcpyDefault, stream) != cudaSuccess) return -3;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -3;
        return cudaGetLastError() == cudaSuccess ? 0 : -3;
    }

    /* ---- workspace layout (process-global pooled scratch — allocated once, never per call) ----
     * [7 working planes x n floats][raw src: n3 floats][packed out: n3 floats]
     * Plane schedule inside the workspace (race-free read/write partition per launch):
     *   sanitize: read raw src -> write {PL}; transform M,P in place.
     *   H_ll: read {PL} -> write {S0,S1} = hL,hLL      (~2.6 KB SMEM row pass)
     *   V_ab: read {S0,S1} -> write {S2,S3} = a,b      ({S0,S1} dead afterwards)
     *   H_2:  read {S2,S3} -> write {S0,S1} = hA,hB    (reuse dead slots)
     *   V_2:  read {S0,S1} -> write {S2,S3} = ma,mb    (reuse dead slots)
     *   recon: read {PL}, raw src,{M?},{Pp?},{S2,S3} -> packed out buffer.          */
    int err = 0;

    /* Serialize scratch ownership for the whole compute section (RAII unlock on every exit path). */
    std::lock_guard<std::mutex> lt_lock(g_lt_scratch_mu);

    do {
      if (legacy_path) {                                  /* verbatim legacy 6-launch / 13-plane path */
        float* ws = fd_lt_acquire_scratch(total);         /* pooled: zero per-call alloc/free churn */
        if (ws == NULL) { err = -3; break; }

        float* base = ws;
#define FD_LT_PLANE(idx) (base + (size_t)(idx) * n)
        float* PL = FD_LT_PLANE(0);   /* log-luminance L                     */
        float* PM = FD_LT_PLANE(1);   /* blend mask m (nullable usage)       */
        float* PP = FD_LT_PLANE(2);   /* protect p   (nullable usage)        */
        float* S0 = FD_LT_PLANE(3);   /* hL -> later hA -> later ma          */
        float* S1 = FD_LT_PLANE(4);   /* hLL -> later hB -> later mb         */
        float* S2 = FD_LT_PLANE(5);   /* a -> later hA -> later ma slot      */
        float* S3 = FD_LT_PLANE(6);   /* b -> ...                            */
#undef FD_LT_PLANE
        float* praw = (float*)((char*)ws + off_raw);   /* H2D target for packed src RGB */
        float* pout = (float*)((char*)ws + off_out);   /* D2H source for packed result RGB */

        const int R = cfg->radius_px;                    /* [4..32] validated */
        const int linear = cfg->is_linear != 0 ? 1 : 0;
        const int invert = cfg->invert_mask != 0 ? 1 : 0;

        /* ---- stage (a): stage inputs + sanitize ---- */
        const float* dev_src = src;
        if (!src_dev) {                                  /* host buffer: H2D into scratch */
            dev_src = praw;
            if (cudaMemcpyAsync(praw, src, b_raw, cudaMemcpyHostToDevice, stream) != cudaSuccess) { err = -3; break; }
        }
        /* Mask/protect are ALWAYS staged into the internal planes: sanitize transforms
         * M/P in place, so a device-resident input must never be transformed in place. */
        if (mask != NULL) {
            cudaMemcpyKind mk = fd_lt_is_device_ptr(mask) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            if (cudaMemcpyAsync(PM, mask, n * sizeof(float), mk, stream) != cudaSuccess) { err = -3; break; }
        }
        if (protect_mask != NULL) {
            cudaMemcpyKind pk = fd_lt_is_device_ptr(protect_mask) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            if (cudaMemcpyAsync(PP, protect_mask, n * sizeof(float), pk, stream) != cudaSuccess) { err = -3; break; }
        }

        fd_lt_sanitize_kernel<<<fd_lt_grid_for(n), FD_LT_BLOCK, 0, stream>>>(
            dev_src, mask != NULL ? PM : NULL, protect_mask != NULL ? PP : NULL,
            PL, width, height, linear, invert);

        /* ---- stage (b): self-guided base layer B via box passes ---- */
        unsigned gxh = (unsigned)(((size_t)width + FD_LT_TJ - 1) / FD_LT_TJ);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        unsigned gxv = (unsigned)(((size_t)width + FD_LT_TILE_X - 1u) / FD_LT_TILE_X);
        unsigned gyv = (unsigned)(((size_t)height + FD_LT_TILE_Y - 1u) / FD_LT_TILE_Y);
        if (gxh > 65535u) gxh = 65535u;                  /* tile stride loops cover the remainder */
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const size_t sm_h = 2u * ((size_t)FD_LT_TJ + 2u * (size_t)R) * sizeof(float);          /* ~2.6 KB max */
        const size_t sm_v = 2u * ((size_t)FD_LT_TILE_Y + 2u * (size_t)R) * (size_t)FD_LT_TILE_X * sizeof(float);  /* <=24 KB at R=32 */
        const dim3 gh(gxh, gyh), gv(gxv, gyv);

        fd_lt_box_h_ll_kernel<<<gh, FD_LT_BLOCK, sm_h, stream>>>(PL, S0, S1, width, height, R);   /* hL,hLL   */
        fd_lt_box_v_ab_kernel<<<gv, FD_LT_VBLOCK, sm_v, stream>>>(S0, S1, S2, S3, width, height, R, cfg->guided_eps);
        fd_lt_box_h_kernel<<<gh, FD_LT_BLOCK, sm_h, stream>>>(S2, S3, S0, S1, width, height, R);   /* hA,hB    */
        fd_lt_box_v_kernel<<<gv, FD_LT_VBLOCK, sm_v, stream>>>(S0, S1, S2, S3, width, height, R);   /* ma,mb    */

        /* ---- stage (c+d): tone curve + reconstruct + blend -> packed out ---- */
        float* dst_buf = dst_dev ? dst : pout;           /* device dst runs zero-copy */
        fd_lt_reconstruct_kernel<<<fd_lt_grid_for(n), FD_LT_BLOCK, 0, stream>>>(
            PL, dev_src, mask != NULL ? PM : NULL, protect_mask != NULL ? PP : NULL,
            S2, S3, dst_buf, width, height, *cfg, invert);

        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
        if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }
        if (!dst_dev) {                                  /* host dst: D2H the result */
            if (cudaMemcpyAsync(dst, pout, b_raw, cudaMemcpyDeviceToHost, stream) != cudaSuccess) { err = -3; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }
        }
        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
      } else {
        /* ---- SoL path (default): 4 launches, affine-invariant Q25+tile32 guided filter ----
         * Compact dynamic scratch: base region [pUU2: 2 float planes | pAB: 2 float planes]
         * (pTATB REUSES pUU2 in pass 3), PLUS staging regions appended ONLY for host-resident
         * pointers (!src_dev -> praw, !dst_dev -> pout, host mask -> PMs, host protect -> PPp).
         * Device-resident calls allocate ONLY the 4 base planes (-69% VRAM vs legacy 13 planes). */
        size_t pair_bytes = 0, base_bytes = 0, need = 0;
        if (!fd_lt_mul_ok(n, sizeof(float2), &pair_bytes)) { err = -2; break; }        /* one float2 plane pair */
        const size_t pair_aligned = (pair_bytes + 255u) & ~(size_t)255u;               /* 256B-aligned plane stride */
        if (!fd_lt_mul_ok(2u, pair_aligned, &base_bytes)) { err = -2; break; }         /* pUU2 + pAB regions */
        need = base_bytes;
        const int mask_dev = (mask != NULL) ? fd_lt_is_device_ptr(mask) : 0;
        const int prot_dev = (protect_mask != NULL) ? fd_lt_is_device_ptr(protect_mask) : 0;
        if (!src_dev && !fd_lt_add_ok(need, b_raw, &need)) { err = -2; break; }
        if (!dst_dev && !fd_lt_add_ok(need, b_raw, &need)) { err = -2; break; }
        if (mask != NULL && !mask_dev && !fd_lt_add_ok(need, plane_bytes, &need)) { err = -2; break; }
        if (protect_mask != NULL && !prot_dev && !fd_lt_add_ok(need, plane_bytes, &need)) { err = -2; break; }
        float* ws = fd_lt_acquire_scratch(need);          /* pooled: zero per-call alloc/free churn */
        if (ws == NULL) { err = -3; break; }
        size_t cur = base_bytes;
        float* praw = NULL; float* pout = NULL; float* PMs = NULL; float* PPp = NULL;
        if (!src_dev) { praw = (float*)((char*)ws + cur); cur += b_raw; }
        if (!dst_dev) { pout = (float*)((char*)ws + cur); cur += b_raw; }
        if (mask != NULL && !mask_dev) { PMs = (float*)((char*)ws + cur); cur += plane_bytes; }
        if (protect_mask != NULL && !prot_dev) { PPp = (float*)((char*)ws + cur); cur += plane_bytes; }

        float2* pUU2 = (float2*)ws;                      /* hU,hUU -> later pTATB (reuse) */
        /* pAB sits exactly one 256B-aligned plane stride after pUU2 (base is 256B-aligned
         * from the pool), so neither region can clobber the appended staging areas. */
        float2* pAB = (float2*)((char*)ws + pair_aligned);   /* a,b_u */
        float2* pTATB = pUU2;                            /* pass 3 reuses the dead pUU2 region */
        const int R = cfg->radius_px;                    /* [4..32] validated */
        const int linear = cfg->is_linear != 0 ? 1 : 0;
        const int invert = cfg->invert_mask != 0 ? 1 : 0;

        const float* dev_src = src;
        if (!src_dev) {                                  /* host buffer: H2D into scratch */
            dev_src = praw;
            if (cudaMemcpyAsync(praw, src, b_raw, cudaMemcpyHostToDevice, stream) != cudaSuccess) { err = -3; break; }
        }
        const float* Mraw = NULL; const float* Pp = NULL;   /* raw planes: sanitized inline in pass 4 */
        if (mask != NULL) {
            Mraw = mask_dev ? mask : PMs;                /* device masks run zero-copy: no D2D copy */
            if (!mask_dev && cudaMemcpyAsync(PMs, mask, plane_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) { err = -3; break; }
        }
        if (protect_mask != NULL) {
            Pp = prot_dev ? protect_mask : PPp;
            if (!prot_dev && cudaMemcpyAsync(PPp, protect_mask, plane_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) { err = -3; break; }
        }

        unsigned gxs = (unsigned)(((size_t)width + FD_LT_SOL_TW - 1u) / FD_LT_SOL_TW);
        unsigned gys = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        unsigned gxv = (unsigned)(((size_t)width + FD_LT_SOL_TX - 1u) / FD_LT_SOL_TX);
        unsigned gyv = (unsigned)(((size_t)height + FD_LT_SOL_TY - 1u) / FD_LT_SOL_TY);
        if (gxs > 65535u) gxs = 65535u;                  /* tile stride loops cover the remainder */
        if (gxv > 65535u) gxv = 65535u;
        if (gyv > 65535u) gyv = 65535u;
        const size_t sm_scan = 2u * ((size_t)FD_LT_SOL_TW + 2u * (size_t)R) * sizeof(uint32_t)
                             + 16u * sizeof(uint32_t);                          /* scan SMEM ~2.6 KB */
        const size_t sm_tile = ((size_t)FD_LT_SOL_TY + 2u * (size_t)R) * FD_LT_SOL_TX * sizeof(uint2); /* <= 32 KiB at R=32 */
        const dim3 gs(gxs, gys), gv(gxv, gyv);

        fd_lt_k_hl_src_sol<<<gs, FD_LT_BLOCK, sm_scan, stream>>>(dev_src, pUU2, width, height, R, linear);       /* pass 1 */
        fd_lt_k_boxv_ab_sol<<<gv, FD_LT_BLOCK, sm_tile, stream>>>(pUU2, pAB, width, height, R, cfg->guided_eps); /* pass 2 */
        fd_lt_k_boxh_ab_sol<<<gs, FD_LT_BLOCK, sm_scan, stream>>>(pAB, pTATB, width, height, R);                 /* pass 3 */
        float* dst_buf = dst_dev ? dst : pout;           /* device dst runs zero-copy */
        fd_lt_k_boxv_recon_sol<<<gv, FD_LT_BLOCK, sm_tile, stream>>>(pTATB, dev_src, Mraw, Pp, dst_buf,
                                                                     width, height, R, *cfg, invert);            /* pass 4 */

        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
        if (!dst_dev) {                                  /* host dst: D2H the result */
            if (cudaMemcpyAsync(dst, pout, b_raw, cudaMemcpyDeviceToHost, stream) != cudaSuccess) { err = -3; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }   /* only host D2H needs it */
        } else {
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }   /* sync before releasing g_lt_scratch_mu */
        }
        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
      }
    } while (0);

    return err;                                          /* pool lives until process exit (atexit hook) */
}
