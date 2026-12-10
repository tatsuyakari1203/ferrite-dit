/* ============================================================================
 * fdit_skin_retouch.cu -- Waves FD-W23b (legacy) + FD-W30o (Speed-of-Light).
 *
 * Dynamic per-call toggle: getenv("FDIT_SKIN_RETOUCH_LEGACY") is read on EVERY
 * call; "1" runs the verbatim W23b 3-launch pipeline (kernels kept intact for
 * A/B testing), anything else takes the W30o 2-launch Speed-of-Light path.
 *
 * LEGACY buffer schedule (FDIT_SKIN_RETOUCH_LEGACY=1): ONE scratch allocation of
 * 4 RGB planes (A|B|E|D, each W*H*3 floats):
 *   h_fused: src -> A,B,E   sanitize+clamp[0,1]+sRGB->linear decode into A, joint-
 *                            bilateral H pass into B, exact pore-box H pass into E
 *                            (E skipped when pore_preserve <= 0)
 *   box_v:   E -> D         exact pore-box V pass => HF source D (skipped when
 *                            pore_preserve <= 0; D then aliases A => HF == 0)
 *   bilat_v_fused: B (+A guide, D, masks) -> dst   joint-bilateral V pass with the
 *                            final blend/pore/shine/encode fused inline (plane C gone)
 *
 * SoL buffer schedule (W30o): compact scratch inside the SAME alloc-once pool --
 *   do_box == 0 (pore_preserve <= 0): ONLY 2 RGB planes (A|B = 6*n floats, -50%
 *     VRAM vs the legacy 4-plane 12*n schedule).
 *   do_box == 1 (pore_preserve > 0):  ONLY 3 RGB planes (A|B|Ebox = 9*n floats,
 *     -25% VRAM / -311.5 MiB @ 26MP; the Dbox plane and fd_sr_box_v_kernel are
 *     COMPLETELY ELIMINATED -- the box-V mean is computed inline via __ldg).
 *   A still holds the linear decoded RGB so the fused V pass never re-decodes
 *   powf(src, 2.2) on every vertical halo tap; keeping A is in-place safe.
 *   Kernel 1 fd_sr_h_sol stages r|g|b|luma in SMEM and uses SFU exp2f/log2f math;
 *   kernel 2 fd_sr_bilat_v_fused_sol fuses box-V + bilateral-V + final blend into
 *   ONE launch with an early w <= 0 skip before ALL bilateral/pore work.
 *
 * The pool mutex is held across acquisition AND all kernel launches (no per-call
 * cudaMalloc in the hot path; repeated calls keep VRAM delta==0); a one-time
 * std::atexit handler frees the cache at process exit. Every kernel is static
 * __global__ with grid/tile-stride loops (int64-safe size_t offsets for 26MP+),
 * coalesced global traffic along the contiguous axis, dynamic SMEM staging only
 * (no local arrays), scalar register accumulators only, and NO __restrict__ on
 * any caller-visible pointer (dst == src must stay well-defined).
 * ==========================================================================*/

#include "fdit_skin_retouch.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <mutex>

#define FD_SR_BLOCK   256   /* threads per block for every launch shape           */
#define FD_SR_TILE_H  256   /* H-pass contiguous columns staged per block (~3.6KB) */
#define FD_SR_TX      32    /* V-pass tile width  (coalesced x axis)              */
#define FD_SR_TY      24    /* legacy V-pass tile height (TY/nty == 3 rows/thread) */
#define FD_SR_TY_SOL  32    /* SoL V-pass tile height (32x8 blocks; TY/nty == 4 rows/thread) */

#define FD_SR_GAMMA_DEC   2.2f          /* sRGB->linear exponent                  */
#define FD_SR_GAMMA_ENC   (1.0f / 2.2f) /* linear->sRGB exponent                  */
#define FD_SR_LOG2E       1.4426950408889634f /* 1/ln(2): exp(x) == exp2(x*LOG2E) on the SFU */

/* ------------------------------------------------------------------ */
/* Device helpers (all static; scalar registers only -- STACK:0/LOCAL:0). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_sr_san01(float v) {
    return isfinite(v) ? fminf(fmaxf(v, 0.0f), 1.0f) : 0.0f;   /* non-finite -> 0 */
}

static __device__ __forceinline__ float fd_sr_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;            /* Rec.709        */
}

/* int64-safe replicate clamp for global column/row indices near INT32_MAX. */
static __device__ __forceinline__ int fd_sr_clampi_ll(long long v, int lo, int hi) {
    return v < (long long)lo ? lo : (v > (long long)hi ? hi : (int)v);
}

/* ------------------------------------------------------------------ */
/* Fused stage a+b(H)+c(H): one coalesced SMEM row-segment pass that     */
/* (1) sanitizes + clamps [0,1] BEFORE powf and decodes sRGB->linear into */
/* the working plane A, (2) runs the joint-bilateral H pass into B       */
/* (spatial Gaussian sigma_s = R/3 times range Gaussian against the      */
/* ORIGINAL decoded luma, normalized per output pixel => exact identity  */
/* on flat regions, ~0 weight across strong edges), and (3) optionally   */
/* accumulates the exact replicate-padded pore box H means (divisor      */
/* exactly (2r+1)) into E. Strongly cross-edge taps get ~0 range weight, */
/* so blotchy mid-frequency tone smooths while eyelash/lip/jewelry/chain */
/* edges stay crisp (zero plastic skin).                                 */
/* ------------------------------------------------------------------ */

static __global__ void fd_sr_h_kernel(const float* src, float* A, float* B, float* E,
                                      int W, int H, int R, int pr, int do_box, int is_linear,
                                      float kss, float kr, float invn_box) {
    const int TJ = FD_SR_TILE_H;
    const int HR = R > pr ? R : pr;               /* staging halo covers both windows */
    const int cols = TJ + 2 * HR;                 /* halo-staged tap columns          */
    extern __shared__ float sh[];                 /* [ws(2R+1) | r|g|b x cols]        */
    float* wsp = sh;
    float* sr  = sh + (2 * R + 1);
    float* sg  = sr + cols;
    float* sb  = sg + cols;

    /* Spatial Gaussian table is row/tile-invariant: compute once per block
     * (the wsp slot is never overwritten by column staging below). */
    for (int t = threadIdx.x; t < 2 * R + 1; t += blockDim.x) {
        float d = (float)(t - R);
        wsp[t] = expf(-(d * d) * kss);
    }

    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const size_t j0 = (size_t)jb * TJ;        /* base column of this tile         */
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < cols; t += blockDim.x) {   /* coalesced load */
                int jj = fd_sr_clampi_ll((long long)j0 - HR + t, 0, W - 1); /* replicate pad */
                size_t io = ((size_t)y * (size_t)W + (size_t)jj) * 3u;
                float r = fd_sr_san01(src[io]);   /* clamp [0,1] BEFORE powf          */
                float g = fd_sr_san01(src[io + 1u]); /* (3e38f-safe, NaN/Inf -> 0)    */
                float b = fd_sr_san01(src[io + 2u]);
                if (!is_linear) {                 /* uniform branch: decode once/tap  */
                    r = powf(r, FD_SR_GAMMA_DEC);
                    g = powf(g, FD_SR_GAMMA_DEC);
                    b = powf(b, FD_SR_GAMMA_DEC);
                }
                sr[t] = r; sg[t] = g; sb[t] = b;
            }
            __syncthreads();                      /* staged columns visible          */

            const size_t jg = j0 + threadIdx.x;   /* one thread per column            */
            if (jg < (size_t)W) {
                const int c0 = HR + threadIdx.x;  /* SMEM index of center tap d=0     */
                const float* cr = sr + c0;
                const float* cg = sg + c0;
                const float* cb = sb + c0;
                size_t ioA = ((size_t)y * (size_t)W + jg) * 3u;       /* coalesced stores */

                /* (1) working plane A: sanitized + decoded row segment. */
                A[ioA] = cr[0]; A[ioA + 1u] = cg[0]; A[ioA + 2u] = cb[0];

                /* (2) joint-bilateral H pass -> B (normalized weighted mean). */
                const float Lc = fd_sr_luma(cr[0], cg[0], cb[0]);
                float ar = 0.0f, ag = 0.0f, ab = 0.0f, wsum = 0.0f;   /* scalar regs only */
                for (int d = -R; d <= R; ++d) {
                    float tr = cr[d], tg = cg[d], tb = cb[d];
                    float dl = fd_sr_luma(tr, tg, tb) - Lc;
                    float wg = wsp[d + R] * expf(-(dl * dl) * kr);    /* joint weight   */
                    wsum += wg;                                       /* d=0 term == 1  */
                    ar += wg * tr; ag += wg * tg; ab += wg * tb;
                }
                B[ioA] = ar / wsum; B[ioA + 1u] = ag / wsum; B[ioA + 2u] = ab / wsum;

                /* (3) exact pore box H means -> E (replicate taps, divisor 2pr+1). */
                if (do_box) {
                    float br_ = 0.0f, bg_ = 0.0f, bb_ = 0.0f;         /* scalar regs only */
                    for (int d = -pr; d <= pr; ++d) {
                        br_ += cr[d]; bg_ += cg[d]; bb_ += cb[d];
                    }
                    E[ioA] = br_ * invn_box; E[ioA + 1u] = bg_ * invn_box; E[ioA + 2u] = bb_ * invn_box;
                }
            }
            __syncthreads();                                          /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Stage b(V)+e FUSED: coalesced 32x24 joint-bilateral V pass whose       */
/* per-pixel smoothed result is blended straight into dst -- masking, pore */
/* re-injection, shine suppression and clamp-before-encode run inline right */
/* after the V taps (plane C eliminated). Filter source is B               */
/* (bilateral-H output); range weights always use the ORIGINAL working     */
/* image A luma as guide staged as ONE channel, so the separable pair      */
/* approximates the full joint bilateral kernel while preserving edges.    */
/* Each thread covers TY/nty == 3 tile rows via a stride loop. Requires    */
/* box_v to have produced Dbox before this launch.                         */
/* ------------------------------------------------------------------ */

static __global__ void fd_sr_bilat_v_fused_kernel(const float* Bsrc, const float* A, const float* Dbox,
                                                  const float* skin, const float* protect, float* dst,
                                                  int W, int H, int R, float kss, float kr,
                                                  FditSkinRetouchConfig c, int has_skin, int has_prot) {
    const int TX = FD_SR_TX, TY = FD_SR_TY;      /* TX*TY == blockDim.x        */
    const int rows = TY + 2 * R;                 /* halo-staged tap rows       */
    const int nty = blockDim.x / TX;             /* row-stride width           */
    extern __shared__ float sh[];                /* [B:r,g,b][guide-luma][ws]   */
    float* br = sh;
    float* bg = br + rows * TX;
    float* bb = bg + rows * TX;
    float* gl = bb + rows * TX;                  /* Rec.709 luma of guide plane A (1-ch), rows x TX */
    float* wsp = gl + (size_t)rows * TX;         /* spatial table after all planes   */

    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;

    /* Spatial Gaussian table is tile-invariant: compute once per block.
     * The wsp slot sits past every staged plane and is never overwritten. */
    for (int t = threadIdx.x; t < 2 * R + 1; t += blockDim.x) {
        float d = (float)(t - R);
        wsp[t] = expf(-(d * d) * kss);
    }

    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const size_t x0 = (size_t)xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const size_t i0 = (size_t)yb * TY;
            for (int r = ty; r < rows; r += nty) {                   /* coalesced load */
                int gr = fd_sr_clampi_ll((long long)i0 - R + r, 0, H - 1); /* replicate pad */
                size_t gcx = x0 + tx;                                /* pad cols clamped */
                if (gcx >= (size_t)W) gcx = (size_t)W - 1;           /* never stored     */
                size_t io = ((size_t)gr * (size_t)W + gcx) * 3u;
                int smi = r * TX + tx;
                br[smi] = Bsrc[io]; bg[smi] = Bsrc[io + 1u]; bb[smi] = Bsrc[io + 2u];
                gl[smi] = fd_sr_luma(A[io], A[io + 1u], A[io + 2u]);   /* 1-ch guide luma */
            }
            __syncthreads();                      /* staged taps visible              */

            for (int cy = ty; cy < TY; cy += nty) {                  /* TY/nty == 3 rows per thread */
                const size_t gi = i0 + (size_t)cy, gx = x0 + (size_t)tx;
                if (gi >= (size_t)H || gx >= (size_t)W) continue;
                const size_t i = gi * (size_t)W + gx;
                const size_t io = i * 3u;                            /* int64-safe offset */

                const int crow = cy + R;                             /* center guide row in SMEM */
                const float Lc = gl[crow * TX + tx];                 /* precomputed guide luma   */
                float ar = 0.0f, ag = 0.0f, ab = 0.0f, wsum = 0.0f;  /* scalar regs only */
                for (int d = -R; d <= R; ++d) {
                    int rr = crow + d;                               /* contiguous-x taps */
                    float tr = br[rr * TX + tx], tg = bg[rr * TX + tx], tb = bb[rr * TX + tx];
                    float dl = gl[rr * TX + tx] - Lc;                /* guide luma tap */
                    float wg = wsp[d + R] * expf(-(dl * dl) * kr);   /* joint weight */
                    wsum += wg;                                      /* d=0 term == 1 */
                    ar += wg * tr; ag += wg * tg; ab += wg * tb;
                }
                const float s0 = ar / wsum, s1 = ag / wsum, s2 = ab / wsum;  /* smoothed S in regs */

                /* ---- fused stage e: masking, pore re-injection, shine, encode ---- */
                float wsk = has_skin ? fd_sr_san01(skin[i]) : 1.0f;  /* NULL mask skips cleanly */
                if (has_skin && c.invert_mask != 0) wsk = 1.0f - wsk;
                float wpr = has_prot ? fd_sr_san01(protect[i]) : 0.0f;
                float w = c.opacity * wsk * (1.0f - wpr);

                const float a0 = A[io], a1 = A[io + 1u], a2 = A[io + 2u];   /* working image */
                float r, g, b;
                if (!(w > 0.0f)) {                                         /* masked-out passthrough */
                    r = a0; g = a1; b = a2;
                } else {
                    const float k = c.smooth_strength * w;                        /* blend gain   */
                    const float ppw = w * c.pore_preserve * c.smooth_strength;   /* pore gain    */
                    r = a0 + k * (s0 - a0) + ppw * (a0 - Dbox[io]);              /* + pore_preserve*HF */
                    g = a1 + k * (s1 - a1) + ppw * (a1 - Dbox[io + 1u]);
                    b = a2 + k * (s2 - a2) + ppw * (a2 - Dbox[io + 2u]);

                    if (c.shine_suppress > 0.0f) {                             /* glare spikes only */
                        float Lr = fd_sr_luma(r, g, b);
                        if (Lr > c.shine_threshold) {                          /* thr <= 0.98 => denom >= 0.02 */
                            float t = (Lr - c.shine_threshold) / (1.0f - c.shine_threshold);
                            if (t > 1.0f) t = 1.0f;                            /* ramp saturates at white */
                            float f = c.shine_suppress * w * t;                /* hue-preserving multiplicative pull */
                            float scale = 1.0f + f * (c.shine_threshold / fmaxf(Lr, 1e-6f) - 1.0f); /* pull toward thr */
                            r *= scale; g *= scale; b *= scale;
                        }
                    }
                }

                /* Clamp [0,1] BEFORE powf in BOTH modes (non-finite falls back to work). */
                if (!isfinite(r)) r = a0; else r = fminf(fmaxf(r, 0.0f), 1.0f);
                if (!isfinite(g)) g = a1; else g = fminf(fmaxf(g, 0.0f), 1.0f);
                if (!isfinite(b)) b = a2; else b = fminf(fmaxf(b, 0.0f), 1.0f);
                if (c.is_linear == 0) {                                        /* uniform encode branch */
                    r = powf(r, FD_SR_GAMMA_ENC);
                    g = powf(g, FD_SR_GAMMA_ENC);
                    b = powf(b, FD_SR_GAMMA_ENC);
                }
                dst[io] = r; dst[io + 1u] = g; dst[io + 2u] = b;               /* coalesced store */
            }
            __syncthreads();                                          /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Stage c(V): exact separable pore box means, vertical pass.            */
/* Replicate-padded window semantics with divisor exactly (2r+1): every  */
/* replicated boundary tap counts as its own term (identical to the      */
/* fdit_mask_feather contract).                                          */
/* ------------------------------------------------------------------ */

static __global__ void fd_sr_box_v_kernel(const float* E, float* D,
                                          int W, int H, int R, float invn) {
    const int TX = FD_SR_TX, TY = FD_SR_TY;
    const int rows = TY + 2 * R;                 /* R == pore radius here [1..4] */
    const int nty = blockDim.x / TX;
    extern __shared__ float sh[];                /* [r|g|b] x rows x TX          */
    float* sr = sh; float* sg = sh + rows * TX; float* sb = sg + rows * TX;

    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;

    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const size_t x0 = (size_t)xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const size_t i0 = (size_t)yb * TY;
            for (int r = ty; r < rows; r += nty) {                   /* coalesced load */
                int gr = fd_sr_clampi_ll((long long)i0 - R + r, 0, H - 1); /* replicate pad */
                size_t gcx = x0 + tx;
                if (gcx >= (size_t)W) gcx = (size_t)W - 1;           /* pad cols never stored */
                size_t io = ((size_t)gr * (size_t)W + gcx) * 3u;
                int smi = r * TX + tx;
                sr[smi] = E[io]; sg[smi] = E[io + 1u]; sb[smi] = E[io + 2u];
            }
            __syncthreads();
            for (int cy = ty; cy < TY; cy += nty) {                  /* TY/nty == 3 rows per thread */
                const size_t gi = i0 + (size_t)cy, gx = x0 + (size_t)tx;
                if (gi < (size_t)H && gx < (size_t)W) {
                    float ar = 0.0f, ag = 0.0f, ab = 0.0f;           /* scalar regs only */
                    for (int d = -R; d <= R; ++d) {                  /* contiguous-x taps */
                        int rr = cy + d + R;
                        ar += sr[rr * TX + tx]; ag += sg[rr * TX + tx]; ab += sb[rr * TX + tx];
                    }
                    size_t io = (gi * (size_t)W + gx) * 3u;          /* coalesced store */
                    D[io] = ar * invn; D[io + 1u] = ag * invn; D[io + 2u] = ab * invn;
                }
            }
            __syncthreads();                                         /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Wave FD-W30o Speed-of-Light kernels (2 launches instead of 3).      */
/* ------------------------------------------------------------------ */

/* SFU gamma pair: v > 0 ? exp2f(GAMMA*log2f(v)) : 0 -- 3 SFU insns vs ~25-insn
 * powf; v == 0 maps to exact 0.0f and v == 1 to exact 1.0f (log2f(1) == 0),
 * accuracy <= 5e-7 over [0,1]. Callers feed sanitized [0,1] values only. */
static __device__ __forceinline__ float fd_sr_gdec(float v) {
    return v > 0.0f ? exp2f(FD_SR_GAMMA_DEC * log2f(v)) : 0.0f;
}
static __device__ __forceinline__ float fd_sr_genc(float v) {
    return v > 0.0f ? exp2f(FD_SR_GAMMA_ENC * log2f(v)) : 0.0f;
}

/* ------------------------------------------------------------------ */
/* SoL kernel 1 -- upgraded fused H pass: sanitize+clamp[0,1]+SFU gamma
 * decode into A, joint-bilateral H pass into B, exact pore-box H means
 * into E (do_box == 1 only). Stages r|g|b AND precomputed luma sl in
 * dynamic SMEM (4*cols + (2R+1) floats, ~4.7 KiB @ TJ=256, R<=16) so the
 * inner loop never recomputes fd_sr_luma for its 2R+1 taps, and uses the
 * hardware SFU exp2f(-(dl*dl)*kr_l2e) range weight (MUFU.EX2, 1 insn vs
 * the 15-insn expf). The d = 0 tap is unrolled out (wsum = 1, center RGB)
 * and d = 1..R runs symmetrically sharing wsp[R+d] across the (-d,+d) pair.
 * Semantics are identical to fd_sr_h_kernel up to SFU rounding.         */
/* ------------------------------------------------------------------ */

static __global__ void fd_sr_h_sol(const float* src, float* A, float* B, float* E,
                                   int W, int H, int R, int pr, int do_box, int is_linear,
                                   float kss, float kr_l2e, float invn_box) {
    const int TJ = FD_SR_TILE_H;
    const int HR = R > pr ? R : pr;               /* staging halo covers both windows */
    const int cols = TJ + 2 * HR;                 /* halo-staged tap columns          */
    extern __shared__ float sh[];                 /* [ws(2R+1) | r|g|b|l x cols]      */
    float* wsp = sh;
    float* sr  = sh + (2 * R + 1);
    float* sg  = sr + cols;
    float* sb  = sg + cols;
    float* sl  = sb + cols;                       /* precomputed Rec.709 tap luma     */

    /* Spatial Gaussian table is row/tile-invariant: compute once per block. */
    for (int t = threadIdx.x; t < 2 * R + 1; t += blockDim.x) {
        float d = (float)(t - R);
        wsp[t] = expf(-(d * d) * kss);
    }

    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const size_t j0 = (size_t)jb * TJ;        /* base column of this tile         */
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < cols; t += blockDim.x) {   /* coalesced load */
                int jj = fd_sr_clampi_ll((long long)j0 - HR + t, 0, W - 1); /* replicate pad */
                size_t io = ((size_t)y * (size_t)W + (size_t)jj) * 3u;
                float r = fd_sr_san01(src[io]);   /* clamp [0,1] BEFORE gamma decode   */
                float g = fd_sr_san01(src[io + 1u]); /* (3e38f-safe, NaN/Inf -> 0)     */
                float b = fd_sr_san01(src[io + 2u]);
                if (!is_linear) {                 /* uniform branch: decode once/tap   */
                    r = fd_sr_gdec(r);
                    g = fd_sr_gdec(g);
                    b = fd_sr_gdec(b);
                }
                sr[t] = r; sg[t] = g; sb[t] = b;
                sl[t] = fd_sr_luma(r, g, b);      /* luma staged ONCE per tap         */
            }
            __syncthreads();                      /* staged columns visible           */

            const size_t jg = j0 + threadIdx.x;   /* one thread per column            */
            if (jg < (size_t)W) {
                const int c0 = HR + threadIdx.x;  /* SMEM index of center tap d=0     */
                const float* cr = sr + c0;
                const float* cg = sg + c0;
                const float* cb = sb + c0;
                const float* cl = sl + c0;
                size_t ioA = ((size_t)y * (size_t)W + jg) * 3u;       /* coalesced stores */

                /* (1) working plane A: sanitized + decoded row segment. */
                A[ioA] = cr[0]; A[ioA + 1u] = cg[0]; A[ioA + 2u] = cb[0];

                /* (2) joint-bilateral H pass -> B; d=0 tap unrolled out. */
                const float Lc = cl[0];
                float ar = cr[0], ag = cg[0], ab = cb[0], wsum = 1.0f; /* scalar regs only */
                for (int d = 1; d <= R; ++d) {
                    const float ws = wsp[R + d];               /* shared spatial weight   */
                    const float dlm = cl[-d] - Lc, dlp = cl[d] - Lc;
                    const float wm = ws * exp2f(-(dlm * dlm) * kr_l2e);   /* SFU range wt */
                    const float wp = ws * exp2f(-(dlp * dlp) * kr_l2e);
                    wsum += wm + wp;
                    ar += wm * cr[-d] + wp * cr[d];
                    ag += wm * cg[-d] + wp * cg[d];
                    ab += wm * cb[-d] + wp * cb[d];
                }
                B[ioA] = ar / wsum; B[ioA + 1u] = ag / wsum; B[ioA + 2u] = ab / wsum;

                /* (3) exact pore box H means -> E (replicate taps, divisor 2pr+1). */
                if (do_box) {
                    float br_ = 0.0f, bg_ = 0.0f, bb_ = 0.0f;         /* scalar regs only */
                    for (int d = -pr; d <= pr; ++d) {
                        br_ += cr[d]; bg_ += cg[d]; bb_ += cb[d];
                    }
                    E[ioA] = br_ * invn_box; E[ioA + 1u] = bg_ * invn_box; E[ioA + 2u] = bb_ * invn_box;
                }
            }
            __syncthreads();                                          /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* SoL kernel 2 -- fused box-V + bilateral-V + final blend in ONE launch
 * (the legacy fd_sr_box_v_kernel and the separate Dbox plane are gone).
 * 32x32 tiles over 32x8 blocks (4 tile rows per thread; SMEM
 * 4*(32+2R)*32*4 + (2R+1)*4 <= 32,900 B <= 48 KiB even at max R=16).
 * Stages B (r|g|b) and the guide luma gl (from A) in SMEM with the same
 * coalesced load as legacy. The effective weight w is computed FIRST and
 * any pixel with !(w > 0.0f) skips the ENTIRE 2R+1 bilateral exp2f loop
 * AND all Ebox reads -- it just clamp/re-encodes A straight to dst (huge
 * win on masked portraits where 70-85% of pixels have w == 0). For
 * w > 0 the symmetric V loop shares wsp[R+d] across the (-d,+d) pair with
 * SFU exp2f range weights, and the pore box V mean is computed inline via
 * __ldg over the 2pr+1 <= 9 clamped Ebox rows (all L1/L2 hits with the
 * coalesced TX=32 warps, ZERO extra SMEM). Exact blend + shine suppression
 * + clamp-before-encode + dst write follow legacy semantics.            */
/* ------------------------------------------------------------------ */

static __global__ void fd_sr_bilat_v_fused_sol(const float* Bsrc, const float* A, const float* Ebox,
                                               const float* skin, const float* protect, float* dst,
                                               int W, int H, int R, int pr, int do_box,
                                               float kss, float kr_l2e, float invn_box,
                                               FditSkinRetouchConfig c, int has_skin, int has_prot) {
    const int TX = FD_SR_TX, TY = FD_SR_TY_SOL;   /* TX*TY == blockDim.x             */
    const int rows = TY + 2 * R;                  /* halo-staged tap rows            */
    const int nty = blockDim.x / TX;              /* row-stride width (8)            */
    extern __shared__ float sh[];                 /* [B:r,g,b][guide-luma][ws]       */
    float* br = sh;
    float* bg = br + rows * TX;
    float* bb = bg + rows * TX;
    float* gl = bb + rows * TX;                   /* Rec.709 luma of guide plane A   */
    float* wsp = gl + (size_t)rows * TX;          /* spatial table after all planes  */

    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;

    /* Spatial Gaussian table is tile-invariant: compute once per block. */
    for (int t = threadIdx.x; t < 2 * R + 1; t += blockDim.x) {
        float d = (float)(t - R);
        wsp[t] = expf(-(d * d) * kss);
    }

    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const size_t x0 = (size_t)xb * TX;
        for (int yb = blockIdx.y; (size_t)yb * TY < (size_t)H; yb += gridDim.y) {
            const size_t i0 = (size_t)yb * TY;
            for (int r = ty; r < rows; r += nty) {                   /* coalesced load */
                int gr = fd_sr_clampi_ll((long long)i0 - R + r, 0, H - 1); /* replicate pad */
                size_t gcx = x0 + tx;                                /* pad cols clamped */
                if (gcx >= (size_t)W) gcx = (size_t)W - 1;           /* never stored     */
                size_t io = ((size_t)gr * (size_t)W + gcx) * 3u;
                int smi = r * TX + tx;
                br[smi] = Bsrc[io]; bg[smi] = Bsrc[io + 1u]; bb[smi] = Bsrc[io + 2u];
                gl[smi] = fd_sr_luma(A[io], A[io + 1u], A[io + 2u]);   /* 1-ch guide luma */
            }
            __syncthreads();                      /* staged taps visible             */

            for (int cy = ty; cy < TY; cy += nty) {                  /* TY/nty == 4 rows/thread */
                const size_t gi = i0 + (size_t)cy, gx = x0 + (size_t)tx;
                if (gi >= (size_t)H || gx >= (size_t)W) continue;
                const size_t i = gi * (size_t)W + gx;
                const size_t io = i * 3u;                            /* int64-safe offset */

                /* ---- effective weight FIRST -> early skip before ALL work ---- */
                float wsk = has_skin ? fd_sr_san01(skin[i]) : 1.0f;  /* NULL mask skips cleanly */
                if (has_skin && c.invert_mask != 0) wsk = 1.0f - wsk;
                float wpr = has_prot ? fd_sr_san01(protect[i]) : 0.0f;
                float w = c.opacity * wsk * (1.0f - wpr);

                const float a0 = A[io], a1 = A[io + 1u], a2 = A[io + 2u];   /* working image */
                float r, g, b;
                if (!(w > 0.0f)) {                                         /* background/protected: */
                    r = a0; g = a1; b = a2;      /* skip bilateral AND box entirely */
                } else {
                    const int crow = cy + R;                             /* center guide row in SMEM */
                    const float Lc = gl[crow * TX + tx];                 /* precomputed guide luma   */
                    float ar = br[crow * TX + tx], ag = bg[crow * TX + tx],
                          ab = bb[crow * TX + tx], wsum = 1.0f;          /* d=0 tap unrolled out    */
                    for (int d = 1; d <= R; ++d) {
                        const float ws = wsp[R + d];                     /* shared spatial weight   */
                        const float dlm = gl[(crow - d) * TX + tx] - Lc;
                        const float dlp = gl[(crow + d) * TX + tx] - Lc;
                        const float wm = ws * exp2f(-(dlm * dlm) * kr_l2e);   /* SFU range wt */
                        const float wp = ws * exp2f(-(dlp * dlp) * kr_l2e);
                        wsum += wm + wp;
                        ar += wm * br[(crow - d) * TX + tx] + wp * br[(crow + d) * TX + tx];
                        ag += wm * bg[(crow - d) * TX + tx] + wp * bg[(crow + d) * TX + tx];
                        ab += wm * bb[(crow - d) * TX + tx] + wp * bb[(crow + d) * TX + tx];
                    }
                    const float s0 = ar / wsum, s1 = ag / wsum, s2 = ab / wsum;

                    const float k = c.smooth_strength * w;                        /* blend gain   */
                    r = a0 + k * (s0 - a0);
                    g = a1 + k * (s1 - a1);
                    b = a2 + k * (s2 - a2);

                    if (do_box) {                          /* INLINE pore box V via __ldg: */
                        const float ppw = w * c.pore_preserve * c.smooth_strength; /* pore gain */
                        float dr = 0.0f, dg = 0.0f, db = 0.0f;    /* scalar regs only       */
                        for (int d = -pr; d <= pr; ++d) {         /* 2pr+1 <= 9 clamped rows  */
                            int gr2 = fd_sr_clampi_ll((long long)gi + d, 0, H - 1);
                            size_t eo = ((size_t)gr2 * (size_t)W + gx) * 3u;
                            dr += __ldg(Ebox + eo); dg += __ldg(Ebox + eo + 1u); db += __ldg(Ebox + eo + 2u);
                        }
                        dr *= invn_box; dg *= invn_box; db *= invn_box;   /* exact divisor    */
                        r += ppw * (a0 - dr);
                        g += ppw * (a1 - dg);
                        b += ppw * (a2 - db);
                    }

                    if (c.shine_suppress > 0.0f) {                             /* glare spikes only */
                        float Lr = fd_sr_luma(r, g, b);
                        if (Lr > c.shine_threshold) {                          /* thr <= 0.98 => denom >= 0.02 */
                            float t = (Lr - c.shine_threshold) / (1.0f - c.shine_threshold);
                            if (t > 1.0f) t = 1.0f;                            /* ramp saturates at white */
                            float f = c.shine_suppress * w * t;                /* hue-preserving multiplicative pull */
                            float scale = 1.0f + f * (c.shine_threshold / fmaxf(Lr, 1e-6f) - 1.0f); /* pull toward thr */
                            r *= scale; g *= scale; b *= scale;
                        }
                    }
                }

                /* Clamp [0,1] BEFORE gamma encode in BOTH modes (non-finite falls back to work). */
                if (!isfinite(r)) r = a0; else r = fminf(fmaxf(r, 0.0f), 1.0f);
                if (!isfinite(g)) g = a1; else g = fminf(fmaxf(g, 0.0f), 1.0f);
                if (!isfinite(b)) b = a2; else b = fminf(fmaxf(b, 0.0f), 1.0f);
                if (c.is_linear == 0) {                                        /* uniform encode branch */
                    r = fd_sr_genc(r);
                    g = fd_sr_genc(g);
                    b = fd_sr_genc(b);
                }
                dst[io] = r; dst[io + 1u] = g; dst[io + 2u] = b;               /* coalesced store */
            }
            __syncthreads();                                          /* SMEM reuse barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static -- nm -g shows exactly the two FDIT_API exports). */
/* ------------------------------------------------------------------ */

static int fd_sr_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

/* uintptr wrap-safe byte-range intersection test. Overflow => treat as overlap. */
static int fd_sr_ranges_overlap(const void* a, size_t asize, const void* b, size_t bsize) {
    uintptr_t as = (uintptr_t)a, bs = (uintptr_t)b;
    uintptr_t ae = as + asize, be = bs + bsize;
    if (ae < as || be < bs) return 1;                  /* wrap: reject defensively */
    return as < be && bs < ae;
}

/* NaN-safe clamp into the documented range (NaN maps to lo, +Inf to hi). */
static float fd_sr_clampf(float v, float lo, float hi) {
    if (!(v >= lo)) return lo;
    if (v > hi) return hi;
    return v;
}

static int fd_sr_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Alloc-once scratch cache (process lifetime): avoids a per-call multi-GB cudaMalloc
 * inside the hot path while keeping repeated calls at VRAM delta==0. The caller holds
 * g_sr_scratch_mtx across acquisition AND all kernel launches so concurrent calls can
 * never race on buffer growth/retirement mid-flight. */
static float* g_sr_scratch = NULL;
static size_t g_sr_scratch_cap = 0;
static std::mutex g_sr_scratch_mtx;

/* Process-exit cleanup registered once via std::atexit on the first apply call:
 * frees the cached scratch pool under the SAME mutex so no bytes leak past main()
 * while warm repeated calls keep VRAM delta==0 (the pool is never freed mid-run). */
static void fd_sr_scratch_release() {
    std::lock_guard<std::mutex> lk(g_sr_scratch_mtx);
    if (g_sr_scratch != NULL) {
        cudaFree(g_sr_scratch);
        g_sr_scratch = NULL;
        g_sr_scratch_cap = 0;
    }
}

/* ------------------------------------------------------------------ */
/* Public C API                                                         */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_skin_retouch_default_config(FditSkinRetouchConfig* out_cfg) {
    if (out_cfg == NULL) return;                       /* NULL-safe no-op      */
    out_cfg->smooth_strength   = 0.65f;
    out_cfg->spatial_radius_px = 6;
    out_cfg->range_sigma       = 0.12f;
    out_cfg->pore_preserve     = 1.0f;
    out_cfg->pore_radius_px    = 2;
    out_cfg->shine_suppress    = 0.5f;
    out_cfg->shine_threshold   = 0.85f;
    out_cfg->opacity           = 1.0f;
    out_cfg->is_linear         = 0;
    out_cfg->invert_mask       = 0;
    out_cfg->reserved[0]       = 0;
    out_cfg->reserved[1]       = 0;
}

FDIT_API void fdit_skin_retouch_apply_f32(const float* src, float* dst,
                                          const float* skin_mask, const float* protect_mask,
                                          int width, int height,
                                          const FditSkinRetouchConfig* cfg, cudaStream_t stream) {
    /* Invalid required args / dims: silent no-op leaving dst untouched. */
    if (src == NULL || dst == NULL || width <= 0 || height <= 0) return;
    size_t n = 0;
    if (!fd_sr_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return;
    size_t rgb_bytes = 0;
    if (!fd_sr_mul_ok(n, 3u * sizeof(float), &rgb_bytes)) return;

    /* Overlap rejection (NULL masks skip their checks entirely):
     * - partial src/dst overlap rejected (full dst == src in-place allowed);
     * - any dst-vs-mask range intersection rejected (dst side measured at full
     *   RGB-plane granularity; covers dst == mask and any partial aliasing). */
    if (src != dst && fd_sr_ranges_overlap(src, rgb_bytes, dst, rgb_bytes)) return;
    if (skin_mask != NULL && fd_sr_ranges_overlap(dst, rgb_bytes, skin_mask, n * sizeof(float))) return;
    if (protect_mask != NULL && fd_sr_ranges_overlap(dst, rgb_bytes, protect_mask, n * sizeof(float))) return;

    /* Config: NULL selects defaults; every field clamped into its documented range. */
    FditSkinRetouchConfig dflt;
    const FditSkinRetouchConfig* src_cfg = cfg;
    if (src_cfg == NULL) { fdit_skin_retouch_default_config(&dflt); src_cfg = &dflt; }
    FditSkinRetouchConfig c;
    c.smooth_strength   = fd_sr_clampf(src_cfg->smooth_strength,   0.0f,   1.0f);
    c.spatial_radius_px = fd_sr_clampi(src_cfg->spatial_radius_px, 2,      16);
    c.range_sigma       = fd_sr_clampf(src_cfg->range_sigma,       0.02f,  0.40f);
    c.pore_preserve     = fd_sr_clampf(src_cfg->pore_preserve,     0.0f,   1.0f);
    c.pore_radius_px    = fd_sr_clampi(src_cfg->pore_radius_px,    1,      4);
    c.shine_suppress    = fd_sr_clampf(src_cfg->shine_suppress,    0.0f,   1.0f);
    c.shine_threshold   = fd_sr_clampf(src_cfg->shine_threshold,   0.65f,  0.98f);
    c.opacity           = fd_sr_clampf(src_cfg->opacity,           0.0f,   1.0f);
    c.is_linear         = src_cfg->is_linear != 0 ? 1 : 0;
    c.invert_mask       = src_cfg->invert_mask != 0 ? 1 : 0;
    c.reserved[0] = 0; c.reserved[1] = 0;

    /* Neutral paths: bit-exact D2D copy guarded by (dst != src); no scratch at all. */
    if (c.opacity <= 0.0f || (c.smooth_strength <= 0.0f && c.shine_suppress <= 0.0f)) {
        if (dst != src) cudaMemcpyAsync(dst, src, rgb_bytes, cudaMemcpyDeviceToDevice, stream);
        return;
    }

    /* Dynamic per-call legacy toggle (read on EVERY call): FDIT_SKIN_RETOUCH_LEGACY=1
     * runs the verbatim W23b 3-launch pipeline for A/B testing; anything else takes
     * the W30o 2-launch Speed-of-Light path below. */
    const char* lg_env = getenv("FDIT_SKIN_RETOUCH_LEGACY");
    const bool legacy_path = lg_env != NULL && lg_env[0] == '1' && lg_env[1] == '\0';

    const int R = c.spatial_radius_px;            /* [2..16] clamped             */
    const int pr = c.pore_radius_px;              /* [1..4] clamped              */
    const int do_box = c.pore_preserve > 0.0f ? 1 : 0;

    /* Bilateral Gaussian constants: sigma_s = R/3 spatial truncation, range sigma_r. */
    const float sig_s = (float)R / 3.0f;
    const float kss = 0.5f / (sig_s * sig_s);
    const float kr = 0.5f / (c.range_sigma * c.range_sigma);
    const float kr_l2e = kr * FD_SR_LOG2E;               /* SFU exp2f range weight base   */
    const float invn_box = 1.0f / (float)(2 * pr + 1);   /* exact separable divisor */

    /* Alloc-once cached scratch, COMPACT per path: legacy A|B|E|D (4 RGB planes),
     * SoL A|B (2 planes, -50% VRAM) or A|B|Ebox (3 planes, -25% VRAM; the Dbox plane
     * and fd_sr_box_v_kernel are completely eliminated). The mutex is held across
     * acquisition AND every kernel launch below. Failure => clean no-op. */
    const unsigned planes = legacy_path ? 4u : (do_box != 0 ? 3u : 2u);
    size_t scratch_bytes = 0;
    if (!fd_sr_mul_ok(rgb_bytes, planes, &scratch_bytes)) return;
    std::lock_guard<std::mutex> sr_lock(g_sr_scratch_mtx);   /* held through all launches */
    static std::once_flag sr_atexit_once;
    std::call_once(sr_atexit_once, []() { std::atexit(fd_sr_scratch_release); });
    if (g_sr_scratch == NULL || g_sr_scratch_cap < scratch_bytes) {
        float* nb = NULL;
        if (cudaMalloc(&nb, scratch_bytes) != cudaSuccess) return;   /* nothing held: clean no-op */
        if (g_sr_scratch != NULL) cudaFree(g_sr_scratch);            /* retire smaller buffer     */
        g_sr_scratch = nb; g_sr_scratch_cap = scratch_bytes;
    }
    float* buf = g_sr_scratch;

    float* A = buf;                    /* working image (sanitize/decode)      */
    float* B = buf + 3u * n;           /* bilateral-H scratch                  */

    /* Tile grids: int64-safe tile counts capped at 65535 (stride loops cover rest). */
    unsigned gxh = (unsigned)(((size_t)width + FD_SR_TILE_H - 1) / FD_SR_TILE_H);
    unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
    unsigned gxv = (unsigned)(((size_t)width + FD_SR_TX - 1) / FD_SR_TX);
    unsigned gyv_l = (unsigned)(((size_t)height + FD_SR_TY - 1) / FD_SR_TY);
    unsigned gyv_s = (unsigned)(((size_t)height + FD_SR_TY_SOL - 1) / FD_SR_TY_SOL);
    if (gxh > 65535u) gxh = 65535u;
    if (gxv > 65535u) gxv = 65535u;
    if (gyh > 65535u) gyh = 65535u;
    if (gyv_l > 65535u) gyv_l = 65535u;
    if (gyv_s > 65535u) gyv_s = 65535u;
    const dim3 gh(gxh, gyh);

    if (legacy_path) {
        /* Verbatim W23b pipeline: planes A|B|E|D, three launches. */
        float* Ebox = buf + 6u * n;        /* pore-box H scratch (consumed by boxV) */
        float* Dbox = buf + 9u * n;        /* pore-box result / HF source           */
        const dim3 gv(gxv, gyv_l);

        /* SMEM budgets (dynamic): fused H ~3.6KB max, fused V+e ~28.8KB max (<48KB), box V ~12KB. */
        const int HR = R > pr ? R : pr;               /* fused-H staging halo        */
        const size_t rows_v = (size_t)FD_SR_TY + 2u * (size_t)R;
        const size_t sm_h  = ((size_t)(2 * R + 1) + 3u * ((size_t)FD_SR_TILE_H + 2u * (size_t)HR)) * sizeof(float);
        const size_t sm_bv = (4u * rows_v * (size_t)FD_SR_TX + (size_t)(2 * R + 1)) * sizeof(float);
        const size_t sm_ev = (3u * ((size_t)FD_SR_TY + 2u * (size_t)pr) * (size_t)FD_SR_TX) * sizeof(float);

        fd_sr_h_kernel<<<gh, FD_SR_BLOCK, sm_h, stream>>>(src, A, B, do_box ? Ebox : B,
                                                          width, height, R, pr, do_box, c.is_linear,
                                                          kss, kr, invn_box);

        if (do_box) {                                 /* exact separable box means of A */
            fd_sr_box_v_kernel<<<gv, FD_SR_BLOCK, sm_ev, stream>>>(Ebox, Dbox, width, height, pr, invn_box);
        }

        /* Fused V pass + final blend: box_v above has produced Dbox before this launch. */
        fd_sr_bilat_v_fused_kernel<<<gv, FD_SR_BLOCK, sm_bv, stream>>>(
            B, A, do_box ? Dbox : A,                  /* skipped box => Dbox aliases A => HF == 0 */
            skin_mask, protect_mask, dst, width, height, R, kss, kr, c,
            skin_mask != NULL ? 1 : 0, protect_mask != NULL ? 1 : 0);
    } else {
        /* W30o Speed-of-Light path: TWO launches over the compact A|B(|Ebox) pool. */
        float* Ebox = do_box ? buf + 6u * n : B;     /* unused when !do_box          */
        const dim3 gv(gxv, gyv_s);

        /* SMEM budgets (dynamic): SoL H ~4.7KB max, SoL fused V+box <= 32,900 B (<48KB). */
        const int HR = R > pr ? R : pr;               /* fused-H staging halo        */
        const size_t rows_s = (size_t)FD_SR_TY_SOL + 2u * (size_t)R;
        const size_t sm_h_sol   = ((size_t)(2 * R + 1) + 4u * ((size_t)FD_SR_TILE_H + 2u * (size_t)HR)) * sizeof(float);
        const size_t sm_bv_sol  = (4u * rows_s * (size_t)FD_SR_TX + (size_t)(2 * R + 1)) * sizeof(float);

        fd_sr_h_sol<<<gh, FD_SR_BLOCK, sm_h_sol, stream>>>(src, A, B, do_box ? Ebox : B,
                                                           width, height, R, pr, do_box, c.is_linear,
                                                           kss, kr_l2e, invn_box);

        /* Fused box-V + bilateral-V + final blend in ONE launch; sr_lock is released
         * when this scope exits -- after ALL launches completed. */
        fd_sr_bilat_v_fused_sol<<<gv, FD_SR_BLOCK, sm_bv_sol, stream>>>(
            B, A, do_box ? Ebox : A,                  /* skipped box => Ebox aliases A (unused) */
            skin_mask, protect_mask, dst,
            width, height, R, pr, do_box, kss, kr_l2e, invn_box, c,
            skin_mask != NULL ? 1 : 0, protect_mask != NULL ? 1 : 0);
    }

    /* Scratch stays in the alloc-once cache (no per-call free): repeated calls
     * keep VRAM delta==0 and the hot path never touches cudaMalloc/cudaFree.
     * The one-time std::atexit handler above frees it at process exit. */
}
