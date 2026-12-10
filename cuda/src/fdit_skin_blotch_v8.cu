/* Ferrite-DiT Wave FD-W25a — Pure-CUDA V8 3-Band OKLab Optical Skin-Blotch Evening &
 * Chain-Shielded Frequency Equalizer (fdit_skin_blotch_v8). See fdit_skin_blotch_v8.h for the
 * full pipeline contract. Hygiene notes honored throughout this translation unit:
 *   - ALL pointers on the public API are CUDA DEVICE pointers: zero H2D/D2H staging on the compute
 *     path (the only cudaMemcpy is the bit-exact DeviceToDevice 3x-uint32_t passthrough copy taken
 *     when opacity <= 0). Every cudaMemcpy byte count is an explicit sizeof(T) product, never a bare
 *     element count.
 *   - Alloc-once process-global mutex-guarded scratch pool (raw pointers + std::atexit release hook
 *     -> no C++ dtors leak into nm); the scratch mutex is held across scratch acquisition AND every
 *     kernel launch; an implicit device sync happens only when the pool must grow/realloc (cudaMalloc),
 *     never per call -> zero VRAM leak, zero churn.
 *   - ALL static __global__ kernels live at file scope OUTSIDE any anonymous namespace and are
 *     `static`, so nm -g --defined-only exports exactly the two FDIT_API T symbols.
 *   - Kernels use scalar registers + shared memory only: no local stack arrays anywhere. ZERO FP64 in
 *     any device stage (all box/gaussian/guided math is FP32 with exact replicate-padded sliding-window
 *     semantics; var_L = max(0, mean_x2 - mean_x*mean_x) is computed from full-plane means so the
 *     catastrophic-cancellation window is bounded and chunk-reset every FD_SB_CHUNK rows/cols).
 *   - Precision policy: standard-precision libdevice exp2f/log2f/expf/cbrtf/hypotf/atan2f/fmodf are
 *     used (not the reduced-precision __ variants) so the CPU golden reference in test_skin_blotch_v8.cpp
 *     stays within the required 8e-5 parity budget. The Gaussian weight table is rebuilt per block in
 *     shared memory from expf and normalized by a host-computed double-precision reciprocal sum that is
 *     passed in as a kernel argument (identical value on both sides of the parity check).
 */

#include "fdit_skin_blotch_v8.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>

#define FD_SB_BLOCK      256                 /* pointwise + box threads/block */
#define FD_SB_CHUNK      256                 /* horizontal sliding-window strip width (columns/block) */
#define FD_SB_VCHUNK     512                 /* vertical sliding-window chunk length (rows/block-chunk):
                                              * amortizes the O(2R+1) seed taps over far more output rows
                                              * than FD_SB_CHUNK would at the broad radii. */
#define FD_SB_VSTRIP     64                  /* SoL fast-path Gaussian-V strip height (rows per tile) */
#define FD_SB_RG_CAP     48                  /* UHF Gaussian radius cap (sig capped at 16 -> rg <= 48) */
#define FD_SB_NPLANES    24                  /* L0,A0,B0,VAR,LS,GH,HU,HU2,HS,HSP,HS2,HSP2,CA,CB,HA,HB,MAM..MBCB */
#define FD_SB_PI         3.14159265358979f

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_sb_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf/3e38-safe -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* Smoothstep with the contract's argument order (e0, e1, x): every call site passes (lo, hi, value). */
static __device__ __forceinline__ float fd_sb_sstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

/* Fast exp2/log2-domain pow (sRGB transfer): pow(x,y) == exp2(y*log2(x)), x > 0. */
static __device__ __forceinline__ float fd_sb_pow_fast(float x, float y) {
    if (!(x > 0.0f)) return 0.0f;         /* also catches NaN -> exact 0 */
    return exp2f(y * log2f(x));
}

static __device__ __forceinline__ float fd_sb_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : fd_sb_pow_fast((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_sb_linear_to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * fd_sb_pow_fast(c, 1.0f / 2.4f) - 0.055f;
}

/* Björn Ottosson OKLab forward (linear RGB -> L,a,b). */
static __device__ __forceinline__ void fd_sb_oklab_fwd(float r, float g, float b,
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
static __device__ __forceinline__ void fd_sb_oklab_inv(float L, float A, float B,
                                                       float& r, float& g, float& b) {
    float l_ = L + 0.3963377774f * A + 0.2158037573f * B;
    float m_ = L - 0.1055613458f * A - 0.0638541728f * B;
    float s_ = L - 0.0894841775f * A - 1.2914855480f * B;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193963f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

/* Gamut predicate for the hoisted chroma bisection: every reconstructed linear channel inside
 * [0, max_lin]. NaN-safe by construction (any comparison against NaN is false). */
static __device__ __forceinline__ bool fd_sb_gamut_ok(float L, float A, float B, float max_lin) {
    float r, g, b;
    fd_sb_oklab_inv(L, A, B, r, g, b);
    return r >= 0.0f && r <= max_lin && g >= 0.0f && g <= max_lin && b >= 0.0f && b <= max_lin;
}

/* Horizontal box staging for the three box modes:
 *   mode 0: v0 = in0[g],            v1 = in0[g]*in0[g]        (variance / self-guided stats)
 *   mode 1: v0 = in0[g],            v1 = in1[g]               (plain two-plane box)
 *   mode 2: v0 = in0[g] (src),      v1 = in1[g]*in0[g]        (guide*src covariance input) */
static __device__ __forceinline__ void fd_sb_stage(const float* __restrict__ in0,
                                                   const float* __restrict__ in1,
                                                   int g, int mode, float& v0, float& v1) {
    if (mode == 0) {
        const float v = in0[g]; v0 = v; v1 = v * v;
    } else if (mode == 1) {
        v0 = in0[g]; v1 = in1[g];
    } else {
        const float s = in0[g]; v0 = s; v1 = in1[g] * s;
    }
}

/* ------------------------------------------------------------------ */
/* Static __global__ kernels — file scope OUTSIDE any anonymous namespace, all `static` */
/* so nm -g exports only the two FDIT_API symbols.                            */
/* ------------------------------------------------------------------ */

/* Pass a fused: sanitize + decode src RGB -> OKLab planes L0/A0/B0 AND horizontal replicate-padded
 * box of (L0, L0*L0) with radius R_var into HU/HU2 (variance stats). Block-cooperative SMEM tile:
 * each BLOCK owns one (row, FD_SB_CHUNK-column strip) tile; the replicate-clamped taps
 * [x0-R, x0+BLOCK-1+R] are staged ONCE into shared memory with coalesced global loads (each tap
 * decoded exactly once), then every column lane sums its own 2R+1-tap window directly from SMEM in
 * ascending tap order — conflict-free (consecutive lanes read consecutive banks) and O(2R+1) SMEM ops
 * per pixel for ANY radius. The ascending direct-sum order is mirrored EXACTLY by the CPU golden
 * reference t_boxh so device and golden agree bitwise. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_decode_varh(const float* __restrict__ src, float* __restrict__ Lp,
                    float* __restrict__ Ap, float* __restrict__ Bp,
                    float* __restrict__ hu, float* __restrict__ hu2,
                    int W, int H, int R, int is_linear) {
    extern __shared__ float smem[];                 /* [2][sweep]: staged L and L*L */
    const int sweep = FD_SB_BLOCK + 2 * R;
    float* sL  = smem;
    float* sL2 = smem + sweep;
    const int nchunks = (W + FD_SB_CHUNK - 1) / FD_SB_CHUNK;
    const size_t total_blocks = (size_t)H * (size_t)nchunks;
    const float invn = 1.0f / (float)(2 * R + 1);

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int row = (int)(bt / (size_t)nchunks);
        const int x0  = (int)(bt % (size_t)nchunks) * FD_SB_CHUNK;
        const int xe  = x0 + FD_SB_CHUNK < W ? x0 + FD_SB_CHUNK : W;
        const float* srow = src + (size_t)row * (size_t)W * 3u;
        float* lrow = Lp + (size_t)row * (size_t)W;
        float* arow = Ap + (size_t)row * (size_t)W;
        float* brow = Bp + (size_t)row * (size_t)W;
        float* urow  = hu  + (size_t)row * (size_t)W;
        float* u2row = hu2 + (size_t)row * (size_t)W;

        /* Stage replicate-clamped taps into SMEM (coalesced); emit the L0/A0/B0 planes for in-strip
         * columns while staging — each tap is handled by exactly one thread so no write races. */
        for (int i = threadIdx.x; i < sweep; i += FD_SB_BLOCK) {
            int g = x0 - R + i; g = g < 0 ? 0 : (g >= W ? W - 1 : g);
            const size_t b3 = (size_t)g * 3u;
            float sr = fd_sb_clamp01(srow[b3 + 0]);
            float sg = fd_sb_clamp01(srow[b3 + 1]);
            float sb = fd_sb_clamp01(srow[b3 + 2]);
            if (!is_linear) { sr = fd_sb_srgb_to_linear(sr); sg = fd_sb_srgb_to_linear(sg); sb = fd_sb_srgb_to_linear(sb); }
            float L, A, B;
            fd_sb_oklab_fwd(sr, sg, sb, L, A, B);
            sL[i] = L; sL2[i] = L * L;
            if (g >= x0 && g < xe) { lrow[g] = L; arow[g] = A; brow[g] = B; }
        }
        __syncthreads();

        /* Direct per-lane window sum from SMEM (ascending tap order == CPU golden mirror order). */
        const int x = x0 + threadIdx.x;
        if (x < W) {
            float accL = 0.0f, accL2 = 0.0f;
            const int lo = threadIdx.x, hi = threadIdx.x + 2 * R;
            for (int i = lo; i <= hi; ++i) { accL += sL[i]; accL2 += sL2[i]; }
            urow[x]  = accL * invn;
            u2row[x] = accL2 * invn;
        }
        __syncthreads();                            /* safe before the next tile re-stages SMEM */
    }
}

/* Separable Gaussian blur passes. The weight table exp(-d^2/(2 sig^2)) is rebuilt per block in shared
 * memory (one expf per tap per block) and normalized by the host-computed double-precision reciprocal
 * sum passed as inv_sw — identical normalization on device and in the CPU golden reference. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_gauss_h(const float* __restrict__ in, float* __restrict__ out,
                int W, int H, int rg, float sig2inv, float inv_sw) {
    __shared__ float s_w[2 * FD_SB_RG_CAP + 1];
    const int n = 2 * rg + 1;
    for (int i = threadIdx.x; i < n; i += FD_SB_BLOCK) {
        const float d = (float)(i - rg);
        s_w[i] = expf(-(d * d) * sig2inv);
    }
    __syncthreads();

    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int y = (int)(p / (size_t)W);
        const int x = (int)(p % (size_t)W);
        const float* row = in + (size_t)y * (size_t)W;
        float acc = 0.0f;
        for (int d = -rg; d <= rg; ++d) {
            int cx = x + d; cx = cx < 0 ? 0 : (cx >= W ? W - 1 : cx);
            acc += s_w[d + rg] * row[cx];
        }
        out[p] = acc * inv_sw;
    }
}

static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_gauss_v(const float* __restrict__ in, float* __restrict__ out,
                int W, int H, int rg, float sig2inv, float inv_sw) {
    __shared__ float s_w[2 * FD_SB_RG_CAP + 1];
    const int n = 2 * rg + 1;
    for (int i = threadIdx.x; i < n; i += FD_SB_BLOCK) {
        const float d = (float)(i - rg);
        s_w[i] = expf(-(d * d) * sig2inv);
    }
    __syncthreads();

    const size_t total = (size_t)W * (size_t)H;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int y = (int)(p / (size_t)W);
        const int x = (int)(p % (size_t)W);
        float acc = 0.0f;
        for (int d = -rg; d <= rg; ++d) {
            int cy = y + d; cy = cy < 0 ? 0 : (cy >= H ? H - 1 : cy);
            acc += s_w[d + rg] * in[(size_t)cy * (size_t)W + (size_t)x];
        }
        out[p] = acc * inv_sw;
    }
}

/* SMEM-staged Gaussian H pass (Wave FD-W30d SoL fast path): block-cooperative grid-stride over
 * (row, x0) tiles; the replicate-clamped taps [x0-rg, x0+FD_SB_BLOCK-1+rg] are staged ONCE into
 * static SMEM with coalesced global loads (each tap staged exactly once), then every column lane
 * sums its own ascending-order window straight from SMEM — zero p / W or p % W integer division,
 * zero global re-reads. The FP accumulation order mirrors fd_sb_k_gauss_h tap-for-tap -> 0-BIT-DIFF.
 * Static SMEM total: s_w[97] + s_row[352] floats = 1,796 B. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_gauss_h_smem(const float* __restrict__ in, float* __restrict__ out,
                     int W, int H, int rg, float sig2inv, float inv_sw) {
    __shared__ float s_w[2 * FD_SB_RG_CAP + 1];
    __shared__ float s_row[FD_SB_BLOCK + 2 * FD_SB_RG_CAP];
    const int n = 2 * rg + 1;
    for (int i = threadIdx.x; i < n; i += FD_SB_BLOCK) {
        const float d = (float)(i - rg);
        s_w[i] = expf(-(d * d) * sig2inv);
    }
    const int nchunks = (W + FD_SB_BLOCK - 1) / FD_SB_BLOCK;
    const size_t total_blocks = (size_t)H * (size_t)nchunks;
    const int sweep = FD_SB_BLOCK + 2 * rg;

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int row = (int)(bt / (size_t)nchunks);
        const int x0  = (int)(bt % (size_t)nchunks) * FD_SB_BLOCK;
        const float* srow_in = in + (size_t)row * (size_t)W;
        float* orow = out + (size_t)row * (size_t)W;

        for (int i = threadIdx.x; i < sweep; i += FD_SB_BLOCK) {
            int g = x0 - rg + i; g = g < 0 ? 0 : (g >= W ? W - 1 : g);
            s_row[i] = srow_in[g];
        }
        __syncthreads();

        const int x = x0 + threadIdx.x;
        if (x < W) {
            float acc = 0.0f;
            for (int d = -rg; d <= rg; ++d) acc += s_w[d + rg] * s_row[threadIdx.x + rg + d];
            orow[x] = acc * inv_sw;
        }
        __syncthreads();                            /* safe before the next tile re-stages SMEM */
    }
}

/* Coalesced strip Gaussian V pass (Wave FD-W30d SoL fast path): block-cooperative (cb, rc) tiles of
 * 256 column lanes x FD_SB_VSTRIP rows; each thread owns ONE column gx so every per-row tap load is
 * warp-coalesced and there is ZERO p / W or p % W integer division anywhere. The direct ascending-
 * order per-row window sum mirrors fd_sb_k_gauss_v tap-for-tap -> 0-BIT-DIFF. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_gauss_v_fast(const float* __restrict__ in, float* __restrict__ out,
                     int W, int H, int rg, float sig2inv, float inv_sw) {
    __shared__ float s_w[2 * FD_SB_RG_CAP + 1];
    const int n = 2 * rg + 1;
    for (int i = threadIdx.x; i < n; i += FD_SB_BLOCK) {
        const float d = (float)(i - rg);
        s_w[i] = expf(-(d * d) * sig2inv);
    }
    __syncthreads();

    const int ncb = (W + FD_SB_BLOCK - 1) / FD_SB_BLOCK;
    const int nrc = (H + FD_SB_VSTRIP - 1) / FD_SB_VSTRIP;
    const size_t total_blocks = (size_t)ncb * (size_t)nrc;

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int cb = (int)(bt / (size_t)nrc);
        const int rc = (int)(bt % (size_t)nrc);
        const int gx = cb * FD_SB_BLOCK + threadIdx.x;
        if (gx >= W) continue;
        const int y0 = rc * FD_SB_VSTRIP;
        const int ye = y0 + FD_SB_VSTRIP < H ? y0 + FD_SB_VSTRIP : H;
        for (int y = y0; y < ye; ++y) {
            float acc = 0.0f;
            for (int d = -rg; d <= rg; ++d) {
                int cy = y + d; cy = cy < 0 ? 0 : (cy >= H ? H - 1 : cy);
                acc += s_w[d + rg] * in[(size_t)cy * (size_t)W + (size_t)gx];
            }
            out[(size_t)y * (size_t)W + (size_t)gx] = acc * inv_sw;
        }
    }
}

/* Horizontal replicate-padded box of up to two staged planes into o0/o1 (modes see fd_sb_stage).
 * Block-cooperative SMEM tile identical in structure to fd_sb_k_decode_varh: stage the replicate-
 * clamped taps [x0-R, x0+BLOCK-1+R] once with COALESCED global loads (each tap staged exactly once,
 * consecutive lanes read consecutive columns), then every column lane sums its own 2R+1-tap window
 * directly from SMEM in ascending tap order — conflict-free (consecutive lanes read consecutive banks)
 * and SMEM-resident, so the per-pixel cost never touches global memory again. The ascending direct-sum
 * order is mirrored EXACTLY by the CPU golden reference t_boxh so device and golden agree bitwise. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_boxh(const float* __restrict__ in0, const float* __restrict__ in1,
             float* __restrict__ o0, float* __restrict__ o1,
             int W, int H, int R, int mode) {
    extern __shared__ float smem[];                 /* [2][sweep]: staged v0/v1 */
    const int sweep = FD_SB_BLOCK + 2 * R;
    float* s0 = smem;
    float* s1 = smem + sweep;
    const int nchunks = (W + FD_SB_CHUNK - 1) / FD_SB_CHUNK;
    const size_t total_blocks = (size_t)H * (size_t)nchunks;
    const float invn = 1.0f / (float)(2 * R + 1);

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int row = (int)(bt / (size_t)nchunks);
        const int x0  = (int)(bt % (size_t)nchunks) * FD_SB_CHUNK;
        const float* r0 = in0 + (size_t)row * (size_t)W;
        const float* r1 = in1 + (size_t)row * (size_t)W;
        float* w0 = o0 + (size_t)row * (size_t)W;
        float* w1 = o1 + (size_t)row * (size_t)W;

        for (int i = threadIdx.x; i < sweep; i += FD_SB_BLOCK) {
            int g = x0 - R + i; g = g < 0 ? 0 : (g >= W ? W - 1 : g);
            float v0, v1; fd_sb_stage(r0, r1, g, mode, v0, v1);
            s0[i] = v0; s1[i] = v1;
        }
        __syncthreads();

        const int x = x0 + threadIdx.x;
        if (x < W) {
            float acc0 = 0.0f, acc1 = 0.0f;
            const int lo = threadIdx.x, hi = threadIdx.x + 2 * R;
            for (int i = lo; i <= hi; ++i) { acc0 += s0[i]; acc1 += s1[i]; }
            w0[x] = acc0 * invn; w1[x] = acc1 * invn;
        }
        __syncthreads();                            /* safe before the next tile re-stages SMEM */
    }
}

/* Vertical replicate-padded sliding-window box composition. Thread per (column lane, row chunk):
 * 256 lanes of one block cover 256 consecutive columns so every per-row tap load is warp-coalesced.
 *   mode 0: var_L   = max(0, m1^2... ) from hm(L), hm(L*L)          -> o0 only.
 *   mode 1: self-guided coeffs (src == guide): a = var/(var+eps), b = m - a*m -> o0,o1.
 *   mode 2: plain two-plane coefficient means                        -> o0,o1.
 *   mode 3: chroma guided coeffs: a = (m_ip - m*m_p)/(var+eps), b = m_p - a*m -> o0,o1. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_boxv(const float* __restrict__ in0, const float* __restrict__ in1,
             const float* __restrict__ in2, const float* __restrict__ in3,
             float* __restrict__ o0, float* __restrict__ o1,
             int W, int H, int R, float eps, int mode) {
    const int ncb  = (W + FD_SB_BLOCK - 1) / FD_SB_BLOCK;      /* column blocks of 256 lanes */
    const int nrc  = (H + FD_SB_VCHUNK - 1) / FD_SB_VCHUNK;    /* row chunks */
    const size_t total_blocks = (size_t)ncb * (size_t)nrc;
    const float invn = 1.0f / (float)(2 * R + 1);

    /* Block-cooperative: each BLOCK owns one (column-block, row-chunk) tile and its 256 threads are the
     * column lanes, so every per-row tap load is warp-coalesced; grid-stride over tiles. */
    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int cb = (int)(bt / (size_t)nrc);
        const int rc = (int)(bt % (size_t)nrc);
        const int gx = cb * FD_SB_BLOCK + threadIdx.x;
        if (gx >= W) continue;
        const int y0 = rc * FD_SB_VCHUNK;
        const int ye = y0 + FD_SB_VCHUNK < H ? y0 + FD_SB_VCHUNK : H;

        /* Seed the window at y0 with exact replicate-clamped direct taps. */
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int j = y0 - R; j <= y0 + R; ++j) {
            int gy = j < 0 ? 0 : (j >= H ? H - 1 : j);
            const size_t o = (size_t)gy * (size_t)W + (size_t)gx;
            s0 += in0[o]; s1 += in1[o];
            if (mode == 3) { s2 += in2[o]; s3 += in3[o]; }
        }

        for (int y = y0; y < ye; ++y) {
            const size_t o = (size_t)y * (size_t)W + (size_t)gx;
            const float m0 = s0 * invn, m1 = s1 * invn;
            if (mode == 0) {
                float var = m1 - m0 * m0; if (!(var > 0.0f)) var = 0.0f;   /* max(0,.) NaN-safe */
                o0[o] = var;
            } else if (mode == 1 || mode == 3) {
                float var = m1 - m0 * m0; if (!(var > 0.0f)) var = 0.0f;
                float a, b;
                if (mode == 1) {                       /* src == guide == L_smooth */
                    a = var / (var + eps);
                    b = m0 - a * m0;
                } else {                               /* chroma: guide L_smooth, src channel plane */
                    const float mp = s2 * invn, mip = s3 * invn;
                    a = (mip - m0 * mp) / (var + eps);
                    b = mp - a * m0;
                }
                o0[o] = a; o1[o] = b;
            } else {                                   /* mode 2: coefficient means */
                o0[o] = m0; o1[o] = m1;
            }

            if (y + 1 < ye) {
                int ai = y + 1 + R; ai = ai >= H ? H - 1 : ai;
                int ri = y - R;     ri = ri < 0 ? 0 : ri;
                const size_t oa = (size_t)ai * (size_t)W + (size_t)gx;
                const size_t orw = (size_t)ri * (size_t)W + (size_t)gx;
                s0 += in0[oa] - in0[orw];
                s1 += in1[oa] - in1[orw];
                if (mode == 3) { s2 += in2[oa] - in2[orw]; s3 += in3[oa] - in3[orw]; }
            }
        }
    }
}

/* Vertical composition + element-wise He guided coefficient derivation (TRUE 2D He guided filter):
 * slides a replicate-padded window over the horizontal-mean planes hm0..hm3 (box_h of I, I^2, p, I*p)
 * and at every output row derives the He coefficients from the FULL 2D window means, writing them to
 * the coefficient planes CA/CB (which the caller then box_h + box_v to get mean_a/mean_b). Block-
 * cooperative: 256 column lanes per block, each lane slides its own column over FD_SB_VCHUNK-row chunks
 * so every per-row tap load is warp-coalesced.
 *   mode 0 (self-guided, src == guide): hm0 = box_h(I), hm1 = box_h(I^2);
 *          var = max(0, m1 - m0*m0); a = var/(var+eps); b = m0 - a*m0.
 *   mode 1 (chroma): hm0 = box_h(I), hm1 = box_h(I^2), hm2 = box_h(p), hm3 = box_h(I*p);
 *          a = (m3 - m0*m2)/(var+eps); b = m2 - a*m0.
 * The seed/slide FP accumulation order is mirrored EXACTLY by the CPU golden reference t_boxv_coeff. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_boxv_coeff(const float* __restrict__ hm0, const float* __restrict__ hm1,
                   const float* __restrict__ hm2, const float* __restrict__ hm3,
                   float* __restrict__ CA, float* __restrict__ CB,
                   int W, int H, int R, float eps, int mode) {
    const int ncb  = (W + FD_SB_BLOCK - 1) / FD_SB_BLOCK;
    const int nrc  = (H + FD_SB_VCHUNK - 1) / FD_SB_VCHUNK;
    const size_t total_blocks = (size_t)ncb * (size_t)nrc;
    const float invn = 1.0f / (float)(2 * R + 1);

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int cb = (int)(bt / (size_t)nrc);
        const int rc = (int)(bt % (size_t)nrc);
        const int gx = cb * FD_SB_BLOCK + threadIdx.x;
        if (gx >= W) continue;
        const int y0 = rc * FD_SB_VCHUNK;
        const int ye = y0 + FD_SB_VCHUNK < H ? y0 + FD_SB_VCHUNK : H;

        /* Seed the vertical window at y0 with exact replicate-clamped direct taps. */
        float S0 = 0.0f, S1 = 0.0f, S2 = 0.0f, S3 = 0.0f;
        for (int j = y0 - R; j <= y0 + R; ++j) {
            int gy = j < 0 ? 0 : (j >= H ? H - 1 : j);
            const size_t o = (size_t)gy * (size_t)W + (size_t)gx;
            S0 += hm0[o]; S1 += hm1[o];
            if (mode == 1) { S2 += hm2[o]; S3 += hm3[o]; }
        }

        for (int y = y0; y < ye; ++y) {
            const size_t o = (size_t)y * (size_t)W + (size_t)gx;
            const float m0 = S0 * invn, m1 = S1 * invn;
            float var = m1 - m0 * m0; if (!(var > 0.0f)) var = 0.0f;   /* max(0,.) NaN-safe */
            float a, b;
            if (mode == 0) { a = var / (var + eps); b = m0 - a * m0; }
            else {
                const float mp = S2 * invn, mip = S3 * invn;
                a = (mip - m0 * mp) / (var + eps); b = mp - a * m0;
            }
            CA[o] = a; CB[o] = b;

            if (y + 1 < ye) {
                int ai = y + 1 + R; ai = ai >= H ? H - 1 : ai;
                int ri = y - R;     ri = ri < 0 ? 0 : ri;
                const size_t oa = (size_t)ai * (size_t)W + (size_t)gx;
                const size_t orw = (size_t)ri * (size_t)W + (size_t)gx;
                S0 += hm0[oa] - hm0[orw];
                S1 += hm1[oa] - hm1[orw];
                if (mode == 1) { S2 += hm2[oa] - hm2[orw]; S3 += hm3[oa] - hm3[orw]; }
            }
        }
    }
}

/* He & Sun FAST guided filter — s=4 downsample stage. One thread per quarter-resolution pixel:
 * averages the replicate-clamped 4x4 input block of BOTH planes (guide gi and src gp) in ascending
 * row-major tap order and writes the two quarter planes iq/ip. The accumulation order is mirrored
 * EXACTLY by the CPU golden reference t_downsample so device and golden agree bitwise. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_downsample(const float* __restrict__ gi, const float* __restrict__ gp,
                   float* __restrict__ iq, float* __restrict__ ip,
                   int W, int H, int qw, int qh) {
    const size_t total = (size_t)qw * (size_t)qh;
    const float inv16 = 1.0f / 16.0f;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int j = (int)(p % (size_t)qw);
        const int i = (int)(p / (size_t)qw);
        float si = 0.0f, sp = 0.0f;
        for (int dy = 0; dy < 4; ++dy) {
            int yy = 4 * i + dy; yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
            const size_t rowo = (size_t)yy * (size_t)W;
            for (int dx = 0; dx < 4; ++dx) {
                int xx = 4 * j + dx; xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
                si += gi[rowo + (size_t)xx];
                sp += gp[rowo + (size_t)xx];
            }
        }
        iq[p] = si * inv16;
        ip[p] = sp * inv16;
    }
}

/* Single-pass 3-plane 4x4 downsample (Wave FD-W30d SoL fast path): reads pLS/pA0/pB0 ONCE instead
 * of three separate fd_sb_k_downsample launches, writing qLS/qA0/qB0 with the identical ascending
 * dy=0..3, dx=0..3 replicate-clamped accumulation order and inv16 scaling as fd_sb_k_downsample
 * per plane -> 0-BIT-DIFF. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_downsample3(const float* __restrict__ pLS, const float* __restrict__ pA0,
                    const float* __restrict__ pB0, float* __restrict__ qLS,
                    float* __restrict__ qA0, float* __restrict__ qB0,
                    int W, int H, int qw, int qh) {
    const size_t total = (size_t)qw * (size_t)qh;
    const float inv16 = 1.0f / 16.0f;
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int j = (int)(p % (size_t)qw);
        const int i = (int)(p / (size_t)qw);
        float sl = 0.0f, sa = 0.0f, sb = 0.0f;
        for (int dy = 0; dy < 4; ++dy) {
            int yy = 4 * i + dy; yy = yy < 0 ? 0 : (yy >= H ? H - 1 : yy);
            const size_t rowo = (size_t)yy * (size_t)W;
            for (int dx = 0; dx < 4; ++dx) {
                int xx = 4 * j + dx; xx = xx < 0 ? 0 : (xx >= W ? W - 1 : xx);
                sl += pLS[rowo + (size_t)xx];
                sa += pA0[rowo + (size_t)xx];
                sb += pB0[rowo + (size_t)xx];
            }
        }
        qLS[p] = sl * inv16;
        qA0[p] = sa * inv16;
        qB0[p] = sb * inv16;
    }
}

/* He & Sun FAST guided filter — bilinear upsample + compose stage. One thread per full-resolution
 * pixel: maps (x,y) to the quarter grid with center-aligned coordinates qxf = ((x+0.5)/4 - 0.5),
 * clamps into [0, qw-1]/[0, qh-1], and bilinearly interpolates BOTH coefficient planes maq/mbq with
 * the identical FP expression order used by the CPU golden reference t_upsample, writing the full-
 * resolution mean_a/mean_b planes oma/omb consumed by fd_sb_k_final. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_upsample(const float* __restrict__ maq, const float* __restrict__ mbq,
                 float* __restrict__ oma, float* __restrict__ omb,
                 int W, int H, int qw, int qh) {
    const size_t total = (size_t)W * (size_t)H;
    const float qwf = (float)(qw - 1), qhf = (float)(qh - 1);
    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total;
         p += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(p % (size_t)W);
        const int y = (int)(p / (size_t)W);
        float qxf = ((float)x + 0.5f) * 0.25f - 0.5f;
        float qyf = ((float)y + 0.5f) * 0.25f - 0.5f;
        if (!(qxf > 0.0f)) qxf = 0.0f; else if (qxf > qwf) qxf = qwf;   /* NaN-safe clamp */
        if (!(qyf > 0.0f)) qyf = 0.0f; else if (qyf > qhf) qyf = qhf;
        const int x0 = (int)qxf, y0 = (int)qyf;
        const float wx = qxf - (float)x0, wy = qyf - (float)y0;
        const int x1 = x0 + 1 < qw ? x0 + 1 : qw - 1;
        const int y1 = y0 + 1 < qh ? y0 + 1 : qh - 1;
        const size_t r0 = (size_t)y0 * (size_t)qw, r1 = (size_t)y1 * (size_t)qw;
        const float a00 = maq[r0 + (size_t)x0], a01 = maq[r0 + (size_t)x1];
        const float a10 = maq[r1 + (size_t)x0], a11 = maq[r1 + (size_t)x1];
        const float b00 = mbq[r0 + (size_t)x0], b01 = mbq[r0 + (size_t)x1];
        const float b10 = mbq[r1 + (size_t)x0], b11 = mbq[r1 + (size_t)x1];
        oma[p] = ((a00 * (1.0f - wx) + a01 * wx) * (1.0f - wy) + (a10 * (1.0f - wx) + a11 * wx) * wy);
        omb[p] = ((b00 * (1.0f - wx) + b01 * wx) * (1.0f - wy) + (b10 * (1.0f - wx) + b11 * wx) * wy);
    }
}

/* Host-side He & Sun FAST guided filter driver (s=4): downsample guide+src to the quarter grid,
 * run the identical TRUE 2D He machinery at quarter resolution with radius rq = R/4 (the generic
 * box kernels are resolution-agnostic — they just receive qw/qh/rq), then bilinearly upsample the
 * quarter-res mean_a/mean_b coefficient planes back to full resolution. Used whenever
 * min(W,H) >= 256 && R >= 16; the exact full-resolution path stays for smaller frames/radii.
 * Returns 0 on success, -3 on the first CUDA failure. */
static unsigned fd_sb_grid_threads(unsigned long long total_threads, unsigned tpb);
static unsigned fd_sb_grid_blocks(unsigned long long total_blocks);
static int fd_sb_he_fast(const float* gi, const float* gp, float* iq, float* ip,
                         float* hu, float* hu2, float* hp, float* hp2,
                         float* ca, float* cb, float* oma, float* omb,
                         int W, int H, int R, float eps, int chroma, cudaStream_t stream) {
    const int qw = W / 4, qh = H / 4, rq = R / 4;
    const size_t smem_q = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)rq) * sizeof(float);
    const size_t tiles_hx_q = (size_t)((qw + FD_SB_CHUNK - 1) / FD_SB_CHUNK) * (size_t)qh;
    const size_t tiles_vx_q = (size_t)((qw + FD_SB_BLOCK - 1) / FD_SB_BLOCK)
                                 * (size_t)((qh + FD_SB_VCHUNK - 1) / FD_SB_VCHUNK);

    fd_sb_k_downsample<<<fd_sb_grid_threads((size_t)qw * (size_t)qh, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
        gi, gp, iq, ip, W, H, qw, qh);
    if (cudaGetLastError() != cudaSuccess) return -3;

    fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q, stream>>>(
        iq, iq, hu, hu2, qw, qh, rq, 0);                            /* box_h(I), box_h(I^2) */
    if (cudaGetLastError() != cudaSuccess) return -3;

    if (chroma) {
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q, stream>>>(
            ip, iq, hp, hp2, qw, qh, rq, 2);                        /* box_h(p), box_h(I*p) */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            hu, hu2, hp, hp2, ca, cb, qw, qh, rq, eps, 1);
    } else {
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            hu, hu2, hu, hu2, ca, cb, qw, qh, rq, eps, 0);
    }
    if (cudaGetLastError() != cudaSuccess) return -3;

    fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q, stream>>>(
        ca, cb, hu, hu2, qw, qh, rq, 1);                            /* box_h(a), box_h(b) */
    if (cudaGetLastError() != cudaSuccess) return -3;
    fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
        hu, hu2, oma, omb, ca, cb, qw, qh, rq, eps, 2);              /* box_v(a), box_v(b); oma/omb are dead dummy in2/in3 slots (mode 2 never reads them) */
    if (cudaGetLastError() != cudaSuccess) return -3;

    fd_sb_k_upsample<<<fd_sb_grid_threads((size_t)W * (size_t)H, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
        ca, cb, oma, omb, W, H, qw, qh);
    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;
}



/* Pass f fused V8 reconstruct: continuous OKLab skin probability + variance edge guard + protect
 * attenuation, sunken-blotch-only dip lift, exact UHF pore re-addition, guided meso-chroma evening
 * (+ angel-tan cool shift), 18-iteration fixed-L chroma bisection inside [0, max_lin], optional sRGB
 * re-encode, display-domain opacity blend against the sanitized input, and the exact 0-ULP chain-mask
 * raw uint32_t bit shield. L0/a0/b0 are RE-DERIVED from src here (the decode is deterministic), so the
 * final kernel never re-reads the L0/A0/B0 scratch planes. NO __restrict__ on src/dst: in-place aliasing
 * is contractually allowed and would be UB under restrict qualifiers. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_final(const float* src, const float* __restrict__ var_p, const float* __restrict__ ls_p,
              const float* __restrict__ mam_p, const float* __restrict__ mbm_p,
              const float* __restrict__ mab_p, const float* __restrict__ mbb_p,
              const float* __restrict__ maca_p, const float* __restrict__ mbca_p,
              const float* __restrict__ macb_p, const float* __restrict__ mbcb_p,
              const float* __restrict__ prot, const float* __restrict__ chain, float* dst,
              int W, int H,
              float luma_lift_strength, float chroma_even_strength, float max_dl_lift,
              float edge_var_lo, float edge_var_hi, float max_lin, float opacity,
              int is_angel_tan, int is_linear) {
    const size_t total_px = (size_t)W * (size_t)H;

    for (size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x; p < total_px;
         p += (size_t)gridDim.x * blockDim.x) {
        const size_t b3 = p * 3u;

        /* Sanitized source channels (display domain reference for the opacity blend). Raw bits are
         * captured NOW so the chain shield can bit-copy them even when dst aliases src in place. */
        uint32_t raw_r, raw_g, raw_b;
        memcpy(&raw_r, src + b3 + 0, sizeof(uint32_t));
        memcpy(&raw_g, src + b3 + 1, sizeof(uint32_t));
        memcpy(&raw_b, src + b3 + 2, sizeof(uint32_t));

        const float sr = fd_sb_clamp01(src[b3 + 0]);
        const float sg = fd_sb_clamp01(src[b3 + 1]);
        const float sb = fd_sb_clamp01(src[b3 + 2]);
        const float lr = is_linear ? sr : fd_sb_srgb_to_linear(sr);
        const float lg = is_linear ? sg : fd_sb_srgb_to_linear(sg);
        const float lb = is_linear ? sb : fd_sb_srgb_to_linear(sb);

        float L0, A0, B0;
        fd_sb_oklab_fwd(lr, lg, lb, L0, A0, B0);

        const float Ls  = ls_p[p];
        const float Hu  = L0 - Ls;                        /* exact UHF DSLR pore residual */

        /* Continuous optical skin probability — ZERO hard segmentation mask. */
        const float C0 = hypotf(A0, B0);
        const float h_deg = fmodf(atan2f(B0, A0) * (180.0f / FD_SB_PI) + 360.0f, 360.0f);
        float p_skin;
        if (is_angel_tan) {
            p_skin = fd_sb_sstep(20.0f, 32.0f, h_deg) * (1.0f - fd_sb_sstep(68.0f, 82.0f, h_deg))
                   * fd_sb_sstep(0.024f, 0.044f, C0)   * (1.0f - fd_sb_sstep(0.155f, 0.195f, C0))
                   * fd_sb_sstep(0.24f, 0.36f, L0)     * (1.0f - fd_sb_sstep(0.83f, 0.91f, L0));
        } else {
            p_skin = fd_sb_sstep(16.0f, 28.0f, h_deg) * (1.0f - fd_sb_sstep(66.0f, 80.0f, h_deg))
                   * fd_sb_sstep(0.015f, 0.032f, C0)   * (1.0f - fd_sb_sstep(0.140f, 0.185f, C0))
                   * fd_sb_sstep(0.26f, 0.38f, L0)     * (1.0f - fd_sb_sstep(0.86f, 0.94f, L0));
        }

        /* Edge guard from the local box variance of L0 + protect-mask attenuation. */
        const float var_L = var_p[p];
        const float edge_guard = 1.0f - fd_sb_sstep(edge_var_lo, edge_var_hi, var_L);
        float pc = 0.0f;
        if (prot != nullptr) {
            float pv = prot[p];
            if (!isfinite(pv)) pv = 0.0f; else if (pv < 0.0f) pv = 0.0f; else if (pv > 1.0f) pv = 1.0f;
            pc = pv;
        }
        float w_skin = p_skin * (1.0f - pc) * edge_guard;
        w_skin = w_skin < 0.0f ? 0.0f : (w_skin > 1.0f ? 1.0f : w_skin);

        /* Dual-scale macro layer + sunken-blotch-only lift + UHF pore re-addition. */
        const float L_macro = 0.45f * (mam_p[p] * Ls + mbm_p[p]) + 0.55f * (mab_p[p] * Ls + mbb_p[p]);
        const float dip = fmaxf(0.0f, L_macro - Ls);
        const float dL_lift = fminf(max_dl_lift, luma_lift_strength * dip * fd_sb_sstep(0.002f, 0.016f, dip));
        float L_out = Ls + w_skin * dL_lift + Hu;
        L_out = L_out < 0.0f ? 0.0f : (L_out > 1.0f ? 1.0f : L_out);

        /* Guided meso-chroma evening (+ angel-tan cool shift). */
        const float a_mac = maca_p[p] * Ls + mbca_p[p];
        const float b_mac = macb_p[p] * Ls + mbcb_p[p];
        const float k_even = chroma_even_strength * w_skin;
        float a_out = A0 + k_even * (a_mac - A0);
        float b_out = B0 + k_even * (b_mac - B0);
        if (is_angel_tan) {
            const float C_cur = hypotf(a_out, b_out);
            const float cool = fd_sb_sstep(0.052f, 0.020f, a_out) * fd_sb_sstep(0.022f, 0.055f, C_cur);
            a_out += 0.0110f * w_skin * cool;
            b_out += 0.0125f * w_skin * cool;
        }

        /* Hoisted fixed-L chroma bisection: largest chroma scale s in [0,1] keeping every reconstructed
         * linear channel inside [0, max_lin] (s == 0 degenerates to exact gray, essentially always valid). */
        float s_chroma;
        if (fd_sb_gamut_ok(L_out, a_out, b_out, max_lin)) {
            s_chroma = 1.0f;
        } else {
            float lo = 0.0f, hi = 1.0f;
            for (int i = 0; i < 18; ++i) {                  /* fixed-L: tol == 2^-18 ~ 3.8e-6 */
                const float mid = 0.5f * (lo + hi);
                if (fd_sb_gamut_ok(L_out, mid * a_out, mid * b_out, max_lin)) lo = mid; else hi = mid;
            }
            s_chroma = lo;
        }

        float vr, vg, vb;
        fd_sb_oklab_inv(L_out, s_chroma * a_out, s_chroma * b_out, vr, vg, vb);

        /* Post-bisection safety clamp -> optional sRGB re-encode -> display-domain opacity blend. */
        vr = vr < 0.0f ? 0.0f : (vr > max_lin ? max_lin : vr);
        vg = vg < 0.0f ? 0.0f : (vg > max_lin ? max_lin : vg);
        vb = vb < 0.0f ? 0.0f : (vb > max_lin ? max_lin : vb);
        if (!is_linear) {
            vr = fd_sb_linear_to_srgb(vr);
            vg = fd_sb_linear_to_srgb(vg);
            vb = fd_sb_linear_to_srgb(vb);
        }
        const float inv_op = 1.0f - opacity;
        dst[b3 + 0] = sr * inv_op + vr * opacity;
        dst[b3 + 1] = sg * inv_op + vg * opacity;
        dst[b3 + 2] = sb * inv_op + vb * opacity;

        /* Exact 0-ULP chain shield: raw uint32_t bit copy of the source pixel wherever chain > 0.15f. */
        if (chain != nullptr && chain[p] > 0.15f) {
            memcpy(dst + b3 + 0, &raw_r, sizeof(uint32_t));
            memcpy(dst + b3 + 1, &raw_g, sizeof(uint32_t));
            memcpy(dst + b3 + 2, &raw_b, sizeof(uint32_t));
        }
    }
}

/* Bilinear fetch of ONE quarter-res coefficient plane at precomputed tile coordinates — the EXACT
 * FP expression order of fd_sb_k_upsample lines 474-479 so direct quarter-res sampling inside
 * fd_sb_k_final_q is 0-BIT-DIFF vs the legacy upsample-then-read chain. */
static __device__ __forceinline__ float fd_sb_bilerp(const float* __restrict__ q,
                                                     int qw, int x0, int y0, int x1, int y1,
                                                     float wx, float wy) {
    const size_t r0 = (size_t)y0 * (size_t)qw, r1 = (size_t)y1 * (size_t)qw;
    const float a00 = q[r0 + (size_t)x0], a01 = q[r0 + (size_t)x1];
    const float a10 = q[r1 + (size_t)x0], a11 = q[r1 + (size_t)x1];
    return ((a00 * (1.0f - wx) + a01 * wx) * (1.0f - wy) + (a10 * (1.0f - wx) + a11 * wx) * wy);
}

/* Direct quarter-res reconstruct (Wave FD-W30d SoL fast path): receives the EIGHT quarter-res He
 * coefficient planes and bilinearly samples them per pixel with the EXACT FP expression order of
 * fd_sb_k_upsample, eliminating ALL four full-res fd_sb_k_upsample kernels (-1.66 GB DRAM @26MP).
 * Block-cooperative (row, x-chunk) tiles -> ZERO per-pixel p / W or p % W integer division. NO
 * __restrict__ on src/dst: in-place d_dst == d_src aliasing is contractually allowed. When
 * w_skin == 0.0f every quarter-res fetch is skipped bit-exactly (the w_skin*dL_lift term vanishes
 * and k_even == 0 leaves a_out == A0 / b_out == B0). Everything else mirrors fd_sb_k_final
 * instruction-for-instruction -> 0-BIT-DIFF. */
static __global__ void __launch_bounds__(FD_SB_BLOCK)
fd_sb_k_final_q(const float* src, const float* __restrict__ var_p, const float* __restrict__ ls_p,
                const float* __restrict__ qmam_p, const float* __restrict__ qmbm_p,
                const float* __restrict__ qmab_p, const float* __restrict__ qmbb_p,
                const float* __restrict__ qmaca_p, const float* __restrict__ qmbca_p,
                const float* __restrict__ qmacb_p, const float* __restrict__ qmbcb_p,
                const float* __restrict__ prot, const float* __restrict__ chain, float* dst,
                int W, int H, int qw, int qh,
                float luma_lift_strength, float chroma_even_strength, float max_dl_lift,
                float edge_var_lo, float edge_var_hi, float max_lin, float opacity,
                int is_angel_tan, int is_linear) {
    const int nchunks = (W + FD_SB_BLOCK - 1) / FD_SB_BLOCK;
    const size_t total_blocks = (size_t)H * (size_t)nchunks;
    const float qwf = (float)(qw - 1), qhf = (float)(qh - 1);

    for (size_t bt = blockIdx.x; bt < total_blocks; bt += gridDim.x) {
        const int row = (int)(bt / (size_t)nchunks);
        const int x = (int)(bt % (size_t)nchunks) * FD_SB_BLOCK + threadIdx.x;
        if (x >= W) continue;
        const size_t p = (size_t)row * (size_t)W + (size_t)x;
        const size_t b3 = p * 3u;

        /* Sanitized source channels (display domain reference for the opacity blend). Raw bits are
         * captured NOW so the chain shield can bit-copy them even when dst aliases src in place. */
        uint32_t raw_r, raw_g, raw_b;
        memcpy(&raw_r, src + b3 + 0, sizeof(uint32_t));
        memcpy(&raw_g, src + b3 + 1, sizeof(uint32_t));
        memcpy(&raw_b, src + b3 + 2, sizeof(uint32_t));

        const float sr = fd_sb_clamp01(src[b3 + 0]);
        const float sg = fd_sb_clamp01(src[b3 + 1]);
        const float sb = fd_sb_clamp01(src[b3 + 2]);
        const float lr = is_linear ? sr : fd_sb_srgb_to_linear(sr);
        const float lg = is_linear ? sg : fd_sb_srgb_to_linear(sg);
        const float lb = is_linear ? sb : fd_sb_srgb_to_linear(sb);

        float L0, A0, B0;
        fd_sb_oklab_fwd(lr, lg, lb, L0, A0, B0);

        const float Ls  = ls_p[p];
        const float Hu  = L0 - Ls;                        /* exact UHF DSLR pore residual */

        /* Continuous optical skin probability — ZERO hard segmentation mask. */
        const float C0 = hypotf(A0, B0);
        const float h_deg = fmodf(atan2f(B0, A0) * (180.0f / FD_SB_PI) + 360.0f, 360.0f);
        float p_skin;
        if (is_angel_tan) {
            p_skin = fd_sb_sstep(20.0f, 32.0f, h_deg) * (1.0f - fd_sb_sstep(68.0f, 82.0f, h_deg))
                   * fd_sb_sstep(0.024f, 0.044f, C0)   * (1.0f - fd_sb_sstep(0.155f, 0.195f, C0))
                   * fd_sb_sstep(0.24f, 0.36f, L0)     * (1.0f - fd_sb_sstep(0.83f, 0.91f, L0));
        } else {
            p_skin = fd_sb_sstep(16.0f, 28.0f, h_deg) * (1.0f - fd_sb_sstep(66.0f, 80.0f, h_deg))
                   * fd_sb_sstep(0.015f, 0.032f, C0)   * (1.0f - fd_sb_sstep(0.140f, 0.185f, C0))
                   * fd_sb_sstep(0.26f, 0.38f, L0)     * (1.0f - fd_sb_sstep(0.86f, 0.94f, L0));
        }

        /* Edge guard from the local box variance of L0 + protect-mask attenuation. */
        const float var_L = var_p[p];
        const float edge_guard = 1.0f - fd_sb_sstep(edge_var_lo, edge_var_hi, var_L);
        float pc = 0.0f;
        if (prot != nullptr) {
            float pv = prot[p];
            if (!isfinite(pv)) pv = 0.0f; else if (pv < 0.0f) pv = 0.0f; else if (pv > 1.0f) pv = 1.0f;
            pc = pv;
        }
        float w_skin = p_skin * (1.0f - pc) * edge_guard;
        w_skin = w_skin < 0.0f ? 0.0f : (w_skin > 1.0f ? 1.0f : w_skin);

        float L_out, a_out, b_out;
        if (w_skin == 0.0f) {
            /* Bit-exact skip: the w_skin*dL_lift term contributes nothing and k_even == 0 leaves
             * A0/B0 untouched — all EIGHT quarter-res bilinear fetches are skipped entirely. */
            L_out = Ls + Hu;
            L_out = L_out < 0.0f ? 0.0f : (L_out > 1.0f ? 1.0f : L_out);
            a_out = A0;
            b_out = B0;
        } else {
            /* Bilinear tile coordinates — EXACT FP expression order of fd_sb_k_upsample lines
             * 465-472; computed ONCE per pixel and shared by all eight plane fetches. */
            float qxf = ((float)x + 0.5f) * 0.25f - 0.5f;
            float qyf = ((float)row + 0.5f) * 0.25f - 0.5f;
            if (!(qxf > 0.0f)) qxf = 0.0f; else if (qxf > qwf) qxf = qwf;   /* NaN-safe clamp */
            if (!(qyf > 0.0f)) qyf = 0.0f; else if (qyf > qhf) qyf = qhf;
            const int x0 = (int)qxf, y0 = (int)qyf;
            const float wx = qxf - (float)x0, wy = qyf - (float)y0;
            const int x1 = x0 + 1 < qw ? x0 + 1 : qw - 1;
            const int y1 = y0 + 1 < qh ? y0 + 1 : qh - 1;

            const float mam  = fd_sb_bilerp(qmam_p,  qw, x0, y0, x1, y1, wx, wy);
            const float mbm  = fd_sb_bilerp(qmbm_p,  qw, x0, y0, x1, y1, wx, wy);
            const float mab  = fd_sb_bilerp(qmab_p,  qw, x0, y0, x1, y1, wx, wy);
            const float mbb  = fd_sb_bilerp(qmbb_p,  qw, x0, y0, x1, y1, wx, wy);
            const float maca = fd_sb_bilerp(qmaca_p, qw, x0, y0, x1, y1, wx, wy);
            const float mbca = fd_sb_bilerp(qmbca_p, qw, x0, y0, x1, y1, wx, wy);
            const float macb = fd_sb_bilerp(qmacb_p, qw, x0, y0, x1, y1, wx, wy);
            const float mbcb = fd_sb_bilerp(qmbcb_p, qw, x0, y0, x1, y1, wx, wy);

            /* Dual-scale macro layer + sunken-blotch-only lift + UHF pore re-addition. */
            const float L_macro = 0.45f * (mam * Ls + mbm) + 0.55f * (mab * Ls + mbb);
            const float dip = fmaxf(0.0f, L_macro - Ls);
            const float dL_lift = fminf(max_dl_lift, luma_lift_strength * dip * fd_sb_sstep(0.002f, 0.016f, dip));
            L_out = Ls + w_skin * dL_lift + Hu;
            L_out = L_out < 0.0f ? 0.0f : (L_out > 1.0f ? 1.0f : L_out);

            /* Guided meso-chroma evening (+ angel-tan cool shift). */
            const float a_mac = maca * Ls + mbca;
            const float b_mac = macb * Ls + mbcb;
            const float k_even = chroma_even_strength * w_skin;
            a_out = A0 + k_even * (a_mac - A0);
            b_out = B0 + k_even * (b_mac - B0);
            if (is_angel_tan) {
                const float C_cur = hypotf(a_out, b_out);
                const float cool = fd_sb_sstep(0.052f, 0.020f, a_out) * fd_sb_sstep(0.022f, 0.055f, C_cur);
                a_out += 0.0110f * w_skin * cool;
                b_out += 0.0125f * w_skin * cool;
            }
        }

        /* Hoisted fixed-L chroma bisection: largest chroma scale s in [0,1] keeping every reconstructed
         * linear channel inside [0, max_lin] (s == 0 degenerates to exact gray, essentially always valid). */
        float s_chroma;
        if (fd_sb_gamut_ok(L_out, a_out, b_out, max_lin)) {
            s_chroma = 1.0f;
        } else {
            float lo = 0.0f, hi = 1.0f;
            for (int i = 0; i < 18; ++i) {                  /* fixed-L: tol == 2^-18 ~ 3.8e-6 */
                const float mid = 0.5f * (lo + hi);
                if (fd_sb_gamut_ok(L_out, mid * a_out, mid * b_out, max_lin)) lo = mid; else hi = mid;
            }
            s_chroma = lo;
        }

        float vr, vg, vb;
        fd_sb_oklab_inv(L_out, s_chroma * a_out, s_chroma * b_out, vr, vg, vb);

        /* Post-bisection safety clamp -> optional sRGB re-encode -> display-domain opacity blend. */
        vr = vr < 0.0f ? 0.0f : (vr > max_lin ? max_lin : vr);
        vg = vg < 0.0f ? 0.0f : (vg > max_lin ? max_lin : vg);
        vb = vb < 0.0f ? 0.0f : (vb > max_lin ? max_lin : vb);
        if (!is_linear) {
            vr = fd_sb_linear_to_srgb(vr);
            vg = fd_sb_linear_to_srgb(vg);
            vb = fd_sb_linear_to_srgb(vb);
        }
        const float inv_op = 1.0f - opacity;
        dst[b3 + 0] = sr * inv_op + vr * opacity;
        dst[b3 + 1] = sg * inv_op + vg * opacity;
        dst[b3 + 2] = sb * inv_op + vb * opacity;

        /* Exact 0-ULP chain shield: raw uint32_t bit copy of the source pixel wherever chain > 0.15f. */
        if (chain != nullptr && chain[p] > 0.15f) {
            memcpy(dst + b3 + 0, &raw_r, sizeof(uint32_t));
            memcpy(dst + b3 + 1, &raw_g, sizeof(uint32_t));
            memcpy(dst + b3 + 2, &raw_b, sizeof(uint32_t));
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host side: alloc-once mutex-guarded scratch pool (raw pointers only — no C++ dtors). */
/* ------------------------------------------------------------------ */

static float* g_sb_scratch = nullptr;
static size_t g_sb_scratch_bytes = 0;
static std::mutex g_sb_scratch_mu;
static bool g_sb_atexit_done = false;

/* Process-exit cleanup hook (registered via std::atexit under the scratch mutex). */
static void fd_sb_scratch_release(void) {
    if (g_sb_scratch != nullptr) { cudaFree(g_sb_scratch); g_sb_scratch = nullptr; g_sb_scratch_bytes = 0; }
}

/* Acquire >= min_bytes of pooled scratch. Caller MUST hold g_sb_scratch_mu until done. Growth is
 * geometric (x2) so repeated calls never thrash cudaMalloc/cudaFree; the implicit device sync of a
 * realloc happens ONLY here (never per apply call). On failure the old pool is kept and NULL returned. */
static float* fd_sb_acquire_scratch(size_t min_bytes) {
    if (!g_sb_atexit_done) { std::atexit(fd_sb_scratch_release); g_sb_atexit_done = true; }
    if (g_sb_scratch != nullptr && min_bytes <= g_sb_scratch_bytes) return g_sb_scratch;

    size_t want = min_bytes;
    if (g_sb_scratch_bytes != 0 && g_sb_scratch_bytes <= SIZE_MAX / 2u) {
        const size_t doubled = g_sb_scratch_bytes * 2u;
        if (doubled > want) want = doubled;
    }
    want = (want + 255u) & ~(size_t)255u;               /* 256B alignment for every plane split */

    float* nws = nullptr;
    cudaError_t e = cudaMalloc(&nws, want);
    if (e != cudaSuccess) return nullptr;               /* retire old pool only after success */
    if (g_sb_scratch != nullptr) cudaFree(g_sb_scratch);
    g_sb_scratch = nws;
    g_sb_scratch_bytes = want;
    return nws;
}

/* Wrap-safe partial-overlap probe between two byte ranges. Exact equality (full aliasing, e.g.
 * in-place dst == src) is NOT overlap; any strict partial overlap is. Saturation guards the uintptr
 * end computation against wrap on pathological addresses. */
static bool fd_sb_partial_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t alo = (uintptr_t)a, blo = (uintptr_t)b;
    uintptr_t ahi = alo + ab, bhi = blo + bb;
    if (ahi < alo) ahi = ~(uintptr_t)0;                 /* saturated end */
    if (bhi < blo) bhi = ~(uintptr_t)0;
    if (!(alo < bhi && blo < ahi)) return false;        /* disjoint */
    return !(alo == blo && ab == bb);                   /* exact aliasing allowed */
}

/* Field-by-field cfg validation: NaN/Inf rejected by the isfinite gates, every documented closed range
 * enforced. edge_var_hi must sit strictly above edge_var_lo (smoothstep denominator). */
static int fd_sb_validate_cfg(const FditSkinBlotchV8Config* c) {
    struct Range { float v, lo, hi; };
    const Range ranges[] = {
        { c->luma_lift_strength,  0.0f,   1.5f  },
        { c->chroma_even_strength,0.0f,   1.5f  },
        { c->max_dl_lift,         0.0f,   0.25f },
        { c->sigma_uhf_4k,        0.5f,   6.0f  },
        { c->r_mid_4k,            4.0f,   160.0f},
        { c->r_broad_4k,          8.0f,   320.0f},
        { c->eps_mid,             1e-5f,  0.5f  },
        { c->eps_broad,           1e-5f,  0.5f  },
        { c->eps_chroma,          1e-5f,  0.5f  },
        { c->edge_var_lo,         1e-6f,  0.5f  },
        { c->edge_var_hi,         1e-6f,  0.5f  },
        { c->max_lin,             0.5f,   1.0f  },
        { c->opacity,             0.0f,   1.0f  },
    };
    for (const Range& r : ranges) {
        if (!isfinite(r.v) || r.v < r.lo || r.v > r.hi) return -2;
    }
    if (c->is_angel_tan != 0 && c->is_angel_tan != 1) return -2;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return -2;
    if (c->reserved != 0u) return -2;
    if (!(c->edge_var_lo < c->edge_var_hi)) return -2;  /* smoothstep denominator guard */
    return 0;
}

/* Capped grid helper: pointwise/box kernels distribute work across THREADS with grid-stride loops
 * absorbing the remainder; the cap keeps dim3.x far below the hardware limit while stride loops cover
 * arbitrarily large frames. */
static unsigned fd_sb_grid_threads(unsigned long long total_threads, unsigned tpb) {
    const unsigned long long need = (total_threads + tpb - 1ull) / tpb;
    return need > 262144ull ? 262144u : (unsigned)need;
}

/* Block-cooperative kernels own ONE tile per block iteration: the grid must cover every tile (capped,
 * grid-stride absorbs the remainder) or the GPU starves — this is the difference between full and
 * 1/256 utilization on large frames. */
static unsigned fd_sb_grid_blocks(unsigned long long total_blocks) {
    return total_blocks > 262144ull ? 262144u : (unsigned)(total_blocks == 0ull ? 1ull : total_blocks);
}

/* Fill out_cfg with documented defaults; NULL-safe no-op. One of exactly two FDIT_API exports. */
FDIT_API void fdit_skin_blotch_v8_default_config(FditSkinBlotchV8Config* out_cfg) {
    if (out_cfg == nullptr) return;
    out_cfg->luma_lift_strength  = 0.50f;
    out_cfg->chroma_even_strength= 0.34f;
    out_cfg->max_dl_lift         = 0.055f;
    out_cfg->sigma_uhf_4k        = 1.6f;
    out_cfg->r_mid_4k            = 52.0f;
    out_cfg->r_broad_4k          = 136.0f;
    out_cfg->eps_mid             = 0.0075f;
    out_cfg->eps_broad           = 0.0120f;
    out_cfg->eps_chroma          = 0.0060f;
    out_cfg->edge_var_lo         = 0.0035f;
    out_cfg->edge_var_hi         = 0.0140f;
    out_cfg->max_lin             = 0.985f;
    out_cfg->opacity             = 1.0f;
    out_cfg->is_angel_tan        = 0;
    out_cfg->input_is_linear     = 0;
    out_cfg->reserved            = 0u;
}

/* The second (and last) FDIT_API export — see the header contract for return codes and the full
 * pipeline description. All buffer pointers are CUDA DEVICE pointers: zero H2D/D2H staging. */
FDIT_API int fdit_skin_blotch_v8_apply_rgb_f32(
    const float* d_src,
    float* d_dst,
    const float* d_protect_mask,
    const float* d_chain_mask,
    int width, int height,
    const FditSkinBlotchV8Config* cfg,
    cudaStream_t stream) {

    /* ---- validation: NULL required args -> -1 ---- */
    if (d_src == nullptr || d_dst == nullptr || cfg == nullptr) return -1;

    /* ---- dims / overflow -> -2 ---- */
    if (width <= 0 || height <= 0) return -2;
    if ((uint64_t)width > (uint64_t)(1u << 24) || (uint64_t)height > (uint64_t)(1u << 24)) return -2;
    const uint64_t px = (uint64_t)width * (uint64_t)height;
    if (px > (uint64_t)(SIZE_MAX / 16u)) return -2;     /* room for [px*3] floats + scratch math */

    /* ---- cfg range validation -> -2 ---- */
    const int cfg_err = fd_sb_validate_cfg(cfg);
    if (cfg_err != 0) return cfg_err;

    /* ---- alignment -> -2 (checked before any deref/CUDA work) ---- */
    if (((uintptr_t)d_src & 3u) != 0u) return -2;
    if (((uintptr_t)d_dst & 3u) != 0u) return -2;
    if (d_protect_mask != nullptr && ((uintptr_t)d_protect_mask & 3u) != 0u) return -2;
    if (d_chain_mask != nullptr && ((uintptr_t)d_chain_mask & 3u) != 0u) return -2;

    /* ---- partial overlap between any two buffers -> -2 (exact dst==src aliasing allowed) ---- */
    const size_t nb_rgb = (size_t)px * 3u * sizeof(float);   /* explicit sizeof(T) product */
    const size_t nb_pl  = (size_t)px * sizeof(float);        /* explicit sizeof(T) product */
    if (fd_sb_partial_overlap(d_src, nb_rgb, d_dst, nb_rgb)) return -2;
    if (d_protect_mask != nullptr) {
        if (fd_sb_partial_overlap(d_protect_mask, nb_pl, d_src, nb_rgb)) return -2;
        if (fd_sb_partial_overlap(d_protect_mask, nb_pl, d_dst, nb_rgb)) return -2;
        if (d_chain_mask != nullptr && fd_sb_partial_overlap(d_protect_mask, nb_pl, d_chain_mask, nb_pl)) return -2;
    }
    if (d_chain_mask != nullptr && fd_sb_partial_overlap(d_chain_mask, nb_pl, d_src, nb_rgb)) return -2;
    if (d_chain_mask != nullptr && fd_sb_partial_overlap(d_chain_mask, nb_pl, d_dst, nb_rgb)) return -2;

    /* ---- exact 0-ULP passthrough when opacity <= 0: raw bit copy, never touching the pipeline ---- */
    if (cfg->opacity <= 0.0f) {
        if (d_dst != d_src) {                              /* dst==src is a zero-cost no-op */
            cudaError_t e = cudaMemcpyAsync(d_dst, d_src, nb_rgb, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return -3;
        }
        return 0;
    }

    /* ---- compute path: hold the scratch mutex across acquisition AND every launch ---- */
    std::lock_guard<std::mutex> sb_lock(g_sb_scratch_mu);

    const size_t plane_bytes = ((size_t)px * sizeof(float) + 255u) & ~(size_t)255u;

    /* ---- derived radii / Gaussian parameters (contract formulas, FP32 on host) ---- */
    const int mn = width < height ? width : height;
    float s_res = (float)mn / 4160.0f;                   /* UNCLAMPED per contract: only sig is floored */

    float sig = cfg->sigma_uhf_4k * s_res;
    if (sig < 1.1f) sig = 1.1f;
    if (sig > 16.0f) sig = 16.0f;                       /* keeps rg <= FD_SB_RG_CAP consistent */
    int rg = (int)ceilf(3.0f * sig);
    if (rg < 1) rg = 1;
    if (rg > FD_SB_RG_CAP) rg = FD_SB_RG_CAP;
    const float sig2inv = (float)(1.0 / (2.0 * (double)sig * (double)sig));

    /* Host-side double-precision Gaussian normalization sum — passed to the kernels verbatim so the
     * CPU golden reference normalizes with the identical value. */
    double sw_sum = 0.0;
    for (int d = -rg; d <= rg; ++d) {
        const double dd = (double)d;
        sw_sum += exp(-(dd * dd) / (2.0 * (double)sig * (double)sig));
    }
    const float inv_sw = (float)(1.0 / sw_sum);

    const int r_var   = 10 * s_res >= 3.0f ? (int)lroundf(10.0f * s_res) : 3;
    int r_mid   = (int)lroundf(cfg->r_mid_4k * s_res);   if (r_mid   < 4) r_mid   = 4;
    int r_broad = (int)lroundf(cfg->r_broad_4k * s_res); if (r_broad < 8) r_broad = 8;

    /* ---- Wave FD-W30d SoL fast-path gate: runtime opt-out env OR small-frame/small-radius fallback
     * keeps the EXACT legacy 24-plane path untouched; otherwise the compact 7-full + 19-quarter
     * layout runs the 5-pillar speed-of-light pipeline (bitwise identical to legacy). ---- */
    const char* sb_legacy_env = getenv("FDIT_SKIN_BLOTCH_LEGACY");
    const bool sb_legacy_on = sb_legacy_env != nullptr && strcmp(sb_legacy_env, "1") == 0;
    const bool sb_sol_fast = !sb_legacy_on && mn >= 256 && r_mid >= 16 && r_broad >= 16;

    const int qw = width / 4, qh = height / 4;          /* quarter-res grid dims (fast path only) */
    const int rq_mid = r_mid / 4, rq_broad = r_broad / 4;
    const size_t qplane_bytes = ((size_t)qw * (size_t)qh * sizeof(float) + 255u) & ~(size_t)255u;

    const size_t tiles_hx = (size_t)((width + FD_SB_CHUNK - 1) / FD_SB_CHUNK) * (size_t)height;
    const size_t tiles_vx = (size_t)((width + FD_SB_BLOCK - 1) / FD_SB_BLOCK)
                               * (size_t)((height + FD_SB_VCHUNK - 1) / FD_SB_VCHUNK);
    const size_t tiles_hx_q = (size_t)((qw + FD_SB_CHUNK - 1) / FD_SB_CHUNK) * (size_t)qh;
    const size_t tiles_vx_q = (size_t)((qw + FD_SB_BLOCK - 1) / FD_SB_BLOCK)
                                 * (size_t)((qh + FD_SB_VCHUNK - 1) / FD_SB_VCHUNK);

    /* Dynamic SMEM for the block-cooperative horizontal kernels: [2][FD_SB_BLOCK + 2R] staged taps. */
    const size_t smem_varh   = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)r_var)   * sizeof(float);
    const size_t smem_midh   = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)r_mid)   * sizeof(float);
    const size_t smem_broadh = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)r_broad) * sizeof(float);
    const size_t smem_q_midh   = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)rq_mid)   * sizeof(float);
    const size_t smem_q_broadh = 2u * ((size_t)FD_SB_BLOCK + 2u * (size_t)rq_broad) * sizeof(float);

    /* Scratch plane pointers — both layouts share the pL0/pA0/pB0/pVAR/pLS/pGH/pHU2 full-res slots;
     * the legacy layout adds the 17 extra full-res planes, the fast layout adds 19 quarter-res planes. */
    float *pL0 = nullptr, *pA0 = nullptr, *pB0 = nullptr, *pVAR = nullptr, *pLS = nullptr;
    float *pGH = nullptr, *pHU = nullptr, *pHU2 = nullptr;
    float *pHS = nullptr, *pHSP = nullptr, *pHS2 = nullptr, *pHSP2 = nullptr;
    float *pCA = nullptr, *pCB = nullptr, *pHA = nullptr, *pHB = nullptr;
    float *pMAM = nullptr, *pMBM = nullptr, *pMAB = nullptr, *pMBB = nullptr;
    float *pMACA = nullptr, *pMBCA = nullptr, *pMACB = nullptr, *pMBCB = nullptr;
    float *qLS = nullptr, *qA0 = nullptr, *qB0 = nullptr;
    float *qHU_b = nullptr, *qHU2_b = nullptr, *qHU = nullptr, *qHU2 = nullptr;
    float *qHP = nullptr, *qHP2 = nullptr, *qCA = nullptr, *qCB = nullptr;
    float *qMAM = nullptr, *qMBM = nullptr, *qMAB = nullptr, *qMBB = nullptr;
    float *qMACA = nullptr, *qMBCA = nullptr, *qMACB = nullptr, *qMBCB = nullptr;

    float* ws = nullptr;
    if (sb_sol_fast) {
        /* Compact layout: 7 full-res planes + 19 quarter-res planes (-1.64 GiB / -66% peak VRAM at
         * 26MP). pHU doubles as the Gaussian-H temp pGH after stage b consumed the variance stats. */
        ws = fd_sb_acquire_scratch((size_t)7u * plane_bytes + (size_t)19u * qplane_bytes);
        if (ws == nullptr) return -3;
        const size_t pf = plane_bytes / sizeof(float);
        const size_t qf = qplane_bytes / sizeof(float);
        pL0  = ws;              pA0  = ws + pf;          pB0  = ws + 2u * pf;
        pVAR = ws + 3u * pf;    pLS  = ws + 4u * pf;     pGH  = ws + 5u * pf;
        pHU  = pGH;             pHU2 = ws + 6u * pf;
        float* qb = ws + (size_t)7u * pf;
        qLS   = qb;             qA0   = qb + qf;         qB0   = qb + 2u * qf;
        qHU_b = qb + 3u * qf;   qHU2_b= qb + 4u * qf;    qHU   = qb + 5u * qf;
        qHU2  = qb + 6u * qf;   qHP   = qb + 7u * qf;    qHP2  = qb + 8u * qf;
        qCA   = qb + 9u * qf;   qCB   = qb + 10u * qf;   qMAM  = qb + 11u * qf;
        qMBM  = qb + 12u * qf;  qMAB  = qb + 13u * qf;   qMBB  = qb + 14u * qf;
        qMACA = qb + 15u * qf;  qMBCA = qb + 16u * qf;   qMACB = qb + 17u * qf;
        qMBCB = qb + 18u * qf;
        /* Legacy-only slots: dead dummies (never read/written on the fast path); pCA/pCB alias the
         * quarter coefficient/temp planes so the shared stage-b mode-0 launch keeps six DISTINCT
         * dummy-free pointers without a second code path. */
        pHS = pHU2; pHSP = pHU2; pHSP2 = pHU2; pHS2 = pHU2;
        pCA = qMAM; pCB = qCA; pHA = pHU2; pHB = pHU2;
        pMAM = qMAM; pMBM = qMBM; pMAB = qMAB; pMBB = qMBB;
        pMACA = qMACA; pMBCA = qMBCA; pMACB = qMACB; pMBCB = qMBCB;
    } else {
        ws = fd_sb_acquire_scratch((size_t)FD_SB_NPLANES * plane_bytes);   /* realloc sync only here */
        if (ws == nullptr) return -3;
        const size_t pf = plane_bytes / sizeof(float);        /* floats per plane slot */
        pL0   = ws;                                   /* L0      : decoded OKLab L          */
        pA0   = ws + pf;                              /* A0      : decoded OKLab a          */
        pB0   = ws + 2u * pf;                         /* B0      : decoded OKLab b          */
        pVAR  = ws + 3u * pf;                         /* VAR     : local variance of L0     */
        pLS   = ws + 4u * pf;                         /* LS      : Gaussian-smoothed L0     */
        pGH   = ws + 5u * pf;                         /* GH      : Gaussian h-pass temp     */
        pHU   = ws + 6u * pf;                         /* HU      : horizontal box mean temp */
        pHU2  = ws + 7u * pf;                         /* HU2     : horizontal box mean temp */
        pHS   = ws + 8u * pf;                         /* HS      : r_broad h-mean of a0          */
        pHSP  = ws + 9u * pf;                         /* HSP     : r_broad h-mean of L_smooth*a0  */
        pHS2  = ws + 10u * pf;                        /* HS2     : r_broad h-mean of b0          */
        pHSP2 = ws + 11u * pf;                        /* HSP2    : r_broad h-mean of L_smooth*b0  */
        pCA   = ws + 12u * pf;                        /* CA/CB   : He coefficient planes (temp)   */
        pCB   = ws + 13u * pf;
        pHA   = ws + 14u * pf;                        /* HA/HB   : box_h of coefficient planes   */
        pHB   = ws + 15u * pf;
        pMAM  = ws + 16u * pf;                        /* MAM/MBM : mid guided coeff means   */
        pMBM  = ws + 17u * pf;
        pMAB  = ws + 18u * pf;                        /* MAB/MBB : broad guided coeff means */
        pMBB  = ws + 19u * pf;
        pMACA = ws + 20u * pf;                        /* MACA/MBCA/MACB/MBCB : chroma coeff means */
        pMBCA = ws + 21u * pf;
        pMACB = ws + 22u * pf;
        pMBCB = ws + 23u * pf;
    }

    /* a) fused decode + variance horizontal box */
    fd_sb_k_decode_varh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_varh, stream>>>(
        d_src, pL0, pA0, pB0, pHU, pHU2, width, height, r_var, cfg->input_is_linear);
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* b) vertical variance composition -> VAR plane */
    if (sb_sol_fast) {
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pL0, qCA, pVAR, qMAM, width, height, r_var, cfg->eps_mid, 0);   /* mode 0 never reads in2/in3 or o1: all six pointers are DISTINCT planes on the compact layout too -> zero -Wrestrict aliasing */
    } else {
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pGH, pCB, pVAR, pCA, width, height, r_var, cfg->eps_mid, 0);   /* mode 0 never reads in2/in3 or o1: all six pointers are DISTINCT planes (pGH/pCB/pCA are dead dummy slots here; pGH is rewritten by stage c on the same stream before any read) -> zero -Wrestrict aliasing */
    }
    if (cudaGetLastError() != cudaSuccess) return -3;

    /* c) separable Gaussian blur of L0 -> L_smooth */
    if (sb_sol_fast) {
        fd_sb_k_gauss_h_smem<<<fd_sb_grid_blocks((size_t)height * (((size_t)width + FD_SB_BLOCK - 1) / FD_SB_BLOCK)), FD_SB_BLOCK, 0, stream>>>(
            pL0, pGH, width, height, rg, sig2inv, inv_sw);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_gauss_v_fast<<<fd_sb_grid_blocks((((size_t)width + FD_SB_BLOCK - 1) / FD_SB_BLOCK)
                                                 * (((size_t)height + FD_SB_VSTRIP - 1) / FD_SB_VSTRIP)), FD_SB_BLOCK, 0, stream>>>(
            pGH, pLS, width, height, rg, sig2inv, inv_sw);
        if (cudaGetLastError() != cudaSuccess) return -3;
    } else {
        fd_sb_k_gauss_h<<<fd_sb_grid_threads(px, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
            pL0, pGH, width, height, rg, sig2inv, inv_sw);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_gauss_v<<<fd_sb_grid_threads(px, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
            pGH, pLS, width, height, rg, sig2inv, inv_sw);
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    /* ---- Wave FD-W30d SoL fast path: compact 7-full + 19-quarter scratch, single-pass downsample,
     * SMEM-staged Gaussian H + coalesced strip Gaussian V, quarter-res He filters with shared r_broad
     * guide stats (3 -> 1), and direct quarter-res bilinear sampling in fd_sb_k_final_q (zero
     * full-res upsample kernels). Bitwise identical to the legacy path below; that path stays
     * verbatim for FDIT_SKIN_BLOTCH_LEGACY=1 and every small-frame/small-radius fallback. ---- */
    if (sb_sol_fast) {
        /* d0) SINGLE-PASS 3-plane 4x4 downsample: pLS/pA0/pB0 read ONCE -> qLS/qA0/qB0. */
        fd_sb_k_downsample3<<<fd_sb_grid_threads((size_t)qw * (size_t)qh, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
            pLS, pA0, pB0, qLS, qA0, qB0, width, height, qw, qh);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* d1) mid-scale TRUE 2D He self-guided filter at QUARTER resolution -> qMAM/qMBM (NO upsample;
         * identical kernel sequence/FP order as the legacy fd_sb_he_fast mid call with rq = r_mid/4). */
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_midh, stream>>>(
            qLS, qLS, qHU, qHU2, qw, qh, rq_mid, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU, qHU2, qHU, qHU2, qCA, qCB, qw, qh, rq_mid, cfg->eps_mid, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_midh, stream>>>(
            qCA, qCB, qHU, qHU2, qw, qh, rq_mid, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU, qHU2, qCA, qCB, qMAM, qMBM, qw, qh, rq_mid, cfg->eps_mid, 2);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* d2) broad-scale TRUE 2D He self-guided filter at QUARTER resolution -> qMAB/qMBB. The guide
         * stats (qHU_b,qHU2_b) are computed ONCE here and REUSED by BOTH chroma filters below (3 -> 1). */
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qLS, qLS, qHU_b, qHU2_b, qw, qh, rq_broad, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU_b, qHU2_b, qHU_b, qHU2_b, qCA, qCB, qw, qh, rq_broad, cfg->eps_broad, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qCA, qCB, qHU, qHU2, qw, qh, rq_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU, qHU2, qCA, qCB, qMAB, qMBB, qw, qh, rq_broad, cfg->eps_broad, 2);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* e) chroma evening at QUARTER resolution: guided filters on (guide=qLS, src=qA0) and
         * (guide=qLS, src=qB0) sharing the r_broad guide stats (qHU_b,qHU2_b) — NO upsamples. */
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qA0, qLS, qHP, qHP2, qw, qh, rq_broad, 2);          /* a-channel src pair */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU_b, qHU2_b, qHP, qHP2, qCA, qCB, qw, qh, rq_broad, cfg->eps_chroma, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qCA, qCB, qHU, qHU2, qw, qh, rq_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU, qHU2, qCA, qCB, qMACA, qMBCA, qw, qh, rq_broad, cfg->eps_chroma, 2);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qB0, qLS, qHP, qHP2, qw, qh, rq_broad, 2);          /* b-channel src pair */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU_b, qHU2_b, qHP, qHP2, qCA, qCB, qw, qh, rq_broad, cfg->eps_chroma, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx_q), FD_SB_BLOCK, smem_q_broadh, stream>>>(
            qCA, qCB, qHU, qHU2, qw, qh, rq_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx_q), FD_SB_BLOCK, 0, stream>>>(
            qHU, qHU2, qCA, qCB, qMACB, qMBCB, qw, qh, rq_broad, cfg->eps_chroma, 2);
        if (cudaGetLastError() != cudaSuccess) return -3;

        /* f) fused reconstruct with DIRECT quarter-res bilinear sampling of all eight coefficient
         * planes — eliminates ALL four full-res fd_sb_k_upsample kernels (-1.66 GB DRAM @26MP). */
        fd_sb_k_final_q<<<fd_sb_grid_blocks((size_t)height * (((size_t)width + FD_SB_BLOCK - 1) / FD_SB_BLOCK)), FD_SB_BLOCK, 0, stream>>>(
            d_src, pVAR, pLS,
            qMAM, qMBM, qMAB, qMBB, qMACA, qMBCA, qMACB, qMBCB,
            d_protect_mask, d_chain_mask, d_dst,
            width, height, qw, qh,
            cfg->luma_lift_strength, cfg->chroma_even_strength, cfg->max_dl_lift,
            cfg->edge_var_lo, cfg->edge_var_hi, cfg->max_lin, cfg->opacity,
            cfg->is_angel_tan, cfg->input_is_linear);
        if (cudaGetLastError() != cudaSuccess) return -3;

        return 0;                                                /* pool lives until process exit */
    }

    /* d1) mid-scale TRUE 2D He self-guided filter -> MAM/MBM. He & Sun FAST path (s=4 downsample,
     * quarter-res He machinery with rq = r_mid/4, bilinear upsample of mean_a/mean_b) whenever
     * min(W,H) >= 256 && r_mid >= 16; otherwise the exact full-resolution four-stage path.
     * Fast-path scratch reuse: iq->GH (free after stage c), ip->HS, hu/hu2->HU/HU2,
     * hp/hp2->HSP/HS2 (unused here), ca/cb->CA/CB — every slot is regenerated by its consumer
     * before any read, and the persistent inputs (LS/A0/B0/src) are never touched. */
    if (mn >= 256 && r_mid >= 16) {
        if (fd_sb_he_fast(pLS, pLS, pGH, pHS, pHU, pHU2, pHSP, pHS2,
                          pCA, pCB, pMAM, pMBM,
                          width, height, r_mid, cfg->eps_mid, 0, stream) != 0) return -3;
    } else {
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_midh, stream>>>(
            pLS, pLS, pHU, pHU2, width, height, r_mid, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pHU, pHU2, pCA, pCB, width, height, r_mid, cfg->eps_mid, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_midh, stream>>>(
            pCA, pCB, pHU, pHU2, width, height, r_mid, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pCA, pCB, pMAM, pMBM, width, height, r_mid, cfg->eps_mid, 2);   /* pCA/pCB: dead dummy in2/in3 slots */
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    /* d2) broad-scale TRUE 2D He self-guided filter -> MAB/MBB (same fast/exact structure). */
    if (mn >= 256 && r_broad >= 16) {
        if (fd_sb_he_fast(pLS, pLS, pGH, pHS, pHU, pHU2, pHSP, pHS2,
                          pCA, pCB, pMAB, pMBB,
                          width, height, r_broad, cfg->eps_broad, 0, stream) != 0) return -3;
    } else {
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pLS, pLS, pHU, pHU2, width, height, r_broad, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pHU, pHU2, pCA, pCB, width, height, r_broad, cfg->eps_broad, 0);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pCA, pCB, pHU, pHU2, width, height, r_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pCA, pCB, pMAB, pMBB, width, height, r_broad, cfg->eps_broad, 2);   /* pCA/pCB: dead dummy in2/in3 slots */
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    /* e) chroma evening: TRUE 2D He guided filters on (guide=L_smooth, src=a0) and (guide=L_smooth,
     * src=b0). Fast path per channel when min(W,H) >= 256 && r_broad >= 16; otherwise the exact
     * full-resolution path sharing the r_broad guide stats HU/HU2 across both channels. */
    if (mn >= 256 && r_broad >= 16) {
        if (fd_sb_he_fast(pLS, pA0, pGH, pHS, pHU, pHU2, pHSP, pHS2,
                          pCA, pCB, pMACA, pMBCA,
                          width, height, r_broad, cfg->eps_chroma, 1, stream) != 0) return -3;
        if (fd_sb_he_fast(pLS, pB0, pGH, pHS, pHU, pHU2, pHSP, pHS2,
                          pCA, pCB, pMACB, pMBCB,
                          width, height, r_broad, cfg->eps_chroma, 1, stream) != 0) return -3;
    } else {
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pLS, pLS, pHU, pHU2, width, height, r_broad, 0);          /* shared guide stats */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pA0, pLS, pHS, pHSP, width, height, r_broad, 2);          /* a-channel src pair */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pHS, pHSP, pCA, pCB, width, height, r_broad, cfg->eps_chroma, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pCA, pCB, pHA, pHB, width, height, r_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHA, pHB, pCA, pCB, pMACA, pMBCA, width, height, r_broad, cfg->eps_chroma, 2);   /* pCA/pCB: dead dummy in2/in3 slots */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pB0, pLS, pHS2, pHSP2, width, height, r_broad, 2);        /* b-channel src pair */
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv_coeff<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHU, pHU2, pHS2, pHSP2, pCA, pCB, width, height, r_broad, cfg->eps_chroma, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxh<<<fd_sb_grid_blocks(tiles_hx), FD_SB_BLOCK, smem_broadh, stream>>>(
            pCA, pCB, pHA, pHB, width, height, r_broad, 1);
        if (cudaGetLastError() != cudaSuccess) return -3;
        fd_sb_k_boxv<<<fd_sb_grid_blocks(tiles_vx), FD_SB_BLOCK, 0, stream>>>(
            pHA, pHB, pCA, pCB, pMACB, pMBCB, width, height, r_broad, cfg->eps_chroma, 2);   /* pCA/pCB: dead dummy in2/in3 slots */
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    /* f) fused reconstruct */
    fd_sb_k_final<<<fd_sb_grid_threads(px, FD_SB_BLOCK), FD_SB_BLOCK, 0, stream>>>(
        d_src, pVAR, pLS, pMAM, pMBM, pMAB, pMBB, pMACA, pMBCA, pMACB, pMBCB,
        d_protect_mask, d_chain_mask, d_dst,
        width, height,
        cfg->luma_lift_strength, cfg->chroma_even_strength, cfg->max_dl_lift,
        cfg->edge_var_lo, cfg->edge_var_hi, cfg->max_lin, cfg->opacity,
        cfg->is_angel_tan, cfg->input_is_linear);
    if (cudaGetLastError() != cudaSuccess) return -3;

    return 0;                                            /* pool lives until process exit (atexit hook) */
}
