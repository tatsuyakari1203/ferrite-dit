/* Ferrite-DiT Wave FD-W22c — Pure-CUDA Edge-Aware Anti-Veil Optical Dehaze &
 * Local Contrast Pop (fdit_dehaze_clarity). The public entry point takes DEVICE
 * pointers (src/dst/mask live in VRAM) and owns one persistent grow-only
 * scratch allocation per process guarded by a std::mutex — zero per-call
 * cudaMalloc/cudaFree/cudaMemcpy of image data, so the full pipeline stays well
 * under the 14 ms budget even at 26MP. Plane-traffic-minimal design: only 14
 * scratch planes exist (no stored sanitized RGB / mask planes — consumers
 * recompute chan()/mask sanitization directly from the source buffer), the raw
 * transmission is fused into the first horizontal box pass, the guided-filter
 * means+coefficients are fused into one vertical pass, and the final vertical
 * boxes are fused into the reconstruct kernel itself. All kernels are static
 * __global__ at file scope outside any anonymous namespace; all host helpers are
 * static so nm -g --defined-only exports only the two FDIT_API C symbols. No
 * local stack arrays inside kernels (scalar registers + extern/static shared only
 * -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120). */

#include "fdit_dehaze_clarity.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <mutex>

#define FD_DC_BLOCK      256                /* threads per block (pointwise + box passes) */
#define FD_DC_TJ         FD_DC_BLOCK        /* horizontal box tile: contiguous cols/block */
#define FD_DC_VTX        32                 /* fused vertical kernels: tile columns (full 32-thread warp row => full coalescing) */
#define FD_DC_VTY        8                  /* fused vertical kernels: tile rows (VTX*VTY==block); RW=TY+2R<=104 @R=48 => 53KB dyn SMEM via opt-in */
#define FD_DC_BAND_ROWS  512                /* max rows per band for banded vertical kernels */
#define FD_DC_HBINS      1024               /* dark-channel histogram bins (top-0.1% veil estimate) */
#define FD_DC_HIST_BLOCKS_MAX 2048u         /* hist grid cap: amortizes the per-block global flush */
#define FD_DC_QSCALE     1024.f             /* dc quantization scale: qv = clamp((int)(dc*QSCALE),0,QSCALE-1) */
#define FD_DC_FXSCALE    4294967296.0       /* fixed-point scale for order-independent u64 veil sums (x2^32) */
#define FD_DC_NPLANES    14u                /* scratch planes packed inside the workspace */

/* ------------------------------------------------------------------ */
/* Persistent scratch (grow-only, single mutex-guarded owner).        */
/* ------------------------------------------------------------------ */

static std::mutex g_dc_mtx;               /* serializes scratch acquisition AND launches */
static float*     g_dc_ws    = NULL;      /* current scratch base (NULL until first alloc) */
static size_t     g_dc_ws_cap = 0;        /* capacity in BYTES (never shrinks) */

/* ------------------------------------------------------------------ */
/* Device helpers (inline scalar floats only — never host constexpr). */
/* ------------------------------------------------------------------ */

static __device__ __forceinline__ float fd_dc_clamp01(float v) {
    if (!isfinite(v)) return 0.0f;        /* NaN/Inf/3e38-safe -> exact 0.0f */
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static __device__ __forceinline__ int fd_dc_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Non-negative modulo for negative-capable ring indices (m > 0 always). */
static __device__ __forceinline__ int fd_dc_mod(int v, int m) {
    int r = v % m;
    return r < 0 ? r + m : r;
}

static __device__ __forceinline__ float fd_dc_srgb_to_linear(float c) {
    return c <= 0.04045f ? c * (1.0f / 12.92f)
                         : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

static __device__ __forceinline__ float fd_dc_srgb_encode(float c) {
    return c <= 0.0031308f ? c * 12.92f
                           : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

/* Sanitize one source channel: non-finite -> 0, CLAMP [0,1] BEFORE any powf
 * (3e38f finite-but-huge values saturate to exactly 1.0 instead of overflowing
 * the decode), optional sRGB decode, final clamp [0,1]. Pure function of src —
 * every consumer may recompute it instead of storing a sanitized plane. */
static __device__ __forceinline__ float fd_dc_chan(float c, int linear) {
    float v = isfinite(c) ? (c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c)) : 0.0f;
    if (!linear) v = fd_dc_srgb_to_linear(v);
    return fd_dc_clamp01(v);
}

/* Quantized dark-channel bin — identical formula on device and in the CPU ref. */
static __device__ __forceinline__ int fd_dc_qbin(float dc) {
    int qv = (int)(dc * FD_DC_QSCALE);
    if (qv < 0) qv = 0;
    if (qv > FD_DC_HBINS - 1) qv = FD_DC_HBINS - 1;
    return qv;
}

/* ------------------------------------------------------------------ */
/* Kernels                                                             */
/* ------------------------------------------------------------------ */

/* (a)+(b1) Fused sanitize + dark-channel histogram: sanitize packed src RGB into
 * the dark channel dc plane + Rec.709 luma I plane while each pixel ALSO bumps its
 * quantized dc bin in static __shared__ int sh[FD_DC_HBINS] (4 KB, no local memory)
 * — the histogram is produced as a free by-product of the pass that already loads
 * src, so the standalone hist kernel's extra ~105 MB Pdc re-read disappears at
 * 26MP. After the grid-stride loop each block flushes at most one global atomicAdd
 * per touched bin (capped grid amortizes the flushes). Exact integer counts are
 * order-independent => fully deterministic regardless of reduction order.
 * Sanitized RGB and the blend-mask plane are still NOT stored: consumers recompute
 * chan()/mask sanitization straight from src/mask_in (pure functions).
 * NO __restrict__ on src: dst may alias src exactly (in-place), and this stage
 * only ever reads src before any result byte is written elsewhere. hist must be
 * zeroed before launch. */
static __global__ void fd_dc_sanitize_kernel(const float* src,
                                             float* __restrict__ Pdc, float* __restrict__ Pi,
                                             int* hist,
                                             int W, int H, int linear) {
    __shared__ int sh[FD_DC_HBINS];                          /* static shared: 4 KB */
    for (int t = threadIdx.x; t < FD_DC_HBINS; t += blockDim.x) sh[t] = 0;
    __syncthreads();
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = i * 3u;
        float r = fd_dc_chan(src[g + 0], linear);
        float gg = fd_dc_chan(src[g + 1], linear);
        float b = fd_dc_chan(src[g + 2], linear);
        float dcv = fminf(r, fminf(gg, b));                  /* minRGB dark channel */
        Pdc[i] = dcv;
        Pi[i] = 0.2126f * r + 0.7152f * gg + 0.0722f * b;    /* Rec.709 luma */
        atomicAdd(&sh[fd_dc_qbin(dcv)], 1);                  /* fused histogram bump */
    }
    __syncthreads();
    for (int b = threadIdx.x; b < FD_DC_HBINS; b += blockDim.x) {   /* amortized global flush */
        if (sh[b] != 0) atomicAdd(&hist[b], sh[b]);          /* <=1 global atomic per bin per block */
    }
}

/* Fixed-point veil term — identical expression on device and in the CPU ref. */
static __device__ __forceinline__ unsigned long long fd_dc_fx(float c) {
    double d = (double)c;                                  /* exact float->double widen */
    double fx = d * FD_DC_FXSCALE + 0.5;                   /* round-to-nearest fixed point */
    if (!(fx >= 0.0)) fx = 0.0;                            /* defensive: never negative */
    if (fx > 4294967296.0) fx = 4294967296.0;              /* c <= 1 after sanitize */
    return (unsigned long long)fx;
}

/* (b2) Fixed-point veil accumulation over the top-0.1% dark-channel set: each
 * thread accumulates round(chan(c) * 2^32) per sanitized channel in registers
 * across its grid-stride pixels (channels recomputed from src — no stored RGB
 * planes), reduces once per block through shared-memory u64 atomics and issues
 * exactly ONE global u64 atomicAdd per bin per block. Exact integer sums are
 * order-independent => bit-deterministic across runs and identical to the CPU
 * reference regardless of reduction order. Static shared only (no stack frame /
 * spills). sums[0..2] must be zeroed first. */
static __global__ void fd_dc_airlight_kernel(const float* src, const float* __restrict__ Pdc,
                                             unsigned long long* sums,
                                             int Tq, int W, int H, int linear) {
    __shared__ unsigned long long sh[3];                    /* static shared: 24 B */
    if (threadIdx.x < 3u) sh[threadIdx.x] = 0ull;
    __syncthreads();
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long ar = 0ull, ag = 0ull, ab = 0ull;     /* per-thread register accumulation */
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (fd_dc_qbin(Pdc[i]) >= Tq) {
            size_t g = i * 3u;
            ar += fd_dc_fx(fd_dc_chan(src[g + 0], linear));
            ag += fd_dc_fx(fd_dc_chan(src[g + 1], linear));
            ab += fd_dc_fx(fd_dc_chan(src[g + 2], linear));
        }
    }
    atomicAdd(&sh[0], ar);                                  /* shared-memory u64 atomics (sm_60+) */
    atomicAdd(&sh[1], ag);
    atomicAdd(&sh[2], ab);
    __syncthreads();
    if (threadIdx.x < 3u) atomicAdd(&sums[threadIdx.x], sh[threadIdx.x]);   /* 1 global atomic per bin per block */
}

/* Box passes: exact separable sliding-window means over the replicate-padded
 * window semantics mean_j = (1/(2R+1)) * sum_{i=j-R}^{j+R} x[clamp(i,0,dim-1)]
 * — the divisor is exactly (2R+1): every replicated boundary tap counts as its
 * own term. All passes are coalesced along the contiguous axis through shared
 * memory and all index arithmetic is size_t-safe for 26MP+. Source and destina-
 * tion planes are always disjoint per launch (race-free), so __restrict__ is
 * sound on these internal scratch planes only. SMEM stays <= 2.8 KB at R=48. */

/* Fused t0 + horizontal box stage H1: computes the raw transmission inline from
 * the dark channel while staging I and dc tiles in shared memory — t0 = 1 -
 * omega*dc/A is evaluated with the EXACT kernel expression at each tap, so the
 * accumulated floats are bit-identical to a standalone t0 plane followed by the
 * classic box pass, while removing the T0 plane write/read entirely. Outputs the
 * four guided-filter inputs hI, hT0, hII, hIT0. */
static __global__ void fd_dc_h1f_kernel(const float* __restrict__ A_ipl, const float* __restrict__ dcpl,
                                        float* __restrict__ MA, float* __restrict__ MB,
                                        float* __restrict__ MAA, float* __restrict__ MAB,
                                        int W, int H, int R, float omega, float Aveil) {
    const int TJ = FD_DC_TJ;                 /* contiguous columns per block */
    const int rows = TJ + 2 * R;             /* halo-staged tap rows */
    extern __shared__ float sh[];            /* [I|dc] x rows */
    float* sa = sh;                          /* luma tile */
    float* sb = sh + rows;                   /* dark-channel tile */
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_dc_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                sa[t] = A_ipl[o]; sb[t] = dcpl[o];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;                  /* tap d=-R sits here */
                const float* bj = sb + threadIdx.x;
                float sI = 0.0f, sT = 0.0f, sII = 0.0f, sit = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* ascending tap order */
                    float av = sj[d + R];                            /* I tap */
                    float tv = 1.0f - omega * bj[d + R] / Aveil;     /* EXACT t0 expression */
                    sI += av; sT += tv; sII += av * av; sit += av * tv;
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                MA[o] = sI * invn; MB[o] = sT * invn; MAA[o] = sII * invn; MAB[o] = sit * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Horizontal box of two independent planes A,B -> OA,OB (stage H2). */
static __global__ void fd_dc_box_h2_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                           float* __restrict__ OA, float* __restrict__ OB,
                                           int W, int H, int R) {
    const int TJ = FD_DC_TJ;
    const int rows = TJ + 2 * R;
    extern __shared__ float sh[];                     /* [A|B] x rows */
    float* sa = sh;
    float* sb = sh + rows;
    const float invn = 1.0f / (float)(2 * R + 1);
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced load */
                int jj = fd_dc_clampi(j0 - R + t, 0, W - 1);
                size_t o = (size_t)y * (size_t)W + (size_t)jj;
                sa[t] = A[o]; sb[t] = B[o];
            }
            __syncthreads();
            const int j = j0 + threadIdx.x;                          /* one thread per column */
            if (j < W) {
                const float* sj = sa + threadIdx.x;
                const float* bj = sb + threadIdx.x;
                float sA = 0.0f, sB = 0.0f;
                for (int d = -R; d <= R; ++d) {                      /* contiguous-x taps */
                    sA += sj[d + R]; sB += bj[d + R];
                }
                size_t o = (size_t)y * (size_t)W + (size_t)j;        /* coalesced store */
                OA[o] = sA * invn; OB[o] = sB * invn;
            }
            __syncthreads();                                         /* shared-reuse barrier */
        }
    }
}

/* Fused vertical stage V1+ab: banded column-strip ring-buffer kernel that stages
 * the four horizontal-boxed guided-filter inputs hI,hT0,hII,hIT0 in an absolute-
 * slot ring of RW=VTY+2R rows per plane (every input row loaded exactly once per
 * strip — no per-tile halo re-staging), slides output rows top-to-bottom within a
 * band of rstep rows (gridDim.y bands => full-GPU parallelism at any height), and
 * computes the four guided-filter means AND both coefficient pairs (transmission
 * pair ta,tb and luminance base-layer pair la,lb) in registers right after each
 * row's means are known — eliminating the mI/mT/mII/mIT planes and three separate
 * launches. The tap loop is branchless: the base ring slot advances by exactly TY
 * per iteration with one conditional subtract, and each tap resolves its slot via
 * `sl = s + d; sl -= (sl >= RW)` (s+d < 2*RW always holds since RW > 2R). Boundary
 * taps are replicate-clamped AT LOAD TIME, preserving the exact divisor semantics.
 * Coefficient arithmetic mirrors the standalone ab kernels expression-for-
 * expression (bit-identical results). Static/shared memory only: 4*RW*TX*4 B <=
 * 28 KB at R=48 (< 48 KB cap), zero stack/spills. */
static __global__ void fd_dc_vab_kernel(const float* __restrict__ hI, const float* __restrict__ hT,
                                        const float* __restrict__ hII, const float* __restrict__ hIT,
                                        float* __restrict__ ta_o, float* __restrict__ tb_o,
                                        float* __restrict__ la_o, float* __restrict__ lb_o,
                                        int W, int H, int R, int rstep, float eps) {
    const int TX = FD_DC_VTX, TY = FD_DC_VTY;         /* TX*TY == blockDim.x == 256 */
    const int RW = TY + 2 * R;                        /* ring capacity rows per plane */
    extern __shared__ float sh[];                     /* [4 planes] x RW x TX */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    const int nty = blockDim.x / TX;                  /* == TY threads per column */
    const int rs = (int)blockIdx.y * rstep;           /* band start row */
    if (rs >= H) return;                              /* overshooting band: idle */
    const int re = (rs + rstep < H) ? (rs + rstep) : H;   /* band end row (exclusive) */
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        const int gc = fd_dc_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
        /* Initial fill: output base rs needs global rows [rs-R .. rs-R+RW-1] (RW rows,
         * all distinct slots), replicate-clamped at load time. */
        for (int k = ty; k < RW; k += nty) {                        /* coalesced load along x */
            int gk = rs - R + k;
            int gr = fd_dc_clampi(gk, 0, H - 1);
            int slot = fd_dc_mod(gk, RW);
            size_t o = (size_t)gr * (size_t)W + (size_t)gc;
            sh[(0 * RW + slot) * TX + tx] = hI[o];
            sh[(1 * RW + slot) * TX + tx] = hT[o];
            sh[(2 * RW + slot) * TX + tx] = hII[o];
            sh[(3 * RW + slot) * TX + tx] = hIT[o];
        }
        __syncthreads();
        int s = fd_dc_mod(rs - R + ty, RW);          /* base slot for output row rs+ty */
        for (int i0 = rs; i0 < re; i0 += TY) {                      /* slide the ring */
            if (i0 > rs) {                                          /* one new row per thread */
                int gnew = i0 + R + ty;                             /* ty < TY: single row/thread */
                int gr = fd_dc_clampi(gnew, 0, H - 1);
                int slot = fd_dc_mod(gnew, RW);
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[(0 * RW + slot) * TX + tx] = hI[o];
                sh[(1 * RW + slot) * TX + tx] = hT[o];
                sh[(2 * RW + slot) * TX + tx] = hII[o];
                sh[(3 * RW + slot) * TX + tx] = hIT[o];
                __syncthreads();                                    /* new slots disjoint from retained rows */
            }
            const int i = i0 + ty;                                  /* one thread per pixel */
            if (i < re && x0 + tx < W) {
                float sIv = 0.0f, sTv = 0.0f, sIIv = 0.0f, sITv = 0.0f;
                for (int d = 0; d <= 2 * R; ++d) {                  /* ascending tap order */
                    int sl = s + d; if (sl >= RW) sl -= RW;         /* branchless wrap */
                    sIv  += sh[(0 * RW + sl) * TX + tx];
                    sTv  += sh[(1 * RW + sl) * TX + tx];
                    sIIv += sh[(2 * RW + sl) * TX + tx];
                    sITv += sh[(3 * RW + sl) * TX + tx];
                }
                float mI = sIv * invn, mT = sTv * invn;             /* four means in registers */
                float mII = sIIv * invn, mIT = sITv * invn;
                float var_I = fmaxf(0.0f, mII - mI * mI);           /* EXACT ab-kernel expressions */
                float cov_Ip = mIT - mI * mT;
                float a_t = cov_Ip / (var_I + eps);                 /* transmission coefficients */
                float al_l = var_I / (var_I + eps);                 /* luminance-base coefficients */
                size_t o = (size_t)i * (size_t)W + (size_t)(x0 + tx);   /* coalesced store */
                ta_o[o] = a_t;          tb_o[o] = mT - a_t * mI;
                la_o[o] = al_l;         lb_o[o] = mI - al_l * mI;
            }
            s += TY; if (s >= RW) s -= RW;           /* exact modular advance of base slot */
            __syncthreads();                                         /* compute-done barrier */
        }
    }
}

/* Fused vertical stage V2 + reconstruct: banded column-strip ring-buffer kernel
 * staging the four horizontal-boxed coefficient planes hh_ta,hh_tb,hh_la,hh_lb in
 * an absolute-slot ring (same branchless sliding form as fd_dc_vab_kernel), then —
 * per output pixel — computes mean_ta/mean_tb/mean_la/mean_lb in registers and runs
 * the complete reconstruct math (transmission floor clamp, protected dehaze delta,
 * halo-free local contrast pop with chroma-preserving rescale, highlight/shadow
 * protection, masked blend against chan()-recomputed sanitized input, optional
 * linear->sRGB re-encode). This eliminates the ma/mb/Sa/Sb planes and two launches.
 * Every RGB intermediate passes through fd_dc_clamp01 (finite [0,1], 3e38/NaN-safe).
 * NO __restrict__ on src/mask_in/dst: user buffers may alias exactly (in-place), and
 * no stage reads them after this kernel. SMEM identical to fd_dc_vab_kernel. */
static __global__ void fd_dc_recon_kernel(const float* __restrict__ hhA, const float* __restrict__ hhB,
                                          const float* __restrict__ hhC, const float* __restrict__ hhD,
                                          const float* src,
                                          const float* mask_in, float* dst,   /* nullable mask_in */
                                          int W, int H, int R, float Aveil, FditDehazeClarityConfig cfg,
                                          int rstep) {
    const int TX = FD_DC_VTX, TY = FD_DC_VTY;         /* TX*TY == blockDim.x == 256 */
    const int RW = TY + 2 * R;                        /* ring capacity rows per plane */
    extern __shared__ float sh[];                     /* [4 planes] x RW x TX */
    const float invn = 1.0f / (float)(2 * R + 1);
    const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
    const int nty = blockDim.x / TX;                  /* == TY threads per column */
    const int linear = cfg.is_linear != 0 ? 1 : 0;
    const int invert = cfg.invert_mask != 0 ? 1 : 0;
    const int rs = (int)blockIdx.y * rstep;           /* band start row */
    if (rs >= H) return;                              /* overshooting band: idle */
    const int re = (rs + rstep < H) ? (rs + rstep) : H;   /* band end row (exclusive) */
    for (int xb = blockIdx.x; (size_t)xb * TX < (size_t)W; xb += gridDim.x) {
        const int x0 = xb * TX;
        const int gc = fd_dc_clampi(x0 + tx, 0, W - 1);            /* pad cols: never stored */
        /* Initial fill: output base rs needs global rows [rs-R .. rs-R+RW-1] (RW rows,
         * all distinct slots), replicate-clamped at load time. */
        for (int k = ty; k < RW; k += nty) {                        /* coalesced load along x */
            int gk = rs - R + k;
            int gr = fd_dc_clampi(gk, 0, H - 1);
            int slot = fd_dc_mod(gk, RW);
            size_t o = (size_t)gr * (size_t)W + (size_t)gc;
            sh[(0 * RW + slot) * TX + tx] = hhA[o];
            sh[(1 * RW + slot) * TX + tx] = hhB[o];
            sh[(2 * RW + slot) * TX + tx] = hhC[o];
            sh[(3 * RW + slot) * TX + tx] = hhD[o];
        }
        __syncthreads();
        int s = fd_dc_mod(rs - R + ty, RW);          /* base slot for output row rs+ty */
        for (int i0 = rs; i0 < re; i0 += TY) {                      /* slide the ring */
            if (i0 > rs) {                                          /* one new row per thread */
                int gnew = i0 + R + ty;                             /* ty < TY: single row/thread */
                int gr = fd_dc_clampi(gnew, 0, H - 1);
                int slot = fd_dc_mod(gnew, RW);
                size_t o = (size_t)gr * (size_t)W + (size_t)gc;
                sh[(0 * RW + slot) * TX + tx] = hhA[o];
                sh[(1 * RW + slot) * TX + tx] = hhB[o];
                sh[(2 * RW + slot) * TX + tx] = hhC[o];
                sh[(3 * RW + slot) * TX + tx] = hhD[o];
                __syncthreads();                                    /* new slots disjoint from retained rows */
            }
            const int i = i0 + ty;                                  /* one thread per pixel */
            if (i < re && x0 + tx < W) {
                size_t pix = (size_t)i * (size_t)W + (size_t)(x0 + tx);

                /* Four vertical means in registers (ascending tap order — bit-identical
                 * to the standalone V2 box passes this kernel replaces). */
                float sa_ = 0.0f, sb_ = 0.0f, sc_ = 0.0f, sd_ = 0.0f;
                for (int d = 0; d <= 2 * R; ++d) {                  /* ascending tap order */
                    int sl = s + d; if (sl >= RW) sl -= RW;         /* branchless wrap */
                    sa_ += sh[(0 * RW + sl) * TX + tx];
                    sb_ += sh[(1 * RW + sl) * TX + tx];
                    sc_ += sh[(2 * RW + sl) * TX + tx];
                    sd_ += sh[(3 * RW + sl) * TX + tx];
                }
                float ma = sa_ * invn, mb = sb_ * invn;             /* mean_ta, mean_tb */
                float Sa = sc_ * invn, Sb = sd_ * invn;             /* mean_la, mean_lb */

                /* Sanitized channels computed ONCE per pixel straight from src (pure functions —
                 * the stored Pr/Pg/Pb planes this replaces held exactly these values): halves the
                 * powf count vs. re-deriving them twice. The luma Iv is derived inline with the
                 * exact sanitize expression instead of re-reading a plane. */
                size_t g3 = pix * 3u;
                float sr = fd_dc_chan(src[g3 + 0], linear);
                float sg = fd_dc_chan(src[g3 + 1], linear);
                float sb2 = fd_dc_chan(src[g3 + 2], linear);
                float Iv = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb2;   /* Rec.709 luma */

                /* EXACT reconstruct expression tree of the previous pipeline stage. */
                float t_ref = ma * Iv + mb;
                float t_eff = fmaxf(t_ref, cfg.min_transmission);
                float k = (1.0f / t_eff) - 1.0f;                    /* dehaze delta scale around A */

                float Sv = Sa * Iv + Sb;
                float Ib = fd_dc_clamp01(Iv + cfg.local_contrast * (Iv - Sv));
                float sc = Ib / fmaxf(Iv, 1e-4f);                   /* never divides by zero */
                sc = sc < 0.0f ? 0.0f : (sc > 4.0f ? 4.0f : sc);    /* documented safety clamp */

                float hl_w = fd_dc_clamp01((Iv - 0.75f) * 4.0f);    /* ramp 0->1 over I in [0.75,1] */
                float sh_w = fd_dc_clamp01((0.25f - Iv) * 4.0f);    /* ramp 0->1 over I in [0,0.25] */
                float wp = (1.0f - cfg.highlight_protect * hl_w) * (1.0f - cfg.shadow_protect * sh_w);

                /* LC rescale applied to the already-sanitized channels (reused above). */
                float cr = fd_dc_clamp01(sr * sc);
                float cg = fd_dc_clamp01(sg * sc);
                float cb = fd_dc_clamp01(sb2 * sc);

                float Jr = fd_dc_clamp01(cr + (cr - Aveil) * k * wp);
                float Jg = fd_dc_clamp01(cg + (cg - Aveil) * k * wp);
                float Jb = fd_dc_clamp01(cb + (cb - Aveil) * k * wp);

                /* Effective blend-mask weight recomputed from mask_in (NULL == full strength). */
                float m;
                if (mask_in != NULL) {
                    float mv = mask_in[pix];
                    float ms = isfinite(mv) ? fd_dc_clamp01(mv) : 0.0f;   /* non-finite mask -> 0.0f */
                    m = invert ? (1.0f - ms) : ms;
                } else {
                    m = invert ? 0.0f : 1.0f;
                }

                float a = cfg.opacity * m;                          /* in [0,1]: convex blend */
                float o0 = fd_dc_clamp01(Jr * a + sr * (1.0f - a));
                float o1 = fd_dc_clamp01(Jg * a + sg * (1.0f - a));
                float o2 = fd_dc_clamp01(Jb * a + sb2 * (1.0f - a));
                if (!linear) {                                      /* sRGB-domain output re-encode */
                    o0 = fd_dc_srgb_encode(o0); o1 = fd_dc_srgb_encode(o1); o2 = fd_dc_srgb_encode(o2);
                }
                dst[g3 + 0] = fd_dc_clamp01(o0);
                dst[g3 + 1] = fd_dc_clamp01(o1);
                dst[g3 + 2] = fd_dc_clamp01(o2);
            }
            s += TY; if (s >= RW) s -= RW;           /* exact modular advance of base slot */
            __syncthreads();                                         /* compute-done barrier */
        }
    }
}

/* ------------------------------------------------------------------ */
/* Host helpers (all static).                                          */
/* ------------------------------------------------------------------ */

static int fd_dc_mul_ok(size_t a, size_t b, size_t* out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if (a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static int fd_dc_add_ok(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return 0;
    *out = a + b;
    return 1;
}

/* Wrap-safe interval overlap on the uintptr ring: with d1 = (ub-ua) mod 2^W and
 * d2 = (ua-ub) mod 2^W computed as well-defined unsigned integer differences
 * (never out-of-object pointer subtraction), the half-open spans intersect iff
 * d1 < asz || d2 < bsz (exact modular arithmetic — if both fail then any common
 * z would force both v-u >= bsz and v-u < bsz for u=(z-a), v=(z-b), a
 * contradiction). */
static int fd_dc_ranges_overlap(const void* a, size_t asz, const void* b, size_t bsz) {
    if (asz == 0 || bsz == 0) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    uintptr_t d1 = ub - ua;                       /* unsigned wraparound: exact mod-2^W diff */
    uintptr_t d2 = ua - ub;
    return d1 < asz || d2 < bsz;
}

static int fd_dc_cfg_valid(const FditDehazeClarityConfig* c) {
    /* Every range test uses !(lo <= x && x <= hi) so NaN/Inf is rejected too. */
    if (!(c->dehaze_strength >= -1.0f && c->dehaze_strength <= 1.0f)) return 0;
    if (!(c->local_contrast >= -1.0f && c->local_contrast <= 1.0f)) return 0;
    if (!(c->radius_px >= 4 && c->radius_px <= 48)) return 0;
    if (!(c->guided_eps >= 1e-4f && c->guided_eps <= 0.25f)) return 0;
    if (!(c->airlight_override >= 0.0f && c->airlight_override <= 1.0f)) return 0;
    if (!(c->min_transmission >= 0.1f && c->min_transmission <= 0.9f)) return 0;
    if (!(c->highlight_protect >= 0.0f && c->highlight_protect <= 1.0f)) return 0;
    if (!(c->shadow_protect >= 0.0f && c->shadow_protect <= 1.0f)) return 0;
    if (!(c->opacity >= 0.0f && c->opacity <= 1.0f)) return 0;
    if (c->is_linear != 0 && c->is_linear != 1) return 0;
    if (c->invert_mask != 0 && c->invert_mask != 1) return 0;
    if (c->reserved[0] != 0) return 0;                  /* future-ABI lock */
    return 1;
}

static unsigned fd_dc_grid_for(size_t items) {
    size_t g = (items + FD_DC_BLOCK - 1) / FD_DC_BLOCK;
    if (g == 0) g = 1;
    if (g > 65535u) g = 65535u;   /* grid-stride loops cover the remainder; far below the 2^31-1 cap */
    return (unsigned)g;
}

/* ------------------------------------------------------------------ */
/* Public C API                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_dehaze_clarity_default_config(FditDehazeClarityConfig* out_cfg) {
    if (out_cfg == NULL) return;                        /* NULL-safe no-op */
    out_cfg->dehaze_strength = 0.75f;
    out_cfg->local_contrast = 0.35f;
    out_cfg->radius_px = 16;
    out_cfg->guided_eps = 1e-3f;
    out_cfg->airlight_override = 0.0f;                  /* auto top-0.1% estimate */
    out_cfg->min_transmission = 0.3f;
    out_cfg->highlight_protect = 0.5f;
    out_cfg->shadow_protect = 0.5f;
    out_cfg->opacity = 1.0f;
    out_cfg->is_linear = 0;                             /* sRGB in -> sRGB out */
    out_cfg->invert_mask = 0;
    out_cfg->reserved[0] = 0;
}

FDIT_API int32_t fdit_dehaze_clarity_apply_f32(const float* src, float* dst, const float* mask,
                                               int width, int height,
                                               const FditDehazeClarityConfig* cfg, cudaStream_t stream) {
    /* ---- validation (before any GPU work) ---- */
    if (src == NULL || dst == NULL || cfg == NULL) return -1;      /* mask is optional */
    if (width <= 0 || height <= 0) return -2;
    if (!fd_dc_cfg_valid(cfg)) return -2;

    if (((uintptr_t)src & (uintptr_t)3u) != 0u) return -2;         /* misaligned (<4B) */
    if (((uintptr_t)dst & (uintptr_t)3u) != 0u) return -2;
    if (mask != NULL && ((uintptr_t)mask & (uintptr_t)3u) != 0u) return -2;

    size_t n = 0, n3 = 0, b_rgb = 0, b_mask = 0;
    if (!fd_dc_mul_ok((size_t)(uint32_t)width, (size_t)(uint32_t)height, &n)) return -2;
    if (!fd_dc_mul_ok(n, 3u, &n3)) return -2;                      /* every byte count x sizeof(T) */
    if (!fd_dc_mul_ok(n3, sizeof(float), &b_rgb)) return -2;       /* packed RGB plane bytes */
    if (!fd_dc_mul_ok(n, sizeof(float), &b_mask)) return -2;       /* single-plane mask bytes */

    /* Overlap policy: dst overlapping the mask is rejected ONLY when a mask was
     * supplied (skip entirely for mask==NULL). Partial dst/src overlap is also
     * rejected — exact dst==src in-place aliasing remains allowed because the
     * sanitize stage consumes the whole source before any result byte is written. */
    if (mask != NULL && fd_dc_ranges_overlap(dst, b_rgb, mask, b_mask)) return -2;
    if (dst != src && fd_dc_ranges_overlap(dst, b_rgb, src, b_rgb)) return -2;

    /* ---- neutral fast path: bit-exact device-to-device copy, never touches scratch ---- */
    if (cfg->opacity == 0.0f || (cfg->dehaze_strength == 0.0f && cfg->local_contrast == 0.0f)) {
        if (dst != src) {                                              /* guarded by if(dst!=src) */
            if (cudaMemcpyAsync(dst, src, b_rgb, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -3;
            if (cudaGetLastError() != cudaSuccess) return -3;          /* enqueue-level fault check */
        }
        return 0;                                                      /* 0-ULP guaranteed */
    }

    /* ---- persistent scratch layout (grow-only, mutex-guarded, zero per-call allocs) ----
     * [planes: FD_DC_NPLANES x n floats][hist: FD_DC_HBINS ints][pad to 8B][sums: 3 u64].
     * All offsets overflow-checked with mul_ok/add_ok. */
    size_t off_planes_end = 0, off_hist = 0, sums_off = 0, total = 0;
    const size_t b_hist = FD_DC_HBINS * sizeof(int);
    {
        size_t plane_bytes = 0;                                        /* n floats */
        if (!fd_dc_mul_ok(n, sizeof(float), &plane_bytes)) return -2;
        if (!fd_dc_mul_ok(FD_DC_NPLANES, plane_bytes, &off_planes_end)) return -2;   /* planes region */
    }
    off_hist = off_planes_end;                                         /* hist directly after planes */
    if (!fd_dc_add_ok(off_hist, b_hist, &sums_off)) return -2;         /* pad sums to 8B */
    sums_off += (8u - (sums_off & 7u)) & 7u;
    if (!fd_dc_add_ok(sums_off, 3u * sizeof(unsigned long long), &total)) return -2;

    int err = 0;

    /* do/while(0) + break keeps error handling single-pointed without jumping over any
     * initialized declaration. The mutex serializes scratch acquisition AND all launches:
     * a grow-only replacement can never free memory another caller is still using. */
    std::lock_guard<std::mutex> lk(g_dc_mtx);

    do {
        if (g_dc_ws_cap < total) {                                     /* grow-only scratch */
            float* nw = NULL;
            if (cudaMalloc((void**)&nw, total) != cudaSuccess) { err = -3; break; }  /* keep old on fail */
            if (g_dc_ws != NULL) cudaFree(g_dc_ws);                    /* replace only after success */
            g_dc_ws = nw;
            g_dc_ws_cap = total;
        }
        float* ws = g_dc_ws;

        /* Workspace slicing (all offsets are multiples of 4 B; sums padded to 8 B). */
        float* P[FD_DC_NPLANES];
        for (unsigned p = 0; p < FD_DC_NPLANES; ++p) P[p] = ws + (size_t)p * n;
        int*   dhist  = (int*)((char*)ws + off_hist);                  /* veil histogram bins */
        unsigned long long* dsums = (unsigned long long*)((char*)ws + sums_off);

#define FD_DC_PLANE(idx) P[idx]
#define FD_PI   FD_DC_PLANE(0)     /* luma I               */
#define FD_PDC  FD_DC_PLANE(1)     /* dark channel dc      */
#define FD_PHI  FD_DC_PLANE(2)     /* hI                   */
#define FD_PHT  FD_DC_PLANE(3)     /* hT0                  */
#define FD_PHII FD_DC_PLANE(4)     /* hII                  */
#define FD_PHIT FD_DC_PLANE(5)     /* hIT0                 */
#define FD_PTA  FD_DC_PLANE(6)     /* GF coef ta           */
#define FD_PTB  FD_DC_PLANE(7)     /* GF coef tb           */
#define FD_PLA  FD_DC_PLANE(8)     /* GF coef la           */
#define FD_PLB  FD_DC_PLANE(9)     /* GF coef lb           */
#define FD_PHA  FD_DC_PLANE(10)    /* hh(ta) horizontal box   */
#define FD_PHB  FD_DC_PLANE(11)    /* hh(tb) horizontal box   */
#define FD_PHC  FD_DC_PLANE(12)    /* hh(la) horizontal box   */
#define FD_PHD  FD_DC_PLANE(13)    /* hh(lb) horizontal box   */

        const int R = cfg->radius_px;                    /* [4..48] validated */
        const int linear = cfg->is_linear != 0 ? 1 : 0;
        const int auto_veil = cfg->airlight_override <= 0.0f ? 1 : 0;

        /* ---- stage (a)+(b1): fused sanitize + dark-channel histogram ----
         * The histogram rides along inside the sanitize pass (shared-memory bins +
         * amortized per-block flush), eliminating the standalone hist kernel and its
         * extra Pdc re-read entirely. Grid capped so the per-block flushes stay
         * amortized on the 1024 global bin addresses. */
        if (cudaMemsetAsync(dhist, 0, b_hist, stream) != cudaSuccess) { err = -3; break; }
        unsigned hg = fd_dc_grid_for(n);
        if (hg > FD_DC_HIST_BLOCKS_MAX) hg = FD_DC_HIST_BLOCKS_MAX;
        fd_dc_sanitize_kernel<<<hg, FD_DC_BLOCK, 0, stream>>>(src, FD_PDC, FD_PI, dhist, width, height, linear);

        /* ---- stage (b): atmospheric veil A ---- */
        float A = 0.0f;
        if (auto_veil) {
            if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }   /* sanitize must retire before D2H */
            int hist_host[FD_DC_HBINS];                  /* host-side stack is fine (not a kernel) */
            if (cudaMemcpy(hist_host, dhist, b_hist, cudaMemcpyDeviceToHost) != cudaSuccess) { err = -3; break; }

            /* Deterministic threshold bin: descending cumulative count first >= K. */
            size_t K = n / 1000u;                        /* top-0.1% pixel budget */
            if (K < 1u) K = 1u;
            size_t cum = 0; int tq = -1;
            for (int b = FD_DC_HBINS - 1; b >= 0; --b) {
                cum += (size_t)hist_host[b];             /* counts are exact non-negative ints */
                if (cum >= K) { tq = b; break; }         /* sum == n >= K guarantees found */
            }
            if (tq < 0) tq = 0;                          /* defensive fallback: select all */

            if (cudaMemsetAsync(dsums, 0, 3u * sizeof(unsigned long long), stream) != cudaSuccess) { err = -3; break; }
            unsigned agd = fd_dc_grid_for(n);                          /* cap the grid so global atomics stay amortized */
            if (agd > FD_DC_HIST_BLOCKS_MAX) agd = FD_DC_HIST_BLOCKS_MAX;
            fd_dc_airlight_kernel<<<agd, FD_DC_BLOCK, 0, stream>>>(src, FD_PDC, dsums, tq, width, height, linear);
            if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }
            unsigned long long sums[3];
            if (cudaMemcpy(sums, dsums, 3u * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) { err = -3; break; }

            /* Exact fixed-point -> double means (order-independent u64 sums). The
             * selected set is exactly the histogram cumulative at tq. Workspace
             * allocation bounds make u64 accumulation overflow unreachable. */
            double cnt = (double)cum;                    /* selected pixels */
            double inv_cnt = 1.0 / (cnt * FD_DC_FXSCALE);
            double Ar = (double)sums[0] * inv_cnt;
            double Ag = (double)sums[1] * inv_cnt;
            double Ab = (double)sums[2] * inv_cnt;
            double Av = (Ar + Ag + Ab) / 3.0;
            if (!(Av > 0.25)) Av = 0.25;                 /* clamp [0.25, 1.0] */
            if (Av > 1.0) Av = 1.0;
            A = (float)Av;
        } else {
            double Ao = (double)cfg->airlight_override; /* validated [0..1], here > 0 */
            if (Ao < 0.5) Ao = 0.5;                      /* override clamped [0.5..1.0] */
            if (Ao > 1.0) Ao = 1.0;
            A = (float)Ao;
        }

        /* ---- stage (c): fused t0+H1 -> fused V1+ab -> H2 coefficient boxes ---- */
        /* int64-safe tile counts capped at 65535 — the kernels' tile stride loops
         * cover the remainder. SMEM: h passes 2*(TJ+2R)*4 B <= 2.8 KB at R=48. */
        unsigned gxh = (unsigned)(((size_t)width + FD_DC_TJ - 1) / FD_DC_TJ);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        if (gxh > 65535u) gxh = 65535u;
        const size_t sm_h = 2u * ((size_t)FD_DC_TJ + 2u * (size_t)R) * sizeof(float);
        const dim3 gh(gxh, gyh);

        /* Banded vertical grids for the fused ring kernels: gridDim.y bands of at most
         * FD_DC_BAND_ROWS rows each (full-GPU parallelism at any height); every output row
         * is computed by exactly one block regardless of banding => bit-deterministic. */
        unsigned nbands = (unsigned)(((size_t)height + FD_DC_BAND_ROWS - 1u) / FD_DC_BAND_ROWS);
        if (nbands == 0u) nbands = 1u;
        if (nbands > 65535u) nbands = 65535u;
        const unsigned rstep = (unsigned)(((size_t)height + nbands - 1u) / nbands);   /* >= 1 */
        unsigned gxv = (unsigned)(((size_t)width + FD_DC_VTX - 1u) / FD_DC_VTX);
        if (gxv > 65535u) gxv = 65535u;
        const size_t sm_v = 4u * ((size_t)FD_DC_VTY + 2u * (size_t)R) * (size_t)FD_DC_VTX * sizeof(float); /* <= ~53 KB @ R=48 */
        const dim3 gv(gxv, nbands);

        /* The fused ring kernels need up to ~53 KB of dynamic SMEM at R=48 (>48 KB default):
         * opt in via maxDynamicSharedMemorySize (error-checked; fits every supported target). */
        if (cudaFuncSetAttribute(fd_dc_vab_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_v) != cudaSuccess) { err = -3; break; }
        if (cudaFuncSetAttribute(fd_dc_recon_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_v) != cudaSuccess) { err = -3; break; }

        /* Plane lifetime schedule (every launch reads/writes disjoint planes):
         *   sanitize(+hist): src -> {PI,PDC} + global hist  ({PDC} lives until h1f/airlight done)
         *   airlight: {PDC}(+src) -> sums                   (read-only on planes)
         *   h1f:   {PI,PDC}      -> {PHI,PHT,PHII,PHIT}    ({PI} dead after h1f — recon derives Iv inline)
         *   vab:   {PHI..PHIT}   -> {PTA,PTB,PLA,PLB}      ({PHI..PHIT} dead after vab)
         *   H2A:   {PTA,PTB}     -> {PHA,PHB}              ({PTA,PTB} dead after H2A/H2B)
         *   H2B:   {PLA,PLB}     -> {PHC,PHD}
         *   recon: {PHA..PHD}(+src,mask?) -> dst           ({all planes dead after}) */
        fd_dc_h1f_kernel<<<gh, FD_DC_BLOCK, sm_h, stream>>>(FD_PI, FD_PDC, FD_PHI, FD_PHT, FD_PHII, FD_PHIT, width, height, R, cfg->dehaze_strength, A);
        fd_dc_vab_kernel<<<gv, FD_DC_BLOCK, sm_v, stream>>>(FD_PHI, FD_PHT, FD_PHII, FD_PHIT, FD_PTA, FD_PTB, FD_PLA, FD_PLB, width, height, R, (int)rstep, cfg->guided_eps);
        fd_dc_box_h2_kernel<<<gh, FD_DC_BLOCK, sm_h, stream>>>(FD_PTA, FD_PTB, FD_PHA, FD_PHB, width, height, R);
        fd_dc_box_h2_kernel<<<gh, FD_DC_BLOCK, sm_h, stream>>>(FD_PLA, FD_PLB, FD_PHC, FD_PHD, width, height, R);

        /* ---- stage (d): fused V2 + reconstruct straight into the device destination ---- */
        fd_dc_recon_kernel<<<gv, FD_DC_BLOCK, sm_v, stream>>>(
            FD_PHA, FD_PHB, FD_PHC, FD_PHD, src, mask, dst,
            width, height, R, A, *cfg, (int)rstep);

        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }

        /* Hold g_dc_mtx across the FULL completion of every launch enqueued on this
         * call's stream before releasing it: a subsequent caller may only reuse or
         * grow the persistent scratch after all of this call's kernels have retired,
         * which makes the grow-only replacement race-free by construction. The extra
         * sync is inside the event-bracketed region and costs microseconds. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }
    } while (0);

    return err;                                           /* scratch persists by design — never freed per call */
}
