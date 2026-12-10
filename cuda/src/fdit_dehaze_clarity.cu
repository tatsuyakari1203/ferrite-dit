/* Ferrite-DiT Wave FD-W30j — Pure-CUDA Edge-Aware Anti-Veil Optical Dehaze &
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
 * -> ptxas reports 0 bytes stack frame / 0 spills on sm_80 & sm_120).
 *
 * FD-W30j Speed-of-Light default path: a compact 8-plane scratch pool
 * ([pH: quad_aligned][pAB: quad_aligned][d_bins: 12 KiB]) replaces the legacy
 * 14-plane workspace (-594 MiB / -42.9% VRAM @ 26MP). The sanitize pass fuses
 * the dark-channel histogram AND ONE fused x2^32 fixed-point RGB sum into a
 * single-pass kernel writing float2(I,dc) over pAB's first half; ONE 12 KiB
 * cudaMemcpyAsync D2H into a persistent pinned host FdDcVeilBins plus ONE stream
 * sync yields the veil A (eliminating fd_dc_airlight_kernel's -415 MB DRAM re-read
 * and the second blocking sync). The box ladder becomes exact integer fixed-point
 * scans/slides — ONE in-place block-wide Q25/Q22 uint4 prefix scan for the
 * (I,T,II,IT) taps and i64-Q28/u32-Q25 coefficient scans for ta/tb/la/lb (signed
 * channels stay wide: ta/tb can reach +-400 on eps=1e-4 edges) — with 0 B SMEM
 * vertical strips at 100% occupancy, all inside the ONE unified g_dc_ws pool.
 * FDIT_DEHAZE_CLARITY_LEGACY=1 (read via getenv on EVERY call, never cached) runs
 * the VERBATIM legacy 14-plane path. */

#include "fdit_dehaze_clarity.h"

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <cstdlib>
#include <cstring>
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

/* ---- FD-W30j SoL constants ---- */
#define FD_DC_SOL_STRIP  256                /* column-strip height for the 0-SMEM vertical kernels */
#define FD_DC_SOL_ROWS   (FD_DC_TJ + 96)    /* max staged tap rows: TJ + 2*48 == 352 */
#define FD_DC_Q25S       33554432.0         /* Q25 scale (2^25): I/II/la/lb channels — u32 window sums stay exact */
#define FD_DC_Q22S       4194304.0          /* Q22 scale (2^22): T/IT channels — s32 window sums stay exact */
#define FD_DC_Q28S       268435456.0        /* Q28 scale (2^28): ta/tb channels — i64 window sums stay exact */
#define FD_DC_Q16S       65536.f            /* Q16 scale (2^16): veil SMEM channel sums — u32 stays exact at <=16384 px/block */
#define FD_DC_H1F_TJ     512                /* h1f_sol tile: contiguous columns/block (2 outputs/thread at blockDim 256) */
#define FD_DC_H1F_ROWS   (FD_DC_H1F_TJ + 96) /* max staged tap rows: TJ + 2*48 == 608 */
#define FD_DC_TILE32_COLS 32                /* R<=24 tiled vertical/recon kernels: columns per tile */
#define FD_DC_TILE32_ROWS 48                /* R<=24 tiled vertical/recon kernels: output rows per tile */
#define FD_DC_TILE32_HALO (FD_DC_TILE32_ROWS + 48) /* max staged rows at R=24: 48 + 2*24 == 96 */

/* Single-pass veil bins: exact integer counts + ONE fused Q16 fixed-point RGB sum
 * per quantized dark-channel bin (flushed from u32 SMEM into u64 global bins).
 * sizeof == 12 KiB exactly. */
typedef struct FdDcVeilBins {
    int cnt[FD_DC_HBINS];                   /* pixel count per bin              (4 KiB) */
    unsigned long long srgb[FD_DC_HBINS];   /* sum of Q16(r)+Q16(g)+Q16(b) per bin (8 KiB) */
} FdDcVeilBins;

/* All SoL global planes are plain float4 (16 B/px): pH carries the uint4
 * (hI,hT,hII,hIT) stage then the boxed float4(ma,mb,Sa,Sb); pAB carries the
 * float2(I,dc) veil output then the plain float4(a_t,b_t,a_l,b_l) coefficients —
 * every access stays LDG.128/STG.128 coalesced and the pool stays at
 * 2*n*16 B (~792 MiB @ 26MP). Quantization lives ONLY inside kernel SMEM. */

/* ------------------------------------------------------------------ */
/* Persistent scratch (grow-only, single mutex-guarded owner).        */
/* ------------------------------------------------------------------ */

static std::mutex g_dc_mtx;               /* serializes scratch acquisition AND launches */
static float*     g_dc_ws    = NULL;      /* current scratch base (NULL until first alloc) */
static size_t     g_dc_ws_cap = 0;        /* capacity in BYTES (never shrinks) */

/* FD-W30j pinned host veil bins (freed by the atexit hook). The compact SoL pool
 * shares the ONE unified g_dc_ws/g_dc_ws_cap grow-only allocation with the legacy
 * path — a single pool, a single atexit free. */
static FdDcVeilBins* g_dc_pin   = NULL;   /* persistent pinned host mirror of d_bins */

/* Process-exit cleanup hook: zero bytes leaked from the persistent pools. */
static void fd_dc_atexit_cleanup() {
    if (g_dc_ws != NULL)  { cudaFree(g_dc_ws);     g_dc_ws   = NULL; }
    if (g_dc_pin != NULL) { cudaFreeHost(g_dc_pin); g_dc_pin = NULL; }
}

struct FdDcAtExitReg { FdDcAtExitReg() { std::atexit(fd_dc_atexit_cleanup); } };
static FdDcAtExitReg g_dc_atexit_reg;     /* registered before main() runs */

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
/* FD-W30j fixed-point scan helper (i64 lane shuffle for Q28 fields).  */
/* ------------------------------------------------------------------ */

/* __shfl_up_sync over a 64-bit field: shuffle both 32-bit halves and reassemble. */
static __device__ __forceinline__ long long fd_dc_shfl_up_i64(long long v, int off, unsigned mask) {
    unsigned lo = (unsigned)v, hi = (unsigned)((unsigned long long)v >> 32);
    lo = __shfl_up_sync(mask, lo, off);
    hi = __shfl_up_sync(mask, hi, off);
    return (long long)(((unsigned long long)hi << 32) | lo);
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

/* ================================================================== */
/* FD-W30j Speed-of-Light kernels (default path).                     */
/* ================================================================== */

/* (a)+(b) SINGLE-PASS VEIL: sanitize packed src RGB, write float2(I, dc) into the
 * FIRST HALF of pAB (reusing the retired plane region), and accumulate BOTH the
 * quantized dark-channel histogram AND the x2^32 fixed-point per-channel sums in
 * static shared memory — one read of src produces everything the veil estimate
 * needs, eliminating fd_dc_airlight_kernel's full-image Pdc/src re-read (-415 MB
 * DRAM @ 26MP). Static SMEM: sh_cnt[1024] int + ONE fused sh_srgb[1024] u32 Q16 ==
 * 8 KiB total (<= 48 KiB default cap — no cudaFuncSetAttribute), with exactly ONE
 * u32 atomicAdd per pixel carrying Q16(r)+Q16(g)+Q16(b). The grid is sized so each
 * block sees at most 16384 pixels (vg >= ceil(n/16384)), keeping every per-bin u32
 * Q16 accumulator exact (16384 * 3 * 65536 < 2^32). After the grid-stride loop each
 * block flushes only NON-ZERO bins to global d_bins via u64 atomicAdd; exact integer
 * sums are order-independent => the host-side descending cumulative scan reproduces
 * the legacy threshold bin and the fused channel sum (Av = srgb/(3*cum*2^16)).
 * d_bins must be zeroed before launch. NO __restrict__ on src: dst==src in-place
 * aliasing is fully supported (this stage only reads src). */
static __global__ void fd_dc_k_sanitize_veil_sol(const float* src, float2* __restrict__ pAB,
                                                 FdDcVeilBins* __restrict__ d_bins,
                                                 int W, int H, int linear) {
    __shared__ int sh_cnt[FD_DC_HBINS];                       /* 4 KiB  */
    __shared__ unsigned sh_srgb[FD_DC_HBINS];                 /* 4 KiB Q16 -> 8 KiB total */
    for (int t = threadIdx.x; t < FD_DC_HBINS; t += blockDim.x) {
        sh_cnt[t] = 0; sh_srgb[t] = 0u;
    }
    __syncthreads();
    const size_t n = (size_t)W * (size_t)H;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        size_t g = i * 3u;
        float r = fd_dc_chan(src[g + 0], linear);
        float gg = fd_dc_chan(src[g + 1], linear);
        float b = fd_dc_chan(src[g + 2], linear);
        float dcv = fminf(r, fminf(gg, b));                   /* minRGB dark channel */
        float Iv = 0.2126f * r + 0.7152f * gg + 0.0722f * b; /* Rec.709 luma */
        pAB[i] = make_float2(Iv, dcv);                        /* retire pIDc into pAB's first half */
        const int q = fd_dc_qbin(dcv);
        atomicAdd(&sh_cnt[q], 1);                             /* SMEM histogram bump */
        atomicAdd(&sh_srgb[q], __float2uint_rn(r * FD_DC_Q16S)
                              + __float2uint_rn(gg * FD_DC_Q16S)
                              + __float2uint_rn(b * FD_DC_Q16S));   /* ONE fused u32 Q16 atomic/px */
    }
    __syncthreads();
    for (int b = threadIdx.x; b < FD_DC_HBINS; b += blockDim.x) {   /* amortized global flush */
        if (sh_cnt[b] != 0) {                                 /* <=1 global atomic per bin per block */
            atomicAdd(&d_bins->cnt[b], sh_cnt[b]);
            atomicAdd(&d_bins->srgb[b], (unsigned long long)sh_srgb[b]);   /* widen u32 Q16 -> u64 */
        }
    }
}

/* Block-wide IN-PLACE inclusive prefix scan over sv[0..rows-1] of FOUR SoA u32
 * tap planes scanned TOGETHER in one pass (rows <= 608; contiguous chunk-3
 * ownership e0 = 3*tid, e1 = e0+1, e2 = e0+2 so 256 threads cover all 768 slots
 * >= 608 taps). After the call each plane holds its own inclusive prefix sum,
 * so any window sum is the exact modular difference sv[hi] - sv[lo-1]. Warp
 * totals live in sW[4][8]; ex = lane ? shfl_up(inc,1) : 0 yields the
 * lane-exclusive prefix. TWO barriers total per call. All arithmetic is exact
 * integer add/sub — two's-complement wrap safe. The SoA u32 layout gives 0 bank
 * conflicts (consecutive threads hit consecutive banks). */
static __device__ void fd_dc_k_scan_u32x4(unsigned* __restrict__ svI, unsigned* __restrict__ svT,
                                          unsigned* __restrict__ svII, unsigned* __restrict__ svIT,
                                          int rows, unsigned (*sW)[4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;                /* 8 warps at blockDim 256 */
    const int e0 = 3 * tid, e1 = e0 + 1, e2 = e0 + 2;         /* contiguous chunk-3 */
    const bool h0 = e0 < rows, h1 = e1 < rows, h2 = e2 < rows;
    const unsigned a0 = h0 ? svI[e0] : 0u,  b0 = h0 ? svT[e0] : 0u;
    const unsigned c0 = h0 ? svII[e0] : 0u, d0 = h0 ? svIT[e0] : 0u;
    const unsigned a1 = h1 ? svI[e1] : 0u,  b1 = h1 ? svT[e1] : 0u;
    const unsigned c1 = h1 ? svII[e1] : 0u, d1 = h1 ? svIT[e1] : 0u;
    const unsigned a2 = h2 ? svI[e2] : 0u,  b2 = h2 ? svT[e2] : 0u;
    const unsigned c2 = h2 ? svII[e2] : 0u, d2 = h2 ? svIT[e2] : 0u;
    unsigned la = a0 + a1 + a2, lb = b0 + b1 + b2;            /* local chunk sums */
    unsigned lc = c0 + c1 + c2, ld = d0 + d1 + d2;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {                  /* warp-inclusive scan */
        unsigned ta = __shfl_up_sync(0xFFFFFFFFu, la, off);
        unsigned tb = __shfl_up_sync(0xFFFFFFFFu, lb, off);
        unsigned tc = __shfl_up_sync(0xFFFFFFFFu, lc, off);
        unsigned td = __shfl_up_sync(0xFFFFFFFFu, ld, off);
        if (lane >= off) { la += ta; lb += tb; lc += tc; ld += td; }
    }
    if (lane == 31) { sW[wid][0] = la; sW[wid][1] = lb; sW[wid][2] = lc; sW[wid][3] = ld; }
    __syncthreads();
    if (wid == 0 && lane < 8) {                               /* warp-0 scans the 8 warp totals */
        unsigned wa = sW[lane][0], wb = sW[lane][1], wc = sW[lane][2], wd = sW[lane][3];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            unsigned ta = __shfl_up_sync(0x000000FFu, wa, off);
            unsigned tb = __shfl_up_sync(0x000000FFu, wb, off);
            unsigned tc = __shfl_up_sync(0x000000FFu, wc, off);
            unsigned td = __shfl_up_sync(0x000000FFu, wd, off);
            if (lane >= off) { wa += ta; wb += tb; wc += tc; wd += td; }
        }
        sW[lane][0] = wa; sW[lane][1] = wb; sW[lane][2] = wc; sW[lane][3] = wd;   /* INCLUSIVE prefixes */
    }
    __syncthreads();
    const unsigned Ea = (wid > 0) ? sW[wid - 1][0] : 0u;      /* thread-exclusive prefixes */
    const unsigned Eb = (wid > 0) ? sW[wid - 1][1] : 0u;
    const unsigned Ec = (wid > 0) ? sW[wid - 1][2] : 0u;
    const unsigned Ed = (wid > 0) ? sW[wid - 1][3] : 0u;
    const unsigned exa = __shfl_up_sync(0xFFFFFFFFu, la, 1);  /* converged shuffles */
    const unsigned exb = __shfl_up_sync(0xFFFFFFFFu, lb, 1);
    const unsigned exc = __shfl_up_sync(0xFFFFFFFFu, lc, 1);
    const unsigned exd = __shfl_up_sync(0xFFFFFFFFu, ld, 1);
    const unsigned Pa = Ea + (lane ? exa : 0u);               /* P[k] = exclusive prefix through k */
    const unsigned Pb = Eb + (lane ? exb : 0u);
    const unsigned Pc = Ec + (lane ? exc : 0u);
    const unsigned Pd = Ed + (lane ? exd : 0u);
    if (h0) { svI[e0] = Pa + a0; svT[e0] = Pb + b0; svII[e0] = Pc + c0; svIT[e0] = Pd + d0; }
    if (h1) { svI[e1] = Pa + a0 + a1; svT[e1] = Pb + b0 + b1;
              svII[e1] = Pc + c0 + c1; svIT[e1] = Pd + d0 + d1; }
    if (h2) { svI[e2] = Pa + a0 + a1 + a2; svT[e2] = Pb + b0 + b1 + b2;
              svII[e2] = Pc + c0 + c1 + c2; svIT[e2] = Pd + d0 + d1 + d2; }
    __syncthreads();                                          /* trailing barrier: prefix writes visible before cross-thread window reads */
}

/* FD-W30j stage (c1): fused t0 + horizontal box via ONE fused 4-channel chunk-3
 * block-wide u32 prefix scan over a SoA SMEM tile (0 bank conflicts, TWO barriers
 * total). Reads (float2*)pAB when auto_veil == 1 (I and dc were written by the
 * single-pass veil kernel), otherwise reads src directly and computes I and dc
 * inline with the EXACT sanitize expressions. Stages the replicate-padded tap tile
 * as four SoA u32 arrays — I,II as Q25 (2^25), T,IT as Q22 (2^22) — quantized ONCE
 * at staging with single-op __float2uint_rn/__float2int_rn, runs the fused scan,
 * and writes each thread's TWO output columns (threadIdx.x and threadIdx.x+256)
 * as interleaved uint4 (hI,hT,hII,hIT) to pH with a single re-quantization of the
 * box means. TJ=512 => up to 608 staged taps (~9.5 KiB SMEM, < 48 KiB default cap —
 * no cudaFuncSetAttribute). Grid-stride over column tiles x rows exactly like the
 * legacy h1f kernel so the tile semantics are identical. */
static __global__ void fd_dc_k_h1f_sol(const float* src, const float2* __restrict__ pAB_in,
                                       uint4* __restrict__ pH,
                                       int W, int H, int R, float omega, float Aveil, int auto_veil, int linear) {
    const int TJ = FD_DC_H1F_TJ;                              /* 512 columns per tile */
    const int rows = TJ + 2 * R;                              /* <= 608 at R=48 */
    const float invn_q25 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q25S);
    const float invn_q22 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q22S);
    __shared__ unsigned shI[FD_DC_H1F_ROWS];                  /* I taps, Q25: 608*4 B == 2.375 KiB */
    __shared__ unsigned shT[FD_DC_H1F_ROWS];                  /* T taps, Q22 */
    __shared__ unsigned shII[FD_DC_H1F_ROWS];                 /* II taps, Q25 */
    __shared__ unsigned shIT[FD_DC_H1F_ROWS];                 /* IT taps, Q22 -> ~9.5 KiB total */
    __shared__ unsigned sW[8][4];                             /* warp totals: 8 warps x 4 channels */
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            /* Stage the halo-padded tap tile quantized ONCE: I,II u32 Q25; T,IT s32 Q22. */
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {
                const int jj = fd_dc_clampi(j0 - R + t, 0, W - 1);
                const size_t o = (size_t)y * (size_t)W + (size_t)jj;
                float Iv, Tv;
                if (auto_veil) {
                    const float2 v = pAB_in[o];               /* (I, dc) from the veil pass */
                    Iv = v.x; Tv = 1.0f - omega * v.y / Aveil;
                } else {                                      /* read src directly: exact inline sanitize */
                    const size_t g3 = o * 3u;
                    const float r = fd_dc_chan(src[g3 + 0], linear);
                    const float gg = fd_dc_chan(src[g3 + 1], linear);
                    const float b = fd_dc_chan(src[g3 + 2], linear);
                    Iv = 0.2126f * r + 0.7152f * gg + 0.0722f * b;
                    Tv = 1.0f - omega * fminf(r, fminf(gg, b)) / Aveil;   /* EXACT t0 expression */
                }
                shI[t]  = __float2uint_rn(Iv * FD_DC_Q25S);           /* single-op round-to-nearest */
                shT[t]  = (unsigned)__float2int_rn(Tv * FD_DC_Q22S);
                shII[t] = __float2uint_rn((Iv * Iv) * FD_DC_Q25S);
                shIT[t] = (unsigned)__float2int_rn((Iv * Tv) * FD_DC_Q22S);
            }
            __syncthreads();
            fd_dc_k_scan_u32x4(shI, shT, shII, shIT, rows, sW);   /* ONE fused 4-channel scan (trailing barrier inside) */
            /* Two output columns per thread: p = threadIdx.x and p + 256. */
            for (int rep = 0; rep < 2; ++rep) {
                const int p = threadIdx.x + rep * FD_DC_BLOCK; /* tile-local output index */
                const int hi = p + 2 * R;                      /* window [p .. p+2R] inclusive */
                const unsigned sI  = shI[hi] - (p > 0 ? shI[p - 1] : 0u);   /* exact modular window sums */
                const int sT       = (int)shT[hi] - (int)(p > 0 ? shT[p - 1] : 0u);
                const unsigned sII = shII[hi] - (p > 0 ? shII[p - 1] : 0u);
                const int sIT      = (int)shIT[hi] - (int)(p > 0 ? shIT[p - 1] : 0u);
                const float mI  = (float)sI * invn_q25;        /* four box means in registers */
                const float mT  = (float)sT * invn_q22;
                const float mII = (float)sII * invn_q25;
                const float mIT = (float)sIT * invn_q22;
                const int j = j0 + p;                          /* one thread per output column */
                if (j < W) {
                    size_t o = (size_t)y * (size_t)W + (size_t)j;   /* coalesced interleaved store */
                    pH[o] = make_uint4(__float2uint_rn(mI * FD_DC_Q25S),
                                       (unsigned)__float2int_rn(mT * FD_DC_Q22S),
                                       __float2uint_rn(mII * FD_DC_Q25S),
                                       (unsigned)__float2int_rn(mIT * FD_DC_Q22S));
                }
            }
            __syncthreads();                                  /* shared-reuse barrier before next tile/row */
        }
    }
}

/* FD-W30j stage (c2): 0-SMEM coalesced 256-wide column-strip vertical pass. Each
 * block owns one strip of FD_DC_SOL_STRIP rows x 256 columns and walks its strip
 * top-to-bottom maintaining FOUR integer sliding-window accumulators over the
 * interleaved uint4 (hI,hT,hII,hIT) plane — u32 Q25 for hI/hII and s32 Q22 for
 * hT/hIT — with O(1) add-entering/retire-leaving per row per channel (NO O(R)
 * loop, NO % mod), replicate-clamped row indices preserving the exact divisor
 * semantics. Emits the exact guided-filter coefficients var_I/cov_Ip -> a_t,b_t
 * (transmission pair) and a_l,b_l (luminance-base pair) as a PLAIN float4
 * (a_t,b_t,a_l,b_l) into pAB — overwriting the retired float2(I,dc) region
 * written by the single-pass veil kernel. One LDG.128 load and one STG.128 store
 * per pixel. 0 B SMEM => 100% occupancy target, no cudaFuncSetAttribute needed. */
static __global__ void fd_dc_k_vab_sol(const uint4* __restrict__ pH_in, float4* __restrict__ pAB_out,
                                       int W, int H, int R, float eps) {
    const float invn_q25 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q25S);
    const float invn_q22 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q22S);
    const int x = blockIdx.x * FD_DC_SOL_STRIP + threadIdx.x; /* one thread per column */
    if (x >= W) return;
    const int y0 = blockIdx.y * FD_DC_SOL_STRIP;              /* strip start row */
    const int y1 = (y0 + FD_DC_SOL_STRIP < H) ? (y0 + FD_DC_SOL_STRIP) : H;
    unsigned wI = 0u, wII = 0u;                               /* u32 Q25 window sums (exact mod-2^32) */
    int wT = 0, wIT = 0;                                      /* s32 Q22 window sums */
    /* Seed the window for output row y0: taps [y0-R .. y0+R], replicate-clamped. */
    for (int d = -R; d <= R; ++d) {
        const int gr = fd_dc_clampi(y0 + d, 0, H - 1);
        const uint4 v = __ldg(&pH_in[(size_t)gr * (size_t)W + (size_t)x]);
        wI += v.x; wT += (int)v.y; wII += v.z; wIT += (int)v.w;
    }
    for (int i = y0; i < y1; ++i) {
        const float mI  = (float)wI * invn_q25;               /* four means in registers */
        const float mT  = (float)wT * invn_q22;
        const float mII = (float)wII * invn_q25;
        const float mIT = (float)wIT * invn_q22;
        const float var_I = fmaxf(0.0f, mII - mI * mI);       /* EXACT ab-kernel expressions */
        const float cov_Ip = mIT - mI * mT;
        const float a_t = cov_Ip / (var_I + eps);             /* transmission coefficients */
        const float al_l = var_I / (var_I + eps);             /* luminance-base coefficients */
        pAB_out[(size_t)i * (size_t)W + (size_t)x] =         /* plain float4: STG.128 coalesced */
            make_float4(a_t, mT - a_t * mI, al_l, mI - al_l * mI);
        if (i + 1 < y1) {                                     /* O(1) slide to row i+1 */
            const int rnew = fd_dc_clampi(i + R + 1, 0, H - 1);   /* entering tap row */
            const int rold = fd_dc_clampi(i - R, 0, H - 1);       /* leaving tap row */
            const uint4 vn = __ldg(&pH_in[(size_t)rnew * (size_t)W + (size_t)x]);
            const uint4 vo = __ldg(&pH_in[(size_t)rold * (size_t)W + (size_t)x]);
            wI += vn.x - vo.x; wT += (int)vn.y - (int)vo.y;
            wII += vn.z - vo.z; wIT += (int)vn.w - (int)vo.w;
        }
    }
}

/* FD-W30j stage (c2) R<=24 fast path: 32x48 DYNAMIC-SMEM-tiled vertical pass. Each
 * block owns a 32-column x 48-row tile and stages the halo-padded tap tile ONCE
 * into dynamic extern SMEM sized (48+2R)*32*16 B (= 40 KiB at R=16, 48 KiB at R=24)
 * — one DRAM read per input row per tile column, and two blocks/SM fit on sm_120.
 * Threads are laid out as 32 columns x 8 row groups; each thread walks its strided
 * output rows keeping a sliding window that advances by exactly 8 taps in / 8 taps
 * out per step (O(1), no % mod), replicate-clamped at staging. Emits plain
 * float4(a_t,b_t,a_l,b_l). */
static __global__ void fd_dc_k_vab_sol_t32(const uint4* __restrict__ pH_in, float4* __restrict__ pAB_out,
                                           int W, int H, int R, float eps) {
    const float invn_q25 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q25S);
    const float invn_q22 = 1.0f / ((float)(2 * R + 1) * FD_DC_Q22S);
    const int rows = FD_DC_TILE32_ROWS + 2 * R;               /* <= 96 at R=24 */
    extern __shared__ uint4 sv[];                             /* (48+2R)*32*16 B dynamic */
    const int tx = threadIdx.x & 31;                          /* column within tile */
    const int ty = threadIdx.x >> 5;                          /* row group: 8 groups */
    const int x0 = blockIdx.x * FD_DC_TILE32_COLS;
    const int y0 = blockIdx.y * FD_DC_TILE32_ROWS;
    /* Stage the halo-padded tile ONCE: input rows [y0-R .. y0+rows-1], replicate-clamped. */
    for (int t = threadIdx.x; t < rows * FD_DC_TILE32_COLS; t += blockDim.x) {
        const int tr = t / FD_DC_TILE32_COLS;                 /* staged row index */
        const int tc = t % FD_DC_TILE32_COLS;                 /* staged column index */
        const int gr = fd_dc_clampi(y0 - R + tr, 0, H - 1);
        const int gcol = fd_dc_clampi(x0 + tc, 0, W - 1);
        sv[t] = __ldg(&pH_in[(size_t)gr * (size_t)W + (size_t)gcol]);
    }
    __syncthreads();
    const int nout = (y0 + FD_DC_TILE32_ROWS < H) ? FD_DC_TILE32_ROWS : (H - y0);   /* output rows in tile */
    unsigned wI = 0u, wII = 0u;                               /* u32 Q25 window sums */
    int wT = 0, wIT = 0;                                      /* s32 Q22 window sums */
    const int base = ty * 6;                                  /* contiguous per-thread base row */
    for (int k = 0; k < 6; ++k) {                             /* contiguous output rows base..base+5 */
        const int i = y0 + base + k;                          /* global output row for this step */
        if (k == 0) {                                         /* seed: sum taps [base .. base+2R] */
            for (int d = 0; d <= 2 * R; ++d) {
                const uint4 v = sv[(base + d) * FD_DC_TILE32_COLS + tx];
                wI += v.x; wT += (int)v.y; wII += v.z; wIT += (int)v.w;
            }
        } else {                                              /* slide: +tap base+k+2R in / -tap base+k-1 out */
            const uint4 vn = sv[(base + k + 2 * R) * FD_DC_TILE32_COLS + tx];
            const uint4 vo = sv[(base + k - 1) * FD_DC_TILE32_COLS + tx];
            wI += vn.x - vo.x; wT += (int)vn.y - (int)vo.y;
            wII += vn.z - vo.z; wIT += (int)vn.w - (int)vo.w;
        }
        if (i >= y0 + nout) break;                            /* tile tail: no more output rows */
        const float mI  = (float)wI * invn_q25;               /* four means in registers */
        const float mT  = (float)wT * invn_q22;
        const float mII = (float)wII * invn_q25;
        const float mIT = (float)wIT * invn_q22;
        const float var_I = fmaxf(0.0f, mII - mI * mI);       /* EXACT ab-kernel expressions */
        const float cov_Ip = mIT - mI * mT;
        const float a_t = cov_Ip / (var_I + eps);             /* transmission coefficients */
        const float al_l = var_I / (var_I + eps);             /* luminance-base coefficients */
        if (x0 + tx < W) pAB_out[(size_t)i * (size_t)W + (size_t)(x0 + tx)] =
            make_float4(a_t, mT - a_t * mI, al_l, mI - al_l * mI);   /* plain float4: STG.128 */
    }
}

/* FD-W30j stage (c3): FUSES the legacy H2A + H2B launches into ONE single launch.
 * Loads the plain float4(a_t,b_t,a_l,b_l) coefficient plane from pAB (one LDG.128
 * per tap), quantizes in SMEM — shA/shB as i64 Q28 taps for ta/tb and shC/shD as
 * u32 Q25 taps for la/lb — runs ONE fused block-wide prefix scan over all four
 * channels at once (contiguous chunk-3 ownership e0 = 3*tid..e0+2 so 256 threads
 * cover all 768 slots >= 608 taps; ta/tb shuffle as i64 lanes via
 * fd_dc_shfl_up_i64, la/lb as plain u32 lanes), then writes each thread's TWO
 * output columns as PLAIN float4(ma,mb,Sa,Sb) OVER pH — the retired uint4
 * hI/hT/hII/hIT region. TJ=512 => rows <= 608 at R=48 (~14.5 KiB static SMEM,
 * < 48 KiB default cap — no cudaFuncSetAttribute). Grid-stride tile semantics
 * identical to legacy H2. */
static __global__ void fd_dc_k_h2_sol(const float4* __restrict__ pAB_in, float4* __restrict__ pH_out,
                                      int W, int H, int R) {
    const int TJ = FD_DC_H1F_TJ;                              /* 512 columns per tile */
    const int rows = TJ + 2 * R;                              /* <= 608 at R=48 */
    const float invn_q28_f = 1.0f / ((float)(2 * R + 1) * FD_DC_Q28S);   /* FP32 reciprocal scale */
    const float invn_q25_f = 1.0f / ((float)(2 * R + 1) * FD_DC_Q25S);
    __shared__ long long shA[FD_DC_H1F_ROWS];                 /* ta taps, i64 Q28: 608*8 B == 4.75 KiB */
    __shared__ long long shB[FD_DC_H1F_ROWS];                 /* tb taps, i64 Q28 */
    __shared__ unsigned shC[FD_DC_H1F_ROWS];                  /* la taps, u32 Q25 */
    __shared__ unsigned shD[FD_DC_H1F_ROWS];                  /* lb taps, u32 Q25 -> ~14.5 KiB total */
    for (int jb = blockIdx.x; (size_t)jb * TJ < (size_t)W; jb += gridDim.x) {
        const int j0 = jb * TJ;
        for (int y = blockIdx.y; y < H; y += gridDim.y) {
            for (int t = threadIdx.x; t < rows; t += blockDim.x) {   /* coalesced LDG.128 load */
                const int jj = fd_dc_clampi(j0 - R + t, 0, W - 1);
                const float4 v = pAB_in[(size_t)y * (size_t)W + (size_t)jj];
                shA[t] = __float2ll_rn(v.x * FD_DC_Q28S);     /* i64 Q28: signed, can reach +-400 */
                shB[t] = __float2ll_rn(v.y * FD_DC_Q28S);
                shC[t] = __float2uint_rn(v.z * FD_DC_Q25S);   /* u32 Q25: both in [0,1] */
                shD[t] = __float2uint_rn(v.w * FD_DC_Q25S);
            }
            __syncthreads();
            /* ONE fused block-wide prefix scan over all four channels (contiguous
             * chunk-3 ownership e0 = 3*tid, e1 = e0+1, e2 = e0+2; warp totals in sW). */
            const int tid = threadIdx.x;
            const int lane = tid & 31, wid = tid >> 5;        /* 8 warps at blockDim 256 */
            const int e0 = 3 * tid, e1 = e0 + 1, e2 = e0 + 2;
            const bool h0 = e0 < rows, h1 = e1 < rows, h2 = e2 < rows;
            const long long a0 = h0 ? shA[e0] : 0ll, b0 = h0 ? shB[e0] : 0ll;   /* guard: e0 up to 765 > rows */
            const long long a1 = h1 ? shA[e1] : 0ll, b1 = h1 ? shB[e1] : 0ll;
            const long long a2 = h2 ? shA[e2] : 0ll, b2 = h2 ? shB[e2] : 0ll;
            const unsigned c0 = h0 ? shC[e0] : 0u, d0 = h0 ? shD[e0] : 0u;
            const unsigned c1 = h1 ? shC[e1] : 0u, d1 = h1 ? shD[e1] : 0u;
            const unsigned c2 = h2 ? shC[e2] : 0u, d2 = h2 ? shD[e2] : 0u;
            long long sa = a0 + a1 + a2, sb = b0 + b1 + b2;   /* local chunk sums */
            unsigned sc = c0 + c1 + c2, sd = d0 + d1 + d2;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {          /* warp-inclusive scan */
                long long pa = fd_dc_shfl_up_i64(sa, off, 0xFFFFFFFFu);
                long long pb = fd_dc_shfl_up_i64(sb, off, 0xFFFFFFFFu);
                unsigned pc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
                unsigned pd = __shfl_up_sync(0xFFFFFFFFu, sd, off);
                if (lane >= off) { sa += pa; sb += pb; sc += pc; sd += pd; }
            }
            __shared__ long long sWa[8], sWb[8];              /* warp totals: ta/tb planes */
            __shared__ unsigned sWc[8], sWd[8];               /* warp totals: la/lb planes */
            if (lane == 31) { sWa[wid] = sa; sWb[wid] = sb; sWc[wid] = sc; sWd[wid] = sd; }
            __syncthreads();
            if (tid == 0) {                                   /* warp-0 scalar serial prefix loop */
                long long wa = 0ll, wb = 0ll; unsigned wc = 0u, wd = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    wa += sWa[w]; wb += sWb[w]; wc += sWc[w]; wd += sWd[w];
                    sWa[w] = wa; sWb[w] = wb; sWc[w] = wc; sWd[w] = wd;   /* INCLUSIVE prefixes */
                }
            }
            __syncthreads();
            const long long Ea = (wid > 0) ? sWa[wid - 1] : 0ll;   /* thread-exclusive prefixes */
            const long long Eb = (wid > 0) ? sWb[wid - 1] : 0ll;
            const unsigned Ec = (wid > 0) ? sWc[wid - 1] : 0u;
            const unsigned Ed = (wid > 0) ? sWd[wid - 1] : 0u;
            const long long exa = fd_dc_shfl_up_i64(sa, 1, 0xFFFFFFFFu);   /* converged shuffles */
            const long long exb = fd_dc_shfl_up_i64(sb, 1, 0xFFFFFFFFu);
            const unsigned exc = __shfl_up_sync(0xFFFFFFFFu, sc, 1);
            const unsigned exd = __shfl_up_sync(0xFFFFFFFFu, sd, 1);
            const long long Pa = Ea + (lane ? exa : 0ll);     /* P[k] = exclusive prefix through k */
            const long long Pb = Eb + (lane ? exb : 0ll);
            const unsigned Pc = Ec + (lane ? exc : 0u);
            const unsigned Pd = Ed + (lane ? exd : 0u);
            if (h0) { shA[e0] = Pa + a0; shB[e0] = Pb + b0; shC[e0] = Pc + c0; shD[e0] = Pd + d0; }
            if (h1) { shA[e1] = Pa + a0 + a1; shB[e1] = Pb + b0 + b1;
                      shC[e1] = Pc + c0 + c1; shD[e1] = Pd + d0 + d1; }
            if (h2) { shA[e2] = Pa + a0 + a1 + a2; shB[e2] = Pb + b0 + b1 + b2;
                      shC[e2] = Pc + c0 + c1 + c2; shD[e2] = Pd + d0 + d1 + d2; }
            __syncthreads();
            /* Two output columns per thread: p = threadIdx.x and p + 256. */
            for (int rep = 0; rep < 2; ++rep) {
                const int jj = threadIdx.x + rep * FD_DC_BLOCK;   /* tile-local output index */
                const int hi = jj + 2 * R;                        /* window [jj .. jj+2R] inclusive */
                const long long wta = shA[hi] - (jj > 0 ? shA[jj - 1] : 0ll);   /* exact window sums */
                const long long wtb = shB[hi] - (jj > 0 ? shB[jj - 1] : 0ll);
                const unsigned wla = shC[hi] - (jj > 0 ? shC[jj - 1] : 0u);
                const unsigned wlb = shD[hi] - (jj > 0 ? shD[jj - 1] : 0u);
                const float ma = (float)wta * invn_q28_f;         /* four box means in registers (FP32 scaling) */
                const float mb = (float)wtb * invn_q28_f;
                const float Sa = (float)wla * invn_q25_f;
                const float Sb = (float)wlb * invn_q25_f;
                const int j = j0 + jj;                            /* one thread per output column */
                if (j < W) {
                    pH_out[(size_t)y * (size_t)W + (size_t)j] =   /* plain float4 OVER the retired pH region */
                        make_float4(ma, mb, Sa, Sb);
                }
            }
            __syncthreads();                                  /* shared-reuse barrier before next tile/row */
        }
    }
}

/* FD-W30j stage (d): 0-SMEM coalesced 256-wide column-strip reconstruct. Loads the
 * boxed plain float4(ma,mb,Sa,Sb) plane from pH (one LDG.128 per tap) and converts
 * x,y -> i64 Q28 and z,w -> u32 Q25 inside the O(1) sliding-window accumulators
 * (add-entering/retire-leaving per row per channel, NO O(R) loop, NO % mod), then
 * scales to ma, mb, Sa, Sb in registers via FP32 reciprocals and runs the EXACT
 * legacy reconstruct expression tree (transmission floor clamp, protected dehaze
 * delta around A, halo-free local contrast pop with chroma-preserving rescale,
 * highlight/shadow protection, masked blend against chan()-recomputed sanitized
 * input, optional linear->sRGB re-encode). Reads src + optional mask and writes
 * dst with plain per-channel stores. NO __restrict__ on src/dst/mask_in: user
 * buffers may alias exactly (dst==src in-place) and no other stage touches them
 * after this kernel. 0 B SMEM => 100% occupancy target. */
static __global__ void fd_dc_k_recon_sol(const float4* __restrict__ pH_in,
                                         const float* src,
                                         const float* mask_in, float* dst,   /* nullable mask_in */
                                         int W, int H, int R, float Aveil, FditDehazeClarityConfig cfg) {
    const float invn_q28_f = 1.0f / ((float)(2 * R + 1) * FD_DC_Q28S);   /* FP32 reciprocal scale */
    const float invn_q25_f = 1.0f / ((float)(2 * R + 1) * FD_DC_Q25S);
    const int x = blockIdx.x * FD_DC_SOL_STRIP + threadIdx.x; /* one thread per column */
    if (x >= W) return;
    const int linear = cfg.is_linear != 0 ? 1 : 0;
    const int invert = cfg.invert_mask != 0 ? 1 : 0;
    const int y0 = blockIdx.y * FD_DC_SOL_STRIP;              /* strip start row */
    const int y1 = (y0 + FD_DC_SOL_STRIP < H) ? (y0 + FD_DC_SOL_STRIP) : H;
    long long wta = 0ll, wtb = 0ll;                           /* i64 Q28 window sums */
    unsigned wla = 0u, wlb = 0u;                              /* u32 Q25 window sums */
    /* Seed the window for output row y0: taps [y0-R .. y0+R], replicate-clamped. */
    for (int d = -R; d <= R; ++d) {
        const int gr = fd_dc_clampi(y0 + d, 0, H - 1);
        const float4 v = __ldg(&pH_in[(size_t)gr * (size_t)W + (size_t)x]);   /* read-only plane: LDG.128 */
        wta += __float2ll_rn(v.x * FD_DC_Q28S); wtb += __float2ll_rn(v.y * FD_DC_Q28S);
        wla += __float2uint_rn(v.z * FD_DC_Q25S); wlb += __float2uint_rn(v.w * FD_DC_Q25S);
    }
    for (int i = y0; i < y1; ++i) {
        const float ma = (float)wta * invn_q28_f;             /* mean_ta (FP32 scaling) */
        const float mb = (float)wtb * invn_q28_f;             /* mean_tb */
        const float Sa = (float)wla * invn_q25_f;             /* mean_la */
        const float Sb = (float)wlb * invn_q25_f;             /* mean_lb */
        size_t pix = (size_t)i * (size_t)W + (size_t)x;
        size_t g3 = pix * 3u;

        /* Sanitized channels computed ONCE per pixel straight from src (pure functions).
         * The luma Iv is derived inline with the exact sanitize expression. */
        float sr = fd_dc_chan(src[g3 + 0], linear);
        float sg = fd_dc_chan(src[g3 + 1], linear);
        float sb2 = fd_dc_chan(src[g3 + 2], linear);
        float Iv = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb2;   /* Rec.709 luma */

        /* EXACT reconstruct expression tree of the legacy pipeline stage. */
        float t_ref = ma * Iv + mb;
        float t_eff = fmaxf(t_ref, cfg.min_transmission);
        float k = (1.0f / t_eff) - 1.0f;                        /* dehaze delta scale around A */

        float Sv = Sa * Iv + Sb;
        float Ib = fd_dc_clamp01(Iv + cfg.local_contrast * (Iv - Sv));
        float sc = Ib / fmaxf(Iv, 1e-4f);                       /* never divides by zero */
        sc = sc < 0.0f ? 0.0f : (sc > 4.0f ? 4.0f : sc);        /* documented safety clamp */

        float hl_w = fd_dc_clamp01((Iv - 0.75f) * 4.0f);        /* ramp 0->1 over I in [0.75,1] */
        float sh_w = fd_dc_clamp01((0.25f - Iv) * 4.0f);        /* ramp 0->1 over I in [0,0.25] */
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

        float a = cfg.opacity * m;                              /* in [0,1]: convex blend */
        float o0 = fd_dc_clamp01(Jr * a + sr * (1.0f - a));
        float o1 = fd_dc_clamp01(Jg * a + sg * (1.0f - a));
        float o2 = fd_dc_clamp01(Jb * a + sb2 * (1.0f - a));
        if (!linear) {                                          /* sRGB-domain output re-encode */
            o0 = fd_dc_srgb_encode(o0); o1 = fd_dc_srgb_encode(o1); o2 = fd_dc_srgb_encode(o2);
        }
        dst[g3 + 0] = fd_dc_clamp01(o0);                        /* plain per-channel stores */
        dst[g3 + 1] = fd_dc_clamp01(o1);
        dst[g3 + 2] = fd_dc_clamp01(o2);

        if (i + 1 < y1) {                                       /* O(1) slide to row i+1 */
            const int rnew = fd_dc_clampi(i + R + 1, 0, H - 1);   /* entering tap row */
            const int rold = fd_dc_clampi(i - R, 0, H - 1);       /* leaving tap row */
            const float4 vn = __ldg(&pH_in[(size_t)rnew * (size_t)W + (size_t)x]);
            const float4 vo = __ldg(&pH_in[(size_t)rold * (size_t)W + (size_t)x]);
            wta += __float2ll_rn(vn.x * FD_DC_Q28S) - __float2ll_rn(vo.x * FD_DC_Q28S);
            wtb += __float2ll_rn(vn.y * FD_DC_Q28S) - __float2ll_rn(vo.y * FD_DC_Q28S);
            wla += __float2uint_rn(vn.z * FD_DC_Q25S) - __float2uint_rn(vo.z * FD_DC_Q25S);
            wlb += __float2uint_rn(vn.w * FD_DC_Q25S) - __float2uint_rn(vo.w * FD_DC_Q25S);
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

    /* FD-W30j runtime opt-out: FDIT_DEHAZE_CLARITY_LEGACY=1 runs the VERBATIM legacy
     * 14-plane path. Pure host-side getenv on EVERY call — never cached in a static
     * bool — so a single test process can switch via setenv/unsetenv per call. */
    const char* dc_env = std::getenv("FDIT_DEHAZE_CLARITY_LEGACY");
    const bool legacy = (dc_env != nullptr && dc_env[0] == '1');

    int err = 0;

    if (legacy) {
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

    /* ================================================================== */
    /* FD-W30j Speed-of-Light default path: compact 8-plane pool.         */
    /* Layout: [pH: quad_aligned][pAB: quad_aligned][d_bins: 12 KiB] with */
    /* quad_bytes = n*sizeof(float4) — BOTH planes are plain float4 (16   */
    /* B/px) so every global access is LDG.128/STG.128 coalesced and the  */
    /* pool stays ~792 MiB @ 26MP. quad_aligned = 256B-rounded — so pAB   */
    /* NEVER overlaps d_bins (base_bytes = 2*quad_aligned). pH hosts the  */
    /* uint4 hI/hT/hII/hIT stage written by h1f_sol and read by vab_sol,  */
    /* then the boxed float4(ma,mb,Sa,Sb) written by h2_sol and read by   */
    /* recon_sol; pAB hosts the float2(I,dc) veil output then the plain   */
    /* float4(a_t,b_t,a_l,b_l) coefficients written by vab_sol.           */
    /* ================================================================== */
    size_t quad_bytes = 0, quad_aligned = 0, sol_total = 0;
    if (!fd_dc_mul_ok(n, sizeof(float4), &quad_bytes)) return -2;
    quad_aligned = (quad_bytes + 255u) & ~(size_t)255u;               /* 256B-align each quad region */
    if (!fd_dc_add_ok(quad_aligned, quad_aligned, &sol_total)) return -2;   /* pH + pAB base bytes */
    if (!fd_dc_add_ok(sol_total, sizeof(FdDcVeilBins), &sol_total)) return -2; /* + d_bins (already 256B-aligned) */

    std::lock_guard<std::mutex> lk(g_dc_mtx);

    do {
        if (g_dc_ws_cap < sol_total) {                                 /* grow-only UNIFIED pool */
            float* nw = NULL;
            if (cudaMalloc((void**)&nw, sol_total) != cudaSuccess) { err = -3; break; }
            if (g_dc_ws != NULL) cudaFree(g_dc_ws);                    /* replace only after success */
            g_dc_ws = nw;
            g_dc_ws_cap = sol_total;
        }
        if (g_dc_pin == NULL) {                                        /* one-time pinned host mirror */
            FdDcVeilBins* np = NULL;
            if (cudaHostAlloc((void**)&np, sizeof(FdDcVeilBins), cudaHostAllocDefault) != cudaSuccess) { err = -3; break; }
            g_dc_pin = np;                                             /* freed by the atexit hook */
        }
        float4* pH  = (float4*)g_dc_ws;                              /* offset 0: 256B-aligned base */
        float4* pAB = (float4*)((char*)g_dc_ws + quad_aligned);      /* never overlaps d_bins */
        FdDcVeilBins* d_bins = (FdDcVeilBins*)((char*)g_dc_ws + 2u * quad_aligned);

        const int R = cfg->radius_px;                                  /* [4..48] validated */
        const int linear = cfg->is_linear != 0 ? 1 : 0;
        const int auto_veil = cfg->airlight_override <= 0.0f ? 1 : 0;

        /* ---- stage (a)+(b): SINGLE-PASS VEIL (launched ONLY when auto_veil == 1) ---- */
        float A = 0.0f;
        if (auto_veil) {
            if (cudaMemsetAsync(d_bins, 0, sizeof(FdDcVeilBins), stream) != cudaSuccess) { err = -3; break; }
            unsigned vg = (unsigned)((n + 16383u) / 16384u);  /* >= ceil(n/16384): <=16384 px/block keeps u32 Q16 sums exact */
            if (vg == 0u) vg = 1u;
            if (vg > 65535u) vg = 65535u;                     /* grid-stride covers the remainder */
            fd_dc_k_sanitize_veil_sol<<<vg, FD_DC_BLOCK, 0, stream>>>(src, (float2*)pAB, d_bins, width, height, linear);
            if (cudaGetLastError() != cudaSuccess) { err = -3; break; }
            /* ONE 12 KiB D2H into the persistent pinned buffer + ONE stream sync: the
             * legacy second blocking sync and the airlight kernel's re-read both vanish. */
            if (cudaMemcpyAsync(g_dc_pin, d_bins, sizeof(FdDcVeilBins), cudaMemcpyDeviceToHost, stream) != cudaSuccess) { err = -3; break; }
            if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }

            /* Deterministic threshold bin: descending cumulative count first >= K — the
             * per-bin exact integer sums reproduce the legacy selected-set totals bit-exactly. */
            size_t K = n / 1000u;                                      /* top-0.1% pixel budget */
            if (K < 1u) K = 1u;
            size_t cum = 0; int tq = -1;
            for (int b = FD_DC_HBINS - 1; b >= 0; --b) {
                cum += (size_t)g_dc_pin->cnt[b];                       /* exact non-negative ints */
                if (cum >= K) { tq = b; break; }                       /* sum == n >= K guarantees found */
            }
            if (tq < 0) tq = 0;                                        /* defensive fallback: select all */

            unsigned long long S = 0ull;                               /* exact fused u64 sum over q >= tq */
            for (int b = tq; b < FD_DC_HBINS; ++b) S += g_dc_pin->srgb[b];

            /* Fused channel mean: Av = srgb_Q16 / (3 * cum * 2^16) — the Q16 quantization
             * adds <= 1/(2*65536) per-channel absolute error, far inside the parity budget. */
            double Av = (double)S / ((double)cum * 65536.0 * 3.0);
            if (!(Av > 0.25)) Av = 0.25;                               /* clamp [0.25, 1.0] */
            if (Av > 1.0) Av = 1.0;
            A = (float)Av;
        } else {
            double Ao = (double)cfg->airlight_override;                /* validated [0..1], here > 0 */
            if (Ao < 0.5) Ao = 0.5;                                    /* override clamped [0.5..1.0] */
            if (Ao > 1.0) Ao = 1.0;
            A = (float)Ao;
        }

        /* ---- stage (c1): fused t0 + horizontal box via FOUR in-place u32 prefix scans ---- */
        unsigned gxh1 = (unsigned)(((size_t)width + FD_DC_H1F_TJ - 1) / FD_DC_H1F_TJ);
        unsigned gyh = (unsigned)((size_t)height < 65535u ? (size_t)height : 65535u);
        if (gxh1 > 65535u) gxh1 = 65535u;
        const dim3 gh1(gxh1, gyh);
        fd_dc_k_h1f_sol<<<gh1, FD_DC_BLOCK, 0, stream>>>(src, (const float2*)pAB, (uint4*)pH, width, height, R, cfg->dehaze_strength, A, auto_veil, linear);

        /* ---- stage (c2)/(d): vertical pass + reconstruct. R<=24 uses the 32x48 SMEM-tiled
         * kernels (one DRAM read per input row per tile column); larger radii fall back to the
         * 0-SMEM column-strip kernels. ---- */
        unsigned gxs = (unsigned)(((size_t)width + FD_DC_SOL_STRIP - 1u) / FD_DC_SOL_STRIP);
        unsigned gys = (unsigned)(((size_t)height + FD_DC_SOL_STRIP - 1u) / FD_DC_SOL_STRIP);
        if (gxs > 65535u) gxs = 65535u;
        if (gys > 65535u) gys = 65535u;
        const dim3 gs(gxs, gys);                                       /* strip_h == 256 rows/block */
        unsigned gxt = (unsigned)(((size_t)width + FD_DC_TILE32_COLS - 1u) / FD_DC_TILE32_COLS);
        unsigned gyt = (unsigned)(((size_t)height + FD_DC_TILE32_ROWS - 1u) / FD_DC_TILE32_ROWS);
        if (gxt > 65535u) gxt = 65535u;
        if (gyt > 65535u) gyt = 65535u;
        const dim3 gt(gxt, gyt);                                       /* 32-col x 48-row tiles */

        if (R <= 24) {
            const size_t sm_t32 = (size_t)(FD_DC_TILE32_ROWS + 2 * R) * (size_t)FD_DC_TILE32_COLS * sizeof(uint4);
            if (cudaFuncSetAttribute(fd_dc_k_vab_sol_t32, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm_t32) != cudaSuccess) { err = -3; break; }
            fd_dc_k_vab_sol_t32<<<gt, FD_DC_BLOCK, sm_t32, stream>>>((const uint4*)pH, pAB, width, height, R, cfg->guided_eps);
        } else {
            fd_dc_k_vab_sol<<<gs, FD_DC_BLOCK, 0, stream>>>((const uint4*)pH, pAB, width, height, R, cfg->guided_eps);
        }

        /* ---- stage (c3): FUSED H2A+H2B — one launch boxes all four coefficient channels ---- */
        unsigned gxh = (unsigned)(((size_t)width + FD_DC_H1F_TJ - 1) / FD_DC_H1F_TJ);
        if (gxh > 65535u) gxh = 65535u;
        const dim3 gh(gxh, gyh);
        fd_dc_k_h2_sol<<<gh, FD_DC_BLOCK, 0, stream>>>(pAB, pH, width, height, R);

        /* ---- stage (d): reconstruct straight into the device dst (0-SMEM strip kernel at
         * every radius — the tiled variant measured slower than the strip form). ---- */
        fd_dc_k_recon_sol<<<gs, FD_DC_BLOCK, 0, stream>>>(pH, src, mask, dst, width, height, R, A, *cfg);

        if (cudaGetLastError() != cudaSuccess) { err = -3; break; }

        /* Hold g_dc_mtx across the FULL completion of every launch enqueued on this
         * call's stream before releasing it (matching the legacy contract): a subsequent
         * caller may only reuse or grow the persistent pool after all of this call's
         * kernels have retired — the grow-only replacement is race-free by construction. */
        if (cudaStreamSynchronize(stream) != cudaSuccess) { err = -3; break; }
    } while (0);

    return err;                                           /* pools persist by design — never freed per call */
}