/* fdit_guided_diff_mask.cu — Wave FD-W17f implementation.
 * ZERO cudaMalloc inside the API: 100% caller workspace, CUDA-Graph safe.
 * All static __global__ kernels live at file scope OUTSIDE any anonymous namespace.
 */
#include "fdit_guided_diff_mask.h"

#include <cmath>
#include <cstdlib>

namespace {

/* ---- shared scalar helpers (device + host mirrorable) ---- */

constexpr double kGdmMaxPixels = static_cast<double>(INT64_MAX) / 28.0;

__host__ __device__ inline bool gdm_finite(float x) { return !isnan(x) && !isinf(x); }

__host__ __device__ inline float gdm_clamp01(float x) {
    if (isnan(x)) return 0.0f; /* fail-closed: NaN envelope/protect -> 0 */
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

__host__ __device__ inline float gdm_smoothstep(float lo, float hi, float x) {
    float t = (x - lo) / (hi - lo); /* hi > lo enforced by config validation */
    t = gdm_clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

__host__ __device__ inline float gdm_srgb_to_linear(float c) {
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    return powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

/* Ottosson OKLab constants (identical in the FP64 CPU reference test).
 * Inlined literals: host constexpr arrays not visible to device code (nvcc). */
__host__ __device__ inline void gdm_rgb_to_oklab(float r, float g, float b, float& L, float& A, float& B) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float lc = cbrtf(l), mc = cbrtf(m), sc = cbrtf(s);
    L = 0.2104542553f * lc + 0.7936177850f * mc - 0.0040720468f * sc;
    A = 1.9779984951f * lc - 2.4285922050f * mc + 0.4505937099f * sc;
    B = 0.0259040371f * lc + 0.7827717662f * mc - 0.8086757660f * sc;
}

/* L-channel-only variant of gdm_rgb_to_oklab with IDENTICAL arithmetic order:
 * callers that need only OKLab L skip the unused A/B dot products entirely
 * (finalize uses this to avoid redundant cbrt-driven work). */
__host__ __device__ inline float gdm_oklab_L(float r, float g, float b) {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    return 0.2104542553f * cbrtf(l) + 0.7936177850f * cbrtf(m) - 0.0040720468f * cbrtf(s);
}

inline int64_t gdm_grid_blocks(int64_t n) {
    int64_t blocks = (n + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > (1 << 15)) blocks = (1 << 15); /* grid-stride loops cover the rest */
    return blocks;
}

inline bool gdm_ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    const uintptr_t sa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ea = sa + ab;
    const uintptr_t sb = reinterpret_cast<uintptr_t>(b);
    const uintptr_t eb = sb + bb;
    /* Address-space wrap -> conservatively report overlap (fail-closed). */
    if (ea < sa || eb < sb) return true;
    return (sa < eb) && (sb < ea);
}

inline bool gdm_misaligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) != 0u;
}

} /* namespace */

/* ------------------------------------------------------------------ */
/* Kernels — file scope, outside anonymous namespace                    */
/* ------------------------------------------------------------------ */

__global__ static void k_gdm_oklab_diff(const float* __restrict__ base,
                                        const float* __restrict__ edit,
                                        const float* __restrict__ env_opt,
                                        float* __restrict__ i_out,
                                        float* __restrict__ p_out,
                                        const int W, const int H,
                                        const int input_is_linear,
                                        const float de_low, const float de_high) {
    const int64_t total = static_cast<int64_t>(W) * H;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < total;
         t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(t % W);
        const int y = static_cast<int>(t / W);
        (void)x; (void)y; /* position not needed; keep explicit for clarity */
        const float* bp = base + t * 3;
        const float* ep = edit + t * 3;

        float br = bp[0], bg = bp[1], bb = bp[2];
        float er = ep[0], eg = ep[1], eb = ep[2];
        /* fail-closed: finiteness check BEFORE sRGB decode, then clamp [0,1] */
        if (!gdm_finite(br)) br = 0.0f; if (!gdm_finite(bg)) bg = 0.0f; if (!gdm_finite(bb)) bb = 0.0f;
        if (!gdm_finite(er)) er = 0.0f; if (!gdm_finite(eg)) eg = 0.0f; if (!gdm_finite(eb)) eb = 0.0f;
        br = gdm_clamp01(br); bg = gdm_clamp01(bg); bb = gdm_clamp01(bb);
        er = gdm_clamp01(er); eg = gdm_clamp01(eg); eb = gdm_clamp01(eb);
        if (!input_is_linear) {
            br = gdm_srgb_to_linear(br); bg = gdm_srgb_to_linear(bg); bb = gdm_srgb_to_linear(bb);
            er = gdm_srgb_to_linear(er); eg = gdm_srgb_to_linear(eg); eb = gdm_srgb_to_linear(eb);
        }

        float L1, A1, B1, L2, A2, B2;
        gdm_rgb_to_oklab(br, bg, bb, L1, A1, B1);
        gdm_rgb_to_oklab(er, eg, eb, L2, A2, B2);

        const float dL = L1 - L2, dA = A1 - A2, dB = B1 - B2;
        const float delta_e = sqrtf(dL * dL + dA * dA + dB * dB);
        float p = gdm_smoothstep(de_low, de_high, delta_e);
        if (env_opt != nullptr) p *= gdm_clamp01(env_opt[t]);

        i_out[t] = L1;
        p_out[t] = p;
    }
}

/* Edge-stopped dilation passes use pure 2D (x,y) grid indexing (no 64-bit
 * div/mod per pixel); launched as dim3((W+31)/32,(H+7)/8) x dim3(32,8). */
__global__ static void k_gdm_dilate_h(const float* __restrict__ guide,
                                      const float* __restrict__ p_in,
                                      float* __restrict__ p_tmp,
                                      const int W, const int H, const int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    {
        const int64_t t = static_cast<int64_t>(y) * W + x;
        const float cur = guide[t];
        float best = 0.0f; /* p >= 0 everywhere and k=0 gives weight exp(0)=1 */
        for (int k = -r; k <= r; ++k) {
            int xx = x + k;
            if (xx < 0) xx = 0; else if (xx > W - 1) xx = W - 1;
            const int64_t j = static_cast<int64_t>(y) * W + xx;
            const float d = (guide[j] - cur) / 0.08f;
            const float w = __expf(-(d * d));
            best = fmaxf(best, p_in[j] * w);
        }
        p_tmp[t] = best;
    }
}

__global__ static void k_gdm_dilate_v(const float* __restrict__ guide,
                                      const float* __restrict__ hp_in,
                                      float* __restrict__ p_out,
                                      const int W, const int H, const int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    {
        const int64_t t = static_cast<int64_t>(y) * W + x;
        const float cur = guide[t];
        float best = 0.0f;
        for (int k = -r; k <= r; ++k) {
            int yy = y + k;
            if (yy < 0) yy = 0; else if (yy > H - 1) yy = H - 1;
            const int64_t j = static_cast<int64_t>(yy) * W + x;
            const float d = (guide[j] - cur) / 0.08f;
            const float w = __expf(-(d * d));
            best = fmaxf(best, hp_in[j] * w);
        }
        p_out[t] = best; /* in-place into the p plane is safe: reads come from tmp */
    }
}


/* Fused separable box-filter job descriptor: batched launches compute H or V
 * passes for up to four independent jobs concurrently (job axis on the grid).
 * Every fused stage below keeps read/write pointer sets pairwise disjoint, so
 * jobs never share a scratch plane and no races exist. */
struct GdmBoxJob {
    const float* src;
    const float* s2;
    float* dst;
    int mode; /* 0 = src, 1 = src*src, 2 = src*s2 (H pass transform only) */
};

static constexpr int kGdmBoxChunk = 512; /* H-pass row-chunk width */
static constexpr int kGdmVTX = 32;       /* V-pass tile columns (blockDim.x) */
static constexpr int kGdmVTO = 64;       /* V-pass output rows per block tile */

/* Horizontal box pass — batched over jobs via blockIdx.y, 256-thread blocks.
 * Each grid-stride unit handles one row chunk [x_lo, x_hi): stage the clamped
 * halo-extended segment into SMEM applying the mode transform once (mode0 v,
 * mode1 v*v, mode2 v*s2), then EVERY thread sums its own clamped window
 * directly from SMEM in parallel (no serial scan stalls). SMEM footprint is
 * only CHUNK+2r floats (~2.3KB at CHUNK=512, r<=32). Clamped windows with
 * exact per-window counts (interior divisor is exactly 1/(2r+1)) match the
 * FP64 CPU reference op order class; ascending-window order preserved. */
__global__ static void k_gdm_box_h_batch(const GdmBoxJob j0, const GdmBoxJob j1,
                                         const GdmBoxJob j2, const GdmBoxJob j3,
                                         const int njobs,
                                         const int W, const int H, const int r) {
    extern __shared__ float smem[]; /* max staged width = min(W, CHUNK + 2r) floats */
    const int job = blockIdx.y;
    if (job >= njobs) return;
    const GdmBoxJob jb = (job == 0) ? j0 : ((job == 1) ? j1 : ((job == 2) ? j2 : j3));
    const float* __restrict__ s1 = jb.src;
    const float* __restrict__ s2_opt = jb.s2;
    float* __restrict__ dst = jb.dst;
    const int mode = jb.mode;
    constexpr int CHUNK = kGdmBoxChunk;
    const int nchunks = (W + CHUNK - 1) / CHUNK;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    for (int64_t u = blockIdx.x; u < units; u += gridDim.x) {
        const int row = static_cast<int>(u / nchunks);
        const int chunk = static_cast<int>(u - static_cast<int64_t>(row) * nchunks);
        const int x_lo = chunk * CHUNK;
        const int x_hi_out = ((x_lo + CHUNK) < W) ? (x_lo + CHUNK) : W; /* exclusive */
        int col_lo = x_lo - r; if (col_lo < 0) col_lo = 0;
        int col_hi = x_hi_out - 1 + r; if (col_hi > W - 1) col_hi = W - 1;
        const int rw = col_hi - col_lo + 1;
        /* stage transformed segment (row-major coalesced reads) */
        for (int e = threadIdx.x; e < rw; e += blockDim.x) {
            const int64_t gidx = static_cast<int64_t>(row) * W + col_lo + e;
            float v = s1[gidx];
            if (mode == 2) v *= s2_opt[gidx];
            else if (mode == 1) v *= v;
            smem[e] = v;
        }
        __syncthreads();
        /* every thread sums its own clamped window straight from SMEM in
         * parallel (ascending order); exact clamped count divisor */
        for (int e = threadIdx.x; e < x_hi_out - x_lo; e += blockDim.x) {
            const int x = x_lo + e;
            int gs0 = x - r; if (gs0 < 0) gs0 = 0;
            int gs1 = x + r; if (gs1 > W - 1) gs1 = W - 1;
            const int l0 = gs0 - col_lo;
            const int l1 = gs1 - col_lo;
            float sum = 0.0f;
            for (int j = l0; j <= l1; ++j) sum += smem[j];
            dst[static_cast<int64_t>(row) * W + x] = sum / static_cast<float>(gs1 - gs0 + 1);
        }
        __syncthreads(); /* all reads done before the next unit re-stages smem */
    }
}

/* Fused guided-filter H pass: ONE staged load of BOTH source planes (I and p)
 * per row chunk feeds all four horizontal means (mean_I, mean_p, corr_I=I*I,
 * corr_Ip=I*p), with I*I and I*p formed in registers instead of re-reading
 * pI 3x / pp 2x from global. Ascending-window sums and exact clamped-count
 * divisors match the FP64 CPU reference per channel. SMEM: two planes of
 * min(W, CHUNK+2r) floats (~4.6KB at CHUNK=512, r<=32). */
__global__ static void k_gdm_box_h_fused_guided(const float* __restrict__ sA_src, /* I */
                                                const float* __restrict__ sB_src, /* p */
                                                float* __restrict__ dst_mean_I,
                                                float* __restrict__ dst_mean_p,
                                                float* __restrict__ dst_corr_I,
                                                float* __restrict__ dst_corr_Ip,
                                                const int W, const int H, const int r) {
    extern __shared__ float smem[]; /* two planes of MS floats each */
    constexpr int CHUNK = kGdmBoxChunk;
    const int MS = ((W < CHUNK + 2 * r) ? W : CHUNK + 2 * r);
    float* __restrict__ sAg = smem;
    float* __restrict__ sBg = smem + MS;
    const int nchunks = (W + CHUNK - 1) / CHUNK;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    for (int64_t u = blockIdx.x; u < units; u += gridDim.x) {
        const int row = static_cast<int>(u / nchunks);
        const int chunk = static_cast<int>(u - static_cast<int64_t>(row) * nchunks);
        const int x_lo = chunk * CHUNK;
        const int x_hi_out = ((x_lo + CHUNK) < W) ? (x_lo + CHUNK) : W; /* exclusive */
        int col_lo = x_lo - r; if (col_lo < 0) col_lo = 0;
        int col_hi = x_hi_out - 1 + r; if (col_hi > W - 1) col_hi = W - 1;
        const int rw = col_hi - col_lo + 1;
        /* stage BOTH planes once: single global load per element */
        for (int e = threadIdx.x; e < rw; e += blockDim.x) {
            const int64_t gidx = static_cast<int64_t>(row) * W + col_lo + e;
            sAg[e] = sA_src[gidx];
            sBg[e] = sB_src[gidx];
        }
        __syncthreads();
        /* every thread accumulates all four windows from registers in one pass
         * (ascending order per channel); exact clamped count divisor */
        for (int e = threadIdx.x; e < x_hi_out - x_lo; e += blockDim.x) {
            const int x = x_lo + e;
            int gs0 = x - r; if (gs0 < 0) gs0 = 0;
            int gs1 = x + r; if (gs1 > W - 1) gs1 = W - 1;
            const int l0 = gs0 - col_lo;
            const int l1 = gs1 - col_lo;
            float sumI = 0.0f, sumP = 0.0f, sumII = 0.0f, sumIp = 0.0f;
            for (int j = l0; j <= l1; ++j) {
                const float vA = sAg[j];
                const float vB = sBg[j];
                sumI += vA;
                sumP += vB;
                sumII += vA * vA;
                sumIp += vA * vB;
            }
            const int64_t oidx = static_cast<int64_t>(row) * W + x;
            const float cnt = static_cast<float>(gs1 - gs0 + 1);
            dst_mean_I[oidx]  = sumI / cnt;
            dst_mean_p[oidx]  = sumP / cnt;
            dst_corr_I[oidx]  = sumII / cnt;
            dst_corr_Ip[oidx] = sumIp / cnt;
        }
        __syncthreads(); /* all reads done before the next unit re-stages smem */
    }
}

/* Vertical box pass — batched over jobs via blockIdx.z, 256-thread blocks
 * dim3(32,8). Each block tile covers kGdmVTX columns x kGdmVTO output rows:
 * stage the clamped row strip coalesced into SMEM once, then every thread
 * computes kGdmVTO/8 output rows sharing the staged data (parallel per-thread
 * window sums, ascending order, exact clamped-count divisors). Staging
 * amplification is only (TO+2r)/TO <= 2x and all threads stay active. */
__global__ static void k_gdm_box_v_batch(const GdmBoxJob j0, const GdmBoxJob j1,
                                         const GdmBoxJob j2, const GdmBoxJob j3,
                                         const int njobs,
                                         const int W, const int H, const int r) {
    extern __shared__ float smem[]; /* rh_max * (cw_max + 1) floats */
    const int job = blockIdx.z;
    if (job >= njobs) return;
    const GdmBoxJob jb = (job == 0) ? j0 : ((job == 1) ? j1 : ((job == 2) ? j2 : j3));
    const float* __restrict__ src = jb.src;
    float* __restrict__ dst = jb.dst;
    constexpr int TX = kGdmVTX;
    constexpr int TO = kGdmVTO;
    constexpr int TR = 8; /* blockDim.y */
    const int tid = threadIdx.y * TX + threadIdx.x;
    const int txo = static_cast<int>(blockIdx.x) * TX;
    const int tyo = static_cast<int>(blockIdx.y) * TO;
    const int cw_full = ((txo + TX) < W) ? TX : (W - txo); /* real columns in tile */
    int row_lo = tyo - r; if (row_lo < 0) row_lo = 0;
    int row_hi = tyo + TO - 1 + r; if (row_hi > H - 1) row_hi = H - 1;
    const int rh = row_hi - row_lo + 1;
    const int SW = cw_full + 1; /* +1 padding avoids bank conflicts on column walks */
    /* stage strip coalesced along x */
    for (int e = tid; e < rh * cw_full; e += TX * TR) {
        const int rr = e / cw_full;
        const int cc = e - rr * cw_full;
        smem[rr * SW + cc] = src[static_cast<int64_t>(row_lo + rr) * W + txo + cc];
    }
    __syncthreads();
    /* each thread column sums its own clamped vertical windows for TO/TR rows
     * straight from SMEM in parallel (ascending order); exact divisor */
    const int gx_local = threadIdx.x;
    if (txo + gx_local < W) {
        for (int gl = threadIdx.y; gl < TO; gl += TR) {
            const int gy = tyo + gl;
            if (gy >= H) break; /* gl monotonic per thread: later rows also OOB */
            int y0 = gy - r; if (y0 < 0) y0 = 0;
            int y1 = gy + r; if (y1 > H - 1) y1 = H - 1;
            const int yl0 = y0 - row_lo;
            const int yl1 = y1 - row_lo;
            float sum = 0.0f;
            for (int j = yl0; j <= yl1; ++j) sum += smem[j * SW + gx_local];
            dst[static_cast<int64_t>(gy) * W + txo + gx_local] =
                sum / static_cast<float>(y1 - y0 + 1);
        }
    }
}

/* a = cov_Ip / (var_I + eps), b = mean_p - a * mean_I. Writes a into mII and b into mIp. */
__global__ static void k_gdm_coeffs(const float* __restrict__ mean_i,
                                    const float* __restrict__ mean_p,
                                    float* __restrict__ m_ii_io, /* -> a */
                                    float* __restrict__ m_ip_io, /* -> b */
                                    const float guided_eps,
                                    const int64_t n_pixels) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_pixels;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float mi = mean_i[i];
        const float mp = mean_p[i];
        const float var_i = fmaxf(m_ii_io[i] - mi * mi, 0.0f);
        const float cov_ip = m_ip_io[i] - mi * mp;
        const float a = cov_ip / (var_i + guided_eps);
        m_ii_io[i] = a;
        m_ip_io[i] = mp - a * mi;
    }
}

/* Finalize recomputes the guide L directly from the base RGB (bit-identical
 * op sequence to Pass 1's base branch), so the raw-L workspace plane can host
 * the fused mean_I output instead of staying reserved as the guide copy. */
__global__ static void k_gdm_finalize(const float* __restrict__ base_rgb,
                                      const int input_is_linear,
                                      const float* __restrict__ mean_a,
                                      const float* __restrict__ mean_b,
                                      const float* __restrict__ env_opt,
                                      const float* __restrict__ prot_opt,
                                      float* __restrict__ out_mask,
                                      const float protect_thresh,
                                      const float noise_floor,
                                      const int64_t n_pixels) {
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n_pixels;
         t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        /* mirror k_gdm_oklab_diff base path exactly: finiteness -> clamp ->
         * optional sRGB decode -> OKLab L */
        const float* bp = base_rgb + t * 3;
        float br = bp[0], bg = bp[1], bb = bp[2];
        if (!gdm_finite(br)) br = 0.0f; if (!gdm_finite(bg)) bg = 0.0f; if (!gdm_finite(bb)) bb = 0.0f;
        br = gdm_clamp01(br); bg = gdm_clamp01(bg); bb = gdm_clamp01(bb);
        if (!input_is_linear) {
            br = gdm_srgb_to_linear(br); bg = gdm_srgb_to_linear(bg); bb = gdm_srgb_to_linear(bb);
        }
        const float L = gdm_oklab_L(br, bg, bb); /* L-only: no redundant cbrt work */
        float q = gdm_clamp01(mean_a[t] * L + mean_b[t]);
        if (env_opt != nullptr) q *= gdm_clamp01(env_opt[t]);
        if (prot_opt != nullptr) {
            const float p_w = gdm_clamp01(prot_opt[t]);
            if (p_w >= protect_thresh) q = 0.0f; /* fail-closed protect lock */
            else q *= (1.0f - p_w);
        }
        if (q < noise_floor) q = 0.0f; /* fail-closed noise floor */
        out_mask[t] = q;
    }
}

/* ------------------------------------------------------------------ */
/* SoL path kernels (active unless FDIT_GUIDED_DIFF_MASK_LEGACY == "1") */
/* ------------------------------------------------------------------ */

/* Modular quantization scales + tile geometry shared by the SoL kernels and
 * their launchers. Q25 tuples stay in [0, 2^25] so any clamped window of at
 * most 2r+1 <= 65 terms sums below 2^31 (uint32 wrap is exact for window
 * differences); Q28 int64 tuples keep |a|,|b| windows far below 2^63. */
constexpr float kGdmQ25Scale = 33554432.0f;  /* 2^25 */
constexpr float kGdmQ28Scale = 268435456.0f; /* 2^28 */
constexpr int kGdmH4Tile = 256;     /* TJ output columns per horizontal tile */
constexpr int kGdmH4Threads = 160;  /* chunk-2 lanes cover TJ/2 + r slack (<=320 staged) */
constexpr int kGdmStripW = 256;     /* column-strip width for vertical slides */
constexpr int kGdmStripSeg = 512;   /* rows per vertical segment strip */

__device__ static inline uint32_t gdm_uint4_comp(const uint4 v, const int c) {
    return (c == 0) ? v.x : ((c == 1) ? v.y : ((c == 2) ? v.z : v.w));
}

/* In-tile modular prefix Q(i) = sum of staged elements [0..i] for channel c:
 * cross-warp base from warp totals + warp-local exclusive chunk prefix +
 * the raw chunk tuple partials. Modular uint32 wrap is exact because every
 * queried difference fits in uint32. */
__device__ static inline uint32_t gdm_q_prefix_u32(const uint4* __restrict__ q,
                                                   const uint32_t* __restrict__ earr,
                                                   const uint32_t* __restrict__ wsum,
                                                   const int i, const int c, const int nc) {
    const int t = i >> 1;
    uint32_t base = 0u;
    for (int wp = 0; wp < (t >> 5); ++wp) base += wsum[wp * nc + c];
    const uint4 q0 = q[t << 1];
    uint32_t part = gdm_uint4_comp(q0, c);
    if (i & 1) part += gdm_uint4_comp(q[(t << 1) | 1], c);
    return base + earr[t * nc + c] + part;
}

__device__ static inline long long gdm_ll2_comp(const longlong2 v, const int c) {
    return (c == 0) ? v.x : v.y;
}

/* int64 twin of gdm_q_prefix_u32 for the Q28 a/b horizontal stage. */
__device__ static inline long long gdm_q_prefix_i64(const longlong2* __restrict__ q,
                                                    const long long* __restrict__ earr,
                                                    const long long* __restrict__ wsum,
                                                    const int i, const int c, const int nc) {
    const int t = i >> 1;
    long long base = 0;
    for (int wp = 0; wp < (t >> 5); ++wp) base += wsum[wp * nc + c];
    const longlong2 q0 = q[t << 1];
    long long part = gdm_ll2_comp(q0, c);
    if (i & 1) part += gdm_ll2_comp(q[(t << 1) | 1], c);
    return base + earr[t * nc + c] + part;
}

/* SMEM-tiled edge-stopped dilation H pass (SoL): coalesced staging of the
 * guide+p row segment once per block tile; op order identical to the legacy
 * kernel (bit-exact). r <= 12 -> staged width <= 32+2r <= 56 floats/plane. */
__global__ static void k_gdm_dilate_h_sol(const float* __restrict__ guide,
                                          const float* __restrict__ p_in,
                                          float* __restrict__ p_tmp,
                                          const int W, const int H, const int r) {
    constexpr int TX = 32, TY = 8;
    extern __shared__ float smem[]; /* [TY][SW] guide plane then [TY][SW] p plane */
    const int SW = ((TX + 2 * r) < W) ? (TX + 2 * r) : W;
    float* __restrict__ sg = smem;
    float* __restrict__ sp = smem + TY * SW;
    const int x0 = blockIdx.x * TX;
    int col_lo = x0 - r; if (col_lo < 0) col_lo = 0;
    int col_hi = x0 + TX - 1 + r; if (col_hi > W - 1) col_hi = W - 1;
    const int rw = col_hi - col_lo + 1;
    const int tid = threadIdx.y * TX + threadIdx.x;
    const int nty = (H + TY - 1) / TY;
    for (int tyb = blockIdx.y; tyb < nty; tyb += gridDim.y) {
        const int y0 = tyb * TY;
        for (int e = tid; e < TY * rw; e += TX * TY) {
            const int rr = e / rw;
            const int cc = e - rr * rw;
            const int y = y0 + rr;
            if (y < H) {
                const int64_t g = static_cast<int64_t>(y) * W + col_lo + cc;
                sg[rr * SW + cc] = guide[g];
                sp[rr * SW + cc] = p_in[g];
            }
        }
        __syncthreads();
        const int x = x0 + threadIdx.x;
        const int y = y0 + threadIdx.y;
        if (x < W && y < H) {
            const float cur = sg[threadIdx.y * SW + (x - col_lo)];
            float best = 0.0f; /* p >= 0 everywhere and k=0 gives weight exp(0)=1 */
            for (int k = -r; k <= r; ++k) {
                int xx = x + k;
                if (xx < 0) xx = 0; else if (xx > W - 1) xx = W - 1;
                const int jl = threadIdx.y * SW + (xx - col_lo);
                const float d = (sg[jl] - cur) / 0.08f;
                const float w = __expf(-(d * d));
                best = fmaxf(best, sp[jl] * w);
            }
            p_tmp[static_cast<int64_t>(y) * W + x] = best;
        }
        if (tyb + gridDim.y < nty) __syncthreads(); /* SMEM reuse guard */
    }
}

/* SMEM-tiled edge-stopped dilation V pass (SoL): coalesced staging of the
 * guide+hp column strip once per block tile; op order identical to the legacy
 * kernel (bit-exact). Writes pp in place: reads come from the tmp plane. */
__global__ static void k_gdm_dilate_v_sol(const float* __restrict__ guide,
                                          const float* __restrict__ hp_in,
                                          float* __restrict__ p_out,
                                          const int W, const int H, const int r) {
    constexpr int TX = 32, TY = 8;
    extern __shared__ float smem[]; /* [SH][TX] guide plane then [SH][TX] hp plane */
    const int SH = ((TY + 2 * r) < H) ? (TY + 2 * r) : H;
    float* __restrict__ sg = smem;
    float* __restrict__ shp = smem + SH * TX;
    const int x0 = blockIdx.x * TX;
    const int cw = ((x0 + TX) < W) ? TX : (W - x0); /* real columns in tile */
    const int tid = threadIdx.y * TX + threadIdx.x;
    const int nty = (H + TY - 1) / TY;
    for (int tyb = blockIdx.y; tyb < nty; tyb += gridDim.y) {
        const int y0 = tyb * TY;
        int row_lo = y0 - r; if (row_lo < 0) row_lo = 0;
        int row_hi = y0 + TY - 1 + r; if (row_hi > H - 1) row_hi = H - 1;
        const int rh = row_hi - row_lo + 1;
        for (int e = tid; e < rh * cw; e += TX * TY) {
            const int rr = e / cw;
            const int cc = e - rr * cw;
            const int64_t g = static_cast<int64_t>(row_lo + rr) * W + x0 + cc;
            sg[rr * TX + cc] = guide[g];
            shp[rr * TX + cc] = hp_in[g];
        }
        __syncthreads();
        const int x = x0 + threadIdx.x;
        const int y = y0 + threadIdx.y;
        if (x < W && y < H) {
            const float cur = sg[(y - row_lo) * TX + threadIdx.x];
            float best = 0.0f;
            for (int k = -r; k <= r; ++k) {
                int yy = y + k;
                if (yy < 0) yy = 0; else if (yy > H - 1) yy = H - 1;
                const int jl = (yy - row_lo) * TX + threadIdx.x;
                const float d = (sg[jl] - cur) / 0.08f;
                const float w = __expf(-(d * d));
                best = fmaxf(best, shp[jl] * w);
            }
            p_out[static_cast<int64_t>(y) * W + x] = best; /* in-place into pp is safe: reads come from tmp */
        }
        if (tyb + gridDim.y < nty) __syncthreads(); /* SMEM reuse guard */
    }
}

/* SoL horizontal guided-filter stage: ONE single global read of I and p per
 * element, staged as modular uint32 Q25 tuples (I, p, I*I, I*p), then ONE
 * single-pass chunk-2 block warp prefix scan over the TJ=256-wide tile halo
 * strip (e0=2*tid, e1=e0+1; ex = lane ? shfl_up(w,1) : 0). Exact clamped-
 * window means are prefix differences Q(h)-Q(l-1) scaled by pure FP32
 * inv_cnt_q25. Writes planes 2..5. Two syncs per tile in the common case. */
__global__ static void k_gdm_h4_sol(const float* __restrict__ sI,
                                    const float* __restrict__ sP,
                                    float* __restrict__ dst_I,
                                    float* __restrict__ dst_P,
                                    float* __restrict__ dst_II,
                                    float* __restrict__ dst_Ip,
                                    const int W, const int H, const int r, const int SW) {
    constexpr int TJ = kGdmH4Tile;     /* 256 */
    constexpr int NT = kGdmH4Threads;  /* 160 == 5 full warps */
    constexpr int NC = 4;              /* channels: I, p, I*I, I*p */
    extern __shared__ char smem_raw[];
    uint4* __restrict__ q = reinterpret_cast<uint4*>(smem_raw); /* SW staged tuples */
    uint32_t* __restrict__ earr = reinterpret_cast<uint32_t*>(smem_raw + static_cast<size_t>(SW) * 16u);
    uint32_t* __restrict__ wsum = earr + NT * NC;               /* 5 warps * NC warp totals */
    const int nchunks = (W + TJ - 1) / TJ;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int64_t u = blockIdx.x; u < units; u += gridDim.x) {
        const int row = static_cast<int>(u / nchunks);
        const int chunk = static_cast<int>(u - static_cast<int64_t>(row) * nchunks);
        const int x_lo = chunk * TJ;
        const int x_hi_out = ((x_lo + TJ) < W) ? (x_lo + TJ) : W; /* exclusive */
        int col_lo = x_lo - r; if (col_lo < 0) col_lo = 0;
        int col_hi = x_hi_out - 1 + r; if (col_hi > W - 1) col_hi = W - 1;
        const int rw = col_hi - col_lo + 1;   /* <= TJ + 2r <= 320 */
        const int off = x_lo - col_lo;        /* first output staged index */
        const int nout = x_hi_out - x_lo;

        /* stage quantized tuples once (single global read of I and p) */
        for (int e = tid; e < rw; e += NT) {
            const int64_t gidx = static_cast<int64_t>(row) * W + col_lo + e;
            const float vI = sI[gidx];
            const float vP = sP[gidx];
            q[e] = make_uint4(__float2uint_rn(vI * kGdmQ25Scale),
                              __float2uint_rn(vP * kGdmQ25Scale),
                              __float2uint_rn(vI * vI * kGdmQ25Scale),
                              __float2uint_rn(vI * vP * kGdmQ25Scale));
        }
        __syncthreads(); /* sync 1: staging complete */

        /* chunk-2 local sums + warp inclusive scan (modular uint32 wrap) */
        const int e0 = 2 * tid, e1 = e0 + 1;
        uint32_t v0[NC], v1[NC], excl[NC];
        {
            const uint4 a0 = (e0 < rw) ? q[e0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1 = (e1 < rw) ? q[e1] : make_uint4(0u, 0u, 0u, 0u);
            v0[0] = a0.x; v0[1] = a0.y; v0[2] = a0.z; v0[3] = a0.w;
            v1[0] = a1.x; v1[1] = a1.y; v1[2] = a1.z; v1[3] = a1.w;
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            uint32_t w = v0[c] + v1[c]; /* modular chunk sum */
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, w, o);
                if (lane >= o) w += up; /* modular */
            }
            const uint32_t up1 = __shfl_up_sync(0xffffffffu, w, 1); /* hoisted: all lanes converge */
            excl[c] = lane ? up1 : 0u; /* warp-local exclusive */
            if (lane == 31) wsum[warp * NC + c] = w;                 /* warp total */
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) earr[tid * NC + c] = excl[c];
        __syncthreads(); /* sync 2: warp totals + exclusive prefixes visible */

        /* exact clamped-window means from prefix differences (pure FP32 scale) */
        for (int ei = 0; ei < 2; ++ei) {
            const int e = e0 + ei;
            if (e < off || e >= off + nout) continue;
            const int x = col_lo + e;
            int lo_g = x - r; if (lo_g < 0) lo_g = 0;
            int hi_g = x + r; if (hi_g > W - 1) hi_g = W - 1;
            const int l = lo_g - col_lo; /* >= 0 */
            const int h = hi_g - col_lo; /* <= rw-1 */
            const float inv = 1.0f / (static_cast<float>(hi_g - lo_g + 1) * kGdmQ25Scale);
            const int64_t oidx = static_cast<int64_t>(row) * W + x;
            float sums[NC];
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint32_t qh = gdm_q_prefix_u32(q, earr, wsum, h, c, NC);
                const uint32_t ql = (l > 0) ? gdm_q_prefix_u32(q, earr, wsum, l - 1, c, NC) : 0u;
                sums[c] = static_cast<float>(qh - ql); /* modular diff fits exactly */
            }
            dst_I[oidx]  = sums[0] * inv;
            dst_P[oidx]  = sums[1] * inv;
            dst_II[oidx] = sums[2] * inv;
            dst_Ip[oidx] = sums[3] * inv;
        }
        if (u + gridDim.x < units) __syncthreads(); /* SMEM reuse guard on extra laps */
    }
}

/* SoL vertical stage FUSING the V4 box pass and k_gdm_coeffs: 0-SMEM
 * kGdmStripW-wide column strips slide four modular uint32 Q25 clamped-window
 * sums over planes 2..5 (add entering row only if < H, sub leaving row only
 * if >= 0, divide by the exact clamped count), compute a,b in registers and
 * store directly into planes 1 and 6 — ZERO separate coeffs launch. Row
 * segments via gridDim.y keep the strip parallel at 26MP. */
__global__ static void k_gdm_vab_sol(const float* __restrict__ mI,
                                     const float* __restrict__ mP,
                                     const float* __restrict__ mII,
                                     const float* __restrict__ mIp,
                                     float* __restrict__ out_a,
                                     float* __restrict__ out_b,
                                     const int W, const int H, const int r,
                                     const float guided_eps, const int nsegs) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x; /* blockDim.x == kGdmStripW */
    if (x >= W) return;
    for (int seg = blockIdx.y; seg < nsegs; seg += gridDim.y) {
        const int y_lo = seg * kGdmStripSeg;
        int y_hi = y_lo + kGdmStripSeg; if (y_hi > H) y_hi = H;
        uint32_t sI = 0u, sP = 0u, sII = 0u, sIp = 0u;
        {
            int y0 = y_lo - r; if (y0 < 0) y0 = 0;
            int y1 = y_lo + r; if (y1 > H - 1) y1 = H - 1;
            for (int y = y0; y <= y1; ++y) {
                const int64_t t = static_cast<int64_t>(y) * W + x;
                sI  += __float2uint_rn(mI[t]  * kGdmQ25Scale);
                sP  += __float2uint_rn(mP[t]  * kGdmQ25Scale);
                sII += __float2uint_rn(mII[t] * kGdmQ25Scale);
                sIp += __float2uint_rn(mIp[t] * kGdmQ25Scale);
            }
        }
        for (int y = y_lo; y < y_hi; ++y) {
            int y0 = y - r; if (y0 < 0) y0 = 0;
            int y1 = y + r; if (y1 > H - 1) y1 = H - 1;
            const float inv = 1.0f / (static_cast<float>(y1 - y0 + 1) * kGdmQ25Scale);
            const float MI  = static_cast<float>(sI)  * inv;
            const float MP  = static_cast<float>(sP)  * inv;
            const float MII = static_cast<float>(sII) * inv;
            const float MIP = static_cast<float>(sIp) * inv;
            const float var = fmaxf(MII - MI * MI, 0.0f);
            const float cov = MIP - MI * MP;
            const float a = cov / (var + guided_eps);
            const float b = MP - a * MI;
            const int64_t t = static_cast<int64_t>(y) * W + x;
            out_a[t] = a;
            out_b[t] = b;
            if (y + 1 < y_hi) {
                const int ye = y + 1 + r; /* entering row for y+1 */
                if (ye < H) {
                    const int64_t te = static_cast<int64_t>(ye) * W + x;
                    sI  += __float2uint_rn(mI[te]  * kGdmQ25Scale);
                    sP  += __float2uint_rn(mP[te]  * kGdmQ25Scale);
                    sII += __float2uint_rn(mII[te] * kGdmQ25Scale);
                    sIp += __float2uint_rn(mIp[te] * kGdmQ25Scale);
                }
                const int yl = y - r; /* leaving row for y+1 */
                if (yl >= 0) {
                    const int64_t tl = static_cast<int64_t>(yl) * W + x;
                    sI  -= __float2uint_rn(mI[tl]  * kGdmQ25Scale);
                    sP  -= __float2uint_rn(mP[tl]  * kGdmQ25Scale);
                    sII -= __float2uint_rn(mII[tl] * kGdmQ25Scale);
                    sIp -= __float2uint_rn(mIp[tl] * kGdmQ25Scale);
                }
            }
        }
    }
}

/* SoL horizontal apply-coefficients stage: reads planes 1 and 6 (a,b), stages
 * them as modular int64 Q28 tuples, runs ONE single-pass chunk-2 block warp
 * prefix scan over the TJ=256-wide tile halo strip (e0=2*tid, e1=e0+1;
 * ex = lane ? shfl_up(w,1) : 0) and writes the exact clamped-window means
 * H(a),H(b) into planes 2 and 3 with pure FP32 inv_cnt_q28 scaling. */
__global__ static void k_gdm_h2_sol(const float* __restrict__ src_a,
                                    const float* __restrict__ src_b,
                                    float* __restrict__ dst_Ha,
                                    float* __restrict__ dst_Hb,
                                    const int W, const int H, const int r, const int SW) {
    constexpr int TJ = kGdmH4Tile;     /* 256 */
    constexpr int NT = kGdmH4Threads;  /* 160 == 5 full warps */
    constexpr int NC = 2;              /* channels: a, b */
    extern __shared__ char smem_raw[];
    longlong2* __restrict__ q = reinterpret_cast<longlong2*>(smem_raw); /* SW staged tuples */
    long long* __restrict__ earr = reinterpret_cast<long long*>(smem_raw + static_cast<size_t>(SW) * 16u);
    long long* __restrict__ wsum = earr + NT * NC;                      /* 5 warps * NC warp totals */
    const int nchunks = (W + TJ - 1) / TJ;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int64_t u = blockIdx.x; u < units; u += gridDim.x) {
        const int row = static_cast<int>(u / nchunks);
        const int chunk = static_cast<int>(u - static_cast<int64_t>(row) * nchunks);
        const int x_lo = chunk * TJ;
        const int x_hi_out = ((x_lo + TJ) < W) ? (x_lo + TJ) : W; /* exclusive */
        int col_lo = x_lo - r; if (col_lo < 0) col_lo = 0;
        int col_hi = x_hi_out - 1 + r; if (col_hi > W - 1) col_hi = W - 1;
        const int rw = col_hi - col_lo + 1;   /* <= TJ + 2r <= 320 */
        const int off = x_lo - col_lo;        /* first output staged index */
        const int nout = x_hi_out - x_lo;

        /* stage quantized tuples once (single global read of a and b) */
        for (int e = tid; e < rw; e += NT) {
            const int64_t gidx = static_cast<int64_t>(row) * W + col_lo + e;
            q[e] = make_longlong2(__float2ll_rn(src_a[gidx] * kGdmQ28Scale),
                                  __float2ll_rn(src_b[gidx] * kGdmQ28Scale));
        }
        __syncthreads(); /* sync 1: staging complete */

        /* chunk-2 local sums + warp inclusive scan (modular int64 wrap) */
        const int e0 = 2 * tid, e1 = e0 + 1;
        long long v0[NC], v1[NC], excl[NC];
        {
            const longlong2 a0 = (e0 < rw) ? q[e0] : make_longlong2(0, 0);
            const longlong2 a1 = (e1 < rw) ? q[e1] : make_longlong2(0, 0);
            v0[0] = a0.x; v0[1] = a0.y;
            v1[0] = a1.x; v1[1] = a1.y;
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            long long w = v0[c] + v1[c]; /* modular chunk sum */
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const long long up = __shfl_up_sync(0xffffffffu, w, o);
                if (lane >= o) w += up; /* modular */
            }
            const long long up1 = __shfl_up_sync(0xffffffffu, w, 1); /* hoisted: all lanes converge */
            excl[c] = lane ? up1 : 0LL; /* warp-local exclusive */
            if (lane == 31) wsum[warp * NC + c] = w;                  /* warp total */
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) earr[tid * NC + c] = excl[c];
        __syncthreads(); /* sync 2: warp totals + exclusive prefixes visible */

        /* exact clamped-window means from prefix differences (pure FP32 scale) */
        for (int ei = 0; ei < 2; ++ei) {
            const int e = e0 + ei;
            if (e < off || e >= off + nout) continue;
            const int x = col_lo + e;
            int lo_g = x - r; if (lo_g < 0) lo_g = 0;
            int hi_g = x + r; if (hi_g > W - 1) hi_g = W - 1;
            const int l = lo_g - col_lo; /* >= 0 */
            const int h = hi_g - col_lo; /* <= rw-1 */
            const float inv = 1.0f / (static_cast<float>(hi_g - lo_g + 1) * kGdmQ28Scale);
            const int64_t oidx = static_cast<int64_t>(row) * W + x;
            long long sa = gdm_q_prefix_i64(q, earr, wsum, h, 0, NC);
            long long sb = gdm_q_prefix_i64(q, earr, wsum, h, 1, NC);
            if (l > 0) {
                sa -= gdm_q_prefix_i64(q, earr, wsum, l - 1, 0, NC);
                sb -= gdm_q_prefix_i64(q, earr, wsum, l - 1, 1, NC);
            }
            dst_Ha[oidx] = static_cast<float>(sa) * inv;
            dst_Hb[oidx] = static_cast<float>(sb) * inv;
        }
        if (u + gridDim.x < units) __syncthreads(); /* SMEM reuse guard on extra laps */
    }
}

/* SoL finalize FUSING the V2 box pass and k_gdm_finalize: 0-SMEM
 * kGdmStripW-wide column strips slide two modular int64 Q28 clamped-window
 * sums over planes 2 and 3 (H(a),H(b)) with pure FP32 scaling, read the
 * guide L straight from plane 0 (NO base_rgb re-read, NO sRGB/cbrt redo),
 * apply optional envelope/protect/noise-floor fail-closed logic and write
 * d_out_mask_hw. Row segments via gridDim.y keep the strip parallel. */
__global__ static void k_gdm_v2_finalize_sol(const float* __restrict__ Ha,
                                             const float* __restrict__ Hb,
                                             const float* __restrict__ pI,
                                             const float* __restrict__ env_opt,
                                             const float* __restrict__ prot_opt,
                                             float* __restrict__ out_mask,
                                             const float protect_thresh,
                                             const float noise_floor,
                                             const int W, const int H, const int r,
                                             const int nsegs) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x; /* blockDim.x == kGdmStripW */
    if (x >= W) return;
    for (int seg = blockIdx.y; seg < nsegs; seg += gridDim.y) {
        const int y_lo = seg * kGdmStripSeg;
        int y_hi = y_lo + kGdmStripSeg; if (y_hi > H) y_hi = H;
        long long sA = 0, sB = 0;
        {
            int y0 = y_lo - r; if (y0 < 0) y0 = 0;
            int y1 = y_lo + r; if (y1 > H - 1) y1 = H - 1;
            for (int y = y0; y <= y1; ++y) {
                const int64_t t = static_cast<int64_t>(y) * W + x;
                sA += __float2ll_rn(Ha[t] * kGdmQ28Scale);
                sB += __float2ll_rn(Hb[t] * kGdmQ28Scale);
            }
        }
        for (int y = y_lo; y < y_hi; ++y) {
            int y0 = y - r; if (y0 < 0) y0 = 0;
            int y1 = y + r; if (y1 > H - 1) y1 = H - 1;
            const float inv = 1.0f / (static_cast<float>(y1 - y0 + 1) * kGdmQ28Scale);
            const float ma = static_cast<float>(sA) * inv;
            const float mb = static_cast<float>(sB) * inv;
            const int64_t t = static_cast<int64_t>(y) * W + x;
            const float L = pI[t]; /* guide kept alive in plane 0 — no base re-read */
            float q = gdm_clamp01(ma * L + mb);
            if (env_opt != nullptr) q *= gdm_clamp01(env_opt[t]);
            if (prot_opt != nullptr) {
                const float p_w = gdm_clamp01(prot_opt[t]);
                if (p_w >= protect_thresh) q = 0.0f; /* fail-closed protect lock */
                else q *= (1.0f - p_w);
            }
            if (q < noise_floor) q = 0.0f; /* fail-closed noise floor */
            out_mask[t] = q;
            if (y + 1 < y_hi) {
                const int ye = y + 1 + r; /* entering row for y+1 */
                if (ye < H) {
                    const int64_t te = static_cast<int64_t>(ye) * W + x;
                    sA += __float2ll_rn(Ha[te] * kGdmQ28Scale);
                    sB += __float2ll_rn(Hb[te] * kGdmQ28Scale);
                }
                const int yl = y - r; /* leaving row for y+1 */
                if (yl >= 0) {
                    const int64_t tl = static_cast<int64_t>(yl) * W + x;
                    sA -= __float2ll_rn(Ha[tl] * kGdmQ28Scale);
                    sB -= __float2ll_rn(Hb[tl] * kGdmQ28Scale);
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* C ABI exports                                                        */
/* ------------------------------------------------------------------ */

FDIT_API void fdit_guided_diff_mask_default_config(FditGuidedDiffMaskConfig* out_cfg) {
    if (out_cfg == nullptr) return; /* NULL-safe no-op */
    out_cfg->de_low = 0.015f;
    out_cfg->de_high = 0.065f;
    out_cfg->guided_eps = 1e-3f;
    out_cfg->noise_floor = 0.004f;
    out_cfg->protect_thresh = 0.999f;
    out_cfg->guided_radius = 16;
    out_cfg->dilate_radius = 4;
    out_cfg->input_is_linear = 0;
}

FDIT_API size_t fdit_guided_diff_mask_workspace_bytes(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0;
    const int64_t n = static_cast<int64_t>(width) * height;
    if (static_cast<double>(n) > kGdmMaxPixels) return 0; /* INT64_MAX/28 guard */
    const uint64_t bytes = static_cast<uint64_t>(n) * 7u * static_cast<uint64_t>(sizeof(float));
    if (bytes > static_cast<uint64_t>(SIZE_MAX)) return 0;
    return static_cast<size_t>(bytes);
}

namespace {

static int gdm_validate_cfg(const FditGuidedDiffMaskConfig* cfg) {
    if (!gdm_finite(cfg->de_low) || cfg->de_low < 0.0f || cfg->de_low > 0.5f) return -2;
    if (!gdm_finite(cfg->de_high) || cfg->de_high <= cfg->de_low || cfg->de_high > 1.0f) return -2;
    if (!gdm_finite(cfg->guided_eps) || cfg->guided_eps < 1e-6f || cfg->guided_eps > 1.0f) return -2;
    if (!gdm_finite(cfg->noise_floor) || cfg->noise_floor < 0.0f || cfg->noise_floor > 0.25f) return -2;
    if (!gdm_finite(cfg->protect_thresh) || cfg->protect_thresh < 0.5f || cfg->protect_thresh > 1.0f) return -2;
    if (cfg->guided_radius < 1 || cfg->guided_radius > 32) return -2;
    if (cfg->dilate_radius < 0 || cfg->dilate_radius > 12) return -2;
    if (cfg->input_is_linear != 0 && cfg->input_is_linear != 1) return -2;
    return 0;
}

/* Batched fused box launchers: ONE H launch computes all jobs' horizontal
 * means (job axis = blockIdx.y) and ONE V launch computes all jobs' vertical
 * means (job axis = blockIdx.z), each with 256-thread blocks. Callers must
 * guarantee per-stage read/write pointer disjointness across jobs (the fused
 * H4/V4/H2/V2 schedule below does). Tiny adaptive SMEM footprints (~2.3KB H /
 * <=17KB V at r=32) — no SMEM-cap fallback path exists. */
static void gdm_launch_box_h_batch(const GdmBoxJob* jobs, int njobs,
                                   int W, int H, int r, cudaStream_t stream) {
    constexpr int CHUNK = kGdmBoxChunk;
    const int nchunks = (W + CHUNK - 1) / CHUNK;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    const int max_staged = ((W < CHUNK + 2 * r) ? W : CHUNK + 2 * r);
    const size_t smem_h = static_cast<size_t>(max_staged) * sizeof(float);
    int hblocks = static_cast<int>(units < static_cast<int64_t>(1 << 20)
                                       ? units : static_cast<int64_t>(1 << 20));
    if (hblocks < 1) hblocks = 1; /* grid-stride loop covers any excess */
    const GdmBoxJob j0 = jobs[0];
    const GdmBoxJob j1 = (njobs > 1) ? jobs[1] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    const GdmBoxJob j2 = (njobs > 2) ? jobs[2] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    const GdmBoxJob j3 = (njobs > 3) ? jobs[3] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    k_gdm_box_h_batch<<<dim3(static_cast<unsigned>(hblocks),
                             static_cast<unsigned>(njobs)),
                        256, smem_h, stream>>>(j0, j1, j2, j3, njobs, W, H, r);
}

/* Single-load fused guided-filter H launcher (see k_gdm_box_h_fused_guided). */
static void gdm_launch_box_h_fused_guided(const float* sA, const float* sB,
                                          float* dst_mean_I, float* dst_mean_p,
                                          float* dst_corr_I, float* dst_corr_Ip,
                                          int W, int H, int r, cudaStream_t stream) {
    constexpr int CHUNK = kGdmBoxChunk;
    const int nchunks = (W + CHUNK - 1) / CHUNK;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    const int MS = ((W < CHUNK + 2 * r) ? W : CHUNK + 2 * r);
    const size_t smem_h = 2u * static_cast<size_t>(MS) * sizeof(float);
    int hblocks = static_cast<int>(units < static_cast<int64_t>(1 << 20)
                                       ? units : static_cast<int64_t>(1 << 20));
    if (hblocks < 1) hblocks = 1; /* grid-stride loop covers any excess */
    k_gdm_box_h_fused_guided<<<hblocks, 256, smem_h, stream>>>(
        sA, sB, dst_mean_I, dst_mean_p, dst_corr_I, dst_corr_Ip, W, H, r);
}

static void gdm_launch_box_v_batch(const GdmBoxJob* jobs, int njobs,
                                   int W, int H, int r, cudaStream_t stream) {
    constexpr int TX = kGdmVTX;
    constexpr int TO = kGdmVTO;
    const dim3 vgrid(static_cast<unsigned>((W + TX - 1) / TX),
                     static_cast<unsigned>((H + TO - 1) / TO),
                     static_cast<unsigned>(njobs));
    const int rh_max = ((H < TO + 2 * r) ? H : TO + 2 * r);
    const int cw_max = ((W < TX) ? W : TX);
    const size_t smem_v = static_cast<size_t>(rh_max) *
                          static_cast<size_t>(cw_max + 1) * sizeof(float);
    const GdmBoxJob j0 = jobs[0];
    const GdmBoxJob j1 = (njobs > 1) ? jobs[1] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    const GdmBoxJob j2 = (njobs > 2) ? jobs[2] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    const GdmBoxJob j3 = (njobs > 3) ? jobs[3] : GdmBoxJob{nullptr, nullptr, nullptr, 0};
    k_gdm_box_v_batch<<<vgrid, dim3(TX, 8), smem_v, stream>>>(j0, j1, j2, j3, njobs, W, H, r);
}

/* ---- SoL launchers ---- */

static void gdm_launch_dilate_sol(const float* guide, const float* p_in,
                                  float* tmp, float* p_out,
                                  int W, int H, int r, cudaStream_t stream) {
    constexpr int TX = 32, TY = 8;
    const dim3 dgrid(static_cast<unsigned>((W + TX - 1) / TX),
                     static_cast<unsigned>(((H + TY - 1) / TY) < 65535 ? ((H + TY - 1) / TY) : 65535));
    const int SW = ((TX + 2 * r) < W) ? (TX + 2 * r) : W;
    const size_t smem_h = 2u * TY * SW * sizeof(float);
    k_gdm_dilate_h_sol<<<dgrid, dim3(TX, TY), smem_h, stream>>>(guide, p_in, tmp, W, H, r);
    const int SH = ((TY + 2 * r) < H) ? (TY + 2 * r) : H;
    const size_t smem_v = 2u * SH * TX * sizeof(float);
    k_gdm_dilate_v_sol<<<dgrid, dim3(TX, TY), smem_v, stream>>>(guide, tmp, p_out, W, H, r);
}

static void gdm_launch_h4_sol(const float* sI, const float* sP,
                              float* dst_I, float* dst_P, float* dst_II, float* dst_Ip,
                              int W, int H, int r, cudaStream_t stream) {
    constexpr int TJ = kGdmH4Tile;
    constexpr int NT = kGdmH4Threads;
    const int nchunks = (W + TJ - 1) / TJ;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    int blocks = static_cast<int>(units < static_cast<int64_t>(1 << 20)
                                       ? units : static_cast<int64_t>(1 << 20));
    if (blocks < 1) blocks = 1; /* grid-stride loop covers any excess */
    const int SW = ((TJ + 2 * r) < W) ? (TJ + 2 * r) : W;
    const size_t smem = static_cast<size_t>(SW) * 16u + static_cast<size_t>(NT) * 4u * 4u
                      + 5u * 4u * 4u;
    k_gdm_h4_sol<<<blocks, NT, smem, stream>>>(sI, sP, dst_I, dst_P, dst_II, dst_Ip,
                                               W, H, r, SW);
}

static void gdm_launch_vab_sol(const float* mI, const float* mP,
                               const float* mII, const float* mIp,
                               float* out_a, float* out_b,
                               int W, int H, int r, float guided_eps,
                               cudaStream_t stream) {
    const int nsegs = (H + kGdmStripSeg - 1) / kGdmStripSeg;
    dim3 grid(static_cast<unsigned>((W + kGdmStripW - 1) / kGdmStripW),
              static_cast<unsigned>(nsegs < 65535 ? nsegs : 65535));
    k_gdm_vab_sol<<<grid, kGdmStripW, 0, stream>>>(mI, mP, mII, mIp, out_a, out_b,
                                                   W, H, r, guided_eps, nsegs);
}

static void gdm_launch_h2_sol(const float* src_a, const float* src_b,
                              float* dst_Ha, float* dst_Hb,
                              int W, int H, int r, cudaStream_t stream) {
    constexpr int TJ = kGdmH4Tile;
    constexpr int NT = kGdmH4Threads;
    const int nchunks = (W + TJ - 1) / TJ;
    const int64_t units = static_cast<int64_t>(H) * nchunks;
    int blocks = static_cast<int>(units < static_cast<int64_t>(1 << 20)
                                       ? units : static_cast<int64_t>(1 << 20));
    if (blocks < 1) blocks = 1; /* grid-stride loop covers any excess */
    const int SW = ((TJ + 2 * r) < W) ? (TJ + 2 * r) : W;
    const size_t smem = static_cast<size_t>(SW) * 16u + static_cast<size_t>(NT) * 2u * 8u
                      + 5u * 2u * 8u;
    k_gdm_h2_sol<<<blocks, NT, smem, stream>>>(src_a, src_b, dst_Ha, dst_Hb, W, H, r, SW);
}

static void gdm_launch_v2fin_sol(const float* Ha, const float* Hb,
                                 const float* pI,
                                 const float* env_opt, const float* prot_opt,
                                 float* out_mask,
                                 float protect_thresh, float noise_floor,
                                 int W, int H, int r, cudaStream_t stream) {
    const int nsegs = (H + kGdmStripSeg - 1) / kGdmStripSeg;
    dim3 grid(static_cast<unsigned>((W + kGdmStripW - 1) / kGdmStripW),
              static_cast<unsigned>(nsegs < 65535 ? nsegs : 65535));
    k_gdm_v2_finalize_sol<<<grid, kGdmStripW, 0, stream>>>(Ha, Hb, pI, env_opt, prot_opt,
                                                           out_mask, protect_thresh,
                                                           noise_floor, W, H, r, nsegs);
}

/* Verbatim legacy schedule (FD-W17f fused box pipeline): plane layout I/p/
 * mean_I/mean_p/mean_II/mean_Ip/tmp with d_out_mask_hw as transient scratch
 * and finalize recomputing the guide L from base RGB. */
static int gdm_run_legacy(const float* d_base_rgb_hwc, const float* d_edit_rgb_hwc,
                          const float* d_envelope_hw_opt, const float* d_protect_hw_opt,
                          float* d_out_mask_hw, float* d_workspace_f32,
                          const int64_t n, const int width, const int height,
                          const FditGuidedDiffMaskConfig* cfg, cudaStream_t stream) {
    float* pI = d_workspace_f32;        /* raw L -> later mean_I (V4 output) */
    float* pp = pI + n;                 /* raw p -> later mean_p (V4 output) */
    float* pmI = pp + n;                /* h(I)   -> later mean_a (V2 output) */
    float* pmp = pmI + n;               /* h(p)   -> later mean_b (V2 output) */
    float* pmII = pmp + n;              /* h(I*I) -> a (coeffs in-place) */
    float* pmIp = pmII + n;             /* h(I*p) -> b (coeffs in-place) */
    float* ptmp = pmIp + n;             /* h(I*I) scratch / apply-H scratch */

    const int blocks = static_cast<int>(gdm_grid_blocks(n));

    /* Pass 1: OKLab deltaE -> smoothstep -> optional envelope. */
    k_gdm_oklab_diff<<<blocks, 256, 0, stream>>>(d_base_rgb_hwc, d_edit_rgb_hwc,
                                                 d_envelope_hw_opt, pI, pp, width, height,
                                                 cfg->input_is_linear, cfg->de_low, cfg->de_high);

    /* Pass 2: optional separable edge-stopped dilation (pure 2D grid indexing,
     * no per-pixel 64-bit div/mod). */
    if (cfg->dilate_radius > 0) {
        const dim3 dgrid(static_cast<unsigned>((width + 31) / 32),
                         static_cast<unsigned>((height + 7) / 8));
        k_gdm_dilate_h<<<dgrid, dim3(32, 8), 0, stream>>>(pI, pp, ptmp, width, height,
                                                          cfg->dilate_radius);
        k_gdm_dilate_v<<<dgrid, dim3(32, 8), 0, stream>>>(pI, ptmp, pp, width, height,
                                                          cfg->dilate_radius);
    }

    /* Pass 3: separable He Guided Filter on OKLab L — fused into ONE single-
     * load H launch (stages I and p once per chunk; I*I and I*p formed in
     * registers) + ONE V4 launch producing all four means. Read/write sets
     * are pairwise disjoint per stage (out acts as the corr_Ip H scratch; the
     * raw I/p planes host the V4 means because finalize recomputes the guide
     * from base RGB). Replaces 8 sequential launches. */
    {
        gdm_launch_box_h_fused_guided(pI /*I*/, pp /*p*/,
                                      pmI /*mean_I*/, pmp /*mean_p*/,
                                      ptmp /*corr_I*/, d_out_mask_hw /*corr_Ip -> out scratch*/,
                                      width, height, cfg->guided_radius, stream);
        const GdmBoxJob v4_jobs[4] = {
            {pmI,           nullptr, pI,   0}, /* mean_I  -> plane I slot */
            {pmp,           nullptr, pp,   0}, /* mean_p  -> plane p slot */
            {ptmp,          nullptr, pmII, 0}, /* corr_I mean             */
            {d_out_mask_hw, nullptr, pmIp, 0}, /* corr_Ip mean            */
        };
        gdm_launch_box_v_batch(v4_jobs, 4, width, height,
                               cfg->guided_radius, stream);
    }

    k_gdm_coeffs<<<blocks, 256, 0, stream>>>(pI /*mean_I*/, pp /*mean_p*/,
                                             pmII /*corr_I -> a*/, pmIp /*corr_Ip -> b*/,
                                             cfg->guided_eps, n);

    /* Apply filter coefficients — fused into ONE H2 launch (H(a), H(b)) + ONE
     * V2 launch (mean_a -> pmI slot, mean_b -> pmp slot); disjoint read/write
     * sets per stage. Replaces 4 sequential launches. */
    {
        const GdmBoxJob h2_jobs[2] = {
            {pmII, nullptr, ptmp,          0}, /* H(a) */
            {pmIp, nullptr, d_out_mask_hw, 0}, /* H(b) -> out scratch */
        };
        gdm_launch_box_h_batch(h2_jobs, 2, width, height,
                               cfg->guided_radius, stream);
        const GdmBoxJob v2_jobs[2] = {
            {ptmp,          nullptr, pmI, 0}, /* mean_a */
            {d_out_mask_hw, nullptr, pmp, 0}, /* mean_b */
        };
        gdm_launch_box_v_batch(v2_jobs, 2, width, height,
                               cfg->guided_radius, stream);
    }

    /* Pass 4: finalize with fail-closed protect lock & noise floor. Guide L is
     * recomputed from the base RGB (bit-identical to Pass 1's base branch). */
    k_gdm_finalize<<<blocks, 256, 0, stream>>>(d_base_rgb_hwc, cfg->input_is_linear,
                                               pmI /*mean_a*/, pmp /*mean_b*/,
                                               d_envelope_hw_opt, d_protect_hw_opt,
                                               d_out_mask_hw,
                                               cfg->protect_thresh, cfg->noise_floor, n);

    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;
}

/* SoL schedule: exact 7 caller workspace planes (pI=0 kept ALIVE as the guide
 * L through finalize — no base_rgb re-read, no sRGB/cbrt redo; pp=1 later
 * hosts a; p2..p5 host the four horizontal means then H(a)/H(b); p6 hosts the
 * dilation scratch then b). ZERO extra VRAM, ZERO cudaMalloc, CUDA-Graph safe,
 * d_out_mask_hw NEVER used as scratch. Per-stage read/write sets are pairwise
 * disjoint: dilate{0,1}->6 / dilate{0,6}->1 / h4{0,1}->2..5 / vab{2..5}->1,6 /
 * h2{1,6}->2,3 / v2fin{0,2,3}->out. */
static int gdm_run_sol(const float* d_base_rgb_hwc, const float* d_edit_rgb_hwc,
                       const float* d_envelope_hw_opt, const float* d_protect_hw_opt,
                       float* d_out_mask_hw, float* d_workspace_f32,
                       const int64_t n, const int width, const int height,
                       const FditGuidedDiffMaskConfig* cfg, cudaStream_t stream) {
    float* pI = d_workspace_f32;         /* OKLab L — ALIVE through finalize */
    float* pp = pI + n;                  /* raw p -> later a (vab output) */
    float* pH_a = pp + n;                /* H(a) final / transient mean_I */
    float* pH_b = pH_a + n;              /* H(b) final / transient mean_p */
    float* pII = pH_b + n;               /* mean_II */
    float* pIp = pII + n;                /* mean_Ip */
    float* ptmp = pIp + n;               /* dilation scratch -> later b (vab output) */

    const int blocks = static_cast<int>(gdm_grid_blocks(n));

    /* Pass 1: OKLab deltaE -> smoothstep -> optional envelope (shared kernel;
     * plane 0 keeps the guide L alive for finalize). */
    k_gdm_oklab_diff<<<blocks, 256, 0, stream>>>(d_base_rgb_hwc, d_edit_rgb_hwc,
                                                 d_envelope_hw_opt, pI, pp, width, height,
                                                 cfg->input_is_linear, cfg->de_low, cfg->de_high);

    /* Pass 2: optional SMEM-tiled edge-stopped dilation (bit-exact vs legacy;
     * tmp plane hosts the H-pass output, V pass writes pp in place). */
    if (cfg->dilate_radius > 0) {
        gdm_launch_dilate_sol(pI /*guide*/, pp /*p_in*/, ptmp /*tmp*/, pp /*p_out in-place*/,
                              width, height, cfg->dilate_radius, stream);
    }

    /* Pass 3a: ONE single-load chunk-2 prefix-scan H stage producing all four
     * horizontal means into planes 2..5. */
    gdm_launch_h4_sol(pI /*I*/, pp /*p*/, pH_a /*mean_I*/, pH_b /*mean_p*/,
                      pII /*mean_II*/, pIp /*mean_Ip*/,
                      width, height, cfg->guided_radius, stream);

    /* Pass 3b: fused V4 box + coeffs — slides Q25 sums over planes 2..5 and
     * stores a,b directly into planes 1 and 6 (ZERO separate coeffs launch). */
    gdm_launch_vab_sol(pH_a, pH_b, pII, pIp, pp /*a*/, ptmp /*b*/,
                       width, height, cfg->guided_radius, cfg->guided_eps, stream);

    /* Pass 4a: ONE single-load chunk-2 int64 Q28 prefix-scan H stage writing
     * clamped-window means H(a),H(b) into planes 2 and 3. */
    gdm_launch_h2_sol(pp /*a*/, ptmp /*b*/, pH_a /*H(a)*/, pH_b /*H(b)*/,
                      width, height, cfg->guided_radius, stream);

    /* Pass 4b: fused V2 box + finalize — slides int64 Q28 sums over planes
     * 2 and 3, reads the guide L from plane 0 (no base_rgb re-read) and
     * writes d_out_mask_hw with fail-closed protect lock & noise floor. */
    gdm_launch_v2fin_sol(pH_a /*H(a)*/, pH_b /*H(b)*/, pI /*guide L*/,
                         d_envelope_hw_opt, d_protect_hw_opt, d_out_mask_hw,
                         cfg->protect_thresh, cfg->noise_floor,
                         width, height, cfg->guided_radius, stream);

    if (cudaGetLastError() != cudaSuccess) return -3;
    return 0;
}

} /* namespace */

FDIT_API int32_t fdit_guided_diff_mask_f32(const float* d_base_rgb_hwc,
                                           const float* d_edit_rgb_hwc,
                                           const float* d_envelope_hw_opt,
                                           const float* d_protect_hw_opt,
                                           float* d_out_mask_hw,
                                           float* d_workspace_f32,
                                           size_t workspace_bytes,
                                           int32_t width,
                                           int32_t height,
                                           const FditGuidedDiffMaskConfig* cfg,
                                           cudaStream_t stream) {
    /* ---- -1: required pointers ---- */
    if (d_base_rgb_hwc == nullptr || d_edit_rgb_hwc == nullptr || d_out_mask_hw == nullptr ||
        cfg == nullptr) {
        return -1;
    }

    /* ---- -2: dimensions & overflow ---- */
    if (width <= 0 || height <= 0) return -2;
    const int64_t n = static_cast<int64_t>(width) * height;
    if (static_cast<double>(n) > kGdmMaxPixels) return -2;

    /* ---- -2: config finiteness & ranges ---- */
    if (gdm_validate_cfg(cfg) != 0) return -2;

    /* ---- -2: misaligned device pointers ---- */
    if (gdm_misaligned(d_base_rgb_hwc) || gdm_misaligned(d_edit_rgb_hwc) ||
        gdm_misaligned(d_out_mask_hw) || gdm_misaligned(d_workspace_f32) ||
        (d_envelope_hw_opt != nullptr && gdm_misaligned(d_envelope_hw_opt)) ||
        (d_protect_hw_opt != nullptr && gdm_misaligned(d_protect_hw_opt))) {
        return -2;
    }

    /* ---- -2: workspace presence & size ---- */
    const size_t required = fdit_guided_diff_mask_workspace_bytes(width, height);
    if (d_workspace_f32 == nullptr || workspace_bytes < required) return -2;

    /* ---- -2: output must not overlap any input or the workspace ---- */
    const size_t rgb_bytes = static_cast<size_t>(n) * 3u * sizeof(float);
    const size_t plane_bytes = static_cast<size_t>(n) * sizeof(float);
    if (gdm_ranges_overlap(d_out_mask_hw, plane_bytes, d_base_rgb_hwc, rgb_bytes) ||
        gdm_ranges_overlap(d_out_mask_hw, plane_bytes, d_edit_rgb_hwc, rgb_bytes) ||
        (d_envelope_hw_opt != nullptr &&
         gdm_ranges_overlap(d_out_mask_hw, plane_bytes, d_envelope_hw_opt, plane_bytes)) ||
        (d_protect_hw_opt != nullptr &&
         gdm_ranges_overlap(d_out_mask_hw, plane_bytes, d_protect_hw_opt, plane_bytes)) ||
        gdm_ranges_overlap(d_out_mask_hw, plane_bytes, d_workspace_f32, required)) {
        return -2;
    }

    /* ---- -2: workspace must not overlap any input plane either ---- */
    if (gdm_ranges_overlap(d_workspace_f32, required, d_base_rgb_hwc, rgb_bytes) ||
        gdm_ranges_overlap(d_workspace_f32, required, d_edit_rgb_hwc, rgb_bytes) ||
        (d_envelope_hw_opt != nullptr &&
         gdm_ranges_overlap(d_workspace_f32, required, d_envelope_hw_opt, plane_bytes)) ||
        (d_protect_hw_opt != nullptr &&
         gdm_ranges_overlap(d_workspace_f32, required, d_protect_hw_opt, plane_bytes))) {
        return -2;
    }

    /* ---- runtime toggle: FDIT_GUIDED_DIFF_MASK_LEGACY == "1" runs the
     * verbatim legacy path on EVERY call (never cached); anything else (or
     * unset) takes the SoL default path. ---- */
    const char* legacy_env = std::getenv("FDIT_GUIDED_DIFF_MASK_LEGACY");
    const bool legacy = (legacy_env != nullptr && legacy_env[0] == '1');
    return legacy
        ? gdm_run_legacy(d_base_rgb_hwc, d_edit_rgb_hwc, d_envelope_hw_opt,
                         d_protect_hw_opt, d_out_mask_hw, d_workspace_f32, n,
                         width, height, cfg, stream)
        : gdm_run_sol(d_base_rgb_hwc, d_edit_rgb_hwc, d_envelope_hw_opt,
                      d_protect_hw_opt, d_out_mask_hw, d_workspace_f32, n,
                      width, height, cfg, stream);
}
