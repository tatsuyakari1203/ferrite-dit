/* fdit_guided_diff_mask.cu — Wave FD-W17f implementation.
 * ZERO cudaMalloc inside the API: 100% caller workspace, CUDA-Graph safe.
 * All static __global__ kernels live at file scope OUTSIDE any anonymous namespace.
 */
#include "fdit_guided_diff_mask.h"

#include <cmath>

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

    /* ---- workspace plane layout (7 planes): I, p, mean_I, mean_p, mean_II,
     * mean_Ip, tmp. The fused H4/V4/H2/V2 schedule keeps every stage's
     * read/write pointer sets pairwise disjoint across the 7 planes PLUS
     * d_out_mask_hw used as transient scratch: finalize fully overwrites
     * d_out_mask_hw at the end and recomputes the guide L from the base RGB
     * (bit-identical op order to Pass 1), freeing the raw I/p planes for the
     * fused means. Overlap validation above guarantees out never aliases any
     * input or workspace plane. ---- */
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
