// fdit_vision3_grain.cu -- Wave FD-W16c (FM-39): Pure-CUDA Zero-Workspace Fused
// Kodak Vision3 DLT Silver-Halide Clumped Film Grain Kernel.
// Invariants: 0 B workspace, ZERO cudaMalloc/cudaMemcpy/cudaMemcpyToSymbol,
// CUDA-Graph safe (all state passed by value), static __global__ at file scope.
#include "../include/fdit_vision3_grain.h"

#include <cuda_runtime.h>
#include <math.h>
#include <cmath>
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int kTILE = 16;
constexpr int kRMAX = 20;                    // max Gaussian half-width
constexpr int kSPAN = kTILE + 2 * kRMAX;     // 56
constexpr int kLUMA_PAIR = 3;                // hash pair index for luma-referenced shared grain field

struct Vision3Params {
    int monochrome;
    int input_is_linear;
    int r1[3];                               // fine-blur half-width per channel
    int r2[3];                               // clump-blur half-width per channel
    float w1[3][kRMAX + 1];                  // symmetric normalized half-weights (fine)
    float w2[3][kRMAX + 1];                  // symmetric normalized half-weights (clump)
    float inv_std[3];                        // analytical std normalizer per channel
    int rY1;                                 // luma-reference fine half-width
    int rY2;                                 // luma-reference clump half-width
    float wY1[kRMAX + 1];                    // luma-reference symmetric normalized half-weights (fine)
    float wY2[kRMAX + 1];                    // luma-reference symmetric normalized half-weights (clump)
    float inv_std_Y;                         // luma-reference analytical std normalizer
    float a_y;                               // luma share of grain energy
    float a_c;                               // chroma share of grain energy
    float inv_peak;                          // H&D Beta envelope peak normalizer
    float env_l0;
    float env_alpha;
    float env_beta;
    float eff_amount;                        // amount * strength
    float grain_amp;                         // grain signal amplitude scale
    float op_norm;                           // opacity/100 clamped [0,1]
    float roughness;                         // fine/clump blend
    int seed;
    int tile_x0;
    int tile_y0;
    int eff_full_w;                          // reflect-clamp bound width  (>= width)
    int eff_full_h;                          // reflect-clamp bound height (>= height)
};

static bool vision3_finite_cfg(const FditVision3GrainConfig* c) {
    return std::isfinite(c->amount) && std::isfinite(c->strength) &&
           std::isfinite(c->size_px) && std::isfinite(c->roughness) &&
           std::isfinite(c->chroma_ratio) && std::isfinite(c->mtf_sigma_px) &&
           std::isfinite(c->env_l0) && std::isfinite(c->env_alpha) &&
           std::isfinite(c->env_beta) && std::isfinite(c->opacity) &&
           std::isfinite(c->size_scale_rgb[0]) && std::isfinite(c->size_scale_rgb[1]) &&
           std::isfinite(c->size_scale_rgb[2]);
}

static bool vision3_ranges_ok(const FditVision3GrainConfig* c) {
    if (!(c->amount >= 0.0f) || !(c->strength >= 0.0f)) return false;   // NaN-safe lower bounds
    if (!(c->size_px >= 0.5f) || !(c->size_px <= 5.0f)) return false;
    if (!(c->roughness >= 0.0f) || !(c->roughness <= 1.0f)) return false;
    if (!(c->chroma_ratio >= 0.0f) || !(c->chroma_ratio <= 1.0f)) return false;
    for (int i = 0; i < 3; ++i) {
        if (!(c->size_scale_rgb[i] >= 0.3f) || !(c->size_scale_rgb[i] <= 3.0f)) return false;
    }
    if (!(c->mtf_sigma_px >= 0.0f) || !(c->mtf_sigma_px <= 3.0f)) return false;
    if (!(c->env_l0 >= 0.15f) || !(c->env_l0 <= 0.85f)) return false;
    if (!(c->env_alpha >= 0.25f) || !(c->env_beta >= 0.25f)) return false;
    if (!(c->opacity >= 0.0f) || !(c->opacity <= 100.0f)) return false;
    if (c->monochrome != 0 && c->monochrome != 1) return false;
    if (c->input_is_linear != 0 && c->input_is_linear != 1) return false;
    return true;
}

inline float vision3_clamp01_host(float x) {
    return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
}

inline bool vision3_ptr_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline bool vision3_ranges_overlap(uintptr_t a, uintptr_t b, size_t la, size_t lb) {
    uintptr_t a_end = a + la;
    uintptr_t b_end = b + lb;
    return (a < b_end) && (b < a_end);
}

static void vision3_build_weights(double sig, int& out_r, float (&w)[kRMAX + 1]) {
    for (int i = 0; i <= kRMAX; ++i) w[i] = 0.0f;
    if (sig < 0.25) { out_r = 0; w[0] = 1.0f; return; }
    int r = (int)ceil(3.0 * sig);
    if (r < 1) r = 1;
    if (r > kRMAX) r = kRMAX;
    out_r = r;
    double sum = 0.0;
    for (int i = 0; i <= r; ++i) {
        double wi = exp(-0.5 * (double)i * (double)i / (sig * sig));
        w[i] = (float)wi;
        sum += (i == 0) ? wi : 2.0 * wi; // target: w[0] + 2*sum_{i=1..r} w[i] == 1.0
    }
    double inv = 1.0 / sum;
    for (int i = 0; i <= r; ++i) w[i] = (float)((double)w[i] * inv);
}

static Vision3Params vision3_precompute(const FditVision3GrainConfig* cfg, int width, int height) {
    Vision3Params p{};
    p.monochrome = cfg->monochrome;
    p.input_is_linear = cfg->input_is_linear;
    p.seed = cfg->seed;
    p.tile_x0 = cfg->tile_x0;
    p.tile_y0 = cfg->tile_y0;
    p.eff_full_w = (cfg->full_w > 0) ? cfg->full_w : width;
    p.eff_full_h = (cfg->full_h > 0) ? cfg->full_h : height;
    p.eff_amount = cfg->amount * cfg->strength;
    p.grain_amp = p.eff_amount * 0.16f; // Vision3 spec amplitude scale
    p.op_norm = vision3_clamp01_host(cfg->opacity * 0.01f);
    p.env_l0 = cfg->env_l0;
    p.env_alpha = cfg->env_alpha;
    p.env_beta = cfg->env_beta;
    p.roughness = cfg->roughness;

    const double size_px = cfg->size_px;
    const double mtf = cfg->mtf_sigma_px;
    const double rough = cfg->roughness;

    for (int c = 0; c < 3; ++c) {
        double sc = p.monochrome ? 1.0 : (double)cfg->size_scale_rgb[c];
        double a = 0.55 * size_px * sc;
        double b = 1.45 * size_px * sc;
        double sig1 = sqrt(a * a + mtf * mtf);
        double sig2 = sqrt(b * b + mtf * mtf);

        int r1, r2;
        vision3_build_weights(sig1, r1, p.w1[c]);
        vision3_build_weights(sig2, r2, p.w2[c]);
        p.r1[c] = r1;
        p.r2[c] = r2;

        // Analytical std normalizer using WEIGHTS (not k*k).
        double n2 = 0.0, n1 = 0.0, dot12 = 0.0;
        for (int k = -r2; k <= r2; ++k) {
            int ak = (k < 0) ? -k : k;
            double w2v = p.w2[c][ak];
            n2 += w2v * w2v;
            if (ak <= r1) {
                double w1v = p.w1[c][ak];
                n1 += w1v * w1v;
                dot12 += w1v * w2v;
            }
        }
        double omr = 1.0 - rough;
        double var = omr * omr * n2 * n2 + rough * rough * n1 * n1 +
                     2.0 * omr * rough * dot12 * dot12;
        double s = sqrt(var);
        if (s < 1e-6) s = 1e-6;
        p.inv_std[c] = (float)(1.0 / s);
    }

    // Luma-reference shared grain field weights (scale-independent by definition).
    {
        double a = 0.55 * size_px;
        double b = 1.45 * size_px;
        double sig1 = sqrt(a * a + mtf * mtf);
        double sig2 = sqrt(b * b + mtf * mtf);
        int r1y, r2y;
        vision3_build_weights(sig1, r1y, p.wY1);
        vision3_build_weights(sig2, r2y, p.wY2);
        p.rY1 = r1y;
        p.rY2 = r2y;
        double n2 = 0.0, n1 = 0.0, dot12 = 0.0;
        for (int k = -r2y; k <= r2y; ++k) {
            int ak = (k < 0) ? -k : k;
            double w2v = p.wY2[ak];
            n2 += w2v * w2v;
            if (ak <= r1y) {
                double w1v = p.wY1[ak];
                n1 += w1v * w1v;
                dot12 += w1v * w2v;
            }
        }
        double omr = 1.0 - rough;
        double var = omr * omr * n2 * n2 + rough * rough * n1 * n1 +
                     2.0 * omr * rough * dot12 * dot12;
        double s = sqrt(var);
        if (s < 1e-6) s = 1e-6;
        p.inv_std_Y = (float)(1.0 / s);
    }

    // Luma/chroma grain shares.
    float cr = cfg->chroma_ratio;
    if (p.monochrome || cr <= 1e-5f) {
        p.a_y = 1.0f; p.a_c = 0.0f;
    } else {
        double ocr = (double)(1.0f - cr);
        double mn = 1.0 / sqrt(ocr * ocr + (double)cr * (double)cr);
        p.a_y = (float)(ocr * mn);
        p.a_c = (float)((double)cr * mn);
    }

    // H&D Beta envelope peak normalizer.
    double l0 = cfg->env_l0, al = cfg->env_alpha, be = cfg->env_beta;
    double l_peak = al / (al + be);
    double peak = pow(l_peak / l0, al) * pow((1.0 - l_peak) / (1.0 - l0), be);
    if (peak < 1e-6) peak = 1e-6;
    p.inv_peak = (float)(1.0 / peak);

    return p;
}

// ---------------------------------------------------------------------------
// Device helpers. Launchable __global__ kernels live OUTSIDE this namespace at
// file scope (required for CUDA Graph-safe static kernel symbols).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int vision3_reflect(int v, int n) {
    if (n <= 1) return 0;
    int period = 2 * (n - 1);
    int m = v % period;
    if (m < 0) m += period;
    if (m >= n) m = period - m;
    return m;
}

__device__ __forceinline__ float vision3_hash_normal(int gx, int gy, uint32_t seed_u, int pair_idx) {
    uint32_t s_raw = ((uint32_t)seed_u * 747796405u + (uint32_t)pair_idx * 1597334677u) & 0x7FFFFFFFu;
    uint32_t h1 = (uint32_t)gx * 374761393u + (uint32_t)gy * 668265263u + s_raw;
    h1 = (h1 ^ (uint32_t)((int32_t)h1 >> 13)) * 1274126177u;
    h1 = (h1 ^ (uint32_t)((int32_t)h1 >> 16)) & 0x7FFFFFFFu;
    uint32_t s_raw2 = (s_raw ^ 0x45D9F3Bu) & 0x7FFFFFFFu;
    uint32_t h2 = (uint32_t)gx * 1103515245u + (uint32_t)gy * 1664525u + s_raw2;
    h2 = (h2 ^ (uint32_t)((int32_t)h2 >> 13)) * 1274126177u;
    h2 = (h2 ^ (uint32_t)((int32_t)h2 >> 16)) & 0x7FFFFFFFu;
    const float inv_max = 1.0f / 2147483648.0f;
    float u1 = fmaxf(((float)h1 + 0.5f) * inv_max, 1e-7f);
    float r = sqrtf(-2.0f * logf(u1));
    float th = ((float)h2 + 0.5f) * inv_max * 6.28318530717958647692f;
    return r * __cosf(th); // Box-Muller cosine branch (sinf reserved for the sine branch)
}

__device__ __forceinline__ float vision3_clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ float vision3_srgb_to_lin(float c) {
    if (c <= 0.04045f) return c / 12.92f;
    return powf((c + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float vision3_lin_to_srgb(float l) {
    if (l <= 0.0031308f) return l * 12.92f;
    return 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
}

__device__ __forceinline__ float vision3_smoothstep(float e0, float e1, float x) {
    float t = vision3_clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float vision3_soft_light(float b, float s) {
    // W3C Soft Light: darkening branch for s <= 0.5, highlight-lift branch above.
    if (s <= 0.5f) {
        return b - (1.0f - 2.0f * s) * b * (1.0f - b);
    }
    float d = sqrtf(fmaxf(b, 0.0f));
    return b + (2.0f * s - 1.0f) * (d - b);
}

// Separable blur pipeline for one grain field: fill halo noise -> horizontal
// blur -> vertical blur + roughness blend. Returns the normalized clump value.
static __device__ float vision3_clump_pipeline(int tile_x0, int tile_y0, int eff_full_w, int eff_full_h,
                                        float roughness, uint32_t seed_u,
                                        int r_fine, int r_clump,
                                        const float* w_fine, const float* w_clump, float inv_std,
                                        int pair_idx,
                                        float* sRaw, float* sH1, float* sH2,
                                        int tx, int ty, int tid, int bx, int by) {
    const int span = kTILE + 2 * r_clump; // <= kSPAN

    // --- Fill raw coordinate-invariant Box-Muller noise with halo ---
    for (int e = tid; e < span * span; e += kTILE * kTILE) {
        const int ry = e / span;
        const int rx = e - ry * span;
        int gx_abs = tile_x0 + bx * kTILE + rx - r_clump;
        int gy_abs = tile_y0 + by * kTILE + ry - r_clump;
        gx_abs = vision3_reflect(gx_abs, eff_full_w);
        gy_abs = vision3_reflect(gy_abs, eff_full_h);
        sRaw[ry * kSPAN + rx] = vision3_hash_normal(gx_abs, gy_abs, seed_u, pair_idx);
    }
    __syncthreads();

    // --- Horizontal blur (both scales), all halo rows ---
    for (int e = tid; e < span * kTILE; e += kTILE * kTILE) {
        const int ry = e / kTILE;
        const int cx = e - ry * kTILE; // tile column 0..15
        float v1 = 0.0f, v2 = 0.0f;
        for (int k = -r_clump; k <= r_clump; ++k) {
            v2 += w_clump[(k < 0) ? -k : k] * sRaw[ry * kSPAN + cx + k + r_clump];
        }
        for (int k = -r_fine; k <= r_fine; ++k) {
            v1 += w_fine[(k < 0) ? -k : k] * sRaw[ry * kSPAN + cx + k + r_clump];
        }
        sH1[ry * (kTILE + 1) + cx] = v1;
        sH2[ry * (kTILE + 1) + cx] = v2;
    }
    __syncthreads();

    // --- Vertical blur + roughness blend -> clump value for this pixel ---
    float v1 = 0.0f, v2 = 0.0f;
    for (int k = -r_clump; k <= r_clump; ++k) {
        v2 += w_clump[(k < 0) ? -k : k] * sH2[(ty + k + r_clump) * (kTILE + 1) + tx];
    }
    for (int k = -r_fine; k <= r_fine; ++k) {
        v1 += w_fine[(k < 0) ? -k : k] * sH1[(ty + k + r_clump) * (kTILE + 1) + tx];
    }
    __syncthreads(); // safe before the next pipeline pass reuses shared memory
    return ((1.0f - roughness) * v2 + roughness * v1) * inv_std;
}

} // namespace

// ---------------------------------------------------------------------------
// Launchable kernels: static __global__ at file scope, OUTSIDE anonymous namespace.
// ---------------------------------------------------------------------------
static __global__ void fdit_vision3_identity_copy_kernel(const uint32_t* __restrict__ src,
                                                         uint32_t* __restrict__ dst,
                                                         int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

static __global__ void fdit_vision3_fill_half_kernel(float* __restrict__ g, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) g[i] = 0.5f;
}

static __global__ void fdit_vision3_grain_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 float* __restrict__ gray50,
                                                 const float* __restrict__ mask,
                                                 int width, int height,
                                                 Vision3Params p) {
    __shared__ float sRaw[kSPAN][kSPAN];
    __shared__ float sH1[kSPAN][kTILE + 1];
    __shared__ float sH2[kSPAN][kTILE + 1];

    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * kTILE + tx;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const uint32_t seed_u = (uint32_t)p.seed;

    // Luma-referenced shared grain field (scale-independent weights); scalars only.
    float n_y = vision3_clump_pipeline(p.tile_x0, p.tile_y0, p.eff_full_w, p.eff_full_h,
                                       p.roughness, seed_u, p.rY1, p.rY2, p.wY1, p.wY2, p.inv_std_Y,
                                       kLUMA_PAIR, &sRaw[0][0], &sH1[0][0], &sH2[0][0], tx, ty, tid, bx, by);

    // Per-channel chroma grain fields as scalars (no [3] local arrays -> no sm_80 stack spill).
    float n_r = 0.0f, n_g = 0.0f, n_b = 0.0f;
    if (!p.monochrome) {
        n_r = vision3_clump_pipeline(p.tile_x0, p.tile_y0, p.eff_full_w, p.eff_full_h,
                                     p.roughness, seed_u, p.r1[0], p.r2[0], p.w1[0], p.w2[0], p.inv_std[0],
                                     0, &sRaw[0][0], &sH1[0][0], &sH2[0][0], tx, ty, tid, bx, by);
        n_g = vision3_clump_pipeline(p.tile_x0, p.tile_y0, p.eff_full_w, p.eff_full_h,
                                     p.roughness, seed_u, p.r1[1], p.r2[1], p.w1[1], p.w2[1], p.inv_std[1],
                                     1, &sRaw[0][0], &sH1[0][0], &sH2[0][0], tx, ty, tid, bx, by);
        n_b = vision3_clump_pipeline(p.tile_x0, p.tile_y0, p.eff_full_w, p.eff_full_h,
                                     p.roughness, seed_u, p.r1[2], p.r2[2], p.w1[2], p.w2[2], p.inv_std[2],
                                     2, &sRaw[0][0], &sH1[0][0], &sH2[0][0], tx, ty, tid, bx, by);
    }

    // --- Pixel shading AFTER all blur passes close ---
    const int px = bx * kTILE + tx;
    const int py = by * kTILE + ty;
    if (px >= width || py >= height) return;

    const int64_t base = ((int64_t)py * width + px) * 3;

    float v_r = src[base + 0]; if (!isfinite(v_r)) v_r = 0.0f; // sanitize non-finite src to 0
    float v_g = src[base + 1]; if (!isfinite(v_g)) v_g = 0.0f;
    float v_b = src[base + 2]; if (!isfinite(v_b)) v_b = 0.0f;

    float trc_r, trc_g, trc_b, lin_r, lin_g, lin_b;
    if (p.input_is_linear) {
        lin_r = v_r; trc_r = vision3_lin_to_srgb(vision3_clamp01(v_r));
        lin_g = v_g; trc_g = vision3_lin_to_srgb(vision3_clamp01(v_g));
        lin_b = v_b; trc_b = vision3_lin_to_srgb(vision3_clamp01(v_b));
    } else {
        trc_r = vision3_clamp01(v_r); lin_r = vision3_srgb_to_lin(trc_r);
        trc_g = vision3_clamp01(v_g); lin_g = vision3_srgb_to_lin(trc_g);
        trc_b = vision3_clamp01(v_b); lin_b = vision3_srgb_to_lin(trc_b);
    }

    float luma_lin = vision3_clamp01(0.2126f * lin_r + 0.7152f * lin_g + 0.0722f * lin_b);
    float Lc = vision3_clamp01(vision3_lin_to_srgb(luma_lin));

    // H&D Beta envelope: smoothstep rolloffs x peak-normalized Beta shape; exact 0 at endpoints.
    float env = 0.0f;
    if (Lc > 0.015f && Lc < 0.985f) {
        float lo = vision3_smoothstep(0.015f, 0.085f, Lc);
        float hi = vision3_smoothstep(0.985f, 0.87f, Lc);
        float l0 = p.env_l0;
        float shape = powf(Lc / l0, p.env_alpha) * powf((1.0f - Lc) / (1.0f - l0), p.env_beta);
        env = vision3_clamp01(lo * hi * shape * p.inv_peak); // clamp luminance envelope to [0,1]
    }

    if (mask != nullptr) {
        float m = mask[(int64_t)py * width + px];
        if (!isfinite(m)) m = 0.0f;
        env *= vision3_clamp01(m);
    }

    for (int ch = 0; ch < 3; ++ch) {
        float b_trc = (ch == 0) ? trc_r : ((ch == 1) ? trc_g : trc_b);
        float nc_field = (ch == 0) ? n_r : ((ch == 1) ? n_g : n_b);
        // Wire a_y/a_c shares: monochrome -> pure luma field; color -> normalized luma+chroma mix.
        float nc = p.monochrome ? n_y : (p.a_y * n_y + p.a_c * nc_field);
        float g50 = vision3_clamp01(nc * env * p.grain_amp + 0.5f);
        if (gray50 != nullptr) gray50[base + ch] = g50;

        float blended = vision3_soft_light(b_trc, g50);
        // Incremental form keeps s==0.5 (env==0) bit-exactly identity for any opacity.
        float out_trc = vision3_clamp01(b_trc + (blended - b_trc) * p.op_norm);
        dst[base + ch] = p.input_is_linear ? vision3_srgb_to_lin(out_trc) : out_trc;
    }
}

// ---------------------------------------------------------------------------
// C ABI exports
// ---------------------------------------------------------------------------
FDIT_API void fdit_vision3_grain_default_config(FditVision3GrainConfig* out_cfg) {
    if (out_cfg == nullptr) return; // NULL-safe no-op
    FditVision3GrainConfig d{};
    d.amount = 0.40f;
    d.strength = 1.0f;
    d.size_px = 1.65f;
    d.roughness = 0.45f;
    d.chroma_ratio = 0.35f;
    d.size_scale_rgb[0] = 0.84f;
    d.size_scale_rgb[1] = 1.00f;
    d.size_scale_rgb[2] = 1.32f;
    d.mtf_sigma_px = 0.42f;
    d.env_l0 = 0.48f;
    d.env_alpha = 1.60f;
    d.env_beta = 1.73f;
    d.opacity = 26.0f;
    d.monochrome = 0;
    d.seed = 5219;
    d.tile_y0 = 0;
    d.tile_x0 = 0;
    d.full_h = 0;
    d.full_w = 0;
    d.input_is_linear = 0;
    *out_cfg = d;
}

FDIT_API int32_t fdit_vision3_grain_rgb_f32(
    const float* d_src_rgb_hwc, float* d_dst_rgb_hwc, float* d_gray50_rgb_hwc_opt,
    const float* d_mask_hw_opt, int32_t width, int32_t height,
    const FditVision3GrainConfig* cfg, cudaStream_t stream) {
    // --- NULL guards -> -1 ---
    if (d_src_rgb_hwc == nullptr || d_dst_rgb_hwc == nullptr || cfg == nullptr) return -1;

    // --- Dimension / overflow guards -> -2 ---
    if (width <= 0 || height <= 0) return -2;
    const int64_t npix = (int64_t)width * (int64_t)height;
    if (npix > (INT64_MAX / 12)) return -2;

    // --- Config finiteness / range guards -> -2 ---
    if (!vision3_finite_cfg(cfg)) return -2;
    if (!vision3_ranges_ok(cfg)) return -2;
    if (!std::isfinite(cfg->amount * cfg->strength)) return -2; // eff_amount overflow guard
    if (cfg->tile_y0 < 0 || cfg->tile_x0 < 0) return -2;
    if (cfg->full_h < 0 || cfg->full_w < 0) return -2;
    if (cfg->full_h > 0 && ((int64_t)cfg->tile_y0 + height > (int64_t)cfg->full_h)) return -2;
    if (cfg->full_w > 0 && ((int64_t)cfg->tile_x0 + width > (int64_t)cfg->full_w)) return -2;

    // --- Alignment guards -> -2 ---
    if (!vision3_ptr_aligned(d_src_rgb_hwc)) return -2;
    if (!vision3_ptr_aligned(d_dst_rgb_hwc)) return -2;
    if (d_gray50_rgb_hwc_opt != nullptr && !vision3_ptr_aligned(d_gray50_rgb_hwc_opt)) return -2;
    if (d_mask_hw_opt != nullptr && !vision3_ptr_aligned(d_mask_hw_opt)) return -2;

    // --- Overlap guards -> -2 ---
    const size_t rgb_bytes = (size_t)npix * 3u * sizeof(float);
    const size_t mask_bytes = (size_t)npix * sizeof(float);
    const uintptr_t src_a = reinterpret_cast<uintptr_t>(d_src_rgb_hwc);
    const uintptr_t dst_a = reinterpret_cast<uintptr_t>(d_dst_rgb_hwc);
    if (src_a != dst_a && vision3_ranges_overlap(src_a, dst_a, rgb_bytes, rgb_bytes)) return -2;
    const uintptr_t g_a = (d_gray50_rgb_hwc_opt != nullptr)
                              ? reinterpret_cast<uintptr_t>(d_gray50_rgb_hwc_opt) : 0u;
    if (d_gray50_rgb_hwc_opt != nullptr) {
        if (vision3_ranges_overlap(g_a, src_a, rgb_bytes, rgb_bytes) ||
            vision3_ranges_overlap(g_a, dst_a, rgb_bytes, rgb_bytes)) return -2;
    }
    if (d_mask_hw_opt != nullptr) {
        const uintptr_t m_a = reinterpret_cast<uintptr_t>(d_mask_hw_opt);
        if (vision3_ranges_overlap(m_a, src_a, mask_bytes, rgb_bytes) ||
            vision3_ranges_overlap(m_a, dst_a, mask_bytes, rgb_bytes)) return -2;
        // gray50 vs mask overlap -> -2
        if (d_gray50_rgb_hwc_opt != nullptr &&
            vision3_ranges_overlap(m_a, g_a, mask_bytes, rgb_bytes)) return -2;
    }

    // --- Identity fast-path: bitwise copy + exact 0.5 gray50 ---
    if (cfg->amount * cfg->strength <= 1e-7f) {
        const int64_t n_u32 = npix * 3;
        int64_t bc = (n_u32 + 255) / 256;
        if (bc > 65535) bc = 65535;
        if (bc < 1) bc = 1;
        fdit_vision3_identity_copy_kernel<<<(int)bc, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(d_src_rgb_hwc),
            reinterpret_cast<uint32_t*>(d_dst_rgb_hwc), n_u32);
        if (d_gray50_rgb_hwc_opt != nullptr) {
            fdit_vision3_fill_half_kernel<<<(int)bc, 256, 0, stream>>>(d_gray50_rgb_hwc_opt, n_u32);
        }
        if (cudaGetLastError() != cudaSuccess) return -3; // launch failure -> -3
        return 0;
    }

    // --- Main fused path: zero workspace, params by value (CUDA-Graph safe) ---
    Vision3Params p = vision3_precompute(cfg, width, height);

    dim3 block(kTILE, kTILE);
    dim3 grid((unsigned)((width + kTILE - 1) / kTILE), (unsigned)((height + kTILE - 1) / kTILE));
    fdit_vision3_grain_kernel<<<grid, block, 0, stream>>>(
        d_src_rgb_hwc, d_dst_rgb_hwc, d_gray50_rgb_hwc_opt, d_mask_hw_opt, width, height, p);

    if (cudaGetLastError() != cudaSuccess) return -3; // launch failure -> -3
    return 0;
}
