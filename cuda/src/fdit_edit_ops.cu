/*
 * Ferrite-DiT Phase E1 / E1-v2 — Native C++/CUDA Photographic Outpaint, Inpaint ROI,
 * Distance-Ramped / Harmonic Pad & 5-Stage Seamless Optical Composer.
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra -Werror), sm_80/86/89/120.
 * Zero GNU builtins, zero atomicAdd, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
 */
#include "fdit_edit_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

/* ===================================================================================================================
 * Wave FD-W31p — Speed-of-Light (SoL) optimization layer.
 *
 * Every SoL helper / kernel below lives at FILE SCOPE with internal (`static`) linkage so the object file keeps
 * EXACTLY the same 94 external `T` symbols (12 FDIT_API exports + 41 legacy __global__ entries + 41 legacy
 * __device_stub__ shims). The legacy anonymous-namespace kernels stay byte-for-byte untouched and remain the
 * reference path selected by fdit_edit_ops_use_legacy().
 * =========================================================================================== */

/* Dynamic per-call toggle: FDIT_EDIT_OPS_LEGACY=1 -> legacy kernels, anything else -> SoL kernels.
 * Deliberately NOT cached so tests can flip the mode in-process between calls. */
static inline bool fdit_edit_ops_use_legacy() {
    const char* v = std::getenv("FDIT_EDIT_OPS_LEGACY");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

/* Forward declaration so run_mg_vcycles (anonymous namespace, defined earlier) can dispatch to the SoL RB-GS sweep. */
template <int kColor>
static __global__ void edit_mg_rbgs_sol_kernel(
    float* __restrict__ v, const float* __restrict__ rhs, const float* __restrict__ omega,
    const float* __restrict__ gam_h2, int32_t w, int32_t h, float sor_w);

namespace {

constexpr int32_t kMaxImgDim     = 32768;
constexpr int32_t kMaxPyrLevels  = 8;
constexpr int32_t kMgLevels      = 4;
constexpr int32_t kMaxDpBand     = 64;
constexpr int32_t kRedBlocks     = 128;
constexpr int32_t kHistBins      = 32;
constexpr float   kHistMaxHh1    = 0.08f;
constexpr size_t  kAlign256      = 256u;
constexpr float   kFp16Max       = 65504.0f;
constexpr float   kPi            = 3.14159265358979323846f;
constexpr uint32_t kNoSeed       = 0xFFFFFFFFu;

static inline size_t align256(size_t n) {
    return (n + (kAlign256 - 1u)) & ~(kAlign256 - 1u);
}

static inline bool is_aligned(const void* p, size_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1u)) == 0u;
}

static inline bool ptr_ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const std::uintptr_t pa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t pb = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t ea = (pa <= UINTPTR_MAX - ab) ? (pa + ab) : UINTPTR_MAX;
    const std::uintptr_t eb = (pb <= UINTPTR_MAX - bb) ? (pb + bb) : UINTPTR_MAX;
    return (pa < eb) && (pb < ea);
}

static inline bool safe_mul_size(size_t a, size_t b, size_t& out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

static inline uint16_t host_f32_to_f16_bits(float v) {
    if (!std::isfinite(v)) v = 0.0f;
    if (v > kFp16Max) v = kFp16Max;
    if (v < -kFp16Max) v = -kFp16Max;
    const __half_raw hr = static_cast<__half_raw>(__float2half_rn(v));
    return hr.x;
}

static inline float host_f16_bits_to_f32(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    const float v = __half2float(__half(hr));
    if (std::isnan(v)) return 0.0f;
    if (v > kFp16Max) return kFp16Max;
    if (v < -kFp16Max) return -kFp16Max;
    return v;
}

static inline int32_t resolve_pyr_levels(int32_t w, int32_t h, int32_t req) {
    const int32_t md = (w < h) ? w : h;
    int32_t max_l = 1;
    int32_t s = md;
    while (s >= 8 && max_l < kMaxPyrLevels) {
        s = (s + 1) >> 1;
        ++max_l;
    }
    if (req <= 0) {
        int32_t auto_l = 5;
        if (md >= 1536) auto_l = 6;
        if (md >= 3072) auto_l = 7;
        return (auto_l < max_l) ? auto_l : max_l;
    }
    if (req < 1) return 1;
    return (req < max_l) ? req : max_l;
}

/* RAII device buffer guaranteeing 0 B VRAM leak on any early exit or exception. */
struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    cudaError_t alloc(size_t n) {
        reset();
        if (n == 0u) return cudaErrorInvalidValue;
        cudaError_t e = cudaMalloc(&ptr, n);
        if (e == cudaSuccess) bytes = n;
        else (void)cudaGetLastError();
        return e;
    }
    void reset() {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

/* Declared AFTER DevBuf so destruction order drains stream BEFORE cudaFree! */
struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = false;
    void disarm() { armed = false; }
    ~StreamSyncGuard() {
        if (armed) (void)cudaStreamSynchronize(stream);
    }
};

struct PyrPlan {
    int32_t L = 0;
    int32_t lw[kMaxPyrLevels] = {};
    int32_t lh[kMaxPyrLevels] = {};
    size_t off_gb[kMaxPyrLevels] = {};   /* [H, W, 3] F32 Gaussian base (or MG v_l) */
    size_t off_ge[kMaxPyrLevels] = {};   /* [H, W, 3] F32 Gaussian edit (or MG rhs_l) */
    size_t off_gm[kMaxPyrLevels] = {};   /* [H, W]    F32 Gaussian mask (or MG omega_l) */
    size_t off_tmp_rgb[2] = {};          /* [H, W, 3] F32 separable blur / recon ping-pong */
    size_t off_tmp_m = 0;                /* [H, W]    F32 separable mask blur temp */
    size_t total_bytes = 0;
};

static bool build_pyr_plan(int32_t w, int32_t h, int32_t req_levels, PyrPlan& p) {
    if (w <= 0 || h <= 0 || w > kMaxImgDim || h > kMaxImgDim) return false;
    p = PyrPlan{};
    p.L = resolve_pyr_levels(w, h, req_levels);
    size_t cur = 0;
    auto push = [&](size_t nb, size_t& out_off) -> bool {
        if (nb > SIZE_MAX - kAlign256 || cur > SIZE_MAX - align256(nb)) return false;
        out_off = cur;
        cur += align256(nb);
        return true;
    };
    int32_t cw = w, ch = h;
    for (int32_t l = 0; l < p.L; ++l) {
        p.lw[l] = cw;
        p.lh[l] = ch;
        const size_t px = static_cast<size_t>(cw) * static_cast<size_t>(ch);
        if (!push(px * 3u * sizeof(float), p.off_gb[l])) return false;
        if (!push(px * 3u * sizeof(float), p.off_ge[l])) return false;
        if (!push(px * sizeof(float),      p.off_gm[l])) return false;
        cw = (cw + 1) >> 1;
        ch = (ch + 1) >> 1;
    }
    const size_t px0 = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (!push(px0 * 3u * sizeof(float), p.off_tmp_rgb[0])) return false;
    if (!push(px0 * 3u * sizeof(float), p.off_tmp_rgb[1])) return false;
    if (!push(px0 * sizeof(float),      p.off_tmp_m))      return false;
    p.total_bytes = cur;
    return true;
}

/* Unified scratch layout for the 5-stage seamless optical composer. */
struct ComposePlan {
    int32_t w = 0, h = 0;
    int32_t cw8 = 0, ch8 = 0;      /* 1/8-res coarse Oklab moment grid */
    int32_t max_side = 0;
    int32_t mg_L = 0;
    PyrPlan pyr;                   /* Reused for Mode A pyramid AND Mode B MG v/rhs/omega! */
    size_t off_base_lin = 0;       /* [H, W, 3] F32 linear base */
    size_t off_edit_lin = 0;       /* [H, W, 3] F32 linear edit (Stage-1 color matched in-place) */
    size_t off_seed_a   = 0;       /* [H, W]    U32 JFA ping-pong A (final nearest bdry!) */
    size_t off_seed_b   = 0;       /* [H, W]    U32 JFA ping-pong B */
    size_t off_dist     = 0;       /* [H, W]    F32 signed dist: >0 inside {mask>0}, <=0 outside */
    size_t off_sd       = 0;       /* [H, W]    F32 signed dist from optimal seam M* */
    size_t off_gam[kMgLevels] = {};/* [lh, lw]  F32 per-level Poisson screening gamma */
    size_t off_cmom_a   = 0;       /* [10, ch8, cw8] F32 coarse Oklab moment grid A */
    size_t off_cmom_b   = 0;       /* [10, ch8, cw8] F32 coarse Oklab moment grid B */
    size_t off_red      = 0;       /* [kRedBlocks, 16] F32 partial stats */
    size_t off_hist_red = 0;       /* [kRedBlocks, 2 * kHistBins] U32 HH1 histograms */
    size_t off_stats    = 0;       /* [64] F32 global Stage-1/2/4 control block (device) */
    size_t off_dp_cost  = 0;       /* [max_side, kMaxDpBand] F32 DP cost ribbon */
    size_t off_dp_back  = 0;       /* [max_side, kMaxDpBand] U8  DP backpointers */
    size_t off_seam_raw = 0;       /* [max_side] F32 scratch raw seam */
    size_t off_seam[4]  = {};      /* [max_side] F32 smoothed seam L, R, T, B */
    size_t total_bytes  = 0;
};

static inline bool valid_explicit_pads(
    int32_t w, int32_t h, int32_t pl, int32_t pr, int32_t pt, int32_t pb)
{
    if (w <= 0 || h <= 0) return false;
    if (pl >= w || pr >= w || pt >= h || pb >= h) return false;
    if (pl >= 0 && pr >= 0 &&
        static_cast<int64_t>(pl) + static_cast<int64_t>(pr) >= static_cast<int64_t>(w)) return false;
    if (pt >= 0 && pb >= 0 &&
        static_cast<int64_t>(pt) + static_cast<int64_t>(pb) >= static_cast<int64_t>(h)) return false;
    return true;
}

static inline void sanitize_compose_cfg(const FditEditComposeConfig* in_cfg, FditEditComposeConfig& c) {
    fdit_edit_compose_default_config(&c);
    if (!in_cfg) return;
    c = *in_cfg;
    if (c.blend_mode != FDIT_EDIT_BLEND_POISSON) c.blend_mode = FDIT_EDIT_BLEND_MULTIBAND;
    c.input_is_srgb      = (c.input_is_srgb != 0) ? 1 : 0;
    c.enable_color_match = (c.enable_color_match != 0) ? 1 : 0;
    c.color_ring_px      = std::max(8, std::min(96, c.color_ring_px > 0 ? c.color_ring_px : 32));
    c.color_decay_px     = (std::isfinite(c.color_decay_px) && c.color_decay_px > 0.0f) ? c.color_decay_px : 0.0f;
    c.color_gain_min     = (std::isfinite(c.color_gain_min) && c.color_gain_min > 0.1f)
                               ? std::min(c.color_gain_min, 1.0f) : 0.70f;
    c.color_gain_max     = (std::isfinite(c.color_gain_max) && c.color_gain_max >= c.color_gain_min)
                               ? std::min(c.color_gain_max, 4.0f) : std::max(1.45f, c.color_gain_min);
    c.enable_dp_seam     = (c.enable_dp_seam != 0) ? 1 : 0;
    c.seam_band_px       = std::max(0, std::min(kMaxDpBand, c.seam_band_px));
    c.seam_grad_weight   = (std::isfinite(c.seam_grad_weight) && c.seam_grad_weight >= 0.0f)
                               ? std::min(c.seam_grad_weight, 32.0f) : 2.0f;
    c.hf_feather_px      = (std::isfinite(c.hf_feather_px) && c.hf_feather_px >= 1.0f)
                               ? std::min(c.hf_feather_px, 64.0f) : 6.0f;
    c.mf_feather_px      = (std::isfinite(c.mf_feather_px) && c.mf_feather_px >= c.hf_feather_px)
                               ? std::min(c.mf_feather_px, 128.0f) : std::max(18.0f, c.hf_feather_px);
    c.lf_feather_px      = (std::isfinite(c.lf_feather_px) && c.lf_feather_px >= c.mf_feather_px)
                               ? std::min(c.lf_feather_px, 256.0f) : std::max(64.0f, c.mf_feather_px);
    c.poisson_gamma_max  = (std::isfinite(c.poisson_gamma_max) && c.poisson_gamma_max >= 0.0f)
                               ? std::min(c.poisson_gamma_max, 1.0f) : 0.015f;
    c.poisson_vcycles    = std::max(1, std::min(4, c.poisson_vcycles > 0 ? c.poisson_vcycles : 2));
    c.poisson_mixed_grad = (c.poisson_mixed_grad != 0) ? 1 : 0;
    c.enable_grain_match = (c.enable_grain_match != 0) ? 1 : 0;
    c.grain_flat_grad_thr = (std::isfinite(c.grain_flat_grad_thr) && c.grain_flat_grad_thr > 1e-4f)
                                ? std::min(c.grain_flat_grad_thr, 0.5f) : 0.025f;
}

static bool build_compose_plan(int32_t w, int32_t h, const FditEditComposeConfig* in_cfg, ComposePlan& cp) {
    if (w <= 0 || h <= 0 || w > kMaxImgDim || h > kMaxImgDim) return false;
    FditEditComposeConfig cfg;
    sanitize_compose_cfg(in_cfg, cfg);
    cp = ComposePlan{};
    cp.w = w;
    cp.h = h;
    cp.cw8 = std::max(1, (w + 7) >> 3);
    cp.ch8 = std::max(1, (h + 7) >> 3);
    cp.max_side = std::max(w, h);

    if (!build_pyr_plan(w, h, cfg.num_levels, cp.pyr)) return false;
    cp.mg_L = std::min(kMgLevels, cp.pyr.L);

    size_t cur = cp.pyr.total_bytes;
    auto push = [&](size_t nb, size_t& out_off) -> bool {
        if (nb > SIZE_MAX - kAlign256 || cur > SIZE_MAX - align256(nb)) return false;
        out_off = cur;
        cur += align256(nb);
        return true;
    };
    const size_t px0 = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t cpx = static_cast<size_t>(cp.cw8) * static_cast<size_t>(cp.ch8);
    const size_t ms  = static_cast<size_t>(cp.max_side);

    if (!push(px0 * 3u * sizeof(float), cp.off_base_lin)) return false;
    if (!push(px0 * 3u * sizeof(float), cp.off_edit_lin)) return false;
    if (!push(px0 * sizeof(uint32_t),   cp.off_seed_a))   return false;
    if (!push(px0 * sizeof(uint32_t),   cp.off_seed_b))   return false;
    if (!push(px0 * sizeof(float),      cp.off_dist))     return false;
    if (!push(px0 * sizeof(float),      cp.off_sd))       return false;
    for (int32_t l = 0; l < cp.mg_L; ++l) {
        const size_t lpx = static_cast<size_t>(cp.pyr.lw[l]) * static_cast<size_t>(cp.pyr.lh[l]);
        if (!push(lpx * sizeof(float), cp.off_gam[l])) return false;
    }
    if (!push(cpx * 10u * sizeof(float), cp.off_cmom_a)) return false;
    if (!push(cpx * 10u * sizeof(float), cp.off_cmom_b)) return false;
    if (!push(static_cast<size_t>(kRedBlocks) * 16u * sizeof(float), cp.off_red)) return false;
    if (!push(static_cast<size_t>(kRedBlocks) * static_cast<size_t>(2 * kHistBins) * sizeof(uint32_t),
              cp.off_hist_red)) return false;
    if (!push(64u * sizeof(float), cp.off_stats)) return false;
    if (!push(ms * static_cast<size_t>(kMaxDpBand) * sizeof(float),   cp.off_dp_cost))  return false;
    if (!push(ms * static_cast<size_t>(kMaxDpBand) * sizeof(uint8_t), cp.off_dp_back))  return false;
    if (!push(ms * sizeof(float), cp.off_seam_raw)) return false;
    for (int s = 0; s < 4; ++s) {
        if (!push(ms * sizeof(float), cp.off_seam[s])) return false;
    }
    cp.total_bytes = cur;
    return true;
}

/* ---- Device helpers (reflect-101, NaN/Inf safe, __half_raw zero -Wclass-memaccess) ---- */

static __device__ __forceinline__ int32_t reflect101(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    const int32_t p = 2 * (n - 1);
    int32_t r = i % p;
    if (r < 0) r += p;
    return (r < n) ? r : (p - r);
}

static __device__ __forceinline__ float clamp_f16_safe(float x, float fallback = 0.0f) {
    if (isnan(x)) return fallback;
    if (x > kFp16Max) return kFp16Max;
    if (x < -kFp16Max) return -kFp16Max;
    return x;
}

static __device__ __forceinline__ float clamp01_safe(float x) {
    if (!isfinite(x)) return 0.0f;
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

static __device__ __forceinline__ float smoothstep01(float t) {
    const float c = fminf(fmaxf(t, 0.0f), 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

static __device__ __forceinline__ float raised_cos01(float t) {
    const float c = fminf(fmaxf(t, 0.0f), 1.0f);
    return 0.5f * (1.0f - __cosf(kPi * c));
}

static __device__ __forceinline__ float load_f16_safe(const uint16_t* p, float fallback = 0.0f) {
    __half_raw hr;
    hr.x = *p;
    return clamp_f16_safe(__half2float(__half(hr)), fallback);
}

static __device__ __forceinline__ uint16_t store_f16_bits(float x) {
    const __half_raw hr = static_cast<__half_raw>(__float2half_rn(clamp_f16_safe(x, 0.0f)));
    return hr.x;
}

static __device__ __forceinline__ uint16_t store_bf16_bits(float x) {
    const float v = isfinite(x) ? x : 0.0f;
    const __nv_bfloat16_raw br = static_cast<__nv_bfloat16_raw>(__float2bfloat16_rn(v));
    return br.x;
}

static __host__ __device__ __forceinline__ float srgb_to_lin_scalar(float c) {
    if (c <= 0.0f) return c;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    if (c <= 1.0f) return powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
    return c; /* Preserve linear HDR > 1.0 */
}

static __host__ __device__ __forceinline__ float lin_to_srgb_scalar(float c) {
    if (c <= 0.0f) return c;
    if (c <= 0.0031308f) return c * 12.92f;
    if (c <= 1.0f) return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
    return c;
}

/* Exact Bjorn Ottosson linear sRGB <-> Oklab */
static __host__ __device__ __forceinline__ void lin_rgb_to_oklab(
    float r, float g, float b, float& L, float& a, float& ob)
{
    const float l = fmaxf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f);
    const float m = fmaxf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f);
    const float s = fmaxf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f);
    const float l_ = cbrtf(l);
    const float m_ = cbrtf(m);
    const float s_ = cbrtf(s);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    a  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    ob = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ __forceinline__ void oklab_to_lin_rgb(
    float L, float a, float ob, float& r, float& g, float& b)
{
    const float l_ = fmaxf(L + 0.3963377774f * a + 0.2158037573f * ob, 0.0f);
    const float m_ = fmaxf(L - 0.1055613458f * a - 0.0638541728f * ob, 0.0f);
    const float s_ = fmaxf(L - 0.0894841775f * a - 1.2914855480f * ob, 0.0f);
    const float l = l_ * l_ * l_;
    const float m = m_ * m_ * m_;
    const float s = s_ * s_ * s_;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static __device__ __forceinline__ uint32_t pack_xy(int32_t x, int32_t y) {
    return (static_cast<uint32_t>(x & 0xFFFF) << 16u) | static_cast<uint32_t>(y & 0xFFFF);
}

static __device__ __forceinline__ int32_t unpack_x(uint32_t p) {
    return static_cast<int32_t>((p >> 16u) & 0xFFFFu);
}

static __device__ __forceinline__ int32_t unpack_y(uint32_t p) {
    return static_cast<int32_t>(p & 0xFFFFu);
}

/* Deterministic Philox-4x32-7 counter RNG (zero state, zero stack spill). */
static __device__ __forceinline__ void philox_u32x4(
    uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    uint32_t r0 = c0, r1 = c1, r2 = 0xA511E9B3u, r3 = 0x63D83595u;
    uint32_t key0 = k0, key1 = k1;
    #pragma unroll
    for (int rnd = 0; rnd < 7; ++rnd) {
        const uint32_t lo0 = r0 * 0xD2511F53u;
        const uint32_t hi0 = __umulhi(r0, 0xD2511F53u);
        const uint32_t lo1 = r2 * 0xCD9E8D57u;
        const uint32_t hi1 = __umulhi(r2, 0xCD9E8D57u);
        r0 = hi1 ^ r1 ^ key0;
        r1 = lo1;
        r2 = hi0 ^ r3 ^ key1;
        r3 = lo0;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    o0 = r0; o1 = r1; o2 = r2; o3 = r3;
}

static inline dim3 grid2d(int32_t w, int32_t h) {
    return dim3(static_cast<uint32_t>((w + 15) / 16), static_cast<uint32_t>((h + 15) / 16));
}

/* ---- 1. Crop + Bilinear / Supersampled Resize Kernel (HWC FP16, C in {1,3,4}) ---- */

__global__ void edit_crop_resize_f16_kernel(
    const uint16_t* __restrict__ src,
    int32_t src_w, int32_t src_h, int32_t ch,
    int32_t crop_x, int32_t crop_y, int32_t crop_w, int32_t crop_h,
    uint16_t* __restrict__ dst,
    int32_t dst_w, int32_t dst_h)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dst_w || dy >= dst_h) return;

    const float sx_scale = static_cast<float>(crop_w) / static_cast<float>(dst_w);
    const float sy_scale = static_cast<float>(crop_h) / static_cast<float>(dst_h);
    const float fx = static_cast<float>(crop_x) + (static_cast<float>(dx) + 0.5f) * sx_scale - 0.5f;
    const float fy = static_cast<float>(crop_y) + (static_cast<float>(dy) + 0.5f) * sy_scale - 0.5f;
    const int64_t doff = (static_cast<int64_t>(dy) * dst_w + dx) * ch;

    if (crop_w == dst_w && crop_h == dst_h) {
        const int32_t ix = max(0, min(src_w - 1, crop_x + dx));
        const int32_t iy = max(0, min(src_h - 1, crop_y + dy));
        const int64_t soff = (static_cast<int64_t>(iy) * src_w + ix) * ch;
        for (int32_t c = 0; c < ch; ++c) dst[doff + c] = src[soff + c];
        return;
    }

    if (sx_scale > 1.5f || sy_scale > 1.5f) {
        const int32_t x0 = max(0, min(src_w - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_x) + static_cast<float>(dx) * sx_scale))));
        const int32_t x1 = max(x0 + 1, min(src_w, static_cast<int32_t>(ceilf(static_cast<float>(crop_x) + static_cast<float>(dx + 1) * sx_scale))));
        const int32_t y0 = max(0, min(src_h - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_y) + static_cast<float>(dy) * sy_scale))));
        const int32_t y1 = max(y0 + 1, min(src_h, static_cast<int32_t>(ceilf(static_cast<float>(crop_y) + static_cast<float>(dy + 1) * sy_scale))));
        const float inv = 1.0f / static_cast<float>((x1 - x0) * (y1 - y0));
        for (int32_t c = 0; c < ch; ++c) {
            float acc = 0.0f;
            for (int32_t y = y0; y < y1; ++y) {
                const int64_t row = static_cast<int64_t>(y) * src_w;
                for (int32_t x = x0; x < x1; ++x) {
                    acc += load_f16_safe(src + (row + x) * ch + c);
                }
            }
            dst[doff + c] = store_f16_bits(acc * inv);
        }
        return;
    }

    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(src_w - 1, x0));
    const int32_t ix1 = max(0, min(src_w - 1, x0 + 1));
    const int32_t iy0 = max(0, min(src_h - 1, y0));
    const int32_t iy1 = max(0, min(src_h - 1, y0 + 1));
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    for (int32_t c = 0; c < ch; ++c) {
        const float v = w00 * load_f16_safe(src + (static_cast<int64_t>(iy0) * src_w + ix0) * ch + c)
                      + w10 * load_f16_safe(src + (static_cast<int64_t>(iy0) * src_w + ix1) * ch + c)
                      + w01 * load_f16_safe(src + (static_cast<int64_t>(iy1) * src_w + ix0) * ch + c)
                      + w11 * load_f16_safe(src + (static_cast<int64_t>(iy1) * src_w + ix1) * ch + c);
        dst[doff + c] = store_f16_bits(v);
    }
}

/* ---- 2. Mask Dilation + Separable Gaussian Feather ---- */

template <bool kVert>
__global__ void edit_mask_dilate_sep_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    float mx = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        const int32_t sx = kVert ? x : max(0, min(w - 1, x + d));
        const int32_t sy = kVert ? max(0, min(h - 1, y + d)) : y;
        mx = fmaxf(mx, clamp01_safe(in_m[static_cast<int64_t>(sy) * w + sx]));
    }
    out_m[static_cast<int64_t>(y) * w + x] = mx;
}

template <bool kVert>
__global__ void edit_mask_gauss_sep_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad, float inv_2sig2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    float wsum = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        const float gw = __expf(-static_cast<float>(d * d) * inv_2sig2);
        const int32_t sx = kVert ? x : max(0, min(w - 1, x + d));
        const int32_t sy = kVert ? max(0, min(h - 1, y + d)) : y;
        acc = fmaf(gw, clamp01_safe(in_m[static_cast<int64_t>(sy) * w + sx]), acc);
        wsum += gw;
    }
    out_m[static_cast<int64_t>(y) * w + x] = clamp01_safe(acc / fmaxf(wsum, 1e-12f));
}

__global__ void edit_mask_sanitize_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m, int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out_m[i] = clamp01_safe(in_m[i]);
    }
}

/* ---- 3. Outpaint Canvas Pad + Distance-Ramped Blur + Harmonic Laplace Fill ---- */

__global__ void edit_outpaint_init_kernel(
    const uint16_t* __restrict__ src_rgb,
    int32_t src_w, int32_t src_h,
    int32_t pad_l, int32_t pad_r, int32_t pad_t, int32_t pad_b,
    int32_t pad_mode,
    uint16_t sr_u16, uint16_t sg_u16, uint16_t sb_u16,
    float feather_px,
    uint16_t* __restrict__ dst_rgb,
    float* __restrict__ dst_mask)
{
    const int32_t out_w = src_w + pad_l + pad_r;
    const int32_t out_h = src_h + pad_t + pad_b;
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;

    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    const bool inside = (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h);
    const int64_t doff = (static_cast<int64_t>(y) * out_w + x) * 3LL;

    if (inside) {
        const int64_t soff = (static_cast<int64_t>(ly) * src_w + lx) * 3LL;
        dst_rgb[doff + 0] = src_rgb[soff + 0];
        dst_rgb[doff + 1] = src_rgb[soff + 1];
        dst_rgb[doff + 2] = src_rgb[soff + 2];
    } else if (pad_mode == FDIT_OUTPAINT_PAD_SOLID || pad_mode == FDIT_OUTPAINT_PAD_GRAY_808080) {
        dst_rgb[doff + 0] = sr_u16;
        dst_rgb[doff + 1] = sg_u16;
        dst_rgb[doff + 2] = sb_u16;
    } else {
        const int32_t sx = (pad_mode == FDIT_OUTPAINT_PAD_MIRROR_BLUR)
                               ? reflect101(lx, src_w) : max(0, min(src_w - 1, lx));
        const int32_t sy = (pad_mode == FDIT_OUTPAINT_PAD_MIRROR_BLUR)
                               ? reflect101(ly, src_h) : max(0, min(src_h - 1, ly));
        const int64_t soff = (static_cast<int64_t>(sy) * src_w + sx) * 3LL;
        dst_rgb[doff + 0] = src_rgb[soff + 0];
        dst_rgb[doff + 1] = src_rgb[soff + 1];
        dst_rgb[doff + 2] = src_rgb[soff + 2];
    }

    if (dst_mask != nullptr) {
        float m = 1.0f;
        if (inside) {
            if (feather_px <= 0.0f) {
                m = 0.0f;
            } else {
                float dmin = feather_px + 1.0f;
                if (pad_l > 0) dmin = fminf(dmin, static_cast<float>(lx));
                if (pad_r > 0) dmin = fminf(dmin, static_cast<float>(src_w - 1 - lx));
                if (pad_t > 0) dmin = fminf(dmin, static_cast<float>(ly));
                if (pad_b > 0) dmin = fminf(dmin, static_cast<float>(src_h - 1 - ly));
                if (dmin >= feather_px) {
                    m = 0.0f;
                } else {
                    const float t = fminf(fmaxf(dmin / feather_px, 0.0f), 1.0f);
                    m = fminf(fmaxf(0.5f * (1.0f + __cosf(kPi * t)), 0.0f), 1.0f);
                }
            }
        }
        dst_mask[static_cast<int64_t>(y) * out_w + x] = m;
    }
}

template <bool kVert>
__global__ void edit_outpaint_blur_outside_kernel(
    const float* __restrict__ in_rgb, float* __restrict__ out_rgb,
    int32_t out_w, int32_t out_h, int32_t rad, float inv_2sig2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    float r = 0.0f, g = 0.0f, b = 0.0f, ws = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        const float gw = __expf(-static_cast<float>(d * d) * inv_2sig2);
        const int32_t sx = kVert ? x : max(0, min(out_w - 1, x + d));
        const int32_t sy = kVert ? max(0, min(out_h - 1, y + d)) : y;
        const int64_t off = (static_cast<int64_t>(sy) * out_w + sx) * 3LL;
        r = fmaf(gw, in_rgb[off + 0], r);
        g = fmaf(gw, in_rgb[off + 1], g);
        b = fmaf(gw, in_rgb[off + 2], b);
        ws += gw;
    }
    const float inv = 1.0f / fmaxf(ws, 1e-12f);
    const int64_t doff = (static_cast<int64_t>(y) * out_w + x) * 3LL;
    out_rgb[doff + 0] = r * inv;
    out_rgb[doff + 1] = g * inv;
    out_rgb[doff + 2] = b * inv;
}

__global__ void edit_f16_to_f32_rgb_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n_px, int32_t to_linear)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px * 3LL; i += stride) {
        float v = load_f16_safe(src + i);
        if (to_linear != 0) v = srgb_to_lin_scalar(v);
        dst[i] = v;
    }
}

/* Distance-ramped blend between sharp reflected/clamped pad and blurred pad:
 * eliminates the sharp-vs-blur 2.3x gradient cliff right at x = pad_l! */
__global__ void edit_outpaint_write_ramped_pad_kernel(
    const float* __restrict__ blurred_rgb,
    uint16_t* __restrict__ dst_rgb,
    int32_t out_w, int32_t out_h,
    int32_t pad_l, int32_t pad_t, int32_t src_w, int32_t src_h,
    float ramp_px)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    if (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h) return; /* 0-ULP locked interior! */
    const int32_t dx = (lx < 0) ? (-lx) : ((lx >= src_w) ? (lx - src_w + 1) : 0);
    const int32_t dy = (ly < 0) ? (-ly) : ((ly >= src_h) ? (ly - src_h + 1) : 0);
    const float dist = sqrtf(static_cast<float>(dx * dx + dy * dy));
    const float w = (ramp_px > 0.0f) ? smoothstep01(dist / ramp_px) : 1.0f;
    const int64_t off = (static_cast<int64_t>(y) * out_w + x) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float orig = load_f16_safe(dst_rgb + off + c);
        const float blr  = blurred_rgb[off + c];
        dst_rgb[off + c] = store_f16_bits(fmaf(w, blr - orig, orig));
    }
}

__global__ void edit_outpaint_harmonic_omega_kernel(
    float* __restrict__ omega, int32_t out_w, int32_t out_h,
    int32_t pad_l, int32_t pad_t, int32_t src_w, int32_t src_h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    const bool inside = (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h);
    omega[static_cast<int64_t>(y) * out_w + x] = inside ? 0.0f : 1.0f;
}

__global__ void edit_outpaint_write_harmonic_kernel(
    const float* __restrict__ solved_rgb, uint16_t* __restrict__ dst_rgb,
    int32_t out_w, int32_t out_h, int32_t pad_l, int32_t pad_t, int32_t src_w, int32_t src_h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= out_w || y >= out_h) return;
    const int32_t lx = x - pad_l;
    const int32_t ly = y - pad_t;
    if (lx >= 0 && lx < src_w && ly >= 0 && ly < src_h) return; /* 0-ULP interior! */
    const int64_t off = (static_cast<int64_t>(y) * out_w + x) * 3LL;
    dst_rgb[off + 0] = store_f16_bits(solved_rgb[off + 0]);
    dst_rgb[off + 1] = store_f16_bits(solved_rgb[off + 1]);
    dst_rgb[off + 2] = store_f16_bits(solved_rgb[off + 2]);
}

/* ---- 4. Burt-Adelson 5-Tap Multi-Band Laplacian Pyramid Kernels ---- */

__global__ void edit_pyr_blur_h_rgb_kernel(
    const float* __restrict__ src, float* __restrict__ tmp, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t row = static_cast<int64_t>(y) * w;
    const int32_t xm2 = reflect101(x - 2, w);
    const int32_t xm1 = reflect101(x - 1, w);
    const int32_t xp1 = reflect101(x + 1, w);
    const int32_t xp2 = reflect101(x + 2, w);
    const int64_t o = (row + x) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        tmp[o + c] = 0.0625f * (src[(row + xm2) * 3LL + c] + src[(row + xp2) * 3LL + c])
                   + 0.2500f * (src[(row + xm1) * 3LL + c] + src[(row + xp1) * 3LL + c])
                   + 0.3750f *  src[o + c];
    }
}

__global__ void edit_pyr_down_v_rgb_kernel(
    const float* __restrict__ tmp, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const int32_t ym2 = reflect101(sy - 2, sh);
    const int32_t ym1 = reflect101(sy - 1, sh);
    const int32_t yp1 = reflect101(sy + 1, sh);
    const int32_t yp2 = reflect101(sy + 2, sh);
    const int64_t doff = (static_cast<int64_t>(dy) * dw + dx) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        dst[doff + c] = 0.0625f * (tmp[(static_cast<int64_t>(ym2) * sw + sx) * 3LL + c] +
                                   tmp[(static_cast<int64_t>(yp2) * sw + sx) * 3LL + c])
                      + 0.2500f * (tmp[(static_cast<int64_t>(ym1) * sw + sx) * 3LL + c] +
                                   tmp[(static_cast<int64_t>(yp1) * sw + sx) * 3LL + c])
                      + 0.3750f *  tmp[(static_cast<int64_t>(sy)  * sw + sx) * 3LL + c];
    }
}

/* Smooth non-eroding zero-anchored mask pyramid (fixes legacy 3-neighbor binary erosion!). */
__global__ void edit_pyr_blur_h_f32_kernel(
    const float* __restrict__ src, float* __restrict__ tmp, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t row = static_cast<int64_t>(y) * w;
    const float s0 = src[row + x];
    if (!(s0 > 0.0f)) {
        tmp[row + x] = 0.0f;
        return;
    }
    const float sm2 = src[row + reflect101(x - 2, w)];
    const float sm1 = src[row + reflect101(x - 1, w)];
    const float sp1 = src[row + reflect101(x + 1, w)];
    const float sp2 = src[row + reflect101(x + 2, w)];
    tmp[row + x] = 0.0625f * (sm2 + sp2) + 0.2500f * (sm1 + sp1) + 0.3750f * s0;
}

__global__ void edit_pyr_down_v_f32_kernel(
    const float* __restrict__ tmp, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const float t0 = tmp[static_cast<int64_t>(sy) * sw + sx];
    if (!(t0 > 0.0f)) {
        dst[static_cast<int64_t>(dy) * dw + dx] = 0.0f;
        return;
    }
    const float tm2 = tmp[static_cast<int64_t>(reflect101(sy - 2, sh)) * sw + sx];
    const float tm1 = tmp[static_cast<int64_t>(reflect101(sy - 1, sh)) * sw + sx];
    const float tp1 = tmp[static_cast<int64_t>(reflect101(sy + 1, sh)) * sw + sx];
    const float tp2 = tmp[static_cast<int64_t>(reflect101(sy + 2, sh)) * sw + sx];
    dst[static_cast<int64_t>(dy) * dw + dx] =
        0.0625f * (tm2 + tp2) + 0.2500f * (tm1 + tp1) + 0.3750f * t0;
}

static __device__ __forceinline__ float sample_up_rgb(
    const float* __restrict__ coarse, int32_t cw, int32_t ch, int32_t fx, int32_t fy, int c)
{
    const float cx = 0.5f * static_cast<float>(fx);
    const float cy = 0.5f * static_cast<float>(fy);
    const int32_t x0 = static_cast<int32_t>(floorf(cx));
    const int32_t y0 = static_cast<int32_t>(floorf(cy));
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(cw - 1, x0));
    const int32_t ix1 = max(0, min(cw - 1, x0 + 1));
    const int32_t iy0 = max(0, min(ch - 1, y0));
    const int32_t iy1 = max(0, min(ch - 1, y0 + 1));
    return (1.0f - ty) * ((1.0f - tx) * coarse[(static_cast<int64_t>(iy0) * cw + ix0) * 3LL + c]
                        +         tx  * coarse[(static_cast<int64_t>(iy0) * cw + ix1) * 3LL + c])
         +         ty  * ((1.0f - tx) * coarse[(static_cast<int64_t>(iy1) * cw + ix0) * 3LL + c]
                        +         tx  * coarse[(static_cast<int64_t>(iy1) * cw + ix1) * 3LL + c]);
}

__global__ void edit_pyr_blend_top_kernel(
    const float* __restrict__ gb, const float* __restrict__ ge,
    const float* __restrict__ gm, float* __restrict__ out_rgb, int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float m = clamp01_safe(gm[i]);
        const int64_t o = i * 3LL;
        out_rgb[o + 0] = fmaf(m, ge[o + 0] - gb[o + 0], gb[o + 0]);
        out_rgb[o + 1] = fmaf(m, ge[o + 1] - gb[o + 1], gb[o + 1]);
        out_rgb[o + 2] = fmaf(m, ge[o + 2] - gb[o + 2], gb[o + 2]);
    }
}

__global__ void edit_pyr_collapse_step_kernel(
    const float* __restrict__ gb_f, const float* __restrict__ ge_f,
    const float* __restrict__ gb_c, const float* __restrict__ ge_c,
    const float* __restrict__ rec_c, const float* __restrict__ gm_f,
    float* __restrict__ rec_f,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= fw || y >= fh) return;
    const int64_t idx = static_cast<int64_t>(y) * fw + x;
    const float m = clamp01_safe(gm_f[idx]);
    const int64_t o = idx * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float ub = sample_up_rgb(gb_c, cw, ch, x, y, c);
        const float ue = sample_up_rgb(ge_c, cw, ch, x, y, c);
        const float ur = sample_up_rgb(rec_c, cw, ch, x, y, c);
        const float lb = gb_f[o + c] - ub;
        const float le = ge_f[o + c] - ue;
        rec_f[o + c] = ur + fmaf(m, le - lb, lb);
    }
}

__global__ void edit_pyr_finalize_f16_kernel(
    const uint16_t* __restrict__ base_u16,
    const float* __restrict__ rec_f32,
    const float* __restrict__ raw_mask,
    uint16_t* __restrict__ out_u16,
    int64_t n_px,
    int32_t to_srgb)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float rm = raw_mask[i];
        const int64_t o = i * 3LL;
        if (!isfinite(rm) || !(rm > 0.0f)) {
            /* STRICT 0-ULP bit-exact lock! */
            out_u16[o + 0] = base_u16[o + 0];
            out_u16[o + 1] = base_u16[o + 1];
            out_u16[o + 2] = base_u16[o + 2];
        } else {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                float v = rec_f32[o + c];
                if (!isfinite(v)) {
                    out_u16[o + c] = base_u16[o + c];
                } else {
                    if (to_srgb != 0) v = lin_to_srgb_scalar(fmaxf(v, 0.0f));
                    out_u16[o + c] = store_f16_bits(v);
                }
            }
        }
    }
}

__global__ void edit_crop_mask_f32_kernel(
    const float* __restrict__ full_mask, int32_t img_w,
    int32_t cx, int32_t cy, int32_t cw, int32_t ch,
    float* __restrict__ roi_mask)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= cw || y >= ch) return;
    roi_mask[static_cast<int64_t>(y) * cw + x] = full_mask[static_cast<int64_t>(cy + y) * img_w + (cx + x)];
}

__global__ void edit_write_roi_rgb_f16_kernel(
    const uint16_t* __restrict__ roi_rgb, int32_t cw, int32_t ch,
    uint16_t* __restrict__ full_out, int32_t img_w, int32_t cx, int32_t cy)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= cw || y >= ch) return;
    const int64_t so = (static_cast<int64_t>(y) * cw + x) * 3LL;
    const int64_t doff = (static_cast<int64_t>(cy + y) * img_w + (cx + x)) * 3LL;
    full_out[doff + 0] = roi_rgb[so + 0];
    full_out[doff + 1] = roi_rgb[so + 1];
    full_out[doff + 2] = roi_rgb[so + 2];
}

/* ---- 5. Reusable 4-Level Multigrid Red-Black SOR Screened Poisson Solver ---- */

/* Discrete operator: (4 + h^2 * gamma) v_p - sum_{q in N4} v_q = rhs_p (where omega_p > 0.5). */
template <int kColor>
__global__ void edit_mg_rbgs_kernel(
    float* __restrict__ v,
    const float* __restrict__ rhs,
    const float* __restrict__ omega,
    const float* __restrict__ gam_h2, /* nullable => gamma = 0 (pure Laplace) */
    int32_t w, int32_t h, float sor_w)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    if (((x + y) & 1) != kColor) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    if (!(omega[idx] > 0.5f)) return;

    /* Neumann zero-flux reflection on outer image border */
    const int32_t xm = (x > 0) ? (x - 1) : x;
    const int32_t xp = (x + 1 < w) ? (x + 1) : x;
    const int32_t ym = (y > 0) ? (y - 1) : y;
    const int32_t yp = (y + 1 < h) ? (y + 1) : y;
    const float g = gam_h2 ? gam_h2[idx] : 0.0f;
    const float inv_diag = 1.0f / (4.0f + g);

    const int64_t o  = idx * 3LL;
    const int64_t ol = (static_cast<int64_t>(y)  * w + xm) * 3LL;
    const int64_t or_ = (static_cast<int64_t>(y) * w + xp) * 3LL;
    const int64_t ot = (static_cast<int64_t>(ym) * w + x)  * 3LL;
    const int64_t ob = (static_cast<int64_t>(yp) * w + x)  * 3LL;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float r = rhs ? rhs[o + c] : 0.0f;
        const float nb = v[ol + c] + v[or_ + c] + v[ot + c] + v[ob + c];
        const float gs = (nb + r) * inv_diag;
        const float old_v = v[o + c];
        v[o + c] = fmaf(sor_w, gs - old_v, old_v);
    }
}

__global__ void edit_mg_restrict_omega_gam_kernel(
    const float* __restrict__ om_f, const float* __restrict__ gam_f,
    float* __restrict__ om_c, float* __restrict__ gam_c,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (cx >= cw || cy >= ch) return;
    const int32_t fx0 = min(fw - 1, cx * 2);
    const int32_t fy0 = min(fh - 1, cy * 2);
    const int32_t fx1 = min(fw - 1, fx0 + 1);
    const int32_t fy1 = min(fh - 1, fy0 + 1);
    /* Conservative Dirichlet masking: coarse pixel free only if all 4 fine children are free! */
    const float o00 = om_f[static_cast<int64_t>(fy0) * fw + fx0];
    const float o10 = om_f[static_cast<int64_t>(fy0) * fw + fx1];
    const float o01 = om_f[static_cast<int64_t>(fy1) * fw + fx0];
    const float o11 = om_f[static_cast<int64_t>(fy1) * fw + fx1];
    const int64_t cidx = static_cast<int64_t>(cy) * cw + cx;
    om_c[cidx] = (o00 > 0.5f && o10 > 0.5f && o01 > 0.5f && o11 > 0.5f) ? 1.0f : 0.0f;
    if (gam_c && gam_f) {
        const float avg = 0.25f * (gam_f[static_cast<int64_t>(fy0) * fw + fx0] +
                                   gam_f[static_cast<int64_t>(fy0) * fw + fx1] +
                                   gam_f[static_cast<int64_t>(fy1) * fw + fx0] +
                                   gam_f[static_cast<int64_t>(fy1) * fw + fx1]);
        /* h_{l+1}^2 = 4 * h_l^2 */
        gam_c[cidx] = 4.0f * avg;
    }
}

__global__ void edit_mg_residual_restrict_kernel(
    const float* __restrict__ v_f, const float* __restrict__ rhs_f,
    const float* __restrict__ om_f, const float* __restrict__ gam_f,
    const float* __restrict__ om_c, float* __restrict__ rhs_c, float* __restrict__ v_c,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    const int32_t cx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t cy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (cx >= cw || cy >= ch) return;
    const int64_t cidx = static_cast<int64_t>(cy) * cw + cx;
    const int64_t co = cidx * 3LL;
    v_c[co + 0] = 0.0f;
    v_c[co + 1] = 0.0f;
    v_c[co + 2] = 0.0f;
    if (!(om_c[cidx] > 0.5f)) {
        rhs_c[co + 0] = 0.0f;
        rhs_c[co + 1] = 0.0f;
        rhs_c[co + 2] = 0.0f;
        return;
    }
    const int32_t bx = cx * 2;
    const int32_t by = cy * 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        const int32_t fy = min(fh - 1, by + dy);
        const int32_t ym = (fy > 0) ? (fy - 1) : fy;
        const int32_t yp = (fy + 1 < fh) ? (fy + 1) : fy;
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            const int32_t fx = min(fw - 1, bx + dx);
            const int64_t fidx = static_cast<int64_t>(fy) * fw + fx;
            if (om_f[fidx] > 0.5f) {
                const int32_t xm = (fx > 0) ? (fx - 1) : fx;
                const int32_t xp = (fx + 1 < fw) ? (fx + 1) : fx;
                const float diag = 4.0f + (gam_f ? gam_f[fidx] : 0.0f);
                const int64_t fo  = fidx * 3LL;
                const int64_t fol = (static_cast<int64_t>(fy) * fw + xm) * 3LL;
                const int64_t for_ = (static_cast<int64_t>(fy) * fw + xp) * 3LL;
                const int64_t fot = (static_cast<int64_t>(ym) * fw + fx) * 3LL;
                const int64_t fob = (static_cast<int64_t>(yp) * fw + fx) * 3LL;
                const float r0 = (rhs_f ? rhs_f[fo + 0] : 0.0f) - (diag * v_f[fo + 0] - (v_f[fol + 0] + v_f[for_ + 0] + v_f[fot + 0] + v_f[fob + 0]));
                const float r1 = (rhs_f ? rhs_f[fo + 1] : 0.0f) - (diag * v_f[fo + 1] - (v_f[fol + 1] + v_f[for_ + 1] + v_f[fot + 1] + v_f[fob + 1]));
                const float r2 = (rhs_f ? rhs_f[fo + 2] : 0.0f) - (diag * v_f[fo + 2] - (v_f[fol + 2] + v_f[for_ + 2] + v_f[fot + 2] + v_f[fob + 2]));
                s0 += r0; s1 += r1; s2 += r2;
            }
        }
    }
    /* Average residual (0.25 * sum) scaled by h_{l+1}^2 / h_l^2 = 4 => exact sum! */
    rhs_c[co + 0] = s0;
    rhs_c[co + 1] = s1;
    rhs_c[co + 2] = s2;
}

__global__ void edit_mg_prolong_add_kernel(
    const float* __restrict__ v_c, const float* __restrict__ om_f, float* __restrict__ v_f,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    const int32_t fx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t fy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (fx >= fw || fy >= fh) return;
    const int64_t fidx = static_cast<int64_t>(fy) * fw + fx;
    if (!(om_f[fidx] > 0.5f)) return;
    const int64_t fo = fidx * 3LL;
    /* Cell-centered bilinear prolongation: fine pixel center (fx+0.5) maps to coarse (fx+0.5)*0.5 - 0.5 */
    const float cx = 0.5f * (static_cast<float>(fx) - 0.5f);
    const float cy = 0.5f * (static_cast<float>(fy) - 0.5f);
    const int32_t x0 = static_cast<int32_t>(floorf(cx));
    const int32_t y0 = static_cast<int32_t>(floorf(cy));
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(cw - 1, x0));
    const int32_t ix1 = max(0, min(cw - 1, x0 + 1));
    const int32_t iy0 = max(0, min(ch - 1, y0));
    const int32_t iy1 = max(0, min(ch - 1, y0 + 1));
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float e = w00 * v_c[(static_cast<int64_t>(iy0) * cw + ix0) * 3LL + c]
                      + w10 * v_c[(static_cast<int64_t>(iy0) * cw + ix1) * 3LL + c]
                      + w01 * v_c[(static_cast<int64_t>(iy1) * cw + ix0) * 3LL + c]
                      + w11 * v_c[(static_cast<int64_t>(iy1) * cw + ix1) * 3LL + c];
        v_f[fo + c] += e;
    }
}

static void run_mg_vcycles(
    float* const* v_arr, float* const* rhs_arr, float* const* om_arr, float* const* gam_arr,
    const int32_t* lw, const int32_t* lh, int32_t L, int32_t n_cycles,
    int32_t pre_post_sweeps, int32_t coarse_sweeps, bool has_rhs0, cudaStream_t stream)
{
    const dim3 b2(16, 16);
    const bool sol = !fdit_edit_ops_use_legacy();
    for (int32_t l = 0; l + 1 < L; ++l) {
        edit_mg_restrict_omega_gam_kernel<<<grid2d(lw[l + 1], lh[l + 1]), b2, 0, stream>>>(
            om_arr[l], gam_arr ? gam_arr[l] : nullptr,
            om_arr[l + 1], gam_arr ? gam_arr[l + 1] : nullptr,
            lw[l], lh[l], lw[l + 1], lh[l + 1]);
    }
    for (int32_t cyc = 0; cyc < n_cycles; ++cyc) {
        /* Downward V-cycle leg */
        for (int32_t l = 0; l + 1 < L; ++l) {
            const dim3 g = grid2d(lw[l], lh[l]);
            const float* rptr = (l == 0 && !has_rhs0) ? nullptr : rhs_arr[l];
            const float* gptr = gam_arr ? gam_arr[l] : nullptr;
            for (int32_t s = 0; s < pre_post_sweeps; ++s) {
                if (sol) {
                    const int32_t hw = (lw[l] + 1) >> 1;
                    const dim3 gs(static_cast<uint32_t>((hw + 31) / 32), static_cast<uint32_t>((lh[l] + 7) / 8));
                    const dim3 bs(32, 8);
                    edit_mg_rbgs_sol_kernel<0><<<gs, bs, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                    edit_mg_rbgs_sol_kernel<1><<<gs, bs, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                } else {
                    edit_mg_rbgs_kernel<0><<<g, b2, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                    edit_mg_rbgs_kernel<1><<<g, b2, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                }
            }
            edit_mg_residual_restrict_kernel<<<grid2d(lw[l + 1], lh[l + 1]), b2, 0, stream>>>(
                v_arr[l], rptr, om_arr[l], gptr, om_arr[l + 1], rhs_arr[l + 1], v_arr[l + 1],
                lw[l], lh[l], lw[l + 1], lh[l + 1]);
        }
        /* Coarsest grid solve */
        const int32_t top = L - 1;
        const dim3 gt = grid2d(lw[top], lh[top]);
        const float* rtop = (top == 0 && !has_rhs0) ? nullptr : rhs_arr[top];
        const float* gtop = gam_arr ? gam_arr[top] : nullptr;
        for (int32_t s = 0; s < coarse_sweeps; ++s) {
            if (sol) {
                const int32_t hw = (lw[top] + 1) >> 1;
                const dim3 gs(static_cast<uint32_t>((hw + 31) / 32), static_cast<uint32_t>((lh[top] + 7) / 8));
                const dim3 bs(32, 8);
                edit_mg_rbgs_sol_kernel<0><<<gs, bs, 0, stream>>>(v_arr[top], rtop, om_arr[top], gtop, lw[top], lh[top], 1.30f);
                edit_mg_rbgs_sol_kernel<1><<<gs, bs, 0, stream>>>(v_arr[top], rtop, om_arr[top], gtop, lw[top], lh[top], 1.30f);
            } else {
                edit_mg_rbgs_kernel<0><<<gt, b2, 0, stream>>>(v_arr[top], rtop, om_arr[top], gtop, lw[top], lh[top], 1.30f);
                edit_mg_rbgs_kernel<1><<<gt, b2, 0, stream>>>(v_arr[top], rtop, om_arr[top], gtop, lw[top], lh[top], 1.30f);
            }
        }
        /* Upward V-cycle leg */
        for (int32_t l = top - 1; l >= 0; --l) {
            const dim3 g = grid2d(lw[l], lh[l]);
            edit_mg_prolong_add_kernel<<<g, b2, 0, stream>>>(
                v_arr[l + 1], om_arr[l], v_arr[l], lw[l], lh[l], lw[l + 1], lh[l + 1]);
            const float* rptr = (l == 0 && !has_rhs0) ? nullptr : rhs_arr[l];
            const float* gptr = gam_arr ? gam_arr[l] : nullptr;
            for (int32_t s = 0; s < pre_post_sweeps; ++s) {
                if (sol) {
                    const int32_t hw = (lw[l] + 1) >> 1;
                    const dim3 gs(static_cast<uint32_t>((hw + 31) / 32), static_cast<uint32_t>((lh[l] + 7) / 8));
                    const dim3 bs(32, 8);
                    edit_mg_rbgs_sol_kernel<0><<<gs, bs, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                    edit_mg_rbgs_sol_kernel<1><<<gs, bs, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                } else {
                    edit_mg_rbgs_kernel<0><<<g, b2, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                    edit_mg_rbgs_kernel<1><<<g, b2, 0, stream>>>(v_arr[l], rptr, om_arr[l], gptr, lw[l], lh[l], 1.15f);
                }
            }
        }
    }
}

/* ---- 6. Phase E1-v2b Kernels: Single-Pass JFA Distance + Nearest Boundary ---- */

__global__ void edit_jfa_seed_bdry_kernel(
    const float* __restrict__ raw_mask, uint32_t* __restrict__ seeds, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float m = raw_mask[idx];
    const bool locked = (!isfinite(m) || !(m > 0.0f));
    if (!locked) {
        seeds[idx] = kNoSeed;
        return;
    }
    bool adj = false;
    if (x > 0     && isfinite(raw_mask[idx - 1]) && raw_mask[idx - 1] > 0.0f) adj = true;
    if (x + 1 < w && isfinite(raw_mask[idx + 1]) && raw_mask[idx + 1] > 0.0f) adj = true;
    if (y > 0     && isfinite(raw_mask[idx - w]) && raw_mask[idx - w] > 0.0f) adj = true;
    if (y + 1 < h && isfinite(raw_mask[idx + w]) && raw_mask[idx + w] > 0.0f) adj = true;
    seeds[idx] = adj ? pack_xy(x, y) : kNoSeed;
}

__global__ void edit_jfa_step_kernel(
    const uint32_t* __restrict__ in_s, uint32_t* __restrict__ out_s,
    int32_t w, int32_t h, int32_t step)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    uint32_t best = in_s[static_cast<int64_t>(y) * w + x];
    uint32_t best_d2 = 0xFFFFFFFFu;
    if (best != kNoSeed) {
        const int32_t dx = x - unpack_x(best);
        const int32_t dy = y - unpack_y(best);
        best_d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
    }
    #pragma unroll
    for (int oy = -1; oy <= 1; ++oy) {
        const int32_t ny = y + oy * step;
        if (ny < 0 || ny >= h) continue;
        const int64_t row = static_cast<int64_t>(ny) * w;
        #pragma unroll
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const int32_t nx = x + ox * step;
            if (nx < 0 || nx >= w) continue;
            const uint32_t cand = in_s[row + nx];
            if (cand == kNoSeed) continue;
            const int32_t dx = x - unpack_x(cand);
            const int32_t dy = y - unpack_y(cand);
            const uint32_t d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
            if (d2 < best_d2) {
                best_d2 = d2;
                best = cand;
            }
        }
    }
    out_s[static_cast<int64_t>(y) * w + x] = best;
}

/* Signed distance: >0 inside {mask>0}, <=0 outside (0 on locked boundary pixel, -1 next row out, ...). */
__global__ void edit_jfa_to_sdist_kernel(
    const float* __restrict__ raw_mask, const uint32_t* __restrict__ seeds,
    float* __restrict__ sdist, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float m = raw_mask[idx];
    const bool inside = (isfinite(m) && m > 0.0f);
    const uint32_t s = seeds[idx];
    if (s == kNoSeed) {
        sdist[idx] = inside ? 1.0e5f : -1.0e5f;
        return;
    }
    const float dx = static_cast<float>(x - unpack_x(s));
    const float dy = static_cast<float>(y - unpack_y(s));
    const float d = sqrtf(dx * dx + dy * dy);
    sdist[idx] = inside ? fmaxf(d, 1.0f) : (-d);
}

/* ---- Stage 1: Zero-Atomic Spatially-Varying Oklab Outer-Ring Color Match ---- */

/* Partial block reduction over full image: 16 slots per block.
 * [0]=cnt_out [1]=sum_Lb [2]=sum_ab [3]=sum_bb [4]=sum_Le [5]=sum_ae [6]=sum_be
 * [7]=sum_Lb2 [8]=sum_Le2 [9]=sum_out_diff
 * [10]=cnt_in [11]=sum_iLe [12]=sum_iae [13]=sum_ibe [14]=sum_iLe2 [15]=sum_in_diff */
__global__ void edit_oklab_stats_part_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ sdist, int64_t n_px, float ring_px, float* __restrict__ red_out)
{
    __shared__ float smem[256];
    float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0,v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float in_ring = fminf(ring_px, 32.0f);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float sd = sdist[i];
        if (sd <= 0.0f && sd >= -(ring_px - 1.0f)) {
            const int64_t o = i * 3LL;
            const float br = base_lin[o], bg = base_lin[o + 1], bb = base_lin[o + 2];
            const float er = edit_lin[o], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
            if (fmaxf(br, fmaxf(bg, bb)) <= 1.5f && fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                float Lb, ab, ob, Le, ae, oe;
                lin_rgb_to_oklab(br, bg, bb, Lb, ab, ob);
                lin_rgb_to_oklab(er, eg, eb, Le, ae, oe);
                v0 += 1.0f;
                v1 += Lb; v2 += ab; v3 += ob;
                v4 += Le; v5 += ae; v6 += oe;
                v7 += Lb * Lb; v8 += Le * Le;
                v9 += fabsf(Lb - Le) + fabsf(ab - ae) + fabsf(ob - oe);
            }
        } else if (sd >= 1.0f && sd <= in_ring) {
            const int64_t o = i * 3LL;
            const float br = base_lin[o], bg = base_lin[o + 1], bb = base_lin[o + 2];
            const float er = edit_lin[o], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
            if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                float Lb, ab, ob, Le, ae, oe;
                lin_rgb_to_oklab(br, bg, bb, Lb, ab, ob);
                lin_rgb_to_oklab(er, eg, eb, Le, ae, oe);
                v10 += 1.0f;
                v11 += Le; v12 += ae; v13 += oe;
                v14 += Le * Le;
                v15 += fabsf(Lb - Le) + fabsf(ab - ae) + fabsf(ob - oe);
            }
        }
    }
    const int tid = static_cast<int>(threadIdx.x);
    auto reduce_slot = [&](float val, int slot) {
        smem[tid] = val;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        if (tid == 0) red_out[static_cast<int>(blockIdx.x) * 16 + slot] = smem[0];
        __syncthreads();
    };
    reduce_slot(v0, 0);   reduce_slot(v1, 1);   reduce_slot(v2, 2);   reduce_slot(v3, 3);
    reduce_slot(v4, 4);   reduce_slot(v5, 5);   reduce_slot(v6, 6);   reduce_slot(v7, 7);
    reduce_slot(v8, 8);   reduce_slot(v9, 9);   reduce_slot(v10, 10); reduce_slot(v11, 11);
    reduce_slot(v12, 12); reduce_slot(v13, 13); reduce_slot(v14, 14); reduce_slot(v15, 15);
}

/* Finalize global Stage-1 control block into stats[0..15]:
 * stats[0] = mode (0=off/noop, 1=paired outer ring, 2=adjacent strip fallback)
 * stats[1] = g_gain_L, stats[2] = g_mLb, stats[3] = g_mab, stats[4] = g_mbb
 * stats[5] = g_mLe,    stats[6] = g_mae, stats[7] = g_mbe
 * stats[8] = shift_damp (1.0 paired, 0.90 strip fallback)
 * stats[9] = mean_in_diff (for Mode A safe pad-fill gate!)
 * stats[10]= g_shift_L, stats[11]= g_shift_a, stats[12]= g_shift_b */
__global__ void edit_oklab_stats_finalize_kernel(
    const float* __restrict__ red_in, int32_t n_blk,
    int32_t enable_cm, float gain_min, float gain_max, float* __restrict__ stats)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0,s8=0,s9=0,s10=0,s11=0,s12=0,s13=0,s14=0,s15=0;
    for (int32_t b = 0; b < n_blk; ++b) {
        const float* r = red_in + b * 16;
        s0+=r[0]; s1+=r[1]; s2+=r[2]; s3+=r[3]; s4+=r[4]; s5+=r[5]; s6+=r[6]; s7+=r[7];
        s8+=r[8]; s9+=r[9]; s10+=r[10]; s11+=r[11]; s12+=r[12]; s13+=r[13]; s14+=r[14]; s15+=r[15];
    }
    const float mean_out_diff = (s0 > 0.5f)  ? (s9  / s0)  : 0.0f;
    const float mean_in_diff  = (s10 > 0.5f) ? (s15 / s10) : 0.0f;

    stats[0] = 0.0f;
    stats[1] = 1.0f;
    stats[2] = 0.0f; stats[3] = 0.0f; stats[4] = 0.0f;
    stats[5] = 0.0f; stats[6] = 0.0f; stats[7] = 0.0f;
    stats[8] = 0.0f;
    stats[9] = mean_in_diff;
    stats[10] = 0.0f; stats[11] = 0.0f; stats[12] = 0.0f;

    if (enable_cm == 0 || s0 < 16.0f) return;
    if (mean_out_diff < 5.0e-4f && mean_in_diff < 5.0e-4f) return;

    const float inv_o = 1.0f / s0;
    const float mLb = s1 * inv_o, mab = s2 * inv_o, mbb = s3 * inv_o;
    const float var_b = fmaxf(s7 * inv_o - mLb * mLb, 0.0f);
    const float std_b = sqrtf(var_b);

    if (mean_out_diff >= 2.0e-3f) {
        /* Mode 1: Exact paired outer-ring match (real FLUX.3 image_cond / FLUX.2 KV!). */
        const float mLe = s4 * inv_o, mae = s5 * inv_o, mbe = s6 * inv_o;
        const float std_e = sqrtf(fmaxf(s8 * inv_o - mLe * mLe, 0.0f));
        float g = (std_e > 0.02f && std_b > 0.01f) ? (std_b / std_e) : 1.0f;
        const float conf = fminf(s0 / 256.0f, 1.0f);
        g = fmaf(conf, g - 1.0f, 1.0f);
        g = fminf(fmaxf(g, gain_min), gain_max);
        stats[0] = 1.0f;
        stats[1] = g;
        stats[2] = mLb; stats[3] = mab; stats[4] = mbb;
        stats[5] = mLe; stats[6] = mae; stats[7] = mbe;
        stats[8] = 1.0f;
        stats[10] = mLb - mLe;
        stats[11] = mab - mae;
        stats[12] = mbb - mbe;
    } else if (s10 >= 16.0f) {
        /* Mode 2: Adjacent border strip fallback (edit == base outside mask). */
        const float inv_i = 1.0f / s10;
        const float iLe = s11 * inv_i, iae = s12 * inv_i, ibe = s13 * inv_i;
        const float std_i = sqrtf(fmaxf(s14 * inv_i - iLe * iLe, 0.0f));
        const float gmax2 = fminf(gain_max, 1.25f);
        const float gmin2 = fminf(fmaxf(gain_min, 0.80f), gmax2);
        float g = (std_i > 0.025f && std_b > 0.025f) ? (std_b / std_i) : 1.0f;
        const float conf = fminf(fminf(s0, s10) / 512.0f, 1.0f);
        g = fmaf(0.6f * conf, g - 1.0f, 1.0f);
        g = fminf(fmaxf(g, gmin2), gmax2);
        stats[0] = 2.0f;
        stats[1] = g;
        stats[2] = mLb; stats[3] = mab; stats[4] = mbb;
        stats[5] = iLe; stats[6] = iae; stats[7] = ibe;
        stats[8] = 0.90f;
        stats[10] = 0.90f * (mLb - iLe);
        stats[11] = 0.90f * (mab - iae);
        stats[12] = 0.90f * (mbb - ibe);
    }
}

/* Bin local outer/inner Oklab moments onto 1/8-res grid (ZERO atomicAdd: 1 thread per 8x8 tile!).
 * 10 planes: [0]=wb [1]=sLb [2]=sab [3]=sbb [4]=sLb2 [5]=we [6]=sLe [7]=sae [8]=sbe [9]=sLe2 */
__global__ void edit_oklab_coarse_bin_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ sdist, const float* __restrict__ stats,
    int32_t w, int32_t h, int32_t cw8, int32_t ch8, float ring_px,
    float* __restrict__ cmom)
{
    const int32_t gx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t gy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (gx >= cw8 || gy >= ch8) return;
    const int mode = static_cast<int>(stats[0] + 0.5f);
    const size_t plane = static_cast<size_t>(cw8) * static_cast<size_t>(ch8);
    const size_t cidx = static_cast<size_t>(gy) * static_cast<size_t>(cw8) + static_cast<size_t>(gx);
    if (mode == 0) {
        #pragma unroll
        for (int p = 0; p < 10; ++p) cmom[p * plane + cidx] = 0.0f;
        return;
    }
    const int32_t x0 = gx * 8, y0 = gy * 8;
    const int32_t x1 = min(w, x0 + 8), y1 = min(h, y0 + 8);
    const float in_ring = fminf(ring_px, 32.0f);
    float wb=0,sLb=0,sab=0,sbb=0,sLb2=0;
    float we=0,sLe=0,sae=0,sbe=0,sLe2=0;
    for (int32_t y = y0; y < y1; ++y) {
        const int64_t row = static_cast<int64_t>(y) * w;
        for (int32_t x = x0; x < x1; ++x) {
            const float sd = sdist[row + x];
            const int64_t o = (row + x) * 3LL;
            if (sd <= 0.0f && sd >= -(ring_px - 1.0f)) {
                const float br = base_lin[o], bg = base_lin[o + 1], bb = base_lin[o + 2];
                if (fmaxf(br, fmaxf(bg, bb)) <= 1.5f) {
                    float Lb, ab, ob;
                    lin_rgb_to_oklab(br, bg, bb, Lb, ab, ob);
                    wb += 1.0f; sLb += Lb; sab += ab; sbb += ob; sLb2 += Lb * Lb;
                    if (mode == 1) {
                        const float er = edit_lin[o], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
                        if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                            float Le, ae, oe;
                            lin_rgb_to_oklab(er, eg, eb, Le, ae, oe);
                            we += 1.0f; sLe += Le; sae += ae; sbe += oe; sLe2 += Le * Le;
                        }
                    }
                }
            } else if (mode == 2 && sd >= 1.0f && sd <= in_ring) {
                const float er = edit_lin[o], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
                if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                    float Le, ae, oe;
                    lin_rgb_to_oklab(er, eg, eb, Le, ae, oe);
                    we += 1.0f; sLe += Le; sae += ae; sbe += oe; sLe2 += Le * Le;
                }
            }
        }
    }
    cmom[0 * plane + cidx] = wb;
    cmom[1 * plane + cidx] = sLb;
    cmom[2 * plane + cidx] = sab;
    cmom[3 * plane + cidx] = sbb;
    cmom[4 * plane + cidx] = sLb2;
    cmom[5 * plane + cidx] = we;
    cmom[6 * plane + cidx] = sLe;
    cmom[7 * plane + cidx] = sae;
    cmom[8 * plane + cidx] = sbe;
    cmom[9 * plane + cidx] = sLe2;
}

template <bool kVert>
__global__ void edit_oklab_coarse_blur_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t cw8, int32_t ch8, int32_t rad, float inv_2s2)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    const int32_t p = static_cast<int32_t>(blockIdx.z);
    if (x >= cw8 || y >= ch8 || p >= 10) return;
    const size_t plane = static_cast<size_t>(cw8) * static_cast<size_t>(ch8);
    const float* sp = src + static_cast<size_t>(p) * plane;
    float acc = 0.0f;
    for (int32_t d = -rad; d <= rad; ++d) {
        const float gw = __expf(-static_cast<float>(d * d) * inv_2s2);
        const int32_t sx = kVert ? x : max(0, min(cw8 - 1, x + d));
        const int32_t sy = kVert ? max(0, min(ch8 - 1, y + d)) : y;
        acc = fmaf(gw, sp[static_cast<size_t>(sy) * static_cast<size_t>(cw8) + static_cast<size_t>(sx)], acc);
    }
    dst[static_cast<size_t>(p) * plane + static_cast<size_t>(y) * static_cast<size_t>(cw8) + static_cast<size_t>(x)] = acc;
}

__global__ void edit_oklab_apply_match_kernel(
    float* __restrict__ edit_lin,
    const float* __restrict__ sdist,
    const uint32_t* __restrict__ seeds,
    const float* __restrict__ cmom,
    const float* __restrict__ stats,
    int32_t w, int32_t h, int32_t cw8, int32_t ch8,
    float decay_px, float gain_min, float gain_max)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int mode = static_cast<int>(stats[0] + 0.5f);
    if (mode == 0) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float sd = sdist[idx];
    const float g_gain = stats[1];
    const float g_mLb = stats[2], g_mab = stats[3], g_mbb = stats[4];
    const float g_mLe = stats[5], g_mae = stats[6], g_mbe = stats[7];
    const float damp  = stats[8];

    /* Decay smoothly into deep outpaint interior; full weight near & outside boundary so coarse pyr is seamless. */
    float decay_w = 1.0f;
    if (sd > 0.0f && decay_px > 0.0f) {
        decay_w = __expf(-sd / decay_px);
    } else if (sd < 0.0f && mode == 2) {
        /* In adjacent-strip fallback (edit == base outside mask), do NOT alter edit outside mask! */
        return;
    }

    const uint32_t bseed = seeds[idx];
    const int32_t bx = (bseed != kNoSeed) ? unpack_x(bseed) : x;
    const int32_t by = (bseed != kNoSeed) ? unpack_y(bseed) : y;
    const float fx = fminf(fmaxf((static_cast<float>(bx) + 0.5f) * 0.125f - 0.5f, 0.0f), static_cast<float>(cw8 - 1));
    const float fy = fminf(fmaxf((static_cast<float>(by) + 0.5f) * 0.125f - 0.5f, 0.0f), static_cast<float>(ch8 - 1));
    const int32_t gx0 = static_cast<int32_t>(floorf(fx));
    const int32_t gy0 = static_cast<int32_t>(floorf(fy));
    const int32_t gx1 = min(cw8 - 1, gx0 + 1);
    const int32_t gy1 = min(ch8 - 1, gy0 + 1);
    const float tx = fx - static_cast<float>(gx0);
    const float ty = fy - static_cast<float>(gy0);
    const size_t plane = static_cast<size_t>(cw8) * static_cast<size_t>(ch8);
    auto samp = [&](int p) -> float {
        const float* sp = cmom + static_cast<size_t>(p) * plane;
        const float v00 = sp[static_cast<size_t>(gy0) * cw8 + gx0];
        const float v10 = sp[static_cast<size_t>(gy0) * cw8 + gx1];
        const float v01 = sp[static_cast<size_t>(gy1) * cw8 + gx0];
        const float v11 = sp[static_cast<size_t>(gy1) * cw8 + gx1];
        return (1.0f - ty) * ((1.0f - tx) * v00 + tx * v10) + ty * ((1.0f - tx) * v01 + tx * v11);
    };

    const float prior = (mode == 1) ? 120.0f : 220.0f;
    const float wb = samp(0);
    const float we = samp(5);
    const float ib = 1.0f / (wb + prior);
    const float ie = 1.0f / (we + prior);
    const float mLb = (samp(1) + prior * g_mLb) * ib;
    const float mab = (samp(2) + prior * g_mab) * ib;
    const float mbb = (samp(3) + prior * g_mbb) * ib;
    const float mLe = (samp(6) + prior * g_mLe) * ie;
    const float mae = (samp(7) + prior * g_mae) * ie;
    const float mbe = (samp(8) + prior * g_mbe) * ie;

    float loc_gain = g_gain;
    if (wb > 64.0f && we > 64.0f) {
        const float mean_lb_raw = samp(1) / wb;
        const float mean_le_raw = samp(6) / we;
        const float sb = sqrtf(fmaxf(samp(4) / wb - mean_lb_raw * mean_lb_raw, 0.0f));
        const float se = sqrtf(fmaxf(samp(9) / we - mean_le_raw * mean_le_raw, 0.0f));
        if (sb > 0.02f && se > 0.02f) {
            const float alpha_g = fminf(fminf(wb, we) / (fminf(wb, we) + prior * 2.0f), 0.75f);
            const float hi_g = (mode == 2) ? fminf(gain_max, 1.25f) : gain_max;
            const float lo_g = (mode == 2) ? fminf(fmaxf(gain_min, 0.80f), hi_g) : gain_min;
            const float raw_g = fminf(fmaxf(sb / se, lo_g), hi_g);
            loc_gain = fmaf(alpha_g, raw_g - g_gain, g_gain);
        }
    }

    const int64_t o = idx * 3LL;
    const float er = edit_lin[o + 0], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
    const float mx = fmaxf(er, fmaxf(eg, eb));
    const float mn = fminf(er, fminf(eg, eb));
    if (mx > 2.0f || mn < -0.25f) return; /* Leave extreme HDR highlights untouched */
    const float hdr_fade = (mx > 1.1f) ? clamp01_safe((2.0f - mx) / 0.9f) : 1.0f;
    const float w_eff = decay_w * hdr_fade * damp;

    float Le, ae, oe;
    lin_rgb_to_oklab(fmaxf(er, 0.0f), fmaxf(eg, 0.0f), fmaxf(eb, 0.0f), Le, ae, oe);
    const float dL = (loc_gain - 1.0f) * (Le - mLe) + (mLb - mLe);
    const float da = (mab - mae);
    const float db = (mbb - mbe);
    const float nL = fminf(fmaxf(Le + w_eff * dL, 0.0f), 1.5f);
    const float na = ae + w_eff * da;
    const float nb = oe + w_eff * db;

    float nr, ng, nb_rgb;
    oklab_to_lin_rgb(nL, na, nb, nr, ng, nb_rgb);
    edit_lin[o + 0] = clamp_f16_safe(fmaxf(nr, 0.0f), er);
    edit_lin[o + 1] = clamp_f16_safe(fmaxf(ng, 0.0f), eg);
    edit_lin[o + 2] = clamp_f16_safe(fmaxf(nb_rgb, 0.0f), eb);
}

/* ---- Stage 2: GPU Rectangular Outpaint Auto-Detect & Viterbi DP Optimal Seam ---- */

/* Stores detected [pad_l, pad_r, pad_t, pad_b, col_l, col_r, col_t, col_b] into stats[16..23]. */
__global__ void edit_detect_rect_pads_kernel(
    const float* __restrict__ raw_mask, int32_t w, int32_t h,
    int32_t req_pl, int32_t req_pr, int32_t req_pt, int32_t req_pb,
    float* __restrict__ stats)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto is_one = [](float v) { return isfinite(v) && v >= 0.999f; };
    auto is_pos = [](float v) { return isfinite(v) && v > 0.0f; };

    auto scan_left = [&](int32_t y, int32_t& out_p, int32_t& out_c) {
        int32_t p = 0;
        while (p < w && is_one(raw_mask[static_cast<int64_t>(y) * w + p])) ++p;
        int32_t c = p;
        while (c < w && is_pos(raw_mask[static_cast<int64_t>(y) * w + c])) ++c;
        out_p = p; out_c = c - p;
    };
    auto scan_right = [&](int32_t y, int32_t& out_p, int32_t& out_c) {
        int32_t p = 0;
        while (p < w && is_one(raw_mask[static_cast<int64_t>(y) * w + (w - 1 - p)])) ++p;
        int32_t c = p;
        while (c < w && is_pos(raw_mask[static_cast<int64_t>(y) * w + (w - 1 - c)])) ++c;
        out_p = p; out_c = c - p;
    };
    auto scan_top = [&](int32_t x, int32_t& out_p, int32_t& out_c) {
        int32_t p = 0;
        while (p < h && is_one(raw_mask[static_cast<int64_t>(p) * w + x])) ++p;
        int32_t c = p;
        while (c < h && is_pos(raw_mask[static_cast<int64_t>(c) * w + x])) ++c;
        out_p = p; out_c = c - p;
    };
    auto scan_bot = [&](int32_t x, int32_t& out_p, int32_t& out_c) {
        int32_t p = 0;
        while (p < h && is_one(raw_mask[static_cast<int64_t>(h - 1 - p) * w + x])) ++p;
        int32_t c = p;
        while (c < h && is_pos(raw_mask[static_cast<int64_t>(h - 1 - c) * w + x])) ++c;
        out_p = p; out_c = c - p;
    };

    const int32_t y_a = h / 4, y_m = h / 2, y_b = (3 * h) / 4;
    const int32_t x_a = w / 4, x_m = w / 2, x_b = (3 * w) / 4;
    int32_t pl=0, pr=0, pt=0, pb=0, cl=0, cr=0, ct=0, cb=0;
    int32_t p1, c1, p2, c2, p3, c3;

    scan_left(y_a, p1, c1); scan_left(y_m, p2, c2); scan_left(y_b, p3, c3);
    if (req_pl >= 0) { pl = min(req_pl, max(0, w - 1)); cl = (p2 == pl) ? c2 : 0; }
    else if (p1 > 0 && p1 == p2 && p2 == p3 && p1 < w - 4) { pl = p2; cl = min(c1, min(c2, c3)); }

    scan_right(y_a, p1, c1); scan_right(y_m, p2, c2); scan_right(y_b, p3, c3);
    if (req_pr >= 0) { pr = min(req_pr, max(0, w - 1)); cr = (p2 == pr) ? c2 : 0; }
    else if (p1 > 0 && p1 == p2 && p2 == p3 && p1 < w - 4) { pr = p2; cr = min(c1, min(c2, c3)); }
    if (static_cast<int64_t>(pl) + static_cast<int64_t>(pr) >= static_cast<int64_t>(w)) {
        pl = 0; pr = 0; cl = 0; cr = 0;
    }

    scan_top(x_a, p1, c1); scan_top(x_m, p2, c2); scan_top(x_b, p3, c3);
    if (req_pt >= 0) { pt = min(req_pt, max(0, h - 1)); ct = (p2 == pt) ? c2 : 0; }
    else if (p1 > 0 && p1 == p2 && p2 == p3 && p1 < h - 4) { pt = p2; ct = min(c1, min(c2, c3)); }

    scan_bot(x_a, p1, c1); scan_bot(x_m, p2, c2); scan_bot(x_b, p3, c3);
    if (req_pb >= 0) { pb = min(req_pb, max(0, h - 1)); cb = (p2 == pb) ? c2 : 0; }
    else if (p1 > 0 && p1 == p2 && p2 == p3 && p1 < h - 4) { pb = p2; cb = min(c1, min(c2, c3)); }
    if (static_cast<int64_t>(pt) + static_cast<int64_t>(pb) >= static_cast<int64_t>(h)) {
        pt = 0; pb = 0; ct = 0; cb = 0;
    }

    if (req_pl > 0 && cl == 0) {
        int32_t k = pl;
        while (k < w && is_pos(raw_mask[static_cast<int64_t>(y_m) * w + k])) ++k;
        cl = k - pl;
    }
    if (req_pr > 0 && cr == 0) {
        int32_t k = pr;
        while (k < w && is_pos(raw_mask[static_cast<int64_t>(y_m) * w + (w - 1 - k)])) ++k;
        cr = k - pr;
    }
    if (req_pt > 0 && ct == 0) {
        int32_t k = pt;
        while (k < h && is_pos(raw_mask[static_cast<int64_t>(k) * w + x_m])) ++k;
        ct = k - pt;
    }
    if (req_pb > 0 && cb == 0) {
        int32_t k = pb;
        while (k < h && is_pos(raw_mask[static_cast<int64_t>(h - 1 - k) * w + x_m])) ++k;
        cb = k - pb;
    }

    stats[16] = static_cast<float>(pl); stats[17] = static_cast<float>(pr);
    stats[18] = static_cast<float>(pt); stats[19] = static_cast<float>(pb);
    stats[20] = static_cast<float>(cl); stats[21] = static_cast<float>(cr);
    stats[22] = static_cast<float>(ct); stats[23] = static_cast<float>(cb);
}

static __device__ __forceinline__ float seam_pixel_cost(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    int32_t w, int32_t h, int32_t x, int32_t y, float grad_w)
{
    const int64_t o = (static_cast<int64_t>(y) * w + x) * 3LL;
    float Lb, ab, ob, Le, ae, oe;
    lin_rgb_to_oklab(fmaxf(base_lin[o], 0.0f), fmaxf(base_lin[o + 1], 0.0f), fmaxf(base_lin[o + 2], 0.0f), Lb, ab, ob);
    lin_rgb_to_oklab(fmaxf(edit_lin[o], 0.0f), fmaxf(edit_lin[o + 1], 0.0f), fmaxf(edit_lin[o + 2], 0.0f), Le, ae, oe);
    const float dc = sqrtf((Lb - Le) * (Lb - Le) + (ab - ae) * (ab - ae) + (ob - oe) * (ob - oe));
    if (grad_w <= 0.0f) return dc;
    const int32_t xp = min(w - 1, x + 1);
    const int32_t xm = max(0, x - 1);
    const int32_t yp = min(h - 1, y + 1);
    const int32_t ym = max(0, y - 1);
    auto lum = [](const float* p, int64_t idx3) {
        return 0.2126f * p[idx3] + 0.7152f * p[idx3 + 1] + 0.0722f * p[idx3 + 2];
    };
    const float gbx = lum(base_lin, (static_cast<int64_t>(y) * w + xp) * 3LL) - lum(base_lin, (static_cast<int64_t>(y) * w + xm) * 3LL);
    const float gby = lum(base_lin, (static_cast<int64_t>(yp) * w + x) * 3LL) - lum(base_lin, (static_cast<int64_t>(ym) * w + x) * 3LL);
    const float gex = lum(edit_lin, (static_cast<int64_t>(y) * w + xp) * 3LL) - lum(edit_lin, (static_cast<int64_t>(y) * w + xm) * 3LL);
    const float gey = lum(edit_lin, (static_cast<int64_t>(yp) * w + x) * 3LL) - lum(edit_lin, (static_cast<int64_t>(ym) * w + x) * 3LL);
    const float dg = sqrtf((gbx - gex) * (gbx - gex) + (gby - gey) * (gby - gey));
    return dc + grad_w * dg;
}

/* side: 0=L, 1=R, 2=T, 3=B */
__global__ void edit_dp_cost_ribbon_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ stats, int32_t w, int32_t h,
    int32_t side, int32_t req_band, float grad_w, float* __restrict__ cost_out)
{
    const int32_t pad = static_cast<int32_t>(stats[16 + side] + 0.5f);
    const int32_t col = static_cast<int32_t>(stats[20 + side] + 0.5f);
    if (pad <= 0 || col < 6 || req_band < 3) return;
    const int32_t B = min(kMaxDpBand, min(req_band, col - 2));
    const int32_t b_off = max(1, (col - B) / 2);
    const int32_t len = (side < 2) ? h : w;

    const int32_t t = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (t >= len || b >= B) return;

    int32_t x = 0, y = 0;
    const int32_t d = pad + b_off + b;
    if (side == 0)      { x = min(w - 1, d);         y = t; }
    else if (side == 1) { x = max(0, w - 1 - d);     y = t; }
    else if (side == 2) { x = t;                     y = min(h - 1, d); }
    else                { x = t;                     y = max(0, h - 1 - d); }
    cost_out[static_cast<size_t>(t) * kMaxDpBand + static_cast<size_t>(b)] =
        seam_pixel_cost(base_lin, edit_lin, w, h, x, y, grad_w);
}

/* Single-block shared-memory Viterbi DP (ZERO host sync, < 0.04 ms!). */
__global__ void edit_dp_solve_seam_kernel(
    const float* __restrict__ cost_in, uint8_t* __restrict__ backptr,
    float* __restrict__ seam_raw, float* __restrict__ seam_out,
    const float* __restrict__ stats, int32_t w, int32_t h,
    int32_t side, int32_t req_band)
{
    __shared__ float dp_prev[kMaxDpBand];
    __shared__ float dp_curr[kMaxDpBand];

    const int32_t pad = static_cast<int32_t>(stats[16 + side] + 0.5f);
    const int32_t col = static_cast<int32_t>(stats[20 + side] + 0.5f);
    const int32_t len = (side < 2) ? h : w;
    const int b = static_cast<int>(threadIdx.x);
    if (pad <= 0 || col < 6 || req_band < 3) {
        const float mid_d = static_cast<float>(pad) + 0.5f * static_cast<float>(col);
        for (int32_t t = b; t < len; t += kMaxDpBand) seam_out[t] = mid_d;
        return;
    }

    const int32_t B = min(kMaxDpBand, min(req_band, col - 2));
    const int32_t b_off = max(1, (col - B) / 2);
    const float mid_b = 0.5f * static_cast<float>(B - 1);
    const float lam_s = 0.015f;
    const float lam_c = 0.0004f;

    if (b < B) {
        const float db = static_cast<float>(b) - mid_b;
        dp_prev[b] = cost_in[b] + lam_c * db * db;
        backptr[b] = static_cast<uint8_t>(b);
    }
    __syncthreads();

    for (int32_t t = 1; t < len; ++t) {
        if (b < B) {
            float best_c = dp_prev[b];
            int best_p = b;
            if (b > 0 && dp_prev[b - 1] + lam_s < best_c) {
                best_c = dp_prev[b - 1] + lam_s;
                best_p = b - 1;
            }
            if (b + 1 < B && dp_prev[b + 1] + lam_s < best_c) {
                best_c = dp_prev[b + 1] + lam_s;
                best_p = b + 1;
            }
            const float db = static_cast<float>(b) - mid_b;
            const size_t idx = static_cast<size_t>(t) * kMaxDpBand + static_cast<size_t>(b);
            dp_curr[b] = best_c + cost_in[idx] + lam_c * db * db;
            backptr[idx] = static_cast<uint8_t>(best_p);
        }
        __syncthreads();
        if (b < B) dp_prev[b] = dp_curr[b];
        __syncthreads();
    }

    if (b == 0) {
        int cur = 0;
        float best = dp_prev[0];
        for (int k = 1; k < B; ++k) {
            if (dp_prev[k] < best) { best = dp_prev[k]; cur = k; }
        }
        for (int32_t t = len - 1; t >= 0; --t) {
            seam_raw[t] = static_cast<float>(pad + b_off + cur);
            cur = static_cast<int>(backptr[static_cast<size_t>(t) * kMaxDpBand + static_cast<size_t>(cur)]);
        }
    }
    __syncthreads();

    /* 9-tap triangular smoothing so seam path curves photographically with zero jagged kinks. */
    for (int32_t t = b; t < len; t += kMaxDpBand) {
        float acc = 0.0f, ws = 0.0f;
        for (int d = -4; d <= 4; ++d) {
            const float wt = static_cast<float>(5 - abs(d));
            const int32_t st = max(0, min(len - 1, t + d));
            acc = fmaf(wt, seam_raw[st], acc);
            ws += wt;
        }
        seam_out[t] = acc / ws;
    }
}

/* Compute signed distance `sd_map` relative to optimal seam M* (>0 = edit side, <0 = base side). */
__global__ void edit_build_seam_sdist_kernel(
    const float* __restrict__ raw_mask,
    const float* __restrict__ sdist,
    const float* __restrict__ base_lin,
    const float* __restrict__ edit_lin,
    const float* __restrict__ seam_l,
    const float* __restrict__ seam_r,
    const float* __restrict__ seam_t,
    const float* __restrict__ seam_b,
    const float* __restrict__ stats,
    int32_t w, int32_t h, int32_t enable_dp, float grad_w,
    float* __restrict__ sd_out)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float d_in = sdist[idx];
    const float rm = raw_mask[idx];
    if (!isfinite(rm) || !(rm > 0.0f)) {
        sd_out[idx] = d_in - 1.0e3f;
        return;
    }

    const int32_t pl = static_cast<int32_t>(stats[16] + 0.5f);
    const int32_t pr = static_cast<int32_t>(stats[17] + 0.5f);
    const int32_t pt = static_cast<int32_t>(stats[18] + 0.5f);
    const int32_t pb = static_cast<int32_t>(stats[19] + 0.5f);
    const bool has_rect = (pl > 0 || pr > 0 || pt > 0 || pb > 0);

    if (has_rect) {
        float best = -1.0e5f;
        if (pl > 0) best = fmaxf(best, seam_l[y] - static_cast<float>(x));
        if (pr > 0) best = fmaxf(best, seam_r[y] - static_cast<float>(w - 1 - x));
        if (pt > 0) best = fmaxf(best, seam_t[x] - static_cast<float>(y));
        if (pb > 0) best = fmaxf(best, seam_b[x] - static_cast<float>(h - 1 - y));
        sd_out[idx] = best;
        return;
    }

    /* Arbitrary closed mask: exact pixel collar estimate from raised-cosine inverse + gentle cost shift. */
    const float m = clamp01_safe(rm);
    if (m >= 0.999f) {
        sd_out[idx] = d_in;
        return;
    }
    const float tm = acosf(fminf(fmaxf(1.0f - 2.0f * m, -1.0f), 1.0f)) * (1.0f / kPi);
    const float wc = fminf(fmaxf(d_in / fmaxf(tm, 0.08f), 2.0f), 256.0f);
    float sd = (tm - 0.5f) * wc;
    if (enable_dp != 0 && wc >= 10.0f && m > 0.15f && m < 0.85f) {
        const float c_here = seam_pixel_cost(base_lin, edit_lin, w, h, x, y, grad_w * 0.5f);
        const float shift = fminf(fmaxf((c_here - 0.08f) * 8.0f, -0.2f * wc), 0.2f * wc);
        sd += shift;
    }
    sd_out[idx] = sd;
}

/* ---- Stage 3A: Frequency-Decoupled Multi-Band Pyramid Kernels ---- */

/* Copy base_lin -> gb[0], replacing unknown pad core {mask >= 0.999} with nearest valid boundary pixel
 * (when edit != base!) so #808080 gray pad or erased objects NEVER bleed into coarse pyramid bands! */
__global__ void edit_prep_base_pyr0_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ raw_mask,
    const uint32_t* __restrict__ seeds, const float* __restrict__ stats,
    float* __restrict__ gb0, int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const int64_t o = idx * 3LL;
    const float rm = raw_mask[idx];
    const bool diff_active = (stats[9] >= 5.0e-4f);
    if (diff_active && isfinite(rm) && rm >= 0.85f) {
        const uint32_t s = seeds[idx];
        if (s != kNoSeed) {
            const int64_t bo = (static_cast<int64_t>(unpack_y(s)) * w + unpack_x(s)) * 3LL;
            const float t = smoothstep01((rm - 0.85f) / 0.149f);
            gb0[o + 0] = fmaf(t, base_lin[bo + 0] - base_lin[o + 0], base_lin[o + 0]);
            gb0[o + 1] = fmaf(t, base_lin[bo + 1] - base_lin[o + 1], base_lin[o + 1]);
            gb0[o + 2] = fmaf(t, base_lin[bo + 2] - base_lin[o + 2], base_lin[o + 2]);
            return;
        }
    }
    gb0[o + 0] = base_lin[o + 0];
    gb0[o + 1] = base_lin[o + 1];
    gb0[o + 2] = base_lin[o + 2];
}

/* Direct frequency-decoupled smooth mask evaluation at pyramid level l (ZERO inverted erosion!).
 *   - l <= 1 (HF):  narrow hf_w centered on optimal seam M* (sd=0).
 *   - l == 2,3 (MF): medium mf_w centered on M* (sd=0), smoothly anchored to 0 at d_in=0.
 *   - l >= 4 (LF):  wide non-eroded lf_w ramping 0 -> 1 directly across d_in in [0, lf_w]! */
__global__ void edit_freq_mask_level_kernel(
    const float* __restrict__ sdist, const float* __restrict__ sd_map,
    float* __restrict__ gm_l,
    int32_t w0, int32_t h0, int32_t lw, int32_t lh, int32_t level,
    float hf_w, float mf_w, float lf_w)
{
    const int32_t lx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t ly = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (lx >= lw || ly >= lh) return;
    const int32_t fx = min(w0 - 1, lx << level);
    const int32_t fy = min(h0 - 1, ly << level);
    const int64_t fidx = static_cast<int64_t>(fy) * w0 + fx;
    const float d_in = sdist[fidx];
    if (!(d_in > 0.0f)) {
        gm_l[static_cast<int64_t>(ly) * lw + lx] = 0.0f;
        return;
    }
    float m = 0.0f;
    if (level <= 1) {
        const float sd = sd_map[fidx];
        const float hw = fmaxf(hf_w * (level == 0 ? 1.0f : 1.35f), 2.0f);
        m = raised_cos01((sd + 0.5f * hw) / hw);
        /* Zero-anchor right at locked boundary (d_in -> 0) */
        m *= raised_cos01(d_in / fminf(hw * 0.5f, 4.0f));
    } else if (level <= 3) {
        const float sd = sd_map[fidx];
        const float mw = fmaxf(mf_w * (level == 2 ? 1.0f : 1.5f), 4.0f);
        m = raised_cos01((sd + 0.5f * mw) / mw);
        m *= raised_cos01(d_in / fmaxf(mw * 0.5f, 4.0f));
    } else {
        const float lw_eff = fmaxf(lf_w * (1.0f + 0.25f * static_cast<float>(level - 4)), 16.0f);
        m = raised_cos01(d_in / lw_eff);
    }
    gm_l[static_cast<int64_t>(ly) * lw + lx] = clamp01_safe(m);
}

/* Init tiny C0 boundary defect membrane for Mode A so rec meets locked base with 0.000 step! */
__global__ void edit_c0_anchor_init_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ rec_lin,
    const float* __restrict__ raw_mask, const float* __restrict__ sdist,
    const uint32_t* __restrict__ seeds,
    float* __restrict__ v0, float* __restrict__ om0, float* __restrict__ gam0,
    int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const int64_t o = idx * 3LL;
    const float rm = raw_mask[idx];
    if (!isfinite(rm) || !(rm > 0.0f)) {
        om0[idx] = 0.0f;
        gam0[idx] = 0.0f;
        v0[o + 0] = base_lin[o + 0] - rec_lin[o + 0];
        v0[o + 1] = base_lin[o + 1] - rec_lin[o + 1];
        v0[o + 2] = base_lin[o + 2] - rec_lin[o + 2];
    } else {
        om0[idx] = 1.0f;
        gam0[idx] = 0.0025f; /* ~20px smooth C0 boundary decay */
        const uint32_t s = seeds[idx];
        const float d = sdist[idx];
        const float dec = __expf(-d * (1.0f / 20.0f));
        if (s != kNoSeed && dec > 1.0e-4f) {
            const int64_t bo = (static_cast<int64_t>(unpack_y(s)) * w + unpack_x(s)) * 3LL;
            v0[o + 0] = (base_lin[bo + 0] - rec_lin[bo + 0]) * dec;
            v0[o + 1] = (base_lin[bo + 1] - rec_lin[bo + 1]) * dec;
            v0[o + 2] = (base_lin[bo + 2] - rec_lin[bo + 2]) * dec;
        } else {
            v0[o + 0] = 0.0f; v0[o + 1] = 0.0f; v0[o + 2] = 0.0f;
        }
    }
}

/* Zero-extra-scratch C0 boundary anchor init for legacy fdit_edit_laplacian_blend_f16! */
__global__ void edit_c0_anchor_init_f16_kernel(
    const uint16_t* __restrict__ base_u16, const float* __restrict__ rec_f32,
    const float* __restrict__ raw_mask,
    float* __restrict__ v0, float* __restrict__ om0,
    int32_t w, int32_t h)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const int64_t o = idx * 3LL;
    const float rm = raw_mask[idx];
    if (!isfinite(rm) || !(rm > 0.0f)) {
        om0[idx] = 0.0f;
        v0[o + 0] = load_f16_safe(base_u16 + o + 0) - rec_f32[o + 0];
        v0[o + 1] = load_f16_safe(base_u16 + o + 1) - rec_f32[o + 1];
        v0[o + 2] = load_f16_safe(base_u16 + o + 2) - rec_f32[o + 2];
    } else {
        om0[idx] = 1.0f;
        v0[o + 0] = 0.0f;
        v0[o + 1] = 0.0f;
        v0[o + 2] = 0.0f;
    }
}

__global__ void edit_add_inplace_masked_kernel(
    float* __restrict__ rec_lin, const float* __restrict__ corr,
    const float* __restrict__ om0, int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        if (om0[i] > 0.5f) {
            const int64_t o = i * 3LL;
            rec_lin[o + 0] += corr[o + 0];
            rec_lin[o + 1] += corr[o + 1];
            rec_lin[o + 2] += corr[o + 2];
        }
    }
}

/* ---- Stage 3B: Mode B Screened Poisson Setup (Correction Form v = u - edit) ---- */

__global__ void edit_poisson_init_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ raw_mask, const float* __restrict__ sdist,
    const float* __restrict__ sd_map, const uint32_t* __restrict__ seeds,
    float* __restrict__ v0, float* __restrict__ rhs0,
    float* __restrict__ om0, float* __restrict__ gam0,
    int32_t w, int32_t h, float gamma_max, int32_t mixed_grad, int32_t use_seam_cut)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const int64_t o = idx * 3LL;
    const float rm = raw_mask[idx];
    const bool in_mask = (isfinite(rm) && rm > 0.0f);
    const float sd_s = sd_map[idx];
    /* Solve on edit side of DP optimal seam (strictly inside {mask > 0})! */
    const bool free_px = in_mask && (!use_seam_cut || sd_s > 0.0f || rm >= 0.999f);

    if (!free_px) {
        om0[idx] = 0.0f;
        gam0[idx] = 0.0f;
        v0[o + 0] = base_lin[o + 0] - edit_lin[o + 0];
        v0[o + 1] = base_lin[o + 1] - edit_lin[o + 1];
        v0[o + 2] = base_lin[o + 2] - edit_lin[o + 2];
        if (rhs0) { rhs0[o + 0] = 0.0f; rhs0[o + 1] = 0.0f; rhs0[o + 2] = 0.0f; }
        return;
    }

    om0[idx] = 1.0f;
    const float d_eff = use_seam_cut ? fmaxf(sd_s, 1.0f) : fmaxf(sdist[idx], 1.0f);
    /* Zero screening near boundary (pure harmonic C1 smoothness!), gentle screening deep inside! */
    const float sg = smoothstep01((d_eff - 20.0f) / 180.0f);
    gam0[idx] = gamma_max * sg * sg;

    /* Warm-start v0 with decayed nearest-boundary difference (~90% converged before sweep 1!). */
    const uint32_t s = seeds[idx];
    if (s != kNoSeed) {
        const int64_t bo = (static_cast<int64_t>(unpack_y(s)) * w + unpack_x(s)) * 3LL;
        const float dec = (gamma_max > 1.0e-6f) ? __expf(-d_eff * sqrtf(gamma_max * 0.25f)) : 1.0f;
        v0[o + 0] = (base_lin[bo + 0] - edit_lin[bo + 0]) * dec;
        v0[o + 1] = (base_lin[bo + 1] - edit_lin[bo + 1]) * dec;
        v0[o + 2] = (base_lin[bo + 2] - edit_lin[bo + 2]) * dec;
    } else {
        v0[o + 0] = 0.0f; v0[o + 1] = 0.0f; v0[o + 2] = 0.0f;
    }

    if (rhs0) {
        if (mixed_grad == 0) {
            rhs0[o + 0] = 0.0f; rhs0[o + 1] = 0.0f; rhs0[o + 2] = 0.0f;
        } else {
            const int32_t xm = max(0, x - 1), xp = min(w - 1, x + 1);
            const int32_t ym = max(0, y - 1), yp = min(h - 1, y + 1);
            const int64_t ol = (static_cast<int64_t>(y) * w + xm) * 3LL;
            const int64_t or_ = (static_cast<int64_t>(y) * w + xp) * 3LL;
            const int64_t ot = (static_cast<int64_t>(ym) * w + x) * 3LL;
            const int64_t ob = (static_cast<int64_t>(yp) * w + x) * 3LL;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float bp = base_lin[o + c], ep = edit_lin[o + c];
                auto md = [&](int64_t nq) {
                    const float db = bp - base_lin[nq + c];
                    const float de = ep - edit_lin[nq + c];
                    const float chosen = (fabsf(db) > fabsf(de)) ? db : de;
                    return chosen - de;
                };
                rhs0[o + c] = md(ol) + md(or_) + md(ot) + md(ob);
            }
        }
    }
}

__global__ void edit_poisson_compose_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ v0, const float* __restrict__ sd_map,
    const float* __restrict__ om0, float* __restrict__ rec_out,
    int64_t n_px, int32_t use_seam_cut)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const int64_t o = i * 3LL;
        if (!(om0[i] > 0.5f)) {
            rec_out[o + 0] = base_lin[o + 0];
            rec_out[o + 1] = base_lin[o + 1];
            rec_out[o + 2] = base_lin[o + 2];
        } else {
            const float u0 = edit_lin[o + 0] + v0[o + 0];
            const float u1 = edit_lin[o + 1] + v0[o + 1];
            const float u2 = edit_lin[o + 2] + v0[o + 2];
            /* Subtle 3-px HF micro-feather right across diagonal DP seam cuts (prevents 1-px stair-step). */
            const float w_hf = (use_seam_cut != 0) ? smoothstep01(sd_map[i] * (1.0f / 3.0f)) : 1.0f;
            rec_out[o + 0] = fmaf(w_hf, u0 - base_lin[o + 0], base_lin[o + 0]);
            rec_out[o + 1] = fmaf(w_hf, u1 - base_lin[o + 1], base_lin[o + 1]);
            rec_out[o + 2] = fmaf(w_hf, u2 - base_lin[o + 2], base_lin[o + 2]);
        }
    }
}

/* ---- Stage 4: Zero-Atomic HH1 MAD Sensor Shot-Noise / Film-Grain Matching ---- */

__global__ void edit_grain_hist_part_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ rec_lin,
    const float* __restrict__ sdist, int32_t w, int32_t h,
    float ring_px, float flat_thr, uint32_t* __restrict__ hist_out)
{
    const int tid = static_cast<int>(threadIdx.x);
    /* Zero atomicAdd: warp-level __ballot_sync + __popc into per-warp shared histogram! */
    const int lane = tid & 31;
    const int warp = tid >> 5; /* 0..7 */
    __shared__ uint32_t w_hist[8][2 * kHistBins];
    if (tid < 2 * kHistBins) {
        #pragma unroll
        for (int wp = 0; wp < 8; ++wp) w_hist[wp][tid] = 0u;
    }
    __syncthreads();

    const int32_t wm1 = w - 1, hm1 = h - 1;
    const int64_t total = static_cast<int64_t>(max(0, wm1)) * static_cast<int64_t>(max(0, hm1));
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float inv_bin = static_cast<float>(kHistBins) / kHistMaxHh1;

    auto lum = [](const float* p, int64_t idx3) {
        return 0.2126f * p[idx3] + 0.7152f * p[idx3 + 1] + 0.0722f * p[idx3 + 2];
    };

    for (int64_t base_i = static_cast<int64_t>(blockIdx.x) * blockDim.x; base_i < total; base_i += stride) {
        const int64_t i = base_i + tid;
        int reg_bin = -1;
        if (i < total) {
            const int32_t y = static_cast<int32_t>(i / wm1);
            const int32_t x = static_cast<int32_t>(i - static_cast<int64_t>(y) * wm1);
            const int64_t p00 = static_cast<int64_t>(y) * w + x;
            const float sd = sdist[p00];
            int reg = -1;
            const float* img = nullptr;
            if (sd <= -2.0f && sd >= -ring_px) { reg = 0; img = base_lin; }
            else if (sd >= 4.0f && sd <= 128.0f) { reg = 1; img = rec_lin; }
            if (reg >= 0) {
                const float y00 = lum(img, p00 * 3LL);
                const float y10 = lum(img, (p00 + 1) * 3LL);
                const float y01 = lum(img, (p00 + w) * 3LL);
                const float y11 = lum(img, (p00 + w + 1) * 3LL);
                const float gx = fabsf((y10 - y00) + (y11 - y01)) * 0.5f;
                const float gy = fabsf((y01 - y00) + (y11 - y10)) * 0.5f;
                if (gx + gy < flat_thr && y00 > 0.005f && y00 < 0.98f) {
                    const float hh1 = fabsf(0.25f * (y00 - y10 - y01 + y11));
                    const int b = max(0, min(kHistBins - 1,
                        isfinite(hh1) ? static_cast<int>(hh1 * inv_bin) : (kHistBins - 1)));
                    reg_bin = reg * kHistBins + b;
                }
            }
        }
        /* Exact warp-ballot histogram accumulation — 0 atomicAdd! */
        uint32_t active = __ballot_sync(0xFFFFFFFFu, reg_bin >= 0);
        while (active != 0u) {
            const int leader = __ffs(static_cast<int>(active)) - 1;
            const int target = __shfl_sync(0xFFFFFFFFu, reg_bin, leader);
            const uint32_t same = __ballot_sync(0xFFFFFFFFu, reg_bin == target);
            if (lane == leader) {
                w_hist[warp][target] += static_cast<uint32_t>(__popc(same));
            }
            active &= ~same;
        }
    }
    __syncthreads();
    if (tid < 2 * kHistBins) {
        uint32_t s = 0u;
        #pragma unroll
        for (int wp = 0; wp < 8; ++wp) s += w_hist[wp][tid];
        hist_out[static_cast<size_t>(blockIdx.x) * static_cast<size_t>(2 * kHistBins) + static_cast<size_t>(tid)] = s;
    }
}

__global__ void edit_grain_finalize_kernel(
    const uint32_t* __restrict__ hist_in, int32_t n_blk, float* __restrict__ stats)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    auto compute_mad = [&](int reg, uint32_t& out_cnt) -> float {
        uint32_t tot = 0u;
        for (int b = 0; b < kHistBins; ++b) {
            for (int32_t blk = 0; blk < n_blk; ++blk) {
                tot += hist_in[static_cast<size_t>(blk) * (2 * kHistBins) + reg * kHistBins + b];
            }
        }
        out_cnt = tot;
        if (tot < 64u) return 0.0f;
        const uint32_t half = tot >> 1u;
        uint32_t cum = 0u;
        const float bin_w = kHistMaxHh1 / static_cast<float>(kHistBins);
        for (int b = 0; b < kHistBins; ++b) {
            uint32_t c = 0u;
            for (int32_t blk = 0; blk < n_blk; ++blk) {
                c += hist_in[static_cast<size_t>(blk) * (2 * kHistBins) + reg * kHistBins + b];
            }
            if (cum + c >= half) {
                const float frac = (c > 0u) ? (static_cast<float>(half - cum) / static_cast<float>(c)) : 0.5f;
                const float med = (static_cast<float>(b) + frac) * bin_w;
                /* HH1 of iid Gaussian sigma has std = 0.5 * sigma => MAD = 0.6745 * 0.5 * sigma */
                return med / (0.6745f * 0.5f);
            }
            cum += c;
        }
        return kHistMaxHh1 / (0.6745f * 0.5f);
    };
    uint32_t c_out = 0u, c_in = 0u;
    const float s_out = compute_mad(0, c_out);
    const float s_in  = compute_mad(1, c_in);
    float s_add = 0.0f;
    if (c_out >= 64u && c_in >= 64u && stats[9] >= 5.0e-4f && s_in < 0.92f * s_out) {
        s_add = fminf(0.05f, sqrtf(fmaxf(0.0f, s_out * s_out - s_in * s_in)));
    }
    stats[24] = s_out;
    stats[25] = s_in;
    stats[26] = s_add;
}

__global__ void edit_grain_apply_kernel(
    float* __restrict__ rec_lin, const float* __restrict__ sdist,
    const float* __restrict__ stats, int32_t w, int32_t h, uint32_t seed)
{
    const float s_add = stats[26];
    if (!(s_add > 1.0e-5f)) return;
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float sd = sdist[idx];
    if (!(sd > 0.0f)) return;
    const float ramp = smoothstep01(sd * (1.0f / 16.0f));
    uint32_t r0, r1, r2, r3;
    philox_u32x4(static_cast<uint32_t>(x), static_cast<uint32_t>(y), seed, 0xF1E2D3C4u, r0, r1, r2, r3);
    const float u1 = fmaxf((static_cast<float>(r0 >> 8u) + 0.5f) * (1.0f / 16777216.0f), 1.0e-7f);
    const float u2 = (static_cast<float>(r1 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    const float u3 = fmaxf((static_cast<float>(r2 >> 8u) + 0.5f) * (1.0f / 16777216.0f), 1.0e-7f);
    const float u4 = (static_cast<float>(r3 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    const float rad1 = sqrtf(-2.0f * __logf(u1));
    const float rad2 = sqrtf(-2.0f * __logf(u3));
    const float n_luma = rad1 * __cosf(2.0f * kPi * u2);
    const float n_c1   = rad1 * __sinf(2.0f * kPi * u2);
    const float n_c2   = rad2 * __cosf(2.0f * kPi * u4);

    const int64_t o = idx * 3LL;
    const float rr = rec_lin[o + 0], gg = rec_lin[o + 1], bb = rec_lin[o + 2];
    const float Y = clamp01_safe(0.2126f * rr + 0.7152f * gg + 0.0722f * bb);
    /* Unit-RMS-calibrated luminance shot-noise weighting -> lands HF_ratio right near 1.00! */
    const float amp = s_add * ramp * (0.86f + 0.36f * sqrtf(Y));
    /* Mostly achromatic sensor shot noise (0.98 luma + 0.14 subtle chroma) */
    rec_lin[o + 0] = fmaxf(0.0f, rr + amp * (0.98f * n_luma + 0.14f * n_c1));
    rec_lin[o + 1] = fmaxf(0.0f, gg + amp * (0.98f * n_luma - 0.07f * n_c1 - 0.07f * n_c2));
    rec_lin[o + 2] = fmaxf(0.0f, bb + amp * (0.98f * n_luma + 0.14f * n_c2));
}

/* ---- 7. Soft RF-Compatible Latent Inpaint Transition Step (Fixes Hard DiffDiff on T=4) ---- */

__global__ void edit_soft_inpaint_step_kernel(
    const float* __restrict__ x_pred,
    const float* __restrict__ x_src,
    const float* __restrict__ noise,
    const float* __restrict__ mask_lat,
    float next_sigma, float lo, float inv_w, float power,
    float* __restrict__ x_out_f32,
    uint16_t* __restrict__ x_out_bf16,
    int32_t channels, int64_t hw)
{
    const int64_t total = static_cast<int64_t>(channels) * hw;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float one_m_s = 1.0f - next_sigma;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t sp = idx % hw;
        const float rm = mask_lat[sp];
        const float xs = isfinite(x_src[idx]) ? x_src[idx] : 0.0f;
        const float ns = isfinite(noise[idx]) ? noise[idx] : 0.0f;
        const float x_known = fmaf(one_m_s, xs, next_sigma * ns);
        float val = x_known;
        if (isfinite(rm) && rm > 0.0f) {
            const float m = fminf(rm, 1.0f);
            const float mp = (power == 1.0f) ? m : powf(m, power);
            const float t = fminf(fmaxf((mp - lo) * inv_w, 0.0f), 1.0f);
            const float alpha = 0.5f * (1.0f - __cosf(kPi * t));
            const float xp = isfinite(x_pred[idx]) ? x_pred[idx] : x_known;
            val = fmaf(alpha, xp - x_known, x_known);
        }
        x_out_f32[idx] = val;
        if (x_out_bf16) x_out_bf16[idx] = store_bf16_bits(val);
    }
}

/* ---- 8. Host-side exact seam metrics evaluator (runs only when explicitly requested) ---- */

static void compute_seam_metrics_host(
    const uint16_t* h_base, const uint16_t* h_comp, const float* h_mask,
    int32_t w, int32_t h, int32_t input_is_srgb,
    int32_t req_pl, int32_t req_pr, int32_t req_pt, int32_t req_pb,
    FditEditSeamMetrics& m)
{
    const size_t npx = static_cast<size_t>(w) * static_cast<size_t>(h);
    uint64_t ulp_diffs = 0u;
    for (size_t i = 0; i < npx; ++i) {
        const float rm = h_mask[i];
        if (!std::isfinite(rm) || !(rm > 0.0f)) {
            const size_t o = i * 3u;
            if (h_comp[o] != h_base[o] || h_comp[o + 1] != h_base[o + 1] || h_comp[o + 2] != h_base[o + 2]) {
                ++ulp_diffs;
            }
        }
    }
    m.zero_ulp_diffs = ulp_diffs;

    auto read_lin = [&](const uint16_t* buf, int32_t x, int32_t y, float& r, float& g, float& b) {
        const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
        r = host_f16_bits_to_f32(buf[o + 0]);
        g = host_f16_bits_to_f32(buf[o + 1]);
        b = host_f16_bits_to_f32(buf[o + 2]);
        if (input_is_srgb != 0) {
            r = srgb_to_lin_scalar(std::max(0.0f, r));
            g = srgb_to_lin_scalar(std::max(0.0f, g));
            b = srgb_to_lin_scalar(std::max(0.0f, b));
        }
    };
    auto read_srgb_lum = [&](const uint16_t* buf, int32_t x, int32_t y) -> float {
        const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
        return 0.2126f * host_f16_bits_to_f32(buf[o])
             + 0.7152f * host_f16_bits_to_f32(buf[o + 1])
             + 0.0722f * host_f16_bits_to_f32(buf[o + 2]);
    };

    /* Detect seam lines (rectangular pads if present, else mask == 0.5 boundary!). */
    auto is_one = [](float v) { return std::isfinite(v) && v >= 0.999f; };
    const int32_t ym = h / 2, xm = w / 2;
    auto scan_l = [&](int32_t y) { int32_t p=0; while (p < w && is_one(h_mask[static_cast<size_t>(y)*w+p])) ++p; return p; };
    auto scan_r = [&](int32_t y) { int32_t p=0; while (p < w && is_one(h_mask[static_cast<size_t>(y)*w+(w-1-p)])) ++p; return p; };
    auto scan_t = [&](int32_t x) { int32_t p=0; while (p < h && is_one(h_mask[static_cast<size_t>(p)*w+x])) ++p; return p; };
    auto scan_b = [&](int32_t x) { int32_t p=0; while (p < h && is_one(h_mask[static_cast<size_t>(h-1-p)*w+x])) ++p; return p; };

    int32_t pl = (req_pl >= 0) ? std::min(req_pl, std::max(0, w - 1)) : ((scan_l(h/4)==scan_l(ym) && scan_l(ym)==scan_l(3*h/4) && scan_l(ym)<w-4) ? scan_l(ym) : 0);
    int32_t pr = (req_pr >= 0) ? std::min(req_pr, std::max(0, w - 1)) : ((scan_r(h/4)==scan_r(ym) && scan_r(ym)==scan_r(3*h/4) && scan_r(ym)<w-4) ? scan_r(ym) : 0);
    int32_t pt = (req_pt >= 0) ? std::min(req_pt, std::max(0, h - 1)) : ((scan_t(w/4)==scan_t(xm) && scan_t(xm)==scan_t(3*w/4) && scan_t(xm)<h-4) ? scan_t(xm) : 0);
    int32_t pb = (req_pb >= 0) ? std::min(req_pb, std::max(0, h - 1)) : ((scan_b(w/4)==scan_b(xm) && scan_b(xm)==scan_b(3*w/4) && scan_b(xm)<h-4) ? scan_b(xm) : 0);
    if (static_cast<int64_t>(pl) + static_cast<int64_t>(pr) >= static_cast<int64_t>(w)) { pl = 0; pr = 0; }
    if (static_cast<int64_t>(pt) + static_cast<int64_t>(pb) >= static_cast<int64_t>(h)) { pt = 0; pb = 0; }

    double seam_g_sum = 0.0, ref_g_sum = 0.0;
    size_t seam_g_cnt = 0u, ref_g_cnt = 0u;
    double eac_sum = 0.0;
    size_t eac_cnt = 0u;
    std::vector<float> de_segs;
    std::vector<float> hh_out, hh_in;
    hh_out.reserve(4096);
    hh_in.reserve(4096);

    auto eval_hh1 = [&](int32_t x, int32_t y, std::vector<float>& dst) {
        if (x < 0 || y < 0 || x + 1 >= w || y + 1 >= h) return;
        const float y00 = read_srgb_lum(h_comp, x, y);
        const float y10 = read_srgb_lum(h_comp, x + 1, y);
        const float y01 = read_srgb_lum(h_comp, x, y + 1);
        const float y11 = read_srgb_lum(h_comp, x + 1, y + 1);
        const float gx = std::fabs((y10 - y00) + (y11 - y01)) * 0.5f;
        const float gy = std::fabs((y01 - y00) + (y11 - y10)) * 0.5f;
        if (gx + gy < 0.04f && y00 > 0.02f && y00 < 0.97f) {
            dst.push_back(std::fabs(0.25f * (y00 - y10 - y01 + y11)));
        }
    };

    auto eval_vert_seam = [&](int64_t sx, int64_t dir_in) {
        /* dir_in = -1 for left pad (edit is x < sx), +1 for right pad (edit is x >= sx). */
        const int64_t w64 = static_cast<int64_t>(w);
        for (int32_t y = 2; y < h - 2; ++y) {
            for (int64_t d = -2; d <= 2; ++d) {
                const int64_t x = sx + d;
                if (x >= 1 && x + 1 < w64) {
                    const int32_t xi32 = static_cast<int32_t>(x);
                    seam_g_sum += std::fabs(read_srgb_lum(h_comp, xi32 + 1, y) - read_srgb_lum(h_comp, xi32 - 1, y)) * 0.5;
                    ++seam_g_cnt;
                }
            }
            for (int64_t d = 16; d <= 48; d += 2) {
                const int64_t xo = sx - dir_in * d;
                const int64_t xi = sx + dir_in * d;
                if (xo >= 1 && xo + 1 < w64) {
                    const int32_t xo32 = static_cast<int32_t>(xo);
                    ref_g_sum += std::fabs(read_srgb_lum(h_comp, xo32 + 1, y) - read_srgb_lum(h_comp, xo32 - 1, y)) * 0.5;
                    ++ref_g_cnt;
                    if ((y & 1) == 0) eval_hh1(xo32, y, hh_out);
                }
                if (xi >= 1 && xi + 1 < w64) {
                    const int32_t xi32 = static_cast<int32_t>(xi);
                    ref_g_sum += std::fabs(read_srgb_lum(h_comp, xi32 + 1, y) - read_srgb_lum(h_comp, xi32 - 1, y)) * 0.5;
                    ++ref_g_cnt;
                    if ((y & 1) == 0) eval_hh1(xi32, y, hh_in);
                }
            }
            if (sx - 4 >= 1 && sx + 4 < w64) {
                const int32_t s32 = static_cast<int32_t>(sx);
                const float g1x = read_srgb_lum(h_comp, s32 - 2, y) - read_srgb_lum(h_comp, s32 - 4, y);
                const float g1y = read_srgb_lum(h_comp, s32 - 3, y + 1) - read_srgb_lum(h_comp, s32 - 3, y - 1);
                const float g2x = read_srgb_lum(h_comp, s32 + 4, y) - read_srgb_lum(h_comp, s32 + 2, y);
                const float g2y = read_srgb_lum(h_comp, s32 + 3, y + 1) - read_srgb_lum(h_comp, s32 + 3, y - 1);
                const float n1 = std::sqrt(g1x * g1x + g1y * g1y);
                const float n2 = std::sqrt(g2x * g2x + g2y * g2y);
                if (n1 > 0.06f && n2 > 0.06f) {
                    eac_sum += (g1x * g2x + g1y * g2y) / (n1 * n2);
                    ++eac_cnt;
                }
            }
        }
        /* Local 32-px vertical segments for deltaE mean / p90 */
        for (int32_t y0 = 0; y0 < h; y0 += 32) {
            const int32_t y1 = std::min(h, y0 + 32);
            double Lo=0,ao=0,bo=0,Li=0,ai=0,bi=0;
            int co=0, ci=0;
            for (int32_t y = y0; y < y1; ++y) {
                for (int64_t d = 4; d <= 20; ++d) {
                    const int64_t xo = sx - dir_in * d;
                    const int64_t xi = sx + dir_in * d;
                    if (xo >= 0 && xo < w64) {
                        float r,g,b,L,a,ob;
                        read_lin(h_comp, static_cast<int32_t>(xo), y, r, g, b);
                        lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Lo += L; ao += a; bo += ob; ++co;
                    }
                    if (xi >= 0 && xi < w64) {
                        float r,g,b,L,a,ob;
                        read_lin(h_comp, static_cast<int32_t>(xi), y, r, g, b);
                        lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Li += L; ai += a; bi += ob; ++ci;
                    }
                }
            }
            if (co > 0 && ci > 0) {
                const double dL = (Li / ci) - (Lo / co);
                const double da = (ai / ci) - (ao / co);
                const double db = (bi / ci) - (bo / co);
                de_segs.push_back(static_cast<float>(100.0 * std::sqrt(dL * dL + da * da + db * db)));
            }
        }
    };

    auto eval_horiz_seam = [&](int64_t sy, int64_t dir_in) {
        const int64_t h64 = static_cast<int64_t>(h);
        for (int32_t x = 2; x < w - 2; ++x) {
            for (int64_t d = -2; d <= 2; ++d) {
                const int64_t y = sy + d;
                if (y >= 1 && y + 1 < h64) {
                    const int32_t yi32 = static_cast<int32_t>(y);
                    seam_g_sum += std::fabs(read_srgb_lum(h_comp, x, yi32 + 1) - read_srgb_lum(h_comp, x, yi32 - 1)) * 0.5;
                    ++seam_g_cnt;
                }
            }
            for (int64_t d = 16; d <= 48; d += 2) {
                const int64_t yo = sy - dir_in * d;
                const int64_t yi = sy + dir_in * d;
                if (yo >= 1 && yo + 1 < h64) {
                    const int32_t yo32 = static_cast<int32_t>(yo);
                    ref_g_sum += std::fabs(read_srgb_lum(h_comp, x, yo32 + 1) - read_srgb_lum(h_comp, x, yo32 - 1)) * 0.5;
                    ++ref_g_cnt;
                    if ((x & 1) == 0) eval_hh1(x, yo32, hh_out);
                }
                if (yi >= 1 && yi + 1 < h64) {
                    const int32_t yi32 = static_cast<int32_t>(yi);
                    ref_g_sum += std::fabs(read_srgb_lum(h_comp, x, yi32 + 1) - read_srgb_lum(h_comp, x, yi32 - 1)) * 0.5;
                    ++ref_g_cnt;
                    if ((x & 1) == 0) eval_hh1(x, yi32, hh_in);
                }
            }
        }
        for (int32_t x0 = 0; x0 < w; x0 += 32) {
            const int32_t x1 = std::min(w, x0 + 32);
            double Lo=0,ao=0,bo=0,Li=0,ai=0,bi=0;
            int co=0, ci=0;
            for (int32_t x = x0; x < x1; ++x) {
                for (int64_t d = 4; d <= 20; ++d) {
                    const int64_t yo = sy - dir_in * d;
                    const int64_t yi = sy + dir_in * d;
                    if (yo >= 0 && yo < h64) {
                        float r,g,b,L,a,ob;
                        read_lin(h_comp, x, static_cast<int32_t>(yo), r, g, b);
                        lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Lo += L; ao += a; bo += ob; ++co;
                    }
                    if (yi >= 0 && yi < h64) {
                        float r,g,b,L,a,ob;
                        read_lin(h_comp, x, static_cast<int32_t>(yi), r, g, b);
                        lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Li += L; ai += a; bi += ob; ++ci;
                    }
                }
            }
            if (co > 0 && ci > 0) {
                const double dL = (Li / ci) - (Lo / co);
                const double da = (ai / ci) - (ao / co);
                const double db = (bi / ci) - (bo / co);
                de_segs.push_back(static_cast<float>(100.0 * std::sqrt(dL * dL + da * da + db * db)));
            }
        }
    };

    /* Compute reflected-border NCC on outpaint strips (<= 0.35 proves zero mirror-copy artifacts!). */
    auto mirror_ncc_vert = [&](int32_t sx, int32_t strip_w) -> float {
        const int32_t sw = std::min(strip_w, std::min(sx, w - sx));
        if (sw < 16) return 0.0f;
        double sa=0, sb=0, saa=0, sbb=0, sab=0;
        size_t n = 0;
        for (int32_t y = 0; y < h; y += 2) {
            for (int32_t d = 0; d < sw; d += 2) {
                const double va = read_srgb_lum(h_comp, sx - 1 - d, y);
                const double vb = read_srgb_lum(h_comp, sx + d, y);
                sa += va; sb += vb; saa += va*va; sbb += vb*vb; sab += va*vb; ++n;
            }
        }
        if (n < 16) return 0.0f;
        const double inv = 1.0 / static_cast<double>(n);
        const double cov = sab * inv - (sa * inv) * (sb * inv);
        const double va = saa * inv - (sa * inv) * (sa * inv);
        const double vb = sbb * inv - (sb * inv) * (sb * inv);
        const double den = std::sqrt(std::max(va * vb, 1.0e-12));
        return static_cast<float>(std::max(-1.0, std::min(1.0, cov / den)));
    };

    float max_ncc = 0.0f;
    if (pl > 0 || pr > 0 || pt > 0 || pb > 0) {
        if (pl > 0) { eval_vert_seam(pl, -1); max_ncc = std::max(max_ncc, mirror_ncc_vert(pl, std::min(pl, 128))); }
        if (pr > 0) { eval_vert_seam(w - pr, +1); max_ncc = std::max(max_ncc, mirror_ncc_vert(w - pr, std::min(pr, 128))); }
        if (pt > 0) eval_horiz_seam(pt, -1);
        if (pb > 0) eval_horiz_seam(h - pb, +1);
    } else {
        /* Generic closed-mask seam evaluation around mask transition crossings (0.5 contour). */
        double Lo=0,ao=0,bo=0,Li=0,ai=0,bi=0;
        size_t co=0, ci=0;
        for (int32_t y = 1; y < h - 1; ++y) {
            for (int32_t x = 1; x < w - 1; ++x) {
                const float mc = std::isfinite(h_mask[static_cast<size_t>(y)*w+x]) ? h_mask[static_cast<size_t>(y)*w+x] : 0.0f;
                const float gx = read_srgb_lum(h_comp, x + 1, y) - read_srgb_lum(h_comp, x - 1, y);
                const float gy = read_srgb_lum(h_comp, x, y + 1) - read_srgb_lum(h_comp, x, y - 1);
                const double gm = 0.5 * std::sqrt(gx * gx + gy * gy);
                const float ml = std::isfinite(h_mask[static_cast<size_t>(y)*w+x-1]) ? h_mask[static_cast<size_t>(y)*w+x-1] : 0.0f;
                const float mr = std::isfinite(h_mask[static_cast<size_t>(y)*w+x+1]) ? h_mask[static_cast<size_t>(y)*w+x+1] : 0.0f;
                const float mt = std::isfinite(h_mask[static_cast<size_t>(y-1)*w+x]) ? h_mask[static_cast<size_t>(y-1)*w+x] : 0.0f;
                const float mb = std::isfinite(h_mask[static_cast<size_t>(y+1)*w+x]) ? h_mask[static_cast<size_t>(y+1)*w+x] : 0.0f;
                const bool near_seam = (mc > 0.0f && (ml <= 0.0f || mr <= 0.0f || mt <= 0.0f || mb <= 0.0f)) ||
                                       (mc >= 0.35f && mc <= 0.65f);
                if (near_seam) {
                    seam_g_sum += gm; ++seam_g_cnt;
                } else {
                    ref_g_sum += gm; ++ref_g_cnt;
                }
                if ((x & 3) == 0 && (y & 3) == 0) {
                    if (mc <= 0.0f) {
                        eval_hh1(x, y, hh_out);
                        float r,g,b,L,a,ob; read_lin(h_comp, x, y, r, g, b); lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Lo += L; ao += a; bo += ob; ++co;
                    } else if (mc >= 0.99f) {
                        eval_hh1(x, y, hh_in);
                        float r,g,b,L,a,ob; read_lin(h_comp, x, y, r, g, b); lin_rgb_to_oklab(r, g, b, L, a, ob);
                        Li += L; ai += a; bi += ob; ++ci;
                    }
                }
            }
        }
        if (co > 0 && ci > 0) {
            const double dL = (Li / ci) - (Lo / co);
            const double da = (ai / ci) - (ao / co);
            const double db = (bi / ci) - (bo / co);
            de_segs.push_back(static_cast<float>(100.0 * std::sqrt(dL * dL + da * da + db * db)));
        }
    }

    const double sm_mean = (seam_g_cnt > 0u) ? (seam_g_sum / static_cast<double>(seam_g_cnt)) : 0.0;
    const double rf_mean = (ref_g_cnt  > 0u) ? (ref_g_sum  / static_cast<double>(ref_g_cnt))  : 0.0;
    m.sgr = (rf_mean > 1.0e-5) ? static_cast<float>(sm_mean / rf_mean) : ((sm_mean <= 1.0e-5) ? 1.0f : 99.0f);
    m.eac_cos = (eac_cnt > 0u) ? static_cast<float>(eac_sum / static_cast<double>(eac_cnt)) : 1.0f;
    m.ncc_mirror = max_ncc;

    if (!de_segs.empty()) {
        double ds = 0.0;
        for (float v : de_segs) ds += v;
        m.delta_e_mean = static_cast<float>(ds / static_cast<double>(de_segs.size()));
        std::sort(de_segs.begin(), de_segs.end());
        const size_t p90_i = std::min(de_segs.size() - 1u, (de_segs.size() * 9u) / 10u);
        m.delta_e_p90 = de_segs[p90_i];
    } else {
        m.delta_e_mean = 0.0f;
        m.delta_e_p90 = 0.0f;
    }

    auto med_of = [](std::vector<float>& v) -> float {
        if (v.size() < 16u) return 0.0f;
        const size_t mid = v.size() >> 1u;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
        return v[mid];
    };
    const float mo = med_of(hh_out);
    const float mi = med_of(hh_in);
    m.hf_ratio = (mo > 1.0e-6f && mi > 0.0f) ? (mi / mo) : 1.0f;
}

} /* anonymous namespace */

/* ===================================================================================================================
 * A. MUFU math helpers (internal linkage => zero new external T symbols).
 * =========================================================================================== */

static __device__ __forceinline__ float srgb_to_lin_sol(float c) {
    if (c <= 0.0f) return c;
    if (c <= 0.04045f) return c * (1.0f / 12.92f);
    if (c > 1.0f) return c; /* Preserve linear HDR > 1.0 */
    const float t = (c + 0.055f) * (1.0f / 1.055f);
    return (t * t) * exp2f(0.4f * __log2f(t));
}

static __device__ __forceinline__ float lin_to_srgb_sol(float c) {
    if (c <= 0.0f) return c;
    if (c <= 0.0031308f) return c * 12.92f;
    if (c > 1.0f) return c;
    return fmaf(1.055f, exp2f((1.0f / 2.4f) * __log2f(c)), -0.055f);
}

/* One Newton step on y^3 = x seeded by the MUFU log2/exp2 cube root. */
static __device__ __forceinline__ float cbrt_sol(float x) {
    if (!(x > 0.0f)) return 0.0f;
    const float y = exp2f((1.0f / 3.0f) * __log2f(x));
    const float y3 = y * y * y;
    return y * (y3 + 2.0f * x) / (2.0f * y3 + x);
}

static __device__ __forceinline__ void oklab_to_lin_rgb_sol(
    float L, float a, float ob, float& r, float& g, float& b)
{
    const float l_ = fmaxf(L + 0.3963377774f * a + 0.2158037573f * ob, 0.0f);
    const float m_ = fmaxf(L - 0.1055613458f * a - 0.0638541728f * ob, 0.0f);
    const float s_ = fmaxf(L - 0.0894841775f * a - 1.2914855480f * ob, 0.0f);
    const float l = l_ * l_ * l_;
    const float m = m_ * m_ * m_;
    const float s = s_ * s_ * s_;
    r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

static __device__ __forceinline__ void lin_rgb_to_oklab_sol(
    float r, float g, float b, float& L, float& a, float& ob)
{
    const float l = fmaxf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b, 0.0f);
    const float m = fmaxf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b, 0.0f);
    const float s = fmaxf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b, 0.0f);
    const float l_ = cbrt_sol(l);
    const float m_ = cbrt_sol(m);
    const float s_ = cbrt_sol(s);
    L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    a  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    ob = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ __forceinline__ float f16_u16_to_f32_safe(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    return clamp_f16_safe(__half2float(__half(hr)), 0.0f);
}

/* ===================================================================================================================
 * B. Vectorized FP16 -> FP32 RGB bridge and FP32 -> FP16 finalize.
 * =========================================================================================== */

template <bool kToLin>
static __global__ void edit_f16_to_f32_rgb_sol_kernel(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n_px)
{
    const int64_t n_el   = n_px * 3LL;
    const int64_t n_vec  = n_el >> 2;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool vec_ok = ((reinterpret_cast<std::uintptr_t>(src) & 7u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (vec_ok) {
        for (int64_t v = tid; v < n_vec; v += stride) {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(src) + v);
            float4 o;
            o.x = f16_u16_to_f32_safe(static_cast<uint16_t>(q.x & 0xFFFFu));
            o.y = f16_u16_to_f32_safe(static_cast<uint16_t>((q.x >> 16u) & 0xFFFFu));
            o.z = f16_u16_to_f32_safe(static_cast<uint16_t>(q.y & 0xFFFFu));
            o.w = f16_u16_to_f32_safe(static_cast<uint16_t>((q.y >> 16u) & 0xFFFFu));
            if (kToLin) {
                o.x = srgb_to_lin_sol(o.x);
                o.y = srgb_to_lin_sol(o.y);
                o.z = srgb_to_lin_sol(o.z);
                o.w = srgb_to_lin_sol(o.w);
            }
            reinterpret_cast<float4*>(dst)[v] = o;
        }
        const int64_t tail_base = n_vec << 2;
        const int64_t rem = n_el - tail_base;
        if (tid < rem) {
            const int64_t i = tail_base + tid;
            float v = f16_u16_to_f32_safe(src[i]);
            if (kToLin) v = srgb_to_lin_sol(v);
            dst[i] = v;
        }
        return;
    }
    for (int64_t i = tid; i < n_el; i += stride) {
        float v = f16_u16_to_f32_safe(src[i]);
        if (kToLin) v = srgb_to_lin_sol(v);
        dst[i] = v;
    }
}

template <bool kToSrgb>
static __global__ void edit_pyr_finalize_f16_sol_kernel(
    const uint16_t* base_u16,
    const float* __restrict__ rec_f32,
    const float* __restrict__ raw_mask,
    uint16_t* out_u16,
    int64_t n_px)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float rm = __ldg(raw_mask + i);
        const int64_t o = i * 3LL;
        if (!isfinite(rm) || !(rm > 0.0f)) {
            /* STRICT 0-ULP bit-exact lock! */
            out_u16[o + 0] = base_u16[o + 0];
            out_u16[o + 1] = base_u16[o + 1];
            out_u16[o + 2] = base_u16[o + 2];
        } else {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float v = __ldg(rec_f32 + o + c);
                if (!isfinite(v)) {
                    out_u16[o + c] = base_u16[o + c];
                } else {
                    out_u16[o + c] = store_f16_bits(kToSrgb ? lin_to_srgb_sol(fmaxf(v, 0.0f)) : v);
                }
            }
        }
    }
}

/* ===================================================================================================================
 * C. SMEM weight-cached separable mask dilate / Gaussian feather + outpaint pad blur.
 * =========================================================================================== */

static __global__ void edit_mask_dilate_h_sol_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad)
{
    __shared__ float row_s[768]; /* 256 + 2*256 (dilate_px <= 256) */
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 256;
    const int32_t y  = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t n_tile = 256 + 2 * rad;
    for (int32_t i = tid; i < n_tile; i += 256) {
        const int32_t sx = max(0, min(w - 1, x0 - rad + i));
        row_s[i] = clamp01_safe(__ldg(in_m + static_cast<int64_t>(y) * w + sx));
    }
    __syncthreads();
    const int32_t lx = tid;
    if (x0 + lx >= w) return;
    const int32_t c = lx + rad;
    float mx = row_s[c];
    for (int32_t d = 1; d <= rad; ++d) {
        mx = fmaxf(mx, row_s[c - d]);
        mx = fmaxf(mx, row_s[c + d]);
        if (mx >= 1.0f) break;
    }
    out_m[static_cast<int64_t>(y) * w + x0 + lx] = mx;
}

static __global__ void edit_mask_dilate_v_sol_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad)
{
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 32 + tx;
    if (rad <= 128) {
        extern __shared__ float tile[]; /* 32 * (32 + 2*rad) */
        const int32_t TR = 32 + 2 * rad;
        for (int32_t i = tid; i < 32 * TR; i += 256) {
            const int32_t r = i >> 5;
            const int32_t c = i & 31;
            const int32_t sy = max(0, min(h - 1, y0 - rad + r));
            const int32_t sx = max(0, min(w - 1, x0 + c));
            tile[r * 32 + c] = clamp01_safe(__ldg(in_m + static_cast<int64_t>(sy) * w + sx));
        }
        __syncthreads();
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            const int32_t oy = ty + 8 * k;
            const int32_t y = y0 + oy;
            if (y >= h) continue;
            const int32_t rc = oy + rad;
            float mx = tile[rc * 32 + tx];
            for (int32_t d = 1; d <= rad; ++d) {
                mx = fmaxf(mx, tile[(rc - d) * 32 + tx]);
                mx = fmaxf(mx, tile[(rc + d) * 32 + tx]);
                if (mx >= 1.0f) break;
            }
            if (x0 + tx < w) out_m[static_cast<int64_t>(y) * w + x0 + tx] = mx;
        }
        return;
    }
    /* Clean __ldg fallback for rad > 128. */
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const int32_t y = y0 + ty + 8 * k;
        if (y >= h || x0 + tx >= w) continue;
        float mx = 0.0f;
        for (int32_t d = -rad; d <= rad; ++d) {
            const int32_t sy = max(0, min(h - 1, y + d));
            mx = fmaxf(mx, clamp01_safe(__ldg(in_m + static_cast<int64_t>(sy) * w + x0 + tx)));
            if (mx >= 1.0f) break;
        }
        out_m[static_cast<int64_t>(y) * w + x0 + tx] = mx;
    }
}

static __global__ void edit_mask_gauss_h_sol_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad, float inv_2sig2)
{
    __shared__ float w_s[129];
    __shared__ float inv_ws;
    __shared__ float row_s[512]; /* 256 + 2*128 */
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 256;
    const int32_t y  = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid <= rad) w_s[tid] = __expf(-static_cast<float>(tid * tid) * inv_2sig2);
    __syncthreads();
    if (tid == 0) {
        float s = w_s[0];
        for (int32_t d = 1; d <= rad; ++d) s += 2.0f * w_s[d];
        inv_ws = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();
    const int32_t n_tile = 256 + 2 * rad;
    for (int32_t i = tid; i < n_tile; i += 256) {
        const int32_t sx = max(0, min(w - 1, x0 - rad + i));
        row_s[i] = clamp01_safe(__ldg(in_m + static_cast<int64_t>(y) * w + sx));
    }
    __syncthreads();
    const int32_t lx = tid;
    if (x0 + lx >= w) return;
    const int32_t c = lx + rad;
    float acc = w_s[0] * row_s[c];
    for (int32_t d = 1; d <= rad; ++d) acc += w_s[d] * (row_s[c - d] + row_s[c + d]);
    out_m[static_cast<int64_t>(y) * w + x0 + lx] = clamp01_safe(acc * inv_ws);
}

static __global__ void edit_mask_gauss_v_sol_kernel(
    const float* __restrict__ in_m, float* __restrict__ out_m,
    int32_t w, int32_t h, int32_t rad, float inv_2sig2)
{
    __shared__ float w_s[129];
    __shared__ float inv_ws;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 32 + tx;
    if (tid <= rad) w_s[tid] = __expf(-static_cast<float>(tid * tid) * inv_2sig2);
    __syncthreads();
    if (tid == 0) {
        float s = w_s[0];
        for (int32_t d = 1; d <= rad; ++d) s += 2.0f * w_s[d];
        inv_ws = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();
    extern __shared__ float tile[]; /* 32 * (32 + 2*rad) dynamic floats */
    const int32_t TR = 32 + 2 * rad;
    for (int32_t i = tid; i < 32 * TR; i += 256) {
        const int32_t r = i >> 5;
        const int32_t c = i & 31;
        const int32_t sy = max(0, min(h - 1, y0 - rad + r));
        const int32_t sx = max(0, min(w - 1, x0 + c));
        tile[r * 32 + c] = clamp01_safe(__ldg(in_m + static_cast<int64_t>(sy) * w + sx));
    }
    __syncthreads();
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const int32_t oy = ty + 8 * k;
        const int32_t y = y0 + oy;
        if (y >= h || x0 + tx >= w) continue;
        const int32_t rc = oy + rad;
        float acc = w_s[0] * tile[rc * 32 + tx];
        for (int32_t d = 1; d <= rad; ++d) acc += w_s[d] * (tile[(rc - d) * 32 + tx] + tile[(rc + d) * 32 + tx]);
        out_m[static_cast<int64_t>(y) * w + x0 + tx] = clamp01_safe(acc * inv_ws);
    }
}

static __global__ void edit_outpaint_blur_outside_h_sol_kernel(
    const float* __restrict__ in_rgb, float* __restrict__ out_rgb,
    int32_t out_w, int32_t out_h, int32_t rad, float inv_2sig2)
{
    __shared__ float w_s[65];
    __shared__ float inv_ws;
    __shared__ float tile[768]; /* planar 3 x 256 (rad <= 64 => span <= 256) */
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 128;
    const int32_t y  = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid <= rad) w_s[tid] = __expf(-static_cast<float>(tid * tid) * inv_2sig2);
    __syncthreads();
    if (tid == 0) {
        float s = w_s[0];
        for (int32_t d = 1; d <= rad; ++d) s += 2.0f * w_s[d];
        inv_ws = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();
    const int32_t span = 128 + 2 * rad;
    for (int32_t i = tid; i < span; i += 128) {
        const int32_t sx = max(0, min(out_w - 1, x0 - rad + i));
        const int64_t so = static_cast<int64_t>(y) * out_w * 3LL + sx * 3LL;
        tile[0 * 256 + i] = __ldg(in_rgb + so + 0);
        tile[1 * 256 + i] = __ldg(in_rgb + so + 1);
        tile[2 * 256 + i] = __ldg(in_rgb + so + 2);
    }
    __syncthreads();
    const int32_t lx = tid;
    if (x0 + lx >= out_w) return;
    const int32_t cc = lx + rad;
    float r = w_s[0] * tile[0 * 256 + cc];
    float g = w_s[0] * tile[1 * 256 + cc];
    float b = w_s[0] * tile[2 * 256 + cc];
    for (int32_t d = 1; d <= rad; ++d) {
        const float gw = w_s[d];
        r += gw * (tile[0 * 256 + cc - d] + tile[0 * 256 + cc + d]);
        g += gw * (tile[1 * 256 + cc - d] + tile[1 * 256 + cc + d]);
        b += gw * (tile[2 * 256 + cc - d] + tile[2 * 256 + cc + d]);
    }
    const int64_t doff = (static_cast<int64_t>(y) * out_w + x0 + lx) * 3LL;
    out_rgb[doff + 0] = r * inv_ws;
    out_rgb[doff + 1] = g * inv_ws;
    out_rgb[doff + 2] = b * inv_ws;
}

static __global__ void edit_outpaint_blur_outside_v_sol_kernel(
    const float* __restrict__ in_rgb, float* __restrict__ out_rgb,
    int32_t out_w, int32_t out_h, int32_t rad, float inv_2sig2)
{
    __shared__ float w_s[65];
    __shared__ float inv_ws;
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ty * 16 + tx;
    if (tid <= rad) w_s[tid] = __expf(-static_cast<float>(tid * tid) * inv_2sig2);
    __syncthreads();
    if (tid == 0) {
        float s = w_s[0];
        for (int32_t d = 1; d <= rad; ++d) s += 2.0f * w_s[d];
        inv_ws = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();
    extern __shared__ float tile[]; /* planar 3 x 16 x (32 + 2*rad), rad <= 64 => <= 30,720 B */
    const int32_t TR = 32 + 2 * rad;
    const int32_t plane = 16 * TR;
    for (int32_t i = tid; i < 3 * plane; i += 128) {
        const int32_t ch = i / plane;
        const int32_t rem = i - ch * plane;
        const int32_t r = rem >> 4;
        const int32_t c = rem & 15;
        const int32_t sy = max(0, min(out_h - 1, y0 - rad + r));
        const int32_t sx = max(0, min(out_w - 1, x0 + c));
        tile[ch * plane + r * 16 + c] =
            __ldg(in_rgb + (static_cast<int64_t>(sy) * out_w + sx) * 3LL + ch);
    }
    __syncthreads();
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const int32_t oy = ty + 8 * k;
        const int32_t y = y0 + oy;
        if (y >= out_h || x0 + tx >= out_w) continue;
        const int32_t rc = oy + rad;
        float r = w_s[0] * tile[0 * plane + rc * 16 + tx];
        float g = w_s[0] * tile[1 * plane + rc * 16 + tx];
        float b = w_s[0] * tile[2 * plane + rc * 16 + tx];
        for (int32_t d = 1; d <= rad; ++d) {
            const float gw = w_s[d];
            r += gw * (tile[0 * plane + (rc - d) * 16 + tx] + tile[0 * plane + (rc + d) * 16 + tx]);
            g += gw * (tile[1 * plane + (rc - d) * 16 + tx] + tile[1 * plane + (rc + d) * 16 + tx]);
            b += gw * (tile[2 * plane + (rc - d) * 16 + tx] + tile[2 * plane + (rc + d) * 16 + tx]);
        }
        const int64_t doff = (static_cast<int64_t>(y) * out_w + x0 + tx) * 3LL;
        out_rgb[doff + 0] = r * inv_ws;
        out_rgb[doff + 1] = g * inv_ws;
        out_rgb[doff + 2] = b * inv_ws;
    }
}

/* ===================================================================================================================
 * D. Fused single-pass SMEM 5-tap Burt-Adelson pyramid downsample (RGB + zero-anchored mask) and collapse.
 * =========================================================================================== */

static __global__ void edit_pyr_downsample_rgb_sol_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    __shared__ float s_in[20 * 36 * 3];
    __shared__ float s_hb[20 * 16 * 3];
    const int32_t dx0 = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t dy0 = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t lx = static_cast<int32_t>(threadIdx.x);
    const int32_t ly = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ly * 16 + lx;
    const int32_t colbase = dx0 * 2 - 2;
    const int32_t rowbase = dy0 * 2 - 2;
    if (sw >= 5 && sh >= 5 && colbase >= 0 && rowbase >= 0 &&
        colbase + 35 <= sw - 1 && rowbase + 19 <= sh - 1) {
        for (int32_t i = tid; i < 20 * 36; i += 128) {
            const int32_t r = i / 36;
            const int32_t c = i - r * 36;
            const int64_t so = static_cast<int64_t>(rowbase + r) * sw * 3LL + (colbase + c) * 3LL;
            s_in[(r * 36 + c) * 3 + 0] = src[so + 0];
            s_in[(r * 36 + c) * 3 + 1] = src[so + 1];
            s_in[(r * 36 + c) * 3 + 2] = src[so + 2];
        }
        __syncthreads();
        for (int32_t i = tid; i < 20 * 16; i += 128) {
            const int32_t r = i >> 4;
            const int32_t j = i & 15;
            const int32_t e = 2 * j + 2;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int32_t bi = (r * 36 + e) * 3 + c;
                s_hb[(r * 16 + j) * 3 + c] =
                    0.0625f * (s_in[bi - 6] + s_in[bi + 6])
                  + 0.2500f * (s_in[bi - 3] + s_in[bi + 3])
                  + 0.3750f *  s_in[bi];
            }
        }
        __syncthreads();
        const int32_t dx = dx0 + lx, dy = dy0 + ly;
        if (dx >= dw || dy >= dh) return;
        const int32_t ev = 2 * ly + 2;
        const int64_t doff = (static_cast<int64_t>(dy) * dw + dx) * 3LL;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int32_t b0 = ((ev - 2) * 16 + lx) * 3 + c;
            dst[doff + c] =
                0.0625f * (s_hb[b0] + s_hb[b0 + 192])
              + 0.2500f * (s_hb[b0 + 48] + s_hb[b0 + 144])
              + 0.3750f *  s_hb[b0 + 96];
        }
        return;
    }
    /* Exact border / tiny fallback: identical reflect-101 semantics to the legacy two-kernel pair. */
    const int32_t dx = dx0 + lx, dy = dy0 + ly;
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const int32_t xm2 = reflect101(sx - 2, sw);
    const int32_t xm1 = reflect101(sx - 1, sw);
    const int32_t xp1 = reflect101(sx + 1, sw);
    const int32_t xp2 = reflect101(sx + 2, sw);
    const int64_t doff = (static_cast<int64_t>(dy) * dw + dx) * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = -2; k <= 2; ++k) {
            const int32_t ry = reflect101(sy + k, sh);
            const int64_t ro = static_cast<int64_t>(ry) * sw * 3LL;
            const float hv =
                0.0625f * (src[ro + xm2 * 3LL + c] + src[ro + xp2 * 3LL + c])
              + 0.2500f * (src[ro + xm1 * 3LL + c] + src[ro + xp1 * 3LL + c])
              + 0.3750f *  src[ro + sx * 3LL + c];
            const float wt = (k == -2 || k == 2) ? 0.0625f : ((k == -1 || k == 1) ? 0.2500f : 0.3750f);
            acc += wt * hv;
        }
        dst[doff + c] = acc;
    }
}

static __global__ void edit_pyr_downsample_f32_sol_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int32_t sw, int32_t sh, int32_t dw, int32_t dh)
{
    __shared__ float s_in[20 * 36];
    __shared__ float s_hb[20 * 16];
    const int32_t dx0 = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t dy0 = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t lx = static_cast<int32_t>(threadIdx.x);
    const int32_t ly = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ly * 16 + lx;
    const int32_t colbase = dx0 * 2 - 2;
    const int32_t rowbase = dy0 * 2 - 2;
    if (sw >= 5 && sh >= 5 && colbase >= 0 && rowbase >= 0 &&
        colbase + 35 <= sw - 1 && rowbase + 19 <= sh - 1) {
        for (int32_t i = tid; i < 20 * 36; i += 128) {
            const int32_t r = i / 36;
            const int32_t c = i - r * 36;
            s_in[r * 36 + c] = src[static_cast<int64_t>(rowbase + r) * sw + (colbase + c)];
        }
        __syncthreads();
        for (int32_t i = tid; i < 20 * 16; i += 128) {
            const int32_t r = i >> 4;
            const int32_t j = i & 15;
            const int32_t e = 2 * j + 2;
            const int32_t bi = r * 36 + e;
            const float s0 = s_in[bi];
            s_hb[i] = (!(s0 > 0.0f)) ? 0.0f
                     : 0.0625f * (s_in[bi - 2] + s_in[bi + 2])
                     + 0.2500f * (s_in[bi - 1] + s_in[bi + 1])
                     + 0.3750f *  s0;
        }
        __syncthreads();
        const int32_t dx = dx0 + lx, dy = dy0 + ly;
        if (dx >= dw || dy >= dh) return;
        const int32_t ev = 2 * ly + 2;
        const float t0 = s_hb[ev * 16 + lx];
        dst[static_cast<int64_t>(dy) * dw + dx] = (!(t0 > 0.0f)) ? 0.0f
            : 0.0625f * (s_hb[(ev - 2) * 16 + lx] + s_hb[(ev + 2) * 16 + lx])
            + 0.2500f * (s_hb[(ev - 1) * 16 + lx] + s_hb[(ev + 1) * 16 + lx])
            + 0.3750f *  t0;
        return;
    }
    const int32_t dx = dx0 + lx, dy = dy0 + ly;
    if (dx >= dw || dy >= dh) return;
    const int32_t sx = min(sw - 1, dx * 2);
    const int32_t sy = min(sh - 1, dy * 2);
    const float s0 = src[static_cast<int64_t>(sy) * sw + sx];
    if (!(s0 > 0.0f)) {
        dst[static_cast<int64_t>(dy) * dw + dx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int k = -2; k <= 2; ++k) {
        const int32_t ry = reflect101(sy + k, sh);
        const float sm = src[static_cast<int64_t>(ry) * sw + reflect101(sx - 2, sw)];
        const float sm1 = src[static_cast<int64_t>(ry) * sw + reflect101(sx - 1, sw)];
        const float sp1 = src[static_cast<int64_t>(ry) * sw + reflect101(sx + 1, sw)];
        const float sp2 = src[static_cast<int64_t>(ry) * sw + reflect101(sx + 2, sw)];
        const float c0 = src[static_cast<int64_t>(ry) * sw + sx];
        const float hv = (!(c0 > 0.0f)) ? 0.0f
                       : 0.0625f * (sm + sp2) + 0.2500f * (sm1 + sp1) + 0.3750f * src[static_cast<int64_t>(ry) * sw + sx];
        const float wt = (k == -2 || k == 2) ? 0.0625f : ((k == -1 || k == 1) ? 0.2500f : 0.3750f);
        acc += wt * hv;
    }
    dst[static_cast<int64_t>(dy) * dw + dx] = acc;
}

static __device__ __forceinline__ float sample_up_collapse_tile(
    const float* __restrict__ tile, int32_t TR, int32_t TC,
    int32_t cby, int32_t cbx, int32_t cw, int32_t ch,
    int32_t fx, int32_t fy, int c)
{
    const float cx = 0.5f * static_cast<float>(fx);
    const float cy = 0.5f * static_cast<float>(fy);
    const int32_t x0 = static_cast<int32_t>(floorf(cx));
    const int32_t y0 = static_cast<int32_t>(floorf(cy));
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(cw - 1, x0));
    const int32_t ix1 = max(0, min(cw - 1, x0 + 1));
    const int32_t iy0 = max(0, min(ch - 1, y0));
    const int32_t iy1 = max(0, min(ch - 1, y0 + 1));
    const int32_t tx0 = max(0, min(TC - 1, ix0 - cbx));
    const int32_t tx1 = max(0, min(TC - 1, ix1 - cbx));
    const int32_t ty0 = max(0, min(TR - 1, iy0 - cby));
    const int32_t ty1 = max(0, min(TR - 1, iy1 - cby));
    return (1.0f - ty) * ((1.0f - tx) * tile[(ty0 * TC + tx0) * 3 + c]
                        +         tx  * tile[(ty0 * TC + tx1) * 3 + c])
         +         ty  * ((1.0f - tx) * tile[(ty1 * TC + tx0) * 3 + c]
                        +         tx  * tile[(ty1 * TC + tx1) * 3 + c]);
}

static __global__ void edit_pyr_collapse_step_sol_kernel(
    const float* __restrict__ gb_f, const float* __restrict__ ge_f,
    const float* __restrict__ gb_c, const float* __restrict__ ge_c,
    const float* __restrict__ rec_c, const float* __restrict__ gm_f,
    float* __restrict__ rec_f,
    int32_t fw, int32_t fh, int32_t cw, int32_t ch)
{
    constexpr int32_t TR = 8;
    constexpr int32_t TC = 12;
    __shared__ float t_gb[TR * TC * 3];
    __shared__ float t_ge[TR * TC * 3];
    __shared__ float t_rc[TR * TC * 3];
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 8;
    const int32_t lx = static_cast<int32_t>(threadIdx.x);
    const int32_t ly = static_cast<int32_t>(threadIdx.y);
    const int32_t tid = ly * 16 + lx;
    const int32_t cbx = max(0, (x0 >> 1) - 2);
    const int32_t cby = max(0, (y0 >> 1) - 2);
    for (int32_t i = tid; i < TR * TC; i += 128) {
        const int32_t r = i / TC;
        const int32_t c = i - r * TC;
        const int32_t sy = max(0, min(ch - 1, cby + r));
        const int32_t sx = max(0, min(cw - 1, cbx + c));
        const int64_t so = (static_cast<int64_t>(sy) * cw + sx) * 3LL;
        const int32_t ti = i * 3;
        t_gb[ti + 0] = __ldg(gb_c + so + 0);
        t_gb[ti + 1] = __ldg(gb_c + so + 1);
        t_gb[ti + 2] = __ldg(gb_c + so + 2);
        t_ge[ti + 0] = __ldg(ge_c + so + 0);
        t_ge[ti + 1] = __ldg(ge_c + so + 1);
        t_ge[ti + 2] = __ldg(ge_c + so + 2);
        t_rc[ti + 0] = __ldg(rec_c + so + 0);
        t_rc[ti + 1] = __ldg(rec_c + so + 1);
        t_rc[ti + 2] = __ldg(rec_c + so + 2);
    }
    __syncthreads();
    const int32_t x = x0 + lx, y = y0 + ly;
    if (x >= fw || y >= fh) return;
    const int64_t idx = static_cast<int64_t>(y) * fw + x;
    const float m = clamp01_safe(__ldg(gm_f + idx));
    const int64_t o = idx * 3LL;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float ub = sample_up_collapse_tile(t_gb, TR, TC, cby, cbx, cw, ch, x, y, c);
        const float ue = sample_up_collapse_tile(t_ge, TR, TC, cby, cbx, cw, ch, x, y, c);
        const float ur = sample_up_collapse_tile(t_rc, TR, TC, cby, cbx, cw, ch, x, y, c);
        const float lb = __ldg(gb_f + o + c) - ub;
        const float le = __ldg(ge_f + o + c) - ue;
        rec_f[o + c] = ur + fmaf(m, le - lb, lb);
    }
}

/* ===================================================================================================================
 * E. Coalesced JFA step + fused 3-step (4, 2, 1) SMEM ping-pong JFA.
 * =========================================================================================== */

static __global__ void edit_jfa_step_sol_kernel(
    const uint32_t* __restrict__ in_s, uint32_t* __restrict__ out_s,
    int32_t w, int32_t h, int32_t step)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    uint32_t best = __ldg(in_s + static_cast<int64_t>(y) * w + x);
    uint32_t best_d2 = 0xFFFFFFFFu;
    if (best != kNoSeed) {
        const int32_t dx = x - unpack_x(best);
        const int32_t dy = y - unpack_y(best);
        best_d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
    }
    #pragma unroll
    for (int oy = -1; oy <= 1; ++oy) {
        const int32_t ny = y + oy * step;
        if (ny < 0 || ny >= h) continue;
        const int64_t row = static_cast<int64_t>(ny) * w;
        #pragma unroll
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const int32_t nx = x + ox * step;
            if (nx < 0 || nx >= w) continue;
            const uint32_t cand = __ldg(in_s + row + nx);
            if (cand == kNoSeed) continue;
            const int32_t dx = x - unpack_x(cand);
            const int32_t dy = y - unpack_y(cand);
            const uint32_t d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
            if (d2 < best_d2) {
                best_d2 = d2;
                best = cand;
            }
        }
    }
    out_s[static_cast<int64_t>(y) * w + x] = best;
}

/* Tile-local JFA sweep over a fixed 30 x 46 halo buffer (OOB tile positions read as kNoSeed). */
static __device__ __forceinline__ uint32_t jfa_tile_step(
    const uint32_t* __restrict__ buf, int32_t r, int32_t c, int32_t step,
    int32_t rowbase, int32_t colbase)
{
    const int32_t sy = rowbase + r;
    const int32_t sx = colbase + c;
    uint32_t best = buf[r * 46 + c];
    uint32_t best_d2 = 0xFFFFFFFFu;
    if (best != kNoSeed) {
        const int32_t dx = sx - unpack_x(best);
        const int32_t dy = sy - unpack_y(best);
        best_d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
    }
    #pragma unroll
    for (int oy = -1; oy <= 1; ++oy) {
        const int32_t nr = r + oy * step;
        if (nr < 0 || nr >= 30) continue;
        #pragma unroll
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) continue;
            const int32_t nc = c + ox * step;
            if (nc < 0 || nc >= 46) continue;
            const uint32_t cand = buf[nr * 46 + nc];
            if (cand == kNoSeed) continue;
            const int32_t dx = sx - unpack_x(cand);
            const int32_t dy = sy - unpack_y(cand);
            const uint32_t d2 = static_cast<uint32_t>(dx * dx) + static_cast<uint32_t>(dy * dy);
            if (d2 < best_d2) {
                best_d2 = d2;
                best = cand;
            }
        }
    }
    return best;
}

static __global__ void edit_jfa_step421_fused_sol_kernel(
    const uint32_t* __restrict__ in_s, uint32_t* __restrict__ out_s,
    int32_t w, int32_t h)
{
    __shared__ uint32_t s0[30 * 46];
    __shared__ uint32_t s1[30 * 46];
    const int32_t x0 = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t y0 = static_cast<int32_t>(blockIdx.y) * 16;
    const int32_t tid = static_cast<int32_t>(threadIdx.y) * 32 + static_cast<int32_t>(threadIdx.x);
    const int32_t colbase = x0 - 7;
    const int32_t rowbase = y0 - 7;
    for (int32_t i = tid; i < 30 * 46; i += 256) {
        const int32_t r = i / 46;
        const int32_t c = i - r * 46;
        const int32_t sy = rowbase + r;
        const int32_t sx = colbase + c;
        s0[i] = (sx >= 0 && sx < w && sy >= 0 && sy < h)
                ? __ldg(in_s + static_cast<int64_t>(sy) * w + sx) : kNoSeed;
    }
    __syncthreads();
    /* pass 1: step = 4 -> writes tile [4..25] x [4..41] into s1 (OOB halo cells stay kNoSeed!) */
    for (int32_t i = tid; i < 22 * 38; i += 256) {
        const int32_t r = (i / 38) + 4;
        const int32_t c = (i % 38) + 4;
        const int32_t sy = rowbase + r;
        const int32_t sx = colbase + c;
        s1[r * 46 + c] = (sx >= 0 && sx < w && sy >= 0 && sy < h)
                       ? jfa_tile_step(s0, r, c, 4, rowbase, colbase) : kNoSeed;
    }
    __syncthreads();
    /* pass 2: step = 2 -> writes tile [6..23] x [6..39] into s0 (OOB halo cells stay kNoSeed!) */
    for (int32_t i = tid; i < 18 * 34; i += 256) {
        const int32_t r = (i / 34) + 6;
        const int32_t c = (i % 34) + 6;
        const int32_t sy = rowbase + r;
        const int32_t sx = colbase + c;
        s0[r * 46 + c] = (sx >= 0 && sx < w && sy >= 0 && sy < h)
                       ? jfa_tile_step(s1, r, c, 2, rowbase, colbase) : kNoSeed;
    }
    __syncthreads();
    /* pass 3: step = 1 -> writes tile [7..22] x [7..38] straight to the global seed buffer */
    for (int32_t i = tid; i < 16 * 32; i += 256) {
        const int32_t r = (i / 32) + 7;
        const int32_t c = (i % 32) + 7;
        const int32_t sy = rowbase + r;
        const int32_t sx = colbase + c;
        if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
            out_s[static_cast<int64_t>(sy) * w + sx] = jfa_tile_step(s0, r, c, 1, rowbase, colbase);
        }
    }
}

/* ===================================================================================================================
 * F. Packed checkerboard 100%-active multigrid RB-GS sweep (bit-exact 0-ULP vs legacy).
 * =========================================================================================== */

template <int kColor>
static __global__ void edit_mg_rbgs_sol_kernel(
    float* __restrict__ v,
    const float* __restrict__ rhs,
    const float* __restrict__ omega,
    const float* __restrict__ gam_h2,
    int32_t w, int32_t h, float sor_w)
{
    const int32_t hx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y  = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    const int32_t x = hx * 2 + ((y ^ kColor) & 1);
    if (x >= w || y >= h) return;
    const int64_t idx = static_cast<int64_t>(y) * w + x;
    if (!(__ldg(omega + idx) > 0.5f)) return;

    const int32_t xm = (x > 0) ? (x - 1) : x;
    const int32_t xp = (x + 1 < w) ? (x + 1) : x;
    const int32_t ym = (y > 0) ? (y - 1) : y;
    const int32_t yp = (y + 1 < h) ? (y + 1) : y;
    const float g = gam_h2 ? __ldg(gam_h2 + idx) : 0.0f;
    const float inv_diag = 1.0f / (4.0f + g);

    const int64_t o   = idx * 3LL;
    const int64_t ol  = (static_cast<int64_t>(y) * w + xm) * 3LL;
    const int64_t or_ = (static_cast<int64_t>(y) * w + xp) * 3LL;
    const int64_t ot  = (static_cast<int64_t>(ym) * w + x) * 3LL;
    const int64_t ob  = (static_cast<int64_t>(yp) * w + x) * 3LL;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float r = rhs ? __ldg(rhs + o + c) : 0.0f;
        const float nb = v[ol + c] + v[or_ + c] + v[ot + c] + v[ob + c];
        const float gs = (nb + r) * inv_diag;
        const float old_v = v[o + c];
        v[o + c] = fmaf(sor_w, gs - old_v, old_v);
    }
}

/* ===================================================================================================================
 * G. MUFU Halley OKLab stats / coarse binning / spatially-varying apply.
 * =========================================================================================== */

static __global__ void edit_oklab_stats_part_sol_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ sdist, int64_t n_px, float ring_px, float* __restrict__ red_out)
{
    __shared__ float smem[8][16];
    float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0,v8=0,v9=0,v10=0,v11=0,v12=0,v13=0,v14=0,v15=0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float in_ring = fminf(ring_px, 32.0f);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_px; i += stride) {
        const float sd = __ldg(sdist + i);
        if (sd <= 0.0f && sd >= -(ring_px - 1.0f)) {
            const int64_t o = i * 3LL;
            const float br = __ldg(base_lin + o), bg = __ldg(base_lin + o + 1), bb = __ldg(base_lin + o + 2);
            const float er = __ldg(edit_lin + o), eg = __ldg(edit_lin + o + 1), eb = __ldg(edit_lin + o + 2);
            if (fmaxf(br, fmaxf(bg, bb)) <= 1.5f && fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                float Lb, ab, ob, Le, ae, oe;
                lin_rgb_to_oklab_sol(br, bg, bb, Lb, ab, ob);
                lin_rgb_to_oklab_sol(er, eg, eb, Le, ae, oe);
                v0 += 1.0f;
                v1 += Lb; v2 += ab; v3 += ob;
                v4 += Le; v5 += ae; v6 += oe;
                v7 += Lb * Lb; v8 += Le * Le;
                v9 += fabsf(Lb - Le) + fabsf(ab - ae) + fabsf(ob - oe);
            }
        } else if (sd >= 1.0f && sd <= in_ring) {
            const int64_t o = i * 3LL;
            const float br = __ldg(base_lin + o), bg = __ldg(base_lin + o + 1), bb = __ldg(base_lin + o + 2);
            const float er = __ldg(edit_lin + o), eg = __ldg(edit_lin + o + 1), eb = __ldg(edit_lin + o + 2);
            if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                float Lb, ab, ob, Le, ae, oe;
                lin_rgb_to_oklab_sol(br, bg, bb, Lb, ab, ob);
                lin_rgb_to_oklab_sol(er, eg, eb, Le, ae, oe);
                v10 += 1.0f;
                v11 += Le; v12 += ae; v13 += oe;
                v14 += Le * Le;
                v15 += fabsf(Lb - Le) + fabsf(ab - ae) + fabsf(ob - oe);
            }
        }
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    #define FDIT_WRED(SLOT, VAL) do { \
        float t_ = (VAL); \
        t_ += __shfl_down_sync(0xFFFFFFFFu, t_, 16); \
        t_ += __shfl_down_sync(0xFFFFFFFFu, t_, 8); \
        t_ += __shfl_down_sync(0xFFFFFFFFu, t_, 4); \
        t_ += __shfl_down_sync(0xFFFFFFFFu, t_, 2); \
        t_ += __shfl_down_sync(0xFFFFFFFFu, t_, 1); \
        if (lane == 0) smem[warp][SLOT] = t_; \
    } while (0)
    FDIT_WRED(0, v0);   FDIT_WRED(1, v1);   FDIT_WRED(2, v2);   FDIT_WRED(3, v3);
    FDIT_WRED(4, v4);   FDIT_WRED(5, v5);   FDIT_WRED(6, v6);   FDIT_WRED(7, v7);
    FDIT_WRED(8, v8);   FDIT_WRED(9, v9);   FDIT_WRED(10, v10); FDIT_WRED(11, v11);
    FDIT_WRED(12, v12); FDIT_WRED(13, v13); FDIT_WRED(14, v14); FDIT_WRED(15, v15);
    #undef FDIT_WRED
    __syncthreads();
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (tid < 16) {
        float s = smem[0][tid] + smem[1][tid] + smem[2][tid] + smem[3][tid]
                + smem[4][tid] + smem[5][tid] + smem[6][tid] + smem[7][tid];
        red_out[static_cast<int32_t>(blockIdx.x) * 16 + tid] = s;
    }
}

static __global__ void edit_oklab_coarse_bin_sol_kernel(
    const float* __restrict__ base_lin, const float* __restrict__ edit_lin,
    const float* __restrict__ sdist, const float* __restrict__ stats,
    int32_t w, int32_t h, int32_t cw8, int32_t ch8, float ring_px,
    float* __restrict__ cmom)
{
    const int32_t gx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t gy = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (gx >= cw8 || gy >= ch8) return;
    const int mode = static_cast<int>(__ldg(stats) + 0.5f);
    const size_t plane = static_cast<size_t>(cw8) * static_cast<size_t>(ch8);
    const size_t cidx = static_cast<size_t>(gy) * static_cast<size_t>(cw8) + static_cast<size_t>(gx);
    if (mode == 0) {
        #pragma unroll
        for (int p = 0; p < 10; ++p) cmom[p * plane + cidx] = 0.0f;
        return;
    }
    const int32_t x0 = gx * 8, y0 = gy * 8;
    const int32_t x1 = min(w, x0 + 8), y1 = min(h, y0 + 8);
    const float in_ring = fminf(ring_px, 32.0f);
    float wb=0,sLb=0,sab=0,sbb=0,sLb2=0;
    float we=0,sLe=0,sae=0,sbe=0,sLe2=0;
    for (int32_t y = y0; y < y1; ++y) {
        const int64_t row = static_cast<int64_t>(y) * w;
        for (int32_t x = x0; x < x1; ++x) {
            const float sd = __ldg(sdist + row + x);
            const int64_t o = (row + x) * 3LL;
            if (sd <= 0.0f && sd >= -(ring_px - 1.0f)) {
                const float br = __ldg(base_lin + o), bg = __ldg(base_lin + o + 1), bb = __ldg(base_lin + o + 2);
                if (fmaxf(br, fmaxf(bg, bb)) <= 1.5f) {
                    float Lb, ab, ob;
                    lin_rgb_to_oklab_sol(br, bg, bb, Lb, ab, ob);
                    wb += 1.0f; sLb += Lb; sab += ab; sbb += ob; sLb2 += Lb * Lb;
                    if (mode == 1) {
                        const float er = __ldg(edit_lin + o), eg = __ldg(edit_lin + o + 1), eb = __ldg(edit_lin + o + 2);
                        if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                            float Le, ae, oe;
                            lin_rgb_to_oklab_sol(er, eg, eb, Le, ae, oe);
                            we += 1.0f; sLe += Le; sae += ae; sbe += oe; sLe2 += Le * Le;
                        }
                    }
                }
            } else if (mode == 2 && sd >= 1.0f && sd <= in_ring) {
                const float er = __ldg(edit_lin + o), eg = __ldg(edit_lin + o + 1), eb = __ldg(edit_lin + o + 2);
                if (fmaxf(er, fmaxf(eg, eb)) <= 1.5f) {
                    float Le, ae, oe;
                    lin_rgb_to_oklab_sol(er, eg, eb, Le, ae, oe);
                    we += 1.0f; sLe += Le; sae += ae; sbe += oe; sLe2 += Le * Le;
                }
            }
        }
    }
    cmom[0 * plane + cidx] = wb;
    cmom[1 * plane + cidx] = sLb;
    cmom[2 * plane + cidx] = sab;
    cmom[3 * plane + cidx] = sbb;
    cmom[4 * plane + cidx] = sLb2;
    cmom[5 * plane + cidx] = we;
    cmom[6 * plane + cidx] = sLe;
    cmom[7 * plane + cidx] = sae;
    cmom[8 * plane + cidx] = sbe;
    cmom[9 * plane + cidx] = sLe2;
}

static __global__ void edit_oklab_apply_match_sol_kernel(
    float* __restrict__ edit_lin,
    const float* __restrict__ sdist,
    const uint32_t* __restrict__ seeds,
    const float* __restrict__ cmom,
    const float* __restrict__ stats,
    int32_t w, int32_t h, int32_t cw8, int32_t ch8,
    float decay_px, float gain_min, float gain_max)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y) * static_cast<int32_t>(blockDim.y) + static_cast<int32_t>(threadIdx.y);
    if (x >= w || y >= h) return;
    const int mode = static_cast<int>(__ldg(stats) + 0.5f);
    if (mode == 0) return;

    const int64_t idx = static_cast<int64_t>(y) * w + x;
    const float sd = __ldg(sdist + idx);
    const float g_gain = __ldg(stats + 1);
    const float g_mLb = __ldg(stats + 2), g_mab = __ldg(stats + 3), g_mbb = __ldg(stats + 4);
    const float g_mLe = __ldg(stats + 5), g_mae = __ldg(stats + 6), g_mbe = __ldg(stats + 7);
    const float damp  = __ldg(stats + 8);

    float decay_w = 1.0f;
    if (sd > 0.0f && decay_px > 0.0f) {
        decay_w = __expf(-sd / decay_px);
    } else if (sd < 0.0f && mode == 2) {
        return; /* In adjacent-strip fallback do NOT alter edit outside mask! */
    }

    const uint32_t bseed = __ldg(seeds + idx);
    const int32_t bx = (bseed != kNoSeed) ? unpack_x(bseed) : x;
    const int32_t by = (bseed != kNoSeed) ? unpack_y(bseed) : y;
    const float fx = fminf(fmaxf((static_cast<float>(bx) + 0.5f) * 0.125f - 0.5f, 0.0f), static_cast<float>(cw8 - 1));
    const float fy = fminf(fmaxf((static_cast<float>(by) + 0.5f) * 0.125f - 0.5f, 0.0f), static_cast<float>(ch8 - 1));
    const int32_t gx0 = static_cast<int32_t>(floorf(fx));
    const int32_t gy0 = static_cast<int32_t>(floorf(fy));
    const int32_t gx1 = min(cw8 - 1, gx0 + 1);
    const int32_t gy1 = min(ch8 - 1, gy0 + 1);
    const float tx = fx - static_cast<float>(gx0);
    const float ty = fy - static_cast<float>(gy0);
    const size_t plane = static_cast<size_t>(cw8) * static_cast<size_t>(ch8);
    /* Hoist bilinear weights + the four corner offsets ONCE for every moment plane. */
    const size_t o00 = static_cast<size_t>(gy0) * cw8 + gx0;
    const size_t o10 = static_cast<size_t>(gy0) * cw8 + gx1;
    const size_t o01 = static_cast<size_t>(gy1) * cw8 + gx0;
    const size_t o11 = static_cast<size_t>(gy1) * cw8 + gx1;
    const float w00 = (1.0f - ty) * (1.0f - tx);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    auto samp = [&](int p) -> float {
        const float* sp = cmom + static_cast<size_t>(p) * plane;
        return w00 * __ldg(sp + o00) + w10 * __ldg(sp + o10)
             + w01 * __ldg(sp + o01) + w11 * __ldg(sp + o11);
    };

    const float prior = (mode == 1) ? 120.0f : 220.0f;
    const float s0_ = samp(0);
    const float s5_ = samp(5);
    const float s1_ = samp(1);
    const float s6_ = samp(6);
    const float wb = s0_;
    const float we = s5_;
    const float ib = 1.0f / (wb + prior);
    const float ie = 1.0f / (we + prior);
    const float mLb = (s1_ + prior * g_mLb) * ib;
    const float mab = (samp(2) + prior * g_mab) * ib;
    const float mbb = (samp(3) + prior * g_mbb) * ib;
    const float mLe = (s6_ + prior * g_mLe) * ie;
    const float mae = (samp(7) + prior * g_mae) * ie;
    const float mbe = (samp(8) + prior * g_mbe) * ie;

    float loc_gain = g_gain;
    if (wb > 64.0f && we > 64.0f) {
        const float mean_lb_raw = s1_ / wb;
        const float mean_le_raw = s6_ / we;
        const float sb = sqrtf(fmaxf(samp(4) / wb - mean_lb_raw * mean_lb_raw, 0.0f));
        const float se = sqrtf(fmaxf(samp(9) / we - mean_le_raw * mean_le_raw, 0.0f));
        if (sb > 0.02f && se > 0.02f) {
            const float alpha_g = fminf(fminf(wb, we) / (fminf(wb, we) + prior * 2.0f), 0.75f);
            const float hi_g = (mode == 2) ? fminf(gain_max, 1.25f) : gain_max;
            const float lo_g = (mode == 2) ? fminf(fmaxf(gain_min, 0.80f), hi_g) : gain_min;
            const float raw_g = fminf(fmaxf(sb / se, lo_g), hi_g);
            loc_gain = fmaf(alpha_g, raw_g - g_gain, g_gain);
        }
    }

    const int64_t o = idx * 3LL;
    const float er = edit_lin[o + 0], eg = edit_lin[o + 1], eb = edit_lin[o + 2];
    const float mx = fmaxf(er, fmaxf(eg, eb));
    const float mn = fminf(er, fminf(eg, eb));
    if (mx > 2.0f || mn < -0.25f) return; /* Leave extreme HDR highlights untouched */
    const float hdr_fade = (mx > 1.1f) ? clamp01_safe((2.0f - mx) / 0.9f) : 1.0f;
    const float w_eff = decay_w * hdr_fade * damp;

    float Le, ae, oe;
    lin_rgb_to_oklab_sol(fmaxf(er, 0.0f), fmaxf(eg, 0.0f), fmaxf(eb, 0.0f), Le, ae, oe);
    const float dL = (loc_gain - 1.0f) * (Le - mLe) + (mLb - mLe);
    const float da = (mab - mae);
    const float db = (mbb - mbe);
    const float nL = fminf(fmaxf(Le + w_eff * dL, 0.0f), 1.5f);
    const float na = ae + w_eff * da;
    const float nb = oe + w_eff * db;

    float nr, ng, nb_rgb;
    oklab_to_lin_rgb_sol(nL, na, nb, nr, ng, nb_rgb);
    edit_lin[o + 0] = clamp_f16_safe(fmaxf(nr, 0.0f), er);
    edit_lin[o + 1] = clamp_f16_safe(fmaxf(ng, 0.0f), eg);
    edit_lin[o + 2] = clamp_f16_safe(fmaxf(nb_rgb, 0.0f), eb);
}

/* ===================================================================================================================
 * H. Specialized crop/resize with all kCh channels accumulated in registers.
 * =========================================================================================== */

template <int kCh>
static __global__ void edit_crop_resize_f16_sol_kernel(
    const uint16_t* __restrict__ src,
    int32_t src_w, int32_t src_h,
    int32_t crop_x, int32_t crop_y, int32_t crop_w, int32_t crop_h,
    uint16_t* __restrict__ dst,
    int32_t dst_w, int32_t dst_h)
{
    const int32_t dx = static_cast<int32_t>(blockIdx.x) * 32 + static_cast<int32_t>(threadIdx.x);
    const int32_t dy = static_cast<int32_t>(blockIdx.y) * 8 + static_cast<int32_t>(threadIdx.y);
    if (dx >= dst_w || dy >= dst_h) return;

    const float sx_scale = static_cast<float>(crop_w) / static_cast<float>(dst_w);
    const float sy_scale = static_cast<float>(crop_h) / static_cast<float>(dst_h);
    const int64_t doff = (static_cast<int64_t>(dy) * dst_w + dx) * kCh;

    if (crop_w == dst_w && crop_h == dst_h) {
        const int32_t ix = max(0, min(src_w - 1, crop_x + dx));
        const int32_t iy = max(0, min(src_h - 1, crop_y + dy));
        const int64_t soff = (static_cast<int64_t>(iy) * src_w + ix) * kCh;
        #pragma unroll
        for (int32_t c = 0; c < kCh; ++c) dst[doff + c] = __ldg(src + soff + c);
        return;
    }

    if (sx_scale > 1.5f || sy_scale > 1.5f) {
        const int32_t x0 = max(0, min(src_w - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_x) + static_cast<float>(dx) * sx_scale))));
        const int32_t x1 = max(x0 + 1, min(src_w, static_cast<int32_t>(ceilf(static_cast<float>(crop_x) + static_cast<float>(dx + 1) * sx_scale))));
        const int32_t y0 = max(0, min(src_h - 1, static_cast<int32_t>(floorf(static_cast<float>(crop_y) + static_cast<float>(dy) * sy_scale))));
        const int32_t y1 = max(y0 + 1, min(src_h, static_cast<int32_t>(ceilf(static_cast<float>(crop_y) + static_cast<float>(dy + 1) * sy_scale))));
        const float inv = 1.0f / static_cast<float>((x1 - x0) * (y1 - y0));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t y = y0; y < y1; ++y) {
            const int64_t row = static_cast<int64_t>(y) * src_w;
            for (int32_t x = x0; x < x1; ++x) {
                const int64_t so = (row + x) * kCh;
                a0 += f16_u16_to_f32_safe(__ldg(src + so));
                if (kCh > 1) a1 += f16_u16_to_f32_safe(__ldg(src + so + 1));
                if (kCh > 2) a2 += f16_u16_to_f32_safe(__ldg(src + so + 2));
                if (kCh > 3) a3 += f16_u16_to_f32_safe(__ldg(src + so + 3));
            }
        }
        dst[doff] = store_f16_bits(a0 * inv);
        if (kCh > 1) dst[doff + 1] = store_f16_bits(a1 * inv);
        if (kCh > 2) dst[doff + 2] = store_f16_bits(a2 * inv);
        if (kCh > 3) dst[doff + 3] = store_f16_bits(a3 * inv);
        return;
    }

    const float fx = static_cast<float>(crop_x) + (static_cast<float>(dx) + 0.5f) * sx_scale - 0.5f;
    const float fy = static_cast<float>(crop_y) + (static_cast<float>(dy) + 0.5f) * sy_scale - 0.5f;
    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);
    const int32_t ix0 = max(0, min(src_w - 1, x0));
    const int32_t ix1 = max(0, min(src_w - 1, x0 + 1));
    const int32_t iy0 = max(0, min(src_h - 1, y0));
    const int32_t iy1 = max(0, min(src_h - 1, y0 + 1));
    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;
    const int64_t b00 = (static_cast<int64_t>(iy0) * src_w + ix0) * kCh;
    const int64_t b10 = (static_cast<int64_t>(iy0) * src_w + ix1) * kCh;
    const int64_t b01 = (static_cast<int64_t>(iy1) * src_w + ix0) * kCh;
    const int64_t b11 = (static_cast<int64_t>(iy1) * src_w + ix1) * kCh;
    float a0=0,f_a1=0,a2=0,a3=0;
    #pragma unroll
    for (int32_t c = 0; c < kCh; ++c) {
        const float v = w00 * f16_u16_to_f32_safe(__ldg(src + b00 + c))
                      + w10 * f16_u16_to_f32_safe(__ldg(src + b10 + c))
                      + w01 * f16_u16_to_f32_safe(__ldg(src + b01 + c))
                      + w11 * f16_u16_to_f32_safe(__ldg(src + b11 + c));
        if (c == 0) a0 = v; else if (c == 1) f_a1 = v; else if (c == 2) a2 = v; else a3 = v;
    }
    dst[doff] = store_f16_bits(a0);
    if (kCh > 1) dst[doff + 1] = store_f16_bits(f_a1);
    if (kCh > 2) dst[doff + 2] = store_f16_bits(a2);
    if (kCh > 3) dst[doff + 3] = store_f16_bits(a3);
}

extern "C" {

FDIT_API int32_t fdit_edit_plan_inpaint_roi(
    int32_t img_w,
    int32_t img_h,
    const float* mask_host_f32,
    float mask_threshold,
    int32_t target_res,
    float context_margin,
    int32_t align_px,
    FditEditRoi* out_roi)
{
    if (!mask_host_f32 || !out_roi || img_w <= 0 || img_h <= 0 || img_w > kMaxImgDim || img_h > kMaxImgDim)
        return -1;
    try {
        memset(out_roi, 0, sizeof(*out_roi));
        const float thr = (std::isfinite(mask_threshold) && mask_threshold > 0.0f) ? mask_threshold : 1e-4f;
        const int32_t align = (align_px > 0 && align_px <= 256) ? align_px : 16;
        const int32_t tgt = (target_res > 0 && target_res <= 8192) ? target_res : 1024;
        const bool auto_margin = !(std::isfinite(context_margin) && context_margin >= 0.0f);
        /* Phase E1-v2 default: 0.75f context margin (2.5x bbox!) instead of tight 0.35f. */
        const float margin = auto_margin ? 0.75f : std::min(context_margin, 4.0f);

        int32_t x0 = img_w, y0 = img_h, x1 = -1, y1 = -1;
        size_t active_px = 0u;
        for (int32_t y = 0; y < img_h; ++y) {
            const float* row = mask_host_f32 + static_cast<size_t>(y) * static_cast<size_t>(img_w);
            for (int32_t x = 0; x < img_w; ++x) {
                const float v = row[x];
                if (std::isfinite(v) && v >= thr) {
                    ++active_px;
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
            }
        }
        if (x1 < x0 || y1 < y0) {
            out_roi->has_mask = 0;
            return 0;
        }
        ++x1; ++y1;
        out_roi->has_mask = 1;
        out_roi->mask_x0 = x0;
        out_roi->mask_y0 = y0;
        out_roi->mask_x1 = x1;
        out_roi->mask_y1 = y1;

        const size_t total_px = static_cast<size_t>(img_w) * static_cast<size_t>(img_h);
        const int32_t bw = x1 - x0;
        const int32_t bh = y1 - y0;
        auto align_up_i = [align](int32_t v) { return ((v + align - 1) / align) * align; };
        auto align_dn_i = [align](int32_t v) { return (v / align) * align; };

        int32_t cw = 0, ch = 0, cx = 0, cy = 0;
        /* Full-frame fallback in auto mode when mask covers > 35% of image area! */
        if (auto_margin && static_cast<double>(active_px) > 0.35 * static_cast<double>(total_px)) {
            cw = (img_w >= align) ? align_dn_i(img_w) : img_w;
            ch = (img_h >= align) ? align_dn_i(img_h) : img_h;
            if (cw < bw || x1 > cw) cw = img_w;
            if (ch < bh || y1 > ch) ch = img_h;
            cx = (img_w - cw) / 2;
            cy = (img_h - ch) / 2;
            if (cx > x0 || cx + cw < x1) { cx = 0; cw = img_w; }
            if (cy > y0 || cy + ch < y1) { cy = 0; ch = img_h; }
        } else {
            const int32_t bmax = (bw > bh) ? bw : bh;
            const int32_t pad = std::max(align * 2, static_cast<int32_t>(ceilf(static_cast<float>(bmax) * margin)));
            cw = bw + 2 * pad;
            ch = bh + 2 * pad;

            if (cw > ch * 3) ch = std::min(img_h, (cw + 2) / 3);
            if (ch > cw * 3) cw = std::min(img_w, (ch + 2) / 3);

            const int32_t floor_side = auto_margin ? std::max(align * 8, 512) : (align * 8);
            const int32_t min_dim = (img_w >= align && img_h >= align)
                                        ? std::min(floor_side, std::min(img_w, img_h)) : align;
            if (cw < min_dim) cw = min_dim;
            if (ch < min_dim) ch = min_dim;

            cw = align_up_i(cw);
            ch = align_up_i(ch);
            if (cw > img_w) cw = (img_w >= align) ? align_dn_i(img_w) : img_w;
            if (ch > img_h) ch = (img_h >= align) ? align_dn_i(img_h) : img_h;
            if (cw <= 0) cw = img_w;
            if (ch <= 0) ch = img_h;
            if (cw < bw) cw = img_w;
            if (ch < bh) ch = img_h;

            cx = (x0 + x1 - cw) / 2;
            cy = (y0 + y1 - ch) / 2;
            if (cx < 0) cx = 0;
            if (cy < 0) cy = 0;
            if (cx + cw > img_w) cx = img_w - cw;
            if (cy + ch > img_h) cy = img_h - ch;
            if (img_w >= align && cw < img_w) {
                const int32_t ax = (cx / align) * align;
                if (ax <= x0 && ax + cw >= x1 && ax + cw <= img_w) cx = ax;
            }
            if (img_h >= align && ch < img_h) {
                const int32_t ay = (cy / align) * align;
                if (ay <= y0 && ay + ch >= y1 && ay + ch <= img_h) cy = ay;
            }
        }

        const double aspect = static_cast<double>(cw) / static_cast<double>(ch);
        const double area = static_cast<double>(tgt) * static_cast<double>(tgt);
        const int32_t max_aligned = std::max(align, align_dn_i(kMaxImgDim));
        const double max_d = static_cast<double>(max_aligned);
        int32_t ww = align_up_i(std::max(align, static_cast<int32_t>(llround(std::min(sqrt(area * aspect), max_d)))));
        int32_t wh = align_up_i(std::max(align, static_cast<int32_t>(llround(std::min(sqrt(area / aspect), max_d)))));
        ww = std::min(ww, max_aligned);
        wh = std::min(wh, max_aligned);

        out_roi->crop_x = cx;
        out_roi->crop_y = cy;
        out_roi->crop_w = cw;
        out_roi->crop_h = ch;
        out_roi->work_w = ww;
        out_roi->work_h = wh;
        out_roi->scale_x = static_cast<float>(ww) / static_cast<float>(cw);
        out_roi->scale_y = static_cast<float>(wh) / static_cast<float>(ch);
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_crop_resize_f16(
    const void* src_f16,
    int32_t src_w, int32_t src_h, int32_t channels,
    int32_t crop_x, int32_t crop_y, int32_t crop_w, int32_t crop_h,
    void* dst_f16, int32_t dst_w, int32_t dst_h,
    cudaStream_t stream)
{
    if (!src_f16 || !dst_f16) return -1;
    if (!is_aligned(src_f16, 2u) || !is_aligned(dst_f16, 2u)) return -2;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
        src_w > kMaxImgDim || src_h > kMaxImgDim || dst_w > kMaxImgDim || dst_h > kMaxImgDim) return -2;
    if (channels != 1 && channels != 3 && channels != 4) return -2;
    if (crop_x < 0 || crop_y < 0 || crop_w <= 0 || crop_h <= 0 ||
        crop_x > src_w || crop_w > src_w - crop_x ||
        crop_y > src_h || crop_h > src_h - crop_y) return -2;
    const size_t sb = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * static_cast<size_t>(channels) * 2u;
    const size_t db = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * static_cast<size_t>(channels) * 2u;
    if (ptr_ranges_overlap(src_f16, sb, dst_f16, db)) return -2;
    try {
        if (!fdit_edit_ops_use_legacy()) {
            const dim3 gs(static_cast<uint32_t>((dst_w + 31) / 32), static_cast<uint32_t>((dst_h + 7) / 8));
            const dim3 bs(32, 8);
            if (channels == 1) {
                edit_crop_resize_f16_sol_kernel<1><<<gs, bs, 0, stream>>>(
                    static_cast<const uint16_t*>(src_f16), src_w, src_h,
                    crop_x, crop_y, crop_w, crop_h,
                    static_cast<uint16_t*>(dst_f16), dst_w, dst_h);
            } else if (channels == 3) {
                edit_crop_resize_f16_sol_kernel<3><<<gs, bs, 0, stream>>>(
                    static_cast<const uint16_t*>(src_f16), src_w, src_h,
                    crop_x, crop_y, crop_w, crop_h,
                    static_cast<uint16_t*>(dst_f16), dst_w, dst_h);
            } else {
                edit_crop_resize_f16_sol_kernel<4><<<gs, bs, 0, stream>>>(
                    static_cast<const uint16_t*>(src_f16), src_w, src_h,
                    crop_x, crop_y, crop_w, crop_h,
                    static_cast<uint16_t*>(dst_f16), dst_w, dst_h);
            }
            return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
        }
        edit_crop_resize_f16_kernel<<<grid2d(dst_w, dst_h), dim3(16, 16), 0, stream>>>(
            static_cast<const uint16_t*>(src_f16), src_w, src_h, channels,
            crop_x, crop_y, crop_w, crop_h,
            static_cast<uint16_t*>(dst_f16), dst_w, dst_h);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_feather_mask_f32(
    const float* mask_in_f32,
    float* mask_out_f32,
    int32_t width, int32_t height,
    int32_t dilate_px, float feather_px,
    cudaStream_t stream)
{
    if (!mask_in_f32 || !mask_out_f32 || width <= 0 || height <= 0 ||
        width > kMaxImgDim || height > kMaxImgDim) return -1;
    if (!is_aligned(mask_in_f32, 4u) || !is_aligned(mask_out_f32, 4u)) return -2;
    if (dilate_px < 0 || dilate_px > 256 || !std::isfinite(feather_px) || feather_px < 0.0f) return -2;
    const size_t nb = static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(float);
    if (mask_in_f32 != mask_out_f32 && ptr_ranges_overlap(mask_in_f32, nb, mask_out_f32, nb)) return -2;
    try {
        const int64_t n_px = static_cast<int64_t>(width) * height;
        const int32_t g_rad = (feather_px > 0.25f)
            ? std::min(128, static_cast<int32_t>(ceilf(fminf(fminf(feather_px, 128.0f) * 1.2f, 128.0f))))
            : 0;
        if (dilate_px == 0 && g_rad == 0) {
            const uint32_t g = static_cast<uint32_t>(std::min<int64_t>((n_px + 255) / 256, 65535));
            edit_mask_sanitize_kernel<<<g, 256, 0, stream>>>(mask_in_f32, mask_out_f32, n_px);
            return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
        }
        DevBuf tmp;
        StreamSyncGuard guard{stream, false};
        if (tmp.alloc(nb) != cudaSuccess) return -3;
        float* tp = static_cast<float*>(tmp.ptr);
        const dim3 g2 = grid2d(width, height);
        const dim3 b2(16, 16);
        const float* cur_src = mask_in_f32;
        guard.armed = true;

        if (dilate_px > 0) {
            if (!fdit_edit_ops_use_legacy()) {
                const dim3 gh(static_cast<uint32_t>((width + 255) / 256), static_cast<uint32_t>(height));
                const dim3 bh(256, 1);
                const dim3 gv(static_cast<uint32_t>((width + 31) / 32), static_cast<uint32_t>((height + 31) / 32));
                const dim3 bv(32, 8);
                edit_mask_dilate_h_sol_kernel<<<gh, bh, 0, stream>>>(cur_src, tp, width, height, dilate_px);
                const size_t dsm = (dilate_px <= 128)
                    ? static_cast<size_t>(32) * static_cast<size_t>(32 + 2 * dilate_px) * sizeof(float) : 0u;
                edit_mask_dilate_v_sol_kernel<<<gv, bv, dsm, stream>>>(tp, mask_out_f32, width, height, dilate_px);
            } else {
                edit_mask_dilate_sep_kernel<false><<<g2, b2, 0, stream>>>(cur_src, tp, width, height, dilate_px);
                edit_mask_dilate_sep_kernel<true><<<g2, b2, 0, stream>>>(tp, mask_out_f32, width, height, dilate_px);
            }
            cur_src = mask_out_f32;
        }
        if (g_rad > 0) {
            const float sig = fmaxf(feather_px / 2.5f, 0.35f);
            const float inv_2s2 = 1.0f / (2.0f * sig * sig);
            if (!fdit_edit_ops_use_legacy()) {
                const dim3 gh(static_cast<uint32_t>((width + 255) / 256), static_cast<uint32_t>(height));
                const dim3 bh(256, 1);
                const dim3 gv(static_cast<uint32_t>((width + 31) / 32), static_cast<uint32_t>((height + 31) / 32));
                const dim3 bv(32, 8);
                const size_t dsm = static_cast<size_t>(32) * static_cast<size_t>(32 + 2 * g_rad) * sizeof(float);
                edit_mask_gauss_h_sol_kernel<<<gh, bh, 0, stream>>>(cur_src, tp, width, height, g_rad, inv_2s2);
                edit_mask_gauss_v_sol_kernel<<<gv, bv, dsm, stream>>>(tp, mask_out_f32, width, height, g_rad, inv_2s2);
            } else {
                edit_mask_gauss_sep_kernel<false><<<g2, b2, 0, stream>>>(cur_src, tp, width, height, g_rad, inv_2s2);
                edit_mask_gauss_sep_kernel<true><<<g2, b2, 0, stream>>>(tp, mask_out_f32, width, height, g_rad, inv_2s2);
            }
        }
        cudaError_t el = cudaGetLastError();
        cudaError_t es = cudaStreamSynchronize(stream);
        guard.disarm();
        return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_prepare_outpaint_f16(
    const void* src_rgb_f16,
    int32_t src_w, int32_t src_h,
    int32_t pad_l, int32_t pad_r, int32_t pad_t, int32_t pad_b,
    int32_t pad_mode,
    float solid_r, float solid_g, float solid_b,
    float feather_px, float blur_radius_px,
    void* dst_rgb_f16, float* dst_mask_f32,
    cudaStream_t stream)
{
    if (!src_rgb_f16 || !dst_rgb_f16 || src_rgb_f16 == dst_rgb_f16) return -1;
    if (!is_aligned(src_rgb_f16, 2u) || !is_aligned(dst_rgb_f16, 2u)) return -2;
    if (dst_mask_f32 && !is_aligned(dst_mask_f32, 4u)) return -2;
    if (src_w <= 0 || src_h <= 0 || pad_l < 0 || pad_r < 0 || pad_t < 0 || pad_b < 0) return -2;
    if (static_cast<int64_t>(src_w) + pad_l + pad_r > kMaxImgDim ||
        static_cast<int64_t>(src_h) + pad_t + pad_b > kMaxImgDim) return -2;
    if (pad_mode != FDIT_OUTPAINT_PAD_MIRROR_BLUR &&
        pad_mode != FDIT_OUTPAINT_PAD_SOLID &&
        pad_mode != FDIT_OUTPAINT_PAD_EDGE_HOLD &&
        pad_mode != FDIT_OUTPAINT_PAD_GRAY_808080 &&
        pad_mode != FDIT_OUTPAINT_PAD_HARMONIC) return -2;
    if (!std::isfinite(feather_px) || feather_px < 0.0f) return -2;

    const int32_t out_w = src_w + pad_l + pad_r;
    const int32_t out_h = src_h + pad_t + pad_b;
    const size_t sb = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u * 2u;
    const size_t db = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u * 2u;
    const size_t mb = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * sizeof(float);
    if (ptr_ranges_overlap(src_rgb_f16, sb, dst_rgb_f16, db)) return -2;
    if (dst_mask_f32 && (ptr_ranges_overlap(dst_mask_f32, mb, dst_rgb_f16, db) ||
                         ptr_ranges_overlap(dst_mask_f32, mb, src_rgb_f16, sb))) return -2;

    try {
        const float kGray = 128.0f / 255.0f;
        const uint16_t sr = host_f32_to_f16_bits(pad_mode == FDIT_OUTPAINT_PAD_GRAY_808080 ? kGray : solid_r);
        const uint16_t sg = host_f32_to_f16_bits(pad_mode == FDIT_OUTPAINT_PAD_GRAY_808080 ? kGray : solid_g);
        const uint16_t sb_u = host_f32_to_f16_bits(pad_mode == FDIT_OUTPAINT_PAD_GRAY_808080 ? kGray : solid_b);

        const dim3 g2 = grid2d(out_w, out_h);
        const dim3 b2(16, 16);
        edit_outpaint_init_kernel<<<g2, b2, 0, stream>>>(
            static_cast<const uint16_t*>(src_rgb_f16), src_w, src_h,
            pad_l, pad_r, pad_t, pad_b, pad_mode, sr, sg, sb_u,
            feather_px, static_cast<uint16_t*>(dst_rgb_f16), dst_mask_f32);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return -10;

        const bool has_pad = (pad_l > 0 || pad_r > 0 || pad_t > 0 || pad_b > 0);
        if (!has_pad || pad_mode == FDIT_OUTPAINT_PAD_SOLID || pad_mode == FDIT_OUTPAINT_PAD_GRAY_808080) {
            return 0;
        }

        const int64_t n_px = static_cast<int64_t>(out_w) * out_h;
        const uint32_t g1 = static_cast<uint32_t>(std::min<int64_t>((n_px * 3LL + 255) / 256, 65535));

        if (pad_mode == FDIT_OUTPAINT_PAD_HARMONIC) {
            /* 4-level Multigrid inward-Laplace Dirichlet continuation (0 mirror doubles, 0 cliff!). */
            PyrPlan p;
            if (!build_pyr_plan(out_w, out_h, kMgLevels, p)) return -2;
            DevBuf ws;
            StreamSyncGuard guard{stream, false};
            if (ws.alloc(p.total_bytes) != cudaSuccess) return -3;
            uint8_t* bp = static_cast<uint8_t*>(ws.ptr);
            float* v_arr[kMgLevels]   = {};
            float* rhs_arr[kMgLevels] = {};
            float* om_arr[kMgLevels]  = {};
            const int32_t mg_L = std::min(kMgLevels, p.L);
            for (int32_t l = 0; l < mg_L; ++l) {
                v_arr[l]   = reinterpret_cast<float*>(bp + p.off_gb[l]);
                rhs_arr[l] = reinterpret_cast<float*>(bp + p.off_ge[l]);
                om_arr[l]  = reinterpret_cast<float*>(bp + p.off_gm[l]);
            }
            guard.armed = true;
            if (!fdit_edit_ops_use_legacy()) {
                edit_f16_to_f32_rgb_sol_kernel<false><<<g1, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(dst_rgb_f16), v_arr[0], n_px);
            } else {
                edit_f16_to_f32_rgb_kernel<<<g1, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(dst_rgb_f16), v_arr[0], n_px, 0);
            }
            edit_outpaint_harmonic_omega_kernel<<<g2, b2, 0, stream>>>(
                om_arr[0], out_w, out_h, pad_l, pad_t, src_w, src_h);
            run_mg_vcycles(v_arr, rhs_arr, om_arr, nullptr, p.lw, p.lh, mg_L, 2, 2, 24, false, stream);
            edit_outpaint_write_harmonic_kernel<<<g2, b2, 0, stream>>>(
                v_arr[0], static_cast<uint16_t*>(dst_rgb_f16), out_w, out_h, pad_l, pad_t, src_w, src_h);
            cudaError_t el = cudaGetLastError();
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
        }

        /* Legacy MIRROR_BLUR / EDGE_HOLD with smooth distance-ramped blur (eliminates 2.3x step wall!). */
        const float br = (std::isfinite(blur_radius_px) && blur_radius_px > 0.0f) ? blur_radius_px : 16.0f;
        const int32_t rad = std::min(64, std::max(1, static_cast<int32_t>(ceilf(fminf(br, 64.0f)))));
        const float sig = fmaxf(br / 2.2f, 0.5f);
        const float inv_2s2 = 1.0f / (2.0f * sig * sig);
        const size_t rgb_b = static_cast<size_t>(n_px) * 3u * sizeof(float);
        DevBuf buf_a, buf_b;
        StreamSyncGuard guard{stream, false};
        if (buf_a.alloc(rgb_b) != cudaSuccess || buf_b.alloc(rgb_b) != cudaSuccess) return -3;
        float* fa = static_cast<float*>(buf_a.ptr);
        float* fb = static_cast<float*>(buf_b.ptr);
        guard.armed = true;
        if (!fdit_edit_ops_use_legacy()) {
            edit_f16_to_f32_rgb_sol_kernel<false><<<g1, 256, 0, stream>>>(
                static_cast<const uint16_t*>(dst_rgb_f16), fa, n_px);
            const dim3 gh(static_cast<uint32_t>((out_w + 127) / 128), static_cast<uint32_t>(out_h));
            const dim3 bh(128, 1);
            const dim3 gv(static_cast<uint32_t>((out_w + 15) / 16), static_cast<uint32_t>((out_h + 31) / 32));
            const dim3 bv(16, 8);
            const size_t dsm = static_cast<size_t>(3) * static_cast<size_t>(16) *
                               static_cast<size_t>(32 + 2 * rad) * sizeof(float);
            edit_outpaint_blur_outside_h_sol_kernel<<<gh, bh, 0, stream>>>(fa, fb, out_w, out_h, rad, inv_2s2);
            edit_outpaint_blur_outside_v_sol_kernel<<<gv, bv, dsm, stream>>>(fb, fa, out_w, out_h, rad, inv_2s2);
        } else {
            edit_f16_to_f32_rgb_kernel<<<g1, 256, 0, stream>>>(static_cast<const uint16_t*>(dst_rgb_f16), fa, n_px, 0);
            edit_outpaint_blur_outside_kernel<false><<<g2, b2, 0, stream>>>(fa, fb, out_w, out_h, rad, inv_2s2);
            edit_outpaint_blur_outside_kernel<true><<<g2, b2, 0, stream>>>(fb, fa, out_w, out_h, rad, inv_2s2);
        }
        const float ramp_px = fmaxf(24.0f, br * 1.5f);
        edit_outpaint_write_ramped_pad_kernel<<<g2, b2, 0, stream>>>(
            fa, static_cast<uint16_t*>(dst_rgb_f16), out_w, out_h, pad_l, pad_t, src_w, src_h, ramp_px);
        cudaError_t el = cudaGetLastError();
        cudaError_t es = cudaStreamSynchronize(stream);
        guard.disarm();
        return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API size_t fdit_edit_laplacian_scratch_bytes(int32_t width, int32_t height, int32_t num_levels) {
    PyrPlan plan;
    if (!build_pyr_plan(width, height, num_levels, plan)) return 0u;
    return plan.total_bytes;
}

FDIT_API int32_t fdit_edit_laplacian_blend_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width, int32_t height, int32_t num_levels,
    void* scratch_dev, size_t scratch_bytes,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !edit_rgb_f16 || !mask_f32 || !out_rgb_f16) return -1;
    if (!is_aligned(base_rgb_f16, 2u) || !is_aligned(edit_rgb_f16, 2u) ||
        !is_aligned(out_rgb_f16, 2u) || !is_aligned(mask_f32, 4u)) return -2;
    PyrPlan p;
    if (!build_pyr_plan(width, height, num_levels, p)) return -2;
    const size_t rgb_b = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u * 2u;
    const size_t m_b   = static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(float);
    if (out_rgb_f16 != base_rgb_f16 && ptr_ranges_overlap(out_rgb_f16, rgb_b, base_rgb_f16, rgb_b)) return -2;
    if (out_rgb_f16 != edit_rgb_f16 && ptr_ranges_overlap(out_rgb_f16, rgb_b, edit_rgb_f16, rgb_b)) return -2;
    if (ptr_ranges_overlap(out_rgb_f16, rgb_b, mask_f32, m_b)) return -2;
    try {
        DevBuf owned;
        StreamSyncGuard guard{stream, false};
        uint8_t* ws = nullptr;
        bool own_ws = false;
        if (scratch_dev != nullptr) {
            if (scratch_bytes < p.total_bytes || !is_aligned(scratch_dev, 4u)) return -2;
            if (ptr_ranges_overlap(scratch_dev, p.total_bytes, base_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, p.total_bytes, edit_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, p.total_bytes, out_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, p.total_bytes, mask_f32, m_b)) return -2;
            ws = static_cast<uint8_t*>(scratch_dev);
        } else {
            if (owned.alloc(p.total_bytes) != cudaSuccess) return -3;
            ws = static_cast<uint8_t*>(owned.ptr);
            own_ws = true;
            guard.armed = true;
        }

        auto pf = [ws](size_t off) -> float* { return reinterpret_cast<float*>(ws + off); };
        const int64_t px0 = static_cast<int64_t>(width) * height;
        const uint32_t g1_rgb = static_cast<uint32_t>(std::min<int64_t>((px0 * 3LL + 255) / 256, 65535));
        const uint32_t g1_px  = static_cast<uint32_t>(std::min<int64_t>((px0 + 255) / 256, 65535));

        const bool sol = !fdit_edit_ops_use_legacy();
        if (sol) {
            edit_f16_to_f32_rgb_sol_kernel<false><<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(base_rgb_f16), pf(p.off_gb[0]), px0);
            edit_f16_to_f32_rgb_sol_kernel<false><<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(edit_rgb_f16), pf(p.off_ge[0]), px0);
        } else {
            edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(base_rgb_f16), pf(p.off_gb[0]), px0, 0);
            edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(static_cast<const uint16_t*>(edit_rgb_f16), pf(p.off_ge[0]), px0, 0);
        }
        edit_mask_sanitize_kernel<<<g1_px, 256, 0, stream>>>(mask_f32, pf(p.off_gm[0]), px0);

        float* tmp_r0 = pf(p.off_tmp_rgb[0]);
        float* tmp_r1 = pf(p.off_tmp_rgb[1]);
        float* tmp_m  = pf(p.off_tmp_m);
        const dim3 b2(16, 16);

        for (int32_t l = 0; l + 1 < p.L; ++l) {
            const int32_t sw = p.lw[l], sh = p.lh[l];
            const int32_t dw = p.lw[l + 1], dh = p.lh[l + 1];
            const dim3 gs = grid2d(sw, sh);
            const dim3 gd = grid2d(dw, dh);
            if (sol) {
                const dim3 gdd(static_cast<uint32_t>((dw + 15) / 16), static_cast<uint32_t>((dh + 7) / 8));
                const dim3 bsd(16, 8);
                edit_pyr_downsample_rgb_sol_kernel<<<gdd, bsd, 0, stream>>>(pf(p.off_gb[l]), pf(p.off_gb[l + 1]), sw, sh, dw, dh);
                edit_pyr_downsample_rgb_sol_kernel<<<gdd, bsd, 0, stream>>>(pf(p.off_ge[l]), pf(p.off_ge[l + 1]), sw, sh, dw, dh);
                edit_pyr_downsample_f32_sol_kernel<<<gdd, bsd, 0, stream>>>(pf(p.off_gm[l]), pf(p.off_gm[l + 1]), sw, sh, dw, dh);
            } else {
                edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_gb[l]), tmp_r0, sw, sh);
                edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_gb[l + 1]), sw, sh, dw, dh);
                edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_ge[l]), tmp_r0, sw, sh);
                edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_ge[l + 1]), sw, sh, dw, dh);
                edit_pyr_blur_h_f32_kernel<<<gs, b2, 0, stream>>>(pf(p.off_gm[l]), tmp_m, sw, sh);
                edit_pyr_down_v_f32_kernel<<<gd, b2, 0, stream>>>(tmp_m, pf(p.off_gm[l + 1]), sw, sh, dw, dh);
            }
        }

        const int32_t top = p.L - 1;
        const int64_t px_top = static_cast<int64_t>(p.lw[top]) * p.lh[top];
        const uint32_t g_top = static_cast<uint32_t>(std::min<int64_t>((px_top + 255) / 256, 65535));
        int cur_slot = 0;
        edit_pyr_blend_top_kernel<<<g_top, 256, 0, stream>>>(
            pf(p.off_gb[top]), pf(p.off_ge[top]), pf(p.off_gm[top]), tmp_r0, px_top);

        for (int32_t l = top - 1; l >= 0; --l) {
            float* rc = (cur_slot == 0) ? tmp_r0 : tmp_r1;
            float* rf = (cur_slot == 0) ? tmp_r1 : tmp_r0;
            if (sol) {
                const dim3 gcs(static_cast<uint32_t>((p.lw[l] + 15) / 16), static_cast<uint32_t>((p.lh[l] + 7) / 8));
                edit_pyr_collapse_step_sol_kernel<<<gcs, dim3(16, 8), 0, stream>>>(
                    pf(p.off_gb[l]), pf(p.off_ge[l]),
                    pf(p.off_gb[l + 1]), pf(p.off_ge[l + 1]),
                    rc, pf(p.off_gm[l]), rf,
                    p.lw[l], p.lh[l], p.lw[l + 1], p.lh[l + 1]);
            } else {
                edit_pyr_collapse_step_kernel<<<grid2d(p.lw[l], p.lh[l]), b2, 0, stream>>>(
                    pf(p.off_gb[l]), pf(p.off_ge[l]),
                    pf(p.off_gb[l + 1]), pf(p.off_ge[l + 1]),
                    rc, pf(p.off_gm[l]), rf,
                    p.lw[l], p.lh[l], p.lw[l + 1], p.lh[l + 1]);
            }
            cur_slot ^= 1;
        }

        float* final_rec = (cur_slot == 0) ? tmp_r0 : tmp_r1;
        /* Free zero-extra-scratch C0 harmonic boundary anchor (reuses dead gb/ge/gm buffers!):
         * eliminates step jump at 0-ULP mask==0 edge WITHOUT destructive 3-neighbor mask erosion! */
        if (p.L >= 2) {
            const int32_t c0_L = std::min(kMgLevels, p.L);
            float* v_arr[kMgLevels]   = {};
            float* rhs_arr[kMgLevels] = {};
            float* om_arr[kMgLevels]  = {};
            for (int32_t l = 0; l < c0_L; ++l) {
                v_arr[l]   = pf(p.off_gb[l]);
                rhs_arr[l] = pf(p.off_ge[l]);
                om_arr[l]  = pf(p.off_gm[l]);
            }
            edit_c0_anchor_init_f16_kernel<<<grid2d(width, height), b2, 0, stream>>>(
                static_cast<const uint16_t*>(base_rgb_f16), final_rec, mask_f32,
                v_arr[0], om_arr[0], width, height);
            run_mg_vcycles(v_arr, rhs_arr, om_arr, nullptr, p.lw, p.lh, c0_L, 1, 2, 16, false, stream);
            edit_add_inplace_masked_kernel<<<g1_px, 256, 0, stream>>>(final_rec, v_arr[0], om_arr[0], px0);
        }
        if (sol) {
            edit_pyr_finalize_f16_sol_kernel<false><<<g1_px, 256, 0, stream>>>(
                static_cast<const uint16_t*>(base_rgb_f16), final_rec, mask_f32,
                static_cast<uint16_t*>(out_rgb_f16), px0);
        } else {
            edit_pyr_finalize_f16_kernel<<<g1_px, 256, 0, stream>>>(
                static_cast<const uint16_t*>(base_rgb_f16), final_rec, mask_f32,
                static_cast<uint16_t*>(out_rgb_f16), px0, 0);
        }

        cudaError_t el = cudaGetLastError();
        if (own_ws) {
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
        }
        return (el == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_paste_roi_blend_f16(
    const void* base_rgb_f16,
    const void* edited_work_f16,
    const float* full_mask_f32,
    void* out_rgb_f16,
    int32_t img_w, int32_t img_h,
    const FditEditRoi* roi,
    int32_t num_levels,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !edited_work_f16 || !full_mask_f32 || !out_rgb_f16 || !roi) return -1;
    if (!is_aligned(base_rgb_f16, 2u) || !is_aligned(edited_work_f16, 2u) ||
        !is_aligned(out_rgb_f16, 2u) || !is_aligned(full_mask_f32, 4u)) return -2;
    if (img_w <= 0 || img_h <= 0 || img_w > kMaxImgDim || img_h > kMaxImgDim) return -2;
    try {
        const size_t full_bytes = static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 3u * 2u;
        if (out_rgb_f16 != base_rgb_f16 && ptr_ranges_overlap(out_rgb_f16, full_bytes, base_rgb_f16, full_bytes))
            return -2;
        if (roi->has_mask == 0) {
            if (out_rgb_f16 != base_rgb_f16) {
                if (cudaMemcpyAsync(out_rgb_f16, base_rgb_f16, full_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    return -10;
            }
            return 0;
        }
        if (roi->crop_x < 0 || roi->crop_y < 0 || roi->crop_w <= 0 || roi->crop_h <= 0 ||
            roi->crop_x > img_w || roi->crop_w > img_w - roi->crop_x ||
            roi->crop_y > img_h || roi->crop_h > img_h - roi->crop_y ||
            roi->work_w <= 0 || roi->work_h <= 0 ||
            roi->work_w > kMaxImgDim || roi->work_h > kMaxImgDim) {
            return -2;
        }
        const size_t roi_px = static_cast<size_t>(roi->crop_w) * static_cast<size_t>(roi->crop_h);
        const size_t roi_rgb_b = roi_px * 3u * 2u;
        const size_t pyr_b = fdit_edit_laplacian_scratch_bytes(roi->crop_w, roi->crop_h, num_levels);
        if (pyr_b == 0u) return -2;

        DevBuf d_base_roi, d_edit_roi, d_out_roi, d_mask_roi, d_pyr;
        StreamSyncGuard guard{stream, false};
        if (d_base_roi.alloc(roi_rgb_b) != cudaSuccess ||
            d_edit_roi.alloc(roi_rgb_b) != cudaSuccess ||
            d_out_roi.alloc(roi_rgb_b)  != cudaSuccess ||
            d_mask_roi.alloc(roi_px * sizeof(float)) != cudaSuccess ||
            d_pyr.alloc(pyr_b) != cudaSuccess) {
            return -3;
        }
        guard.armed = true;
        if (out_rgb_f16 != base_rgb_f16) {
            if (cudaMemcpyAsync(out_rgb_f16, base_rgb_f16, full_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return -10;
        }

        int32_t rc = fdit_edit_crop_resize_f16(
            base_rgb_f16, img_w, img_h, 3,
            roi->crop_x, roi->crop_y, roi->crop_w, roi->crop_h,
            d_base_roi.ptr, roi->crop_w, roi->crop_h, stream);
        if (rc != 0) return rc;

        rc = fdit_edit_crop_resize_f16(
            edited_work_f16, roi->work_w, roi->work_h, 3,
            0, 0, roi->work_w, roi->work_h,
            d_edit_roi.ptr, roi->crop_w, roi->crop_h, stream);
        if (rc != 0) return rc;

        const dim3 g2 = grid2d(roi->crop_w, roi->crop_h);
        edit_crop_mask_f32_kernel<<<g2, dim3(16, 16), 0, stream>>>(
            full_mask_f32, img_w, roi->crop_x, roi->crop_y, roi->crop_w, roi->crop_h,
            static_cast<float*>(d_mask_roi.ptr));

        rc = fdit_edit_laplacian_blend_f16(
            d_base_roi.ptr, d_edit_roi.ptr, static_cast<const float*>(d_mask_roi.ptr),
            d_out_roi.ptr, roi->crop_w, roi->crop_h, num_levels, d_pyr.ptr, pyr_b, stream);
        if (rc != 0) return rc;

        edit_write_roi_rgb_f16_kernel<<<g2, dim3(16, 16), 0, stream>>>(
            static_cast<const uint16_t*>(d_out_roi.ptr), roi->crop_w, roi->crop_h,
            static_cast<uint16_t*>(out_rgb_f16), img_w, roi->crop_x, roi->crop_y);

        cudaError_t el = cudaGetLastError();
        cudaError_t es = cudaStreamSynchronize(stream);
        guard.disarm();
        return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* ---- Phase E1-v2b: 5-Stage Seamless Optical Composer ---- */

FDIT_API void fdit_edit_compose_default_config(FditEditComposeConfig* out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->blend_mode          = FDIT_EDIT_BLEND_MULTIBAND;
    out_cfg->input_is_srgb       = 1;
    out_cfg->enable_color_match  = 1;
    out_cfg->color_ring_px       = 32;
    out_cfg->color_decay_px      = 256.0f;
    out_cfg->color_gain_min      = 0.70f;
    out_cfg->color_gain_max      = 1.45f;
    out_cfg->enable_dp_seam      = 1;
    out_cfg->seam_band_px        = 24;
    out_cfg->seam_grad_weight    = 2.0f;
    out_cfg->hf_feather_px       = 6.0f;
    out_cfg->mf_feather_px       = 18.0f;
    out_cfg->lf_feather_px       = 64.0f;
    out_cfg->num_levels          = 0;
    out_cfg->poisson_gamma_max   = 0.015f;
    out_cfg->poisson_vcycles     = 2;
    out_cfg->poisson_mixed_grad  = 0;
    out_cfg->enable_grain_match  = 1;
    out_cfg->grain_flat_grad_thr = 0.025f;
    out_cfg->grain_seed          = 101u;
    out_cfg->pad_l               = -1;
    out_cfg->pad_r               = -1;
    out_cfg->pad_t               = -1;
    out_cfg->pad_b               = -1;
}

FDIT_API size_t fdit_edit_compose_scratch_bytes(
    int32_t width, int32_t height, const FditEditComposeConfig* cfg)
{
    ComposePlan cp;
    if (!build_compose_plan(width, height, cfg, cp)) return 0u;
    return cp.total_bytes;
}

FDIT_API int32_t fdit_edit_compose_seamless_f16(
    const void* base_rgb_f16,
    const void* edit_rgb_f16,
    const float* mask_f32,
    void* out_rgb_f16,
    int32_t width, int32_t height,
    const FditEditComposeConfig* in_cfg,
    void* scratch_dev, size_t scratch_bytes,
    FditEditSeamMetrics* out_metrics,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !edit_rgb_f16 || !mask_f32 || !out_rgb_f16) return -1;
    if (!is_aligned(base_rgb_f16, 2u) || !is_aligned(edit_rgb_f16, 2u) ||
        !is_aligned(out_rgb_f16, 2u) || !is_aligned(mask_f32, 4u)) return -2;

    FditEditComposeConfig cfg;
    sanitize_compose_cfg(in_cfg, cfg);
    ComposePlan cp;
    if (!build_compose_plan(width, height, &cfg, cp)) return -2;
    if (!valid_explicit_pads(width, height, cfg.pad_l, cfg.pad_r, cfg.pad_t, cfg.pad_b)) return -2;

    size_t npx_s = 0u, rgb_b = 0u, m_b = 0u;
    if (!safe_mul_size(static_cast<size_t>(width), static_cast<size_t>(height), npx_s) ||
        !safe_mul_size(npx_s, 6u, rgb_b) || !safe_mul_size(npx_s, sizeof(float), m_b)) return -2;
    if (out_rgb_f16 != base_rgb_f16 && ptr_ranges_overlap(out_rgb_f16, rgb_b, base_rgb_f16, rgb_b)) return -2;
    if (out_rgb_f16 != edit_rgb_f16 && ptr_ranges_overlap(out_rgb_f16, rgb_b, edit_rgb_f16, rgb_b)) return -2;
    if (ptr_ranges_overlap(out_rgb_f16, rgb_b, mask_f32, m_b)) return -2;

    try {
        DevBuf owned;
        StreamSyncGuard guard{stream, false};
        uint8_t* ws = nullptr;
        bool own_ws = false;
        if (scratch_dev != nullptr) {
            if (scratch_bytes < cp.total_bytes || !is_aligned(scratch_dev, 4u)) return -2;
            if (ptr_ranges_overlap(scratch_dev, cp.total_bytes, base_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, cp.total_bytes, edit_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, cp.total_bytes, out_rgb_f16, rgb_b) ||
                ptr_ranges_overlap(scratch_dev, cp.total_bytes, mask_f32, m_b)) return -2;
            ws = static_cast<uint8_t*>(scratch_dev);
        } else {
            if (owned.alloc(cp.total_bytes) != cudaSuccess) return -3;
            ws = static_cast<uint8_t*>(owned.ptr);
            own_ws = true;
            guard.armed = true;
        }

        auto pf  = [ws](size_t off) -> float*    { return reinterpret_cast<float*>(ws + off); };
        auto pu  = [ws](size_t off) -> uint32_t* { return reinterpret_cast<uint32_t*>(ws + off); };
        auto pu8 = [ws](size_t off) -> uint8_t*  { return ws + off; };

        const int64_t px0 = static_cast<int64_t>(width) * static_cast<int64_t>(height);
        const dim3 b2(16, 16);
        const dim3 g2 = grid2d(width, height);
        const uint32_t g1_rgb = static_cast<uint32_t>(std::min<int64_t>((px0 * 3LL + 255) / 256, 65535));
        const uint32_t g1_px  = static_cast<uint32_t>(std::min<int64_t>((px0 + 255) / 256, 65535));

        float* base_lin = pf(cp.off_base_lin);
        float* edit_lin = pf(cp.off_edit_lin);
        uint32_t* seed_a = pu(cp.off_seed_a);
        uint32_t* seed_b = pu(cp.off_seed_b);
        float* sdist = pf(cp.off_dist);
        float* sd_map = pf(cp.off_sd);
        float* stats = pf(cp.off_stats);

        /* Step 0: FP16 -> Linear FP32 RGB + Single-Pass JFA Distance / Nearest Boundary */
        const bool sol = !fdit_edit_ops_use_legacy();
        if (sol) {
            if (cfg.input_is_srgb != 0) {
                edit_f16_to_f32_rgb_sol_kernel<true><<<g1_rgb, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(base_rgb_f16), base_lin, px0);
                edit_f16_to_f32_rgb_sol_kernel<true><<<g1_rgb, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(edit_rgb_f16), edit_lin, px0);
            } else {
                edit_f16_to_f32_rgb_sol_kernel<false><<<g1_rgb, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(base_rgb_f16), base_lin, px0);
                edit_f16_to_f32_rgb_sol_kernel<false><<<g1_rgb, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(edit_rgb_f16), edit_lin, px0);
            }
        } else {
            edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(
                static_cast<const uint16_t*>(base_rgb_f16), base_lin, px0, cfg.input_is_srgb);
            edit_f16_to_f32_rgb_kernel<<<g1_rgb, 256, 0, stream>>>(
                static_cast<const uint16_t*>(edit_rgb_f16), edit_lin, px0, cfg.input_is_srgb);
        }

        edit_jfa_seed_bdry_kernel<<<g2, b2, 0, stream>>>(mask_f32, seed_a, width, height);
        /* Full-frame JFA reach: smallest power-of-two step with (2*step - 1) >= max(W, H) - 1,
         * so EVERY pixel in arbitrary-width outpaints (pad >= 256, decay == 0, lf == 256) gets a valid seed! */
        const int32_t max_dim = std::max(width, height);
        int32_t step = 1;
        while (step * 2 < max_dim) step <<= 1;
        int cur_seed = 0;
        for (; step >= 1; step >>= 1) {
            if (sol) {
                const dim3 gjs(static_cast<uint32_t>((width + 31) / 32), static_cast<uint32_t>((height + 7) / 8));
                const dim3 bjs(32, 8);
                if (step == 4) {
                    /* Fused single-launch steps 4 -> 2 -> 1 (bit-exact vs the sequential triple).
                     * The fused kernel tiles 32 x 16 output pixels per CTA. */
                    const dim3 gjs421(static_cast<uint32_t>((width + 31) / 32), static_cast<uint32_t>((height + 15) / 16));
                    edit_jfa_step421_fused_sol_kernel<<<gjs421, bjs, 0, stream>>>(
                        cur_seed == 0 ? seed_a : seed_b,
                        cur_seed == 0 ? seed_b : seed_a,
                        width, height);
                    cur_seed ^= 1;
                    break;
                }
                edit_jfa_step_sol_kernel<<<gjs, bjs, 0, stream>>>(
                    cur_seed == 0 ? seed_a : seed_b,
                    cur_seed == 0 ? seed_b : seed_a,
                    width, height, step);
            } else {
                edit_jfa_step_kernel<<<g2, b2, 0, stream>>>(
                    cur_seed == 0 ? seed_a : seed_b,
                    cur_seed == 0 ? seed_b : seed_a,
                    width, height, step);
            }
            cur_seed ^= 1;
        }
        const uint32_t* final_seeds = (cur_seed == 0) ? seed_a : seed_b;
        edit_jfa_to_sdist_kernel<<<g2, b2, 0, stream>>>(mask_f32, final_seeds, sdist, width, height);

        /* Stage 1: Spatially-Varying Oklab Outer-Ring Color/Exposure Match (zero atomicAdd!) */
        if (sol) {
            edit_oklab_stats_part_sol_kernel<<<kRedBlocks, 256, 0, stream>>>(
                base_lin, edit_lin, sdist, px0, static_cast<float>(cfg.color_ring_px), pf(cp.off_red));
        } else {
            edit_oklab_stats_part_kernel<<<kRedBlocks, 256, 0, stream>>>(
                base_lin, edit_lin, sdist, px0, static_cast<float>(cfg.color_ring_px), pf(cp.off_red));
        }
        edit_oklab_stats_finalize_kernel<<<1, 1, 0, stream>>>(
            pf(cp.off_red), kRedBlocks, cfg.enable_color_match,
            cfg.color_gain_min, cfg.color_gain_max, stats);

        if (cfg.enable_color_match != 0) {
            const dim3 gc = grid2d(cp.cw8, cp.ch8);
            const dim3 gcb(gc.x, gc.y, 10u);
            if (sol) {
                edit_oklab_coarse_bin_sol_kernel<<<gc, b2, 0, stream>>>(
                    base_lin, edit_lin, sdist, stats, width, height, cp.cw8, cp.ch8,
                    static_cast<float>(cfg.color_ring_px), pf(cp.off_cmom_a));
            } else {
                edit_oklab_coarse_bin_kernel<<<gc, b2, 0, stream>>>(
                    base_lin, edit_lin, sdist, stats, width, height, cp.cw8, cp.ch8,
                    static_cast<float>(cfg.color_ring_px), pf(cp.off_cmom_a));
            }
            const int32_t crad = std::min(12, std::max(4, std::max(cp.cw8, cp.ch8) / 14));
            const float csig = fmaxf(static_cast<float>(crad) * 0.45f, 1.5f);
            const float inv_2cs2 = 1.0f / (2.0f * csig * csig);
            edit_oklab_coarse_blur_kernel<false><<<gcb, b2, 0, stream>>>(
                pf(cp.off_cmom_a), pf(cp.off_cmom_b), cp.cw8, cp.ch8, crad, inv_2cs2);
            edit_oklab_coarse_blur_kernel<true><<<gcb, b2, 0, stream>>>(
                pf(cp.off_cmom_b), pf(cp.off_cmom_a), cp.cw8, cp.ch8, crad, inv_2cs2);
            if (sol) {
                edit_oklab_apply_match_sol_kernel<<<g2, b2, 0, stream>>>(
                    edit_lin, sdist, final_seeds, pf(cp.off_cmom_a), stats,
                    width, height, cp.cw8, cp.ch8,
                    cfg.color_decay_px, cfg.color_gain_min, cfg.color_gain_max);
            } else {
                edit_oklab_apply_match_kernel<<<g2, b2, 0, stream>>>(
                    edit_lin, sdist, final_seeds, pf(cp.off_cmom_a), stats,
                    width, height, cp.cw8, cp.ch8,
                    cfg.color_decay_px, cfg.color_gain_min, cfg.color_gain_max);
            }
        }

        /* Stage 2: Rectangular Pad Auto-Detect + GPU Viterbi DP Optimal Seam Path */
        edit_detect_rect_pads_kernel<<<1, 1, 0, stream>>>(
            mask_f32, width, height, cfg.pad_l, cfg.pad_r, cfg.pad_t, cfg.pad_b, stats);
        const int32_t dp_band = (cfg.enable_dp_seam != 0) ? cfg.seam_band_px : 0;
        for (int s = 0; s < 4; ++s) {
            const int32_t len = (s < 2) ? height : width;
            if (dp_band >= 3) {
                const dim3 gdp(static_cast<uint32_t>((len + 15) / 16),
                               static_cast<uint32_t>((dp_band + 15) / 16));
                edit_dp_cost_ribbon_kernel<<<gdp, b2, 0, stream>>>(
                    base_lin, edit_lin, stats, width, height, s, dp_band,
                    cfg.seam_grad_weight, pf(cp.off_dp_cost));
            }
            edit_dp_solve_seam_kernel<<<1, kMaxDpBand, 0, stream>>>(
                pf(cp.off_dp_cost), pu8(cp.off_dp_back),
                pf(cp.off_seam_raw), pf(cp.off_seam[s]),
                stats, width, height, s, dp_band);
        }
        edit_build_seam_sdist_kernel<<<g2, b2, 0, stream>>>(
            mask_f32, sdist, base_lin, edit_lin,
            pf(cp.off_seam[0]), pf(cp.off_seam[1]), pf(cp.off_seam[2]), pf(cp.off_seam[3]),
            stats, width, height, cfg.enable_dp_seam, cfg.seam_grad_weight, sd_map);

        /* Stage 3: Linear-RGB Frequency-Decoupled Multi-Band Pyramid (A) OR Multigrid Poisson (B) */
        const PyrPlan& p = cp.pyr;
        float* rec_lin = nullptr;
        float* v_arr[kMgLevels]   = {};
        float* rhs_arr[kMgLevels] = {};
        float* om_arr[kMgLevels]  = {};
        float* gam_arr[kMgLevels] = {};
        for (int32_t l = 0; l < cp.mg_L; ++l) {
            v_arr[l]   = pf(p.off_gb[l]);
            rhs_arr[l] = pf(p.off_ge[l]);
            om_arr[l]  = pf(p.off_gm[l]);
            gam_arr[l] = pf(cp.off_gam[l]);
        }

        if (cfg.blend_mode == FDIT_EDIT_BLEND_POISSON) {
            const int32_t use_seam = (cfg.enable_dp_seam != 0) ? 1 : 0;
            edit_poisson_init_kernel<<<g2, b2, 0, stream>>>(
                base_lin, edit_lin, mask_f32, sdist, sd_map, final_seeds,
                v_arr[0], (cfg.poisson_mixed_grad != 0) ? rhs_arr[0] : nullptr,
                om_arr[0], gam_arr[0], width, height,
                cfg.poisson_gamma_max, cfg.poisson_mixed_grad, use_seam);
            run_mg_vcycles(
                v_arr, rhs_arr, om_arr, gam_arr, p.lw, p.lh, cp.mg_L,
                cfg.poisson_vcycles, 2, 24, cfg.poisson_mixed_grad != 0, stream);
            rec_lin = pf(p.off_tmp_rgb[0]);
            edit_poisson_compose_kernel<<<g1_px, 256, 0, stream>>>(
                base_lin, edit_lin, v_arr[0], sd_map, om_arr[0], rec_lin, px0, use_seam);
        } else {
            /* Mode A: Pad-safe base pyramid + frequency-decoupled smooth masks + C0 anchor! */
            edit_prep_base_pyr0_kernel<<<g2, b2, 0, stream>>>(
                base_lin, mask_f32, final_seeds, stats, pf(p.off_gb[0]), width, height);
            if (cudaMemcpyAsync(pf(p.off_ge[0]), edit_lin,
                                static_cast<size_t>(px0) * 3u * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return -10;
            }
            float* tmp_r0 = pf(p.off_tmp_rgb[0]);
            float* tmp_r1 = pf(p.off_tmp_rgb[1]);

            for (int32_t l = 0; l < p.L; ++l) {
                edit_freq_mask_level_kernel<<<grid2d(p.lw[l], p.lh[l]), b2, 0, stream>>>(
                    sdist, sd_map, pf(p.off_gm[l]), width, height, p.lw[l], p.lh[l], l,
                    cfg.hf_feather_px, cfg.mf_feather_px, cfg.lf_feather_px);
            }
            for (int32_t l = 0; l + 1 < p.L; ++l) {
                const int32_t sw = p.lw[l], sh = p.lh[l];
                const int32_t dw = p.lw[l + 1], dh = p.lh[l + 1];
                if (sol) {
                    const dim3 gdd(static_cast<uint32_t>((dw + 15) / 16), static_cast<uint32_t>((dh + 7) / 8));
                    const dim3 bsd(16, 8);
                    edit_pyr_downsample_rgb_sol_kernel<<<gdd, bsd, 0, stream>>>(pf(p.off_gb[l]), pf(p.off_gb[l + 1]), sw, sh, dw, dh);
                    edit_pyr_downsample_rgb_sol_kernel<<<gdd, bsd, 0, stream>>>(pf(p.off_ge[l]), pf(p.off_ge[l + 1]), sw, sh, dw, dh);
                } else {
                    const dim3 gs = grid2d(sw, sh);
                    const dim3 gd = grid2d(dw, dh);
                    edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_gb[l]), tmp_r0, sw, sh);
                    edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_gb[l + 1]), sw, sh, dw, dh);
                    edit_pyr_blur_h_rgb_kernel<<<gs, b2, 0, stream>>>(pf(p.off_ge[l]), tmp_r0, sw, sh);
                    edit_pyr_down_v_rgb_kernel<<<gd, b2, 0, stream>>>(tmp_r0, pf(p.off_ge[l + 1]), sw, sh, dw, dh);
                }
            }

            const int32_t top = p.L - 1;
            const int64_t px_top = static_cast<int64_t>(p.lw[top]) * p.lh[top];
            const uint32_t g_top = static_cast<uint32_t>(std::min<int64_t>((px_top + 255) / 256, 65535));
            int cur_slot = 0;
            edit_pyr_blend_top_kernel<<<g_top, 256, 0, stream>>>(
                pf(p.off_gb[top]), pf(p.off_ge[top]), pf(p.off_gm[top]), tmp_r0, px_top);
            for (int32_t l = top - 1; l >= 0; --l) {
                float* rc = (cur_slot == 0) ? tmp_r0 : tmp_r1;
                float* rf = (cur_slot == 0) ? tmp_r1 : tmp_r0;
                if (sol) {
                    const dim3 gcs(static_cast<uint32_t>((p.lw[l] + 15) / 16), static_cast<uint32_t>((p.lh[l] + 7) / 8));
                    edit_pyr_collapse_step_sol_kernel<<<gcs, dim3(16, 8), 0, stream>>>(
                        pf(p.off_gb[l]), pf(p.off_ge[l]),
                        pf(p.off_gb[l + 1]), pf(p.off_ge[l + 1]),
                        rc, pf(p.off_gm[l]), rf,
                        p.lw[l], p.lh[l], p.lw[l + 1], p.lh[l + 1]);
                } else {
                    edit_pyr_collapse_step_kernel<<<grid2d(p.lw[l], p.lh[l]), b2, 0, stream>>>(
                        pf(p.off_gb[l]), pf(p.off_ge[l]),
                        pf(p.off_gb[l + 1]), pf(p.off_ge[l + 1]),
                        rc, pf(p.off_gm[l]), rf,
                        p.lw[l], p.lh[l], p.lw[l + 1], p.lh[l + 1]);
                }
                cur_slot ^= 1;
            }
            rec_lin = (cur_slot == 0) ? tmp_r0 : tmp_r1;

            /* Fast 3-level C0 boundary anchor ensuring zero step discontinuity at 0-ULP edge! */
            const int32_t c0_L = std::min(3, cp.mg_L);
            edit_c0_anchor_init_kernel<<<g2, b2, 0, stream>>>(
                base_lin, rec_lin, mask_f32, sdist, final_seeds,
                v_arr[0], om_arr[0], gam_arr[0], width, height);
            run_mg_vcycles(v_arr, rhs_arr, om_arr, gam_arr, p.lw, p.lh, c0_L, 1, 1, 8, false, stream);
            edit_add_inplace_masked_kernel<<<g1_px, 256, 0, stream>>>(rec_lin, v_arr[0], om_arr[0], px0);
        }

        /* Stage 4: Flat-Patch HH1 MAD Sensor Shot-Noise / Film-Grain Matching */
        if (cfg.enable_grain_match != 0 && width >= 4 && height >= 4) {
            edit_grain_hist_part_kernel<<<kRedBlocks, 256, 0, stream>>>(
                base_lin, rec_lin, sdist, width, height,
                static_cast<float>(cfg.color_ring_px), cfg.grain_flat_grad_thr, pu(cp.off_hist_red));
            edit_grain_finalize_kernel<<<1, 1, 0, stream>>>(pu(cp.off_hist_red), kRedBlocks, stats);
            edit_grain_apply_kernel<<<g2, b2, 0, stream>>>(
                rec_lin, sdist, stats, width, height, cfg.grain_seed);
        } else {
            (void)cudaMemsetAsync(stats + 24, 0, 3u * sizeof(float), stream);
        }

        /* Stage 5: Linear -> sRGB (if enabled) + STRICT 0-ULP bit-exact lock where mask <= 0.0f! */
        if (sol) {
            if (cfg.input_is_srgb != 0) {
                edit_pyr_finalize_f16_sol_kernel<true><<<g1_px, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(base_rgb_f16), rec_lin, mask_f32,
                    static_cast<uint16_t*>(out_rgb_f16), px0);
            } else {
                edit_pyr_finalize_f16_sol_kernel<false><<<g1_px, 256, 0, stream>>>(
                    static_cast<const uint16_t*>(base_rgb_f16), rec_lin, mask_f32,
                    static_cast<uint16_t*>(out_rgb_f16), px0);
            }
        } else {
            edit_pyr_finalize_f16_kernel<<<g1_px, 256, 0, stream>>>(
                static_cast<const uint16_t*>(base_rgb_f16), rec_lin, mask_f32,
                static_cast<uint16_t*>(out_rgb_f16), px0, cfg.input_is_srgb);
        }

        cudaError_t el = cudaGetLastError();
        if (out_metrics != nullptr) {
            float h_stats[28] = {};
            cudaError_t ec = cudaMemcpyAsync(h_stats, stats, sizeof(h_stats), cudaMemcpyDeviceToHost, stream);
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            if (el != cudaSuccess || ec != cudaSuccess || es != cudaSuccess) return -10;
            memset(out_metrics, 0, sizeof(*out_metrics));
            int32_t mrc = fdit_edit_eval_seam_metrics_f16(
                base_rgb_f16, out_rgb_f16, mask_f32, width, height, cfg.input_is_srgb,
                cfg.pad_l, cfg.pad_r, cfg.pad_t, cfg.pad_b, out_metrics, stream);
            if (mrc != 0) return mrc;
            out_metrics->color_gain_l      = h_stats[1];
            out_metrics->color_shift_l     = h_stats[10];
            out_metrics->color_shift_a     = h_stats[11];
            out_metrics->color_shift_b     = h_stats[12];
            out_metrics->grain_added_sigma = h_stats[26];
            return 0;
        }
        if (own_ws) {
            cudaError_t es = cudaStreamSynchronize(stream);
            guard.disarm();
            return (el == cudaSuccess && es == cudaSuccess) ? 0 : -10;
        }
        return (el == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_soft_inpaint_step_f32_bf16(
    const float* x_pred_f32,
    const float* x_src_f32,
    const float* noise_f32,
    const float* mask_lat_f32,
    float next_sigma,
    float soft_width,
    float power,
    float* x_out_f32,
    void* x_out_bf16,
    int32_t channels,
    int32_t lat_h,
    int32_t lat_w,
    cudaStream_t stream)
{
    if (!x_pred_f32 || !x_src_f32 || !noise_f32 || !mask_lat_f32 || !x_out_f32) return -1;
    if (!is_aligned(x_pred_f32, 4u) || !is_aligned(x_src_f32, 4u) ||
        !is_aligned(noise_f32, 4u) || !is_aligned(mask_lat_f32, 4u) || !is_aligned(x_out_f32, 4u))
        return -2;
    if (x_out_bf16 && !is_aligned(x_out_bf16, 2u)) return -2;
    if (channels <= 0 || channels > 4096 || lat_h <= 0 || lat_w <= 0 ||
        lat_h > kMaxImgDim || lat_w > kMaxImgDim) return -2;
    if (!std::isfinite(next_sigma) || next_sigma < 0.0f || next_sigma > 1.0f) return -2;
    const float w_eff = (std::isfinite(soft_width) && soft_width > 0.0f)
                            ? std::max(0.02f, std::min(soft_width, 1.0f)) : 0.25f;
    const float p_eff = (std::isfinite(power) && power > 0.0f)
                            ? std::max(0.25f, std::min(power, 4.0f)) : 1.0f;

    size_t hw_s = 0u, tot_s = 0u, f32_b = 0u, m_b = 0u;
    if (!safe_mul_size(static_cast<size_t>(lat_h), static_cast<size_t>(lat_w), hw_s) ||
        !safe_mul_size(hw_s, static_cast<size_t>(channels), tot_s) ||
        !safe_mul_size(tot_s, sizeof(float), f32_b) ||
        !safe_mul_size(hw_s, sizeof(float), m_b)) return -2;
    if (x_out_f32 != x_pred_f32 && ptr_ranges_overlap(x_out_f32, f32_b, x_pred_f32, f32_b)) return -2;
    if (ptr_ranges_overlap(x_out_f32, f32_b, x_src_f32, f32_b) ||
        ptr_ranges_overlap(x_out_f32, f32_b, noise_f32, f32_b) ||
        ptr_ranges_overlap(x_out_f32, f32_b, mask_lat_f32, m_b)) return -2;
    if (x_out_bf16) {
        size_t bf_b = 0u;
        if (!safe_mul_size(tot_s, 2u, bf_b)) return -2;
        if (ptr_ranges_overlap(x_out_bf16, bf_b, x_out_f32, f32_b) ||
            ptr_ranges_overlap(x_out_bf16, bf_b, x_pred_f32, f32_b) ||
            ptr_ranges_overlap(x_out_bf16, bf_b, x_src_f32, f32_b) ||
            ptr_ranges_overlap(x_out_bf16, bf_b, noise_f32, f32_b) ||
            ptr_ranges_overlap(x_out_bf16, bf_b, mask_lat_f32, m_b)) return -2;
    }

    try {
        const float lo = next_sigma - 0.5f * w_eff;
        const float inv_w = 1.0f / w_eff;
        const uint32_t g = static_cast<uint32_t>(std::min<size_t>((tot_s + 255u) / 256u, 65535u));
        edit_soft_inpaint_step_kernel<<<g, 256, 0, stream>>>(
            x_pred_f32, x_src_f32, noise_f32, mask_lat_f32,
            next_sigma, lo, inv_w, p_eff,
            x_out_f32, static_cast<uint16_t*>(x_out_bf16),
            channels, static_cast<int64_t>(hw_s));
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_edit_eval_seam_metrics_f16(
    const void* base_rgb_f16,
    const void* composed_rgb_f16,
    const float* mask_f32,
    int32_t width, int32_t height,
    int32_t input_is_srgb,
    int32_t pad_l, int32_t pad_r, int32_t pad_t, int32_t pad_b,
    FditEditSeamMetrics* out_metrics,
    cudaStream_t stream)
{
    if (!base_rgb_f16 || !composed_rgb_f16 || !mask_f32 || !out_metrics) return -1;
    if (!is_aligned(base_rgb_f16, 2u) || !is_aligned(composed_rgb_f16, 2u) || !is_aligned(mask_f32, 4u))
        return -2;
    if (width <= 0 || height <= 0 || width > kMaxImgDim || height > kMaxImgDim) return -2;
    if (!valid_explicit_pads(width, height, pad_l, pad_r, pad_t, pad_b)) return -2;
    try {
        size_t npx = 0u, rgb_u16 = 0u;
        if (!safe_mul_size(static_cast<size_t>(width), static_cast<size_t>(height), npx) ||
            !safe_mul_size(npx, 3u, rgb_u16)) return -2;
        std::vector<uint16_t> h_base(rgb_u16);
        std::vector<uint16_t> h_comp(rgb_u16);
        std::vector<float> h_mask(npx);
        cudaError_t e1 = cudaMemcpyAsync(h_base.data(), base_rgb_f16, rgb_u16 * 2u, cudaMemcpyDeviceToHost, stream);
        cudaError_t e2 = cudaMemcpyAsync(h_comp.data(), composed_rgb_f16, rgb_u16 * 2u, cudaMemcpyDeviceToHost, stream);
        cudaError_t e3 = cudaMemcpyAsync(h_mask.data(), mask_f32, npx * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaError_t es = cudaStreamSynchronize(stream);
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || es != cudaSuccess) return -10;
        memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->color_gain_l = 1.0f;
        compute_seam_metrics_host(
            h_base.data(), h_comp.data(), h_mask.data(), width, height,
            input_is_srgb != 0 ? 1 : 0, pad_l, pad_r, pad_t, pad_b, *out_metrics);
        return 0;
    } catch (...) {
        return -99;
    }
}

} /* extern "C" */
