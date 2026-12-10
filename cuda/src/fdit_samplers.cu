/*
 * Ferrite-DiT Wave 1 / Phase S2-b — Unified Flow-Matching Samplers, Schedulers,
 * Training-Free Guidance Operators (CFG-Zero*, APG, FreSca DoG) & P2 Noise / RF Cascade Helpers.
 *
 * Portable Win32 (MSVC /W4) + Linux (GCC/Clang -Wall -Wextra -Werror), sm_80/86/89/120.
 * Zero GNU builtins, zero atomicAdd, STACK:0 LOCAL:0 on every kernel, [0,0,0] B VRAM leak.
 */
#include "fdit_samplers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

constexpr int32_t kMaxSteps        = 4096;
constexpr int32_t kMaxSpatialDim   = 32768;
constexpr int32_t kMaxChannels     = 4096;
constexpr int32_t kReduceMaxBlocks = 256;
constexpr double  kPiD             = 3.14159265358979323846;
constexpr float   kTwoPiF          = 6.28318530717958647692f;
constexpr double  kErSdeMaxSigma   = 1.0 - 1e-4; /* offset sigma_0=1.0 -> avoid ln(0) */
constexpr int32_t kErSdeQuadPts    = 200;

/* ---- Portable RAII & validation helpers ---- */

struct DevBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    cudaError_t alloc(size_t n) {
        reset();
        if (n == 0u) return cudaErrorInvalidValue;
        cudaError_t e = cudaMalloc(&ptr, n);
        if (e != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            (void)cudaGetLastError();
            return e;
        }
        bytes = n;
        return cudaSuccess;
    }

    void reset() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    ~DevBuf() { reset(); }
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

/* Declared AFTER DevBuf locals so destructor drains stream BEFORE cudaFree on any exit. */
struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool         active = false;

    explicit StreamSyncGuard(cudaStream_t s, bool enable = true) : stream(s), active(enable) {}
    void disarm() { active = false; }
    ~StreamSyncGuard() {
        if (active) (void)cudaStreamSynchronize(stream);
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
};

static inline bool ptr_ranges_overlap(const void* a, size_t a_bytes,
                                      const void* b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t ub = reinterpret_cast<std::uintptr_t>(b);
    if (ua <= ub) return (ub - ua) < a_bytes;
    return (ua - ub) < b_bytes;
}

static inline bool partial_overlap(const void* a, const void* b, size_t bytes) {
    return (a != b) && ptr_ranges_overlap(a, bytes, b, bytes);
}

static inline bool is_aligned(const void* p, size_t align) {
    return !p || ((reinterpret_cast<std::uintptr_t>(p) & (align - 1u)) == 0u);
}

static inline bool fits_f32(double v) {
    return std::isfinite(v) && std::fabs(v) <= static_cast<double>(FLT_MAX);
}

static inline bool plan_coeffs_fit_f32(const FditSamplerStepPlan& p) {
    return fits_f32(p.c_x) && fits_f32(p.c_d0) && fits_f32(p.c_d1) &&
           fits_f32(p.c_d2) && fits_f32(p.c_n) &&
           fits_f32(p.sigma_eval) && fits_f32(p.sigma_mid) && fits_f32(p.sigma_next);
}

static inline uint32_t grid1d(int64_t n, int32_t max_blocks = 65535) {
    if (n <= 0) return 0u;
    const int64_t b = (n - 1) / 256 + 1;
    return static_cast<uint32_t>(std::min<int64_t>(b, max_blocks));
}

static inline bool check_n_bytes(int64_t n, size_t elem_size, size_t& out_bytes) {
    if (n < 0) return false;
    const uint64_t un = static_cast<uint64_t>(n);
    if (un > static_cast<uint64_t>(SIZE_MAX) / elem_size) return false;
    out_bytes = static_cast<size_t>(un) * elem_size;
    return true;
}

/* ---- Pure-CPU FP64 special functions & scheduler math ---- */

static inline double compute_flux2_empirical_mu(int64_t seq_len, int32_t steps) {
    const double seq  = static_cast<double>(seq_len);
    const double a1   = 8.73809524e-05;
    const double b1   = 1.89833333;
    const double a2   = 0.00016927;
    const double b2   = 0.45666666;
    const double m200 = a2 * seq + b2;
    if (seq > 4300.0) return m200;
    const double m10  = a1 * seq + b1;
    const double sl   = (m200 - m10) / 190.0;
    return sl * static_cast<double>(steps) + (m200 - 200.0 * sl);
}

static inline double apply_mu_shift(double u, double emu) {
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    return emu / (emu + (1.0 / u - 1.0));
}

/* Regularized incomplete beta I_x(a, b) via symmetry + modified Lentz CF (DLMF 8.17.22). */
static double betacf_f64(double a, double b, double x) {
    constexpr double kTiny = 1e-300;
    constexpr double kEps  = 2.220446049250313e-16; /* DBL_EPSILON */
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::fabs(d) < kTiny) d = kTiny;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 400; ++m) {
        const double dm = static_cast<double>(m);
        const double m2 = 2.0 * dm;
        double aa = dm * (b - dm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < kTiny) d = kTiny;
        c = 1.0 + aa / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < kTiny) d = kTiny;
        c = 1.0 + aa / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) <= kEps) break;
    }
    return h;
}

static double beta_cdf_f64(double x, double a, double b) {
    if (!std::isfinite(x) || !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(a + b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double lg_ab = std::lgamma(a + b);
    const double lg_a  = std::lgamma(a);
    const double lg_b  = std::lgamma(b);
    if (!std::isfinite(lg_ab) || !std::isfinite(lg_a) || !std::isfinite(lg_b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double log_bt = lg_ab - lg_a - lg_b + a * std::log(x) + b * std::log1p(-x);
    if (!std::isfinite(log_bt)) {
        if (log_bt == -std::numeric_limits<double>::infinity()) {
            return (x < (a + 1.0) / (a + b + 2.0)) ? 0.0 : 1.0;
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x < (a + 1.0) / (a + b + 2.0)) {
        const double term = std::exp(log_bt - std::log(a)) * betacf_f64(a, b, x);
        if (!std::isfinite(term)) return std::numeric_limits<double>::quiet_NaN();
        return std::min(1.0, std::max(0.0, term));
    }
    const double term = std::exp(log_bt - std::log(b)) * betacf_f64(b, a, 1.0 - x);
    if (!std::isfinite(term)) return std::numeric_limits<double>::quiet_NaN();
    return std::min(1.0, std::max(0.0, 1.0 - term));
}

static double beta_ppf_impl(double p, double a, double b) {
    if (!std::isfinite(p) || !std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(a + b) || a <= 0.0 || b <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    /* Use exact symmetry I_x(a, b) = 1 - I_{1-x}(b, a) to avoid 1-eps cancellation near p=1. */
    if (p > 0.5) {
        return 1.0 - beta_ppf_impl(1.0 - p, b, a);
    }
    double lo = 0.0;
    double hi = 1.0;
    for (int it = 0; it < 64; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        const double cdf = beta_cdf_f64(mid, a, b);
        if (!std::isfinite(cdf)) return std::numeric_limits<double>::quiet_NaN();
        if (cdf < p) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static void fill_atan_segment(int32_t seg_steps, double s_start, double s_end,
                              double slope, double pivot, double* dst) {
    dst[0] = s_start;
    dst[seg_steps] = s_end;
    if (seg_steps <= 1) return;
    const double t_d = static_cast<double>(seg_steps);
    const double offset = pivot * t_d;
    auto raw_r = [slope, offset](double x) -> double {
        return 0.5 * ((2.0 / kPiD) * std::atan(-slope * (x - offset)) + 1.0);
    };
    const double r0 = raw_r(0.0);
    const double rT = raw_r(t_d);
    const double denom = r0 - rT;
    for (int32_t i = 1; i < seg_steps; ++i) {
        const double frac = (std::fabs(denom) > 1e-15)
            ? ((raw_r(static_cast<double>(i)) - rT) / denom)
            : (1.0 - static_cast<double>(i) / t_d);
        dst[i] = s_end + frac * (s_start - s_end);
    }
}

/* Numerically stable phi_1(-h) = (1 - exp(-h)) / h, h >= 0. */
static inline double phi1_neg(double h) {
    if (std::fabs(h) < 1e-4) {
        return 1.0 - h * (0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h / 120.0)));
    }
    return -std::expm1(-h) / h;
}

/* Numerically stable phi_2(-h) = (exp(-h) - 1 + h) / h^2 = (1 - phi_1(-h)) / h, h >= 0. */
static inline double phi2_neg(double h) {
    if (std::fabs(h) < 1e-4) {
        return 0.5 - h * (1.0 / 6.0 - h * (1.0 / 24.0 - h * (1.0 / 120.0 - h / 720.0)));
    }
    return (1.0 - phi1_neg(h)) / h;
}

static inline double er_sde_noise_scaler(double lam) {
    return lam * (std::exp(std::pow(lam, 0.3)) + 10.0);
}

static inline double er_sde_clamp_sig(double s) {
    return (s > kErSdeMaxSigma) ? kErSdeMaxSigma : s;
}

/* ---- Device helpers (zero stack spill, zero -Wclass-memaccess) ---- */

static __device__ __forceinline__ float ld_bf16_f32(const uint16_t* p) {
    __nv_bfloat16_raw r;
    r.x = *p;
    return __bfloat162float(__nv_bfloat16(r));
}

static __device__ __forceinline__ uint16_t st_f32_bf16(float x) {
    __nv_bfloat16 h = __float2bfloat16_rn(x);
    __nv_bfloat16_raw r = h;
    return r.x;
}

static __device__ __forceinline__ float finite_or_zero(float x) {
    return isfinite(x) ? x : 0.0f;
}

static __device__ __forceinline__ double f64_fit_f32_or_zero(double x) {
    return (isfinite(x) && fabs(x) <= static_cast<double>(FLT_MAX)) ? x : 0.0;
}

static __device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ int32_t reflect101(int32_t i, int32_t n) {
    if (n <= 1) return 0;
    const int32_t p = 2 * (n - 1);
    int32_t r = i % p;
    if (r < 0) r += p;
    return (r < n) ? r : (p - r);
}

/* Counter-based Philox4x32-10 PRNG (Salmon et al. SC'11, exact canonical constants). */
static __device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, c.x);
        const uint32_t lo0 = kM0 * c.x;
        const uint32_t hi1 = __umulhi(kM1, c.z);
        const uint32_t lo1 = kM1 * c.z;
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += kW0;
        k.y += kW1;
    }
    return c;
}

/* Convert uint32 -> uniform in (0, 1], clamped >= 1e-7f for safe Box-Muller __logf. */
static __device__ __forceinline__ float u32_to_u01_open(uint32_t u) {
    /* 2^-32 * (u + 0.5) in (1.16e-10, 1.0); floor at 1e-7f prevents -Inf in SFU __logf. */
    return fmaxf((static_cast<float>(u) + 0.5f) * 2.3283064365386963e-10f, 1e-7f);
}

static __device__ __forceinline__ float philox_gauss_single(
    uint2 key, uint32_t tag, uint32_t ch, int32_t y, int32_t x)
{
    const uint4 r = philox4x32_10(
        make_uint4(static_cast<uint32_t>(x), static_cast<uint32_t>(y), ch, tag), key);
    const float u1 = u32_to_u01_open(r.x);
    const float u2 = (static_cast<float>(r.y) + 0.5f) * 2.3283064365386963e-10f;
    const float rad = sqrtf(fmaxf(0.0f, -2.0f * __logf(u1)));
    return rad * __cosf(kTwoPiF * u2);
}

static __device__ __forceinline__ float sample_octave_bilinear(
    uint2 key, uint32_t tag, uint32_t ch, int32_t y, int32_t x,
    int32_t oh, int32_t ow, float inv_scale)
{
    const float fy = (static_cast<float>(y) + 0.5f) * inv_scale - 0.5f;
    const float fx = (static_cast<float>(x) + 0.5f) * inv_scale - 0.5f;
    const int32_t y0 = static_cast<int32_t>(floorf(fy));
    const int32_t x0 = static_cast<int32_t>(floorf(fx));
    const float ty = fminf(fmaxf(fy - static_cast<float>(y0), 0.0f), 1.0f);
    const float tx = fminf(fmaxf(fx - static_cast<float>(x0), 0.0f), 1.0f);
    const int32_t iy0 = max(0, min(oh - 1, y0));
    const int32_t iy1 = max(0, min(oh - 1, y0 + 1));
    const int32_t ix0 = max(0, min(ow - 1, x0));
    const int32_t ix1 = max(0, min(ow - 1, x0 + 1));
    const float g00 = philox_gauss_single(key, tag, ch, iy0, ix0);
    const float g01 = philox_gauss_single(key, tag, ch, iy0, ix1);
    const float g10 = philox_gauss_single(key, tag, ch, iy1, ix0);
    const float g11 = philox_gauss_single(key, tag, ch, iy1, ix1);
    const float top = fmaf(tx, g01 - g00, g00);
    const float bot = fmaf(tx, g11 - g10, g10);
    /* Bilinear interpolation of i.i.d. N(0,1) has variance (2/3)^2 = 4/9 -> scale by 1.5 for unit var. */
    return 1.5f * fmaf(ty, bot - top, top);
}

/* ---- CUDA Kernels (all STACK:0 LOCAL:0 across sm_80/86/89/120!) ---- */

template <bool kBf16>
__global__ void smp_vel_to_x0_kernel(
    const float* x,
    const void* v_ptr,
    float sigma,
    float* out_x0,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float*    vf = static_cast<const float*>(v_ptr);
    const uint16_t* vb = static_cast<const uint16_t*>(v_ptr);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float vv = kBf16 ? ld_bf16_f32(vb + i) : vf[i];
        out_x0[i] = (sigma != 0.0f) ? fmaf(-sigma, vv, x[i]) : x[i];
    }
}

/* Unified capture-safe affine step kernel supporting all 6 samplers, FP32/BF16 d0,
 * optional spatial mask (0-ULP bit-exact where mask <= 0 or non-finite), and fused BF16 cast. */
template <bool kD0Bf16, bool kHasMask>
__global__ void smp_affine_step_kernel(
    const float* x_in,
    float* x_out,
    float c_x,
    const void* d0_ptr, float c_d0,
    const float* d1,    float c_d1,
    const float* d2,    float c_d2,
    const float* noise, float c_n,
    const float* __restrict__ mask,  int32_t mask_hw,
    uint16_t* x_next_bf16,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float*    d0f = static_cast<const float*>(d0_ptr);
    const uint16_t* d0b = static_cast<const uint16_t*>(d0_ptr);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float xi = x_in[i];
        float res;
        if constexpr (kHasMask) {
            const float m = mask[i % static_cast<int64_t>(mask_hw)];
            if (!isfinite(m) || !(m > 0.0f)) {
                /* Strict 0-ULP bit-exact lock for unmasked pixels. */
                x_out[i] = xi;
                if (x_next_bf16 != nullptr) x_next_bf16[i] = st_f32_bf16(xi);
                continue;
            }
            float acc = (c_x != 0.0f) ? (c_x * xi) : 0.0f;
            if (d0_ptr != nullptr && c_d0 != 0.0f) {
                const float v0 = kD0Bf16 ? ld_bf16_f32(d0b + i) : d0f[i];
                acc = fmaf(c_d0, v0, acc);
            }
            if (d1 != nullptr && c_d1 != 0.0f) acc = fmaf(c_d1, d1[i], acc);
            if (d2 != nullptr && c_d2 != 0.0f) acc = fmaf(c_d2, d2[i], acc);
            if (noise != nullptr && c_n != 0.0f) acc = fmaf(c_n, noise[i], acc);
            const float mc = fminf(m, 1.0f);
            res = (mc >= 1.0f) ? acc : fmaf(mc, acc - xi, xi);
        } else {
            float acc = (c_x != 0.0f) ? (c_x * xi) : 0.0f;
            if (d0_ptr != nullptr && c_d0 != 0.0f) {
                const float v0 = kD0Bf16 ? ld_bf16_f32(d0b + i) : d0f[i];
                acc = fmaf(c_d0, v0, acc);
            }
            if (d1 != nullptr && c_d1 != 0.0f) acc = fmaf(c_d1, d1[i], acc);
            if (d2 != nullptr && c_d2 != 0.0f) acc = fmaf(c_d2, d2[i], acc);
            if (noise != nullptr && c_n != 0.0f) acc = fmaf(c_n, noise[i], acc);
            res = acc;
        }
        x_out[i] = res;
        if (x_next_bf16 != nullptr) x_next_bf16[i] = st_f32_bf16(res);
    }
}

__global__ void smp_fill_zero_kernel(float* __restrict__ out, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = 0.0f;
    }
}

/* ---- Guidance: CFG-Zero* (arXiv:2503.18886) deterministic FP64 2-pass reduction ---- */

__global__ void gd_cfg_zero_reduce1_kernel(
    const float* __restrict__ vc,
    const float* __restrict__ vu,
    double* __restrict__ partials, /* [2 * gridDim.x]: dot then norm2 */
    int64_t n)
{
    double ldot = 0.0, ln2 = 0.0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double c = static_cast<double>(finite_or_zero(vc[i]));
        const double u = static_cast<double>(finite_or_zero(vu[i]));
        ldot = fma(c, u, ldot);
        ln2  = fma(u, u, ln2);
    }
    ldot = warp_sum_f64(ldot);
    ln2  = warp_sum_f64(ln2);
    __shared__ double s_dot[8];
    __shared__ double s_n2[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_dot[warp] = ldot;
        s_n2[warp]  = ln2;
    }
    __syncthreads();
    if (warp == 0) {
        double d = (lane < 8) ? s_dot[lane] : 0.0;
        double q = (lane < 8) ? s_n2[lane]  : 0.0;
        d = warp_sum_f64(d);
        q = warp_sum_f64(q);
        if (lane == 0) {
            partials[blockIdx.x]              = d;
            partials[gridDim.x + blockIdx.x]  = q;
        }
    }
}

__global__ void gd_cfg_zero_finalize_kernel(
    const double* __restrict__ partials,
    int32_t num_blocks,
    double eps,
    double* __restrict__ out_s_star)
{
    const int tid = threadIdx.x;
    double d = (tid < num_blocks) ? partials[tid]              : 0.0;
    double q = (tid < num_blocks) ? partials[num_blocks + tid] : 0.0;
    d = warp_sum_f64(d);
    q = warp_sum_f64(q);
    __shared__ double s_d[8];
    __shared__ double s_q[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { s_d[warp] = d; s_q[warp] = q; }
    __syncthreads();
    if (warp == 0) {
        double td = (lane < 8) ? s_d[lane] : 0.0;
        double tq = (lane < 8) ? s_q[lane] : 0.0;
        td = warp_sum_f64(td);
        tq = warp_sum_f64(tq);
        if (lane == 0) {
            const double denom = (tq > eps) ? tq : eps;
            const double s = (isfinite(td) && isfinite(denom) && denom > 0.0) ? (td / denom) : 0.0;
            out_s_star[0] = f64_fit_f32_or_zero(s);
        }
    }
}

__global__ void gd_cfg_zero_apply_kernel(
    const float* vc,
    const float* vu,
    const double* __restrict__ d_s_star,
    float cfg_scale,
    float* v_out,
    int64_t n)
{
    const float s = static_cast<float>(f64_fit_f32_or_zero(d_s_star[0]));
    const float wu_raw = (1.0f - cfg_scale) * s;
    const float wu = isfinite(wu_raw) ? wu_raw : 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float c = finite_or_zero(vc[i]);
        const float u = finite_or_zero(vu[i]);
        const float tc = (cfg_scale != 0.0f) ? (cfg_scale * c) : 0.0f;
        v_out[i] = (wu != 0.0f) ? fmaf(wu, u, tc) : tc;
    }
}

/* ---- Guidance: APG (arXiv:2410.02416) deterministic FP64 2-pass reduction ---- */

__global__ void gd_apg_reduce1_kernel(
    const float* __restrict__ vc,
    const float* __restrict__ vu,
    float* __restrict__ mom, /* nullable; updated in-place m = beta*m + (vc - vu) */
    float beta,
    double* __restrict__ partials, /* [3 * gridDim.x]: ||d||^2, <d, vc>, ||vc||^2 */
    int64_t n)
{
    double ld2 = 0.0, ldc = 0.0, lc2 = 0.0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float c = finite_or_zero(vc[i]);
        const float u = finite_or_zero(vu[i]);
        float df = c - u;
        if (mom != nullptr) {
            df = fmaf(beta, finite_or_zero(mom[i]), df);
            mom[i] = finite_or_zero(df);
        }
        const double dd = static_cast<double>(finite_or_zero(df));
        const double dc = static_cast<double>(c);
        ld2 = fma(dd, dd, ld2);
        ldc = fma(dd, dc, ldc);
        lc2 = fma(dc, dc, lc2);
    }
    ld2 = warp_sum_f64(ld2);
    ldc = warp_sum_f64(ldc);
    lc2 = warp_sum_f64(lc2);
    __shared__ double s_d2[8];
    __shared__ double s_dc[8];
    __shared__ double s_c2[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { s_d2[warp] = ld2; s_dc[warp] = ldc; s_c2[warp] = lc2; }
    __syncthreads();
    if (warp == 0) {
        double a = (lane < 8) ? s_d2[lane] : 0.0;
        double b = (lane < 8) ? s_dc[lane] : 0.0;
        double c = (lane < 8) ? s_c2[lane] : 0.0;
        a = warp_sum_f64(a);
        b = warp_sum_f64(b);
        c = warp_sum_f64(c);
        if (lane == 0) {
            partials[blockIdx.x]                 = a;
            partials[gridDim.x + blockIdx.x]     = b;
            partials[2u * gridDim.x + blockIdx.x] = c;
        }
    }
}

__global__ void gd_apg_finalize_kernel(
    const double* __restrict__ partials,
    int32_t num_blocks,
    double norm_threshold,
    double eta,
    double* __restrict__ out_coeffs) /* [0] = d_scale, [1] = vc_proj_coeff */
{
    const int tid = threadIdx.x;
    double a = (tid < num_blocks) ? partials[tid]                  : 0.0;
    double b = (tid < num_blocks) ? partials[num_blocks + tid]     : 0.0;
    double c = (tid < num_blocks) ? partials[2 * num_blocks + tid] : 0.0;
    a = warp_sum_f64(a);
    b = warp_sum_f64(b);
    c = warp_sum_f64(c);
    __shared__ double s_a[8];
    __shared__ double s_b[8];
    __shared__ double s_c[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) { s_a[warp] = a; s_b[warp] = b; s_c[warp] = c; }
    __syncthreads();
    if (warp == 0) {
        double td2 = (lane < 8) ? s_a[lane] : 0.0;
        double tdc = (lane < 8) ? s_b[lane] : 0.0;
        double tc2 = (lane < 8) ? s_c[lane] : 0.0;
        td2 = warp_sum_f64(td2);
        tdc = warp_sum_f64(tdc);
        tc2 = warp_sum_f64(tc2);
        if (lane == 0) {
            double d_scale = 1.0;
            if (norm_threshold > 0.0 && isfinite(td2) && td2 > 0.0) {
                const double d_norm = sqrt(td2);
                if (d_norm > norm_threshold) d_scale = norm_threshold / d_norm;
            }
            /* Note: scaling d by d_scale scales <d, vc> by d_scale as well!
             * p = d_scaled + (eta - 1) * (<d_scaled, vc> / ||vc||^2) * vc */
            const double proj = (isfinite(tc2) && tc2 > 1e-24 && isfinite(tdc))
                                ? (d_scale * tdc / tc2) : 0.0;
            const double vc_coeff = (eta - 1.0) * proj;
            out_coeffs[0] = f64_fit_f32_or_zero(d_scale);
            out_coeffs[1] = f64_fit_f32_or_zero(vc_coeff);
        }
    }
}

__global__ void gd_apg_apply_kernel(
    const float* vc,
    const float* vu,
    const float* __restrict__ mom, /* nullable */
    const double* __restrict__ d_coeffs,
    float cfg_scale,
    float* v_out,
    int64_t n)
{
    const float g = cfg_scale - 1.0f;
    const float d_scale  = static_cast<float>(f64_fit_f32_or_zero(d_coeffs[0]));
    const float vc_coeff = static_cast<float>(f64_fit_f32_or_zero(d_coeffs[1]));
    const float wc_raw = isfinite(g) ? fmaf(g, vc_coeff, 1.0f) : 0.0f;
    const float wd_raw = isfinite(g) ? (g * d_scale) : 0.0f;
    const float wc = isfinite(wc_raw) ? wc_raw : 0.0f;
    const float wd = isfinite(wd_raw) ? wd_raw : 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float c = finite_or_zero(vc[i]);
        const float d = (mom != nullptr) ? finite_or_zero(mom[i])
                                         : finite_or_zero(c - finite_or_zero(vu[i]));
        const float tc = (wc != 0.0f) ? (wc * c) : 0.0f;
        v_out[i] = (wd != 0.0f) ? fmaf(wd, d, tc) : tc;
    }
}

/* ---- Guidance: FreSca spatial DoG (arXiv:2504.02154, separable 5-tap Gaussian) ---- */

__global__ void gd_fresca_blur_h_kernel(
    const float* __restrict__ vc,
    const float* __restrict__ vu,
    float* __restrict__ tmp,
    int32_t C, int32_t H, int32_t W)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int32_t c = static_cast<int32_t>(blockIdx.z);
    if (x >= W || y >= H || c >= C) return;
    const int64_t row = (static_cast<int64_t>(c) * H + y) * W;
    auto df = [vc, vu, row](int32_t xx) -> float {
        return finite_or_zero(vc[row + xx]) - finite_or_zero(vu[row + xx]);
    };
    tmp[row + x] = 0.0625f * (df(reflect101(x - 2, W)) + df(reflect101(x + 2, W)))
                 + 0.2500f * (df(reflect101(x - 1, W)) + df(reflect101(x + 1, W)))
                 + 0.3750f *  df(x);
}

__global__ void gd_fresca_blur_v_apply_kernel(
    const float* vc,
    const float* vu,
    const float* __restrict__ tmp,
    float* v_out,
    int32_t C, int32_t H, int32_t W,
    float cfg_scale, float s_low, float s_high)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int32_t c = static_cast<int32_t>(blockIdx.z);
    if (x >= W || y >= H || c >= C) return;
    const int64_t ch_base = static_cast<int64_t>(c) * H * W;
    auto tp = [tmp, ch_base, W, x](int32_t yy) -> float {
        return tmp[ch_base + static_cast<int64_t>(yy) * W + x];
    };
    const float d_low = 0.0625f * (tp(reflect101(y - 2, H)) + tp(reflect101(y + 2, H)))
                      + 0.2500f * (tp(reflect101(y - 1, H)) + tp(reflect101(y + 1, H)))
                      + 0.3750f *  tp(y);
    const int64_t idx = ch_base + static_cast<int64_t>(y) * W + x;
    const float u = finite_or_zero(vu[idx]);
    const float d = finite_or_zero(vc[idx]) - u;
    const float d_scaled = fmaf(s_low - s_high, d_low, s_high * d);
    v_out[idx] = fmaf(cfg_scale, d_scaled, u);
}

/* ---- P2 Deterministic Noise Init (Philox4x32-10 + optional 3-octave color + FP64 renorm) ---- */

__global__ void p2_noise_white_kernel(
    float* __restrict__ out,
    int64_t n,
    uint2 key,
    uint32_t sub_lo,
    uint32_t sub_hi)
{
    const int64_t n_pairs = (n + 1) >> 1;
    const int64_t stride  = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < n_pairs; p += stride) {
        const uint32_t plo = static_cast<uint32_t>(static_cast<uint64_t>(p) & 0xFFFFFFFFULL);
        const uint32_t phi = static_cast<uint32_t>(static_cast<uint64_t>(p) >> 32);
        const uint4 r = philox4x32_10(make_uint4(plo, phi, sub_lo, sub_hi), key);
        const float u1 = u32_to_u01_open(r.x);
        const float u2 = (static_cast<float>(r.y) + 0.5f) * 2.3283064365386963e-10f;
        const float rad = sqrtf(fmaxf(0.0f, -2.0f * __logf(u1)));
        float sn, cs;
        __sincosf(kTwoPiF * u2, &sn, &cs);
        const int64_t i0 = p << 1;
        out[i0] = rad * cs;
        if (i0 + 1 < n) out[i0 + 1] = rad * sn;
    }
}

template <int kMode>
__global__ void p2_noise_colored_kernel(
    float* __restrict__ out,
    int32_t C, int32_t H, int32_t W,
    uint2 key, uint32_t sub_tag,
    float color_alpha)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t y = static_cast<int32_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int32_t c = static_cast<int32_t>(blockIdx.z);
    if (x >= W || y >= H || c >= C) return;
    const uint32_t uc = static_cast<uint32_t>(c);
    const float w0 = philox_gauss_single(key, sub_tag ^ 0x10000000u, uc, y, x);
    const float o1 = sample_octave_bilinear(key, sub_tag ^ 0x20000001u, uc, y, x,
                                            max(1, (H + 1) >> 1), max(1, (W + 1) >> 1), 0.5f);
    const float o2 = sample_octave_bilinear(key, sub_tag ^ 0x30000002u, uc, y, x,
                                            max(1, (H + 3) >> 2), max(1, (W + 3) >> 2), 0.25f);
    const float o3 = sample_octave_bilinear(key, sub_tag ^ 0x40000003u, uc, y, x,
                                            max(1, (H + 7) >> 3), max(1, (W + 7) >> 3), 0.125f);
    float col;
    if constexpr (kMode == FDIT_NOISE_PINK) {
        /* 1/f amplitude ~ octave scale [1, 2, 4] normalized by 1/sqrt(1+4+16) = 1/sqrt(21). */
        col = (o1 + 2.0f * o2 + 4.0f * o3) * 0.21821789023599236f;
    } else {
        /* Pyramid multi-scale [0.5, 0.25, 0.125] normalized by 1/sqrt(0.328125). */
        col = (0.5f * o1 + 0.25f * o2 + 0.125f * o3) * 1.7457431218879391f;
    }
    const int64_t idx = (static_cast<int64_t>(c) * H + y) * W + x;
    out[idx] = fmaf(color_alpha, col - w0, w0);
}

/* Exact per-channel FP64 zero-mean, unit-variance re-normalization (1 CTA per channel, zero atomics). */
__global__ void p2_renorm_per_channel_kernel(float* __restrict__ data, int32_t C, int64_t hw) {
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    if (c >= C || hw < 2) return;
    float* row = data + static_cast<int64_t>(c) * hw;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ double s_buf[8];

    double lsum = 0.0;
    for (int64_t i = tid; i < hw; i += blockDim.x) lsum += static_cast<double>(row[i]);
    lsum = warp_sum_f64(lsum);
    if (lane == 0) s_buf[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
        double s = (lane < 8) ? s_buf[lane] : 0.0;
        s = warp_sum_f64(s);
        if (lane == 0) s_buf[0] = s / static_cast<double>(hw);
    }
    __syncthreads();
    const double mean = s_buf[0];
    __syncthreads();

    double lvar = 0.0;
    for (int64_t i = tid; i < hw; i += blockDim.x) {
        const double d = static_cast<double>(row[i]) - mean;
        lvar = fma(d, d, lvar);
    }
    lvar = warp_sum_f64(lvar);
    if (lane == 0) s_buf[warp] = lvar;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? s_buf[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) {
            const double var = v / static_cast<double>(hw);
            s_buf[0] = (var > 1e-24 && isfinite(var)) ? (1.0 / sqrt(var)) : 0.0;
        }
    }
    __syncthreads();
    const double inv_std = s_buf[0];
    if (inv_std <= 0.0) return;

    for (int64_t i = tid; i < hw; i += blockDim.x) {
        row[i] = static_cast<float>((static_cast<double>(row[i]) - mean) * inv_std);
    }
}

/* ---- P2 RF forward re-noise: x_t = (1 - sigma) * x0 + sigma * eps ---- */

template <bool kHasMask>
__global__ void p2_rf_renoise_kernel(
    const float* x0,
    const float* eps,
    float w0, float w1,
    const float* __restrict__ mask, int32_t mask_hw,
    float* out_f32,
    uint16_t* __restrict__ out_bf16,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float b = x0[i];
        float res;
        if constexpr (kHasMask) {
            const float m = mask[i % static_cast<int64_t>(mask_hw)];
            if (!isfinite(m) || !(m > 0.0f)) {
                out_f32[i] = b;
                if (out_bf16 != nullptr) out_bf16[i] = st_f32_bf16(b);
                continue;
            }
            const float t0 = (w0 != 0.0f) ? (w0 * b) : 0.0f;
            const float xt = (w1 != 0.0f) ? fmaf(w1, eps[i], t0) : t0;
            const float mc = fminf(m, 1.0f);
            res = (mc >= 1.0f) ? xt : fmaf(mc, xt - b, b);
        } else {
            const float t0 = (w0 != 0.0f) ? (w0 * b) : 0.0f;
            res = (w1 != 0.0f) ? fmaf(w1, eps[i], t0) : t0;
        }
        out_f32[i] = res;
        if (out_bf16 != nullptr) out_bf16[i] = st_f32_bf16(res);
    }
}

static bool validate_sampler_config(const FditSamplerConfig& c) {
    if (c.sampler_type < FDIT_SAMPLER_EULER || c.sampler_type > FDIT_SAMPLER_RES_3S) return false;
    if (!std::isfinite(c.res2s_c2) || c.res2s_c2 < 1e-6 || c.res2s_c2 > 1.0) return false;
    if (c.er_sde_max_stage < 1 || c.er_sde_max_stage > 3) return false;
    if (!std::isfinite(c.er_sde_s_noise) || c.er_sde_s_noise < 0.0) return false;
    if (!std::isfinite(c.er_sde_stop_sigma) || c.er_sde_stop_sigma < 0.0) return false;
    if (!std::isfinite(c.ge_gamma)) return false;
    return true;
}

/* ---- FM-36 E1-v2c Slice 1: LanPaint-RF (arXiv:2502.03491) planner + kernels ---- */

static bool validate_lanpaint_config(const FditLanPaintConfig& c) {
    if (c.num_inner_steps < 0 || c.num_inner_steps > 64) return false;
    if (!std::isfinite(c.step_size) || c.step_size < 0.0 || c.step_size > 2.0) return false;
    if (!std::isfinite(c.friction) || c.friction <= 0.0 || c.friction > 1000.0) return false;
    if (!std::isfinite(c.lambda) || c.lambda < -1.0 || c.lambda > 32.0) return false;
    if (!std::isfinite(c.beta) || c.beta < 0.0 || c.beta > 4.0) return false;
    if (!std::isfinite(c.sigma_min) || c.sigma_min <= 0.0 || c.sigma_min > 1.0) return false;
    if (!std::isfinite(c.sigma_max) || c.sigma_max < c.sigma_min || c.sigma_max > 1.0) return false;
    if (!std::isfinite(c.noise_scale) || c.noise_scale < 0.0 || c.noise_scale > 2.0) return false;
    /* big_score_clip <= 0 is legal: the kernel treats bdmax <= 0 as "unclipped BiG". */
    if (!std::isfinite(c.big_score_clip)) return false;
    return true;
}

static inline bool lanpaint_plan_fit_f32(const FditLanPaintStepPlan& p) {
    return fits_f32(p.sigma) && fits_f32(p.one_minus_sigma) && fits_f32(p.lambda_eff) &&
           fits_f32(p.noise_scale) && fits_f32(p.big_dev_max) &&
           fits_f32(p.phi00_x) && fits_f32(p.phi01_x) && fits_f32(p.phi10_x) && fits_f32(p.phi11_x) &&
           fits_f32(p.l00_x) && fits_f32(p.l10_x) && fits_f32(p.l11_x) &&
           fits_f32(p.phi00_y) && fits_f32(p.phi01_y) && fits_f32(p.phi10_y) && fits_f32(p.phi11_y) &&
           fits_f32(p.l00_y) && fits_f32(p.l10_y) && fits_f32(p.l11_y);
}

/* Exact exponential-integrator OU system for the canonical unit-mass FLD
 * (dz = sqrt(G)*p*dtau, dp = -G*p*dtau + sqrt(G)*(C-z)*dtau + sqrt(2G)*sigma*dW).
 * Phi = exp(A*h) with A = [[0, s], [-s, -G]] written as alpha*I + as*A; L is the
 * cancellation-free Cholesky of I_2 - Phi*Phi^T (unit diffusion), so that
 * ||Phi*Phi^T + L*L^T - I||_max ~ 0 holds by construction. */
struct LanPaintOdu {
    double phi00, phi01, phi10, phi11;
    double l00, l10, l11;
};

static bool lanpaint_ou_system(double G, double h, LanPaintOdu& out) {
    /* Non-positive step: Phi == I and Q == I_2 - Phi*Phi^T == 0, so L == 0. */
    if (!(h > 0.0)) {
        out.phi00 = 1.0; out.phi01 = 0.0; out.phi10 = 0.0; out.phi11 = 1.0;
        out.l00 = 0.0; out.l10 = 0.0; out.l11 = 0.0;
        return true;
    }
    const double Delta = 0.25 * G * G - G;
    const double s = std::sqrt(G);
    double alpha = 0.0, as = 0.0;
    /* Critical band widened to 1e-9 so G ~ 4 stays on one smooth branch: the old
     * 1e-12 band flipped branches at |Delta| ~ 1e-11 and left a ~2.7e-12 residual
     * in ||Phi*Phi^T + L*L^T - I|| near the critical friction. */
    if (Delta > 1e-9) {
        /* Overdamped: rationalized mu1 avoids cancellation for large G. */
        const double kappa = std::sqrt(Delta);
        const double mu1 = -G / (0.5 * G + kappa);
        const double mu2 = -(0.5 * G + kappa);
        const double d = mu1 - mu2;
        const double E1 = std::exp(mu1 * h);
        const double E2 = std::exp(mu2 * h);
        as = (std::fabs(d * h) < 1e-5) ? (E2 * std::expm1(d * h) / d) : ((E1 - E2) / d);
        /* Trace identity: trace(Phi) = E1 + E2 and Phi = alpha*I + as*A with
         * trace(A) = -G give 2*alpha - G*as = E1 + E2, hence alpha = 0.5*(E1+E2) +
         * 0.5*G*as is exact and cancellation-free as d -> 0 (G -> 4 critical). */
        alpha = 0.5 * (E1 + E2) + 0.5 * G * as;
    } else if (Delta < -1e-9) {
        /* Underdamped: e0*sin(omega*h)/omega with Taylor guard for tiny omega*h. */
        const double omega = std::sqrt(-Delta);
        const double e0 = std::exp(-0.5 * G * h);
        const double th = omega * h;
        as = (th < 1e-5) ? (e0 * h * (1.0 - th * th / 6.0)) : (e0 * std::sin(th) / omega);
        alpha = e0 * std::cos(th) + 0.5 * G * as;
    } else {
        /* Critical (|Delta| <= 1e-9): nilpotent Taylor in dh2 = Delta*h*h. */
        const double dh2 = Delta * h * h;
        const double e0 = std::exp(-0.5 * G * h);
        as = e0 * h * (1.0 + dh2 / 6.0);
        alpha = e0 * (1.0 + dh2 / 2.0 + 0.5 * G * h * (1.0 + dh2 / 6.0));
    }
    out.phi00 = alpha;
    out.phi01 = s * as;
    out.phi10 = -s * as;
    out.phi11 = alpha - G * as;
    /* Cholesky of Q = I_2 - Phi*Phi^T (cancellation-free via expm1). */
    const double one_m_det = -std::expm1(-G * h);
    const double q00 = std::max(0.0, one_m_det - G * as * out.phi00);
    const double q11 = std::max(0.0, one_m_det + G * as * out.phi11);
    const double q01 = G * s * as * as;
    out.l00 = std::sqrt(q00);
    const double s11 = std::sqrt(q11);
    /* Clamp l10 into [-s11, s11] so q11 - l10^2 >= 0 keeps l11 real even when
     * rounding pushes q01/l00 slightly outside the Cholesky cone. */
    const double l10_raw = (out.l00 > 1e-15) ? (q01 / out.l00) : 0.0;
    out.l10 = std::min(s11, std::max(-s11, l10_raw));
    out.l11 = std::sqrt(std::max(0.0, q11 - out.l10 * out.l10));
    return std::isfinite(out.phi00) && std::isfinite(out.phi01) && std::isfinite(out.phi10) &&
           std::isfinite(out.phi11) && std::isfinite(out.l00) && std::isfinite(out.l10) &&
           std::isfinite(out.l11);
}

template <bool kHasMask, bool kBf16V, bool kBypass>
static __global__ void lp_inner_step_kernel(
    const float* z_in,
    const float* q_in,
    const void* v_ptr,
    const float* y0,
    const float* mask,
    int32_t mask_hw,
    float phix00, float phix01, float phix10, float phix11,
    float chx00, float chx10, float chx11,
    float phiy00, float phiy01, float phiy10, float phiy11,
    float chy00, float chy10, float chy11,
    float sigma_f, float oms_f, float lam_f, float ns_f, float bdmax_f,
    int32_t reset_mom, int32_t lock_flag,
    uint64_t seed, uint64_t subseq,
    float* z_out,
    float* q_out,
    uint16_t* z_next_bf16,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint2 key = make_uint2(static_cast<uint32_t>(seed),
                                 static_cast<uint32_t>(seed >> 32));
    const uint32_t sub_lo = static_cast<uint32_t>(subseq);
    const uint32_t sub_hi = static_cast<uint32_t>(subseq >> 32);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        if constexpr (kBypass) {
            /* Strict 0-ULP bypass: raw bit-copy of z_in (NULL q/v/y0 allowed). */
            z_out[i] = __uint_as_float(__float_as_uint(z_in[i]));
            /* reset_mom zeroes q_out even with NULL q_in; otherwise strict copy. */
            if (reset_mom != 0) {
                if (q_out != nullptr) q_out[i] = 0.0f;
            } else if (q_in != nullptr && q_out != nullptr) {
                q_out[i] = q_in[i];
            }
            if (z_next_bf16 != nullptr) z_next_bf16[i] = st_f32_bf16(z_in[i]);
            continue;
        }
        const float zi_raw = z_in[i];
        const float zi = finite_or_zero(zi_raw);
        const float qi_raw = (q_in != nullptr) ? q_in[i] : 0.0f;
        const float qi = (reset_mom != 0) ? 0.0f : finite_or_zero(qi_raw);
        float v;
        if constexpr (kBf16V) {
            v = ld_bf16_f32(static_cast<const uint16_t*>(v_ptr) + i);
        } else {
            v = static_cast<const float*>(v_ptr)[i];
        }
        v = finite_or_zero(v);
        float m_raw = 1.0f;
        if constexpr (kHasMask) m_raw = mask[i % static_cast<int64_t>(mask_hw)];

        /* Box-Muller pairs via Philox4x32-10 (zero noise VRAM). The Langevin
         * noise scales with the flow sigma (FLD sqrt(2G)*sigma*dW) times the
         * config noise_scale: nm = noise_scale * sigma. */
        const uint4 r = philox4x32_10(
            make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32), sub_lo, sub_hi), key);
        const float u1 = u32_to_u01_open(r.x);
        const float u2 = (static_cast<float>(r.y) + 0.5f) * 2.3283064365386963e-10f;
        const float rad = sqrtf(fmaxf(0.0f, -2.0f * __logf(u1)));
        float sn, cs;
        __sincosf(kTwoPiF * u2, &sn, &cs);
        const float xi1 = rad * cs;
        const float xi2 = rad * sn;
        /* Stage Y reuses the SAME (xi1, xi2) pair: the soft-mask blend keeps the
         * Langevin variance at sigma^2 instead of doubling it per stage. */
        const float nm = ns_f * sigma_f;

        /* BiG score: z0_hat = z - sigma*v; C_x = (1-sigma)*z0_hat and the y-target
         * C_y = (1-sigma)*y + bp. The BiG push bp is consumed ONLY when lambda_eff > 0
         * and is CLIPPED only when big_dev_max > 0, so big_score_clip <= 0 means
         * "unclipped BiG" (BiG still active). NULL y0 falls back to yi == z0h. */
        const float z0h = zi - sigma_f * v;
        const float cx = oms_f * z0h;
        /* y0 may be NULL (mask == NULL path): yi falls back to z0h so cy == cx. */
        const float yi = (y0 != nullptr) ? finite_or_zero(y0[i]) : z0h;
        float bp = 0.0f;
        float cy;
        if (lam_f <= -1.0f) {
            /* BiG disabled: the y-system collapses onto the x-system (C_y == C_x). */
            cy = cx;
        } else {
            bp = lam_f * oms_f * (yi - z0h);
            /* Clip ONLY when both the BiG weight and the clip scale are positive. */
            if (lam_f > 0.0f && bdmax_f > 0.0f) bp = fminf(fmaxf(bp, -bdmax_f), bdmax_f);
            cy = fmaf(oms_f, yi, bp);
        }

        /* Stage X (step h): OU transition of (z,q) toward C_x from the ORIGINAL
         * state. The momentum equilibrium drift is -phi10*C (the stationary
         * point of the centered system is (z,p) = (C, 0)). */
        const float zx = phix00 * zi + phix01 * qi + chx00 * nm * xi1 + (1.0f - phix00) * cx;
        const float qx = phix10 * zi + phix11 * qi + (chx10 * xi1 + chx11 * xi2) * nm - phix10 * cx;

        if (kHasMask && (lock_flag != 0)) {
            /* beta == 0 lock mode: known/masked-out elements are strict 0-ULP
             * bitwise copies of the inputs; unlocked elements run the base
             * x-system only (no BiG painting). */
            if (!(m_raw > 0.0f) || !isfinite(m_raw)) {
                /* Raw uint32 bit-copies of z_in/q_in (strict 0-ULP lock). */
                z_out[i] = __uint_as_float(__float_as_uint(zi_raw));
                /* reset_momentum is a global override: locked elements keep the strict
                 * 0-ULP z copy but their momentum is zeroed like every other element. */
                q_out[i] = (reset_mom != 0) ? 0.0f : __uint_as_float(__float_as_uint(qi_raw));
                if (z_next_bf16 != nullptr) z_next_bf16[i] = st_f32_bf16(zi_raw);
            } else {
                z_out[i] = zx;
                q_out[i] = qx;
                if (z_next_bf16 != nullptr) z_next_bf16[i] = st_f32_bf16(zx);
            }
            continue;
        }

        /* Stage Y (step h_y = beta*h): parallel BiG-corrected transition toward
         * C_y from the SAME original state (never chained onto Stage X), reusing
         * the single (xi1, xi2) Box-Muller pair. */
        const float zy = phiy00 * zi + phiy01 * qi + chy00 * nm * xi1 + (1.0f - phiy00) * cy;
        const float qy = phiy10 * zi + phiy11 * qi + (chy10 * xi1 + chy11 * xi2) * nm - phiy10 * cy;

        /* Mask-modulated blend (polarity fixed): w = 1 - clamp(finite_or_zero(m), 0, 1);
         * m == 1 (painted/unlocked) -> w == 0 -> pure x-system, m == 0 (known) ->
         * w == 1 -> full BiG y-system. No mask => w == 0 (pure x-system, yi == z0h). */
        float w = 0.0f;
        if constexpr (kHasMask) {
            const float mc = finite_or_zero(m_raw);
            w = 1.0f - fminf(fmaxf(mc, 0.0f), 1.0f);
        }
        const float zo = fmaf(w, zy - zx, zx);
        const float qo = fmaf(w, qy - qx, qx);
        z_out[i] = zo;
        q_out[i] = qo;
        if (z_next_bf16 != nullptr) z_next_bf16[i] = st_f32_bf16(zo);
    }
}

template <bool kHasMask, bool kBf16V, bool kApply>
static __global__ void sarg_guidance_kernel(
    const void* v_base,
    const void* v_aas,
    const float* mask,
    int32_t mask_hw,
    float rmgs,
    float diff_clip,
    float* v_out_f32,
    uint16_t* v_out_bf16,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float m = 1.0f;
        if constexpr (kHasMask) m = mask[i % static_cast<int64_t>(mask_hw)];
        const bool lockm = (!(m > 0.0f) || !isfinite(m));
        if (!kApply || lockm) {
            /* Raw bit-copy of v_base (rm_guidance_scale == 0 or m <= 0 / non-finite). */
            float vb;
            if constexpr (kBf16V) {
                vb = ld_bf16_f32(static_cast<const uint16_t*>(v_base) + i);
                if (v_out_f32 != nullptr) v_out_f32[i] = vb;
                if (v_out_bf16 != nullptr) v_out_bf16[i] = static_cast<const uint16_t*>(v_base)[i];
            } else {
                vb = static_cast<const float*>(v_base)[i];
                if (v_out_f32 != nullptr) v_out_f32[i] = vb;
                if (v_out_bf16 != nullptr) v_out_bf16[i] = st_f32_bf16(vb);
            }
            continue;
        }
        float va, vb;
        if constexpr (kBf16V) {
            vb = ld_bf16_f32(static_cast<const uint16_t*>(v_base) + i);
            va = ld_bf16_f32(static_cast<const uint16_t*>(v_aas) + i);
        } else {
            vb = static_cast<const float*>(v_base)[i];
            va = static_cast<const float*>(v_aas)[i];
        }
        /* Clamp the guidance mask to [0, 1]; diff_clip <= 0 disables clipping. */
        const float wc = fminf(fmaxf(finite_or_zero(m), 0.0f), 1.0f);
        const float d_raw = va - vb;
        const float d = (diff_clip > 0.0f) ? fminf(fmaxf(d_raw, -diff_clip), diff_clip) : d_raw;
        const float res = fmaf(rmgs * wc, d, vb);
        if (v_out_f32 != nullptr) v_out_f32[i] = res;
        if (v_out_bf16 != nullptr) v_out_bf16[i] = st_f32_bf16(res);
    }
}

/* ---- Wave FD-W13: FCEdit — Frequency-Calibrated Endpoint Correction
 *      (arXiv:2611.37258) — pure-CUDA zero-cuFFT exact separable 2D DCT-II path.
 *      The orthonormal DCT-II matrix F is orthogonal (F^T F == I), so its exact
 *      inverse is the transposed operator (orthonormal DCT-III):
 *        forward:  X[k] = s_k * sum_n x[n] * cos(pi*(2n+1)*k / (2N)),
 *                  s_0 = sqrt(1/N), s_k = sqrt(2/N)
 *        inverse:  x[n] = sum_k s_k * X[k] * cos(pi*(2n+1)*k / (2N))
 *      i.e. identical angle kernel with the Neumann factor moved from the output
 *      bin onto the input coefficient -- exact real-to-real invertibility for ALL
 *      even/odd latent sizes <= 256 with STACK:0 LOCAL:0 (dynamic SMEM only,
 *      per-thread register accumulation). ---- */

constexpr double kFcEditRMin = 1.0e-3; /* radial clamp r_min for spectral normalization */

/* Device-side double-precision cosine without libdevice trig calls (nvcc gives
 * cos()/sin() a 40-byte stack frame here, violating STACK:0). Pure arithmetic:
 * 2*pi range reduction + fold to [0, pi] + degree-16 Chebyshev series in
 * u = 2r/pi - 1 evaluated by Clenshaw's recurrence (coefficients fitted to
 * cos on [0, pi]; max abs error 4.5e-15 over the full domain, so the DCT-II
 * matches an exact-cos reference to ~W * 5e-15 << 1e-4 parity tolerance). */
__device__ __forceinline__ double fcedit_cos(double x) {
    static constexpr double kCheb[17] = {
        -8.445600738296754e-17, -1.133648177811748,
         3.330669073875470e-16,  1.380717765871913e-01,
        -2.220446049250313e-16, -4.490714246555430e-03,
         1.110223024625157e-16,  6.770127584148408e-05,
        -2.220446049250313e-16, -5.891295329872011e-07,
        -2.220446049250313e-16,  3.338058794616451e-09,
        -1.665334536937735e-16, -1.329758870521415e-11,
         1.665334536937735e-16,  3.888908901889411e-14,
         0.0
    };
    const double two_pi     = 6.283185307179586;
    const double inv_two_pi = 0.1591549430918953;
    const double kr = rint(x * inv_two_pi);
    double r = x - kr * two_pi;          /* [-pi, pi] */
    if (r < 0.0) r = -r;                 /* [0, pi]   */
    const double u = r * (2.0 / kPiD) - 1.0;
    double b1 = 0.0, b2 = 0.0;
#pragma unroll
    for (int k = 16; k >= 1; --k) {
        const double t = b1;
        b1 = kCheb[k] + 2.0 * u * b1 - b2;
        b2 = t;
    }
    return kCheb[0] + u * b1 - b2;
}

/* One axis of the separable orthonormal 2D DCT-II / IDCT-II pair (FP32 rotation
 * recurrence). blockIdx.x selects the vector; srow holds N samples in dynamic
 * SMEM; every thread owns one output index and advances a unit-step cosine/sine
 * rotation along the sample axis, hoisting ALL trig out of the inner loop:
 *   forward DCT-II : out[j] = s_j * sum_n x[n]*cos(pi*(2n+1)*j/(2N)),
 *                    seed angle pi*j/(2N) in [0,pi/2), step pi*j/N in [0,pi)
 *   inverse DCT-III: out[j] = sum_i s_i*x[i]*cos(pi*(2j+1)*i/(2N)),
 *                    start angle 0 (c=1,s=0 exact), step pi*(2j+1)/(2N) < pi
 * Seed/step sine terms are computed IN FP64 via sin(a) = cos(pi/2 - a) BEFORE
 * the float cast -- sqrt(1-cd*cd) suffers 163x small-angle cancellation at N=256
 * (round-trip error 1.13e-3 > 1e-4); the phase-shifted cosine drops it to ~1.7e-5.
 * Exact transpose inverse: C^T C == I. STACK:0 LOCAL:0 (no libdevice trig). */
template <bool kInverse>
__global__ void fcedit_row_dct_kernel(const float* in, float* out, int32_t W) {
    extern __shared__ float srow[];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(W);
    const float Wf = static_cast<float>(W);
    const double inv2W = 1.0 / (2.0 * static_cast<double>(W));
    const double stepW = kPiD / static_cast<double>(W);
    if (!kInverse) {
        for (int32_t i = threadIdx.x; i < W; i += blockDim.x) srow[i] = in[base + i];
        __syncthreads();
        for (int32_t j = threadIdx.x; j < W; j += blockDim.x) {
            const double jd = static_cast<double>(j);
            const double a_seed = jd * inv2W * kPiD; /* [0, pi/2) */
            const double a_step = jd * stepW;        /* [0, pi)   */
            const float cd = static_cast<float>(fcedit_cos(a_seed));
            const float sd = static_cast<float>(fcedit_cos(0.5 * kPiD - a_seed));
            const float wd = static_cast<float>(fcedit_cos(a_step));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_step));
            float c = cd, s = sd, acc = 0.0f;
            for (int32_t n = 0; n < W; ++n) {
                acc += c * srow[n];
                const float nc = c * wd - s * ws;
                s = c * ws + s * wd;
                c = nc;
            }
            const float sc = (j == 0) ? (1.0f / sqrtf(Wf)) : (sqrtf(2.0f / Wf));
            out[base + j] = acc * sc;
        }
    } else {
        /* Inverse folds the Neumann factor onto the gathered coefficients (s_i*X[i]). */
        for (int32_t i = threadIdx.x; i < W; i += blockDim.x) {
            const float sc = (i == 0) ? (1.0f / sqrtf(Wf)) : (sqrtf(2.0f / Wf));
            srow[i] = in[base + i] * sc;
        }
        __syncthreads();
        for (int32_t j = threadIdx.x; j < W; j += blockDim.x) {
            const double jd = static_cast<double>(j);
            const double a_inv = (2.0 * jd + 1.0) * inv2W * kPiD; /* (0, pi) */
            const float wd = static_cast<float>(fcedit_cos(a_inv));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_inv));
            float c = 1.0f, s = 0.0f, acc = 0.0f; /* exact start at angle 0 */
            for (int32_t i = 0; i < W; ++i) {
                acc += c * srow[i];
                const float nc = c * wd - s * ws;
                s = c * ws + s * wd;
                c = nc;
            }
            out[base + j] = acc;
        }
    }
}

/* Column-axis variant: blockIdx.x enumerates (channel c, column x); samples are
 * gathered strided (stride W) into dynamic SMEM, transformed along y, scattered
 * back. Same FP32 rotation-recurrence forward/inverse semantics as the row kernel. */
template <bool kInverse>
__global__ void fcedit_col_dct_kernel(const float* in, float* out, int32_t H, int32_t W) {
    extern __shared__ float scol[];
    const int32_t c = blockIdx.x / W;
    const int32_t x = blockIdx.x - c * W;
    const int64_t cbase = static_cast<int64_t>(c) * static_cast<int64_t>(H) * W + x;
    const float Hf = static_cast<float>(H);
    const double inv2H = 1.0 / (2.0 * static_cast<double>(H));
    const double stepH = kPiD / static_cast<double>(H);
    if (!kInverse) {
        for (int32_t y = threadIdx.x; y < H; y += blockDim.x) {
            scol[y] = in[cbase + static_cast<int64_t>(y) * W];
        }
        __syncthreads();
        for (int32_t jy = threadIdx.x; jy < H; jy += blockDim.x) {
            const double jdy = static_cast<double>(jy);
            const double a_seed = jdy * inv2H * kPiD; /* [0, pi/2) */
            const double a_step = jdy * stepH;        /* [0, pi)   */
            const float cd = static_cast<float>(fcedit_cos(a_seed));
            const float sd = static_cast<float>(fcedit_cos(0.5 * kPiD - a_seed));
            const float wd = static_cast<float>(fcedit_cos(a_step));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_step));
            float cc = cd, ss = sd, acc = 0.0f;
            for (int32_t j = 0; j < H; ++j) {
                acc += cc * scol[j];
                const float nc = cc * wd - ss * ws;
                ss = cc * ws + ss * wd;
                cc = nc;
            }
            const float sc = (jy == 0) ? (1.0f / sqrtf(Hf)) : (sqrtf(2.0f / Hf));
            out[cbase + static_cast<int64_t>(jy) * W] = acc * sc;
        }
    } else {
        for (int32_t y = threadIdx.x; y < H; y += blockDim.x) {
            const float sc = (y == 0) ? (1.0f / sqrtf(Hf)) : (sqrtf(2.0f / Hf));
            scol[y] = in[cbase + static_cast<int64_t>(y) * W] * sc;
        }
        __syncthreads();
        for (int32_t jy = threadIdx.x; jy < H; jy += blockDim.x) {
            const double jdy = static_cast<double>(jy);
            const double a_inv = (2.0 * jdy + 1.0) * inv2H * kPiD; /* (0, pi) */
            const float wd = static_cast<float>(fcedit_cos(a_inv));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_inv));
            float cc = 1.0f, ss = 0.0f, acc = 0.0f; /* exact start at angle 0 */
            for (int32_t i = 0; i < H; ++i) {
                acc += cc * scol[i];
                const float nc = cc * wd - ss * ws;
                ss = cc * ws + ss * wd;
                cc = nc;
            }
            out[cbase + static_cast<int64_t>(jy) * W] = acc;
        }
    }
}

/* Elementwise endpoint discrepancy: delta_i = x_src - Z_edit + t_i*(v_tar_cfg - v_src_cond). */
__global__ void fcedit_prep_kernel(
    const float* x_src, const float* z_edit,
    const float* v_tar_cfg, const float* v_src_cond,
    float* delta_out, int64_t n, float t_i) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const double td = static_cast<double>(t_i);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double d = static_cast<double>(x_src[i]) - static_cast<double>(z_edit[i])
                       + td * (static_cast<double>(v_tar_cfg[i]) - static_cast<double>(v_src_cond[i]));
        delta_out[i] = static_cast<float>(d);
    }
}

/* Frequency-wise Wiener weight applied to DCT coefficients (in place):
 *   S(r) = (r_min / max(r,r_min))^beta  (ratio form: normalized so DC S(0)=1 and
 *          immune to 0/0=NaN underflow at large beta)
 *   W(t,r) = ((1-t)^2 S) / ((1-t)^2 S + n0 t^tau max(r,r_min)^-nu)
 *   coef <- coef * W(t_i,r) / max(c_w, 1e-6)
 * Noise term is short-circuited when n0 == 0 or t^tau == 0 to avoid 0*Inf=NaN. */
__global__ void fcedit_wiener_kernel(
    float* coef, int32_t H, int32_t W, int64_t n,
    float t_i, float beta_, float n0_, float tau_, float nu_, float cw_) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const double bd = static_cast<double>(beta_);
    const double nd = static_cast<double>(n0_);
    const double tud = static_cast<double>(tau_);
    const double nud = static_cast<double>(nu_);
    const double td = static_cast<double>(t_i);
    const double tpow = (td > 0.0) ? pow(td, tud) : 0.0; /* guard non-finite t^tau */
    const double om2 = (1.0 - td) * (1.0 - td);
    const double cw_eff = fmax(static_cast<double>(cw_), 1.0e-6);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int32_t kx = static_cast<int32_t>(i % W);
        const int32_t ky = static_cast<int32_t>((i / W) % H);
        const double fx = static_cast<double>(kx) / static_cast<double>(W);
        const double fy = static_cast<double>(ky) / static_cast<double>(H);
        const double r = hypot(fy, fx);
        const double rcl = fmax(r, kFcEditRMin);
        const double S = pow(kFcEditRMin / rcl, bd); /* ratio form: no 0/0 at large beta */
        const double noise = (nd == 0.0 || tpow == 0.0) ? 0.0 : nd * tpow * pow(rcl, -nud);
        const double num = om2 * S;
        const double den = num + noise;
        const double wt = (den > 0.0) ? (num / den) : 0.0;
        coef[i] = static_cast<float>(static_cast<double>(coef[i]) * wt / cw_eff);
    }
}

/* Mask-free soft gate decomposition + in-place endpoint update.
 * One thread per spatial pixel p; FP64 accumulation over channels.
 * kSgd=false -> G(p) = 1.0 everywhere (paper ablation path). */
template <bool kSgd>
__global__ void fcedit_gate_update_kernel(
    float* z_edit, const float* v_src_cfg, const float* v_tar_cfg,
    const float* delta_bar, float* gate_opt,
    int32_t channels, int64_t hw, float dt_i, float alpha, float eps) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const double dtd = static_cast<double>(dt_i);
    const double ald = static_cast<double>(alpha);
    const double epsd = static_cast<double>(eps);
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < hw; p += stride) {
        double dot = 0.0, n2 = 0.0, e_edit_sq = 0.0, e_corr_sq = 0.0;
        if (kSgd) {
            for (int32_t c = 0; c < channels; ++c) {
                const int64_t idx = static_cast<int64_t>(c) * hw + p;
                const double vt = static_cast<double>(v_tar_cfg[idx]);
                const double vs = static_cast<double>(v_src_cfg[idx]);
                dot += vt * vs;
                n2 += vs * vs;
            }
        }
        /* norm2_c == squared L2 norm; proj = <vtar,vsrc> / max(||vsrc||^2, eps) -> exact
         * orthogonal decomposition v_tar_perp = v_tar_cfg - proj * v_src_cfg. */
        const double proj = kSgd ? (dot / fmax(n2, epsd)) : 0.0;
        for (int32_t c = 0; c < channels; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * hw + p;
            if (kSgd) {
                const double vt = static_cast<double>(v_tar_cfg[idx]);
                const double vs = static_cast<double>(v_src_cfg[idx]);
                const double ue = dtd * (vt - proj * vs);
                e_edit_sq += ue * ue;
            }
            const double db = static_cast<double>(delta_bar[idx]);
            e_corr_sq += db * db;
        }
        double G;
        if (kSgd) {
            const double e_edit = sqrt(e_edit_sq / static_cast<double>(channels));
            const double e_corr = sqrt(e_corr_sq / static_cast<double>(channels));
            G = e_edit / (e_edit + ald * e_corr + epsd);
        } else {
            G = 1.0;
        }
        if (gate_opt != nullptr) gate_opt[p] = static_cast<float>(G);
        for (int32_t c = 0; c < channels; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * hw + p;
            const double ue = dtd * (static_cast<double>(v_tar_cfg[idx]) - static_cast<double>(v_src_cfg[idx]));
            const double db = static_cast<double>(delta_bar[idx]);
            /* SGD on: gated blend; SGD off (ablation): full u_edit + u_corr. */
            const double upd = kSgd ? (G * ue + (1.0 - G) * (ald * db)) : (ue + ald * db);
            z_edit[idx] = static_cast<float>(static_cast<double>(z_edit[idx]) + upd);
        }
    }
}

} /* anonymous namespace */

struct fdit_sampler_state {
    FditSamplerConfig cfg{};
    int64_t           num_elems = 0;
    DevBuf            buf_cur;   /* current x0 (or v for GRAD_EST) */
    DevBuf            buf_h1;    /* prev x0/v (or stage-0 x0_1 for RES_2S / bootstrap) */
    DevBuf            buf_h2;    /* prev2 x0 (ER_SDE only) */
    float*            p_cur = nullptr;
    float*            p_h1  = nullptr;
    float*            p_h2  = nullptr;
    int32_t           history_len = 0;
    bool              mid_pending = false;
    int32_t           mid_step    = -1;
};

/* ======================================================================== */
/* Wave FD-W31q -- Speed-of-Light sampler kernels. Dynamic per-call opt-out   */
/* via FDIT_SAMPLERS_LEGACY=1 (getenv read on EVERY call, NO static caching). */
/* ALL helpers & kernels below are FILE-SCOPE static (internal linkage), so   */
/* the object keeps EXACTLY 29 FDIT_API exports and EXACTLY 55 global T       */
/* symbols; every legacy kernel inside the anonymous namespace stays verbatim.*/
/* ======================================================================== */

static inline bool fdit_samplers_use_legacy() {
    const char* v = std::getenv("FDIT_SAMPLERS_LEGACY");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/* ---- A. FCEdit SoL kernels ---- */

/* prep delta_i = x_src - z_edit + t_i*(v_tar_cfg - v_src_cond) in PURE FP32
 * (eliminates the legacy per-element FP64 pipeline). Aligned float4 fast path
 * when all five pointers are 16B-aligned + scalar tail. */
template <bool kAligned>
__launch_bounds__(256)
static __global__ void fcedit_prep_sol_kernel(
    const float* x_src, const float* z_edit,
    const float* v_tar_cfg, const float* v_src_cond,
    float* delta_out, int64_t n, float t_i)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if constexpr (kAligned) {
        const int64_t n4 = n >> 2;
        const float4* xs = reinterpret_cast<const float4*>(x_src);
        const float4* zs = reinterpret_cast<const float4*>(z_edit);
        const float4* vt = reinterpret_cast<const float4*>(v_tar_cfg);
        const float4* vs = reinterpret_cast<const float4*>(v_src_cond);
        float4*       dr = reinterpret_cast<float4*>(delta_out);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const float4 a = xs[i], b = zs[i], c = vt[i], d = vs[i];
            float4 o;
            o.x = fmaf(t_i, c.x - d.x, a.x - b.x);
            o.y = fmaf(t_i, c.y - d.y, a.y - b.y);
            o.z = fmaf(t_i, c.z - d.z, a.z - b.z);
            o.w = fmaf(t_i, c.w - d.w, a.w - b.w);
            dr[i] = o;
        }
        const int64_t ti = (n4 << 2) + threadIdx.x;
        if (blockIdx.x == 0u && ti < n) {
            delta_out[ti] = fmaf(t_i, v_tar_cfg[ti] - v_src_cond[ti], x_src[ti] - z_edit[ti]);
        }
        return;
    }
    if constexpr (!kAligned) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        delta_out[i] = fmaf(t_i, v_tar_cfg[i] - v_src_cond[i], x_src[i] - z_edit[i]);
    }
    }
}

/* One axis of the separable orthonormal 2D DCT-II / IDCT-II pair, SoL variant:
 * up to 4 rows per CTA sharing ONE set of FP64 trig seeds/steps per frequency
 * (4x fewer fcedit_cos evaluations). Forward folds even/odd symmetry
 *   e[j] = r[j] + r[W-1-j], o[j] = r[j] - r[W-1-j], j < W/2,
 *   g[j] = even-k ? e[j] : o[j]   (cos(pi*k - a) == (-1)^k cos(a)),
 * halving the inner loop to W/2 MACs; odd W adds the middle element r[W/2]
 * with sign ((k & 2) ? -1 : +1) for even k only (cos(m*pi) at k=2m, and
 * cos(pi*k/2) == 0 for odd k). Inverse folds the Neumann scale onto the load
 * and shares wd/ws across all 4 rows in registers (acc0..acc3). */
template <bool kInverse>
static __global__ void fcedit_row_dct_sol_kernel(
    const float* in, float* out, int32_t W, int32_t nrows)
{
    extern __shared__ float srow[]; /* 4 * W floats */
    const int32_t row0 = blockIdx.x * 4;
    const float Wf = static_cast<float>(W);
    const double inv2W = 1.0 / (2.0 * static_cast<double>(W));
    const double stepW = kPiD / static_cast<double>(W);
    const int32_t half = W >> 1;
    const bool oddW = (W & 1) != 0;
    const int32_t mid = oddW ? (W >> 1) : 0;

    /* Load phase (clamped rows keep every accumulator well-defined). */
    {
        const int32_t r0 = (row0 + 0 < nrows) ? row0 + 0 : nrows - 1;
        const int32_t r1 = (row0 + 1 < nrows) ? row0 + 1 : nrows - 1;
        const int32_t r2 = (row0 + 2 < nrows) ? row0 + 2 : nrows - 1;
        const int32_t r3 = (row0 + 3 < nrows) ? row0 + 3 : nrows - 1;
        for (int32_t i = threadIdx.x; i < W; i += blockDim.x) {
            if (!kInverse) {
                srow[0 * W + i] = in[static_cast<int64_t>(r0) * W + i];
                srow[1 * W + i] = in[static_cast<int64_t>(r1) * W + i];
                srow[2 * W + i] = in[static_cast<int64_t>(r2) * W + i];
                srow[3 * W + i] = in[static_cast<int64_t>(r3) * W + i];
            } else {
                const float sc = (i == 0) ? (1.0f / sqrtf(Wf)) : (sqrtf(2.0f / Wf));
                srow[0 * W + i] = in[static_cast<int64_t>(r0) * W + i] * sc;
                srow[1 * W + i] = in[static_cast<int64_t>(r1) * W + i] * sc;
                srow[2 * W + i] = in[static_cast<int64_t>(r2) * W + i] * sc;
                srow[3 * W + i] = in[static_cast<int64_t>(r3) * W + i] * sc;
            }
        }
    }
    __syncthreads();

    if (!kInverse) {
        for (int32_t k = threadIdx.x; k < W; k += blockDim.x) {
            const double kd = static_cast<double>(k);
            const double a_seed = kd * inv2W * kPiD; /* [0, pi/2) */
            const double a_step = kd * stepW;        /* [0, pi)   */
            const float cd = static_cast<float>(fcedit_cos(a_seed));
            const float sd = static_cast<float>(fcedit_cos(0.5 * kPiD - a_seed));
            const float wd = static_cast<float>(fcedit_cos(a_step));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_step));
            const bool k_even = ((k & 1) == 0);
            const float mid_sign = ((k & 2) ? -1.0f : 1.0f);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float c = cd, s = sd;
            for (int32_t j = 0; j < half; ++j) {
                const float a0 = srow[j],         b0 = srow[W - 1 - j];
                const float a1 = srow[W + j],     b1 = srow[W + W - 1 - j];
                const float a2 = srow[2 * W + j], b2 = srow[3 * W - 1 - j];
                const float a3 = srow[3 * W + j], b3 = srow[4 * W - 1 - j];
                acc0 += c * (k_even ? (a0 + b0) : (a0 - b0));
                acc1 += c * (k_even ? (a1 + b1) : (a1 - b1));
                acc2 += c * (k_even ? (a2 + b2) : (a2 - b2));
                acc3 += c * (k_even ? (a3 + b3) : (a3 - b3));
                const float nc = c * wd - s * ws;
                s = c * ws + s * wd;
                c = nc;
            }
            if (oddW && k_even) {
                acc0 += mid_sign * srow[mid];
                acc1 += mid_sign * srow[W + mid];
                acc2 += mid_sign * srow[2 * W + mid];
                acc3 += mid_sign * srow[3 * W + mid];
            }
            const float sc = (k == 0) ? (1.0f / sqrtf(Wf)) : (sqrtf(2.0f / Wf));
            const int64_t b0o = static_cast<int64_t>(row0) * W;
            out[b0o + k]             = acc0 * sc;
            if (row0 + 1 < nrows) out[b0o + W + k]     = acc1 * sc;
            if (row0 + 2 < nrows) out[b0o + 2 * W + k] = acc2 * sc;
            if (row0 + 3 < nrows) out[b0o + 3 * W + k] = acc3 * sc;
        }
    } else {
        for (int32_t j = threadIdx.x; j < W; j += blockDim.x) {
            const double jd = static_cast<double>(j);
            const double a_inv = (2.0 * jd + 1.0) * inv2W * kPiD; /* (0, pi) */
            const float wd = static_cast<float>(fcedit_cos(a_inv));
            const float ws = static_cast<float>(fcedit_cos(0.5 * kPiD - a_inv));
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float c = 1.0f, s = 0.0f; /* exact start at angle 0 */
            for (int32_t i = 0; i < W; ++i) {
                acc0 += c * srow[i];
                acc1 += c * srow[W + i];
                acc2 += c * srow[2 * W + i];
                acc3 += c * srow[3 * W + i];
                const float nc = c * wd - s * ws;
                s = c * ws + s * wd;
                c = nc;
            }
            const int64_t b0o = static_cast<int64_t>(row0) * W;
            out[b0o + j]             = acc0;
            if (row0 + 1 < nrows) out[b0o + W + j]     = acc1;
            if (row0 + 2 < nrows) out[b0o + 2 * W + j] = acc2;
            if (row0 + 3 < nrows) out[b0o + 3 * W + j] = acc3;
        }
    }
}

/* Fused Coalesced Tiled Column DCT-II + Wiener + Column IDCT-II, IN-PLACE on
 * work_b -- replaces THREE legacy launches (col_dct<false> + wiener +
 * col_dct<true>) and eliminates four full-tensor DRAM passes (including the
 * two uncoalesced stride-W passes). Each CTA owns an H x kTW tile of one
 * channel; dynamic SMEM holds both planes at pitch kTW+1 (bank-conflict free).
 * The forward pass folds even/odd symmetry along y (H/2 inner loop) and every
 * lane sharing a ky reuses the identical FP64 trig seed/step; the coefficient
 * is multiplied IN-REGISTER by ((ky==0) ? 1/H : 2/H) * wt(ky,kx)/cw_eff
 * (forward sc * inverse sc == 1/H or 2/H -- zero sqrtf). Wiener uses the FP32
 * log-ratio form which never over/underflows even at beta=120:
 *   log_ratio = log2(n0*tpow/om2) + beta*log2(rcl/r_min) - nu*log2(rcl)
 *   wt = log_ratio > 80 ? 0 : log_ratio < -80 ? 1 : 1/(1+exp2(log_ratio)),
 * with exact short-circuits om2==0 -> wt=0 and n0*tpow==0 -> wt=1. */
template <int kTW>
__launch_bounds__(256)
static __global__ void fcedit_col_dct_wiener_idct_sol_kernel(
    float* work, int32_t H, int32_t W, int32_t tiles_x,
    float t_i, float beta_, float n0_, float tau_, float nu_, float cw_)
{
    extern __shared__ float smem[];
    const int32_t pitch = kTW + 1;
    float* s_a = smem;
    float* s_b = smem + static_cast<size_t>(H) * pitch;
    const int32_t tx = threadIdx.x;
    const int32_t ty = threadIdx.y;
    const int32_t tile = blockIdx.x % tiles_x;
    const int32_t c    = blockIdx.x / tiles_x;
    const int64_t cbase = static_cast<int64_t>(c) * static_cast<int64_t>(H) * W;
    const int32_t x  = tile * kTW + tx;
    const bool xok = (x < W);
    /* Row-warp trig broadcast geometry: every lane sharing a ky/y reuses ONE
     * FP64 fcedit_cos evaluation computed at tx==0 and broadcast via shfl.
     * kTW=32 -> one row per warp (src lane 0); kTW=16 -> two rows per warp
     * (src lane = lane & ~15). Per-row masks keep shfl_sync legal even when
     * H is not a multiple of blockDim.y (rows iterate different counts). */
    const int32_t lin_lane = ((ty * kTW) + tx) & 31;
    unsigned row_mask;
    int32_t src_lane;
    if (kTW == 32) { row_mask = 0xffffffffu; src_lane = 0; }
    else           { const int32_t grp = lin_lane & 16; row_mask = 0xffffu << grp; src_lane = lin_lane & ~15; }
    const float Hf = static_cast<float>(H);
    const double inv2H = 1.0 / (2.0 * static_cast<double>(H));
    const double stepH = kPiD / static_cast<double>(H);
    const int32_t half = H >> 1;
    const bool oddH = (H & 1) != 0;
    const int32_t mid = oddH ? (H >> 1) : 0;

    /* Wiener scalars (FP32; log-ratio form below is overflow/underflow free). */
    const float om2 = (1.0f - t_i) * (1.0f - t_i);
    const float tpow = (t_i > 0.0f) ? exp2f(tau_ * log2f(t_i)) : 0.0f;
    const float n0_tpow = n0_ * tpow;
    const float cw_eff = fmaxf(cw_, 1.0e-6f);

    /* Step 1: coalesced H x kTW load from work_b into s_a (skip cols >= W). */
    for (int32_t y = ty; y < H; y += blockDim.y) {
        const int64_t idx = cbase + static_cast<int64_t>(y) * W + x;
        s_a[y * pitch + tx] = xok ? work[idx] : 0.0f;
    }
    __syncthreads();

    /* Step 2: forward column DCT-II (s_a -> s_b), symmetry-folded, fused Wiener. */
    for (int32_t ky = ty; ky < H; ky += blockDim.y) {
        const double ky_d = static_cast<double>(ky);
        const double a_seed = ky_d * inv2H * kPiD; /* [0, pi/2) */
        const double a_step = ky_d * stepH;        /* [0, pi)   */
        /* ONE FP64 trig evaluation per ky, broadcast across the row warp. */
        float cd = (tx == 0) ? static_cast<float>(fcedit_cos(a_seed)) : 0.0f;
        float sd = (tx == 0) ? static_cast<float>(fcedit_cos(0.5 * kPiD - a_seed)) : 0.0f;
        float wd = (tx == 0) ? static_cast<float>(fcedit_cos(a_step)) : 0.0f;
        float ws = (tx == 0) ? static_cast<float>(fcedit_cos(0.5 * kPiD - a_step)) : 0.0f;
        cd = __shfl_sync(row_mask, cd, src_lane);
        sd = __shfl_sync(row_mask, sd, src_lane);
        wd = __shfl_sync(row_mask, wd, src_lane);
        ws = __shfl_sync(row_mask, ws, src_lane);
        const bool k_even = ((ky & 1) == 0);
        const float mid_sign = ((ky & 2) ? -1.0f : 1.0f);
        float acc = 0.0f;
        float cc = cd, ss = sd;
        for (int32_t j = 0; j < half; ++j) {
            const float rj  = s_a[j * pitch + tx];
            const float rkj = s_a[(H - 1 - j) * pitch + tx];
            acc += cc * (k_even ? (rj + rkj) : (rj - rkj));
            const float nc = cc * wd - ss * ws;
            ss = cc * ws + ss * wd;
            cc = nc;
        }
        if (oddH && k_even) acc += mid_sign * s_a[mid * pitch + tx];
        /* Fused Wiener weight (exact short-circuits first). */
        float wt;
        if (om2 == 0.0f) {
            wt = 0.0f;
        } else if (n0_tpow == 0.0f) {
            /* Legacy noise == 0 -> wt = (om2*S > 0) ? num/den : 0 with
             * S = pow(r_min/rcl, beta) evaluated in FP64: at large beta*radial
             * ratio S underflows to exactly 0 -> legacy den == 0 -> wt = 0.
             * Reproduce that boundary exactly instead of assuming wt = 1
             * (beta=120 / n0=0 / t_i=0 parity). om2 > 0 here (checked above). */
            const double fxd = static_cast<double>(x) / static_cast<double>(W);
            const double fyd = static_cast<double>(ky) / static_cast<double>(H);
            const double rd  = hypot(fyd, fxd); /* mirrors legacy fcedit_wiener_kernel */
            const double rcl = fmax(rd, kFcEditRMin);
            const double S64 = pow(kFcEditRMin / rcl, static_cast<double>(beta_));
            wt = (S64 > 0.0) ? 1.0f : 0.0f;
        } else {
            const float fx = static_cast<float>(x) / static_cast<float>(W);
            const float fy = static_cast<float>(ky) / Hf;
            const float r = sqrtf(fy * fy + fx * fx);
            const float rcl = fmaxf(r, 1.0e-3f); /* kFcEditRMin radial clamp */
            const float log_ratio = log2f(n0_tpow / om2)
                                  + beta_ * log2f(rcl * 1.0e3f) /* rcl / r_min */
                                  - nu_  * log2f(rcl);
            wt = (log_ratio > 80.0f) ? 0.0f
               : (log_ratio < -80.0f) ? 1.0f
               : (1.0f / (1.0f + exp2f(log_ratio)));
        }
        const float nscale = ((ky == 0) ? (1.0f / Hf) : (2.0f / Hf)) * (wt / cw_eff);
        s_b[ky * pitch + tx] = acc * nscale;
    }
    __syncthreads();

    /* Step 4: inverse column DCT-II (s_b -> work_b, coalesced in-place store). */
    for (int32_t y = ty; y < H; y += blockDim.y) {
        const double yd = static_cast<double>(y);
        const double a_inv = (2.0 * yd + 1.0) * inv2H * kPiD; /* (0, pi) */
        /* ONE FP64 trig evaluation per y, broadcast across the row warp
         * (before the xok skip so every lane stays converged for shfl). */
        float wd = (tx == 0) ? static_cast<float>(fcedit_cos(a_inv)) : 0.0f;
        float ws = (tx == 0) ? static_cast<float>(fcedit_cos(0.5 * kPiD - a_inv)) : 0.0f;
        wd = __shfl_sync(row_mask, wd, src_lane);
        ws = __shfl_sync(row_mask, ws, src_lane);
        if (!xok) continue;
        float cc = 1.0f, ss = 0.0f, acc = 0.0f; /* exact start at angle 0 */
        for (int32_t i = 0; i < H; ++i) {
            acc += cc * s_b[i * pitch + tx];
            const float nc = cc * wd - ss * ws;
            ss = cc * ws + ss * wd;
            cc = nc;
        }
        work[cbase + static_cast<int64_t>(y) * W + x] = acc;
    }
}

/* Mask-free soft gate decomposition + in-place endpoint update, PURE FP32.
 * ONE loop over channels accumulates dot, n2, vt2 and e_corr_sq together;
 * the collinearity fallback pass recomputes e_edit_sq directly ONLY when the
 * closed form vt2 - 2*proj*dot + proj^2*n2 is near-cancellation-prone
 * (vt2 > 0 && est <= 1e-4*vt2), so near-parallel v_tar || v_src never loses
 * precision. Then pure-FP32 z_edit update + optional gate_opt write. */
template <bool kSgd>
static __global__ void fcedit_gate_update_sol_kernel(
    float* z_edit, const float* v_src_cfg, const float* v_tar_cfg,
    const float* delta_bar, float* gate_opt,
    int32_t channels, int64_t hw, float dt_i, float alpha, float eps)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < hw; p += stride) {
        float dot = 0.0f, n2 = 0.0f, vt2 = 0.0f, e_corr_sq = 0.0f;
        if (kSgd) {
            for (int32_t c = 0; c < channels; ++c) {
                const int64_t idx = static_cast<int64_t>(c) * hw + p;
                const float vt = v_tar_cfg[idx];
                const float vs = v_src_cfg[idx];
                dot      = fmaf(vt, vs, dot);
                n2       = fmaf(vs, vs, n2);
                vt2      = fmaf(vt, vt, vt2);
                const float db = delta_bar[idx];
                e_corr_sq = fmaf(db, db, e_corr_sq);
            }
        } else {
            for (int32_t c = 0; c < channels; ++c) {
                const float db = delta_bar[static_cast<int64_t>(c) * hw + p];
                e_corr_sq = fmaf(db, db, e_corr_sq);
            }
        }
        float G;
        if (kSgd) {
            const float proj = dot / fmaxf(n2, eps);
            /* Closed form sum_c (vt - proj*vs)^2 == vt2 - 2*proj*dot + proj^2*n2,
             * but the legacy e_edit is dt_i*(vt - proj*vs): scale by dt_i^2 AFTER
             * the cancellation test on the RAW closed form. */
            const float raw_sq = vt2 - 2.0f * proj * dot + proj * proj * n2;
            float e_edit_sq;
            if (vt2 > 0.0f && raw_sq <= 1e-4f * vt2) {
                /* Near-collinear cancellation guard: direct FP32 recompute. */
                e_edit_sq = 0.0f;
                for (int32_t c = 0; c < channels; ++c) {
                    const int64_t idx = static_cast<int64_t>(c) * hw + p;
                    const float ue = dt_i * (v_tar_cfg[idx] - proj * v_src_cfg[idx]);
                    e_edit_sq = fmaf(ue, ue, e_edit_sq);
                }
            } else {
                e_edit_sq = fmaxf(raw_sq, 0.0f) * (dt_i * dt_i);
            }
            const float e_edit = sqrtf(e_edit_sq / static_cast<float>(channels));
            const float e_corr = sqrtf(e_corr_sq / static_cast<float>(channels));
            G = e_edit / (e_edit + alpha * e_corr + eps);
        } else {
            G = 1.0f;
        }
        if (gate_opt != nullptr) gate_opt[p] = G;
        for (int32_t c = 0; c < channels; ++c) {
            const int64_t idx = static_cast<int64_t>(c) * hw + p;
            const float ue = dt_i * (v_tar_cfg[idx] - v_src_cfg[idx]);
            const float db = delta_bar[idx];
            /* SGD on: gated blend; SGD off (ablation): full u_edit + u_corr. */
            const float upd = kSgd ? (G * ue + (1.0f - G) * (alpha * db)) : (ue + alpha * db);
            z_edit[idx] = z_edit[idx] + upd;
        }
    }
}

/* ---- B. Guidance SoL kernels ---- */

/* Scalar __ldg reduction: ONE flat grid-stride loop. Each element rides the
 * branch-free FP32 FMA path while |c|,|u| <= 1e16 and the FP32 chunk flushes
 * to FP64 every 64 elements; the FIRST hostile element (NaN/Inf or a
 * 1e20..1e37 extreme) switches the thread to inline exact-FP64 accumulation
 * (legacy finite_or_zero + FP64 FMA semantics) for the rest of the sweep --
 * no while/chunk0/benign flag, no second pass over the data. */
/* Occupancy hint for the two scalar reduce kernels: pin 6 CTAs/SM (register
 * cap <= 40) on sm_8x/sm_9x where that fits spill-free; sm_1xx caps tighter
 * and would spill the !kMom variant, so it takes plain (256) there. */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define FDIT_W31Q_REDUCE_LB __launch_bounds__(256)
#else
#define FDIT_W31Q_REDUCE_LB __launch_bounds__(256, 6)
#endif

__launch_bounds__(256, 6)
static __global__ void gd_cfg_zero_reduce1_sol_kernel(
    const float* vc,
    const float* vu,
    double* partials, /* [2 * gridDim.x]: dot then norm2 -- identical layout */
    int64_t n)
{
    double ldot = 0.0, ln2 = 0.0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float fdot = 0.0f, fn2 = 0.0f;
    int cnt = 0;
    bool fp64_mode = false;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float c = __ldg(vc + i);
        const float u = __ldg(vu + i);
        if (!fp64_mode) {
            /* NaN-safe hostile test: fabsf(NaN) > 1e16 is FALSE, so use the
             * negated <= form which catches NaN AND Inf AND extremes. */
            if (!(fabsf(c) <= 1e16f && fabsf(u) <= 1e16f)) {
                /* Hostile element: switch to exact FP64 accumulation here and
                 * keep every remaining element in FP64 too. */
                fp64_mode = true;
                ldot += fdot; ln2 += fn2;
                fdot = 0.0f; fn2 = 0.0f;
            } else {
                fdot = fmaf(c, u, fdot);
                fn2  = fmaf(u, u, fn2);
                if (++cnt == 64) { ldot += fdot; ln2 += fn2; fdot = 0.0f; fn2 = 0.0f; cnt = 0; }
                continue;
            }
        }
        const double cd = static_cast<double>(finite_or_zero(c));
        const double ud = static_cast<double>(finite_or_zero(u));
        ldot = fma(cd, ud, ldot);
        ln2  = fma(ud, ud, ln2);
    }
    if (!fp64_mode) { ldot += fdot; ln2 += fn2; }
    ldot = warp_sum_f64(ldot);
    ln2  = warp_sum_f64(ln2);
    __shared__ double s_dot[8];
    __shared__ double s_n2[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_dot[warp] = ldot;
        s_n2[warp]  = ln2;
    }
    __syncthreads();
    if (warp == 0) {
        double d = (lane < 8) ? s_dot[lane] : 0.0;
        double q = (lane < 8) ? s_n2[lane]  : 0.0;
        d = warp_sum_f64(d);
        q = warp_sum_f64(q);
        if (lane == 0) {
            partials[blockIdx.x]              = d;
            partials[gridDim.x + blockIdx.x]  = q;
        }
    }
}

/* Scalar __ldg reduction: ONE flat grid-stride loop. Each element rides the
 * branch-free FP32 FMA path while |df|,|c| <= 1e16 and the FP32 chunk flushes
 * to FP64 every 64 elements; the FIRST hostile element switches the thread to
 * inline exact-FP64 accumulation (legacy finite_or_zero + FP64 FMA semantics)
 * for the rest of the sweep. In kMom mode the momentum buffer is updated
 * exactly ONCE per element by the fast pass (plain load+store -- never __ldg:
 * mom is written by THIS kernel), so the FP64 tail READS the already-written
 * mom[i] plainly and NEVER writes it again -- no double update. No
 * while/chunk0/benign flag, no second pass over the data. */
template <bool kMom>
FDIT_W31Q_REDUCE_LB
static __global__ void gd_apg_reduce1_sol_kernel(
    const float* vc,
    const float* vu,
    float* mom, /* nullable when !kMom; updated in-place m = beta*m + (vc - vu) */
    float beta,
    double* partials, /* [3 * gridDim.x]: ||d||^2, <d, vc>, ||vc||^2 */
    int64_t n)
{
    double ld2 = 0.0, ldc = 0.0, lc2 = 0.0;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float fd2 = 0.0f, fdc = 0.0f, fc2 = 0.0f;
    int cnt = 0;
    bool fp64_mode = false;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        /* Raw loads first: the !kMom fast path skips finite_or_zero entirely
         * (register-lean); sanitization happens only in the kMom update and
         * in the FP64 fallthrough below. */
        const float craw = __ldg(vc + i);
        const float uraw = __ldg(vu + i);
        float c, u, df;
        if constexpr (kMom) {
            c = finite_or_zero(craw);
            u = finite_or_zero(uraw);
            df = c - u;
            /* Plain loads/stores on mom: written by THIS kernel, so no
             * __ldg caching may be used on either side of the update. */
            df = fmaf(beta, finite_or_zero(mom[i]), df);
            mom[i] = finite_or_zero(df); /* single in-place update per element */
        } else {
            c = craw; u = uraw; df = c - u;
        }
        if (!fp64_mode) {
            /* NaN-safe hostile test: fabsf(NaN) > 1e16 is FALSE, so use the
             * negated <= form which catches NaN AND Inf AND extremes. */
            if (!(fabsf(df) <= 1e16f && fabsf(c) <= 1e16f)) {
                /* Hostile element: switch to exact FP64 accumulation here and
                 * keep every remaining element in FP64 too. */
                fp64_mode = true;
                ld2 += fd2; ldc += fdc; lc2 += fc2;
                fd2 = 0.0f; fdc = 0.0f; fc2 = 0.0f;
            } else {
                fd2 = fmaf(df, df, fd2);
                fdc = fmaf(df, c, fdc);
                fc2 = fmaf(c, c, fc2);
                if (++cnt == 64) { ld2 += fd2; ldc += fdc; lc2 += fc2; fd2 = 0.0f; fdc = 0.0f; fc2 = 0.0f; cnt = 0; }
                continue;
            }
        }
        /* FP64 fallthrough: re-sanitize from the RAW values with the exact
         * legacy semantics (kMom already wrote mom[i], so df there is the
         * stored value; !kMom recomputes cf - uf from sanitized raws).
         * Cast to DOUBLE before multiplying: |df| up to ~1e38 would overflow
         * an FP32 product (legacy accumulates in FP64 FMA). */
        float cf, df64;
        if constexpr (kMom) {
            cf   = finite_or_zero(craw);
            df64 = finite_or_zero(mom[i]); /* already written above; plain load */
        } else {
            cf   = finite_or_zero(craw);
            df64 = finite_or_zero(cf - finite_or_zero(uraw));
        }
        const double dd = static_cast<double>(df64);
        const double dc = static_cast<double>(cf);
        ld2 = fma(dd, dd, ld2);
        ldc = fma(dd, dc, ldc);
        lc2 = fma(dc, dc, lc2);
    }
    if (!fp64_mode) { ld2 += fd2; ldc += fdc; lc2 += fc2; }
    ld2 = warp_sum_f64(ld2);
    ldc = warp_sum_f64(ldc);
    lc2 = warp_sum_f64(lc2);
    __shared__ double s_d2[8];
    __shared__ double s_dc[8];
    __shared__ double s_c2[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { s_d2[warp] = ld2; s_dc[warp] = ldc; s_c2[warp] = lc2; }
    __syncthreads();
    if (warp == 0) {
        double a = (lane < 8) ? s_d2[lane] : 0.0;
        double b = (lane < 8) ? s_dc[lane] : 0.0;
        double cc = (lane < 8) ? s_c2[lane] : 0.0;
        a = warp_sum_f64(a);
        b = warp_sum_f64(b);
        cc = warp_sum_f64(cc);
        if (lane == 0) {
            partials[blockIdx.x]                  = a;
            partials[gridDim.x + blockIdx.x]      = b;
            partials[2u * gridDim.x + blockIdx.x] = cc;
        }
    }
}

/* Scalar apply templated on momentum presence: when kMom the vu stream is
 * NEVER loaded (d comes straight from the updated momentum buffer). NON-
 * restrict on vc/vu/v_out: in-place aliasing (v_out == v_cond) allowed. */
template <bool kMom>
__launch_bounds__(256)
static __global__ void gd_apg_apply_sol_kernel(
    const float* vc,
    const float* vu, /* unused when kMom */
    const float* mom, /* used when kMom */
    const double* d_coeffs,
    float cfg_scale,
    float* v_out,
    int64_t n)
{
    const float g = cfg_scale - 1.0f;
    const float d_scale  = static_cast<float>(f64_fit_f32_or_zero(d_coeffs[0]));
    const float vc_coeff = static_cast<float>(f64_fit_f32_or_zero(d_coeffs[1]));
    const float wc_raw = isfinite(g) ? fmaf(g, vc_coeff, 1.0f) : 0.0f;
    const float wd_raw = isfinite(g) ? (g * d_scale) : 0.0f;
    const float wc = isfinite(wc_raw) ? wc_raw : 0.0f;
    const float wd = isfinite(wd_raw) ? wd_raw : 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        /* PLAIN load on vc: v_out may alias vc in place, so no __ldg caching
         * may be used on the read side of the same element. */
        const float c = finite_or_zero(vc[i]);
        float d;
        if constexpr (kMom) {
            d = finite_or_zero(__ldg(mom + i)); /* vu stream never touched */
        } else {
            d = finite_or_zero(c - finite_or_zero(__ldg(vu + i)));
        }
        const float tc = (wc != 0.0f) ? (wc * c) : 0.0f;
        v_out[i] = (wd != 0.0f) ? fmaf(wd, d, tc) : tc;
    }
}

/* ---- C. Vectorized vel_to_x0 SoL kernel ---- */

/* out = x - sigma*v in PURE FP32 with the exact legacy expression
 * fmaf(-sigma, v, x) -> 0-ULP bit-exact parity. The kAligned fast path
 * processes TWO elements per iteration: float2 for FP32 / uint32 +
 * __bfloat1622float2 for BF16; the odd tail element is handled by block 0
 * thread 0. The scalar fallback (kAligned=false) covers unaligned pointers.
 * NON-restrict on z_t/vel/out: in-place aliasing (out == z_t) is allowed. */
template <bool kBf16, bool kAligned>
__launch_bounds__(256)
static __global__ void smp_vel_to_x0_sol_kernel(
    const float* z_t,
    const void* v_ptr,
    float sigma,
    float* out_x0,
    int64_t n)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if constexpr (kAligned) {
        const int64_t npair = n >> 1;
        const float2* x2p = reinterpret_cast<const float2*>(z_t);
        float2* o2p = reinterpret_cast<float2*>(out_x0);
        if (!kBf16) {
            const float2* v2p = reinterpret_cast<const float2*>(v_ptr);
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npair; i += stride) {
                const float2 x = x2p[i], v = v2p[i];
                float2 o;
                o.x = (sigma != 0.0f) ? fmaf(-sigma, v.x, x.x) : x.x;
                o.y = (sigma != 0.0f) ? fmaf(-sigma, v.y, x.y) : x.y;
                o2p[i] = o;
            }
        } else {
            const uint32_t* v1p = reinterpret_cast<const uint32_t*>(v_ptr);
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < npair; i += stride) {
                const float2 x = x2p[i];
                const uint32_t vb = v1p[i];
                /* Low 16 bits -> even element, high 16 bits -> odd element. */
                __nv_bfloat162_raw r;
                r.x = static_cast<unsigned short>(vb & 0xffffu);
                r.y = static_cast<unsigned short>(vb >> 16);
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r));
                float2 o;
                o.x = (sigma != 0.0f) ? fmaf(-sigma, f.x, x.x) : x.x;
                o.y = (sigma != 0.0f) ? fmaf(-sigma, f.y, x.y) : x.y;
                o2p[i] = o;
            }
        }
        /* Odd tail element n-1 (single thread). */
        if ((n & 1) != 0 && blockIdx.x == 0u && threadIdx.x == 0u) {
            const int64_t ti = n - 1;
            const float vv = kBf16 ? ld_bf16_f32(static_cast<const uint16_t*>(v_ptr) + ti)
                                   : static_cast<const float*>(v_ptr)[ti];
            out_x0[ti] = (sigma != 0.0f) ? fmaf(-sigma, vv, z_t[ti]) : z_t[ti];
        }
    } else {
        const float*    vf = static_cast<const float*>(v_ptr);
        const uint16_t* vb = static_cast<const uint16_t*>(v_ptr);
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
            const float vv = kBf16 ? ld_bf16_f32(vb + i) : vf[i];
            out_x0[i] = (sigma != 0.0f) ? fmaf(-sigma, vv, z_t[i]) : z_t[i];
        }
    }
}

extern "C" {

/* ---- 1. Pure-CPU FP64 Schedulers ---- */

FDIT_API double fdit_beta_ppf_f64(double p, double alpha, double beta) {
    try {
        return beta_ppf_impl(p, alpha, beta);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

FDIT_API void fdit_sched_default_params(FditSchedParams* out_params) {
    if (!out_params) return;
    out_params->steps            = 20;
    out_params->lat_h            = 64;
    out_params->lat_w            = 64;
    out_params->apply_flux_shift = -1; /* auto: shift on FLUX2/BETA57/BETA, raw on others */
    out_params->denoise          = 1.0;
    out_params->mu_delta         = 0.0;
    out_params->beta_alpha       = 0.6;
    out_params->beta_beta        = 0.6;
    out_params->tan_slope        = 0.35;
    out_params->tan_pivot        = 0.55;
    out_params->tan_two_stage    = 0;
    out_params->tan_middle       = 0.5;
    out_params->tan_middle_sigma = 0.0; /* <= 0 -> 0.5 * sigma_max */
    out_params->tan_slope2       = 0.35;
    out_params->tan_pivot2       = 0.55;
    out_params->lq_threshold     = 0.025;
    out_params->lq_linear_steps  = 0;   /* <= 0 -> steps / 2 */
    out_params->sigma_min        = 0.01;
    out_params->sigma_max        = 1.0;
}

FDIT_API int32_t fdit_build_sigmas_f64(
    int32_t scheduler_type,
    const FditSchedParams* params,
    double* out_sigmas)
{
    if (!params || !out_sigmas) return -1;
    if (scheduler_type < FDIT_SCHED_FLUX2 || scheduler_type > FDIT_SCHED_GITS) return -2;
    const int32_t T = params->steps;
    if (T < 1 || T > kMaxSteps) return -2;
    if (!std::isfinite(params->denoise) || params->denoise <= 0.0 || params->denoise > 1.0) return -2;
    if (!std::isfinite(params->mu_delta) || std::fabs(params->mu_delta) > 50.0) return -2;
    const double smax = params->sigma_max;
    if (!std::isfinite(smax) || smax <= 0.0 || smax > 1e6) return -2;
    if (params->apply_flux_shift < -1 || params->apply_flux_shift > 1) return -2;

    try {
        const bool default_shift = (scheduler_type == FDIT_SCHED_FLUX2 ||
                                    scheduler_type == FDIT_SCHED_BETA57 ||
                                    scheduler_type == FDIT_SCHED_BETA);
        const bool do_shift = (params->apply_flux_shift == -1)
                              ? default_shift
                              : (params->apply_flux_shift != 0);

        double emu = 1.0;
        if (do_shift) {
            if (params->lat_h <= 0 || params->lat_w <= 0 ||
                params->lat_h > kMaxSpatialDim || params->lat_w > kMaxSpatialDim) return -2;
            const int64_t seq = static_cast<int64_t>(params->lat_h) * params->lat_w;
            const double mu = compute_flux2_empirical_mu(seq, T) + params->mu_delta;
            if (!std::isfinite(mu) || std::fabs(mu) > 30.0) return -2;
            emu = std::exp(mu);
        }

        const double d_T = static_cast<double>(T);
        switch (scheduler_type) {
            case FDIT_SCHED_FLUX2: {
                for (int32_t i = 0; i < T; ++i) {
                    const double u = (params->denoise == 1.0)
                        ? (1.0 - static_cast<double>(i) / d_T)
                        : (params->denoise * (1.0 - static_cast<double>(i) / d_T));
                    out_sigmas[i] = (do_shift ? apply_mu_shift(u, emu) : u) * smax;
                }
                out_sigmas[T] = 0.0;
                break;
            }
            case FDIT_SCHED_BETA57:
            case FDIT_SCHED_BETA: {
                const double alpha = (scheduler_type == FDIT_SCHED_BETA57) ? 0.5 : params->beta_alpha;
                const double beta  = (scheduler_type == FDIT_SCHED_BETA57) ? 0.7 : params->beta_beta;
                if (!std::isfinite(alpha) || !std::isfinite(beta) ||
                    alpha <= 0.0 || beta <= 0.0 || alpha > 1e4 || beta > 1e4) return -2;
                for (int32_t i = 0; i < T; ++i) {
                    const double p = 1.0 - static_cast<double>(i) / d_T;
                    double u = beta_ppf_impl(p, alpha, beta);
                    if (!std::isfinite(u)) return -3;
                    if (params->denoise < 1.0) u *= params->denoise;
                    out_sigmas[i] = (do_shift ? apply_mu_shift(u, emu) : u) * smax;
                }
                out_sigmas[T] = 0.0;
                break;
            }
            case FDIT_SCHED_BONG_TANGENT: {
                if (!std::isfinite(params->tan_slope) || params->tan_slope < 0.0 ||
                    !std::isfinite(params->tan_pivot) || params->tan_pivot < 0.0 || params->tan_pivot > 1.0)
                    return -2;
                const double s0 = smax * params->denoise;
                if (params->tan_two_stage != 0 && T >= 2) {
                    if (!std::isfinite(params->tan_middle) || params->tan_middle <= 0.0 || params->tan_middle >= 1.0 ||
                        !std::isfinite(params->tan_slope2) || params->tan_slope2 < 0.0 ||
                        !std::isfinite(params->tan_pivot2) || params->tan_pivot2 < 0.0 || params->tan_pivot2 > 1.0 ||
                        !std::isfinite(params->tan_middle_sigma))
                        return -2;
                    int32_t m_step = static_cast<int32_t>(std::llround(params->tan_middle * d_T));
                    m_step = std::max(1, std::min(T - 1, m_step));
                    const double s_mid = (params->tan_middle_sigma > 0.0)
                        ? (params->tan_middle_sigma * params->denoise)
                        : (0.5 * s0);
                    if (!(s_mid > 0.0 && s_mid < s0)) return -2;
                    fill_atan_segment(m_step, s0, s_mid, params->tan_slope, params->tan_pivot, out_sigmas);
                    fill_atan_segment(T - m_step, s_mid, 0.0, params->tan_slope2, params->tan_pivot2, out_sigmas + m_step);
                } else {
                    fill_atan_segment(T, s0, 0.0, params->tan_slope, params->tan_pivot, out_sigmas);
                }
                if (do_shift) {
                    for (int32_t i = 0; i < T; ++i) {
                        out_sigmas[i] = apply_mu_shift(out_sigmas[i] / smax, emu) * smax;
                    }
                }
                out_sigmas[T] = 0.0;
                break;
            }
            case FDIT_SCHED_LINEAR_QUADRATIC: {
                const double theta = params->lq_threshold;
                if (!std::isfinite(theta) || theta <= 0.0 || theta >= 1.0) return -2;
                if (T == 1) {
                    out_sigmas[0] = (do_shift ? apply_mu_shift(params->denoise, emu) : params->denoise) * smax;
                    out_sigmas[1] = 0.0;
                } else {
                    const int32_t L = (params->lq_linear_steps > 0) ? params->lq_linear_steps : (T / 2);
                    if (L < 1 || L >= T) return -2;
                    const int32_t Q = T - L;
                    const double dL = static_cast<double>(L);
                    const double dQ = static_cast<double>(Q);
                    /* Require y'(T) > 0 so quadratic segment remains strictly monotonic. */
                    if (theta >= (2.0 * dL) / (d_T + dL)) return -2;
                    const double diff = dL - theta * d_T;
                    const double a = diff / (dL * dQ * dQ);
                    const double b = theta / dL - 2.0 * diff / (dQ * dQ);
                    const double c = a * dL * dL;
                    for (int32_t i = 0; i < T; ++i) {
                        const double di = static_cast<double>(i);
                        const double y = (i < L) ? (di * theta / dL) : (a * di * di + b * di + c);
                        double u = std::min(1.0, std::max(0.0, 1.0 - y));
                        if (params->denoise < 1.0) u *= params->denoise;
                        out_sigmas[i] = (do_shift ? apply_mu_shift(u, emu) : u) * smax;
                    }
                    out_sigmas[T] = 0.0;
                }
                break;
            }
            case FDIT_SCHED_KL_OPTIMAL: {
                const double smin = params->sigma_min;
                if (!std::isfinite(smin) || smin <= 0.0 || smin >= smax) return -2;
                if (T == 1) {
                    out_sigmas[0] = (do_shift ? apply_mu_shift(params->denoise, emu) : params->denoise) * smax;
                    out_sigmas[1] = 0.0;
                } else {
                    const double s_hi = smax * params->denoise;
                    const double s_lo = std::min(smin, s_hi * 0.5);
                    const double a_min = std::atan(s_lo);
                    const double a_max = std::atan(s_hi);
                    const double inv_tm1 = 1.0 / static_cast<double>(T - 1);
                    for (int32_t i = 0; i < T; ++i) {
                        const double u = static_cast<double>(i) * inv_tm1;
                        double s = std::tan(u * a_min + (1.0 - u) * a_max);
                        if (do_shift) s = apply_mu_shift(std::min(1.0, std::max(0.0, s / smax)), emu) * smax;
                        out_sigmas[i] = s;
                    }
                    out_sigmas[T] = 0.0;
                }
                break;
            }
            case FDIT_SCHED_GITS: {
                /* Optimal GITS schedule: coefficient-based DP allocation of the log-sigma interval
                 * [log s_lo, log s_hi]. Minimizing sum_i w_i * d_i^2 with per-step weights
                 * w_i = 1/(i+1) (early steps dominate the ODE discretization error) has the
                 * closed-form DP optimum d_i proportional to (i+1), i.e. the cumulative log
                 * decrement grows as i*(i+1)/2 -- a strictly monotone, endpoint-exact upgrade of
                 * the plain geometric ramp. Optional FLUX mu-shift applied like KL_OPTIMAL. */
                const double smin = params->sigma_min;
                if (!std::isfinite(smin) || smin <= 0.0 || smin >= smax) return -2;
                if (T == 1) {
                    out_sigmas[0] = (do_shift ? apply_mu_shift(params->denoise, emu) : params->denoise) * smax;
                    out_sigmas[1] = 0.0;
                } else {
                    const double s_hi = smax * params->denoise;
                    const double s_lo = std::min(smin, s_hi * 0.5);
                    const double lhi = std::log(s_hi);
                    const double span = std::log(s_lo) - lhi; /* < 0 */
                    const double dT = static_cast<double>(T);
                    /* P1 fix: normalize by sum_{i<T-1} (i+1) = (T-1)*T/2 so the LAST step
                     * (i = T-1) lands exactly on s_lo. */
                    const double denom = dT * (dT - 1.0) / 2.0;
                    for (int32_t i = 0; i < T; ++i) {
                        const double di = static_cast<double>(i);
                        const double frac = (di * (di + 1.0) / 2.0) / denom; /* in [0, 1) */
                        double s = std::exp(lhi + span * frac);
                        if (do_shift) s = apply_mu_shift(std::min(1.0, std::max(0.0, s / smax)), emu) * smax;
                        out_sigmas[i] = s;
                    }
                    out_sigmas[T] = 0.0;
                }
                break;
            }
            default:
                return -2;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_build_sigmas_f32(
    int32_t scheduler_type,
    const FditSchedParams* params,
    float* out_sigmas)
{
    if (!params || !out_sigmas) return -1;
    if (params->steps < 1 || params->steps > kMaxSteps) return -2;
    try {
        std::vector<double> tmp(static_cast<size_t>(params->steps) + 1u);
        const int32_t rc = fdit_build_sigmas_f64(scheduler_type, params, tmp.data());
        if (rc != 0) return rc;
        for (int32_t i = 0; i <= params->steps; ++i) {
            out_sigmas[i] = static_cast<float>(tmp[static_cast<size_t>(i)]);
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_slice_sigmas_denoise_f64(
    const double* full_sigmas,
    int32_t full_steps,
    double denoise,
    double sigma_start,
    double* out_sigmas,
    int32_t max_out_len,
    int32_t* out_steps)
{
    if (!full_sigmas || !out_sigmas || !out_steps) return -1;
    if (full_steps < 1 || full_steps > kMaxSteps || max_out_len < 2) return -2;
    if (!std::isfinite(denoise) || !std::isfinite(sigma_start)) return -2;
    const int32_t eff_max = std::min(max_out_len, full_steps + 2);
    const size_t in_b = (static_cast<size_t>(full_steps) + 1u) * sizeof(double);
    const size_t out_b = static_cast<size_t>(eff_max) * sizeof(double);
    if (full_sigmas != out_sigmas && ptr_ranges_overlap(full_sigmas, in_b, out_sigmas, out_b)) return -2;

    try {
        for (int32_t i = 0; i <= full_steps; ++i) {
            if (!std::isfinite(full_sigmas[i]) || full_sigmas[i] < 0.0) return -2;
            if (i > 0 && full_sigmas[i] > full_sigmas[i - 1]) return -2;
        }
        if (full_sigmas[0] <= 0.0) return -2;
        std::vector<double> res;
        res.reserve(static_cast<size_t>(full_steps) + 2u);
        if (sigma_start > 0.0) {
            const double cap = std::min(sigma_start, full_sigmas[0]);
            res.push_back(cap);
            for (int32_t i = 0; i <= full_steps; ++i) {
                if (full_sigmas[i] < cap - 1e-12) res.push_back(full_sigmas[i]);
            }
            if (res.back() > 0.0) res.push_back(0.0);
        } else {
            if (denoise <= 0.0 || denoise > 1.0) return -2;
            int32_t keep = static_cast<int32_t>(std::llround(static_cast<double>(full_steps) * denoise));
            keep = std::max(1, std::min(full_steps, keep));
            const int32_t start_idx = full_steps - keep;
            for (int32_t i = start_idx; i <= full_steps; ++i) res.push_back(full_sigmas[i]);
            if (res.back() > 0.0) res.push_back(0.0);
        }
        if (res.size() < 2u) return -2;
        if (static_cast<int32_t>(res.size()) > max_out_len) return -4;
        for (size_t i = 0; i < res.size(); ++i) out_sigmas[i] = res[i];
        *out_steps = static_cast<int32_t>(res.size()) - 1;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_slice_sigmas_denoise_f32(
    const float* full_sigmas,
    int32_t full_steps,
    float denoise,
    float sigma_start,
    float* out_sigmas,
    int32_t max_out_len,
    int32_t* out_steps)
{
    if (!full_sigmas || !out_sigmas || !out_steps) return -1;
    if (full_steps < 1 || full_steps > kMaxSteps || max_out_len < 2) return -2;
    const int32_t eff_max = std::min(max_out_len, full_steps + 2);
    const size_t in_b = (static_cast<size_t>(full_steps) + 1u) * sizeof(float);
    const size_t out_b = static_cast<size_t>(eff_max) * sizeof(float);
    if (full_sigmas != out_sigmas && ptr_ranges_overlap(full_sigmas, in_b, out_sigmas, out_b)) return -2;
    try {
        std::vector<double> in_d(static_cast<size_t>(full_steps) + 1u);
        for (int32_t i = 0; i <= full_steps; ++i) in_d[static_cast<size_t>(i)] = static_cast<double>(full_sigmas[i]);
        std::vector<double> out_d(static_cast<size_t>(eff_max));
        int32_t ns = 0;
        const int32_t rc = fdit_slice_sigmas_denoise_f64(
            in_d.data(), full_steps, static_cast<double>(denoise), static_cast<double>(sigma_start),
            out_d.data(), eff_max, &ns);
        if (rc != 0) return rc;
        for (int32_t i = 0; i <= ns; ++i) out_sigmas[i] = static_cast<float>(out_d[static_cast<size_t>(i)]);
        *out_steps = ns;
        return 0;
    } catch (...) {
        return -99;
    }
}

/* ---- 2. Unified Flow-Matching Samplers ---- */

FDIT_API void fdit_sampler_default_config(FditSamplerConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->sampler_type       = FDIT_SAMPLER_EULER;
    out_cfg->res2m_bootstrap_2s = 0;
    out_cfg->res2s_c2           = 0.5;
    out_cfg->er_sde_max_stage   = 3;
    out_cfg->er_sde_s_noise     = 1.0;
    out_cfg->er_sde_stop_sigma  = 0.15;
    out_cfg->ge_gamma           = 1.75;
}

FDIT_API int32_t fdit_sampler_plan_step(
    const FditSamplerConfig* cfg,
    const double* sigmas,
    int32_t num_steps,
    int32_t step_idx,
    int32_t stage_idx,
    FditSamplerStepPlan* out_plan)
{
    if (!cfg || !sigmas || !out_plan) return -1;
    if (!validate_sampler_config(*cfg)) return -2;
    if (num_steps < 1 || num_steps > kMaxSteps) return -2;
    if (step_idx < 0 || step_idx >= num_steps) return -2;
    if (stage_idx != 0 && stage_idx != 1) return -2;

    try {
        const double sig_cur = sigmas[step_idx];
        const double sig_nxt = sigmas[step_idx + 1];
        if (!std::isfinite(sig_cur) || !std::isfinite(sig_nxt) ||
            sig_cur <= 0.0 || sig_nxt < 0.0 || sig_nxt >= sig_cur) return -2;

        FditSamplerStepPlan p{};
        p.sigma_eval = sig_cur;
        p.sigma_next = sig_nxt;

        const bool use_2s = (sig_nxt > 0.0) &&
            (cfg->sampler_type == FDIT_SAMPLER_RES_2S ||
             (cfg->sampler_type == FDIT_SAMPLER_RES_2M && cfg->res2m_bootstrap_2s != 0 && step_idx == 0));
        /* Heun++ predictor-corrector: 2 NFE/step in VELOCITY space (stage 0 predicts the
         * endpoint state, stage 1 averages v_cur + v_pred -- classic improved-Euler corrector). */
        const bool use_heun_pp = (sig_nxt > 0.0) && (cfg->sampler_type == FDIT_SAMPLER_HEUN_PP);

        if (!use_2s && !use_heun_pp && stage_idx != 0) return -2;

        if (use_heun_pp) {
            const double h = sig_nxt - sig_cur; /* < 0 (sigma decreases) */
            p.is_velocity_space  = 1;
            p.needs_second_stage = 1;
            if (stage_idx == 0) {
                /* Predictor: x_pred = x + h * v(x, sig_cur). */
                p.is_midpoint_stage = 1;
                p.sigma_mid         = sig_nxt;
                p.sigma_eval        = sig_cur;
                p.sigma_next        = sig_nxt;
                p.c_x               = 1.0;
                p.c_d0              = h;
            } else {
                /* Corrector: x_next = x + (h/2) * (v_cur + v_pred). */
                p.is_midpoint_stage = 0;
                p.sigma_mid         = sig_nxt;
                p.sigma_eval        = sig_nxt;
                p.sigma_next        = sig_nxt;
                p.c_x               = 1.0;
                p.c_d0              = 0.5 * h; /* v_cur saved in history (p_h1) */
                p.c_d1              = 0.5 * h; /* v_pred at the predicted endpoint */
            }
            if (!plan_coeffs_fit_f32(p)) return -2;
            *out_plan = p;
            return 0;
        }

        if (use_2s) {
            const double c2 = cfg->res2s_c2;
            const double h  = -std::log(sig_nxt / sig_cur);
            const double sig_mid = (c2 == 0.5) ? std::sqrt(sig_cur * sig_nxt) : (sig_cur * std::exp(-c2 * h));
            p.is_velocity_space  = 0;
            p.needs_second_stage = 1;
            p.sigma_mid          = sig_mid;
            if (stage_idx == 0) {
                const double r_mid = sig_mid / sig_cur;
                p.is_midpoint_stage = 1;
                p.sigma_eval        = sig_cur;
                p.sigma_next        = sig_mid;
                p.c_x               = r_mid;
                p.c_d0              = 1.0 - r_mid;
            } else {
                const double p1 = phi1_neg(h);
                const double p2 = phi2_neg(h);
                const double b2 = p2 / c2;
                const double b1 = p1 - b2;
                p.is_midpoint_stage = 0;
                p.sigma_eval        = sig_mid;
                p.sigma_next        = sig_nxt;
                p.c_x               = sig_nxt / sig_cur;
                p.c_d0              = h * b1; /* x0_1 */
                p.c_d1              = h * b2; /* x0_2 */
            }
            if (!plan_coeffs_fit_f32(p)) return -2;
            *out_plan = p;
            return 0;
        }

        switch (cfg->sampler_type) {
            case FDIT_SAMPLER_EULER: {
                p.is_velocity_space = 1;
                p.c_x  = 1.0;
                p.c_d0 = sig_nxt - sig_cur;
                break;
            }
            case FDIT_SAMPLER_GRAD_EST: {
                p.is_velocity_space = 1;
                p.c_x = 1.0;
                if (sig_nxt <= 0.0) {
                    p.c_d0 = -sig_cur;
                } else if (step_idx == 0) {
                    p.c_d0 = sig_nxt - sig_cur;
                } else {
                    const double dt = sig_nxt - sig_cur;
                    p.c_d0 = cfg->ge_gamma * dt;
                    p.c_d1 = -(cfg->ge_gamma - 1.0) * dt;
                }
                break;
            }
            case FDIT_SAMPLER_HEUN_PP: {
                /* Terminal step (sig_nxt == 0.0): 1-NFE velocity Euler finish x_next = x - sig_cur * v. */
                p.is_velocity_space = 1;
                p.c_x  = 1.0;
                p.c_d0 = -sig_cur;
                break;
            }
            case FDIT_SAMPLER_RES_2S: {
                /* Terminal step shortcut (sig_nxt == 0.0): 1 NFE x_{i+1} = x0_1! */
                p.is_velocity_space = 0;
                p.c_x  = 0.0;
                p.c_d0 = 1.0;
                break;
            }
            case FDIT_SAMPLER_RES_2M:
            case FDIT_SAMPLER_DPMPP_2M: {
                p.is_velocity_space = 0;
                if (step_idx == 0 || sig_nxt <= 0.0) {
                    const double ratio = (sig_nxt <= 0.0) ? 0.0 : (sig_nxt / sig_cur);
                    p.c_x  = ratio;
                    p.c_d0 = 1.0 - ratio;
                } else {
                    const double sig_prev = sigmas[step_idx - 1];
                    if (!std::isfinite(sig_prev) || sig_prev <= sig_cur) return -2;
                    const double t      = -std::log(sig_cur);
                    const double t_prev = -std::log(sig_prev);
                    const double t_next = -std::log(sig_nxt);
                    const double h      = t_next - t;
                    const double c2     = (t_prev - t) / h; /* < 0 */
                    const double p1     = phi1_neg(h);
                    const double p2     = (cfg->sampler_type == FDIT_SAMPLER_DPMPP_2M)
                                          ? (0.5 * p1) : phi2_neg(h);
                    const double b2     = (std::fabs(c2) > 1e-12) ? (p2 / c2) : 0.0;
                    const double b1     = p1 - b2;
                    p.c_x  = sig_nxt / sig_cur;
                    p.c_d0 = h * b1; /* x0_cur */
                    p.c_d1 = h * b2; /* x0_prev */
                }
                break;
            }
            case FDIT_SAMPLER_RES_3S: {
                /* RES4LYF res_3s: 3rd-order exponential integrator. x0(lambda) is interpolated
                 * quadratically over the lambda-nodes {t, t_prev, t_prev2} and integrated exactly
                 * against the EI kernel e^{-(h-s)}: w_k = a_k*J2 + (-2h*a_k - b_k)*J1 +
                 * (a_k*h^2 + b_k*h + c_k)*J0 with Lagrange coefficients (a_k, b_k, c_k) of the
                 * s-nodes {0, -h0, -(h0+h1)}. Degrades to RES-2M-parity weights at step 1 and to
                 * the exact terminal shortcut x_next = x0_cur when sig_nxt <= 0. */
                p.is_velocity_space = 0;
                if (sig_nxt <= 0.0) {
                    p.c_x  = 0.0;
                    p.c_d0 = 1.0;
                    break;
                }
                if (step_idx == 0) {
                    const double r = sig_nxt / sig_cur;
                    p.c_x  = r;
                    p.c_d0 = 1.0 - r;
                    break;
                }
                const double sig_prev = sigmas[step_idx - 1];
                if (!std::isfinite(sig_prev) || sig_prev <= sig_cur) return -2;
                const double t      = -std::log(sig_cur);
                const double t_prev = -std::log(sig_prev);
                const double t_next = -std::log(sig_nxt);
                const double h      = t_next - t;   /* > 0 */
                const double h0     = t - t_prev;   /* > 0 */
                const double e      = std::exp(-h);
                const double J0     = 1.0 - e;                                  /* int e^-u du */
                const double J1     = (h < 1e-4)
                    ? (h * h * (0.5 - h * (1.0 / 3.0 - h * 0.125)))             /* int u e^-u du */
                    : (1.0 - (1.0 + h) * e);
                const double J2     = (h < 1e-4)
                    ? (h * h * h * (1.0 / 3.0 - h * 0.25 + h * h * 0.1))        /* int u^2 e^-u du */
                    : (2.0 - (h * h + 2.0 * h + 2.0) * e);
                if (step_idx >= 2) {
                    const double sig_prev2 = sigmas[step_idx - 2];
                    if (!std::isfinite(sig_prev2) || sig_prev2 <= sig_prev) return -2;
                    const double h1 = t_prev + std::log(sig_prev2); /* = t_prev - (-log sig_prev2) > 0 */
                    const double dA = h0 * (h0 + h1);
                    const double a0 = 1.0 / dA;
                    const double b0 = (2.0 * h0 + h1) / dA;
                    const double a1 = -1.0 / (h0 * h1);
                    const double b1 = -(h0 + h1) / (h0 * h1);
                    const double a2 = 1.0 / (h1 * (h0 + h1));
                    const double b2 = h0 / (h1 * (h0 + h1));
                    p.c_x  = e;
                    p.c_d0 = a0 * J2 + (-2.0 * h * a0 - b0) * J1 + (a0 * h * h + b0 * h + 1.0) * J0;
                    p.c_d1 = a1 * J2 + (-2.0 * h * a1 - b1) * J1 + (a1 * h * h + b1 * h + 0.0) * J0;
                    p.c_d2 = a2 * J2 + (-2.0 * h * a2 - b2) * J1 + (a2 * h * h + b2 * h + 0.0) * J0;
                } else {
                    /* Two-point fallback: identical to the RES-2M / DPM++(2M) weight structure. */
                    const double p1 = phi1_neg(h);
                    const double p2 = phi2_neg(h);
                    const double c2 = -h0 / h; /* < 0 */
                    const double b2 = p2 / c2;
                    const double b1 = p1 - b2;
                    p.c_x  = e;
                    p.c_d0 = h * b1;
                    p.c_d1 = h * b2;
                }
                break;
            }
            case FDIT_SAMPLER_ER_SDE: {
                p.is_velocity_space = 0;
                if (sig_nxt <= 0.0) {
                    p.c_x          = 0.0;
                    p.c_d0         = 1.0;
                    p.er_sde_stage = 1;
                    break;
                }
                const double ss = er_sde_clamp_sig(sig_cur);
                const double st = er_sde_clamp_sig(sig_nxt);
                p.sigma_eval = ss;
                if (st >= ss) {
                    /* Degenerate both >= 1 - 1e-4 after clamp -> no-op safe step. */
                    p.c_x          = 1.0;
                    p.er_sde_stage = 1;
                    break;
                }
                const double as = 1.0 - ss;
                const double at = 1.0 - st;
                const double ls = ss / as;
                const double lt = st / at;
                const double r_alpha = at / as;
                const double ns_s = er_sde_noise_scaler(ls);
                const double ns_t = er_sde_noise_scaler(lt);
                if (!std::isfinite(ns_s) || !(ns_s > 0.0) || !std::isfinite(ns_t) || ns_t < 0.0) return -2;
                const double r = ns_t / ns_s;
                if (!std::isfinite(r)) return -2;
                double c0 = at * (1.0 - r);
                double c1 = 0.0;
                double c2 = 0.0;

                int32_t stage = std::min(cfg->er_sde_max_stage, step_idx + 1);
                double l_prev = 0.0, l_prev2 = 0.0;
                if (stage >= 2) {
                    const double sp = sigmas[step_idx - 1];
                    if (!std::isfinite(sp) || sp <= sig_cur) return -2;
                    const double spc = er_sde_clamp_sig(sp);
                    l_prev = spc / (1.0 - spc);
                    if (std::fabs(ls - l_prev) <= 1e-12) stage = 1;
                }
                if (stage >= 3) {
                    const double sp2 = sigmas[step_idx - 2];
                    if (!std::isfinite(sp2) || sp2 <= sigmas[step_idx - 1]) return -2;
                    const double sp2c = er_sde_clamp_sig(sp2);
                    l_prev2 = sp2c / (1.0 - sp2c);
                    if (std::fabs(l_prev - l_prev2) <= 1e-12 || std::fabs(ls - l_prev2) <= 1e-12) {
                        stage = 2;
                    }
                }
                if (stage >= 2) {
                    const double dl = lt - ls; /* < 0 */
                    const double h_q = -dl / static_cast<double>(kErSdeQuadPts);
                    double sum_s = 0.0;
                    double sum_u = 0.0;
                    bool quad_ok = std::isfinite(h_q) && (h_q > 0.0);
                    for (int32_t k = 0; quad_ok && k < kErSdeQuadPts; ++k) {
                        /* Midpoint quadrature: O(M^-2) accuracy, never hits lp == 0. */
                        const double lp   = lt + (static_cast<double>(k) + 0.5) * h_q;
                        const double ns_p = er_sde_noise_scaler(lp);
                        if (!std::isfinite(ns_p) || !(ns_p > 0.0)) { quad_ok = false; break; }
                        const double inv  = 1.0 / ns_p;
                        if (!std::isfinite(inv)) { quad_ok = false; break; }
                        sum_s += inv;
                        sum_u += (lp - ls) * inv;
                    }
                    if (!quad_ok || !std::isfinite(sum_s) || !std::isfinite(sum_u)) {
                        stage = 1;
                    } else {
                        const double s_val = sum_s * h_q;
                        const double inv_d1 = 1.0 / (ls - l_prev);
                        const double w2 = at * (dl + s_val * ns_t) * inv_d1;
                        if (!fits_f32(c0 + w2) || !fits_f32(-w2)) {
                            stage = 1;
                        } else {
                            const double c0_s2 = c0 + w2;
                            const double c1_s2 = -w2;
                            c0 = c0_s2;
                            c1 = c1_s2;
                            if (stage >= 3) {
                                const double su_val = sum_u * h_q;
                                const double k3 = at * (0.5 * dl * dl + su_val * ns_t) / (0.5 * (ls - l_prev2));
                                const double inv_d2 = 1.0 / (l_prev - l_prev2);
                                const double c0_s3 = c0_s2 + k3 * inv_d1;
                                const double c1_s3 = c1_s2 - k3 * (inv_d1 + inv_d2);
                                const double c2_s3 = k3 * inv_d2;
                                if (fits_f32(c0_s3) && fits_f32(c1_s3) && fits_f32(c2_s3)) {
                                    c0 = c0_s3;
                                    c1 = c1_s3;
                                    c2 = c2_s3;
                                } else {
                                    stage = 2;
                                }
                            }
                        }
                    }
                }
                const double eff_s_noise = (sig_nxt < cfg->er_sde_stop_sigma) ? 0.0 : cfg->er_sde_s_noise;
                const double var = std::max(0.0, lt * lt - ls * ls * r * r);
                const double cn = eff_s_noise * at * std::sqrt(var);
                p.c_x          = r_alpha * r;
                p.c_d0         = c0;
                p.c_d1         = c1;
                p.c_d2         = c2;
                p.c_n          = cn;
                p.uses_noise   = (cn > 0.0) ? 1 : 0;
                p.er_sde_stage = stage;
                break;
            }
            default:
                return -2;
        }
        if (!plan_coeffs_fit_f32(p)) return -2;
        *out_plan = p;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_vel_to_x0_f32(
    const float* x_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    float sigma,
    float* out_x0_f32,
    int64_t n,
    cudaStream_t stream)
{
    if (!x_f32 || !v_ptr || !out_x0_f32) return -1;
    if (!std::isfinite(sigma) || n < 0) return -2;
    if (!is_aligned(x_f32, 4u) || !is_aligned(out_x0_f32, 4u) ||
        !is_aligned(v_ptr, v_is_bf16 ? 2u : 4u)) return -2;
    if (n == 0) return 0;
    size_t f32_b = 0, v_b = 0;
    if (!check_n_bytes(n, sizeof(float), f32_b)) return -2;
    if (!check_n_bytes(n, v_is_bf16 ? sizeof(uint16_t) : sizeof(float), v_b)) return -2;
    if (partial_overlap(x_f32, out_x0_f32, f32_b)) return -2;
    if (v_is_bf16) {
        if (ptr_ranges_overlap(v_ptr, v_b, out_x0_f32, f32_b)) return -2;
    } else {
        if (partial_overlap(v_ptr, out_x0_f32, f32_b)) return -2;
    }
    try {
        /* Dynamic per-call legacy opt-out (read on EVERY call). BF16 keeps the
         * winning vec2 SoL kernel (uint32 bf16 pair -> float2, grid sized for
         * ceil(n/2) work items); FP32 uses the lean scalar smp_vel_to_x0_kernel
         * at full grid1d(n) sizing -- the vectorized FP32 variant could not beat
         * it. Aligned/unaligned both take the scalar path for FP32. */
        const bool legacy_on = fdit_samplers_use_legacy();
        if (!legacy_on && v_is_bf16) {
            const bool al = (is_aligned(x_f32, 8u) && is_aligned(out_x0_f32, 8u) &&
                             is_aligned(v_ptr, 4u));
            const uint32_t g = grid1d(al ? ((n + 1) >> 1) : n);
            if (al) smp_vel_to_x0_sol_kernel<true, true><<<g, 256, 0, stream>>>(x_f32, v_ptr, sigma, out_x0_f32, n);
            else    smp_vel_to_x0_sol_kernel<true, false><<<g, 256, 0, stream>>>(x_f32, v_ptr, sigma, out_x0_f32, n);
        } else if (v_is_bf16) {
            smp_vel_to_x0_kernel<true><<<grid1d(n), 256, 0, stream>>>(x_f32, v_ptr, sigma, out_x0_f32, n);
        } else {
            smp_vel_to_x0_kernel<false><<<grid1d(n), 256, 0, stream>>>(x_f32, v_ptr, sigma, out_x0_f32, n);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_sampler_affine_step_f32(
    const float* x_in_f32,
    float* x_out_f32,
    float c_x,
    const void* d0_ptr, int32_t d0_is_bf16, float c_d0,
    const float* d1_f32, float c_d1,
    const float* d2_f32, float c_d2,
    const float* noise_f32, float c_n,
    const float* spatial_mask_f32, int32_t mask_hw, int32_t channels,
    void* x_next_bf16,
    int64_t n,
    cudaStream_t stream)
{
    if (!x_in_f32 || !x_out_f32) return -1;
    if (n < 0) return -2;
    if (!std::isfinite(c_x) || !std::isfinite(c_d0) || !std::isfinite(c_d1) ||
        !std::isfinite(c_d2) || !std::isfinite(c_n)) return -2;
    if ((c_d0 != 0.0f && !d0_ptr) || (c_d1 != 0.0f && !d1_f32) ||
        (c_d2 != 0.0f && !d2_f32) || (c_n != 0.0f && !noise_f32)) return -1;
    if (!is_aligned(x_in_f32, 4u) || !is_aligned(x_out_f32, 4u) ||
        !is_aligned(d0_ptr, d0_is_bf16 ? 2u : 4u) ||
        !is_aligned(d1_f32, 4u) || !is_aligned(d2_f32, 4u) ||
        !is_aligned(noise_f32, 4u) || !is_aligned(spatial_mask_f32, 4u) ||
        !is_aligned(x_next_bf16, 2u)) return -2;
    if (spatial_mask_f32 != nullptr) {
        if (mask_hw <= 0 || channels <= 0 ||
            static_cast<int64_t>(mask_hw) * channels != n) return -2;
    }
    if (n == 0) return 0;

    size_t f32_b = 0, bf16_b = 0;
    if (!check_n_bytes(n, sizeof(float), f32_b) ||
        !check_n_bytes(n, sizeof(uint16_t), bf16_b)) return -2;
    if (partial_overlap(x_in_f32, x_out_f32, f32_b)) return -2;
    if (d0_ptr != nullptr && c_d0 != 0.0f) {
        if (d0_is_bf16) {
            if (ptr_ranges_overlap(d0_ptr, bf16_b, x_out_f32, f32_b)) return -2;
        } else if (partial_overlap(d0_ptr, x_out_f32, f32_b)) {
            return -2;
        }
    }
    if (d1_f32 && c_d1 != 0.0f && partial_overlap(d1_f32, x_out_f32, f32_b)) return -2;
    if (d2_f32 && c_d2 != 0.0f && partial_overlap(d2_f32, x_out_f32, f32_b)) return -2;
    if (noise_f32 && c_n != 0.0f && partial_overlap(noise_f32, x_out_f32, f32_b)) return -2;
    if (spatial_mask_f32) {
        const size_t mb = static_cast<size_t>(mask_hw) * sizeof(float);
        if (ptr_ranges_overlap(spatial_mask_f32, mb, x_out_f32, f32_b)) return -2;
        if (x_next_bf16 && ptr_ranges_overlap(spatial_mask_f32, mb, x_next_bf16, bf16_b)) return -2;
    }
    if (x_next_bf16 != nullptr) {
        if (ptr_ranges_overlap(x_next_bf16, bf16_b, x_out_f32, f32_b) ||
            ptr_ranges_overlap(x_next_bf16, bf16_b, x_in_f32, f32_b)) return -2;
        if (d0_ptr && c_d0 != 0.0f) {
            if (d0_is_bf16) {
                if (partial_overlap(d0_ptr, x_next_bf16, bf16_b)) return -2;
            } else if (ptr_ranges_overlap(d0_ptr, f32_b, x_next_bf16, bf16_b)) {
                return -2;
            }
        }
        if (d1_f32 && c_d1 != 0.0f && ptr_ranges_overlap(d1_f32, f32_b, x_next_bf16, bf16_b)) return -2;
        if (d2_f32 && c_d2 != 0.0f && ptr_ranges_overlap(d2_f32, f32_b, x_next_bf16, bf16_b)) return -2;
        if (noise_f32 && c_n != 0.0f && ptr_ranges_overlap(noise_f32, f32_b, x_next_bf16, bf16_b)) return -2;
    }

    try {
        const uint32_t g = grid1d(n);
        uint16_t* ob = static_cast<uint16_t*>(x_next_bf16);
        if (spatial_mask_f32 != nullptr) {
            if (d0_is_bf16) {
                smp_affine_step_kernel<true, true><<<g, 256, 0, stream>>>(
                    x_in_f32, x_out_f32, c_x, d0_ptr, c_d0, d1_f32, c_d1, d2_f32, c_d2,
                    noise_f32, c_n, spatial_mask_f32, mask_hw, ob, n);
            } else {
                smp_affine_step_kernel<false, true><<<g, 256, 0, stream>>>(
                    x_in_f32, x_out_f32, c_x, d0_ptr, c_d0, d1_f32, c_d1, d2_f32, c_d2,
                    noise_f32, c_n, spatial_mask_f32, mask_hw, ob, n);
            }
        } else {
            if (d0_is_bf16) {
                smp_affine_step_kernel<true, false><<<g, 256, 0, stream>>>(
                    x_in_f32, x_out_f32, c_x, d0_ptr, c_d0, d1_f32, c_d1, d2_f32, c_d2,
                    noise_f32, c_n, nullptr, 0, ob, n);
            } else {
                smp_affine_step_kernel<false, false><<<g, 256, 0, stream>>>(
                    x_in_f32, x_out_f32, c_x, d0_ptr, c_d0, d1_f32, c_d1, d2_f32, c_d2,
                    noise_f32, c_n, nullptr, 0, ob, n);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_sampler_state_create(
    const FditSamplerConfig* cfg,
    int64_t num_elems,
    fdit_sampler_state_t** out_state)
{
    if (!cfg || !out_state) return -1;
    *out_state = nullptr;
    if (!validate_sampler_config(*cfg) || num_elems <= 0) return -2;
    size_t nb = 0;
    if (!check_n_bytes(num_elems, sizeof(float), nb)) return -2;

    try {
        std::unique_ptr<fdit_sampler_state> st(new (std::nothrow) fdit_sampler_state());
        if (!st) return -3;
        st->cfg = *cfg;
        st->num_elems = num_elems;

        const bool need_cur = (cfg->sampler_type != FDIT_SAMPLER_EULER);
        const bool need_h1  = (cfg->sampler_type != FDIT_SAMPLER_EULER);
        const bool need_h2  = ((cfg->sampler_type == FDIT_SAMPLER_ER_SDE && cfg->er_sde_max_stage >= 3) ||
                               cfg->sampler_type == FDIT_SAMPLER_RES_3S);
        if (need_cur) {
            if (st->buf_cur.alloc(nb) != cudaSuccess) return -3;
            st->p_cur = static_cast<float*>(st->buf_cur.ptr);
        }
        if (need_h1) {
            if (st->buf_h1.alloc(nb) != cudaSuccess) return -3;
            st->p_h1 = static_cast<float*>(st->buf_h1.ptr);
        }
        if (need_h2) {
            if (st->buf_h2.alloc(nb) != cudaSuccess) return -3;
            st->p_h2 = static_cast<float*>(st->buf_h2.ptr);
        }
        *out_state = st.release();
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_sampler_state_reset(fdit_sampler_state_t* state) {
    if (!state) return -1;
    try {
        state->p_cur = static_cast<float*>(state->buf_cur.ptr);
        state->p_h1  = static_cast<float*>(state->buf_h1.ptr);
        state->p_h2  = static_cast<float*>(state->buf_h2.ptr);
        state->history_len = 0;
        state->mid_pending = false;
        state->mid_step    = -1;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API void fdit_sampler_state_destroy(fdit_sampler_state_t* state) {
    try {
        delete state;
    } catch (...) {
    }
}

FDIT_API int32_t fdit_sampler_step(
    fdit_sampler_state_t* state,
    const double* sigmas,
    int32_t num_steps,
    int32_t step_idx,
    int32_t stage_idx,
    float* x_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    const float* noise_f32,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* x_stage_out_f32,
    void* x_next_bf16,
    cudaStream_t stream)
{
    if (!state || !sigmas || !x_f32 || !v_ptr) return -1;
    if (!is_aligned(x_f32, 4u) || !is_aligned(v_ptr, v_is_bf16 ? 2u : 4u) ||
        !is_aligned(noise_f32, 4u) || !is_aligned(spatial_mask_f32, 4u) ||
        !is_aligned(x_stage_out_f32, 4u) || !is_aligned(x_next_bf16, 2u)) return -2;
    try {
        FditSamplerStepPlan plan{};
        int32_t rc = fdit_sampler_plan_step(&state->cfg, sigmas, num_steps, step_idx, stage_idx, &plan);
        if (rc != 0) return rc;

        const int64_t n = state->num_elems;
        if (plan.uses_noise && !noise_f32) return -1;
        if (step_idx == 0 && stage_idx == 0) {
            state->history_len = 0;
            state->mid_pending = false;
            state->mid_step    = -1;
        }

        if (state->cfg.sampler_type == FDIT_SAMPLER_EULER) {
            return fdit_sampler_affine_step_f32(
                x_f32, x_f32, static_cast<float>(plan.c_x),
                v_ptr, v_is_bf16, static_cast<float>(plan.c_d0),
                nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
        }

        if (state->cfg.sampler_type == FDIT_SAMPLER_GRAD_EST) {
            if (plan.c_d1 != 0.0 && state->history_len < 1) return -5;
            /* Save current velocity to p_cur before/while stepping (cast BF16 -> F32 via vel_to_x0 hack? No: affine c_x=0!). */
            rc = fdit_sampler_affine_step_f32(
                x_f32, state->p_cur, 0.0f,
                v_ptr, v_is_bf16, 1.0f,
                nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                nullptr, 0, 0, nullptr, n, stream);
            if (rc != 0) return rc;
            rc = fdit_sampler_affine_step_f32(
                x_f32, x_f32, static_cast<float>(plan.c_x),
                state->p_cur, 0, static_cast<float>(plan.c_d0),
                state->p_h1, static_cast<float>(plan.c_d1),
                nullptr, 0.0f, nullptr, 0.0f,
                spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
            if (rc != 0) return rc;
            std::swap(state->p_h1, state->p_cur);
            state->history_len = std::min(state->history_len + 1, 1);
            return 0;
        }

        if (state->cfg.sampler_type == FDIT_SAMPLER_HEUN_PP) {
            /* P0 fix: honor plan.needs_second_stage. The terminal step (sig_nxt == 0.0) is a
             * 1-NFE velocity Euler finish (c_x = 1, c_d0 = -sig_cur) with NO second stage --
             * running the predictor-corrector there would demand x_stage_out and fail (-1). */
            if (!plan.needs_second_stage) {
                return fdit_sampler_affine_step_f32(
                    x_f32, x_f32, static_cast<float>(plan.c_x),
                    v_ptr, v_is_bf16, static_cast<float>(plan.c_d0),
                    nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                    spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
            }
            /* Heun++ predictor-corrector in VELOCITY space: stage 0 saves v_cur and writes the
             * predicted endpoint x_pred into x_stage_out; stage 1 evaluates v_pred there and
             * averages both velocities (plan.c_d0 == plan.c_d1 == h/2). */
            if (!x_stage_out_f32 || x_stage_out_f32 == x_f32) return -1;
            size_t f32_b = 0;
            if (!check_n_bytes(n, sizeof(float), f32_b)) return -2;
            if (ptr_ranges_overlap(x_f32, f32_b, x_stage_out_f32, f32_b)) return -2;
            if (stage_idx == 0) {
                /* v_cur -> p_h1 (affine c_x=0 trick), then x_pred = x + h * v_cur. */
                rc = fdit_sampler_affine_step_f32(
                    x_f32, state->p_h1, 0.0f,
                    v_ptr, v_is_bf16, 1.0f,
                    nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                    nullptr, 0, 0, nullptr, n, stream);
                if (rc != 0) return rc;
                /* P1 fix: stage 0 must also emit the optional fused BF16 endpoint output
                 * (API contract: "writes midpoint into x_stage_out_f32 ... and optional
                 * x_next_bf16"), not nullptr. */
                rc = fdit_sampler_affine_step_f32(
                    x_f32, x_stage_out_f32, static_cast<float>(plan.c_x),
                    state->p_h1, 0, static_cast<float>(plan.c_d0),
                    nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                    spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
                if (rc != 0) return rc;
                state->mid_pending = true;
                state->mid_step    = step_idx;
                return 0;
            } else {
                if (!state->mid_pending || state->mid_step != step_idx) return -5;
                /* v_pred(x_pred, sig_nxt) -> p_cur, then x_next = x + (h/2)(v_cur + v_pred). */
                rc = fdit_sampler_affine_step_f32(
                    x_stage_out_f32, state->p_cur, 0.0f,
                    v_ptr, v_is_bf16, 1.0f,
                    nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                    nullptr, 0, 0, nullptr, n, stream);
                if (rc != 0) return rc;
                rc = fdit_sampler_affine_step_f32(
                    x_f32, x_f32, static_cast<float>(plan.c_x),
                    state->p_h1, 0, static_cast<float>(plan.c_d0),
                    state->p_cur, static_cast<float>(plan.c_d1),
                    nullptr, 0.0f, nullptr, 0.0f,
                    spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
                if (rc != 0) return rc;
                std::swap(state->p_h1, state->p_cur);
                state->history_len = std::min(state->history_len + 1, 1);
                state->mid_pending = false;
                state->mid_step    = -1;
                return 0;
            }
        }

        /* 2-stage flow (RES_2S or RES_2M step-0 bootstrap). */
        if (plan.needs_second_stage) {
            if (!x_stage_out_f32 || x_stage_out_f32 == x_f32) return -1;
            size_t f32_b = 0;
            if (!check_n_bytes(n, sizeof(float), f32_b)) return -2;
            if (ptr_ranges_overlap(x_f32, f32_b, x_stage_out_f32, f32_b)) return -2;
            if (stage_idx == 0) {
                /* x0_1 saved in p_h1; also matches sigmas[0] for RES_2M step 1! */
                rc = fdit_vel_to_x0_f32(x_f32, v_ptr, v_is_bf16,
                                        static_cast<float>(plan.sigma_eval), state->p_h1, n, stream);
                if (rc != 0) return rc;
                rc = fdit_sampler_affine_step_f32(
                    x_f32, x_stage_out_f32, static_cast<float>(plan.c_x),
                    state->p_h1, 0, static_cast<float>(plan.c_d0),
                    nullptr, 0.0f, nullptr, 0.0f, nullptr, 0.0f,
                    spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
                if (rc != 0) return rc;
                state->mid_pending = true;
                state->mid_step    = step_idx;
                return 0;
            } else {
                if (!state->mid_pending || state->mid_step != step_idx) return -5;
                rc = fdit_vel_to_x0_f32(x_stage_out_f32, v_ptr, v_is_bf16,
                                        static_cast<float>(plan.sigma_eval), state->p_cur, n, stream);
                if (rc != 0) return rc;
                rc = fdit_sampler_affine_step_f32(
                    x_f32, x_f32, static_cast<float>(plan.c_x),
                    state->p_h1, 0, static_cast<float>(plan.c_d0), /* x0_1 */
                    state->p_cur, static_cast<float>(plan.c_d1),   /* x0_2 */
                    nullptr, 0.0f, nullptr, 0.0f,
                    spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
                if (rc != 0) return rc;
                /* Preserve p_h1 = x0_1 (at sigmas[step_idx]) so RES_2M step 1 has exact t_prev! */
                state->mid_pending = false;
                state->mid_step    = -1;
                state->history_len = std::min(state->history_len + 1, 1);
                return 0;
            }
        }

        /* Single-stage x0-space solver: RES_2M, DPMPP_2M, ER_SDE, or RES_2S terminal step. */
        if (plan.c_d1 != 0.0 && state->history_len < 1) return -5;
        if (plan.c_d2 != 0.0 && (state->history_len < 2 || state->p_h2 == nullptr)) return -5;

        rc = fdit_vel_to_x0_f32(x_f32, v_ptr, v_is_bf16,
                                static_cast<float>(plan.sigma_eval), state->p_cur, n, stream);
        if (rc != 0) return rc;
        rc = fdit_sampler_affine_step_f32(
            x_f32, x_f32, static_cast<float>(plan.c_x),
            state->p_cur, 0, static_cast<float>(plan.c_d0),
            state->p_h1, static_cast<float>(plan.c_d1),
            state->p_h2, static_cast<float>(plan.c_d2),
            plan.uses_noise ? noise_f32 : nullptr, static_cast<float>(plan.c_n),
            spatial_mask_f32, mask_hw, channels, x_next_bf16, n, stream);
        if (rc != 0) return rc;

        /* O(1) pointer rotation: h2 <- h1 <- cur <- old_h2. */
        if (state->p_h2 != nullptr) {
            float* old_h2 = state->p_h2;
            state->p_h2   = state->p_h1;
            state->p_h1   = state->p_cur;
            state->p_cur  = old_h2;
            state->history_len = std::min(state->history_len + 1, 2);
        } else {
            std::swap(state->p_h1, state->p_cur);
            state->history_len = std::min(state->history_len + 1, 1);
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

/* ---- 3. Training-Free Guidance Operators ---- */

FDIT_API int32_t fdit_guidance_cfg_zero_star_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* v_out_f32,
    int64_t n,
    float cfg_scale,
    int32_t zero_init,
    float eps,
    void* scratch_dev,
    size_t scratch_bytes,
    float* out_s_star_host_opt,
    cudaStream_t stream)
{
    if (!v_cond_f32 || !v_uncond_f32 || !v_out_f32) return -1;
    if (n < 0 || !std::isfinite(cfg_scale) || !std::isfinite(eps) || eps <= 0.0f) return -2;
    if (!is_aligned(v_cond_f32, 4u) || !is_aligned(v_uncond_f32, 4u) ||
        !is_aligned(v_out_f32, 4u)) return -2;
    if (n == 0) {
        if (out_s_star_host_opt) *out_s_star_host_opt = 0.0f;
        return 0;
    }
    size_t nb = 0;
    if (!check_n_bytes(n, sizeof(float), nb)) return -2;
    if (partial_overlap(v_cond_f32, v_out_f32, nb) ||
        partial_overlap(v_uncond_f32, v_out_f32, nb)) return -2;

    try {
        if (zero_init != 0) {
            smp_fill_zero_kernel<<<grid1d(n), 256, 0, stream>>>(v_out_f32, n);
            if (out_s_star_host_opt) *out_s_star_host_opt = 0.0f;
            return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
        }
        if (scratch_dev != nullptr) {
            if (scratch_bytes < FDIT_GUIDANCE_SCRATCH_BYTES) return -2;
            if ((reinterpret_cast<std::uintptr_t>(scratch_dev) & 7u) != 0u) return -2;
            if (ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_cond_f32, nb) ||
                ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_uncond_f32, nb) ||
                ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_out_f32, nb)) return -2;
        }
        DevBuf owned;
        double* ws = nullptr;
        const bool own_ws = (scratch_dev == nullptr);
        if (own_ws) {
            if (owned.alloc(FDIT_GUIDANCE_SCRATCH_BYTES) != cudaSuccess) return -3;
            ws = static_cast<double*>(owned.ptr);
        } else {
            ws = static_cast<double*>(scratch_dev);
        }
        StreamSyncGuard guard(stream, own_ws);

        double* partials = ws;
        double* d_s_star = ws + 2u * kReduceMaxBlocks;
        cudaError_t le = cudaSuccess;
        /* Dynamic per-call legacy opt-out (read on EVERY call). The SoL reduce
         * is a scalar __ldg loop -> full grid1d(n) sizing; the partials layout
         * stays identical (one partial per launched block). */
        const bool legacy_on = fdit_samplers_use_legacy();
        const uint32_t rb = grid1d(n, kReduceMaxBlocks);
        if (!legacy_on) {
            gd_cfg_zero_reduce1_sol_kernel<<<rb, 256, 0, stream>>>(v_cond_f32, v_uncond_f32, partials, n);
        } else {
            gd_cfg_zero_reduce1_kernel<<<rb, 256, 0, stream>>>(v_cond_f32, v_uncond_f32, partials, n);
        }
        le = cudaGetLastError();
        if (le == cudaSuccess) {
            gd_cfg_zero_finalize_kernel<<<1, 256, 0, stream>>>(
                partials, static_cast<int32_t>(rb), static_cast<double>(eps), d_s_star);
            le = cudaGetLastError();
        }
        if (le == cudaSuccess) {
            /* The legacy apply kernel is already register-lean (24 regs -> 100%
             * occupancy) and purely memory-bound; the float4 SoL variant could
             * not beat it, so BOTH paths use it verbatim at grid1d(n). */
            gd_cfg_zero_apply_kernel<<<grid1d(n), 256, 0, stream>>>(
                v_cond_f32, v_uncond_f32, d_s_star, cfg_scale, v_out_f32, n);
            le = cudaGetLastError();
        }

        if (out_s_star_host_opt != nullptr) {
            double h_s = 0.0;
            const cudaError_t me = (le == cudaSuccess)
                ? cudaMemcpyAsync(&h_s, d_s_star, sizeof(double), cudaMemcpyDeviceToHost, stream)
                : le;
            const cudaError_t se = cudaStreamSynchronize(stream);
            guard.disarm();
            if (le != cudaSuccess || me != cudaSuccess || se != cudaSuccess) return -10;
            *out_s_star_host_opt = fits_f32(h_s) ? static_cast<float>(h_s) : 0.0f;
            return 0;
        }
        if (own_ws) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            guard.disarm();
            return (le == cudaSuccess && se == cudaSuccess) ? 0 : -10;
        }
        return (le == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_guidance_apg_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* momentum_f32_opt,
    float* v_out_f32,
    int64_t n,
    float cfg_scale,
    float momentum_beta,
    float norm_threshold,
    float eta,
    void* scratch_dev,
    size_t scratch_bytes,
    cudaStream_t stream)
{
    if (!v_cond_f32 || !v_uncond_f32 || !v_out_f32) return -1;
    if (n < 0 || !std::isfinite(cfg_scale) || !std::isfinite(momentum_beta) ||
        !std::isfinite(norm_threshold) || norm_threshold < 0.0f || !std::isfinite(eta)) return -2;
    if (!is_aligned(v_cond_f32, 4u) || !is_aligned(v_uncond_f32, 4u) ||
        !is_aligned(momentum_f32_opt, 4u) || !is_aligned(v_out_f32, 4u)) return -2;
    if (n == 0) return 0;
    size_t nb = 0;
    if (!check_n_bytes(n, sizeof(float), nb)) return -2;
    if (partial_overlap(v_cond_f32, v_out_f32, nb) ||
        partial_overlap(v_uncond_f32, v_out_f32, nb)) return -2;
    if (momentum_f32_opt != nullptr) {
        if (ptr_ranges_overlap(momentum_f32_opt, nb, v_cond_f32, nb) ||
            ptr_ranges_overlap(momentum_f32_opt, nb, v_uncond_f32, nb) ||
            ptr_ranges_overlap(momentum_f32_opt, nb, v_out_f32, nb)) return -2;
    }
    if (scratch_dev != nullptr) {
        if (scratch_bytes < FDIT_GUIDANCE_SCRATCH_BYTES) return -2;
        if ((reinterpret_cast<std::uintptr_t>(scratch_dev) & 7u) != 0u) return -2;
        if (ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_cond_f32, nb) ||
            ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_uncond_f32, nb) ||
            ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, v_out_f32, nb) ||
            (momentum_f32_opt && ptr_ranges_overlap(scratch_dev, FDIT_GUIDANCE_SCRATCH_BYTES, momentum_f32_opt, nb)))
            return -2;
    }

    try {
        DevBuf owned;
        double* ws = nullptr;
        const bool own_ws = (scratch_dev == nullptr);
        if (own_ws) {
            if (owned.alloc(FDIT_GUIDANCE_SCRATCH_BYTES) != cudaSuccess) return -3;
            ws = static_cast<double*>(owned.ptr);
        } else {
            ws = static_cast<double*>(scratch_dev);
        }
        StreamSyncGuard guard(stream, own_ws);

        double* partials = ws;
        double* d_coeffs = ws + 3u * kReduceMaxBlocks;
        cudaError_t le = cudaSuccess;
        /* Dynamic per-call legacy opt-out (read on EVERY call). The SoL reduce
         * is a scalar __ldg loop -> full grid1d(n) sizing; the partials layout
         * stays identical (one partial per launched block). */
        const bool legacy_on = fdit_samplers_use_legacy();
        const uint32_t rb = grid1d(n, kReduceMaxBlocks);
        if (!legacy_on) {
            if (momentum_f32_opt != nullptr) {
                gd_apg_reduce1_sol_kernel<true><<<rb, 256, 0, stream>>>(
                    v_cond_f32, v_uncond_f32, momentum_f32_opt, momentum_beta, partials, n);
            } else {
                /* No-momentum path: the lean legacy reduce (40r) beats the SoL
                 * variant -- identical semantics (mom==nullptr branch). */
                gd_apg_reduce1_kernel<<<rb, 256, 0, stream>>>(
                    v_cond_f32, v_uncond_f32, momentum_f32_opt, momentum_beta, partials, n);
            }
        } else {
            gd_apg_reduce1_kernel<<<rb, 256, 0, stream>>>(
                v_cond_f32, v_uncond_f32, momentum_f32_opt, momentum_beta, partials, n);
        }
        le = cudaGetLastError();
        if (le == cudaSuccess) {
            gd_apg_finalize_kernel<<<1, 256, 0, stream>>>(
                partials, static_cast<int32_t>(rb),
                static_cast<double>(norm_threshold), static_cast<double>(eta), d_coeffs);
            le = cudaGetLastError();
        }
        if (le == cudaSuccess) {
            if (!legacy_on) {
                /* Scalar SoL apply templated on momentum presence: kMom skips
                 * loading vu entirely; grid1d(n) full sizing. The no-momentum
                 * path uses the lean legacy apply (24r) -- identical semantics. */
                if (momentum_f32_opt != nullptr) {
                    gd_apg_apply_sol_kernel<true><<<grid1d(n), 256, 0, stream>>>(
                        v_cond_f32, v_uncond_f32, momentum_f32_opt, d_coeffs, cfg_scale, v_out_f32, n);
                } else {
                    gd_apg_apply_kernel<<<grid1d(n), 256, 0, stream>>>(
                        v_cond_f32, v_uncond_f32, momentum_f32_opt, d_coeffs, cfg_scale, v_out_f32, n);
                }
            } else {
                gd_apg_apply_kernel<<<grid1d(n), 256, 0, stream>>>(
                    v_cond_f32, v_uncond_f32, momentum_f32_opt, d_coeffs, cfg_scale, v_out_f32, n);
            }
            le = cudaGetLastError();
        }

        if (own_ws) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            guard.disarm();
            return (le == cudaSuccess && se == cudaSuccess) ? 0 : -10;
        }
        return (le == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_guidance_fresca_dog_f32(
    const float* v_cond_f32,
    const float* v_uncond_f32,
    float* v_out_f32,
    int32_t channels, int32_t height, int32_t width,
    float cfg_scale, float s_low, float s_high,
    void* scratch_dev, size_t scratch_bytes,
    cudaStream_t stream)
{
    if (!v_cond_f32 || !v_uncond_f32 || !v_out_f32) return -1;
    if (channels <= 0 || height <= 0 || width <= 0 ||
        channels > kMaxChannels || height > kMaxSpatialDim || width > kMaxSpatialDim) return -2;
    if (!std::isfinite(cfg_scale) || !std::isfinite(s_low) || !std::isfinite(s_high)) return -2;
    if (!is_aligned(v_cond_f32, 4u) || !is_aligned(v_uncond_f32, 4u) ||
        !is_aligned(v_out_f32, 4u)) return -2;
    const int64_t n = static_cast<int64_t>(channels) * height * width;
    size_t nb = 0;
    if (!check_n_bytes(n, sizeof(float), nb)) return -2;
    if (partial_overlap(v_cond_f32, v_out_f32, nb) ||
        partial_overlap(v_uncond_f32, v_out_f32, nb)) return -2;
    if (scratch_dev != nullptr) {
        if (scratch_bytes < nb) return -2;
        if ((reinterpret_cast<std::uintptr_t>(scratch_dev) & 3u) != 0u) return -2;
        if (ptr_ranges_overlap(scratch_dev, nb, v_cond_f32, nb) ||
            ptr_ranges_overlap(scratch_dev, nb, v_uncond_f32, nb) ||
            ptr_ranges_overlap(scratch_dev, nb, v_out_f32, nb)) return -2;
    }

    try {
        DevBuf owned;
        float* tmp = nullptr;
        const bool own_ws = (scratch_dev == nullptr);
        if (own_ws) {
            if (owned.alloc(nb) != cudaSuccess) return -3;
            tmp = static_cast<float*>(owned.ptr);
        } else {
            tmp = static_cast<float*>(scratch_dev);
        }
        StreamSyncGuard guard(stream, own_ws);

        const dim3 b(16, 16, 1);
        const dim3 g(static_cast<uint32_t>((width + 15) / 16),
                     static_cast<uint32_t>((height + 15) / 16),
                     static_cast<uint32_t>(channels));
        cudaError_t le = cudaSuccess;
        gd_fresca_blur_h_kernel<<<g, b, 0, stream>>>(v_cond_f32, v_uncond_f32, tmp, channels, height, width);
        le = cudaGetLastError();
        if (le == cudaSuccess) {
            gd_fresca_blur_v_apply_kernel<<<g, b, 0, stream>>>(
                v_cond_f32, v_uncond_f32, tmp, v_out_f32, channels, height, width, cfg_scale, s_low, s_high);
            le = cudaGetLastError();
        }

        if (own_ws) {
            const cudaError_t se = cudaStreamSynchronize(stream);
            guard.disarm();
            return (le == cudaSuccess && se == cudaSuccess) ? 0 : -10;
        }
        return (le == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* ---- 4. P2 Deterministic Noise Init & RF Cascade Helpers ---- */

FDIT_API int32_t fdit_noise_init_rf_f32(
    float* out_f32,
    int32_t channels, int32_t height, int32_t width,
    uint64_t seed, uint64_t subsequence,
    int32_t color_mode, float color_alpha,
    cudaStream_t stream)
{
    if (!out_f32) return -1;
    if (!is_aligned(out_f32, 4u)) return -2;
    if (channels <= 0 || height <= 0 || width <= 0 ||
        channels > kMaxChannels || height > kMaxSpatialDim || width > kMaxSpatialDim) return -2;
    if (color_mode < FDIT_NOISE_WHITE || color_mode > FDIT_NOISE_PYRAMID) return -2;
    if (color_mode != FDIT_NOISE_WHITE &&
        (!std::isfinite(color_alpha) || color_alpha < 0.0f || color_alpha > 0.25f)) return -2;
    const int64_t hw = static_cast<int64_t>(height) * width;
    const int64_t n  = static_cast<int64_t>(channels) * hw;
    size_t nb = 0;
    if (!check_n_bytes(n, sizeof(float), nb)) return -2;

    try {
        const uint2 key = make_uint2(
            static_cast<uint32_t>(seed & 0xFFFFFFFFULL),
            static_cast<uint32_t>(seed >> 32));
        const uint32_t sub_lo = static_cast<uint32_t>(subsequence & 0xFFFFFFFFULL);
        const uint32_t sub_hi = static_cast<uint32_t>(subsequence >> 32);

        if (color_mode == FDIT_NOISE_WHITE || color_alpha == 0.0f) {
            const int64_t n_pairs = (n + 1) >> 1;
            p2_noise_white_kernel<<<grid1d(n_pairs), 256, 0, stream>>>(out_f32, n, key, sub_lo, sub_hi);
        } else {
            const uint32_t sub_tag = sub_lo ^ (sub_hi * 0x9E3779B9u);
            const dim3 b(16, 16, 1);
            const dim3 g(static_cast<uint32_t>((width + 15) / 16),
                         static_cast<uint32_t>((height + 15) / 16),
                         static_cast<uint32_t>(channels));
            if (color_mode == FDIT_NOISE_PINK) {
                p2_noise_colored_kernel<FDIT_NOISE_PINK><<<g, b, 0, stream>>>(
                    out_f32, channels, height, width, key, sub_tag, color_alpha);
            } else {
                p2_noise_colored_kernel<FDIT_NOISE_PYRAMID><<<g, b, 0, stream>>>(
                    out_f32, channels, height, width, key, sub_tag, color_alpha);
            }
        }
        if (hw >= 2) {
            p2_renorm_per_channel_kernel<<<static_cast<uint32_t>(channels), 256, 0, stream>>>(
                out_f32, channels, hw);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_rf_renoise_f32(
    const float* x0_f32,
    const float* eps_f32,
    float sigma,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* out_xt_f32,
    void* out_xt_bf16,
    int64_t n,
    cudaStream_t stream)
{
    if (!x0_f32 || !eps_f32 || !out_xt_f32) return -1;
    if (n < 0 || !std::isfinite(sigma) || sigma < 0.0f || sigma > 1.0f) return -2;
    if (!is_aligned(x0_f32, 4u) || !is_aligned(eps_f32, 4u) ||
        !is_aligned(spatial_mask_f32, 4u) || !is_aligned(out_xt_f32, 4u) ||
        !is_aligned(out_xt_bf16, 2u)) return -2;
    if (spatial_mask_f32 != nullptr) {
        if (mask_hw <= 0 || channels <= 0 ||
            static_cast<int64_t>(mask_hw) * channels != n) return -2;
    }
    if (n == 0) return 0;

    size_t f32_b = 0, bf16_b = 0;
    if (!check_n_bytes(n, sizeof(float), f32_b) ||
        !check_n_bytes(n, sizeof(uint16_t), bf16_b)) return -2;
    if (partial_overlap(x0_f32, out_xt_f32, f32_b) ||
        partial_overlap(eps_f32, out_xt_f32, f32_b)) return -2;
    if (spatial_mask_f32) {
        const size_t mb = static_cast<size_t>(mask_hw) * sizeof(float);
        if (ptr_ranges_overlap(spatial_mask_f32, mb, out_xt_f32, f32_b)) return -2;
        if (out_xt_bf16 && ptr_ranges_overlap(spatial_mask_f32, mb, out_xt_bf16, bf16_b)) return -2;
    }
    if (out_xt_bf16 != nullptr) {
        if (ptr_ranges_overlap(out_xt_bf16, bf16_b, out_xt_f32, f32_b) ||
            ptr_ranges_overlap(out_xt_bf16, bf16_b, x0_f32, f32_b) ||
            ptr_ranges_overlap(out_xt_bf16, bf16_b, eps_f32, f32_b)) return -2;
    }

    try {
        const float w0 = 1.0f - sigma;
        const float w1 = sigma;
        const uint32_t g = grid1d(n);
        uint16_t* ob = static_cast<uint16_t*>(out_xt_bf16);
        if (spatial_mask_f32 != nullptr) {
            p2_rf_renoise_kernel<true><<<g, 256, 0, stream>>>(
                x0_f32, eps_f32, w0, w1, spatial_mask_f32, mask_hw, out_xt_f32, ob, n);
        } else {
            p2_rf_renoise_kernel<false><<<g, 256, 0, stream>>>(
                x0_f32, eps_f32, w0, w1, nullptr, 0, out_xt_f32, ob, n);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* ---- FM-36 E1-v2c Slice 1: LanPaint-RF + SARG exports ---- */

FDIT_API void fdit_lanpaint_default_config(FditLanPaintConfig* out_cfg) {
    if (!out_cfg) return;
    try {
        out_cfg->num_inner_steps = 3;
        out_cfg->step_size       = 0.20;
        out_cfg->friction        = 15.0;
        out_cfg->lambda          = 5.0;
        out_cfg->beta            = 1.0;
        out_cfg->sigma_min       = 0.20;
        out_cfg->sigma_max       = 0.92;
        out_cfg->noise_scale     = 1.0;
        out_cfg->big_score_clip  = 3.0;
    } catch (...) {
        /* POD field assignment cannot throw; guard kept for API uniformity. */
    }
}

FDIT_API int32_t fdit_lanpaint_plan_step(
    const FditLanPaintConfig* cfg,
    double sigma,
    FditLanPaintStepPlan* out_plan)
{
    if (!cfg || !out_plan) return -1;
    if (!validate_lanpaint_config(*cfg)) return -2;
    if (!std::isfinite(sigma)) return -2;
    if (sigma < 0.0 || sigma > 1.0) return -2; /* flow sigma lives in [0, 1] */
    try {
        FditLanPaintStepPlan p{};
        p.sigma           = sigma;
        p.one_minus_sigma = 1.0 - sigma;
        p.lambda_eff      = cfg->lambda; /* raw: kernel gates the BiG push on lambda > 0 */
        p.noise_scale     = cfg->noise_scale;
        p.big_dev_max     = cfg->big_score_clip * sigma; /* clip scale rides flow sigma */

        LanPaintOdu ox{}, oy{};
        if (!lanpaint_ou_system(cfg->friction, cfg->step_size, ox)) return -2;
        if (!lanpaint_ou_system(cfg->friction, cfg->beta * cfg->step_size, oy)) return -2;

        p.phi00_x = ox.phi00; p.phi01_x = ox.phi01; p.phi10_x = ox.phi10; p.phi11_x = ox.phi11;
        p.l00_x   = ox.l00;   p.l10_x   = ox.l10;   p.l11_x   = ox.l11;
        p.phi00_y = oy.phi00; p.phi01_y = oy.phi01; p.phi10_y = oy.phi10; p.phi11_y = oy.phi11;
        p.l00_y   = oy.l00;   p.l10_y   = oy.l10;   p.l11_y   = oy.l11;

        /* active == 0 bypass: zero inner steps, zero step size (no-op OU step),
         * or sigma outside the [sigma_min, sigma_max] painting window. */
        const bool in_window = (sigma >= cfg->sigma_min) && (sigma <= cfg->sigma_max);
        p.active               = (in_window && cfg->num_inner_steps > 0 && cfg->step_size > 0.0) ? 1 : 0;
        /* Inactive plans carry zero inner steps (bypass is a strict no-op). */
        p.num_inner_steps      = (p.active == 1) ? cfg->num_inner_steps : 0;
        p.lock_known_zero_ulp  = (cfg->beta == 0.0) ? 1 : 0;

        if (!lanpaint_plan_fit_f32(p)) return -2;
        *out_plan = p;
        return 0;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_lanpaint_inner_step_f32(
    const FditLanPaintStepPlan* plan,
    const float* z_in_f32,
    const float* q_in_f32,
    const void* v_ptr,
    int32_t v_is_bf16,
    const float* y0_f32,
    const float* mask_lat_f32,
    int32_t mask_hw,
    int32_t channels,
    int32_t reset_momentum,
    uint64_t seed,
    uint64_t subsequence,
    float* z_out_f32,
    float* q_out_f32,
    void* z_next_bf16,
    int64_t n,
    cudaStream_t stream)
{
    if (!plan || !z_in_f32 || !z_out_f32) return -1;
    if ((v_is_bf16 != 0) && (v_is_bf16 != 1)) return -2;
    if ((reset_momentum != 0) && (reset_momentum != 1)) return -2;
    if (channels < 1 || mask_hw < 0) return -2;
    if (mask_lat_f32 != nullptr) {
        if (mask_hw < 1) return -2;
        /* Shape contract: n == channels * mask_hw latent elements. */
        if (n != 0 && n != static_cast<int64_t>(channels) * static_cast<int64_t>(mask_hw)) return -2;
    }
    if (n < 0) return -2;
    if (!is_aligned(z_in_f32, 4u) || !is_aligned(q_in_f32, 4u) ||
        !is_aligned(z_out_f32, 4u) || !is_aligned(q_out_f32, 4u) ||
        !is_aligned(v_ptr, v_is_bf16 ? 2u : 4u) ||
        !is_aligned(y0_f32, 4u) || !is_aligned(mask_lat_f32, 4u) ||
        !is_aligned(z_next_bf16, 2u)) return -2;
    if ((plan->active != 0) && (plan->active != 1)) return -2;
    if (plan->num_inner_steps < 0 || plan->num_inner_steps > 64) return -2;
    if ((plan->active == 1) && (plan->num_inner_steps < 1)) return -2;
    if ((plan->lock_known_zero_ulp != 0) && (plan->lock_known_zero_ulp != 1)) return -2;
    if (!lanpaint_plan_fit_f32(*plan)) return -2;

    const bool bypass = (plan->active == 0);
    if (!bypass && (!q_in_f32 || !v_ptr || !q_out_f32)) return -1;
    /* y0 is required iff BiG can consume it: an active step with a latent mask present
     * and lambda_eff > -1 (lam <= -1 collapses C_y onto C_x, so y0 is unused). */
    if (!bypass && (mask_lat_f32 != nullptr) && (plan->lambda_eff > -1.0) && !y0_f32) return -1;
    if (n == 0) return 0;

    size_t f32_b = 0, v_b = 0, bf16_b = 0, mb = 0;
    if (!check_n_bytes(n, sizeof(float), f32_b)) return -2;
    if (!check_n_bytes(n, v_is_bf16 ? sizeof(uint16_t) : sizeof(float), v_b)) return -2;
    if (z_next_bf16 != nullptr && !check_n_bytes(n, sizeof(uint16_t), bf16_b)) return -2;

    /* Exact in-place aliasing allowed for z_in/z_out and q_in/q_out; all other
     * cross-buffer overlaps rejected. */
    if (partial_overlap(z_in_f32, z_out_f32, f32_b)) return -2;
    if (partial_overlap(q_in_f32, q_out_f32, f32_b)) return -2;
    if (q_out_f32 != nullptr) {
        if (ptr_ranges_overlap(q_out_f32, f32_b, z_out_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(q_out_f32, f32_b, z_in_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(q_out_f32, f32_b, v_ptr, v_b)) return -2;
    }
    if (ptr_ranges_overlap(v_ptr, v_b, z_out_f32, f32_b)) return -2;
    if (z_next_bf16 != nullptr && ptr_ranges_overlap(v_ptr, v_b, z_next_bf16, bf16_b)) return -2;
    /* bypass still reads q_in and writes z_out/q_out/z_next_bf16: checks apply unconditionally. */
    if (ptr_ranges_overlap(q_in_f32, f32_b, z_out_f32, f32_b)) return -2;
    if (!bypass) {
        if (ptr_ranges_overlap(y0_f32, f32_b, z_out_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(y0_f32, f32_b, q_out_f32, f32_b)) return -2;
    }
    if (mask_lat_f32 != nullptr) {
        mb = static_cast<size_t>(mask_hw) * sizeof(float);
        if (ptr_ranges_overlap(mask_lat_f32, mb, z_out_f32, f32_b)) return -2;
        if (!bypass && ptr_ranges_overlap(mask_lat_f32, mb, q_out_f32, f32_b)) return -2;
    }
    if (z_next_bf16 != nullptr) {
        if (ptr_ranges_overlap(z_next_bf16, bf16_b, z_out_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(z_next_bf16, bf16_b, q_out_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(z_next_bf16, bf16_b, z_in_f32, f32_b)) return -2;
        if (ptr_ranges_overlap(z_next_bf16, bf16_b, q_in_f32, f32_b)) return -2;
    }

    try {
        const uint32_t g = grid1d(n);
        uint16_t* zb = static_cast<uint16_t*>(z_next_bf16);
        const float s_f  = static_cast<float>(plan->sigma);
        const float oms  = static_cast<float>(plan->one_minus_sigma);
        const float lam  = static_cast<float>(plan->lambda_eff);
        const float nsf  = static_cast<float>(plan->noise_scale);
        const float bdm  = static_cast<float>(plan->big_dev_max);
        const float a00  = static_cast<float>(plan->phi00_x);
        const float a01  = static_cast<float>(plan->phi01_x);
        const float a10  = static_cast<float>(plan->phi10_x);
        const float a11  = static_cast<float>(plan->phi11_x);
        const float c00  = static_cast<float>(plan->l00_x);
        const float c10  = static_cast<float>(plan->l10_x);
        const float c11  = static_cast<float>(plan->l11_x);
        const float b00  = static_cast<float>(plan->phi00_y);
        const float b01  = static_cast<float>(plan->phi01_y);
        const float b10  = static_cast<float>(plan->phi10_y);
        const float b11  = static_cast<float>(plan->phi11_y);
        const float d00  = static_cast<float>(plan->l00_y);
        const float d10  = static_cast<float>(plan->l10_y);
        const float d11  = static_cast<float>(plan->l11_y);
        const int32_t rm = reset_momentum;
        const int32_t lf = plan->lock_known_zero_ulp;
        if (bypass) {
            lp_inner_step_kernel<false, false, true><<<g, 256, 0, stream>>>(
                z_in_f32, q_in_f32, v_ptr, y0_f32, mask_lat_f32, mask_hw,
                a00, a01, a10, a11, c00, c10, c11, b00, b01, b10, b11, d00, d10, d11,
                s_f, oms, lam, nsf, bdm, rm, lf, seed, subsequence, z_out_f32, q_out_f32, zb, n);
        } else if (v_is_bf16) {
            if (mask_lat_f32 != nullptr) {
                lp_inner_step_kernel<true, true, false><<<g, 256, 0, stream>>>(
                    z_in_f32, q_in_f32, v_ptr, y0_f32, mask_lat_f32, mask_hw,
                    a00, a01, a10, a11, c00, c10, c11, b00, b01, b10, b11, d00, d10, d11,
                    s_f, oms, lam, nsf, bdm, rm, lf, seed, subsequence, z_out_f32, q_out_f32, zb, n);
            } else {
                lp_inner_step_kernel<false, true, false><<<g, 256, 0, stream>>>(
                    z_in_f32, q_in_f32, v_ptr, y0_f32, mask_lat_f32, mask_hw,
                    a00, a01, a10, a11, c00, c10, c11, b00, b01, b10, b11, d00, d10, d11,
                    s_f, oms, lam, nsf, bdm, rm, lf, seed, subsequence, z_out_f32, q_out_f32, zb, n);
            }
        } else {
            if (mask_lat_f32 != nullptr) {
                lp_inner_step_kernel<true, false, false><<<g, 256, 0, stream>>>(
                    z_in_f32, q_in_f32, v_ptr, y0_f32, mask_lat_f32, mask_hw,
                    a00, a01, a10, a11, c00, c10, c11, b00, b01, b10, b11, d00, d10, d11,
                    s_f, oms, lam, nsf, bdm, rm, lf, seed, subsequence, z_out_f32, q_out_f32, zb, n);
            } else {
                lp_inner_step_kernel<false, false, false><<<g, 256, 0, stream>>>(
                    z_in_f32, q_in_f32, v_ptr, y0_f32, mask_lat_f32, mask_hw,
                    a00, a01, a10, a11, c00, c10, c11, b00, b01, b10, b11, d00, d10, d11,
                    s_f, oms, lam, nsf, bdm, rm, lf, seed, subsequence, z_out_f32, q_out_f32, zb, n);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

FDIT_API int32_t fdit_guidance_sarg_f32(
    const void* v_base_ptr,
    const void* v_aas_ptr,
    int32_t v_is_bf16,
    float rm_guidance_scale,
    float diff_clip,
    const float* spatial_mask_f32,
    int32_t mask_hw,
    int32_t channels,
    float* v_out_f32,
    void* v_out_bf16,
    int64_t n,
    cudaStream_t stream)
{
    if (!v_base_ptr || !v_aas_ptr) return -1;
    if (!v_out_f32 && !v_out_bf16) return -1; /* at least one output buffer */
    if ((v_is_bf16 != 0) && (v_is_bf16 != 1)) return -2;
    if (!std::isfinite(rm_guidance_scale)) return -2;
    if (!std::isfinite(diff_clip)) return -2; /* diff_clip <= 0 disables clipping */
    if (channels < 1 || mask_hw < 0) return -2;
    if (spatial_mask_f32 != nullptr) {
        if (mask_hw < 1) return -2;
        if (n != 0 && n != static_cast<int64_t>(channels) * static_cast<int64_t>(mask_hw)) return -2;
    }
    if (n < 0) return -2;
    if (!is_aligned(v_base_ptr, v_is_bf16 ? 2u : 4u) ||
        !is_aligned(v_aas_ptr, v_is_bf16 ? 2u : 4u) ||
        !is_aligned(v_out_f32, 4u) || !is_aligned(v_out_bf16, 2u) ||
        !is_aligned(spatial_mask_f32, 4u)) return -2;
    if (n == 0) return 0;

    size_t base_b = 0, aas_b = 0, out_b = 0, bf16_b = 0, mb = 0;
    if (!check_n_bytes(n, v_is_bf16 ? sizeof(uint16_t) : sizeof(float), base_b)) return -2;
    if (!check_n_bytes(n, v_is_bf16 ? sizeof(uint16_t) : sizeof(float), aas_b)) return -2;
    if (!check_n_bytes(n, sizeof(float), out_b)) return -2;
    if (v_out_bf16 != nullptr && !check_n_bytes(n, sizeof(uint16_t), bf16_b)) return -2;

    /* In-place aliasing is safe only when read/write element widths match. A BF16 input
     * (2B) feeding an FP32 output (4B) at the same base would let 4B writes clobber later
     * 2B reads (and vice versa), so that combination is rejected; all other cross-buffer
     * overlaps are rejected by true byte span. */
    if (v_out_f32 != nullptr) {
        if (v_base_ptr == v_out_f32) {
            if (v_is_bf16) return -2; /* 2B read vs 4B write at same base */
        } else if (ptr_ranges_overlap(v_base_ptr, base_b, v_out_f32, out_b)) {
            return -2;
        }
        if (ptr_ranges_overlap(v_aas_ptr, aas_b, v_out_f32, out_b)) return -2;
    }
    if (v_out_bf16 != nullptr) {
        if (v_base_ptr == v_out_bf16) {
            if (!v_is_bf16) return -2; /* 4B read vs 2B write at same base */
        } else if (ptr_ranges_overlap(v_base_ptr, base_b, v_out_bf16, bf16_b)) {
            return -2;
        }
        if (ptr_ranges_overlap(v_aas_ptr, aas_b, v_out_bf16, bf16_b)) return -2;
    }
    if (v_out_f32 != nullptr && v_out_bf16 != nullptr &&
        ptr_ranges_overlap(v_out_f32, out_b, v_out_bf16, bf16_b)) return -2;
    if (spatial_mask_f32 != nullptr) {
        mb = static_cast<size_t>(mask_hw) * sizeof(float);
        if (v_out_f32 != nullptr && ptr_ranges_overlap(spatial_mask_f32, mb, v_out_f32, out_b)) return -2;
        if (v_out_bf16 != nullptr && ptr_ranges_overlap(spatial_mask_f32, mb, v_out_bf16, bf16_b)) return -2;
    }

    try {
        const uint32_t g = grid1d(n);
        uint16_t* ob = static_cast<uint16_t*>(v_out_bf16);
        const bool apply = (rm_guidance_scale != 0.0f);
        if (apply) {
            if (v_is_bf16) {
                if (spatial_mask_f32 != nullptr) {
                    sarg_guidance_kernel<true, true, true><<<g, 256, 0, stream>>>(
                        v_base_ptr, v_aas_ptr, spatial_mask_f32, mask_hw,
                        rm_guidance_scale, diff_clip, v_out_f32, ob, n);
                } else {
                    sarg_guidance_kernel<false, true, true><<<g, 256, 0, stream>>>(
                        v_base_ptr, v_aas_ptr, nullptr, 0,
                        rm_guidance_scale, diff_clip, v_out_f32, ob, n);
                }
            } else {
                if (spatial_mask_f32 != nullptr) {
                    sarg_guidance_kernel<true, false, true><<<g, 256, 0, stream>>>(
                        v_base_ptr, v_aas_ptr, spatial_mask_f32, mask_hw,
                        rm_guidance_scale, diff_clip, v_out_f32, ob, n);
                } else {
                    sarg_guidance_kernel<false, false, true><<<g, 256, 0, stream>>>(
                        v_base_ptr, v_aas_ptr, nullptr, 0,
                        rm_guidance_scale, diff_clip, v_out_f32, ob, n);
                }
            }
        } else {
            if (v_is_bf16) {
                sarg_guidance_kernel<false, true, false><<<g, 256, 0, stream>>>(
                    v_base_ptr, v_aas_ptr, nullptr, 0,
                    rm_guidance_scale, diff_clip, v_out_f32, ob, n);
            } else {
                sarg_guidance_kernel<false, false, false><<<g, 256, 0, stream>>>(
                    v_base_ptr, v_aas_ptr, nullptr, 0,
                    rm_guidance_scale, diff_clip, v_out_f32, ob, n);
            }
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    } catch (...) {
        return -99;
    }
}

/* ---- 6. Wave FD-W13: FCEdit — Frequency-Calibrated Endpoint Correction ---- */

FDIT_API void fdit_fcedit_default_config(FditFcEditConfig* out) {
    if (out == nullptr) return;
    out->alpha      = 0.25f;
    out->beta       = 2.0f;
    out->n0         = 0.05f;
    out->tau        = 2.0f;
    out->nu         = 1.0f;
    out->eps        = 1e-6f;
    out->enable_sgd = 1;
    out->reserved   = 0;
}

FDIT_API int32_t fdit_fcedit_step_f32(
    const FditFcEditConfig* cfg,
    float* d_z_edit,
    const float* d_x_src,
    const float* d_v_src_cfg,
    const float* d_v_tar_cfg,
    const float* d_v_src_cond,
    float* d_out_gate_opt,
    int32_t channels,
    int32_t height,
    int32_t width,
    float t_i,
    float dt_i,
    float c_w,
    void* d_workspace_opt,
    size_t ws_bytes,
    cudaStream_t stream) {
    try {
        if (cfg == nullptr || d_z_edit == nullptr || d_x_src == nullptr ||
            d_v_src_cfg == nullptr || d_v_tar_cfg == nullptr || d_v_src_cond == nullptr) {
            return -1;
        }
        if (channels <= 0 || height <= 0 || width <= 0 ||
            height > FDIT_FCEDIT_MAX_SPATIAL_DIM || width > FDIT_FCEDIT_MAX_SPATIAL_DIM) {
            return -2;
        }
        if (!std::isfinite(cfg->alpha) || !std::isfinite(cfg->beta) || !std::isfinite(cfg->n0) ||
            !std::isfinite(cfg->tau)  || !std::isfinite(cfg->nu)   || !std::isfinite(cfg->eps) ||
            !std::isfinite(t_i) || !std::isfinite(dt_i) || !std::isfinite(c_w)) {
            return -2;
        }
        /* Domain validation: reject parameter ranges that can produce NaN/pole
         * blowups inside the Wiener/gate math (eps<=0 divides by eps; negative
         * exponents under/overflow; reserved must stay 0; t_i outside [0,1]). */
        if (!(cfg->eps > 0.0f) || cfg->alpha < 0.0f || cfg->n0 < 0.0f ||
            cfg->beta < 0.0f || cfg->tau < 0.0f || cfg->nu < 0.0f ||
            cfg->reserved != 0 || !(t_i >= 0.0f && t_i <= 1.0f)) {
            return -2;
        }
        const int64_t ch64 = channels;
        if (ch64 * height > static_cast<int64_t>(INT32_MAX) ||
            ch64 * width  > static_cast<int64_t>(INT32_MAX)) {
            return -2; /* grid-dim overflow */
        }
        const int64_t m = ch64 * height * width;
        if (m <= 0 || static_cast<uint64_t>(m) > (static_cast<uint64_t>(SIZE_MAX) / sizeof(float)) / 2u) {
            return -2;
        }
        const size_t plane_bytes = static_cast<size_t>(m) * sizeof(float);
        const size_t ws_required = plane_bytes * 2u; /* workA (delta/delta_bar) + workB (coeffs) */

        /* Alignment + alias hygiene: every non-null device pointer must be
         * 4-byte aligned (misaligned bases fault with cudaErrorMisalignedAddress),
         * and no two distinct buffers may overlap (ws==x_src / gate==z_edit would
         * corrupt the in-place pipeline). is_aligned() treats NULL as aligned. */
        const int64_t hw_chk = static_cast<int64_t>(height) * width;
        const void* rp[7] = { d_z_edit, d_x_src, d_v_src_cfg, d_v_tar_cfg,
                              d_v_src_cond, d_out_gate_opt, d_workspace_opt };
        const size_t rb[7] = { plane_bytes, plane_bytes, plane_bytes, plane_bytes,
                               plane_bytes, static_cast<size_t>(hw_chk) * sizeof(float),
                               ws_required };
        for (int32_t pi = 0; pi < 7; ++pi) {
            if (!is_aligned(rp[pi], 4u)) return -2;
        }
        /* Overlap hygiene applies ONLY to mutable buffers {z_edit[0], gate_opt[5],
         * workspace[6]} against every other buffer: read-only const-const aliasing
         * (e.g. d_v_src_cfg == d_v_src_cond used by CFG=1.0 distilled callers) is
         * harmless and must stay accepted. */
        for (int32_t mi : {0, 5, 6}) {
            if (rp[mi] == nullptr) continue;
            for (int32_t pi2 = 0; pi2 < 7; ++pi2) {
                if (pi2 == mi || rp[pi2] == nullptr) continue;
                if (ptr_ranges_overlap(rp[mi], rb[mi], rp[pi2], rb[pi2])) return -2;
            }
        }

        DevBuf local_ws;                 /* declared FIRST so its destructor frees AFTER sync */
        StreamSyncGuard sync_guard(stream, d_workspace_opt == nullptr);
        float* work_a = nullptr;
        float* work_b = nullptr;
        if (d_workspace_opt == nullptr) {
            if (local_ws.alloc(ws_required) != cudaSuccess) return -4;
            work_a = static_cast<float*>(local_ws.ptr);
            work_b = work_a + m;
        } else {
            if (ws_bytes < ws_required) return -3;
            work_a = static_cast<float*>(d_workspace_opt);
            work_b = work_a + m;
        }

        const int64_t hw = static_cast<int64_t>(height) * width;
        /* Dynamic per-call legacy opt-out (read on EVERY call): FDIT_SAMPLERS_LEGACY=1
         * runs the untouched W13 legacy kernel chain; unset or "0" takes the W31q
         * Speed-of-Light path below (zero ABI / scratch changes). */
        const bool legacy_on = fdit_samplers_use_legacy();
        if (!legacy_on) {
            const bool prep_al = (is_aligned(d_x_src, 16u) && is_aligned(d_z_edit, 16u) &&
                                  is_aligned(d_v_tar_cfg, 16u) && is_aligned(d_v_src_cond, 16u) &&
                                  is_aligned(work_a, 16u));
            if (prep_al) {
                fcedit_prep_sol_kernel<true><<<grid1d(m), 256, 0, stream>>>(
                    d_x_src, d_z_edit, d_v_tar_cfg, d_v_src_cond, work_a, m, t_i);
            } else {
                fcedit_prep_sol_kernel<false><<<grid1d(m), 256, 0, stream>>>(
                    d_x_src, d_z_edit, d_v_tar_cfg, d_v_src_cond, work_a, m, t_i);
            }
            const int32_t nrows = static_cast<int32_t>(ch64 * height);
            if (width <= 512) {
                const uint32_t rgrid = static_cast<uint32_t>((static_cast<int64_t>(nrows) + 3) / 4);
                const uint32_t rblk  = (width <= 128) ? 128u : 256u;
                const size_t   rsmem = static_cast<size_t>(4 * width) * sizeof(float);
                fcedit_row_dct_sol_kernel<false><<<rgrid, rblk, rsmem, stream>>>(work_a, work_b, width, nrows);
            } else {
                fcedit_row_dct_kernel<false><<<static_cast<uint32_t>(ch64 * height), 256,
                                               static_cast<size_t>(width) * sizeof(float), stream>>>(
                    work_a, work_b, width);
            }
            if (height <= 256) {
                if (height <= 128) {
                    const int32_t tiles = (width + 31) / 32;
                    const uint32_t fgrid = static_cast<uint32_t>(ch64) * static_cast<uint32_t>(tiles);
                    const size_t fsmem = static_cast<size_t>(2 * height * 33) * sizeof(float);
                    fcedit_col_dct_wiener_idct_sol_kernel<32><<<fgrid, dim3(32, 8), fsmem, stream>>>(
                        work_b, height, width, tiles, t_i, cfg->beta, cfg->n0, cfg->tau, cfg->nu, c_w);
                } else {
                    const int32_t tiles = (width + 15) / 16;
                    const uint32_t fgrid = static_cast<uint32_t>(ch64) * static_cast<uint32_t>(tiles);
                    const size_t fsmem = static_cast<size_t>(2 * height * 17) * sizeof(float);
                    fcedit_col_dct_wiener_idct_sol_kernel<16><<<fgrid, dim3(16, 8), fsmem, stream>>>(
                        work_b, height, width, tiles, t_i, cfg->beta, cfg->n0, cfg->tau, cfg->nu, c_w);
                }
            } else {
                fcedit_col_dct_kernel<false><<<static_cast<uint32_t>(ch64 * width), 256,
                                               static_cast<size_t>(height) * sizeof(float), stream>>>(
                    work_b, work_a, height, width);
                fcedit_wiener_kernel<<<grid1d(m), 256, 0, stream>>>(
                    work_a, height, width, m, t_i, cfg->beta, cfg->n0, cfg->tau, cfg->nu, c_w);
                fcedit_col_dct_kernel<true><<<static_cast<uint32_t>(ch64 * width), 256,
                                              static_cast<size_t>(height) * sizeof(float), stream>>>(
                    work_a, work_b, height, width);
            }
            if (width <= 512) {
                const uint32_t rgrid = static_cast<uint32_t>((static_cast<int64_t>(nrows) + 3) / 4);
                const uint32_t rblk  = (width <= 128) ? 128u : 256u;
                const size_t   rsmem = static_cast<size_t>(4 * width) * sizeof(float);
                fcedit_row_dct_sol_kernel<true><<<rgrid, rblk, rsmem, stream>>>(work_b, work_a, width, nrows);
            } else {
                fcedit_row_dct_kernel<true><<<static_cast<uint32_t>(ch64 * height), 256,
                                              static_cast<size_t>(width) * sizeof(float), stream>>>(
                    work_b, work_a, width);
            }
            if (cfg->enable_sgd != 0) {
                fcedit_gate_update_sol_kernel<true><<<grid1d(hw), 256, 0, stream>>>(
                    d_z_edit, d_v_src_cfg, d_v_tar_cfg, work_a, d_out_gate_opt,
                    channels, hw, dt_i, cfg->alpha, cfg->eps);
            } else {
                fcedit_gate_update_sol_kernel<false><<<grid1d(hw), 256, 0, stream>>>(
                    d_z_edit, d_v_src_cfg, d_v_tar_cfg, work_a, d_out_gate_opt,
                    channels, hw, dt_i, cfg->alpha, cfg->eps);
            }
        } else {
        fcedit_prep_kernel<<<grid1d(m), 256, 0, stream>>>(
            d_x_src, d_z_edit, d_v_tar_cfg, d_v_src_cond, work_a, m, t_i);
        fcedit_row_dct_kernel<false><<<static_cast<uint32_t>(ch64 * height), 256,
                                       static_cast<size_t>(width) * sizeof(float), stream>>>(
            work_a, work_b, width);
        fcedit_col_dct_kernel<false><<<static_cast<uint32_t>(ch64 * width), 256,
                                       static_cast<size_t>(height) * sizeof(float), stream>>>(
            work_b, work_a, height, width);
        fcedit_wiener_kernel<<<grid1d(m), 256, 0, stream>>>(
            work_a, height, width, m, t_i, cfg->beta, cfg->n0, cfg->tau, cfg->nu, c_w);
        fcedit_col_dct_kernel<true><<<static_cast<uint32_t>(ch64 * width), 256,
                                      static_cast<size_t>(height) * sizeof(float), stream>>>(
            work_a, work_b, height, width);
        fcedit_row_dct_kernel<true><<<static_cast<uint32_t>(ch64 * height), 256,
                                      static_cast<size_t>(width) * sizeof(float), stream>>>(
            work_b, work_a, width);
        if (cfg->enable_sgd != 0) {
            fcedit_gate_update_kernel<true><<<grid1d(hw), 256, 0, stream>>>(
                d_z_edit, d_v_src_cfg, d_v_tar_cfg, work_a, d_out_gate_opt,
                channels, hw, dt_i, cfg->alpha, cfg->eps);
        } else {
            fcedit_gate_update_kernel<false><<<grid1d(hw), 256, 0, stream>>>(
                d_z_edit, d_v_src_cfg, d_v_tar_cfg, work_a, d_out_gate_opt,
                channels, hw, dt_i, cfg->alpha, cfg->eps);
        }
        }
        if (cudaGetLastError() != cudaSuccess) return -4;
        return 0;
    } catch (...) {
        return -99;
    }
}

/* ======================================================================== */
/* Wave FD-W14a — DecFlowEdit (arXiv:2609.34237): Self-Localized Flow-Based   */
/* Image Editing via Guidance Decoupling. Zero-dependency pure-CUDA           */
/* latent-space primitives on CHW FP32 [C, H, W]. All kernels below are       */
/* grid-stride loops with zero dynamic shared memory and zero per-thread      */
/* local arrays -> STACK:0 LOCAL:0 across sm_80/86/89/120.                    */
/* ======================================================================== */

static bool decflow_cfg_valid(const FditDecFlowConfig* cfg) {
    if (!cfg || cfg->reserved != 0) return false;
    if (!std::isfinite(cfg->q_lo) || !std::isfinite(cfg->q_hi) || !std::isfinite(cfg->tau) ||
        !std::isfinite(cfg->sharpness) || !std::isfinite(cfg->lambda_bg) || !std::isfinite(cfg->eps)) {
        return false;
    }
    /* NaN-safe range checks (any comparison with NaN is false -> reject). */
    if (!(cfg->q_lo >= 0.0f && cfg->q_lo < 0.5f)) return false;
    if (!(cfg->q_hi > cfg->q_lo && cfg->q_hi <= 1.0f)) return false;
    if (!(cfg->tau >= 0.0f && cfg->tau <= 1.0f)) return false;
    if (!(cfg->sharpness > 0.0f)) return false;
    if (!(cfg->lambda_bg >= 0.0f && cfg->lambda_bg <= 1.0f)) return false;
    if (cfg->blur_radius < 0 || cfg->blur_radius > 8) return false;
    if (!(cfg->eps > 0.0f)) return false;
    return true;
}

/* Overflow-safe dimension -> byte-size conversion (dims strictly positive). */
static bool decflow_dims_to_bytes(int32_t channels, int32_t height, int32_t width,
                                  size_t& chw_bytes, size_t& hw_bytes) {
    const int64_t ch = static_cast<int64_t>(channels);
    const int64_t h  = static_cast<int64_t>(height);
    const int64_t w  = static_cast<int64_t>(width);
    if (ch > std::numeric_limits<int64_t>::max() / h) return false;
    const int64_t chw = ch * h;
    if (chw > std::numeric_limits<int64_t>::max() / w) return false;
    const int64_t n_chw = chw * w;
    if (!check_n_bytes(n_chw, sizeof(float), chw_bytes)) return false;
    const int64_t n_hw = h * w;                      /* <= (2^31-1)^2 < 2^62: safe */
    return check_n_bytes(n_hw, sizeof(float), hw_bytes);
}

/* Separable clamp-to-edge box smooth in FP64: horizontal pass along W then
 * vertical pass along H, window [i-r, i+r] clamped, mean = sum * 1/(2r+1).
 * r <= 0 is the identity. Host-side deterministic reference path feeding both
 * the GPU mask kernel (via a temp upload) and the quantile computation. */
static void decflow_box_smooth_host(const float* e_in, double* a_out,
                                    int32_t height, int32_t width, int32_t r) {
    const int64_t hw = static_cast<int64_t>(height) * static_cast<int64_t>(width);
    if (r <= 0) {
        for (int64_t i = 0; i < hw; ++i) a_out[static_cast<size_t>(i)] = static_cast<double>(e_in[static_cast<size_t>(i)]);
        return;
    }
    std::vector<double> tmp(static_cast<size_t>(hw));
    const double inv_win = 1.0 / static_cast<double>(2 * r + 1);
    for (int32_t y = 0; y < height; ++y) {           /* horizontal pass */
        const int64_t row = static_cast<int64_t>(y) * static_cast<int64_t>(width);
        for (int32_t x = 0; x < width; ++x) {
            double s = 0.0;
            for (int32_t k = -r; k <= r; ++k) {
                int32_t xx = x + k; if (xx < 0) xx = 0; else if (xx >= width) xx = width - 1;
                s += static_cast<double>(e_in[static_cast<size_t>(row + xx)]);
            }
            tmp[static_cast<size_t>(row + x)] = s * inv_win;
        }
    }
    for (int32_t y = 0; y < height; ++y) {           /* vertical pass */
        const int64_t row = static_cast<int64_t>(y) * static_cast<int64_t>(width);
        for (int32_t x = 0; x < width; ++x) {
            double s = 0.0;
            for (int32_t k = -r; k <= r; ++k) {
                int32_t yy = y + k; if (yy < 0) yy = 0; else if (yy >= height) yy = height - 1;
                s += tmp[static_cast<size_t>(yy) * static_cast<int64_t>(width) + static_cast<size_t>(x)];
            }
            a_out[static_cast<size_t>(row + x)] = s * inv_win;
        }
    }
}

/* Exact deterministic linear-interpolated empirical quantile of a sorted vector:
 * pos = q*(N-1); result interpolates between floor/ceil samples. */
static double decflow_quantile_sorted(const std::vector<double>& sorted_vals, double q) {
    const int64_t n = static_cast<int64_t>(sorted_vals.size());
    if (n <= 0) return 0.0;
    if (n == 1) return sorted_vals[0];
    const double pos = q * static_cast<double>(n - 1);
    const int64_t i0_f = static_cast<int64_t>(std::floor(pos));
    const int64_t i0 = std::min<int64_t>(std::max<int64_t>(i0_f, 0), n - 1);
    const double frac = pos - static_cast<double>(i0_f);
    if (frac > 0.0 && i0 + 1 < n) {
        return sorted_vals[static_cast<size_t>(i0)]
             + frac * (sorted_vals[static_cast<size_t>(i0 + 1)] - sorted_vals[static_cast<size_t>(i0)]);
    }
    return sorted_vals[static_cast<size_t>(i0)];
}

static __global__ void decflow_accum_prior_kernel(
    const float* __restrict__ v_tar, const float* __restrict__ v_src,
    float* __restrict__ accum, const int64_t n, const int32_t step_idx, const float weight) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float d = weight * (v_tar[i] - v_src[i]);
        accum[i] = (step_idx == 0) ? d : (accum[i] + d);
    }
}

static __global__ void decflow_energy_kernel(
    const float* __restrict__ accum, float* __restrict__ energy,
    const int32_t channels, const int64_t hw) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < hw; p += stride) {
        double acc_sq = 0.0;
        for (int32_t c = 0; c < channels; ++c) {
            const double t = static_cast<double>(accum[static_cast<int64_t>(c) * hw + p]);
            acc_sq += t * t;
        }
        energy[p] = static_cast<float>(sqrt(acc_sq)); /* FP64 L2 norm ||accum||_2 across C, FP32 store */
    }
}

static __global__ void decflow_mask_kernel(
    const float* __restrict__ a_smooth, float* __restrict__ mask, const int64_t hw,
    const float q_lo_emp, const float denom, const float tau, const float sharpness) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; p < hw; p += stride) {
        /* denom > cfg->eps > 0 is guaranteed host-side (degenerate spans take the
         * uniform-zero-mask path instead of this kernel). */
        float et = (a_smooth[p] - q_lo_emp) / denom;
        et = fminf(fmaxf(et, 0.0f), 1.0f);
        mask[p] = 1.0f / (1.0f + expf((tau - et) / sharpness));   /* sigmoid((et-tau)/s), overflow-safe */
    }
}

static __global__ void decflow_apply_update_kernel(
    float* __restrict__ z_edit, const float* __restrict__ v_tar_cfg,
    const float* __restrict__ v_src_cfg, const float* __restrict__ mask_hw,
    const int64_t n, const int64_t hw, const float dt_step, const float lambda_bg) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(gridDim.x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int64_t p = i % hw;                    /* CHW layout: index = c*hw + p */
        const float wgt = lambda_bg + (1.0f - lambda_bg) * mask_hw[p];
        z_edit[i] += dt_step * wgt * (v_tar_cfg[i] - v_src_cfg[i]);
    }
}

FDIT_API void fdit_decflow_default_config(FditDecFlowConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->q_lo       = 0.10f;
    out_cfg->q_hi       = 0.90f;
    out_cfg->tau        = 0.50f;
    out_cfg->sharpness  = 0.10f;
    out_cfg->lambda_bg  = 0.0f;
    out_cfg->blur_radius = 1;
    out_cfg->eps        = 1e-6f;
    out_cfg->reserved   = 0;
}

FDIT_API int32_t fdit_decflow_accum_prior_f32(
    const float* d_v_tar_nocfg, const float* d_v_src_nocfg,
    float* d_accum_delta_chw,
    int32_t channels, int32_t height, int32_t width,
    int32_t step_idx, float weight,
    cudaStream_t stream) {
    if (!d_v_tar_nocfg || !d_v_src_nocfg || !d_accum_delta_chw) return -1;
    if (channels <= 0 || height <= 0 || width <= 0) return -2;
    if (!std::isfinite(weight) || step_idx < 0) return -2;
    if (!is_aligned(d_v_tar_nocfg, 4u) || !is_aligned(d_v_src_nocfg, 4u) ||
        !is_aligned(d_accum_delta_chw, 4u)) return -2;
    size_t chw_bytes = 0, hw_unused = 0;
    if (!decflow_dims_to_bytes(channels, height, width, chw_bytes, hw_unused)) return -2;
    /* Reject every overlap involving the mutable accum buffer; const-const
     * aliasing (v_tar == v_src) is explicitly allowed. */
    if (ptr_ranges_overlap(d_accum_delta_chw, chw_bytes, d_v_tar_nocfg, chw_bytes)) return -2;
    if (ptr_ranges_overlap(d_accum_delta_chw, chw_bytes, d_v_src_nocfg, chw_bytes)) return -2;
    const int64_t n = static_cast<int64_t>(chw_bytes / sizeof(float));
    decflow_accum_prior_kernel<<<grid1d(n), 256, 0, stream>>>(
        d_v_tar_nocfg, d_v_src_nocfg, d_accum_delta_chw, n, step_idx, weight);
    if (cudaGetLastError() != cudaSuccess) return -4;
    return 0;
}

FDIT_API int32_t fdit_decflow_build_mask_f32(
    const FditDecFlowConfig* cfg,
    const float* d_accum_delta_chw,
    float* d_out_energy_hw,
    float* d_out_mask_hw,
    int32_t channels, int32_t height, int32_t width,
    cudaStream_t stream) {
    if (!cfg || !d_accum_delta_chw || !d_out_energy_hw || !d_out_mask_hw) return -1;
    if (channels <= 0 || height <= 0 || width <= 0) return -2;
    if (!decflow_cfg_valid(cfg)) return -2;
    if (!is_aligned(d_accum_delta_chw, 4u) || !is_aligned(d_out_energy_hw, 4u) ||
        !is_aligned(d_out_mask_hw, 4u)) return -2;
    size_t chw_bytes = 0, hw_bytes = 0;
    if (!decflow_dims_to_bytes(channels, height, width, chw_bytes, hw_bytes)) return -2;
    const int64_t nhw = static_cast<int64_t>(hw_bytes / sizeof(float));
    if (nhw > 65536) return -2;                      /* exact host quantile path bound */
    /* Reject mutable overlaps (outputs vs each other and vs the read input). */
    if (ptr_ranges_overlap(d_out_energy_hw, hw_bytes, d_out_mask_hw, hw_bytes)) return -2;
    if (ptr_ranges_overlap(d_out_energy_hw, hw_bytes, d_accum_delta_chw, chw_bytes)) return -2;
    if (ptr_ranges_overlap(d_out_mask_hw, hw_bytes, d_accum_delta_chw, chw_bytes)) return -2;

    /* 1) FP64-across-C spatial L2 energy -> raw E(x) in d_out_energy_hw. */
    decflow_energy_kernel<<<grid1d(nhw), 256, 0, stream>>>(
        d_accum_delta_chw, d_out_energy_hw, channels, nhw);
    if (cudaGetLastError() != cudaSuccess) return -4;

    /* 2) Bounded host copy of the raw energy: async D2H on the caller stream
     * followed by an explicit stream sync (no VRAM retention). */
    std::vector<float> hE(static_cast<size_t>(nhw));
    if (cudaMemcpyAsync(hE.data(), d_out_energy_hw, hw_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -4;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -4;

    /* 3) FP64 separable box smooth (radius 0 = identity) -> A(x). */
    std::vector<double> hA(static_cast<size_t>(nhw));
    decflow_box_smooth_host(hE.data(), hA.data(), height, width, cfg->blur_radius);

    /* 4) Exact linear-interpolated empirical quantiles over the sorted host copy. */
    std::vector<double> sA(hA);
    std::sort(sA.begin(), sA.end());
    const double qlo = decflow_quantile_sorted(sA, static_cast<double>(cfg->q_lo));
    const double qhi = decflow_quantile_sorted(sA, static_cast<double>(cfg->q_hi));

    /* 5) Degenerate span guard -> uniform 0.0 mask. */
    if ((qhi - qlo) <= static_cast<double>(cfg->eps)) {
        if (cudaMemsetAsync(d_out_mask_hw, 0, hw_bytes, stream) != cudaSuccess) return -4;
        return 0;
    }

    /* 6) Upload smoothed A to a short-lived temp buffer (stream-ordered free
     * before return -> 0 B leak), normalize + sigmoid on device. */
    float* d_a_tmp = nullptr;
    if (cudaMalloc(&d_a_tmp, hw_bytes) != cudaSuccess) return -4;
    std::vector<float> hAf(static_cast<size_t>(nhw));
    for (int64_t i = 0; i < nhw; ++i) hAf[static_cast<size_t>(i)] = static_cast<float>(hA[static_cast<size_t>(i)]);
    int32_t rc = 0;
    if (cudaMemcpyAsync(d_a_tmp, hAf.data(), hw_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        rc = -4;
    } else {
        const float denom = static_cast<float>(qhi - qlo);   /* > cfg->eps > 0 */
        decflow_mask_kernel<<<grid1d(nhw), 256, 0, stream>>>(
            d_a_tmp, d_out_mask_hw, nhw,
            static_cast<float>(qlo), denom, cfg->tau, cfg->sharpness);
        if (cudaGetLastError() != cudaSuccess) rc = -4;
    }
    /* Drain the caller stream before releasing the temp buffer so a supplied
     * stream can never race the free (keeps the 0 B leak guarantee exact). */
    if (rc == 0 && cudaStreamSynchronize(stream) != cudaSuccess) rc = -4;
    cudaFree(d_a_tmp);
    return rc;
}

FDIT_API int32_t fdit_decflow_apply_update_f32(
    const FditDecFlowConfig* cfg,
    float* d_z_edit_chw,
    const float* d_v_tar_cfg, const float* d_v_src_cfg,
    const float* d_mask_hw,
    int32_t channels, int32_t height, int32_t width,
    float dt_step,
    cudaStream_t stream) {
    if (!cfg || !d_z_edit_chw || !d_v_tar_cfg || !d_v_src_cfg || !d_mask_hw) return -1;
    if (channels <= 0 || height <= 0 || width <= 0) return -2;
    if (!decflow_cfg_valid(cfg)) return -2;
    if (!std::isfinite(dt_step)) return -2;
    if (!is_aligned(d_z_edit_chw, 4u) || !is_aligned(d_v_tar_cfg, 4u) ||
        !is_aligned(d_v_src_cfg, 4u) || !is_aligned(d_mask_hw, 4u)) return -2;
    size_t chw_bytes = 0, hw_bytes = 0;
    if (!decflow_dims_to_bytes(channels, height, width, chw_bytes, hw_bytes)) return -2;
    /* Reject every overlap involving the mutable z_edit buffer; const-const
     * aliasing among v_tar_cfg / v_src_cfg / mask is explicitly allowed. */
    if (ptr_ranges_overlap(d_z_edit_chw, chw_bytes, d_v_tar_cfg, chw_bytes)) return -2;
    if (ptr_ranges_overlap(d_z_edit_chw, chw_bytes, d_v_src_cfg, chw_bytes)) return -2;
    if (ptr_ranges_overlap(d_z_edit_chw, chw_bytes, d_mask_hw, hw_bytes)) return -2;
    const int64_t n = static_cast<int64_t>(chw_bytes / sizeof(float));
    const int64_t nhw = static_cast<int64_t>(hw_bytes / sizeof(float));
    decflow_apply_update_kernel<<<grid1d(n), 256, 0, stream>>>(
        d_z_edit_chw, d_v_tar_cfg, d_v_src_cfg, d_mask_hw,
        n, nhw, dt_step, cfg->lambda_bg);
    if (cudaGetLastError() != cudaSuccess) return -4;
    return 0;
}

} /* extern "C" */
