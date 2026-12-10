/*
 * Ferrite-DiT — test_pore_graft_sol.cpp: exhaustive standalone verification of the Wave FD-W30s
 * Speed-of-Light pore-graft / COFb paths (FDIT_PORE_GRAFT_LEGACY unset or "0").
 *
 *   1) Exhaustive parity vs BOTH legacy paths (LEGACY=1 Wave-15a AND LEGACY=2 Wave-15b prev-fast)
 *      across shapes {1x1 .. 1024x768}, gate {0,1}, lin {0,1}, sigma {0.6, 1.8, 4.5, 8.0}, prot
 *      {0,1}, plus NaN/Inf sanitization (max_abs <= 2e-5, mean_abs <= 1e-6).
 *   2) Independent CPU FP64 reference on {17x13, 33x19} for pore_graft & cofb_oklch, plus cofb
 *      parity vs LEGACY=1 (max_abs <= 5e-5).
 *   3) Bitwise protect >= 1.0f lock, exact full aliasing (out==ai / out==orig bitwise vs
 *      out-of-place; orig==ai vs ref(dA,dA); cofb out==A & out==B with matching lin=0) and clean
 *      API error codes (-1 NULL, -2 partial overlap, -2 cross-size alias).
 *   4) CUDA Graph capture + 5 NaN-poisoned replays for pore_graft (gate=1, gate=0) & cofb_oklch.
 *   5) Warm-up + 3-cycle VRAM leak check (cudaMemGetInfo delta == 0).
 *   6) Interleaved ABBA 26MP (6240x4160) benchmark comparing SoL (0) vs prev-fast (2) vs legacy
 *      (1) for gate=1 prot, gate=1 noprot, gate=0 prot, and cofb sRGB + linear.
 *
 * Hygiene: every device transfer multiplies byte counts by sizeof(float); no host stack pointers
 * are passed to kernels directly; NaN detection uses std::isnan plus uint32_t bit patterns.
 */

#include "fdit_pore_graft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

/* ================================================================== */
/* Helpers.                                                            */
/* ================================================================== */

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || std::isnan(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

static float* dev_alloc_bytes(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess || !p) return nullptr;
    return reinterpret_cast<float*>(p);
}

static void upload_f32(float* dst, const std::vector<float>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static void download_f32(std::vector<float>& dst, const float* src, size_t n_elems) {
    dst.resize(n_elems);
    cudaMemcpy(dst.data(), src, n_elems * sizeof(float), cudaMemcpyDeviceToHost);
}

/* Wave FD-W30s env dispatch: 0 -> SoL (default), 1 -> Wave-15a legacy, 2 -> Wave-15b prev-fast. */
static void set_mode_env(int mode) {
    char buf[8]; std::snprintf(buf, sizeof(buf), "%d", mode);
#ifdef _WIN32
    _putenv_s("FDIT_PORE_GRAFT_LEGACY", buf);
#else
    setenv("FDIT_PORE_GRAFT_LEGACY", buf, 1);
#endif
}

static bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static uint32_t g_lcg = 12345u;
static float lcg01() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return (float)((g_lcg >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static void fill_lcg(std::vector<float>& v, float lo, float hi) {
    for (float& x : v) x = lo + (hi - lo) * lcg01();
}

/* Parity comparison of two output vectors at the given tolerances. */
static void compare_parity(const std::vector<float>& a_v, const std::vector<float>& b_v,
                           double tol_max, double tol_mean, const char* tag) {
    double max_abs = 0.0, sum = 0.0;
    for (size_t i = 0; i < a_v.size(); ++i) {
        const double d = fabs((double)a_v[i] - (double)b_v[i]);
        if (d > max_abs) max_abs = d;
        sum += d;
    }
    const double mean = a_v.empty() ? 0.0 : sum / (double)a_v.size();
    const bool fin = scan_all_finite(a_v.data(), a_v.size()) && scan_all_finite(b_v.data(), b_v.size());
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s max_abs<=%.0e", tag, tol_max);   CHECK(max_abs <= tol_max, buf);
    std::snprintf(buf, sizeof(buf), "%s mean_abs<=%.0e", tag, tol_mean); CHECK(mean <= tol_mean, buf);
    std::snprintf(buf, sizeof(buf), "%s all outputs finite", tag);       CHECK(fin, buf);
    if (max_abs > tol_max || mean > tol_mean) {
        std::printf("  [%s] max_abs=%.3e mean_abs=%.3e\n", tag, max_abs, mean);
    }
}

/* ================================================================== */
/* Independent CPU FP64 reference implementations.                     */
/* ================================================================== */

static double fin64(double v) { return std::isfinite(v) ? v : 0.0; }

static int cpu_refl(int64_t i, int n) {          /* BORDER_REFLECT_101 fold, period 2*(n-1) */
    if (n <= 1) return 0;
    const int64_t p = (int64_t)2 * (n - 1);
    int64_t r = i % p;
    if (r < 0) r += p;
    if (r > (int64_t)(n - 1)) r = p - r;
    return (int)r;
}

/* Truncated radius exactly as the host radius_of lambda computes it (float ceil). */
static int cpu_radius(float sigma) {
    int R = (int)std::ceil(3.0f * sigma);
    if (R < 1) R = 1;
    if (R > 64) R = 64;
    return R;
}

/* Normalized truncated-Gaussian weights w[k], k in [-R, R], in FP64. */
static std::vector<double> cpu_gauss_weights(float sigma) {
    const int R = cpu_radius(sigma);
    const double s2 = 2.0 * (double)sigma * (double)sigma;
    std::vector<double> w((size_t)2 * R + 1);
    double sum = 0.0;
    for (int k = -R; k <= R; ++k) {
        const double d = (double)k;
        w[(size_t)k + R] = std::exp(-(d * d) / s2);
        sum += w[(size_t)k + R];
    }
    const double inv = 1.0 / sum;
    for (double& x : w) x *= inv;
    return w;
}

static void cpu_gauss_blur(const std::vector<double>& src, std::vector<double>& tmp, std::vector<double>& dst,
                           int W, int Hh, int ch, const std::vector<double>& w) {
    const int R = (int)(w.size() / 2);
    /* Horizontal pass: src -> tmp. */
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < ch; ++c) {
                double acc = 0.0;
                for (int k = -R; k <= R; ++k) {
                    acc += w[(size_t)k + R] * src[((size_t)y * W + cpu_refl((int64_t)x + k, W)) * ch + c];
                }
                tmp[((size_t)y * W + x) * ch + c] = acc;
            }
        }
    }
    /* Vertical pass: tmp -> dst. */
    for (int y = 0; y < Hh; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < ch; ++c) {
                double acc = 0.0;
                for (int k = -R; k <= R; ++k) {
                    acc += w[(size_t)k + R] * tmp[((size_t)cpu_refl((int64_t)y + k, Hh) * W + x) * ch + c];
                }
                dst[((size_t)y * W + x) * ch + c] = acc;
            }
        }
    }
}

/* IEC 61966-2-1 sRGB EOTF + D65 XYZ -> CIE Lab (L in [0,100]) in FP64. */
static void cpu_rgb_to_lab64(double r, double g, double b, int lin, double& L, double& A, double& Bc) {
    if (!lin) {
        auto dec = [](double c) {
            return (c > 0.04045) ? std::pow((c + 0.055) * (1.0 / 1.055), 2.4) : c * (1.0 / 12.92);
        };
        r = fin64(dec(r)); g = fin64(dec(g)); b = fin64(dec(b));
    }
    const double X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    const double Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    const double Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    const double eps = 216.0 / 24389.0;
    const double kappa = 24389.0 / 27.0;
    const double rx = X / 0.95047, ry = Y / 1.0, rz = Z / 1.08883;   /* D65 white */
    const double fx = (rx > eps) ? std::cbrt(rx) : (kappa * rx + 16.0) * (1.0 / 116.0);
    const double fy = (ry > eps) ? std::cbrt(ry) : (kappa * ry + 16.0) * (1.0 / 116.0);
    const double fz = (rz > eps) ? std::cbrt(rz) : (kappa * rz + 16.0) * (1.0 / 116.0);
    L  = 116.0 * fy - 16.0;
    A  = 500.0 * (fx - fy);
    Bc = 200.0 * (fy - fz);
}

/* Björn Ottosson exact Oklab forward / inverse in FP64. */
static void cpu_oklab_fwd64(double r, double g, double b, double& L, double& A, double& Bc) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double l_ = std::cbrt(l), m_ = std::cbrt(m), s_ = std::cbrt(s);
    L  = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    A  = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    Bc = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}

static void cpu_oklab_inv64(double L, double A, double Bc, double& r, double& g, double& b) {
    const double l_ = L + 0.3963377774 * A + 0.2158037573 * Bc;
    const double m_ = L - 0.1055613458 * A - 0.0638541728 * Bc;
    const double s_ = L - 0.0894841775 * A - 1.2914855480 * Bc;
    const double l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Full FP64 reference for fdit_pore_graft_rgb_f32 (mirrors the documented algorithm exactly). */
static void cpu_pore_ref(const std::vector<float>& hO, const std::vector<float>& hA,
                         const std::vector<float>* hP, std::vector<float>& out,
                         int W, int Hh, const FditPoreGraftConfig& cfg) {
    const int64_t u = (int64_t)W * Hh;
    const float sp = cfg.sigma_pore;
    const float ps = cfg.pore_strength;
    const float thr = cfg.defect_thresh;
    const float boost = cfg.meso_boost;
    const int lin = cfg.input_is_linear;
    const int gate = cfg.bandpass_gate;
    const float s_b1_lo = fminf(fmaxf(sp * cfg.b1_lo_mult, 0.8f), 1.5f);
    const float s_b1_hi = fminf(fmaxf(sp * cfg.b1_hi_mult, 8.0f), 20.0f);
    const float meso_sigma = fmaxf(2.5f, sp * 2.0f);
    const int R_sp = cpu_radius(sp), R_lo = cpu_radius(s_b1_lo);
    const int R_hi = cpu_radius(s_b1_hi), R_meso = cpu_radius(meso_sigma);
    (void)R_sp; (void)R_lo; (void)R_hi; (void)R_meso;   /* radii implicit in weight vectors */

    std::vector<double> dO((size_t)u * 3), dA((size_t)u * 3);
    for (size_t i = 0; i < (size_t)u * 3; ++i) { dO[i] = fin64(hO[i]); dA[i] = fin64(hA[i]); }

    std::vector<double> D_raw((size_t)u);
    if (gate == 1) {
        std::vector<double> labdiff((size_t)u * 3), tmp((size_t)u * 3), Glo((size_t)u * 3), Ghi((size_t)u * 3);
        for (int64_t i = 0; i < u; ++i) {
            double L0, A0, B0, L1, A1, B1;
            cpu_rgb_to_lab64(dO[(size_t)i * 3], dO[(size_t)i * 3 + 1], dO[(size_t)i * 3 + 2], lin, L0, A0, B0);
            cpu_rgb_to_lab64(dA[(size_t)i * 3], dA[(size_t)i * 3 + 1], dA[(size_t)i * 3 + 2], lin, L1, A1, B1);
            labdiff[(size_t)i * 3]     = L0 - L1;
            labdiff[(size_t)i * 3 + 1] = A0 - A1;
            labdiff[(size_t)i * 3 + 2] = B0 - B1;
        }
        cpu_gauss_blur(labdiff, tmp, Glo, W, Hh, 3, cpu_gauss_weights(s_b1_lo));
        cpu_gauss_blur(labdiff, tmp, Ghi, W, Hh, 3, cpu_gauss_weights(s_b1_hi));
        for (int64_t i = 0; i < u; ++i) {
            double acc = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double d = (Ghi[(size_t)i * 3 + c] - Glo[(size_t)i * 3 + c]) * 0.01;
                acc += d * d;
            }
            D_raw[(size_t)i] = std::sqrt(acc + 1e-10);
        }
    } else {
        for (int64_t i = 0; i < u; ++i) {
            const double m0 = fabs(dO[(size_t)i * 3]     - dA[(size_t)i * 3]);
            const double m1 = fabs(dO[(size_t)i * 3 + 1] - dA[(size_t)i * 3 + 1]);
            const double m2 = fabs(dO[(size_t)i * 3 + 2] - dA[(size_t)i * 3 + 2]);
            D_raw[(size_t)i] = std::max(m0, std::max(m1, m2));
        }
    }

    /* Meso-scale delta smoothing + boost (in-place max into D_raw). */
    {
        std::vector<double> tmp((size_t)u), Dmeso((size_t)u);
        cpu_gauss_blur(D_raw, tmp, Dmeso, W, Hh, 1, cpu_gauss_weights(meso_sigma));
        for (int64_t i = 0; i < u; ++i) {
            D_raw[(size_t)i] = std::max(D_raw[(size_t)i], Dmeso[(size_t)i] * (double)boost);
        }
    }

    /* Low-frequency split at sigma_pore on the RGB diff plane. */
    std::vector<double> diff((size_t)u * 3), lf((size_t)u * 3), tmp2((size_t)u * 3);
    for (size_t i = 0; i < (size_t)u * 3; ++i) diff[i] = dO[i] - dA[i];
    cpu_gauss_blur(diff, tmp2, lf, W, Hh, 3, cpu_gauss_weights(sp));

    /* Final composite: smoothstep gate + HF recombination + protect lock. */
    out.resize((size_t)u * 3);
    const double flo = (double)(0.5f * thr);
    const double fhi = (double)(1.5f * thr);
    const double inv_span = 1.0 / std::max(fhi - flo, (double)1e-6f);
    for (int64_t i = 0; i < u; ++i) {
        const double de = D_raw[(size_t)i];
        double tt = (de - flo) * inv_span;
        tt = std::min(std::max(tt, 0.0), 1.0);
        const double m_cleaned = tt * tt * (3.0 - 2.0 * tt);
        const double ks = (1.0 - m_cleaned) * (double)ps;
        for (int c = 0; c < 3; ++c) {
            const double hf = diff[(size_t)i * 3 + c] - lf[(size_t)i * 3 + c];
            double v = std::min(std::max(dA[(size_t)i * 3 + c] + ks * hf, 0.0), 1.0);
            if (hP) {
                double p = fin64((*hP)[(size_t)i]);
                p = std::min(std::max(p, 0.0), 1.0);
                const double os = dO[(size_t)i * 3 + c];
                v = (p >= 1.0) ? os : (v * (1.0 - p) + os * p);   /* bitwise lock copy */
            }
            out[(size_t)i * 3 + c] = (float)fin64(v);
        }
    }
}

/* Full FP64 reference for fdit_cofb_oklch_mix_rgb_f32. */
static void cpu_cofb_ref(const std::vector<float>& hA, const std::vector<float>& hB,
                         const std::vector<float>* hT, std::vector<float>& out,
                         int W, int Hh, float t_scalar, float chroma_n, float chroma_sigma, int lin) {
    const int64_t u = (int64_t)W * Hh;
    out.resize((size_t)u * 3);
    for (int64_t i = 0; i < u; ++i) {
        const double raw_t = hT ? fin64((*hT)[(size_t)i]) : (double)t_scalar;
        if (!(raw_t > 0.0)) {                       /* t <= 0 or NaN -> copy A */
            for (int c = 0; c < 3; ++c) out[(size_t)i * 3 + c] = (float)fin64(hA[(size_t)i * 3 + c]);
            continue;
        }
        if (raw_t >= 1.0) {                         /* t >= 1 -> copy B */
            for (int c = 0; c < 3; ++c) out[(size_t)i * 3 + c] = (float)fin64(hB[(size_t)i * 3 + c]);
            continue;
        }
        const double tc = raw_t;
        double ar = fin64(hA[(size_t)i * 3]), ag = fin64(hA[(size_t)i * 3 + 1]), ab = fin64(hA[(size_t)i * 3 + 2]);
        double br = fin64(hB[(size_t)i * 3]), bg = fin64(hB[(size_t)i * 3 + 1]), bb = fin64(hB[(size_t)i * 3 + 2]);
        if (!lin) {
            auto dec = [](double c) {
                return (c > 0.04045) ? std::pow((c + 0.055) * (1.0 / 1.055), 2.4) : c * (1.0 / 12.92);
            };
            ar = fin64(dec(ar)); ag = fin64(dec(ag)); ab = fin64(dec(ab));
            br = fin64(dec(br)); bg = fin64(dec(bg)); bb = fin64(dec(bb));
        }
        double La, Aa, Ba, Lb, Ab_, Bb;
        cpu_oklab_fwd64(ar, ag, ab, La, Aa, Ba);
        cpu_oklab_fwd64(br, bg, bb, Lb, Ab_, Bb);
        const double L_lin = La + tc * (Lb - La);
        const double a_lin = Aa + tc * (Ab_ - Aa);
        const double b_lin = Ba + tc * (Bb - Ba);
        const double Ca = std::sqrt(Aa * Aa + Ba * Ba);
        const double Cb = std::sqrt(Ab_ * Ab_ + Bb * Bb);
        const double ha = std::atan2(Ba, Aa);
        const double hb = std::atan2(Bb, Ab_);
        const double dh = std::remainder(hb - ha, 6.283185307179586);   /* shortest arc */
        const double C_pol = Ca + tc * (Cb - Ca);
        const double h_pol = ha + tc * dh;
        const double a_pol = C_pol * std::cos(h_pol);
        const double b_pol = C_pol * std::sin(h_pol);
        const double C_eff = std::min(Ca, Cb);
        const double r = C_eff / (double)chroma_sigma;
        const double w = (r > 0.0) ? (1.0 / (1.0 + std::pow(r, -(double)chroma_n))) : 0.0;
        const double a_out  = w * a_pol + (1.0 - w) * a_lin;
        const double b_outv = w * b_pol + (1.0 - w) * b_lin;
        double rr, gg, bb2;
        cpu_oklab_inv64(L_lin, a_out, b_outv, rr, gg, bb2);
        rr = std::min(std::max(fin64(rr), 0.0), 1.0);
        gg = std::min(std::max(fin64(gg), 0.0), 1.0);
        bb2 = std::min(std::max(fin64(bb2), 0.0), 1.0);
        if (!lin) {
            auto enc = [](double c) {
                return (c <= 0.0031308) ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
            };
            rr = fin64(enc(rr)); gg = fin64(enc(gg)); bb2 = fin64(enc(bb2));
        }
        out[(size_t)i * 3]     = (float)rr;
        out[(size_t)i * 3 + 1] = (float)gg;
        out[(size_t)i * 3 + 2] = (float)bb2;
    }
}

/* ================================================================== */
/* GPU test cases.                                                     */
/* ================================================================== */

/* Run one full pipeline at the given shape in all three modes and compare SoL vs BOTH legacy
 * paths (max_abs <= 2e-5, mean_abs <= 1e-6). */
static void parity_case(int W, int Hh, int gate, int lin, float sigma, bool use_prot,
                        bool inject_nonfinite, const char* tag) {
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);                          /* includes p >= 1.0 lock pixels */
    if (inject_nonfinite) {                            /* NaN / Inf sanitization coverage */
        hO[0]            = NAN;      hO[n3 / 2]       = INFINITY;
        hA[n3 - 1]       = -INFINITY; hA[n3 / 3]      = NAN;
        hP[0]            = NAN;      hP[u - 1]        = INFINITY;
        if (u > 4) hP[u / 2] = -INFINITY;
    }

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = use_prot ? dev_alloc_bytes((size_t)u * sizeof(float)) : nullptr;
    float* dOut0 = dev_alloc_bytes(n3 * sizeof(float));
    float* dOut1 = dev_alloc_bytes(n3 * sizeof(float));
    float* dOut2 = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, gate);
    CHECK(ws > 0, tag);
    if (ws > 0) cudaMalloc(&dWs, (size_t)ws);
    CHECK(dO && dA && dOut0 && dOut1 && dOut2 && dWs && (!use_prot || dP), tag);
    if (!dO || !dA || !dOut0 || !dOut1 || !dOut2 || !dWs || (use_prot && !dP)) {
        if (dO) cudaFree(dO);
        if (dA) cudaFree(dA);
        if (dP) cudaFree(dP);
        if (dOut0) cudaFree(dOut0);
        if (dOut1) cudaFree(dOut1);
        if (dOut2) cudaFree(dOut2);
        if (dWs) cudaFree(dWs);
        return;
    }
    upload_f32(dO, hO); upload_f32(dA, hA);
    if (use_prot) upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = sigma; cfg.bandpass_gate = gate; cfg.input_is_linear = lin;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    float* outs[3] = { dOut0, dOut1, dOut2 };
    for (int mode = 0; mode <= 2; ++mode) {
        set_mode_env(mode);
        CHECK(fdit_pore_graft_rgb_f32(dO, dA, use_prot ? dP : nullptr, outs[mode], dWs, ws,
                                      W,Hh,&cfg, stream) == 0, tag);
        cudaStreamSynchronize(stream);
    }

    std::vector<float> out0, out1, out2;
    download_f32(out0, dOut0, n3);
    download_f32(out1, dOut1, n3);
    download_f32(out2, dOut2, n3);
    char t1[256], t2[256];
    std::snprintf(t1, sizeof(t1), "%s SoL-vs-legacy", tag);
    std::snprintf(t2, sizeof(t2), "%s SoL-vs-prevfast", tag);
    compare_parity(out0, out1, 2e-5, 1e-6, t1);
    compare_parity(out0, out2, 2e-5, 1e-6, t2);

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); if (dP) cudaFree(dP);
    cudaFree(dOut0); cudaFree(dOut1); cudaFree(dOut2); cudaFree(dWs);
}

/* Independent CPU FP64 reference check for pore_graft on one shape/config. */
static void fp64_pore_case(int W, int Hh, int gate, int lin, float sigma, bool use_prot, const char* tag) {
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = use_prot ? dev_alloc_bytes((size_t)u * sizeof(float)) : nullptr;
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, gate);
    cudaMalloc(&dWs, (size_t)ws);
    CHECK(dO && dA && dOut && dWs && (!use_prot || dP), tag);
    if (!dO || !dA || !dOut || !dWs || (use_prot && !dP)) {
        if (dO) cudaFree(dO); if (dA) cudaFree(dA); if (dP) cudaFree(dP);
        if (dOut) cudaFree(dOut); if (dWs) cudaFree(dWs);
        return;
    }
    upload_f32(dO, hO); upload_f32(dA, hA);
    if (use_prot) upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = sigma; cfg.bandpass_gate = gate; cfg.input_is_linear = lin;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);                                   /* SoL path */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, use_prot ? dP : nullptr, dOut, dWs, ws,
                                  W,Hh,&cfg, stream) == 0, tag);
    cudaStreamSynchronize(stream);

    std::vector<float> gpu_out;
    download_f32(gpu_out, dOut, n3);

    std::vector<float> ref_out;
    cpu_pore_ref(hO, hA, use_prot ? &hP : nullptr, ref_out, W,Hh,cfg);
    compare_parity(gpu_out, ref_out, 2e-3, 3e-4, tag); /* FP32 pipeline vs FP64 reference */

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); if (dP) cudaFree(dP);
    cudaFree(dOut); cudaFree(dWs);
}

/* Independent CPU FP64 reference check for cofb_oklch + parity vs LEGACY=1 on one shape/config. */
static void fp64_cofb_case(int W, int Hh, int lin, float t_scalar, float chroma_n,
                           float chroma_sigma, bool use_tmap, const char* tag) {
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hA(n3), hB(n3), hT((size_t)u);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hB, 0.0f, 1.0f);
    fill_lcg(hT, -0.2f, 1.2f);                         /* exercises both endpoint invariants */

    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dB = dev_alloc_bytes(n3 * sizeof(float));
    float* dT = use_tmap ? dev_alloc_bytes((size_t)u * sizeof(float)) : nullptr;
    float* dOutS = dev_alloc_bytes(n3 * sizeof(float));
    float* dOutL = dev_alloc_bytes(n3 * sizeof(float));
    CHECK(dA && dB && dOutS && dOutL && (!use_tmap || dT), tag);
    if (!dA || !dB || !dOutS || !dOutL || (use_tmap && !dT)) {
        if (dA) cudaFree(dA); if (dB) cudaFree(dB); if (dT) cudaFree(dT);
        if (dOutS) cudaFree(dOutS); if (dOutL) cudaFree(dOutL);
        return;
    }
    upload_f32(dA, hA); upload_f32(dB, hB);
    if (use_tmap) upload_f32(dT, hT);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_mode_env(0);                                   /* SoL path */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, use_tmap ? dT : nullptr, dOutS,
                                      W, Hh, t_scalar, chroma_n, chroma_sigma, lin, stream) == 0, tag);
    set_mode_env(1);                                   /* legacy cf_k_mix */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, use_tmap ? dT : nullptr, dOutL,
                                      W, Hh, t_scalar, chroma_n, chroma_sigma, lin, stream) == 0, tag);
    cudaStreamSynchronize(stream);

    std::vector<float> outS, outL;
    download_f32(outS, dOutS, n3);
    download_f32(outL, dOutL, n3);

    std::vector<float> ref_out;
    cpu_cofb_ref(hA, hB, use_tmap ? &hT : nullptr, ref_out, W, Hh,
                 t_scalar, chroma_n, chroma_sigma, lin);
    char t1[256], t2[256];
    std::snprintf(t1, sizeof(t1), "%s cofb-vs-fp64ref", tag);
    std::snprintf(t2, sizeof(t2), "%s cofb-vs-legacy", tag);
    compare_parity(outS, ref_out, 1.5e-4, 3e-5, t1);   /* FP32 SFU pipeline vs FP64 reference */
    compare_parity(outS, outL, 5e-5, 1e-5, t2);        /* GPU-vs-GPU contract tolerance */

    cudaStreamDestroy(stream);
    cudaFree(dA); cudaFree(dB); if (dT) cudaFree(dT);
    cudaFree(dOutS); cudaFree(dOutL);
}

/* Bitwise protect >= 1.0f lock check on the SoL path and the legacy path. */
static void protect_lock_case() {
    const int W = 512, Hh = 384;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);                          /* scattered p >= 1.0 locks */
    hP[0] = 1.0f; hP[u - 1] = 2.5f; hP[u / 2] = NAN;   /* exact lock + over-lock + NaN */

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOutS = dev_alloc_bytes(n3 * sizeof(float));
    float* dOutL = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 4.5f; cfg.bandpass_gate = 1;      /* R_sp = 14: fused composite path */

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    set_mode_env(0);
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOutS, dWs, ws, W,Hh,&cfg, stream) == 0, "lock sol rc");
    cudaStreamSynchronize(stream);
    set_mode_env(1);
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOutL, dWs, ws, W,Hh,&cfg, stream) == 0, "lock legacy rc");
    cudaStreamSynchronize(stream);

    std::vector<float> outS, outL;
    download_f32(outS, dOutS, n3);
    download_f32(outL, dOutL, n3);

    size_t locked = 0;
    bool okS = true, okL = true;
    for (int64_t i = 0; i < u; ++i) {
        const float p = hP[(size_t)i];
        if (!std::isfinite(p) || p < 1.0f) continue;   /* pg_clamp01(pg_fin(p)) >= 1 iff finite p >= 1 */
        ++locked;
        for (int c = 0; c < 3; ++c) {
            uint32_t bO, bS, bL;
            std::memcpy(&bO, &hO[(size_t)i * 3 + c], sizeof(bO));
            std::memcpy(&bS, &outS[(size_t)i * 3 + c], sizeof(bS));
            std::memcpy(&bL, &outL[(size_t)i * 3 + c], sizeof(bL));
            if (bS != bO) okS = false;                 /* bitwise lock copy on SoL path */
            if (bL != bO) okL = false;                 /* bitwise lock copy on legacy path */
        }
    }
    CHECK(locked > 0, "protect lock: locked pixels exist");
    CHECK(okS, "protect lock: SoL path bitwise orig copy at p >= 1");
    CHECK(okL, "protect lock: legacy path bitwise orig copy at p >= 1");
    CHECK(scan_all_finite(outS.data(), outS.size()) && scan_all_finite(outL.data(), outL.size()),
          "protect lock: all outputs finite");

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOutS); cudaFree(dOutL); cudaFree(dWs);
}

/* Exact full aliasing on the SoL path: d_out == d_ai and d_out == d_orig bit-identical vs
 * out-of-place; orig == ai bit-identical vs out-of-place same-inputs AND vs ref(dA,dA). */
static void aliasing_case(int W, int Hh) {
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.4f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOutRef = dev_alloc_bytes(n3 * sizeof(float));
    float* dOutAA = dev_alloc_bytes(n3 * sizeof(float));   /* orig == ai target */
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 8.0f; cfg.bandpass_gate = 1;      /* R_sp = 24 boundary of the fused path */

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);

    /* Out-of-place reference run. */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOutRef, dWs, ws, W,Hh,&cfg, stream) == 0, "alias ref rc");
    cudaStreamSynchronize(stream);
    std::vector<float> ref_out;
    download_f32(ref_out, dOutRef, n3);

    /* d_out == d_ai: overwrite dA with the result and compare bitwise. */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dA, dWs, ws, W,Hh,&cfg, stream) == 0, "alias out==ai rc");
    cudaStreamSynchronize(stream);
    std::vector<float> out_ali;
    download_f32(out_ali, dA, n3);
    char tag[128];
    std::snprintf(tag, sizeof(tag), "alias %dx%d out==ai bitwise", W, Hh);
    CHECK(bits_equal(out_ali, ref_out), tag);

    /* d_out == d_orig: overwrite dO with the result and compare bitwise. Restore BOTH inputs:
     * dA was overwritten by the out==ai run above and dO by nothing yet. */
    upload_f32(dO, hO);                                /* restore original image data */
    upload_f32(dA, hA);                                /* restore ai image data (clobbered by out==ai) */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dO, dWs, ws, W,Hh,&cfg, stream) == 0, "alias out==orig rc");
    cudaStreamSynchronize(stream);
    download_f32(out_ali, dO, n3);
    std::snprintf(tag, sizeof(tag), "alias %dx%d out==orig bitwise", W, Hh);
    CHECK(bits_equal(out_ali, ref_out), tag);

    /* orig == ai: aliased run vs out-of-place same-inputs run AND vs FP64 ref(dA,dA). */
    upload_f32(dO, hO);                                /* restore for cleanliness */
    CHECK(fdit_pore_graft_rgb_f32(dA, dA, dP, dOutAA, dWs, ws, W,Hh,&cfg, stream) == 0, "alias orig==ai rc");
    cudaStreamSynchronize(stream);
    std::vector<float> out_aa;
    download_f32(out_aa, dOutAA, n3);

    float* dX = dev_alloc_bytes(n3 * sizeof(float));   /* fresh copy of hA for the OO run */
    float* dOutOO = dev_alloc_bytes(n3 * sizeof(float));
    upload_f32(dX, hA);
    CHECK(fdit_pore_graft_rgb_f32(dX, dA, dP, dOutOO, dWs, ws, W,Hh,&cfg, stream) == 0,
          "alias orig==ai oo rc");
    cudaStreamSynchronize(stream);
    std::vector<float> out_oo;
    download_f32(out_oo, dOutOO, n3);
    std::snprintf(tag, sizeof(tag), "alias %dx%d orig==ai bitwise vs oo", W, Hh);
    CHECK(bits_equal(out_aa, out_oo), tag);

    std::vector<float> ref_aa;
    cpu_pore_ref(hA, hA, &hP, ref_aa, W,Hh,cfg);     /* ref(dA,dA) */
    std::snprintf(tag, sizeof(tag), "alias %dx%d orig==ai vs ref(dA,dA)", W, Hh);
    compare_parity(out_aa, ref_aa, 2e-3, 3e-4, tag);

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOutRef); cudaFree(dOutAA);
    cudaFree(dX); cudaFree(dOutOO); cudaFree(dWs);
}

/* Cofb exact full aliasing on the SoL path: out == A and out == B (matching lin=0) bit-identical
 * vs out-of-place runs. */
static void cofb_aliasing_case() {
    const int W = 331, Hh = 197;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hA(n3), hB(n3), hT((size_t)u);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hB, 0.0f, 1.0f);
    fill_lcg(hT, -0.2f, 1.2f);

    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dB = dev_alloc_bytes(n3 * sizeof(float));
    float* dT = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOutRef = dev_alloc_bytes(n3 * sizeof(float));
    upload_f32(dA, hA); upload_f32(dB, hB); upload_f32(dT, hT);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);

    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dOutRef,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, stream) == 0, "cofb alias ref rc");
    cudaStreamSynchronize(stream);
    std::vector<float> ref_out;
    download_f32(ref_out, dOutRef, n3);

    /* out == A: overwrite dA with the result and compare bitwise. */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dA,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, stream) == 0, "cofb alias out==A rc");
    cudaStreamSynchronize(stream);
    std::vector<float> out_ali;
    download_f32(out_ali, dA, n3);
    CHECK(bits_equal(out_ali, ref_out), "cofb alias out==A bitwise");

    /* out == B: fresh copies of hA/hB so the aliased run sees pristine inputs (dA was
     * overwritten by the out==A run above). */
    upload_f32(dA, hA);
    float* dB2 = dev_alloc_bytes(n3 * sizeof(float));
    upload_f32(dB2, hB);
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB2, dT, dB2,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, stream) == 0, "cofb alias out==B rc");
    cudaStreamSynchronize(stream);
    download_f32(out_ali, dB2, n3);
    CHECK(bits_equal(out_ali, ref_out), "cofb alias out==B bitwise");

    cudaStreamDestroy(stream);
    cudaFree(dA); cudaFree(dB); cudaFree(dB2); cudaFree(dT); cudaFree(dOutRef);
}

/* Clean API error codes: -1 NULL required pointers, -2 partial overlap and -2 cross-size alias. */
static void error_code_case() {
    const int W = 64, Hh = 48;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, 1);
    cudaMalloc(&dWs, (size_t)ws);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);

    /* NULL required pointers -> -1. */
    CHECK(fdit_pore_graft_rgb_f32(nullptr, dA, nullptr, dOut, dWs, ws, W,Hh,&cfg, nullptr) == -1,
          "err: pore NULL orig -> -1");
    CHECK(fdit_pore_graft_rgb_f32(dO, nullptr, nullptr, dOut, dWs, ws, W,Hh,&cfg, nullptr) == -1,
          "err: pore NULL ai -> -1");
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, nullptr, nullptr, dWs, ws, W,Hh,&cfg, nullptr) == -1,
          "err: pore NULL out -> -1");
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, nullptr, dOut, nullptr, ws, W,Hh,&cfg, nullptr) == -1,
          "err: pore NULL workspace -> -1");
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, nullptr, dOut, dWs, ws, W, Hh, nullptr, nullptr) == -1,
          "err: pore NULL cfg -> -1");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(nullptr, dA, nullptr, dOut,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, nullptr) == -1,
          "err: cofb NULL A -> -1");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dO, dA, nullptr, nullptr,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, nullptr) == -1,
          "err: cofb NULL out -> -1");

    /* Partial overlap: d_out = d_orig + 1 float -> -2. */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, nullptr, dO + 1,
                                  dWs, ws, W,Hh,&cfg, nullptr) == -2,
          "err: pore partial overlap -> -2");
    /* Cross-size alias: protect == out (3ch vs 1ch race) -> -2. */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dOut,
                                  dOut,
                                  dWs, ws, W,Hh,&cfg, nullptr) == -2,
          "err: pore cross-size alias protect==out -> -2");
    /* Cofb partial overlap and cross-size alias. */
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dO, dA, nullptr,
                                      dO + 1,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0,
                                      nullptr) == -2,
          "err: cofb partial overlap -> -2");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dO, dA,
                                      dOut,
                                      dOut,
                                      W, Hh, 0.5f, 3.0f, 0.12f,
                                      0,
                                      nullptr) == -2,
          "err: cofb cross-size alias tmap==out -> -2");

    cudaFree(dO); cudaFree(dA); cudaFree(dOut); cudaFree(dWs);
}

/* ================================================================== */
/* CUDA Graph capture + NaN-poisoned replays.                          */
/* ================================================================== */

static void poison_f32(float* dst, const std::vector<float>& poison) {
    cudaMemcpy(dst, poison.data(), poison.size() * sizeof(float), cudaMemcpyHostToDevice);
}

/* Capture the SoL pore-graft pipeline into a CUDA Graph and replay it 5 times with the output
 * buffer NaN-poisoned before capture and before every replay; every replay must be bit-identical
 * to the eager run and fully finite. */
static void graph_pore_case(int gate) {
    const int W = 257, Hh = 65;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);
    std::vector<float> poison(n3, NAN);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, gate);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.sigma_pore = 4.5f; cfg.bandpass_gate = gate;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);

    /* Eager golden run. */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W,Hh,&cfg, stream) == 0, "graph eager rc");
    cudaStreamSynchronize(stream);
    std::vector<float> golden;
    download_f32(golden, dOut, n3);

    /* Capture. */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "graph begin");
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W,Hh,&cfg, stream) == 0, "graph capture rc");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "graph end");
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr,
          "graph instantiate");

    /* Poison before capture-replay start, then 5 NaN-poisoned replays. */
    poison_f32(dOut, poison);
    char tag[128];
    for (int rep = 0; rep < 5; ++rep) {
        poison_f32(dOut, poison);                      /* NaN-poison device output before replay */
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch");
        cudaStreamSynchronize(stream);
        std::vector<float> out_rep;
        download_f32(out_rep, dOut, n3);
        std::snprintf(tag, sizeof(tag), "graph gate=%d replay %d bitwise", gate, rep);
        CHECK(bits_equal(out_rep, golden), tag);
        std::snprintf(tag, sizeof(tag), "graph gate=%d replay %d finite", gate, rep);
        CHECK(scan_all_finite(out_rep.data(), out_rep.size()), tag);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
}

/* Capture + 5 NaN-poisoned replays for the SoL cofb mix. */
static void graph_cofb_case() {
    const int W = 129, Hh = 127;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hA(n3), hB(n3), hT((size_t)u);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hB, 0.0f, 1.0f);
    fill_lcg(hT, -0.2f, 1.2f);
    std::vector<float> poison(n3, NAN);

    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dB = dev_alloc_bytes(n3 * sizeof(float));
    float* dT = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    upload_f32(dA, hA); upload_f32(dB, hB); upload_f32(dT, hT);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);

    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dOut,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0, stream) == 0, "cofb graph eager rc");
    cudaStreamSynchronize(stream);
    std::vector<float> golden;
    download_f32(golden, dOut, n3);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "cofb graph begin");
    CHECK(fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dOut,
                                      W, Hh, 0.5f, 3.0f, 0.12f, 0,
                                      stream) == 0,
          "cofb graph capture rc");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "cofb graph end");
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr,
          "cofb graph instantiate");

    poison_f32(dOut, poison);
    for (int rep = 0; rep < 5; ++rep) {
        poison_f32(dOut, poison);                      /* NaN-poison device output before replay */
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "cofb graph launch");
        cudaStreamSynchronize(stream);
        std::vector<float> out_rep;
        download_f32(out_rep, dOut, n3);
        char tag[128];
        std::snprintf(tag, sizeof(tag), "cofb graph replay %d bitwise", rep);
        CHECK(bits_equal(out_rep, golden), tag);
        std::snprintf(tag, sizeof(tag), "cofb graph replay %d finite", rep);
        CHECK(scan_all_finite(out_rep.data(), out_rep.size()), tag);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(dA); cudaFree(dB); cudaFree(dT); cudaFree(dOut);
}

/* ================================================================== */
/* VRAM leak check: warm up once, then 3 repeated cycles must leave the */
/* free-memory delta at exactly 0.                                     */
/* ================================================================== */

static void leak_check() {
    const int W = 512, Hh = 384;
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, 1);
    cudaMalloc(&dWs, (size_t)ws);
    upload_f32(dO, hO); upload_f32(dA, hA); upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.bandpass_gate = 1;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    set_mode_env(0);

    /* Warm up once before asserting the delta (rule 4). */
    CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W,Hh,&cfg, stream) == 0, "leak warmup rc");
    cudaStreamSynchronize(stream);

    size_t free_before = 0, total_before = 0;
    CHECK(cudaMemGetInfo(&free_before, &total_before) == cudaSuccess, "leak memgetinfo before");
    for (int cycle = 0; cycle < 3; ++cycle) {         /* 3 repeated cycles */
        CHECK(fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W,Hh,&cfg, stream) == 0,
              "leak cycle rc");
        cudaStreamSynchronize(stream);
    }
    size_t free_after = 0, total_after = 0;
    CHECK(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess, "leak memgetinfo after");
    const long long delta = (long long)free_after - (long long)free_before;
    std::printf("  [leak] free delta over 3 cycles = %lld bytes\n", delta);
    CHECK(delta == 0, "leak: cudaMemGetInfo delta == 0 across 3 cycles");

    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); cudaFree(dP); cudaFree(dOut); cudaFree(dWs);
}

/* ================================================================== */
/* Interleaved ABBA 26MP benchmarks.                                   */
/* ================================================================== */

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size() / 2;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[n] : 0.5 * (v[n - 1] + v[n]);
}

static double time_pipeline(const float* dO, const float* dA, const float* dP, float* dOut,
                            void* dWs, int64_t ws, int W, int Hh, const FditPoreGraftConfig& cfg,
                            int mode, cudaStream_t stream) {
    set_mode_env(mode);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    fdit_pore_graft_rgb_f32(dO, dA, dP, dOut, dWs, ws, W,Hh,&cfg, stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return (double)ms;
}

static double time_cofb(const float* dA, const float* dB, const float* dT, float* dOut,
                        int W, int Hh, int lin, int mode, cudaStream_t stream) {
    set_mode_env(mode);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    fdit_cofb_oklch_mix_rgb_f32(dA, dB, dT, dOut,
                                W, Hh, 0.5f, 3.0f, 0.12f,
                                lin,
                                stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return (double)ms;
}

/* One interleaved ABBA block series for a pore-graft config at 26MP: SoL (0) vs prev-fast (2)
 * vs legacy (1), symmetric A B B A ordering per block with one warm-up per mode. */
static void bench_pore_config(int gate, bool use_prot) {
    const int W = 6240, Hh = 4160;                     /* 26 MP */
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hO(n3), hA(n3), hP((size_t)u);
    fill_lcg(hO, 0.0f, 1.0f);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hP, 0.0f, 1.3f);

    float* dO = dev_alloc_bytes(n3 * sizeof(float));
    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dP = use_prot ? dev_alloc_bytes((size_t)u * sizeof(float)) : nullptr;
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    void* dWs = nullptr;
    const int64_t ws = fdit_pore_graft_workspace_bytes(W, Hh, gate);
    if (ws > 0) cudaMalloc(&dWs, (size_t)ws);
    CHECK(dO && dA && dOut && dWs && (!use_prot || dP) && ws > 0, "bench alloc");
    if (!dO || !dA || !dOut || !dWs || (use_prot && !dP) || ws <= 0) {
        if (dO) cudaFree(dO);
        if (dA) cudaFree(dA);
        if (dP) cudaFree(dP);
        if (dOut) cudaFree(dOut);
        if (dWs) cudaFree(dWs);
        return;
    }
    upload_f32(dO, hO); upload_f32(dA, hA);
    if (use_prot) upload_f32(dP, hP);

    FditPoreGraftConfig cfg; fdit_pore_graft_default_config(&cfg);
    cfg.bandpass_gate = gate;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    /* Warm up once per mode (rule 4). */
    (void)time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 0, stream);
    (void)time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 2, stream);
    (void)time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 1, stream);

    std::vector<double> tsol, tprev, tleg;
    for (int block = 0; block < 3; ++block) {          /* interleaved ABBA: A B B A per pair */
        tsol.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 0, stream));
        tprev.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 2, stream));
        tprev.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 2, stream));
        tsol.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 0, stream));
        tleg.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 1, stream));
        tleg.push_back(time_pipeline(dO, dA, dP, dOut, dWs, ws, W, Hh, cfg, 1, stream));
    }

    const double med_sol = median_of(tsol);
    const double med_prev = median_of(tprev);
    const double med_leg = median_of(tleg);
    std::printf("  [bench gate=%d prot=%d] sol=%.3f ms prev=%.3f ms legacy=%.3f ms "
                "(prev/sol=%.3fx legacy/sol=%.3fx)\n",
                gate,
                use_prot ? 1 : 0,
                med_sol,
                med_prev,
                med_leg,
                med_prev / med_sol,
                med_leg / med_sol);
    CHECK(med_sol > 0.0 && med_prev > 0.0 && med_leg > 0.0,
          "bench: positive timings");
    CHECK(med_sol <= med_prev * 1.30,
          "bench: SoL not meaningfully slower than prev-fast");

    set_mode_env(0);
    cudaStreamDestroy(stream);
    cudaFree(dO); cudaFree(dA); if (dP) cudaFree(dP);
    cudaFree(dOut); cudaFree(dWs);
}

/* Interleaved ABBA cofb benchmark at 26MP: SoL vs legacy for sRGB and linear inputs. */
static void bench_cofb_config(int lin) {
    const int W = 6240, Hh = 4160;                     /* 26 MP */
    const int64_t u = (int64_t)W * Hh;
    const size_t n3 = (size_t)u * 3;
    std::vector<float> hA(n3), hB(n3), hT((size_t)u);
    fill_lcg(hA, 0.0f, 1.0f);
    fill_lcg(hB, 0.0f, 1.0f);
    fill_lcg(hT, -0.2f, 1.2f);

    float* dA = dev_alloc_bytes(n3 * sizeof(float));
    float* dB = dev_alloc_bytes(n3 * sizeof(float));
    float* dT = dev_alloc_bytes((size_t)u * sizeof(float));
    float* dOut = dev_alloc_bytes(n3 * sizeof(float));
    CHECK(dA && dB && dT && dOut,
          "cofb bench alloc");
    if (!dA || !dB || !dT || !dOut) {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dT) cudaFree(dT);
        if (dOut) cudaFree(dOut);
        return;
    }
    upload_f32(dA, hA); upload_f32(dB, hB); upload_f32(dT, hT);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    (void)time_cofb(dA,
                   dB,
                   dT,
                   dOut,
                   W,
                   Hh,
                   lin,
                   0,
                   stream);
    (void)time_cofb(dA,
                   dB,
                   dT,
                   dOut,
                   W,
                   Hh,
                   lin,
                   1,
                   stream);

    std::vector<double> tsol, tleg;
    for (int block = 0; block < 3; ++block) {          /* interleaved ABBA */
        tsol.push_back(time_cofb(dA,
                                dB,
                                dT,
                                dOut,
                                W,
                                Hh,
                                lin,
                                0,
                                stream));
        tleg.push_back(time_cofb(dA,
                                dB,
                                dT,
                                dOut,
                                W,
                                Hh,
                                lin,
                                1,
                                stream));
        tleg.push_back(time_cofb(dA,
                                dB,
                                dT,
                                dOut,
                                W,
                                Hh,
                                lin,
                                1,
                                stream));
        tsol.push_back(time_cofb(dA,
                                dB,
                                dT,
                                dOut,
                                W,
                                Hh,
                                lin,
                                0,
                                stream));
    }

    const double med_sol = median_of(tsol);
    const double med_leg = median_of(tleg);
    std::printf("  [bench cofb lin=%d] sol=%.3f ms legacy=%.3f ms (legacy/sol=%.3fx)\n",
                lin, med_sol, med_leg, med_leg / med_sol);
    CHECK(med_sol > 0.0 && med_leg > 0.0, "cofb bench: positive timings");
    CHECK(med_sol <= med_leg * 1.30,
          "cofb bench: SoL not meaningfully slower than legacy");

    set_mode_env(0);
    cudaStreamDestroy(stream);
    cudaFree(dA); cudaFree(dB); cudaFree(dT); cudaFree(dOut);
}

/* ================================================================== */
/* Main.                                                               */
/* ================================================================== */

int main() {
    std::printf("== test_pore_graft_sol: SoL parity / fp64 ref / lock / aliasing / graph / leak / ABBA ==\n");

    /* 1) Exhaustive parity sweep vs BOTH legacy paths across shapes, gates, lin, sigmas, prot. */
    const int shapes[][2] = { {1, 1}, {7, 5}, {33, 19}, {127, 129}, {257, 65}, {512, 384}, {1024, 768} };
    const float sigmas[] = { 0.6f, 1.8f, 4.5f, 8.0f };   /* R_sp = 2..24; sigma 8 -> R_sp = 24 */
    for (const auto& sh : shapes) {
        const int W = sh[0], Hh = sh[1];
        char tag[160];
        for (int gate = 0; gate <= 1; ++gate) {
            for (float sigma : sigmas) {
                for (int prot = 0; prot < 2; ++prot) {
                    for (int lin = 0; lin < 2; ++lin) {
                        std::snprintf(tag, sizeof(tag), "parity %dx%d gate=%d lin=%d sigma=%.1f prot=%d",
                                      W, Hh, gate, lin, sigma, prot);
                        parity_case(W, Hh, gate, lin, sigma, prot != 0, false, tag);
                    }
                }
            }
        }
        /* Non-finite input sanitization on the fused boundary radius too. */
        std::snprintf(tag, sizeof(tag), "nan-sanitize %dx%d gate=1 sigma=8.0", W, Hh);
        parity_case(W, Hh, 1, 0, 8.0f, true, true, tag);
        std::snprintf(tag, sizeof(tag), "nan-sanitize %dx%d gate=0 sigma=1.8", W, Hh);
        parity_case(W, Hh, 0, 0, 1.8f, true, true, tag);
    }

    /* 2) Independent CPU FP64 references on tiny/odd shapes + cofb parity vs LEGACY=1. */
    const int ref_shapes[][2] = { {17, 13}, {33, 19} };
    for (const auto& sh : ref_shapes) {
        const int W = sh[0], Hh = sh[1];
        char tag[160];
        std::snprintf(tag, sizeof(tag), "fp64ref pore %dx%d gate=1 lin=0 sigma=1.8 prot", W, Hh);
        fp64_pore_case(W, Hh, 1, 0, 1.8f, true, tag);
        std::snprintf(tag, sizeof(tag), "fp64ref pore %dx%d gate=0 lin=1 sigma=8.0 noprot", W, Hh);
        fp64_pore_case(W, Hh, 0, 1, 8.0f, false, tag);
        std::snprintf(tag, sizeof(tag), "fp64ref pore %dx%d gate=1 lin=1 sigma=4.5 prot", W, Hh);
        fp64_pore_case(W, Hh, 1, 1, 4.5f, true, tag);
        std::snprintf(tag, sizeof(tag), "fp64ref cofb %dx%d lin=0 tmap", W, Hh);
        fp64_cofb_case(W, Hh, 0, 0.5f, 3.0f, 0.12f, true, tag);
        std::snprintf(tag, sizeof(tag), "fp64ref cofb %dx%d lin=1 scalar", W, Hh);
        fp64_cofb_case(W, Hh, 1, 0.37f, 6.0f, 0.3f, false, tag);
    }

    /* 3) Bitwise protect lock + exact full aliasing + API error codes. */
    protect_lock_case();
    aliasing_case(33, 19);
    aliasing_case(257, 65);
    cofb_aliasing_case();
    error_code_case();

    /* 4) CUDA Graph capture + 5 NaN-poisoned replays. */
    graph_pore_case(1);
    graph_pore_case(0);
    graph_cofb_case();

    /* 5) VRAM leak check (warm-up + 3 cycles, delta == 0). */
    leak_check();

    /* 6) Interleaved ABBA 26MP benchmarks: SoL vs prev-fast vs legacy. */
    bench_pore_config(1,
                     true);      /* gate=1 prot   */
    bench_pore_config(1,
                     false);     /* gate=1 noprot */
    bench_pore_config(0,
                     true);      /* gate=0 prot   */
    bench_cofb_config(0);            /* cofb sRGB     */
    bench_cofb_config(1);            /* cofb linear   */

    std::printf("== test_pore_graft_sol done: %d passed, %d failed ==\n", g_pass,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
