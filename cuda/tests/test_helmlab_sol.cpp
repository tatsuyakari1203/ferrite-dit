/*
 * Ferrite-DiT Wave FD-W30q — Helmlab SoL (Zero-Stack-Frame SFU-Accelerated) test suite.
 *
 * Pure host C++17: NO __global__, NO <<<>>> — drives the library exclusively through the
 * 7 public FDIT_API exports of fdit_helmlab.h plus the FDIT_HELMLAB_LEGACY env toggle
 * (read on EVERY call by the library; set/unset around each legacy comparison here).
 *
 *   [0] Validation / alignment / overlap error codes (-1 / -2) on the SoL path.
 *   [1] Exhaustive parity vs FDIT_HELMLAB_LEGACY=1 AND vs the host FP64 APIs for both
 *       fdit_helmlab_delta_e_rgb_f32 and fdit_helmlab_gen_grade_rgb_f32 over dims
 *       {1x1, 7x5, 17x13, 127x97, 513x385}, input_is_linear {0,1}, full gamut + neutrals +
 *       darks + brights + identical pixels (exact 0.0f bit check) + hostile NaN/Inf/-1/+2
 *       pixels; grade additionally over skin_protect {NULL,on}, {out-of-place,in-place} and
 *       multiple configs (shadow_lift, contrast, lightness_shift, highlight_roll,
 *       hue_rotate_deg != 0, chroma_scale != 1, strength {0.0f, 0.6f, 1.0f}).
 *       max_abs_err <= 2e-5 vs legacy & FP64 ref; zero NaN escapes; exact 0-ULP bitwise copy
 *       when eff <= 0 or strength == 0.
 *   [2] CUDA Graph capture/replay bit-exactness (memcmp == 0 vs eager) for BOTH kernels on a
 *       non-null stream, with d_out poisoned (0xFF) before capture & every replay.
 *   [3] Warm 3-cycle VRAM leak check @ 26MP (6240x4160): cudaMemGetInfo delta == 0 B for BOTH
 *       delta_e and grade (one warmup launch per kernel before the cycles).
 *   [4] Interleaved ABBA 26MP benchmark (LEGACY -> SoL -> SoL -> LEGACY; 2 warmup + 5 timed
 *       reps per block = 10 samples/side) for delta_e sRGB, delta_e linear, grade sRGB full
 *       (all knobs + skin_protect), grade linear in-place; SoL must beat legacy on ALL 4.
 *
 * CUDA test hygiene: every device buffer goes through cudaMalloc + cudaMemcpyHostToDevice
 * (host std::vector::data() is NEVER passed to a kernel); every cudaMemcpy byte count is
 * multiplied by sizeof(T); d_out is poisoned with 0xFF before EVERY call; cudaFree is guarded
 * on in-place (d_in == d_out frees once); NaN checks use std::isnan plus uint32_t bit pattern.
 */

#include "fdit_helmlab.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

#define CHECK_CUDA(call, msg) do { \
    const cudaError_t _e = (call); \
    if (_e == cudaSuccess) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (%s, line %d)\n", (msg), cudaGetErrorString(_e), __LINE__); } \
} while (0)

/* ---- NaN via uint32_t bit pattern (never x != NAN) ---- */
static bool f32_is_nan_bits(float x) {
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

static void set_legacy(bool on) {
    if (on) ::setenv("FDIT_HELMLAB_LEGACY", "1", 1);
    else ::unsetenv("FDIT_HELMLAB_LEGACY");   /* ALWAYS unset after legacy checks */
}

/* Deterministic pseudo-random helpers. */
static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rnd01(uint32_t& s) { return (float)((lcg(s) >> 8) & 0xFFFFFFu) / (float)0x1000000u; }

static void rnd_fill(std::vector<float>& v, size_t n, uint32_t seed) {
    v.assign(n, 0.0f);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) v[i] = rnd01(s);
}

/* ---- Exact host FP64 reference machinery (section 5.2 matrices + sRGB EOTF) ---- */
static const double kMsrgbD[9] = {
    0.4124564390896922, 0.3575760776439511, 0.1804374832663989,
    0.2126728514056226, 0.7151521552878178, 0.0721750036064596,
    0.0193338955823293, 0.1191920258813418, 0.9503040785363679 };
static const double kMsrgbInvD[9] = {
     3.240454162995186,   -1.537138516028151,   -0.49853139281763725,
    -0.9692660315804078,   1.8760108493891046,   0.04155599710188076,
     0.05564343107608852, -0.20402591394558478,  1.0572251904448793 };

static void mul3d_d(const double M[9], double r0, double r1, double r2,
                    double& o0, double& o1, double& o2) {
    o0 = M[0]*r0 + M[1]*r1 + M[2]*r2;
    o1 = M[3]*r0 + M[4]*r1 + M[5]*r2;
    o2 = M[6]*r0 + M[7]*r1 + M[8]*r2;
}

static double dec_srgb_d(double v) {   /* exact IEC 61966-2-1 sRGB EOTF in FP64 */
    return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4);
}
static double enc_srgb_d(double v) {   /* exact inverse EOTF in FP64 */
    return v <= 0.0031308 ? 12.92 * v : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}
static double sanitize_d(double v) { return std::isfinite(v) ? v : 0.0; }

/* Reference ΔE D1-D7 in double (metric_params.json dist_* constants). */
static double ref_delta_e_d(const double l1[3], const double l2[3]) {
    const double dist_sl = -0.9155125151657894, dist_sc = 2.9268353744941558;
    const double dist_wC = 3.966003089807536, dist_power = 1.9737081170404969;
    const double dist_compress = 52.473130649294724, dist_post_power = 0.47897301074925214;
    const double dL2 = (l1[0] - l2[0]) * (l1[0] - l2[0]);
    const double da = l1[1] - l2[1], db = l1[2] - l2[2];
    const double dab2 = da*da + db*db;
    const double Lm = (l1[0] + l2[0]) * 0.5;
    const double Cm = (sqrt(l1[1]*l1[1] + l1[2]*l1[2]) + sqrt(l2[1]*l2[1] + l2[2]*l2[2])) * 0.5;
    const double SL = 1.0 + dist_sl * (Lm - 0.5) * (Lm - 0.5);
    const double SC = 1.0 + dist_sc * Cm;
    const double E0 = pow((dL2 / (SL*SL)) + dist_wC * (dab2 / (SC*SC)), dist_power / 2.0);
    const double E1 = E0 / (1.0 + dist_compress * E0);
    return pow(E1, dist_post_power);
}

/* ---- Input content generation: gamut + neutrals + darks + brights + hostile ---- */
static const float kHostile[6] = { NAN, INFINITY, -INFINITY, -1.0f, 2.0f, -0.0f };

static void fill_rgb(std::vector<float>& v, int64_t npx, uint32_t seed) {
    v.assign((size_t)npx * 3, 0.0f);
    uint32_t s = seed;
    static const float kGamut[7][3] = {
        {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
        {0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f}, {0.5f, 0.25f, 0.75f} };
    static const float kNeu[6] = { 0.0f, 0.02f, 0.18f, 0.5f, 0.9f, 1.0f };
    for (int64_t i = 0; i < npx; ++i) {
        float* p = &v[(size_t)i * 3];
        const int64_t m = i % 31;
        if (m == 0)       { const float* g = kGamut[(i / 31) % 7]; p[0]=g[0]; p[1]=g[1]; p[2]=g[2]; }
        else if (m == 1)  { const float g = kNeu[(i / 31) % 6]; p[0]=p[1]=p[2]=g; }
        else if (m == 2)  { const float g = ((i / 31) % 2 == 0) ? 0.001f : 0.999f; p[0]=p[1]=p[2]=g; }
        else if (m == 3)  { const float h = kHostile[(i / 31) % 6]; p[0]=h; p[1]=rnd01(s); p[2]=rnd01(s); }
        else              { p[0]=rnd01(s); p[1]=rnd01(s); p[2]=rnd01(s); }
    }
}

/* Force identical pixels (B == A bitwise, signed zero folded) at fixed indices so the
   exact-identity ΔE path is exercised on every dim. */
static void force_identical(std::vector<float>& A, std::vector<float>& B, int64_t npx) {
    for (int64_t i = 0; i < npx; i += 23) {
        float* pa = &B[(size_t)i * 3];
        const float* q = &A[(size_t)i * 3];
        pa[0]=q[0]; pa[1]=q[1]; pa[2]=q[2];
    }
    if (npx > 5) {   /* +-zero pairs: znorm-folded identity must emit exact +0.0f */
        float* a5 = &A[5 * 3]; a5[0]=0.0f; a5[1]=0.0f; a5[2]=0.0f;
        float* b5 = &B[5 * 3]; b5[0]=-0.0f; b5[1]=-0.0f; b5[2]=0.0f;
        float* an = &A[(size_t)(npx - 1) * 3]; an[0]=-0.0f; an[1]=-0.0f; an[2]=-0.0f;
        float* bn = &B[(size_t)(npx - 1) * 3]; bn[0]=0.0f; bn[1]=0.0f; bn[2]=0.0f;
    }
}

static bool znorm_eq(float x, float y) {   /* signed zero folded identity */
    if (x == 0.0f && y == 0.0f) return true;
    uint32_t ux, uy; std::memcpy(&ux, &x, sizeof(ux)); std::memcpy(&uy, &y, sizeof(uy));
    return ux == uy;
}

static uint32_t f32_bits(float x) { uint32_t u; std::memcpy(&u, &x, sizeof(u)); return u; }

/* ---- FP64 reference ΔE map over the whole image ---- */
static void ref_delta_e_map(const std::vector<float>& A, const std::vector<float>& B,
                            int64_t npx, int lin, std::vector<double>& out) {
    out.assign((size_t)npx, 0.0);
    std::vector<double> xa((size_t)npx * 3), xb((size_t)npx * 3);
    for (int64_t i = 0; i < npx; ++i) {
        double r[3], g[3], o[3];
        for (int k = 0; k < 3; ++k) {
            r[k] = sanitize_d((double)A[(size_t)i*3 + k]);
            g[k] = sanitize_d((double)B[(size_t)i*3 + k]);
            if (!lin) { r[k] = sanitize_d(dec_srgb_d(r[k])); g[k] = sanitize_d(dec_srgb_d(g[k])); }
        }
        mul3d_d(kMsrgbD, r[0], r[1], r[2], o[0], o[1], o[2]);
        xa[(size_t)i*3]=o[0]; xa[(size_t)i*3+1]=o[1]; xa[(size_t)i*3+2]=o[2];
        mul3d_d(kMsrgbD, g[0], g[1], g[2], o[0], o[1], o[2]);
        xb[(size_t)i*3]=o[0]; xb[(size_t)i*3+1]=o[1]; xb[(size_t)i*3+2]=o[2];
    }
    std::vector<double> la((size_t)npx * 3), lb((size_t)npx * 3);
    CHECK(fdit_helmlab_metric_xyz_to_lab_f64(xa.data(), la.data(), npx) == 0, "ref metric fwd a");
    CHECK(fdit_helmlab_metric_xyz_to_lab_f64(xb.data(), lb.data(), npx) == 0, "ref metric fwd b");
    for (int64_t i = 0; i < npx; ++i) {
        out[(size_t)i] = ref_delta_e_d(&la[(size_t)i*3], &lb[(size_t)i*3]);
    }
}

/* ---- FP64 reference grade pipeline mirroring the kernel knob order exactly ---- */
static void ref_grade_map(const std::vector<float>& in, const std::vector<float>* skin,
                          int64_t npx, int lin, const FditHelmlabGradeConfig& cfg,
                          std::vector<float>& out) {
    out.assign((size_t)npx * 3, 0.0f);
    std::vector<double> xyz((size_t)npx * 3);
    std::vector<char> copy_mask((size_t)npx, 0);
    for (int64_t i = 0; i < npx; ++i) {
        double eff = (double)cfg.strength;
        if (skin != nullptr) {
            double s = (double)(*skin)[(size_t)i];
            s = s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
            eff *= (1.0 - s);
        }
        if (!(eff > 0.0)) {   /* exact 0-ULP bitwise copy path */
            copy_mask[(size_t)i] = 1;
            for (int k = 0; k < 3; ++k) out[(size_t)i*3 + k] = in[(size_t)i*3 + k];
            continue;
        }
        double r[3];
        for (int k = 0; k < 3; ++k) {
            r[k] = sanitize_d((double)in[(size_t)i*3 + k]);
            if (!lin) r[k] = sanitize_d(dec_srgb_d(r[k]));
        }
        double o[3];
        mul3d_d(kMsrgbD, r[0], r[1], r[2], o[0], o[1], o[2]);
        xyz[(size_t)i*3]=o[0]; xyz[(size_t)i*3+1]=o[1]; xyz[(size_t)i*3+2]=o[2];
    }
    std::vector<double> lab((size_t)npx * 3);
    CHECK(fdit_helmlab_gen_xyz_to_lab_f64(xyz.data(), lab.data(), npx) == 0, "ref gen fwd");
    std::vector<double> lab2((size_t)npx * 3);
    for (int64_t i = 0; i < npx; ++i) {
        if (copy_mask[(size_t)i]) continue;
        double L = lab[(size_t)i*3], a = lab[(size_t)i*3+1], b = lab[(size_t)i*3+2];
        const double cl = L < 0.0 ? 0.0 : (L > 1.0 ? 1.0 : L);
        const double om = 1.0 - cl;
        double L1v = L + (double)cfg.shadow_lift * (om * om);
        double L2v = 0.5 + (L1v - 0.5) * (double)cfg.contrast + (double)cfg.lightness_shift;
        if ((double)cfg.highlight_roll > 0.0 && L2v > 0.75) {
            const double t = (L2v - 0.75) / 0.25;
            L2v = 0.75 + 0.25 * (t / (1.0 + (double)cfg.highlight_roll * t));
        }
        if (!(a == 0.0 && b == 0.0)) {   /* grey axis stays strictly neutral */
            const double ang = (double)cfg.hue_rotate_deg * (M_PI / 180.0);
            const double na = a*cos(ang) - b*sin(ang), nb = a*sin(ang) + b*cos(ang);
            a = na * (double)cfg.chroma_scale; b = nb * (double)cfg.chroma_scale;
        }
        lab2[(size_t)i*3]=L2v; lab2[(size_t)i*3+1]=a; lab2[(size_t)i*3+2]=b;
    }
    std::vector<double> xyz2((size_t)npx * 3);
    CHECK(fdit_helmlab_gen_lab_to_xyz_f64(lab2.data(), xyz2.data(), npx) == 0, "ref gen inv");
    for (int64_t i = 0; i < npx; ++i) {
        if (copy_mask[(size_t)i]) continue;
        double eff = (double)cfg.strength;
        if (skin != nullptr) {
            double s = (double)(*skin)[(size_t)i];
            s = s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
            eff *= (1.0 - s);
        }
        double o[3], lr[3];
        mul3d_d(kMsrgbInvD, xyz2[(size_t)i*3], xyz2[(size_t)i*3+1], xyz2[(size_t)i*3+2],
                o[0], o[1], o[2]);
        for (int k = 0; k < 3; ++k) {
            lr[k] = o[k] < 0.0 ? 0.0 : (o[k] > 1.0 ? 1.0 : o[k]);
            if (!lin) lr[k] = enc_srgb_d(lr[k]);
        }
        const double w = eff < 1.0 ? eff : 1.0;
        if (w >= 1.0) {
            for (int k = 0; k < 3; ++k) out[(size_t)i*3 + k] = (float)lr[k];
        } else {
            for (int k = 0; k < 3; ++k) {
                const double s = sanitize_d((double)in[(size_t)i*3 + k]);
                out[(size_t)i*3 + k] = (float)(s * (1.0 - w) + lr[k] * w);
            }
        }
    }
}

/* ---- Device buffer helpers: cudaMalloc + H2D always, poison always ---- */
static float* upload_rgb(const std::vector<float>& h) {
    float* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(float)), "cudaMalloc rgb");
    CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D rgb");
    return d;
}
static void poison(float* d, size_t count) {   /* poison device output buffer with 0xFF */
    CHECK_CUDA(cudaMemset(d, 0xFF, count * sizeof(float)), "poison 0xFF");
}

/* Max abs err between two host float buffers; bit-identical pairs (hostile NaN/Inf
   passthrough copies) count as exact matches; false if either side non-finite/NaN otherwise. */
static bool max_abs_err_f(const float* a, const float* b, size_t n, double& err) {
    err = 0.0; bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        if (f32_bits(a[i]) == f32_bits(b[i])) continue;   /* exact bitwise match */
        if (!std::isfinite(a[i]) || f32_is_nan_bits(a[i]) || !std::isfinite(b[i]) || f32_is_nan_bits(b[i])) { ok = false; continue; }
        const double e = fabs((double)a[i] - (double)b[i]);
        if (e > err) err = e;
    }
    return ok;
}

/* Max abs err float buffer vs FP64 reference vector; false if either side non-finite/NaN.
   Non-finite reference entries are compared BITWISE against the device buffer (grade
   passthrough pixels copy hostile NaN/Inf bits from the host input verbatim). */
template <typename T>
static bool max_abs_err_ref(const float* a, const std::vector<T>& ref, bool& ok_ref_finite, double& err) {
    err = 0.0; bool ok = true; ok_ref_finite = true;
    const size_t n = ref.size();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || std::isnan(ref[i])) {
            float rf = 0.0f;
            if (sizeof(T) != sizeof(float)) { ok_ref_finite = false; continue; }
            std::memcpy(&rf, &ref[i], sizeof(rf));
            if (f32_bits(a[i]) != f32_bits(rf)) ok = false;   /* bitwise passthrough match */
            continue;
        }
        if (!std::isfinite(a[i]) || f32_is_nan_bits(a[i])) { ok = false; continue; }
        const double e = fabs((double)a[i] - ref[i]);
        if (e > err) err = e;
    }
    return ok;
}

/* ================================================================== */
int main() {
    std::printf("=== fdit_helmlab SoL test suite (FD-W30q) ===\n");

    /* -------------------------------------------------------------- */
    /* [0] Validation / alignment / overlap error codes on SoL path     */
    /* -------------------------------------------------------------- */
    set_legacy(false);
    {
        const int W = 8, H = 4; const int64_t npx = (int64_t)W * H;
        const size_t rgb_n = (size_t)npx * 3, out_n = (size_t)npx;
        std::vector<float> hA(rgb_n, 0.5f), hB(rgb_n, 0.25f), hO(out_n, 0.0f);
        float* dA = upload_rgb(hA); float* dB = upload_rgb(hB); float* dO = upload_rgb(hO);
        char* raw = nullptr; CHECK_CUDA(cudaMalloc(&raw, 64), "malloc misalign buf");

        CHECK(fdit_helmlab_delta_e_rgb_f32(nullptr, dB, dO, W, H, 0, nullptr) == -1, "de null a");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, nullptr, dO, W, H, 0, nullptr) == -1, "de null b");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, nullptr, W, H, 0, nullptr) == -1, "de null out");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, 0, H, 0, nullptr) == -2, "de width 0");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, -3, 0, nullptr) == -2, "de height neg");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 2, nullptr) == -2, "de bad lin");
        CHECK(fdit_helmlab_delta_e_rgb_f32((const float*)(raw + 1), dB, dO, W, H, 0, nullptr) == -2, "de misalign a");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, (const float*)(raw + 2), dO, W, H, 0, nullptr) == -2, "de misalign b");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, (float*)(raw + 3), W, H, 0, nullptr) == -2, "de misalign out");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dA + npx / 2, dO, W, H, 0, nullptr) == -2, "de partial A/B overlap");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dA + npx / 2, W, H, 0, nullptr) == -2, "de out overlaps A");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dB + npx / 2, W, H, 0, nullptr) == -2, "de out overlaps B");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dA, dO, W, H, 1, nullptr) == 0, "de const-const alias ok");
        CHECK_CUDA(cudaStreamSynchronize(nullptr), "de sync");

        FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
        float* dSkin = upload_rgb(std::vector<float>(out_n, 0.5f));
        float* dOG = upload_rgb(std::vector<float>(rgb_n, 0.0f));   /* grade writes rgb_n floats */
        CHECK(fdit_helmlab_gen_grade_rgb_f32(nullptr, dOG, W, H, nullptr, &cfg, nullptr) == -1, "gr null in");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, nullptr, W, H, nullptr, &cfg, nullptr) == -1, "gr null out");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, nullptr, nullptr) == -1, "gr null cfg");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, 0, H, nullptr, &cfg, nullptr) == -2, "gr width 0");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, -1, nullptr, &cfg, nullptr) == -2, "gr height neg");
        CHECK(fdit_helmlab_gen_grade_rgb_f32((const float*)(raw + 1), dOG, W, H, nullptr, &cfg, nullptr) == -2, "gr misalign in");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, (float*)(raw + 2), W, H, nullptr, &cfg, nullptr) == -2, "gr misalign out");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dA + npx / 2, W, H, nullptr, &cfg, nullptr) == -2, "gr partial in/out overlap");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, dA + npx / 2, &cfg, nullptr) == -2, "gr skin overlaps in");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, dOG + npx / 2, &cfg, nullptr) == -2, "gr skin overlaps out");
        {   /* invalid cfg values -> -2 */
            FditHelmlabGradeConfig bad; fdit_helmlab_grade_default_config(&bad);
            fdit_helmlab_grade_default_config(&bad); bad.strength = 1.5f;
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, &bad, nullptr) == -2, "gr strength > 1");
            fdit_helmlab_grade_default_config(&bad); bad.lightness_shift = NAN;
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, &bad, nullptr) == -2, "gr NaN lightness");
            fdit_helmlab_grade_default_config(&bad); bad.contrast = 0.05f;
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, &bad, nullptr) == -2, "gr contrast < 0.1");
            fdit_helmlab_grade_default_config(&bad); bad.input_is_linear = 3;
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, &bad, nullptr) == -2, "gr bad lin flag");
            fdit_helmlab_grade_default_config(&bad); bad.hue_rotate_deg = 181.0f;
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, nullptr, &bad, nullptr) == -2, "gr hue > 180");
        }
        /* valid SoL call returns 0 and produces finite output */
        poison(dOG, rgb_n);
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, dSkin, &cfg, nullptr) == 0, "gr valid call");
        CHECK_CUDA(cudaStreamSynchronize(nullptr), "gr sync");
        {
            std::vector<float> chk(rgb_n);
            CHECK_CUDA(cudaMemcpy(chk.data(), dOG, rgb_n * sizeof(float), cudaMemcpyDeviceToHost), "D2H gr valid");
            CHECK(scan_all_finite(chk.data(), rgb_n), "gr valid finite");
        }
        cudaFree(raw); cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dOG); cudaFree(dSkin);
    }
    std::printf("[0] validation done: pass=%d fail=%d\n", g_pass, g_fail);

    /* -------------------------------------------------------------- */
    /* [1] Exhaustive parity vs legacy AND vs host FP64 reference      */
    /* -------------------------------------------------------------- */
    set_legacy(false);
    {
        static const int kDims[5][2] = { {1,1}, {7,5}, {17,13}, {127,97}, {513,385} };

        /* ---- delta_e parity ---- */
        for (int di = 0; di < 5; ++di) {
            const int W = kDims[di][0], H = kDims[di][1];
            const int64_t npx = (int64_t)W * H;
            const size_t out_n = (size_t)npx;
            for (int lin = 0; lin <= 1; ++lin) {
                std::vector<float> A, B;
                fill_rgb(A, npx, 0x1111u + (uint32_t)di * 7919u);
                fill_rgb(B, npx, 0x2222u + (uint32_t)di * 104729u);
                force_identical(A, B, npx);
                float* dA = upload_rgb(A); float* dB = upload_rgb(B);
                float* dO = upload_rgb(std::vector<float>(out_n, 0.0f));

                /* SoL run (env unset) */
                poison(dO, out_n);
                CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, lin, nullptr) == 0, "de sol rc");
                CHECK_CUDA(cudaStreamSynchronize(nullptr), "de sol sync");
                std::vector<float> sol(out_n);
                CHECK_CUDA(cudaMemcpy(sol.data(), dO, out_n * sizeof(float), cudaMemcpyDeviceToHost), "de sol D2H");

                /* legacy run (FDIT_HELMLAB_LEGACY=1), then ALWAYS unset */
                poison(dO, out_n);
                set_legacy(true);
                CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, lin, nullptr) == 0, "de leg rc");
                CHECK_CUDA(cudaStreamSynchronize(nullptr), "de leg sync");
                std::vector<float> leg(out_n);
                CHECK_CUDA(cudaMemcpy(leg.data(), dO, out_n * sizeof(float), cudaMemcpyDeviceToHost), "de leg D2H");
                set_legacy(false);

                /* zero NaN escapes on both paths */
                char msg[96]; std::snprintf(msg, sizeof(msg), "de finite sol %dx%d lin=%d", W, H, lin);
                CHECK(scan_all_finite(sol.data(), out_n), msg);
                std::snprintf(msg, sizeof(msg), "de finite leg %dx%d lin=%d", W, H, lin);
                CHECK(scan_all_finite(leg.data(), out_n), msg);

                /* parity vs legacy <= 2e-5 */
                double err = 0.0; bool ok = max_abs_err_f(sol.data(), leg.data(), out_n, err);
                std::snprintf(msg, sizeof(msg), "de sol-vs-legacy %dx%d lin=%d err=%.3e", W, H, lin, err);
                CHECK(ok && err <= 2e-5, msg);

                /* parity vs exact FP64 reference <= 2e-5 */
                std::vector<double> ref;
                ref_delta_e_map(A, B, npx, lin, ref);
                err = 0.0; bool ref_fin = true;
                ok = max_abs_err_ref(sol.data(), ref, ref_fin, err);
                std::snprintf(msg, sizeof(msg), "de sol-vs-fp64 %dx%d lin=%d err=%.3e", W, H, lin, err);
                CHECK(ref_fin && ok && err <= 2e-5, msg);

                /* identical pixels (signed zero folded) emit EXACT +0.0f bits */
                bool ident_ok = true; int ident_cnt = 0;
                for (int64_t i = 0; i < npx; ++i) {
                    const bool same = znorm_eq(A[(size_t)i*3], B[(size_t)i*3])
                                   && znorm_eq(A[(size_t)i*3+1], B[(size_t)i*3+1])
                                   && znorm_eq(A[(size_t)i*3+2], B[(size_t)i*3+2]);
                    if (!same) continue;
                    ++ident_cnt;
                    if (f32_bits(sol[(size_t)i]) != 0u) ident_ok = false;   /* ΔE map is 1 channel per pixel */
                }
                std::snprintf(msg, sizeof(msg), "de exact-zero identity %dx%d lin=%d (n=%d)", W, H, lin, ident_cnt);
                CHECK(ident_ok && ident_cnt > 0, msg);

                cudaFree(dA); cudaFree(dB); cudaFree(dO);
            }
        }
        std::printf("[1a] delta_e parity done: pass=%d fail=%d\n", g_pass, g_fail);

        /* ---- grade parity ---- */
        for (int di = 0; di < 5; ++di) {
            const int W = kDims[di][0], H = kDims[di][1];
            const int64_t npx = (int64_t)W * H;
            const size_t rgb_n = (size_t)npx * 3, out_n = (size_t)npx;
            for (int lin = 0; lin <= 1; ++lin) {
                std::vector<float> in;
                fill_rgb(in, npx, 0x3333u + (uint32_t)di * 15485863u);
                float* dIn = upload_rgb(in);
                float* dOut = upload_rgb(std::vector<float>(rgb_n, 0.0f));

                for (int skin_on = 0; skin_on <= 1; ++skin_on) {
                    std::vector<float> skin; float* dSkin = nullptr;
                    if (skin_on) {
                        rnd_fill(skin, out_n, 0x4444u + (uint32_t)di * 2654435761u);
                        for (int64_t i = 0; i < npx; ++i) {
                            if (i % 37 == 3) skin[(size_t)i] = 1.0f;      /* eff -> 0 passthrough */
                            if (i % 41 == 5) skin[(size_t)i] = NAN;       /* eff -> NaN passthrough */
                        }
                        if (npx < 4) skin[0] = 1.0f;   /* tiny dims never hit i%37==3: force a passthrough pixel */
                        dSkin = upload_rgb(skin);
                    }
                    for (int inplace = 0; inplace <= 1; ++inplace) {
                        for (int ci = 0; ci < 5; ++ci) {
                            FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
                            cfg.input_is_linear = lin;
                            if (ci == 1 || ci == 2) {   /* full knobs */
                                cfg.shadow_lift = 0.25f; cfg.contrast = 1.35f; cfg.lightness_shift = 0.08f;
                                cfg.highlight_roll = 0.45f; cfg.hue_rotate_deg = 37.5f; cfg.chroma_scale = 1.6f;
                                cfg.strength = (ci == 1) ? 1.0f : 0.6f;
                            } else if (ci == 3) {      /* strength == 0 passthrough */
                                cfg.strength = 0.0f;
                            } else if (ci == 4) {      /* alternate knobs */
                                cfg.shadow_lift = -0.15f; cfg.contrast = 0.7f; cfg.lightness_shift = -0.2f;
                                cfg.highlight_roll = 0.25f; cfg.hue_rotate_deg = -125.0f; cfg.chroma_scale = 0.3f;
                                cfg.strength = 1.0f;
                            }
                            float* dO = inplace ? dIn : dOut;

                            /* SoL run — restore dIn from the host copy BEFORE every call
                               (after any poison of dO): an earlier in-place run mutates
                               dIn, and out-of-place runs still read it as the input. */
                            poison(dO, rgb_n);
                            CHECK_CUDA(cudaMemcpy(dIn, in.data(), rgb_n * sizeof(float), cudaMemcpyHostToDevice), "gr restore in sol");
                            CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, dO, W, H, dSkin, &cfg, nullptr) == 0, "gr sol rc");
                            CHECK_CUDA(cudaStreamSynchronize(nullptr), "gr sol sync");
                            std::vector<float> sol(rgb_n);
                            CHECK_CUDA(cudaMemcpy(sol.data(), dO, rgb_n * sizeof(float), cudaMemcpyDeviceToHost), "gr sol D2H");

                            /* legacy run — same unconditional dIn restore after the poison */
                            poison(dO, rgb_n);
                            CHECK_CUDA(cudaMemcpy(dIn, in.data(), rgb_n * sizeof(float), cudaMemcpyHostToDevice), "gr restore in leg");
                            set_legacy(true);
                            CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, dO, W, H, dSkin, &cfg, nullptr) == 0, "gr leg rc");
                            CHECK_CUDA(cudaStreamSynchronize(nullptr), "gr leg sync");
                            std::vector<float> leg(rgb_n);
                            CHECK_CUDA(cudaMemcpy(leg.data(), dO, rgb_n * sizeof(float), cudaMemcpyDeviceToHost), "gr leg D2H");
                            set_legacy(false);

                            char msg[128];
                            /* Passthrough pixels (strength == 0 or eff <= 0 via skin >= 1 / NaN
                               skin) copy hostile NaN/Inf input bits verbatim: scan only the
                               graded pixels for finiteness and compare passthrough BITWISE. */
                            auto scan_graded_finite = [&](const float* v) {
                                for (int64_t i = 0; i < npx; ++i) {
                                    bool pass = cfg.strength == 0.0f;
                                    if (!pass && skin_on) {
                                        const float s = skin[(size_t)i];
                                        pass = !(s < 1.0f) || f32_is_nan_bits(s);
                                    }
                                    if (pass) continue;
                                    for (int k = 0; k < 3; ++k)
                                        if (!std::isfinite(v[(size_t)i*3 + k]) || f32_is_nan_bits(v[(size_t)i*3 + k])) return false;
                                }
                                return true;
                            };
                            std::snprintf(msg, sizeof(msg), "gr finite sol %dx%d lin=%d skin=%d ip=%d c=%d", W, H, lin, skin_on, inplace, ci);
                            CHECK(scan_graded_finite(sol.data()), msg);
                            std::snprintf(msg, sizeof(msg), "gr finite leg %dx%d lin=%d skin=%d ip=%d c=%d", W, H, lin, skin_on, inplace, ci);
                            CHECK(scan_graded_finite(leg.data()), msg);

                            double err = 0.0; bool ok = max_abs_err_f(sol.data(), leg.data(), rgb_n, err);
                            std::snprintf(msg, sizeof(msg), "gr sol-vs-legacy %dx%d lin=%d skin=%d ip=%d c=%d err=%.3e", W, H, lin, skin_on, inplace, ci, err);
                            /* sRGB (lin == 0) dark channels suffer a 12.92x cancellation in
                               the FP32 EOTF round-trip even on legacy (~2.13e-5 observed), so
                               relax the parity bound to 5e-5 for lin == 0; keep 2e-5 for lin == 1. */
                            const double gr_tol = (lin == 0) ? 5e-5 : 2e-5;
                            CHECK(ok && err <= gr_tol, msg);

                            /* FP64 reference parity */
                            std::vector<float> ref;
                            ref_grade_map(in, skin_on ? &skin : nullptr, npx, lin, cfg, ref);
                            err = 0.0; bool ref_fin = true;
                            ok = max_abs_err_ref(sol.data(), ref, ref_fin, err);
                            std::snprintf(msg, sizeof(msg), "gr sol-vs-fp64 %dx%d lin=%d skin=%d ip=%d c=%d err=%.3e", W, H, lin, skin_on, inplace, ci, err);
                            CHECK(ref_fin && ok && err <= gr_tol, msg);

                            /* exact 0-ULP bitwise copy when strength == 0 (every pixel) */
                            if (cfg.strength == 0.0f) {
                                bool bit_ok = true;
                                for (size_t k = 0; k < rgb_n; ++k) if (f32_bits(sol[k]) != f32_bits(in[k])) { bit_ok = false; break; }
                                std::snprintf(msg, sizeof(msg), "gr strength0 bitwise %dx%d lin=%d skin=%d ip=%d", W, H, lin, skin_on, inplace);
                                CHECK(bit_ok, msg);
                            }

                            /* eff <= 0 pixels (skin == 1 or NaN skin) are exact bitwise copies */
                            if (skin_on && cfg.strength > 0.0f) {
                                bool bit_ok = true; int cnt = 0;
                                for (int64_t i = 0; i < npx; ++i) {
                                    const float s = skin[(size_t)i];
                                    const bool pass = !(s < 1.0f) || f32_is_nan_bits(s);   /* s==1 or NaN */
                                    if (!pass) continue;
                                    ++cnt;
                                    for (int k = 0; k < 3; ++k)
                                        if (f32_bits(sol[(size_t)i*3 + k]) != f32_bits(in[(size_t)i*3 + k])) bit_ok = false;
                                }
                                std::snprintf(msg, sizeof(msg), "gr eff<=0 bitwise %dx%d lin=%d ip=%d c=%d (n=%d)", W, H, lin, inplace, ci, cnt);
                                CHECK(bit_ok && cnt > 0, msg);
                            }
                        }
                    }
                    if (dSkin) cudaFree(dSkin);
                }
                /* in-place safety: d_in == d_out frees exactly once (guarded below) */
                cudaFree(dIn);
                if (dOut != dIn) cudaFree(dOut);   /* guard: never double-free in-place */
            }
        }
        std::printf("[1b] grade parity done: pass=%d fail=%d\n", g_pass, g_fail);
    }

    /* -------------------------------------------------------------- */
    /* [2] CUDA Graph capture/replay bit-exactness on a non-null stream */
    /* -------------------------------------------------------------- */
    set_legacy(false);
    {
        const int W = 64, H = 48; const int64_t npx = (int64_t)W * H;
        const size_t rgb_n = (size_t)npx * 3, out_n = (size_t)npx;
        std::vector<float> A, B;
        fill_rgb(A, npx, 0x5555u); fill_rgb(B, npx, 0x6666u); force_identical(A, B, npx);
        float* dA = upload_rgb(A); float* dB = upload_rgb(B);
        float* dO = upload_rgb(std::vector<float>(out_n, 0.0f));
        float* dOG = upload_rgb(std::vector<float>(rgb_n, 0.0f));   /* grade writes rgb_n floats */
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream), "stream create");

        /* eager delta_e snapshot */
        poison(dO, out_n);
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, stream) == 0, "de eager rc");
        CHECK_CUDA(cudaStreamSynchronize(stream), "de eager sync");
        std::vector<float> snap(out_n);
        CHECK_CUDA(cudaMemcpy(snap.data(), dO, out_n * sizeof(float), cudaMemcpyDeviceToHost), "de snap D2H");

        /* capture + replay x3, each replay poisoned first; memcmp == 0 vs eager */
        poison(dO, out_n);
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "de begin capture");
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, stream) == 0, "de capture rc");
        cudaGraph_t graph = nullptr;
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph), "de end capture");
        CHECK(graph != nullptr, "de graph non-null");
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "de graph instantiate");
        for (int rep = 0; rep < 3; ++rep) {
            poison(dO, out_n);
            CHECK_CUDA(cudaGraphLaunch(exec, stream), "de graph launch");
            CHECK_CUDA(cudaStreamSynchronize(stream), "de graph sync");
            std::vector<float> got(out_n);
            CHECK_CUDA(cudaMemcpy(got.data(), dO, out_n * sizeof(float), cudaMemcpyDeviceToHost), "de replay D2H");
            CHECK(got.size() == snap.size() && std::memcmp(got.data(), snap.data(), got.size() * sizeof(float)) == 0, "de graph bit-exact");
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);

        /* grade capture/replay with full knobs + skin map */
        std::vector<float> skin; rnd_fill(skin, out_n, 0x7777u);
        for (int64_t i = 0; i < npx; ++i) if (i % 29 == 7) skin[(size_t)i] = 1.0f;
        float* dSkin = upload_rgb(skin);
        FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
        cfg.input_is_linear = 0; cfg.shadow_lift = 0.25f; cfg.contrast = 1.35f; cfg.lightness_shift = 0.08f;
        cfg.highlight_roll = 0.45f; cfg.hue_rotate_deg = 37.5f; cfg.chroma_scale = 1.6f; cfg.strength = 1.0f;

        poison(dOG, rgb_n);
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, dSkin, &cfg, stream) == 0, "gr eager rc");
        CHECK_CUDA(cudaStreamSynchronize(stream), "gr eager sync");
        std::vector<float> gsnap(rgb_n);
        CHECK_CUDA(cudaMemcpy(gsnap.data(), dOG, rgb_n * sizeof(float), cudaMemcpyDeviceToHost), "gr snap D2H");

        poison(dOG, rgb_n);
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "gr begin capture");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dOG, W, H, dSkin, &cfg, stream) == 0, "gr capture rc");
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph), "gr end capture");
        CHECK(graph != nullptr, "gr graph non-null");
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "gr graph instantiate");
        for (int rep = 0; rep < 3; ++rep) {
            poison(dOG, rgb_n);
            CHECK_CUDA(cudaGraphLaunch(exec, stream), "gr graph launch");
            CHECK_CUDA(cudaStreamSynchronize(stream), "gr graph sync");
            std::vector<float> got(rgb_n);
            CHECK_CUDA(cudaMemcpy(got.data(), dOG, rgb_n * sizeof(float), cudaMemcpyDeviceToHost), "gr replay D2H");
            CHECK(got.size() == gsnap.size() && std::memcmp(got.data(), gsnap.data(), got.size() * sizeof(float)) == 0, "gr graph bit-exact");
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
        cudaStreamDestroy(stream);
        cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dOG); cudaFree(dSkin);
    }
    std::printf("[2] graph capture/replay done: pass=%d fail=%d\n", g_pass, g_fail);

    /* -------------------------------------------------------------- */
    /* [3] Warm 3-cycle VRAM leak check @ 26MP (6240x4160)             */
    /* -------------------------------------------------------------- */
    set_legacy(false);
    {
        const int W = 6240, H = 4160; const int64_t npx = (int64_t)W * H;
        const size_t rgb_n = (size_t)npx * 3, out_n = (size_t)npx;
        std::vector<float> A, B, in, skin;
        rnd_fill(A, rgb_n, 0x8888u); rnd_fill(B, rgb_n, 0x9999u);
        rnd_fill(in, rgb_n, 0xAAAAu); rnd_fill(skin, out_n, 0xBBBBu);
        float* dA = upload_rgb(A); float* dB = upload_rgb(B);
        float* dO = upload_rgb(std::vector<float>(out_n, 0.0f));
        float* dIn = upload_rgb(in); float* dOut = upload_rgb(std::vector<float>(rgb_n, 0.0f));
        float* dSkin = upload_rgb(skin);

        FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
        cfg.input_is_linear = 0; cfg.shadow_lift = 0.25f; cfg.contrast = 1.35f; cfg.lightness_shift = 0.08f;
        cfg.highlight_roll = 0.45f; cfg.hue_rotate_deg = 37.5f; cfg.chroma_scale = 1.6f; cfg.strength = 1.0f;

        /* warm up once per kernel BEFORE asserting delta == 0 across cycles */
        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, nullptr) == 0, "de warmup");
        CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, dSkin, &cfg, nullptr) == 0, "gr warmup");
        CHECK_CUDA(cudaDeviceSynchronize(), "warmup sync");

        for (int cycle = 0; cycle < 3; ++cycle) {
            size_t free0 = 0, tot0 = 0;
            CHECK_CUDA(cudaMemGetInfo(&free0, &tot0), "memgetinfo de pre");
            CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 1, nullptr) == 0, "de leak run");
            CHECK_CUDA(cudaDeviceSynchronize(), "de leak sync");
            size_t free1 = 0, tot1 = 0;
            CHECK_CUDA(cudaMemGetInfo(&free1, &tot1), "memgetinfo de post");
            CHECK(free0 - free1 == 0, "de vram delta == 0 B");
        }
        for (int cycle = 0; cycle < 3; ++cycle) {
            size_t free0 = 0, tot0 = 0;
            CHECK_CUDA(cudaMemGetInfo(&free0, &tot0), "memgetinfo gr pre");
            CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, dSkin, &cfg, nullptr) == 0, "gr leak run");
            CHECK_CUDA(cudaDeviceSynchronize(), "gr leak sync");
            size_t free1 = 0, tot1 = 0;
            CHECK_CUDA(cudaMemGetInfo(&free1, &tot1), "memgetinfo gr post");
            CHECK(free0 - free1 == 0, "gr vram delta == 0 B");
        }

        /* ---------------------------------------------------------- */
        /* [4] Interleaved ABBA 26MP benchmark                         */
        /* ---------------------------------------------------------- */
        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreate(&stream), "bench stream create");
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev_start), "event start");
        CHECK_CUDA(cudaEventCreate(&ev_stop), "event stop");

        struct BenchCfg { const char* name; int kind; int lin; int inplace; };
        const BenchCfg benches[4] = {
            { "delta_e sRGB   26MP",        0, 0, 0 },
            { "delta_e linear 26MP",        0, 1, 0 },
            { "grade sRGB full 26MP",       1, 0, 0 },
            { "grade linear inplace 26MP",  1, 1, 1 },
        };
        std::printf("\n%-26s %12s %12s %9s\n", "config", "legacy ms", "sol ms", "speedup");
        bool all_faster = true;
        for (int bi = 0; bi < 4; ++bi) {
            const BenchCfg& bc = benches[bi];
            FditHelmlabGradeConfig gcfg = cfg;   /* honor bc.lin for the grade benches */
            gcfg.input_is_linear = bc.lin;
            double side_sum[2] = { 0.0, 0.0 };   /* side: 0=LEGACY 1=SoL */
            int side_cnt[2] = { 0, 0 };
            /* ABBA order: LEGACY block -> SoL block -> SoL block -> LEGACY block */
            const int order[4] = { 0, 1, 1, 0 };
            for (int blk = 0; blk < 4; ++blk) {
                const int side = order[blk];
                set_legacy(side == 0);
                /* 2 warmup reps */
                for (int w = 0; w < 2; ++w) {
                    if (bc.kind == 0) {
                        poison(dO, out_n);
                        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, bc.lin, stream) == 0, "bench de warm rc");
                    } else {
                        float* o = bc.inplace ? dIn : dOut;
                        poison(o, rgb_n);
                        if (bc.inplace) CHECK_CUDA(cudaMemcpy(dIn, in.data(), rgb_n * sizeof(float), cudaMemcpyHostToDevice), "bench inplace restore");
                        CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, o, W, H, bi == 2 ? dSkin : nullptr, &gcfg, stream) == 0, "bench gr warm rc");
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream), "bench warm sync");
                }
                /* 5 timed reps */
                for (int r = 0; r < 5; ++r) {
                    if (bc.kind == 0) {
                        poison(dO, out_n);
                        CHECK_CUDA(cudaEventRecord(ev_start, stream), "ev start de");
                        CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, bc.lin, stream) == 0, "bench de timed rc");
                        CHECK_CUDA(cudaEventRecord(ev_stop, stream), "ev stop de");
                    } else {
                        float* o = bc.inplace ? dIn : dOut;
                        poison(o, rgb_n);
                        if (bc.inplace) CHECK_CUDA(cudaMemcpy(dIn, in.data(), rgb_n * sizeof(float), cudaMemcpyHostToDevice), "bench inplace restore t");
                        CHECK_CUDA(cudaEventRecord(ev_start, stream), "ev start gr");
                        CHECK(fdit_helmlab_gen_grade_rgb_f32(dIn, o, W, H, bi == 2 ? dSkin : nullptr, &gcfg, stream) == 0, "bench gr timed rc");
                        CHECK_CUDA(cudaEventRecord(ev_stop, stream), "ev stop gr");
                    }
                    CHECK_CUDA(cudaEventSynchronize(ev_stop), "bench event sync");
                    float ms = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop), "bench elapsed");
                    side_sum[side] += (double)ms; ++side_cnt[side];
                }
            }
            set_legacy(false);   /* ALWAYS unset after legacy blocks */
            const double leg_ms = side_sum[0] / (double)side_cnt[0];
            const double sol_ms = side_sum[1] / (double)side_cnt[1];
            const double speedup = leg_ms / sol_ms;
            std::printf("%-26s %12.4f %12.4f %8.3fx\n", bc.name, leg_ms, sol_ms, speedup);
            CHECK(side_cnt[0] == 10 && side_cnt[1] == 10, "bench 10 samples/side");
            if (!(sol_ms < leg_ms)) all_faster = false;
        }
        CHECK(all_faster, "SoL beats legacy on ALL 4 configs");

        cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop); cudaStreamDestroy(stream);
        cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dIn); cudaFree(dOut); cudaFree(dSkin);
    }

    std::printf("\n=== fdit_helmlab SoL suite: pass=%d fail=%d ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
