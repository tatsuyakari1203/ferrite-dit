/*
 * Ferrite-DiT Wave FD-W21e — standalone C++17 test for fdit_hsl_selective.
 * CUDA TEST HYGIENE: every device buffer is cudaMalloc'd + cudaMemcpyHostToDevice'd
 * (never host .data() passed to a kernel); every cudaMemcpy byte count is multiplied by
 * sizeof(T); device outputs are poisoned with 0x7FC00001u qNaN before graph capture AND
 * replay; a warm-up run precedes the cudaMemGetInfo delta==0 leak check; NaN checks use
 * std::isnan and bit comparisons go through uint32_t copies.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "fdit_hsl_selective.h"

static int g_failures = 0;
static constexpr double kPi = 3.14159265358979323846; /* ISO-C++-safe pi literal (no M_PI) */

#define EXPECT(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s (line %d)\n", msg, __LINE__); ++g_failures; } } while (0)

#define CHECK_CUDA(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
    std::printf("FAIL: CUDA error %s at line %d: %s\n", cudaGetErrorName(_e), __LINE__, cudaGetErrorString(_e)); \
    ++g_failures; } } while (0)

static void fill_poison(uint32_t* host_buf, size_t n) {
    for (size_t i = 0; i < n; ++i) host_buf[i] = 0x7FC00001u; /* quiet NaN poison pattern */
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference mirroring the device pipeline exactly.           */
/* ------------------------------------------------------------------ */
typedef struct RefLut { float h_cos[256]; float h_sin[256]; float h_cscale[256]; float h_dl[256]; } RefLut;

static const double kRefBandDeg[8] = { 25.0, 55.0, 100.0, 145.0, 195.0, 260.0, 305.0, 345.0 };

static void ref_build_lut(RefLut* lut, const FditHslSelectiveConfig& c) {
    const double halfW = 70.0;
    for (int bin = 0; bin < 256; ++bin) {
        const double theta = (double(bin) + 0.5) * (360.0 / 256.0);
        double w[8], sum = 0.0;
        for (int i = 0; i < 8; ++i) {
            double d = theta - kRefBandDeg[i];
            while (d > 180.0) d -= 360.0;
            while (d < -180.0) d += 360.0;
            d = std::fabs(d);
            w[i] = (d < halfW) ? 0.5 * (1.0 + std::cos(kPi * d / halfW)) : 0.0;
            sum += w[i];
        }
        if (sum <= 1e-12) { lut->h_cos[bin] = 1.0f; lut->h_sin[bin] = 0.0f; lut->h_cscale[bin] = 1.0f; lut->h_dl[bin] = 0.0f; continue; }
        double dh = 0.0, cs = 0.0, dl = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double wn = w[i] / sum;
            dh += wn * (double)c.hue_shift_deg[i];
            cs += wn * (double)c.chroma_scale[i];
            dl += wn * (double)c.luma_shift[i];
        }
        const double rad = dh * (kPi / 180.0);
        lut->h_cos[bin] = (float)std::cos(rad);
        lut->h_sin[bin] = (float)std::sin(rad);
        lut->h_cscale[bin] = (float)cs;
        lut->h_dl[bin] = (float)dl;
    }
}

static double ref_san(double v) { return std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 0.0; }
static double ref_s2l(double u) { u = std::max(u, 0.0); return (u <= 0.04045) ? u / 12.92 : std::pow((u + 0.055) / 1.055, 2.4); }
static double ref_l2s(double u) { u = std::max(u, 0.0); return (u <= 0.0031308) ? 12.92 * u : 1.055 * std::pow(u, 1.0 / 2.4) - 0.055; }

static void ref_oklab_fwd(double r, double g, double b, double& L, double& A, double& B) {
    const double m1r = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m1g = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double m1b = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double lr = std::cbrt(m1r), lg = std::cbrt(m1g), lb = std::cbrt(m1b);
    L = 0.2104542553 * lr + 0.7936177850 * lg - 0.0040720468 * lb;
    A = 1.9779984951 * lr - 2.4285922050 * lg + 0.4505937099 * lb;
    B = 0.0259040371 * lr + 0.7827717662 * lg - 0.8086757660 * lb;
}

static void ref_oklab_inv(double L, double A, double B, double& r, double& g, double& b) {
    const double tr = L + 0.3963377773761749 * A + 0.2158037573090614 * B;
    const double tg = L - 0.1055613458156449 * A - 0.0638541747716271 * B;
    const double tb = L - 0.0894841820996454 * A - 1.2914855378645226 * B;
    const double rr = tr * tr * tr, rg = tg * tg * tg, rb = tb * tb * tb;
    /* Exact Ottosson LMS^3 -> linear sRGB inverse matrix (NOT the forward gamma matrix). */
    r =  4.0767416621 * rr - 3.3077115913 * rg + 0.2309699292 * rb;
    g = -1.2684380046 * rr + 2.6097574011 * rg - 0.3413193965 * rb;
    b = -0.0041960863 * rr - 0.7034186147 * rg + 1.7076147010 * rb;
}

static bool ref_in_gamut(double r, double g, double b) {
    return (r >= 0.0 && r <= 1.0 && g >= 0.0 && g <= 1.0 && b >= 0.0 && b <= 1.0);
}

static bool ref_is_identity(const FditHslSelectiveConfig& c) {
    for (int i = 0; i < FDIT_HSL_BANDS; ++i) {
        if (c.hue_shift_deg[i] != 0.0f || c.chroma_scale[i] != 1.0f || c.luma_shift[i] != 0.0f) return false;
    }
    return c.hk_density_k == 0.0f;
}

/* Mirrors the device kernel bit-for-bit in logic (FP64 arithmetic). */
static void ref_pixel(const float* src, const float* mp, const float* pp, float* dst,
                      const FditHslSelectiveConfig& c, const RefLut& lut) {
    const double p = pp ? ref_san((double)*pp) : 0.0;
    double m = mp ? ref_san((double)*mp) : 1.0;
    if (c.invert_mask) m = 1.0 - m;
    if (p >= (double)c.protect_thresh || (double)c.opacity <= 0.0 || m <= 0.0 || ref_is_identity(c)) {
        std::memcpy(dst, src, 3 * sizeof(float)); /* exact 0-ULP passthrough */
        return;
    }
    double r = ref_san((double)src[0]), g = ref_san((double)src[1]), b = ref_san((double)src[2]);
    if (!c.input_is_linear) { r = ref_s2l(r); g = ref_s2l(g); b = ref_s2l(b); }
    double L, A, B; ref_oklab_fwd(r, g, b, L, A, B);
    const double C = std::hypot(A, B);
    double fu = (C - (double)c.chroma_gate_lo) / ((double)c.chroma_gate_hi - (double)c.chroma_gate_lo);
    fu = std::min(std::max(fu, 0.0), 1.0);
    const double f = fu * fu * (3.0 - 2.0 * fu);
    if (!(f > 0.0)) {
        /* Bitwise passthrough only when raw source is finite and within [0,1]; otherwise
         * fall through so the normal pipeline stores sanitized values (mirrors device). */
        const double rs = src[0], gs = src[1], bs = src[2];
        const bool clean_src = std::isfinite(rs) && std::isfinite(gs) && std::isfinite(bs) &&
                               rs >= 0.0 && rs <= 1.0 && gs >= 0.0 && gs <= 1.0 && bs >= 0.0 && bs <= 1.0;
        if (clean_src) { std::memcpy(dst, src, 3 * sizeof(float)); return; }
    }

    /* Fractional LUT coordinate with linear interp between adjacent bins (seam-free). */
    double deg = std::atan2(B, A) * (180.0 / kPi);
    if (deg < 0.0) deg += 360.0;
    const double posf = deg * (256.0 / 360.0);
    int ib = int(posf);
    if (ib > 255) ib = 255; /* guard deg->360 rounding; fr~1 then wraps to bin 0 */
    const int i1 = (ib + 1) & 255;
    const double fr = posf - double(ib);
    const double bh_c = double(lut.h_cos[ib]) + fr * (double(lut.h_cos[i1]) - double(lut.h_cos[ib]));
    const double bh_s = double(lut.h_sin[ib]) + fr * (double(lut.h_sin[i1]) - double(lut.h_sin[ib]));
    const double cs_bin = double(lut.h_cscale[ib]) + fr * (double(lut.h_cscale[i1]) - double(lut.h_cscale[ib]));
    const double dl_bin = double(lut.h_dl[ib]) + fr * (double(lut.h_dl[i1]) - double(lut.h_dl[ib]));

    /* Blend identity <-> band rotation by f and renormalize to unit length (no chroma shrink). */
    double cos_eff = 1.0 + f * (bh_c - 1.0);
    double sin_eff = f * bh_s;
    const double mag = std::hypot(cos_eff, sin_eff);
    if (mag > 1e-6) { cos_eff /= mag; sin_eff /= mag; } else { cos_eff = 1.0; sin_eff = 0.0; }

    double a_rot = cos_eff * A - sin_eff * B;
    double b_rot = sin_eff * A + cos_eff * B;
    const double cscale_eff = 1.0 + f * (cs_bin - 1.0);
    double L2 = L + f * dl_bin;
    const double boost = std::max(cscale_eff - 1.0, 0.0);
    L2 -= (double)c.hk_density_k * boost * C * (4.0 * L * (1.0 - L));
    L2 = std::min(std::max(L2, 0.0), 1.0);
    a_rot *= cscale_eff; b_rot *= cscale_eff;

    double rr, gg, bb; ref_oklab_inv(L2, a_rot, b_rot, rr, gg, bb);
    if (!ref_in_gamut(rr, gg, bb)) {
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 18; ++it) {
            const double mid = 0.5 * (lo + hi);
            ref_oklab_inv(L2, a_rot * mid, b_rot * mid, rr, gg, bb);
            if (ref_in_gamut(rr, gg, bb)) lo = mid; else hi = mid;
        }
        ref_oklab_inv(L2, a_rot * lo, b_rot * lo, rr, gg, bb);
    }
    const double er = std::min(std::max(rr, 0.0), 1.0);
    const double eg = std::min(std::max(gg, 0.0), 1.0);
    const double eb = std::min(std::max(bb, 0.0), 1.0);

    const double t = (double)c.opacity * m;
    double orr = r * (1.0 - t) + er * t;
    double ogg = g * (1.0 - t) + eg * t;
    double obb = b * (1.0 - t) + eb * t;
    if (!c.input_is_linear) { orr = ref_l2s(orr); ogg = ref_l2s(ogg); obb = ref_l2s(obb); }
    dst[0] = (float)ref_san(orr); dst[1] = (float)ref_san(ogg); dst[2] = (float)ref_san(obb);
}

static void run_ref_image(const std::vector<float>& src, const std::vector<float>* mask, const std::vector<float>* prot,
                          std::vector<float>& dst, const FditHslSelectiveConfig& c, const RefLut& lut, int W, int H) {
    const size_t np = size_t(W) * H;
    dst.assign(np * 3, 0.0f);
    for (size_t i = 0; i < np; ++i) {
        ref_pixel(&src[3 * i], mask ? &(*mask)[i] : nullptr, prot ? &(*prot)[i] : nullptr, &dst[3 * i], c, lut);
    }
}

/* ------------------------------------------------------------------ */

int main() {
    /* ---- struct layout & defaults ---- */
    EXPECT(sizeof(FditHslSelectiveConfig) == 128, "cfg sizeof==128");
    EXPECT(alignof(FditHslSelectiveConfig) == 4, "cfg alignof==4");

    FditHslSelectiveConfig cfg;
    fdit_hsl_selective_default_config(&cfg);
    fdit_hsl_selective_default_config(nullptr); /* NULL-safe no-op */
    EXPECT(cfg.reserved == 0 && cfg.invert_mask == 0 && cfg.input_is_linear == 0 &&
           cfg.chroma_gate_lo == 0.015f && cfg.chroma_gate_hi == 0.06f && cfg.hk_density_k == 0.0f &&
           cfg.opacity == 1.0f && cfg.protect_thresh == 0.999f && cfg.chroma_scale[7] == 1.0f &&
           cfg.hue_shift_deg[0] == 0.0f && cfg.luma_shift[3] == 0.0f, "default config values");

    const int W = 8, H = 8; const size_t NP = size_t(W) * H;

    float* d_src = nullptr; float* d_dst = nullptr; float* d_mask = nullptr; float* d_prot = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, NP * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, NP * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mask, NP * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prot, NP * sizeof(float)));

    /* ---- error codes: -1 NULL required pointers ---- */
    fdit_hsl_selective_default_config(&cfg);
    EXPECT(fdit_hsl_selective_apply_rgb_f32(nullptr, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == -1, "NULL src -> -1");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "NULL dst -> -1");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, nullptr, nullptr) == -1, "NULL cfg -> -1");

    /* ---- error codes: -2 invalid dims / cfg / alignment / overlap ---- */
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, 0, H, &cfg, nullptr) == -2, "zero width -> -2");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, -3, &cfg, nullptr) == -2, "negative height -> -2");

    FditHslSelectiveConfig bad_cfg = cfg; bad_cfg.hue_shift_deg[3] = std::nanf("");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &bad_cfg, nullptr) == -2, "NaN hue cfg -> -2");
    bad_cfg = cfg; bad_cfg.chroma_scale[0] = HUGE_VALF;
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &bad_cfg, nullptr) == -2, "Inf chroma cfg -> -2");
    bad_cfg = cfg; bad_cfg.reserved = 7;
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &bad_cfg, nullptr) == -2, "reserved!=0 -> -2");

    /* Misaligned (<4B) pointer rejected. */
    float* mis_src = reinterpret_cast<float*>(reinterpret_cast<char*>(d_src) + 1);
    EXPECT(fdit_hsl_selective_apply_rgb_f32(mis_src, nullptr, nullptr, d_dst, W, H, &cfg, nullptr) == -2, "misaligned src -> -2");

    /* Partial overlap rejected; dst==mask / dst==protect rejected. */
    float* partial_dst = reinterpret_cast<float*>(reinterpret_cast<char*>(d_src) + NP * 3 * sizeof(float) - sizeof(float));
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, partial_dst, W, H, &cfg, nullptr) == -2, "partial overlap -> -2");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, d_dst, nullptr, d_dst, W, H, &cfg, nullptr) == -2, "dst==mask -> -2");
    EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, d_dst, d_dst, W, H, &cfg, nullptr) == -2, "dst==protect -> -2");

    /* ---- in-place dst==src PASS ---- */
    {
        std::vector<float> h_src(NP * 3), h_dst(NP * 3);
        for (size_t i = 0; i < NP * 3; ++i) h_src[i] = float(i % 17) / 16.0f;
        CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), NP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        FditHslSelectiveConfig strong = cfg;
        strong.hue_shift_deg[5] = 40.0f; strong.chroma_scale[5] = 1.8f; strong.opacity = 1.0f;
        const int32_t rc = fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_src, W, H, &strong, nullptr);
        EXPECT(rc == 0, "in-place dst==src returns 0");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_src, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool inplace_clean = true;
        for (size_t i = 0; i < NP * 3; ++i) { if (std::isnan(h_dst[i])) { inplace_clean = false; break; } }
        EXPECT(inplace_clean, "in-place output has no NaN");
    }

    /* ---- neutral white/gray/black preservation under extreme 8-band shifts ---- */
    {
        const float neutrals[4][3] = { {1.0f, 1.0f, 1.0f}, {0.5f, 0.5f, 0.5f}, {0.02f, 0.02f, 0.02f}, {0.0f, 0.0f, 0.0f} };
        std::vector<float> h_src(NP * 3, 0.5f), h_dst(NP * 3);
        for (size_t i = 0; i < NP / 4 && i < 4; ++i)
            for (int k = 0; k < 3; ++k) h_src[3 * i + k] = neutrals[i][k];
        CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), NP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        FditHslSelectiveConfig extreme = cfg;
        for (int i = 0; i < FDIT_HSL_BANDS; ++i) { extreme.hue_shift_deg[i] = (i % 2 ? -45.0f : 45.0f); extreme.chroma_scale[i] = (i % 3 == 0 ? 2.0f : 0.0f); extreme.luma_shift[i] = (i % 2 ? 0.30f : -0.30f); }
        extreme.chroma_gate_lo = 0.15f; extreme.chroma_gate_hi = 0.30f; extreme.hk_density_k = 0.6f; extreme.opacity = 1.0f;
        EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &extreme, nullptr) == 0, "neutral run rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 3; ++k) {
                const double diff = std::fabs((double)h_dst[3 * i + k] - (double)h_src[3 * i + k]);
                EXPECT(diff < 1e-5, "neutral preserved <1e-5 under extreme shifts");
                EXPECT(!std::isnan(h_dst[3 * i + k]), "neutral output not NaN");
            }
        }
    }

    /* ---- selective isolation: Blue-band shift leaves Red/Orange untouched ---- */
    {
        const float red[3] = { 0.85f, 0.55f, 0.45f }, orange[3] = { 0.90f, 0.65f, 0.30f }, blue[3] = { 0.30f, 0.45f, 0.85f };
        std::vector<float> h_src(NP * 3, blue[0]), h_dst(NP * 3);
        for (size_t i = 0; i < NP / 3 && i < 3; ++i)
            for (int k = 0; k < 3; ++k) h_src[3 * i + k] = (i == 0 ? red[k] : (i == 1 ? orange[k] : blue[k]));
        CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), NP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        FditHslSelectiveConfig iso = cfg;
        iso.hue_shift_deg[5] = 35.0f; /* Blue band only */
        EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &iso, nullptr) == 0, "isolation run rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        double max_red_orange = 0.0, blue_delta = 0.0;
        for (int k = 0; k < 3; ++k) {
            max_red_orange = std::max(max_red_orange, std::fabs((double)h_dst[k] - (double)red[k]));
            max_red_orange = std::max(max_red_orange, std::fabs((double)h_dst[3 + k] - (double)orange[k]));
            blue_delta = std::max(blue_delta, std::fabs((double)h_dst[6 + k] - (double)blue[k]));
        }
        EXPECT(max_red_orange < 5e-5, "Red/Orange untouched by Blue-band shift");
        EXPECT(blue_delta > 1e-3, "Blue pixel actually shifted");
    }

    /* ---- FP64 CPU reference parity on 128x96 (uniform bands -> bin-flip immune) ---- */
    {
        const int PW = 128, PH = 96; const size_t PNP = size_t(PW) * PH;
        float* p_src = nullptr; float* p_dst = nullptr; float* p_mask = nullptr; float* p_prot = nullptr;
        CHECK_CUDA(cudaMalloc(&p_src, PNP * 3 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&p_dst, PNP * 3 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&p_mask, PNP * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&p_prot, PNP * sizeof(float)));

        std::vector<float> h_src(PNP * 3), h_mask(PNP), h_prot(PNP);
        uint32_t rng = 12345u;
        auto rnd = [&rng]() { rng = rng * 1664525u + 1013904223u; return (double)(rng >> 8) / 16777216.0; };
        for (size_t i = 0; i < PNP * 3; ++i) h_src[i] = (float)rnd();
        for (size_t i = 0; i < PNP; ++i) { h_mask[i] = (float)rnd(); h_prot[i] = 0.4f; } /* protect below thresh */
        CHECK_CUDA(cudaMemcpy(p_src, h_src.data(), PNP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(p_mask, h_mask.data(), PNP * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(p_prot, h_prot.data(), PNP * sizeof(float), cudaMemcpyHostToDevice));

        FditHslSelectiveConfig pcfg; fdit_hsl_selective_default_config(&pcfg);
        for (int i = 0; i < FDIT_HSL_BANDS; ++i) { pcfg.hue_shift_deg[i] = 18.0f; pcfg.chroma_scale[i] = 1.5f; pcfg.luma_shift[i] = 0.06f; }
        pcfg.hk_density_k = 0.25f; pcfg.opacity = 0.85f;

        RefLut rlut; ref_build_lut(&rlut, pcfg);

        for (int linear_mode = 0; linear_mode < 2; ++linear_mode) {
            FditHslSelectiveConfig use_cfg = pcfg; use_cfg.input_is_linear = linear_mode;
            if (linear_mode) { /* convert source to linear so both modes see the same scene */
                for (size_t i = 0; i < PNP * 3; ++i) h_src[i] = (float)ref_s2l((double)h_src[i]);
                CHECK_CUDA(cudaMemcpy(p_src, h_src.data(), PNP * 3 * sizeof(float), cudaMemcpyHostToDevice));
            }
            EXPECT(fdit_hsl_selective_apply_rgb_f32(p_src, p_mask, p_prot, p_dst, PW, PH, &use_cfg, nullptr) == 0, "parity run rc==0");
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> h_gpu(PNP * 3), h_ref(PNP * 3);
            CHECK_CUDA(cudaMemcpy(h_gpu.data(), p_dst, PNP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
            run_ref_image(h_src, &h_mask, &h_prot, h_ref, use_cfg, rlut, PW, PH);
            double max_err = 0.0;
            for (size_t i = 0; i < PNP * 3; ++i) {
                EXPECT(!std::isnan(h_gpu[i]), "parity output not NaN");
                max_err = std::max(max_err, std::fabs((double)h_gpu[i] - (double)h_ref[i]));
                if (max_err > 5e-4) break; /* early bail keeps failure message cheap */
            }
            EXPECT(max_err <= 5e-5f, "FP64 reference parity <=5e-5");
            if (linear_mode) { /* restore sRGB source for cleanliness */
                for (size_t i = 0; i < PNP * 3; ++i) h_src[i] = (float)ref_l2s((double)h_src[i]);
            }
        }
        CHECK_CUDA(cudaFree(p_src)); CHECK_CUDA(cudaFree(p_dst)); CHECK_CUDA(cudaFree(p_mask)); CHECK_CUDA(cudaFree(p_prot));
    }

    /* ---- exact 0-ULP protect / zero-mask lock ---- */
    {
        std::vector<float> h_src(NP * 3), h_dst(NP * 3), h_prot(NP), h_mask(NP);
        for (size_t i = 0; i < NP * 3; ++i) h_src[i] = float((i * 37) % 251) / 250.0f;
        for (size_t i = 0; i < NP; ++i) { h_prot[i] = (i % 2 == 0) ? 1.0f : 0.3f; h_mask[i] = (i % 3 == 0) ? 0.0f : 1.0f; }
        CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), NP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prot, h_prot.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask, h_mask.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
        FditHslSelectiveConfig strong = cfg;
        strong.hue_shift_deg[0] = 45.0f; strong.chroma_scale[0] = 2.0f; strong.luma_shift[0] = -0.3f; strong.hk_density_k = 0.6f;
        EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &strong, nullptr) == 0, "protect-lock run rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool locks_exact = true;
        for (size_t i = 0; i < NP; ++i) {
            const bool locked = (h_prot[i] >= cfg.protect_thresh) || (h_mask[i] <= 0.0f);
            if (!locked) continue;
            const uint32_t* sb = reinterpret_cast<const uint32_t*>(&h_src[3 * i]);
            const uint32_t* db = reinterpret_cast<const uint32_t*>(&h_dst[3 * i]);
            if (sb[0] != db[0] || sb[1] != db[1] || sb[2] != db[2]) locks_exact = false;
        }
        EXPECT(locks_exact, "protect/zero-mask pixels are exact 0-ULP copies");

        /* invert_mask: mask==1 with invert -> effective m=0 -> full passthrough. */
        FditHslSelectiveConfig inv_cfg = strong; inv_cfg.invert_mask = 1;
        for (size_t i = 0; i < NP; ++i) h_mask[i] = 1.0f;
        CHECK_CUDA(cudaMemcpy(d_mask, h_mask.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < NP; ++i) h_prot[i] = 0.0f;
        CHECK_CUDA(cudaMemcpy(d_prot, h_prot.data(), NP * sizeof(float), cudaMemcpyHostToDevice));
        EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, d_mask, d_prot, d_dst, W, H, &inv_cfg, nullptr) == 0, "invert-mask run rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool inv_exact = true;
        for (size_t i = 0; i < NP && inv_exact; ++i) {
            const uint32_t* sb = reinterpret_cast<const uint32_t*>(&h_src[3 * i]);
            const uint32_t* db = reinterpret_cast<const uint32_t*>(&h_dst[3 * i]);
            if (sb[0] != db[0] || sb[1] != db[1] || sb[2] != db[2]) inv_exact = false;
        }
        EXPECT(inv_exact, "invert_mask=1 with mask=1 -> exact passthrough everywhere");
    }

    /* ---- NaN / Inf / 1e38 sanitization ---- */
    {
        std::vector<float> h_src(NP * 3, 0.5f);
        uint32_t qnan_bits = 0x7FC00001u; float qnan; std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
        h_src[0] = qnan;                 /* pixel 0: quiet NaN */
        h_src[1] = HUGE_VALF;            /* +Inf */
        h_src[2] = -HUGE_VALF;           /* -Inf */
        h_src[3] = 1e38f;                /* huge finite */
        h_src[4] = -1e38f;               /* huge negative */
        CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), NP * 3 * sizeof(float), cudaMemcpyHostToDevice));
        FditHslSelectiveConfig scfg; fdit_hsl_selective_default_config(&scfg);
        scfg.hue_shift_deg[2] = -30.0f; scfg.chroma_scale[4] = 1.7f; scfg.hk_density_k = 0.4f; scfg.opacity = 0.9f;
        EXPECT(fdit_hsl_selective_apply_rgb_f32(d_src, nullptr, nullptr, d_dst, W, H, &scfg, nullptr) == 0, "sanitize run rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_dst(NP * 3);
        CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, NP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool all_valid = true;
        for (size_t i = 0; i < NP * 3; ++i) {
            if (std::isnan(h_dst[i]) || !std::isfinite(h_dst[i]) || h_dst[i] < 0.0f || h_dst[i] > 1.0f) all_valid = false;
        }
        EXPECT(all_valid, "sanitized output finite and within [0,1]");
    }

    /* ---- CUDA Graph capture/replay with qNaN poison ---- */
    {
        const int GW = 64, GH = 64; const size_t GNP = size_t(GW) * GH;
        float* g_src = nullptr; float* g_dst = nullptr; float* g_ref = nullptr;
        CHECK_CUDA(cudaMalloc(&g_src, GNP * 3 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g_dst, GNP * 3 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g_ref, GNP * 3 * sizeof(float)));

        std::vector<float> h_src(GNP * 3);
        uint32_t rng = 777u;
        auto rnd = [&rng]() { rng = rng * 1103515245u + 12345u; return (float)((rng >> 9) & 0xFFFFFF) / 16777216.0f; };
        for (size_t i = 0; i < GNP * 3; ++i) h_src[i] = rnd();
        CHECK_CUDA(cudaMemcpy(g_src, h_src.data(), GNP * 3 * sizeof(float), cudaMemcpyHostToDevice));

        /* Poison device outputs with the qNaN pattern via H2D copy (sizeof-multiplied). */
        std::vector<uint32_t> poison(GNP * 3); fill_poison(poison.data(), poison.size());
        CHECK_CUDA(cudaMemcpy(g_dst, poison.data(), GNP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));

        FditHslSelectiveConfig gcgf; fdit_hsl_selective_default_config(&gcgf);
        gcgf.hue_shift_deg[6] = -25.0f; gcgf.chroma_scale[1] = 1.4f; gcgf.luma_shift[3] = 0.1f; gcgf.opacity = 0.75f;

        cudaStream_t gs = nullptr; CHECK_CUDA(cudaStreamCreate(&gs));

        /* Warm-up once before graph assertions (hygiene rule #4). */
        EXPECT(fdit_hsl_selective_apply_rgb_f32(g_src, nullptr, nullptr, g_ref, GW, GH, &gcgf, gs) == 0, "graph warm-up rc==0");
        CHECK_CUDA(cudaStreamSynchronize(gs));

        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
        const int32_t cap_rc = fdit_hsl_selective_apply_rgb_f32(g_src, nullptr, nullptr, g_dst, GW, GH, &gcgf, gs);
        EXPECT(cap_rc == 0, "graph capture apply rc==0");
        CHECK_CUDA(cudaStreamEndCapture(gs, &graph));
        EXPECT(graph != nullptr, "graph captured");
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        /* Poison again before replay (hygiene rule #3), then launch. */
        CHECK_CUDA(cudaMemcpy(g_dst, poison.data(), GNP * 3 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaGraphLaunch(exec, gs));
        CHECK_CUDA(cudaStreamSynchronize(gs));

        std::vector<float> h_replay(GNP * 3), h_direct(GNP * 3);
        CHECK_CUDA(cudaMemcpy(h_replay.data(), g_dst, GNP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_direct.data(), g_ref, GNP * 3 * sizeof(float), cudaMemcpyDeviceToHost));
        bool bitwise_match = true, poison_gone = true;
        for (size_t i = 0; i < GNP * 3; ++i) {
            uint32_t rb, db; std::memcpy(&rb, &h_replay[i], sizeof(rb)); std::memcpy(&db, &h_direct[i], sizeof(db));
            if (rb != db) bitwise_match = false;
            /* Poison must not survive wherever the direct run produced a different value. */
            if (rb == 0x7FC00001u && db != 0x7FC00001u) poison_gone = false;
        }
        EXPECT(bitwise_match, "graph replay matches direct run bit-for-bit");
        EXPECT(poison_gone, "qNaN poison overwritten by graph replay");

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaStreamDestroy(gs));
        CHECK_CUDA(cudaFree(g_src)); CHECK_CUDA(cudaFree(g_dst)); CHECK_CUDA(cudaFree(g_ref));
    }

    /* ---- 26 MP latency benchmark (<4 ms after warm-up) + 3-cycle VRAM leak check ---- */
    {
        const int BW = 6240, BH = 4160; const size_t BNP = size_t(BW) * BH; const size_t BBYTES = BNP * 3 * sizeof(float);
        float* b_src = nullptr; float* b_dst = nullptr;
        CHECK_CUDA(cudaMalloc(&b_src, BBYTES));
        CHECK_CUDA(cudaMalloc(&b_dst, BBYTES));
        CHECK_CUDA(cudaMemset(b_src, 0x3f, BBYTES)); /* populated VRAM: 0x3f3f3f3f ~ valid RGB */

        FditHslSelectiveConfig bcfg; fdit_hsl_selective_default_config(&bcfg);
        bcfg.hue_shift_deg[1] = 22.0f; bcfg.hue_shift_deg[5] = -18.0f; bcfg.chroma_scale[3] = 1.25f; bcfg.hk_density_k = 0.15f; bcfg.opacity = 0.9f;

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&ev_start)); CHECK_CUDA(cudaEventCreate(&ev_stop));

        /* Warm-up first (hygiene rule #4). */
        EXPECT(fdit_hsl_selective_apply_rgb_f32(b_src, nullptr, nullptr, b_dst, BW, BH, &bcfg, nullptr) == 0, "26MP warm-up rc==0");
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventRecord(ev_start, nullptr));
        EXPECT(fdit_hsl_selective_apply_rgb_f32(b_src, nullptr, nullptr, b_dst, BW, BH, &bcfg, nullptr) == 0, "26MP timed run rc==0");
        CHECK_CUDA(cudaEventRecord(ev_stop, nullptr));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        std::printf("26MP selective-color latency: %.3f ms\n", ms);
        EXPECT(ms < 4.0f, "26MP latency <4 ms");

        /* 3-cycle VRAM leak check: delta == 0 across repeated cycles after warm-up. */
        size_t free_before = 0, total = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_before, &total));
        bool leak_free = true;
        for (int cycle = 0; cycle < 3; ++cycle) {
            EXPECT(fdit_hsl_selective_apply_rgb_f32(b_src, nullptr, nullptr, b_dst, BW, BH, &bcfg, nullptr) == 0, "leak-cycle rc==0");
            CHECK_CUDA(cudaDeviceSynchronize());
            size_t free_now = 0; CHECK_CUDA(cudaMemGetInfo(&free_now, &total));
            if (free_now != free_before) leak_free = false;
        }
        EXPECT(leak_free, "0-byte VRAM delta across 3 cycles");

        CHECK_CUDA(cudaEventDestroy(ev_start)); CHECK_CUDA(cudaEventDestroy(ev_stop));
        CHECK_CUDA(cudaFree(b_src)); CHECK_CUDA(cudaFree(b_dst));
    }

    CHECK_CUDA(cudaFree(d_src)); CHECK_CUDA(cudaFree(d_dst)); CHECK_CUDA(cudaFree(d_mask)); CHECK_CUDA(cudaFree(d_prot));

    if (g_failures == 0) { std::printf("test_hsl_selective: ALL PASS\n"); return 0; }
    std::printf("test_hsl_selective: %d FAILURES\n", g_failures);
    return 1;
}
