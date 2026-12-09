/* FD-W23c standalone test: fdit_output_sharpen CPU-reference parity (both
 * is_linear modes), error codes, NULL-mask handling, partial-overlap rejection,
 * dst==src in-place vs out-of-place exact bit parity, 0-ULP neutral paths,
 * step-edge anti-halo clamping, noise-threshold coring, 3e38f / NaN / Inf
 * safety, 0B VRAM leak and a 26MP CUDA event benchmark (< 6.5 ms). */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "fdit_output_sharpen.h"

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s @%d\n", msg, __LINE__); ++g_fail; } } while (0)
#define CU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); ++g_fail; } } while (0)

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static uint32_t bits_off(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static double cl01d(double v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static float cl01f(float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); }
static int cli(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static double dec_srgb(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
static double enc_srgb(double c) { return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055; }

/* Mirror of fd_os_chan: finite->sanitized, clamp BEFORE powf decode, decode, re-clamp. */
static double chan_ref(double c, bool lin) {
    double v = std::isfinite(c) ? c : 0.0;
    v = cl01d(v);
    if (!lin) { v = cl01d(dec_srgb(v)); }
    return v;
}

static double ss_ref(double a, double b, double x) {
    double t = cl01d((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}

/* Exact replicate-padded separable box passes with divisor exactly (2R+1). */
static void bh_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int y = 0; y < H; ++y)
        for (int j = 0; j < W; ++j) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)y * W + cli(j + k, 0, W - 1)];
            d[(size_t)y * W + j] = acc / (double)(2 * R + 1);
        }
}
static void bv_ref(const std::vector<double>& s, std::vector<double>& d, int W, int H, int R) {
    d.assign(s.size(), 0);
    for (int x = 0; x < W; ++x)
        for (int i = 0; i < H; ++i) {
            double acc = 0;
            for (int k = -R; k <= R; ++k) acc += s[(size_t)cli(i + k, 0, H - 1) * W + x];
            d[(size_t)i * W + x] = acc / (double)(2 * R + 1);
        }
}

/* Full CPU reference of the documented pipeline (mirrors the kernels exactly). */
static void cpu_ref(const std::vector<float>& src, const std::vector<float>* mask,
                    const std::vector<float>* prot, int W, int H,
                    const FditOutputSharpenConfig& c, std::vector<double>& out) {
    const size_t n = (size_t)W * H;
    const bool lin = c.is_linear != 0;
    const bool hm = c.macro_amount > 0.0f;

    std::vector<double> T(3 * n), Y(n);
    for (size_t i = 0; i < n; ++i) {
        for (int k = 0; k < 3; ++k) T[3 * i + k] = chan_ref(src[3 * i + k], lin);
        Y[i] = 0.2126 * T[3 * i] + 0.7152 * T[3 * i + 1] + 0.0722 * T[3 * i + 2];
    }

    std::vector<double> hh(n), lm(n), llm(n);
    bh_ref(Y, hh, W, H, c.micro_radius_px); bv_ref(hh, lm, W, H, c.micro_radius_px);
    if (hm) { bh_ref(Y, hh, W, H, c.macro_radius_px); bv_ref(hh, llm, W, H, c.macro_radius_px); }

    const double nt = c.noise_threshold;
    out.assign(3 * n, 0);
    for (size_t i = 0; i < n; ++i) {
        const double Yc = Y[i];
        auto core = [&](double d) {
            if (!(nt > 0)) return d;
            double u = std::fabs(d) / nt;
            if (!(u < 1)) return d;
            double s = u * u * (3.0 - 2.0 * u);
            return d * s;
        };
        double delta = c.micro_amount * core(Yc - lm[i]);
        if (hm) delta += c.macro_amount * core(Yc - llm[i]);
        delta = std::min(delta, (double)c.halo_clamp_pos);
        delta = std::max(delta, -(double)c.halo_clamp_neg);
        double ghl = 1.0 - c.highlight_rolloff * ss_ref(0.75, 1.0, Yc);
        double gsh = 1.0 - c.shadow_rolloff * ss_ref(0.25, 0.0, Yc);
        delta *= ghl * gsh;

        const double Ynew = Yc + delta;
        double w = c.opacity;
        if (mask) { double m = (*mask)[i]; m = std::isfinite(m) ? cl01d(m) : 0.0; if (c.invert_mask) m = 1.0 - m; w *= m; }
        if (prot) { double p = (*prot)[i]; p = std::isfinite(p) ? cl01d(p) : 0.0; w *= (1.0 - p); }

        const bool add_mode = (Yc < 1e-3);
        const double ratio = Ynew / std::max(Yc, 1e-6);
        for (int k = 0; k < 3; ++k) {
            const double s0 = T[3 * i + k];
            double sharp = add_mode ? (s0 + delta) : (s0 * ratio);
            double mix = cl01d(s0 + (sharp - s0) * w);
            out[3 * i + k] = lin ? mix : cl01d(enc_srgb(mix));
        }
    }
}

/* Upload helper: host vector -> fresh device buffer (never pass host pointers to kernels). */
static float* up(const std::vector<float>& h) {
    float* d = NULL;
    CU(cudaMalloc(&d, h.size() * sizeof(float)));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

int main() {
    /* ---- T1: defaults are valid, NULL-safe and produce finite output ---- */
    {
        fdit_output_sharpen_default_config(NULL);              /* NULL-safe no-op */
        FditOutputSharpenConfig c;
        std::memset(&c, 0xAB, sizeof(c));                      /* poison first */
        fdit_output_sharpen_default_config(&c);
        CHECK(c.micro_amount >= 0.0f && c.micro_amount <= 3.0f, "default micro_amount range");
        CHECK(c.micro_radius_px >= 1 && c.micro_radius_px <= 4, "default micro_radius range");
        CHECK(c.macro_amount >= 0.0f && c.macro_amount <= 2.0f, "default macro_amount range");
        CHECK(c.macro_radius_px >= 2 && c.macro_radius_px <= 12, "default macro_radius range");
        CHECK(c.noise_threshold >= 0.0f && c.noise_threshold <= 0.15f, "default noise_threshold range");
        CHECK(c.halo_clamp_pos >= 0.01f && c.halo_clamp_pos <= 0.5f, "default halo_clamp_pos range");
        CHECK(c.halo_clamp_neg >= 0.01f && c.halo_clamp_neg <= 0.5f, "default halo_clamp_neg range");
        CHECK(c.highlight_rolloff >= 0.0f && c.highlight_rolloff <= 1.0f, "default highlight_rolloff range");
        CHECK(c.shadow_rolloff >= 0.0f && c.shadow_rolloff <= 1.0f, "default shadow_rolloff range");
        CHECK(c.opacity >= 0.0f && c.opacity <= 1.0f, "default opacity range");
        CHECK(c.is_linear == 0 || c.is_linear == 1, "default is_linear");
        CHECK(c.invert_mask == 0 || c.invert_mask == 1, "default invert_mask");
        CHECK(c.reserved[0] == 0 && c.reserved[1] == 0, "default reserved zeroed");

        const int W = 16, H = 16; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), dst(n * 3);
        std::vector<double> ref;
        for (size_t i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k)
                src[3 * i + k] = (float)(((i * 37u + (size_t)k * 91u) % 251u) / 250.0);
        float* ds = up(src); float* dd = up(std::vector<float>(3 * n, 0.f));
        CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));      /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c, NULL) == 0, "defaults rc");
        CU(cudaMemcpy(dst.data(), dd, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_ref(src, NULL, NULL, W, H, c, ref);
        bool ok = true; double mae = 0;
        for (size_t i = 0; i < dst.size(); ++i) {
            if (!std::isfinite(dst[i]) || std::isnan(dst[i])) ok = false;
            mae = std::max(mae, std::fabs((double)dst[i] - ref[i]));
        }
        CHECK(ok && mae <= 3e-5, "defaults parity+finite");
        cudaFree(ds); cudaFree(dd);
    }

    /* ---- T2: NULL required args -> -1; NULL optional masks are legal ---- */
    {
        const int W = 8, H = 8; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n, 0.5f), dstv(3 * n);
        float* ds = up(src); float* dd = up(dstv);
        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);
        CHECK(fdit_output_sharpen_apply_f32(NULL, dd, NULL, NULL, W, H, &c, NULL) == -1, "null src -> -1");
        CHECK(fdit_output_sharpen_apply_f32(ds, NULL, NULL, NULL, W, H, &c, NULL) == -1, "null dst -> -1");
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, NULL, NULL) == -1, "null cfg -> -1");
        /* mask==NULL AND protect==NULL must both be accepted (skip overlap checks). */
        CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));      /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c, NULL) == 0, "null masks ok");
        /* A single non-NULL mask with NULL protect must also work. */
        std::vector<float> mk(n, 1.0f); float* dm = up(mk);
        CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));      /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, dm, NULL, W, H, &c, NULL) == 0, "mask-only ok");
        cudaFree(dm); cudaFree(ds); cudaFree(dd);
    }

    /* ---- T3: invalid dims / misalignment / out-of-range cfg -> -2 ---- */
    {
        const int W = 8, H = 8; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n, 0.5f), dstv(3 * n);
        float* ds = up(src); float* dd = up(dstv);
        FditOutputSharpenConfig base; fdit_output_sharpen_default_config(&base);

        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, 0, H, &base, NULL) == -2, "width 0 -> -2");
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, -5, &base, NULL) == -2, "height<0 -> -2");

        /* Misaligned device pointers (<4B rejected). */
        const float* bad_s = reinterpret_cast<const float*>(reinterpret_cast<char*>(ds) + 1);
        float* bad_d = reinterpret_cast<float*>(reinterpret_cast<char*>(dd) + 1);
        CHECK(fdit_output_sharpen_apply_f32(bad_s, dd, NULL, NULL, W, H, &base, NULL) == -2, "misaligned src -> -2");
        CHECK(fdit_output_sharpen_apply_f32(ds, bad_d, NULL, NULL, W, H, &base, NULL) == -2, "misaligned dst -> -2");
        const FditOutputSharpenConfig* bad_c = reinterpret_cast<const FditOutputSharpenConfig*>(
            reinterpret_cast<const char*>(&base) + 1);       /* valid contents, misaligned address */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, bad_c, NULL) == -2, "misaligned cfg -> -2");

        /* Out-of-range / non-finite config fields each rejected. */
        auto chk = [&](const char* nm, void (*mut)(FditOutputSharpenConfig*)) {
            FditOutputSharpenConfig c = base; mut(&c);
            if (fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c, NULL) != -2) {
                std::printf("FAIL cfg reject %s @%d\n", nm, __LINE__); ++g_fail;
            }
        };
        chk("micro_amount hi", [](FditOutputSharpenConfig* c) { c->micro_amount = 3.5f; });
        chk("micro_amount nan", [](FditOutputSharpenConfig* c) { c->micro_amount = NAN; });
        chk("micro_radius lo", [](FditOutputSharpenConfig* c) { c->micro_radius_px = 0; });
        chk("micro_radius hi", [](FditOutputSharpenConfig* c) { c->micro_radius_px = 5; });
        chk("macro_amount hi", [](FditOutputSharpenConfig* c) { c->macro_amount = 2.5f; });
        chk("macro_radius lo", [](FditOutputSharpenConfig* c) { c->macro_radius_px = 1; });
        chk("macro_radius hi", [](FditOutputSharpenConfig* c) { c->macro_radius_px = 13; });
        chk("noise_threshold hi", [](FditOutputSharpenConfig* c) { c->noise_threshold = 0.2f; });
        chk("halo_clamp_pos lo", [](FditOutputSharpenConfig* c) { c->halo_clamp_pos = 0.005f; });
        chk("halo_clamp_neg hi", [](FditOutputSharpenConfig* c) { c->halo_clamp_neg = 0.6f; });
        chk("highlight_rolloff hi", [](FditOutputSharpenConfig* c) { c->highlight_rolloff = 1.2f; });
        chk("shadow_rolloff lo", [](FditOutputSharpenConfig* c) { c->shadow_rolloff = -0.1f; });
        chk("opacity hi", [](FditOutputSharpenConfig* c) { c->opacity = 1.5f; });
        chk("is_linear bad", [](FditOutputSharpenConfig* c) { c->is_linear = 2; });
        chk("invert_mask bad", [](FditOutputSharpenConfig* c) { c->invert_mask = -1; });

        cudaFree(ds); cudaFree(dd);
    }

    /* ---- T4: partial overlap rejection; exact dst==src allowed ---- */
    {
        const int W = 16, H = 16; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), dstv(3 * n), mk(n, 1.0f);
        for (size_t i = 0; i < n; ++i) src[3 * i] = (float)((i % 97) / 96.0);
        float* ds = up(src); float* dd = up(dstv); float* dm = up(mk);
        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);

        /* Partial src/dst overlap rejected: ONE allocation holds both ranges so
         * neither pointer can OOB its own buffer; dst starts n floats into src's
         * range -> genuine partial overlap -> -2 before any kernel launch. */
        {
            std::vector<float> hb(6 * n);
            std::memcpy(hb.data(), src.data(), 3 * n * sizeof(float));
            float* dbuf = up(hb);
            CHECK(fdit_output_sharpen_apply_f32(dbuf, dbuf + n, NULL, NULL, W, H, &c, NULL) == -2,
                  "partial overlap -> -2");
            cudaFree(dbuf);
        }
        /* Mask overlapping src / protect overlapping dst rejected. */
        const float* mask_in_src = reinterpret_cast<const float*>(ds);   /* full alias of src */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, mask_in_src, NULL, W, H, &c, NULL) == -2, "mask-vs-src -> -2");
        float* prot_in_dst = dd + n;                                      /* inside dst range */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, prot_in_dst, W, H, &c, NULL) == -2, "protect-vs-dst -> -2");
        /* Exact in-place aliasing is legal. */
        CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));                  /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, ds, dm, NULL, W, H, &c, NULL) == 0, "in-place rc");

        cudaFree(dm); cudaFree(ds); cudaFree(dd);
    }

    /* ---- T5: neutral fast paths are 0-ULP bit-exact (guarded by dst!=src) ---- */
    {
        const int W = 32, H = 16; size_t n = (size_t)W * H;
        /* Tricky bit patterns: NaN payloads, Inf, max-float, signed zeros. */
        static const uint32_t pat[] = { 0x3f800000u, 0x7fc0deadu, 0x7f800000u, 0xff800000u,
                                        0x7f7fffffu, 0x00400000u, 0xbf800000u, 0x80000000u };
        std::vector<float> src(3 * n), dstv(3 * n);
        for (size_t i = 0; i < 3 * n; ++i) { float f; uint32_t u = pat[i % 8]; std::memcpy(&f, &u, 4); src[i] = f; }
        float* ds = up(src); float* dd = up(dstv);
        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);

        auto check_bits = [&](const char* nm) {
            std::vector<float> got(dstv.size());
            CU(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = true;
            for (size_t i = 0; i < got.size(); ++i) if (bits_off(got[i]) != bits_off(src[i])) ok = false;
            /* Bit comparison already proves NaN payloads / signed zeros survived 0-ULP. */
            CHECK(ok, nm);
        };

        /* opacity == 0 -> exact passthrough. */
        FditOutputSharpenConfig c1 = c; c1.opacity = 0.0f;
        CU(cudaMemset(dd, 0x7f, dstv.size() * sizeof(float)));           /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c1, NULL) == 0, "opacity=0 rc");
        check_bits("opacity=0 0-ULP");

        /* micro==macro==0 with full opacity -> exact passthrough. */
        FditOutputSharpenConfig c2 = c; c2.micro_amount = 0.0f; c2.macro_amount = 0.0f;
        CU(cudaMemset(dd, 0x7f, dstv.size() * sizeof(float)));           /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c2, NULL) == 0, "zero amounts rc");
        check_bits("zero-amounts 0-ULP");

        /* In-place neutral: nothing written at all (if(dst!=src) guard). */
        CU(cudaMemset(dd, 0x7f, dstv.size() * sizeof(float)));           /* poison scratch buffer */
        CHECK(fdit_output_sharpen_apply_f32(ds, ds, NULL, NULL, W, H, &c1, NULL) == 0, "in-place neutral rc");
        std::vector<float> back(3 * n);
        CU(cudaMemcpy(back.data(), ds, back.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool same = true;
        for (size_t i = 0; i < back.size(); ++i) if (bits_off(back[i]) != bits_off(src[i])) same = false;
        CHECK(same, "in-place neutral untouched");

        cudaFree(ds); cudaFree(dd);
    }

    /* ---- T6: in-place vs out-of-place exact bit parity (non-neutral cfg) ---- */
    {
        const int W = 96, H = 64; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), mk(n);
        for (size_t i = 0; i < n; ++i) {
            double x = (double)(i % W) / (double)(W - 1), y = (double)(i / W) / (double)(H - 1);
            src[3 * i + 0] = cl01f((float)(0.5 + 0.4 * std::sin(x * 9.1)));
            src[3 * i + 1] = cl01f((float)(0.5 + 0.4 * std::sin(y * 7.3)));
            src[3 * i + 2] = cl01f((float)((i * 13u) % 251u) / 250.0);
            mk[i] = cl01f((float)(((i * 29u) % 199u) / 198.0));
        }
        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);
        c.micro_amount = 1.4f; c.macro_amount = 0.9f; c.noise_threshold = 0.02f;

        float* dsA = up(src); float* dA = up(std::vector<float>(3 * n)); float* dmA = up(mk);
        float* dsB = up(src);                                     /* identical contents */
        CU(cudaMemset(dA, 0x7f, 3 * n * sizeof(float)));          /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(dsA, dA, dmA, NULL, W, H, &c, NULL) == 0, "out-of-place rc");
        CHECK(fdit_output_sharpen_apply_f32(dsB, dsB, dmA, NULL, W, H, &c, NULL) == 0, "in-place rc");

        std::vector<float> oA(3 * n), oB(3 * n);
        CU(cudaMemcpy(oA.data(), dA, oA.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(oB.data(), dsB, oB.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool bitpar = true;
        for (size_t i = 0; i < oA.size(); ++i) if (bits_off(oA[i]) != bits_off(oB[i])) bitpar = false;
        CHECK(bitpar && !std::isnan(oA[n]), "in-place/out-of-place bit parity");

        cudaFree(dmA); cudaFree(dsA); cudaFree(dA); cudaFree(dsB);
    }

    /* ---- T7: step-edge halo clamping — overshoot <= halo_clamp_pos/neg ---- */
    {
        const int W = 64, H = 64; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), dstv(3 * n);
        for (size_t i = 0; i < n; ++i) {
            float v = ((int)(i % W) < W / 2) ? 0.25f : 0.85f;     /* hard vertical step edge */
            src[3 * i] = src[3 * i + 1] = src[3 * i + 2] = v;
        }
        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);
        c.is_linear = 1;                       /* linear mode: luma is the channel dot directly */
        c.micro_amount = 3.0f; c.micro_radius_px = 2;
        c.macro_amount = 2.0f; c.macro_radius_px = 4;
        c.noise_threshold = 0.0f;              /* coring off so the clamp is what binds */
        c.halo_clamp_pos = 0.05f; c.halo_clamp_neg = 0.05f;
        c.highlight_rolloff = 0.0f; c.shadow_rolloff = 0.0f;   /* isolate the clamp */

        float* ds = up(src); float* dd = up(dstv);
        CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));          /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c, NULL) == 0, "halo rc");
        std::vector<float> out(dstv.size());
        CU(cudaMemcpy(out.data(), dd, out.size() * sizeof(float), cudaMemcpyDeviceToHost));

        /* Per-pixel windowed bound: Y_out must stay within [lo-clamp-tol, hi+clamp+tol]
         * where lo/hi are source-luma extrema over a window covering both blur radii. */
        const int Rw = c.micro_radius_px + c.macro_radius_px + 2;
        const double tol = 3e-3;
        bool bounded = true; double maxOvershoot = -1e9, maxUndershoot = 1e9;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                double Yo = 0.2126 * out[3 * i] + 0.7152 * out[3 * i + 1] + 0.0722 * out[3 * i + 2];
                if (!std::isfinite(Yo) || std::isnan(Yo)) { bounded = false; continue; }
                double lo = 1e9, hi = -1e9;
                for (int dy = -Rw; dy <= Rw; ++dy)
                    for (int dx = -Rw; dx <= Rw; ++dx) {
                        size_t j = (size_t)cli(y + dy, 0, H - 1) * W + cli(x + dx, 0, W - 1);
                        double Ys = src[3 * j];                   /* gray source: luma == value */
                        lo = std::min(lo, Ys); hi = std::max(hi, Ys);
                    }
                if (Yo > hi + c.halo_clamp_pos + tol || Yo < lo - c.halo_clamp_neg - tol) bounded = false;
                maxOvershoot = std::max(maxOvershoot, Yo - hi);
                maxUndershoot = std::min(maxUndershoot, Yo - lo);
            }
        CHECK(bounded, "halo clamp bounds hold everywhere");
        /* The sharpening must actually ring past BOTH sides of the step, but only up to clamp. */
        CHECK(maxOvershoot > 0.01 && maxOvershoot <= c.halo_clamp_pos + tol, "positive overshoot clamped");
        CHECK(maxUndershoot < -0.01 && maxUndershoot >= -(double)c.halo_clamp_neg - tol, "negative overshoot clamped");

        cudaFree(ds); cudaFree(dd);
    }

    /* ---- T8: noise-threshold coring on a smooth gradient suppresses detail ---- */
    {
        const int W = 128, H = 32; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), dstv(3 * n);
        const double A = 0.01;                                    /* spike amplitude << nt */
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                size_t i = (size_t)y * W + x;
                double b = 0.1 + 0.7 * ((double)x / (double)(W - 1));   /* smooth gradient */
                double v = b + (((x % 7) == 3) ? A : 0.0);               /* isolated spikes */
                src[3 * i] = src[3 * i + 1] = src[3 * i + 2] = cl01f((float)v);
            }
        FditOutputSharpenConfig base; fdit_output_sharpen_default_config(&base);
        base.is_linear = 1; base.micro_amount = 3.0f; base.micro_radius_px = 2;
        base.macro_amount = 0.0f; base.macro_radius_px = 4;      /* macro disabled */
        base.halo_clamp_pos = 0.5f; base.halo_clamp_neg = 0.5f; /* clamp never binds */
        base.highlight_rolloff = 0.0f; base.shadow_rolloff = 0.0f;

        auto run_and_dev = [&](FditOutputSharpenConfig c, double& dev) {
            float* ds = up(src); float* dd = up(std::vector<float>(3 * n));
            CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));      /* poison before run */
            CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &c, NULL) == 0, "coring rc");
            std::vector<float> out(dstv.size());
            CU(cudaMemcpy(out.data(), dd, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            dev = 0; bool ok = true;
            for (int y = 2; y < H - 2; ++y)                       /* interior only */
                for (int x = 6; x < W - 6; ++x) {
                    size_t i = (size_t)y * W + x;
                    double Yo = out[3 * i];                       /* gray in linear mode */
                    if (!std::isfinite(Yo) || std::isnan(Yo)) ok = false;
                    /* Deviation of the OUTPUT from the INPUT: coring must shrink it. */
                    dev = std::max(dev, std::fabs(Yo - (double)src[3 * i]));
                }
            CHECK(ok, "coring finite");
            cudaFree(ds); cudaFree(dd);
        };

        FditOutputSharpenConfig cc = base; cc.noise_threshold = 0.15f;   /* strong coring */
        FditOutputSharpenConfig cu2 = base; cu2.noise_threshold = 0.0f;  /* no coring */
        double dev_cored = -1, dev_uncored = -1;
        run_and_dev(cc, dev_cored);
        run_and_dev(cu2, dev_uncored);
        CHECK(dev_cored >= 0 && dev_uncored >= 0 && !std::isnan(dev_cored) && !std::isnan(dev_uncored), "coring measured");
        CHECK(dev_cored < dev_uncored && dev_cored < 4e-3 && dev_uncored > 6e-3, "coring suppresses detail");

        /* Both variants must still match the CPU reference exactly within tolerance. */
        std::vector<double> ref;
        cpu_ref(src, NULL, NULL, W, H, cc, ref);
        {   /* re-run cored variant and compare against reference */
            float* ds = up(src); float* dd = up(std::vector<float>(3 * n));
            CU(cudaMemset(dd, 0x7f, 3 * n * sizeof(float)));      /* poison before run */
            CHECK(fdit_output_sharpen_apply_f32(ds, dd, NULL, NULL, W, H, &cc, NULL) == 0, "coring parity rc");
            std::vector<float> out(dstv.size());
            CU(cudaMemcpy(out.data(), dd, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double mae = 0; bool ok = true;
            for (size_t i = 0; i < out.size(); ++i) {
                if (!std::isfinite(out[i]) || std::isnan(out[i])) ok = false;
                mae = std::max(mae, std::fabs((double)out[i] - ref[i]));
            }
            CHECK(ok && mae <= 3e-5 && !std::isnan(mae), "coring vs cpu-ref parity");
            cudaFree(ds); cudaFree(dd);
        }
    }

    /* ---- T9: full parity vs CPU reference in BOTH is_linear modes (with masks) ---- */
    {
        const int W = 96, H = 64; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), mk(n), pt(n), dstv(3 * n);
        for (size_t i = 0; i < n; ++i) {
            double x = (double)(i % W) / (double)(W - 1), y = (double)(i / W) / (double)(H - 1);
            src[3 * i + 0] = cl01f((float)(0.55 + 0.45 * std::sin(x * 11.0)));
            src[3 * i + 1] = cl01f((float)(0.45 + 0.5 * std::cos(y * 8.0)));
            src[3 * i + 2] = cl01f((float)((i * 53u) % 251u) / 250.0);
            mk[i] = cl01f((float)(((i * 31u) % 211u) / 210.0));
            pt[i] = ((i % 11) == 0) ? 1.0f : ((i % 7) == 0 ? NAN : 0.0f);   /* protect + NaN entry */
        }
        mk[5] = NAN;                                               /* non-finite mask entry */

        float* ds = up(src); float* dm = up(mk); float* dp = up(pt); float* dd = up(dstv);
        cudaStream_t st; CU(cudaStreamCreate(&st));

        auto parity = [&](FditOutputSharpenConfig c, const char* nm) {
            std::vector<double> ref; cpu_ref(src, &mk, &pt, W, H, c, ref);
            CU(cudaMemset(dd, 0x7f, dstv.size() * sizeof(float))); /* poison before run */
            CHECK(fdit_output_sharpen_apply_f32(ds, dd, dm, dp, W, H, &c, st) == 0, nm);
            CU(cudaStreamSynchronize(st));
            std::vector<float> got(dstv.size());
            CU(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double mae = 0; bool ok = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i]) || std::isnan(got[i])) ok = false;
                mae = std::max(mae, std::fabs((double)got[i] - ref[i]));
            }
            CHECK(ok && mae <= 3e-5 && !std::isnan(mae), nm);
        };

        FditOutputSharpenConfig base; fdit_output_sharpen_default_config(&base);
        base.invert_mask = 0; parity(base, "parity defaults sRGB");
        FditOutputSharpenConfig lin = base; lin.is_linear = 1; parity(lin, "parity defaults linear");
        FditOutputSharpenConfig strong = base;
        strong.micro_amount = 2.2f; strong.macro_amount = 1.6f; strong.noise_threshold = 0.05f;
        strong.halo_clamp_pos = 0.2f; strong.halo_clamp_neg = 0.08f; strong.invert_mask = 1;
        parity(strong, "parity strong sRGB");
        FditOutputSharpenConfig lin2 = strong; lin2.is_linear = 1; parity(lin2, "parity strong linear");

        cudaStreamDestroy(st);
        cudaFree(ds); cudaFree(dm); cudaFree(dp); cudaFree(dd);
    }

    /* ---- T10: 3e38f / NaN / Inf source & mask safety ---- */
    {
        const int W = 64, H = 32; size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), mk(n), pt(n), dstv(3 * n);
        static const float nasty[] = { 3e38f, NAN, INFINITY, -INFINITY, -3e38f };
        for (size_t i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) src[3 * i + k] = ((i + (size_t)k) % 97 == 0) ? nasty[(i + k) % 5]
                                                                                      : cl01f((float)((i * 17u + k) % 251u) / 250.0);
            mk[i] = ((i % 13) == 0) ? nasty[i % 5] : cl01f((float)((i * 41u) % 199u) / 198.0);
            pt[i] = ((i % 17) == 0) ? INFINITY : ((i % 5) == 0 ? NAN : cl01f((float)((i % 3) == 0 ? 1.0 : 0.0)));
        }
        float* ds = up(src); float* dm = up(mk); float* dp = up(pt); float* dd = up(dstv);

        auto safe_run = [&](FditOutputSharpenConfig c, const char* nm) {
            std::vector<double> ref; cpu_ref(src, &mk, &pt, W, H, c, ref);
            CU(cudaMemset(dd, 0x7f, dstv.size() * sizeof(float))); /* poison before run */
            CHECK(fdit_output_sharpen_apply_f32(ds, dd, dm, dp, W, H, &c, NULL) == 0, nm);
            std::vector<float> got(dstv.size());
            CU(cudaMemcpy(got.data(), dd, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool ok = true; double mae = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i]) || std::isnan(got[i])) ok = false;   /* never NaN/Inf out */
                mae = std::max(mae, std::fabs((double)got[i] - ref[i]));
            }
            CHECK(ok && mae <= 3e-5 && !std::isnan(mae), nm);
        };

        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);
        safe_run(c, "nasty sRGB");
        c.is_linear = 1; safe_run(c, "nasty linear");

        cudaFree(ds); cudaFree(dm); cudaFree(dp); cudaFree(dd);
    }

    /* ---- T11: 26MP benchmark (< 6.5 ms) + strict 0B VRAM leak check ---- */
    {
        const int W = 6784, H = 3840;                 /* ~26.05 MP */
        const size_t n = (size_t)W * H;
        std::vector<float> src(3 * n), mk(n);
        for (size_t i = 0; i < n; ++i) {              /* cheap deterministic pattern */
            unsigned x = (unsigned)(i % (size_t)W), y = (unsigned)(i / (size_t)W);
            src[3 * i + 0] = (float)((x * 13u + y * 7u) & 255u) / 255.0f;
            src[3 * i + 1] = (float)((x * 29u + y * 53u) & 255u) / 255.0f;
            src[3 * i + 2] = (float)((x * 97u + y * 19u) & 255u) / 255.0f;
            mk[i] = (float)((x + y) & 255u) / 255.0f;
        }
        float* ds = NULL; float* dd = NULL; float* dm = NULL;
        CU(cudaMalloc(&ds, src.size() * sizeof(float)));
        CU(cudaMalloc(&dd, src.size() * sizeof(float)));
        CU(cudaMalloc(&dm, mk.size() * sizeof(float)));
        CU(cudaMemcpy(ds, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dm, mk.data(), mk.size() * sizeof(float), cudaMemcpyHostToDevice));

        FditOutputSharpenConfig c; fdit_output_sharpen_default_config(&c);
        cudaEvent_t t0, t1; CU(cudaEventCreate(&t0)); CU(cudaEventCreate(&t1));

        struct CycleResult { double ms; long long delta; };
        auto cycle = [&](bool timed) -> CycleResult {
            CycleResult r{ -1.0, 0 };
            CU(cudaMemset(dd, 0x7f, src.size() * sizeof(float))); /* poison before run */
            if (timed) {
                CU(cudaEventRecord(t0));
                int rc = fdit_output_sharpen_apply_f32(ds, dd, dm, NULL, W, H, &c, NULL);
                CU(cudaEventRecord(t1));
                CHECK(rc == 0, "26MP rc timed");
                CU(cudaEventSynchronize(t1));
                float fms = 0.f; CU(cudaEventElapsedTime(&fms, t0, t1));
                r.ms = (double)fms;
            } else {
                CHECK(fdit_output_sharpen_apply_f32(ds, dd, dm, NULL, W, H, &c, NULL) == 0, "26MP rc warm");
            }
            CU(cudaDeviceSynchronize());
            size_t fa = 0, tot = 0; CU(cudaMemGetInfo(&fa, &tot));   /* after free+sync */
            r.delta = (long long)fa;                                  /* caller compares to fb */
            return r;
        };

        cycle(false);                                               /* warm up once first */
        size_t fb = 0, tot = 0; CU(cudaMemGetInfo(&fb, &tot));      /* baseline AFTER warmup */

        double worst_ms = 0.0; bool leaks = false;
        for (int cyc = 0; cyc < 3; ++cyc) {                         /* 3 repeated cycles */
            CycleResult r = cycle(true);
            if (r.ms > worst_ms) worst_ms = r.ms;
            if ((long long)r.delta != (long long)fb) leaks = true;  /* delta == 0 every cycle */
        }
        CHECK(!leaks && !std::isnan(worst_ms), "26MP vram delta==0 across cycles");
        std::printf("26MP worst latency %.2f ms\n", worst_ms);
        CHECK(worst_ms < 6.5 && !std::isnan(worst_ms), "26MP latency bound");

        cudaEventDestroy(t0); cudaEventDestroy(t1);

        /* Teardown baseline sampled AFTER freeing the 26MP test buffers; then a
         * small steady-state call must allocate NOTHING new (alloc-once scratch
         * cache hit) -> delta == 0 proves zero residual allocation at teardown. */
        cudaFree(ds); cudaFree(dd); cudaFree(dm);
        CU(cudaDeviceSynchronize());
        size_t fb2 = 0, tot2 = 0; CU(cudaMemGetInfo(&fb2, &tot2));

        const int SW = 64, SH = 64; size_t sn = (size_t)SW * SH;
        std::vector<float> ssrc(3 * sn), sdst(3 * sn), smk(sn);
        for (size_t i = 0; i < sn; ++i) { ssrc[3*i] = 0.5f; ssrc[3*i+1] = 0.4f; ssrc[3*i+2] = 0.6f; smk[i] = 1.0f; }
        float* sds = up(ssrc); float* sdd = up(sdst); float* sdm = up(smk);
        FditOutputSharpenConfig sc; fdit_output_sharpen_default_config(&sc);
        CU(cudaMemset(sdd, 0x7f, sdst.size() * sizeof(float)));   /* poison before run */
        CHECK(fdit_output_sharpen_apply_f32(sds, sdd, sdm, NULL, SW, SH, &sc, NULL) == 0, "steady rc");
        cudaFree(sds); cudaFree(sdd); cudaFree(sdm);
        CU(cudaDeviceSynchronize());
        size_t fa = 0; CU(cudaMemGetInfo(&fa, &tot2));
        CHECK((long long)fa == (long long)fb2 && !std::isnan(worst_ms), "steady-state vram delta==0");
    }

    std::printf(g_fail == 0 ? "PASS fdit_output_sharpen\n" : "FAIL fdit_output_sharpen\n");
    return g_fail == 0 ? 0 : 1;
}
