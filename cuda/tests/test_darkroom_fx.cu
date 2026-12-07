/*
 * Copyright 2026 Ferrite-DiT Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase S1-a Standalone Verification & Benchmark Suite:
 *   - Identity passthrough, sRGB roundtrip, Oklab roundtrip, invalid-arg guards
 *   - 3-band Oklab frequency separation + bokeh=0.0 mask isolation
 *   - Fitzpatrick I-VI Weber-bounded Oklab L-only grain (L=0.22..0.96, zero chroma, strip bit-exact)
 *   - Linear-light Black Pro-Mist bloom + red-layer spectral halation (pre-tonemap)
 *   - All 6 calibrated film stocks (AgX Neutral, Portra 400, Vision3 250D/500T, Provia 100F, Tri-X 400)
 *   - Adobe .cube 3D LUT parser (17/33/65 + custom domain + comments + error cases) & tetrahedral GPU eval
 *   - Zero-dep 16-bit Half OpenEXR v2 scanline writer + streaming writer + 8K (7680x4320) bit-exact readback
 *   - Automated anti-plastic rubric (synthetic 1/f^2.18 FFT slope verification + CIEDE2000 + band deltas)
 *   - 2x repeat bit-exact determinism & [0, 0, 0] B VRAM leak check
 *   - RTX 5060 Ti median-of-20 latency benchmark: 1K, 2K, 4K, and 8K row-strip (<150 MiB VRAM)
 *   - Optional real-image runner: --real-ppm <in.ppm> <out_dir>
 */
#ifndef NOMINMAX
  #define NOMINMAX
#endif
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
  #define _CRT_SECURE_NO_WARNINGS
#endif

#include "fdit_darkroom_fx.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

static std::string temp_path(const char* name) {
#if defined(_WIN32)
    const char* dir = std::getenv("TEMP");
    if (!dir || !dir[0]) dir = std::getenv("TMP");
    if (!dir || !dir[0]) dir = ".";
    std::string out(dir);
    if (!out.empty() && out.back() != '\\' && out.back() != '/') out.push_back('\\');
    out += name;
    return out;
#else
    return std::string("/tmp/") + name;
#endif
}

#define CHECK(cond, ...)                                           \
    do {                                                           \
        if (!(cond)) {                                             \
            std::printf("FAIL: ");                                 \
            std::printf(__VA_ARGS__);                              \
            std::printf("\n");                                     \
            ++g_fail;                                              \
        }                                                          \
    } while (0)

#define CK_CUDA(call, msg)                                         \
    do {                                                           \
        cudaError_t _e = (call);                                   \
        if (_e != cudaSuccess) {                                   \
            std::printf("FAIL CUDA [%s]: %s\n", (msg),             \
                        cudaGetErrorString(_e));                   \
            ++g_fail;                                              \
        }                                                          \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1u) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uniform() { return static_cast<float>(static_cast<double>(next() >> 11) / 9007199254740992.0); }
    float gauss() {
        float u1 = std::max(uniform(), 1e-7f);
        float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

static inline float3 rgb_to_oklab_cpu(float r, float g, float b) {
    float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    float l_ = std::cbrt(l), m_ = std::cbrt(m), s_ = std::cbrt(s);
    return make_float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

static inline float3 oklab_to_rgb_cpu(float L, float a, float b) {
    float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    return make_float3(
         4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

/* Simple 1D FFT helper for generating synthetic exact 1/f^beta test texture. */
static void fft1d_dir(std::vector<double>& re, std::vector<double>& im, size_t n, bool inverse) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * pi / static_cast<double>(len);
        double wr0 = std::cos(ang), wi0 = std::sin(ang);
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (size_t j = 0; j < len / 2; ++j) {
                size_t u = i + j, v = u + len / 2;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                double nwr = wr * wr0 - wi * wi0;
                wi = wr * wi0 + wi * wr0; wr = nwr;
            }
        }
    }
    if (inverse) {
        for (size_t i = 0; i < n; ++i) { re[i] /= static_cast<double>(n); im[i] /= static_cast<double>(n); }
    }
}

static bool write_affine_cube(const char* path, int N,
                              const float dmin[3], const float dmax[3],
                              const float mat[3][3], const float bias[3]) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fprintf(fp, "# Synthetic Ferrite-DiT test 3D LUT\n");
    std::fprintf(fp, "TITLE \"Test Affine %d\"\n", N);
    std::fprintf(fp, "LUT_3D_SIZE %d\n", N);
    std::fprintf(fp, "DOMAIN_MIN %.6f %.6f %.6f\n", dmin[0], dmin[1], dmin[2]);
    std::fprintf(fp, "DOMAIN_MAX %.6f %.6f %.6f\n\n", dmax[0], dmax[1], dmax[2]);
    for (int b = 0; b < N; ++b) {
        float fb = dmin[2] + (dmax[2] - dmin[2]) * (static_cast<float>(b) / static_cast<float>(N - 1));
        for (int g = 0; g < N; ++g) {
            float fg = dmin[1] + (dmax[1] - dmin[1]) * (static_cast<float>(g) / static_cast<float>(N - 1));
            for (int r = 0; r < N; ++r) {
                float fr = dmin[0] + (dmax[0] - dmin[0]) * (static_cast<float>(r) / static_cast<float>(N - 1));
                float or_ = mat[0][0] * fr + mat[0][1] * fg + mat[0][2] * fb + bias[0];
                float og_ = mat[1][0] * fr + mat[1][1] * fg + mat[1][2] * fb + bias[1];
                float ob_ = mat[2][0] * fr + mat[2][1] * fg + mat[2][2] * fb + bias[2];
                std::fprintf(fp, "%.7f %.7f %.7f\n", or_, og_, ob_);
            }
        }
    }
    std::fclose(fp);
    return true;
}

static void test_identity_and_args() {
    const int32_t W = 131, H = 97; /* odd dimensions! */
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    Rng rng(101);
    std::vector<float> hin(n), hout(n, -9.0f);
    for (size_t i = 0; i < n; ++i) hin[i] = rng.uniform() * 1.4f;

    float *din = nullptr, *dout = nullptr;
    void* dws = nullptr;
    const size_t wsb = fdit_darkroom_ws_bytes(W, H);
    CK_CUDA(cudaMalloc(&din, n * sizeof(float)), "id malloc in");
    CK_CUDA(cudaMalloc(&dout, n * sizeof(float)), "id malloc out");
    CK_CUDA(cudaMalloc(&dws, wsb), "id malloc ws");
    CK_CUDA(cudaMemcpy(din, hin.data(), n * sizeof(float), cudaMemcpyHostToDevice), "id h2d");

    /* Identity passthrough */
    fdit_darkroom_params_t id = fdit_darkroom_identity_params();
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &id, nullptr, 0, nullptr), "id f32");
    CK_CUDA(cudaMemcpy(hout.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost), "id d2h");
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(hin[i] - hout[i]));
    CHECK(max_err == 0.0f, "identity f32 max_err=%.3e", max_err);

    /* Studio (0, 0, 0) also produces exact identity */
    fdit_darkroom_params_t z0 = fdit_darkroom_params_from_studio(0.0f, 0.0f, 0.0f, FDIT_STOCK_PORTRA_400);
    CK_CUDA(cudaMemset(dout, 0x7F, n * sizeof(float)), "poison");
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &z0, dws, wsb, nullptr), "studio0");
    CK_CUDA(cudaMemcpy(hout.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost), "studio0 d2h");
    max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(hin[i] - hout[i]));
    CHECK(max_err < 1e-4f, "studio(0,0,0) max_err=%.3e", max_err);

    /* Force full Oklab roundtrip (tiny high_boost=1e-7f) */
    fdit_darkroom_params_t okp = id;
    okp.high_boost = 1e-7f;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &okp, dws, wsb, nullptr), "oklab rt");
    CK_CUDA(cudaMemcpy(hout.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost), "oklab d2h");
    float ok_err = 0.0f;
    for (size_t i = 0; i < n; ++i) ok_err = std::max(ok_err, std::fabs(hin[i] - hout[i]));
    CHECK(ok_err < 1e-4f, "Oklab roundtrip max_err=%.3e >= 1e-4", ok_err);

    /* sRGB -> Linear -> sRGB roundtrip */
    std::vector<float> srgb_in(n);
    for (size_t i = 0; i < n; ++i) srgb_in[i] = rng.uniform();
    CK_CUDA(cudaMemcpy(din, srgb_in.data(), n * sizeof(float), cudaMemcpyHostToDevice), "srgb h2d");
    fdit_darkroom_params_t p_s2l = id; p_s2l.input_is_srgb = 1; p_s2l.output_is_srgb = 0;
    fdit_darkroom_params_t p_l2s = id; p_l2s.input_is_srgb = 0; p_l2s.output_is_srgb = 1;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p_s2l, nullptr, 0, nullptr), "s2l");
    CK_CUDA(fdit_darkroom_apply_f32(dout, din, nullptr, W, H, 0, 0, H, &p_l2s, nullptr, 0, nullptr), "l2s");
    CK_CUDA(cudaMemcpy(hout.data(), din, n * sizeof(float), cudaMemcpyDeviceToHost), "l2s d2h");
    float srgb_err = 0.0f;
    for (size_t i = 0; i < n; ++i) srgb_err = std::max(srgb_err, std::fabs(srgb_in[i] - hout[i]));
    CHECK(srgb_err < 1e-4f, "sRGB roundtrip max_err=%.3e >= 1e-4", srgb_err);

    /* FP16 identity */
    std::vector<uint16_t> h16_in(n), h16_out(n, 0u);
    for (size_t i = 0; i < n; ++i) h16_in[i] = fdit_f32_to_f16_bits(hin[i]);
    uint16_t *d16_in = nullptr, *d16_out = nullptr;
    CK_CUDA(cudaMalloc(&d16_in, n * 2u), "f16 in");
    CK_CUDA(cudaMalloc(&d16_out, n * 2u), "f16 out");
    CK_CUDA(cudaMemcpy(d16_in, h16_in.data(), n * 2u, cudaMemcpyHostToDevice), "f16 h2d");
    CK_CUDA(fdit_darkroom_apply_f16(d16_in, d16_out, nullptr, W, H, 0, 0, H, &id, nullptr, 0, nullptr), "f16 id");
    CK_CUDA(cudaMemcpy(h16_out.data(), d16_out, n * 2u, cudaMemcpyDeviceToHost), "f16 d2h");
    CHECK(std::memcmp(h16_in.data(), h16_out.data(), n * 2u) == 0, "FP16 identity mismatch");

    /* Invalid-arg checks */
    fdit_darkroom_params_t def = fdit_darkroom_default_params();
    CHECK(fdit_darkroom_ws_bytes(0, 10) == 0u && fdit_darkroom_ws_bytes(10, -1) == 0u, "ws_bytes guard");
    CHECK(fdit_darkroom_apply_f32(nullptr, dout, nullptr, W, H, 0, 0, H, &def, dws, wsb, nullptr) == cudaErrorInvalidValue, "null in");
    CHECK(fdit_darkroom_apply_f32(din, nullptr, nullptr, W, H, 0, 0, H, &def, dws, wsb, nullptr) == cudaErrorInvalidValue, "null out");
    CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, nullptr, dws, wsb, nullptr) == cudaErrorInvalidValue, "null params");
    CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &def, dws, 16u, nullptr) == cudaErrorInvalidValue, "small ws");
    CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &def, static_cast<uint8_t*>(dws) + 4, wsb, nullptr) == cudaErrorInvalidValue, "unaligned ws");
    CHECK(fdit_darkroom_apply_f32(din, din, nullptr, W, H, 0, 1, H - 1, &def, dws, wsb, nullptr) == cudaErrorInvalidValue, "inplace substrip");
    fdit_darkroom_params_t bad_st = def; bad_st.film_stock = 99;
    CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &bad_st, dws, wsb, nullptr) == cudaErrorInvalidValue, "bad stock");
    CK_CUDA(cudaGetLastError(), "no sticky error");

    std::printf("[PASS] identity & args: id_err=0, oklab_rt=%.2e, srgb_rt=%.2e\n", ok_err, srgb_err);
    cudaFree(d16_in); cudaFree(d16_out); cudaFree(din); cudaFree(dout); cudaFree(dws);
}

static void test_freq_sep_and_mask() {
    const int32_t W = 256, H = 256;
    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<float> hin(npix * 3u), hmask(npix), hout(npix * 3u);
    const float pi = 3.14159265358979323846f;
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            float low  = 0.25f + 0.05f * std::sin(2.0f * pi * x / 96.0f);
            float mid  = 0.03f * std::sin(2.0f * pi * x / 12.0f) * std::cos(2.0f * pi * y / 12.0f);
            float high = 0.015f * (((x ^ y) & 1) ? 1.0f : -1.0f);
            float v = low + mid + high;
            size_t i = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
            hin[i * 3 + 0] = v * 1.08f;
            hin[i * 3 + 1] = v * 0.96f;
            hin[i * 3 + 2] = v * 0.88f;
            hmask[i] = (x < W / 2) ? 1.0f : 0.0f; /* left = skin, right = bokeh */
        }
    }
    float *din = nullptr, *dout = nullptr, *dmask = nullptr;
    void* dws = nullptr;
    size_t wsb = fdit_darkroom_ws_bytes(W, H);
    CK_CUDA(cudaMalloc(&din, hin.size() * 4u), "fs in");
    CK_CUDA(cudaMalloc(&dout, hin.size() * 4u), "fs out");
    CK_CUDA(cudaMalloc(&dmask, hmask.size() * 4u), "fs mask");
    CK_CUDA(cudaMalloc(&dws, wsb), "fs ws");
    CK_CUDA(cudaMemcpy(din, hin.data(), hin.size() * 4u, cudaMemcpyHostToDevice), "fs h2d");
    CK_CUDA(cudaMemcpy(dmask, hmask.data(), hmask.size() * 4u, cudaMemcpyHostToDevice), "fs mh2d");

    fdit_darkroom_params_t p = fdit_darkroom_identity_params();
    p.mid_atten = 0.45f;
    p.high_boost = 0.35f;
    p.grain_strength = 0.010f;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, dmask, W, H, 0, 0, H, &p, dws, wsb, nullptr), "fs apply");
    CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "fs d2h");

    /* Right half (mask == 0.0 bokeh) must be EXACTLY untouched! */
    float bokeh_max_err = 0.0f;
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = W / 2; x < W; ++x) {
            size_t i3 = (static_cast<size_t>(y) * W + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                bokeh_max_err = std::max(bokeh_max_err, std::fabs(hin[i3 + c] - hout[i3 + c]));
            }
        }
    }
    CHECK(bokeh_max_err == 0.0f, "bokeh mask=0 touched! max_err=%.3e", bokeh_max_err);

    /* Rubric on skin vs bokeh halves (erode seam by 8 px so rubric's r=2 3x box blur doesn't cross x=W/2) */
    std::vector<float> bokeh_mask_full(npix), bokeh_mask_inner(npix, 0.0f);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            bokeh_mask_full[i] = 1.0f - hmask[i];
            if (x >= W / 2 + 8) bokeh_mask_inner[i] = 1.0f;
        }
    }
    fdit_rubric_result_t rub{}, rub_in{};
    CHECK(fdit_rubric_eval_rgb_f32(hin.data(), hout.data(), hmask.data(), bokeh_mask_full.data(), W, H, 0, &rub) == 0, "rubric rc");
    CHECK(fdit_rubric_eval_rgb_f32(hin.data(), hout.data(), hmask.data(), bokeh_mask_inner.data(), W, H, 0, &rub_in) == 0, "rubric inner rc");
    CHECK(rub.mid_var_delta_pct < -15.0, "expected mid-band attenuation < -15%%, got %.2f%%", rub.mid_var_delta_pct);
    CHECK(std::fabs(rub.bokeh_var_delta_pct) < 0.5, "expected seam-incl bokeh delta <0.5%%, got %.4f%%", rub.bokeh_var_delta_pct);
    CHECK(std::fabs(rub_in.bokeh_var_delta_pct) < 1e-6, "expected interior bokeh delta 0%%, got %.6f%%", rub_in.bokeh_var_delta_pct);

    std::printf("[PASS] freq-sep & mask: mid_delta=%.2f%% bokeh_inner=%.6f%% bokeh_seam=%.4f%% bokeh_err=%.1e\n",
                rub.mid_var_delta_pct, rub_in.bokeh_var_delta_pct, rub.bokeh_var_delta_pct, bokeh_max_err);
    cudaFree(din); cudaFree(dout); cudaFree(dmask); cudaFree(dws);
}

static void test_fitzpatrick_grain_and_strip_invariance() {
    const int32_t W = 256, H = 256;
    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    const float L_levels[5] = {0.22f, 0.42f, 0.52f, 0.78f, 0.92f}; /* Fitz VI, IV, III, I, Specular >0.88 */
    const char* labels[5] = {"FitzVI(0.22)", "FitzIV(0.42)", "Mid(0.52)", "FitzI(0.78)", "Spec(0.92)"};
    double std_L[5] = {0};

    float *din = nullptr, *dout = nullptr;
    CK_CUDA(cudaMalloc(&din, npix * 3u * 4u), "gr in");
    CK_CUDA(cudaMalloc(&dout, npix * 3u * 4u), "gr out");

    fdit_darkroom_params_t p = fdit_darkroom_identity_params();
    p.grain_strength = 0.020f;
    p.grain_softness = 0.0f; /* pure white Gaussian to check exact analytic sigma(L) */
    p.grain_seed = 4242u;

    for (int k = 0; k < 5; ++k) {
        /* Warm realistic skin-like chroma (a=0.03, b=0.04) except neutral specular */
        float a0 = (k == 4) ? 0.0f : 0.025f;
        float b0 = (k == 4) ? 0.0f : 0.035f;
        float3 base_rgb = oklab_to_rgb_cpu(L_levels[k], a0, b0);
        std::vector<float> hin(npix * 3u), hout(npix * 3u);
        for (size_t i = 0; i < npix; ++i) {
            hin[i * 3 + 0] = base_rgb.x;
            hin[i * 3 + 1] = base_rgb.y;
            hin[i * 3 + 2] = base_rgb.z;
        }
        CK_CUDA(cudaMemcpy(din, hin.data(), hin.size() * 4u, cudaMemcpyHostToDevice), "gr h2d");
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, nullptr, 0, nullptr), "gr run");
        CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "gr d2h");

        double sum = 0.0, ssq = 0.0;
        float max_dab = 0.0f;
        for (size_t i = 0; i < npix; ++i) {
            float3 lab = rgb_to_oklab_cpu(hout[i * 3 + 0], hout[i * 3 + 1], hout[i * 3 + 2]);
            double dL = static_cast<double>(lab.x - L_levels[k]);
            sum += dL; ssq += dL * dL;
            max_dab = std::max(max_dab, std::fabs(lab.y - a0));
            max_dab = std::max(max_dab, std::fabs(lab.z - b0));
        }
        double mean = sum / static_cast<double>(npix);
        std_L[k] = std::sqrt(std::max(0.0, ssq / static_cast<double>(npix) - mean * mean));
        CHECK(max_dab < 2e-5f, "%s chroma noise detected! max_dab=%.3e", labels[k], max_dab);
        if (k == 4) {
            CHECK(std_L[k] < 1e-6, "specular L=0.92 should have zero grain, got std=%.3e", std_L[k]);
        }
    }
    /* Fitzpatrick VI (L=0.22) MUST be significantly quieter than midtone (L=0.52) and ~equal to Fitz I (L=0.78)! */
    const double expect_vi = 0.020 * std::pow(0.22, 0.75);
    const double expect_mid = 0.020 * std::pow(0.48, 0.75);
    CHECK(std::fabs(std_L[0] - expect_vi) / expect_vi < 0.05, "FitzVI std=%.5f vs exp=%.5f", std_L[0], expect_vi);
    CHECK(std::fabs(std_L[2] - expect_mid) / expect_mid < 0.05, "Mid std=%.5f vs exp=%.5f", std_L[2], expect_mid);
    CHECK(std_L[0] < 0.65 * std_L[2], "FitzVI dark skin over-noised vs midtone!");
    CHECK(std::fabs(std_L[0] - std_L[3]) / std_L[0] < 0.05, "FitzVI vs FitzI asymmetry: %.5f vs %.5f", std_L[0], std_L[3]);

    /* Strip boundary bit-exact grain check (including softness > 0 5-tap neighbors!) */
    p.grain_softness = 0.5f;
    std::vector<float> hfull(npix * 3u), htop((npix / 2) * 3u), hbot((npix / 2) * 3u);
    std::vector<float> hmid(npix * 3u, 0.18f);
    CK_CUDA(cudaMemcpy(din, hmid.data(), hmid.size() * 4u, cudaMemcpyHostToDevice), "gr st h2d");
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, nullptr, 0, nullptr), "gr full");
    CK_CUDA(cudaMemcpy(hfull.data(), dout, hfull.size() * 4u, cudaMemcpyDeviceToHost), "gr full d2h");
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H / 2, 0, 0, H / 2, &p, nullptr, 0, nullptr), "gr top");
    CK_CUDA(cudaMemcpy(htop.data(), dout, htop.size() * 4u, cudaMemcpyDeviceToHost), "gr top d2h");
    CK_CUDA(fdit_darkroom_apply_f32(din + (npix / 2) * 3u, dout, nullptr, W, H / 2, H / 2, 0, H / 2, &p, nullptr, 0, nullptr), "gr bot");
    CK_CUDA(cudaMemcpy(hbot.data(), dout, hbot.size() * 4u, cudaMemcpyDeviceToHost), "gr bot d2h");
    CHECK(std::memcmp(hfull.data(), htop.data(), htop.size() * 4u) == 0, "grain top strip mismatch");
    CHECK(std::memcmp(hfull.data() + (npix / 2) * 3u, hbot.data(), hbot.size() * 4u) == 0, "grain bot strip mismatch");

    std::printf("[PASS] Fitzpatrick I-VI grain: VI=%.5f IV=%.5f Mid=%.5f I=%.5f Spec=%.1e (zero chroma, strip bit-exact)\n",
                std_L[0], std_L[1], std_L[2], std_L[3], std_L[4]);
    cudaFree(din); cudaFree(dout);
}

static void test_bloom_halation_and_stocks() {
    const int32_t W = 256, H = 256;
    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<float> hin(npix * 3u, 0.02f), hout(npix * 3u);
    /* Bright HDR white spot at center (radius 6 px, intensity 4.0) */
    for (int32_t y = 122; y <= 134; ++y) {
        for (int32_t x = 122; x <= 134; ++x) {
            if ((x - 128) * (x - 128) + (y - 128) * (y - 128) <= 36) {
                size_t i3 = (static_cast<size_t>(y) * W + x) * 3u;
                hin[i3] = hin[i3 + 1] = hin[i3 + 2] = 4.0f;
            }
        }
    }
    float *din = nullptr, *dout = nullptr;
    void* dws = nullptr;
    size_t wsb = fdit_darkroom_ws_bytes(W, H);
    CK_CUDA(cudaMalloc(&din, hin.size() * 4u), "opt in");
    CK_CUDA(cudaMalloc(&dout, hin.size() * 4u), "opt out");
    CK_CUDA(cudaMalloc(&dws, wsb), "opt ws");
    CK_CUDA(cudaMemcpy(din, hin.data(), hin.size() * 4u, cudaMemcpyHostToDevice), "opt h2d");

    /* Pro-Mist bloom only -> neutral soft halo at distance 14 px */
    fdit_darkroom_params_t pb = fdit_darkroom_identity_params();
    pb.bloom_strength = 0.6f;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr), "bloom");
    CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "bloom d2h");
    size_t ring = (128u * W + 142u) * 3u;
    const float bloom_ring_r = hout[ring];
    CHECK(bloom_ring_r > 0.05f && std::fabs(bloom_ring_r - hout[ring + 2]) < 1e-3f,
          "bloom halo expected neutral >0.05, got (%.4f,%.4f,%.4f)", bloom_ring_r, hout[ring + 1], hout[ring + 2]);

    /* Red-layer spectral halation only -> warm red/amber biased halo (dR > 3*dG > 3*dB) */
    fdit_darkroom_params_t ph = fdit_darkroom_identity_params();
    ph.halation_strength = 0.6f;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &ph, dws, wsb, nullptr), "hal");
    CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "hal d2h");
    float dR = hout[ring + 0] - 0.02f;
    float dG = hout[ring + 1] - 0.02f;
    float dB = hout[ring + 2] - 0.02f;
    CHECK(dR > 0.05f && dR > 3.5f * dG && dG > 4.0f * dB,
          "halation not red-biased: dRGB=(%.4f,%.4f,%.4f)", dR, dG, dB);

    /* All 6 film stocks on synthetic skin/shadow/highlight checker */
    std::vector<float> hchk(npix * 3u);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            size_t i3 = (static_cast<size_t>(y) * W + x) * 3u;
            if (y < H / 3) { hchk[i3] = 0.02f; hchk[i3 + 1] = 0.02f; hchk[i3 + 2] = 0.02f; } /* shadow */
            else if (y < 2 * H / 3) { hchk[i3] = 0.28f; hchk[i3 + 1] = 0.17f; hchk[i3 + 2] = 0.12f; } /* skin */
            else { hchk[i3] = 0.85f; hchk[i3 + 1] = 0.85f; hchk[i3 + 2] = 0.85f; } /* highlight */
        }
    }
    CK_CUDA(cudaMemcpy(din, hchk.data(), hchk.size() * 4u, cudaMemcpyHostToDevice), "chk h2d");
    for (int s = 0; s < FDIT_STOCK_COUNT; ++s) {
        fdit_darkroom_params_t ps = fdit_darkroom_identity_params();
        ps.film_stock = s;
        ps.film_grade = 1.0f;
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &ps, dws, wsb, nullptr), "stock");
        CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "stock d2h");
        for (float v : hout) CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.05f, "stock %d bad val %f", s, v);
        size_t sh = (16u * W + 16u) * 3u, sk = (128u * W + 16u) * 3u, hi = (220u * W + 16u) * 3u;
        if (s == FDIT_STOCK_VISION3_500T) {
            CHECK(hout[sh + 2] > hout[sh + 0], "500T shadows should be cool blue");
            CHECK(hout[hi + 0] > hout[hi + 2], "500T highs should be warm amber");
        }
        if (s == FDIT_STOCK_TRIX_400) {
            CHECK(std::fabs(hout[sk + 0] - hout[sk + 1]) < 0.01f, "Tri-X skin should be B&W");
        }
    }
    /* Default Studio preset skin delta-E check (AgX Neutral & Portra 400 at default grade=0.35) */
    std::vector<float> skin_m(npix, 0.0f);
    for (int32_t y = H / 3; y < 2 * H / 3; ++y)
        for (int32_t x = 0; x < W; ++x) skin_m[static_cast<size_t>(y) * W + x] = 1.0f;
    for (fdit_film_stock_t st : {FDIT_STOCK_AGX_NEUTRAL, FDIT_STOCK_PORTRA_400, FDIT_STOCK_VISION3_250D}) {
        fdit_darkroom_params_t pd = fdit_darkroom_params_from_studio(0.35f, 0.30f, 0.35f, st);
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pd, dws, wsb, nullptr), "def stock");
        CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "def d2h");
        fdit_rubric_result_t r{};
        fdit_rubric_eval_rgb_f32(hchk.data(), hout.data(), skin_m.data(), nullptr, W, H, 0, &r);
        CHECK(r.skin_delta_e_mean <= 2.5, "stock %d default skin dE=%.2f > 2.5", static_cast<int>(st), r.skin_delta_e_mean);
    }

    /* [FM-36] Verify SDR white-point normalization (1.0 linear -> 1.0 AgX/Provia/Tri-X, >=0.95 tinted)
     * and default strip_halo_rows == 112 (>= 96 for 1/16-res hl16 bloom). */
    {
        fdit_darkroom_params_t pdef = fdit_darkroom_default_params();
        CHECK(pdef.strip_halo_rows == 112, "default strip_halo_rows expected 112, got %d", pdef.strip_halo_rows);
        std::vector<float> hwhite(npix * 3u, 1.0f);
        CK_CUDA(cudaMemcpy(din, hwhite.data(), hwhite.size() * 4u, cudaMemcpyHostToDevice), "white h2d");
        for (int s = 0; s < FDIT_STOCK_COUNT; ++s) {
            fdit_darkroom_params_t pw = fdit_darkroom_identity_params();
            pw.film_stock = s;
            pw.film_grade = 1.0f;
            pw.output_is_srgb = 1;
            pw.clamp_output = 1;
            CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pw, dws, wsb, nullptr), "white stock");
            CK_CUDA(cudaMemcpy(hout.data(), dout, 12u, cudaMemcpyDeviceToHost), "white d2h");
            const float mx = std::max(hout[0], std::max(hout[1], hout[2]));
            CHECK(mx >= 0.999f && mx <= 1.0001f, "stock %d SDR sRGB white(1.0) max=%.5f (expected 1.000 = 255/255!)", s, mx);
            if (s == FDIT_STOCK_AGX_NEUTRAL) {
                CHECK(std::fabs(hout[0] - 1.0f) < 1e-4f && std::fabs(hout[1] - 1.0f) < 1e-4f &&
                      std::fabs(hout[2] - 1.0f) < 1e-4f,
                      "AgX Neutral white(1.0) got (%.5f,%.5f,%.5f)", hout[0], hout[1], hout[2]);
            }
        }
    }

    std::printf("[PASS] bloom/halation & 6 stocks: bloom_r=%.3f hal_dRGB=(%.3f,%.3f,%.3f)\n",
                bloom_ring_r, dR, dG, dB);
    cudaFree(din); cudaFree(dout); cudaFree(dws);
}

static void test_cube_lut3d() {
    const float dmin[3] = {-0.1f, -0.05f, 0.0f};
    const float dmax[3] = {1.2f, 1.15f, 1.1f};
    const float mat[3][3] = {
        {0.82f, 0.14f, 0.04f},
        {0.06f, 0.88f, 0.06f},
        {0.03f, 0.11f, 0.86f},
    };
    const float bias[3] = {0.02f, -0.01f, 0.015f};

    const int32_t W = 128, H = 64;
    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    Rng rng(777);
    std::vector<float> hin(npix * 3u), hout(npix * 3u);
    for (size_t i = 0; i < npix; ++i) {
        hin[i * 3 + 0] = dmin[0] + rng.uniform() * (dmax[0] - dmin[0]);
        hin[i * 3 + 1] = dmin[1] + rng.uniform() * (dmax[1] - dmin[1]);
        hin[i * 3 + 2] = dmin[2] + rng.uniform() * (dmax[2] - dmin[2]);
    }
    float *din = nullptr, *dout = nullptr;
    CK_CUDA(cudaMalloc(&din, hin.size() * 4u), "lut in");
    CK_CUDA(cudaMalloc(&dout, hin.size() * 4u), "lut out");
    CK_CUDA(cudaMemcpy(din, hin.data(), hin.size() * 4u, cudaMemcpyHostToDevice), "lut h2d");

    for (int sz : {17, 33, 65}) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "fdit_test_lut_%d.cube", sz);
        const std::string path_s = temp_path(fname);
        const char* path = path_s.c_str();
        CHECK(write_affine_cube(path, sz, dmin, dmax, mat, bias), "write cube %d", sz);
        fdit_lut3d_t lut{};
        CHECK(fdit_lut3d_load_cube(path, &lut) == 0, "load cube %d", sz);
        CHECK(lut.size == sz, "cube size mismatch %d", lut.size);
        CK_CUDA(fdit_lut3d_upload(&lut, nullptr), "upload cube");
        CK_CUDA(fdit_lut3d_apply_f32(din, dout, W, H, &lut, 1.0f, nullptr), "apply cube");
        CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "lut d2h");
        float max_e = 0.0f;
        for (size_t i = 0; i < npix; ++i) {
            float r = hin[i * 3 + 0], g = hin[i * 3 + 1], b = hin[i * 3 + 2];
            float er = mat[0][0] * r + mat[0][1] * g + mat[0][2] * b + bias[0];
            float eg = mat[1][0] * r + mat[1][1] * g + mat[1][2] * b + bias[1];
            float eb = mat[2][0] * r + mat[2][1] * g + mat[2][2] * b + bias[2];
            max_e = std::max(max_e, std::fabs(hout[i * 3 + 0] - er));
            max_e = std::max(max_e, std::fabs(hout[i * 3 + 1] - eg));
            max_e = std::max(max_e, std::fabs(hout[i * 3 + 2] - eb));
        }
        CHECK(max_e < 1e-5f, "tetrahedral affine LUT %d max_err=%.3e >= 1e-5", sz, max_e);

        /* Also test fused inside fdit_darkroom_apply_f32 (strength = 0.5) */
        if (sz == 33) {
            fdit_darkroom_params_t pl = fdit_darkroom_identity_params();
            pl.lut = &lut;
            pl.lut_strength = 0.5f;
            CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pl, nullptr, 0, nullptr), "fused lut");
            CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "fused lut d2h");
            float fe = 0.0f;
            for (size_t i = 0; i < npix; ++i) {
                float r = hin[i * 3 + 0], g = hin[i * 3 + 1], b = hin[i * 3 + 2];
                float er = 0.5f * r + 0.5f * (mat[0][0] * r + mat[0][1] * g + mat[0][2] * b + bias[0]);
                fe = std::max(fe, std::fabs(hout[i * 3 + 0] - er));
            }
            CHECK(fe < 1e-5f, "fused LUT max_err=%.3e", fe);

            /* [FM-36] Verify .cube 3D LUT runs in sRGB when output_is_srgb == 1 (after linear_to_srgb!). */
            fdit_darkroom_params_t ps = fdit_darkroom_identity_params();
            ps.output_is_srgb = 1;
            ps.clamp_output = 0;
            ps.lut = &lut;
            ps.lut_strength = 1.0f;
            std::vector<float> hlin01(npix * 3u);
            for (size_t i = 0; i < npix * 3u; ++i) hlin01[i] = 0.05f + 0.85f * (static_cast<float>(i % 97u) / 96.0f);
            CK_CUDA(cudaMemcpy(din, hlin01.data(), hlin01.size() * 4u, cudaMemcpyHostToDevice), "srgb lut h2d");
            CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &ps, nullptr, 0, nullptr), "srgb lut");
            CK_CUDA(cudaMemcpy(hout.data(), dout, hout.size() * 4u, cudaMemcpyDeviceToHost), "srgb lut d2h");
            auto l2s = [](float c) -> float {
                return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
            };
            float se = 0.0f;
            for (size_t i = 0; i < npix; ++i) {
                float sr = l2s(hlin01[i * 3 + 0]), sg = l2s(hlin01[i * 3 + 1]), sb = l2s(hlin01[i * 3 + 2]);
                float er = mat[0][0] * sr + mat[0][1] * sg + mat[0][2] * sb + bias[0];
                se = std::max(se, std::fabs(hout[i * 3 + 0] - er));
            }
            CHECK(se < 1e-4f, "sRGB .cube LUT max_err=%.3e (expected LUT applied AFTER linear_to_srgb)", se);
            CK_CUDA(cudaMemcpy(din, hin.data(), hin.size() * 4u, cudaMemcpyHostToDevice), "restore hin");
        }
        fdit_lut3d_free(&lut);
        std::remove(path);
    }

    /* Error path: 1D LUT rejected */
    const std::string bad_ps = temp_path("fdit_bad_1d.cube");
    const char* bad_p = bad_ps.c_str();
    FILE* bf = std::fopen(bad_p, "wb");
    if (bf) { std::fprintf(bf, "LUT_1D_SIZE 16\n0 0 0\n"); std::fclose(bf); }
    fdit_lut3d_t blut{};
    CHECK(fdit_lut3d_load_cube(bad_p, &blut) != 0, "1D cube should fail");
    const std::string miss_ps = temp_path("nonexistent_fdit.cube");
    CHECK(fdit_lut3d_load_cube(miss_ps.c_str(), &blut) != 0, "missing cube should fail");
    std::remove(bad_p);

    std::printf("[PASS] Adobe .cube 3D LUT (17/33/65, custom domain, tetrahedral max_err < 1e-5)\n");
    cudaFree(din); cudaFree(dout);
}

static void test_openexr_and_8k_streaming() {
    /* FP16 conversion edge cases */
    CHECK(fdit_f32_to_f16_bits(0.0f) == 0x0000u, "f16 +0");
    CHECK(fdit_f32_to_f16_bits(-0.0f) == 0x8000u, "f16 -0");
    CHECK(fdit_f32_to_f16_bits(1.0f) == 0x3C00u, "f16 1.0");
    CHECK(fdit_f32_to_f16_bits(-2.0f) == 0xC000u, "f16 -2.0");
    CHECK(fdit_f32_to_f16_bits(65504.0f) == 0x7BFFu, "f16 max normal");
    CHECK(std::fabs(fdit_f16_bits_to_f32(fdit_f32_to_f16_bits(3.5f)) - 3.5f) == 0.0f, "f16 3.5");
    CHECK(std::isinf(fdit_f16_bits_to_f32(fdit_f32_to_f16_bits(1e6f))), "f16 ovf inf");
    CHECK(std::isnan(fdit_f16_bits_to_f32(fdit_f32_to_f16_bits(std::nanf("")))), "f16 nan");

    /* Small odd-sized full-frame write + raw magic + bit-exact readback */
    const int32_t W = 137, H = 91;
    std::vector<uint16_t> img(static_cast<size_t>(W) * H * 3u);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            size_t i3 = (static_cast<size_t>(y) * W + x) * 3u;
            img[i3 + 0] = fdit_f32_to_f16_bits(0.1f + 4.0f * (static_cast<float>(x) / W));   /* HDR R */
            img[i3 + 1] = fdit_f32_to_f16_bits(0.05f + 0.8f * (static_cast<float>(y) / H));  /* G */
            img[i3 + 2] = fdit_f32_to_f16_bits(0.00001f + 0.5f * ((x ^ y) & 15) / 15.0f);    /* subnormal+B */
        }
    }
    const std::string p1s = temp_path("fdit_test_small.exr");
    const char* p1 = p1s.c_str();
    CHECK(fdit_exr_write_f16(p1, img.data(), W, H) == 0, "exr write small");
    FILE* rf = std::fopen(p1, "rb");
    uint8_t mag[8] = {0};
    CHECK(rf && std::fread(mag, 1, 8, rf) == 8u, "exr read magic");
    if (rf) std::fclose(rf);
    CHECK(mag[0] == 0x76 && mag[1] == 0x2F && mag[2] == 0x31 && mag[3] == 0x01 && mag[4] == 2, "exr magic/ver");

    int32_t rw = 0, rh = 0;
    std::vector<uint16_t> back(img.size(), 0xFFFFu);
    CHECK(fdit_exr_read_f16(p1, &rw, &rh, back.data(), back.size()) == 0, "exr readback");
    CHECK(rw == W && rh == H, "exr dims %dx%d", rw, rh);
    CHECK(std::memcmp(img.data(), back.data(), img.size() * 2u) == 0, "exr bit-exact mismatch");

    /* Uneven streaming write matches single-shot byte-for-byte */
    const std::string p2s = temp_path("fdit_test_stream.exr");
    const char* p2 = p2s.c_str();
    fdit_exr_stream_t* st = fdit_exr_stream_open(p2, W, H);
    CHECK(st != nullptr, "exr stream open");
    const int chunks[4] = {13, 1, 50, 27}; /* sums to 91 */
    int32_t yr = 0;
    for (int c : chunks) {
        CHECK(fdit_exr_stream_write_rows(st, img.data() + static_cast<size_t>(yr) * W * 3u, c) == 0, "stream chunk");
        yr += c;
    }
    CHECK(fdit_exr_stream_close(st) == 0, "exr stream close");
    back.assign(img.size(), 0u);
    CHECK(fdit_exr_read_f16(p2, &rw, &rh, back.data(), back.size()) == 0, "stream readback");
    CHECK(std::memcmp(img.data(), back.data(), img.size() * 2u) == 0, "stream bit-exact mismatch");
    std::remove(p1);
    std::remove(p2);

    /* 8K (7680x4320 = ~199 MiB) streaming write + full 64-bit offset table + row spot-check! */
    const int32_t W8 = 7680, H8 = 4320;
    const std::string p8s = temp_path("fdit_test_8k.exr");
    const char* p8 = p8s.c_str();
    std::vector<uint16_t> row_pat(static_cast<size_t>(W8) * 3u);
    std::vector<uint16_t> row_check(static_cast<size_t>(W8) * 3u);
    auto fill_row = [&](int32_t y, std::vector<uint16_t>& r) {
        uint16_t yr_h = fdit_f32_to_f16_bits(static_cast<float>(y) * 0.001f);
        for (int32_t x = 0; x < W8; ++x) {
            r[static_cast<size_t>(x) * 3u + 0u] = yr_h;
            r[static_cast<size_t>(x) * 3u + 1u] = static_cast<uint16_t>(0x3C00u ^ ((x + y) & 0xFFu));
            r[static_cast<size_t>(x) * 3u + 2u] = static_cast<uint16_t>(0x3800u ^ ((x * 3 + y) & 0x7Fu));
        }
    };
    fdit_exr_stream_t* s8 = fdit_exr_stream_open(p8, W8, H8);
    CHECK(s8 != nullptr, "exr 8k open");
    for (int32_t y = 0; y < H8; ++y) {
        if (y == 0 || y == 2160 || y == H8 - 1) fill_row(y, row_pat);
        CHECK(fdit_exr_stream_write_rows(s8, row_pat.data(), 1) == 0, "exr 8k row %d", y);
    }
    CHECK(fdit_exr_stream_close(s8) == 0, "exr 8k close");
    for (int32_t cy : {0, 2160, H8 - 1}) {
        fill_row(cy, row_pat);
        CHECK(fdit_exr_read_row_f16(p8, cy, &rw, &rh, row_check.data(), row_check.size()) == 0, "8k read row %d", cy);
        CHECK(rw == W8 && rh == H8, "8k dims");
        CHECK(std::memcmp(row_pat.data(), row_check.data(), row_pat.size() * 2u) == 0, "8k row %d mismatch", cy);
    }
    std::remove(p8);

    std::printf("[PASS] OpenEXR v2 (magic 0x762f3101, B/G/R HALF, bit-exact small + streaming + 8K 7680x4320)\n");
}

static void test_rubric_synthetic_psd() {
    /* Synthesize exact 2D 1/f^2.18 spectral field (amplitude ~ f^(-beta/2) = f^(-1.09)). */
    const size_t N = 256;
    const double target_beta = 2.18;
    std::vector<double> gr(N * N, 0.0), gi(N * N, 0.0);
    Rng rng(2026);
    for (size_t y = 0; y < N; ++y) {
        int64_t fy = (y <= N / 2) ? static_cast<int64_t>(y) : (static_cast<int64_t>(y) - static_cast<int64_t>(N));
        for (size_t x = 0; x < N; ++x) {
            int64_t fx = (x <= N / 2) ? static_cast<int64_t>(x) : (static_cast<int64_t>(x) - static_cast<int64_t>(N));
            if (fx == 0 && fy == 0) continue;
            double r = std::sqrt(static_cast<double>(fx * fx + fy * fy));
            double amp = std::pow(r, -0.5 * target_beta);
            gr[y * N + x] = amp * rng.gauss();
            gi[y * N + x] = amp * rng.gauss();
        }
    }
    std::vector<double> lr(N), li(N);
    for (size_t y = 0; y < N; ++y) {
        for (size_t x = 0; x < N; ++x) { lr[x] = gr[y * N + x]; li[x] = gi[y * N + x]; }
        fft1d_dir(lr, li, N, true);
        for (size_t x = 0; x < N; ++x) { gr[y * N + x] = lr[x]; gi[y * N + x] = li[x]; }
    }
    for (size_t x = 0; x < N; ++x) {
        for (size_t y = 0; y < N; ++y) { lr[y] = gr[y * N + x]; li[y] = gi[y * N + x]; }
        fft1d_dir(lr, li, N, true);
        for (size_t y = 0; y < N; ++y) gr[y * N + x] = lr[y];
    }
    double stdv = 0.0;
    for (double v : gr) stdv += v * v;
    stdv = std::sqrt(stdv / static_cast<double>(N * N));
    std::vector<float> rgb(N * N * 3u);
    for (size_t i = 0; i < N * N; ++i) {
        float v = static_cast<float>(0.35 + 0.08 * (gr[i] / stdv));
        v = std::max(0.01f, std::min(0.95f, v));
        rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v;
    }
    fdit_rubric_result_t res{};
    CHECK(fdit_rubric_eval_rgb_f32(rgb.data(), rgb.data(), nullptr, nullptr, static_cast<int32_t>(N), static_cast<int32_t>(N), 0, &res) == 0, "rubric syn");
    CHECK(std::fabs(res.dst_psd_beta - target_beta) < 0.12, "PSD slope %.3f vs target %.2f", res.dst_psd_beta, target_beta);
    CHECK(res.skin_delta_e_mean == 0.0 && res.skin_delta_e_p95 == 0.0, "identical dE nonzero");
    CHECK(res.pass_all == 1, "expected synthetic 1/f^2.18 identical pass_all=1");
    std::printf("[PASS] rubric FFT 1/f^beta: recovered beta=%.3f (target %.2f), dE=0.00\n", res.dst_psd_beta, target_beta);
}

static void test_determinism_and_vram_leak() {
    /* Warm up CUDA driver context first so baseline free VRAM is steady. */
    void* warm = nullptr;
    CK_CUDA(cudaMalloc(&warm, 4096), "warm");
    CK_CUDA(cudaFree(warm), "warm free");
    CK_CUDA(cudaDeviceSynchronize(), "warm sync");

    const int32_t W = 512, H = 512;
    const size_t n = static_cast<size_t>(W) * H * 3u;
    std::vector<float> hin(n), out_a(n), out_b(n);
    Rng rng(555);
    for (size_t i = 0; i < n; ++i) hin[i] = rng.uniform() * 1.2f;
    fdit_darkroom_params_t p = fdit_darkroom_params_from_studio(0.55f, 0.45f, 0.60f, FDIT_STOCK_PORTRA_400);

    size_t f_base = 0, tot = 0;
    CK_CUDA(cudaMemGetInfo(&f_base, &tot), "meminfo base");
    long long leaks[3] = {0, 0, 0};
    for (int rep = 0; rep < 3; ++rep) {
        size_t f0 = 0, f1 = 0;
        CK_CUDA(cudaMemGetInfo(&f0, &tot), "meminfo 0");
        float *din = nullptr, *dout = nullptr; void* dws = nullptr;
        size_t wsb = fdit_darkroom_ws_bytes(W, H);
        CK_CUDA(cudaMalloc(&din, n * 4u), "det in");
        CK_CUDA(cudaMalloc(&dout, n * 4u), "det out");
        CK_CUDA(cudaMalloc(&dws, wsb), "det ws");
        CK_CUDA(cudaMemcpy(din, hin.data(), n * 4u, cudaMemcpyHostToDevice), "det h2d");
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, nullptr), "det a");
        CK_CUDA(cudaMemcpy(out_a.data(), dout, n * 4u, cudaMemcpyDeviceToHost), "det d2h a");
        CK_CUDA(cudaMemset(dout, 0x7F, n * 4u), "det poison");
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, nullptr), "det b");
        CK_CUDA(cudaMemcpy(out_b.data(), dout, n * 4u, cudaMemcpyDeviceToHost), "det d2h b");
        CHECK(std::memcmp(out_a.data(), out_b.data(), n * 4u) == 0, "2x repeat not bit-exact (rep %d)", rep);
        cudaFree(dws); cudaFree(dout); cudaFree(din);
        CK_CUDA(cudaDeviceSynchronize(), "det sync");
        CK_CUDA(cudaMemGetInfo(&f1, &tot), "meminfo 1");
        leaks[rep] = static_cast<long long>(f0) - static_cast<long long>(f1);
    }
    CHECK(leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0,
          "VRAM leak detected: [%lld, %lld, %lld] B", leaks[0], leaks[1], leaks[2]);
    std::printf("[PASS] determinism (2x memcmp==0) & VRAM leak: [%lld, %lld, %lld] B\n",
                leaks[0], leaks[1], leaks[2]);
}

static void test_nan_inf_and_hardening() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    /* 1. NaN / +Inf / -Inf HDR pixels (FP32 + FP16) must NEVER cause -65000 black craters or non-finite output */
    const int32_t W = 64, H = 64;
    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    const size_t n = npix * 3u;
    std::vector<float> hin(n, 0.20f), hout(n, 0.0f);
    std::vector<float> hmask(npix, 1.0f);
    auto set_px = [&](int32_t x, int32_t y, float r, float g, float b) {
        size_t i = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
        hin[i + 0] = r; hin[i + 1] = g; hin[i + 2] = b;
    };
    set_px(16, 16, qnan, qnan, qnan);
    set_px(48, 16, pinf, pinf, pinf);
    set_px(16, 48, ninf, ninf, ninf);
    set_px(32, 32, qnan, 0.20f, pinf);
    hmask[static_cast<size_t>(20) * W + 20] = qnan;
    hmask[static_cast<size_t>(24) * W + 24] = pinf;

    const size_t wsb = fdit_darkroom_ws_bytes(W, H);
    float *din = nullptr, *dout = nullptr, *dmask = nullptr;
    void* dws = nullptr;
    CK_CUDA(cudaMalloc(&din, n * sizeof(float)), "hard in");
    CK_CUDA(cudaMalloc(&dout, n * sizeof(float)), "hard out");
    CK_CUDA(cudaMalloc(&dmask, npix * sizeof(float)), "hard mask");
    CK_CUDA(cudaMalloc(&dws, wsb), "hard ws");
    CK_CUDA(cudaMemcpy(din, hin.data(), n * sizeof(float), cudaMemcpyHostToDevice), "hard h2d");
    CK_CUDA(cudaMemcpy(dmask, hmask.data(), npix * sizeof(float), cudaMemcpyHostToDevice), "hard mask h2d");

    for (float fg : {0.5f, 1.0f}) {
        fdit_darkroom_params_t p = fdit_darkroom_default_params();
        p.high_boost = 0.25f;
        p.mid_atten = 0.15f;
        p.grain_strength = 0.008f;
        p.bloom_strength = 0.50f;
        p.bloom_threshold = 0.50f;
        p.halation_strength = 0.50f;
        p.halation_threshold = 0.50f;
        p.film_stock = FDIT_STOCK_PORTRA_400;
        p.film_grade = fg;
        p.clamp_output = 0;

        CK_CUDA(fdit_darkroom_apply_f32(din, dout, dmask, W, H, 0, 0, H, &p, dws, wsb, nullptr), "hard f32");
        CK_CUDA(cudaMemcpy(hout.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost), "hard d2h");

        size_t nonfin = 0;
        float global_min = hout[0];
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(hout[i])) ++nonfin;
            else global_min = std::min(global_min, hout[i]);
        }
        CHECK(nonfin == 0u, "fg=%.1f non-finite pixels=%zu", fg, nonfin);
        CHECK(global_min >= -0.05f, "fg=%.1f black crater detected min=%.3f", fg, global_min);

        float nbr_min = 1e9f;
        for (int32_t dy = -3; dy <= 3; ++dy) {
            for (int32_t dx = -3; dx <= 3; ++dx) {
                if (dx == 0 && dy == 0) continue;
                size_t i = (static_cast<size_t>(16 + dy) * W + static_cast<size_t>(16 + dx)) * 3u;
                nbr_min = std::min(nbr_min, std::min(hout[i], std::min(hout[i + 1], hout[i + 2])));
            }
        }
        CHECK(nbr_min > 0.10f, "fg=%.1f NaN neighbor crater nbr_min=%.4f", fg, nbr_min);

        if (fg >= 1.0f) {
            size_t ip = (static_cast<size_t>(16) * W + 48u) * 3u;
            for (int c = 0; c < 3; ++c) {
                CHECK(std::isfinite(hout[ip + c]) && hout[ip + c] > 0.50f && hout[ip + c] <= 1.25f,
                      "+Inf pixel ch%d=%.4f", c, hout[ip + c]);
            }
        }
    }

    /* FP16 NaN / +Inf / -Inf raw bit patterns */
    {
        std::vector<uint16_t> h16_in(n, fdit_f32_to_f16_bits(0.20f)), h16_out(n, 0u);
        const size_t i_nan = (static_cast<size_t>(16) * W + 16u) * 3u;
        const size_t i_inf = (static_cast<size_t>(48) * W + 16u) * 3u;
        const size_t i_ninf = (static_cast<size_t>(16) * W + 48u) * 3u;
        for (int c = 0; c < 3; ++c) {
            h16_in[i_nan + c] = 0x7E00u;
            h16_in[i_inf + c] = 0x7C00u;
            h16_in[i_ninf + c] = 0xFC00u;
        }
        uint16_t *d16_in = nullptr, *d16_out = nullptr;
        CK_CUDA(cudaMalloc(&d16_in, n * sizeof(uint16_t)), "h16 in");
        CK_CUDA(cudaMalloc(&d16_out, n * sizeof(uint16_t)), "h16 out");
        CK_CUDA(cudaMemcpy(d16_in, h16_in.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice), "h16 h2d");
        fdit_darkroom_params_t p16 = fdit_darkroom_params_from_studio(0.4f, 0.4f, 1.0f, FDIT_STOCK_PORTRA_400);
        CK_CUDA(fdit_darkroom_apply_f16(d16_in, d16_out, nullptr, W, H, 0, 0, H, &p16, dws, wsb, nullptr), "h16 apply");
        CK_CUDA(cudaMemcpy(h16_out.data(), d16_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "h16 d2h");
        size_t bad16 = 0;
        for (size_t i = 0; i < n; ++i) {
            float v = fdit_f16_bits_to_f32(h16_out[i]);
            if (!std::isfinite(v) || v < -0.05f) ++bad16;
        }
        CHECK(bad16 == 0u, "FP16 NaN/Inf bad pixels=%zu", bad16);
        cudaFree(d16_in); cudaFree(d16_out);
    }

    /* Rubric on NaN/Inf inputs: finite output, zero nth_element UB */
    {
        fdit_rubric_result_t rub{};
        CHECK(fdit_rubric_eval_rgb_f32(hin.data(), hout.data(), hmask.data(), hmask.data(), W, H, 0, &rub) == 0,
              "rubric nan/inf");
        CHECK(std::isfinite(rub.skin_delta_e_mean) && std::isfinite(rub.skin_delta_e_p95) &&
              std::isfinite(rub.mid_var_delta_pct) && std::isfinite(rub.bokeh_var_delta_pct),
              "rubric nan/inf fields finite");
    }

    /* 2. NaN / Inf studio & raw sliders */
    {
        fdit_darkroom_params_t ps = fdit_darkroom_params_from_studio(qnan, pinf, ninf, FDIT_STOCK_PORTRA_400);
        CHECK(std::isfinite(ps.high_boost) && std::isfinite(ps.mid_atten) &&
              std::isfinite(ps.grain_strength) && std::isfinite(ps.bloom_strength) &&
              std::isfinite(ps.halation_strength) && std::isfinite(ps.film_grade),
              "studio nan/inf clamped finite");
        CHECK(ps.high_boost == 0.0f && ps.bloom_strength == 0.0f && ps.film_grade == 0.0f,
              "studio non-finite defaults to 0");

        fdit_darkroom_params_t pb = fdit_darkroom_identity_params();
        pb.high_boost = qnan;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr) == cudaErrorInvalidValue,
              "nan high_boost rejected");
        pb = fdit_darkroom_identity_params();
        pb.bloom_strength = pinf;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr) == cudaErrorInvalidValue,
              "inf bloom_strength rejected");
        pb = fdit_darkroom_identity_params();
        pb.bloom_threshold = ninf;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr) == cudaErrorInvalidValue,
              "-inf bloom_threshold rejected");
        pb = fdit_darkroom_identity_params();
        pb.film_grade = qnan;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr) == cudaErrorInvalidValue,
              "nan film_grade rejected");
        pb = fdit_darkroom_identity_params();
        pb.lut_strength = qnan;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pb, dws, wsb, nullptr) == cudaErrorInvalidValue,
              "nan lut_strength rejected");
        CHECK(fdit_darkroom_process_host_striped_f32(hin.data(), hout.data(), nullptr, W, H, 32, &pb, nullptr, nullptr)
              == cudaErrorInvalidValue, "striped nan slider rejected");
        CHECK(cudaGetLastError() == cudaSuccess, "no sticky CUDA error after slider rejections");
    }

    /* 3. Signed int32 overflow, dimension bounds & partial byte-range aliasing */
    {
        fdit_darkroom_params_t pi = fdit_darkroom_identity_params();
        CHECK(fdit_darkroom_ws_bytes(70000, 64) == 0u, "ws_bytes W>65536");
        CHECK(fdit_darkroom_ws_bytes(64, 70000) == 0u, "ws_bytes H>65536");
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, 70000, 64, 0, 0, 64, &pi, dws, wsb, nullptr)
              == cudaErrorInvalidValue, "W>65536 rejected");
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, INT32_MAX, 1, &pi, dws, wsb, nullptr)
              == cudaErrorInvalidValue, "INT32_MAX out_y_start rejected");
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 1, INT32_MAX, &pi, dws, wsb, nullptr)
              == cudaErrorInvalidValue, "INT32_MAX out_y_count rejected");
        CHECK(fdit_darkroom_apply_f32(din, din + 3, nullptr, W, H, 0, 0, H, &pi, dws, wsb, nullptr)
              == cudaErrorInvalidValue, "partial in/out overlap rejected");
        fdit_darkroom_params_t pf = fdit_darkroom_params_from_studio(0.3f, 0.3f, 0.3f, FDIT_STOCK_AGX_NEUTRAL);
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pf, din, wsb, nullptr)
              == cudaErrorInvalidValue, "ws/in overlap rejected");
        CHECK(fdit_darkroom_apply_f32(din, dout, dout, W, H, 0, 0, H, &pf, dws, wsb, nullptr)
              == cudaErrorInvalidValue, "mask/out overlap rejected");
        /* Exact in-place full-frame remains allowed */
        CK_CUDA(fdit_darkroom_apply_f32(din, din, nullptr, W, H, 0, 0, H, &pi, nullptr, 0, nullptr),
                "exact in-place full frame allowed");
        /* Host striped aliasing rejected */
        CHECK(fdit_darkroom_process_host_striped_f32(hin.data(), hin.data(), nullptr, W, H, 32, &pi, nullptr, nullptr)
              == cudaErrorInvalidValue, "host striped in==out rejected");
        CHECK(cudaGetLastError() == cudaSuccess, "no sticky CUDA error after alias/overflow rejections");
    }

    /* 4. Hardened .cube parser tests */
    {
        auto write_text = [](const std::string& p, const std::string& body) {
            FILE* f = std::fopen(p.c_str(), "wb");
            if (!f) return false;
            bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
            std::fclose(f);
            return ok;
        };
        const std::string id2 =
            "0 0 0\n1 0 0\n0 1 0\n1 1 0\n"
            "0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        fdit_lut3d_t l{};

        /* (a) Duplicate LUT_3D_SIZE rejected */
        const std::string p_dup = temp_path("fdit_cube_dup.cube");
        CHECK(write_text(p_dup, "LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n" + id2), "write dup cube");
        CHECK(fdit_lut3d_load_cube(p_dup.c_str(), &l) != 0, "duplicate LUT_3D_SIZE must fail");
        std::remove(p_dup.c_str());

        /* (b) Overlong # comment and TITLE (>2000 B) drained safely & succeed */
        const std::string p_cmt = temp_path("fdit_cube_long_cmt.cube");
        const std::string long_body =
            "#" + std::string(2500, 'c') + "\n"
            "TITLE \"" + std::string(2500, 't') + "\"\n"
            "LUT_3D_SIZE 2\n" + id2;
        CHECK(write_text(p_cmt, long_body), "write long cmt cube");
        CHECK(fdit_lut3d_load_cube(p_cmt.c_str(), &l) == 0 && l.size == 2, "overlong #/TITLE cube must succeed");
        /* Test NaN strength & subnormal domain guard on uploaded LUT */
        CK_CUDA(fdit_lut3d_upload(&l, nullptr), "upload tiny cube");
        CHECK(fdit_lut3d_apply_f32(din, dout, W, H, &l, qnan, nullptr) == cudaErrorInvalidValue,
              "lut3d nan strength rejected");
        CHECK(fdit_lut3d_apply_f32(din, din + 3, W, H, &l, 1.0f, nullptr) == cudaErrorInvalidValue,
              "lut3d partial overlap rejected");
        l.domain_min[0] = 0.0f; l.domain_max[0] = 1e-42f;
        CHECK(fdit_lut3d_apply_f32(din, dout, W, H, &l, 1.0f, nullptr) == cudaErrorInvalidValue,
              "lut3d subnormal domain rejected");
        fdit_darkroom_params_t pl = fdit_darkroom_identity_params();
        pl.lut = &l; pl.lut_strength = 1.0f;
        CHECK(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pl, nullptr, 0, nullptr)
              == cudaErrorInvalidValue, "fused lut3d subnormal domain rejected");
        fdit_lut3d_free(&l);
        std::remove(p_cmt.c_str());

        /* (c) Overlong data line rejected instead of silently split */
        const std::string p_ldata = temp_path("fdit_cube_long_data.cube");
        CHECK(write_text(p_ldata, "LUT_3D_SIZE 2\n" + std::string(1500, ' ') + "0 0 0\n" + id2), "write long data");
        CHECK(fdit_lut3d_load_cube(p_ldata.c_str(), &l) != 0, "overlong data line must fail");
        std::remove(p_ldata.c_str());

        /* (d) Extra entry (N^3 + 1) rejected */
        const std::string p_ext = temp_path("fdit_cube_extra.cube");
        CHECK(write_text(p_ext, "LUT_3D_SIZE 2\n" + id2 + "0.5 0.5 0.5\n"), "write extra cube");
        CHECK(fdit_lut3d_load_cube(p_ext.c_str(), &l) != 0, "extra cube entry must fail");
        std::remove(p_ext.c_str());

        /* (e) Subnormal domain span rejected (1 / span -> Inf) */
        const std::string p_sub = temp_path("fdit_cube_subnorm.cube");
        CHECK(write_text(p_sub, "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1e-42 1 1\n" + id2), "write subnorm cube");
        CHECK(fdit_lut3d_load_cube(p_sub.c_str(), &l) != 0, "subnormal domain cube must fail");
        std::remove(p_sub.c_str());

        /* (f) Non-finite LUT_3D_INPUT_RANGE / DOMAIN_MAX rejected */
        const std::string p_nfin = temp_path("fdit_cube_nonfin.cube");
        CHECK(write_text(p_nfin, "LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0 inf\n" + id2), "write inf range cube");
        CHECK(fdit_lut3d_load_cube(p_nfin.c_str(), &l) != 0, "inf LUT_3D_INPUT_RANGE must fail");
        CHECK(write_text(p_nfin, "LUT_3D_SIZE 2\nDOMAIN_MAX nan 1 1\n" + id2), "write nan domain cube");
        CHECK(fdit_lut3d_load_cube(p_nfin.c_str(), &l) != 0, "nan DOMAIN_MAX must fail");
        std::remove(p_nfin.c_str());
    }

    /* 5. EXR streaming overflow guard & malformed header rejection */
    {
        const std::string p_exr = temp_path("fdit_bad_hdr.exr");
        std::vector<uint16_t> tiny(4u * 4u * 3u, 0x3C00u);
        fdit_exr_stream_t* es = fdit_exr_stream_open(p_exr.c_str(), 4, 4);
        CHECK(es != nullptr, "tiny exr open");
        CHECK(fdit_exr_stream_write_rows(es, tiny.data(), 1) == 0, "tiny exr row 0");
        CHECK(fdit_exr_stream_write_rows(es, tiny.data(), INT32_MAX) != 0, "tiny exr INT32_MAX rows rejected");
        CHECK(fdit_exr_stream_write_rows(es, tiny.data() + 12, 3) == 0, "tiny exr remaining 3 rows");
        CHECK(fdit_exr_stream_close(es) == 0, "tiny exr close");

        FILE* f = std::fopen(p_exr.c_str(), "rb");
        std::vector<uint8_t> raw;
        if (f) {
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (sz > 0) {
                raw.resize(static_cast<size_t>(sz));
                CHECK(std::fread(raw.data(), 1, raw.size(), f) == raw.size(), "read tiny exr bytes");
            }
            std::fclose(f);
        }
        auto find_bytes = [](const std::vector<uint8_t>& buf, const char* s) -> size_t {
            size_t sl = std::strlen(s);
            for (size_t i = 0; i + sl <= buf.size(); ++i) {
                if (std::memcmp(buf.data() + i, s, sl) == 0) return i;
            }
            return buf.size();
        };
        /* Missing displayWindow */
        size_t pos_dw = find_bytes(raw, "displayWindow");
        CHECK(pos_dw < raw.size(), "found displayWindow in test EXR");
        if (pos_dw < raw.size()) {
            std::vector<uint8_t> mut = raw;
            mut[pos_dw] = 'x';
            FILE* mf = std::fopen(p_exr.c_str(), "wb");
            if (mf) { std::fwrite(mut.data(), 1, mut.size(), mf); std::fclose(mf); }
            int32_t rw = 0, rh = 0;
            CHECK(fdit_exr_read_f16(p_exr.c_str(), &rw, &rh, nullptr, 0) != 0, "missing displayWindow rejected");
        }
        /* Non-NUL terminated chlist */
        size_t pos_cl = find_bytes(raw, "chlist");
        CHECK(pos_cl < raw.size(), "found chlist in test EXR");
        if (pos_cl < raw.size()) {
            std::vector<uint8_t> mut = raw;
            size_t sz_off = pos_cl + 7u; /* "chlist\0" */
            uint32_t cl_sz = static_cast<uint32_t>(mut[sz_off]) |
                             (static_cast<uint32_t>(mut[sz_off + 1]) << 8) |
                             (static_cast<uint32_t>(mut[sz_off + 2]) << 16) |
                             (static_cast<uint32_t>(mut[sz_off + 3]) << 24);
            size_t end_nul = sz_off + 4u + cl_sz - 1u;
            if (end_nul < mut.size()) {
                mut[end_nul] = 'Z';
                FILE* mf = std::fopen(p_exr.c_str(), "wb");
                if (mf) { std::fwrite(mut.data(), 1, mut.size(), mf); std::fclose(mf); }
                int32_t rw = 0, rh = 0;
                CHECK(fdit_exr_read_f16(p_exr.c_str(), &rw, &rh, nullptr, 0) != 0, "unterminated chlist rejected");
            }
        }
        std::remove(p_exr.c_str());
    }

    cudaFree(dws); cudaFree(dmask); cudaFree(dout); cudaFree(din);
    std::printf("[PASS] hardening regressions (NaN/Inf HDR no-crater, NaN sliders, overflow/alias, .cube, EXR)\n");
}

static void test_cudagraph_nonblocking() {
    const int32_t W = 128, H = 96;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t bytes = n * sizeof(float);
    const size_t wsb = fdit_darkroom_ws_bytes(W, H);

    std::vector<float> hin(n), heager(n), hr1(n), hr2(n);
    Rng rng(1337);
    for (size_t i = 0; i < n; ++i) hin[i] = 0.02f + 1.4f * rng.uniform();

    const float dmin[3] = {0.0f, 0.0f, 0.0f};
    const float dmax[3] = {1.5f, 1.5f, 1.5f};
    const float mat[3][3] = {
        {0.92f, 0.06f, 0.02f},
        {0.03f, 0.94f, 0.03f},
        {0.02f, 0.05f, 0.93f},
    };
    const float bias[3] = {0.01f, 0.0f, -0.005f};
    const std::string lut_p = temp_path("fdit_graph_17.cube");
    CHECK(write_affine_cube(lut_p.c_str(), 17, dmin, dmax, mat, bias), "write graph cube");
    fdit_lut3d_t lut{};
    CHECK(fdit_lut3d_load_cube(lut_p.c_str(), &lut) == 0, "load graph cube");
    std::remove(lut_p.c_str());

    /* Repeat 3 capture/instantiate/replay/destroy cycles: cycle 0 warms the one-time CUDA
     * driver graph metadata pool (~2 MiB), cycles 1 & 2 must show strictly 0 B VRAM delta! */
    long long leaks[3] = {0, 0, 0};
    for (int cyc = 0; cyc < 3; ++cyc) {
        size_t f0 = 0, f1 = 0, tot = 0;
        CK_CUDA(cudaDeviceSynchronize(), "cg pre sync");
        CK_CUDA(cudaMemGetInfo(&f0, &tot), "cg mem0");

        cudaStream_t st = nullptr;
        CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cg stream");
        float *din = nullptr, *dout = nullptr;
        void* dws = nullptr;
        CK_CUDA(cudaMalloc(&din, bytes), "cg in");
        CK_CUDA(cudaMalloc(&dout, bytes), "cg out");
        CK_CUDA(cudaMalloc(&dws, wsb), "cg ws");
        CK_CUDA(cudaMemcpyAsync(din, hin.data(), bytes, cudaMemcpyHostToDevice, st), "cg h2d");
        CK_CUDA(fdit_lut3d_upload(&lut, st), "cg lut upload");

        fdit_darkroom_params_t p = fdit_darkroom_params_from_studio(0.45f, 0.35f, 0.50f, FDIT_STOCK_PORTRA_400);
        p.lut = &lut;
        p.lut_strength = 0.5f;
        p.grain_seed = 4242u;

        if (cyc == 0) {
            /* Eager baseline on non-blocking stream */
            CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, st), "cg eager");
            CK_CUDA(cudaMemcpyAsync(heager.data(), dout, bytes, cudaMemcpyDeviceToHost, st), "cg eager d2h");
            CK_CUDA(cudaStreamSynchronize(st), "cg eager sync");
        }

        /* Capture entire multi-kernel pyramid + grain + bloom + halation + stock + LUT graph */
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "cg begin");
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, st), "cg body");
        CK_CUDA(cudaStreamEndCapture(st, &graph), "cg end");
        CK_CUDA(cudaGraphInstantiate(&exec, graph, 0), "cg instantiate");

        CK_CUDA(cudaMemsetAsync(dout, 0x7F, bytes, st), "cg poison 1");
        CK_CUDA(cudaGraphLaunch(exec, st), "cg launch 1");
        CK_CUDA(cudaMemcpyAsync(hr1.data(), dout, bytes, cudaMemcpyDeviceToHost, st), "cg d2h 1");
        CK_CUDA(cudaStreamSynchronize(st), "cg sync 1");

        CK_CUDA(cudaMemsetAsync(dout, 0x33, bytes, st), "cg poison 2");
        CK_CUDA(cudaGraphLaunch(exec, st), "cg launch 2");
        CK_CUDA(cudaMemcpyAsync(hr2.data(), dout, bytes, cudaMemcpyDeviceToHost, st), "cg d2h 2");
        CK_CUDA(cudaStreamSynchronize(st), "cg sync 2");

        CHECK(std::memcmp(hr1.data(), hr2.data(), bytes) == 0, "CUDA Graph replay 1 vs 2 mismatch");
        CHECK(std::memcmp(hr1.data(), heager.data(), bytes) == 0, "CUDA Graph replay vs eager mismatch");

        CK_CUDA(cudaGraphExecDestroy(exec), "cg exec destroy");
        CK_CUDA(cudaGraphDestroy(graph), "cg graph destroy");
        cudaFree(lut.dev_rgba);
        lut.dev_rgba = nullptr;
        cudaFree(dws); cudaFree(dout); cudaFree(din);
        CK_CUDA(cudaStreamDestroy(st), "cg stream destroy");
        CK_CUDA(cudaDeviceSynchronize(), "cg post sync");
        CK_CUDA(cudaMemGetInfo(&f1, &tot), "cg mem1");
        leaks[cyc] = static_cast<long long>(f0) - static_cast<long long>(f1);
    }
    fdit_lut3d_free(&lut);
    CHECK(leaks[1] == 0 && leaks[2] == 0,
          "CUDA Graph steady-state VRAM leak [%lld, %lld] B", leaks[1], leaks[2]);
    std::printf("[PASS] CUDA Graph capture (cudaStreamNonBlocking, 2x replay == eager bit-exact, steady leak=[%lld, %lld] B)\n",
                leaks[1], leaks[2]);
}

static void bench_resolution(int32_t W, int32_t H, const char* tag, bool use_f16) {
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    const size_t bytes = n * (use_f16 ? 2u : 4u);
    const size_t wsb = fdit_darkroom_ws_bytes(W, H);
    void *din = nullptr, *dout = nullptr, *dws = nullptr;
    CK_CUDA(cudaMalloc(&din, bytes), "b in");
    CK_CUDA(cudaMalloc(&dout, bytes), "b out");
    CK_CUDA(cudaMalloc(&dws, wsb), "b ws");
    /* 0x3F3F3F3F = 0.747f (FP32) triggers bloom, halation, filmic shoulder & grain on every pixel;
     * for FP16 use 0x3800 = 0.5h (all active non-zero midtone). */
    CK_CUDA(cudaMemset(din, use_f16 ? 0x3A : 0x3F, bytes), "b init");

    fdit_darkroom_params_t p = fdit_darkroom_params_from_studio(0.40f, 0.35f, 0.45f, FDIT_STOCK_PORTRA_400);
    cudaStream_t st; CK_CUDA(cudaStreamCreate(&st), "b st");
    cudaEvent_t e0, e1; CK_CUDA(cudaEventCreate(&e0), "e0"); CK_CUDA(cudaEventCreate(&e1), "e1");

    auto run_once = [&]() {
        if (use_f16) {
            fdit_darkroom_apply_f16(static_cast<const uint16_t*>(din), static_cast<uint16_t*>(dout),
                                    nullptr, W, H, 0, 0, H, &p, dws, wsb, st);
        } else {
            fdit_darkroom_apply_f32(static_cast<const float*>(din), static_cast<float*>(dout),
                                    nullptr, W, H, 0, 0, H, &p, dws, wsb, st);
        }
    };
    for (int i = 0; i < 5; ++i) run_once();
    CK_CUDA(cudaStreamSynchronize(st), "b warm");

    const int REPS = 20;
    float ms[REPS];
    for (int i = 0; i < REPS; ++i) {
        cudaEventRecord(e0, st);
        run_once();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms[i], e0, e1);
    }
    std::sort(ms, ms + REPS);
    float med = 0.5f * (ms[REPS / 2 - 1] + ms[REPS / 2]);
    double mpix = (static_cast<double>(W) * H) / 1e6;
    std::printf("BENCH %-4s (%dx%d) %-4s | med=%6.3f ms | %6.1f MP/s | ws=%.1f MiB | tot=%.1f MiB\n",
                tag, W, H, use_f16 ? "FP16" : "FP32", med, mpix / (med * 1e-3),
                wsb / 1048576.0, (2.0 * bytes + wsb) / 1048576.0);
    if (!use_f16 && W == 1024 && H == 1024) CHECK(med < 1.8f, "1K FP32 med=%.3f ms >= 1.8 ms", med);
    if (!use_f16 && W == 4096 && H == 4096) CHECK(med < 7.0f, "4K FP32 med=%.3f ms >= 7.0 ms", med);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
    cudaFree(dws); cudaFree(dout); cudaFree(din);
}

static void bench_8k_striped() {
    const int32_t W = 7680, H = 4320;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    fdit_darkroom_params_t p = fdit_darkroom_params_from_studio(0.40f, 0.35f, 0.45f, FDIT_STOCK_PORTRA_400);
    cudaStream_t st; CK_CUDA(cudaStreamCreate(&st), "8k st");
    cudaEvent_t e0, e1; CK_CUDA(cudaEventCreate(&e0), "8e0"); CK_CUDA(cudaEventCreate(&e1), "8e1");

    /* 8K FP32 host-to-host striped (strip_rows = 320, halo = 64 -> < 150 MiB VRAM!) */
    {
        std::vector<float> hin(n, 0.22f), hout(n, 0.0f);
        size_t peak = 0;
        size_t f0 = 0, f1 = 0, tot = 0;
        cudaMemGetInfo(&f0, &tot);
        cudaEventRecord(e0, st);
        CK_CUDA(fdit_darkroom_process_host_striped_f32(hin.data(), hout.data(), nullptr, W, H, 320, &p, &peak, st), "8k f32");
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        cudaMemGetInfo(&f1, &tot);
        double peak_mib = peak / 1048576.0;
        CHECK(peak_mib < 150.0, "8K FP32 peak VRAM %.1f MiB >= 150 MiB", peak_mib);
        CHECK(f0 == f1, "8K FP32 VRAM leak %lld B", static_cast<long long>(f0) - static_cast<long long>(f1));
        CHECK(std::isfinite(hout[0]) && hout[0] > 0.0f, "8K FP32 output sanity");
        std::printf("BENCH 8K   (%dx%d) FP32 striped (H2D+GPU+D2H, s=320) | %7.2f ms | peak_vram=%.1f MiB | leak=%lld B\n",
                    W, H, ms, peak_mib, static_cast<long long>(f0) - static_cast<long long>(f1));
    }
    /* 8K FP16 host-to-host striped (strip_rows = 384, halo = 64 -> ~80 MiB VRAM!) */
    {
        std::vector<uint16_t> hin(n, fdit_f32_to_f16_bits(0.22f)), hout(n, 0u);
        size_t peak = 0;
        size_t f0 = 0, f1 = 0, tot = 0;
        cudaMemGetInfo(&f0, &tot);
        cudaEventRecord(e0, st);
        CK_CUDA(fdit_darkroom_process_host_striped_f16(hin.data(), hout.data(), nullptr, W, H, 384, &p, &peak, st), "8k f16");
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        cudaMemGetInfo(&f1, &tot);
        double peak_mib = peak / 1048576.0;
        CHECK(peak_mib < 150.0, "8K FP16 peak VRAM %.1f MiB >= 150 MiB", peak_mib);
        CHECK(f0 == f1, "8K FP16 VRAM leak %lld B", static_cast<long long>(f0) - static_cast<long long>(f1));
        std::printf("BENCH 8K   (%dx%d) FP16 striped (H2D+GPU+D2H, s=384) | %7.2f ms | peak_vram=%.1f MiB | leak=%lld B\n",
                    W, H, ms, peak_mib, static_cast<long long>(f0) - static_cast<long long>(f1));
    }
    /* 8K GPU-only strip kernel time (median of 5 full 8K passes without PCIe overhead) */
    {
        const int32_t srows = 320, pad_h = 320 + 128 + 8;
        const size_t wsb = fdit_darkroom_ws_bytes(W, pad_h);
        const size_t in_b = static_cast<size_t>(pad_h) * W * 3u * 4u;
        const size_t out_b = static_cast<size_t>(srows) * W * 3u * 4u;
        float *din = nullptr, *dout = nullptr; void* dws = nullptr;
        cudaMalloc(&din, in_b); cudaMalloc(&dout, out_b); cudaMalloc(&dws, wsb);
        cudaMemset(din, 0x3E, in_b);
        float ms[5];
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(e0, st);
            for (int32_t y0 = 0; y0 < H; y0 += srows) {
                int32_t cnt = (y0 + srows <= H) ? srows : (H - y0);
                int32_t in_y0 = (y0 > 64) ? ((y0 - 64) & ~7) : 0;
                int32_t in_y1 = (y0 + cnt + 64 < H) ? (y0 + cnt + 64) : H;
                fdit_darkroom_apply_f32(din, dout, nullptr, W, in_y1 - in_y0, in_y0, y0 - in_y0, cnt, &p, dws, wsb, st);
            }
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[r], e0, e1);
        }
        std::sort(ms, ms + 5);
        std::printf("BENCH 8K   (%dx%d) FP32 GPU-only strip compute      | %7.2f ms | peak_vram=%.1f MiB\n",
                    W, H, ms[2], (in_b + out_b + wsb) / 1048576.0);
        cudaFree(dws); cudaFree(dout); cudaFree(din);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
}

/* Minimal binary PPM (P6) reader/writer for zero-dep real-image testing. */
static bool load_ppm(const char* path, int32_t& W, int32_t& H, std::vector<float>& srgb) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    char magic[4] = {0};
    int w = 0, h = 0, maxv = 0;
    if (std::fscanf(fp, "%2s", magic) != 1 || std::strcmp(magic, "P6") != 0) { std::fclose(fp); return false; }
    auto skip_ws = [&]() {
        int c;
        while ((c = std::fgetc(fp)) != EOF) {
            if (c == '#') { while ((c = std::fgetc(fp)) != EOF && c != '\n') {} }
            else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { std::ungetc(c, fp); break; }
        }
    };
    skip_ws(); if (std::fscanf(fp, "%d", &w) != 1) { std::fclose(fp); return false; }
    skip_ws(); if (std::fscanf(fp, "%d", &h) != 1) { std::fclose(fp); return false; }
    skip_ws(); if (std::fscanf(fp, "%d", &maxv) != 1 || maxv != 255) { std::fclose(fp); return false; }
    std::fgetc(fp); /* single whitespace after maxv */
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    std::vector<uint8_t> raw(n);
    if (std::fread(raw.data(), 1, n, fp) != n) { std::fclose(fp); return false; }
    std::fclose(fp);
    W = static_cast<int32_t>(w); H = static_cast<int32_t>(h);
    srgb.resize(n);
    for (size_t i = 0; i < n; ++i) srgb[i] = static_cast<float>(raw[i]) * (1.0f / 255.0f);
    return true;
}

static bool save_ppm(const char* path, int32_t W, int32_t H, const std::vector<float>& srgb) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    std::fprintf(fp, "P6\n%d %d\n255\n", W, H);
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H) * 3u;
    std::vector<uint8_t> raw(n);
    for (size_t i = 0; i < n; ++i) {
        float v = std::max(0.0f, std::min(1.0f, srgb[i]));
        raw[i] = static_cast<uint8_t>(v * 255.0f + 0.5f);
    }
    bool ok = (std::fwrite(raw.data(), 1, n, fp) == n);
    std::fclose(fp);
    return ok;
}

static void run_real_image(const char* ppm_path, const char* out_dir) {
    int32_t W = 0, H = 0;
    std::vector<float> src_srgb;
    if (!load_ppm(ppm_path, W, H, src_srgb)) {
        CHECK(false, "failed to load PPM %s", ppm_path);
        return;
    }
    const size_t n = src_srgb.size();
    const size_t wsb = fdit_darkroom_ws_bytes(W, H);
    float *din = nullptr, *dout = nullptr; void* dws = nullptr;
    CK_CUDA(cudaMalloc(&din, n * 4u), "real in");
    CK_CUDA(cudaMalloc(&dout, n * 4u), "real out");
    CK_CUDA(cudaMalloc(&dws, wsb), "real ws");
    CK_CUDA(cudaMemcpy(din, src_srgb.data(), n * 4u, cudaMemcpyHostToDevice), "real h2d");

    std::vector<float> dst_srgb(n), dst_lin(n);

    /* 1. Identity passthrough on real image */
    fdit_darkroom_params_t pid = fdit_darkroom_identity_params();
    pid.input_is_srgb = 1; pid.output_is_srgb = 1;
    CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &pid, dws, wsb, nullptr), "real id");
    CK_CUDA(cudaMemcpy(dst_srgb.data(), dout, n * 4u, cudaMemcpyDeviceToHost), "real id d2h");
    float id_err = 0.0f;
    for (size_t i = 0; i < n; ++i) id_err = std::max(id_err, std::fabs(src_srgb[i] - dst_srgb[i]));
    CHECK(id_err < 1e-4f, "real identity err=%.3e", id_err);
    std::printf("REAL identity (%dx%d): max_err=%.2e\n", W, H, id_err);

    /* 2. Build a subtle warm editorial 33^3 .cube LUT for real image test */
    const std::string lut_path = std::string(out_dir) + "/warm_editorial_33.cube";
    const float dmin[3] = {0.0f, 0.0f, 0.0f}, dmax[3] = {1.0f, 1.0f, 1.0f};
    const float mat[3][3] = {
        {1.02f, 0.01f, -0.01f},
        {0.00f, 1.00f,  0.00f},
        {-0.01f, 0.02f, 0.96f},
    };
    const float bias[3] = {0.001f, 0.000f, 0.001f};
    CHECK(write_affine_cube(lut_path.c_str(), 33, dmin, dmax, mat, bias), "real write lut");
    fdit_lut3d_t lut{};
    CHECK(fdit_lut3d_load_cube(lut_path.c_str(), &lut) == 0, "real load lut");
    CK_CUDA(fdit_lut3d_upload(&lut, nullptr), "real upload lut");

    struct Preset { const char* name; fdit_film_stock_t stock; float tex; float atm; float grd; bool use_lut; bool save_exr; };
    const Preset presets[] = {
        {"agx_neutral",  FDIT_STOCK_AGX_NEUTRAL,  0.35f, 0.30f, 0.35f, false, false},
        {"portra_400",   FDIT_STOCK_PORTRA_400,   0.35f, 0.30f, 0.35f, false, true},
        {"vision3_500t", FDIT_STOCK_VISION3_500T, 0.35f, 0.35f, 0.40f, false, false},
        {"trix_400",     FDIT_STOCK_TRIX_400,     0.45f, 0.25f, 1.00f, false, false},
        {"portra_cube",  FDIT_STOCK_PORTRA_400,   0.30f, 0.25f, 0.25f, true,  false},
    };
    for (const auto& pr : presets) {
        fdit_darkroom_params_t p = fdit_darkroom_params_from_studio(pr.tex, pr.atm, pr.grd, pr.stock);
        p.input_is_srgb = 1;
        p.output_is_srgb = 1;
        p.clamp_output = 1;
        if (pr.use_lut) { p.lut = &lut; p.lut_strength = 0.5f; }
        CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, nullptr), pr.name);
        CK_CUDA(cudaMemcpy(dst_srgb.data(), dout, n * 4u, cudaMemcpyDeviceToHost), pr.name);

        const std::string out_ppm = std::string(out_dir) + "/" + pr.name + ".ppm";
        CHECK(save_ppm(out_ppm.c_str(), W, H, dst_srgb), "save %s", out_ppm.c_str());

        fdit_rubric_result_t rub{};
        CHECK(fdit_rubric_eval_rgb_f32(src_srgb.data(), dst_srgb.data(), nullptr, nullptr, W, H, 1, &rub) == 0, "rubric real");
        std::printf("REAL %-13s | src_beta=%.3f dst_beta=%.3f | dE_mean=%.2f dE_p95=%.2f | mid=%+.2f%% bokeh=%+.2f%%\n",
                    pr.name, rub.src_psd_beta, rub.dst_psd_beta,
                    rub.skin_delta_e_mean, rub.skin_delta_e_p95,
                    rub.mid_var_delta_pct, rub.bokeh_var_delta_pct);

        if (pr.save_exr) {
            /* Export true linear 16-bit Half OpenEXR & verify header + bit-exact readback! */
            p.output_is_srgb = 0;
            p.clamp_output = 0;
            CK_CUDA(fdit_darkroom_apply_f32(din, dout, nullptr, W, H, 0, 0, H, &p, dws, wsb, nullptr), "real exr gpu");
            CK_CUDA(cudaMemcpy(dst_lin.data(), dout, n * 4u, cudaMemcpyDeviceToHost), "real exr d2h");
            const std::string exr_p = std::string(out_dir) + "/" + pr.name + "_linear_f16.exr";
            CHECK(fdit_exr_write_f32_as_f16(exr_p.c_str(), dst_lin.data(), W, H) == 0, "write real exr");
            int32_t ew = 0, eh = 0;
            std::vector<uint16_t> back(n);
            CHECK(fdit_exr_read_f16(exr_p.c_str(), &ew, &eh, back.data(), back.size()) == 0, "verify real exr");
            CHECK(ew == W && eh == H, "real exr dims");
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) {
                if (back[i] != fdit_f32_to_f16_bits(dst_lin[i])) ++bad;
            }
            CHECK(bad == 0u, "real exr readback mismatches=%zu", bad);
            std::printf("REAL EXR verified bit-exact: %s (%dx%d, HALF B/G/R, NO_COMPRESSION)\n", exr_p.c_str(), ew, eh);
        }
    }
    fdit_lut3d_free(&lut);
    cudaFree(dws); cudaFree(dout); cudaFree(din);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--real-ppm") == 0) {
        run_real_image(argv[2], argv[3]);
    } else {
        test_identity_and_args();
        test_freq_sep_and_mask();
        test_fitzpatrick_grain_and_strip_invariance();
        test_bloom_halation_and_stocks();
        test_cube_lut3d();
        test_openexr_and_8k_streaming();
        test_rubric_synthetic_psd();
        test_determinism_and_vram_leak();
        test_nan_inf_and_hardening();
        test_cudagraph_nonblocking();

        const char* skip_b = std::getenv("FDIT_SKIP_BENCH");
        if (!(skip_b && skip_b[0] == '1')) {
            bench_resolution(1024, 1024, "1K", false);
            bench_resolution(1024, 1024, "1K", true);
            bench_resolution(2048, 2048, "2K", false);
            bench_resolution(2048, 2048, "2K", true);
            bench_resolution(4096, 4096, "4K", false);
            bench_resolution(4096, 4096, "4K", true);
            bench_8k_striped();
        }
    }

    if (g_fail == 0) std::printf("ALL DARKROOM FX TESTS PASSED\n");
    else std::printf("DARKROOM FX FAILED: %d check(s)\n", g_fail);
    return (g_fail == 0) ? 0 : 1;
}
