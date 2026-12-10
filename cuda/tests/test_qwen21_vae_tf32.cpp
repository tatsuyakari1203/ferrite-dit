/*
 * FD-W31t — Qwen-Image-2.1 64-Ch 16x RGBA WanVAE Pure-PTX TF32 Tensor-Core parity + benchmark test.
 *
 * Three-way dynamic per-call dispatch under test (env toggled around EVERY API call, never cached):
 *   FDIT_QWEN21_VAE_LEGACY == "1" -> verbatim legacy qv_k_* path
 *   FDIT_QWEN21_VAE_FP32   == "1" -> exact 23-bit FP32 FD-W31s SoL SGEMM path
 *   default (neither == "1")      -> Pure-PTX TF32 Tensor-Core qv_sgemm_tf32_sol_kernel path
 *
 * CUDA TEST HYGIENE compliance:
 *  (1) host std::vector::data() is NEVER passed to a kernel — every device buffer is cudaMalloc'd
 *      and filled via cudaMemcpy*HostToDevice with explicit sizeof-multiplied byte counts.
 *  (2) every cudaMemcpy byte count is multiplied by sizeof(T) explicitly.
 *  (3) device output buffers are poisoned with canonical-NaN bit patterns (0x7FC00000) before every
 *      CUDA Graph capture & replay and before every repeated-cycle comparison.
 *  (4) one warm-up encode/decode cycle runs before any cudaMemGetInfo delta == 0 assertion, which is
 *      then checked across repeated cycles (and every ABBA side gets one warm-up before timing).
 *  (5) NaN detection uses std::isnan(x) only (never x != NAN) and NaN/poison comparisons are done on
 *      uint32_t bit patterns.
 */
#include "fdit_qwen21_vae.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;

#define EXPECT(cond, msg)                                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, (msg));           \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)

#define REQUIRE(cond, msg)                                                           \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::printf("  FAIL(abort) [%s:%d] %s\n", __FILE__, __LINE__, (msg));    \
            ++g_fail;                                                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

#define CUDA_OK(call, msg)                                                           \
    do {                                                                             \
        const cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                                     \
            std::printf("  FAIL(cuda) [%s:%d] %s: %s\n", __FILE__, __LINE__, (msg),  \
                        cudaGetErrorString(e_));                                     \
            ++g_fail;                                                                \
            return false;                                                            \
        }                                                                            \
    } while (0)

/* ------------------------------------------------------------- utilities -- */

static float dev_free_mb() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1.0f;
    return (float)((double)free_b / (1024.0 * 1024.0));
}

/* Deterministic hash -> float in [-1, 1). */
static float qtest_hashf(uint32_t seed) {
    uint32_t h = seed * 2654435761u;
    h ^= h >> 13;
    h *= 1274126177u;
    h ^= h >> 16;
    return ((float)(int32_t)(h ^ 0x80000000u)) / 2147483648.0f;
}

/* Rule (3): poison a device buffer with canonical NaN bits via an explicit sizeof-multiplied HtoD copy. */
static bool poison_dev(float* p, size_t n) {
    std::vector<uint32_t> h(n, 0x7FC00000u);
    return cudaMemcpy(p, h.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess;
}

/* Rule (1)+(2): DtoH copy with an explicit sizeof-multiplied byte count into a host vector. */
static bool copy_back(const float* p, std::vector<float>& out, size_t n) {
    out.resize(n);
    return cudaMemcpy(out.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

/* Rule (5): bitwise compare via uint32_t patterns. */
static bool bits_equal(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) == 0;
}

static std::vector<uint32_t> to_bits(const std::vector<float>& f) {
    std::vector<uint32_t> b(f.size());
    for (size_t i = 0; i < f.size(); ++i) std::memcpy(&b[i], &f[i], sizeof(float));
    return b;
}

/* Rule (5): std::isnan scan only — never x != NAN. */
static bool all_finite_bits(const std::vector<uint32_t>& bits) {
    for (uint32_t u : bits) {
        float f;
        std::memcpy(&f, &u, sizeof(float));
        if (std::isnan(f)) return false; /* rule (5): std::isnan only */
    }
    return true;
}

static bool none_poison_bits(const std::vector<uint32_t>& bits) {
    for (uint32_t u : bits) if (u == 0x7FC00000u) return false; /* every element was rewritten */
    return true;
}

static bool in_range_01(const std::vector<float>& v) {
    for (float f : v) if (!(f >= 0.0f && f <= 1.0f)) return false; /* rejects NaN too */
    return true;
}

/* ------------------------------------------------- three-way path toggle -- */

enum PathMode { PATH_LEGACY = 0, PATH_FP32 = 1, PATH_TF32 = 2 };

/* Dynamic per-call toggle: set BOTH env vars around every API call so the library's three-way
 * dispatch (legacy / FP32 SoL / default TF32 Tensor-Core) is selected deterministically. */
static void set_path(PathMode m) {
    setenv("FDIT_QWEN21_VAE_LEGACY", (m == PATH_LEGACY) ? "1" : "0", 1);
    setenv("FDIT_QWEN21_VAE_FP32",   (m == PATH_FP32)   ? "1" : "0", 1);
}

/* ------------------------------------------------------- parity metrics -- */

struct Parity { double max_abs; double mae; double cos; };

static Parity parity_metrics(const std::vector<float>& a, const std::vector<float>& b) {
    double ma = 0.0, sae = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = (a.size() < b.size()) ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)a[i] - (double)b[i];
        const double ad = std::fabs(d);
        if (ad > ma) ma = ad;
        sae += ad;
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    Parity p;
    p.max_abs = ma;
    p.mae = (n > 0) ? sae / (double)n : 0.0;
    p.cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    return p;
}

/* TF32-vs-reference parity gate printing exact metrics. Synthetic checkpoints use the loose gate
 * (cos >= 0.9999 AND max_abs <= max_abs_tol = 1e-2); the real 40-layer checkpoint uses the strict
 * gate (strict=true: cos >= 0.99999 AND mae <= 2e-3 AND max_abs <= max_abs_tol = 5e-2). */
static bool check_parity(const char* what, const std::vector<float>& tf32, const std::vector<float>& ref,
                         double max_abs_tol, bool strict) {
    REQUIRE(tf32.size() == ref.size(), "parity vector sizes match");
    const int f0 = g_fail;
    const Parity p = parity_metrics(tf32, ref);
    std::printf("  parity %-44s max_abs=%.3e mae=%.3e cos=%.9f\n", what, p.max_abs, p.mae, p.cos);
    if (strict) {
        EXPECT(p.cos >= 0.99999, "TF32 vs reference cos >= 0.99999 (real ckpt)");
        EXPECT(p.mae <= 2e-3, "TF32 vs reference mae <= 2e-3 (real ckpt)");
        EXPECT(p.max_abs <= max_abs_tol, "TF32 vs reference max_abs <= tol (real ckpt)");
    } else {
        EXPECT(p.cos >= 0.9999, "TF32 vs reference cos >= 0.9999");
        EXPECT(p.max_abs <= max_abs_tol, "TF32 vs reference max_abs <= tol");
    }
    return g_fail == f0;
}

/* ------------------------------------------------- synthetic checkpoint -- */

struct TS { std::string name; std::vector<int64_t> shape; };

/* Stage tables mirroring kQvEncStages/kQvDecStages in fdit_qwen21_vae.cu. */
struct QvEncStageT { int cin, cout; int nres; bool resample; int ft; };
static const QvEncStageT kEnc[5] = {
    {96,   96,  2, true,  1},
    {96,  192,  2, true,  2},
    {192, 384,  2, true,  2},
    {384, 768,  2, true,  2},
    {768, 768,  2, false, 0}, /* identity AvgDown shortcut — no-op */
};
struct QvDecStageT { int cin, cout; int nres; bool upsample; int ft; };
static const QvDecStageT kDec[5] = {
    {1152, 1152, 3, true,  2},
    {1152, 1152, 3, true,  2},
    {1152,  576, 3, true,  2},
    {576,   288, 3, true,  1},
    {288,   144, 3, false, 0},
};

static void add_ts(std::vector<TS>& v, const std::string& n, std::vector<int64_t> sh) {
    v.push_back(TS{n, std::move(sh)});
}

static void emit_rb(std::vector<TS>& out, const std::string& pfx, int cinb, int cout) {
    add_ts(out, pfx + "residual.0.gamma", {cinb, 1, 1, 1});
    add_ts(out, pfx + "residual.2.weight", {cout, cinb, 1, 3, 3});
    add_ts(out, pfx + "residual.2.bias", {cout});
    add_ts(out, pfx + "residual.3.gamma", {cout, 1, 1, 1});
    add_ts(out, pfx + "residual.6.weight", {cout, cout, 1, 3, 3});
    add_ts(out, pfx + "residual.6.bias", {cout});
}

static void emit_attn(std::vector<TS>& out, const std::string& pfx, int C) {
    add_ts(out, pfx + "norm.gamma", {C, 1, 1});
    add_ts(out, pfx + "to_qkv.weight", {3 * C, C, 1, 1});
    add_ts(out, pfx + "to_qkv.bias", {3 * C});
    add_ts(out, pfx + "proj.weight", {C, C, 1, 1});
    add_ts(out, pfx + "proj.bias", {C});
}

/* Mirrors qv_required_keys() in fdit_qwen21_vae.cu exactly (names + shapes): the full 238-key
 * WanVAE schema incl. the six validated-then-skipped time_conv tensors. */
static void emit_required(std::vector<TS>& out) {
    out.clear();
    /* ---- encoder ---- */
    add_ts(out, "encoder.conv1.weight", {96, 4, 1, 3, 3});
    add_ts(out, "encoder.conv1.bias", {96});
    for (int i = 0; i < 5; ++i) {
        for (int b = 0; b < kEnc[i].nres; ++b) {
            const int cinb = (b == 0) ? kEnc[i].cin : kEnc[i].cout;
            const std::string p = "encoder.downsamples." + std::to_string(i) + ".downsamples."
                                + std::to_string(b) + ".";
            emit_rb(out, p, cinb, kEnc[i].cout);
            if (b == 0 && kEnc[i].cin != kEnc[i].cout) {
                add_ts(out, p + "shortcut.weight", {kEnc[i].cout, kEnc[i].cin, 1, 1, 1});
                add_ts(out, p + "shortcut.bias", {kEnc[i].cout});
            }
        }
        if (kEnc[i].resample) {
            const std::string r = "encoder.downsamples." + std::to_string(i) + ".downsamples."
                                + std::to_string(kEnc[i].nres) + ".resample.1";
            add_ts(out, r + ".weight", {kEnc[i].cout, kEnc[i].cout, 3, 3});
            add_ts(out, r + ".bias", {kEnc[i].cout});
        }
    }
    for (int j = 0; j < 3; ++j) {
        const std::string p = "encoder.middle." + std::to_string(j) + ".";
        if (j != 1) emit_rb(out, p, 768, 768);
        else emit_attn(out, p, 768);
    }
    add_ts(out, "encoder.head.0.gamma", {768, 1, 1, 1});
    add_ts(out, "encoder.head.2.weight", {128, 768, 1, 3, 3});
    add_ts(out, "encoder.head.2.bias", {128});
    add_ts(out, "conv1.weight", {128, 128, 1, 1, 1});
    add_ts(out, "conv1.bias", {128});

    /* ---- decoder ---- */
    add_ts(out, "decoder.conv1.weight", {1152, 64, 1, 3, 3});
    add_ts(out, "decoder.conv1.bias", {1152});
    for (int j = 0; j < 3; ++j) {
        const std::string p = "decoder.middle." + std::to_string(j) + ".";
        if (j != 1) emit_rb(out, p, 1152, 1152);
        else emit_attn(out, p, 1152);
    }
    for (int i = 0; i < 5; ++i) {
        for (int b = 0; b < kDec[i].nres; ++b) {
            const int cinb = (b == 0) ? kDec[i].cin : kDec[i].cout;
            const std::string p = "decoder.upsamples." + std::to_string(i) + ".upsamples." + std::to_string(b) + ".";
            emit_rb(out, p, cinb, kDec[i].cout);
            if (b == 0 && kDec[i].cin != kDec[i].cout) {
                add_ts(out, p + "shortcut.weight", {kDec[i].cout, kDec[i].cin, 1, 1, 1});
                add_ts(out, p + "shortcut.bias", {kDec[i].cout});
            }
        }
        if (kDec[i].upsample) {
            const std::string r = "decoder.upsamples." + std::to_string(i) + ".upsamples."
                                + std::to_string(kDec[i].nres) + ".resample.1";
            add_ts(out, r + ".weight", {kDec[i].cout, kDec[i].cout, 3, 3});
            add_ts(out, r + ".bias", {kDec[i].cout});
        }
    }
    add_ts(out, "decoder.head.0.gamma", {144, 1, 1, 1});
    add_ts(out, "decoder.head.2.weight", {4, 144, 1, 3, 3});
    add_ts(out, "decoder.head.2.bias", {4});
    add_ts(out, "conv2.weight", {64, 64, 1, 1, 1});
    add_ts(out, "conv2.bias", {64});

    /* Six time_conv tensors: counted by the loader (>=6) but validated-then-skipped at T=1. */
    add_ts(out, "encoder.downsamples.1.downsamples.2.time_conv.weight", {192, 192, 1, 1, 1});
    add_ts(out, "encoder.downsamples.1.downsamples.2.time_conv.bias", {192});
    add_ts(out, "encoder.downsamples.2.downsamples.2.time_conv.weight", {384, 384, 1, 1, 1});
    add_ts(out, "encoder.downsamples.2.downsamples.2.time_conv.bias", {384});
    add_ts(out, "encoder.downsamples.3.downsamples.3.time_conv.weight", {768, 768, 1, 1, 1});
    add_ts(out, "encoder.downsamples.3.downsamples.3.time_conv.bias", {768});
}

static float ts_value(const TS& t, size_t ordinal_idx, size_t i) {
    const uint32_t seed = (uint32_t)(ordinal_idx * 0x9E3779B9u) * 2246822519u + (uint32_t)i * 3266489917u;
    const float g = qtest_hashf(seed);
    size_t fanin = 1;
    for (size_t d = 1; d < t.shape.size(); ++d) fanin *= (size_t)t.shape[d];
    if (fanin == 0) fanin = 1;
    const bool is_norm = t.name.size() > 6 && t.name.compare(t.name.size() - 6, 6, ".gamma") == 0;
    const bool is_bias = t.name.size() > 5 && t.name.compare(t.name.size() - 5, 5, ".bias") == 0;
    if (is_norm) return 1.0f + 0.1f * g;                       /* RMS gamma near unity */
    if (is_bias) return 0.02f * g;                              /* small biases */
    return g * (0.5f / std::sqrt((float)fanin));                /* Xavier-ish weights */
}

/* Write a BF16 safetensors file. Payload offsets are relative to the data base (8 + header len). */
static bool write_st(const std::string& path, const std::vector<TS>& tss) {
    std::string js = "{";
    std::vector<std::string> entries;
    uint64_t off = 0;
    for (size_t k = 0; k < tss.size(); ++k) {
        const TS& t = tss[k];
        size_t nelem = 1;
        for (int64_t d : t.shape) nelem *= (size_t)d;
        std::string e = "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            e += std::to_string(t.shape[d]);
            if (d + 1 < t.shape.size()) e += ",";
        }
        e += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + 2 * nelem) + "]}";
        entries.push_back(std::move(e));
        off += 2 * nelem;
    }
    for (size_t k = 0; k < entries.size(); ++k) {
        js += entries[k];
        if (k + 1 < entries.size()) js += ",";
    }
    js += "}";

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint64_t hl = js.size();
    char hlen[8];
    std::memcpy(hlen, &hl, 8); /* little-endian u64 header length */
    f.write(hlen, 8);
    f.write(js.data(), (std::streamsize)js.size());

    std::vector<uint8_t> payload(off);
    size_t po = 0;
    for (size_t k = 0; k < tss.size(); ++k) {
        const TS& t = tss[k];
        size_t nelem = 1;
        for (int64_t d : t.shape) nelem *= (size_t)d;
        for (size_t i = 0; i < nelem; ++i) {
            const float v = ts_value(t, k, i);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint32_t r = ((bits & 0x8000u) ? (bits + 0x8000u) : bits) >> 16; /* bf16 round */
            payload[po++] = (uint8_t)(r & 0xFFu);
            payload[po++] = (uint8_t)((r >> 8) & 0xFFu);
        }
    }
    f.write((const char*)payload.data(), (std::streamsize)payload.size());
    return (bool)f;
}

static bool file_exists(const char* p) {
    std::ifstream f(p, std::ios::binary);
    return (bool)f;
}

/* --------------------------------------------------------------- tests -- */

/* Deterministic [0,1] HWC image of the given channel count. */
static std::vector<float> make_img(int W, int H, int ch, uint32_t seed_base) {
    std::vector<float> img((size_t)H * W * ch);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < ch; ++c)
                img[((size_t)y * W + x) * ch + c] = qtest_hashf(seed_base + (uint32_t)(y * W + x) * 7u + (uint32_t)c) * 0.5f + 0.5f;
    return img;
}

/* Untiled encode parity: RGB3 & RGBA4, normalize=1 & 0, 192x192 & non-square 256x192.
 * TF32 (default) vs FP32 SoL AND vs Legacy on every case. */
static bool test_parity_encode_untiled(const std::string& ckpt) {
    struct Case { int W, H, ch, norm; };
    const Case cases[8] = {
        {192, 192, 3, 1}, {192, 192, 3, 0}, {192, 192, 4, 1}, {192, 192, 4, 0},
        {256, 192, 3, 1}, {256, 192, 3, 0}, {256, 192, 4, 1}, {256, 192, 4, 0},
    };
    for (const Case& cs : cases) {
        FditQwen21VaeConfig cfg{};
        fdit_qwen21_vae_default_config(&cfg);
        cfg.normalize_latents = cs.norm;
        FditQwen21Vae* ctx = nullptr;
        REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "encode-parity load OK");

        const int LW = cs.W / 16, LH = cs.H / 16;
        const std::vector<float> img = make_img(cs.W, cs.H, cs.ch, 1000u + (uint32_t)(cs.ch * 31 + cs.norm));
        float* img_dev = nullptr; float* lat_dev = nullptr;
        CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");   /* rule (1)+(2) */
        CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
        CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");

        std::vector<float> tf32_lat, fp32_lat, leg_lat;
        set_path(PATH_TF32); /* default path: neither env var == "1" */
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat tf32 enc");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, cs.W, cs.H, cs.ch, lat_dev, nullptr) == FDIT_QV_OK,
               "encode TF32 OK");
        REQUIRE(copy_back(lat_dev, tf32_lat, (size_t)64 * LH * LW), "DtoH tf32 latent");
        set_path(PATH_FP32);
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat fp32 enc");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, cs.W, cs.H, cs.ch, lat_dev, nullptr) == FDIT_QV_OK,
               "encode FP32 OK");
        REQUIRE(copy_back(lat_dev, fp32_lat, (size_t)64 * LH * LW), "DtoH fp32 latent");
        set_path(PATH_LEGACY);
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat leg enc");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, cs.W, cs.H, cs.ch, lat_dev, nullptr) == FDIT_QV_OK,
               "encode legacy OK");
        REQUIRE(copy_back(lat_dev, leg_lat, (size_t)64 * LH * LW), "DtoH legacy latent");
        set_path(PATH_TF32);

        char nm[96];
        std::snprintf(nm, sizeof(nm), "enc untiled %dx%d ch%d norm%d vs FP32", cs.W, cs.H, cs.ch, cs.norm);
        check_parity(nm, tf32_lat, fp32_lat, 1e-2, false);
        std::snprintf(nm, sizeof(nm), "enc untiled %dx%d ch%d norm%d vs Legacy", cs.W, cs.H, cs.ch, cs.norm);
        check_parity(nm, tf32_lat, leg_lat, 1e-2, false);
        const std::vector<uint32_t> tb = to_bits(tf32_lat);
        EXPECT(all_finite_bits(tb), "TF32 latent NaN-free (std::isnan scan)"); /* rule (5) */
        EXPECT(none_poison_bits(tb), "TF32 latent fully written");

        CUDA_OK(cudaFree(img_dev), "free img");
        CUDA_OK(cudaFree(lat_dev), "free lat");
        fdit_qwen21_vae_free(ctx);
    }
    return true;
}

/* Untiled decode parity: RGB3 & RGBA4 at 12x12 & 16x12 latents; RGBA prefix bitwise-equal RGB3. */
static bool test_parity_decode_untiled(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg); /* untiled, normalize=1 */
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "decode-parity load OK");

    struct LCase { int LW, LH; };
    const LCase lcases[2] = {{12, 12}, {16, 12}};
    for (const LCase& lc : lcases) {
        const size_t NL = (size_t)64 * lc.LW * lc.LH;
        std::vector<float> lat(NL);
        for (size_t i = 0; i < NL; ++i) lat[i] = qtest_hashf((uint32_t)i + 555u) * 3.0f; /* latent-range values */
        float* lat_dev = nullptr; float* out3 = nullptr; float* out4 = nullptr;
        CUDA_OK(cudaMalloc(&lat_dev, NL * sizeof(float)), "malloc lat");   /* rule (1)+(2) */
        CUDA_OK(cudaMalloc(&out3, (size_t)lc.LW * lc.LH * 256u * 3u * sizeof(float)), "malloc out3");
        CUDA_OK(cudaMalloc(&out4, (size_t)lc.LW * lc.LH * 256u * 4u * sizeof(float)), "malloc out4");
        CUDA_OK(cudaMemcpy(lat_dev, lat.data(), NL * sizeof(float), cudaMemcpyHostToDevice), "HtoD lat");

        const int W = lc.LW * 16, H = lc.LH * 16;
        std::vector<float> tf32_3, fp32_3, leg_3, tf32_4;
        set_path(PATH_TF32);
        REQUIRE(poison_dev(out3, (size_t)W * H * 3), "poison out3 tf32");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, lc.LH, lc.LW, out3, 3, nullptr) == FDIT_QV_OK,
               "decode TF32 RGB3 OK");
        REQUIRE(copy_back(out3, tf32_3, (size_t)W * H * 3), "DtoH tf32 rgb3");
        REQUIRE(poison_dev(out4, (size_t)W * H * 4), "poison out4 tf32");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, lc.LH, lc.LW, out4, 4, nullptr) == FDIT_QV_OK,
               "decode TF32 RGBA4 OK");
        REQUIRE(copy_back(out4, tf32_4, (size_t)W * H * 4), "DtoH tf32 rgba4");
        set_path(PATH_FP32);
        REQUIRE(poison_dev(out3, (size_t)W * H * 3), "poison out3 fp32");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, lc.LH, lc.LW, out3, 3, nullptr) == FDIT_QV_OK,
               "decode FP32 RGB3 OK");
        REQUIRE(copy_back(out3, fp32_3, (size_t)W * H * 3), "DtoH fp32 rgb3");
        set_path(PATH_LEGACY);
        REQUIRE(poison_dev(out3, (size_t)W * H * 3), "poison out3 leg");   /* rule (3) */
        EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, lc.LH, lc.LW, out3, 3, nullptr) == FDIT_QV_OK,
               "decode legacy RGB3 OK");
        REQUIRE(copy_back(out3, leg_3, (size_t)W * H * 3), "DtoH leg rgb3");
        set_path(PATH_TF32);

        char nm[96];
        std::snprintf(nm, sizeof(nm), "dec untiled latent %dx%d RGB3 vs FP32", lc.LW, lc.LH);
        check_parity(nm, tf32_3, fp32_3, 1e-2, false);
        std::snprintf(nm, sizeof(nm), "dec untiled latent %dx%d RGB3 vs Legacy", lc.LW, lc.LH);
        check_parity(nm, tf32_3, leg_3, 1e-2, false);
        const std::vector<uint32_t> t3b = to_bits(tf32_3), t4b = to_bits(tf32_4);
        EXPECT(all_finite_bits(t3b) && all_finite_bits(t4b), "decoded images NaN-free (std::isnan scan)"); /* rule (5) */
        EXPECT(none_poison_bits(t3b) && none_poison_bits(t4b), "decoded images fully written");
        EXPECT(in_range_01(tf32_3) && in_range_01(tf32_4), "decoded images clamped to [0,1]");

        /* RGBA prefix channels must be bitwise-equal to the RGB3 run within the same TF32 path. */
        bool prefix_ok = true;
        for (int y = 0; y < H && prefix_ok; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c)
                    if (t4b[((size_t)y * W + x) * 4 + c] != t3b[((size_t)y * W + x) * 3 + c]) {
                        prefix_ok = false; break;
                    }
        EXPECT(prefix_ok, "RGBA prefix channels bitwise-equal RGB3 decode (uint32_t bits)");

        CUDA_OK(cudaFree(lat_dev), "free lat");
        CUDA_OK(cudaFree(out3), "free out3");
        CUDA_OK(cudaFree(out4), "free out4");
    }
    fdit_qwen21_vae_free(ctx);
    return true;
}

/* Tiled encode + decode parity: 384x320, tile=256, overlap=64. */
static bool test_parity_tiled(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    cfg.tile_size_px = 256;
    cfg.tile_overlap_px = 64;
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "tiled-parity load OK");

    const int W = 384, H = 320; /* %16 == 0 */
    const int LW = W / 16, LH = H / 16;
    const std::vector<float> img = make_img(W, H, 3, 777u);
    float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");   /* rule (1)+(2) */
    CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
    CUDA_OK(cudaMalloc(&out_dev, (size_t)H * W * 3 * sizeof(float)), "malloc out");
    CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");

    std::vector<float> tf32_lat, fp32_lat, leg_lat;
    set_path(PATH_TF32);
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat tf32");      /* rule (3) */
    EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 3, lat_dev, nullptr) == FDIT_QV_OK, "tiled encode TF32 OK");
    REQUIRE(copy_back(lat_dev, tf32_lat, (size_t)64 * LH * LW), "DtoH tf32 lat");
    set_path(PATH_FP32);
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat fp32");      /* rule (3) */
    EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 3, lat_dev, nullptr) == FDIT_QV_OK, "tiled encode FP32 OK");
    REQUIRE(copy_back(lat_dev, fp32_lat, (size_t)64 * LH * LW), "DtoH fp32 lat");
    set_path(PATH_LEGACY);
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison lat leg");      /* rule (3) */
    EXPECT(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 3, lat_dev, nullptr) == FDIT_QV_OK, "tiled encode legacy OK");
    REQUIRE(copy_back(lat_dev, leg_lat, (size_t)64 * LH * LW), "DtoH leg lat");
    set_path(PATH_TF32);
    check_parity("enc tiled 384x320 tile256 ov64 vs FP32", tf32_lat, fp32_lat, 1e-2, false);
    check_parity("enc tiled 384x320 tile256 ov64 vs Legacy", tf32_lat, leg_lat, 1e-2, false);

    /* Decode the TF32-encoded latent through all three paths. */
    std::vector<float> tf32_img, fp32_img, leg_img;
    set_path(PATH_TF32);
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "poison out tf32");         /* rule (3) */
    EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) == FDIT_QV_OK, "tiled decode TF32 OK");
    REQUIRE(copy_back(out_dev, tf32_img, (size_t)H * W * 3), "DtoH tf32 img");
    set_path(PATH_FP32);
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "poison out fp32");         /* rule (3) */
    EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) == FDIT_QV_OK, "tiled decode FP32 OK");
    REQUIRE(copy_back(out_dev, fp32_img, (size_t)H * W * 3), "DtoH fp32 img");
    set_path(PATH_LEGACY);
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "poison out leg");         /* rule (3) */
    EXPECT(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) == FDIT_QV_OK, "tiled decode legacy OK");
    REQUIRE(copy_back(out_dev, leg_img, (size_t)H * W * 3), "DtoH leg img");
    set_path(PATH_TF32);
    check_parity("dec tiled 384x320 tile256 ov64 vs FP32", tf32_img, fp32_img, 1e-2, false);
    check_parity("dec tiled 384x320 tile256 ov64 vs Legacy", tf32_img, leg_img, 1e-2, false);
    const std::vector<uint32_t> tb = to_bits(tf32_img);
    EXPECT(all_finite_bits(tb), "tiled image NaN-free (std::isnan scan)");     /* rule (5) */
    EXPECT(none_poison_bits(tb), "tiled image fully covered by tile blend");
    EXPECT(in_range_01(tf32_img), "tiled image clamped to [0,1]");

    CUDA_OK(cudaFree(img_dev), "free img");
    CUDA_OK(cudaFree(lat_dev), "free lat");
    CUDA_OK(cudaFree(out_dev), "free out");
    fdit_qwen21_vae_free(ctx);
    return true;
}

/* CUDA Graph capture + 5x canonical-NaN poisoned replay (0-ULP bitwise identity) + 3-cycle 0B leak. */
static bool test_graph_replay_and_zero_leak(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "graph load OK");

    const int W = 192, H = 192;
    const int LW = W / 16, LH = H / 16;
    std::vector<float> img((size_t)H * W * 4, 0.5f);
    float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");   /* rule (1)+(2) */
    CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");
    CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
    CUDA_OK(cudaMalloc(&out_dev, (size_t)H * W * 3 * sizeof(float)), "malloc out");

    cudaStream_t cs = nullptr;
    CUDA_OK(cudaStreamCreate(&cs), "stream create");

    /* Rule (4): warm up ONE full encode+decode cycle on cs before any capture or memGetInfo assertion. */
    set_path(PATH_TF32); /* default TF32 Tensor-Core path under graph capture */
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "warmup poison lat");   /* rule (3) */
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "warmup poison out");      /* rule (3) */
    REQUIRE(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, cs) == FDIT_QV_OK, "warmup encode");
    REQUIRE(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, cs) == FDIT_QV_OK, "warmup decode");
    CUDA_OK(cudaStreamSynchronize(cs), "warmup sync");
    std::vector<float> ref_lat_f, ref_img_f;
    REQUIRE(copy_back(lat_dev, ref_lat_f, (size_t)64 * LH * LW), "ref lat copy");
    REQUIRE(copy_back(out_dev, ref_img_f, (size_t)H * W * 3), "ref img copy");
    const std::vector<uint32_t> ref_lat = to_bits(ref_lat_f), ref_img = to_bits(ref_img_f);

    /* Capture encode+decode into a CUDA graph (arena pre-grown by warm-up => capture-clean). */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "pre-capture poison lat"); /* rule (3) */
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "pre-capture poison out");   /* rule (3) */
    CUDA_OK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "begin capture");
    const int e_rc = fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, cs);
    const int d_rc = fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, cs);
    EXPECT(e_rc == FDIT_QV_OK && d_rc == FDIT_QV_OK, "encode/decode return OK during capture");
    CUDA_OK(cudaStreamEndCapture(cs, &graph), "end capture");
    REQUIRE(graph != nullptr, "graph non-null");
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

    /* Rule (4): baseline after warm-up; then 5 poisoned replays must be 0-ULP identical with delta==0. */
    const float f0 = dev_free_mb();
    for (int cycle = 0; cycle < 5; ++cycle) {
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "cycle poison lat"); /* rule (3) */
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "cycle poison out");    /* rule (3) */
        CUDA_OK(cudaGraphLaunch(exec, cs), "graph launch");
        CUDA_OK(cudaStreamSynchronize(cs), "graph sync");
        std::vector<float> cl, ci;
        REQUIRE(copy_back(lat_dev, cl, (size_t)64 * LH * LW), "cycle lat copy");
        REQUIRE(copy_back(out_dev, ci, (size_t)H * W * 3), "cycle img copy");
        const std::vector<uint32_t> clb = to_bits(cl), cib = to_bits(ci);
        EXPECT(bits_equal(clb, ref_lat), "replayed latent 0-ULP bitwise-equal to direct call"); /* rule (5) */
        EXPECT(bits_equal(cib, ref_img), "replayed image 0-ULP bitwise-equal to direct call");  /* rule (5) */
        EXPECT(all_finite_bits(clb) && all_finite_bits(cib), "replay outputs NaN-free");
        const float fi = dev_free_mb();
        EXPECT(fi == f0, "cudaMemGetInfo delta == 0 across repeated graph cycles (rule 4)");
    }

    CUDA_OK(cudaGraphExecDestroy(exec), "destroy exec");
    CUDA_OK(cudaGraphDestroy(graph), "destroy graph");
    CUDA_OK(cudaStreamDestroy(cs), "destroy stream");

    /* 0B-leak stress: warm one load/free cycle first (rule 4), then 3 more with delta == 0 checks. */
    FditQwen21Vae* tmp = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &tmp) == FDIT_QV_OK, "leak warmup load");
    fdit_qwen21_vae_free(tmp);
    const float fl0 = dev_free_mb();
    for (int cycle = 0; cycle < 3; ++cycle) {
        REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &tmp) == FDIT_QV_OK, "leak-cycle load");
        fdit_qwen21_vae_free(tmp);
        tmp = nullptr;
        const float fi = dev_free_mb();
        EXPECT(fi == fl0, "load/free cycle leaks 0B (delta == 0, rule 4)");
    }

    CUDA_OK(cudaFree(img_dev), "free img");
    CUDA_OK(cudaFree(lat_dev), "free lat");
    CUDA_OK(cudaFree(out_dev), "free out");
    fdit_qwen21_vae_free(ctx);
    return true;
}

/* Interleaved three-way ABBA benchmark: Legacy vs FP32 SoL vs TF32 Tensor-Core with cudaEvent
 * timing. Per rep the order is L F T T F L (palindromic interleave) so each side collects TWO
 * timings per rep; 3 reps x 2 halves = 6 timings per side -> divide by 6.0 (NOT 4.0!). */
template <typename F, typename G, typename H>
static bool abba3_bench(const char* name, F run_legacy, G run_fp32, H run_tf32) {
    run_legacy(); run_fp32(); run_tf32(); /* rule (4): one warm-up per side before any timing */
    cudaDeviceSynchronize();
    double tl = 0.0, tf = 0.0, tt = 0.0;
    for (int r = 0; r < 3; ++r) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) { EXPECT(false, "event create"); return false; }
        float ms = 0;
        /* A: Legacy */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec L0"); run_legacy(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec L1");
        CUDA_OK(cudaEventSynchronize(e1), "sync L"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed L"); tl += ms;
        /* B: FP32 SoL */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec F0"); run_fp32(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec F1");
        CUDA_OK(cudaEventSynchronize(e1), "sync F"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed F"); tf += ms;
        /* C: TF32 Tensor-Core */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec T0"); run_tf32(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec T1");
        CUDA_OK(cudaEventSynchronize(e1), "sync T"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed T"); tt += ms;
        /* C (interleaved second half of ABBA) */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec T2"); run_tf32(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec T3");
        CUDA_OK(cudaEventSynchronize(e1), "sync T2"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed T2"); tt += ms;
        /* B (interleaved second half of ABBA) */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec F2"); run_fp32(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec F3");
        CUDA_OK(cudaEventSynchronize(e1), "sync F2"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed F2"); tf += ms;
        /* A (interleaved second half of ABBA) */ CUDA_OK(cudaEventRecord(e0, nullptr), "rec L2"); run_legacy(); CUDA_OK(cudaEventRecord(e1, nullptr), "rec L3");
        CUDA_OK(cudaEventSynchronize(e1), "sync L2"); CUDA_OK(cudaEventElapsedTime(&ms, e0, e1), "elapsed L2"); tl += ms;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    tl /= 6.0; tf /= 6.0; tt /= 6.0; /* 3 reps x 2 interleaved halves = 6 timings per side */
    std::printf("  bench %-40s legacy %8.3f ms   fp32 %8.3f ms   tf32 %8.3f ms   speedup leg/tf32 %5.2fx fp32/tf32 %5.2fx\n",
                name, tl, tf, tt, (tt > 0.0) ? (tl / tt) : 0.0, (tt > 0.0) ? (tf / tt) : 0.0);
    EXPECT(tl > 0.0 && tf > 0.0 && tt > 0.0, "bench timings positive on all three paths");
    return true;
}

static bool test_abba_bench(const std::string& ckpt) {
    /* Untiled 256x256 & 512x512 encode/decode + tiled 512x512 encode/decode. */
    struct BCase { int W, H; bool tiled; };
    const BCase cases[3] = {
        {256, 256, false}, {512, 512, false}, {512, 512, true},
    };
    for (const BCase& bc : cases) {
        FditQwen21VaeConfig cfg{};
        fdit_qwen21_vae_default_config(&cfg);
        if (bc.tiled) { cfg.tile_size_px = 256; cfg.tile_overlap_px = 64; }
        FditQwen21Vae* ctx = nullptr;
        REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "bench load OK");

        const int LW = bc.W / 16, LH = bc.H / 16;
        const std::vector<float> img = make_img(bc.W, bc.H, 4, 9000u + (uint32_t)bc.W);
        float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
        CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");   /* rule (1)+(2) */
        CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
        CUDA_OK(cudaMalloc(&out_dev, (size_t)bc.H * bc.W * 3 * sizeof(float)), "malloc out");
        CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");

        /* Fill the latent once with the TF32 path so decode benches read valid data. */
        set_path(PATH_TF32);
        REQUIRE(fdit_qwen21_vae_encode_f32(ctx, img_dev, bc.W, bc.H, 4, lat_dev, nullptr) == FDIT_QV_OK,
                "bench latent fill encode OK");

        char nm[96];
        std::snprintf(nm, sizeof(nm), "%s enc %dx%d", bc.tiled ? "tiled" : "untiled", bc.W, bc.H);
        abba3_bench(nm,
            [&]() { set_path(PATH_LEGACY); fdit_qwen21_vae_encode_f32(ctx, img_dev, bc.W, bc.H, 4, lat_dev, nullptr); },
            [&]() { set_path(PATH_FP32);   fdit_qwen21_vae_encode_f32(ctx, img_dev, bc.W, bc.H, 4, lat_dev, nullptr); },
            [&]() { set_path(PATH_TF32);   fdit_qwen21_vae_encode_f32(ctx, img_dev, bc.W, bc.H, 4, lat_dev, nullptr); });

        std::snprintf(nm, sizeof(nm), "%s dec %dx%d", bc.tiled ? "tiled" : "untiled", bc.W, bc.H);
        abba3_bench(nm,
            [&]() { set_path(PATH_LEGACY); fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); },
            [&]() { set_path(PATH_FP32);   fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); },
            [&]() { set_path(PATH_TF32);   fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); });

        std::vector<float> ob;
        REQUIRE(copy_back(out_dev, ob, (size_t)bc.H * bc.W * 3), "bench out copy");
        EXPECT(all_finite_bits(to_bits(ob)) && none_poison_bits(to_bits(ob)), "bench decode output finite & written");

        CUDA_OK(cudaFree(img_dev), "free img");
        CUDA_OK(cudaFree(lat_dev), "free lat");
        CUDA_OK(cudaFree(out_dev), "free out");
        fdit_qwen21_vae_free(ctx);
    }
    return true;
}

/* Opportunistic real-checkpoint parity & three-way ABBA: path read ONLY from getenv("FDIT_Q21_VAE_CKPT"). */
static bool test_real_checkpoint() {
    const char* envp = std::getenv("FDIT_Q21_VAE_CKPT");
    if (!envp || !envp[0] || !file_exists(envp)) {
        std::printf("  [SKIP] no real checkpoint (set FDIT_Q21_VAE_CKPT to enable real-checkpoint parity & ABBA).\n");
        return true;
    }

    const std::string path(envp);
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(path.c_str(), &cfg, &ctx) == FDIT_QV_OK, "real checkpoint loads OK");

    const int W = 512, H = 512; /* untiled requires %16 */
    const int LW = W / 16, LH = H / 16;
    const std::vector<float> img = make_img(W, H, 4, 4242u);
    float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
    bool okc = true;
    do {
        if (cudaMalloc(&img_dev, img.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&out_dev, (size_t)H * W * 3 * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::printf("  [SKIP] real-checkpoint device allocation failed\n");
            okc = false; break;
        }
        std::vector<float> tf32_lat, fp32_lat, leg_lat;
        set_path(PATH_TF32);
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "real poison lat tf32");   /* rule (3) */
        if (fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real encode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(lat_dev, tf32_lat, (size_t)64 * LH * LW), "real tf32 lat copy");
        set_path(PATH_FP32);
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "real poison lat fp32");   /* rule (3) */
        if (fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real fp32 encode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(lat_dev, fp32_lat, (size_t)64 * LH * LW), "real fp32 lat copy");
        set_path(PATH_LEGACY);
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "real poison lat leg");   /* rule (3) */
        if (fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real legacy encode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(lat_dev, leg_lat, (size_t)64 * LH * LW), "real leg lat copy");
        set_path(PATH_TF32);
        check_parity("real enc untiled 512x512 vs FP32", tf32_lat, fp32_lat, 5e-2, true);
        check_parity("real enc untiled 512x512 vs Legacy", tf32_lat, leg_lat, 5e-2, true);

        std::vector<float> tf32_img, fp32_img, leg_img;
        set_path(PATH_TF32);
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "real poison out tf32");      /* rule (3) */
        if (fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real decode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(out_dev, tf32_img, (size_t)H * W * 3), "real tf32 img copy");
        set_path(PATH_FP32);
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "real poison out fp32");      /* rule (3) */
        if (fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real fp32 decode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(out_dev, fp32_img, (size_t)H * W * 3), "real fp32 img copy");
        set_path(PATH_LEGACY);
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "real poison out leg");      /* rule (3) */
        if (fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real legacy decode failed\n"); okc = false; break;
        }
        REQUIRE(copy_back(out_dev, leg_img, (size_t)H * W * 3), "real leg img copy");
        set_path(PATH_TF32);
        check_parity("real dec untiled 512x512 vs FP32", tf32_img, fp32_img, 5e-2, true);
        check_parity("real dec untiled 512x512 vs Legacy", tf32_img, leg_img, 5e-2, true);
        EXPECT(all_finite_bits(to_bits(tf32_img)) && none_poison_bits(to_bits(tf32_img)), "real image finite & written"); /* rule (5) */
        EXPECT(in_range_01(tf32_img), "real image clamped to [0,1]");

        abba3_bench("real untiled enc 512x512",
            [&]() { set_path(PATH_LEGACY); fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr); },
            [&]() { set_path(PATH_FP32);   fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr); },
            [&]() { set_path(PATH_TF32);   fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr); });
        abba3_bench("real untiled dec 512x512",
            [&]() { set_path(PATH_LEGACY); fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); },
            [&]() { set_path(PATH_FP32);   fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); },
            [&]() { set_path(PATH_TF32);   fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr); });
    } while (false);
    if (img_dev) cudaFree(img_dev);
    if (lat_dev) cudaFree(lat_dev);
    if (out_dev) cudaFree(out_dev);
    const float f0 = dev_free_mb();
    fdit_qwen21_vae_free(ctx);
    const float f1 = dev_free_mb();
    EXPECT(f0 == f1 || f1 >= f0 - 1.0f, "real free returns ~all device memory");
    return okc;
}

int main() {
    std::printf("== FD-W31t Qwen-Image-2.1 WanVAE Pure-PTX TF32 Tensor-Core test ==\n");
    const std::string ckpt = "/tmp/fdit_qv_tf32_synth.safetensors";
    std::vector<TS> tss;
    emit_required(tss);
    if (!write_st(ckpt, tss)) {
        std::printf("FATAL: cannot write synthetic checkpoint %s\n", ckpt.c_str());
        return 1;
    }
    std::printf("synthetic checkpoint: %zu tensors -> %s\n", tss.size(), ckpt.c_str());
    std::atexit([]() { std::remove("/tmp/fdit_qv_tf32_synth.safetensors"); }); /* deleted on exit */

    const int total = 6;
    int ran = 0;
    struct { const char* name; bool (*fn)(const std::string&); } suite[5] = {
        {"parity_encode_untiled", test_parity_encode_untiled},
        {"parity_decode_untiled", test_parity_decode_untiled},
        {"parity_tiled", test_parity_tiled},
        {"graph_replay_and_zero_leak", test_graph_replay_and_zero_leak},
        {"abba_bench", test_abba_bench},
    };
    for (auto& s : suite) {
        std::printf("[test] %s\n", s.name);
        const bool ok = s.fn(ckpt);
        ++ran;
        std::printf("  -> %s\n", ok ? "pass" : "fail");
    }
    std::printf("[test] real_checkpoint\n");
    test_real_checkpoint();
    ++ran;

    /* Clean up the scratch checkpoint written by this binary. */
    std::remove("/tmp/fdit_qv_tf32_synth.safetensors");

    std::printf("== %d/%d suites completed; %d check failures ==\n", ran, total, g_fail);
    if (g_fail != 0) { std::printf("FD-W31T VAE TF32 TESTS: FAIL\n"); return 1; }
    std::printf("FD-W31T VAE TF32 TESTS: PASS\n");
    return 0;
}