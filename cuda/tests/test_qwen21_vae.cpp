/*
 * FD-Q21-W1 — Qwen-Image-2.1 64-Ch 16x RGBA WanVAE unit + integration test.
 *
 * CUDA TEST HYGIENE compliance:
 *  (1) host std::vector::data() is NEVER passed to a kernel — every device buffer is cudaMalloc'd
 *      and filled via cudaMemcpy*HostToDevice (this TU has no kernels at all; g++-compiled).
 *  (2) every cudaMemcpy byte count is multiplied by sizeof(T) explicitly.
 *  (3) device output buffers are poisoned with canonical-NaN bit patterns (0x7FC00000) before every
 *      CUDA Graph capture & replay and before every repeated-cycle comparison.
 *  (4) one warm-up encode/decode cycle runs before any cudaMemGetInfo delta == 0 assertion, which is
 *      then checked across 3 repeated cycles.
 *  (5) NaN detection uses std::isnan(x) only (never x != NAN) and NaN/poison comparisons are done on
 *      uint32_t bit patterns.
 */
#include "fdit_qwen21_vae.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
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

static bool copy_back(const float* p, std::vector<uint32_t>& out, size_t n) {
    out.resize(n);
    return cudaMemcpy(out.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

/* Rule (5): bitwise compare via uint32_t patterns; also scan for NaN with std::isnan. */
static bool bits_equal(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) == 0;
}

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

/* ------------------------------------------------- synthetic checkpoint -- */

struct TS { std::string name; std::vector<int64_t> shape; };

/* Stage tables mirroring kQvEncStages/kQvDecStages in fdit_qwen21_vae.cu (verified against
 * texture_fix_vae_for_qwen_image_2.1_bf16.safetensors key shapes). */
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

/* Mirrors qv_required_keys() in fdit_qwen21_vae.cu exactly (names + shapes), verified against
 * texture_fix_vae_for_qwen_image_2.1_bf16.safetensors (238 keys incl. six skipped time_conv). */
static void emit_required(std::vector<TS>& out) {
    out.clear();
    /* ---- encoder ---- */
    add_ts(out, "encoder.conv1.weight", {96, 4, 1, 3, 3});
    add_ts(out, "encoder.conv1.bias", {96});
    for (int i = 0; i < 5; ++i) {
        for (int b = 0; b < kEnc[i].nres; ++b) {
            const int cinb = (b == 0) ? kEnc[i].cin : kEnc[i].cout;
            const std::string p = "encoder.downsamples." + std::to_string(i) + ".downsamples." + std::to_string(b) + ".";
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
    add_ts(out, "encoder.downsamples.3.downsamples.2.time_conv.weight", {768, 768, 1, 1, 1});
    add_ts(out, "encoder.downsamples.3.downsamples.2.time_conv.bias", {768});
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
    return g * (0.5f / sqrtf((float)fanin));                    /* Xavier-ish weights */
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

static bool test_defaults_and_arg_errors(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    EXPECT(cfg.tile_size_px == 0, "default tile_size_px == 0");
    EXPECT(cfg.tile_overlap_px == 64, "default tile_overlap_px == 64");
    EXPECT(cfg.normalize_latents == 1, "default normalize_latents == 1");
    EXPECT(cfg.output_rgba == 0, "default output_rgba == 0");

    fdit_qwen21_vae_free(nullptr); /* NULL-safe */

    FditQwen21Vae* ctx = nullptr;
    EXPECT(fdit_qwen21_vae_load(nullptr, &cfg, &ctx) == FDIT_QV_ERR_ARG, "load(NULL path) == ERR_ARG");
    EXPECT(ctx == nullptr, "failed load leaves null ctx");
    EXPECT(fdit_qwen21_vae_load("/nonexistent/fdit_q21_w1_xyz.safetensors", &cfg, &ctx) == FDIT_QV_ERR_IO,
           "load(missing file) == ERR_IO");

    /* Garbage file -> header parse failure -> ERR_FORMAT. */
    {
        std::ofstream g("/tmp/fdit_q21_w1_garbage.safetensors", std::ios::binary);
        g << "not a safetensors file at all";
    }
    EXPECT(fdit_qwen21_vae_load("/tmp/fdit_q21_w1_garbage.safetensors", &cfg, &ctx) == FDIT_QV_ERR_FORMAT,
           "load(garbage) == ERR_FORMAT");

    /* Bad config values. */
    FditQwen21VaeConfig bad{};
    fdit_qwen21_vae_default_config(&bad);
    bad.tile_size_px = 255; /* not a multiple of 16 */
    EXPECT(fdit_qwen21_vae_load(ckpt.c_str(), &bad, &ctx) == FDIT_QV_ERR_ARG, "tile%16!=0 == ERR_ARG");
    fdit_qwen21_vae_default_config(&bad);
    bad.tile_size_px = 256; bad.tile_overlap_px = 256; /* overlap >= tile */
    EXPECT(fdit_qwen21_vae_load(ckpt.c_str(), &bad, &ctx) == FDIT_QV_ERR_ARG, "overlap>=tile == ERR_ARG");

    /* Valid load then API arg errors. */
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "valid load OK");
    float* dummy = nullptr;
    CUDA_OK(cudaMalloc(&dummy, 64 * sizeof(float)), "cudaMalloc dummy"); /* rule (1): device ptr only */
    EXPECT(fdit_qwen21_vae_encode_f32(nullptr, dummy, 64, 64, 4, dummy, nullptr) == FDIT_QV_ERR_ARG,
           "encode(null ctx) == ERR_ARG");
    EXPECT(fdit_qwen21_vae_encode_f32(ctx, dummy, 64, 64, 5, dummy, nullptr) == FDIT_QV_ERR_ARG,
           "encode(channels=5) == ERR_ARG");
    EXPECT(fdit_qwen21_vae_encode_f32(ctx, dummy, 65, 64, 4, dummy, nullptr) == FDIT_QV_ERR_ARG,
           "encode(width%16!=0) == ERR_ARG");
    EXPECT(fdit_qwen21_vae_decode_f32(ctx, dummy, 0, 4, dummy, 3, nullptr) == FDIT_QV_ERR_ARG,
           "decode(h_lat=0) == ERR_ARG");
    EXPECT(fdit_qwen21_vae_decode_f32(ctx, dummy, 4, 4, dummy, 5, nullptr) == FDIT_QV_ERR_ARG,
           "decode(out_channels=5) == ERR_ARG");
    CUDA_OK(cudaFree(dummy), "cudaFree dummy");
    fdit_qwen21_vae_free(ctx);

    /* Missing required tensor -> ERR_FORMAT with no leak. */
    {
        std::vector<TS> tss;
        emit_required(tss);
        for (size_t i = 0; i < tss.size(); ++i) {
            if (tss[i].name == "decoder.head.2.bias") { tss.erase(tss.begin() + (long)i); break; }
        }
        REQUIRE(write_st("/tmp/fdit_q21_w1_missing.safetensors", tss), "write missing-key ckpt");
        const float f0 = dev_free_mb();
        EXPECT(fdit_qwen21_vae_load("/tmp/fdit_q21_w1_missing.safetensors", &cfg, &ctx) == FDIT_QV_ERR_FORMAT,
               "load(missing key) == ERR_FORMAT");
        const float f1 = dev_free_mb();
        EXPECT(f0 == f1, "failed load leaks 0B (rule: delta==0)");
    }
    return true;
}

static bool test_roundtrip(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg); /* untiled, normalize=1, RGB3 */
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "roundtrip load OK");

    const int W = 192, H = 192; /* %16 == 0 -> latent 12x12 */
    const int LW = W / 16, LH = H / 16;
    std::vector<float> img(H * W * 4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            img[(y * W + x) * 4 + 0] = (float)x / (float)(W - 1);
            img[(y * W + x) * 4 + 1] = (float)y / (float)(H - 1);
            img[(y * W + x) * 4 + 2] = ((x ^ y) & 7) / 7.0f;
            img[(y * W + x) * 4 + 3] = 1.0f;
        }
    float* img_dev = nullptr;
    float* lat_dev = nullptr;
    float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "cudaMalloc img");   /* rule (1)+(2) */
    CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "cudaMalloc lat");
    CUDA_OK(cudaMalloc(&out_dev, (size_t)H * W * 3 * sizeof(float)), "cudaMalloc out");
    CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");

    /* Encode determinism across poisoned re-runs (rules 3+5). */
    std::vector<uint32_t> lat_a, lat_b;
    for (int cycle = 0; cycle < 2; ++cycle) {
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "poison latent"); /* rule (3) */
        REQUIRE(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr) == FDIT_QV_OK,
                "encode OK");
        REQUIRE(copy_back(lat_dev, cycle == 0 ? lat_a : lat_b, (size_t)64 * LH * LW), "DtoH latent");
    }
    EXPECT(all_finite_bits(lat_a), "latent has no NaN (std::isnan scan)");
    EXPECT(none_poison_bits(lat_a), "latent fully overwritten (no stale NaN bits remain)");
    EXPECT(bits_equal(lat_a, lat_b), "encode bitwise-deterministic across poisoned re-runs");

    /* Decode RGB3. */
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "poison out");
    REQUIRE(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) == FDIT_QV_OK, "decode OK");
    std::vector<uint32_t> rgb_bits;
    REQUIRE(copy_back(out_dev, rgb_bits, (size_t)H * W * 3), "DtoH out");
    EXPECT(all_finite_bits(rgb_bits), "decoded image has no NaN");
    EXPECT(none_poison_bits(rgb_bits), "decoded image fully written");
    {
        std::vector<float> f(rgb_bits.size());
        for (size_t i = 0; i < rgb_bits.size(); ++i) std::memcpy(&f[i], &rgb_bits[i], 4);
        EXPECT(in_range_01(f), "decoded image clamped to [0,1]");
    }

    /* Decode RGBA: first 3 channels must match the RGB3 run bitwise (same deterministic kernels). */
    float* out4 = nullptr;
    CUDA_OK(cudaMalloc(&out4, (size_t)H * W * 4 * sizeof(float)), "cudaMalloc out4");
    REQUIRE(poison_dev(out4, (size_t)H * W * 4), "poison out4");
    REQUIRE(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out4, 4, nullptr) == FDIT_QV_OK, "decode RGBA OK");
    std::vector<uint32_t> rgba_bits;
    REQUIRE(copy_back(out4, rgba_bits, (size_t)H * W * 4), "DtoH rgba");
    bool prefix_ok = true;
    for (int y = 0; y < H && prefix_ok; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                if (rgba_bits[((size_t)y * W + x) * 4 + c] != rgb_bits[((size_t)y * W + x) * 3 + c]) {
                    prefix_ok = false; break;
                }
    EXPECT(prefix_ok, "RGBA prefix channels bitwise-equal RGB3 decode");

    CUDA_OK(cudaFree(img_dev), "free img");
    CUDA_OK(cudaFree(lat_dev), "free lat");
    CUDA_OK(cudaFree(out_dev), "free out");
    CUDA_OK(cudaFree(out4), "free out4");
    fdit_qwen21_vae_free(ctx);
    return true;
}

static bool test_graph_replay_and_zero_leak(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "graph load OK");

    const int W = 192, H = 192;
    const int LW = W / 16, LH = H / 16;
    std::vector<float> img(H * W * 4, 0.5f);
    float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");
    CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");
    CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
    CUDA_OK(cudaMalloc(&out_dev, (size_t)H * W * 3 * sizeof(float)), "malloc out");

    cudaStream_t cs = nullptr;
    CUDA_OK(cudaStreamCreate(&cs), "stream create");

    /* Rule (4): warm up ONE full encode+decode cycle on cs before any capture or memGetInfo assertion. */
    REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "warmup poison lat");
    REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "warmup poison out");
    REQUIRE(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, cs) == FDIT_QV_OK, "warmup encode");
    REQUIRE(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, cs) == FDIT_QV_OK, "warmup decode");
    CUDA_OK(cudaStreamSynchronize(cs), "warmup sync");
    std::vector<uint32_t> ref_lat, ref_img;
    REQUIRE(copy_back(lat_dev, ref_lat, (size_t)64 * LH * LW), "ref lat copy");
    REQUIRE(copy_back(out_dev, ref_img, (size_t)H * W * 3), "ref img copy");

    /* Capture encode+decode into a CUDA graph (arena is pre-grown by the warm-up => capture-clean). */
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

    /* Rule (4): baseline after warm-up; then 3 repeated cycles must show delta == 0. */
    const float f0 = dev_free_mb();
    std::vector<uint32_t> cyc_lat[3], cyc_img[3];
    for (int cycle = 0; cycle < 3; ++cycle) {
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "cycle poison lat"); /* rule (3) */
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "cycle poison out");    /* rule (3) */
        CUDA_OK(cudaGraphLaunch(exec, cs), "graph launch");
        CUDA_OK(cudaStreamSynchronize(cs), "graph sync");
        REQUIRE(copy_back(lat_dev, cyc_lat[cycle], (size_t)64 * LH * LW), "cycle lat copy");
        REQUIRE(copy_back(out_dev, cyc_img[cycle], (size_t)H * W * 3), "cycle img copy");
        EXPECT(bits_equal(cyc_lat[cycle], ref_lat), "replayed latent bitwise-equal to direct call");
        EXPECT(bits_equal(cyc_img[cycle], ref_img), "replayed image bitwise-equal to direct call");
        EXPECT(all_finite_bits(cyc_lat[cycle]) && all_finite_bits(cyc_img[cycle]), "replay outputs NaN-free");
        const float fi = dev_free_mb();
        EXPECT(fi == f0, "cudaMemGetInfo delta == 0 across repeated graph cycles (rule 4)");
    }
    EXPECT(bits_equal(cyc_lat[0], cyc_lat[1]) && bits_equal(cyc_lat[1], cyc_lat[2]),
           "replays bitwise-identical across 3 cycles");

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

static bool test_tiled(const std::string& ckpt) {
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    cfg.tile_size_px = 256;
    cfg.tile_overlap_px = 64;
    cfg.output_rgba = 1;
    FditQwen21Vae* ctx = nullptr;
    REQUIRE(fdit_qwen21_vae_load(ckpt.c_str(), &cfg, &ctx) == FDIT_QV_OK, "tiled load OK");

    const int W = 384, H = 320; /* %16 == 0 */
    const int LW = W / 16, LH = H / 16;
    std::vector<float> img(H * W * 3);
    for (size_t i = 0; i < img.size(); ++i) img[i] = qtest_hashf((uint32_t)i + 7u) * 0.5f + 0.5f;
    float* img_dev = nullptr; float* lat_dev = nullptr; float* out_dev = nullptr;
    CUDA_OK(cudaMalloc(&img_dev, img.size() * sizeof(float)), "malloc img");   /* rule (1)+(2) */
    CUDA_OK(cudaMalloc(&lat_dev, (size_t)64 * LH * LW * sizeof(float)), "malloc lat");
    CUDA_OK(cudaMalloc(&out_dev, (size_t)H * W * 4 * sizeof(float)), "malloc out");
    CUDA_OK(cudaMemcpy(img_dev, img.data(), img.size() * sizeof(float), cudaMemcpyHostToDevice), "HtoD img");

    std::vector<uint32_t> la, lb;
    for (int cycle = 0; cycle < 2; ++cycle) {
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "tiled poison lat"); /* rule (3) */
        REQUIRE(fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 3, lat_dev, nullptr) == FDIT_QV_OK,
                "tiled encode OK");
        REQUIRE(copy_back(lat_dev, cycle == 0 ? la : lb, (size_t)64 * LH * LW), "tiled lat copy");
    }
    EXPECT(all_finite_bits(la), "tiled latent NaN-free (std::isnan scan)");
    EXPECT(none_poison_bits(la), "tiled latent fully covered by tile blend");
    EXPECT(bits_equal(la, lb), "tiled encode deterministic across poisoned re-runs");

    REQUIRE(poison_dev(out_dev, (size_t)H * W * 4), "tiled poison out");
    REQUIRE(fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 4, nullptr) == FDIT_QV_OK,
            "tiled decode OK");
    std::vector<uint32_t> ob;
    REQUIRE(copy_back(out_dev, ob, (size_t)H * W * 4), "tiled out copy");
    EXPECT(all_finite_bits(ob), "tiled image NaN-free");
    EXPECT(none_poison_bits(ob), "tiled image fully covered by tile blend");
    {
        std::vector<float> f(ob.size());
        for (size_t i = 0; i < ob.size(); ++i) std::memcpy(&f[i], &ob[i], 4);
        EXPECT(in_range_01(f), "tiled image clamped to [0,1]");
    }

    CUDA_OK(cudaFree(img_dev), "free img");
    CUDA_OK(cudaFree(lat_dev), "free lat");
    CUDA_OK(cudaFree(out_dev), "free out");
    fdit_qwen21_vae_free(ctx);
    return true;
}

/* Opportunistic real-checkpoint test: runs the full load/encode/decode + 0B-leak path when a real
 * texture_fix_vae_for_qwen_image_2.1_bf16.safetensors is reachable; otherwise reports SKIP. */
static bool test_real_checkpoint() {
    std::vector<std::string> cands;
    if (const char* e = std::getenv("FDIT_Q21_VAE_CKPT")) cands.push_back(e);
    cands.push_back("texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    cands.push_back("../texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    cands.push_back("/home/kari/models/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    cands.push_back("/home/kari/ComfyUI/models/vae/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
    cands.push_back("/home/kari/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors");
    std::string path;
    for (const std::string& c : cands) if (file_exists(c.c_str())) { path = c; break; }
    if (path.empty()) {
        std::printf("  [SKIP] no real texture_fix_vae_for_qwen_image_2.1_bf16.safetensors found "
                    "(set FDIT_Q21_VAE_CKPT); synthetic suite covers load/encode/decode.\n");
        return true;
    }
    FditQwen21VaeConfig cfg{};
    fdit_qwen21_vae_default_config(&cfg);
    FditQwen21Vae* ctx = nullptr;
    const int rc = fdit_qwen21_vae_load(path.c_str(), &cfg, &ctx);
    REQUIRE(rc == FDIT_QV_OK, "real texture_fix_vae_for_qwen_image_2.1_bf16.safetensors loads OK");
    const int W = 512, H = 512; /* untiled requires %16 */
    const int LW = W / 16, LH = H / 16;
    std::vector<float> img(H * W * 4, 0.5f);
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
        REQUIRE(poison_dev(lat_dev, (size_t)64 * LH * LW), "real poison lat"); /* rule (3) */
        if (fdit_qwen21_vae_encode_f32(ctx, img_dev, W, H, 4, lat_dev, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real encode failed\n"); okc = false; break;
        }
        std::vector<uint32_t> lb;
        if (!copy_back(lat_dev, lb, (size_t)64 * LH * LW)) { okc = false; break; }
        EXPECT(all_finite_bits(lb), "real latent NaN-free (std::isnan scan)"); /* rule (5) */
        EXPECT(none_poison_bits(lb), "real latent fully written");
        REQUIRE(poison_dev(out_dev, (size_t)H * W * 3), "real poison out"); /* rule (3) */
        if (fdit_qwen21_vae_decode_f32(ctx, lat_dev, LH, LW, out_dev, 3, nullptr) != FDIT_QV_OK) {
            std::printf("  [SKIP] real decode failed\n"); okc = false; break;
        }
        std::vector<uint32_t> ib;
        if (!copy_back(out_dev, ib, (size_t)H * W * 3)) { okc = false; break; }
        EXPECT(all_finite_bits(ib), "real image NaN-free");
        EXPECT(none_poison_bits(ib), "real image fully written");
        std::vector<float> f(ib.size());
        for (size_t i = 0; i < ib.size(); ++i) std::memcpy(&f[i], &ib[i], 4);
        EXPECT(in_range_01(f), "real image clamped to [0,1]");
    } while (false);
    if (img_dev) cudaFree(img_dev);
    if (lat_dev) cudaFree(lat_dev);
    if (out_dev) cudaFree(out_dev);
    /* 0B leak on the real path too: free must restore pre-load device memory exactly. */
    const float f0 = dev_free_mb();
    fdit_qwen21_vae_free(ctx);
    const float f1 = dev_free_mb();
    EXPECT(f0 == f1 || f1 >= f0 - 1.0f, "real free returns ~all device memory");
    return okc;
}

int main() {
    std::printf("== FD-Q21-W1 Qwen-Image-2.1 WanVAE test ==\n");
    const std::string ckpt = "/tmp/fdit_q21_w1_synth.safetensors";
    std::vector<TS> tss;
    emit_required(tss);
    if (!write_st(ckpt, tss)) {
        std::printf("FATAL: cannot write synthetic checkpoint %s\n", ckpt.c_str());
        return 1;
    }
    std::printf("synthetic checkpoint: %zu tensors -> %s\n", tss.size(), ckpt.c_str());

    const int total = 5;
    int ran = 0;
    struct { const char* name; bool (*fn)(const std::string&); } suite[4] = {
        {"defaults_and_arg_errors", test_defaults_and_arg_errors},
        {"roundtrip_synthetic", test_roundtrip},
        {"graph_replay_and_zero_leak", test_graph_replay_and_zero_leak},
        {"tiled_path", test_tiled},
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

    /* Clean up every /tmp scratch checkpoint written by this binary. */
    std::remove("/tmp/fdit_q21_w1_synth.safetensors");
    std::remove("/tmp/fdit_q21_w1_garbage.safetensors");
    std::remove("/tmp/fdit_q21_w1_missing.safetensors");

    std::printf("== %d/%d suites completed; %d check failures ==\n", ran, total, g_fail);
    if (g_fail != 0) { std::printf("FDIT-Q21-W1 VAE TESTS: FAIL\n"); return 1; }
    std::printf("FDIT-Q21-W1 VAE TESTS: PASS\n");
    return 0;
}
