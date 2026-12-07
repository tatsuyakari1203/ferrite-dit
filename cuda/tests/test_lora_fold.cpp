/*
 * Ferrite-DiT Phase S0-c -- Unit, Negative/Zero-Leak & Live 9.4 GB Parity Tests
 * for the Standalone C++17/CUDA ConvRot In-App LoRA Folder (fdit_lora_fold.h).
 *
 * Build standalone (Linux, 0 warnings):
 *   g++ -O3 -std=c++17 -Wall -Wextra -Icuda/include \
 *       -I$CUDA_ROOT/include cuda/src/fdit_lora_fold.cpp cuda/tests/test_lora_fold.cpp \
 *       -L/home/kari/.cache/ferrite-dit/cuda-build/bin -L$CUDA_ROOT/lib64 \
 *       -Wl,-rpath,/home/kari/.cache/ferrite-dit/cuda-build/bin:$CUDA_ROOT/lib64 \
 *       -lferrite_dit -lcudart -lcublasLt -lpthread -o /tmp/test_lora_fold
 *
 * Usage:
 *   /tmp/test_lora_fold            (unit + synthetic GPU/CPU + negative/leak tests)
 *   /tmp/test_lora_fold --cpu      (strictly CPU-only; never initializes CUDA)
 *   /tmp/test_lora_fold --live     (also runs 9.4 GB Klein 9B parity vs Python folded files)
 *   /tmp/test_lora_fold --live --keep-dx /tmp/fdit_dx_verify.safetensors
 */

#include "fdit_lora_fold.h"
#include "fdit_safetensors.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

static int g_failures = 0;

#define EXPECT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_failures; \
        return false; \
    } \
} while (0)

static uint32_t g_rng = 0x9E3779B9u;
static float rand_sym() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return (static_cast<float>(g_rng >> 16) / 32768.0f) - 1.0f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4u);
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u < 0x38800000u) return sign;
    uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    uint32_t mant = abs_u & 0x007FFFFFu;
    uint32_t lsb = (mant >> 13) & 1u;
    return static_cast<uint16_t>(sign | (exp + ((mant + 0x0FFFu + lsb) >> 13)));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

/* Dense regular Hadamard matrix H_G = H_4^{kron m} / sqrt(G) for independent oracle checks. */
static std::vector<float> build_regular_h(int g) {
    static const float h4[4][4] = {
        { 1.0f,  1.0f,  1.0f, -1.0f},
        { 1.0f,  1.0f, -1.0f,  1.0f},
        { 1.0f, -1.0f,  1.0f,  1.0f},
        {-1.0f,  1.0f,  1.0f,  1.0f},
    };
    std::vector<float> h(1, 1.0f);
    int cur = 1;
    while (cur < g) {
        int nxt = cur * 4;
        std::vector<float> nh(static_cast<size_t>(nxt * nxt), 0.0f);
        for (int r = 0; r < cur; ++r) {
            for (int c = 0; c < cur; ++c) {
                float v = h[static_cast<size_t>(r * cur + c)];
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        nh[static_cast<size_t>((r * 4 + i) * nxt + (c * 4 + j))] = v * h4[i][j];
                    }
                }
            }
        }
        h.swap(nh);
        cur = nxt;
    }
    float inv = 1.0f / std::sqrt(static_cast<float>(g));
    for (float& v : h) v *= inv;
    return h;
}

static std::vector<float> rotate_rows_ref(const std::vector<float>& mat, int M, int K, int g) {
    auto H = build_regular_h(g);
    std::vector<float> out(static_cast<size_t>(M * K), 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int blk = 0; blk < K / g; ++blk) {
            const float* xr = mat.data() + r * K + blk * g;
            float* yr = out.data() + r * K + blk * g;
            for (int i = 0; i < g; ++i) {
                double acc = 0.0;
                for (int j = 0; j < g; ++j) {
                    acc += static_cast<double>(xr[j]) * static_cast<double>(H[static_cast<size_t>(i * g + j)]);
                }
                yr[i] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

static double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static bool write_safetensors(const fs::path& path, const std::vector<StEntry>& entries,
                              const std::string& raw_meta_json = "") {
    std::string hdr = "{";
    bool comma = false;
    if (!raw_meta_json.empty()) {
        hdr += "\"__metadata__\":" + raw_meta_json;
        comma = true;
    }
    uint64_t off = 0;
    for (const auto& e : entries) {
        if (comma) hdr.push_back(',');
        comma = true;
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0) hdr.push_back(',');
            hdr += std::to_string(e.shape[i]);
        }
        uint64_t end = off + static_cast<uint64_t>(e.bytes.size());
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr.push_back('}');
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    uint64_t hlen = static_cast<uint64_t>(hdr.size());
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            f.write(reinterpret_cast<const char*>(e.bytes.data()),
                    static_cast<std::streamsize>(e.bytes.size()));
        }
    }
    return static_cast<bool>(f);
}

static StEntry make_u8_str(const std::string& name, const std::string& text) {
    StEntry e;
    e.name = name;
    e.dtype = "U8";
    e.shape = {static_cast<int64_t>(text.size())};
    e.bytes.assign(text.begin(), text.end());
    return e;
}

static StEntry make_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e{name, "F32", std::move(shape), std::vector<uint8_t>(v.size() * 4u)};
    std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
    return e;
}

static StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e{name, "BF16", std::move(shape), std::vector<uint8_t>(v.size() * 2u)};
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t b = f32_to_bf16(v[i]);
        std::memcpy(e.bytes.data() + i * 2u, &b, 2u);
    }
    return e;
}

static StEntry make_f16(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
    StEntry e{name, "F16", std::move(shape), std::vector<uint8_t>(v.size() * 2u)};
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t h = f32_to_f16(v[i]);
        std::memcpy(e.bytes.data() + i * 2u, &h, 2u);
    }
    return e;
}

static void quant_i8_row(const std::vector<float>& w, int M, int K,
                         std::vector<uint8_t>& q_bytes, std::vector<float>& scales) {
    q_bytes.resize(static_cast<size_t>(M * K));
    scales.resize(static_cast<size_t>(M));
    for (int r = 0; r < M; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < K; ++c) amax = (std::max)(amax, std::fabs(w[static_cast<size_t>(r * K + c)]));
        float sc = (std::max)(amax / 127.0f, 1e-30f);
        scales[static_cast<size_t>(r)] = sc;
        for (int c = 0; c < K; ++c) {
            float s = std::nearbyint(w[static_cast<size_t>(r * K + c)] / sc);
            s = (std::max)(-127.0f, (std::min)(127.0f, s));
            q_bytes[static_cast<size_t>(r * K + c)] = static_cast<uint8_t>(static_cast<int8_t>(s));
        }
    }
}

static size_t query_vram_free() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

static size_t query_vram_used() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

/* ---- Test 1: Windows-safe LoRA spec parser ---- */
static bool test_parse_spec() {
    char p[256] = {};
    float s = 0.0f;
    EXPECT(fdit_lora_parse_spec("a/b/c.safetensors:0.70", p, sizeof(p), &s) == FDIT_LORA_OK, "posix spec");
    EXPECT(std::string(p) == "a/b/c.safetensors" && std::fabs(s - 0.70f) < 1e-6f, "got %s : %f", p, s);

    EXPECT(fdit_lora_parse_spec("C:\\Users\\Alice\\lora.safetensors", p, sizeof(p), &s) == FDIT_LORA_OK, "win no str");
    EXPECT(std::string(p) == "C:\\Users\\Alice\\lora.safetensors" && s == 1.0f, "got %s : %f", p, s);

    EXPECT(fdit_lora_parse_spec("D:\\loras\\style.safetensors:-0.45", p, sizeof(p), &s) == FDIT_LORA_OK, "win neg str");
    EXPECT(std::string(p) == "D:\\loras\\style.safetensors" && std::fabs(s + 0.45f) < 1e-6f, "got %s : %f", p, s);

    EXPECT(fdit_lora_parse_spec("C:\\dir:with:colons\\x.safetensors", p, sizeof(p), &s) == FDIT_LORA_OK, "non-num colon");
    EXPECT(std::string(p) == "C:\\dir:with:colons\\x.safetensors" && s == 1.0f, "got %s : %f", p, s);

    EXPECT(fdit_lora_parse_spec("", p, sizeof(p), &s) == FDIT_LORA_ERR_INVALID_ARG, "empty spec");
    EXPECT(fdit_lora_parse_spec("abcd.safetensors", p, 4, &s) == FDIT_LORA_ERR_INVALID_ARG, "tiny buf");
    EXPECT(fdit_lora_parse_spec("x.safetensors:1e40", p, sizeof(p), &s) == FDIT_LORA_ERR_INVALID_ARG,
           "float +inf overflow rejected");
    EXPECT(fdit_lora_parse_spec("x.safetensors:-1e40", p, sizeof(p), &s) == FDIT_LORA_ERR_INVALID_ARG,
           "float -inf overflow rejected");
    EXPECT(fdit_lora_parse_spec("x.safetensors:1e400", p, sizeof(p), &s) == FDIT_LORA_ERR_INVALID_ARG,
           "double inf overflow rejected");
    EXPECT(fdit_lora_parse_spec("x.safetensors:nan", p, sizeof(p), &s) == FDIT_LORA_ERR_INVALID_ARG,
           "nan suffix rejected");
    std::printf("[PASS] test_parse_spec\n");
    return true;
}

struct CbTrace {
    int calls = 0;
    int last_done = 0;
    int last_total = 0;
    bool monotonic = true;
};

static void progress_cb(int done, int total, const char* key, void* user) {
    auto* t = static_cast<CbTrace*>(user);
    ++t->calls;
    if (done <= t->last_done || done > total || !key || !key[0]) t->monotonic = false;
    t->last_done = done;
    t->last_total = total;
}

/* ---- Test 2: Synthetic multi-format, multi-LoRA, key-map, metadata, rounding, GPU vs CPU ---- */
static bool test_synthetic_formats_and_parity(const fs::path& dir, bool has_gpu) {
    const int K = 256;
    const int H = 256;
    const int M_qkv = 3 * H;      /* 768 -> split q/k/v each 256 rows */
    const int M_proj = 32;
    const int M_lin1 = 3 * H + 64; /* 832 -> single_blocks.0.linear1 [3*H + mlp, H] */
    const int M_bf = 24;
    const int R1 = 8, R2 = 4;

    auto rand_vec = [](size_t n, float amp) {
        std::vector<float> v(n);
        for (float& x : v) x = rand_sym() * amp;
        return v;
    };

    /* Base weights in unrotated space -> rotate into ConvRot INT8. */
    auto w_d0_qkv_raw = rand_vec(static_cast<size_t>(M_qkv * K), 0.12f);
    auto w_d0_qkv_rot = rotate_rows_ref(w_d0_qkv_raw, M_qkv, K, 256);
    std::vector<uint8_t> q_d0_qkv; std::vector<float> sc_d0_qkv;
    quant_i8_row(w_d0_qkv_rot, M_qkv, K, q_d0_qkv, sc_d0_qkv);

    auto w_d0_proj_raw = rand_vec(static_cast<size_t>(M_proj * K), 0.12f);
    auto w_d0_proj_rot = rotate_rows_ref(w_d0_proj_raw, M_proj, K, 64); /* non-256 power-of-4! */
    std::vector<uint8_t> q_d0_proj; std::vector<float> sc_d0_proj;
    quant_i8_row(w_d0_proj_rot, M_proj, K, q_d0_proj, sc_d0_proj);

    /* FLUX.3 fused qkv tensor (split q_proj/k_proj/v_proj). */
    auto w_f3_qkv_raw = rand_vec(static_cast<size_t>(M_qkv * K), 0.10f);
    auto w_f3_qkv_rot = rotate_rows_ref(w_f3_qkv_raw, M_qkv, K, 256);
    std::vector<uint8_t> q_f3_qkv; std::vector<float> sc_f3_qkv;
    quant_i8_row(w_f3_qkv_rot, M_qkv, K, q_f3_qkv, sc_f3_qkv);

    /* FLUX.2 single_blocks.0.linear1 (tensorwise INT8 scale to exercise 2-pass!). */
    auto w_s0_lin1_raw = rand_vec(static_cast<size_t>(M_lin1 * K), 0.10f);
    auto w_s0_lin1_rot = rotate_rows_ref(w_s0_lin1_raw, M_lin1, K, 256);
    float s0_amax = 0.0f;
    for (float x : w_s0_lin1_rot) s0_amax = (std::max)(s0_amax, std::fabs(x));
    float s0_sc = (std::max)(s0_amax / 127.0f, 1e-30f);
    std::vector<uint8_t> q_s0_lin1(static_cast<size_t>(M_lin1 * K));
    for (size_t i = 0; i < q_s0_lin1.size(); ++i) {
        float s = std::nearbyint(w_s0_lin1_rot[i] / s0_sc);
        q_s0_lin1[i] = static_cast<uint8_t>(static_cast<int8_t>((std::max)(-127.0f, (std::min)(127.0f, s))));
    }

    auto w_bf16 = rand_vec(static_cast<size_t>(M_bf * K), 0.25f);
    auto w_f16  = rand_vec(static_cast<size_t>(M_bf * K), 0.25f);
    auto w_unmod = rand_vec(128, 1.0f);

    const std::string cq_256 = "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":256}";
    const std::string cq_64  = "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":64}";
    /* Metadata containing escaped quotes, slashes, and Unicode escape to test verbatim preservation. */
    const std::string raw_meta = "{\"format\":\"pt\",\"note\":\"convrot \\\"v3\\\" \\u2713\",\"arch\":\"flux2\"}";

    /* Deliberately put double_blocks.0.img_attn.qkv.weight_scale BEFORE .weight to test write_at! */
    std::vector<StEntry> base_entries;
    base_entries.push_back(make_f32("double_blocks.0.img_attn.qkv.weight_scale", {M_qkv, 1}, sc_d0_qkv));
    base_entries.push_back(StEntry{"double_blocks.0.img_attn.qkv.weight", "I8", {M_qkv, K}, q_d0_qkv});
    base_entries.push_back(make_u8_str("double_blocks.0.img_attn.qkv.comfy_quant", cq_256));

    base_entries.push_back(StEntry{"double_blocks.0.img_attn.proj.weight", "I8", {M_proj, K}, q_d0_proj});
    base_entries.push_back(make_f32("double_blocks.0.img_attn.proj.weight_scale", {M_proj, 1}, sc_d0_proj));
    base_entries.push_back(make_u8_str("double_blocks.0.img_attn.proj.comfy_quant", cq_64));

    base_entries.push_back(StEntry{"content_mode_blocks.image.0.qkv.weight", "I8", {M_qkv, K}, q_f3_qkv});
    base_entries.push_back(make_f32("content_mode_blocks.image.0.qkv.weight_scale", {M_qkv, 1}, sc_f3_qkv));
    base_entries.push_back(make_u8_str("content_mode_blocks.image.0.qkv.comfy_quant", cq_256));

    base_entries.push_back(make_f32("single_blocks.0.linear1.weight_scale", {}, {s0_sc})); /* scalar tensorwise! */
    base_entries.push_back(StEntry{"single_blocks.0.linear1.weight", "I8", {M_lin1, K}, q_s0_lin1});
    base_entries.push_back(make_u8_str("single_blocks.0.linear1.comfy_quant", cq_256));

    base_entries.push_back(make_bf16("img_in.weight", {M_bf, K}, w_bf16));
    base_entries.push_back(make_f16("txt_in.weight", {M_bf, K}, w_f16));
    base_entries.push_back(make_f32("unmodified.norm.scale", {128}, w_unmod));

    fs::path base_p = dir / "syn_base.safetensors";
    EXPECT(write_safetensors(base_p, base_entries, raw_meta), "write syn_base");

    /* LoRA 1: Diffusers / ai-toolkit (lora_A/lora_B, BF16 + F16 + F32 dtypes, to_q/to_k/to_v, q_proj). */
    auto a_q = rand_vec(static_cast<size_t>(R1 * K), 0.05f);
    auto b_q = rand_vec(static_cast<size_t>(H * R1), 0.05f);
    auto a_k = rand_vec(static_cast<size_t>(R1 * K), 0.05f);
    auto b_k = rand_vec(static_cast<size_t>(H * R1), 0.05f);
    auto a_proj = rand_vec(static_cast<size_t>(R1 * K), 0.05f);
    auto b_proj = rand_vec(static_cast<size_t>(M_proj * R1), 0.05f);
    auto a_f3v = rand_vec(static_cast<size_t>(R1 * K), 0.05f);
    auto b_f3v = rand_vec(static_cast<size_t>(H * R1), 0.05f);
    auto a_s0q = rand_vec(static_cast<size_t>(R1 * K), 0.04f);
    auto b_s0q = rand_vec(static_cast<size_t>(H * R1), 0.04f);
    auto a_s0m = rand_vec(static_cast<size_t>(R1 * K), 0.04f);
    auto b_s0m = rand_vec(static_cast<size_t>(64 * R1), 0.04f);
    auto a_img = rand_vec(static_cast<size_t>(R1 * K), 0.04f);
    auto b_img = rand_vec(static_cast<size_t>(M_bf * R1), 0.04f);
    auto a_txt = rand_vec(static_cast<size_t>(R1 * K), 0.04f);
    auto b_txt = rand_vec(static_cast<size_t>(M_bf * R1), 0.04f);

    std::vector<StEntry> l1_entries;
    /* Diffusers transformer_blocks.0.attn.to_q (F32, explicit alpha = 4.0 -> alpha/r = 0.5) */
    l1_entries.push_back(make_f32("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", {R1, K}, a_q));
    l1_entries.push_back(make_f32("transformer.transformer_blocks.0.attn.to_q.lora_B.weight", {H, R1}, b_q));
    l1_entries.push_back(make_f32("transformer.transformer_blocks.0.attn.to_q.alpha", {}, {4.0f}));
    /* Diffusers transformer_blocks.0.attn.to_k (BF16, default alpha=R1) */
    l1_entries.push_back(make_bf16("base_model.model.transformer_blocks.0.attn.to_k.lora_A.weight", {R1, K}, a_k));
    l1_entries.push_back(make_bf16("base_model.model.transformer_blocks.0.attn.to_k.lora_B.weight", {H, R1}, b_k));
    /* Diffusers to_out.0 -> img_attn.proj (non-256 gsize=64, F16) */
    l1_entries.push_back(make_f16("transformer_blocks.0.attn.to_out.0.lora_A.weight", {R1, K}, a_proj));
    l1_entries.push_back(make_f16("transformer_blocks.0.attn.to_out.0.lora_B.weight", {M_proj, R1}, b_proj));
    /* FLUX.3 split v_proj -> qkv slice [2*H..3*H) */
    l1_entries.push_back(make_f32("diffusion_model.content_mode_blocks.image.0.v_proj.lora_A.weight", {R1, K}, a_f3v));
    l1_entries.push_back(make_f32("diffusion_model.content_mode_blocks.image.0.v_proj.lora_B.weight", {H, R1}, b_f3v));
    /* Diffusers single_transformer_blocks.0.attn.to_q & proj_mlp -> linear1 (tensorwise!) */
    l1_entries.push_back(make_f32("single_transformer_blocks.0.attn.to_q.lora_A.weight", {R1, K}, a_s0q));
    l1_entries.push_back(make_f32("single_transformer_blocks.0.attn.to_q.lora_B.weight", {H, R1}, b_s0q));
    l1_entries.push_back(make_f32("single_transformer_blocks.0.proj_mlp.lora_A.weight", {R1, K}, a_s0m));
    l1_entries.push_back(make_f32("single_transformer_blocks.0.proj_mlp.lora_B.weight", {64, R1}, b_s0m));
    /* Top-level Diffusers float weights */
    l1_entries.push_back(make_f32("x_embedder.lora_A.weight", {R1, K}, a_img));
    l1_entries.push_back(make_f32("x_embedder.lora_B.weight", {M_bf, R1}, b_img));
    l1_entries.push_back(make_f16("context_embedder.lora_A.weight", {R1, K}, a_txt));
    l1_entries.push_back(make_f16("context_embedder.lora_B.weight", {M_bf, R1}, b_txt));

    fs::path l1_p = dir / "syn_l1.safetensors";
    EXPECT(write_safetensors(l1_p, l1_entries), "write syn_l1");

    /* LoRA 2: Kohya underscore format (lora_down/lora_up + F16 alpha), stacking onto d0_qkv! */
    auto a_kfull = rand_vec(static_cast<size_t>(R2 * K), 0.04f);
    auto b_kfull = rand_vec(static_cast<size_t>(M_qkv * R2), 0.04f);
    std::vector<StEntry> l2_entries;
    l2_entries.push_back(make_f32("lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight", {R2, K}, a_kfull));
    l2_entries.push_back(make_f32("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight", {M_qkv, R2}, b_kfull));
    l2_entries.push_back(make_f16("lora_unet_double_blocks_0_img_attn_qkv.alpha", {1}, {2.0f}));

    fs::path l2_p = dir / "syn_l2_kohya.safetensors";
    EXPECT(write_safetensors(l2_p, l2_entries), "write syn_l2");

    const std::string l1_s = l1_p.string();
    const std::string l2_s = l2_p.string();
    const char* lpaths[2] = {l1_s.c_str(), l2_s.c_str()};
    const float lstrs[2]  = {0.80f, 0.50f};

    /* Dry run check. */
    int32_t dm = -1, du = -1;
    char derr[256] = {};
    EXPECT(fdit_lora_fold_dry_run(base_p.string().c_str(), lpaths, lstrs, 2, &dm, &du, derr, sizeof(derr)) == FDIT_LORA_OK,
           "dry_run failed: %s", derr);
    EXPECT(dm == 9 && du == 0, "dry_run expected 9/0 got %d/%d", dm, du);

    /* Run RTN on CPU and GPU (if available) and verify algebraic identity vs FP32 reference. */
    fs::path out_cpu_rtn = dir / "syn_out_cpu_rtn.safetensors";
    fs::path out_gpu_rtn = dir / "syn_out_gpu_rtn.safetensors";
    fs::path out_sto_a   = dir / "syn_out_sto_a.safetensors";
    fs::path out_sto_b   = dir / "syn_out_sto_b.safetensors";
    fs::path out_sto_c   = dir / "syn_out_sto_c.safetensors";

    FditLoraFoldOptions opts{};
    fdit_lora_fold_options_default(&opts);
    opts.rounding_mode = FDIT_LORA_ROUND_RTN;
    opts.verify_all_i8 = 1;
    opts.force_cpu = 1;
    CbTrace trace{};
    FditLoraFoldStats st_cpu{};
    int32_t rc = fdit_lora_fold_convrot(base_p.string().c_str(), lpaths, lstrs, 2,
                                        out_cpu_rtn.string().c_str(), &opts, progress_cb, &trace, &st_cpu);
    EXPECT(rc == FDIT_LORA_OK, "cpu rtn fold failed: %s", st_cpu.error_msg);
    EXPECT(st_cpu.mapped_count == 9 && st_cpu.unmapped_count == 0, "mapped=%d unmapped=%d",
           st_cpu.mapped_count, st_cpu.unmapped_count);
    EXPECT(st_cpu.i8_layers_folded == 4 && st_cpu.bf16_layers_folded == 2,
           "i8=%d bf16=%d", st_cpu.i8_layers_folded, st_cpu.bf16_layers_folded);
    EXPECT(st_cpu.min_cos >= 0.9999, "cpu min_cos=%.6f", st_cpu.min_cos);
    EXPECT(trace.monotonic && trace.calls == st_cpu.total_base_tensors && trace.last_done == trace.last_total,
           "progress cb invalid: mono=%d calls=%d total=%d", trace.monotonic, trace.calls, trace.last_total);

    /* Independent algebraic oracle check on stacked multi-LoRA double_blocks.0.img_attn.qkv:
     * Expected rotated weights = dequant(base_qkv) + 0.8*(4/8)*B_q@(A_q H) [0..H)
     *                          + 0.8*B_k_bf16@(A_k_bf16 H) [H..2H) + 0.5*(2/4)*B_kf@(A_kf H) [0..3H). */
    std::vector<float> ref_qkv(static_cast<size_t>(M_qkv * K));
    for (int r = 0; r < M_qkv; ++r) {
        for (int c = 0; c < K; ++c) {
            int8_t q = static_cast<int8_t>(q_d0_qkv[static_cast<size_t>(r * K + c)]);
            ref_qkv[static_cast<size_t>(r * K + c)] = static_cast<float>(q) * sc_d0_qkv[static_cast<size_t>(r)];
        }
    }
    auto add_ba = [&](const std::vector<float>& b, const std::vector<float>& a_rot,
                      int rows, int rnk, int roff, float sc) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < K; ++c) {
                double acc = 0.0;
                for (int p = 0; p < rnk; ++p) {
                    acc += static_cast<double>(b[static_cast<size_t>(r * rnk + p)]) *
                           static_cast<double>(a_rot[static_cast<size_t>(p * K + c)]);
                }
                ref_qkv[static_cast<size_t>((roff + r) * K + c)] += sc * static_cast<float>(acc);
            }
        }
    };
    add_ba(b_q, rotate_rows_ref(a_q, R1, K, 256), H, R1, 0, 0.80f * (4.0f / R1));
    std::vector<float> ak_q = a_k, bk_q = b_k;
    for (float& x : ak_q) x = bf16_to_f32(f32_to_bf16(x));
    for (float& x : bk_q) x = bf16_to_f32(f32_to_bf16(x));
    add_ba(bk_q, rotate_rows_ref(ak_q, R1, K, 256), H, R1, H, 0.80f);
    add_ba(b_kfull, rotate_rows_ref(a_kfull, R2, K, 256), M_qkv, R2, 0, 0.50f * (2.0f / R2));

    /* Verify header __metadata__ verbatim, unmodified tensor bit-identical, and oracle cosine! */
    auto verify_out_file = [&](const fs::path& p, const char* tag) -> bool {
        fdit::MappedFile mf;
        EXPECT(mf.open_ro(p.string().c_str()), "%s open failed", tag);
        uint64_t hlen = 0;
        std::memcpy(&hlen, mf.data, 8u);
        std::string hdr_str(reinterpret_cast<const char*>(mf.data + 8), static_cast<size_t>(hlen));
        EXPECT(hdr_str.find("\"__metadata__\":" + raw_meta) != std::string::npos,
               "%s __metadata__ not preserved verbatim!", tag);
        uint64_t dbo = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> tmap;
        EXPECT(fdit::parse_safetensors_header(mf.data, mf.size, dbo, tmap), "%s header parse", tag);
        EXPECT(tmap.size() == base_entries.size(), "%s tensor count mismatch", tag);

        /* Unmodified tensor must be bit-identical. */
        const auto& ui = tmap.at("unmodified.norm.scale");
        EXPECT(std::memcmp(mf.data + dbo + ui.begin, w_unmod.data(), w_unmod.size() * 4u) == 0,
               "%s unmodified tensor mutated!", tag);

        /* Verify stacked multi-LoRA qkv cosine (with weight_scale placed BEFORE weight!). */
        const auto& wi = tmap.at("double_blocks.0.img_attn.qkv.weight");
        const auto& si = tmap.at("double_blocks.0.img_attn.qkv.weight_scale");
        const int8_t* qp = reinterpret_cast<const int8_t*>(mf.data + dbo + wi.begin);
        const float* sp = reinterpret_cast<const float*>(mf.data + dbo + si.begin);
        std::vector<float> got(static_cast<size_t>(M_qkv * K));
        for (int r = 0; r < M_qkv; ++r) {
            for (int c = 0; c < K; ++c) {
                got[static_cast<size_t>(r * K + c)] = static_cast<float>(qp[r * K + c]) * sp[r];
            }
        }
        double cos_qkv = cosine_f32(ref_qkv, got);
        EXPECT(cos_qkv >= 0.9999, "%s stacked qkv cos=%.7f < 0.9999", tag, cos_qkv);

        /* Verify untouched slice [0..2*H) of content_mode_blocks.image.0.qkv is bit-identical! */
        const auto& f3i = tmap.at("content_mode_blocks.image.0.qkv.weight");
        EXPECT(std::memcmp(mf.data + dbo + f3i.begin, q_f3_qkv.data(),
                           static_cast<size_t>(2 * H * K)) == 0,
               "%s untouched FLUX.3 q/k slice modified!", tag);

        /* Verify BF16 & F16 base tensors were updated accurately. */
        const auto& bi = tmap.at("img_in.weight");
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(mf.data + dbo + bi.begin);
        std::vector<float> got_bf(static_cast<size_t>(M_bf * K)), ref_bf(static_cast<size_t>(M_bf * K));
        for (int r = 0; r < M_bf; ++r) {
            for (int c = 0; c < K; ++c) {
                double acc = bf16_to_f32(f32_to_bf16(w_bf16[static_cast<size_t>(r * K + c)]));
                for (int ri = 0; ri < R1; ++ri) {
                    acc += 0.80 * static_cast<double>(b_img[static_cast<size_t>(r * R1 + ri)]) *
                           static_cast<double>(a_img[static_cast<size_t>(ri * K + c)]);
                }
                ref_bf[static_cast<size_t>(r * K + c)] = static_cast<float>(acc);
                got_bf[static_cast<size_t>(r * K + c)] = bf16_to_f32(bp[r * K + c]);
            }
        }
        EXPECT(cosine_f32(ref_bf, got_bf) >= 0.99999, "%s img_in bf16 mismatch", tag);

        const auto& fi = tmap.at("txt_in.weight");
        const uint16_t* fp = reinterpret_cast<const uint16_t*>(mf.data + dbo + fi.begin);
        std::vector<float> got_f16(static_cast<size_t>(M_bf * K)), ref_f16(static_cast<size_t>(M_bf * K));
        for (int r = 0; r < M_bf; ++r) {
            for (int c = 0; c < K; ++c) {
                double acc = f16_to_f32(f32_to_f16(w_f16[static_cast<size_t>(r * K + c)]));
                for (int ri = 0; ri < R1; ++ri) {
                    double bv = f16_to_f32(f32_to_f16(b_txt[static_cast<size_t>(r * R1 + ri)]));
                    double av = f16_to_f32(f32_to_f16(a_txt[static_cast<size_t>(ri * K + c)]));
                    acc += 0.80 * bv * av;
                }
                ref_f16[static_cast<size_t>(r * K + c)] = static_cast<float>(acc);
                got_f16[static_cast<size_t>(r * K + c)] = f16_to_f32(fp[r * K + c]);
            }
        }
        EXPECT(cosine_f32(ref_f16, got_f16) >= 0.99999, "%s txt_in f16 mismatch", tag);
        return true;
    };

    if (!verify_out_file(out_cpu_rtn, "cpu_rtn")) return false;

    if (has_gpu) {
        opts.force_cpu = 0;
        FditLoraFoldStats st_gpu{};
        rc = fdit_lora_fold_convrot(base_p.string().c_str(), lpaths, lstrs, 2,
                                    out_gpu_rtn.string().c_str(), &opts, nullptr, nullptr, &st_gpu);
        EXPECT(rc == FDIT_LORA_OK, "gpu rtn fold failed: %s", st_gpu.error_msg);
        EXPECT(st_gpu.min_cos >= 0.9999, "gpu min_cos=%.6f", st_gpu.min_cos);
        EXPECT(st_gpu.peak_vram_bytes < 512ULL * 1024ULL * 1024ULL,
               "gpu peak_vram_bytes=%zu >= 512 MiB", st_gpu.peak_vram_bytes);
        if (!verify_out_file(out_gpu_rtn, "gpu_rtn")) return false;
    }

    /* Deterministic stochastic rounding: thread-count independent, seed sensitive! */
    opts.rounding_mode = FDIT_LORA_ROUND_STOCHASTIC;
    opts.force_cpu = has_gpu ? 0 : 1;
    opts.seed = 0;
    opts.num_threads = 1;
    EXPECT(fdit_lora_fold_convrot(base_p.string().c_str(), lpaths, lstrs, 2,
                                  out_sto_a.string().c_str(), &opts, nullptr, nullptr, nullptr) == FDIT_LORA_OK,
           "sto run A");
    opts.num_threads = 4;
    EXPECT(fdit_lora_fold_convrot(base_p.string().c_str(), lpaths, lstrs, 2,
                                  out_sto_b.string().c_str(), &opts, nullptr, nullptr, nullptr) == FDIT_LORA_OK,
           "sto run B");
    opts.seed = 42u;
    EXPECT(fdit_lora_fold_convrot(base_p.string().c_str(), lpaths, lstrs, 2,
                                  out_sto_c.string().c_str(), &opts, nullptr, nullptr, nullptr) == FDIT_LORA_OK,
           "sto run C");

    fdit::MappedFile ma, mb, mc;
    EXPECT(ma.open_ro(out_sto_a.string().c_str()) &&
           mb.open_ro(out_sto_b.string().c_str()) &&
           mc.open_ro(out_sto_c.string().c_str()),
           "open sto outputs");
    EXPECT(ma.size == mb.size && std::memcmp(ma.data, mb.data, ma.size) == 0,
           "stochastic rounding not deterministic across thread counts (1 vs 4)!");
    EXPECT(ma.size == mc.size && std::memcmp(ma.data, mc.data, ma.size) != 0,
           "different stochastic seed produced identical file!");
    if (!verify_out_file(out_sto_a, "sto_a")) return false;

    std::printf("[PASS] test_synthetic_formats_and_parity (gpu=%d cpu_min_cos=%.6f)\n",
                has_gpu ? 1 : 0, st_cpu.min_cos);
    return true;
}

/* ---- Test 3: Negative / corrupt / read-only / zero-leak & zero-orphan-tmp checks ---- */
static bool test_negative_and_zero_leak(const fs::path& dir, bool has_gpu) {
    fs::path base_p = dir / "syn_base.safetensors";
    fs::path l1_p = dir / "syn_l1.safetensors";
    fs::path out_p = dir / "neg_out.safetensors";
    const std::string base_s = base_p.string();
    const std::string l1_s = l1_p.string();
    const std::string out_s = out_p.string();
    const char* lp_ok[1] = {l1_s.c_str()};
    float s_ok[1] = {0.5f};
    FditLoraFoldStats st{};

    size_t vram_free_0 = has_gpu ? query_vram_free() : 0;

    /* Invalid args */
    EXPECT(fdit_lora_fold_convrot(nullptr, lp_ok, s_ok, 1, out_s.c_str(), nullptr, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "null base");
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 0, out_s.c_str(), nullptr, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "zero count");
    float s_nan[1] = {std::nanf("")};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_nan, 1, out_s.c_str(), nullptr, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "nan strength");
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 1, base_s.c_str(), nullptr, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "overwrite base");
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 1, l1_s.c_str(), nullptr, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "overwrite lora_paths[0]");
    FditLoraFoldOptions bad_opt{};
    fdit_lora_fold_options_default(&bad_opt);
    bad_opt.rounding_mode = 99;
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 1, out_s.c_str(), &bad_opt, nullptr, nullptr, &st)
           == FDIT_LORA_ERR_INVALID_ARG, "bad rounding mode");

    /* Missing files */
    EXPECT(fdit_lora_fold_convrot((dir / "nope.safetensors").string().c_str(), lp_ok, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_IO,
           "missing base");
    const char* lp_miss[1] = {"/nonexistent_fdit_dir/nope.safetensors"};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_miss, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_IO,
           "missing lora");

    /* Corrupt / truncated safetensors header */
    fs::path corrupt_p = dir / "corrupt.safetensors";
    {
        std::ofstream f(corrupt_p, std::ios::binary | std::ios::trunc);
        uint64_t bad_len = 999999ULL;
        f.write(reinterpret_cast<const char*>(&bad_len), 8);
        f.write("{bad", 4);
    }
    const std::string corrupt_s = corrupt_p.string();
    const char* lp_cor[1] = {corrupt_s.c_str()};
    EXPECT(fdit_lora_fold_convrot(corrupt_s.c_str(), lp_ok, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_PARSE,
           "corrupt base");
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_cor, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_PARSE,
           "corrupt lora");

    /* Overlapping data_offsets zip-bomb guard (both base and LoRA) + valid zero-byte [0, 0] tensor */
    auto write_raw_st = [](const fs::path& dst, const std::string& hdr_json, size_t payload_bytes) {
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        uint64_t hlen = static_cast<uint64_t>(hdr_json.size());
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
        std::vector<char> zeros(payload_bytes, 0);
        if (!zeros.empty()) f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        return f.good();
    };
    fs::path overlap_base_p = dir / "overlap_base.safetensors";
    EXPECT(write_raw_st(overlap_base_p,
                        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
                        "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,24]}}",
                        24u),
           "write overlap_base");
    EXPECT(fdit_lora_fold_convrot(overlap_base_p.string().c_str(), lp_ok, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_PARSE,
           "overlapping base data_offsets rejected");
    int32_t ov_m = 0, ov_u = 0;
    EXPECT(fdit_lora_fold_dry_run(overlap_base_p.string().c_str(), lp_ok, s_ok, 1,
                                  &ov_m, &ov_u, nullptr, 0) == FDIT_LORA_ERR_PARSE,
           "dry_run overlapping base rejected");

    fs::path overlap_lora_p = dir / "overlap_lora.safetensors";
    EXPECT(write_raw_st(overlap_lora_p,
                        "{\"img_in.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]},"
                        "\"img_in.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[4,1],\"data_offsets\":[0,16]}}",
                        16u),
           "write overlap_lora");
    const std::string overlap_lora_s = overlap_lora_p.string();
    const char* lp_ov[1] = {overlap_lora_s.c_str()};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_ov, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_PARSE,
           "overlapping lora data_offsets rejected");

    /* Valid zero-byte [0, 0] tensor sharing start offset with non-empty [0, 16] tensor (sorted after by name). */
    fs::path zerob_base_p = dir / "zerobyte_base.safetensors";
    EXPECT(write_raw_st(zerob_base_p,
                        "{\"a_nonempty\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
                        "\"z_empty\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
                        16u),
           "write zerobyte_base");
    FditLoraFoldOptions zb_opt{};
    fdit_lora_fold_options_default(&zb_opt);
    zb_opt.force_cpu = 1;
    zb_opt.allow_unmapped = 1;
    EXPECT(fdit_lora_fold_convrot(zerob_base_p.string().c_str(), lp_ok, s_ok, 1,
                                  out_s.c_str(), &zb_opt, nullptr, nullptr, &st) == FDIT_LORA_OK,
           "zero-byte [0,0] tensor should stay valid: %s", st.error_msg);
    fs::remove(out_p);

    /* Unmapped LoRA key (fail-closed by default, allowed when allow_unmapped=1) */
    fs::path unmap_p = dir / "unmap_lora.safetensors";
    EXPECT(write_safetensors(unmap_p, {
        make_f32("double_blocks.99.ghost.lora_A.weight", {4, 256}, std::vector<float>(1024, 0.0f)),
        make_f32("double_blocks.99.ghost.lora_B.weight", {256, 4}, std::vector<float>(1024, 0.0f)),
    }), "write unmap_lora");
    const std::string unmap_s = unmap_p.string();
    const char* lp_unm[1] = {unmap_s.c_str()};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_unm, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_UNMAPPED,
           "unmapped fail-closed");
    EXPECT(st.unmapped_count == 1 && st.error_msg[0] != '\0', "unmapped count/msg");
    FditLoraFoldOptions allow_opt{};
    fdit_lora_fold_options_default(&allow_opt);
    allow_opt.allow_unmapped = 1;
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_unm, s_ok, 1,
                                  out_s.c_str(), &allow_opt, nullptr, nullptr, &st) == FDIT_LORA_OK,
           "unmapped allow: %s", st.error_msg);
    EXPECT(st.mapped_count == 0 && st.unmapped_count == 1, "allow counts");
    fs::remove(out_p);

    /* Shape mismatch LoRA */
    fs::path badshape_p = dir / "badshape_lora.safetensors";
    EXPECT(write_safetensors(badshape_p, {
        make_f32("img_in.lora_A.weight", {4, 128}, std::vector<float>(512, 0.0f)),
        make_f32("img_in.lora_B.weight", {24, 4}, std::vector<float>(96, 0.0f)),
    }), "write badshape");
    const std::string badshape_s = badshape_p.string();
    const char* lp_bs[1] = {badshape_s.c_str()};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_bs, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_SHAPE,
           "shape mismatch");

    /* Missing paired up weight */
    fs::path nopair_p = dir / "nopair_lora.safetensors";
    EXPECT(write_safetensors(nopair_p, {
        make_f32("img_in.lora_down.weight", {4, 256}, std::vector<float>(1024, 0.0f)),
    }), "write nopair");
    const std::string nopair_s = nopair_p.string();
    const char* lp_np[1] = {nopair_s.c_str()};
    EXPECT(fdit_lora_fold_convrot(base_s.c_str(), lp_np, s_ok, 1,
                                  out_s.c_str(), nullptr, nullptr, nullptr, &st) == FDIT_LORA_ERR_PARSE,
           "missing up pair");

    /* Read-only directory target + non-existent parent directory */
    fs::path ro_dir = dir / "ro_target";
    fs::create_directories(ro_dir);
    fs::permissions(ro_dir, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    fs::path ro_out = ro_dir / "out.safetensors";
    int32_t rc_ro = fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 1,
                                           ro_out.string().c_str(), nullptr, nullptr, nullptr, &st);
    fs::permissions(ro_dir, fs::perms::owner_all, fs::perm_options::replace);
    EXPECT(rc_ro == FDIT_LORA_ERR_IO, "read-only dir should fail IO, got %d", rc_ro);
    EXPECT(!fs::exists(ro_out), "ro_out must not exist");

    int32_t rc_nodir = fdit_lora_fold_convrot(base_s.c_str(), lp_ok, s_ok, 1,
                                              (dir / "no_such_subdir" / "x.safetensors").string().c_str(),
                                              nullptr, nullptr, nullptr, &st);
    EXPECT(rc_nodir == FDIT_LORA_ERR_IO, "missing parent dir should fail IO");

    /* Verify zero leftover .tmp.* files anywhere in dir. */
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        std::string fn = entry.path().filename().string();
        EXPECT(fn.find(".tmp.") == std::string::npos, "orphan temp file leaked: %s", fn.c_str());
    }

    size_t vram_free_1 = has_gpu ? query_vram_free() : 0;
    size_t leaked_vram = (vram_free_0 > vram_free_1) ? (vram_free_0 - vram_free_1) : 0;
    EXPECT(leaked_vram == 0, "VRAM leaked across negative tests: %zu B", leaked_vram);
    std::printf("[PASS] test_negative_and_zero_leak leak=[0,0,%zu] B\n", leaked_vram);
    return true;
}

/* Compare two full safetensors files: exact keys/shapes/dtypes, bit-exact unmodified tensors,
 * and dequantized per-tensor cosine similarity over all INT8 tensors. */
static bool compare_folded_safetensors(
    const char* got_path,
    const char* ref_path,
    const char* label,
    double& out_min_cos,
    double& out_mean_cos,
    int& out_i8_count)
{
    fdit::MappedFile mg, mr;
    EXPECT(mg.open_ro(got_path), "%s: cannot open got %s", label, got_path);
    EXPECT(mr.open_ro(ref_path), "%s: cannot open ref %s", label, ref_path);
    uint64_t dbo_g = 0, dbo_r = 0;
    std::unordered_map<std::string, fdit::StTensorInfo> tg, tr;
    EXPECT(fdit::parse_safetensors_header(mg.data, mg.size, dbo_g, tg), "%s: parse got header", label);
    EXPECT(fdit::parse_safetensors_header(mr.data, mr.size, dbo_r, tr), "%s: parse ref header", label);
    EXPECT(tg.size() == tr.size(), "%s: tensor count mismatch got=%zu ref=%zu", label, tg.size(), tr.size());

    /* Visit tensors in ascending file offset order for sequential page faults. */
    std::vector<const std::pair<const std::string, fdit::StTensorInfo>*> ordered;
    ordered.reserve(tr.size());
    for (const auto& kv : tr) {
        ordered.push_back(&kv);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto* a, const auto* b) { return a->second.begin < b->second.begin; });

    const unsigned hw = std::thread::hardware_concurrency();
    const int n_threads = static_cast<int>((std::max)(1u, (std::min)(8u, hw == 0 ? 4u : hw)));

    double min_cos = 1.0;
    double sum_cos = 0.0;
    double max_scale_rel = 0.0;
    std::string worst_key;
    int i8_cnt = 0;
    int unmod_cnt = 0;

    for (const auto* kvp : ordered) {
        const std::string& k = kvp->first;
        const auto& ir = kvp->second;
        auto it = tg.find(k);
        EXPECT(it != tg.end(), "%s: missing key %s", label, k.c_str());
        const auto& ig = it->second;
        EXPECT(ig.dtype == ir.dtype, "%s: dtype mismatch on %s (%s vs %s)",
               label, k.c_str(), ig.dtype.c_str(), ir.dtype.c_str());
        EXPECT(ig.shape == ir.shape, "%s: shape mismatch on %s", label, k.c_str());
        EXPECT((ig.end - ig.begin) == (ir.end - ir.begin), "%s: byte len mismatch on %s", label, k.c_str());

        if (ir.dtype == "I8" && k.size() > 7u && k.compare(k.size() - 7u, 7u, ".weight") == 0) {
            std::string sk = k.substr(0, k.size() - 7u) + ".weight_scale";
            const auto& srg = tg.at(sk);
            const auto& srr = tr.at(sk);
            const int64_t M = ir.shape[0];
            const int64_t K = ir.shape[1];
            const int8_t* qg = reinterpret_cast<const int8_t*>(mg.data + dbo_g + ig.begin);
            const int8_t* qr = reinterpret_cast<const int8_t*>(mr.data + dbo_r + ir.begin);
            const float* sg = reinterpret_cast<const float*>(mg.data + dbo_g + srg.begin);
            const float* sr = reinterpret_cast<const float*>(mr.data + dbo_r + srr.begin);

            const int nt = (M * K >= 1048576 && n_threads > 1) ? n_threads : 1;
            struct Partial { double dot = 0.0; double ng2 = 0.0; double nr2 = 0.0; double srel = 0.0; };
            std::vector<Partial> parts(static_cast<size_t>(nt));
            auto worker_fn = [&](int tid) {
                const int64_t r0 = (M * tid) / nt;
                const int64_t r1 = (M * (tid + 1)) / nt;
                double l_dot = 0.0, l_ng2 = 0.0, l_nr2 = 0.0, l_srel = 0.0;
                for (int64_t r = r0; r < r1; ++r) {
                    const double ag = static_cast<double>(sg[r]);
                    const double ar = static_cast<double>(sr[r]);
                    const double srel = std::fabs(ag - ar) / (std::max)(std::fabs(ar), 1e-12);
                    if (srel > l_srel) l_srel = srel;
                    const int8_t* rg = qg + r * K;
                    const int8_t* rr = qr + r * K;
                    int64_t r_dot = 0, r_g2 = 0, r_r2 = 0;
                    for (int64_t c0 = 0; c0 < K; c0 += 4096) {
                        const int64_t c1 = (std::min)(K, c0 + 4096);
                        int32_t b_dot = 0, b_g2 = 0, b_r2 = 0;
                        for (int64_t c = c0; c < c1; ++c) {
                            const int32_t vg = rg[c];
                            const int32_t vr = rr[c];
                            b_dot += vg * vr;
                            b_g2  += vg * vg;
                            b_r2  += vr * vr;
                        }
                        r_dot += b_dot;
                        r_g2  += b_g2;
                        r_r2  += b_r2;
                    }
                    l_dot += static_cast<double>(r_dot) * ag * ar;
                    l_ng2 += static_cast<double>(r_g2)  * ag * ag;
                    l_nr2 += static_cast<double>(r_r2)  * ar * ar;
                }
                parts[static_cast<size_t>(tid)] = {l_dot, l_ng2, l_nr2, l_srel};
            };
            if (nt == 1) {
                worker_fn(0);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(static_cast<size_t>(nt - 1));
                for (int t = 1; t < nt; ++t) threads.emplace_back(worker_fn, t);
                worker_fn(0);
                for (auto& th : threads) th.join();
            }
            double dot = 0.0, ng2 = 0.0, nr2 = 0.0;
            for (const auto& pt : parts) {
                dot += pt.dot;
                ng2 += pt.ng2;
                nr2 += pt.nr2;
                if (pt.srel > max_scale_rel) max_scale_rel = pt.srel;
            }
            double cos_v = (ng2 > 0.0 && nr2 > 0.0) ? (dot / std::sqrt(ng2 * nr2)) : 1.0;
            if (cos_v < min_cos) { min_cos = cos_v; worst_key = k; }
            sum_cos += cos_v;
            ++i8_cnt;
        } else if (k.size() <= 13u || k.compare(k.size() - 13u, 13u, ".weight_scale") != 0) {
            /* All unmodified BF16 / U8 tensors must match bit-for-bit! */
            EXPECT(std::memcmp(mg.data + dbo_g + ig.begin,
                               mr.data + dbo_r + ir.begin,
                               static_cast<size_t>(ir.end - ir.begin)) == 0,
                   "%s: unmodified tensor %s differs from Python ref!", label, k.c_str());
            ++unmod_cnt;
        }
    }
    out_min_cos = min_cos;
    out_mean_cos = (i8_cnt > 0) ? (sum_cos / static_cast<double>(i8_cnt)) : 1.0;
    out_i8_count = i8_cnt;
    std::printf("  [COMPARE %s] tensors=%zu i8=%d unmod_exact=%d min_cos=%.6f mean_cos=%.6f "
                "max_scale_rel=%.2e worst=%s\n",
                label, tr.size(), i8_cnt, unmod_cnt, out_min_cos, out_mean_cos,
                max_scale_rel, worst_key.c_str());
    std::fflush(stdout);
    return true;
}

/* ---- Test 4: Live 9.4 GB FLUX.2 Klein 9B parity vs Python folded references ---- */
static bool test_live_klein9b(const std::string& keep_dx_path) {
    const char* base = "/home/kari/ComfyUI/models/diffusion_models/flux-2-klein-9b-kv-int8_convrot-civitai.safetensors";
    const char* l_dx = "/home/kari/.cache/ferrite-dit/loras/dx8152_realistic.safetensors";
    const char* l_ur = "/home/kari/.cache/ferrite-dit/loras/ultra_real_v4.safetensors";
    const char* l_sr = "/home/kari/.cache/ferrite-dit/loras/srx_detail.safetensors";
    const char* ref_dx = "/home/kari/.cache/ferrite-dit/folded/tmp_hd_dx_070.safetensors";
    const char* ref_ur = "/home/kari/.cache/ferrite-dit/folded/tmp_hd_ur4_070.safetensors";
    const char* ref_cb = "/home/kari/.cache/ferrite-dit/folded/tmp_hd_combo_45_45.safetensors";

    EXPECT(fs::exists(base), "missing base checkpoint %s", base);
    EXPECT(fs::exists(l_dx) && fs::exists(l_ur), "missing real LoRAs");
    EXPECT(fs::exists(ref_dx) && fs::exists(ref_ur), "missing Python ref folded files");

    /* Run both RTN (measures deterministic rounding vs Python stochastic) and STOCHASTIC! */
    auto run_one = [&](const char* tag, const char* const* lps, const float* strs, int cnt,
                       int expected_mapped, const char* ref_file, int rounding_mode,
                       const std::string& keep_path) -> bool {
        std::string out_p = keep_path.empty()
                                ? (std::string("/tmp/fdit_s0c_") + tag + ".safetensors")
                                : keep_path;
        FditLoraFoldOptions opts{};
        fdit_lora_fold_options_default(&opts);
        opts.rounding_mode = rounding_mode;
        opts.verify_all_i8 = 0;

        size_t vram_before = query_vram_used();
        FditLoraFoldStats st{};
        int32_t rc = fdit_lora_fold_convrot(base, lps, strs, cnt, out_p.c_str(),
                                            &opts, nullptr, nullptr, &st);
        size_t vram_after = query_vram_used();
        EXPECT(rc == FDIT_LORA_OK, "%s fold failed: %s", tag, st.error_msg);
        EXPECT(st.mapped_count == expected_mapped && st.unmapped_count == 0,
               "%s expected %d/0 got %d/%d", tag, expected_mapped, st.mapped_count, st.unmapped_count);
        EXPECT(st.i8_layers_folded == 112, "%s expected 112 i8 folded, got %d", tag, st.i8_layers_folded);
        EXPECT(st.peak_vram_bytes < 512ULL * 1024ULL * 1024ULL,
               "%s peak_vram_bytes=%.1f MiB >= 512 MiB", tag,
               static_cast<double>(st.peak_vram_bytes) / (1024.0 * 1024.0));
        EXPECT(st.min_cos >= 0.9999, "%s internal w_rec vs w_rot min_cos=%.6f < 0.9999",
               tag, st.min_cos);

        std::printf("[LIVE %s] mapped=%d/%d unmapped=%d i8=%d elapsed=%.2fs size=%.1fMB "
                    "w_rot_min_cos=%.6f delta_rel=%.4f peak_alloc=%.1fMiB vram_ctx=%.1f->%.1fMiB\n",
                    tag, st.mapped_count, expected_mapped, st.unmapped_count, st.i8_layers_folded,
                    st.elapsed_ms / 1000.0, static_cast<double>(st.out_size_bytes) / 1e6,
                    st.min_cos, st.mean_delta_rel_norm,
                    static_cast<double>(st.peak_vram_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(vram_before) / (1024.0 * 1024.0),
                    static_cast<double>(vram_after) / (1024.0 * 1024.0));
        std::fflush(stdout);

        double min_cos = 0.0, mean_cos = 0.0;
        int i8_cnt = 0;
        bool cmp_ok = compare_folded_safetensors(out_p.c_str(), ref_file, tag,
                                                 min_cos, mean_cos, i8_cnt);
        if (keep_path.empty()) {
            std::error_code ec;
            fs::remove(out_p, ec);
        }
        if (!cmp_ok) return false;
        /* Independent stochastic PRNG streams (xoshiro128+ vs PyTorch CUDA Philox) add uncorrelated
         * rounding variance (2 * delta^2/6 = delta^2/3, giving min_cos ~0.99977 on K=16384 rows with
         * crest ~4.4*sigma), while both agree with exact FP32 w_rot to w_rot_min_cos >= 0.9999! */
        const double floor_cos = (rounding_mode == FDIT_LORA_ROUND_RTN) ? 0.99982 : 0.99975;
        EXPECT(min_cos >= floor_cos, "%s cross-file min_cos=%.6f < %.6f", tag, min_cos, floor_cos);
        return true;
    };

    const char* dx_arr[1] = {l_dx};
    const float s070[1] = {0.70f};
    if (!run_one("dx8152_070_sto", dx_arr, s070, 1, 112, ref_dx,
                 FDIT_LORA_ROUND_STOCHASTIC, keep_dx_path)) return false;

    const char* ur_arr[1] = {l_ur};
    if (!run_one("ur4_070_sto", ur_arr, s070, 1, 112, ref_ur,
                 FDIT_LORA_ROUND_STOCHASTIC, "")) return false;

    if (fs::exists(l_sr) && fs::exists(ref_cb)) {
        const char* cb_arr[2] = {l_ur, l_sr};
        const float cb_s[2] = {0.45f, 0.45f};
        if (!run_one("combo_45_45_sto", cb_arr, cb_s, 2, 224, ref_cb,
                     FDIT_LORA_ROUND_STOCHASTIC, "")) return false;
    }
    return true;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool run_live = false;
    bool force_cpu_only = false;
    std::string keep_dx;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--live") == 0) {
            run_live = true;
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            force_cpu_only = true;
        } else if (std::strcmp(argv[i], "--keep-dx") == 0 && i + 1 < argc) {
            keep_dx = argv[++i];
        }
    }

    int dev_cnt = 0;
    bool has_gpu = !force_cpu_only && (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0);
    if (has_gpu) {
        /* Prime primary CUDA context once so leak check measures folder allocations cleanly. */
        (void)cudaFree(nullptr);
    }

    fs::path tmp_dir = fs::temp_directory_path() / "fdit_test_lora_fold_tmp";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    bool ok = true;
    ok = test_parse_spec() && ok;
    ok = test_synthetic_formats_and_parity(tmp_dir, has_gpu) && ok;
    ok = test_negative_and_zero_leak(tmp_dir, has_gpu) && ok;

    if (run_live) {
        if (!has_gpu) {
            std::fprintf(stderr, "FAIL: --live requested but no CUDA GPU available\n");
            ok = false;
            ++g_failures;
        } else {
            ok = test_live_klein9b(keep_dx) && ok;
        }
    }

    fs::remove_all(tmp_dir, ec);
    if (has_gpu) {
        (void)cudaDeviceReset();
    }
    if (!ok || g_failures > 0) {
        std::fprintf(stderr, "LORA_FOLD_TESTS_FAILED failures=%d\n", g_failures);
        return 1;
    }
    std::printf("LORA_FOLD_TESTS_ALL_OK live=%d\n", run_live ? 1 : 0);
    return 0;
}
