/*
 * Ferrite-DiT — ComfyUI-prefixed & INT8-ConvRot final_layer safetensors loader verification.
 *
 * Test A: Synthetic ConvRot INT8 -> Regular Radix-4 FWHT-256 CPU un-rotation parity vs the GPU
 *         fdit_fwht256_f32 kernel (max_abs < 1e-4 across multiple rows AND multiple 256-groups).
 *         Device buffers are exclusively cudaMalloc'd; host vectors reach the GPU only through
 *         cudaMemcpyHostToDevice with byte counts multiplied by sizeof(T). Output buffers are
 *         poisoned with a NaN bit pattern (verified via uint32_t read-back) before each run.
 * Test B: Build a tiny synthetic ComfyUI-style .safetensors (every key prefixed with
 *         "model.diffusion_model.", QK-norm gains stored as *.norm.{query,key}_norm.weight, final-layer /
 *         input linears stored as INT8 with per-row or scalar-broadcast F32 weight_scale plus comfy_quant
 *         {"convrot": true} JSON metadata) and load it through fdit_flux3_create: rc==0, arch==FDIT_ARCH_FLUX2
 *         via fdit_flux3_get_stats, clean fdit_flux3_destroy and a 3-cycle [0, 0, 0] B VRAM delta gate
 *         (one warmup cycle first so context/cubin caching cannot pollute the deltas). Also loads the real
 *         Flux2-Klein-9B-True-V3-INT8-ConvRot.safetensors and the unprefixed
 *         flux-2-klein-9b-kv-int8_convrot-civitai.safetensors when present on disk.
 *
 * Note on in_ch==128: FditFlux3Stats exposes arch/hidden_size but not in_ch; the engine derives in_ch from
 * img_in.weight and REQUIRES final_layer.linear.weight to be [in_ch, H], so a clean rc==0 with our
 * [H,128] img_in + [128,H] final_layer.linear proves the in_ch==128 plumbing end-to-end.
 */
#include "ferrite_dit_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define EXPECT(cond, ...)                                                           \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                      \
            std::fputc('\n', stderr);                                               \
            ++g_fails;                                                              \
        }                                                                           \
    } while (0)

static inline size_t query_free_vram() {
    cudaDeviceSynchronize();
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

static bool file_exists(const char* p) {
    if (!p) return false;
    FILE* f = std::fopen(p, "rb");
    if (f) { std::fclose(f); return true; }
    return false;
}

/* Portable IEEE-754 round-to-nearest-even F32 -> BF16 bits (host-side reference; mirrors the engine). */
static inline uint16_t f32_to_bf16_rne_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (((u >> 23) & 0xFFu) == 0xFFu) return static_cast<uint16_t>(u >> 16); /* Inf/NaN: truncate safely */
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

/* Exact Regular Radix-4 Hadamard butterfly on CPU — mirror of fwht_regular_radix4_cpu in fdit_lora_fold.cpp
 * (NOT Sylvester): s=(x0+x3)+(x1+x2); v0=s-2*x3; v1=s-2*x2; v2=s-2*x1; v3=s-2*x0; row *= 1/sqrt(group_size). */
static void fwht_regular_radix4_cpu_ref(float* x, int64_t rows, int64_t K, int32_t group_size) {
    const int64_t groups = K / group_size;
    const float inv_sqrt_g = 1.0f / std::sqrt(static_cast<float>(group_size));
    for (int64_t r = 0; r < rows; ++r) {
        float* row = x + r * K;
        for (int64_t g = 0; g < groups; ++g) {
            float* v = row + g * group_size;
            for (int32_t stride = 1; stride < group_size; stride *= 4) {
                const int32_t step = stride * 4;
                for (int32_t base = 0; base < group_size; base += step) {
                    for (int32_t j = 0; j < stride; ++j) {
                        float x0 = v[base + j];
                        float x1 = v[base + j + stride];
                        float x2 = v[base + j + stride * 2];
                        float x3 = v[base + j + stride * 3];
                        float s = (x0 + x3) + (x1 + x2);
                        v[base + j]              = s - 2.0f * x3;
                        v[base + j + stride]     = s - 2.0f * x2;
                        v[base + j + stride * 2] = s - 2.0f * x1;
                        v[base + j + stride * 3] = s - 2.0f * x0;
                    }
                }
            }
            for (int32_t i = 0; i < group_size; ++i) {
                v[i] *= inv_sqrt_g;
            }
        }
    }
}

/* ---- Test A: ConvRot INT8 dequant + Regular Radix-4 FWHT-256 CPU vs GPU parity ---- */
void test_fwht_parity() {
    std::printf("[TEST A] ConvRot INT8 -> Regular Radix-4 FWHT-256 CPU un-rotation vs GPU fdit_fwht256_f32...\n");
    const int32_t M = 5;   /* multiple rows */
    const int32_t G = 256; /* FWHT group size */
    std::mt19937 rng(0xFD1A7256u);

    for (const int32_t K : {512, 1024}) { /* multiple groups per row: 2 and 4 */
        const size_t nelem = static_cast<size_t>(M) * static_cast<size_t>(K);

        /* Synthetic ConvRot INT8 weights + per-row positive F32 scales (same inputs as the engine path). */
        std::vector<int8_t> w_i8(nelem);
        for (auto& v : w_i8) v = static_cast<int8_t>((rng() % 255u) - 127);
        std::vector<float> scale(static_cast<size_t>(M));
        for (auto& s : scale) s = 0.001f + 0.05f * static_cast<float>(rng() % 1000u) / 1000.0f;

        /* Dequantize on host: w_i8 * scale[r] (exactly what load_bf16's INT8 fallback does pre-FWHT). */
        std::vector<float> deq(nelem);
        for (size_t r = 0; r < static_cast<size_t>(M); ++r) {
            for (size_t c = 0; c < static_cast<size_t>(K); ++c) {
                deq[r * static_cast<size_t>(K) + c] = static_cast<float>(w_i8[r * static_cast<size_t>(K) + c]) * scale[r];
            }
        }
        /* CPU reference un-rotation: exact Regular Radix-4 FWHT-256 butterfly. */
        std::vector<float> ref = deq;
        fwht_regular_radix4_cpu_ref(ref.data(), M, K, G);

        /* GPU path — NEVER pass host vectors' .data() to CUDA: cudaMalloc + cudaMemcpyHostToDevice only,
         * every byte count multiplied by sizeof(T). */
        float* d_in = nullptr;
        float* d_out = nullptr;
        if (cudaMalloc(&d_in, sizeof(float) * nelem) != cudaSuccess ||
            cudaMalloc(&d_out, sizeof(float) * nelem) != cudaSuccess) {
            EXPECT(false, "cudaMalloc failed (K=%d)", K);
            if (d_in) cudaFree(d_in);
            if (d_out) cudaFree(d_out);
            return;
        }

        EXPECT(cudaMemcpy(d_in, deq.data(), sizeof(float) * deq.size(), cudaMemcpyHostToDevice) == cudaSuccess,
               "H2D deq upload failed (K=%d)", K);

        /* Poison the device output buffer with a NaN bit pattern before the run and verify the poison via a
         * uint32_t read-back (NaN bits compared as uint32_t, never via != NAN). */
        EXPECT(cudaMemset(d_out, 0xFF, sizeof(float) * nelem) == cudaSuccess, "poison d_out failed (K=%d)", K);
        uint32_t poison_word = 0;
        EXPECT(cudaMemcpy(&poison_word, reinterpret_cast<const char*>(d_out) + 4u * 3u, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
               "poison read-back failed (K=%d)", K);
        EXPECT(poison_word == 0xFFFFFFFFu, "poison word != NaN bit pattern: got 0x%08X", poison_word);

        /* Out-of-place run. */
        const cudaError_t e1 = fdit_fwht256_f32(static_cast<const float*>(d_in), d_out, M, K, nullptr);
        EXPECT(e1 == cudaSuccess, "fdit_fwht256_f32 out-of-place failed: %s", cudaGetErrorString(e1));
        EXPECT(cudaDeviceSynchronize() == cudaSuccess, "sync after out-of-place failed (K=%d)", K);

        std::vector<float> gpu(nelem, 0.0f);
        EXPECT(cudaMemcpy(gpu.data(), d_out, sizeof(float) * gpu.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
               "D2H download failed (K=%d)", K);

        double max_abs = 0.0;
        bool any_nan = false;
        for (size_t i = 0; i < nelem; ++i) {
            if (std::isnan(gpu[i])) { any_nan = true; break; } /* std::isnan — never x != NAN */
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(gpu[i] - ref[i])));
        }
        EXPECT(!any_nan, "GPU FWHT produced NaN outputs (K=%d)", K);
        EXPECT(max_abs < 1e-4, "CPU/GPU FWHT-256 parity max_abs=%.3e >= 1e-4 (K=%d)", max_abs, K);

        /* In-place run (kernel documents safe x_in == y_out): d_in still holds the dequantized input. */
        const cudaError_t e2 = fdit_fwht256_f32(d_in, d_in, M, K, nullptr);
        EXPECT(e2 == cudaSuccess, "fdit_fwht256_f32 in-place failed: %s", cudaGetErrorString(e2));
        EXPECT(cudaDeviceSynchronize() == cudaSuccess, "sync after in-place failed (K=%d)", K);
        std::vector<float> gpu_ip(nelem, 0.0f);
        EXPECT(cudaMemcpy(gpu_ip.data(), d_in, sizeof(float) * gpu_ip.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
               "D2H in-place download failed (K=%d)", K);
        double max_abs_ip = 0.0;
        for (size_t i = 0; i < nelem; ++i) {
            max_abs_ip = std::max(max_abs_ip, static_cast<double>(std::fabs(gpu_ip[i] - ref[i])));
        }
        EXPECT(max_abs_ip < 1e-4, "in-place CPU/GPU FWHT-256 parity max_abs=%.3e >= 1e-4 (K=%d)", max_abs_ip, K);

        cudaFree(d_in);
        cudaFree(d_out);
    }
}

/* ---- Minimal safetensors writer for the synthetic ComfyUI-style checkpoint ---- */
struct SynthTensor {
    std::string key;
    std::string dtype;           /* "BF16" | "F32" | "I8" | "U8" */
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;  /* little-endian raw payload */
};

static SynthTensor mk_bf16(const std::string& key, std::vector<int64_t> shape, const std::vector<float>& vals) {
    SynthTensor t;
    t.key = key; t.dtype = "BF16"; t.shape = std::move(shape);
    t.bytes.resize(vals.size() * 2u);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = f32_to_bf16_rne_bits(vals[i]);
        std::memcpy(&t.bytes[2u * i], &b, sizeof(b));
    }
    return t;
}

static SynthTensor mk_f32(const std::string& key, std::vector<int64_t> shape, const std::vector<float>& vals) {
    SynthTensor t;
    t.key = key; t.dtype = "F32"; t.shape = std::move(shape);
    t.bytes.resize(vals.size() * 4u);
    for (size_t i = 0; i < vals.size(); ++i) std::memcpy(&t.bytes[4u * i], &vals[i], sizeof(float));
    return t;
}

static SynthTensor mk_i8(const std::string& key, std::vector<int64_t> shape, const std::vector<int8_t>& vals) {
    SynthTensor t;
    t.key = key; t.dtype = "I8"; t.shape = std::move(shape);
    t.bytes.assign(vals.begin(), vals.end());
    return t;
}

static SynthTensor mk_u8_json(const std::string& key, const std::string& json) {
    SynthTensor t;
    t.key = key; t.dtype = "U8"; t.shape = {static_cast<int64_t>(json.size())};
    t.bytes.assign(json.begin(), json.end());
    return t;
}

static SynthTensor mk_raw(const std::string& key, const std::string& dtype, std::vector<int64_t> shape, std::vector<uint8_t> bytes) {
    SynthTensor t;
    t.key = key; t.dtype = dtype; t.shape = std::move(shape); t.bytes = std::move(bytes);
    return t;
}

static bool write_safetensors(const std::vector<SynthTensor>& ts, const std::string& path) {
    std::string json = "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto& t : ts) {
        if (!first) json += ',';
        first = false;
        json += '"' + t.key + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) { if (i) json += ','; json += std::to_string(t.shape[i]); }
        json += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    json += '}';

    std::vector<uint8_t> file(8 + json.size() + static_cast<size_t>(off), 0u);
    const uint64_t hl = static_cast<uint64_t>(json.size());
    std::memcpy(file.data(), &hl, 8);
    std::memcpy(file.data() + 8, json.data(), json.size());
    off = 0;
    for (const auto& t : ts) {
        if (!t.bytes.empty()) std::memcpy(file.data() + 8 + hl + off, t.bytes.data(), t.bytes.size());
        off += t.bytes.size();
    }

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t wr = std::fwrite(file.data(), 1, file.size(), f);
    std::fclose(f);
    return wr == file.size();
}

/* One full engine lifecycle: create -> stats -> destroy. Returns true iff rc==0 and stats were readable. */
static bool load_cycle(const std::string& path, int32_t* arch_out = nullptr, int32_t* hidden_out = nullptr) {
    FditFlux3Engine* eng = nullptr;
    const int32_t rc = fdit_flux3_create(path.c_str(), &eng);
    if (rc != 0 || !eng) return false;
    FditFlux3Stats st{};
    const int32_t src = fdit_flux3_get_stats(eng, &st);
    if (arch_out) *arch_out = st.arch;
    if (hidden_out) *hidden_out = st.hidden_size;
    fdit_flux3_destroy(eng);
    cudaDeviceSynchronize();
    return (src == 0);
}

/* Warmup cycle first (hygiene: context/cubin/allocator caching must not pollute deltas), then assert a
 * [0, 0, 0] B free-VRAM delta across 3 repeated create/destroy cycles. */
static void vram_delta_gate_3cycles(const std::string& path, const char* label) {
    EXPECT(load_cycle(path), "%s: warmup cycle failed", label);
    size_t prev = query_free_vram();
    int64_t deltas[3] = {};
    for (int i = 0; i < 3; ++i) {
        EXPECT(load_cycle(path), "%s: cycle %d failed", label, i);
        const size_t cur = query_free_vram();
        deltas[i] = static_cast<int64_t>(prev) - static_cast<int64_t>(cur);
        prev = cur;
    }
    std::printf("  %s VRAM leak deltas (bytes): [%lld, %lld, %lld]\n", label,
                static_cast<long long>(deltas[0]), static_cast<long long>(deltas[1]), static_cast<long long>(deltas[2]));
    EXPECT(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0,
           "%s: VRAM leak detected: [%lld, %lld, %lld] B", label,
           static_cast<long long>(deltas[0]), static_cast<long long>(deltas[1]), static_cast<long long>(deltas[2]));
}

/* ---- Test B1: synthetic ComfyUI-prefixed INT8-ConvRot checkpoint through fdit_flux3_create ---- */
void test_synth_comfy_loader() {
    std::printf("[TEST B1] Synthetic ComfyUI-prefixed INT8-ConvRot checkpoint loader...\n");

    /* Tiny FLUX.2 geometry: H=256 (%256==0), in_ch=128, txt_dim=512, mlp out_f=512 -> mlp_h=256. */
    const int32_t H = 256, IC = 128, TXTD = 512;
    const std::string P = "model.diffusion_model."; /* exercise prefix stripping on EVERY key */

    std::vector<SynthTensor> ts;

    /* BF16 linears (unprefixed loaders find them only via the stripped aliases). */
    auto bf16_vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; v[i] = 0.01f * static_cast<float>(static_cast<int32_t>((s >> 8) % 97u) - 48); }
        return v;
    };
    ts.push_back(mk_bf16(P + "img_in.weight", {H, IC}, bf16_vals(static_cast<size_t>(H) * IC, 1u)));
    ts.push_back(mk_bf16(P + "time_in.in_layer.weight", {H, 256}, bf16_vals(static_cast<size_t>(H) * 256u, 2u)));
    ts.push_back(mk_bf16(P + "time_in.out_layer.weight", {H, H}, bf16_vals(static_cast<size_t>(H) * H, 3u)));
    ts.push_back(mk_bf16(P + "double_stream_modulation_img.lin.weight", {6 * H, H}, bf16_vals(static_cast<size_t>(6 * H) * H, 4u)));
    ts.push_back(mk_bf16(P + "double_stream_modulation_txt.lin.weight", {6 * H, H}, bf16_vals(static_cast<size_t>(6 * H) * H, 5u)));
    ts.push_back(mk_bf16(P + "single_stream_modulation.lin.weight", {3 * H, H}, bf16_vals(static_cast<size_t>(3 * H) * H, 6u)));

    /* Plain INT8 input linear WITHOUT comfy_quant -> exercises the non-ConvRot dequant branch. */
    {
        const size_t n = static_cast<size_t>(H) * TXTD;
        std::vector<int8_t> w(n);
        uint32_t s = 7u;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; w[i] = static_cast<int8_t>((s >> 9) % 255u - 127); }
        std::vector<float> sc(H);
        for (int32_t r = 0; r < H; ++r) sc[r] = 0.01f * static_cast<float>(r % 7 + 1);
        ts.push_back(mk_i8(P + "txt_in.weight", {H, TXTD}, w));
        ts.push_back(mk_f32(P + "txt_in.weight_scale", {H}, sc));
    }

    /* final_layer.adaLN_modulation.1.weight: INT8 + ConvRot + SCALAR-BROADCAST scale ([1] F32 = 4 bytes). */
    {
        const size_t n = static_cast<size_t>(2 * H) * H; /* [512, 256] */
        std::vector<int8_t> w(n);
        uint32_t s = 11u;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; w[i] = static_cast<int8_t>((s >> 9) % 255u - 127); }
        ts.push_back(mk_i8(P + "final_layer.adaLN_modulation.1.weight", {2 * H, H}, w));
        ts.push_back(mk_f32(P + "final_layer.adaLN_modulation.1.weight_scale", {1}, {0.02f}));
        ts.push_back(mk_u8_json(P + "final_layer.adaLN_modulation.1.comfy_quant", "{\"convrot\": true, \"convrot_groupsize\": 256}"));
    }

    /* final_layer.linear.weight: INT8 + ConvRot + PER-ROW scale ([out_f] F32). in_ch==128 verified by rc==0:
     * the engine requires this tensor to be exactly [eng->in_ch, H] with eng->in_ch taken from img_in. */
    {
        const size_t n = static_cast<size_t>(IC) * H; /* [128, 256] */
        std::vector<int8_t> w(n);
        uint32_t s = 13u;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; w[i] = static_cast<int8_t>((s >> 9) % 255u - 127); }
        std::vector<float> sc(IC);
        for (int32_t r = 0; r < IC; ++r) sc[r] = 0.005f * static_cast<float>(r % 5 + 1);
        ts.push_back(mk_i8(P + "final_layer.linear.weight", {IC, H}, w));
        ts.push_back(mk_f32(P + "final_layer.linear.weight_scale", {IC}, sc));
        ts.push_back(mk_u8_json(P + "final_layer.linear.comfy_quant", "{\"convrot\": true, \"convrot_groupsize\": 256}"));
    }

    /* double_blocks.0: plain INT8 block linears (K dims all %256==0) + QK-norm gains stored ComfyUI-style as
     * *.norm.{query,key}_norm.weight for img_attn (alias path) and *.scale for txt_attn (direct path). */
    auto add_i8_lin = [&](const std::string& stem, int32_t rows, int32_t cols, uint32_t seed) {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        std::vector<int8_t> w(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; w[i] = static_cast<int8_t>((s >> 9) % 255u - 127); }
        std::vector<float> sc(static_cast<size_t>(rows));
        for (int32_t r = 0; r < rows; ++r) sc[r] = 0.01f * static_cast<float>((seed + static_cast<uint32_t>(r)) % 9u + 1u);
        ts.push_back(mk_i8(stem + ".weight", {rows, cols}, w));
        ts.push_back(mk_f32(stem + ".weight_scale", {rows}, sc));
    };
    {
        const std::string p = P + "double_blocks.0";
        add_i8_lin(p + ".img_attn.qkv",   3 * H, H, 21u);
        add_i8_lin(p + ".img_attn.proj",    H, H, 22u);
        add_i8_lin(p + ".img_mlp.0",       512, H, 23u); /* out_f=512 -> mlp_h=256 (%512==0) */
        add_i8_lin(p + ".img_mlp.2",       H, 256, 24u);
        add_i8_lin(p + ".txt_attn.qkv",   3 * H, H, 25u);
        add_i8_lin(p + ".txt_attn.proj",    H, H, 26u);
        add_i8_lin(p + ".txt_mlp.0",       512, H, 27u);
        add_i8_lin(p + ".txt_mlp.2",       H, 256, 28u);
        ts.push_back(mk_bf16(p + ".img_attn.norm.query_norm.weight", {128}, bf16_vals(128u, 29u))); /* alias -> .scale */
        ts.push_back(mk_bf16(p + ".img_attn.norm.key_norm.weight",   {128}, bf16_vals(128u, 30u))); /* alias -> .scale */
        ts.push_back(mk_bf16(p + ".txt_attn.norm.query_norm.scale",  {128}, bf16_vals(128u, 31u)));
        ts.push_back(mk_bf16(p + ".txt_attn.norm.key_norm.scale",    {128}, bf16_vals(128u, 32u)));
    }

    /* single_blocks.0: linear1 [3H+2*mlp_h, H] = [1280, 256], linear2 [H, H+mlp_h] = [256, 512]. */
    {
        const std::string p = P + "single_blocks.0";
        add_i8_lin(p + ".linear1", 3 * H + 512, H, 41u);
        add_i8_lin(p + ".linear2", H, H + 256, 42u);
        ts.push_back(mk_bf16(p + ".norm.query_norm.scale", {128}, bf16_vals(128u, 43u)));
        ts.push_back(mk_bf16(p + ".norm.key_norm.scale",   {128}, bf16_vals(128u, 44u)));
    }

    /* Write to a temp path (TMPDIR -> /tmp -> cwd); first writable location wins. */
    std::vector<std::string> cands;
    if (const char* td = std::getenv("TMPDIR")) cands.push_back(std::string(td) + "/fdit_test_flux3_comfy_loader_synth.safetensors");
    cands.push_back("/tmp/fdit_test_flux3_comfy_loader_synth.safetensors");
    cands.push_back("./fdit_test_flux3_comfy_loader_synth.safetensors");
    std::string path;
    for (const auto& c : cands) { if (write_safetensors(ts, c)) { path = c; break; } }
    EXPECT(!path.empty(), "could not write synthetic safetensors to any temp location");
    if (path.empty()) return;

    int32_t arch = -1, hidden = -1;
    EXPECT(load_cycle(path, &arch, &hidden), "synthetic ComfyUI checkpoint: fdit_flux3_create rc != 0");
    EXPECT(arch == FDIT_ARCH_FLUX2, "synthetic arch=%d != FDIT_ARCH_FLUX2(%d)", arch, FDIT_ARCH_FLUX2);
    EXPECT(hidden == H, "synthetic hidden_size=%d != %d", hidden, H);

    vram_delta_gate_3cycles(path, "synthetic-comfy");
    std::remove(path.c_str());
}

/* ---- Test B1b: synthetic BFL/ComfyUI FLUX.2 [dev] NVFP4-mixed checkpoint (BF16 attn + NVFP4 MLP/single + guidance_in) ---- */
void test_synth_bfl_nvfp4_mixed() {
    std::printf("[TEST B1b] Synthetic BFL/ComfyUI FLUX.2 [dev] NVFP4-mixed + guidance_in...\n");
    if (fdit_nvfp4_is_supported() == 0) {
        std::printf("  [SKIP] NVFP4 requires sm_120+ (Blackwell)\n");
        return;
    }

    constexpr int32_t H = 256, IC = 128, TXTD = 256, MLPH = 256;
    std::vector<SynthTensor> ts;
    auto bf16_vals = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; v[i] = 0.01f * static_cast<float>(static_cast<int32_t>((s >> 8) % 97u) - 48); }
        return v;
    };
    auto add_bfl_nvfp4 = [&](const std::string& stem, int32_t rows, int32_t cols, uint32_t seed) {
        const size_t n_q = static_cast<size_t>(rows) * static_cast<size_t>(cols / 2);
        std::vector<uint8_t> q(n_q);
        uint32_t s = seed;
        for (size_t i = 0; i < n_q; ++i) { s = s * 1664525u + 1013904223u; q[i] = static_cast<uint8_t>((s >> 16) & 0x77u); }
        const size_t n_bs = fdit_nvfp4_bscale_bytes(rows, cols);
        std::vector<uint8_t> bs(n_bs, 0x38u); /* FP8 E4M3 1.0f */
        ts.push_back(mk_raw(stem + ".weight", "U8", {rows, cols / 2}, std::move(q)));
        ts.push_back(mk_raw(stem + ".weight_scale", "F8_E4M3", {rows, cols / 16}, std::move(bs)));
        ts.push_back(mk_f32(stem + ".weight_scale_2", {}, {0.01f}));
    };

    ts.push_back(mk_bf16("img_in.weight", {H, IC}, bf16_vals(static_cast<size_t>(H) * IC, 1u)));
    ts.push_back(mk_bf16("txt_in.weight", {H, TXTD}, bf16_vals(static_cast<size_t>(H) * TXTD, 2u)));
    ts.push_back(mk_bf16("time_in.in_layer.weight", {H, 256}, bf16_vals(static_cast<size_t>(H) * 256u, 3u)));
    ts.push_back(mk_bf16("time_in.out_layer.weight", {H, H}, bf16_vals(static_cast<size_t>(H) * H, 4u)));
    ts.push_back(mk_bf16("guidance_in.in_layer.weight", {H, 256}, bf16_vals(static_cast<size_t>(H) * 256u, 5u)));
    ts.push_back(mk_bf16("guidance_in.out_layer.weight", {H, H}, bf16_vals(static_cast<size_t>(H) * H, 6u)));
    ts.push_back(mk_bf16("double_stream_modulation_img.lin.weight", {6 * H, H}, bf16_vals(static_cast<size_t>(6 * H) * H, 7u)));
    ts.push_back(mk_bf16("double_stream_modulation_txt.lin.weight", {6 * H, H}, bf16_vals(static_cast<size_t>(6 * H) * H, 8u)));
    ts.push_back(mk_bf16("single_stream_modulation.lin.weight", {3 * H, H}, bf16_vals(static_cast<size_t>(3 * H) * H, 9u)));
    ts.push_back(mk_bf16("final_layer.adaLN_modulation.1.weight", {2 * H, H}, bf16_vals(static_cast<size_t>(2 * H) * H, 10u)));
    ts.push_back(mk_bf16("final_layer.linear.weight", {IC, H}, bf16_vals(static_cast<size_t>(IC) * H, 11u)));

    /* double_blocks.0: BF16 lossless attention (QuantKind::kBf16) + BFL NVFP4 MLPs */
    ts.push_back(mk_bf16("double_blocks.0.img_attn.qkv.weight",  {3 * H, H}, bf16_vals(static_cast<size_t>(3 * H) * H, 21u)));
    ts.push_back(mk_bf16("double_blocks.0.img_attn.proj.weight", {H, H},     bf16_vals(static_cast<size_t>(H) * H, 22u)));
    add_bfl_nvfp4("double_blocks.0.img_mlp.0", 2 * MLPH, H, 23u);
    add_bfl_nvfp4("double_blocks.0.img_mlp.2", H, MLPH, 24u);
    ts.push_back(mk_bf16("double_blocks.0.txt_attn.qkv.weight",  {3 * H, H}, bf16_vals(static_cast<size_t>(3 * H) * H, 25u)));
    ts.push_back(mk_bf16("double_blocks.0.txt_attn.proj.weight", {H, H},     bf16_vals(static_cast<size_t>(H) * H, 26u)));
    add_bfl_nvfp4("double_blocks.0.txt_mlp.0", 2 * MLPH, H, 27u);
    add_bfl_nvfp4("double_blocks.0.txt_mlp.2", H, MLPH, 28u);
    ts.push_back(mk_bf16("double_blocks.0.img_attn.norm.query_norm.scale", {128}, bf16_vals(128u, 29u)));
    ts.push_back(mk_bf16("double_blocks.0.img_attn.norm.key_norm.scale",   {128}, bf16_vals(128u, 30u)));
    ts.push_back(mk_bf16("double_blocks.0.txt_attn.norm.query_norm.scale", {128}, bf16_vals(128u, 31u)));
    ts.push_back(mk_bf16("double_blocks.0.txt_attn.norm.key_norm.scale",   {128}, bf16_vals(128u, 32u)));

    /* single_blocks.0: BFL NVFP4 linear1 + linear2 */
    add_bfl_nvfp4("single_blocks.0.linear1", 3 * H + 2 * MLPH, H, 41u);
    add_bfl_nvfp4("single_blocks.0.linear2", H, H + MLPH, 42u);
    ts.push_back(mk_bf16("single_blocks.0.norm.query_norm.scale", {128}, bf16_vals(128u, 43u)));
    ts.push_back(mk_bf16("single_blocks.0.norm.key_norm.scale",   {128}, bf16_vals(128u, 44u)));

    const std::string path = "/tmp/fdit_test_bfl_nvfp4_mixed_synth.safetensors";
    EXPECT(write_safetensors(ts, path), "write synthetic BFL NVFP4-mixed safetensors failed");

    auto run_forward_check = [&](const char* tag) {
        FditFlux3Engine* eng = nullptr;
        int32_t rc = fdit_flux3_create(path.c_str(), &eng);
        EXPECT(rc == 0 && eng != nullptr, "%s: fdit_flux3_create rc=%d", tag, rc);
        if (!eng) return;
        FditFlux3Stats st{};
        fdit_flux3_get_stats(eng, &st);
        EXPECT(st.arch == FDIT_ARCH_FLUX2, "%s: arch=%d", tag, st.arch);
        EXPECT(st.nvfp4_layers == 6, "%s: nvfp4_layers=%d != 6", tag, st.nvfp4_layers);
        fdit_flux3_set_attn_mode(eng, FDIT_ATTN_BF16_FA2, 0.0f, 1);

        const int32_t lh = 4, lw = 4, tlen = 16;
        const size_t x_n = static_cast<size_t>(IC) * lh * lw;
        const size_t t_n = static_cast<size_t>(tlen) * TXTD;
        void *dx = nullptr, *dt = nullptr, *dout = nullptr;
        cudaMalloc(&dx, x_n * 2u);
        cudaMalloc(&dt, t_n * 2u);
        cudaMalloc(&dout, x_n * 2u);
        cudaMemset(dx, 0x3C, x_n * 2u);
        cudaMemset(dt, 0x3C, t_n * 2u);
        cudaMemset(dout, 0, x_n * 2u);
        int32_t frc = fdit_flux3_forward(eng, dx, lh, lw, 0.5f, 0.25f, dt, tlen, 0, dout, nullptr);
        cudaDeviceSynchronize();
        EXPECT(frc == 0, "%s: fdit_flux3_forward(BF16-FA2) rc=%d", tag, frc);
        std::vector<uint16_t> ho(x_n);
        cudaMemcpy(ho.data(), dout, x_n * 2u, cudaMemcpyDeviceToHost);
        bool all_finite = true;
        for (uint16_t b : ho) {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            if (!std::isfinite(f)) { all_finite = false; break; }
        }
        EXPECT(all_finite, "%s: non-finite output in BFL NVFP4-mixed forward", tag);
        cudaFree(dx); cudaFree(dt); cudaFree(dout);
        fdit_flux3_destroy(eng);
    };

    run_forward_check("bfl-nvfp4-mixed-resident");
#ifndef _WIN32
    setenv("FDIT_STREAM_BLOCKS", "1", 1);
    run_forward_check("bfl-nvfp4-mixed-streamed");
    unsetenv("FDIT_STREAM_BLOCKS");
#endif
    vram_delta_gate_3cycles(path, "bfl-nvfp4-mixed");
    std::remove(path.c_str());
}

/* ---- Test B2: real ComfyUI checkpoints when present on disk ---- */
void test_real_checkpoints() {
    std::printf("[TEST B2] Real ComfyUI checkpoints (when present on disk)...\n");

    const char* k_v3 = "/home/kari/ComfyUI/models/diffusion_models/Flux2-Klein-9B-True-V3-INT8-ConvRot.safetensors";
    if (!file_exists(k_v3)) {
        std::printf("  [SKIP] %s not present\n", k_v3);
    } else {
        int32_t arch = -1, hidden = -1;
        EXPECT(load_cycle(k_v3, &arch, &hidden), "V3 ConvRot INT8 checkpoint: fdit_flux3_create rc != 0");
        EXPECT(arch == FDIT_ARCH_FLUX2, "V3 arch=%d != FDIT_ARCH_FLUX2(%d)", arch, FDIT_ARCH_FLUX2);
        EXPECT(hidden == 4096, "V3 hidden_size=%d != 4096", hidden);
        vram_delta_gate_3cycles(k_v3, "v3-int8-convrot");
    }

    const char* k_kv = "/home/kari/ComfyUI/models/diffusion_models/flux-2-klein-9b-kv-int8_convrot-civitai.safetensors";
    if (!file_exists(k_kv)) {
        std::printf("  [SKIP] %s not present\n", k_kv);
    } else {
        /* Unprefixed legacy checkpoint must STILL load cleanly (rc==0) after the normalization changes. */
        EXPECT(load_cycle(k_kv), "unprefixed civitai checkpoint: fdit_flux3_create rc != 0");
        vram_delta_gate_3cycles(k_kv, "civitai-unprefixed");
    }
}

} /* namespace */

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    std::printf("Ferrite-DiT ComfyUI Loader Suite on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    test_fwht_parity();
    test_synth_comfy_loader();
    test_synth_bfl_nvfp4_mixed();
    test_real_checkpoints();

    if (g_fails == 0) {
        std::printf("\nALL COMFY LOADER TESTS PASSED (%d/%d checks, 0 failures)!\n", g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "\n%d/%d CHECKS FAILED\n", g_fails, g_checks);
    return 1;
}
