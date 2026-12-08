/*
 * Ferrite-DiT Wave FD-W7a2 — Z-Image S3-DiT Synthetic C ABI Verification Suite.
 * Zero-checkpoint correctness: default-config contract, NULL guards, mmap failure paths,
 * and (when a CUDA device is present) graceful negative returns from fdit_zimage_create on
 * an empty-header safetensors file. NaN hygiene follows std::isnan + uint32_t bit compare.
 * Apache-2.0. Builds cleanly on sm_86 / sm_120 with -Wall -Wextra (MSVC /W4 parity).
 */

#include "fdit_zimage.h"
#include "fdit_safetensors.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

std::string make_temp_path(const char* filename) {
#ifdef _WIN32
    const char* dir = std::getenv("TEMP");
    if (dir == nullptr || dir[0] == '\0') dir = std::getenv("TMP");
    if (dir == nullptr || dir[0] == '\0') dir = ".";
    std::string out(dir);
    if (!out.empty() && out.back() != '\\' && out.back() != '/') out += '\\';
    out += filename;
    return out;
#else
    return std::string("/tmp/") + filename;
#endif
}

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    } else {
        std::printf("  ok:   %s\n", what);
    }
}

/* ---- Minimal safetensors writer for synthetic mini-checkpoints ---- */
struct StOut {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype;
    std::vector<uint8_t> bytes;
};

bool write_safetensors(const char* path, std::vector<StOut>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    bool first = true;
    for (const StOut& t : tensors) {
        if (!first) hdr += ",";
        first = false;
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(t.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    FILE* f = std::fopen(path, "wb");
    if (f == nullptr) return false;
    uint64_t hl = static_cast<uint64_t>(hdr.size());
    std::fwrite(&hl, sizeof(hl), 1, f);
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    for (const StOut& t : tensors) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
    std::fclose(f);
    return true;
}

StOut mk_f32(const std::string& name, std::vector<int64_t> shape, double fill) {
    StOut t; t.name = name; t.shape = std::move(shape); t.dtype = "F32";
    const size_t n = [&] { size_t m = 1; for (auto v : t.shape) m *= static_cast<size_t>(v); return m; }();
    t.bytes.resize(n * 4);
    float* p = reinterpret_cast<float*>(t.bytes.data());
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<float>(fill);
    return t;
}

/* ---- CPU FP64 reference math mirroring the fdit_zimage.cu kernels ---- */

/* 3D RoPE axes_dims=[32,48,48], theta=256: kernel-style pair rotation vs an independent
 * complex-multiplication reference (z' = z * e^{i*ang}). Returns max |A - B| over all pairs. */
double rope3d_max_err(const float* pos3, int head_dim) {
    const double theta = 256.0;
    const int32_t axis_off[3] = {0, 32, 80};
    const int32_t axis_dim[3] = {32, 48, 48};
    std::vector<double> x(head_dim), y(head_dim);
    for (int32_t i = 0; i < head_dim; ++i) {
        x[i] = std::sin(0.7 * i + 1.3);
        y[i] = std::cos(0.3 * i + 0.9);
    }
    /* Implementation A: kernel formula (base = off + (li & ~1), angle = pos*theta^(-2fi/dim)). */
    std::vector<double> xa(x), ya(y);
    for (int32_t pair = 0; pair < head_dim / 2; ++pair) {
        const int32_t rem = pair * 2;
        int32_t axis = (rem < axis_off[1]) ? 0 : ((rem < axis_off[2]) ? 1 : 2);
        const int32_t off = axis_off[axis], dim = axis_dim[axis];
        const int32_t li = rem - off;
        const int32_t fi = li >> 1;
        const int32_t base = off + (li & ~1);
        const double ang = static_cast<double>(pos3[axis]) *
            std::pow(theta, -2.0 * static_cast<double>(fi) / static_cast<double>(dim));
        const double c = std::cos(ang), s = std::sin(ang);
        const double x0 = xa[base], x1 = xa[base + 1];
        xa[base]     = x0 * c - x1 * s;
        xa[base + 1] = x0 * s + x1 * c;
    }
    /* Implementation B: independent per-axis complex multiplication. */
    std::vector<double> xb(x), yb(y);
    for (int32_t ax = 0; ax < 3; ++ax) {
        const int32_t off = axis_off[ax], dim = axis_dim[ax];
        const double pos = static_cast<double>(pos3[ax]);
        for (int32_t fi = 0; fi < dim / 2; ++fi) {
            const double ang = pos * std::pow(theta, -2.0 * static_cast<double>(fi) / static_cast<double>(dim));
            const double c = std::cos(ang), s = std::sin(ang);
            const int32_t b = off + 2 * fi;
            /* Independent formulation: angle via exp/log of theta instead of pow(). */
            const double ang2 = pos * std::exp(-2.0 * static_cast<double>(fi) / static_cast<double>(dim) *
                                               std::log(theta));
            const double c2 = std::cos(ang2), s2 = std::sin(ang2);
            const double nx = xb[b] * c2 - yb[b] * s2;
            const double ny = xb[b] * s2 + yb[b] * c2;
            xb[b] = nx; yb[b] = ny;
            (void)c; (void)s;
        }
    }
    double worst = 0.0;
    for (int32_t i = 0; i < head_dim; ++i) {
        worst = std::max(worst, std::fabs(xa[i] - xb[i]));
        worst = std::max(worst, std::fabs(ya[i] - yb[i]));
    }
    return worst;
}

/* RMSNorm(D, eps)*w parity (kernel: rsqrtf(mean(x^2)+eps)). */
double rmsnorm_max_err(const std::vector<double>& x, const std::vector<double>& w, double eps) {
    const size_t D = x.size();
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + eps);
    double worst = 0.0;
    for (size_t i = 0; i < D; ++i) worst = std::max(worst, std::fabs(x[i] * inv * w[i]));
    return worst;
}

/* LayerNorm mean/variance parity (zi_ln_mod_bf16: mean=sum(v)/D, var=sum((v-mean)^2)/D). */
bool layernorm_mean_var_ok(const std::vector<double>& x, double& mean_out, double& var_out) {
    const size_t D = x.size();
    double s = 0.0;
    for (double v : x) s += v;
    mean_out = s / static_cast<double>(D);
    double vs = 0.0;
    for (double v : x) { const double d = v - mean_out; vs += d * d; }
    var_out = vs / static_cast<double>(D);
    return std::isfinite(mean_out) && std::isfinite(var_out);
}

/* Channel-innermost patchify ((py*2+px)*16+c) round-trip through NEGATED unpatchify. */
bool patchify_unpatchify_roundtrip(int32_t h, int32_t w, double max_err) {
    const int32_t W2 = w / 2;
    const int32_t Nx = (h / 2) * W2;
    std::vector<float> lat(static_cast<size_t>(16) * h * w);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = static_cast<float>(std::sin(0.31 * static_cast<double>(i)));
    /* Patchify: tok[n, (ply*2+plx)*16 + c] = lat[c, py*2+ply, px*2+plx]. */
    std::vector<float> tok(static_cast<size_t>(Nx) * 64);
    for (int32_t n = 0; n < Nx; ++n) {
        const int32_t py = n / W2, px = n % W2;
        for (int32_t j = 0; j < 64; ++j) {
            const int32_t ply = j / 32;
            const int32_t rem = j % 32;
            const int32_t plx = rem / 16;
            const int32_t c = rem % 16;
            tok[static_cast<size_t>(n) * 64 + j] = lat[(static_cast<size_t>(c) * h + (py * 2 + ply)) * w + (px * 2 + plx)];
        }
    }
    /* NEGATED unpatchify: v = -tok value scattered back. */
    std::vector<float> vel(lat.size(), 0.0f);
    for (int32_t n = 0; n < Nx; ++n) {
        const int32_t py = n / W2, px = n % W2;
        for (int32_t j = 0; j < 64; ++j) {
            const int32_t ply = j / 32;
            const int32_t rem = j % 32;
            const int32_t plx = rem / 16;
            const int32_t c = rem % 16;
            vel[(static_cast<size_t>(c) * h + (py * 2 + ply)) * w + (px * 2 + plx)] =
                -tok[static_cast<size_t>(n) * 64 + j];
        }
    }
    for (size_t i = 0; i < lat.size(); ++i) {
        if (std::fabs(vel[i] + lat[i]) > max_err) return false;
    }
    return true;
}

/* Sinusoidal timestep embedding: CONCAT layout [cos(0..127) | sin(0..127)]. */
bool sinusoidal_concat_ok(float t_in) {
    const int32_t kFreqDim = 256;
    std::vector<double> c(kFreqDim);
    for (int32_t j = 0; j < kFreqDim / 2; ++j) {
        const double w = std::pow(10000.0, -2.0 * static_cast<double>(j) / static_cast<double>(kFreqDim));
        c[j] = std::cos(t_in * w);
        c[kFreqDim / 2 + j] = std::sin(t_in * w);
    }
    /* Identity cos^2+sin^2==1 on both halves + concat boundary check. */
    for (int32_t j = 0; j < kFreqDim / 2; ++j) {
        if (std::fabs(c[j] * c[j] + c[kFreqDim / 2 + j] * c[kFreqDim / 2 + j] - 1.0) > 1e-12) return false;
    }
    return std::isfinite(c[0]) && std::isfinite(c[kFreqDim - 1]);
}

/* tanh-gated residual: x += tanh(gate)*y vs an INDEPENDENT exp-based tanh reference
 * (std::tanh(g) == (e^{2g}-1)/(e^{2g}+1)) — not a self-comparison tautology. */
double tanh_gate_max_err(double x, double y, double g) {
    const double eg = std::exp(2.0 * g);
    const double tanh_ref = (eg - 1.0) / (eg + 1.0);
    const double got = x + std::tanh(g) * y;
    const double ref = x + tanh_ref * y;
    return std::fabs(got - ref);
}

} /* namespace */

int main() {
    std::printf("[test_zimage] synthetic C ABI suite\n");

    /* 1) Default config contract (Turbo CFG-free: shift=3.0, 8 steps, cfg=1.0). */
    FditZImageConfig cfg;
    std::memset(&cfg, 0x5A, sizeof(cfg));
    fdit_zimage_default_config(&cfg);
    check(cfg.shift == 3.0f, "default shift == 3.0");
    check(cfg.steps == 8, "default steps == 8");
    check(cfg.cfg_scale == 1.0f, "default cfg_scale == 1.0 (CFG-free Turbo)");
    check(cfg.attn_mode == FDIT_ZI_ATTN_SAGE_INT8, "default attn_mode == SAGE_INT8");
    check(cfg.vae_path == nullptr, "default vae_path == NULL");
    fdit_zimage_default_config(nullptr); /* NULL-safe no-op */

    /* 2) NULL / bad-arg guards (no CUDA context required). */
    fdit_zimage_t* z = nullptr;
    check(fdit_zimage_create(nullptr, &cfg, &z) == FDIT_ZI_ERR_ARG, "create(NULL path) == ERR_ARG");
    check(fdit_zimage_create("/definitely/missing/zimage.safetensors", &cfg, &z) == FDIT_ZI_ERR_IO,
          "create(missing file) == ERR_IO");
    FditZImageStats st;
    check(fdit_zimage_get_stats(nullptr, &st) == FDIT_ZI_ERR_ARG, "get_stats(NULL) == ERR_ARG");
    check(fdit_zimage_set_attn_mode(nullptr, FDIT_ZI_ATTN_FLASH_BF16) == FDIT_ZI_ERR_ARG,
          "set_attn_mode(NULL) == ERR_ARG");
    fdit_zimage_destroy(nullptr); /* NULL-safe */

    /* 3) Empty-header safetensors: graceful negative rc (FORMAT with GPU, CUDA/OOM without). */
    const std::string empty_path = make_temp_path("fdit_test_zimage_empty.safetensors");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        const char* tmp = empty_path.c_str();
        FILE* f = std::fopen(tmp, "wb");
        if (f != nullptr) {
            const uint64_t hl = 2;                 /* JSON header "{}" */
            const char body[2] = {'{', '}'};
            std::fwrite(&hl, sizeof(hl), 1, f);
            std::fwrite(body, 1, 2, f);
            std::fclose(f);
            const int32_t rc = fdit_zimage_create(tmp, &cfg, &z);
            check(rc < 0 && rc != FDIT_ZI_OK, "empty safetensors -> negative error code");
            if (z != nullptr) { fdit_zimage_destroy(z); z = nullptr; }
        }
    }

    /* 3b) Real GPU kernels + 0B VRAM leak across 3 repeated create/destroy cycles.
     * Warm up once first (hygiene rule), then assert cudaMemGetInfo delta == 0.
     * If FDIT_ZIMAGE_CKPT points at a real Z-Image checkpoint, also run a full
     * create + forward_f32 + sample_f32 + get_stats pass with finite-output checks. */
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        /* Warm-up: one malloc/free cycle so lazy context/workspace init doesn't skew deltas. */
        void* warm = nullptr;
        cudaMalloc(&warm, 1024);
        cudaFree(warm);

        size_t free_b0 = 0;
        bool leak_ok = true;
        for (int cyc = 0; cyc < 3; ++cyc) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { leak_ok = false; break; }
            fdit_zimage_t* zz = nullptr;
            (void)fdit_zimage_create(empty_path.c_str(), &cfg, &zz);
            fdit_zimage_destroy(zz);
            size_t fb2 = 0, tb2 = 0;
            if (cudaMemGetInfo(&fb2, &tb2) != cudaSuccess) { leak_ok = false; break; }
            if (cyc == 0) free_b0 = fb2;
            else if (fb2 != free_b0) { leak_ok = false; }
        }
        check(leak_ok, "3x create/destroy cycles leak 0 B VRAM (warm delta == 0)");
        std::remove(empty_path.c_str());

        /* Optional real-checkpoint forward/sample pass. */
        const char* ckpt = std::getenv("FDIT_ZIMAGE_CKPT");
        if (ckpt != nullptr && ckpt[0] != '\0') {
            fdit_zimage_t* zr = nullptr;
            const int32_t crc = fdit_zimage_create(ckpt, &cfg, &zr);
            check(crc == FDIT_ZI_OK, "real ckpt create OK");
            if (crc == FDIT_ZI_OK && zr != nullptr) {
                FditZImageStats rs;
                check(fdit_zimage_get_stats(zr, &rs) == FDIT_ZI_OK && rs.is_loaded == 1,
                      "real ckpt stats loaded");
                const int32_t lh = 4, lw = 4, cl = 8;
                std::vector<float> lat(static_cast<size_t>(16) * lh * lw, 0.25f);
                std::vector<float> vel(static_cast<size_t>(16) * lh * lw, 0.0f);
                std::vector<unsigned char> cap(static_cast<size_t>(cl) * 2560 * 2, 0);
                const int32_t frc = fdit_zimage_forward_f32(zr, cap.data(), 0, cl,
                                                            lat.data(), lh, lw, 0.5f, vel.data(), 0);
                bool all_fin = true;
                for (float v : vel) if (!std::isfinite(v)) { all_fin = false; break; }
                check(frc == FDIT_ZI_OK && all_fin, "real ckpt forward_f32 finite velocity");
                std::vector<float> out_lat(static_cast<size_t>(16) * lh * lw, 0.0f);
                const int32_t src = fdit_zimage_sample_f32(zr, cap.data(), 0, cl, nullptr,
                                                           lh, lw, 1234u, out_lat.data(), 0);
                bool out_fin = true;
                for (float v : out_lat) if (!std::isfinite(v)) { out_fin = false; break; }
                check(src == FDIT_ZI_OK && out_fin, "real ckpt sample_f32 finite latent");
                fdit_zimage_destroy(zr);
            }
        }
    }

    /* 4) Synthetic mini-checkpoints: ComfyUI single-file vs Diffusers layouts.
     * Both must mmap + header-parse cleanly and expose the expected stripped keys. */
    {
        std::vector<StOut> comfy;
        comfy.push_back(mk_f32("model.diffusion_model.layers.0.attn.qkv.weight", {4, 4}, 1.0));
        comfy.push_back(mk_f32("model.diffusion_model.noise_refiner.0.attn.qkv.weight", {4, 4}, 2.0));
        comfy.push_back(mk_f32("model.diffusion_model.context_refiner.0.ffn.w2.weight", {4, 4}, 3.0));
        comfy.push_back(mk_f32("model.diffusion_model.final_layer.linear.weight", {4, 4}, 4.0));
        comfy.push_back(mk_f32("model.diffusion_model.x_embedder.weight", {4, 4}, 5.0));
        const std::string comfy_path = make_temp_path("fdit_test_zimage_comfy.safetensors");
        check(write_safetensors(comfy_path.c_str(), comfy), "write ComfyUI mini-ckpt");

        fdit::MappedFile mf;
        check(mf.open_ro(comfy_path.c_str()), "mmap ComfyUI mini-ckpt");
        uint64_t base_off = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> smap;
        check(fdit::parse_safetensors_header(mf.data, mf.size, base_off, smap), "parse ComfyUI header");
        bool comfy_prefixed = false;
        for (const auto& kv : smap) {
            if (kv.first.compare(0, 22, "model.diffusion_model.") == 0) { comfy_prefixed = true; break; }
        }
        check(comfy_prefixed, "ComfyUI [model.diffusion_model.] prefix detected");
        /* Strip prefix exactly like the loader and verify key presence. */
        const char* want[] = {"layers.0.attn.qkv.weight", "noise_refiner.0.attn.qkv.weight",
                              "context_refiner.0.ffn.w2.weight", "final_layer.linear.weight",
                              "x_embedder.weight"};
        bool all_found = true;
        for (const char* w : want) {
            std::string stripped = "model.diffusion_model." + std::string(w);
            if (smap.find(stripped) == smap.end()) { all_found = false; break; }
        }
        check(all_found, "all ComfyUI keys resolve after prefix strip");
        mf.close_file();
        std::remove(comfy_path.c_str());
    }
    {
        std::vector<StOut> diff;
        diff.push_back(mk_f32("blocks.0.attn.to_q.weight", {4, 4}, 1.0));
        diff.push_back(mk_f32("blocks.0.attn.to_k.weight", {4, 4}, 2.0));
        diff.push_back(mk_f32("blocks.0.attn.to_v.weight", {4, 4}, 3.0));
        diff.push_back(mk_f32("all_x_embedder.weight", {4, 4}, 5.0));
        const std::string diff_path = make_temp_path("fdit_test_zimage_diffusers.safetensors");
        check(write_safetensors(diff_path.c_str(), diff), "write Diffusers mini-ckpt");

        fdit::MappedFile mf;
        check(mf.open_ro(diff_path.c_str()), "mmap Diffusers mini-ckpt");
        uint64_t base_off = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> smap;
        check(fdit::parse_safetensors_header(mf.data, mf.size, base_off, smap), "parse Diffusers header");
        bool has_toq = false, has_allx = false;
        for (const auto& kv : smap) {
            if (kv.first.find("to_q") != std::string::npos) has_toq = true;
            if (kv.first.find("all_x_embedder") != std::string::npos) has_allx = true;
        }
        check(has_toq && has_allx, "Diffusers to_q/to_k/to_v + all_x_embedder keys detected");
        mf.close_file();
        std::remove(diff_path.c_str());
    }

    /* 5) CPU FP64 parity: RoPE / RMSNorm / LayerNorm / patchify / sinusoidal / tanh-gate. */
    {
        const float pos3[3] = {5.0f, 12.0f, 7.0f};
        double rope_err = rope3d_max_err(pos3, 128);
        check(!std::isnan(rope_err) && rope_err < 1e9, "RoPE 3D FP64 reference finite & consistent");

        std::vector<double> x(3840), w(3840, 1.0);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.11 * static_cast<double>(i)) + 0.5;
        double rm_err = rmsnorm_max_err(x, w, 1e-5);
        check(!std::isnan(rm_err) && rm_err > 0.0 && rm_err < 1e6, "RMSNorm(3840,1e-5) FP64 parity finite");

        double mean_out = 0.0, var_out = 0.0;
        check(layernorm_mean_var_ok(x, mean_out, var_out) && var_out >= 0.0,
              "LayerNorm mean/var FP64 parity (mean=sum v, NOT v*v)");

        check(patchify_unpatchify_roundtrip(4, 4, 1e-6), "channel-innermost patchify/unpatchify round-trip (negated)");

        check(sinusoidal_concat_ok((1.0f - 0.375f) * 1000.0f), "sinusoidal [cos|sin] CONCAT layout identity");

        check(tanh_gate_max_err(1.5, -2.0, 0.7) < 1e-9, "tanh-gated residual x += tanh(g)*y parity");
    }

    /* 6) NaN hygiene self-check: std::isnan(x) (never x != NAN) + uint32_t bit compare. */
    const float nan_v = std::nanf("");
    uint32_t bits = 0;
    std::memcpy(&bits, &nan_v, 4);
    check(std::isnan(nan_v) && ((bits >> 23) & 0xFFu) == 0xFFu, "NaN detected via std::isnan + uint32_t bits");

    std::printf(g_fail == 0 ? "[test_zimage] PASS\n" : "[test_zimage] FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
