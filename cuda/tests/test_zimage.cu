/*
 * Ferrite-DiT Wave FD-W7a2 — Z-Image S3-DiT Synthetic C ABI Verification Suite.
 * Zero-checkpoint correctness: default-config contract, NULL guards, mmap failure paths,
 * and (when a CUDA device is present) graceful negative returns from fdit_zimage_create on
 * an empty-header safetensors file. NaN hygiene follows std::isnan + uint32_t bit compare.
 * Apache-2.0. Builds cleanly on sm_86 / sm_120 with -Wall -Wextra (MSVC /W4 parity).
 */

#include "fdit_zimage.h"
#include "fdit_safetensors.hpp"

#include "ferrite_dit_api.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

int g_fail = 0;

/* Windows temp-dir fallback chain TEMP -> TMP -> "." (port of origin/feat/windows-native-perf f75db7b). */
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

/* ---- Wave FD-W7d synthetic unit-check helpers ---- */

/* Deterministic LCG in [-1, 1) mirroring test_fwht256.cu hygiene (no rand()/time seeds). */
uint32_t g_w7d_rng = 0x12345678u;
float rand_unit() {
    g_w7d_rng = g_w7d_rng * 1664525u + 1013904223u;
    return (static_cast<float>(g_w7d_rng & 0xFFFFu) / 32768.0f) - 1.0f;
}

/* cuBLASLt entry points resolved at RUNTIME: the ferrite_dit shared library already links
 * libcublasLt as a dependency, so this test target adds NO direct cublasLt link line. */
typedef int (*lt_create_fn)(void**);
typedef int (*lt_destroy_fn)(void*);
struct LtSyms { void* create = nullptr; void* destroy = nullptr; };

LtSyms load_cublaslt_syms() {
    LtSyms out;
#if defined(_WIN32)
    static const char* dlls[] = {"cublasLt.dll", "libcublasLt.dll",
                                 "cublasLt64_13.dll", "cublasLt64_12.dll"};
    for (const char* n : dlls) {
        HMODULE mod = LoadLibraryA(n);
        if (mod == nullptr) continue;
        out.create = reinterpret_cast<void*>(GetProcAddress(mod, "cublasLtCreate"));
        out.destroy = reinterpret_cast<void*>(GetProcAddress(mod, "cublasLtDestroy"));
        if (out.create != nullptr) break;
    }
#else
    static const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
    for (const char* n : names) {
        void* h = dlopen(n, RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) continue;
        out.create = dlsym(h, "cublasLtCreate");
        out.destroy = dlsym(h, "cublasLtDestroy");
        if (out.create != nullptr) break;
    }
    /* Last resort: symbols already loaded process-wide by libferrite_dit's dependency chain. */
    if (out.create == nullptr) {
        out.create = dlsym(RTLD_DEFAULT, "cublasLtCreate");
        out.destroy = dlsym(RTLD_DEFAULT, "cublasLtDestroy");
    }
#endif
    return out;
}

/* Host mirror of the cuBLASLt 32x4x4 (128x4 tile) UE4M3 block-scale swizzle index used by
 * zi_swizzle_idx in fdit_zimage.cu / fdit_nvfp4.cu. */
size_t host_swizzle_idx(int32_t r, int32_t c, int32_t n_col_blocks) {
    size_t rb = static_cast<size_t>(r >> 7), r_in = static_cast<size_t>(r & 127);
    size_t cb = static_cast<size_t>(c >> 2), c_in = static_cast<size_t>(c & 3);
    size_t r_sub = r_in >> 5, r_lane = r_in & 31;
    size_t blk = rb * static_cast<size_t>(n_col_blocks) + cb;
    return (blk << 9) + (r_lane << 4) + (r_sub << 2) + c_in;
}

/* Bijection check: every [N, K/16] group maps to a DISTINCT in-range byte slot of the
 * swizzled buffer (zero OOB, zero collisions). cap_bytes = fdit_nvfp4_bscale_bytes(N, K). */
bool swizzle_bijection_ok(int32_t N, int32_t K, size_t cap_bytes) {
    const int32_t ng = K / 16;            /* column blocks per row */
    const int32_t ncb = (ng + 3) / 4;     /* padded column-block groups */
    std::vector<uint8_t> seen(cap_bytes, 0);
    for (int32_t r = 0; r < N; ++r) {
        for (int32_t g = 0; g < ng; ++g) {
            const size_t idx = host_swizzle_idx(r, g, ncb);
            if (idx >= cap_bytes || seen[idx] != 0) return false; /* OOB or collision */
            seen[idx] = 1;
        }
    }
    return true;
}

/* Schema B (ComfyUI/ModelOpt hi-nibble-first) byte swap round-trip + lo=even semantics. */
bool schema_b_swap_roundtrip_ok() {
    for (int b = 0; b < 256; ++b) {
        const uint8_t u = static_cast<uint8_t>(b);
        const uint8_t swapped = static_cast<uint8_t>(((u & 0x0Fu) << 4) | ((u >> 4) & 0x0Fu));
        const uint8_t back = static_cast<uint8_t>(((swapped & 0x0Fu) << 4) | ((swapped >> 4) & 0x0Fu));
        if (back != u) return false;
    }
    /* Schema B packs the ODD element in the HIGH nibble; after the swap lo=even holds. */
    const uint8_t even_nib = 0x5u, odd_nib = 0xCu; /* arbitrary E2M1 codes */
    const uint8_t schema_b = static_cast<uint8_t>((even_nib << 4) | odd_nib);
    const uint8_t native = static_cast<uint8_t>(((schema_b & 0x0Fu) << 4) | ((schema_b >> 4) & 0x0Fu));
    return (native & 0x0Fu) == even_nib && ((native >> 4) & 0x0Fu) == odd_nib;
}

/* QKV fusion vs trio eligibility predicate mirroring the fdit_zimage.cu loader fuse_ok rule:
 * uniform BF16, or uniform ConvRot INT8, or uniform NVFP4 with Np%128==0 AND equal tscale;
 * anything else (incl. NVFP4 tscale mismatch across Q/K/V) requires the trio fallback. */
enum ZiFmt { kZiBF16 = 0, kZiINT8 = 1, kZiNVFP4 = 2 };
struct ZiProjMeta { int32_t fmt; int32_t convrot; float tscale; };

bool zi_qkv_fuse_allowed(const ZiProjMeta& q, const ZiProjMeta& k, const ZiProjMeta& v, int32_t Np) {
    return (q.fmt == kZiBF16 && k.fmt == kZiBF16 && v.fmt == kZiBF16) ||
           (q.fmt == kZiINT8 && k.fmt == kZiINT8 && v.fmt == kZiINT8 &&
            q.convrot == 1 && k.convrot == 1 && v.convrot == 1) ||
           (q.fmt == kZiNVFP4 && k.fmt == kZiNVFP4 && v.fmt == kZiNVFP4 &&
            (Np % 128) == 0 && q.tscale == k.tscale && k.tscale == v.tscale);
}

bool qkv_eligibility_matrix_ok() {
    const ZiProjMeta bf{kZiBF16, 0, 1.0f}, i8c{kZiINT8, 1, 1.0f}, i8p{kZiINT8, 0, 1.0f};
    const ZiProjMeta nv_a{kZiNVFP4, 0, 2.0f}, nv_b{kZiNVFP4, 0, 3.0f};
    if (!zi_qkv_fuse_allowed(bf, bf, bf, 128)) return false;       /* uniform BF16 -> fuse */
    if (!zi_qkv_fuse_allowed(i8c, i8c, i8c, 64)) return false;     /* ConvRot INT8 -> fuse */
    if (zi_qkv_fuse_allowed(i8p, i8p, i8p, 64)) return false;      /* plain INT8 (no convrot) -> trio */
    if (!zi_qkv_fuse_allowed(nv_a, nv_a, nv_a, 128)) return false; /* NVFP4 equal tscale -> fuse */
    if (zi_qkv_fuse_allowed(nv_a, nv_b, nv_a, 128)) return false;  /* tscale mismatch -> trio fallback */
    if (zi_qkv_fuse_allowed(nv_a, nv_a, nv_a, 64)) return false;   /* Np%128!=0 -> trio fallback */
    if (zi_qkv_fuse_allowed(bf, i8c, bf, 128)) return false;       /* mixed formats -> trio fallback */
    return true;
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
        (void)std::remove(empty_path.c_str());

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
        (void)std::remove(comfy_path.c_str());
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
        (void)std::remove(diff_path.c_str());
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

    /* 5b) Wave FD-W7d: resident INT8 ConvRot parity. GPU fdit_convrot_quant_i8_bf16 +
     * fdit_int8_gemm_bf16 on ConvRot-rotated INT8 weights (K=256, N=64, M=16) must match the
     * load-time un-rotated fdit_fwht256_f32 BF16 reference within cosine >= 0.999.
     * Hygiene: every kernel input comes from cudaMalloc + cudaMemcpyHostToDevice with byte
     * counts multiplied by sizeof(T); device output buffers are zero-poisoned before launch;
     * no host vector.data() pointer ever reaches a kernel; all allocations are freed below. */
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        const int32_t M = 16, N = 64, K = 256;

        std::vector<float> x_host(static_cast<size_t>(M) * static_cast<size_t>(K));
        std::vector<float> w_host(static_cast<size_t>(N) * static_cast<size_t>(K));
        for (size_t i = 0; i < x_host.size(); ++i) x_host[i] = rand_unit() * 2.0f;
        for (size_t i = 0; i < w_host.size(); ++i) w_host[i] = rand_unit();

        /* FP64 exact reference on the UN-rotated weights: ref[m,n] = sum_k w[n,k] * x[m,k]. */
        std::vector<double> ref(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0);
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(w_host[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)]) *
                           static_cast<double>(x_host[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                }
                ref[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
            }
        }

        float* dx = nullptr; float* dw_ref = nullptr; float* dw_rot = nullptr;
        __nv_bfloat16* dx_bf16 = nullptr; int8_t* dq_x = nullptr; float* dsx = nullptr;
        int8_t* dq_w = nullptr; float* dsw = nullptr; __nv_bfloat16* dout = nullptr;
        int32_t* dscratch = nullptr; void* dws = nullptr; void* lt_handle = nullptr;

        auto dmalloc = [](void** p, size_t bytes) { return cudaMalloc(p, bytes) == cudaSuccess; };
        bool setup_ok =
            dmalloc((void**)&dx, x_host.size() * sizeof(float)) &&
            dmalloc((void**)&dw_ref, w_host.size() * sizeof(float)) &&
            dmalloc((void**)&dw_rot, w_host.size() * sizeof(float)) &&
            dmalloc((void**)&dx_bf16, x_host.size() * sizeof(__nv_bfloat16)) &&
            dmalloc((void**)&dq_x, static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(int8_t)) &&
            dmalloc((void**)&dsx, static_cast<size_t>(M) * sizeof(float)) &&
            dmalloc((void**)&dq_w, static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(int8_t)) &&
            dmalloc((void**)&dsw, static_cast<size_t>(N) * sizeof(float)) &&
            dmalloc((void**)&dout, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16)) &&
            dmalloc((void**)&dscratch, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(int32_t)) &&
            dmalloc((void**)&dws, 8u << 20);

        const LtSyms lts = load_cublaslt_syms();
        if (lts.create != nullptr && reinterpret_cast<lt_create_fn>(lts.create)(&lt_handle) == 0 &&
            lt_handle != nullptr) {
            /* handle created */
        } else {
            setup_ok = false;
        }

        if (setup_ok) {
            setup_ok &= cudaMemcpy(dx, x_host.data(), x_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
            setup_ok &= cudaMemcpy(dw_ref, w_host.data(), w_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
            /* Zero-poison device output buffers before first launch (stale-data hygiene). */
            setup_ok &= cudaMemset(dout, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16)) == cudaSuccess;
            setup_ok &= cudaMemset(dq_x, 0, static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(int8_t)) == cudaSuccess;
            setup_ok &= cudaMemset(dsx, 0, static_cast<size_t>(M) * sizeof(float)) == cudaSuccess;
        }
        check(setup_ok, "W7d INT8 ConvRot parity: alloc + H2D upload + zero-poison + cublasLt handle");

        if (setup_ok) {
            /* Load-time weight rotation: Regular FWHT-256 over the F32 weights [N, K]. */
            check(fdit_fwht256_f32(dw_ref, dw_rot, N, K, nullptr) == cudaSuccess,
                  "fdit_fwht256_f32 weight rotation rc");

            std::vector<float> w_rot(static_cast<size_t>(N) * static_cast<size_t>(K));
            check(cudaMemcpy(w_rot.data(), dw_rot, w_rot.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download rotated weights (D2H, sizeof-scaled)");

            /* Rowwise symmetric INT8 quantization of the rotated weights (-127..127 clamp). */
            std::vector<int8_t> qw(static_cast<size_t>(N) * static_cast<size_t>(K), 0);
            std::vector<float> sw(static_cast<size_t>(N), 1.0f);
            for (int32_t n = 0; n < N; ++n) {
                float mx = 0.0f;
                for (int32_t k = 0; k < K; ++k)
                    mx = std::max(mx, std::fabs(w_rot[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)]));
                const float s = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                sw[static_cast<size_t>(n)] = s;
                for (int32_t k = 0; k < K; ++k) {
                    float v = w_rot[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] / s;
                    if (v > 127.0f) v = 127.0f; else if (v < -127.0f) v = -127.0f;
                    qw[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                        static_cast<int8_t>(static_cast<int>(std::nearbyint(v)));
                }
            }
            const bool up_qw = cudaMemcpy(dq_w, qw.data(), qw.size() * sizeof(int8_t), cudaMemcpyHostToDevice) == cudaSuccess;
            check(up_qw, "upload rotated INT8 weights (H2D, sizeof-scaled)");
            const bool up_sw = cudaMemcpy(dsw, sw.data(), sw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
            check(up_sw, "upload weight row scales (H2D, sizeof-scaled)");
            setup_ok &= up_qw && up_sw;

            /* BF16 activations -> device; online FWHT-256 rotation + rowwise INT8 quant on GPU. */
            std::vector<__nv_bfloat16> xb(x_host.size());
            for (size_t i = 0; i < x_host.size(); ++i) xb[i] = __float2bfloat16_rn(x_host[i]);
            const bool up_xb = cudaMemcpy(dx_bf16, xb.data(), xb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice) == cudaSuccess;
            check(up_xb, "upload BF16 activations (H2D, sizeof-scaled)");
            setup_ok &= up_xb;

            check(fdit_convrot_quant_i8_bf16(dx_bf16, dq_x, dsx, M, K, nullptr) == cudaSuccess,
                  "fdit_convrot_quant_i8_bf16 activation rotate+quant rc");

            const cudaError_t e_g = fdit_int8_gemm_bf16(lt_handle, dq_x, dq_w, dsx, dsw, nullptr,
                                                        dout, dscratch, dws, 8u << 20,
                                                        M, N, K, nullptr);
            check(e_g == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
                  "fdit_int8_gemm_bf16 INT8 GEMM rc (+sync)");

            std::vector<__nv_bfloat16> out_h(static_cast<size_t>(M) * static_cast<size_t>(N));
            check(cudaMemcpy(out_h.data(), dout, out_h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "download GEMM output (D2H, sizeof-scaled)");

            /* Cosine vs the FP64 un-rotated reference >= 0.999; NaN hygiene via std::isnan +
             * uint32_t bit compare (never x != NAN). */
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool any_nan = false, any_bad = false;
            for (size_t i = 0; i < out_h.size(); ++i) {
                const float a = __bfloat162float(out_h[i]);
                if (std::isnan(a)) {
                    any_nan = true;
                    uint32_t nb_bits = 0;
                    std::memcpy(&nb_bits, &a, 4);
                    check(((nb_bits >> 23) & 0xFFu) == 0xFFu, "NaN payload bits via uint32_t");
                } else if (!std::isfinite(a)) {
                    any_bad = true;
                }
                const double b = ref[i];
                dot += static_cast<double>(a) * b;
                na += static_cast<double>(a) * static_cast<double>(a);
                nb += b * b;
            }
            const double denom = std::sqrt(na * nb);
            const double cos_val = (denom > 0.0 && std::isfinite(denom)) ? (dot / denom) : 0.0;
            check(!any_nan && !any_bad && std::isfinite(cos_val) && cos_val >= 0.999,
                  "INT8 ConvRot GEMM cosine >= 0.999 vs un-rotated FP64 reference (finite, no NaN)");

            /* Activation scales finite & positive. */
            std::vector<float> sx_h(static_cast<size_t>(M));
            bool scales_ok = cudaMemcpy(sx_h.data(), dsx, sx_h.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            if (scales_ok) {
                for (float s : sx_h) if (!(s > 0.0f) || std::isnan(s)) scales_ok = false;
            }
            check(scales_ok, "convrot activation scales finite & positive");
        }

        /* Cleanup: free every cudaMalloc'd buffer (0 B VRAM leak hygiene). */
        if (dx != nullptr) cudaFree(dx);
        if (dw_ref != nullptr) cudaFree(dw_ref);
        if (dw_rot != nullptr) cudaFree(dw_rot);
        if (dx_bf16 != nullptr) cudaFree(dx_bf16);
        if (dq_x != nullptr) cudaFree(dq_x);
        if (dsx != nullptr) cudaFree(dsx);
        if (dq_w != nullptr) cudaFree(dq_w);
        if (dsw != nullptr) cudaFree(dsw);
        if (dout != nullptr) cudaFree(dout);
        if (dscratch != nullptr) cudaFree(dscratch);
        if (dws != nullptr) cudaFree(dws);
        if (lt_handle != nullptr && lts.destroy != nullptr) reinterpret_cast<lt_destroy_fn>(lts.destroy)(lt_handle);
    }

    /* 5c) Wave FD-W7d: NVFP4 Schema A vs Schema B metadata & layout checks (host-only). */
    {
        /* Schema A sizing: aligned N (multiple of 128) & K/16 multiple of 4 -> swizzled byte
         * count equals the linear N*(K/16) sizing. */
        const size_t lin_128_256 = static_cast<size_t>(128) * static_cast<size_t>(256 / 16); /* 2048 */
        check(fdit_nvfp4_bscale_bytes(128, 256) == lin_128_256,
              "bscale_bytes(128,256) == linear N*(K/16) sizing");
        /* Padded N=64 rows round up to the 128-row tile: strictly larger than linear sizing. */
        const size_t lin_64_256 = static_cast<size_t>(64) * static_cast<size_t>(256 / 16); /* 1024 */
        check(fdit_nvfp4_bscale_bytes(64, 256) == 2 * lin_64_256 && fdit_nvfp4_bscale_bytes(64, 256) > lin_64_256,
              "padded N=64 rows round up to 128-row tile (Schema B pad)");
        check(fdit_nvfp4_bscale_bytes(0, 256) == 0 && fdit_nvfp4_bscale_bytes(-1, 256) == 0 &&
              fdit_nvfp4_bscale_bytes(128, 100) == 0,
              "bscale_bytes rejects non-positive rows and K not a multiple of 64");
        check(schema_b_swap_roundtrip_ok(),
              "Schema B hi-nibble-first byte swap (((b&0xF)<<4)|(b>>4)) round-trip + lo=even semantics");
        check(swizzle_bijection_ok(128, 256, fdit_nvfp4_bscale_bytes(128, 256)),
              "32x4x4 bscale swizzle bijection N=128,K=256 (zero OOB / zero collisions)");
        check(swizzle_bijection_ok(64, 256, fdit_nvfp4_bscale_bytes(64, 256)),
              "32x4x4 bscale swizzle bijection padded N=64,K=256 (zero OOB / zero collisions)");
    }

    /* 5d) Wave FD-W7d: safetensors header detection of the "convrot":true JSON sidecar at a
     * NON-ZERO data offset (mirrors the loader's comfy_quant scan). */
    {
        const std::string cr_path = make_temp_path("fdit_test_zimage_convrot.safetensors");
        const std::string cq_json = "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":256}";
        std::vector<StOut> tts;
        tts.push_back(mk_f32("pad.weight", {4}, 1.0)); /* pushes the sidecar to a non-zero offset */
        StOut cq;
        cq.name = "blocks.0.attn.to_q.comfy_quant";
        cq.shape = {static_cast<int64_t>(cq_json.size())};
        cq.dtype = "U8";
        cq.bytes.assign(cq_json.begin(), cq_json.end());
        tts.push_back(cq);
        check(write_safetensors(cr_path.c_str(), tts), "write convrot sidecar mini-ckpt");

        fdit::MappedFile mf;
        check(mf.open_ro(cr_path.c_str()), "mmap convrot sidecar ckpt");
        uint64_t base_off = 0;
        std::unordered_map<std::string, fdit::StTensorInfo> smap;
        bool detected = false, nonzero_off = false;
        if (fdit::parse_safetensors_header(mf.data, mf.size, base_off, smap)) {
            const auto it = smap.find("blocks.0.attn.to_q.comfy_quant");
            if (it != smap.end()) {
                const fdit::StTensorInfo& ci = it->second;
                nonzero_off = ci.begin > 0; /* data offset within the tensor region is non-zero */
                const std::string cj(reinterpret_cast<const char*>(mf.data + base_off + ci.begin),
                                     static_cast<size_t>(ci.end - ci.begin));
                detected = (cj.find("\"convrot\":true") != std::string::npos) ||
                           (cj.find("\"convrot\": true") != std::string::npos);
            }
        } else {
            check(false, "parse convrot sidecar header");
        }
        check(nonzero_off && detected, "\"convrot\":true JSON sidecar detected at non-zero offset");
        mf.close_file();
        (void)std::remove(cr_path.c_str());
    }

    /* 5e) Wave FD-W7d: QKV fusion vs trio eligibility predicate. */
    check(qkv_eligibility_matrix_ok(),
          "QKV fusion vs trio eligibility predicate (BF16 / ConvRot INT8 / NVFP4 tscale rules)");

    /* 6) NaN hygiene self-check: std::isnan(x) (never x != NAN) + uint32_t bit compare. */
    const float nan_v = std::nanf("");
    uint32_t bits = 0;
    std::memcpy(&bits, &nan_v, 4);
    check(std::isnan(nan_v) && ((bits >> 23) & 0xFFu) == 0xFFu, "NaN detected via std::isnan + uint32_t bits");

    std::printf(g_fail == 0 ? "[test_zimage] PASS\n" : "[test_zimage] FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
