/*
 * Ferrite-DiT Phase S5 — Native SeedVR2 (3B / 7B / 7B-sharp) Verification & Benchmark Suite
 * Apache-2.0. Zero external image dependencies (binary P6 PPM + raw FP32 .bin).
 */

#include "fdit_seedvr2.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct ErrMetrics {
    double cos_sim;
    double rel_l2;
    double max_abs;
    double mean_abs;
    size_t nan_count;
    size_t diff_bits;
};

static ErrMetrics compute_metrics(const float* got, const float* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, sum_abs = 0.0, max_abs = 0.0;
    size_t nans = 0, dbits = 0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++nans;
            continue;
        }
        uint32_t ug = 0, ur = 0;
        std::memcpy(&ug, &g, 4);
        std::memcpy(&ur, &r, 4);
        if (ug != ur) ++dbits;
        const double dg = static_cast<double>(g);
        const double dr = static_cast<double>(r);
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
        const double d = dg - dr;
        diff2 += d * d;
        const double ad = std::fabs(d);
        sum_abs += ad;
        if (ad > max_abs) max_abs = ad;
    }
    ErrMetrics m{};
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    m.max_abs = max_abs;
    m.mean_abs = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    m.nan_count = nans;
    m.diff_bits = dbits;
    return m;
}

static bool read_f32_bin(const std::string& path, std::vector<float>& out, size_t expected_elems) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[ERR] failed to open %s\n", path.c_str());
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz < 0 || static_cast<size_t>(sz) != expected_elems * sizeof(float)) {
        std::fprintf(stderr, "[ERR] %s size mismatch: got %lld B, expected %zu B\n",
                     path.c_str(), static_cast<long long>(sz), expected_elems * sizeof(float));
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(expected_elems);
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        std::fprintf(stderr, "[ERR] failed to read %s\n", path.c_str());
        return false;
    }
    return true;
}

static bool read_ppm_p6(const std::string& path, int32_t& w, int32_t& h, std::vector<uint8_t>& rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[ERR] cannot open PPM: %s\n", path.c_str());
        return false;
    }
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        char c = 0;
        while (f.get(c)) {
            if (c == '#') {
                while (f.get(c) && c != '\n') {}
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            tok.push_back(c);
            break;
        }
        if (tok.empty()) return false;
        while (f.get(c)) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') break;
            tok.push_back(c);
        }
        return true;
    };
    std::string magic, sw, sh, smax;
    if (!next_tok(magic) || magic != "P6" || !next_tok(sw) || !next_tok(sh) || !next_tok(smax)) {
        std::fprintf(stderr, "[ERR] invalid P6 PPM header in %s\n", path.c_str());
        return false;
    }
    w = std::atoi(sw.c_str());
    h = std::atoi(sh.c_str());
    const int maxv = std::atoi(smax.c_str());
    if (w <= 0 || h <= 0 || maxv != 255) {
        std::fprintf(stderr, "[ERR] unsupported PPM dims/maxv: %dx%d max=%d\n", w, h, maxv);
        return false;
    }
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    rgb.resize(nbytes);
    if (!f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(nbytes))) {
        std::fprintf(stderr, "[ERR] short PPM read in %s\n", path.c_str());
        return false;
    }
    return true;
}

static bool write_ppm_p6(const std::string& path, int32_t w, int32_t h, const uint8_t* rgb) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[ERR] cannot write PPM: %s\n", path.c_str());
        return false;
    }
    char hdr[64];
    const int n = std::snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", w, h);
    f.write(hdr, n);
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    f.write(reinterpret_cast<const char*>(rgb), static_cast<std::streamsize>(nbytes));
    return static_cast<bool>(f);
}

static size_t query_used_vram() {
    size_t free_b = 0, total_b = 0;
    cudaDeviceSynchronize();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

static double to_mib(size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

static void fill_deterministic_f32(std::vector<float>& v, uint64_t seed, float scale) {
    uint64_t s = seed;
    auto next_u64 = [&]() -> uint64_t {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < v.size(); ++i) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u * 2.0 - 1.0) * scale);
    }
}

static void fill_synthetic_rgb8(std::vector<uint8_t>& rgb, int32_t w, int32_t h) {
    rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        const float fy = static_cast<float>(y) / static_cast<float>(std::max(1, h - 1));
        for (int32_t x = 0; x < w; ++x) {
            const float fx = static_cast<float>(x) / static_cast<float>(std::max(1, w - 1));
            const float ring = 0.5f + 0.5f * std::sin(fx * 25.0f + fy * 17.0f);
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            rgb[idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, (0.2f + 0.6f * fx + 0.2f * ring) * 255.0f)));
            rgb[idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, (0.15f + 0.55f * fy + 0.25f * (1.0f - ring)) * 255.0f)));
            rgb[idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, (0.3f + 0.4f * (1.0f - fx * fy) + 0.2f * ring) * 255.0f)));
        }
    }
}

struct StreamCollectCtx {
    int32_t height;
    int32_t width;
    int32_t expected_y;
    std::vector<float> nchw;
};

static int32_t collect_rows_cb(int32_t y_start, int32_t num_rows, int32_t width,
                               const float* row_f32_hwc, void* user_ctx) {
    auto* ctx = static_cast<StreamCollectCtx*>(user_ctx);
    if (y_start != ctx->expected_y || width != ctx->width || y_start + num_rows > ctx->height) {
        return FDIT_SVR2_ERR_ARG;
    }
    const size_t hw = static_cast<size_t>(ctx->height) * static_cast<size_t>(ctx->width);
    for (int32_t r = 0; r < num_rows; ++r) {
        const size_t dst_row = static_cast<size_t>(y_start + r) * static_cast<size_t>(width);
        const float* src_row = row_f32_hwc + static_cast<size_t>(r) * static_cast<size_t>(width) * 3u;
        for (int32_t x = 0; x < width; ++x) {
            ctx->nchw[0 * hw + dst_row + static_cast<size_t>(x)] = src_row[static_cast<size_t>(x) * 3u + 0];
            ctx->nchw[1 * hw + dst_row + static_cast<size_t>(x)] = src_row[static_cast<size_t>(x) * 3u + 1];
            ctx->nchw[2 * hw + dst_row + static_cast<size_t>(x)] = src_row[static_cast<size_t>(x) * 3u + 2];
        }
    }
    ctx->expected_y += num_rows;
    return FDIT_SVR2_OK;
}

static int parse_mode(const char* s) {
    if (std::strcmp(s, "auto") == 0) return FDIT_SVR2_MODE_AUTO;
    if (std::strcmp(s, "resident") == 0) return FDIT_SVR2_MODE_RESIDENT;
    if (std::strcmp(s, "stream") == 0) return FDIT_SVR2_MODE_STREAM;
    if (std::strcmp(s, "hybrid") == 0) return FDIT_SVR2_MODE_HYBRID;
    return -1;
}

static int parse_color(const char* s) {
    if (std::strcmp(s, "none") == 0) return FDIT_SVR2_COLOR_NONE;
    if (std::strcmp(s, "wavelet") == 0) return FDIT_SVR2_COLOR_WAVELET;
    if (std::strcmp(s, "adain") == 0) return FDIT_SVR2_COLOR_ADAIN;
    if (std::strcmp(s, "lab") == 0) return FDIT_SVR2_COLOR_LAB;
    return -1;
}

static const char* arch_name(int32_t a) {
    switch (a) {
        case FDIT_SVR2_ARCH_3B: return "3B";
        case FDIT_SVR2_ARCH_7B: return "7B";
        case FDIT_SVR2_ARCH_7B_SHARED: return "7B-shared";
        default: return "unknown";
    }
}

/* ---- Mode 1: Unit + Invariance + Leak ---- */
static int run_unit(const char* dit_path, const char* vae_path) {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (cond) {
            std::printf("  [PASS] %s\n", msg);
        } else {
            std::printf("  [FAIL] %s\n", msg);
            ++fails;
        }
    };

    std::printf("=== Unit & Validation Checks ===\n");
    FditSeedVr2Vae* vae = nullptr;
    check(fdit_seedvr2_vae_create(nullptr, FDIT_SVR2_VAE_LOAD_BOTH, &vae) == FDIT_SVR2_ERR_ARG,
          "vae_create rejects null path");
    check(fdit_seedvr2_vae_create("x", 0, &vae) == FDIT_SVR2_ERR_ARG,
          "vae_create rejects flags=0");
    check(fdit_seedvr2_vae_encode_f32(nullptr, nullptr, 64, 64, 512, 64, nullptr, nullptr, nullptr) == FDIT_SVR2_ERR_ARG,
          "vae_encode rejects null handle");

    FditSeedVr2Dit* dit = nullptr;
    check(fdit_seedvr2_dit_create(nullptr, nullptr, &dit) == FDIT_SVR2_ERR_ARG,
          "dit_create rejects null path");
    check(fdit_seedvr2_dit_forward_f32(nullptr, nullptr, nullptr, 32, 32, 1000.0f, nullptr, 0, nullptr, nullptr) == FDIT_SVR2_ERR_ARG,
          "dit_forward rejects null handle");

    std::vector<float> dummy(3u * 16u * 16u, 0.0f);
    check(fdit_seedvr2_color_fix_f32(dummy.data(), dummy.data(), 16, 16, 99, 0.8f, dummy.data(), nullptr) == FDIT_SVR2_ERR_ARG,
          "color_fix rejects unknown method");
    check(fdit_seedvr2_color_fix_f32(nullptr, dummy.data(), 16, 16, FDIT_SVR2_COLOR_LAB, 0.8f, dummy.data(), nullptr) == FDIT_SVR2_ERR_ARG,
          "color_fix rejects null content");

    /* Warm up CUDA context so leak checks compare steady-state free VRAM. */
    void* warm = nullptr;
    cudaMalloc(&warm, 1024);
    cudaFree(warm);
    cudaDeviceSynchronize();

    /* color_fix in-place aliasing & leak check */
    {
        const int32_t H = 128, W = 96;
        std::vector<float> content(3u * H * W), style(3u * H * W), out_oop(3u * H * W), out_ip(3u * H * W);
        fill_deterministic_f32(content, 101, 0.9f);
        fill_deterministic_f32(style, 202, 0.9f);
        const int methods[3] = {FDIT_SVR2_COLOR_WAVELET, FDIT_SVR2_COLOR_ADAIN, FDIT_SVR2_COLOR_LAB};
        const char* names[3] = {"wavelet", "adain", "lab"};
        for (int mi = 0; mi < 3; ++mi) {
            /* Warm-up */
            fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, methods[mi], 0.8f, out_oop.data(), nullptr);
            int64_t leaks[3] = {0, 0, 0};
            for (int it = 0; it < 3; ++it) {
                const size_t b0 = query_used_vram();
                out_ip = content;
                const int rc = fdit_seedvr2_color_fix_f32(out_ip.data(), style.data(), H, W, methods[mi], 0.8f, out_ip.data(), nullptr);
                const size_t b1 = query_used_vram();
                leaks[it] = static_cast<int64_t>(b1) - static_cast<int64_t>(b0);
                if (rc != FDIT_SVR2_OK) ++fails;
            }
            const bool exact = (std::memcmp(out_oop.data(), out_ip.data(), out_oop.size() * 4u) == 0);
            const bool no_leak = (leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0);
            std::printf("  [%s] color_fix(%s) in-place bit-exact=%d leaks=[%lld,%lld,%lld] B\n",
                        (exact && no_leak) ? "PASS" : "FAIL", names[mi], exact ? 1 : 0,
                        static_cast<long long>(leaks[0]), static_cast<long long>(leaks[1]), static_cast<long long>(leaks[2]));
            if (!exact || !no_leak) ++fails;
        }
    }

    if (vae_path != nullptr && vae_path[0] != '\0') {
        std::printf("=== VAE Determinism, Stream Parity & VRAM Leak ===\n");
        std::vector<float> img(3u * 128u * 128u), lat1(16u * 16u * 16u), lat2(16u * 16u * 16u);
        fill_deterministic_f32(img, 303, 0.85f);
        std::vector<float> dec1(3u * 128u * 128u), dec2(3u * 128u * 128u);

        /* Warm-up once (initializes cublasLt global context). */
        {
            FditSeedVr2Vae* vw = nullptr;
            check(fdit_seedvr2_vae_create(vae_path, FDIT_SVR2_VAE_LOAD_BOTH, &vw) == FDIT_SVR2_OK, "vae warm-up load");
            if (vw) {
                /* Reject non-multiple-of-8 dim */
                check(fdit_seedvr2_vae_encode_f32(vw, img.data(), 126, 128, 512, 64, lat1.data(), nullptr, nullptr) == FDIT_SVR2_ERR_ARG,
                      "vae_encode rejects non-mult-8 height");
                fdit_seedvr2_vae_encode_f32(vw, img.data(), 128, 128, 512, 64, lat1.data(), nullptr, nullptr);
                fdit_seedvr2_vae_encode_f32(vw, img.data(), 128, 128, 512, 64, lat2.data(), nullptr, nullptr);
                check(std::memcmp(lat1.data(), lat2.data(), lat1.size() * 4u) == 0, "vae_encode 2x repeat bit-exact");

                fdit_seedvr2_vae_decode_f32(vw, lat1.data(), 16, 16, 12, 4, dec1.data(), nullptr, nullptr);
                fdit_seedvr2_vae_decode_f32(vw, lat1.data(), 16, 16, 12, 4, dec2.data(), nullptr, nullptr);
                check(std::memcmp(dec1.data(), dec2.data(), dec1.size() * 4u) == 0, "vae_decode tiled 2x repeat bit-exact");

                StreamCollectCtx sctx{128, 128, 0, std::vector<float>(3u * 128u * 128u)};
                const int rc = fdit_seedvr2_vae_decode_stream(vw, lat1.data(), 16, 16, 12, 4, collect_rows_cb, &sctx, nullptr);
                check(rc == FDIT_SVR2_OK && sctx.expected_y == 128 &&
                      std::memcmp(dec1.data(), sctx.nchw.data(), dec1.size() * 4u) == 0,
                      "vae_decode_f32 == vae_decode_stream bit-exact (0 diff)");
                fdit_seedvr2_vae_destroy(vw);
            }
        }

        int64_t leaks[3] = {0, 0, 0};
        for (int it = 0; it < 3; ++it) {
            const size_t b0 = query_used_vram();
            FditSeedVr2Vae* vl = nullptr;
            const int rc0 = fdit_seedvr2_vae_create(vae_path, FDIT_SVR2_VAE_LOAD_BOTH, &vl);
            const int rc1 = (rc0 == 0) ? fdit_seedvr2_vae_encode_f32(vl, img.data(), 128, 128, 512, 64, lat1.data(), nullptr, nullptr) : rc0;
            const int rc2 = (rc1 == 0) ? fdit_seedvr2_vae_decode_f32(vl, lat1.data(), 16, 16, 64, 8, dec1.data(), nullptr, nullptr) : rc1;
            fdit_seedvr2_vae_destroy(vl);
            const size_t b1 = query_used_vram();
            leaks[it] = static_cast<int64_t>(b1) - static_cast<int64_t>(b0);
            if (rc2 != FDIT_SVR2_OK) ++fails;
        }
        const bool ok_leak = (leaks[0] == 0 && leaks[1] == 0 && leaks[2] == 0);
        std::printf("  [%s] VAE create/enc/dec/destroy VRAM leaks=[%lld,%lld,%lld] B\n",
                    ok_leak ? "PASS" : "FAIL",
                    static_cast<long long>(leaks[0]), static_cast<long long>(leaks[1]), static_cast<long long>(leaks[2]));
        if (!ok_leak) ++fails;
    }

    if (dit_path != nullptr && dit_path[0] != '\0') {
        std::printf("=== NaDiT resident == stream == hybrid Bit-Exact, 2x Repeat & VRAM Leak ===\n");
        const int32_t lh = 32, lw = 32;
        const size_t n = 16u * lh * lw;
        std::vector<float> xt(n), zc(n), v_res1(n), v_res2(n), v_str(n), v_hyb(n);
        fill_deterministic_f32(xt, 404, 1.0f);
        fill_deterministic_f32(zc, 505, 0.7f);

        /* Resident + 2x repeat + odd-dim check */
        {
            FditSeedVr2DitConfig cfg{};
            fdit_seedvr2_dit_default_config(&cfg);
            cfg.residency_mode = FDIT_SVR2_MODE_RESIDENT;
            cfg.attn_mode = FDIT_SVR2_ATTN_FA2;
            FditSeedVr2Dit* d = nullptr;
            check(fdit_seedvr2_dit_create(dit_path, &cfg, &d) == FDIT_SVR2_OK, "dit resident create");
            if (d) {
                check(fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), 31, 32, 1000.0f, nullptr, 0, v_res1.data(), nullptr) == FDIT_SVR2_ERR_ARG,
                      "dit_forward rejects odd lat_h");
                check(fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_res1.data(), nullptr) == FDIT_SVR2_OK,
                      "dit resident fwd #1");
                check(fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_res2.data(), nullptr) == FDIT_SVR2_OK,
                      "dit resident fwd #2");
                const ErrMetrics mr = compute_metrics(v_res2.data(), v_res1.data(), n);
                std::printf("  [%s] dit 2x repeat diff_elems=%zu max_abs=%.3e nans=%zu\n",
                            (mr.diff_bits == 0 && mr.nan_count == 0) ? "PASS" : "FAIL",
                            mr.diff_bits, mr.max_abs, mr.nan_count);
                if (mr.diff_bits != 0 || mr.nan_count != 0) ++fails;
                fdit_seedvr2_dit_destroy(d);
            }
        }

        /* Stream mode */
        {
            FditSeedVr2DitConfig cfg{};
            fdit_seedvr2_dit_default_config(&cfg);
            cfg.residency_mode = FDIT_SVR2_MODE_STREAM;
            cfg.attn_mode = FDIT_SVR2_ATTN_FA2;
            FditSeedVr2Dit* d = nullptr;
            check(fdit_seedvr2_dit_create(dit_path, &cfg, &d) == FDIT_SVR2_OK, "dit stream create");
            if (d) {
                FditSeedVr2DitStats st{};
                check(fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_str.data(), nullptr) == FDIT_SVR2_OK,
                      "dit stream fwd");
                fdit_seedvr2_dit_get_stats(d, &st);
                const ErrMetrics ms = compute_metrics(v_str.data(), v_res1.data(), n);
                std::printf("  [%s] resident == stream diff_elems=%zu cos=%.8f max_abs=%.3e (res=%d str=%d vram=%.1f MiB pinned=%.1f MiB)\n",
                            (ms.diff_bits == 0 && ms.nan_count == 0) ? "PASS" : "FAIL",
                            ms.diff_bits, ms.cos_sim, ms.max_abs, st.resident_blocks, st.streamed_blocks,
                            to_mib(st.weights_vram_bytes + st.streamer_vram_bytes + st.scratch_vram_bytes),
                            to_mib(st.pinned_host_bytes));
                if (ms.diff_bits != 0 || ms.nan_count != 0) ++fails;
                fdit_seedvr2_dit_destroy(d);
            }
        }

        /* Hybrid mode (8 resident blocks) */
        {
            FditSeedVr2DitConfig cfg{};
            fdit_seedvr2_dit_default_config(&cfg);
            cfg.residency_mode = FDIT_SVR2_MODE_HYBRID;
            cfg.hybrid_resident_blocks = 8;
            cfg.attn_mode = FDIT_SVR2_ATTN_FA2;
            FditSeedVr2Dit* d = nullptr;
            check(fdit_seedvr2_dit_create(dit_path, &cfg, &d) == FDIT_SVR2_OK, "dit hybrid(8) create");
            if (d) {
                check(fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_hyb.data(), nullptr) == FDIT_SVR2_OK,
                      "dit hybrid(8) fwd");
                const ErrMetrics mh = compute_metrics(v_hyb.data(), v_res1.data(), n);
                std::printf("  [%s] resident == hybrid(8) diff_elems=%zu max_abs=%.3e\n",
                            (mh.diff_bits == 0 && mh.nan_count == 0) ? "PASS" : "FAIL",
                            mh.diff_bits, mh.max_abs);
                if (mh.diff_bits != 0 || mh.nan_count != 0) ++fails;
                fdit_seedvr2_dit_destroy(d);
            }
        }

        /* 3-iteration VRAM leak check (resident + stream) */
        int64_t leaks_res[3] = {0, 0, 0};
        int64_t leaks_str[3] = {0, 0, 0};
        for (int it = 0; it < 3; ++it) {
            FditSeedVr2DitConfig cfg{};
            fdit_seedvr2_dit_default_config(&cfg);
            cfg.residency_mode = FDIT_SVR2_MODE_RESIDENT;
            const size_t b0 = query_used_vram();
            FditSeedVr2Dit* d = nullptr;
            const int rc0 = fdit_seedvr2_dit_create(dit_path, &cfg, &d);
            const int rc1 = (rc0 == 0) ? fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_res2.data(), nullptr) : rc0;
            fdit_seedvr2_dit_destroy(d);
            leaks_res[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(b0);
            if (rc1 != FDIT_SVR2_OK) ++fails;

            cfg.residency_mode = FDIT_SVR2_MODE_STREAM;
            const size_t s0 = query_used_vram();
            d = nullptr;
            const int rc2 = fdit_seedvr2_dit_create(dit_path, &cfg, &d);
            const int rc3 = (rc2 == 0) ? fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, v_str.data(), nullptr) : rc2;
            fdit_seedvr2_dit_destroy(d);
            leaks_str[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(s0);
            if (rc3 != FDIT_SVR2_OK) ++fails;
        }
        const bool ok_lr = (leaks_res[0] == 0 && leaks_res[1] == 0 && leaks_res[2] == 0);
        const bool ok_ls = (leaks_str[0] == 0 && leaks_str[1] == 0 && leaks_str[2] == 0);
        std::printf("  [%s] NaDiT resident VRAM leaks=[%lld,%lld,%lld] B\n", ok_lr ? "PASS" : "FAIL",
                    static_cast<long long>(leaks_res[0]), static_cast<long long>(leaks_res[1]), static_cast<long long>(leaks_res[2]));
        std::printf("  [%s] NaDiT stream   VRAM leaks=[%lld,%lld,%lld] B\n", ok_ls ? "PASS" : "FAIL",
                    static_cast<long long>(leaks_str[0]), static_cast<long long>(leaks_str[1]), static_cast<long long>(leaks_str[2]));
        if (!ok_lr || !ok_ls) ++fails;
    }

    std::printf("UNIT RESULT: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}

/* ---- Mode 2: Real PyTorch VAE parity ---- */
static int run_verify_vae(const char* vae_path, const char* ref_dir) {
    const std::string dir(ref_dir);
    std::vector<float> img256, enc256_ref, dec256_ref;
    std::vector<float> img576, enc576_ref;
    std::vector<float> lat48, dec48_ref;
    if (!read_f32_bin(dir + "/vae_img_256.bin", img256, 3u * 256u * 256u) ||
        !read_f32_bin(dir + "/vae_enc_mean_256.bin", enc256_ref, 16u * 32u * 32u) ||
        !read_f32_bin(dir + "/vae_dec_256.bin", dec256_ref, 3u * 256u * 256u) ||
        !read_f32_bin(dir + "/vae_img_576.bin", img576, 3u * 576u * 576u) ||
        !read_f32_bin(dir + "/vae_enc_mean_576_tiled.bin", enc576_ref, 16u * 72u * 72u) ||
        !read_f32_bin(dir + "/vae_lat_48.bin", lat48, 16u * 48u * 48u) ||
        !read_f32_bin(dir + "/vae_dec_48_tiled.bin", dec48_ref, 3u * 384u * 384u)) {
        return 2;
    }

    FditSeedVr2Vae* vae = nullptr;
    if (fdit_seedvr2_vae_create(vae_path, FDIT_SVR2_VAE_LOAD_BOTH, &vae) != FDIT_SVR2_OK) {
        std::fprintf(stderr, "[ERR] vae_create failed\n");
        return 2;
    }
    FditSeedVr2VaeStats st{};
    fdit_seedvr2_vae_get_stats(vae, &st);
    std::printf("VAE loaded in %.1f ms (enc_w=%.1f MiB, dec_w=%.1f MiB)\n",
                st.load_ms, to_mib(st.enc_weights_vram_bytes), to_mib(st.dec_weights_vram_bytes));

    int fails = 0;
    auto report = [&](const char* label, const ErrMetrics& m, double ms, double min_cos) {
        const bool ok = (m.nan_count == 0 && m.cos_sim >= min_cos);
        std::printf("  [%s] %-26s cos=%.6f rel_l2=%.5f max_abs=%.5f mean_abs=%.5f nans=%zu time=%.2f ms\n",
                    ok ? "PASS" : "FAIL", label, m.cos_sim, m.rel_l2, m.max_abs, m.mean_abs, m.nan_count, ms);
        if (!ok) ++fails;
    };

    std::vector<float> enc256(16u * 32u * 32u);
    if (fdit_seedvr2_vae_encode_f32(vae, img256.data(), 256, 256, 512, 64, enc256.data(), nullptr, nullptr) != FDIT_SVR2_OK) return 3;
    fdit_seedvr2_vae_get_stats(vae, &st);
    report("enc 256x256 (untiled)", compute_metrics(enc256.data(), enc256_ref.data(), enc256.size()), st.last_encode_ms, 0.9995);

    std::vector<float> dec256(3u * 256u * 256u);
    if (fdit_seedvr2_vae_decode_f32(vae, enc256_ref.data(), 32, 32, 64, 8, dec256.data(), nullptr, nullptr) != FDIT_SVR2_OK) return 3;
    fdit_seedvr2_vae_get_stats(vae, &st);
    report("dec 256x256 (untiled)", compute_metrics(dec256.data(), dec256_ref.data(), dec256.size()), st.last_decode_ms, 0.9995);

    std::vector<float> enc576(16u * 72u * 72u);
    if (fdit_seedvr2_vae_encode_f32(vae, img576.data(), 576, 576, 512, 64, enc576.data(), nullptr, nullptr) != FDIT_SVR2_OK) return 3;
    fdit_seedvr2_vae_get_stats(vae, &st);
    report("enc 576x576 (tiled 512/64)", compute_metrics(enc576.data(), enc576_ref.data(), enc576.size()), st.last_encode_ms, 0.9995);

    std::vector<float> dec48(3u * 384u * 384u);
    if (fdit_seedvr2_vae_decode_f32(vae, lat48.data(), 48, 48, 32, 8, dec48.data(), nullptr, nullptr) != FDIT_SVR2_OK) return 3;
    fdit_seedvr2_vae_get_stats(vae, &st);
    report("dec 384x384 (tiled 32/8)", compute_metrics(dec48.data(), dec48_ref.data(), dec48.size()), st.last_decode_ms, 0.9995);

    StreamCollectCtx sctx{384, 384, 0, std::vector<float>(3u * 384u * 384u)};
    if (fdit_seedvr2_vae_decode_stream(vae, lat48.data(), 48, 48, 32, 8, collect_rows_cb, &sctx, nullptr) != FDIT_SVR2_OK) return 3;
    const ErrMetrics ms = compute_metrics(sctx.nchw.data(), dec48.data(), dec48.size());
    std::printf("  [%s] dec_stream == dec_f32      diff_elems=%zu max_abs=%.3e\n",
                ms.diff_bits == 0 ? "PASS" : "FAIL", ms.diff_bits, ms.max_abs);
    if (ms.diff_bits != 0) ++fails;

    std::printf("VAE peak scratch VRAM: %.1f MiB\n", to_mib(st.peak_scratch_vram_bytes));
    fdit_seedvr2_vae_destroy(vae);
    std::printf("VAE PARITY RESULT: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

/* ---- Mode 3: Real PyTorch NaDiT parity ---- */
static int run_verify_dit(const char* dit_path, const char* ref_dir,
                          int32_t mode, int32_t hybrid_k, int32_t attn_mode,
                          bool check_bitexact) {
    const std::string dir(ref_dir);
    int32_t lh = 0, lw = 0;
    float timestep = 1000.0f;
    {
        std::ifstream mf(dir + "/meta.txt");
        if (!mf || !(mf >> lh >> lw >> timestep)) {
            std::fprintf(stderr, "[ERR] failed to read %s/meta.txt\n", ref_dir);
            return 2;
        }
    }
    const size_t n = 16u * static_cast<size_t>(lh) * static_cast<size_t>(lw);
    std::vector<float> xt, zc, vref;
    if (!read_f32_bin(dir + "/x_t.bin", xt, n) ||
        !read_f32_bin(dir + "/z_cond.bin", zc, n) ||
        !read_f32_bin(dir + "/vel_ref.bin", vref, n)) {
        return 2;
    }

    FditSeedVr2DitConfig cfg{};
    fdit_seedvr2_dit_default_config(&cfg);
    cfg.residency_mode = mode;
    cfg.hybrid_resident_blocks = hybrid_k;
    cfg.attn_mode = attn_mode;

    FditSeedVr2Dit* dit = nullptr;
    if (fdit_seedvr2_dit_create(dit_path, &cfg, &dit) != FDIT_SVR2_OK) {
        std::fprintf(stderr, "[ERR] dit_create failed\n");
        return 2;
    }
    std::vector<float> vgot(n);
    if (fdit_seedvr2_dit_forward_f32(dit, xt.data(), zc.data(), lh, lw, timestep, nullptr, 0, vgot.data(), nullptr) != FDIT_SVR2_OK) {
        std::fprintf(stderr, "[ERR] dit_forward failed\n");
        fdit_seedvr2_dit_destroy(dit);
        return 3;
    }
    FditSeedVr2DitStats st{};
    fdit_seedvr2_dit_get_stats(dit, &st);
    const ErrMetrics m = compute_metrics(vgot.data(), vref.data(), n);
    int fails = (m.nan_count == 0 && m.cos_sim >= 0.999) ? 0 : 1;
    std::printf("[%s] NaDiT(%s) lat=%dx%d t=%.1f attn=%s mode=%d(res=%d,str=%d) "
                "win=(%d,%d) cos=%.6f rel_l2=%.5f max_abs=%.5f mean_abs=%.5f nans=%zu "
                "load=%.1f ms fwd=%.2f ms vram(w=%.1f+st=%.1f+sc=%.1f MiB, pin=%.1f MiB)\n",
                fails == 0 ? "PASS" : "FAIL",
                arch_name(st.arch), lh, lw, timestep,
                attn_mode == FDIT_SVR2_ATTN_SAGE_INT8 ? "SAGE2" : "FA2",
                mode, st.resident_blocks, st.streamed_blocks,
                st.last_num_windows_even, st.last_num_windows_odd,
                m.cos_sim, m.rel_l2, m.max_abs, m.mean_abs, m.nan_count,
                st.load_ms, st.last_forward_ms,
                to_mib(st.weights_vram_bytes), to_mib(st.streamer_vram_bytes),
                to_mib(st.scratch_vram_bytes), to_mib(st.pinned_host_bytes));

    if (check_bitexact) {
        std::vector<float> vgot2(n);
        if (fdit_seedvr2_dit_forward_f32(dit, xt.data(), zc.data(), lh, lw, timestep, nullptr, 0, vgot2.data(), nullptr) != FDIT_SVR2_OK) {
            fdit_seedvr2_dit_destroy(dit);
            return 3;
        }
        FditSeedVr2DitStats stw{};
        fdit_seedvr2_dit_get_stats(dit, &stw);
        const ErrMetrics mr = compute_metrics(vgot2.data(), vgot.data(), n);
        const bool ok2 = (mr.diff_bits == 0);
        std::printf("  [%s] 2x repeat diff_elems=%zu (warm fwd=%.2f ms)\n",
                    ok2 ? "PASS" : "FAIL", mr.diff_bits, stw.last_forward_ms);
        if (!ok2) ++fails;
        fdit_seedvr2_dit_destroy(dit);
        dit = nullptr;

        cfg.residency_mode = (mode == FDIT_SVR2_MODE_STREAM) ? FDIT_SVR2_MODE_RESIDENT : FDIT_SVR2_MODE_STREAM;
        FditSeedVr2Dit* dit2 = nullptr;
        if (fdit_seedvr2_dit_create(dit_path, &cfg, &dit2) != FDIT_SVR2_OK) return 3;
        if (fdit_seedvr2_dit_forward_f32(dit2, xt.data(), zc.data(), lh, lw, timestep, nullptr, 0, vgot2.data(), nullptr) != FDIT_SVR2_OK) {
            fdit_seedvr2_dit_destroy(dit2);
            return 3;
        }
        FditSeedVr2DitStats st2{};
        fdit_seedvr2_dit_get_stats(dit2, &st2);
        const ErrMetrics ms = compute_metrics(vgot2.data(), vgot.data(), n);
        const bool oks = (ms.diff_bits == 0);
        std::printf("  [%s] resident == stream diff_elems=%zu max_abs=%.3e (alt fwd=%.2f ms, vram=%.1f MiB)\n",
                    oks ? "PASS" : "FAIL", ms.diff_bits, ms.max_abs, st2.last_forward_ms,
                    to_mib(st2.weights_vram_bytes + st2.streamer_vram_bytes + st2.scratch_vram_bytes));
        if (!oks) ++fails;
        fdit_seedvr2_dit_destroy(dit2);
    } else {
        fdit_seedvr2_dit_destroy(dit);
    }

    return fails == 0 ? 0 : 1;
}

/* ---- Mode 4: Real PyTorch color_fix parity ---- */
static int run_verify_color(const char* ref_dir) {
    const std::string dir(ref_dir);
    int32_t H = 0, W = 0;
    float lab_w = 0.8f;
    {
        std::ifstream mf(dir + "/meta.txt");
        if (!mf || !(mf >> H >> W >> lab_w)) {
            std::fprintf(stderr, "[ERR] failed to read %s/meta.txt\n", ref_dir);
            return 2;
        }
    }
    const size_t n = 3u * static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<float> content, style, r_wav, r_ada, r_lab;
    if (!read_f32_bin(dir + "/content.bin", content, n) ||
        !read_f32_bin(dir + "/style.bin", style, n) ||
        !read_f32_bin(dir + "/ref_wavelet.bin", r_wav, n) ||
        !read_f32_bin(dir + "/ref_adain.bin", r_ada, n) ||
        !read_f32_bin(dir + "/ref_lab.bin", r_lab, n)) {
        return 2;
    }

    int fails = 0;
    struct Item { const char* name; int32_t method; const std::vector<float>* ref; };
    const Item items[3] = {
        {"wavelet", FDIT_SVR2_COLOR_WAVELET, &r_wav},
        {"adain",   FDIT_SVR2_COLOR_ADAIN,   &r_ada},
        {"lab",     FDIT_SVR2_COLOR_LAB,     &r_lab},
    };
    std::vector<float> out(n);
    for (int i = 0; i < 3; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = fdit_seedvr2_color_fix_f32(content.data(), style.data(), H, W, items[i].method, lab_w, out.data(), nullptr);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != FDIT_SVR2_OK) {
            std::fprintf(stderr, "[ERR] color_fix(%s) rc=%d\n", items[i].name, rc);
            return 3;
        }
        const ErrMetrics m = compute_metrics(out.data(), items[i].ref->data(), n);
        const bool ok = (m.nan_count == 0 && m.max_abs < 1e-3);
        std::printf("  [%s] color_fix(%-7s) %dx%d cos=%.7f rel_l2=%.6f max_abs=%.6e mean_abs=%.6e time=%.2f ms\n",
                    ok ? "PASS" : "FAIL", items[i].name, W, H, m.cos_sim, m.rel_l2, m.max_abs, m.mean_abs, ms);
        if (!ok) ++fails;
    }
    std::printf("COLOR_FIX PARITY RESULT: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

static void print_upscale_stats(const char* tag, const FditSeedVr2UpscaleStats& st, int64_t vram_delta) {
    std::printf(
        "[%s] arch=%s out=%dx%d pad=%dx%d blk(res=%d,str=%d)\n"
        "  time_ms: resize=%.1f enc_load=%.1f enc=%.1f dit_load=%.1f dit_fwd=%.1f "
        "dec_load=%.1f dec=%.1f color=%.1f | TOTAL=%.1f ms (compute_only=%.1f ms)\n"
        "  peak_vram_MiB: enc=%.1f dit=%.1f dec=%.1f | OVERALL=%.1f MiB | delta=%lld B\n",
        tag, arch_name(st.dit_arch), st.out_width, st.out_height, st.pad_width, st.pad_height,
        st.resident_blocks, st.streamed_blocks,
        st.resize_pad_ms, st.vae_enc_load_ms, st.vae_enc_ms,
        st.dit_load_ms, st.dit_forward_ms,
        st.vae_dec_load_ms, st.vae_dec_ms, st.color_fix_ms, st.total_ms,
        st.resize_pad_ms + st.vae_enc_ms + st.dit_forward_ms + st.vae_dec_ms + st.color_fix_ms,
        to_mib(st.peak_vram_enc_bytes), to_mib(st.peak_vram_dit_bytes),
        to_mib(st.peak_vram_dec_bytes), to_mib(st.peak_vram_overall_bytes),
        static_cast<long long>(vram_delta));
}

static void parse_common_flags(int argc, char** argv, int start_idx, FditSeedVr2UpscaleParams& p, bool* dit_only) {
    for (int i = start_idx; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--sage") p.attn_mode = FDIT_SVR2_ATTN_SAGE_INT8;
        else if (a == "--fa2") p.attn_mode = FDIT_SVR2_ATTN_FA2;
        else if (a == "--dit-only" && dit_only) *dit_only = true;
        else if (a == "--mode" && i + 1 < argc) p.residency_mode = parse_mode(argv[++i]);
        else if (a == "--hybrid-k" && i + 1 < argc) p.hybrid_resident_blocks = std::atoi(argv[++i]);
        else if (a == "--color" && i + 1 < argc) p.color_fix = parse_color(argv[++i]);
        else if (a == "--lab-w" && i + 1 < argc) p.lab_lum_weight = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--enc-tile" && i + 1 < argc) p.vae_enc_tile_px = std::atoi(argv[++i]);
        else if (a == "--enc-ov" && i + 1 < argc) p.vae_enc_overlap_px = std::atoi(argv[++i]);
        else if (a == "--dec-tile" && i + 1 < argc) p.vae_dec_tile_lat = std::atoi(argv[++i]);
        else if (a == "--dec-ov" && i + 1 < argc) p.vae_dec_overlap_lat = std::atoi(argv[++i]);
        else if (a == "--mlp-chunk" && i + 1 < argc) p.mlp_chunk_tokens = std::atoi(argv[++i]);
        else if (a == "--attn-chunk" && i + 1 < argc) p.attn_chunk_tokens = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) p.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--noise-scale" && i + 1 < argc) p.noise_scale = static_cast<float>(std::atof(argv[++i]));
    }
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s --unit [dit.safetensors] [vae.safetensors]\n"
            "  %s --verify-vae <vae.safetensors> <ref_dir>\n"
            "  %s --verify-dit <dit.safetensors> <ref_dir> [--sage|--fa2] [--mode resident|stream|hybrid] [--hybrid-k K] [--check-bitexact]\n"
            "  %s --verify-color <ref_dir>\n"
            "  %s --upscale <dit> <vae> <in.ppm> <out.ppm> <tw> <th> [flags...]\n"
            "  %s --bench-res <dit> <vae> <in_w> <in_h> <tw> <th> [flags...] [--dit-only]\n",
            argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    const std::string cmd(argv[1]);
    if (cmd == "--unit") {
        const char* dit_p = (argc >= 3) ? argv[2] : nullptr;
        const char* vae_p = (argc >= 4) ? argv[3] : nullptr;
        return run_unit(dit_p, vae_p);
    }
    if (cmd == "--verify-vae" && argc >= 4) {
        return run_verify_vae(argv[2], argv[3]);
    }
    if (cmd == "--verify-color" && argc >= 3) {
        return run_verify_color(argv[2]);
    }
    if (cmd == "--verify-dit" && argc >= 4) {
        int32_t mode = FDIT_SVR2_MODE_RESIDENT;
        int32_t hybrid_k = 8;
        int32_t attn = FDIT_SVR2_ATTN_FA2;
        bool bitexact = false;
        for (int i = 4; i < argc; ++i) {
            const std::string a(argv[i]);
            if (a == "--sage") attn = FDIT_SVR2_ATTN_SAGE_INT8;
            else if (a == "--fa2") attn = FDIT_SVR2_ATTN_FA2;
            else if (a == "--stream") mode = FDIT_SVR2_MODE_STREAM;
            else if (a == "--mode" && i + 1 < argc) mode = parse_mode(argv[++i]);
            else if (a == "--hybrid-k" && i + 1 < argc) hybrid_k = std::atoi(argv[++i]);
            else if (a == "--check-bitexact") bitexact = true;
        }
        return run_verify_dit(argv[2], argv[3], mode, hybrid_k, attn, bitexact);
    }
    if (cmd == "--upscale" && argc >= 8) {
        const char* dit_p = argv[2];
        const char* vae_p = argv[3];
        const char* in_p  = argv[4];
        const char* out_p = argv[5];
        int32_t in_w = 0, in_h = 0;
        std::vector<uint8_t> in_rgb;
        if (!read_ppm_p6(in_p, in_w, in_h, in_rgb)) return 2;

        FditSeedVr2UpscaleParams p{};
        fdit_seedvr2_upscale_default_params(&p);
        p.target_width = std::atoi(argv[6]);
        p.target_height = std::atoi(argv[7]);
        parse_common_flags(argc, argv, 8, p, nullptr);

        const int32_t ow = (p.target_width > 0 ? p.target_width : in_w) & ~1;
        const int32_t oh = (p.target_height > 0 ? p.target_height : in_h) & ~1;
        std::vector<uint8_t> out_rgb(static_cast<size_t>(ow) * static_cast<size_t>(oh) * 3u, 0);

        const size_t v0 = query_used_vram();
        FditSeedVr2UpscaleStats st{};
        const int rc = fdit_seedvr2_upscale_rgb8(dit_p, vae_p, in_rgb.data(), in_w, in_h, &p, out_rgb.data(), &st, nullptr);
        const size_t v1 = query_used_vram();
        if (rc != FDIT_SVR2_OK) {
            std::fprintf(stderr, "[ERR] upscale failed rc=%d\n", rc);
            return 3;
        }
        print_upscale_stats("UPSCALE", st, static_cast<int64_t>(v1) - static_cast<int64_t>(v0));
        if (!write_ppm_p6(out_p, st.out_width, st.out_height, out_rgb.data())) return 4;
        std::printf("Saved %s (%dx%d)\n", out_p, st.out_width, st.out_height);
        return 0;
    }
    if (cmd == "--bench-res" && argc >= 8) {
        const char* dit_p = argv[2];
        const char* vae_p = argv[3];
        const int32_t in_w = std::atoi(argv[4]);
        const int32_t in_h = std::atoi(argv[5]);
        FditSeedVr2UpscaleParams p{};
        fdit_seedvr2_upscale_default_params(&p);
        p.target_width = std::atoi(argv[6]);
        p.target_height = std::atoi(argv[7]);
        bool dit_only = false;
        parse_common_flags(argc, argv, 8, p, &dit_only);

        if (dit_only) {
            const int32_t pad_w = ((p.target_width & ~1) + 15) & ~15;
            const int32_t pad_h = ((p.target_height & ~1) + 15) & ~15;
            const int32_t lh = pad_h / 8, lw = pad_w / 8;
            const size_t n = 16u * static_cast<size_t>(lh) * static_cast<size_t>(lw);
            std::vector<float> xt(n), zc(n), vel(n);
            fill_deterministic_f32(xt, p.seed, 1.0f);
            fill_deterministic_f32(zc, p.seed + 1, 0.7f);
            FditSeedVr2DitConfig cfg{};
            fdit_seedvr2_dit_default_config(&cfg);
            cfg.residency_mode = p.residency_mode;
            cfg.hybrid_resident_blocks = p.hybrid_resident_blocks;
            cfg.attn_mode = p.attn_mode;
            cfg.mlp_chunk_tokens = p.mlp_chunk_tokens;
            cfg.attn_chunk_tokens = p.attn_chunk_tokens;
            FditSeedVr2Dit* d = nullptr;
            if (fdit_seedvr2_dit_create(dit_p, &cfg, &d) != FDIT_SVR2_OK) return 2;
            const int rc = fdit_seedvr2_dit_forward_f32(d, xt.data(), zc.data(), lh, lw, 1000.0f, nullptr, 0, vel.data(), nullptr);
            FditSeedVr2DitStats st{};
            fdit_seedvr2_dit_get_stats(d, &st);
            const size_t used = query_used_vram();
            fdit_seedvr2_dit_destroy(d);
            if (rc != FDIT_SVR2_OK) return 3;
            std::printf("[BENCH-DIT] arch=%s target=%dx%d lat=%dx%d tokens=%d win=(%d,%d) attn=%s "
                        "blk(res=%d,str=%d) load=%.1f ms fwd=%.1f ms used_vram=%.1f MiB (w=%.1f+st=%.1f+sc=%.1f)\n",
                        arch_name(st.arch), p.target_width, p.target_height, lh, lw, (lh / 2) * (lw / 2),
                        st.last_num_windows_even, st.last_num_windows_odd,
                        p.attn_mode == FDIT_SVR2_ATTN_SAGE_INT8 ? "SAGE2" : "FA2",
                        st.resident_blocks, st.streamed_blocks, st.load_ms, st.last_forward_ms,
                        to_mib(used), to_mib(st.weights_vram_bytes), to_mib(st.streamer_vram_bytes), to_mib(st.scratch_vram_bytes));
            return 0;
        }

        std::vector<uint8_t> in_rgb;
        fill_synthetic_rgb8(in_rgb, in_w, in_h);
        const int32_t ow = p.target_width & ~1;
        const int32_t oh = p.target_height & ~1;
        std::vector<uint8_t> out_rgb(static_cast<size_t>(ow) * static_cast<size_t>(oh) * 3u, 0);
        const size_t v0 = query_used_vram();
        FditSeedVr2UpscaleStats st{};
        const int rc = fdit_seedvr2_upscale_rgb8(dit_p, vae_p, in_rgb.data(), in_w, in_h, &p, out_rgb.data(), &st, nullptr);
        const size_t v1 = query_used_vram();
        if (rc != FDIT_SVR2_OK) {
            std::fprintf(stderr, "[ERR] bench-res failed rc=%d\n", rc);
            return 3;
        }
        print_upscale_stats("BENCH-E2E", st, static_cast<int64_t>(v1) - static_cast<int64_t>(v0));
        return 0;
    }

    std::fprintf(stderr, "[ERR] unknown/incomplete command: %s\n", argv[1]);
    return 1;
}
