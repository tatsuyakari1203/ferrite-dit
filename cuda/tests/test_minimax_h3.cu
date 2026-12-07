/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Ferrite-DiT Phase L-4a — Native MiniMax H3 Image Verification & Benchmark Suite.
 * Portable across Windows (UTF-8 _wfopen) and Linux (fopen). Zero external image deps.
 */

#include "fdit_minimax_h3.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

namespace {

static FILE* open_utf8(const char* path, const char* mode) {
#ifdef _WIN32
    int wl = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    int ml = MultiByteToWideChar(CP_UTF8, 0, mode, -1, nullptr, 0);
    if (wl <= 0 || ml <= 0) return nullptr;
    std::vector<wchar_t> wp(static_cast<size_t>(wl)), wm(static_cast<size_t>(ml));
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wp.data(), wl);
    MultiByteToWideChar(CP_UTF8, 0, mode, -1, wm.data(), ml);
    return _wfopen(wp.data(), wm.data());
#else
    return std::fopen(path, mode);
#endif
}

struct Metrics {
    double cos_sim;
    double rel_l2;
    double max_abs;
    double mean_abs;
    size_t nans;
    size_t diff_bits;
};

static Metrics compute_metrics(const float* got, const float* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, d2 = 0.0, sa = 0.0, ma = 0.0;
    size_t nans = 0u, db = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const float g = got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) { ++nans; continue; }
        uint32_t ug = 0u, ur = 0u;
        std::memcpy(&ug, &g, 4u);
        std::memcpy(&ur, &r, 4u);
        if (ug != ur) ++db;
        const double dg = static_cast<double>(g);
        const double dr = static_cast<double>(r);
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
        const double d = dg - dr;
        d2 += d * d;
        const double ad = std::fabs(d);
        sa += ad;
        if (ad > ma) ma = ad;
    }
    Metrics m{};
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    m.rel_l2  = (nr > 0.0) ? std::sqrt(d2 / nr) : std::sqrt(d2);
    m.max_abs = ma;
    m.mean_abs = (n > 0u) ? (sa / static_cast<double>(n)) : 0.0;
    m.nans = nans;
    m.diff_bits = db;
    return m;
}

static bool read_f32_bin(const std::string& path, std::vector<float>& out, size_t expected) {
    FILE* f = open_utf8(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[ERR] cannot open %s\n", path.c_str()); return false; }
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    const int64_t sz = static_cast<int64_t>(_ftelli64(f));
    if (_fseeki64(f, 0, SEEK_SET) != 0) { std::fclose(f); return false; }
#else
    if (fseeko(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    const int64_t sz = static_cast<int64_t>(ftello(f));
    if (fseeko(f, 0, SEEK_SET) != 0) { std::fclose(f); return false; }
#endif
    if (sz < 0 || static_cast<uint64_t>(sz) != static_cast<uint64_t>(expected) * sizeof(float)) {
        std::fprintf(stderr, "[ERR] %s size mismatch: got %lld B expected %zu B\n",
                     path.c_str(), static_cast<long long>(sz), expected * sizeof(float));
        std::fclose(f);
        return false;
    }
    out.resize(expected);
    const size_t nr = std::fread(out.data(), sizeof(float), expected, f);
    std::fclose(f);
    return nr == expected;
}

static bool write_f32_bin(const std::string& path, const float* data, size_t n) {
    FILE* f = open_utf8(path.c_str(), "wb");
    if (!f) return false;
    const size_t nw = std::fwrite(data, sizeof(float), n, f);
    std::fclose(f);
    return nw == n;
}

static bool write_ppm_p6(const std::string& path, int32_t w, int32_t h, const uint8_t* rgb) {
    FILE* f = open_utf8(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    const size_t nb = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    const size_t nw = std::fwrite(rgb, 1u, nb, f);
    std::fclose(f);
    return nw == nb;
}

static size_t query_used_vram() {
    size_t fb = 0u, tb = 0u;
    cudaDeviceSynchronize();
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) return 0u;
    return tb - fb;
}

static double to_mib(size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

static void fill_det(std::vector<float>& v, uint64_t seed, float scale) {
    uint64_t s = seed;
    for (size_t i = 0u; i < v.size(); ++i) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
        v[i] = static_cast<float>((u * 2.0 - 1.0) * scale);
    }
}

static int parse_mode(const char* s) {
    if (std::strcmp(s, "auto") == 0) return FDIT_H3_MODE_AUTO;
    if (std::strcmp(s, "resident") == 0) return FDIT_H3_MODE_RESIDENT;
    if (std::strcmp(s, "stream") == 0) return FDIT_H3_MODE_STREAM;
    if (std::strcmp(s, "hybrid") == 0) return FDIT_H3_MODE_HYBRID;
    return -1;
}

struct RowCollect {
    int32_t H, W, exp_y;
    std::vector<float> nchw;
};

static int32_t row_cb(int32_t y0, int32_t ny, int32_t w, const float* hwc, void* uctx) {
    auto* c = static_cast<RowCollect*>(uctx);
    if (y0 != c->exp_y || w != c->W || y0 + ny > c->H) return FDIT_H3_ERR_ARG;
    const size_t hw = static_cast<size_t>(c->H) * static_cast<size_t>(c->W);
    for (int32_t r = 0; r < ny; ++r) {
        const size_t dr = static_cast<size_t>(y0 + r) * static_cast<size_t>(w);
        const float* sr = hwc + static_cast<size_t>(r) * static_cast<size_t>(w) * 3u;
        for (int32_t x = 0; x < w; ++x) {
            const size_t ux = static_cast<size_t>(x);
            const size_t x3 = ux * 3u;
            c->nchw[0u * hw + dr + ux] = sr[x3 + 0u];
            c->nchw[1u * hw + dr + ux] = sr[x3 + 1u];
            c->nchw[2u * hw + dr + ux] = sr[x3 + 2u];
        }
    }
    c->exp_y += ny;
    return FDIT_H3_OK;
}

/* Write a crafted safetensors file with overlapping data_offsets to test security guard. */
static bool write_overlap_safetensors(const char* path) {
    const char* hdr =
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,24]}}";
    const uint64_t hl = static_cast<uint64_t>(std::strlen(hdr));
    FILE* f = open_utf8(path, "wb");
    if (!f) return false;
    std::fwrite(&hl, 8u, 1u, f);
    std::fwrite(hdr, 1u, static_cast<size_t>(hl), f);
    uint8_t zeros[32] = {};
    std::fwrite(zeros, 1u, 32u, f);
    std::fclose(f);
    return true;
}

/* ---- 1. Unit, Security, Bit-Exactness & [0,0,0] B VRAM Leak Suite ---- */
static int run_unit(const char* dit_path, const char* vae_path) {
    int fails = 0;
    auto chk = [&](bool cond, const char* msg) {
        std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", msg);
        if (!cond) ++fails;
    };

    std::printf("=== API & Safetensors Security Validation ===\n");
    FditMinimaxH3Vae* v = nullptr;
    FditMinimaxH3Dit* d = nullptr;
    chk(fdit_minimax_h3_vae_create(nullptr, nullptr, &v) == FDIT_H3_ERR_ARG, "vae_create rejects null path");
    chk(fdit_minimax_h3_dit_create(nullptr, nullptr, &d) == FDIT_H3_ERR_ARG, "dit_create rejects null path");
    chk(fdit_minimax_h3_refine_text_f32(nullptr, 0, nullptr, 4, nullptr, nullptr, nullptr) == FDIT_H3_ERR_ARG,
        "refine_text rejects null args");

    FditMinimaxH3VaeConfig bad_vc{};
    fdit_minimax_h3_vae_default_config(&bad_vc);
    bad_vc.tile_px = 250; /* not mult of 16 */
    chk(fdit_minimax_h3_vae_create("x", &bad_vc, &v) == FDIT_H3_ERR_ARG, "vae_create rejects non-mult-16 tile");
    bad_vc.tile_px = 256; bad_vc.tile_overlap_min_px = 256;
    chk(fdit_minimax_h3_vae_create("x", &bad_vc, &v) == FDIT_H3_ERR_ARG, "vae_create rejects overlap >= tile");

    const std::filesystem::path ov_fp =
        std::filesystem::temp_directory_path() / "fdit_l4_overlap_test.safetensors";
    const std::string ov_path = ov_fp.string();
    if (write_overlap_safetensors(ov_path.c_str())) {
        chk(fdit_minimax_h3_vae_create(ov_path.c_str(), nullptr, &v) == FDIT_H3_ERR_FORMAT,
            "vae_create rejects overlapping data_offsets");
        chk(fdit_minimax_h3_dit_create(ov_path.c_str(), nullptr, &d) == FDIT_H3_ERR_FORMAT,
            "dit_create rejects overlapping data_offsets");
        std::error_code rm_ec;
        std::filesystem::remove(ov_fp, rm_ec);
    }

    /* Warm up CUDA + cuBLASLt runtime once. */
    void* wp = nullptr;
    cudaMalloc(&wp, 1024u);
    cudaFree(wp);
    cudaDeviceSynchronize();

    if (vae_path && vae_path[0]) {
        std::printf("=== VAE Determinism, resident == stream == hybrid, & [0,0,0] B Leak ===\n");
        const int32_t lh = 20, lw = 20; /* 320x320 -> 2x2 tiles with linear blend! */
        std::vector<float> lat(24u * lh * lw);
        fill_det(lat, 11, 0.8f);
        const size_t npix = 3u * (lh * 16u) * (lw * 16u);
        std::vector<float> out_r1(npix), out_r2(npix), out_s(npix), out_h(npix);

        FditMinimaxH3VaeConfig vc{};
        fdit_minimax_h3_vae_default_config(&vc);
        vc.residency_mode = FDIT_H3_MODE_RESIDENT;
        chk(fdit_minimax_h3_vae_create(vae_path, &vc, &v) == FDIT_H3_OK, "vae resident create");
        if (v) {
            FditMinimaxH3VaeStats st{};
            chk(fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_r1.data(), nullptr, nullptr) == FDIT_H3_OK, "vae res decode #1");
            chk(fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_r2.data(), nullptr, nullptr) == FDIT_H3_OK, "vae res decode #2");
            fdit_minimax_h3_vae_get_stats(v, &st);
            const Metrics m2 = compute_metrics(out_r2.data(), out_r1.data(), npix);
            std::printf("  [%s] vae 2x repeat diff_elems=%zu nans=%zu (w=%.1f+sc=%.1f MiB, %.1f ms)\n",
                        (m2.diff_bits == 0 && m2.nans == 0) ? "PASS" : "FAIL",
                        m2.diff_bits, m2.nans, to_mib(st.weights_vram_bytes),
                        to_mib(st.peak_scratch_vram_bytes), st.last_decode_ms);
            if (m2.diff_bits != 0 || m2.nans != 0) ++fails;

            RowCollect rc_ctx{lh * 16, lw * 16, 0, std::vector<float>(npix)};
            chk(fdit_minimax_h3_vae_decode_stream(v, lat.data(), lh, lw, 0, row_cb, &rc_ctx, nullptr) == FDIT_H3_OK &&
                rc_ctx.exp_y == lh * 16 &&
                compute_metrics(rc_ctx.nchw.data(), out_r1.data(), npix).diff_bits == 0,
                "vae decode_f32 == decode_stream bit-exact (0 diff)");
            fdit_minimax_h3_vae_destroy(v);
            v = nullptr;
        }

        vc.residency_mode = FDIT_H3_MODE_STREAM;
        chk(fdit_minimax_h3_vae_create(vae_path, &vc, &v) == FDIT_H3_OK, "vae stream create");
        if (v) {
            FditMinimaxH3VaeStats st{};
            chk(fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_s.data(), nullptr, nullptr) == FDIT_H3_OK, "vae stream decode");
            fdit_minimax_h3_vae_get_stats(v, &st);
            const Metrics ms = compute_metrics(out_s.data(), out_r1.data(), npix);
            std::printf("  [%s] vae resident == stream diff_elems=%zu (w=%.1f+st=%.1f+sc=%.1f=%.1f MiB, %.1f ms)\n",
                        ms.diff_bits == 0 ? "PASS" : "FAIL", ms.diff_bits,
                        to_mib(st.weights_vram_bytes), to_mib(st.streamer_vram_bytes),
                        to_mib(st.peak_scratch_vram_bytes),
                        to_mib(st.weights_vram_bytes + st.streamer_vram_bytes + st.peak_scratch_vram_bytes),
                        st.last_decode_ms);
            if (ms.diff_bits != 0) ++fails;
            fdit_minimax_h3_vae_destroy(v);
            v = nullptr;
        }

        vc.residency_mode = FDIT_H3_MODE_HYBRID;
        vc.hybrid_resident_blocks = 8;
        chk(fdit_minimax_h3_vae_create(vae_path, &vc, &v) == FDIT_H3_OK, "vae hybrid(8) create");
        if (v) {
            chk(fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_h.data(), nullptr, nullptr) == FDIT_H3_OK, "vae hybrid(8) decode");
            chk(compute_metrics(out_h.data(), out_r1.data(), npix).diff_bits == 0, "vae resident == hybrid(8) bit-exact (0 diff)");
            fdit_minimax_h3_vae_destroy(v);
            v = nullptr;
        }

        int64_t lr[3] = {}, ls[3] = {};
        for (int it = 0; it < 3; ++it) {
            vc.residency_mode = FDIT_H3_MODE_RESIDENT;
            const size_t b0 = query_used_vram();
            fdit_minimax_h3_vae_create(vae_path, &vc, &v);
            fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_r2.data(), nullptr, nullptr);
            fdit_minimax_h3_vae_destroy(v); v = nullptr;
            lr[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(b0);

            vc.residency_mode = FDIT_H3_MODE_STREAM;
            const size_t s0 = query_used_vram();
            fdit_minimax_h3_vae_create(vae_path, &vc, &v);
            fdit_minimax_h3_vae_decode_f32(v, lat.data(), lh, lw, 0, out_s.data(), nullptr, nullptr);
            fdit_minimax_h3_vae_destroy(v); v = nullptr;
            ls[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(s0);
        }
        const bool ok_vr = (lr[0] == 0 && lr[1] == 0 && lr[2] == 0);
        const bool ok_vs = (ls[0] == 0 && ls[1] == 0 && ls[2] == 0);
        std::printf("  [%s] VAE resident VRAM leaks=[%lld,%lld,%lld] B\n", ok_vr ? "PASS" : "FAIL",
                    static_cast<long long>(lr[0]), static_cast<long long>(lr[1]), static_cast<long long>(lr[2]));
        std::printf("  [%s] VAE stream   VRAM leaks=[%lld,%lld,%lld] B\n", ok_vs ? "PASS" : "FAIL",
                    static_cast<long long>(ls[0]), static_cast<long long>(ls[1]), static_cast<long long>(ls[2]));
        if (!ok_vr || !ok_vs) ++fails;
    }

    if (dit_path && dit_path[0]) {
        std::printf("=== Token Refiner resident == stream & [0,0,0] B Leak ===\n");
        const int32_t tl = 16;
        std::vector<float> raw_t(static_cast<size_t>(tl) * 5120u), ref_r(static_cast<size_t>(tl) * 5376u), ref_s(static_cast<size_t>(tl) * 5376u);
        fill_det(raw_t, 22, 0.5f);
        FditMinimaxH3RefinerStats rsr{}, rss{};
        chk(fdit_minimax_h3_refine_text_f32(dit_path, FDIT_H3_MODE_RESIDENT, raw_t.data(), tl, ref_r.data(), &rsr, nullptr) == FDIT_H3_OK, "refiner resident");
        chk(fdit_minimax_h3_refine_text_f32(dit_path, FDIT_H3_MODE_STREAM,   raw_t.data(), tl, ref_s.data(), &rss, nullptr) == FDIT_H3_OK, "refiner stream");
        const Metrics mrf = compute_metrics(ref_s.data(), ref_r.data(), ref_r.size());
        std::printf("  [%s] refiner resident == stream diff_elems=%zu (res=%.1f MiB %.1f ms, str=%.1f MiB %.1f ms)\n",
                    mrf.diff_bits == 0 ? "PASS" : "FAIL", mrf.diff_bits,
                    to_mib(rsr.peak_vram_bytes), rsr.forward_ms, to_mib(rss.peak_vram_bytes), rss.forward_ms);
        if (mrf.diff_bits != 0) ++fails;

        int64_t lrf[3] = {};
        for (int it = 0; it < 3; ++it) {
            const size_t b0 = query_used_vram();
            fdit_minimax_h3_refine_text_f32(dit_path, FDIT_H3_MODE_STREAM, raw_t.data(), tl, ref_s.data(), nullptr, nullptr);
            lrf[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(b0);
        }
        const bool ok_rf = (lrf[0] == 0 && lrf[1] == 0 && lrf[2] == 0);
        std::printf("  [%s] Refiner 3-cycle VRAM leaks=[%lld,%lld,%lld] B\n", ok_rf ? "PASS" : "FAIL",
                    static_cast<long long>(lrf[0]), static_cast<long long>(lrf[1]), static_cast<long long>(lrf[2]));
        if (!ok_rf) ++fails;

        std::printf("=== 50L DiT resident == stream == hybrid(16), Unload Refiner & [0,0,0] B Leak ===\n");
        const int32_t lh = 16, lw = 16; /* 256x256 -> 64 vid + 16 txt = 80 tokens */
        std::vector<float> x(24u * lh * lw), vr1(x.size()), vr2(x.size()), vs(x.size()), vh(x.size());
        fill_det(x, 33, 1.0f);

        FditMinimaxH3DitConfig dc{};
        fdit_minimax_h3_dit_default_config(&dc);
        dc.residency_mode = FDIT_H3_MODE_RESIDENT;
        dc.attn_mode = FDIT_H3_ATTN_SAGE_INT8;
        dc.load_refiner = 1;
        chk(fdit_minimax_h3_dit_create(dit_path, &dc, &d) == FDIT_H3_OK, "dit resident + refiner create");
        if (d) {
            FditMinimaxH3DitStats ds0{}, ds1{};
            fdit_minimax_h3_dit_get_stats(d, &ds0);
            const size_t v_before = query_used_vram();
            fdit_minimax_h3_dit_unload_refiner(d);
            const size_t v_after = query_used_vram();
            fdit_minimax_h3_dit_get_stats(d, &ds1);
            chk(ds0.refiner_loaded == 1 && ds1.refiner_loaded == 0 && ds1.refiner_vram_bytes == 0 &&
                v_before > v_after + (1400ULL << 20),
                "dit_unload_refiner reclaims >1.4 GiB VRAM");
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                                raw_t.data(), tl, 5120, nullptr, nullptr, 0, vr1.data(), nullptr) == FDIT_H3_ERR_ARG,
                "dit_forward rejects 5120d input after refiner unload");
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, std::numeric_limits<float>::quiet_NaN(), 0.5f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vr1.data(), nullptr) == FDIT_H3_ERR_ARG,
                "dit_forward rejects NaN sigma");
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vr1.data(), nullptr) == FDIT_H3_OK,
                "dit resident fwd #1");
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vr2.data(), nullptr) == FDIT_H3_OK,
                "dit resident fwd #2");
            const Metrics m2 = compute_metrics(vr2.data(), vr1.data(), x.size());
            std::printf("  [%s] dit 2x repeat diff_elems=%zu nans=%zu\n",
                        (m2.diff_bits == 0 && m2.nans == 0) ? "PASS" : "FAIL", m2.diff_bits, m2.nans);
            if (m2.diff_bits != 0 || m2.nans != 0) ++fails;

            /* Odd latent size (15x17) zero-padding & unpadding check */
            std::vector<float> xo(24u * 15u * 17u, 0.1f), vo(24u * 15u * 17u, 0.0f);
            chk(fdit_minimax_h3_dit_forward_f32(d, xo.data(), 15, 17, 0.75f, 0.5327739f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vo.data(), nullptr) == FDIT_H3_OK &&
                compute_metrics(vo.data(), vo.data(), vo.size()).nans == 0,
                "dit odd lat (15x17) zero-pad & unpad finite");

            fdit_minimax_h3_dit_destroy(d);
            d = nullptr;
        }

        dc.load_refiner = 0;
        dc.residency_mode = FDIT_H3_MODE_STREAM;
        chk(fdit_minimax_h3_dit_create(dit_path, &dc, &d) == FDIT_H3_OK, "dit stream create");
        if (d) {
            FditMinimaxH3DitStats ds{};
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vs.data(), nullptr) == FDIT_H3_OK,
                "dit stream fwd");
            fdit_minimax_h3_dit_get_stats(d, &ds);
            const Metrics ms = compute_metrics(vs.data(), vr1.data(), x.size());
            std::printf("  [%s] dit resident == stream diff_elems=%zu cos=%.8f (w=%.1f+st=%.1f+sc=%.1f=%.1f MiB, pin=%.1f MiB)\n",
                        ms.diff_bits == 0 ? "PASS" : "FAIL", ms.diff_bits, ms.cos_sim,
                        to_mib(ds.weights_vram_bytes), to_mib(ds.streamer_vram_bytes), to_mib(ds.scratch_vram_bytes),
                        to_mib(ds.weights_vram_bytes + ds.streamer_vram_bytes + ds.scratch_vram_bytes),
                        to_mib(ds.pinned_host_bytes));
            if (ms.diff_bits != 0) ++fails;
            fdit_minimax_h3_dit_destroy(d);
            d = nullptr;
        }

        dc.residency_mode = FDIT_H3_MODE_HYBRID;
        dc.hybrid_resident_blocks = 16;
        chk(fdit_minimax_h3_dit_create(dit_path, &dc, &d) == FDIT_H3_OK, "dit hybrid(16) create");
        if (d) {
            chk(fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                                ref_r.data(), tl, 5376, nullptr, nullptr, 0, vh.data(), nullptr) == FDIT_H3_OK,
                "dit hybrid(16) fwd");
            chk(compute_metrics(vh.data(), vr1.data(), x.size()).diff_bits == 0,
                "dit resident == hybrid(16) bit-exact (0 diff)");
            fdit_minimax_h3_dit_destroy(d);
            d = nullptr;
        }

        int64_t lr[3] = {}, ls[3] = {};
        for (int it = 0; it < 3; ++it) {
            dc.residency_mode = FDIT_H3_MODE_RESIDENT;
            const size_t b0 = query_used_vram();
            fdit_minimax_h3_dit_create(dit_path, &dc, &d);
            fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                            ref_r.data(), tl, 5376, nullptr, nullptr, 0, vr2.data(), nullptr);
            fdit_minimax_h3_dit_destroy(d); d = nullptr;
            lr[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(b0);

            dc.residency_mode = FDIT_H3_MODE_STREAM;
            const size_t s0 = query_used_vram();
            fdit_minimax_h3_dit_create(dit_path, &dc, &d);
            fdit_minimax_h3_dit_forward_f32(d, x.data(), lh, lw, 1.0f, 0.9675237f,
                                            ref_r.data(), tl, 5376, nullptr, nullptr, 0, vs.data(), nullptr);
            fdit_minimax_h3_dit_destroy(d); d = nullptr;
            ls[it] = static_cast<int64_t>(query_used_vram()) - static_cast<int64_t>(s0);
        }
        const bool ok_dr = (lr[0] == 0 && lr[1] == 0 && lr[2] == 0);
        const bool ok_ds = (ls[0] == 0 && ls[1] == 0 && ls[2] == 0);
        std::printf("  [%s] DiT resident 3-cycle VRAM leaks=[%lld,%lld,%lld] B\n", ok_dr ? "PASS" : "FAIL",
                    static_cast<long long>(lr[0]), static_cast<long long>(lr[1]), static_cast<long long>(lr[2]));
        std::printf("  [%s] DiT stream   3-cycle VRAM leaks=[%lld,%lld,%lld] B\n", ok_ds ? "PASS" : "FAIL",
                    static_cast<long long>(ls[0]), static_cast<long long>(ls[1]), static_cast<long long>(ls[2]));
        if (!ok_dr || !ok_ds) ++fails;
    }

    std::printf("UNIT RESULT: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}

/* ---- 2. VAE Parity vs ComfyUI ---- */
static int run_verify_vae(const char* vae_path, const char* ref_dir) {
    struct Case { const char* name; int32_t lh, lw; };
    const Case cases[3] = {
        {"single_256", 16, 16},
        {"tiled_512",  32, 32},
        {"tiled_640x384", 24, 40},
    };
    FditMinimaxH3VaeConfig vc{};
    fdit_minimax_h3_vae_default_config(&vc);
    vc.residency_mode = FDIT_H3_MODE_RESIDENT;
    FditMinimaxH3Vae* vr = nullptr;
    if (fdit_minimax_h3_vae_create(vae_path, &vc, &vr) != FDIT_H3_OK) return 2;
    vc.residency_mode = FDIT_H3_MODE_STREAM;
    FditMinimaxH3Vae* vs = nullptr;
    if (fdit_minimax_h3_vae_create(vae_path, &vc, &vs) != FDIT_H3_OK) { fdit_minimax_h3_vae_destroy(vr); return 2; }

    int fails = 0;
    for (const auto& c : cases) {
        const std::string p = std::string(ref_dir) + "/" + c.name;
        std::vector<float> lat, ref;
        const size_t nlat = 24u * c.lh * c.lw;
        const size_t npix = 3u * (c.lh * 16u) * (c.lw * 16u);
        if (!read_f32_bin(p + "_lat.bin", lat, nlat) || !read_f32_bin(p + "_ref.bin", ref, npix)) {
            ++fails; continue;
        }
        std::vector<float> got_r(npix), got_s(npix);
        if (fdit_minimax_h3_vae_decode_f32(vr, lat.data(), c.lh, c.lw, 0, got_r.data(), nullptr, nullptr) != FDIT_H3_OK ||
            fdit_minimax_h3_vae_decode_f32(vs, lat.data(), c.lh, c.lw, 0, got_s.data(), nullptr, nullptr) != FDIT_H3_OK) {
            ++fails; continue;
        }
        FditMinimaxH3VaeStats sr{}, ss{};
        fdit_minimax_h3_vae_get_stats(vr, &sr);
        fdit_minimax_h3_vae_get_stats(vs, &ss);
        const Metrics m = compute_metrics(got_r.data(), ref.data(), npix);
        const Metrics ms = compute_metrics(got_s.data(), got_r.data(), npix);
        const bool ok = (m.nans == 0 && m.cos_sim >= 0.9995 && ms.diff_bits == 0);
        std::printf("  [%s] VAE %-14s (%dx%d, tiles=%dx%d) cos=%.6f rel_l2=%.5f max=%.5f "
                    "res=%.1fms(%.1fMiB) str=%.1fms(%.1fMiB) res==str_diff=%zu\n",
                    ok ? "PASS" : "FAIL", c.name, c.lw * 16, c.lh * 16, sr.last_tiles_x, sr.last_tiles_y,
                    m.cos_sim, m.rel_l2, m.max_abs,
                    sr.last_decode_ms, to_mib(sr.weights_vram_bytes + sr.peak_scratch_vram_bytes),
                    ss.last_decode_ms, to_mib(ss.weights_vram_bytes + ss.streamer_vram_bytes + ss.peak_scratch_vram_bytes),
                    ms.diff_bits);
        if (!ok) ++fails;
    }
    fdit_minimax_h3_vae_destroy(vs);
    fdit_minimax_h3_vae_destroy(vr);
    std::printf("VAE PARITY: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

/* ---- 3. Token Refiner Parity vs ComfyUI ---- */
static int run_verify_refiner(const char* dit_path, const char* ref_dir) {
    int32_t tl = 0;
    {
        FILE* mf = open_utf8((std::string(ref_dir) + "/meta.txt").c_str(), "r");
        if (!mf || std::fscanf(mf, "%d", &tl) != 1) { if (mf) std::fclose(mf); return 2; }
        std::fclose(mf);
    }
    std::vector<float> raw, ref;
    if (!read_f32_bin(std::string(ref_dir) + "/raw.bin", raw, static_cast<size_t>(tl) * 5120u) ||
        !read_f32_bin(std::string(ref_dir) + "/refined_ref.bin", ref, static_cast<size_t>(tl) * 5376u)) {
        return 2;
    }
    std::vector<float> got_r(ref.size()), got_s(ref.size());
    FditMinimaxH3RefinerStats sr{}, ss{};
    if (fdit_minimax_h3_refine_text_f32(dit_path, FDIT_H3_MODE_RESIDENT, raw.data(), tl, got_r.data(), &sr, nullptr) != FDIT_H3_OK ||
        fdit_minimax_h3_refine_text_f32(dit_path, FDIT_H3_MODE_STREAM,   raw.data(), tl, got_s.data(), &ss, nullptr) != FDIT_H3_OK) {
        return 3;
    }
    const Metrics m = compute_metrics(got_r.data(), ref.data(), ref.size());
    const Metrics ms = compute_metrics(got_s.data(), got_r.data(), ref.size());
    const bool ok = (m.nans == 0 && m.cos_sim >= 0.9999 && ms.diff_bits == 0);
    std::printf("  [%s] TokenRefiner L=%d cos=%.7f rel_l2=%.6f max=%.5f res=%.1fms(%.1fMiB) str=%.1fms(%.1fMiB) res==str_diff=%zu\n",
                ok ? "PASS" : "FAIL", tl, m.cos_sim, m.rel_l2, m.max_abs,
                sr.forward_ms, to_mib(sr.peak_vram_bytes), ss.forward_ms, to_mib(ss.peak_vram_bytes), ms.diff_bits);
    return ok ? 0 : 1;
}

/* ---- 4. 50L DiT Single-Step & 6-Step PDD Parity ---- */
static int run_verify_dit(const char* dit_path, const char* ref_dir, bool is_pdd,
                          int32_t mode, int32_t hybrid_k, int32_t attn_mode, bool check_bitexact) {
    int32_t lh = 0, lw = 0, tl = 0, tdim = 5376, steps = 6;
    float sigma = 1.0f, sigma_next = 0.0f;
    {
        FILE* mf = open_utf8((std::string(ref_dir) + "/meta.txt").c_str(), "r");
        if (!mf) { std::fprintf(stderr, "[ERR] no meta.txt in %s\n", ref_dir); return 2; }
        if (is_pdd) {
            if (std::fscanf(mf, "%d %d %d %d %d", &lh, &lw, &tl, &tdim, &steps) != 5) { std::fclose(mf); return 2; }
        } else {
            if (std::fscanf(mf, "%d %d %d %d %f %f", &lh, &lw, &tl, &tdim, &sigma, &sigma_next) != 6) { std::fclose(mf); return 2; }
        }
        std::fclose(mf);
    }
    const size_t nlat = 24u * lh * lw;
    std::vector<float> xin, txt, ref;
    if (!read_f32_bin(std::string(ref_dir) + "/x_in.bin", xin, nlat) ||
        !read_f32_bin(std::string(ref_dir) + "/txt.bin", txt, static_cast<size_t>(tl) * tdim) ||
        !read_f32_bin(std::string(ref_dir) + (is_pdd ? "/x0_ref.bin" : "/vel_ref.bin"), ref, nlat)) {
        return 2;
    }

    FditMinimaxH3DitConfig dc{};
    fdit_minimax_h3_dit_default_config(&dc);
    dc.residency_mode = mode;
    dc.hybrid_resident_blocks = hybrid_k;
    dc.attn_mode = attn_mode;
    dc.load_refiner = (tdim == 5120) ? 1 : 0;

    FditMinimaxH3Dit* d = nullptr;
    if (fdit_minimax_h3_dit_create(dit_path, &dc, &d) != FDIT_H3_OK) return 2;

    std::vector<float> got(nlat);
    double run_ms = 0.0;
    size_t peak_v = 0u;
    if (is_pdd) {
        FditMinimaxH3SampleParams sp{};
        fdit_minimax_h3_sample_default_params(&sp);
        sp.num_steps = steps;
        FditMinimaxH3SampleStats ss{};
        if (fdit_minimax_h3_dit_sample_pdd_f32(d, xin.data(), lh, lw, txt.data(), tl, tdim,
                                               nullptr, nullptr, 0, nullptr, nullptr, 0,
                                               &sp, got.data(), &ss, nullptr) != FDIT_H3_OK) {
            fdit_minimax_h3_dit_destroy(d); return 3;
        }
        run_ms = ss.total_ms;
        peak_v = ss.peak_vram_bytes;
    } else {
        if (fdit_minimax_h3_dit_forward_f32(d, xin.data(), lh, lw, sigma, sigma_next,
                                            txt.data(), tl, tdim, nullptr, nullptr, 0,
                                            got.data(), nullptr) != FDIT_H3_OK) {
            fdit_minimax_h3_dit_destroy(d); return 3;
        }
        FditMinimaxH3DitStats ds{};
        fdit_minimax_h3_dit_get_stats(d, &ds);
        run_ms = ds.last_forward_ms;
        peak_v = ds.weights_vram_bytes + ds.streamer_vram_bytes + ds.scratch_vram_bytes;
    }

    FditMinimaxH3DitStats ds{};
    fdit_minimax_h3_dit_get_stats(d, &ds);
    const Metrics m = compute_metrics(got.data(), ref.data(), nlat);
    int fails = (m.nans == 0 && m.cos_sim >= 0.999) ? 0 : 1;
    std::printf("[%s] %s lat=%dx%d txt=%d(%dd) attn=%s blk(res=%d,str=%d) ",
                fails == 0 ? "PASS" : "FAIL", is_pdd ? "PDD-6" : "STEP ",
                lh, lw, tl, tdim, attn_mode == FDIT_H3_ATTN_SAGE_INT8 ? "SAGE2" : "FA2",
                ds.resident_blocks, ds.streamed_blocks);
    if (is_pdd) std::printf("steps=%d ", steps);
    else std::printf("sig=%.4f->%.4f ", sigma, sigma_next);
    std::printf("cos=%.6f rel_l2=%.5f max=%.5f nans=%zu load=%.1fms run=%.1fms vram=%.1fMiB\n",
                m.cos_sim, m.rel_l2, m.max_abs, m.nans, ds.load_ms, run_ms, to_mib(peak_v));

    if (check_bitexact && !is_pdd) {
        std::vector<float> got2(nlat);
        fdit_minimax_h3_dit_forward_f32(d, xin.data(), lh, lw, sigma, sigma_next,
                                        txt.data(), tl, tdim, nullptr, nullptr, 0, got2.data(), nullptr);
        fdit_minimax_h3_dit_get_stats(d, &ds);
        const Metrics mr = compute_metrics(got2.data(), got.data(), nlat);
        std::printf("  [%s] 2x repeat diff_elems=%zu (warm=%.1f ms)\n",
                    mr.diff_bits == 0 ? "PASS" : "FAIL", mr.diff_bits, ds.last_forward_ms);
        if (mr.diff_bits != 0) ++fails;
        fdit_minimax_h3_dit_destroy(d); d = nullptr;

        dc.residency_mode = (mode == FDIT_H3_MODE_STREAM) ? FDIT_H3_MODE_RESIDENT : FDIT_H3_MODE_STREAM;
        FditMinimaxH3Dit* d2 = nullptr;
        if (fdit_minimax_h3_dit_create(dit_path, &dc, &d2) != FDIT_H3_OK) return 3;
        fdit_minimax_h3_dit_forward_f32(d2, xin.data(), lh, lw, sigma, sigma_next,
                                        txt.data(), tl, tdim, nullptr, nullptr, 0, got2.data(), nullptr);
        fdit_minimax_h3_dit_get_stats(d2, &ds);
        const Metrics ms = compute_metrics(got2.data(), got.data(), nlat);
        std::printf("  [%s] resident == stream diff_elems=%zu (alt=%.1f ms, vram=%.1f MiB)\n",
                    ms.diff_bits == 0 ? "PASS" : "FAIL", ms.diff_bits, ds.last_forward_ms,
                    to_mib(ds.weights_vram_bytes + ds.streamer_vram_bytes + ds.scratch_vram_bytes));
        if (ms.diff_bits != 0) ++fails;
        fdit_minimax_h3_dit_destroy(d2);
    } else {
        fdit_minimax_h3_dit_destroy(d);
    }
    return fails == 0 ? 0 : 1;
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s --unit <dit.safetensors> <vae.safetensors>\n"
            "  %s --verify-vae <vae.safetensors> <ref_dir>\n"
            "  %s --verify-refiner <dit.safetensors> <ref_dir>\n"
            "  %s --verify-dit <dit.safetensors> <ref_dir> [--sage|--fa2] [--mode resident|stream|hybrid] [--hybrid-k K] [--check-bitexact]\n"
            "  %s --verify-pdd <dit.safetensors> <ref_dir> [--sage|--fa2] [--mode resident|stream]\n"
            "  %s --generate <dit> <vae> <txt.bin> <txt_len> <txt_dim> <out.ppm> <W> <H> [--mode ...] [--sage|--fa2] [--steps 6] [--seed 42] [--noise <bin>] [--save-lat <bin>]\n",
            argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    const std::string cmd(argv[1]);
    if (cmd == "--unit" && argc >= 4) return run_unit(argv[2], argv[3]);
    if (cmd == "--verify-vae" && argc >= 4) return run_verify_vae(argv[2], argv[3]);
    if (cmd == "--verify-refiner" && argc >= 4) return run_verify_refiner(argv[2], argv[3]);
    if ((cmd == "--verify-dit" || cmd == "--verify-pdd") && argc >= 4) {
        int32_t mode = FDIT_H3_MODE_RESIDENT, hk = 16, attn = FDIT_H3_ATTN_SAGE_INT8;
        bool be = false;
        for (int i = 4; i < argc; ++i) {
            const std::string a(argv[i]);
            if (a == "--sage") attn = FDIT_H3_ATTN_SAGE_INT8;
            else if (a == "--fa2") attn = FDIT_H3_ATTN_FA2;
            else if (a == "--stream") mode = FDIT_H3_MODE_STREAM;
            else if (a == "--mode" && i + 1 < argc) mode = parse_mode(argv[++i]);
            else if (a == "--hybrid-k" && i + 1 < argc) hk = std::atoi(argv[++i]);
            else if (a == "--check-bitexact") be = true;
        }
        return run_verify_dit(argv[2], argv[3], cmd == "--verify-pdd", mode, hk, attn, be);
    }
    if (cmd == "--generate" && argc >= 10) {
        const char* dit_p = argv[2];
        const char* vae_p = argv[3];
        const char* txt_p = argv[4];
        const int32_t tl = std::atoi(argv[5]);
        const int32_t td = std::atoi(argv[6]);
        const char* out_p = argv[7];
        const int32_t W = std::atoi(argv[8]);
        const int32_t H = std::atoi(argv[9]);
        int32_t mode = FDIT_H3_MODE_AUTO, hk = 36, attn = FDIT_H3_ATTN_SAGE_INT8;
        FditMinimaxH3SampleParams sp{};
        fdit_minimax_h3_sample_default_params(&sp);
        std::string noise_p, save_lat_p;
        for (int i = 10; i < argc; ++i) {
            const std::string a(argv[i]);
            if (a == "--sage") attn = FDIT_H3_ATTN_SAGE_INT8;
            else if (a == "--fa2") attn = FDIT_H3_ATTN_FA2;
            else if (a == "--mode" && i + 1 < argc) mode = parse_mode(argv[++i]);
            else if (a == "--hybrid-k" && i + 1 < argc) hk = std::atoi(argv[++i]);
            else if (a == "--steps" && i + 1 < argc) sp.num_steps = std::atoi(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) sp.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
            else if (a == "--noise" && i + 1 < argc) noise_p = argv[++i];
            else if (a == "--save-lat" && i + 1 < argc) save_lat_p = argv[++i];
        }
        if (tl <= 0 || td <= 0 || W <= 0 || H <= 0 ||
            (W % FDIT_H3_VAE_RATIO) != 0 || (H % FDIT_H3_VAE_RATIO) != 0) {
            std::fprintf(stderr, "[ERR] invalid generate dimensions\n");
            return 2;
        }
        const int32_t lat_w = W / FDIT_H3_VAE_RATIO;
        const int32_t lat_h = H / FDIT_H3_VAE_RATIO;
        const size_t lat_elems = static_cast<size_t>(FDIT_H3_LATENT_CH) *
                                 static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
        std::vector<float> txt, noise;
        if (!read_f32_bin(txt_p, txt, static_cast<size_t>(tl) * static_cast<size_t>(td))) return 2;
        if (!noise_p.empty()) {
            if (!read_f32_bin(noise_p, noise, lat_elems)) return 2;
        }
        std::vector<uint8_t> rgb(static_cast<size_t>(W) * static_cast<size_t>(H) * 3u);
        FditMinimaxH3E2EStats es{};
        if (save_lat_p.empty()) {
            const int32_t rc = fdit_minimax_h3_generate_rgb8(
                dit_p, vae_p, txt.data(), tl, td, nullptr,
                noise.empty() ? nullptr : noise.data(),
                W, H, &sp, mode, hk, attn, rgb.data(), &es, nullptr);
            if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] generate rc=%d\n", rc); return 3; }
        } else {
            struct DitDel { void operator()(FditMinimaxH3Dit* p) const noexcept { fdit_minimax_h3_dit_destroy(p); } };
            struct VaeDel { void operator()(FditMinimaxH3Vae* p) const noexcept { fdit_minimax_h3_vae_destroy(p); } };
            es.out_width = W;
            es.out_height = H;
            std::vector<float> refined;
            const float* txt_ptr = txt.data();
            if (td == FDIT_H3_TEXT_DIM) {
                refined.resize(static_cast<size_t>(tl) * static_cast<size_t>(FDIT_H3_HIDDEN_DIM));
                FditMinimaxH3RefinerStats rs{};
                const int32_t rc = fdit_minimax_h3_refine_text_f32(
                    dit_p, mode, txt.data(), tl, refined.data(), &rs, nullptr);
                if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] refine rc=%d\n", rc); return 3; }
                es.refiner_load_ms = rs.load_ms;
                es.refiner_ms = rs.forward_ms;
                es.peak_vram_refiner_bytes = rs.peak_vram_bytes;
                txt_ptr = refined.data();
            } else if (td != FDIT_H3_HIDDEN_DIM) {
                std::fprintf(stderr, "[ERR] unsupported txt_dim=%d\n", td);
                return 2;
            }
            std::vector<float> lat(lat_elems);
            {
                FditMinimaxH3DitConfig dcfg{};
                fdit_minimax_h3_dit_default_config(&dcfg);
                dcfg.residency_mode = mode;
                dcfg.hybrid_resident_blocks = hk;
                dcfg.attn_mode = attn;
                dcfg.load_refiner = 0;
                FditMinimaxH3Dit* raw_dit = nullptr;
                int32_t rc = fdit_minimax_h3_dit_create(dit_p, &dcfg, &raw_dit);
                if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] dit_create rc=%d\n", rc); return 3; }
                std::unique_ptr<FditMinimaxH3Dit, DitDel> dit(raw_dit);
                FditMinimaxH3DitStats ds{};
                fdit_minimax_h3_dit_get_stats(dit.get(), &ds);
                es.dit_load_ms = ds.load_ms;
                es.resident_blocks = ds.resident_blocks;
                es.streamed_blocks = ds.streamed_blocks;
                FditMinimaxH3SampleStats ss{};
                rc = fdit_minimax_h3_dit_sample_pdd_f32(
                    dit.get(), noise.empty() ? nullptr : noise.data(), lat_h, lat_w,
                    txt_ptr, tl, FDIT_H3_HIDDEN_DIM, nullptr,
                    nullptr, 0, nullptr, nullptr, 0,
                    &sp, lat.data(), &ss, nullptr);
                if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] dit_sample rc=%d\n", rc); return 3; }
                es.dit_sample_ms = ss.total_ms;
                es.steps_run = ss.steps_run;
                es.peak_vram_dit_bytes = ss.peak_vram_bytes;
            }
            if (!write_f32_bin(save_lat_p, lat.data(), lat.size())) {
                std::fprintf(stderr, "[ERR] failed to save latent %s\n", save_lat_p.c_str());
                return 4;
            }
            {
                FditMinimaxH3VaeConfig vcfg{};
                fdit_minimax_h3_vae_default_config(&vcfg);
                vcfg.residency_mode = (mode == FDIT_H3_MODE_STREAM) ? FDIT_H3_MODE_STREAM : FDIT_H3_MODE_AUTO;
                FditMinimaxH3Vae* raw_vae = nullptr;
                int32_t rc = fdit_minimax_h3_vae_create(vae_p, &vcfg, &raw_vae);
                if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] vae_create rc=%d\n", rc); return 3; }
                std::unique_ptr<FditMinimaxH3Vae, VaeDel> vae(raw_vae);
                rc = fdit_minimax_h3_vae_decode_f32(vae.get(), lat.data(), lat_h, lat_w, 0,
                                                    nullptr, rgb.data(), nullptr);
                if (rc != FDIT_H3_OK) { std::fprintf(stderr, "[ERR] vae_decode rc=%d\n", rc); return 3; }
                FditMinimaxH3VaeStats vs{};
                fdit_minimax_h3_vae_get_stats(vae.get(), &vs);
                es.vae_load_ms = vs.load_ms;
                es.vae_decode_ms = vs.last_decode_ms;
                es.peak_vram_vae_bytes = vs.weights_vram_bytes + vs.streamer_vram_bytes + vs.peak_scratch_vram_bytes;
            }
            es.peak_vram_overall_bytes = std::max(es.peak_vram_refiner_bytes,
                                                  std::max(es.peak_vram_dit_bytes, es.peak_vram_vae_bytes));
            es.total_ms = es.refiner_load_ms + es.refiner_ms + es.dit_load_ms +
                          es.dit_sample_ms + es.vae_load_ms + es.vae_decode_ms;
            std::printf("Saved latent %s (%zu floats)\n", save_lat_p.c_str(), lat.size());
        }
        std::printf(
            "[GENERATE] %dx%d steps=%d attn=%s blk(res=%d,str=%d)\n"
            "  time_ms: ref_load=%.1f ref=%.1f dit_load=%.1f dit_sample=%.1f (%.1f ms/step) "
            "vae_load=%.1f vae=%.1f | TOTAL=%.1f ms (compute=%.1f ms)\n"
            "  peak_vram_MiB: ref=%.1f dit=%.1f vae=%.1f | OVERALL=%.1f MiB\n",
            es.out_width, es.out_height, es.steps_run,
            attn == FDIT_H3_ATTN_SAGE_INT8 ? "SAGE2" : "FA2",
            es.resident_blocks, es.streamed_blocks,
            es.refiner_load_ms, es.refiner_ms, es.dit_load_ms, es.dit_sample_ms,
            es.steps_run > 0 ? es.dit_sample_ms / es.steps_run : 0.0,
            es.vae_load_ms, es.vae_decode_ms, es.total_ms,
            es.refiner_ms + es.dit_sample_ms + es.vae_decode_ms,
            to_mib(es.peak_vram_refiner_bytes), to_mib(es.peak_vram_dit_bytes),
            to_mib(es.peak_vram_vae_bytes), to_mib(es.peak_vram_overall_bytes));
        if (!write_ppm_p6(out_p, W, H, rgb.data())) return 4;
        std::printf("Saved %s (%dx%d)\n", out_p, W, H);
        return 0;
    }

    std::fprintf(stderr, "[ERR] invalid args\n");
    return 1;
}
