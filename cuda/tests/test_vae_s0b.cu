// test_vae_s0b.cu — Ferrite-DiT Phase S0-b + 8K O(1) Streaming VAE silicon verification suite.
// Covers:
//   1. Native FLUX.2 VAE Encoder (f32 + u8, host + device ptrs, 1K single-tile & 832x1216 / 1152x1664
//      tiled Hann parity vs real PyTorch flux2-vae.safetensors / cached cand03_lat_*.bin, roundtrip PSNR).
//   2. 0-ms FP16 Linear Hann Decoder export (clamped vs rgb8 <= 1/255, unclamped HDR range preserved).
//   3. O(1) Constant-VRAM out-of-core row-strip streaming decode:
//      - 0-ULP bit-exact parity vs full-canvas Hann (sync_gn=1/0, clamped/unclamped, circular=1/0)
//      - Live TRUE 8K UHD (7680x4320, 33.2 MP) & 8K^2 (8192x8192, 67.1 MP) decode ms + peak GPU VRAM + host RAM.
//   4. Halo-wrap circular PBR mode (seamless top/bottom & left/right edge continuity + shift equivariance).
//   5. Invalid-arg rejection (zero sticky error), 2x repeat bit-exact determinism, [0,0,0] B VRAM leak.
#include "ferrite_dit_api.h"
#include "fdit_vae_ext.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

#define CK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s @ %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static int g_fails = 0;
#define EXPECT(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: " fmt "\n", ##__VA_ARGS__); \
        ++g_fails; \
    } \
} while (0)

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t x = static_cast<uint32_t>(u) << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((x >> 16) | 0x40u);
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

static inline float f16_to_f32(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

static inline uint16_t host_f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

static void cmp_bf16_vs_bf16(const uint16_t* a, const uint16_t* b, size_t n,
                             double& cos_out, double& rmse_out, double& max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double fa = bf16_to_f32(a[i]);
        double fb = bf16_to_f32(b[i]);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        double d = fa - fb;
        se += d * d;
        ma = std::max(ma, std::abs(d));
    }
    cos_out = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    rmse_out = std::sqrt(se / static_cast<double>(n));
    max_abs_out = ma;
}

static void cmp_bf16_vs_f32(const uint16_t* a, const float* b, size_t n,
                            double& cos_out, double& rmse_out, double& max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0, ma = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double fa = bf16_to_f32(a[i]);
        double fb = static_cast<double>(b[i]);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        double d = fa - fb;
        se += d * d;
        ma = std::max(ma, std::abs(d));
    }
    cos_out = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    rmse_out = std::sqrt(se / static_cast<double>(n));
    max_abs_out = ma;
}

static size_t vram_used_bytes() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return total_b - free_b;
}

struct StripCollector {
    int32_t expected_y = 0;
    int32_t expected_w = 0;
    int32_t calls = 0;
    bool order_ok = true;
    bool finite_ok = true;
    bool store_pixels = false;
    size_t nz_count = 0;
    double sum_abs = 0.0;
    float min_v = 1e30f, max_v = -1e30f;
    size_t peak_vram_b = 0;
    std::vector<float> buf;
};

static void emit_cb(int32_t y0, int32_t num_rows, int32_t width, const float* rgb_f32, void* user) {
    auto* sc = static_cast<StripCollector*>(user);
    ++sc->calls;
    if (y0 != sc->expected_y || num_rows <= 0 || width != sc->expected_w || rgb_f32 == nullptr) {
        sc->order_ok = false;
        return;
    }
    const size_t n = static_cast<size_t>(num_rows) * static_cast<size_t>(width) * 3u;
    if (sc->store_pixels) {
        memcpy(sc->buf.data() + static_cast<size_t>(y0) * static_cast<size_t>(width) * 3u,
               rgb_f32, n * sizeof(float));
    } else {
        // Sampled + full finiteness check to keep 8K callback overhead minimal
        for (size_t i = 0; i < n; ++i) {
            float v = rgb_f32[i];
            if (!std::isfinite(v)) { sc->finite_ok = false; break; }
            if (v != 0.0f) ++sc->nz_count;
            if ((i & 63u) == 0u) {
                sc->sum_abs += std::abs(v);
                if (v < sc->min_v) sc->min_v = v;
                if (v > sc->max_v) sc->max_v = v;
            }
        }
        size_t vu = vram_used_bytes();
        if (vu > sc->peak_vram_b) sc->peak_vram_b = vu;
    }
    sc->expected_y += num_rows;
}

static void make_periodic_latent(std::vector<uint16_t>& lat, int32_t lh, int32_t lw) {
    lat.resize(static_cast<size_t>(128) * static_cast<size_t>(lh) * static_cast<size_t>(lw));
    constexpr double k2Pi = 6.28318530717958647692;
    for (int32_t c = 0; c < 128; ++c) {
        double fx1 = 1.0 + (c % 3);
        double fy1 = 1.0 + ((c / 3) % 3);
        double ph = 0.37 * c;
        double amp = 0.65 * ((c & 1) ? 1.0 : -1.0);
        for (int32_t y = 0; y < lh; ++y) {
            double vy = k2Pi * static_cast<double>(y) / static_cast<double>(lh);
            for (int32_t x = 0; x < lw; ++x) {
                double vx = k2Pi * static_cast<double>(x) / static_cast<double>(lw);
                float v = static_cast<float>(amp * (std::sin(fx1 * vx + ph) * std::cos(fy1 * vy - 0.5 * ph)
                                                    + 0.4 * std::cos(2.0 * vx - 2.0 * vy + 0.13 * c)));
                lat[(static_cast<size_t>(c) * lh + y) * lw + x] = f32_to_bf16(v);
            }
        }
    }
}

static void edge_seam_metrics(const uint8_t* rgb, int32_t H, int32_t W,
                              double& lr_seam, double& lr_inner, double& tb_seam, double& tb_inner) {
    double slr = 0.0, ilr = 0.0, stb = 0.0, itb = 0.0;
    for (int32_t y = 0; y < H; ++y) {
        const uint8_t* r0 = rgb + (static_cast<size_t>(y) * W) * 3u;
        const uint8_t* r1 = rgb + (static_cast<size_t>(y) * W + (W - 1)) * 3u;
        const uint8_t* rm0 = rgb + (static_cast<size_t>(y) * W + (W / 2)) * 3u;
        const uint8_t* rm1 = rgb + (static_cast<size_t>(y) * W + (W / 2 + 1)) * 3u;
        for (int c = 0; c < 3; ++c) {
            slr += std::abs(static_cast<int>(r0[c]) - static_cast<int>(r1[c]));
            ilr += std::abs(static_cast<int>(rm0[c]) - static_cast<int>(rm1[c]));
        }
    }
    for (int32_t x = 0; x < W; ++x) {
        const uint8_t* t0 = rgb + static_cast<size_t>(x) * 3u;
        const uint8_t* b0 = rgb + (static_cast<size_t>(H - 1) * W + x) * 3u;
        const uint8_t* m0 = rgb + (static_cast<size_t>(H / 2) * W + x) * 3u;
        const uint8_t* m1 = rgb + (static_cast<size_t>(H / 2 + 1) * W + x) * 3u;
        for (int c = 0; c < 3; ++c) {
            stb += std::abs(static_cast<int>(t0[c]) - static_cast<int>(b0[c]));
            itb += std::abs(static_cast<int>(m0[c]) - static_cast<int>(m1[c]));
        }
    }
    lr_seam  = slr / (3.0 * H);
    lr_inner = ilr / (3.0 * H);
    tb_seam  = stb / (3.0 * W);
    tb_inner = itb / (3.0 * W);
}

int main(int argc, char** argv) {
    const std::string vae_path = (argc > 1) ? argv[1] : "/home/kari/ComfyUI/models/vae/flux2-vae.safetensors";
    const std::string ref_dir  = (argc > 2) ? argv[2] : "";
    const std::string cand_dir = "/home/kari/.cache/ferrite-dit/previews/cand03_hd";
    const bool run_8k = !(argc > 3 && std::string(argv[3]) == "--no-8k");

    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaFree(nullptr)); /* initialize CUDA context before leak baseline */

    // =========================================================================
    // 0. [0, 0, 0] B VRAM leak test across 3 full create->encode->decode->destroy cycles
    // =========================================================================
    {
        size_t base_vram = 0;
        long long deltas[3] = {0, 0, 0};
        std::vector<uint8_t> tiny_rgb(256u * 256u * 3u, 128u);
        std::vector<uint16_t> tiny_lat(128u * 16u * 16u, 0u);
        std::vector<uint16_t> tiny_f16(256u * 256u * 3u, 0u);
        for (int cyc = 0; cyc < 4; ++cyc) {
            FditFlux2Vae* v = nullptr;
            EXPECT(fdit_flux2_vae_create(vae_path.c_str(), &v) == 0 && v != nullptr, "leak create cyc=%d", cyc);
            EXPECT(fdit_flux2_vae_encode_u8(v, tiny_rgb.data(), 0, 256, 256, 64, 12, 0, 0.0f, 0, 0,
                                            tiny_lat.data(), 0, nullptr) == 0, "leak enc cyc=%d", cyc);
            EXPECT(fdit_flux2_vae_decode_hann_f16(v, tiny_lat.data(), 0, 16, 16, 64, 12, 0, 0.0f, 1, 0, 0,
                                                  tiny_f16.data(), nullptr) == 0, "leak dec cyc=%d", cyc);
            fdit_flux2_vae_destroy(v);
            CK_CUDA(cudaDeviceSynchronize());
            size_t cur = vram_used_bytes();
            if (cyc == 0) base_vram = cur;  /* cyc 0 warms one-time driver/cuBLASLt runtime cache */
            else deltas[cyc - 1] = static_cast<long long>(cur) - static_cast<long long>(base_vram);
        }
        printf("LEAK_CHECK_3_CYCLES deltas=[%lld, %lld, %lld] B (base=%.1f MiB)\n",
               deltas[0], deltas[1], deltas[2], static_cast<double>(base_vram) / (1024.0 * 1024.0));
        EXPECT(deltas[0] == 0 && deltas[1] == 0 && deltas[2] == 0,
               "VRAM leak detected: [%lld, %lld, %lld]", deltas[0], deltas[1], deltas[2]);
    }

    FditFlux2Vae* vae = nullptr;
    EXPECT(fdit_flux2_vae_create(vae_path.c_str(), &vae) == 0 && vae != nullptr, "vae create failed");
    if (!vae) return 1;
    FditFlux2VaeStats st{};
    fdit_flux2_vae_get_stats(vae, &st);
    printf("VAE_CREATE load_ms=%.1f dec_weights=%.2f MiB (encoder lazy=0 MiB)\n",
           st.load_ms, static_cast<double>(st.weights_vram_bytes) / (1024.0 * 1024.0));

    // Invalid-arg checks (must return < 0 with zero sticky CUDA error)
    {
        uint8_t dummy[16] = {};
        uint16_t dummy16[16] = {};
        float dummyf[16] = {};
        EXPECT(fdit_flux2_vae_encode_f32(nullptr, dummyf, 0, 256, 256, 64, 12, 0, 0.f, 0, 0, dummy16, 0, nullptr) < 0, "inv enc null");
        EXPECT(fdit_flux2_vae_encode_u8(vae, dummy, 0, 250, 256, 64, 12, 0, 0.f, 0, 0, dummy16, 0, nullptr) < 0, "inv enc not mult of 16");
        EXPECT(fdit_flux2_vae_encode_u8(vae, dummy, 0, 0, 256, 64, 12, 0, 0.f, 0, 0, dummy16, 0, nullptr) < 0, "inv enc h=0");
        EXPECT(fdit_flux2_vae_decode_hann_f16(vae, dummy16, 0, 0, 16, 64, 12, 0, 0.f, 1, 0, 0, dummy16, nullptr) < 0, "inv f16 h=0");
        EXPECT(fdit_flux2_vae_decode_hann_f16(vae, dummy16, 0, 16, 16, 64, 12, 0, 0.f, 1, 0, 0, nullptr, nullptr) < 0, "inv f16 out=null");
        EXPECT(fdit_flux2_vae_decode_strip_stream(vae, dummy16, 0, 16, 16, 64, 12, 0, 0.f, 1, 0, 0, nullptr, nullptr, nullptr) < 0, "inv stream cb=null");
        EXPECT(fdit_flux2_vae_decode_strip_stream(vae, dummy16, 0, 2049, 16, 64, 12, 0, 0.f, 1, 0, 0, emit_cb, nullptr, nullptr) < 0, "inv stream >32K");
        EXPECT(cudaGetLastError() == cudaSuccess, "sticky CUDA error after invalid-arg checks");
    }

    // =========================================================================
    // 1. Native FLUX.2 VAE Encoder Parity vs PyTorch & cached cand03_lat_*.bin
    // =========================================================================
    if (!ref_dir.empty()) {
        // 1a. 1024x1024 single-tile (f32 + u8 + device ptrs + 2x determinism + roundtrip PSNR)
        std::vector<uint8_t> rgb1k_u8, rgb1k_f32_b, pt1k_f32_b, pt1k_bf16_b;
        if (read_file_bytes(ref_dir + "/cand03_rgb_1024x1024.u8", rgb1k_u8) &&
            read_file_bytes(ref_dir + "/cand03_rgb_1024x1024.f32", rgb1k_f32_b) &&
            read_file_bytes(ref_dir + "/pt_lat_1024x1024.f32", pt1k_f32_b)) {
            const size_t nlat = 128u * 64u * 64u;
            std::vector<uint16_t> got_f32(nlat), got_f32_2(nlat), got_u8(nlat), got_dev(nlat);
            const float* f32p = reinterpret_cast<const float*>(rgb1k_f32_b.data());
            const float* ptp  = reinterpret_cast<const float*>(pt1k_f32_b.data());
            EXPECT(fdit_flux2_vae_encode_f32(vae, f32p, 0, 1024, 1024, 64, 12, 0, 0.f, 0, 0, got_f32.data(), 0, nullptr) == 0, "enc 1k f32");
            FditFlux2VaeExtStats es{};
            fdit_flux2_vae_get_ext_stats(vae, &es);
            double ms1 = es.encode_ms;
            EXPECT(fdit_flux2_vae_encode_f32(vae, f32p, 0, 1024, 1024, 64, 12, 0, 0.f, 0, 0, got_f32_2.data(), 0, nullptr) == 0, "enc 1k f32 r2");
            EXPECT(memcmp(got_f32.data(), got_f32_2.data(), nlat * 2u) == 0, "enc 1k determinism memcmp != 0");
            EXPECT(fdit_flux2_vae_encode_u8(vae, rgb1k_u8.data(), 0, 1024, 1024, 64, 12, 0, 0.f, 0, 0, got_u8.data(), 0, nullptr) == 0, "enc 1k u8");
            // Device-in -> Device-out check
            float* d_in = nullptr; uint16_t* d_out = nullptr;
            CK_CUDA(cudaMalloc(&d_in, rgb1k_f32_b.size()));
            CK_CUDA(cudaMalloc(&d_out, nlat * 2u));
            CK_CUDA(cudaMemcpy(d_in, f32p, rgb1k_f32_b.size(), cudaMemcpyHostToDevice));
            EXPECT(fdit_flux2_vae_encode_f32(vae, d_in, 1, 1024, 1024, 64, 12, 0, 0.f, 0, 0, d_out, 1, nullptr) == 0, "enc 1k dev");
            CK_CUDA(cudaDeviceSynchronize());
            CK_CUDA(cudaMemcpy(got_dev.data(), d_out, nlat * 2u, cudaMemcpyDeviceToHost));
            CK_CUDA(cudaFree(d_in)); CK_CUDA(cudaFree(d_out));
            EXPECT(memcmp(got_f32.data(), got_dev.data(), nlat * 2u) == 0, "enc 1k host vs dev mismatch");

            double c1, r1, m1, c2, r2, m2;
            cmp_bf16_vs_f32(got_f32.data(), ptp, nlat, c1, r1, m1);
            cmp_bf16_vs_f32(got_u8.data(),  ptp, nlat, c2, r2, m2);
            printf("ENC_PARITY 1024x1024_f32  vs PyTorch: cos=%.7f rmse=%.5f max=%.4f enc_ms=%.1f enc_w=%.2f MiB\n",
                   c1, r1, m1, ms1, static_cast<double>(es.enc_weights_vram_bytes) / (1024.0 * 1024.0));
            printf("ENC_PARITY 1024x1024_u8   vs PyTorch: cos=%.7f rmse=%.5f max=%.4f (determ=EXACT dev=EXACT)\n", c2, r2, m2);
            EXPECT(c1 >= 0.9999, "1k f32 cos %.7f < 0.9999", c1);
            EXPECT(c2 >= 0.9999, "1k u8 cos %.7f < 0.9999", c2);

            // Roundtrip encode -> decode PSNR + single-tile hann_f16 vs rgb8 check
            std::vector<uint8_t> dec_u8(1024u * 1024u * 3u);
            std::vector<uint16_t> dec_f16_c(1024u * 1024u * 3u), dec_f16_u(1024u * 1024u * 3u);
            EXPECT(fdit_flux2_vae_decode_hann_rgb8(vae, got_u8.data(), 0, 64, 64, 64, 12, 0, 0.f, dec_u8.data(), nullptr) == 0, "dec 1k u8");
            fdit_flux2_vae_get_stats(vae, &st);
            double u8_ms = st.decode_ms;
            EXPECT(fdit_flux2_vae_decode_hann_f16(vae, got_u8.data(), 0, 64, 64, 64, 12, 0, 0.f, 1, 0, 0, dec_f16_c.data(), nullptr) == 0, "dec 1k f16 clamp");
            fdit_flux2_vae_get_ext_stats(vae, &es);
            double f16_ms = es.decode_ms;
            EXPECT(fdit_flux2_vae_decode_hann_f16(vae, got_u8.data(), 0, 64, 64, 64, 12, 0, 0.f, 0, 0, 0, dec_f16_u.data(), nullptr) == 0, "dec 1k f16 unclamp");
            double mse = 0.0, f16_u8_max = 0.0;
            float umin = 1e30f, umax = -1e30f, cmin = 1e30f, cmax = -1e30f;
            for (size_t i = 0; i < dec_u8.size(); ++i) {
                double d = static_cast<double>(dec_u8[i]) - static_cast<double>(rgb1k_u8[i]);
                mse += d * d;
                float fc = f16_to_f32(dec_f16_c[i]);
                float fu = f16_to_f32(dec_f16_u[i]);
                cmin = std::min(cmin, fc); cmax = std::max(cmax, fc);
                umin = std::min(umin, fu); umax = std::max(umax, fu);
                f16_u8_max = std::max(f16_u8_max, std::abs(static_cast<double>(fc) - static_cast<double>(dec_u8[i]) / 255.0));
            }
            double psnr = 10.0 * std::log10((255.0 * 255.0) / std::max(mse / dec_u8.size(), 1e-12));
            printf("ROUNDTRIP_1K PSNR=%.2f dB | HANN_F16_1K u8_ms=%.1f f16_ms=%.1f max_err_vs_u8=%.6f (<=%.6f) clamp=[%.4f,%.4f] unclamp=[%.4f,%.4f]\n",
                   psnr, u8_ms, f16_ms, f16_u8_max, 1.0 / 255.0, cmin, cmax, umin, umax);
            EXPECT(psnr >= 30.0, "roundtrip PSNR %.2f < 30 dB", psnr);
            EXPECT(f16_u8_max <= (1.0 / 255.0), "1k f16 vs u8 err %.6f > 1/255", f16_u8_max);
            EXPECT(cmin >= 0.0f && cmax <= 1.0f, "clamped f16 out of [0,1]");
            EXPECT(umin < 0.0f || umax > 1.0f, "unclamped f16 showed no out-of-[0,1] HDR values");
        } else {
            fprintf(stderr, "WARN: 1024x1024 oracle missing in %s\n", ref_dir.c_str());
        }

        // 1b. Non-square 832x1216 (lat 76x52) & 1152x1664 (lat 104x72) vs cached cand03_lat_*.bin
        struct Case { const char* tag; int32_t w, h; };
        const Case cases[] = { {"832x1216", 832, 1216}, {"1152x1664", 1152, 1664} };
        for (const Case& cs : cases) {
            std::vector<uint8_t> rgb_b, ref_b;
            std::string rp = ref_dir + "/cand03_rgb_" + cs.tag + ".f32";
            std::string lp = cand_dir + "/cand03_lat_" + cs.tag + ".bin";
            if (!read_file_bytes(rp, rgb_b) || !read_file_bytes(lp, ref_b)) {
                printf("FAIL missing %s or %s\n", rp.c_str(), lp.c_str());
                ++g_fails;
                continue;
            }
            const int32_t lh = cs.h / 16, lw = cs.w / 16;
            const size_t nlat = static_cast<size_t>(128) * lh * lw;
            EXPECT(ref_b.size() == nlat * 2u, "unexpected ref size %zu", ref_b.size());
            std::vector<uint16_t> got_tiled(nlat);
            EXPECT(fdit_flux2_vae_encode_f32(vae, reinterpret_cast<const float*>(rgb_b.data()), 0,
                                             cs.h, cs.w, 64, 12, 0, 0.f, 0, 0,
                                             got_tiled.data(), 0, nullptr) == 0, "enc tiled %s", cs.tag);
            FditFlux2VaeExtStats es{};
            fdit_flux2_vae_get_ext_stats(vae, &es);
            double cc, rr, mm;
            cmp_bf16_vs_bf16(got_tiled.data(), reinterpret_cast<const uint16_t*>(ref_b.data()), nlat, cc, rr, mm);
            printf("ENC_PARITY %-9s tiled (%dx%d) vs cand03_lat_%s.bin: cos=%.7f rmse=%.5f max=%.4f ms=%.1f\n",
                   cs.tag, es.tiles_x, es.tiles_y, cs.tag, cc, rr, mm, es.encode_ms);
            EXPECT(cc >= 0.997, "%s tiled vs ComfyUI truncated-tail bin cos %.7f < 0.997", cs.tag, cc);
            // Compare tiled (same Hann tile grid) against PyTorch flux2-vae.safetensors Hann-tiled oracle
            std::vector<uint8_t> pth_b;
            if (read_file_bytes(ref_dir + "/pt_lat_" + cs.tag + "_hann.f32", pth_b)) {
                double ch, rh, mh;
                cmp_bf16_vs_f32(got_tiled.data(), reinterpret_cast<const float*>(pth_b.data()), nlat, ch, rh, mh);
                printf("ENC_PARITY %-9s tiled (%dx%d) vs pt_lat_%s_hann:   cos=%.7f rmse=%.5f max=%.4f\n",
                       cs.tag, es.tiles_x, es.tiles_y, cs.tag, ch, rh, mh);
                EXPECT(ch >= 0.9999, "%s tiled vs PT Hann oracle cos %.7f < 0.9999", cs.tag, ch);
            }
            // Compare single-shot untiled AND sync_gn=1 tiled against true untiled PyTorch encode()
            std::vector<uint8_t> pt_b;
            if (read_file_bytes(ref_dir + "/pt_lat_" + cs.tag + ".f32", pt_b)) {
                const float* ptf = reinterpret_cast<const float*>(pt_b.data());
                std::vector<uint16_t> got_sgn(nlat);
                EXPECT(fdit_flux2_vae_encode_f32(vae, reinterpret_cast<const float*>(rgb_b.data()), 0,
                                                 cs.h, cs.w, 64, 12, 1, 0.5f, 0, 0,
                                                 got_sgn.data(), 0, nullptr) == 0, "enc tiled sync_gn %s", cs.tag);
                double csgn, rsgn, msgn, cb, rb, mb;
                cmp_bf16_vs_f32(got_sgn.data(), ptf, nlat, csgn, rsgn, msgn);
                cmp_bf16_vs_f32(reinterpret_cast<const uint16_t*>(ref_b.data()), ptf, nlat, cb, rb, mb);
                printf("ENC_PARITY %-9s tiled sgn=1 vs pt_untiled:         cos=%.7f (ComfyUI bin vs pt_untiled=%.7f)\n",
                       cs.tag, csgn, cb);
                std::vector<uint16_t> got_full(nlat);
                const int32_t big_tile = std::max(lh, lw);
                EXPECT(fdit_flux2_vae_encode_f32(vae, reinterpret_cast<const float*>(rgb_b.data()), 0,
                                                 cs.h, cs.w, big_tile, 12, 0, 0.f, 0, 0,
                                                 got_full.data(), 0, nullptr) == 0, "enc full %s", cs.tag);
                double cf, rf, mf;
                cmp_bf16_vs_f32(got_full.data(), ptf, nlat, cf, rf, mf);
                printf("ENC_PARITY %-9s untiled     vs pt_lat_%s.f32:     cos=%.7f rmse=%.5f max=%.4f\n",
                       cs.tag, cs.tag, cf, rf, mf);
                EXPECT(cf >= 0.9999, "%s untiled cos %.7f < 0.9999", cs.tag, cf);
            }
        }
    }

    // Verify unload_encoder reclaims encoder weight VRAM before 8K decode!
    {
        size_t before = vram_used_bytes();
        fdit_flux2_vae_unload_encoder(vae);
        size_t after = vram_used_bytes();
        FditFlux2VaeExtStats es{};
        fdit_flux2_vae_get_ext_stats(vae, &es);
        printf("UNLOAD_ENCODER freed=%.2f MiB encoder_loaded=%d\n",
               static_cast<double>(before > after ? before - after : 0) / (1024.0 * 1024.0), es.encoder_loaded);
        EXPECT(es.encoder_loaded == 0 && before > after + (50ULL << 20), "encoder unload did not free ~69 MiB");
    }

    // =========================================================================
    // 2 & 3a. Multi-tile 1152x1664: hann_f16 vs rgb8 + strip_stream BIT-EXACT check
    // =========================================================================
    {
        std::vector<uint8_t> lat_b;
        const int32_t lh = 104, lw = 72, H = lh * 16, W = lw * 16;
        if (!read_file_bytes(cand_dir + "/cand03_lat_1152x1664.bin", lat_b)) {
            std::vector<uint16_t> syn; make_periodic_latent(syn, lh, lw);
            lat_b.resize(syn.size() * 2u); memcpy(lat_b.data(), syn.data(), lat_b.size());
        }
        const size_t np3 = static_cast<size_t>(H) * W * 3u;
        std::vector<uint8_t> u8_ref(np3);
        std::vector<uint16_t> f16_ref(np3), f16_ref2(np3), f16_unc(np3);
        EXPECT(fdit_flux2_vae_decode_hann_rgb8(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, u8_ref.data(), nullptr) == 0, "mt u8");
        fdit_flux2_vae_get_stats(vae, &st);
        double u8_ms = st.decode_ms;
        EXPECT(fdit_flux2_vae_decode_hann_f16(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 0, 0, f16_ref.data(), nullptr) == 0, "mt f16");
        FditFlux2VaeExtStats es{};
        fdit_flux2_vae_get_ext_stats(vae, &es);
        double f16_ms = es.decode_ms;
        EXPECT(fdit_flux2_vae_decode_hann_f16(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 0, 0, f16_ref2.data(), nullptr) == 0, "mt f16 r2");
        EXPECT(memcmp(f16_ref.data(), f16_ref2.data(), np3 * 2u) == 0, "mt f16 determinism != 0");
        EXPECT(fdit_flux2_vae_decode_hann_f16(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, 0, 0, 0, f16_unc.data(), nullptr) == 0, "mt f16 unc");

        double max_err_u8 = 0.0;
        for (size_t i = 0; i < np3; ++i) {
            max_err_u8 = std::max(max_err_u8, std::abs(static_cast<double>(f16_to_f32(f16_ref[i])) - static_cast<double>(u8_ref[i]) / 255.0));
        }
        EXPECT(max_err_u8 <= (1.0 / 255.0), "mt f16 vs u8 max_err=%.6f > 1/255", max_err_u8);

        // Strip stream (linear, sync_gn=1, clamped AND unclamped) -> convert to f16 & compare BIT-EXACT (0 diff!)
        for (int cl : {1, 0}) {
            StripCollector sc; sc.expected_w = W; sc.store_pixels = true; sc.buf.resize(np3);
            EXPECT(fdit_flux2_vae_decode_strip_stream(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, cl, 0, 0,
                                                      emit_cb, &sc, nullptr) == 0, "stream linear cl=%d", cl);
            EXPECT(sc.order_ok && sc.expected_y == H, "stream linear row order bad y=%d/%d", sc.expected_y, H);
            size_t bit_diffs = 0;
            const uint16_t* ref16 = cl ? f16_ref.data() : f16_unc.data();
            for (size_t i = 0; i < np3; ++i) {
                if (host_f32_to_f16(sc.buf[i]) != ref16[i]) ++bit_diffs;
            }
            printf("STREAM_PARITY 1152x1664 linear cl=%d sync_gn=1: calls=%d bit_diffs=%zu (EXACT=%s) u8_ms=%.1f f16_ms=%.1f f16_vs_u8=%.6f\n",
                   cl, sc.calls, bit_diffs, bit_diffs == 0 ? "YES" : "NO", u8_ms, f16_ms, max_err_u8);
            EXPECT(bit_diffs == 0, "stream linear cl=%d bit_diffs=%zu != 0", cl, bit_diffs);
        }

        // Strip stream with circular_x=1, circular_y=1 -> 0-ULP BIT-EXACT vs full-canvas circular f16!
        {
            std::vector<uint16_t> cf16(np3);
            EXPECT(fdit_flux2_vae_decode_hann_f16(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 1, 1, cf16.data(), nullptr) == 0, "circ f16");
            StripCollector sc; sc.expected_w = W; sc.store_pixels = true; sc.buf.resize(np3);
            EXPECT(fdit_flux2_vae_decode_strip_stream(vae, lat_b.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 1, 1,
                                                      emit_cb, &sc, nullptr) == 0, "stream circ");
            EXPECT(sc.order_ok && sc.expected_y == H, "stream circ row order bad y=%d/%d", sc.expected_y, H);
            size_t bit_diffs = 0;
            for (size_t i = 0; i < np3; ++i) {
                if (host_f32_to_f16(sc.buf[i]) != cf16[i]) ++bit_diffs;
            }
            printf("STREAM_PARITY 1152x1664 circular=(1,1) sync_gn=1: calls=%d bit_diffs=%zu (EXACT=%s)\n",
                   sc.calls, bit_diffs, bit_diffs == 0 ? "YES" : "NO");
            EXPECT(bit_diffs == 0, "stream circ bit_diffs=%zu != 0", bit_diffs);
        }

        // Strip stream circular_y=1 with large overlap (ov=30 >= tile/2=24 -> multiple wrapping tile-rows!)
        {
            const int32_t mlh = 56, mlw = 32, mH = mlh * 16, mW = mlw * 16;
            const size_t mnp3 = static_cast<size_t>(mH) * mW * 3u;
            std::vector<uint16_t> mlat; make_periodic_latent(mlat, mlh, mlw);
            std::vector<uint16_t> mf16(mnp3);
            EXPECT(fdit_flux2_vae_decode_hann_f16(vae, mlat.data(), 0, mlh, mlw, 48, 30, 0, 0.f, 1, 1, 1, mf16.data(), nullptr) == 0, "circ multiwrap f16");
            StripCollector sc; sc.expected_w = mW; sc.store_pixels = true; sc.buf.resize(mnp3);
            EXPECT(fdit_flux2_vae_decode_strip_stream(vae, mlat.data(), 0, mlh, mlw, 48, 30, 0, 0.f, 1, 1, 1,
                                                      emit_cb, &sc, nullptr) == 0, "stream circ multiwrap");
            EXPECT(sc.order_ok && sc.expected_y == mH, "stream circ multiwrap row order bad y=%d/%d", sc.expected_y, mH);
            size_t bit_diffs = 0;
            for (size_t i = 0; i < mnp3; ++i) {
                if (host_f32_to_f16(sc.buf[i]) != mf16[i]) ++bit_diffs;
            }
            printf("STREAM_PARITY 512x896   circular=(1,1) ov=30/48: calls=%d bit_diffs=%zu (EXACT=%s)\n",
                   sc.calls, bit_diffs, bit_diffs == 0 ? "YES" : "NO");
            EXPECT(bit_diffs == 0, "stream circ multiwrap bit_diffs=%zu != 0", bit_diffs);
        }
    }

    // =========================================================================
    // 4. Halo-Wrap Circular PBR Mode: edge seam continuity + shift equivariance
    // =========================================================================
    {
        const int32_t lh = 64, lw = 64, H = lh * 16, W = lw * 16; /* 1024x1024 seamless PBR */
        std::vector<uint16_t> plat, plat_shift;
        make_periodic_latent(plat, lh, lw);
        plat_shift.resize(plat.size());
        const int32_t sy = 19, sx = 23;
        for (int32_t c = 0; c < 128; ++c) {
            for (int32_t y = 0; y < lh; ++y) {
                for (int32_t x = 0; x < lw; ++x) {
                    plat_shift[(static_cast<size_t>(c) * lh + ((y + sy) % lh)) * lw + ((x + sx) % lw)] =
                        plat[(static_cast<size_t>(c) * lh + y) * lw + x];
                }
            }
        }
        std::vector<uint8_t> img_lin(static_cast<size_t>(H) * W * 3u);
        std::vector<uint8_t> img_cir(static_cast<size_t>(H) * W * 3u);
        std::vector<uint8_t> img_cir_s(static_cast<size_t>(H) * W * 3u);
        EXPECT(fdit_flux2_vae_decode_hann_rgb8_ext(vae, plat.data(), 0, lh, lw, 48, 12, 1, 0.5f, 0, 0, img_lin.data(), nullptr) == 0, "pbr lin");
        EXPECT(fdit_flux2_vae_decode_hann_rgb8_ext(vae, plat.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 1, img_cir.data(), nullptr) == 0, "pbr cir");
        EXPECT(fdit_flux2_vae_decode_hann_rgb8_ext(vae, plat_shift.data(), 0, lh, lw, 48, 12, 1, 0.5f, 1, 1, img_cir_s.data(), nullptr) == 0, "pbr cir shift");

        double l_lrs, l_lri, l_tbs, l_tbi;
        double c_lrs, c_lri, c_tbs, c_tbi;
        edge_seam_metrics(img_lin.data(), H, W, l_lrs, l_lri, l_tbs, l_tbi);
        edge_seam_metrics(img_cir.data(), H, W, c_lrs, c_lri, c_tbs, c_tbi);
        // Compare seam column x=0 & x=W-1 against their rolled interior counterparts in img_cir_s
        double seam_eq_err = 0.0;
        for (int32_t y = 0; y < H; ++y) {
            int32_t ys = (y + sy * 16) % H;
            int32_t xs0 = (0 + sx * 16) % W;
            for (int c = 0; c < 3; ++c) {
                seam_eq_err += std::abs(
                    static_cast<int>(img_cir[(static_cast<size_t>(y) * W) * 3u + c]) -
                    static_cast<int>(img_cir_s[(static_cast<size_t>(ys) * W + xs0) * 3u + c]));
            }
        }
        seam_eq_err /= (3.0 * H);
        printf("CIRCULAR_PBR 1024x1024 | linear seam LR=%.2f (in=%.2f) TB=%.2f (in=%.2f) | circular seam LR=%.2f (in=%.2f) TB=%.2f (in=%.2f) | roll_eq_mae=%.2f/255\n",
               l_lrs, l_lri, l_tbs, l_tbi, c_lrs, c_lri, c_tbs, c_tbi, seam_eq_err);
        EXPECT(c_lrs <= l_lrs && c_tbs <= l_tbs, "circular seam not cleaner than linear");
        EXPECT(c_lrs <= c_lri * 2.5 + 1.5 && c_tbs <= c_tbi * 2.5 + 1.5, "circular seam discontinuity too high");
        EXPECT(seam_eq_err <= 2.5, "circular shift equivariance MAE %.2f > 2.5/255", seam_eq_err);

        // Also test single-tile wrapped halo case (512x512, lat=32, tile=64, ov=12 -> 32+24=56 <= 64)
        std::vector<uint16_t> plat512; make_periodic_latent(plat512, 32, 32);
        std::vector<uint8_t> i512(512u * 512u * 3u);
        EXPECT(fdit_flux2_vae_decode_hann_rgb8_ext(vae, plat512.data(), 0, 32, 32, 64, 12, 0, 0.f, 1, 1, i512.data(), nullptr) == 0, "pbr 512 single-halo");
        double s_lr, i_lr, s_tb, i_tb;
        edge_seam_metrics(i512.data(), 512, 512, s_lr, i_lr, s_tb, i_tb);
        printf("CIRCULAR_PBR 512x512 single-halo | seam LR=%.2f (in=%.2f) TB=%.2f (in=%.2f)\n", s_lr, i_lr, s_tb, i_tb);
        EXPECT(s_lr <= i_lr * 2.5 + 1.5 && s_tb <= i_tb * 2.5 + 1.5, "512 single-halo seam too high");

        // Circular encode shift-equivariance check (512x512 single-halo & tiled 1024x1024)
        std::vector<uint8_t> i512_s(512u * 512u * 3u);
        for (int32_t y = 0; y < 512; ++y) {
            int32_t ys = (y + 128) & 511;
            for (int32_t x = 0; x < 512; ++x) {
                int32_t xs = (x + 128) & 511;
                const uint8_t* sp = &i512[(static_cast<size_t>(y) * 512u + x) * 3u];
                uint8_t* dp = &i512_s[(static_cast<size_t>(ys) * 512u + xs) * 3u];
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
            }
        }
        std::vector<uint16_t> el(128u * 32u * 32u), els(128u * 32u * 32u), el_roll(128u * 32u * 32u);
        EXPECT(fdit_flux2_vae_encode_u8(vae, i512.data(), 0, 512, 512, 64, 12, 0, 0.f, 1, 1, el.data(), 0, nullptr) == 0, "enc cir 512");
        EXPECT(fdit_flux2_vae_encode_u8(vae, i512_s.data(), 0, 512, 512, 64, 12, 0, 0.f, 1, 1, els.data(), 0, nullptr) == 0, "enc cir 512 shift");
        for (int32_t c = 0; c < 128; ++c)
            for (int32_t y = 0; y < 32; ++y)
                for (int32_t x = 0; x < 32; ++x)
                    el_roll[(static_cast<size_t>(c) * 32u + ((y + 8) & 31)) * 32u + ((x + 8) & 31)] =
                        el[(static_cast<size_t>(c) * 32u + y) * 32u + x];
        double ce_cos = 0, ce_rmse = 0, ce_max = 0;
        cmp_bf16_vs_bf16(el_roll.data(), els.data(), el.size(), ce_cos, ce_rmse, ce_max);
        printf("CIRCULAR_ENCODE 512x512 single-halo | shift_equiv cos=%.6f rmse=%.5f\n", ce_cos, ce_rmse);
        EXPECT(ce_cos >= 0.999, "circular encode shift equiv cos %.6f < 0.999", ce_cos);
    }

    // Re-create fresh decode-only VAE to get exact clean 8K VRAM measurement (decoder weights only!)
    fdit_flux2_vae_destroy(vae);
    vae = nullptr;
    CK_CUDA(cudaDeviceSynchronize());

    // =========================================================================
    // 5. LIVE TRUE 8K UHD (7680x4320) & 8K^2 (8192x8192) O(1) Streaming Decode Proof!
    // =========================================================================
    if (run_8k) {
        size_t idle_vram = vram_used_bytes();
        EXPECT(fdit_flux2_vae_create(vae_path.c_str(), &vae) == 0 && vae != nullptr, "8k vae create");
        struct Res8K { const char* name; int32_t w, h, tile, ov; };
        const Res8K jobs[] = {
            {"8K_UHD_7680x4320", 7680, 4320, 64, 12},
            {"8K_SQ_8192x8192",  8192, 8192, 64, 12},
        };
        for (const Res8K& jb : jobs) {
            const int32_t lh = jb.h / 16, lw = jb.w / 16;
            const size_t nlat = static_cast<size_t>(128) * static_cast<size_t>(lh) * static_cast<size_t>(lw);
            std::vector<uint16_t> h_lat(nlat);
            // Smooth non-zero deterministic pattern (fast init)
            for (int32_t c = 0; c < 128; ++c) {
                uint16_t v0 = f32_to_bf16(0.25f * std::sin(0.17f * c));
                uint16_t v1 = f32_to_bf16(-0.25f * std::cos(0.23f * c));
                uint16_t* pl = h_lat.data() + static_cast<size_t>(c) * lh * lw;
                for (int32_t y = 0; y < lh; ++y) {
                    uint16_t vv = ((y ^ c) & 1) ? v0 : v1;
                    uint16_t* row = pl + static_cast<size_t>(y) * lw;
                    for (int32_t x = 0; x < lw; ++x) row[x] = ((x & 8) != 0) ? vv : v0;
                }
            }
            StripCollector sc;
            sc.expected_w = jb.w;
            sc.store_pixels = false;
            sc.peak_vram_b = vram_used_bytes();
            int32_t rc = fdit_flux2_vae_decode_strip_stream(
                vae, h_lat.data(), 0, lh, lw, jb.tile, jb.ov, /*sync_gn=*/1, 0.5f,
                /*clamp_01=*/1, 0, 0, emit_cb, &sc, nullptr);
            EXPECT(rc == 0, "%s decode failed rc=%d", jb.name, rc);
            size_t end_vram = vram_used_bytes();
            if (end_vram > sc.peak_vram_b) sc.peak_vram_b = end_vram;
            FditFlux2VaeStats vst{};
            FditFlux2VaeExtStats est{};
            fdit_flux2_vae_get_stats(vae, &vst);
            fdit_flux2_vae_get_ext_stats(vae, &est);
            double vae_alloc_gib = static_cast<double>(vst.weights_vram_bytes + vst.scratch_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
            double delta_gib = static_cast<double>(sc.peak_vram_b > idle_vram ? sc.peak_vram_b - idle_vram : 0) / (1024.0 * 1024.0 * 1024.0);
            double host_strip_mib = static_cast<double>(est.peak_strip_host_bytes) / (1024.0 * 1024.0);
            printf("STREAM_8K %-16s tiles=%dx%d (%d) sync_gn=%d decode_ms=%.1f vae_vram=%.3f GiB peak_delta_vram=%.3f GiB host_strip=%.1f MiB calls=%d rows=%d/%d fin=%d nz=%zu\n",
                   jb.name, est.tiles_x, est.tiles_y, est.tiles_x * est.tiles_y, vst.sync_groupnorm,
                   est.decode_ms, vae_alloc_gib, delta_gib, host_strip_mib,
                   sc.calls, sc.expected_y, jb.h, (int)sc.finite_ok, sc.nz_count);
            EXPECT(sc.order_ok && sc.expected_y == jb.h && sc.finite_ok && sc.nz_count > 0, "%s output invalid", jb.name);
            EXPECT(vae_alloc_gib <= 1.05, "%s vae_vram %.3f GiB > 1.05 GiB", jb.name, vae_alloc_gib);
        }
        fdit_flux2_vae_destroy(vae);
        vae = nullptr;
    }

    CK_CUDA(cudaDeviceSynchronize());
    if (g_fails == 0) {
        printf("VAE_S0B_ALL_PASS\n");
        return 0;
    }
    printf("VAE_S0B_FAILS=%d\n", g_fails);
    return 1;
}
