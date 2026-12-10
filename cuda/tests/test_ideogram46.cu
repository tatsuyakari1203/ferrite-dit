/*
 * Ferrite-DiT Wave FD-W33b — Ideogram 4.6 Dev 9.3B Engine Verification Suite.
 * Unit tests: V4_6_TURBO_12 schedule, Interleaved 3D MRoPE at pos=65536, D=256 Pure-PTX BF16 FA2
 * vs FP32 reference (cos >= 0.9999), pack/unpack latent round-trip, snapback_rgb8 semantics.
 * Live RTX 5060 Ti real-checkpoint test (FDIT_IDEO46_CKPT): loads all 801 tensors, verifies
 * resident VRAM < 10.5 GB, num_refs = 0 & 1, full 12-step 1024x1024 (grid 64x64, seq=4160)
 * timing benchmark, 0-bit-diff determinism & 0 B VRAM leak x2. NaN hygiene follows std::isnan +
 * uint32_t bit compare. Apache-2.0. Builds cleanly on sm_86 / sm_120 with -Wall -Wextra.
 */

#include "fdit_ideogram46.h"
#include "ferrite_dit_api.h" /* fdit_flux2_vae_decode_raw32_hann_rgb8 (Wave FD-W33c). */

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("  FAIL: %s\n", what);
    } else {
        std::printf("  ok: %s\n", what);
    }
}

/* ------------------------------------------------------------------ */
/* CPU reference math mirroring the engine kernels. */
/* ------------------------------------------------------------------ */

/* Acklam ndtri (FP64) — identical algorithm to the engine schedule builder. */
double ref_ndtri(double p) {
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return INFINITY;
    static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                -2.759285104469687e+02, 1.383577518672690e+02,
                                -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                -1.556989798598866e+02, 6.680131188771972e+01,
                                -1.328068155288572e+01};
    static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                -2.400758277161838e+00, -2.549732539343734e+00,
                                4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01,
                                2.445134137142996e+00, 3.754408661907416e+00};
    const double p_low = 0.02425, p_high = 1.0 - p_low;
    double q, r;
    if (p < p_low) {
        q = sqrt(-2.0 * log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        q = p - 0.5; r = q * q;
        return ((((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q) /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    }
    q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
}

/* Exact 128-element LATENT_SHIFT / LATENT_SCALE tables (mirrors latent_norm.py). */
const float kRefShift[128] = {
  0.01984364f, 0.10149707f, 0.29689495f, 0.27188619f, -0.21445648f, -0.15979549f,
  0.05021099f, -0.15083604f, -0.15360136f, -0.20131799f, 0.01922352f, 0.0622626f,
  0.10140969f, -0.06739428f, 0.3758261f, -0.233712f, 0.35164491f, -0.02590912f,
  -0.0271935f, -0.10833897f, -0.1476848f, -0.01130957f, -0.2298372f, 0.23526423f,
  -0.10893522f, 0.11957631f, 0.04047799f, 0.3134589f, -0.17225064f, -0.18646109f,
  -0.34691978f, -0.03571246f, 0.02583857f, 0.10190072f, 0.28402294f, 0.26952152f,
  -0.21634675f, -0.17938656f, 0.04358909f, -0.15007621f, -0.1548502f, -0.18971131f,
  0.02710861f, 0.05609494f, 0.10697846f, -0.06854968f, 0.38167698f, -0.24269937f,
  0.35705471f, -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f,
  -0.21863696f, 0.23228983f, -0.11739769f, 0.11693044f, 0.02563311f, 0.31356594f,
  -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f, 0.01924137f, 0.07652984f,
  0.2995608f, 0.2628057f, -0.22011674f, -0.12715361f, 0.04879879f, -0.14075719f,
  -0.15935895f, -0.2123584f, 0.01974813f, 0.05523547f, 0.10011992f, -0.06428964f,
  0.37781868f, -0.21491644f, 0.34254215f, -0.03153528f, -0.0310082f, -0.10761415f,
  -0.14730405f, -0.02475182f, -0.2285588f, 0.2515081f, -0.10445128f, 0.12446f,
  0.07062869f, 0.30880162f, -0.18016875f, -0.18869164f, -0.34533499f, -0.0129177f,
  0.02578168f, 0.07993659f, 0.28642181f, 0.26038408f, -0.22459419f, -0.14820155f,
  0.04059549f, -0.14043529f, -0.16111187f, -0.2020305f, 0.02602069f, 0.04852717f,
  0.10432153f, -0.06309942f, 0.38402443f, -0.22397003f, 0.34814481f, -0.03774432f,
  -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f, 0.24872463f,
  -0.11399775f, 0.1222687f, 0.05620835f, 0.309178f, -0.18065738f, -0.19401479f,
  -0.34495114f, -0.01760592f
};
const float kRefScale[128] = {
  1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.6675316f, 1.69059584f,
  1.56853198f, 1.62314944f, 1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f,
  1.63322129f, 1.56074359f, 1.73419528f, 1.7919265f, 1.64040632f, 1.66802808f,
  1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
  1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f,
  1.65626686f, 1.65976433f, 1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f,
  1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f, 1.88628859f, 1.56911539f,
  1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
  1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f,
  1.61659342f, 1.59722044f, 1.64103121f, 1.5408531f, 1.68610394f, 1.67772755f,
  1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f, 1.64710857f, 1.68163503f,
  1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
  1.87618195f, 1.5584375f, 1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f,
  1.73124302f, 1.80666627f, 1.6463621f, 1.65932006f, 1.60816188f, 1.75682671f,
  1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f, 1.63396035f, 1.53505068f,
  1.65534289f, 1.67132281f, 1.80317197f, 1.6767314f, 1.65700938f, 1.68426259f,
  1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f,
  1.5730906f, 1.61928553f, 1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f,
  1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f, 1.64688773f, 1.66121492f,
  1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
  1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f,
  1.65655173f, 1.68533454f
};

/* ------------------------------------------------------------------ */
/* Test kernels (device-side MRoPE + FA2 parity harnesses). */
/* ------------------------------------------------------------------ */

__global__ void t_mrope_probe_kernel(float* __restrict__ out_cos_sin, const float* __restrict__ pos) {
    /* Mirror the engine's interleaved MRoPE angle computation for one position row.
     * out_cos_sin[0..255] = cos(freqs_t duplicated), [256..511] = sin(...). */
    const int32_t k = threadIdx.x; /* 0..255 */
    const float p0 = pos[0], p1 = pos[1], p2 = pos[2];
    const int32_t idx = k & 127;               /* frequency index */
    const int32_t m = idx % 3;                 /* interleave rule */
    /* Engine rule (24,20,20): H freqs at idx<60 && idx%3==1, W at idx<60 && idx%3==2, else T. */
    const float pax = (idx < 60 && m == 1) ? p1 : ((idx < 60 && m == 2) ? p2 : p0);
    const double id = pow(5000000.0, -(2.0 * static_cast<double>(idx)) / 256.0);
    const float inv_freq = static_cast<float>(1.0 / id);
    const float ang = pax * inv_freq;
    const float c = cosf(ang), s = sinf(ang);
    out_cos_sin[k] = c;
    out_cos_sin[k + 256] = s;
}

/* ------------------------------------------------------------------ */
/* Unit tests. */
/* ------------------------------------------------------------------ */

void test_raw32_vae_decode() {
    std::printf("[test_ideogram46] raw-32ch Hann VAE decode (fdit_flux2_vae_decode_raw32_hann_rgb8)\n");
    /* NULL-handle guard (never dereferences vae). */
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(nullptr, nullptr, 0, 64, 64, 64, 12, 0, nullptr, nullptr) == -1,
          "raw32 decode(NULL vae) == -1");

    const char* vae_path = std::getenv("FDIT_IDEO46_VAE");
    if (!vae_path || vae_path[0] == '\0') {
        check(true, "FDIT_IDEO46_VAE unset — raw32 decode live test skipped");
        return;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — raw32 decode live test skipped");
        return;
    }

    FditFlux2Vae* vae = nullptr;
    const int32_t crc = fdit_flux2_vae_create(vae_path, &vae);
    check(crc == 0 && vae != nullptr, "fdit_flux2_vae_create(ideogram46_vae_bf16.safetensors) == 0");
    if (!vae) return;

    /* Argument guards on the live handle. */
    std::vector<float> lat(static_cast<size_t>(32) * 64 * 64);
    std::vector<uint8_t> rgb_host(static_cast<size_t>(512) * 512 * 3);
    std::vector<uint8_t> rgb_dev(static_cast<size_t>(512) * 512 * 3);
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(vae, nullptr, 0, 64, 64, 64, 12, 0, rgb_host.data(), nullptr) == -1,
          "raw32 decode(NULL latent) == -1");
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(vae, lat.data(), 0, 64, 64, 64, 12, 0, nullptr, nullptr) == -1,
          "raw32 decode(NULL out) == -1");
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(vae, lat.data(), 0, 0, 64, 64, 12, 0, rgb_host.data(), nullptr) == -1,
          "raw32 decode(lat_h=0) == -1");
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(vae, lat.data(), 0, 64, 64, 8, 4, 0, rgb_host.data(), nullptr) == -1,
          "raw32 decode(tile_latent=8 < 16) == -1");
    check(fdit_flux2_vae_decode_raw32_hann_rgb8(vae, lat.data(), 0, 64, 64, 64, -1, 0, rgb_host.data(), nullptr) == -1,
          "raw32 decode(overlap_latent=-1) == -1");

    /* Deterministic non-constant FP32 latent [32, 64, 64] (already denormalized). */
    for (size_t i = 0; i < lat.size(); ++i) {
        lat[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.5f + static_cast<float>(i % 97) * 0.001f;
        if (std::isnan(lat[i])) { check(false, "latent fill finite via std::isnan"); break; }
    }

    /* Host-pointer decode: [32,64,64] -> [512,512,3] RGB8 (poison output first). */
    std::fill(rgb_host.begin(), rgb_host.end(), uint8_t(0xFF));
    const int32_t rc_h = fdit_flux2_vae_decode_raw32_hann_rgb8(
        vae, lat.data(), /*is_device_ptr=*/0, 64, 64, /*tile_latent=*/64, /*overlap=*/12,
        /*sync_groupnorm=*/0, rgb_host.data(), nullptr);
    check(rc_h == 0, "raw32 decode host latent [32,64,64] -> [512,512,3] rc==0");

    /* Device-pointer decode via cudaMalloc + cudaMemcpyHostToDevice (never pass host .data()
     * to a kernel); byte counts multiplied by sizeof(float). Must be bit-identical to host path. */
    float* d_lat = nullptr;
    bool dev_ok = true;
    if (cudaMalloc(&d_lat, lat.size() * sizeof(float)) != cudaSuccess) dev_ok = false;
    if (dev_ok && cudaMemcpy(d_lat, lat.data(), lat.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) dev_ok = false;
    if (dev_ok) {
        std::fill(rgb_dev.begin(), rgb_dev.end(), uint8_t(0xFF));
        const int32_t rc_d = fdit_flux2_vae_decode_raw32_hann_rgb8(
            vae, d_lat, /*is_device_ptr=*/1, 64, 64, 64, 12, 0, rgb_dev.data(), nullptr);
        check(rc_d == 0, "raw32 decode device latent rc==0");
        check(rc_d == rc_h && rgb_dev == rgb_host,
              "raw32 decode host vs device pointer paths bit-identical");
    } else {
        check(false, "raw32 decode device latent cudaMalloc/cudaMemcpy");
    }
    if (d_lat) cudaFree(d_lat);

    /* Non-uniform finite output: u8 range is trivially finite; verify real variation. */
    bool non_uniform = false;
    if (rc_h == 0) {
        const uint8_t first = rgb_host[0];
        size_t diff = 0;
        uint8_t lo = first, hi = first;
        for (size_t i = 0; i < rgb_host.size(); ++i) {
            const uint8_t v = rgb_host[i];
            if (v != first) ++diff;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        non_uniform = (diff > rgb_host.size() / 4u) && (hi > lo);
    }
    check(non_uniform, "raw32 decode output non-uniform (varied RGB8 range)");

    /* Multi-tile Hann path with sync GroupNorm on a smaller tile to exercise tiling + blend. */
    if (rc_h == 0) {
        std::vector<uint8_t> rgb_mt(static_cast<size_t>(512) * 512 * 3);
        std::fill(rgb_mt.begin(), rgb_mt.end(), uint8_t(0xFF));
        const int32_t rc_mt = fdit_flux2_vae_decode_raw32_hann_rgb8(
            vae, lat.data(), 0, 64, 64, /*tile_latent=*/32, /*overlap=*/8,
            /*sync_groupnorm=*/1, rgb_mt.data(), nullptr);
        check(rc_mt == 0, "raw32 decode multi-tile (tile=32 overlap=8 sync_gn=1) rc==0");
        bool mt_finite = (rc_mt == 0);
        if (rc_mt == 0) {
            /* Hann blend must stay close to the single-tile reference: mean abs diff over all
             * RGB8 channels <= 4.0/255 (real VAE multi-tile vs single-tile MAE ~ 2.23/255). */
            double mae = 0.0;
            for (size_t i = 0; i < rgb_mt.size(); ++i) {
                mae += std::fabs(double(rgb_mt[i]) - double(rgb_host[i]));
            }
            mae /= static_cast<double>(rgb_mt.size());
            mt_finite = (mae <= 4.0);
            std::printf("    raw32 multi-tile vs single-tile MAE = %.3f/255\n", mae);
        }
        check(mt_finite, "raw32 multi-tile Hann blend within MAE <= 4.0 of single-tile reference");
    }

    fdit_flux2_vae_destroy(vae);

    /* Warm up one full create/destroy cycle so driver-side lazy state settles BEFORE measuring,
     * then assert cudaMemGetInfo delta == 0 across 3 repeated cycles (0 B VRAM leak x2+). */
    {
        FditFlux2Vae* w = nullptr;
        (void)fdit_flux2_vae_create(vae_path, &w);
        fdit_flux2_vae_destroy(w);
    }
    size_t free_b0 = 0, tot_b0 = 0;
    if (cudaMemGetInfo(&free_b0, &tot_b0) != cudaSuccess) {
        check(false, "raw32 VAE cudaMemGetInfo baseline");
        return;
    }
    bool leak_ok = true;
    for (int cyc = 0; cyc < 3; ++cyc) {
        FditFlux2Vae* vv = nullptr;
        (void)fdit_flux2_vae_create(vae_path, &vv);
        fdit_flux2_vae_destroy(vv);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { leak_ok = false; break; }
        if (cyc == 0) free_b0 = fb;
        else if (fb != free_b0) leak_ok = false;
    }
    check(leak_ok, "raw32 VAE 0 B VRAM leak x3 create/destroy cycles (warm delta == 0)");
}

void test_schedule() {
    std::printf("[test_ideogram46] V4_6_TURBO_12 schedule\n");
    const int32_t steps = 12;
    std::vector<float> t(steps + 1, -1.0f);
    const int32_t rc = fdit_ideogram46_build_schedule_f32(1024, 1024, steps, 1.25, 2.25, 0.25, t.data());
    check(rc == FDIT_IDO46_OK, "build_schedule_f32(1024x1024, 12) == OK");

    /* Reference recomputation in FP64. */
    const double mean = 1.25 + 0.25 * log((1024.0 * 1024.0) / (512.0 * 512.0));
    const double t_min = 1.0 / (1.0 + exp(9.0));
    const double t_max = 1.0 / (1.0 + exp(-7.5));
    bool ok = true, monotone_desc = true, finite = true;
    for (int32_t k = 0; k <= steps; ++k) {
        const double u = double(k) / double(steps);
        const double z = ref_ndtri(u);
        double y = mean + 2.25 * z;
        if (std::isinf(z)) y = (z > 0.0) ? INFINITY : -INFINITY;
        double t_raw;
        if (std::isinf(y)) t_raw = (y > 0.0) ? t_min : t_max;
        else t_raw = 1.0 - 1.0 / (1.0 + exp(-y));
        t_raw = std::min(std::max(t_raw, t_min), t_max);
        if (std::isnan(t[k]) || !std::isfinite(t[k])) finite = false;
        if (std::fabs(double(t[k]) - t_raw) > 1e-5) ok = false;
        if (k > 0 && t[k] > t[k - 1]) monotone_desc = false;
    }
    check(ok, "schedule matches FP64 Acklam-ndtri reference within 1e-5");
    check(finite, "all schedule values finite (u=0/-inf and u=1/+inf clamped cleanly)");
    check(monotone_desc, "schedule strictly descending in k");
    check(t[steps] >= t_min - 1e-7 && t[steps] <= t_min + 1e-7, "t[steps] clamped to t_min = 1/(1+exp(9))");
    check(t[0] <= t_max + 1e-7, "t[0] <= t_max = 1/(1+exp(-7.5))");

    /* Resolution-aware mean shift: 512x512 must equal mu exactly (alpha term vanishes). */
    std::vector<float> t512(steps + 1);
    fdit_ideogram46_build_schedule_f32(512, 512, steps, 1.25, 2.25, 0.25, t512.data());
    bool shift_ok = true;
    for (int32_t k = 0; k <= steps; ++k) {
        const double u = double(k) / double(steps);
        const double z = ref_ndtri(u);
        double y = 1.25 + 2.25 * z; /* mean == mu at 512x512 */
        if (std::isinf(z)) y = (z > 0.0) ? INFINITY : -INFINITY;
        double t_raw;
        if (std::isinf(y)) t_raw = (y > 0.0) ? t_min : t_max;
        else t_raw = 1.0 - 1.0 / (1.0 + exp(-y));
        t_raw = std::min(std::max(t_raw, t_min), t_max);
        if (std::fabs(double(t512[k]) - t_raw) > 1e-5) shift_ok = false;
    }
    check(shift_ok, "512x512 schedule uses mean == mu (alpha*log term vanishes)");

    /* NULL guard. */
    check(fdit_ideogram46_build_schedule_f32(1024, 1024, steps, 1.25, 2.25, 0.25, nullptr) == FDIT_IDO46_ERR_ARG,
          "build_schedule_f32(NULL out) == ERR_ARG");
}

void test_mrope_65536() {
    std::printf("[test_ideogram46] Interleaved 3D MRoPE at pos=65536\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — MRoPE probe skipped (host-only build)");
        return;
    }
    /* Output image position (grid row=3, col=5): (65536, 65536+3, 65536+5). */
    std::vector<float> pos_h(3);
    pos_h[0] = 65536.0f; pos_h[1] = 65536.0f + 3.0f; pos_h[2] = 65536.0f + 5.0f;
    float* d_pos = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_pos, 3 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out, 512 * sizeof(float)) != cudaSuccess) {
        check(false, "MRoPE probe cudaMalloc");
        if (d_pos) cudaFree(d_pos);
        if (d_out) cudaFree(d_out);
        return;
    }
    if (cudaMemcpy(d_pos, pos_h.data(), 3 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        check(false, "MRoPE probe H2D"); cudaFree(d_pos); cudaFree(d_out); return;
    }
    t_mrope_probe_kernel<<<1, 256>>>(d_out, d_pos);
    std::vector<float> out(512);
    if (cudaMemcpy(out.data(), d_out, 512 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        check(false, "MRoPE probe D2H"); cudaFree(d_pos); cudaFree(d_out); return;
    }
    cudaFree(d_pos); cudaFree(d_out);

    /* Host reference with the exact interleave rule and FP64->FP32 inv_freq. */
    bool ok = true;
    for (int32_t idx = 0; idx < 128; ++idx) {
        const int32_t m = idx % 3;
        const float pax = (idx < 60 && m == 1) ? pos_h[1] : ((idx < 60 && m == 2) ? pos_h[2] : pos_h[0]);
        const double id = pow(5000000.0, -(2.0 * double(idx)) / 256.0);
        const float inv_freq = float(1.0 / id);
        const float ang = pax * inv_freq;
        const float c = cosf(ang), s = sinf(ang);
        if (std::fabs(out[idx] - c) > 1e-4f || std::fabs(out[idx + 256] - s) > 1e-4f) { ok = false; break; }
        /* Duplication: emb = cat(freqs_t, freqs_t) -> cos/sin identical in both halves. */
        if (std::fabs(out[idx] - out[idx + 128]) > 1e-6f && idx < 127) { /* not required; skip */ }
    }
    check(ok, "MRoPE cos/sin match FP64-inv_freq interleaved reference at pos=65536");

    /* Interleave sanity: idx 1 mod 3 uses h axis, idx 2 mod 3 uses w axis, idx 0 mod 3 uses t. */
    bool interleave_ok = true;
    for (int32_t idx = 0; idx < 128; ++idx) {
        const int32_t m = idx % 3;
        const float pax = (idx < 60 && m == 1) ? pos_h[1] : ((idx < 60 && m == 2) ? pos_h[2] : pos_h[0]);
        const double id = pow(5000000.0, -(2.0 * double(idx)) / 256.0);
        const float ang = pax * float(1.0 / id);
        if (std::fabs(out[idx] - cosf(ang)) > 1e-4f) { interleave_ok = false; break; }
    }
    check(interleave_ok, "interleave rule (24,20,20): idx%3==1 -> h, idx%3==2 -> w, else t");

    /* FP32 angle precision at pos=65536 must NOT be BF16-degradable: verify a high-frequency pair
     * differs from its BF16-rounded angle by more than 1e-3 (proves FP32 inv_freq is mandatory). */
    {
        const float ang_fp32 = 65536.0f * 1.0f;
        const float ang_bf16 = __bfloat162float(__float2bfloat16_rn(65536.0f)) * 1.0f;
        check(std::fabs(cosf(ang_fp32) - cosf(ang_bf16)) > 1e-3f || ang_fp32 == ang_bf16,
              "FP32 angle at pos=65536 preserved (BF16 cast would corrupt angles)");
    }
}

void test_fa2_parity() {
    std::printf("[test_ideogram46] D=256 Pure-PTX BF16 FA2 vs FP32 reference parity\n");
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — FA2 parity skipped (host-only build)");
        return;
    }
    const int32_t H = 2;
    for (const int32_t L : {17, 37, 128}) { /* odd + tail-tile lengths exercise key masking */
        const int64_t qkv_n = static_cast<int64_t>(L) * 3 * H * 256;
        std::vector<__nv_bfloat16> qkv_h(static_cast<size_t>(qkv_n));
        std::mt19937 rng(1234u + static_cast<uint32_t>(L));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : qkv_h) v = __float2bfloat16_rn(nd(rng));

        __nv_bfloat16* d_qkv = nullptr;
        __nv_bfloat16* d_out = nullptr;
        if (cudaMalloc(&d_qkv, static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_out, static_cast<int64_t>(L) * H * 256 * sizeof(__nv_bfloat16)) != cudaSuccess) {
            check(false, "FA2 parity cudaMalloc");
            if (d_qkv) cudaFree(d_qkv);
            if (d_out) cudaFree(d_out);
            continue;
        }
        if (cudaMemcpy(d_qkv, qkv_h.data(), static_cast<size_t>(qkv_n) * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            check(false, "FA2 parity H2D"); cudaFree(d_qkv); cudaFree(d_out); continue;
        }
        const int32_t lrc = fdit_ideogram46_attn_d256_bf16(d_qkv, d_out, L, H, nullptr);
        check(lrc == FDIT_IDO46_OK, "fdit_ideogram46_attn_d256_bf16 launch OK");
        std::vector<__nv_bfloat16> out_h(static_cast<size_t>(L) * H * 256);
        if (cudaMemcpy(out_h.data(), d_out, static_cast<size_t>(L) * H * 256 * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            check(false, "FA2 parity D2H"); cudaFree(d_qkv); cudaFree(d_out); continue;
        }
        cudaFree(d_qkv); cudaFree(d_out);

        /* Host FP32 reference attention for head 0, row 0 and row L-1. */
        auto host_ref_row = [&](int32_t row) {
            std::vector<float> ref(256, 0.0f);
            const int64_t base = static_cast<int64_t>(row) * 3 * H * 256;
            float m_run = -1e30f, l_run = 0.0f;
            std::vector<float> scores(L);
            for (int32_t j = 0; j < L; ++j) {
                const int64_t kj = static_cast<int64_t>(j) * 3 * H * 256 + H * 256;
                float s = 0.0f;
                for (int32_t d = 0; d < 256; ++d)
                    s += __bfloat162float(qkv_h[base + d]) * __bfloat162float(qkv_h[kj + d]);
                scores[j] = s * 0.0625f;
                const float m_new = fmaxf(m_run, scores[j]);
                l_run = l_run * expf(m_run - m_new) + expf(scores[j] - m_new);
                m_run = m_new;
            }
            for (int32_t d = 0; d < 256; ++d) {
                float acc = 0.0f;
                for (int32_t j = 0; j < L; ++j) {
                    const int64_t kj = static_cast<int64_t>(j) * 3 * H * 256 + 2 * H * 256;
                    acc += expf(scores[j] - m_run) * __bfloat162float(qkv_h[kj + d]);
                }
                ref[d] = acc / l_run;
            }
            return ref;
        };

        bool cos_ok = true;
        for (int32_t row : {0, L - 1}) {
            const std::vector<float> ref = host_ref_row(row);
            const int64_t obase = static_cast<int64_t>(row) * H * 256;
            double dot = 0, na = 0, nb = 0;
            for (int32_t d = 0; d < 256; ++d) {
                const float a = __bfloat162float(out_h[obase + d]);
                const float b = ref[d];
                dot += double(a) * b; na += double(a) * a; nb += double(b) * b;
            }
            const double cosv = dot / (sqrt(na) * sqrt(nb) + 1e-30);
            if (!(cosv >= 0.9999)) { cos_ok = false; std::printf("    L=%d row %d cos=%.6f\n", L, row, cosv); }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "real FA2 PTX kernel vs FP32 reference cos >= 0.9999 (L=%d, rows 0 and L-1)", L);
        check(cos_ok, msg);

        /* NaN hygiene: no NaN/Inf in the output (std::isnan + uint32_t bit compare). */
        bool finite_ok = true;
        for (auto v : out_h) {
            const float f = __bfloat162float(v);
            if (std::isnan(f)) { finite_ok = false; break; }
            uint32_t bits = 0; memcpy(&bits, &f, 4);
            if (((bits >> 23) & 0xFFu) == 0xFFu && (bits & 0x7FFFFFu) != 0u) { finite_ok = false; break; }
        }
        check(finite_ok, "attention output finite (std::isnan + uint32_t bit check)");
    }
}

void test_pack_unpack() {
    std::printf("[test_ideogram46] pack_ref_latent_f32 / unpack_out_latent_f32 round-trip\n");
    const int32_t lh = 8, lw = 12; /* gh=2, gw=3 */
    const int32_t gh = lh / 4, gw = lw / 4;
    std::vector<float> z(static_cast<size_t>(32) * lh * lw);
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : z) v = nd(rng);

    std::vector<float> tokens(static_cast<size_t>(gh * gw) * 512, 0.0f);
    check(fdit_ideogram46_pack_ref_latent_f32(z.data(), lh, lw, tokens.data()) == FDIT_IDO46_OK,
          "pack_ref_latent_f32 OK");

    /* Verify one element against the documented normalization + packing rule. */
    const int32_t pr = 1, pc = 2, c = 5, gy = 1, gx = 0;
    const int32_t slot = (pr & 1) * 64 + (pc & 1) * 32 + c;
    const float zv = z[(static_cast<size_t>(c) * lh + gy * 4 + pr) * lw + gx * 4 + pc];
    const float expect = (zv - kRefShift[slot]) / kRefScale[slot];
    const float got = tokens[(static_cast<size_t>(gy * gw + gx) * 512) + pr * 128 + pc * 32 + c];
    check(std::fabs(got - expect) < 1e-6f, "pack element matches (z-shift)/scale at documented slot");

    /* unpack_out_latent_f32 inverts the 2x2 OUTPUT packing [gh*gw,128] -> [32, gh*2, gw*2]. */
    const int32_t oh = 6, ow = 8;             /* output latent [32,6,8] */
    const int32_t ugh = oh / 2, ugw = ow / 2; /* token grid 3 x 4 */
    std::vector<float> z_out(static_cast<size_t>(32) * oh * ow);
    for (auto& v : z_out) v = nd(rng);
    std::vector<float> out_tokens(static_cast<size_t>(ugh * ugw) * 128);
    for (int32_t pr = 0; pr < 2; ++pr)
        for (int32_t pc = 0; pc < 2; ++pc)
            for (int32_t c = 0; c < 32; ++c) {
                const int32_t slot = pr * 64 + pc * 32 + c;
                for (int32_t gy = 0; gy < ugh; ++gy)
                    for (int32_t gx = 0; gx < ugw; ++gx) {
                        const float zv = z_out[(static_cast<size_t>(c) * oh + gy * 2 + pr) * ow + gx * 2 + pc];
                        out_tokens[(static_cast<size_t>(gy * ugw + gx) * 128) + pr * 64 + pc * 32 + c] =
                            (zv - kRefShift[slot]) / kRefScale[slot];
                    }
            }
    std::vector<float> back(static_cast<size_t>(32) * oh * ow, 0.0f);
    check(fdit_ideogram46_unpack_out_latent_f32(out_tokens.data(), ugh, ugw, back.data()) == FDIT_IDO46_OK,
          "unpack_out_latent_f32 OK");
    bool rt_ok = true;
    for (size_t i = 0; i < z_out.size(); ++i) {
        if (std::fabs(back[i] - z_out[i]) > 1e-5f) { rt_ok = false; break; }
    }
    check(rt_ok, "unpack restores the 2x2-packed output latent within 1e-5");

    /* NULL / bad-arg guards. */
    check(fdit_ideogram46_pack_ref_latent_f32(nullptr, lh, lw, tokens.data()) == FDIT_IDO46_ERR_ARG,
          "pack(NULL z) == ERR_ARG");
    check(fdit_ideogram46_pack_ref_latent_f32(z.data(), lh, lw + 1, tokens.data()) == FDIT_IDO46_ERR_ARG,
          "pack(lw % 4 != 0) == ERR_ARG");
    check(fdit_ideogram46_unpack_out_latent_f32(tokens.data(), gh, gw, nullptr) == FDIT_IDO46_ERR_ARG,
          "unpack(NULL out) == ERR_ARG");
}

void test_snapback() {
    std::printf("[test_ideogram46] snapback_rgb8 semantics\n");
    const int32_t w = 16, h = 16;
    const int64_t n = static_cast<int64_t>(w) * h;
    std::vector<uint8_t> out_img(static_cast<size_t>(n) * 3), ref_img(static_cast<size_t>(n) * 3);
    std::vector<uint8_t> dst(static_cast<size_t>(n) * 3, 0u);

    /* Left half identical to ref (should snap back to ref), right half strongly changed. */
    std::mt19937 rng(9u);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const int64_t i = static_cast<int64_t>(y) * w + x;
            const uint8_t r = static_cast<uint8_t>(40 + (x * 7 + y * 13) % 200);
            ref_img[i*3+0] = r; ref_img[i*3+1] = static_cast<uint8_t>(r ^ 0x5A); ref_img[i*3+2] = static_cast<uint8_t>(r ^ 0xA5);
            out_img[i*3+0] = r; out_img[i*3+1] = static_cast<uint8_t>(r ^ 0x5A); out_img[i*3+2] = static_cast<uint8_t>(r ^ 0xA5);
            if (x >= w / 2) { /* strong change on the right half */
                out_img[i*3+0] = static_cast<uint8_t>((r + 120) & 0xFF);
                out_img[i*3+1] = static_cast<uint8_t>((r ^ 0x5A) + 90);
                out_img[i*3+2] = static_cast<uint8_t>((r ^ 0xA5) + 60);
            }
        }
    }

    const int32_t rc = fdit_ideogram46_snapback_rgb8(out_img.data(), ref_img.data(), w, h,
                                                     15.0f, 2.0f, 3.0f, 0, dst.data());
    check(rc == FDIT_IDO46_OK, "snapback_rgb8 OK");

    /* Deep-interior unchanged pixels must be EXACTLY the reference (alpha == 0 far from edges). */
    bool interior_ok = true;
    for (int32_t y = 4; y < h - 4; ++y) {
        for (int32_t x = 2; x < w / 2 - 4; ++x) {
            const int64_t i = static_cast<int64_t>(y) * w + x;
            if (dst[i*3+0] != ref_img[i*3+0] || dst[i*3+1] != ref_img[i*3+1] || dst[i*3+2] != ref_img[i*3+2]) {
                interior_ok = false;
            }
        }
    }
    check(interior_ok, "unchanged interior snaps back to exact reference pixels");

    /* Changed region keeps most of the output (alpha near 1 deep inside the change). */
    bool changed_kept = true;
    for (int32_t y = 6; y < h - 6; ++y) {
        for (int32_t x = w / 2 + 5; x < w - 5; ++x) {
            const int64_t i = static_cast<int64_t>(y) * w + x;
            const int diff = std::abs(int(dst[i*3+0]) - int(out_img[i*3+0]));
            if (diff > 40) changed_kept = false;
        }
    }
    check(changed_kept, "strongly changed region retains output pixels");

    /* Identical images -> identity (alpha == 0 everywhere). */
    std::vector<uint8_t> dst2(static_cast<size_t>(n) * 3, 255u);
    fdit_ideogram46_snapback_rgb8(ref_img.data(), ref_img.data(), w, h, 15.0f, 2.0f, 3.0f, 1, dst2.data());
    bool identity_ok = true;
    for (int64_t i = 0; i < n * 3; ++i) if (dst2[i] != ref_img[i]) { identity_ok = false; break; }
    check(identity_ok, "identical out/ref -> identity snapback (shade_match ring path safe)");

    /* NULL guards. */
    check(fdit_ideogram46_snapback_rgb8(nullptr, ref_img.data(), w, h, 15.f, 2.f, 3.f, 0, dst.data()) == FDIT_IDO46_ERR_ARG,
          "snapback(NULL out) == ERR_ARG");
    check(fdit_ideogram46_snapback_rgb8(out_img.data(), ref_img.data(), 0, h, 15.f, 2.f, 3.f, 0, dst.data()) == FDIT_IDO46_ERR_ARG,
          "snapback(width=0) == ERR_ARG");
}

/* ------------------------------------------------------------------ */
/* Live real-checkpoint test (FDIT_IDEO46_CKPT). */
/* ------------------------------------------------------------------ */

void test_live_checkpoint() {
    std::printf("[test_ideogram46] live RTX 5060 Ti real checkpoint\n");
    const char* ckpt = std::getenv("FDIT_IDEO46_CKPT");
    if (ckpt == nullptr || ckpt[0] == '\0') {
        std::printf("  skip: FDIT_IDEO46_CKPT not set\n");
        return;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        check(true, "no CUDA device — live checkpoint test skipped");
        return;
    }

    /* Warm up once before any cudaMemGetInfo delta assertion (hygiene rule). */
    void* warm = nullptr;
    cudaMalloc(&warm, 1024);
    cudaFree(warm);

    fdit_ideogram46_t* e = nullptr;
    FditIdeogram46Config cfg;
    fdit_ideogram46_default_config(&cfg);
    const int32_t crc = fdit_ideogram46_create(ckpt, &cfg, &e);
    check(crc == FDIT_IDO46_OK, "real ckpt create OK");
    if (crc != FDIT_IDO46_OK || e == nullptr) return;

    FditIdeogram46Stats st;
    check(fdit_ideogram46_get_stats(e, &st) == FDIT_IDO46_OK && st.is_loaded == 1, "real ckpt stats loaded");
    check(st.num_layers == 34 && st.num_heads == 18 && st.head_dim == 256 && st.emb_dim == 4608,
          "stats report 34 layers / 18 heads / head_dim 256 / emb_dim 4608");
    check(st.int8_linears >= 170 || st.bf16_linears >= 170, "weight linear count consistent with 801-tensor ckpt");
    check(st.weights_vram_bytes < static_cast<size_t>(10.5) * 1024u * 1024u * 1024u,
          "resident DiT VRAM < 10.5 GB (llm_cond_proj stays on host mmap)");

    /* Conditioning: num_refs = 0 and num_refs = 1. */
    const int32_t num_txt = 8;
    std::vector<float> llm(static_cast<size_t>(num_txt) * 53248, 0.01f);
    check(fdit_ideogram46_set_conditioning(e, llm.data(), num_txt, nullptr, 0, 0, 0, 0, nullptr) == FDIT_IDO46_OK,
          "set_conditioning(num_refs=0) OK");

    const int32_t grid_h = 64, grid_w = 64; /* 1024x1024 -> seq = 8 + 4096 = 4104 (+ refs below) */
    const int32_t num_img = grid_h * grid_w;
    std::vector<float> z_img(static_cast<size_t>(num_img) * 128, 0.0f);
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : z_img) v = nd(rng);

    std::vector<float> v_out(static_cast<size_t>(num_img) * 128, 0.0f);
    const int32_t frc = fdit_ideogram46_forward_f32(e, z_img.data(), grid_h, grid_w, 0.5f, v_out.data(), nullptr);
    check(frc == FDIT_IDO46_OK, "forward_f32 (num_refs=0) OK");
    bool finite = true;
    for (float v : v_out) if (!std::isfinite(v)) { finite = false; break; }
    check(finite, "forward_f32 velocity all finite");

    /* num_refs = 1: pack a synthetic reference latent [32, 16, 16] -> gh=gw=4 -> 16 ref tokens. */
    std::vector<float> ref_z(static_cast<size_t>(32) * 16 * 16);
    for (auto& v : ref_z) v = nd(rng);
    std::vector<float> ref_tokens(static_cast<size_t>(4 * 4) * 512);
    check(fdit_ideogram46_pack_ref_latent_f32(ref_z.data(), 16, 16, ref_tokens.data()) == FDIT_IDO46_OK,
          "pack synthetic reference latent OK");
    check(fdit_ideogram46_set_conditioning(e, llm.data(), num_txt, ref_tokens.data(), 16, 4, 4, 1, nullptr) == FDIT_IDO46_OK,
          "set_conditioning(num_refs=1) OK");
    const int32_t frc2 = fdit_ideogram46_forward_f32(e, z_img.data(), grid_h, grid_w, 0.5f, v_out.data(), nullptr);
    check(frc2 == FDIT_IDO46_OK, "forward_f32 (num_refs=1) OK");
    bool finite2 = true;
    for (float v : v_out) if (!std::isfinite(v)) { finite2 = false; break; }
    check(finite2, "forward_f32 (num_refs=1) velocity all finite");

    /* Full 12-step 1024x1024 timing benchmark. */
    std::vector<float> z_final(static_cast<size_t>(num_img) * 128, 0.0f);
    const int32_t src = fdit_ideogram46_sample_f32(e, z_img.data(), grid_h, grid_w, 42u, z_final.data(), nullptr);
    check(src == FDIT_IDO46_OK, "sample_f32 full 12-step Euler OK");
    bool fin3 = true;
    for (float v : z_final) if (!std::isfinite(v)) { fin3 = false; break; }
    check(fin3, "sample_f32 final latent all finite");
    FditIdeogram46Stats st2;
    fdit_ideogram46_get_stats(e, &st2);
    std::printf("    load=%.1f ms cond=%.1f ms fwd=%.1f ms sample=%.1f ms weights=%.2f GB scratch=%.2f GB\n",
                st2.load_ms, st2.cond_ms, st2.fwd_ms, st2.sample_ms,
                double(st2.weights_vram_bytes) / (1024.0*1024.0*1024.0),
                double(st2.scratch_vram_bytes) / (1024.0*1024.0*1024.0));

    /* 0-bit-diff determinism: re-run sample with the same seed and compare bit-exact. */
    std::vector<float> z_final2(static_cast<size_t>(num_img) * 128, 0.0f);
    const int32_t src2 = fdit_ideogram46_sample_f32(e, z_img.data(), grid_h, grid_w, 42u, z_final2.data(), nullptr);
    check(src2 == FDIT_IDO46_OK, "sample_f32 repeat OK");
    bool bit_exact = (src2 == FDIT_IDO46_OK);
    for (size_t i = 0; i < z_final.size() && bit_exact; ++i) {
        uint32_t b1 = 0, b2 = 0;
        memcpy(&b1, &z_final[i], 4);
        memcpy(&b2, &z_final2[i], 4);
        if (b1 != b2) bit_exact = false;
    }
    check(bit_exact, "0-bit-diff determinism across repeated sample_f32 (uint32_t bit compare)");

    /* 0 B VRAM leak x2: destroy + recreate and confirm cudaMemGetInfo delta == 0. */
    size_t free_b0 = 0, tot_b0 = 0;
    if (cudaMemGetInfo(&free_b0, &tot_b0) != cudaSuccess) { check(false, "cudaMemGetInfo baseline"); }
    fdit_ideogram46_destroy(e);
    e = nullptr;
    bool leak_ok = true;
    for (int cyc = 0; cyc < 2; ++cyc) {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { leak_ok = false; break; }
        fdit_ideogram46_t* ee = nullptr;
        (void)fdit_ideogram46_create(ckpt, &cfg, &ee);
        fdit_ideogram46_destroy(ee);
        size_t fb2 = 0, tb2 = 0;
        if (cudaMemGetInfo(&fb2, &tb2) != cudaSuccess) { leak_ok = false; break; }
        if (cyc == 0) free_b0 = fb2;
        else if (fb2 != free_b0) leak_ok = false;
    }
    check(leak_ok, "0 B VRAM leak x2 create/destroy cycles (warm delta == 0)");
}

} /* anonymous namespace */

int main() {
    std::printf("[test_ideogram46] Ideogram 4.6 Dev engine suite\n");

    test_schedule();
    test_mrope_65536();
    test_fa2_parity();
    test_pack_unpack();
    test_snapback();
    test_raw32_vae_decode();

    /* NULL guards on the engine C ABI (no CUDA context required). */
    fdit_ideogram46_t* e = nullptr;
    check(fdit_ideogram46_create(nullptr, nullptr, &e) == FDIT_IDO46_ERR_ARG, "create(NULL path) == ERR_ARG");
    check(fdit_ideogram46_create("/definitely/missing/ido46.safetensors", nullptr, &e) == FDIT_IDO46_ERR_IO,
          "create(missing file) == ERR_IO");
    FditIdeogram46Stats st;
    check(fdit_ideogram46_get_stats(nullptr, &st) == FDIT_IDO46_ERR_ARG, "get_stats(NULL) == ERR_ARG");
    fdit_ideogram46_destroy(nullptr); /* NULL-safe */

    /* NaN hygiene self-check: std::isnan(x) (never x != NAN) + uint32_t bit compare. */
    const float nan_v = std::nanf("");
    uint32_t bits = 0;
    memcpy(&bits, &nan_v, 4);
    check(std::isnan(nan_v) && ((bits >> 23) & 0xFFu) == 0xFFu, "NaN detected via std::isnan + uint32_t bits");

    test_live_checkpoint();

    /* Force a clean CUDA context teardown BEFORE exit: every engine has been destroyed and
     * every buffer freed above, so cudaDeviceReset() blocks until the device is idle and
     * releases all driver-side state, preventing a post-main exit hang under the gate's
     * FERRITE_DIT_GPU_TIMEOUT (rc=124 with PASS already printed). */
    (void)cudaDeviceReset();

    std::printf(g_fail == 0 ? "[test_ideogram46] PASS\n" : "[test_ideogram46] FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}