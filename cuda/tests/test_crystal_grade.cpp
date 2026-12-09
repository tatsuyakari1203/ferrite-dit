// test_crystal_grade.cpp -- Wave FD-W17a verification suite.
// Layout/defaults, ABI guards (-1/-2), identity & protect 0-ULP parity,
// FP64 CPU reference parity (<1e-4), anti-gray-veil proof, CUDA-Graph
// capture/replay bit-exactness, 26 MP latency + 3-cycle 0 B VRAM leak check.

#include "../include/fdit_crystal_grade.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::printf(__VA_ARGS__);                                         \
            std::printf("\n");                                                \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                 \
    CHECK(std::fabs((double)(a) - (double)(b)) <= (tol),                      \
          "%s vs %s differ beyond tol (%.3e)", #a, #b,                        \
          (double)(a) - (double)(b))

#define CU_CALL(x)                                                            \
    do {                                                                      \
        const cudaError_t err__ = (x);                                        \
        if (err__ != cudaSuccess) {                                           \
            std::printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                        cudaGetErrorString(err__));                           \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

/* ------------------------------------------------------------------ */
/* Device buffer RAII.                                                */
/* ------------------------------------------------------------------ */
struct DevBuf {
    float* p = nullptr;   // all buffers in this suite are f32 (RGB or masks)
    size_t bytes = 0;
    DevBuf() = default;
    explicit DevBuf(size_t b) : bytes(b) { CU_CALL(cudaMalloc(reinterpret_cast<void**>(&p), b)); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) cudaFree(p); }
    void upload(const void* h) { CU_CALL(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice)); }
    void download(void* h) const { CU_CALL(cudaMemcpy(h, p, bytes, cudaMemcpyDeviceToHost)); }
};

/* Poison a device buffer with 0xFF bytes (NaN bit patterns). */
static void poison(DevBuf& b) { CU_CALL(cudaMemset(b.p, 0xFF, b.bytes)); }

/* Deterministic LCG fill in [lo, hi]. */
static void fill_lcg(float* v, size_t n, float lo, float hi, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const double u = (double)(s >> 8) / 16777216.0;  // [0,1)
        v[i] = (float)(lo + u * (hi - lo));
    }
}

/* ------------------------------------------------------------------ */
/* FP64 CPU reference -- mirrors the kernel pipeline exactly.          */
/* ------------------------------------------------------------------ */
namespace ref {

static double clamp01(double x) { return fmin(fmax(x, 0.0), 1.0); }

static double smoothstep(double e0, double e1, double x) {
    double t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}

static double mix(double a, double b, double t) { return a + (b - a) * t; }

static double sanitize(double c) { return std::isfinite(c) ? c : 0.0; }

static double srgb_to_lin(double c) {
    return (c <= 0.04045) ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}

static double lin_to_srgb(double l) {
    const double knee = 0.04045 / 12.92;
    return (l <= knee) ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}

static double dehaze(double lin, double veil, double anchor) {
    double v = lin - veil * smoothstep(0.0, 0.25, lin);
    v = fmax(v, 0.0) / fmax(1.0 - veil, 0.5);
    const double denom = fmax(anchor, 1e-4);
    return v + anchor * std::exp(-v / denom);
}

struct Oklab { double L, A, B; };

static Oklab rgb_to_oklab(double r, double g, double b) {
    const double l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    const double m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    const double s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    const double li = std::cbrt(l), mi = std::cbrt(m), si = std::cbrt(s);
    Oklab o;
    o.L = 0.2104542553 * li + 0.7936177850 * mi - 0.0040720468 * si;
    o.A = 1.9779984951 * li - 2.4285922050 * mi + 0.4505937099 * si;
    o.B = 0.0259040371 * li + 0.7827717662 * mi - 0.8086757660 * si;
    return o;
}

static void oklab_to_rgb(double L, double A, double B,
                         double& r, double& g, double& b) {
    const double li_ = L + 0.3963377774 * A + 0.2158037573 * B;
    const double mi_ = L - 0.1055613458 * A - 0.0638541728 * B;
    const double si_ = L - 0.0894841775 * A - 1.2914855480 * B;
    const double l = li_ * li_ * li_, m = mi_ * mi_ * mi_, s = si_ * si_ * si_;
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193963 * s;
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
}

/* Per-pixel post-dehaze OKLab-L used by the bilateral pass (clamped pads). */
static double halo_luma(const float* src, int w, int h, int gx, int gy,
                        const FditCrystalGradeConfig& cfg) {
    gx = (gx < 0) ? 0 : ((gx >= w) ? w - 1 : gx);
    gy = (gy < 0) ? 0 : ((gy >= h) ? h - 1 : gy);
    const int64_t pix = (int64_t)gy * w + gx;
    double lin[3];
    for (int c = 0; c < 3; ++c) {
        double v = sanitize((double)src[pix * 3 + c]);
        v = (cfg.input_is_linear != 0) ? v : srgb_to_lin(v);
        lin[c] = dehaze(v, (double)cfg.black_veil_rgb[c], (double)cfg.black_anchor);
    }
    return rgb_to_oklab(lin[0], lin[1], lin[2]).L;
}

static void grade_pixel(const float* src, float* dst,
                        const float* skin, const float* protect,
                        int w, int h, int64_t pix,
                        const FditCrystalGradeConfig& cfg) {
    double src_c[3];
    for (int c = 0; c < 3; ++c) src_c[c] = sanitize((double)src[pix * 3 + c]);

    double lin[3];
    for (int c = 0; c < 3; ++c) {
        lin[c] = (cfg.input_is_linear != 0) ? src_c[c] : srgb_to_lin(src_c[c]);
        lin[c] = dehaze(lin[c], (double)cfg.black_veil_rgb[c], (double)cfg.black_anchor);
    }
    const Oklab o = rgb_to_oklab(lin[0], lin[1], lin[2]);

    /* Bilateral mean of L: spatial sigma=0.5r, range sigma_r=0.09. */
    const int r = cfg.relief_radius_px;
    const int cx = (int)(pix % w), cy = (int)(pix / w);
    double sum_w = 0.0, sum_wl = 0.0;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const double li = halo_luma(src, w, h, cx + dx, cy + dy, cfg);
            const double d2 = (double)(dx * dx + dy * dy);
            const double dr = li - o.L;
            const double ws = std::exp(-d2 / (2.0 * (0.5 * r) * (0.5 * r)));
            const double wr = std::exp(-(dr * dr) / (2.0 * 0.09 * 0.09));
            sum_w += ws * wr;
            sum_wl += ws * wr * li;
        }
    }
    const double l_base = sum_wl / sum_w;

    /* Local 3D Dodge & Burn relief. */
    const double delta_l = o.L - l_base;
    const double sculpt_gate = smoothstep(0.02, 0.14, o.L) * smoothstep(0.99, 0.86, o.L);
    const double l_sculpt = o.L + cfg.relief_3d_strength * std::tanh(delta_l * 4.5) * 0.22 * sculpt_gate;

    /* Saturating midtone contrast about pivot 0.5, radius 0.5. */
    double tc = 0.5 + 0.5 * std::tanh((l_sculpt - 0.5) * cfg.contrast_s / 0.5);

    /* Highlight pop + shadow depth gates. */
    tc += cfg.highlight_pop * smoothstep(0.55, 0.95, tc) * (1.0 - tc);
    tc -= cfg.shadow_depth * (1.0 - smoothstep(0.05, 0.45, tc)) * tc;

    double skin_w = 0.0, protect_w = 0.0;
    if (skin) skin_w = clamp01((double)skin[pix]);
    if (protect) protect_w = clamp01((double)protect[pix]);

    tc = mix(tc, fmin(tc, (double)cfg.skin_luma_ceiling), skin_w);

    /* Full-range map into [black_anchor, white_ceiling]. */
    const double lo_edge = 0.5 - 0.5 * std::tanh(0.5 * cfg.contrast_s / 0.5);
    const double hi_edge = 0.5 + 0.5 * std::tanh(0.5 * cfg.contrast_s / 0.5);
    const double n_t = smoothstep(lo_edge, hi_edge, tc);
    const double l_out = cfg.black_anchor + n_t * (cfg.white_ceiling - cfg.black_anchor);

    /* Skin-protected jewel chroma + analytical gamut taper (14-step bisection,
     * [1e-4, 0.9999] gamut margin -- mirrors the device kernel exactly). */
    const double eff_chroma = mix(cfg.chroma_punch, cfg.skin_chroma_gain, skin_w * cfg.skin_protect);
    double sa = eff_chroma * o.A, sb = eff_chroma * o.B;

    auto in_gamut = [&](double A_, double B_) {
        double rr, gg, bb;
        oklab_to_rgb(l_out, A_, B_, rr, gg, bb);
        return rr >= 1e-4 && rr <= 0.9999 && gg >= 1e-4 && gg <= 0.9999 &&
               bb >= 1e-4 && bb <= 0.9999;
    };
    if (!in_gamut(sa, sb)) {
        double lo_s = 0.0, hi_s = 1.0;
        for (int it = 0; it < 18; ++it) {
            const double mid = 0.5 * (lo_s + hi_s);
            if (in_gamut(eff_chroma * o.A * mid, eff_chroma * o.B * mid)) lo_s = mid;
            else hi_s = mid;
        }
        sa *= lo_s; sb *= lo_s;
    }

    double graded[3];
    oklab_to_rgb(l_out, sa, sb, graded[0], graded[1], graded[2]);
    for (int c = 0; c < 3; ++c) {
        graded[c] = clamp01(graded[c]);
        if (cfg.input_is_linear == 0) graded[c] = lin_to_srgb(graded[c]);
    }

    if (protect_w >= 0.9999) {   // exact source-bit passthrough
        std::memcpy(dst + pix * 3, src + pix * 3, 3 * sizeof(float));
        return;
    }

    const double alpha = cfg.opacity * (1.0 - protect_w);
    for (int c = 0; c < 3; ++c) dst[pix * 3 + c] = (float)mix(src_c[c], graded[c], alpha);
}

static void grade_image(const float* src, float* dst, const float* skin,
                        const float* protect, int w, int h,
                        const FditCrystalGradeConfig& cfg) {
    const int64_t npix = (int64_t)w * h;
    for (int64_t p = 0; p < npix; ++p) grade_pixel(src, dst, skin, protect, w, h, p, cfg);
}

} // namespace ref

/* ------------------------------------------------------------------ */
/* Test cases.                                                        */
/* ------------------------------------------------------------------ */

static void test_layout_and_defaults() {
    static_assert(sizeof(FditCrystalGradeConfig) == 64, "config must be 64 bytes");
    static_assert(alignof(FditCrystalGradeConfig) == 4, "config alignof must be 4");

    FditCrystalGradeConfig cfg;
    std::memset(&cfg, 0xAB, sizeof(cfg));
    fdit_crystal_grade_default_config(&cfg);

    CHECK_NEAR(cfg.black_veil_rgb[0], 0.025f, 1e-7);
    CHECK_NEAR(cfg.black_veil_rgb[1], 0.015f, 1e-7);
    CHECK_NEAR(cfg.black_veil_rgb[2], 0.015f, 1e-7);
    CHECK_NEAR(cfg.black_anchor, 0.003f, 1e-7);
    CHECK_NEAR(cfg.white_ceiling, 0.955f, 1e-7);
    CHECK_NEAR(cfg.contrast_s, 1.18f, 1e-7);
    CHECK_NEAR(cfg.highlight_pop, 0.14f, 1e-7);
    CHECK_NEAR(cfg.shadow_depth, 0.12f, 1e-7);
    CHECK_NEAR(cfg.relief_3d_strength, 0.28f, 1e-7);
    CHECK_NEAR(cfg.chroma_punch, 1.16f, 1e-7);
    CHECK_NEAR(cfg.skin_chroma_gain, 1.02f, 1e-7);
    CHECK_NEAR(cfg.skin_luma_ceiling, 0.91f, 1e-7);
    CHECK_NEAR(cfg.skin_protect, 0.85f, 1e-7);
    CHECK_NEAR(cfg.opacity, 1.0f, 1e-7);
    CHECK(cfg.relief_radius_px == 4, "relief_radius_px default %d", cfg.relief_radius_px);
    CHECK(cfg.input_is_linear == 0, "input_is_linear default %d", cfg.input_is_linear);

    fdit_crystal_grade_default_config(nullptr);   // NULL-safe no-op: must not crash
}

static void test_abi_guards() {
    const int W = 32, H = 24;
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);
    DevBuf src(rgb_bytes), dst(rgb_bytes), skin((size_t)W * H * sizeof(float)),
           prot((size_t)W * H * sizeof(float));

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* -1: NULL arguments. */
    CHECK(fdit_crystal_grade_rgb_f32(nullptr, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "null src");
    CHECK(fdit_crystal_grade_rgb_f32(src.p, nullptr, nullptr, nullptr, W, H, &cfg, nullptr) == -1, "null dst");
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, nullptr, nullptr) == -1, "null cfg");

    /* -2: invalid config ranges. */
    auto bad = [&](const char* name, void (*mut)(FditCrystalGradeConfig*)) {
        FditCrystalGradeConfig c = cfg; mut(&c);
        CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &c, nullptr) == -2, "%s", name);
    };
    bad("veil too big", [](FditCrystalGradeConfig* c) { c->black_veil_rgb[0] = 0.3f; });
    bad("anchor too big", [](FditCrystalGradeConfig* c) { c->black_anchor = 0.05f; });
    bad("ceiling too low", [](FditCrystalGradeConfig* c) { c->white_ceiling = 0.8f; });
    bad("contrast too high", [](FditCrystalGradeConfig* c) { c->contrast_s = 2.0f; });
    bad("pop too big", [](FditCrystalGradeConfig* c) { c->highlight_pop = 0.5f; });
    bad("shadow too big", [](FditCrystalGradeConfig* c) { c->shadow_depth = 0.5f; });
    bad("relief too big", [](FditCrystalGradeConfig* c) { c->relief_3d_strength = 1.5f; });
    bad("punch too big", [](FditCrystalGradeConfig* c) { c->chroma_punch = 1.7f; });
    bad("skin gain low", [](FditCrystalGradeConfig* c) { c->skin_chroma_gain = 0.5f; });
    bad("skin luma ceil", [](FditCrystalGradeConfig* c) { c->skin_luma_ceiling = 0.6f; });
    bad("skin protect", [](FditCrystalGradeConfig* c) { c->skin_protect = 1.5f; });
    bad("opacity high", [](FditCrystalGradeConfig* c) { c->opacity = 1.5f; });
    bad("radius zero", [](FditCrystalGradeConfig* c) { c->relief_radius_px = 0; });
    bad("radius nine", [](FditCrystalGradeConfig* c) { c->relief_radius_px = 9; });
    bad("linear flag", [](FditCrystalGradeConfig* c) { c->input_is_linear = 2; });

    /* -2: non-finite config. */
    FditCrystalGradeConfig nan_cfg = cfg; nan_cfg.contrast_s = NAN;
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &nan_cfg, nullptr) == -2, "nan cfg");

    /* -2: geometry. */
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, 0, H, &cfg, nullptr) == -2, "w=0");
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, -1, &cfg, nullptr) == -2, "h<0");

    /* -2: misalignment (pointer + 2 bytes). */
    float* mis_src = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(src.p) + 2);
    CHECK(fdit_crystal_grade_rgb_f32(mis_src, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == -2, "misaligned src");

    /* -2: partial src/dst overlap. Probe dst shifted INTO src's own range so the
     * overlap is real and the pointer stays in-bounds (no OOB write if accepted). */
    float* overlapped_dst = src.p + rgb_bytes / (2 * sizeof(float));
    CHECK(overlapped_dst != src.p && overlapped_dst != src.p + 4,
          "overlap probe must be a genuine partial overlap, not an exact alias");
    CHECK(fdit_crystal_grade_rgb_f32(src.p, overlapped_dst, nullptr, nullptr, W, H, &cfg, nullptr) == -2, "partial overlap");

    /* Exact dst==src: accepted (0) only when bilateral relief is inactive;
     * with the default relief_3d_strength > 0 the inter-block halo race is rejected (-2). */
    FditCrystalGradeConfig inplace_cfg = cfg;
    inplace_cfg.relief_3d_strength = 0.0f;
    CHECK(fdit_crystal_grade_rgb_f32(src.p, src.p, nullptr, nullptr, W, H, &inplace_cfg, nullptr) == 0, "in-place without relief accepted");
    CHECK(fdit_crystal_grade_rgb_f32(src.p, src.p, nullptr, nullptr, W, H, &cfg, nullptr) == -2, "in-place with relief rejected");

    /* -2: mask overlaps source or destination (exact codes). */
    float* mask_on_src = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(src.p) + 8);
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, mask_on_src, nullptr, W, H, &cfg, nullptr) == -2, "mask over src");
    float* mask_in_dst = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dst.p) + 8);
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, mask_in_dst, W, H, &cfg, nullptr) == -2, "mask over dst");

    CU_CALL(cudaGetLastError());   // clear any launch residue from accepted calls
}

static void test_identity_and_protect() {
    const int W = 48, H = 36;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> host_src(rgb_bytes / sizeof(float));
    fill_lcg(host_src.data(), host_src.size(), 0.f, 1.f, 123u);

    DevBuf src(rgb_bytes), dst(rgb_bytes), prot(npix * sizeof(float)), poison_buf(rgb_bytes);
    src.upload(host_src.data());

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Identity fast-path: opacity = 0 -> bitwise uint32 copy. */
    cfg.opacity = 0.0f;
    poison(dst);
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "identity launch");
    CU_CALL(cudaDeviceSynchronize());
    std::vector<float> out(host_src.size());
    dst.download(out.data());
    CHECK(std::memcmp(out.data(), host_src.data(), rgb_bytes) == 0, "identity bits must match source exactly");

    /* protect_mask == 1.0 -> exact source-bit passthrough at full opacity. */
    cfg.opacity = 1.0f;
    std::vector<float> ones(npix, 1.0f);
    prot.upload(ones.data());
    poison(dst);
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, prot.p, W, H, &cfg, nullptr) == 0, "protect launch");
    CU_CALL(cudaDeviceSynchronize());
    dst.download(out.data());
    CHECK(std::memcmp(out.data(), host_src.data(), rgb_bytes) == 0, "protect=1 must be bit-exact");

    CU_CALL(cudaGetLastError());
}

static void test_reference_parity() {
    const int W = 64, H = 48;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> host_src(rgb_bytes / sizeof(float));
    fill_lcg(host_src.data(), host_src.size(), 0.f, 1.f, 777u);

    std::vector<float> skin(npix), prot(npix);
    fill_lcg(skin.data(), npix, 0.f, 1.f, 42u);
    fill_lcg(prot.data(), npix, 0.f, 1.f, 99u);

    DevBuf src(rgb_bytes), dst(rgb_bytes), dskin(npix * sizeof(float)), dprot(npix * sizeof(float));
    src.upload(host_src.data());
    dskin.upload(skin.data());
    dprot.upload(prot.data());

    struct Variant { const char* name; bool use_masks; bool linear; double skin_protect; };
    const Variant variants[] = {
        {"default", false, false, 0.85},
        {"masked", true, false, 0.85},
        {"linear-in", false, true, 0.85},
        {"skin_protect=0", true, false, 0.0},
        {"skin_protect=1", true, false, 1.0},
    };

    for (const auto& v : variants) {
        FditCrystalGradeConfig cfg;
        fdit_crystal_grade_default_config(&cfg);
        cfg.input_is_linear = v.linear ? 1 : 0;
        cfg.skin_protect = (float)v.skin_protect;

        /* CPU FP64 reference. */
        std::vector<float> ref_out(host_src.size());
        ref::grade_image(host_src.data(), ref_out.data(),
                         v.use_masks ? skin.data() : nullptr,
                         v.use_masks ? prot.data() : nullptr,
                         W, H, cfg);

        /* GPU run: ALWAYS out-of-place -- the default cfg has relief_3d_strength
         * > 0, so an in-place (dst == src) launch is rejected with -2 by the
         * inter-block halo-race guard. */
        const bool in_place = false;
        float* dst_ptr = in_place ? static_cast<float*>(src.p) : static_cast<float*>(dst.p);
        if (!in_place) poison(dst);

        CHECK(fdit_crystal_grade_rgb_f32(src.p, dst_ptr,
                                         v.use_masks ? dskin.p : nullptr,
                                         v.use_masks ? dprot.p : nullptr,
                                         W, H, &cfg, nullptr) == 0, "%s launch", v.name);
        CU_CALL(cudaDeviceSynchronize());

        std::vector<float> gpu_out(host_src.size());
        (in_place ? src : dst).download(gpu_out.data());

        double max_err = 0.0;
        int nan_bits = 0;   // NaN compared via uint32 bit pattern (never != NAN)
        for (size_t i = 0; i < gpu_out.size(); ++i) {
            const float a = gpu_out[i], b = ref_out[i];
            uint32_t ab, bb;
            std::memcpy(&ab, &a, sizeof(ab));   // NaN bits compared via uint32 pattern
            std::memcpy(&bb, &b, sizeof(bb));
            if ((ab & 0x7F800000u) == 0x7F800000u && (ab & 0x007FFFFFu) != 0u) { ++nan_bits; continue; }
            if ((bb & 0x7F800000u) == 0x7F800000u && (bb & 0x007FFFFFu) != 0u) { ++nan_bits; continue; }
            max_err = fmax(max_err, std::fabs((double)a - (double)b));
        }
        CHECK(nan_bits == 0, "%s: unexpected NaN bits (%d)", v.name, nan_bits);
        CHECK(max_err < 1e-4, "%s: max_abs_err %.3e >= 1e-4", v.name, max_err);

        if (in_place) {   // restore src for subsequent variants
            src.upload(host_src.data());
        } else {
            CU_CALL(cudaGetLastError());
        }
    }
}

static void test_anti_gray_veil() {
    /* Synthetic hazy input confined to [0.06..0.72] sRGB. */
    const int W = 96, H = 96;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> host_src(rgb_bytes / sizeof(float));
    fill_lcg(host_src.data(), host_src.size(), 0.06f, 0.72f, 2024u);

    DevBuf src(rgb_bytes), dst(rgb_bytes);
    src.upload(host_src.data());

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "haze launch");
    CU_CALL(cudaDeviceSynchronize());

    std::vector<float> out(host_src.size());
    dst.download(out.data());

    /* Percentiles over all output channels. */
    std::vector<float> sorted(out);
    std::sort(sorted.begin(), sorted.end());
    const float p01 = sorted[(size_t)(0.01 * sorted.size())];
    const float p99 = sorted[(size_t)(0.99 * (sorted.size() - 1))];
    CHECK(p01 < 0.015f, "p01 %.4f must be < 0.015 (zero gray veil)", p01);
    CHECK(p99 > 0.88f, "p99 %.4f must be > 0.88 (full-range reach)", p99);

    /* Zero clipping: no sample lands exactly on a rail. */
    size_t clipped = 0;
    for (float v : out) if (v == 0.0f || v == 1.0f) ++clipped;
    CHECK(clipped == 0u, "clip fraction %.4f%% must be 0", 100.0 * clipped / out.size());

    /* OKLab-L standard deviation must increase by more than 30%. */
    auto luma_std = [](const std::vector<float>& img) {
        double sum = 0.0, sum2 = 0.0;
        for (size_t p = 0; p + 2 < img.size(); p += 3) {
            double lin[3];
            for (int c = 0; c < 3; ++c) lin[c] = ref::srgb_to_lin(ref::sanitize((double)img[p + c]));
            const ref::Oklab o = ref::rgb_to_oklab(lin[0], lin[1], lin[2]);
            sum += o.L; sum2 += o.L * o.L;
        }
        const double n = (double)(img.size() / 3);
        const double var = sum2 / n - (sum / n) * (sum / n);
        return std::sqrt(fmax(var, 0.0));
    };
    const double sd_in = luma_std(host_src), sd_out = luma_std(out);
    CHECK(sd_in > 0.0 && sd_out > sd_in * 1.30,
          "std_L in=%.4f out=%.4f must grow >30%%", sd_in, sd_out);

    CU_CALL(cudaGetLastError());
}

static void test_cuda_graph() {
    const int W = 80, H = 64;
    const size_t npix = (size_t)W * H;
    const size_t rgb_bytes = npix * 3 * sizeof(float);

    std::vector<float> host_src(rgb_bytes / sizeof(float));
    fill_lcg(host_src.data(), host_src.size(), 0.f, 1.f, 555u);

    DevBuf src(rgb_bytes), dst_direct(rgb_bytes), dst_replay(rgb_bytes);
    src.upload(host_src.data());

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Warm up once before capture (per CUDA test hygiene). */
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst_direct.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "warmup");
    CU_CALL(cudaDeviceSynchronize());

    cudaStream_t stream;
    CU_CALL(cudaStreamCreate(&stream));

    /* Capture: poison the replay target first so any missed write is caught. */
    CU_CALL(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    const int32_t rc = fdit_crystal_grade_rgb_f32(src.p, dst_replay.p, nullptr, nullptr, W, H, &cfg, stream);
    CU_CALL(cudaGetLastError());
    cudaGraph_t graph;
    CU_CALL(cudaStreamEndCapture(stream, &graph));
    CHECK(rc == 0, "captured launch rc=%d", rc);

    cudaGraphExec_t exec;
    CU_CALL(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    /* Replay twice into poisoned buffers: bit-exact parity with direct run. */
    std::vector<uint32_t> bits_direct(rgb_bytes / sizeof(uint32_t)), bits_replay(rgb_bytes / sizeof(uint32_t));
    dst_direct.download(bits_direct.data());

    for (int rep = 0; rep < 2; ++rep) {
        poison(dst_replay);
        CU_CALL(cudaGraphLaunch(exec, stream));
        CU_CALL(cudaStreamSynchronize(stream));
        dst_replay.download(bits_replay.data());
        CHECK(std::memcmp(bits_replay.data(), bits_direct.data(), rgb_bytes) == 0,
              "graph replay %d bit-exact parity", rep);
    }

    CU_CALL(cudaGraphExecDestroy(exec));
    CU_CALL(cudaGraphDestroy(graph));
    CU_CALL(cudaStreamDestroy(stream));
}

static void test_26mp_latency_and_vram() {
    const int W = 6240, H = 4160;   // 25.96 MP
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);

    DevBuf src(rgb_bytes), dst(rgb_bytes);

    /* Fill source on host (poisoned device targets get overwritten anyway). */
    std::vector<float> host_src((size_t)W * H * 3);
    fill_lcg(host_src.data(), host_src.size(), 0.f, 1.f, 31337u);
    src.upload(host_src.data());

    FditCrystalGradeConfig cfg;
    fdit_crystal_grade_default_config(&cfg);

    /* Warm up once before timing / leak assertions. */
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "26MP warmup");
    CU_CALL(cudaDeviceSynchronize());

    auto t0 = std::chrono::steady_clock::now();
    CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "26MP timed");
    CU_CALL(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(ms < 10.0, "26MP latency %.3f ms must be < 10 ms", ms);

    /* 3-cycle zero-workspace VRAM leak check (delta == 0 after warm-up). */
    size_t free_prev = 0, total = 0;
    CU_CALL(cudaMemGetInfo(&free_prev, &total));
    for (int cycle = 0; cycle < 3; ++cycle) {
        CHECK(fdit_crystal_grade_rgb_f32(src.p, dst.p, nullptr, nullptr, W, H, &cfg, nullptr) == 0, "leak cycle %d", cycle);
        CU_CALL(cudaDeviceSynchronize());
        size_t free_now = 0;
        CU_CALL(cudaMemGetInfo(&free_now, &total));
        CHECK(free_now == free_prev, "cycle %d VRAM delta %lld B != 0", cycle, (long long)((long long)free_prev - (long long)free_now));
        free_prev = free_now;
    }

    CU_CALL(cudaGetLastError());
}

int main() {
    std::printf("== fdit-w17a crystal grade suite ==\n");

    test_layout_and_defaults();
    test_abi_guards();
    test_identity_and_protect();
    test_reference_parity();
    test_anti_gray_veil();
    test_cuda_graph();
    test_26mp_latency_and_vram();

    if (g_failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("%d FAILURE(S)\n", g_failures);
    return 1;
}
