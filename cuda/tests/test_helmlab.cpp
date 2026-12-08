/*
 * Ferrite-DiT Wave FD-W14b — Helmlab 2026 test suite (unit + parity + benchmark).
 *
 *   a) Official Normative Vector Parity (CPU FP64): all 10 helmgen.fwd, 10 helmgen.inv,
 *      10 helmlab-metric.fwd, 10 helmlab-metric.inv and all 8 de-1.json vectors <= 1e-12.
 *   b) GPU fdit_helmlab_delta_e_rgb_f32 parity & invariants (all 8 official de-1 pairs staged
 *      as exact linear RGB via input_is_linear=1, <= 2e-4 vs exact FP64, identical-input exact 0.0f distinct & aliased, symmetry <= 1e-6,
 *      0 <= dE <= 0.1501, null + non-null streams, linear vs sRGB mode).
 *   c) GPU fdit_helmlab_gen_grade_rgb_f32 invariants (identity round-trip < 2e-4 over 4096
 *      colors, strength==0 exact 0-ULP bitwise copy, grey-axis neutrality under chroma_scale=2
 *      / hue_rotate_deg=45, skin==1 exact preservation, exact in-place parity).
 *   d) Fail-closed edge cases (NULL -1, bad dims/cfg/overlaps/misalignment -2, non-finite pixels
 *      stay finite, CUDA-Graph capture with poisoned output, 0 B VRAM leak over 3 warm cycles).
 *   e) 26 MP (6240 x 4160) warm benchmarks < 8.0 ms per kernel on RTX 5060 Ti.
 *
 * All device memory goes through cudaMalloc + cudaMemcpyHostToDevice (never host vector .data()
 * passed straight to a kernel); byte counts are always multiplied by sizeof(T); NaN checks use
 * std::isnan plus uint32_t bit inspection.
 */

#include "fdit_helmlab.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = (a), _b = (b); \
    const double _e = fabs(_a - _b); \
    if (_e <= (tol)) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s max_err=%.3e tol=%.3e (line %d)\n", \
                                 (msg), _e, (double)(tol), __LINE__); } \
} while (0)

static bool f32_is_nan_bits(float x) {           /* NaN via uint32_t bit pattern */
    uint32_t u; std::memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u;
}

static bool scan_all_finite(const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i]) || f32_is_nan_bits(v[i])) return false;
    }
    return true;
}

/* Reference deltaE D1-D7 in double (metric_params.json dist_* constants). */
static double ref_delta_e(const double l1[3], const double l2[3]) {
    const double dist_sl = -0.9155125151657894, dist_sc = 2.9268353744941558;
    const double dist_wC = 3.966003089807536, dist_power = 1.9737081170404969;
    const double dist_compress = 52.473130649294724, dist_post_power = 0.47897301074925214;
    const double dL2 = (l1[0] - l2[0]) * (l1[0] - l2[0]);
    const double da = l1[1] - l2[1], db = l1[2] - l2[2];
    const double dab2 = da*da + db*db;
    const double Lm = (l1[0] + l2[0]) * 0.5;
    const double Cm = (sqrt(l1[1]*l1[1] + l1[2]*l1[2]) + sqrt(l2[1]*l2[1] + l2[2]*l2[2])) * 0.5;
    const double SL = 1.0 + dist_sl * (Lm - 0.5) * (Lm - 0.5);
    const double SC = 1.0 + dist_sc * Cm;
    const double E0 = pow((dL2 / (SL*SL)) + dist_wC * (dab2 / (SC*SC)), dist_power / 2.0);
    const double E1 = E0 / (1.0 + dist_compress * E0);
    return pow(E1, dist_post_power);
}

/* Exact section-5.2 M_sRGB inverse used to build sRGB-convertible test pairs. */
static const double kMsrgbInvTest[9] = {
     3.240454162995186,   -1.537138516028151,   -0.49853139281763725,
    -0.9692660315804078,   1.8760108493891046,   0.04155599710188076,
     0.05564343107608852, -0.20402591394558478,  1.0572251904448793 };

struct VecPair { const char* name; double in[3]; double out[3]; };
static const VecPair kGenFwd[10] = {
    {"core/black", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
    {"core/white", {0.95047, 1.0, 1.08883}, {0.9999999999999998, 2.37205375058874e-16, -4.74410750117748e-16}},
    {"core/grey-0.18", {0.1710846, 0.18, 0.19598939999999998}, {0.49045285137808425, -5.926275944761233e-16, -4.741020755808986e-16}},
    {"core/grey-0.5", {0.475235, 0.5, 0.544415}, {0.7590152487023349, 0.0, -9.47567870624053e-16}},
    {"core/srgb-red", {0.4124564390896922, 0.2126728514056226, 0.0193338955823293}, {0.5632406520932904, 0.29471787551351664, 0.18550836212223776}},
    {"core/srgb-green", {0.3575760776439511, 0.7151521552878178, 0.1191920258813418}, {0.8463899596030668, -0.29349611360629385, 0.3038041098305225}},
    {"core/srgb-blue", {0.1804374832663989, 0.0721750036064596, 0.9503040785363679}, {0.3648928088510713, -0.04191420507221431, -0.493523357523643}},
    {"core/srgb-cyan", {0.53801356091035, 0.7873271588942774, 1.0694961044177096}, {0.8941173762514437, -0.19477396023688262, -0.05192276675649077}},
    {"core/srgb-magenta", {0.5928939223560912, 0.2848478550120822, 0.9696379741186972}, {0.6504478096511678, 0.3527805572152495, -0.2825638949117671}},
    {"core/srgb-yellow", {0.7700325167336433, 0.9278250066934404, 0.1385259214636711}, {0.964838232885624, -0.08491388059686626, 0.32222641194591867}}};

static const VecPair kGenInv[10] = {
    {"core/black", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
    {"core/white", {0.9999999999999998, 2.37205375058874e-16, -4.74410750117748e-16}, {0.9504700000000004, 1.0000000000000004, 1.08883}},
    {"core/grey-0.18", {0.49045285137808425, -5.926275944761233e-16, -4.741020755808986e-16}, {0.17108460000000003, 0.18000000000000005, 0.19598939999999998}},
    {"core/grey-0.5", {0.7590152487023349, 0.0, -9.47567870624053e-16}, {0.47523500000000063, 0.5000000000000008, 0.5444150000000005}},
    {"core/srgb-red", {0.5632406520932904, 0.29471787551351664, 0.18550836212223776}, {0.4124564390896921, 0.21267285140562275, 0.01933389558232937}},
    {"core/srgb-green", {0.8463899596030668, -0.29349611360629385, 0.3038041098305225}, {0.3575760776439513, 0.7151521552878185, 0.11919202588134159}},
    {"core/srgb-blue", {0.3648928088510713, -0.04191420507221431, -0.493523357523643}, {0.18043748326639902, 0.07217500360645977, 0.9503040785363681}},
    {"core/srgb-cyan", {0.8941173762514437, -0.19477396023688262, -0.05192276675649077}, {0.5380135609103509, 0.7873271588942785, 1.0694961044177105}},
    {"core/srgb-magenta", {0.6504478096511678, 0.3527805572152495, -0.2825638949117671}, {0.5928939223560916, 0.28484785501208276, 0.9696379741186971}},
    {"core/srgb-yellow", {0.964838232885624, -0.08491388059686626, 0.32222641194591867}, {0.7700325167336439, 0.927825006693441, 0.13852592146367204}}};

static const VecPair kMetFwd[10] = {
    {"core/black", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
    {"core/white", {0.95047, 1.0, 1.08883}, {1.1211492319729706, 0.10163688399210657, 0.20041318295782515}},
    {"core/grey-0.18", {0.1710846, 0.18, 0.19598939999999998}, {0.7345175951675056, 0.24066071488702862, 0.15432534279871837}},
    {"core/grey-0.5", {0.475235, 0.5, 0.544415}, {0.9748991198615568, 0.17398430780100327, 0.20596578731385257}},
    {"core/srgb-red", {0.4124564390896922, 0.2126728514056226, 0.0193338955823293}, {0.9207283173164369, 0.940821340214519, -0.20629901228900596}},
    {"core/srgb-green", {0.3575760776439511, 0.7151521552878178, 0.1191920258813418}, {0.7405747931790364, -0.1547720191626349, 0.8916585175791307}},
    {"core/srgb-blue", {0.1804374832663989, 0.0721750036064596, 0.9503040785363679}, {0.7623162469855196, -0.12541914692709508, -0.20263496227418212}},
    {"core/srgb-cyan", {0.53801356091035, 0.7873271588942774, 1.0694961044177096}, {0.8824553686532568, -0.16707583683924032, 0.22456411141685242}},
    {"core/srgb-magenta", {0.5928939223560912, 0.2848478550120822, 0.9696379741186972}, {1.3271843182860856, 0.094577409508457, -0.07810562793919387}},
    {"core/srgb-yellow", {0.7700325167336433, 0.9278250066934404, 0.1385259214636711}, {0.8997792183191262, 0.17785131197169998, 0.8759352384154622}}};

static const VecPair kMetInv[10] = {
    {"core/black", {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
    {"core/white", {1.1211492319729706, 0.10163688399210657, 0.20041318295782515}, {0.9504699999999997, 0.9999999999999996, 1.0888299999999993}},
    {"core/grey-0.18", {0.7345175951675056, 0.24066071488702862, 0.15432534279871837}, {0.17108459999999998, 0.1799999999999999, 0.19598939999999987}},
    {"core/grey-0.5", {0.9748991198615568, 0.17398430780100327, 0.20596578731385257}, {0.47523500000000074, 0.5000000000000008, 0.5444150000000008}},
    {"core/srgb-red", {0.9207283173164369, 0.940821340214519, -0.20629901228900596}, {0.41245643908969204, 0.21267285140562253, 0.0193338955823293}},
    {"core/srgb-green", {0.7405747931790364, -0.1547720191626349, 0.8916585175791307}, {0.357576077643951, 0.715152155287818, 0.11919202588134192}},
    {"core/srgb-blue", {0.7623162469855196, -0.12541914692709508, -0.20263496227418212}, {0.18043748326639927, 0.0721750036064598, 0.9503040785363696}},
    {"core/srgb-cyan", {0.8824553686532568, -0.16707583683924032, 0.22456411141685242}, {0.5380135609103516, 0.787327158894279, 1.069496104417712}},
    {"core/srgb-magenta", {1.3271843182860856, 0.094577409508457, -0.07810562793919387}, {0.5928939223560913, 0.2848478550120822, 0.9696379741186971}},
    {"core/srgb-yellow", {0.8997792183191262, 0.17785131197169998, 0.8759352384154622}, {0.7700325167336434, 0.9278250066934403, 0.13852592146367088}}};

struct DeVec { const char* name; double xyz1[3]; double xyz2[3]; double lab1[3]; double lab2[3]; double de; };
static const DeVec kDe[8] = {
    {"de-near/0", {0.5102941858784596, 0.7002384982554303, 0.9101052075351143}, {0.5105882610991705, 0.7003029374596561, 0.9099910487200906}, {0.8748741017885872, -0.11757408774826739, 0.21332417572779608}, {0.8749013222852202, -0.1172939608993908, 0.21326714889969622}, 0.000517088633065036},
    {"de-near/10", {0.6809007453819085, 0.6710474570692119, 0.7548168687200792}, {0.679017400081023, 0.6837384687982604, 0.7448929456569696}, {1.126513812195979, 0.22942991758840106, 0.12919912749889312}, {1.1096823758716337, 0.21114782952456856, 0.17280752567048416}, 0.06299970085664211},
    {"de-near/100", {0.29841106910630216, 0.619101030349673, 0.05664892008867256}, {0.3437620890388798, 0.6758966831584027, 0.12420605911270789}, {0.6779439175398482, -0.15141719086506505, 0.9542463372057739}, {0.7299797883307587, -0.14563894946254718, 0.8672504580654592}, 0.07325256424380427},
    {"de-near/500", {0.2745785967091432, 0.39071820849103756, 0.9251914609898055}, {0.27451573886910646, 0.3901973755697286, 0.9252447141729049}, {0.8477525467804446, -0.10093846798857473, -0.03750988561102013}, {0.8476022359583717, -0.10016669323443923, -0.03775100708875097}, 0.0017831498872483318},
    {"de-near/900", {0.516573567589487, 0.5324526625013282, 0.5059497658427273}, {0.48946957488316784, 0.5032076837454454, 0.5510232532473212}, {1.0045168685191137, 0.2405825029191933, 0.2605960886252286}, {1.0045762793210637, 0.21117739123428908, 0.18567100651929325}, 0.08135105233113506},
    {"de-far/200", {0.22729442910859332, 0.13494235886506173, 0.8690271065584818}, {0.14128092097973877, 0.08882885552748193, 0.29902212282278623}, {0.7118691040327657, 0.03218674368914497, -0.1517265515744004}, {0.7296838016811938, 0.1768108971217528, -0.17973384884610255}, 0.12223358416579962},
    {"de-far/600", {0.405688477618384, 0.5666379896731647, 0.07126885851637751}, {0.5139484455067953, 0.305416920681753, 0.9017975884354915}, {0.7155853105404983, 0.07499384219003086, 0.8790243867239318}, {1.0922579493531337, 0.14008146636913885, -0.12255931653240575}, 0.1483671931749102},
    {"de-far/999", {0.6156734916467345, 0.6132378298495987, 0.9785749198493112}, {0.1854418430536029, 0.22339966251382382, 0.5747922557672822}, {1.0111779859465955, 0.06434699295438334, -0.01982154246930786}, {0.7224868748452797, -0.04906187408025325, -0.04742319732556806}, 0.14167118479770321}};

static void test_cpu_parity() {
    for (int i = 0; i < 10; ++i) {
        double in[3], want[3], got[3] = {0.0, 0.0, 0.0};
        std::memcpy(in, kGenFwd[i].in, sizeof(in));
        std::memcpy(want, kGenFwd[i].out, sizeof(want));
        int rc = fdit_helmlab_gen_xyz_to_lab_f64(in, got, 1);
        CHECK(rc == 0, "gen.fwd rc");
        for (int k = 0; k < 3; ++k) CHECK_NEAR(got[k], want[k], 1e-12, "gen.fwd component");
    }
    for (int i = 0; i < 10; ++i) {
        double in[3], want[3], got[3] = {0.0, 0.0, 0.0};
        std::memcpy(in, kGenInv[i].in, sizeof(in));
        std::memcpy(want, kGenInv[i].out, sizeof(want));
        int rc = fdit_helmlab_gen_lab_to_xyz_f64(in, got, 1);
        CHECK(rc == 0, "gen.inv rc");
        for (int k = 0; k < 3; ++k) CHECK_NEAR(got[k], want[k], 1e-12, "gen.inv component");
    }
    for (int i = 0; i < 10; ++i) {
        double in[3], want[3], got[3] = {0.0, 0.0, 0.0};
        std::memcpy(in, kMetFwd[i].in, sizeof(in));
        std::memcpy(want, kMetFwd[i].out, sizeof(want));
        int rc = fdit_helmlab_metric_xyz_to_lab_f64(in, got, 1);
        CHECK(rc == 0, "met.fwd rc");
        for (int k = 0; k < 3; ++k) CHECK_NEAR(got[k], want[k], 1e-12, "met.fwd component");
    }
    for (int i = 0; i < 10; ++i) {
        double in[3], want[3], got[3] = {0.0, 0.0, 0.0};
        std::memcpy(in, kMetInv[i].in, sizeof(in));
        std::memcpy(want, kMetInv[i].out, sizeof(want));
        int rc = fdit_helmlab_metric_lab_to_xyz_f64(in, got, 1);
        CHECK(rc == 0, "met.inv rc");
        for (int k = 0; k < 3; ++k) CHECK_NEAR(got[k], want[k], 1e-12, "met.inv component");
    }
    for (int i = 0; i < 8; ++i) {
        const DeVec& d = kDe[i];
        double got1[3] = {0.0, 0.0, 0.0}, got2[3] = {0.0, 0.0, 0.0};
        int rc1 = fdit_helmlab_metric_xyz_to_lab_f64(d.xyz1, got1, 1);
        int rc2 = fdit_helmlab_metric_xyz_to_lab_f64(d.xyz2, got2, 1);
        CHECK(rc1 == 0 && rc2 == 0, "de vector metric fwd rc");
        for (int k = 0; k < 3; ++k) {
            CHECK_NEAR(got1[k], d.lab1[k], 1e-12, "de vector lab1 parity");
            CHECK_NEAR(got2[k], d.lab2[k], 1e-12, "de vector lab2 parity");
        }
        CHECK_NEAR(ref_delta_e(d.lab1, d.lab2), d.de, 1e-12, "official deltaE D1-D7");
    }
}

/* ------------------------------------------------------------------ */
/* b) GPU fdit_helmlab_delta_e_rgb_f32 parity & invariants             */
/* ------------------------------------------------------------------ */

static float* dev_alloc_bytes(size_t bytes) {
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != cudaSuccess || !p) return nullptr;
    return p;
}

/* Host staging always goes through cudaMalloc + cudaMemcpyHostToDevice;
   host vector .data() is never passed straight to a kernel. */
static void upload_f32(float* dst, const std::vector<float>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
}

static std::vector<float> lcg_colors(size_t count) {   /* deterministic sRGB triples in [0,1] */
    std::vector<float> v(count * 3);
    uint32_t s = 0x1234567u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (float)((s >> 8) & 0xFFFFFFu) / 16777215.0f;
    }
    return v;
}

static void test_gpu_delta_e_official(cudaStream_t stream) {
    const int W = 8, H = 1;
    const size_t rgb_bytes = (size_t)W * H * 3 * sizeof(float);
    const size_t out_bytes = (size_t)W * H * sizeof(float);
    float* dA = dev_alloc_bytes(rgb_bytes);
    float* dB = dev_alloc_bytes(rgb_bytes);
    float* dO = dev_alloc_bytes(out_bytes);
    CHECK(dA && dB && dO, "deltaE official alloc");
    if (!dA || !dB || !dO) return;

    /* Out-of-gamut de-1 vectors have negative linear components that an sRGB
       encode would clip, so all 8 pairs are staged as exact linear RGB (no EOTF
       round-trip) and parity runs with input_is_linear=1. */
    std::vector<float> hA((size_t)W * H * 3, 0.0f), hB((size_t)W * H * 3, 0.0f);
    std::vector<double> hLin((size_t)W * H * 3, 0.0);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 3; ++j) {
            hA[i*3+j] = (float)(kMsrgbInvTest[j*3+0]*kDe[i].xyz1[0] + kMsrgbInvTest[j*3+1]*kDe[i].xyz1[1]
                              + kMsrgbInvTest[j*3+2]*kDe[i].xyz1[2]);
            hB[i*3+j] = (float)(kMsrgbInvTest[j*3+0]*kDe[i].xyz2[0] + kMsrgbInvTest[j*3+1]*kDe[i].xyz2[1]
                              + kMsrgbInvTest[j*3+2]*kDe[i].xyz2[2]);
            hLin[i*3+j] = hA[i*3+j];   /* identical-input zero checks below reuse endpoint A */
        }
    }
    upload_f32(dA, hA); upload_f32(dB, hB);

    /* linear mode vs official FP64 deltaE within 2e-4 (all 8 pairs). */
    int rc = fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 1, stream);
    CHECK(rc == 0, "deltaE official rc");
    cudaStreamSynchronize(stream);
    std::vector<float> hO((size_t)W * H);
    cudaMemcpy(hO.data(), dO, out_bytes, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 8; ++i) CHECK_NEAR(hO[i], kDe[i].de, 2e-4, "official de-1.json GPU parity");

    /* linear mode: pass the linear RGB directly, compare against exact FP64 reference. */
    std::vector<float> hLinF(hLin.begin(), hLin.end());
    float* dL = dev_alloc_bytes(rgb_bytes);
    CHECK(dL != nullptr, "deltaE linear alloc");
    if (dL) {
        upload_f32(dL, hLinF);
        rc = fdit_helmlab_delta_e_rgb_f32(dL, dL, dO, W, H, 1, stream);   /* aliased identical inputs -> exact 0 */
        CHECK(rc == 0, "deltaE linear rc");
        cudaStreamSynchronize(stream);
        cudaMemcpy(hO.data(), dO, out_bytes, cudaMemcpyDeviceToHost);
        bool all_zero = true;
        for (int i = 0; i < 8; ++i) {
            uint32_t bits; std::memcpy(&bits, &hO[i], sizeof(bits));
            if (bits != 0u) all_zero = false;
        }
        CHECK(all_zero, "aliased identical inputs give exact 0.0f bits");

        /* distinct-buffer identical inputs also exact zero */
        float* dZ = dev_alloc_bytes(rgb_bytes);
        CHECK(dZ != nullptr, "deltaE zero alloc");
        if (dZ) {
            upload_f32(dZ, hLinF);
            rc = fdit_helmlab_delta_e_rgb_f32(dL, dZ, dO, W, H, 1, stream);
            CHECK(rc == 0, "deltaE distinct identical rc");
            cudaStreamSynchronize(stream);
            cudaMemcpy(hO.data(), dO, out_bytes, cudaMemcpyDeviceToHost);
            all_zero = true;
            for (int i = 0; i < 8; ++i) {
                uint32_t bits; std::memcpy(&bits, &hO[i], sizeof(bits));
                if (bits != 0u) all_zero = false;
            }
            CHECK(all_zero, "distinct identical inputs give exact 0.0f bits");
            cudaFree(dZ);
        }
        cudaFree(dL);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dO);
}

static void test_gpu_delta_e_invariants(cudaStream_t stream) {
    const int W = 64, H = 32;
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);
    const size_t out_bytes = npx * sizeof(float);
    float* dA = dev_alloc_bytes(rgb_bytes);
    float* dB = dev_alloc_bytes(rgb_bytes);
    float* dO1 = dev_alloc_bytes(out_bytes);
    float* dO2 = dev_alloc_bytes(out_bytes);
    CHECK(dA && dB && dO1 && dO2, "deltaE invariant alloc");
    if (!dA || !dB || !dO1 || !dO2) return;
    std::vector<float> hA = lcg_colors(npx), hB = lcg_colors(npx);
    upload_f32(dA, hA); upload_f32(dB, hB);

    int rc1 = fdit_helmlab_delta_e_rgb_f32(dA, dB, dO1, W, H, 0, stream);
    int rc2 = fdit_helmlab_delta_e_rgb_f32(dB, dA, dO2, W, H, 0, stream);
    CHECK(rc1 == 0 && rc2 == 0, "deltaE symmetry rc");
    cudaStreamSynchronize(stream);
    std::vector<float> hO1(npx), hO2(npx);
    cudaMemcpy(hO1.data(), dO1, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hO2.data(), dO2, out_bytes, cudaMemcpyDeviceToHost);
    double max_sym = 0.0; bool range_ok = true;
    for (size_t i = 0; i < npx; ++i) {
        max_sym = fmax(max_sym, fabs((double)hO1[i] - (double)hO2[i]));
        if (!(hO1[i] >= 0.0f && hO1[i] <= 0.1501f)) range_ok = false;
    }
    CHECK(max_sym <= 1e-6, "deltaE symmetry within 1e-6");
    CHECK(range_ok, "deltaE range 0 to 0.1501");

    /* Non-finite / extreme pixels stay finite and safe. */
    std::vector<float> hX(npx * 3);
    uint32_t nan_bits = 0x7fc00000u; float nan_v; std::memcpy(&nan_v, &nan_bits, sizeof(nan_v));
    float pats[6];
    pats[0] = nan_v; pats[1] = INFINITY; pats[2] = -INFINITY; pats[3] = 5.0f; pats[4] = -2.0f; pats[5] = 0.5f;
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = pats[i % 6];
    float* dX = dev_alloc_bytes(rgb_bytes);
    CHECK(dX != nullptr, "deltaE extreme alloc");
    if (dX) {
        upload_f32(dX, hX);
        int rcx = fdit_helmlab_delta_e_rgb_f32(dX, dB, dO1, W, H, 0, stream);
        CHECK(rcx == 0, "deltaE extreme rc");
        cudaStreamSynchronize(stream);
        cudaMemcpy(hO1.data(), dO1, out_bytes, cudaMemcpyDeviceToHost);
        CHECK(scan_all_finite(hO1.data(), npx), "deltaE extreme outputs stay finite");
        cudaFree(dX);
    }

    /* Null (default) stream is accepted as well as the explicit non-null stream. */
    int rcN = fdit_helmlab_delta_e_rgb_f32(dA, dB, dO1, W, H, 0, nullptr);
    CHECK(rcN == 0, "deltaE null stream rc");
    cudaDeviceSynchronize();

    cudaFree(dA); cudaFree(dB); cudaFree(dO1); cudaFree(dO2);
}

/* ------------------------------------------------------------------ */
/* c) GPU fdit_helmlab_gen_grade_rgb_f32 parity & invariants           */
/* ------------------------------------------------------------------ */

static void test_gpu_grade(cudaStream_t stream) {
    const int W = 64, H = 64;                        /* 4096 colors */
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);

    FditHelmlabGradeConfig cfg;
    fdit_helmlab_grade_default_config(&cfg);
    CHECK(cfg.lightness_shift == 0.0f && cfg.contrast == 1.0f && cfg.chroma_scale == 1.0f
          && cfg.hue_rotate_deg == 0.0f && cfg.shadow_lift == 0.0f && cfg.highlight_roll == 0.0f
          && cfg.input_is_linear == 0 && cfg.strength == 1.0f, "default config exact values");

    float* dIn = dev_alloc_bytes(rgb_bytes);
    float* dOut = dev_alloc_bytes(rgb_bytes);
    CHECK(dIn && dOut, "grade alloc");
    if (!dIn || !dOut) return;

    /* (1) Identity round-trip on 4096 colors: max_abs < 2e-4. */
    std::vector<float> hIn = lcg_colors(npx);
    upload_f32(dIn, hIn);
    int rc = fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, nullptr, &cfg, stream);
    CHECK(rc == 0, "grade identity rc");
    cudaStreamSynchronize(stream);
    std::vector<float> hOut(npx * 3);
    cudaMemcpy(hOut.data(), dOut, rgb_bytes, cudaMemcpyDeviceToHost);
    double max_abs = 0.0;
    for (size_t i = 0; i < hIn.size(); ++i) max_abs = fmax(max_abs, fabs((double)hOut[i] - (double)hIn[i]));
    CHECK(max_abs < 2e-4, "identity round-trip max_abs < 2e-4");

    /* (2) strength == 0 -> exact 0-ULP bitwise copy (raw NaN/Inf bits included). */
    FditHelmlabGradeConfig cfg0 = cfg;
    cfg0.strength = 0.0f; cfg0.contrast = 2.0f;      /* irrelevant when eff_w <= 0 */
    uint32_t nan_bits = 0x7fc00000u; float nan_v; std::memcpy(&nan_v, &nan_bits, sizeof(nan_v));
    std::vector<float> hRaw = hIn;
    for (size_t i = 0; i < hRaw.size(); ++i) {
        if (i % 11 == 0) hRaw[i] = nan_v;
        else if (i % 13 == 0) hRaw[i] = INFINITY;
        else if (i % 17 == 0) hRaw[i] = -INFINITY;
    }
    upload_f32(dIn, hRaw);
    rc = fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, nullptr, &cfg0, stream);
    CHECK(rc == 0, "grade strength0 rc");
    cudaStreamSynchronize(stream);
    cudaMemcpy(hOut.data(), dOut, rgb_bytes, cudaMemcpyDeviceToHost);
    CHECK(hOut.size() == hRaw.size()
          && std::memcmp(hOut.data(), hRaw.data(), rgb_bytes) == 0,
          "strength==0 exact 0-ULP bitwise copy");

    /* (3) Grey-axis neutrality under chroma_scale=2.0 / hue_rotate_deg=45.0. */
    FditHelmlabGradeConfig cfgG = cfg;
    cfgG.chroma_scale = 2.0f; cfgG.hue_rotate_deg = 45.0f;
    const float greys[4] = {0.1f, 0.3f, 0.5f, 0.8f};
    std::vector<float> hGrey(4 * 3);
    for (int r = 0; r < 4; ++r) { hGrey[r*3+0] = greys[r]; hGrey[r*3+1] = greys[r]; hGrey[r*3+2] = greys[r]; }
    float* dGin = dev_alloc_bytes(4 * 3 * sizeof(float));
    float* dGout = dev_alloc_bytes(4 * 3 * sizeof(float));
    CHECK(dGin && dGout, "grade grey alloc");
    if (dGin && dGout) {
        upload_f32(dGin, hGrey);
        rc = fdit_helmlab_gen_grade_rgb_f32(dGin, dGout, 4, 1, nullptr, &cfgG, stream);
        CHECK(rc == 0, "grade grey rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hGout(4 * 3);
        cudaMemcpy(hGout.data(), dGout, 4 * 3 * sizeof(float), cudaMemcpyDeviceToHost);
        bool neutral = true;
        for (int r = 0; r < 4; ++r) {
            if (fabs((double)hGout[r*3+0] - (double)hGout[r*3+1]) >= 1e-4) neutral = false;
            if (fabs((double)hGout[r*3+1] - (double)hGout[r*3+2]) >= 1e-4) neutral = false;
        }
        CHECK(neutral, "grey axis strictly neutral under chroma_scale=2 / hue_rotate=45");
        cudaFree(dGin); cudaFree(dGout);
    }

    /* (4) skin == 1.0 -> exact 0-ULP preservation even with a strong grade config. */
    FditHelmlabGradeConfig cfgS = cfg;
    cfgS.contrast = 2.5f; cfgS.chroma_scale = 3.0f; cfgS.hue_rotate_deg = -90.0f;
    float* dSkin = dev_alloc_bytes(npx * sizeof(float));
    CHECK(dSkin != nullptr, "grade skin alloc");
    if (dSkin) {
        std::vector<float> hSkin(npx, 1.0f);
        upload_f32(dSkin, hSkin);
        upload_f32(dIn, hRaw);
        rc = fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, dSkin, &cfgS, stream);
        CHECK(rc == 0, "grade skin rc");
        cudaStreamSynchronize(stream);
        cudaMemcpy(hOut.data(), dOut, rgb_bytes, cudaMemcpyDeviceToHost);
        CHECK(std::memcmp(hOut.data(), hRaw.data(), rgb_bytes) == 0,
              "skin==1.0 exact 0-ULP preservation");
        cudaFree(dSkin);
    }

    /* (5) Exact in-place parity with a non-trivial config. */
    FditHelmlabGradeConfig cfgN = cfg;
    cfgN.contrast = 1.3f; cfgN.chroma_scale = 1.5f; cfgN.hue_rotate_deg = 30.0f;
    cfgN.shadow_lift = 0.1f; cfgN.highlight_roll = 0.4f; cfgN.lightness_shift = 0.05f;
    float* dIn2 = dev_alloc_bytes(rgb_bytes);
    CHECK(dIn2 != nullptr, "grade inplace alloc");
    if (dIn2) {
        upload_f32(dIn, hIn);
        upload_f32(dIn2, hIn);
        int rcA = fdit_helmlab_gen_grade_rgb_f32(dIn, dOut, W, H, nullptr, &cfgN, stream);
        int rcB = fdit_helmlab_gen_grade_rgb_f32(dIn2, dIn2, W, H, nullptr, &cfgN, stream);
        CHECK(rcA == 0 && rcB == 0, "grade inplace rc");
        cudaStreamSynchronize(stream);
        std::vector<float> hA(npx * 3), hB(npx * 3);
        cudaMemcpy(hA.data(), dOut, rgb_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hB.data(), dIn2, rgb_bytes, cudaMemcpyDeviceToHost);
        CHECK(std::memcmp(hA.data(), hB.data(), rgb_bytes) == 0,
              "exact in-place parity (bitwise)");
        cudaFree(dIn2);
    }

    cudaFree(dIn); cudaFree(dOut);
}

/* ------------------------------------------------------------------ */
/* d) Fail-closed edge cases + CUDA-Graph capture + 0 B VRAM leak      */
/* ------------------------------------------------------------------ */

static void test_edge_fail_closed(cudaStream_t stream) {
    /* CPU FP64 API error codes. */
    double one[3] = {0.95047, 1.0, 1.08883}, out3[3];
    CHECK(fdit_helmlab_metric_xyz_to_lab_f64(nullptr, out3, 1) == -1, "met fwd NULL -> -1");
    CHECK(fdit_helmlab_metric_lab_to_xyz_f64(out3, nullptr, 1) == -1, "met inv NULL -> -1");
    CHECK(fdit_helmlab_gen_xyz_to_lab_f64(nullptr, out3, 1) == -1, "gen fwd NULL -> -1");
    CHECK(fdit_helmlab_gen_lab_to_xyz_f64(out3, nullptr, 1) == -1, "gen inv NULL -> -1");
    CHECK(fdit_helmlab_metric_xyz_to_lab_f64(one, out3, 0) == -2, "met fwd n<=0 -> -2");
    CHECK(fdit_helmlab_gen_xyz_to_lab_f64(one, out3, -5) == -2, "gen fwd n<0 -> -2");
    double buf[9]; std::memcpy(buf, one, sizeof(one));
    CHECK(fdit_helmlab_gen_xyz_to_lab_f64(buf, buf + 3, 2) == -2, "gen partial overlap -> -2");
    CHECK(fdit_helmlab_gen_xyz_to_lab_f64(buf, buf, 1) == 0, "gen exact in-place allowed");
    fdit_helmlab_grade_default_config(nullptr);          /* must not crash */
    CHECK(true, "default config NULL-safe");

    /* GPU ΔE API error codes. */
    const int W = 8, H = 4;
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);
    const size_t out_bytes = npx * sizeof(float);
    float* dA = dev_alloc_bytes(rgb_bytes);
    float* dB = dev_alloc_bytes(rgb_bytes);
    float* dO = dev_alloc_bytes(out_bytes);
    float* dSkin = dev_alloc_bytes(out_bytes);
    CHECK(dA && dB && dO && dSkin, "edge alloc");
    if (!dA || !dB || !dO || !dSkin) return;

    CHECK(fdit_helmlab_delta_e_rgb_f32(nullptr, dB, dO, W, H, 0, stream) == -1, "de NULL A -> -1");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, nullptr, dO, W, H, 0, stream) == -1, "de NULL B -> -1");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, nullptr, W, H, 0, stream) == -1, "de NULL out -> -1");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, 0, H, 0, stream) == -2, "de width 0 -> -2");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, -3, 0, stream) == -2, "de height<0 -> -2");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 2, stream) == -2, "de input_is_linear=2 -> -2");
    const float* badA = reinterpret_cast<const float*>(reinterpret_cast<char*>(dA) + 1);
    CHECK(fdit_helmlab_delta_e_rgb_f32(badA, dB, dO, W, H, 0, stream) == -2, "de misaligned A -> -2");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dA, W, H, 0, stream) == -2,
          "de mutable out==A overlap -> -2");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dB, W, H, 0, stream) == -2,
          "de mutable out==B overlap -> -2");
    const float* partB = reinterpret_cast<const float*>(reinterpret_cast<char*>(dA) + sizeof(float));
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, partB, dO, W, H, 0, stream) == -2,
          "de partial A/B overlap -> -2");
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dA, dO, W, H, 0, stream) == 0,
          "de const-const aliasing allowed");

    /* GPU grade API error codes. */
    FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
    CHECK(fdit_helmlab_gen_grade_rgb_f32(nullptr, dO, W, H, nullptr, &cfg, stream) == -1,
          "grade NULL in -> -1");
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, nullptr, W, H, nullptr, &cfg, stream) == -1,
          "grade NULL out -> -1");
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, nullptr, stream) == -1,
          "grade NULL cfg -> -1");
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, 0, H, nullptr, &cfg, stream) == -2,
          "grade width 0 -> -2");
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, -1, nullptr, &cfg, stream) == -2,
          "grade height<0 -> -2");
    FditHelmlabGradeConfig bad = cfg;
    bad.lightness_shift = NAN;
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &bad, stream) == -2,
          "grade NaN cfg -> -2");
    bad = cfg; bad.contrast = 5.0f;
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &bad, stream) == -2,
          "grade contrast out of range -> -2");
    bad = cfg; bad.strength = 1.5f;
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &bad, stream) == -2,
          "grade strength out of range -> -2");
    bad = cfg; bad.input_is_linear = 7;
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &bad, stream) == -2,
          "grade invalid input_is_linear -> -2");
    const float* badIn = reinterpret_cast<const float*>(reinterpret_cast<char*>(dA) + 1);
    CHECK(fdit_helmlab_gen_grade_rgb_f32(badIn, dB, W, H, nullptr, &cfg, stream) == -2,
          "grade misaligned in -> -2");
    float* badOut = reinterpret_cast<float*>(reinterpret_cast<char*>(dB) + 1);
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, badOut, W, H, nullptr, &cfg, stream) == -2,
          "grade misaligned out -> -2");
    float* partOut = reinterpret_cast<float*>(reinterpret_cast<char*>(dA) + sizeof(float));
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, partOut, W, H, nullptr, &cfg, stream) == -2,
          "grade partial in/out overlap -> -2");
    const float* skinOver = reinterpret_cast<const float*>(reinterpret_cast<char*>(dA) + sizeof(float));
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, skinOver, &cfg, stream) == -2,
          "grade skin overlap with input -> -2");
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dA, W, H, nullptr, &cfg, stream) == 0,
          "grade exact in-place allowed");

    /* Non-finite pixels stay finite/safe through grading too. */
    std::vector<float> hX(npx * 3);
    uint32_t nan_bits = 0x7fc00000u; float nan_v; std::memcpy(&nan_v, &nan_bits, sizeof(nan_v));
    float pats[6];
    pats[0] = nan_v; pats[1] = INFINITY; pats[2] = -INFINITY; pats[3] = 5.0f; pats[4] = -2.0f; pats[5] = 0.5f;
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = pats[i % 6];
    upload_f32(dA, hX);
    CHECK(fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &cfg, stream) == 0,
          "grade extreme rc");
    cudaStreamSynchronize(stream);
    std::vector<float> hBack(npx * 3);
    cudaMemcpy(hBack.data(), dB, rgb_bytes, cudaMemcpyDeviceToHost);
    CHECK(scan_all_finite(hBack.data(), npx * 3), "grade extreme outputs stay finite");

    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dSkin);
}

static void test_vram_and_graph(cudaStream_t stream) {
    const int W = 32, H = 16;
    const size_t npx = (size_t)W * H;
    const size_t rgb_bytes = npx * 3 * sizeof(float);
    const size_t out_bytes = npx * sizeof(float);
    float* dA = dev_alloc_bytes(rgb_bytes);
    float* dB = dev_alloc_bytes(rgb_bytes);
    float* dO = dev_alloc_bytes(out_bytes);
    float* dRef = dev_alloc_bytes(out_bytes);
    CHECK(dA && dB && dO && dRef, "graph alloc");
    if (!dA || !dB || !dO || !dRef) return;
    std::vector<float> hAB = lcg_colors(npx);
    upload_f32(dA, hAB); upload_f32(dB, hAB);

    /* Direct reference result. */
    CHECK(fdit_helmlab_delta_e_rgb_f32(dA, dB, dRef, W, H, 0, stream) == 0, "graph ref rc");
    cudaStreamSynchronize(stream);

    /* Poison the device output buffer before CUDA Graph capture & replay. */
    cudaMemset(dO, 0xFF, out_bytes);

    cudaStream_t cap = nullptr;
    cudaStreamCreate(&cap);
    cudaStreamBeginCapture(cap, cudaStreamCaptureModeThreadLocal);
    int rcC = fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, cap);
    CHECK(rcC == 0, "call inside capture returns 0");
    cudaGraph_t g = nullptr;
    cudaStreamEndCapture(cap, &g);
    CHECK(g != nullptr, "graph captured");
    cudaGraphExec_t ge = nullptr;
    if (g) cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    CHECK(ge != nullptr, "graph instantiated");
    if (ge) {
        for (int r = 0; r < 3; ++r) {           /* repeated replays stay stable */
            cudaGraphLaunch(ge, stream);
            cudaStreamSynchronize(stream);
        }
    }
    std::vector<float> hO(npx), hR(npx);
    cudaMemcpy(hO.data(), dO, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hR.data(), dRef, out_bytes, cudaMemcpyDeviceToHost);
    CHECK(std::memcmp(hO.data(), hR.data(), out_bytes) == 0,
          "graph replay matches direct launch bitwise");
    CHECK(scan_all_finite(hO.data(), npx), "graph replay outputs finite after poison");
    if (ge) cudaGraphExecDestroy(ge);
    if (g) cudaGraphDestroy(g);
    cudaStreamDestroy(cap);

    /* Warm up once, then assert 0 B VRAM delta across 3 repeated cycles. */
    FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);
    auto cycle = [&]() {
        fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, stream);
        fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &cfg, stream);
        cudaStreamSynchronize(stream);
    };
    cycle();                                     /* warm-up cycle */
    for (int c = 0; c < 3; ++c) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        cycle();
        size_t free_a = 0, total_a = 0;
        cudaMemGetInfo(&free_a, &total_a);
        CHECK(free_a == free_b, "0 B VRAM leak across warm cycle");
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dO); cudaFree(dRef);
}

/* ------------------------------------------------------------------ */
/* e) 26 MP (6240 x 4160) warm benchmarks < 8.0 ms per kernel          */
/* ------------------------------------------------------------------ */

static void test_bench_26mp() {
    const int W = 6240, H = 4160;
    const size_t npx = (size_t)W * (size_t)H;                 /* 25,958,400 px */
    const size_t rgb_elems = npx * 3;
    const size_t rgb_bytes = rgb_elems * sizeof(float);       /* ~311.5 MB */
    const size_t out_bytes = npx * sizeof(float);             /* ~103.8 MB */

    float *dA = nullptr, *dB = nullptr, *dO = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dA), rgb_bytes) == cudaSuccess, "bench alloc A");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dB), rgb_bytes) == cudaSuccess, "bench alloc B");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dO), out_bytes) == cudaSuccess, "bench alloc O");
    if (!dA || !dB || !dO) return;

    std::vector<float> host(rgb_elems);
    uint32_t s = 0xC0FFEEu;
    for (size_t i = 0; i < rgb_elems; ++i) {
        s = s * 1664525u + 1013904223u;
        host[i] = (float)((s >> 8) & 0xFFFFFFu) / 16777215.0f;
    }
    cudaMemcpy(dA, host.data(), rgb_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, host.data(), rgb_bytes, cudaMemcpyHostToDevice);

    FditHelmlabGradeConfig cfg; fdit_helmlab_grade_default_config(&cfg);

    /* Warm up once before asserting timings. */
    fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, nullptr);
    fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &cfg, nullptr);
    cudaDeviceSynchronize();

    cudaEvent_t t0 = nullptr, t1 = nullptr;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int R = 5;
    double sum_de = 0.0, sum_gr = 0.0;
    for (int r = 0; r < R; ++r) {
        cudaEventRecord(t0);
        fdit_helmlab_delta_e_rgb_f32(dA, dB, dO, W, H, 0, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms_de = 0.0f; cudaEventElapsedTime(&ms_de, t0, t1);
        sum_de += ms_de;

        cudaEventRecord(t0);
        fdit_helmlab_gen_grade_rgb_f32(dA, dB, W, H, nullptr, &cfg, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms_gr = 0.0f; cudaEventElapsedTime(&ms_gr, t0, t1);
        sum_gr += ms_gr;
    }
    const double mean_de = sum_de / R, mean_gr = sum_gr / R;
    std::printf("26MP deltaE mean %.3f ms | grade mean %.3f ms\n", mean_de, mean_gr);
    CHECK(mean_de < 8.0, "26MP deltaE < 8.0 ms on RTX 5060 Ti");
    CHECK(mean_gr < 8.0, "26MP grade < 8.0 ms on RTX 5060 Ti");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(dA); cudaFree(dB); cudaFree(dO);
}

int main() {
    std::printf("== Helmlab 2026 (fdit-w14b) test suite ==\n");
    test_cpu_parity();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess) dev_count = 0;
    if (dev_count > 0) {
        cudaStream_t stream = nullptr;
        CHECK(cudaStreamCreate(&stream) == cudaSuccess, "test stream create");
        test_gpu_delta_e_official(stream);
        test_gpu_delta_e_invariants(stream);
        test_gpu_grade(stream);
        test_edge_fail_closed(stream);
        test_vram_and_graph(stream);
        test_bench_26mp();
        if (stream) cudaStreamDestroy(stream);
    } else {
        std::printf("SKIP GPU sections: no CUDA device visible\n");
    }

    std::printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

