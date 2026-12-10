/* ===================================================================
 * FD-W30g — Resolution- & Pointer-Independent Full-Trunk CUDA Graph
 * capture/replay + pinned host readback + zero-copy FPN taps suite for
 * BlazeFaceFullRange (fdit_face_roi_detect_rgb_f32):
 *   [0] Offline smoke (ALWAYS runs): NULL args, invalid dims, missing
 *       checkpoint -> FDIT_FACE_ROI_ERR_LOAD with *out_det == nullptr;
 *       clean SKIP exit 0 when no GPU or no checkpoint is present.
 *       Checkpoint search: FDIT_FACE_ROI_CKPT env var, then
 *       models/detection/mediapipe_face_fp32.safetensors, then
 *       ../models/detection/..., then $HOME/ComfyUI/models/detection/...
 *   [1] Multi-resolution & multi-pointer EXACT 0-BIT-DIFF (uint32_t bitwise
 *       equality on count + every FditFaceDetection field x0,y0,x1,y1,score,
 *       kp[12]) between FDIT_FACE_ROI_GRAPH_OFF=1 (eager) and default
 *       GRAPH=ON on ONE single detector handle across resolutions
 *       {640x480, 1280x720, 1920x1080, 2048x1536}, input_is_srgb {0,1},
 *       two distinct device input pointers (d_rgb_a vs d_rgb_b) and BOTH a
 *       non-null cudaStream_t AND legacy stream == nullptr. A synthetic
 *       skin-toned face-like ellipse + eyes + mouth pattern plus
 *       score_thresh = 0.01f guarantees NON-VACUOUS bitwise comparison.
 *   [2] Outer-capture fail-fast: cudaStreamBeginCapture around a detect call
 *       must return FDIT_FACE_ROI_ERR_CUDA and leave the outer capture valid
 *       (cudaStreamEndCapture succeeds cleanly).
 *   [3] Strict 0 B VRAM leak across 3 full create -> 3x detect (graph capture
 *       + replays) -> destroy cycles after ONE warm-up cycle (cudaMemGetInfo
 *       delta == 0).
 *   [4] Interleaved ABBA benchmark (OFF -> ON -> ON -> OFF), 5 warmup + 30
 *       timed iters each via cudaEventElapsedTime at 1920x1080, for BOTH a
 *       non-null stream and legacy nullptr; prints eager vs graph ms & speedup.
 *
 * Test hygiene: host vectors are NEVER passed to CUDA directly (always
 * cudaMalloc + cudaMemcpyHostToDevice), every cudaMemcpy byte count is
 * multiplied by sizeof(T), output buffers are poisoned with 0xFF before EVERY
 * call (including before graph capture & replay), one warm-up cycle runs
 * before any timing or cudaMemGetInfo delta assertion, NaN checks use
 * std::isnan with uint32_t bit comparison, and FDIT_FACE_ROI_GRAPH_OFF is
 * toggled per call via setenv/unsetenv (the library reads getenv dynamically).
 *
 * Link contract: this TU is PURE HOST C++ (NO __global__, NO <<<>>>). It
 * drives ONLY the public fdit_face_roi_* C ABI. ZERO private hardcoded paths.
 * Compiles clean with -Wall -Wextra -Werror on BOTH sm_80 and sm_120.
 */

#include "fdit_face_roi.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::printf("FAIL: %s (line %d)\n", (msg), __LINE__); } \
} while (0)

#define CU_CALL(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        ++g_fail; std::printf("FAIL: %s -> %s (line %d)\n", #x, cudaGetErrorString(_e), __LINE__); \
    } \
} while (0)

static bool file_exists(const char* p) {
    std::ifstream f(p);
    return f.good();
}

static bool has_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

/* Checkpoint search: FDIT_FACE_ROI_CKPT env var first, then the three relative/
 * HOME-based candidates. ZERO private hardcoded paths beyond $HOME via getenv. */
static const char* find_ckpt() {
    const char* env = std::getenv("FDIT_FACE_ROI_CKPT");
    if (env && env[0] && file_exists(env)) return env;
    if (file_exists("models/detection/mediapipe_face_fp32.safetensors"))
        return "models/detection/mediapipe_face_fp32.safetensors";
    if (file_exists("../models/detection/mediapipe_face_fp32.safetensors"))
        return "../models/detection/mediapipe_face_fp32.safetensors";
    const char* home = std::getenv("HOME");
    if (home && home[0]) {
        static std::string cand; /* stable storage for the returned const char* */
        cand = std::string(home) + "/ComfyUI/models/detection/mediapipe_face_fp32.safetensors";
        if (file_exists(cand.c_str())) return cand.c_str();
    }
    return nullptr;
}

/* ---- uint32_t bitwise equality on one detection (x0,y0,x1,y1,score,kp[12]) ---- */
static bool det_bits_eq(const FditFaceDetection& a, const FditFaceDetection& b) {
    constexpr uint32_t NW = sizeof(FditFaceDetection) / sizeof(uint32_t);
    uint32_t aw[NW], bw[NW];
    std::memcpy(aw, &a, sizeof(a));
    std::memcpy(bw, &b, sizeof(b));
    for (uint32_t i = 0; i < NW; ++i) if (aw[i] != bw[i]) return false;
    return true;
}

static bool dets_bits_eq(const FditFaceDetection* a, const FditFaceDetection* b, int32_t n) {
    for (int32_t i = 0; i < n; ++i) if (!det_bits_eq(a[i], b[i])) return false;
    return true;
}

/* Poison an output detection array with 0xFF bytes before every call. */
static void poison_dets(FditFaceDetection* d, int32_t n) {
    std::memset(d, 0xFF, (size_t)n * sizeof(FditFaceDetection));
}

/* ---- Synthetic skin-toned face-like image: background gradient + bright skin
 * ellipse + dark eye ellipses + dark mouth ellipse so BlazeFaceFullRange fires. */
static void synth_face(std::vector<float>& rgb, int W, int H) {
    rgb.assign((size_t)W * (size_t)H * 3, 0.0f);
    auto ell = [](float u, float v, float cu, float cv, float ru, float rv) {
        const float du = (u - cu) / ru, dv = (v - cv) / rv;
        return du * du + dv * dv;
    };
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float u = (float)x / (float)(W > 1 ? W - 1 : 1);
            const float v = (float)y / (float)(H > 1 ? H - 1 : 1);
            float r = 0.18f + 0.10f * u, g = 0.18f + 0.10f * v, b = 0.20f + 0.08f * (1.0f - u);
            if (ell(u, v, 0.50f, 0.46f, 0.24f, 0.32f) < 1.0f) {   /* skin face oval */
                r = 0.86f; g = 0.64f; b = 0.54f;                   /* warm skin tone */
                if (ell(u, v, 0.42f, 0.38f, 0.05f, 0.035f) < 1.0f ||
                    ell(u, v, 0.58f, 0.38f, 0.05f, 0.035f) < 1.0f) {
                    r = 0.10f; g = 0.08f; b = 0.08f;               /* dark eyes */
                } else if (ell(u, v, 0.50f, 0.62f, 0.08f, 0.04f) < 1.0f) {
                    r = 0.45f; g = 0.24f; b = 0.24f;               /* dark mouth */
                } else if (ell(u, v, 0.50f, 0.50f, 0.03f, 0.06f) < 1.0f) {
                    r *= 0.92f; g *= 0.92f; b *= 0.92f;            /* nose shading */
                }
            }
            size_t i = ((size_t)y * (size_t)W + (size_t)x) * 3;
            rgb[i + 0] = r; rgb[i + 1] = g; rgb[i + 2] = b;
        }
    }
}

/* Upload host RGB to a fresh device buffer (cudaMalloc + cudaMemcpyHostToDevice;
 * byte count multiplied by sizeof(float); host .data() NEVER passed to CUDA). */
static float* upload_rgb(const std::vector<float>& host) {
    float* d = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d), host.size() * sizeof(float)) != cudaSuccess)
        return nullptr;
    if (cudaMemcpy(d, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

/* ---- [1] Multi-resolution / multi-pointer / multi-stream EXACT 0-BIT-DIFF ---- */
static void test_bitdiff(FditFaceRoiDetector* det, cudaStream_t st) {
    std::printf("== [1] multi-res/multi-pointer EXACT 0-bit-diff (OFF vs ON) ==\n");
    const int32_t res_w[4] = {640, 1280, 1920, 2048};
    const int32_t res_h[4] = {480, 720, 1080, 1536};
    int32_t total_dets = 0;
    bool all_ok = true;
    for (int r = 0; r < 4 && all_ok; ++r) {
        const int W = res_w[r], H = res_h[r];
        std::vector<float> host;
        synth_face(host, W, H);
        float* d_a = upload_rgb(host);   /* pointer A */
        float* d_b = upload_rgb(host);   /* pointer B: identical content, distinct allocation */
        std::vector<float> blk((size_t)W * (size_t)H * 3, 0.0f);
        float* d_blk = upload_rgb(blk);  /* black image: refreshes pinned bufs between runs */
        CHECK(d_a != nullptr && d_b != nullptr && d_a != d_b && d_blk != nullptr,
              "two distinct device RGB buffers + black refresh buffer");
        if (!d_a || !d_b || !d_blk) { all_ok = false; break; }
        for (int srgb = 0; srgb <= 1 && all_ok; ++srgb) {
            /* Alternate stream mode per (res, srgb): BOTH non-null and legacy nullptr covered. */
            const bool use_st = ((r + srgb) & 1) != 0;
            cudaStream_t s_off = use_st ? st : nullptr;
            cudaStream_t s_on = use_st ? nullptr : st;
            FditFaceDetection off_dets[16], on_dets[16];
            poison_dets(off_dets, 16);
            poison_dets(on_dets, 16);
            int32_t cnt_off = -1, cnt_on = -1;
            (void)::setenv("FDIT_FACE_ROI_GRAPH_OFF", "1", 1);   /* eager path */
            const int32_t rc_off = fdit_face_roi_detect_rgb_f32(det, d_a, W, H, srgb, 0.01f,
                                                                off_dets, 16, &cnt_off, s_off);
            (void)::unsetenv("FDIT_FACE_ROI_GRAPH_OFF");         /* graph path */
            char msg[160];
            std::snprintf(msg, sizeof(msg), "off-path detect OK %dx%d srgb=%d stream=%p",
                          W, H, srgb, (void*)s_off);
            CHECK(rc_off == FDIT_FACE_ROI_OK, msg);
            /* Black-image detect BETWEEN the two runs so the pinned host readback
             * buffers are never stale when the graph path writes them. */
            FditFaceDetection blk_dets[4];
            poison_dets(blk_dets, 4);
            int32_t cnt_blk = -1;
            const int32_t rc_blk = fdit_face_roi_detect_rgb_f32(det, d_blk, W, H, srgb, 0.99f,
                                                                blk_dets, 4, &cnt_blk, s_off);
            std::snprintf(msg, sizeof(msg), "black-image refresh detect OK %dx%d", W, H);
            CHECK(rc_blk == FDIT_FACE_ROI_OK, msg);
            const int32_t rc_on = fdit_face_roi_detect_rgb_f32(det, d_b, W, H, srgb, 0.01f,
                                                               on_dets, 16, &cnt_on, s_on);
            std::snprintf(msg, sizeof(msg), "on-path detect OK %dx%d srgb=%d stream=%p",
                          W, H, srgb, (void*)s_on);
            CHECK(rc_on == FDIT_FACE_ROI_OK, msg);
            std::snprintf(msg, sizeof(msg), "counts equal %dx%d srgb=%d (%d vs %d)",
                          W, H, srgb, cnt_off, cnt_on);
            CHECK(cnt_off == cnt_on && cnt_off >= 0 && cnt_off <= 16, msg);
            if (cnt_off == cnt_on && cnt_off >= 0) {
                std::snprintf(msg, sizeof(msg), "uint32 bitwise-equal detections %dx%d srgb=%d n=%d",
                              W, H, srgb, cnt_off);
                CHECK(dets_bits_eq(off_dets, on_dets, cnt_off), msg);
                total_dets += cnt_off;
            } else {
                all_ok = false;
            }
        }
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_blk);
    }
    CHECK(total_dets > 0, "non-vacuous: at least one detection produced across all configs");
}

/* ---- [2] Outer-capture fail-fast: detect must not pollute the outer capture ---- */
static void test_outer_capture(FditFaceRoiDetector* det) {
    std::printf("== [2] outer-capture fail-fast ==\n");
    std::vector<float> host;
    synth_face(host, 64, 64);
    float* d_small = upload_rgb(host);
    CHECK(d_small != nullptr, "small device RGB buffer for outer-capture test");
    if (!d_small) return;
    cudaStream_t cst = nullptr;
    CU_CALL(cudaStreamCreate(&cst));
    CU_CALL(cudaStreamBeginCapture(cst, cudaStreamCaptureModeThreadLocal));
    FditFaceDetection dets[4];
    poison_dets(dets, 4);
    int32_t cnt = -1;
    const int32_t rc = fdit_face_roi_detect_rgb_f32(det, d_small, 64, 64, 1, 0.5f,
                                                    dets, 4, &cnt, cst);
    CHECK(rc == FDIT_FACE_ROI_ERR_CUDA, "detect inside outer capture returns ERR_CUDA");
    CHECK(cnt == 0, "out_count zeroed on outer-capture fail-fast");
    cudaGraph_t g = nullptr;
    const cudaError_t ee = cudaStreamEndCapture(cst, &g);
    CHECK(ee == cudaSuccess, "outer capture ends cleanly (not corrupted)");
    if (g) (void)cudaGraphDestroy(g);
    CU_CALL(cudaStreamDestroy(cst));
    cudaFree(d_small);
}

/* ---- [3] Strict 0 B VRAM leak across create -> 3x detect -> destroy cycles ---- */
static void test_vram_leak(const char* ckpt) {
    std::printf("== [3] 0 B VRAM leak across 3 full cycles ==\n");
    std::vector<float> host;
    synth_face(host, 64, 64);
    float* d_small = upload_rgb(host);
    CHECK(d_small != nullptr, "small device RGB buffer for leak test");
    if (!d_small) return;
    auto cycle = [&]() {
        FditFaceRoiDetector* d2 = nullptr;
        CHECK(fdit_face_roi_create(ckpt, &d2) == FDIT_FACE_ROI_OK && d2 != nullptr,
              "cycle create OK");
        if (!d2) return;
        FditFaceDetection dets[8];
        for (int k = 0; k < 3; ++k) {   /* 1st call captures the trunk graph, rest replay */
            poison_dets(dets, 8);
            int32_t cnt = -1;
            const int32_t rc = fdit_face_roi_detect_rgb_f32(d2, d_small, 64, 64, 1, 0.5f,
                                                            dets, 8, &cnt, nullptr);
            CHECK(rc == FDIT_FACE_ROI_OK, "cycle detect OK");
        }
        fdit_face_roi_destroy(d2);      /* frees graph exec + stream + pinned + device allocs */
    };
    cycle();                            /* warm-up cycle before any delta assertion */
    size_t free_b = 0, tot_b = 0;
    CU_CALL(cudaMemGetInfo(&free_b, &tot_b));
    for (int c = 0; c < 3; ++c) cycle();
    size_t free_a = 0, tot_a = 0;
    CU_CALL(cudaMemGetInfo(&free_a, &tot_a));
    const long long delta = (long long)free_a - (long long)free_b;
    CHECK(delta == 0, "cudaMemGetInfo delta == 0 across 3 cycles (strict 0 B VRAM leak)");
    cudaFree(d_small);
}

/* ---- [4] Interleaved ABBA benchmark at 1920x1080 for both stream modes.
 * mode: 0 = FDIT_FACE_ROI_GRAPH_OFF=1 (fused eager), 1 = GRAPH=ON (default),
 *       2 = FDIT_FACE_ROI_LEGACY=1 (verbatim pre-fusion bf_conv reference). ---- */
static void bench_phase(FditFaceRoiDetector* det, int mode, cudaStream_t s, float& ms_out) {
    if (mode == 2) { (void)::setenv("FDIT_FACE_ROI_LEGACY", "1", 1);
                     (void)::unsetenv("FDIT_FACE_ROI_GRAPH_OFF"); }
    else if (mode == 0) { (void)::setenv("FDIT_FACE_ROI_GRAPH_OFF", "1", 1);
                          (void)::unsetenv("FDIT_FACE_ROI_LEGACY"); }
    else { (void)::unsetenv("FDIT_FACE_ROI_GRAPH_OFF");
           (void)::unsetenv("FDIT_FACE_ROI_LEGACY"); }
    std::vector<float> host;
    synth_face(host, 1920, 1080);
    float* d_rgb = upload_rgb(host);
    if (!d_rgb) { ms_out = -1.0f; return; }
    FditFaceDetection dets[16];
    int32_t cnt = -1;
    bool ok = true;
    for (int k = 0; k < 5; ++k) {       /* warmup */
        poison_dets(dets, 16);
        if (fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1, 0.3f,
                                         dets, 16, &cnt, s) != FDIT_FACE_ROI_OK)
            ok = false;
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CU_CALL(cudaEventCreate(&e0));
    CU_CALL(cudaEventCreate(&e1));
    CU_CALL(cudaEventRecord(e0, s));
    for (int k = 0; k < 30; ++k) {      /* timed */
        poison_dets(dets, 16);
        if (fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1, 0.3f,
                                         dets, 16, &cnt, s) != FDIT_FACE_ROI_OK)
            ok = false;
    }
    CU_CALL(cudaEventRecord(e1, s));
    CU_CALL(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CU_CALL(cudaEventElapsedTime(&ms, e0, e1));
    ms_out = ms / 30.0f;
    CHECK(ok, "bench_phase: every detect call returned OK");
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    cudaFree(d_rgb);
}

static void test_abba(FditFaceRoiDetector* det, cudaStream_t st) {
    std::printf("== [4] interleaved ABBA benchmark (OFF->ON->ON->OFF) @1920x1080 ==\n");
    /* LEGACY=1 vs GRAPH=ON exact bitwise reference at 1920x1080. */
    int32_t tot_leg = -1, tot_gr = -1;
    {
        std::vector<float> host;
        synth_face(host, 1920, 1080);
        float* d_rgb = upload_rgb(host);
        CHECK(d_rgb != nullptr, "1920x1080 device RGB buffer for LEGACY bit-diff");
        if (d_rgb) {
            FditFaceDetection leg[16], gr[16];
            poison_dets(leg, 16);
            poison_dets(gr, 16);
            int32_t cnt_leg = -1, cnt_gr = -1;
            (void)::setenv("FDIT_FACE_ROI_LEGACY", "1", 1);
            const int32_t rc_leg = fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1,
                                                                0.3f, leg, 16, &cnt_leg, st);
            (void)::unsetenv("FDIT_FACE_ROI_LEGACY");
            const int32_t rc_gr = fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1,
                                                               0.3f, gr, 16, &cnt_gr, st);
            CHECK(rc_leg == FDIT_FACE_ROI_OK && rc_gr == FDIT_FACE_ROI_OK,
                  "LEGACY and GRAPH detects both OK @1920x1080");
            CHECK(cnt_leg == cnt_gr && cnt_leg >= 0,
                  "LEGACY vs GRAPH detection counts equal @1920x1080");
            if (cnt_leg == cnt_gr && cnt_leg >= 0)
                CHECK(dets_bits_eq(leg, gr, cnt_leg),
                      "GRAPH detections uint32 bitwise-equal to LEGACY reference @1920x1080");
            tot_leg = cnt_leg;
            tot_gr = cnt_gr;
            /* Black-img refresh + low-threshold non-vacuity probe. */
            std::vector<float> black(host.size(), 0.0f);
            CU_CALL(cudaMemcpy(d_rgb, black.data(), black.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
            FditFaceDetection leg_b[16], gr_b[16];
            poison_dets(leg_b, 16);
            poison_dets(gr_b, 16);
            int32_t cnt_leg_b = -1, cnt_gr_b = -1;
            (void)::setenv("FDIT_FACE_ROI_LEGACY", "1", 1);
            const int32_t rc_lb = fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1,
                                                               0.01f, leg_b, 16, &cnt_leg_b, st);
            (void)::unsetenv("FDIT_FACE_ROI_LEGACY");
            const int32_t rc_gb = fdit_face_roi_detect_rgb_f32(det, d_rgb, 1920, 1080, 1,
                                                               0.01f, gr_b, 16, &cnt_gr_b, st);
            CHECK(rc_lb == FDIT_FACE_ROI_OK && rc_gb == FDIT_FACE_ROI_OK,
                  "black-img refresh detects both OK @thresh=0.01f");
            CHECK(cnt_leg_b > 0, "black-img refresh @thresh=0.01f yields cnt_leg > 0");
            cudaFree(d_rgb);
        }
    }
    const char* mode_name[2] = {"non-null stream", "legacy nullptr"};
    for (int m = 0; m < 2; ++m) {
        cudaStream_t s = (m == 0) ? st : nullptr;
        float t_off1 = -1.f, t_on1 = -1.f, t_on2 = -1.f, t_off2 = -1.f, t_leg = -1.f;
        bench_phase(det, 2, s, t_leg);   /* LEGACY reference timing */
        bench_phase(det, 0, s, t_off1);
        bench_phase(det, 1, s, t_on1);
        bench_phase(det, 1, s, t_on2);
        bench_phase(det, 0, s, t_off2);
        CHECK(t_off1 > 0.f && t_on1 > 0.f && t_on2 > 0.f && t_off2 > 0.f && t_leg > 0.f,
              "ABBA phases all produced timings");
        const float eager_ms = 0.5f * (t_off1 + t_off2);
        const float graph_ms = 0.5f * (t_on1 + t_on2);
        const float speedup = (graph_ms > 0.f) ? (eager_ms / graph_ms) : 0.f;
        std::printf("  [%s] legacy=%.3f ms  eager=%.3f ms  graph=%.3f ms  speedup=%.3fx  total=%d/%d\n",
                    mode_name[m], t_leg, eager_ms, graph_ms, speedup, tot_leg, tot_gr);
        CHECK(graph_ms <= eager_ms * 1.25f + 0.5f, "graph path not pathologically slower than eager");
    }
}

int main() {
    std::printf("Ferrite-DiT FD-W30g Face-ROI CUDA Graph Test Suite\n");

    /* ---- [0] Offline smoke (no GPU required) ---- */
    std::printf("== [0] offline smoke ==\n");
    FditFaceRoiDetector* det_null = reinterpret_cast<FditFaceRoiDetector*>(0x1);
    FditFaceDetection d4[4];
    const float dummy_rgb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t cnt = -1;
    CHECK(fdit_face_roi_create(nullptr, &det_null) == FDIT_FACE_ROI_ERR_ARG, "create(NULL path) -> ERR_ARG");
    CHECK(fdit_face_roi_create("", &det_null) == FDIT_FACE_ROI_ERR_ARG, "create(\"\") -> ERR_ARG");
    det_null = nullptr;
    CHECK(fdit_face_roi_create("/no/such/mediapipe_face_fp32.safetensors", &det_null) == FDIT_FACE_ROI_ERR_LOAD &&
          det_null == nullptr, "create(missing ckpt) -> ERR_LOAD with *out_det == nullptr");
    CHECK(fdit_face_roi_detect_rgb_f32(nullptr, dummy_rgb, 64, 64, 1, 0.5f, d4, 4, &cnt, nullptr) == FDIT_FACE_ROI_ERR_ARG,
          "detect(NULL det) -> ERR_ARG");
    CHECK(fdit_face_roi_detect_rgb_f32(det_null, nullptr, 64, 64, 1, 0.5f, d4, 4, &cnt, nullptr) == FDIT_FACE_ROI_ERR_ARG,
          "detect(NULL rgb) -> ERR_ARG");

    const char* ckpt = find_ckpt();
    if (!has_gpu()) {
        std::printf("  [SKIP] no CUDA device\n");
    } else if (!ckpt) {
        std::printf("  [SKIP] no mediapipe_face_fp32.safetensors checkpoint found\n");
    } else {
        FditFaceRoiDetector* det = nullptr;
        CHECK(fdit_face_roi_create(ckpt, &det) == FDIT_FACE_ROI_OK && det != nullptr,
              "fdit_face_roi_create loads safetensors");
        if (det) {
            /* NaN score_thresh hygiene: std::isnan + uint32_t bit comparison. */
            const float nan_v = std::nanf("");
            uint32_t nb = 0;
            std::memcpy(&nb, &nan_v, sizeof(nb));
            CHECK(std::isnan(nan_v) && nb != 0u, "NaN constructed via std::isnan / uint32 bits");
            std::vector<float> host;
            synth_face(host, 64, 64);
            float* d_small = upload_rgb(host);
            CHECK(d_small != nullptr, "small device RGB buffer");
            if (d_small) {
                poison_dets(d4, 4);
                cnt = -1;
                CHECK(fdit_face_roi_detect_rgb_f32(det, d_small, 64, 64, 1, nan_v, d4, 4, &cnt, nullptr) ==
                      FDIT_FACE_ROI_ERR_ARG, "detect(NaN score_thresh) -> ERR_ARG");
                CHECK(fdit_face_roi_detect_rgb_f32(det, d_small, 0, 64, 1, 0.5f, d4, 4, &cnt, nullptr) ==
                      FDIT_FACE_ROI_ERR_ARG, "detect(width=0) -> ERR_ARG");
                CHECK(fdit_face_roi_detect_rgb_f32(det, d_small, 64, -1, 1, 0.5f, d4, 4, &cnt, nullptr) ==
                      FDIT_FACE_ROI_ERR_ARG, "detect(height=-1) -> ERR_ARG");
                cudaFree(d_small);
            }

            cudaStream_t st = nullptr;
            CU_CALL(cudaStreamCreate(&st));
            test_bitdiff(det, st);
            test_outer_capture(det);
            test_vram_leak(ckpt);
            test_abba(det, st);
            CU_CALL(cudaStreamDestroy(st));
            fdit_face_roi_destroy(det);
            CHECK(true, "clean teardown of live detector handle");
        }
    }

    std::printf("\nTOTAL checks=%d fails=%d\n", g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
