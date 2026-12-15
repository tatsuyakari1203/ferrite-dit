/*
 * Ferrite-DiT Wave FD-W35 — Pure-CUDA 26MP 3D Normal-Transport Irradiance
 * Decomposition & Subsurface Terminator Scattering (3D-NTSS) Relight Compositor.
 */
#include "fdit_ntss_relight.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float ntss_san01(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    return (v >= 1.0f) ? 1.0f : v;
}

__device__ __forceinline__ float ntss_san_pos(float v, float cap = 4.0f) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    return (v >= cap) ? cap : v;
}

__device__ __forceinline__ float ntss_srgb_to_lin(float c) {
    c = ntss_san01(c);
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ __forceinline__ float ntss_lin_to_srgb(float c) {
    c = ntss_san01(c);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * powf(c, 1.0f / 2.4f) - 0.055f);
}

__device__ __forceinline__ float ntss_smoothstep(float e0, float e1, float x) {
    const float t = fminf(1.0f, fmaxf(0.0f, (x - e0) / fmaxf(e1 - e0, 1e-6f)));
    return t * t * (3.0f - 2.0f * t);
}

__global__ static void ntss_linearize_pair_kernel(
    const float* __restrict__ c_in,
    const float* __restrict__ r_in,
    float* __restrict__ c_lin,
    float* __restrict__ r_lin,
    int64_t n_floats,
    int32_t is_linear)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_floats) return;
    const float cv = c_in[i];
    const float rv = r_in[i];
    if (is_linear != 0) {
        c_lin[i] = ntss_san_pos(cv, 4.0f);
        r_lin[i] = ntss_san_pos(rv, 4.0f);
    } else {
        c_lin[i] = ntss_srgb_to_lin(cv);
        r_lin[i] = ntss_srgb_to_lin(rv);
    }
}

/* Separable RGB horizontal box blur (R <= 32) with exact replicate-clamped borders. */
__global__ static void ntss_box_h_rgb_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t w,
    int32_t h,
    int32_t radius)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const float inv = 1.0f / static_cast<float>(2 * radius + 1);
    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    for (int32_t k = -radius; k <= radius; ++k) {
        int32_t sx = x + k;
        sx = (sx < 0) ? 0 : ((sx >= w) ? (w - 1) : sx);
        const size_t p = row + static_cast<size_t>(sx) * 3u;
        sr += src[p + 0u];
        sg += src[p + 1u];
        sb += src[p + 2u];
    }
    const size_t o = row + static_cast<size_t>(x) * 3u;
    dst[o + 0u] = sr * inv;
    dst[o + 1u] = sg * inv;
    dst[o + 2u] = sb * inv;
}

/* Separable RGB vertical box blur (R <= 32) with exact replicate-clamped borders. */
__global__ static void ntss_box_v_rgb_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t w,
    int32_t h,
    int32_t radius)
{
    const int32_t x = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t y = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const float inv = 1.0f / static_cast<float>(2 * radius + 1);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    for (int32_t k = -radius; k <= radius; ++k) {
        int32_t sy = y + k;
        sy = (sy < 0) ? 0 : ((sy >= h) ? (h - 1) : sy);
        const size_t p = (static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
        sr += src[p + 0u];
        sg += src[p + 1u];
        sb += src[p + 2u];
    }
    const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
    dst[o + 0u] = sr * inv;
    dst[o + 1u] = sg * inv;
    dst[o + 2u] = sb * inv;
}

__global__ static void ntss_compose_relight_kernel(
    const float* __restrict__ c_orig,
    const float* __restrict__ r_orig,
    const float* __restrict__ c_low,
    const float* __restrict__ r_low,
    const float* __restrict__ c_irr,
    const float* __restrict__ r_irr,
    const float* __restrict__ alpha_subj,
    const float* __restrict__ rim_mask,
    const float* __restrict__ core_mask,
    const float* __restrict__ skin_mask,
    const float* __restrict__ protect_mask,
    float* __restrict__ out_rgb,
    int64_t n_px,
    FditNtssRelightConfig cfg)
{
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n_px) return;
    const int64_t p3 = p * 3;

    const float cr = (cfg.input_is_linear != 0) ? ntss_san_pos(c_orig[p3 + 0]) : ntss_srgb_to_lin(c_orig[p3 + 0]);
    const float cg = (cfg.input_is_linear != 0) ? ntss_san_pos(c_orig[p3 + 1]) : ntss_srgb_to_lin(c_orig[p3 + 1]);
    const float cb = (cfg.input_is_linear != 0) ? ntss_san_pos(c_orig[p3 + 2]) : ntss_srgb_to_lin(c_orig[p3 + 2]);

    const float rr = (cfg.input_is_linear != 0) ? ntss_san_pos(r_orig[p3 + 0]) : ntss_srgb_to_lin(r_orig[p3 + 0]);
    const float rg = (cfg.input_is_linear != 0) ? ntss_san_pos(r_orig[p3 + 1]) : ntss_srgb_to_lin(r_orig[p3 + 1]);
    const float rb = (cfg.input_is_linear != 0) ? ntss_san_pos(r_orig[p3 + 2]) : ntss_srgb_to_lin(r_orig[p3 + 2]);

    const float clr = c_low[p3 + 0], clg = c_low[p3 + 1], clb = c_low[p3 + 2];
    const float rlr = r_low[p3 + 0], rlg = r_low[p3 + 1], rlb = r_low[p3 + 2];

    /* 1. Smooth diffuse irradiance ratio per channel */
    const float eps = cfg.irrad_eps;
    const float rat_r = fminf(cfg.ratio_max, fmaxf(cfg.ratio_min, (r_irr[p3 + 0] + eps) / (c_irr[p3 + 0] + eps)));
    const float rat_g = fminf(cfg.ratio_max, fmaxf(cfg.ratio_min, (r_irr[p3 + 1] + eps) / (c_irr[p3 + 1] + eps)));
    const float rat_b = fminf(cfg.ratio_max, fmaxf(cfg.ratio_min, (r_irr[p3 + 2] + eps) / (c_irr[p3 + 2] + eps)));

    const float diff_r = clr * rat_r;
    const float diff_g = clg * rat_g;
    const float diff_b = clb * rat_b;

    /* 2. Law 1 — 3D Grazing Fresnel Rim & Translucent Wing Gate vs Interior Dark-Hair Anti-Veil */
    const float ex_r = fmaxf(0.0f, rlr - diff_r);
    const float ex_g = fmaxf(0.0f, rlg - diff_g);
    const float ex_b = fmaxf(0.0f, rlb - diff_b);

    const float y_c = 0.2126f * clr + 0.7152f * clg + 0.0722f * clb;
    const float y_r = 0.2126f * rlr + 0.7152f * rlg + 0.0722f * rlb;

    const float m_rim  = rim_mask  ? ntss_san01(rim_mask[p])  : 0.35f;
    const float m_core = core_mask ? ntss_san01(core_mask[p]) : 0.0f;
    const float m_skin = skin_mask ? ntss_san01(skin_mask[p]) : 0.0f;
    const float m_prot = protect_mask ? ntss_san01(protect_mask[p]) : 0.0f;

    /* Bright white wings/dress (y_c > 0.14 linear ~ 0.41 sRGB) or strong specular hair rims (y_r > 0.18 linear)
     * or high 3D Fresnel grazing incidence pass 100%; interior dark hair/clothes (y_c < 0.025 linear) veto milky haze! */
    const float is_dark_interior = (1.0f - ntss_smoothstep(0.008f, 0.045f, y_c))
                                 * (1.0f - ntss_smoothstep(0.10f, 0.24f, y_r))
                                 * (1.0f - m_rim);
    const float spec_gate = (1.0f - cfg.dark_veil_veto * is_dark_interior) * (1.0f + (cfg.rim_boost - 1.0f) * m_rim);

    float sub_low_r = fminf(rlr, diff_r) + ex_r * spec_gate;
    float sub_low_g = fminf(rlg, diff_g) + ex_g * spec_gate;
    float sub_low_b = fminf(rlb, diff_b) + ex_b * spec_gate;

    /* 3. Law 2 — Oxygenated-Hemoglobin Subsurface Terminator Scattering (M_core * M_skin) */
    const float w_sss = cfg.sss_strength * m_core * m_skin;
    if (w_sss > 1e-4f) {
        const float sss_r = sub_low_r * 1.14f;
        const float sss_g = sub_low_g * 0.98f;
        const float sss_b = sub_low_b * 0.91f;
        sub_low_r += w_sss * (sss_r - sub_low_r);
        sub_low_g += w_sss * (sss_g - sub_low_g);
        sub_low_b += w_sss * (sss_b - sub_low_b);
    }

    /* 4. Photon-scaled 26MP authentic Linear-Light High-Frequency Pore & Chain Graft */
    const float y_sub = 0.2126f * sub_low_r + 0.7152f * sub_low_g + 0.0722f * sub_low_b;
    const float hf_ratio = sqrtf(fminf(2.2f, fmaxf(0.05f, y_sub / fmaxf(y_c, 0.004f))));
    const float hf_gain = fminf(cfg.hf_max_gain, fmaxf(cfg.hf_min_gain, 0.36f + 0.68f * hf_ratio));

    const float graft_r = fmaxf(0.0f, sub_low_r + (cr - clr) * hf_gain);
    const float graft_g = fmaxf(0.0f, sub_low_g + (cg - clg) * hf_gain);
    const float graft_b = fmaxf(0.0f, sub_low_b + (cb - clb) * hf_gain);

    /* Protected geometry / face / stump ratio-locked radiance */
    const float lock_r = cr * rat_r;
    const float lock_g = cg * rat_g;
    const float lock_b = cb * rat_b;

    const float subj_r = graft_r * (1.0f - m_prot) + lock_r * m_prot;
    const float subj_g = graft_g * (1.0f - m_prot) + lock_g * m_prot;
    const float subj_b = graft_b * (1.0f - m_prot) + lock_b * m_prot;

    const float a_s = ntss_san01(alpha_subj[p]);
    const float bg_lock = m_prot * 0.60f;
    const float bg_r = rr * (1.0f - bg_lock) + lock_r * bg_lock;
    const float bg_g = rg * (1.0f - bg_lock) + lock_g * bg_lock;
    const float bg_b = rb * (1.0f - bg_lock) + lock_b * bg_lock;

    const float fin_r = fmaxf(0.0f, subj_r * a_s + bg_r * (1.0f - a_s));
    const float fin_g = fmaxf(0.0f, subj_g * a_s + bg_g * (1.0f - a_s));
    const float fin_b = fmaxf(0.0f, subj_b * a_s + bg_b * (1.0f - a_s));

    if (cfg.output_is_linear != 0) {
        out_rgb[p3 + 0] = fin_r;
        out_rgb[p3 + 1] = fin_g;
        out_rgb[p3 + 2] = fin_b;
    } else {
        out_rgb[p3 + 0] = ntss_lin_to_srgb(fin_r);
        out_rgb[p3 + 1] = ntss_lin_to_srgb(fin_g);
        out_rgb[p3 + 2] = ntss_lin_to_srgb(fin_b);
    }
}

} /* namespace */

extern "C" {

FDIT_API void fdit_ntss_relight_default_config(FditNtssRelightConfig* out_cfg) {
    if (!out_cfg) return;
    out_cfg->pore_radius_px   = 6;
    out_cfg->irrad_radius_px  = 24;
    out_cfg->irrad_eps        = 0.008f;
    out_cfg->ratio_min        = 0.12f;
    out_cfg->ratio_max        = 3.20f;
    out_cfg->dark_veil_veto   = 0.72f;
    out_cfg->rim_boost        = 1.08f;
    out_cfg->sss_strength     = 0.38f;
    out_cfg->hf_min_gain      = 0.40f;
    out_cfg->hf_max_gain      = 1.06f;
    out_cfg->input_is_linear  = 0;
    out_cfg->output_is_linear = 1;
}

FDIT_API size_t fdit_ntss_relight_workspace_bytes(int32_t width, int32_t height) {
    if (width <= 0 || height <= 0) return 0u;
    const size_t px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (px / static_cast<size_t>(width) != static_cast<size_t>(height)) return 0u;
    if (px > (SIZE_MAX / (15u * sizeof(float)))) return 0u;
    /* 5 RGB planes: c_low, r_low, c_irr, r_irr, tmp */
    return 15u * px * sizeof(float);
}

FDIT_API int32_t fdit_ntss_relight_26mp_f32(
    const float* d_clean_rgb,
    const float* d_relit_rgb,
    const float* d_alpha_subj,
    const float* d_rim_mask_opt,
    const float* d_core_mask_opt,
    const float* d_skin_mask_opt,
    const float* d_protect_mask_opt,
    float* d_out_rgb,
    void* d_workspace_opt,
    size_t workspace_bytes,
    int32_t width,
    int32_t height,
    const FditNtssRelightConfig* cfg_in,
    cudaStream_t stream)
{
    if (!d_clean_rgb || !d_relit_rgb || !d_alpha_subj || !d_out_rgb) return -1;
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768) return -2;

    FditNtssRelightConfig cfg{};
    fdit_ntss_relight_default_config(&cfg);
    if (cfg_in) cfg = *cfg_in;
    if (cfg.pore_radius_px < 1 || cfg.pore_radius_px > 32 ||
        cfg.irrad_radius_px < 2 || cfg.irrad_radius_px > 48 ||
        !isfinite(cfg.irrad_eps) || cfg.irrad_eps <= 0.0f) {
        return -2;
    }

    const size_t need_ws = fdit_ntss_relight_workspace_bytes(width, height);
    if (need_ws == 0u) return -2;

    void* ws = d_workspace_opt;
    bool owns_ws = false;
    if (!ws) {
        if (cudaMalloc(&ws, need_ws) != cudaSuccess) return -3;
        owns_ws = true;
    } else if (workspace_bytes < need_ws) {
        return -2;
    }

    const size_t plane3 = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    float* d_c_low = static_cast<float*>(ws);
    float* d_r_low = d_c_low + plane3;
    float* d_c_irr = d_r_low + plane3;
    float* d_r_irr = d_c_irr + plane3;
    float* d_tmp   = d_r_irr + plane3;

    const int64_t n_px = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    const int64_t n_fl = n_px * 3;
    const dim3 blk2d(32u, 8u);
    const dim3 grd2d(static_cast<uint32_t>((width + 31) / 32), static_cast<uint32_t>((height + 7) / 8));

    ntss_linearize_pair_kernel<<<static_cast<uint32_t>((n_fl + 255) / 256), 256u, 0, stream>>>(
        d_clean_rgb, d_relit_rgb, d_c_low, d_r_low, n_fl, cfg.input_is_linear);

    /* Low-frequency split at pore_radius_px */
    ntss_box_h_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_c_low, d_tmp, width, height, cfg.pore_radius_px);
    ntss_box_v_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_tmp, d_c_low, width, height, cfg.pore_radius_px);

    ntss_box_h_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_r_low, d_tmp, width, height, cfg.pore_radius_px);
    ntss_box_v_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_tmp, d_r_low, width, height, cfg.pore_radius_px);

    /* Smooth diffuse irradiance at irrad_radius_px */
    ntss_box_h_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_c_low, d_tmp, width, height, cfg.irrad_radius_px);
    ntss_box_v_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_tmp, d_c_irr, width, height, cfg.irrad_radius_px);

    ntss_box_h_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_r_low, d_tmp, width, height, cfg.irrad_radius_px);
    ntss_box_v_rgb_kernel<<<grd2d, blk2d, 0, stream>>>(d_tmp, d_r_irr, width, height, cfg.irrad_radius_px);

    /* Fused 3D-NTSS Relight + Subsurface Terminator + 26MP Pore/Chain Graft */
    ntss_compose_relight_kernel<<<static_cast<uint32_t>((n_px + 255) / 256), 256u, 0, stream>>>(
        d_clean_rgb, d_relit_rgb, d_c_low, d_r_low, d_c_irr, d_r_irr,
        d_alpha_subj, d_rim_mask_opt, d_core_mask_opt, d_skin_mask_opt, d_protect_mask_opt,
        d_out_rgb, n_px, cfg);

    cudaError_t ce = cudaGetLastError();
    if (owns_ws) {
        (void)cudaStreamSynchronize(stream);
        cudaFree(ws);
    }
    return (ce == cudaSuccess) ? 0 : -3;
}

} /* extern "C" */
