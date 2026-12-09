#ifndef FERRITE_DIT_HALO_3D_H
#define FERRITE_DIT_HALO_3D_H

/*
 * Ferrite-DiT Wave FD-W16a — Pure-CUDA Fused Physical 3D-Occluded Smooth Optical
 * Angel-Halo Renderer (mirrors 3P halo_3d.py:799). Two C ABI exports added to
 * libferrite_dit.so:
 *
 *   - `fdit_halo_3d_default_config`: fills a pointer-free POD config with the
 *     documented defaults (NULL-safe no-op).
 *   - `fdit_halo_3d_render_rgb_f32`: fused single-kernel halo render over an
 *     interleaved HWC FP32 RGB image [H, W, 3] with optional [H, W] depth and
 *     occluder maps, zero hidden cudaMalloc (0 B workspace), CUDA-Graph capture
 *     safe (kernel launches only — no memset/memcpy/sync inside the API).
 *
 * Geometry contract (exact tilted-ellipse Euclidean SDF + curve angle theta):
 *   Ellipse-aligned coords rotate (dx,dy)=(x-cx,y-cy) by -tilt_deg into (a,b);
 *   Q1 fold pa=|a|, pb=|b|. The folded curve parameter solves f(t)=0 with
 *   A = rx*rx - ry*ry and f(t) = (A/2)*sin(2t) - rx*pa*sin(t) + ry*pb*cos(t)
 *   (= -g'(t)/2 for g(t) = |E(t)-(pa,pb)|^2, E(t)=(rx cos t, ry sin t)), from the
 *   analytic seed atan2(rx*pb, ry*pa) via 4 clamped (+/-pi/4) Halley steps, an
 *   17-anchor Q1 on-curve certificate (reject when d2 > anch_min*1.0001 + 1e-6),
 *   and a register-only fallback (8-interval grid + 6-step bisection + 4-step
 *   Halley polish). The exact (0,0) guard picks the minor-axis end (theta=pi/2 for
 *   rx>=ry else 0). Theta is unfolded across quadrants from the signs of (a,b).
 *
 * Shading contract (all quantities scene-linear unless noted):
 *   thickness   m = back + (front-back)*sigmoid(-2*sin(theta))
 *               sig_c = core_sigma*m, sig_i = inner_sigma_mult*core_sigma*m,
 *               sig_o = outer_sigma_mult*core_sigma*m; L_x = exp(-dc^2/(2 sig_x^2))
 *               with dc = Euclidean distance to the ellipse curve (sqrt of the SDF min).
 *   visibility  if depth && has_head_depth: z_halo = head_depth + halo_depth_tilt*sin(theta),
 *               soft = max(0.5*depth_margin, 1e-4), vis_d = isfinite(dm) ? sigmoid((dm-(z_halo-depth_margin))/soft) : 1;
 *               if occ: vis_o = 1 - clamp01(fin(occ)); vis = min(vis_d, vis_o);
 *               vis_veil = clamp01(vis + min(light_wrap, 0.08)*(1-vis)).
 *   bounce      rho2 = (u/rx)^2 + (v/ry)^2 with (u,v) the ellipse-aligned offsets; r_in_b=min(inner_sigma,outer_sigma), r_out_b=max(...);
 *               sp = (1/(1+rho2)) * (1 - smoothstep(dc, r_in_b, r_out_b)) with the span guard max(r_out_b-r_in_b, 1e-6).
 *   emission    E = intensity*vis*[ core_rgb*L_c + inner_rgb*inner_weight*L_i + bounce_strength*bounce_rgb*sp ]
 *               + intensity*vis_veil*[ outer_rgb*outer_weight*L_o ]   (core/inner/bounce use raw vis; ONLY outer uses veil).
 *   composite   out_lin = sanitize(src) (+ sRGB->linear decode when input_is_linear==0) + E;
 *               gated C1 exponential soft shoulder per channel with k_eff = clamp(hdr_knee, 1e-3, 0.9),
 *               cap = 0.995, span = cap-k_eff: applied ONLY when any emission channel != 0 && x > k_eff via
 *               y = k_eff + span*(1 - exp(-(x-k_eff)/span)), pulled strictly below cap on float saturation;
 *               then linear->sRGB encode when input_is_linear==0 and final clamp to [0,1].
 *               Non-finite RGB inputs are sanitized to 0.0f inside the ROI.
 *
 * Tight ROI: outer_sigma = outer_sigma_mult*core_sigma; half = max(rx,ry)+4*outer_sigma;
 * [x0,x1) x [y0,y1) clamped to [0,W)x[0,H). Bit-exact outside-ROI & intensity==0 contract:
 * in-place (dst==src) with intensity==0 or empty ROI returns immediately touching 0 pixels;
 * out-of-place always bitwise-copies src->dst first (grid-stride uint32 kernel) so every pixel
 * outside the processed region is 0-ULP bit-exact, then runs the ROI-only halo kernel.
 */
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#ifndef FDIT_API
  #ifdef _WIN32
    #ifdef FERRITE_DIT_BUILD_DLL
      #define FDIT_API __declspec(dllexport)
    #else
      #define FDIT_API __declspec(dllimport)
    #endif
  #else
    #define FDIT_API __attribute__((visibility("default")))
  #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Halo renderer configuration (pure-C11 POD: sizeof == 132, alignof == 4; pointer-free). */
typedef struct FditHalo3DConfig {
    float   cx;                      /* halo center x in pixels, default 0 (caller sets) */
    float   cy;                      /* halo center y in pixels, default 0 (caller sets) */
    float   rx;                      /* ellipse semi-axis x (> 0), default 120 */
    float   ry;                      /* ellipse semi-axis y (> 0), default 35 */
    float   tilt_deg;                /* ellipse tilt in degrees, default 0 */
    float   core_sigma;              /* core Gaussian sigma (> 0), default 6 */
    float   core_rgb[3];             /* core layer color, default {1, 0.96, 0.86} */
    float   inner_rgb[3];            /* inner layer color, default {1, 0.84, 0.56} */
    float   outer_rgb[3];            /* outer layer color, default {1, 0.78, 0.45} */
    float   inner_sigma_mult;        /* inner sigma multiplier (> 0), default 3.2 */
    float   outer_sigma_mult;        /* outer sigma multiplier (> 0), default 10 */
    float   inner_weight;            /* inner layer weight (>= 0), default 0.55 */
    float   outer_weight;            /* outer layer weight (>= 0), default 0.14 */
    float   thickness_front_ratio;   /* front thickness ratio (> 0), default 1.08 */
    float   thickness_back_ratio;    /* back thickness ratio (> 0), default 0.92 */
    float   bounce_strength;         /* bounce spill strength (>= 0), default 0.08 */
    float   bounce_rgb[3];           /* bounce spill color, default {1, 0.92, 0.74} */
    float   intensity;               /* overall effect intensity (>= 0), default 0.55 */
    float   hdr_knee;                /* shoulder knee (finite; clamped to [1e-3, 0.9]), default 1.6 */
    float   light_wrap;              /* occlusion light wrap in [0,1] (capped at 0.08), default 0.08 */
    float   depth_margin;            /* depth visibility margin (>= 0), default 0.2 */
    float   halo_depth_tilt;         /* z_halo tilt per sin(theta), default 0.8 */
    float   head_depth;              /* base halo depth plane, default 0 */
    int32_t has_head_depth;          /* 1 = use depth map for visibility, else ignored; default 0 */
    int32_t input_is_linear;         /* 1 = scene-linear RGB in/out, 0 = sRGB [0,1]; default 0 */
} FditHalo3DConfig;

/* Fill out_cfg with the documented defaults. NULL-safe (no-op on NULL). */
FDIT_API void fdit_halo_3d_default_config(FditHalo3DConfig* out_cfg);

/* Fused physical 3D-occluded smooth optical angel-halo render over an interleaved HWC FP32 RGB
 * image [H, W, 3]. d_depth_hw_opt / d_occ_feathered_hw_opt are optional [H, W] single-channel FP32
 * maps (may be NULL); the depth map only affects visibility when has_head_depth == 1. Exact in-place
 * d_dst == d_src full aliasing is allowed and required to touch zero pixels when intensity == 0 or the
 * ROI is empty; out-of-place calls bitwise-copy src -> dst first so pixels outside the processed ROI
 * are always 0-ULP bit-exact. Non-finite RGB inputs inside the ROI are sanitized to 0.0f. Zero hidden
 * cudaMalloc / workspace, CUDA-Graph capture safe (kernel launches only). Error codes: NULL required
 * pointers (src/dst/cfg) -> -1; dims <= 0 or overflow-prone layout, non-finite cfg fields, out-of-range
 * cfg values (rx/ry/core_sigma/sigma mults/thickness ratios <= 0, intensity/weights/bounce_strength/
 * depth_margin < 0, light_wrap outside [0,1], has_head_depth/input_is_linear not in {0,1}), any buffer
 * misaligned to 4 bytes, partial overlap between buffers, or cross-size aliasing (including any overlap
 * with the 1-channel depth/occ buffers) -> -2. On success returns 0. */
FDIT_API int32_t fdit_halo_3d_render_rgb_f32(const float* d_src_rgb_hwc, float* d_dst_rgb_hwc,
                                             const float* d_depth_hw_opt, const float* d_occ_feathered_hw_opt,
                                             int32_t width, int32_t height,
                                             const FditHalo3DConfig* cfg, cudaStream_t stream);

/* Wave FD-W19h -- 3D Facial Landmark Cranial-Axis Halo Geometry Solver input pose.
 * Pure-C11 POD: sizeof == 80 (16 floats + 4 int32s), alignof == 4, pointer-free.
 * Pixel-coordinate facial landmarks plus an optional 3D head-pose rotation matrix columns and the
 * documented solver tunables (<= 0 / < 0 selects the documented default). */
typedef struct FditHaloCranialPose {
    float   forehead_x, forehead_y;   /* landmark 10 (forehead top) in pixel coords */
    float   chin_x, chin_y;           /* landmark 152 (chin menton) in pixel coords */
    float   rot_col1[3];              /* 3D pose up-axis column R[:,1] (x,y,z); camera Y-up -> image Y-down via -rot_col1[1] */
    float   rot_col2[3];              /* 3D pose forward-axis column R[:,2] (x,y,z) */
    float   gap_ratio;                /* crown-to-halo gap in H_face units [0.05, 0.80], default 0.22 if <= 0 */
    float   size_ratio;               /* halo diameter / H_face [0.40, 1.80], default 1.44 (rx = 0.72*H_face) if <= 0 */
    float   alpha_thresh;             /* foreground BEN3 matte threshold [0.10, 0.80], default 0.35 if <= 0 */
    float   ray_span_ratio;           /* half-width of the 5 parallel crown rays in H_face units [0.02, 0.40], default 0.12 if <= 0 */
    float   max_ray_ratio;            /* max raycast distance above origin in H_face units [0.40, 2.50], default 1.25 if <= 0 */
    float   pitch_openness_gain;      /* ry/rx foreshortening gain on |rot_col1[2]| [0.0, 0.60], default 0.35 if < 0 */
    int32_t has_rot_matrix;           /* {0 = 2D forehead-chin only, 1 = fuse 60% R[:,1] + 40% 2D + yaw skull-core offset} */
    int32_t reserved0, reserved1, reserved2;   /* must be 0 */
} FditHaloCranialPose;

/* Wave FD-W19h -- solve the cranial-axis halo geometry from facial landmarks (+ optional foreground
 * matte raycast) into inout_cfg: cx/cy/tilt_deg/rx/ry are written, every other config field is
 * preserved untouched. u_up = normalize(forehead - chin); with has_rot_matrix == 1 and a usable
 * R[:,1] it fuses 60% normalize(rot_col1[0], -rot_col1[1]) (sign-flipped when opposite to the 2D
 * axis) + 40% of the 2D axis and shifts P_origin by -0.22*H_face*(rot_col2[0], -rot_col2[1]).
 * With a non-NULL d_fg_alpha_hw_opt ([H, W] FP32 device matte) one tiny single-block kernel casts
 * 5 parallel crown rays (perpendicular offsets {-1,-0.5,0,+0.5,+1}*ray_span_ratio*H_face, 1 px steps
 * up to max_ray_ratio*H_face) and keeps the first alpha drop below alpha_thresh for 3 consecutive
 * samples per ray (so overhead raised arms never hijack the crown); t_crown = sorted[3] of the five
 * hits (80th percentile). NULL matte defaults t_crown = 0.35*H_face. tilt_deg = atan2f(u_up.x,
 * -u_up.y)*(180/pi) so positive tilt tilts clockwise (head leaning right). Error codes: NULL required
 * pointers (pose/inout_cfg) -> -1; dims <= 0, non-finite or out-of-contract pose fields, H_face < 4,
 * has_rot_matrix not in {0,1}, nonzero reserved*, or any buffer misaligned to 4 bytes -> -2; CUDA
 * failure during the optional raycast -> -3. On success returns 0. */
FDIT_API int32_t fdit_halo_3d_solve_cranial_axis_f32(const float* d_fg_alpha_hw_opt, int32_t width,
                                                     int32_t height, const FditHaloCranialPose* pose,
                                                     FditHalo3DConfig* inout_cfg, cudaStream_t stream);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus
static_assert(sizeof(FditHalo3DConfig) == 132, "FditHalo3DConfig must be 132 bytes");
static_assert(alignof(FditHalo3DConfig) == 4, "FditHalo3DConfig must have 4-byte alignment");
static_assert(sizeof(FditHaloCranialPose) == 80, "FditHaloCranialPose must be 80 bytes");
static_assert(alignof(FditHaloCranialPose) == 4, "FditHaloCranialPose must have 4-byte alignment");
#else
_Static_assert(sizeof(FditHalo3DConfig) == 132, "FditHalo3DConfig must be 132 bytes");
_Static_assert(sizeof(FditHaloCranialPose) == 80, "FditHaloCranialPose must be 80 bytes");
#if !defined(_MSC_VER)
_Static_assert(_Alignof(FditHalo3DConfig) == 4, "FditHalo3DConfig must have 4-byte alignment");
_Static_assert(_Alignof(FditHaloCranialPose) == 4, "FditHaloCranialPose must have 4-byte alignment");
#endif
#endif

#endif /* FERRITE_DIT_HALO_3D_H */
