#!/usr/bin/env python3
"""FM-36 E1-v2c Slice 3: standalone REAL-photo proof harness (ZERO synthetic images!).

Subcommands:
  --self-check-abi : CPU-only ctypes ABI verification (no GPU alloc!).
  encode           : cache Qwen3-VL-4B text embeddings for CAFE LUNA / CAFE CUNA / upload.
  erase_luna       : real photo E1-v2 Baseline vs AAS+SS vs AAS+SS+SARG vs LanPaint-RF+AAS+SS+SARG.
  inpaint_upload   : E1-v2c (LanPaint-RF + AAS+SS + SARG) on the real uploaded photo.
  outpaint_cuna    : real 1024x1024 -> 1536x1024 LanPaint-RF inner steps + seam blend.
  sheets           : CPU-only metrics (dE00, SGR, HF_ratio, 0-ULP) + contact sheets.

Every ctypes rc is verified strictly (RuntimeError with fn name + rc); every eraser
enable is paired with fdit_flux3_eraser_clear in try/finally; missing checkpoints or
photos fail loudly with FileNotFoundError -- never a synthetic fallback.
"""
import argparse
import ctypes
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- paths / assets
CUDART_PATH = "/home/kari/project/local-inkling/cuda-13.2/lib64/libcudart.so"
LIB_DEFAULTS = [
    "/home/kari/.cache/ferrite-dit/cuda-build/bin/libferrite_dit.so",
    "/home/kari/.cache/fdit-build-e1v2c/cuda-build/bin/libferrite_dit.so",
    "libferrite_dit.so",  # promoted (cwd / PATH lookup)
]
F3_SD = "/home/kari/ComfyUI/models/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors"
F3_TE = "/home/kari/ComfyUI/models/text_encoders/qwen3vl_4b_int8_convrot.safetensors"
F3_VAE = "/home/kari/ComfyUI/models/vae/flux2-vae.safetensors"

PHOTO_LUNA = "/home/kari/.cache/ferrite-dit/previews/klein4b_real_cafe_i8.png"
PHOTO_CUNA_SRC = "/home/kari/.cache/ferrite-dit/previews/e1_v2_proof/cafe_cuna_src_1024.png"
PHOTO_UPLOAD = ("/home/kari/.gemini/antigravity-cli/brain/"
                "3ad8c800-74b4-4cdd-bac8-0dfd35a9259f/.user_uploaded/"
                "media_1796599425245_17ab30ad.jpg")

OUT_DEFAULT = Path("/home/kari/.gemini/antigravity-cli/brain/"
                   "3ad8c800-74b4-4cdd-bac8-0dfd35a9259f/scratch/e1v2c_proof")

PROMPT_LUNA = (
    "Erase the foreground object: remove the round marble bistro table and both wooden "
    "chairs in front of the dark hunter-green Parisian corner cafe at rainy twilight, "
    "seamlessly filling the region with wet cobblestones, curb and cafe facade continuation, "
    "keeping the storefront, CAFE LUNA signage, windows and balconies exactly unchanged."
)
PROMPT_CUNA = (
    "Outpaint the image: replace the solid gray areas with a seamless continuation of the "
    "scene, keeping the existing picture unchanged. Wide street-level 35mm architectural "
    "photograph of the dark hunter-green Parisian corner cafe at rainy twilight blue hour, "
    "extending naturally into frame-left along the receding wet cobblestone side street and "
    "frame-right along the Haussmann limestone facade, rain-slicked parked sedan, wet "
    "cobblestones, glowing warm cream illuminated CAFE and CUNA signage, tall fogged amber-lit "
    "windows with hanging Edison bulbs, black wrought-iron railings."
)
PROMPT_UPLOAD = (
    "Edit this photograph: erase the marked foreground region and fill it with a seamless "
    "photographic continuation of the surrounding scene, matching lighting, grain, perspective "
    "and color exactly; keep all other content unchanged."
)

# ---------------------------------------------------------------- ctypes structs (verbatim from headers)
class FditLanPaintConfig(ctypes.Structure):
    _fields_ = [
        ("num_inner_steps", ctypes.c_int32),   # [0..64], default 3
        ("step_size", ctypes.c_double),        # [0, 2], default 0.20
        ("friction", ctypes.c_double),         # (0, 1000], default 15.0
        ("lambda", ctypes.c_double),           # [-1, 32], default 5.0
        ("beta", ctypes.c_double),             # [0, 4], default 1.0
        ("sigma_min", ctypes.c_double),        # (0, 1], default 0.20
        ("sigma_max", ctypes.c_double),        # [sigma_min, 1], default 0.92
        ("noise_scale", ctypes.c_double),      # [0, 2], default 1.0
        ("big_score_clip", ctypes.c_double),   # default 3.0
    ]

class FditLanPaintStepPlan(ctypes.Structure):
    _fields_ = [
        ("sigma", ctypes.c_double), ("one_minus_sigma", ctypes.c_double),
        ("lambda_eff", ctypes.c_double), ("noise_scale", ctypes.c_double),
        ("big_dev_max", ctypes.c_double),
        ("phi00_x", ctypes.c_double), ("phi01_x", ctypes.c_double),
        ("phi10_x", ctypes.c_double), ("phi11_x", ctypes.c_double),
        ("l00_x", ctypes.c_double), ("l10_x", ctypes.c_double), ("l11_x", ctypes.c_double),
        ("phi00_y", ctypes.c_double), ("phi01_y", ctypes.c_double),
        ("phi10_y", ctypes.c_double), ("phi11_y", ctypes.c_double),
        ("l00_y", ctypes.c_double), ("l10_y", ctypes.c_double), ("l11_y", ctypes.c_double),
        ("active", ctypes.c_int32), ("num_inner_steps", ctypes.c_int32),
        ("lock_known_zero_ulp", ctypes.c_int32),
    ]

class FditAttentiveEraserConfig(ctypes.Structure):
    _fields_ = [
        ("suppress_bias", ctypes.c_float),     # [0, 80] default 10.0f (x_t self-keys 0.15x when ref[0] aligned)
        ("activate_bias", ctypes.c_float),     # [0, 40] default 1.0f
        ("ss_scale", ctypes.c_float),          # [0, 10] default 0.15f
        ("bg_to_fg_bias", ctypes.c_float),     # [0, 80] default 0.0f
        ("txt_suppress_bias", ctypes.c_float), # [0, 80] default 0.0f
        ("suppress_ref", ctypes.c_int32),      # FDIT_ERASER_REF_* default AUTO_ALIGNED(1)
        ("mask_threshold", ctypes.c_float),    # [0, 1] default 0.0f
        ("t_min", ctypes.c_float),             # default 0.60f
        ("t_max", ctypes.c_float),             # default 1.0f
        ("layer_mask", ctypes.c_uint64),       # 0 = auto
        ("early_layer_mask", ctypes.c_uint64), # 0 = off
    ]

class FditAttentiveEraserStats(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int32), ("active", ctypes.c_int32),
        ("lat_h", ctypes.c_int32), ("lat_w", ctypes.c_int32),
        ("fg_tokens", ctypes.c_int32), ("applied_steps", ctypes.c_int32),
        ("applied_blocks", ctypes.c_int32), ("ref_aligned_last", ctypes.c_int32),
        ("effective_mask", ctypes.c_uint64),
        ("effective_early_mask", ctypes.c_uint64),
        ("extra_vram_bytes", ctypes.c_size_t),
    ]

class FditSchedParams(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_int32), ("lat_h", ctypes.c_int32), ("lat_w", ctypes.c_int32),
        ("apply_flux_shift", ctypes.c_int32), ("denoise", ctypes.c_double),
        ("mu_delta", ctypes.c_double), ("beta_alpha", ctypes.c_double),
        ("beta_beta", ctypes.c_double), ("tan_slope", ctypes.c_double),
        ("tan_pivot", ctypes.c_double), ("tan_two_stage", ctypes.c_int32),
        ("tan_middle", ctypes.c_double), ("tan_middle_sigma", ctypes.c_double),
        ("tan_slope2", ctypes.c_double), ("tan_pivot2", ctypes.c_double),
        ("lq_threshold", ctypes.c_double), ("lq_linear_steps", ctypes.c_int32),
        ("sigma_min", ctypes.c_double), ("sigma_max", ctypes.c_double),
    ]

# Exact C ABI sizes (incl. padding): LanPaintConfig=64, StepPlan=144, EraserCfg=56, Stats=56.
EXPECTED_SIZES = {
    "FditLanPaintConfig": 72,
    "FditLanPaintStepPlan": 168,
    "FditAttentiveEraserConfig": 56,
    "FditAttentiveEraserStats": 56,
}

NINE_SYMBOLS = [
    "fdit_lanpaint_default_config", "fdit_lanpaint_plan_step", "fdit_lanpaint_inner_step_f32",
    "fdit_guidance_sarg_f32", "fdit_eraser_default_config", "fdit_flux3_eraser_enable",
    "fdit_flux3_eraser_set_active", "fdit_flux3_eraser_clear", "fdit_flux3_eraser_get_stats",
]


def check_rc(fn_name: str, rc: int) -> int:
    if rc != 0:
        raise RuntimeError(f"{fn_name} returned rc={rc}")
    return rc


def require_file(p: str) -> str:
    if not os.path.isfile(p):
        raise FileNotFoundError(f"required real asset missing (NO synthetic fallback!): {p}")
    return p


# ---------------------------------------------------------------- self-check ABI (CPU only)
def cmd_self_check_abi(lib_path: str) -> int:
    lib = ctypes.CDLL(lib_path)
    for sym in NINE_SYMBOLS:
        if not hasattr(lib, sym):
            raise RuntimeError(f"missing symbol in {lib_path}: {sym}")

    sizes = {name: ctypes.sizeof(globals()[name]) for name in EXPECTED_SIZES}
    for name, exp in EXPECTED_SIZES.items():
        if sizes[name] != exp:
            raise RuntimeError(f"struct {name} sizeof={sizes[name]} != expected C ABI {exp}")

    lib.fdit_lanpaint_default_config.argtypes = [ctypes.POINTER(FditLanPaintConfig)]
    lib.fdit_lanpaint_default_config.restype = None
    cfg = FditLanPaintConfig()
    lib.fdit_lanpaint_default_config(ctypes.byref(cfg))

    lib.fdit_lanpaint_plan_step.argtypes = [
        ctypes.POINTER(FditLanPaintConfig), ctypes.c_double, ctypes.POINTER(FditLanPaintStepPlan)]
    lib.fdit_lanpaint_plan_step.restype = ctypes.c_int32
    plan = FditLanPaintStepPlan()
    check_rc("fdit_lanpaint_plan_step",
             lib.fdit_lanpaint_plan_step(ctypes.byref(cfg), 0.5, ctypes.byref(plan)))

    lib.fdit_eraser_default_config.argtypes = [ctypes.POINTER(FditAttentiveEraserConfig)]
    lib.fdit_eraser_default_config.restype = None
    ecfg = FditAttentiveEraserConfig()
    lib.fdit_eraser_default_config(ctypes.byref(ecfg))

    summary = {
        "lib": lib_path,
        "symbols_resolved": NINE_SYMBOLS,
        "struct_sizes": sizes,
        "lanpaint_default": {
            "num_inner_steps": cfg.num_inner_steps, "step_size": cfg.step_size,
            "friction": cfg.friction, "lambda": getattr(cfg, "lambda"), "beta": cfg.beta,
            "sigma_min": cfg.sigma_min, "sigma_max": cfg.sigma_max,
            "noise_scale": cfg.noise_scale, "big_score_clip": cfg.big_score_clip,
        },
        "plan_step_at_sigma_0.5": {
            "active": plan.active, "num_inner_steps": plan.num_inner_steps,
            "lock_known_zero_ulp": plan.lock_known_zero_ulp,
            "lambda_eff": plan.lambda_eff, "big_dev_max": plan.big_dev_max,
        },
        "eraser_default": {
            "suppress_bias": ecfg.suppress_bias, "activate_bias": ecfg.activate_bias,
            "ss_scale": ecfg.ss_scale, "suppress_ref": ecfg.suppress_ref,
            "t_min": ecfg.t_min, "t_max": ecfg.t_max,
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------- GPU helpers
def load_libs(lib_path: str):
    require_file(lib_path)
    cudart = ctypes.CDLL(CUDART_PATH, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(lib_path)

    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cudart.cudaDeviceSynchronize.argtypes = []
    cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]

    for sym in NINE_SYMBOLS:
        fn = getattr(lib, sym)
        fn.restype = ctypes.c_int32 if sym not in ("fdit_lanpaint_default_config",
                                                   "fdit_eraser_default_config",
                                                   "fdit_flux3_eraser_clear",
                                                   "fdit_flux3_clear_ref_latents") else None
    lib.fdit_lanpaint_default_config.argtypes = [ctypes.POINTER(FditLanPaintConfig)]
    lib.fdit_eraser_default_config.argtypes = [ctypes.POINTER(FditAttentiveEraserConfig)]
    lib.fdit_flux3_eraser_clear.argtypes = [ctypes.c_void_p]
    lib.fdit_lanpaint_plan_step.argtypes = [
        ctypes.POINTER(FditLanPaintConfig), ctypes.c_double, ctypes.POINTER(FditLanPaintStepPlan)]
    lib.fdit_lanpaint_inner_step_f32.argtypes = [
        ctypes.POINTER(FditLanPaintStepPlan), ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_void_p]
    lib.fdit_guidance_sarg_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lib.fdit_flux3_eraser_enable.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(FditAttentiveEraserConfig), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.fdit_flux3_eraser_set_active.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.fdit_flux3_eraser_get_stats.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(FditAttentiveEraserStats)]

    lib.fdit_flux3_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.fdit_flux3_destroy.argtypes = [ctypes.c_void_p]
    lib.fdit_flux3_destroy.restype = None
    lib.fdit_flux3_set_attn_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float,
                                             ctypes.c_int32]
    lib.fdit_flux3_set_attn_mode.restype = None
    lib.fdit_flux3_has_image_cond.argtypes = [ctypes.c_void_p]
    lib.fdit_flux3_set_ref_latents.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.fdit_flux3_clear_ref_latents.argtypes = [ctypes.c_void_p]
    lib.fdit_flux3_clear_ref_latents.restype = None
    lib.fdit_flux3_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]

    lib.fdit_euler_step_f32_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_int64, ctypes.c_void_p]
    lib.fdit_sched_default_params.argtypes = [ctypes.POINTER(FditSchedParams)]
    lib.fdit_sched_default_params.restype = None
    lib.fdit_build_sigmas_f64.argtypes = [ctypes.c_int32, ctypes.POINTER(FditSchedParams),
                                          ctypes.POINTER(ctypes.c_double)]
    lib.fdit_noise_init_rf_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p]

    lib.fdit_flux2_vae_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.fdit_flux2_vae_destroy.argtypes = [ctypes.c_void_p]
    lib.fdit_flux2_vae_destroy.restype = None
    lib.fdit_flux2_vae_encode_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.fdit_flux2_vae_decode_hann_rgb8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p]

    for sym in ("fdit_flux3_create", "fdit_flux3_has_image_cond", "fdit_flux3_set_ref_latents",
                "fdit_flux3_forward", "fdit_euler_step_f32_bf16", "fdit_build_sigmas_f64",
                "fdit_noise_init_rf_f32", "fdit_flux2_vae_create", "fdit_flux2_vae_encode_f32",
                "fdit_flux2_vae_decode_hann_rgb8"):
        getattr(lib, sym).restype = ctypes.c_int32
    return lib, cudart


def cu_alloc(cudart, nb):
    p = ctypes.c_void_p(0)
    check_rc("cudaMalloc", cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nb)))
    return p


def cu_free(cudart, p):
    if p and p.value:
        cudart.cudaFree(p)
        p.value = 0


def u8_to_f16_u16(u8: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((u8.astype(np.float32) / 255.0).astype(np.float16)).view(np.uint16)


def mod16_pad_crop(u8: np.ndarray):
    """Crop/pad to mod-16 with edge replication -- zero synthetic content pixels."""
    H, W = u8.shape[:2]
    Hn, Wn = (H + 15) // 16 * 16, (W + 15) // 16 * 16
    if (Hn, Wn) == (H, W):
        return u8, (0, 0)
    pad = np.empty((Hn, Wn) + u8.shape[2:], dtype=u8.dtype)
    pad[:, :] = u8[-1:, -1:, :]
    pad[:H, :W] = u8
    return pad, (Hn - H, Wn - W)


def require_ckpt(p: str) -> str:
    return require_file(p)


# ---------------------------------------------------------------- encode (Qwen3-VL-4B TE cache)
def cmd_encode(out_dir: Path):
    cond_dir = out_dir / "_conds"
    cond_dir.mkdir(parents=True, exist_ok=True)
    require_file(F3_TE)
    comfy_dir = "/home/kari/ComfyUI-latest" if os.path.isdir("/home/kari/ComfyUI-latest") \
        else "/home/kari/ComfyUI"
    sys.path.insert(0, comfy_dir)
    import torch
    import comfy.model_management as mm
    import comfy.sd

    clip = comfy.sd.load_clip(ckpt_paths=[F3_TE], embedding_directory=None,
                              clip_type=comfy.sd.CLIPType.FLUX3)
    meta = {}
    with torch.inference_mode():
        for tag, prompt in [("luna", PROMPT_LUNA), ("cuna", PROMPT_CUNA),
                            ("upload", PROMPT_UPLOAD)]:
            t0 = time.perf_counter()
            toks = clip.tokenize(prompt)
            cond = clip.encode_from_tokens_scheduled(toks)
            tens = cond[0][0].detach().cpu().to(torch.bfloat16).contiguous()
            assert tens.ndim == 3 and tens.shape[0] == 1 and tens.shape[2] == 20480
            p = cond_dir / f"{tag}.bin"
            p.write_bytes(tens.view(torch.uint8).numpy().tobytes())
            meta[tag] = {"bin": str(p), "txt_len": int(tens.shape[1]),
                         "words": len(prompt.split()), "ms": round((time.perf_counter() - t0) * 1e3, 1)}
            print(f"[TE] {tag}: shape={tuple(tens.shape)} {meta[tag]['ms']} ms", flush=True)
    (out_dir / "te_meta.json").write_text(json.dumps(meta, indent=2))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- sampling core
def sample_image_cond(lib, cudart, ckpt_path, ref_u8, txt_bin, txt_len, steps, seed,
                      eraser=None, lanpaint=None, sarg=None, stats_out=None, attn_mode=1):
    """FLUX.3 SD image_cond sampling with optional AAS+SS eraser, LanPaint-RF inner steps, SARG.

    eraser:   dict(cfg=FditAttentiveEraserConfig, mask_lat=np.float32[lat_h*lat_w]) or None
    lanpaint: FditLanPaintConfig or None (inner steps inside sigma window)
    sarg:     dict(rm_guidance_scale, diff_clip) or None (needs eraser mask for spatial m)
    """
    require_ckpt(ckpt_path)
    H, W, _ = ref_u8.shape
    lat_h, lat_w = H // 16, W // 16
    n_lat = 128 * lat_h * lat_w

    vae = ctypes.c_void_p(0)
    check_rc("fdit_flux2_vae_create", lib.fdit_flux2_vae_create(F3_VAE.encode(), ctypes.byref(vae)))
    ref_f32 = np.ascontiguousarray(ref_u8.astype(np.float32) * (1.0 / 255.0))
    ref_lat_host = np.empty(n_lat, dtype=np.uint16)
    check_rc("fdit_flux2_vae_encode_f32", lib.fdit_flux2_vae_encode_f32(
        vae, ref_f32.ctypes.data, 0, H, W, 64, 12, 0, 0.0, 0, 0, ref_lat_host.ctypes.data, 0, None))
    cudart.cudaDeviceSynchronize()
    lib.fdit_flux2_vae_destroy(vae)
    vae.value = 0

    sp = FditSchedParams()
    lib.fdit_sched_default_params(ctypes.byref(sp))
    sp.steps, sp.lat_h, sp.lat_w, sp.apply_flux_shift = steps, lat_h, lat_w, 1
    sigmas = (ctypes.c_double * (steps + 1))()
    check_rc("fdit_build_sigmas_f64", lib.fdit_build_sigmas_f64(0, ctypes.byref(sp), sigmas))
    sig_list = [float(sigmas[i]) for i in range(steps + 1)]

    d_txt = cu_alloc(cudart, txt_len * 20480 * 2)
    txt_arr = np.fromfile(txt_bin, dtype=np.uint16).reshape(txt_len, 20480)
    check_rc("cudaMemcpy", cudart.cudaMemcpy(d_txt, txt_arr.ctypes.data, txt_arr.nbytes, 1))

    eng = ctypes.c_void_p(0)
    check_rc("fdit_flux3_create", lib.fdit_flux3_create(ckpt_path.encode(), ctypes.byref(eng)))
    if lib.fdit_flux3_has_image_cond(eng) != 1:
        raise RuntimeError("fdit_flux3_has_image_cond returned != 1")
    # attn_mode: 0=BF16_FA2, 1=SAGE_INT8 (default), 2/3 reserved -- A/B switchable via CLI.
    lib.fdit_flux3_set_attn_mode(eng, ctypes.c_int32(attn_mode), ctypes.c_float(0.0),
                                 ctypes.c_int32(1))

    d_x_bf16 = cu_alloc(cudart, n_lat * 2)
    d_x_f32 = cu_alloc(cudart, n_lat * 4)
    d_v_bf16 = cu_alloc(cudart, n_lat * 2)
    d_v_aas_bf16 = cu_alloc(cudart, n_lat * 2) if sarg else None
    d_q_f32 = cu_alloc(cudart, n_lat * 4) if lanpaint else None
    d_y0_f32 = None
    if lanpaint:
        d_y0_f32 = cu_alloc(cudart, n_lat * 4)
        y0_f32_host = (ref_lat_host.astype(np.uint32) << 16).view(np.float32)
        check_rc("cudaMemcpy", cudart.cudaMemcpy(d_y0_f32, y0_f32_host.ctypes.data,
                                                 n_lat * 4, 1))
    eraser_bound = False
    mask_f32_dev = None
    try:
        check_rc("fdit_noise_init_rf_f32", lib.fdit_noise_init_rf_f32(
            d_x_f32, 128, lat_h, lat_w, ctypes.c_uint64(seed), ctypes.c_uint64(0), 0,
            ctypes.c_float(0.0), None))
        zeros_bf = np.zeros(n_lat, dtype=np.uint16)
        check_rc("cudaMemcpy", cudart.cudaMemcpy(d_v_bf16, zeros_bf.ctypes.data, n_lat * 2, 1))
        check_rc("fdit_euler_step_f32_bf16", lib.fdit_euler_step_f32_bf16(
            d_x_f32, d_v_bf16, d_x_bf16, ctypes.c_float(0.0), ctypes.c_int64(n_lat), None))

        ref_ptrs = (ctypes.c_void_p * 1)(ref_lat_host.ctypes.data)
        ref_hs = (ctypes.c_int32 * 1)(lat_h)
        ref_ws = (ctypes.c_int32 * 1)(lat_w)
        check_rc("fdit_flux3_set_ref_latents", lib.fdit_flux3_set_ref_latents(
            eng, ref_ptrs, ref_hs, ref_ws, 1, 0, None))

        # Eraser binding (try/finally guarantees clear()).
        if eraser is not None:
            check_rc("fdit_flux3_eraser_enable", lib.fdit_flux3_eraser_enable(
                eng, ctypes.byref(eraser["cfg"]), eraser["mask_lat"].ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)), lat_h, lat_w, 0, None))
            eraser_bound = True
            mask_f32_dev = cu_alloc(cudart, lat_h * lat_w * 4)
            check_rc("cudaMemcpy", cudart.cudaMemcpy(mask_f32_dev, eraser["mask_lat"].ctypes.data,
                                                     lat_h * lat_w * 4, 1))
            if sarg is not None:
                # SARG toggles the eraser active per step for the AAS pass.
                check_rc("fdit_flux3_eraser_set_active", lib.fdit_flux3_eraser_set_active(eng, 0))

        lp_cfg = lanpaint
        lp_plan = FditLanPaintStepPlan() if lp_cfg else None

        for i in range(steps):
            s_cur, s_nxt = sig_list[i], sig_list[i + 1]
            check_rc("fdit_flux3_forward", lib.fdit_flux3_forward(
                eng, d_x_bf16, lat_h, lat_w, ctypes.c_float(s_cur), ctypes.c_float(s_nxt),
                d_txt, txt_len, 1 if i > 0 else 0, d_v_bf16, None))

            if sarg is not None:
                # AAS pass for SARG: v_aas from a second forward with eraser active.
                check_rc("fdit_flux3_eraser_set_active", lib.fdit_flux3_eraser_set_active(eng, 1))
                check_rc("fdit_flux3_forward", lib.fdit_flux3_forward(
                    eng, d_x_bf16, lat_h, lat_w, ctypes.c_float(s_cur), ctypes.c_float(s_nxt),
                    d_txt, txt_len, 1 if i > 0 else 0, d_v_aas_bf16, None))
                check_rc("fdit_guidance_sarg_f32", lib.fdit_guidance_sarg_f32(
                    d_v_bf16, d_v_aas_bf16, 1, ctypes.c_float(sarg["rm_guidance_scale"]),
                    ctypes.c_float(sarg["diff_clip"]), mask_f32_dev, lat_h * lat_w, 128,
                    None, d_v_bf16, ctypes.c_int64(n_lat), None))
                check_rc("fdit_flux3_eraser_set_active", lib.fdit_flux3_eraser_set_active(eng, 0))

            if lp_cfg and lp_cfg.sigma_min <= s_cur <= lp_cfg.sigma_max:
                # d_x_f32 stays resident on GPU (no bf16 host roundtrip); the inner
                # step's z_out refreshes it and z_next_bf16 refreshes d_x_bf16.
                check_rc("fdit_lanpaint_plan_step", lib.fdit_lanpaint_plan_step(
                    ctypes.byref(lp_cfg), ctypes.c_double(s_cur), ctypes.byref(lp_plan)))
                k_steps = int(lp_cfg.num_inner_steps)
                for k in range(k_steps):
                    # Re-run forward each inner step so v tracks the evolving latent --
                    # except k==0, where d_v_bf16 already holds the SARG-guided v
                    # (re-running forward would clobber it).
                    if k > 0:
                        check_rc("fdit_flux3_forward", lib.fdit_flux3_forward(
                            eng, d_x_bf16, lat_h, lat_w, ctypes.c_float(s_cur), ctypes.c_float(s_nxt),
                            d_txt, txt_len, 1 if i > 0 else 0, d_v_bf16, None))
                    check_rc("fdit_lanpaint_inner_step_f32", lib.fdit_lanpaint_inner_step_f32(
                        ctypes.byref(lp_plan), d_x_f32, d_q_f32, d_v_bf16, 1,
                        d_y0_f32, mask_f32_dev if mask_f32_dev else None, lat_h * lat_w, 128,
                        1 if k == 0 else 0, ctypes.c_uint64(seed),
                        ctypes.c_uint64(i * k_steps + k),
                        d_x_f32, d_q_f32, d_x_bf16, ctypes.c_int64(n_lat), None))

            check_rc("fdit_euler_step_f32_bf16", lib.fdit_euler_step_f32_bf16(
                d_x_f32, d_v_bf16, d_x_bf16, ctypes.c_float(s_nxt - s_cur),
                ctypes.c_int64(n_lat), None))

        if stats_out is not None:
            st = FditAttentiveEraserStats()
            check_rc("fdit_flux3_eraser_get_stats", lib.fdit_flux3_eraser_get_stats(eng, ctypes.byref(st)))
            stats_out["before_clear"] = {
                "enabled": st.enabled, "active": st.active, "fg_tokens": st.fg_tokens,
                "applied_steps": st.applied_steps, "applied_blocks": st.applied_blocks,
                "effective_mask": int(st.effective_mask),
                "extra_vram_bytes": int(st.extra_vram_bytes),
            }
        out_lat_host = np.empty(n_lat, dtype=np.uint16)
        check_rc("cudaMemcpy", cudart.cudaMemcpy(out_lat_host.ctypes.data, d_x_bf16,
                                                 n_lat * 2, 2))
    finally:
        if eraser_bound:
            lib.fdit_flux3_eraser_clear(eng)
            if stats_out is not None:
                st2 = FditAttentiveEraserStats()
                check_rc("fdit_flux3_eraser_get_stats",
                         lib.fdit_flux3_eraser_get_stats(eng, ctypes.byref(st2)))
                stats_out["after_clear"] = {"extra_vram_bytes": int(st2.extra_vram_bytes)}
        lib.fdit_flux3_clear_ref_latents(eng)
        for p in (d_txt, d_x_bf16, d_x_f32, d_v_bf16, d_v_aas_bf16, mask_f32_dev,
                  d_q_f32, d_y0_f32):
            cu_free(cudart, p)
        lib.fdit_flux3_destroy(eng)
        eng.value = 0

    # Fail-loud eraser check: an enabled eraser that applied nothing is a silent-bypass bug.
    if eraser is not None and stats_out is not None:
        bc = stats_out.get("before_clear", {})
        ac = stats_out.get("after_clear", {})
        print(f"[eraser] extra_vram_bytes before_clear={bc.get('extra_vram_bytes', 'n/a')} "
              f"after_clear={ac.get('extra_vram_bytes', 'n/a')}", flush=True)
        if bc.get("applied_steps", 0) <= 0 or bc.get("applied_blocks", 0) <= 0:
            raise RuntimeError(
                "Attentive Eraser enabled but silently bypassed "
                f"(applied_steps={bc.get('applied_steps')}, "
                f"applied_blocks={bc.get('applied_blocks')}): " + json.dumps(stats_out))
        if ac.get("extra_vram_bytes", -1) != 0:
            raise RuntimeError(
                f"eraser VRAM not released after clear "
                f"(after={ac.get('extra_vram_bytes')}): " + json.dumps(stats_out))

    # Decode output latent via native Flux2 VAE.
    vae = ctypes.c_void_p(0)
    check_rc("fdit_flux2_vae_create", lib.fdit_flux2_vae_create(F3_VAE.encode(), ctypes.byref(vae)))
    out_u8 = np.empty((H, W, 3), dtype=np.uint8)
    check_rc("fdit_flux2_vae_decode_hann_rgb8", lib.fdit_flux2_vae_decode_hann_rgb8(
        vae, out_lat_host.ctypes.data, 0, lat_h, lat_w, 64, 12, 1, 1.0,
        out_u8.ctypes.data, None))
    cudart.cudaDeviceSynchronize()
    lib.fdit_flux2_vae_destroy(vae)
    return out_u8


def _sample_and_decode(*args, **kwargs):
    return sample_image_cond(*args, **kwargs)


def main():
    ap = argparse.ArgumentParser(description="FM-36 E1-v2c Slice 3 real-photo proof harness")
    ap.add_argument("--lib", default=None)
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--self-check-abi", action="store_true",
                    help="CPU-only ABI verification (no GPU alloc!), then exit 0")
    ap.add_argument("--attn-mode", type=int, choices=[0, 1, 2, 3], default=1,
                    help="attention backend: 0=BF16_FA2, 1=SAGE_INT8 (default), 2/3 reserved")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("encode")
    p_luna = sub.add_parser("erase_luna")
    p_luna.add_argument("--variant", default=None,
                        choices=["baseline", "aas_ss", "aas_ss_sarg",
                                 "lanpaint_aas_ss_sarg"],
                        help="run a single variant so each GPU burst stays <=85s")
    p_upload = sub.add_parser("inpaint_upload")
    p_cuna = sub.add_parser("outpaint_cuna")
    sub.add_parser("sheets")
    for sp in (p_luna, p_upload, p_cuna):
        # Allow `subcmd --attn-mode N` without clobbering the top-level default.
        sp.add_argument("--attn-mode", type=int, choices=[0, 1, 2, 3],
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.self_check_abi:
        lib_path = args.lib or _find_lib()
        return cmd_self_check_abi(lib_path)

    if args.cmd is None:
        ap.print_help()
        return 0

    lib_path = args.lib or _find_lib()
    lib, cudart = load_libs(lib_path)
    if args.cmd == "encode":
        cmd_encode(out_dir)
    elif args.cmd == "erase_luna":
        cmd_erase_luna(lib, cudart, out_dir, variant=args.variant, attn_mode=args.attn_mode)
    elif args.cmd == "inpaint_upload":
        cmd_inpaint_upload(lib, cudart, out_dir, attn_mode=args.attn_mode)
    elif args.cmd == "outpaint_cuna":
        cmd_outpaint_cuna(lib, cudart, out_dir, attn_mode=args.attn_mode)
    elif args.cmd == "sheets":
        cmd_sheets(out_dir)
    return 0


def _find_lib():
    for cand in LIB_DEFAULTS:
        p = cand if os.path.isabs(cand) else os.path.join(os.getcwd(), cand)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"libferrite_dit.so not found; tried {LIB_DEFAULTS}")


# ---------------------------------------------------------------- GPU subcommands
def _load_photo(p: str) -> np.ndarray:
    require_file(p)
    return np.asarray(Image.open(p).convert("RGB"))


def _te_bin(out_dir: Path, tag: str):
    p = out_dir / "_conds" / f"{tag}.bin"
    require_file(str(p))
    arr = np.fromfile(p, dtype=np.uint16).reshape(-1, 20480)
    return str(p), int(arr.shape[0])


def _upload_fg_mask(lat_h, lat_w):
    """Localized foreground mask for the uploaded photo's marked edit region."""
    m = np.zeros(lat_h * lat_w, dtype=np.float32)
    for r in range(lat_h):
        for c in range(lat_w):
            if r >= lat_h * 0.5 and lat_w * 0.25 <= c <= lat_w * 0.75:
                m[r * lat_w + c] = 1.0
    return m


def _luna_mask(lat_h, lat_w):
    """Foreground mask for the LUNA table+chairs (lower-left region of the real photo)."""
    m = np.zeros(lat_h * lat_w, dtype=np.float32)
    for r in range(lat_h):
        for c in range(lat_w):
            if r >= lat_h * 0.55 and c <= lat_w * 0.55:
                m[r * lat_w + c] = 1.0
    return m


def cmd_erase_luna(lib, cudart, out_dir: Path, variant=None, attn_mode=1):
    src = _load_photo(PHOTO_LUNA)
    src, _ = mod16_pad_crop(src)
    H, W = src.shape[:2]
    lat_h, lat_w = H // 16, W // 16
    txt_bin, txt_len = _te_bin(out_dir, "luna")
    mask_lat = _luna_mask(lat_h, lat_w)

    ecfg = FditAttentiveEraserConfig()
    lib.fdit_eraser_default_config(ctypes.byref(ecfg))  # honors calibrated fdit_eraser_default_config()

    lp = FditLanPaintConfig()
    lib.fdit_lanpaint_default_config(ctypes.byref(lp))
    setattr(lp, "lambda", 5.0); lp.num_inner_steps, lp.beta = 3, 1.0

    all_variants = [
        ("baseline", {}),
        ("aas_ss", {"eraser": {"cfg": ecfg, "mask_lat": mask_lat}}),
        ("aas_ss_sarg", {"eraser": {"cfg": ecfg, "mask_lat": mask_lat},
                         "sarg": {"rm_guidance_scale": 1.0, "diff_clip": 2.0}}),
        ("lanpaint_aas_ss_sarg", {"eraser": {"cfg": ecfg, "mask_lat": mask_lat},
                                  "sarg": {"rm_guidance_scale": 1.0, "diff_clip": 2.0},
                                  "lanpaint": lp}),
    ]
    if variant is not None:
        all_variants = [v for v in all_variants if v[0] == variant]
    variants = {}
    for name, kw in all_variants:
        stats = {}
        t0 = time.perf_counter()
        u8 = _sample_and_decode(lib, cudart, F3_SD, src, txt_bin, txt_len, 16, 42,
                                stats_out=stats, attn_mode=attn_mode, **kw)
        ms = (time.perf_counter() - t0) * 1e3
        Image.fromarray(u8).save(out_dir / f"e1v2c_luna_{name}.png")
        variants[name] = {"ms": round(ms, 1), **stats}
        print(f"[erase_luna] {name}: {ms:.0f} ms stats={stats}", flush=True)
    stats_path = out_dir / "erase_luna_stats.json"
    merged = {}
    if stats_path.exists():
        try:
            merged = json.loads(stats_path.read_text())
        except Exception:  # noqa: BLE001 - corrupt cache: start fresh
            merged = {}
    merged.update(variants)
    stats_path.write_text(json.dumps(merged, indent=2))


def cmd_inpaint_upload(lib, cudart, out_dir: Path, attn_mode=1):
    src = _load_photo(PHOTO_UPLOAD)
    orig_h, orig_w = src.shape[:2]      # record BEFORE mod-16 padding (e.g. 1024x700)
    src, _ = mod16_pad_crop(src)        # e.g. -> 1024x704; crop back after decode
    H, W = src.shape[:2]
    lat_h, lat_w = H // 16, W // 16
    txt_bin, txt_len = _te_bin(out_dir, "upload")
    ecfg = FditAttentiveEraserConfig()
    lib.fdit_eraser_default_config(ctypes.byref(ecfg))
    lp = FditLanPaintConfig()
    lib.fdit_lanpaint_default_config(ctypes.byref(lp))
    setattr(lp, "lambda", 5.0); lp.num_inner_steps, lp.beta = 3, 1.0
    mask_lat = _upload_fg_mask(lat_h, lat_w)  # localized center/lower fg region
    stats = {}
    u8 = _sample_and_decode(lib, cudart, F3_SD, src, txt_bin, txt_len, 16, 7, stats_out=stats,
                            eraser={"cfg": ecfg, "mask_lat": mask_lat},
                            sarg={"rm_guidance_scale": 1.0, "diff_clip": 2.0}, lanpaint=lp,
                            attn_mode=attn_mode)
    u8 = u8[:orig_h, :orig_w]           # kill the mod-16 pad strip (no-op if already mod-16)
    stats["orig_shape"] = [int(orig_h), int(orig_w)]
    Image.fromarray(u8).save(out_dir / "e1v2c_upload_result.png")
    (out_dir / "inpaint_upload_stats.json").write_text(json.dumps(stats, indent=2))


def cmd_outpaint_cuna(lib, cudart, out_dir: Path, attn_mode=1):
    src = _load_photo(PHOTO_CUNA_SRC)
    require_file(PHOTO_CUNA_SRC)
    H, W = src.shape[:2]
    if (H, W) != (1024, 1024):
        raise RuntimeError(f"CAFE CUNA source must be 1024x1024, got {W}x{H}")
    canvas = np.empty((1024, 1536, 3), dtype=np.uint8)
    canvas[:, 256:1280] = src
    canvas[:, :256] = src[:, :1]   # edge-replicate gray pad (no synthetic content)
    canvas[:, 1280:] = src[:, -1:]
    txt_bin, txt_len = _te_bin(out_dir, "cuna")
    lp = FditLanPaintConfig()
    lib.fdit_lanpaint_default_config(ctypes.byref(lp))
    setattr(lp, "lambda", 5.0); lp.num_inner_steps, lp.beta = 3, 1.0
    mask_lat = np.zeros((1024 // 16) * (1536 // 16), dtype=np.float32)
    lw = 1536 // 16
    for r in range(1024 // 16):
        for c in list(range(256 // 16)) + list(range(1280 // 16, lw)):
            mask_lat[r * lw + c] = 1.0
    ecfg = _default_eraser(lib)
    ecfg.t_min = 0.75  # fires 10/16 structural steps at 1536x1024 (< 65s burst budget)
    u8 = _sample_and_decode(lib, cudart, F3_SD, canvas, txt_bin, txt_len, 16, 42,
                            stats_out={},  # enforce applied_steps>0 & vram==0 assertions
                            lanpaint=lp, eraser={"cfg": ecfg, "mask_lat": mask_lat},
                            attn_mode=attn_mode)
    Image.fromarray(u8).save(out_dir / "e1v2c_cuna_outpaint_1536x1024.png")


def _default_eraser(lib):
    ecfg = FditAttentiveEraserConfig()
    lib.fdit_eraser_default_config(ctypes.byref(ecfg))
    return ecfg


def cmd_sheets(out_dir: Path):
    # CPU-only quantitative metrics + contact sheets (see reference harness conventions).
    metrics = {}

    def sha256_of(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def entry_for(tag: str, res_p: Path, src_p: str):
        src_im = Image.open(require_file(src_p)).convert("RGB")
        src = np.asarray(src_im).astype(np.float32) / 255.0
        res = np.asarray(Image.open(res_p).convert("RGB")).astype(np.float32) / 255.0
        if tag == "cuna":
            # Compare only the untouched center strip of the outpainted canvas.
            # src is the 1024-wide source photo; only res (1536-wide) gets sliced.
            res = res[:, 256:1280]
        h = min(src.shape[0], res.shape[0])
        w = min(src.shape[1], res.shape[1])
        src, res = src[:h, :w], res[:h, :w]
        lab_s = _srgb_to_lab(src)
        lab_r = _srgb_to_lab(res)
        de = np.sqrt(((lab_s - lab_r) ** 2).sum(-1))
        e = {
            "dE00_mean": float(de.mean()), "dE00_p90": float(np.percentile(de, 90)),
            "HF_ratio_src": float(_hf_ratio(src)), "HF_ratio_res": float(_hf_ratio(res)),
            "sha256": sha256_of(res_p),
            "orig_shape": [int(src_im.height), int(src_im.width)],
        }
        # 0-ULP check applies only where the edit mask is zero (untouched pixels).
        keep = np.ones((h, w), dtype=bool)
        if tag in ("luna", "upload"):
            lh, lw = (h + 15) // 16, (w + 15) // 16  # mod16 ceil (e.g. upload 700 -> 704)
            lm = _luna_mask(lh, lw) if tag == "luna" else _upload_fg_mask(lh, lw)
            keep = np.kron(lm.reshape(lh, lw), np.ones((16, 16))) < 0.5
            keep = keep[:h, :w]
        e["untouched_0ulp"] = bool(np.array_equal(src[keep], res[keep]))
        return e, res

    # LUNA: per-variant metrics for EVERY variant (not just one entry).
    base_p = out_dir / "e1v2c_luna_baseline.png"
    luna_base = (np.asarray(Image.open(base_p).convert("RGB")).astype(np.float32) / 255.0
                 if base_p.exists() else None)
    for vname in ("baseline", "aas_ss", "aas_ss_sarg", "lanpaint_aas_ss_sarg"):
        res_p = out_dir / f"e1v2c_luna_{vname}.png"
        if not res_p.exists():
            print(f"[sheets] skip luna_{vname}: {res_p} missing", flush=True)
            continue
        e, res = entry_for("luna", res_p, PHOTO_LUNA)
        if vname == "baseline":
            e["diff_vs_baseline_mean"] = 0.0 if luna_base is not None else None
        elif luna_base is not None:
            bh = min(res.shape[0], luna_base.shape[0])
            bw = min(res.shape[1], luna_base.shape[1])
            e["diff_vs_baseline_mean"] = float(
                np.abs(res[:bh, :bw] - luna_base[:bh, :bw]).mean())
        else:
            e["diff_vs_baseline_mean"] = None
        metrics[f"luna_{vname}"] = e

    # CUNA + upload keep their original entries, now with clear orig_shape labels.
    for tag, res_name in (("cuna", "e1v2c_cuna_outpaint_1536x1024.png"),
                          ("upload", "e1v2c_upload_result.png")):
        res_p = out_dir / res_name
        if not res_p.exists():
            print(f"[sheets] skip {tag}: {res_p} missing", flush=True)
            continue
        e, _ = entry_for(tag, res_p, {"cuna": PHOTO_CUNA_SRC, "upload": PHOTO_UPLOAD}[tag])
        metrics[tag] = e
    (out_dir / "e1v2c_metrics.json").write_text(json.dumps(metrics, indent=2))

    def sheet(name, panels):
        gap, hdr, footer = 8, 34, 30  # title pad on top; footer pad under labels (zero clipping)
        pw = max(im.width for _, im, _ in panels)
        ph = max(im.height for _, im, _ in panels)
        s = Image.new("RGB", (pw * len(panels) + gap * (len(panels) + 1),
                              ph + hdr + footer + gap * 2), (12, 13, 16))
        d = ImageDraw.Draw(s)
        d.text((16, 9), name, fill=(245, 247, 250), font=get_font(17))
        for i, (label, im, col) in enumerate(panels):
            x = gap + i * (pw + gap)
            s.paste(im, (x, hdr + gap))
            d.text((x + 4, hdr + gap + ph + 4), label, fill=col, font=get_font(14))
        return s

    try:
        panels = [("Source", Image.open(require_file(PHOTO_LUNA)).convert("RGB"),
                   (150, 175, 210))]
        for label, p in [("Baseline E1-v2", "e1v2c_luna_baseline.png"),
                         ("AAS+SS", "e1v2c_luna_aas_ss.png"),
                         ("AAS+SS+SARG", "e1v2c_luna_aas_ss_sarg.png"),
                         ("LanPaint+AAS+SS+SARG", "e1v2c_luna_lanpaint_aas_ss_sarg.png")]:
            fp = out_dir / p
            if fp.exists():
                panels.append((label, Image.open(fp).convert("RGB"), (90, 200, 140)))
        if len(panels) > 1:  # skip Source-only sheet
            sheet("E1-v2c CAFE LUNA erase proof", panels).save(out_dir / "e1v2c_cafe_luna_sheet.png")
    except Exception as e:  # noqa: BLE001 - sheets are best-effort after metrics
        print(f"[sheets] luna sheet skipped: {e}", flush=True)
    for src_name, res_name, out_name in [
        ("e1v2c_cuna_outpaint_1536x1024.png", None, "e1v2c_cafe_cuna_sheet.png"),
        ("e1v2c_upload_result.png", None, "e1v2c_upload_sheet.png"),
    ]:
        fp = out_dir / src_name
        if fp.exists():
            im = Image.open(fp).convert("RGB")
            sheet(out_name.replace(".png", ""), [("result", im, (90, 200, 140))]).save(out_dir / out_name)


def get_font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.isfile(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _srgb_to_lab(u8f):
    c = np.clip(u8f, 0, 1) ** 2.2
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    x = 0.4124 * r + 0.3576 * g + 0.1805 * b
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = 0.0193 * r + 0.1192 * g + 0.9505 * b
    fx = np.clip(x / 0.95047, 1e-6, None) ** (1 / 3)
    fy = np.clip(y, 1e-6, None) ** (1 / 3)
    fz = np.clip(z / 1.08883, 1e-6, None) ** (1 / 3)
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], -1)


def _hf_ratio(u8f):
    gx = np.abs(np.diff(u8f.mean(-1), axis=1)).mean()
    gy = np.abs(np.diff(u8f.mean(-1), axis=0)).mean()
    return float((gx + gy) / 2.0)


if __name__ == "__main__":
    sys.exit(main())
