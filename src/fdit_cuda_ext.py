"""Zero-build-dependency Python ctypes binding to libferrite_dit.so / ferrite_dit.dll."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover - headless ctypes / CI environments without PyTorch
    torch = None  # type: ignore[assignment]

__version__ = "0.2.0"

_LIB: Optional[ctypes.CDLL] = None
_WIN_DLL_DIRS: list = []


def _register_win_dll_dirs(dll_path: str) -> None:
    """Register DLL search directories on Windows Python 3.8+ (ignores PATH for ctypes.CDLL)."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dll_p = Path(dll_path).resolve()
    # Inspect the DLL's import table to prefer the exact CUDA major toolkit (13 vs 12) it links against.
    want_major: Optional[int] = None
    try:
        raw = dll_p.read_bytes()
        if b"cudart64_13.dll" in raw:
            want_major = 13
        elif b"cudart64_12.dll" in raw:
            want_major = 12
    except OSError:
        pass

    def _ver_key(p: Path) -> Tuple[int, int, int]:
        name = p.parent.name if p.name.lower() == "bin" else p.name
        s = name.lstrip("vV")
        parts = []
        for tok in s.replace("_", ".").split("."):
            if tok.isdigit():
                parts.append(int(tok))
        maj = parts[0] if len(parts) > 0 else 0
        minv = parts[1] if len(parts) > 1 else 0
        match_pri = 1 if (want_major is not None and maj == want_major) else 0
        return (match_pri, maj, minv)

    cuda_bins: list[Path] = []
    for k, v in os.environ.items():
        if (k == "CUDA_PATH" or k == "CUDA_HOME" or k.startswith("CUDA_PATH_V")) and v:
            for sub in (("bin", "x64"), ("bin",)):
                b = Path(v).joinpath(*sub)
                if b.is_dir():
                    cuda_bins.append(b)
    cuda_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if cuda_root.is_dir():
        for child in cuda_root.iterdir():
            for sub in (("bin", "x64"), ("bin",)):
                b = child.joinpath(*sub)
                if b.is_dir():
                    cuda_bins.append(b)
    cuda_bins.sort(key=_ver_key, reverse=True)

    dirs: list[Path] = [dll_p.parent]
    dirs.extend(cuda_bins)
    try:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            dirs.append(torch_lib)
    except Exception:
        pass

    seen = set()
    for d in dirs:
        try:
            key = str(d.resolve()).lower()
        except OSError:
            continue
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        try:
            _WIN_DLL_DIRS.append(os.add_dll_directory(str(d)))
        except OSError:
            pass


def load_lib(path: Optional[str] = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    if path is None:
        fname = "ferrite_dit.dll" if sys.platform == "win32" else "libferrite_dit.so"
        repo = Path(__file__).resolve().parent.parent
        candidates = [
            repo / "build" / "bin" / "Release" / fname,
            repo / "build" / "bin" / fname,
            repo / "build" / fname,
            repo / "build-win" / "bin" / "Release" / fname,
            repo / "build-win" / "bin" / fname,
            repo / "cuda" / "build" / "bin" / "Release" / fname,
            repo / "cuda" / "build" / "bin" / fname,
            repo / "cuda" / "build" / fname,
            Path.home() / ".cache" / "ferrite-dit" / "cuda-build" / "bin" / fname,
            Path.home() / ".cache" / "ferrite-dit" / "cuda-build" / fname,
        ]
        env_path = os.environ.get("FERRITE_DIT_LIB")
        if env_path:
            candidates.insert(0, Path(env_path))
        for c in candidates:
            if c.exists():
                path = str(c)
                break
        if path is None:
            raise FileNotFoundError(f"Could not locate {fname} in {candidates}")
    _register_win_dll_dirs(path)
    lib = ctypes.CDLL(path)
    c_vp, c_i32, c_f32, c_sz = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_size_t
    lib.fdit_fwht256_f32.argtypes = [c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_fwht256_f32.restype = c_i32
    lib.fdit_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_convrot_quant_i8_bf16.restype = c_i32
    lib.fdit_adaln_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp]
    lib.fdit_adaln_convrot_quant_i8_bf16.restype = c_i32
    lib.fdit_swiglu_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_swiglu_convrot_quant_i8_bf16.restype = c_i32
    lib.fdit_int8_gemm_bf16.argtypes = [c_vp] * 9 + [c_sz, c_i32, c_i32, c_i32, c_vp]
    lib.fdit_int8_gemm_bf16.restype = c_i32
    lib.fdit_sage_attn_workspace_bytes.argtypes = [c_i32, c_i32, c_i32]
    lib.fdit_sage_attn_workspace_bytes.restype = c_sz
    lib.fdit_sage_attn_qkv_bf16.argtypes = [c_vp, c_vp, c_vp, c_sz, c_i32, c_i32, c_i32, c_f32, c_vp]
    lib.fdit_sage_attn_qkv_bf16.restype = c_i32
    lib.fdit_sage_attn_qkv_sparge_bf16.argtypes = [c_vp, c_vp, c_vp, c_sz, c_i32, c_i32, c_f32, c_f32, c_vp]
    lib.fdit_sage_attn_qkv_sparge_bf16.restype = c_i32
    lib.fdit_nvfp4_bscale_bytes.argtypes = [c_i32, c_i32]
    lib.fdit_nvfp4_bscale_bytes.restype = c_sz
    lib.fdit_nvfp4_is_supported.argtypes = []
    lib.fdit_nvfp4_is_supported.restype = c_i32
    lib.fdit_nvfp4_quant_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_nvfp4_quant_bf16.restype = c_i32
    lib.fdit_swiglu_nvfp4_quant_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_swiglu_nvfp4_quant_bf16.restype = c_i32
    lib.fdit_concat_swiglu_nvfp4_quant_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp]
    lib.fdit_concat_swiglu_nvfp4_quant_bf16.restype = c_i32
    lib.fdit_nvfp4_quant_1pass_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_nvfp4_quant_1pass_bf16.restype = c_i32
    lib.fdit_swiglu_nvfp4_quant_1pass_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_swiglu_nvfp4_quant_1pass_bf16.restype = c_i32
    lib.fdit_concat_swiglu_nvfp4_quant_1pass_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp]
    lib.fdit_concat_swiglu_nvfp4_quant_1pass_bf16.restype = c_i32
    lib.fdit_nvfp4_scale_copy_dev.argtypes = [c_vp, c_vp, c_f32, c_vp]
    lib.fdit_nvfp4_scale_copy_dev.restype = c_i32
    lib.fdit_nvfp4_gemm_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f32, c_vp, c_vp, c_vp, c_vp, c_sz, c_i32, c_i32, c_i32, c_vp]
    lib.fdit_nvfp4_gemm_bf16.restype = c_i32
    lib.fdit_unpack_w4a8_to_i8.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_unpack_w4a8_to_i8.restype = c_i32
    lib.fdit_unpack_w6a8_to_i8.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_unpack_w6a8_to_i8.restype = c_i32
    lib.fdit_flux3_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(c_vp)]
    lib.fdit_flux3_create.restype = c_i32
    lib.fdit_flux3_set_attn_mode.argtypes = [c_vp, c_i32, c_f32, c_i32]
    lib.fdit_flux3_set_attn_mode.restype = None
    lib.fdit_flux3_set_sparge_sim.argtypes = [c_vp, c_f32]
    lib.fdit_flux3_set_sparge_sim.restype = None
    lib.fdit_flux3_set_fbc.argtypes = [c_vp, c_f32, c_i32]
    lib.fdit_flux3_set_fbc.restype = None
    lib.fdit_flux3_reset_fbc.argtypes = [c_vp]
    lib.fdit_flux3_reset_fbc.restype = None
    lib.fdit_flux3_get_fbc_skips.argtypes = [c_vp]
    lib.fdit_flux3_get_fbc_skips.restype = c_i32
    lib.fdit_flux3_get_fbc_last_l1.argtypes = [c_vp]
    lib.fdit_flux3_get_fbc_last_l1.restype = c_f32
    lib.fdit_sub_bf16.argtypes = [c_vp, c_vp, c_vp, c_i32, c_vp]
    lib.fdit_sub_bf16.restype = c_i32
    lib.fdit_fbc_delta_l1_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i32, c_vp]
    lib.fdit_fbc_delta_l1_bf16.restype = c_i32
    lib.fdit_flux3_get_stats.argtypes = [c_vp, ctypes.POINTER(FditFlux3Stats)]
    lib.fdit_flux3_get_stats.restype = c_i32
    lib.fdit_flux3_forward.argtypes = [
        c_vp, c_vp, c_i32, c_i32, c_f32, c_f32, c_vp, c_i32, c_i32, c_vp, c_vp,
    ]
    lib.fdit_flux3_forward.restype = c_i32
    lib.fdit_flux2_set_ref_latents.argtypes = [
        c_vp, ctypes.POINTER(c_vp), ctypes.POINTER(c_i32), ctypes.POINTER(c_i32),
        c_i32, c_i32, c_f32, c_vp,
    ]
    lib.fdit_flux2_set_ref_latents.restype = c_i32
    lib.fdit_flux2_clear_ref_kv.argtypes = [c_vp]
    lib.fdit_flux2_clear_ref_kv.restype = None
    lib.fdit_flux3_set_dype.argtypes = [c_vp, c_i32, c_i32, c_i32, c_f32, c_f32, c_f32]
    lib.fdit_flux3_set_dype.restype = None
    lib.fdit_flux2_set_ref_untwist.argtypes = [c_vp, c_f32, c_f32]
    lib.fdit_flux2_set_ref_untwist.restype = None
    lib.fdit_flux2_save_ref_kv.argtypes = [c_vp, ctypes.c_char_p]
    lib.fdit_flux2_save_ref_kv.restype = c_i32
    lib.fdit_flux2_load_ref_kv.argtypes = [c_vp, ctypes.c_char_p, c_vp]
    lib.fdit_flux2_load_ref_kv.restype = c_i32
    lib.fdit_flux2_set_nag.argtypes = [c_vp, c_vp, c_i32, c_i32, c_f32, c_f32, c_f32, c_i32, c_vp]
    lib.fdit_flux2_set_nag.restype = c_i32
    lib.fdit_flux2_clear_nag.argtypes = [c_vp]
    lib.fdit_flux2_clear_nag.restype = None
    lib.fdit_euler_step_masked_f32_bf16.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_f32, c_f32, c_i32, c_i32, c_vp,
    ]
    lib.fdit_euler_step_masked_f32_bf16.restype = c_i32
    lib.fdit_flux3_destroy.argtypes = [c_vp]
    lib.fdit_flux3_destroy.restype = None
    lib.fdit_flux2_vae_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(c_vp)]
    lib.fdit_flux2_vae_create.restype = c_i32
    lib.fdit_flux2_vae_decode_hann_rgb8.argtypes = [
        c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_f32, c_vp, c_vp,
    ]
    lib.fdit_flux2_vae_decode_hann_rgb8.restype = c_i32
    lib.fdit_flux2_vae_get_stats.argtypes = [c_vp, ctypes.POINTER(FditFlux2VaeStats)]
    lib.fdit_flux2_vae_get_stats.restype = c_i32
    lib.fdit_flux2_vae_destroy.argtypes = [c_vp]
    lib.fdit_flux2_vae_destroy.restype = None
    lib.fdit_qwen3_te_create.argtypes = [
        ctypes.c_char_p, c_i32, ctypes.POINTER(c_i32), c_i32, ctypes.POINTER(c_vp),
    ]
    lib.fdit_qwen3_te_create.restype = c_i32
    lib.fdit_qwen3_te_get_info.argtypes = [c_vp, ctypes.POINTER(FditQwen3TeInfo)]
    lib.fdit_qwen3_te_get_info.restype = c_i32
    lib.fdit_qwen3_te_encode_ids.argtypes = [
        c_vp, ctypes.POINTER(c_i32), c_vp, c_i32, c_vp, c_i32, c_vp,
    ]
    lib.fdit_qwen3_te_encode_ids.restype = c_i32
    lib.fdit_qwen3_te_unload.argtypes = [c_vp]
    lib.fdit_qwen3_te_unload.restype = None
    lib.fdit_qwen3_te_destroy.argtypes = [c_vp]
    lib.fdit_qwen3_te_destroy.restype = None

    # Optional Wave FD-W10..W35 extension bindings (probed gracefully via getattr).
    c_cp, c_u32 = ctypes.c_char_p, ctypes.c_uint32
    if hasattr(lib, "fdit_seedvr2_upscale_default_params"):
        lib.fdit_seedvr2_upscale_default_params.argtypes = [ctypes.POINTER(FditSeedVr2UpscaleParams)]
        lib.fdit_seedvr2_upscale_default_params.restype = None
    if hasattr(lib, "fdit_seedvr2_upscale_rgb8"):
        lib.fdit_seedvr2_upscale_rgb8.argtypes = [
            c_cp, c_cp, c_vp, c_i32, c_i32,
            ctypes.POINTER(FditSeedVr2UpscaleParams), c_vp,
            ctypes.POINTER(FditSeedVr2UpscaleStats), c_vp,
        ]
        lib.fdit_seedvr2_upscale_rgb8.restype = c_i32
    if hasattr(lib, "fdit_qwen3vl_te_encode_multilayer_f32"):
        lib.fdit_qwen3vl_te_encode_multilayer_f32.argtypes = [
            c_vp, ctypes.POINTER(c_i32), c_i32, ctypes.POINTER(c_i32),
            c_i32, c_i32, c_vp, c_i32, c_vp,
        ]
        lib.fdit_qwen3vl_te_encode_multilayer_f32.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_default_config"):
        lib.fdit_ideogram46_default_config.argtypes = [ctypes.POINTER(FditIdeogram46Config)]
        lib.fdit_ideogram46_default_config.restype = None
    if hasattr(lib, "fdit_ideogram46_create"):
        lib.fdit_ideogram46_create.argtypes = [
            c_cp, ctypes.POINTER(FditIdeogram46Config), ctypes.POINTER(c_vp),
        ]
        lib.fdit_ideogram46_create.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_destroy"):
        lib.fdit_ideogram46_destroy.argtypes = [c_vp]
        lib.fdit_ideogram46_destroy.restype = None
    if hasattr(lib, "fdit_ideogram46_set_conditioning"):
        lib.fdit_ideogram46_set_conditioning.argtypes = [
            c_vp, c_vp, c_i32, c_vp, c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        lib.fdit_ideogram46_set_conditioning.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_set_conditioning_v2"):
        lib.fdit_ideogram46_set_conditioning_v2.argtypes = [
            c_vp, c_vp, c_i32, c_vp, c_i32, ctypes.POINTER(c_i32), c_i32, c_vp,
        ]
        lib.fdit_ideogram46_set_conditioning_v2.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_sample_f32"):
        lib.fdit_ideogram46_sample_f32.argtypes = [
            c_vp, c_vp, c_i32, c_i32, c_u32, c_vp, c_vp,
        ]
        lib.fdit_ideogram46_sample_f32.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_sample_ex_f32"):
        lib.fdit_ideogram46_sample_ex_f32.argtypes = [
            c_vp, c_vp, c_i32, c_i32, c_u32, c_i32, c_vp, c_vp,
        ]
        lib.fdit_ideogram46_sample_ex_f32.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_snapback_ex_rgb8"):
        lib.fdit_ideogram46_snapback_ex_rgb8.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_f32, c_f32, c_i32, c_vp,
        ]
        lib.fdit_ideogram46_snapback_ex_rgb8.restype = c_i32
    if hasattr(lib, "fdit_ideogram46_get_stats"):
        lib.fdit_ideogram46_get_stats.argtypes = [c_vp, ctypes.POINTER(FditIdeogram46Stats)]
        lib.fdit_ideogram46_get_stats.restype = c_i32
    if hasattr(lib, "fdit_ntss_relight_default_config"):
        lib.fdit_ntss_relight_default_config.argtypes = [ctypes.POINTER(FditNtssRelightConfig)]
        lib.fdit_ntss_relight_default_config.restype = None
    if hasattr(lib, "fdit_ntss_relight_workspace_bytes"):
        lib.fdit_ntss_relight_workspace_bytes.argtypes = [c_i32, c_i32]
        lib.fdit_ntss_relight_workspace_bytes.restype = c_sz
    if hasattr(lib, "fdit_ntss_relight_26mp_f32"):
        lib.fdit_ntss_relight_26mp_f32.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_sz, c_i32, c_i32,
            ctypes.POINTER(FditNtssRelightConfig), c_vp,
        ]
        lib.fdit_ntss_relight_26mp_f32.restype = c_i32
    _LIB = lib
    return lib


FDIT_ATTN_BF16_FA2 = 0
FDIT_ATTN_SAGE_INT8 = 1
FDIT_ATTN_SAGE_INT8_SOL = 2
FDIT_ATTN_SAGE_INT8_SPARGE = 3


class FditFlux3Stats(ctypes.Structure):
    _fields_ = [
        ("load_ms", ctypes.c_double),
        ("forward_ms", ctypes.c_double),
        ("preprocess_txt_ms", ctypes.c_double),
        ("weights_vram_bytes", ctypes.c_size_t),
        ("scratch_vram_bytes", ctypes.c_size_t),
        ("i8_layers", ctypes.c_int32),
        ("w4a8_layers", ctypes.c_int32),
        ("w6a8_layers", ctypes.c_int32),
        ("bf16_layers", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("depth_early", ctypes.c_int32),
        ("depth_single", ctypes.c_int32),
        ("flow_map", ctypes.c_int32),
        ("txt_in_dim", ctypes.c_int32),
        ("arch", ctypes.c_int32),
        ("nvfp4_layers", ctypes.c_int32),
    ]


class FditFlux2VaeStats(ctypes.Structure):
    _fields_ = [
        ("load_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("weights_vram_bytes", ctypes.c_size_t),
        ("scratch_vram_bytes", ctypes.c_size_t),
        ("tiles_x", ctypes.c_int32),
        ("tiles_y", ctypes.c_int32),
        ("tile_latent", ctypes.c_int32),
        ("overlap_latent", ctypes.c_int32),
        ("sync_groupnorm", ctypes.c_int32),
    ]


FDIT_TE_MODE_AUTO = 0
FDIT_TE_MODE_RESIDENT = 1
FDIT_TE_MODE_STREAM = 2

FDIT_TE_DTYPE_BF16 = 0
FDIT_TE_DTYPE_FP16 = 1
FDIT_TE_DTYPE_FP8 = 2
FDIT_TE_DTYPE_NVFP4 = 3
FDIT_TE_DTYPE_INT8 = 4
FDIT_TE_DTYPE_W4A8 = 5


class FditQwen3TeInfo(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("num_layers_total", ctypes.c_int32),
        ("num_layers_active", ctypes.c_int32),
        ("q_heads", ctypes.c_int32),
        ("kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("q_dim", ctypes.c_int32),
        ("kv_dim", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("has_qk_norm", ctypes.c_int32),
        ("num_extract", ctypes.c_int32),
        ("out_dim", ctypes.c_int32),
        ("active_mode", ctypes.c_int32),
        ("is_loaded", ctypes.c_int32),
        ("embed_dtype", ctypes.c_int32),
        ("embed_convrot", ctypes.c_int32),
        ("nvfp4_linears", ctypes.c_int32),
        ("fp8_linears", ctypes.c_int32),
        ("bf16_linears", ctypes.c_int32),
        ("fp16_linears", ctypes.c_int32),
        ("int8_linears", ctypes.c_int32),
        ("w4a8_linears", ctypes.c_int32),
        ("native_nvfp4_hw", ctypes.c_int32),
        ("rope_theta", ctypes.c_float),
        ("rms_norm_eps", ctypes.c_float),
        ("weights_vram_bytes", ctypes.c_size_t),
        ("scratch_vram_bytes", ctypes.c_size_t),
        ("pinned_host_bytes", ctypes.c_size_t),
        ("load_ms", ctypes.c_double),
        ("encode_ms", ctypes.c_double),
    ]


FDIT_IDO46_SAMPLER_AUTO = -1
FDIT_IDO46_SAMPLER_EULER = 0
FDIT_IDO46_SAMPLER_AB2 = 1


class FditSeedVr2UpscaleParams(ctypes.Structure):
    """Exact 64-byte ABI mirror of `FditSeedVr2UpscaleParams` (`cuda/include/fdit_seedvr2.h`)."""

    _fields_ = [
        ("target_width", ctypes.c_int32),
        ("target_height", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("noise_scale", ctypes.c_float),
        ("color_fix", ctypes.c_int32),
        ("lab_lum_weight", ctypes.c_float),
        ("residency_mode", ctypes.c_int32),
        ("hybrid_resident_blocks", ctypes.c_int32),
        ("attn_mode", ctypes.c_int32),
        ("vae_enc_tile_px", ctypes.c_int32),
        ("vae_enc_overlap_px", ctypes.c_int32),
        ("vae_dec_tile_lat", ctypes.c_int32),
        ("vae_dec_overlap_lat", ctypes.c_int32),
        ("mlp_chunk_tokens", ctypes.c_int32),
        ("attn_chunk_tokens", ctypes.c_int32),
    ]


class FditSeedVr2UpscaleStats(ctypes.Structure):
    """Exact 136-byte ABI mirror of `FditSeedVr2UpscaleStats` (`cuda/include/fdit_seedvr2.h`)."""

    _fields_ = [
        ("resize_pad_ms", ctypes.c_double),
        ("vae_enc_load_ms", ctypes.c_double),
        ("vae_enc_ms", ctypes.c_double),
        ("dit_load_ms", ctypes.c_double),
        ("dit_forward_ms", ctypes.c_double),
        ("vae_dec_load_ms", ctypes.c_double),
        ("vae_dec_ms", ctypes.c_double),
        ("color_fix_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("peak_vram_enc_bytes", ctypes.c_size_t),
        ("peak_vram_dit_bytes", ctypes.c_size_t),
        ("peak_vram_dec_bytes", ctypes.c_size_t),
        ("peak_vram_overall_bytes", ctypes.c_size_t),
        ("out_width", ctypes.c_int32),
        ("out_height", ctypes.c_int32),
        ("pad_width", ctypes.c_int32),
        ("pad_height", ctypes.c_int32),
        ("dit_arch", ctypes.c_int32),
        ("resident_blocks", ctypes.c_int32),
        ("streamed_blocks", ctypes.c_int32),
    ]


class FditIdeogram46Config(ctypes.Structure):
    """Exact 32-byte ABI mirror of `FditIdeogram46Config` (`cuda/include/fdit_ideogram46.h`)."""

    _fields_ = [
        ("steps", ctypes.c_int32),
        ("mu", ctypes.c_double),
        ("std", ctypes.c_double),
        ("alpha", ctypes.c_double),
    ]


class FditIdeogram46Stats(ctypes.Structure):
    """Exact 80-byte ABI mirror of `FditIdeogram46Stats` (`cuda/include/fdit_ideogram46.h`)."""

    _fields_ = [
        ("load_ms", ctypes.c_double),
        ("fwd_ms", ctypes.c_double),
        ("sample_ms", ctypes.c_double),
        ("cond_ms", ctypes.c_double),
        ("weights_vram_bytes", ctypes.c_size_t),
        ("scratch_vram_bytes", ctypes.c_size_t),
        ("num_layers", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("emb_dim", ctypes.c_int32),
        ("int8_linears", ctypes.c_int32),
        ("bf16_linears", ctypes.c_int32),
        ("quantized", ctypes.c_int32),
        ("is_loaded", ctypes.c_int32),
    ]


class FditNtssRelightConfig(ctypes.Structure):
    """Exact 48-byte ABI mirror of `FditNtssRelightConfig` (`cuda/include/fdit_ntss_relight.h`)."""

    _fields_ = [
        ("pore_radius_px", ctypes.c_int32),
        ("irrad_radius_px", ctypes.c_int32),
        ("irrad_eps", ctypes.c_float),
        ("ratio_min", ctypes.c_float),
        ("ratio_max", ctypes.c_float),
        ("dark_veil_veto", ctypes.c_float),
        ("rim_boost", ctypes.c_float),
        ("sss_strength", ctypes.c_float),
        ("hf_min_gain", ctypes.c_float),
        ("hf_max_gain", ctypes.c_float),
        ("input_is_linear", ctypes.c_int32),
        ("output_is_linear", ctypes.c_int32),
    ]


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with cudaError_t={rc}")


def adaln_convrot_quant_i8(
    x: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triple-fused AdaLN -> Regular FWHT-256 -> Rowwise INT8 on active PyTorch CUDA stream."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert mod_scale.is_cuda and mod_scale.dtype == torch.bfloat16 and mod_scale.is_contiguous()
    assert mod_shift.is_cuda and mod_shift.dtype == torch.bfloat16 and mod_shift.is_contiguous()
    orig_shape = x.shape
    k = orig_shape[-1]
    m = x.numel() // k
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    sc = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = load_lib().fdit_adaln_convrot_quant_i8_bf16(
        x.data_ptr(), mod_scale.data_ptr(), mod_shift.data_ptr(),
        q.data_ptr(), sc.data_ptr(), m, k, float(eps), stream,
    )
    _check(rc, "fdit_adaln_convrot_quant_i8_bf16")
    return q.view(orig_shape), sc.view(*orig_shape[:-1], 1)


def swiglu_convrot_quant_i8(x_gate_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triple-fused SwiGLU ([gate|up] -> silu(gate)*up) -> Regular FWHT-256 -> Rowwise INT8."""
    assert x_gate_up.is_cuda and x_gate_up.dtype == torch.bfloat16 and x_gate_up.is_contiguous()
    orig_shape = x_gate_up.shape
    k2 = orig_shape[-1]
    assert k2 % 512 == 0
    k = k2 // 2
    m = x_gate_up.numel() // k2
    q = torch.empty((m, k), device=x_gate_up.device, dtype=torch.int8)
    sc = torch.empty((m, 1), device=x_gate_up.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(x_gate_up.device).cuda_stream
    rc = load_lib().fdit_swiglu_convrot_quant_i8_bf16(
        x_gate_up.data_ptr(), q.data_ptr(), sc.data_ptr(), m, k, stream,
    )
    _check(rc, "fdit_swiglu_convrot_quant_i8_bf16")
    return q.view(*orig_shape[:-1], k), sc.view(*orig_shape[:-1], 1)


def sage_attn_qkv_bf16(
    qkv: torch.Tensor,
    num_heads: int,
    enable_sol: bool = False,
    sol_tau: float = -0.50,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Native C++/CUDA INT8 SageAttention FlashAttention-2 (sm_86 + sm_120)."""
    assert qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.ndim == 2
    n_tok = int(qkv.shape[0])
    h_dim = int(num_heads) * 128
    assert qkv.shape[1] == 3 * h_dim
    lib = load_lib()
    need = int(lib.fdit_sage_attn_workspace_bytes(n_tok, int(num_heads), int(bool(enable_sol))))
    if workspace is None or workspace.numel() < need:
        workspace = torch.empty((need,), device=qkv.device, dtype=torch.uint8)
    out = torch.empty((n_tok, h_dim), device=qkv.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(qkv.device).cuda_stream
    rc = lib.fdit_sage_attn_qkv_bf16(
        qkv.data_ptr(), out.data_ptr(), workspace.data_ptr(), int(workspace.numel()),
        n_tok, int(num_heads), int(bool(enable_sol)), float(sol_tau), stream,
    )
    _check(rc, "fdit_sage_attn_qkv_bf16")
    return out


class FditFlux3Runner:
    """RAII wrapper around opaque C++ FditFlux3Engine (INT8 / W6A8 / W4A8, zero VRAM leak)."""

    def __init__(self, safetensors_path: str, lib_path: Optional[str] = None) -> None:
        self._lib = load_lib(lib_path)
        self._handle = ctypes.c_void_p()
        rc = self._lib.fdit_flux3_create(
            os.fsencode(str(safetensors_path)), ctypes.byref(self._handle)
        )
        if rc != 0:
            self._handle = ctypes.c_void_p()
            raise RuntimeError(f"fdit_flux3_create({safetensors_path}) failed with rc={rc}")
        self._cached_txt_len = 0

    def __enter__(self) -> "FditFlux3Runner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h and h.value:
            self._lib.fdit_flux3_destroy(h)
            self._handle = ctypes.c_void_p()

    def set_attn_mode(
        self, mode: int = FDIT_ATTN_SAGE_INT8, sol_tau: float = -0.50, keep_boundary: bool = True
    ) -> None:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux3_set_attn_mode(
            self._handle, int(mode), float(sol_tau), 1 if keep_boundary else 0
        )

    def set_sparge_sim(self, k_sim_thr: float = 0.55) -> None:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux3_set_sparge_sim(self._handle, float(k_sim_thr))

    def set_fbc(self, rel_l1_thr: float = 0.0, max_consecutive_skips: int = 1) -> None:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux3_set_fbc(self._handle, float(rel_l1_thr), int(max_consecutive_skips))

    def reset_fbc(self) -> None:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux3_reset_fbc(self._handle)

    @property
    def fbc_skips(self) -> int:
        if not self._handle.value:
            return 0
        return int(self._lib.fdit_flux3_get_fbc_skips(self._handle))

    @property
    def fbc_last_l1(self) -> float:
        if not self._handle.value:
            return -1.0
        return float(self._lib.fdit_flux3_get_fbc_last_l1(self._handle))

    def stats(self) -> FditFlux3Stats:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        st = FditFlux3Stats()
        rc = self._lib.fdit_flux3_get_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"fdit_flux3_get_stats failed rc={rc}")
        return st

    def forward(
        self,
        x_bf16: torch.Tensor,
        timestep: float,
        txt_bf16: Optional[torch.Tensor] = None,
        next_sigma: float = 0.0,
        reuse_txt: bool = True,
    ) -> torch.Tensor:
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        assert x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()
        assert x_bf16.ndim == 4 and x_bf16.shape[0] == 1 and x_bf16.shape[1] == 128
        lat_h, lat_w = int(x_bf16.shape[2]), int(x_bf16.shape[3])
        if txt_bf16 is not None:
            assert txt_bf16.is_cuda and txt_bf16.dtype == torch.bfloat16 and txt_bf16.is_contiguous()
            txt_len = int(txt_bf16.shape[-2])
            self._cached_txt_len = txt_len
            txt_ptr = txt_bf16.data_ptr()
        else:
            if not reuse_txt or self._cached_txt_len <= 0:
                raise ValueError("txt_bf16 is required on first call or when reuse_txt=False")
            txt_len = self._cached_txt_len
            txt_ptr = None
        out = torch.empty_like(x_bf16)
        stream = torch.cuda.current_stream(x_bf16.device).cuda_stream
        rc = self._lib.fdit_flux3_forward(
            self._handle, x_bf16.data_ptr(), lat_h, lat_w,
            float(timestep), float(next_sigma),
            txt_ptr, txt_len, 1 if reuse_txt else 0,
            out.data_ptr(), stream,
        )
        if rc != 0:
            raise RuntimeError(f"fdit_flux3_forward failed with rc={rc}")
        return out

    def set_ref_latents(
        self,
        refs_bf16: list,
        ref_index_scale: float = 10.0,
    ) -> None:
        """Prefill & cache FLUX.2 causal multi-reference [K, V] states (matches BFL flux2)."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        n = len(refs_bf16)
        if n == 0:
            self._lib.fdit_flux2_clear_ref_kv(self._handle)
            return
        ptrs = (ctypes.c_void_p * n)()
        hs = (ctypes.c_int32 * n)()
        ws = (ctypes.c_int32 * n)()
        is_dev = bool(refs_bf16[0].is_cuda)
        kept = []
        for i, r in enumerate(refs_bf16):
            assert r.ndim == 4 and r.shape[0] == 1 and r.shape[1] == 128
            assert bool(r.is_cuda) == is_dev, "All ref latents must share host/cuda residency"
            rc_t = r.to(torch.bfloat16).contiguous()
            kept.append(rc_t)
            ptrs[i] = rc_t.data_ptr()
            hs[i] = int(rc_t.shape[2])
            ws[i] = int(rc_t.shape[3])
        stream = torch.cuda.current_stream(kept[0].device).cuda_stream if is_dev else 0
        rc = self._lib.fdit_flux2_set_ref_latents(
            self._handle, ptrs, hs, ws, n, 1 if is_dev else 0, float(ref_index_scale), stream
        )
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_set_ref_latents failed with rc={rc}")

    def clear_ref_kv(self) -> None:
        """Release cached FLUX.2 reference KV buffers."""
        if self._handle.value:
            self._lib.fdit_flux2_clear_ref_kv(self._handle)

    def set_dype(
        self,
        enable: bool,
        base_lat_h: int = 0,
        base_lat_w: int = 0,
        strength: float = 1.0,
        exponent: float = 2.0,
        reset_t: float = 0.35,
    ) -> None:
        """Configure Dynamic Position Extrapolation (0 base selects 160 on FLUX.3, 64 on FLUX.2)."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux3_set_dype(
            self._handle,
            1 if enable else 0,
            int(base_lat_h),
            int(base_lat_w),
            float(strength),
            float(exponent),
            float(reset_t),
        )

    def set_ref_untwist(self, beta: float, high_freq_frac: float = 1.0) -> None:
        """Set causal reference KV RoPE untwist factor in [0, 1]."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        self._lib.fdit_flux2_set_ref_untwist(self._handle, float(beta), float(high_freq_frac))

    def save_ref_kv(self, out_path: str) -> None:
        """Serialize cached FLUX.2 reference KV bank to `.fditkv`."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        rc = self._lib.fdit_flux2_save_ref_kv(self._handle, os.fsencode(str(out_path)))
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_save_ref_kv({out_path}) failed with rc={rc}")

    def load_ref_kv(self, in_path: str, stream: Any = 0) -> None:
        """Load precomputed `.fditkv` reference KV bank onto device."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        rc = self._lib.fdit_flux2_load_ref_kv(self._handle, os.fsencode(str(in_path)), stream)
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_load_ref_kv({in_path}) failed with rc={rc}")

    def set_nag(
        self,
        neg_txt_bf16: Any,
        nag_scale: float = 5.0,
        nag_tau: float = 2.5,
        nag_alpha: float = 0.20,
        pos_active_len: int = 0,
    ) -> None:
        """Enable 1-pass Normalized Attention Guidance (NAG) on FLUX.2."""
        if not self._handle.value:
            raise RuntimeError("FditFlux3Runner is closed")
        t = neg_txt_bf16.to(dtype=torch.bfloat16).contiguous()
        seq_len = int(t.shape[-2])
        is_dev = 1 if t.is_cuda else 0
        stream = torch.cuda.current_stream(t.device).cuda_stream if t.is_cuda else 0
        rc = self._lib.fdit_flux2_set_nag(
            self._handle,
            t.data_ptr(),
            seq_len,
            is_dev,
            float(nag_scale),
            float(nag_tau),
            float(nag_alpha),
            int(pos_active_len),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_set_nag failed with rc={rc}")

    def clear_nag(self) -> None:
        """Clear bound FLUX.2 NAG negative conditioning."""
        if self._handle.value:
            self._lib.fdit_flux2_clear_nag(self._handle)


class FditFlux2VaeRunner:
    """RAII wrapper around standalone zero-cuDNN C++/CUDA Hann Tiled BF16 FLUX.2/FLUX.3 VAE decoder."""

    def __init__(self, safetensors_path: str, lib_path: Optional[str] = None) -> None:
        self._lib = load_lib(lib_path)
        self._handle = ctypes.c_void_p()
        rc = self._lib.fdit_flux2_vae_create(
            os.fsencode(str(safetensors_path)), ctypes.byref(self._handle)
        )
        if rc != 0:
            self._handle = ctypes.c_void_p()
            raise RuntimeError(f"fdit_flux2_vae_create({safetensors_path}) failed with rc={rc}")

    def __enter__(self) -> "FditFlux2VaeRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h and h.value:
            self._lib.fdit_flux2_vae_destroy(h)
            self._handle = ctypes.c_void_p()

    def stats(self) -> FditFlux2VaeStats:
        if not self._handle.value:
            raise RuntimeError("FditFlux2VaeRunner is closed")
        st = FditFlux2VaeStats()
        rc = self._lib.fdit_flux2_vae_get_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_vae_get_stats failed rc={rc}")
        return st

    def decode_rgb8(
        self,
        latent: torch.Tensor,
        tile_latent: int = 64,
        overlap_latent: int = 12,
        sync_groupnorm: bool = True,
        gn_blend_alpha: float = 1.0,
    ):
        """Decode [1, 128, H, W] (CPU or CUDA) latent -> uint8 numpy [H*16, W*16, 3]."""
        import numpy as np

        if not self._handle.value:
            raise RuntimeError("FditFlux2VaeRunner is closed")
        assert latent.ndim == 4 and latent.shape[0] == 1 and latent.shape[1] == 128
        z = latent.to(dtype=torch.bfloat16).contiguous()
        lat_h, lat_w = int(z.shape[2]), int(z.shape[3])
        is_dev = 1 if z.is_cuda else 0
        out = np.empty((lat_h * 16, lat_w * 16, 3), dtype=np.uint8)
        stream = torch.cuda.current_stream(z.device).cuda_stream if z.is_cuda else 0
        rc = self._lib.fdit_flux2_vae_decode_hann_rgb8(
            self._handle, z.data_ptr(), is_dev, lat_h, lat_w,
            int(tile_latent), int(overlap_latent),
            1 if sync_groupnorm else 0, float(gn_blend_alpha),
            out.ctypes.data, stream,
        )
        if rc != 0:
            raise RuntimeError(f"fdit_flux2_vae_decode_hann_rgb8 failed with rc={rc}")
        return out


class FditQwen3TeRunner:
    """RAII wrapper around native zero-Python C++/CUDA Qwen3 / Llama Text Encoder."""

    def __init__(
        self,
        safetensors_path: str,
        mode: int = FDIT_TE_MODE_AUTO,
        extract_layers: Optional[Tuple[int, ...]] = None,
        lib_path: Optional[str] = None,
    ) -> None:
        self._lib = load_lib(lib_path)
        self._handle = ctypes.c_void_p()
        if extract_layers is not None and len(extract_layers) > 0:
            arr = (ctypes.c_int32 * len(extract_layers))(*[int(x) for x in extract_layers])
            n_ext = len(extract_layers)
        else:
            arr = None
            n_ext = 0
        rc = self._lib.fdit_qwen3_te_create(
            os.fsencode(str(safetensors_path)),
            int(mode),
            arr,
            int(n_ext),
            ctypes.byref(self._handle),
        )
        if rc != 0:
            self._handle = ctypes.c_void_p()
            raise RuntimeError(f"fdit_qwen3_te_create({safetensors_path}) failed with rc={rc}")

    def __enter__(self) -> "FditQwen3TeRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def unload(self) -> None:
        h = getattr(self, "_handle", None)
        if h and h.value:
            self._lib.fdit_qwen3_te_unload(h)

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h and h.value:
            self._lib.fdit_qwen3_te_destroy(h)
            self._handle = ctypes.c_void_p()

    def info(self) -> FditQwen3TeInfo:
        if not self._handle.value:
            raise RuntimeError("FditQwen3TeRunner is closed")
        st = FditQwen3TeInfo()
        rc = self._lib.fdit_qwen3_te_get_info(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"fdit_qwen3_te_get_info failed rc={rc}")
        return st

    def encode_ids(
        self,
        token_ids,
        attn_mask=None,
        out_device: str = "cuda",
    ) -> torch.Tensor:
        """Encode 1D int32 token_ids -> BF16 tensor [1, seq_len, num_extract * hidden_size]."""
        import numpy as np

        if not self._handle.value:
            raise RuntimeError("FditQwen3TeRunner is closed")
        ids_np = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        seq_len = int(ids_np.shape[0])
        mask_ptr = 0
        mask_np = None
        if attn_mask is not None:
            mask_np = np.ascontiguousarray(attn_mask, dtype=np.uint8).reshape(-1)
            if int(mask_np.shape[0]) != seq_len:
                raise ValueError(f"attn_mask length {mask_np.shape[0]} != seq_len {seq_len}")
            mask_ptr = int(mask_np.ctypes.data)
        st = self.info()
        dev = torch.device(out_device)
        out = torch.empty((1, seq_len, int(st.out_dim)), device=dev, dtype=torch.bfloat16)
        is_dev = 1 if out.is_cuda else 0
        stream = torch.cuda.current_stream(out.device).cuda_stream if out.is_cuda else 0
        ids_ptr = ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc = self._lib.fdit_qwen3_te_encode_ids(
            self._handle, ids_ptr, mask_ptr, seq_len, out.data_ptr(), is_dev, stream,
        )
        if rc != 0:
            raise RuntimeError(f"fdit_qwen3_te_encode_ids failed with rc={rc}")
        return out
