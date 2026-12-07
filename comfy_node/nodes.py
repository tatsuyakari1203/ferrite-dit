"""Opt-in ComfyUI Custom Nodes for FLUX.2 / FLUX.3 Local Silicon Optimization.

Copy or symlink `ferrite-dit/comfy_node` into `<ComfyUI>/custom_nodes/ferrite_dit` (Windows or Linux).
Nodes:
  1. FerriteDiTLoraFoldConvRot       — Single-rotation Hadamard FWHT-256 LoRA fold / exact bypass.
  2. FerriteDiTVAEDecodeHannTiled    — GroupNorm-synced 2D-Hann tiled BF16 VAE (C++ zero-cuDNN or PyTorch).
  3. FerriteDiTVAEDecodeCpp          — Direct standalone zero-cuDNN C++/CUDA Hann Tiled BF16 VAE node.
  4. FerriteDiTFlux3SampleStandalone — Standalone C++/CUDA FLUX.2/3 Euler sampler (INT8/W6/W4/NVFP4,
                                       1-pass NVFP4, CudaGraph, async pinned-ring block streaming,
                                       progressive Sol/SpargeAttn, First-Block Cache, TaylorSeer).
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
from pathlib import Path
from typing import Dict, Optional

import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_ENV_LOCK = threading.Lock()


@contextlib.contextmanager
def _scoped_env(overrides: Dict[str, Optional[str]]):
    """Thread-safe temporary environment variable overrides (restored cleanly on exit)."""
    with _ENV_LOCK:
        prev = {k: os.environ.get(k) for k in overrides}
        try:
            for k, v in overrides.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            yield
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class FerriteDiTLoraFoldConvRot:
    """Fold FLUX.2/FLUX.3 LoRA in single-rotation Regular Hadamard space (or exact rank-r bypass)."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.01}),
                "mode": (["hadamard_sr_single_rot", "bypass_exact_bf16"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Ferrite-DiT"

    def apply(self, model, lora_name: str, strength_model: float, mode: str):
        import folder_paths
        from src.fold_lora_convrot import fold_loras_inplace_comfy_model
        from src.lora_bypass_int8 import attach_scoped_lora_bypass_comfy

        if abs(float(strength_model)) < 1e-6:
            return (model,)
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        m = model.clone()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if mode == "hadamard_sr_single_rot":
            fold_loras_inplace_comfy_model(m, [(lora_path, float(strength_model))], device=dev, rounding="stochastic")
        else:
            attach_scoped_lora_bypass_comfy(m, [(lora_path, float(strength_model))], device=dev)
        return (m,)


def _ensure_cpp_vae_vram_headroom(tile_latent: int) -> None:
    """Release PyTorch allocator slack (and minimal ComfyUI blocks only if needed) before cudaMalloc."""
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    # C++ Hann VAE physical footprint: ~594 MiB @ tile<=48, ~920 MiB @ tile<=64, ~1.4 GiB @ tile>64
    need_mib = 768 if tile_latent <= 48 else (1152 if tile_latent <= 64 else 1664)
    need_bytes = need_mib * 1024 * 1024
    try:
        free_phys, _ = torch.cuda.mem_get_info()
        if free_phys < need_bytes:
            try:
                import comfy.model_management as mm

                mm.free_memory(need_bytes, torch.device("cuda"))
                mm.soft_empty_cache()
            except Exception:
                pass
            torch.cuda.empty_cache()
    except Exception:
        pass


def _decode_vae_cpp_path(
    lat: torch.Tensor, vae_path: str, tile_latent: int, overlap_latent: int,
    sync_groupnorm: bool, gn_blend_alpha: float = 1.0,
) -> torch.Tensor:
    from src.fdit_cuda_ext import FditFlux2VaeRunner

    if lat.ndim != 4 or lat.shape[0] != 1 or lat.shape[1] != 128:
        raise ValueError(f"Expected latent [1, 128, H, W], got {tuple(lat.shape)}")
    lat_cpu = lat.detach().cpu().contiguous()
    _ensure_cpp_vae_vram_headroom(int(tile_latent))
    with FditFlux2VaeRunner(vae_path) as cv:
        arr = cv.decode_rgb8(
            lat_cpu,
            tile_latent=int(tile_latent),
            overlap_latent=int(overlap_latent),
            sync_groupnorm=bool(sync_groupnorm),
            gn_blend_alpha=float(gn_blend_alpha),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)


class FerriteDiTVAEDecodeHannTiled:
    """Global-GroupNorm-synced 2D-Hann tiled BF16 FLUX.2/3 VAE decode (<590-932 MiB VRAM up to 4K!)."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {
            "required": {
                "samples": ("LATENT",),
                "vae_name": (folder_paths.get_filename_list("vae"),),
                "tile_latent": ("INT", {"default": 48, "min": 16, "max": 128, "step": 8}),
                "overlap_latent": ("INT", {"default": 12, "min": 0, "max": 32, "step": 2}),
                "sync_groupnorm": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "backend": (["cpp_zero_cudnn", "pytorch_bf16"],),
                "gn_blend_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "Ferrite-DiT"

    def decode(
        self,
        samples,
        vae_name: str,
        tile_latent: int,
        overlap_latent: int,
        sync_groupnorm: bool,
        backend: str = "cpp_zero_cudnn",
        gn_blend_alpha: float = 1.0,
    ):
        import folder_paths

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        lat = samples["samples"]
        if backend == "cpp_zero_cudnn" and torch.cuda.is_available():
            return (_decode_vae_cpp_path(lat, vae_path, tile_latent, overlap_latent, sync_groupnorm, gn_blend_alpha),)

        from src.tiled_vae_flux2 import decode_flux2_vae_hann_tiled
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        arr, _ = decode_flux2_vae_hann_tiled(
            lat,
            vae_path,
            tile_size=int(tile_latent),
            overlap=int(overlap_latent),
            sync_groupnorm=bool(sync_groupnorm),
            gn_blend_alpha=float(gn_blend_alpha),
            device=dev,
        )
        t = torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
        return (t,)


class FerriteDiTVAEDecodeCpp:
    """Dedicated standalone zero-cuDNN C++/CUDA Hann Tiled BF16 VAE Decoder (590 MiB @ 4K tile=48!)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae_path": ("STRING", {"default": ""}),
                "tile_latent": ("INT", {"default": 48, "min": 16, "max": 128, "step": 8}),
                "overlap_latent": ("INT", {"default": 10, "min": 0, "max": 32, "step": 2}),
                "sync_groupnorm": ("BOOLEAN", {"default": True}),
                "gn_blend_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "Ferrite-DiT"

    def decode(
        self,
        samples,
        vae_path: str,
        tile_latent: int,
        overlap_latent: int,
        sync_groupnorm: bool,
        gn_blend_alpha: float = 1.0,
    ):
        return (_decode_vae_cpp_path(samples["samples"], vae_path, tile_latent, overlap_latent, sync_groupnorm, gn_blend_alpha),)


class FerriteDiTFlux3SampleStandalone:
    """Opt-in zero-Python-overhead FLUX.2/FLUX.3 Euler sampler backed directly by libferrite_dit.so/.dll.

    Auto-detects FLUX.3 and FLUX.2 (Klein 4B/9B/Dev) in INT8 ConvRot, W6A8, W4A8, or native sm_120
    NVFP4 checkpoints with explicit RAII teardown (0 VRAM leak).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "safetensors_path": ("STRING", {"default": ""}),
                "latent_in": ("LATENT",),
                "conditioning": ("CONDITIONING",),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
                "attn_mode": ([
                    "sage_int8",
                    "progressive_sol_hq",
                    "progressive_sol_ramp",
                    "progressive_sparge",
                    "sage_int8_sparge",
                    "sage_int8_sol",
                    "bf16_fa2",
                ],),
                "sol_tau": ("FLOAT", {"default": -0.50, "min": -2.0, "max": 2.0, "step": 0.05}),
                "keep_boundary": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "sparge_k_sim": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "nvfp4_1pass": ("BOOLEAN", {"default": False}),
                "cuda_graph": ("BOOLEAN", {"default": False}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "stream_mode": (["off", "single_blocks (s=1)", "all_blocks (s=2)"],),
                "resident_blocks": ("INT", {"default": -1, "min": -1, "max": 32}),
                "fbc_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.50, "step": 0.01}),
                "fbc_max_skips": ("INT", {"default": 1, "min": 1, "max": 4}),
                "taylor_interval": ("INT", {"default": 1, "min": 1, "max": 4}),
                "sigma_schedule": (["auto", "flux3_shift", "flux2_shift", "linear"],),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "Ferrite-DiT"

    def sample(
        self,
        safetensors_path: str,
        latent_in: dict,
        conditioning,
        steps: int,
        attn_mode: str,
        sol_tau: float,
        keep_boundary: bool,
        sparge_k_sim: float = 0.55,
        nvfp4_1pass: bool = False,
        cuda_graph: bool = False,
        low_vram: bool = False,
        stream_mode: str = "off",
        resident_blocks: int = -1,
        fbc_threshold: float = 0.0,
        fbc_max_skips: int = 1,
        taylor_interval: int = 1,
        sigma_schedule: str = "auto",
    ):
        from src.fdit_cuda_ext import (
            FDIT_ATTN_BF16_FA2,
            FDIT_ATTN_SAGE_INT8,
            FDIT_ATTN_SAGE_INT8_SOL,
            FDIT_ATTN_SAGE_INT8_SPARGE,
            FditFlux3Runner,
        )

        mode_map = {
            "bf16_fa2": FDIT_ATTN_BF16_FA2,
            "sage_int8": FDIT_ATTN_SAGE_INT8,
            "sage_int8_sol": FDIT_ATTN_SAGE_INT8_SOL,
            "sage_int8_sparge": FDIT_ATTN_SAGE_INT8_SPARGE,
        }
        stream_val = "0"
        if stream_mode.startswith("single"):
            stream_val = "1"
        elif stream_mode.startswith("all"):
            stream_val = "2"

        env_cfg: Dict[str, Optional[str]] = {
            "FDIT_NVFP4_1PASS": "1" if nvfp4_1pass else "0",
            "FDIT_CUDA_GRAPH": "1" if cuda_graph else "0",
            "FDIT_LOW_VRAM": "1" if low_vram else "0",
            "FDIT_STREAM_BLOCKS": stream_val,
            "FDIT_RESIDENT_BLOCKS": str(int(resident_blocks)) if int(resident_blocks) >= 0 else None,
        }

        x0 = latent_in["samples"]
        if x0.ndim != 4 or x0.shape[0] != 1 or x0.shape[1] != 128:
            raise ValueError(f"Expected latent [1, 128, H, W], got {tuple(x0.shape)}")
        txt_t = conditioning[0][0] if isinstance(conditioning, (list, tuple)) else conditioning
        if txt_t.ndim == 2:
            txt_t = txt_t.unsqueeze(0)

        x_dev = x0.to(device="cuda", dtype=torch.bfloat16).contiguous()
        txt_dev = txt_t.to(device="cuda", dtype=torch.bfloat16).contiguous()
        out_cpu: torch.Tensor
        v_prev = v_prev2 = None
        s_prev = s_prev2 = 0.0
        t_int = max(1, int(taylor_interval))
        try:
            with _scoped_env(env_cfg), FditFlux3Runner(safetensors_path) as eng:
                eng.set_sparge_sim(float(sparge_k_sim))
                x_f32 = x_dev.float()
                n_steps = int(steps)
                st = eng.stats()
                sched = sigma_schedule
                if sched == "auto":
                    if st.flow_map != 0:
                        sched = "flux3_shift"
                    elif st.arch == 2:
                        sched = "flux2_shift"
                    else:
                        sched = "flux3_shift"
                if sched == "flux3_shift":
                    mu = 1.93586  # ComfyUI supported_models.Flux3: mu = ln(6.93)
                elif sched == "flux2_shift":
                    seq = float(x0.shape[2] * x0.shape[3])
                    m200 = 0.00016927 * seq + 0.45666666
                    m10 = 8.73809524e-05 * seq + 1.89833333
                    mu = m200 if seq > 4300.0 else (((m200 - m10) / 190.0) * n_steps + (m200 - 200.0 * ((m200 - m10) / 190.0)))
                else:
                    mu = 0.0
                if mu > 0.0:
                    emu = math.exp(mu)
                    sigmas = [
                        1.0 if i == 0 else (0.0 if i == n_steps else emu / (emu + (1.0 / (1.0 - i / n_steps) - 1.0)))
                        for i in range(n_steps + 1)
                    ]
                else:
                    sigmas = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32).tolist()
                for i in range(n_steps):
                    sig = float(sigmas[i])
                    nxt = float(sigmas[i + 1])
                    # Optional 1st-order TaylorSeer velocity extrapolation (best for >= 12-28 steps; never first 2 or last!)
                    if (t_int > 1 and n_steps >= 8 and i >= 2 and i < n_steps - 1 and
                            ((i - 2) % t_int != 0) and v_prev is not None and v_prev2 is not None):
                        ds = s_prev - s_prev2
                        if abs(ds) > 1e-8:
                            slope = (sig - s_prev) / ds
                            v_hat = v_prev + slope * (v_prev - v_prev2)
                            x_f32.add_(v_hat, alpha=(nxt - sig))
                            continue

                    if attn_mode == "progressive_sol_hq":
                        m_i = FDIT_ATTN_SAGE_INT8 if i == 0 else FDIT_ATTN_SAGE_INT8_SOL
                        t_i = -0.50
                    elif attn_mode in ("progressive_sol_ramp", "progressive_sparge"):
                        if i == 0:
                            m_i, t_i = FDIT_ATTN_SAGE_INT8, 0.0
                        else:
                            frac = float(i - 1) / float(max(n_steps - 2, 1))
                            m_i = FDIT_ATTN_SAGE_INT8_SPARGE if attn_mode == "progressive_sparge" else FDIT_ATTN_SAGE_INT8_SOL
                            t_i = -0.50 + 1.00 * frac
                    else:
                        m_i, t_i = mode_map[attn_mode], float(sol_tau)
                    eng.set_attn_mode(m_i, float(t_i), bool(keep_boundary))
                    if fbc_threshold > 0.0:
                        eng.set_fbc(0.0 if i == n_steps - 1 else float(fbc_threshold), int(fbc_max_skips))
                    vel = eng.forward(
                        x_f32.to(torch.bfloat16).contiguous(),
                        sig,
                        txt_dev if i == 0 else None,
                        next_sigma=nxt,
                        reuse_txt=(i > 0),
                    )
                    vf = vel.float()
                    x_f32.add_(vf, alpha=(nxt - sig))
                    if t_int > 1:
                        v_prev2, s_prev2 = v_prev, s_prev
                        v_prev, s_prev = vf, sig
                    else:
                        del vf
                    del vel
                out_cpu = x_f32.to(dtype=x0.dtype, device="cpu").contiguous()
                del x_f32
        finally:
            v_prev = v_prev2 = None
            del x_dev, txt_dev
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return ({"samples": out_cpu},)


NODE_CLASS_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": FerriteDiTLoraFoldConvRot,
    "FerriteDiTVAEDecodeHannTiled": FerriteDiTVAEDecodeHannTiled,
    "FerriteDiTVAEDecodeCpp": FerriteDiTVAEDecodeCpp,
    "FerriteDiTFlux3SampleStandalone": FerriteDiTFlux3SampleStandalone,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": "Ferrite-DiT: Hadamard ConvRot LoRA Fold",
    "FerriteDiTVAEDecodeHannTiled": "Ferrite-DiT: GroupNorm-Synced Hann Tiled VAE Decode",
    "FerriteDiTVAEDecodeCpp": "Ferrite-DiT: C++ Zero-cuDNN Hann Tiled VAE Decode",
    "FerriteDiTFlux3SampleStandalone": "Ferrite-DiT: Standalone C++/CUDA FLUX.2/3 Sampler",
}
