"""Opt-in ComfyUI Custom Nodes for FLUX.2 / FLUX.3 Local Silicon Optimization.

Copy `ferrite-dit/comfy_node` into `<ComfyUI>/custom_nodes/ferrite_dit` (Windows or Linux).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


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
        from src.lora_bypass_int8 import attach_exact_lora_bypass_comfy

        if strength_model == 0.0:
            return (model,)
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        m = model.clone()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if mode == "hadamard_sr_single_rot":
            fold_loras_inplace_comfy_model(m, [(lora_path, float(strength_model))], device=dev, rounding="stochastic")
        else:
            attach_exact_lora_bypass_comfy(m, [(lora_path, float(strength_model))], device=dev)
        return (m,)


class FerriteDiTVAEDecodeHannTiled:
    """Global-GroupNorm-synced 2D-Hann tiled BF16 FLUX.2/3 VAE decode (<850 MiB VRAM up to 4K)."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {
            "required": {
                "samples": ("LATENT",),
                "vae_name": (folder_paths.get_filename_list("vae"),),
                "tile_latent": ("INT", {"default": 48, "min": 24, "max": 128, "step": 8}),
                "overlap_latent": ("INT", {"default": 12, "min": 4, "max": 32, "step": 4}),
                "sync_groupnorm": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "Ferrite-DiT"

    def decode(self, samples, vae_name: str, tile_latent: int, overlap_latent: int, sync_groupnorm: bool):
        import folder_paths
        from src.tiled_vae_flux2 import decode_flux2_vae_hann_tiled

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        lat = samples["samples"]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        arr, _ = decode_flux2_vae_hann_tiled(
            lat,
            vae_path,
            tile_size=int(tile_latent),
            overlap=int(overlap_latent),
            sync_groupnorm=bool(sync_groupnorm),
            gn_blend_alpha=1.0,
            device=dev,
        )
        t = torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
        return (t,)


class FerriteDiTFlux3SampleStandalone:
    """Opt-in zero-Python-overhead FLUX.2/FLUX.3 Euler sampler backed directly by libferrite_dit.so/.dll.

    Auto-detects FLUX.3 and FLUX.2 (Klein 4B/9B/Dev) in native INT8 ConvRot, mixed W6A8, or mixed W4A8
    checkpoints with built-in SageAttention INT8 (or hybrid-boundary Sol-Attn) and explicit RAII
    GPU teardown (0 VRAM leak).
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
        x0 = latent_in["samples"]
        if x0.ndim != 4 or x0.shape[0] != 1 or x0.shape[1] != 128:
            raise ValueError(f"Expected latent [1, 128, H, W], got {tuple(x0.shape)}")
        txt_t = conditioning[0][0] if isinstance(conditioning, (list, tuple)) else conditioning
        if txt_t.ndim == 2:
            txt_t = txt_t.unsqueeze(0)

        x_dev = x0.to(device="cuda", dtype=torch.bfloat16).contiguous()
        txt_dev = txt_t.to(device="cuda", dtype=torch.bfloat16).contiguous()
        sigmas = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32).tolist()
        out_cpu: torch.Tensor
        try:
            with FditFlux3Runner(safetensors_path) as eng:
                eng.set_sparge_sim(float(sparge_k_sim))
                x_f32 = x_dev.float()
                n_steps = int(steps)
                for i in range(n_steps):
                    if attn_mode == "progressive_sol_hq":
                        # Step 0 dense (locks global layout: +9.9 dB PSNR!), remaining steps sol -0.50
                        m_i = FDIT_ATTN_SAGE_INT8 if i == 0 else FDIT_ATTN_SAGE_INT8_SOL
                        t_i = -0.50
                    elif attn_mode in ("progressive_sol_ramp", "progressive_sparge"):
                        # Step 0 dense -> linear ramp -0.50 .. +0.50 (+7.95 dB PSNR / +0.161 SSIM vs all-sol!)
                        if i == 0:
                            m_i, t_i = FDIT_ATTN_SAGE_INT8, 0.0
                        else:
                            frac = float(i - 1) / float(max(n_steps - 2, 1))
                            m_i = FDIT_ATTN_SAGE_INT8_SPARGE if attn_mode == "progressive_sparge" else FDIT_ATTN_SAGE_INT8_SOL
                            t_i = -0.50 + 1.00 * frac
                    else:
                        m_i, t_i = mode_map[attn_mode], float(sol_tau)
                    eng.set_attn_mode(m_i, float(t_i), bool(keep_boundary))
                    sig = float(sigmas[i])
                    nxt = float(sigmas[i + 1])
                    vel = eng.forward(
                        x_f32.to(torch.bfloat16).contiguous(),
                        sig,
                        txt_dev if i == 0 else None,
                        next_sigma=nxt,
                        reuse_txt=(i > 0),
                    )
                    x_f32.add_(vel.float(), alpha=(nxt - sig))
                    del vel
                out_cpu = x_f32.to(dtype=x0.dtype, device="cpu").contiguous()
                del x_f32
        finally:
            del x_dev, txt_dev
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return ({"samples": out_cpu},)


NODE_CLASS_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": FerriteDiTLoraFoldConvRot,
    "FerriteDiTVAEDecodeHannTiled": FerriteDiTVAEDecodeHannTiled,
    "FerriteDiTFlux3SampleStandalone": FerriteDiTFlux3SampleStandalone,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": "Ferrite-DiT: Hadamard ConvRot LoRA Fold",
    "FerriteDiTVAEDecodeHannTiled": "Ferrite-DiT: GroupNorm-Synced Hann Tiled VAE Decode",
    "FerriteDiTFlux3SampleStandalone": "Ferrite-DiT: Standalone C++/CUDA FLUX.2/3 Sampler",
}
