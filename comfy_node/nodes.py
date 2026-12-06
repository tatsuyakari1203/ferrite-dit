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


NODE_CLASS_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": FerriteDiTLoraFoldConvRot,
    "FerriteDiTVAEDecodeHannTiled": FerriteDiTVAEDecodeHannTiled,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": "Ferrite-DiT: Hadamard ConvRot LoRA Fold",
    "FerriteDiTVAEDecodeHannTiled": "Ferrite-DiT: GroupNorm-Synced Hann Tiled VAE Decode",
}
