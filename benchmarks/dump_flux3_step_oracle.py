"""Dump one exact PyTorch Flux3._forward step (x, txt, ref_out) for C++/CUDA parity verification."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

COMFY_ROOT = os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI-latest"))
_USER_ARGV = sys.argv[1:]
sys.argv = ["dump_oracle", "--fast-disk", "--use-ck-attention"]
sys.path.insert(0, COMFY_ROOT)

import torch
import comfy.model_management as mm
import comfy.sd


def main() -> None:
    ap = argparse.ArgumentParser()
    _cache = Path(os.environ.get("FDIT_CACHE_ROOT", str(Path.home() / ".cache" / "ferrite-dit")))
    ap.add_argument("--unet", default=str(_cache / "folded" / "flux3_base_distil4_sr_int8_convrot.safetensors"))
    ap.add_argument("--cond", default=str(_cache / "conds" / "flux3_default_cond.pt"))
    ap.add_argument("--out-dir", default=str(_cache / "oracle_step"))
    ap.add_argument("--lat-h", type=int, default=64)
    ap.add_argument("--lat-w", type=int, default=64)
    ap.add_argument("--timestep", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(_USER_ARGV)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cond = torch.load(args.cond, map_location="cpu", weights_only=False)
    txt = cond["pos"][0][0].to(dtype=torch.bfloat16).contiguous()  # [1, T, 20480]
    txt_len = int(txt.shape[1])

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randn((1, 128, args.lat_h, args.lat_w), generator=g, dtype=torch.bfloat16).contiguous()

    mp = comfy.sd.load_diffusion_model(args.unet)
    mm.load_models_gpu([mp])
    dm = mp.model.diffusion_model
    dev = mm.get_torch_device()

    with torch.inference_mode():
        x_d = x.to(dev)
        txt_d = txt.to(dev)
        t_d = torch.tensor([args.timestep], device=dev, dtype=torch.bfloat16)
        # Call Flux3._forward directly with no ref_latents
        ref_out = dm._forward(x_d, t_d, context=txt_d, ref_latents=None, transformer_options={})
    torch.cuda.synchronize()

    ref_cpu = ref_out.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    (out_dir / "x.bin").write_bytes(x.view(torch.uint8).numpy().tobytes())
    (out_dir / "txt.bin").write_bytes(txt.view(torch.uint8).numpy().tobytes())
    (out_dir / "ref_out.bin").write_bytes(ref_cpu.view(torch.uint8).numpy().tobytes())
    (out_dir / "meta.txt").write_text(f"{args.lat_h} {args.lat_w} {txt_len} {args.timestep:.8f} 0.0\n", encoding="utf-8")
    print(f"ORACLE DUMPED -> {out_dir} | lat={args.lat_h}x{args.lat_w} txt_len={txt_len} ref_std={ref_cpu.float().std():.4f} ref_norm={ref_cpu.float().norm():.2f}")

    mm.unload_all_models()
    mm.soft_empty_cache()


if __name__ == "__main__":
    main()
