"""Headless ComfyUI-latest FLUX.3 silicon benchmark (Baseline vs Hadamard Fold vs 3-Stage Zero-Swap).

Strictly read-only on $COMFYUI_ROOT and $COMFYUI_MODELS_ROOT.
All outputs/caches go under ~/.cache/ferrite-dit/.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

COMFY_ROOT = os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI-latest"))
MODELS_ROOT = os.environ.get("COMFYUI_MODELS_ROOT", str(Path.home() / "ComfyUI" / "models"))
CACHE_ROOT = Path(os.environ.get("FDIT_CACHE_ROOT", str(Path.home() / ".cache" / "ferrite-dit")))
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_UNET_BASE = f"{MODELS_ROOT}/diffusion_models/flux3_image_klein_int8_convrot.safetensors"
DEFAULT_UNET_SD = f"{MODELS_ROOT}/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors"
DEFAULT_TE = f"{MODELS_ROOT}/text_encoders/qwen3vl_4b_int8_convrot.safetensors"
DEFAULT_VAE = f"{MODELS_ROOT}/vae/flux2-vae.safetensors"
DEFAULT_LORA_DISTIL = f"{MODELS_ROOT}/loras/Flux3-Klein/flux3-klein-distil-4step.safetensors"
DEFAULT_LORA_CONSIST = f"{MODELS_ROOT}/loras/Flux3-Klein/flux-3-image-klein-consistency.safetensors"

DEFAULT_PROMPT = (
    "Delicate Japanese watercolor manga illustration of a young woman standing beside a sunlit "
    "classroom window, porcelain-ivory paper base, soft cerulean sky, crisp G-pen black ink lines, "
    "warm morning shadows from window mullions, subtle drifting cherry blossom petals."
)


def bootstrap_comfy(use_ck_attn: bool = True, reserve_vram_gb: Optional[float] = None) -> None:
    """Inject ComfyUI-latest into sys.path with clean CLI args BEFORE importing comfy."""
    argv = ["ferrite_dit_bench", "--fast-disk"]
    if use_ck_attn:
        argv.append("--use-ck-attention")
    if reserve_vram_gb is not None:
        argv.extend(["--reserve-vram", str(reserve_vram_gb)])
    sys.argv = argv
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


class OpProfiler:
    """Non-invasive call/time counter proving ops.py:478 dequantize vs native INT8 linear."""

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {
            "qt_dequantize": 0,
            "ck_int8_linear": 0,
            "ck_int8_linear_mod": 0,
            "ck_int8_attention": 0,
            "ck_dequant_convrot": 0,
        }
        self._orig: List[Tuple[Any, str, Any]] = []

    def reset(self) -> None:
        for k in self.counts:
            self.counts[k] = 0

    def _wrap(self, obj: Any, attr: str, key: str) -> None:
        if not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        self._orig.append((obj, attr, orig))
        counts = self.counts

        def wrapped(*args, **kwargs):
            counts[key] += 1
            return orig(*args, **kwargs)

        setattr(obj, attr, wrapped)

    def install(self) -> None:
        import comfy_kitchen as ck
        from comfy.quant_ops import QuantizedTensor
        self._wrap(QuantizedTensor, "dequantize", "qt_dequantize")
        self._wrap(ck, "int8_linear", "ck_int8_linear")
        self._wrap(ck, "int8_linear_modulated", "ck_int8_linear_mod")
        self._wrap(ck, "int8_attention", "ck_int8_attention")
        # Also hook TensorWiseINT8Layout.dequantize for completeness
        from comfy_kitchen.tensor import int8 as ck_i8
        self._wrap(ck_i8.TensorWiseINT8Layout, "dequantize", "ck_dequant_convrot")

    def uninstall(self) -> None:
        for obj, attr, orig in reversed(self._orig):
            setattr(obj, attr, orig)
        self._orig.clear()


def get_or_create_noise(width: int, height: int, seed: int) -> "torch.Tensor":
    import torch
    noise_dir = CACHE_ROOT / "baseline"
    noise_dir.mkdir(parents=True, exist_ok=True)
    p = noise_dir / f"noise_{width}x{height}_s{seed}.pt"
    shape = (1, 128, height // 16, width // 16)
    if p.exists():
        t = torch.load(p, map_location="cpu", weights_only=True)
        if tuple(t.shape) == shape:
            return t
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn(shape, generator=g, dtype=torch.float32)
    torch.save(t, p)
    return t


def encode_prompt_te(
    prompt: str,
    te_path: str,
    cond_path: Path,
    force: bool = False,
    clip_type_name: str = "flux3",
) -> Dict[str, Any]:
    import torch
    import comfy.model_management as mm
    import comfy.sd

    if cond_path.exists() and not force:
        return {"cached": True, "te_wall_s": 0.0, "cond_path": str(cond_path)}

    ctype = comfy.sd.CLIPType.FLUX2 if clip_type_name == "flux2" else comfy.sd.CLIPType.FLUX3
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip(
        ckpt_paths=[te_path],
        embedding_directory=None,
        clip_type=ctype,
    )
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    with torch.inference_mode():
        tokens_pos = clip.tokenize(prompt)
        cond_pos = clip.encode_from_tokens_scheduled(tokens_pos)
        tokens_neg = clip.tokenize("")
        cond_neg = clip.encode_from_tokens_scheduled(tokens_neg)
    torch.cuda.synchronize()
    t_enc = time.perf_counter() - t1

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)

    def _to_cpu(cond_list):
        out = []
        for tensor, meta in cond_list:
            m2 = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in meta.items()}
            out.append((tensor.detach().cpu(), m2))
        return out

    cond_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pos": _to_cpu(cond_pos), "neg": _to_cpu(cond_neg), "prompt": prompt}, cond_path)
    del clip, cond_pos, cond_neg
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "cached": False,
        "te_load_s": round(t_load, 3),
        "te_encode_s": round(t_enc, 3),
        "te_wall_s": round(t_load + t_enc, 3),
        "te_peak_alloc_mib": round(peak_alloc, 1),
        "te_peak_reserved_mib": round(peak_res, 1),
        "cond_path": str(cond_path),
    }


def load_cached_cond(cond_path: Path):
    import torch
    d = torch.load(cond_path, map_location="cpu", weights_only=False)
    return d["pos"], d["neg"]


def decode_vae_stock(latent: "torch.Tensor", vae_path: str) -> Tuple[np.ndarray, Dict[str, float]]:
    import torch
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sd = comfy.utils.load_torch_file(vae_path)
    vae = comfy.sd.VAE(sd=sd)
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    with torch.inference_mode():
        img = vae.decode(latent)
    torch.cuda.synchronize()
    t_dec = time.perf_counter() - t1
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    arr = np.clip(img[0].float().cpu().numpy() * 255.0, 0, 255).round().astype(np.uint8)
    del vae, sd, img
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    return arr, {
        "vae_mode": "stock_comfy",
        "vae_load_s": round(t_load, 3),
        "vae_decode_s": round(t_dec, 3),
        "vae_wall_s": round(t_load + t_dec, 3),
        "vae_peak_alloc_mib": round(peak_alloc, 1),
        "vae_peak_reserved_mib": round(peak_res, 1),
    }


def run_dit_sampling(
    unet_path: str,
    lora_specs: List[Tuple[str, float]],
    lora_mode: str,
    cond_pos,
    cond_neg,
    noise: "torch.Tensor",
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    seed: int,
    profiler: OpProfiler,
    keep_te_resident: Optional[Any] = None,
    taylorseer: bool = False,
    sol_tau: Optional[float] = None,
    sol_keep_boundary: bool = False,
) -> Tuple["torch.Tensor", Dict[str, Any]]:
    import torch
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from src.fold_lora_convrot import fold_loras_inplace_comfy_model

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(unet_path)
    t_load = time.perf_counter() - t0

    fold_stats: Dict[str, Any] = {}
    bypass_uninstall = None
    t_lora0 = time.perf_counter()
    if lora_specs:
        if lora_mode == "stock_comfy":
            for lpath, strength in lora_specs:
                lsd = comfy.utils.load_torch_file(lpath, safe_load=True)
                model, _ = comfy.sd.load_lora_for_models(model, None, lsd, strength, 0.0)
        elif lora_mode == "inplace_hadamard":
            fold_stats = fold_loras_inplace_comfy_model(model, lora_specs, device="cuda", rounding="nearest")
        elif lora_mode == "hadamard_sr":
            fold_stats = fold_loras_inplace_comfy_model(model, lora_specs, device="cuda", rounding="stochastic")
        elif lora_mode == "bypass_exact":
            from src.lora_bypass_int8 import attach_exact_lora_bypass_comfy
            fold_stats = attach_exact_lora_bypass_comfy(model, lora_specs, device="cuda")
            bypass_uninstall = fold_stats.pop("_uninstall", None)
        elif lora_mode == "bf16_oracle":
            from src.lora_bypass_int8 import apply_bf16_oracle_lora_comfy
            fold_stats = apply_bf16_oracle_lora_comfy(model, lora_specs, device="cuda")
        elif lora_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown lora_mode: {lora_mode}")
    t_lora = time.perf_counter() - t_lora0

    # Optional runtime sol_attn (sparse top-K INT8 attention) override without rewriting checkpoint!
    sol_info: Optional[Dict[str, Any]] = None
    if sol_tau is not None:
        import functools
        from comfy.ldm.modules.attention import attention_comfy_kitchen_sol, attention_comfy_kitchen_int8
        dm = model.model.diffusion_model
        n_sol, n_dense = 0, 0
        for mname, mod in dm.named_modules():
            if hasattr(mod, "comfy_attention"):
                is_bnd = sol_keep_boundary and (
                    mname.startswith("content_mode_blocks.")
                    or mname.startswith("txt_mode_blocks.")
                    or mname in ("single_blocks.0", "single_blocks.1", "single_blocks.26", "single_blocks.27")
                )
                if is_bnd:
                    mod.comfy_attention.function = attention_comfy_kitchen_int8
                    mod.comfy_attention.method = "comfy_kitchen_int8"
                    n_dense += 1
                else:
                    mod.comfy_attention.function = functools.partial(attention_comfy_kitchen_sol, tau=float(sol_tau))
                    mod.comfy_attention.method = "comfy_kitchen_sol"
                    n_sol += 1
        sol_info = {"tau": float(sol_tau), "keep_boundary": sol_keep_boundary, "sol_blocks": n_sol, "dense_blocks": n_dense}

    # Optional TaylorSeer step wrapper (2nd-order middle-step feature prediction)
    ts_evals = {"exact": 0, "pred": 0}
    orig_apply = None
    if taylorseer and steps >= 8:
        dm = model.model.diffusion_model
        orig_fwd = dm._forward
        # Exact on first 4 steps [0..3] and last 3 steps [steps-3..steps-1]; alternate exact/predict in middle
        state: Dict[str, Any] = {"step": 0, "hist": []}

        def ts_forward(x, timestep, *fargs, **fkwargs):
            idx = state["step"]
            state["step"] += 1
            hist = state["hist"]
            in_mid = (4 <= idx < steps - 3)
            # Predict every odd middle step using 2nd-order finite-difference velocity extrapolation
            if in_mid and (idx % 2 == 1) and len(hist) >= 3:
                t_cur = float(timestep[0].item())
                (t0_, y0), (t1_, y1), (t2_, y2) = hist[-3], hist[-2], hist[-1]
                # Lagrange quadratic interpolation / extrapolation in sigma space
                d01 = (t0_ - t1_) if abs(t0_ - t1_) > 1e-8 else 1e-8
                d02 = (t0_ - t2_) if abs(t0_ - t2_) > 1e-8 else 1e-8
                d12 = (t1_ - t2_) if abs(t1_ - t2_) > 1e-8 else 1e-8
                l0 = ((t_cur - t1_) * (t_cur - t2_)) / (d01 * d02)
                l1 = ((t_cur - t0_) * (t_cur - t2_)) / ((-d01) * d12)
                l2 = ((t_cur - t0_) * (t_cur - t1_)) / ((-d02) * (-d12))
                ts_evals["pred"] += 1
                return (y0 * l0 + y1 * l1 + y2 * l2).to(x.dtype)
            out = orig_fwd(x, timestep, *fargs, **fkwargs)
            ts_evals["exact"] += 1
            hist.append((float(timestep[0].item()), out.detach()))
            if len(hist) > 3:
                hist.pop(0)
            return out

        dm._forward = ts_forward
        orig_apply = (dm, orig_fwd)

    latent_image = torch.zeros_like(noise)
    step_times_ms: List[float] = []
    step_mark = [0.0]

    def callback(step, x0, x, total_steps):
        torch.cuda.synchronize()
        now = time.perf_counter()
        step_times_ms.append(round((now - step_mark[0]) * 1000.0, 2))
        step_mark[0] = now

    profiler.reset()
    torch.cuda.synchronize()
    t_samp0 = time.perf_counter()
    step_mark[0] = t_samp0
    with torch.inference_mode():
        samples = comfy.sample.sample(
            model,
            noise,
            steps,
            cfg,
            sampler_name,
            scheduler,
            cond_pos,
            cond_neg,
            latent_image,
            denoise=1.0,
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=True,
            noise_mask=None,
            callback=callback,
            disable_pbar=True,
            seed=seed,
        )
    torch.cuda.synchronize()
    t_samp = time.perf_counter() - t_samp0

    if orig_apply is not None:
        orig_apply[0]._forward = orig_apply[1]
        state["hist"].clear()
    if bypass_uninstall is not None:
        bypass_uninstall()

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    op_counts = dict(profiler.counts)

    samples_cpu = samples.detach().cpu()
    # Steady-state step latency (exclude step 0 which includes model transfer/preprocess_conds)
    steady_ms = step_times_ms[1:] if len(step_times_ms) > 1 else step_times_ms
    stats = {
        "unet_path": unet_path,
        "lora_mode": lora_mode,
        "loras": [{"path": os.path.basename(p), "strength": s} for p, s in lora_specs],
        "steps": steps,
        "cfg": cfg,
        "sampler": sampler_name,
        "scheduler": scheduler,
        "dit_load_s": round(t_load, 3),
        "lora_attach_s": round(t_lora, 3),
        "dit_sample_s": round(t_samp, 3),
        "step_ms": step_times_ms,
        "steady_ms_per_step": round(sum(steady_ms) / max(len(steady_ms), 1), 2),
        "mean_ms_per_step": round(sum(step_times_ms) / max(len(step_times_ms), 1), 2),
        "dit_peak_alloc_mib": round(peak_alloc, 1),
        "dit_peak_reserved_mib": round(peak_res, 1),
        "op_counts": op_counts,
        "fold_stats": fold_stats,
        "taylorseer": ts_evals if taylorseer else None,
        "sol_attn": sol_info,
        "keep_te_resident": keep_te_resident is not None,
    }

    del model, samples
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    return samples_cpu, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Headless FLUX.3 silicon benchmark")
    ap.add_argument("--tag", type=str, required=True, help="Output folder/file tag")
    ap.add_argument("--mode", type=str, default="full",
                    choices=["stage1_te", "stage2_dit", "stage3_vae", "full", "full_coresident"],
                    help="Execution mode")
    ap.add_argument("--unet", type=str, default=DEFAULT_UNET_BASE)
    ap.add_argument("--te", type=str, default=DEFAULT_TE)
    ap.add_argument("--vae", type=str, default=DEFAULT_VAE)
    ap.add_argument("--lora", action="append", default=[], help="path[:strength]")
    ap.add_argument("--lora-mode", type=str, default="stock_comfy",
                    choices=["stock_comfy", "inplace_hadamard", "hadamard_sr", "bypass_exact", "bf16_oracle", "none"])
    ap.add_argument("--vae-mode", type=str, default="stock",
                    choices=["stock", "hann_tiled_bf16"])
    ap.add_argument("--tile-size", type=int, default=64, help="Latent tile size for tiled VAE (64 = 1024px)")
    ap.add_argument("--tile-overlap", type=int, default=8, help="Latent tile overlap (8 = 128px)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--sampler", type=str, default="euler")
    ap.add_argument("--scheduler", type=str, default="simple")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--no-ck-attn", action="store_true", help="Disable --use-ck-attention (use PyTorch SDPA)")
    ap.add_argument("--reserve-vram", type=float, default=None, help="ComfyUI --reserve-vram in GB")
    ap.add_argument("--mem-frac", type=float, default=None, help="torch.cuda.set_per_process_memory_fraction")
    ap.add_argument("--force-te", action="store_true", help="Re-encode TE even if .fcond exists")
    ap.add_argument("--taylorseer", action="store_true", help="Enable middle-step 2nd-order TaylorSeer")
    ap.add_argument("--sol-tau", type=float, default=None, help="Runtime comfy_kitchen_sol tau override")
    ap.add_argument("--sol-keep-boundary", action="store_true", help="Keep early & first/last single blocks dense INT8")
    ap.add_argument("--clip-type", type=str, default="flux3", choices=["flux3", "flux2"])
    ap.add_argument("--cond-path", type=str, default=None, help="Explicit .fcond path")
    ap.add_argument("--compare-dir", type=str, default=None, help="Baseline directory to compare PNG & latent")
    ap.add_argument("--latent-in", type=str, default=None, help="Input latent .pt for stage3_vae")
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    bootstrap_comfy(use_ck_attn=not args.no_ck_attn, reserve_vram_gb=args.reserve_vram)
    import torch
    from src.fold_lora_convrot import parse_lora_spec
    from src.metrics import NvidiaSmiPoller, compare_images_u8, compare_tensors

    if args.mem_frac is not None:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)

    out_dir = Path(args.out_dir) if args.out_dir else (CACHE_ROOT / "outputs" / args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_path = Path(args.cond_path) if args.cond_path else (CACHE_ROOT / "conds" / f"{args.clip_type}_default_cond.pt")
    lora_specs = [parse_lora_spec(s) for s in args.lora]

    result: Dict[str, Any] = {
        "tag": args.tag,
        "mode": args.mode,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "use_ck_attn": not args.no_ck_attn,
        "mem_frac": args.mem_frac,
        "reserve_vram_gb": args.reserve_vram,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1),
    }

    profiler = OpProfiler()
    profiler.install()
    t_total0 = time.perf_counter()

    with NvidiaSmiPoller(0.05) as smi:
        if args.mode == "stage1_te":
            result["te"] = encode_prompt_te(args.prompt, args.te, cond_path, force=args.force_te, clip_type_name=args.clip_type)
        elif args.mode == "stage2_dit":
            cond_pos, cond_neg = load_cached_cond(cond_path)
            noise = get_or_create_noise(args.width, args.height, args.seed)
            samples, dit_stats = run_dit_sampling(
                args.unet, lora_specs, args.lora_mode,
                cond_pos, cond_neg, noise,
                args.steps, args.cfg, args.sampler, args.scheduler, args.seed,
                profiler, taylorseer=args.taylorseer,
                sol_tau=args.sol_tau, sol_keep_boundary=args.sol_keep_boundary,
            )
            torch.save(samples, out_dir / "latent.pt")
            result["dit"] = dit_stats
        elif args.mode == "stage3_vae":
            lat_path = Path(args.latent_in) if args.latent_in else (out_dir / "latent.pt")
            samples = torch.load(lat_path, map_location="cpu", weights_only=True)
            if args.vae_mode == "stock":
                arr, vae_stats = decode_vae_stock(samples, args.vae)
            else:
                from src.tiled_vae_flux2 import decode_flux2_vae_hann_tiled
                arr, vae_stats = decode_flux2_vae_hann_tiled(
                    samples, args.vae, tile_size=args.tile_size, overlap=args.tile_overlap
                )
            Image.fromarray(arr).save(out_dir / "image.png")
            result["vae"] = vae_stats
        elif args.mode in ("full", "full_coresident"):
            keep_clip = None
            if args.mode == "full_coresident":
                import comfy.sd
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                keep_clip = comfy.sd.load_clip(
                    ckpt_paths=[args.te],
                    embedding_directory=None,
                    clip_type=comfy.sd.CLIPType.FLUX3,
                )
                with torch.inference_mode():
                    cond_pos = keep_clip.encode_from_tokens_scheduled(keep_clip.tokenize(args.prompt))
                    cond_neg = keep_clip.encode_from_tokens_scheduled(keep_clip.tokenize(""))
                torch.cuda.synchronize()
                t_te = time.perf_counter() - t0
                # Save cond cache as a bonus for later isolated stages
                if not cond_path.exists():
                    cond_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "pos": [(x.detach().cpu(), {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in m.items()}) for x, m in cond_pos],
                        "neg": [(x.detach().cpu(), {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in m.items()}) for x, m in cond_neg],
                        "prompt": args.prompt,
                    }, cond_path)
                result["te"] = {
                    "cached": False,
                    "coresident": True,
                    "te_wall_s": round(t_te, 3),
                    "te_peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                }
            else:
                result["te"] = encode_prompt_te(args.prompt, args.te, cond_path, force=args.force_te, clip_type_name=args.clip_type)
                cond_pos, cond_neg = load_cached_cond(cond_path)

            noise = get_or_create_noise(args.width, args.height, args.seed)
            samples, dit_stats = run_dit_sampling(
                args.unet, lora_specs, args.lora_mode,
                cond_pos, cond_neg, noise,
                args.steps, args.cfg, args.sampler, args.scheduler, args.seed,
                profiler, keep_te_resident=keep_clip, taylorseer=args.taylorseer,
                sol_tau=args.sol_tau, sol_keep_boundary=args.sol_keep_boundary,
            )
            del keep_clip
            torch.save(samples, out_dir / "latent.pt")
            result["dit"] = dit_stats

            if args.vae_mode == "stock":
                arr, vae_stats = decode_vae_stock(samples, args.vae)
            else:
                from src.tiled_vae_flux2 import decode_flux2_vae_hann_tiled
                arr, vae_stats = decode_flux2_vae_hann_tiled(
                    samples, args.vae, tile_size=args.tile_size, overlap=args.tile_overlap
                )
            Image.fromarray(arr).save(out_dir / "image.png")
            result["vae"] = vae_stats

    result["total_wall_s"] = round(time.perf_counter() - t_total0, 3)
    result["nvidia_smi_peak_mib"] = smi.peak_device_mib
    result["nvidia_smi_samples"] = smi.samples

    if args.compare_dir:
        cdir = Path(args.compare_dir)
        cmp_out: Dict[str, Any] = {}
        if (cdir / "latent.pt").exists() and (out_dir / "latent.pt").exists():
            ref_lat = torch.load(cdir / "latent.pt", map_location="cpu", weights_only=True)
            tst_lat = torch.load(out_dir / "latent.pt", map_location="cpu", weights_only=True)
            cmp_out["latent"] = compare_tensors(ref_lat, tst_lat)
        if (cdir / "image.png").exists() and (out_dir / "image.png").exists():
            ref_img = np.array(Image.open(cdir / "image.png").convert("RGB"))
            tst_img = np.array(Image.open(out_dir / "image.png").convert("RGB"))
            cmp_out["image"] = compare_images_u8(ref_img, tst_img)
        result["compare_vs_baseline"] = cmp_out

    profiler.uninstall()
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT_JSON_BEGIN")
    print(json.dumps(result, indent=2))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
