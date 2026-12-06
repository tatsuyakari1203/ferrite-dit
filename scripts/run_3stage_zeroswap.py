#!/usr/bin/env python3
"""Portable 3-Stage Zero-Swap FLUX.3 Inference CLI (Windows + Linux, 6GB/8GB/12GB/16GB GPUs).

Spawns 3 isolated subprocesses (TE -> DiT -> GroupNorm-Synced Hann Tiled BF16 VAE) so
each stage exits and releases 100% of CUDA VRAM before the next stage begins!
Zero co-residency swapping, zero modifications to ComfyUI-latest or original weights.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "bench_flux3.py"
CACHE_ROOT = Path.home() / ".cache" / "ferrite-dit"


def _run_stage(py: str, cmd_args: list[str], use_gpu_lock: bool) -> dict:
    cmd = [py, str(BENCH_SCRIPT)] + cmd_args
    if use_gpu_lock and (REPO_ROOT / "scripts" / "gpu_run.sh").exists() and sys.platform != "win32":
        cmd = [str(REPO_ROOT / "scripts" / "gpu_run.sh")] + cmd
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-2000:] + "\n" + proc.stderr[-2000:] + "\n")
        raise RuntimeError(f"Stage failed (rc={proc.returncode}): {' '.join(cmd_args[:4])}")
    out = proc.stdout
    i0 = out.find("RESULT_JSON_BEGIN")
    i1 = out.find("RESULT_JSON_END")
    if i0 < 0 or i1 < 0:
        raise RuntimeError("Missing RESULT_JSON markers in stage output")
    data = json.loads(out[i0 + len("RESULT_JSON_BEGIN"):i1].strip())
    data["subprocess_wall_s"] = round(time.perf_counter() - t0, 3)
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Portable 3-Stage Zero-Swap FLUX.3 runner")
    ap.add_argument("--python", default=sys.executable, help="Python executable (ComfyUI venv)")
    ap.add_argument("--tag", required=True, help="Output run tag")
    ap.add_argument("--prompt", required=True, help="Text prompt")
    ap.add_argument("--unet", required=True, help="Path to INT8 / W6A8 / W4A8 FLUX.3 .safetensors")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tile-size", type=int, default=48, help="VAE latent tile size (48 = 768px)")
    ap.add_argument("--tile-overlap", type=int, default=12, help="VAE latent overlap (12 = 192px)")
    ap.add_argument("--mem-frac", type=float, default=None, help="Optional VRAM cap fraction (e.g. 0.45)")
    ap.add_argument("--reserve-vram", type=float, default=2.0)
    ap.add_argument("--taylorseer", action="store_true")
    ap.add_argument("--reuse-cond", action="store_true", help="Reuse cached .fcond if present")
    ap.add_argument("--no-gpu-lock", action="store_true", help="Skip Linux flock wrapper")
    args = ap.parse_args()

    out_dir = CACHE_ROOT / "outputs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    use_lock = not args.no_gpu_lock
    common_mem = (["--mem-frac", str(args.mem_frac)] if args.mem_frac is not None else [])

    t_all = time.perf_counter()
    s1_args = ["--tag", f"{args.tag}_s1", "--mode", "stage1_te", "--prompt", args.prompt] + common_mem
    if not args.reuse_cond:
        s1_args.append("--force-te")
    r1 = _run_stage(args.python, s1_args, use_lock)

    s2_args = [
        "--tag", f"{args.tag}_s2", "--mode", "stage2_dit", "--out-dir", str(out_dir),
        "--unet", args.unet, "--lora-mode", "none",
        "--width", str(args.width), "--height", str(args.height),
        "--steps", str(args.steps), "--cfg", str(args.cfg),
        "--sampler", args.sampler, "--scheduler", args.scheduler,
        "--seed", str(args.seed), "--reserve-vram", str(args.reserve_vram),
    ] + common_mem
    if args.taylorseer:
        s2_args.append("--taylorseer")
    r2 = _run_stage(args.python, s2_args, use_lock)

    s3_args = [
        "--tag", f"{args.tag}_s3", "--mode", "stage3_vae", "--out-dir", str(out_dir),
        "--latent-in", str(out_dir / "latent.pt"),
        "--vae-mode", "hann_tiled_bf16",
        "--tile-size", str(args.tile_size), "--tile-overlap", str(args.tile_overlap),
    ] + common_mem
    r3 = _run_stage(args.python, s3_args, use_lock)

    summary = {
        "tag": args.tag,
        "resolution": f"{args.width}x{args.height}",
        "image_path": str(out_dir / "image.png"),
        "total_3stage_wall_s": round(time.perf_counter() - t_all, 3),
        "peak_nvidia_smi_mib": max(r1["nvidia_smi_peak_mib"], r2["nvidia_smi_peak_mib"], r3["nvidia_smi_peak_mib"]),
        "stage1_te_mib": r1["nvidia_smi_peak_mib"],
        "stage2_dit_mib": r2["nvidia_smi_peak_mib"],
        "stage3_vae_mib": r3["nvidia_smi_peak_mib"],
        "steady_ms_per_step": r2["dit"]["steady_ms_per_step"],
        "vae_decode_s": r3["vae"]["vae_decode_s"],
    }
    (out_dir / "summary_3stage.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
