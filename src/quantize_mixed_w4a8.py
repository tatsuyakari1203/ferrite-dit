"""Mixed-Precision Re-Quantizer: INT8 ConvRot -> asym_w4a8_int8 (4-bit Lloyd-Max + A8 ConvRot).

Produces a standard ComfyUI-latest `.safetensors` checkpoint that runs NATIVELY on:
  - RTX 5060 Ti 16GB (sm_120/sm_120a, Windows + Linux)
  - RTX 3060 12GB & 8GB (sm_86, Windows WDDM + Linux — 100% native INT8 MMA, no FP8 TC needed!)

Sensitivity-aware mixed precision:
  - Preserves ALL BF16 layers (modulations, emb_in, txt_in, time_in, ref_time_in, final_layer, QK norms).
  - Preserves boundary blocks (`content_mode_blocks.image.0`, `single_blocks.0`, `single_blocks.27`)
    and optionally `txt_mode_blocks` / `image_cond` in full INT8 ConvRot.
  - Compresses interior linear weights (default: `single_blocks.{1..26}` + `content_mode_blocks.{1..4}`
    + `txt_mode_blocks.{0..4}`) to `asym_w4a8_int8` (4-bit Lloyd-Max codebook + group-16 FP8 scales +
    per-channel FP32 scale + ConvRot-256), shrinking FLUX.3 Klein from 5.41 GiB -> ~3.4 GiB!
  - Optionally overrides `comfy_attention.config` to `comfy_kitchen_sol` (sparse top-K INT8 attn).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import time
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _read_meta(path: str) -> Dict[str, str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}


def _detect_num_single_blocks(keys: List[str]) -> int:
    """Auto-detect single_blocks count (4B=20, 9B=24, F3=28, 32B dev=48)."""
    max_idx = -1
    pat = re.compile(r"(?:^|\.)single_blocks\.(\d+)\.")
    for k in keys:
        m = pat.search(k)
        if m is not None:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    return (max_idx + 1) if max_idx >= 0 else 28


def _strip_comfy_prefix(key: str) -> str:
    """Strip the ComfyUI single-file `model.diffusion_model.` prefix (Z-Image / FLUX alike)."""
    pre = "model.diffusion_model."
    return key[len(pre):] if key.startswith(pre) else key


def _detect_arch(keys: List[str]) -> str:
    """Detect checkpoint family: 'zimage' (Tongyi-MAI Z-Image S3-DiT), 'flux2', or 'flux3'."""
    pat = re.compile(r"(?:^|\.)((?:noise_refiner|context_refiner|layers)\.(\d+)\.)")
    for k in keys:
        ks = _strip_comfy_prefix(k)
        if pat.search(ks):
            return "zimage"
        if "double_blocks." in ks:
            return "flux2"
    return "flux3"


def _zimage_block_index(weight_key: str) -> Optional[int]:
    """Return the main `layers.N` index of a Z-Image block linear weight, else None.

    Only modulated main blocks (`layers.N.`) are W4A8 candidates; the unmodulated
    `context_refiner.N.` and the 2 `noise_refiner.N.` refiners stay BF16/INT8."""
    ks = _strip_comfy_prefix(weight_key)
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", ks)
    return int(m.group(1)) if m is not None else None


def _is_sensitive_layer(weight_key: str, profile: str, num_single: Optional[int] = None,
                        arch: str = "flux3", num_layers: Optional[int] = None) -> bool:
    """Return True if this I8 layer should STAY in full INT8 ConvRot."""
    if profile == "all_w4a8":
        return False
    if arch == "zimage":
        ks = _strip_comfy_prefix(weight_key)
        # Embedders / refiners / final layer / adaLN modulation always stay INT8 ConvRot.
        if any(p in ks for p in ("x_embedder.", "cap_embedder.", "t_embedder.", "final_layer.",
                                 "noise_refiner.", "context_refiner.", "adaLN_modulation.",
                                 "all_x_embedder.", "all_final_layer.")):
            return True
        nl = num_layers if (num_layers is not None and num_layers > 0) else 30
        idx = _zimage_block_index(ks)
        if idx is None:
            return True
        # Boundary blocks (first + last main layer) stay INT8 for crisp edges.
        return idx == 0 or idx == nl - 1
    ns = num_single if (num_single is not None and num_single > 0) else 28
    last_s = f"single_blocks.{ns - 1}."
    # Always keep boundary image/double/single blocks in INT8 for crisp edges
    if any(p in weight_key for p in (
        "content_mode_blocks.image.0.",
        "double_blocks.0.",
        "single_blocks.0.",
        last_s,
        "txt_in.",
        "final_layer.",
        "time_in.",
        "guidance_in.",
        "vector_in.",
    )):
        return True
    if profile == "mlp_only":
        return not (weight_key.endswith(".mlp_in.weight") or weight_key.endswith(".mlp_out.weight"))
    if profile == "single_blocks":
        return "single_blocks." not in weight_key
    if profile == "balanced":
        # Compress interior single_blocks (1..ns-2) and interior early/double blocks.
        if "content_mode_blocks.image_cond.0." in weight_key:
            return True
        return False
    raise ValueError(f"Unknown profile: {profile}")


def _json_u8(obj: dict) -> torch.Tensor:
    b = json.dumps(obj, separators=(", ", ": ")).encode("utf-8")
    return torch.tensor(list(b), dtype=torch.uint8)


def convert_int8_to_mixed_w4a8(
    src_path: str,
    out_path: str,
    profile: str = "balanced",
    bits: int = 4,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    device: str = "cuda",
    sol_attn_tau: Optional[float] = None,
) -> Dict[str, object]:
    """Convert an INT8 ConvRot FLUX.3 checkpoint to mixed-precision asym_w4a8_int8 / w6a8_int8."""
    import comfy_kitchen as ck
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    t0 = time.perf_counter()
    dev = torch.device(device)
    meta = _read_meta(src_path)
    fmt_name = "asym_w4a8_int8" if bits == 4 else "w6a8_int8"
    use_codebook = (bits == 4)

    out_tensors: Dict[str, torch.Tensor] = {}
    n_conv = 0
    n_kept_i8 = 0
    n_bf16 = 0
    bytes_before_i8 = 0
    bytes_after_q = 0
    rel_errs: List[float] = []

    h_cache = _build_hadamard(convrot_groupsize, device=dev, dtype=torch.float32)

    with safe_open(src_path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        arch = _detect_arch(keys)
        num_single = _detect_num_single_blocks(keys)
        zlayer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.")
        num_zlayers = 0
        for k in keys:
            m = zlayer_pat.search(_strip_comfy_prefix(k))
            if m is not None:
                num_zlayers = max(num_zlayers, int(m.group(1)) + 1)
        skip = set()
        for k in keys:
            if k in skip:
                continue
            if sol_attn_tau is not None and k.endswith(".comfy_attention.config"):
                out_tensors[k] = _json_u8({"attention": "comfy_kitchen_sol", "tau": float(sol_attn_tau)})
                continue
            if not k.endswith(".weight"):
                out_tensors[k] = sf.get_tensor(k)
                continue

            sl = sf.get_slice(k)
            dt = sl.get_dtype()
            if dt != "I8":
                out_tensors[k] = sf.get_tensor(k)
                n_bf16 += 1
                continue

            stem = k[:-len(".weight")]
            scale_k = f"{stem}.weight_scale"
            cq_k = f"{stem}.comfy_quant"
            q_i8 = sf.get_tensor(k)
            sc = sf.get_tensor(scale_k)
            bytes_before_i8 += q_i8.numel() + sc.numel() * 4

            if _is_sensitive_layer(k, profile, num_single=num_single,
                                   arch=arch, num_layers=num_zlayers) or (q_i8.shape[1] % convrot_groupsize != 0):
                out_tensors[k] = q_i8
                out_tensors[scale_k] = sc
                out_tensors[cq_k] = sf.get_tensor(cq_k)
                skip.add(scale_k)
                skip.add(cq_k)
                bytes_after_q += q_i8.numel() + sc.numel() * 4
                n_kept_i8 += 1
                continue

            # Un-rotate INT8 weight back to unrotated space for ck.quantize_w4a8_int8_weight
            # (which applies identical regular Hadamard rotation + optimal Lloyd-Max codebook + scales)
            with torch.no_grad():
                w_rot = q_i8.to(device=dev, dtype=torch.float32) * sc.to(device=dev, dtype=torch.float32)
                w_unrot = _rotate_weight(w_rot, h_cache, convrot_groupsize).to(torch.bfloat16)
                qdata, s_rel, s_channel, _corr, codebook = ck.quantize_w4a8_int8_weight(
                    w_unrot,
                    group_size=group_size,
                    convrot_groupsize=convrot_groupsize,
                    symmetric=True,
                    scale_dtype=torch.float8_e4m3fn,
                    codebook=use_codebook,
                    bits=bits,
                    scale_search=(bits in (5, 6)),
                )
                if n_conv < 6 or n_conv % 25 == 0:
                    w_rec = ck.dequantize_w4a8_int8_weight(
                        qdata, s_rel, s_channel, codebook=codebook,
                        group_size=group_size, convrot_groupsize=convrot_groupsize,
                    ).float()
                    err = torch.linalg.vector_norm(w_rec - w_unrot.float()) / torch.linalg.vector_norm(w_unrot.float()).clamp(min=1e-12)
                    rel_errs.append(float(err.item()))
                    del w_rec

            q_cpu = qdata.to(device="cpu", dtype=torch.int8).contiguous()
            # Store fp8 scale safely as uint8 (safetensors handles F8_E4M3 or U8; ops.py:1445 views U8 -> float8_e4m3fn!)
            sr_cpu = s_rel.view(torch.uint8).cpu().contiguous()
            sc_cpu = s_channel.to(device="cpu", dtype=torch.float32).contiguous()

            out_tensors[k] = q_cpu
            out_tensors[f"{stem}.weight_s_rel"] = sr_cpu
            out_tensors[f"{stem}.weight_s_channel"] = sc_cpu
            if codebook is not None:
                cb_cpu = codebook.cpu().contiguous()
                out_tensors[f"{stem}.weight_codebook"] = cb_cpu
                bytes_after_q += cb_cpu.numel() * cb_cpu.element_size()
            out_tensors[cq_k] = _json_u8({
                "format": fmt_name,
                "group_size": group_size,
                "convrot_groupsize": convrot_groupsize,
            })
            bytes_after_q += q_cpu.numel() + sr_cpu.numel() + sc_cpu.numel() * 4
            skip.add(scale_k)
            skip.add(cq_k)
            del w_rot, w_unrot, qdata, s_rel, s_channel, codebook
            n_conv += 1

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_conv = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t_s0 = time.perf_counter()
    save_file(out_tensors, out_path, metadata=meta)
    t_save = time.perf_counter() - t_s0

    src_bytes = os.path.getsize(src_path)
    out_bytes = os.path.getsize(out_path)
    return {
        "src_path": src_path,
        "out_path": out_path,
        "profile": profile,
        "format": fmt_name,
        "bits": bits,
        "group_size": group_size,
        "sol_attn_tau": sol_attn_tau,
        "layers_converted_w4a8": n_conv,
        "layers_kept_int8": n_kept_i8,
        "layers_bf16": n_bf16,
        "src_gib": round(src_bytes / (1024 ** 3), 3),
        "out_gib": round(out_bytes / (1024 ** 3), 3),
        "saved_gib": round((src_bytes - out_bytes) / (1024 ** 3), 3),
        "compression_ratio": round(src_bytes / max(out_bytes, 1), 3),
        "sampled_rel_frob_err_mean": round(sum(rel_errs) / max(len(rel_errs), 1), 5),
        "sampled_rel_frob_err_max": round(max(rel_errs, default=0.0), 5),
        "convert_s": round(t_conv, 2),
        "save_s": round(t_save, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert INT8 ConvRot FLUX.3 to mixed-precision W4A8/W6A8")
    ap.add_argument("--src", required=True, help="Source INT8 ConvRot .safetensors (e.g. Hadamard-SR folded)")
    ap.add_argument("--out", required=True, help="Destination mixed-precision .safetensors")
    ap.add_argument("--profile", default="balanced", choices=["balanced", "single_blocks", "mlp_only", "all_w4a8"])
    ap.add_argument("--bits", type=int, default=4, choices=[4, 6])
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sol-attn-tau", type=float, default=None, help="Override attention to comfy_kitchen_sol")
    args = ap.parse_args()
    stats = convert_int8_to_mixed_w4a8(
        args.src, args.out, profile=args.profile, bits=args.bits,
        group_size=args.group_size, device=args.device, sol_attn_tau=args.sol_attn_tau,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
