"""Algebraic Regular-Hadamard (ConvRot) LoRA Folding for FLUX.3 / FLUX.2 INT8 checkpoints.

CRITICAL MATH NOTE (verified against comfy_kitchen/tensor/int8_utils.py):
  ComfyUI ConvRot does NOT use standard Sylvester Hadamard H_2 = [[1,1],[1,-1]].
  It uses the normalized REGULAR (Bush-type) orthogonal Hadamard matrix:
      H_4 = [[ 1,  1,  1, -1],
             [ 1,  1, -1,  1],
             [ 1, -1,  1,  1],
             [-1,  1,  1,  1]]
      H_{4^m} = H_4^{kron m} / sqrt(4^m)    (for group_size=256: m=4, div by 16.0)
  Since H is symmetric orthogonal (H^T = H, H^2 = I):
      (W + s * B @ A) @ H^T = W_rot + s * B @ (A @ H^T)
  Rotating ONLY the tiny rank-r matrix A ([r, K]) once and folding directly into
  W_rot avoids double-rotation error, merges split q_proj/k_proj/v_proj LoRAs into
  fused rotated qkv [3H, H], preserves per-row F32 weight_scale, costs 0 extra VRAM,
  and eliminates the ComfyUI ops.py:476-481 per-step BF16 dequantization fallback!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


_H_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def build_regular_hadamard(
    size: int = 256,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build normalized regular Hadamard matrix matching comfy_kitchen bit-for-bit."""
    key = (size, str(device), dtype)
    cached = _H_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or int(round(math.log(size, 4))) * 2 != size.bit_length() - 1:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = h / math.sqrt(size)
    _H_CACHE[key] = h
    return h


def fwht_regular_radix4(x: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Exact O(K log_4 G) radix-4 butterfly transform equivalent to x @ H_G^T.

    Each 4-point stage uses 1 sum + 4 FMAs:
        s = x0 + x1 + x2 + x3
        (y0, y1, y2, y3) = (s - 2*x3, s - 2*x2, s - 2*x1, s - 2*x0)
    Portable reference for the Phase B CUDA warp-shuffle kernel!
    """
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % group_size != 0:
        raise ValueError(f"last dim {k} not divisible by group_size {group_size}")
    stages = (group_size.bit_length() - 1) // 2
    if (1 << (2 * stages)) != group_size:
        raise ValueError(f"group_size must be a power of 4, got {group_size}")

    y = x.reshape(-1, k // group_size, group_size).clone()
    stride = 1
    for _ in range(stages):
        n_outer = group_size // (4 * stride)
        v = y.view(-1, n_outer, 4, stride)
        x0, x1, x2, x3 = v[:, :, 0], v[:, :, 1], v[:, :, 2], v[:, :, 3]
        s = x0 + x1 + x2 + x3
        out = torch.stack((s - 2.0 * x3, s - 2.0 * x2, s - 2.0 * x1, s - 2.0 * x0), dim=2)
        y = out.view(-1, k // group_size, group_size)
        stride *= 4
    y.mul_(1.0 / math.sqrt(group_size))
    return y.reshape(orig_shape)


def rotate_rows_regular_hadamard(mat: torch.Tensor, group_size: int = 256) -> torch.Tensor:
    """Rotate each row of 2D matrix [M, K] by block-diagonal H_{group_size}^T."""
    m, k = mat.shape
    if k % group_size != 0:
        raise ValueError(f"in_features {k} not divisible by group_size {group_size}")
    h = build_regular_hadamard(group_size, device=mat.device, dtype=mat.dtype)
    return torch.matmul(mat.reshape(m, k // group_size, group_size), h.T).reshape(m, k)


def quantize_int8_matching_ck(
    w_rot_f32: torch.Tensor,
    per_row: bool,
    stochastic_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Match comfy_kitchen quantize_int8_rowwise / tensorwise (nearest or unbiased stochastic)."""
    if per_row:
        abs_max = w_rot_f32.abs().amax(dim=-1, keepdim=True)
    else:
        abs_max = w_rot_f32.abs().max()
    scale = (abs_max.float() / 127.0).clamp(min=1e-30)
    scaled = w_rot_f32 / scale
    if stochastic_seed > 0:
        gen = torch.Generator(device=scaled.device).manual_seed(int(stochastic_seed) & 0xFFFFFFFF)
        noise = torch.rand(scaled.shape, generator=gen, device=scaled.device, dtype=torch.float32)
        q = torch.floor(scaled + noise).clamp(-127.0, 127.0).to(torch.int8)
    else:
        q = torch.round(scaled).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _stable_key_seed(key: str) -> int:
    import zlib
    return (zlib.crc32(key.encode("utf-8")) & 0x7FFFFFFF) or 1


@dataclass
class LoraDeltaEntry:
    lora_path: str
    lora_prefix: str
    strength: float
    row_offset: int
    row_len: int


def parse_lora_spec(spec: str) -> Tuple[str, float]:
    """Parse 'path/to/lora.safetensors[:strength]' (Windows drive-letter safe)."""
    if ":" in spec:
        head, tail = spec.rsplit(":", 1)
        try:
            return head, float(tail)
        except ValueError:
            pass
    return spec, 1.0


def _strip_known_prefix(k: str) -> str:
    for p in ("diffusion_model.", "model.diffusion_model.", "transformer."):
        if k.startswith(p):
            return k[len(p):]
    return k


def read_safetensors_metadata(path: str) -> Dict[str, str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.get("__metadata__") or {}
    return {str(k): str(v) for k, v in meta.items()}


def map_lora_entries_to_base_keys(
    base_weight_shapes: Dict[str, Tuple[int, ...]],
    lora_specs: Sequence[Tuple[str, float]],
) -> Tuple[Dict[str, List[LoraDeltaEntry]], List[str]]:
    """Map LoRA adapter modules onto base weight tensor names (incl. split q/k/v -> qkv)."""
    # Build stripped -> canonical base weight key map
    stripped_to_base: Dict[str, str] = {}
    for bk in base_weight_shapes:
        if bk.endswith(".weight"):
            stripped_to_base[_strip_known_prefix(bk[:-len(".weight")])] = bk

    mapped: Dict[str, List[LoraDeltaEntry]] = defaultdict(list)
    unmapped: List[str] = []

    for lpath, strength in lora_specs:
        if strength == 0.0:
            continue
        with safe_open(lpath, framework="pt", device="cpu") as lf:
            lkeys = set(lf.keys())
        down_keys = sorted(k for k in lkeys if k.endswith(".lora_down.weight") or k.endswith(".lora_A.weight"))
        for dk in down_keys:
            if dk.endswith(".lora_down.weight"):
                lpref = dk[:-len(".lora_down.weight")]
            else:
                lpref = dk[:-len(".lora_A.weight")]
            stem = _strip_known_prefix(lpref)
            # Direct match
            if stem in stripped_to_base:
                bk = stripped_to_base[stem]
                rows = int(base_weight_shapes[bk][0])
                mapped[bk].append(LoraDeltaEntry(lpath, lpref, strength, 0, rows))
                continue
            # FLUX.3 fused qkv split projection match (matches comfy/lora.py:352-359)
            matched_qkv = False
            for idx, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                suf = f".{proj}"
                if stem.endswith(suf):
                    qkv_stem = stem[:-len(suf)] + ".qkv"
                    if qkv_stem in stripped_to_base:
                        bk = stripped_to_base[qkv_stem]
                        third = int(base_weight_shapes[bk][0]) // 3
                        mapped[bk].append(LoraDeltaEntry(lpath, lpref, strength, idx * third, third))
                        matched_qkv = True
                        break
            if not matched_qkv:
                unmapped.append(f"{os.path.basename(lpath)}:{lpref}")
    return dict(mapped), unmapped


def _load_lora_ba_scale(
    lf,
    entry: LoraDeltaEntry,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    keys = set(lf.keys())
    if f"{entry.lora_prefix}.lora_down.weight" in keys:
        a = lf.get_tensor(f"{entry.lora_prefix}.lora_down.weight").to(device=device, dtype=torch.float32)
        b = lf.get_tensor(f"{entry.lora_prefix}.lora_up.weight").to(device=device, dtype=torch.float32)
    else:
        a = lf.get_tensor(f"{entry.lora_prefix}.lora_A.weight").to(device=device, dtype=torch.float32)
        b = lf.get_tensor(f"{entry.lora_prefix}.lora_B.weight").to(device=device, dtype=torch.float32)
    rank = int(a.shape[0])
    ak = f"{entry.lora_prefix}.alpha"
    alpha = float(lf.get_tensor(ak).item()) if ak in keys else float(rank)
    scale = entry.strength * (alpha / float(rank))
    return b, a, scale


def fold_loras_to_safetensors(
    base_path: str,
    lora_specs: Sequence[Tuple[str, float]],
    out_path: str,
    device: str = "cpu",
    verify_all_i8: bool = False,
    rounding: str = "stochastic",
) -> Dict[str, object]:
    """Fold one or more LoRAs into an INT8 ConvRot checkpoint (preserving exact schema)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    meta = read_safetensors_metadata(base_path)

    with safe_open(base_path, framework="pt", device="cpu") as bf:
        base_keys = list(bf.keys())
        base_shapes = {k: tuple(bf.get_slice(k).get_shape()) for k in base_keys}

        mapped, unmapped = map_lora_entries_to_base_keys(base_shapes, lora_specs)
        if unmapped:
            raise RuntimeError(f"Unmapped LoRA keys ({len(unmapped)}): {unmapped[:8]}")

        # Open LoRA files once
        lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
        out_tensors: Dict[str, torch.Tensor] = {}

        i8_folded = 0
        bf16_folded = 0
        delta_applied = 0
        rel_frob_errs: List[float] = []
        cos_sims: List[float] = []
        max_abs_errs: List[float] = []
        delta_rel_norms: List[float] = []

        skip_keys = set()
        for k in base_keys:
            if k in skip_keys:
                continue
            entries = mapped.get(k)
            if not entries:
                out_tensors[k] = bf.get_tensor(k)
                continue

            w_raw = bf.get_tensor(k)
            if w_raw.dtype == torch.int8:
                stem = k[:-len(".weight")]
                scale_key = f"{stem}.weight_scale"
                cq_key = f"{stem}.comfy_quant"
                scale_raw = bf.get_tensor(scale_key)
                cq_bytes = bytes(bf.get_tensor(cq_key).tolist())
                cq = json.loads(cq_bytes.decode("utf-8"))
                convrot = bool(cq.get("convrot", False))
                gsize = int(cq.get("convrot_groupsize", 256))
                per_row = scale_raw.ndim >= 1 and scale_raw.numel() == w_raw.shape[0]

                w_rot = w_raw.to(device=dev, dtype=torch.float32) * scale_raw.to(device=dev, dtype=torch.float32)
                delta_norm_sq = 0.0
                base_norm_sq = float(torch.sum(w_rot * w_rot).item())
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    a_eff = rotate_rows_regular_hadamard(a, gsize) if convrot else a
                    d_rot = (s * (b @ a_eff))
                    delta_norm_sq += float(torch.sum(d_rot * d_rot).item())
                    w_rot[e.row_offset:e.row_offset + e.row_len].add_(d_rot)
                    delta_applied += 1

                seed = _stable_key_seed(k) if rounding == "stochastic" else 0
                q_new, scale_new = quantize_int8_matching_ck(w_rot, per_row=per_row, stochastic_seed=seed)
                if verify_all_i8 or i8_folded < 8 or i8_folded % 24 == 0:
                    w_rec = q_new.to(torch.float32) * scale_new
                    # Orthogonal transform preserves Frobenius norm & inner products identically!
                    diff = w_rec - w_rot
                    nd = float(torch.linalg.vector_norm(diff).item())
                    nw = float(torch.linalg.vector_norm(w_rot).item())
                    nr = float(torch.linalg.vector_norm(w_rec).item())
                    rel_frob_errs.append(nd / max(nw, 1e-12))
                    cos_sims.append(float(torch.sum(w_rec * w_rot).item() / max(nw * nr, 1e-12)))
                    max_abs_errs.append(float(diff.abs().max().item()))
                    delta_rel_norms.append(math.sqrt(delta_norm_sq) / max(math.sqrt(base_norm_sq), 1e-12))

                out_tensors[k] = q_new.cpu().contiguous()
                out_tensors[scale_key] = scale_new.reshape(scale_raw.shape).to(torch.float32).cpu().contiguous()
                skip_keys.add(scale_key)
                i8_folded += 1
            else:
                orig_dtype = w_raw.dtype
                wf = w_raw.to(device=dev, dtype=torch.float32)
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
                    delta_applied += 1
                out_tensors[k] = wf.to(orig_dtype).cpu().contiguous()
                bf16_folded += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t_fold = time.perf_counter() - t0
    t_save0 = time.perf_counter()
    save_file(out_tensors, out_path, metadata=meta)
    t_save = time.perf_counter() - t_save0

    return {
        "base_path": base_path,
        "out_path": out_path,
        "loras": [{"path": p, "strength": s} for p, s in lora_specs],
        "i8_layers_folded": i8_folded,
        "bf16_layers_folded": bf16_folded,
        "lora_adapters_applied": delta_applied,
        "unmapped_count": len(unmapped),
        "verified_i8_layers": len(rel_frob_errs),
        "mean_i8_rel_frob_err": round(sum(rel_frob_errs) / max(len(rel_frob_errs), 1), 6),
        "max_i8_rel_frob_err": round(max(rel_frob_errs, default=0.0), 6),
        "min_i8_weight_cosine": round(min(cos_sims, default=1.0), 6),
        "mean_delta_rel_norm": round(sum(delta_rel_norms) / max(len(delta_rel_norms), 1), 6),
        "fold_compute_s": round(t_fold, 3),
        "save_disk_s": round(t_save, 3),
        "out_size_bytes": os.path.getsize(out_path),
    }


def fold_loras_inplace_comfy_model(
    model_patcher,
    lora_specs: Sequence[Tuple[str, float]],
    device: str = "cuda",
    rounding: str = "stochastic",
) -> Dict[str, object]:
    """Fold LoRAs DIRECTLY into a loaded ComfyUI ModelPatcher with ZERO disk copy!

    Mutates QuantizedTensor._qdata & _params.scale in-place and adds NO weight_function,
    preventing comfy/ops.py:476-481 from triggering per-step BF16 dequantization.
    """
    from comfy.quant_ops import QuantizedTensor
    from dataclasses import replace

    t0 = time.perf_counter()
    dev = torch.device(device)
    dm = model_patcher.model.diffusion_model
    params_map = dict(dm.named_parameters())
    base_shapes = {k: tuple(p.shape) for k, p in params_map.items()}
    mapped, unmapped = map_lora_entries_to_base_keys(base_shapes, lora_specs)
    if unmapped:
        raise RuntimeError(f"Unmapped LoRA keys ({len(unmapped)}): {unmapped[:8]}")

    lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
    i8_folded = 0
    bf16_folded = 0
    delta_applied = 0

    with torch.no_grad():
        for name, entries in mapped.items():
            param = params_map[name]
            t = param.data
            if isinstance(t, QuantizedTensor):
                lp = t._params
                qdata = t._qdata
                orig_dev = qdata.device
                scale_raw = lp.scale
                convrot = bool(getattr(lp, "convrot", False))
                gsize = int(getattr(lp, "convrot_groupsize", 256))
                per_row = scale_raw.ndim >= 1 and scale_raw.numel() == qdata.shape[0]

                w_rot = qdata.to(device=dev, dtype=torch.float32) * scale_raw.to(device=dev, dtype=torch.float32)
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    a_eff = rotate_rows_regular_hadamard(a, gsize) if convrot else a
                    w_rot[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a_eff))
                    delta_applied += 1
                seed = _stable_key_seed(name) if rounding == "stochastic" else 0
                q_new, scale_new = quantize_int8_matching_ck(w_rot, per_row=per_row, stochastic_seed=seed)
                t._qdata.copy_(q_new.to(device=orig_dev))
                new_scale = scale_new.reshape(scale_raw.shape).to(device=scale_raw.device, dtype=scale_raw.dtype)
                t._params = replace(lp, scale=new_scale)
                del w_rot, q_new, scale_new
                i8_folded += 1
            else:
                orig_dev = t.device
                orig_dtype = t.dtype
                wf = t.to(device=dev, dtype=torch.float32)
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
                    delta_applied += 1
                t.copy_(wf.to(device=orig_dev, dtype=orig_dtype))
                del wf
                bf16_folded += 1

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    return {
        "i8_layers_folded": i8_folded,
        "bf16_layers_folded": bf16_folded,
        "lora_adapters_applied": delta_applied,
        "inplace_fold_s": round(dt, 4),
    }


def _self_test_cpu() -> None:
    """Verify radix-4 regular Hadamard butterfly and algebraic LoRA fold identity on CPU."""
    torch.manual_seed(0)
    h = build_regular_hadamard(256, dtype=torch.float32)
    # 1. Symmetric & orthogonal: H == H^T and H @ H^T == I
    assert torch.allclose(h, h.T, atol=1e-7), "H_256 must be symmetric"
    assert torch.allclose(h @ h.T, torch.eye(256), atol=1e-6), "H_256 must be orthogonal"
    # 2. Match comfy_kitchen._build_hadamard if importable
    try:
        from comfy_kitchen.tensor.int8_utils import _build_hadamard as ck_h
        err_ck = (h - ck_h(256, dtype=torch.float32)).abs().max().item()
        assert err_ck == 0.0, f"Mismatch vs comfy_kitchen: {err_ck}"
    except ImportError:
        pass
    # 3. Radix-4 butterfly matches dense H_256 matmul
    x = torch.randn(7, 1024, dtype=torch.float32)
    y_mm = rotate_rows_regular_hadamard(x, 256)
    y_bf = fwht_regular_radix4(x, 256)
    err_bf = (y_mm - y_bf).abs().max().item()
    assert err_bf < 2e-6, f"Radix-4 butterfly error too high: {err_bf}"
    # 4. Algebraic LoRA fold equivalence: (W + s B A) x == (W_rot + s B (A H^T)) (x H)
    w = torch.randn(96, 512) * 0.04
    b = torch.randn(96, 16) * 0.02
    a = torch.randn(16, 512) * 0.02
    s = 1.0
    inp = torch.randn(4, 512)
    ref = inp @ (w + s * (b @ a)).T
    w_rot = rotate_rows_regular_hadamard(w, 256)
    a_rot = rotate_rows_regular_hadamard(a, 256)
    w_merged_rot = w_rot + s * (b @ a_rot)
    inp_rot = rotate_rows_regular_hadamard(inp, 256)  # H^T == H
    got = inp_rot @ w_merged_rot.T
    err_alg = (ref - got).abs().max().item()
    assert err_alg < 1e-5, f"Algebraic fold mismatch: {err_alg}"
    # 5. Re-quantized INT8 error
    q_w, sc_w = quantize_int8_matching_ck(w_merged_rot, per_row=True)
    got_q = inp_rot @ (q_w.float() * sc_w).T
    cos_q = torch.nn.functional.cosine_similarity(ref.flatten(), got_q.flatten(), dim=0).item()
    print(f"SELFTEST PASS: err_bf={err_bf:.2e}, err_alg={err_alg:.2e}, int8_out_cos={cos_q:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fold LoRAs into INT8 ConvRot FLUX.2/FLUX.3 checkpoints.")
    ap.add_argument("--selftest", action="store_true", help="Run CPU mathematical self-test and exit.")
    ap.add_argument("--base", type=str, help="Path to read-only base INT8 ConvRot .safetensors")
    ap.add_argument("--lora", action="append", default=[], help="LoRA spec path[:strength] (repeatable)")
    ap.add_argument("--out", type=str, help="Output .safetensors path (e.g. ~/.cache/ferrite-dit/...)")
    ap.add_argument("--device", type=str, default="cpu", help="Compute device (cpu or cuda)")
    ap.add_argument("--verify-all", action="store_true", help="Verify reconstruction error on all I8 layers")
    ap.add_argument("--rounding", type=str, default="stochastic", choices=["nearest", "stochastic"],
                    help="Rounding mode (stochastic avoids vanishing small LoRA deltas!)")
    args = ap.parse_args()

    if args.selftest:
        _self_test_cpu()
        return

    if not args.base or not args.out or not args.lora:
        ap.error("--base, --out, and at least one --lora are required (or use --selftest)")

    specs = [parse_lora_spec(s) for s in args.lora]
    stats = fold_loras_to_safetensors(
        args.base,
        specs,
        args.out,
        device=args.device,
        verify_all_i8=args.verify_all,
        rounding=args.rounding,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
