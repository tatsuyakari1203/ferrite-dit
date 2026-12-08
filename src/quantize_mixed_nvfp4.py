"""Mixed-Precision SmoothQuant + Native NVFP4 (W4A4 E2M1 + UE4M3 g16) Re-Quantizer.

Converts an INT8 ConvRot FLUX.3 or FLUX.2 Klein 9B `.safetensors` checkpoint (READ-ONLY!)
into a standalone Ferrite-DiT `.safetensors` targeting Blackwell `sm_120` (RTX 5060 Ti / PRO 5000).

Key design (real-silicon verified in Phase E/F):
  - **NO FWHT-256 rotation on NVFP4 layers!** Un-rotates INT8 ConvRot weights back to raw space
    (`W_raw = FWHT256(q_w * s_w)`) offline so NVFP4's 16-element `UE4M3` micro-blocks isolate
    per-channel outliers natively instead of smearing them across 16 groups.
  - **Offline SmoothQuant migration (`alpha` tunable):**
      `s_j = clamp(act_max[j]^alpha / w_max[j]^(1 - alpha), 1/clip, clip)`
    Absorbs `W_smooth = W_raw * s_j` offline into `qdata_nvfp4 + bscale_nvfp4 + tscale_nvfp4`,
    and stores `smooth_inv = 1 / s_j` (BF16 `[K]`).
  - **Joint `qkv + mlp_in` SmoothQuant scale:** Shares ONE `smooth_inv` vector between `qkv` and
    `mlp_in` (which both consume identical `AdaLN(x)`), letting the C++ engine run
    `AdaLN -> Smooth -> NVFP4` ONLY ONCE per block!
  - Uses `libferrite_dit.so`'s exact `fdit_nvfp4_quant_bf16` (CUDA_R_4F_E2M1 lo=even/hi=odd +
    cuBLASLt `32x4x4` swizzled `UE4M3` scales) for 100% bit-exact C++ runtime parity.
  - Preserves boundary blocks in full `INT8 ConvRot` + all `BF16` modulation/norm/head tensors.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _load_fdit_lib() -> ctypes.CDLL:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.fdit_cuda_ext import load_lib

    return load_lib()


def _read_meta(path: str) -> Dict[str, str]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}


def _detect_num_single_blocks(keys: List[str], is_flux2: bool) -> int:
    """Auto-detect single_blocks count from checkpoint keys (4B=20, 9B=24, F3=28, 32B dev=48)."""
    max_idx = -1
    pat = re.compile(r"(?:^|\.)single_blocks\.(\d+)\.")
    for k in keys:
        m = pat.search(k)
        if m is not None:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    if max_idx >= 0:
        return max_idx + 1
    return 24 if is_flux2 else 28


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

    Only modulated main blocks (`layers.N.`) are NVFP4/W4A8 candidates; the unmodulated
    `context_refiner.N.` and the 2 `noise_refiner.N.` refiners stay BF16/INT8."""
    ks = _strip_comfy_prefix(weight_key)
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", ks)
    return int(m.group(1)) if m is not None else None


def _is_block_linear_weight(weight_key: str, is_flux2: bool, arch: str = "flux3") -> bool:
    """Return True if `weight_key` is a transformer block 2D Linear weight (eligible for INT8 ConvRot / NVFP4).

    Z-Image S3-DiT: only the 30 modulated `layers.N.` blocks qualify (qkv / to_out /
    ffn.w1,w2,w3); adaLN_modulation, norms, embedders and refiners are excluded."""
    if not weight_key.endswith(".weight"):
        return False
    if any(p in weight_key for p in (
        "txt_in.", "final_layer.", "emb_in.", "img_in.", "time_in.",
        "guidance_in.", "vector_in.", "modulation.", ".norm.",
    )):
        return False
    if arch == "zimage":
        ks = _strip_comfy_prefix(weight_key)
        if _zimage_block_index(ks) is None:
            return False
        return any(s in ks for s in ("attn.qkv.weight", "attn.to_q.weight", "attn.to_k.weight",
                                     "attn.to_v.weight", "attn.to_out.weight", "attn.to_out.0.weight",
                                     "attn.out.weight",
                                     "attention.qkv.weight", "attention.to_q.weight", "attention.to_k.weight",
                                     "attention.to_v.weight", "attention.to_out.weight", "attention.to_out.0.weight",
                                     "attention.out.weight",
                                     "ffn.w1.weight", "ffn.w2.weight", "ffn.w3.weight",
                                     "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight",
                                     "ffn.net.0.proj.weight", "ffn.net.2.weight",
                                     "feed_forward.net.0.proj.weight", "feed_forward.net.2.weight"))
    if is_flux2:
        return ("double_blocks." in weight_key) or ("single_blocks." in weight_key)
    return ("content_mode_blocks." in weight_key) or ("single_blocks." in weight_key)


_COMFY_QUANT_CONVROT_256 = (
    b'{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'
)


def _quant_int8_convrot_cuda(
    lib: ctypes.CDLL, w_f32: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotate [N, K] raw CUDA F32 weight via Regular FWHT-256 and quantize rowwise symmetric INT8."""
    assert w_f32.is_cuda and w_f32.dtype == torch.float32 and w_f32.is_contiguous()
    _unrotate_fwht256_inplace(lib, w_f32)  # H_256 is symmetric orthogonal: H_256 == H_256^-1
    scale = w_f32.abs().amax(dim=1, keepdim=True).div(127.0).clamp_(min=1e-12).to(torch.float32)
    q = torch.round(w_f32 / scale).clamp_(-127.0, 127.0).to(torch.int8)
    cq = torch.frombuffer(bytearray(_COMFY_QUANT_CONVROT_256), dtype=torch.uint8).clone()
    return q.cpu(), scale.cpu(), cq


def _is_sensitive_layer(
    weight_key: str,
    profile: str,
    is_flux2: bool,
    num_single: Optional[int] = None,
    arch: str = "flux3",
    num_layers: Optional[int] = None,
) -> bool:
    """Return True if this block linear layer should STAY in full INT8 ConvRot.

    Supports arbitrary single_blocks depth (`FLUX.2 [klein] 4B`: 5d/20s,
    `FLUX.2 [klein] 9B` / `9B KV`: 8d/24s, `FLUX.2 [dev] 32B`: 8d/48s,
    `FLUX.3`: 5d/28s) by protecting `single_blocks.0.` and `single_blocks.{ns-1}.`.
    """
    if profile == "int8_convrot":
        return True
    if profile == "all_nvfp4":
        return False
    # Never touch embedding / output / guidance heads
    if any(p in weight_key for p in (
        "txt_in.", "final_layer.", "emb_in.", "img_in.", "time_in.", "guidance_in.", "vector_in.",
    )):
        return True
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
    ns = num_single if (num_single is not None and num_single > 0) else (24 if is_flux2 else 28)
    last_s = f"single_blocks.{ns - 1}."
    prev_s = f"single_blocks.{max(0, ns - 2)}."
    if is_flux2:
        if any(p in weight_key for p in ("double_blocks.0.", "single_blocks.0.", last_s)):
            return True
        if profile == "balanced":
            return False
        if profile == "mid_hq":
            # Keep first 2 double, first 2 & last 2 single blocks + txt streams in INT8
            if any(p in weight_key for p in (
                "double_blocks.1.", "single_blocks.1.", prev_s,
                ".txt_attn.", ".txt_mlp.",
            )):
                return True
            return False
        if profile == "single_only":
            return "single_blocks." not in weight_key
    else:
        if any(p in weight_key for p in (
            "content_mode_blocks.image.0.",
            "content_mode_blocks.image_cond.0.",
            "single_blocks.0.",
            last_s,
        )):
            return True
        if profile == "balanced":
            return False
        if profile == "mid_hq":
            # Keep early image/txt + 2 boundary single blocks at each end in INT8
            if "single_blocks." not in weight_key:
                return True
            if any(p in weight_key for p in ("single_blocks.1.", prev_s)):
                return True
            return False
        if profile == "mid_104":
            # All interior single_blocks.1..(ns-2) NVFP4, keep early image/txt in INT8
            return "single_blocks." not in weight_key
    raise ValueError(f"Unknown profile: {profile}")


def _unrotate_fwht256_inplace(lib: ctypes.CDLL, w_f32: torch.Tensor) -> torch.Tensor:
    """In-place Regular FWHT-256 on [N, K] contiguous CUDA F32 (H_256^-1 == H_256!)."""
    assert w_f32.is_cuda and w_f32.dtype == torch.float32 and w_f32.is_contiguous()
    N, K = w_f32.shape
    assert K % 256 == 0
    st = torch.cuda.current_stream().cuda_stream
    rc = lib.fdit_fwht256_f32(w_f32.data_ptr(), w_f32.data_ptr(), N, K, st)
    if rc != 0:
        raise RuntimeError(f"fdit_fwht256_f32 failed rc={rc}")
    return w_f32


def _quant_nvfp4_cuda(
    lib: ctypes.CDLL, w_bf16: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] CUDA BF16 -> (qdata[N, K/2] U8, bscale[pad128(N), K/16] U8, tscale[1] F32)."""
    assert w_bf16.is_cuda and w_bf16.dtype == torch.bfloat16 and w_bf16.is_contiguous()
    N, K = w_bf16.shape
    assert (N % 16) == 0 and (K % 64) == 0
    bs_bytes = lib.fdit_nvfp4_bscale_bytes(N, K)
    pad_n = ((N + 127) // 128) * 128
    pad_c = ((K // 16 + 3) // 4) * 4
    assert bs_bytes == pad_n * pad_c
    qd = torch.empty((N, K // 2), dtype=torch.uint8, device=w_bf16.device)
    bs = torch.empty((pad_n, pad_c), dtype=torch.uint8, device=w_bf16.device)
    ts = torch.empty((1,), dtype=torch.float32, device=w_bf16.device)
    st = torch.cuda.current_stream().cuda_stream
    rc = lib.fdit_nvfp4_quant_bf16(
        w_bf16.data_ptr(), 0, qd.data_ptr(), bs.data_ptr(), ts.data_ptr(), N, K, st
    )
    if rc != 0:
        raise RuntimeError(f"fdit_nvfp4_quant_bf16 failed rc={rc}")
    return qd, bs, ts


def calibrate_act_max_comfy(
    src_path: str,
    cond_path: str,
    noise_path: str,
    out_calib_path: str,
    steps: int = 4,
    is_flux2: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collect per-input-channel raw activation max(|X_j|) via forward pre-hooks on 4 real steps."""
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd

    t0 = time.perf_counter()
    mp = comfy.sd.load_diffusion_model(src_path)
    dm = mp.model.diffusion_model

    act_max: Dict[str, torch.Tensor] = {}
    hooks = []
    saved_ff: List[Tuple[torch.nn.Module, Optional[bool]]] = []

    def _make_hook(stem: str):
        def _pre(_mod, inputs):
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            cur = x.detach().abs().amax(dim=tuple(range(x.ndim - 1))).to(torch.float32)
            cur = torch.where(torch.isfinite(cur), cur, torch.zeros_like(cur))
            prev = act_max.get(stem)
            if prev is None:
                act_max[stem] = cur
            else:
                torch.maximum(prev, cur, out=prev)
        return _pre

    for name, mod in dm.named_modules():
        if isinstance(mod, torch.nn.Linear) or (hasattr(mod, "in_features") and hasattr(mod, "out_features")):
            if hasattr(mod, "comfy_force_forward"):
                saved_ff.append((mod, getattr(mod, "comfy_force_forward")))
                mod.comfy_force_forward = True
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))
    mm.load_models_gpu([mp])

    cond_obj = torch.load(cond_path, map_location="cpu", weights_only=False)
    noise = torch.load(noise_path, map_location="cpu", weights_only=True)
    if isinstance(cond_obj, dict):
        pos = cond_obj.get("pos") or cond_obj.get("positive")
        neg = cond_obj.get("neg") or cond_obj.get("negative")
        if neg is None:
            neg = [[torch.zeros_like(pos[0][0]), dict(pos[0][1])]]
    else:
        pos = cond_obj
        neg = [[torch.zeros_like(pos[0][0]), dict(pos[0][1])]]

    # Sample with cfg=1.0 (distilled 4-step) using exact ComfyUI sampler
    latent_in = torch.zeros_like(noise)
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    if not is_flux2:
        # Match FLUX.3 / Flux2 shifted schedule (simple flow matching works great for calibration!)
        pass
    try:
        with torch.inference_mode():
            comfy.sample.sample(
                mp, noise, steps, 1.0, "euler", "simple", pos, neg, latent_in,
                disable_noise=False, force_full_denoise=True, disable_pbar=True, seed=42
            )
    finally:
        for h in hooks:
            h.remove()
        for mod, old in saved_ff:
            mod.comfy_force_forward = old
        mm.unload_all_models()
        mm.soft_empty_cache()

    if not act_max:
        raise RuntimeError(f"Calibration captured 0 Linear layers on {src_path}!")

    cpu_dict = {k: v.cpu() for k, v in act_max.items()}
    os.makedirs(os.path.dirname(out_calib_path), exist_ok=True)
    torch.save(cpu_dict, out_calib_path)
    print(f"[CALIB] Captured {len(cpu_dict)} Linear act_max vectors in {time.perf_counter()-t0:.2f}s -> {out_calib_path}")
    return cpu_dict


def _shared_pair_partner(stem: str, is_flux2: bool) -> Optional[str]:
    """Return partner stem that consumes the identical AdaLN(x) input for joint smooth_inv.
    In FLUX.3, `.qkv` and `.mlp_in` share ONE AdaLN(x). In FLUX.2, DoubleStreamBlock uses separate
    mod1/mod2 AdaLNs, while SingleStreamBlock already packs qkv+mlp into a single `linear1`."""
    if is_flux2:
        return None
    if stem.endswith(".qkv"):
        return stem[:-len(".qkv")] + ".mlp_in"
    if stem.endswith(".mlp_in"):
        return stem[:-len(".mlp_in")] + ".qkv"
    return None


def compute_fixed_point_smooth_g16(
    act: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.5,
    clip: float = 16.0,
    iters: int = 8,
    damping: float = 0.5,
) -> torch.Tensor:
    """Fixed-Point Smoothing for group-wise quantization over g16 NVFP4 UE4M3 micro-blocks.

    Implements the fixed-point iteration of arXiv:2612.05140 (Fixed-Point Smoothing for
    Group-Wise Quantization) directly on the 16-channel NVFP4 `UE4M3` micro-block layout
    (`g16`, groups along K). The per-group surrogate error
        E_g(lam) = A_g * S_w + B_g * S_x
    (dominant-channel energy terms A/B weighted by the total smoothed second moments S_x/S_w)
    is minimized by a damped log-domain fixed-point map; the BEST iterate per group across
    t = 0..iters is tracked so no group can regress versus its `g16_rms` initialization.

    Args:
      act:    [K] or [T, K] activation statistics (calibration rows).
      weight: [K] or [N, K] weight matrix (PyTorch Linear layout, grouped along K).
      alpha:  migration strength; `alpha <= 0.0` returns exact ones (raw NVFP4).
      clip:   scale clamp bound [1/clip, clip] (floored at 1.0).
      iters:  number of fixed-point updates (iterates t = 0..iters are scored).
      damping: log-domain damping exponent in [0.05, 1.0].

    Returns:
      [K] float32 smoothing scale with per-g16-group geometric mean == 1.
    """
    if act.dim() > 2:
        act = act.reshape(-1, act.shape[-1])
    if weight.dim() > 2:
        weight = weight.reshape(-1, weight.shape[-1])
    if act.dim() == 1:
        act = act.unsqueeze(0)      # [K] -> [1, K]
    if weight.dim() == 1:
        weight = weight.unsqueeze(0)  # [K] -> [1, K]

    T, K = act.shape
    N, Kw = weight.shape
    if K == 0 or Kw == 0 or K % 16 != 0 or Kw % 16 != 0 or K != Kw:
        raise ValueError(
            "compute_fixed_point_smooth_g16 requires K > 0 and K % 16 == 0 with matching K "
            f"(got act={tuple(act.shape)}, weight={tuple(weight.shape)})"
        )

    device = weight.device
    if alpha <= 0.0:
        return torch.ones(K, dtype=torch.float32, device=device)

    clip = max(float(clip), 1.0)
    damping = min(max(float(damping), 0.05), 1.0)
    iters = max(int(iters), 0)

    act = act.to(device=device, dtype=torch.float32)
    weight = weight.to(device=device, dtype=torch.float32)
    # Sanitize non-finite entries to 0.0 (NaN / +-Inf must never poison the iteration).
    act = torch.where(torch.isfinite(act), act, torch.zeros_like(act))
    weight = torch.where(torch.isfinite(weight), weight, torch.zeros_like(weight))

    G = K // 16

    # --- Init lam [G, 16] from the g16_rms equalizer on channel RMS stats ---
    a_ch = act.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    w_ch = weight.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    ag = a_ch.view(G, 16)
    wg = w_ch.view(G, 16)
    a_rel = ag / torch.exp(torch.log(ag).mean(dim=-1, keepdim=True))
    w_rel = wg / torch.exp(torch.log(wg).mean(dim=-1, keepdim=True))
    lam = (a_rel / w_rel).pow(alpha * 0.5).clamp(min=1.0 / clip, max=clip)
    lam = (lam / torch.exp(torch.log(lam).mean(dim=-1, keepdim=True))).clamp(min=1.0 / clip, max=clip)

    X_abs = act.abs().view(T, G, 16)
    W_abs = weight.abs().view(N, G, 16)
    X_sq = X_abs * X_abs
    W_sq = W_abs * W_abs
    mu = X_sq.sum(dim=0)   # [G, 16] total activation energy per channel
    nu = W_sq.sum(dim=0)   # [G, 16] total weight energy per channel

    # Zero-energy groups (all-zero act OR all-zero weight columns) stay exactly lam == 1.0.
    zero_energy = ((mu.sum(dim=-1) == 0.0) | (nu.sum(dim=-1) == 0.0)).view(G, 1)

    eps = 1e-12
    best_lam = lam.clone()
    best_E = torch.full((G,), float("inf"), device=device, dtype=torch.float32)

    for t in range(iters + 1):
        lam_sq = lam * lam
        # Dominant channels under smoothing: act/s uses x/lam ranking, W*s uses w*lam ranking.
        ix = (X_abs / lam.unsqueeze(0)).argmax(dim=-1)   # [T, G]
        iw = (W_abs * lam.unsqueeze(0)).argmax(dim=-1)   # [N, G]
        idx_x = ix.unsqueeze(-1)                          # [T, G, 1]
        idx_w = iw.unsqueeze(-1)                          # [N, G, 1]
        c = torch.zeros((T, G, 16), device=device, dtype=torch.float32)
        c.scatter_add_(-1, idx_x, X_sq.gather(-1, idx_x))
        c = c.sum(dim=0)                                  # [G, 16] dominant-channel act energy
        d = torch.zeros((N, G, 16), device=device, dtype=torch.float32)
        d.scatter_add_(-1, idx_w, W_sq.gather(-1, idx_w))
        d = d.sum(dim=0)                                  # [G, 16] dominant-channel weight energy

        A_g = (c / lam_sq).sum(dim=-1, keepdim=True)      # [G, 1]
        B_g = (d * lam_sq).sum(dim=-1, keepdim=True)
        S_x = (mu / lam_sq).sum(dim=-1, keepdim=True)
        S_w = (nu * lam_sq).sum(dim=-1, keepdim=True)

        E_g = (A_g * S_w + B_g * S_x).flatten()           # [G] surrogate error of current lam
        better = torch.isfinite(E_g) & (E_g < best_E) & ~zero_energy.view(-1)
        best_E = torch.where(better, E_g, best_E)
        best_lam = torch.where(better.unsqueeze(-1), lam, best_lam)

        if t == iters:
            break
        # Fixed-point map F and damped log-domain update.
        F = ((mu * B_g + c * S_w + eps) / (nu * A_g + d * S_x + eps)).pow(0.25)
        F = torch.where(torch.isfinite(F), F, torch.ones_like(F))
        lam_new = lam.pow(1.0 - damping) * F.pow(damping)
        lam_new = lam_new / torch.exp(torch.log(lam_new.clamp(min=1e-8)).mean(dim=-1, keepdim=True))
        lam_new = lam_new.clamp(min=1.0 / clip, max=clip)
        lam_new = torch.where(zero_energy, torch.ones_like(lam_new), lam_new)
        lam = lam_new

    best_lam = torch.where(zero_energy, torch.ones_like(best_lam), best_lam)
    out = best_lam.flatten()
    out = torch.where(torch.isfinite(out), out, torch.ones_like(out))
    return out


def _compute_smooth_scale(
    act_stat: torch.Tensor,
    w_stat: torch.Tensor,
    alpha: float,
    clip: float = 16.0,
    mode: str = "g16_rms",
    w_mat: Optional[torch.Tensor] = None,
    act_mat: Optional[torch.Tensor] = None,
    fp_iters: int = 8,
    fp_damping: float = 0.5,
) -> torch.Tensor:
    """Compute SmoothQuant channel scale `s_j` (weight multiplied by `s_j`, activation divided by `s_j`).

    Modes:
      - `g16_rms` (default for NVFP4!): symmetric damped equalization `s = (a / w)^(alpha * 0.5)`
        normalized by the geometric mean INSIDE each 16-element micro-block (`g16`) so global
        `tensor_scale_w` and neighboring `UE4M3` block scales are NEVER distorted!
        `alpha=0.0` smoothly reduces to `s=1.0` (exact raw NVFP4).
      - `g16_fp`: Fixed-Point Smoothing (arXiv:2612.05140) over the g16 UE4M3 micro-blocks;
        calls `compute_fixed_point_smooth_g16(act_mat or act_stat, w_mat or w_stat, ...)`.
      - `global_max`: classic W8A8 SmoothQuant `s = a^alpha / w^(1 - alpha)`, global gmean=1.
    """
    if mode == "g16_fp":
        a_in = act_mat if act_mat is not None else act_stat
        w_in = w_mat if w_mat is not None else w_stat
        return compute_fixed_point_smooth_g16(
            a_in, w_in, alpha=alpha, clip=clip, iters=fp_iters, damping=fp_damping
        )
    a = act_stat.float().clamp(min=1e-4)
    w = w_stat.float().clamp(min=1e-4)
    if mode == "g16_rms":
        ag = a.view(-1, 16)
        wg = w.view(-1, 16)
        # Intra-g16 relative ratio (channels only compete against the other 15 in their g16 tile!)
        a_rel = ag / torch.exp(torch.log(ag).mean(dim=-1, keepdim=True))
        w_rel = wg / torch.exp(torch.log(wg).mean(dim=-1, keepdim=True))
        s = (a_rel / w_rel).pow(alpha * 0.5).clamp(min=1.0 / clip, max=clip)
        s = (s / torch.exp(torch.log(s).mean(dim=-1, keepdim=True))).clamp(min=1.0 / clip, max=clip)
        s = s.flatten()
    else:
        s = (a.pow(alpha)) / (w.pow(1.0 - alpha))
        gm = torch.exp(torch.log(s.clamp(min=1e-6, max=1e6)).mean())
        s = (s / gm).clamp(min=1.0 / clip, max=clip)
    s = torch.where(torch.isfinite(s), s, torch.ones_like(s))
    return s


def convert_int8_to_mixed_nvfp4(
    src_path: str,
    out_path: str,
    profile: str = "balanced",
    alpha: float = 0.50,
    clip: float = 4.0,
    smooth_mode: str = "g16_rms",
    calib_path: Optional[str] = None,
    device: str = "cuda",
) -> Dict[str, object]:
    """Convert an INT8 ConvRot FLUX.3 / FLUX.2 Klein 9B checkpoint to SmoothQuant NVFP4."""
    t0 = time.perf_counter()
    lib = _load_fdit_lib()
    dev = torch.device(device)
    meta = _read_meta(src_path)
    calib: Dict[str, torch.Tensor] = {}
    if calib_path and alpha > 0.0:
        calib = torch.load(calib_path, map_location="cpu", weights_only=True)

    out_tensors: Dict[str, torch.Tensor] = {}
    n_fp4 = 0
    n_i8 = 0
    n_bf16 = 0
    bytes_before_i8 = 0
    bytes_after_fp4 = 0

    with safe_open(src_path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        key_set = set(keys)
        arch = _detect_arch(keys)
        is_flux2 = arch == "flux2"
        num_single = _detect_num_single_blocks(keys, is_flux2)
        zlayer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.")
        num_zlayers = 0
        for k in keys:
            m = zlayer_pat.search(_strip_comfy_prefix(k))
            if m is not None:
                num_zlayers = max(num_zlayers, int(m.group(1)) + 1)

        # Identify block linear stems: supports BOTH INT8 ConvRot and direct BF16/F16/F32 checkpoints!
        fp4_stems = set()
        bf16_to_i8_stems = set()
        stem_is_i8: Dict[str, bool] = {}
        for k in keys:
            if not k.endswith(".weight"):
                continue
            sl = sf.get_slice(k)
            dt = sl.get_dtype()
            shape = sl.get_shape()
            stem = k[:-len(".weight")]
            if dt == "I8" and (stem + ".weight_scale") in key_set:
                stem_is_i8[stem] = True
                if not _is_sensitive_layer(k, profile, is_flux2, num_single=num_single,
                                           arch=arch, num_layers=num_zlayers):
                    fp4_stems.add(stem)
            elif dt in ("BF16", "F16", "F32") and len(shape) == 2 and _is_block_linear_weight(k, is_flux2, arch=arch):
                if (shape[1] % 256) != 0 or (shape[0] % 16) != 0:
                    continue
                stem_is_i8[stem] = False
                if _is_sensitive_layer(k, profile, is_flux2, num_single=num_single,
                                       arch=arch, num_layers=num_zlayers):
                    bf16_to_i8_stems.add(stem)
                else:
                    fp4_stems.add(stem)

        # Load raw (un-rotated) F32 weight: un-rotates I8 ConvRot or reads BF16/F16/F32 directly (0 double-quant!).
        def _load_unrotated_f32(stem: str) -> torch.Tensor:
            if stem_is_i8.get(stem, True):
                w = sf.get_tensor(stem + ".weight").to(dev, dtype=torch.float32)
                sw = sf.get_tensor(stem + ".weight_scale").to(dev, dtype=torch.float32).reshape(-1, 1)
                w.mul_(sw)
                return _unrotate_fwht256_inplace(lib, w.contiguous())
            return sf.get_tensor(stem + ".weight").to(dev, dtype=torch.float32).contiguous()

        wmax_cache: Dict[str, torch.Tensor] = {}
        smooth_cache: Dict[str, torch.Tensor] = {}

        if alpha > 0.0 and calib:
            for stem in sorted(fp4_stems):
                partner = _shared_pair_partner(stem, is_flux2)
                if stem in smooth_cache:
                    continue
                if stem not in calib and (partner is None or partner not in calib):
                    continue
                w = _load_unrotated_f32(stem)
                fp_mode = smooth_mode == "g16_fp"
                wm: Optional[torch.Tensor] = None
                w_mat: Optional[torch.Tensor] = None
                if fp_mode:
                    # Fixed-Point Smoothing needs the FULL weight matrix (grouped along K),
                    # not just per-channel stats -> keep `w` alive until the solver ran.
                    w_mat = w
                else:
                    wm = w.pow(2).mean(dim=0).sqrt() if smooth_mode == "g16_rms" else w.abs().amax(dim=0)
                    del w
                if partner and partner in fp4_stems:
                    wp = _load_unrotated_f32(partner)
                    if fp_mode:
                        # Shared AdaLN partner: solve over the stacked [N + N_p, K] weight.
                        w_mat = torch.cat([w_mat, wp], dim=0)
                        del wp
                        del w  # cat copied the data; drop the redundant reference immediately
                    else:
                        wmp = wp.pow(2).mean(dim=0).sqrt() if smooth_mode == "g16_rms" else wp.abs().amax(dim=0)
                        torch.maximum(wm, wmp, out=wm)
                        del wp
                    am = calib.get(stem, calib.get(partner)).to(dev)
                    if partner in calib and stem in calib:
                        am = torch.maximum(calib[stem].to(dev), calib[partner].to(dev))
                    s = _compute_smooth_scale(am, wm if wm is not None else am, alpha=alpha, clip=clip, mode=smooth_mode, w_mat=w_mat).cpu()
                    smooth_cache[stem] = s
                    smooth_cache[partner] = s
                else:
                    am = calib[stem].to(dev)
                    smooth_cache[stem] = _compute_smooth_scale(am, wm if wm is not None else am, alpha=alpha, clip=clip, mode=smooth_mode, w_mat=w_mat).cpu()
                w_mat = None  # free the full-weight reference immediately after the solver ran
                w = None

        skip_scales = {s + ".weight_scale" for s in fp4_stems}
        skip_qcfg = {s + ".comfy_quant" for s in fp4_stems}

        for k in keys:
            if k in skip_scales or k in skip_qcfg:
                continue
            if not k.endswith(".weight"):
                out_tensors[k] = sf.get_tensor(k)
                continue
            stem = k[:-len(".weight")]
            if stem in bf16_to_i8_stems:
                w_f32 = sf.get_tensor(k).to(dev, dtype=torch.float32).contiguous()
                q_cpu, sc_cpu, cq_cpu = _quant_int8_convrot_cuda(lib, w_f32)
                del w_f32
                out_tensors[k] = q_cpu
                out_tensors[stem + ".weight_scale"] = sc_cpu
                out_tensors[stem + ".comfy_quant"] = cq_cpu
                n_i8 += 1
                continue
            if stem not in fp4_stems:
                t = sf.get_tensor(k)
                out_tensors[k] = t
                if t.dtype == torch.int8:
                    n_i8 += 1
                else:
                    n_bf16 += 1
                continue

            w_f32 = _load_unrotated_f32(stem)
            N, K = w_f32.shape
            bytes_before_i8 += N * K + N * 4
            s_cpu = smooth_cache.get(stem)
            if s_cpu is not None:
                s_dev = s_cpu.to(dev, dtype=torch.float32)
                # Quantize inv_s to BF16 first, then multiply W by exact 1/bf16(inv_s) to zero rounding bias!
                inv_s_bf16 = (1.0 / s_dev).to(torch.bfloat16)
                exact_s = (1.0 / inv_s_bf16.float().clamp(min=1e-6))
                w_f32.mul_(exact_s[None, :])
                out_tensors[stem + ".smooth_inv"] = inv_s_bf16.cpu()
                bytes_after_fp4 += K * 2
            w_bf16 = w_f32.to(torch.bfloat16).contiguous()
            del w_f32
            qd, bs, ts = _quant_nvfp4_cuda(lib, w_bf16)
            del w_bf16
            out_tensors[stem + ".qdata_nvfp4"] = qd.cpu()
            out_tensors[stem + ".bscale_nvfp4"] = bs.cpu()
            out_tensors[stem + ".tscale_nvfp4"] = ts.cpu()
            bytes_after_fp4 += qd.numel() + bs.numel() + 4
            n_fp4 += 1

    torch.cuda.synchronize()
    meta["ferrite_dit_format"] = (
        "int8_convrot_fwht256" if profile == "int8_convrot" else "mixed_nvfp4_e2m1_ue4m3_g16"
    )
    meta["ferrite_dit_profile"] = profile
    meta["ferrite_dit_smooth_alpha"] = f"{alpha:.3f}"
    meta["ferrite_dit_smooth_mode"] = smooth_mode
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(out_tensors, out_path, metadata=meta)
    dt = time.perf_counter() - t0
    sz_gib = os.path.getsize(out_path) / (1024 ** 3)
    stats = {
        "out": out_path,
        "arch": {"zimage": "Z-Image S3-DiT", "flux2": "FLUX.2"}.get(arch, "FLUX.3"),
        "profile": profile,
        "alpha": alpha,
        "n_nvfp4": n_fp4,
        "n_smooth": len(smooth_cache),
        "n_kept_i8": n_i8,
        "n_bf16": n_bf16,
        "i8_mib": round(bytes_before_i8 / 1048576.0, 1),
        "fp4_mib": round(bytes_after_fp4 / 1048576.0, 1),
        "file_gib": round(sz_gib, 3),
        "wall_s": round(dt, 2),
    }
    print(f"[EXPORT] {stats}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Export SmoothQuant mixed NVFP4 .safetensors for Ferrite-DiT.")
    ap.add_argument("--src", required=True, help="Source INT8 ConvRot or BF16/F16/F32 .safetensors (read-only)")
    ap.add_argument("--out", help="Output mixed NVFP4 (or INT8 ConvRot) .safetensors")
    ap.add_argument(
        "--profile", default="balanced",
        choices=["balanced", "mid_hq", "mid_104", "single_only", "all_nvfp4", "int8_convrot"],
    )
    ap.add_argument("--alpha", type=float, default=0.50, help="SmoothQuant migration strength (0.0 = raw NVFP4)")
    ap.add_argument("--clip", type=float, default=4.0, help="Max SmoothQuant scale clamp [1/clip, clip]")
    ap.add_argument("--smooth-mode", default="g16_rms", choices=["g16_rms", "g16_fp", "global_max"])
    ap.add_argument("--calib", help="Path to cached act_max .pt file (load or save)")
    ap.add_argument("--run-calib", action="store_true", help="Run 4-step ComfyUI activation calibration first")
    ap.add_argument("--cond", help="Cached conditioning .pt for --run-calib")
    ap.add_argument("--noise", help="Cached noise .pt for --run-calib")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--flux2", action="store_true")
    args = ap.parse_args()

    if args.run_calib:
        assert args.calib and args.cond and args.noise, "--run-calib needs --calib, --cond, --noise"
        calibrate_act_max_comfy(args.src, args.cond, args.noise, args.calib, steps=args.steps, is_flux2=args.flux2)
    if args.out:
        convert_int8_to_mixed_nvfp4(
            args.src, args.out, profile=args.profile, alpha=args.alpha, clip=args.clip,
            smooth_mode=args.smooth_mode, calib_path=args.calib
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
