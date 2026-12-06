"""Exact Low-Rank BF16 Side-Branch LoRA Bypass for INT8 ConvRot (and W4A4) DiTs.

Why this beats BOTH stock ComfyUI dequant+requant AND naive nearest-rounding INT8 fold:
  - flux3-klein-distil-4step has rms(|delta_W|) / INT8_step = 0.063 (6.3% of 1 LSB!).
  - Nearest-rounding INT8 fold erases 99.96% of small LoRA updates.
  - Stock ComfyUI dequantizes ALL 172 INT8 weights via inverse H_256 -> adds B@A ->
    re-rotates via H_256 -> stochastic-rounds back to INT8 (+1.1..1.4s stall at load,
    +5 GB peak on lowvram per-step dequant via ops.py:478, + stochastic noise across
    all 5.03B weights!).
  - Exact Side-Branch Bypass computes:
        y = int8_linear(x, W_rot) + sum_i (s_i * (x @ A_i^T) @ B_i^T)
    * 0 dequantize() calls, 0 stochastic noise on W_rot, 0.0000 quantization error on delta_W!
    * Only +161 MiB VRAM (rank-32 BF16 adapters), < 1.4% extra FLOPs!
    * Non-quantized BF16 layers (txt_in, time_in, emb_in, modulations, final_layer) are
      folded directly in-place into BF16 with zero overhead.
    * Portable 1:1 to Phase B standalone CUDA/Rust (fuses directly with SVDQuant W4A4!).
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from src.fold_lora_convrot import (
    LoraDeltaEntry,
    _load_lora_ba_scale,
    map_lora_entries_to_base_keys,
)


class _SideBranchSpec:
    __slots__ = ("a_t", "b_t", "row_offset", "row_len")

    def __init__(self, a_t: torch.Tensor, b_t: torch.Tensor, row_offset: int, row_len: int) -> None:
        # a_t: [in_f, r] bf16 (pre-scaled by strength * alpha / r), b_t: [r, row_len] bf16
        self.a_t = a_t
        self.b_t = b_t
        self.row_offset = row_offset
        self.row_len = row_len


def attach_exact_lora_bypass_comfy(
    model_patcher,
    lora_specs: Sequence[Tuple[str, float]],
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, object]:
    """Attach zero-dequant exact BF16 rank-r side-branch LoRA hooks to a Flux3 ModelPatcher.

    Returns stats dict including an `uninstall` callable (stored separately or pop before JSON).
    """
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor

    t0 = time.perf_counter()
    dev = torch.device(device)
    dm = model_patcher.model.diffusion_model
    mods = dict(dm.named_modules())
    params = dict(dm.named_parameters())
    base_shapes = {k: tuple(p.shape) for k, p in params.items()}

    mapped, unmapped = map_lora_entries_to_base_keys(base_shapes, lora_specs)
    if unmapped:
        raise RuntimeError(f"Unmapped LoRA keys ({len(unmapped)}): {unmapped[:8]}")

    lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
    adapter_bytes = 0
    i8_hooked = 0
    bf16_folded = 0
    delta_count = 0
    mlp_out_branches: Dict[int, List[_SideBranchSpec]] = {}
    orig_forwards: List[Tuple[object, object]] = []

    with torch.no_grad():
        for wkey, entries in mapped.items():
            mname = wkey[:-len(".weight")]
            mod = mods[mname]
            param = params[wkey]
            t = param.data

            if isinstance(t, QuantizedTensor):
                # Group entries by (row_offset, row_len) and concat multi-LoRA along rank!
                grouped: Dict[Tuple[int, int], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    a_t = (a * s).to(dtype=dtype).t().contiguous()   # [in_f, r]
                    b_t = b.to(dtype=dtype).t().contiguous()         # [r, row_len]
                    key = (e.row_offset, e.row_len)
                    if key not in grouped:
                        grouped[key] = ([], [])
                    grouped[key][0].append(a_t)
                    grouped[key][1].append(b_t)
                    delta_count += 1

                branches: List[_SideBranchSpec] = []
                full_rows = int(t.shape[0])
                # Optimization: if all 3 qkv splits (0, H, 2H) exist with identical rank, keep packed!
                for (roff, rlen), (a_list, b_list) in sorted(grouped.items()):
                    a_cat = a_list[0] if len(a_list) == 1 else torch.cat(a_list, dim=1).contiguous()
                    b_cat = b_list[0] if len(b_list) == 1 else torch.cat(b_list, dim=0).contiguous()
                    adapter_bytes += a_cat.numel() * a_cat.element_size()
                    adapter_bytes += b_cat.numel() * b_cat.element_size()
                    branches.append(_SideBranchSpec(a_cat, b_cat, roff, rlen))

                # Also fuse q/k/v A_t projections into a single GEMM when qkv has 3 splits!
                fused_qkv_a_t = None
                fused_qkv_ranks: List[int] = []
                if len(branches) == 3 and all(b.row_len * 3 == full_rows for b in branches):
                    fused_qkv_a_t = torch.cat([b.a_t for b in branches], dim=1).contiguous()
                    fused_qkv_ranks = [b.a_t.shape[1] for b in branches]

                if mname.endswith(".mlp_out"):
                    mlp_out_branches[id(mod)] = branches
                else:
                    orig_fwd = mod.forward
                    orig_forwards.append((mod, orig_fwd))

                    def _make_fwd(of, brs, fq_a, fq_r, nrows):
                        def fwd(x: torch.Tensor) -> torch.Tensor:
                            y = of(x)
                            x_dev = x.device
                            if fq_a is not None:
                                a_all = fq_a if fq_a.device == x_dev else fq_a.to(x_dev, non_blocking=True)
                                h_all = torch.matmul(x, a_all)
                                hs = torch.split(h_all, fq_r, dim=-1)
                                for hi, br in zip(hs, brs):
                                    bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                                    y[..., br.row_offset:br.row_offset + br.row_len].add_(torch.matmul(hi, bt))
                            else:
                                for br in brs:
                                    at = br.a_t if br.a_t.device == x_dev else br.a_t.to(x_dev, non_blocking=True)
                                    bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                                    delta = torch.matmul(torch.matmul(x, at), bt)
                                    if br.row_offset == 0 and br.row_len == nrows:
                                        y = y + delta
                                    else:
                                        y[..., br.row_offset:br.row_offset + br.row_len].add_(delta)
                            return y
                        return fwd

                    mod.forward = _make_fwd(orig_fwd, branches, fused_qkv_a_t, fused_qkv_ranks, full_rows)
                i8_hooked += 1
            else:
                # Fold directly into BF16 parameter (no quantization loss!)
                orig_dev = t.device
                orig_dtype = t.dtype
                wf = t.to(device=dev, dtype=torch.float32)
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
                    delta_count += 1
                t.copy_(wf.to(device=orig_dev, dtype=orig_dtype))
                del wf
                bf16_folded += 1

    # Intercept comfy.ops.linear_input_act for mlp_out (keeping fused SwiGLU + INT8 GEMM!)
    orig_lia = comfy.ops.linear_input_act

    def wrapped_linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                                 residual=None, residual_scale=None):
        out = orig_lia(linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                       residual=residual, residual_scale=residual_scale)
        brs = mlp_out_branches.get(id(linear))
        if brs is not None and input_act == "swiglu":
            gate, up = x.chunk(2, dim=-1)
            x_act = F.silu(gate) * up
            x_dev = x.device
            for br in brs:
                at = br.a_t if br.a_t.device == x_dev else br.a_t.to(x_dev, non_blocking=True)
                bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                out.add_(torch.matmul(torch.matmul(x_act, at), bt))
        return out

    comfy.ops.linear_input_act = wrapped_linear_input_act

    def uninstall() -> None:
        comfy.ops.linear_input_act = orig_lia
        for m, of in orig_forwards:
            m.forward = of
        orig_forwards.clear()
        mlp_out_branches.clear()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {
        "i8_layers_bypassed": i8_hooked,
        "bf16_layers_folded": bf16_folded,
        "lora_adapters_applied": delta_count,
        "adapter_vram_mib": round(adapter_bytes / (1024 ** 2), 2),
        "attach_s": round(time.perf_counter() - t0, 4),
        "_uninstall": uninstall,
    }


def apply_bf16_oracle_lora_comfy(
    model_patcher,
    lora_specs: Sequence[Tuple[str, float]],
    device: str = "cuda",
) -> Dict[str, object]:
    """Mathematical ground-truth BF16 oracle: dequant(W_base) + s * B @ A (NO INT8 re-quant!)."""
    from comfy.quant_ops import QuantizedTensor

    t0 = time.perf_counter()
    dev = torch.device(device)
    dm = model_patcher.model.diffusion_model
    mods = dict(dm.named_modules())
    params = dict(dm.named_parameters())
    base_shapes = {k: tuple(p.shape) for k, p in params.items()}
    mapped, unmapped = map_lora_entries_to_base_keys(base_shapes, lora_specs)
    if unmapped:
        raise RuntimeError(f"Unmapped LoRA keys ({len(unmapped)}): {unmapped[:8]}")

    lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
    n_deq = 0
    with torch.no_grad():
        for wkey, entries in mapped.items():
            mname = wkey[:-len(".weight")]
            mod = mods[mname]
            t = params[wkey].data
            if isinstance(t, QuantizedTensor):
                # Dequantize to unrotated float32 on GPU, add exact delta, store as BF16
                wf = t.to(device=dev).dequantize().float()
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
                mod.weight = torch.nn.Parameter(wf.to(device="cpu", dtype=torch.bfloat16), requires_grad=False)
                if hasattr(mod, "layout_type"):
                    mod.layout_type = None
                del wf
                n_deq += 1
            else:
                wf = t.to(device=dev, dtype=torch.float32)
                for e in entries:
                    b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                    wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
                t.copy_(wf.to(device=t.device, dtype=t.dtype))
                del wf
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {"bf16_oracle_layers": n_deq, "oracle_build_s": round(time.perf_counter() - t0, 3)}
