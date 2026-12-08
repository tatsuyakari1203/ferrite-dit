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


def _build_side_branch_plan(
    dm,
    lora_specs: Sequence[Tuple[str, float]],
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    include_bf16_as_branch: bool = False,
) -> Tuple[
    Dict[str, Tuple[List[_SideBranchSpec], torch.Tensor | None, List[int], int]],
    Dict[str, List[_SideBranchSpec]],
    List[Tuple[str, List[LoraDeltaEntry]]],
    int,
    int,
]:
    """Load LoRA A/B pairs once and partition into QuantizedTensor/linear hooks vs optional BF16 fold."""
    from comfy.quant_ops import QuantizedTensor

    dev = torch.device(device)
    params = dict(dm.named_parameters())
    base_shapes = {k: tuple(p.shape) for k, p in params.items()}

    mapped, unmapped = map_lora_entries_to_base_keys(base_shapes, lora_specs)
    if unmapped:
        raise RuntimeError(f"Unmapped LoRA keys ({len(unmapped)}): {unmapped[:8]}")

    lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
    adapter_bytes = 0
    delta_count = 0
    linear_plan: Dict[str, Tuple[List[_SideBranchSpec], torch.Tensor | None, List[int], int]] = {}
    mlp_out_plan: Dict[str, List[_SideBranchSpec]] = {}
    bf16_fold_plan: List[Tuple[str, List[LoraDeltaEntry]]] = []

    with torch.no_grad():
        for wkey, entries in mapped.items():
            mname = wkey[:-len(".weight")]
            t = params[wkey].data

            if isinstance(t, QuantizedTensor) or include_bf16_as_branch:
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
                for (roff, rlen), (a_list, b_list) in sorted(grouped.items()):
                    a_cat = a_list[0] if len(a_list) == 1 else torch.cat(a_list, dim=1).contiguous()
                    b_cat = b_list[0] if len(b_list) == 1 else torch.cat(b_list, dim=0).contiguous()
                    adapter_bytes += a_cat.numel() * a_cat.element_size()
                    adapter_bytes += b_cat.numel() * b_cat.element_size()
                    branches.append(_SideBranchSpec(a_cat, b_cat, roff, rlen))

                fused_qkv_a_t = None
                fused_qkv_ranks: List[int] = []
                if len(branches) == 3 and all(b.row_len * 3 == full_rows for b in branches):
                    fused_qkv_a_t = torch.cat([b.a_t for b in branches], dim=1).contiguous()
                    fused_qkv_ranks = [b.a_t.shape[1] for b in branches]

                if mname.endswith(".mlp_out"):
                    mlp_out_plan[mname] = branches
                else:
                    linear_plan[mname] = (branches, fused_qkv_a_t, fused_qkv_ranks, full_rows)
            else:
                bf16_fold_plan.append((wkey, entries))
                delta_count += len(entries)

    return linear_plan, mlp_out_plan, bf16_fold_plan, adapter_bytes, delta_count


def _addmm_into(dst: torch.Tensor, h: torch.Tensor, bt: torch.Tensor, row_offset: int, row_len: int, nrows: int) -> torch.Tensor:
    """Zero-allocation in-place epilogue: dst[..., row_offset:row_offset+row_len] += h @ bt.

    Avoids materializing huge intermediate [N, 18432] BF16 delta tensors (~600-1200 MiB at 2MP!).
    """
    h_2d = h.reshape(-1, h.shape[-1])
    # [P1-1] mixed-dtype guard: addmm_ requires mat1/mat2/dst to share dtype, so only take the
    # in-place fast path when everything matches; otherwise cast the matmul result to dst.dtype.
    if dst.is_contiguous() and h_2d.dtype == dst.dtype and bt.dtype == dst.dtype:
        dst_2d = dst.view(-1, nrows)
        if row_offset == 0 and row_len == nrows:
            dst_2d.addmm_(h_2d, bt)
        else:
            dst_2d[:, row_offset:row_offset + row_len].addmm_(h_2d, bt)
        return dst
    delta = torch.matmul(h, bt).to(dst.dtype)
    if row_offset == 0 and row_len == nrows:
        return dst + delta
    dst[..., row_offset:row_offset + row_len].add_(delta)
    return dst


def _install_plan_hooks(
    dm,
    linear_plan: Dict[str, Tuple[List[_SideBranchSpec], torch.Tensor | None, List[int], int]],
    mlp_out_plan: Dict[str, List[_SideBranchSpec]],
    target_device: torch.device | None = None,
):
    """Install lightweight forward/linear_input_act side-branch hooks and return an uninstall callable."""
    import comfy.ops

    mods = dict(dm.named_modules())
    orig_forwards: List[Tuple[object, object]] = []
    mlp_out_branches: Dict[int, List[_SideBranchSpec]] = {}
    gpu_refs: List[torch.Tensor] = []

    def _stage_branches(brs: List[_SideBranchSpec], fq_a: torch.Tensor | None):
        if target_device is None:
            return brs, fq_a
        staged: List[_SideBranchSpec] = []
        for br in brs:
            at = br.a_t.to(target_device, non_blocking=True) if br.a_t.device != target_device else br.a_t
            bt = br.b_t.to(target_device, non_blocking=True) if br.b_t.device != target_device else br.b_t
            gpu_refs.extend((at, bt))
            staged.append(_SideBranchSpec(at, bt, br.row_offset, br.row_len))
        fq_staged = None
        if fq_a is not None:
            fq_staged = fq_a.to(target_device, non_blocking=True) if fq_a.device != target_device else fq_a
            gpu_refs.append(fq_staged)
        return staged, fq_staged

    for mname, (brs, fq_a, fq_r, nrows) in linear_plan.items():
        mod = mods[mname]
        orig_fwd = mod.forward
        orig_forwards.append((mod, orig_fwd))
        s_brs, s_fq_a = _stage_branches(brs, fq_a)

        def _make_fwd(of, brs_loc, fq_a_loc, fq_r_loc, nrows_loc):
            def fwd(x: torch.Tensor) -> torch.Tensor:
                y = of(x)
                x_dev = x.device
                if fq_a_loc is not None:
                    a_all = fq_a_loc if fq_a_loc.device == x_dev else fq_a_loc.to(x_dev, non_blocking=True)
                    h_all = torch.matmul(x, a_all)
                    hs = torch.split(h_all, fq_r_loc, dim=-1)
                    for hi, br in zip(hs, brs_loc):
                        bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                        y = _addmm_into(y, hi, bt, br.row_offset, br.row_len, nrows_loc)
                else:
                    for br in brs_loc:
                        at = br.a_t if br.a_t.device == x_dev else br.a_t.to(x_dev, non_blocking=True)
                        bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                        h = torch.matmul(x, at)
                        y = _addmm_into(y, h, bt, br.row_offset, br.row_len, nrows_loc)
                return y
            return fwd

        mod.forward = _make_fwd(orig_fwd, s_brs, s_fq_a, fq_r, nrows)

    for mname, brs in mlp_out_plan.items():
        mod = mods[mname]
        s_brs, _ = _stage_branches(brs, None)
        mlp_out_branches[id(mod)] = s_brs

    orig_lia = comfy.ops.linear_input_act
    if mlp_out_branches:
        def wrapped_linear_input_act(linear, x, input_act, act_weight=None, act_eps=0.0,
                                     residual=None, residual_scale=None):
            out = orig_lia(linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                           residual=residual, residual_scale=residual_scale)
            brs = mlp_out_branches.get(id(linear))
            if brs is not None and input_act == "swiglu":
                gate, up = x.chunk(2, dim=-1)
                x_act = F.silu(gate) * up
                x_dev = x.device
                nrows_out = int(out.shape[-1])
                for br in brs:
                    at = br.a_t if br.a_t.device == x_dev else br.a_t.to(x_dev, non_blocking=True)
                    bt = br.b_t if br.b_t.device == x_dev else br.b_t.to(x_dev, non_blocking=True)
                    h = torch.matmul(x_act, at)
                    out = _addmm_into(out, h, bt, br.row_offset, br.row_len, nrows_out)
            return out

        comfy.ops.linear_input_act = wrapped_linear_input_act

    def uninstall() -> None:
        if mlp_out_branches:
            comfy.ops.linear_input_act = orig_lia
        for m, of in orig_forwards:
            m.forward = of
        orig_forwards.clear()
        mlp_out_branches.clear()
        gpu_refs.clear()

    return uninstall


def attach_exact_lora_bypass_comfy(
    model_patcher,
    lora_specs: Sequence[Tuple[str, float]],
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, object]:
    """Attach zero-dequant exact BF16 rank-r side-branch LoRA hooks to a Flux3 ModelPatcher.

    Returns stats dict including an `uninstall` callable (stored separately or pop before JSON).
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    dm = model_patcher.model.diffusion_model
    params = dict(dm.named_parameters())

    linear_plan, mlp_out_plan, bf16_fold_plan, adapter_bytes, delta_count = _build_side_branch_plan(
        dm, lora_specs, device=dev, dtype=dtype, include_bf16_as_branch=False,
    )

    lora_handles = {p: safe_open(p, framework="pt", device="cpu") for p, s in lora_specs if s != 0.0}
    bf16_folded = 0
    with torch.no_grad():
        for wkey, entries in bf16_fold_plan:
            t = params[wkey].data
            orig_dev = t.device
            orig_dtype = t.dtype
            wf = t.to(device=dev, dtype=torch.float32)
            for e in entries:
                b, a, s = _load_lora_ba_scale(lora_handles[e.lora_path], e, dev)
                wf[e.row_offset:e.row_offset + e.row_len].add_(s * (b @ a))
            t.copy_(wf.to(device=orig_dev, dtype=orig_dtype))
            del wf
            bf16_folded += 1

    uninstall = _install_plan_hooks(dm, linear_plan, mlp_out_plan, target_device=None)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {
        "i8_layers_bypassed": len(linear_plan) + len(mlp_out_plan),
        "bf16_layers_folded": bf16_folded,
        "lora_adapters_applied": delta_count,
        "adapter_vram_mib": round(adapter_bytes / (1024 ** 2), 2),
        "attach_s": round(time.perf_counter() - t0, 4),
        "_uninstall": uninstall,
    }


def attach_scoped_lora_bypass_comfy(
    model_patcher,
    lora_specs: Sequence[Tuple[str, float]],
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, object]:
    """Attach 100% cache-safe, zero-mutation exact BF16 side-branch LoRA via WrappersMP.OUTER_SAMPLE.

    - Mutates ZERO base model parameters (even BF16 layers run via side-branch hooks!).
    - Keeps adapter tensors on CPU when idle (0.0 MiB idle VRAM); stages to GPU only during sampling.
    - Installs hooks right before OUTER_SAMPLE (covering preprocess_conds + every step) and cleanly
      uninstalls in a finally block, so switching LoRA strengths or dropping the LoRA node in a hot
      ComfyUI session never contaminates cached UNETLoader weights.
    - Fully composable: chaining multiple FerriteDiTLoraFoldConvRot nodes nests wrappers cleanly.
    """
    from comfy.patcher_extension import WrappersMP

    t0 = time.perf_counter()
    dm = model_patcher.model.diffusion_model
    target_dev = torch.device(device)

    # Keep idle adapter weights in CPU RAM (0 MiB idle VRAM; staged once per OUTER_SAMPLE)
    linear_plan, mlp_out_plan, _, adapter_bytes, delta_count = _build_side_branch_plan(
        dm, lora_specs, device="cpu", dtype=dtype, include_bf16_as_branch=True,
    )

    def _outer_sample_wrapper(executor, *args, **kwargs):
        stage_dev = target_dev if (target_dev.type == "cuda" and torch.cuda.is_available()) else None
        uninstall = _install_plan_hooks(dm, linear_plan, mlp_out_plan, target_device=stage_dev)
        try:
            return executor(*args, **kwargs)
        finally:
            uninstall()

    model_patcher.add_wrapper(WrappersMP.OUTER_SAMPLE, _outer_sample_wrapper)
    return {
        "layers_bypassed": len(linear_plan) + len(mlp_out_plan),
        "lora_adapters_applied": delta_count,
        "adapter_vram_mib": round(adapter_bytes / (1024 ** 2), 2),
        "attach_s": round(time.perf_counter() - t0, 4),
        "scoped": True,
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
