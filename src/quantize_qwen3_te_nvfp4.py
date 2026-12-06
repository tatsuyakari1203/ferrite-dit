"""Convert qwen_3_8b_fp8mixed.safetensors (8.07 GiB) -> Native Blackwell NVFP4 (~4.22 GiB)!

100% read-only on original checkpoint!
  - Passes through the 85 existing native `nvfp4` layers BIT-EXACT (zero double-quantization loss!).
  - Converts all 226 `float8_e4m3fn` and eligible 2D `BF16` LLM linears (`K % 16 == 0, N % 16 == 0`)
    to ComfyUI's native `nvfp4` (`TensorCoreNVFP4Layout`: E2M1 + UE4M3 g16 + F32 `weight_scale_2`,
    NO Hadamard rotation so per-channel outliers stay isolated inside 16-elem micro-blocks!).
  - Compresses `model.embed_tokens.weight [151936, 4096]` (1.16 GiB BF16) -> `int8_tensorwise`
    (0.58 GiB; ComfyUI's `mixed_precision_ops.Embedding` only supports per-row fp8/int8 lookup).

Note on physical size floor (Qwen3-8B):
  - `embed_tokens` INT8: 151,936 * 4,096 * 1 B = 0.580 GiB
  - 36L LLM linears (~6.95B params * 4.5 bits/param = 0.5625 B/param): ~3.64 GiB
  - Total theoretical floor: ~4.22 GiB (~4.53 GB). Targets native sm_120 FP4 Tensor Cores (379 TOPS).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _json_u8(obj: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(obj, separators=(", ", ": ")).encode("utf-8")), dtype=torch.uint8)


def convert_qwen3_te_to_nvfp4(
    src_path: str,
    out_path: str,
    embed_convrot: bool = True,
    convrot_groupsize: int = 256,
    keep_bf16_layers: int = 0,
    device: str = "cuda",
) -> Dict[str, object]:
    import comfy_kitchen as ck
    from comfy_kitchen.float_utils import F4_E2M1_MAX, F8_E4M3_MAX
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    t0 = time.perf_counter()
    dev = torch.device(device)
    out_tensors: Dict[str, torch.Tensor] = {}
    n_pass_nvfp4 = n_conv_fp8 = n_conv_bf16 = n_kept_bf16 = n_embed = 0
    rel_errs: List[float] = []

    with safe_open(src_path, framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        ordered = list(sf.keys())
        handled = set()

        for k in ordered:
            if k in handled:
                continue
            if not k.endswith(".weight"):
                continue

            stem = k[:-len(".weight")]
            cq_k = f"{stem}.comfy_quant"
            sc_k = f"{stem}.weight_scale"
            sc2_k = f"{stem}.weight_scale_2"
            in_sc_k = f"{stem}.input_scale"

            # 1. Token embedding table: BF16 [151936, 4096] -> int8_tensorwise (0.58 GiB)
            if k == "model.embed_tokens.weight":
                w_emb = sf.get_tensor(k)
                nrows, ncols = w_emb.shape
                h = _build_hadamard(convrot_groupsize, device=dev, dtype=torch.float32) if embed_convrot else None
                q_all = torch.empty((nrows, ncols), dtype=torch.int8, device="cpu")
                s_all = torch.empty((nrows, 1), dtype=torch.float32, device="cpu")
                with torch.no_grad():
                    for r0 in range(0, nrows, 16384):
                        r1 = min(nrows, r0 + 16384)
                        chunk = w_emb[r0:r1].to(device=dev, dtype=torch.float32)
                        c_use = _rotate_weight(chunk, h, convrot_groupsize) if h is not None else chunk
                        sc = (c_use.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
                        q = torch.round(c_use / sc).clamp(-127.0, 127.0).to(torch.int8)
                        q_all[r0:r1].copy_(q.cpu())
                        s_all[r0:r1].copy_(sc.cpu())
                        del chunk, c_use, sc, q
                out_tensors[k] = q_all
                out_tensors[sc_k] = s_all
                cfg = {"format": "int8_tensorwise"}
                if embed_convrot:
                    cfg["convrot"] = True
                    cfg["convrot_groupsize"] = convrot_groupsize
                out_tensors[cq_k] = _json_u8(cfg)
                handled.update((k, sc_k, cq_k))
                n_embed += 1
                continue

            sl = sf.get_slice(k)
            shape = tuple(sl.get_shape())
            if len(shape) != 2:
                out_tensors[k] = sf.get_tensor(k)
                handled.add(k)
                continue

            if cq_k in keys:
                cq = json.loads(bytes(sf.get_tensor(cq_k).tolist()).decode("utf-8"))
                src_fmt = cq.get("format", "")
            else:
                src_fmt = "bf16"

            # 2. Pass through existing native nvfp4 weights bit-exact!
            if src_fmt == "nvfp4":
                out_tensors[k] = sf.get_tensor(k)
                out_tensors[sc_k] = sf.get_tensor(sc_k)
                out_tensors[sc2_k] = sf.get_tensor(sc2_k)
                out_tensors[cq_k] = sf.get_tensor(cq_k)
                handled.update((k, sc_k, sc2_k, cq_k))
                if in_sc_k in keys:
                    out_tensors[in_sc_k] = sf.get_tensor(in_sc_k)
                    handled.add(in_sc_k)
                n_pass_nvfp4 += 1
                continue

            # Optional boundary layer preservation (first/last keep_bf16_layers kept in source format)
            layer_idx = -1
            if stem.startswith("model.layers."):
                parts = stem.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    layer_idx = int(parts[2])
            keep_orig = (keep_bf16_layers > 0 and layer_idx >= 0 and
                         (layer_idx < keep_bf16_layers or layer_idx >= 36 - keep_bf16_layers))

            with torch.no_grad():
                if src_fmt == "float8_e4m3fn":
                    if keep_orig:
                        out_tensors[k] = sf.get_tensor(k)
                        out_tensors[sc_k] = sf.get_tensor(sc_k)
                        out_tensors[cq_k] = sf.get_tensor(cq_k)
                        handled.update((k, sc_k, cq_k))
                        if in_sc_k in keys:
                            out_tensors[in_sc_k] = sf.get_tensor(in_sc_k)
                            handled.add(in_sc_k)
                        n_kept_bf16 += 1
                        continue
                    wq = sf.get_tensor(k).to(device=dev)
                    sc = sf.get_tensor(sc_k).to(device=dev, dtype=torch.float32)
                    w_bf16 = (wq.float() * sc).to(torch.bfloat16)
                    handled.update((k, sc_k, cq_k, in_sc_k))
                    is_fp8 = True
                else:
                    w_bf16 = sf.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
                    handled.update((k, cq_k))
                    is_fp8 = False

                out_f, in_f = w_bf16.shape
                if keep_orig or (in_f % 16 != 0) or (out_f % 16 != 0):
                    out_tensors[k] = w_bf16.cpu().contiguous()
                    del w_bf16
                    n_kept_bf16 += 1
                    continue

                tscale = (torch.amax(w_bf16.abs()).float() / float(F8_E4M3_MAX * F4_E2M1_MAX)).clamp(min=1e-30)
                qdata, bscale = ck.quantize_nvfp4(w_bf16, tscale, pad_16x=False)
                if is_fp8:
                    n_conv_fp8 += 1
                else:
                    n_conv_bf16 += 1

                done_n = n_conv_fp8 + n_conv_bf16
                if done_n <= 4 or done_n % 40 == 0:
                    w_rec = ck.dequantize_nvfp4(qdata, tscale, bscale, output_type=torch.float32)
                    wf = w_bf16.float()
                    err = torch.linalg.vector_norm(w_rec - wf) / torch.linalg.vector_norm(wf).clamp(min=1e-12)
                    rel_errs.append(float(err.item()))
                    del w_rec, wf

                out_tensors[k] = qdata.cpu().contiguous()
                out_tensors[sc_k] = bscale.cpu().contiguous()
                out_tensors[sc2_k] = tscale.reshape(()).cpu().to(torch.float32).contiguous()
                out_tensors[cq_k] = _json_u8({"format": "nvfp4"})
                del w_bf16, qdata, bscale, tscale

        # Copy all remaining non-weight tensors (norms, biases, etc.)
        for k in ordered:
            if k not in handled and k not in out_tensors:
                out_tensors[k] = sf.get_tensor(k)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_conv = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t_s0 = time.perf_counter()
    save_file(out_tensors, out_path, metadata={"format": "pt"})
    t_save = time.perf_counter() - t_s0

    sb = os.path.getsize(src_path)
    ob = os.path.getsize(out_path)
    return {
        "src_gib": round(sb / (1024 ** 3), 3),
        "out_gib": round(ob / (1024 ** 3), 3),
        "saved_gib": round((sb - ob) / (1024 ** 3), 3),
        "ratio": round(sb / max(ob, 1), 3),
        "passthrough_nvfp4": n_pass_nvfp4,
        "converted_fp8": n_conv_fp8,
        "converted_bf16": n_conv_bf16,
        "kept_orig": n_kept_bf16,
        "embed_int8": n_embed,
        "embed_convrot": embed_convrot,
        "mean_rel_frob_err": round(sum(rel_errs) / max(len(rel_errs), 1), 5),
        "convert_s": round(t_conv, 2),
        "save_s": round(t_save, 2),
        "out_path": out_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/ComfyUI/models/text_encoders/qwen_3_8b_fp8mixed.safetensors"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/ferrite-dit/folded/qwen_3_8b_nvfp4.safetensors"))
    ap.add_argument("--no-embed-convrot", action="store_true")
    ap.add_argument("--keep-boundary-layers", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    res = convert_qwen3_te_to_nvfp4(
        args.src,
        args.out,
        embed_convrot=not args.no_embed_convrot,
        keep_bf16_layers=args.keep_boundary_layers,
        device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
