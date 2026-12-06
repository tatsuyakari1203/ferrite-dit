"""Re-quantize qwen_3_8b_fp8mixed.safetensors (8.07 GiB) -> W4A8 / INT8 (~4.4 GiB) for RTX 3060 8GB!

Original qwen_3_8b_fp8mixed mixes float8_e4m3fn (226) + nvfp4 (85) + BF16 (27 incl. 1.16 GiB embed_tokens),
which spikes to 9,118 MiB nvidia-smi (OOM on 8GB WDDM!) AND lacks native FP8/FP4 Tensor Cores on sm_86.

This converter (100% read-only on original checkpoint!):
  - Converts model.embed_tokens.weight [151936, 4096] BF16 (1.16 GiB) -> int8_tensorwise convrot=256 (0.58 GiB).
  - Dequantizes float8_e4m3fn, nvfp4, and BF16 2D LLM linears -> asym_w4a8_int8 (4-bit Lloyd-Max + FP8 group-16
    + ConvRot-256) OR keeps existing nvfp4 / keeps early/late layers in w6a8_int8, ALL native sm_86 INT8 MMA!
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


def convert_qwen3_te_to_w4a8(
    src_path: str,
    out_path: str,
    bits: int = 4,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    device: str = "cuda",
) -> Dict[str, object]:
    import comfy_kitchen as ck
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    t0 = time.perf_counter()
    dev = torch.device(device)
    fmt_name = "asym_w4a8_int8" if bits == 4 else "w6a8_int8"
    use_cb = (bits == 4)

    out_tensors: Dict[str, torch.Tensor] = {}
    n_fp8 = n_nvfp4 = n_bf16 = n_embed = 0
    rel_errs: List[float] = []

    with safe_open(src_path, framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        ordered = list(sf.keys())
        skip = set()
        for k in ordered:
            if k in skip:
                continue
            if not k.endswith(".weight"):
                if k not in skip:
                    out_tensors[k] = sf.get_tensor(k)
                continue

            stem = k[:-len(".weight")]
            cq_k = f"{stem}.comfy_quant"
            sc_k = f"{stem}.weight_scale"
            sc2_k = f"{stem}.weight_scale_2"

            # 1. Token embedding table: BF16 [151936, 4096] (1.16 GiB) -> INT8 ConvRot-256 per-row (0.58 GiB)
            if k == "model.embed_tokens.weight":
                w_emb = sf.get_tensor(k)  # keep on CPU, rotate in chunks of 16384 rows on GPU!
                nrows, ncols = w_emb.shape
                h = _build_hadamard(convrot_groupsize, device=dev, dtype=torch.float32)
                q_all = torch.empty((nrows, ncols), dtype=torch.int8, device="cpu")
                s_all = torch.empty((nrows, 1), dtype=torch.float32, device="cpu")
                with torch.no_grad():
                    for r0 in range(0, nrows, 16384):
                        r1 = min(nrows, r0 + 16384)
                        chunk = w_emb[r0:r1].to(device=dev, dtype=torch.float32)
                        c_rot = _rotate_weight(chunk, h, convrot_groupsize)
                        sc = (c_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
                        q = torch.round(c_rot / sc).clamp(-127.0, 127.0).to(torch.int8)
                        q_all[r0:r1].copy_(q.cpu())
                        s_all[r0:r1].copy_(sc.cpu())
                        del chunk, c_rot, sc, q
                out_tensors[k] = q_all
                out_tensors[sc_k] = s_all
                out_tensors[cq_k] = _json_u8({
                    "format": "int8_tensorwise",
                    "convrot": True,
                    "convrot_groupsize": convrot_groupsize,
                })
                n_embed += 1
                continue

            sl = sf.get_slice(k)
            shape = tuple(sl.get_shape())
            if len(shape) != 2:
                out_tensors[k] = sf.get_tensor(k)
                continue

            # Decode source weight to BF16 [N, K] on GPU
            with torch.no_grad():
                if cq_k in keys:
                    cq = json.loads(bytes(sf.get_tensor(cq_k).tolist()).decode("utf-8"))
                    src_fmt = cq.get("format", "")
                else:
                    src_fmt = "bf16"

                if src_fmt == "float8_e4m3fn":
                    wq = sf.get_tensor(k).to(device=dev)
                    sc = sf.get_tensor(sc_k).to(device=dev, dtype=torch.float32)
                    w_bf16 = (wq.float() * sc).to(torch.bfloat16)
                    skip.update((cq_k, sc_k))
                    n_fp8 += 1
                elif src_fmt == "nvfp4":
                    wq = sf.get_tensor(k).to(device=dev)
                    bscale = sf.get_tensor(sc_k).to(device=dev)
                    tscale = sf.get_tensor(sc2_k).to(device=dev, dtype=torch.float32)
                    w_bf16 = ck.dequantize_nvfp4(wq, tscale, bscale, output_type=torch.bfloat16)
                    skip.update((cq_k, sc_k, sc2_k))
                    n_nvfp4 += 1
                else:
                    w_bf16 = sf.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
                    n_bf16 += 1

                out_f, in_f = w_bf16.shape
                if in_f % convrot_groupsize != 0 or out_f % 16 != 0:
                    out_tensors[k] = w_bf16.cpu().contiguous()
                    del w_bf16
                    continue

                qdata, s_rel, s_channel, _corr, codebook = ck.quantize_w4a8_int8_weight(
                    w_bf16,
                    group_size=group_size,
                    convrot_groupsize=convrot_groupsize,
                    symmetric=True,
                    scale_dtype=torch.float8_e4m3fn,
                    codebook=use_cb,
                    bits=bits,
                    scale_search=(bits in (5, 6)),
                )
                total_done = n_fp8 + n_nvfp4 + n_bf16
                if total_done <= 4 or total_done % 40 == 0:
                    w_rec = ck.dequantize_w4a8_int8_weight(
                        qdata, s_rel, s_channel, codebook=codebook,
                        group_size=group_size, convrot_groupsize=convrot_groupsize,
                    ).float()
                    err = torch.linalg.vector_norm(w_rec - w_bf16.float()) / torch.linalg.vector_norm(w_bf16.float()).clamp(min=1e-12)
                    rel_errs.append(float(err.item()))
                    del w_rec

                out_tensors[k] = qdata.to(device="cpu", dtype=torch.int8).contiguous()
                out_tensors[f"{stem}.weight_s_rel"] = s_rel.view(torch.uint8).cpu().contiguous()
                out_tensors[f"{stem}.weight_s_channel"] = s_channel.to(device="cpu", dtype=torch.float32).contiguous()
                if codebook is not None:
                    out_tensors[f"{stem}.weight_codebook"] = codebook.cpu().contiguous()
                out_tensors[cq_k] = _json_u8({
                    "format": fmt_name,
                    "group_size": group_size,
                    "convrot_groupsize": convrot_groupsize,
                })
                del w_bf16, qdata, s_rel, s_channel, codebook

        # Purge any skipped keys that might have been read earlier in unordered traversal
        for sk in skip:
            if sk in out_tensors and (sk.endswith(".weight_scale") or sk.endswith(".weight_scale_2")):
                stem = sk.rsplit(".", 1)[0]
                if f"{stem}.weight_s_rel" in out_tensors:
                    del out_tensors[sk]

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
        "converted_fp8": n_fp8,
        "converted_nvfp4": n_nvfp4,
        "converted_bf16": n_bf16,
        "embed_int8_convrot": n_embed,
        "mean_rel_frob_err": round(sum(rel_errs) / max(len(rel_errs), 1), 5),
        "convert_s": round(t_conv, 2),
        "save_s": round(t_save, 2),
        "out_path": out_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/ComfyUI/models/text_encoders/qwen_3_8b_fp8mixed.safetensors"))
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/ferrite-dit/folded/qwen_3_8b_w4a8_int8.safetensors"))
    ap.add_argument("--bits", type=int, default=4, choices=[4, 6])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    print(json.dumps(convert_qwen3_te_to_w4a8(args.src, args.out, bits=args.bits, device=args.device), indent=2))


if __name__ == "__main__":
    main()
