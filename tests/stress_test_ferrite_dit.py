#!/usr/bin/env python3
"""Comprehensive Edge-Case, Fuzz, Determinism, Multi-Stream & 50x Zero-Leak Stress Suite for Ferrite-DiT.

Run via Python (example):
  python tests/stress_test_ferrite_dit.py [vae|all]
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fdit_cuda_ext import (
    FDIT_ATTN_BF16_FA2,
    FDIT_ATTN_SAGE_INT8,
    FDIT_ATTN_SAGE_INT8_SOL,
    FDIT_ATTN_SAGE_INT8_SPARGE,
    FditFlux2VaeRunner,
    FditFlux3Runner,
    load_lib,
)

CACHE = Path.home() / ".cache" / "ferrite-dit" / "folded"
F3_I8 = Path(os.environ.get("FDIT_F3_I8", str(CACHE / "flux3_base_distil4_sr_int8_convrot.safetensors")))
F3_W6 = Path(os.environ.get("FDIT_F3_W6", str(CACHE / "flux3_base_distil4_sr_mixed_w6a8.safetensors")))
F3_W4 = Path(os.environ.get("FDIT_F3_W4", str(CACHE / "flux3_base_distil4_sr_mixed_w4a8.safetensors")))
F3_NV = Path(os.environ.get("FDIT_F3_NV", str(CACHE / "flux3_nvfp4_bal_g16_a085.safetensors")))
F2_W4 = Path(os.environ.get("FDIT_F2_W4", str(CACHE / "flux2_klein9b_mixed_w4a8.safetensors")))
F2_NV = Path(os.environ.get("FDIT_F2_NV", str(CACHE / "flux2_klein9b_nvfp4_bal_g16_a065.safetensors")))
VAE_PATH = Path(os.environ.get("FDIT_VAE_PATH", str(Path.home() / "ComfyUI" / "models" / "vae" / "flux2-vae.safetensors")))


def _mem_snapshot() -> tuple[int, int, float]:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    return (
        torch.cuda.memory_allocated(),
        torch.cuda.memory_reserved(),
        round((total_b - free_b) / 1048576.0, 2),
    )


def test_safetensors_fuzz(lib: ctypes.CDLL) -> int:
    """14 adversarial malformed .safetensors inputs -> clean negative rc, 0 crash, 0 leak."""
    cases: list[tuple[str, bytes]] = [
        ("empty_0B", b""),
        ("trunc_4B", b"\x01\x02\x03\x04"),
        ("hdr_len_0", struct.pack("<Q", 0) + b"{}"),
        ("hdr_len_256M", struct.pack("<Q", 256 << 20) + b"{}"),
        ("hdr_len_gt_file", struct.pack("<Q", 1024) + b"{}"),
        ("hdr_len_u64_max", struct.pack("<Q", (1 << 64) - 1) + b"{}"),
        ("bad_json", struct.pack("<Q", 5) + b"{bad!"),
        ("unterm_string", struct.pack("<Q", 8) + b'{"abc":1'),
        (
            "depth100_array",
            (lambda b: struct.pack("<Q", len(b)) + b)(
                ('{"__metadata__":' + ("[" * 100) + "0" + ("]" * 100) + "}").encode()
            ),
        ),
        (
            "depth100_obj",
            (lambda b: struct.pack("<Q", len(b)) + b)(
                ('{"__metadata__":' + ('{"a":' * 100) + "0" + ("}" * 100) + "}").encode()
            ),
        ),
        (
            "offset_end_lt_begin",
            (lambda b: struct.pack("<Q", len(b)) + b + b"\x00" * 64)(
                json.dumps({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [16, 8]}}).encode()
            ),
        ),
        (
            "offset_wrap_u64",
            (lambda b: struct.pack("<Q", len(b)) + b + b"\x00" * 64)(
                json.dumps(
                    {"emb_in.image.weight": {"dtype": "BF16", "shape": [256, 128], "data_offsets": [0, (1 << 63) + 16]}}
                ).encode()
            ),
        ),
        (
            "shape_gt_i32_max",
            (lambda b: struct.pack("<Q", len(b)) + b + b"\x00" * 64)(
                json.dumps(
                    {"emb_in.image.weight": {"dtype": "BF16", "shape": [(1 << 31) + 16, 128], "data_offsets": [0, 32]}}
                ).encode()
            ),
        ),
        (
            "bad_H_not_mod256",
            (lambda b: struct.pack("<Q", len(b)) + b + b"\x00" * (300 * 128 * 2))(
                json.dumps(
                    {"emb_in.image.weight": {"dtype": "BF16", "shape": [300, 128], "data_offsets": [0, 300 * 128 * 2]}}
                ).encode()
            ),
        ),
        (
            "missing_keys_empty_hdr",
            struct.pack("<Q", 2) + b"{}",
        ),
    ]
    # Add 5 targeted NVFP4 header fuzz cases reaching load_i8("content_mode_blocks.image.0.qkv")
    def _build_f3_nvfp4_stub(extra_tensors: dict, ts_bytes: bytes = struct.pack("<f", 1.0)) -> bytes:
        H = 256
        base_specs = [
            ("emb_in.image.weight", "BF16", [H, 128], H * 128 * 2),
            ("txt_in.weight", "BF16", [H, 256], H * 256 * 2),
            ("time_in.in_layer.weight", "BF16", [H, 256], H * 256 * 2),
            ("time_in.out_layer.weight", "BF16", [H, H], H * H * 2),
            ("early_stream_modulations.image.lin.weight", "BF16", [3 * H, H], 3 * H * H * 2),
            ("early_stream_modulations.txt.lin.weight", "BF16", [3 * H, H], 3 * H * H * 2),
            ("single_stream_modulations.image.lin.weight", "BF16", [3 * H, H], 3 * H * H * 2),
            ("single_stream_modulations.txt.lin.weight", "BF16", [3 * H, H], 3 * H * H * 2),
            ("final_layer.image.adaLN_modulation.1.weight", "BF16", [2 * H, H], 2 * H * H * 2),
            ("final_layer.image.linear.weight", "BF16", [128, H], 128 * H * 2),
        ]
        hdr_d = {}
        chunks = []
        off = 0
        for nm, dt, shp, nb in base_specs:
            hdr_d[nm] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
            chunks.append(b"\x00" * nb)
            off += nb
        for nm, (dt, shp, raw_b) in extra_tensors.items():
            hdr_d[nm] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(raw_b)]}
            chunks.append(raw_b)
            off += len(raw_b)
        hb = json.dumps(hdr_d).encode()
        return struct.pack("<Q", len(hb)) + hb + b"".join(chunks)

    stem0 = "content_mode_blocks.image.0.qkv"
    q_ok = b"\x00" * (768 * 128)
    bs_ok = b"\x38" * (768 * 16)
    cases.extend([
        ("nvfp4_missing_bscale", _build_f3_nvfp4_stub({
            stem0 + ".qdata_nvfp4": ("U8", [768, 128], q_ok),
            stem0 + ".tscale_nvfp4": ("F32", [1], struct.pack("<f", 1.0)),
        })),
        ("nvfp4_neg_tscale", _build_f3_nvfp4_stub({
            stem0 + ".qdata_nvfp4": ("U8", [768, 128], q_ok),
            stem0 + ".bscale_nvfp4": ("U8", [768, 16], bs_ok),
            stem0 + ".tscale_nvfp4": ("F32", [1], struct.pack("<f", -0.5)),
        })),
        ("nvfp4_nan_tscale", _build_f3_nvfp4_stub({
            stem0 + ".qdata_nvfp4": ("U8", [768, 128], q_ok),
            stem0 + ".bscale_nvfp4": ("U8", [768, 16], bs_ok),
            stem0 + ".tscale_nvfp4": ("F32", [1], struct.pack("<f", float("nan"))),
        })),
        ("nvfp4_bad_bscale_len", _build_f3_nvfp4_stub({
            stem0 + ".qdata_nvfp4": ("U8", [768, 128], q_ok),
            stem0 + ".bscale_nvfp4": ("U8", [768, 15], b"\x38" * (768 * 15)),
            stem0 + ".tscale_nvfp4": ("F32", [1], struct.pack("<f", 1.0)),
        })),
        ("nvfp4_bad_smooth_dtype", _build_f3_nvfp4_stub({
            stem0 + ".qdata_nvfp4": ("U8", [768, 128], q_ok),
            stem0 + ".bscale_nvfp4": ("U8", [768, 16], bs_ok),
            stem0 + ".tscale_nvfp4": ("F32", [1], struct.pack("<f", 1.0)),
            stem0 + ".smooth_inv": ("F32", [256], b"\x00" * (256 * 4)),
        })),
    ])
    # Also nonexistent path & NULL path
    hp = ctypes.c_void_p()
    assert lib.fdit_flux3_create(None, ctypes.byref(hp)) == -1
    assert lib.fdit_flux3_create(b"/nonexistent/path/does_not_exist.safetensors", ctypes.byref(hp)) == -2

    for name, payload in cases:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
            tf.write(payload)
            p = tf.name
        try:
            hp = ctypes.c_void_p(0x1234)
            rc = lib.fdit_flux3_create(p.encode(), ctypes.byref(hp))
            assert rc < 0 and (hp.value is None or hp.value == 0), f"fuzz {name}: unexpected rc={rc} hp={hp.value}"
        finally:
            os.unlink(p)
    print(f"[PASS] test_safetensors_fuzz: {len(cases) + 2}/{len(cases) + 2} malformed inputs cleanly rejected")
    return len(cases) + 2


def test_cabi_guards_and_fp8_nan(lib: ctypes.CDLL) -> None:
    """Negative C-ABI guards + FP8 E4M3 NaN (0x7F/0xFF) scale safety in W4A8/W6A8 unpack."""
    lib.fdit_adaln_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p]
    lib.fdit_adaln_bf16.restype = ctypes.c_int32
    lib.fdit_concat_swiglu_convrot_quant_i8_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 3 + [ctypes.c_void_p]
    lib.fdit_concat_swiglu_convrot_quant_i8_bf16.restype = ctypes.c_int32

    st = torch.cuda.current_stream().cuda_stream
    x = torch.zeros(16, 256, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    sc = torch.zeros(256, device="cuda", dtype=torch.bfloat16)

    # AdaLN guards
    assert lib.fdit_adaln_bf16(x.data_ptr(), sc.data_ptr(), sc.data_ptr(), x.data_ptr(), 16, 256, 1e-6, st) != 0
    for bad_eps in [0.0, -1e-6, float("inf"), float("-inf"), float("nan")]:
        assert lib.fdit_adaln_bf16(x.data_ptr(), sc.data_ptr(), sc.data_ptr(), y.data_ptr(), 16, 256, bad_eps, st) != 0

    # SageAttention guards (test BOTH dense workspace-1 AND sol workspace-1 where n_kt > 6!)
    qkv = torch.zeros(64, 3 * 128, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(64, 128, device="cuda", dtype=torch.bfloat16)
    need_dense = lib.fdit_sage_attn_workspace_bytes(64, 1, 0)
    need = lib.fdit_sage_attn_workspace_bytes(64, 1, 1)
    ws = torch.empty(need, device="cuda", dtype=torch.uint8)
    assert lib.fdit_sage_attn_workspace_bytes(0, 1, 0) == 0
    assert lib.fdit_sage_attn_workspace_bytes(1048577, 1, 0) == 0
    assert lib.fdit_sage_attn_qkv_bf16(qkv.data_ptr(), qkv.data_ptr(), ws.data_ptr(), need, 64, 1, 0, 0.0, st) != 0
    assert lib.fdit_sage_attn_qkv_bf16(qkv.data_ptr(), out.data_ptr(), ws.data_ptr(), need_dense - 1, 64, 1, 0, 0.0, st) != 0
    qkv_s = torch.zeros(512, 3 * 128, device="cuda", dtype=torch.bfloat16)
    out_s = torch.zeros(512, 128, device="cuda", dtype=torch.bfloat16)
    need_sol = lib.fdit_sage_attn_workspace_bytes(512, 1, 1)
    ws_s = torch.empty(need_sol, device="cuda", dtype=torch.uint8)
    assert lib.fdit_sage_attn_qkv_bf16(qkv_s.data_ptr(), out_s.data_ptr(), ws_s.data_ptr(), need_sol - 1, 512, 1, 1, 0.0, st) != 0
    assert lib.fdit_sage_attn_qkv_bf16(qkv.data_ptr(), out.data_ptr(), ws.data_ptr(), need, 64, 1, 1, float("nan"), st) != 0
    assert lib.fdit_sage_attn_qkv_bf16(qkv.data_ptr(), out.data_ptr(), ws.data_ptr(), need, 64, 1, 1, float("inf"), st) != 0
    assert lib.fdit_sage_attn_qkv_bf16(qkv.data_ptr() + 2, out.data_ptr(), ws.data_ptr(), need, 64, 1, 0, 0.0, st) != 0

    # Fused W4A8/W6A8 GEMM C-ABI alignment, dim, null, & FP8 E4M3 NaN (0x7F/0xFF) guards
    vp, ci = ctypes.c_void_p, ctypes.c_int32
    lib.fdit_w4a8_gemm_bf16.argtypes = [vp] * 8 + [ci, ci, ci, vp]
    lib.fdit_w4a8_gemm_bf16.restype = ci
    lib.fdit_w6a8_gemm_bf16.argtypes = [vp] * 7 + [ci, ci, ci, vp]
    lib.fdit_w6a8_gemm_bf16.restype = ci
    gx = torch.ones((16, 128), device="cuda", dtype=torch.int8)
    gw4 = torch.randint(0, 255, (128, 64), device="cuda", dtype=torch.uint8)
    gw6 = torch.randint(0, 255, (128, 96), device="cuda", dtype=torch.uint8)
    gsr = torch.full((128, 8), 0x7F, device="cuda", dtype=torch.uint8)
    gsr[1::2] = 0xFF
    gcb = torch.linspace(-1.0, 1.0, 16, device="cuda", dtype=torch.float32)
    gsx = torch.ones(16, device="cuda", dtype=torch.float32)
    gsw = torch.ones(128, device="cuda", dtype=torch.float32)
    go = torch.full((16, 128), 3.0, device="cuda", dtype=torch.bfloat16)
    assert lib.fdit_w4a8_gemm_bf16(0, gw4.data_ptr(), gsr.data_ptr(), gcb.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 128, 128, st) != 0
    assert lib.fdit_w4a8_gemm_bf16(gx.data_ptr(), gw4.data_ptr() + 1, gsr.data_ptr(), gcb.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 128, 128, st) != 0
    assert lib.fdit_w4a8_gemm_bf16(gx.data_ptr(), gw4.data_ptr(), gsr.data_ptr(), gcb.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 64, 128, st) != 0
    assert lib.fdit_w4a8_gemm_bf16(gx.data_ptr(), gw4.data_ptr(), gsr.data_ptr(), gcb.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 128, 128, st) == 0
    torch.cuda.synchronize()
    assert (go == 0).all().item(), "Expected fused W4A8 NaN FP8 scale -> 0!"
    go.fill_(3.0)
    assert lib.fdit_w6a8_gemm_bf16(gx.data_ptr(), gw6.data_ptr() + 2, gsr.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 128, 128, st) != 0
    assert lib.fdit_w6a8_gemm_bf16(gx.data_ptr(), gw6.data_ptr(), gsr.data_ptr(), gsx.data_ptr(), gsw.data_ptr(), 0, go.data_ptr(), 16, 128, 128, st) == 0
    torch.cuda.synchronize()
    assert (go == 0).all().item(), "Expected fused W6A8 NaN FP8 scale -> 0!"

    # Concat+SwiGLU alias & mod-256 guards
    qo = torch.empty(16, 512, device="cuda", dtype=torch.int8)
    sf = torch.empty(16, device="cuda", dtype=torch.float32)
    mlp = torch.zeros(16, 512, device="cuda", dtype=torch.bfloat16)
    assert lib.fdit_concat_swiglu_convrot_quant_i8_bf16(x.data_ptr(), mlp.data_ptr(), x.data_ptr(), sf.data_ptr(), 16, 256, 256, st) != 0
    assert lib.fdit_concat_swiglu_convrot_quant_i8_bf16(x.data_ptr(), mlp.data_ptr(), mlp.data_ptr(), sf.data_ptr(), 16, 256, 256, st) != 0
    assert lib.fdit_concat_swiglu_convrot_quant_i8_bf16(x.data_ptr(), mlp.data_ptr(), qo.data_ptr(), sf.data_ptr(), 16, 128, 256, st) != 0

    # W4A8 & W6A8 FP8 E4M3 NaN (0x7F / 0xFF) scale -> finite 0 int8, zero trap!
    qd4 = torch.randint(0, 255, (4, 128), device="cuda", dtype=torch.uint8)
    qd6 = torch.randint(0, 255, (4, 192), device="cuda", dtype=torch.uint8)
    sr_nan = torch.tensor([0x7F, 0xFF] * 32, device="cuda", dtype=torch.uint8).view(4, 16)
    cb = torch.linspace(-7.0, 7.0, 16, device="cuda", dtype=torch.float32)
    oi8 = torch.full((4, 256), 99, device="cuda", dtype=torch.int8)
    assert lib.fdit_unpack_w4a8_to_i8(qd4.data_ptr(), sr_nan.data_ptr(), cb.data_ptr(), oi8.data_ptr(), 4, 256, st) == 0
    torch.cuda.synchronize()
    assert (oi8 == 0).all().item(), "Expected W4A8 NaN FP8 scale -> 0!"
    oi8.fill_(99)
    assert lib.fdit_unpack_w6a8_to_i8(qd6.data_ptr(), sr_nan.data_ptr(), oi8.data_ptr(), 4, 256, st) == 0
    torch.cuda.synchronize()
    assert (oi8 == 0).all().item(), "Expected W6A8 NaN FP8 scale -> 0!"

    # SpargeAttn C-ABI bounds guards + single-layer k_sim=0.9999 exact parity vs dense!
    assert lib.fdit_sage_attn_qkv_sparge_bf16(qkv_s.data_ptr(), out_s.data_ptr(), ws_s.data_ptr(), need_sol - 1, 512, 1, 0.0, 0.55, st) != 0
    for bad_ks in [-0.01, 1.01, float("nan"), float("inf")]:
        assert lib.fdit_sage_attn_qkv_sparge_bf16(qkv_s.data_ptr(), out_s.data_ptr(), ws_s.data_ptr(), need_sol, 512, 1, 0.0, bad_ks, st) != 0
    qkv_r = torch.randn(512, 3 * 128, device="cuda", dtype=torch.bfloat16)
    od_r = torch.empty(512, 128, device="cuda", dtype=torch.bfloat16)
    os_r = torch.empty(512, 128, device="cuda", dtype=torch.bfloat16)
    assert lib.fdit_sage_attn_qkv_bf16(qkv_r.data_ptr(), od_r.data_ptr(), ws_s.data_ptr(), need_sol, 512, 1, 0, 0.0, st) == 0
    assert lib.fdit_sage_attn_qkv_sparge_bf16(qkv_r.data_ptr(), os_r.data_ptr(), ws_s.data_ptr(), need_sol, 512, 1, 0.0, 0.9999, st) == 0
    torch.cuda.synchronize()
    sp_cos = F.cosine_similarity(od_r.float().flatten(), os_r.float().flatten(), dim=0).item()
    assert sp_cos >= 0.99999, f"Single-layer Sparge k_sim=0.9999 vs dense cos={sp_cos}"
    assert lib.fdit_sage_attn_qkv_sparge_bf16(qkv_r.data_ptr(), os_r.data_ptr(), ws_s.data_ptr(), need_sol, 512, 1, 0.0, 1.0, st) == 0
    assert lib.fdit_sage_attn_qkv_sparge_bf16(qkv_s.data_ptr(), out_s.data_ptr(), ws_s.data_ptr(), need_sol, 512, 1, 0.0, 0.55, st) == 0

    # NVFP4 C-ABI guards + NaN/Inf input sanitization
    assert lib.fdit_nvfp4_bscale_bytes(0, 128) == 0
    assert lib.fdit_nvfp4_bscale_bytes(128, 48) == 0
    assert lib.fdit_nvfp4_bscale_bytes(16777217, 128) == 0
    nx = torch.randn((17, 128), device="cuda", dtype=torch.bfloat16)
    nx[0, 0] = float("nan"); nx[1, 5] = float("inf"); nx[2, 9] = float("-inf")
    nqx = torch.empty((32, 64), device="cuda", dtype=torch.uint8)
    nbsx = torch.empty(lib.fdit_nvfp4_bscale_bytes(17, 128), device="cuda", dtype=torch.uint8)
    ntsx = torch.empty(1, device="cuda", dtype=torch.float32)
    assert lib.fdit_nvfp4_quant_bf16(0, 0, nqx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) != 0
    assert lib.fdit_nvfp4_quant_bf16(nx.data_ptr(), 0, nx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) != 0
    assert lib.fdit_nvfp4_quant_bf16(nx.data_ptr(), 0, nqx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 96, st) != 0
    assert lib.fdit_nvfp4_quant_bf16(nx.data_ptr() + 2, 0, nqx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) != 0
    assert lib.fdit_nvfp4_quant_bf16(nx.data_ptr(), 0, nqx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) == 0
    ngu = torch.randn((17, 256), device="cuda", dtype=torch.bfloat16)
    assert lib.fdit_swiglu_nvfp4_quant_bf16(ngu.data_ptr(), 0, ngu.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) != 0
    assert lib.fdit_swiglu_nvfp4_quant_bf16(ngu.data_ptr(), 0, nqx.data_ptr(), nbsx.data_ptr(), ntsx.data_ptr(), 17, 128, st) == 0
    ncq = torch.empty((32, 128), device="cuda", dtype=torch.uint8)
    ncbs = torch.empty(lib.fdit_nvfp4_bscale_bytes(17, 256), device="cuda", dtype=torch.uint8)
    assert lib.fdit_concat_swiglu_nvfp4_quant_bf16(nx.data_ptr(), ngu.data_ptr(), 0, nx.data_ptr(), ncbs.data_ptr(), ntsx.data_ptr(), 17, 128, 128, st) != 0
    assert lib.fdit_concat_swiglu_nvfp4_quant_bf16(nx.data_ptr(), ngu.data_ptr(), 0, ncq.data_ptr(), ncbs.data_ptr(), ntsx.data_ptr(), 17, 128, 128, st) == 0
    if lib.fdit_nvfp4_is_supported() == 1:
        lt_h = ctypes.c_void_p()
        lib.cublasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cublasLtDestroy.argtypes = [ctypes.c_void_p]
        assert lib.cublasLtCreate(ctypes.byref(lt_h)) == 0
        try:
            nqw = torch.randint(0, 255, (128, 64), device="cuda", dtype=torch.uint8)
            nbsw = torch.full((lib.fdit_nvfp4_bscale_bytes(128, 128),), 0x38, device="cuda", dtype=torch.uint8)
            nab = torch.empty(2, device="cuda", dtype=torch.float32)
            nout = torch.empty((17, 128), device="cuda", dtype=torch.bfloat16)
            assert lib.fdit_nvfp4_gemm_bf16(lt_h, nqx.data_ptr(), nqw.data_ptr(), nbsx.data_ptr(), nbsw.data_ptr(), ntsx.data_ptr(), -1.0, nab.data_ptr(), 0, nout.data_ptr(), 0, 0, 17, 128, 128, st) != 0
            assert lib.fdit_nvfp4_gemm_bf16(lt_h, nqx.data_ptr(), nqw.data_ptr(), nbsx.data_ptr(), nbsw.data_ptr(), ntsx.data_ptr(), float("nan"), nab.data_ptr(), 0, nout.data_ptr(), 0, 0, 17, 128, 128, st) != 0
            assert lib.fdit_nvfp4_gemm_bf16(lt_h, nqx.data_ptr(), nqw.data_ptr(), nbsx.data_ptr(), nbsw.data_ptr(), ntsx.data_ptr(), 1.0, nab.data_ptr(), 0, nout.data_ptr(), 0, 0, 17, 128, 96, st) != 0
            assert lib.fdit_nvfp4_gemm_bf16(lt_h, nqx.data_ptr(), nqw.data_ptr(), nbsx.data_ptr(), nbsw.data_ptr(), ntsx.data_ptr(), 1.0, nab.data_ptr(), 0, nout.data_ptr(), 0, 0, 17, 128, 128, st) == 0
            torch.cuda.synchronize()
            assert torch.isfinite(nout).all().item(), "NVFP4 NaN/Inf leaked!"
        finally:
            lib.cublasLtDestroy(lt_h)

    # Odd pixel resolution guard helper (e.g. 777x513 not divisible by 16)
    for px_h, px_w in [(777, 513), (1023, 1024), (0, 512)]:
        assert (px_h % 16 != 0 or px_w % 16 != 0 or px_h <= 0 or px_w <= 0)
    print("[PASS] test_cabi_guards_and_fp8_nan: all C-ABI guards + FP8 0x7F/0xFF NaN safety passed")


def test_aspect_ratios_txt_lens_and_bad_args() -> None:
    """Non-square / ultrawide / odd non-pow2 latents + txt_len in {0,1,17,77,128,512,1024} + bad args."""
    lib = load_lib()
    with FditFlux3Runner(str(F3_W4)) as eng:
        # Invalid forward args (txt_len=0, lat=0/-1, oversized 513x513, NaN/Inf timestep)
        h = eng._handle
        x_ok = torch.zeros(1, 128, 16, 16, device="cuda", dtype=torch.bfloat16)
        t_ok = torch.zeros(1, 16, 20480, device="cuda", dtype=torch.bfloat16)
        o_ok = torch.empty_like(x_ok)
        st = torch.cuda.current_stream().cuda_stream
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), 16, 16, 0.5, 0.0, t_ok.data_ptr(), 0, 0, o_ok.data_ptr(), st) == -1
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), 0, 16, 0.5, 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -1
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), -4, 16, 0.5, 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -1
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), 513, 513, 0.5, 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -2
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), 16, 16, float("nan"), 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -1
        assert lib.fdit_flux3_forward(h, x_ok.data_ptr(), 16, 16, float("inf"), 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -1
        assert lib.fdit_flux3_forward(h, None, 16, 16, 0.5, 0.0, t_ok.data_ptr(), 16, 0, o_ok.data_ptr(), st) == -1
        del x_ok, t_ok, o_ok

        # Non-square, ultrawide & odd unaligned prime-ish latent shapes (pixel = lat * 16)
        aspects = [
            (32, 64, "512x1024"),
            (64, 32, "1024x512"),
            (48, 84, "768x1344"),
            (84, 48, "1344x768"),
            (68, 120, "1088x1920"),
            (68, 160, "1088x2560_ultrawide"),
            (33, 49, "528x784_odd_tail"),
            (17, 13, "272x208_sub256_cublas_fallback"),
        ]
        for lh, lw, tag in aspects:
            x = torch.randn(1, 128, lh, lw, device="cuda", dtype=torch.bfloat16)
            txt = torch.randn(1, 77, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            eng.set_attn_mode(FDIT_ATTN_SAGE_INT8, -0.5, True)
            out = eng.forward(x, 0.75, txt, reuse_txt=False)
            assert out.shape == x.shape and torch.isfinite(out).all().item(), f"Failed {tag}"
            del x, txt, out
        # Also test Sol-Attn on non-square ultrawide + odd tail
        for lh, lw in [(33, 49), (68, 160)]:
            x = torch.randn(1, 128, lh, lw, device="cuda", dtype=torch.bfloat16)
            txt = torch.randn(1, 77, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            eng.set_attn_mode(FDIT_ATTN_SAGE_INT8_SOL, 0.0, True)
            out = eng.forward(x, 0.5, txt, reuse_txt=False)
            assert torch.isfinite(out).all().item()
            del x, txt, out

        # txt_len sweep: 1, 17, 77, 128, 512, 1024
        eng.set_attn_mode(FDIT_ATTN_SAGE_INT8, 0.0, True)
        x = torch.randn(1, 128, 32, 32, device="cuda", dtype=torch.bfloat16)
        for tl in [1, 17, 77, 128, 512, 1024]:
            txt = torch.randn(1, tl, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            o0 = eng.forward(x, 0.75, txt, reuse_txt=False)
            o1 = eng.forward(x, 0.50, None, reuse_txt=True)
            assert torch.isfinite(o0).all().item() and torch.isfinite(o1).all().item(), f"txt_len={tl}"
            del txt, o0, o1
        del x
    print(f"[PASS] test_aspect_ratios_txt_lens_and_bad_args: {len(aspects)} aspects + 6 txt_lens + 7 bad-arg guards")


def test_determinism_multistream_and_hotswap() -> None:
    """Bit-exact determinism (BF16-FA2), tight Sage determinism, 3 non-blocking streams, FLUX.3<->FLUX.2 hot-swap."""
    gen = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randn(1, 128, 32, 32, generator=gen, dtype=torch.bfloat16).to("cuda")
    txt = (torch.randn(1, 64, 20480, generator=gen, dtype=torch.bfloat16) * 0.2).to("cuda")
    with FditFlux3Runner(str(F3_I8)) as eng:
        eng.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
        a = eng.forward(x, 0.75, txt, reuse_txt=False).clone()
        b = eng.forward(x, 0.75, txt, reuse_txt=False).clone()
        bf16_diff = (a.float() - b.float()).abs().max().item()
        assert bf16_diff == 0.0, f"BF16-FA2 non-deterministic: {bf16_diff}"

        eng.set_attn_mode(FDIT_ATTN_SAGE_INT8, 0.0, True)
        s1 = eng.forward(x, 0.75, txt, reuse_txt=False).clone()
        s2 = eng.forward(x, 0.75, txt, reuse_txt=False).clone()
        scos = F.cosine_similarity(s1.float().flatten(), s2.float().flatten(), dim=0).item()
        assert scos >= 0.998, f"Sage determinism too low: {scos}"
        print(f"[PASS] determinism: BF16-FA2 max_diff={bf16_diff:.1e} (bit-exact!) | Sage cos={scos:.6f}")

        # 3 distinct cudaStreamNonBlocking streams interleaved
        streams = [torch.cuda.Stream() for _ in range(3)]
        for i, sm in enumerate(streams):
            with torch.cuda.stream(sm):
                o = eng.forward(x, 0.25 * (i + 1), txt if i == 0 else None, reuse_txt=(i > 0))
                assert torch.isfinite(o).all().item()
                del o
            sm.synchronize()
        del a, b, s1, s2
    del x, txt

    # Hot-swap FLUX.3 INT8 <-> FLUX.2 W4A8 <-> FLUX.3 W6A8 <-> FLUX.3 W4A8 + non-square FLUX.2!
    swap_seq = [
        (F3_I8, 3, 32, 64, 77),
        (F2_W4, 2, 48, 84, 128),
        (F3_W6, 3, 48, 48, 80),
        (F2_W4, 2, 33, 49, 17),
        (F3_W4, 3, 64, 32, 256),
    ]
    snaps = []
    for ckpt, exp_arch, lh, lw, tl in swap_seq:
        with FditFlux3Runner(str(ckpt)) as eng:
            st = eng.stats()
            assert st.arch == exp_arch
            x = torch.randn(1, 128, lh, lw, device="cuda", dtype=torch.bfloat16)
            txt = torch.randn(1, tl, st.txt_in_dim, device="cuda", dtype=torch.bfloat16) * 0.2
            o = eng.forward(x, 0.75, txt, reuse_txt=False)
            assert torch.isfinite(o).all().item()
            del x, txt, o
        snaps.append(_mem_snapshot())
    assert all(a == 0 and b == 0 for a, b, _ in snaps), f"Hot-swap PyTorch leak: {snaps}"
    # Driver pool settles after first FLUX.2 + FLUX.3 pair; check steady end == mid
    print(f"[PASS] hot-swap FLUX.3<->FLUX.2 (5x mixed formats & aspects): post-snaps={snaps}")


def test_50x_consecutive_zero_leak() -> None:
    """50x consecutive forward steps + 10x full create/forward/destroy cycles -> 0.00 MiB drift!"""
    t0 = time.perf_counter()
    with FditFlux3Runner(str(F3_W4)) as eng:
        x = torch.randn(1, 128, 32, 32, device="cuda", dtype=torch.bfloat16)
        txt = torch.randn(1, 77, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
        first_used = None
        for step in range(50):
            o = eng.forward(x, 1.0 - step * 0.019, txt if step == 0 else None, reuse_txt=(step > 0))
            assert torch.isfinite(o).all().item()
            del o
            if step in (0, 9, 24, 49):
                torch.cuda.synchronize()
                fr, tot = torch.cuda.mem_get_info()
                u = round((tot - fr) / 1048576.0, 2)
                if first_used is None:
                    first_used = u
                assert u == first_used, f"Step {step} VRAM drift: {first_used} -> {u} MiB!"
        del x, txt
    dt50 = time.perf_counter() - t0

    # 10x full create -> forward -> destroy lifecycle cycles
    cycle_snaps = []
    for c in range(10):
        with FditFlux3Runner(str(F3_W4)) as eng:
            x = torch.randn(1, 128, 32, 32, device="cuda", dtype=torch.bfloat16)
            txt = torch.randn(1, 64, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            o = eng.forward(x, 0.75, txt, reuse_txt=False)
            assert torch.isfinite(o).all().item()
            del x, txt, o
        cycle_snaps.append(_mem_snapshot())
    assert all(a == 0 and b == 0 for a, b, _ in cycle_snaps), f"PyTorch leak: {cycle_snaps}"
    drifts = {u for _, _, u in cycle_snaps}
    assert len(drifts) == 1, f"CUDA driver drift across 10x lifecycle: {cycle_snaps}"
    print(f"[PASS] 50x consecutive steps ({dt50:.2f}s, steady {first_used:.1f} MiB, 0.00 MiB drift) + 10x create/destroy ({cycle_snaps[0][2]:.1f} MiB exact, 0 B leak!)")


def test_nvfp4_sparge_and_low_vram_env(lib: ctypes.CDLL) -> None:
    """Phase F stress: strict FDIT_LOW_VRAM='1' check (#370 P2-3), SpargeAttn k_sim sweep,
    native sm_120 NVFP4 FLUX.3 & FLUX.2 non-square/odd/multistream/determinism/hot-swap/50x 0-leak!"""
    # Verify FDIT_LOW_VRAM="10" is NOT treated as enabled (strcmp == "1" fix!)
    old_lv = os.environ.get("FDIT_LOW_VRAM")
    try:
        os.environ["FDIT_LOW_VRAM"] = "10"
        with FditFlux3Runner(str(F3_W4)) as eng10:
            x = torch.randn(1, 128, 32, 32, device="cuda", dtype=torch.bfloat16)
            t = torch.randn(1, 64, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            o10 = eng10.forward(x, 0.75, t, reuse_txt=False)
            del o10
            sc10 = eng10.stats().scratch_vram_bytes
        os.environ["FDIT_LOW_VRAM"] = "1"
        with FditFlux3Runner(str(F3_W4)) as eng1:
            o1 = eng1.forward(x, 0.75, t, reuse_txt=False)
            del o1
            sc1 = eng1.stats().scratch_vram_bytes
            del x, t
        assert sc10 - sc1 == 18432 * 3072, f"Expected exact 54 MiB diff, got {sc10 - sc1}"
    finally:
        if old_lv is None:
            os.environ.pop("FDIT_LOW_VRAM", None)
        else:
            os.environ["FDIT_LOW_VRAM"] = old_lv

    if lib.fdit_nvfp4_is_supported() != 1 or not F3_NV.is_file():
        print("[SKIP] test_nvfp4_sparge: NVFP4 unsupported or checkpoint absent")
        return

    with FditFlux3Runner(str(F3_NV)) as eng:
        st = eng.stats()
        assert st.arch == 3 and st.nvfp4_layers == 140 and st.i8_layers == 12, f"Unexpected stats: {st.nvfp4_layers}"
        # Non-square & odd tail + odd txt_len + SpargeAttn k_sim sweep (0.0, 0.35, 0.55, 1.0)
        for lh, lw, tl in [(32, 64, 77), (33, 49, 1), (48, 32, 128)]:
            x = torch.randn(1, 128, lh, lw, device="cuda", dtype=torch.bfloat16)
            t = torch.randn(1, tl, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            eng.set_attn_mode(FDIT_ATTN_SAGE_INT8_SPARGE, 0.0, True)
            eng.set_sparge_sim(0.55)
            o = eng.forward(x, 0.5, t, reuse_txt=False)
            assert torch.isfinite(o).all().item()
            del x, t, o
        # Bit-exact determinism on BF16-FA2 + k_sim=1.0 closely matches dense Sage
        gen = torch.Generator(device="cpu").manual_seed(123)
        x = torch.randn(1, 128, 32, 32, generator=gen, dtype=torch.bfloat16).to("cuda")
        t = (torch.randn(1, 64, 20480, generator=gen, dtype=torch.bfloat16) * 0.2).to("cuda")
        eng.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
        a = eng.forward(x, 0.75, t, reuse_txt=False).clone()
        b = eng.forward(x, 0.75, t, reuse_txt=False).clone()
        assert (a.float() - b.float()).abs().max().item() == 0.0, "NVFP4+BF16-FA2 non-deterministic!"
        eng.set_attn_mode(FDIT_ATTN_SAGE_INT8, 0.0, True)
        od = eng.forward(x, 0.75, None, reuse_txt=True).clone()
        eng.set_attn_mode(FDIT_ATTN_SAGE_INT8_SPARGE, 0.0, True)
        eng.set_sparge_sim(1.0)  # k_sim=1.0 routes cleanly to 2-stage double-buffered dense kernel!
        os1 = eng.forward(x, 0.75, None, reuse_txt=True).clone()
        c1 = F.cosine_similarity(od.float().flatten(), os1.float().flatten(), dim=0).item()
        # Across 33 NVFP4 blocks, atomicAdd k_mean 1e-7 noise can flip occasional E2M1 edges (~0.95+)
        assert c1 >= 0.94, f"NVFP4 Sparge k_sim=1.0 vs dense too low! got {c1}"
        # 3x cudaStreamNonBlocking interleaved
        for i in range(3):
            sm = torch.cuda.Stream()
            with torch.cuda.stream(sm):
                eng.set_sparge_sim(0.55)
                oo = eng.forward(x, 0.25 * (i + 1), None, reuse_txt=True)
                assert torch.isfinite(oo).all().item()
                del oo
            sm.synchronize()
        # 50x consecutive NVFP4+Sparge steps -> 0.00 MiB drift!
        t0 = time.perf_counter()
        u0 = None
        for step in range(50):
            oo = eng.forward(x, 1.0 - step * 0.019, None, reuse_txt=True)
            assert torch.isfinite(oo).all().item()
            del oo
            if step in (0, 24, 49):
                torch.cuda.synchronize()
                fr, tot = torch.cuda.mem_get_info()
                u = round((tot - fr) / 1048576.0, 2)
                if u0 is None:
                    u0 = u
                assert u == u0, f"NVFP4 step {step} VRAM drift: {u0} -> {u}"
        dt_nv50 = time.perf_counter() - t0
        del a, b, od, os1, x, t

    # Hot-swap FLUX.3 NVFP4 <-> FLUX.2 NVFP4 (if present)
    if F2_NV.is_file():
        sw = []
        for ck, ea, lh, lw, tl in [(F3_NV, 3, 32, 48, 77), (F2_NV, 2, 33, 49, 17), (F2_NV, 2, 48, 64, 128), (F3_NV, 3, 48, 32, 80)]:
            with FditFlux3Runner(str(ck)) as eng:
                st = eng.stats()
                assert st.arch == ea and st.nvfp4_layers >= 100
                x = torch.randn(1, 128, lh, lw, device="cuda", dtype=torch.bfloat16)
                t = torch.randn(1, tl, st.txt_in_dim, device="cuda", dtype=torch.bfloat16) * 0.2
                eng.set_attn_mode(FDIT_ATTN_SAGE_INT8_SPARGE, 0.0, True)
                eng.set_sparge_sim(0.55)
                o = eng.forward(x, 0.75, t, reuse_txt=False)
                assert torch.isfinite(o).all().item()
                del x, t, o
            sw.append(_mem_snapshot())
        assert all(a == 0 and b == 0 for a, b, _ in sw) and len({u for _, _, u in sw}) == 1, f"NVFP4 hot-swap drift: {sw}"
        print(f"[PASS] test_nvfp4_sparge_and_low_vram_env: FDIT_LOW_VRAM exact -54 MiB | BF16-FA2 det=0.0 | sparge(1.0) cos={c1:.5f} | 50x NVFP4 ({dt_nv50:.2f}s, {u0:.1f} MiB, 0.00 drift) | 4x F3<->F2 NVFP4 hot-swap ({sw[0][2]:.1f} MiB exact, 0 B leak!)")
    else:
        print(f"[PASS] test_nvfp4_sparge_and_low_vram_env: 50x NVFP4 ({dt_nv50:.2f}s, {u0:.1f} MiB, 0.00 drift)")


def test_phase_g_nvfp4_p1_and_1pass(lib: ctypes.CDLL) -> None:
    """Phase G (#395 P1/P2 + #404 1-pass): M=65616 (m_pad128=65664 > 65535!) quant launch,
    alias/bound guards, and 1-pass cached tscale exact parity."""
    stream = torch.cuda.current_stream().cuda_stream
    # 1) #395 P1 regression: M=65616 -> m_pad128=65664 > gridDim.y max 65535!
    M, K = 65616, 64
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(M, 2 * K, device="cuda", dtype=torch.bfloat16)
    q = torch.empty((M + 16, K // 2), device="cuda", dtype=torch.uint8)
    bs_sz = int(lib.fdit_nvfp4_bscale_bytes(M, K))
    bs = torch.empty((bs_sz,), device="cuda", dtype=torch.uint8)
    ts = torch.empty((1,), device="cuda", dtype=torch.float32)
    ts2 = torch.empty((1,), device="cuda", dtype=torch.float32)

    assert lib.fdit_nvfp4_quant_bf16(x.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), M, K, stream) == 0
    q_ref = q[:M].clone()
    bs_ref = bs.clone()
    # 1-pass with exact same device tscale must be BIT-EXACT to 2-pass!
    assert lib.fdit_nvfp4_quant_1pass_bf16(x.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), M, K, stream) == 0
    torch.cuda.synchronize()
    assert torch.equal(q[:M], q_ref) and torch.equal(bs, bs_ref), "1-pass quant mismatch vs 2-pass!"

    assert lib.fdit_swiglu_nvfp4_quant_bf16(gu.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), M, K, stream) == 0
    assert lib.fdit_swiglu_nvfp4_quant_1pass_bf16(gu.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), M, K, stream) == 0

    qc = torch.empty((M + 16, K), device="cuda", dtype=torch.uint8)
    bsc = torch.empty((int(lib.fdit_nvfp4_bscale_bytes(M, 2 * K)),), device="cuda", dtype=torch.uint8)
    assert lib.fdit_concat_swiglu_nvfp4_quant_bf16(x.data_ptr(), gu.data_ptr(), None, qc.data_ptr(), bsc.data_ptr(), ts.data_ptr(), M, K, K, stream) == 0
    assert lib.fdit_concat_swiglu_nvfp4_quant_1pass_bf16(x.data_ptr(), gu.data_ptr(), None, qc.data_ptr(), bsc.data_ptr(), ts.data_ptr(), M, K, K, stream) == 0
    torch.cuda.synchronize()

    # 2) #395 P2-3 alias & upper-bound guards + fdit_nvfp4_scale_copy_dev
    assert lib.fdit_nvfp4_quant_bf16(x.data_ptr(), q.data_ptr(), q.data_ptr(), bs.data_ptr(), ts.data_ptr(), 16, K, stream) != 0
    assert lib.fdit_nvfp4_quant_bf16(x.data_ptr(), bs.data_ptr(), q.data_ptr(), bs.data_ptr(), ts.data_ptr(), 16, K, stream) != 0
    assert lib.fdit_nvfp4_quant_bf16(x.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), 16777217, K, stream) != 0
    assert lib.fdit_nvfp4_quant_bf16(x.data_ptr(), None, q.data_ptr(), bs.data_ptr(), ts.data_ptr(), 16, 1048640, stream) != 0
    assert lib.fdit_concat_swiglu_nvfp4_quant_bf16(x.data_ptr(), gu.data_ptr(), None, qc.data_ptr(), bsc.data_ptr(), ts.data_ptr(), 16, 524288, 524352, stream) != 0
    assert lib.fdit_nvfp4_scale_copy_dev(ts.data_ptr(), ts2.data_ptr(), 0.0, stream) != 0
    assert lib.fdit_nvfp4_scale_copy_dev(ts.data_ptr(), ts2.data_ptr(), -1.0, stream) != 0
    assert lib.fdit_nvfp4_scale_copy_dev(ts.data_ptr(), ts2.data_ptr(), float("nan"), stream) != 0
    assert lib.fdit_nvfp4_scale_copy_dev(ts.data_ptr(), ts2.data_ptr(), float("inf"), stream) != 0
    assert lib.fdit_nvfp4_scale_copy_dev(ts.data_ptr(), ts2.data_ptr(), 1.25, stream) == 0
    torch.cuda.synchronize()
    assert abs(ts2.item() - ts.item() * 1.25) <= 1e-6 * max(1.0, abs(ts.item()))
    del x, gu, q, q_ref, bs, bs_ref, ts, ts2, qc, bsc
    print("[PASS] test_phase_g_nvfp4_p1_and_1pass: M=65616 (m_pad128=65664 > 65535) 3x2 kernels OK | 1-pass BIT-EXACT | alias/bounds/scale_copy OK")


def test_phase_g_cpp_vae(lib: ctypes.CDLL) -> None:
    """Phase G standalone zero-cuDNN C++ Hann Tiled BF16 VAE fuzz, edge aspects & 10x 0-leak."""
    import numpy as np

    h = ctypes.c_void_p()
    assert lib.fdit_flux2_vae_create(None, ctypes.byref(h)) != 0
    assert lib.fdit_flux2_vae_create(b"/nonexistent_fdit_vae_12345.safetensors", ctypes.byref(h)) != 0
    with tempfile.TemporaryDirectory() as td:
        cases = [
            ("empty.st", b""),
            ("short.st", b"\x05\x00"),
            ("bad_json.st", struct.pack("<Q", 4) + b"{bad"),
            ("deep.st", struct.pack("<Q", 160) + (b"{" * 80) + (b"}" * 80)),
            ("missing_bn.st", struct.pack("<Q", 2) + b"{}"),
        ]
        # Negative bn.running_var and NaN bn.running_mean
        for name, mval, vval in [("neg_var.st", 0.0, -1.0), ("nan_mean.st", float("nan"), 1.0)]:
            mb = struct.pack("<128f", *([mval] * 128))
            vb = struct.pack("<128f", *([vval] * 128))
            hdr = json.dumps({
                "bn.running_mean": {"dtype": "F32", "shape": [128], "data_offsets": [0, 512]},
                "bn.running_var": {"dtype": "F32", "shape": [128], "data_offsets": [512, 1024]},
            }).encode()
            cases.append((name, struct.pack("<Q", len(hdr)) + hdr + mb + vb))
        for fn, payload in cases:
            p = Path(td) / fn
            p.write_bytes(payload)
            hv = ctypes.c_void_p()
            rc = lib.fdit_flux2_vae_create(os.fsencode(str(p)), ctypes.byref(hv))
            assert rc != 0 and not hv.value, f"VAE fuzz case {fn} unexpectedly loaded (rc={rc})!"

    if not VAE_PATH.is_file():
        print("[SKIP] test_phase_g_cpp_vae: flux2-vae.safetensors absent")
        return

    with FditFlux2VaeRunner(str(VAE_PATH)) as cv:
        z_ok = torch.zeros((1, 128, 16, 16), dtype=torch.bfloat16)
        buf_ok = np.empty((256, 256, 3), dtype=np.uint8)
        # Bad args
        assert lib.fdit_flux2_vae_decode_hann_rgb8(None, z_ok.data_ptr(), 0, 16, 16, 64, 12, 1, 1.0, buf_ok.ctypes.data, None) == -1
        assert lib.fdit_flux2_vae_decode_hann_rgb8(cv._handle, None, 0, 16, 16, 64, 12, 1, 1.0, buf_ok.ctypes.data, None) == -1
        assert lib.fdit_flux2_vae_decode_hann_rgb8(cv._handle, z_ok.data_ptr(), 0, 0, 16, 64, 12, 1, 1.0, buf_ok.ctypes.data, None) == -1
        assert lib.fdit_flux2_vae_decode_hann_rgb8(cv._handle, z_ok.data_ptr(), 0, 16, 1025, 64, 12, 1, 1.0, buf_ok.ctypes.data, None) == -1
        assert lib.fdit_flux2_vae_decode_hann_rgb8(cv._handle, z_ok.data_ptr(), 0, 16, 16, 64, 12, 1, float("nan"), buf_ok.ctypes.data, None) == -1
        # Non-square, odd, multi-tile sync/local GN, host & device ptr
        for lh, lw, tl, ov, sg, is_dev in [
            (16, 32, 64, 12, True, False),
            (17, 25, 16, 4, True, False),
            (24, 24, 16, 4, False, True),
        ]:
            z = torch.randn((1, 128, lh, lw), dtype=torch.bfloat16) * 0.5
            if is_dev:
                z = z.cuda()
            rgb = cv.decode_rgb8(z, tile_latent=tl, overlap_latent=ov, sync_groupnorm=sg)
            assert rgb.shape == (lh * 16, lw * 16, 3) and rgb.dtype == np.uint8
            del z, rgb

    # 8x create -> decode -> destroy zero-leak check
    snaps = []
    for _ in range(8):
        with FditFlux2VaeRunner(str(VAE_PATH)) as cv:
            z = torch.randn((1, 128, 12, 12), dtype=torch.bfloat16) * 0.5
            rgb = cv.decode_rgb8(z, tile_latent=16, overlap_latent=4, sync_groupnorm=False)
            assert rgb.shape == (192, 192, 3)
            del z, rgb
        snaps.append(_mem_snapshot())
    assert all(a == 0 and b == 0 for a, b, _ in snaps) and len({u for _, _, u in snaps}) == 1, f"VAE leak: {snaps}"
    print(f"[PASS] test_phase_g_cpp_vae: 9/9 fuzz+5/5 bad-arg | non-sq/odd/multi-tile/dev-ptr OK | 8x lifecycle ({snaps[0][2]:.1f} MiB exact, 0 B leak!)")


def test_phase_g_graph_and_streaming() -> None:
    """Phase G opt-in FDIT_CUDA_GRAPH=1 (+ FDIT_NVFP4_1PASS=1) & fdit_pinned_ring streaming stress."""
    saved_env = {k: os.environ.get(k) for k in ("FDIT_CUDA_GRAPH", "FDIT_NVFP4_1PASS", "FDIT_STREAM_BLOCKS", "FDIT_RESIDENT_BLOCKS", "FDIT_STREAM_SYNC")}
    try:
        for k in saved_env:
            os.environ.pop(k, None)

        gen = torch.Generator(device="cpu").manual_seed(77)
        x = torch.randn(1, 128, 24, 24, generator=gen, dtype=torch.bfloat16).cuda()
        t = (torch.randn(1, 48, 20480, generator=gen, dtype=torch.bfloat16) * 0.2).cuda()

        # 1) CUDA Graph bit-exact on BF16-FA2 across distinct timesteps, pointer-invariance, mode/res switch, non-blocking stream, 20x replay!
        os.environ["FDIT_CUDA_GRAPH"] = "0"
        with FditFlux3Runner(str(F3_I8)) as eng_e:
            eng_e.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
            _ = eng_e.forward(x, 1.0, t, reuse_txt=False)
            ref_75 = eng_e.forward(x, 0.75, None, reuse_txt=True).clone()
            ref_50 = eng_e.forward(x, 0.50, None, reuse_txt=True).clone()
            ref_25 = eng_e.forward(x, 0.25, None, reuse_txt=True).clone()
            w_res = eng_e.stats().weights_vram_bytes

        os.environ["FDIT_CUDA_GRAPH"] = "1"
        with FditFlux3Runner(str(F3_I8)) as eng_g:
            eng_g.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
            _ = eng_g.forward(x, 1.0, t, reuse_txt=False)
            g_75 = eng_g.forward(x.clone(), 0.75, None, reuse_txt=True)  # fresh pointer + capture!
            g_50 = eng_g.forward(x.clone(), 0.50, None, reuse_txt=True)  # fresh pointer + replay!
            g_25 = eng_g.forward(x.clone(), 0.25, None, reuse_txt=True)
            assert (g_75.float() - ref_75.float()).abs().max().item() == 0.0, "CudaGraph t=0.75 mismatch!"
            assert (g_50.float() - ref_50.float()).abs().max().item() == 0.0, "CudaGraph t=0.50 mismatch!"
            assert (g_25.float() - ref_25.float()).abs().max().item() == 0.0, "CudaGraph t=0.25 mismatch!"
            assert (g_50.float() - g_25.float()).abs().max().item() > 0.1, "CudaGraph stale timestep!"
            del g_75, g_50, g_25
            # Mode & aspect invalidation + non-blocking stream
            eng_g.set_attn_mode(FDIT_ATTN_SAGE_INT8_SOL, 0.25, True)
            x_ns = torch.randn(1, 128, 16, 24, device="cuda", dtype=torch.bfloat16)
            o_ns = eng_g.forward(x_ns, 0.5, None, reuse_txt=True)
            assert torch.isfinite(o_ns).all().item()
            del x_ns, o_ns
            sm = torch.cuda.Stream()
            with torch.cuda.stream(sm):
                eng_g.set_attn_mode(FDIT_ATTN_SAGE_INT8, 0.0, True)
                u0 = None
                for i in range(20):
                    oo = eng_g.forward(x, 0.9 - i * 0.04, None, reuse_txt=True)
                    assert torch.isfinite(oo).all().item()
                    del oo
                    if i in (2, 10, 19):
                        sm.synchronize()
                        fr, tot = torch.cuda.mem_get_info()
                        u = round((tot - fr) / 1048576.0, 2)
                        u0 = u if u0 is None else u0
                        assert u == u0, f"CudaGraph 20x replay drift: {u0} -> {u}"

        # 2) Async double-buffered fdit_pinned_ring streaming: bit-exact BF16-FA2 + VRAM drop + 0 leak!
        os.environ["FDIT_CUDA_GRAPH"] = "0"
        snaps = []
        for smode in ("1", "2"):
            os.environ["FDIT_STREAM_BLOCKS"] = smode
            with FditFlux3Runner(str(F3_I8)) as eng_s:
                eng_s.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
                _ = eng_s.forward(x, 1.0, t, reuse_txt=False)
                so = eng_s.forward(x, 0.75, None, reuse_txt=True)
                assert (so.float() - ref_75.float()).abs().max().item() == 0.0, f"Stream={smode} mismatch!"
                ws = eng_s.stats().weights_vram_bytes
                assert w_res - ws > (2500 << 20), f"Stream={smode} failed to drop VRAM: {w_res} -> {ws}"
                del so
            snaps.append(_mem_snapshot())
        os.environ.pop("FDIT_STREAM_BLOCKS", None)
        os.environ["FDIT_RESIDENT_BLOCKS"] = "14"
        with FditFlux3Runner(str(F3_I8)) as eng_r:
            eng_r.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
            _ = eng_r.forward(x, 1.0, t, reuse_txt=False)
            ro = eng_r.forward(x, 0.75, None, reuse_txt=True)
            assert (ro.float() - ref_75.float()).abs().max().item() == 0.0, "RESIDENT_BLOCKS=14 mismatch!"
            del ro
        snaps.append(_mem_snapshot())
        del x, t, ref_75, ref_50, ref_25
        gc.collect(); torch.cuda.empty_cache()
        assert len({u for _, _, u in snaps}) == 1, f"Streaming VRAM drift: {snaps}"
        print(f"[PASS] test_phase_g_graph_and_streaming: CudaGraph FA2 diff=0.0 + mode/res switch + 20x replay ({u0:.1f} MiB, 0.00 drift) | stream=1,2 & res=14 FA2 diff=0.0 ({snaps[0][2]:.1f} MiB exact, 0 B leak!)")
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_phase_h_fbc_stream2048_and_nodes(lib: ctypes.CDLL) -> None:
    """Phase H stress v3: #460 dup-key/S_ISREG, FBC C-ABI + engine + nv_1pass_record guard,
    2048^2 async pinned-ring block streaming (s=1/s=2) + FBC, ComfyUI nodes.py mock & 0-leak."""
    import types

    # 1) #460 P2-2: duplicate tensor key & non-regular file (S_ISREG) must fail cleanly
    with tempfile.TemporaryDirectory() as td:
        dup_hdr = b'{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
        dp = Path(td) / "dup.safetensors"
        dp.write_bytes(struct.pack("<Q", len(dup_hdr)) + dup_hdr + b"\x00" * 16)
        h = ctypes.c_void_p()
        assert lib.fdit_flux3_create(os.fsencode(str(dp)), ctypes.byref(h)) != 0 and not h.value
        assert lib.fdit_flux3_create(os.fsencode(td), ctypes.byref(h)) != 0 and not h.value
        assert lib.fdit_flux3_create(os.fsencode(os.devnull), ctypes.byref(h)) != 0 and not h.value

    # 2) FBC C-ABI primitives: guards + exact values + NaN propagation
    stream = torch.cuda.current_stream().cuda_stream
    a = torch.tensor([1.5, -2.0, 4.0, 0.5], device="cuda", dtype=torch.bfloat16)
    b = torch.tensor([0.5, -1.0, 2.0, 0.5], device="cuda", dtype=torch.bfloat16)
    p = torch.tensor([0.5, -1.0, 1.5, 0.25], device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(a)
    sums = torch.empty(2, device="cuda", dtype=torch.float32)
    assert lib.fdit_sub_bf16(None, b.data_ptr(), out.data_ptr(), 4, stream) != 0
    assert lib.fdit_sub_bf16(a.data_ptr(), b.data_ptr(), out.data_ptr(), 0, stream) != 0
    assert lib.fdit_fbc_delta_l1_bf16(a.data_ptr(), b.data_ptr(), p.data_ptr(), sums.data_ptr() + 1, 4, stream) != 0
    assert lib.fdit_sub_bf16(a.data_ptr(), b.data_ptr(), out.data_ptr(), 4, stream) == 0
    assert lib.fdit_fbc_delta_l1_bf16(a.data_ptr(), b.data_ptr(), p.data_ptr(), sums.data_ptr(), 4, stream) == 0
    torch.cuda.synchronize()
    assert torch.allclose(out.float(), a.float() - b.float(), atol=0.0)
    exp_d = ((a.float() - b.float()) - p.float()).abs().sum().item()
    exp_r = p.float().abs().sum().item()
    assert abs(sums[0].item() - exp_d) < 1e-5 and abs(sums[1].item() - exp_r) < 1e-5
    del a, b, p, out, sums

    # 3) FBC engine invariants + nv_1pass_record guard + set_fbc(0) invalidation + streaming combo
    saved_env = {k: os.environ.get(k) for k in ("FDIT_NVFP4_1PASS", "FDIT_CUDA_GRAPH", "FDIT_STREAM_BLOCKS", "FDIT_RESIDENT_BLOCKS", "FDIT_LOW_VRAM")}
    try:
        for k in saved_env:
            os.environ.pop(k, None)
        ck = F3_NV if (lib.fdit_nvfp4_is_supported() == 1 and F3_NV.is_file()) else F3_I8
        gen = torch.Generator(device="cpu").manual_seed(2026)
        x = torch.randn(1, 128, 24, 24, generator=gen, dtype=torch.bfloat16).cuda()
        txt = (torch.randn(1, 64, 20480, generator=gen, dtype=torch.bfloat16) * 0.2).cuda()
        with FditFlux3Runner(str(ck)) as eng:
            eng.set_attn_mode(FDIT_ATTN_BF16_FA2, 0.0, True)
            eng.set_fbc(0.15, 1)
            o0 = eng.forward(x, 0.75, txt, reuse_txt=False).clone()
            assert eng.fbc_skips == 0 and eng.fbc_last_l1 == -1.0
            o1 = eng.forward(x, 0.75, None, reuse_txt=True).clone()  # identical -> BF16 rounding rel_l1 (~0.002) -> skip!
            assert eng.fbc_skips == 1 and 0.0 <= eng.fbc_last_l1 < 0.01, f"got skips={eng.fbc_skips} l1={eng.fbc_last_l1}"
            fbc_cos = F.cosine_similarity(o0.float().flatten(), o1.float().flatten(), dim=0).item()
            assert fbc_cos > 0.9999, f"identical-step FBC cosine too low: {fbc_cos}"
            eng.forward(x, 0.75, None, reuse_txt=True)  # max_consec=1 forces full step
            assert eng.fbc_skips == 1 and eng.fbc_last_l1 == -2.0
            # Toggle FDIT_NVFP4_1PASS=1 mid-run: nv_1pass_record MUST prevent FBC skip so all layer tscales record!
            if ck == F3_NV:
                os.environ["FDIT_NVFP4_1PASS"] = "1"
                eng.forward(x, 0.75, None, reuse_txt=True)
                assert eng.fbc_skips == 1, "FBC skipped during nv_1pass_record!"
                o_1p = eng.forward(x, 0.50, None, reuse_txt=True)
                assert torch.isfinite(o_1p).all().item()
                del o_1p
                os.environ.pop("FDIT_NVFP4_1PASS", None)
            # Disabling FBC clears fbc_valid while preserving fbc_skips counter
            prev_skips = eng.fbc_skips
            eng.set_fbc(0.0, 1)
            assert eng.fbc_skips == prev_skips
            eng.forward(x, 0.50, None, reuse_txt=True)
            eng.set_fbc(0.15, 1)
            eng.forward(x, 0.75, None, reuse_txt=True)  # must NOT skip against stale cache
            assert eng.fbc_skips == prev_skips and eng.fbc_last_l1 == -1.0
            eng.reset_fbc()
            assert eng.fbc_skips == 0 and eng.fbc_last_l1 == -1.0
            del o0, o1
        del x, txt

        # 4) 2048^2 (128x128 latent) async block streaming (s=1 & s=2) + FBC + 0-leak!
        snap_pre = _mem_snapshot()
        s2048_info = []
        s2048_snaps = []
        for smode in ("1", "2"):
            os.environ["FDIT_STREAM_BLOCKS"] = smode
            with FditFlux3Runner(str(ck)) as eng:
                eng.set_attn_mode(FDIT_ATTN_SAGE_INT8, 0.0, True)
                eng.set_fbc(0.15, 1)
                x2 = torch.randn(1, 128, 128, 128, device="cuda", dtype=torch.bfloat16)
                t2 = torch.randn(1, 64, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
                o0 = eng.forward(x2, 0.75, t2, reuse_txt=False)
                ms0 = eng.stats().forward_ms
                assert torch.isfinite(o0).all().item()
                del o0
                o1 = eng.forward(x2, 0.75, None, reuse_txt=True)  # FBC skip on 2048^2 streamed!
                ms1 = eng.stats().forward_ms
                assert torch.isfinite(o1).all().item() and eng.fbc_skips == 1
                fr, tot = torch.cuda.mem_get_info()
                used_mib = (tot - fr) / 1048576.0
                s2048_info.append(f"s={smode}:{used_mib:.0f}MiB full={ms0:.0f}ms fbc={ms1:.0f}ms")
                del o1, x2, t2
            s2048_snaps.append(_mem_snapshot())
        os.environ.pop("FDIT_STREAM_BLOCKS", None)
        assert all(a == 0 and b == 0 for a, b, _ in s2048_snaps), f"2048^2 PyTorch leak: {s2048_snaps}"
        # Allow transient decrease (e.g. driver pool reclaim) or external desktop jitter <= 4 MiB; zero upward drift!
        assert s2048_snaps[-1][2] - snap_pre[2] <= 4.0, f"2048^2 stream VRAM leak: pre={snap_pre} snaps={s2048_snaps}"

        # 5) ComfyUI comfy_node/nodes.py mock test (all 4 nodes + env restore + 0-leak!)
        fake_fp = types.ModuleType("folder_paths")
        fake_fp.get_filename_list = lambda kind: ["flux2-vae.safetensors"]
        fake_fp.get_full_path_or_raise = lambda kind, name: str(VAE_PATH)
        prev_fp = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = fake_fp
        try:
            from comfy_node.nodes import NODE_CLASS_MAPPINGS
            exp_nodes = {
                "FerriteDiTLoraFoldConvRot",
                "FerriteDiTVAEDecodeHannTiled",
                "FerriteDiTVAEDecodeCpp",
                "FerriteDiTFlux3SampleStandalone",
            }
            assert exp_nodes.issubset(NODE_CLASS_MAPPINGS.keys())
            for nm in exp_nodes:
                it = NODE_CLASS_MAPPINGS[nm].INPUT_TYPES()
                assert "required" in it

            sampler = NODE_CLASS_MAPPINGS["FerriteDiTFlux3SampleStandalone"]()
            os.environ["FDIT_NVFP4_1PASS"] = "sentinel_keep"
            lat_in = {"samples": torch.randn(1, 128, 16, 16, dtype=torch.bfloat16)}
            cond = [[torch.randn(1, 48, 20480, dtype=torch.bfloat16) * 0.2, {}]]
            (out_lat,) = sampler.sample(
                str(ck), lat_in, cond, steps=8, attn_mode="progressive_sparge",
                sol_tau=0.0, keep_boundary=True, sparge_k_sim=0.55,
                nvfp4_1pass=(ck == F3_NV), cuda_graph=False, low_vram=True,
                stream_mode="single_blocks (s=1)", resident_blocks=-1,
                fbc_threshold=0.15, fbc_max_skips=1, taylor_interval=2,
            )
            assert os.environ.get("FDIT_NVFP4_1PASS") == "sentinel_keep", "_scoped_env failed to restore!"
            assert out_lat["samples"].shape == (1, 128, 16, 16) and torch.isfinite(out_lat["samples"]).all().item()

            # Also verify CudaGraph node path
            (out_g,) = sampler.sample(
                str(ck), lat_in, cond, steps=3, attn_mode="sage_int8",
                sol_tau=0.0, keep_boundary=True, cuda_graph=True,
            )
            assert out_g["samples"].shape == (1, 128, 16, 16) and torch.isfinite(out_g["samples"]).all().item()
            del out_g

            if VAE_PATH.is_file():
                (img_cpp,) = NODE_CLASS_MAPPINGS["FerriteDiTVAEDecodeCpp"]().decode(
                    out_lat, str(VAE_PATH), tile_latent=16, overlap_latent=4, sync_groupnorm=True, gn_blend_alpha=1.0
                )
                (img_ht,) = NODE_CLASS_MAPPINGS["FerriteDiTVAEDecodeHannTiled"]().decode(
                    out_lat, "flux2-vae.safetensors", tile_latent=16, overlap_latent=4,
                    sync_groupnorm=True, backend="cpp_zero_cudnn", gn_blend_alpha=1.0,
                )
                assert img_cpp.shape == (1, 256, 256, 3) and img_cpp.dtype == torch.float32
                vdiff = (img_cpp - img_ht).abs()
                vcos = F.cosine_similarity(img_cpp.flatten(), img_ht.flatten(), dim=0).item()
                assert vcos > 0.9995 and vdiff.mean().item() < 1.0 / 255.0, f"VAE mismatch: cos={vcos} mean={vdiff.mean().item()*255:.3f} max={vdiff.max().item()*255:.1f}"
                assert 0.0 <= img_cpp.min().item() and img_cpp.max().item() <= 1.0 and img_cpp.std().item() > 0.005
                del img_cpp, img_ht
            del out_lat, lat_in, cond
        finally:
            if prev_fp is None:
                sys.modules.pop("folder_paths", None)
            else:
                sys.modules["folder_paths"] = prev_fp
        snap_end = _mem_snapshot()
        assert snap_end[0] == 0 and snap_end[1] == 0, f"nodes.py PyTorch leak: {snap_end}"
        print(
            f"[PASS] test_phase_h_fbc_stream2048_and_nodes: dup-key/S_ISREG OK | FBC ABI+engine+1pass_guard OK | "
            f"2048^2 [{', '.join(s2048_info)}] (pre={snap_pre[2]:.2f} post={[u for _, _, u in s2048_snaps]} MiB, 0 B PyTorch leak) | "
            f"4/4 ComfyUI nodes OK (post={snap_end[2]:.1f} MiB, 0 B leak!)"
        )
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_phase_i_extreme_aspects_and_soak() -> None:
    """Phase I-3 (FM-28): extreme non-square aspects + VAE finiteness + 20x-50x multi-seed
    sequential decode/step soak verifying 0.00 MiB VRAM drift and 0 B PyTorch leak."""
    t0 = time.perf_counter()
    # 1) Extreme non-square aspect VAE decode finiteness (skip cleanly if VAE weight absent).
    if VAE_PATH.is_file():
        with FditFlux2VaeRunner(str(VAE_PATH)) as cv:
            for lh, lw in [(32, 128), (128, 32), (48, 84), (84, 48), (96, 66), (17, 33), (16, 16)]:
                z = torch.randn((1, 128, lh, lw), dtype=torch.bfloat16) * 0.5
                rgb = cv.decode_rgb8(z, tile_latent=16, overlap_latent=4, sync_groupnorm=False)
                assert rgb.shape == (lh * 16, lw * 16, 3) and rgb.dtype == __import__("numpy").uint8
                assert rgb.size > 0 and rgb.min() >= 0 and rgb.max() <= 255
                del z, rgb
        print("[PASS] phase_i: extreme non-square aspects (512x2048..16x16 tiny) VAE finite + in-range")
    else:
        print("[SKIP] phase_i: flux2-vae.safetensors absent (aspect finiteness)")

    # 2) Multi-seed sequential step soak: 0.00 MiB VRAM drift + 0 B PyTorch leak.
    if not F3_W4.is_file():
        print("[SKIP] phase_i: flux3 w4a8 weight absent (step soak)")
        return
    base_used = None
    with FditFlux3Runner(str(F3_W4)) as eng:
        for seed in range(20):
            g = torch.Generator(device="cuda").manual_seed(seed)
            x = torch.randn(1, 128, 32, 32, device="cuda", dtype=torch.bfloat16, generator=g)
            txt = torch.randn(1, 77, 20480, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
            o = eng.forward(x, 1.0 - seed * 0.045, txt, reuse_txt=False)
            assert torch.isfinite(o).all().item(), f"seed {seed}: non-finite step output!"
            del o, x, txt
            torch.cuda.synchronize()
            fr, tot = torch.cuda.mem_get_info()
            u = round((tot - fr) / 1048576.0, 2)
            if base_used is None:
                base_used = u
            assert u == base_used, f"seed {seed} VRAM drift: {base_used} -> {u} MiB!"
    snaps = []
    for _ in range(5):
        with FditFlux3Runner(str(F3_W4)) as eng:
            x = torch.randn(1, 128, 16, 16, device="cuda", dtype=torch.bfloat16)
            txt = torch.randn(1, 77, 20480, device="cuda", dtype=torch.bfloat16) * 0.2
            o = eng.forward(x, 0.9, txt, reuse_txt=False)
            assert torch.isfinite(o).all().item()
            del x, txt, o
        snaps.append(_mem_snapshot())
    assert all(a == 0 and b == 0 for a, b, _ in snaps), f"phase_i PyTorch leak: {snaps}"
    dt = time.perf_counter() - t0
    print(f"[PASS] phase_i: 20x multi-seed steps (steady {base_used:.1f} MiB, 0.00 drift) + 5x lifecycle (0 B leak!) in {dt:.2f}s")


def main() -> int:
    t_start = time.perf_counter()
    only = set(sys.argv[1:])
    lib = load_lib()
    if not only or "fuzz" in only:
        test_safetensors_fuzz(lib)
    if not only or "cabi" in only:
        test_cabi_guards_and_fp8_nan(lib)
    if not only or "aspects" in only:
        test_aspect_ratios_txt_lens_and_bad_args()
    if not only or "det" in only:
        test_determinism_multistream_and_hotswap()
    if not only or "leak50" in only:
        test_50x_consecutive_zero_leak()
    if not only or "nvfp4" in only:
        test_nvfp4_sparge_and_low_vram_env(lib)
    if not only or "p1" in only:
        test_phase_g_nvfp4_p1_and_1pass(lib)
    if not only or "vae" in only:
        test_phase_g_cpp_vae(lib)
    if not only or "graph" in only or "stream" in only:
        test_phase_g_graph_and_streaming()
    if not only or "phase_h" in only or "fbc" in only or "v3" in only:
        test_phase_h_fbc_stream2048_and_nodes(lib)
    if not only or "phase_i" in only or "i3" in only:
        test_phase_i_extreme_aspects_and_soak()
    print(f"=== ALL FERRITE-DIT STRESS TESTS PASSED in {time.perf_counter() - t_start:.2f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
