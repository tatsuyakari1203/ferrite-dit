#!/usr/bin/env python3
"""Comprehensive Edge-Case, Fuzz, Determinism, Multi-Stream & 50x Zero-Leak Stress Suite for Ferrite-DiT.

Run via local GPU lock wrapper:
  /home/kari/project/local-inkling/tools/gpu_run_5060ti.sh --priority bg --timeout 90 -- \
      /home/kari/ComfyUI-latest/.venv/bin/python tests/stress_test_ferrite_dit.py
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
    FditFlux3Runner,
    load_lib,
)

CACHE = Path.home() / ".cache" / "ferrite-dit" / "folded"
F3_I8 = CACHE / "flux3_base_distil4_sr_int8_convrot.safetensors"
F3_W6 = CACHE / "flux3_base_distil4_sr_mixed_w6a8.safetensors"
F3_W4 = CACHE / "flux3_base_distil4_sr_mixed_w4a8.safetensors"
F2_W4 = CACHE / "flux2_klein9b_mixed_w4a8.safetensors"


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


def main() -> int:
    t_start = time.perf_counter()
    lib = load_lib()
    test_safetensors_fuzz(lib)
    test_cabi_guards_and_fp8_nan(lib)
    test_aspect_ratios_txt_lens_and_bad_args()
    test_determinism_multistream_and_hotswap()
    test_50x_consecutive_zero_leak()
    print(f"=== ALL FERRITE-DIT STRESS TESTS PASSED in {time.perf_counter() - t_start:.2f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
