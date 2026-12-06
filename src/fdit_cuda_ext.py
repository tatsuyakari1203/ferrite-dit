"""Zero-build-dependency Python ctypes binding to libferrite_dit.so / ferrite_dit.dll."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch

_LIB: Optional[ctypes.CDLL] = None


def load_lib(path: Optional[str] = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    if path is None:
        fname = "ferrite_dit.dll" if sys.platform == "win32" else "libferrite_dit.so"
        candidates = [
            Path(__file__).resolve().parent.parent / "cuda" / "build" / "bin" / fname,
            Path(__file__).resolve().parent.parent / "cuda" / "build" / fname,
            Path.home() / ".cache" / "ferrite-dit" / "cuda-build" / "bin" / fname,
            Path.home() / ".cache" / "ferrite-dit" / "cuda-build" / fname,
        ]
        for c in candidates:
            if c.exists():
                path = str(c)
                break
        if path is None:
            raise FileNotFoundError(f"Could not locate {fname} in {candidates}")
    lib = ctypes.CDLL(path)
    c_vp, c_i32, c_f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.fdit_fwht256_f32.argtypes = [c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_fwht256_f32.restype = c_i32
    lib.fdit_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_convrot_quant_i8_bf16.restype = c_i32
    lib.fdit_adaln_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_f32, c_vp]
    lib.fdit_adaln_convrot_quant_i8_bf16.restype = c_i32
    lib.fdit_swiglu_convrot_quant_i8_bf16.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.fdit_swiglu_convrot_quant_i8_bf16.restype = c_i32
    _LIB = lib
    return lib


def _check(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with cudaError_t={rc}")


def adaln_convrot_quant_i8(
    x: torch.Tensor,
    mod_scale: torch.Tensor,
    mod_shift: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triple-fused AdaLN -> Regular FWHT-256 -> Rowwise INT8 on active PyTorch CUDA stream."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert mod_scale.is_cuda and mod_scale.dtype == torch.bfloat16 and mod_scale.is_contiguous()
    assert mod_shift.is_cuda and mod_shift.dtype == torch.bfloat16 and mod_shift.is_contiguous()
    orig_shape = x.shape
    k = orig_shape[-1]
    m = x.numel() // k
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    sc = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = load_lib().fdit_adaln_convrot_quant_i8_bf16(
        x.data_ptr(), mod_scale.data_ptr(), mod_shift.data_ptr(),
        q.data_ptr(), sc.data_ptr(), m, k, float(eps), stream,
    )
    _check(rc, "fdit_adaln_convrot_quant_i8_bf16")
    return q.view(orig_shape), sc.view(*orig_shape[:-1], 1)


def swiglu_convrot_quant_i8(x_gate_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triple-fused SwiGLU ([gate|up] -> silu(gate)*up) -> Regular FWHT-256 -> Rowwise INT8."""
    assert x_gate_up.is_cuda and x_gate_up.dtype == torch.bfloat16 and x_gate_up.is_contiguous()
    orig_shape = x_gate_up.shape
    k2 = orig_shape[-1]
    assert k2 % 512 == 0
    k = k2 // 2
    m = x_gate_up.numel() // k2
    q = torch.empty((m, k), device=x_gate_up.device, dtype=torch.int8)
    sc = torch.empty((m, 1), device=x_gate_up.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(x_gate_up.device).cuda_stream
    rc = load_lib().fdit_swiglu_convrot_quant_i8_bf16(
        x_gate_up.data_ptr(), q.data_ptr(), sc.data_ptr(), m, k, stream,
    )
    _check(rc, "fdit_swiglu_convrot_quant_i8_bf16")
    return q.view(*orig_shape[:-1], k), sc.view(*orig_shape[:-1], 1)
