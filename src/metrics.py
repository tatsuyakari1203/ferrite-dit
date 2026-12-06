"""Image/latent quality metrics and nvidia-smi VRAM poller (zero extra deps)."""
from __future__ import annotations

import math
import subprocess
import threading
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


class NvidiaSmiPoller:
    """Polls nvidia-smi process/device memory every `interval_s` on a daemon thread."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_device_mib: int = 0
        self.samples: int = 0

    def _query(self) -> int:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            return int(out.strip().splitlines()[0])
        except Exception:
            return 0

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self._query()
            if v > self.peak_device_mib:
                self.peak_device_mib = v
            self.samples += 1
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "NvidiaSmiPoller":
        self.peak_device_mib = self._query()
        self.samples = 1
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2d = torch.outer(g, g)
    return w2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compare_images_u8(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    """Compare two HxWxC uint8 RGB images: PSNR (dB), SSIM, cosine, MAE, max_abs."""
    assert ref.shape == test.shape, f"Shape mismatch: {ref.shape} vs {test.shape}"
    a = ref.astype(np.float32)
    b = test.astype(np.float32)
    diff = a - b
    mse = float(np.mean(diff * diff))
    psnr = 99.99 if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a.ravel(), b.ravel()) / max(denom, 1e-12))

    # Standard Wang et al. SSIM in float32 [0, 1]
    ta = torch.from_numpy(a / 255.0).permute(2, 0, 1).unsqueeze(0)
    tb = torch.from_numpy(b / 255.0).permute(2, 0, 1).unsqueeze(0)
    c = ta.shape[1]
    win = _gaussian_window(11, 1.5, c)
    pad = 5
    mu1 = F.conv2d(ta, win, padding=pad, groups=c)
    mu2 = F.conv2d(tb, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1_sq = F.conv2d(ta * ta, win, padding=pad, groups=c) - mu1_sq
    s2_sq = F.conv2d(tb * tb, win, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(ta * tb, win, padding=pad, groups=c) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2))
    ssim = float(ssim_map.mean().item())
    return {
        "psnr_db": round(psnr, 4),
        "ssim": round(ssim, 6),
        "cosine": round(cos, 6),
        "mae_u8": round(mae, 4),
        "max_abs_u8": round(max_abs, 2),
    }


def compare_tensors(ref: torch.Tensor, test: torch.Tensor) -> Dict[str, float]:
    """Compare two floating-point tensors on CPU: cosine, rel_frob, rmse, max_abs."""
    a = ref.detach().cpu().float().reshape(-1)
    b = test.detach().cpu().float().reshape(-1)
    diff = a - b
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    nd = float(torch.linalg.vector_norm(diff).item())
    cos = float(torch.dot(a, b).item() / max(na * nb, 1e-12))
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    return {
        "cosine": round(cos, 6),
        "rel_frob": round(nd / max(na, 1e-12), 6),
        "rmse": round(rmse, 6),
        "max_abs": round(float(diff.abs().max().item()), 6),
    }
