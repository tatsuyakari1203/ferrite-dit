"""Offline CPU unittest suite for --smooth-mode g16_fp (Fixed-Point Smoothing, arXiv:2612.05140).

Stdlib unittest + torch CPU only: NO CUDA, NO libferrite_dit.so / DLL loads. The module under
test is imported directly from source via importlib so nothing touches the GPU extension loader.

Run with:  .venv-cpu/bin/python -m unittest tests.test_fixed_point_smooth -v
       or:  python -m unittest discover -s tests -p "test_fixed_point_smooth.py" -v
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import time
import unittest
from unittest import mock

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_SPEC = importlib.util.spec_from_file_location(
    "quantize_mixed_nvfp4_under_test",
    os.path.join(_REPO_ROOT, "src", "quantize_mixed_nvfp4.py"),
)
assert _SPEC is not None and _SPEC.loader is not None
qmod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qmod)


# --------------------------------------------------------------------------- #
# Reference re-implementations of the solver's init + surrogate error (for the
# "no group regresses vs init" convergence check). These mirror the contract
# formulas exactly so they can be compared against the solver output.
# --------------------------------------------------------------------------- #

def _ref_init_lam(act: torch.Tensor, weight: torch.Tensor, alpha: float, clip: float) -> torch.Tensor:
    """g16_rms initialization on channel RMS stats (mirrors compute_fixed_point_smooth_g16 init)."""
    T, K = act.shape
    G = K // 16
    a_ch = act.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    w_ch = weight.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    ag = a_ch.view(G, 16)
    wg = w_ch.view(G, 16)
    a_rel = ag / torch.exp(torch.log(ag).mean(dim=-1, keepdim=True))
    w_rel = wg / torch.exp(torch.log(wg).mean(dim=-1, keepdim=True))
    lam = (a_rel / w_rel).pow(alpha * 0.5).clamp(min=1.0 / clip, max=clip)
    lam = (lam / torch.exp(torch.log(lam).mean(dim=-1, keepdim=True))).clamp(min=1.0 / clip, max=clip)
    return lam.flatten()


def _ref_surrogate_E(act: torch.Tensor, weight: torch.Tensor, lam_flat: torch.Tensor) -> torch.Tensor:
    """E_g(lam) = A_g * S_w + B_g * S_x per g16 group (mirrors the solver's tracking metric)."""
    T, K = act.shape
    N = weight.shape[0]
    G = K // 16
    X_abs = act.abs().view(T, G, 16)
    W_abs = weight.abs().view(N, G, 16)
    X_sq = X_abs * X_abs
    W_sq = W_abs * W_abs
    mu = X_sq.sum(dim=0)
    nu = W_sq.sum(dim=0)
    lam = lam_flat.view(G, 16)
    lam_sq = lam * lam
    ix = (X_abs / lam.unsqueeze(0)).argmax(dim=-1)
    iw = (W_abs * lam.unsqueeze(0)).argmax(dim=-1)
    idx_x = ix.unsqueeze(-1)
    idx_w = iw.unsqueeze(-1)
    c = torch.zeros((T, G, 16), dtype=torch.float32)
    c.scatter_add_(-1, idx_x, X_sq.gather(-1, idx_x))
    c = c.sum(dim=0)
    d = torch.zeros((N, G, 16), dtype=torch.float32)
    d.scatter_add_(-1, idx_w, W_sq.gather(-1, idx_w))
    d = d.sum(dim=0)
    A_g = (c / lam_sq).sum(dim=-1, keepdim=True)
    B_g = (d * lam_sq).sum(dim=-1, keepdim=True)
    S_x = (mu / lam_sq).sum(dim=-1, keepdim=True)
    S_w = (nu * lam_sq).sum(dim=-1, keepdim=True)
    return (A_g * S_w + B_g * S_x).flatten()


def _heavy_tailed_act_weight(seed: int = 1234, T: int = 64, K: int = 256, N: int = 256):
    """Synthetic heavy-tailed calibration data with channel-misaligned outliers."""
    g = torch.Generator().manual_seed(seed)
    chan_a = 10.0 ** (torch.rand((K,), generator=g) * 3.0 - 1.0)
    chan_w = 10.0 ** (torch.rand((K,), generator=g) * 2.5 - 1.0)
    X = torch.randn((T, K), generator=g) * chan_a.unsqueeze(0)
    W = torch.randn((N, K), generator=g) * chan_w.unsqueeze(0)
    # Rare huge spikes on channels that are NOT aligned between act and weight (adversarial for
    # heuristic equalizers that assume act/w outlier channels coincide).
    for _ in range(8):
        t_i = int(torch.randint(0, T, (1,), generator=g).item())
        k_a = int(torch.randint(0, K, (1,), generator=g).item())
        X[t_i, k_a] *= 60.0
    for _ in range(8):
        n_i = int(torch.randint(0, N, (1,), generator=g).item())
        k_w = int(torch.randint(0, K, (1,), generator=g).item())
        W[n_i, k_w] *= 60.0
    return X, W


# --------------------------------------------------------------------------- #
# NVFP4 E2M1 + g16 UE4M3-style block quantization simulation (CPU only).
# Block scale is the exact per-16-channel amax/6 in float32; E2M1 data rounding is
# round-to-nearest-even onto {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}. Both smoothing
# modes go through the IDENTICAL quantizer so MSE/PSNR deltas are apples-to-apples.
# --------------------------------------------------------------------------- #

def _e2m1_round(v: torch.Tensor) -> torch.Tensor:
    v = v.clamp(min=-6.0, max=6.0)
    sign = torch.sign(v)
    mag = v.abs()
    out = torch.zeros_like(mag)
    r1 = mag < 2.0                      # grid {0, .5, 1, 1.5}; torch.round is half-to-even
    out[r1] = torch.round(mag[r1] * 2.0) * 0.5
    r2 = (mag >= 2.0) & (mag < 4.0)     # grid {2, 3} (ties 2.5->2 even idx, 3.5->4 even idx)
    out[r2] = torch.round(mag[r2])
    r3 = mag >= 4.0                     # grid {4, 6} (tie 5->4 even idx)
    out[r3] = torch.round((mag[r3] - 4.0) / 2.0) * 2.0 + 4.0
    return out * sign


def _g16_nvfp4_qdq(x_smoothed: torch.Tensor) -> torch.Tensor:
    """Simulated NVFP4 quant->dequant over g16 micro-blocks along the last dim."""
    R, Kk = x_smoothed.shape
    Gk = Kk // 16
    xb = x_smoothed.view(R, Gk, 16)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = amax / 6.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = _e2m1_round(xb / scale) * scale
    return q.view(R, Kk)


def _psnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    mse = ((est - ref) ** 2).mean().item()
    if mse <= 0.0:
        return float("inf")
    power = (ref ** 2).mean().item()
    return 10.0 * torch.log10(torch.tensor(power / mse)).item()


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

class TestCLIWiring(unittest.TestCase):
    def test_main_accepts_g16_fp_and_keeps_g16_rms_default(self):
        recorded = {}

        def _fake_convert(*args, **kwargs):
            recorded.clear()
            recorded.update(kwargs)
            return {}

        with mock.patch.object(qmod, "convert_int8_to_mixed_nvfp4", side_effect=_fake_convert):
            # Default must remain "g16_rms" (100% backward compatible).
            with mock.patch.object(sys, "argv", ["prog", "--src", "dummy.safetensors", "--out", "/tmp/o.safetensors"]):
                rc = qmod.main()
            self.assertEqual(rc, 0)
            self.assertEqual(recorded.get("smooth_mode"), "g16_rms")

            # Opt-in g16_fp must be accepted end-to-end through argparse.
            with mock.patch.object(sys, "argv", ["prog", "--src", "dummy.safetensors", "--out", "/tmp/o.safetensors", "--smooth-mode", "g16_fp"]):
                rc = qmod.main()
            self.assertEqual(rc, 0)
            self.assertEqual(recorded.get("smooth_mode"), "g16_fp")

            # global_max still accepted as well.
            with mock.patch.object(sys, "argv", ["prog", "--src", "dummy.safetensors", "--out", "/tmp/o.safetensors", "--smooth-mode", "global_max"]):
                rc = qmod.main()
            self.assertEqual(rc, 0)
            self.assertEqual(recorded.get("smooth_mode"), "global_max")

        # Bogus mode must be rejected by argparse choices.
        import contextlib
        import io as _io
        err = _io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                with mock.patch.object(sys, "argv", ["prog", "--src", "d", "--out", "/tmp/o", "--smooth-mode", "bogus"]):
                    qmod.main()
        self.assertIn("invalid choice", err.getvalue())


class TestComputeSmoothScaleRouting(unittest.TestCase):
    def test_signature_backward_compatible(self):
        sig = inspect.signature(qmod._compute_smooth_scale)
        self.assertEqual(sig.parameters["mode"].default, "g16_rms")
        self.assertIsNone(sig.parameters["w_mat"].default)
        self.assertIsNone(sig.parameters["act_mat"].default)
        self.assertEqual(sig.parameters["fp_iters"].default, 8)
        self.assertEqual(sig.parameters["fp_damping"].default, 0.5)

    def test_g16_fp_routes_to_fixed_point_solver(self):
        sentinel = torch.full((32,), 0.75)
        X = torch.randn(8, 32)
        W = torch.randn(16, 32)
        am = X.abs().amax(dim=0)
        wm = W.pow(2).mean(dim=0).sqrt()
        with mock.patch.object(qmod, "compute_fixed_point_smooth_g16", return_value=sentinel) as m:
            out = qmod._compute_smooth_scale(am, wm, alpha=0.5, clip=8.0, mode="g16_fp",
                                             act_mat=X, w_mat=W, fp_iters=3, fp_damping=0.7)
        self.assertTrue(out is sentinel)
        m.assert_called_once()
        args, kwargs = m.call_args
        self.assertTrue(torch.equal(args[0], X))
        self.assertTrue(torch.equal(args[1], W))
        self.assertEqual(kwargs["alpha"], 0.5)
        self.assertEqual(kwargs["clip"], 8.0)
        self.assertEqual(kwargs["iters"], 3)
        self.assertEqual(kwargs["damping"], 0.7)

    def test_g16_rms_and_global_max_math_unchanged(self):
        g = torch.Generator().manual_seed(7)
        a = (torch.rand(256, generator=g) * 4.0 + 0.1).clamp(min=1e-4)   # [K] act stat
        w = (torch.rand(256, generator=g) * 2.0 + 0.1).clamp(min=1e-4)   # [K] weight stat
        alpha, clip = 0.5, 16.0

        # --- g16_rms reference (verbatim formula from the module) ---
        ag = a.view(-1, 16)
        wg = w.view(-1, 16)
        a_rel = ag / torch.exp(torch.log(ag).mean(dim=-1, keepdim=True))
        w_rel = wg / torch.exp(torch.log(wg).mean(dim=-1, keepdim=True))
        s_ref = (a_rel / w_rel).pow(alpha * 0.5).clamp(min=1.0 / clip, max=clip)
        s_ref = (s_ref / torch.exp(torch.log(s_ref).mean(dim=-1, keepdim=True))).clamp(min=1.0 / clip, max=clip)
        s_ref = s_ref.flatten()
        s_got = qmod._compute_smooth_scale(a, w, alpha=alpha, clip=clip, mode="g16_rms")
        self.assertTrue(torch.allclose(s_got, s_ref, rtol=1e-5, atol=1e-7))

        # --- global_max reference ---
        s_gm = (a.pow(alpha)) / (w.pow(1.0 - alpha))
        gm = torch.exp(torch.log(s_gm.clamp(min=1e-6, max=1e6)).mean())
        s_gm = (s_gm / gm).clamp(min=1.0 / clip, max=clip)
        s_got2 = qmod._compute_smooth_scale(a, w, alpha=alpha, clip=clip, mode="global_max")
        self.assertTrue(torch.allclose(s_got2, s_gm, rtol=1e-5, atol=1e-7))

        # Default mode argument still routes to g16_rms.
        s_default = qmod._compute_smooth_scale(a, w, alpha=alpha, clip=clip)
        self.assertTrue(torch.allclose(s_default, s_ref, rtol=1e-5, atol=1e-7))


class TestFixedPointSolverBasics(unittest.TestCase):
    K = 256

    def _inputs(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        X = torch.randn((64, self.K), generator=g)
        W = torch.randn((256, self.K), generator=g)
        return X, W

    def test_alpha_nonpositive_returns_ones(self):
        X, W = self._inputs()
        for alpha in (0.0, -1.0):
            s = qmod.compute_fixed_point_smooth_g16(X, W, alpha=alpha)
            self.assertEqual(tuple(s.shape), (self.K,))
            self.assertEqual(s.dtype, torch.float32)
            self.assertEqual(s.device, W.device)
            self.assertTrue(torch.all(s == 1.0))

    def test_bad_K_raises_value_error(self):
        X_ok = torch.randn((4, 32))
        W_ok = torch.randn((8, 32))
        with self.assertRaises(ValueError):
            qmod.compute_fixed_point_smooth_g16(torch.randn((4, 0)), torch.randn((8, 0)))       # K == 0
        with self.assertRaises(ValueError):
            qmod.compute_fixed_point_smooth_g16(torch.randn((4, 24)), torch.randn((8, 24)))     # K % 16 != 0
        with self.assertRaises(ValueError):
            qmod.compute_fixed_point_smooth_g16(torch.randn((4, 32)), torch.randn((8, 48)))     # mismatched K

    def test_zero_energy_groups_stay_one(self):
        X, W = self._inputs(seed=3)
        X[:, :32] = 0.0   # groups 0 and 1 have zero activation energy
        s = qmod.compute_fixed_point_smooth_g16(X, W)
        self.assertTrue(torch.all(s[:32] == 1.0))
        self.assertTrue(torch.isfinite(s).all())
        self.assertTrue((s > 0).all())

    def test_nonfinite_inputs_sanitized(self):
        X, W = self._inputs(seed=4)
        X[0, 5] = float("nan")
        X[3, 9] = float("inf")
        W[7, 17] = float("-inf")
        s_nan = qmod.compute_fixed_point_smooth_g16(X.clone(), W.clone())
        # Sanitization maps non-finite entries to exactly 0.0 -> must equal the zeroed inputs bit-exactly.
        Xe = X.clone()
        Xe[torch.isnan(Xe) | torch.isinf(Xe)] = 0.0
        We = W.clone()
        We[torch.isnan(We) | torch.isinf(We)] = 0.0
        s_clean = qmod.compute_fixed_point_smooth_g16(Xe, We)
        self.assertTrue(torch.equal(s_nan, s_clean))
        self.assertTrue(torch.isfinite(s_nan).all())

    def test_determinism_bit_exact(self):
        X, W = self._inputs(seed=5)
        s1 = qmod.compute_fixed_point_smooth_g16(X, W)
        s2 = qmod.compute_fixed_point_smooth_g16(X.clone(), W.clone())
        self.assertTrue(torch.equal(s1, s2))

    def test_1d_fallback(self):
        X1 = torch.randn(self.K)
        W1 = torch.randn(self.K)
        s_1d = qmod.compute_fixed_point_smooth_g16(X1, W1)
        s_2d = qmod.compute_fixed_point_smooth_g16(X1.unsqueeze(0), W1.unsqueeze(0))
        self.assertEqual(tuple(s_1d.shape), (self.K,))
        self.assertTrue(torch.equal(s_1d, s_2d))

    def test_shared_partner_stacked_weight(self):
        g = torch.Generator().manual_seed(6)
        w1 = torch.randn((64, self.K), generator=g)          # e.g. qkv rows
        w2 = torch.randn((128, self.K), generator=g) * 5.0   # e.g. mlp_in rows (different dist.)
        stacked = torch.cat([w1, w2], dim=0)                 # what convert_int8_to_mixed_nvfp4 passes
        act = torch.randn((32, self.K), generator=g)
        s_stacked = qmod.compute_fixed_point_smooth_g16(act, stacked)
        self.assertEqual(tuple(s_stacked.shape), (self.K,))
        self.assertTrue(torch.isfinite(s_stacked).all())
        # The partner rows must actually influence the solution (not just w1 alone).
        s_w1_only = qmod.compute_fixed_point_smooth_g16(act, w1)
        self.assertFalse(torch.allclose(s_stacked, s_w1_only, atol=1e-4))

    def test_convergence_no_group_regresses_vs_init(self):
        X, W = _heavy_tailed_act_weight(seed=11)
        alpha, clip = 0.5, 16.0
        s_out = qmod.compute_fixed_point_smooth_g16(X, W, alpha=alpha, clip=clip)
        lam_init = _ref_init_lam(X, W, alpha=alpha, clip=clip)
        E_init = _ref_surrogate_E(X, W, lam_init)
        E_out = _ref_surrogate_E(X, W, s_out)
        tol = 1e-4 * E_init.abs().max().clamp(min=1.0)
        self.assertTrue((E_out <= E_init + tol).all(),
                        msg=f"surrogate regression: max(E_out - E_init) = {(E_out - E_init).max().item()}")

    def test_group_geometric_mean_is_one(self):
        X, W = _heavy_tailed_act_weight(seed=12)
        s = qmod.compute_fixed_point_smooth_g16(X, W)
        gm = torch.exp(torch.log(s.view(-1, 16)).mean(dim=-1))
        # Groups are normalized to gmean==1 then clamped to [1/clip, clip]; scales pinned at a
        # clamp boundary deviate slightly from exact unit gmean (observed < ~3% on heavy tails).
        self.assertTrue(torch.allclose(gm, torch.ones_like(gm), rtol=0.05, atol=0.05))


class TestNVFP4Simulation(unittest.TestCase):
    """g16_fp must strictly beat g16_rms on simulated NVFP4 E2M1 + g16 block quantization."""

    def _run_mode(self, mode: str, X: torch.Tensor, W: torch.Tensor):
        am = X.abs().amax(dim=0)
        wm = W.pow(2).mean(dim=0).sqrt()
        if mode == "g16_fp":
            s = qmod._compute_smooth_scale(am, wm, alpha=0.5, clip=16.0, mode="g16_fp", act_mat=X, w_mat=W)
        else:
            s = qmod._compute_smooth_scale(am, wm, alpha=0.5, clip=16.0, mode=mode)
        Xq = _g16_nvfp4_qdq(X / s)
        Wq = _g16_nvfp4_qdq(W * s)
        return Xq @ Wq.t()

    def test_g16_fp_beats_g16_rms_psnr_and_mse(self):
        X, W = _heavy_tailed_act_weight(seed=2024, T=64, K=256, N=256)
        Y_ref = X @ W.t()

        Y_rms = self._run_mode("g16_rms", X, W)
        Y_fp = self._run_mode("g16_fp", X, W)

        mse_rms = ((Y_rms - Y_ref) ** 2).mean().item()
        mse_fp = ((Y_fp - Y_ref) ** 2).mean().item()
        psnr_rms = _psnr_db(Y_ref, Y_rms)
        psnr_fp = _psnr_db(Y_ref, Y_fp)

        self.assertLess(mse_fp, mse_rms, msg=f"MSE not improved: fp={mse_fp:.6g} rms={mse_rms:.6g}")
        self.assertGreaterEqual(psnr_fp - psnr_rms, 0.5,
                                msg=f"PSNR gain only {psnr_fp - psnr_rms:.3f} dB (fp={psnr_fp:.3f}, rms={psnr_rms:.3f})")

    def test_runtime_under_5ms_per_256x256_layer(self):
        g = torch.Generator().manual_seed(99)
        X = torch.randn((256, 256), generator=g)
        W = torch.randn((256, 256), generator=g) * 0.05
        # Warmup (allocator / kernel caches).
        for _ in range(3):
            qmod.compute_fixed_point_smooth_g16(X, W)
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            qmod.compute_fixed_point_smooth_g16(X, W)
            times.append(time.perf_counter() - t0)
        median_s = sorted(times)[len(times) // 2]
        self.assertLess(median_s, 5e-3, msg=f"median solver time {median_s * 1e3:.2f} ms >= 5 ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
