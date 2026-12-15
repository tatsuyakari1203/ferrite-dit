"""Opt-in ComfyUI Custom Nodes for FLUX.2 / FLUX.3 Local Silicon Optimization (Wave 5A: 14 nodes).

Copy or symlink `ferrite-dit/comfy_node` into `<ComfyUI>/custom_nodes/ferrite_dit` (Windows or Linux).
Legacy nodes (100% backward compatible):
  1. FerriteDiTLoraFoldConvRot       — Single-rotation Hadamard FWHT-256 LoRA fold / exact bypass.
  2. FerriteDiTVAEDecodeHannTiled    — GroupNorm-synced 2D-Hann tiled BF16 VAE (C++ zero-cuDNN or PyTorch).
  3. FerriteDiTVAEDecodeCpp          — Direct standalone zero-cuDNN C++/CUDA Hann Tiled BF16 VAE node.
  4. FerriteDiTFlux3SampleStandalone — Standalone C++/CUDA FLUX.2/3 Euler sampler (INT8/W6/W4/NVFP4,
                                       1-pass NVFP4, CudaGraph, async pinned-ring block streaming,
                                       progressive Sol/SpargeAttn, First-Block Cache, TaylorSeer).
Wave 5A production suite (Local CUDA + Remote networked ferrite-server):
  5. FerriteRemoteServerConfig   — Remote server handle (health / Bearer auth / timeout).
  6. FerriteLoadModel            — Register model paths on remote server or package local config.
  7. FerriteQwen3TextEncode      — Zero-Python FditQwen3Te encode or structured prompt payload.
  8. FerriteRefKVAttach          — Ref-KV image attach (remote /v1/assets upload or local RGB8).
  9. FerriteGenerate             — Full T2I / Ref-KV / NAG / DyPE generator (remote SSE or local CUDA).
 10. FerriteEditE1v2c            — E1-v2c masked inpaint / outpaint / removal (LanPaint-RF era).
 11. FerriteDarkroomFX           — GPU Darkroom Post-FX (remote /v1/darkroom/render or local ctypes).
 12. FerriteSeedVR2Upscale       — 1-step SeedVR2 4K-8K upscaler (remote job or local ctypes).
 13. FerriteAlphaAnything        — RGBA alpha matting (guided filter + alpha decoder).
 14. FerriteMiniMaxH3Generate    — MiniMax H3 native 4MP generator.

All optional ComfyUI modules (`torch`, `folder_paths`, `comfy.utils`) are lazy-imported so
headless pytest inspection always succeeds without ComfyUI or CUDA.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Dict, Optional

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_ENV_LOCK = threading.Lock()
_TORCH_MOD = None


def _torch():
    """Lazy torch accessor: never imported at module load time (headless pytest friendly)."""
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch as _t
        _TORCH_MOD = _t
    return _TORCH_MOD


def _tokenize_prompt(prompt: str, tokenizer_path: str, seq_len: int):
    """Best-effort real tokenization of `prompt` via a local tokenizer.

    Tries `transformers.AutoTokenizer` first, then a standalone `tokenizer.json`
    via `tokenizers.Tokenizer.from_file` (directory or direct .json path). Truncates
    to `seq_len` and pads with the Qwen pad id 151643. Returns None when no
    tokenizer library/path is available so callers can fall back to placeholder ids.
    """
    if not prompt or not tokenizer_path:
        return None
    ids = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path)
        ids = list(tok(prompt, add_special_tokens=False)["input_ids"])[:int(seq_len)]
    except Exception:
        try:
            from tokenizers import Tokenizer
            tj = tokenizer_path if str(tokenizer_path).endswith(".json") else \
                os.path.join(str(tokenizer_path), "tokenizer.json")
            tok = Tokenizer.from_file(tj)
            ids = list(tok.encode(prompt).ids)
        except Exception:
            return None
    seq_len = int(seq_len)
    if len(ids) > seq_len:
        ids = ids[:seq_len]
    elif len(ids) < seq_len:
        ids += [151643] * (seq_len - len(ids))  # Qwen pad id
    return ids or None


@contextlib.contextmanager
def _scoped_env(overrides: Dict[str, Optional[str]]):
    """Thread-safe temporary environment variable overrides (restored cleanly on exit)."""
    with _ENV_LOCK:
        prev = {k: os.environ.get(k) for k in overrides}
        try:
            for k, v in overrides.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            yield
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class FerriteDiTLoraFoldConvRot:
    """Fold FLUX.2/FLUX.3 LoRA in single-rotation Regular Hadamard space (or exact rank-r bypass)."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.01}),
                "mode": (["hadamard_sr_single_rot", "bypass_exact_bf16"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Ferrite-DiT"

    def apply(self, model, lora_name: str, strength_model: float, mode: str):
        import folder_paths
        torch = _torch()
        from src.fold_lora_convrot import fold_loras_inplace_comfy_model
        from src.lora_bypass_int8 import attach_scoped_lora_bypass_comfy

        if abs(float(strength_model)) < 1e-6:
            return (model,)
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        m = model.clone()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if mode == "hadamard_sr_single_rot":
            fold_loras_inplace_comfy_model(m, [(lora_path, float(strength_model))], device=dev, rounding="stochastic")
        else:
            attach_scoped_lora_bypass_comfy(m, [(lora_path, float(strength_model))], device=dev)
        return (m,)


def _ensure_cpp_vae_vram_headroom(tile_latent: int) -> None:
    """Release PyTorch allocator slack (and minimal ComfyUI blocks only if needed) before cudaMalloc."""
    torch = _torch()  # [P0-1] lazy accessor: headless imports/calls never raise NameError.
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    # C++ Hann VAE physical footprint: ~594 MiB @ tile<=48, ~920 MiB @ tile<=64, ~1.4 GiB @ tile>64
    need_mib = 768 if tile_latent <= 48 else (1152 if tile_latent <= 64 else 1664)
    need_bytes = need_mib * 1024 * 1024
    try:
        free_phys, _ = torch.cuda.mem_get_info()
        if free_phys < need_bytes:
            try:
                import comfy.model_management as mm

                mm.free_memory(need_bytes, torch.device("cuda"))
                mm.soft_empty_cache()
            except Exception:
                pass
            torch.cuda.empty_cache()
    except Exception:
        pass


def _decode_vae_cpp_path(
    lat: torch.Tensor, vae_path: str, tile_latent: int, overlap_latent: int,
    sync_groupnorm: bool, gn_blend_alpha: float = 1.0,
):
    torch = _torch()
    from src.fdit_cuda_ext import FditFlux2VaeRunner

    if lat.ndim != 4 or lat.shape[0] != 1 or lat.shape[1] != 128:
        raise ValueError(f"Expected latent [1, 128, H, W], got {tuple(lat.shape)}")
    lat_cpu = lat.detach().cpu().contiguous()
    _ensure_cpp_vae_vram_headroom(int(tile_latent))
    with FditFlux2VaeRunner(vae_path) as cv:
        arr = cv.decode_rgb8(
            lat_cpu,
            tile_latent=int(tile_latent),
            overlap_latent=int(overlap_latent),
            sync_groupnorm=bool(sync_groupnorm),
            gn_blend_alpha=float(gn_blend_alpha),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)


class FerriteDiTVAEDecodeHannTiled:
    """Global-GroupNorm-synced 2D-Hann tiled BF16 FLUX.2/3 VAE decode (<590-932 MiB VRAM up to 4K!)."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {
            "required": {
                "samples": ("LATENT",),
                "vae_name": (folder_paths.get_filename_list("vae"),),
                "tile_latent": ("INT", {"default": 48, "min": 16, "max": 128, "step": 8}),
                "overlap_latent": ("INT", {"default": 12, "min": 0, "max": 32, "step": 2}),
                "sync_groupnorm": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "backend": (["cpp_zero_cudnn", "pytorch_bf16"],),
                "gn_blend_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "Ferrite-DiT"

    def decode(
        self,
        samples,
        vae_name: str,
        tile_latent: int,
        overlap_latent: int,
        sync_groupnorm: bool,
        backend: str = "cpp_zero_cudnn",
        gn_blend_alpha: float = 1.0,
    ):
        import folder_paths
        torch = _torch()

        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        lat = samples["samples"]
        if backend == "cpp_zero_cudnn" and torch.cuda.is_available():
            return (_decode_vae_cpp_path(lat, vae_path, tile_latent, overlap_latent, sync_groupnorm, gn_blend_alpha),)

        from src.tiled_vae_flux2 import decode_flux2_vae_hann_tiled
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        arr, _ = decode_flux2_vae_hann_tiled(
            lat,
            vae_path,
            tile_size=int(tile_latent),
            overlap=int(overlap_latent),
            sync_groupnorm=bool(sync_groupnorm),
            gn_blend_alpha=float(gn_blend_alpha),
            device=dev,
        )
        t = torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
        return (t,)


class FerriteDiTVAEDecodeCpp:
    """Dedicated standalone zero-cuDNN C++/CUDA Hann Tiled BF16 VAE Decoder (590 MiB @ 4K tile=48!)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae_path": ("STRING", {"default": ""}),
                "tile_latent": ("INT", {"default": 48, "min": 16, "max": 128, "step": 8}),
                "overlap_latent": ("INT", {"default": 10, "min": 0, "max": 32, "step": 2}),
                "sync_groupnorm": ("BOOLEAN", {"default": True}),
                "gn_blend_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "Ferrite-DiT"

    def decode(
        self,
        samples,
        vae_path: str,
        tile_latent: int,
        overlap_latent: int,
        sync_groupnorm: bool,
        gn_blend_alpha: float = 1.0,
    ):
        return (_decode_vae_cpp_path(samples["samples"], vae_path, tile_latent, overlap_latent, sync_groupnorm, gn_blend_alpha),)


class FerriteDiTFlux3SampleStandalone:
    """Opt-in zero-Python-overhead FLUX.2/FLUX.3 Euler sampler backed directly by libferrite_dit.so/.dll.

    Auto-detects FLUX.3 and FLUX.2 (Klein 4B/9B/Dev) in INT8 ConvRot, W6A8, W4A8, or native sm_120
    NVFP4 checkpoints with explicit RAII teardown (0 VRAM leak).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "safetensors_path": ("STRING", {"default": ""}),
                "latent_in": ("LATENT",),
                "conditioning": ("CONDITIONING",),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50}),
                "attn_mode": ([
                    "sage_int8",
                    "progressive_sol_hq",
                    "progressive_sol_ramp",
                    "progressive_sparge",
                    "sage_int8_sparge",
                    "sage_int8_sol",
                    "bf16_fa2",
                ],),
                "sol_tau": ("FLOAT", {"default": -0.50, "min": -2.0, "max": 2.0, "step": 0.05}),
                "keep_boundary": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "sparge_k_sim": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "nvfp4_1pass": ("BOOLEAN", {"default": False}),
                "cuda_graph": ("BOOLEAN", {"default": False}),
                "low_vram": ("BOOLEAN", {"default": False}),
                "stream_mode": (["off", "single_blocks (s=1)", "all_blocks (s=2)"],),
                "resident_blocks": ("INT", {"default": -1, "min": -1, "max": 32}),
                "fbc_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.50, "step": 0.01}),
                "fbc_max_skips": ("INT", {"default": 1, "min": 1, "max": 4}),
                "taylor_interval": ("INT", {"default": 1, "min": 1, "max": 4}),
                "sigma_schedule": (["auto", "flux3_shift", "flux2_shift", "linear"],),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "Ferrite-DiT"

    def sample(
        self,
        safetensors_path: str,
        latent_in: dict,
        conditioning,
        steps: int,
        attn_mode: str,
        sol_tau: float,
        keep_boundary: bool,
        sparge_k_sim: float = 0.55,
        nvfp4_1pass: bool = False,
        cuda_graph: bool = False,
        low_vram: bool = False,
        stream_mode: str = "off",
        resident_blocks: int = -1,
        fbc_threshold: float = 0.0,
        fbc_max_skips: int = 1,
        taylor_interval: int = 1,
        sigma_schedule: str = "auto",
    ):
        torch = _torch()
        from src.fdit_cuda_ext import (
            FDIT_ATTN_BF16_FA2,
            FDIT_ATTN_SAGE_INT8,
            FDIT_ATTN_SAGE_INT8_SOL,
            FDIT_ATTN_SAGE_INT8_SPARGE,
            FditFlux3Runner,
        )

        mode_map = {
            "bf16_fa2": FDIT_ATTN_BF16_FA2,
            "sage_int8": FDIT_ATTN_SAGE_INT8,
            "sage_int8_sol": FDIT_ATTN_SAGE_INT8_SOL,
            "sage_int8_sparge": FDIT_ATTN_SAGE_INT8_SPARGE,
        }
        stream_val = "0"
        if stream_mode.startswith("single"):
            stream_val = "1"
        elif stream_mode.startswith("all"):
            stream_val = "2"

        env_cfg: Dict[str, Optional[str]] = {
            "FDIT_NVFP4_1PASS": "1" if nvfp4_1pass else "0",
            "FDIT_CUDA_GRAPH": "1" if cuda_graph else "0",
            "FDIT_LOW_VRAM": "1" if low_vram else "0",
            "FDIT_STREAM_BLOCKS": stream_val,
            "FDIT_RESIDENT_BLOCKS": str(int(resident_blocks)) if int(resident_blocks) >= 0 else None,
        }

        x0 = latent_in["samples"]
        if x0.ndim != 4 or x0.shape[0] != 1 or x0.shape[1] != 128:
            raise ValueError(f"Expected latent [1, 128, H, W], got {tuple(x0.shape)}")
        txt_t = conditioning[0][0] if isinstance(conditioning, (list, tuple)) else conditioning
        if txt_t.ndim == 2:
            txt_t = txt_t.unsqueeze(0)

        x_dev = x0.to(device="cuda", dtype=torch.bfloat16).contiguous()
        txt_dev = txt_t.to(device="cuda", dtype=torch.bfloat16).contiguous()
        out_cpu: torch.Tensor
        v_prev = v_prev2 = None
        s_prev = s_prev2 = 0.0
        t_int = max(1, int(taylor_interval))
        try:
            with _scoped_env(env_cfg), FditFlux3Runner(safetensors_path) as eng:
                eng.set_sparge_sim(float(sparge_k_sim))
                x_f32 = x_dev.float()
                n_steps = int(steps)
                st = eng.stats()
                sched = sigma_schedule
                if sched == "auto":
                    if st.flow_map != 0:
                        sched = "flux3_shift"
                    elif st.arch == 2:
                        sched = "flux2_shift"
                    else:
                        sched = "flux3_shift"
                if sched == "flux3_shift":
                    mu = 1.93586  # ComfyUI supported_models.Flux3: mu = ln(6.93)
                elif sched == "flux2_shift":
                    seq = float(x0.shape[2] * x0.shape[3])
                    m200 = 0.00016927 * seq + 0.45666666
                    m10 = 8.73809524e-05 * seq + 1.89833333
                    mu = m200 if seq > 4300.0 else (((m200 - m10) / 190.0) * n_steps + (m200 - 200.0 * ((m200 - m10) / 190.0)))
                else:
                    mu = 0.0
                if mu > 0.0:
                    emu = math.exp(mu)
                    sigmas = [
                        1.0 if i == 0 else (0.0 if i == n_steps else emu / (emu + (1.0 / (1.0 - i / n_steps) - 1.0)))
                        for i in range(n_steps + 1)
                    ]
                else:
                    sigmas = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float32).tolist()
                for i in range(n_steps):
                    sig = float(sigmas[i])
                    nxt = float(sigmas[i + 1])
                    # Optional 1st-order TaylorSeer velocity extrapolation (best for >= 12-28 steps; never first 2 or last!)
                    if (t_int > 1 and n_steps >= 8 and i >= 2 and i < n_steps - 1 and
                            ((i - 2) % t_int != 0) and v_prev is not None and v_prev2 is not None):
                        ds = s_prev - s_prev2
                        if abs(ds) > 1e-8:
                            slope = (sig - s_prev) / ds
                            v_hat = v_prev + slope * (v_prev - v_prev2)
                            x_f32.add_(v_hat, alpha=(nxt - sig))
                            continue

                    if attn_mode == "progressive_sol_hq":
                        m_i = FDIT_ATTN_SAGE_INT8 if i == 0 else FDIT_ATTN_SAGE_INT8_SOL
                        t_i = -0.50
                    elif attn_mode in ("progressive_sol_ramp", "progressive_sparge"):
                        if i == 0:
                            m_i, t_i = FDIT_ATTN_SAGE_INT8, 0.0
                        else:
                            frac = float(i - 1) / float(max(n_steps - 2, 1))
                            m_i = FDIT_ATTN_SAGE_INT8_SPARGE if attn_mode == "progressive_sparge" else FDIT_ATTN_SAGE_INT8_SOL
                            t_i = -0.50 + 1.00 * frac
                    else:
                        m_i, t_i = mode_map[attn_mode], float(sol_tau)
                    eng.set_attn_mode(m_i, float(t_i), bool(keep_boundary))
                    if fbc_threshold > 0.0:
                        eng.set_fbc(0.0 if i == n_steps - 1 else float(fbc_threshold), int(fbc_max_skips))
                    vel = eng.forward(
                        x_f32.to(torch.bfloat16).contiguous(),
                        sig,
                        txt_dev if i == 0 else None,
                        next_sigma=nxt,
                        reuse_txt=(i > 0),
                    )
                    vf = vel.float()
                    x_f32.add_(vf, alpha=(nxt - sig))
                    if t_int > 1:
                        v_prev2, s_prev2 = v_prev, s_prev
                        v_prev, s_prev = vf, sig
                    else:
                        del vf
                    del vel
                out_cpu = x_f32.to(dtype=x0.dtype, device="cpu").contiguous()
                del x_f32
        finally:
            v_prev = v_prev2 = None
            del x_dev, txt_dev
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return ({"samples": out_cpu},)


# ---------------------------------------------------------------------------
# Wave 5A: Remote / production nodes (lazy ComfyUI imports throughout)
# ---------------------------------------------------------------------------

from .client import (
    FerriteRemoteClient,
    FerriteRemoteError,
    image_tensor_to_png_bytes,
    mask_tensor_to_png_bytes,
    png_bytes_to_image_tensor,
)


class _ConsoleProgressBar:
    """Fallback progress bar when `comfy.utils.ProgressBar` is unavailable (headless)."""

    def __init__(self, total: int):
        self.total = max(1, int(total))
        self.current = 0

    def update(self, n: int = 1):
        self.current += int(n)


def _progress_bar(total: int):
    """Lazy ComfyUI ProgressBar with a console fallback outside ComfyUI."""
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(int(total))
    except Exception:
        return _ConsoleProgressBar(total)


def _local_lib():
    """Load libferrite_dit.so/.dll via src.fdit_cuda_ext (descriptive error when absent)."""
    from src.fdit_cuda_ext import load_lib
    return load_lib()


def _remote_job(client: FerriteRemoteClient, payload: dict, on_progress=None) -> dict:
    record = client.submit_job(payload)
    job_id = str(record.get("id") or record.get("job_id") or "")
    if not job_id:
        raise FerriteRemoteError(f"server returned no job id: {record}")
    return client.stream_job_events(job_id, on_progress=on_progress)


def _result_image_from_record(client: FerriteRemoteClient, record: dict):
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    sha = None
    for src in (record, result):
        sha = src.get("asset_sha256") or src.get("sha256") or src.get("image_sha256")
        if sha:
            break
    if not sha:
        raise FerriteRemoteError(f"terminal job record carries no result asset sha256: {record}")
    return png_bytes_to_image_tensor(client.download_asset(str(sha)))


def _shot_id_of(record: dict) -> str:
    return str(record.get("shot_id") or record.get("id") or "")


class FerriteRemoteServerConfig:
    """Remote ferrite-server handle: URL validation, Bearer auth, optional live health check."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:7865"}),
                "api_key": ("STRING", {"default": "", "multiline": True}),
                "timeout_s": ("FLOAT", {"default": 300.0, "min": 1.0, "max": 3600.0, "step": 5.0}),
                "verify_connection": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("FERRITE_SERVER", "STRING")
    FUNCTION = "configure"
    CATEGORY = "Ferrite-DiT/Remote"

    def configure(self, server_url: str, api_key: str, timeout_s: float, verify_connection: bool):
        client = FerriteRemoteClient(server_url, api_key=api_key or "", timeout_s=float(timeout_s))
        if verify_connection:
            health = client.health()
            summary = f"connected: status={health.get('status', 'ok')}"
            extra = health.get("version") or health.get("server")
            if extra:
                summary += f" ({extra})"
        else:
            summary = "connection check skipped"
        return (client, summary)


class FerriteLoadModel:
    """Register model paths on the remote server (`/v1/models/load`) or package local config."""

    MODEL_IDS = ["klein-4b", "klein-9b-kv", "flux3", "dev-32b", "qwen-image-2.1",
                 "ideogram-4.6-dev", "seedvr2-7b-sharp", "minimax-h3", "custom"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_id": (cls.MODEL_IDS,),
                "dit_path": ("STRING", {"default": ""}),
                "vae_path": ("STRING", {"default": ""}),
                "te_path": ("STRING", {"default": ""}),
                "tokenizer_path": ("STRING", {"default": ""}),
            },
            "optional": {
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("FERRITE_PIPELINE",)
    FUNCTION = "load"
    CATEGORY = "Ferrite-DiT/Remote"

    def load(self, model_id: str, dit_path: str, vae_path: str, te_path: str,
             tokenizer_path: str, remote_server=None):
        paths = {
            "model_id": model_id,
            "dit_path": dit_path or "",
            "vae_path": vae_path or "",
            "te_path": te_path or "",
            "tokenizer_path": tokenizer_path or "",
        }
        if remote_server is not None:
            # ferrite-server /v1/models/load expects the tagged {id, path} shape.
            resp = remote_server.load_model({"id": model_id, "path": dit_path or ""})
            pipeline = {"mode": "remote", "server": remote_server, **paths, "load_response": resp}
        else:
            pipeline = {"mode": "local", **paths}
        return (pipeline,)


class FerriteQwen3TextEncode:
    """Zero-Python FditQwen3Te encode when available, else a structured prompt payload."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "model_arch": (["flux2", "flux3"],),
                "seq_len": ("INT", {"default": 512, "min": 1, "max": 4096, "step": 64}),
            },
            "optional": {
                "te_path": ("STRING", {"default": ""}),
                "tokenizer_path": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("FERRITE_PROMPT",)
    FUNCTION = "encode"
    CATEGORY = "Ferrite-DiT/Remote"

    def encode(self, prompt: str, negative_prompt: str, model_arch: str, seq_len: int,
               te_path: str = "", tokenizer_path: str = "", remote_server=None):
        payload = {
            "prompt": prompt or "",
            "negative_prompt": negative_prompt or "",
            "model_arch": model_arch,
            "seq_len": int(seq_len),
            "te_path": te_path or "",
            "tokenizer_path": tokenizer_path or "",
        }
        if te_path and remote_server is None:
            # Local zero-Python Qwen3 TE path (best effort; degrades to structured payload).
            try:
                torch = _torch()
                from src.fdit_cuda_ext import FditQwen3TeRunner
                with FditQwen3TeRunner(te_path) as te:
                    info = te.info()
                    payload["te_info"] = {
                        "out_dim": int(getattr(info, "out_dim", 0)),
                        "num_extract": int(getattr(info, "num_extract", 0)),
                    }
            except Exception:
                pass  # structured payload remains valid for FerriteGenerate
        return ({"kind": "ferrite_prompt", **payload},)


class FerriteRefKVAttach:
    """Attach a reference image to the Ref-KV chain (remote /v1/assets upload or local RGB8)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "untwist": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "prev_refs": ("FERRITE_REFS",),
                "remote_server": ("FERRITE_SERVER",),
                "kv_cache_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("FERRITE_REFS",)
    FUNCTION = "attach"
    CATEGORY = "Ferrite-DiT/Remote"

    def attach(self, image, weight: float, untwist: float,
               prev_refs=None, remote_server=None, kv_cache_path: str = ""):
        entries = list((prev_refs or {}).get("entries", [])) if isinstance(prev_refs, dict) else []
        if remote_server is not None:
            png = image_tensor_to_png_bytes(image)
            asset = remote_server.upload_asset(png, content_type="image/png")
            sha = str(asset.get("sha256") or "")
            if not sha:
                raise FerriteRemoteError(f"asset upload returned no sha256: {asset}")
            entry = {"asset_sha256": sha, "weight": float(weight), "untwist": float(untwist)}
        else:
            torch = _torch()
            t = image.detach().cpu().float() if hasattr(image, "detach") else image
            entry = {"tensor": t, "weight": float(weight), "untwist": float(untwist)}
        entries.append(entry)
        refs = {"kind": "ferrite_refs", "entries": entries, "kv_cache_path": kv_cache_path or ""}
        return (refs,)


# Wave FD-W9 step-cache mode ints (match `FDIT_STEP_CACHE_*` in ferrite_dit_api.h; FBC rides
# the separate `fdit_flux3_set_fbc` side channel so it maps to OFF here).
_STEP_CACHE_MODE_INTS = {"none": 0, "fbc": 0, "taylorseer": 1, "magcache": 2}


def _bind_step_cache_exports(lib):
    """Bind Wave FD-W9 step-cache exports off a loaded libferrite_dit.

    Returns ``(set_step_cache, step_cache_boundary)`` callables, or ``(None, None)`` when the
    loaded ``.so`` predates the symbols (graceful fallback for older builds).
    """
    import ctypes as _cm

    set_sym = getattr(lib, "fdit_flux3_set_step_cache", None)
    boundary_sym = getattr(lib, "fdit_flux3_step_cache_boundary", None)
    if set_sym is None or boundary_sym is None:
        return (None, None)
    # Real CDLL exports expose `argtypes`/`restype`; plain callables (tests) skip typing.
    # `fdit_flux3_set_step_cache` / `fdit_flux3_step_cache_boundary` are both `void` in the C ABI.
    if hasattr(set_sym, "argtypes"):
        set_sym.argtypes = [_cm.c_void_p, _cm.c_int32, _cm.c_int32, _cm.c_int32, _cm.c_float]
        set_sym.restype = None
        boundary_sym.argtypes = [_cm.c_void_p]
        boundary_sym.restype = None
    return (set_sym, boundary_sym)


class FerriteGenerate:
    """Full T2I / Ref-KV / NAG / DyPE generator: remote SSE job or local libferrite_dit CUDA."""

    SAMPLERS = ["euler", "res_2m", "res_2s", "er_sde", "grad_est", "dpmpp_2m",
                "heun_pp", "res_3s", "ab2"]
    SCHEDULERS = ["flux2", "beta57", "beta", "bong_tangent", "linear_quadratic",
                  "kl_optimal", "gits"]
    # Wave FD-W6b3b guidance operators (match ferrite-studio-core `GuidanceMode` serde names).
    GUIDANCE_MODES = ["standard", "cfg_zero_star", "apg", "fresca"]
    # Wave FD-W9 step-cache modes (match ferrite-studio-core `StepCacheMode` serde names).
    STEP_CACHE_MODES = ["none", "fbc", "taylorseer", "magcache"]
    # Wire names match ferrite-studio-core `FilmStock` serde snake_case exactly.
    FILM_STOCKS = ["agx_neutral", "portra400", "vision3_250d", "vision3_500t", "provia100f", "trix400"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("FERRITE_PIPELINE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1}),
                "sampler": (cls.SAMPLERS,),
                "scheduler": (cls.SCHEDULERS,),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "prompt_obj": ("FERRITE_PROMPT",),
                "refs": ("FERRITE_REFS",),
                "remote_server": ("FERRITE_SERVER",),
                "dype": ("BOOLEAN", {"default": False}),
                "film_stock": (cls.FILM_STOCKS,),
                "texture": ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "atmosphere": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "film_grade": ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                # Wave FD-W6b3b/W9: guidance + step-cache tuning (all optional, backward compatible).
                "guidance": (cls.GUIDANCE_MODES,),
                "cfg_zero_init_steps": ("INT", {"default": 0, "min": 0, "max": 64}),
                "apg_momentum": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fresca_scale_low": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "fresca_scale_high": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "step_cache": (cls.STEP_CACHE_MODES,),
                "step_cache_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "step_cache_interval": ("INT", {"default": 1, "min": 1, "max": 8}),
                "step_cache_warmup": ("INT", {"default": 0, "min": 0, "max": 16}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    FUNCTION = "generate"
    CATEGORY = "Ferrite-DiT"

    def generate(
        self,
        pipeline: dict,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        sampler: str,
        scheduler: str,
        negative_prompt: str = "",
        prompt_obj=None,
        refs=None,
        remote_server=None,
        dype: bool = False,
        film_stock: str = "agx_neutral",
        texture: float = 35.0,
        atmosphere: float = 30.0,
        film_grade: float = 35.0,
        denoise: float = 1.0,
        guidance: str = "standard",
        cfg_zero_init_steps: int = 0,
        apg_momentum: float = 0.0,
        fresca_scale_low: float = 1.0,
        fresca_scale_high: float = 1.0,
        step_cache: str = "none",
        step_cache_threshold: float = 0.0,
        step_cache_interval: int = 1,
        step_cache_warmup: int = 0,
    ):
        recipe = {
            "schema_version": 1,  # matches RECIPE_SCHEMA_VERSION in ferrite-studio-core
            "model": (pipeline or {}).get("model_id", "klein-4b"),
            "quant": (pipeline or {}).get("quant", "nvfp4"),
            "prompt": prompt or "",
            "negative_prompt": negative_prompt or "",
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "seed": int(seed),
            "sampler": sampler,
            "scheduler": scheduler,
            "dype": bool(dype),
            "film_stock": film_stock,
            "sliders": {"texture": float(texture), "atmosphere": float(atmosphere),
                        "film_grade": float(film_grade)},
            "denoise": float(denoise),
            "advanced": {
                "dype": bool(dype),
                "untwist": 0.0,
                "detail_daemon": 0.0,
                "circular_pbr": False,
                "alpha_rgba": False,
                "sampler": sampler,
                "scheduler": scheduler,
                # Wave FD-W6b3b/W9 guidance + step-cache knobs (recipe serde names).
                "guidance": guidance,
                "cfg_zero_init_steps": int(cfg_zero_init_steps),
                "apg_momentum": float(apg_momentum),
                "fresca_scale_low": float(fresca_scale_low),
                "fresca_scale_high": float(fresca_scale_high),
                "step_cache_mode": step_cache,
                "step_cache_threshold": float(step_cache_threshold),
                "step_cache_interval": int(step_cache_interval),
                "step_cache_warmup": int(step_cache_warmup),
            },
        }
        if isinstance(prompt_obj, dict):
            recipe["prompt_obj"] = prompt_obj
            if not recipe["prompt"] and prompt_obj.get("prompt"):
                recipe["prompt"] = prompt_obj["prompt"]
            if not recipe["negative_prompt"] and prompt_obj.get("negative_prompt"):
                recipe["negative_prompt"] = prompt_obj["negative_prompt"]
        ref_entries = refs["entries"] if isinstance(refs, dict) and refs.get("entries") else []
        ref_asset_sha256s = [str(e["asset_sha256"]) for e in ref_entries
                             if isinstance(e, dict) and e.get("asset_sha256")]

        server = remote_server if remote_server is not None else (pipeline or {}).get("server")
        if server is not None:
            # Real ferrite-server JobRequest shape: {kind: generate, recipe: {...}, refs: [...]}.
            payload = {"kind": "generate", "tag": "generate",
                       "recipe": recipe, "refs": ref_entries,
                       "ref_asset_sha256s": ref_asset_sha256s}
            bar = _progress_bar(max(1, int(steps)))

            def _on_progress(step, total_steps, sigma, stage):
                bar.update(1)

            record = _remote_job(server, payload, on_progress=_on_progress)
            image = _result_image_from_record(server, record)
            shot_id = _shot_id_of(record)
            return (image, shot_id, json.dumps(recipe, ensure_ascii=False))

        image = self._local_generate(pipeline or {}, recipe)
        shot_id = f"local-{int(seed)}-{int(steps)}"
        return (image, shot_id, json.dumps(recipe, ensure_ascii=False))

    def _local_generate(self, pipeline: dict, recipe: dict):
        torch = _torch()
        try:
            from src.fdit_cuda_ext import FditFlux3Runner, FditQwen3TeRunner, load_lib
        except Exception as e:  # pragma: no cover - headless environments
            raise RuntimeError(
                "local FerriteGenerate requires src.fdit_cuda_ext + libferrite_dit.so/.dll "
                f"(or connect a remote ferrite-server): {e}") from e
        lib = load_lib()  # raises FileNotFoundError with candidate list when the shared lib is absent
        dit_path = pipeline.get("dit_path", "")
        if not dit_path:
            raise RuntimeError("local FerriteGenerate requires pipeline['dit_path'] (FLUX.2/3 safetensors)")
        w, h = int(recipe["width"]), int(recipe["height"])
        # FLUX.2/3 VAE downscales by 16x (latent [1, 128, H/16, W/16]).
        lat_h, lat_w = max(1, h // 16), max(1, w // 16)
        gen = torch.Generator().manual_seed(int(recipe["seed"]))
        x = torch.randn((1, 128, lat_h, lat_w), generator=gen, dtype=torch.float32)
        txt = None
        te_path = pipeline.get("te_path", "")
        seq_len = int((recipe.get("prompt_obj") or {}).get("seq_len", 512))
        prompt_text = recipe.get("prompt", "")
        if te_path:
            try:
                ids = _tokenize_prompt(prompt_text, pipeline.get("tokenizer_path", ""), seq_len)
                with FditQwen3TeRunner(te_path) as te:
                    txt = te.encode_ids(ids if ids else [0] * seq_len, out_device="cuda")
            except Exception:
                txt = None
        n_steps = int(recipe["steps"])
        x_f32 = x.to(device="cuda", dtype=torch.bfloat16).contiguous()
        adv = recipe.get("advanced") or {}
        sc_mode = str(adv.get("step_cache_mode") or "none")
        sched_name = str(adv.get("scheduler") or "flux2")
        with FditFlux3Runner(dit_path) as eng:
            # Resolve model-authentic sigma schedule shift (F3-2: Flux3 constant mu=ln(6.93)=1.93586;
            # Flux2 empirical mu(seq, steps); unshifted linear for linear_quadratic/kl_optimal/gits).
            if sched_name in ("linear_quadratic", "kl_optimal", "gits", "bong_tangent"):
                mu = 0.0
            else:
                try:
                    st = eng.stats()
                    is_flux3 = (int(getattr(st, "flow_map", 0)) != 0) or (int(getattr(st, "arch", 0)) == 3)
                except Exception:
                    is_flux3 = ("flux3" in str(recipe.get("model", "")).lower())
                if is_flux3:
                    mu = 1.93586
                else:
                    seq = float(lat_h * lat_w)
                    m200 = 0.00016927 * seq + 0.45666666
                    m10 = 8.73809524e-05 * seq + 1.89833333
                    mu = m200 if seq > 4300.0 else (((m200 - m10) / 190.0) * n_steps + (m200 - 200.0 * ((m200 - m10) / 190.0)))
            if mu > 0.0:
                emu = math.exp(mu)
                sigmas = [
                    1.0 if i == 0 else (0.0 if i == n_steps else emu / (emu + (1.0 / (1.0 - i / n_steps) - 1.0)))
                    for i in range(n_steps + 1)
                ]
            else:
                sigmas = [1.0 - i / n_steps for i in range(n_steps + 1)]
            # Wave FD-W9 step-cache binding (graceful fallback on older .so without symbols).
            set_step_cache, step_cache_boundary = _bind_step_cache_exports(lib)
            handle = getattr(eng, "_handle", None)
            sc_thr = float(adv.get("step_cache_threshold", 0.0))
            if set_step_cache is not None and handle is not None:
                # ALWAYS (re)set the cache mode: `none` must explicitly reset to OFF so a cached
                # engine never carries sticky TaylorSeer/MagCache/FBC state across shots.
                set_step_cache(handle, _STEP_CACHE_MODE_INTS.get(sc_mode, 0),
                               int(adv.get("step_cache_interval", 1)),
                               int(adv.get("step_cache_warmup", 0)), sc_thr)
                if sc_mode == "fbc":
                    eng.set_fbc(sc_thr, 1)
                else:
                    eng.set_fbc(0.0, 0)
                    eng.reset_fbc()
                # Force a fresh boundary ONCE per run (mirrors studio-core's FbcResetGuard);
                # calling it per-step would wipe TaylorSeer/MagCache residual history.
                if step_cache_boundary is not None:
                    step_cache_boundary(handle)
            for i in range(n_steps):
                vel = eng.forward(x_f32, float(sigmas[i]), txt if i == 0 else None,
                                  next_sigma=float(sigmas[i + 1]), reuse_txt=(i > 0))
                x_f32 = (x_f32.float() + vel.float() * (float(sigmas[i + 1]) - float(sigmas[i]))).to(torch.bfloat16)
        vae_path = pipeline.get("vae_path", "")
        if vae_path:
            from src.fdit_cuda_ext import FditFlux2VaeRunner
            with FditFlux2VaeRunner(vae_path) as cv:
                arr = cv.decode_rgb8(x_f32.float().cpu(), tile_latent=48, overlap_latent=10,
                                     sync_groupnorm=True, gn_blend_alpha=1.0)
            return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
        return x_f32.float().clamp_(0.0, 1.0).unsqueeze(0) if x_f32.ndim == 3 else x_f32.float().clamp_(0.0, 1.0)


class FerriteEditE1v2c:
    """E1-v2c masked inpaint / outpaint / object removal (expand_inpaint job + SSE ProgressBar)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("FERRITE_PIPELINE",),
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "edit_task": (["inpaint", "outpaint", "remove"],),
                "edit_blend": (["poisson", "multiband"],),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "edit"
    CATEGORY = "Ferrite-DiT/Remote"

    def edit(self, pipeline: dict, image, mask, prompt: str, edit_task: str, edit_blend: str,
             steps: int, seed: int, denoise: float, remote_server=None):
        server = remote_server if remote_server is not None else (pipeline or {}).get("server")
        if server is None:
            raise FerriteRemoteError(
                "FerriteEditE1v2c requires a remote ferrite-server (connect FerriteRemoteServerConfig)")
        img_png = image_tensor_to_png_bytes(image)
        mask_png = mask_tensor_to_png_bytes(mask)
        img_asset = server.upload_asset(img_png, content_type="image/png")
        mask_asset = server.upload_asset(mask_png, content_type="image/png")
        import numpy as _np
        _arr = image.detach().cpu().numpy() if hasattr(image, "detach") else image
        if getattr(_arr, "ndim", 0) == 4:
            _arr = _arr[0]
        _h, _w = int(_arr.shape[0]), int(_arr.shape[1])
        payload = {
            "kind": "generate",
            "tag": "edit",
            "ref_asset_sha256s": [str(img_asset.get("sha256") or "")],
            "mask_asset_sha256": str(mask_asset.get("sha256") or ""),
            "recipe": {
                "schema_version": 1,
                "model": (pipeline or {}).get("model_id", "klein-4b"),
                "quant": (pipeline or {}).get("quant", "nvfp4"),
                "width": _w,
                "height": _h,
                "steps": int(steps),
                "seed": int(seed),
                "denoise": float(denoise),
                "prompt": prompt or "",
                "mode": "expand_inpaint",
                "task": edit_task,
                "blend": edit_blend,
            },
        }
        bar = _progress_bar(max(1, int(steps)))

        def _on_progress(step, total_steps, sigma, stage):
            bar.update(1)

        record = _remote_job(server, payload, on_progress=_on_progress)
        result_image = _result_image_from_record(server, record)
        return (result_image, _shot_id_of(record))


class FerriteDarkroomFX:
    """Real GPU Darkroom Post-FX: remote `/v1/darkroom/render` (<20 ms) or local ctypes strip driver."""

    # Wire names match ferrite-studio-core `FilmStock` serde snake_case exactly.
    FILM_STOCKS = ["agx_neutral", "portra400", "vision3_250d", "vision3_500t", "provia100f", "trix400"]
    BEAUTY_PRESETS = ["editorial_beauty", "raw_macro", "neutral"]
    OPTICAL_PRESETS = ["v42_balanced", "v42_leica_pop", "v41_legacy"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "texture": ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "atmosphere": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "film_grade": ("FLOAT", {"default": 35.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "film_stock": (cls.FILM_STOCKS,),
                "beauty_preset": (cls.BEAUTY_PRESETS,),
                "optical_preset": (cls.OPTICAL_PRESETS,),
                "pop_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lut_cube_path": ("STRING", {"default": ""}),
                "lut_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "image": ("IMAGE",),
                "shot_id": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply"
    CATEGORY = "Ferrite-DiT/PostFX"

    def apply(self, texture: float, atmosphere: float, film_grade: float, film_stock: str,
              beauty_preset: str, optical_preset: str, pop_strength: float,
              lut_cube_path: str, lut_strength: float,
              image=None, shot_id: str = "", remote_server=None):
        darkroom_req = {
            "sliders": {"texture": float(texture), "atmosphere": float(atmosphere),
                        "film_grade": float(film_grade)},
            "film_stock": film_stock,
            "beauty_preset": beauty_preset,
            "optical_preset": optical_preset,
            "pop_strength": float(pop_strength),
            "lut_cube": lut_cube_path or None,
            "lut_strength": float(lut_strength),
        }
        if remote_server is not None and shot_id:
            png = remote_server.render_darkroom(shot_id, darkroom_req, fmt="png")
            return (png_bytes_to_image_tensor(png),)
        if image is None:
            raise FerriteRemoteError(
                "FerriteDarkroomFX needs either a remote_server + shot_id or a local IMAGE input")
        return (self._local_darkroom(image, darkroom_req),)

    def _local_darkroom(self, image, req: dict):
        torch = _torch()
        lib = _local_lib()
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else image
        if hasattr(arr, "shape") and arr.ndim == 4:
            arr = arr[0]
        h, w = int(arr.shape[0]), int(arr.shape[1])
        import numpy as np
        rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32))
        out = np.empty_like(rgb)
        stock_idx = self.FILM_STOCKS.index(req["film_stock"]) if req["film_stock"] in self.FILM_STOCKS else 0
        P = _fdit_darkroom_params_type()
        lib.fdit_darkroom_params_from_studio.argtypes = [
            _ctypes_mod.c_float, _ctypes_mod.c_float, _ctypes_mod.c_float, _ctypes_mod.c_int32]
        lib.fdit_darkroom_params_from_studio.restype = P
        params = lib.fdit_darkroom_params_from_studio(
            float(req["sliders"]["texture"]) / 100.0,
            float(req["sliders"]["atmosphere"]) / 100.0,
            float(req["sliders"]["film_grade"]) / 100.0,
            stock_idx,
        )
        # ComfyUI IMAGE tensors are sRGB [0,1]: decode in, encode out, clamp highlights.
        params.input_is_srgb = 1
        params.output_is_srgb = 1
        params.clamp_output = 1
        lib.fdit_darkroom_process_host_striped_f32.argtypes = [
            _c_void_p(), _c_void_p(), _c_void_p(),
            _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.c_int32,
            _ctypes_mod.POINTER(P), _ctypes_mod.POINTER(_ctypes_mod.c_size_t), _c_void_p()]
        lib.fdit_darkroom_process_host_striped_f32.restype = _ctypes_mod.c_int32
        rc = lib.fdit_darkroom_process_host_striped_f32(
            rgb.ctypes.data_as(_c_void_p()), out.ctypes.data_as(_c_void_p()),
            None, w, h, 320, _byref(params), None, None)
        if rc != 0:
            raise RuntimeError(f"fdit_darkroom_process_host_striped_f32 failed with rc={rc}")
        return torch.from_numpy(out).unsqueeze(0)


class FerriteSeedVR2Upscale:
    """1-step SeedVR2 4K-8K upscaler: remote upscale job or local ctypes fdit_seedvr2_upscale_rgb8."""

    COLOR_FIXES = ["wavelet", "lab", "adain"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_width": ("INT", {"default": 4096, "min": 512, "max": 8192, "step": 16}),
                "target_height": ("INT", {"default": 4096, "min": 512, "max": 8192, "step": 16}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1}),
                "color_fix": (cls.COLOR_FIXES,),
            },
            "optional": {
                "dit_path": ("STRING", {"default": ""}),
                "vae_path": ("STRING", {"default": ""}),
                "shot_id": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "upscale"
    CATEGORY = "Ferrite-DiT/PostFX"

    def upscale(self, image, target_width: int, target_height: int, seed: int, color_fix: str,
                dit_path: str = "", vae_path: str = "", shot_id: str = "", remote_server=None):
        if remote_server is not None:
            png = image_tensor_to_png_bytes(image)
            asset = remote_server.upload_asset(png, content_type="image/png")
            request: dict = {
                "target_width": int(target_width),
                "target_height": int(target_height),
                "seed": int(seed),
                "color_fix": color_fix,
            }
            if shot_id:
                request["shot_id"] = shot_id
            payload = {
                "kind": "upscale",
                "tag": "upscale",
                "input_asset_sha256": str(asset.get("sha256") or ""),
                "request": request,
            }
            bar = _progress_bar(4)

            def _on_progress(step, total_steps, sigma, stage):
                bar.update(1)

            record = _remote_job(remote_server, payload, on_progress=_on_progress)
            result_image = _result_image_from_record(remote_server, record)
            return (result_image, _shot_id_of(record))
        return (self._local_upscale(image, int(target_width), int(target_height), int(seed), color_fix,
                                    dit_path, vae_path), f"local-upscale-{int(seed)}")

    def _local_upscale(self, image, tw: int, th: int, seed: int, color_fix: str,
                       dit_path: str, vae_path: str):
        torch = _torch()
        lib = _local_lib()
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else image
        if hasattr(arr, "shape") and arr.ndim == 4:
            arr = arr[0]
        import numpy as np
        rgb8 = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        h, w = int(rgb8.shape[0]), int(rgb8.shape[1])
        P = _fdit_seedvr2_params_type()
        lib.fdit_seedvr2_upscale_default_params.argtypes = [_ctypes_mod.POINTER(P)]
        lib.fdit_seedvr2_upscale_default_params.restype = None
        params = P()
        lib.fdit_seedvr2_upscale_default_params(_byref(params))
        params.target_width = int(tw)
        params.target_height = int(th)
        params.seed = int(seed)
        params.color_fix = {"wavelet": 1, "adain": 2, "lab": 3}.get(color_fix, 1)
        out_w, out_h = max(2, tw & ~1), max(2, th & ~1)
        out = np.empty((out_h, out_w, 3), dtype=np.uint8)
        lib.fdit_seedvr2_upscale_rgb8.argtypes = [
            _ctypes_mod.c_char_p, _ctypes_mod.c_char_p, _c_void_p(),
            _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.POINTER(P),
            _c_void_p(), _c_void_p(), _c_void_p()]
        lib.fdit_seedvr2_upscale_rgb8.restype = _ctypes_mod.c_int32
        rc = lib.fdit_seedvr2_upscale_rgb8(
            os.fsencode(dit_path or ""), os.fsencode(vae_path or ""),
            rgb8.ctypes.data_as(_c_void_p()), w, h,
            _byref(params),
            out.ctypes.data_as(_c_void_p()), None, None)
        if rc != 0:
            raise RuntimeError(f"fdit_seedvr2_upscale_rgb8 failed with rc={rc}")
        return torch.from_numpy(out.astype(np.float32) / 255.0).unsqueeze(0)


class FerriteAlphaAnything:
    """RGBA alpha matting: local guided filter + alpha decoder, or remote matting job."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "guided_radius": ("INT", {"default": 8, "min": 1, "max": 64, "step": 1}),
                "guided_eps": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.001}),
            },
            "optional": {
                "alpha_decoder_path": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "matte"
    CATEGORY = "Ferrite-DiT/PostFX"

    def matte(self, image, guided_radius: int, guided_eps: float,
              alpha_decoder_path: str = "", remote_server=None):
        if remote_server is not None:
            png = image_tensor_to_png_bytes(image)
            asset = remote_server.upload_asset(png, content_type="image/png")
            payload = {
                "kind": "alpha_matting",
                "tag": "matting",
                "image_sha256": str(asset.get("sha256") or ""),
                "guided_radius": int(guided_radius),
                "guided_eps": float(guided_eps),
            }
            record = _remote_job(remote_server, payload)
            rgba = _result_image_from_record(remote_server, record)
            return self._split_rgba(rgba)
        torch = _torch()
        lib = _local_lib()
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else image
        if hasattr(arr, "shape") and arr.ndim == 4:
            arr = arr[0]
        import numpy as np
        rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32))
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        alpha = np.ones((h, w), dtype=np.float32)
        # fdit_alpha_guided_refine_f32 takes DEVICE pointers: FP16 RGB guide + FP32 alpha
        # in/out (12-arg signature: guide, a_in, a_out, w, h, channels, radius, eps,
        # input_is_srgb, d_ws, ws_bytes, stream).
        if torch.cuda.is_available() and hasattr(lib, "fdit_alpha_guided_refine_f32"):
            guide = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float16).contiguous()
            a_in = torch.from_numpy(alpha).to(device="cuda", dtype=torch.float32).contiguous()
            a_out = torch.empty_like(a_in)
            lib.fdit_alpha_guided_refine_f32.argtypes = [
                _c_void_p(), _c_void_p(), _c_void_p(),
                _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _ctypes_mod.c_int32, _ctypes_mod.c_float, _ctypes_mod.c_int32,
                _c_void_p(), _ctypes_mod.c_size_t, _c_void_p()]
            lib.fdit_alpha_guided_refine_f32.restype = _ctypes_mod.c_int32
            rc = lib.fdit_alpha_guided_refine_f32(
                guide.data_ptr(), a_in.data_ptr(), a_out.data_ptr(),
                w, h, 3, int(guided_radius), float(guided_eps), 1, None, 0, None)
            if rc == 0:
                alpha = a_out.cpu().numpy()
        rgba = np.concatenate([rgb, alpha[..., None]], axis=2)
        out_img = torch.from_numpy(rgba).unsqueeze(0)
        out_mask = torch.from_numpy(alpha).unsqueeze(0)
        return (out_img, out_mask)

    @staticmethod
    def _split_rgba(rgba):
        torch = _torch()
        import numpy as np
        arr = rgba.detach().cpu().float().numpy() if hasattr(rgba, "detach") else rgba
        if hasattr(arr, "shape") and arr.ndim == 4:
            arr = arr[0]
        if arr.shape[-1] >= 4:
            rgb, alpha = arr[..., :3], arr[..., 3]
        else:
            rgb, alpha = arr, np.ones(arr.shape[:2], dtype=arr.dtype)
        return (torch.from_numpy(np.ascontiguousarray(rgb)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(alpha)).unsqueeze(0))


class FerriteMiniMaxH3Generate:
    """MiniMax H3 native 4MP generator (2048x2048+): remote minimax_h3 job or local CUDA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 2048, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 2048, "min": 64, "max": 4096, "step": 16}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 50, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1}),
            },
            "optional": {
                "dit_path": ("STRING", {"default": ""}),
                "vae_path": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "generate"
    CATEGORY = "Ferrite-DiT"

    def generate(self, prompt: str, width: int, height: int, steps: int, seed: int,
                 dit_path: str = "", vae_path: str = "", remote_server=None):
        w, h = int(width), int(height)
        if w % 16 != 0 or h % 16 != 0:
            raise ValueError(f"MiniMax H3 requires 16-px multiples (got {w}x{h})")
        if w * h < 2048 * 2048:
            print(f"[FerriteMiniMaxH3] warning: {w}x{h} is below the native 4 MP target (2048x2048)")
        payload = {
            "kind": "minimax_h3",
            "tag": "h3",
            "request": {
                "prompt": prompt or "",
                "width": w,
                "height": h,
                "steps": int(steps),
                "seed": int(seed),
            },
        }
        if remote_server is not None:
            bar = _progress_bar(max(1, int(steps)))

            def _on_progress(step, total_steps, sigma, stage):
                bar.update(1)

            record = _remote_job(remote_server, payload, on_progress=_on_progress)
            image = _result_image_from_record(remote_server, record)
            return (image, _shot_id_of(record))
        # Local path: native MiniMax H3 engine via ctypes (NEVER the FLUX.3 runner).
        torch = _torch()
        lib = _local_lib()
        if not dit_path:
            raise RuntimeError(
                "local MiniMax H3 generation requires dit_path (or connect a remote ferrite-server)")
        if not vae_path:
            raise RuntimeError(
                "local MiniMax H3 generation requires vae_path (or connect a remote ferrite-server)")
        import numpy as np
        # H3 latent is [24, H/16, W/16]; VAE decodes to [lat_h*16, lat_w*16, 3].
        lat_h, lat_w = max(1, h // 16), max(1, w // 16)
        DitCfg = _fdit_h3_dit_config_type()
        dit_cfg = DitCfg()
        lib.fdit_minimax_h3_dit_default_config.argtypes = [_ctypes_mod.POINTER(DitCfg)]
        lib.fdit_minimax_h3_dit_default_config.restype = None
        lib.fdit_minimax_h3_dit_default_config(_byref(dit_cfg))
        dit = _ctypes_mod.c_void_p()
        lib.fdit_minimax_h3_dit_create.argtypes = [
            _ctypes_mod.c_char_p, _ctypes_mod.POINTER(DitCfg), _ctypes_mod.POINTER(_ctypes_mod.c_void_p)]
        lib.fdit_minimax_h3_dit_create.restype = _ctypes_mod.c_int32
        rc = lib.fdit_minimax_h3_dit_create(os.fsencode(dit_path), _byref(dit_cfg), _byref(dit))
        if rc != 0 or not dit.value:
            raise RuntimeError(f"fdit_minimax_h3_dit_create failed with rc={rc}")
        try:
            SP = _fdit_h3_sample_params_type()
            sp = SP()
            lib.fdit_minimax_h3_sample_default_params.argtypes = [_ctypes_mod.POINTER(SP)]
            lib.fdit_minimax_h3_sample_default_params.restype = None
            lib.fdit_minimax_h3_sample_default_params(_byref(sp))
            sp.num_steps = int(steps)
            sp.seed = int(seed)
            sp.cfg_scale = 1.0
            out_lat = np.empty((24, lat_h, lat_w), dtype=np.float32)
            lib.fdit_minimax_h3_dit_sample_pdd_f32.argtypes = [
                _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _c_void_p(), _c_void_p(), _ctypes_mod.c_int32,
                _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.POINTER(SP),
                _c_void_p(), _c_void_p(), _c_void_p()]
            lib.fdit_minimax_h3_dit_sample_pdd_f32.restype = _ctypes_mod.c_int32
            rc = lib.fdit_minimax_h3_dit_sample_pdd_f32(
                dit, None, lat_h, lat_w, None, 0, 0, None, None, 0, None, 0,
                _byref(sp), out_lat.ctypes.data_as(_c_void_p()), None, None)
            if rc != 0:
                raise RuntimeError(f"fdit_minimax_h3_dit_sample_pdd_f32 failed with rc={rc}")
            VCfg = _fdit_h3_vae_config_type()
            vae_cfg = VCfg()
            lib.fdit_minimax_h3_vae_default_config.argtypes = [_ctypes_mod.POINTER(VCfg)]
            lib.fdit_minimax_h3_vae_default_config.restype = None
            lib.fdit_minimax_h3_vae_default_config(_byref(vae_cfg))
            vae = _ctypes_mod.c_void_p()
            lib.fdit_minimax_h3_vae_create.argtypes = [
                _ctypes_mod.c_char_p, _ctypes_mod.POINTER(VCfg), _ctypes_mod.POINTER(_ctypes_mod.c_void_p)]
            lib.fdit_minimax_h3_vae_create.restype = _ctypes_mod.c_int32
            rc = lib.fdit_minimax_h3_vae_create(os.fsencode(vae_path), _byref(vae_cfg), _byref(vae))
            if rc != 0 or not vae.value:
                raise RuntimeError(f"fdit_minimax_h3_vae_create failed with rc={rc}")
            try:
                rgb8 = np.empty((lat_h * 16, lat_w * 16, 3), dtype=np.uint8)
                lib.fdit_minimax_h3_vae_decode_f32.argtypes = [
                    _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                    _ctypes_mod.c_int32, _c_void_p(), _c_void_p(), _c_void_p()]
                lib.fdit_minimax_h3_vae_decode_f32.restype = _ctypes_mod.c_int32
                rc = lib.fdit_minimax_h3_vae_decode_f32(
                    vae, out_lat.ctypes.data_as(_c_void_p()), lat_h, lat_w, 0,
                    None, rgb8.ctypes.data_as(_c_void_p()), None)
                if rc != 0:
                    raise RuntimeError(f"fdit_minimax_h3_vae_decode_f32 failed with rc={rc}")
            finally:
                lib.fdit_minimax_h3_vae_destroy.argtypes = [_c_void_p()]
                lib.fdit_minimax_h3_vae_destroy(vae)
        finally:
            lib.fdit_minimax_h3_dit_destroy.argtypes = [_c_void_p()]
            lib.fdit_minimax_h3_dit_destroy(dit)
        return (torch.from_numpy(rgb8.astype(np.float32) / 255.0).unsqueeze(0),
                f"local-minimax-{int(seed)}")


class FerriteZImageGenerate:
    """Z-Image Turbo / Base / Edit (Tongyi-MAI Apache-2.0) native S3-DiT generator.

    Binds `fdit_zimage_default_config` / `fdit_zimage_create` / `fdit_zimage_generate_rgb8` /
    `fdit_zimage_destroy` straight through ctypes (zero PyTorch at runtime). The prompt is
    wrapped in the Z-Image Qwen3 chat template and encoded with the native Qwen3 TE
    (extract_layers={35}, cap_feat_dim=2560); decoding runs through the 16-ch VAE wired into
    the engine config at create time (`FditZImageConfig.vae_path`).
    """

    VARIANTS = ["turbo", "base", "edit"]
    # Z-Image Qwen3 chat template (matches ferrite-studio-core PromptTemplate::ZImageQwen3).
    CHAT_TEMPLATE = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "zimage_path": ("STRING", {"default": ""}),
                "qwen3_te_path": ("STRING", {"default": ""}),
                "vae_path": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "cfg_scale": ("FLOAT", {"default": 1.0}),
                "shift": ("FLOAT", {"default": 3.0}),
                "seed": ("INT", {"default": 42}),
                "variant": (cls.VARIANTS,),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "Ferrite-DiT"

    def generate(self, zimage_path: str, qwen3_te_path: str, vae_path: str, prompt: str,
                 negative_prompt: str, width: int, height: int, steps: int,
                 cfg_scale: float, shift: float, seed: int, variant: str):
        w, h = int(width), int(height)
        if w % 16 != 0 or h % 16 != 0:
            raise ValueError(f"Z-Image requires 16-px multiples (got {w}x{h})")
        torch = _torch()
        import numpy as np
        lib = _local_lib()
        # Base/Edit are CFG-capable; Turbo stays CFG-free unless an explicit scale is given.
        eff_cfg = float(cfg_scale)
        if variant in ("base", "edit") and eff_cfg <= 1.0:
            eff_cfg = 3.5
        lat_h, lat_w = h // 8, w // 8
        # `fdit_zimage_generate_rgb8` requires cfg->vae_path at create time: fail fast.
        if not vae_path:
            raise ValueError("FerriteZImageGenerate requires a non-empty vae_path")

        # Encode the caption embeddings FIRST (TE VRAM is released when the runner exits)
        # so the S3-DiT weights never co-reside with the Qwen3 TE, and `cap_emb` stays
        # alive for the whole generate call (no dangling data_ptr).
        cap_emb, cap_ptr, cap_is_device, cap_len = self._encode_cap(qwen3_te_path, prompt)

        ZCfg = _fdit_zimage_config_type()
        cfg = ZCfg()
        lib.fdit_zimage_default_config.argtypes = [_ctypes_mod.POINTER(ZCfg)]
        lib.fdit_zimage_default_config.restype = None
        lib.fdit_zimage_default_config(_byref(cfg))
        cfg.shift = float(shift)
        cfg.steps = int(steps)
        cfg.cfg_scale = eff_cfg
        if vae_path:
            # `fdit_zimage_generate_rgb8` requires cfg->vae_path at create time.
            cfg.vae_path = os.fsencode(vae_path)
        z = _ctypes_mod.c_void_p()
        lib.fdit_zimage_create.argtypes = [
            _ctypes_mod.c_char_p, _ctypes_mod.POINTER(ZCfg),
            _ctypes_mod.POINTER(_ctypes_mod.c_void_p)]
        lib.fdit_zimage_create.restype = _ctypes_mod.c_int32
        rc = lib.fdit_zimage_create(os.fsencode(zimage_path), _byref(cfg), _byref(z))
        if rc != 0 or not z.value:
            raise RuntimeError(f"fdit_zimage_create failed with rc={rc}")
        try:
            # `cap_emb` stays bound until this frame exits: the BF16 buffer backing
            # `cap_ptr` must outlive the whole generate call.
            _ = cap_emb
            rgb8 = np.empty((h, w, 3), dtype=np.uint8)
            lib.fdit_zimage_generate_rgb8.argtypes = [
                _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.c_uint32,
                _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32, _c_void_p()]
            lib.fdit_zimage_generate_rgb8.restype = _ctypes_mod.c_int32
            rc = lib.fdit_zimage_generate_rgb8(
                z, cap_ptr, cap_is_device, cap_len, lat_h, lat_w, int(seed),
                rgb8.ctypes.data_as(_c_void_p()), w, h, None)
            if rc != 0:
                raise RuntimeError(f"fdit_zimage_generate_rgb8 failed with rc={rc}")
        finally:
            lib.fdit_zimage_destroy.argtypes = [_c_void_p()]
            lib.fdit_zimage_destroy(z)
        return (torch.from_numpy(rgb8.astype(np.float32) / 255.0).unsqueeze(0),)

    def _encode_cap(self, te_path: str, prompt: str):
        """Qwen3 TE encode of the Z-Image chat-template prompt -> (emb, ptr, is_device, len).

        The returned tensor keeps the BF16 buffer alive for the caller (the raw pointer alone
        would dangle once the tensor is freed).

        extract_layers={35} gives exactly one 2560-d BF16 feature per token; variable length
        (no forced 512-token padding) matching the native pipeline.
        """
        from src.fdit_cuda_ext import FditQwen3TeRunner
        text = self.CHAT_TEMPLATE.format(prompt=(prompt or "").replace("\r\n", "\n").strip())
        ids = self._tokenize_text(text)
        with FditQwen3TeRunner(te_path, extract_layers=(35,)) as te:
            info = te.info()
            if int(info.num_extract) != 1 or int(info.out_dim) != 2560:
                raise RuntimeError(
                    f"Z-Image needs Qwen3 TE num_extract=1 / out_dim=2560 "
                    f"(got {info.num_extract}/{info.out_dim})")
            emb = te.encode_ids(ids)  # [1, L, 2560] BF16
            emb = emb.squeeze(0).contiguous()
            is_dev = 1 if emb.is_cuda else 0
            return emb, emb.data_ptr(), is_dev, int(emb.shape[0])

    @staticmethod
    def _tokenize_text(text: str):
        """Best-effort tokenization (transformers, then standalone tokenizer.json)."""
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
            return list(tok(text, add_special_tokens=False)["input_ids"])
        except Exception:
            pass
        try:
            from tokenizers import Tokenizer
            for cand in ("Qwen/Qwen3-4B", os.path.expanduser("~/.cache/huggingface")):
                try:
                    tj = cand if cand.endswith(".json") else os.path.join(cand, "tokenizer.json")
                    tok = Tokenizer.from_file(tj)
                    return list(tok.encode(text).ids)
                except Exception:
                    continue
        except Exception:
            pass
        raise RuntimeError("no tokenizer available for Z-Image prompt encoding")


# ctypes shims used by the local PostFX nodes (lazy so headless inspection never fails).
import ctypes as _ctypes_mod


def _c_void_p():
    return _ctypes_mod.c_void_p


def _byref(obj):
    return _ctypes_mod.byref(obj)


# Cached ctypes.Structure mirrors of the C ABI param structs (built lazily on first use).
_CTYPE_CACHE: Dict[str, object] = {}


def _fdit_darkroom_params_type():
    """Mirror of `fdit_darkroom_params_t` (cuda/include/fdit_darkroom_fx.h)."""
    if "darkroom_params" not in _CTYPE_CACHE:
        c_f, c_i, c_u32 = _ctypes_mod.c_float, _ctypes_mod.c_int32, _ctypes_mod.c_uint32

        class _FditDarkroomParams(_ctypes_mod.Structure):
            _fields_ = [
                ("texture", c_f), ("atmosphere", c_f), ("film_grade", c_f),
                ("high_boost", c_f), ("mid_atten", c_f), ("mid_chroma_atten", c_f),
                ("grain_strength", c_f), ("grain_softness", c_f), ("grain_seed", c_u32),
                ("bloom_strength", c_f), ("bloom_threshold", c_f), ("bloom_knee", c_f),
                ("halation_strength", c_f), ("halation_threshold", c_f),
                ("film_stock", c_i), ("lut", _ctypes_mod.c_void_p), ("lut_strength", c_f),
                ("input_is_srgb", c_i), ("output_is_srgb", c_i),
                ("clamp_output", c_i), ("strip_halo_rows", c_i),
            ]

        _CTYPE_CACHE["darkroom_params"] = _FditDarkroomParams
    return _CTYPE_CACHE["darkroom_params"]


def _fdit_seedvr2_params_type():
    """Mirror of `FditSeedVr2UpscaleParams` (cuda/include/fdit_seedvr2.h)."""
    if "seedvr2_params" not in _CTYPE_CACHE:
        c_f, c_i, c_u64 = _ctypes_mod.c_float, _ctypes_mod.c_int32, _ctypes_mod.c_uint64

        class _FditSeedVr2UpscaleParams(_ctypes_mod.Structure):
            _fields_ = [
                ("target_width", c_i), ("target_height", c_i), ("seed", c_u64),
                ("noise_scale", c_f), ("color_fix", c_i), ("lab_lum_weight", c_f),
                ("residency_mode", c_i), ("hybrid_resident_blocks", c_i), ("attn_mode", c_i),
                ("vae_enc_tile_px", c_i), ("vae_enc_overlap_px", c_i),
                ("vae_dec_tile_lat", c_i), ("vae_dec_overlap_lat", c_i),
                ("mlp_chunk_tokens", c_i), ("attn_chunk_tokens", c_i),
            ]

        _CTYPE_CACHE["seedvr2_params"] = _FditSeedVr2UpscaleParams
    return _CTYPE_CACHE["seedvr2_params"]


def _fdit_h3_dit_config_type():
    """Mirror of `FditMinimaxH3DitConfig` (cuda/include/fdit_minimax_h3.h)."""
    if "h3_dit_config" not in _CTYPE_CACHE:
        c_i = _ctypes_mod.c_int32

        class _FditH3DitConfig(_ctypes_mod.Structure):
            _fields_ = [
                ("residency_mode", c_i), ("hybrid_resident_blocks", c_i),
                ("attn_mode", c_i), ("load_refiner", c_i),
                ("refiner_stream", c_i), ("mlp_chunk_tokens", c_i),
            ]

        _CTYPE_CACHE["h3_dit_config"] = _FditH3DitConfig
    return _CTYPE_CACHE["h3_dit_config"]


def _fdit_h3_sample_params_type():
    """Mirror of `FditMinimaxH3SampleParams` (cuda/include/fdit_minimax_h3.h)."""
    if "h3_sample_params" not in _CTYPE_CACHE:
        class _FditH3SampleParams(_ctypes_mod.Structure):
            _fields_ = [
                ("num_steps", _ctypes_mod.c_int32), ("cfg_scale", _ctypes_mod.c_float),
                ("seed", _ctypes_mod.c_uint64), ("custom_sigmas", _ctypes_mod.c_void_p),
            ]

        _CTYPE_CACHE["h3_sample_params"] = _FditH3SampleParams
    return _CTYPE_CACHE["h3_sample_params"]


def _fdit_h3_vae_config_type():
    """Mirror of `FditMinimaxH3VaeConfig` (cuda/include/fdit_minimax_h3.h)."""
    if "h3_vae_config" not in _CTYPE_CACHE:
        c_i = _ctypes_mod.c_int32

        class _FditH3VaeConfig(_ctypes_mod.Structure):
            _fields_ = [
                ("residency_mode", c_i), ("hybrid_resident_blocks", c_i),
                ("tile_px", c_i), ("tile_overlap_min_px", c_i), ("tile_batch", c_i),
            ]

        _CTYPE_CACHE["h3_vae_config"] = _FditH3VaeConfig
    return _CTYPE_CACHE["h3_vae_config"]


def _fdit_zimage_config_type():
    """Mirror of `FditZImageConfig` (cuda/include/fdit_zimage.h): 24 bytes exactly."""
    if "zimage_config" not in _CTYPE_CACHE:
        c_f, c_i = _ctypes_mod.c_float, _ctypes_mod.c_int32

        class _FditZImageConfig(_ctypes_mod.Structure):
            _fields_ = [
                ("shift", c_f), ("steps", c_i), ("cfg_scale", c_f),
                ("attn_mode", c_i), ("vae_path", _ctypes_mod.c_char_p),
            ]

        _CTYPE_CACHE["zimage_config"] = _FditZImageConfig
    return _CTYPE_CACHE["zimage_config"]


def _fdit_depth_bokeh_config_type():
    """Mirror of `FditDepthBokehConfig` (cuda/include/fdit_depth.h): exactly 40 bytes.

    Field order must match the C header verbatim: 4x float CoC geometry, int32 blades,
    2x float specular boost, then 3x int32 flags (cats_eye / input_is_srgb /
    output_as_srgb). 7 floats + 3 int32 = 40 B with 4-byte alignment (no padding).
    """
    if "depth_bokeh_config" not in _CTYPE_CACHE:
        c_f, c_i = _ctypes_mod.c_float, _ctypes_mod.c_int32

        class _FditDepthBokehConfig(_ctypes_mod.Structure):
            _fields_ = [
                ("focus_depth", c_f), ("aperture_radius_px", c_f),
                ("near_scale", c_f), ("far_scale", c_f), ("blades", c_i),
                ("highlight_gain", c_f), ("highlight_thresh", c_f),
                ("cats_eye", c_i), ("input_is_srgb", c_i), ("output_as_srgb", c_i),
            ]

        _CTYPE_CACHE["depth_bokeh_config"] = _FditDepthBokehConfig
    return _CTYPE_CACHE["depth_bokeh_config"]


# ---------------------------------------------------------------------------
# Wave FD-W10c3: depth nodes (MoGe-2 metric depth + physical optical bokeh)
# ---------------------------------------------------------------------------

# Cache of loaded MoGe-2 handles keyed by expanded checkpoint path; values are
# `(lib_object, c_void_p handle)` so swaps can free the previous library's VRAM.
_MOGE2_HANDLE_CACHE: Dict[str, tuple] = {}


def _release_cached_moge2_handles(lib_obj=None) -> None:
    """Destroy cached MoGe-2 handles (optionally only those from one library); never raises."""
    for key in list(_MOGE2_HANDLE_CACHE):
        entry_lib, handle_p = _MOGE2_HANDLE_CACHE[key]
        if lib_obj is not None and entry_lib is not lib_obj:
            continue
        _MOGE2_HANDLE_CACHE.pop(key, None)
        try:
            destroy = getattr(entry_lib, "fdit_depth_moge2_destroy", None)
            if destroy is not None and handle_p.value:
                destroy(handle_p)
        except Exception:
            pass


import atexit as _atexit_mod
_atexit_mod.register(_release_cached_moge2_handles)

_DEPTH_STATUS_TEXT = {
    -1: "FDIT_DEPTH_ERR_ARG (NULL / out-of-range argument)",
    -2: "FDIT_DEPTH_ERR_CUDA (CUDA runtime failure)",
    -3: "FDIT_DEPTH_ERR_LOAD (safetensors open/parse/shape failure)",
    -4: "FDIT_DEPTH_ERR_OOM (host or device allocation failure)",
    -5: "FDIT_DEPTH_ERR_WS (bokeh workspace NULL or too small)",
}


def _depth_status_text(rc) -> str:
    return _DEPTH_STATUS_TEXT.get(int(rc), f"unknown fdit_depth status code {int(rc)}")


def _decode_gray_png(data: bytes):
    """Decode a grayscale PNG asset into a float32 [H, W] array in [0, 1]."""
    import io as _io
    import numpy as np
    from PIL import Image
    img = Image.open(_io.BytesIO(data))
    if img.mode != "L":
        img = img.convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


def _gray_to_image_tensor(gray):
    """[H, W] float32 -> [1, H, W, 3] IMAGE (torch tensor when torch is importable)."""
    import numpy as np
    rgb = np.ascontiguousarray(np.stack([gray, gray, gray], axis=-1))
    try:
        import torch
        return torch.from_numpy(rgb).unsqueeze(0)
    except Exception:
        return rgb[np.newaxis, ...]


def _gray_to_mask_tensor(gray):
    """[H, W] float32 -> [1, H, W] MASK (torch tensor when torch is importable)."""
    import numpy as np
    arr = np.ascontiguousarray(gray)[np.newaxis, ...]
    try:
        import torch
        return torch.from_numpy(arr)
    except Exception:
        return arr


def _depth_to_hw_array(depth):
    """Normalize a depth_image input ([B,H,W,C] / [B,H,W] / [H,W]; tensor or ndarray) to float32 [H, W]."""
    import numpy as np
    arr = depth.detach().cpu().float().numpy() if hasattr(depth, "detach") else np.asarray(depth)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] <= 4:
            arr = arr.mean(axis=-1)  # ambiguous [H, W, C]-style depth visualization
        else:
            raise ValueError(f"cannot interpret depth_image shape {tuple(arr.shape)}")
    if arr.ndim != 2:
        raise ValueError(f"depth_image must reduce to [H, W], got shape {tuple(arr.shape)}")
    return np.ascontiguousarray(arr)


def _moge2_handle_for(lib, ckpt_path):
    """Cached `fdit_depth_moge2_create` handle keyed by checkpoint path (descriptive errors)."""
    create = getattr(lib, "fdit_depth_moge2_create", None)
    if create is None:
        raise RuntimeError(
            "libferrite_dit does not expose fdit_depth_moge2_create; rebuild the CUDA library "
            "with the Wave FD-W10c depth exports or use remote_server for MoGe-2 depth.")
    ckpt_path = os.path.expanduser(str(ckpt_path or ""))
    if not ckpt_path.strip():
        raise ValueError(
            "FerriteDepthMoGe2 local mode needs a MoGe-2 checkpoint path "
            "(moge2_vits_fp16.safetensors): pass moge2_path or use remote_server.")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"MoGe-2 checkpoint not found at {ckpt_path} (expected moge2_vits_fp16.safetensors)")
    cached = _MOGE2_HANDLE_CACHE.get(ckpt_path)
    if cached is not None and cached[0] is lib:
        return cached[1]
    # Checkpoint / library switch (or stale entry from another .so): free the prior
    # MoGe-2 VRAM first instead of leaking it (fdit_depth.h: single-thread use).
    _release_cached_moge2_handles(lib)
    handle_p = _ctypes_mod.c_void_p()
    create.argtypes = [_ctypes_mod.c_char_p, _ctypes_mod.POINTER(_ctypes_mod.c_void_p)]
    create.restype = _ctypes_mod.c_int32
    rc = create(os.fsencode(ckpt_path), _ctypes_mod.byref(handle_p))
    if rc != 0 or not handle_p.value:
        raise RuntimeError(
            f"fdit_depth_moge2_create failed for {ckpt_path}: {_depth_status_text(rc)} (rc={rc})")
    _MOGE2_HANDLE_CACHE[ckpt_path] = (lib, handle_p)
    return handle_p


class FerriteDepthMoGe2:
    """MoGe-2 metric depth + L2 normals + validity mask: remote /v1/depth/estimate or local CUDA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "moge2_path": ("STRING", {"default": ""}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("depth_image", "normal_image", "mask")
    FUNCTION = "estimate"
    CATEGORY = "Ferrite-DiT/Depth"

    def estimate(self, image, moge2_path: str = "", remote_server=None):
        if remote_server is not None:
            return self._remote_estimate(remote_server, image)
        return self._local_estimate(image, moge2_path)

    def _remote_estimate(self, client, image):
        png = image_tensor_to_png_bytes(image)
        asset = client.upload_asset(png, content_type="image/png")
        payload = {
            "kind": "depth_estimate",
            "tag": "moge2",
            "image_sha256": str(asset.get("sha256") or ""),
            "input_is_srgb": True,
        }
        # Direct POST (not a job): the depth endpoints answer synchronously with JSON.
        result = client._json("POST", "/v1/depth/estimate", payload)
        rec = result if isinstance(result, dict) else {}
        inner = rec.get("result") if isinstance(rec.get("result"), dict) else {}

        def _pick(*keys):
            for src in (rec, inner):
                for k in keys:
                    v = src.get(k)
                    if v:
                        return str(v)
            return ""

        depth_sha = _pick("depth_asset_sha256", "depth_sha256")
        normal_sha = _pick("normal_asset_sha256", "normal_sha256")
        mask_sha = _pick("mask_asset_sha256", "mask_sha256")
        if not (depth_sha and normal_sha and mask_sha):
            raise FerriteRemoteError(f"/v1/depth/estimate returned no result assets: {result}")
        depth_img = _gray_to_image_tensor(_decode_gray_png(client.download_asset(depth_sha)))
        normal_img = png_bytes_to_image_tensor(client.download_asset(normal_sha))
        mask = _gray_to_mask_tensor(_decode_gray_png(client.download_asset(mask_sha)))
        return (depth_img, normal_img, mask)

    def _local_estimate(self, image, moge2_path: str):
        lib = _local_lib()
        for sym in ("fdit_depth_moge2_create", "fdit_depth_moge2_infer_rgb_f32"):
            if getattr(lib, sym, None) is None:
                raise RuntimeError(
                    f"libferrite_dit does not expose {sym}; rebuild the CUDA library with the "
                    "Wave FD-W10c depth exports or use remote_server for MoGe-2 depth.")
        handle = _moge2_handle_for(lib, moge2_path)
        torch = _torch()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "FerriteDepthMoGe2 local mode requires CUDA (MoGe-2 kernels); use remote_server instead.")
        stream_ptr = torch.cuda.current_stream().cuda_stream  # honor non-default streams
        import numpy as np
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == 4:
            arr = arr[0]
        rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32))
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        d_rgb = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32).contiguous()
        d_depth = torch.empty((h, w), device="cuda", dtype=torch.float32)
        d_normal = torch.empty((h, w, 3), device="cuda", dtype=torch.float32)
        d_mask = torch.empty((h, w), device="cuda", dtype=torch.float32)
        infer = lib.fdit_depth_moge2_infer_rgb_f32
        infer.argtypes = [
            _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.c_int32,
            _c_void_p(), _c_void_p(), _c_void_p(), _c_void_p()]
        infer.restype = _ctypes_mod.c_int32
        rc = infer(handle, d_rgb.data_ptr(), w, h, 1,
                   d_depth.data_ptr(), d_normal.data_ptr(), d_mask.data_ptr(), stream_ptr)
        if rc != 0:
            raise RuntimeError(
                f"fdit_depth_moge2_infer_rgb_f32 failed ({_depth_status_text(rc)}, rc={rc})")
        depth_np = d_depth.cpu().numpy()
        normal_np = d_normal.cpu().numpy()
        mask_np = d_mask.cpu().numpy()
        return (_gray_to_image_tensor(depth_np),
                torch.from_numpy(np.ascontiguousarray(normal_np)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(mask_np)).unsqueeze(0))


class FerriteDepthBokeh:
    """Physical linear-light optical depth bokeh: remote /v1/depth/bokeh or local CUDA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "depth_image": ("IMAGE", {}),
                "moge2_path": ("STRING", {"default": ""}),
                "focus_depth": ("FLOAT", {"default": 2.0, "min": 0.05, "max": 1000.0, "step": 0.05}),
                "aperture_radius_px": ("INT", {"default": 18, "min": 0, "max": 128, "step": 1}),
                "near_scale": ("FLOAT", {"default": 18.0, "min": 0.0, "max": 256.0, "step": 0.5}),
                "far_scale": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 256.0, "step": 0.5}),
                "blades": ("INT", {"default": 6, "min": 0, "max": 32, "step": 1}),
                "highlight_gain": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 16.0, "step": 0.05}),
                "highlight_thresh": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 16.0, "step": 0.05}),
                "cats_eye": ("BOOLEAN", {"default": True}),
                "remote_server": ("FERRITE_SERVER",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "focus_mask")
    FUNCTION = "apply"
    CATEGORY = "Ferrite-DiT/PostFX"

    def apply(self, image, depth_image=None, moge2_path: str = "", focus_depth: float = 2.0,
              aperture_radius_px: int = 18, near_scale: float = 18.0, far_scale: float = 24.0,
              blades: int = 6, highlight_gain: float = 1.5, highlight_thresh: float = 0.8,
              cats_eye: bool = True, remote_server=None):
        cfg_vals = {
            "focus_depth": float(focus_depth),
            "aperture_radius_px": float(aperture_radius_px),
            "near_scale": float(near_scale),
            "far_scale": float(far_scale),
            "blades": int(blades),
            "highlight_gain": float(highlight_gain),
            "highlight_thresh": float(highlight_thresh),
            "cats_eye": 1 if cats_eye else 0,
        }
        if remote_server is not None:
            return self._remote_apply(remote_server, image, depth_image, moge2_path, cfg_vals)
        return self._local_apply(image, depth_image, moge2_path, cfg_vals)

    def _remote_apply(self, client, image, depth_image, moge2_path: str, cfg_vals: dict):
        import numpy as np
        png = image_tensor_to_png_bytes(image)
        img_asset = client.upload_asset(png, content_type="image/png")
        payload = {
            "kind": "depth_bokeh",
            "tag": "bokeh",
            "image_sha256": str(img_asset.get("sha256") or ""),
            "config": {**cfg_vals, "input_is_srgb": True, "output_as_srgb": True},
        }
        if depth_image is not None:
            # Lossless metric depth on the wire: raw little-endian float32 [H, W].
            depth_hw = _depth_to_hw_array(depth_image)
            depth_asset = client.upload_asset(
                np.ascontiguousarray(depth_hw, dtype=np.float32).tobytes(),
                content_type="application/octet-stream")
            payload["depth_sha256"] = str(depth_asset.get("sha256") or "")
            payload["depth_width"] = int(depth_hw.shape[1])
            payload["depth_height"] = int(depth_hw.shape[0])
        elif str(moge2_path or "").strip():
            # Chain: remote MoGe-2 estimate first, then bokeh over the returned depth.
            depth_img_t = FerriteDepthMoGe2()._remote_estimate(client, image)[0]
            depth_hw = _depth_to_hw_array(depth_img_t)
            depth_asset = client.upload_asset(
                np.ascontiguousarray(depth_hw, dtype=np.float32).tobytes(),
                content_type="application/octet-stream")
            payload["depth_sha256"] = str(depth_asset.get("sha256") or "")
            payload["depth_width"] = int(depth_hw.shape[1])
            payload["depth_height"] = int(depth_hw.shape[0])
        else:
            raise ValueError(
                "FerriteDepthBokeh needs a depth source: pass depth_image (or connect one), "
                "or moge2_path to run MoGe-2 first.")
        result = client._json("POST", "/v1/depth/bokeh", payload)
        rec = result if isinstance(result, dict) else {}
        inner = rec.get("result") if isinstance(rec.get("result"), dict) else {}
        img_sha, mask_sha = "", ""
        for src in (rec, inner):
            img_sha = img_sha or str(src.get("image_asset_sha256") or src.get("asset_sha256") or "")
            mask_sha = mask_sha or str(src.get("focus_mask_asset_sha256") or src.get("mask_asset_sha256") or "")
        if not img_sha:
            raise FerriteRemoteError(f"/v1/depth/bokeh returned no result image asset: {result}")
        out_img = png_bytes_to_image_tensor(client.download_asset(img_sha))
        if mask_sha:
            out_mask = _gray_to_mask_tensor(_decode_gray_png(client.download_asset(mask_sha)))
        else:
            arr = out_img.detach().cpu().numpy() if hasattr(out_img, "detach") else np.asarray(out_img)
            if arr.ndim == 4:
                ones = np.ones((int(arr.shape[1]), int(arr.shape[2])), dtype=np.float32)
            else:
                ones = np.ones(tuple(arr.shape), dtype=np.float32)
            out_mask = _gray_to_mask_tensor(ones)
        return (out_img, out_mask)

    def _local_apply(self, image, depth_image, moge2_path: str, cfg_vals: dict):
        # Resolve the depth source before touching the library so offline misuse fails fast.
        depth_hw = None
        if depth_image is not None:
            depth_hw = _depth_to_hw_array(depth_image)
        elif not str(moge2_path or "").strip():
            raise ValueError(
                "FerriteDepthBokeh needs a depth source: pass depth_image (or connect one), "
                "or moge2_path to run MoGe-2 first.")
        lib = _local_lib()
        ws_fn = getattr(lib, "fdit_depth_bokeh_ws_bytes", None)
        apply_fn = getattr(lib, "fdit_depth_bokeh_apply_f32", None)
        if ws_fn is None or apply_fn is None:
            missing = "fdit_depth_bokeh_ws_bytes" if ws_fn is None else "fdit_depth_bokeh_apply_f32"
            raise RuntimeError(
                f"libferrite_dit does not expose {missing}; rebuild the CUDA library with the "
                "Wave FD-W10c depth exports or use remote_server for optical bokeh.")
        torch = _torch()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "FerriteDepthBokeh local mode requires CUDA; use remote_server instead.")
        stream_ptr = torch.cuda.current_stream().cuda_stream  # honor non-default streams
        import numpy as np
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == 4:
            arr = arr[0]
        rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32))
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if depth_hw is None:
            depth_t = FerriteDepthMoGe2()._local_estimate(image, moge2_path)[0]
            depth_hw = _depth_to_hw_array(depth_t)
        if int(depth_hw.shape[0]) != h or int(depth_hw.shape[1]) != w:
            raise ValueError(
                f"FerriteDepthBokeh depth/image size mismatch: image {w}x{h} vs depth "
                f"{int(depth_hw.shape[1])}x{int(depth_hw.shape[0])}")

        CfgT = _fdit_depth_bokeh_config_type()
        cfg = CfgT()
        cfg.focus_depth = cfg_vals["focus_depth"]
        cfg.aperture_radius_px = cfg_vals["aperture_radius_px"]
        cfg.near_scale = cfg_vals["near_scale"]
        cfg.far_scale = cfg_vals["far_scale"]
        cfg.blades = cfg_vals["blades"]
        cfg.highlight_gain = cfg_vals["highlight_gain"]
        cfg.highlight_thresh = cfg_vals["highlight_thresh"]
        cfg.cats_eye = cfg_vals["cats_eye"]
        cfg.input_is_srgb = 1   # ComfyUI IMAGE tensors arrive sRGB-encoded -> decode to linear light.
        cfg.output_as_srgb = 1  # Re-encode the linear-light output back to sRGB for display.

        d_rgb = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32).contiguous()
        d_depth = torch.from_numpy(np.ascontiguousarray(depth_hw)).to(
            device="cuda", dtype=torch.float32).contiguous()
        d_out = torch.empty((h, w, 3), device="cuda", dtype=torch.float32)
        d_mask = torch.empty((h, w), device="cuda", dtype=torch.float32)

        ws_fn.argtypes = [_ctypes_mod.c_int32, _ctypes_mod.c_int32]
        ws_fn.restype = _ctypes_mod.c_size_t
        ws_nbytes = int(ws_fn(w, h))
        if ws_nbytes <= 0:
            raise RuntimeError(
                f"fdit_depth_bokeh_ws_bytes returned non-positive workspace ({ws_nbytes})")
        d_ws = torch.empty((ws_nbytes,), device="cuda", dtype=torch.uint8)

        apply_fn.argtypes = [
            _c_void_p(), _c_void_p(), _c_void_p(), _c_void_p(),
            _ctypes_mod.c_int32, _ctypes_mod.c_int32,
            _ctypes_mod.POINTER(CfgT), _c_void_p(), _ctypes_mod.c_size_t, _c_void_p()]
        apply_fn.restype = _ctypes_mod.c_int32
        rc = apply_fn(d_rgb.data_ptr(), d_depth.data_ptr(), d_out.data_ptr(), d_mask.data_ptr(),
                      w, h, _ctypes_mod.byref(cfg), d_ws.data_ptr(), ws_nbytes, stream_ptr)
        if rc != 0:
            raise RuntimeError(
                f"fdit_depth_bokeh_apply_f32 failed ({_depth_status_text(rc)}, rc={rc})")
        out_np = d_out.cpu().numpy()
        mask_np = d_mask.cpu().numpy()
        return (torch.from_numpy(np.ascontiguousarray(out_np)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(mask_np)).unsqueeze(0))


# ---------------------------------------------------------------------------
# Wave FD-W11c: BEN3 matting node (PramaLLC/BEN3 DINOv3 multi-hypothesis cutout)
# ---------------------------------------------------------------------------

_BEN3_STATUS_TEXT = {
    -1: "FDIT_BEN3_ERR_ARG (NULL / out-of-range argument)",
    -2: "FDIT_BEN3_ERR_CUDA (CUDA runtime / cuBLASLt failure)",
    -3: "FDIT_BEN3_ERR_LOAD (safetensors open/parse/shape failure)",
    -4: "FDIT_BEN3_ERR_OOM (host or device allocation failure)",
}


def _ben3_status_text(rc) -> str:
    return _BEN3_STATUS_TEXT.get(int(rc), f"unknown fdit_ben3 status code {int(rc)}")


class FerriteMattingBEN3:
    """BEN3 (PramaLLC/BEN3) DINOv3 multi-hypothesis matting cutout: local CUDA only.

    Loads ben3_base.safetensors through the ``fdit_ben3`` C ABI exports from
    cuda/include/fdit_ben3.h: one-shot straight-alpha RGBA8 cutout
    (``fdit_ben3_cutout_rgba8_f32``, optional Color Guided Filter refine via
    ``refine_guided`` + Germer 2020 multi-level foreground estimation via
    ``estimate_fg_ml``) plus DPT classifier-head best-hypothesis selection and the
    caller-resolution alpha matte (``fdit_ben3_infer_alpha_f32``). The handle is
    created per call and ALWAYS destroyed in ``finally`` (zero VRAM leak); inference
    honors the current ComfyUI CUDA stream via ``torch.cuda.current_stream()``.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": ""}),
                "refine_guided": ("BOOLEAN", {"default": True}),
                "estimate_fg_ml": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT")
    RETURN_NAMES = ("rgba_fg", "alpha", "best_hypothesis")
    FUNCTION = "cutout"
    CATEGORY = "Ferrite-DiT/PostFX"

    def cutout(self, image, model_path: str = "", refine_guided: bool = True,
               estimate_fg_ml: bool = True):
        # Path validation FIRST: an empty/missing checkpoint must fail BEFORE any
        # library load, CUDA availability probe or device allocation happens.
        ckpt_path = os.path.expanduser(str(model_path or ""))
        if not ckpt_path.strip():
            raise ValueError(
                "FerriteMattingBEN3 needs a BEN3 checkpoint path "
                "(ben3_base.safetensors): pass model_path.")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"BEN3 checkpoint not found at {ckpt_path} (expected ben3_base.safetensors)")

        lib = _local_lib()
        for sym in ("fdit_ben3_create", "fdit_ben3_destroy",
                    "fdit_ben3_infer_alpha_f32", "fdit_ben3_cutout_rgba8_f32"):
            if getattr(lib, sym, None) is None:
                raise RuntimeError(
                    f"libferrite_dit does not expose {sym}; rebuild the CUDA library with the "
                    "Wave FD-W11c BEN3 exports.")
        torch = _torch()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "FerriteMattingBEN3 requires CUDA (BEN3 kernels); no remote fallback exists.")
        stream_ptr = torch.cuda.current_stream().cuda_stream  # honor non-default streams

        import numpy as np
        arr = image.detach().cpu().float().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == 4:
            arr = arr[0]
        rgb = np.ascontiguousarray(np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32))
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        d_rgb = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32).contiguous()

        create = lib.fdit_ben3_create
        create.argtypes = [_ctypes_mod.c_char_p, _ctypes_mod.POINTER(_ctypes_mod.c_void_p)]
        create.restype = _ctypes_mod.c_int32
        handle_p = _ctypes_mod.c_void_p()
        rc = create(os.fsencode(ckpt_path), _byref(handle_p))
        if rc != 0 or not handle_p.value:
            raise RuntimeError(
                f"fdit_ben3_create failed for {ckpt_path}: {_ben3_status_text(rc)} (rc={rc})")

        try:
            # One-shot straight-alpha RGBA8 cutout (PNG-8 ready uint8 buffer).
            d_rgba = torch.empty((h, w, 4), device="cuda", dtype=torch.uint8)
            cutout_fn = lib.fdit_ben3_cutout_rgba8_f32
            cutout_fn.argtypes = [
                _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _ctypes_mod.c_int32, _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _c_void_p(), _c_void_p()]
            cutout_fn.restype = _ctypes_mod.c_int32
            rc = cutout_fn(handle_p, d_rgb.data_ptr(), w, h, 1,  # ComfyUI IMAGE arrives sRGB-encoded
                           1 if refine_guided else 0, 1 if estimate_fg_ml else 0,
                           d_rgba.data_ptr(), stream_ptr)
            if rc != 0:
                raise RuntimeError(
                    f"fdit_ben3_cutout_rgba8_f32 failed ({_ben3_status_text(rc)}, rc={rc})")

            # Caller-resolution alpha matte + DPT classifier-head best hypothesis.
            d_alpha = torch.empty((h, w), device="cuda", dtype=torch.float32)
            best_hyp = _ctypes_mod.c_int32(-1)
            infer_fn = lib.fdit_ben3_infer_alpha_f32
            infer_fn.argtypes = [
                _c_void_p(), _c_void_p(), _ctypes_mod.c_int32, _ctypes_mod.c_int32,
                _ctypes_mod.c_int32, _c_void_p(), _ctypes_mod.POINTER(_ctypes_mod.c_int32),
                _c_void_p()]
            infer_fn.restype = _ctypes_mod.c_int32
            rc = infer_fn(handle_p, d_rgb.data_ptr(), w, h, 1,
                          d_alpha.data_ptr(), _byref(best_hyp), stream_ptr)
            if rc != 0:
                raise RuntimeError(
                    f"fdit_ben3_infer_alpha_f32 failed ({_ben3_status_text(rc)}, rc={rc})")

            rgba_np = d_rgba.cpu().numpy()
            alpha_np = d_alpha.cpu().numpy()
            rgba_img = torch.from_numpy(
                np.ascontiguousarray(rgba_np.astype(np.float32) / 255.0)).unsqueeze(0)
            mask_t = torch.from_numpy(np.ascontiguousarray(alpha_np)[np.newaxis, ...])
            return (rgba_img, mask_t, int(best_hyp.value))
        finally:
            # Clean destructor on EVERY exit path (success OR failure): 0 B VRAM leak.
            destroy_fn = getattr(lib, "fdit_ben3_destroy", None)
            if destroy_fn is not None and handle_p.value:
                try:
                    destroy_fn.argtypes = [_c_void_p()]
                    destroy_fn.restype = None
                    destroy_fn(handle_p)
                except Exception:
                    pass


NODE_CLASS_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": FerriteDiTLoraFoldConvRot,
    "FerriteDiTVAEDecodeHannTiled": FerriteDiTVAEDecodeHannTiled,
    "FerriteDiTVAEDecodeCpp": FerriteDiTVAEDecodeCpp,
    "FerriteDiTFlux3SampleStandalone": FerriteDiTFlux3SampleStandalone,
    "FerriteRemoteServerConfig": FerriteRemoteServerConfig,
    "FerriteLoadModel": FerriteLoadModel,
    "FerriteQwen3TextEncode": FerriteQwen3TextEncode,
    "FerriteRefKVAttach": FerriteRefKVAttach,
    "FerriteGenerate": FerriteGenerate,
    "FerriteEditE1v2c": FerriteEditE1v2c,
    "FerriteDarkroomFX": FerriteDarkroomFX,
    "FerriteSeedVR2Upscale": FerriteSeedVR2Upscale,
    "FerriteAlphaAnything": FerriteAlphaAnything,
    "FerriteMiniMaxH3Generate": FerriteMiniMaxH3Generate,
    "FerriteZImageGenerate": FerriteZImageGenerate,
    "FerriteDepthMoGe2": FerriteDepthMoGe2,
    "FerriteDepthBokeh": FerriteDepthBokeh,
    "FerriteMattingBEN3": FerriteMattingBEN3,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FerriteDiTLoraFoldConvRot": "Ferrite-DiT: Hadamard ConvRot LoRA Fold",
    "FerriteDiTVAEDecodeHannTiled": "Ferrite-DiT: GroupNorm-Synced Hann Tiled VAE Decode",
    "FerriteDiTVAEDecodeCpp": "Ferrite-DiT: C++ Zero-cuDNN Hann Tiled VAE Decode",
    "FerriteDiTFlux3SampleStandalone": "Ferrite-DiT: Standalone C++/CUDA FLUX.2/3 Sampler",
    "FerriteRemoteServerConfig": "Ferrite-DiT: Remote Server Config",
    "FerriteLoadModel": "Ferrite-DiT: Load Model (Remote / Local)",
    "FerriteQwen3TextEncode": "Ferrite-DiT: Qwen3 Text Encode",
    "FerriteRefKVAttach": "Ferrite-DiT: Ref-KV Attach",
    "FerriteGenerate": "Ferrite-DiT: Generate (T2I / Ref-KV / NAG / DyPE)",
    "FerriteEditE1v2c": "Ferrite-DiT: E1-v2c Edit (Inpaint / Outpaint / Remove)",
    "FerriteDarkroomFX": "Ferrite-DiT: Darkroom Post-FX",
    "FerriteSeedVR2Upscale": "Ferrite-DiT: SeedVR2 Upscale (4K-8K)",
    "FerriteAlphaAnything": "Ferrite-DiT: Alpha Anything Matting",
    "FerriteMiniMaxH3Generate": "Ferrite-DiT: MiniMax H3 Generate (4MP)",
    "FerriteZImageGenerate": "Ferrite-DiT: Z-Image Turbo / Base / Edit Generate",
    "FerriteDepthMoGe2": "Ferrite-DiT: MoGe-2 Metric Depth (Normal + Mask)",
    "FerriteDepthBokeh": "Ferrite-DiT: Optical Depth Bokeh",
    "FerriteMattingBEN3": "Ferrite-DiT: BEN3 Matting Cutout (RGBA + Alpha + Hypothesis)",
}
