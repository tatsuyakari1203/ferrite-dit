"""Pure-Python remote HTTP/SSE client for `ferrite-server` (Wave 5A).

Zero extra pip dependencies: only Python stdlib (`urllib.request`, `http.client`,
`json`, `io`, `time`, `typing`) plus optional lazy-imported `PIL` / `numpy` / `torch`
for the image tensor <-> PNG helpers. Works in ANY Windows or Linux ComfyUI Python
environment and in headless pytest (no ComfyUI, no CUDA required).

Wire protocol (locked):
  GET  /v1/health                 -> {"status": "ok", ...}
  GET  /v1/capabilities           -> dict
  GET  /v1/models                 -> list[dict]
  POST /v1/models/load            -> dict
  POST /v1/models/unload          -> dict
  POST /v1/assets   (raw binary)  -> {"sha256", "bytes", "content_type", "url"}
  GET  /v1/assets/{sha256}        -> raw bytes
  POST /v1/jobs                   -> 202 {"id", "status", ...}  (JobRecord)
  GET  /v1/jobs/{id}              -> JobRecord
  POST /v1/jobs/{id}/cancel       -> JobRecord
  GET  /v1/jobs/{id}/events       -> SSE (text/event-stream) progress + terminal events
  POST /v1/darkroom/render        -> binary image bytes
All requests carry `Authorization: Bearer <api_key>` when the key is non-empty.
"""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

__all__ = [
    "FerriteRemoteError",
    "FerriteRemoteClient",
    "image_tensor_to_png_bytes",
    "png_bytes_to_image_tensor",
    "mask_tensor_to_png_bytes",
]


class FerriteRemoteError(RuntimeError):
    """Descriptive error for remote-server failures (HTTP 4xx/5xx, failed/cancelled jobs)."""

    def __init__(self, message: str, status_code: Optional[int] = None, payload: Optional[dict] = None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload or {}


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

class FerriteRemoteClient:
    """Thin stdlib client for the ferrite-server `/v1/*` protocol."""

    def __init__(self, server_url: str, api_key: str = "", timeout_s: float = 300.0):
        url = (server_url or "").strip()
        if not url:
            raise FerriteRemoteError("server_url must not be empty")
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https"):
            raise FerriteRemoteError(
                f"server_url must start with http:// or https:// (got {server_url!r})")
        if not parsed.netloc:
            raise FerriteRemoteError(f"server_url has no host component: {server_url!r}")
        # Strip trailing slashes so path joins are always clean.
        self.server_url = url.rstrip("/")
        self.api_key = api_key or ""
        self.timeout_s = float(timeout_s)

    # -- low level ----------------------------------------------------------

    def _headers(self, extra: Optional[dict] = None) -> dict:
        h = {"Accept": "application/json", "User-Agent": "ferrite-comfy-node/5A"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def _request(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        headers: Optional[dict] = None,
        accept: str = "application/json",
    ):
        """Perform one request; returns (status, headers, raw_bytes). Raises on 4xx/5xx."""
        url = self.server_url + path
        hdrs = self._headers(headers)
        hdrs["Accept"] = accept
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, method=method.upper(), headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as e:
            raw = b""
            try:
                raw = e.read()
            except Exception:
                pass
            finally:
                e.close()  # never leak the error response socket
            payload = {}
            if raw:
                try:
                    payload = json.loads(raw.decode("utf-8", "replace"))
                except Exception:
                    payload = {"error": raw.decode("utf-8", "replace")[:512]}
            msg = payload.get("error") or payload.get("message") or raw.decode("utf-8", "replace")[:256] or method + " " + path
            raise FerriteRemoteError(f"ferrite-server {method} {path} -> HTTP {e.code}: {msg}",
                                     status_code=e.code, payload=payload) from None
        except urllib.error.URLError as e:
            raise FerriteRemoteError(f"ferrite-server unreachable at {url}: {e.reason}") from None

    def _json(self, method: str, path: str, payload: Optional[dict] = None, accept: str = "application/json"):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        _status, _headers, raw = self._request(method, path, body=body, accept=accept)
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except Exception as e:  # pragma: no cover - defensive
            raise FerriteRemoteError(f"invalid JSON from {method} {path}: {e}") from None

    # -- simple endpoints ----------------------------------------------------

    def health(self) -> dict:
        return self._json("GET", "/v1/health")

    def capabilities(self) -> dict:
        return self._json("GET", "/v1/capabilities")

    def list_models(self) -> list:
        out = self._json("GET", "/v1/models")
        if isinstance(out, list):
            return out
        if isinstance(out, dict) and isinstance(out.get("models"), list):
            return out["models"]
        return []

    def load_model(self, payload: dict) -> dict:
        return self._json("POST", "/v1/models/load", payload)

    def unload_models(self) -> dict:
        return self._json("POST", "/v1/models/unload", {})

    def upload_asset(self, data: bytes, content_type: str = "image/png") -> dict:
        _s, _h, raw = self._request(
            "POST", "/v1/assets", body=data,
            headers={"Content-Type": content_type}, accept="application/json")
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except Exception as e:
            raise FerriteRemoteError(f"invalid asset-upload response: {e}") from None

    def download_asset(self, sha256: str) -> bytes:
        _s, _h, raw = self._request("GET", f"/v1/assets/{urllib.parse.quote(sha256)}", accept="*/*")
        return raw

    def submit_job(self, payload: dict) -> dict:
        return self._json("POST", "/v1/jobs", payload)

    def get_job(self, job_id: str) -> dict:
        return self._json("GET", f"/v1/jobs/{urllib.parse.quote(job_id)}")

    def cancel_job(self, job_id: str) -> dict:
        return self._json("POST", f"/v1/jobs/{urllib.parse.quote(job_id)}/cancel", {})

    def render_darkroom(self, shot_id: str, darkroom_req: dict, fmt: str = "png") -> bytes:
        payload = {"shot_id": shot_id, "request": darkroom_req, "format": fmt}
        _s, _h, raw = self._request(
            "POST", "/v1/darkroom/render", body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, accept="*/*")
        return raw

    # -- SSE job streaming ----------------------------------------------------

    def stream_job_events(
        self,
        job_id: str,
        on_progress: Optional[Callable[[int, int, float, str], None]] = None,
        poll_fallback: bool = True,
    ) -> dict:
        """Consume SSE `GET /v1/jobs/{id}/events` until a terminal JobRecord.

        Invokes `on_progress(step, total_steps, sigma, stage)` on every `progress` event so
        ComfyUI `ProgressBar` updates live. Returns the final terminal JobRecord
        (status completed/failed/cancelled). Gracefully falls back to polling when the SSE
        stream disconnects early. Raises `FerriteRemoteError` on failed/cancelled jobs.
        """
        path = f"/v1/jobs/{urllib.parse.quote(job_id)}/events"
        req = urllib.request.Request(
            self.server_url + path, method="GET",
            headers=self._headers({"Accept": "text/event-stream"}))
        terminal: Optional[dict] = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                buf = b""
                while True:
                    # read1 returns as soon as ANY bytes arrive (read() would block on
                    # keep-alive connections until timeout/EOF), so SSE frames stream live.
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    buf += chunk
                    # Dispatch every complete frame (terminated by a blank line),
                    # keeping any trailing partial line/frame in the buffer so SSE
                    # fields split across TCP chunk boundaries parse cleanly.
                    while True:
                        boundary = _find_frame_boundary(buf)
                        if boundary is None:
                            break
                        end, sep_len = boundary
                        frame = buf[:end]
                        buf = buf[end + sep_len:]
                        rec = self._dispatch_sse_frame(frame, on_progress)
                        if rec is not None:
                            terminal = rec
                            break
                    if terminal is not None:
                        break
                # Flush any trailing frame that lacked its final blank line.
                if terminal is None and buf.strip():
                    rec = self._dispatch_sse_frame(buf, on_progress)
                    if rec is not None:
                        terminal = rec
        except urllib.error.HTTPError as e:
            # HTTPError is a URLError subclass: catch it FIRST so the socket closes
            # cleanly before deciding whether to fall back to polling.
            code = e.code
            try:
                e.close()
            finally:
                # Client/auth/not-found/validation errors are fatal even with polling:
                # retrying them would just hammer the same failure forever.
                if code in (400, 401, 403, 404, 422) or not poll_fallback:
                    raise FerriteRemoteError(
                        f"ferrite-server SSE stream for job {job_id} -> HTTP {code}",
                        status_code=code) from None
        except (urllib.error.URLError, OSError, FerriteRemoteError):
            if not poll_fallback:
                raise
            # SSE disconnected early: fall through to polling.
        if terminal is not None:
            return self._finalize_job_record(terminal)
        if not poll_fallback:
            raise FerriteRemoteError(f"SSE stream for job {job_id} ended without a terminal event")
        return self._poll_until_terminal(job_id)

    def _dispatch_sse_frame(self, frame: bytes, on_progress) -> Optional[dict]:
        """Parse one SSE frame (already stripped of trailing blank line). Returns terminal record or None."""
        event_name = ""
        data_lines = []
        for raw_line in frame.split(b"\n"):
            line = raw_line.decode("utf-8", "replace").rstrip("\r")
            if not line or line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "event":
                event_name = value.strip()
            elif field == "data":
                data_lines.append(value)
        if not data_lines:
            return None
        data_text = "\n".join(data_lines)
        try:
            data = json.loads(data_text)
        except Exception:
            data = {"raw": data_text}
        if not isinstance(data, dict):
            data = {"value": data}
        # Event name may arrive via the SSE `event:` field OR inside the JSON payload
        # (`event_type` / `event` keys), depending on the server emitter.
        ev = event_name or str(data.get("event_type") or data.get("event") or "")
        # Progress payloads may be flat or nested under a `progress` object.
        prog = data
        if isinstance(data.get("progress"), dict):
            prog = data["progress"]
        if ev == "progress":
            if on_progress is not None:
                try:
                    on_progress(
                        int(prog.get("step", 0)),
                        int(prog.get("total_steps", 0)),
                        float(prog.get("sigma", 0.0)),
                        str(prog.get("stage", "")),
                    )
                except Exception:
                    pass  # progress callback must never break the stream
            return None
        if ev in ("completed", "failed", "cancelled"):
            rec = dict(data)
            rec.setdefault("status", ev)
            rec.setdefault("id", data.get("id", ""))
            return rec
        # Unknown event types with a status field are treated as records too.
        if "status" in data and data["status"] in ("completed", "failed", "cancelled"):
            return data
        return None

    def _poll_until_terminal(self, job_id: str, max_wait_s: Optional[float] = None) -> dict:
        deadline = time.monotonic() + (max_wait_s if max_wait_s is not None else self.timeout_s)
        last: Optional[dict] = None
        while time.monotonic() < deadline:
            rec = self.get_job(job_id)
            last = rec
            status = str(rec.get("status", "")).lower()
            if status in ("completed", "failed", "cancelled"):
                return self._finalize_job_record(rec)
            time.sleep(0.25)
        raise FerriteRemoteError(f"job {job_id} did not reach a terminal state before timeout", payload=last or {})

    def _finalize_job_record(self, record: dict) -> dict:
        status = str(record.get("status", "")).lower()
        if status == "failed":
            raise FerriteRemoteError(
                f"job {record.get('id', '?')} failed: {record.get('error') or record.get('message') or 'unknown error'}",
                payload=record)
        if status == "cancelled":
            raise FerriteRemoteError(f"job {record.get('id', '?')} was cancelled", payload=record)
        return record


def _find_frame_boundary(buf: bytes):
    """Return `(frame_end_index, separator_length)` of the first blank-line separator
    (`\n\n` or `\r\n\r\n`) in buf, else None. The frame is `buf[:frame_end_index]`."""
    i = buf.find(b"\n\n")
    j = buf.find(b"\r\n\r\n")
    if i == -1 and j == -1:
        return None
    if i == -1 or (j != -1 and j < i):
        return (j, 4)
    return (i, 2)


# ---------------------------------------------------------------------------
# Image tensor <-> PNG helpers (lazy PIL / numpy / torch imports)
# ---------------------------------------------------------------------------

def _to_numpy_f32(arr) -> "object":
    """Normalize torch.Tensor / list / ndarray to a contiguous float32 numpy array."""
    np = _numpy()
    if hasattr(arr, "detach"):  # torch.Tensor
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr, dtype=np.float32)
    return np.ascontiguousarray(out)


def _numpy():
    import numpy as np  # lazy: unit tests may run without extra deps beyond numpy/PIL
    return np


def _pil_image():
    from PIL import Image  # lazy
    return Image


def image_tensor_to_png_bytes(tensor) -> bytes:
    """Encode an IMAGE tensor ([1,H,W,3] or [H,W,3], float [0,1] or uint8 RGB) to PNG bytes."""
    np = _numpy()
    Image = _pil_image()
    arr = _to_numpy_f32(tensor)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"image_tensor_to_png_bytes expects batch size 1, got {arr.shape[0]}")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected [H, W, 3] RGB image, got shape {arr.shape}")
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        if arr.max(initial=0.0) > 1.5:  # looks like 0..255 already
            u8 = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            u8 = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    bio = io.BytesIO()
    Image.fromarray(u8, "RGB").save(bio, format="PNG")
    return bio.getvalue()


def png_bytes_to_image_tensor(data: bytes):
    """Decode PNG bytes to an image tensor [1,H,W,3] float32 in [0,1].

    Returns a `torch.Tensor` when torch is importable, otherwise a numpy array with the
    identical shape/dtype semantics (headless pytest friendly).
    """
    np = _numpy()
    Image = _pil_image()
    img = Image.open(io.BytesIO(data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)[..., :3] / 255.0
    arr = np.ascontiguousarray(arr)
    try:
        import torch  # lazy: optional at runtime
        return torch.from_numpy(arr).unsqueeze(0)
    except Exception:
        return arr[np.newaxis, ...]


def mask_tensor_to_png_bytes(mask) -> bytes:
    """Encode a MASK tensor ([1,H,W] or [H,W], float [0,1] or uint8) to an 8-bit grayscale PNG."""
    np = _numpy()
    Image = _pil_image()
    arr = _to_numpy_f32(mask)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"mask_tensor_to_png_bytes expects batch size 1, got {arr.shape[0]}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected [H, W] mask, got shape {arr.shape}")
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        u8 = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8) if arr.max(initial=0.0) <= 1.5 \
            else np.clip(arr, 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    bio = io.BytesIO()
    Image.fromarray(u8, "L").save(bio, format="PNG")
    return bio.getvalue()
