"""Wave 5A ComfyUI node suite tests: CPU-only, no ComfyUI / GPU / torch required.

Spins up a real `http.server.ThreadingHTTPServer` mock implementing the exact locked
`/v1/*` wire protocol (Bearer auth, health, models/load, assets upload/download, jobs +
SSE multi-step progress, darkroom/render, depth estimate/bokeh) and exercises all
18 nodes end-to-end.

Run with: python3 -m pytest tests/test_comfy_nodes.py   (or python3 -m unittest)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Headless stub so legacy nodes' `INPUT_TYPES()` (which import folder_paths inside ComfyUI)
# remain inspectable outside ComfyUI without touching their verbatim class bodies.
if "folder_paths" not in sys.modules:
    import types as _types
    _fp_stub = _types.ModuleType("folder_paths")
    _fp_stub.get_filename_list = lambda kind: [f"{kind}_placeholder.safetensors"]
    _fp_stub.get_full_path_or_raise = lambda kind, name: os.path.join("/tmp", name)
    sys.modules["folder_paths"] = _fp_stub

import comfy_node  # noqa: E402
from comfy_node import nodes as fnodes  # noqa: E402
from comfy_node.client import (  # noqa: E402
    FerriteRemoteClient,
    FerriteRemoteError,
    image_tensor_to_png_bytes,
    mask_tensor_to_png_bytes,
    png_bytes_to_image_tensor,
)

API_KEY = "test-bearer-key"


# ---------------------------------------------------------------------------
# Mock ferrite-server (exact /v1/* protocol)
# ---------------------------------------------------------------------------

class _MockState:
    def __init__(self):
        self.api_key = API_KEY
        self.assets = {}          # sha256 -> bytes
        self.jobs = {}            # id -> record dict
        self.job_counter = 0
        self.upload_count = 0
        self.last_load_payload = None
        self.darkroom_calls = []
        self.depth_calls = []      # /v1/depth/estimate payloads
        self.bokeh_calls = []      # /v1/depth/bokeh payloads


def _job_field(payload: dict, *keys):
    """Read a field from the top level or nested `recipe` / `request` objects."""
    for src in (payload, payload.get("recipe") or {}, payload.get("request") or {}):
        if isinstance(src, dict):
            for k in keys:
                if src.get(k):
                    return src[k]
    return None


def _make_png(width: int, height: int, color=(120, 160, 220)) -> bytes:
    from PIL import Image
    img = Image.new("RGB", (width, height), color)
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()


def _make_gray_png(width: int, height: int, value: int = 128) -> bytes:
    from PIL import Image
    img = Image.new("L", (width, height), value)
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()


class _MockHandler(BaseHTTPRequestHandler):
    server_version = "MockFerriteServer/5A"

    @property
    def state(self) -> _MockState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, *args):  # silence test output
        pass

    def _auth_ok(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.state.api_key}"

    def _send(self, status: int, body: bytes, content_type: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj).encode("utf-8"))

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # -- GET routes ----------------------------------------------------------

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if not self._auth_ok():
            return self._send_json({"error": "unauthorized"}, 401)
        if path == "/v1/health":
            return self._send_json({"status": "ok", "version": "mock-5a"})
        if path == "/v1/capabilities":
            return self._send_json({"capabilities": ["t2i", "upscale", "darkroom"]})
        if path == "/v1/models":
            return self._send_json([{"id": "klein-4b"}, {"id": "flux3"}])
        if path.startswith("/v1/assets/"):
            sha = path[len("/v1/assets/"):]
            data = self.state.assets.get(sha)
            if data is None:
                return self._send_json({"error": f"asset {sha} not found"}, 404)
            return self._send(200, data, "image/png")
        if path.startswith("/v1/jobs/"):
            parts = path.rstrip("/").split("/")
            job_id = parts[3] if len(parts) > 3 else ""
            if len(parts) > 4 and parts[4] == "events":
                return self._sse_job_events(job_id)
            rec = self.state.jobs.get(job_id)
            if rec is None:
                return self._send_json({"error": "job not found"}, 404)
            return self._send_json(rec)
        return self._send_json({"error": f"unknown route {path}"}, 404)

    # -- POST routes ---------------------------------------------------------

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if not self._auth_ok():
            return self._send_json({"error": "unauthorized"}, 401)
        body = self._read_body()
        if path == "/v1/models/load":
            payload = json.loads(body or b"{}")
            self.state.last_load_payload = payload
            return self._send_json({"loaded": True, **payload})
        if path == "/v1/models/unload":
            return self._send_json({"unloaded": True})
        if path == "/v1/assets":
            sha = hashlib.sha256(body).hexdigest()
            self.state.assets[sha] = body
            self.state.upload_count += 1
            return self._send_json({
                "sha256": sha,
                "bytes": len(body),
                "content_type": self.headers.get("Content-Type", "application/octet-stream"),
                "url": f"/v1/assets/{sha}",
            })
        if path == "/v1/jobs":
            payload = json.loads(body or b"{}")
            self.state.job_counter += 1
            job_id = f"job-{self.state.job_counter}"
            rec = {"id": job_id, "status": "queued", "kind": payload.get("kind", ""),
                   "steps": int(_job_field(payload, "steps") or 4)}
            self.state.jobs[job_id] = rec
            rec["_payload"] = payload  # kept server-side only (stripped on read)
            return self._send_json(rec, 202)
        if path == "/v1/darkroom/render":
            payload = json.loads(body or b"{}")
            self.state.darkroom_calls.append(payload)
            png = _make_png(64, 48, (200, 120, 90))
            return self._send(200, png, "image/png")
        if path == "/v1/depth/estimate":
            payload = json.loads(body or b"{}")
            self.state.depth_calls.append(payload)
            if str(payload.get("image_sha256") or "") not in self.state.assets:
                return self._send_json({"error": "image asset not uploaded"}, 400)
            out = {}
            for key, data in (("depth_asset_sha256", _make_gray_png(64, 48, 96)),
                              ("normal_asset_sha256", _make_png(64, 48, (128, 128, 255))),
                              ("mask_asset_sha256", _make_gray_png(64, 48, 255))):
                sha = hashlib.sha256(data).hexdigest()
                self.state.assets[sha] = data
                out[key] = sha
            return self._send_json(out)
        if path == "/v1/depth/bokeh":
            payload = json.loads(body or b"{}")
            self.state.bokeh_calls.append(payload)
            if str(payload.get("image_sha256") or "") not in self.state.assets:
                return self._send_json({"error": "image asset not uploaded"}, 400)
            if str(payload.get("depth_sha256") or "") not in self.state.assets:
                return self._send_json({"error": "depth asset not uploaded"}, 400)
            img_data = _make_png(64, 48, (180, 140, 90))
            mask_data = _make_gray_png(64, 48, 200)
            img_sha = hashlib.sha256(img_data).hexdigest()
            mask_sha = hashlib.sha256(mask_data).hexdigest()
            self.state.assets[img_sha] = img_data
            self.state.assets[mask_sha] = mask_data
            return self._send_json({"image_asset_sha256": img_sha,
                                    "focus_mask_asset_sha256": mask_sha})
        # /v1/jobs/{id}/cancel
        if path.endswith("/cancel"):
            job_id = path.split("/")[-2]
            rec = self.state.jobs.get(job_id)
            if rec is None:
                return self._send_json({"error": "job not found"}, 404)
            rec["status"] = "cancelled"
            return self._send_json(rec)
        return self._send_json({"error": f"unknown route {path}"}, 404)

    # -- SSE ------------------------------------------------------------------

    def _sse_job_events(self, job_id: str):
        rec = self.state.jobs.get(job_id)
        if rec is None:
            return self._send_json({"error": "job not found"}, 404)
        payload = rec.get("_payload", {})
        steps = int(_job_field(payload, "steps") or 4)
        force = str(payload.get("force_status", "")).lower()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event: str, data: dict):
            frame = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()

        for i in range(1, steps + 1):
            emit("progress", {"step": i, "total_steps": steps,
                              "sigma": round(1.0 - i / steps, 4), "stage": "sampling"})
        if force == "failed":
            rec["status"] = "failed"
            emit("failed", {"id": job_id, "status": "failed", "error": "mock CUDA OOM"})
        elif force == "cancelled":
            rec["status"] = "cancelled"
            emit("cancelled", {"id": job_id, "status": "cancelled"})
        else:
            w = int(_job_field(payload, "width", "target_width") or 64) or 64
            h = int(_job_field(payload, "height", "target_height") or 64) or 64
            png = _make_png(w, h)
            sha = hashlib.sha256(png).hexdigest()
            self.state.assets[sha] = png
            rec.update({"status": "completed", "shot_id": f"shot-{job_id}", "asset_sha256": sha})
            emit("completed", {"id": job_id, "status": "completed",
                               "shot_id": rec["shot_id"], "asset_sha256": sha})

    def get_job_public(self, job_id: str):
        rec = dict(self.state.jobs.get(job_id, {}))
        rec.pop("_payload", None)
        return rec


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _MockHandler)
        self.state = _MockState()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _client() -> FerriteRemoteClient:
    host, port = _SERVER.server_address[:2]
    return FerriteRemoteClient(f"http://{host}:{port}", api_key=API_KEY, timeout_s=15.0)


class _RecordingBar:
    def __init__(self, total):
        self.total = total
        self.updates = 0

    def update(self, n=1):
        self.updates += int(n)


_SERVER: _MockServer = None  # set in module setUpClass


class ComfyNodeSuiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global _SERVER
        _SERVER = _MockServer()
        cls._thread = threading.Thread(target=_SERVER.serve_forever, daemon=True)
        cls._thread.start()

    @classmethod
    def tearDownClass(cls):
        _SERVER.shutdown()
        _SERVER.server_close()
        cls._thread.join(timeout=5)

    def setUp(self):
        _SERVER.state.assets.clear()
        _SERVER.state.jobs.clear()
        _SERVER.state.job_counter = 0
        _SERVER.state.upload_count = 0
        _SERVER.state.last_load_payload = None
        _SERVER.state.darkroom_calls.clear()
        _SERVER.state.depth_calls.clear()
        _SERVER.state.bokeh_calls.clear()

    # -- 1. Node registry ----------------------------------------------------

    def test_exactly_18_nodes_with_legacy_names_preserved(self):
        mappings = comfy_node.NODE_CLASS_MAPPINGS
        displays = comfy_node.NODE_DISPLAY_NAME_MAPPINGS
        self.assertEqual(len(mappings), 18)
        self.assertEqual(len(displays), 18)
        self.assertEqual(set(mappings), set(displays))
        legacy = ["FerriteDiTLoraFoldConvRot", "FerriteDiTVAEDecodeHannTiled",
                  "FerriteDiTVAEDecodeCpp", "FerriteDiTFlux3SampleStandalone"]
        for name in legacy:
            self.assertIn(name, mappings)
        new_nodes = ["FerriteRemoteServerConfig", "FerriteLoadModel", "FerriteQwen3TextEncode",
                     "FerriteRefKVAttach", "FerriteGenerate", "FerriteEditE1v2c",
                     "FerriteDarkroomFX", "FerriteSeedVR2Upscale", "FerriteAlphaAnything",
                     "FerriteMiniMaxH3Generate", "FerriteZImageGenerate",
                      "FerriteDepthMoGe2", "FerriteDepthBokeh", "FerriteMattingBEN3"]
        for name in new_nodes:
            self.assertIn(name, mappings)

    def test_every_node_has_valid_interface(self):
        for key, cls in comfy_node.NODE_CLASS_MAPPINGS.items():
            with self.subTest(node=key):
                inputs = cls.INPUT_TYPES()
                self.assertIsInstance(inputs, dict)
                self.assertIn("required", inputs)
                self.assertIsInstance(cls.RETURN_TYPES, tuple)
                self.assertTrue(callable(getattr(cls, cls.FUNCTION, None)) or
                              callable(getattr(cls(), cls.FUNCTION, None)))
                self.assertIsInstance(cls.CATEGORY, str)
                self.assertTrue(cls.CATEGORY.startswith("Ferrite-DiT"))
                self.assertIsInstance(comfy_node.NODE_DISPLAY_NAME_MAPPINGS[key], str)

    def test_display_names_are_human_readable(self):
        for key, name in comfy_node.NODE_DISPLAY_NAME_MAPPINGS.items():
            self.assertTrue(name.startswith("Ferrite-DiT"))
            self.assertGreater(len(name), len("Ferrite-DiT: "))

    # -- 2. Remote server config ----------------------------------------------

    def test_server_config_health_check(self):
        node = fnodes.FerriteRemoteServerConfig()
        host, port = _SERVER.server_address[:2]
        client, summary = node.configure(f"http://{host}:{port}", API_KEY, 15.0, True)
        self.assertIsInstance(client, FerriteRemoteClient)
        self.assertIn("connected", summary)
        self.assertEqual(client.health()["status"], "ok")

    def test_server_config_bearer_auth_401_rejection(self):
        host, port = _SERVER.server_address[:2]
        bad = FerriteRemoteClient(f"http://{host}:{port}", api_key="wrong-key")
        with self.assertRaises(FerriteRemoteError) as ctx:
            bad.health()
        self.assertEqual(ctx.exception.status_code, 401)

    def test_server_config_invalid_url_rejected(self):
        with self.assertRaises(FerriteRemoteError):
            FerriteRemoteClient("ftp://127.0.0.1:7865")
        with self.assertRaises(FerriteRemoteError):
            FerriteRemoteClient("")

    # -- 3. Load model / text encode / ref-KV ----------------------------------

    def test_load_model_remote_registers_paths(self):
        host, port = _SERVER.server_address[:2]
        cfg = fnodes.FerriteRemoteServerConfig()
        client, _ = cfg.configure(f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteLoadModel()
        (pipeline,) = node.load("flux3", "/m/dit.safetensors", "/m/vae.safetensors",
                                "/m/te.safetensors", "/m/tok", remote_server=client)
        self.assertEqual(pipeline["mode"], "remote")
        self.assertEqual(pipeline["model_id"], "flux3")
        self.assertEqual(_SERVER.state.last_load_payload["id"], "flux3")
        self.assertEqual(_SERVER.state.last_load_payload["path"], "/m/dit.safetensors")

    def test_zimage_generate_registration_and_input_types(self):
        self.assertIn("FerriteZImageGenerate", comfy_node.NODE_CLASS_MAPPINGS)
        self.assertIn("FerriteZImageGenerate", comfy_node.NODE_DISPLAY_NAME_MAPPINGS)
        node = fnodes.FerriteZImageGenerate()
        self.assertEqual(node.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(node.FUNCTION, "generate")
        req = fnodes.FerriteZImageGenerate.INPUT_TYPES()["required"]
        self.assertEqual(sorted(req), sorted([
            "zimage_path", "qwen3_te_path", "vae_path", "prompt", "negative_prompt",
            "width", "height", "steps", "cfg_scale", "shift", "seed", "variant"]))
        self.assertEqual(req["width"][1]["default"], 1024)
        self.assertEqual(req["width"][1]["step"], 16)
        self.assertEqual(req["width"][1]["min"], 256)
        self.assertEqual(req["width"][1]["max"], 4096)
        self.assertEqual(req["height"][1]["default"], 1024)
        self.assertEqual(req["steps"][1]["default"], 8)
        self.assertEqual(req["cfg_scale"][1]["default"], 1.0)
        self.assertEqual(req["shift"][1]["default"], 3.0)
        self.assertEqual(req["seed"][1]["default"], 42)
        self.assertEqual(req["variant"][0], ["turbo", "base", "edit"])
        self.assertEqual(req["negative_prompt"][1]["default"], "")

    def test_zimage_config_ctypes_struct_matches_c_header(self):
        import ctypes as cm
        ZCfg = fnodes._fdit_zimage_config_type()
        # FditZImageConfig: float shift, int32 steps, float cfg_scale, int32 attn_mode,
        # const char* vae_path -> exactly 24 bytes (4+4+4+4+8).
        self.assertEqual(cm.sizeof(ZCfg), 24)
        names = [f[0] for f in ZCfg._fields_]
        self.assertEqual(names, ["shift", "steps", "cfg_scale", "attn_mode", "vae_path"])
        types = [f[1] for f in ZCfg._fields_]
        self.assertEqual(types, [cm.c_float, cm.c_int32, cm.c_float, cm.c_int32, cm.c_char_p])

    def test_zimage_generate_rejects_non_16px_dims(self):
        node = fnodes.FerriteZImageGenerate()
        with self.assertRaises(ValueError):
            node.generate("z.safetensors", "te.safetensors", "vae.safetensors",
                          "a cat", "", 1023, 1024, 8, 1.0, 3.0, 42, "turbo")
        with self.assertRaises(ValueError):
            node.generate("z.safetensors", "te.safetensors", "vae.safetensors",
                          "a cat", "", 1024, 1025, 8, 1.0, 3.0, 42, "turbo")

    def test_qwen3_text_encode_structured_payload(self):
        node = fnodes.FerriteQwen3TextEncode()
        (obj,) = node.encode("a cat", "blurry", "flux3", 512)
        self.assertEqual(obj["kind"], "ferrite_prompt")
        self.assertEqual(obj["prompt"], "a cat")
        self.assertEqual(obj["model_arch"], "flux3")

    def test_ref_kv_attach_uploads_and_chains_refs(self):
        import numpy as np
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteRefKVAttach()
        img1 = np.random.default_rng(0).random((1, 32, 32, 3)).astype(np.float32)
        img2 = np.random.default_rng(1).random((1, 32, 32, 3)).astype(np.float32)
        (refs1,) = node.attach(img1, 1.0, 0.0, remote_server=client)
        (refs2,) = node.attach(img2, 0.8, 0.25, prev_refs=refs1, remote_server=client)
        self.assertEqual(len(refs2["entries"]), 2)
        for entry in refs2["entries"]:
            self.assertIn(entry["asset_sha256"], _SERVER.state.assets)
        self.assertEqual(_SERVER.state.upload_count, 2)

    # -- 4. Generate remote E2E -------------------------------------------------

    def test_generate_remote_e2e_sse_progress_and_asset_download(self):
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        bars = []

        def _bar_factory(total):
            bar = _RecordingBar(total)
            bars.append(bar)
            return bar

        original = fnodes._progress_bar
        fnodes._progress_bar = _bar_factory
        try:
            node = fnodes.FerriteGenerate()
            image, shot_id, recipe_json = node.generate(
                {"mode": "remote", "model_id": "klein-4b", "server": client},
                "a red fox", 128, 96, 4, 7, "euler", "flux2",
                remote_server=client)
        finally:
            fnodes._progress_bar = original

        self.assertEqual(bars[0].updates, 4)  # 4 SSE progress steps -> ProgressBar updates
        self.assertEqual(tuple(image.shape), (1, 96, 128, 3))
        import numpy as np
        arr = np.asarray(image.detach().cpu().numpy() if hasattr(image, "detach") else image)
        self.assertGreaterEqual(arr.min(), 0.0)
        self.assertLessEqual(arr.max(), 1.0)
        self.assertTrue(shot_id.startswith("shot-"))
        recipe = json.loads(recipe_json)
        self.assertEqual(recipe["prompt"], "a red fox")
        self.assertEqual(recipe["steps"], 4)
        self.assertEqual(recipe["schema_version"], 1)
        self.assertIn("advanced", recipe)
        self.assertEqual(recipe["film_stock"], "agx_neutral")
        # Wire JobRequest shape: kind=generate with the recipe nested under `recipe`.
        job_payload = list(_SERVER.state.jobs.values())[-1]["_payload"]
        self.assertEqual(job_payload["kind"], "generate")
        self.assertEqual(job_payload["recipe"]["model"], "klein-4b")
        self.assertEqual(job_payload["recipe"]["quant"], "nvfp4")
        self.assertIsInstance(job_payload["refs"], list)
        self.assertIsInstance(job_payload["ref_asset_sha256s"], list)

    # -- 5. Edit E1-v2c E2E ------------------------------------------------------

    def test_edit_e1v2c_uploads_image_and_mask(self):
        import numpy as np
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteEditE1v2c()
        img = np.zeros((1, 64, 64, 3), dtype=np.float32)
        mask = np.ones((1, 64, 64), dtype=np.float32) * 0.5
        result, shot_id = node.edit({"mode": "remote"}, img, mask, "remove the hat",
                                    "remove", "poisson", 4, 3, 0.9, remote_server=client)
        self.assertEqual(tuple(result.shape), (1, 64, 64, 3))
        self.assertTrue(shot_id.startswith("shot-"))
        self.assertEqual(_SERVER.state.upload_count, 2)  # image + mask assets
        job_rec = list(_SERVER.state.jobs.values())[-1]
        payload = job_rec["_payload"]
        self.assertEqual(payload["kind"], "generate")
        self.assertEqual(payload["recipe"]["mode"], "expand_inpaint")
        self.assertIn(payload["ref_asset_sha256s"][0], _SERVER.state.assets)
        self.assertIn(payload["mask_asset_sha256"], _SERVER.state.assets)
        self.assertEqual(payload["recipe"]["schema_version"], 1)
        self.assertEqual(payload["recipe"]["model"], "klein-4b")
        self.assertEqual(payload["recipe"]["quant"], "nvfp4")

    # -- 6. Darkroom FX E2E -------------------------------------------------------

    def test_darkroom_fx_remote_binary_render(self):
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteDarkroomFX()
        (image,) = node.apply(40.0, 25.0, 50.0, "portra400", "editorial_beauty",
                              "v42_balanced", 1.0, "", 1.0,
                              shot_id="shot-abc", remote_server=client)
        self.assertEqual(tuple(image.shape), (1, 48, 64, 3))
        call = _SERVER.state.darkroom_calls[0]
        self.assertEqual(call["shot_id"], "shot-abc")
        self.assertEqual(call["request"]["film_stock"], "portra400")

    # -- 7. Upscale / MiniMax H3 / error propagation -------------------------------

    def test_seedvr2_upscale_remote_e2e(self):
        import numpy as np
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteSeedVR2Upscale()
        img = np.zeros((1, 32, 32, 3), dtype=np.float32)
        image, shot_id = node.upscale(img, 512, 512, 11, "wavelet", remote_server=client)
        self.assertEqual(tuple(image.shape), (1, 512, 512, 3))
        self.assertTrue(shot_id.startswith("shot-"))
        job_payload = list(_SERVER.state.jobs.values())[-1]["_payload"]
        self.assertIn(job_payload["input_asset_sha256"], _SERVER.state.assets)
        self.assertNotIn("image_sha256", job_payload.get("request", {}))

    def test_minimax_h3_remote_e2e_and_validation(self):
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteMiniMaxH3Generate()
        image, shot_id = node.generate("mountain lake", 2048, 2048, 6, 5, remote_server=client)
        self.assertEqual(tuple(image.shape), (1, 2048, 2048, 3))
        self.assertTrue(shot_id.startswith("shot-"))
        with self.assertRaises(ValueError):
            node.generate("bad dims", 2047, 2048, 6, 5, remote_server=client)

    def test_tokenize_prompt_graceful_without_tokenizer(self):
        # No transformers/tokenizers resolvable for a bogus path -> None (placeholder fallback).
        self.assertIsNone(fnodes._tokenize_prompt("hello world", "/nonexistent-dir", 8))
        self.assertIsNone(fnodes._tokenize_prompt("", "/tmp", 8))

    def test_tokenize_prompt_standalone_tokenizer_json(self):
        import importlib.util
        import tempfile
        if not importlib.util.find_spec("tokenizers"):
            self.skipTest("tokenizers not installed")
        # Valid whole-word WordLevel tokenizer.json (ComfyUI venv tokenizers schema).
        vocab = {"<unk>": 0, "hello": 1, "world": 2}
        tok_json = {"model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
                    "pre_tokenizer": {"type": "Whitespace"}}
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "tokenizer.json"), "w") as f:
                json.dump(tok_json, f)
            ids = fnodes._tokenize_prompt("hello world", td, 8)
            self.assertEqual(len(ids), 8)
            self.assertEqual(ids[:2], [1, 2])
            self.assertTrue(all(i == 151643 for i in ids[2:]))  # Qwen pad id

    def test_job_failure_and_cancellation_propagate_errors(self):
        client = _client()
        rec = client.submit_job({"kind": "t2i", "steps": 2, "force_status": "failed"})
        with self.assertRaises(FerriteRemoteError) as ctx:
            client.stream_job_events(rec["id"])
        self.assertIn("failed", str(ctx.exception))

        rec2 = client.submit_job({"kind": "t2i", "steps": 2, "force_status": "cancelled"})
        with self.assertRaises(FerriteRemoteError):
            client.stream_job_events(rec2["id"])

    # -- 8. Image helpers -----------------------------------------------------------

    def test_image_png_helpers_roundtrip(self):
        import numpy as np
        arr = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float32).reshape(1, 32, 32, 3)
        png = image_tensor_to_png_bytes(arr)
        back = png_bytes_to_image_tensor(png)
        out = np.asarray(back.detach().cpu().numpy() if hasattr(back, "detach") else back)
        self.assertEqual(out.shape, (1, 32, 32, 3))
        mask_png = mask_tensor_to_png_bytes(np.ones((1, 16, 16), dtype=np.float32))
        self.assertTrue(mask_png.startswith(b"\x89PNG"))

    # -- 9. Clean shutdown / no temp files --------------------------------------------

    def test_no_leftover_temp_files(self):
        before = set(os.listdir(_REPO_ROOT))
        host, port = _SERVER.server_address[:2]
        client = FerriteRemoteClient(f"http://{host}:{port}", api_key=API_KEY)
        client.health()
        after = set(os.listdir(_REPO_ROOT))
        self.assertEqual(before, after)

    # -- 10. Wave FD-W6d: samplers / schedules / step-cache / guidance ----------

    def test_wave_w6d_sampler_schedule_and_step_cache_options(self):
        cls = fnodes.FerriteGenerate
        for sampler in ("heun_pp", "res_3s"):
            self.assertIn(sampler, cls.SAMPLERS)
        self.assertIn("gits", cls.SCHEDULERS)
        self.assertEqual(cls.GUIDANCE_MODES, ["standard", "cfg_zero_star", "apg", "fresca"])
        self.assertEqual(cls.STEP_CACHE_MODES, ["none", "fbc", "taylorseer", "magcache"])
        inputs = cls.INPUT_TYPES()
        optional = inputs["optional"]
        # New knobs are optional (backward compatible) and wired to the class lists.
        self.assertEqual(optional["guidance"][0], cls.GUIDANCE_MODES)
        self.assertEqual(optional["step_cache"][0], cls.STEP_CACHE_MODES)
        for key in ("cfg_zero_init_steps", "apg_momentum", "fresca_scale_low",
                    "fresca_scale_high", "step_cache_threshold", "step_cache_interval",
                    "step_cache_warmup"):
            self.assertIn(key, optional)
        # Required positional surface is untouched (legacy invocations still parse).
        required = list(inputs["required"])
        self.assertEqual(required[:8], ["pipeline", "prompt", "width", "height", "steps",
                                        "seed", "sampler", "scheduler"])
        # generate() keeps every legacy positional param and gains defaulted kwargs.
        import inspect
        sig = inspect.signature(cls.generate)
        params = list(sig.parameters)
        self.assertEqual(params[:9], ["self", "pipeline", "prompt", "width", "height",
                                      "steps", "seed", "sampler", "scheduler"])
        for key in ("guidance", "step_cache", "step_cache_threshold"):
            self.assertIn(key, params)
            self.assertNotEqual(sig.parameters[key].default, inspect.Parameter.empty)

    def test_generate_remote_carries_guidance_and_step_cache_recipe(self):
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteGenerate()
        _, _, recipe_json = node.generate(
            {"mode": "remote", "model_id": "klein-4b", "server": client},
            "wave flags", 128, 96, 4, 7, "heun_pp", "gits",
            remote_server=client,
            guidance="apg", cfg_zero_init_steps=2, apg_momentum=0.5,
            fresca_scale_low=0.8, fresca_scale_high=1.2,
            step_cache="taylorseer", step_cache_threshold=0.1,
            step_cache_interval=2, step_cache_warmup=1)
        recipe = json.loads(recipe_json)
        adv = recipe["advanced"]
        self.assertEqual(adv["sampler"], "heun_pp")
        self.assertEqual(adv["scheduler"], "gits")
        self.assertEqual(adv["guidance"], "apg")
        self.assertEqual(adv["cfg_zero_init_steps"], 2)
        self.assertAlmostEqual(adv["apg_momentum"], 0.5)
        self.assertAlmostEqual(adv["fresca_scale_low"], 0.8)
        self.assertAlmostEqual(adv["fresca_scale_high"], 1.2)
        self.assertEqual(adv["step_cache_mode"], "taylorseer")
        self.assertAlmostEqual(adv["step_cache_threshold"], 0.1)
        self.assertEqual(adv["step_cache_interval"], 2)
        self.assertEqual(adv["step_cache_warmup"], 1)
        # Defaults stay backward compatible when the new kwargs are omitted.
        _, _, recipe_json2 = node.generate(
            {"mode": "remote", "model_id": "klein-4b", "server": client},
            "legacy", 128, 96, 4, 7, "euler", "flux2", remote_server=client)
        adv2 = json.loads(recipe_json2)["advanced"]
        self.assertEqual(adv2["guidance"], "standard")
        self.assertEqual(adv2["step_cache_mode"], "none")

    def test_step_cache_binding_graceful_fallback(self):
        class _OldLib:  # older .so without the Wave FD-W9 symbols
            pass

        set_sym, boundary_sym = fnodes._bind_step_cache_exports(_OldLib())
        self.assertIsNone(set_sym)
        self.assertIsNone(boundary_sym)

        calls = []

        class _NewLib:
            def fdit_flux3_set_step_cache(self, handle, mode, interval, warmup, thr):
                calls.append((handle, mode, interval, warmup, thr))
                return 0

            def fdit_flux3_step_cache_boundary(self, handle):
                calls.append(("boundary", handle))

        lib = _NewLib()
        set_sym, boundary_sym = fnodes._bind_step_cache_exports(lib)
        self.assertTrue(callable(set_sym) and callable(boundary_sym))
        set_sym(object(), fnodes._STEP_CACHE_MODE_INTS["magcache"], 2, 1, 0.1)
        boundary_sym(object())
        self.assertEqual(calls[0][1], 2)  # magcache mode int
        self.assertEqual(calls[1][0], "boundary")

    # -- Wave FD-W10c3: depth nodes ---------------------------------------------

    def test_depth_nodes_registry_and_input_types(self):
        moge2 = comfy_node.NODE_CLASS_MAPPINGS["FerriteDepthMoGe2"]
        bokeh = comfy_node.NODE_CLASS_MAPPINGS["FerriteDepthBokeh"]
        self.assertEqual(moge2.CATEGORY, "Ferrite-DiT/Depth")
        self.assertEqual(moge2.RETURN_TYPES, ("IMAGE", "IMAGE", "MASK"))
        self.assertEqual(moge2.RETURN_NAMES, ("depth_image", "normal_image", "mask"))
        self.assertEqual(moge2.FUNCTION, "estimate")
        it = moge2.INPUT_TYPES()
        self.assertIn("image", it["required"])
        self.assertIn("moge2_path", it["optional"])
        self.assertIn("remote_server", it["optional"])
        self.assertEqual(bokeh.CATEGORY, "Ferrite-DiT/PostFX")
        self.assertEqual(bokeh.RETURN_TYPES, ("IMAGE", "MASK"))
        self.assertEqual(bokeh.RETURN_NAMES, ("image", "focus_mask"))
        self.assertEqual(bokeh.FUNCTION, "apply")
        bit = bokeh.INPUT_TYPES()
        self.assertIn("image", bit["required"])
        for opt in ("depth_image", "moge2_path", "focus_depth", "aperture_radius_px",
                    "near_scale", "far_scale", "blades", "highlight_gain", "highlight_thresh",
                    "cats_eye", "remote_server"):
            self.assertIn(opt, bit["optional"])

    def test_depth_bokeh_config_ctypes_struct_matches_c_header(self):
        import ctypes as cm
        Cfg = fnodes._fdit_depth_bokeh_config_type()
        # FditDepthBokehConfig: 7x float + 3x int32 flags -> exactly 40 bytes.
        self.assertEqual(cm.sizeof(Cfg), 40)
        names = [f[0] for f in Cfg._fields_]
        self.assertEqual(names, ["focus_depth", "aperture_radius_px", "near_scale", "far_scale",
                                 "blades", "highlight_gain", "highlight_thresh",
                                 "cats_eye", "input_is_srgb", "output_as_srgb"])
        types = [f[1] for f in Cfg._fields_]
        self.assertEqual(types, [cm.c_float, cm.c_float, cm.c_float, cm.c_float, cm.c_int32,
                                 cm.c_float, cm.c_float, cm.c_int32, cm.c_int32, cm.c_int32])

    def test_seedvr2_ideogram46_and_ntss_relight_ctypes_structs_match_c_headers(self):
        import ctypes as cm
        from src import fdit_cuda_ext as fext

        SvrP = fnodes._fdit_seedvr2_params_type()
        # Anti-regression law: hybrid_resident_blocks MUST be at field 7 (offset 32), total 64 B!
        self.assertEqual(cm.sizeof(SvrP), 64)
        self.assertEqual(SvrP.hybrid_resident_blocks.offset, 32)
        self.assertEqual(SvrP.attn_chunk_tokens.offset, 60)

        self.assertEqual(cm.sizeof(fext.FditSeedVr2UpscaleParams), 64)
        self.assertEqual(fext.FditSeedVr2UpscaleParams.hybrid_resident_blocks.offset, 32)
        self.assertEqual(cm.sizeof(fext.FditSeedVr2UpscaleStats), 136)
        self.assertEqual(cm.sizeof(fext.FditIdeogram46Config), 32)
        self.assertEqual(cm.sizeof(fext.FditIdeogram46Stats), 80)
        self.assertEqual(cm.sizeof(fext.FditNtssRelightConfig), 48)
        self.assertEqual(fext.FditNtssRelightConfig.output_is_linear.offset, 44)

    def test_moge2_remote_estimate_routes_payload_and_assets(self):
        import numpy as np
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteDepthMoGe2()
        depth_img, normal_img, mask = node.estimate(
            np.zeros((1, 32, 32, 3), dtype=np.float32), remote_server=client)
        self.assertEqual(tuple(depth_img.shape), (1, 48, 64, 3))
        self.assertEqual(tuple(normal_img.shape), (1, 48, 64, 3))
        self.assertEqual(tuple(mask.shape), (1, 48, 64))
        call = _SERVER.state.depth_calls[0]
        self.assertEqual(call["kind"], "depth_estimate")
        self.assertIn(call["image_sha256"], _SERVER.state.assets)

    def test_depth_bokeh_remote_routes_config_payload(self):
        import numpy as np
        host, port = _SERVER.server_address[:2]
        client, _ = fnodes.FerriteRemoteServerConfig().configure(
            f"http://{host}:{port}", API_KEY, 15.0, False)
        node = fnodes.FerriteDepthBokeh()
        image = np.zeros((1, 32, 32, 3), dtype=np.float32)
        depth = np.full((1, 32, 32), 2.0, dtype=np.float32)
        out_img, focus_mask = node.apply(
            image, depth_image=depth, focus_depth=2.5, aperture_radius_px=24,
            near_scale=16.0, far_scale=30.0, blades=8, highlight_gain=2.0,
            highlight_thresh=0.9, cats_eye=False, remote_server=client)
        self.assertEqual(tuple(out_img.shape), (1, 48, 64, 3))
        self.assertEqual(tuple(focus_mask.shape), (1, 48, 64))
        call = _SERVER.state.bokeh_calls[0]
        self.assertEqual(call["kind"], "depth_bokeh")
        self.assertIn(call["image_sha256"], _SERVER.state.assets)
        self.assertIn(call["depth_sha256"], _SERVER.state.assets)
        cfg = call["config"]
        self.assertAlmostEqual(cfg["focus_depth"], 2.5)
        self.assertEqual(cfg["aperture_radius_px"], 24.0)
        self.assertEqual(cfg["blades"], 8)
        self.assertEqual(cfg["cats_eye"], 0)
        self.assertTrue(cfg["input_is_srgb"] and cfg["output_as_srgb"])

    def test_moge2_local_error_paths_are_descriptive(self):
        import numpy as np

        class _OldLib:  # pre-Wave-FD-W10c .so without depth exports
            pass

        orig = fnodes._local_lib
        try:
            fnodes._local_lib = lambda: _OldLib()
            node = fnodes.FerriteDepthMoGe2()
            with self.assertRaises(RuntimeError) as ctx:
                node.estimate(np.zeros((1, 8, 8, 3), dtype=np.float32))
            self.assertIn("fdit_depth_moge2_create", str(ctx.exception))

            # Library present but checkpoint load fails -> descriptive status mapping.
            lib = _OldLib()
            lib.fdit_depth_moge2_create = lambda path_b, out_ref: -3  # FDIT_DEPTH_ERR_LOAD
            lib.fdit_depth_moge2_infer_rgb_f32 = lambda *a: -1

            import tempfile
            fd, tmp_ckpt = tempfile.mkstemp(suffix=".safetensors")
            os.close(fd)
            try:
                fnodes._local_lib = lambda: lib
                with self.assertRaises(RuntimeError) as ctx:
                    node.estimate(np.zeros((1, 8, 8, 3), dtype=np.float32), moge2_path=tmp_ckpt)
                self.assertIn("FDIT_DEPTH_ERR_LOAD", str(ctx.exception))

                # Missing checkpoint path -> descriptive ValueError before any CUDA work.
                with self.assertRaises(ValueError) as ctx:
                    node.estimate(np.zeros((1, 8, 8, 3), dtype=np.float32))
                self.assertIn("moge2_path", str(ctx.exception))

                # Non-existent checkpoint file -> FileNotFoundError.
                with self.assertRaises(FileNotFoundError):
                    node.estimate(np.zeros((1, 8, 8, 3), dtype=np.float32),
                                  moge2_path="/nonexistent/moge2_vits_fp16.safetensors")
            finally:
                os.unlink(tmp_ckpt)
        finally:
            fnodes._local_lib = orig

    def test_bokeh_local_error_paths_are_descriptive(self):
        import numpy as np
        node = fnodes.FerriteDepthBokeh()
        image = np.zeros((1, 8, 8, 3), dtype=np.float32)

        # No depth source at all -> ValueError naming both options (no lib/torch needed).
        with self.assertRaises(ValueError) as ctx:
            node.apply(image)
        msg = str(ctx.exception)
        self.assertIn("depth_image", msg)
        self.assertIn("moge2_path", msg)

        class _OldLib:  # pre-Wave-FD-W10c .so without bokeh exports
            pass

        orig = fnodes._local_lib
        try:
            fnodes._local_lib = lambda: _OldLib()
            with self.assertRaises(RuntimeError) as ctx:
                node.apply(image, depth_image=np.full((8, 8), 2.0, dtype=np.float32))
            self.assertIn("fdit_depth_bokeh_ws_bytes", str(ctx.exception))
        finally:
            fnodes._local_lib = orig

    # -- Wave FD-W11c: BEN3 matting node ---------------------------------------

    def test_matting_ben3_registry_and_input_types(self):
        ben3 = comfy_node.NODE_CLASS_MAPPINGS["FerriteMattingBEN3"]
        self.assertEqual(ben3.CATEGORY, "Ferrite-DiT/PostFX")
        self.assertEqual(ben3.RETURN_TYPES, ("IMAGE", "MASK", "INT"))
        self.assertEqual(ben3.RETURN_NAMES, ("rgba_fg", "alpha", "best_hypothesis"))
        self.assertEqual(ben3.FUNCTION, "cutout")
        it = ben3.INPUT_TYPES()
        req = it["required"]
        self.assertEqual(req["image"][0], "IMAGE")
        self.assertEqual(req["model_path"][0], "STRING")
        self.assertEqual(req["model_path"][1]["default"], "")
        self.assertEqual(req["refine_guided"][0], "BOOLEAN")
        self.assertTrue(req["refine_guided"][1]["default"])
        self.assertEqual(req["estimate_fg_ml"][0], "BOOLEAN")
        self.assertTrue(req["estimate_fg_ml"][1]["default"])
        display = comfy_node.NODE_DISPLAY_NAME_MAPPINGS["FerriteMattingBEN3"]
        self.assertTrue(display.startswith("Ferrite-DiT:"))
        self.assertIn("BEN3", display)

    def test_matting_ben3_bad_model_paths_rejected_before_any_cuda_work(self):
        import numpy as np

        node = fnodes.FerriteMattingBEN3()
        image = np.zeros((1, 8, 8, 3), dtype=np.float32)

        orig_lib = fnodes._local_lib

        def _boom():
            raise AssertionError("library must not even load for an invalid model_path")

        try:
            # Any lib load / torch probe / GPU alloc before path validation fails loudly.
            fnodes._local_lib = _boom
            with self.assertRaises(ValueError) as ctx:
                node.cutout(image)                       # empty default path
            self.assertIn("model_path", str(ctx.exception))
            with self.assertRaises(ValueError) as ctx:
                node.cutout(image, model_path="   ")     # whitespace-only path
            self.assertIn("model_path", str(ctx.exception))
            with self.assertRaises(FileNotFoundError):
                node.cutout(image, model_path="/nonexistent/ben3_base.safetensors")
        finally:
            fnodes._local_lib = orig_lib

    def test_matting_ben3_local_success_forwards_stream_fsencode_and_outputs(self):
        import numpy as np
        import tempfile

        node = fnodes.FerriteMattingBEN3()
        image = np.zeros((1, 6, 5, 3), dtype=np.float32)  # odd H=6 / W=5 catches transposition bugs

        fd, tmp_ckpt = tempfile.mkstemp(suffix=".safetensors")
        os.close(fd)
        orig_lib, orig_torch = fnodes._local_lib, fnodes._torch
        try:
            lib, fake_torch, rec = _make_fake_ben3_env()
            fnodes._local_lib = lambda: lib
            fnodes._torch = lambda: fake_torch

            rgba_img, mask_t, best_hyp = node.cutout(image, model_path=tmp_ckpt)

            # os.fsencode path encoding + non-null CUDA stream forwarding (both C calls).
            self.assertEqual(len(rec["create"]), 1)
            self.assertIsInstance(rec["create"][0], bytes)
            self.assertEqual(rec["create"][0], os.fsencode(tmp_ckpt))
            self.assertEqual(len(rec["cutout"]), 1)
            self.assertNotEqual(rec["cutout"][0]["stream"], 0)  # non-null stream handle forwarded
            self.assertEqual(rec["cutout"][0]["stream"], _FAKE_BEN3_STREAM_PTR)
            self.assertEqual(rec["cutout"][0]["w"], 5)
            self.assertEqual(rec["cutout"][0]["h"], 6)
            self.assertEqual(rec["cutout"][0]["srgb"], 1)           # ComfyUI IMAGE arrives sRGB-encoded
            self.assertEqual(rec["cutout"][0]["refine_guided"], 1)  # BOOLEAN defaults True -> int 1
            self.assertEqual(rec["cutout"][0]["estimate_fg_ml"], 1)
            self.assertEqual(len(rec["infer"]), 1)
            self.assertEqual(rec["infer"][0]["stream"], _FAKE_BEN3_STREAM_PTR)

            # RGBA output: [1, H, W, 4] float32 in [0, 1] (uint8 / 255 conversion).
            rgba_np = rgba_img.numpy()
            self.assertEqual(rgba_np.shape, (1, 6, 5, 4))
            self.assertEqual(rgba_np.dtype, np.float32)
            expected_rgba = (np.arange(6 * 5 * 4, dtype=np.uint64) % 251).reshape(6, 5, 4) / 255.0
            self.assertTrue(np.allclose(rgba_np[0], expected_rgba.astype(np.float32)))

            # MASK output: [1, H, W] float32 alpha matte in [0, 1].
            mask_np = mask_t.numpy()
            self.assertEqual(mask_np.shape, (1, 6, 5))
            self.assertEqual(mask_np.dtype, np.float32)
            expected_alpha = np.linspace(0.0, 1.0, 30, dtype=np.float32).reshape(6, 5)
            self.assertTrue(np.allclose(mask_np[0], expected_alpha))

            # best_hypothesis: plain Python int from the DPT classifier-head argmax.
            self.assertIsInstance(best_hyp, int)
            self.assertNotIsInstance(best_hyp, bool)
            self.assertEqual(best_hyp, 2)

            # Clean exit still destroys the handle exactly once (zero VRAM leak).
            self.assertEqual(rec["destroy"], [0xBEEF])

            # Boolean flags forward as ints when disabled.
            rec["cutout"] = []
            rec["infer"] = []
            node.cutout(image, model_path=tmp_ckpt, refine_guided=False, estimate_fg_ml=False)
            self.assertEqual(rec["cutout"][0]["refine_guided"], 0)
            self.assertEqual(rec["cutout"][0]["estimate_fg_ml"], 0)
        finally:
            fnodes._local_lib = orig_lib
            fnodes._torch = orig_torch
            os.unlink(tmp_ckpt)

    def test_matting_ben3_null_handle_guard_and_destroy_on_error(self):
        import numpy as np
        import tempfile

        node = fnodes.FerriteMattingBEN3()
        image = np.zeros((1, 8, 8, 3), dtype=np.float32)

        fd, tmp_ckpt = tempfile.mkstemp(suffix=".safetensors")
        os.close(fd)
        orig_lib, orig_torch = fnodes._local_lib, fnodes._torch
        try:
            # (a) create reports OK but leaves the out-handle NULL -> guarded RuntimeError.
            lib, fake_torch, rec = _make_fake_ben3_env(set_handle=False)
            fnodes._local_lib = lambda: lib
            fnodes._torch = lambda: fake_torch
            with self.assertRaises(RuntimeError) as ctx:
                node.cutout(image, model_path=tmp_ckpt)
            self.assertIn("fdit_ben3_create failed", str(ctx.exception))
            self.assertEqual(rec["destroy"], [])   # nothing to destroy when the handle is NULL
            self.assertEqual(rec["cutout"], [])    # never reached inference

            # (b) checkpoint load failure maps FDIT_BEN3_ERR_LOAD descriptively.
            lib2, torch2, rec2 = _make_fake_ben3_env(create_rc=-3, set_handle=False)
            fnodes._local_lib = lambda: lib2
            fnodes._torch = lambda: torch2
            with self.assertRaises(RuntimeError) as ctx:
                node.cutout(image, model_path=tmp_ckpt)
            self.assertIn("FDIT_BEN3_ERR_LOAD", str(ctx.exception))

            # (c) inference failure AFTER a live handle -> destroy still runs in finally.
            lib3, torch3, rec3 = _make_fake_ben3_env(infer_rc=-2)
            fnodes._local_lib = lambda: lib3
            fnodes._torch = lambda: torch3
            with self.assertRaises(RuntimeError) as ctx:
                node.cutout(image, model_path=tmp_ckpt)
            self.assertIn("FDIT_BEN3_ERR_CUDA", str(ctx.exception))
            self.assertEqual(len(rec3["cutout"]), 1)     # cutout ran before infer failed
            self.assertEqual(rec3["destroy"], [0xBEEF])  # clean destructor on the error path

            # (d) pre-Wave-FD-W11c .so without BEN3 exports -> descriptive symbol error.
            class _OldLib:
                pass

            fnodes._local_lib = lambda: _OldLib()
            with self.assertRaises(RuntimeError) as ctx:
                node.cutout(image, model_path=tmp_ckpt)
            self.assertIn("fdit_ben3_create", str(ctx.exception))
        finally:
            fnodes._local_lib = orig_lib
            fnodes._torch = orig_torch
            os.unlink(tmp_ckpt)


_FAKE_BEN3_STREAM_PTR = 0xABCDEF01  # non-null sentinel CUDA stream handle for mocked tests


def _make_fake_ben3_env(create_rc=0, set_handle=True, cutout_rc=0, infer_rc=0):
    """Mocked libferrite_dit + torch namespace exercising FerriteMattingBEN3 local mode.

    Returns ``(lib, fake_torch, rec)`` where ``rec`` records every C-ABI call so tests can
    assert os.fsencode encoding, non-null stream forwarding, flag ints and destroy behavior.
    Fake device buffers are registered by ``data_ptr()`` identity so the mock kernels can
    write results the node reads back via ``.cpu().numpy()``.
    """
    import numpy as np

    rec = {"create": [], "cutout": [], "infer": [], "destroy": []}
    ptr_map = {}

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        @property
        def shape(self):
            return self._arr.shape

        @property
        def dtype(self):
            return self._arr.dtype

        def data_ptr(self):
            return id(self)

        def to(self, **_kwargs):
            return self

        def contiguous(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def unsqueeze(self, axis):
            t = _FakeTensor(np.expand_dims(self._arr, axis))
            ptr_map[id(t)] = t
            return t

    class _FakeStream:
        cuda_stream = _FAKE_BEN3_STREAM_PTR  # non-null: honors non-default ComfyUI streams

    class _FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream():
            return _FakeStream()

    class _FakeTorch:
        cuda = _FakeCuda()
        float32 = np.float32
        uint8 = np.uint8

        @staticmethod
        def from_numpy(a):
            t = _FakeTensor(a)
            ptr_map[id(t)] = t
            return t

        @staticmethod
        def empty(shape, device=None, dtype=None):
            t = _FakeTensor(np.zeros(tuple(shape), dtype=dtype or np.float32))
            ptr_map[id(t)] = t
            return t

    def _create(path_b, out_ref):
        rec["create"].append(path_b)
        if set_handle:
            out_ref._obj.value = 0xBEEF  # ctypes byref write-through: fake VRAM handle pointer
        return create_rc

    def _destroy(handle_p):
        rec["destroy"].append(getattr(handle_p, "value", handle_p))

    def _cutout(handle_p, rgb_ptr, w, h, srgb, refine_guided, estimate_fg_ml, out_ptr, stream):
        rec["cutout"].append({"w": int(w), "h": int(h), "srgb": int(srgb),
                              "refine_guided": int(refine_guided),
                              "estimate_fg_ml": int(estimate_fg_ml), "stream": stream})
        if cutout_rc == 0:
            hh, ww = int(h), int(w)
            ptr_map[out_ptr]._arr = (
                (np.arange(hh * ww * 4, dtype=np.uint64) % 251).reshape(hh, ww, 4).astype(np.uint8))
        return cutout_rc

    def _infer(handle_p, rgb_ptr, w, h, srgb, alpha_ptr, hyp_ref, stream):
        rec["infer"].append({"w": int(w), "h": int(h), "srgb": int(srgb), "stream": stream})
        if infer_rc == 0:
            hh, ww = int(h), int(w)
            ptr_map[alpha_ptr]._arr = np.linspace(
                0.0, 1.0, hh * ww, dtype=np.float32).reshape(hh, ww)
            hyp_ref._obj.value = 2  # DPT classifier-head argmax in [0, num_outputs)
        return infer_rc

    # Plain functions (not bound methods) so the node can set .argtypes/.restype on them.
    lib = type("FakeBen3Lib", (), {})()
    lib.fdit_ben3_create = _create
    lib.fdit_ben3_destroy = _destroy
    lib.fdit_ben3_cutout_rgba8_f32 = _cutout
    lib.fdit_ben3_infer_alpha_f32 = _infer
    return lib, _FakeTorch(), rec


if __name__ == "__main__":
    unittest.main(verbosity=2)
