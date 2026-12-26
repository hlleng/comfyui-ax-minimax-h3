"""Unit and round-trip integration tests for comfyui-ax-minimax-h3."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
from PIL import Image

PLUGIN_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from conftest import ensure_sample_mp4  # noqa: E402

SAMPLE_MP4 = ensure_sample_mp4()

if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from client import (  # noqa: E402
    AXAPIError,
    AXDiffusionClient,
    AXInterruptedError,
    AXJobCancelledError,
    AXJobFailedError,
    AXTimeoutError,
    AXValidationError,
    validate_video_request,
)
from media import (  # noqa: E402
    b64_image_to_tensor,
    decode_video_frames,
    probe_video,
    tensor_to_png_data_uri,
)
from nodes import (  # noqa: E402
    AXMiniMaxHealthCheck,
    AXMiniMaxImageGen,
    AXMiniMaxImg2Video,
    AXMiniMaxRef2Video,
    AXMiniMaxText2Video,
    AXVideoConcat,
    AXVideoExtractFrame,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)


class MockAXState:
    """Mutable state shared by the local mock axdiffusion-server."""

    def __init__(self, sample_mp4_bytes: bytes) -> None:
        self.sample_mp4_bytes = sample_mp4_bytes
        self.lock = threading.Lock()
        self.job_counter = 0
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.requests_log: List[Dict[str, Any]] = []
        self.cancelled_jobs: List[str] = []
        self.next_post_video_error: Optional[Dict[str, Any]] = None
        self.next_job_behavior: str = "complete"  # complete | hang | fail | cancel
        self.polls_to_complete: int = 2
        self.expected_api_key: Optional[str] = None


def _make_handler(state: MockAXState):
    class MockAXHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if state.expected_api_key:
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {state.expected_api_key}":
                    self._send_json(
                        401,
                        {"error": {"code": "unauthorized", "message": "Invalid bearer token"}},
                    )
                    return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "arch": "minimax-h3-video",
                        "model": "minimax-h3-video",
                        "tasks": ["txt2video", "img2video", "ref2video"],
                        "presets": [
                            {
                                "name": "480p_16_9_3s",
                                "width": 864,
                                "height": 480,
                                "duration_seconds": 3,
                                "ready": True,
                            }
                        ],
                        "sizes": ["864x480", "1360x768"],
                    },
                )
                return

            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "minimax-h3-video",
                                "arch": "minimax-h3-video",
                                "tasks": ["txt2video", "img2video", "ref2video"],
                            }
                        ],
                    },
                )
                return

            if self.path.startswith("/v1/videos/") and self.path.endswith("/content"):
                job_id = self.path[len("/v1/videos/") : -len("/content")]
                with state.lock:
                    exists = job_id in state.jobs
                if not exists:
                    self._send_json(404, {"error": "job not found"})
                    return
                data = state.sample_mp4_bytes
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if self.path.startswith("/v1/videos/"):
                job_id = self.path[len("/v1/videos/") :]
                with state.lock:
                    job = state.jobs.get(job_id)
                    if job is None:
                        self._send_json(404, {"error": f"Unknown job {job_id}"})
                        return
                    job["_polls"] += 1
                    behavior = job["_behavior"]
                    polls = job["_polls"]
                    if job["status"] == "cancelled":
                        pass
                    elif behavior == "hang":
                        job["status"] = "in_progress"
                        job["progress"] = min(90, polls * 10)
                        job["stage"] = "denoising"
                    elif behavior == "fail":
                        job["status"] = "failed"
                        job["error"] = "NPU OOM during decode"
                        job["stage"] = "vae_decode"
                    elif behavior == "cancel":
                        job["status"] = "cancelled"
                    else:
                        if polls < state.polls_to_complete:
                            job["status"] = "in_progress"
                            job["progress"] = 50
                            job["stage"] = "denoising"
                            job["progress_detail"] = "step 2/4"
                        else:
                            job["status"] = "completed"
                            job["progress"] = 100
                            job["stage"] = "done"
                            job["progress_detail"] = "finished"
                            job["url"] = f"/v1/videos/{job_id}/content"
                            job["filename"] = f"{job_id}.mp4"
                            job["content_type"] = "video/mp4"
                            job["elapsed_seconds"] = 1.23
                    resp = {k: v for k, v in job.items() if not k.startswith("_")}
                self._send_json(200, resp)
                return

            self._send_json(404, {"error": f"Not found: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))

            with state.lock:
                state.requests_log.append(
                    {
                        "method": "POST",
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "body": body,
                    }
                )

            if self.path == "/v1/videos":
                with state.lock:
                    if state.next_post_video_error is not None:
                        err = state.next_post_video_error
                        state.next_post_video_error = None
                        self._send_json(err["code"], err["body"])
                        return
                    state.job_counter += 1
                    job_id = f"job_{state.job_counter:04d}"
                    seed_val = body.get("seed", 12345)
                    state.jobs[job_id] = {
                        "id": job_id,
                        "status": "queued",
                        "progress": 0,
                        "stage": "queued",
                        "progress_detail": "",
                        "seed": seed_val,
                        "_polls": 0,
                        "_behavior": state.next_job_behavior,
                    }
                    state.next_job_behavior = "complete"
                self._send_json(
                    202,
                    {"id": job_id, "status": "queued", "progress": 0, "seed": seed_val},
                )
                return

            if self.path == "/v1/images/generations":
                size_str = str(body.get("size", "64x48"))
                w_s, h_s = size_str.lower().split("x", 1)
                w, h = int(w_s), int(h_s)
                # Build a recognizable gradient RGB image
                arr = np.zeros((h, w, 3), dtype=np.uint8)
                arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
                arr[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
                arr[:, :, 2] = 128
                buf = io.BytesIO()
                Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json(
                    200,
                    {
                        "data": [{"b64_json": b64}],
                        "info": [
                            {
                                "size": size_str,
                                "seed": body.get("seed", 99),
                                "steps": body.get("steps", 4),
                            }
                        ],
                    },
                )
                return

            self._send_json(404, {"error": f"Not found: {self.path}"})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path.startswith("/v1/jobs/"):
                job_id = self.path[len("/v1/jobs/") :]
                with state.lock:
                    state.cancelled_jobs.append(job_id)
                    if job_id in state.jobs:
                        state.jobs[job_id]["status"] = "cancelled"
                self._send_json(200, {"id": job_id, "status": "cancelled"})
                return
            self._send_json(404, {"error": f"Not found: {self.path}"})

    return MockAXHandler


@pytest.fixture()
def mock_server():
    assert SAMPLE_MP4.is_file(), f"Missing sample MP4 at {SAMPLE_MP4}"
    state = MockAXState(SAMPLE_MP4.read_bytes())
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()


def _make_dummy_image(h: int = 32, w: int = 48, color: tuple = (0.2, 0.5, 0.8)) -> torch.Tensor:
    img = torch.zeros((1, h, w, 3), dtype=torch.float32)
    img[..., 0] = color[0]
    img[..., 1] = color[1]
    img[..., 2] = color[2]
    return img


def test_comfyui_package_import_and_mappings():
    """Verify __init__.py loads via ComfyUI's spec_from_file_location style and exports all 7 nodes."""
    pkg_name = "comfyui-ax-minimax-h3"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(PLUGIN_DIR / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(pkg_name, None)

    expected_nodes = {
        "AXMiniMaxHealthCheck": (
            ("STRING", "STRING", "STRING"),
            ("status", "tasks", "health_json"),
        ),
        "AXMiniMaxText2Video": (
            ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING"),
            ("images", "last_frame", "audio", "video_path", "job_json"),
        ),
        "AXMiniMaxImg2Video": (
            ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING"),
            ("images", "last_frame", "audio", "video_path", "job_json"),
        ),
        "AXMiniMaxRef2Video": (
            ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING"),
            ("images", "last_frame", "audio", "video_path", "job_json"),
        ),
        "AXMiniMaxImageGen": (
            ("IMAGE", "STRING"),
            ("image", "info_json"),
        ),
        "AXVideoExtractFrame": (
            ("IMAGE",),
            ("image",),
        ),
        "AXVideoConcat": (
            ("STRING", "IMAGE"),
            ("video_path", "last_frame"),
        ),
        "AXMiniMaxMultiSeedGacha": (
            ("IMAGE", "IMAGE", "AUDIO", "STRING", "INT", "IMAGE", "STRING"),
            (
                "best_images",
                "best_last_frame",
                "best_audio",
                "best_video_path",
                "best_seed",
                "contact_sheet",
                "scores_json",
            ),
        ),
    }

    assert set(module.NODE_CLASS_MAPPINGS.keys()) == set(expected_nodes.keys())
    assert set(module.NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(expected_nodes.keys())

    for name, (ret_types, ret_names) in expected_nodes.items():
        cls = module.NODE_CLASS_MAPPINGS[name]
        assert cls.CATEGORY == "AXERA/MiniMax-H3"
        assert cls.RETURN_TYPES == ret_types
        assert cls.RETURN_NAMES == ret_names
        assert hasattr(cls, cls.FUNCTION)
        inp = cls.INPUT_TYPES()
        assert "required" in inp and isinstance(inp["required"], dict)

    for vnode in ("AXMiniMaxText2Video", "AXMiniMaxImg2Video", "AXMiniMaxRef2Video"):
        assert module.NODE_CLASS_MAPPINGS[vnode].INPUT_TYPES()["required"]["duration_seconds"][0] == [
            3,
            5,
            6,
            8,
            10,
            15,
        ]
    gacha_inp = module.NODE_CLASS_MAPPINGS["AXMiniMaxMultiSeedGacha"].INPUT_TYPES()
    assert gacha_inp["required"]["draft_duration"][0] == [3, 5, 6, 8, 10, 15]
    assert gacha_inp["optional"]["hero_duration"][0] == [3, 5, 6, 8, 10, 15]


def test_validation_constraints():
    # 240/360/480 only support 16:9
    for edge in (240, 360, 480):
        with pytest.raises(AXValidationError, match="only supports aspect_ratio='16:9'"):
            validate_video_request(
                task="txt2video",
                prompt="hello",
                conditions=[],
                short_edge=edge,
                aspect_ratio="9:16",
                duration_seconds=3,
                steps=4,
            )

    # 6s/8s/10s exact native Sol VAE allowed across 240/360/480/768 (16:9 for 240/360/480; server guards 40k/51k DiT caps)
    for dur in (6, 8, 10):
        for edge in (240, 360, 480, 768):
            validate_video_request(
                task="txt2video",
                prompt="long shot",
                conditions=[],
                short_edge=edge,
                aspect_ratio="16:9",
                duration_seconds=dur,
                steps=4,
            )
        validate_video_request(
            task="txt2video",
            prompt="portrait 768p long shot",
            conditions=[],
            short_edge=768,
            aspect_ratio="4:3",
            duration_seconds=dur,
            steps=4,
        )
        with pytest.raises(AXValidationError, match="only supports aspect_ratio='16:9'"):
            validate_video_request(
                task="txt2video",
                prompt="invalid 480p portrait",
                conditions=[],
                short_edge=480,
                aspect_ratio="9:16",
                duration_seconds=dur,
                steps=4,
            )

    # 15s only supports 768 + 16:9
    with pytest.raises(AXValidationError, match="duration_seconds=15"):
        validate_video_request(
            task="txt2video",
            prompt="hello",
            conditions=[],
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=15,
            steps=4,
        )
    with pytest.raises(AXValidationError, match="duration_seconds=15"):
        validate_video_request(
            task="txt2video",
            prompt="hello",
            conditions=[],
            short_edge=768,
            aspect_ratio="9:16",
            duration_seconds=15,
            steps=4,
        )

    # 768p 5s 21:9/16:9/9:16 forbids dual first+last keyframes
    dual = [
        {"type": "image", "role": "keyframe", "frame_index": 0, "uri": "data:image/png;base64,AA=="},
        {"type": "image", "role": "keyframe", "frame_index": -1, "uri": "data:image/png;base64,AA=="},
    ]
    for ar in ("21:9", "16:9", "9:16"):
        with pytest.raises(AXValidationError, match="dual first\\+last keyframes"):
            validate_video_request(
                task="img2video",
                prompt="transition",
                conditions=dual,
                short_edge=768,
                aspect_ratio=ar,
                duration_seconds=5,
                steps=4,
            )

    # Dual keyframes ARE allowed at 768p 3s 16:9, 768p 5s 4:3, and 480p 5s 16:9
    validate_video_request(
        task="img2video",
        prompt="ok",
        conditions=dual,
        short_edge=768,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
    )
    validate_video_request(
        task="img2video",
        prompt="ok",
        conditions=dual,
        short_edge=768,
        aspect_ratio="4:3",
        duration_seconds=5,
        steps=4,
    )
    validate_video_request(
        task="img2video",
        prompt="ok",
        conditions=dual,
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=5,
        steps=4,
    )

    # ref2video requires 1..3 references
    with pytest.raises(AXValidationError, match="1 to 3 reference"):
        validate_video_request(
            task="ref2video",
            prompt="actor",
            conditions=[],
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=3,
            steps=4,
        )


def test_client_errors_auth_and_cancellation(mock_server):
    base_url, state = mock_server

    # Bearer API key verification
    state.expected_api_key = "ax-secret-key"
    client_bad = AXDiffusionClient(base_url=base_url, api_key="wrong")
    with pytest.raises(AXAPIError) as exc_info:
        client_bad.health()
    assert exc_info.value.status_code == 401

    client_ok = AXDiffusionClient(base_url=base_url, api_key="ax-secret-key")
    assert client_ok.health()["status"] == "ok"
    assert client_ok.list_models()["object"] == "list"
    state.expected_api_key = None

    # Server HTTP 400 error surfacing
    state.next_post_video_error = {
        "code": 400,
        "body": {
            "error": {
                "code": "memory_mode_required",
                "message": "15s generation requires server --memory low",
            }
        },
    }
    with pytest.raises(AXAPIError) as exc_400:
        client_ok.create_video(
            task="txt2video",
            prompt="long shot",
            short_edge=768,
            aspect_ratio="16:9",
            duration_seconds=15,
            steps=4,
        )
    assert exc_400.value.status_code == 400
    assert "memory_mode_required" in str(exc_400.value)
    assert "--memory low" in str(exc_400.value)

    # Interrupt triggers DELETE /v1/jobs/{id}
    state.next_job_behavior = "hang"
    created = client_ok.create_video(task="txt2video", prompt="interrupt me")
    job_id = created["id"]
    checks = {"n": 0}

    def _interrupt_after_first():
        checks["n"] += 1
        return checks["n"] >= 2

    with pytest.raises(AXInterruptedError) as exc_int:
        client_ok.wait_for_video(
            job_id,
            poll_interval=0.05,
            timeout_seconds=5.0,
            interrupt_check=_interrupt_after_first,
        )
    assert exc_int.value.cancelled is True
    assert job_id in state.cancelled_jobs

    # Timeout triggers DELETE /v1/jobs/{id}
    state.next_job_behavior = "hang"
    created2 = client_ok.create_video(task="txt2video", prompt="timeout me")
    job_id2 = created2["id"]
    with pytest.raises(AXTimeoutError) as exc_to:
        client_ok.wait_for_video(
            job_id2,
            poll_interval=0.05,
            timeout_seconds=0.15,
            interrupt_check=lambda: False,
        )
    assert exc_to.value.cancelled is True
    assert job_id2 in state.cancelled_jobs

    # Failed & cancelled server statuses
    state.next_job_behavior = "fail"
    created3 = client_ok.create_video(task="txt2video", prompt="fail me")
    with pytest.raises(AXJobFailedError, match="NPU OOM"):
        client_ok.wait_for_video(created3["id"], poll_interval=0.02, interrupt_check=lambda: False)

    state.next_job_behavior = "cancel"
    created4 = client_ok.create_video(task="txt2video", prompt="cancel me")
    with pytest.raises(AXJobCancelledError):
        client_ok.wait_for_video(created4["id"], poll_interval=0.02, interrupt_check=lambda: False)


def test_health_check_node(mock_server):
    base_url, _ = mock_server
    node = AXMiniMaxHealthCheck()
    out = node.check_health(base_url=base_url, timeout_seconds=10.0, api_key="")
    assert "ui" in out and "result" in out
    status, tasks, health_json = out["result"]
    assert status == "ok"
    assert tasks == "txt2video,img2video,ref2video"
    parsed = json.loads(health_json)
    assert parsed["arch"] == "minimax-h3-video"


def test_text2video_round_trip(mock_server, tmp_path):
    base_url, state = mock_server
    node = AXMiniMaxText2Video()

    # seed = -1 -> omit 'seed' in POST /v1/videos
    images, last_frame, audio, video_path, job_json = node.generate(
        base_url=base_url,
        prompt="雨夜街头，霓虹灯映在积水中",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=-1,
        filename_prefix="shot1",
        output_dir=str(tmp_path),
        poll_interval=0.02,
        timeout_seconds=30.0,
    )
    req_body = state.requests_log[-1]["body"]
    assert req_body["task"] == "txt2video"
    assert req_body["conditions"] == []
    assert req_body["target"] == {
        "short_edge": 480,
        "aspect_ratio": "16:9",
        "duration_seconds": 3,
    }
    assert "seed" not in req_body

    # Verify real MP4 decoded shapes & audio
    assert isinstance(images, torch.Tensor)
    assert images.dtype == torch.float32
    assert images.shape == (73, 480, 864, 3)
    assert 0.0 <= float(images.min()) <= float(images.max()) <= 1.0
    assert last_frame.shape == (1, 480, 864, 3)
    assert torch.equal(last_frame, images[-1:])
    assert audio["sample_rate"] == 32000
    assert audio["waveform"].dtype == torch.float32
    assert audio["waveform"].ndim == 3
    assert audio["waveform"].shape[0] == 1
    assert audio["waveform"].shape[1] == 2
    assert audio["waveform"].shape[2] > 90000
    assert os.path.isfile(video_path)
    assert os.path.getsize(video_path) == SAMPLE_MP4.stat().st_size
    assert json.loads(job_json)["status"] == "completed"

    # seed = 42 -> include 'seed': 42
    node.generate(
        base_url=base_url,
        prompt="seeded shot",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=42,
        output_dir=str(tmp_path),
        poll_interval=0.02,
    )
    assert state.requests_log[-1]["body"]["seed"] == 42


def test_img2video_and_ref2video_nodes(mock_server, tmp_path):
    base_url, state = mock_server
    first = _make_dummy_image(32, 48, (1.0, 0.0, 0.0))
    last = _make_dummy_image(32, 48, (0.0, 0.0, 1.0))

    i2v = AXMiniMaxImg2Video()
    with pytest.raises(AXValidationError):
        i2v.generate(
            base_url=base_url,
            prompt="missing keyframes",
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=3,
            steps=4,
            seed=1,
            output_dir=str(tmp_path),
            poll_interval=0.02,
        )

    i2v.generate(
        base_url=base_url,
        prompt="camera smoothly pans forward",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=7,
        first_frame=first,
        last_frame_image=last,
        output_dir=str(tmp_path),
        poll_interval=0.02,
    )
    i2v_body = state.requests_log[-1]["body"]
    assert i2v_body["task"] == "img2video"
    assert len(i2v_body["conditions"]) == 2
    assert i2v_body["conditions"][0]["role"] == "keyframe"
    assert i2v_body["conditions"][0]["frame_index"] == 0
    assert i2v_body["conditions"][0]["uri"].startswith("data:image/png;base64,")
    assert i2v_body["conditions"][1]["frame_index"] == -1
    decoded_first = b64_image_to_tensor(i2v_body["conditions"][0]["uri"])
    assert decoded_first.shape == (1, 32, 48, 3)
    assert float(decoded_first[0, 0, 0, 0]) > 0.99

    r2v = AXMiniMaxRef2Video()
    r2v.generate(
        ref_image_1=first,
        ref_image_2=last,
        ref_image_3=_make_dummy_image(32, 48, (0.0, 1.0, 0.0)),
        base_url=base_url,
        prompt="character enters coffee shop",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=9,
        output_dir=str(tmp_path),
        poll_interval=0.02,
    )
    r2v_body = state.requests_log[-1]["body"]
    assert r2v_body["task"] == "ref2video"
    assert len(r2v_body["conditions"]) == 3
    for cond in r2v_body["conditions"]:
        assert cond["type"] == "image"
        assert cond["role"] == "reference"
        assert cond["uri"].startswith("data:image/png;base64,")

    # Ref2VA with mixed image + reference_video_path + reference_audio_path
    ref_wav = tmp_path / "ref_audio.wav"
    with wave.open(str(ref_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(32000)
        wf.writeframes(np.zeros((3200, 2), dtype=np.int16).tobytes())

    r2v.generate(
        ref_image_1=first,
        reference_video_path=str(SAMPLE_MP4),
        reference_audio_path=str(ref_wav),
        reference_video_include_audio=False,
        base_url=base_url,
        prompt="<Picture 1> moves like <Video 1> with sound <Audio 1>",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=12,
        output_dir=str(tmp_path),
        poll_interval=0.02,
    )
    mixed_body = state.requests_log[-1]["body"]
    assert mixed_body["task"] == "ref2video"
    assert len(mixed_body["conditions"]) == 3
    assert mixed_body["conditions"][0]["type"] == "image"
    assert mixed_body["conditions"][1]["type"] == "video"
    assert mixed_body["conditions"][1]["role"] == "reference"
    assert mixed_body["conditions"][1]["include_audio"] is False
    assert mixed_body["conditions"][1]["uri"].startswith("data:video/mp4;base64,")
    assert mixed_body["conditions"][2]["type"] == "audio"
    assert mixed_body["conditions"][2]["role"] == "reference"
    assert mixed_body["conditions"][2]["uri"].startswith("data:audio/wav;base64,")

    # Ref2VA video-only (no ref_image_1) with server-local path passthrough
    r2v.generate(
        reference_video_path="/srv/models/test_inputs/white_model_orbit_3s.mp4",
        base_url=base_url,
        prompt="Follow <Video 1> camera orbit",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=13,
        output_dir=str(tmp_path),
        poll_interval=0.02,
    )
    vid_only = state.requests_log[-1]["body"]
    assert len(vid_only["conditions"]) == 1
    assert vid_only["conditions"][0]["type"] == "video"
    assert vid_only["conditions"][0]["uri"] == "/srv/models/test_inputs/white_model_orbit_3s.mp4"
    assert vid_only["conditions"][0]["include_audio"] is True

    # Validation: reject >3 video conditions or unknown condition type
    with pytest.raises(AXValidationError, match="at most 3 reference video"):
        validate_video_request(
            task="ref2video",
            prompt="too many videos",
            conditions=[{"type": "video", "role": "reference", "uri": f"v{i}.mp4"} for i in range(4)],
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=3,
            steps=4,
        )
    with pytest.raises(AXValidationError, match="Unsupported ref2video condition type"):
        validate_video_request(
            task="ref2video",
            prompt="bad cond",
            conditions=[{"type": "depth", "role": "reference", "uri": "x"}],
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=3,
            steps=4,
        )


def test_image_gen_node(mock_server):
    base_url, state = mock_server
    node = AXMiniMaxImageGen()
    image, info_json = node.generate(
        base_url=base_url,
        prompt="cinematic cyberpunk portrait",
        size="128x96",
        steps=4,
        refine_steps=2,
        seed=11,
        model="minimax-h3-image",
        timeout_seconds=30.0,
    )
    body = state.requests_log[-1]["body"]
    assert body["size"] == "128x96"
    assert body["response_format"] == "b64_json"
    assert body["steps"] == 4
    assert body["refine_steps"] == 2
    assert body["seed"] == 11
    assert body["model"] == "minimax-h3-image"

    assert image.shape == (1, 96, 128, 3)
    assert image.dtype == torch.float32
    info = json.loads(info_json)
    assert info[0]["size"] == "128x96"


def test_extract_frame_batch_and_video():
    extractor = AXVideoExtractFrame()

    # From IMAGE batch
    batch = torch.stack(
        [
            _make_dummy_image(16, 16, (0.1, 0.0, 0.0))[0],
            _make_dummy_image(16, 16, (0.5, 0.0, 0.0))[0],
            _make_dummy_image(16, 16, (0.9, 0.0, 0.0))[0],
        ],
        dim=0,
    )
    assert torch.allclose(extractor.extract_frame(mode="first", images=batch)[0], batch[0:1])
    assert torch.allclose(extractor.extract_frame(mode="last", images=batch)[0], batch[2:3])
    assert torch.allclose(
        extractor.extract_frame(mode="index", frame_index=1, images=batch)[0], batch[1:2]
    )
    assert torch.allclose(
        extractor.extract_frame(mode="index", frame_index=-2, images=batch)[0], batch[1:2]
    )

    # From real MP4 video_path: verify exact bit-for-bit match against full decode
    full_frames = decode_video_frames(str(SAMPLE_MP4))
    first_f = extractor.extract_frame(mode="first", video_path=str(SAMPLE_MP4))[0]
    last_f = extractor.extract_frame(mode="last", video_path=str(SAMPLE_MP4))[0]
    idx_f = extractor.extract_frame(mode="index", frame_index=10, video_path=str(SAMPLE_MP4))[0]

    assert first_f.shape == (1, 480, 864, 3)
    assert torch.equal(first_f, full_frames[0:1])
    assert torch.equal(last_f, full_frames[-1:])
    assert torch.equal(idx_f, full_frames[10:11])


def test_video_concat_real_mp4_and_bgm(tmp_path):
    concat_node = AXVideoConcat()

    # 1. Concat two real MP4 clips -> ~6.08s, 864x480, 24fps, 32kHz stereo AAC
    out1 = concat_node.concat(
        target_width=0,
        target_height=0,
        target_fps=24,
        filename_prefix="drama_2shots",
        video_1=str(SAMPLE_MP4),
        video_2=str(SAMPLE_MP4),
        output_dir=str(tmp_path),
    )
    out_path1, last_frame1 = out1["result"]
    assert os.path.isfile(out_path1)
    assert out1["ui"]["video_path"] == [out_path1]
    assert last_frame1.shape == (1, 480, 864, 3)

    meta1 = probe_video(out_path1)
    assert meta1["width"] == 864
    assert meta1["height"] == 480
    assert abs(meta1["fps"] - 24.0) < 0.1
    assert meta1["has_audio"] is True
    assert meta1["audio_sample_rate"] == 32000
    assert meta1["audio_channels"] == 2
    assert 5.8 <= meta1["duration"] <= 6.3

    # 2. Create a 1-second silent video + synthetic WAV BGM, test mixed resolution & BGM mixing
    silent_clip = tmp_path / "silent_320x240.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=24:d=1.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(silent_clip),
        ],
        check=True,
    )

    bgm_wav = tmp_path / "bgm.wav"
    sr = 32000
    t_axis = np.linspace(0.0, 1.0, sr, endpoint=False)
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t_axis) * 32767.0).astype(np.int16)
    stereo = np.stack([tone, tone], axis=1)
    with wave.open(str(bgm_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    out2 = concat_node.concat(
        target_width=640,
        target_height=360,
        target_fps=24,
        filename_prefix="drama_bgm",
        video_1=str(SAMPLE_MP4),
        extra_video_paths=f"\n{silent_clip}\n",
        bgm_path=str(bgm_wav),
        bgm_volume=0.3,
        output_dir=str(tmp_path),
    )
    out_path2, last_frame2 = out2["result"]
    assert os.path.isfile(out_path2)
    assert last_frame2.shape == (1, 360, 640, 3)

    meta2 = probe_video(out_path2)
    assert meta2["width"] == 640
    assert meta2["height"] == 360
    assert abs(meta2["fps"] - 24.0) < 0.1
    assert meta2["has_audio"] is True
    assert meta2["audio_sample_rate"] == 32000
    assert meta2["audio_channels"] == 2
    assert 3.8 <= meta2["duration"] <= 4.3


def test_media_image_encoding_edge_cases():
    # Grayscale (C=1) and RGBA (C=4) and 3D tensor
    gray = torch.full((1, 16, 16, 1), 0.5, dtype=torch.float32)
    uri_g = tensor_to_png_data_uri(gray)
    dec_g = b64_image_to_tensor(uri_g)
    assert dec_g.shape == (1, 16, 16, 3)

    rgba = torch.full((16, 20, 4), 0.25, dtype=torch.float32)
    uri_a = tensor_to_png_data_uri(rgba)
    dec_a = b64_image_to_tensor(uri_a)
    assert dec_a.shape == (1, 16, 20, 3)


def test_comfyui_runtime_hooks_progress_output_dir_and_interrupt(mock_server, tmp_path, monkeypatch):
    """Verify folder_paths, comfy.utils.ProgressBar, and comfy.model_management interrupt integration."""
    import types

    base_url, state = mock_server
    progress_events: List[tuple] = []

    class FakeProgressBar:
        def __init__(self, total: int) -> None:
            self.total = total

        def update_absolute(self, value: int, total: Optional[int] = None) -> None:
            progress_events.append((value, total if total is not None else self.total))

    class FakeInterruptException(Exception):
        pass

    interrupt_flag = {"set": False, "polls": 0}

    def fake_processing_interrupted() -> bool:
        interrupt_flag["polls"] += 1
        return interrupt_flag["set"]

    def fake_throw_if_interrupted() -> None:
        if interrupt_flag["set"]:
            raise FakeInterruptException("ComfyUI user cancelled")

    fake_folder_paths = types.ModuleType("folder_paths")
    fake_folder_paths.get_output_directory = lambda: str(tmp_path / "comfy_out")

    fake_comfy = types.ModuleType("comfy")
    fake_comfy_utils = types.ModuleType("comfy.utils")
    fake_comfy_utils.ProgressBar = FakeProgressBar
    fake_comfy_mm = types.ModuleType("comfy.model_management")
    fake_comfy_mm.processing_interrupted = fake_processing_interrupted
    fake_comfy_mm.throw_exception_if_processing_interrupted = fake_throw_if_interrupted
    fake_comfy.utils = fake_comfy_utils
    fake_comfy.model_management = fake_comfy_mm

    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder_paths)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.utils", fake_comfy_utils)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_comfy_mm)

    # 1. Normal completion uses folder_paths output dir and updates ProgressBar
    node = AXMiniMaxText2Video()
    _, _, _, video_path, _ = node.generate(
        base_url=base_url,
        prompt="progress and folder_paths test",
        short_edge=480,
        aspect_ratio="16:9",
        duration_seconds=3,
        steps=4,
        seed=5,
        output_dir="",
        poll_interval=0.02,
    )
    assert str(tmp_path / "comfy_out" / "ax_minimax_h3") in video_path
    assert os.path.isfile(video_path)
    assert (50, 100) in progress_events
    assert (100, 100) in progress_events

    # 2. ComfyUI interrupt cancels remote job and rethrows ComfyUI InterruptProcessingException
    state.next_job_behavior = "hang"
    interrupt_flag["set"] = True
    with pytest.raises(FakeInterruptException):
        node.generate(
            base_url=base_url,
            prompt="interrupt inside comfy",
            short_edge=480,
            aspect_ratio="16:9",
            duration_seconds=3,
            steps=4,
            seed=6,
            output_dir="",
            poll_interval=0.02,
        )
    assert len(state.cancelled_jobs) >= 1


def test_is_changed_and_node_edge_cases(tmp_path):
    import math

    assert math.isnan(AXMiniMaxHealthCheck.IS_CHANGED())
    assert math.isnan(AXMiniMaxText2Video.IS_CHANGED(seed=-1))
    assert AXMiniMaxText2Video.IS_CHANGED(seed=42) == ""
    assert math.isnan(AXMiniMaxImg2Video.IS_CHANGED(seed=-1))
    assert AXMiniMaxImg2Video.IS_CHANGED(seed=0) == ""
    assert math.isnan(AXMiniMaxRef2Video.IS_CHANGED(seed=-1))
    assert math.isnan(AXMiniMaxImageGen.IS_CHANGED(seed=-1))
    assert AXMiniMaxImageGen.IS_CHANGED(seed=7) == ""

    # AXVideoExtractFrame missing inputs & out-of-range index
    extractor = AXVideoExtractFrame()
    with pytest.raises(ValueError, match="requires either"):
        extractor.extract_frame(mode="last")
    with pytest.raises(ValueError, match="out of range"):
        extractor.extract_frame(mode="index", frame_index=99, images=_make_dummy_image(8, 8))

    # AXVideoConcat errors on 0 clips, succeeds on 1 clip
    concat = AXVideoConcat()
    with pytest.raises(ValueError, match="at least one video path"):
        concat.concat(output_dir=str(tmp_path))

    single = concat.concat(
        video_1=str(SAMPLE_MP4),
        filename_prefix="single_shot",
        output_dir=str(tmp_path),
    )
    out_path, last_frame = single["result"]
    assert os.path.isfile(out_path)
    assert last_frame.shape == (1, 480, 864, 3)


def test_video_concat_trim_start_and_audio_fade(tmp_path):
    """Verify trim_start_s trims H3 lead-in cleanly and audio_fade_s produces clean stereo AAC."""
    concat = AXVideoConcat()

    # Baseline untrimmed 2-clip concat
    base_res = concat.concat(
        video_1=str(SAMPLE_MP4),
        video_2=str(SAMPLE_MP4),
        filename_prefix="base_2clips",
        output_dir=str(tmp_path),
        trim_start_s=0.0,
        audio_fade_s=0.0,
    )
    base_meta = probe_video(base_res["result"][0])

    # Trimmed + audio faded 2-clip concat (0.12s trimmed per clip => ~0.24s shorter)
    trimmed_res = concat.concat(
        video_1=str(SAMPLE_MP4),
        video_2=str(SAMPLE_MP4),
        filename_prefix="trim_fade_2clips",
        output_dir=str(tmp_path),
        trim_start_s=0.12,
        audio_fade_s=0.04,
    )
    trimmed_path, last_frame = trimmed_res["result"]
    assert os.path.isfile(trimmed_path)
    assert last_frame.shape == (1, 480, 864, 3)

    trimmed_meta = probe_video(trimmed_path)
    assert trimmed_meta["width"] == 864
    assert trimmed_meta["height"] == 480
    assert abs(trimmed_meta["fps"] - 24.0) < 0.1
    assert trimmed_meta["has_audio"] is True
    assert trimmed_meta["audio_sample_rate"] == 32000
    assert trimmed_meta["audio_channels"] == 2
    delta = base_meta["duration"] - trimmed_meta["duration"]
    assert 0.18 <= delta <= 0.34, f"Expected ~0.24s duration reduction, got delta={delta:.3f}s"

    # Full decode integrity check via ffmpeg -f null
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", trimmed_path, "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dec.returncode == 0 and dec.stderr.strip() == ""

    # Short clip (<= trim_start_s + 0.5) safely skips trim instead of failing
    short_clip = tmp_path / "short_04s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=320x180:r=24:d=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(short_clip),
        ],
        check=True,
    )
    short_res = concat.concat(
        video_1=str(short_clip),
        filename_prefix="short_skip_trim",
        output_dir=str(tmp_path),
        trim_start_s=0.12,
        audio_fade_s=0.04,
    )
    short_meta = probe_video(short_res["result"][0])
    assert short_meta["duration"] >= 0.35

