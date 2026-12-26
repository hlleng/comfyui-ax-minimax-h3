"""Comprehensive tests for AXMiniMaxMultiSeedGacha, scoring.py, contact sheets,
hero re-rendering, batch multi-seed hook, and VLM judge fallback.
"""

from __future__ import annotations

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
from PIL import Image, ImageFilter

PLUGIN_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from conftest import ensure_sample_mp4  # noqa: E402

SAMPLE_MP4 = ensure_sample_mp4()

if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from nodes import AXMiniMaxMultiSeedGacha  # noqa: E402
from scoring import (  # noqa: E402
    build_contact_sheet,
    compute_anchor_score,
    compute_artifact_score,
    compute_motion_score,
    compute_sharpness_score,
    score_video_candidate,
)


def _encode_synthetic_mp4(
    frames_u8: List[np.ndarray],
    out_path: Path,
    *,
    fps: int = 24,
    with_audio: bool = True,
    clip_audio: bool = False,
) -> Path:
    """Encode an RGB uint8 frame list into a real H.264 (+ optional 32kHz stereo AAC) MP4 via ffmpeg."""
    h, w, _ = frames_u8[0].shape
    raw_video = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames_u8)
    dur = len(frames_u8) / float(fps)

    if with_audio:
        wav_path = out_path.with_suffix(".wav")
        sr = 32000
        n_samples = max(1, int(round(dur * sr)))
        t = np.linspace(0.0, dur, n_samples, endpoint=False)
        amp = 1.5 if clip_audio else 0.15
        sig = np.clip(amp * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0)
        pcm = np.rint(sig * 32767.0).astype(np.int16)
        stereo = np.stack([pcm, pcm], axis=1)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(stereo.tobytes())
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-c:a",
            "aac",
            "-ar",
            str(sr),
            "-ac",
            "2",
            "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, input=raw_video, check=True)
        wav_path.unlink(missing_ok=True)
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(out_path),
        ]
        subprocess.run(cmd, input=raw_video, check=True)
    return out_path


def _make_crisp_textured_frame(w: int = 320, h: int = 180, shift: int = 0) -> np.ndarray:
    """Create a realistic, sharp, moderate-contrast textured scene with smooth camera pan."""
    yy, xx = np.mgrid[0:h, 0:w]
    xs = (xx + shift) % w
    # Layered natural-palette architecture + fine texture (muted steel-blue & warm grey)
    r = 65 + 35 * np.sin(xs * 0.06) + 22 * np.cos(yy * 0.09) + 20 * (((xs // 12 + yy // 12) % 2) * 2 - 1)
    g = 75 + 30 * np.sin(xs * 0.05 + 0.5) + 20 * np.cos(yy * 0.08) + 18 * (((xs // 8) % 2) * 2 - 1)
    b = 90 + 30 * np.cos(xs * 0.04) + 18 * np.sin(yy * 0.07) + 16 * (((yy // 8) % 2) * 2 - 1)
    img = np.stack([r, g, b], axis=-1)
    return np.clip(img, 18, 225).astype(np.uint8)


def _make_synthetic_takes(tmp_path: Path) -> Dict[str, Any]:
    """Generate 4 distinct synthetic MP4 takes to test objective discrimination:
    - crisp_good: sharp, smooth natural pan, clean muted palette, clean stereo audio, matches anchor
    - frozen_bad: completely static identical frames (motion_score ~ 0)
    - blurry_bad: heavy Gaussian blur (sharpness_score low)
    - neon_artifact_bad: dark background with bright garish magenta/cyan color-spot blotches (artifact_score low)
    """
    n_frames = 24  # 1s @ 24fps
    crisp_frames = [_make_crisp_textured_frame(shift=i * 3) for i in range(n_frames)]
    anchor_tensor = torch.from_numpy(crisp_frames[0].astype(np.float32) / 255.0).unsqueeze(0)

    # Frozen take: exact same frame repeated
    frozen_frames = [crisp_frames[0].copy() for _ in range(n_frames)]

    # Blurry take: heavy Gaussian blur
    blurry_frames = [
        np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(radius=9)), dtype=np.uint8)
        for f in crisp_frames
    ]

    # Neon color-spot artifact take: dark moody scene contaminated with garish saturated neon blotches
    neon_frames = []
    for i, f in enumerate(crisp_frames):
        nf = (f.astype(np.float32) * 0.30).astype(np.uint8)
        # Stamp garish localized magenta / cyan / neon-green artifact blotches
        for bx, by, col in (
            (40 + i, 40, (255, 0, 255)),
            (130, 75, (0, 255, 255)),
            (220 - i, 100, (255, 0, 220)),
            (90, 120, (0, 255, 40)),
            (250, 45, (255, 10, 0)),
        ):
            nf[by : by + 34, bx : bx + 34] = col
        neon_frames.append(nf)

    return {
        "anchor": anchor_tensor,
        "crisp_good": _encode_synthetic_mp4(crisp_frames, tmp_path / "crisp_good.mp4", with_audio=True),
        "frozen_bad": _encode_synthetic_mp4(frozen_frames, tmp_path / "frozen_bad.mp4", with_audio=True),
        "blurry_bad": _encode_synthetic_mp4(blurry_frames, tmp_path / "blurry_bad.mp4", with_audio=True),
        "neon_artifact_bad": _encode_synthetic_mp4(
            neon_frames, tmp_path / "neon_artifact_bad.mp4", with_audio=True
        ),
    }


def test_objective_scorer_discriminates_defective_takes(tmp_path):
    """Prove crisp natural take outscores blurry, frozen, and neon color-spot takes cleanly."""
    takes = _make_synthetic_takes(tmp_path)
    anchor = takes["anchor"]

    sc_good = score_video_candidate(str(takes["crisp_good"]), anchor_image=anchor)
    sc_frozen = score_video_candidate(str(takes["frozen_bad"]), anchor_image=anchor)
    sc_blurry = score_video_candidate(str(takes["blurry_bad"]), anchor_image=anchor)
    sc_neon = score_video_candidate(str(takes["neon_artifact_bad"]), anchor_image=anchor)

    # Specific sub-score checks
    assert sc_good["anchor_score"] > 0.85
    assert sc_good["motion_score"] > 0.70
    assert sc_frozen["motion_score"] < 0.15

    assert sc_good["sharpness_score"] > 0.70
    assert sc_blurry["sharpness_score"] < sc_good["sharpness_score"] - 0.30

    assert sc_good["artifact_score"] > 0.85
    assert sc_neon["artifact_score"] < sc_good["artifact_score"] - 0.30

    assert sc_good["audio_score"] > 0.85

    # Overall composite score: crisp_good strictly beats every defective take
    assert sc_good["total_score"] > sc_frozen["total_score"] + 0.10
    assert sc_good["total_score"] > sc_blurry["total_score"] + 0.10
    assert sc_good["total_score"] > sc_neon["total_score"] + 0.15

    # Contact sheet builds cleanly with expected [1, H, W, 3] float32 shape
    cands = [
        {"seed": 42, "scores": sc_frozen, "preview_frames": sc_frozen["preview_frames"]},
        {"seed": 43, "scores": sc_good, "preview_frames": sc_good["preview_frames"]},
        {"seed": 44, "scores": sc_blurry, "preview_frames": sc_blurry["preview_frames"]},
        {"seed": 45, "scores": sc_neon, "preview_frames": sc_neon["preview_frames"]},
    ]
    sheet = build_contact_sheet(cands, best_index=1, thumb_width=240)
    assert isinstance(sheet, torch.Tensor)
    assert sheet.dtype == torch.float32
    assert sheet.ndim == 4 and sheet.shape[0] == 1 and sheet.shape[3] == 3
    assert sheet.shape[1] > 400 and sheet.shape[2] > 700


def _start_mock_gacha_server(
    seed_to_bytes: Dict[int, bytes],
    *,
    default_bytes: bytes,
    advertise_multi_seed: bool = False,
    advertise_stop_step: bool = False,
    advertise_seed_modes: Optional[List[str]] = None,
    batch_format: str = "data",  # "data" (locked #71 contract) | "jobs" (legacy)
    hang_batch: bool = False,
    vlm_choice_1based: Optional[int] = None,
    vlm_should_fail: bool = False,
):
    state: Dict[str, Any] = {
        "jobs": {},
        "counter": 0,
        "video_requests": [],
        "vlm_requests": [],
        "cancelled_ids": [],
    }
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                payload: Dict[str, Any] = {
                    "status": "ok",
                    "arch": "minimax-h3-video",
                    "tasks": ["txt2video", "img2video", "ref2video"],
                }
                if advertise_multi_seed:
                    payload["multi_seed"] = True
                if advertise_stop_step:
                    payload["stop_step"] = True
                    payload["embedding_cache"] = True
                if advertise_seed_modes is not None:
                    payload["seed_modes"] = advertise_seed_modes
                self._send_json(200, payload)
                return
            if self.path.startswith("/v1/videos/") and self.path.endswith("/content"):
                jid = self.path[len("/v1/videos/") : -len("/content")]
                with lock:
                    j = state["jobs"].get(jid)
                if not j:
                    self._send_json(404, {"error": "not found"})
                    return
                data = seed_to_bytes.get(int(j["seed"]), default_bytes)
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path.startswith("/v1/videos/"):
                jid = self.path[len("/v1/videos/") :]
                with lock:
                    j = state["jobs"].get(jid)
                if not j:
                    self._send_json(404, {"error": "not found"})
                    return
                self._send_json(200, j)
                return
            self._send_json(404, {"error": self.path})

        def do_DELETE(self) -> None:  # noqa: N802
            if self.path.startswith("/v1/jobs/"):
                tid = self.path[len("/v1/jobs/") :]
                with lock:
                    state["cancelled_ids"].append(tid)
                    for j in state["jobs"].values():
                        if j["id"] == tid or j.get("batch_id") == tid:
                            j["status"] = "cancelled"
                self._send_json(200, {"id": tid, "status": "cancelled"})
                return
            self._send_json(404, {"error": self.path})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/v1/videos":
                with lock:
                    state["video_requests"].append(body)
                    if "seeds" in body and isinstance(body["seeds"], list):
                        batch_id = f"batch_{state['counter'] + 1:03d}"
                        jobs_out = []
                        for bidx, s in enumerate(body["seeds"]):
                            state["counter"] += 1
                            jid = f"bjob_{state['counter']:03d}"
                            job_rec = {
                                "id": jid,
                                "batch_id": batch_id,
                                "batch_index": bidx,
                                "status": "in_progress" if hang_batch else "completed",
                                "progress": 25 if hang_batch else 100,
                                "seed": int(s),
                                "url": f"/v1/videos/{jid}/content",
                                "filename": f"{jid}.mp4",
                                "content_type": "video/mp4",
                            }
                            state["jobs"][jid] = job_rec
                            jobs_out.append(
                                {
                                    "id": jid,
                                    "seed": int(s),
                                    "batch_id": batch_id,
                                    "batch_index": bidx,
                                    "status": "queued",
                                    "progress": 0,
                                }
                            )
                        if batch_format == "data":
                            self._send_json(
                                202,
                                {"object": "list", "batch_id": batch_id, "data": jobs_out},
                            )
                        else:
                            self._send_json(202, {"jobs": jobs_out})
                        return

                    state["counter"] += 1
                    jid = f"job_{state['counter']:03d}"
                    seed_val = int(body.get("seed", 42))
                    state["jobs"][jid] = {
                        "id": jid,
                        "status": "completed",
                        "progress": 100,
                        "seed": seed_val,
                        "url": f"/v1/videos/{jid}/content",
                        "filename": f"{jid}.mp4",
                        "content_type": "video/mp4",
                    }
                self._send_json(202, {"id": jid, "status": "queued", "progress": 0, "seed": seed_val})
                return

            if self.path in ("/v1/chat/completions", "/chat/completions"):
                with lock:
                    state["vlm_requests"].append(body)
                if vlm_should_fail:
                    self._send_json(503, {"error": "VLM backend temporarily unavailable"})
                    return
                choice = vlm_choice_1based if vlm_choice_1based is not None else 1
                self._send_json(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"best_index": choice, "reason": f"Candidate #{choice} looks sharpest"}
                                    )
                                }
                            }
                        ]
                    },
                )
                return

            self._send_json(404, {"error": self.path})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_gacha_sequential_auto_select_and_hero_rerender(tmp_path):
    """Test sequential 4-seed gacha selecting the crisp winner + optional hero re-render."""
    takes = _make_synthetic_takes(tmp_path)
    hero_bytes = SAMPLE_MP4.read_bytes()

    # Seed 42=frozen, 43=blurry, 44=crisp_good (should WIN!), 45=neon_artifact
    draft_map = {
        42: takes["frozen_bad"].read_bytes(),
        43: takes["blurry_bad"].read_bytes(),
        44: takes["crisp_good"].read_bytes(),
        45: takes["neon_artifact_bad"].read_bytes(),
    }
    draft_srv, draft_url, draft_state = _start_mock_gacha_server(
        draft_map, default_bytes=takes["crisp_good"].read_bytes(), advertise_multi_seed=False
    )
    hero_srv, hero_url, hero_state = _start_mock_gacha_server(
        {44: hero_bytes}, default_bytes=hero_bytes, advertise_multi_seed=False
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        (
            best_images,
            best_last_frame,
            best_audio,
            best_video_path,
            best_seed,
            contact_sheet,
            scores_json,
        ) = node.run_gacha(
            base_url=draft_url,
            task="img2video",
            prompt="cinematic camera push in on wet steel wall",
            num_candidates=4,
            base_seed=42,
            seed_step=1,
            draft_short_edge=360,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="auto_score",
            first_frame=takes["anchor"],
            hero_rerender=True,
            hero_base_url=hero_url,
            hero_short_edge=768,
            hero_aspect_ratio="16:9",
            hero_duration=3,
            output_dir=str(tmp_path / "out"),
            poll_interval=0.02,
        )

        # Winner MUST be seed 44 (crisp_good)
        assert best_seed == 44
        assert len(draft_state["video_requests"]) == 4
        assert [r["seed"] for r in draft_state["video_requests"]] == [42, 43, 44, 45]
        assert all(r["target"]["short_edge"] == 360 for r in draft_state["video_requests"])

        # Hero server received 1 re-render request with winning seed=44 at 768p
        assert len(hero_state["video_requests"]) == 1
        hero_req = hero_state["video_requests"][0]
        assert hero_req["seed"] == 44
        assert hero_req["target"] == {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 3}

        # Returned tensors come from hero MP4 (real sample MP4: 73 frames, 864x480, 32kHz stereo)
        assert best_images.shape == (73, 480, 864, 3)
        assert best_last_frame.shape == (1, 480, 864, 3)
        assert best_audio["sample_rate"] == 32000
        assert best_audio["waveform"].shape[1] == 2
        assert os.path.isfile(best_video_path)
        assert "_hero_" in os.path.basename(best_video_path)

        # Contact sheet is a valid 4-row IMAGE tensor
        assert contact_sheet.ndim == 4 and contact_sheet.shape[0] == 1 and contact_sheet.shape[3] == 3

        meta = json.loads(scores_json)
        assert meta["execution_mode"] == "sequential"
        assert meta["best_seed"] == 44
        assert meta["best_index"] == 2
        assert meta["hero_rerender"]["enabled"] is True
        assert meta["hero_rerender"]["seed"] == 44
        assert len(meta["candidates"]) == 4
    finally:
        draft_srv.shutdown()
        draft_srv.server_close()
        hero_srv.shutdown()
        hero_srv.server_close()


def test_gacha_batch_hook_and_vlm_judge_with_fallback(tmp_path):
    """Test forward-compatible multi_seed batch hook, VLM judge selection, and VLM graceful fallback."""
    takes = _make_synthetic_takes(tmp_path)
    seed_map = {
        10: takes["frozen_bad"].read_bytes(),
        12: takes["crisp_good"].read_bytes(),
        14: takes["blurry_bad"].read_bytes(),
    }

    # 1. Server advertises multi_seed=True AND VLM picks candidate #3 (seed=14)
    srv_ok, url_ok, st_ok = _start_mock_gacha_server(
        seed_map,
        default_bytes=takes["crisp_good"].read_bytes(),
        advertise_multi_seed=True,
        vlm_choice_1based=3,
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        _, _, _, _, best_seed, _, scores_json = node.run_gacha(
            base_url=url_ok,
            task="txt2video",
            prompt="rainy perimeter wall at night",
            num_candidates=3,
            base_seed=10,
            seed_step=2,
            draft_short_edge=240,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="vlm_judge",
            vlm_base_url=url_ok,
            vlm_model="qwen-vl-max",
            vlm_api_key="test-key",
            output_dir=str(tmp_path / "batch_vlm"),
            poll_interval=0.02,
        )
        # Single batch POST /v1/videos with seeds=[10, 12, 14]
        assert len(st_ok["video_requests"]) == 1
        assert st_ok["video_requests"][0]["seeds"] == [10, 12, 14]
        assert len(st_ok["vlm_requests"]) == 1
        assert best_seed == 14
        meta = json.loads(scores_json)
        assert meta["execution_mode"] == "batch_jobs"
        assert meta["vlm_judge"]["used"] is True
        assert meta["vlm_judge"]["selected_seed"] == 14
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()

    # 2. VLM returns HTTP 503 -> must gracefully fall back to auto_score winner (seed=12, crisp_good)
    srv_fb, url_fb, _ = _start_mock_gacha_server(
        seed_map,
        default_bytes=takes["crisp_good"].read_bytes(),
        advertise_multi_seed=False,
        vlm_should_fail=True,
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        _, _, _, _, best_seed_fb, _, scores_json_fb = node.run_gacha(
            base_url=url_fb,
            task="txt2video",
            prompt="rainy perimeter wall at night",
            num_candidates=3,
            base_seed=10,
            seed_step=2,
            draft_short_edge=240,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="vlm_judge",
            vlm_base_url=url_fb,
            vlm_model="qwen-vl-max",
            output_dir=str(tmp_path / "vlm_fallback"),
            poll_interval=0.02,
        )
        assert best_seed_fb == 12  # crisp_good wins via auto_score fallback
        meta_fb = json.loads(scores_json_fb)
        assert meta_fb["vlm_judge"]["used"] is False
        assert meta_fb["vlm_judge"]["fallback"] == "auto_score"
        assert "503" in meta_fb["vlm_judge"]["fallback_reason"]
    finally:
        srv_fb.shutdown()
        srv_fb.server_close()


def test_gacha_stop_step_pyramid_and_batch_cancel(tmp_path):
    """Test patched-server stop_step, auto pyramid seed_mode, unpatched fallback, and batch cancellation."""
    from client import AXTimeoutError

    takes = _make_synthetic_takes(tmp_path)
    hero_bytes = SAMPLE_MP4.read_bytes()
    seed_map = {
        100: takes["frozen_bad"].read_bytes(),
        101: takes["crisp_good"].read_bytes(),
        102: takes["blurry_bad"].read_bytes(),
    }

    # 1. Patched server: native 768p 2-step batch gacha -> full 4-step 768p hero (same res -> seed_mode native omitted)
    srv_p, url_p, st_p = _start_mock_gacha_server(
        seed_map,
        default_bytes=hero_bytes,
        advertise_multi_seed=True,
        advertise_stop_step=True,
        advertise_seed_modes=["native", "pyramid"],
        batch_format="data",
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        _, _, _, _, best_seed, _, scores_json = node.run_gacha(
            base_url=url_p,
            task="txt2video",
            prompt="native 768p 2-step preview to 4-step hero",
            num_candidates=3,
            base_seed=100,
            seed_step=1,
            draft_short_edge=768,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="auto_score",
            draft_stop_step=2,
            seed_mode="auto",
            hero_rerender=True,
            hero_short_edge=768,
            hero_aspect_ratio="16:9",
            hero_duration=3,
            output_dir=str(tmp_path / "native768"),
            poll_interval=0.02,
        )
        assert best_seed == 101
        assert len(st_p["video_requests"]) == 2
        draft_req, hero_req = st_p["video_requests"]
        assert draft_req["seeds"] == [100, 101, 102]
        assert draft_req["stop_step"] == 2
        assert "seed_mode" not in draft_req  # same resolution -> native omitted
        assert "stop_step" not in hero_req  # full steps on hero
        assert "seed_mode" not in hero_req
        assert hero_req["seed"] == 101
        meta = json.loads(scores_json)
        assert meta["batch_id"] is not None
        assert meta["draft_config"]["stop_step"] == 2
        assert meta["draft_config"]["seed_mode"] == "native"
    finally:
        srv_p.shutdown()
        srv_p.server_close()

    # 2. Patched server cross-res 360p -> 768p with seed_mode="auto" -> sends seed_mode="pyramid" on BOTH draft & hero
    srv_pyr, url_pyr, st_pyr = _start_mock_gacha_server(
        seed_map,
        default_bytes=hero_bytes,
        advertise_multi_seed=True,
        advertise_stop_step=True,
        advertise_seed_modes=["native", "pyramid"],
        batch_format="data",
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        _, _, _, _, best_seed, _, scores_json = node.run_gacha(
            base_url=url_pyr,
            task="txt2video",
            prompt="cross-res pyramid gacha",
            num_candidates=3,
            base_seed=100,
            seed_step=1,
            draft_short_edge=360,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="auto_score",
            draft_stop_step=0,
            seed_mode="auto",
            hero_rerender=True,
            hero_short_edge=768,
            hero_aspect_ratio="16:9",
            hero_duration=3,
            output_dir=str(tmp_path / "pyramid"),
            poll_interval=0.02,
        )
        assert best_seed == 101
        draft_req, hero_req = st_pyr["video_requests"]
        assert draft_req["seed_mode"] == "pyramid"
        assert hero_req["seed_mode"] == "pyramid"
        assert "stop_step" not in draft_req
        meta = json.loads(scores_json)
        assert meta["draft_config"]["seed_mode"] == "pyramid"
        assert meta["hero_rerender"]["seed_mode"] == "pyramid"
    finally:
        srv_pyr.shutdown()
        srv_pyr.server_close()

    # 3. Unpatched server: draft_stop_step=2 and seed_mode="pyramid" are gracefully omitted (zero 400 breakage!)
    srv_old, url_old, st_old = _start_mock_gacha_server(
        seed_map,
        default_bytes=takes["crisp_good"].read_bytes(),
        advertise_multi_seed=False,
        advertise_stop_step=False,
        advertise_seed_modes=None,
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        _, _, _, _, best_seed, _, scores_json = node.run_gacha(
            base_url=url_old,
            task="txt2video",
            prompt="unpatched server compat test",
            num_candidates=2,
            base_seed=100,
            seed_step=1,
            draft_short_edge=360,
            draft_aspect_ratio="16:9",
            draft_duration=3,
            steps=4,
            selection_mode="auto_score",
            draft_stop_step=2,
            seed_mode="pyramid",
            hero_rerender=False,
            output_dir=str(tmp_path / "unpatched"),
            poll_interval=0.02,
        )
        assert best_seed == 101
        for req in st_old["video_requests"]:
            assert "stop_step" not in req
            assert "seed_mode" not in req
            assert "seeds" not in req
        meta = json.loads(scores_json)
        assert len(meta["compat_notes"]) >= 2
    finally:
        srv_old.shutdown()
        srv_old.server_close()

    # 4. Lockstep batch timeout cancels batch_id + sibling child jobs cleanly via DELETE /v1/jobs/{id}
    srv_hang, url_hang, st_hang = _start_mock_gacha_server(
        seed_map,
        default_bytes=hero_bytes,
        advertise_multi_seed=True,
        advertise_stop_step=True,
        batch_format="data",
        hang_batch=True,
    )
    try:
        node = AXMiniMaxMultiSeedGacha()
        with pytest.raises(AXTimeoutError):
            node.run_gacha(
                base_url=url_hang,
                task="txt2video",
                prompt="cancel hanging batch",
                num_candidates=3,
                base_seed=100,
                seed_step=1,
                draft_short_edge=360,
                draft_aspect_ratio="16:9",
                draft_duration=3,
                steps=4,
                selection_mode="auto_score",
                output_dir=str(tmp_path / "hang"),
                poll_interval=0.03,
                timeout_seconds=0.12,
            )
        assert any(cid.startswith("batch_") for cid in st_hang["cancelled_ids"])
        assert len(st_hang["cancelled_ids"]) >= 2
    finally:
        srv_hang.shutdown()
        srv_hang.server_close()
