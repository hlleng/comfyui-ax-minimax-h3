"""Shared pytest helpers for portable offline/CI test runs."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path


def ensure_sample_mp4() -> Path:
    """Return a real 73-frame 864x480@24fps H.264 + 32kHz stereo AAC sample MP4.

    Uses ``AX_TEST_SAMPLE_MP4`` when set and present; otherwise generates a
    deterministic synthetic clip once per temporary directory via ``ffmpeg``.
    """
    env_path = os.environ.get("AX_TEST_SAMPLE_MP4")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    cache_path = Path(tempfile.gettempdir()) / "comfyui_ax_minimax_h3_sample_864x480_73f_v3.mp4"
    if cache_path.is_file() and cache_path.stat().st_size > 1024:
        return cache_path

    tmp_vid = cache_path.with_suffix(".tmp.vid.mp4")
    tmp_out = cache_path.with_suffix(".tmp.mp4")
    tmp_wav = cache_path.with_suffix(".tmp.wav")
    # 73 frames @ 24 fps = 3.0416667 s; 97,600 stereo samples @ 32 kHz = 3.05 s
    import wave
    import numpy as np

    sr = 32000
    n_samples = 97600
    t = np.linspace(0.0, n_samples / float(sr), n_samples, endpoint=False)
    tone = (0.15 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    stereo = np.stack([tone, tone], axis=1)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=864x480:rate=24:duration=4.0",
            "-frames:v",
            "73",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(tmp_vid),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_vid),
            "-i",
            str(tmp_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)
    tmp_out.replace(cache_path)
    return cache_path
