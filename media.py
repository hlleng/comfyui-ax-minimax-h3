"""Media encoding, decoding, frame extraction, and ffmpeg concatenation helpers
for AXERA MiniMax-H3 ComfyUI nodes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover - fallback when torch is absent
    torch = None  # type: ignore


def _require_torch():
    if torch is None:
        raise ImportError(
            "PyTorch ('torch') is required for ComfyUI IMAGE/AUDIO tensor operations."
        )
    return torch


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Required media binary '{name}' was not found in PATH. Please install ffmpeg."
        )
    return path


def _parse_rate(rate_str: Optional[str]) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _ensure_even(value: int) -> int:
    value = max(2, int(value))
    return value if value % 2 == 0 else value + 1


def tensor_to_png_data_uri(image: Any, frame_index: int = 0) -> str:
    """Encode a ComfyUI IMAGE tensor ([B, H, W, C] float32 in 0..1) to a PNG data URI."""
    if torch is not None and isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    if arr.ndim == 4:
        if arr.shape[0] == 0:
            raise ValueError("Cannot encode empty IMAGE batch (B=0).")
        arr = arr[frame_index]
    elif arr.ndim != 3:
        raise ValueError(
            f"Expected IMAGE tensor with shape [B, H, W, C] or [H, W, C], got {arr.shape}."
        )

    if np.issubdtype(arr.dtype, np.floating):
        arr_u8 = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    channels = arr_u8.shape[-1]
    if channels == 1:
        arr_u8 = np.repeat(arr_u8, 3, axis=-1)
        pil_img = Image.fromarray(arr_u8, mode="RGB")
    elif channels == 3:
        pil_img = Image.fromarray(arr_u8, mode="RGB")
    elif channels == 4:
        pil_img = Image.fromarray(arr_u8, mode="RGBA").convert("RGB")
    else:
        raise ValueError(f"Unsupported channel count {channels} in IMAGE tensor.")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def file_to_data_uri(file_path: str, default_mime: str = "application/octet-stream") -> str:
    """Read a local media file and encode it as a base64 data URI."""
    if not file_path or not os.path.isfile(file_path):
        raise FileNotFoundError(f"Media file not found: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    mime = _MIME_BY_EXT.get(ext, default_mime)
    with open(file_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def media_path_to_condition_uri(path_or_uri: str, default_mime: str) -> str:
    """Resolve a local path to a data URI (for remote AX8860 servers), or pass URIs/server paths through."""
    cleaned = str(path_or_uri or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith(("data:", "file://")):
        return cleaned
    if os.path.isfile(cleaned):
        return file_to_data_uri(cleaned, default_mime=default_mime)
    return cleaned


def b64_image_to_tensor(b64_str: str):
    """Decode a base64-encoded PNG/JPEG (raw or data URI) to ComfyUI IMAGE [1, H, W, 3] float32."""
    t = _require_torch()
    text = (b64_str or "").strip()
    if "," in text and text.lower().startswith("data:"):
        text = text.split(",", 1)[1]
    raw = base64.b64decode(text)
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return t.from_numpy(arr.copy()).unsqueeze(0)


def probe_video(video_path: str) -> Dict[str, Any]:
    """Probe video/audio metadata via ffprobe."""
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffprobe = _require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for '{video_path}' (rc={proc.returncode}): {proc.stderr.strip()}"
        )

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream found in '{video_path}'.")
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(vstream["width"])
    height = int(vstream["height"])
    fps = _parse_rate(vstream.get("avg_frame_rate")) or _parse_rate(
        vstream.get("r_frame_rate")
    )
    if fps <= 0:
        fps = 24.0

    duration = 0.0
    for cand in (vstream.get("duration"), fmt.get("duration")):
        if cand is not None and cand != "N/A":
            try:
                duration = float(cand)
                if duration > 0:
                    break
            except ValueError:
                pass

    nb_frames: Optional[int] = None
    raw_nb = vstream.get("nb_frames")
    if raw_nb is not None and str(raw_nb).isdigit():
        nb_frames = int(raw_nb)

    if duration <= 0 and nb_frames and fps > 0:
        duration = nb_frames / fps

    audio_sample_rate: Optional[int] = None
    audio_channels: Optional[int] = None
    if astream is not None:
        if astream.get("sample_rate") and str(astream["sample_rate"]).isdigit():
            audio_sample_rate = int(astream["sample_rate"])
        if astream.get("channels") is not None:
            audio_channels = int(astream["channels"])

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "nb_frames": nb_frames,
        "has_audio": astream is not None,
        "audio_sample_rate": audio_sample_rate,
        "audio_channels": audio_channels,
        "raw": data,
    }


def _rgb24_bytes_to_tensor(raw: bytes, width: int, height: int):
    t = _require_torch()
    frame_bytes = width * height * 3
    if frame_bytes <= 0 or len(raw) < frame_bytes:
        raise RuntimeError("Decoded 0 video frames from ffmpeg output.")
    num_frames = len(raw) // frame_bytes
    usable = raw[: num_frames * frame_bytes]
    arr = np.frombuffer(usable, dtype=np.uint8).reshape(num_frames, height, width, 3)
    # Single float32 allocation via in-place division.
    return t.from_numpy(arr.copy()).to(dtype=t.float32).div_(255.0)


def decode_video_frames(video_path: str, max_frames: int = 0):
    """Decode video frames into ComfyUI IMAGE tensor [N, H, W, 3] float32 in 0..1."""
    meta = probe_video(video_path)
    width = meta["width"]
    height = meta["height"]
    ffmpeg = _require_tool("ffmpeg")

    cmd = [ffmpeg, "-v", "error", "-i", video_path]
    if max_frames and int(max_frames) > 0:
        cmd.extend(["-frames:v", str(int(max_frames))])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg video decode failed for '{video_path}' (rc={proc.returncode}): {stderr}"
        )
    return _rgb24_bytes_to_tensor(proc.stdout, width, height)


def extract_frame_from_tensor(images, mode: str = "last", frame_index: int = 0):
    """Extract a single [1, H, W, C] frame from a ComfyUI IMAGE tensor batch."""
    t = _require_torch()
    if not isinstance(images, t.Tensor):
        images = t.as_tensor(images)
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4 or images.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty IMAGE tensor [N, H, W, C], got shape {tuple(images.shape)}."
        )

    n = int(images.shape[0])
    mode_norm = str(mode or "last").lower()
    if mode_norm == "first":
        idx = 0
    elif mode_norm == "last":
        idx = n - 1
    elif mode_norm == "index":
        idx = int(frame_index)
        if idx < 0:
            idx = n + idx
        if not (0 <= idx < n):
            raise ValueError(
                f"frame_index={frame_index} is out of range for batch with {n} frame(s)."
            )
    else:
        raise ValueError(f"Unsupported extract mode '{mode}'. Expected 'first', 'last', or 'index'.")

    return images[idx : idx + 1].clone()


def extract_single_frame_from_video(
    video_path: str,
    mode: str = "last",
    frame_index: int = 0,
):
    """Extract a single frame [1, H, W, 3] float32 from a video file without decoding everything when possible."""
    meta = probe_video(video_path)
    width = meta["width"]
    height = meta["height"]
    frame_bytes = width * height * 3
    ffmpeg = _require_tool("ffmpeg")
    mode_norm = str(mode or "last").lower()

    if mode_norm == "first":
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            video_path,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and len(proc.stdout) >= frame_bytes:
            return _rgb24_bytes_to_tensor(proc.stdout[:frame_bytes], width, height)
        frames = decode_video_frames(video_path, max_frames=1)
        return frames[:1].clone()

    if mode_norm == "last" or (mode_norm == "index" and int(frame_index) == -1):
        # Fast tail decode: seek ~1s before EOF and take the final decoded frame.
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-sseof",
            "-1",
            "-i",
            video_path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and len(proc.stdout) >= frame_bytes:
            num_tail = len(proc.stdout) // frame_bytes
            start = (num_tail - 1) * frame_bytes
            return _rgb24_bytes_to_tensor(
                proc.stdout[start : start + frame_bytes], width, height
            )
        frames = decode_video_frames(video_path)
        return frames[-1:].clone()

    if mode_norm == "index":
        idx = int(frame_index)
        if idx < 0:
            if meta["nb_frames"] is not None:
                resolved = meta["nb_frames"] + idx
                if resolved < 0:
                    raise ValueError(
                        f"frame_index={frame_index} is out of range for video with {meta['nb_frames']} frame(s)."
                    )
                idx = resolved
            else:
                frames = decode_video_frames(video_path)
                return extract_frame_from_tensor(frames, mode="index", frame_index=frame_index)

        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            video_path,
            "-vf",
            f"select=eq(n\\,{idx})",
            "-vsync",
            "0",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg frame extract failed for '{video_path}' index={idx}: {stderr}"
            )
        if len(proc.stdout) < frame_bytes:
            nb_hint = f" (video has ~{meta['nb_frames']} frames)" if meta["nb_frames"] else ""
            raise ValueError(f"frame_index={frame_index} is out of range for '{video_path}'{nb_hint}.")
        return _rgb24_bytes_to_tensor(proc.stdout[:frame_bytes], width, height)

    raise ValueError(f"Unsupported extract mode '{mode}'. Expected 'first', 'last', or 'index'.")


def decode_video_audio(
    video_path: str,
    default_sample_rate: int = 32000,
    default_channels: int = 2,
) -> Dict[str, Any]:
    """Decode a video's audio track into ComfyUI AUDIO dict: {'waveform': [1, C, S], 'sample_rate': int}."""
    t = _require_torch()
    meta = probe_video(video_path)
    sr = meta["audio_sample_rate"] or int(default_sample_rate)
    channels = meta["audio_channels"] or int(default_channels)

    if not meta["has_audio"]:
        samples = max(1, int(round(max(meta["duration"], 0.0) * sr)))
        waveform = t.zeros((1, channels, samples), dtype=t.float32)
        return {"waveform": waveform, "sample_rate": sr}

    ffmpeg = _require_tool("ffmpeg")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        video_path,
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sr),
        "-ac",
        str(channels),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg audio decode failed for '{video_path}' (rc={proc.returncode}): {stderr}"
        )

    raw = proc.stdout
    bytes_per_frame = channels * 4
    num_samples = len(raw) // bytes_per_frame
    if num_samples <= 0:
        samples = max(1, int(round(max(meta["duration"], 0.0) * sr)))
        waveform = t.zeros((1, channels, samples), dtype=t.float32)
        return {"waveform": waveform, "sample_rate": sr}

    usable = raw[: num_samples * bytes_per_frame]
    arr = np.frombuffer(usable, dtype=np.float32).reshape(num_samples, channels)
    # Transpose to [C, S] and add batch dim -> [1, C, S].
    waveform = t.from_numpy(arr.T.copy()).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": sr}


def decode_video(video_path: str) -> Tuple[Any, Any, Dict[str, Any]]:
    """Decode video file into (images [N,H,W,3], last_frame [1,H,W,3], audio dict)."""
    images = decode_video_frames(video_path)
    last_frame = images[-1:].clone()
    audio = decode_video_audio(video_path)
    return images, last_frame, audio


def concat_videos(
    video_paths: Sequence[str],
    output_path: str,
    *,
    target_width: int = 0,
    target_height: int = 0,
    target_fps: int = 24,
    audio_sample_rate: int = 32000,
    bgm_path: str = "",
    bgm_volume: float = 0.25,
    trim_start_s: float = 0.0,
    audio_fade_s: float = 0.0,
) -> str:
    """Concatenate one or more videos with normalized resolution, 24fps H.264, 32kHz stereo AAC, optional lead trim/fade, and optional BGM."""
    cleaned_paths = [str(p).strip() for p in video_paths if str(p or "").strip()]
    if not cleaned_paths:
        raise ValueError("concat_videos requires at least one video path.")

    metas: List[Dict[str, Any]] = []
    for p in cleaned_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Input video does not exist: {p}")
        metas.append(probe_video(p))

    bgm_clean = str(bgm_path or "").strip()
    if bgm_clean and not os.path.isfile(bgm_clean):
        raise FileNotFoundError(f"BGM audio file does not exist: {bgm_clean}")

    first = metas[0]
    w = int(target_width or 0)
    h = int(target_height or 0)
    if w <= 0 and h <= 0:
        w, h = first["width"], first["height"]
    elif w <= 0:
        w = int(round(h * first["width"] / max(first["height"], 1)))
    elif h <= 0:
        h = int(round(w * first["height"] / max(first["width"], 1)))
    w = _ensure_even(w)
    h = _ensure_even(h)

    fps = int(target_fps) if int(target_fps or 0) > 0 else int(round(first["fps"] or 24))
    sr = int(audio_sample_rate) if int(audio_sample_rate or 0) > 0 else 32000

    ffmpeg = _require_tool("ffmpeg")
    cmd: List[str] = [ffmpeg, "-y", "-v", "error"]
    for p in cleaned_paths:
        cmd.extend(["-i", p])

    bgm_input_idx: Optional[int] = None
    if bgm_clean:
        bgm_input_idx = len(cleaned_paths)
        cmd.extend(["-stream_loop", "-1", "-i", bgm_clean])

    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    trim_val = max(0.0, float(trim_start_s or 0.0))
    fade_val = max(0.0, float(audio_fade_s or 0.0))

    for idx, meta in enumerate(metas):
        dur = float(meta["duration"] or 0.0)
        do_trim = trim_val > 0.0 and dur > (trim_val + 0.5)
        eff_dur = max(dur - trim_val, 1.0 / max(fps, 1)) if do_trim else max(dur, 1.0 / max(fps, 1))

        v_chain = (
            f"[{idx}:v]"
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,fps={fps},format=yuv420p"
        )
        if do_trim:
            v_chain += f",trim=start={trim_val:.4f}"
        v_chain += f",setpts=PTS-STARTPTS[v{idx}]"
        filter_parts.append(v_chain)

        fade_eff = min(fade_val, eff_dur * 0.4) if fade_val > 0.0 else 0.0
        fade_suffix = ""
        if fade_eff > 0.0 and eff_dur > fade_eff * 2.0:
            fade_out_st = max(0.0, eff_dur - fade_eff)
            fade_suffix = (
                f",afade=t=in:st=0:d={fade_eff:.4f},"
                f"afade=t=out:st={fade_out_st:.4f}:d={fade_eff:.4f}"
            )

        if meta["has_audio"]:
            a_chain = (
                f"[{idx}:a]"
                f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,"
                f"aresample={sr}:async=1:first_pts=0"
            )
            if do_trim:
                a_chain += f",atrim=start={trim_val:.4f}"
            a_chain += f",asetpts=PTS-STARTPTS{fade_suffix}[a{idx}]"
            filter_parts.append(a_chain)
        else:
            filter_parts.append(
                f"anullsrc=r={sr}:cl=stereo,atrim=duration={eff_dur:.6f},asetpts=PTS-STARTPTS[a{idx}]"
            )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    n = len(cleaned_paths)
    if n == 1:
        v_final = "[v0]"
        a_cat = "[a0]"
    else:
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vcat][acat]"
        )
        v_final = "[vcat]"
        a_cat = "[acat]"

    if bgm_input_idx is not None:
        vol = max(0.0, float(bgm_volume))
        filter_parts.append(
            f"[{bgm_input_idx}:a]"
            f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=stereo,"
            f"volume={vol:.4f}[bgm]"
        )
        filter_parts.append(
            f"{a_cat}[bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        a_final = "[aout]"
    else:
        a_final = a_cat

    filter_complex = ";".join(filter_parts)

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    base, ext = os.path.splitext(output_path)
    if not ext:
        ext = ".mp4"
        output_path = base + ext
    tmp_path = f"{base}.tmp{ext}"

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            v_final,
            "-map",
            a_final,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-ar",
            str(sr),
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            tmp_path,
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg concat failed (rc={proc.returncode}): {stderr}"
        )

    os.replace(tmp_path, output_path)
    return output_path
