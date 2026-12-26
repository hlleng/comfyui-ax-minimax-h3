"""Objective CPU video quality scoring, visual contact sheet builder, and
optional OpenAI-compatible VLM judge for AXMiniMaxMultiSeedGacha.

Uses only Python stdlib + numpy + Pillow + torch + ffmpeg/ffprobe (zero heavy ML deps).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .media import (
        _require_tool,
        _require_torch,
        decode_video_audio,
        decode_video_frames,
        probe_video,
    )
else:
    from media import (  # type: ignore
        _require_tool,
        _require_torch,
        decode_video_audio,
        decode_video_frames,
        probe_video,
    )


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _tensor_to_rgb_float(image: Any) -> np.ndarray:
    """Convert a ComfyUI IMAGE tensor/ndarray [B,H,W,C] or [H,W,C] to float32 [H,W,3] in 0..1."""
    if hasattr(image, "detach"):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D/4D image, got shape {arr.shape}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] >= 3:
        arr = arr[..., :3]
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _resize_rgb_float(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    u8 = np.rint(np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil = Image.fromarray(u8, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def sample_candidate_frames(video_path: str, num_samples: int = 7) -> List[np.ndarray]:
    """Sample evenly spaced RGB float32 [H, W, 3] frames (always including start, mid, end)."""
    meta = probe_video(video_path)
    width = meta["width"]
    height = meta["height"]
    nb_frames = meta.get("nb_frames")
    frame_bytes = width * height * 3
    num_samples = max(3, int(num_samples))

    if nb_frames and nb_frames >= num_samples:
        indices = sorted(
            set(int(round(i * (nb_frames - 1) / (num_samples - 1))) for i in range(num_samples))
        )
        expr = "+".join(f"eq(n\\,{idx})" for idx in indices)
        ffmpeg = _require_tool("ffmpeg")
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            video_path,
            "-vf",
            f"select='{expr}'",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and len(proc.stdout) >= frame_bytes * 2:
            n_got = len(proc.stdout) // frame_bytes
            raw = proc.stdout[: n_got * frame_bytes]
            arr = (
                np.frombuffer(raw, dtype=np.uint8)
                .reshape(n_got, height, width, 3)
                .astype(np.float32)
                / 255.0
            )
            return [arr[i] for i in range(n_got)]

    # Fallback: decode all frames and subsample evenly
    tensor_frames = decode_video_frames(video_path)
    arr_all = tensor_frames.detach().cpu().numpy()
    total = arr_all.shape[0]
    if total == 0:
        raise RuntimeError(f"Decoded 0 frames from '{video_path}'.")
    if total <= num_samples:
        return [arr_all[i] for i in range(total)]
    idxs = [int(round(i * (total - 1) / (num_samples - 1))) for i in range(num_samples)]
    return [arr_all[i] for i in idxs]


def compute_anchor_score(first_video_frame: np.ndarray, anchor_image: Any) -> float:
    """Measure fidelity of frame 0 to the conditioning first_frame image (0..1)."""
    ref = _tensor_to_rgb_float(anchor_image)
    w, h = 160, 90
    a = _resize_rgb_float(first_video_frame, w, h)
    b = _resize_rgb_float(ref, w, h)

    mae = float(np.mean(np.abs(a - b)))
    mae_sim = _clamp01(1.0 - 2.4 * mae)

    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    ya_c = ya - float(np.mean(ya))
    yb_c = yb - float(np.mean(yb))
    denom = float(np.linalg.norm(ya_c) * np.linalg.norm(yb_c))
    if denom > 1e-6:
        corr = float(np.sum(ya_c * yb_c) / denom)
        corr_sim = _clamp01(0.5 * (corr + 1.0))
    else:
        corr_sim = mae_sim

    color_diff = float(np.mean(np.abs(np.mean(a, axis=(0, 1)) - np.mean(b, axis=(0, 1)))))
    color_sim = _clamp01(1.0 - 3.0 * color_diff)

    return _clamp01(0.45 * mae_sim + 0.35 * corr_sim + 0.20 * color_sim)


def compute_motion_score(frames: Sequence[np.ndarray]) -> Tuple[float, Dict[str, float]]:
    """Score temporal motion smoothness (penalizes both frozen clips and erratic flicker)."""
    if len(frames) < 2:
        return 0.0, {"mean_diff": 0.0, "jitter": 0.0}

    small = [_resize_rgb_float(f, 160, 90) for f in frames]
    diffs = [float(np.mean(np.abs(small[i + 1] - small[i]))) for i in range(len(small) - 1)]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs))
    jitter = std_diff / (mean_diff + 1e-4)

    if mean_diff < 0.004:
        base = (mean_diff / 0.004) * 0.20
    elif mean_diff < 0.022:
        base = 0.20 + 0.80 * ((mean_diff - 0.004) / (0.022 - 0.004))
    elif mean_diff <= 0.16:
        base = 1.0
    else:
        excess = (mean_diff - 0.16) / 0.14
        base = math.exp(-(excess * excess))

    jitter_factor = 1.0 if jitter <= 0.85 else max(0.35, 1.0 - 0.35 * (jitter - 0.85))
    score = _clamp01(base * jitter_factor)
    return score, {"mean_diff": round(mean_diff, 5), "jitter": round(jitter, 4)}


def compute_artifact_score(frames: Sequence[np.ndarray]) -> Tuple[float, Dict[str, float]]:
    """Detect localized neon/chroma color-spot blotches and clipped flat blobs (1.0 = clean)."""
    if not frames:
        return 0.5, {"neon_spot_frac": 0.0, "clip_chroma_frac": 0.0, "flat_clip_frac": 0.0}

    neon_fracs: List[float] = []
    clip_chroma_fracs: List[float] = []
    flat_clip_fracs: List[float] = []
    penalties: List[float] = []

    for f in frames:
        img = _resize_rgb_float(f, 256, 144)
        max_c = np.max(img, axis=-1)
        min_c = np.min(img, axis=-1)
        chroma = max_c - min_c
        luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]

        # Coarse neighborhood chroma average (16x16 blocks via downscale->upscale)
        chroma_u8 = np.rint(np.clip(chroma, 0.0, 1.0) * 255.0).astype(np.uint8)
        coarse_pil = Image.fromarray(chroma_u8, mode="L").resize(
            (16, 9), Image.Resampling.BILINEAR
        )
        local_chroma = (
            np.asarray(coarse_pil.resize((256, 144), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255.0
        )

        # Localized extreme chroma spikes (e.g. garish neon spots / color-blotch artifacts)
        local_spike = (chroma > 0.68) & ((chroma - local_chroma) > 0.18)
        hyper_neon = (max_c > 0.92) & (min_c < 0.12) & (chroma > 0.82)
        neon_mask = local_spike | hyper_neon

        neon_frac = float(np.mean(neon_mask))
        clip_chroma_frac = float(np.mean(hyper_neon))

        # Clipped flat white/black blobs (high clipped fraction with near-zero gradient)
        gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
        gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
        grad = gx + gy
        clipped_flat = ((max_c > 0.985) & (min_c > 0.985) | (max_c < 0.015)) & (grad < 0.004)
        flat_clip_frac = float(np.mean(clipped_flat))

        penalty = min(
            1.0,
            neon_frac * 9.0
            + clip_chroma_frac * 6.0
            + max(0.0, flat_clip_frac - 0.28) * 1.8,
        )
        neon_fracs.append(neon_frac)
        clip_chroma_fracs.append(clip_chroma_frac)
        flat_clip_fracs.append(flat_clip_frac)
        penalties.append(penalty)

    score = _clamp01(1.0 - float(np.mean(penalties)))
    return score, {
        "neon_spot_frac": round(float(np.mean(neon_fracs)), 5),
        "clip_chroma_frac": round(float(np.mean(clip_chroma_fracs)), 5),
        "flat_clip_frac": round(float(np.mean(flat_clip_fracs)), 5),
    }


def compute_sharpness_score(frames: Sequence[np.ndarray]) -> Tuple[float, Dict[str, float]]:
    """Measure Laplacian + gradient focus energy on canonical resolution (penalizes blurry/melted takes)."""
    if not frames:
        return 0.0, {"lap_var": 0.0, "grad_p90": 0.0}

    lap_vars: List[float] = []
    grad_p90s: List[float] = []
    for f in frames:
        img = _resize_rgb_float(f, 320, 180)
        y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        # 4-neighbor discrete Laplacian on interior
        lap = (
            -4.0 * y[1:-1, 1:-1]
            + y[:-2, 1:-1]
            + y[2:, 1:-1]
            + y[1:-1, :-2]
            + y[1:-1, 2:]
        )
        lap_vars.append(float(np.var(lap)))
        gx = np.abs(y[:, 1:] - y[:, :-1])
        gy = np.abs(y[1:, :] - y[:-1, :])
        grad_mag = gx[:-1, :] + gy[:, :-1]
        grad_p90s.append(float(np.percentile(grad_mag, 90)))

    mean_lap = float(np.mean(lap_vars))
    mean_grad_p90 = float(np.mean(grad_p90s))
    lap_norm = _clamp01(math.sqrt(max(0.0, mean_lap) / 0.0025))
    grad_norm = _clamp01(mean_grad_p90 / 0.14)
    score = _clamp01(0.60 * lap_norm + 0.40 * grad_norm)
    return score, {
        "lap_var": round(mean_lap, 6),
        "grad_p90": round(mean_grad_p90, 5),
    }


def compute_audio_score(video_path: str) -> Tuple[float, Dict[str, Any]]:
    """Score audio stream presence, stereo channel layout, audible RMS, and non-clipping."""
    meta = probe_video(video_path)
    if not meta.get("has_audio"):
        return 0.20, {"has_audio": False, "channels": 0, "sample_rate": 0, "rms": 0.0, "clip_frac": 0.0}

    audio = decode_video_audio(video_path)
    wf = audio["waveform"].detach().cpu().numpy()  # [1, C, S]
    channels = int(wf.shape[1]) if wf.ndim == 3 else 1
    sr = int(audio.get("sample_rate", 0))
    rms = float(np.sqrt(np.mean(wf * wf))) if wf.size > 0 else 0.0
    clip_frac = float(np.mean(np.abs(wf) >= 0.995)) if wf.size > 0 else 0.0

    ch_score = 0.20 if channels >= 2 else 0.10
    if rms < 1e-4:
        rms_score = 0.10
    elif rms < 0.003:
        rms_score = 0.10 + 0.40 * ((rms - 1e-4) / (0.003 - 1e-4))
    elif rms <= 0.48:
        rms_score = 0.50
    else:
        rms_score = max(0.15, 0.50 - 1.2 * (rms - 0.48))

    if clip_frac <= 0.002:
        clip_score = 0.30
    elif clip_frac >= 0.05:
        clip_score = 0.0
    else:
        clip_score = 0.30 * (1.0 - (clip_frac - 0.002) / (0.05 - 0.002))

    score = _clamp01(ch_score + rms_score + clip_score)
    return score, {
        "has_audio": True,
        "channels": channels,
        "sample_rate": sr,
        "rms": round(rms, 5),
        "clip_frac": round(clip_frac, 5),
    }


def score_video_candidate(
    video_path: str,
    *,
    anchor_image: Any = None,
    num_samples: int = 7,
) -> Dict[str, Any]:
    """Compute all 5 objective quality scores + sampled start/mid/end frames for a candidate MP4."""
    frames = sample_candidate_frames(video_path, num_samples=num_samples)
    start_f = frames[0]
    mid_f = frames[len(frames) // 2]
    end_f = frames[-1]

    anchor_score: Optional[float] = None
    if anchor_image is not None:
        anchor_score = compute_anchor_score(start_f, anchor_image)

    motion_score, motion_detail = compute_motion_score(frames)
    artifact_score, artifact_detail = compute_artifact_score(frames)
    sharpness_score, sharpness_detail = compute_sharpness_score(frames)
    audio_score, audio_detail = compute_audio_score(video_path)

    if anchor_score is not None:
        total = (
            0.28 * anchor_score
            + 0.22 * motion_score
            + 0.22 * artifact_score
            + 0.18 * sharpness_score
            + 0.10 * audio_score
        )
    else:
        total = (
            0.28 * motion_score
            + 0.28 * artifact_score
            + 0.28 * sharpness_score
            + 0.16 * audio_score
        )

    return {
        "total_score": round(_clamp01(total), 4),
        "anchor_score": round(anchor_score, 4) if anchor_score is not None else None,
        "motion_score": round(motion_score, 4),
        "artifact_score": round(artifact_score, 4),
        "sharpness_score": round(sharpness_score, 4),
        "audio_score": round(audio_score, 4),
        "details": {
            "motion": motion_detail,
            "artifact": artifact_detail,
            "sharpness": sharpness_detail,
            "audio": audio_detail,
        },
        "preview_frames": (start_f, mid_f, end_f),
    }


def build_contact_sheet_pil(
    candidates: Sequence[Dict[str, Any]],
    *,
    best_index: Optional[int] = None,
    thumb_width: int = 320,
) -> Image.Image:
    """Render a K-row x 3-column (Start/Mid/End) contact sheet PIL Image with labels and [BEST] badge."""
    if not candidates:
        raise ValueError("build_contact_sheet_pil requires at least one candidate.")

    first_frame = candidates[0]["preview_frames"][0]
    src_h, src_w = first_frame.shape[0], first_frame.shape[1]
    tw = max(128, int(thumb_width))
    th = max(72, int(round(tw * src_h / max(src_w, 1))))

    pad = 10
    top_bar_h = 28
    row_header_h = 26
    cols = 3
    rows = len(candidates)

    canvas_w = pad + cols * (tw + pad)
    canvas_h = top_bar_h + pad + rows * (row_header_h + th + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Column header bar
    draw.rectangle([0, 0, canvas_w, top_bar_h], fill=(28, 34, 44))
    col_labels = ("START (0%)", "MID (50%)", "END (100%)")
    for ci, col_text in enumerate(col_labels):
        cx = pad + ci * (tw + pad) + 8
        draw.text((cx, 8), col_text, fill=(210, 220, 235), font=font)

    for ri, cand in enumerate(candidates):
        y_top = top_bar_h + pad + ri * (row_header_h + th + pad)
        is_best = best_index is not None and ri == best_index

        header_bg = (22, 78, 52) if is_best else (32, 38, 48)
        header_fg = (230, 255, 240) if is_best else (215, 222, 232)
        draw.rectangle(
            [pad, y_top, canvas_w - pad, y_top + row_header_h - 2],
            fill=header_bg,
        )

        seed = cand.get("seed", "?")
        sc = cand.get("scores", {})
        tot = sc.get("total_score", 0.0)
        anc = sc.get("anchor_score")
        mot = sc.get("motion_score", 0.0)
        art = sc.get("artifact_score", 0.0)
        shp = sc.get("sharpness_score", 0.0)
        aud = sc.get("audio_score", 0.0)
        anc_part = f"anc={anc:.2f} " if anc is not None else ""
        badge = "  [BEST]" if is_best else ""
        label = (
            f"#{ri + 1} seed={seed} | score={tot:.3f} "
            f"({anc_part}mot={mot:.2f} art={art:.2f} shp={shp:.2f} aud={aud:.2f}){badge}"
        )
        draw.text((pad + 8, y_top + 6), label, fill=header_fg, font=font)

        y_img = y_top + row_header_h
        preview_frames = cand["preview_frames"]
        for ci in range(cols):
            frame = preview_frames[min(ci, len(preview_frames) - 1)]
            u8 = np.rint(np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
            thumb = Image.fromarray(u8, mode="RGB").resize(
                (tw, th), Image.Resampling.BILINEAR
            )
            x_img = pad + ci * (tw + pad)
            canvas.paste(thumb, (x_img, y_img))
            if is_best:
                draw.rectangle(
                    [x_img, y_img, x_img + tw - 1, y_img + th - 1],
                    outline=(52, 211, 153),
                    width=3,
                )

    return canvas


def build_contact_sheet(
    candidates: Sequence[Dict[str, Any]],
    *,
    best_index: Optional[int] = None,
    thumb_width: int = 320,
):
    """Build contact sheet as a ComfyUI IMAGE tensor [1, H, W, 3] float32 in 0..1."""
    t = _require_torch()
    pil = build_contact_sheet_pil(
        candidates, best_index=best_index, thumb_width=thumb_width
    )
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return t.from_numpy(arr.copy()).unsqueeze(0)


def _is_local_host(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _build_chat_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _parse_vlm_choice(text: str, num_candidates: int) -> Tuple[int, str]:
    raw = (text or "").strip()
    # Strip markdown JSON fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    json_str = fence.group(1) if fence else raw
    m_obj = re.search(r"\{[^{}]*\}", json_str, re.DOTALL)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
            if "best_index" in obj:
                idx_1 = int(obj["best_index"])
                if 1 <= idx_1 <= num_candidates:
                    return idx_1 - 1, str(obj.get("reason", "")).strip()
            if "best" in obj:
                idx_1 = int(obj["best"])
                if 1 <= idx_1 <= num_candidates:
                    return idx_1 - 1, str(obj.get("reason", "")).strip()
        except Exception:
            pass
    # Fallback regex: "#2" or "best_index: 2" or standalone integer in 1..K
    m_num = re.search(r"(?:best_index|candidate|#)\s*[:=]?\s*(\d+)", raw, re.IGNORECASE)
    if m_num:
        idx_1 = int(m_num.group(1))
        if 1 <= idx_1 <= num_candidates:
            return idx_1 - 1, raw[:300]
    raise ValueError(f"Could not parse valid candidate index (1..{num_candidates}) from VLM output: {raw[:200]}")


def vlm_rank_contact_sheet(
    contact_sheet_pil: Image.Image,
    *,
    prompt: str,
    candidates: Sequence[Dict[str, Any]],
    vlm_base_url: str,
    vlm_model: str,
    vlm_api_key: str = "",
    timeout_seconds: float = 60.0,
) -> Tuple[int, Dict[str, Any]]:
    """Ask an OpenAI-compatible multimodal VLM to choose the best candidate row from the contact sheet."""
    url = _build_chat_url(vlm_base_url)
    model = str(vlm_model or "").strip()
    if not str(vlm_base_url or "").strip():
        raise ValueError("vlm_base_url is empty.")
    if not model:
        raise ValueError("vlm_model is empty.")

    buf = io.BytesIO()
    contact_sheet_pil.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    summary_lines = []
    for i, c in enumerate(candidates, start=1):
        sc = c.get("scores", {})
        summary_lines.append(
            f"Row #{i}: seed={c.get('seed')}, auto_score={sc.get('total_score')}, "
            f"anchor={sc.get('anchor_score')}, motion={sc.get('motion_score')}, "
            f"artifact={sc.get('artifact_score')}, sharpness={sc.get('sharpness_score')}, "
            f"audio={sc.get('audio_score')}"
        )

    user_text = (
        "You are a film director reviewing a contact sheet of AI-generated video takes.\n"
        f"There are {len(candidates)} candidate rows numbered #1 to #{len(candidates)} "
        "(each row shows Start, Mid, and End frames).\n"
        f"Target video prompt:\n{prompt}\n\n"
        "Objective CPU metrics:\n"
        + "\n".join(summary_lines)
        + "\n\nSelect the single best row based on prompt adherence, visual sharpness, natural motion progression, "
        "identity consistency, and absence of color-spot/melting artifacts. "
        'Reply ONLY with JSON: {"best_index": <1-based integer>, "reason": "<short explanation>"}'
    )

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 200,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
    }

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if vlm_api_key and str(vlm_api_key).strip():
        headers["Authorization"] = f"Bearer {str(vlm_api_key).strip()}"

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_local_host(url)
        else urllib.request.build_opener()
    )

    with opener.open(req, timeout=float(timeout_seconds)) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))

    content = ""
    choices = raw_resp.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")

    best_idx, reason = _parse_vlm_choice(content, len(candidates))
    return best_idx, {
        "used": True,
        "model": model,
        "selected_index": best_idx,
        "selected_seed": candidates[best_idx].get("seed"),
        "reason": reason,
    }
