"""ComfyUI custom nodes for AXERA AX8860 axdiffusion-server (MiniMax-H3)."""

from __future__ import annotations

import datetime
import json
import logging
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .client import (
        AXAPIError,
        AXClientError,
        AXDiffusionClient,
        AXInterruptedError,
        AXTimeoutError,
        AXValidationError,
        DEFAULT_BASE_URL,
        is_comfy_interrupted,
    )
    from .media import (
        b64_image_to_tensor,
        concat_videos,
        decode_video,
        extract_frame_from_tensor,
        extract_single_frame_from_video,
        media_path_to_condition_uri,
        tensor_to_png_data_uri,
    )
    from .scoring import (
        build_contact_sheet,
        build_contact_sheet_pil,
        score_video_candidate,
        vlm_rank_contact_sheet,
    )
else:
    from client import (  # type: ignore
        AXAPIError,
        AXClientError,
        AXDiffusionClient,
        AXInterruptedError,
        AXTimeoutError,
        AXValidationError,
        DEFAULT_BASE_URL,
        is_comfy_interrupted,
    )
    from media import (  # type: ignore
        b64_image_to_tensor,
        concat_videos,
        decode_video,
        extract_frame_from_tensor,
        extract_single_frame_from_video,
        media_path_to_condition_uri,
        tensor_to_png_data_uri,
    )
    from scoring import (  # type: ignore
        build_contact_sheet,
        build_contact_sheet_pil,
        score_video_candidate,
        vlm_rank_contact_sheet,
    )

logger = logging.getLogger(__name__)

CATEGORY = "AXERA/MiniMax-H3"
SHORT_EDGE_CHOICES = [480, 768, 360, 240]
ASPECT_RATIO_CHOICES = ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9", "auto"]
DURATION_CHOICES = [3, 5, 6, 8, 10, 15]


def _get_base_output_dir() -> str:
    try:
        import folder_paths  # type: ignore

        return str(folder_paths.get_output_directory())
    except Exception:
        return os.path.join(os.getcwd(), "output")


def _resolve_output_dir(output_dir: str = "") -> str:
    cleaned = str(output_dir or "").strip()
    if not cleaned:
        target = os.path.join(_get_base_output_dir(), "ax_minimax_h3")
    elif os.path.isabs(cleaned):
        target = cleaned
    else:
        target = os.path.join(_get_base_output_dir(), cleaned)
    os.makedirs(target, exist_ok=True)
    return target


def _sanitize_prefix(prefix: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(prefix or "").strip()).strip("._")
    return cleaned or fallback


def _unique_output_path(directory: str, stem: str, ext: str) -> str:
    ext = ext if ext.startswith(".") else f".{ext}"
    candidate = os.path.join(directory, f"{stem}{ext}")
    if not os.path.exists(candidate):
        return candidate
    idx = 1
    while True:
        candidate = os.path.join(directory, f"{stem}_{idx:03d}{ext}")
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def _infer_video_ext(job: Dict[str, Any]) -> str:
    filename = str(job.get("filename") or "").strip().lower()
    if filename.endswith(".avi"):
        return ".avi"
    if filename.endswith(".mp4"):
        return ".mp4"
    content_type = str(job.get("content_type") or "").strip().lower()
    if "avi" in content_type or "msvideo" in content_type:
        return ".avi"
    return ".mp4"


def _make_progress_callback():
    try:
        from comfy.utils import ProgressBar  # type: ignore

        pbar = ProgressBar(100)
        last_val = {"v": -1}

        def _cb(current: int, total: int, job: Dict[str, Any]) -> None:
            val = max(0, min(total, int(current)))
            if val != last_val["v"]:
                last_val["v"] = val
                pbar.update_absolute(val, total)

        return _cb
    except Exception:
        return None


def _rethrow_interrupt(exc: AXInterruptedError) -> None:
    try:
        import comfy.model_management as mm  # type: ignore

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass
    raise exc


def _parse_lora_spec_str(loras_str: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in str(loras_str or "").replace("\n", ",").split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item and "/" not in item.rsplit(":", 1)[1]:
            name, scale_s = item.rsplit(":", 1)
            out.append({"name": name.strip(), "scale": float(scale_s.strip())})
        else:
            out.append({"name": item, "scale": 1.0})
    return out


def _run_video_generation(
    *,
    task: str,
    base_url: str,
    prompt: str,
    conditions: List[Dict[str, Any]],
    short_edge: int,
    aspect_ratio: str,
    duration_seconds: int,
    steps: int,
    seed: int,
    filename_prefix: str,
    default_prefix: str,
    output_dir: str,
    poll_interval: float,
    timeout_seconds: float,
    api_key: str,
    loras: str = "",
    single_stage: bool = False,
) -> Tuple[Any, Any, Dict[str, Any], str, str]:
    client = AXDiffusionClient(base_url=base_url, api_key=api_key)
    created = client.create_video(
        task=task,
        prompt=prompt,
        conditions=conditions,
        short_edge=int(short_edge),
        aspect_ratio=str(aspect_ratio),
        duration_seconds=int(duration_seconds),
        steps=int(steps),
        seed=int(seed) if int(seed) >= 0 else None,
        loras=_parse_lora_spec_str(loras),
        single_stage=bool(single_stage),
    )
    job_id = str(created.get("id") or "").strip()
    if not job_id:
        raise AXClientError(
            f"Server did not return a job 'id' from POST /v1/videos: {created}"
        )

    progress_cb = _make_progress_callback()
    try:
        job = client.wait_for_video(
            job_id,
            poll_interval=float(poll_interval),
            timeout_seconds=float(timeout_seconds),
            progress_callback=progress_cb,
        )
    except AXInterruptedError as exc:
        _rethrow_interrupt(exc)

    out_dir = _resolve_output_dir(output_dir)
    prefix = _sanitize_prefix(filename_prefix, default_prefix)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    resolved_seed = job.get("seed", seed if int(seed) >= 0 else "rand")
    short_id = re.sub(r"[^A-Za-z0-9]+", "", job_id)[:8] or "job"
    ext = _infer_video_ext(job)
    stem = f"{prefix}_{ts}_{int(short_edge)}p_{int(duration_seconds)}s_seed{resolved_seed}_{short_id}"
    video_path = _unique_output_path(out_dir, stem, ext)

    client.download_video(
        job_id,
        video_path,
        content_url=job.get("url"),
    )

    images, last_frame, audio = decode_video(video_path)
    job_json = json.dumps(job, ensure_ascii=False, indent=2)
    return (images, last_frame, audio, video_path, job_json)


def _common_video_required_inputs() -> Dict[str, Any]:
    return {
        "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
        "prompt": ("STRING", {"default": "", "multiline": True}),
        "short_edge": (SHORT_EDGE_CHOICES, {"default": 480}),
        "aspect_ratio": (ASPECT_RATIO_CHOICES, {"default": "16:9"}),
        "duration_seconds": (DURATION_CHOICES, {"default": 3}),
        "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1}),
        "seed": (
            "INT",
            {
                "default": -1,
                "min": -1,
                "max": 2147483647,
                "step": 1,
                "control_after_generate": False,
            },
        ),
    }


def _common_video_optional_inputs(default_prefix: str) -> Dict[str, Any]:
    return {
        "filename_prefix": ("STRING", {"default": default_prefix, "multiline": False}),
        "output_dir": ("STRING", {"default": "", "multiline": False}),
        "poll_interval": ("FLOAT", {"default": 2.0, "min": 0.05, "max": 60.0, "step": 0.5}),
        "timeout_seconds": (
            "FLOAT",
            {"default": 1800.0, "min": 10.0, "max": 7200.0, "step": 10.0},
        ),
        "api_key": ("STRING", {"default": "", "multiline": False}),
        "loras": ("STRING", {"default": "", "multiline": False}),
        "single_stage": ("BOOLEAN", {"default": False}),
    }


class AXMiniMaxHealthCheck:
    """Query AX8860 axdiffusion-server GET /health for server readiness and supported tasks."""

    CATEGORY = CATEGORY
    FUNCTION = "check_health"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("status", "tasks", "health_json")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 15.0, "min": 1.0, "max": 300.0, "step": 1.0},
                ),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_health(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 15.0,
        api_key: str = "",
    ) -> Dict[str, Any]:
        client = AXDiffusionClient(
            base_url=base_url,
            api_key=api_key,
            request_timeout=float(timeout_seconds),
        )
        data = client.health(timeout=float(timeout_seconds))
        status = str(data.get("status", "unknown"))
        raw_tasks = data.get("tasks") or []
        if isinstance(raw_tasks, list):
            tasks = ",".join(str(t) for t in raw_tasks)
        else:
            tasks = str(raw_tasks)
        health_json = json.dumps(data, ensure_ascii=False, indent=2)
        return {
            "ui": {
                "status": [status],
                "tasks": [tasks],
                "text": [health_json],
            },
            "result": (status, tasks, health_json),
        }


class AXMiniMaxText2Video:
    """Generate a video from a text prompt via AX8860 MiniMax-H3 (task='txt2video')."""

    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("images", "last_frame", "audio", "video_path", "job_json")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": _common_video_required_inputs(),
            "optional": _common_video_optional_inputs("ax_t2v"),
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs):
        return float("nan") if int(seed) < 0 else ""

    def generate(
        self,
        base_url: str,
        prompt: str,
        short_edge: int,
        aspect_ratio: str,
        duration_seconds: int,
        steps: int,
        seed: int,
        filename_prefix: str = "ax_t2v",
        output_dir: str = "",
        poll_interval: float = 2.0,
        timeout_seconds: float = 1800.0,
        api_key: str = "",
        loras: str = "",
        single_stage: bool = False,
    ):
        return _run_video_generation(
            task="txt2video",
            base_url=base_url,
            prompt=prompt,
            conditions=[],
            short_edge=short_edge,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            steps=steps,
            seed=seed,
            filename_prefix=filename_prefix,
            default_prefix="ax_t2v",
            output_dir=output_dir,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            loras=loras,
            single_stage=single_stage,
        )


class AXMiniMaxImg2Video:
    """Generate a video conditioned on first and/or last keyframe images (task='img2video')."""

    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("images", "last_frame", "audio", "video_path", "job_json")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        optional: Dict[str, Any] = {
            "first_frame": ("IMAGE",),
            "last_frame_image": ("IMAGE",),
        }
        optional.update(_common_video_optional_inputs("ax_i2v"))
        return {
            "required": _common_video_required_inputs(),
            "optional": optional,
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs):
        return float("nan") if int(seed) < 0 else ""

    def generate(
        self,
        base_url: str,
        prompt: str,
        short_edge: int,
        aspect_ratio: str,
        duration_seconds: int,
        steps: int,
        seed: int,
        first_frame: Any = None,
        last_frame_image: Any = None,
        filename_prefix: str = "ax_i2v",
        output_dir: str = "",
        poll_interval: float = 2.0,
        timeout_seconds: float = 1800.0,
        api_key: str = "",
        loras: str = "",
        single_stage: bool = False,
    ):
        conditions: List[Dict[str, Any]] = []
        if first_frame is not None:
            conditions.append(
                {
                    "type": "image",
                    "role": "keyframe",
                    "frame_index": 0,
                    "uri": tensor_to_png_data_uri(first_frame, frame_index=0),
                }
            )
        if last_frame_image is not None:
            conditions.append(
                {
                    "type": "image",
                    "role": "keyframe",
                    "frame_index": -1,
                    "uri": tensor_to_png_data_uri(last_frame_image, frame_index=-1),
                }
            )
        if not conditions:
            raise AXValidationError(
                "AXMiniMaxImg2Video requires at least one of 'first_frame' or 'last_frame_image'."
            )

        return _run_video_generation(
            task="img2video",
            base_url=base_url,
            prompt=prompt,
            conditions=conditions,
            short_edge=short_edge,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            steps=steps,
            seed=seed,
            filename_prefix=filename_prefix,
            default_prefix="ax_i2v",
            output_dir=output_dir,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            loras=loras,
            single_stage=single_stage,
        )


class AXMiniMaxRef2Video:
    """Generate a subject/motion/audio-consistent video from reference images, videos, and/or audio (task='ref2video')."""

    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("images", "last_frame", "audio", "video_path", "job_json")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        required: Dict[str, Any] = _common_video_required_inputs()
        optional: Dict[str, Any] = {
            "ref_image_1": ("IMAGE",),
            "ref_image_2": ("IMAGE",),
            "ref_image_3": ("IMAGE",),
            "reference_video_path": ("STRING", {"default": "", "multiline": False}),
            "reference_audio_path": ("STRING", {"default": "", "multiline": False}),
            "reference_video_include_audio": ("BOOLEAN", {"default": True}),
        }
        optional.update(_common_video_optional_inputs("ax_r2v"))
        return {
            "required": required,
            "optional": optional,
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs):
        return float("nan") if int(seed) < 0 else ""

    def generate(
        self,
        base_url: str,
        prompt: str,
        short_edge: int,
        aspect_ratio: str,
        duration_seconds: int,
        steps: int,
        seed: int,
        ref_image_1: Any = None,
        ref_image_2: Any = None,
        ref_image_3: Any = None,
        reference_video_path: str = "",
        reference_audio_path: str = "",
        reference_video_include_audio: bool = True,
        filename_prefix: str = "ax_r2v",
        output_dir: str = "",
        poll_interval: float = 2.0,
        timeout_seconds: float = 1800.0,
        api_key: str = "",
        loras: str = "",
        single_stage: bool = False,
    ):
        conditions: List[Dict[str, Any]] = []
        for ref_img in (ref_image_1, ref_image_2, ref_image_3):
            if ref_img is not None:
                conditions.append(
                    {
                        "type": "image",
                        "role": "reference",
                        "uri": tensor_to_png_data_uri(ref_img, frame_index=0),
                    }
                )
        vid_uri = media_path_to_condition_uri(reference_video_path, default_mime="video/mp4")
        if vid_uri:
            conditions.append(
                {
                    "type": "video",
                    "role": "reference",
                    "uri": vid_uri,
                    "include_audio": bool(reference_video_include_audio),
                }
            )
        aud_uri = media_path_to_condition_uri(reference_audio_path, default_mime="audio/wav")
        if aud_uri:
            conditions.append(
                {
                    "type": "audio",
                    "role": "reference",
                    "uri": aud_uri,
                }
            )
        if not conditions:
            raise AXValidationError(
                "AXMiniMaxRef2Video requires at least one reference image, reference_video_path, or reference_audio_path."
            )

        return _run_video_generation(
            task="ref2video",
            base_url=base_url,
            prompt=prompt,
            conditions=conditions,
            short_edge=short_edge,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            steps=steps,
            seed=seed,
            filename_prefix=filename_prefix,
            default_prefix="ax_r2v",
            output_dir=output_dir,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            loras=loras,
            single_stage=single_stage,
        )


class AXMiniMaxImageGen:
    """Generate keyframe/reference images via AX8860 MiniMax-H3-Image (/v1/images/generations)."""

    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info_json")
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "size": ("STRING", {"default": "864x480", "multiline": False}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1}),
                "refine_steps": ("INT", {"default": -1, "min": -1, "max": 50, "step": 1}),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 2147483647,
                        "step": 1,
                        "control_after_generate": False,
                    },
                ),
            },
            "optional": {
                "model": ("STRING", {"default": "", "multiline": False}),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 300.0, "min": 10.0, "max": 3600.0, "step": 10.0},
                ),
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, seed: int = -1, **kwargs):
        return float("nan") if int(seed) < 0 else ""

    def generate(
        self,
        base_url: str,
        prompt: str,
        size: str,
        steps: int,
        refine_steps: int,
        seed: int,
        model: str = "",
        timeout_seconds: float = 300.0,
        api_key: str = "",
    ):
        import torch

        client = AXDiffusionClient(
            base_url=base_url,
            api_key=api_key,
            request_timeout=float(timeout_seconds),
        )
        resp = client.generate_image(
            prompt=prompt,
            size=size,
            steps=int(steps),
            refine_steps=int(refine_steps) if int(refine_steps) >= 0 else None,
            seed=int(seed) if int(seed) >= 0 else None,
            model=model,
            response_format="b64_json",
            timeout=float(timeout_seconds),
        )
        items = resp.get("data") or []
        tensors = []
        for item in items:
            if isinstance(item, dict) and item.get("b64_json"):
                tensors.append(b64_image_to_tensor(str(item["b64_json"])))
        if not tensors:
            raise AXClientError(
                f"Server response from POST /v1/images/generations contained no b64_json image data."
            )

        image = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)

        if "info" in resp:
            info_payload: Any = resp["info"]
        else:
            info_payload = {
                k: (
                    [{"b64_json": "<omitted>"} for _ in v]
                    if k == "data" and isinstance(v, list)
                    else v
                )
                for k, v in resp.items()
            }
        info_json = json.dumps(info_payload, ensure_ascii=False, indent=2)
        return (image, info_json)


class AXVideoExtractFrame:
    """Extract first, last, or an indexed frame from a ComfyUI IMAGE batch or video file path."""

    CATEGORY = CATEGORY
    FUNCTION = "extract_frame"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mode": (["last", "first", "index"], {"default": "last"}),
                "frame_index": (
                    "INT",
                    {"default": 0, "min": -100000, "max": 100000, "step": 1},
                ),
            },
            "optional": {
                "images": ("IMAGE",),
                "video_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def extract_frame(
        self,
        mode: str = "last",
        frame_index: int = 0,
        images: Any = None,
        video_path: str = "",
    ):
        if images is not None:
            frame = extract_frame_from_tensor(images, mode=mode, frame_index=int(frame_index))
            return (frame,)
        cleaned_path = str(video_path or "").strip()
        if cleaned_path:
            frame = extract_single_frame_from_video(
                cleaned_path,
                mode=mode,
                frame_index=int(frame_index),
            )
            return (frame,)
        raise ValueError(
            "AXVideoExtractFrame requires either an 'images' input or a non-empty 'video_path'."
        )


class AXVideoConcat:
    """Concatenate multiple shot MP4s into one normalized short-drama MP4 with optional BGM mixing."""

    CATEGORY = CATEGORY
    FUNCTION = "concat"
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("video_path", "last_frame")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "target_width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 2}),
                "target_height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 2}),
                "target_fps": ("INT", {"default": 24, "min": 1, "max": 120, "step": 1}),
                "filename_prefix": ("STRING", {"default": "ax_drama", "multiline": False}),
            },
            "optional": {
                "video_1": ("STRING", {"forceInput": True}),
                "video_2": ("STRING", {"forceInput": True}),
                "video_3": ("STRING", {"forceInput": True}),
                "video_4": ("STRING", {"forceInput": True}),
                "video_5": ("STRING", {"forceInput": True}),
                "video_6": ("STRING", {"forceInput": True}),
                "extra_video_paths": ("STRING", {"default": "", "multiline": True}),
                "bgm_path": ("STRING", {"default": "", "multiline": False}),
                "bgm_volume": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05},
                ),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
                "trim_start_s": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "audio_fade_s": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 0.25, "step": 0.01},
                ),
            },
        }

    def concat(
        self,
        target_width: int = 0,
        target_height: int = 0,
        target_fps: int = 24,
        filename_prefix: str = "ax_drama",
        video_1: Optional[str] = None,
        video_2: Optional[str] = None,
        video_3: Optional[str] = None,
        video_4: Optional[str] = None,
        video_5: Optional[str] = None,
        video_6: Optional[str] = None,
        extra_video_paths: str = "",
        bgm_path: str = "",
        bgm_volume: float = 0.25,
        output_dir: str = "",
        trim_start_s: float = 0.0,
        audio_fade_s: float = 0.0,
    ) -> Dict[str, Any]:
        paths: List[str] = []
        for item in (video_1, video_2, video_3, video_4, video_5, video_6):
            cleaned = str(item or "").strip()
            if cleaned:
                paths.append(cleaned)
        if extra_video_paths:
            for line in str(extra_video_paths).splitlines():
                cleaned = line.strip()
                if cleaned:
                    paths.append(cleaned)

        if not paths:
            raise ValueError(
                "AXVideoConcat requires at least one video path via video_1..video_6 or extra_video_paths."
            )

        out_dir = _resolve_output_dir(output_dir)
        prefix = _sanitize_prefix(filename_prefix, "ax_drama")
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = f"{prefix}_{ts}_{len(paths)}clips"
        output_path = _unique_output_path(out_dir, stem, ".mp4")

        concat_videos(
            paths,
            output_path,
            target_width=int(target_width),
            target_height=int(target_height),
            target_fps=int(target_fps),
            audio_sample_rate=32000,
            bgm_path=str(bgm_path or "").strip(),
            bgm_volume=float(bgm_volume),
            trim_start_s=float(trim_start_s),
            audio_fade_s=float(audio_fade_s),
        )
        last_frame = extract_single_frame_from_video(output_path, mode="last")
        return {
            "ui": {
                "video_path": [output_path],
                "text": [output_path],
            },
            "result": (output_path, last_frame),
        }


def _make_scaled_progress_callback(total_steps: int):
    """Create a ComfyUI ProgressBar wrapper supporting multi-stage offset progress."""
    try:
        from comfy.utils import ProgressBar  # type: ignore

        pbar = ProgressBar(total_steps)
        state = {"last": -1}

        def _update(absolute_val: int) -> None:
            clamped = max(0, min(total_steps, int(absolute_val)))
            if clamped != state["last"]:
                state["last"] = clamped
                pbar.update_absolute(clamped, total_steps)

        return _update
    except Exception:
        return None


def _build_gacha_conditions(
    task: str,
    first_frame: Any = None,
    last_frame_image: Any = None,
    ref_image_1: Any = None,
    ref_image_2: Any = None,
    ref_image_3: Any = None,
    reference_video_path: str = "",
    reference_audio_path: str = "",
    reference_video_include_audio: bool = True,
) -> List[Dict[str, Any]]:
    if task == "txt2video":
        return []
    if task == "img2video":
        conditions: List[Dict[str, Any]] = []
        if first_frame is not None:
            conditions.append(
                {
                    "type": "image",
                    "role": "keyframe",
                    "frame_index": 0,
                    "uri": tensor_to_png_data_uri(first_frame, frame_index=0),
                }
            )
        if last_frame_image is not None:
            conditions.append(
                {
                    "type": "image",
                    "role": "keyframe",
                    "frame_index": -1,
                    "uri": tensor_to_png_data_uri(last_frame_image, frame_index=-1),
                }
            )
        if not conditions:
            raise AXValidationError(
                "AXMiniMaxMultiSeedGacha (task='img2video') requires at least one of "
                "'first_frame' or 'last_frame_image'."
            )
        return conditions
    if task == "ref2video":
        conditions = []
        for img in (ref_image_1, ref_image_2, ref_image_3):
            if img is not None:
                conditions.append(
                    {
                        "type": "image",
                        "role": "reference",
                        "uri": tensor_to_png_data_uri(img, frame_index=0),
                    }
                )
        vid_uri = media_path_to_condition_uri(reference_video_path, default_mime="video/mp4")
        if vid_uri:
            conditions.append(
                {
                    "type": "video",
                    "role": "reference",
                    "uri": vid_uri,
                    "include_audio": bool(reference_video_include_audio),
                }
            )
        aud_uri = media_path_to_condition_uri(reference_audio_path, default_mime="audio/wav")
        if aud_uri:
            conditions.append(
                {
                    "type": "audio",
                    "role": "reference",
                    "uri": aud_uri,
                }
            )
        if not conditions:
            raise AXValidationError(
                "AXMiniMaxMultiSeedGacha (task='ref2video') requires at least 'ref_image_1', "
                "'reference_video_path', or 'reference_audio_path'."
            )
        return conditions
    raise AXValidationError(f"Unsupported task '{task}'.")


class AXMiniMaxMultiSeedGacha:
    """Run multi-seed draft gacha on AX8860, score candidates on CPU (or VLM), build contact sheet, and optionally hero re-render."""

    CATEGORY = CATEGORY
    FUNCTION = "run_gacha"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "STRING", "INT", "IMAGE", "STRING")
    RETURN_NAMES = (
        "best_images",
        "best_last_frame",
        "best_audio",
        "best_video_path",
        "best_seed",
        "contact_sheet",
        "scores_json",
    )
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "base_url": ("STRING", {"default": DEFAULT_BASE_URL, "multiline": False}),
                "task": (["img2video", "txt2video", "ref2video"], {"default": "img2video"}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "num_candidates": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
                "base_seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": -1,
                        "max": 2147483647,
                        "step": 1,
                        "control_after_generate": False,
                    },
                ),
                "seed_step": ("INT", {"default": 1, "min": 1, "max": 100000, "step": 1}),
                "draft_short_edge": ([240, 360, 480, 768], {"default": 360}),
                "draft_aspect_ratio": (ASPECT_RATIO_CHOICES, {"default": "16:9"}),
                "draft_duration": (DURATION_CHOICES, {"default": 3}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 50, "step": 1}),
                "selection_mode": (["auto_score", "vlm_judge", "first"], {"default": "auto_score"}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame_image": ("IMAGE",),
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "reference_video_path": ("STRING", {"default": "", "multiline": False}),
                "reference_audio_path": ("STRING", {"default": "", "multiline": False}),
                "reference_video_include_audio": ("BOOLEAN", {"default": True}),
                "draft_stop_step": ("INT", {"default": 0, "min": 0, "max": 8, "step": 1}),
                "seed_mode": (["auto", "native", "pyramid"], {"default": "auto"}),
                "hero_rerender": ("BOOLEAN", {"default": False}),
                "hero_base_url": ("STRING", {"default": "", "multiline": False}),
                "hero_short_edge": ([768, 480], {"default": 768}),
                "hero_aspect_ratio": (ASPECT_RATIO_CHOICES, {"default": "16:9"}),
                "hero_duration": (DURATION_CHOICES, {"default": 3}),
                "vlm_base_url": ("STRING", {"default": "", "multiline": False}),
                "vlm_model": ("STRING", {"default": "", "multiline": False}),
                "vlm_api_key": ("STRING", {"default": "", "multiline": False}),
                "filename_prefix": ("STRING", {"default": "ax_gacha", "multiline": False}),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
                "poll_interval": ("FLOAT", {"default": 2.0, "min": 0.05, "max": 60.0, "step": 0.5}),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 1800.0, "min": 10.0, "max": 7200.0, "step": 10.0},
                ),
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, base_seed: int = 42, **kwargs):
        return float("nan") if int(base_seed) < 0 else ""

    def run_gacha(
        self,
        base_url: str,
        task: str,
        prompt: str,
        num_candidates: int,
        base_seed: int,
        seed_step: int,
        draft_short_edge: int,
        draft_aspect_ratio: str,
        draft_duration: int,
        steps: int,
        selection_mode: str,
        first_frame: Any = None,
        last_frame_image: Any = None,
        ref_image_1: Any = None,
        ref_image_2: Any = None,
        ref_image_3: Any = None,
        reference_video_path: str = "",
        reference_audio_path: str = "",
        reference_video_include_audio: bool = True,
        draft_stop_step: int = 0,
        seed_mode: str = "auto",
        hero_rerender: bool = False,
        hero_base_url: str = "",
        hero_short_edge: int = 768,
        hero_aspect_ratio: str = "16:9",
        hero_duration: int = 3,
        vlm_base_url: str = "",
        vlm_model: str = "",
        vlm_api_key: str = "",
        filename_prefix: str = "ax_gacha",
        output_dir: str = "",
        poll_interval: float = 2.0,
        timeout_seconds: float = 1800.0,
        api_key: str = "",
    ):
        count = max(1, min(8, int(num_candidates)))
        step_val = max(1, int(seed_step))
        if int(base_seed) < 0:
            max_base = max(1, 2147483647 - count * step_val)
            resolved_base = random.randint(0, max_base)
        else:
            resolved_base = int(base_seed)
        seeds = [(resolved_base + i * step_val) % 2147483647 for i in range(count)]

        conditions = _build_gacha_conditions(
            task=task,
            first_frame=first_frame,
            last_frame_image=last_frame_image,
            ref_image_1=ref_image_1,
            ref_image_2=ref_image_2,
            ref_image_3=ref_image_3,
            reference_video_path=reference_video_path,
            reference_audio_path=reference_audio_path,
            reference_video_include_audio=reference_video_include_audio,
        )

        client = AXDiffusionClient(base_url=base_url, api_key=api_key)
        draft_caps = client.get_capabilities()
        target_hero_url = str(hero_base_url or "").strip() or base_url
        if hero_rerender and target_hero_url.rstrip("/") != client.base_url.rstrip("/"):
            hero_client = AXDiffusionClient(base_url=target_hero_url, api_key=api_key)
            hero_caps = hero_client.get_capabilities()
        else:
            hero_client = client
            hero_caps = draft_caps

        # Resolve draft_stop_step (only sent if > 0 AND server advertises stop_step=true)
        req_stop = int(draft_stop_step or 0)
        effective_draft_stop_step: Optional[int] = None
        compat_notes: List[str] = []
        if req_stop > 0:
            if draft_caps["stop_step"]:
                effective_draft_stop_step = min(req_stop, int(steps))
            else:
                compat_notes.append(
                    f"draft_stop_step={req_stop} omitted because server /health does not advertise stop_step=true"
                )

        # Resolve seed_mode ("auto" -> "pyramid" on cross-res hero re-render when supported)
        req_seed_mode = str(seed_mode or "auto").strip().lower()
        effective_draft_seed_mode: Optional[str] = None
        effective_hero_seed_mode: Optional[str] = None
        draft_has_pyramid = "pyramid" in draft_caps["seed_modes"]
        hero_has_pyramid = "pyramid" in hero_caps["seed_modes"]

        if req_seed_mode == "auto":
            if hero_rerender and int(draft_short_edge) != int(hero_short_edge):
                if draft_has_pyramid and hero_has_pyramid:
                    effective_draft_seed_mode = "pyramid"
                    effective_hero_seed_mode = "pyramid"
                else:
                    compat_notes.append(
                        "cross-resolution hero_rerender requested without server pyramid seed_mode; "
                        "draft and hero seeds may not share spatial composition on unpatched servers"
                    )
        elif req_seed_mode == "pyramid":
            if draft_has_pyramid:
                effective_draft_seed_mode = "pyramid"
            else:
                compat_notes.append(
                    "seed_mode='pyramid' omitted on draft because server /health does not advertise pyramid"
                )
            if hero_rerender:
                if hero_has_pyramid:
                    effective_hero_seed_mode = "pyramid"
                else:
                    compat_notes.append(
                        "seed_mode='pyramid' omitted on hero because hero server does not advertise pyramid"
                    )

        out_dir = _resolve_output_dir(output_dir)
        prefix = _sanitize_prefix(filename_prefix, "ax_gacha")
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

        total_units = count * 100 + (100 if hero_rerender else 0)
        progress_update = _make_scaled_progress_callback(total_units)

        draft_results: List[Dict[str, Any]] = []
        execution_mode = "sequential"
        batch_id: Optional[str] = None

        # Multi-seed lockstep batch hook if server /health advertises multi_seed=true
        if count > 1 and draft_caps["multi_seed"]:
            try:
                batch_resp = client.create_videos_batch(
                    task=task,
                    prompt=prompt,
                    seeds=seeds,
                    conditions=conditions,
                    short_edge=int(draft_short_edge),
                    aspect_ratio=str(draft_aspect_ratio),
                    duration_seconds=int(draft_duration),
                    steps=int(steps),
                    stop_step=effective_draft_stop_step,
                    seed_mode=effective_draft_seed_mode,
                )
                batch_id, batch_jobs = client.extract_batch_jobs(batch_resp)
                if isinstance(batch_jobs, list) and len(batch_jobs) == count:
                    execution_mode = "batch_jobs"
                    child_ids = [str(j.get("id") or "").strip() for j in batch_jobs]
                    for idx, bjob in enumerate(batch_jobs):
                        jid = child_ids[idx]
                        if not jid:
                            raise AXClientError(f"Batch job entry missing 'id': {bjob}")
                        seed_val = int(bjob.get("seed", seeds[idx]))

                        def _cb(cur: int, _tot: int, _j: Dict[str, Any], offset: int = idx * 100) -> None:
                            if progress_update is not None:
                                progress_update(offset + cur)

                        try:
                            done_job = client.wait_for_video(
                                jid,
                                poll_interval=float(poll_interval),
                                timeout_seconds=float(timeout_seconds),
                                progress_callback=_cb,
                            )
                        except (AXInterruptedError, AXTimeoutError) as exc:
                            # Cancel batch_id + any remaining sibling jobs cleanly
                            remaining = [cid for cid in child_ids[idx + 1 :] if cid]
                            client.cancel_batch(batch_id=batch_id, job_ids=remaining)
                            if isinstance(exc, AXInterruptedError):
                                _rethrow_interrupt(exc)
                            raise

                        ext = _infer_video_ext(done_job)
                        stem = f"{prefix}_{ts}_cand{idx + 1:02d}_{int(draft_short_edge)}p_{int(draft_duration)}s_seed{seed_val}"
                        vpath = _unique_output_path(out_dir, stem, ext)
                        client.download_video(jid, vpath, content_url=done_job.get("url"))
                        draft_results.append(
                            {"index": idx, "seed": seed_val, "job_id": jid, "video_path": vpath, "job": done_job}
                        )
                elif batch_resp.get("id"):
                    parent_id = str(batch_resp["id"]).strip()

                    def _parent_cb(cur: int, _tot: int, _j: Dict[str, Any]) -> None:
                        if progress_update is not None:
                            progress_update(int(round(cur * count)))

                    try:
                        done_parent = client.wait_for_video(
                            parent_id,
                            poll_interval=float(poll_interval),
                            timeout_seconds=float(timeout_seconds),
                            progress_callback=_parent_cb,
                        )
                    except AXInterruptedError as exc:
                        _rethrow_interrupt(exc)

                    outputs = done_parent.get("outputs") or done_parent.get("videos")
                    if isinstance(outputs, list) and len(outputs) == count:
                        execution_mode = "batch_parent"
                        for idx, item in enumerate(outputs):
                            seed_val = int(item.get("seed", seeds[idx]))
                            ext = _infer_video_ext(item)
                            stem = f"{prefix}_{ts}_cand{idx + 1:02d}_{int(draft_short_edge)}p_{int(draft_duration)}s_seed{seed_val}"
                            vpath = _unique_output_path(out_dir, stem, ext)
                            client.download_video(
                                str(item.get("id") or parent_id),
                                vpath,
                                content_url=item.get("url"),
                            )
                            draft_results.append(
                                {
                                    "index": idx,
                                    "seed": seed_val,
                                    "job_id": str(item.get("id") or parent_id),
                                    "video_path": vpath,
                                    "job": item,
                                }
                            )
                    else:
                        logger.warning(
                            "Batch response from server did not include %d outputs; falling back to sequential.",
                            count,
                        )
            except AXAPIError as exc:
                logger.warning(
                    "Server multi-seed batch call failed (%s); falling back to sequential /v1/videos.",
                    exc,
                )
                draft_results = []
                execution_mode = "sequential"
                batch_id = None

        # Default / fallback: sequential /v1/videos execution with progress bar & interrupt handling
        if not draft_results:
            execution_mode = "sequential"
            for idx, seed_val in enumerate(seeds):
                if is_comfy_interrupted():
                    _rethrow_interrupt(AXInterruptedError())
                created = client.create_video(
                    task=task,
                    prompt=prompt,
                    conditions=conditions,
                    short_edge=int(draft_short_edge),
                    aspect_ratio=str(draft_aspect_ratio),
                    duration_seconds=int(draft_duration),
                    steps=int(steps),
                    seed=int(seed_val),
                    stop_step=effective_draft_stop_step,
                    seed_mode=effective_draft_seed_mode,
                )
                jid = str(created.get("id") or "").strip()
                if not jid:
                    raise AXClientError(
                        f"Server did not return a job 'id' from POST /v1/videos: {created}"
                    )

                def _seq_cb(cur: int, _tot: int, _j: Dict[str, Any], offset: int = idx * 100) -> None:
                    if progress_update is not None:
                        progress_update(offset + cur)

                try:
                    done_job = client.wait_for_video(
                        jid,
                        poll_interval=float(poll_interval),
                        timeout_seconds=float(timeout_seconds),
                        progress_callback=_seq_cb,
                    )
                except AXInterruptedError as exc:
                    _rethrow_interrupt(exc)

                resolved_seed = int(done_job.get("seed", seed_val))
                ext = _infer_video_ext(done_job)
                stem = f"{prefix}_{ts}_cand{idx + 1:02d}_{int(draft_short_edge)}p_{int(draft_duration)}s_seed{resolved_seed}"
                vpath = _unique_output_path(out_dir, stem, ext)
                client.download_video(jid, vpath, content_url=done_job.get("url"))
                draft_results.append(
                    {
                        "index": idx,
                        "seed": resolved_seed,
                        "job_id": jid,
                        "video_path": vpath,
                        "job": done_job,
                    }
                )

        # Score every candidate MP4 on CPU
        anchor_img = first_frame if task == "img2video" else None
        for cand in draft_results:
            sc = score_video_candidate(cand["video_path"], anchor_image=anchor_img)
            cand["preview_frames"] = sc.pop("preview_frames")
            cand["scores"] = sc

        auto_best_idx = max(
            range(len(draft_results)),
            key=lambda i: (draft_results[i]["scores"]["total_score"], -i),
        )

        # Select winning candidate
        vlm_info: Optional[Dict[str, Any]] = None
        if selection_mode == "first":
            best_idx = 0
        elif selection_mode == "vlm_judge":
            if len(draft_results) == 1:
                best_idx = 0
                vlm_info = {"used": False, "fallback_reason": "only 1 candidate"}
            else:
                try:
                    unmarked_pil = build_contact_sheet_pil(draft_results, best_index=None)
                    best_idx, vlm_info = vlm_rank_contact_sheet(
                        unmarked_pil,
                        prompt=prompt,
                        candidates=draft_results,
                        vlm_base_url=vlm_base_url,
                        vlm_model=vlm_model,
                        vlm_api_key=vlm_api_key,
                    )
                except Exception as exc:
                    logger.warning("VLM judge failed (%s); falling back to auto_score.", exc)
                    best_idx = auto_best_idx
                    vlm_info = {
                        "used": False,
                        "fallback": "auto_score",
                        "fallback_reason": str(exc),
                    }
        else:
            best_idx = auto_best_idx

        contact_sheet = build_contact_sheet(draft_results, best_index=best_idx)
        winner = draft_results[best_idx]
        best_seed = int(winner["seed"])
        best_video_path = str(winner["video_path"])
        hero_info: Optional[Dict[str, Any]] = None

        if hero_rerender:
            if is_comfy_interrupted():
                _rethrow_interrupt(AXInterruptedError())
            hero_created = hero_client.create_video(
                task=task,
                prompt=prompt,
                conditions=conditions,
                short_edge=int(hero_short_edge),
                aspect_ratio=str(hero_aspect_ratio),
                duration_seconds=int(hero_duration),
                steps=int(steps),
                seed=best_seed,
                stop_step=None,  # Always full steps on hero re-render
                seed_mode=effective_hero_seed_mode,
            )
            hero_jid = str(hero_created.get("id") or "").strip()
            if not hero_jid:
                raise AXClientError(
                    f"Hero server did not return a job 'id' from POST /v1/videos: {hero_created}"
                )

            def _hero_cb(cur: int, _tot: int, _j: Dict[str, Any]) -> None:
                if progress_update is not None:
                    progress_update(count * 100 + cur)

            try:
                hero_job = hero_client.wait_for_video(
                    hero_jid,
                    poll_interval=float(poll_interval),
                    timeout_seconds=float(timeout_seconds),
                    progress_callback=_hero_cb,
                )
            except AXInterruptedError as exc:
                _rethrow_interrupt(exc)

            hero_ext = _infer_video_ext(hero_job)
            hero_stem = f"{prefix}_{ts}_hero_{int(hero_short_edge)}p_{int(hero_duration)}s_seed{best_seed}"
            hero_path = _unique_output_path(out_dir, hero_stem, hero_ext)
            hero_client.download_video(hero_jid, hero_path, content_url=hero_job.get("url"))
            best_video_path = hero_path
            hero_info = {
                "enabled": True,
                "base_url": target_hero_url,
                "short_edge": int(hero_short_edge),
                "aspect_ratio": str(hero_aspect_ratio),
                "duration_seconds": int(hero_duration),
                "seed": best_seed,
                "seed_mode": effective_hero_seed_mode or "native",
                "job_id": hero_jid,
                "video_path": hero_path,
            }

        best_images, best_last_frame, best_audio = decode_video(best_video_path)

        scores_payload = {
            "task": task,
            "execution_mode": execution_mode,
            "batch_id": batch_id,
            "selection_mode": selection_mode,
            "best_index": best_idx,
            "best_seed": best_seed,
            "best_video_path": best_video_path,
            "auto_score_best_index": auto_best_idx,
            "server_capabilities": draft_caps,
            "compat_notes": compat_notes,
            "draft_config": {
                "base_url": base_url,
                "short_edge": int(draft_short_edge),
                "aspect_ratio": str(draft_aspect_ratio),
                "duration_seconds": int(draft_duration),
                "steps": int(steps),
                "stop_step": effective_draft_stop_step or 0,
                "seed_mode": effective_draft_seed_mode or "native",
                "seeds": seeds,
            },
            "vlm_judge": vlm_info,
            "hero_rerender": hero_info,
            "candidates": [
                {
                    "index": c["index"],
                    "seed": c["seed"],
                    "job_id": c["job_id"],
                    "video_path": c["video_path"],
                    "is_best": c["index"] == best_idx,
                    "scores": c["scores"],
                }
                for c in draft_results
            ],
        }
        scores_json = json.dumps(scores_payload, ensure_ascii=False, indent=2)

        return (
            best_images,
            best_last_frame,
            best_audio,
            best_video_path,
            best_seed,
            contact_sheet,
            scores_json,
        )


NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "AXMiniMaxHealthCheck": AXMiniMaxHealthCheck,
    "AXMiniMaxText2Video": AXMiniMaxText2Video,
    "AXMiniMaxImg2Video": AXMiniMaxImg2Video,
    "AXMiniMaxRef2Video": AXMiniMaxRef2Video,
    "AXMiniMaxImageGen": AXMiniMaxImageGen,
    "AXVideoExtractFrame": AXVideoExtractFrame,
    "AXVideoConcat": AXVideoConcat,
    "AXMiniMaxMultiSeedGacha": AXMiniMaxMultiSeedGacha,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "AXMiniMaxHealthCheck": "AX MiniMax-H3 Health Check",
    "AXMiniMaxText2Video": "AX MiniMax-H3 Text to Video",
    "AXMiniMaxImg2Video": "AX MiniMax-H3 Image to Video",
    "AXMiniMaxRef2Video": "AX MiniMax-H3 Reference to Video",
    "AXMiniMaxImageGen": "AX MiniMax-H3 Image Gen",
    "AXVideoExtractFrame": "AX Video Extract Frame",
    "AXVideoConcat": "AX Video Concat",
    "AXMiniMaxMultiSeedGacha": "AX MiniMax-H3 Multi-Seed Gacha",
}
