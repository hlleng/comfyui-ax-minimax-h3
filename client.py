"""HTTP client for AXERA AX8860 axdiffusion-server (MiniMax-H3 video & image APIs).

Uses Python standard library (`urllib.request`) so the plugin requires zero extra
HTTP dependencies beyond a standard ComfyUI environment.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:18501"
VALID_TASKS = ("txt2video", "img2video", "ref2video")
VALID_SHORT_EDGES = (240, 360, 480, 768)
VALID_ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9", "auto")
VALID_DURATIONS = (3, 5, 6, 8, 10, 15)
_DUAL_KEYFRAME_BLOCKED_RATIOS_768_5S = ("21:9", "16:9", "9:16")


class AXClientError(RuntimeError):
    """Base error for axdiffusion-server client operations."""


class AXValidationError(AXClientError):
    """Raised when request parameters violate AX8860 MiniMax-H3 constraints."""


class AXAPIError(AXClientError):
    """Raised when axdiffusion-server returns a non-2xx HTTP status or invalid payload."""

    def __init__(
        self,
        status_code: int,
        message: str,
        url: str = "",
        response_body: str = "",
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.response_body = response_body
        prefix = f"HTTP {status_code}" if status_code else "HTTP error"
        location = f" ({url})" if url else ""
        super().__init__(f"{prefix}{location}: {message}")


class AXJobFailedError(AXClientError):
    """Raised when an asynchronous video job finishes with status='failed'."""

    def __init__(self, job_id: str, message: str, job: Optional[Dict[str, Any]] = None) -> None:
        self.job_id = job_id
        self.job = job or {}
        super().__init__(f"Video job '{job_id}' failed: {message}")


class AXJobCancelledError(AXClientError):
    """Raised when an asynchronous video job ends with status='cancelled'."""

    def __init__(self, job_id: str, job: Optional[Dict[str, Any]] = None) -> None:
        self.job_id = job_id
        self.job = job or {}
        super().__init__(f"Video job '{job_id}' was cancelled.")


class AXTimeoutError(AXClientError):
    """Raised when polling for an asynchronous video job exceeds timeout_seconds."""

    def __init__(self, job_id: str, timeout_seconds: float, cancelled: bool = False) -> None:
        self.job_id = job_id
        self.timeout_seconds = timeout_seconds
        self.cancelled = cancelled
        suffix = " (server job cancellation requested)" if cancelled else ""
        super().__init__(
            f"Video job '{job_id}' timed out after {timeout_seconds:.1f}s{suffix}."
        )


class AXInterruptedError(AXClientError):
    """Raised when execution is interrupted by ComfyUI or caller."""

    def __init__(self, job_id: str = "", cancelled: bool = False) -> None:
        self.job_id = job_id
        self.cancelled = cancelled
        detail = f" (cancelled job '{job_id}')" if job_id and cancelled else (
            f" (job '{job_id}')" if job_id else ""
        )
        super().__init__(f"MiniMax-H3 job interrupted{detail}.")


def is_comfy_interrupted() -> bool:
    """Return True if ComfyUI's processing_interrupted flag is set."""
    try:
        import comfy.model_management as mm  # type: ignore

        return bool(mm.processing_interrupted())
    except Exception:
        return False


def _is_local_host(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _extract_error_message(body_text: str, fallback: str) -> str:
    if not body_text:
        return fallback
    try:
        parsed = json.loads(body_text)
    except Exception:
        return body_text.strip()[:500] or fallback

    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("detail") or err.get("error")
            code = err.get("code") or err.get("type")
            if msg and code:
                return f"[{code}] {msg}"
            if msg:
                return str(msg)
        elif isinstance(err, str) and err.strip():
            return err.strip()
        detail = parsed.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            return "; ".join(str(item) for item in detail[:5])
        msg = parsed.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    return body_text.strip()[:500] or fallback


def validate_video_request(
    *,
    task: str,
    prompt: str,
    conditions: List[Dict[str, Any]],
    short_edge: int,
    aspect_ratio: str,
    duration_seconds: int,
    steps: int,
) -> None:
    """Validate known AX8860 MiniMax-H3 parameter constraints before submitting."""
    if task not in VALID_TASKS:
        raise AXValidationError(
            f"Unsupported task '{task}'. Expected one of {VALID_TASKS}."
        )
    if short_edge not in VALID_SHORT_EDGES:
        raise AXValidationError(
            f"Unsupported short_edge={short_edge}. Expected one of {VALID_SHORT_EDGES}."
        )
    if aspect_ratio not in VALID_ASPECT_RATIOS:
        raise AXValidationError(
            f"Unsupported aspect_ratio='{aspect_ratio}'. Expected one of {VALID_ASPECT_RATIOS}."
        )
    if duration_seconds not in VALID_DURATIONS:
        raise AXValidationError(
            f"Unsupported duration_seconds={duration_seconds}. Expected one of {VALID_DURATIONS}."
        )
    if steps < 1:
        raise AXValidationError(f"steps must be >= 1 (got {steps}).")

    if short_edge in (240, 360, 480) and aspect_ratio not in ("16:9", "auto"):
        raise AXValidationError(
            f"short_edge={short_edge} only supports aspect_ratio='16:9' on AX8860 "
            f"(got '{aspect_ratio}'). Use short_edge=768 for {aspect_ratio}."
        )

    if duration_seconds == 15 and (short_edge != 768 or aspect_ratio not in ("16:9", "auto")):
        raise AXValidationError(
            f"duration_seconds=15 only supports short_edge=768 and aspect_ratio='16:9' "
            f"(with server --memory low) on AX8860 (got short_edge={short_edge}, "
            f"aspect_ratio='{aspect_ratio}')."
        )

    if task == "txt2video":
        if not str(prompt or "").strip():
            raise AXValidationError("txt2video requires a non-empty prompt.")
        if conditions:
            raise AXValidationError("txt2video does not accept image conditions.")
    elif task == "img2video":
        if not conditions:
            raise AXValidationError(
                "img2video requires at least one keyframe condition (first_frame and/or last_frame_image)."
            )
        frame_indices = {
            c.get("frame_index") for c in conditions if c.get("role") == "keyframe"
        }
        has_dual_keyframes = 0 in frame_indices and -1 in frame_indices
        if (
            has_dual_keyframes
            and short_edge == 768
            and duration_seconds == 5
            and aspect_ratio in _DUAL_KEYFRAME_BLOCKED_RATIOS_768_5S
        ):
            raise AXValidationError(
                f"AX8860 MiniMax-H3 does not support dual first+last keyframes at "
                f"768p 5s for aspect_ratio='{aspect_ratio}' (sequence-length limit). "
                "Use duration_seconds=3, short_edge=480, aspect_ratio in (4:3, 3:4, 1:1), "
                "or provide only one keyframe."
            )
    elif task == "ref2video":
        if not conditions:
            raise AXValidationError(
                "ref2video requires 1 to 3 reference images, videos, or audios (got 0)."
            )
        counts = {"image": 0, "video": 0, "audio": 0}
        for c in conditions:
            ctype = str(c.get("type", "image")).strip().lower()
            if ctype not in counts:
                raise AXValidationError(
                    f"Unsupported ref2video condition type '{ctype}'. Expected 'image', 'video', or 'audio'."
                )
            counts[ctype] += 1
        for kind, count in counts.items():
            if count > 3:
                raise AXValidationError(
                    f"ref2video accepts at most 3 reference {kind} conditions (got {count})."
                )


class AXDiffusionClient:
    """Synchronous HTTP client for AXERA AX8860 axdiffusion-server."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "",
        request_timeout: float = 60.0,
    ) -> None:
        cleaned = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            cleaned = f"http://{cleaned}"
        self.base_url = cleaned
        resolved_key = (api_key or "").strip()
        if not resolved_key:
            resolved_key = os.environ.get("AX_MINIMAX_API_KEY", "").strip()
        self.api_key = resolved_key
        self.request_timeout = float(request_timeout)

        # Bypass system HTTP proxies for local / SSH-tunneled endpoints.
        if _is_local_host(self.base_url):
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def _build_url(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://")):
            return path_or_url
        if not path_or_url.startswith("/"):
            path_or_url = "/" + path_or_url
        return f"{self.base_url}{path_or_url}"

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = self._build_url(path)
        data: Optional[bytes] = None
        extra_headers: Dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            extra_headers["Content-Type"] = "application/json"

        req = urllib.request.Request(
            url=url,
            data=data,
            headers=self._headers(extra_headers),
            method=method.upper(),
        )
        effective_timeout = self.request_timeout if timeout is None else float(timeout)

        try:
            with self._opener.open(req, timeout=effective_timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            body_bytes = b""
            try:
                body_bytes = exc.read()
            except Exception:
                pass
            body_text = body_bytes.decode("utf-8", errors="replace")
            msg = _extract_error_message(body_text, exc.reason or "Request failed")
            raise AXAPIError(
                status_code=exc.code,
                message=msg,
                url=url,
                response_body=body_text,
            ) from exc
        except urllib.error.URLError as exc:
            raise AXClientError(
                f"Failed to connect to axdiffusion-server at {url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise AXClientError(
                f"Request to axdiffusion-server at {url} timed out after {effective_timeout:.1f}s."
            ) from exc

        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            snippet = raw.decode("utf-8", errors="replace")[:300]
            raise AXAPIError(
                status_code=200,
                message=f"Invalid JSON response: {snippet}",
                url=url,
                response_body=snippet,
            ) from exc

        if not isinstance(parsed, dict):
            return {"data": parsed}
        return parsed

    def health(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """GET /health."""
        return self._request_json("GET", "/health", timeout=timeout)

    def list_models(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """GET /v1/models."""
        return self._request_json("GET", "/v1/models", timeout=timeout)

    def create_video(
        self,
        *,
        task: str,
        prompt: str,
        conditions: Optional[List[Dict[str, Any]]] = None,
        short_edge: int = 480,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 3,
        steps: int = 4,
        seed: Optional[int] = None,
        stop_step: Optional[int] = None,
        seed_mode: Optional[str] = None,
        loras: Optional[List[Dict[str, Any]]] = None,
        single_stage: bool = False,
        model: Optional[str] = None,
        validate: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """POST /v1/videos -> returns 202 job descriptor."""
        conds = list(conditions or [])
        short_edge_int = int(short_edge)
        duration_int = int(duration_seconds)
        steps_int = int(steps)

        if validate:
            validate_video_request(
                task=task,
                prompt=prompt,
                conditions=conds,
                short_edge=short_edge_int,
                aspect_ratio=aspect_ratio,
                duration_seconds=duration_int,
                steps=steps_int,
            )

        payload: Dict[str, Any] = {
            "task": task,
            "prompt": prompt,
            "conditions": conds,
            "target": {
                "short_edge": short_edge_int,
                "aspect_ratio": aspect_ratio,
                "duration_seconds": duration_int,
            },
            "steps": steps_int,
        }
        if seed is not None and int(seed) >= 0:
            payload["seed"] = int(seed)
        if stop_step is not None and int(stop_step) > 0:
            ss = int(stop_step)
            if ss > steps_int:
                raise AXValidationError(
                    f"stop_step={ss} cannot exceed steps={steps_int}."
                )
            payload["stop_step"] = ss
        if seed_mode and str(seed_mode).strip() not in ("native", "auto"):
            sm = str(seed_mode).strip().lower()
            if sm not in ("native", "pyramid"):
                raise AXValidationError(
                    f"Unsupported seed_mode='{seed_mode}'. Expected 'native' or 'pyramid'."
                )
            payload["seed_mode"] = sm
        if loras:
            payload["loras"] = list(loras)
        if single_stage:
            payload["single_stage"] = True
        if model and str(model).strip():
            payload["model"] = str(model).strip()

        return self._request_json("POST", "/v1/videos", payload=payload, timeout=timeout)

    def get_capabilities(
        self,
        health_data: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = 10.0,
    ) -> Dict[str, Any]:
        """Inspect server /health for optional patched axdiffusion-server capabilities."""
        data = health_data
        if data is None:
            try:
                data = self.health(timeout=timeout)
            except Exception:
                data = {}
        if not isinstance(data, dict):
            data = {}

        def _has_flag(flag: str) -> bool:
            if data.get(flag) is True:
                return True
            for key in ("capabilities", "features"):
                vals = data.get(key)
                if isinstance(vals, list) and flag in vals:
                    return True
                if isinstance(vals, dict) and vals.get(flag) is True:
                    return True
            return False

        raw_modes = data.get("seed_modes")
        if isinstance(raw_modes, list) and raw_modes:
            seed_modes = [str(m).strip().lower() for m in raw_modes if str(m).strip()]
        else:
            seed_modes = ["native"]

        return {
            "multi_seed": _has_flag("multi_seed"),
            "stop_step": _has_flag("stop_step"),
            "embedding_cache": _has_flag("embedding_cache"),
            "seed_modes": seed_modes,
        }

    def supports_multi_seed(
        self,
        health_data: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = 10.0,
    ) -> bool:
        """Return True if server /health advertises native batch multi-seed support."""
        return bool(self.get_capabilities(health_data=health_data, timeout=timeout)["multi_seed"])

    def supports_stop_step(
        self,
        health_data: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = 10.0,
    ) -> bool:
        """Return True if server /health advertises early-stop Euler preview (`stop_step`)."""
        return bool(self.get_capabilities(health_data=health_data, timeout=timeout)["stop_step"])

    def supported_seed_modes(
        self,
        health_data: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = 10.0,
    ) -> List[str]:
        """Return list of supported seed modes from server /health (defaults to ['native'])."""
        return list(self.get_capabilities(health_data=health_data, timeout=timeout)["seed_modes"])

    def create_videos_batch(
        self,
        *,
        task: str,
        prompt: str,
        seeds: List[int],
        conditions: Optional[List[Dict[str, Any]]] = None,
        short_edge: int = 480,
        aspect_ratio: str = "16:9",
        duration_seconds: int = 3,
        steps: int = 4,
        stop_step: Optional[int] = None,
        seed_mode: Optional[str] = None,
        loras: Optional[List[Dict[str, Any]]] = None,
        single_stage: bool = False,
        model: Optional[str] = None,
        validate: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Batch POST /v1/videos with `seeds` list for lockstep multi-seed servers."""
        if not seeds:
            raise AXValidationError("create_videos_batch requires a non-empty seeds list.")
        conds = list(conditions or [])
        short_edge_int = int(short_edge)
        duration_int = int(duration_seconds)
        steps_int = int(steps)
        clean_seeds = [int(s) for s in seeds]

        if validate:
            validate_video_request(
                task=task,
                prompt=prompt,
                conditions=conds,
                short_edge=short_edge_int,
                aspect_ratio=aspect_ratio,
                duration_seconds=duration_int,
                steps=steps_int,
            )

        payload: Dict[str, Any] = {
            "task": task,
            "prompt": prompt,
            "conditions": conds,
            "target": {
                "short_edge": short_edge_int,
                "aspect_ratio": aspect_ratio,
                "duration_seconds": duration_int,
            },
            "steps": steps_int,
            "seeds": clean_seeds,
        }
        if stop_step is not None and int(stop_step) > 0:
            ss = int(stop_step)
            if ss > steps_int:
                raise AXValidationError(
                    f"stop_step={ss} cannot exceed steps={steps_int}."
                )
            payload["stop_step"] = ss
        if seed_mode and str(seed_mode).strip() not in ("native", "auto"):
            sm = str(seed_mode).strip().lower()
            if sm not in ("native", "pyramid"):
                raise AXValidationError(
                    f"Unsupported seed_mode='{seed_mode}'. Expected 'native' or 'pyramid'."
                )
            payload["seed_mode"] = sm
        if loras:
            payload["loras"] = list(loras)
        if single_stage:
            payload["single_stage"] = True
        if model and str(model).strip():
            payload["model"] = str(model).strip()

        return self._request_json("POST", "/v1/videos", payload=payload, timeout=timeout)

    @staticmethod
    def extract_batch_jobs(
        batch_resp: Dict[str, Any],
    ) -> tuple[Optional[str], Optional[List[Dict[str, Any]]]]:
        """Parse batch POST /v1/videos responses ({object:'list', batch_id, data:[...]} or {jobs:[...]})."""
        if not isinstance(batch_resp, dict):
            return None, None
        batch_id = str(batch_resp.get("batch_id") or "").strip() or None
        for key in ("data", "jobs"):
            items = batch_resp.get(key)
            if isinstance(items, list) and items and all(isinstance(x, dict) for x in items):
                return batch_id, items
        return batch_id, None

    def cancel_batch(
        self,
        batch_id: Optional[str] = None,
        job_ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Best-effort cancellation for a multi-seed batch and/or remaining child jobs."""
        cancelled: List[str] = []
        targets: List[str] = []
        if batch_id and str(batch_id).strip():
            targets.append(str(batch_id).strip())
        for jid in (job_ids or []):
            cleaned = str(jid or "").strip()
            if cleaned and cleaned not in targets:
                targets.append(cleaned)
        for tid in targets:
            if self._best_effort_cancel(tid):
                cancelled.append(tid)
        return cancelled

    def get_video_job(self, job_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """GET /v1/videos/{id}."""
        encoded_id = urllib.parse.quote(str(job_id), safe="")
        return self._request_json("GET", f"/v1/videos/{encoded_id}", timeout=timeout)

    def cancel_job(self, job_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """DELETE /v1/jobs/{id}."""
        encoded_id = urllib.parse.quote(str(job_id), safe="")
        return self._request_json("DELETE", f"/v1/jobs/{encoded_id}", timeout=timeout)

    def _best_effort_cancel(self, job_id: str) -> bool:
        try:
            self.cancel_job(job_id, timeout=10.0)
            return True
        except Exception as exc:
            logger.warning("Failed to cancel job '%s' on server: %s", job_id, exc)
            return False

    def wait_for_video(
        self,
        job_id: str,
        *,
        poll_interval: float = 2.0,
        timeout_seconds: float = 1800.0,
        progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
        interrupt_check: Optional[Callable[[], bool]] = None,
        max_transient_errors: int = 3,
    ) -> Dict[str, Any]:
        """Poll GET /v1/videos/{id} until completed/failed/cancelled, handling interrupt & timeout."""
        checker = interrupt_check if interrupt_check is not None else is_comfy_interrupted
        poll_interval = max(0.02, float(poll_interval))
        timeout_seconds = max(0.1, float(timeout_seconds))
        deadline = time.monotonic() + timeout_seconds
        consecutive_transient = 0

        while True:
            if checker():
                cancelled = self._best_effort_cancel(job_id)
                raise AXInterruptedError(job_id=job_id, cancelled=cancelled)

            if time.monotonic() > deadline:
                cancelled = self._best_effort_cancel(job_id)
                raise AXTimeoutError(
                    job_id=job_id,
                    timeout_seconds=timeout_seconds,
                    cancelled=cancelled,
                )

            try:
                job = self.get_video_job(job_id)
                consecutive_transient = 0
            except AXAPIError:
                raise
            except AXClientError:
                consecutive_transient += 1
                if consecutive_transient > max_transient_errors:
                    raise
                logger.warning(
                    "Transient poll error (%d/%d) for job '%s'; retrying.",
                    consecutive_transient,
                    max_transient_errors,
                    job_id,
                )
                job = None

            if job is not None:
                raw_progress = job.get("progress", 0)
                try:
                    progress = max(0, min(100, int(round(float(raw_progress)))))
                except Exception:
                    progress = 0

                if progress_callback is not None:
                    progress_callback(progress, 100, job)

                status = str(job.get("status", "")).lower()
                if status in ("completed", "succeeded"):
                    if progress_callback is not None and progress < 100:
                        progress_callback(100, 100, job)
                    return job
                if status == "failed":
                    err_detail = job.get("error") or job.get("progress_detail") or "unknown error"
                    raise AXJobFailedError(job_id=job_id, message=str(err_detail), job=job)
                if status in ("cancelled", "canceled"):
                    raise AXJobCancelledError(job_id=job_id, job=job)

            # Sleep in responsive slices so interrupts trigger promptly.
            sleep_until = min(deadline, time.monotonic() + poll_interval)
            while True:
                if checker():
                    cancelled = self._best_effort_cancel(job_id)
                    raise AXInterruptedError(job_id=job_id, cancelled=cancelled)
                remaining = sleep_until - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.2, remaining))
            if time.monotonic() >= deadline:
                cancelled = self._best_effort_cancel(job_id)
                raise AXTimeoutError(
                    job_id=job_id,
                    timeout_seconds=timeout_seconds,
                    cancelled=cancelled,
                )

    def download_video(
        self,
        job_id: str,
        output_path: str,
        *,
        content_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Download GET /v1/videos/{id}/content (or job['url']) atomically to output_path."""
        if content_url and str(content_url).strip():
            url = self._build_url(str(content_url).strip())
        else:
            encoded_id = urllib.parse.quote(str(job_id), safe="")
            url = self._build_url(f"/v1/videos/{encoded_id}/content")

        req = urllib.request.Request(
            url=url,
            headers=self._headers({"Accept": "*/*"}),
            method="GET",
        )
        effective_timeout = max(self.request_timeout, 300.0) if timeout is None else float(timeout)

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{output_path}.part"

        try:
            with self._opener.open(req, timeout=effective_timeout) as resp:
                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        f.write(chunk)
            os.replace(tmp_path, output_path)
            return output_path
        except urllib.error.HTTPError as exc:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            body_text = ""
            try:
                body_text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            msg = _extract_error_message(body_text, exc.reason or "Download failed")
            raise AXAPIError(
                status_code=exc.code,
                message=msg,
                url=url,
                response_body=body_text,
            ) from exc
        except Exception as exc:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if isinstance(exc, AXClientError):
                raise
            raise AXClientError(f"Failed downloading video from {url}: {exc}") from exc

    def generate_image(
        self,
        *,
        prompt: str,
        size: str = "864x480",
        steps: int = 4,
        refine_steps: Optional[int] = None,
        seed: Optional[int] = None,
        model: Optional[str] = None,
        response_format: str = "b64_json",
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """POST /v1/images/generations (MiniMax-H3-Image)."""
        if not str(prompt or "").strip():
            raise AXValidationError("Image generation requires a non-empty prompt.")

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "size": str(size or "864x480").strip(),
            "response_format": response_format,
        }
        if model and str(model).strip():
            payload["model"] = str(model).strip()
        if steps is not None and int(steps) > 0:
            payload["steps"] = int(steps)
        if refine_steps is not None and int(refine_steps) >= 0:
            payload["refine_steps"] = int(refine_steps)
        if seed is not None and int(seed) >= 0:
            payload["seed"] = int(seed)

        return self._request_json(
            "POST",
            "/v1/images/generations",
            payload=payload,
            timeout=timeout,
        )
