from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .media import ensure_audio_input, is_audio, is_video
from .transcribe import transcribe_audio

_TASK_WORKERS = int(os.environ.get("FUNASR_TASK_WORKERS", "2"))
_TASK_EXECUTOR = ThreadPoolExecutor(max_workers=max(1, _TASK_WORKERS))
_TASKS: dict[str, dict[str, Any]] = {}
_TASK_FUTURES: dict[str, Future[Any]] = {}
_TASK_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_task(task_id: str) -> dict[str, Any]:
    with _TASK_LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            raise KeyError(f"task not found: {task_id}")
        return task


def _resolve_audio_for_task(path: str, media_type: str) -> tuple[Path, bool]:
    normalized = (media_type or "auto").strip().lower()
    if normalized == "video":
        return ensure_audio_input(path)
    if normalized == "audio":
        audio_path = Path(path).expanduser().resolve()
        if not audio_path.exists() or not audio_path.is_file():
            raise FileNotFoundError(f"audio file not found: {path}")
        return audio_path, False
    if normalized != "auto":
        raise ValueError("media_type must be one of: auto|audio|video")

    if is_video(path):
        return ensure_audio_input(path)
    if is_audio(path):
        audio_path = Path(path).expanduser().resolve()
        return audio_path, False
    return ensure_audio_input(path)


def _mark_task(task_id: str, **fields: Any) -> None:
    with _TASK_LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            return
        task.update(fields)


def _run_transcription_task(task_id: str) -> None:
    task = _get_task(task_id)
    _mark_task(task_id, status="running", started_at=_now())

    try:
        audio_path, extracted = _resolve_audio_for_task(task["path"], task["media_type"])
        result = transcribe_audio(
            str(audio_path),
            language=task["language"],
            timestamps=bool(task["timestamps"]),
            model=task.get("model"),
            backend=task.get("backend"),
            generate_kwargs=task.get("generate_kwargs"),
            model_load_kwargs=task.get("model_load_kwargs"),
        )
        _mark_task(
            task_id,
            status="completed",
            completed_at=_now(),
            result={
                "text": result.text,
                "segments": result.segments,
                "backend": result.backend,
                "model": result.model,
                "audio_path": str(audio_path),
                "audio_extracted": extracted,
            },
        )
    except Exception as exc:
        _mark_task(
            task_id,
            status="failed",
            failed_at=_now(),
            error=str(exc),
        )


def start_transcription_task(
    path: str,
    *,
    media_type: str = "auto",
    language: str | None = None,
    timestamps: bool = True,
    model: str | None = None,
    backend: str | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = str(uuid.uuid4())
    task_payload = {
        "task_id": task_id,
        "status": "queued",
        "kind": "transcription",
        "path": path,
        "media_type": media_type,
        "language": language,
        "timestamps": timestamps,
        "model": model,
        "backend": backend,
        "generate_kwargs": generate_kwargs or {},
        "model_load_kwargs": model_load_kwargs or {},
        "submitted_at": _now(),
    }
    with _TASK_LOCK:
        _TASKS[task_id] = task_payload
        _TASK_FUTURES[task_id] = _TASK_EXECUTOR.submit(_run_transcription_task, task_id)
    return {
        "task_id": task_id,
        "status": "queued",
        "message": "task created",
    }


def get_task_status(task_id: str) -> dict[str, Any]:
    try:
        task = _get_task(task_id).copy()
    except KeyError:
        return {"status": "error", "message": "task not found"}
    task.pop("result", None)
    return task


def get_task_result(task_id: str) -> dict[str, Any]:
    try:
        task = _get_task(task_id)
    except KeyError:
        return {"status": "error", "message": "task not found"}

    status = task.get("status")
    if status == "completed":
        return {
            "task_id": task_id,
            "status": "completed",
            "result": task.get("result", {}),
            "completed_at": task.get("completed_at"),
        }
    if status == "failed":
        return {
            "task_id": task_id,
            "status": "failed",
            "error": task.get("error", "unknown error"),
            "failed_at": task.get("failed_at"),
        }
    if status == "canceled":
        return {
            "task_id": task_id,
            "status": "canceled",
            "canceled_at": task.get("canceled_at"),
        }
    return {
        "task_id": task_id,
        "status": status,
        "message": "task not finished",
    }


def list_tasks(status: str | None = None, limit: int = 20) -> dict[str, Any]:
    normalized = (status or "").strip().lower()
    with _TASK_LOCK:
        items = list(_TASKS.values())
    if normalized and normalized not in {"all", "any"}:
        items = [item for item in items if str(item.get("status", "")).lower() == normalized]
    items.sort(key=lambda item: str(item.get("submitted_at", "")), reverse=True)
    sliced = items[: max(1, min(200, int(limit)))]
    out: list[dict[str, Any]] = []
    for item in sliced:
        cloned = dict(item)
        cloned.pop("result", None)
        out.append(cloned)
    return {"count": len(out), "tasks": out}


def cancel_task(task_id: str) -> dict[str, Any]:
    with _TASK_LOCK:
        future = _TASK_FUTURES.get(task_id)
        task = _TASKS.get(task_id)
    if task is None:
        return {"status": "error", "message": "task not found"}
    if future is None:
        return {"task_id": task_id, "status": task.get("status", "unknown"), "canceled": False}
    canceled = future.cancel()
    if canceled:
        _mark_task(task_id, status="canceled", canceled_at=_now())
    return {"task_id": task_id, "status": _get_task(task_id).get("status"), "canceled": canceled}


def delete_task(task_id: str) -> dict[str, Any]:
    with _TASK_LOCK:
        task = _TASKS.get(task_id)
        if task is None:
            return {"status": "error", "message": "task not found"}
        status = str(task.get("status", "")).lower()
        if status in {"queued", "running"}:
            return {"status": "error", "message": "task is still in progress"}
        _TASKS.pop(task_id, None)
        _TASK_FUTURES.pop(task_id, None)
    return {"status": "ok", "task_id": task_id, "deleted": True}
