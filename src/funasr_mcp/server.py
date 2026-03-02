from __future__ import annotations

from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from .backend import backend_report_dict, ffmpeg_available, ffprobe_available
from .media import ensure_audio_input, probe_media
from .tasks import (
    cancel_task,
    delete_task,
    get_task_result,
    get_task_status,
    list_tasks,
    start_transcription_task,
)
from .transcribe import (
    clear_asr_model_cache,
    list_asr_models,
    load_asr_model,
    transcribe_audio,
)
from .vad import clear_vad_model_cache, detect_speech_segments, list_vad_models, load_vad_model

mcp = FastMCP("funasr-mcp")


@mcp.tool()
def asr_detect_backend() -> dict[str, Any]:
    """Return backend candidates and selected backend."""
    payload = backend_report_dict()
    payload["ffmpeg"] = ffmpeg_available()
    payload["ffprobe"] = ffprobe_available()
    return payload


@mcp.tool()
def asr_list_models(kind: str = "all") -> dict[str, Any]:
    """List model candidates and aliases for ASR/VAD."""
    normalized = (kind or "all").strip().lower()
    if normalized == "asr":
        return {"asr": list_asr_models()}
    if normalized == "vad":
        return {"vad": list_vad_models()}
    return {"asr": list_asr_models(), "vad": list_vad_models()}


@mcp.tool()
def asr_load_model(
    model: str = "",
    backend: str = "auto",
    force_reload: bool = False,
    model_load_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load/warmup ASR model with backend fallback."""
    try:
        return load_asr_model(
            model=model or None,
            backend=backend,
            force_reload=force_reload,
            model_load_kwargs=model_load_kwargs,
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_load_vad_model(
    model: str = "",
    backend: str = "auto",
    force_reload: bool = False,
    model_load_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load/warmup VAD model with backend fallback."""
    try:
        return load_vad_model(
            model=model or None,
            backend=backend,
            force_reload=force_reload,
            model_load_kwargs=model_load_kwargs,
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_clear_model_cache(kind: str = "all") -> dict[str, Any]:
    """Clear cached ASR/VAD models in this server process."""
    normalized = (kind or "all").strip().lower()
    if normalized == "asr":
        return {"asr_cleared": clear_asr_model_cache()}
    if normalized == "vad":
        return {"vad_cleared": clear_vad_model_cache()}
    return {
        "asr_cleared": clear_asr_model_cache(),
        "vad_cleared": clear_vad_model_cache(),
    }


@mcp.tool()
def asr_validate_media(path: str) -> dict[str, Any]:
    """Validate media path and return probe details for audio/video inputs."""
    try:
        details = probe_media(path)
        return {"status": "ok", "details": details}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_transcribe_audio(
    path: str,
    language: str = "auto",
    timestamps: bool = True,
    model: str = "",
    backend: str = "auto",
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Transcribe an audio file using FunASR."""
    try:
        audio_path = Path(path).expanduser().resolve()
        result = transcribe_audio(
            str(audio_path),
            language=language if language and language != "auto" else None,
            timestamps=timestamps,
            model=model or None,
            backend=backend,
            generate_kwargs=generate_kwargs,
            model_load_kwargs=model_load_kwargs,
        )
        payload: dict[str, Any] = {
            "text": result.text,
            "segments": result.segments,
            "backend": result.backend,
            "model": result.model,
            "audio_path": str(audio_path),
        }
        if include_raw:
            payload["raw_result"] = result.raw_result
        return payload
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_transcribe_video(
    path: str,
    language: str = "auto",
    timestamps: bool = True,
    model: str = "",
    backend: str = "auto",
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Extract audio from video and transcribe using FunASR."""
    try:
        audio_path, extracted = ensure_audio_input(path)
        result = transcribe_audio(
            str(audio_path),
            language=language if language and language != "auto" else None,
            timestamps=timestamps,
            model=model or None,
            backend=backend,
            generate_kwargs=generate_kwargs,
            model_load_kwargs=model_load_kwargs,
        )
        payload: dict[str, Any] = {
            "text": result.text,
            "segments": result.segments,
            "backend": result.backend,
            "model": result.model,
            "extracted_audio_path": str(audio_path),
            "audio_extracted": extracted,
        }
        if include_raw:
            payload["raw_result"] = result.raw_result
        return payload
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_start_transcription_task(
    path: str,
    media_type: str = "auto",
    language: str = "auto",
    timestamps: bool = True,
    model: str = "",
    backend: str = "auto",
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Start an async transcription task for audio/video."""
    try:
        return start_transcription_task(
            path=path,
            media_type=media_type,
            language=language if language and language != "auto" else None,
            timestamps=timestamps,
            model=model or None,
            backend=backend,
            generate_kwargs=generate_kwargs,
            model_load_kwargs=model_load_kwargs,
        )
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@mcp.tool()
def asr_get_task_status(task_id: str) -> dict[str, Any]:
    """Get async task status."""
    return get_task_status(task_id)


@mcp.tool()
def asr_get_task_result(task_id: str) -> dict[str, Any]:
    """Get async task result."""
    return get_task_result(task_id)


@mcp.tool()
def asr_list_tasks(status: str = "all", limit: int = 20) -> dict[str, Any]:
    """List async tasks."""
    return list_tasks(status=status, limit=limit)


@mcp.tool()
def asr_cancel_task(task_id: str) -> dict[str, Any]:
    """Cancel a queued async task."""
    return cancel_task(task_id)


@mcp.tool()
def asr_delete_task(task_id: str) -> dict[str, Any]:
    """Delete a finished async task."""
    return delete_task(task_id)


@mcp.tool()
def asr_detect_speech_segments(
    path: str,
    media_type: str = "auto",
    model: str = "",
    backend: str = "auto",
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Run VAD to return speech segments for audio/video."""
    try:
        result = detect_speech_segments(
            path=path,
            media_type=media_type,
            model=model or None,
            backend=backend,
            generate_kwargs=generate_kwargs,
            model_load_kwargs=model_load_kwargs,
        )
        if not include_raw:
            result.pop("raw_result", None)
        return result
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def main() -> None:
    # Keep stdio output protocol-clean for MCP clients.
    mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
