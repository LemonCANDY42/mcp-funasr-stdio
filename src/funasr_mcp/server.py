from __future__ import annotations

from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from .backend import backend_report_dict
from .media import ensure_audio_input, probe_media
from .transcribe import transcribe_audio

mcp = FastMCP("funasr-mcp")


@mcp.tool()
def asr_detect_backend() -> dict[str, Any]:
    """Return backend candidates and selected backend."""
    return backend_report_dict()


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
) -> dict[str, Any]:
    """Transcribe an audio file using FunASR."""
    audio_path = Path(path).expanduser().resolve()
    result = transcribe_audio(
        str(audio_path),
        language=language if language and language != "auto" else None,
        timestamps=timestamps,
    )
    return {
        "text": result.text,
        "segments": result.segments,
        "backend": result.backend,
        "model": result.model,
        "audio_path": str(audio_path),
    }


@mcp.tool()
def asr_transcribe_video(
    path: str,
    language: str = "auto",
    timestamps: bool = True,
) -> dict[str, Any]:
    """Extract audio from video and transcribe using FunASR."""
    audio_path, extracted = ensure_audio_input(path)
    result = transcribe_audio(
        str(audio_path),
        language=language if language and language != "auto" else None,
        timestamps=timestamps,
    )
    return {
        "text": result.text,
        "segments": result.segments,
        "backend": result.backend,
        "model": result.model,
        "extracted_audio_path": str(audio_path),
        "audio_extracted": extracted,
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
