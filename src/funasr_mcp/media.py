from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from .backend import ffprobe_media, run_ffmpeg_extract

try:
    import soundfile as sf  # type: ignore
except Exception:  # pragma: no cover - optional runtime import fallback
    sf = None

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".webm", ".m4v"}


def _resolve_path(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"media file not found: {path}")
    return resolved


def is_audio(path: str) -> bool:
    return _resolve_path(path).suffix.lower() in AUDIO_EXTS


def is_video(path: str) -> bool:
    return _resolve_path(path).suffix.lower() in VIDEO_EXTS


def probe_media(path: str) -> dict[str, Any]:
    resolved = _resolve_path(path)
    suffix = resolved.suffix.lower()
    kind = "other"
    if suffix in AUDIO_EXTS:
        kind = "audio"
    elif suffix in VIDEO_EXTS:
        kind = "video"

    details: dict[str, Any] = {
        "path": str(resolved),
        "name": resolved.name,
        "size_bytes": resolved.stat().st_size,
        "suffix": suffix,
        "kind": kind,
        "extractable_audio": bool(suffix in VIDEO_EXTS),
    }

    if kind == "audio" and sf is not None:
        try:
            info = sf.info(str(resolved))
            details.update(
                {
                    "samplerate": info.samplerate,
                    "channels": info.channels,
                    "duration_sec": float(info.duration),
                    "format": info.format,
                    "subtype": info.subtype,
                }
            )
        except Exception as exc:
            details["probe_error"] = str(exc)

    ffprobe = ffprobe_media(str(resolved))
    if ffprobe:
        details["ffprobe"] = ffprobe

    return details


def ensure_audio_input(path: str) -> tuple[Path, bool]:
    resolved = _resolve_path(path)
    suffix = resolved.suffix.lower()

    if suffix in AUDIO_EXTS:
        return resolved, False

    if suffix not in VIDEO_EXTS:
        raise ValueError(f"unsupported media suffix: {suffix}")

    temp_dir = Path(tempfile.gettempdir()) / "funasr-mcp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    output = temp_dir / f"{resolved.stem}-{stamp}.wav"

    run_ffmpeg_extract(str(resolved), str(output))
    return output, True
