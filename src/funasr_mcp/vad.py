from __future__ import annotations

import os
import threading
from typing import Any

from .backend import resolve_backend_candidates
from .media import ensure_audio_input, is_audio, is_video

DEFAULT_VAD_MODEL_CANDIDATES = [
    "fsmn-vad",
    "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
]

VAD_MODEL_ALIAS = {
    "fsmn-vad": "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
}

_vad_model_cache: dict[tuple[str, str, tuple[tuple[str, str], ...]], Any] = {}
_vad_cache_lock = threading.Lock()


def _stable_kwargs_key(model_load_kwargs: dict[str, Any] | None) -> tuple[tuple[str, str], ...]:
    if not model_load_kwargs:
        return tuple()
    flattened: list[tuple[str, str]] = []
    for key, value in sorted(model_load_kwargs.items(), key=lambda item: item[0]):
        flattened.append((str(key), repr(value)))
    return tuple(flattened)


def _resolve_model_alias(model_name: str) -> str:
    return VAD_MODEL_ALIAS.get(model_name, model_name)


def _model_candidates(requested_model: str | None) -> list[str]:
    env_model = os.environ.get("FUNASR_VAD_MODEL", "").strip()
    candidates = [requested_model or "", env_model] + DEFAULT_VAD_MODEL_CANDIDATES
    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if not item:
            continue
        mapped = _resolve_model_alias(item)
        if mapped in seen:
            continue
        seen.add(mapped)
        out.append(mapped)
    return out


def list_vad_models(default_model: str | None = None) -> dict[str, Any]:
    resolved_default = _resolve_model_alias(
        default_model or os.environ.get("FUNASR_VAD_MODEL", "").strip() or "fsmn-vad"
    )
    return {
        "default": resolved_default,
        "candidates": _model_candidates(default_model),
        "aliases": VAD_MODEL_ALIAS,
    }


def _auto_model_kwargs(model_load_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    kwargs = dict(model_load_kwargs or {})
    kwargs.setdefault("disable_update", True)
    return kwargs


def _load_vad_model(
    *,
    backend_candidates: list[str],
    requested_model: str | None,
    model_load_kwargs: dict[str, Any] | None,
    force_reload: bool = False,
) -> tuple[Any, str, str]:
    try:
        from funasr import AutoModel  # type: ignore
    except Exception as exc:
        raise RuntimeError("funasr package is not available") from exc

    models = _model_candidates(requested_model)
    kwargs = _auto_model_kwargs(model_load_kwargs)
    kwargs_key = _stable_kwargs_key(kwargs)
    errors: list[str] = []

    for backend in backend_candidates:
        for model_name in models:
            cache_key = (backend, model_name, kwargs_key)
            if not force_reload:
                with _vad_cache_lock:
                    cached = _vad_model_cache.get(cache_key)
                if cached is not None:
                    return cached, model_name, backend
            try:
                model = AutoModel(model=model_name, device=backend, **kwargs)
                with _vad_cache_lock:
                    _vad_model_cache[cache_key] = model
                return model, model_name, backend
            except Exception as exc:
                errors.append(f"backend={backend}, model={model_name}: {exc}")
                continue

    raise RuntimeError("failed to load VAD model: " + " | ".join(errors))


def clear_vad_model_cache() -> int:
    with _vad_cache_lock:
        size = len(_vad_model_cache)
        _vad_model_cache.clear()
    return size


def _numeric(raw: Any) -> float | None:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw)
        except Exception:
            return None
    return None


def _segment(start: Any, end: Any, index: int) -> dict[str, Any] | None:
    start_ms = _numeric(start)
    end_ms = _numeric(end)
    if start_ms is None or end_ms is None:
        return None
    return {
        "index": index,
        "start_ms": int(start_ms),
        "end_ms": int(end_ms),
        "duration_ms": int(end_ms - start_ms),
    }


def _parse_vad_segments(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        if all(isinstance(x, list) and len(x) == 2 for x in raw):
            out: list[dict[str, Any]] = []
            for index, pair in enumerate(raw):
                parsed = _segment(pair[0], pair[1], index)
                if parsed is not None:
                    out.append(parsed)
            return out

        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                for key in ("value", "text", "segments", "timestamp"):
                    value = item.get(key)
                    parsed = _parse_vad_segments(value)
                    if parsed:
                        out.extend(parsed)
                        break
        return out

    if isinstance(raw, dict):
        for key in ("value", "text", "segments", "timestamp"):
            parsed = _parse_vad_segments(raw.get(key))
            if parsed:
                return parsed
        if "start" in raw and "end" in raw:
            single = _segment(raw.get("start"), raw.get("end"), 0)
            return [single] if single is not None else []
    return []


def load_vad_model(
    *,
    model: str | None = None,
    backend: str | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
    force_reload: bool = False,
) -> dict[str, Any]:
    backends = resolve_backend_candidates(backend)
    loaded, model_name, selected_backend = _load_vad_model(
        backend_candidates=backends,
        requested_model=model,
        model_load_kwargs=model_load_kwargs,
        force_reload=force_reload,
    )
    return {
        "status": "ok",
        "model": model_name,
        "backend": selected_backend,
        "backend_candidates": backends,
        "cache_size": len(_vad_model_cache),
        "loaded": loaded is not None,
    }


def detect_speech_segments(
    path: str,
    *,
    media_type: str = "auto",
    model: str | None = None,
    backend: str | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_media_type = (media_type or "auto").strip().lower()
    if normalized_media_type == "video":
        audio_path, extracted = ensure_audio_input(path)
    elif normalized_media_type == "audio":
        if not is_audio(path):
            raise ValueError("media_type=audio but input is not a known audio file")
        audio_path, extracted = ensure_audio_input(path)
    elif normalized_media_type == "auto":
        if is_video(path):
            audio_path, extracted = ensure_audio_input(path)
        elif is_audio(path):
            audio_path, extracted = ensure_audio_input(path)
        else:
            raise ValueError("unsupported media type; pass a valid audio/video file")
    else:
        raise ValueError("media_type must be one of: auto|audio|video")

    backend_choices = resolve_backend_candidates(backend)
    vad_model, model_name, selected_backend = _load_vad_model(
        backend_candidates=backend_choices,
        requested_model=model,
        model_load_kwargs=model_load_kwargs,
    )

    kwargs: dict[str, Any] = {"input": str(audio_path), **(generate_kwargs or {})}
    raw = vad_model.generate(**kwargs)
    segments = _parse_vad_segments(raw)
    total_ms = sum(max(0, int(seg["duration_ms"])) for seg in segments)

    return {
        "segments": segments,
        "segment_count": len(segments),
        "speech_total_ms": total_ms,
        "backend": selected_backend,
        "model": model_name,
        "audio_path": str(audio_path),
        "audio_extracted": extracted,
        "raw_result": raw,
    }
