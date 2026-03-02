from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backend import resolve_backend_candidates

DEFAULT_MODEL_CANDIDATES = [
    "funasr-nano",
    "paraformer-zh",
    "iic/SenseVoiceSmall",
    "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
]

MODEL_ALIAS = {
    "funasr-nano": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "paraformer-zh": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
}


@dataclass
class TranscribeResult:
    text: str
    segments: list[dict[str, Any]]
    backend: str
    model: str
    raw_result: Any | None = None


_model_cache: dict[tuple[str, str, tuple[tuple[str, str], ...]], Any] = {}
_model_cache_lock = threading.Lock()


def _stable_kwargs_key(model_load_kwargs: dict[str, Any] | None) -> tuple[tuple[str, str], ...]:
    if not model_load_kwargs:
        return tuple()
    flattened: list[tuple[str, str]] = []
    for key, value in sorted(model_load_kwargs.items(), key=lambda item: item[0]):
        flattened.append((str(key), repr(value)))
    return tuple(flattened)


def _resolve_model_alias(model_name: str) -> str:
    return MODEL_ALIAS.get(model_name, model_name)


def _model_candidates(requested_model: str | None) -> list[str]:
    env_model = os.environ.get("FUNASR_MODEL", "").strip()
    candidates = [requested_model or "", env_model] + DEFAULT_MODEL_CANDIDATES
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


def list_asr_models(default_model: str | None = None) -> dict[str, Any]:
    resolved_default = _resolve_model_alias(
        default_model or os.environ.get("FUNASR_MODEL", "").strip() or "funasr-nano"
    )
    return {
        "default": resolved_default,
        "candidates": _model_candidates(default_model),
        "aliases": MODEL_ALIAS,
    }


def _auto_model_kwargs(model_load_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    kwargs = dict(model_load_kwargs or {})
    kwargs.setdefault("disable_update", True)
    return kwargs


def _load_model(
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
                with _model_cache_lock:
                    cached = _model_cache.get(cache_key)
                if cached is not None:
                    return cached, model_name, backend
            try:
                model = AutoModel(model=model_name, device=backend, **kwargs)
                with _model_cache_lock:
                    _model_cache[cache_key] = model
                return model, model_name, backend
            except Exception as exc:
                errors.append(f"backend={backend}, model={model_name}: {exc}")
                continue

    raise RuntimeError("failed to load funasr model: " + " | ".join(errors))


def clear_asr_model_cache() -> int:
    with _model_cache_lock:
        size = len(_model_cache)
        _model_cache.clear()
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


def _to_segment_dict(item: dict[str, Any], index: int) -> dict[str, Any] | None:
    start = item.get("start")
    end = item.get("end")
    start_ms = _numeric(start)
    end_ms = _numeric(end)
    if start_ms is None and "start_ms" in item:
        start_ms = _numeric(item.get("start_ms"))
    if end_ms is None and "end_ms" in item:
        end_ms = _numeric(item.get("end_ms"))

    out: dict[str, Any] = {"index": index}
    if isinstance(item.get("text"), str):
        out["text"] = item["text"].strip()
    if start_ms is not None:
        out["start_ms"] = int(start_ms)
    if end_ms is not None:
        out["end_ms"] = int(end_ms)
    if len(out) == 1:
        return None
    return out


def _parse_timestamps(payload: Any) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    if isinstance(payload, list):
        if all(isinstance(x, list) and len(x) == 2 for x in payload):
            for index, pair in enumerate(payload):
                start_ms = _numeric(pair[0])
                end_ms = _numeric(pair[1])
                if start_ms is None or end_ms is None:
                    continue
                segments.append(
                    {
                        "index": index,
                        "start_ms": int(start_ms),
                        "end_ms": int(end_ms),
                    }
                )
            return segments
        for index, item in enumerate(payload):
            if isinstance(item, dict):
                normalized = _to_segment_dict(item, index)
                if normalized is not None:
                    segments.append(normalized)
    elif isinstance(payload, dict):
        normalized = _to_segment_dict(payload, 0)
        if normalized is not None:
            segments.append(normalized)
    return segments


def _extract_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        if isinstance(raw.get("text"), str):
            return raw["text"].strip()
        return str(raw).strip()
    if isinstance(raw, list):
        texts: list[str] = []
        for item in raw:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                text = item["text"].strip()
                if text:
                    texts.append(text)
        if texts:
            return "\n".join(texts)
        return str(raw).strip()
    return str(raw).strip()


def _extract_segments(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        merged: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            for key in ("timestamp", "sentence_info", "value", "segments"):
                payload = item.get(key)
                parsed = _parse_timestamps(payload)
                if parsed:
                    merged.extend(parsed)
                    break
            if "start" in item and "end" in item:
                single = _to_segment_dict(item, len(merged))
                if single is not None:
                    merged.append(single)
        if merged:
            return merged
        return _parse_timestamps(raw)

    if isinstance(raw, dict):
        for key in ("timestamp", "sentence_info", "value", "segments"):
            parsed = _parse_timestamps(raw.get(key))
            if parsed:
                return parsed
        return _parse_timestamps(raw)

    return []


def _extract_result(raw: Any) -> tuple[str, list[dict[str, Any]]]:
    return _extract_text(raw), _extract_segments(raw)


def load_asr_model(
    *,
    model: str | None = None,
    backend: str | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
    force_reload: bool = False,
) -> dict[str, Any]:
    backends = resolve_backend_candidates(backend)
    loaded, model_name, selected_backend = _load_model(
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
        "cache_size": len(_model_cache),
        "loaded": loaded is not None,
    }


def transcribe_audio(
    path: str,
    *,
    language: str | None,
    timestamps: bool,
    model: str | None = None,
    backend: str | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    model_load_kwargs: dict[str, Any] | None = None,
) -> TranscribeResult:
    audio = Path(path).expanduser().resolve()
    if not audio.exists():
        raise FileNotFoundError(f"audio file not found: {path}")

    backend_choices = resolve_backend_candidates(backend)
    model_obj, model_name, selected_backend = _load_model(
        backend_candidates=backend_choices,
        requested_model=model,
        model_load_kwargs=model_load_kwargs,
    )

    kwargs: dict[str, Any] = {"input": str(audio), **(generate_kwargs or {})}
    if language:
        kwargs["language"] = language

    raw: Any = None
    try:
        raw = model_obj.generate(**kwargs)
    except TypeError:
        # Some funasr model variants do not accept language.
        kwargs.pop("language", None)
        raw = model_obj.generate(**kwargs)

    text, segments = _extract_result(raw)
    if not timestamps:
        segments = []

    return TranscribeResult(
        text=text,
        segments=segments,
        backend=selected_backend,
        model=model_name,
        raw_result=raw,
    )
