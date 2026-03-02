from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backend import detect_backend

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


_model_cache: dict[tuple[str, str], Any] = {}


def _model_candidates() -> list[str]:
    env_model = os.environ.get("FUNASR_MODEL", "").strip()
    candidates = [env_model] + DEFAULT_MODEL_CANDIDATES
    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if not item:
            continue
        resolved_candidates: list[str]
        alias = MODEL_ALIAS.get(item, "")
        if alias:
            resolved_candidates = [alias]
        else:
            resolved_candidates = [item]
        for mapped in resolved_candidates:
            if not mapped:
                continue
            if mapped in seen:
                continue
            seen.add(mapped)
            out.append(mapped)
    return out


def _load_model(backend: str) -> tuple[Any, str]:
    try:
        from funasr import AutoModel  # type: ignore
    except Exception as exc:
        raise RuntimeError("funasr package is not available") from exc

    errors: list[str] = []
    for model_name in _model_candidates():
        cache_key = (backend, model_name)
        if cache_key in _model_cache:
            return _model_cache[cache_key], model_name
        try:
            model = AutoModel(model=model_name, device=backend, disable_update=True)
            _model_cache[cache_key] = model
            return model, model_name
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")
            continue

    raise RuntimeError("failed to load funasr model: " + " | ".join(errors))


def _parse_segments(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def _extract_result(raw: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(raw, list) and raw:
        first = raw[0]
        if isinstance(first, dict):
            text = str(first.get("text", "")).strip()
            segments = _parse_segments(first.get("timestamp", []))
            if not segments:
                alt = first.get("sentence_info", [])
                segments = _parse_segments(alt)
            return text, segments

    if isinstance(raw, dict):
        text = str(raw.get("text", "")).strip()
        segments = _parse_segments(raw.get("timestamp", []))
        return text, segments

    return str(raw).strip(), []


def transcribe_audio(path: str, *, language: str | None, timestamps: bool) -> TranscribeResult:
    audio = Path(path).expanduser().resolve()
    if not audio.exists():
        raise FileNotFoundError(f"audio file not found: {path}")

    backend = detect_backend().backend
    model, model_name = _load_model(backend)

    kwargs: dict[str, Any] = {"input": str(audio)}
    if language:
        kwargs["language"] = language

    raw = None
    try:
        raw = model.generate(**kwargs)
    except TypeError:
        # Some funasr model variants do not accept language.
        kwargs.pop("language", None)
        raw = model.generate(**kwargs)

    text, segments = _extract_result(raw)
    if not timestamps:
        segments = []

    return TranscribeResult(
        text=text,
        segments=segments,
        backend=backend,
        model=model_name,
    )
