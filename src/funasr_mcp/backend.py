from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BackendReport:
    backend: str
    candidates: list[str]
    reason: str


def _normalize_backend(raw: str) -> str:
    value = raw.strip().lower()
    aliases = {
        "coreml": "mps",
        "metal": "mps",
        "apple": "mps",
        "vk": "vulkan",
    }
    return aliases.get(value, value)


def _torch_probe() -> tuple[bool, bool]:
    try:
        import torch  # type: ignore
    except Exception:
        return False, False

    cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    mps = bool(
        hasattr(torch, "backends")
        and getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
    )
    return cuda, mps


def _torch_vulkan_probe() -> bool:
    try:
        import torch  # type: ignore
    except Exception:
        return False

    backends = getattr(torch, "backends", None)
    if backends is None:
        return False
    vulkan_backend = getattr(backends, "vulkan", None)
    if vulkan_backend is None:
        return False
    is_available = getattr(vulkan_backend, "is_available", None)
    if callable(is_available):
        try:
            return bool(is_available())
        except Exception:
            return False
    return False


def backend_candidates() -> list[str]:
    forced = os.environ.get("FUNASR_BACKEND", "").strip()
    if forced:
        return [_normalize_backend(forced), "cpu"]

    candidates: list[str] = []
    cuda_ok, mps_ok = _torch_probe()

    if cuda_ok:
        candidates.append("cuda")

    if mps_ok or sys.platform == "darwin":
        candidates.append("mps")

    if _torch_vulkan_probe():
        candidates.append("vulkan")

    candidates.append("cpu")

    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        key = _normalize_backend(item)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def detect_backend() -> BackendReport:
    candidates = backend_candidates()
    selected = candidates[0] if candidates else "cpu"
    forced = os.environ.get("FUNASR_BACKEND", "").strip()

    if forced:
        reason = "selected by FUNASR_BACKEND override"
    elif selected == "cuda":
        reason = "torch cuda available"
    elif selected == "mps":
        reason = "apple mps/coreml candidate"
    elif selected == "vulkan":
        reason = "vulkan candidate detected"
    else:
        reason = "fallback to cpu"

    return BackendReport(backend=selected, candidates=candidates, reason=reason)


def backend_report_dict(model: str | None = None) -> dict[str, Any]:
    report = detect_backend()
    return {
        "backend": report.backend,
        "candidates": report.candidates,
        "reason": report.reason,
        "model": model or os.environ.get("FUNASR_MODEL", "funasr-nano"),
    }


def assert_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but not found in PATH")


def run_ffmpeg_extract(input_path: str, output_path: str) -> None:
    assert_ffmpeg()
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        output_path,
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        raise RuntimeError(f"ffmpeg extract failed: {stderr}")
