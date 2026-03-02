# mcp-funasr-stdio

A local `FastMCP` stdio server for FunASR audio/video transcription.

## Why this project

- Stdio-native for Codex MCP (`[mcp_servers.*]`) usage.
- Audio + video support (`ffmpeg` extraction for video).
- Automatic backend selection (`env override > cuda > mps > vulkan(if torch-supported) > cpu`).
- Lightweight tools designed for interactive resume/workflow agents.

## Tools

- `asr_detect_backend()`
- `asr_validate_media(path)`
- `asr_transcribe_audio(path, language='auto', timestamps=True)`
- `asr_transcribe_video(path, language='auto', timestamps=True)`

## Requirements

- Python 3.10+
- `uv`
- `ffmpeg` in PATH

## Install

```bash
uv sync
```

## Run

```bash
uv run funasr-mcp
```

## Codex MCP config

```toml
[mcp_servers.funasr]
command = "uv"
args = ["run", "--project", "D:/path/to/mcp-funasr-stdio", "funasr-mcp"]
enabled = true
startup_timeout_sec = 30
tool_timeout_sec = 120
```

## Development

```bash
uv run python -m py_compile src/funasr_mcp/*.py
```
