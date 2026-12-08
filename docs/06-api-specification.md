# 06 — API Specification

## CLI

`linguae <text>` → predicted language (single label). Flags follow the
shared CLI conventions (see `--help`).

## HTTP server (`linguae serve`)

`POST /api/detect` — body `{"text": "..."}` → `{text, language, confidence,
top_k}` (same JSON shape as `linguae --json`). `POST /api/transcribe` —
body `{"input": "<path-or-url>", "format": ..., "detect": ...}` →
`{"text": <rendered transcript>, "language"?, "confidence"?}` (see
`docs/transcribe.md`). `GET /health`, `/status`,
`/info`, `/openapi` describe the service; optional bearer auth via
`--token` / `LINGUAE_SERVE_TOKEN`.

## Transcription (`linguae transcribe`)

`linguae transcribe (--file <PATH> | --url <URL>) [OPTIONS]` — local
whisper.cpp transcription to `txt`/`srt`/`vtt`/`json` on stdout or `-o`.
Full flag reference: `docs/transcribe.md`. The same pipeline backs
`/api/transcribe` and the MCP `transcribe`/`list_models` tools.

## Site routes

`/` landing + demo; training visualisations under the docs section;
`/downloads`-style release links if present.
