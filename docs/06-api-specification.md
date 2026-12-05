# 06 — API Specification

## CLI

`linguae <text>` → predicted language (single label). Flags follow the
shared CLI conventions (see `--help`).

## HTTP server (`linguae serve`)

`POST /api/detect` — body `{"text": "..."}` → `{text, language, confidence,
top_k}` (same JSON shape as `linguae --json`). `GET /health`, `/status`,
`/info`, `/openapi` describe the service; optional bearer auth via
`--token` / `LINGUAE_SERVE_TOKEN`.

## Site routes

`/` landing + demo; training visualisations under the docs section;
`/downloads`-style release links if present.
