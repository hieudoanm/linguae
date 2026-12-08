# AGENTS.md — crates/linguae-cli (`linguae`)

The `linguae` binary: language detection over text/files/stdin, an HTTP API
(`serve`), `mcp`/`mcp_http` transports, and the `transcribe` subcommand
(local whisper.cpp transcription merged from the transcribers project).
Thin clap layer over `linguae-core`; artifacts resolve via `--artifact` /
`LINGUAE_ARTIFACT_DIR`, discovered `models/linguae.pt` / `artifacts/linguae`,
or the model embedded in the binary.

## Commands

```bash
cargo run --release -p linguae -- "Bonjour le monde"
cargo run --release -p linguae -- serve --addr 127.0.0.1:8080
cargo run --release -p linguae -- mcp
cargo run --release -p linguae -- transcribe --file media.mp4 --detect
cargo test -p linguae
```

`serve` endpoints: `POST /api/detect` (`{"text": "..."}`),
`POST /api/transcribe` (`{"input": "<path-or-url>", ...}`), `GET /health`,
`/status`, `/info`, `/openapi`; optional bearer auth via `--token` /
`LINGUAE_SERVE_TOKEN`.

## Conventions

- Artifact path resolution order is contractual (flag → env → discovered
  `models/linguae.pt` → `artifacts/linguae` → embedded `linguae.pt`) —
  do not reorder.
- JSON output must stay stable; the landing page, MCP clients, and the
  serve API consumers parse it.
- `src/transcribe.rs` owns the whole transcription pipeline (yt-dlp
  download, ffmpeg extract, whisper, render) shared by the subcommand,
  `serve /api/transcribe`, and the MCP `transcribe`/`list_models` tools —
  never duplicate pipeline logic. Diagnostics go to stderr; stdout carries
  only transcript data. `--detect` runs the linguae artifact on the plain
  transcript via `linguae-core`.

## Validation

`cargo test -p linguae`; smoke-run `serve` and `curl` the endpoints.
