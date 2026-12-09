# AGENTS.md — crates/voice-cli (`voice`)

The `voice` binary: language detection over text/files/stdin, an HTTP API
(`serve`), `mcp`/`mcp_http` transports, the `transcribe` subcommand
(local whisper.cpp transcription merged from the transcribers project),
`dictate` (microphone → whisper → history), and `tui` (ratatui interface,
backed by `voice-dictate`/`voice-dictate-tui`).
Thin clap layer over `voice-core`; artifacts resolve via `--artifact` /
`VOICE_ARTIFACT_DIR`, discovered `models/voice.pt` / `artifacts/voice`,
or the model embedded in the binary.

## Commands

```bash
cargo run --release -p voice -- "Bonjour le monde"
cargo run --release -p voice -- serve --addr 127.0.0.1:8080
cargo run --release -p voice -- mcp
cargo run --release -p voice -- transcribe --file media.mp4 --detect
cargo run --release -p voice -- dictate --until-enter
cargo run --release -p voice -- tui
cargo test -p voice
```

`serve` endpoints: `POST /api/detect` (`{"text": "..."}`),
`POST /api/transcribe` (`{"input": "<path-or-url>", ...}`), `GET /health`,
`/status`, `/info`, `/openapi`; optional bearer auth via `--token` /
`VOICE_SERVE_TOKEN`.

## Conventions

- Artifact path resolution order is contractual (flag → env → discovered
  `models/voice.pt` → `artifacts/voice` → embedded `voice.pt`) —
  do not reorder.
- JSON output must stay stable; the landing page, MCP clients, and the
  serve API consumers parse it.
- `src/transcribe.rs` owns the whole transcription pipeline (yt-dlp
  download, ffmpeg extract, whisper, render) shared by the subcommand,
  `serve /api/transcribe`, and the MCP `transcribe`/`list_models` tools —
  never duplicate pipeline logic. Diagnostics go to stderr; stdout carries
  only transcript data. `--detect` runs the voice artifact on the plain
  transcript via `voice-core`.

## Validation

`cargo test -p voice`; smoke-run `serve` and `curl` the endpoints.
