# AGENTS.md — voice

Local-first language identification: a character-level CNN trained from
scratch with Candle, shipped as a Rust CLI (`voice`) and a landing site. No pretrained models, external inference APIs,
or other ML frameworks. Detailed docs: `docs/04-architecture.md` (monorepo,
pipeline, entry points), `docs/reference.md` (env vars, stack),
`docs/12-operations.md` (CI, code style).

## Structure

- `crates/` — Cargo workspace: `voice-core` (artifact loading — `.pt`
  bundle or directory — preprocessing, CharCNN), `voice-cli` (`voice`
  binary: detection, `serve` HTTP API, `mcp`/`mcp_http` servers, and the
  `transcribe` subcommand), `voice-dictate`/`voice-dictate-tui` (microphone
  dictation: ffmpeg capture, in-process whisper, SQLite history/dictionary/
  settings; `voice dictate` and `voice tui`), `voice-ffmpeg`/
  `voice-models`/`voice-whisper` (transcription libs — ffmpeg wrappers,
  whisper model cache, whisper.cpp bindings; merged from the former
  `transcribers` repo)
- `packages/pipelines/` — pipeline implementations grouped by domain and
  language: `data/written/` (`voice-data` dataset conversion + corpora
  `datasets/`), `rust/written/` (`voice-train` training pipeline,
  `artifacts/`, `export/`), `python/written/` (`voice-train-py`, PyTorch
  port); `data/sign/us/` (ASL JPGs), `python/sign/` (`signers-pipeline`,
  uv), `rust/sign/` (`signers-rs`) — the ASL pipelines migrated from the
  `signers` repo
- `packages/landing/` — docs/blog/downloads site → GitHub Pages
  (`basePath: "/voice"`)
- `scripts/` — `install.sh` / `install-local.sh` CLI installers
- `.github/workflows/ci.yaml` — CI + GitHub release

## Commands

```bash
# Data preparation
cargo run --release -p voice-data -- all

# Training and export
cargo run --release -p voice-train -- train
cargo run --release -p voice-train -- verify --device cpu

# Rust workspace
cargo test --workspace
cargo build --release -p voice
./target/release/voice "Bonjour tout le monde"
./target/release/voice transcribe --file media.mp4 --detect
./target/release/voice dictate --until-enter
./target/release/voice tui
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Landing site
cd packages/landing
pnpm install && pnpm run typecheck && pnpm run lint && pnpm run build
```

## Conventions

- Rust 1.85+ for CLI/data/training; TypeScript/React for the landing site.
- Keep files under ~200 lines; minimal, focused implementation.
- `cargo fmt` + `cargo clippy -D warnings` (Rust); `prettier`/`eslint`
  (JS/TS).
- Env vars: `VOICE_DATA_DIR`, `VOICE_ARTIFACT_DIR`, `VOICE_DEVICE`,
  `VOICE_MODEL_DIR` (whisper models; full list in `docs/reference.md`),
  `VOICE_DICTATE_DB` (dictation SQLite path).
- `voice transcribe` docs: `docs/transcribe.md`. Transcription is
  GPL-compatible only via the `yt-dlp` crate — the workspace is
  GPL-3.0-only; do not add copyleft-incompatible deps.

## Validation

`cargo test --workspace` + clippy/fmt clean; `pnpm typecheck`/`lint`/`test`
per package; landing `pnpm build` produces `out/`.
