# AGENTS.md — linguae

Local-first language identification: a character-level CNN trained from
scratch with Candle, shipped as a Rust CLI (`linguae`) and a landing site. No pretrained models, external inference APIs,
or other ML frameworks. Detailed docs: `docs/04-architecture.md` (monorepo,
pipeline, entry points), `docs/reference.md` (env vars, stack),
`docs/12-operations.md` (CI, code style).

## Structure

- `crates/` — Cargo workspace: `linguae-core` (artifact loading — `.pt`
  bundle or directory — preprocessing, CharCNN), `linguae-cli` (`linguae`
  binary: detection, `serve` HTTP API, `mcp`/`mcp_http` servers, and the
  `transcribe` subcommand), `linguae-ffmpeg`/`linguae-models`/`linguae-whisper`
  (transcription libs — ffmpeg wrappers, whisper model cache, whisper.cpp
  bindings; merged from the former `transcribers` repo)
- `packages/pipelines/` — pipeline implementations grouped by domain and
  language: `data/written/` (`linguae-data` dataset conversion + corpora
  `datasets/`), `rust/written/` (`linguae-train` training pipeline,
  `artifacts/`, `export/`), `python/written/` (`linguae-train-py`, PyTorch
  port); `data/sign/us/` (ASL JPGs), `python/sign/` (`signers-pipeline`,
  uv), `rust/sign/` (`signers-rs`) — the ASL pipelines migrated from the
  `signers` repo
- `packages/landing/` — docs/blog/downloads site → GitHub Pages
  (`basePath: "/linguae"`)
- `scripts/` — `install.sh` / `install-local.sh` CLI installers
- `.github/workflows/ci.yaml` — CI + GitHub release

## Commands

```bash
# Data preparation
cargo run --release -p linguae-data -- all

# Training and export
cargo run --release -p linguae-train -- train
cargo run --release -p linguae-train -- verify --device cpu

# Rust workspace
cargo test --workspace
cargo build --release -p linguae
./target/release/linguae "Bonjour tout le monde"
./target/release/linguae transcribe --file media.mp4 --detect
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
- Env vars: `LINGUAE_DATA_DIR`, `LINGUAE_ARTIFACT_DIR`, `LINGUAE_DEVICE`,
  `LINGUAE_MODEL_DIR` (whisper models; full list in `docs/reference.md`).
- `linguae transcribe` docs: `docs/transcribe.md`. Transcription is
  GPL-compatible only via the `yt-dlp` crate — the workspace is
  GPL-3.0-only; do not add copyleft-incompatible deps.

## Validation

`cargo test --workspace` + clippy/fmt clean; `pnpm typecheck`/`lint`/`test`
per package; landing `pnpm build` produces `out/`.
