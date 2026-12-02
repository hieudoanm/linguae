# AGENTS.md

## Project Overview

Linguae is a local-first language identification project. It trains a
character-level CNN from scratch with Candle and ships a command-line tool that
detects the language of text. No pretrained models, external inference APIs, or
other ML frameworks are used.

**Problem:** Reliable language identification should run locally without
network calls or pretrained weights.
**Solution:** A character-level CNN trained on Tatoeba (short sentences),
WiLI-2018 (long paragraphs), and a per-language WiLI word dataset, consumed by a
small Rust CLI binary and a Next.js + Tauri desktop app. Training, data
preparation, and inference all run in Rust.

## Architecture

### Monorepo layout

```
linguae/
├── packages/
│   ├── desktop/                # Next.js + Tauri desktop app
│   │   ├── src/                # Next.js UI (static export → out/)
│   │   └── src-tauri/          # Tauri shell (Rust) — `greet` + `detect` commands
│   └── landing/                # Project website: docs, blog, downloads
│                               # (Next.js static export → out/, GitHub Pages)
├── crates/                     # Rust workspace
│   ├── linguae-core/           # Artifact loading, preprocessing, CharCNN (Candle)
│   ├── linguae-cli/            # `linguae` binary (clap)
│   ├── linguae-data/           # Dataset conversion + word extraction (`linguae-data`)
│   │   └── data/               # Raw and processed datasets
│   │       ├── csv/tatoeba.tsv        # Short sentences (id, language, text)
│   │       ├── csv/wili-2018.csv      # Long texts (text, language)
│   │       ├── csv/wili-2018-words.csv # Frequent words (text, language, count)
│   │       └── processed/labels.json
│   └── linguae-train/          # Rust training pipeline (`linguae-train`)
│       ├── artifacts/linguae/  # Exported artifact (config.json, vocabulary.json,
│       │                       # labels.json, model.safetensors, metrics.json,
│       │                       # manifest.json, CSVs)
│       ├── artifacts/images/   # Training plots (SVG)
│       └── export/             # Python (uv) script exporting model formats
├── scripts/                    # install.sh / install-local.sh (CLI installers)
├── .github/workflows/ci.yaml   # CI + GitHub release
├── AGENTS.md
├── LICENSE
└── README.md
```

The JS side is managed with pnpm workspaces + Turbo (`pnpm-workspace.yaml`,
`turbo.json`); the Rust side is a Cargo workspace rooted at `crates/Cargo.toml`
with members `linguae-core`, `linguae-cli` (package/bin name `linguae`),
`linguae-data`, and `linguae-train`.

### Pipeline

1. **Data**: `crates/linguae-data` converts `crates/linguae-data/data/txt/wili-2018/*.txt` to `crates/linguae-data/data/csv/wili-2018.csv` (long texts), `crates/linguae-data/data/csv/tatoeba.tsv` to `crates/linguae-data/data/csv/tatoeba.csv` (short sentences), and extracts `crates/linguae-data/data/csv/wili-2018-words.csv` (frequent words per language)
2. **Train**: `crates/linguae-train` loads the three sources, aliases labels, drops conflicting/duplicate texts, subsamples sentence sources per source and words per language, trains the CharCNN with Candle, and writes `crates/linguae-data/data/processed/labels.json` plus `crates/linguae-train/artifacts/images/*.svg`
3. **Export**: Build the artifact directory `crates/linguae-train/artifacts/linguae` containing `config.json`, `vocabulary.json`, `labels.json`, `model.safetensors`, `metrics.json`, `manifest.json`, and evaluation CSVs
4. **Serve (CLI)**: `crates/linguae-cli` exposes the `linguae` command (clap) which loads the artifact directly and predicts one language per string.
5. **Serve (Desktop)**: `packages/desktop/src-tauri` exposes `detect`/`greet` Tauri commands that load the same artifact via `linguae-core`; the Next.js UI calls them from the frontend.
6. **Site**: `packages/landing` builds the docs/blog/downloads site as a static export deployed to GitHub Pages.

### Entry Points

- Command: `linguae` (via `crates/linguae-cli`)
  - Behavior: reads text, a file, or stdin and prints a language code (ISO 639-3).
- Command: `linguae-data` (via `crates/linguae-data`)
  - Behavior: dataset conversion and word extraction.
- Command: `linguae-train` (via `crates/linguae-train`)
  - Behavior: trains, converts legacy artifacts, or verifies an artifact.
- Tauri commands (via `packages/desktop/src-tauri`)
  - `detect(text, top_k)` → `{ text, language, confidence, top_k }`;
    `greet(name)` → greeting string.
- Website: `packages/landing` (`pnpm run dev` / `pnpm run build` → `out/`).

## Environment Variables

- `LINGUAE_DATA_DIR`: Dataset directory (default: `crates/linguae-data/data`).
- `LINGUAE_ARTIFACT_DIR`: Artifact directory (default: `crates/linguae-train/artifacts/linguae`); honoured by the CLI (`--artifact` env fallback) and the desktop app.
- `LINGUAE_DEVICE`: Inference device for the desktop app (default: `cpu`); the CLI uses `--device` (`cpu`, `cuda`, or `metal`, `mps` alias).
- Training honours the same `LINGUAE_*` variables as the previous Python
  trainer; see `crates/linguae-train/README.md` for the full list.
- The Rust CLI resolves artifacts relative to `--artifact`, `LINGUAE_ARTIFACT_DIR`, the current directory and its parents, or the executable and its parents.

## Tech Stack

### Runtime

- **Rust** 1.85+ for the CLI, data pipeline, and training (`cargo`, Candle, clap, plotters)
- **Node.js** 26.x + **pnpm** 12.x for the desktop app and landing site (Next.js 16, React 19, Tailwind CSS v4, Tauri 2)
- **Python** + **uv** only for the model export script in `crates/linguae-train/export`

### Core Dependencies

| Package       | Version  | Purpose                                   |
| ------------- | -------- | ----------------------------------------- |
| `candle-core` | `0.11.1` | Tensor runtime (training + CLI inference) |
| `candle-nn`   | `0.11.1` | Layers, optimizers, safetensors           |
| `plotters`    | `0.3`    | SVG training plots                        |
| `clap`        | `4.6`    | CLI framework                             |

### Tooling

- **Rust**: `cargo` (workspace in `crates/`)
- **JS**: `pnpm` workspaces + `turbo` (`packages/*`)
- **CI/CD**: GitHub Actions (`.github/workflows/ci.yaml`)
- **Release**: `gh release` via GitHub Actions -> GitHub Releases tagged `latest`

## Build & Test

```bash
# Data preparation
cd crates
cargo run --release -p linguae-data -- all

# Training and export
cargo run --release -p linguae-train -- train
cargo run --release -p linguae-train -- verify --device cpu

# Rust workspace (CLI + data + training)
cd crates
cargo test --workspace
cargo build --release -p linguae
./target/release/linguae "Bonjour tout le monde"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Desktop app (Next.js + Tauri)
cd packages/desktop
pnpm install
pnpm run typecheck
pnpm run lint
pnpm run test:run
pnpm run tauri        # dev mode
pnpm run tauri:build  # production bundles

# Landing site
cd packages/landing
pnpm install
pnpm run typecheck
pnpm run lint
pnpm run build        # static export → out/
```

## GitHub Actions (`.github/workflows/ci.yaml`)

CI workflow runs on push/PR to master:

1. **cli-quality**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`
2. **cli-build**: `cargo build --release -p linguae` on Linux/macOS (arm64 + Intel)/Windows (skipped on PRs; binaries uploaded for the release job)
3. **desktop-quality**: `pnpm install --frozen-lockfile`, typecheck, lint, `vitest run` in `packages/desktop`
4. **desktop-build**: `pnpm run build` → `packages/desktop/out` artifact (non-PR only)
5. **desktop-tauri**: `tauri build` bundles (deb/rpm/AppImage, dmg/app, msi/nsis) per OS (non-PR only)
6. **model-build**: `uv run python export_models.py` in `crates/linguae-train/export` → model exports artifact
7. **landing-build / landing-deploy**: landing typecheck, lint, `next build` → `out/`; deployed to GitHub Pages on master

On push to master, the release job downloads the CLI binaries, desktop bundles,
and model exports, normalizes asset names, and creates/updates the `latest`
GitHub Release via `gh release` (old assets are deleted first).

## Code Style

- Rust 1.85+ for the CLI, data pipeline, and training
- TypeScript/React for the desktop app and landing site
- Keep files under ~200 lines
- Minimal, focused implementation
- Formatting via `cargo fmt` (Rust), `prettier`/`eslint` (JS/TS)
- Linting via `cargo clippy` (Rust), `eslint` (JS/TS)
