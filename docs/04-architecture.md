# 04 — Architecture

- **Training path** — `data/` datasets (Tatoeba/WiLI) → Candle
  character-level CNN training → model artifact consumed by inference.
- **Inference path** — CLI binary / Tauri app load the trained model and
  predict one language per string; pure local compute.
- **Desktop app** — Tauri shell + frontend calling the Rust inference
  core.
- **Landing** — `packages/landing` Next.js static export → GitHub Pages.
- **Crates** — workspace under `crates/` separating data prep, model,
  training and inference concerns.

---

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
`turbo.json`); the Rust side is a Cargo workspace rooted at the repository root (`Cargo.toml`)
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
