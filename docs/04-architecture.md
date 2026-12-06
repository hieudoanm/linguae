# 04 — Architecture

- **Training path** — `data/` datasets (Tatoeba/WiLI) → Candle
  character-level CNN training → model artifact consumed by inference.
- **Inference path** — CLI binary loads the trained model and
  predicts one language per string; pure local compute.
- **Landing** — `packages/landing` Next.js static export → GitHub Pages.
- **Crates** — workspace under `crates/` separating data prep, model,
  training and inference concerns.

---

## Architecture

### Monorepo layout

```
linguae/
├── crates/                     # Rust workspace (CLI + inference)
│   ├── linguae-core/           # Artifact loading (.pt or directory),
│   │                           # preprocessing, CharCNN (Candle)
│   └── linguae-cli/            # `linguae` binary (clap)
├── packages/
│   ├── pipelines/              # Pipeline implementations
│   │   ├── data/written/       # `linguae-data` dataset conversion + corpora
│   │   │   └── datasets/       # Raw and processed datasets
│   │   │       ├── csv/tatoeba.tsv        # Short sentences (id, language, text)
│   │   │       ├── csv/wili-2018.csv      # Long texts (text, language)
│   │   │       ├── csv/wili-2018-words.csv # Frequent words (text, language, count)
│   │   │       └── processed/labels.json
│   │   ├── rust/written/        # `linguae-train` Rust training pipeline
│   │   │   ├── artifacts/linguae/  # Exported artifact (config.json,
│   │   │   │                     # vocabulary.json, labels.json,
│   │   │   │                     # model.safetensors, metrics.json,
│   │   │   │                     # manifest.json, CSVs)
│   │   │   ├── artifacts/images/   # Training plots (SVG)
│   │   │   └── export/             # Python (uv) script exporting model formats
│   │   ├── rust/sign/           # `signers-rs` — ASL features/train/infer
│   │   ├── python/written/      # `linguae-train-py` PyTorch port
│   │   ├── python/sign/         # `signers-pipeline` — ASL extract/train/test/convert
│   │   └── data/sign/us/           # ASL alphabet JPGs (<LABEL>/*.jpg)
│   └── landing/                # Project website: docs, blog, downloads
│                               # (Next.js static export → out/, GitHub Pages)
├── scripts/                    # install.sh / install-local.sh (CLI installers)
├── .github/workflows/ci.yaml   # CI + GitHub release
├── AGENTS.md
└── LICENSE
```

The JS side is managed with pnpm workspaces + Turbo (`pnpm-workspace.yaml`,
`turbo.json`); the Rust side is a Cargo workspace rooted at the repository root (`Cargo.toml`)
with members `linguae-core`, `linguae-cli` (package/bin name
`linguae`), and the Rust pipeline crates `linguae-data`, `linguae-train`,
`signers-pipeline` under `packages/pipelines/`; the Python projects there
are self-contained uv projects outside the workspace.

### Pipeline

1. **Data**: `packages/pipelines/data/written` converts `packages/pipelines/data/written/datasets/txt/wili-2018/*.txt` to `packages/pipelines/data/written/datasets/csv/wili-2018.csv` (long texts), `packages/pipelines/data/written/datasets/csv/tatoeba.tsv` to `packages/pipelines/data/written/datasets/csv/tatoeba.csv` (short sentences), and extracts `packages/pipelines/data/written/datasets/csv/wili-2018-words.csv` (frequent words per language)
2. **Train**: `packages/pipelines/rust/written` loads the three sources, aliases labels, drops conflicting/duplicate texts, subsamples sentence sources per source and words per language, trains the CharCNN with Candle, and writes `packages/pipelines/data/written/datasets/processed/labels.json` plus `packages/pipelines/rust/written/artifacts/images/*.svg`
3. **Export**: Build the artifact directory `packages/pipelines/rust/written/artifacts/linguae` containing `config.json`, `vocabulary.json`, `labels.json`, `model.safetensors`, `metrics.json`, `manifest.json`, and evaluation CSVs
4. **Serve (CLI)**: `crates/linguae-cli` exposes the `linguae` command (clap) which loads the artifact directly and predicts one language per string; `linguae serve` exposes the same detection over HTTP (`POST /api/detect`).
5. **Site**: `packages/landing` builds the docs/blog/downloads site as a static export deployed to GitHub Pages.

### Entry Points

- Command: `linguae` (via `crates/linguae-cli`)
  - Behavior: reads text, a file, or stdin and prints a language code (ISO 639-3).
- Command: `linguae-data` (via `packages/pipelines/data/written`)
  - Behavior: dataset conversion and word extraction.
- Command: `linguae-train` (via `packages/pipelines/rust/written`)
  - Behavior: trains, converts legacy artifacts, or verifies an artifact.
- Website: `packages/landing` (`pnpm run dev` / `pnpm run build` → `out/`).
