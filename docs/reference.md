# Environment & stack — Linguae

## Environment Variables

- `LINGUAE_DATA_DIR`: Dataset directory (default: `packages/pipelines/data/written/datasets`).
- `LINGUAE_ARTIFACT_DIR`: Artifact directory (default: `packages/pipelines/rust/written/artifacts/linguae`); honoured by the CLI (`--artifact` env fallback).
- `LINGUAE_DEVICE`: Inference device for the CLI `--device` flag (`cpu`, `cuda`, or `metal`, `mps` alias).
- `LINGUAE_SERVE_TOKEN`: Bearer token required by `linguae serve` endpoints.
- `LINGUAE_MODEL_DIR`: Directory holding whisper `.bin` model files for `linguae transcribe` (default: `~/.cache/linguae/models`; yt-dlp binary installs to `~/.cache/linguae/dlp`).
- Training honours the same `LINGUAE_*` variables as the previous Python
  trainer; see `packages/pipelines/rust/written/README.md` for the full list.
- The Rust CLI resolves artifacts relative to `--artifact`, `LINGUAE_ARTIFACT_DIR`, the current directory and its parents, or the executable and its parents.

## Tech Stack

### Runtime

- **Rust** 1.85+ for the CLI, data pipeline, and training (`cargo`, Candle, clap, plotters)
- **Node.js** 26.x + **pnpm** 12.x for the landing site (Next.js 16, React 19, Tailwind CSS v4)
- **Python** + **uv** only for the model export script in `packages/pipelines/rust/written/export`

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
