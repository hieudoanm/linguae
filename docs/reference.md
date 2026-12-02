# Environment & stack — Linguae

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
