# linguae

[![CI](https://github.com/hieudoanm/linguae/actions/workflows/ci.yaml/badge.svg?branch=master)](https://github.com/hieudoanm/linguae/actions/workflows/ci.yaml?branch=master) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Topics: `language-detection`, `rust`, `candle`, `machine-learning`, `cli`, `tauri`

**Detect the language of text with a local character-level model — no cloud, no pretrained weights, no network calls.**

Linguae is a local-first language identification project. It trains a
character-level CNN from scratch with Candle on the Tatoeba (short sentences),
WiLI-2018 (long paragraphs), and per-language WiLI word datasets and ships a
standalone command-line tool that predicts exactly one language per input
string. Everything runs on your own machine.

**Live demo:** <https://hieudoanm.github.io/linguae/>

![linguae demo](assets/demo/gif/demo.gif)

## Table of Contents

- [linguae](#linguae)
  - [Table of Contents](#table-of-contents)
  - [The Problem](#the-problem)
  - [The Solution](#the-solution)
  - [Features](#features)
  - [See It in Action](#see-it-in-action)
  - [Get Started](#get-started)
    - [Prerequisites](#prerequisites)
    - [Install the CLI](#install-the-cli)
    - [Train the model (optional)](#train-the-model-optional)
    - [Run](#run)
  - [Desktop App and Website](#desktop-app-and-website)
    - [Desktop app](#desktop-app)
    - [Landing site](#landing-site)
  - [Use Cases](#use-cases)
  - [Why This Project?](#why-this-project)
  - [Training Visualisations](#training-visualisations)
  - [Project Status and Trust](#project-status-and-trust)
  - [Community and Contributions](#community-and-contributions)
  - [Call to Action](#call-to-action)
  - [License](#license)

![Linguae — detect the language of text locally](assets/branding/png/og.png)

## The Problem

Language identification still depends on cloud APIs, pretrained weights, or
third-party services — none of which are acceptable for offline, privacy-sensitive,
or air-gapped workflows. Even open-source models often bundle large pretrained
backports that are hard to inspect or shrink.

## The Solution

Linguae trains a small character-level CNN from scratch with
[Candle](https://github.com/huggingface/candle) and ships a small Rust CLI
binary that runs inference with the same runtime. The model performs
**single-label classification per string**; it does not detect mixed-language
spans.

- **Local-first & private** — Inference runs entirely on your machine. Your text never leaves your environment.
- **From text to language in one command** — `linguae "Bonjour tout le monde"` prints `fra`.
- **Honest, task-aware model** — One language label per string, with optional confidence scores and top-k alternatives.
- **Reproducible by design** — Fixed random seed, pinned dependency versions, and a deterministic train/val/test split that groups exact duplicate texts within a single split.
- **No pretrained models** — The character-level CNN is trained from scratch on the Tatoeba, WiLI-2018, and WiLI word datasets.
- **Short and long input** — Tatoeba supplies short conversational sentences; WiLI-2018 supplies long sentences and paragraphs; the WiLI word dataset covers one- to few-word strings, all sharing one label space.

## Features

- **Character-level CNN** — Embedding, 1D convolutions (kernel sizes 3, 5, 7), masked max-pooling that ignores padding, and a fully connected classification head.
- **Single-label prediction** — One ISO 639-3 language code per input string.
- **Confidence & top-k** — `--confidence` appends a softmax score; `--json` emits JSON Lines with text, language, confidence, and alternatives.
- **Batch mode** — `--file PATH` classifies each non-empty line of a UTF-8 file.
- **Device selection** — `--device cpu`, `cuda`, or `metal` (`mps` is an alias for `metal`).
- **Standalone binary** — A small Rust binary distributed via GitHub Releases tagged `latest`; no Python runtime required.

## See It in Action

![Linguae demo](assets/demo/demo.png)

Or run the commands directly:

```bash
linguae "Bonjour tout le monde, comment allez-vous aujourd'hui dans ce beau monde"
# fra

linguae --confidence "Hello world, this is a longer English text to test language detection"
# eng	0.6114

printf 'Привет, мир, это более длинный русский текст' | linguae
# rus

linguae --json "Bonjour tout le monde, comment allez-vous ?"
# {"text": "Bonjour tout le monde, comment allez-vous ?", "language": "fra", "confidence": 0.826987, ...}
```

## Get Started

### Prerequisites

- [Rust](https://www.rust-lang.org/) 1.85+ (CLI, data pipeline, training)
- [Node.js](https://nodejs.org/) 26.x and [pnpm](https://pnpm.io/) 12.x (desktop app and landing site)
- [Python](https://www.python.org/) + [uv](https://github.com/astral-sh/uv) (optional, only for the model export script in `crates/linguae-train/export`)

### Install the CLI

```bash
cd crates
cargo build --release -p linguae
```

### Train the model (optional)

```bash
cd crates
cargo run --release -p linguae-data -- all   # build the WiLI, Tatoeba and word CSVs
cargo run --release -p linguae-train -- train
```

The trainer writes the artifact to `crates/linguae-train/artifacts/linguae` and
SVG plots to `crates/linguae-train/artifacts/images`.

### Run

```bash
crates/target/release/linguae "Bonjour tout le monde"
```

## Desktop App and Website

`packages/desktop` is a desktop app built with Next.js and
[Tauri](https://tauri.app/): the UI is a Next.js static export and a small Rust
shell exposes `greet` and `detect` commands that run inference with
`linguae-core` and the same artifact as the CLI. `packages/landing` is the
project website (docs, blog, downloads) — a Next.js static export deployed to
GitHub Pages.

### Desktop app

```bash
cd packages/desktop
pnpm install
pnpm run tauri          # dev mode
pnpm run tauri:build    # production bundles (Linux, macOS, Windows)
```

Or run just the web UI in a browser:

```bash
cd packages/desktop
pnpm install
pnpm run dev            # http://localhost:3000
pnpm run build          # static export → out/
```

The app resolves the artifact directory from `LINGUAE_ARTIFACT_DIR` (default:
`crates/linguae-train/artifacts/linguae`) and the inference device from
`LINGUAE_DEVICE` (default: `cpu`). The `detect` command takes the text and an
optional `top_k` and returns the predicted language, confidence, and
alternatives.

### Landing site

```bash
cd packages/landing
pnpm install
pnpm run dev            # dev server
pnpm run build          # static export → out/ (deployed to GitHub Pages)
```

The site is served at <https://hieudoanm.github.io/linguae/>.

## Use Cases

- **Rapid prototyping** — Detect the language of text snippets without setting up a full NLP pipeline.
- **Offline workflows** — Keep sensitive data on-device while classifying text.
- **Teaching & learning** — Explore character-level CNNs, train/val/test splitting, and evaluation end-to-end.
- **Model portability** — Ship a single binary that runs on any Linux machine without Python installed.

## Why This Project?

- **Focused scope** — Does one thing well: predict one language per string from a character-level CNN. No AutoML bloat, no pretrained weights.
- **Transparent** — Clear training pipeline, per-metric explanations, and reproducibility metadata.
- **Local-first** — Runs entirely on your machine; no vendor lock-in or external dependencies.
- **Production-minded demo** — Real Rust/Candle training and inference implementation with CI, linting, and GitHub Releases.

## Training Visualisations

The model is trained end-to-end on Tatoeba (short sentences) and WiLI-2018
(long paragraphs). The following visualisations are produced in
`crates/linguae-train/artifacts/images/`:

![Training curves](crates/linguae-train/artifacts/images/training_curves.svg)

![Confusion matrix](crates/linguae-train/artifacts/images/confusion_matrix.svg)

![Dataset quality](crates/linguae-train/artifacts/images/dataset_quality.svg)

![Accuracy by length](crates/linguae-train/artifacts/images/accuracy_by_length.svg)

## Project Status and Trust

- **Maturity:** Software demonstration (not intended for production safety-critical use).
- **Dataset:** Tatoeba short sentences plus WiLI-2018 long paragraphs, combined into one label space (235,000 WiLI examples before filtering).
- **Architecture:** Character-level CNN trained from scratch with Candle, exported as a small Rust CLI binary that runs inference with the same runtime.
- **License:** [MIT License](LICENSE) — see the `LICENSE` file for full terms.
- **Tech stack:** Rust 1.85+ (CLI, data pipeline, training; Candle, clap, plotters), Next.js + Tauri (desktop app), Next.js static export (landing site), pnpm + Turbo.
- **Note on text length:** The model is trained on both short Tatoeba sentences and long WiLI paragraphs, and it truncates inputs to its first 256 characters. Very short texts can still produce low-confidence or incorrect predictions.

## Community and Contributions

Contributions, bug reports, and feature suggestions are welcome. See:

- [AGENTS.md](AGENTS.md) — architecture, pipeline, dependencies, build/test commands
- [CONTRIBUTING.md](CONTRIBUTING.md) — contribution workflow and conventions
- [crates/README.md](crates/README.md) — Rust CLI usage, artifact resolution, parity tests
- [crates/linguae-train/README.md](crates/linguae-train/README.md) — training pipeline, configuration, and exports

To report issues or propose changes, open an issue or pull request in this repository.

## Call to Action

**[Get Started](#get-started)** — Run `linguae` locally in seconds and classify your first string.

## License

This project is licensed under the [MIT License](LICENSE).
