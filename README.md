# OpenVoice

[![CI](https://github.com/hieudoanm/open.voice/actions/workflows/ci.yaml/badge.svg?branch=master)](https://github.com/hieudoanm/open.voice/actions/workflows/ci.yaml?branch=master) [![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)

Topics: `language-detection`, `voice`, `dictation`, `speech-to-text`, `rust`, `candle`, `machine-learning`, `cli`, `mcp`

**Detect the language of text with a local character-level model — no cloud, no pretrained weights, no network calls.**

OpenVoice is a local-first language identification project. It trains a
character-level CNN from scratch with Candle on the Tatoeba (short sentences),
WiLI-2018 (long paragraphs), and per-language WiLI word datasets and ships a
standalone command-line tool that predicts exactly one language per input
string. Everything runs on your own machine.

**Live demo:** <https://hieudoanm.github.io/open.voice/>

![voice demo](assets/demo/gif/demo.gif)

## Table of Contents

- [voice](#voice)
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
  - [Website](#website)
  - [Use Cases](#use-cases)
  - [Why This Project?](#why-this-project)
  - [Training Visualisations](#training-visualisations)
  - [Project Status and Trust](#project-status-and-trust)
  - [Community and Contributions](#community-and-contributions)
  - [Call to Action](#call-to-action)
  - [License](#license)

![OpenVoice — detect the language of text locally](assets/branding/png/og.png)

## The Problem

Language identification still depends on cloud APIs, pretrained weights, or
third-party services — none of which are acceptable for offline, privacy-sensitive,
or air-gapped workflows. Even open-source models often bundle large pretrained
backports that are hard to inspect or shrink.

## The Solution

OpenVoice trains a small character-level CNN from scratch with
[Candle](https://github.com/huggingface/candle) and ships a small Rust CLI
binary that runs inference with the same runtime. The model performs
**single-label classification per string**; it does not detect mixed-language
spans.

- **Local-first & private** — Inference runs entirely on your machine. Your text never leaves your environment.
- **From text to language in one command** — `voice "Bonjour tout le monde"` prints `fra`.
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

![OpenVoice demo](assets/demo/demo.png)

Or run the commands directly:

```bash
voice "Bonjour tout le monde, comment allez-vous aujourd'hui dans ce beau monde"
# fra

voice --confidence "Hello world, this is a longer English text to test language detection"
# eng	0.6114

printf 'Привет, мир, это более длинный русский текст' | voice
# rus

voice --json "Bonjour tout le monde, comment allez-vous ?"
# {"text": "Bonjour tout le monde, comment allez-vous ?", "language": "fra", "confidence": 0.826987, ...}
```

## Get Started

### Prerequisites

- [Rust](https://www.rust-lang.org/) 1.85+ (CLI, data pipeline, training)
- [Node.js](https://nodejs.org/) 26.x and [pnpm](https://pnpm.io/) 12.x (landing site)
- [Python](https://www.python.org/) + [uv](https://github.com/astral-sh/uv) (optional, only for the model export script in `packages/pipelines/rust/written/export`)

### Install the CLI

```bash
cargo build --release -p voice
```

### Train the model (optional)

```bash
cargo run --release -p voice-data -- all   # build the WiLI, Tatoeba and word CSVs
cargo run --release -p voice-train -- train
```

The trainer writes the artifact to `packages/pipelines/rust/written/artifacts/voice` and
SVG plots to `packages/pipelines/rust/written/artifacts/images`.

### Run

```bash
target/release/voice "Bonjour tout le monde"
```

## Website

`packages/landing` is the project website (docs, blog, downloads) — a Next.js
static export deployed to GitHub Pages.

```bash
cd packages/landing
pnpm install
pnpm run dev            # dev server
pnpm run build          # static export → out/ (deployed to GitHub Pages)
```

The site is served at <https://hieudoanm.github.io/open.voice/>.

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
`packages/pipelines/rust/written/artifacts/images/`:

![Training curves](packages/pipelines/rust/written/artifacts/images/training_curves.svg)

![Confusion matrix](packages/pipelines/rust/written/artifacts/images/confusion_matrix.svg)

![Dataset quality](packages/pipelines/rust/written/artifacts/images/dataset_quality.svg)

![Accuracy by length](packages/pipelines/rust/written/artifacts/images/accuracy_by_length.svg)

## Project Status and Trust

- **Maturity:** Software demonstration (not intended for production safety-critical use).
- **Dataset:** Tatoeba short sentences plus WiLI-2018 long paragraphs, combined into one label space (235,000 WiLI examples before filtering).
- **Architecture:** Character-level CNN trained from scratch with Candle, exported as a small Rust CLI binary that runs inference with the same runtime.
- **License:** [GPL-3.0 License](LICENSE) — see the `LICENSE` file for full terms.
- **Tech stack:** Rust 1.85+ (CLI, data pipeline, training; Candle, clap, plotters), Next.js static export (landing site), pnpm + Turbo.
- **Note on text length:** The model is trained on both short Tatoeba sentences and long WiLI paragraphs, and it truncates inputs to its first 256 characters. Very short texts can still produce low-confidence or incorrect predictions.

## Community and Contributions

Contributions, bug reports, and feature suggestions are welcome. See:

- [AGENTS.md](AGENTS.md) — architecture, pipeline, dependencies, build/test commands
- [CONTRIBUTING.md](CONTRIBUTING.md) — contribution workflow and conventions
- [crates/README.md](crates/README.md) — Rust CLI usage, artifact resolution, parity tests
- [packages/pipelines/rust/written/README.md](packages/pipelines/rust/written/README.md) — training pipeline, configuration, and exports

To report issues or propose changes, open an issue or pull request in this repository.

## Call to Action

**[Get Started](#get-started)** — Run `voice` locally in seconds and classify your first string.

## License

This project is licensed under the [GNU GPL v3.0](LICENSE).
