# pipelines

Alternative data/training pipelines grouped by domain (`written` = Voice
written-language ID, `sign` = ASL sign recognition, migrated from the
`signers` repo) and language. Rust crates that are Cargo workspace members
(`data/*`, `rust/*`) build with the workspace; the Python projects are
self-contained uv projects.

## Contents

| Directory                                    | Stack                        | What it does                                                                                                         |
| -------------------------------------------- | ---------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| [`data/written/`](data/written/)             | Rust (`cargo`)               | `voice-data` — dataset conversion + corpora under `datasets/`                                                        |
| [`rust/written/`](rust/written/)             | Rust (`cargo`)               | `voice-train` — CharCNN training, metrics, plots, safetensors artifact export, `verify` parity checks                |
| [`python/written/`](python/written/)         | Python ≥3.10 · PyTorch · uv  | Port of `rust/written` — same `VOICE_*` env vars, same `voice.language-detector/2` artifact schema                   |
| [`data/sign/us/`](data/sign/us/)             | —                            | ASL alphabet JPGs (`<LABEL>/*.jpg`) consumed by `extract`                                                            |
| [`data/words/english/`](data/words/english/) | Python · uv                  | `words-pipeline` — fetch every WordsAPI word payload into a single `words.docslite`                                  |
| [`python/sign/`](python/sign/)               | Python · uv                  | `signers-pipeline` — `signers` CLI: extract/train/test/convert (MediaPipe → landmarks.csv → RandomForest pkl → ONNX) |
| [`rust/sign/`](rust/sign/)                   | Rust (`cargo`)               | `signers-rs` — Rust twin covering `features`/`train`/`infer` → portable `model.json`                                 |
| [`data/voice/`](data/voice/)                 | Python · uv                  | `voice-fetch` — download HF voice datasets (Jarvis samples) into `datasets/`                                         |
| [`python/voice/`](python/voice/)             | Python · uv · PyTorch        | `voice-tts` — CPU-first TTS baseline: parquet → mel → MicroTTS → Griffin-Lim WAV                                     |
| [`python/voice-xtts/`](python/voice-xtts/)   | Python 3.11 · uv · coqui TTS | `voice-xtts` — XTTS-v2 zero-shot voice cloning on the Jarvis dataset (CPML, non-commercial)                          |

## Relationship to `crates/`

- `packages/pipelines/data/written` remains the canonical dataset builder (`cargo run -p
voice-data -- all`) — the Python pipeline consumes the same corpora under
  `packages/pipelines/data/written/datasets` and delegates to it via `make csv`.
- `packages/pipelines/rust/written` remains the canonical trainer. The Python port mirrors
  it module-for-module: same `VOICE_*` env vars, same deterministic SplitMix64
  splits, same `voice.language-detector/2` artifact schema, so artifacts from
  either pipeline load in `voice-core` / the `voice` CLI.
- Artifacts are **not** interchangeable at the byte level (different framework
  RNGs for dropout/init), but the contract is identical.

## Sign pipelines

The `*/sign` directories were migrated from the `signers` repository. The
dataset contract is shared between `python/sign` (`signers_pipeline.data` +
`features.py`) and `rust/sign` (`src/data/` + `features.rs`) — 24 labels
A–I/K–Y, 126 features, label-last CSV; any schema change must land in both.
MediaPipe-bound stages (`extract` image→landmark, `test` webcam) are
Python-only. See each package's `README.md`/`AGENTS.md`.

## Quick start

```bash
cd packages/pipelines/python/written
uv sync
make csv train verify    # build data (via voice-data), train, verify

cd ../sign
uv sync --extra dev
uv run signers --help
```

See [`python/written/README.md`](python/written/README.md) and
[`python/written/AGENTS.md`](python/written/AGENTS.md) for details.
