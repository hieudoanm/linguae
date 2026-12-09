# voice-train-py

Python port of `packages/pipelines/rust/written` — trains the Voice character-level
language detector with PyTorch and exports the same safetensors artifact
schema (`voice.language-detector/2`) that `voice-core` and the `voice`
CLI consume.

## Install

```bash
cd packages/pipelines/python/written
uv sync                    # creates .venv + uv.lock
uv run voice-train-py --help
```

Or with pip: `pip install -e .` (deps: `torch`, `safetensors`, `numpy`,
`matplotlib`; dev extra: `pytest`).

## Usage

```bash
# Train (all hyperparameters via VOICE_* env vars, same as the Rust CLI)
voice-train-py train
voice-train-py train --epochs 5 --batch-size 128 --device cpu

# Convert a legacy model.pt artifact to safetensors
voice-train-py convert --source <dir-with-model.pt> --destination <out> [--overwrite]

# Load an artifact and print predictions (mirrors `voice-train verify`)
voice-train-py verify --device cpu [--artifact <dir>] [texts...]
```

Running `train` with no subcommand also works (`voice-train-py` alone).

## Artifact output

By default each run writes a fresh timestamped directory:

```
packages/pipelines/python/written/models/voice-YYYYMMDD-HHMMSS/
  config.json  vocabulary.json  labels.json  model.safetensors
  metrics.json  confusion_matrix.csv  misclassified_examples.csv
  training_history.csv  manifest.json
```

`VOICE_ARTIFACT_DIR` or `--artifact-dir` overrides the location (used
verbatim — the directory is recreated on each run).

Diagnostic SVGs go to `packages/pipelines/python/written/plots/` (override with
`VOICE_PLOTS_DIR` / `--plots-dir`, disable with `--no-plots`).

## Environment

Identical to the Rust pipeline — see `docs/reference.md`. Notable ones:

| Variable                                                                   | Default                                               | Purpose                                   |
| -------------------------------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------- |
| `VOICE_DATA_DIR`                                                           | discovered `packages/pipelines/data/written/datasets` | dataset root                              |
| `VOICE_DATASET_PATH`                                                       | —                                                     | single custom CSV (`text`,`language`)     |
| `VOICE_DEVICE`                                                             | `auto`                                                | `auto`/`cpu`/`cuda`/`metal` (metal → MPS) |
| `VOICE_ARTIFACT_DIR`                                                       | `models/voice-<timestamp>`                            | artifact output                           |
| `VOICE_EPOCHS` / `VOICE_BATCH_SIZE` / `VOICE_LEARNING_RATE` / `VOICE_SEED` | `10` / `256` / `1e-3` / `42`                          | training                                  |
| `VOICE_MAX_SEQUENCE_LENGTH`                                                | `256`                                                 | truncation                                |
| `VOICE_DISABLE_WILI` / `_TATOEBA` / `_WILI_WORDS`                          | `false`                                               | source toggles                            |

## Parity notes

- Text normalisation and character encoding mirror
  `crates/voice-core/src/text.rs` exactly (NFC + whitespace collapse,
  unknown chars → `<unk>`).
- Splits, caps and shuffling use a port of the Rust SplitMix64 `Rng`, and
  capped groups are visited in the same sorted order, so dataset selection
  is deterministic and matches the Rust pipeline for a fixed seed.
- Dropout uses PyTorch's RNG (seeded with `VOICE_SEED`), not the custom
  `Rng` — training is reproducible but not bit-identical to candle.
- Tensor names in `model.safetensors` match the candle VarMap layout
  (`embedding.weight`, `convolutions.{i}.weight/bias`, `classifier.*`,
  `length_embedding.weight`), so `voice` CLI inference works unchanged.
