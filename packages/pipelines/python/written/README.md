# linguae-train-py

Python port of `packages/pipelines/rust/written` — trains the Linguae character-level
language detector with PyTorch and exports the same safetensors artifact
schema (`linguae.language-detector/2`) that `linguae-core` and the `linguae`
CLI consume.

## Install

```bash
cd packages/pipelines/python/written
uv sync                    # creates .venv + uv.lock
uv run linguae-train-py --help
```

Or with pip: `pip install -e .` (deps: `torch`, `safetensors`, `numpy`,
`matplotlib`; dev extra: `pytest`).

## Usage

```bash
# Train (all hyperparameters via LINGUAE_* env vars, same as the Rust CLI)
linguae-train-py train
linguae-train-py train --epochs 5 --batch-size 128 --device cpu

# Convert a legacy model.pt artifact to safetensors
linguae-train-py convert --source <dir-with-model.pt> --destination <out> [--overwrite]

# Load an artifact and print predictions (mirrors `linguae-train verify`)
linguae-train-py verify --device cpu [--artifact <dir>] [texts...]
```

Running `train` with no subcommand also works (`linguae-train-py` alone).

## Artifact output

By default each run writes a fresh timestamped directory:

```
packages/pipelines/python/written/models/linguae-YYYYMMDD-HHMMSS/
  config.json  vocabulary.json  labels.json  model.safetensors
  metrics.json  confusion_matrix.csv  misclassified_examples.csv
  training_history.csv  manifest.json
```

`LINGUAE_ARTIFACT_DIR` or `--artifact-dir` overrides the location (used
verbatim — the directory is recreated on each run).

Diagnostic SVGs go to `packages/pipelines/python/written/plots/` (override with
`LINGUAE_PLOTS_DIR` / `--plots-dir`, disable with `--no-plots`).

## Environment

Identical to the Rust pipeline — see `docs/reference.md`. Notable ones:

| Variable                                                                           | Default                                               | Purpose                                   |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------- |
| `LINGUAE_DATA_DIR`                                                                 | discovered `packages/pipelines/data/written/datasets` | dataset root                              |
| `LINGUAE_DATASET_PATH`                                                             | —                                                     | single custom CSV (`text`,`language`)     |
| `LINGUAE_DEVICE`                                                                   | `auto`                                                | `auto`/`cpu`/`cuda`/`metal` (metal → MPS) |
| `LINGUAE_ARTIFACT_DIR`                                                             | `models/linguae-<timestamp>`                          | artifact output                           |
| `LINGUAE_EPOCHS` / `LINGUAE_BATCH_SIZE` / `LINGUAE_LEARNING_RATE` / `LINGUAE_SEED` | `10` / `256` / `1e-3` / `42`                          | training                                  |
| `LINGUAE_MAX_SEQUENCE_LENGTH`                                                      | `256`                                                 | truncation                                |
| `LINGUAE_DISABLE_WILI` / `_TATOEBA` / `_WILI_WORDS`                                | `false`                                               | source toggles                            |

## Parity notes

- Text normalisation and character encoding mirror
  `crates/linguae-core/src/text.rs` exactly (NFC + whitespace collapse,
  unknown chars → `<unk>`).
- Splits, caps and shuffling use a port of the Rust SplitMix64 `Rng`, and
  capped groups are visited in the same sorted order, so dataset selection
  is deterministic and matches the Rust pipeline for a fixed seed.
- Dropout uses PyTorch's RNG (seeded with `LINGUAE_SEED`), not the custom
  `Rng` — training is reproducible but not bit-identical to candle.
- Tensor names in `model.safetensors` match the candle VarMap layout
  (`embedding.weight`, `convolutions.{i}.weight/bias`, `classifier.*`,
  `length_embedding.weight`), so `linguae` CLI inference works unchanged.
