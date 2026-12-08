# data

Data packages for Linguae — training corpora, dataset conversion, and
linguistic resources used by the character-level language detection pipeline.

## Purpose

Holds the data pipeline components for Linguae:

- `data/written/` — `linguae-data` dataset conversion + corpora (`datasets/`)
- `data/sign/us/` — ASL JPGs (sign language recognition)
- Training data and artifacts used by `linguae-train`

## Conventions

- Data files are versioned with the model artifacts they train
- Corpus conversion pipelines are deterministic for identical input
- Sign language data migrated from the `signers` repo

## Commands

```bash
# From packages/data or the repo root
cargo run --release -p linguae-data -- all
```

See `packages/pipelines/` for training pipeline details and `docs/` for the
architecture specification.
