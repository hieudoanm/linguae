# AGENTS.md — packages/pipelines/data/written (`linguae-data`)

Dataset preparation pipeline: WiLI 2018, Tatoeba, and word-list CSVs →
normalized training data under `datasets/`. Library + `linguae-data` binary;
`datasets/` holds the generated corpora (csv/txt subdirs).

## Commands

```bash
./fetch.sh                      # download raw WiLI-2018 + Tatoeba into datasets/
cargo run --release -p linguae-data -- wili
cargo run --release -p linguae-data -- tatoeba
cargo run --release -p linguae-data -- words
cargo run --release -p linguae-data -- all
cargo test -p linguae-data
```

## Conventions

- Data root discovery walks ancestors for `packages/pipelines/data/written/datasets`;
  `LINGUAE_DATA_DIR` and `LINGUAE_{WILI,TATOEBA,WORDS}_*` env vars override —
  keep `paths.rs` resolution order stable.
- Downloads are resumable; re-runs must skip completed files.
- Normalization (unicode, dedup, per-language caps) is shared with
  `linguae-train` — changes affect training data identity.

## Validation

`cargo test -p linguae-data`; `make csv` from `packages/pipelines/rust/written`.
