# AGENTS.md — packages/pipelines/data/written (`voice-data`)

Dataset preparation pipeline: WiLI 2018, Tatoeba, and word-list CSVs →
normalized training data under `datasets/`. Library + `voice-data` binary;
`datasets/` holds the generated corpora (csv/txt subdirs).

## Commands

```bash
./fetch.sh                      # download raw WiLI-2018 + Tatoeba into datasets/
cargo run --release -p voice-data -- wili
cargo run --release -p voice-data -- tatoeba
cargo run --release -p voice-data -- words
cargo run --release -p voice-data -- all
cargo test -p voice-data
```

## Conventions

- Data root discovery walks ancestors for `packages/pipelines/data/written/datasets`;
  `VOICE_DATA_DIR` and `VOICE_{WILI,TATOEBA,WORDS}_*` env vars override —
  keep `paths.rs` resolution order stable.
- Downloads are resumable; re-runs must skip completed files.
- Normalization (unicode, dedup, per-language caps) is shared with
  `voice-train` — changes affect training data identity.

## Validation

`cargo test -p voice-data`; `make csv` from `packages/pipelines/rust/written`.
