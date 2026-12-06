# AGENTS.md — packages/pipelines/rust/sign (`signers-pipeline` / `signers-rs`)

Rust twin of `packages/pipelines/python/sign`: the dataset-contract stages that
have a native backend — `features` (raw 63-landmark CSV rows → contract
`landmarks.csv`), `train` (smartcore `RandomForestClassifier` → serde
`model.json`), `infer` (batch prediction over feature or `--raw`
landmark rows). Cargo package `signers-pipeline` with lib
`signers_pipeline` + `signers-rs` binary (`src/main.rs`).

## Structure

- `src/data/` — the dataset contract, mirrored from
  `signers_pipeline.data`: `labels.rs` (24 letters A–I/K–Y), `schema.rs`
  (126 features, label-last CSV, `FEATURE_COUNT`/`N_LANDMARKS`),
  `dataset.rs` (CSV loading).
- `src/features.rs` — the shared 126-dim transform; must produce vectors
  identical to `features.py`.
- `src/model.rs` — smartcore RF train + `ModelFile` (`model.json` =
  `{ classes, n_features, forest }`; numeric labels encoded to `u32`
  class indices with the class table stored alongside).
- `src/main.rs` — `signers-rs` CLI dispatch (`features`/`train`/`infer`).
- `tests/model.rs` — integration tests.

## Commands

```bash
cd packages/pipelines/rust/sign
cargo build --release
./target/release/signers-rs features --input raw.csv --output landmarks.csv
./target/release/signers-rs train     --csv landmarks.csv --output model.json \
    [--test-size 0.2] [--seed 42] [--n-trees 200]
./target/release/signers-rs infer     --model model.json --csv rows.csv [--raw]
cargo test && cargo clippy --all-targets -- -D warnings && cargo fmt --check
```

## Conventions

- **Contract parity is load-bearing.** `src/data/` and `features.rs` must
  stay in sync with `../../python/sign/src/signers_pipeline/data/` and
  `features.py`: same 24 labels, same 126-feature layout, same CSV
  schema, identical feature vectors. Any schema change lands in both
  languages.
- **Stage boundary.** MediaPipe-bound stages (`extract` image→landmark,
  `test` webcam) are Python-only — no mature Rust MediaPipe binding.
  `model.json` is already the portable artifact; ONNX export stays on the
  Python path.
- `model.json`'s serde layout is a published artifact format — keep it
  backwards-compatible or version it; the Python side and any consumers
  depend on it.
- Rust 2024 edition; keep clippy `-D warnings` and `cargo fmt` clean.

## Validation

`cargo test`, `cargo clippy --all-targets -- -D warnings`, and
`cargo fmt --check` all clean — this is covered by the linguae
`cli-quality` CI job (`cargo test --workspace`).
