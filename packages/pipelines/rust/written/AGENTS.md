# AGENTS.md — packages/pipelines/rust/written (`linguae-train`)

Training pipeline for the Linguae CharCNN: dataset assembly, candle training
loop, metrics, SVG plots (`plotters`), artifact export to
`artifacts/linguae`, and `verify` parity checks. Library + `linguae-train`
binary; `Makefile` orchestrates `wili`/`tatoeba`/`words`/`csv`/`train`/
`convert`/`verify`/`clean`.

## Commands

```bash
make -C packages/pipelines/rust/written csv train verify   # full pipeline
cargo run --release -p linguae-train -- train
cargo run --release -p linguae-train -- verify --device cpu
cargo test -p linguae-train
```

## Conventions

- All hyperparameters come from `LINGUAE_*` env vars with sane defaults —
  do not hardcode.
- `train_root` defaults to `CARGO_MANIFEST_DIR`; artifacts land in
  `artifacts/{images,linguae}` — keep `LINGUAE_ARTIFACT_DIR` override path
  stable (the CLI and CI depend on it).
- Training must be reproducible for fixed seed/env; plots are diagnostic,
  not contractual.

## Validation

`cargo test -p linguae-train`; `verify` must match `linguae` CLI predictions.
