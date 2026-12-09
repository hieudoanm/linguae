# AGENTS.md — packages/pipelines/rust/written (`voice-train`)

Training pipeline for the Voice CharCNN: dataset assembly, candle training
loop, metrics, SVG plots (`plotters`), artifact export to
`artifacts/voice`, and `verify` parity checks. Library + `voice-train`
binary; `Makefile` orchestrates `wili`/`tatoeba`/`words`/`csv`/`train`/
`convert`/`verify`/`clean`.

## Commands

```bash
make -C packages/pipelines/rust/written csv train verify   # full pipeline
cargo run --release -p voice-train -- train
cargo run --release -p voice-train -- verify --device cpu
cargo test -p voice-train
```

## Conventions

- All hyperparameters come from `VOICE_*` env vars with sane defaults —
  do not hardcode.
- `train_root` defaults to `CARGO_MANIFEST_DIR`; artifacts land in
  `artifacts/{images,voice}` — keep `VOICE_ARTIFACT_DIR` override path
  stable (the CLI and CI depend on it).
- Training must be reproducible for fixed seed/env; plots are diagnostic,
  not contractual.

## Validation

`cargo test -p voice-train`; `verify` must match `voice` CLI predictions.
