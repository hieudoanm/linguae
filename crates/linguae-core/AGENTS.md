# AGENTS.md — crates/linguae-core (`linguae-core`)

Artifact loading, preprocessing, and the CharCNN model for the Linguae
character-level language detector (candle-core/candle-nn). Pure library —
consumed by `linguae-cli` and `linguae-train`.

## Commands

```bash
cargo test -p linguae-core
cargo clippy -p linguae-core --all-targets -- -D warnings
cargo build -p linguae-core --features cuda|metal   # optional accel
```

## Conventions

- Features `cuda`/`metal` forward to candle — keep them additive only.
- Preprocessing (normalization, char encoding) must be byte-stable between
  training (`linguae-train`) and inference — changes here invalidate
  artifacts.
- Errors are typed via `thiserror`; no silent fallbacks on corrupt artifacts.

## Validation

`cargo test -p linguae-core`; parity with `linguae-train verify` output.
