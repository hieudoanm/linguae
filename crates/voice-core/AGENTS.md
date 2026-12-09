# AGENTS.md — crates/voice-core (`voice-core`)

Artifact loading, preprocessing, and the CharCNN model for the OpenVoice
character-level language detector (candle-core/candle-nn). Pure library —
consumed by `voice-cli` and `voice-train`.

## Commands

```bash
cargo test -p voice-core
cargo clippy -p voice-core --all-targets -- -D warnings
cargo build -p voice-core --features cuda|metal   # optional accel
```

## Conventions

- Features `cuda`/`metal` forward to candle — keep them additive only.
- Preprocessing (normalization, char encoding) must be byte-stable between
  training (`voice-train`) and inference — changes here invalidate
  artifacts.
- Errors are typed via `thiserror`; no silent fallbacks on corrupt artifacts.

## Validation

`cargo test -p voice-core`; parity with `voice-train verify` output.
