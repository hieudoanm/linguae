# voice-core

Artifact loading, preprocessing, and CharCNN inference for OpenVoice.
Pure library — consumed by `voice-cli` and `voice-train`.

## Purpose

`voice-core` is the character-level language detection engine for the
OpenVoice project. It handles:

- **Artifact loading** — `.pt` model bundle or directory-based artifacts
- **Preprocessing** — text normalization, character encoding for the CNN
- **CharCNN inference** — character-level convolutional neural network
  (candle-core/candle-nn) for language identification

## Features

- `cuda` — GPU acceleration via candle-cuda (additive only)
- `metal` — GPU acceleration via candle-metal (additive only)

## Conventions

- Features `cuda`/`metal` forward to candle — keep them additive only.
- Preprocessing (normalization, char encoding) must be byte-stable between
  training (`voice-train`) and inference — changes here invalidate
  artifacts.
- Errors are typed via `thiserror`; no silent fallbacks on corrupt artifacts.

## Commands

```bash
cargo test -p voice-core
cargo clippy -p voice-core --all-targets -- -D warnings
cargo build -p voice-core --features cuda|metal   # optional accel
cargo fmt -p voice-core -- --check
```

## Validation

`cargo test -p voice-core`; parity with `voice-train verify` output.

See [`AGENTS.md`](AGENTS.md) for the full implementation contract.
