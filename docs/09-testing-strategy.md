# 09 — Testing Strategy

- **Rust tests** — `cargo test --workspace` over model/data/inference
  units; fixture strings with known languages.
- **Training** — reproducible pipeline; visualisations act as the
  training-run record.
- **Acceptance:** `cargo test` green; CLI returns correct labels on
  fixture text; no network at inference.
