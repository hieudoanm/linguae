# 04 — Architecture

See [`architecture.md`](architecture.md) for details.

- **Training path** — `data/` datasets (Tatoeba/WiLI) → Candle
  character-level CNN training → model artifact consumed by inference.
- **Inference path** — CLI binary / Tauri app load the trained model and
  predict one language per string; pure local compute.
- **Desktop app** — Tauri shell + frontend calling the Rust inference
  core.
- **Landing** — `packages/landing` Next.js static export → GitHub Pages.
- **Crates** — workspace under `crates/` separating data prep, model,
  training and inference concerns.
