# 01 — Requirements

## Functional requirements

- **FR-1** Predict exactly one language per input string, locally.
- **FR-2** CLI: standalone binary for scriptable detection.
- **FR-3** Desktop app (Tauri) for interactive paste-and-detect.
- **FR-4** Training pipeline: character-level CNN in Candle trained from
  scratch on Tatoeba (short), WiLI-2018 (long), and per-language WiLI
  word datasets under `data/`.
- **FR-5** Training visualisations documenting the run.
- **FR-6** Landing site with demo → GitHub Pages.

## Non-functional requirements

- **NFR-1** No network calls at inference; no cloud dependency; no
  pretrained weights shipped.
- **NFR-2** `cargo test --workspace` green; clippy/fmt clean.
- **NFR-3** Model artifacts are generated — never commit trained weights
  as source.
- **NFR-4** Deterministic-ish training documented; inference is a pure
  function of model + input.
