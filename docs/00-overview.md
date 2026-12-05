# 00 — Overview

Product vision and scope for `linguae`.

- **What it is:** local-first language detection — a character-level CNN
  trained from scratch with Candle (no pretrained weights, no cloud, no
  network calls at inference) shipped as a CLI and a
  landing site.
- **Why it exists:** language ID should be private, offline and
  inspectable — everything (data, training, inference) runs locally.
- **Surfaces:** `linguae` CLI binary, Next.js landing,
  training pipeline over `data/` datasets.
- **Scope boundary:** prediction returns exactly one language per input;
  training is a separate offline pipeline, not part of the shipped binary.
