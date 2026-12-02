# 05 — Data Model

- **Datasets** — `data/` holds Tatoeba short sentences, WiLI-2018 long
  paragraphs, and per-language WiLI word lists; language-labelled text.
- **Model artifact** — trained Candle CNN weights (generated, not
  committed as source); maps character sequences → language logits.
- **Prediction** — softmax over language classes → single argmax label +
  optional confidence.
- **Training visualisations** — metrics/curves persisted for the docs.
