---
title: 'The Candle Training Loop'
description:
  'How linguae-train builds batches, computes cross-entropy with Candle tensors,
  and optimizes the CharCNN with AdamW — all in Rust, on CPU.'
author: 'Linguae Team'
date: '2026-11-30'
order: 3
tags: ['machine-learning', 'rust', 'candle', 'training', 'deep-learning']
---

# The Candle Training Loop

`linguae-train` is a single Rust binary that owns the whole training pipeline:
load CSVs → normalize → split → batch → forward/backward → export. The model
itself is Candle — Hugging Face's pure-Rust ML framework — so there is no
Python, no PyTorch, and no GPU requirement anywhere in the loop.

## Configuration

Training is configured through `crates/linguae-train/src/config.rs`, with
environment overrides:

```bash
cd crates
LINGUAE_EPOCHS=10 LINGUAE_LEARNING_RATE=1e-3 \
  cargo run --release -p linguae-train -- train
```

The defaults are deliberately boring: **10 epochs, AdamW, learning rate 1e-3,
cross-entropy loss**. The current artifact hit its best validation score at
epoch 10 — the last epoch — which is a hint that more epochs might help, but
also a reminder that this is a from-scratch baseline, not a tuned production
model.

## What one epoch looks like

For each batch the trainer:

1. Encodes strings to character-id sequences (padded to 256).
2. Builds a `VarBuilder`-backed `CharCNN` forward pass on `Device::Cpu`.
3. Computes `CrossEntropyLoss` against the language label.
4. Backpropagates and steps **AdamW**.
5. Logs `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`,
   `samples_per_second`, and `padding_ratio` per epoch.

The metrics CSV the exporter writes (`export.rs`) is the same shape as the
`metrics.json` consumers see — one row per epoch, so training curves can be
reconstructed without rerunning anything.

## CPU is a feature, not a limitation

The whole model is small: ~13k-vocab embedding at 32 dims, three 128-filter conv
branches, one linear head. That is a few million parameters — small enough that
a laptop CPU trains it in hours, not days. The practical consequence: **anyone
can retrain Linguae's model**, which is the point of the project.
Reproducibility beats leaderboard scores.

## Regularization that matters here

Two knobs do most of the work:

- **Dropout 0.3** — with 329 classes and heavy class imbalance (ratio 308:1),
  the network would otherwise memorize the head classes.
- **Per-language subsampling** — the data pipeline caps examples per language so
  tail languages are not drowned out entirely.

## Honest limits

- Training uses a **single-label-per-string** scope: one language per input.
  Code-switched sentences get whichever language dominates the characters.
- The model is frozen at `max_length` 256 — longer inputs are truncated, which
  the length buckets in the evaluation post quantify.
- `best_val_accuracy` 0.584 is top-1 on a 329-way task; it is a baseline, not
  SOTA. langdetect-style libraries report higher numbers on far fewer languages.

> Next: [Curating language data](/blog/machine-learning-language-data/) — where
> 16.9 million rows become 329 clean classes.
