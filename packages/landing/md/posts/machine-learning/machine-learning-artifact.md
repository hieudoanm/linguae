---
title: 'The Model Artifact'
description:
  'What linguae-train exports — config, vocabulary, labels, safetensors weights,
  metrics, and manifest — and how the CLI, server, and release exports consume
  it.'
author: 'Linguae Team'
date: '2026-11-30'
order: 6
tags: ['machine-learning', 'rust', 'safetensors', 'artifact', 'deployment']
---

# The Model Artifact

Training produces more than weights. `linguae-train` exports a self-contained
**artifact directory** — `crates/linguae-train/artifacts/linguae/` — that is the
single unit the CLI, the HTTP server, and every downstream export consume.

## Contents

| File                | Purpose                                                |
| ------------------- | ------------------------------------------------------ |
| `config.json`       | Full model config: architecture, normalization, schema |
| `vocabulary.json`   | Character vocabulary (13,093 entries)                  |
| `labels.json`       | 329 language codes → class indices                     |
| `model.safetensors` | Trained weights in the safetensors format              |
| `metrics.json`      | Everything in the evaluation post, machine-readable    |
| `manifest.json`     | Provenance: datasets, git SHA, training config         |
| evaluation CSVs     | Per-language and per-bucket metrics                    |

The schema is versioned: `linguae.language-detector/2` with `schema_version: 1`
— loaders can reject artifacts they don't understand instead of silently
misreading tensors.

## Why safetensors

`safetensors` is Hugging Face's weight format: a flat binary with a JSON header,
no pickle, no arbitrary code execution on load. That matters for a CLI that
downloads artifacts — pickle-based formats (`.pkl`, `.pt`) are convenient but
unsafe to load from untrusted sources. Linguae's own loader never executes
artifact contents.

## Who consumes it

```
artifact/
├── linguae CLI        loads it directly (--artifact or LINGUAE_ARTIFACT_DIR)
├── linguae-server     FastAPI loads it once at startup, serves /detect
└── release exports    joblib / pickle / PyTorch checkpoints for Python users
```

The release pipeline additionally publishes `model-linguae.joblib`,
`model-linguae.pkl`, and `model-linguae.pt` so Python users can run the same
weights without the Rust toolchain — the Rust artifact remains canonical.

## Verification

`linguae-train verify` reloads the artifact and re-runs a smoke evaluation,
checking that config, vocabulary, labels, and tensor shapes agree. The manifest
records the datasets and config used, so a shipped artifact is reproducible:
same CSVs + same config + same code = same model.

## The local-first payoff

Because the artifact is ~a few MB of safetensors plus JSON metadata, the entire
inference path is: read config → build `CharCNN` → load tensors → predict. No
network, no runtime downloads, no Python. Your text never leaves your machine —
including the model itself.

---

_This concludes the Machine Learning with Linguae series. The
[documentation](/docs/) covers installation, training, and the HTTP server; the
[repository](https://github.com/hieudoanm/linguae) has the full source._
