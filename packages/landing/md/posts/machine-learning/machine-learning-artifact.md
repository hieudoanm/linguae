---
title: 'The Model Artifact'
description:
  'What linguae-train exports — config, vocabulary, labels, weights, metrics,
  and manifest — and how the CLI and its HTTP/MCP servers consume it.'
author: 'Linguae Team'
date: '2026-11-30'
order: 6
tags: ['machine-learning', 'rust', 'safetensors', 'artifact', 'deployment']
---

# The Model Artifact

Training produces more than weights. `linguae-train` exports a self-contained
**artifact** — a `linguae.pt` bundle or an artifact directory under
`packages/pipelines/rust/written/artifacts/` — that is the single unit the CLI,
its HTTP server, and its MCP server consume.

## Contents

The directory form keeps each piece in its own file:

| File                | Purpose                                                |
| ------------------- | ------------------------------------------------------ |
| `config.json`       | Full model config: architecture, normalization, schema |
| `vocabulary.json`   | Character vocabulary (13,093 entries)                  |
| `labels.json`       | 329 language codes → class indices                     |
| `model.safetensors` | Trained weights in the safetensors format              |
| `metrics.json`      | Everything in the evaluation post, machine-readable    |
| `manifest.json`     | Provenance: datasets, git SHA, training config         |
| evaluation CSVs     | Per-language and per-bucket metrics                    |

The `linguae.pt` form packs config, vocabulary, labels, and weights into a
single PyTorch checkpoint — the CLI prefers it and can even fall back to a copy
embedded in the binary, so a fresh install needs no artifact download at all.

The schema is versioned: `linguae.language-detector/2` with `schema_version: 1`
— loaders can reject artifacts they don't understand instead of silently
misreading tensors.

## Why safetensors

`safetensors` is Hugging Face's weight format: a flat binary with a JSON header,
no pickle, no arbitrary code execution on load. That matters for a CLI that
downloads artifacts — pickle-based formats (`.pkl`, `.pt`) are convenient but
traditionally unsafe to load from untrusted sources. Candle's pickle reader
parses the `.pt` structure without executing artifact code, and Linguae's own
loader never executes artifact contents either way.

## Who consumes it

```
artifact/
├── linguae CLI        loads it directly (--artifact or LINGUAE_ARTIFACT_DIR)
├── linguae serve      HTTP API on top of the same artifact
└── linguae mcp        MCP tools on top of the same artifact
```

The model is embedded in the `linguae` binary itself (~3 MB), so the CLI works
out of the box; `--artifact` or `LINGUAE_ARTIFACT_DIR` points it at a newer
checkpoint when you train one.

## Verification

`linguae-train verify` reloads the artifact and re-runs a smoke evaluation,
checking that config, vocabulary, labels, and tensor shapes agree. The manifest
records the datasets and config used, so a shipped artifact is reproducible:
same CSVs + same config + same code = same model.

## The local-first payoff

Because the artifact is ~a few MB of weights plus metadata, the entire inference
path is: read config → build `CharCNN` → load tensors → predict. No network, no
runtime downloads, no Python. Your text never leaves your machine — including
the model itself.

---

_This concludes the Machine Learning with Linguae series. The
[documentation](/docs/) covers installation, training, and the HTTP server; the
[repository](https://github.com/hieudoanm/linguae) has the full source._
