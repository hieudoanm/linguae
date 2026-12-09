---
title: 'Machine Learning with OpenVoice'
description:
  'A series on the character-level CNN at the heart of OpenVoice: architecture,
  Candle training, dataset curation, evaluation, and the model artifact.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 1
tags: ['machine-learning', 'rust', 'candle', 'cnn', 'language-identification']
---

# Machine Learning with OpenVoice

OpenVoice is a local-first language identifier: give it a string, get back one
of 329 ISO 639-3 language codes. Under the hood it is a **character-level
convolutional neural network trained from scratch in Rust** with
[Candle](https://github.com/huggingface/candle) — no pretrained weights, no
cloud calls, no Python at inference time.

This series goes inside that model. We will walk through the architecture, the
training loop, the dataset pipeline, the evaluation harness, and the artifact
format that the CLI and HTTP server load at runtime — using the real numbers
from the shipped `metrics.json`.

## Why this series exists

Most language-identification libraries are black boxes: a pip install, a
`detect()` call, and a confidence score you cannot inspect. OpenVoice takes the
opposite path — every stage of the ML pipeline is a Rust crate you can read,
reproduce, and retrain:

| Crate          | Role                                            |
| -------------- | ----------------------------------------------- |
| `voice-data`   | CSV corpora: Tatoeba, WiLI-2018, word lists     |
| `voice-train`  | Candle training pipeline + artifact export      |
| `voice-core`   | `CharCNN` model, preprocessing, artifact loader |
| `voice-cli`    | `voice` binary                                  |
| `packages/app` | FastAPI server + web app (inference only)       |

## Headline numbers

From the current artifact (`model_version` 1.0.0, trained on CPU):

| Metric                         | Value                          |
| ------------------------------ | ------------------------------ |
| Languages (classes)            | 329                            |
| Training rows                  | 1,981,218                      |
| Validation / test rows         | 247,645 each                   |
| Test accuracy                  | **58.3%**                      |
| Accuracy when confidence ≥ 0.9 | **98.2%** (30% of predictions) |
| Vocabulary size                | 13,093 characters              |
| Max input length               | 256 characters                 |

58% top-1 accuracy sounds modest until you remember the task: **329-way
classification** where many languages are closely related (Serbian vs Croatian,
Norwegian vs Danish) and many test inputs are single words or short sentences.
The confidence calibration matters more than the raw number — when the model is
sure, it is right 98% of the time.

## The posts

1. **[Why a character-level CNN](/blog/machine-learning-char-cnn/)** — why
   characters instead of words, and how the conv + pooling stack works.
2. **[The Candle training loop](/blog/machine-learning-training-loop/)** —
   tensors, AdamW, cross-entropy, epochs, and what the trainer logs.
3. **[Curating language data](/blog/machine-learning-language-data/)** — three
   datasets, normalization, deduplication, and the 448 → 329 class filter.
4. **[Evaluating 329 languages](/blog/machine-learning-evaluation/)** — accuracy
   by text length, per-language F1, and confidence calibration.
5. **[The model artifact](/blog/machine-learning-artifact/)** — what
   `model.safetensors` + friends contain and who consumes them.

> Rust ML note: the whole pipeline — data prep, training, export, inference —
> runs in Rust. The only Python in the project is the optional FastAPI server,
> and it is inference-only.
