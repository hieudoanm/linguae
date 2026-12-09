---
title: 'Evaluating 329 Languages'
description:
  'How OpenVoice measures its CharCNN — accuracy by text length and source,
  per-language F1, confidence calibration, and leakage checks.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 5
tags: ['machine-learning', 'evaluation', 'metrics', 'rust', 'nlp']
---

# Evaluating 329 Languages

Headline accuracy hides everything that matters for a language identifier.
OpenVoice's `metrics.json` breaks the test set down along the axes users
actually care about: **how long is the input**, **which corpus it came from**,
**which language it is**, and **how confident the model was**.

## Accuracy by input length

Test accuracy climbs steeply with context:

| Input type   | Examples | Accuracy | Macro F1 |
| ------------ | -------- | -------- | -------- |
| Single words | 166,517  | 51.5%    | 0.393    |
| Short text   | 48,562   | 62.6%    | 0.571    |
| Medium text  | 7,636    | 77.1%    | 0.668    |
| Long text    | ~24,930  | ~90%     | —        |

Character-level models need enough characters to see orthographic patterns; a
single word is genuinely ambiguous (`die` is German, Dutch, English, or
Afrikaans). This is the honest ceiling of the task, not a model defect.

## Accuracy by source

| Source     | Content      | Accuracy |
| ---------- | ------------ | -------- |
| Tatoeba    | sentences    | 70.6%    |
| WiLI-2018  | paragraphs   | ~90%     |
| WiLI words | single words | 53.6%    |

The same model, three difficulty levels — which is why a single "accuracy"
number is meaningless without the breakdown.

## Per-language F1

Across 288 languages with ≥50 test examples, median F1 is ~0.55. The
distribution is wide:

- **Top**: `mal` (Malayalam) 0.99, `div` (Dhivehi) 0.99, `bod` (Tibetan) 0.99 —
  distinct scripts are easy.
- **Bottom**: `afb`/`ajp`/`apc`/`ary` at F1 = 0 — tiny support (11–20 examples),
  essentially unmeasured.
- **Interesting failure**: `hbs` (Serbo-Croatian) scores F1 0.05 with 974
  examples — the model splits it into `srp`/`hrv`/`bos`, which is arguably
  _correct_ behavior for mutually intelligible standards.

## Confidence calibration

This is the number that matters for a CLI tool:

| Confidence | Share of predictions | Accuracy  |
| ---------- | -------------------- | --------- |
| ≥ 0.9      | 30.2%                | **98.2%** |
| < 0.5      | —                    | 27.8%     |

Mean confidence on correct predictions is 0.75 vs 0.27 on incorrect ones — the
softmax scores are genuinely informative, so callers can threshold ("only trust
it above 0.8") instead of trusting blindly.

## Leakage checks

Before reporting any of this, the trainer verifies:

- 0 duplicate texts across train/validation/test splits
- 0 evaluation languages missing from training
- Class imbalance ratio reported (308.1), not hidden
- Accuracy flagged if suspiciously high (it isn't)

> Next: [The model artifact](/blog/machine-learning-artifact/) — how all of this
> ships as a single directory the CLI loads.
