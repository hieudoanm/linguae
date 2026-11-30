---
title: 'Curating Language Data'
description:
  'How linguae-data turns Tatoeba, WiLI-2018, and word lists into a clean
  329-class corpus — normalization, deduplication, conflict removal, and
  subsampling.'
author: 'Linguae Team'
date: '2026-11-30'
order: 4
tags: ['machine-learning', 'data-science', 'datasets', 'rust', 'nlp']
---

# Curating Language Data

A language-identification model is only as good as its corpus, and the corpus is
where most of the engineering lives. `linguae-data` ingests three sources and
`linguae-train`'s dataset stage turns them into a clean, leak-free,
class-balanced-enough training set.

## The three sources

| Dataset    | Role  | Raw rows   | What it contributes                     |
| ---------- | ----- | ---------- | --------------------------------------- |
| Tatoeba    | short | 13,620,294 | Sentence pairs in hundreds of languages |
| WiLI-2018  | long  | 235,000    | Paragraphs across ~235 languages        |
| WiLI words | words | 3,048,676  | Per-language vocabulary (single words)  |

|                       | Count      |
| --------------------- | ---------- |
| Input rows            | 16,904,500 |
| Valid rows            | 16,903,970 |
| Unique languages seen | 448        |
| Final classes         | **329**    |

The 448 → 329 filter drops languages with too little data to learn from — a
deliberate trade: better to identify 329 languages well than 448 poorly.

## Cleaning steps that matter

The `validation` block of `metrics.json` records exactly what the pipeline
removed:

- **Normalization** — NFC + whitespace collapse; 44,499 rows changed.
- **Duplicates** — 820,366 duplicate texts collapsed; the same sentence
  appearing in train and test is the classic leakage bug, and the leakage check
  confirms **0** train/test or train/validation duplicates survive.
- **Conflicting labels** — 305,357 texts whose label disagreed across sources
  were dropped rather than guessed.
- **Empty/invalid rows** — 530 rows removed.

## The imbalance problem

After cleaning, the largest language has 2,062,007 examples and the smallest has
1 — a **308:1 imbalance ratio** even after subsampling caps the head at ~30,812
examples per language. Two mitigations:

1. **Per-language caps** during sampling keep head languages from dominating
   every batch.
2. **Dropout + weight decay** in the model absorb the residual skew.

The split is stratified: 1,981,218 train / 247,645 validation / 247,645 test
rows, with per-language test counts ranging 10–3,081.

## Why single words are in the corpus

The WiLI word lists look like noise — single words with no context — but they
are the hardest and most common real-world input: usernames, search queries,
tags. They make up ~67% of the test set (166,517 of 247,645) and are exactly
where accuracy is worst (51.5%). Keeping them in training is a choice to be
honest about difficulty rather than hide it.

> Next: [Evaluating 329 languages](/blog/machine-learning-evaluation/) — what
> the metrics say about all this data.
