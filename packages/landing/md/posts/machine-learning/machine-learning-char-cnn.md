---
title: 'Why a Character-Level CNN'
description: 'How OpenVoice\'s CharCNN turns raw characters into a 329-way language prediction — embeddings, parallel convolutions, masked pooling, and length embeddings.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 2
tags: ['machine-learning', 'cnn', 'rust', 'candle', 'architecture']
---

# Why a Character-Level CNN

The first design decision in OpenVoice was the input representation. Word-level
models need a vocabulary per language — hundreds of thousands of tokens for 329
languages, most of them rare. Character-level models sidestep that tentirely:
the vocabulary is just the set of characters that appear in the training data.

## The pipeline

```
text → NFC normalize → collapse whitespace → char ids → CharCNN → logits[329]
```

`voice-core` implements `CharCNN` on top of Candle tensors. The shipped
`config.json` describes the exact architecture:

| Component           | Value                                   |
| ------------------- | --------------------------------------- |
| Character embedding | 32 dimensions, `<pad>`=0, `<unk>`=1     |
| Vocabulary          | 13,093 characters                       |
| Conv branches       | kernel sizes 3, 5, 7 — 128 filters each |
| Pooling             | masked max + masked mean, concatenated  |
| Length embedding    | 8 dims over buckets 16/32/64/128/256    |
| Classifier          | linear → 329 logits                     |
| Dropout             | 0.3                                     |
| Max input length    | 256 characters (right-padded)           |

## Why parallel kernels

A single kernel size forces the network to pick one n-gram scale. Language
identification lives at multiple scales at once:

- **3-grams** catch diacritics and short function words (`ção`, `ich`, `the`)
- **5-grams** capture morphology (`-mente`, `-ung`, `-tion`)
- **7-grams** see short words and clitics whole (`del`, `van`, `não`)

Running three branches in parallel and concatenating their pooled features lets
the classifier weight each scale independently. It is the same trick text-CNNs
use for sentiment, applied to script instead of semantics.

## Masked pooling

Inputs are right-padded to 256 characters, but most strings are far shorter —
the median training text is **9 characters**. Naive max-pooling over the full
sequence would let padding dominate; masked pooling only aggregates positions
that contain real characters. The length embedding adds a coarse "how long is
this?" signal, which matters because a 4-character string and a 200-character
paragraph are very different evidence.

## What characters give you

Character models are robust in ways word models are not:

- **New languages** need no vocabulary retraining — unseen characters map to
  `<unk>` and the conv filters still see their shapes.
- **Code-mixed text** (English sentence with a Hindi name) keeps both scripts'
  signals instead of dropping out-of-vocabulary tokens.
- **Short inputs** — the hard case here — still carry orthographic signal:
  `gracias` vs `grazie` differ mostly in their last characters.

The cost is capacity: the model must learn morphology from scratch, which is why
the training set is millions of rows rather than thousands.

> Next: [The Candle training loop](/blog/machine-learning-training-loop/) — how
> `voice-train` turns these tensors into a 58%-accurate 329-way classifier on
> CPU.
