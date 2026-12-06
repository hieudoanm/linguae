# AGENTS.md — packages/pipelines/python/written (`linguae-train-py`)

Python port of `packages/pipelines/rust/written`: dataset assembly, PyTorch CharCNN
training, metrics, SVG plots (matplotlib), artifact export and `verify`
parity checks. Produces the same `linguae.language-detector/2` safetensors
artifact that `linguae-core`/`linguae-cli` consume. uv-managed
(`uv sync`, `uv.lock` committed).

## Structure

- `src/linguae_train/` — package mirroring the Rust crate module-for-module:
  `rng` (SplitMix64), `text` (NFC + whitespace collapse — must stay
  byte-compatible with `linguae-core`), `vocab`, `config` (all `LINGUAE_*`
  env vars), `source` (CSV/TSV + validation), `dataset` (clean/split/stats),
  `data` (encoding + collation), `model` (CharCnn, candle tensor names),
  `train` (AdamW loop, length-bucketed batches, early stop), `metrics`,
  `export` (artifact files + manifest), `plots`, `convert`, `verify`,
  `__main__` (CLI: `train`/`convert`/`verify`).
- `models/` — timestamped artifact dirs (`linguae-YYYYMMDD-HHMMSS/`),
  gitignored; override with `LINGUAE_ARTIFACT_DIR`/`--artifact-dir`.
- `plots/` — diagnostic SVGs, gitignored; `--no-plots`/`LINGUAE_NO_PLOTS`.

## Commands

```bash
make -C packages/pipelines/python/written sync
make -C packages/pipelines/python/written csv train verify   # full pipeline
make -C packages/pipelines/python/written lint test
uv run linguae-train-py train --epochs 5 --device cpu
uv run linguae-train-py verify --device cpu
```

Data prep targets (`wili`/`tatoeba`/`words`/`csv`/`clean`) delegate to the
Rust `linguae-data` binary — same corpora as the Rust pipeline.

## Conventions

- All hyperparameters come from `LINGUAE_*` env vars with the same defaults
  as `packages/pipelines/rust/written` — do not hardcode; keep parity with
  `docs/reference.md`.
- Deterministic for fixed seed/env: dataset selection uses the SplitMix64
  port (`rng.py`) and sorted group iteration identical to the Rust `BTreeMap`
  order. Dropout uses torch's RNG (seeded with `LINGUAE_SEED`) — reproducible
  but not bit-identical to candle.
- `model.safetensors` tensor names must match the candle VarMap layout
  (`embedding.weight`, `convolutions.{i}.weight/bias`, `classifier.*`,
  `length_embedding.weight`) — `linguae` CLI inference depends on it.
- Artifact contract: `config.json`, `vocabulary.json` (`<pad>`=0, `<unk>`=1),
  `labels.json` (`idx2label`), `model.safetensors`, `manifest.json`
  (`schema_version: 2`), metrics/CSVs. Never write outside the resolved
  artifact dir.

## Validation

`make lint` (ruff check + format) and `make test` (pytest) clean;
`verify` must load artifacts produced by both this pipeline and the Rust
`linguae-train` (cross-check predictions on shared texts).
