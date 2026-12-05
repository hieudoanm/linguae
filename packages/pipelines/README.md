# pipelines

Alternative implementations of the Linguae data/training pipelines that live
outside the Cargo workspace. Each subdirectory is a self-contained project.

## Contents

| Directory            | Stack                       | What it does                                                                                                                                          |
| -------------------- | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`python/`](python/) | Python ≥3.10 · PyTorch · uv | Port of `packages/pipelines/rust` — dataset cleaning/splitting, CharCNN training, metrics, plots, safetensors artifact export, `verify` parity checks |

## Relationship to `crates/`

- `packages/pipelines/data` remains the canonical dataset builder (`cargo run -p
linguae-data -- all`) — the Python pipeline consumes the same corpora under
  `packages/pipelines/data/datasets` and delegates to it via `make csv`.
- `packages/pipelines/rust` remains the canonical trainer. The Python port mirrors
  it module-for-module: same `LINGUAE_*` env vars, same deterministic SplitMix64
  splits, same `linguae.language-detector/2` artifact schema, so artifacts from
  either pipeline load in `linguae-core` / the `linguae` CLI.
- Artifacts are **not** interchangeable at the byte level (different framework
  RNGs for dropout/init), but the contract is identical.

## Quick start

```bash
cd packages/pipelines/python
uv sync
make csv train verify    # build data (via linguae-data), train, verify
```

See [`python/README.md`](python/README.md) and
[`python/AGENTS.md`](python/AGENTS.md) for details.
