# AGENTS.md — packages/pipelines/python/sign (`signers-pipeline`)

Python implementation of the ASL recognition pipeline: `signers` CLI with
four stages — `extract` (dataset JPGs → MediaPipe landmarks →
`landmarks.csv`), `train` (CSV → RandomForest → `sign_model.pkl`),
`test` (webcam realtime inference), `convert` (pkl → ONNX). uv-managed
(`uv sync`, `uv.lock` committed). The Rust twin lives in
`packages/pipelines/rust/sign` (`signers-rs`: features/train/infer →
`model.json`).

## Structure

- `src/signers_pipeline/` — one module per stage plus shared code:
  - `cli.py` / `__main__.py` — argparse entry point (`signers` script).
  - `extract.py` — MediaPipe HandLandmarker over `../../data/sign/us/<LABEL>/*.jpg`.
  - `features.py` — the shared 126-dim transform (wrist-relative coords +
    bone vectors); must produce vectors identical to `features.rs`.
  - `train.py` — stratified split + RandomForest (`--seed`, `--test-size`,
    `--n-estimators`).
  - `realtime.py` — webcam loop with live letter overlay.
  - `convert.py` — skl2onnx export (`--opset`, default 12).
  - `data/` — the dataset contract: `labels.py` (24 letters A–I/K–Y),
    `schema.py` (126 features, label-last CSV), `dataset.py` (CSV loading).
- `tests/` — contract tests for labels/schema/features/dataset (no
  MediaPipe or image fixtures required).
- `../../data/sign/us/` (`packages/pipelines/data/sign/us/`) — the ASL alphabet
  JPGs. **Not** inside this package; `extract --dataset` defaults to
  `../../data/sign/us`.
- `landmarks.csv`, `models/hand_landmarker.task`, `models/sign_model.pkl` —
  bundled, tracked artifacts. Generated outputs under `models/` (e.g.
  `sign_model.onnx`) are gitignored.

## Commands

```bash
cd packages/pipelines/python/sign
uv sync --extra dev
uv run signers extract --output landmarks.csv
uv run signers train   --csv landmarks.csv --output models/sign_model.pkl
uv run signers test    --model models/sign_model.pkl   # webcam, ESC quits
uv run signers convert --model models/sign_model.pkl --output models/sign_model.onnx
uv run pytest -q && uv run ruff check src tests
```

All CLI path defaults are relative to this directory — run commands from
`packages/pipelines/python/sign`.

## Conventions

- **Contract parity is load-bearing.** `signers_pipeline.data` and
  `features.py` must stay in sync with `../../rust/sign/src/data/` and
  `features.rs`: same 24 labels, same 126-feature layout, same CSV
  schema, identical feature vectors. Any schema change lands in both
  languages.
- **Stage boundary.** MediaPipe-bound stages (`extract` image→landmark,
  `test` webcam) are Python-only — there is no mature Rust MediaPipe
  binding. The Rust twin covers `features`/`train`/`infer`; do not add
  Python-only dependencies to the Rust side or vice versa.
- Keep files lean and focused; arrow functions are not a Python concern,
  but match the existing module-per-stage layout.
- Do not commit generated artifacts (`models/*.onnx`, `__pycache__`,
  `.venv`, caches) — see `.gitignore`.

## Validation

`uv run ruff check src tests` clean and `uv run pytest -q` green.
`make -C packages/pipelines/python/sign test` from the repo root.
