# signers-pipeline

The four-stage ASL recognition pipeline, ported from
`drive/images/jpg/asl` into one uv project with a `signers` CLI.

```bash
uv sync --extra dev
uv run signers extract --output landmarks.csv   # --dataset defaults to ../../data/sign/us
uv run signers train   --csv landmarks.csv --output models/sign_model.pkl
uv run signers test    --model models/sign_model.pkl
uv run signers convert --model models/sign_model.pkl --output models/sign_model.onnx
```

## Stages

| Stage     | Module        | What it does                                                           |
| --------- | ------------- | ---------------------------------------------------------------------- |
| `extract` | `extract.py`  | `../../data/sign/us/<LABEL>/*.jpg` → MediaPipe Hands → `landmarks.csv` |
| `train`   | `train.py`    | `landmarks.csv` → stratified split → RandomForest → `sign_model.pkl`   |
| `test`    | `realtime.py` | webcam → MediaPipe → `extract_features` → live letter overlay          |
| `convert` | `convert.py`  | `sign_model.pkl` → skl2onnx (opset 12) → `model.onnx`                  |

`features.py` holds the shared transform — mirror X, wrist-normalise by
the wrist→middle-MCP distance, append 21 bone vectors — used identically
by `extract`, `test`, and any future stage. It depends only on
`.x`/`.y`/`.z` attributes, so it's unit-testable without MediaPipe.

## Bundled data

- `../../data/sign/us/` (`packages/pipelines/data/sign/us/`) — the ASL alphabet JPGs
  (`<LABEL>/*.jpg`), migrated from the original repo.
- `landmarks.csv` — the extracted 126-feature dataset (2,390 rows).
- `models/sign_model.pkl` — the trained RandomForest migrated from the
  original repo.
- `models/hand_landmarker.task` — MediaPipe HandLandmarker model required
  by `extract`/`test` (tasks API, mediapipe ≥ 1.3); override with
  `--landmarker`.

## Rust twin

`../../rust/sign/` contains `signers-rs`, a cargo port of the same stages where a native
backend exists (`features`, `train` via smartcore RF → `model.json`, `infer`).
MediaPipe-bound stages (`extract` image detection, `test` webcam) remain
Python-only — see `../../rust/sign/README.md` for the stage mapping.

## Dataset contract

`landmarks.csv` follows the `signers_pipeline.data` contract (Python:
`src/signers_pipeline/data/`; Rust: `src/data/` in `../../rust/sign/`): 126 feature
columns + a `label` column; labels are the 24 static ASL letters
`A–I`, `K–Y`.

## Fixes vs the original scripts

- `2-train` declared `keras`/`tensorflow` but never used them — dropped.
- `3-test` fed **raw 63 landmarks** into a model trained on **126
  features** (it would have failed at `predict`). It now runs the same
  `extract_features` transform as `extract`.
- `1-extract` wrote a headerless CSV that `pd.read_csv` then consumed as
  column names; the port writes an explicit `f0…f125,label` header and
  `signers_pipeline.data.load_csv` skips it.
- `4-convert` hardcoded `../../../app/public/models/` — output path is now
  a CLI argument.
