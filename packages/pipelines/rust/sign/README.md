# signers-pipeline (Rust)

Rust twin of `packages/pipelines/python/sign`. Same stages where a native Rust
backend exists; MediaPipe-bound stages stay on the Python side.

```bash
cargo build --release
./target/release/signers-rs features --input raw.csv --output landmarks.csv
./target/release/signers-rs train     --csv landmarks.csv --output model.json
./target/release/signers-rs infer     --model model.json --csv rows.csv [--raw]
```

## Stage mapping

| Python (`signers …`) | Rust (`signers-rs …`) | Notes                                                                                                                              |
| -------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `extract`            | `features`            | raw 63-landmark CSV rows → contract `landmarks.csv` (126 features + label). Image→landmark detection is MediaPipe — stays Python.  |
| `train`              | `train`               | smartcore `RandomForestClassifier` → serde `model.json` (portable, unlike `.pkl`)                                                  |
| `test` (webcam)      | `infer`               | batch prediction over a CSV of feature (or `--raw` landmark) rows; the webcam loop stays Python (no mature MediaPipe Rust binding) |
| `convert` (pkl→onnx) | —                     | `model.json` is already the portable artifact; ONNX export stays on the Python path                                                |

## Model format

`model.json` = `{ classes, n_features, forest }` where `forest` is the
serde-serialised smartcore RandomForest (numeric labels are encoded to
`u32` class indices; the class table is stored alongside). Load with
`ModelFile::load`, predict with `ModelFile::predict`.

## Commands

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```
