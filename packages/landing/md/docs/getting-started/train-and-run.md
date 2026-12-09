# Train and run

## Train the model (optional)

A prebuilt artifact may already be present; retrain to reproduce it:

```bash
cargo run --release -p voice-data -- all   # build the WiLI, Tatoeba and word CSVs
cargo run --release -p voice-train -- train
```

The trainer writes the artifact to
`packages/pipelines/rust/written/artifacts/voice` and SVG plots to
`packages/pipelines/rust/written/artifacts/images`.

## Predict

```bash
target/release/voice "Bonjour tout le monde"
```

The CLI predicts exactly one language per input string.
