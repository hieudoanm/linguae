# voice-model-export

Exports the voice CharCNN artifact (`../artifacts/voice`) to
self-contained single-file model formats under `../artifacts/models`:

- `voice.pt` — PyTorch checkpoint (`config` + `state_dict` + `vocab` + `labels`)
- `voice.pkl` — pickle of `config` + numpy `weights` + `vocab` + `labels`
- `voice.joblib` — same payload via joblib

## Usage

```bash
uv sync
uv run python export_models.py [artifact_dir] [out_dir]
```

Defaults: `../artifacts/voice` → `../artifacts/models`.
