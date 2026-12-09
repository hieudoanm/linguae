# AGENTS.md — packages/pipelines/python/voice (`voice-tts`)

CPU-first neural TTS / voice-cloning pipeline for the Jarvis voice dataset
(`packages/pipelines/data/voice`, HF `derekurban2001/jarvis-voice-samples`,
720 clips, text + embedded 48 kHz WAV, single speaker).

## Structure

- `src/voice_tts/` — `text` (char vocab), `audio` (wav decode/resample),
  `mel` (log-mel + Griffin-Lim, torch-only), `dataset` (parquet → samples,
  validation, collation), `model` (`MicroTTS`: char encoder → duration
  predictor → mel decoder), `train` (teacher-forced mel + duration losses,
  latest/best checkpoints, history.json), `evaluate`, `export`
  (pt + safetensors + optional ONNX decoder), `synthesize`, `config`
  (YAML + `VOICE_TTS_*` env overrides), `__main__` (CLI).
- `configs/training.yaml` — data/features/model/training/evaluation.
- `checkpoints/`, `exports/`, `outputs/` — gitignored artifacts.

## Commands

```bash
make -C packages/pipelines/python/voice sync
make -C packages/pipelines/python/voice validate
make -C packages/pipelines/python/voice train STEPS=100
make -C packages/pipelines/python/voice eval export synth
uv run voice-tts diagnose
```

Dataset must be fetched first: `make -C packages/pipelines/data/voice download`.

## Conventions

- CPU only; no CUDA/torchaudio/librosa. Deps pinned; `pyarrow==26.x` required
  (25.x has no cp315 wheels).
- ONNX covers the mel decoder only — duration prediction and the
  repeat_interleave length regulator stay in PyTorch. onnxruntime has no
  cp315 wheels; verification uses `onnx.checker` (`--extra onnx`).
- Baseline model is a functional smoke-test architecture, not a quality TTS.
- Never commit dataset audio or checkpoints; `datasets/`/`checkpoints/` are
  gitignored and CI uploads them as workflow artifacts only.

## Validation

`uv run pytest tests -x -q` and `uv run ruff check src tests` clean;
`voice-tts data validate` must report 720 samples / 0 warnings on the full
dataset.
