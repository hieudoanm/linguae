# voice-tts

CPU-first neural TTS / voice-cloning pipeline for the
[broduer→derekurban2001 Jarvis voice samples](../../../data/voice) dataset
(720 clips, text + embedded WAV). Baseline architecture: character encoder →
duration predictor → mel decoder → Griffin-Lim vocoder. PyTorch only, no CUDA.

```bash
make sync
make validate     # dataset report -> outputs/data_validation.json
make train        # -> checkpoints/{latest,best}.pt + history.json
make eval         # -> outputs/eval/{report.json,report.csv}
make export       # -> exports/{model.pt,model.safetensors,model.onnx?}
make synth TEXT="Hello there" OUT=outputs/generated.wav
make diagnose
```

Config: `configs/training.yaml` (data/features/model/training/evaluation).
Env overrides: `VOICE_TTS_<SECTION>__<KEY>` (e.g. `VOICE_TTS_TRAINING__STEPS=10`).
Resume: `uv run voice-tts train --resume checkpoints/latest.pt`.

ONNX export covers the mel decoder only (`uv sync --extra onnx`); duration
prediction and the length regulator stay in PyTorch.
