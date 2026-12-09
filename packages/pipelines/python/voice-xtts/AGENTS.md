# AGENTS.md — packages/pipelines/python/voice-xtts (`voice-xtts`)

XTTS-v2 zero-shot voice cloning for the Jarvis dataset — produces an actual
voice (unlike the `voice-tts` scratch baseline, which stays robotic).

## Structure

- `src/voice_xtts/__main__.py` — single-module CLI:
  - `prepare` — `data/voice` exported WAVs (48 kHz) → 22.05 kHz mono PCM16
    - coqui `|`-delimited `metadata.csv` under `datasets/jarvis-xtts/`
  - `reference` — picks the longest clean 3–10 s clip → `reference.wav`
    - `reference.txt`
  - `finetune` — wraps `python -m TTS.bin.finetune` (coqui), `--epochs`,
    `--dry-run`
  - `synthesize` — zero-shot clone via `TTS.api.TTS.tts_to_file`
    (`speaker_wav=reference.wav`, `language=en`); `--model` accepts a
    fine-tuned checkpoint path
  - `doctor` — env/dataset readiness JSON
- `configs/default.yaml` — paths, base model, finetune hyperparams.

## Commands

```bash
make -C packages/pipelines/data/voice download export   # prerequisite
make -C packages/pipelines/python/voice-xtts sync
make -C packages/pipelines/python/voice-xtts prepare reference
make -C packages/pipelines/python/voice-xtts synth TEXT="..." OUT=out.wav
make -C packages/pipelines/python/voice-xtts finetune DRY_RUN=1
```

CI: `voice-xtts` job in `.github/workflows/train-models.yaml`
(`job=voice-xtts`, optional `voice-xtts-finetune` epochs input, default 0 =
zero-shot only).

## Conventions

- **Python 3.11 only** (`==3.11.*`) — coqui `TTS==0.22.0` requires `<3.12`;
  uv fetches the interpreter. Do not bump to 3.12+.
- **License**: XTTS weights are CPML (non-commercial). `COQUI_TOS_AGREED=1`
  is set programmatically for headless runs — the user must accept CPML
  terms; do not present this pipeline as commercial-safe.
- Dataset paths resolve against the package root; prepared data lives in
  `data/voice/datasets/jarvis-xtts/` (gitignored with `datasets/`).
- CPU only; expect slow synthesis (~real-time factor >1 on CI runners).

## Validation

`uv run voice-xtts doctor` shows `source_ready`/`prepared`/`reference` true;
`synthesize` must produce a playable WAV. `finetune --dry-run` prints the
coqui command without executing.
