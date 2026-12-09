# Jarvis voice demo

Talk to a local JARVIS: your voice (or typed text) → free LLM → Jarvis-voice
reply spoken by the XTTS-v2 voice clone (falls back to the `voice-tts`
baseline when XTTS is not set up).

## Setup

```bash
cd examples/jarvis
# XTTS voice clone (preferred): prepare the dataset + pick a reference clip
cd ../../packages/pipelines/data/voice && make download export
cd ../../../packages/pipelines/python/voice-xtts
uv sync && uv run voice-xtts prepare && uv run voice-xtts reference
cd ../../../examples/jarvis

python3 server.py --port 8377
```

Open <http://localhost:8377>, press **MIC** (browser speech recognition) or
type and hit Enter. On startup the server spawns `voice-xtts serve`
(`VOICE_XTTS_PORT`, default 8378), which keeps the ~2 GB XTTS model loaded —
first start takes a few minutes, replies take a few seconds each.

## LLM brain (optional)

Without a key, JARVIS answers from built-in canned responses. For real
conversations, export a free-tier key:

```bash
export GROQ_API_KEY=gsk_...        # console.groq.com — free
# or
export OPENROUTER_API_KEY=sk-or-... # openrouter.ai — free models
python3 server.py
```

Provider order: Groq (`llama-3.1-8b-instant`) → OpenRouter
(`llama-3.3-70b-instruct:free`) → canned fallback.

## Batch phrases

```bash
./examples.sh            # synthesize + speak phrases.txt (afplay, macOS)
./examples.sh --no-play  # only write WAVs to outputs/audio/
```

Uses XTTS when `reference.wav` exists, else the `voice-tts` checkpoint
(`VOICE_TTS_CHECKPOINT=/path/to.pt` overrides). Edit `phrases.txt` for
custom lines.

## Notes

- `voice-tts-models.zip` / `voice-xtts-models.zip` and all generated audio
  are gitignored — fetch artifacts from the `voice` / `voice-xtts` CI
  workflow runs.
- **XTTS-v2 weights are CPML (non-commercial)** — demo/personal use only.
- The `voice-tts` baseline is CPU-trained and robotic; XTTS zero-shot
  cloning is the quality path.
