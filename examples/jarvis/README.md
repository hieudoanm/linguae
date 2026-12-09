# Jarvis voice demo

Talk to a local JARVIS: your voice (or typed text) → free LLM → Jarvis-voice
reply spoken by the `voice-tts` model.

## Setup

```bash
cd examples/jarvis
unzip voice-tts-models.zip        # trained model artifact (or: gh run download)
python3 server.py --port 8377
```

Open <http://localhost:8377>, press **MIC** (browser speech recognition) or
type and hit Enter. Replies are synthesized with `checkpoints/best.pt` and
played automatically.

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

Edit `phrases.txt` for custom lines; `VOICE_TTS_CHECKPOINT=/path/to.pt`
selects a different checkpoint.

## Notes

- `voice-tts-models.zip` and all generated audio are gitignored — fetch the
  artifact from the `voice-tts-models` CI workflow run.
- The baseline TTS model is CPU-trained and robotic; it proves the pipeline,
  not voice-clone quality.
