# AGENTS.md — examples/jarvis

Local JARVIS voice demo: browser chat UI → free STT (Web Speech API) →
LLM brain → XTTS-v2 voice clone → spoken reply (voice-tts baseline
fallback).

## Structure

- `server.py` — stdlib `http.server` app (no extra deps):
  - `GET /` — single-page UI (mic button, text input, chat log)
  - `POST /api/chat {text}` — LLM reply + synthesized WAV URL
  - `GET /api/audio/<file>` — serves generated WAVs
  - LLM: OpenAI-compatible endpoints via `GROQ_API_KEY` /
    `OPENROUTER_API_KEY` (free tiers), JARVIS system prompt, rolling
    10-message history; falls back to `_canned_reply` pattern matching
    when no key is set — the demo must always work offline.
  - TTS: spawns `packages/pipelines/python/voice-xtts/.venv/bin/voice-xtts
serve --port $VOICE_XTTS_PORT --out-dir outputs/server-audio` at
    startup (requires `datasets/jarvis-xtts/reference.wav`); POSTs
    `/synthesize` per reply. Falls back to `voice-tts synthesize` with
    `checkpoints/best.pt` (`VOICE_TTS_CHECKPOINT` overrides) when XTTS
    is missing or errors.
- `phrases.txt` / `examples.sh` — batch synthesis of Jarvis lines
  (`--no-play` to skip `afplay`); prefers XTTS serve, falls back to
  voice-tts.
- `voice-tts-models.zip` / `voice-xtts-models.zip` — trained artifacts
  (CI workflow artifacts); extract in place.

## Commands

```bash
cd examples/jarvis
unzip voice-tts-models.zip        # once (fallback TTS)
# XTTS setup (one-time): see README — voice-fetch export, voice-xtts
# prepare + reference
python3 server.py --port 8377     # open http://localhost:8377
./examples.sh                     # speak phrases.txt via afplay
```

## Conventions

- Stdlib only for `server.py` — do not add web frameworks or pip deps;
  the voice-xtts/voice-tts venvs are the only Python environments.
- Keep responses short (LLM `max_tokens` ~120, persona says ≤2 sentences)
  — XTTS synthesis is ~RTF 1.7 on CPU, so long replies are slow.
- `voice-xtts serve` writes WAVs straight into `outputs/server-audio/`
  with timestamped names; files are gitignored. Clean periodically.
- XTTS-v2 weights are CPML non-commercial — keep this demo non-commercial.
- Never commit the model zips, checkpoints, reference clips, or WAVs.

## Validation

`python3 server.py` then `curl -X POST localhost:8377/api/chat
-H 'content-type: application/json' -d '{"text":"status report"}'` must
return JSON with `reply` and an `audio` path that serves `audio/wav`.
First request after startup may take minutes while XTTS loads.
