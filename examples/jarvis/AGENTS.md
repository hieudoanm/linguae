# AGENTS.md — examples/jarvis

Local JARVIS voice demo: browser chat UI → free STT (Web Speech API) →
LLM brain → local `voice-tts` synthesis → spoken reply.

## Structure

- `server.py` — stdlib `http.server` app (no extra deps):
  - `GET /` — single-page UI (mic button, text input, chat log)
  - `POST /api/chat {text}` — LLM reply + synthesized WAV URL
  - `GET /api/audio/<file>` — serves generated WAVs
  - LLM: OpenAI-compatible endpoints via `GROQ_API_KEY` /
    `OPENROUTER_API_KEY` (free tiers), JARVIS system prompt, rolling
    10-message history; falls back to `_canned_reply` pattern matching
    when no key is set — the demo must always work offline.
  - TTS: shells out to `packages/pipelines/python/voice/.venv/bin/voice-tts`
    with `checkpoints/best.pt` (`VOICE_TTS_CHECKPOINT` overrides).
- `phrases.txt` / `examples.sh` — batch synthesis of Jarvis lines
  (`--no-play` to skip `afplay`).
- `voice-tts-models.zip` — trained artifact (CI `voice-tts-models`
  workflow artifact); extract in place for `checkpoints/`, `exports/`,
  `outputs/eval/`.

## Commands

```bash
cd examples/jarvis
unzip voice-tts-models.zip        # once
python3 server.py --port 8377     # open http://localhost:8377
./examples.sh                     # speak phrases.txt via afplay
```

## Conventions

- Stdlib only for `server.py` — do not add web frameworks or pip deps;
  the voice-tts venv is the only Python environment involved.
- Keep responses short (LLM `max_tokens` ~120, persona says ≤2 sentences)
  — synthesis time scales with text length.
- Audio is synthesized per request to `outputs/server-audio/`; files are
  gitignored. Clean periodically.
- Never commit the model zip, checkpoints, or generated WAVs.

## Validation

`python3 server.py` then `curl -X POST localhost:8377/api/chat
-H 'content-type: application/json' -d '{"text":"status report"}'` must
return JSON with `reply` and an `audio` path that serves `audio/wav`.
