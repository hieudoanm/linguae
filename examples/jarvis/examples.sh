#!/usr/bin/env bash
# Speak Jarvis-style lines with the XTTS-v2 voice clone (falls back to the
# voice-tts baseline checkpoint when XTTS is not set up).
#
#   ./examples.sh [--no-play] [phrases.txt]
#
# XTTS: starts `voice-xtts serve` (model loads once), synthesizes each line
# into outputs/audio/NN.wav and plays each clip (afplay on macOS).
# Fallback: `voice-tts synthesize` per line using checkpoints/best.pt.
# --no-play only writes the files.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
XTTS_PKG="$ROOT/packages/pipelines/python/voice-xtts"
TTS_PKG="$ROOT/packages/pipelines/python/voice"
XTTS_DATA="$ROOT/packages/pipelines/data/voice/datasets/jarvis-xtts"
CKPT="${VOICE_TTS_CHECKPOINT:-$DIR/checkpoints/best.pt}"
OUT="$DIR/outputs/audio"
XTTS_PORT="${VOICE_XTTS_PORT:-8378}"

PLAY=1
PHRASES="$DIR/phrases.txt"
for arg in "$@"; do
  case "$arg" in
    --no-play) PLAY=0 ;;
    *) PHRASES="$arg" ;;
  esac
done

[ -f "$PHRASES" ] || { echo "missing phrases file: $PHRASES" >&2; exit 1; }

USE_XTTS=0
if [ -x "$XTTS_PKG/.venv/bin/voice-xtts" ] && [ -f "$XTTS_DATA/reference.wav" ]; then
  USE_XTTS=1
elif [ ! -f "$CKPT" ]; then
  echo "missing checkpoint: $CKPT and XTTS not set up" >&2
  exit 1
fi
[ -x "$TTS_PKG/.venv/bin/voice-tts" ] || (cd "$TTS_PKG" && uv sync --extra dev >/dev/null)

case "$(uname -s)" in
  Darwin) PLAYER=afplay ;;
  *) PLAYER="" ;;
esac

mkdir -p "$OUT"

XTTS_PID=""
if [ "$USE_XTTS" = "1" ]; then
  "$XTTS_PKG/.venv/bin/voice-xtts" serve --port "$XTTS_PORT" --out-dir "$OUT" \
    >/dev/null 2>&1 &
  XTTS_PID=$!
  trap 'kill "$XTTS_PID" 2>/dev/null || true' EXIT
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$XTTS_PORT/health" >/dev/null 2>&1 && break
    sleep 1
  done
fi

i=0
while IFS= read -r line || [ -n "$line" ]; do
  [ -z "$line" ] && continue
  i=$((i + 1))
  wav="$OUT/$(printf '%02d' "$i").wav"
  if [ "$USE_XTTS" = "1" ]; then
    name=$(curl -sf -X POST "http://127.0.0.1:$XTTS_PORT/synthesize" \
      -H 'content-type: application/json' \
      -d "$(python3 -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "$line")" \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["file"])')
    mv "$OUT/$name" "$wav"
  else
    "$TTS_PKG/.venv/bin/voice-tts" synthesize --checkpoint "$CKPT" --text "$line" --output "$wav" >/dev/null
  fi
  echo "[$i] $line"
  if [ "$PLAY" = "1" ]; then
    if [ -n "$PLAYER" ]; then
      "$PLAYER" "$wav"
    else
      echo "  (play manually: $wav)"
    fi
  fi
done < "$PHRASES"
echo "done: $i clips in $OUT"
