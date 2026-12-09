#!/usr/bin/env bash
# Speak Jarvis-style lines with the voice-tts baseline model.
#
#   ./examples.sh [--no-play] [phrases.txt]
#
# Generates one WAV per line into outputs/audio/ and plays each clip
# (afplay on macOS). --no-play only writes the files.
#
# Requires the model artifact extracted in this directory
# (checkpoints/, exports/, outputs/eval/) and the python/voice venv.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
PKG="$ROOT/packages/pipelines/python/voice"
CKPT="${VOICE_TTS_CHECKPOINT:-$DIR/checkpoints/best.pt}"
OUT="$DIR/outputs/audio"

PLAY=1
PHRASES="$DIR/phrases.txt"
for arg in "$@"; do
  case "$arg" in
    --no-play) PLAY=0 ;;
    *) PHRASES="$arg" ;;
  esac
done

[ -f "$CKPT" ] || { echo "missing checkpoint: $CKPT (unzip voice-tts-models.zip first)" >&2; exit 1; }
[ -f "$PHRASES" ] || { echo "missing phrases file: $PHRASES" >&2; exit 1; }
[ -x "$PKG/.venv/bin/voice-tts" ] || (cd "$PKG" && uv sync --extra dev >/dev/null)

case "$(uname -s)" in
  Darwin) PLAYER=afplay ;;
  *) PLAYER="" ;;
esac

mkdir -p "$OUT"
i=0
while IFS= read -r line || [ -n "$line" ]; do
  [ -z "$line" ] && continue
  i=$((i + 1))
  wav="$OUT/$(printf '%02d' "$i").wav"
  "$PKG/.venv/bin/voice-tts" synthesize --checkpoint "$CKPT" --text "$line" --output "$wav" >/dev/null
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
