# Transcription

`linguae transcribe` extracts the audio track from a video/audio file and
transcribes it locally with whisper.cpp (compiled into the binary via
`whisper-rs`). It was merged in from the former `transcribers` project.

```sh
linguae transcribe (--file <PATH> | --url <URL>) [OPTIONS]
```

Exactly one of `--file` or `--url` is required (except for `--list-models`).
Requires `ffmpeg` on `PATH` (`ffprobe` optional but recommended). URL inputs
are downloaded first via the `yt-dlp` crate; a `yt-dlp` binary on `PATH` is
preferred, otherwise one is installed into `~/.cache/linguae/dlp`.

## Options

| Option                    | Default   | Description                                                                                       |
| ------------------------- | --------- | ------------------------------------------------------------------------------------------------- |
| `--file <PATH>`           | —         | Local video/audio file (mp4, mkv, mov, wav, mp3, ...)                                             |
| `--url <URL>`             | —         | `http(s)` URL — YouTube videos/shorts, Instagram reels, etc. Downloaded via yt-dlp first          |
| `-m`, `--model <MODEL>`   | `base.en` | Model name or path to a `.bin` file                                                               |
| `--list-models`           | —         | List known model names and exit                                                                   |
| `-l`, `--language <LANG>` | `auto`    | Spoken language code or `auto` for detection                                                      |
| `-f`, `--format <FORMAT>` | `srt`     | Output format: `txt`, `srt`, `vtt`, `json`                                                        |
| `-t`, `--threads <N>`     | auto      | Decoder threads (defaults to available parallelism, capped at 8)                                  |
| `--start <SEC>`           | `0`       | Start transcription at `SEC` seconds into the media                                               |
| `--duration <SEC>`        | end       | Transcribe at most `SEC` seconds                                                                  |
| `--prompt <TEXT>`         | —         | Initial prompt to bias recognition (names, jargon, context)                                       |
| `--translate`             | off       | Translate speech into English                                                                     |
| `-o`, `--output <PATH>`   | stdout    | Write output to `PATH` instead of stdout (`-` = stdout)                                           |
| `--keep-audio`            | off       | Keep the extracted 16 kHz WAV (copied next to output / cwd, path on stderr)                       |
| `-a`, `--audio <FORMAT>`  | —         | Also write audio as `wav`, `mp3` or `m4a` (source sample rate kept)                               |
| `--audio-only`            | off       | Only convert audio; requires `--audio`, skips transcription                                       |
| `--detect`                | off       | Identify the transcript's language with the linguae model (stderr: `detected language: xx (NN%)`) |
| `--device <DEVICE>`       | `cpu`     | Inference device for `--detect`: `cpu`, `cuda`, `metal`                                           |
| `--artifact <PATH>`       | —         | Linguae artifact for `--detect` (same resolution as the top-level CLI)                            |

## Examples

```sh
# srt transcript to stdout (default)
linguae transcribe --file video.mp4

# write a subtitles file
linguae transcribe --file video.mp4 -f srt -o out/video   # -> out/video.srt

# transcribe a YouTube video
linguae transcribe --url "https://youtu.be/…" -f txt

# clip a section, translate, keep the wav
linguae transcribe --file lecture.mkv --start 120 --duration 300 \
    --translate --keep-audio -o clips/intro

# audio extraction only
linguae transcribe --file video.mp4 --audio mp3 --audio-only   # -> video.mp3

# transcript + linguae language detection
linguae transcribe --file video.mp4 --detect
```

## Models

`--model` accepts a whisper.cpp model name (`tiny`, `base`, `small`,
`medium`, `large`, `base.en`, `large-v3-turbo`, ...) or a path to a local
`.bin` file. Named models are downloaded once into
`$LINGUAE_MODEL_DIR` (if set) or `~/.cache/linguae/models` via `curl`.
`--list-models` prints the known names.

## HTTP and MCP

Transcription is also exposed through the existing servers:

- `POST /api/transcribe` on `linguae serve` — JSON body
  `{"input": "<path-or-url>", "format": "srt", "detect": true, ...}` →
  `{"text": "...", "language": "...", "confidence": 0.x}`.
- MCP tools `transcribe` and `list_models` on `linguae mcp` / `linguae mcp
--http <addr>` — same parameters as the CLI flags.

## Notes

- Output goes to stdout as plain text; diagnostics go to stderr, so
  `linguae transcribe -f txt --file a.mp4 > a.txt` is safe.
- Building from source requires `cmake` and a C++ toolchain
  (whisper.cpp compiles via cmake inside `whisper-rs-sys`).
- The whisper input contract is exactly 16 kHz mono PCM16 WAV — produced
  by `linguae-ffmpeg`'s `extract_audio_with`; do not relax it.
