# Examples

Test the `voice` CLI against a large set of sample texts.

## Usage

```bash
cd examples
chmod +x examples.sh
./examples.sh
```

The script builds the CLI (`cargo build --release -p voice`) and runs it on every non-empty line in `examples.txt`, printing `text -> language`.

Agents and humans can edit `examples.txt` to add more cases.

## Transcription examples

`transcribe/` holds sample videos, URLs, and expected transcripts for
`voice transcribe` (merged from the former transcribers repo):

```bash
./examples/transcribe/examples.sh            # all videos + urls.txt
FORMAT=txt MODEL=small ./examples/transcribe/examples.sh
```

## Jarvis voice example

`jarvis/` synthesizes Jarvis-style phrases with the `voice-tts` CPU model
(`packages/pipelines/python/voice`). Unzip the trained artifact there first:

```bash
cd examples/jarvis
unzip voice-tts-models.zip
./examples.sh          # generate + speak each line (afplay on macOS)
./examples.sh --no-play # only write WAVs -> outputs/audio/
```

`phrases.txt` holds Jarvis-style Iron Man lines; edit it freely. The zip and generated audio are
gitignored — grab the artifact from the `voice-tts-models` CI workflow run.
