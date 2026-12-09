# voice-fetch

Downloads the [derekurban2001/jarvis-voice-samples](https://huggingface.co/datasets/derekurban2001/jarvis-voice-samples)
voice dataset into `datasets/jarvis/` via `huggingface_hub.snapshot_download`.

The repo is private/gated — put `HF_TOKEN=hf_...` (a token with read access to
`derekurban2001/jarvis-voice-samples`) in `.env` next to `pyproject.toml`, or export it, before
`make download`. `.env` is gitignored.

```bash
make sync
make download          # or: uv run voice-fetch --repo <owner>/<name>
```
