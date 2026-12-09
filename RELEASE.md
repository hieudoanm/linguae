## OpenVoice — latest build

![OpenVoice — local-first language detection](assets/branding/png/og.png)

OpenVoice detects the language of text with a character-level CNN trained
from scratch — no cloud, no pretrained weights, no network calls at
inference. One Rust CLI with an embedded model: predict from the command
line, serve an HTTP API, or expose detection to agents over MCP.

### Download

| Platform            | Asset                                   |
| ------------------- | --------------------------------------- |
| Linux x86_64        | `cli-voice-x86_64-unknown-linux-gnu`    |
| Linux ARM64         | `cli-voice-aarch64-unknown-linux-gnu`   |
| macOS Apple Silicon | `cli-voice-aarch64-apple-darwin`        |
| macOS Intel         | `cli-voice-x86_64-apple-darwin`         |
| Windows x86_64      | `cli-voice-x86_64-pc-windows-msvc.exe`  |
| Windows ARM64       | `cli-voice-aarch64-pc-windows-msvc.exe` |

Or install from source:

```sh
./scripts/install.sh        # release binary → ~/.local/bin
./scripts/install-local.sh  # always build from this checkout
```

### Quick start

```sh
echo "Bonjour le monde" | voice          # → fra
voice serve                                # HTTP API on :8080
curl -X POST localhost:8080/api/detect \
  -H 'content-type: application/json' \
  -d '{"text":"Hallo Welt"}'
voice mcp                                  # MCP server over stdio
```

### Documentation

- [README](https://github.com/hieudoanm/open.voice#readme)
- [Docs site](https://hieudoanm.github.io/voice/docs/)
