# How to install the voice CLI on macOS (Apple Silicon)

For Macs with an M-series chip (arm64). The OpenVoice CLI for the
language-detection pipeline.

## Option 1: install script (recommended)

```sh
curl -fsSL https://github.com/hieudoanm/open.voice/master/scripts/install.sh | bash
```

The script detects `macos/arm64` and downloads `cli-voice-aarch64-apple-darwin`
from the
[latest release](https://github.com/hieudoanm/open.voice/releases/latest). It
installs to `~/.local/bin/voice` — override with `INSTALL_DIR=/path`.

## Option 2: manual download

1. Open the [downloads page](https://hieudoanm.github.io/open.voice/downloads/)
   and download **macOS (Silicon)** under **CLI** —
   `cli-voice-aarch64-apple-darwin`.
2. Make it executable and move it onto your `PATH`:

```sh
chmod +x cli-voice-aarch64-apple-darwin
mv cli-voice-aarch64-apple-darwin ~/.local/bin/voice
```

3. Verify:

```sh
voice --version
```

## Troubleshooting

- `voice: command not found` — the install directory is not on your `PATH`. Add
  `export PATH="$HOME/.local/bin:$PATH"` to your shell profile.
- Gatekeeper warning — the binary is unsigned. Right-click → Open, or run
  `xattr -d com.apple.quarantine` on the installed binary.
