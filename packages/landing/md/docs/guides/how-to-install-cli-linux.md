# How to install the voice CLI on Linux

For x86_64 Linux distributions. The OpenVoice CLI for the language-detection
pipeline.

## Option 1: install script (recommended)

```sh
curl -fsSL https://github.com/hieudoanm/open.voice/master/scripts/install.sh | bash
```

The script detects `linux/x86_64` and downloads
`cli-voice-x86_64-unknown-linux-gnu` from the
[latest release](https://github.com/hieudoanm/open.voice/releases/latest). It
installs to `~/.local/bin/voice` — override with `INSTALL_DIR=/path`.

## Option 2: manual download

1. Open the [downloads page](https://hieudoanm.github.io/open.voice/downloads/)
   and download **Linux** under **CLI** — `cli-voice-x86_64-unknown-linux-gnu`.
2. Make it executable and move it onto your `PATH`:

```sh
chmod +x cli-voice-x86_64-unknown-linux-gnu
mv cli-voice-x86_64-unknown-linux-gnu ~/.local/bin/voice
```

1. Verify:

```sh
voice --version
```

## Troubleshooting

- `voice: command not found` — ensure `~/.local/bin` is on your `PATH` (most
  distributions already include it).
- `No such file or directory` on a glibc system — the binary is built against
  glibc; on musl-based distros (Alpine) build from source instead.
