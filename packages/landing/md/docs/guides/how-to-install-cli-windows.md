# How to install the voice CLI on Windows

For 64-bit Windows. The OpenVoice CLI for the language-detection pipeline.

The release binary is a native `.exe`. The install script is bash, so on Windows
run it from **Git Bash** or **WSL** — or download the binary manually.

## Option 1: install script (recommended)

```sh
curl -fsSL https://github.com/hieudoanm/open.voice/master/scripts/install.sh | bash
```

The script detects Windows and downloads the matching binary —
`cli-voice-x86_64-pc-windows-msvc.exe` on x86_64 or
`cli-voice-aarch64-pc-windows-msvc.exe` on ARM64 — installing it to
`~/.local/bin/voice` (or the path you pass as `INSTALL_DIR`).

## Option 2: manual download

1. Open the [downloads page](https://hieudoanm.github.io/open.voice/downloads/)
   and download **Windows** (x86_64) or **Windows (ARM)** under **CLI** —
   `cli-voice-x86_64-pc-windows-msvc.exe` or
   `cli-voice-aarch64-pc-windows-msvc.exe`.
2. Rename it to `voice.exe` and place it in a directory on your `PATH` (for
   example `%LOCALAPPDATA%\Programs\voice\` or `C:\tools\`).
3. Open a new terminal and verify:

```powershell
voice --version
```

## Troubleshooting

- `voice is not recognized` — the directory is not on `PATH`. Add it via
  Settings → Environment Variables, or call the binary by full path.
- SmartScreen warning — the binary is unsigned. Choose **More info → Run
  anyway**.
