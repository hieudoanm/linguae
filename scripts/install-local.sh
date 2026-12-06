#!/usr/bin/env bash
#
# install-local.sh — Build (if needed) and install linguae from this checkout.
#
# Unlike install.sh (which downloads a prebuilt release), this script always
# installs the binary produced by the local working tree, making it suitable
# for development and testing local changes.
#
# Usage:
#   ./scripts/install-local.sh
#   INSTALL_DIR=/usr/local/bin ./scripts/install-local.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BINARY="$REPO_ROOT/target/release/linguae"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"

# --- Detect platform ---------------------------------------------------------
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$ARCH" in
    x86_64 | amd64) ARCH="x86_64" ;;
    arm64 | aarch64) ARCH="aarch64" ;;
esac
OS_LOWER="$(echo "$OS" | tr '[:upper:]' '[:lower:]')"
echo "Detected platform: ${OS_LOWER}-${ARCH}"

case "$OS_LOWER" in
    darwin | linux) ;;
    *)
        echo "warning: untested platform '${OS}'; continuing anyway" >&2
        ;;
esac

# --- Ensure a fresh release build exists -------------------------------------
needs_build=0
if [[ ! -x "$BINARY" ]]; then
    needs_build=1
    echo "No release build found at target/release/linguae"
elif [[ Cargo.toml -nt "$BINARY" || Cargo.lock -nt "$BINARY" ]] \
    || [[ -n "$(find crates -type f -name '*.rs' -newer "$BINARY" -print -quit 2>/dev/null)" ]]; then
    needs_build=1
    echo "Release build is stale (sources changed since last build)"
fi

if [[ "$needs_build" -eq 1 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "error: cargo not found; install the Rust toolchain from https://rustup.rs" >&2
        exit 1
    fi
    echo "Building release binary (this may take a while)..."
    cargo build --release -p linguae
fi

if [[ ! -x "$BINARY" ]]; then
    echo "error: build finished but $BINARY is missing" >&2
    exit 1
fi

# --- Install (always overwrite: force fresh install) --------------------------
mkdir -p "$INSTALL_DIR"
install -m 0755 "$BINARY" "$INSTALL_DIR/linguae"
echo "Installed linguae to $INSTALL_DIR/linguae"

# A different `linguae` earlier on PATH would shadow this install. Warn
# instead of silently installing a binary the user cannot reach.
if command -v linguae >/dev/null 2>&1; then
    resolved="$(command -v linguae)"
    if [[ "$resolved" != "$INSTALL_DIR/linguae" ]]; then
        echo "warning: \`linguae\` currently resolves to $resolved, not $INSTALL_DIR/linguae" >&2
        echo "         reinstall with a directory earlier on PATH, e.g.:" >&2
        echo "           INSTALL_DIR=\$HOME/bin ./scripts/install-local.sh" >&2
    fi
else
    case ":$PATH:" in
        *":$INSTALL_DIR:"*) ;;
        *)
            echo "warning: $INSTALL_DIR is not on PATH; add it or invoke $INSTALL_DIR/linguae directly" >&2
            ;;
    esac
fi

# --- Model exports ------------------------------------------------------------
# The release ships model-linguae.{joblib,pkl,pt} and cli-linguae-model.zip
# (the artifact bundle the CLI loads). Reproduce the exports locally when the
# training artifact is present so the installed CLI can run offline.
MODELS_DIR="$REPO_ROOT/packages/pipelines/rust/written/artifacts/models"
ARTIFACT_DIR="$REPO_ROOT/packages/pipelines/rust/written/artifacts/linguae"
if [[ -f "$ARTIFACT_DIR/model.safetensors" ]]; then
    if [[ ! -f "$MODELS_DIR/linguae.joblib" ]] \
        || [[ "$ARTIFACT_DIR/model.safetensors" -nt "$MODELS_DIR/linguae.joblib" ]]; then
        if command -v uv >/dev/null 2>&1; then
            echo "Exporting model formats (joblib/pkl/pt)..."
            (cd "$REPO_ROOT/packages/pipelines/rust/written/export" && uv run python export_models.py)
        else
            echo "hint: install uv to export model formats (https://docs.astral.sh/uv/)" >&2
        fi
    fi
    if compgen -G "$MODELS_DIR/linguae.*" >/dev/null; then
        echo "Model exports: $MODELS_DIR"
        echo "  Point the CLI at the artifact with --artifact $ARTIFACT_DIR"
    fi
else
    echo "hint: no trained artifact at $ARTIFACT_DIR — skipping model export" >&2
fi

"$INSTALL_DIR/linguae" --help >/dev/null
