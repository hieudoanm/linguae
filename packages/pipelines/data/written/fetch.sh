#!/usr/bin/env bash
#
# fetch.sh — download the raw inputs for the written-language pipeline:
#   WiLI-2018  -> datasets/txt/wili-2018/   (Zenodo, md5-verified)
#   Tatoeba    -> datasets/csv/tatoeba.tsv  (downloads.tatoeba.org export)
#
# Resumable: existing outputs are skipped, partial downloads use curl -C -.
#
# Usage:
#   ./fetch.sh [datasets-dir]     # default: ./datasets or $LINGUAE_DATA_DIR
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${1:-${LINGUAE_DATA_DIR:-$HERE/datasets}}"

WILI_ZIP="https://zenodo.org/api/records/841984/files/wili-2018.zip/content"
WILI_MD5="3dc5bd41587811ad6b0d04ae2f235f84"
TATOEBA_URL="https://downloads.tatoeba.org/exports/sentences.tar.bz2"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fetch() { # url dest
    if [[ -f "$2" ]]; then
        echo "skip  $2 (exists)"
        return
    fi
    echo "fetch $1"
    curl -fsSL --retry 3 -C - -o "$2" "$1"
}

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1
    else md5 -q "$1"; fi
}

# --- WiLI-2018 -------------------------------------------------------------
WILI_DIR="$DATA_DIR/txt/wili-2018"
if [[ -f "$WILI_DIR/x_train.txt" && -f "$WILI_DIR/y_train.txt" \
   && -f "$WILI_DIR/x_test.txt" && -f "$WILI_DIR/y_test.txt" ]]; then
    echo "skip  $WILI_DIR (complete)"
else
    ZIP="$WORK/wili-2018.zip"
    fetch "$WILI_ZIP" "$ZIP"
    actual="$(md5_of "$ZIP")"
    [[ "$actual" == "$WILI_MD5" ]] || { echo "error: wili-2018.zip md5 $actual != $WILI_MD5" >&2; exit 1; }
    mkdir -p "$WILI_DIR"
    unzip -oq "$ZIP" -d "$WILI_DIR"
    echo "ok    $WILI_DIR"
fi

# --- Tatoeba ----------------------------------------------------------------
TSV="$DATA_DIR/csv/tatoeba.tsv"
if [[ -f "$TSV" ]]; then
    echo "skip  $TSV (exists)"
else
    TAR="$WORK/sentences.tar.bz2"
    fetch "$TATOEBA_URL" "$TAR"
    mkdir -p "$DATA_DIR/csv"
    tar -xjf "$TAR" -C "$WORK" sentences.csv
    mv "$WORK/sentences.csv" "$TSV"
    echo "ok    $TSV"
fi

echo "done -> $DATA_DIR"
