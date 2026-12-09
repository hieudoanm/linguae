"""Download datasets from Hugging Face into ``datasets/``.

The default target is ``derekurban2001/jarvis-voice-samples``. Private or gated repos need a
Hugging Face token: put ``HF_TOKEN=...`` in ``.env`` next to ``pyproject.toml``
or export it in the environment.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ID = "derekurban2001/jarvis-voice-samples"
DATASETS_DIR = PROJECT_ROOT / "datasets"


def download(repo_id: str, out_dir: Path, token: str | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / repo_id.split("/")[-1].lower()
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=target,
        token=token or os.environ.get("HF_TOKEN"),
    )
    return target


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="voice-fetch")
    sub = parser.add_subparsers(dest="command")

    dl = sub.add_parser("download", help="download an HF dataset (default)")
    dl.add_argument("--repo", default=REPO_ID, help="HF dataset repo id")
    dl.add_argument("--out", type=Path, default=DATASETS_DIR)
    dl.add_argument("--token", default=None, help="HF token (or HF_TOKEN)")

    ex = sub.add_parser("export", help="extract parquet audio to audio/*.wav + metadata.csv")
    ex.add_argument("--parquet", type=Path, default=None, help="parquet file (default: downloaded Jarvis train split)")
    ex.add_argument("--dir", type=Path, default=None, help="output dir (default: dataset dir)")

    parser.set_defaults(command="download", repo=REPO_ID, out=DATASETS_DIR, token=None)
    args = parser.parse_args()

    if args.command == "export":
        from .export import export_wavs

        parquet = args.parquet or DATASETS_DIR / "jarvis-voice-samples" / "data" / "train-00000-of-00001.parquet"
        out_dir = args.dir or parquet.parent.parent
        if not parquet.exists():
            print(f"error: parquet not found: {parquet} (run `voice-fetch download` first)", file=sys.stderr)
            return 1
        try:
            count, meta = export_wavs(parquet, out_dir)
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"exported {count} wavs -> {out_dir / 'audio'}")
        print(f"metadata -> {meta}")
        return 0

    try:
        target = download(args.repo, args.out, args.token)
    except Exception as exc:  # huggingface_hub raises several error types
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"downloaded {args.repo} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
