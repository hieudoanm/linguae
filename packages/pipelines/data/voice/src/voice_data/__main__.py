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
    parser.add_argument("--repo", default=REPO_ID, help="HF dataset repo id")
    parser.add_argument("--out", type=Path, default=DATASETS_DIR)
    parser.add_argument("--token", default=None, help="HF token (or HF_TOKEN)")
    args = parser.parse_args()

    try:
        target = download(args.repo, args.out, args.token)
    except Exception as exc:  # huggingface_hub raises several error types
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"downloaded {args.repo} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
