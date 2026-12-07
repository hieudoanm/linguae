"""Fetch every word's WordsAPI payload and build a single words.docslite.

Resumable: each word's API response is cached under cache/<sha1>.json —
re-running skips words already fetched. The .docslite file is rebuilt
from the cache on every run, in word-list order.

    python3 pipeline/02-docslite.py [--limit N] [--offset N] [--workers N]

Output: words.docslite — binary redb format when the `docslite` CLI is on
PATH (or $DOCSLITE_BIN); otherwise the JSON docslite format, which
docslite-core still reads and upgrades on the next write. A sibling
words.jsonl (one doc per line, `_collection` field) is exported when the
CLI is available.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "libs"))

from log import get_logger

log = get_logger(__name__)

PKG_DIR = Path(__file__).parent.parent
DATA_DIR = PKG_DIR / "data"
CACHE_DIR = PKG_DIR / "cache"
DB_PATH = PKG_DIR / "words.docslite"
COLLECTION = "words"

_spec = importlib.util.spec_from_file_location(
    "pipeline_01_words", Path(__file__).parent / "01-words.py"
)
words_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(words_mod)


def cache_path(word: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha1(word.encode()).hexdigest()}.json"


def load_words() -> list[str]:
    words_json = DATA_DIR / "words.json"
    if not words_json.exists():
        words_mod.main()
    return json.loads(words_json.read_text())


def word_to_doc(word: str, payload: dict) -> dict:
    """One docslite document per word: the API payload plus a stable _id."""
    doc = dict(payload)
    doc["_id"] = word
    doc.setdefault("word", word)
    return doc


def fetch_one(word: str):
    """Return the cached or freshly fetched payload for a word."""
    path = cache_path(word)
    if path.exists():
        return word, json.loads(path.read_text())
    try:
        payload = words_mod.fetch_word(word)
    except Exception as exc:  # noqa: BLE001 — record and continue
        log.warning("fetch failed for %r: %s", word, exc)
        return word, None
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    return word, payload


def fetch_all(words: list[str], workers: int) -> dict[str, dict | None]:
    """Fetch missing payloads with a thread pool; returns word -> payload."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict | None] = {}
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for word, payload in pool.map(fetch_one, words, chunksize=16):
            results[word] = payload
            done += 1
            if done % 500 == 0:
                rate = done / max(time.time() - t0, 1e-9)
                log.info("fetched %d/%d (%.1f words/s)", done, len(words), rate)
    return results


def build_db(payloads: dict[str, dict | None], db_path: Path) -> int:
    """Write the docslite file: one document per successfully fetched word."""
    docs = [
        word_to_doc(word, payload)
        for word, payload in payloads.items()
        if payload is not None
    ]
    db_path.write_text(
        json.dumps({COLLECTION: docs}, ensure_ascii=False, indent=2) + "\n"
    )
    finalize_db(db_path)
    return len(docs)


def finalize_db(db_path: Path) -> None:
    """Compact to redb and export <name>.jsonl via the `docslite` CLI."""
    bin_path = os.environ.get("DOCSLITE_BIN") or shutil.which("docslite")
    if not bin_path:
        log.warning("docslite CLI not found; wrote JSON (upgrades on next write)")
        return
    subprocess.run([bin_path, "--db", str(db_path), "compact"], check=True)
    jsonl_path = db_path.with_suffix(".jsonl")
    subprocess.run(
        [bin_path, "--db", str(db_path), "export", str(jsonl_path), "--jsonl"],
        check=True,
    )
    log.info("exported %s", jsonl_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=0, help="max words to fetch (0 = all)"
    )
    parser.add_argument("--offset", type=int, default=0, help="skip first N words")
    parser.add_argument("--workers", type=int, default=8, help="parallel fetches")
    parser.add_argument(
        "--db", type=Path, default=DB_PATH, help="output .docslite path"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report cached/missing counts without fetching or writing",
    )
    args = parser.parse_args()

    words = load_words()[args.offset :]
    if args.limit:
        words = words[: args.limit]

    if args.dry_run:
        cached = sum(1 for w in words if cache_path(w).exists())
        log.info(
            "dry run: %d words — %d cached, %d to fetch",
            len(words),
            cached,
            len(words) - cached,
        )
        return
    log.info(
        "processing %d words (offset=%d, workers=%d)",
        len(words),
        args.offset,
        args.workers,
    )

    payloads = fetch_all(words, args.workers)
    n_docs = build_db(payloads, args.db)
    log.info("wrote %d documents to %s", n_docs, args.db)


if __name__ == "__main__":
    main()
