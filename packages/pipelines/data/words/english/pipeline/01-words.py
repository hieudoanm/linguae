"""Fetch the full word list from the WordsAPI mashape endpoint.

Run directly to dump all words to data/words.json and data/words.txt:

    python3 pipeline/01-words.py
"""

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "libs"))

from log import get_logger

log = get_logger(__name__)

BASE_URL = "https://www.wordsapi.com/mashape/words/"
AUTH_PARAMS = (
    "when=2026-11-13T18:19:44.190Z"
    "&encrypted=8cfdb18ce723929beb9207bee758bfb0aeb4290931f697b8"
)
API_URL = f"{BASE_URL}?{AUTH_PARAMS}&limit=1000000"

PKG_DIR = Path(__file__).parent.parent
OUT_DIR = PKG_DIR / "data"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def fetch_words(url: str = API_URL):
    """GET the words endpoint and return the list of words."""
    return _get_json(url)["results"]["data"]


def fetch_word(word: str):
    """GET details for a single word."""
    import urllib.parse

    url = f"{BASE_URL}{urllib.parse.quote(word, safe='')}?{AUTH_PARAMS}"
    return _get_json(url)


def main() -> None:
    words_json = OUT_DIR / "words.json"
    words_txt = OUT_DIR / "words.txt"
    if words_json.exists() and words_txt.exists():
        log.info("word list already fetched, skipping (%s)", words_json)
        return

    log.info("fetching word list from %s", API_URL.split("?")[0])
    words = fetch_words()
    log.info("fetched %d words", len(words))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    words_json.write_text(json.dumps(words, ensure_ascii=False, indent=2) + "\n")
    words_txt.write_text("\n".join(words) + "\n")
    log.info("wrote %d entries to %s and %s", len(words), words_json, words_txt)


if __name__ == "__main__":
    main()
