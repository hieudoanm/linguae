# words-pipeline

Fetches every word in the [WordsAPI](https://www.wordsapi.com/) word list and
stores each word's full payload as a document in a single `words.docslite`
file — a binary [docslite](https://github.com/hieudoanm/docslite) database
(Mongo-ish embedded store, `Db::open` from `docslite-core`).

uv-managed, stdlib-only Python, modelled on `macron/packages/data`.

## Stages

| Stage                     | What it does                                                                                             |
| ------------------------- | -------------------------------------------------------------------------------------------------------- |
| `pipeline/01-words.py`    | Fetch the full word list (~325k words) → `data/words.json` + `data/words.txt`. Skips when outputs exist. |
| `pipeline/02-docslite.py` | Fetch each word's payload (thread pool, cached per word) → rebuild `words.docslite`.                     |

`02-docslite.py` writes JSON first, then runs `docslite --db words.docslite
compact` to convert it to the binary redb format and `docslite export
words.jsonl --jsonl` for a one-doc-per-line dump (uses `$DOCSLITE_BIN` or
the `docslite` on PATH; without the CLI it stays in the JSON docslite
format, which docslite still reads and upgrades on the next write).

## Usage

```bash
uv sync

make words                              # stage 01: word list -> data/
make docs                               # stage 02: fetch all words -> words.docslite
make docs ARGS="--limit 100"            # smoke run: first 100 words only
make docs ARGS="--offset 50000 --workers 16"
make dry-run                           # cached/missing counts, no fetching
```

Direct invocation also works:

```bash
uv run python pipeline/02-docslite.py --limit 100 --workers 8
```

Flags for `02-docslite.py`: `--limit N` (0 = all), `--offset N`,
`--workers N` (default 8), `--db PATH` (default `words.docslite`).

## Resumability

Every word's API response is cached under `cache/<sha1(word)>.json` —
re-running only fetches words not already cached, and the `.docslite` file
is rebuilt from the cache in word-list order on every run. Stage `01`
skips entirely when `data/words.json` exists.

A full run is ~325k requests — expect hours at the default 8 workers. The
`words-limit` / `words-workers` inputs on the `words` job in
`train-models.yaml` support smoke runs in CI.

## Inspecting the output

```bash
docslite --db words.docslite count words '{}'
docslite --db words.docslite find words '{"word": "hello"}'
```

Each document is the WordsAPI payload with `_id` and `word` set to the
word itself; payload fields stay top-level so queries hit them directly.

## Development

```bash
make test    # uv run pytest -q
make lint    # ruff check + format --check
```

`data/`, `cache/` and `*.docslite` are generated and gitignored.
