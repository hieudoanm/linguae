# AGENTS.md — packages/pipelines/data/words/english (`words-pipeline`)

Python pipeline that fetches every word in the WordsAPI mashape list and
stores each word's payload as a document in a single `words.docslite`
file (binary redb format via `docslite compact`, falling back to the
JSON docslite format when the CLI is absent; openable by `Db::open` from
`docslite-core`). uv-managed, stdlib-only — modelled on
`macron/packages/data/pipeline`.

## Structure

- `pipeline/01-words.py` — fetch the full word list (~325k words) from
  WordsAPI → `data/words.json` + `data/words.txt`. Skips when outputs
  exist. Defines `fetch_word`/`fetch_words` (browser `User-Agent` header,
  `urllib.parse.quote(word, safe="")`).
- `pipeline/02-docslite.py` — fetch each word's payload with a thread
  pool, cache per-word responses under `cache/<sha1>.json` (resumable),
  then rebuild `words.docslite` from the cache in word-list order.
  `finalize_db` compacts to redb and exports `words.jsonl` via
  `docslite export --jsonl` when the CLI is present.
  Flags: `--limit N`, `--offset N`, `--workers N` (default 8), `--db PATH`.
- `libs/log.py` — shared timestamped/colored logger (same as macron).
- `tests/` — contract tests for cache paths, doc shape and db format.
- `data/`, `cache/`, `*.docslite` — generated, gitignored.

## Commands

```bash
cd packages/pipelines/data/words/english
uv sync
make words            # 01: word list -> data/
make docs ARGS="--limit 100"   # 02: fetch + build words.docslite
make dry-run                   # 02 --dry-run: cached/missing counts only
uv run pytest -q && uv run ruff check pipeline libs tests
```

Also runs as the `words` job in `.github/workflows/train-models.yaml`
(workflow_dispatch input `words-limit`, default all words).

## Conventions

- **Resumable**: stage 01 skips existing outputs; stage 02 caches every
  word payload under `cache/` and rebuilds the db from cache — re-runs
  only fetch missing words.
- Pipeline filenames contain hyphens — not importable; `02-docslite.py`
  loads `01-words.py` via `importlib`, tests do the same.
- WordsAPI needs the browser `User-Agent` header; auth params live in
  `01-words.py` (`AUTH_PARAMS`) — refresh them there if requests start
  failing.
- Doc shape: the raw API payload plus `"_id": <word>` and `"word"` —
  payload fields stay top-level so docslite queries hit them directly.
- WordsAPI returns metadata-only payloads for many words (no `results`) —
  keep the payload as-is; don't drop docs for missing `results`.

## Validation

`uv run pytest -q` green; `uv run ruff check` clean. Spot-check the db
with `docslite --db words.docslite find words '{"word":"hello"}'`.
