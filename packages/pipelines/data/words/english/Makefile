.PHONY: words docs dry-run test lint

PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

# 01: Fetch the WordsAPI word list -> data/words.json + data/words.txt
words:
	python3 pipeline/01-words.py

# 02: Fetch every word's payload (cached) and build words.docslite
docs: words
	python3 pipeline/02-docslite.py $(ARGS)

# 02: report cached/missing word counts, no fetching or writing
dry-run: words
	python3 pipeline/02-docslite.py --dry-run $(ARGS)

test:
	uv run pytest -q

lint:
	uv run ruff check pipeline libs tests
	uv run ruff format --check pipeline libs tests
