PY ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)
PORT ?= 8899

.PHONY: help serve graph analyze

.DEFAULT_GOAL := help
help: ## show targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  make %-8s %s\n", $$1, $$2}'

serve: ## serve graph.html + out/ on http://localhost:$(PORT)
	-lsof -ti :$(PORT) | xargs kill 2>/dev/null
	$(PY) -m http.server $(PORT)

graph: ## rebuild out/graph{,.min}.json from words.docslite
	uv run python graph.py

analyze: ## re-run the Jupyter analysis notebook
	uv run python -c "import nbformat, nbclient; \
		nb = nbformat.read('analysis.ipynb', as_version=4); \
		nbclient.NotebookClient(nb, timeout=900, kernel_name='python3', \
		resources={'metadata': {'path': '.'}}).execute(); \
		nbformat.write(nb, 'analysis.ipynb')"
