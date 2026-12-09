.PHONY: sync download clean

sync: ## install locked deps with uv
	uv sync

download: sync ## download Jarvis samples into datasets/
	uv run voice-fetch

clean: ## remove downloaded datasets
	rm -rf datasets
