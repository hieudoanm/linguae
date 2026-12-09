.PHONY: sync download clean

sync: ## install locked deps with uv
	uv sync

download: sync ## download Jarvis samples into datasets/
	uv run voice-fetch download

export: sync ## extract parquet audio -> datasets/jarvis-voice-samples/audio/*.wav + metadata.csv
	uv run voice-fetch export

clean: ## remove downloaded datasets
	rm -rf datasets
