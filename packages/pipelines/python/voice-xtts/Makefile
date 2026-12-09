.PHONY: sync doctor prepare reference finetune synth lint test

sync: ## install locked deps (uv fetches Python 3.11)
	uv sync

doctor: sync ## environment + dataset readiness check
	uv run voice-xtts doctor

prepare: sync ## resample dataset -> 22.05kHz mono + coqui metadata.csv
	uv run voice-xtts prepare

reference: sync ## pick a clean reference clip -> datasets/jarvis-xtts/reference.wav
	uv run voice-xtts reference

finetune: sync ## fine-tune XTTS (DRY_RUN=1 prints the command only)
	uv run voice-xtts finetune $(if $(DRY_RUN),--dry-run)

synth: sync ## zero-shot synthesize (TEXT=... OUT=... [REF=...])
	uv run voice-xtts synthesize --text "$(TEXT)" --output "$(OUT)" $(if $(REF),--reference $(REF))

lint:
	uv run ruff check src
	uv run ruff format --check src
