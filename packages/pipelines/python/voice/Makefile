.PHONY: sync validate train eval export synth diagnose lint test

sync: ## install locked deps
	uv sync --extra dev

validate: sync ## validate the dataset
	uv run voice-tts data validate

train: sync ## train the baseline model (override: make train STEPS=100)
	uv run voice-tts train $(if $(STEPS),--steps $(STEPS))

eval: sync ## evaluate best checkpoint
	uv run voice-tts evaluate --checkpoint checkpoints/best.pt

export: sync ## export checkpoints -> exports/
	uv run voice-tts export --checkpoint checkpoints/best.pt

synth: sync ## synthesize a sample (TEXT=... OUT=...)
	uv run voice-tts synthesize --checkpoint checkpoints/best.pt --text "$(TEXT)" --output "$(OUT)"

diagnose: sync ## environment diagnostics
	uv run voice-tts diagnose

lint: ## ruff check + format
	uv run ruff check src tests
	uv run ruff format --check src tests

test: sync ## pytest
	uv run pytest tests -x -q
