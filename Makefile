.DEFAULT_GOAL := help
.PHONY: help install lint fmt test eval gate baseline calibration-set promptfoo phoenix ollama live annotate

JUDGE ?= ollama:qwen2.5:3b
SUT ?= ollama:qwen2.5:1.5b

help: ## List available targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with locked dependencies (all extras)
	uv sync --locked --all-extras

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

test: ## Unit and integration tests (offline, no models)
	uv run pytest -q

eval: ## Model-free baseline eval over the golden set
	uv run docvault-evals lint
	uv run docvault-evals run --target extractive --out .runs/ci

gate: eval ## The CI gate: thresholds + significance vs the committed baseline
	uv run docvault-evals gate --run .runs/ci --baseline baselines/extractive

baseline: ## Refresh the committed baseline (commit it with the change that moved it)
	uv run docvault-evals run --target extractive --name extractive-baseline --out baselines/extractive

calibration-set: ## Rebuild the judge calibration set from the golden set
	uv run docvault-evals calibration-set

promptfoo: ## Run the golden set through Promptfoo
	PROMPTFOO_PYTHON=$(CURDIR)/.venv/bin/python PROMPTFOO_DISABLE_TELEMETRY=1 \
		npx -y promptfoo@0.128.0 eval -c promptfoo/promptfooconfig.yaml --no-cache

phoenix: ## Start Phoenix, run a traced eval, attach scores to the traces
	docker compose up -d phoenix
	timeout 120 bash -c 'until curl -sf http://localhost:6006/healthz; do sleep 2; done'
	uv run docvault-evals run --target extractive --otlp http://localhost:6006/v1/traces --out .runs/phoenix
	uv run docvault-evals phoenix --run .runs/phoenix
	@echo "Open http://localhost:6006"

ollama: ## Start Ollama and pull the default SUT and judge models
	docker compose up -d ollama
	docker compose exec ollama ollama pull $(SUT)
	docker compose exec ollama ollama pull $(JUDGE)

live: ## Real-model eval: SUT answers, judge grades, claim-level faithfulness
	uv run docvault-evals run --target $(SUT) --judge $(JUDGE) --claims --concurrency 2

annotate: ## Label the latest run in the browser (blind to judge verdicts)
	uv run docvault-evals annotate queue --run $(RUN)
	uv run docvault-evals annotate serve --queue $(RUN)/queue.jsonl
