# Shortcuts for Linux, macOS and Git Bash. On plain Windows PowerShell, run the commands shown in README.md.
TORCH ?= cpu   # or cu126 for an NVIDIA GPU

.PHONY: help setup seed lint format typecheck test check serve serve-demo eval docker up down

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install dependencies from uv.lock (TORCH=cpu|cu126) and the git hooks
	uv sync --extra $(strip $(TORCH))
	uv run pre-commit install

seed:  ## Build the deterministic SQLite database and validate the KB
	uv run python -m supportdb.seed
	uv run python -m kb.docs --expect-count 32

lint:  ## Ruff lint (includes import sorting)
	uv run ruff check src tests scripts

format:  ## Auto-fix lint issues
	uv run ruff check --fix src tests scripts

typecheck:  ## mypy (strict on agent, rag, sqltool, service, llm)
	uv run mypy src scripts

test:  ## Fast test suite (no models, no API keys)
	uv run pytest -q

check: lint typecheck test  ## Everything CI runs for Python

serve:  ## Run the API on http://127.0.0.1:8000
	uv run python -m service.serve

serve-demo:  ## Run the API with the STUBBED demo agent (UI work only)
	uv run python -m service.serve --demo

eval:  ## Retrieval arms and reranker ablation (no LLM calls)
	uv run python -m eval.retrieval_arms

docker:  ## Build the CPU image
	docker compose build

up:  ## Start the stack
	docker compose up -d

down:  ## Stop the stack
	docker compose down
