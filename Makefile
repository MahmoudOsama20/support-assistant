# Shortcuts for Linux, macOS and Git Bash. On plain Windows PowerShell, run the commands shown in README.md.
TORCH ?= cpu   # or cu126 for an NVIDIA GPU

.PHONY: help setup seed shop-data intents translate router-v2 suite suite-check eval-router eval-retrieval eval-full report lint format typecheck test check serve serve-demo eval docker up down

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install dependencies from uv.lock (TORCH=cpu|cu126) and the git hooks
	uv sync --extra $(strip $(TORCH))
	uv run pre-commit install

seed:  ## v1 wallet domain: build the synthetic SQLite database and validate its KB
	uv run python -m supportdb.seed
	uv run python -m kb.docs --expect-count 32

shop-data:  ## Shop domain: download Olist (65 MB), build data/db/shop.db, validate the KB
	uv run python -m shopdb.fetch
	uv run python -m shopdb.build
	uv run python -m kb.docs --docs-dir data/kb_shop/docs --expect-count 28

intents:  ## Bitext support intents -> data/intents/bitext_en.jsonl
	uv run python -m intents.bitext

translate:  ## Arabic (MSA + Egyptian) translation of a Bitext sample with the LLM (needs GROQ_API_KEY)
	uv run python -m intents.translate

router-v2:  ## Rebuild the released router v2: data, training, calibration, comparison on dev
	uv run python -m routing.data --no-arabic
	uv run python -m routing.train
	uv run python -m routing.calibrate --run router-v2-small
	uv run python -m routing.compare --run router-v2-small

suite:  ## Rebuild the eval suite from eval/suite_specs.py (the test split must stay frozen)
	uv run python -m eval.suite_build

suite-check:  ## CI gate: suite files, frozen test hash, gold rows, SQL attack replay (no models)
	uv run python -m eval.suite_check

eval-router:  ## v1 route model on the whole suite, no LLM
	uv run python -m eval.suite_run --name v1-router --mode router --split all --router v1 --force

eval-retrieval:  ## Retrieval arms on the suite, no LLM
	uv run python -m eval.suite_retrieval

eval-full:  ## Real answers on the frozen test split, router v1 and v2 (needs GROQ_API_KEY; repeat it daily until it is done)
	uv run python -m eval.suite_run --name v1-baseline --router v1
	uv run python -m eval.suite_run --name v2-full

report:  ## docs/report/phase1_baseline.md and full_test.md from the result files
	uv run python -m eval.suite_report
	uv run python -m eval.full_report

lint:  ## Ruff lint (includes import sorting)
	uv run ruff check src tests scripts demo

format:  ## Auto-fix lint issues
	uv run ruff check --fix src tests scripts demo

typecheck:  ## mypy (strict on agent, rag, sqltool, service, llm)
	uv run mypy src scripts

test:  ## Fast test suite (no models, no API keys)
	uv run pytest -q

check: lint typecheck test  ## Everything CI runs for Python

serve:  ## Run the API on http://127.0.0.1:8000
	uv run python -m service.serve

serve-demo:  ## Run the API with the STUBBED demo agent (UI work only)
	uv run python -m service.serve --demo

eval:  ## v1 wallet domain: retrieval arms and reranker ablation (no LLM calls)
	uv run python -m eval.retrieval_arms

docker:  ## Build the CPU image
	docker compose build

up:  ## Start the stack
	docker compose up -d

down:  ## Stop the stack
	docker compose down
