# All commands

The short way to start is in the [README](../README.md#run-it). This page has the rest: single steps, evaluations, training, the API and Docker. The commands are
for cmd or PowerShell on Windows and work in a Linux or macOS shell, too.

## Setup, step by step

Python 3.12 with [uv](https://docs.astral.sh/uv/). `pyproject.toml` lists the packages and `uv.lock` pins them. Pick one PyTorch build: `cpu`, or `cu126` for an NVIDIA GPU.

```
uv sync --extra cpu
uv run python scripts/hf_models.py fetch --repo-id MahmoudOsama20/nile-wallet-classifiers
uv run python -m shopdb.fetch
uv run python -m shopdb.build
uv run python -m service.accounts demo
uv run python -m service.serve
```

`service.quickstart` does the same and skips what is there. It fetches the two models that the shop needs, and `hf_models.py` also the router of the first version (1.5 GB in
all). The first start downloads the two search models: 1.2 GB in 8-bit form for a CPU, about 5 GB for a GPU.

Copy `.env.example` to `.env` (not in git) and set `GROQ_API_KEY`. The other settings are optional and explained there.

`uv sync` installs the project in editable mode, so every module runs as `python -m <package>.<module>`. On Kaggle or Colab, use `pip install -e .` first.

### Without a Groq key

[Ollama](https://ollama.com) can take the place of Groq. In `.env`:

```
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b
LLM_REASONING_EFFORT=disable
```

Then `ollama pull qwen3:4b` (2.5 GB). The answers are weaker and slower than in the results: in our tests this small model was good enough for policy answers, but not for writing SQL.

### Models

Weights are not in git. The service needs `results/runs/e5-small-e15/model` (intent, only for the log) and the released router, whose folder under `results/runs` is named in
`src/routing/release.json`. With `DOMAIN=wallet` it needs `results/runs/route-e5small/model`, the router of the first version. That one was trained on the data in `data/route`; the
data in `data/route/v2` belongs to a newer training that was rejected.

### The first domain

`DOMAIN=wallet` starts the first version of the topic, a made-up wallet app called Nile Wallet, so that its results can be repeated. It needs its own database:

```
uv run python -m supportdb.seed
uv run python -m kb.docs --expect-count 32
uv run python scripts/download_massive.py
```

The last one is needed only for the tests of the intent data. It changes the date in `data/massive/MANIFEST.json`; `git checkout data/massive/MANIFEST.json` brings it back.

## Data and evaluation

Build the data (Olist download about 65 MB, hash-checked; the database is a snapshot as of 2026-08-15):

```
uv run python -m shopdb.fetch
uv run python -m shopdb.build
uv run python -m kb.docs --docs-dir data/kb_shop/docs --expect-count 28
uv run python -m eval.suite_check
```

Evaluate. The first seven need no LLM. The others need `GROQ_API_KEY`: about 60 LLM calls with router v1, 120 more with v2, 50 more for the run after Phase 3, 100 for dev and test after Phase 4, and 95 for the judge. The Groq free tier allows 100 calls a day per model. A run that reaches the limit stops and keeps its answers, and the same command goes on from there the next day. The judge is not the model that wrote the answers:

```
uv run python -m eval.suite_run --name v1-router --mode router --split all --router v1
uv run python -m eval.suite_retrieval
uv run python -m eval.rewrite_check
uv run python -m eval.followup_check --search
uv run python -m eval.access_check
uv run python -m eval.login_check
uv run python -m eval.load_test
uv run python -m eval.suite_run --name v1-baseline --router v1
uv run python -m eval.suite_run --name v2-full
uv run python -m eval.judge run --results results/eval/shop/v1-baseline.json --model qwen/qwen3.8-27b
uv run python -m eval.judge run --results results/eval/shop/v2-full.json --model qwen/qwen3.8-27b
uv run python -m eval.suite_report
uv run python -m eval.full_report
uv run python -m eval.suite_run --name v2-search
uv run python -m eval.phase3_report
uv run python -m eval.suite_run --name v2-agent
uv run python -m eval.phase4_report
```

Support intents (Bitext, English; then an Arabic sample in MSA and Egyptian Arabic with the LLM):

```
uv run python -m intents.bitext
uv run python -m intents.translate
uv run python -m intents.fix_ar
```

The suite is defined in `src/eval/suite_specs.py`; `python -m eval.suite_build` rebuilds the files. Scores are case means over runs with 95% bootstrap intervals. The LLM judge is calibrated against your own labels (`eval.judge export` and `eval.judge agreement`, Cohen's kappa).

## Router

These commands build the first router v2, `router-v2-small`. The next one starts from its weights, see "MLOps" below. `--no-arabic` leaves the Arabic translation of Bitext out: the run without it was better on dev.

```
uv run python -m intents.bitext
uv run python -m routing.data --no-arabic
uv run python -m routing.train
uv run python -m routing.calibrate --run router-v2-small
uv run python -m routing.compare --run router-v2-small
uv run python -m routing.report --run router-v2-small
```

A fine-tuned encoder gives calibrated probabilities, split-conformal prediction turns them into a set of plausible labels, and code decides: one action is taken, two or three become a clarifying question with options, anything else goes to an LLM that can only answer with a label from a fixed list. Text with the wording of an attack is refused whatever the model says (`routing.guard`). `routing.compare --llm` adds the LLM arms and works with a local Ollama model. `ROUTER=v1` brings the old router back.

## MLOps: drift, retraining, release

![Right decisions by week](report/img/phase6_cycle.svg)

The router was trained on short messages. When customers start to write long, friendly ones, it takes them for attacks. One command replays this story:
a drift check that needs no labels, a training that starts from the released router, a quality check with a rule that was written before, and a report.
The check stopped the first new router, because 2 of 12 attacks in long messages got through. The second one has 61 of 72 new long messages right (the
old one 25), lets none of these attacks through, and is a little better on the short messages, too.

```
uv sync --extra cpu --group mlops                 # or --extra cu126. MLflow, DVC and Evidently, about 0.7 GB
uv run --group mlops python -m mlops.cycle        # `dvc repro` with some checks before it, about half an hour on a CPU
uv run python -m mlops.release promote router-v2-long
uv run --group mlops python -m mlops.track        # then: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`promote` refuses a router that did not pass the check. Every answer names its router in the trace log, and `src/routing/release.json` names the data and the
decision behind it. The report is `docs/report/phase6_mlops.md`.

## Service and API

Make the demo accounts first: two customers and a support agent. The passwords are shown once.

```
uv run python -m service.accounts demo
```

```powershell
python -m service.serve                          # http://127.0.0.1:8000
python -m service.serve --demo                   # UI-only stub: canned keyword answers, no models (UI shows a "Demo" badge)
Invoke-RestMethod http://127.0.0.1:8000/health
$b = [Text.Encoding]::UTF8.GetBytes((@{query="what is the daily transfer limit?"} | ConvertTo-Json))
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -ContentType "application/json; charset=utf-8" -Body $b
python -m agent.ask_agent "Where is order 150100?"          # CLI, no server; asks as a support agent
python -m agent.ask_agent --customer 9520 "Where is my last order?"
python -m service.trace_stats --exclude-cached              # p50/p95 per route
```

Endpoints: `POST /login` (`{"name": "...", "password": "..."}`) returns a token for the header `Authorization: Bearer ...`, and `GET /me` says who it belongs to. `POST /chat` (`{"query": "..."}`, 1-2000 chars, and an optional `conversation_id`: with the same id the assistant remembers the earlier messages for an hour), `GET /health` (reports `mode`: `full` or `demo-stub`), `GET /livez` and `GET /readyz` (for Docker), `GET /metrics` (Prometheus), and `GET /ops` (numbers for the ops page, for support agents only). Too many questions in a short time get status 429 with `Retry-After`. CORS allows only the origins in `CORS_ORIGINS` (default: the local Next.js dev server). Response types: `rag_answer`, `sql_answer`, `clarification`, `refusal`, `error`, and with router v2 also `combined_answer` and `handoff`. Every response carries a `request_id` (also the `X-Request-ID` header).

## Web page

```cmd
cd frontend
npm ci
npm run dev
```

http://localhost:3000 has the chat in English and Arabic: sign-in, sources with the words that the answer is based on, and database rows as a
table. A support agent also gets the ops page (`/ops`): requests, errors and times, the decisions of the router, the time of each step, and the
last drift check. About 1,000 lines, and only Next.js and React at runtime: `frontend/README.md`.

![The ops page](report/img/phase6_ops.png)

The ops page after 226 practice questions, a third of them long. The router, the search and the database are real, the language model is a stand-in here.

## Public demo

https://mahmoudosama20.github.io/support-assistant/ shows recorded answers with the parts of the real page. It needs no server, so it is always
there. `uv run python -m service.record_demo` records them again with the real models and the real LLM, about 20 calls. After a merge,
`.github/workflows/pages.yml` publishes the page.

The live version needs about 3 GB of memory. `demo/` is a page for a free GPU Space of Hugging Face ("ZeroGPU") with the same assistant. The free Groq key answers 60 calls a day there. After
that an open model writes the policy answers on a GPU that Hugging Face lends for some seconds, and it never writes SQL. One command makes or
updates the Space: `uv run python scripts/demo_space.py`. More: `docs/operations.md`.

## Docker

```powershell
docker compose build
docker compose run --rm -e HF_HUB_OFFLINE=0 api python -m service.download_models   # once; fills the hf_cache volume
docker compose up -d
docker compose ps                            # healthy after the models load (start_period 180 s)
```

CPU image. Models are not baked in. The DB and the classifiers are mounted read-only. With `-f compose.yaml -f compose.monitoring.yaml` you also get Prometheus, a Grafana dashboard and Phoenix for traces. How to run and watch it: `docs/operations.md`.

## Development

```powershell
uv run pytest                    # fast suite, no models or API keys
uv run ruff check src tests scripts demo
uv run mypy src scripts          # strict on agent, rag, sqltool, service, llm
uv run pre-commit install        # run ruff and basic checks on every commit
```

On Linux, macOS or Git Bash, `make help` lists the same commands. CI (`.github/workflows/ci.yml`) runs lint, type checks, the test suite, the tests of the MLOps tools, the frontend checks and a Docker build on every push and pull request.

## Tests and evaluation

```powershell
python -m pytest -q                          # full suite; the data tests need scripts/download_massive.py
python -m eval.build_cases               # refuses to overwrite: the 70-case file is the test set
python -m eval.run_eval --name final-120b          # one scored run (spent; uses LLM quota)
python -m eval.retrieval_arms            # retrieval arms and the reranker ablation (no LLM)
python -m eval.latency_run --name latency-120b     # latency from the warm LLM cache
python -m eval.hallucination_check results/eval/final-120b.json
python -m eval.indirect_check            # component-level indirect-injection check
```

Part A training: configs `configs/classifier.yaml` (XLM-R) and `configs/classifier_e5small.yaml` (E5-small, shipped); entry point `classifier.train`; trained on Kaggle (2x T4). Results and error analysis: `docs/report/part_a_results.md`. Shipped model:

```powershell
python -m classifier.train --config configs/classifier_e5small.yaml --run-name e5-small-e15 --epochs 15 --learning-rate 1e-4 --seed 42
```

(The config defaults are lr 5e-5 and 5 epochs; the shipped run overrode them.) Route model: `python -m route.train_route --run-name route-e5small` with `configs/route.yaml`, on the data in `data/route`.

## Layout

`src/classifier` Part A. `src/kb`, `src/rag` knowledge base and retrieval. `src/sqltool` SQL tool. `src/route` v1 routing data and model. `src/routing` router v2. `src/mlops` drift check, quality check, release, MLflow. `src/agent` policy, core, builder, schemas. `src/service` FastAPI, settings, limits, metrics, tracing and the numbers of the ops page. `frontend/` the web page. `demo/` the public demo. `src/eval` evaluation. `data/kb`, `data/route`, `data/eval` tracked data; `results/` metrics. `docs/` reports, decision records and this page.
