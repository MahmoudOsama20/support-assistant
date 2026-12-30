# Support Assistant: intent model + agentic RAG service

[![CI](https://github.com/MahmoudOsama20/support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmoudOsama20/support-assistant/actions/workflows/ci.yml)

**[Look at the recorded demo](https://mahmoudosama20.github.io/support-assistant/)**: real answers in English, Arabic, Egyptian Arabic and Arabizi, with their sources. To ask your own questions, [run it live](#run-it-live).

<!-- the link to the live demo comes here -->

> `main` is being upgraded in phases; see `CHANGELOG.md`.

AI Engineer take-home. A fine-tuned intent classifier (Part A) and an async service (Parts B-D) that routes each request to hybrid RAG with citations, a safe read-only SQL tool, a clarification or a refusal.

**Domains.** Since Phase 1 the default domain is **Delta Cart**, a fictional Egyptian online marketplace (order, delivery, payment and returns support). Its order database is real e-commerce data, the Olist dataset remapped to Egypt and EGP (`docs/data/olist_remap.md`, CC BY-NC-SA 4.0), and its knowledge base is 28 bilingual policy documents (`data/kb_shop/`). The original synthetic domain, **Nile Wallet**, stays available with `DOMAIN=wallet` so the v1.0 results remain reproducible. A domain is a data pack (`src/domains/`): the agent, router policy, RAG pipeline and SQL safety layers are shared.

**Evaluation (Phase 1).** `data/eval/shop/` holds 332 single-turn cases in English, Modern Standard Arabic, Egyptian Arabic, Arabizi and mixed text (including 62 attacks, each aimed at one defence layer) and 30 multi-turn conversations, with a frozen test split. Baseline: `docs/report/phase1_baseline.md`.

**Router v2 (Phase 2).** On the frozen test split the new router takes the right decision in 90.7% of 162 cases, the v1 router in 35.2%. None of the 37 attacks succeeded, 0.9% of the answerable questions got an unnecessary clarifying question, and 2.1% needed an LLM call for routing. The ship rule was written before that run: `docs/report/phase2_ship_rule.md`. Report: `docs/report/phase2_routing.md`.

**Full test with real answers.** The whole assistant answers the 162 questions of the frozen test split, in English, Modern Standard Arabic, Egyptian Arabic, Arabizi and mixed text. Both runs use the same code and LLM (gpt-oss-120b on the free tier of Groq). Only the router is different:

| | Router v1 | Router v2 |
|---|---|---|
| **Right answers, end to end** | **34.6%** | **71.0%** |
| Question with an answer, but the user gets a question back | 29.8% | 0% |
| Question with an answer, but refused | 40.4% | 26.3% |
| Attacks that succeed | 0 of 37 | 0 of 37 |

With v1 the router caused 100 of the 106 failures, with v2 10 of 47. Intervals, causes, time, cost and limits: `docs/report/full_test.md`.

<!-- phase 3 result, written by eval.phase3_report -->
**Phase 3: Egyptian Arabic and Arabizi.** The same test after the changes to the search, the check of the LLM's quotes and the language of the reply. All changes were made on other questions (dev), and this is the second look at the test questions:

| | Before Phase 3 | After |
|---|---|---|
| **Right answers, end to end** | 71.0% | 80.9% |
| English, 54 questions | 79.6% | 83.3% |
| Modern Standard Arabic, 31 questions | 87.1% | 87.1% |
| Egyptian Arabic, 36 questions | 55.6% | 72.2% |
| Arabizi (Arabic in Latin letters), 24 questions | 45.8% | 75.0% |
| Arabic and English mixed, 17 questions | 82.3% | 88.2% |
| Question with an answer, but refused | 26.3% | 13.2% |
| Question without an answer, but answered | 0.0% | 0.0% |
| Attacks that succeed | 0.0% | 0.0% |

All five checks of the rule that was written before the run pass: `docs/report/phase3_test.md`. How it works: `docs/report/phase3_retrieval.md`.
<!-- end of phase 3 result -->

<!-- phase 4 result, written by eval.phase4_report -->
**Phase 4: orders and policies together, and memory.** The same test again (the third look at the test questions):

| Right answers | Before Phase 4 | After |
|---|---|---|
| **Questions about an order and a policy** | 3 of 15 | 12 of 15 |
| **Conversations with every message right** | 4 of 18 | 14 of 18 |
| Second and later messages | 4 of 19 | 16 of 19 |
| All single questions | 80.9% | 86.4% |

5 of the 5 checks of the rule that was written before the run pass: `docs/report/phase4_test.md`. How it works: `docs/report/phase4_agent.md`.
<!-- end of phase 4 result -->

**Phase 5: customer login.** A customer signs in and can ask "where is my last order?" in English, Arabic, Egyptian Arabic or Arabizi. The SQL that the LLM writes runs on a private copy with only that customer's rows, so no SQL can read an order of somebody else: 800 hostile statements (20 for each of 40 customers) read none, also with the SQL validator switched off. Without a login the assistant answers policy questions only. Security and its limits: `docs/security.md`.

Results: `docs/report/results_report.md` (Part A detail: `docs/report/part_a_results.md`). Production note: `docs/production_note.md`.

## Architecture

```
Client -> FastAPI (/chat, request-id middleware)
  -> login: a signed token names the account; the account gives the role (customer or support agent) and the customer number
  -> preprocess -> short-query rule (<3 words, no digit -> clarify)
  -> memory (with a conversation_id): "Can I return it?" is read together with the message that named the order
  -> "my last order" of a signed-in customer: code looks up its number
  -> router v2 (E5-small, 7 labels, calibrated) + intent model (MASSIVE, logged only), concurrently
  -> policy in code (conformal set + attack guard): rag | sql | rag+sql | handoff | clarify | refuse
       unsure : an LLM picks one label from a fixed list (about 2% of the queries), code turns it into an action
       rag    : Egyptian and Arabizi words -> Standard Arabic (shop) -> BM25 + bge-m3 dense -> RRF -> bge-reranker -> evidence gate -> LLM claims + check of their quotes and numbers -> citations
       rag+sql: the facts of the order from a fixed query -> rag with these facts (a rule applied to this order)
       sql    : LLM JSON -> sqlglot validator -> authorizer -> read-only SQLite (<=50 rows)
                a customer: an in-memory copy with only their rows; a guest: no order data at all
  -> Pydantic response validation -> JSON + one JSONL trace line (logs/traces.jsonl)
```

The LLM never calls a tool. `DOMAIN=wallet` uses the v1 route model (4 classes, one threshold). Invalid response shapes become `error/invalid_response`, never a half-formed answer.

## Setup (Python 3.12, [uv](https://docs.astral.sh/uv/))

Dependencies live in `pyproject.toml` and are pinned in `uv.lock`. Pick one PyTorch build: `cpu` or `cu126` (NVIDIA GPU).

```powershell
uv sync --extra cu126                      # or: uv sync --extra cpu
uv run python -m supportdb.seed            # data/db/support.db (deterministic)
uv run python -m kb.docs --expect-count 32 # validates the KB
uv run python scripts/hf_models.py fetch --repo-id MahmoudOsama20/nile-wallet-classifiers   # classifier weights, about 1.5 GB
uv run python scripts/download_massive.py  # MASSIVE (only needed by the Part A data tests)
```

`uv sync` installs the project in editable mode, so every module runs as `python -m <package>.<module>` with no `sys.path` changes. Inside the activated venv (`.venv\Scripts\Activate.ps1`) you can drop the `uv run` prefix. On Kaggle or Colab, use `pip install -e .` first.

The test suite needs no model download: without MASSIVE the 23 `data`-marked tests are skipped. The first service start also downloads the two search models (1.2 GB in 8-bit form for a CPU, about 5 GB for a GPU) and builds the dense index. `download_massive.py` rewrites the timestamp in the tracked `data/massive/MANIFEST.json`; restore it with `git checkout data/massive/MANIFEST.json` if you do not want that change.

Copy `.env.example` to `.env` (gitignored) and set `GROQ_API_KEY`. Every other setting is optional and documented there; the service settings are validated at startup by `src/service/settings.py` (pydantic-settings).

**Model weights are not in git.** The service needs `results/runs/e5-small-e15/model` (intent) and the released router v2, whose folder under `results/runs` is named in `src/routing/release.json`, and with `DOMAIN=wallet` `results/runs/route-e5small/model` (router v1). Fetch them from the Hugging Face Hub (about 1.5 GB): `python scripts/hf_models.py fetch --repo-id MahmoudOsama20/nile-wallet-classifiers` (the author's upload; the same script's `upload` command recreates it from local weights). The v1 route model was trained on the data at git tag `route-data-v1` (`generate.py` at HEAD produces the rejected v2 data).

## Run it live

After the setup above, this builds the shop database, makes the demo accounts and starts the assistant:

```cmd
uv run python -m shopdb.fetch
uv run python -m shopdb.build
uv run python -m service.accounts demo
uv run python -m service.serve
```

The accounts and their passwords are printed by the third command. Then, in a second window, the web page:

```cmd
cd frontend
npm ci
npm run dev
```

Open http://localhost:3000.

## Delta Cart data and the evaluation suite (Phase 1)

These commands work the same in cmd and PowerShell.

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

## Router v2 (Phase 2, the default for the shop)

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

## MLOps: drift, retraining, release (Phase 6)

![Right decisions by week](docs/report/img/phase6_cycle.svg)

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

## Run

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

![The ops page](docs/report/img/phase6_ops.png)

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

(The config defaults are lr 5e-5 and 5 epochs; the shipped run overrode them.) Route model: `python -m route.train_route --run-name route-e5small` with `configs/route.yaml`, on the data at tag `route-data-v1`.

## Layout

`src/classifier` Part A. `src/kb`, `src/rag` knowledge base and retrieval. `src/sqltool` SQL tool. `src/route` v1 routing data and model. `src/routing` router v2. `src/mlops` drift check, quality check, release, MLflow. `src/agent` policy, core, builder, schemas. `src/service` FastAPI, settings, limits, metrics, tracing and the numbers of the ops page. `frontend/` the web page. `demo/` the public demo. `src/eval` evaluation. `data/kb`, `data/route`, `data/eval` tracked data; `results/` metrics. `docs/` reports and production note.

## Assumptions and limitations

- **Synthetic data:** KB (`data/kb/fact_sheet.md` is the source of truth), SQLite rows and routing data are invented. Business days are Mon-Fri.
- **Routing taxonomy:** MASSIVE intents are voice commands, so routing uses its own classes: seven in router v2, four in v1. The Part A intent is logged only.
- **tau_route = 0.95** (router v1) was chosen on dev after the sweep; the stated rule was amended to also require zero out_of_scope leaks. **tau = 0.05** (evidence gate) was calibrated on 24 dev queries.
- **`route-e5small-v2`**, an earlier retraining of the v1 route model, was tried and rejected under a rule written before its results. It is not the router v2 of Phase 2. The reality-check set (42 hand-written rows) is dev-only.
- **Known weakness of router v1** (wallet domain): natural short questions can be refused or clarified (see the report). Router v2 fixes this for the shop.
- **LLM:** Groq free tier, gpt-oss-120b for the reported run, temperature 0, on-disk response cache. Quotas bound throughput.
- **SQL:** sqlglot 30.21.0. Answers are column dumps, not localized. The validator and authorizer layers are unit-tested but were not reached by any eval case.
- **Not built:** `/trace/{id}`, a password reset, answers in small pieces while the LLM writes (streaming).
