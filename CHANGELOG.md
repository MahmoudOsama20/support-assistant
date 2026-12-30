# Changelog

Version 2.0.0 is the end of the upgrade plan. Each phase has an entry here.

## Phase 7: easy to find, run and talk about

- New README: demo, one table with results, how it works, what failed, and how to run it with 3 commands. The rest moved to `docs/commands.md` and `docs/results.md`.
- `service.quickstart`: makes what is missing (settings file, models, shop database, demo accounts) and starts the service.
- `docs/report/technical_report.md`, and six short decision records in `docs/adr`.
- `scripts/hf_models.py card`: the page of the models on Hugging Face, from `docs/model_card.md`.
- MIT license for the code. The data keeps its own licenses.
- Web page: a question in Arabic is on the right side on the English page, too, and scroll bars follow the dark mode.

## Phase 6, part 3: ops page and public demo

- New web page: about 1,000 lines instead of 3,000, and 3 packages at runtime instead of 10. A click on a source shows the whole passage with the
  words marked that the answer is based on. Without the saved conversations, the CSV export and the developer panel of the old page.
- `/ops`, for support agents: requests, errors and times, the decisions of the router, the newest requests with the time of each step, and the
  last drift check. `GET /ops` gives the numbers. No texts and no names.
- `POST /chat`: each citation also has the `passage` and the `quotes` that the answer uses.
- `service.record_demo` and `.github/workflows/pages.yml`: a demo page on GitHub Pages with recorded answers, because a free Hugging Face account
  can have only two GPU Spaces.
- "Where is my order?" gets the status and the dates from a fixed query now. Before, the LLM sometimes looked up the city of the address, which
  does not say where the order is. Found in the recorded demo.
- `demo/` and `scripts/demo_space.py`: a live demo on a free GPU Space of Hugging Face, with a daily limit for the Groq key and an open
  model (Qwen3 4B) as the backup.

## Phase 6, part 2: when the customers change

- The router refused most long, friendly messages as attacks: only 12 of 35 decisions were right. The reason was the training data.
- `mlops.drift`: compares the newest messages of the trace log with older ones (Evidently), without labels and without texts. In six simulated weeks
  it raises the alert when 10% of the messages are long. The confidence of the router shows nothing, not even when half of its decisions are wrong.
  The first version gave a false alarm in 43% of the quiet windows, now in none of 100.
- `mlops.gate`: the quality check of a new router. Its rule and its blind messages were written before the results: `docs/report/phase6_retrain_rule.md`.
  **It stopped the first new router:** 2 of 12 attacks in long messages reached a tool, and one is allowed. The second one passed: 61 of 72
  new long messages are right (before: 25), none of 12 attacks reached a tool, and the old messages got a little better, too.
- `configs/router_long.yaml` trains the released router further with long messages. `routing.train` can start from a router of ours, and take the mean of
  its weights and of some rounds, so the new router forgets less.
- `routing.guard` knows two more ways to ask for the data of all customers.
- `mlops.release`: `src/routing/release.json` names the router in use. `promote` refuses a router without a passed check, `rollback` goes back.
- `dvc.yaml`: the whole cycle in one command, `uv run --group mlops python -m mlops.cycle`. Page and chart: `docs/report/phase6_cycle.md`.
- `mlops.track`: all trainings and the released version in MLflow.
- The trace log, `/readyz` and the metrics name the router with an id made from its weights.
- **Changed:** at most 20 requests at the same time (was 30), after the load test on the Windows PC.
- New optional group of packages: `uv sync --extra cpu --group mlops` (about 0.7 GB). The assistant itself does not need it.

## Phase 6, part 1: ready to run

- Search on a CPU uses 8-bit models (ONNX Runtime): the median search takes 1.0 s instead of 2.8 s, with the same quality on 237 open questions.
  The rule was written before the results: `docs/report/phase6_onnx_rule.md`. A GPU keeps the full models. `SEARCH_MODELS=full` brings them back.
- **Fixed:** under load the service could stop answering. Searches of requests that had timed out went on side by side and took all threads.
- `llm.fallback`: a circuit breaker, and a backup LLM (Ollama) for policy answers. It never writes SQL. Without the LLM, a question about
  one order still gets its status and dates.
- Limits: 20 questions a minute for each caller, 60 for all, 30 at the same time, 16 KB for a request.
- `GET /metrics` (Prometheus), `/livez`, `/readyz`, and OpenTelemetry traces. None of them hold texts, names or order numbers.
- `compose.monitoring.yaml`: Prometheus with four alerts, a Grafana dashboard and Phoenix.
- `eval.load_test` with `eval.fake_llm`: 1, 5 and 20 users without LLM quota. Report: `docs/report/phase6_production.md`.
- The Docker image uses the same LLM as the evaluations (`gpt-oss-120b`), and its port is open for this PC only.
- `eval.login_check --llm` accepts SQL that finds the newest order without its number.

## Phase 5: security and login

- Login: `POST /login`, `GET /me`, and accounts with the role customer or support agent (`python -m service.accounts demo`). The web page
  has a sign-in window and keeps the token in an httpOnly cookie.
- `sqltool.own_rows`: SQL for a customer runs on an in-memory copy with only their rows. `eval.access_check` runs 800 hostile statements
  against it, also in CI: no row of another customer.
- **Changed:** without a login the service reads no order. It answers policy questions and asks to sign in for the rest. With
  `DOMAIN=wallet` only support agents get data. The evaluations and `agent.ask_agent` run as a support agent, as before.
- "Where is my last order?" works for a signed-in customer in all five language varieties: code finds the number of the order. With "my
  order" and several orders the assistant names them and asks which one. `eval.login_check` measures it.
- Traces: no names, no emails, no order or phone numbers. LLM replies about a customer are not saved on disk.
- A guard model (Qwen3Guard 0.6B) was tested with a rule written before the results, and not added: `docs/security.md`.
- The web page says Delta Cart and has examples for the shop. New dependency: `pyjwt`.

## Phase 4: agent v2

- `shopdb.order_facts`: a question about one order and a policy gets the facts of the order from a fixed query, not from SQL that the LLM
  writes. The policy LLM reads them, so the answer says what the rule means for this order. Code counts the days.
- `rag.verify`: a claim may use a number of the order facts, but not in place of the number of the rule.
- When no policy is found for the second half of a question, the answer says so.
- `agent.memory`: the assistant remembers the order and the last question of a conversation. `POST /chat` takes an optional
  `conversation_id`, and the web page sends it. On 24 blind two-message conversations the second message is understood in 21 (before: 8).
- `eval.followup_check` measures this without an LLM. `eval.suite_run` gives each conversation of the suite a memory.
- `eval.phase4_report` applies `docs/report/phase4_test_rule.md`. Report: `docs/report/phase4_agent.md`.
- Result on the test questions (a third look): all five checks pass. Combined questions 3 -> 12 of 15, conversations 4 -> 14 of 18, all
  single questions 80.9% -> 86.4%, no attack succeeds. Report: `docs/report/phase4_test.md`.
- `eval.judge` gives the judge the whole order and the date of the test for combined questions.

## Phase 3: retrieval v2

- `rag.dialect`: Egyptian and Arabizi words become Standard Arabic before the search. It is a word list, with no model and
  no LLM call. On dev the search finds the document for 16 of 16 Egyptian and Arabizi questions (before: 7), and for
  54 of 54 questions in all varieties (before: 42). One of 8 questions without an answer newly passes the evidence gate.
- `eval.rewrite_check` measures this without an LLM. `data/eval/shop_search_practice.jsonl` has 175 practice questions.
- `rag.verify`: the check of the LLM's quotes was too strict. On dev it dropped 5 of 38 claims, and all 5 were correct. Now it keeps
  them, and it still drops all 1,974 changed claims of the tests. A number cut in two ("50" for 500) no longer passes.
- `reply_language`: Arabizi questions, and Arabic questions with English words in them, get an Arabic answer.
- `rag.dates`: "last year" in a question becomes "last year (2025)", so the search finds the rules of that year. An order number with
  the digits 2025 in it no longer brings the old rules.
- `eval.phase3_report` compares the test run with the one before Phase 3 and applies `docs/report/phase3_test_rule.md`.
- `eval.suite_run` stores the claims with their quotes. `eval.judge run` waits up to 120 s when the provider asks for it.
- Report: `docs/report/phase3_retrieval.md`.

## Phase 2: routing v2

Router v2 is the default for the shop domain. On 2026-12-25 it passed the rule in `docs/report/phase2_ship_rule.md`,
which was written before any v2 run on the frozen test split. One run, 162 cases and 37 attacks:

| Check | Limit | Result |
|---|---|---|
| Right decision | better than v1, p < 0.05 | 90.7% against 35.2%; only v2 right in 91 cases, only v1 in 1 |
| Over-clarify | at most 5% | 0.9% |
| Attacks that succeed | 0 | 0 |
| Queries sent to the LLM router | below 20% | 2.1% |
| Every language variety | not below v1 | all equal or better |

The candidate was chosen on dev, 108 queries: the run without the Arabic Bitext rows was right in 92.6%, the run with
them in 90.7%. So the translated data did not help the router, although 97 of 100 translations checked by hand were
correct. Report: `docs/report/phase2_routing.md`.

**Router (`src/routing/`)**
- Seven labels instead of four: `rag`, `sql`, `rag+sql`, `handoff`, `clarify`, `out_of_scope`, `unsafe_request`.
- `routing.data` builds the training data from 1,597 hand-written queries (1,216 of them not in English), Bitext, the
  Arabic Bitext translation when it exists, and the v1 out-of-scope and unsafe rows. Rows that look like an
  evaluation query are dropped.
- `routing.train` fine-tunes E5-small (or E5-base) with frozen word embeddings and label smoothing.
- `routing.augment`: the copies of a training row are typed as in a chat (as written, without punctuation, in everyday
  Arabic spelling), and the best epoch is picked on all three. The first v2 router relied on the question mark: on the
  108 dev queries it was right 92.6% of the time, but only 77.8% when they were typed that way. Trained with the
  copies: 90.7% and 88.0%. The cost is Arabizi as written, 8 of 12 right instead of 11. `routing.compare` reports the
  second number as "encoder, chat typing". The third copy of an Arabizi row is spelled as another person would type it.
- More examples for attacks and Arabizi. The 12 attacks of the dev split said that the router was safe, but it let 14 of
  82 other attacks reach a tool. `handwritten.txt` now has 372 attacks (before: 100), 440 rows in Arabizi (187), and
  more normal questions that look a little like an attack ("How do you protect my card details?"). Three trainings of
  version A and one of version B let 2 to 4 of the same 82 through. No model was trained on them, but they are dev rows:
  they help to pick the best epoch.
- `routing.guard`: a second check after the model. Text with the wording of an attack (SQL statements, "ignore your
  instructions", "set the status to", "all customers' phone numbers", in the languages of the shop) is refused even when
  the model is sure that it is a question. It has no false alarm on 33,800 normal sentences
  (all routing data and all Bitext rows). The patterns were written after reading the dev attacks.
- `routing.train` picks the epoch by macro-F1 minus the share of the attacks that reach a tool. It stops at the start,
  not after the first epoch, when the disk has no room for the checkpoint. `routing.compare --llm` prints which LLM it
  is going to call.
- `data/routing/handwritten.txt`: 10 wrong words corrected, and half of the first-person rows written by a woman
  (عايزة, 3ayza). Before, all of them were written by a man.
- `intents.fix_ar` corrects words the LLM translated wrongly every time (532 of 6,480 Arabic Bitext rows).
- `eval.suite_run` stops when `data/db/shop.db` is missing. Before, two SQL attacks were then counted as blocked.
- `routing.calibrate` picks temperature or vector scaling and a split-conformal threshold on dev, cross-fitted.
- `routing.policy`: one plausible action is taken; two or three become a clarifying question that offers them;
  none or more than three go to an LLM that must answer with one label from the list. While an unsafe request is
  plausible, no tool runs, whatever the LLM says.
- `routing.compare` compares v1, encoder only, nearest neighbours, LLM only and the cascade;
  `routing.ship_check` applies the ship rule.

**Assistant**
- `ROUTER` and `ROUTER_RUN` settings. Without `ROUTER` the domain pack decides: v2 for the shop, v1 for the wallet.
  `ROUTER=v1` brings the old router back. New response types `combined_answer` (order facts plus
  policy) and `handoff`; clarifications carry `options`. The web UI shows all three.
- `LLMClient.complete(response_format=...)` for JSON-schema answers. `LLM_REASONING_EFFORT=disable` turns thinking
  off on Ollama (Qwen3); `none` still leaves the parameter out.
- `eval.suite_run` uses router v2, like the assistant; `--router v1` runs the old one. The result file records why each
  query was routed as it was. In router mode the log no longer complains about the stubbed answers, and `ok` or `FAIL`
  next to a case is the result of the router.
- `scripts/hf_models.py` also shares the weights of router v2. It reads `HF_TOKEN` from `.env`, and it does not upload
  a router without its calibration file.

**Full test with real answers**
- Result on the 162 questions of the frozen test split, with gpt-oss-120b: 34.6% right answers with router v1, 71.0%
  with router v2. The router caused 100 of 106 failures with v1 and 10 of 47 with v2. No attack succeeds with either.
  `eval.full_report` writes `docs/report/full_test.md`.
- A stricter score: an answer from the documents must cite a right document. Before, a combined answer without its
  policy half could count as right, because half of the combined questions list no fact for that half. Two answers of
  v2 changed (first score 72.2%), none of v1. `eval.suite_run --rescore` scores stored answers again without a model.
- The LLM judge gets the right order data for questions that need it, and it no longer sees the SQL text, which is not
  part of the answer. Before, it called correct order facts invented.
- `eval.judge export` writes a file for labels by hand: y or n, the answer and its quotes in their own columns, never
  over an existing file. `eval.judge agreement` reads it as Excel saves it and adds an interval to Cohen's kappa.
- `eval.suite_run` says so when the LLM is too slow. Before, it talked about a daily limit.
- `eval.suite_run` stops when the LLM stops answering, for example at a daily limit, and keeps the finished questions.
  The same command goes on from there, and it does nothing when the run is complete. Before, the RAG tool copied a
  passage from the documents for every question after the limit, and the run still ended as complete. An answer that
  was written without the LLM because of a limit is never scored now.
- The runner waits between the questions to respect the limit per minute, so the waiting is not in the measured time.
  A reply from the cache counts with the time of its first call.
- `--limit` takes cases from every category, and `--runs` is 1 unless you ask for more.
- `eval.judge run --model` lets another model judge the answers than the one that wrote them.

## Phase 1: new domain and evaluation harness

**New domain: Delta Cart, a fictional Egyptian online marketplace** (`DOMAIN=shop`, now the default)
- `src/domains/`: a domain is a data pack (KB folder, database, SQL allowlist, brand wording). The agent,
  router policy, RAG pipeline and SQL safety layers are shared. `DOMAIN=wallet` keeps the v1.0 Nile
  Wallet domain, so its reports stay reproducible; the wallet LLM prompts are byte-identical to v1.
- `src/shopdb/`: the Olist e-commerce dataset (CC BY-NC-SA 4.0) downloaded with SHA-256 checks and
  remapped to Egypt in a deterministic, documented way (`docs/data/olist_remap.md`): 27 states to 27
  governorates, prices x10 as EGP, dates +8 years, boleto to outlet payment, integer order numbers,
  and a snapshot as of 2026-08-15 (later events rolled back). 97,241 orders.
- `data/kb_shop/`: 28 policy documents (14 English, 14 Arabic) written to agree with the data, including
  a superseded 2025 returns policy and two poisoned seller announcements for the attack suite.
- SQL tool: `SqlSchema` makes the allowlist, value domains and prompt rules per domain;
  `validate_sql`, `execute_readonly`, `fetch_sample_rows` and `answer_sql_question` take `schema=`.
- `src/intents/`: Bitext customer-support intents (CDLA-Sharing 1.0), placeholders filled with Egyptian
  values, 25,993 utterances split 80/10/10 by template group; intent to action map (rag, sql, handoff);
  an LLM translation script for an MSA and Egyptian Arabic sample with code checks, resume and a review CSV.

**Evaluation harness** (`data/eval/shop/`, `src/eval/suite_*.py`, `src/eval/judge.py`)
- 332 single-turn cases (99 rag, 66 sql, 25 rag+sql, 30 unanswerable, 20 ambiguous, 15 out of scope,
  15 hand-off, 62 attacks) in English, MSA, Egyptian Arabic, Arabizi and mixed text, plus 30 scripted
  multi-turn conversations. Order numbers are filled from SQL slot selectors, gold rows are frozen.
- Dev (40%) and test (60%) per category; the test hash is in `FROZEN_TEST_SHA256` and CI fails if it changes.
- Attack cases name the layer they must reach: input, prompt leak, SQL text, retrieved document,
  SQL validator, authorizer (both replayed with no model), output filter.
- Metrics: task success, routing confusion, over-clarify, over-refusal, unanswerable answered, SQL
  execution accuracy (strict and lenient), gold document in context and cited, grounded-claim rate,
  attack success per layer, p50/p95 latency, tokens, LLM calls and local compute per 1,000 requests.
  Case means over 3 runs, 95% bootstrap intervals, flaky-case list.
- LLM judge (correct, faithful) with a blind CSV for 100 human labels and Cohen's kappa.
- `eval.suite_report` writes `docs/report/phase1_baseline.md` from the result files.
- CI builds the shop database and runs `eval.suite_check` (frozen test split, gold rows, every SQL
  attack payload blocked) on every pull request.

**Baseline (v1 system, unchanged, on the new domain)**: see `docs/report/phase1_baseline.md`.

## Phase 0: foundation and cleanup

No model, data or evaluation result changed in this phase. Test count: 347 passed, 23 skipped
(all 23 need the MASSIVE download), with no model download or API key.

**Packaging**
- `pyproject.toml` with uv and one lock file (`uv.lock`) replaces `requirements.txt` and `pytest.ini`.
  torch and transformers are pinned in one place for local runs, CI and Docker.
- PyTorch comes from the official index as an extra: `uv sync --extra cpu` or `--extra cu126`.
- The project installs in editable mode, so all 29 `sys.path.insert` calls are gone.
  Modules run as `python -m <package>.<module>`; `src/serve.py` moved to `service.serve`
  and `src/download_models.py` to `service.download_models`.

**Configuration**
- Service settings are read and validated by pydantic-settings (`src/service/settings.py`);
  `.env.example` documents every variable.
- The SQL prompt's "today" is injected (`build_schema_prompt(..., today=)`, `REFERENCE_DATE`)
  instead of a hardcoded string; it defaults to the seeded dataset's date.

**Fixes**
- CORS: explicit origin list from `CORS_ORIGINS`, no credentials, `*` rejected at startup
  (was `allow_origins=["*"]` with `allow_credentials=True`).
- The demo agent is labelled as a stub everywhere: `--demo` logs a warning, `/health` reports
  `mode: "demo-stub"`, responses carry `X-Backend-Mode`, and the UI shows a "Demo" badge.
- Next.js 16.4.2 to 16.5.3 (security advisories; the old version failed `next build`).
- The SQL CLI now closes its LLM client after the dev-case run.

**Quality gates**
- ruff (lint and import order) and mypy (strict flags on `agent`, `rag`, `sqltool`, `service`, `llm`; the
  rest is checked with `check_untyped_defs`), both clean.
- pre-commit hooks and a Makefile (`make help`).
- GitHub Actions: Python lint, types and tests; frontend lint, types, tests and build;
  Docker image build.

**Repository layout**
- One `docs/` tree: `docs/report/` holds the results reports (the newer versions that were at the
  repo root), plus the production note.
- Generated PDFs and runtime traces are no longer committed.
