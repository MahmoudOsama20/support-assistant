# Running the assistant

## What happens when something fails

| Problem | What the user sees | What the service does |
|---|---|---|
| The first LLM is down or its limit is used up, backup set | Policy answers as usual. For one order: status and dates | After 3 failures, or at once when the provider names a waiting time, it stops calling the first LLM (circuit breaker). One call tests it later. |
| The same, without a backup | Policy questions: the best passage of the documents. For one order: status and dates | The same, and nobody waits for a dead provider. |
| The database question needs SQL and there is no LLM | A clear error with "try again" | The backup never writes SQL: a small model writes SQL that runs and finds the wrong rows, and no check sees that. |
| One caller asks too often | Status 429 and how long to wait | 20 questions a minute for each account or guest address, 60 for all. |
| Too many at the same time | "Many people are asking right now" | At most 20 requests at work. A search takes 1 to 2 seconds and one runs at a time, so with more a policy question would reach its limit of 45 s. |
| Restart | "The assistant is starting" | `/livez` answers at once, `/readyz` when the models are loaded. Docker waits for `/readyz`. |

All limits are in `.env.example`.

## Backup LLM with Ollama

In `.env`, then restart the service:

```
LLM_BACKUP_URL=http://localhost:11434/v1
LLM_BACKUP_MODEL=qwen3:4b
```

In Docker the address is `http://host.docker.internal:11434/v1`. The evaluations never use the backup, so one score never mixes two models.

## Watching it

`GET /metrics` has the numbers for Prometheus. They hold no names, no questions and no order numbers. With Docker:

```
docker compose -f compose.yaml -f compose.monitoring.yaml up -d
```

* Grafana, http://localhost:3001: the dashboard "Support assistant" (`deploy/grafana`).
* Prometheus, http://localhost:9090: four alerts (`deploy/alerts.yml`): service down, more than 5% errors, slow answers, first LLM not used.
* Phoenix, http://localhost:6006: each request with its steps, the model and the tokens. The spans follow the GenAI names of OpenTelemetry
  and hold no text. Without Docker, set `OTEL_EXPORTER_OTLP_ENDPOINT` to any OpenTelemetry server.

The images need about 4 GB of disk, the API image 2.2 GB. None of it is needed to run the assistant: `python -m service.serve` is enough.

A support agent sees the main numbers on the ops page of the web page (`/ops`), without Docker.

`logs/traces.jsonl` has one line for each request. At 50 MB it becomes `traces.jsonl.1` and a new file starts.

## One process

The conversations, the limits and the breaker are in the memory of one process, and the models are in the same process. The plan had a model
server and Redis as separate parts. They are left out: on one PC they add memory and a network step, and they make nothing faster. They are the
first thing to add when a second machine is needed: `agent.memory.SessionStore` and `service.limits.RateLimit` are the two classes to move.

## Have the messages changed?

The router was trained on the messages we had. When customers start to write in another way, its answers get worse and nobody sees an error. So
compare the newest messages with older ones, for example once a week (`uv sync --extra cpu --group mlops` installs the tools, about 0.7 GB):

```
uv run --group mlops python -m mlops.drift reference --last 500     # once, and after each new router
uv run --group mlops python -m mlops.drift check                    # the last 300 messages, page: logs/drift.html
```

It reads `logs/traces.jsonl`: the length and the language of a message and what the router did, no texts. An alert is not an error. It says: read
some of the new messages, and write down what the right decision is. An example from the alert to a new router is in `docs/report/phase6_mlops.md`.

## A new router

`src/routing/release.json` names the router that the assistant uses, with the id of the model, its data and the decision. `GET /readyz`, the metric
`assistant_versions_info` and each line of `logs/traces.jsonl` show the same id, so every answer can be traced back to its training.

```
uv run --group mlops dvc repro                              # the whole cycle of dvc.yaml: drift check, training, quality check, report
uv run python -m mlops.gate --candidate NAME                # only the quality check, for a router that was trained somewhere else
uv run python -m mlops.release promote NAME                 # refuses a router that did not pass the check, or was changed after it
uv run python -m mlops.release rollback                     # back to the router before
uv run --group mlops python -m mlops.track                  # all trainings and the released version in MLflow (mlflow.db)
```

A release works after the next start of the service. Upload the model first (`scripts/hf_models.py upload --run NAME`), then commit `release.json`.

## The recorded demo

`uv run python -m service.record_demo` asks the questions in `src/service/record_demo.py` and writes `frontend/demo/answers.json`. Record again after
a new router or a change of the documents. When the free limit of the LLM is reached, it keeps what it has, and the same command goes on later. To see
the page before a merge: `cd frontend && set "RECORDED_DEMO=1" && npm run build`, the files are in `frontend/out`. GitHub publishes it after each merge
that changes `frontend/` (once before: Settings > Pages > Source: GitHub Actions).

## The live demo on Hugging Face

`uv run python scripts/demo_space.py` makes the Space, or updates it after a change: it uploads the code, the documents, the shop database and the
search index, and waits until the page runs. It needs `HF_TOKEN` (a write token) and `GROQ_API_KEY` in `.env`. The key becomes a secret of the
Space. Upload a new router first (`scripts/hf_models.py upload`), because the Space fetches it from there.

| Limit | Where | What happens then |
|---|---|---|
| 60 calls a day to Groq, for all visitors together | `DEMO_CALLS_PER_DAY`, a variable in the settings of the Space | Qwen3 4B writes the policy answers on the lent GPU; free questions about orders have to wait |
| 2 minutes of GPU a day for a visitor, 5 with a free Hugging Face account | Hugging Face | The assistant shows the passage that fits best |
| 6 questions a minute for one visitor | `demo/app.py` | "Please wait" |

The answers to the examples are kept until the next start, so they work without any call. The Space goes to sleep after some days without
visitors and starts again with the next one, which takes some minutes. Not measured: the quality of the answers of Qwen3 4B.

## Load test

`python -m eval.load_test` starts the service with a stand-in for the LLM and measures 1, 5 and 20 users. Results:
`docs/report/phase6_production.md`.
