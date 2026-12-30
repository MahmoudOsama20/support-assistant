# Running the assistant

## What happens when something fails

| Problem | What the user sees | What the service does |
|---|---|---|
| The first LLM is down or its limit is used up, backup set | Policy answers as usual. For one order: status and dates | After 3 failures, or at once when the provider names a waiting time, it stops calling the first LLM (circuit breaker). One call tests it later. |
| The same, without a backup | Policy questions: the best passage of the documents. For one order: status and dates | The same, and nobody waits for a dead provider. |
| The database question needs SQL and there is no LLM | A clear error with "try again" | The backup never writes SQL: a small model writes SQL that runs and finds the wrong rows, and no check sees that. |
| One caller asks too often | Status 429 and how long to wait | 20 questions a minute for each account or guest address, 60 for all. |
| Too many at the same time | "Many people are asking right now" | At most 30 requests at work. |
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

`logs/traces.jsonl` has one line for each request. At 50 MB it becomes `traces.jsonl.1` and a new file starts.

## One process

The conversations, the limits and the breaker are in the memory of one process, and the models are in the same process. The plan had a model
server and Redis as separate parts. They are left out: on one PC they add memory and a network step, and they make nothing faster. They are the
first thing to add when a second machine is needed: `agent.memory.SessionStore` and `service.limits.RateLimit` are the two classes to move.

## Load test

`python -m eval.load_test` starts the service with a stand-in for the LLM and measures 1, 5 and 20 users. Results:
`docs/report/phase6_production.md`.
