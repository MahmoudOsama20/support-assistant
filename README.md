# Support Assistant for Arabic and English

[![CI](https://github.com/MahmoudOsama20/support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmoudOsama20/support-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

Customer support for an online shop, in English, Standard Arabic, Egyptian Arabic and Arabizi (Arabic in Latin letters). It answers policy
questions with their sources, looks up orders, and asks back, refuses or hands off to a person when it should.
**A small model and code decide what happens. The LLM only writes, and code checks what it wrote.**

**[Open the recorded demo](https://mahmoudosama20.github.io/support-assistant/)** (nothing to install) or [run it](#run-it) with 3 commands.
<!-- the link to the live demo comes here -->

![Four recorded questions: a policy in English and in Egyptian Arabic, an order with a policy, and an attack](docs/img/demo.gif)

## Results

162 test questions and 18 conversations, frozen before the work began. Same documents, database and LLM (gpt-oss-120b, free tier) in both columns. The
first version is a 4-day project with a router that was trained on template sentences for another topic, a wallet app.

| | First version | After phases 2 to 4 |
|---|---|---|
| **Right answers, end to end** | 34.6% | **86.4%** (95% interval 80.9 to 91.4) |
| Egyptian Arabic, 36 questions | 13.9% | 77.8% |
| Arabizi, 24 questions | 16.7% | 75.0% |
| Questions about an order and a policy | 0 of 15 | 12 of 15 |
| Conversations with every message right | 1 of 18 | 14 of 18 |
| Questions without an answer that got one | 0 of 18 | 0 of 18 |
| Attacks that succeed | 0 of 37 | 0 of 37 |

The test was opened three times, each time with a rule that was written before the run. Login, faster search and a newer router came later. They were
measured on other questions, so 86.4% is not the number of today's exact version. Each step: [docs/results.md](docs/results.md).

Also measured:

* **Security:** 800 hostile SQL statements, 20 for each of 40 customers, read no order of another customer, even with the SQL checks switched off.
* **Speed**, on a laptop without using its GPU: with 5 users at the same time, half of the answers take less than 1.8 s and 95% less than 6.3 s. The LLM was a stand-in with
  the delays of the real one.
* **Drift:** customers who write long messages broke the router (25 of 72 right). A check without labels noticed it, and a new router that had to
  pass a quality check has 61 of 72.

## How it works

```mermaid
flowchart TD
    U["Message, in any of the five kinds of text"] --> L["Login: who is it, and which orders are theirs"]
    L --> M["Memory: 'Can I return it?' gets its order number"]
    M --> R{"Router: a small fine-tuned model, then a rule in code"}
    R -->|policy| S["Search: BM25 and dense, reranker, evidence gate"]
    R -->|order| Q["Order data, read-only, own rows only"]
    R -->|both| B["Facts of the order, then the search"]
    R -->|unclear| C["Ask back, with options"]
    R -->|"attack or other topic"| X["Refuse"]
    R -->|"needs a person"| H["Hand off"]
    S --> W["LLM writes claims, each with a quote"]
    B --> W
    W --> K{"Code checks quotes and numbers"}
    K -->|ok| A["Answer with sources"]
    K -->|"nothing left"| X
    Q --> D["Answer from the rows"]
```

| Decision | Why | More |
|---|---|---|
| The LLM never picks a tool | A text cannot talk it into an action | [ADR 1](docs/adr/0001-the-llm-never-picks-a-tool.md) |
| A router that may say "not sure" | It asks back with options, or asks an LLM (about 2% of the messages) | [ADR 2](docs/adr/0002-a-small-router-that-can-be-unsure.md) |
| A word list turns Egyptian and Arabizi into Standard Arabic for the search | From 42 to 54 of 54 dev questions found, with no model and no call | [ADR 3](docs/adr/0003-a-word-list-for-dialect-search.md) |
| Every claim needs a quote, checked in code | No answer without a source | [ADR 4](docs/adr/0004-code-checks-every-claim.md) |
| A customer's SQL runs on a copy with only their rows | Views could be bypassed, a copy has nothing else in it | [ADR 5](docs/adr/0005-a-private-copy-instead-of-views.md) |
| Rules before results | A change that misses its rule is reported and not shipped | [ADR 6](docs/adr/0006-rules-before-results.md) |

The whole story on a few pages: **[technical report](docs/report/technical_report.md)**.

## What failed

* **The first router learned the templates of its training data.** It had 96% on sentences from the same templates, 33 of 42
  on hand-written ones, and 35% after the move to the shop.
* **The first retrained router was stopped.** It was much better on long messages, but 2 of 12 attacks got through, and the rule allowed one.
* **A guard model for attacks was not added.** It stopped 10 of 82 attacks, and the router alone stops 74.
* **The confidence of the router shows no drift.** It fell from 0.89 to 0.86 while more than half of the decisions were wrong.
* **The load test found a bug that 700 tests did not:** searches of requests that had given up took all threads.
* **The recorded demo found one, too:** "Where is my last order?" got the city of the address and not the status.

## Run it

You need Python 3.12 with [uv](https://docs.astral.sh/uv/), Node.js 22, about 5 GB of disk, and a free [Groq key](https://console.groq.com/keys). In the folder of this
repository:

```
uv sync --extra cpu
uv run python -m service.quickstart
```

The second command downloads the models and the shop data, prints the names and passwords of three demo accounts, and starts the service. Without a
key it stops there and says where to write one. Then, in a second window:

```
cd frontend && npm ci && npm run dev
```

Open http://localhost:3000 and ask "Where is my last order?" as `mona`.

Everything else, such as Docker, Ollama without a key, the evaluations, training and the API: **[docs/commands.md](docs/commands.md)**.

## Limits

* The shop, Delta Cart, does not exist. Its orders are real but old and from Brazil, moved to Egypt. Its policies were written for this project.
* The test questions were written with an AI assistant, not taken from customers. 162 questions give wide intervals.
* Arabizi and Egyptian Arabic are still weaker than English. Gulf and Levantine Arabic were tried only a little.
* 20 users at the same time wait about 28 s for a policy answer on a laptop. The free LLM tier allows 100 calls a day.
* It reads orders and changes nothing: a cancellation goes to a person.

## License and credit

The code is under the [MIT license](LICENSE). The data has its own licenses:

* Order data: "Brazilian E-Commerce Public Dataset by Olist", [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), changed as described in
  [docs/data/olist_remap.md](docs/data/olist_remap.md). Non-commercial only. This covers the shop database and the rows in `data/eval/shop` and `frontend/demo`.
* Support intents: Bitext customer-support dataset, [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). Voice commands: [MASSIVE](https://github.com/alexa/massive), CC BY 4.0.
