# 1. The LLM never picks a tool

**Context.** Most assistants of this kind let the LLM call tools. Then every text that the LLM reads, a message or a document, can try to talk
it into an action.

**Decision.** A small classifier names one of seven kinds of message, and code turns that into one action. The LLM gets one job at a time: write claims
with quotes, or write one `SELECT`. It has no tools. In papers this is called the action-selector pattern
([arXiv 2506.08837](https://arxiv.org/abs/2506.08837v3)).

**Consequences.**

* An attack can at most get a wrong answer, not an action. On the frozen test 0 of 37 attacks succeed.
* The decision takes about 20 ms and costs no LLM call.
* A new kind of action needs training data and a new release of the router. An LLM with tools would need only a new description.
* It cannot plan several steps. Questions about an order and a policy have their own fixed path.

Code: `src/routing/policy.py`, `src/agent/core.py`. Numbers: `docs/report/phase4_test.md`.
