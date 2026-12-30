# 2. A small router that can be unsure

**Context.** The first router had one limit: below 95% confidence it asked the user to say it again. Clear questions got a useless question back.

**Decision.** Fine-tune multilingual-E5-small (118M parameters) on seven labels, correct its probabilities on dev data, and use split-conformal
prediction. That gives a set of labels that are still possible, not only the best one:

| Labels left | What happens |
|---|---|
| one | the assistant does it |
| two or three | it asks back and offers them as options |
| none, or more | an LLM picks one label from the list |
| an attack is among them | no tool runs |

**Alternatives, on 108 dev questions.** Nearest neighbours without training: 68.5% right. An LLM for every message: 83.3%, and 2 of 12 attacks reached a tool. The
router with the LLM only when it is unsure: 92.6% and none.

**Consequences.**

* On the frozen test 90.7% of the decisions are right, 0.9% of the answerable questions get a question back, and 2.1% need the LLM.
* The router knows only the kind of messages it was trained on. Long messages broke it, so there is a drift check ([phase 6](../report/phase6_mlops.md)).

Code: `src/routing/`. Numbers: `docs/report/phase2_routing.md`.
