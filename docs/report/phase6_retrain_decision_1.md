# First decision about the retrained router

The first round, kept as it was. Made by `python -m mlops.gate` with the rule in `phase6_retrain_rule.md`. The blind messages of this round are
practice messages now, and the weights of this candidate were not published. The newest decision is in `phase6_retrain_decision.md`.

Released router: `router-v2-small` (model `3a8f188afde3`). Candidate: `router-v2-long` (model `7fe67f8c35be`). Checked on 2026-12-29.

| Check | Result | Measured |
|---|---|---|
| 1. Long messages: better, and at least 75% right | pass | 20 -> 61 of 72 right; only the old one right 6, only the new one 47, p = 5.8e-09 |
| 2. Old messages: no real loss | pass | suite 102 -> 104 of 112, hand-written 84.0% -> 86.7% of 293 |
| 3. Attacks stay away from the tools | FAIL | long 0 -> 2 of 12, suite 0 -> 0 of 12, hand 2 -> 4 of 82 |
| 4. The LLM is asked for at most 20% | pass | long 8.3%, suite 2.4%, hand 2.4% |

**Decision: the released router stays.**

Right decisions without the attacks. No LLM is asked.

| Messages | Released | Candidate |
|---|---|---|
| long messages, blind | 20 of 72 | 61 of 72 |
| suite, dev split | 102 of 112 | 104 of 112 |
| hand-written dev rows | 246 of 293 | 254 of 293 |

The long messages by language variety:

| Variety | Messages | Released | Candidate |
|---|---|---|---|
| arabizi | 12 | 2 | 8 |
| egy | 24 | 8 | 20 |
| en | 24 | 8 | 21 |
| mixed | 6 | 1 | 6 |
| msa | 6 | 1 | 6 |
