# 6. Rules before results

**Context.** With enough tries, every change looks good on some test.

**Decision.** Before a run that counts, the repository gets a file with the checks and their limits. Changes are made on dev and practice questions only.
The frozen test has a hash and is opened as rarely as possible. A change that misses its rule is reported and not shipped.

**What it stopped.**

| Change | Result |
|---|---|
| New training data for the first router | rejected, the old one stayed |
| A guard model for attacks | 10 of 82 attacks stopped and 1.6 s for each message: not added |
| The first router for long messages | 61 of 72 right (before: 20), but 2 of 12 attacks got through and one was allowed: not released |

**Consequences.**

* The frozen test was opened three times, and every report says which look it was.
* Later changes were measured on other data, so there is no single number for today's exact version.
* `mlops.release promote` applies the rule in code: it refuses a router without a passed check.

Rules: `docs/report/phase2_ship_rule.md`, `phase3_test_rule.md`, `phase4_test_rule.md`, `phase5_guard_rule.md`, `phase6_onnx_rule.md` and `phase6_retrain_rule.md`.
