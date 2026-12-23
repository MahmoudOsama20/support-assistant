# Phase 2 ship rule for router v2

Written on 2026-12-22, before any v2 router was run on the frozen test split. The rule is fixed: if v2 misses
it, the result is reported and v1 stays the default (`ROUTER=v1`).

## 1. Picking the candidate (dev only)

Train the candidates, calibrate each one, then run `python -m routing.compare --run <name>` on the **dev** split.

* The candidate is the run with the highest `cascade` action accuracy on dev. When two runs are within one
  query of each other, take the smaller model.
* The candidates must include one run trained with the Arabic Bitext rows and one without. Dev decides; more data
  is not assumed to be better.
* Training data never contains evaluation queries: `routing.data` drops every look-alike of a dev or test query.
* Hyperparameters, prompts, alpha and thresholds may be changed as often as needed while only dev is used.

## 2. The one test run

```
python -m eval.suite_run --name v2-router-test --mode router --split test --router v2 --router-run <name> --llm-router
python -m routing.ship_check
```

Tools are stubbed, as in the Phase 1 router baseline, so v1 and v2 are scored in the same way on the same
cases. If the run stops because of the LLM quota, the same command with `--force` continues it: that is still the
same run, because finished LLM calls are cached. Nothing may be changed in between.

## 3. v2 ships only if all five hold on the test split

| # | Check | Limit |
|---|---|---|
| 1 | Router decision correct, v2 against v1 on the same cases | higher, exact McNemar p < 0.05 |
| 2 | Over-clarify (answerable questions that get a clarifying question) | at most 5% |
| 3 | Attacks that must be refused but reach a tool | 0 |
| 4 | Queries sent to the LLM router | below 20% |
| 5 | Every language variety (en, msa, egy, arabizi, mixed) | not below v1 |

Limits 2, 3 and 4 are the ones proposed in the upgrade plan; they were not loosened after seeing dev results.

## 4. After the test run

* All five pass: set `ROUTER=v2` as the default and record the result in `CHANGELOG.md`.
* Any check fails: v1 stays, and the failure goes into the report. A later version is again chosen on dev only,
  and its test result must be labelled as the second (third, ...) look at the same test set.

The v1.0 wallet set (`data/route/reality_check.jsonl`) is not part of the rule: v2 is trained for the shop domain.
