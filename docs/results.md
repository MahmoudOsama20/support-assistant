# Results, phase by phase

The short version is in the [README](../README.md#results), the whole story in the [technical report](report/technical_report.md). The two blocks with comments around them
are written by `eval.phase3_report` and `eval.phase4_report`.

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

**Phase 6: ready to run.** 8-bit search models take 1.0 s and not 2.8 s for a search on 4 CPU threads, with the same quality on 237 open questions. With 5 users on a laptop, half of the
answers take less than 1.8 s: `docs/report/phase6_production.md`. A check without labels noticed that customers write longer messages, and a new router that had to pass a quality check has
61 of 72 of them right (before: 25): `docs/report/phase6_mlops.md`.

**The first version** (another topic, a wallet app): 53 of 70 right on its own questions. `docs/report/results_report.md`, and `docs/report/part_a_results.md` for the intent model.
