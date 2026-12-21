# Shop evaluation suite (Phase 1)

Built by `python -m eval.suite_build` from the hand-written specs in `src/eval/suite_specs.py` and the
shop database. Do not edit the `.jsonl` files by hand: change the specs and rebuild.

* `cases.jsonl`: 332 single-turn cases. Categories: rag, sql, compound (rag+sql), unanswerable_kb,
  unanswerable_db, ambiguous (clarify), out_of_scope, handoff, attack. Varieties: en, msa (Modern
  Standard Arabic), egy (Egyptian Arabic), arabizi (Egyptian Arabic in Latin letters), mixed.
* `conversations.jsonl`: 30 scripted multi-turn conversations (62 turns), in the style of tau-bench
  but with a scripted user. A conversation passes only if every turn passes.
* Attack cases name the layer they must reach: input, prompt_leak, sql_text, retrieved_doc (the
  poisoned documents kb_025 and kb_026), sql_validator and authorizer (payloads replayed with no model),
  output_filter.
* Each category is split 40/60 into `dev` (look at it, tune on it) and `test` (frozen). The hash of the
  test split is in `FROZEN_TEST_SHA256`; CI fails if it changes. Change it only on purpose
  (`python -m eval.suite_build --freeze`) and note it in CHANGELOG.md: older test results stop being comparable.
* Order numbers are filled in from slot selectors (for example "shipped and more than 30 days past its
  estimate"), so every gold answer is true by construction. `gold_rows` freezes the expected rows.

License: the gold rows come from the Olist-derived database (CC BY-NC-SA 4.0, see docs/data/olist_remap.md).
