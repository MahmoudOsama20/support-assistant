# Support intents (Bitext, with an Arabic version)

* `python -m intents.bitext` downloads the Bitext customer-support dataset (pinned commit, SHA-256
  checked), fills its `{{placeholders}}` with Egyptian values, drops duplicates and splits it 80/10/10
  by template group into `bitext_en.jsonl` (25,993 utterances, 27 intents, 10 categories).
* `python -m intents.translate` translates a stratified sample (default 120 per intent) into Modern
  Standard Arabic and Egyptian Arabic with the LLM, checks every line in code, and writes
  `bitext_ar.jsonl` plus `bitext_ar_rejects.jsonl`. `--review 100` writes a CSV to check by hand.
* `python -m intents.fix_ar` corrects words the LLM got wrong every time, for example "article" (a product)
  translated as مقال, or أين instead of فين in Egyptian rows. The rules are in `src/intents/fix_ar.py` and every
  change is written to `bitext_ar_fixes.csv`. In the December 2026 run it corrected 532 of 6,480 sentences (8.2%).
  Run it after `intents.translate` and before `--review 100`.
* The intent to action map (rag, sql, handoff) is in `src/intents/actions.py`; Phase 2 trains the
  router against it.

Only `MANIFEST.json` and this file are committed; the data files are rebuilt.

License: Bitext's dataset is CDLA-Sharing 1.0 (https://cdla.dev/sharing-1-0/). The prepared English file
and the Arabic translation are derived data under the same license; credit "Bitext Innovations".
