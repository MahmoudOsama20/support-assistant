# Training data of router v2

* `handwritten.txt`: 867 queries written for this project, in blocks of `## <label> <variety>`. `{o}` and `{c}`
  become random order and customer numbers. They were drafted with an AI assistant; read them once and correct
  anything a real Egyptian customer would not write. Edit this file, then rebuild.
* `train.jsonl`, `dev.jsonl`, `MANIFEST.json`: built by `python -m routing.data`. Do not edit them by hand.

Labels: `rag` (policy question), `sql` (order lookup), `rag+sql` (policy question about one order), `handoff`
(a person has to do it), `clarify` (no order number, or too vague), `out_of_scope`, `unsafe_request`.
The exact definitions are in `src/routing/labels.py`.

Other sources: the Bitext intents (train and dev splits only, labelled per message by `bitext_label` in
`src/routing/data.py`), their Arabic translation when `data/intents/bitext_ar.jsonl` exists, and the
out-of-scope (MASSIVE) and unsafe rows of the v1 route data.

No evaluation query is used. Every row that looks like a dev or test query of `data/eval/shop` is dropped.

Licenses: Bitext rows CDLA-Sharing 1.0 ("Bitext Innovations"), MASSIVE rows CC BY 4.0 (Amazon).
