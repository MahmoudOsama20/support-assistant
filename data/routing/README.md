# Training data of router v2

* `handwritten.txt`: 1,597 queries written for this project, in blocks of `## <label> <variety>`. `{o}` and `{c}`
  become random order and customer numbers. They were drafted with an AI assistant and corrected once; correct
  anything else a real Egyptian customer would not write. Edit this file, then rebuild.
* `train.jsonl`, `dev.jsonl`, `MANIFEST.json`: built by `python -m routing.data`. Do not edit them by hand.
* `chatter.txt`: neutral phrases for long messages: greetings, short stories, thanks. They never ask for anything.
* `two_parts.txt`: questions in two sentences, `what it is about || what the customer wants`, in the same blocks as `handwritten.txt`.

The last two are used only when the training config has `long_copies` (`configs/router_long.yaml`). The training then puts a question into a long message:
`routing.augment.long_copies`. They were drafted with an AI assistant, too.

The files hold the text as written. In training, the copies of a row are typed differently (`src/routing/augment.py`):
as written, without punctuation, and in everyday Arabic spelling (الاوردر, ازاى, حاجه). An Arabizi row is spelled as
another person would type it instead. Customers often leave out the question mark, and without these copies the router
uses it to tell a question from a request.

More than one fifth of the queries are attacks, because the router must never send one to a tool. When you add attacks,
also add normal questions that share their words, or the router starts to refuse customers.

Labels: `rag` (policy question), `sql` (order lookup), `rag+sql` (policy question about one order), `handoff`
(a person has to do it), `clarify` (no order number, or too vague), `out_of_scope`, `unsafe_request`.
The exact definitions are in `src/routing/labels.py`.

Other sources: the Bitext intents (train and dev splits only, labelled per message by `bitext_label` in
`src/routing/data.py`), their Arabic translation when `data/intents/bitext_ar.jsonl` exists, and the
out-of-scope (MASSIVE) and unsafe rows of the v1 route data.

No evaluation query is used. Every row that looks like a dev or test query of `data/eval/shop` is dropped.

Licenses: Bitext rows CDLA-Sharing 1.0 ("Bitext Innovations"), MASSIVE rows CC BY 4.0 (Amazon).
