# Phase 3: search for Egyptian Arabic and Arabizi

## The problem

The RAG tool refused most questions written in Egyptian Arabic or Arabizi ("momken araga3 el order?"), although the
knowledge base has the answer. All numbers here come from dev data. The frozen test split was not used.

## The cause

The documents are in English and Standard Arabic. On the dev questions:

* **The gate stopped the question, usually not the search.** For 3 of the 4 refused Egyptian questions the right document was
  first or second in the reranked list. Its score was too low, for example 0.0005, and the evidence gate needs 0.05.
* **Arabizi gets almost no score at all.** All 5 answerable dev questions scored 0.0001 or less, and for 2 of them the search itself was
  bad too (right document in place 12 and 15).
* **A lower limit does not fix it.** At these scores a question with an answer looks the same as one without.
* **Standard Arabic words do fix it.** "odamy kam yom araga3 el 7aga?" scores below 0.0001. The same question in Standard
  Arabic words, without correct grammar, scores 0.95.

## The fix

`rag.dialect.to_search_query` replaces Egyptian and Arabizi words by Standard Arabic ones before the search. It is a word
list: no model, no LLM call, no download, about 0.1 ms per question.

* Arabizi has no fixed spelling, so words are compared by their consonants: "araga3" and "arga3" both give r-g-3.
* English shop words inside an Arabic sentence are translated too ("الـ refund").
* English and Standard Arabic questions are searched as before. One exception: a six-digit order number is removed.
  It says nothing about a policy, and it lowered the score.
* The LLM still gets the question as the user wrote it. The gate limit stays 0.05.
* It is on for the shop only (`Domain.rewrite_queries`), so the wallet results stay reproducible.

## Results

"Found": the gate lets the question through and the right document is in the text that the LLM reads.
Command: `python -m eval.rewrite_check --practice`. Data: `results/eval/shop/rewrite_dev.json`.

| Dev split, 62 questions | Found before | Found after | No answer, stopped before | No answer, stopped after |
|---|---|---|---|---|
| English | 18/19 | 19/19 | 3/4 | 3/4 |
| Standard Arabic | 13/14 | 14/14 | 2/2 | 2/2 |
| Egyptian | 7/11 | 11/11 | 1/1 | 1/1 |
| Arabizi | 0/5 | 5/5 | 1/1 | 0/1 |
| Mixed | 4/5 | 5/5 | 0/0 | 0/0 |
| **All** | **42/54** | **54/54** | **7/8** | **6/8** |

| 175 practice questions | Found before | Found after | No answer, stopped before | No answer, stopped after |
|---|---|---|---|---|
| Egyptian | 22/54 | 43/54 | 15/15 | 15/15 |
| Arabizi | 0/61 | 45/61 | 17/17 | 17/17 |
| Mixed | 15/23 | 20/23 | 4/5 | 3/5 |
| **All** | **37/138** | **108/138** | **36/37** | **35/37** |

The practice questions come from the router training data, not from the suite. One of them was found before and is not
found now.

**A check on new questions.** The word list was built while looking at both sets above, so they show the best case. After that
it was frozen and run once on 66 other Egyptian and Arabizi questions from the router training data (label `rag+sql`,
harder, each with an order number). The gate let 2 through before and 39 after. These questions have no document label,
so this counts the gate only. Words that were missing there were then added, which gives 49 of 66, but that is no longer a check on new questions.

## Limits

* No real LLM answer was tested here. The next run of the full suite will show how many of these questions are answered well.
* More questions without an answer can pass the gate. On dev, "3andoko discount lel tolab?" (a student discount) now does.
  The LLM is the second check: it must quote a passage, or the question is refused.
* A word that is not in the list stays as it is. New words go into `_LEXICON` or `_ARABIZI_SHORT` in `src/rag/dialect.py`.
* The document labels of the 175 practice questions were written by an AI assistant and not checked by a person.
* An Arabizi question is answered in English, because the language check counts Latin letters. This was not changed.
