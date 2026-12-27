# Phase 3: answers for Egyptian Arabic and Arabizi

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

## Real answers on the dev questions

The run `dev-search` (gpt-oss-120b) asked the 40 policy questions of dev and 8 questions without an answer. 40 of the 48 were
right, and all 8 questions without an answer were refused. The other 8:

| Cause | Questions |
|---|---|
| The LLM answered correctly, but the check of its quote dropped the answer | 5 |
| The router did not send the question to the search | 3 |

So the search was not the problem any more. Two of the three router errors are Arabizi questions: 14 of the 16 Egyptian and
Arabizi questions reach the search. The router was not changed in this phase.

### The check of the quotes

The LLM must give a quote for every claim. Code then checks that the quote is in the document and that the numbers of the claim are
in the quote. This stops invented facts, but it was too strict: the LLM made 38 claims on dev, the check dropped 5, and all 5 were
correct. In the old wallet test (`final-120b`) it dropped 4, and those were correct too.

| Why a correct claim was dropped | Shop, dev | Wallet |
|---|---|---|
| The number stands next to the quote: in the same sentence or in the one before | 2 | 1 |
| The number is from the question and lies in a range of the quote: 18 months, "from 11 to 24" | 1 | 0 |
| One letter or space of the quote is wrong | 1 | 1 |
| Words of the sentence are left out with "..." | 1 | 0 |
| A bullet list was copied as one line | 0 | 2 |

`rag.verify` now accepts these five differences and keeps all 9 claims. It is still strict:

* A claim may add a number from next to its quote, but it may not put it in place of another one. With the quote "Plus: 30,000 EGP
  per day", the claim "150,000 EGP per day" is dropped, even if 150,000 is in the next line.
* A number that only the customer wrote is not enough. The answer must not confirm "my refund of 900 EGP".
* The tests take the sentences of both document sets and change a number, a word or the source. All 1,974 changed claims are dropped.
* A quote that stops in the middle of a number, such as "a maximum of 50" for 500, passed before. Now it is dropped.

### The language of the answer

Arabizi questions got an English answer, one of them in both languages, because the language check counted Latin letters. The Arabic
question "هل فيه installments من غير interest؟" got an English answer too, because the English words are longer. Now
`reply_language` counts words and recognises Arabizi. On the router data it picks Arabic for 96% of 537 Arabizi questions and
English for all 2,131 English ones.

### "Last year"

The documents have today's return rules (14 days) and the rules of 2025 (7 days). For "What was the return window last year?" the search
found only today's rules, because the filter for old rules needs the year in the question. `rag.dates` now adds it: "last year
(2025)". Tried with 6 new questions in English, Standard Arabic, Egyptian, Arabizi and mixed text: the rules of 2025 are now the first
result for all 6, before for none.

## The test run

The rule for the run on the frozen test split was written before it: `phase3_test_rule.md`. The result is in `phase3_test.md`.

## Limits

* More questions without an answer can pass the gate. On dev, "3andoko discount lel tolab?" (a student discount) now does.
  The LLM is the second check: it must quote a passage, or the question is refused. In the dev run it was refused.
* A word that is not in the list stays as it is. New words go into `_LEXICON` or `_ARABIZI_SHORT` in `src/rag/dialect.py`.
* An answer that repeats a number of the question outside a range is still dropped, for example "after 20 days it is too late".
* The check of the quotes does not understand meaning. It cannot see that a correct quote is used for a wrong claim without numbers.
* The document labels of the 175 practice questions were written by an AI assistant and not checked by a person. The 9 dropped claims
  were compared with the documents by the same assistant.
