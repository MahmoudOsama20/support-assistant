# 3. A word list for the search in Egyptian Arabic and Arabizi

**Context.** The documents are in English and Standard Arabic. For "odamy kam yom araga3 el 7aga?" the reranker gave a score below 0.0001, and the evidence gate
needs 0.05. The same question in Standard Arabic words scores 0.95. A lower limit does not help: at these scores a question with an answer looks
like one without.

**Decision.** Before the search, code replaces Egyptian and Arabizi words by Standard Arabic ones. Arabizi has no fixed spelling, so words are compared by
their consonants: "araga3" and "arga3" are both r-g-3. The LLM still reads the question as the customer wrote it.

**Alternative.** Let an LLM translate each question. It handles words that nobody thought of, but every question costs one more call and about 0.6
s, and the free tier has 100 calls a day.

**Consequences.**

* Found on dev: 42 of 54 questions before, 54 after. On practice questions 37 of 138 before, 108 after. The list was built while looking at both.
* On 66 new questions, run once with the list frozen, 39 passed the gate (before: 2).
* It takes 0.1 ms, and a test can cover each word.
* Somebody has to add new words. On the frozen test Arabizi is at 75.0% right answers and English at 90.7%.

Code: `src/rag/dialect.py`. Numbers: `docs/report/phase3_retrieval.md`.
