# 4. Code checks every claim of the LLM

**Context.** An LLM that reads the right document can still write a wrong number.

**Decision.** The LLM returns claims, and each one has a quote. Code keeps a claim only when the quote is in the document and the numbers of the claim are in the quote,
right beside it, or in the facts of the order. When nothing is left, the assistant says that it found no answer. A search score below a limit
stops the question before the LLM is asked at all.

**Consequences.**

* On the frozen test none of the 18 questions without an answer got one, and no combined answer has an invented number.
* The first check was too strict. It dropped 5 of 38 claims on dev, and all 5 were correct. Now it accepts five small differences, for example words
  left out with "...". In the tests it still drops all 1,974 claims with a changed number, word or source.
* Code cannot check a conclusion. A small model once said "yes, you get compensation" for an order that was one day late, with a real quote. So
  when an answer leaves out a number of the rule that it quotes, code shows the rule beside it.

Code: `src/rag/verify.py`. Numbers: `docs/report/phase3_retrieval.md` and `docs/report/phase4_agent.md`.
