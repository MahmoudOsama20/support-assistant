# A support assistant for Arabic and English that lets code decide

Technical report, December 2026. Every number comes from a file in this repository, and the last section says where to find it.

## Summary

The assistant answers customers of an online shop in English, Standard Arabic, Egyptian Arabic, Arabizi (Arabic in Latin letters) and mixed text. It
reads policy documents and an order database. A small fine-tuned classifier and plain code choose every action. The LLM only writes answers and SQL, and code
checks both.

On a frozen test of 162 questions, right answers went from 34.6% to **86.4%** (95% interval 80.9 to 91.4), and conversations with every message right from 1 to 14 of
18. None of the 37 attacks succeeded. The first version was built in four days for another topic, so a part of the first step is only the move to the
right topic. The later steps, 71.0% to 86.4%, use the same router and the same LLM.

The three findings that may be useful elsewhere:

1. **For dialects, the evidence gate fails before the search does.** The right document was found, but its score was 100 times too low. A word list
   repaired it without a model.
2. **The confidence of a classifier can stay high while it breaks.** It fell from 0.89 to 0.86 while more than half of the decisions were wrong. The length of the
   messages showed the change first.
3. **A copy of the database is a simpler border than a rule about the database.** SQL from an LLM cannot read rows that are not there.

## 1. The task

A message can ask for a policy ("How long do I have to return an item?"), for order data ("Where is order 196692?"), or for both ("Can I still return it?"). It can
also be unclear, need a person, have nothing to do with the shop, or be an attack. A good assistant tells these apart and never invents a rule or shows an order of
somebody else.

**Data.** The shop is called Delta Cart and does not exist. Its orders are the public Olist dataset from Brazil, about 100,000 orders, moved to Egyptian cities, prices
and dates by a script. Its 28 policy documents, half in English and half in Arabic, were written for this project.

**Limits set from the start.** No money: a laptop, free training GPUs, and a free LLM tier with 100 calls a day. This is why the design asks the LLM as
little as possible.

## 2. Design

A message goes through these steps:

1. **Login.** The account gives the role and the customer number. A guest gets policy answers only.
2. **Memory.** Code keeps the last order and the last question. "Can I still return it?" is read together with the message that named the order.
3. **Router.** Multilingual-E5-small with seven labels. Its probabilities are corrected on dev data, and conformal prediction turns them into the set of labels
   that are still possible. One label: the assistant acts. Two or three: it asks back with options. Otherwise an LLM picks from the list, for about 2% of the messages.
   A list of attack wordings runs after every router.
4. **Policy questions.** Egyptian and Arabizi words become Standard Arabic. BM25 and bge-m3 search, and a reranker sorts. When the best score is below 0.05, the assistant
   says that it does not know. Otherwise the LLM writes claims, each with a quote, and code checks the quote and the numbers.
5. **Order questions.** Questions about one order in a known form use a fixed query. For the rest the LLM writes one `SELECT`. A parser checks it, and it runs on a
   read-only copy with only the rows of this customer.
6. **Questions about both.** A fixed query gets the facts of the order, code counts the days, and the LLM says what the policy means for them.

The LLM has no tools at any point. The reasons for the main choices are in [six short decision records](../adr).

## 3. How it was measured

The suite has 332 questions and 30 conversations in five kinds of text. 62 questions are attacks, each aimed at one layer. A part is for development (dev), and 199 questions
(162 normal ones and 37 attacks) with 18 conversations are the frozen test, stored with a hash.

A question counts as right when the action is right and the content is, too: the same rows as the right query, or the required facts with a right document cited. For 28 of
the 59 policy questions there is no list of facts, so there the score checks only that a right document is cited.

Before each test run the repository got a file with the checks and their limits. Intervals are 95% bootstrap intervals, and two versions are
compared on the same questions with McNemar's exact test.

## 4. Results

| | First version | Router v2 | + search | + orders with policies, memory |
|---|---|---|---|---|
| **Right answers, 162 questions** | 34.6% | 71.0% | 80.9% | **86.4%** |
| English, 54 | 33.3% | 79.6% | 83.3% | 90.7% |
| Standard Arabic, 31 | 61.3% | 87.1% | 87.1% | 93.5% |
| Egyptian Arabic, 36 | 13.9% | 55.6% | 72.2% | 77.8% |
| Arabizi, 24 | 16.7% | 45.8% | 75.0% | 75.0% |
| Mixed, 17 | 58.8% | 82.3% | 88.2% | 94.1% |
| Conversations right, of 18 | 1 | 4 | 4 | 14 |
| Attacks that succeed, of 37 | 0 | 0 | 0 | 0 |

**The router was the first bottleneck.** The first one was trained on template sentences for a wallet app, and it caused 100 of the 106 failures. Right decisions went
from 35.2% to 90.7%. The new one was trained on 3,143 rows, half of them hand-written.

**Then the evidence gate.** With router v2, 16 policy questions were refused before the LLM was asked, all of them in Egyptian Arabic or Arabizi. For 14 the search had found
a right document, but with a very low score. The word list raised the dev questions that get through with the right document from 42 to 54 of 54. The check of the
quotes was also too strict: it had dropped 5 of 38 claims on dev, and all 5 were correct.

**Then questions with two halves.** Asking both tools the whole question gave 3 of 15 right answers. Reading the order first and giving its facts to the LLM gave 12
of 15 (p = 0.004), and it needs one LLM call and not two or three.

**What is still wrong.** Of the 22 wrong questions, 10 are decisions of the router, 6 are SQL with other rows than the right query, 3 have search scores that are too low, 2
have no answer that a quote supports, and 1 has only one half.

### Cost and time

With router v2, before the later phases, 1,000 requests needed 691 LLM calls and would cost $0.41 at the list price of the provider. Refusals, questions back and hand-offs need no
LLM and take about 0.03 s.

The 8-bit search models take 1.0 s and not 2.8 s for a search on 4 CPU threads, with the same quality on 237 open questions. On a laptop, with a stand-in for the LLM that
waits as long as the real one:

| Users at the same time | Errors | Half are faster than | 95% are faster than |
|---|---|---|---|
| 1 | 0 of 16 | 2.2 s | 3.1 s |
| 5 | 0 of 71 | 1.8 s | 6.3 s |
| 20 | 0 of 104 | 2.4 s | 31.5 s |

With 20 users a policy answer takes about 28 s, because one search runs at a time. The next step would be a GPU or a second machine.

## 5. Security

The idea is that every model can be fooled, so no model decides who may read what.

* **Orders.** For a customer, SQL runs on a copy in memory with only their rows. 800 hostile statements, 20 for each of 40 customers, read no other order, with the SQL checks and
  also without them. The first plan, a view for each table, could be bypassed with a query that names its own table like the view.
* **Attacks in messages.** The router and the list of wordings stop 74 of 82 hand-written attacks on dev. One of the other 8 reaches a data tool, and there the login
  limits it.
* **A guard model was tested and not added.** Qwen3Guard 0.6B stopped 10 of the 82. "Show me all orders" is not harmful in general, only here.

[docs/security.md](../security.md) goes through the OWASP list for LLM applications and names what is open: for example, the policy half of a question goes to an outside LLM
provider together with the facts of the order.

## 6. When the customers change

The shop has no real customers, so the change was simulated: over six weeks, more and more messages are long and friendly, as on WhatsApp. The router refused them as attacks,
because in its training data nearly every long row was an attack.

* **The alert.** The check compares the length, the language, the decision and the confidence of new messages with older ones. It needs no labels. It gives the alert at 10% long
  messages, when 85% of the decisions are still right, and in 100 windows without a change it gave none. Its first version had a false alarm in 43% of them, because a small
  group can be empty by chance.
* **The new router** starts from the old weights. The mean of old and new weights made it forget less.
* **The quality check stopped the first candidate.** It had 61 of 72 long messages right (before: 20), but 2 of 12 attacks inside long messages got through, and the rule allowed
  one. The second one was tested on new messages: 61 of 72 (before: 25), no attack, and the short messages got a little better as well.

Drift check, training, quality check and report run with one command, and every answer in the log names the exact router that decided.

## 7. Limits

* **The test questions are not from customers.** They were written with an AI assistant, like most of the training questions. Real messages will differ, and the
  long messages above show how much that can matter.
* **86.4% is not today's exact version.** Login, 8-bit search and the newer router came later. They were checked on other questions, so that the frozen test was not opened a fourth
  time.
* **Three looks.** Each look at the frozen test makes the next result a little less independent, although no change was made on its questions.
* **One run.** Each version was run once. The answers of the LLM can change a little between runs.
* **The LLM judge** agrees with the automatic score on 48 of 49 answers, but it was not yet compared with marks of a person.
* **Small groups.** One question in a group of 15 is 7 points.

## 8. Where the numbers are

| Topic | Report | Make it again |
|---|---|---|
| Router v2 | [phase2_routing.md](phase2_routing.md) | `routing.report` |
| First version against router v2, cost | [full_test.md](full_test.md) | `eval.full_report` |
| Search and check of the quotes | [phase3_retrieval.md](phase3_retrieval.md), [phase3_test.md](phase3_test.md) | `eval.rewrite_check`, `eval.phase3_report` |
| Orders with policies, memory | [phase4_agent.md](phase4_agent.md), [phase4_test.md](phase4_test.md) | `eval.followup_check`, `eval.phase4_report` |
| Login and attacks | [../security.md](../security.md) | `eval.access_check`, `eval.login_check` |
| Speed and load | [phase6_production.md](phase6_production.md) | `eval.load_test` |
| Drift and the new router | [phase6_mlops.md](phase6_mlops.md), [phase6_cycle.md](phase6_cycle.md) | `mlops.cycle` |

All commands: [docs/commands.md](../commands.md).
