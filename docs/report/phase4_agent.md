# Phase 4: orders and policies together, and memory

## The problem

After Phase 3, 31 of 162 test questions were still wrong. 12 of them are combined questions ("Can I still return order 123?"), and only
3 of 15 were right. Also, only 4 of 18 conversations were right in every message, because every message was read alone.

All numbers below come from dev data and practice conversations, without an LLM. The test split was not used.

## Combined questions: first the order, then the policy

Before, the whole question went to the SQL tool and to the policy search at the same time. The LLM that writes the SQL often refused,
because the policy is not in the database. When both halves came back, nobody had compared them: "delivered on 28 June" and "14 days".

Now (`shopdb.order_facts`, `agent.core`):

1. Code finds the order number and runs one fixed query: status, dates, payment and product categories. No LLM writes SQL here, so this step
   cannot be refused or attacked.
2. Code counts the days ("48 days ago", "8 days late"), because the LLM is told not to calculate.
3. The LLM gets the policy passages and these facts, and says what the rule means for this order.
4. `rag.verify` checks the quotes as before. A claim may now also use a number of the order facts, but it may not put it in place of
   the number of the rule: "you can return it within 48 days" is still dropped.
5. If the answer leaves out a number of the rule that it quotes, code adds the quoted sentence. A small model (Qwen3 4B) said "yes, you get
   compensation" for an order that was one day late. The quote was real, the conclusion was wrong. Code cannot check a conclusion, but
   now the user sees the rule next to it.

If no policy is found, the user gets the order facts and one sentence that says so. For an unknown order there is no policy answer.
A question with no order number, or with two, goes the old way.

It also saves LLM calls: one per combined question instead of two or three.

## Memory

`agent.memory` keeps, for each conversation, the last order number, the message that named it, and the last question. It is plain code.

| The user writes | What the assistant reads |
|---|---|
| "Has order 193311 been delivered?", then "Can I still return it?" | both messages together, as a combined question |
| "Where is my order?", then "195700" | "Where is my order? 195700" |
| "What is your return period?", then "Order 193555" | what the period means for this order |
| "Where is order 187650?", then "And order 187651?" | "Where is order 187651?" |
| "2", after a question back with options | the second option |
| "How long does delivery to Aswan take?" | only this message: it does not point back |

Safety: every message is first routed alone. If it is refused, it is refused, whatever was said before. The joined text goes through the router
and the attack guard again. A refused message is not remembered.

The API takes an optional `conversation_id` in `POST /chat`. The web page sends the id of the chat. The memory lives in the process: at most 1,000
conversations, one hour each, and it is empty after a restart. It is not a login: the user can still ask about any order (Phase 5).

## Results without an LLM

`python -m eval.followup_check --search`, 60 conversations with two messages, written for this phase by an AI assistant
(`data/eval/shop_followups.jsonl`, not checked by a person). "Right" means the right action and the right order number.

| Second message right | Conversations | Without memory | With memory |
|---|---|---|---|
| Practice (used to write the rules) | 36 | 16 | 36 |
| Blind (written before the rules, first run after they were done) | 24 | 8 | 21 |

One of the three blind failures was repaired afterwards, so the command shows 22 now, but that is no longer a blind check. In the blind set the
search found the right document for all 11 questions about an order and a policy.

Dev split, router and memory with stub tools: the right action in every message of 10 of 12 conversations (before: 3). The other two fail in the
first message, which the memory cannot change. Single questions and attacks are as before: 90.7% right, 0 of 25 attacks.

## A first look at real answers

Qwen3 4B, a small local model, answered the 10 combined dev questions while the prompt was written. In the last answer to each question, 8 have
both halves with a document cited, and for 2 it found no policy, although the passages had the rule. One of its conclusions gives a wrong
reason. This only shows that the parts work together. The model of the assistant is gpt-oss-120b, and `phase4_test_rule.md` tests it.

## Real answers on dev

The run `dev-agent` (gpt-oss-120b): 7 of 10 combined questions and 7 of 12 conversations right. In all 3 wrong combined questions, and in 2 of the 5
wrong conversations, the user got the order facts and "I could not find a store policy", although the search finds the right document. The other
3 conversations fail in the first message: the router (2) and "delivered: Yes" without the date (1).

The check of the numbers in `rag.verify` had dropped the answers. It took two steps to find out why, because the first run did not store
dropped claims:

1. A claim with a number of the order had to repeat every number of the rule, and "12 installments" did not count for the rule "11 to 24
   installments" when the 12 came from the order. This repaired one conversation (`dev-agent-2`: 7 of 10 and 8 of 12).
2. The other four claims had an amount that the LLM calculated, such as "268 EGP (10% of the order value)". All four amounts are correct. Now
   code does the calculation again and keeps the claim when the amount is the percentage of the rule, applied to what was paid, and not
   above the maximum of the rule. Any other new number is still dropped.

The prompt was not changed.

## Not in this phase

* A second search when the first one finds nothing (a query rewrite by an LLM). After Phase 3 only 3 test questions fail at that point.
* A shared store for the memory (Redis). One process is enough for the demo. It belongs to Phase 6.
* Questions about "my last order" without a number. They need a login (Phase 5).
* Streaming answers, and a ticket for a hand-off.
