# Phase 6, part 1: ready to run

Measured on 29 December 2026 on a Linux machine with 4 CPU threads (Intel Xeon with VNNI) and no GPU. Another PC has other times.

## Faster search

The rule was written first ([phase6_onnx_rule.md](phase6_onnx_rule.md)). Dev and practice questions only, the frozen test was not used.

| Check | Full models | 8-bit models | Limit | |
|---|---|---|---|---|
| Dev: document found, of 54 | 54 | 53 | at most 1 fewer | ok |
| Practice: document found, of 138 | 108 | 112 | at most 3 fewer | ok |
| Questions without an answer that pass the gate, of 45 | 4 | 4 | not more | ok |
| Median time of a search | 2.8 s | 1.0 s | at most two thirds | ok |

All five differences are questions close to the limit of the evidence gate (0.05), for example 0.062 before and 0.045 now. So the 8-bit models are not
better, only as good. Two things made the difference in time: `int8` weights, and passages of similar length in one batch (for both kinds of models).
The candidate was changed once, from `uint8` to `int8`, after a time test and before any quality number. This is written in the rule.

## Load test

`eval.load_test`, 60 seconds for each row. Each user asks a dev question, waits 2 seconds after the answer, and asks again. The router, the search, the SQL
checks and the database are real. The LLM is a stand-in that waits as long as the real calls of the last test run did (median 0.6 s), because the free tier
allows 100 calls a day. So the errors and the times of the assistant are real, but the provider's own limits are not in these numbers.

| Search models | Users | Answers a minute | Errors | Half are faster than | 95% are faster than | Policy answers, half / 95% |
|---|---|---|---|---|---|---|
| full | 1 | 13 | 0 of 14 | 3.3 s | 4.7 s | 4.2 / 4.8 s |
| full | 5 | 30 | 0 of 36 | 9.5 s | 15.5 s | 11.7 / 16.4 s |
| full | 20 | 36 | 18 of 80 | 0.5 s | 45.0 s | 28.3 / 44.5 s |
| 8-bit | 1 | 17 | 0 of 18 | 1.8 s | 2.8 s | 1.9 / 3.2 s |
| 8-bit | 5 | 78 | 0 of 81 | 1.2 s | 4.4 s | 3.4 / 5.3 s |
| 8-bit | 20 | 93 | 0 of 125 | 5.2 s | 21.1 s | 18.6 / 21.3 s |

In the row with 18 errors the policy questions timed out, so the fast half is refusals and order questions.

The search is the bottleneck: one runs at a time and uses all cores. 5 users are comfortable. With 20 users a policy answer takes about 19 s, which is too slow
for customers, but nothing fails. A GPU or a second machine is the next step, not more threads.

The same test on the Windows PC of the project (8-bit models, no GPU used for the search). There a search takes 1.7 s, and 5.0 s with the full models:

| Search models | Users | Answers a minute | Errors | Half are faster than | 95% are faster than | Policy answers, half / 95% |
|---|---|---|---|---|---|---|
| 8-bit | 1 | 16 | 0 of 16 | 2.2 s | 3.1 s | 2.2 / 3.7 s |
| 8-bit | 5 | 65 | 0 of 71 | 1.8 s | 6.3 s | 4.7 / 6.7 s |
| 8-bit | 20 | 65 | 0 of 104 | 2.4 s | 31.5 s | 28.5 / 32.3 s |

With 20 users a policy answer takes 28 s, and the service gives up after 45 s. So the default for requests at the same time went from 30 to 20.

## A bug that only the load test found

With the full models and 20 users, 20 requests got no answer at all, not even the timeout error. A request that gave up after 45 s left its search running in
a thread, and the next search started beside it. The searches took all threads of the process, and then nothing else could finish. Now the search has one
thread of its own, and a request that gives up leaves the queue. After the fix the same test gives 18 clear timeout errors and no lost request. The test
`test_a_request_that_gives_up_does_not_start_a_second_search_beside_the_first` keeps it so.

## The whole stack once

All four containers were started, with a stand-in for the LLM that refused every 8th call and a second one as the backup, and 5 users at the same time.

* 75 questions: 74 answers and one error, a question that needs SQL while the first LLM was not available. The backup wrote 23 replies. 9 questions about
  one order got the status and the dates without SQL.
* 125 more questions, faster than the limit of 40 a minute that was set for this test: 48 were stopped with status 429.
* Prometheus counted all requests, the four alerts loaded, and Phoenix showed each request with its steps. No span holds a text.

![Dashboard](img/phase6_dashboard.png)

## Not measured

* Whole answers with the 8-bit models on the frozen test. The search was compared on open questions only, and that would be a fourth look at the test.
* The backup with a real Qwen3 4B in this setup. In Phase 2 it worked as a router and failed at SQL, so it does not write SQL.
* Real Groq traffic from many users.
