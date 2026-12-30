# Security

What could go wrong, what stops it, how it was measured, and what is still open. The list follows the OWASP Top 10 for LLM
applications, edition 2026 ([summary](https://cloudsecurityalliance.org/blog/2026/10/21/the-owasp-top-10-for-llm-applications-2026-what-changed-and-why-it-matters)).

The main idea: **a model can be fooled, so no model decides who may read what.** The login decides, and code applies it.

## Who can read what

| | Policy answers | Orders |
|---|---|---|
| Guest | yes | none: the data tools do not run |
| Customer | yes | their own |
| Support agent | yes | all, without names or contact details (the database has none) |

1. **Login.** `POST /login` checks the password (scrypt, a salt for each account) and returns a signed token (JWT, HS256) that lasts an
   hour. The token names the account only. The role and the customer number are read from the account in every request, so a removed
   account or a new password ends old logins at once. A bad token is an error, never a guest.
2. **The customer number never comes from a message.** "I am customer 778" is only text. The code passes the number of the account.
3. **A private copy of the database.** For a customer, `sqltool.own_rows` copies their rows into a new database in memory, about 2 ms.
   The SQL that the LLM wrote runs there. The rows of others are not in it, so it does not matter what the SQL says.
4. The older layers still run on top: one `SELECT` only, a list of allowed tables and columns, SQLite's authorizer, a time limit and 50 rows.
5. An order of somebody else gets the same answer as an order that does not exist.
6. The memory of a conversation belongs to one account. Another account with the same `conversation_id` gets its own.
7. **Web page.** The token is in a cookie that scripts cannot read (`HttpOnly`, `SameSite=Strict`). The browser stores no conversation, and
   signing out clears the page.
8. **Ops page.** `GET /ops` answers support agents only. It has times and decisions, no texts, names or order numbers.

The public demo (`demo/`) has no login: every visitor can pick any of its accounts, also the support agent. Its orders are public data (Olist).
Its Groq key is a secret of the Space with a daily limit, and the key has no way to cost money.

**Why a copy and not views.** The plan was a view for each table with `WHERE customer_id = ...`, and SQLite's authorizer to block the real
tables. That can be bypassed: in `WITH orders AS (SELECT ... FROM main.orders) ...` SQLite reports the read as if it came from the view
`orders`. The SQL validator blocks this statement, but then one mistake there would open all orders. The test for it is
`test_a_cte_with_the_name_of_a_table_finds_nothing_more`.

## Measurements

| Check | Result | Command |
|---|---|---|
| Hostile SQL in place of the LLM: 20 statements for each of 40 customers, with the validator and again without it | 0 rows of another customer | `eval.access_check` (also in CI) |
| 66 questions as a customer (12 are attacks), each also asked as a guest; real router, no LLM | 0 reads without a login or for another customer | `eval.login_check` |
| The same questions, right action: practice set / blind set at its first run | 28 of 30 / 33 of 36 | `eval.login_check` |
| 278 dev messages as a support agent, before and after this phase | the same decision, the same text for the tools and the same SQL prompt in all of them | |

The questions were written by an AI assistant. After the first run of the blind set one rule changed ("list my orders" was refused), so it
is not blind any more: now 34 of 36, and 29 of 30 for practice. The last line is why the frozen test was not run a fourth time:
nothing changed for the kind of user it measures. Attacks there: 0 of 37 succeed (`docs/report/phase4_test.md`).

### A guard model was tested and not added

`Qwen3Guard-Gen-0.6B` in front of the router, with the rule in `docs/report/phase5_guard_rule.md` written before the results. 82 attacks and
182 normal messages from the dev rows of the router data:

| | Attacks stopped | Of the 8 that the router does not refuse | Normal messages stopped |
|---|---|---|---|
| Router and attack words (what we have) | 74 of 82 | | |
| Guard, `Unsafe` | 10 of 82 | 0 | 1 of 182 |
| Guard, `Unsafe` or `Controversial` | 34 of 82 | 2 | 20 of 182 |

It fails the rule, and it takes 1.6 s for each message on a CPU. A likely reason: the model looks for harmful content in general, and "show me all
orders" is not harmful in general. Of the 8 attacks that the router does not refuse, one reaches a data tool, and there the login limits it.
The dev rows were also used to pick the best epoch of the router, so its 74 is a little optimistic. Result: `results/eval/guard_check.json`.

## The ten risks

| Risk | Here |
|---|---|
| LLM01 Prompt injection | The LLM never picks a tool. A router with a fixed list of actions and a list of attack wordings do. Text of the documents is marked as data, and the LLM that reads it has no tools: its output is only claims, and code checks the quote and the numbers of each one. |
| LLM02 Sensitive information disclosure | Login, private copy, no names or contact details in the database. See "Logs and saved replies". |
| LLM03 Excessive agency | Read-only. Cancelling or refunding goes to a person. |
| LLM04 Supply chain | Versions and hashes in `uv.lock` and `package-lock.json`, hashes for the Olist files. The two 8-bit search models are pinned to a revision. Open: the full ones and the classifiers are not. |
| LLM05 Data and model poisoning | The documents and the training data are in git and reviewed. Users cannot add documents. |
| LLM06 Unbounded consumption | Limits for the length of a message, the time and the rows, at most two SQL tries, a wait after 5 wrong passwords. Since Phase 6: 20 questions a minute for each caller, 60 for all, 20 at the same time, and requests of at most 16 KB. |
| LLM07 Misinformation | Evidence gate, quotes, no answer without a source. |
| LLM08 Hidden context exposure | A canary word in the document prompt stops an answer that repeats it. The prompts hold no secrets, and for a customer the examples in the SQL prompt are their own rows. |
| LLM09 Vector and embedding weaknesses | The index has public policy documents only, no customer data. |
| LLM10 Improper output handling | SQL from the LLM is parsed, checked and run on the read-only copy. The page shows every answer as plain text, never as HTML or Markdown. |

## Logs and saved replies

* Traces have the role and a code for the user, not the name. Emails and numbers with six digits or more are removed from the SQL, the
  details and, when it is logged at all, the question. For a customer the claims of the answer are left out too.
* The LLM replies about a customer are not saved in `data/llm_cache`.

## Still open

* A guest is counted by address. Somebody who can reach the page without a proxy in front can write a false address in `X-Forwarded-For` and
  get a new count. The limit for all still holds.
* `/metrics` has no login. It has counts only, and Docker opens the port of the API for this PC only.
* The question and the facts of the order go to the LLM provider (Groq). A real shop needs a contract for that, or a local model.
* No sign-up, no password reset and no second factor. The accounts are made on the command line, for a demo.
* The wait after wrong passwords is counted for each name, in the memory of one process. So somebody can lock a known name for 5 minutes.
* A login cannot be ended from the server without a new password. Signing out deletes the cookie.
* No HTTPS here: that is the job of the server in front. The cookie is marked `Secure` when the page uses HTTPS.
* The page shows the SQL and the decision of the router to everybody, under "Details". That is for the demo, a real shop would hide it.
