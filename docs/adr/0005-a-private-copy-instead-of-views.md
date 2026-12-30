# 5. A private copy of the database instead of views

**Context.** The LLM writes SQL for questions that no fixed query covers. A customer must see only their own orders, whatever the SQL says.

**First plan.** A view for each table with `WHERE customer_id = ...`, and SQLite's authorizer to block the real tables. It can be bypassed: in
`WITH orders AS (SELECT ... FROM main.orders) ...` SQLite reports the read as if it came from the view `orders`.

**Decision.** Code copies the rows of the signed-in customer into a new database in memory and runs the SQL there. The customer number comes from the
account, never from the message.

**Consequences.**

* 800 hostile statements, 20 for each of 40 customers, read no row of another customer. The same is true with the SQL validator switched off. This runs
  in CI.
* The copy takes about 2 ms. It works because a customer has few rows. A big business account would need the rules of a server database instead,
  such as row-level security in PostgreSQL.
* An order of somebody else and an order that does not exist get the same answer.

Code: `src/sqltool/own_rows.py`. Numbers: `docs/security.md`.
