"""A private copy of the database with the rows of one customer, in memory.

SQL that an LLM writes for a customer runs on this copy, not on the shop database. So it does not matter what that SQL says:
the rows of other customers are not there. (Views with a WHERE clause were tried first. A query can get around them: SQLite
reports a CTE with the name of a view like the view itself, so an authorizer cannot tell the two apart.)

A customer has a few orders, so the copy takes a few milliseconds. The validator and the authorizer still run on top.
"""
from __future__ import annotations

import sqlite3

from sqltool.schema import SqlSchema


def copy_own_rows(source: sqlite3.Connection, schema: SqlSchema, customer: int) -> sqlite3.Connection:
    """A new in-memory database with the allowed columns of the rows that ``schema.own_rows`` selects."""
    if type(customer) is not int:
        raise TypeError("the customer number must be an int")  # it comes from the account, never from a message
    if set(schema.own_rows) != set(schema.allowed):
        raise ValueError(f"schema {schema.name!r} does not say which rows of every table belong to a customer")
    own = sqlite3.connect(":memory:")
    try:
        source.execute("BEGIN")  # all tables from the same moment
        for table, columns in schema.allowed.items():
            types = {name: kind for _, name, kind, *_ in source.execute(f"PRAGMA table_info({table})")}
            own.execute(f"CREATE TABLE {table} ({', '.join(f'{c} {types[c]}' for c in columns)})")
            rows = source.execute(f"SELECT {', '.join(columns)} FROM {table} WHERE {schema.own_rows[table]}", {"customer": customer})
            own.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(columns))})", rows)
        source.execute("COMMIT")
        own.commit()
        own.execute("PRAGMA query_only=ON")
    except BaseException:
        own.close()
        raise
    return own
