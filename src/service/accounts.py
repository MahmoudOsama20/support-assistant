#!/usr/bin/env python3
"""The accounts that can sign in: data/db/accounts.db, apart from the shop database, which stays read-only.

    python -m service.accounts demo                          # three demo accounts with new random passwords
    python -m service.accounts add --name sara --customer 9520
    python -m service.accounts add --name omar --agent
    python -m service.accounts remove --name omar

A password is shown once, when the account is made. The file keeps only a scrypt hash with a salt for each account. Making an
account again changes its password, and then all its old logins stop working.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import re
import secrets
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agent.user import User
from domains import get_domain

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACCOUNTS = ROOT / "data" / "db" / "accounts.db"
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,31}")
SCRYPT = {"n": 2**15, "r": 8, "p": 1, "maxmem": 2**26}  # 32 MB and about 0.1 s for each check
TABLE = """CREATE TABLE IF NOT EXISTS accounts (
    name TEXT PRIMARY KEY, role TEXT NOT NULL, customer INTEGER, salt BLOB NOT NULL, hash BLOB NOT NULL, version TEXT NOT NULL)"""


@dataclass(frozen=True)
class Account:
    user: User
    version: str  # changes with the password; a login token names the version it was made for


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)


class AccountStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def save(self, user: User, password: str) -> None:
        if not NAME.fullmatch(user.name):
            raise ValueError("a name has 2 to 32 small letters, digits, dots, dashes or underscores")
        if len(password) < 10:
            raise ValueError("a password needs at least 10 characters")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        salt = secrets.token_bytes(16)
        with closing(sqlite3.connect(self.path)) as con, con:
            con.execute(TABLE)
            con.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?,?,?,?)",
                        (user.name, user.role, user.customer, salt, hash_password(password, salt), secrets.token_hex(8)))

    def remove(self, name: str) -> bool:
        if not self.path.is_file():
            return False
        with closing(sqlite3.connect(self.path)) as con, con:
            return con.execute("DELETE FROM accounts WHERE name = ?", (name,)).rowcount > 0

    def _row(self, name: str) -> tuple[Account, bytes, bytes] | None:
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)) as con:
            row = con.execute("SELECT name, role, customer, salt, hash, version FROM accounts WHERE name = ?", (name,)).fetchone()
        return None if row is None else (Account(User(row[0], row[1], row[2]), row[5]), row[3], row[4])

    def get(self, name: str) -> Account | None:
        row = self._row(name)
        return row[0] if row else None

    def check(self, name: str, password: str) -> Account | None:
        """The account when the password is right. An unknown name takes as long as a wrong password."""
        account, salt, expected = self._row(name) or (None, b"no such account!", b"")
        right = hmac.compare_digest(hash_password(password, salt), expected)
        return account if right else None


def demo_users(shop_db: Path) -> list[tuple[User, str]]:
    """Two customers with different orders and one support agent, each with a line about them."""
    if not shop_db.is_file():
        raise SystemExit(f"{shop_db} is missing: run python -m shopdb.fetch and python -m shopdb.build first")
    with closing(sqlite3.connect(f"{shop_db.resolve().as_uri()}?mode=ro", uri=True)) as con:
        # the newest order is on its way, and there are older ones
        many = con.execute("SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) BETWEEN 3 AND 5 AND "
                           "(SELECT status FROM orders AS o WHERE o.customer_id = orders.customer_id ORDER BY purchased_at DESC LIMIT 1)"
                           " = 'shipped' ORDER BY MAX(purchased_at) DESC, customer_id LIMIT 1").fetchone()
        one = con.execute("SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) = 1 AND MAX(status) = 'delivered' "
                          "ORDER BY MAX(delivered_at) DESC, customer_id LIMIT 1").fetchone()
    if many is None or one is None:
        raise SystemExit("this shop database has no customers that fit the demo")
    return [(User("mona", "customer", many[0]), f"customer {many[0]}: {many[1]} orders, the newest is on its way"),
            (User("karim", "customer", one[0]), f"customer {one[0]}: one order, just delivered"),
            (User("agent", "agent"), "support agent: sees the orders of all customers")]


def make(store: AccountStore, users: list[tuple[User, str]]) -> None:
    """Accounts with new random passwords, which are printed."""
    print("Write these passwords down. They are not shown again; run the same command to make new ones.")
    for user, about in users:
        password = secrets.token_urlsafe(9)
        store.save(user, password)
        print(f"  name: {user.name:<8} password: {password}   {about}")


def make_demo(file: Path, shop_db: Path) -> None:
    make(AccountStore(file), demo_users(shop_db))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path, default=DEFAULT_ACCOUNTS)
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo")
    demo.add_argument("--db", type=Path, default=get_domain("shop").db_path)
    add = sub.add_parser("add")
    add.add_argument("--name", required=True)
    kind = add.add_mutually_exclusive_group(required=True)
    kind.add_argument("--customer", type=int, metavar="NUMBER")
    kind.add_argument("--agent", action="store_true")
    sub.add_parser("remove").add_argument("--name", required=True)
    args = p.parse_args()

    store = AccountStore(args.file)
    if args.cmd == "remove":
        sys.exit(None if store.remove(args.name) else f"there is no account {args.name!r}")
    if args.cmd == "demo":
        make_demo(args.file, args.db)
    else:
        make(store, [(User(args.name, "agent") if args.agent else User(args.name, "customer", args.customer), "")])


if __name__ == "__main__":
    main()
