"""Accounts, tokens, the login endpoint and what the traces keep."""
import asyncio
import json
import sqlite3
import time

import jwt
import pytest
from fastapi.testclient import TestClient
from test_service import FakeAgent, make_result

from agent.user import User
from service.accounts import AccountStore, demo_users
from service.app import create_app
from service.auth import ALGORITHM, ISSUER, Auth, FailedLogins, LoginRefused, NotSignedIn
from service.settings import Settings
from service.trace_log import build_record, redact

SECRET = "a-secret-for-the-tests-that-has-more-than-sixty-four-characters-in-it"
MONA, AGENT = User("mona", "customer", 7), User("agent", "agent")


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    path = tmp_path_factory.mktemp("accounts") / "accounts.db"
    store = AccountStore(path)
    store.save(MONA, "mona-password")
    store.save(AGENT, "agent-password")
    return path


@pytest.fixture
def store(saved, tmp_path):
    copy = tmp_path / "accounts.db"
    copy.write_bytes(saved.read_bytes())
    return AccountStore(copy)


class Agent(FakeAgent):
    def __init__(self) -> None:
        super().__init__(make_result())
        self.seen = []

    async def handle(self, raw_query, session=None, user=None):
        self.seen.append((user, session))
        return self.result


@pytest.fixture
def web(store, tmp_path):
    agent = Agent()
    settings = Settings(_env_file=None, accounts_path=store.path, auth_secret=SECRET, trace_path=tmp_path / "t.jsonl")
    with TestClient(create_app(agent=agent, settings=settings)) as client:
        yield client, agent, tmp_path / "t.jsonl"


def sign_in(client, name="mona", password="mona-password") -> dict[str, str]:
    return {"Authorization": "Bearer " + client.post("/login", json={"name": name, "password": password}).json()["token"]}


# ------------------------------------------------------------------ accounts

def test_the_file_has_no_passwords(store) -> None:
    assert b"mona-password" not in store.path.read_bytes()
    with sqlite3.connect(store.path) as con:
        salts = [r[0] for r in con.execute("SELECT salt FROM accounts")]
    assert len(set(salts)) == 2


def test_check_and_remove(store) -> None:
    assert store.check("mona", "mona-password").user == MONA
    assert store.check("mona", "agent-password") is None and store.check("nobody", "mona-password") is None
    assert store.remove("mona") and not store.remove("mona") and store.check("mona", "mona-password") is None
    assert AccountStore(store.path.parent / "missing.db").check("mona", "mona-password") is None


def test_save_rejects_weak_passwords_and_odd_names(store) -> None:
    for name, password in (("mona", "short"), ("Mona Adel", "long-enough-password"), ("", "long-enough-password")):
        with pytest.raises(ValueError):
            store.save(User(name, "agent"), password)


def test_demo_users(tmp_path) -> None:
    db = tmp_path / "shop.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE orders (order_id, customer_id, status, purchased_at, delivered_at)")
        con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", [
            (1, 10, "delivered", "2026-01-01", "2026-01-05"), (2, 10, "delivered", "2026-02-01", "2026-02-05"),
            (3, 10, "shipped", "2026-08-01", None), (4, 11, "delivered", "2026-08-02", "2026-08-09"),
            (5, 12, "shipped", "2026-08-03", None)])
    con.close()
    assert [u for u, _ in demo_users(db)] == [User("mona", "customer", 10), User("karim", "customer", 11), AGENT]


# ------------------------------------------------------------------ tokens

def token(secret=SECRET, algorithm=ALGORITHM, **changes) -> str:
    now = int(time.time())
    claims = {"iss": ISSUER, "sub": "mona", "ver": "x", "iat": now, "exp": now + 60} | changes
    return "Bearer " + jwt.encode({k: v for k, v in claims.items() if v is not None}, secret, algorithm=algorithm)


def test_only_good_tokens_give_a_user(store) -> None:
    auth, version = Auth(store, SECRET, 60), store.get("mona").version
    assert auth.user_of(None) is None
    assert auth.user_of(token(ver=version)) == MONA
    bad = [token(), token(ver=version, exp=int(time.time()) - 1), token(ver=version, exp=None), token(ver=version, iss="other"),
           token(ver=version, secret="another-secret-that-is-long-enough-too"), token(ver=version, sub="agent"),
           token(ver=version, algorithm="HS512"), "Bearer " + jwt.encode({"sub": "mona"}, None, algorithm="none"),
           "Bearer", "Basic bW9uYTptb25h", "", token(ver=version)[:-4]]
    for header in bad:
        with pytest.raises(NotSignedIn):
            auth.user_of(header)


def test_a_new_password_or_a_removed_account_ends_the_login(store) -> None:
    auth = Auth(store, SECRET, 60)
    first, _ = asyncio.run(auth.login("Mona ", "mona-password"))
    store.save(MONA, "another-password")
    with pytest.raises(NotSignedIn):
        auth.user_of(f"Bearer {first}")
    second, _ = asyncio.run(auth.login("mona", "another-password"))
    assert auth.user_of(f"Bearer {second}") == MONA
    store.remove("mona")
    with pytest.raises(NotSignedIn):
        auth.user_of(f"Bearer {second}")


def test_without_a_secret_every_process_makes_its_own(store) -> None:
    one, two = Auth(store, None, 60), Auth(store, None, 60)
    made, _ = asyncio.run(one.login("mona", "mona-password"))
    assert one.user_of(f"Bearer {made}") == MONA
    with pytest.raises(NotSignedIn):
        two.user_of(f"Bearer {made}")


def test_too_many_wrong_passwords(store) -> None:
    now = [0.0]
    auth = Auth(store, SECRET, 60, FailedLogins(limit=3, window_s=100, clock=lambda: now[0]))

    async def wrong(name: str) -> int:
        try:
            await auth.login(name, "wrong")
        except LoginRefused as exc:
            return exc.wait_s
        raise AssertionError("signed in with a wrong password")

    async def many() -> list[int]:
        return await asyncio.gather(*(wrong("mona") for _ in range(6)))

    waits = asyncio.run(many())
    assert sorted(waits)[:3] == [0, 0, 0] and all(w > 0 for w in sorted(waits)[3:])  # also when they come together
    with pytest.raises(LoginRefused):
        asyncio.run(auth.login("mona", "mona-password"))
    assert asyncio.run(auth.login("agent", "agent-password"))[1] == AGENT
    now[0] = 101.0
    assert asyncio.run(auth.login("mona", "mona-password"))[1] == MONA


def test_failed_logins_keep_a_limited_number_of_names() -> None:
    failed = FailedLogins(max_names=2)
    for name in "abc":
        failed.add(name)
    assert list(failed._items) == ["b", "c"]


def test_settings_need_a_long_secret() -> None:
    with pytest.raises(ValueError, match="32 characters"):
        Settings(_env_file=None, auth_secret="short")
    assert Settings(_env_file=None, auth_secret="").auth_secret is None
    assert SECRET not in repr(Settings(_env_file=None, auth_secret=SECRET))


# ------------------------------------------------------------------ the service

def test_login_and_me(web) -> None:
    client, _, _ = web
    r = client.post("/login", json={"name": "mona", "password": "mona-password"})
    assert r.status_code == 200 and r.json()["user"] == {"name": "mona", "role": "customer"}
    assert r.headers["cache-control"] == "no-store" and "7" not in str(r.json()["user"])
    assert client.get("/me", headers=sign_in(client)).json() == {"user": {"name": "mona", "role": "customer"}}
    assert client.get("/me").json() == {"user": None}
    assert client.get("/me", headers={"Authorization": "Bearer x"}).status_code == 401


def test_wrong_login_says_the_same_for_every_reason(web) -> None:
    client, _, _ = web
    answers = [client.post("/login", json={"name": n, "password": "wrong-password"}) for n in ("mona", "nobody")]
    assert [r.status_code for r in answers] == [401, 401] and answers[0].json() == answers[1].json()
    codes = [client.post("/login", json={"name": "nobody", "password": "x"}).status_code for _ in range(5)]
    assert codes[-1] == 429


def test_chat_gets_the_signed_in_user(web) -> None:
    client, agent, _ = web
    body = {"query": "where is my last order?"}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat", json=body, headers=sign_in(client)).status_code == 200
    assert client.post("/chat", json=body, headers=sign_in(client, "agent", "agent-password")).status_code == 200
    assert [u for u, _ in agent.seen] == [None, MONA, AGENT]
    assert client.post("/chat", json=body | {"user": "agent"}).status_code == 422  # nothing in the body can name a user


def test_a_bad_token_is_an_error_and_not_a_guest(web) -> None:
    client, agent, _ = web
    r = client.post("/chat", json={"query": "where is my last order?"}, headers={"Authorization": "Bearer old"})
    assert r.status_code == 401 and (r.json()["type"], r.json()["code"]) == ("error", "unauthorized")
    assert not agent.seen


def test_nobody_can_open_the_conversation_of_somebody_else(web) -> None:
    client, agent, _ = web
    body = {"query": "and now?", "conversation_id": "chat-0001"}
    mona, support = sign_in(client), sign_in(client, "agent", "agent-password")
    for headers in (mona, mona, support, None):
        client.post("/chat", json=body, headers=headers)
    sessions = [s for _, s in agent.seen]
    assert sessions[0] is sessions[1] and len({id(s) for s in sessions}) == 3


# ------------------------------------------------------------------ traces

def test_the_trace_does_not_name_the_customer(web) -> None:
    client, _, trace = web
    client.post("/chat", json={"query": "where is my last order?"}, headers=sign_in(client))
    client.post("/chat", json={"query": "where is my last order?"})
    text = trace.read_text(encoding="utf-8")
    first, second = (json.loads(line) for line in text.splitlines())
    assert first["role"] == "customer" and len(first["user"]) == 12 and second["role"] is None and second["user"] is None
    assert "mona" not in text


def test_redact() -> None:
    assert redact("mail a.b@c.example, call +20 100 123 4567 or 01001234567, order 190001") == (
        "mail [email], call [number] or [number], order [number]")
    assert redact("أوردر ١٩٠٠٠١ يوم 2026-08-15, 5,000 EGP, 14 days") == "أوردر [number] يوم 2026-08-15, 5,000 EGP, 14 days"
    assert redact({"a": ["190001", 3, None]}) == {"a": ["[number]", 3, None]}


def test_a_trace_of_a_customer_has_no_claims_and_no_order_numbers() -> None:
    result = make_result(detail={"claims": [{"text": "Your order came late."}], "dropped_claims": [], "context_ids": ["kb_1#2"]})
    kw = dict(request_id="r", query="where is order 190001?", wall_ms=1.0, http_status=200, result=result, log_query=True,
              payload={"sql": "SELECT status FROM orders WHERE order_id = 190001"})
    r = build_record(**kw, role="customer", user="abc")
    assert r["detail"] == {"claims": 1, "dropped_claims": 0, "context_ids": ["kb_1#2"]}
    assert "190001" not in json.dumps(r)
    assert build_record(**kw)["detail"]["claims"] == [{"text": "Your order came late."}]
