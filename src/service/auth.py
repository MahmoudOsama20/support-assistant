"""Login: a name and a password give a signed token (JWT), and the token gives the ``User`` of a request.

The token names the account and nothing else. The role and the customer number are read from the account in every request, so a
removed account or a new password ends the old logins at once.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import jwt
from pydantic import BaseModel, ConfigDict, Field

from agent.user import User
from service.accounts import AccountStore

log = logging.getLogger("support.auth")

ALGORITHM = "HS256"
ISSUER = "support-assistant"


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class LoginRefused(Exception):
    """Wrong name or password, or too many tries (then ``wait_s`` says how long to wait)."""

    def __init__(self, wait_s: int = 0) -> None:
        super().__init__("login refused")
        self.wait_s = wait_s


class NotSignedIn(Exception):
    """The request has a token that is not valid (any more)."""


class FailedLogins:
    """After ``limit`` wrong passwords for one name, that name has to wait until ``window_s`` seconds after the first one."""

    def __init__(self, limit: int = 5, window_s: float = 300.0, max_names: int = 10_000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit, self.window_s, self.max_names, self._clock = limit, window_s, max_names, clock
        self._items: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def wait_s(self, name: str) -> int:
        start, count = self._items.get(name, (0.0, 0))
        left = start + self.window_s - self._clock()
        return int(left) + 1 if count >= self.limit and left > 0 else 0

    def add(self, name: str) -> None:
        now = self._clock()
        start, count = self._items.pop(name, (now, 0))
        if now - start >= self.window_s:
            start, count = now, 0
        self._items[name] = (start, count + 1)
        if len(self._items) > self.max_names:
            self._items.popitem(last=False)

    def clear(self, name: str) -> None:
        self._items.pop(name, None)


class Auth:
    def __init__(self, store: AccountStore, secret: str | None, ttl_s: int, failed: FailedLogins | None = None) -> None:
        if not secret:
            secret = secrets.token_urlsafe(48)
            log.info("AUTH_SECRET is not set: this process made its own, so a restart signs everybody out")
        self.store, self._secret, self.ttl_s, self.failed = store, secret, ttl_s, failed or FailedLogins()
        self._sem = asyncio.Semaphore(2)  # one check takes 32 MB

    async def login(self, name: str, password: str) -> tuple[str, User]:
        name = name.strip().lower()
        async with self._sem:  # the limit is checked and counted inside, so parallel tries do not get around it
            if wait := self.failed.wait_s(name):
                raise LoginRefused(wait)
            self.failed.add(name)
            account = await asyncio.to_thread(self.store.check, name, password)
        if account is None:
            raise LoginRefused
        self.failed.clear(name)
        now = int(time.time())
        token = jwt.encode({"iss": ISSUER, "sub": name, "ver": account.version, "iat": now, "exp": now + self.ttl_s},
                           self._secret, algorithm=ALGORITHM)
        return token, account.user

    def user_of(self, authorization: str | None) -> User | None:
        """The user of a request. No header: None (not signed in). A header that is not valid is an error, not a guest."""
        if authorization is None:
            return None
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer":
            raise NotSignedIn
        try:
            claims: dict[str, Any] = jwt.decode(token.strip(), self._secret, algorithms=[ALGORITHM], issuer=ISSUER,
                                                options={"require": ["exp", "iat", "sub", "iss"]})
        except jwt.InvalidTokenError as exc:
            raise NotSignedIn from exc
        account = self.store.get(claims["sub"])
        if account is None or not hmac.compare_digest(account.version, str(claims.get("ver", ""))):
            raise NotSignedIn
        return account.user

    def log_id(self, user: User | None) -> str | None:
        """A stable code for the traces: it shows which requests belong together, but not whose they are."""
        if user is None:
            return None
        return hmac.new(self._secret.encode(), b"log:" + user.name.encode(), hashlib.sha256).hexdigest()[:12]
