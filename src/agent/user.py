"""Who is asking. The login makes a ``User`` (service.auth); nothing in a message can make or change one.

``None`` in place of a user means: not signed in. Then the assistant answers policy questions and reads no order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["customer", "agent"]


@dataclass(frozen=True)
class User:
    name: str
    role: Role
    customer: int | None = None  # the customer number: only and always for the role "customer"

    def __post_init__(self) -> None:
        if self.role not in ("customer", "agent"):
            raise ValueError(f"unknown role {self.role!r}")
        if (type(self.customer) is int) != (self.role == "customer") or (self.role == "agent" and self.customer is not None):
            raise ValueError("a customer needs a customer number, and an agent has none")


STAFF = User("local", "agent")  # a support agent: command line tools and evaluations, which run without the web service
