"""Limits for the use of the service: how often one caller may ask, how often all of them together, and how many at the same time.

In the memory of one process, like the conversations. The models fill the memory of a PC, so there is one process. With more than one,
these counters and ``agent.memory.SessionStore`` have to move to a shared store such as Redis.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable


class RateLimit:
    """A token bucket for each key: ``per_minute`` requests at once, then one more every ``60 / per_minute`` seconds. 0 turns it off."""

    def __init__(self, per_minute: int, max_keys: int = 10_000, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_minute, self.max_keys, self._clock = per_minute, max_keys, clock
        self._items: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def take(self, key: str) -> int:
        """0 when the request may go on, else the seconds to wait."""
        if self.per_minute <= 0:
            return 0
        now, rate = self._clock(), self.per_minute / 60
        left, then = self._items.pop(key, (float(self.per_minute), now))
        left = min(float(self.per_minute), left + (now - then) * rate)
        ok = left >= 1
        self._items[key] = (left - 1 if ok else left, now)
        if len(self._items) > self.max_keys:
            self._items.popitem(last=False)
        return 0 if ok else max(1, math.ceil((1 - left) / rate))


class Limits:
    def __init__(self, per_caller: int, total: int, max_active: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.caller, self.all = RateLimit(per_caller, clock=clock), RateLimit(total, clock=clock)
        self.max_active, self.active = max_active, 0

    def check(self, caller: str) -> tuple[str, int] | None:
        """None, or the limit that was reached ("caller" or "total") and the seconds to wait. A caller over their own limit does not
        use up the limit of all."""
        if wait := self.caller.take(caller):
            return "caller", wait
        if wait := self.all.take("all"):
            return "total", wait
        return None

    @property
    def full(self) -> bool:
        return 0 < self.max_active <= self.active
