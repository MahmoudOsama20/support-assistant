"""Times of the steps of one request. Each step is also an OpenTelemetry span (service.tracing)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace

_tracer = trace.get_tracer("support_assistant")


class Trace:
    def __init__(self) -> None:
        self.timings_ms: dict[str, float] = {}
        self._start = time.perf_counter()

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            with _tracer.start_as_current_span(name, record_exception=False):
                yield
        finally:
            self.timings_ms[name] = self.timings_ms.get(name, 0.0) + (time.perf_counter() - t) * 1000

    def total_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000
