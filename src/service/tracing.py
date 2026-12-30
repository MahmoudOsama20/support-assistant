"""Traces of the steps of a request, in the OpenTelemetry format. Off without OTEL_EXPORTER_OTLP_ENDPOINT.

The spans have times, the action, the model and the tokens, with the names of the GenAI conventions of OpenTelemetry. They have no question,
no answer and no order.
"""
from __future__ import annotations

import logging
from typing import Any

from opentelemetry import trace

log = logging.getLogger("support.tracing")


def start_tracing(endpoint: str | None, service: str = "support-assistant") -> Any | None:
    """Send the spans to ``endpoint`` (for example http://localhost:6006, Phoenix). Returns the provider: call ``shutdown()`` at the end."""
    if not endpoint:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(provider)
    log.info("traces go to %s", endpoint)
    return provider
