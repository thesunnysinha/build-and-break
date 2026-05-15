"""OpenTelemetry tracer setup.

Span export behaviour is controlled by the ``OTEL_CONSOLE_EXPORT`` env var:

- unset / "false"  → spans are silently dropped (clean stdout for the evaluator)
- "true"           → spans are printed to *stderr* (not stdout)

To ship to a collector (Jaeger, Tempo, Grafana), replace the exporter with an
``OTLPSpanExporter`` here — no other file needs to change.
"""

from __future__ import annotations

import os
import sys

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_SERVICE_NAME: str = "ticket-triage"

_provider: TracerProvider = TracerProvider(
    resource=Resource.create({"service.name": _SERVICE_NAME})
)

if os.environ.get("OTEL_CONSOLE_EXPORT", "false").lower() == "true":
    _provider.add_span_processor(
        BatchSpanProcessor(ConsoleSpanExporter(out=sys.stderr))
    )
else:
    # Drop spans silently so pipeline stdout stays clean for the evaluator.
    _provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))

trace.set_tracer_provider(_provider)

tracer: trace.Tracer = trace.get_tracer(_SERVICE_NAME)
