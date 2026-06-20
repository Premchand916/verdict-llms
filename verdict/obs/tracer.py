"""Self-observability — OpenTelemetry spans on eval runs."""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Generator


def init_tracing(service_name: str = "verdict", otlp_endpoint: str | None = None) -> None:
    """Initialize OpenTelemetry tracing. No-ops gracefully if not configured."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        else:
            if os.getenv("VERDICT_TRACE_CONSOLE"):
                provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
    except Exception:
        pass


def get_tracer(name: str = "verdict"):
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except Exception:
        return _NoOpTracer()


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Generator[Any, None, None]:
    tracer = get_tracer()
    try:
        ctx = tracer.start_as_current_span(name)
        s = ctx.__enter__()
        if attributes and hasattr(s, "set_attribute"):
            for k, v in attributes.items():
                try:
                    s.set_attribute(k, str(v))
                except Exception:
                    pass
        try:
            yield s
        except BaseException as exc:
            ctx.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            ctx.__exit__(None, None, None)
    except BaseException:
        raise


class _NoOpTracer:
    def start_as_current_span(self, name: str, **kwargs):
        from contextlib import nullcontext

        return nullcontext()
