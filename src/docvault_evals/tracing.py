"""OpenTelemetry tracing with OpenInference semantic conventions.

Every eval case becomes one trace: a CHAIN span for the case, a RETRIEVER span listing the
documents found, an LLM span with the model, prompt size and token counts, and EVALUATOR
spans for each judge call. Attributes follow OpenInference, the conventions Arize Phoenix
(and other LLM observability tools) understand, so traces export over plain OTLP and show
up in Phoenix with no Phoenix-specific code in the hot path.

Scores are written back onto the case span (`eval.<metric>`), so in a trace viewer you can
filter for failing cases and open exactly what the model saw.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode

TRACER_NAME = "docvault_evals"
Kind = OpenInferenceSpanKindValues

_provider: TracerProvider | None = None


def setup_tracing(
    *,
    service_name: str = "docvault-evals",
    project: str = "docvault-evals",
    otlp_endpoint: str | None = None,
    exporter: SpanExporter | None = None,
    headers: dict[str, str] | None = None,
) -> TracerProvider:
    """Install a tracer provider. With neither an endpoint nor an exporter, spans are
    created (so span ids exist for annotation) but not exported anywhere."""
    global _provider
    resource = Resource.create(
        {"service.name": service_name, ResourceAttributes.PROJECT_NAME: project}
    )
    provider = TracerProvider(resource=resource)
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint, headers=headers))
        )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    _provider = provider
    return provider


def tracer() -> trace.Tracer:
    if _provider is not None:
        return _provider.get_tracer(TRACER_NAME)
    return trace.get_tracer(TRACER_NAME)


def shutdown() -> None:
    if _provider is not None:
        _provider.force_flush()
        _provider.shutdown()


@contextmanager
def span(name: str, kind: Kind, **attributes: Any) -> Iterator[Span]:
    with tracer().start_as_current_span(name) as s:
        s.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, kind.value)
        set_attributes(s, attributes)
        try:
            yield s
        except Exception as exc:
            s.record_exception(exc)
            s.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


def set_attributes(s: Span, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, dict | list) and not _is_primitive_list(value):
            value = json.dumps(value, default=str)
        s.set_attribute(key, value)


def _is_primitive_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str | int | float | bool) for v in value)


def record_documents(s: Span, docs: Sequence[tuple[str, str, float]]) -> None:
    """RETRIEVER span payload: (id, content, score) per retrieved chunk."""
    prefix = SpanAttributes.RETRIEVAL_DOCUMENTS
    for i, (doc_id, content, score) in enumerate(docs):
        s.set_attribute(f"{prefix}.{i}.{DocumentAttributes.DOCUMENT_ID}", doc_id)
        s.set_attribute(f"{prefix}.{i}.{DocumentAttributes.DOCUMENT_CONTENT}", content)
        s.set_attribute(f"{prefix}.{i}.{DocumentAttributes.DOCUMENT_SCORE}", score)


def span_ids(s: Span) -> tuple[str, str]:
    """(trace_id, span_id) as the hex strings trace backends display and accept."""
    ctx = s.get_span_context()
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


A = SpanAttributes  # short alias for callers
