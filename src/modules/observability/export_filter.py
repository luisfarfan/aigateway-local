"""
Allow-list filter for spans that leave the machine.

The local Langfuse is trusted with prompts and completions (48 h, opt-in via
`TRACE_CONTENT_ENABLED`). Any other destination (PostHog Cloud) is not: spans are
rebuilt from an allow-list of safe attribute keys before export, so a new
attribute added tomorrow is NOT exported until someone lists it here. A
deny-list would fail the other way round.

What is rebuilt:
  - attributes: only keys in `SAFE_ATTRIBUTES`, and only values that look like
    identifiers (short, no whitespace) or numbers/booleans. Free text is dropped
    even under a safe key (`proxima.project` comes from a client header).
  - events: only `guard.attempt`, only `attempt` and `outcome`. Its `error` text
    (validation errors can echo model output) and `exception` events (message and
    stack trace) are dropped.
  - status: the code is kept, the description is dropped (it carries upstream
    error bodies).
  - resource, name, ids, timing and links are kept.

Fail closed: if a span cannot be rebuilt it is dropped, never forwarded as is.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import structlog
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Status

log = structlog.get_logger(__name__)

SAFE_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "gen_ai.system",
        "gen_ai.provider.name",
        "gen_ai.operation.name",
        "gen_ai.request.model",
        "gen_ai.response.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.response.finish_reasons",
        "error.type",
        "proxima.project",
        "proxima.route",
        "proxima.cache",
        "proxima.attempts",
        "proxima.searched",
        "proxima.priced",
        "proxima.retryable",
        "proxima.cost_usd",
        "proxima.cost_usd_equivalent",
    }
)

_CLOSED = frozenset({"proxima.project", "gen_ai.request.model", "gen_ai.response.model"})

SAFE_EVENTS: Mapping[str, frozenset[str]] = {
    "guard.attempt": frozenset({"attempt", "outcome"}),
}

# Keys that must never leave even when the owner turns the allow-list off.
_NEVER = re.compile(
    r"authorization|api[_-]?key|secret|token|password|cookie|credential|http\.request\.header|"
    r"http\.response\.header|url\.query|http\.url",
    re.IGNORECASE,
)

# A short ASCII token: outcomes, route names, error kinds. No '@', '/', '+' or
# non-ASCII, so e-mails, URLs, phone numbers and accented names cannot match.
_IDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,63}$")
_LONG_DIGITS = re.compile(r"\d{7,}")  # DNI, RUC, phone numbers
_SECRET_PREFIXES = ("sk-", "phc_", "phx_", "bearer")

OTHER = "other"


def _ident_ok(value: str) -> bool:
    if not _IDENT.match(value) or _LONG_DIGITS.search(value):
        return False
    return not value.lower().startswith(_SECRET_PREFIXES)


def _known_projects() -> frozenset[str]:
    """Projects the gateway is configured to attribute (TRACE_EXPORT_PROJECTS)."""
    try:
        from src.core.config import get_settings

        raw = get_settings().trace_export_projects
    except Exception:  # noqa: BLE001 - unknown means nothing is known
        return frozenset()
    return frozenset(p.strip() for p in raw.split(",") if p.strip())


def _known_models() -> frozenset[str]:
    """Model ids in the pricing catalog (token, family-less and image tables)."""
    try:
        from src.modules.observability.pricing import load_pricing

        table = load_pricing()
        return frozenset({*table.models, *table.images})
    except Exception:  # noqa: BLE001
        return frozenset()


# Backend prefixes the gateway itself routes through (`backends/registry.py`,
# `evaluation/registry.py`, `config/routing.yaml`, `billing.api_key_prefixes`).
_BACKENDS = frozenset(
    {
        "paid",
        "anthropic",
        "ollama",
        "geminiweb",
        "vercel",
        "openrouter",
        "cloudflare",
        "groq",
        "mistral",
        "typesafe-api",
    }
)
_DATE_SUFFIX = re.compile(r"(?:-\d{4}-\d{2}-\d{2}|-\d{8})$")


def _canonical_model(value: str) -> str | None:
    """The catalog's own id for `value`, or None. Never returns received text.

    Accepted: `model`, `model-<date>`, `backend/model`, `backend/model-<date>` where
    `backend` is a known gateway backend and `model` is in the catalog. The date is
    dropped from the result; the result is built only from catalog and backend names.
    """
    catalog = _known_models()
    base = _DATE_SUFFIX.sub("", value, count=1)
    if base in catalog:
        return next(m for m in catalog if m == base)
    if "/" in base:
        backend, rest = base.split("/", 1)
        if backend in _BACKENDS and rest in catalog:
            return f"{next(b for b in _BACKENDS if b == backend)}/{next(m for m in catalog if m == rest)}"
    return None


def _closed_value(key: str, value: Any) -> Any | None:
    """Closed-set attributes: a value outside the set exports as `other`."""
    if not isinstance(value, str):
        return None
    if key == "proxima.project":
        return value if _ident_ok(value) and value in _known_projects() else OTHER
    return _canonical_model(value) or OTHER


def _safe_value(value: Any) -> Any | None:
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return value if _ident_ok(value) else None
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        items = [v for v in value if isinstance(v, str) and _ident_ok(v)]
        return tuple(items) if len(items) == len(value) else None
    return None


def _filter_attributes(attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (attrs or {}).items():
        if key not in SAFE_ATTRIBUTES:
            continue
        safe = _closed_value(key, value) if key in _CLOSED else _safe_value(value)
        if safe is not None:
            out[key] = safe
    return out


def _filter_events(events: Sequence[Event]) -> list[Event]:
    kept: list[Event] = []
    for event in events or ():
        allowed = SAFE_EVENTS.get(event.name)
        if allowed is None:
            continue
        attrs = {
            k: v
            for k, v in (event.attributes or {}).items()
            if k in allowed and _safe_value(v) is not None
        }
        kept.append(Event(event.name, attrs, event.timestamp))
    return kept


def sanitize_span(span: ReadableSpan) -> ReadableSpan:
    """A new span with only allow-listed data. Never mutates the original."""
    status = span.status
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=_filter_attributes(span.attributes),
        events=_filter_events(span.events),
        links=span.links,
        kind=span.kind,
        instrumentation_scope=span.instrumentation_scope,
        status=Status(status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
    )


def drop_credentials(span: ReadableSpan) -> ReadableSpan:
    """Pass-through used when the allow-list is switched off: only secrets go."""
    attrs = {k: v for k, v in (span.attributes or {}).items() if not _NEVER.search(k)}
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attrs,
        events=span.events,
        links=span.links,
        kind=span.kind,
        instrumentation_scope=span.instrumentation_scope,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
    )


class SanitizingSpanExporter(SpanExporter):
    """Wraps an exporter so only sanitized spans reach it."""

    def __init__(self, inner: SpanExporter, *, strip_content: bool = True) -> None:
        self._inner = inner
        self._transform = sanitize_span if strip_content else drop_credentials
        self._warned = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        safe: list[ReadableSpan] = []
        for span in spans:
            try:
                safe.append(self._transform(span))
            except Exception as exc:  # noqa: BLE001 - fail closed, never forward raw
                if not self._warned:
                    self._warned = True
                    log.warning("tracing.sanitize_failed", error=type(exc).__name__)
        if not safe:
            return SpanExportResult.SUCCESS
        try:
            return self._inner.export(safe)
        except Exception as exc:  # noqa: BLE001 - observability never breaks a request
            if not self._warned:
                self._warned = True
                log.warning("tracing.export_failed", error=type(exc).__name__)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._inner.force_flush(timeout_millis)
