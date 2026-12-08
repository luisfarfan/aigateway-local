"""
Trazas OpenTelemetry con la convención GenAI, exportadas a Langfuse.

Se instrumenta con OTel y no con el SDK de Langfuse a propósito: los atributos
quedan en un vocabulario estándar (`gen_ai.*`), así que mañana el mismo span
puede ir a Phoenix, a Tempo o a los tres a la vez cambiando un endpoint, sin
tocar una línea del gateway.

Langfuse acepta OTLP sobre HTTP con autenticación Basic —el par de claves del
proyecto en base64—, así que no hace falta ningún exportador propietario.

Si no hay endpoint configurado, el proveedor de trazas queda igualmente activo
pero sin exportar: el código que abre spans no necesita saber si alguien
escucha, y no arranca una dependencia de red que nadie pidió.

Un detalle que costó una depuración: OpenTelemetry **no permite reemplazar** un
`TracerProvider` ya instalado — lo rechaza con un warning y sigue con el
anterior. Y algunas librerías instalan el suyo al importarse (CrewAI lo hace).
Si eso pasa, nuestros spans se crean contra un proveedor que nadie exporta y
todo parece funcionar salvo que a Langfuse no llega nada. Por eso acá, si ya hay
un proveedor del SDK instalado, se le **añade** el exportador en vez de intentar
reemplazarlo.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import re
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Span, StatusCode

from src.modules.observability.export_filter import SanitizingSpanExporter

log = structlog.get_logger(__name__)

TRACER_NAME = "aigateway.llm"

_configured = False


DESTINATIONS = ("langfuse", "posthog", "both")
POSTHOG_AI_OTLP_ENDPOINT = "https://us.i.posthog.com/i/v0/ai/otel"


def _is_local_endpoint(endpoint: str) -> bool:
    """Loopback, private-range or single-label (compose service) host."""
    host = urlparse(endpoint).hostname or ""
    if host == "localhost" or ("." not in host and ":" not in host):
        return bool(host)
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def _otlp_exporter(endpoint: str, headers: dict[str, str]) -> SpanExporter:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(endpoint=endpoint, headers=headers)


def build_exporters(
    *,
    destination: str = "langfuse",
    endpoint: str = "",
    public_key: str = "",
    secret_key: str = "",
    posthog_token: str = "",
    posthog_endpoint: str = POSTHOG_AI_OTLP_ENDPOINT,
    strip_content: bool = True,
) -> list[tuple[str, SpanExporter]]:
    """The exporters for the configured destination(s), as (name, exporter).

    `langfuse` (default) is exactly the historical setup: one OTLP exporter with
    Basic auth, nothing in between. Anything that is not a local Langfuse goes
    through `SanitizingSpanExporter`. A destination without credentials is skipped.
    """
    if destination not in DESTINATIONS:
        log.warning("tracing.unknown_destination", destination=destination)
        destination = "langfuse"

    built: list[tuple[str, SpanExporter]] = []

    if destination in ("langfuse", "both"):
        if endpoint and public_key and secret_key:
            token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
            exporter = _otlp_exporter(endpoint, {"Authorization": f"Basic {token}"})
            if not _is_local_endpoint(endpoint):
                exporter = SanitizingSpanExporter(exporter, strip_content=strip_content)
            built.append(("langfuse", exporter))
        else:
            log.info("tracing.local_only", reason="falta endpoint o claves de Langfuse")

    if destination in ("posthog", "both"):
        if posthog_endpoint and posthog_token:
            exporter = _otlp_exporter(
                posthog_endpoint, {"Authorization": f"Bearer {posthog_token}"}
            )
            built.append(("posthog", SanitizingSpanExporter(exporter, strip_content=strip_content)))
        else:
            log.info("tracing.posthog_skipped", reason="falta POSTHOG_PROJECT_TOKEN")

    return built


def langfuse_receives_content(destination: str) -> bool:
    """Whether prompt/completion attributes have any local sink worth building."""
    return destination in ("langfuse", "both") or destination not in DESTINATIONS


def configure_tracing(
    *,
    service_name: str = "aigateway-local",
    endpoint: str = "",
    public_key: str = "",
    secret_key: str = "",
    environment: str = "development",
    destination: str = "langfuse",
    posthog_token: str = "",
    posthog_endpoint: str = POSTHOG_AI_OTLP_ENDPOINT,
    posthog_distinct_id: str = "",
    strip_content: bool = True,
) -> None:
    """Instala el proveedor de trazas. Idempotente.

    Un fallo montando el exportador **no** puede tumbar el arranque: se degrada
    a trazas locales sin exportar. Perder observabilidad es malo; perder el
    servicio por perder observabilidad es peor.
    """
    global _configured
    if _configured:
        return

    resource_attrs = {"service.name": service_name, "deployment.environment": environment}
    if posthog_distinct_id:
        # Optional and process-wide; without it PostHog events stay anonymous.
        resource_attrs["posthog.distinct_id"] = posthog_distinct_id
    resource = Resource.create(resource_attrs)

    # Si otra librería ya instaló un proveedor del SDK, se reutiliza: intentar
    # reemplazarlo no funciona y deja los spans yéndose a un sitio sin salida.
    existing = trace.get_tracer_provider()
    reused = isinstance(existing, TracerProvider)
    provider = existing if reused else TracerProvider(resource=resource)
    if reused:
        log.info("tracing.reusing_existing_provider")

    try:
        exporters = build_exporters(
            destination=destination,
            endpoint=endpoint,
            public_key=public_key,
            secret_key=secret_key,
            posthog_token=posthog_token,
            posthog_endpoint=posthog_endpoint,
            strip_content=strip_content,
        )
        for name, exporter in exporters:
            provider.add_span_processor(BatchSpanProcessor(exporter))
            log.info("tracing.exporter_ready", destination=name)
    except Exception as exc:  # noqa: BLE001
        log.error("tracing.exporter_failed", error=type(exc).__name__)

    if not reused:
        trace.set_tracer_provider(provider)
    _configured = True


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def llm_span(
    name: str,
    *,
    system: str,
    model: str,
    project: str,
    route: str,
):
    """Span de una petición lógica, con los atributos de entrada ya puestos.

    Los de salida (tokens, costo, modelo que respondió) se agregan al cerrar con
    `record_result`, porque hasta entonces no se conocen — y el modelo que
    responde puede no ser el que se pidió, si hubo fallback.
    """
    with tracer().start_as_current_span(name) as span:
        span.set_attribute("gen_ai.system", system)
        span.set_attribute("gen_ai.request.model", model)
        span.set_attribute("gen_ai.operation.name", route)
        span.set_attribute("proxima.project", project)
        span.set_attribute("proxima.route", route)
        yield span


def record_result(
    span: Span,
    *,
    response_model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float | None,
    cost_equivalent_usd: float | None,
    priced: bool,
    cache: str,
    attempts: int = 1,
    searched: bool = False,
) -> None:
    """Atributos de salida. `response_model` puede diferir del pedido."""
    span.set_attribute("gen_ai.response.model", response_model)
    span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
    span.set_attribute("proxima.cache", cache)
    span.set_attribute("proxima.attempts", attempts)
    span.set_attribute("proxima.searched", searched)
    # `priced` viaja explícito para que un costo ausente se distinga de un costo
    # cero: sin esa marca, un modelo sin precio parece gratis.
    span.set_attribute("proxima.priced", priced)
    if cost_usd is not None:
        span.set_attribute("proxima.cost_usd", cost_usd)
    if cost_equivalent_usd is not None:
        span.set_attribute("proxima.cost_usd_equivalent", cost_equivalent_usd)


def record_error(span: Span, *, kind: str, message: str, retryable: bool) -> None:
    span.set_status(StatusCode.ERROR, message)
    span.set_attribute("error.type", kind)
    span.set_attribute("proxima.retryable", retryable)


def record_attempt(span: Span, *, number: int, outcome: str, error: str | None) -> None:
    """Un intento del guard, como evento dentro del span.

    Van como eventos y no como spans hijos porque son parte de la misma petición
    lógica: quien mira la traza quiere ver "salió al tercer intento", no tres
    llamadas sueltas sin relación aparente.
    """
    attributes: dict[str, Any] = {"attempt": number, "outcome": outcome}
    if error:
        attributes["error"] = error[:200]
    span.add_event("guard.attempt", attributes)


# Una imagen embebida (`data:image/png;base64,…`) puede pesar megas y no le sirve
# a nadie en una traza: se cambia por una marca con su tamaño.
_DATA_URI = re.compile(r"^data:([\w/+.-]+);base64,", re.IGNORECASE)


def _sin_binarios(value: Any) -> Any:
    if isinstance(value, str):
        match = _DATA_URI.match(value)
        if match:
            kb = len(value) * 3 // 4 // 1024
            return f"<{match.group(1)} base64, ~{kb} KB omitido>"
        return value
    if isinstance(value, dict):
        return {k: _sin_binarios(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sin_binarios(v) for v in value]
    return value


def _serializar(value: Any, max_chars: int) -> str:
    texto = (
        value
        if isinstance(value, str)
        else json.dumps(_sin_binarios(value), ensure_ascii=False, default=str)
    )
    if len(texto) > max_chars:
        texto = texto[:max_chars] + f"… [recortado: {len(texto) - max_chars} caracteres más]"
    return texto


def record_content(span: Span, *, input: Any, output: Any, max_chars: int) -> None:
    """Prompt y respuesta, para poder armar evals con tráfico real.

    Van tanto a la observación como a la traza: hay un solo span por petición, y
    la lista de trazas de Langfuse muestra el input/output de la TRAZA. Se
    retienen 48 h (`scripts/purge_langfuse.sh`): esto es para evaluar, no un
    archivo.
    """
    if input is not None:
        valor = _serializar(input, max_chars)
        span.set_attribute("langfuse.observation.input", valor)
        span.set_attribute("langfuse.trace.input", valor)
    if output is not None:
        valor = _serializar(output, max_chars)
        span.set_attribute("langfuse.observation.output", valor)
        span.set_attribute("langfuse.trace.output", valor)
