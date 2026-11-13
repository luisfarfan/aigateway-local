"""
Plano síncrono `/v1/*` — el contrato que hablan los consumidores.

Es deliberadamente OpenAI-compatible y vive en la raíz, no bajo `/api/v1`:
migrar a este gateway tiene que ser cambiar una `base_url` y nada más. El plano
asíncrono de jobs (`/api/v1/jobs`) sigue existiendo sin tocar; son dos puertas a
los mismos proveedores, no dos sistemas.

El valor de pasar por acá en vez de ir directo a CLIProxyAPI es que el cliente
manda **una sola forma** de pedir websearch y el gateway la traduce a la que
cada proveedor entiende — que son tres, incompatibles entre sí, y una de ellas
ni siquiera funciona por la superficie OpenAI (ver `translate.py`).
"""

from __future__ import annotations

import json
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from src.core import metrics
from src.modules.auth.middleware import get_current_client_id
from src.modules.backends.base import BackendCapabilityError
from src.modules.backends.registry import BackendRegistry
from src.modules.cache import llm_cache
from src.modules.observability import project as project_header
from src.modules.observability.recorder import AttemptRecord, Observation, observe
from src.modules.providers.cliproxy.errors import (
    CliproxyError,
    CliproxyRetryableError,
)
from src.modules.providers.cliproxy.translate import InputImage, to_openai_chat_completion
from src.modules.routing import errors as routing_errors
from src.modules.routing.breaker import SCOPE_GENERATION, CircuitBreaker
from src.modules.routing.config import RoutingTable, load_routing
from src.modules.routing.executor import NoCandidatesError, RouteResult, run_with_fallback
from src.modules.routing.tiers import ROUTE_CAPABILITY, load_tiers
from src.modules.structured.guard import InvalidStructuredOutput, call_with_guard

log = structlog.get_logger(__name__)


async def _authenticate(request: Request, client_id: str = Depends(get_current_client_id)) -> str:
    """Valida la clave y deja el `client_id` donde los endpoints lo encuentren.

    Envuelve al middleware compartido en vez de modificarlo: el plano de jobs
    depende de él y no tiene por qué cambiar para que este lo reutilice.
    """
    request.state.client_id = client_id
    return client_id


# La autenticación se declara en el router y no ruta por ruta: así una ruta
# nueva nace protegida en vez de depender de que alguien se acuerde de añadirla.
# Con `API_KEYS` vacío el middleware deja pasar todo (modo abierto de
# desarrollo); en cuanto hay claves configuradas, exige Bearer.
router = APIRouter(tags=["OpenAI-compatible"], dependencies=[Depends(_authenticate)])

# Tipos de tool que un cliente puede mandar para pedir búsqueda web. Se aceptan
# las tres formas de proveedor porque los consumidores ya las escriben así; el
# gateway se encarga de mandar la correcta según el modelo que resuelva.
_WEBSEARCH_TOOL_TYPES = frozenset({"web_search", "web_search_preview", "web_search_20250305"})


class ChatCompletionRequest(BaseModel):
    """Subconjunto de la petición de OpenAI que el gateway entiende hoy.

    `extra` queda permitido a propósito: un cliente que mande campos que todavía
    no soportamos recibe una respuesta útil en vez de un 422, y el campo queda
    visible en los logs para decidir si merece implementarse.
    """

    model: str | None = None
    messages: list[dict[str, Any]]
    max_tokens: int = 4096
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream: bool = False
    # Forma estándar de OpenAI. Mandarla activa el guard: el gateway se encarga
    # de que el schema se cumpla también en los proveedores que descartan este
    # campo (Gemini, Claude), que es la mayoría.
    response_format: dict[str, Any] | None = None

    model_config = {"extra": "allow"}


class EmbeddingsRequest(BaseModel):
    """Forma de OpenAI. `input` acepta un texto o una lista."""

    model: str | None = None
    input: str | list[str]
    encoding_format: str = "float"

    model_config = {"extra": "allow"}


class ImageRequest(BaseModel):
    model: str | None = None
    prompt: str
    size: str | None = None
    quality: str | None = None
    response_format: str = "b64_json"

    model_config = {"extra": "allow"}


def _backends(request: Request) -> BackendRegistry:
    return request.app.state.backends


def _resolve(registry: BackendRegistry, model: str):
    """Backend que sirve el modelo, o error tratable como fallback.

    Un candidato cuyo backend no está configurado no es un fallo de la petición:
    es un candidato inservible, y el routing debe pasar al siguiente.
    """
    resolved = registry.resolve(model)
    if resolved is None:
        raise BackendCapabilityError(f"No hay backend configurado para {model!r}")
    return resolved


def _wants_websearch(tools: list[dict[str, Any]] | None) -> bool:
    """True sólo si TODOS los tools son de búsqueda web.

    Si el cliente además manda herramientas de función, la petición es de
    function calling y va por el camino de chat: la superficie nativa de
    búsqueda de Gemini no acepta funciones, así que enrutar ahí las perdería
    en silencio — que es exactamente el fallo que este método arregla.
    """
    entries = [tool or {} for tool in tools or []]
    if not entries:
        return False
    return all(entry.get("type") in _WEBSEARCH_TOOL_TYPES for entry in entries)


def _function_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Las herramientas que no son de búsqueda, para reenviarlas tal cual."""
    functions = [
        tool for tool in tools or [] if (tool or {}).get("type") not in _WEBSEARCH_TOOL_TYPES
    ]
    return functions or None


# Cómo se traduce cada fallo a HTTP. El código importa porque es lo que un
# cliente usa para decidir si reintentar, y confundir "ninguna credencial cubre
# este modelo" con "el upstream está caído" hace que reintente para siempre.
def _status_and_code(exc: Exception) -> tuple[int, str]:
    """El código HTTP y la etiqueta del fallo, desde la clasificación única.

    Vive en `routing/errors.py` para que lo que ve el cliente, lo que decide el
    fallback y lo que queda en las métricas no puedan divergir.
    """
    kind = routing_errors.kind_of(exc)
    return routing_errors.http_status_of(kind), kind


def _failure_fields(exc: Exception) -> dict[str, Any]:
    """Traduce la excepción a lo que el histórico necesita."""
    kind = routing_errors.kind_of(exc)
    return {
        "kind": kind,
        "message": getattr(exc, "message", str(exc)),
        "retryable": routing_errors.is_retryable(kind),
        "outcome": routing_errors.outcome_of(kind),
    }


def _error_response(exc: Exception) -> JSONResponse:
    status, code = _status_and_code(exc)

    message = getattr(exc, "message", str(exc))
    log.warning("cliproxy.request_failed", code=code, error=message)
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": code,
                # Un cliente sabe si vale la pena reintentar sin parsear el texto.
                "retryable": routing_errors.is_retryable(code),
            }
        },
    )


@router.get("/v1/models", summary="Modelos disponibles")
async def list_models(request: Request) -> Any:
    """Inventario de todos los backends, cloud y local.

    Aviso que vale repetir: esto lista lo que hay configurado, no lo que
    responde. Un modelo con la credencial revocada aparece igual. Quien sabe
    cuáles están vivos es el watchdog, que prueba.
    """
    registry = _backends(request)
    data: list[dict[str, Any]] = []
    try:
        data.extend(await registry.resolve("_").backend.models())
    except CliproxyError as exc:
        return _error_response(exc)

    if registry.local_available:
        try:
            local = registry.resolve("ollama/_")
            data.extend(await local.backend.models())
        except CliproxyError as exc:
            # Que el backend local no conteste no puede vaciar el inventario
            # cloud: se devuelve lo que hay y se registra el hueco.
            log.warning("backends.local_models_failed", error=exc.message)

    if registry.gemini_web_available:
        try:
            web = registry.resolve("geminiweb/_")
            data.extend(await web.backend.models())
        except Exception as exc:  # noqa: BLE001 — su librería no tipa sus fallos
            # Mismo criterio que con el local: un backend opcional que no
            # contesta no puede vaciar el inventario del resto.
            log.warning("backends.gemini_web_models_failed", error=str(exc)[:150])

    if registry.anthropic_available:
        try:
            claude = registry.resolve("anthropic/_")
            data.extend(await claude.backend.models())
        except Exception as exc:  # noqa: BLE001 — mismo criterio que los demás opcionales
            log.warning("backends.anthropic_models_failed", error=str(exc)[:150])

    # Los tiers también son valores válidos de `model`. Aparecen en el endpoint
    # estándar de descubrimiento para que un sistema los ENCUENTRE, no sólo su
    # desarrollador leyendo el README. `owned_by: proxima-tier` los distingue.
    for name in load_tiers().policies:
        data.append({"id": name, "object": "model", "owned_by": "proxima-tier"})

    return {"object": "list", "data": data}


# Con qué endpoint HTTP se usa cada ruta interna. El nombre de la ruta
# (`image_edit`) es un detalle del routing; lo que un consumidor necesita saber
# es a dónde mandar la petición.
_ENDPOINT_BY_ROUTE = {
    "chat": "POST /v1/chat/completions",
    "structured": "POST /v1/chat/completions",
    "websearch": "POST /v1/chat/completions",
    "image": "POST /v1/images/generations",
    "image_edit": "POST /v1/images/edits",
    "embeddings": "POST /v1/embeddings",
}


@router.get("/v1/capabilities", summary="Qué sabe hacer cada modelo, y los tiers")
async def capabilities(request: Request) -> Any:
    """Mapa de capacidades + tiers, para que un sistema elija por programa.

    `/v1/models` dice QUÉ modelos hay; esto dice qué sabe hacer cada uno
    (chat/tools/vision/websearch/image/embeddings, medido por el prober) y a qué
    resuelve cada tier ahora mismo. Así un consumidor no tiene que leer el README
    para descubrir de qué es capaz este gateway.
    """
    tiers = load_tiers()
    return {
        "object": "capabilities",
        "models": {
            mid: {
                "family": info.family,
                "capabilities": [c for c, ok in info.capabilities.items() if ok],
            }
            for mid, info in tiers.models.items()
        },
        # Una entrada por RUTA, no sólo `chat`. Estaba cableado a chat, y con eso
        # un consumidor que pregunta "¿qué me das para imagen?" no veía nada:
        # `fast` y `cheap` ya resuelven cadenas de imagen, pero eran invisibles
        # para quien descubre por programa en vez de leer el README. Una ruta que
        # no califica devuelve `[]`, que es información útil —significa "acá este
        # tier cae a la cadena por defecto"— y no un hueco.
        "tiers": {
            name: {
                **{route: tiers.resolve(name, route=route) for route in sorted(ROUTE_CAPABILITY)},
                "unclassified": tiers.unclassified(name),
            }
            for name in tiers.policies
        },
        # Qué rutas existen y qué capacidad exige cada una. Sin esto, un sistema
        # tiene que adivinar que `/v1/images/edits` se llama `image_edit` por
        # dentro para interpretar el bloque de arriba.
        "routes": {
            route: {"requires": cap, "endpoint": _ENDPOINT_BY_ROUTE.get(route)}
            for route, cap in sorted(ROUTE_CAPABILITY.items())
        },
        "evaluation": _evaluation_catalog(request),
    }


def _evaluation_catalog(request: Request) -> dict[str, Any]:
    """Los modelos de decisión (Jev, Clef) y a dónde se les pide.

    Van aparte y NO en `/v1/models` a propósito: ese catálogo se lee como
    "modelos para chat", y un consumidor que encontró `clef` ahí lo pidió por
    `/v1/chat/completions` y recibió `unknown provider`. Estos sólo hablan
    `/v1/evaluate` (o `/typesafe/v1/systemone`, para el SDK de TypeSafe).
    """
    from src.modules.evaluation.registry import ALIASES, EvaluatorRegistry

    registry = getattr(request.app.state, "evaluators", None) or EvaluatorRegistry()
    chain = load_routing().routes.get("evaluate", ())
    named = dict.fromkeys([*chain, *ALIASES.values()])
    return {
        "endpoint": "POST /v1/evaluate",
        "typesafe_endpoint": "POST /typesafe/v1/systemone",
        # La cadena por defecto, en orden: lo que responde si no se pide modelo.
        "chain": list(chain),
        "models": {
            model: {"available": registry.resolve(model) is not None}
            for model in named
        },
        "aliases": dict(ALIASES),
    }


def _json_schema_of(response_format: dict[str, Any] | None) -> tuple[dict[str, Any], str] | None:
    """`(schema, nombre)` si la petición pide salida estructurada."""
    if not response_format or response_format.get("type") != "json_schema":
        return None
    spec = response_format.get("json_schema") or {}
    schema = spec.get("schema")
    if not isinstance(schema, dict):
        return None
    return schema, str(spec.get("name") or "Respuesta")


def _routing(request: Request) -> tuple[RoutingTable, CircuitBreaker]:
    """Tabla de rutas y breaker, respetando `X-Proxima-No-Fallback`.

    Para qué la cabecera: la cadena de `chat` termina en un modelo local
    pequeño, que como red de seguridad está bien para una respuesta suelta pero
    es mal candidato para un bucle agéntico — produciría muchos turnos de ruido
    caro en vez de fallar rápido. Un cliente que prefiere el error explícito lo
    pide con esta cabecera.

    Se implementa vaciando `fallback_on`, no la cadena: los circuitos abiertos
    se siguen respetando, que es protección y no elección de modelo.
    """
    table = load_routing()
    if request.headers.get("X-Proxima-No-Fallback"):
        # single_candidate recorta la cadena a 1: cubre TANTO el salto tras error
        # (fallback_on vacío) COMO el salto por circuito abierto (no hay segundo
        # candidato al que saltar). Sin esto, un circuito abierto degradaba a un
        # modelo más débil pese a la cabecera.
        table = replace(table, fallback_on=frozenset(), single_candidate=True)
    return table, CircuitBreaker(table.breaker)


def _candidates(request: Request, table: RoutingTable, route: str, model: str | None) -> list[str]:
    """Cadena de candidatos para esta petición, ya ordenada.

    Si el cliente pidió un tier (`cheap`/`fast`/`smart`), la cadena sale de la
    política sobre el mapa de capacidades. Si el tier no tiene modelos para esta
    ruta —p. ej. `cheap` en websearch cuando el prober no sondeó websearch—, se
    cae a la cadena normal de la ruta en vez de fallar: la intención del cliente
    se respeta hasta donde el mapa alcanza.

    `X-Proxima-No-Fallback` recorta a 1 igual que en el resto.
    """
    tiers = load_tiers()
    if model and tiers.is_tier(model):
        chain = tiers.resolve(model, route=route)
        if chain:
            single = bool(request.headers.get("X-Proxima-No-Fallback"))
            chain = chain[:1] if single else chain
            # Un tier ya es un orden elegido (costo, latencia, calidad): las
            # cuentas sólo se reparten cada modelo, no lo reordenan.
            return _by_account(chain, pinned=len(chain))
        log.info("tier.empty_fallback", tier=model, route=route)
        return _by_account(table.candidates(route), pinned=0)
    chain = table.candidates(route, _requested_model(request, table, route, model))
    # Un modelo pedido por nombre va primero; el resto, estricto por cuenta.
    return _by_account(chain, pinned=1 if model else 0)


def _by_account(chain: list[str], *, pinned: int) -> list[str]:
    """Reparte la cadena entre las cuentas de CLIProxyAPI según `accounts.yaml`.

    Sin snapshot de cuentas (gestión sin configurar o caída) la cadena queda
    igual: se pierde el orden de cuentas, no el servicio.
    """
    from src.modules.accounts.config import load_accounts
    from src.modules.accounts.registry import current_snapshot, expand

    return expand(chain, current_snapshot(), load_accounts(), pinned=pinned)


def _requested_model(
    request: Request, table: RoutingTable, route: str, model: str | None
) -> str | None:
    """Qué modelo encabeza la cadena.

    Si el cliente nombró uno, ese. Si no y la ruta tiene cadena, la cadena
    manda. Si tampoco hay cadena, el default de settings — así una ruta sin
    configurar sigue respondiendo en vez de fallar por config faltante.
    """
    if model:
        return model
    if table.candidates(route):
        return None
    return request.app.state.settings.cliproxy_default_model


def _annotate_routing(obs: Observation, result: RouteResult[Any]) -> None:
    """Deja el rastro del fallback en la observación.

    `requested_model` se queda con lo que se pidió y `response_model` con lo que
    contestó: si difieren, hubo fallback, y eso es justo lo que uno quiere poder
    consultar después.
    """
    obs.meta["routing"] = [{"model": a.model, "outcome": a.outcome} for a in result.attempts]
    if result.fell_back:
        obs.meta["fell_back_from"] = result.first_choice


def _client_id_of(request: Request) -> str | None:
    """Quién llama, derivado de la clave que usó.

    La cabecera `X-Proxima-Client` la escribe cualquiera, así que sirve para
    etiquetar pero no para atribuir. El middleware deja el id derivado de la API
    key en el contexto de la petición; ese es el que vale para el histórico.
    """
    return getattr(request.state, "client_id", None) or request.headers.get("X-Proxima-Client")


def _project_of(request: Request) -> str:
    """Qué sistema llama. OBLIGATORIO, y por eso levanta en vez de inventar.

    Antes caía a un `default` cuando faltaba, y ahí murió la contabilidad: el
    97,8 % de 3.386 peticiones reales terminó en ese balde, así que "quién gastó
    más" no se podía responder. Un default silencioso es peor que un error —
    parece que el dato existe.

    `LLM_REQUIRE_PROJECT=false` desactiva la exigencia y vuelve al default, como
    salida de emergencia si algún consumidor no se puede actualizar a tiempo. Es
    un env var para que sea una decisión de operación, no un despliegue.
    """
    settings = request.app.state.settings
    raw = request.headers.get(project_header.HEADER)

    if not getattr(settings, "llm_require_project", True):
        return raw.strip() if raw and raw.strip() else settings.llm_default_project

    try:
        return project_header.validate(raw)
    except project_header.InvalidProject as exc:
        # El client_id se registra porque es lo único que identifica al infractor
        # cuando justamente falta el proyecto: sin eso, "alguien no manda la
        # cabecera" no se puede accionar.
        log.warning(
            "project.rejected",
            client_id=getattr(request.state, "client_id", None),
            path=request.url.path,
            reason=str(exc)[:200],
        )
        metrics.llm_project_rejected_total.labels(
            client=str(getattr(request.state, "client_id", None) or "desconocido")
        ).inc()
        raise


async def _structured(
    request: Request,
    body: ChatCompletionRequest,
    model: str,
    schema: dict[str, Any],
    name: str,
    obs: Observation,
) -> Any:
    """Salida estructurada con cache y guard.

    El cache va **antes** del guard a propósito: un acierto ahorra la llamada y,
    con ella, las reparaciones que esa llamada podría haber necesitado.
    """
    resolved = _resolve(_backends(request), model)
    settings = request.app.state.settings
    project = _project_of(request)

    use_cache = settings.llm_cache_enabled and not request.headers.get("X-Proxima-No-Cache")
    key = None
    family = await resolved.backend.family_of(resolved.model)
    obs.family = str(family)
    obs.meta["backend"] = resolved.backend.name
    if use_cache:
        key = llm_cache.derive_key(
            project=project,
            route="structured",
            family=str(family),
            payload={"messages": body.messages, "schema": schema, "max_tokens": body.max_tokens},
        )
        if (cached := await llm_cache.get(key)) is not None:
            cached["proxima"] = {**cached.get("proxima", {}), "cache": llm_cache.HIT}
            # Un acierto de cache no consumió tokens ni costó nada: se registra
            # con contadores en cero para que no infle el gasto del proyecto.
            obs.cache = llm_cache.HIT
            obs.succeeded(model=cached.get("model"))
            return cached

    async def chat(messages, *, model, max_tokens, response_format=None):
        result = await resolved.backend.chat(
            messages,
            model=resolved.model,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        return result.text, result.prompt_tokens, result.completion_tokens

    try:
        guarded = await call_with_guard(
            chat,
            messages=body.messages,
            schema=schema,
            name=name,
            model=model,
            max_tokens=body.max_tokens,
        )
    except InvalidStructuredOutput as exc:
        obs.attempts = [
            AttemptRecord(
                number=a.number,
                outcome=a.outcome,
                model=model,
                duration_s=a.duration_s,
                prompt_tokens=a.prompt_tokens,
                completion_tokens=a.completion_tokens,
                error=a.error,
            )
            for a in exc.attempts
        ]
        obs.prompt_tokens = sum(a.prompt_tokens for a in exc.attempts)
        obs.completion_tokens = sum(a.completion_tokens for a in exc.attempts)
        obs.failed(
            kind="invalid_structured_output",
            message=exc.message,
            retryable=False,
            outcome="invalid_output",
        )
        # 422 y no 502: el upstream respondió, lo que no cumple es el contenido.
        # Reintentar igual no cambia nada; hay que cambiar el prompt o el schema.
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": exc.message,
                    "type": "invalid_structured_output",
                    "retryable": False,
                    "attempts": [
                        {"number": a.number, "outcome": a.outcome, "error": a.error}
                        for a in exc.attempts
                    ],
                }
            },
        )

    obs.attempts = [
        AttemptRecord(
            number=a.number,
            outcome=a.outcome,
            model=guarded.model,
            duration_s=a.duration_s,
            prompt_tokens=a.prompt_tokens,
            completion_tokens=a.completion_tokens,
            error=a.error,
        )
        for a in guarded.attempts
    ]
    obs.prompt_tokens = guarded.prompt_tokens
    obs.completion_tokens = guarded.completion_tokens
    obs.cache = llm_cache.MISS if use_cache else llm_cache.DISABLED
    obs.succeeded(model=guarded.model)

    payload = {
        "object": "chat.completion",
        "model": guarded.model,
        "choices": [
            {
                "index": 0,
                # Contenido como texto JSON, que es lo que hace OpenAI. El objeto
                # ya validado va aparte para no obligar a re-parsearlo.
                "message": {
                    "role": "assistant",
                    "content": json.dumps(guarded.value, ensure_ascii=False),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": guarded.prompt_tokens,
            "completion_tokens": guarded.completion_tokens,
            "total_tokens": guarded.prompt_tokens + guarded.completion_tokens,
        },
        "proxima": {
            "parsed": guarded.value,
            "repairs": guarded.repairs,
            "cache": llm_cache.MISS if use_cache else llm_cache.DISABLED,
        },
    }

    if key is not None:
        await llm_cache.set(key, payload, settings.llm_cache_ttl_s)
    return payload


def _usage_from_chunk(raw: bytes, state: dict[str, Any]) -> None:
    """Mira los chunks al pasar para contabilizar, sin tocarlos.

    El `usage` llega en el último chunk gracias a `stream_options.include_usage`.
    Sin esto, una petición en streaming no aparecería en el reporte de costos —
    un agujero que crece justo con los clientes que más consumen.
    """
    for line in raw.split(b"\n"):
        if not line.startswith(b"data: "):
            continue
        payload = line[6:].strip()
        if not payload or payload == b"[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        if model := chunk.get("model"):
            state["model"] = model
        if usage := chunk.get("usage"):
            state["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
            state["completion_tokens"] = int(usage.get("completion_tokens") or 0)
        # Lo que se va respondiendo, para la traza (`trace_content_enabled`).
        # Barato: es concatenar strings que ya pasan por acá.
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                state.setdefault("text", []).append(delta["content"])
            for call in delta.get("tool_calls") or []:
                calls = state.setdefault("tool_calls", {})
                slot = calls.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                fn = call.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""


async def _stream_guarded(
    request: Request,
    body: ChatCompletionRequest,
    obs: Observation,
    structured: tuple[dict[str, Any], str] | None,
    websearch: bool,
) -> Any:
    """Rechaza lo que no se puede servir por SSE, y delega el resto.

    Las dos negativas se responden **antes** de abrir nada, así que aquí sí se
    puede usar `observe` de la forma normal.
    """
    if structured:
        # Pedir las dos cosas es contradictorio: no se puede validar contra un
        # schema lo que aún no terminó de llegar. Mejor un 400 claro que
        # ignorar una de las dos en silencio.
        async with observe(obs):
            obs.failed(
                kind="invalid_request",
                message="`stream` y `response_format` son incompatibles",
                retryable=False,
                outcome="invalid_request",
            )
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": (
                            "`stream` y `response_format` son incompatibles: la salida "
                            "estructurada se valida entera, no por trozos"
                        ),
                        "type": "invalid_request",
                        "retryable": False,
                    }
                },
            )

    if websearch:
        async with observe(obs):
            obs.failed(
                kind="unsupported_capability",
                message="la búsqueda web no se sirve en streaming",
                retryable=False,
                outcome="unsupported_capability",
            )
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "message": (
                            "la búsqueda web usa superficies que no emiten SSE; pídela sin `stream`"
                        ),
                        "type": "unsupported_capability",
                        "retryable": False,
                    }
                },
            )

    return await _stream_completions(request, body, obs)


async def _stream_completions(
    request: Request, body: ChatCompletionRequest, obs: Observation
) -> Any:
    """Streaming SSE, con fallback sólo hasta el primer byte.

    Tres cosas no se pueden hacer sobre un stream, y por eso este camino es más
    estrecho que el normal:

    - **Fallback a mitad no existe.** Una vez enviada la cabecera 200 y el
      primer chunk, cambiar de modelo produciría una respuesta cosida de dos
      modelos distintos. Se prueba la cadena mientras se abre el stream; a
      partir del primer byte, lo que salga sale.
    - **El guard no aplica.** No se puede validar contra un schema lo que aún
      no ha terminado de llegar; pedir las dos cosas se rechaza con 400 en vez
      de ignorar una en silencio.
    - **El cache no participa.** Guardar exigiría acumular la respuesta entera,
      que es lo contrario de lo que pidió el cliente.
    """
    registry = _backends(request)
    table, breaker = _routing(request)
    candidates = _candidates(request, table, "chat", body.model)
    tools = _function_tools(body.tools)

    # El `observe` entra en ESTE stack, no en el del endpoint: si se cerrara al
    # devolver la respuesta —que es lo que pasa con un `async with` en el
    # endpoint— se registraría la petición antes de que fluyera un solo byte, y
    # todo streaming quedaría con cero tokens y cero costo.
    stack = AsyncExitStack()
    await stack.enter_async_context(observe(obs))
    chunks = None
    served_by = None
    last_error: Exception | None = None
    # Cada modelo probado deja aquí su rastro: saltado por circuito abierto, o
    # fallado con su error. Antes el streaming sólo anotaba `fell_back_from`, así
    # que los fallos que abrían el circuito —el motivo real de una degradación—
    # no quedaban en ningún lado. Ahora el fallback en streaming tampoco es
    # silencioso.
    attempts: list[AttemptRecord] = []

    for index, model in enumerate(candidates, start=1):
        if await breaker.is_open(model):
            attempts.append(AttemptRecord(number=index, outcome="skipped_open", model=model))
            log.info("routing.skipped_open", route="chat", model=model, streaming=True)
            continue
        started = time.monotonic()
        try:
            resolved = _resolve(registry, model)
            obs.family = str(await resolved.backend.family_of(resolved.model))
            obs.meta["backend"] = resolved.backend.name
            chunks = await stack.enter_async_context(
                resolved.backend.stream_chat(
                    body.messages,
                    model=resolved.model,
                    max_tokens=body.max_tokens,
                    tools=tools,
                    tool_choice=body.tool_choice,
                )
            )
            served_by = model
            attempts.append(AttemptRecord(number=index, outcome="ok", model=model))
            break
        except Exception as exc:  # noqa: BLE001 — se clasifica abajo
            last_error = exc
            kind = routing_errors.kind_of(exc)
            attempts.append(
                AttemptRecord(
                    number=index,
                    outcome=kind,
                    model=model,
                    duration_s=time.monotonic() - started,
                    error=str(exc)[:300],
                )
            )
            await breaker.record_failure(model)
            log.warning("routing.stream_failed", route="chat", model=model, kind=kind)
            if not table.should_fallback(kind):
                break

    # El rastro se publica pase lo que pase: también cuando toda la cadena falla.
    obs.attempts = attempts
    obs.meta["routing"] = [{"model": a.model, "outcome": a.outcome} for a in attempts]

    if chunks is None:
        await stack.aclose()
        if last_error is not None:
            obs.failed(**_failure_fields(last_error))
            return _error_response(last_error)
        obs.failed(
            kind="no_candidates",
            message="ningún modelo disponible para streaming",
            retryable=True,
            outcome="upstream_error",
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": "ningún modelo disponible",
                    "type": "no_candidates",
                    "retryable": True,
                }
            },
        )

    await breaker.record_success(served_by)
    obs.meta["streaming"] = True
    if served_by != candidates[0]:
        obs.meta["fell_back_from"] = candidates[0]

    state: dict[str, Any] = {"model": served_by, "prompt_tokens": 0, "completion_tokens": 0}

    async def relay():
        try:
            async for raw in chunks:
                _usage_from_chunk(raw, state)
                yield raw
        finally:
            # El ORDEN importa: primero se llena la observación, después se
            # cierra el stack — que es quien la publica. Al revés se registra
            # una petición vacía y todo streaming aparece con cero tokens.
            #
            # Corre también si el cliente corta a mitad: un agente que abandona
            # el turno igual consumió tokens, y deben quedar contabilizados.
            obs.prompt_tokens = state["prompt_tokens"]
            obs.completion_tokens = state["completion_tokens"]
            obs.trace_output = {
                "content": "".join(state.get("text", [])),
                "tool_calls": list(state.get("tool_calls", {}).values()),
            }
            # El intento que respondió lleva sus tokens, para que la fila de
            # `llm_attempts` cuadre con la de `llm_requests`.
            for attempt in obs.attempts:
                if attempt.outcome == "ok":
                    attempt.prompt_tokens = state["prompt_tokens"]
                    attempt.completion_tokens = state["completion_tokens"]
            obs.succeeded(model=state["model"])
            await stack.aclose()

    return StreamingResponse(
        relay(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Proxima-Served-By": served_by,
        },
    )


@router.post("/v1/chat/completions", summary="Chat (con o sin búsqueda web)")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Any:
    registry = _backends(request)
    table, breaker = _routing(request)
    structured = _json_schema_of(body.response_format)
    websearch = _wants_websearch(body.tools)
    # La ruta la decide la FORMA de la petición... salvo que el modelo pedido sea
    # de imagen. Ese caso hay que atraparlo acá o la petición cae en la cadena de
    # chat, que es toda de texto: medido, pedir `gemini-3.1-flash-image` por este
    # endpoint terminaba respondiendo `gemini-3-flash` con un "soy un modelo de
    # texto, no puedo generar imágenes" y una lista de sugerencias para ir a
    # usar otra herramienta. Un fallback sólo sirve si el sustituto puede hacer
    # el trabajo; degradar imagen a texto es devolver algo que no se pidió.
    genera_imagen = bool(body.model) and body.model in table.image_models()
    allow_web_img = _allow_web_images(request)
    route = (
        "image"
        if genera_imagen
        else ("structured" if structured else ("websearch" if websearch else "chat"))
    )
    cands = _candidates(request, table, route, body.model)

    obs = Observation(
        project=_project_of(request),
        route=route,
        requested_model=body.model or (cands or ["?"])[0],
        client_id=_client_id_of(request),
    )

    if genera_imagen and body.stream:
        # Una imagen no se entrega por partes: llega entera o no llega. Antes
        # esto caía al streaming de chat, o sea a la cadena de texto, con el
        # mismo final equivocado. Un 400 explícito es peor experiencia que
        # funcionar, pero mejor que una respuesta que parece buena y no lo es.
        obs.failed(
            kind="invalid_request",
            message="la generación de imagen no admite streaming",
            retryable=False,
            outcome="invalid_request",
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": (
                        f"el modelo {body.model!r} genera imágenes y eso no se puede "
                        "transmitir por streaming: repetí la petición con "
                        "`stream: false`, o usá POST /v1/images/generations"
                    ),
                    "type": "invalid_request",
                    "retryable": False,
                }
            },
        )

    obs.trace_input = {"messages": body.messages, "tools": body.tools} if body.tools else body.messages

    if body.stream:
        return await _stream_guarded(request, body, obs, structured, websearch)

    async with observe(obs):
        if structured:
            schema, name = structured

            async def attempt_structured(model: str) -> Any:
                return await _structured(request, body, model, schema, name, obs)

            call = attempt_structured
        else:

            async def attempt_chat(model: str) -> Any:
                resolved = _resolve(registry, model)
                obs.family = str(await resolved.backend.family_of(resolved.model))
                obs.meta["backend"] = resolved.backend.name
                if websearch:
                    return await resolved.backend.search(
                        body.messages, model=resolved.model, max_tokens=body.max_tokens
                    )
                return await resolved.backend.chat(
                    body.messages,
                    model=resolved.model,
                    max_tokens=body.max_tokens,
                    tools=_function_tools(body.tools),
                    tool_choice=body.tool_choice,
                )

            call = attempt_chat

        if genera_imagen:
            # El prompt de una petición de imagen es el texto del último turno
            # del usuario; el resto de la conversación no aporta nada a una
            # generación y `backend.image` sólo acepta un string.
            prompt = _last_user_text(body.messages)

            async def attempt_image(model: str) -> Any:
                resolved = _resolve(registry, model)
                obs.family = str(await resolved.backend.family_of(resolved.model))
                obs.meta["backend"] = resolved.backend.name
                result = await resolved.backend.image(prompt, model=resolved.model)
                # Misma política que `/v1/images/generations`: por esta puerta
                # se pide una imagen igual, y una foto de un tercero no deja de
                # serlo porque el endpoint sea el de chat.
                _exigir_generadas(result, allow_web=allow_web_img)
                return result

            call = attempt_image

        try:
            routed = await run_with_fallback(
                call,
                route=route,
                table=table,
                breaker=breaker,
                candidates=cands,
                breaker_scopes=_breaker_scopes(allow_web=allow_web_img) if genera_imagen else (),
            )
        except NoCandidatesError as exc:
            obs.failed(
                kind="no_candidates",
                message=str(exc),
                retryable=True,
                outcome="upstream_error",
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {"message": str(exc), "type": "no_candidates", "retryable": True}
                },
            )
        except ValueError as exc:
            # `websearch_request` no conoce una ruta para ese modelo. Es un error
            # de la petición, no del upstream: reintentar igual no arregla nada.
            obs.failed(
                kind="invalid_request",
                message=str(exc),
                retryable=False,
                outcome="invalid_request",
            )
            return JSONResponse(
                status_code=400,
                content={
                    "error": {"message": str(exc), "type": "invalid_request", "retryable": False}
                },
            )
        except Exception as exc:  # noqa: BLE001 — toda la cadena falló
            obs.failed(**_failure_fields(exc))
            # Deja constancia de que se agotó la cadena, no un modelo suelto.
            obs.meta["routing_exhausted"] = True
            return _error_response(exc)

        _annotate_routing(obs, routed)

        if structured:
            # `_structured` ya llenó la observación y devolvió el cuerpo listo.
            obs.trace_output = _first_message(routed.value)
            return routed.value

        result = routed.value
        obs.prompt_tokens = result.prompt_tokens
        obs.completion_tokens = result.completion_tokens
        obs.searched = result.searched
        obs.succeeded(model=result.model)

        payload = to_openai_chat_completion(result)
        obs.trace_output = _first_message(payload)
        if routed.fell_back:
            # El fallback nunca es silencioso: quien llamó pidió un modelo y le
            # respondió otro, y tiene derecho a enterarse sin leer los logs.
            payload["proxima"] = {
                **payload.get("proxima", {}),
                "fell_back_from": routed.first_choice,
                "served_by": routed.model,
            }
        return payload


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """El prompt de imagen: el texto del último turno del usuario.

    `content` puede venir como string o como lista de bloques (el formato
    multimodal de OpenAI); se juntan sólo los bloques de texto. Si no hay ningún
    turno de usuario se cae al último mensaje, que es mejor que mandar vacío y
    recibir una imagen de nada.
    """
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            partes = [
                str(b.get("text") or "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if texto := " ".join(p for p in partes if p).strip():
                return texto
    return str((messages or [{}])[-1].get("content") or "").strip()


# Cabecera con la que un cliente acepta recibir imágenes que NO generó el
# modelo, sino que la app web de Gemini encontró buscando en internet.
#
# Es opt-in y no un default por una razón concreta: sin ella, una respuesta de
# sólo imágenes web valía 200 y la cadena no saltaba a `gpt-image-2`, así que
# quien no supiera del asunto publicaba fotos de terceros creyéndolas propias.
# Etiquetarlas sin cambiar el default habría arreglado sólo al cliente que lee
# la etiqueta — y el que más lo necesita es justamente el que no sabe que
# existe. Con esto, lo seguro es lo que pasa si no hacés nada.
ALLOW_WEB_IMAGES_HEADER = "X-Proxima-Allow-Web-Images"


def _allow_web_images(request: Request) -> bool:
    return bool(request.headers.get(ALLOW_WEB_IMAGES_HEADER))


def _breaker_scopes(*, allow_web: bool) -> tuple[str, ...]:
    """Qué capacidad necesita esta petición para que un modelo le sirva.

    Quien exige imágenes generadas se saltea un modelo con la GENERACIÓN
    apagada, aunque el modelo esté vivo. Quien acepta imágenes de la web no:
    para él ese modelo sigue siendo un candidato válido — y es justo el estado
    en que la búsqueda es lo único que responde.
    """
    return () if allow_web else (SCOPE_GENERATION,)


def _exigir_generadas(result: Any, *, allow_web: bool) -> None:
    """Falla si la ruta de imagen no trajo ni una imagen GENERADA.

    Vive en el router y no en el backend porque es política, y la política
    necesita ver la petición: el backend informa qué llegó, acá se decide si
    eso cumple lo que el cliente pidió.

    Se levanta reintentable a propósito: así `run_with_fallback` lo trata como
    un fallo del candidato y prueba el siguiente de la cadena — que es el
    comportamiento correcto cuando la app web de Gemini contesta con fotos de
    la web porque agotó su cuota de generación.
    """
    if allow_web or not result.images:
        # Sin imágenes no hay nada que juzgar: `_require_images` en el backend
        # ya levantó, o el backend no produce imágenes de la web en absoluto.
        return
    if result.generated_images:
        return

    origenes = result.web_images
    dominios = ", ".join(sorted({_host_of(o.source_url) for _, o in origenes if o.source_url}))
    raise CliproxyRetryableError(
        f"el modelo no generó ninguna imagen: devolvió {len(origenes)} de una búsqueda "
        f"web{f' ({dominios})' if dominios else ''}, que son fotografías de terceros y no "
        f"obra del modelo. Para recibirlas igualmente, mandá la cabecera "
        f"{ALLOW_WEB_IMAGES_HEADER}: 1",
        status_code=503,
    )


def _host_of(url: str | None) -> str:
    from urllib.parse import urlparse

    try:
        return urlparse(url or "").netloc or "?"
    except ValueError:
        return "?"


def _image_item(data_uri: str, response_format: str, origin: Any = None) -> dict[str, Any]:
    """Un item de imagen en la forma que pidió el cliente.

    Internamente la imagen viaja como data-URI (`data:image/png;base64,XXXX`).
    Para `b64_json` se devuelve el base64 pelado —sin la cabecera `data:...,`—,
    que es lo que espera el contrato de OpenAI; para `url`, el data-URI entero.

    La procedencia va en claves `proxima_*`, fuera del contrato de OpenAI: un
    cliente que sólo habla OpenAI las ignora, y el que las conoce puede separar
    lo generado de lo encontrado sin adivinar. Antes las dos cosas salían
    idénticas y era imposible tratarlas distinto.
    """
    item: dict[str, Any] = (
        {"url": data_uri} if response_format == "url" else {"b64_json": _b64_of(data_uri)}
    )
    if origin is not None:
        item["proxima_origin"] = origin.origin
        if not origin.is_generated:
            # Sólo en las de la web, y es lo que permite auditar de dónde salió
            # y filtrarla por dominio o por tamaño antes de publicarla.
            item["proxima_source_url"] = origin.source_url
            item["proxima_title"] = origin.title
            item["proxima_alt"] = origin.alt
    return item


def _first_message(payload: Any) -> Any:
    """El mensaje de la respuesta, para la traza. Sin él, el cuerpo entero."""
    if isinstance(payload, dict):
        choices = payload.get("choices") or []
        if choices and isinstance(choices[0], dict) and "message" in choices[0]:
            return choices[0]["message"]
    return payload


def _b64_of(data_uri: str) -> str:
    _, _, b64 = data_uri.partition(",")
    return b64 or data_uri


@router.post("/v1/images/generations", summary="Generación de imagen")
async def images_generations(request: Request, body: ImageRequest) -> Any:
    """Devuelve siempre data URIs en `data[].url`.

    Las dos vías de arriba entregan cosas distintas — base64 pelado en un caso,
    data URI dentro del mensaje de chat en el otro — y normalizar acá evita que
    cada consumidor tenga que saber cuál le tocó.
    """
    registry = _backends(request)
    table, breaker = _routing(request)
    cands = _candidates(request, table, "image", body.model)
    obs = Observation(
        project=_project_of(request),
        route="image",
        requested_model=body.model or (cands or ["?"])[0],
        client_id=_client_id_of(request),
    )
    # Sólo el pedido: la imagen resultante no entra en una traza.
    obs.trace_input = {"prompt": body.prompt, "size": body.size, "quality": body.quality}

    async with observe(obs):

        allow_web = _allow_web_images(request)

        async def attempt(model: str) -> Any:
            resolved = _resolve(registry, model)
            obs.family = str(await resolved.backend.family_of(resolved.model))
            obs.meta["backend"] = resolved.backend.name
            result = await resolved.backend.image(
                body.prompt, model=resolved.model, size=body.size, quality=body.quality
            )
            _exigir_generadas(result, allow_web=allow_web)
            return result

        try:
            routed = await run_with_fallback(
                attempt,
                route="image",
                table=table,
                breaker=breaker,
                candidates=cands,
                breaker_scopes=_breaker_scopes(allow_web=allow_web),
            )
        except NoCandidatesError as exc:
            obs.failed(
                kind="no_candidates", message=str(exc), retryable=True, outcome="upstream_error"
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {"message": str(exc), "type": "no_candidates", "retryable": True}
                },
            )
        except Exception as exc:  # noqa: BLE001 — toda la cadena falló
            obs.failed(**_failure_fields(exc))
            obs.meta["routing_exhausted"] = True
            return _error_response(exc)

        _annotate_routing(obs, routed)
        result = routed.value

        obs.prompt_tokens = result.prompt_tokens
        obs.completion_tokens = result.completion_tokens
        # La imagen se tarifa por unidad, no por token.
        obs.image_count = len(result.images)
        obs.succeeded(model=result.model)

        # Contrato OpenAI: con response_format="b64_json" la imagen va en
        # `data[].b64_json` (base64 pelado, sin cabecera data:); con "url", en
        # `data[].url`. El default de OpenAI es b64_json. Antes se devolvía
        # siempre `url` con un data-URI, ignorando el campo — un cliente que
        # pedía b64_json recibía otra cosa.
        return {
            "created": 0,
            "model": result.model,
            "data": [
                _image_item(url, body.response_format, result.origin_at(i))
                for i, url in enumerate(result.images)
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }


@router.post("/v1/images/edits", summary="Edición de imagen (image-to-image)")
async def images_edits(
    request: Request,
    image: Annotated[list[UploadFile], File(description="Foto(s) de entrada")],
    prompt: Annotated[str, Form()],
    model: Annotated[str | None, Form()] = None,
    size: Annotated[str | None, Form()] = None,
    quality: Annotated[str | None, Form()] = None,
    response_format: Annotated[str, Form()] = "b64_json",
) -> Any:
    """Recontextualiza una foto real en vez de inventar desde cero.

    Es la mitad que faltaba del plano de imagen. Para un catálogo de ecommerce
    las dos cosas son distintas y ninguna reemplaza a la otra: generar sirve
    cuando el producto no existe todavía; editar es lo único que preserva la
    identidad del producto que ya se fotografió.

    Multipart y no JSON porque el contrato es el de OpenAI y ahí la imagen sube
    como archivo. La foto puede repetirse (`image[]`) para dar varias
    referencias a la vez.

    Ojo con `size`: viaja al upstream pero no se cumple, y mandarlo empeora el
    resultado. Medido con `gpt-image-2`: sin `size` la salida hereda la
    proporción de la foto de entrada (1254x1254 → 1254x1254); pidiendo
    `1024x1024` sobre esa misma foto salió 1402x1122. Lo sano es omitirlo y
    recortar después si hace falta una proporción exacta.
    """
    registry = _backends(request)
    table, breaker = _routing(request)
    cands = _candidates(request, table, "image_edit", model)

    inputs = [
        InputImage(
            content=await item.read(),
            filename=item.filename or "image.png",
            content_type=item.content_type or "image/png",
        )
        for item in image
    ]

    obs = Observation(
        project=_project_of(request),
        route="image_edit",
        requested_model=model or (cands or ["?"])[0],
        client_id=_client_id_of(request),
    )
    obs.trace_input = {"prompt": prompt, "images": len(inputs), "size": size, "quality": quality}

    allow_web = _allow_web_images(request)

    async with observe(obs):

        async def attempt(candidate: str) -> Any:
            resolved = _resolve(registry, candidate)
            obs.family = str(await resolved.backend.family_of(resolved.model))
            obs.meta["backend"] = resolved.backend.name
            result = await resolved.backend.image_edit(
                prompt, images=inputs, model=resolved.model, size=size, quality=quality
            )
            _exigir_generadas(result, allow_web=allow_web)
            return result

        try:
            routed = await run_with_fallback(
                attempt,
                route="image_edit",
                table=table,
                breaker=breaker,
                candidates=cands,
                breaker_scopes=_breaker_scopes(allow_web=allow_web),
            )
        except NoCandidatesError as exc:
            obs.failed(
                kind="no_candidates", message=str(exc), retryable=True, outcome="upstream_error"
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {"message": str(exc), "type": "no_candidates", "retryable": True}
                },
            )
        except Exception as exc:  # noqa: BLE001 — toda la cadena falló
            obs.failed(**_failure_fields(exc))
            obs.meta["routing_exhausted"] = True
            return _error_response(exc)

        _annotate_routing(obs, routed)
        result = routed.value

        obs.prompt_tokens = result.prompt_tokens
        obs.completion_tokens = result.completion_tokens
        obs.image_count = len(result.images)
        obs.meta["input_images"] = len(inputs)
        obs.succeeded(model=result.model)

        return {
            "created": 0,
            "model": result.model,
            "data": [
                _image_item(url, response_format, result.origin_at(i))
                for i, url in enumerate(result.images)
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }


@router.post("/v1/embeddings", summary="Embeddings")
async def embeddings(request: Request, body: EmbeddingsRequest) -> Any:
    """Vectores para búsqueda semántica y RAG.

    Los sirve el backend local: CLIProxyAPI no expone esta superficie, y calcular
    embeddings en la máquina no consume cuota de ninguna suscripción — que
    importa cuando un solo reindexado son decenas de miles de llamadas.
    """
    registry = _backends(request)
    table, breaker = _routing(request)
    cands = _candidates(request, table, "embeddings", body.model)
    texts = [body.input] if isinstance(body.input, str) else list(body.input)

    obs = Observation(
        project=_project_of(request),
        route="embeddings",
        requested_model=body.model or (cands or ["?"])[0],
        client_id=_client_id_of(request),
    )
    # Los vectores de salida no le sirven a un eval; el texto de entrada sí.
    obs.trace_input = texts

    async with observe(obs):
        if not texts:
            obs.failed(
                kind="invalid_request",
                message="`input` no puede estar vacío",
                retryable=False,
                outcome="invalid_request",
            )
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "`input` no puede estar vacío",
                        "type": "invalid_request",
                        "retryable": False,
                    }
                },
            )

        async def attempt(model: str) -> Any:
            resolved = _resolve(registry, model)
            obs.family = str(await resolved.backend.family_of(resolved.model))
            obs.meta["backend"] = resolved.backend.name
            return await resolved.backend.embed(texts, model=resolved.model)

        try:
            routed = await run_with_fallback(
                attempt,
                route="embeddings",
                table=table,
                breaker=breaker,
                candidates=cands,
            )
        except NoCandidatesError as exc:
            obs.failed(
                kind="no_candidates", message=str(exc), retryable=True, outcome="upstream_error"
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {"message": str(exc), "type": "no_candidates", "retryable": True}
                },
            )
        except Exception as exc:  # noqa: BLE001 — toda la cadena falló
            obs.failed(**_failure_fields(exc))
            obs.meta["routing_exhausted"] = True
            return _error_response(exc)

        _annotate_routing(obs, routed)
        result = routed.value
        obs.prompt_tokens = result.prompt_tokens
        obs.succeeded(model=result.model)

        return {
            "object": "list",
            "model": result.model,
            "data": [
                {"object": "embedding", "index": i, "embedding": vector}
                for i, vector in enumerate(result.vectors)
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "total_tokens": result.prompt_tokens,
            },
        }
