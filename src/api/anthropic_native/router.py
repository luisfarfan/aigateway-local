"""
Claude oficial, tal cual — `/anthropic/v1/*`.

`/v1/chat/completions` habla OpenAI: sirve para que Claude entre en las cadenas de
fallback, pero esa traducción deja afuera lo que hace valiosa a la API oficial
(citas, ejecución de código, PDFs, `json_schema` garantizado, caching explícito,
batches, files). Este plano es la otra puerta: reenvía la Messages API sin
tocarla, así que el SDK oficial de Anthropic funciona cambiando sólo `base_url`:

    Anthropic(base_url="http://<gateway>/anthropic", api_key="<key del gateway>",
              default_headers={"X-Proxima-Project": "mi-proyecto"})

Lo que un proyecto gana llamando acá y no a Anthropic directo es lo mismo que en
el resto del gateway: la key de Anthropic y su workspace no salen de esta máquina,
y el gasto queda atribuido por `X-Proxima-Project` en el mismo histórico.

Sin fallback, a propósito: si pedís Claude, responde Claude o falla. Para
desborde automático usá `anthropic/<modelo>` en `/v1/chat/completions`.
"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.openai_compat.router import _authenticate, _client_id_of, _project_of
from src.modules.backends import anthropic_translate as tr
from src.modules.observability.recorder import Observation, observe

log = structlog.get_logger(__name__)

router = APIRouter(tags=["Anthropic (nativo)"], dependencies=[Depends(_authenticate)])

# Sólo la superficie de modelos. `v1/organizations/*` (Admin API) NO se reenvía:
# daría administración de la cuenta a cualquiera que tenga una key del gateway.
_ALLOWED_PREFIXES = ("v1/messages", "v1/models", "v1/files", "v1/skills")

# Cabeceras del cliente que se reenvían. Las de autenticación NO: las pone el
# backend con su propia key.
_FORWARD_REQUEST = ("anthropic-beta", "anthropic-version", "content-type", "accept")
# Cabeceras de la respuesta que le sirven al cliente (request-id, límites).
_FORWARD_RESPONSE_PREFIXES = ("anthropic-", "request-id", "retry-after", "x-should-retry")

# Una generación larga (salida de 128k) tarda minutos. El timeout del cliente
# compartido está pensado para chat; acá se ensancha, y sólo el connect es corto.
_TIMEOUT = httpx.Timeout(900.0, connect=10.0)


def _error(status: int, kind: str, message: str) -> JSONResponse:
    """Error con la forma de Anthropic, que es la que el SDK sabe leer."""
    return JSONResponse(
        status_code=status,
        content={"type": "error", "error": {"type": kind, "message": message}},
    )


def _response_headers(upstream: httpx.Response) -> dict[str, str]:
    return {
        k: v
        for k, v in upstream.headers.items()
        if k.lower().startswith(_FORWARD_RESPONSE_PREFIXES)
    }


def _usage_of_event(event: dict[str, Any], state: dict[str, Any]) -> None:
    """Contabiliza tokens al pasar, sin tocar el flujo."""
    kind = event.get("type")
    if kind == "message_start":
        message = event.get("message") or {}
        state["model"] = message.get("model") or state.get("model")
        state["prompt_tokens"], state["completion_tokens"] = tr.usage_tokens(message.get("usage"))
    elif kind == "message_delta":
        prompt, completion = tr.usage_tokens(event.get("usage"))
        if prompt:
            state["prompt_tokens"] = prompt
        if completion:
            state["completion_tokens"] = completion


@router.api_route(
    "/anthropic/{path:path}",
    methods=["GET", "POST", "DELETE"],
    summary="Claude oficial (reenvío nativo)",
)
async def anthropic_native(path: str, request: Request) -> Any:
    registry = getattr(request.app.state, "backends", None)
    backend = getattr(registry, "anthropic", None) if registry is not None else None
    if backend is None:
        return _error(
            503,
            "api_error",
            "el backend de Anthropic no está configurado "
            "(ENABLE_BACKEND_ANTHROPIC, ANTHROPIC_API_KEY y ANTHROPIC_WORKSPACE_ID)",
        )

    clean = path.strip("/")
    if not clean.startswith(_ALLOWED_PREFIXES):
        return _error(404, "not_found_error", f"ruta no disponible en este gateway: /{clean}")

    headers = {k: v for k, v in request.headers.items() if k.lower() in _FORWARD_REQUEST}
    body = await request.body() if request.method in ("POST", "DELETE") else b""
    url = f"/{clean}" + (f"?{request.url.query}" if request.url.query else "")

    is_messages = request.method == "POST" and clean == "v1/messages"
    request_json: dict[str, Any] = {}
    if is_messages:
        try:
            request_json = json.loads(body or b"{}")
        except ValueError:
            return _error(400, "invalid_request_error", "el cuerpo no es JSON válido")

    if not is_messages:
        return await _forward_plain(backend, request.method, url, headers, body)

    model = str(request_json.get("model") or "?")
    obs = Observation(
        project=_project_of(request),
        route="anthropic_native",
        requested_model=tr.PREFIX + model,
        client_id=_client_id_of(request),
        family="anthropic",
    )
    obs.meta["backend"] = "anthropic"
    obs.trace_input = request_json.get("messages")

    if request_json.get("stream"):
        return await _forward_stream(backend, url, headers, body, obs, model)

    async with observe(obs):
        try:
            upstream = await backend.client.request(
                request.method, url, headers=headers, content=body, timeout=_TIMEOUT
            )
        except httpx.HTTPError as exc:
            obs.failed(kind="transport", message=str(exc), retryable=True, outcome="upstream_error")
            return _error(502, "api_error", f"Anthropic inalcanzable: {exc}")

        payload: dict[str, Any] = {}
        try:
            parsed = upstream.json()
            payload = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            pass

        if upstream.status_code >= 400:
            obs.failed(
                kind=str((payload.get("error") or {}).get("type") or upstream.status_code),
                message=str((payload.get("error") or {}).get("message") or upstream.text[:300]),
                retryable=upstream.status_code in (408, 429, 500, 502, 503, 504, 529),
                outcome="upstream_error",
            )
        else:
            obs.prompt_tokens, obs.completion_tokens = tr.usage_tokens(payload.get("usage"))
            obs.searched = any(
                b.get("type") == "server_tool_use" for b in payload.get("content") or []
            )
            obs.succeeded(model=tr.PREFIX + str(payload.get("model") or model))

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers=_response_headers(upstream),
    )


async def _forward_plain(
    backend: Any, method: str, url: str, headers: dict[str, str], body: bytes
) -> Response:
    """Endpoints sin contabilidad propia: modelos, count_tokens, batches, files, skills."""
    try:
        upstream = await backend.client.request(
            method, url, headers=headers, content=body or None, timeout=_TIMEOUT
        )
    except httpx.HTTPError as exc:
        return _error(502, "api_error", f"Anthropic inalcanzable: {exc}")
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
        headers=_response_headers(upstream),
    )


async def _forward_stream(
    backend: Any, url: str, headers: dict[str, str], body: bytes, obs: Observation, model: str
) -> Any:
    """SSE nativo, byte a byte. Los eventos se miran sólo para contar tokens."""
    stack = AsyncExitStack()
    await stack.enter_async_context(observe(obs))
    try:
        upstream = await stack.enter_async_context(
            backend.client.stream("POST", url, headers=headers, content=body, timeout=_TIMEOUT)
        )
    except httpx.HTTPError as exc:
        obs.failed(kind="transport", message=str(exc), retryable=True, outcome="upstream_error")
        await stack.aclose()
        return _error(502, "api_error", f"Anthropic inalcanzable: {exc}")

    if upstream.status_code >= 400:
        raw = await upstream.aread()
        try:
            error = (json.loads(raw) or {}).get("error") or {}
        except ValueError:
            error = {}
        obs.failed(
            kind=str(error.get("type") or upstream.status_code),
            message=str(error.get("message") or raw[:300]),
            retryable=upstream.status_code in (408, 429, 500, 502, 503, 504, 529),
            outcome="upstream_error",
        )
        headers_out = _response_headers(upstream)
        await stack.aclose()
        return Response(
            content=raw,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
            headers=headers_out,
        )

    obs.meta["streaming"] = True
    state: dict[str, Any] = {"model": model, "prompt_tokens": 0, "completion_tokens": 0}

    async def relay():
        try:
            buffer = b""
            async for raw in upstream.aiter_bytes():
                yield raw
                buffer += raw
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    if line.startswith(b"data:"):
                        try:
                            _usage_of_event(json.loads(line[5:].strip()), state)
                        except ValueError:
                            continue
        finally:
            # Primero se llena la observación, después se cierra el stack —que
            # es quien la publica—. También corre si el cliente corta a mitad.
            obs.prompt_tokens = state["prompt_tokens"]
            obs.completion_tokens = state["completion_tokens"]
            obs.succeeded(model=tr.PREFIX + str(state["model"]))
            await stack.aclose()

    return StreamingResponse(
        relay(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", **_response_headers(upstream)},
    )
