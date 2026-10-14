"""
Backend de la API oficial de Anthropic — Claude por key directa, sin CLIProxyAPI.

Por qué directo y no por el proxy: CLIProxyAPI traduce todo a OpenAI y de vuelta,
y en ese viaje se pierden justo las capacidades que esta key trae de serie
(citas, ejecución de código, `json_schema` garantizado, caching explícito,
thinking). Además es la vía OFICIAL: los Claude que sirve antigravity entran por
OAuth de consumo, y su ToS prohíbe el acceso por proxy.

La key es de usuario (`sk-ant-usr-…`) y no está atada a un workspace: cada
request lleva `anthropic-workspace-id`, o la API responde 400.

Su papel en las cadenas es de **desborde**: va detrás de los modelos incluidos en
suscripción, porque cada token se descuenta del saldo de la cuenta.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import structlog

from src.modules.backends import anthropic_translate as tr
from src.modules.backends.base import BackendCapabilityError
from src.modules.providers.cliproxy.errors import (
    CliproxyError,
    CliproxyTransportError,
    classify,
)
from src.modules.providers.cliproxy.families import Family
from src.modules.providers.cliproxy.translate import EmbeddingResult, LLMResult, Message

log = structlog.get_logger(__name__)

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_TIMEOUT_SECONDS = 120.0
# Con herramientas del lado del servidor (búsqueda web) Claude puede pausar el
# turno (`pause_turn`) y pedir que se le devuelva para seguir. Tope de vueltas.
MAX_PAUSE_TURNS = 3
WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}


def _upstream_error(response: httpx.Response, payload: Any, *, path: str) -> CliproxyError:
    """Error de Anthropic → la jerarquía que el routing ya entiende."""
    # 529 `overloaded_error` es un 503 con otro número: saturación, reintentable.
    status = 503 if response.status_code == 529 else response.status_code
    error = classify(status, payload, path=f"anthropic{path}")
    if (retry := response.headers.get("retry-after")) and retry.isdigit():
        error.retry_after_s = min(int(retry), 24 * 3600)
    return error


class AnthropicBackend:
    """Cliente mínimo sobre `/v1/messages`."""

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str = "",
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if workspace_id:
            headers["anthropic-workspace-id"] = workspace_id
        self._headers = headers
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def upstream_headers(self) -> dict[str, str]:
        """Cabeceras de autenticación, para el endpoint nativo de reenvío."""
        return dict(self._headers)

    @property
    def client(self) -> httpx.AsyncClient:
        return self._client

    async def aclose(self) -> None:
        await self._client.aclose()

    async def family_of(self, model: str) -> Family:
        return Family.ANTHROPIC

    async def models(self) -> list[dict[str, Any]]:
        payload = await self._request("GET", "/v1/models?limit=100")
        return [
            {"id": tr.PREFIX + m["id"], "object": "model", "owned_by": "anthropic"}
            for m in payload.get("data") or []
            if m.get("id")
        ]

    # ── Chat ──────────────────────────────────────────────────────────────────

    async def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> LLMResult:
        body = self._body(
            model,
            messages,
            max_tokens,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
        )
        try:
            payload = await self._request("POST", "/v1/messages", body)
        except CliproxyError as exc:
            # Un schema que la API de Claude no admite (no todos los keywords de
            # JSON Schema valen) no es motivo para abortar la cadena: `invalid_request`
            # no está en `fallback_on`. Se reintenta sin el schema nativo; el guard
            # de `structured/` valida el contrato igual, porque también viaja en la
            # conversación.
            if (
                tr.json_schema_of(response_format) is not None
                and exc.status_code == 400
                and "schema" in str(exc).lower()
            ):
                log.warning("anthropic.schema_rejected", model=model, error=str(exc)[:200])
                body = self._body(
                    model,
                    messages,
                    max_tokens,
                    response_format=response_format,
                    tools=tools,
                    tool_choice=tool_choice,
                    use_schema=False,
                )
                payload = await self._request("POST", "/v1/messages", body)
            else:
                raise
        return tr.parse_message(payload, model=model)

    async def search(
        self, messages: list[Message], *, model: str, max_tokens: int = 4096
    ) -> LLMResult:
        """Búsqueda web del lado de Anthropic, con fuentes en `sources`."""
        body = self._body(model, messages, max_tokens, tools=[WEB_SEARCH_TOOL])
        # Pedir búsqueda y que el modelo decida no hacerla (medido: "capital de
        # Perú" la responde de memoria) deja la ruta sin fuentes, que es justo lo
        # que `websearch` existe para evitar. Se la fuerza, salvo donde el modelo
        # piensa: Claude no admite `tool_choice` forzado junto con thinking.
        if (body.get("thinking") or {}).get("type") in (None, "disabled"):
            body["tool_choice"] = {"type": "tool", "name": WEB_SEARCH_TOOL["name"]}
        prompt = completion = 0
        content: list[dict[str, Any]] = []
        payload: dict[str, Any] = {}
        for _ in range(MAX_PAUSE_TURNS + 1):
            payload = await self._request("POST", "/v1/messages", body)
            p, c = tr.usage_tokens(payload.get("usage"))
            prompt, completion = prompt + p, completion + c
            content.extend(payload.get("content") or [])
            if payload.get("stop_reason") != "pause_turn":
                break
            # El turno quedó a medias: se devuelve lo producido para que siga.
            body["messages"] = [
                *body["messages"],
                {"role": "assistant", "content": payload.get("content") or []},
            ]
        result = tr.parse_message({**payload, "content": content}, model=model)
        result.prompt_tokens, result.completion_tokens = prompt, completion
        return result

    async def image(
        self, prompt: str, *, model: str, size: str | None = None, quality: str | None = None
    ) -> LLMResult:
        raise BackendCapabilityError(
            f"Claude no genera imágenes (modelo {model!r}); el routing debe probar otro candidato"
        )

    async def image_edit(
        self,
        prompt: str,
        *,
        images: list[Any],
        model: str,
        size: str | None = None,
        quality: str | None = None,
    ) -> LLMResult:
        raise BackendCapabilityError(
            f"Claude no edita imágenes (modelo {model!r}); el routing debe probar otro candidato"
        )

    async def embed(self, texts: list[str], *, model: str) -> EmbeddingResult:
        raise BackendCapabilityError(
            f"Anthropic no ofrece embeddings (modelo {model!r}); el routing debe probar otro candidato"
        )

    @asynccontextmanager
    async def stream_chat(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 4096,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ):
        """Cede los bytes SSE ya traducidos a formato OpenAI."""
        body = self._body(
            model, messages, max_tokens, tools=tools, tool_choice=tool_choice, stream=True
        )
        try:
            async with self._client.stream("POST", "/v1/messages", json=body) as response:
                if response.status_code >= 400:
                    raw = await response.aread()
                    try:
                        payload = json.loads(raw or b"{}")
                    except ValueError:
                        payload = {"error": {"message": raw.decode(errors="replace")[:500]}}
                    raise _upstream_error(response, payload, path="/v1/messages")
                yield self._translate_stream(response, model)
        except httpx.TimeoutException as exc:
            raise CliproxyTransportError("timeout en anthropic/v1/messages") from exc
        except httpx.HTTPError as exc:
            raise CliproxyTransportError(f"anthropic inalcanzable: {exc}") from exc

    @staticmethod
    async def _translate_stream(response: httpx.Response, model: str):
        translator = tr.StreamTranslator(model=model)
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                continue
            for chunk in translator.feed(event):
                yield chunk

    # ── Transporte ────────────────────────────────────────────────────────────

    @staticmethod
    def _body(
        model: str,
        messages: list[Message],
        max_tokens: int,
        *,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        use_schema: bool = True,
    ) -> dict[str, Any]:
        try:
            return tr.messages_request(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                response_format=response_format,
                tools=tools,
                tool_choice=tool_choice,
                stream=stream,
                use_schema=use_schema,
            )
        except tr.TranslationError as exc:
            # Una petición que Claude no puede expresar es un error del cliente,
            # y reintentarla en otro modelo no la arregla.
            raise CliproxyError(str(exc), status_code=400) from exc

    async def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            response = (
                await self._client.get(path)
                if method == "GET"
                else await self._client.post(path, json=body)
            )
        except httpx.TimeoutException as exc:
            raise CliproxyTransportError(f"timeout en anthropic{path}") from exc
        except httpx.HTTPError as exc:
            raise CliproxyTransportError(f"anthropic inalcanzable en {path}: {exc}") from exc

        try:
            payload: Any = response.json()
        except ValueError:
            payload = {"error": {"message": response.text[:500]}}

        if response.status_code >= 400 or (
            isinstance(payload, dict) and payload.get("type") == "error"
        ):
            raise _upstream_error(response, payload, path=path)
        return payload if isinstance(payload, dict) else {"data": payload}
