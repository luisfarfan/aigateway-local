"""
`/anthropic/v1/*` y el desborde hacia `anthropic/…`, sin red.

Se monta el router sobre una app mínima con el backend de Anthropic apuntando a
un transporte falso. Lo que se prueba es el contrato hacia afuera: que el SDK
oficial pueda usar el gateway como `base_url`, que la key de Anthropic NUNCA sea
la del cliente, y que el gasto quede atribuido.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.api.anthropic_native.router import router as native_router
from src.api.middleware import register_exception_handlers
from src.api.openai_compat.router import router as openai_router
from src.modules.backends.anthropic import AnthropicBackend
from src.modules.backends.registry import BackendRegistry


class FakeSettings:
    cliproxy_default_model = "gemini-3-flash"
    llm_cache_enabled = False
    llm_cache_ttl_s = 3600
    llm_default_project = "tests"
    llm_require_project = True


class Upstream:
    """Anthropic falso. Guarda cada request que le llega."""

    def __init__(self, response: httpx.Response | None = None):
        self.requests: list[httpx.Request] = []
        self.response = response or httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "hola"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
            headers={"request-id": "req_abc", "anthropic-ratelimit-requests-remaining": "99"},
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


def build_app(upstream: Upstream | None, *, with_backend: bool = True) -> FastAPI:
    app = FastAPI()
    app.include_router(native_router)
    app.include_router(openai_router)
    register_exception_handlers(app)
    backend = (
        AnthropicBackend(
            api_key="sk-ant-usr-SECRETA",
            workspace_id="wrkspc_test",
            transport=httpx.MockTransport(upstream),  # type: ignore[arg-type]
        )
        if with_backend and upstream
        else None
    )
    app.state.backends = BackendRegistry(cloud=object(), anthropic=backend)  # type: ignore[arg-type]
    app.state.settings = FakeSettings()
    return app


async def call(app: FastAPI, method: str, path: str, *, project: bool = True, **kw: Any):
    headers = dict(kw.pop("headers", None) or {})
    if project:
        headers.setdefault("X-Proxima-Project", "tests-native")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        return await http.request(method, path, headers=headers, **kw)


BODY = {
    "model": "claude-haiku-5-5",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "hola"}],
}


@pytest.mark.asyncio
async def test_reenvia_tal_cual_con_la_key_del_gateway_y_no_la_del_cliente():
    upstream = Upstream()
    response = await call(
        build_app(upstream),
        "POST",
        "/anthropic/v1/messages",
        json=BODY,
        headers={"x-api-key": "key-del-gateway", "anthropic-beta": "files-api-2025-04-14"},
    )
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "hola"
    # El SDK lee estas cabeceras para sus reintentos y para diagnosticar.
    assert response.headers["request-id"] == "req_abc"

    sent = upstream.requests[0]
    assert sent.headers["x-api-key"] == "sk-ant-usr-SECRETA"
    assert sent.headers["anthropic-workspace-id"] == "wrkspc_test"
    assert sent.headers["anthropic-beta"] == "files-api-2025-04-14"
    assert json.loads(sent.content) == BODY


@pytest.mark.asyncio
async def test_sin_proyecto_se_rechaza_porque_el_gasto_tiene_que_atribuirse():
    response = await call(
        build_app(Upstream()), "POST", "/anthropic/v1/messages", json=BODY, project=False
    )
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_error_del_upstream_pasa_con_su_forma_y_su_status():
    error = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "max_tokens: too large"},
    }
    upstream = Upstream(httpx.Response(400, json=error))
    response = await call(build_app(upstream), "POST", "/anthropic/v1/messages", json=BODY)
    # El SDK parsea este cuerpo para levantar BadRequestError: no se reescribe.
    assert response.status_code == 400
    assert response.json() == error


@pytest.mark.asyncio
async def test_sin_backend_responde_un_error_de_anthropic_que_dice_que_falta():
    response = await call(
        build_app(None, with_backend=False), "POST", "/anthropic/v1/messages", json=BODY
    )
    assert response.status_code == 503
    assert response.json()["type"] == "error"
    assert "ANTHROPIC_API_KEY" in response.json()["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["v1/organizations/api_keys", "v1/organizations/workspaces", "v2/algo"]
)
async def test_la_admin_api_no_se_reenvia(path: str):
    upstream = Upstream()
    response = await call(build_app(upstream), "GET", f"/anthropic/{path}")
    assert response.status_code == 404
    assert upstream.requests == []


@pytest.mark.asyncio
async def test_count_tokens_y_models_se_reenvian_sin_contabilidad():
    upstream = Upstream(httpx.Response(200, json={"input_tokens": 13}))
    app = build_app(upstream)
    response = await call(
        app, "POST", "/anthropic/v1/messages/count_tokens", json=BODY, project=False
    )
    assert response.status_code == 200 and response.json() == {"input_tokens": 13}
    assert upstream.requests[0].url.path == "/v1/messages/count_tokens"
    await call(app, "GET", "/anthropic/v1/models?limit=5", project=False)
    assert upstream.requests[1].url.path == "/v1/models"
    assert upstream.requests[1].url.query == b"limit=5"


@pytest.mark.asyncio
async def test_streaming_nativo_pasa_los_bytes_sin_tocarlos():
    sse = (
        b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-haiku-5-5",'
        b'"usage":{"input_tokens":7,"output_tokens":1}}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hola"}}\n\n'
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":9}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    upstream = Upstream(
        httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
    )
    response = await call(
        build_app(upstream), "POST", "/anthropic/v1/messages", json={**BODY, "stream": True}
    )
    assert response.status_code == 200
    assert response.content == sse
    assert response.headers["content-type"].startswith("text/event-stream")


@pytest.mark.asyncio
async def test_chat_completions_con_prefijo_anthropic_responde_en_formato_openai():
    upstream = Upstream()
    response = await call(
        build_app(upstream),
        "POST",
        "/v1/chat/completions",
        json={
            "model": "anthropic/claude-haiku-5-5",
            "messages": [{"role": "user", "content": "hola"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "hola"
    assert body["model"] == "anthropic/claude-haiku-5-5"
    assert json.loads(upstream.requests[0].content)["model"] == "claude-haiku-5-5"
