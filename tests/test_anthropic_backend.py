"""
Claude por la API oficial: traducción, errores y streaming.

No se prueba contra Anthropic (cuesta saldo y la red no es determinista): se
fija con un transporte falso la FORMA de lo que se manda y de lo que se entiende,
medida una vez contra la API real el 2026-10-13. Lo que importa acá es que el
backend se comporte como un candidato de cadena: errores que el routing entiende,
y la señal `anthropic/` que `pricing.yaml` usa para saber que la llamada se paga.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.modules.backends import anthropic_translate as tr
from src.modules.backends.anthropic import AnthropicBackend
from src.modules.backends.base import BackendCapabilityError
from src.modules.backends.registry import BackendRegistry
from src.modules.observability.pricing import cost_of_tokens, load_pricing
from src.modules.providers.cliproxy.errors import (
    CliproxyRequestError,
    CliproxyRetryableError,
)
from src.modules.providers.cliproxy.families import Family


def message_payload(**over: Any) -> dict[str, Any]:
    payload = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "hola"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4},
    }
    payload.update(over)
    return payload


def backend_with(handler, **kw: Any) -> AnthropicBackend:
    return AnthropicBackend(
        api_key="sk-ant-usr-test",
        workspace_id="wrkspc_test",
        transport=httpx.MockTransport(handler),
        **kw,
    )


# ─── Petición ────────────────────────────────────────────────────────────────


def test_system_va_aparte_y_los_turnos_se_unen():
    system, messages = tr.to_anthropic_messages(
        [
            {"role": "system", "content": "Sé breve."},
            {"role": "developer", "content": "En español."},
            {"role": "user", "content": "hola"},
            {"role": "user", "content": "¿estás?"},
        ]
    )
    assert system == "Sé breve.\n\nEn español."
    # Claude exige roles alternados: dos turnos de usuario seguidos son uno.
    assert len(messages) == 1
    assert [b["text"] for b in messages[0]["content"]] == ["hola", "¿estás?"]


def test_tool_calls_y_resultados_se_traducen_y_los_resultados_van_juntos():
    _, messages = tr.to_anthropic_messages(
        [
            {"role": "user", "content": "clima en Lima y Cusco"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "clima", "arguments": '{"c": "Lima"}'},
                    },
                    {
                        "id": "t2",
                        "type": "function",
                        "function": {"name": "clima", "arguments": '{"c": "Cusco"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "20C"},
            {"role": "tool", "tool_call_id": "t2", "content": "8C"},
        ]
    )
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"][0] == {
        "type": "tool_use",
        "id": "t1",
        "name": "clima",
        "input": {"c": "Lima"},
    }
    # Los dos resultados en UN mensaje de usuario: separados es un 400.
    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]


def test_imagen_data_uri_y_url_y_pdf():
    _, messages = tr.to_anthropic_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "mirá"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "image_url", "image_url": {"url": "https://x.test/a.jpg"}},
                    {"type": "file", "file": {"file_data": "data:application/pdf;base64,BBBB"}},
                ],
            }
        ]
    )
    kinds = [b["type"] for b in messages[0]["content"]]
    assert kinds == ["text", "image", "image", "document"]
    assert messages[0]["content"][1]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": "AAAA",
    }
    assert messages[0]["content"][2]["source"] == {"type": "url", "url": "https://x.test/a.jpg"}


def test_tipo_de_contenido_sin_equivalente_es_error_de_peticion():
    with pytest.raises(tr.TranslationError):
        tr.to_anthropic_messages([{"role": "user", "content": [{"type": "input_audio"}]}])


def test_herramientas_y_tool_choice():
    tools = tr.to_anthropic_tools(
        [
            {
                "type": "function",
                "function": {"name": "f", "description": "d", "parameters": {"type": "object"}},
            }
        ]
    )
    assert tools == [{"name": "f", "description": "d", "input_schema": {"type": "object"}}]
    assert tr.to_anthropic_tool_choice("required") == {"type": "any"}
    assert tr.to_anthropic_tool_choice({"type": "function", "function": {"name": "f"}}) == {
        "type": "tool",
        "name": "f",
    }


@pytest.mark.parametrize(
    ("modelo", "esperado"),
    [
        ("claude-haiku-5-5", {"type": "disabled"}),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
        ("claude-opus-5-5", {"type": "adaptive"}),
        ("claude-fable-5-1", {"type": "adaptive"}),
        ("claude-sonnet-4-6", {"type": "disabled"}),
    ],
)
def test_thinking_se_baja_como_lo_admite_cada_modelo(modelo, esperado):
    # Medido contra la API: mandar la forma equivocada es un 400.
    body = tr.messages_request(
        model=modelo, messages=[{"role": "user", "content": "x"}], max_tokens=50
    )
    assert body["thinking"] == esperado
    if modelo.startswith(("claude-opus-5", "claude-fable")):
        assert body["output_config"]["effort"] == "low"


def test_json_schema_va_como_output_config_format():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    body = tr.messages_request(
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "x"}],
        max_tokens=50,
        response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
    )
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": schema}


# ─── Respuesta ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_chat_manda_las_cabeceras_y_devuelve_el_modelo_con_prefijo():
    visto: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        visto["headers"] = request.headers
        visto["body"] = json.loads(request.content)
        return httpx.Response(200, json=message_payload())

    backend = backend_with(handler)
    result = await backend.chat([{"role": "user", "content": "hola"}], model="claude-haiku-5-5")

    assert visto["headers"]["x-api-key"] == "sk-ant-usr-test"
    # Sin esto la key de usuario responde 400.
    assert visto["headers"]["anthropic-workspace-id"] == "wrkspc_test"
    assert visto["body"]["model"] == "claude-haiku-5-5"
    assert result.text == "hola"
    # El prefijo es la señal por la que pricing sabe que se PAGA.
    assert result.model == "anthropic/claude-haiku-5-5"
    assert (result.prompt_tokens, result.completion_tokens) == (10, 4)
    assert await backend.family_of("x") is Family.ANTHROPIC


def test_tokens_de_cache_cuentan_en_el_prompt():
    assert tr.usage_tokens(
        {
            "input_tokens": 5,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 50,
            "output_tokens": 7,
        }
    ) == (155, 7)


@pytest.mark.asyncio
async def test_tool_use_vuelve_como_tool_calls_de_openai():
    payload = message_payload(
        content=[{"type": "tool_use", "id": "t1", "name": "clima", "input": {"c": "Lima"}}],
        stop_reason="tool_use",
    )
    backend = backend_with(lambda r: httpx.Response(200, json=payload))
    result = await backend.chat([{"role": "user", "content": "x"}], model="claude-haiku-5-5")
    assert result.tool_calls == [
        {
            "id": "t1",
            "type": "function",
            "function": {"name": "clima", "arguments": '{"c": "Lima"}'},
        }
    ]


@pytest.mark.asyncio
async def test_busqueda_devuelve_fuentes_sin_duplicar_y_sigue_un_pause_turn():
    llamadas: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        llamadas.append(body)
        if len(llamadas) == 1:
            return httpx.Response(
                200,
                json=message_payload(
                    stop_reason="pause_turn",
                    content=[
                        {
                            "type": "server_tool_use",
                            "id": "s1",
                            "name": "web_search",
                            "input": {"query": "x"},
                        },
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "s1",
                            "content": [{"url": "https://a.test", "title": "A"}],
                        },
                    ],
                    usage={"input_tokens": 100, "output_tokens": 10},
                ),
            )
        return httpx.Response(
            200,
            json=message_payload(
                content=[
                    {
                        "type": "text",
                        "text": "Lima.",
                        "citations": [
                            {
                                "type": "web_search_result_location",
                                "url": "https://a.test",
                                "title": "A",
                            }
                        ],
                    }
                ],
                usage={"input_tokens": 120, "output_tokens": 5},
            ),
        )

    backend = backend_with(handler)
    result = await backend.search(
        [{"role": "user", "content": "capital?"}], model="claude-haiku-5-5"
    )

    assert result.searched is True
    assert result.text == "Lima."
    assert [s.uri for s in result.sources] == ["https://a.test"]
    # Los tokens de TODAS las vueltas cuentan: es lo que se cobra.
    assert (result.prompt_tokens, result.completion_tokens) == (220, 15)
    assert llamadas[0]["tools"][0]["type"] == "web_search_20250305"
    # Se fuerza la búsqueda: sin eso Claude contesta de memoria y la ruta
    # `websearch` se queda sin fuentes (medido con "capital de Perú").
    assert llamadas[0]["tool_choice"] == {"type": "tool", "name": "web_search"}
    # La segunda vuelta devuelve lo producido para que Claude siga.
    assert llamadas[1]["messages"][-1]["role"] == "assistant"


# ─── Errores ──────────────────────────────────────────────────────────────────


def error_body(kind: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 529])
async def test_saturacion_y_cuota_son_reintentables_y_respetan_retry_after(status):
    backend = backend_with(
        lambda r: httpx.Response(
            status, json=error_body("rate_limit_error", "slow down"), headers={"retry-after": "30"}
        )
    )
    with pytest.raises(CliproxyRetryableError) as info:
        await backend.chat([{"role": "user", "content": "x"}], model="claude-haiku-5-5")
    assert info.value.retry_after_s == 30


@pytest.mark.asyncio
async def test_key_vencida_es_401_y_el_routing_pasa_al_siguiente():
    backend = backend_with(
        lambda r: httpx.Response(401, json=error_body("authentication_error", "invalid x-api-key"))
    )
    with pytest.raises(CliproxyRetryableError):
        await backend.chat([{"role": "user", "content": "x"}], model="claude-haiku-5-5")


@pytest.mark.asyncio
async def test_schema_rechazado_se_reintenta_sin_schema_nativo():
    cuerpos: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        cuerpos.append(body)
        if "format" in (body.get("output_config") or {}):
            return httpx.Response(
                400, json=error_body("invalid_request_error", "schema: keyword 'x' not supported")
            )
        return httpx.Response(
            200, json=message_payload(content=[{"type": "text", "text": '{"n": 1}'}])
        )

    backend = backend_with(handler)
    result = await backend.chat(
        [{"role": "user", "content": "x"}],
        model="claude-sonnet-5-5",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}},
        },
    )
    # `invalid_request` no está en `fallback_on`: sin este reintento, un schema
    # que Claude no admite abortaría toda la cadena en vez de degradar.
    assert result.text == '{"n": 1}'
    assert len(cuerpos) == 2 and "format" not in (cuerpos[1].get("output_config") or {})


@pytest.mark.asyncio
async def test_error_de_peticion_no_se_reintenta():
    backend = backend_with(
        lambda r: httpx.Response(
            400, json=error_body("invalid_request_error", "max_tokens too large")
        )
    )
    with pytest.raises(CliproxyRequestError):
        await backend.chat([{"role": "user", "content": "x"}], model="claude-haiku-5-5")


@pytest.mark.asyncio
@pytest.mark.parametrize("operacion", ["image", "image_edit", "embed"])
async def test_lo_que_claude_no_hace_es_capacidad_ausente(operacion):
    backend = backend_with(lambda r: httpx.Response(500))
    with pytest.raises(BackendCapabilityError):
        if operacion == "image":
            await backend.image("un gato", model="claude-haiku-5-5")
        elif operacion == "image_edit":
            await backend.image_edit("un gato", images=[], model="claude-haiku-5-5")
        else:
            await backend.embed(["x"], model="claude-haiku-5-5")


# ─── Streaming ────────────────────────────────────────────────────────────────

SSE_TEXTO_Y_TOOL = (
    "\n".join(
        "data: " + json.dumps(e)
        for e in [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_9",
                    "model": "claude-haiku-5-5",
                    "usage": {"input_tokens": 375, "output_tokens": 1},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {"type": "ping"},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "¡Hola!"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t1", "name": "clima", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"city"'},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": ': "Lima"}'},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"input_tokens": 375, "output_tokens": 57},
            },
            {"type": "message_stop"},
        ]
    )
    .replace("\n", "\n\n")
    .encode()
    + b"\n\n"
)


@pytest.mark.asyncio
async def test_stream_se_traduce_a_chunks_openai_con_usage_y_done():
    backend = backend_with(
        lambda r: httpx.Response(
            200, content=SSE_TEXTO_Y_TOOL, headers={"content-type": "text/event-stream"}
        )
    )
    raw = b""
    async with backend.stream_chat(
        [{"role": "user", "content": "x"}], model="claude-haiku-5-5"
    ) as chunks:
        async for piece in chunks:
            raw += piece

    chunks_json = [
        json.loads(line[6:])
        for line in raw.decode().split("\n")
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert raw.endswith(b"data: [DONE]\n\n")
    texto = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks_json if c["choices"]
    )
    assert texto == "¡Hola!"
    args = "".join(
        tc["function"].get("arguments", "")
        for c in chunks_json
        for ch in c["choices"]
        for tc in ch["delta"].get("tool_calls") or []
    )
    assert json.loads(args) == {"city": "Lima"}
    # El tool_use es la PRIMERA llamada (índice 0 en OpenAI), aunque en Claude sea el bloque 1.
    primera = next(
        tc for c in chunks_json for ch in c["choices"] for tc in ch["delta"].get("tool_calls") or []
    )
    assert primera["index"] == 0 and primera["id"] == "t1"
    finish = [
        ch["finish_reason"] for c in chunks_json for ch in c["choices"] if ch["finish_reason"]
    ]
    assert finish == ["tool_calls"]
    # El usage del último chunk es lo que contabiliza el streaming.
    usage = chunks_json[-1]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (375, 57)
    assert chunks_json[-1]["model"] == "anthropic/claude-haiku-5-5"


@pytest.mark.asyncio
async def test_stream_con_error_http_levanta_antes_del_primer_byte():
    backend = backend_with(lambda r: httpx.Response(429, json=error_body("rate_limit_error", "x")))
    with pytest.raises(CliproxyRetryableError):
        async with backend.stream_chat(
            [{"role": "user", "content": "x"}], model="claude-haiku-5-5"
        ):
            pytest.fail("no debió abrir el stream")


# ─── Registro y precios ───────────────────────────────────────────────────────


def test_el_registro_resuelve_el_prefijo_y_lo_recorta():
    backend = backend_with(lambda r: httpx.Response(200, json={}))
    registry = BackendRegistry(cloud=object(), anthropic=backend)  # type: ignore[arg-type]
    resolved = registry.resolve("anthropic/claude-sonnet-5-5")
    assert resolved is not None and resolved.backend is backend
    assert resolved.model == "claude-sonnet-5-5"


def test_sin_backend_configurado_el_candidato_se_descarta():
    registry = BackendRegistry(cloud=object())  # type: ignore[arg-type]
    assert registry.resolve("anthropic/claude-sonnet-5-5") is None


def test_el_costo_se_cobra_porque_el_prefijo_marca_credencial_de_pago():
    pricing = load_pricing()
    model = "anthropic/claude-sonnet-5-5"
    assert pricing.auth_mode_for(model) == "api_key"
    cost = cost_of_tokens(
        model=model,
        family="anthropic",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        auth_mode="api_key",
        table=pricing,
    )
    # Lista oficial de Sonnet 5.5: $2 entrada + $10 salida por millón.
    assert cost.priced and cost.charged and cost.amount_usd == pytest.approx(12.0)


def test_cada_modelo_servido_tiene_precio_exacto():
    pricing = load_pricing()
    for modelo in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1"):
        rate, source = pricing.rate_for(f"anthropic/{modelo}", "anthropic")
        assert source == "model", f"{modelo} cae al precio genérico de familia"
