"""
Traducción OpenAI ⇄ Messages API de Anthropic.

Hacia afuera el gateway habla OpenAI; la API oficial de Claude habla otra cosa:
el `system` va aparte, las herramientas son bloques `tool_use`/`tool_result`
dentro de mensajes, y el contenido siempre es una lista de bloques. Todo eso se
traduce acá, en funciones puras, para poder fijarlo con tests sin red.

Lo que NO pasa por esta traducción —citas, ejecución de código, PDFs largos,
batches— se usa por el endpoint nativo `/anthropic/v1/*`, que reenvía tal cual.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.modules.providers.cliproxy.translate import LLMResult, Message, Source

# Prefijo con el que el gateway nombra a los modelos de este backend. Es también
# lo que `pricing.yaml` usa para saber que la llamada se PAGA (`api_key_prefixes`).
PREFIX = "anthropic/"

_DATA_URI = re.compile(r"^data:(?P<mime>[\w.+/-]+);base64,(?P<data>.+)$", re.DOTALL)

# Cómo se baja el thinking en cada modelo. No hay una sola forma, y mandar la
# equivocada es un 400 (medido contra la API el 2026-10-13):
#   * Haiku 5.5 y los 4.x aceptan `disabled`.
#   * Sonnet 5.5 lo rechaza y pide `between_tools`.
#   * Opus 5.5 y Fable 5.x no se pueden apagar: sólo `adaptive` + `effort`.
# Sin esto Haiku 5.5 piensa por defecto y se come `max_tokens` antes de responder.
_THINKING_DISABLED = {"thinking": {"type": "disabled"}}
_THINKING_BETWEEN_TOOLS = {"thinking": {"type": "between_tools"}}
_THINKING_LOW_EFFORT = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}


def thinking_params(model: str) -> dict[str, Any]:
    """Parámetros que dejan el thinking lo más barato que el modelo permite."""
    if model in ("claude-haiku-5-5",) or model.startswith(
        ("claude-opus-4", "claude-sonnet-4", "claude-haiku-4")
    ):
        return {k: dict(v) if isinstance(v, dict) else v for k, v in _THINKING_DISABLED.items()}
    if model in ("claude-sonnet-5-5", "claude-sonnet-5"):
        return {k: dict(v) for k, v in _THINKING_BETWEEN_TOOLS.items()}
    if model.startswith(("claude-opus-5", "claude-fable-5")):
        return {k: dict(v) for k, v in _THINKING_LOW_EFFORT.items()}
    return {}


class TranslationError(ValueError):
    """La petición OpenAI trae algo que no tiene equivalente en Claude."""


# ─── Petición ─────────────────────────────────────────────────────────────────


def _image_block(url: str) -> dict[str, Any]:
    match = _DATA_URI.match(url)
    if match:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": match.group("mime"),
                "data": match.group("data"),
            },
        }
    return {"type": "image", "source": {"type": "url", "url": url}}


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    """`content` de OpenAI (str o lista de partes) → bloques de Claude."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []

    blocks: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text"):
            if part.get("text"):
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if url:
                blocks.append(_image_block(str(url)))
        elif kind == "file":
            # Parte `file` de OpenAI con un PDF en data URI → bloque `document`.
            file_data = (part.get("file") or {}).get("file_data") or ""
            match = _DATA_URI.match(file_data)
            if not match or match.group("mime") != "application/pdf":
                raise TranslationError("sólo se aceptan archivos PDF en data URI base64")
            blocks.append(
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": match.group("data"),
                    },
                }
            )
        elif kind in ("image", "document", "tool_result", "tool_use", "search_result"):
            # Bloque nativo de Claude: pasa tal cual.
            blocks.append(part)
        else:
            raise TranslationError(f"tipo de contenido no soportado por Claude: {kind!r}")
    return blocks


def _tool_use_block(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") or {}
    raw = function.get("arguments")
    try:
        arguments = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
    except ValueError:
        arguments = {}
    return {
        "type": "tool_use",
        "id": call.get("id") or "toolu_unknown",
        "name": function.get("name") or "",
        "input": arguments if isinstance(arguments, dict) else {},
    }


def _tool_result_block(message: Message) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return {
        "type": "tool_result",
        "tool_use_id": message.get("tool_call_id") or "",
        "content": content if isinstance(content, str) else json.dumps(content),
    }


def to_anthropic_messages(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
    """(system, mensajes). Une turnos consecutivos del mismo rol.

    Claude exige roles alternados y que todos los `tool_result` de un turno
    vengan juntos en un único mensaje de usuario; OpenAI manda un mensaje
    `tool` por resultado. Unirlos acá es lo que evita el 400.
    """
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for message in messages:
        role = message.get("role")
        if role in ("system", "developer"):
            text = "".join(b.get("text", "") for b in _content_blocks(message.get("content")))
            if text:
                system_parts.append(text)
        elif role == "user":
            push("user", _content_blocks(message.get("content")))
        elif role == "assistant":
            blocks = _content_blocks(message.get("content"))
            blocks.extend(_tool_use_block(c) for c in message.get("tool_calls") or [])
            push("assistant", blocks)
        elif role == "tool":
            push("user", [_tool_result_block(message)])
        else:
            raise TranslationError(f"rol no soportado: {role!r}")

    return ("\n\n".join(system_parts) or None), out


def to_anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            item: dict[str, Any] = {
                "name": fn.get("name", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
            if fn.get("description"):
                item["description"] = fn["description"]
            converted.append(item)
        elif "input_schema" in tool or tool.get("type", "").startswith(
            ("web_search", "code_execution", "web_fetch")
        ):
            converted.append(tool)  # ya es nativa
    return converted or None


def to_anthropic_tool_choice(tool_choice: Any) -> dict[str, Any] | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return {
            "auto": {"type": "auto"},
            "required": {"type": "any"},
            "none": {"type": "none"},
        }.get(tool_choice)
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            return {"type": "tool", "name": (tool_choice.get("function") or {}).get("name", "")}
        if tool_choice.get("type") in ("auto", "any", "tool", "none"):
            return tool_choice
    return None


def json_schema_of(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """El schema de un `response_format` json_schema, o `None`."""
    if not response_format or response_format.get("type") != "json_schema":
        return None
    schema = (response_format.get("json_schema") or {}).get("schema")
    return schema if isinstance(schema, dict) else None


def messages_request(
    *,
    model: str,
    messages: list[Message],
    max_tokens: int,
    response_format: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    stream: bool = False,
    use_schema: bool = True,
) -> dict[str, Any]:
    system, converted = to_anthropic_messages(messages)
    body: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": converted}
    if system:
        body["system"] = system
    if stream:
        body["stream"] = True

    native_tools = to_anthropic_tools(tools)
    if native_tools:
        body["tools"] = native_tools
        if choice := to_anthropic_tool_choice(tool_choice):
            body["tool_choice"] = choice

    extra = thinking_params(model)
    if "thinking" in extra:
        body["thinking"] = extra["thinking"]
    output_config: dict[str, Any] = dict(extra.get("output_config") or {})
    schema = json_schema_of(response_format) if use_schema else None
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    if output_config:
        body["output_config"] = output_config
    return body


# ─── Respuesta ────────────────────────────────────────────────────────────────


def usage_tokens(usage: dict[str, Any] | None) -> tuple[int, int]:
    """(prompt, completion). El prompt suma lo cacheado.

    Anthropic informa `input_tokens` SIN los tokens de caché; para contabilizar
    como el resto del gateway (prompt total) se suman. Sobreestima levemente el
    costo cuando hay lecturas de caché, que valen una fracción: sesgo hacia
    reportar de más, a propósito.
    """
    usage = usage or {}
    prompt = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
    )
    return prompt, int(usage.get("output_tokens") or 0)


def _openai_tool_call(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": block.get("id", ""),
        "type": "function",
        "function": {
            "name": block.get("name", ""),
            "arguments": json.dumps(block.get("input") or {}),
        },
    }


def _sources_of(content: list[dict[str, Any]]) -> list[Source]:
    """Fuentes de una búsqueda: resultados de la tool y citas del texto."""
    found: list[Source] = []
    for block in content:
        if block.get("type") == "web_search_tool_result" and isinstance(block.get("content"), list):
            for item in block["content"]:
                if isinstance(item, dict) and item.get("url"):
                    found.append(Source(uri=item["url"], title=item.get("title") or ""))
        for citation in block.get("citations") or []:
            if isinstance(citation, dict) and citation.get("url"):
                found.append(Source(uri=citation["url"], title=citation.get("title") or ""))
    seen: set[str] = set()
    unique: list[Source] = []
    for source in found:
        if source.uri not in seen:
            seen.add(source.uri)
            unique.append(source)
    return unique


def parse_message(payload: dict[str, Any], *, model: str) -> LLMResult:
    """Respuesta de `/v1/messages` → resultado normalizado.

    El `model` sale con el prefijo `anthropic/`: es la señal por la que
    `pricing.yaml` sabe que esta llamada se paga (ver `api_key_prefixes`).
    """
    content = [b for b in payload.get("content") or [] if isinstance(b, dict)]
    prompt, completion = usage_tokens(payload.get("usage"))
    return LLMResult(
        text="".join(b.get("text", "") for b in content if b.get("type") == "text"),
        model=PREFIX + (payload.get("model") or model),
        prompt_tokens=prompt,
        completion_tokens=completion,
        sources=_sources_of(content),
        searched=any(b.get("type") == "server_tool_use" for b in content),
        tool_calls=[_openai_tool_call(b) for b in content if b.get("type") == "tool_use"],
    )


# ─── Streaming: SSE nativo → SSE OpenAI ──────────────────────────────────────

_FINISH = {"tool_use": "tool_calls", "max_tokens": "length", "refusal": "content_filter"}


def sse(chunk: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n"


class StreamTranslator:
    """Convierte los eventos SSE de Claude en chunks `chat.completion.chunk`.

    Con estado porque Claude numera los bloques de contenido (texto y tool_use
    comparten índice) y OpenAI numera sólo las llamadas a herramientas.
    """

    def __init__(self, *, model: str) -> None:
        self.model = PREFIX + model
        self.id = "chatcmpl-anthropic"
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._tool_index: dict[int, int] = {}
        self._finish: str | None = None

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def feed(self, event: dict[str, Any]) -> list[bytes]:
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            self.id = message.get("id") or self.id
            self.model = PREFIX + (message.get("model") or self.model.removeprefix(PREFIX))
            self.prompt_tokens, self.completion_tokens = usage_tokens(message.get("usage"))
            return [sse(self._chunk({"role": "assistant", "content": ""}))]

        if kind == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use":
                position = len(self._tool_index)
                self._tool_index[event.get("index", 0)] = position
                return [
                    sse(
                        self._chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": position,
                                        "id": block.get("id", ""),
                                        "type": "function",
                                        "function": {
                                            "name": block.get("name", ""),
                                            "arguments": "",
                                        },
                                    }
                                ]
                            }
                        )
                    )
                ]
            return []

        if kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                return [sse(self._chunk({"content": delta["text"]}))]
            if delta.get("type") == "input_json_delta":
                position = self._tool_index.get(event.get("index", 0))
                if position is not None and delta.get("partial_json"):
                    return [
                        sse(
                            self._chunk(
                                {
                                    "tool_calls": [
                                        {
                                            "index": position,
                                            "function": {"arguments": delta["partial_json"]},
                                        }
                                    ]
                                }
                            )
                        )
                    ]
            return []

        if kind == "message_delta":
            self._finish = _FINISH.get((event.get("delta") or {}).get("stop_reason"), "stop")
            usage = event.get("usage") or {}
            prompt, completion = usage_tokens(usage)
            if prompt:
                self.prompt_tokens = prompt
            if completion:
                self.completion_tokens = completion
            return []

        if kind == "message_stop":
            usage_chunk = {
                "id": self.id,
                "object": "chat.completion.chunk",
                "model": self.model,
                "choices": [],
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.prompt_tokens + self.completion_tokens,
                },
            }
            return [
                sse(self._chunk({}, self._finish or "stop")),
                sse(usage_chunk),
                b"data: [DONE]\n\n",
            ]

        if kind == "error":
            error = event.get("error") or {}
            return [
                sse(
                    {
                        "error": {
                            "message": error.get("message", "error del upstream"),
                            "type": error.get("type", "upstream_error"),
                        }
                    }
                ),
                b"data: [DONE]\n\n",
            ]
        return []
