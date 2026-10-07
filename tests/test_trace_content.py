"""
Prompt y respuesta en las trazas (`trace_content_enabled`), sin red.

Lo que importa probar: que no se cuele nada cuando está apagado, que respete la
lista de proyectos, que una imagen base64 no termine pegada en ClickHouse y que
el tope de caracteres se cumpla.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.modules.observability import recorder, tracing
from src.modules.observability.pricing import Cost
from src.modules.observability.recorder import Observation


class FakeSpan:
    def __init__(self) -> None:
        self.attrs: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attrs[key] = value

    def add_event(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        pass


class FakeSettings:
    def __init__(self, enabled: bool, projects: str = "", max_chars: int = 50_000) -> None:
        self.trace_content_enabled = enabled
        self.trace_content_projects = projects
        self.trace_content_max_chars = max_chars


def _annotate(monkeypatch, settings: FakeSettings, project: str = "proxima-qa") -> FakeSpan:
    monkeypatch.setattr(recorder, "get_settings", lambda: settings)
    obs = Observation(project=project, route="chat", requested_model="m")
    obs.trace_input = [{"role": "user", "content": "hola"}]
    obs.trace_output = {"role": "assistant", "content": "chau"}
    obs.succeeded(model="m")
    span = FakeSpan()
    recorder._annotate_span(
        span, obs, Cost(amount_usd=0, equivalent_usd=0, priced=True, charged=False, source="model")
    )
    return span


def test_apagado_no_manda_contenido(monkeypatch):
    span = _annotate(monkeypatch, FakeSettings(enabled=False))
    assert not any(k.startswith("langfuse.") for k in span.attrs)


def test_encendido_manda_input_y_output_a_traza_y_observacion(monkeypatch):
    span = _annotate(monkeypatch, FakeSettings(enabled=True))
    for nivel in ("observation", "trace"):
        assert json.loads(span.attrs[f"langfuse.{nivel}.input"]) == [
            {"role": "user", "content": "hola"}
        ]
        assert json.loads(span.attrs[f"langfuse.{nivel}.output"])["content"] == "chau"


@pytest.mark.parametrize(
    ("projects", "project", "captura"),
    [("proxima-qa, otro", "proxima-qa", True), ("otro", "proxima-qa", False), ("", "x", True)],
)
def test_lista_de_proyectos(monkeypatch, projects: str, project: str, captura: bool):
    span = _annotate(monkeypatch, FakeSettings(enabled=True, projects=projects), project=project)
    assert ("langfuse.trace.input" in span.attrs) is captura


def test_imagen_base64_se_omite():
    span = FakeSpan()
    imagen = "data:image/png;base64," + "A" * 400_000
    tracing.record_content(
        span,
        input=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": imagen}}]}],
        output=None,
        max_chars=50_000,
    )
    valor = span.attrs["langfuse.trace.input"]
    assert "AAAA" not in valor
    assert "image/png base64" in valor and "KB omitido" in valor
    assert "langfuse.trace.output" not in span.attrs


def test_tope_de_caracteres():
    span = FakeSpan()
    tracing.record_content(span, input="x" * 1000, output=None, max_chars=100)
    valor = span.attrs["langfuse.trace.input"]
    assert valor.startswith("x" * 100)
    assert "recortado: 900" in valor


def test_stream_junta_texto_y_tool_calls():
    from src.api.openai_compat.router import _usage_from_chunk

    state: dict[str, Any] = {}
    chunks = [
        {"choices": [{"delta": {"content": "Hola "}}]},
        {"choices": [{"delta": {"content": "mundo"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "click"}}]}}]},
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"t":'}}]}}
            ]
        },
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"ok"}'}}]}}
            ]
        },
    ]
    for c in chunks:
        _usage_from_chunk(b"data: " + json.dumps(c).encode() + b"\n\n", state)
    assert "".join(state["text"]) == "Hola mundo"
    assert state["tool_calls"][0] == {"name": "click", "arguments": '{"t":"ok"}'}
