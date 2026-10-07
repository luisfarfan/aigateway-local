"""
Qué backend sirve cada modelo de evaluación.

Mismo criterio que `backends/registry.py`: prefijo explícito, nunca adivinar
por el nombre. `vercel/typesafe-ai/jev` va a Vercel AI Gateway,
`openrouter/typesafe/jev-1.13` a OpenRouter, y el prefijo se quita antes de
llamar.

Registro aparte del de chat, y no un método más en `Backend`, porque evaluar es
otro contrato: un backend de evaluación no sabe hacer chat ni imagen, y obligarlo
a implementar esos métodos para levantar `BackendCapabilityError` en todos sería
ceremonia sin valor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from src.modules.evaluation.schema import EvaluationResult

VERCEL_PREFIX = "vercel/"
OPENROUTER_PREFIX = "openrouter/"
# TypeSafe directo. No `typesafe/`: ese es el namespace de OpenRouter para el
# mismo modelo (`typesafe/jev-1.13`) y un id sin prefijo se asigna por él.
TYPESAFE_PREFIX = "typesafe-api/"
CLOUDFLARE_PREFIX = "cloudflare/"

# Nombres cortos que un cliente puede usar sin saber por dónde entra el modelo.
ALIASES = {
    "jev": f"{VERCEL_PREFIX}typesafe-ai/jev",
    # Clef no es Jev: un nombre corto propio, nunca un alias de `jev`.
    "clef": f"{CLOUDFLARE_PREFIX}clef",
    "clef-flash": f"{CLOUDFLARE_PREFIX}clef-flash",
}

# Cada agregador nombra a TypeSafe distinto: Vercel `typesafe-ai/…`, OpenRouter
# `typesafe/…` (y el alias `~typesafe/jev-latest`). El namespace alcanza para
# saber a quién pertenece un id sin prefijo — no es adivinar, es su catálogo.
_OPENROUTER_NAMESPACES = ("typesafe/", "~typesafe/")


@runtime_checkable
class Evaluator(Protocol):
    @property
    def name(self) -> str: ...

    async def evaluate(
        self, *, model: str, state: Any, questions: dict[str, Any]
    ) -> EvaluationResult: ...


@dataclass(frozen=True)
class ResolvedEvaluator:
    backend: Evaluator
    model: str  # sin prefijo, tal como lo espera el backend


class EvaluatorRegistry:
    def __init__(
        self,
        *,
        vercel: Evaluator | None = None,
        openrouter: Evaluator | None = None,
        typesafe: Evaluator | None = None,
        cloudflare: Evaluator | None = None,
    ) -> None:
        self._backends: tuple[tuple[str, Evaluator | None], ...] = (
            (VERCEL_PREFIX, vercel),
            (OPENROUTER_PREFIX, openrouter),
            (TYPESAFE_PREFIX, typesafe),
            (CLOUDFLARE_PREFIX, cloudflare),
        )

    @property
    def configured(self) -> bool:
        return any(backend is not None for _, backend in self._backends)

    @staticmethod
    def canonical(model: str) -> str:
        """El id con su prefijo de backend.

        Sirve para que el modelo que pide el cliente y el de la cadena de
        `routing.yaml` se reconozcan como el mismo: `typesafe-ai/jev` y
        `vercel/typesafe-ai/jev` son una sola llamada, y sin normalizar la cadena
        los probaría a los dos — dos intentos contra el mismo upstream caído.

        Un id sin prefijo se asigna por su namespace (`typesafe/…` es de
        OpenRouter) y, si no hay pista, a Vercel: igual que CLIProxyAPI es el
        default del registro de chat.
        """
        model = model.strip()
        if model in ALIASES:
            return ALIASES[model]
        if model.startswith((VERCEL_PREFIX, OPENROUTER_PREFIX, TYPESAFE_PREFIX, CLOUDFLARE_PREFIX)):
            return model
        if model.startswith(_OPENROUTER_NAMESPACES):
            return f"{OPENROUTER_PREFIX}{model}"
        return f"{VERCEL_PREFIX}{model}"

    def resolve(self, model: str) -> ResolvedEvaluator | None:
        """`None` si el backend de ese modelo no está configurado."""
        model = self.canonical(model)
        for prefix, backend in self._backends:
            if model.startswith(prefix):
                if backend is None:
                    return None
                return ResolvedEvaluator(backend, model[len(prefix) :])
        return None
