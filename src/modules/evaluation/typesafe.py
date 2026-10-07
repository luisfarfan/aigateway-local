"""
Evaluación directa contra TypeSafe AI — Jev sin agregador de por medio.

Habla `POST /v1/systemone` en `api.typesafe.ai`, la misma API que OpenRouter
expone bajo `/api/v1/systemone`: OpenRouter la copia de acá. El dialecto es el
de TypeSafe (`noul`), así que se traduce igual que en `openrouter.py`.

Por qué una tercera vía al mismo modelo: desde el 2026-09-27 Vercel responde
`no_credential` (terminó la promoción gratis) y Jev quedó dependiendo sólo de
OpenRouter. Ir al dueño del modelo quita un intermediario y su margen.

Lo que este módulo NO sabe: si TypeSafe informa el costo en la respuesta. Por
eso se devuelve `cost_usd=None` y decide `pricing.yaml` (`jev-latest`); si algún
día lo manda, conviene leerlo como hace OpenRouter con `usage.cost`.
"""

from __future__ import annotations

from typing import Any

import httpx

from src.modules.evaluation.http import post_json
from src.modules.evaluation.schema import (
    EvaluationResult,
    native_questions_to_typesafe,
    typesafe_answers_to_native,
)

DEFAULT_BASE_URL = "https://api.typesafe.ai"
DEFAULT_TIMEOUT_SECONDS = 20.0


class TypeSafeEvaluator:
    """Cliente mínimo de la API System One de TypeSafe."""

    family = "typesafe"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def name(self) -> str:
        return "typesafe"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def evaluate(
        self,
        *,
        model: str,
        state: Any,
        questions: dict[str, Any],
    ) -> EvaluationResult:
        body = {
            "model": model,
            "state": state,
            "questions": native_questions_to_typesafe(questions),
        }
        payload = await post_json(
            self._client, "/v1/systemone", body, where="typesafe /v1/systemone"
        )

        usage = payload.get("usage") or {}
        return EvaluationResult(
            # TypeSafe responde con la versión concreta (`jev-1.13.0`) aunque se
            # pida `jev-latest`: es la que sirve para saber qué contestó.
            model=str(payload.get("model") or model),
            answers=typesafe_answers_to_native(payload.get("answers") or {}),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=None,
            market_cost_usd=None,
            provider_metadata={"typesafe": {"id": payload["id"]}} if payload.get("id") else {},
        )
