"""
Evaluación por Cloudflare Workers AI — Clef y Clef-flash.

Clef (27B, sobre Qwen3.8) y Clef-flash (9B, sobre Qwen3.5) son modelos de
decisión que Cloudflare publicó el 2026-10-01 con la MISMA forma de petición
que Jev: `state` + `questions` con tipos `noul`, `choice` y `score`. No son el
mismo modelo: las probabilidades salen de otra calibración, y un umbral
afinado contra Jev no tiene por qué valer acá. Por eso entran al final de la
cadena `evaluate` y el gateway avisa en `proxima.served_by` cuando responden.

Lo que cambia respecto de TypeSafe y lo resuelve este módulo:

  * **Dónde.** `POST /client/v4/accounts/{account_id}/ai/run/@cf/cloudflare/{modelo}`.
    El id de cuenta va en la ruta, no en una cabecera.
  * **Sobre.** Cloudflare envuelve todo: `{"result": {...}, "success": bool,
    "errors": [{"code", "message"}]}`. Un `success: false` es un fallo aunque el
    estado HTTP diga 200.
  * **`model` en el cuerpo.** Es obligatorio y vale `clef` o `clef-flash`, aunque
    ya esté en la URL.
  * **Costo.** No viene en la respuesta. Lo calcula `pricing.yaml`. El plan
    gratis de Workers AI da 10.000 neuronas por día por cuenta, compartidas
    con cualquier otro modelo de Workers AI que use esa cuenta.

Clef también acepta imágenes (`images`, hasta 4). La forma nativa del gateway
todavía no las tiene, así que no se mandan.
"""

from __future__ import annotations

from typing import Any

import httpx

from src.modules.backends.base import BackendCapabilityError
from src.modules.evaluation.http import classify, post_json
from src.modules.evaluation.schema import (
    EvaluationResult,
    native_questions_to_typesafe,
    typesafe_answers_to_native,
)

DEFAULT_BASE_URL = "https://api.cloudflare.com/client/v4"
DEFAULT_TIMEOUT_SECONDS = 20.0

# Los únicos modelos de decisión que hay en Workers AI. Un id fuera de esta
# lista no se manda: Cloudflare respondería un 400 genérico que se confunde con
# una petición mal formada.
MODELS = frozenset({"clef", "clef-flash"})


class CloudflareEvaluator:
    """Cliente mínimo de Workers AI para los modelos Clef."""

    family = "cloudflare"

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._account_id = account_id
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def name(self) -> str:
        return "cloudflare"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def evaluate(
        self,
        *,
        model: str,
        state: Any,
        questions: dict[str, Any],
    ) -> EvaluationResult:
        if model not in MODELS:
            raise BackendCapabilityError(
                f"Cloudflare no tiene el modelo de decisión {model!r} (hay: {sorted(MODELS)})"
            )

        path = f"/accounts/{self._account_id}/ai/run/@cf/cloudflare/{model}"
        where = f"cloudflare {model}"
        body = {
            "model": model,
            "state": state,
            "questions": native_questions_to_typesafe(questions),
        }
        envelope = await post_json(self._client, path, body, where=where)

        if isinstance(envelope, dict) and envelope.get("success") is False:
            # Mismo criterio que un 200 con `error`: el estado HTTP no alcanza.
            raise classify(httpx.Response(400), envelope, where=where)

        payload = envelope.get("result") if isinstance(envelope, dict) else None
        if not isinstance(payload, dict):
            raise classify(httpx.Response(502), {"raw": envelope}, where=f"{where} (sin `result`)")

        usage = payload.get("usage") or {}
        return EvaluationResult(
            model=str(payload.get("model") or model),
            answers=typesafe_answers_to_native(payload.get("answers") or {}),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=None,
            market_cost_usd=None,
        )
