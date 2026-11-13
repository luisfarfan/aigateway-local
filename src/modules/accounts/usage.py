"""
Cuota de cada cuenta, en una forma común.

Codex habla de ventanas (5 h, semanal) con un porcentaje usado; Antigravity, de
una fracción restante por modelo. Acá se lleva todo a `used_percent` y
`resets_at` para que el CLI y quien consuma la API no tengan que saber de cada
proveedor.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.modules.accounts.management import ManagementClient, ManagementError
from src.modules.accounts.registry import Account


def _window_label(seconds: int | None) -> str:
    if not seconds:
        return "ventana"
    if seconds <= 6 * 3600:
        return f"{round(seconds / 3600)}h"
    if seconds >= 6 * 86400:
        return "semanal"
    return f"{round(seconds / 86400)}d"


def _epoch_iso(ts: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(ts), tz=UTC).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def codex_summary(body: dict[str, Any]) -> dict[str, Any]:
    rl = body.get("rate_limit") or {}
    windows = []
    for key in ("primary_window", "secondary_window"):
        w = rl.get(key)
        if not isinstance(w, dict):
            continue
        windows.append(
            {
                "window": _window_label(w.get("limit_window_seconds")),
                "used_percent": w.get("used_percent"),
                "resets_at": _epoch_iso(w.get("reset_at")),
            }
        )
    credits = body.get("credits") or {}
    return {
        "plan": body.get("plan_type"),
        "allowed": rl.get("allowed"),
        "limit_reached": rl.get("limit_reached"),
        "windows": windows,
        "used_percent": max((w["used_percent"] or 0 for w in windows), default=None),
        "credits_balance": credits.get("balance"),
    }


def antigravity_summary(body: dict[str, Any]) -> dict[str, Any]:
    per_model = []
    for model, info in sorted((body.get("models") or {}).items()):
        # `chat_*` y `tab_*` son el autocompletado del editor, no modelos de chat.
        if model.startswith(("chat_", "tab_")):
            continue
        quota = (info or {}).get("quotaInfo") or {}
        frac = quota.get("remainingFraction")
        if frac is None:
            continue
        per_model.append(
            {
                "model": model,
                "used_percent": round((1 - float(frac)) * 100, 1),
                "resets_at": quota.get("resetTime"),
            }
        )
    return {
        "models": per_model,
        "used_percent": max((m["used_percent"] for m in per_model), default=None),
        "default_model": body.get("defaultAgentModelId"),
    }


async def usage_of(client: ManagementClient, account: Account) -> dict[str, Any]:
    """Cuota en vivo. Nunca levanta: un fallo vuelve como `error`."""
    base: dict[str, Any] = {"account": account.slug, "provider": account.provider}
    if account.disabled:
        return {**base, "error": "cuenta desactivada"}
    try:
        if account.provider == "codex":
            status, body = await client.codex_usage(account.auth_index)
            summarize = codex_summary
        elif account.provider == "antigravity":
            status, body = await client.antigravity_models(account.auth_index, account.project_id)
            summarize = antigravity_summary
        else:
            return {**base, "error": f"sin consulta de cuota para {account.provider!r}"}
    except ManagementError as exc:
        return {**base, "error": str(exc)}
    if status != 200 or not isinstance(body, dict):
        message = body.get("error") if isinstance(body, dict) else body
        if isinstance(message, dict):
            message = message.get("message")
        return {**base, "error": f"{status}: {str(message)[:300]}"}
    return {**base, **summarize(body)}
