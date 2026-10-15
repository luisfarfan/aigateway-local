"""
Vigila `gemini-webapi` y avisa cuando algo cambia.

Por qué existe: desde el 2026-10-12 la app web de Gemini cambió (API nueva
`processSession`, modelo nuevo "4 Argon") y la librería quedó respondiendo
"Solo soy una IA basada en texto" en vez de generar. No hay nada que arreglar de
este lado: el arreglo llega por upstream (issue #365). Esto existe para enterarse
el mismo día que llegue, en vez de descubrirlo probando a mano.

Qué mira (sólo lectura, APIs públicas, sin credenciales):
  - PyPI: versión publicada de `gemini-webapi`, contra la instalada en el venv.
  - GitHub HanaokaYuzu/Gemini-API: último commit de la rama principal, estado y
    comentarios del issue #365.
  - GitHub zexadev/gemini-web2api-go: última versión publicada (la alternativa
    más activa, por si conviene cambiar).

Guarda lo visto en `~/.proxima-gateway/gemini-webapi-watch.json` y avisa sólo de
las DIFERENCIAS: la primera corrida fija la línea base y no avisa. El aviso va a
Telegram si `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` están en `.env` (alta con
`scripts/telegram_setup.py`), y siempre queda en el journal y en
`~/.proxima-gateway/gemini-webapi-watch.log`.

Uso:  .venv/bin/python scripts/watch_gemini_webapi.py [--dry-run]
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

STATE_DIR = Path.home() / ".proxima-gateway"
STATE_PATH = STATE_DIR / "gemini-webapi-watch.json"
LOG_PATH = STATE_DIR / "gemini-webapi-watch.log"

UPSTREAM = "HanaokaYuzu/Gemini-API"
ISSUE = 365
ALTERNATIVE = "zexadev/gemini-web2api-go"

GITHUB = "https://api.github.com"
HEADERS = {"accept": "application/vnd.github+json", "user-agent": "proxima-gateway-watch"}


async def _json(client: httpx.AsyncClient, url: str) -> Any:
    response = await client.get(url)
    response.raise_for_status()
    return response.json()


async def snapshot(client: httpx.AsyncClient) -> dict[str, Any]:
    """Lo que se ve hoy. Una fuente que falla queda en `None` y no dispara aviso."""

    async def safe(coro):
        try:
            return await coro
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return None

    async def pypi() -> str:
        data = await _json(client, "https://pypi.org/pypi/gemini-webapi/json")
        return data["info"]["version"]

    async def last_commit() -> dict[str, str]:
        data = await _json(client, f"{GITHUB}/repos/{UPSTREAM}/commits?per_page=1")
        commit = data[0]
        return {
            "sha": commit["sha"][:7],
            "date": commit["commit"]["author"]["date"],
            "message": commit["commit"]["message"].split("\n")[0][:140],
        }

    async def issue() -> dict[str, Any]:
        data = await _json(client, f"{GITHUB}/repos/{UPSTREAM}/issues/{ISSUE}")
        return {"state": data["state"], "comments": data["comments"]}

    async def alternative() -> str:
        data = await _json(client, f"{GITHUB}/repos/{ALTERNATIVE}/releases/latest")
        return data["tag_name"]

    pypi_v, commit, issue_s, alt = await asyncio.gather(
        safe(pypi()), safe(last_commit()), safe(issue()), safe(alternative())
    )
    try:
        installed = importlib.metadata.version("gemini-webapi")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    return {
        "pypi": pypi_v,
        "installed": installed,
        "commit": commit,
        "issue": issue_s,
        "alternative": alt,
    }


def changes(before: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """Las novedades, en una línea cada una. Vacío si no hay nada nuevo."""
    found: list[str] = []
    if now["pypi"] and now["pypi"] != before.get("pypi"):
        found.append(
            f"gemini-webapi {now['pypi']} publicada en PyPI (instalada: {now['installed']}). "
            "Probar antes de actualizar el venv del gateway."
        )
    commit, old_commit = now["commit"], before.get("commit") or {}
    if commit and commit["sha"] != old_commit.get("sha"):
        found.append(
            f"Commit nuevo en {UPSTREAM} ({commit['sha']}, {commit['date'][:10]}): {commit['message']}"
        )
    issue_now, issue_old = now["issue"], before.get("issue") or {}
    if issue_now and issue_now != issue_old:
        if issue_now["state"] != issue_old.get("state"):
            found.append(f"El issue #{ISSUE} pasó a «{issue_now['state']}».")
        elif issue_now["comments"] > issue_old.get("comments", 0):
            nuevos = issue_now["comments"] - issue_old.get("comments", 0)
            found.append(f"Issue #{ISSUE}: {nuevos} comentario(s) nuevo(s).")
    if now["alternative"] and now["alternative"] != before.get("alternative"):
        found.append(f"{ALTERNATIVE} publicó {now['alternative']}.")
    return found


async def notify(lines: list[str]) -> str:
    """Telegram si está configurado. Devuelve por dónde salió el aviso."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from src.core.config import get_settings
        from src.modules.notifications import TelegramNotifier

        settings = get_settings()
        if settings.telegram_bot_token and settings.telegram_chat_id:
            sent = await TelegramNotifier(
                bot_token=settings.telegram_bot_token, chat_id=settings.telegram_chat_id
            ).send(
                "gemini-webapi: hay novedades",
                "\n".join(f"• {line}" for line in lines)
                + f"\n\nhttps://github.com/{UPSTREAM}/issues/{ISSUE}",
            )
            return "telegram" if sent else "telegram (falló el envío)"
    except Exception as exc:  # noqa: BLE001 — el aviso nunca tumba la vigilancia
        return f"sin aviso ({type(exc).__name__})"
    return "sólo log (Telegram sin configurar)"


async def main(dry_run: bool) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    before = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else None

    async with httpx.AsyncClient(timeout=20, headers=HEADERS, follow_redirects=True) as client:
        now = await snapshot(client)

    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    if before is None:
        print(f"{stamp} línea base: {json.dumps(now, ensure_ascii=False)}")
        lines: list[str] = []
    else:
        lines = changes(before, now)

    if lines:
        channel = "dry-run" if dry_run else await notify(lines)
        report = f"{stamp} [{channel}]\n" + "\n".join(f"  - {line}" for line in lines)
        print(report)
        if not dry_run:
            with LOG_PATH.open("a") as log:
                log.write(report + "\n")
    elif before is not None:
        print(f"{stamp} sin novedades")

    if not dry_run:
        # Se guarda campo por campo: una fuente caída no debe borrar lo último
        # conocido, o la próxima corrida "descubriría" de nuevo lo de siempre.
        merged = {**(before or {}), **{k: v for k, v in now.items() if v is not None}}
        STATE_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main("--dry-run" in sys.argv)))
