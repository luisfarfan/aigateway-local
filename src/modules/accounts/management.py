"""
Cliente de la API de gestión de CLIProxyAPI (`/v0/management/*`).

Por acá pasa todo lo que el gateway hace con las cuentas: listarlas, ver qué
modelos sirve cada una, ponerles prefijo, activarlas o desactivarlas y leer su
cuota. Los archivos de credencial son de root y el gateway no los lee: la cuota
se pide con `api-call`, que hace la llamada con el token de la cuenta del lado
de CLIProxyAPI (`$TOKEN$`), así el token nunca sale de ahí.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

# Lo que cada proveedor expone como "cuánto me queda". No es API pública: es lo
# que consultan el Codex CLI y la app de Antigravity, y puede cambiar sin aviso.
CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
ANTIGRAVITY_MODELS_URL = "https://daily-cloudcode-pa.googleapis.com/v1internal:fetchAvailableModels"
_CODEX_UA = "codex_cli_rs/0.50.0"
_ANTIGRAVITY_UA = "antigravity/1.11.3 linux/amd64"


class ManagementError(RuntimeError):
    """CLIProxyAPI rechazó o no respondió la operación de gestión."""


class ManagementClient:
    def __init__(self, *, base_url: str, key: str, timeout_s: float = 20.0) -> None:
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self._http = httpx.AsyncClient(
            base_url=f"{base}/v0/management",
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout_s,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ManagementError(f"{method} {path}: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise ManagementError(f"{method} {path} → {response.status_code}: {response.text[:200]}")
        try:
            return response.json()
        except ValueError as exc:
            raise ManagementError(f"{method} {path}: respuesta no es JSON") from exc

    async def auth_files(self) -> list[dict[str, Any]]:
        payload = await self._call("GET", "/auth-files")
        return list(payload.get("files") or [])

    async def models_of(self, name: str) -> list[dict[str, Any]]:
        payload = await self._call("GET", "/auth-files/models", params={"name": name})
        return list(payload.get("models") or [])

    async def set_fields(self, name: str, **fields: Any) -> None:
        """Campos de la credencial: `prefix`, `priority`, `excluded-models`..."""
        await self._call("PATCH", "/auth-files/fields", json={"name": name, **fields})

    async def set_disabled(self, name: str, disabled: bool) -> None:
        await self._call("PATCH", "/auth-files/status", json={"name": name, "disabled": disabled})

    async def api_call(
        self,
        auth_index: str,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        data: Any = None,
    ) -> tuple[int, Any]:
        """Llamada HTTP hecha por CLIProxyAPI con el token de la cuenta."""
        body: dict[str, Any] = {
            "auth_index": auth_index,
            "method": method,
            "url": url,
            "header": {"Authorization": "Bearer $TOKEN$", **headers},
        }
        if data is not None:
            body["data"] = json.dumps(data)
        payload = await self._call("POST", "/api-call", json=body)
        raw = payload.get("body")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            parsed = raw
        return int(payload.get("status_code") or 0), parsed

    async def codex_usage(self, auth_index: str) -> tuple[int, Any]:
        return await self.api_call(
            auth_index, method="GET", url=CODEX_USAGE_URL, headers={"User-Agent": _CODEX_UA}
        )

    async def antigravity_models(self, auth_index: str, project_id: str | None) -> tuple[int, Any]:
        return await self.api_call(
            auth_index,
            method="POST",
            url=ANTIGRAVITY_MODELS_URL,
            headers={"Content-Type": "application/json", "User-Agent": _ANTIGRAVITY_UA},
            data={"project": project_id} if project_id else {},
        )
