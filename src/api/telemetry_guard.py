"""Telemetry endpoints answer the machine itself; the rest of the network needs a key.

`/metrics`, `/api/v1/status` and `/api/v1/providers` had no auth while uvicorn
listens on 0.0.0.0:8000, so anyone on the WiFi could read usage, cost and
provider state. The local collector scrapes them over loopback, so loopback stays
open; any other caller presents one of `API_KEYS`, like `/v1/*`. With
`API_KEYS` empty the gateway is in its open development mode and so are these.
"""

from __future__ import annotations

import ipaddress

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.core.config import get_settings


def protected_paths() -> frozenset[str]:
    settings = get_settings()
    return frozenset({"/metrics", f"{settings.api_prefix}/status", f"{settings.api_prefix}/providers"})


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _presented_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key") or request.query_params.get("api_key")


def register_telemetry_guard(app: FastAPI) -> None:
    paths = protected_paths()

    @app.middleware("http")
    async def telemetry_guard(request: Request, call_next):
        if request.url.path in paths:
            keys = get_settings().valid_api_keys
            host = request.client.host if request.client else ""
            if keys and not _is_loopback(host) and _presented_key(request) not in keys:
                return JSONResponse(
                    {"detail": "API key required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)
