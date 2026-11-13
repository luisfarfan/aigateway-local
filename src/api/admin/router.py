"""
`/admin`: manejar las cuentas de CLIProxyAPI y ver cómo rutea el gateway.

Cuentas (orden de uso, activar/desactivar, modelos por cuenta, cuota en vivo),
modelos apagados para todo el gateway, tiers y cadenas efectivas. Lo usa
`scripts/proxima_admin.py` desde cualquier máquina de la red; usa las mismas
keys que el resto del gateway.

Toda escritura va a CLIProxyAPI (estado de la credencial) o a
`config/accounts.yaml` (prioridad, nombres, modelos apagados) y termina con un
refresco del snapshot: el cambio vale para la petición siguiente.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from src.modules.accounts.config import (
    AccountsConfigError,
    load_accounts,
    save_accounts,
    validate_slug,
)
from src.modules.accounts.management import ManagementError
from src.modules.accounts.registry import Account, AccountRegistry, expand
from src.modules.accounts.usage import usage_of
from src.modules.auth.middleware import get_current_client_id

router = APIRouter(
    prefix="/admin", tags=["Admin"], dependencies=[Depends(get_current_client_id)]
)


class PriorityBody(BaseModel):
    order: list[str]


class RenameBody(BaseModel):
    slug: str


def _registry(request: Request) -> AccountRegistry:
    registry: AccountRegistry | None = getattr(request.app.state, "accounts", None)
    if registry is None:
        raise HTTPException(
            503,
            "Gestión de cuentas apagada: falta CLIPROXY_MANAGEMENT_KEY en .env "
            "(la `remote-management.secret-key` de CLIProxyAPI).",
        )
    return registry


def _account(registry: AccountRegistry, slug: str) -> Account:
    account = registry.snapshot.accounts.get(slug)
    if account is None:
        raise HTTPException(404, f"cuenta desconocida: {slug!r}")
    return account


def _rank(slug: str) -> int | None:
    order = load_accounts().ordered_slugs()
    return order.index(slug) + 1 if slug in order else None


def _account_view(account: Account, *, models: bool = False) -> dict[str, Any]:
    cfg = load_accounts()
    view: dict[str, Any] = {
        "account": account.slug,
        "priority": _rank(account.slug),
        "provider": account.provider,
        "email": account.email,
        "enabled": not account.disabled,
        "status": account.status,
        "status_message": account.status_message or None,
        "file": account.name,
        "prefix": f"{account.slug}/",
        "models_count": len(account.models),
        "excluded_models": cfg.excluded_models.get(account.slug, []),
        "requests_ok": account.success,
        "requests_failed": account.failed,
        "cooldowns": list(account.cooldowns),
    }
    if models:
        view["models"] = sorted(account.models)
    return view


async def _refresh(registry: AccountRegistry) -> None:
    try:
        await registry.refresh()
    except ManagementError as exc:
        raise HTTPException(502, f"CLIProxyAPI no respondió: {exc}") from exc


# ─── Cuentas ──────────────────────────────────────────────────────────────────


@router.get("/accounts", summary="Cuentas en orden de prioridad")
async def list_accounts(request: Request) -> dict[str, Any]:
    registry = _registry(request)
    snap = registry.snapshot
    order = [s for s in load_accounts().ordered_slugs() if s in snap.accounts]
    return {
        "priority": order,
        "accounts": [_account_view(snap.accounts[s]) for s in order],
        "unassigned_files": list(snap.unassigned),
    }


@router.post("/refresh", summary="Releer CLIProxyAPI ya")
async def refresh(request: Request) -> dict[str, Any]:
    registry = _registry(request)
    await _refresh(registry)
    return await list_accounts(request)


@router.put("/accounts/priority", summary="Cambiar el orden de uso")
async def set_priority(body: PriorityBody, request: Request) -> dict[str, Any]:
    _registry(request)
    cfg = load_accounts()
    try:
        # Las que no se nombran conservan su orden relativo, detrás.
        rest = [s for s in cfg.ordered_slugs() if s not in body.order]
        cfg.set_priority([*body.order, *rest])
    except AccountsConfigError as exc:
        raise HTTPException(400, str(exc)) from exc
    save_accounts(cfg)
    return await list_accounts(request)


@router.get("/accounts/{slug}", summary="Detalle de una cuenta, con sus modelos")
async def get_account(slug: str, request: Request) -> dict[str, Any]:
    return _account_view(_account(_registry(request), slug), models=True)


@router.get("/accounts/{slug}/usage", summary="Cuota en vivo de una cuenta")
async def account_usage(slug: str, request: Request) -> dict[str, Any]:
    registry = _registry(request)
    return await usage_of(registry.client, _account(registry, slug))


@router.get("/usage", summary="Cuota en vivo de todas las cuentas")
async def all_usage(request: Request) -> dict[str, Any]:
    registry = _registry(request)
    snap = registry.snapshot
    order = [s for s in load_accounts().ordered_slugs() if s in snap.accounts]
    results = await asyncio.gather(*(usage_of(registry.client, snap.accounts[s]) for s in order))
    return {"accounts": list(results)}


async def _set_enabled(slug: str, enabled: bool, request: Request) -> dict[str, Any]:
    registry = _registry(request)
    account = _account(registry, slug)
    try:
        await registry.client.set_disabled(account.name, not enabled)
    except ManagementError as exc:
        raise HTTPException(502, str(exc)) from exc
    await _refresh(registry)
    return _account_view(_account(registry, slug))


@router.post("/accounts/{slug}/enable", summary="Activar una cuenta")
async def enable_account(slug: str, request: Request) -> dict[str, Any]:
    return await _set_enabled(slug, True, request)


@router.post("/accounts/{slug}/disable", summary="Desactivar una cuenta (sin borrarla)")
async def disable_account(slug: str, request: Request) -> dict[str, Any]:
    return await _set_enabled(slug, False, request)


@router.put("/accounts/{slug}/name", summary="Renombrar una cuenta (cambia su prefijo)")
async def rename_account(slug: str, body: RenameBody, request: Request) -> dict[str, Any]:
    registry = _registry(request)
    account = _account(registry, slug)
    cfg = load_accounts()
    try:
        validate_slug(body.slug)
    except AccountsConfigError as exc:
        raise HTTPException(400, str(exc)) from exc
    if body.slug in cfg.accounts:
        raise HTTPException(409, f"ya existe una cuenta {body.slug!r}")
    cfg.accounts = {(body.slug if k == slug else k): v for k, v in cfg.accounts.items()}
    cfg.priority = [body.slug if s == slug else s for s in cfg.priority]
    if slug in cfg.excluded_models:
        cfg.excluded_models[body.slug] = cfg.excluded_models.pop(slug)
    save_accounts(cfg)
    try:
        await registry.client.set_fields(account.name, prefix=body.slug)
    except ManagementError as exc:
        raise HTTPException(502, str(exc)) from exc
    await _refresh(registry)
    return _account_view(_account(registry, body.slug))


async def _set_account_model(slug: str, model: str, enabled: bool, request: Request) -> dict[str, Any]:
    registry = _registry(request)
    account = _account(registry, slug)
    cfg = load_accounts()
    excluded = set(cfg.excluded_models.get(slug, []))
    if enabled:
        excluded.discard(model)
    else:
        excluded.add(model)
    try:
        await registry.client.set_fields(account.name, **{"excluded-models": sorted(excluded)})
    except ManagementError as exc:
        raise HTTPException(502, str(exc)) from exc
    cfg.excluded_models[slug] = sorted(excluded)
    save_accounts(cfg)
    await _refresh(registry)
    return _account_view(_account(registry, slug), models=True)


@router.post("/accounts/{slug}/models/{model}/disable", summary="Apagar un modelo en una cuenta")
async def disable_account_model(slug: str, model: str, request: Request) -> dict[str, Any]:
    return await _set_account_model(slug, model, False, request)


@router.post("/accounts/{slug}/models/{model}/enable", summary="Prender un modelo en una cuenta")
async def enable_account_model(slug: str, model: str, request: Request) -> dict[str, Any]:
    return await _set_account_model(slug, model, True, request)


# ─── Modelos (todo el gateway) ───────────────────────────────────────────────


@router.get("/models", summary="Modelos de las cuentas y quién los sirve")
async def list_models(request: Request) -> dict[str, Any]:
    registry = _registry(request)
    snap = registry.snapshot
    cfg = load_accounts()
    order = [s for s in cfg.ordered_slugs() if s in snap.accounts]
    disabled = set(cfg.disabled_models)
    served: dict[str, list[str]] = {}
    for slug in order:
        for model in snap.accounts[slug].models:
            served.setdefault(model, []).append(slug)
    for model in disabled:
        served.setdefault(model, [])
    return {
        "models": [
            {"model": m, "enabled": m not in disabled, "accounts": served[m]}
            for m in sorted(served)
        ]
    }


def _set_global_model(model: str, enabled: bool) -> dict[str, Any]:
    cfg = load_accounts()
    disabled = set(cfg.disabled_models)
    if enabled:
        disabled.discard(model)
    else:
        disabled.add(model)
    cfg.disabled_models = sorted(disabled)
    save_accounts(cfg)
    return {"model": model, "enabled": enabled, "disabled_models": cfg.disabled_models}


@router.post("/models/{model}/disable", summary="Apagar un modelo en todo el gateway")
async def disable_model(model: str) -> dict[str, Any]:
    return _set_global_model(model, False)


@router.post("/models/{model}/enable", summary="Prender un modelo en todo el gateway")
async def enable_model(model: str) -> dict[str, Any]:
    return _set_global_model(model, True)


# ─── Tiers y cadenas ─────────────────────────────────────────────────────────


@router.get("/tiers", summary="Tiers (cheap, fast, smart...) y a qué resuelven")
async def list_tiers(route: str = "chat") -> dict[str, Any]:
    from src.modules.routing.tiers import load_tiers

    tiers = load_tiers()
    out = []
    for name, policy in tiers.policies.items():
        chain = tiers.resolve(name, route=route)
        out.append(
            {
                "tier": name,
                "rank_by": policy.rank_by,
                "order": list(policy.order) or None,
                "require": list(policy.require),
                "exclude_family": sorted(policy.exclude_family),
                "route": route,
                "models": chain,
                "missing_from_map": tiers.unclassified(name),
            }
        )
    return {"tiers": out}


@router.get("/routes", summary="Cadenas de cada ruta, tal como se usan ahora")
async def list_routes(request: Request, model: str | None = None) -> dict[str, Any]:
    """`effective` es la cadena ya repartida por cuenta: lo que se va a probar,
    en ese orden. Con `?model=` se ve el efecto de pedir un modelo por nombre."""
    from src.modules.accounts.registry import current_snapshot
    from src.modules.routing.config import load_routing

    table = load_routing()
    cfg = load_accounts()
    snap = current_snapshot()
    routes = {}
    for route, chain in table.routes.items():
        base = table.candidates(route, model)
        routes[route] = {
            "chain": chain,
            "effective": expand(base, snap, cfg, pinned=1 if model else 0),
        }
    return {"aliases": table.aliases, "routes": routes}
