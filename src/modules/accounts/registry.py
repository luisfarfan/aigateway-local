"""
Estado de las cuentas y el reparto de una cadena de modelos entre ellas.

El routing piensa en modelos (`gpt-5.6-sol`); las cuentas son una dimensión que
CLIProxyAPI esconde: elige él qué credencial usa. Para gastar las cuentas en un
orden elegido, el gateway expande cada modelo en `cuenta/modelo` —el prefijo que
CLIProxyAPI reconoce para fijar la credencial— y ordena esa lista por la
prioridad de `accounts.yaml`.

El estado (qué modelos tiene cada cuenta, si está activa) se refresca cada
`accounts_refresh_interval_s`. Si CLIProxyAPI no responde, se queda con el
último que tuvo; si nunca tuvo uno, no expande y todo funciona como antes del
reparto. Perder el orden de cuentas degrada el gasto, no el servicio.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

import structlog

from src.modules.accounts.config import (
    RESERVED_SLUGS,
    AccountsConfig,
    load_accounts,
    save_accounts,
)
from src.modules.accounts.management import ManagementClient, ManagementError

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Account:
    slug: str
    name: str  # archivo de credencial en CLIProxyAPI
    provider: str
    email: str | None
    disabled: bool
    status: str
    status_message: str
    auth_index: str
    project_id: str | None
    models: frozenset[str]  # ids SIN prefijo que esta cuenta sirve hoy
    success: int = 0
    failed: int = 0
    cooldowns: tuple[dict[str, Any], ...] = ()
    unavailable: bool = False

    @property
    def usable(self) -> bool:
        return not self.disabled and not self.unavailable


@dataclass(frozen=True)
class Snapshot:
    accounts: dict[str, Account] = field(default_factory=dict)
    # Archivos que CLIProxyAPI tiene y `accounts.yaml` todavía no nombra.
    unassigned: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.accounts


def expand(
    models: list[str],
    snapshot: Snapshot,
    cfg: AccountsConfig,
    *,
    pinned: int = 0,
) -> list[str]:
    """Reparte `models` entre cuentas según la prioridad.

    Los primeros `pinned` modelos conservan su orden (un modelo pedido por
    nombre, o la cadena entera de un tier): cada uno se reparte entre las cuentas
    que lo sirven, en orden de prioridad. El resto se ordena ESTRICTO por cuenta:
    todo lo de la primera cuenta, después la segunda... Lo que no sirve ninguna
    cuenta (Anthropic directo, Groq, la app web de Gemini) va detrás, en su orden.

    Un modelo de `disabled_models` desaparece de la cadena, con o sin prefijo.
    """
    disabled = set(cfg.disabled_models)
    models = [m for m in models if _base(m) not in disabled]
    if snapshot.empty:
        return models

    order = [s for s in cfg.ordered_slugs() if s in snapshot.accounts]
    usable = [s for s in order if snapshot.accounts[s].usable]

    def owners(model: str) -> list[str]:
        return [s for s in usable if model in snapshot.accounts[s].models]

    out: list[str] = []

    def add(item: str) -> None:
        if item not in out:
            out.append(item)

    head, tail = models[:pinned], models[pinned:]
    for model in head:
        if _is_pinned(model, snapshot):
            add(model)
            continue
        served = owners(model)
        if served:
            for slug in served:
                add(f"{slug}/{model}")
        else:
            add(model)

    tail_unserved: list[str] = []
    for model in tail:
        if _is_pinned(model, snapshot) or not owners(model):
            tail_unserved.append(model)
    for slug in usable:
        for model in tail:
            if model in snapshot.accounts[slug].models and not _is_pinned(model, snapshot):
                add(f"{slug}/{model}")
    for model in tail_unserved:
        add(model)
    return out


def _base(model: str) -> str:
    return model.split("/", 1)[1] if "/" in model else model


def _is_pinned(model: str, snapshot: Snapshot) -> bool:
    """Ya trae prefijo de cuenta (`laida/gpt-6-sol`): el cliente eligió cuenta."""
    return "/" in model and model.split("/", 1)[0] in snapshot.accounts


_SLUG_CLEAN = re.compile(r"[^a-z0-9-]+")


def suggest_slug(provider: str, email: str | None, name: str, taken: set[str]) -> str:
    short = {"antigravity": "ag", "codex": "codex"}.get(provider, provider[:8] or "acct")
    local = (email or name).split("@", 1)[0].lower()
    base = _SLUG_CLEAN.sub("-", f"{short}-{local}").strip("-")[:28] or "acct"
    slug, n = base, 2
    while slug in taken or slug in RESERVED_SLUGS:
        slug, n = f"{base}-{n}", n + 1
    return slug


class AccountRegistry:
    """Snapshot de cuentas, refrescado en segundo plano."""

    def __init__(self, client: ManagementClient) -> None:
        self.client = client
        self._snapshot = Snapshot()
        self._lock = asyncio.Lock()
        # archivo → prefijo ya escrito en este proceso
        self._prefixed: dict[str, str] = {}

    @property
    def snapshot(self) -> Snapshot:
        return self._snapshot

    async def refresh(self) -> Snapshot:
        """Relee CLIProxyAPI, nombra las credenciales nuevas y sincroniza prefijos."""
        async with self._lock:
            files = await self.client.auth_files()
            cfg = load_accounts()
            cfg = await self._register_new(files, cfg)
            accounts: dict[str, Account] = {}
            for f in files:
                slug = cfg.slug_of(f.get("name", ""))
                if slug is None:
                    continue
                await self._ensure_prefix(f, slug)
                models: frozenset[str] = frozenset()
                if not f.get("disabled"):
                    try:
                        listed = await self.client.models_of(f["name"])
                        models = frozenset(
                            m["id"] for m in listed if isinstance(m, dict) and "/" not in m.get("id", "/")
                        )
                    except ManagementError as exc:
                        log.warning("accounts.models_failed", account=slug, error=str(exc))
                accounts[slug] = Account(
                    slug=slug,
                    name=f["name"],
                    provider=str(f.get("provider") or f.get("type") or ""),
                    email=f.get("email") or f.get("account"),
                    disabled=bool(f.get("disabled")),
                    status=str(f.get("status") or ""),
                    status_message=str(f.get("status_message") or ""),
                    auth_index=str(f.get("auth_index") or ""),
                    project_id=f.get("project_id"),
                    models=models,
                    success=int(f.get("success") or 0),
                    failed=int(f.get("failed") or 0),
                    cooldowns=tuple(f.get("cooldowns") or ()),
                    unavailable=bool(f.get("unavailable")),
                )
            unassigned = tuple(
                f["name"] for f in files if cfg.slug_of(f.get("name", "")) is None
            )
            self._snapshot = Snapshot(accounts=accounts, unassigned=unassigned)
            return self._snapshot

    async def _register_new(self, files: list[dict[str, Any]], cfg: AccountsConfig) -> AccountsConfig:
        """Una credencial nueva entra sola, al final de la prioridad."""
        changed = False
        for f in files:
            name = f.get("name")
            if not name or cfg.slug_of(name) is not None:
                continue
            slug = suggest_slug(
                str(f.get("provider") or ""), f.get("email"), name, set(cfg.accounts)
            )
            cfg.accounts[slug] = name
            cfg.priority.append(slug)
            changed = True
            log.info("accounts.registered", account=slug, file=name)
        if changed:
            save_accounts(cfg)
            cfg = load_accounts()
        return cfg

    async def _ensure_prefix(self, f: dict[str, Any], slug: str) -> None:
        # El listado de CLIProxyAPI no devuelve el prefijo, así que se escribe
        # una vez por proceso (y cuando cambia el nombre). Escribirlo en cada
        # refresco haría que CLIProxyAPI recargue la credencial cada minuto.
        if f.get("prefix") == slug or self._prefixed.get(f["name"]) == slug:
            return
        try:
            await self.client.set_fields(f["name"], prefix=slug)
            self._prefixed[f["name"]] = slug
        except ManagementError as exc:
            log.warning("accounts.prefix_failed", account=slug, error=str(exc))

    async def run_forever(self, interval_s: float) -> None:
        while True:
            try:
                await self.refresh()
            except Exception as exc:  # noqa: BLE001 — seguir con el último snapshot
                log.warning("accounts.refresh_failed", error=str(exc))
            await asyncio.sleep(interval_s)


# El routing lee el registro sin tener `app.state` a mano.
_CURRENT: dict[str, AccountRegistry | None] = {"registry": None}


def install(registry: AccountRegistry | None) -> None:
    _CURRENT["registry"] = registry


def current_snapshot() -> Snapshot:
    registry = _CURRENT["registry"]
    return registry.snapshot if registry is not None else Snapshot()
