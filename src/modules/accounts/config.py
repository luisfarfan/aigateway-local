"""
`config/accounts.yaml`: qué cuenta es cuál y en qué orden se gasta.

Vive en un archivo y no en la base porque es política, como `routing.yaml`: se ve
en el diff y sobrevive a reinstalar la base. La API lo reescribe en el lugar.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
import yaml

log = structlog.get_logger(__name__)

DEFAULT_ACCOUNTS_PATH = Path(__file__).resolve().parents[3] / "config" / "accounts.yaml"

# Un slug es también el prefijo de la cuenta en CLIProxyAPI, así que no puede
# chocar con un prefijo que ya signifique otra cosa: un backend del gateway o
# un proveedor `openai-compatibility` de CLIProxyAPI.
RESERVED_SLUGS = frozenset(
    {"anthropic", "geminiweb", "ollama", "paid", "groq", "mistral", "vercel", "openrouter",
     "typesafe-api", "cloudflare", "cheap", "fast", "smart"}
)
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,30}$")

_HEADER = """\
# Cuentas OAuth de CLIProxyAPI y en qué orden se gastan.
#
# Lo edita la API (`/admin/...`) y el CLI (`scripts/proxima_admin.py`); se puede
# editar a mano, pero un cambio por la API reescribe el archivo.
#
# `priority` es ESTRICTO por cuenta: para una petición sin modelo, se prueba
# todo lo que puede servir la primera cuenta, después la segunda, y así. Un
# modelo pedido por nombre va primero igual, por las cuentas que lo tienen y en
# este orden. Un tier (`cheap`, `smart`...) conserva su orden de modelos y sólo
# reparte cada modelo entre cuentas.
#
# Cada cuenta lleva como prefijo en CLIProxyAPI su nombre de acá (`laida/gpt-6-sol`),
# que es como el gateway la fija. Los pedidos sin prefijo siguen funcionando.
"""


class AccountsConfigError(ValueError):
    """Un cambio pedido dejaría la config inválida."""


def validate_slug(slug: str) -> None:
    if not _SLUG_RE.match(slug):
        raise AccountsConfigError(
            f"nombre de cuenta inválido: {slug!r} (minúsculas, dígitos y guiones, hasta 31)"
        )
    if slug in RESERVED_SLUGS:
        raise AccountsConfigError(f"{slug!r} ya es un prefijo del gateway; elegí otro nombre")


@dataclass
class AccountsConfig:
    priority: list[str] = field(default_factory=list)
    # slug → nombre del archivo de credencial en CLIProxyAPI
    accounts: dict[str, str] = field(default_factory=dict)
    disabled_models: list[str] = field(default_factory=list)
    # slug → modelos apagados SÓLO en esa cuenta (`excluded-models` en
    # CLIProxyAPI). Se guarda acá porque su listado no los devuelve.
    excluded_models: dict[str, list[str]] = field(default_factory=dict)

    def slug_of(self, auth_name: str) -> str | None:
        for slug, name in self.accounts.items():
            if name == auth_name:
                return slug
        return None

    def ordered_slugs(self) -> list[str]:
        """Prioridad declarada primero; las cuentas sin lugar, al final y por nombre."""
        known = [s for s in self.priority if s in self.accounts]
        rest = sorted(s for s in self.accounts if s not in known)
        return known + rest

    def set_priority(self, order: list[str]) -> None:
        unknown = [s for s in order if s not in self.accounts]
        if unknown:
            raise AccountsConfigError(f"cuentas desconocidas: {unknown}")
        if len(set(order)) != len(order):
            raise AccountsConfigError("una cuenta aparece dos veces en la prioridad")
        self.priority = list(order)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "priority": list(self.priority),
            "accounts": dict(self.accounts),
            "disabled_models": sorted(set(self.disabled_models)),
            "excluded_models": {k: sorted(set(v)) for k, v in self.excluded_models.items() if v},
        }


_CACHE: dict[str, Any] = {"cfg": None, "stamp": None, "path": None}


def load_accounts(path: Path | None = None) -> AccountsConfig:
    """Se relee cuando cambia el mtime, como `load_tiers`: editarlo a mano surte
    efecto sin reiniciar."""
    target = path or DEFAULT_ACCOUNTS_PATH
    try:
        stamp = target.stat().st_mtime
    except OSError:
        return AccountsConfig()
    if _CACHE["cfg"] is not None and _CACHE["stamp"] == stamp and _CACHE["path"] == target:
        return _CACHE["cfg"]
    try:
        raw: dict[str, Any] = yaml.safe_load(target.read_text()) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.error("accounts.load_failed", path=str(target), error=str(exc))
        return _CACHE["cfg"] or AccountsConfig()
    cfg = AccountsConfig(
        priority=[str(s) for s in raw.get("priority") or []],
        accounts={str(k): str(v) for k, v in (raw.get("accounts") or {}).items()},
        disabled_models=[str(m) for m in raw.get("disabled_models") or []],
        excluded_models={
            str(k): [str(m) for m in v or []] for k, v in (raw.get("excluded_models") or {}).items()
        },
    )
    _CACHE.update(cfg=cfg, stamp=stamp, path=target)
    return cfg


def save_accounts(cfg: AccountsConfig, path: Path | None = None) -> None:
    target = path or DEFAULT_ACCOUNTS_PATH
    body = yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)
    target.write_text(_HEADER + body)
    _CACHE.update(cfg=None, stamp=None, path=None)


def clear_cache() -> None:
    _CACHE.update(cfg=None, stamp=None, path=None)
