"""
Reparto de una cadena de modelos entre cuentas de CLIProxyAPI.

El caso que importa: con prioridad laida → ag-lucho → lucho, una petición sin
modelo gasta primero TODO lo de laida, después Antigravity, y deja la cuenta de
lucho para el final aunque sirva los mismos modelos que laida.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.modules.accounts.config import (
    AccountsConfig,
    AccountsConfigError,
    load_accounts,
    save_accounts,
    validate_slug,
)
from src.modules.accounts.registry import Account, Snapshot, expand, suggest_slug
from src.modules.accounts.usage import antigravity_summary, codex_summary
from src.modules.providers.cliproxy.client import dedupe_account_twins

GPT = {"gpt-5.6-sol", "gpt-6-sol", "gpt-image-2"}
AG = {"gemini-3-flash", "claude-sonnet-5-5-high", "gemini-3.1-flash-image"}


def acct(slug: str, provider: str, models: set[str], *, disabled: bool = False) -> Account:
    return Account(
        slug=slug,
        name=f"{slug}.json",
        provider=provider,
        email=None,
        disabled=disabled,
        status="active",
        status_message="",
        auth_index=slug,
        project_id=None,
        models=frozenset(models),
    )


SNAP = Snapshot(
    accounts={
        "laida": acct("laida", "codex", GPT),
        "ag-lucho": acct("ag-lucho", "antigravity", AG),
        "lucho": acct("lucho", "codex", GPT),
    }
)
CFG = AccountsConfig(
    priority=["laida", "ag-lucho", "lucho"],
    accounts={"laida": "laida.json", "ag-lucho": "ag-lucho.json", "lucho": "lucho.json"},
)
CHAT = ["gemini-3-flash", "gpt-5.6-sol", "claude-sonnet-5-5-high", "anthropic/claude-sonnet-5-5", "groq/gpt-oss-120b"]


def test_sin_modelo_pedido_es_estricto_por_cuenta():
    assert expand(CHAT, SNAP, CFG) == [
        "laida/gpt-5.6-sol",
        "ag-lucho/gemini-3-flash",
        "ag-lucho/claude-sonnet-5-5-high",
        "lucho/gpt-5.6-sol",
        # Lo que no es de ninguna cuenta, detrás y en su orden.
        "anthropic/claude-sonnet-5-5",
        "groq/gpt-oss-120b",
    ]


def test_modelo_pedido_va_primero_por_sus_cuentas():
    chain = ["gemini-3-flash", *[m for m in CHAT if m != "gemini-3-flash"]]
    out = expand(chain, SNAP, CFG, pinned=1)
    assert out[0] == "ag-lucho/gemini-3-flash"
    # Después, el resto estricto: laida antes que lucho.
    assert out[1:3] == ["laida/gpt-5.6-sol", "ag-lucho/claude-sonnet-5-5-high"]


def test_modelo_pedido_de_codex_reparte_entre_las_dos_cuentas_en_orden():
    out = expand(["gpt-6-sol", "gemini-3-flash"], SNAP, CFG, pinned=1)
    assert out[:2] == ["laida/gpt-6-sol", "lucho/gpt-6-sol"]


def test_tier_conserva_su_orden_de_modelos():
    tier = ["gemini-3-flash", "gpt-5.6-sol"]  # p. ej. `cheap`: lo barato primero
    assert expand(tier, SNAP, CFG, pinned=len(tier)) == [
        "ag-lucho/gemini-3-flash",
        "laida/gpt-5.6-sol",
        "lucho/gpt-5.6-sol",
    ]


def test_cuenta_desactivada_no_aparece():
    snap = Snapshot(accounts={**SNAP.accounts, "laida": acct("laida", "codex", GPT, disabled=True)})
    out = expand(CHAT, snap, CFG)
    assert not any(m.startswith("laida/") for m in out)
    assert out[0] == "ag-lucho/gemini-3-flash"


def test_cambiar_prioridad_cambia_el_orden():
    cfg = AccountsConfig(priority=["lucho", "laida", "ag-lucho"], accounts=CFG.accounts)
    assert expand(["gpt-5.6-sol"], SNAP, cfg)[:2] == ["lucho/gpt-5.6-sol", "laida/gpt-5.6-sol"]


def test_modelo_apagado_desaparece_con_o_sin_prefijo():
    cfg = AccountsConfig(priority=CFG.priority, accounts=CFG.accounts, disabled_models=["gpt-5.6-sol"])
    out = expand([*CHAT, "laida/gpt-5.6-sol"], SNAP, cfg)
    assert not any(m.endswith("gpt-5.6-sol") for m in out)


def test_pedido_con_prefijo_de_cuenta_se_respeta():
    out = expand(["lucho/gpt-6-sol", "gemini-3-flash"], SNAP, CFG, pinned=1)
    assert out[0] == "lucho/gpt-6-sol"


def test_sin_snapshot_la_cadena_no_cambia():
    assert expand(CHAT, Snapshot(), CFG) == CHAT


def test_dedupe_saca_el_gemelo_con_prefijo_pero_no_groq():
    models = [
        {"id": "gpt-6-sol", "owned_by": "openai"},
        {"id": "laida/gpt-6-sol", "owned_by": "openai"},
        {"id": "groq/gpt-oss-120b", "owned_by": "groq"},
        {"id": "gpt-oss-120b", "owned_by": "antigravity"},
    ]
    assert [m["id"] for m in dedupe_account_twins(models)] == [
        "gpt-6-sol",
        "groq/gpt-oss-120b",
        "gpt-oss-120b",
    ]


@pytest.mark.parametrize("slug", ["anthropic", "groq", "Laida", "con espacio", ""])
def test_slug_invalido_o_reservado(slug: str):
    with pytest.raises(AccountsConfigError):
        validate_slug(slug)


def test_suggest_slug_no_choca():
    assert suggest_slug("codex", "ana@x.com", "f.json", set()) == "codex-ana"
    assert suggest_slug("codex", "ana@x.com", "f.json", {"codex-ana"}) == "codex-ana-2"
    assert suggest_slug("antigravity", "b.c@x.com", "f.json", set()) == "ag-b-c"


def test_prioridad_rechaza_desconocidas_y_repetidas():
    cfg = AccountsConfig(priority=[], accounts={"a": "a.json", "b": "b.json"})
    with pytest.raises(AccountsConfigError):
        cfg.set_priority(["a", "zzz"])
    with pytest.raises(AccountsConfigError):
        cfg.set_priority(["a", "a"])


def test_guardar_y_leer_ida_y_vuelta(tmp_path: Path):
    path = tmp_path / "accounts.yaml"
    cfg = AccountsConfig(
        priority=["b", "a"],
        accounts={"a": "a.json", "b": "b.json"},
        disabled_models=["x"],
        excluded_models={"a": ["y"]},
    )
    save_accounts(cfg, path)
    back = load_accounts(path)
    assert back.priority == ["b", "a"]
    assert back.excluded_models == {"a": ["y"]}
    assert path.read_text().startswith("# Cuentas OAuth")


def test_el_accounts_yaml_real_es_valido():
    cfg = load_accounts()
    assert cfg.priority[:3] == ["laida", "ag-lucho", "lucho"]
    for slug in cfg.accounts:
        validate_slug(slug)


def test_resumen_codex():
    body = {
        "plan_type": "plus",
        "rate_limit": {
            "allowed": True,
            "limit_reached": False,
            "primary_window": {"used_percent": 27, "limit_window_seconds": 604800, "reset_at": 1793599978},
            "secondary_window": None,
        },
        "credits": {"balance": "0"},
    }
    s = codex_summary(body)
    assert s["plan"] == "plus" and s["used_percent"] == 27
    assert s["windows"][0]["window"] == "semanal"


def test_resumen_antigravity():
    body = {
        "models": {
            "gemini-3-flash": {"quotaInfo": {"remainingFraction": 0.75, "resetTime": "2026-11-14T00:00:00Z"}},
            "chat_1": {},
        }
    }
    s = antigravity_summary(body)
    assert s["used_percent"] == 25.0
    assert [m["model"] for m in s["models"]] == ["gemini-3-flash"]
