#!/usr/bin/env python3
"""
proxima-admin — manejar las cuentas y el routing del gateway desde la terminal.

Sólo usa la biblioteca estándar: se copia a cualquier máquina de la red (la Mac,
por ejemplo) y corre con el python3 del sistema.

    export PROXIMA_URL=http://192.168.1.12:8000
    export PROXIMA_KEY=<una key de API_KEYS del gateway>

    proxima_admin.py accounts                 # cuentas, en orden de uso
    proxima_admin.py usage                    # cuota en vivo de cada cuenta
    proxima_admin.py usage laida              # detalle de una
    proxima_admin.py show ag-lucho            # detalle + modelos de una cuenta
    proxima_admin.py priority laida ag-lucho lucho
    proxima_admin.py disable lucho            # / enable lucho
    proxima_admin.py rename ag-lucho google
    proxima_admin.py models                   # qué modelo sirve cada cuenta
    proxima_admin.py model-off gpt-6-luna                 # en todo el gateway
    proxima_admin.py model-off gpt-6-luna --account laida # sólo en esa cuenta
    proxima_admin.py tiers [--route image]
    proxima_admin.py routes [--model gpt-6-sol]
    proxima_admin.py refresh

`--json` en cualquier comando muestra la respuesta cruda.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_URL = "http://192.168.1.12:8000"


def _request(method: str, path: str, body: Any = None) -> Any:
    base = os.environ.get("PROXIMA_URL", DEFAULT_URL).rstrip("/")
    key = os.environ.get("PROXIMA_KEY", "")
    if not key:
        sys.exit("Falta PROXIMA_KEY (una key de API_KEYS del gateway).")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        try:
            detail = json.load(exc).get("detail")
        except Exception:  # noqa: BLE001
            detail = exc.reason
        sys.exit(f"error {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"no se pudo conectar a {base}: {exc.reason}")


def _q(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _table(rows: list[list[Any]], headers: list[str]) -> None:
    cells = [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=False)))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=False)))


def _print_accounts(data: dict[str, Any]) -> None:
    rows = [
        [
            a["priority"],
            a["account"],
            a["provider"],
            a["email"],
            "sí" if a["enabled"] else "NO",
            a["status"],
            a["models_count"],
            f'{a["requests_ok"]}/{a["requests_failed"]}',
        ]
        for a in data["accounts"]
    ]
    _table(rows, ["#", "cuenta", "proveedor", "email", "activa", "estado", "modelos", "ok/fallos"])
    if data.get("unassigned_files"):
        print(f"\nsin nombre en accounts.yaml: {data['unassigned_files']}")


def _print_usage(u: dict[str, Any]) -> None:
    head = f"{u['account']} ({u['provider']})"
    if u.get("error"):
        print(f"{head}: {u['error']}")
        return
    if u["provider"] == "codex":
        extra = f"plan {u.get('plan')}, " + ("LÍMITE ALCANZADO" if u.get("limit_reached") else "con cuota")
        print(f"{head}: {extra}")
        for w in u.get("windows", []):
            print(f"    {w['window']:<8} {w['used_percent']:>5}% usado   reinicia {w['resets_at']}")
    else:
        print(f"{head}: máximo usado {u.get('used_percent')}%")
        for m in u.get("models", []):
            print(f"    {m['model']:<30} {m['used_percent']:>5}% usado   reinicia {m['resets_at']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="proxima_admin.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true", help="respuesta cruda")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("accounts", aliases=["ls"], help="cuentas en orden de uso")
    p = sub.add_parser("usage", help="cuota en vivo")
    p.add_argument("account", nargs="?")
    p = sub.add_parser("show", help="detalle y modelos de una cuenta")
    p.add_argument("account")
    p = sub.add_parser("priority", help="ver o cambiar el orden de uso")
    p.add_argument("order", nargs="*")
    for name in ("enable", "disable"):
        p = sub.add_parser(name, help=f"{name} una cuenta")
        p.add_argument("account")
    p = sub.add_parser("rename", help="renombrar una cuenta (cambia su prefijo)")
    p.add_argument("account")
    p.add_argument("new")
    sub.add_parser("models", help="modelos y qué cuentas los sirven")
    for name in ("model-off", "model-on"):
        p = sub.add_parser(name, help="apagar/prender un modelo")
        p.add_argument("model")
        p.add_argument("--account", help="sólo en esta cuenta")
    p = sub.add_parser("tiers", help="tiers y a qué resuelven")
    p.add_argument("--route", default="chat")
    p = sub.add_parser("routes", help="cadenas efectivas por ruta")
    p.add_argument("--model")
    sub.add_parser("refresh", help="releer CLIProxyAPI ya")

    args = parser.parse_args()
    raw = args.json

    def out(data: Any, printer: Any) -> None:
        print(json.dumps(data, indent=2, ensure_ascii=False)) if raw else printer(data)

    cmd = args.cmd
    if cmd in ("accounts", "ls"):
        out(_request("GET", "/admin/accounts"), _print_accounts)
    elif cmd == "refresh":
        out(_request("POST", "/admin/refresh"), _print_accounts)
    elif cmd == "usage":
        if args.account:
            out(_request("GET", f"/admin/accounts/{_q(args.account)}/usage"), _print_usage)
        else:
            out(_request("GET", "/admin/usage"), lambda d: [_print_usage(u) for u in d["accounts"]])
    elif cmd == "show":
        def show(a: dict[str, Any]) -> None:
            for k in ("account", "priority", "provider", "email", "enabled", "status", "prefix", "file"):
                print(f"{k:<10} {a.get(k)}")
            if a.get("excluded_models"):
                print(f"{'apagados':<10} {', '.join(a['excluded_models'])}")
            print(f"modelos ({a['models_count']}):")
            for m in a.get("models", []):
                print(f"    {m}")
        out(_request("GET", f"/admin/accounts/{_q(args.account)}"), show)
    elif cmd == "priority":
        if args.order:
            out(_request("PUT", "/admin/accounts/priority", {"order": args.order}), _print_accounts)
        else:
            out(_request("GET", "/admin/accounts"), lambda d: print(" → ".join(d["priority"])))
    elif cmd in ("enable", "disable"):
        out(
            _request("POST", f"/admin/accounts/{_q(args.account)}/{cmd}"),
            lambda a: print(f"{a['account']}: {'activa' if a['enabled'] else 'desactivada'}"),
        )
    elif cmd == "rename":
        out(
            _request("PUT", f"/admin/accounts/{_q(args.account)}/name", {"slug": args.new}),
            lambda a: print(f"ahora se llama {a['account']} (prefijo {a['prefix']})"),
        )
    elif cmd == "models":
        out(
            _request("GET", "/admin/models"),
            lambda d: _table(
                [[m["model"], "sí" if m["enabled"] else "NO", ", ".join(m["accounts"]) or "-"] for m in d["models"]],
                ["modelo", "activo", "cuentas (en orden)"],
            ),
        )
    elif cmd in ("model-off", "model-on"):
        action = "disable" if cmd == "model-off" else "enable"
        if args.account:
            path = f"/admin/accounts/{_q(args.account)}/models/{_q(args.model)}/{action}"
        else:
            path = f"/admin/models/{_q(args.model)}/{action}"
        out(_request("POST", path), lambda _d: print(f"{args.model}: {'apagado' if action == 'disable' else 'prendido'}"
                                                     + (f" en {args.account}" if args.account else " en todo el gateway")))
    elif cmd == "tiers":
        def tiers(d: dict[str, Any]) -> None:
            for t in d["tiers"]:
                how = "orden curado" if t["order"] else f"por {t['rank_by']}"
                print(f"{t['tier']} ({how}, ruta {t['route']}):")
                print("    " + (" → ".join(t["models"]) or "(sin modelos para esta ruta)"))
                if t["missing_from_map"]:
                    print(f"    ⚠ en el orden pero fuera del mapa: {t['missing_from_map']}")
        out(_request("GET", f"/admin/tiers?route={_q(args.route)}"), tiers)
    elif cmd == "routes":
        def routes(d: dict[str, Any]) -> None:
            for name, r in d["routes"].items():
                print(f"{name}:")
                print("    " + " → ".join(r["effective"]))
            if d["aliases"]:
                print("\nalias: " + ", ".join(f"{k} → {v}" for k, v in d["aliases"].items()))
        qs = f"?model={_q(args.model)}" if args.model else ""
        out(_request("GET", f"/admin/routes{qs}"), routes)


if __name__ == "__main__":
    main()
