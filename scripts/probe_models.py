"""
Genera el mapa de capacidades de todos los modelos vivos.

    python scripts/probe_models.py                    # sondas baratas
    python scripts/probe_models.py --websearch        # + búsqueda web (1 por modelo)
    python scripts/probe_models.py --images           # + generación de imagen (LENTO/CARO)
    python scripts/probe_models.py --out config/capabilities.generated.yaml

Sale un YAML con lo que cada modelo sabe hacer, medido, más un reporte de deriva
(vivo-pero-sin-mapear). Pensado para correr programado; aquí es el arranque manual.

Requiere el gateway configurado (lee .env). Cada capacidad es una llamada mínima:
barato salvo --images.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.core.config import get_settings  # noqa: E402
from src.modules.backends.ollama import OllamaBackend  # noqa: E402
from src.modules.backends.registry import BackendRegistry  # noqa: E402
from src.modules.observability.pricing import load_pricing  # noqa: E402
from src.modules.providers.cliproxy.client import CliproxyClient  # noqa: E402
from src.modules.routing.config import load_routing  # noqa: E402
from src.modules.routing.prober import (  # noqa: E402
    ALWAYS_PROBED,
    carry_forward,
    detect_drift,
    probe_all,
    to_serializable,
)
from src.modules.routing.tiers import load_tiers  # noqa: E402


def _curated_ids() -> set[str]:
    """Todo id de modelo escrito a mano: cadenas de rutas y `order` de tiers.

    Son los dos sitios que el prober NO genera, y por eso los únicos donde un
    modelo retirado puede quedarse indefinidamente.
    """
    table = load_routing()
    tiers = load_tiers()
    curados = {
        model
        for route, chain in table.routes.items()
        # `evaluate` queda fuera: sus ids (`vercel/…`, `openrouter/…`) nombran
        # agregadores, no modelos de un backend que este script sondee, así que
        # figurarían como muertos en cada barrido y la alarma se volvería ruido.
        if route != "evaluate"
        for model in chain
    }
    curados |= {model for policy in tiers.policies.values() for model in policy.order}
    # El destino de un alias también es curado: si muere, el alias manda al
    # cliente a otro id muerto y la red de la cadena es lo único que lo salva.
    curados |= set(table.aliases.values())
    return curados


def _cost_note(model: str, family: str) -> str:
    """Anota el costo del mapa, reusando pricing.yaml. Los precios son estimados
    y están marcados como tal en pricing.yaml; aquí sólo se refleja."""
    rate, source = load_pricing().rate_for(model, family)
    if rate is None:
        return "sin-precio"
    return f"in={rate.get('input')} out={rate.get('output')} ({source})"


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--websearch", action="store_true", help="probar búsqueda web")
    parser.add_argument("--images", action="store_true", help="probar imagen (LENTO)")
    parser.add_argument(
        "--image-models",
        default="",
        help="con --images, sondear imagen SÓLO en estos ids (coma); el resto conserva lo previo",
    )
    parser.add_argument("--out", default="config/capabilities.generated.yaml")
    args = parser.parse_args(argv[1:])

    settings = get_settings()
    cloud = CliproxyClient(
        base_url=settings.cliproxy_base_url,
        api_key=settings.cliproxy_api_key,
        timeout_seconds=settings.cliproxy_timeout_s,
        image_timeout_seconds=settings.cliproxy_image_timeout_s,
    )
    local = (
        OllamaBackend(base_url=settings.ollama_base_url) if settings.enable_backend_ollama else None
    )
    # El backend de la app web de Gemini también se sondea, si está activo: sin
    # estar en el mapa no existe para los tiers, y `fast`/`cheap` no podrían
    # elegirlo por más que esté en las cadenas de `routing.yaml`.
    gemini_web = None
    if settings.enable_backend_gemini_web and settings.gemini_web_secure_1psid:
        from src.modules.backends.gemini_web import GeminiWebBackend

        gemini_web = GeminiWebBackend(
            secure_1psid=settings.gemini_web_secure_1psid,
            secure_1psidts=settings.gemini_web_secure_1psidts,
            timeout_s=settings.gemini_web_timeout_s,
            cookie_cache_dir=str(Path(settings.gemini_web_cookie_cache_dir).expanduser()),
        )

    registry = BackendRegistry(cloud=cloud, local=local, gemini_web=gemini_web)

    expensive = set()
    if args.websearch:
        expensive.add("websearch")
    if args.images:
        expensive.add("image")

    print(f"Sondeando modelos vivos (caras: {sorted(expensive) or 'ninguna'})...\n")
    out = REPO / args.out
    previous = {}
    if out.exists():
        previous = (yaml.safe_load(out.read_text()) or {}).get("models") or {}

    image_only = frozenset(m.strip() for m in args.image_models.split(",") if m.strip()) or None
    cards = await probe_all(
        registry,
        include_expensive=frozenset(expensive),
        previous=previous,
        image_only=image_only,
    )

    # Lo no sondeado hoy se hereda del mapa anterior: un barrido barato no debe
    # borrar la capacidad de imagen que fijó uno completo.
    carry_forward(cards, previous, probed=ALWAYS_PROBED | frozenset(expensive))

    for c in sorted(cards, key=lambda c: (c.hosted, c.id)):
        cost = _cost_note(c.id, c.family)
        lat = f"{c.chat_latency_s}s" if c.chat_latency_s is not None else "-"
        print(f"  [{c.hosted:5}] {c.id:30} {lat:>7}  {cost:24}  → {', '.join(c.can) or '(nada)'}")

    payload = to_serializable(cards)
    out.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    print(f"\nMapa escrito en {out}")

    live_ids = {c.id for c in cards}
    # Contra el mapa ANTERIOR, y no contra el que se acaba de escribir: `payload`
    # sale de `cards`, así que comparar los dos daba conjuntos idénticos y la
    # alarma decía "sin deriva" siempre, incluso el día que el roster cambió.
    drift = detect_drift(live_ids=live_ids, mapped_ids=set(previous))
    if drift["live_unmapped"]:
        print(f"\n⚠ ALARMA DE DERIVA — vivos sin mapear: {drift['live_unmapped']}")
    if drift["mapped_dead"]:
        print(f"⚠ ALARMA DE DERIVA — estaban en el mapa y ya no responden: {drift['mapped_dead']}")

    # Lo que de verdad rompe una petición: un id CURADO A MANO que ya no existe
    # upstream. El mapa se regenera solo y por eso nunca lo delata, pero las
    # cadenas de `routing.yaml` y el `order` de un tier de calidad se escriben a
    # mano y envejecen en silencio: el gateway sigue pidiendo un modelo que el
    # upstream rechaza con 400 hasta que alguien lee los logs.
    #
    # Un backend apagado en este barrido también aparece acá (sus modelos no se
    # sondearon): es ruido honesto, y preferible a callarse un id muerto.
    curated_dead = sorted(_curated_ids() - live_ids)
    if curated_dead:
        print(f"⚠ ALARMA DE DERIVA — curados a mano y muertos: {curated_dead}")

    if not (drift["live_unmapped"] or drift["mapped_dead"] or curated_dead):
        print("\n✓ sin deriva: el roster vivo, el mapa y las cadenas coinciden")

    await cloud.aclose()
    if local:
        await local.aclose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv)))
