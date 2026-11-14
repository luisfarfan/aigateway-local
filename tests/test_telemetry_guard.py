"""`/metrics` and `/api/v1/status` stay open to the machine itself and ask the network for a key."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.telemetry_guard import register_telemetry_guard
from src.core.config import get_settings

settings = get_settings()


@pytest.fixture
def app(monkeypatch) -> FastAPI:
    monkeypatch.setattr(type(settings), "valid_api_keys", property(lambda self: frozenset({"pxg-test"})))
    app = FastAPI()
    register_telemetry_guard(app)

    @app.get("/metrics")
    def metrics():
        return {"ok": True}

    @app.get(f"{settings.api_prefix}/status")
    def status():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"ok": True}

    return app


def test_la_red_sin_clave_no_lee_las_metricas(app):
    lan = TestClient(app, client=("192.168.1.30", 50000))
    assert lan.get("/metrics").status_code == 401
    assert lan.get(f"{settings.api_prefix}/status").status_code == 401


def test_la_red_con_clave_si(app):
    lan = TestClient(app, client=("192.168.1.30", 50000))
    assert lan.get("/metrics", headers={"Authorization": "Bearer pxg-test"}).status_code == 200
    assert lan.get(f"{settings.api_prefix}/status", headers={"X-API-Key": "pxg-test"}).status_code == 200


def test_la_propia_maquina_no_necesita_clave(app):
    local = TestClient(app, client=("127.0.0.1", 50000))
    assert local.get("/metrics").status_code == 200


def test_health_sigue_abierto(app):
    lan = TestClient(app, client=("192.168.1.30", 50000))
    assert lan.get("/health").status_code == 200
