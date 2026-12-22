"""Shared fixtures: a fresh SQLite database + app per test, plus helpers."""
from __future__ import annotations

import sys
from pathlib import Path

# Make `import app...` work regardless of where pytest is invoked from.
ROOT = Path(__file__).resolve().parents[1]  # demo/taskforge
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def make_client(tmp_path):
    """Factory: build an isolated app (fresh SQLite file) + TestClient."""

    def _make(rate_limit_per_minute: int = 60):
        settings = Settings(
            jwt_secret="test-secret-0123456789abcdef0123456789",
            database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
            log_dir=tmp_path / "logs",
            rate_limit_per_minute=rate_limit_per_minute,
        )
        application = create_app(settings)
        return TestClient(application), application

    return _make


@pytest.fixture
def client(make_client):
    c, _ = make_client()
    return c


# ---------- helpers ----------

def register(client: TestClient, username: str, password: str = "pass123") -> str:
    r = client.post(
        "/api/auth/register", json={"username": username, "password": password}
    )
    assert r.status_code == 201, r.text
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def alice(client):
    token = register(client, "alice")
    return client, token


@pytest.fixture
def bob(client):
    token = register(client, "bob")
    return client, token


@pytest.fixture
def project(client, alice):
    c, token = alice
    r = c.post("/api/projects", json={"name": "Alpha", "description": "demo"}, headers=auth(token))
    assert r.status_code == 201, r.text
    return r.json()