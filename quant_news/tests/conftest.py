"""Shared fixtures: temp DB, mock target server, engine wired to a TestClient."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from app.config import CrawlerSettings, SettingsStore  # noqa: E402
from app.db import Database  # noqa: E402
from app.engine import Engine  # noqa: E402


@pytest.fixture()
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


@pytest.fixture()
def store(db):
    return SettingsStore(db)


@pytest.fixture()
def settings(db, store):
    """Sandbox-friendly settings: loopback allowed, fast pacing."""
    s = store.get()
    s.sandbox_allow_loopback = True
    s.delay_ms = 10
    s.jitter_ms = 0
    s.timeout_ms = 5000
    s.max_retries = 1
    s.workers = 2
    s.noise_profile = "aggressive"
    s.robots_policy = "audit"  # mock server has no robots.txt; keep tests fast
    store.save(s)
    return s


@pytest.fixture()
def mock():
    import socket

    from app.mockserver import MockServer
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    m = MockServer(port=port)
    m.start()
    yield m
    m.stop()


@pytest.fixture()
def engine(db, store, settings):
    e = Engine(db, store)
    yield e
    if e.state in ("running", "paused", "draining"):
        e.stop_and_drain()


@pytest.fixture()
def client(db, store, engine):
    from fastapi.testclient import TestClient
    from app.api import create_app
    app = create_app(db, engine, store)
    with TestClient(app) as c:
        yield c


def wait_for(cond, timeout=30.0, interval=0.2):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(interval)
    return False