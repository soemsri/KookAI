"""Frontend serving: SPA index at / + static asset mount.

The backend API/WS behavior is covered by the other test files; these tests
only pin down that the static frontend is served and does not shadow API
routes.
"""
from __future__ import annotations


def test_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "TaskForge" in r.text
    assert "/static/app.js" in r.text


def test_static_assets_served(client):
    for path in ("/static/app.js", "/static/styles.css"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert len(r.content) > 0


def test_static_mount_does_not_shadow_api(client):
    # Unknown API paths must still hit the API router (401/404 JSON),
    # not fall through to the static mount.
    r = client.get("/api/auth/me")
    assert r.status_code == 401
    r = client.get("/api/projects/999999/tasks")
    assert r.status_code == 401
    # A path under /static that doesn't exist is a plain 404 from StaticFiles.
    r = client.get("/static/nope.js")
    assert r.status_code == 404


def test_ops_routes_still_work(client):
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
