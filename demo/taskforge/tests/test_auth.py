"""Auth: register/login/me, JWT protection, 401/403 handling."""
from conftest import auth, register


def test_register_success(client):
    r = client.post("/api/auth/register", json={"username": "carol", "password": "secret1"})
    assert r.status_code == 201
    body = r.json()
    assert body["username"] == "carol"
    assert "id" in body
    assert "password" not in body and "password_hash" not in body


def test_register_duplicate_username_conflict(client):
    register(client, "dave")
    r = client.post("/api/auth/register", json={"username": "dave", "password": "secret1"})
    assert r.status_code == 409


def test_register_validation_errors(client):
    r = client.post("/api/auth/register", json={"username": "ab", "password": "secret1"})
    assert r.status_code == 422  # too short
    r = client.post("/api/auth/register", json={"username": "ok", "password": "x"})
    assert r.status_code == 422  # password too short
    r = client.post("/api/auth/register", json={"username": "bad name!", "password": "secret1"})
    assert r.status_code == 422


def test_login_success_returns_jwt(client):
    register(client, "erin")
    r = client.post("/api/auth/login", json={"username": "erin", "password": "pass123"})
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"].count(".") == 2  # JWT shape


def test_login_wrong_password_401(client):
    register(client, "frank")
    r = client.post("/api/auth/login", json={"username": "frank", "password": "wrong"})
    assert r.status_code == 401


def test_login_unknown_user_401(client):
    r = client.post("/api/auth/login", json={"username": "ghost", "password": "whatever"})
    assert r.status_code == 401


def test_me_with_valid_token(client):
    token = register(client, "grace")
    r = client.get("/api/auth/me", headers=auth(token))
    assert r.status_code == 200
    assert r.json()["username"] == "grace"


def test_me_without_token_401(client):
    r = client.get("/api/auth/me")
    assert r.status_code == 401


def test_me_with_invalid_token_401(client):
    r = client.get("/api/auth/me", headers=auth("not.a.jwt"))
    assert r.status_code == 401


def test_protected_project_route_requires_auth(client):
    r = client.get("/api/projects")
    assert r.status_code == 401