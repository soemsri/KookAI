"""Multi-tenant project isolation + project CRUD."""
from conftest import auth, register


def test_create_project_makes_owner_member(client, alice):
    c, token = alice
    r = c.post("/api/projects", json={"name": "P1"}, headers=auth(token))
    assert r.status_code == 201
    body = r.json()
    assert body["my_role"] == "owner"
    members = c.get(f"/api/projects/{body['id']}/members", headers=auth(token)).json()
    assert len(members) == 1 and members[0]["role"] == "owner"


def test_list_projects_only_shows_mine(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    c.post("/api/projects", json={"name": "AliceProj"}, headers=auth(t_alice))
    c.post("/api/projects", json={"name": "BobProj"}, headers=auth(t_bob))

    alice_projects = c.get("/api/projects", headers=auth(t_alice)).json()
    bob_projects = c.get("/api/projects", headers=auth(t_bob)).json()
    assert [p["name"] for p in alice_projects] == ["AliceProj"]
    assert [p["name"] for p in bob_projects] == ["BobProj"]


def test_other_user_cannot_read_project(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "Secret"}, headers=auth(t_alice)).json()["id"]

    # 404 (not 403) so existence is not leaked
    assert c.get(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 404
    assert c.get(f"/api/projects/{pid}/tasks", headers=auth(t_bob)).status_code == 404
    assert c.get(f"/api/projects/{pid}/members", headers=auth(t_bob)).status_code == 404


def test_other_user_cannot_modify_project(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "Secret"}, headers=auth(t_alice)).json()["id"]

    assert c.patch(f"/api/projects/{pid}", json={"name": "hacked"}, headers=auth(t_bob)).status_code == 404
    assert c.delete(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 404
    # owner still sees the original name
    assert c.get(f"/api/projects/{pid}", headers=auth(t_alice)).json()["name"] == "Secret"


def test_update_project_by_owner(client, alice):
    c, token = alice
    pid = c.post("/api/projects", json={"name": "Old"}, headers=auth(token)).json()["id"]
    r = c.patch(f"/api/projects/{pid}", json={"name": "New", "description": "d"}, headers=auth(token))
    assert r.status_code == 200
    assert r.json()["name"] == "New"


def test_delete_project_owner_only(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "Doomed"}, headers=auth(t_alice)).json()["id"]

    # bob is not even a member -> 404; invite him first via direct DB-free path:
    # (he cannot be invited without owner action, so test editor case below)
    assert c.delete(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 404

    assert c.delete(f"/api/projects/{pid}", headers=auth(t_alice)).status_code == 204
    assert c.get(f"/api/projects/{pid}", headers=auth(t_alice)).status_code == 404


def test_nonexistent_project_404(client, alice):
    c, token = alice
    assert c.get("/api/projects/9999", headers=auth(token)).status_code == 404