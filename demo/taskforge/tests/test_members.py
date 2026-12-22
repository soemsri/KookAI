"""Membership: invite by username, role permissions (owner/editor/viewer)."""
from conftest import auth, register


def test_owner_invites_by_username(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]

    r = c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "editor"}, headers=auth(t_alice))
    assert r.status_code == 201
    assert r.json() == {"user_id": 2, "username": "bob", "role": "editor"}

    # bob can now see the project
    assert c.get(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 200


def test_invite_unknown_user_404(client, alice):
    c, token = alice
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(token)).json()["id"]
    r = c.post(f"/api/projects/{pid}/members", json={"username": "nobody"}, headers=auth(token))
    assert r.status_code == 404


def test_invite_duplicate_409(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))
    r = c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))
    assert r.status_code == 409


def test_only_owner_can_invite(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "editor"}, headers=auth(t_alice))
    # editor cannot invite carol
    r = c.post(f"/api/projects/{pid}/members", json={"username": "carol"}, headers=auth(t_bob))
    assert r.status_code == 403


def test_viewer_is_read_only(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "viewer"}, headers=auth(t_alice))

    # read OK
    assert c.get(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 200
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "t"}, headers=auth(t_alice)).json()["id"]
    assert c.get(f"/api/projects/{pid}/tasks/{tid}", headers=auth(t_bob)).status_code == 200

    # writes forbidden
    assert c.post(f"/api/projects/{pid}/tasks", json={"title": "x"}, headers=auth(t_bob)).status_code == 403
    assert c.patch(
        f"/api/projects/{pid}/tasks/{tid}", json={"title": "y", "version": 1}, headers=auth(t_bob)
    ).status_code == 403
    assert c.delete(f"/api/projects/{pid}/tasks/{tid}", headers=auth(t_bob)).status_code == 403
    assert c.patch(f"/api/projects/{pid}", json={"name": "z"}, headers=auth(t_bob)).status_code == 403


def test_editor_can_write(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "editor"}, headers=auth(t_alice))
    assert c.post(f"/api/projects/{pid}/tasks", json={"title": "x"}, headers=auth(t_bob)).status_code == 201


def test_owner_cannot_be_removed_or_demoted(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "editor"}, headers=auth(t_alice))

    # alice cannot remove herself (she is owner) nor change own role
    assert c.delete(f"/api/projects/{pid}/members/1", headers=auth(t_alice)).status_code == 422
    assert c.patch(f"/api/projects/{pid}/members/1", json={"role": "editor"}, headers=auth(t_alice)).status_code == 422
    # bob (editor) cannot remove the owner
    assert c.delete(f"/api/projects/{pid}/members/1", headers=auth(t_bob)).status_code == 403


def test_remove_member(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))
    assert c.delete(f"/api/projects/{pid}/members/2", headers=auth(t_alice)).status_code == 204
    # bob lost access entirely
    assert c.get(f"/api/projects/{pid}", headers=auth(t_bob)).status_code == 404


def test_change_member_role(client, alice, bob):
    c, t_alice = alice
    _, t_bob = bob
    pid = c.post("/api/projects", json={"name": "P"}, headers=auth(t_alice)).json()["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob", "role": "viewer"}, headers=auth(t_alice))
    r = c.patch(f"/api/projects/{pid}/members/2", json={"role": "editor"}, headers=auth(t_alice))
    assert r.status_code == 200 and r.json()["role"] == "editor"
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "t"}, headers=auth(t_alice)).json()["id"]
    assert c.delete(f"/api/projects/{pid}/tasks/{tid}", headers=auth(t_bob)).status_code == 204