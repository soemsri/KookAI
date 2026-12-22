"""Optimistic concurrency control via the task `version` field."""
from conftest import auth


def test_update_requires_version_field(client, alice, project):
    c, token = alice
    pid = project["id"]
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "t"}, headers=auth(token)).json()["id"]
    # missing `version` -> pydantic validation error
    r = c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"title": "x"}, headers=auth(token))
    assert r.status_code == 422


def test_stale_version_conflict_409(client, alice, project):
    c, token = alice
    pid = project["id"]
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "t"}, headers=auth(token)).json()["id"]

    # first update wins (v1 -> v2)
    r = c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"title": "v2", "version": 1}, headers=auth(token))
    assert r.status_code == 200
    assert r.json()["version"] == 2

    # stale client still on v1 -> 409
    r = c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"title": "stale", "version": 1}, headers=auth(token))
    assert r.status_code == 409
    assert "conflict" in r.json()["detail"].lower()

    # the winning write survived
    assert c.get(f"/api/projects/{pid}/tasks/{tid}", headers=auth(token)).json()["title"] == "v2"


def test_two_clients_same_version_second_loses(client, alice, bob, project):
    """Simulates two members editing the same task concurrently."""
    c, t_alice = alice
    _, t_bob = bob
    pid = project["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "shared"}, headers=auth(t_alice)).json()["id"]

    r_alice = c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"title": "from-alice", "version": 1}, headers=auth(t_alice))
    r_bob = c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"title": "from-bob", "version": 1}, headers=auth(t_bob))
    assert r_alice.status_code == 200
    assert r_bob.status_code == 409
    final = c.get(f"/api/projects/{pid}/tasks/{tid}", headers=auth(t_alice)).json()
    assert final["title"] == "from-alice"
    assert final["version"] == 2


def test_version_increments_on_every_update(client, alice, project):
    c, token = alice
    pid = project["id"]
    tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "t"}, headers=auth(token)).json()["id"]
    for expected in (2, 3, 4):
        r = c.patch(
            f"/api/projects/{pid}/tasks/{tid}",
            json={"description": "d", "version": expected - 1},
            headers=auth(token),
        )
        assert r.status_code == 200
        assert r.json()["version"] == expected