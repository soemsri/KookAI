"""WebSocket live sync: authorization + create/update/delete broadcasts."""
import pytest
from starlette.websockets import WebSocketDisconnect

from conftest import auth, register


def test_member_receives_create_update_delete_events(client, alice, project):
    c, token = alice
    pid = project["id"]
    url = f"/ws/projects/{pid}?token={token}"
    with c.websocket_connect(url) as ws:
        tid = c.post(f"/api/projects/{pid}/tasks", json={"title": "live"}, headers=auth(token)).json()["id"]

        msg = ws.receive_json()
        assert msg["event"] == "task.created"
        assert msg["data"]["title"] == "live"

        c.patch(f"/api/projects/{pid}/tasks/{tid}", json={"status": "done", "version": 1}, headers=auth(token))
        msg = ws.receive_json()
        assert msg["event"] == "task.updated"
        assert msg["data"]["status"] == "done"

        c.delete(f"/api/projects/{pid}/tasks/{tid}", headers=auth(token))
        msg = ws.receive_json()
        assert msg["event"] == "task.deleted"
        assert msg["data"]["id"] == tid


def test_second_member_also_receives_events(client, alice, bob, project):
    c, t_alice = alice
    _, t_bob = bob
    pid = project["id"]
    c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))

    with c.websocket_connect(f"/ws/projects/{pid}?token={t_bob}") as ws_bob:
        c.post(f"/api/projects/{pid}/tasks", json={"title": "hi"}, headers=auth(t_alice))
        msg = ws_bob.receive_json()
        assert msg["event"] == "task.created"
        assert msg["data"]["title"] == "hi"


def test_invalid_token_rejected_1008(client, project):
    pid = project["id"]
    with client.websocket_connect(f"/ws/projects/{pid}?token=garbage") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1008


def test_non_member_rejected_1008(client, alice, bob, project):
    _, t_bob = bob
    pid = project["id"]
    with client.websocket_connect(f"/ws/projects/{pid}?token={t_bob}") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1008