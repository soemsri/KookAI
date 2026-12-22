"""Task CRUD, pagination, filtering, whitelisted sorting."""
from conftest import auth, register


def _mk_task(client, token, pid, **overrides):
    body = {"title": "t", **overrides}
    r = client.post(f"/api/projects/{pid}/tasks", json=body, headers=auth(token))
    assert r.status_code == 201, r.text
    return r.json()


def test_create_task_with_tags_and_defaults(client, alice, project):
    c, token = alice
    pid = project["id"]
    body = _mk_task(
        c, token, pid,
        title="Write tests",
        description="details",
        priority="high",
        tag_names=["qa", "urgent"],
    )
    assert body["status"] == "todo"
    assert body["priority"] == "high"
    assert body["version"] == 1
    assert sorted(t["name"] for t in body["tags"]) == ["qa", "urgent"]


def test_list_pagination(client, alice, project):
    c, token = alice
    pid = project["id"]
    for i in range(5):
        _mk_task(c, token, pid, title=f"task-{i}")
    r = c.get(f"/api/projects/{pid}/tasks", params={"page": 2, "per_page": 2}, headers=auth(token))
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 5
    assert body["pages"] == 3
    assert len(body["items"]) == 2
    r3 = c.get(f"/api/projects/{pid}/tasks", params={"page": 3, "per_page": 2}, headers=auth(token))
    assert len(r3.json()["items"]) == 1


def test_filter_by_status_and_priority(client, alice, project):
    c, token = alice
    pid = project["id"]
    _mk_task(c, token, pid, title="a", status="todo", priority="low")
    _mk_task(c, token, pid, title="b", status="in_progress", priority="high")
    _mk_task(c, token, pid, title="c", status="done", priority="high")

    r = c.get(f"/api/projects/{pid}/tasks", params={"status": "done"}, headers=auth(token))
    assert [t["title"] for t in r.json()["items"]] == ["c"]
    r = c.get(f"/api/projects/{pid}/tasks", params={"priority": "high"}, headers=auth(token))
    assert sorted(t["title"] for t in r.json()["items"]) == ["b", "c"]
    r = c.get(f"/api/projects/{pid}/tasks", params={"status": "nope"}, headers=auth(token))
    assert r.status_code == 422  # enum validation


def test_filter_by_tag(client, alice, project):
    c, token = alice
    pid = project["id"]
    _mk_task(c, token, pid, title="a", tag_names=["bug"])
    _mk_task(c, token, pid, title="b", tag_names=["feature"])
    r = c.get(f"/api/projects/{pid}/tasks", params={"tag": "bug"}, headers=auth(token))
    assert [t["title"] for t in r.json()["items"]] == ["a"]


def test_sorting_whitelist(client, alice, project):
    c, token = alice
    pid = project["id"]
    _mk_task(c, token, pid, title="banana")
    _mk_task(c, token, pid, title="apple")
    r = c.get(f"/api/projects/{pid}/tasks", params={"sort": "title"}, headers=auth(token))
    assert [t["title"] for t in r.json()["items"]] == ["apple", "banana"]
    r = c.get(f"/api/projects/{pid}/tasks", params={"sort": "-title"}, headers=auth(token))
    assert [t["title"] for t in r.json()["items"]] == ["banana", "apple"]


def test_invalid_sort_rejected_422(client, alice, project):
    c, token = alice
    pid = project["id"]
    # injection attempt must not reach SQL
    r = c.get(
        f"/api/projects/{pid}/tasks",
        params={"sort": "title; DROP TABLE tasks--"},
        headers=auth(token),
    )
    assert r.status_code == 422
    # table still fine afterwards
    assert c.get(f"/api/projects/{pid}/tasks", headers=auth(token)).status_code == 200


def test_get_single_task_and_cross_project_404(client, alice, project):
    c, token = alice
    pid = project["id"]
    task = _mk_task(c, token, pid)
    assert c.get(f"/api/projects/{pid}/tasks/{task['id']}", headers=auth(token)).status_code == 200
    other = c.post("/api/projects", json={"name": "Other"}, headers=auth(token)).json()["id"]
    assert c.get(f"/api/projects/{other}/tasks/{task['id']}", headers=auth(token)).status_code == 404


def test_update_and_delete_task(client, alice, project):
    c, token = alice
    pid = project["id"]
    task = _mk_task(c, token, pid, title="old")
    r = c.patch(
        f"/api/projects/{pid}/tasks/{task['id']}",
        json={"title": "new", "status": "done", "version": 1},
        headers=auth(token),
    )
    assert r.status_code == 200
    assert r.json()["title"] == "new"
    assert r.json()["version"] == 2

    assert c.delete(f"/api/projects/{pid}/tasks/{task['id']}", headers=auth(token)).status_code == 204
    assert c.get(f"/api/projects/{pid}/tasks/{task['id']}", headers=auth(token)).status_code == 404


def test_assignee_must_be_project_member(client, alice, bob, project):
    c, t_alice = alice
    _, t_bob = bob
    pid = project["id"]
    # bob is not a member -> 422
    r = c.post(
        f"/api/projects/{pid}/tasks",
        json={"title": "x", "assignee_id": 2},
        headers=auth(t_alice),
    )
    assert r.status_code == 422
    # invite bob, then assignment works
    c.post(f"/api/projects/{pid}/members", json={"username": "bob"}, headers=auth(t_alice))
    r = c.post(
        f"/api/projects/{pid}/tasks",
        json={"title": "x", "assignee_id": 2},
        headers=auth(t_alice),
    )
    assert r.status_code == 201
    assert r.json()["assignee_id"] == 2