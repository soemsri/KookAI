"""Health + metrics endpoints and structured logging file."""
from conftest import auth, register


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metrics_counts_requests_and_latency(client):
    before = client.get("/metrics").json()
    # The first /metrics call reports 0 because the counter increments after
    # the response body is serialized; it (and every later request) is counted.
    assert before["requests_total"] == 0

    client.get("/health")                      # +1
    token = register(client, "metrics-user")   # +2 (register POST + login POST)
    client.get("/api/auth/me", headers=auth(token))  # +1
    # plus the first /metrics request itself, already counted: +1

    after = client.get("/metrics").json()
    assert after["requests_total"] == before["requests_total"] + 5
    assert after["avg_latency_ms"] >= 0
    assert after["uptime_seconds"] >= 0
    assert after["rate_limit_per_minute"] == 60


def test_log_file_written(tmp_path, make_client):
    """Structured logging lands in <log_dir>/app.log (stdout too)."""
    c, application = make_client()
    log_file = tmp_path / "logs" / "app.log"
    # force a flush-friendly read: the FileHandler was created at app startup
    c.get("/health")
    import logging
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.FileHandler):
            h.flush()
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "TaskForge" in content or "logging configured" in content