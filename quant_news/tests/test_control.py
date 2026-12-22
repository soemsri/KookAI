"""Live control flow against the built-in mock server:
Play/Pause/Resume/Stop&Drain, Repair Failed, 429-retry vs 403-blocked."""
import time

import pytest

from app.config import CrawlerSettings
from app.engine import Engine
from app.fetch import LadderFetcher
from app.queue import JobQueue
from conftest import wait_for


def test_play_pause_no_new_claims(engine, db, store, mock):
    """Pause must stop NEW claims but let the in-flight page finish."""
    st = store.get()
    st.workers = 1  # deterministic: exactly one in-flight page
    store.save(st)
    q = JobQueue(db)
    q.seed("r", mock.base, f"{mock.base}/quiet", 1)        # 2s in-flight, no links
    for i in range(3):
        q.seed("r", mock.base, f"{mock.base}/article/{i}", 1)

    r = engine.start()
    assert r["ok"]
    # global counts: the test's jobs carry run_id "r", engine metrics are run-scoped
    assert wait_for(lambda: q.counts().get("running", 0) == 1, timeout=10), "job never started"
    engine.pause()
    assert engine.state == "paused"

    # while paused: no new work may be claimed; the in-flight page finishes
    time.sleep(1.0)
    running = q.list_jobs("running")
    assert len(running) <= 1
    time.sleep(1.5)  # quiet page finishes during this window
    assert q.counts().get("success", 0) >= 1   # in-flight page completed despite pause
    pending_during_pause = len(q.list_jobs("pending"))
    time.sleep(1.0)
    assert len(q.list_jobs("pending")) == pending_during_pause  # no new claims while paused

    engine.resume()
    assert engine.state == "running"
    assert wait_for(lambda: q.counts().get("success", 0) >= 4, timeout=20)
    engine.stop_and_drain()


def test_stop_and_drain(engine, db, store, mock):
    st = store.get()
    st.workers = 1
    store.save(st)
    q = JobQueue(db)
    q.seed("r", mock.base, f"{mock.base}/quiet", 1)        # in-flight, no discovery
    for i in range(5):
        q.seed("r", mock.base, f"{mock.base}/article/{i}", 1)

    engine.start()
    assert wait_for(lambda: q.counts().get("running", 0) == 1, timeout=10)
    res = engine.stop_and_drain()
    assert res["ok"]
    assert res["cancelled"] >= 1          # queued work cancelled
    assert engine.state == "stopped"
    # the in-flight page completed safely → exactly one success, nothing running
    counts = q.counts()
    assert counts.get("running", 0) == 0
    assert counts.get("success", 0) == 1
    assert q.claim("late-worker") is None  # queue fully drained (1 success + 5 cancelled)


def test_repair_failed_button(engine, db, mock):
    q = JobQueue(db)
    q.seed("r", mock.base, f"{mock.base}/article/1", 0)  # retries exhausted → failed
    job = q.claim("w")
    # generic failure with exhausted retries → repairable 'failed'
    q.fail(job["id"], job["lease_token"], job["fence_token"], "timeout", None, retryable=True)
    # blocked + 404 must stay out
    q.seed("r", mock.base, f"{mock.base}/forbidden", 1)
    j2 = q.claim("w")
    q.fail(j2["id"], j2["lease_token"], j2["fence_token"], "HTTP 403", 403, retryable=False)
    q.seed("r", mock.base, f"{mock.base}/gone", 1)
    j3 = q.claim("w")
    q.fail(j3["id"], j3["lease_token"], j3["fence_token"], "HTTP 404", 404, retryable=False)

    res = engine.repair_failed()
    assert res["requeued"] == 1
    # repair may auto-start a run (engine was idle) — the re-queued job must
    # leave 'failed' and become pending/running/success; blocked & 404 stay put
    assert wait_for(lambda: [j for j in q.list_jobs()
                             if "article/1" in j["url"]][0]["status"] != "failed", timeout=15)
    statuses = {j["url"]: j["status"] for j in q.list_jobs()}
    assert statuses[f"{mock.base}/article/1"] in ("pending", "running", "success")
    assert statuses[f"{mock.base}/forbidden"] == "blocked"
    assert statuses[f"{mock.base}/gone"] == "failed"
    engine.stop_and_drain()


def test_429_retries_then_succeeds(engine, db, mock):
    q = JobQueue(db)
    q.seed("r", mock.base, f"{mock.base}/ratelimited", 2)
    engine.start()
    assert wait_for(lambda: q.counts().get("success", 0) >= 1, timeout=30), \
        "429 should retry (Retry-After honored) then succeed"
    # target by URL — the success page's discovery may seed higher-id jobs
    job = next(j for j in q.list_jobs() if j["url"].endswith("/ratelimited"))
    assert job["attempts"] >= 1  # first attempt hit 429 and was re-queued
    assert job["status"] == "success"
    engine.stop_and_drain()


def test_403_blocked_immediately_no_retry(engine, db, mock):
    q = JobQueue(db)
    q.seed("r", mock.base, f"{mock.base}/forbidden", 3)  # retries allowed…
    engine.start()
    assert wait_for(lambda: q.counts().get("blocked", 0) >= 1, timeout=20)
    job = [j for j in q.list_jobs() if "forbidden" in j["url"]][0]
    assert job["status"] == "blocked"
    assert job["attempts"] == 1  # …but hard block stops after ONE attempt
    assert job["http_status"] == 403
    engine.stop_and_drain()


def test_ssrf_redirect_hop_blocked_in_pipeline(db, store, mock):
    """Fetcher with sandbox loopback DISABLED must refuse the loopback target."""
    s = store.get()
    s.sandbox_allow_loopback = False
    s.delay_ms = 0
    s.robots_policy = "audit"
    store.save(s)
    from app.ratelimit import DomainRateLimiter
    f = LadderFetcher(s, db, DomainRateLimiter(), lambda k, m, lv="info": None)
    res = f.fetch(f"{mock.base}/redirect-ssrf")
    assert not res.ok
    assert "SSRF" in res.error or res.error_kind == "blocked"


def test_workers_config_range_enforced(store):
    from pydantic import ValidationError
    s = store.get()
    with pytest.raises(ValidationError):
        s.workers = 9
    with pytest.raises(ValidationError):
        s.workers = 0