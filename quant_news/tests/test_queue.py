"""Durable queue: idempotency_key UNIQUE, lease + fence (409), repair rules."""
import time

import pytest

from app.db import FencedError
from app.queue import JobQueue


def test_idempotency_key_unique(db):
    q = JobQueue(db)
    assert q.seed("run1", "https://a.com", "https://a.com/x", 2) is True
    # same key again → no-op, not a duplicate row
    assert q.seed("run1", "https://a.com", "https://a.com/x", 2) is False
    rows = db.query_all("SELECT * FROM jobs")
    assert len(rows) == 1


def test_claim_and_complete(db):
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/1", 2)
    job = q.claim("w0")
    assert job is not None and job["status"] == "pending"
    q.complete(job["id"], job["lease_token"], job["fence_token"])
    assert db.query_one("SELECT status FROM jobs WHERE id=?", (job["id"],))["status"] == "success"
    assert q.claim("w0") is None


def test_stale_worker_fenced_with_409(db):
    """Worker A claims; lease expires; worker B reclaims (fence+1).
    Worker A's late commit must be rejected — surfaced as 409."""
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/1", 2)
    job_a = q.claim("workerA")
    # simulate crash: lease expiry in the past
    db.execute("UPDATE jobs SET leased_until=? WHERE id=?",
               (time.time() - 10, job_a["id"]))
    db.commit()
    job_b = q.claim("workerB")
    assert job_b is not None
    assert job_b["fence_token"] == job_a["fence_token"] + 1  # monotonic fence
    # worker A tries to commit with its stale lease/fence → FencedError (409)
    with pytest.raises(FencedError) as ei:
        q.complete(job_a["id"], job_a["lease_token"], job_a["fence_token"])
    assert "409" in str(ei.value)
    # worker B (current fence) still succeeds
    q.complete(job_b["id"], job_b["lease_token"], job_b["fence_token"])
    assert db.query_one("SELECT status FROM jobs WHERE id=?", (job_b["id"],))["status"] == "success"


def test_429_retry_then_success_path(db):
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/1", 2)
    job = q.claim("w")
    status = q.fail(job["id"], job["lease_token"], job["fence_token"],
                    "HTTP 429", 429, retryable=True, backoff_s=0)
    assert status == "pending"  # re-queued for retry
    job2 = q.claim("w")
    assert job2["attempts"] == 1
    q.complete(job2["id"], job2["lease_token"], job2["fence_token"])


def test_exhausted_retries_fail(db):
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/1", 0)  # no retries allowed
    job = q.claim("w")
    status = q.fail(job["id"], job["lease_token"], job["fence_token"],
                    "timeout", retryable=True)
    assert status == "failed"


def test_blocked_not_retried(db):
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/1", 3)
    job = q.claim("w")
    status = q.fail(job["id"], job["lease_token"], job["fence_token"],
                    "HTTP 403 captcha", 403, retryable=False)
    assert status == "blocked"
    assert q.claim("w") is None  # blocked jobs never re-queued


def test_repair_excludes_blocked_and_404(db):
    q = JobQueue(db)
    q.seed("r", "s", "https://a.com/ok-fail", 0)      # retries exhausted → failed
    q.seed("r", "s", "https://a.com/blocked", 1)
    q.seed("r", "s", "https://a.com/gone", 1)

    # fail one job at a time, deterministic by id order
    for frag, err, code, ret in [("ok-fail", "timeout", None, True),
                                 ("blocked", "HTTP 403 captcha", 403, False),
                                 ("gone", "HTTP 404", 404, False)]:
        job = q.claim("w")
        assert job is not None and frag in job["url"]
        q.fail(job["id"], job["lease_token"], job["fence_token"], err, code,
               retryable=ret)

    statuses = {r["url"]: r["status"] for r in db.query_all("SELECT * FROM jobs")}
    assert statuses["https://a.com/ok-fail"] == "failed"
    assert statuses["https://a.com/blocked"] == "blocked"
    assert statuses["https://a.com/gone"] == "failed"

    n = q.repair_failed()
    assert n == 1  # only the generic failure; blocked & 404 excluded
    after = {r["url"]: r["status"] for r in db.query_all("SELECT * FROM jobs")}
    assert after["https://a.com/ok-fail"] == "pending"
    assert after["https://a.com/blocked"] == "blocked"
    assert after["https://a.com/gone"] == "failed"


def test_stop_and_drain_cancels_pending(db):
    q = JobQueue(db)
    for i in range(3):
        q.seed("r", "s", f"https://a.com/{i}", 1)
    j0 = q.claim("w")  # one in-flight
    cancelled = q.cancel_pending()
    assert cancelled == 2
    assert q.claim("w") is None  # nothing left to claim
    q.complete(j0["id"], j0["lease_token"], j0["fence_token"])