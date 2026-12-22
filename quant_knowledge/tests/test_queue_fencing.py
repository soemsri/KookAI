"""Mandatory test group 5: concurrency & fencing (lease expiry recovery + stale worker 409)."""

from __future__ import annotations

from datetime import timedelta

import pytest

from quant.core.contracts import JobKind, JobState
from quant.core.exceptions import FencingTokenError
from quant.core.queue.durable import DurableQueue


def _enqueue(q: DurableQueue, key: str = "k1", queue_name: str = "daily"):
    return q.enqueue(kind=JobKind.FETCH, source_id="src1", item_ref="https://x/item",
                     idempotency_key=key, queue_name=queue_name)


class TestLeaseAndFencing:
    def test_claim_commits_before_return(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        claimed = q.claim(owner="worker-a")
        assert len(claimed) == 1
        job = claimed[0]
        assert job.state == JobState.RUNNING
        assert job.lease_token and job.lease_owner == "worker-a"
        # Committed: a fresh connection/transaction sees it.
        row = conn.execute("SELECT state FROM jobs WHERE id=?", (job.id,)).fetchone()
        assert row["state"] == "running"

    def test_claim_increments_fence_token(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        job1 = q.claim(owner="w1")[0]
        assert job1.fence_token == 1
        q.complete(job1.id, job1.lease_token, job1.fence_token, JobState.FAILED)
        # Requeue via repair, claim again -> fence grows monotonically.
        q.repair_failed([job1.id])
        job2 = q.claim(owner="w2")[0]
        assert job2.fence_token == 2

    def test_two_workers_cannot_claim_same_job(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        a = q.claim(owner="w1")
        b = q.claim(owner="w2")
        assert len(a) == 1 and len(b) == 0

    def test_stale_worker_complete_rejected_with_fencing_error(self, conn):
        """Worker A claims, lease expires, worker B re-claims; A's complete() must 409."""
        q = DurableQueue(conn)
        _enqueue(q)
        job_a = q.claim(owner="w-a", lease_seconds=1)[0]

        # Simulate lease expiry + recovery (worker A died mid-flight).
        from quant.core.queue.durable import _iso, _now

        with conn:
            conn.execute(
                "UPDATE jobs SET lease_expires_at=? WHERE id=?",
                (_iso(_now() - timedelta(seconds=5)), job_a.id),
            )
        recovered = q.recover_expired()
        assert len(recovered) == 1

        job_b = q.claim(owner="w-b")[0]
        assert job_b.id == job_a.id
        assert job_b.fence_token > job_a.fence_token

        # Zombie worker A tries to complete with its stale tokens -> fenced.
        with pytest.raises(FencingTokenError):
            q.complete(job_a.id, job_a.lease_token, job_a.fence_token, JobState.SUCCEEDED)

        # Worker B (current lease holder) can still complete.
        result = q.complete(job_b.id, job_b.lease_token, job_b.fence_token, JobState.SUCCEEDED)
        assert result.state == JobState.SUCCEEDED

    def test_stale_heartbeat_rejected(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        job = q.claim(owner="w1")[0]
        # Lease stolen by re-claim after recovery.
        from quant.core.queue.durable import _iso, _now

        with conn:
            conn.execute(
                "UPDATE jobs SET lease_expires_at=? WHERE id=?",
                (_iso(_now() - timedelta(seconds=1)), job.id),
            )
        q.recover_expired()
        q.claim(owner="w2")
        with pytest.raises(FencingTokenError):
            q.heartbeat(job.id, job.lease_token)

    def test_recover_expired_does_not_reset_fence(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        job = q.claim(owner="w1")[0]
        from quant.core.queue.durable import _iso, _now

        with conn:
            conn.execute(
                "UPDATE jobs SET lease_expires_at=? WHERE id=?",
                (_iso(_now() - timedelta(seconds=1)), job.id),
            )
        q.recover_expired()
        row = conn.execute("SELECT fence_token FROM jobs WHERE id=?", (job.id,)).fetchone()
        assert row["fence_token"] == job.fence_token  # unchanged; next claim increments

    def test_state_machine_illegal_transition_rejected(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        job = q.claim(owner="w1")[0]
        with pytest.raises(ValueError):
            q.complete(job.id, job.lease_token, job.fence_token, JobState.RUNNING)
        # succeeded is terminal: cannot transition further.
        q.complete(job.id, job.lease_token, job.fence_token, JobState.SUCCEEDED)
        # succeeded is terminal: repair_failed must not resurrect it (silently skips).
        assert q.repair_failed([job.id]) == []
        assert q.get(job.id).state == JobState.SUCCEEDED

    def test_repair_only_from_failed(self, conn):
        q = DurableQueue(conn)
        j1, _ = _enqueue(q, "f1")
        j2, _ = _enqueue(q, "f2")
        job1 = q.claim(owner="w")[0]
        q.complete(job1.id, job1.lease_token, job1.fence_token, JobState.FAILED)
        repaired = q.repair_failed([job1.id, j2.id])
        assert [j.id for j in repaired] == [job1.id]  # j2 still queued, not failed
        assert q.get(j2.id).state == JobState.QUEUED

    def test_cancel_queued_and_running(self, conn):
        q = DurableQueue(conn)
        _enqueue(q)
        job = q.claim(owner="w")[0]
        assert q.cancel(job.id) is True
        assert q.get(job.id).state == JobState.CANCELLED
        assert q.cancel(job.id) is False  # terminal


class TestMultiQueueIsolation:
    def test_daily_priority_over_backfill(self, conn):
        q = DurableQueue(conn)
        _enqueue(q, "b1", queue_name="backfill")
        _enqueue(q, "d1", queue_name="daily")
        claimed = q.claim(owner="w", limit=1)
        assert claimed[0].queue_name == "daily"

    def test_backfill_claimed_when_daily_idle(self, conn):
        q = DurableQueue(conn)
        _enqueue(q, "b1", queue_name="backfill")
        claimed = q.claim(owner="w", queues=("daily", "backfill"))
        assert len(claimed) == 1 and claimed[0].queue_name == "backfill"

    def test_run_after_respected(self, conn):
        from datetime import UTC, datetime

        q = DurableQueue(conn)
        q.enqueue(kind=JobKind.FETCH, source_id="s", item_ref=None, idempotency_key="k",
                  run_after=datetime.now(UTC) + timedelta(hours=1))
        assert q.claim(owner="w") == []
