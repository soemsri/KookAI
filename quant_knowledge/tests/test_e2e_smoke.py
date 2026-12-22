"""Mandatory test group 10: E2E smoke on the local mock server.

Enqueue -> Worker Fetch -> Bronze -> Quality Gate -> Gold -> REST API Export.
Also exercises the SafeHttpClient defense chain against the mock routes
(403/429/404/410/bomb/redirect-SSRF/ETag-304) and the ingest API idempotency.
"""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from quant.core.contracts import (
    FetchOutcome,
    JobKind,
    JobState,
    Source,
    SourceStatus,
    SourceType,
    UrlKind,
)
from quant.core.ids import job_idempotency_key
from quant.core.queue.durable import DurableQueue
from quant.core.storage import bronze as bronze_repo
from quant.core.storage import gold as gold_repo
from quant.core.storage import sources as sources_repo
from quant.core.storage.db import connect


@pytest.fixture()
def e2e(env_sandbox, monkeypatch):
    """One DB shared by worker and API; settings from env_sandbox."""
    settings = env_sandbox
    conn = connect(settings.db_path)
    import quant.api.app as api_app

    monkeypatch.setattr(api_app, "_conn", conn)
    yield settings, conn
    conn.close()


class TestHttpClientDefenseChain:
    def test_article_fetch_ok(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}/article")
            assert r.outcome == FetchOutcome.OK
            assert r.status == 200
            assert "คอนโดริมแม่น้ำ" in (r.body or "")
            # Signed image URL preserved with query params.
            assert "x-amz-signature=abc123" in (r.body or "")
        finally:
            client.close()

    @pytest.mark.parametrize(
        "route, expected",
        [
            ("/403", FetchOutcome.BLOCKED),
            ("/429", FetchOutcome.RETRYABLE),
            ("/503", FetchOutcome.RETRYABLE),
            ("/404", FetchOutcome.NOT_FOUND),
            ("/410", FetchOutcome.GONE),
        ],
    )
    def test_status_classification(self, env_sandbox, mock_server, route, expected):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}{route}")
            assert r.outcome == expected, f"{route} -> {r.outcome}"
        finally:
            client.close()

    def test_429_surfaces_retry_after(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}/429")
            assert r.retry_after == 7
        finally:
            client.close()

    def test_gzip_bomb_blocked_by_guard(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}/bomb")
            assert r.outcome == FetchOutcome.BLOCKED
            assert "response_guard" in (r.reason or "")
        finally:
            client.close()

    def test_redirect_into_metadata_ip_blocked_per_hop(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}/redirect-ssrf")
            assert r.outcome == FetchOutcome.BLOCKED
            assert "ssrf" in (r.reason or "")
        finally:
            client.close()

    def test_redirect_chain_followed_manually(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            r = client.get(f"{mock_server}/redirect-start")
            assert r.outcome == FetchOutcome.OK
            assert r.url.endswith("/article")
        finally:
            client.close()

    def test_etag_304_not_modified(self, env_sandbox, mock_server):
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_sandbox)
        try:
            first = client.get(f"{mock_server}/etag")
            assert first.outcome == FetchOutcome.OK
            etag = (first.headers or {}).get("etag")
            assert etag == '"v1"'
            second = client.get(f"{mock_server}/etag-304", etag=etag)
            assert second.outcome == FetchOutcome.NOT_MODIFIED
        finally:
            client.close()

    def test_loopback_denied_without_sandbox_flag(self, env_default):
        # Production policy: even the mock server is unreachable.
        from quant.connectors.http_client import SafeHttpClient

        client = SafeHttpClient(settings=env_default)
        try:
            r = client.get("http://127.0.0.1:1/anything")
            assert r.outcome == FetchOutcome.BLOCKED
            assert "ssrf" in (r.reason or "")
        finally:
            client.close()


class TestFullPipeline:
    def test_enqueue_worker_bronze_gate_gold_export(self, e2e, mock_server):
        settings, conn = e2e
        queue = DurableQueue(conn)

        # 1. Register a sitemap source pointing at the mock server.
        source = Source(
            id="src_e2e",
            url=f"{mock_server}/sitemap.xml",
            source_type=SourceType.SITEMAP,
            url_kind=UrlKind.SITEMAP,
            status=SourceStatus.ACTIVE,
        )
        sources_repo.upsert_source(conn, source)

        # 2. Enqueue DISCOVER (day-bucket idempotency key).
        key = job_idempotency_key(source.url, "daily", date.today())
        job, created = queue.enqueue(
            kind=JobKind.DISCOVER, source_id=source.id, idempotency_key=key
        )
        assert created is True

        # 3. Run the real worker loop (claim -> fetch -> bronze -> gate -> gold).
        from quant.connectors.http_client import SafeHttpClient
        from quant.workers.http_worker import HttpWorker

        client = SafeHttpClient(settings=settings)
        worker = HttpWorker(conn, owner="e2e-worker", client=client, settings=settings)
        try:
            processed = worker.run_forever(poll_seconds=0.05, max_iterations=8)
        finally:
            client.close()
        assert processed >= 3  # discover + 2 item fetches

        # 4. Bronze holds raw rows for sitemap + both items.
        raw_rows = bronze_repo.list_raw_for_source(conn, source.id)
        assert len(raw_rows) >= 3

        # 5. Gold: the article passed the gate; /empty was quarantined.
        items, _ = gold_repo.list_content(conn, limit=50)
        assert len(items) == 1
        assert items[0]["source_url"].endswith("/article")
        assert items[0]["quality_status"] == "accepted"
        assert items[0]["title"]

        quarantined = conn.execute(
            "SELECT reason, rule_version FROM quarantine WHERE source_url LIKE '%/empty'"
        ).fetchall()
        assert len(quarantined) == 1
        assert quarantined[0]["rule_version"]

        # 6. Discovery cursor advanced only after item jobs were durable.
        cursor = sources_repo.get_source_cursor(conn, source.id)
        assert cursor is not None

        # 7. Job states: everything processed, nothing failed.
        counts = queue.counts_by_state()
        assert counts.get(JobState.SUCCEEDED.value, 0) == 3
        assert counts.get(JobState.FAILED.value, 0) == 0
        assert counts.get(JobState.BLOCKED.value, 0) == 0

        # 8. REST API: export + ingest idempotency + metrics.
        api_client = TestClient(_api_app())
        auth = {"X-API-Key": settings.api_key}
        r = api_client.get("/health")
        assert r.status_code == 200

        r = api_client.get("/api/v1/content", params={"limit": 10}, headers=auth)
        assert r.status_code == 200
        body = r.json()
        assert len(body["items"]) == 1

        r = api_client.get("/api/v1/content/export", params={"format": "csv"}, headers=auth)
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]
        assert "คอนโดริมแม่น้ำ" in r.text  # gold title present in export

        r = api_client.get("/api/v1/metrics", headers=auth)
        assert r.status_code == 200
        assert "success_rate" in r.json()

        # Ingest with API key + Idempotency-Key; replay must not duplicate.
        headers = {"X-API-Key": settings.api_key, "Idempotency-Key": "e2e-ingest-1"}
        payload = {
            "source_url": "https://partner.example.com/news/1",
            "title": "ข่าวจาก partner",
            "body": "เนื้อหาจาก partner ยาวพอผ่าน quality gate อย่างน้อยสองร้อยตัวอักษรจริง ๆ " * 3,
        }
        r1 = api_client.post("/api/v1/ingest", json=payload, headers=headers)
        assert r1.status_code == 201, r1.text
        cid = r1.json()["content_id"]
        r2 = api_client.post("/api/v1/ingest", json=payload, headers=headers)
        assert r2.status_code == 201
        assert r2.json()["content_id"] == cid  # idempotent replay

        r = api_client.get("/api/v1/content", params={"limit": 50}, headers=auth)
        urls = [i["source_url"] for i in r.json()["items"]]
        assert urls.count("https://partner.example.com/news/1") == 1


def _api_app():
    import quant.api.app as api_app

    return api_app.app
