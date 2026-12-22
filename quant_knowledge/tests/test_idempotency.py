"""Mandatory test group 6: idempotency (enqueue duplicates & duplicate content saves)."""

from __future__ import annotations

from quant.core.contracts import Content, JobKind, MediaRef, NormalizedDate
from quant.core.ids import canonical_url, content_fingerprint, content_idempotency_key, job_idempotency_key
from quant.core.queue.durable import DurableQueue
from quant.core.storage import gold as gold_repo


class TestEnqueueIdempotency:
    def test_duplicate_enqueue_creates_one_job(self, conn):
        q = DurableQueue(conn)
        key = job_idempotency_key("https://x.com/a", "daily", None)
        j1, created1 = q.enqueue(kind=JobKind.FETCH, source_id="s", item_ref="https://x.com/a",
                                 idempotency_key=key)
        j2, created2 = q.enqueue(kind=JobKind.FETCH, source_id="s", item_ref="https://x.com/a",
                                 idempotency_key=key)
        assert created1 is True and created2 is False
        assert j1.id == j2.id
        count = conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"]
        assert count == 1

    def test_same_url_different_day_bucket_creates_two(self, conn):
        q = DurableQueue(conn)
        from datetime import date

        k1 = job_idempotency_key("https://x.com/a", "daily", date(2024, 8, 9))
        k2 = job_idempotency_key("https://x.com/a", "daily", date(2024, 8, 10))
        assert k1 != k2
        q.enqueue(kind=JobKind.DISCOVER, source_id="s", item_ref=None, idempotency_key=k1)
        q.enqueue(kind=JobKind.DISCOVER, source_id="s", item_ref=None, idempotency_key=k2)
        assert conn.execute("SELECT COUNT(*) n FROM jobs").fetchone()["n"] == 2


class TestCanonicalUrl:
    def test_tracking_params_stripped_meaningful_kept(self):
        c = canonical_url("https://x.com/a/b?utm_source=tw&id=42&fbclid=abc")
        assert "utm_source" not in c and "fbclid" not in c
        assert "id=42" in c

    def test_host_alias_m_www(self):
        # Generic hosts are NOT merged (conservative identity); only the explicit
        # alias map collapses. www. is always stripped.
        assert canonical_url("https://www.example.com/a") == canonical_url("https://example.com/a")
        assert canonical_url("https://m.example.com/a") != canonical_url("https://example.com/a")
        assert canonical_url("https://m.wikipedia.org/a") == canonical_url("https://www.wikipedia.org/a")
        assert canonical_url("https://m.twitter.com/x/1") == canonical_url("https://x.com/x/1")

    def test_signed_url_query_preserved(self):
        u = "https://cdn.example.com/i.jpg?x-amz-signature=abc&expires=123"
        assert canonical_url(u) == canonical_url(u)
        assert "x-amz-signature=abc" in canonical_url(u)


class TestContentIdempotency:
    def _content(self, body: str = "เนื้อหาข่าวทดสอบ ยาวพอผ่านเกณฑ์ คุณภาพข้อมูลอย่างต่ำหนึ่งร้อยตัวอักษร") -> Content:
        return Content(
            id="cnt_test1",
            source_id="src1",
            source_url="https://x.com/article-1",
            title="ข่าวทดสอบ",
            body=body,
            published=NormalizedDate(iso_date="2024-08-09", original="9 สิงหาคม 2567"),
            media_urls=[MediaRef(url="https://cdn.example.com/i.jpg?sig=1")],
            content_hash=content_fingerprint("ข่าวทดสอบ", body),
        )

    def test_duplicate_save_no_duplicate_rows(self, conn):
        content = self._content()
        key = content_idempotency_key(content.source_url, content.content_hash)
        a1 = gold_repo.upsert_content(conn, content, idempotency_key=key)
        # Re-save identical content (new object, same identity).
        again = self._content()
        again.id = "cnt_test2"
        a2 = gold_repo.upsert_content(conn, again, idempotency_key=key)
        assert a1 == "inserted"
        assert a2 in ("unchanged", "updated")
        rows = conn.execute("SELECT COUNT(*) n FROM content").fetchone()["n"]
        assert rows == 1

    def test_different_body_creates_new_version_not_duplicate(self, conn):
        content = self._content()
        key = content_idempotency_key(content.source_url, content.content_hash)
        gold_repo.upsert_content(conn, content, idempotency_key=key)
        updated = self._content(body=content.body + " เพิ่มเนื้อหา")
        updated.id = "cnt_test3"
        action = gold_repo.upsert_content(conn, updated, idempotency_key=key)
        assert action == "updated"
        rows = conn.execute("SELECT version FROM content WHERE idempotency_key=?", (key,)).fetchone()
        assert rows["version"] == 2

    def test_outbox_written_in_same_transaction(self, conn):
        content = self._content()
        key = content_idempotency_key(content.source_url, content.content_hash)
        gold_repo.upsert_content(conn, content, idempotency_key=key)
        events = conn.execute("SELECT * FROM outbox").fetchall()
        assert len(events) == 1
        assert events[0]["entity"] == "content"
