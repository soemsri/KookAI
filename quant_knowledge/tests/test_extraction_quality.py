"""Mandatory test group 8: extraction / normalization / quality gate."""

from __future__ import annotations

import pytest
from conftest import ARTICLE_HTML, EMPTY_PAGE_HTML, LISTING_HTML  # noqa: F401

from quant.core.contracts import Content, MediaRef
from quant.core.storage import gold as gold_repo
from quant.pipeline.extract import extract
from quant.pipeline.media import extract_media_urls
from quant.pipeline.normalize import clean_text, parse_date, parse_land_area, parse_price
from quant.pipeline.quality_gate import RULE_VERSION, evaluate


class TestThaiDates:
    def test_buddhist_era_date_only_no_fabricated_time(self):
        d = parse_date("9 สิงหาคม 2567")
        assert d.iso_date == "2024-08-09"
        assert d.iso_datetime is None  # never fabricate 00:00:00
        assert "buddhist_era_converted" in d.warnings
        assert "date_only_no_time_evidence" in d.warnings

    def test_thai_date_with_time_assumes_bangkok(self):
        d = parse_date("9 สิงหาคม 2567 14:30")
        assert d.iso_date == "2024-08-09"
        # 14:30 +07:00 -> 07:30 UTC
        assert d.iso_datetime is not None and d.iso_datetime.startswith("2024-08-09T07:30")
        assert "timezone_assumed_asia_bangkok" in d.warnings

    def test_iso_passthrough(self):
        d = parse_date("2024-08-09T10:00:00+00:00")
        assert d.iso_datetime == "2024-08-09T10:00:00+00:00"

    def test_rfc822_feed_date(self):
        d = parse_date("Fri, 09 Aug 2024 10:00:00 GMT")
        assert d.iso_datetime == "2024-08-09T10:00:00+00:00"

    def test_day_first_dmy(self):
        d = parse_date("09/08/2024")
        assert d.iso_date == "2024-08-09"  # day-first Thai convention
        assert d.iso_datetime is None

    def test_ce_year_not_converted(self):
        d = parse_date("9 สิงหาคม 2024")
        assert d.iso_date == "2024-08-09"
        assert "buddhist_era_converted" not in d.warnings

    def test_unparseable_kept_as_original(self):
        d = parse_date("เมื่อวานนี้")
        assert d.iso_date is None
        assert d.original == "เมื่อวานนี้"


class TestPriceCurrency:
    @pytest.mark.parametrize(
        "raw, price, currency",
        [
            ("2.9 ล้านบาท", 2_900_000.0, "THB"),
            ("฿1,500", 1500.0, "THB"),
            ("ราคา 35,000 บาท", 35000.0, "THB"),
            ("$99.99", 99.99, "USD"),
        ],
    )
    def test_parse_price(self, raw, price, currency):
        p, c = parse_price(raw)
        assert p == pytest.approx(price)
        assert c == currency

    def test_no_price(self):
        assert parse_price("ไม่มีข้อมูลราคา") == (None, None)
        assert parse_price(None) == (None, None)


class TestThaiLandUnits:
    def test_rai_ngan_trwa(self):
        # 5 ไร่ 2 งาน 30 ตร.ว. = 5*1600 + 2*400 + 30*4 = 8920 m^2
        assert parse_land_area("5 ไร่ 2 งาน 30 ตร.ว.") == pytest.approx(8920.0)

    def test_single_unit(self):
        assert parse_land_area("1 ไร่") == pytest.approx(1600.0)
        assert parse_land_area("1 งาน") == pytest.approx(400.0)
        assert parse_land_area("100 ตร.ว.") == pytest.approx(400.0)

    def test_no_land(self):
        assert parse_land_area("คอนโด 30 ตร.ม.") is None


class TestMediaExtraction:
    def test_signed_urls_keep_query_params(self):
        refs = extract_media_urls(ARTICLE_HTML, "https://news.example.com/a/1")
        urls = [r.url for r in refs]
        assert any("x-amz-signature=abc123" in u for u in urls), urls
        # Query params must NEVER be stripped (signed URLs break otherwise).
        assert any("expires=1893456000" in u for u in urls)

    def test_no_binary_downloaded_urls_only(self):
        refs = extract_media_urls(ARTICLE_HTML, "https://news.example.com/a/1")
        for r in refs:
            assert isinstance(r, MediaRef)
            assert r.url.startswith("http")


class TestLayeredExtraction:
    def test_jsonld_layer_wins_on_article_page(self):
        res = extract(ARTICLE_HTML, "https://news.example.com/a/1")
        assert res.method == "jsonld"
        assert res.title == "คอนโดริมแม่น้ำ"  # JSON-LD headline wins (conftest fixture)
        assert "คอนโดริมแม่น้ำ" in res.body
        assert res.page_type_hint == "article"

    def test_empty_page_no_crash(self):
        res = extract(EMPTY_PAGE_HTML)
        assert res.method in ("none", "opengraph", "dom")  # must not raise

    def test_listing_page_hint(self):
        res = extract(LISTING_HTML, "https://news.example.com/list")
        assert res.page_type_hint == "listing"


class TestQualityGate:
    def _content(self, **kw) -> Content:
        base = dict(
            source_url="https://x.com/a",
            title="ข่าวทดสอบ",
            body="เนื้อหาข่าว ยาวพอผ่านเกณฑ์ขั้นต่ำ " * 20,
        )
        base.update(kw)
        return Content(**base)

    def test_good_content_accepted(self):
        v = evaluate(self._content(page_type="article"))
        assert v.accepted and v.status == "accepted"
        assert v.rule_version == RULE_VERSION

    def test_empty_body_rejected(self):
        v = evaluate(self._content(body="", page_type="article"))
        assert not v.accepted
        assert v.status in ("rejected_empty", "rejected_schema")

    def test_placeholder_rejected(self):
        v = evaluate(self._content(body="No text content available"))
        assert not v.accepted
        assert v.status == "rejected_placeholder"

    def test_listing_rejected(self):
        html = LISTING_HTML
        # Article-shaped page whose body is really a listing -> rejected.
        thin = evaluate(self._content(body="ดูบทความทั้งหมด", page_type="article"), raw_html=html)
        assert not thin.accepted

    def test_guard_skips_empty_refetch(self, conn):
        # Production only upserts gate-accepted records, so the stored row is
        # 'accepted' (Content's raw default is 'unassessed').
        content = self._content(quality_status="accepted")
        key = "guard-key"
        a1 = gold_repo.upsert_content(conn, content, idempotency_key=key)
        assert a1 == "inserted"
        # Bad refetch: empty body, no title, same identity key.
        bad = self._content(body="", title="")
        bad.id = "cnt_bad"
        a2 = gold_repo.upsert_content(conn, bad, idempotency_key=key)
        assert a2 == "skipped_guard"
        # Good data intact:
        row = conn.execute("SELECT body FROM content WHERE idempotency_key=?", (key,)).fetchone()
        assert len(row["body"]) > 100


class TestTextHygiene:
    def test_control_chars_stripped(self):
        out = clean_text("สวัสดี\x00ครับ\x07", mask_pi=False)
        assert "\x00" not in out and "\x07" not in out

    def test_pii_masked(self):
        out = clean_text("ติดต่อ 0812345678 หรือ somchai@example.com")
        assert "0812345678" not in out
        assert "somchai@example.com" not in out
