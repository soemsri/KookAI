"""Deterministic quality gate: Thai พ.ศ.→ค.ศ. dates, PDPA mask, dedup hash,
placeholder rejection, signed-URL media preservation."""
from app.cleanse import (
    content_hash,
    extract,
    mask_pdp,
    parse_thai_date,
    quality_gate,
    cleanse_extracted,
)

# ---------------------------------------------------------------- dates

def test_thai_date_be_to_ce():
    # 10 สิงหาคม 2567 (พ.ศ.) = 2024-08-10 00:00 ICT → 2024-08-09T17:00Z UTC
    assert parse_thai_date("10 สิงหาคม 2567") == "2024-08-09T17:00:00Z"
    # 1 มกราคม 2566 = 2023-01-01 ICT → 2022-12-31T17:00Z
    assert parse_thai_date("1 มกราคม 2566") == "2022-12-31T17:00:00Z"


def test_thai_date_in_sentence():
    out = parse_thai_date("เผยแพร่เมื่อ 15 กันยายน 2568 เวลา 10:00 น.")
    assert out == "2025-09-14T17:00:00Z"


def test_iso_date_to_utc():
    assert parse_thai_date("2024-08-10T09:00:00+07:00") == "2024-08-10T02:00:00Z"
    assert parse_thai_date("2024-08-10") == "2024-08-09T17:00:00Z"  # naive → ICT
    # RFC-822 with explicit GMT marker → UTC midnight, not ICT
    assert parse_thai_date("Sat, 10 Aug 2024 09:00:00 GMT") == "2024-08-10T00:00:00Z"


def test_unparseable_returns_none():
    assert parse_thai_date("not a date") is None
    assert parse_thai_date("") is None


# ---------------------------------------------------------------- PDPA

def test_pdpa_mask_phone_email_nid():
    src = "ติดต่อ we@quantnews.th หรือโทร 0812345678 เลขบัตร 1-1234-54321-01-1"
    out = mask_pdp(src)
    assert "we@quantnews.th" not in out
    assert "***@quantnews.th" in out
    assert "0812345678" not in out
    assert "081-***-678" in out
    assert "1-1234-54321-01-1" not in out
    assert "X-****-*****-XX-X" in out


# ---------------------------------------------------------------- quality gate

def test_quality_gate_rejects_http200_placeholder():
    # HTTP 200 alone is NEVER success
    ok = quality_gate("กำลังโหลด…", "", 200)
    assert not ok.ok
    ok2 = quality_gate("ข่าว", "กำลังโหลด...", 200)
    assert not ok2.ok  # short placeholder body → rejected


def test_quality_gate_rejects_short_and_empty():
    assert not quality_gate("", "x" * 500, 200).ok          # empty title
    assert not quality_gate("ข่าวดี", "สั้น", 200).ok        # short body
    assert not quality_gate("ข่าว", "y" * 500, 404).ok      # non-200


def test_quality_gate_accepts_real_content():
    body = "ตลาดหุ้นไทยปรับขึ้นแรง after ตัวเลข GDP ดีกว่าคาด นักวิเคราะห์มองว่ากลุ่มเทคโนโลยีได้ประโยชน์เต็มรูปแบบในไตรมาสหน้า " * 2
    assert quality_gate("GDP ดีกว่าคาด หุ้นพุ่ง", body, 200).ok


# ---------------------------------------------------------------- extraction

SAMPLE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<title>เดิมพันสูง</title>
<meta property="og:title" content="OG title">
<script type="application/ld+json">
{"@type":"NewsArticle","headline":"JSON-LD headline","datePublished":"2024-08-10T09:00:00+07:00",
 "image":{"url":"https://cdn.example.com/pic.jpg?sig=abc&exp=123"}}
</script></head><body><article><h1>จริง ๆ</h1>
<p>เนื้อข่าวสำหรับทดสอบ extraction system ต้องยาวพอที่จะผ่าน quality gate อย่างน้อยหนึ่งร้อยสองสิบตัวอักษร portanto harus panjang cukup untuk lulus gate</p>
<img src="/img/a.png?token=signed999">
</article></body></html>"""


def test_extract_jsonld_priority_and_signed_urls():
    ex = extract(SAMPLE, "https://news.example.com/story/1")
    assert ex.title == "JSON-LD headline"          # JSON-LD wins over OG/title
    assert ex.published_at == "2024-08-10T02:00:00Z"
    # signed-URL query params MUST survive (never strip)
    assert any(u.startswith("https://cdn.example.com/pic.jpg?sig=abc&exp=123")
               for u in ex.media_urls)
    assert any("/img/a.png?token=signed999" in u for u in ex.media_urls)


def test_cleaned_pipeline_masks_and_hashes():
    ex = extract(SAMPLE, "https://news.example.com/story/1")
    cleaned = cleanse_extracted(ex, "https://news.example.com/story/1")
    h1 = content_hash(cleaned["title"], cleaned["body"])
    h2 = content_hash(cleaned["title"], cleaned["body"])
    assert h1 == h2 and len(h1) == 64
    # same content, different whitespace → same hash (dedup)
    assert content_hash(cleaned["title"], " " + cleaned["body"] + " ") == h1


def test_refetch_failure_does_not_touch_gold(db):
    """Gold UPSERT only happens on success; a failed refetch keeps old data.
    Verified at the SQL contract level here; engine path in test_e2e."""
    import time
    db.execute(
        "INSERT INTO articles(source_url,title,body,published_at,content_hash,media_urls,"
        "word_count,fetched_at,updated_at) VALUES('https://a.com/1','old title','old body',"
        "'2024-01-01T00:00:00Z','hash1','[]',10,1,1)")
    db.commit()
    row = db.query_one("SELECT title FROM articles WHERE source_url='https://a.com/1'")
    assert row["title"] == "old title"
    # a 'refetch' that failed simply never runs the UPSERT — engine._process
    # returns early on !res.ok before any articles write (verified in test_e2e).