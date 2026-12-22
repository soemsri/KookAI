"""End-to-end through the real HTTP entry point (TestClient):
seed source → Play → Bronze → Silver/Gold → verify data, metrics, exports,
settings snapshot isolation, Stop & Drain, DLQ/blocked/feed paths."""
import json
import time

import pytest

from conftest import wait_for


def _add_source(client, url):
    r = client.post("/api/sources", json={"url": url})
    assert r.status_code == 200, r.text
    return r.json()


def test_e2e_full_pipeline(client, db, mock, store):
    # ---- seed + play through the API ------------------------------------
    _add_source(client, f"{mock.base}/")
    r = client.post("/api/control/play")
    assert r.status_code == 200 and r.json()["ok"]

    # ---- wait for gold data ---------------------------------------------
    assert wait_for(lambda: db.query_one("SELECT COUNT(*) n FROM articles")["n"] >= 1,
                    timeout=60), "no article reached gold"
    arts = client.get("/api/articles").json()
    a = next(x for x in arts if "ข่าวทดสอบ" in x["title"])
    assert a["title"]

    detail = client.get(f"/api/articles/{a['id']}").json()
    # Thai date (JSON-LD +07:00) → ISO-8601 UTC
    assert detail["published_at"] == "2024-08-10T02:00:00Z"
    # PDPA masking applied in stored body
    assert "0812345678" not in detail["body"]
    assert "081-***-678" in detail["body"]
    assert "***@quantnews.th" in detail["body"]
    # signed-URL media preserved with query params
    media = detail["media_urls"]
    assert any("banner.png?sig=abc123&exp=99999999" in u for u in media), media
    # discovery seeded linked article pages
    assert wait_for(lambda: db.query_one(
        "SELECT COUNT(*) n FROM articles WHERE source_url LIKE ?",
        (f"{mock.base}/article/%",))["n"] >= 1, timeout=60)

    # ---- metrics contract -------------------------------------------------
    st = client.get("/api/state").json()
    s, f, b = st["success"], st["failed"], st["blocked"]
    if s + f + b:
        assert abs(st["success_rate"] - s / (s + f + b)) < 1e-6
    assert isinstance(st["workers"], list)  # heartbeat rows readable

    # ---- exports ----------------------------------------------------------
    csv_resp = client.get("/api/export.csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "title" in csv_resp.text.splitlines()[0]
    assert a["title"].split()[0] in csv_resp.text or "ข่าวทดสอบ" in csv_resp.text

    js_resp = client.get("/api/export.json")
    data = json.loads(js_resp.text)
    assert isinstance(data, list) and len(data) >= 1
    assert data[0]["content_hash"]

    # ---- settings snapshot: edits apply to NEW runs only ------------------
    # first run must finish (mode=once) before a new run can start
    assert wait_for(lambda: client.get("/api/state").json()["state"]
                    in ("finished", "stopped"), timeout=180), "first run never finished"
    client.put("/api/settings", json={"delay_ms": 123})
    run_id = client.post("/api/control/play").json()["run_id"]
    row = db.query_one("SELECT config_json FROM runs WHERE id=?", (run_id,))
    assert json.loads(row["config_json"])["delay_ms"] == 123
    # mid-run edit must NOT leak into the running run's snapshot
    client.put("/api/settings", json={"delay_ms": 456})
    row = db.query_one("SELECT config_json FROM runs WHERE id=?", (run_id,))
    assert json.loads(row["config_json"])["delay_ms"] == 123

    # ---- stop & drain through the API -------------------------------------
    r = client.post("/api/control/stop")
    assert r.status_code == 200 and r.json()["ok"]
    assert client.get("/api/state").json()["state"] in ("stopped", "finished", "draining")


def test_e2e_dlq_blocked_and_feed(client, db, mock):
    _add_source(client, f"{mock.base}/empty")        # 200 placeholder → DLQ
    _add_source(client, f"{mock.base}/forbidden")    # 403 → blocked
    _add_source(client, f"{mock.base}/feed.xml")     # tier-1 feed → item jobs
    _add_source(client, f"{mock.base}/xxe")          # XXE guard → DLQ

    client.post("/api/control/play")
    assert wait_for(lambda: db.query_one("SELECT COUNT(*) n FROM dlq")["n"] >= 2,
                    timeout=60), "DLQ never filled"
    reasons = [r["reason"] for r in db.query_all("SELECT reason FROM dlq")]
    assert any("quality_gate" in x for x in reasons)
    assert any("xxe" in x.lower() for x in reasons)

    assert wait_for(lambda: db.query_one(
        "SELECT COUNT(*) n FROM jobs WHERE status='blocked'")["n"] >= 1, timeout=30)
    # feed tier: items were seeded and fetched
    assert wait_for(lambda: db.query_one(
        "SELECT COUNT(*) n FROM jobs WHERE url LIKE '%feed-item%'")["n"] >= 1,
        timeout=30)
    assert wait_for(lambda: db.query_one(
        "SELECT COUNT(*) n FROM articles WHERE source_url LIKE '%feed-item%'")["n"] >= 1,
        timeout=60)

    client.post("/api/control/stop")


def test_proxy_normalization_and_masking():
    from app.config import mask_proxy_url, normalize_proxy_url, proxy_for_httpx
    # socks5 → socks5h (remote DNS, DNS-leak guard), creds preserved
    assert normalize_proxy_url("socks5://user:pw@1.2.3.4:1080") \
        == "socks5h://user:pw@1.2.3.4:1080"
    assert normalize_proxy_url("http://user:pw@1.2.3.4:8080") \
        == "http://user:pw@1.2.3.4:8080"
    # credentials hidden in UI/logs
    masked = mask_proxy_url("socks5://alice:s3cret@proxy.example:1080")
    assert "s3cret" not in masked and "alice" not in masked
    assert masked == "socks5h://***:***@proxy.example:1080" or \
               masked == "socks5://***:***@proxy.example:1080"
    # masking does not mutate the real value used for fetching
    assert proxy_for_httpx("socks5://alice:s3cret@proxy.example:1080")["http"] \
        == "socks5h://alice:s3cret@proxy.example:1080"
    with pytest.raises(ValueError):
        proxy_for_httpx("ftp://x:1")


def test_bronze_raw_viewer_is_escaped(client, db, mock):
    """Raw HTML viewer must be escaped server-side (XSS guard)."""
    _add_source(client, f"{mock.base}/")
    client.post("/api/control/play")
    assert wait_for(lambda: db.query_one("SELECT COUNT(*) n FROM raw_bronze")["n"] >= 1,
                    timeout=60)
    raw = db.query_one("SELECT id FROM raw_bronze LIMIT 1")
    r = client.get(f"/api/bronze/{raw['id']}")
    assert r.status_code == 200
    body = r.json()["escaped_html"]
    assert "<!DOCTYPE" not in body          # escaped, not live HTML
    assert "&lt;!DOCTYPE" in body or "&lt;html" in body.lower() or "&lt;" in body
    client.post("/api/control/stop")