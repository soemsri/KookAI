"""Built-in Mock Target Server — sandbox for Play/Pause/Stop/Repair without
touching the real web. Run standalone:  python -m app.mockserver [--port 8901]

Routes exercise every pipeline path:
  /                article page with Thai (พ.ศ.) date → success
  /article/:n      N more article pages (discovery targets)
  /feed.xml        RSS feed (tier-1 source)
  /empty           HTTP 200 placeholder page → quality gate → DLQ
  /forbidden       403 + captcha marker → blocked (no bypass, no retry)
  /ratelimited     first hit 429 + Retry-After, then success → retry path
  /gone            404 → failed (excluded from Repair)
  /redirect-ssrf   redirect to http://127.0.0.1:9/ → SSRF block per hop
"""
from __future__ import annotations

import argparse
import threading
import time
from typing import Optional

import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse

app = FastAPI(title="QUANT NEWS mock target")

_hits: dict[str, int] = {}

BODY_TH = """
บริษัท ควอนต์ นิวส์ รายงานว่า ตลาดหุ้นไทย hari นี้ปรับเพิ่มขึ้นอย่างมีนัยสำคัญ
after ตัวเลข GDP รายไตรมาสออกมา好于คาด นักวิเคราะห์จาก多条สายเสียงเห็นตรงกันว่า
เงินไหลเข้ากลุ่มเทคโนโลยีและพลังงานสะอาดอย่างชัดเจน ภายในสัปดาห์หน้า
 EXPECTATION ของตลาดคือดอกเบี้ยจะทรงตัว ทำให้หุ้นปันผลน่าสนใจต่อ
ผู้ลงทุนระยะยาวcontact we@quantnews.th หรือโทร 0812345678 เพื่อรับข่าวเพิ่มเติม
วันที่ {thai_date} — ข้อมูลฉบับนี้จัดทำเพื่อสาธิต pipeline เท่านั้น
"""

THAI_DATES = ["10 สิงหาคม 2567", "15 กันยายน 2568", "1 มกราคม 2566",
              "28 กุมภาพันธ์ 2569", "5 ธันวาคม 2568"]


def _article_page(n: int) -> str:
    thai = THAI_DATES[n % len(THAI_DATES)]
    body = BODY_TH.format(thai_date=thai)
    return f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8">
<title>ข่าวทดสอบ {n} — QUANT NEWS</title>
<meta property="og:title" content="ข่าวทดสอบ {n}">
<script type="application/ld+json">
{{"@context":"https://schema.org","@type":"NewsArticle",
 "headline":"ข่าวทดสอบ {n}",
 "datePublished":"2024-08-10T09:00:00+07:00"}}
</script></head><body>
<article><h1>ข่าวทดสอบ {n}</h1>
<p>{body.replace(chr(10), ' ')}</p>
<p>เพิ่มอีก一段เพื่อผ่าน quality gate: ตลาดการเงินดิจิทัลมีการเติบโตต่อเนื่อง
และระบบ crawler นี้ต้องตรวจสอบเนื้อหาจริงก่อนถือว่าสำเร็จ ไม่ใช่เพียง HTTP 200</p>
<img src="/img/banner.png?sig=abc123&exp=99999999" alt="banner">
<a href="/article/{n+1}">ข่าวถัดไป</a> <a href="/article/{n+2}">อ่านต่อ</a>
</article></body></html>"""


@app.get("/")
def home():
    return Response(_article_page(0), media_type="text/html; charset=utf-8")


@app.get("/article/{n}")
def article(n: int):
    if n > 60:
        return Response("<html><body><h1>404 Not Found</h1></body></html>",
                        status_code=404)
    return Response(_article_page(n), media_type="text/html; charset=utf-8")


@app.get("/feed.xml")
def feed():
    xml = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Mock Feed</title>
<item><title>ข่าวฟีดทดสอบ 1</title>
<link>http://MOCKHOST/feed-item-1</link>
<pubDate>Sat, 10 Aug 2024 09:00:00 GMT</pubDate>
<description>เนื้อข่าวกดจอกจากฟีดสำหรับทดสอบ tier 1 ของ ladder</description>
</item></channel></rss>"""
    return Response(xml, media_type="application/rss+xml")


@app.get("/feed-item-1")
def feed_item():
    return Response("<html><body><article><h1>ข่าวฟีดทดสอบ 1</h1><p>"
                    + "เนื้อข่าวจากฟีด " * 30 + "</p></article></body></html>",
                    media_type="text/html; charset=utf-8")


@app.get("/empty")
def empty():
    return Response("<html><head><title>กำลังโหลด…</title></head>"
                    "<body><div id='root'></div><p>กำลังโหลด...</p></body></html>",
                    media_type="text/html; charset=utf-8")


@app.get("/forbidden")
def forbidden():
    return Response("<html><body><h1>Access Denied</h1>"
                    "<p>Please complete the captcha / Turnstile challenge.</p>"
                    "</body></html>", status_code=403)


@app.get("/ratelimited")
def ratelimited():
    n = _hits.get("ratelimited", 0)
    _hits["ratelimited"] = n + 1
    if n == 0:
        return Response("slow down", status_code=429,
                        headers={"Retry-After": "1"})
    return Response(_article_page(42), media_type="text/html; charset=utf-8")


@app.get("/gone")
def gone():
    return Response("<html><body><h1>404 Not Found</h1></body></html>", status_code=404)


@app.get("/redirect-ssrf")
def redirect_ssrf():
    return RedirectResponse("http://127.0.0.1:9/steal", status_code=302)


@app.get("/slow")
def slow():
    """2-second page — gives pause/stop tests a deterministic in-flight job."""
    import time as _t
    _t.sleep(2.0)
    return Response(_article_page(7), media_type="text/html; charset=utf-8")


@app.get("/quiet")
def quiet():
    """2-second page WITHOUT outbound links — no discovery cascade, so
    control-flow tests (pause/drain) stay deterministic."""
    import time as _t
    _t.sleep(2.0)
    return Response("<!DOCTYPE html><html lang='th'><head><title>ข่าวทดสอบเงียบ</title></head>"
                    "<body><article><h1>ข่าวทดสอบ (/quiet)</h1><p>"
                    + "เนื้อข่าวสำหรับทดสอบการควบคุม crawler โดยไม่มีลิงก์ Discovery " * 8
                    + "</p></article></body></html>",
                    media_type="text/html; charset=utf-8")


@app.get("/xxe")
def xxe():
    return Response('<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]>'
                    "<feed>&xxe;</feed>", media_type="application/xml")


# ---------------------------------------------------------------- runner

class MockServer:
    """Threaded uvicorn host for tests/sandbox."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8901):
        self.host, self.port = host, port
        self.config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        self.server = uvicorn.Server(self.config)
        self._thread: Optional[threading.Thread] = None

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout: float = 10.0):
        _hits.clear()  # module-level counter shared by all MockServer instances
        self._thread = threading.Thread(target=self.server.run, daemon=True)
        self._thread.start()
        t0 = time.time()
        while not self.server.started and time.time() - t0 < timeout:
            time.sleep(0.05)
        if not self.server.started:
            raise RuntimeError("mock server did not start")

    def stop(self):
        self.server.should_exit = True
        if self._thread:
            self._thread.join(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8901)
    args = ap.parse_args()
    print(f"QUANT NEWS mock target on http://127.0.0.1:{args.port}/")
    MockServer(port=args.port).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
