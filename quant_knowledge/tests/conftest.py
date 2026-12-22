"""Shared fixtures: temp DB, settings reload, local mock HTTP server (127.0.0.1).

The mock server exists ONLY for tests. Loopback access is gated behind
QUANT_SANDBOX_ALLOW_LOOPBACK=1 which this conftest sets for the session;
SSRF security tests run with the flag OFF to prove the default-deny behavior.
"""

from __future__ import annotations

import gzip
import http.server
import socketserver
import sys
import threading
from pathlib import Path

import pytest

# Make the `quant` package importable when pytest runs from quant_knowledge/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARTICLE_HTML = """<!DOCTYPE html>
<html><head>
<title>ข่าวอสังหาริมทรัพย์: คอนโดริมแม่น้ำ</title>
<meta property="og:title" content="คอนโดริมแม่น้ำ">
<script type="application/ld+json">
{"@type": "NewsArticle", "headline": "คอนโดริมแม่น้ำ",
 "articleBody": "บริษัทพัฒนาอสังหาฯ เปิดตัวโครงการคอนโดริมแม่น้ำ ราคาเริ่มต้น 2.9 ล้านบาท ใกล้สถานีรถไฟฟ้าสายสีน้ำเงิน สิ่งอำนวยความสะดวกครบครัน สระว่ายน้ำ ฟิตเนส และสวนสาธารณะขนาดใหญ่อีกด้วย นอกจากนี้ยังใกล้กับศูนย์การค้าชั้นนำและแหล่งท่องเที่ยวสำคัญของเมือง โดยออกแบบให้ทุกห้องมีวิวแม่น้ำและระเบียงกว้างใช้งานจริงได้",
 "datePublished": "2567-08-09T14:30:00+07:00", "articleSection": "อสังหาริมทรัพย์"}
</script>
</head>
<body>
<nav class="menu">menu junk</nav>
<article>
<h1>คอนโดริมแม่น้ำ</h1>
<p>บริษัทพัฒนาอสังหาฯ เปิดตัวโครงการคอนโดริมแม่น้ำ ราคาเริ่มต้น 2.9 ล้านบาท</p>
<p>ใกล้สถานีรถไฟฟ้าสายสีน้ำเงิน สิ่งอำนวยความสะดวกครบครัน สระว่ายน้ำ ฟิตเนส และสวนสาธารณะ</p>
<img src="https://cdn.example.com/img/cover.jpg?x-amz-signature=abc123&amp;expires=1893456000" alt=" COVER ">
<div class="advert">ad junk</div>
</article>
<footer>footer junk</footer>
</body></html>"""

EMPTY_PAGE_HTML = """<html><head><title>No text content available</title></head>
<body><p>No text content available</p></body></html>"""

LISTING_HTML = """<html><head><title>ข่าวทั้งหมด</title></head>
<body><ul>
<li><a href="/a/1">ข่าวที่หนึ่ง</a></li>
<li><a href="/a/2">ข่าวที่สอง</a></li>
<li><a href="/a/3">ข่าวที่สาม</a></li>
<li><a href="/a/4">ข่าวที่สี่</a></li>
<li><a href="/a/5">ข่าวที่ห้า</a></li>
</ul></body></html>"""

RSS_XML = """<?xml version="1.0"?>
<rss version="2.0"><channel>
<title>Test Feed</title>
<item>
  <title>ข่าวทดสอบ</title>
  <link>http://127.0.0.1:{port}/article</link>
  <description>เนื้อหาข่าวทดสอบสำหรับระบบ ingest ยาวพอที่จะผ่าน quality gate อย่างน้อยสองร้อยตัวอักษร примерно ยาว ๆ enough to pass the gate minimum length threshold</description>
  <pubDate>Fri, 09 Aug 2024 14:30:00 +0700</pubDate>
</item>
</channel></rss>"""

SITEMAP_XML = """<?xml version="1.0"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>http://127.0.0.1:{port}/article</loc></url>
  <url><loc>http://127.0.0.1:{port}/empty</loc></url>
</urlset>"""


class MockHandler(http.server.BaseHTTPRequestHandler):
    """Routes used by the test suite. Deliberately dumb; no production code."""

    def log_message(self, *args):  # silence
        pass

    def _send(self, status: int, body: bytes = b"", headers: dict | None = None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        port = self.server.server_address[1]  # type: ignore[attr-defined]

        if path == "/article":
            self._send(200, ARTICLE_HTML.encode("utf-8"), {"Content-Type": "text/html; charset=utf-8"})
        elif path == "/empty":
            self._send(200, EMPTY_PAGE_HTML.encode("utf-8"), {"Content-Type": "text/html"})
        elif path == "/feed.xml":
            body = RSS_XML.format(port=port).encode("utf-8")
            self._send(200, body, {"Content-Type": "application/rss+xml"})
        elif path == "/sitemap.xml":
            body = SITEMAP_XML.format(port=port).encode("utf-8")
            self._send(200, body, {"Content-Type": "application/xml"})
        elif path == "/403":
            self._send(403, b"<html>Access denied</html>")
        elif path == "/429":
            self._send(429, b"slow down", {"Retry-After": "7"})
        elif path == "/503":
            self._send(503, b"unavailable")
        elif path == "/404":
            self._send(404, b"not found")
        elif path == "/410":
            self._send(410, b"gone")
        elif path == "/etag":
            self._send(200, b'{"etag": "v1"}', {"ETag": '"v1"', "Content-Type": "application/json"})
        elif path == "/etag-304":
            if self.headers.get("If-None-Match") == '"v1"':
                self._send(304)
            else:
                self._send(200, b"changed")
        elif path == "/bomb":
            # gzip bomb: tiny compressed payload, huge decompressed size.
            payload = b"A" * (2 * 1024 * 1024)
            compressed = gzip.compress(payload, compresslevel=9)
            self._send(200, compressed, {"Content-Encoding": "gzip", "Content-Type": "text/plain"})
        elif path == "/redirect-start":
            self._send(302, b"", {"Location": "/redirect-mid"})
        elif path == "/redirect-mid":
            self._send(302, b"", {"Location": "/article"})
        elif path == "/redirect-ssrf":
            # Redirect into loopback metadata IP - must be caught by per-hop SSRF check.
            self._send(302, b"", {"Location": "http://169.254.169.254/latest/meta-data/"})
        elif path == "/robots.txt":
            self._send(200, b"User-agent: *\nDisallow:\n", {"Content-Type": "text/plain"})
        elif path == "/slow":
            import time

            time.sleep(1.0)
            self._send(200, b"done")
        else:
            self._send(404, b"no route")


class MockServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


@pytest.fixture(scope="session")
def mock_server():
    server = MockServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def env_sandbox(tmp_path, monkeypatch):
    """Settings with sandbox loopback allowed + temp DB (for mock-server tests)."""
    monkeypatch.setenv("QUANT_SANDBOX_ALLOW_LOOPBACK", "1")
    monkeypatch.setenv("QUANT_DB_PATH", str(tmp_path / "quant_test.db"))
    monkeypatch.setenv("QUANT_API_KEY", "test-api-key")
    monkeypatch.setenv("QUANT_ROBOTS_MODE", "audit")
    monkeypatch.setenv("QUANT_NOISE_PROFILE", "aggressive")
    from quant.config import get_settings

    settings = get_settings(reload=True)
    yield settings


@pytest.fixture()
def env_default(tmp_path, monkeypatch):
    """Settings with default (production-like) policy: loopback DENIED."""
    monkeypatch.delenv("QUANT_SANDBOX_ALLOW_LOOPBACK", raising=False)
    monkeypatch.setenv("QUANT_DB_PATH", str(tmp_path / "quant_default.db"))
    monkeypatch.setenv("QUANT_API_KEY", "test-api-key")
    from quant.config import get_settings

    settings = get_settings(reload=True)
    yield settings


@pytest.fixture()
def conn(tmp_path):
    from quant.core.storage.db import connect

    c = connect(tmp_path / "quant_conn.db")
    yield c
    c.close()
