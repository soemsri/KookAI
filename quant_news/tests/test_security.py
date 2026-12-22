"""SSRF (per-hop), response cap, gzip bomb, XXE, robots.txt (RFC 9309)."""
import gzip

import pytest

from app import security
from app.security import (
    GzipBomb,
    ResponseTooLarge,
    RobotsCache,
    RobotsPolicyError,
    SSRFBlocked,
    XXEBlocked,
    assert_no_xxe,
    check_host,
    check_ip,
    check_url,
    read_body_capped,
    safe_redirect_target,
)

BLOCKED_IPS = [
    "127.0.0.1", "127.1.2.3",          # 127.0.0.0/8
    "10.0.0.1", "10.255.255.255",      # 10.0.0.0/8
    "172.16.0.1", "172.31.255.255",    # 172.16.0.0/12
    "192.168.0.1", "192.168.255.255",  # 192.168.0.0/16
    "100.64.0.1", "100.127.255.255",   # 100.64.0.0/10
    "169.254.169.254",                 # IMDS metadata
    "::1",                             # IPv6 loopback
    "::ffff:127.0.0.1",                # IPv4-mapped loopback
    "::ffff:10.0.0.1",                 # IPv4-mapped private
]


@pytest.mark.parametrize("ip", BLOCKED_IPS)
def test_ssrf_blocks_private_ips(ip):
    with pytest.raises(SSRFBlocked):
        check_ip(ip)


def test_ssrf_allows_public():
    assert check_ip("8.8.8.8") is True
    assert check_ip("1.1.1.1") is True


def test_ssrf_sandbox_loopback_escape_hatch():
    # default: blocked; explicitly-enabled sandbox: loopback only
    with pytest.raises(SSRFBlocked):
        check_ip("127.0.0.1")
    assert check_ip("127.0.0.1", allow_loopback=True) is True
    # even in sandbox, private RFC1918 stays blocked
    with pytest.raises(SSRFBlocked):
        check_ip("192.168.1.1", allow_loopback=True)


def test_check_host_rejects_localhost():
    with pytest.raises(SSRFBlocked):
        check_host("localhost")


def test_check_url_scheme_guard():
    with pytest.raises(SSRFBlocked):
        check_url("file:///etc/passwd")
    with pytest.raises(SSRFBlocked):
        check_url("gopher://127.0.0.1:1/x")


def test_redirect_hop_ssrf_blocked():
    # relative join + private target must raise even from a public base
    assert safe_redirect_target("https://example.com/a/b", "/next", False) \
        == "https://example.com/next"
    with pytest.raises(SSRFBlocked):
        safe_redirect_target("https://example.com/", "http://127.0.0.1:9/steal", False)
    with pytest.raises(SSRFBlocked):
        safe_redirect_target("https://example.com/", "http://169.254.169.254/latest/", False)
    with pytest.raises(SSRFBlocked):
        safe_redirect_target("https://example.com/", "ftp://example.com/x", False)


# ------------------------------------------------------------- size limits

def test_response_cap_absolute():
    with pytest.raises(ResponseTooLarge):
        read_body_capped(b"x" * 2000, "", max_bytes=1000, ratio_limit=50)


def test_gzip_bomb_rejected():
    # ~500 KB of zeros compresses to < 1 KB → ratio far above 50:1
    bomb = gzip.compress(b"\x00" * 500_000, 9)
    assert len(bomb) < 2000
    with pytest.raises(GzipBomb):
        read_body_capped(bomb, "gzip", max_bytes=10 * 1024 * 1024, ratio_limit=50)


def test_gzip_bomb_also_capped_absolute():
    bomb = gzip.compress(b"\x00" * 500_000, 9)
    with pytest.raises(ResponseTooLarge):
        read_body_capped(bomb, "gzip", max_bytes=100_000, ratio_limit=1000)


def test_valid_gzip_passes():
    payload = b"hello quant news " * 20
    comp = gzip.compress(payload)
    out = read_body_capped(comp, "gzip", max_bytes=1024 * 1024, ratio_limit=50)
    assert out == payload


# ---------------------------------------------------------------- XXE

def test_xxe_doctype_rejected():
    with pytest.raises(XXEBlocked):
        assert_no_xxe('<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY x "y">]><a/>')


def test_xxe_entity_only_rejected():
    with pytest.raises(XXEBlocked):
        assert_no_xxe("<!ENTITY % x SYSTEM 'file:///etc/passwd'>")


def test_plain_xml_passes():
    assert_no_xxe('<?xml version="1.0"?><rss><channel><title>ok</title></channel></rss>')


# ---------------------------------------------------------------- robots

class FakeDB:
    def __init__(self):
        self.events = []

    def log_event(self, kind, msg, level="info", run_id=None):
        self.events.append((kind, msg, level))


def _fetcherReturning(text):
    return lambda url: (200, text.encode())


def test_robots_enforce_blocks_disallowed():
    rc = RobotsCache(FakeDB(), policy="enforce")
    f = _fetcherReturning("User-agent: *\nDisallow: /secret\n")
    assert rc.allowed("https://x.com/public", "https://x.com", f) is True
    with pytest.raises(RobotsPolicyError):
        rc.allowed("https://x.com/secret/page", "https://x.com", f)


def test_robots_audit_only_logs():
    db = FakeDB()
    rc = RobotsCache(db, policy="audit")
    f = _fetcherReturning("User-agent: *\nDisallow: /secret\n")
    assert rc.allowed("https://x.com/secret", "https://x.com", f) is False
    assert any("audit" in m for _, m, _ in db.events)


def test_robots_missing_allows_all():
    rc = RobotsCache(FakeDB(), policy="enforce")
    f = lambda url: (404, b"")
    assert rc.allowed("https://x.com/anything", "https://x.com", f) is True