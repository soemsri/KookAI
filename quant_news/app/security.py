"""Security & compliance layer.

- SSRF guard on EVERY redirect hop (manual redirect walk, <= 5 hops)
- Response size cap (10 MB default) + gzip decompression-bomb guard (50:1)
- XXE rejection (<!DOCTYPE / <!ENTITY) before any XML parse
- robots.txt (RFC 9309) with enforce/audit policies
"""
from __future__ import annotations

import ipaddress
import re
import socket
import time
import urllib.robotparser
from dataclasses import dataclass, field
from typing import Iterable, Optional
from urllib.parse import urljoin, urlsplit

from .db import Database

# ---------------------------------------------------------------- SSRF

# Blocked network blocks (spec list) + mapped-IPv6 variants of each.
_BLOCKED_V4 = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("169.254.0.0/16"),  # link-local incl. 169.254.169.254 (IMDS)
    ipaddress.ip_network("0.0.0.0/8"),
]
_BLOCKED_V6 = [
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
]


class SSRFBlocked(Exception):
    pass


def _ip_blocked(ip: ipaddress.IPvAddress, allow_loopback: bool) -> bool:
    if ip.version == 4:
        nets = _BLOCKED_V4
    else:
        nets = _BLOCKED_V6
        # IPv4-mapped (::ffff:a.b.c.d) must be judged as its v4 counterpart.
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            return _ip_blocked(mapped, allow_loopback)
    for net in nets:
        if ip in net:
            # sandbox escape hatch: loopback only, explicitly enabled
            if allow_loopback and ip.version == 4 and ip in ipaddress.ip_network("127.0.0.0/8"):
                return False
            if allow_loopback and ip.version == 6 and ip == ipaddress.ip_address("::1"):
                return False
            return True
    return False


def check_ip(ip_str: str, allow_loopback: bool = False) -> bool:
    """True if the IP is allowed (public). Raises SSRFBlocked otherwise."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError as e:
        raise SSRFBlocked(f"invalid IP {ip_str!r}") from e
    if _ip_blocked(ip, allow_loopback):
        raise SSRFBlocked(f"blocked address {ip} (private/reserved range)")
    return True


def check_host(host: str, port: Optional[int] = None, allow_loopback: bool = False) -> list[str]:
    """Resolve host and verify EVERY resolved address is public."""
    host = (host or "").strip("[]")
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise SSRFBlocked(f"DNS resolution failed for {host!r}: {e}") from e
    ips = []
    for _fam, _type, _proto, _sal, sockaddr in infos:
        ip = sockaddr[0]
        check_ip(ip, allow_loopback)
        ips.append(ip)
    if not ips:
        raise SSRFBlocked(f"no addresses for {host!r}")
    return ips


def check_url(url: str, allow_loopback: bool = False) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise SSRFBlocked(f"scheme {parts.scheme!r} not allowed")
    if not parts.hostname:
        raise SSRFBlocked("missing host")
    check_host(parts.hostname, parts.port, allow_loopback)
    return url


MAX_REDIRECT_HOPS = 5


def safe_redirect_target(current_url: str, location: str, allow_loopback: bool) -> str:
    """Resolve a Location header against current URL and SSRF-check it.

    Returns the absolute target URL or raises SSRFBlocked. Callers must also
    enforce the hop count.
    """
    target = urljoin(current_url, location)
    parts = urlsplit(target)
    if parts.scheme not in ("http", "https"):
        raise SSRFBlocked(f"redirect to non-HTTP scheme {parts.scheme!r}")
    check_host(parts.hostname, parts.port, allow_loopback)
    return target


# ------------------------------------------------------- response limits

class ResponseTooLarge(Exception):
    pass


class GzipBomb(Exception):
    pass


def read_body_capped(raw: bytes, content_encoding: str, max_bytes: int,
                     ratio_limit: int) -> bytes:
    """Validate + (if needed) decompress a raw response body.

    - absolute cap: max_bytes (10 MB default)
    - gzip bomb guard: decompressed <= compressed * ratio_limit (50:1 default)
      AND <= max_bytes. HTTP 200 with a bomb body must never reach cleansing.
    """
    if len(raw) > max_bytes:
        raise ResponseTooLarge(f"raw body {len(raw)} bytes exceeds cap {max_bytes}")
    enc = (content_encoding or "").lower()
    if "gzip" in enc or (len(raw) > 2 and raw[0] == 0x1F and raw[1] == 0x8B):
        import zlib

        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out = bytearray()
        chunk = 1 << 16
        for i in range(0, len(raw), chunk):
            try:
                out.extend(decompressor.decompress(raw[i : i + chunk]))
            except zlib.error as e:
                raise GzipBomb(f"malformed gzip body: {e}") from e
            if len(out) > max_bytes:
                raise ResponseTooLarge(
                    f"decompressed body exceeds cap {max_bytes} bytes"
                )
            if len(raw) and len(out) > len(raw) * ratio_limit:
                raise GzipBomb(
                    f"gzip bomb: decompressed {len(out)} > {ratio_limit}x compressed {len(raw)}"
                )
        out.extend(decompressor.flush())
        if len(out) > max_bytes:
            raise ResponseTooLarge("decompressed body exceeds cap")
        return bytes(out)
    return raw


# ---------------------------------------------------------------- XXE

_XXE_RE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)


class XXEBlocked(Exception):
    pass


def assert_no_xxe(content: bytes | str) -> None:
    """Reject XML with DOCTYPE/ENTITY before any parser sees it."""
    data = content.encode("utf-8", "replace") if isinstance(content, str) else content
    if _XXE_RE.search(data[:65536]):
        raise XXEBlocked("XML contains <!DOCTYPE or <!ENTITY> — rejected (XXE guard)")


# ------------------------------------------------------------- robots.txt

class RobotsPolicyError(Exception):
    pass


@dataclass
class RobotsCache:
    """Per-domain robots.txt cache (RFC 9309). TTL 1h. `audit` never blocks."""

    db: Database
    policy: str = "enforce"  # enforce | audit
    allow_loopback: bool = False
    _cache: dict = field(default_factory=dict)
    _ttl: float = 3600.0

    def _fetch(self, base: str, fetch_fn) -> Optional[urllib.robotparser.RobotFileParser]:
        cached = self._cache.get(base)
        if cached and time.time() - cached[0] < self._ttl:
            return cached[1]
        rp = urllib.robotparser.RobotFileParser()
        try:
            url = urljoin(base, "/robots.txt")
            status, body = fetch_fn(url)
            if status == 200 and body:
                text = body.decode("utf-8", "replace")
                rp.parse(text.splitlines())
            else:
                rp.parse([])  # no robots.txt → allow all (RFC 9309 §2.3)
        except Exception:
            rp.parse([])  # unreachable robots.txt: audit-log, do not hard-fail
        self._cache[base] = (time.time(), rp)
        return rp

    def allowed(self, url: str, base: str, fetch_fn, user_agent: str = "*") -> bool:
        rp = self._fetch(base, fetch_fn)
        ok = rp.can_fetch(user_agent, url)
        if not ok:
            if self.policy == "enforce":
                self.db.log_event("robots", f"robots.txt disallow (enforce): {url}", "warning")
                raise RobotsPolicyError(f"disallowed by robots.txt: {url}")
            self.db.log_event("robots", f"robots.txt disallow (audit only): {url}", "warning")
        return ok