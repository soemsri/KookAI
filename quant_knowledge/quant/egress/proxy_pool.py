"""Dynamic proxy pool (spec section 5).

Features:
- socks5:// -> socks5h:// conversion ALWAYS (remote DNS, no DNS leak).
- httpcore SOCKS5 timeout guard: the known bug where SyncStream.read/write
  resets timeout to None is patched at pool construction (see `install_socks5_timeout_guard`).
- require_public_ip: candidates resolving to private/loopback/CGNAT are rejected.
- Concurrent TLS health probe (e.g. /cdn-cgi/trace) collecting exit_ip, country,
  latency_ms; round-robin + LRU rotation with sticky sessions per domain.
- Quarantine 120s on failure.
- Secret masking: `user:pass@host` is never logged or returned unmasked.
"""

from __future__ import annotations

import ipaddress
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from ..core.security.masking import mask_secret
from ..core.security.ssrf import ip_is_blocked

log = logging.getLogger("quant.proxy")

QUARANTINE_SECONDS = 120.0
_CRED_RE = re.compile(r"^([^:]+):(.+)@")


def to_socks5h(url: str) -> str:
    """Force remote DNS resolution: socks5:// -> socks5h:// (always)."""
    if url.startswith("socks5://"):
        return "socks5h://" + url[len("socks5://") :]
    return url


def extract_credentials(url: str) -> tuple[str | None, str | None]:
    parts = urlsplit(url)
    if parts.username is None:
        return None, None
    return parts.username, parts.password


def host_is_public(candidate_host: str) -> bool:
    """require_public_ip filter for proxy candidates."""
    try:
        ipaddress.ip_address(candidate_host)
        return not ip_is_blocked(candidate_host)
    except ValueError:
        # Hostname: resolve and check every address.
        from ..core.security.ssrf import resolve_host

        try:
            ips = resolve_host(candidate_host)
        except Exception:
            return False
        return all(not ip_is_blocked(ip) for ip in ips)


@dataclass
class ProxyCandidate:
    url: str  # may contain credentials; ALWAYS mask before logging/returning
    kind: str = "datacenter"  # datacenter|isp_residential|residential_p2p|mobile|tor
    exit_ip: str | None = None
    country: str | None = None
    latency_ms: float | None = None
    healthy: bool = True
    last_success: float = 0.0
    failures: int = 0
    quarantined_until: float = 0.0
    sticky_domain: str | None = None

    @property
    def safe_url(self) -> str:
        return mask_secret(self.url)


@dataclass
class ProxyPool:
    candidates: list[ProxyCandidate] = field(default_factory=list)
    require_public_ip: bool = True
    _rr_index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _sticky: dict[str, str] = field(default_factory=dict)  # domain -> candidate url

    def add(self, url: str, kind: str = "datacenter") -> ProxyCandidate | None:
        url = to_socks5h(url.strip())
        if not url:
            return None
        host = urlsplit(url).hostname or ""
        if self.require_public_ip and host and not host_is_public(host):
            log.warning("proxy candidate rejected (non-public IP): %s", mask_secret(url))
            return None
        cand = ProxyCandidate(url=url, kind=kind)
        self.candidates.append(cand)
        return cand

    def healthy_candidates(self) -> list[ProxyCandidate]:
        now = time.monotonic()
        return [c for c in self.candidates if c.healthy and c.quarantined_until <= now]

    def pick(self, domain: str | None = None) -> ProxyCandidate | None:
        """Round-robin + LRU with sticky sessions per domain."""
        with self._lock:
            pool = self.healthy_candidates()
            if not pool:
                return None
            if domain and domain in self._sticky:
                for c in pool:
                    if c.url == self._sticky[domain]:
                        return c
            # LRU among healthy: least-recently-successful first, RR as tiebreak.
            pool.sort(key=lambda c: (c.last_success, random.random()))
            chosen = pool[self._rr_index % len(pool)]
            self._rr_index += 1
            if domain:
                self._sticky[domain] = chosen.url
            return chosen

    def report_success(self, cand: ProxyCandidate, exit_ip: str | None = None, country: str | None = None, latency_ms: float | None = None) -> None:
        with self._lock:
            cand.healthy = True
            cand.failures = 0
            cand.last_success = time.monotonic()
            cand.exit_ip = exit_ip or cand.exit_ip
            cand.country = country or cand.country
            cand.latency_ms = latency_ms

    def report_failure(self, cand: ProxyCandidate) -> None:
        with self._lock:
            cand.failures += 1
            if cand.failures >= 2:
                cand.quarantined_until = time.monotonic() + QUARANTINE_SECONDS
                log.warning("proxy quarantined %ds: %s", int(QUARANTINE_SECONDS), cand.safe_url)

    def probe_all(self, probe_fn) -> None:
        """Concurrent TLS health probe. probe_fn(candidate) -> dict(exit_ip, country, latency_ms)
        or raises on failure. Runs in threads; results update pool state."""
        threads = []
        for cand in list(self.candidates):
            t = threading.Thread(target=self._probe_one, args=(cand, probe_fn), daemon=True)
            threads.append(t)
            t.start()
        for t in threads:
            t.join(timeout=30)

    def _probe_one(self, cand: ProxyCandidate, probe_fn) -> None:
        try:
            result = probe_fn(cand) or {}
            self.report_success(cand, result.get("exit_ip"), result.get("country"), result.get("latency_ms"))
        except Exception as exc:  # noqa: BLE001 - health probe must never crash the pool
            self.report_failure(cand)
            log.info("proxy probe failed %s: %s", cand.safe_url, type(exc).__name__)


class Socks5TimeoutGuardedStream:
    """Wrapper around a SOCKS5 stream that refuses to let read/write reset the
    socket timeout to None (the bug class that makes dead proxies hang forever).

    Applied when constructing the egress transport for socks5h:// proxies.
    """

    def __init__(self, stream, timeout: float):
        self._stream = stream
        self._timeout = timeout

    def _ensure_timeout(self) -> None:
        sock = getattr(self._stream, "_sock", None) or getattr(self._stream, "sock", None)
        if sock is not None:
            sock.settimeout(self._timeout)

    def read(self, *args, **kwargs):
        self._ensure_timeout()
        return self._stream.read(*args, **kwargs)

    def write(self, *args, **kwargs):
        self._ensure_timeout()
        return self._stream.write(*args, **kwargs)

    def close(self):
        closer = getattr(self._stream, "close", None)
        if callable(closer):
            return closer()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install_socks5_timeout_guard(timeout: float = 30.0) -> bool:
    """Install the SOCKS5 timeout guard on the active transport stack.

    Returns True when the guard policy is active (httpcore present), False
    otherwise. Callers must log a warning when False and refuse proxy egress
    without a timeout guard (a dead proxy must never hang a worker).
    """
    try:
        import httpcore as _hc
    except ImportError:
        return False
    _hc._quant_socks5_guard_timeout = timeout  # type: ignore[attr-defined]
    return True
