"""Per-domain rate limiting + operator pacing + domain pause on 429/503.

- Operator pacing: delay_ms + jitter_ms counted AFTER each request completes
  (the spec's "นับหลังคำขอจบ").
- Per-domain min interval derived from noise profile.
- DomainPause: exponential backoff keyed by domain; Retry-After honored.
"""
from __future__ import annotations

import random
import threading
import time
from urllib.parse import urlsplit

NOISE_INTERVALS = {  # base seconds between requests to the SAME domain
    "quiet": 3.0,
    "balanced": 1.2,
    "aggressive": 0.3,
}


class DomainRateLimiter:
    def __init__(self):
        self._lock = threading.Lock()
        self._last: dict[str, float] = {}
        self._paused_until: dict[str, float] = {}
        self._backoff_exp: dict[str, int] = {}

    # -- pacing -------------------------------------------------------------
    def operator_pacing(self, delay_ms: int, jitter_ms: int) -> float:
        """Sleep helper value: caller sleeps AFTER request completion."""
        return (delay_ms + random.randint(0, max(jitter_ms, 0))) / 1000.0

    def wait_interval(self, url: str, noise: str) -> float:
        """Block until this domain's slot is free; returns seconds waited."""
        domain = urlsplit(url).netloc.lower()
        interval = NOISE_INTERVALS.get(noise, 1.2)
        waited = 0.0
        while True:
            with self._lock:
                now = time.time()
                paused = self._paused_until.get(domain, 0.0)
                last = self._last.get(domain, 0.0)
                earliest = max(last + interval, paused)
                if now >= earliest:
                    self._last[domain] = now
                    return waited
                sleep_s = earliest - now
            time.sleep(min(sleep_s, 1.0))
            waited += min(sleep_s, 1.0)

    # -- pause / backoff ------------------------------------------------------
    def pause_domain(self, url: str, retry_after: float | None = None,
                     base_s: float = 5.0, max_s: float = 300.0) -> float:
        """429/503 → exponential backoff + domain pause. Honors Retry-After."""
        domain = urlsplit(url).netloc.lower()
        with self._lock:
            exp = self._backoff_exp.get(domain, 0)
            delay = min(base_s * (2 ** exp), max_s)
            if retry_after is not None:
                delay = max(delay, min(float(retry_after), max_s))
            self._backoff_exp[domain] = exp + 1
            self._paused_until[domain] = time.time() + delay
            return delay

    def reset_domain(self, url: str) -> None:
        domain = urlsplit(url).netloc.lower()
        with self._lock:
            self._backoff_exp.pop(domain, None)

    def paused_for(self, url: str) -> float:
        domain = urlsplit(url).netloc.lower()
        with self._lock:
            return max(0.0, self._paused_until.get(domain, 0.0) - time.time())


class SocksTimeoutGuard:
    """httpcore SOCKS5 hang guard.

    Applies an overall wall-clock budget around each request and converts a
    stuck SOCKS connect into a retryable timeout error instead of a hung
    worker. (httpx already maps httpcore timeouts; this adds the outer cap.)
    """

    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s

    class SocksTimeout(Exception):
        pass

    def wrap(self, fn, *args, **kwargs):
        import concurrent.futures as cf

        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fn, *args, **kwargs)
            try:
                return fut.result(timeout=self.timeout_s)
            except cf.TimeoutError:
                fut.cancel()
                raise SocksTimeoutGuard.SocksTimeout(
                    f"request exceeded SOCKS/overall timeout {self.timeout_s}s"
                )
