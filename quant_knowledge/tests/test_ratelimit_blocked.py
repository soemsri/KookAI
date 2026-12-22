"""Mandatory test group 7: rate limit vs blocked classification.

429/5xx -> defer + backoff (+Retry-After); 401/403/CAPTCHA -> blocked, never retried;
404 -> not_found; 410 -> gone. Also exercises the per-domain rate limiter itself.
"""

from __future__ import annotations

import time

import pytest

from quant.config import NOISE_PROFILES
from quant.core.contracts import FetchOutcome
from quant.core.errors import backoff_delay, classify_exception, classify_http, parse_retry_after
from quant.core.ratelimit import DomainRateLimiter


class TestHttpClassification:
    def test_429_retryable_with_retry_after(self):
        c = classify_http(429, "slow down", attempt=1, retry_after_header="7")
        assert c.outcome == FetchOutcome.RETRYABLE and c.retryable
        assert c.retry_after == 7
        assert c.backoff >= 7  # server delay wins over local backoff
        assert c.rotate_proxy is True

    def test_503_retryable_backoff_grows(self):
        c1 = classify_http(503, attempt=1)
        c3 = classify_http(503, attempt=3)
        assert c1.outcome == FetchOutcome.RETRYABLE
        assert c3.backoff > c1.backoff

    def test_403_blocked_never_retried(self):
        c = classify_http(403, "Access denied")
        assert c.outcome == FetchOutcome.BLOCKED
        assert c.retryable is False and c.blocked is True

    def test_401_blocked(self):
        c = classify_http(401, "")
        assert c.outcome == FetchOutcome.BLOCKED and c.blocked

    def test_captcha_body_on_200_is_blocked(self):
        # Some sites return 200 + captcha interstitial. HTTP 200 != success.
        c = classify_http(200, "<html>captcha required to continue</html>")
        assert c.outcome == FetchOutcome.BLOCKED

    def test_404_not_found(self):
        c = classify_http(404)
        assert c.outcome == FetchOutcome.NOT_FOUND and not c.retryable

    def test_410_gone(self):
        c = classify_http(410)
        assert c.outcome == FetchOutcome.GONE and not c.retryable

    def test_5xx_other_retryable(self):
        assert classify_http(500).outcome == FetchOutcome.RETRYABLE
        assert classify_http(502).outcome == FetchOutcome.RETRYABLE
        assert classify_http(504).outcome == FetchOutcome.RETRYABLE

    def test_2xx_ok(self):
        assert classify_http(200).outcome == FetchOutcome.OK

    def test_timeout_exception_retryable_no_raw_body(self):
        import httpx

        exc = httpx.ReadTimeout("secret upstream detail here")
        c = classify_exception(exc, attempt=1)
        assert c.retryable is True
        assert "secret upstream detail" not in c.reason  # only the type name

    def test_parse_retry_after_http_date(self):
        from datetime import UTC, datetime

        now = datetime(2024, 8, 9, 12, 0, 0, tzinfo=UTC)
        d = parse_retry_after("Fri, 09 Aug 2024 12:01:00 +0000", now=now.timestamp())
        assert d == pytest.approx(60.0, abs=2)

    def test_backoff_capped(self):
        assert backoff_delay(attempt=50, cap=3600) <= 3600 * 1.5  # jitter allowance


class TestDomainRateLimiter:
    def _limiter(self, **overrides) -> DomainRateLimiter:
        import random

        profile = dict(NOISE_PROFILES["aggressive"])
        profile.update(overrides)
        return DomainRateLimiter(profile, jitter_random=random.Random(42))

    def test_pacing_enforced_between_requests(self):
        limiter = self._limiter(min_delay=0.2, jitter=0.0)
        t0 = time.monotonic()
        limiter.acquire("https://a.example.com/x")
        limiter.release("https://a.example.com/x")
        limiter.acquire("https://a.example.com/y")
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.15  # pacing held (allow small clock slack)

    def test_hourly_budget_blocks(self):
        limiter = self._limiter(hourly_budget=2, min_delay=0.0, jitter=0.0)
        for i in range(2):
            assert limiter.acquire(f"https://a.example.com/{i}", timeout=1) is True
            limiter.release(f"https://a.example.com/{i}")  # release counts against budget
        # Third request exceeds budget -> must not proceed within the timeout.
        start = time.monotonic()
        ok = limiter.acquire("https://a.example.com/2", timeout=0.3)
        assert ok is False
        assert time.monotonic() - start >= 0.25

    def test_different_hosts_independent(self):
        limiter = self._limiter()
        assert limiter.acquire("https://a.example.com/1") is True
        assert limiter.acquire("https://b.example.com/1") is True

    def test_cooldown_defers_host(self):
        limiter = self._limiter()
        limiter.cooldown("https://a.example.com/x", seconds=30)
        start = time.monotonic()
        ok = limiter.acquire("https://a.example.com/y", timeout=0.2)
        assert ok is False
        assert time.monotonic() - start >= 0.15
