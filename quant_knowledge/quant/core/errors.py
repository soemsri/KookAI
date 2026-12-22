"""Smart error classification & backoff (retry_policy).

Rules (from spec section 4.6):
- 429/503/500/502/504/timeout -> retryable: read Retry-After (seconds or HTTP-date),
  exponential backoff + jitter, domain cooldown, rotate proxy.
- 401/403/CAPTCHA/Turnstile/DataDome/paywall -> blocked: STOP retrying immediately.
- 404 -> not_found; 410 -> gone (kept distinct; never guess deletion from 403/timeout).
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

from .contracts import FetchOutcome

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
NOT_FOUND_STATUS = {404}
GONE_STATUS = {410}
BLOCKED_STATUS = {401, 403}

# Anti-bot / paywall signals scanned from a *bounded, sanitized* snippet only.
ANTIBOT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"cf-challenge",
        r"turnstile",
        r"challenge-platform",
        r"just a moment",
        r"cloudflare",
        r"datadome",
        r"captcha",  # covers recaptcha/hcaptcha interstitials too
        r"are you a robot",
        r"unusual traffic",
        r"subscribe to (read|continue)",
        r"paywall",
        r"sign in to continue",
    )
]


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """Retry-After may be delta-seconds or an HTTP-date. Returns delay seconds or None."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return max(0.0, float(value))
    try:
        dt = parsedate_to_datetime(value)
        if dt is None:
            return None
        now = now if now is not None else time.time()
        return max(0.0, dt.timestamp() - now)
    except (TypeError, ValueError, OverflowError):
        return None


def backoff_delay(attempt: int, base: float = 2.0, cap: float = 3600.0, jitter: float = 0.25) -> float:
    """Exponential backoff with full jitter: base * 2^attempt, capped, +/- jitter."""
    delay = min(cap, base * (2**max(0, attempt - 1)))
    jitter_amt = delay * jitter
    return max(0.0, delay + random.uniform(-jitter_amt, jitter_amt))


def looks_like_antibot(body_snippet: str) -> bool:
    """body_snippet must already be truncated/sanitized by the caller (<= 4KB)."""
    return any(p.search(body_snippet or "") for p in ANTIBOT_PATTERNS)


@dataclass(frozen=True)
class ErrorClassification:
    outcome: FetchOutcome
    retryable: bool
    blocked: bool
    retry_after: float | None = None  # server-provided delay, if any
    backoff: float = 0.0
    domain_cooldown: float = 0.0  # seconds to cool the whole host after 429/503
    rotate_proxy: bool = False
    reason: str = ""


def classify_http(
    status: int,
    body_snippet: str = "",
    attempt: int = 1,
    retry_after_header: str | None = None,
) -> ErrorClassification:
    if status in BLOCKED_STATUS or looks_like_antibot(body_snippet):
        return ErrorClassification(
            outcome=FetchOutcome.BLOCKED,
            retryable=False,
            blocked=True,
            reason="anti_bot_or_auth" if status in (401, 403) else "antibot_signal_in_body",
        )
    if status in RETRYABLE_STATUS:
        server_delay = parse_retry_after(retry_after_header)
        bo = backoff_delay(attempt)
        delay = max(server_delay, bo) if server_delay is not None else bo
        return ErrorClassification(
            outcome=FetchOutcome.RETRYABLE,
            retryable=True,
            blocked=False,
            retry_after=server_delay,
            backoff=delay,
            domain_cooldown=min(delay, 300.0),
            rotate_proxy=status == 429,
            reason=f"http_{status}",
        )
    if status in GONE_STATUS:
        return ErrorClassification(outcome=FetchOutcome.GONE, retryable=False, blocked=False, reason="http_410_gone")
    if status in NOT_FOUND_STATUS:
        return ErrorClassification(outcome=FetchOutcome.NOT_FOUND, retryable=False, blocked=False, reason="http_404")
    if 200 <= status < 300:
        return ErrorClassification(outcome=FetchOutcome.OK, retryable=False, blocked=False, reason="ok")
    return ErrorClassification(
        outcome=FetchOutcome.RETRYABLE if 500 <= status < 600 else FetchOutcome.UNSUPPORTED,
        retryable=500 <= status < 600,
        blocked=False,
        backoff=backoff_delay(attempt) if status >= 500 else 0.0,
        reason=f"http_{status}",
    )


def classify_exception(exc: BaseException, attempt: int = 1) -> ErrorClassification:
    """Timeouts / connection errors are retryable. Never embed the exception's raw payload
    beyond a short type name in `reason` (security hygiene: no raw upstream bodies)."""
    name = type(exc).__name__
    return ErrorClassification(
        outcome=FetchOutcome.RETRYABLE,
        retryable=True,
        blocked=False,
        backoff=backoff_delay(attempt),
        domain_cooldown=30.0,
        reason=f"exception:{name}",
    )
