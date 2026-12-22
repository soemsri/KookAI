"""Per-IP token-bucket rate limiter, implemented as pure-ASGI middleware.

A pure ASGI middleware (instead of BaseHTTPMiddleware) so WebSocket
connections pass through untouched.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict


class TokenBucketLimiter:
    """Classic token bucket: capacity == requests/minute, refilled continuously."""

    def __init__(self, per_minute: int):
        self.capacity = float(max(per_minute, 1))
        self.refill_per_sec = self.capacity / 60.0
        self._buckets: dict[str, list[float]] = defaultdict(lambda: [self.capacity, time.monotonic()])

    def _refill(self, bucket: list[float]) -> None:
        now = time.monotonic()
        elapsed = now - bucket[1]
        bucket[0] = min(self.capacity, bucket[0] + elapsed * self.refill_per_sec)
        bucket[1] = now

    def allow(self, key: str) -> tuple[bool, float]:
        """Consume one token. Returns (allowed, retry_after_seconds)."""
        bucket = self._buckets[key]
        self._refill(bucket)
        if bucket[0] >= 1.0:
            bucket[0] -= 1.0
            return True, 0.0
        # time until one full token is available
        return False, (1.0 - bucket[0]) / self.refill_per_sec

    def reset(self) -> None:
        self._buckets.clear()


class RateLimitMiddleware:
    EXEMPT_PREFIXES = ("/health", "/metrics")

    def __init__(self, app, limiter: TokenBucketLimiter, exempt: tuple[str, ...] = ()):
        self.app = app
        self.limiter = limiter
        self.exempt = tuple(exempt) or self.EXEMPT_PREFIXES

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if any(path == p or path.startswith(p + "/") for p in self.exempt):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        ip = client[0] if client else "unknown"
        allowed, retry_after = self.limiter.allow(ip)
        if not allowed:
            body = json.dumps({"detail": "Rate limit exceeded"}).encode()
            await send({
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"retry-after", str(max(1, int(retry_after) or 1)).encode()),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)