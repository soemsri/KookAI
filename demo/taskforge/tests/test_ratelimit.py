"""Rate limiting: per-IP token bucket, 429 + Retry-After, exempt paths."""
from conftest import auth, register


def test_bucket_enforced_and_429_with_retry_after(make_client):
    # capacity 5 req/min; TestClient always appears as IP "testclient"
    c, _ = make_client(rate_limit_per_minute=5)
    token = register(c, "rapid")  # consumes 2 tokens (register + login)

    # 3 more requests fit in the bucket
    for _ in range(3):
        assert c.get("/api/auth/me", headers=auth(token)).status_code == 200

    # 6th request in the window is rejected
    r = c.get("/api/auth/me", headers=auth(token))
    assert r.status_code == 429
    assert r.json()["detail"] == "Rate limit exceeded"
    assert "retry-after" in {k.lower() for k in r.headers}
    assert int(r.headers["retry-after"]) >= 1


def test_health_and_metrics_exempt_from_limit(make_client):
    c, _ = make_client(rate_limit_per_minute=2)
    # burn the whole bucket on protected routes
    for _ in range(2):
        assert c.get("/api/projects").status_code == 401
    # exempt paths still answer even with an empty bucket
    assert c.get("/health").status_code == 200
    assert c.get("/metrics").status_code == 200
    # ...but normal routes are still limited
    assert c.get("/api/projects").status_code == 429


def test_separate_ips_have_separate_buckets(make_client):
    """The limiter keys on client IP; two clients must not share a bucket."""
    from app.rates import TokenBucketLimiter

    limiter = TokenBucketLimiter(per_minute=1)
    assert limiter.allow("1.1.1.1")[0] is True
    assert limiter.allow("1.1.1.1")[0] is False
    assert limiter.allow("2.2.2.2")[0] is True  # different IP -> fresh bucket