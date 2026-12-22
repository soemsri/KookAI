"""In-memory request metrics endpoint."""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

from ..schemas import MetricsOut

router = APIRouter(tags=["ops"])


@router.get("/metrics", response_model=MetricsOut)
def metrics(request: Request):
    state = request.app.state
    total = state.requests_total
    avg = (state.latency_sum_ms / total) if total else 0.0
    return MetricsOut(
        requests_total=total,
        avg_latency_ms=round(avg, 3),
        uptime_seconds=round(time.time() - state.started_at, 3),
        rate_limit_per_minute=state.settings.rate_limit_per_minute,
    )