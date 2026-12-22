"""API authentication: static API key (lean mode) + Idempotency-Key handling.

- All /api/v1/* routes except /health require `X-API-Key` matching the
  configured key (constant-time compare).
- POST /api/v1/ingest additionally requires an `Idempotency-Key` header;
  duplicate keys return the original result (200) without re-processing.
"""

from __future__ import annotations

import hmac
import sqlite3
from datetime import UTC, datetime

from fastapi import HTTPException, Request, Security
from fastapi.security.api_key import APIKeyHeader

from ..config import get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str | None = Security(api_key_header)) -> str:
    settings = get_settings()
    if not api_key or not hmac.compare_digest(api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")
    return api_key


class IdempotencyStore:
    """Durable idempotency for POST endpoints (key -> stored response)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def get(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT response_json, status_code FROM idempotency_keys WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        import json

        return {"status_code": row["status_code"], "body": json.loads(row["response_json"])}

    def put(self, key: str, status_code: int, body: dict) -> None:
        import json

        now = datetime.now(UTC).isoformat()
        with self.conn:
            self.conn.execute(
                """INSERT INTO idempotency_keys (key, status_code, response_json, created_at)
                   VALUES (?,?,?,?) ON CONFLICT(key) DO NOTHING""",
                (key, status_code, json.dumps(body, ensure_ascii=False, default=str), now),
            )


async def get_idempotency_key(request: Request) -> str:
    key = request.headers.get("idempotency-key") or request.headers.get("Idempotency-Key")
    if not key or len(key) > 200:
        raise HTTPException(status_code=422, detail="Idempotency-Key header required (max 200 chars)")
    return key
