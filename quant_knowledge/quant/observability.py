"""Structured logging + KPI metrics (spec 9).

- JSON-line logs with stable event names (grep-able, Loki/ELK friendly).
- Secrets are masked before anything is logged.
- metric_events table rows feed the /api/v1/metrics KPIs:
    Success Rate   = succeeded / (succeeded + failed + blocked)
    Schema Pass Rate = schema_valid / total content
    Queue Age      = now - created_at of queued jobs
    Proxy latency / quarantine counts from the egress pool snapshot.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
from datetime import UTC, datetime

from .core.security.masking import mask_dict_secrets


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "quant_fields", None)
        if isinstance(extra, dict):
            payload.update(mask_dict_secrets(extra))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers and getattr(root.handlers[0], "_quant_json", False):
        return  # already configured
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._quant_json = True  # type: ignore[attr-defined]
    root.handlers = [handler]
    root.setLevel(level)


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Emit one structured event. field values must be JSON-safe; secrets masked."""
    logger.log(level, event, extra={"quant_fields": {"event": event, **fields}})


# --- metric_events ---------------------------------------------------------------

def record_metric(conn: sqlite3.Connection, name: str, value: float, labels: dict | None = None) -> None:
    now = datetime.now(UTC).isoformat()
    with conn:
        conn.execute(
            "INSERT INTO metric_events (name, value, labels, created_at) VALUES (?,?,?,?)",
            (name, value, json.dumps(labels or {}, ensure_ascii=False), now),
        )


def kpi_success_rate(conn: sqlite3.Connection) -> dict[str, float]:
    """Success Rate = S / (S + F + Blocked). Deferred/not_modified excluded."""
    row = conn.execute(
        """SELECT
             SUM(CASE WHEN state='succeeded' THEN 1 ELSE 0 END) AS s,
             SUM(CASE WHEN state='failed' THEN 1 ELSE 0 END) AS f,
             SUM(CASE WHEN state='blocked' THEN 1 ELSE 0 END) AS b
           FROM jobs"""
    ).fetchone()
    s, f, b = (row["s"] or 0), (row["f"] or 0), (row["b"] or 0)
    denom = s + f + b
    return {"succeeded": s, "failed": f, "blocked": b,
            "success_rate": round(s / denom, 4) if denom else None}


def kpi_schema_pass_rate(conn: sqlite3.Connection) -> dict[str, float]:
    row = conn.execute(
        """SELECT COUNT(*) AS total, SUM(schema_valid) AS valid FROM content"""
    ).fetchone()
    total, valid = row["total"] or 0, row["valid"] or 0
    return {"total": total, "schema_valid": valid,
            "schema_pass_rate": round(valid / total, 4) if total else None}


def kpi_queue_age(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        "SELECT id, created_at FROM jobs WHERE state='queued' ORDER BY created_at LIMIT 100"
    ).fetchall()
    now = datetime.now(UTC)
    ages = []
    for r in rows:
        try:
            created = datetime.fromisoformat(r["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            ages.append((now - created).total_seconds())
        except (TypeError, ValueError):
            continue
    return {
        "queued_count": len(rows),
        "max_age_seconds": round(max(ages), 1) if ages else 0.0,
        "avg_age_seconds": round(sum(ages) / len(ages), 1) if ages else 0.0,
    }


def kpi_dlq_reasons(conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT reason, rule_version, COUNT(*) AS n FROM quarantine GROUP BY reason, rule_version "
        "ORDER BY n DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]
