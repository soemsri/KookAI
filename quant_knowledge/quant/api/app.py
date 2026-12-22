"""QUANT Knowledge REST API (FastAPI + Pydantic + OpenAPI).

Endpoints (spec 9):
  GET  /health
  GET  /api/v1/metrics
  POST /api/v1/ingest                 (Auth + Idempotency-Key)
  GET  /api/v1/sources                (cursor pagination)
  POST /api/v1/sources
  PATCH /api/v1/sources/{id}/status
  GET  /api/v1/content                (cursor pagination + filters)
  GET  /api/v1/content/export         (format=json|csv)
  GET  /api/v1/jobs                   (queue state counts)
  GET  /api/v1/quarantine
  POST /api/v1/control/play|pause|stop-drain|repair-failed
  GET  /api/v1/outbox                 (transactional outbox peek for consumers)

FencingTokenError from any queue operation surfaces as HTTP 409.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import sqlite3
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..config import get_settings
from ..core.contracts import IngestRequest, Source, SourceStatus
from ..core.exceptions import FencingTokenError
from ..core.ids import content_fingerprint, content_idempotency_key, new_id
from ..core.queue.durable import DurableQueue
from ..core.storage import gold as gold_repo
from ..core.storage import sources as sources_repo
from ..observability import (
    configure_logging,
    kpi_dlq_reasons,
    kpi_queue_age,
    kpi_schema_pass_rate,
    kpi_success_rate,
    log_event,
)
from .auth import IdempotencyStore, get_idempotency_key, require_api_key

app = FastAPI(
    title="QUANT Knowledge",
    version="0.1.0",
    description="Web/Social Media Crawler & Data Ingestion Platform",
)

# Single shared connection (SQLite WAL: one writer, many readers).
_conn: sqlite3.Connection | None = None


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = _open_conn()
    return _conn


def _open_conn() -> sqlite3.Connection:
    from ..core.storage.db import connect

    settings = get_settings()
    settings.ensure_dirs()
    return connect(settings.db_path)


@app.on_event("startup")
def _startup() -> None:
    configure_logging()
    log_event(logging.getLogger("quant.api"), "api_started", port=get_settings().api_port)


# --- models -------------------------------------------------------------------------


class SourceCreate(BaseModel):
    url: str
    source_type: str
    url_kind: str = "page"
    schedule: str = "daily"
    timezone_hint: str | None = None
    credential_ref: str | None = None
    status: str = "active"
    notes: str = ""


class ControlRequest(BaseModel):
    job_ids: list[str] = []


# --- health / metrics ------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    conn = get_conn()
    row = conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()
    return {"status": "ok", "schema_version": row["value"] if row else None,
            "time": datetime.now(UTC).isoformat()}


@app.get("/api/v1/metrics")
def metrics(_: str = Depends(require_api_key)) -> dict:
    conn = get_conn()
    counts = DurableQueue(conn).counts_by_state()
    return {
        "success_rate": kpi_success_rate(conn),
        "schema_pass_rate": kpi_schema_pass_rate(conn),
        "queue_age": kpi_queue_age(conn),
        "job_states": counts,
        "dlq_reasons": kpi_dlq_reasons(conn),
    }


# --- ingest ---------------------------------------------------------------------------


@app.post("/api/v1/ingest", status_code=201)
async def ingest(
    request: Request,
    body: IngestRequest,
    api_key: str = Depends(require_api_key),
    idempotency_key: str = Depends(get_idempotency_key),
) -> JSONResponse:
    """Push external content into the platform. Durable + idempotent."""
    store = IdempotencyStore(get_conn())
    cached = store.get(idempotency_key)
    if cached is not None:
        return JSONResponse(status_code=cached["status_code"], content=cached["body"])

    conn = get_conn()
    try:
        content = _content_from_ingest(body)
        key = content_idempotency_key(content.source_url, content.content_hash or idempotency_key)
        action = gold_repo.upsert_content(
            conn, content, idempotency_key=key,
            event_payload={"ingest": True, "source_url": content.source_url},
        )
        result = {"status": "accepted", "action": action, "content_id": content.id,
                  "quality_status": content.quality_status}
        status_code = 201
    except FencingTokenError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    store.put(idempotency_key, status_code, result)
    log_event(logging.getLogger("quant.api"), "ingest", action=action)
    return JSONResponse(status_code=status_code, content=result)


def _content_from_ingest(body: IngestRequest):
    from ..core.contracts import Content

    content = Content(
        id=new_id("cnt"),
        source_id=body.source_id,
        source_url=body.source_url,
        title=body.title,
        body=body.body,
        published=body.published,
        price=body.price,
        currency=body.currency,
        media_urls=body.media_urls,
        category=body.category,
        page_type=body.page_type,
        extraction_method="api_ingest",
        fetched_at=datetime.now(UTC),
    )
    content.content_hash = content_fingerprint(content.title, content.body)

    from ..pipeline.quality_gate import evaluate

    verdict = evaluate(content)
    content.quality_status = "accepted" if verdict.accepted else "rejected"
    if not verdict.accepted:
        gold_repo.quarantine_record(
            get_conn(), source_url=body.source_url, reason=verdict.status,
            rule_version=verdict.rule_version, detail=verdict.reason,
            payload={"title": content.title},
        )
    return content


# --- sources --------------------------------------------------------------------------


@app.get("/api/v1/sources")
def list_sources(
    _: str = Depends(require_api_key),
    cursor: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    status: str | None = None,
) -> dict:
    conn = get_conn()
    rows = sources_repo.list_sources(conn, status=status, limit=limit + 1)
    items = [s.model_dump(mode="json") for s in rows[:limit]]
    next_cursor = items[-1]["id"] if len(rows) > limit else None
    return {"items": items, "next_cursor": next_cursor}


@app.post("/api/v1/sources", status_code=201)
def create_source(body: SourceCreate, _: str = Depends(require_api_key)) -> dict:
    conn = get_conn()
    from ..core.contracts import SourceType, UrlKind

    try:
        source = Source(
            id=new_id("src"),
            url=body.url,
            source_type=SourceType(body.source_type),
            url_kind=UrlKind(body.url_kind),
            schedule=body.schedule,
            timezone_hint=body.timezone_hint,
            credential_ref=body.credential_ref,
            status=SourceStatus(body.status),
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    saved = sources_repo.upsert_source(conn, source)
    return saved.model_dump(mode="json")


@app.patch("/api/v1/sources/{source_id}/status")
def set_source_status(source_id: str, body: dict, _: str = Depends(require_api_key)) -> dict:
    conn = get_conn()
    try:
        status = SourceStatus(body.get("status", ""))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="invalid status") from exc
    if not sources_repo.set_source_status(conn, source_id, status):
        raise HTTPException(status_code=404, detail="source not found")
    return {"id": source_id, "status": status.value}


# --- content --------------------------------------------------------------------------


@app.get("/api/v1/content")
def list_content(
    _: str = Depends(require_api_key),
    cursor: str | None = None,
    limit: int = Query(50, ge=1, le=200),
    source_id: str | None = None,
    category: str | None = None,
    quality_status: str | None = None,
) -> dict:
    conn = get_conn()
    items, next_cursor = gold_repo.list_content(
        conn, cursor=cursor, limit=limit, source_id=source_id,
        category=category, quality_status=quality_status,
    )
    return {"items": items, "next_cursor": next_cursor}


@app.get("/api/v1/content/export")
def export_content(
    _: str = Depends(require_api_key),
    format: str = Query("json", pattern="^(json|csv)$"),
    source_id: str | None = None,
    category: str | None = None,
    limit: int = Query(1000, ge=1, le=10000),
) -> Response:
    conn = get_conn()
    items, _ = gold_repo.list_content(conn, limit=limit, source_id=source_id, category=category)
    if format == "csv":
        buf = io.StringIO()
        fields = ["id", "source_url", "title", "published_iso", "price", "currency",
                  "area_sq_meters", "category", "quality_status", "media_urls"]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for item in items:
            row = dict(item)
            row["media_urls"] = json.dumps(row.get("media_urls") or [], ensure_ascii=False)
            writer.writerow(row)
        return Response(content=buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=quant_content.csv"})
    return JSONResponse({"items": items, "count": len(items)})


# --- jobs / control --------------------------------------------------------------------


@app.get("/api/v1/jobs")
def jobs_status(_: str = Depends(require_api_key)) -> dict:
    conn = get_conn()
    queue = DurableQueue(conn)
    return {"counts": queue.counts_by_state()}


@app.get("/api/v1/quarantine")
def quarantine_list(
    _: str = Depends(require_api_key),
    limit: int = Query(50, ge=1, le=500),
) -> dict:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM quarantine ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["payload"] = json.loads(d.get("payload") or "{}")
        items.append(d)
    return {"items": items}


@app.get("/api/v1/outbox")
def outbox_peek(_: str = Depends(require_api_key), limit: int = Query(50, ge=1, le=500)) -> dict:
    conn = get_conn()
    events = gold_repo.drain_outbox(conn, limit=limit)
    return {"items": events}


@app.post("/api/v1/control/{action}")
def control(action: str, body: ControlRequest, _: str = Depends(require_api_key)) -> dict:
    from ..workers.scheduler import Scheduler

    conn = get_conn()
    sched = Scheduler(conn)
    if action == "play":
        sched.play()
    elif action == "pause":
        sched.pause()
    elif action == "stop-drain":
        sched.stop_and_drain()
    elif action == "repair-failed":
        repaired = sched.repair_failed(body.job_ids)
        return {"repaired": repaired}
    else:
        raise HTTPException(status_code=404, detail="unknown control action")
    return sched.status().__dict__


# --- error handling ----------------------------------------------------------------------


@app.exception_handler(FencingTokenError)
def fencing_handler(request: Request, exc: FencingTokenError):
    return JSONResponse(status_code=409, content={"detail": str(exc), "code": "fencing_conflict"})
