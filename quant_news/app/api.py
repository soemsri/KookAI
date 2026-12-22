"""Control Plane API (FastAPI). Never blocks on crawling — control endpoints
flip engine state / enqueue only. Worker pool lives in background threads
(see engine.Engine), so a slow page can't hang the API.

SSE stream at /api/stream with /api/poll as the documented fallback.
"""
from __future__ import annotations

import asyncio
import csv
import html as html_mod
import io
import json
import time
from typing import Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .cleanse import mask_pdp
from .config import CrawlerSettings, SettingsStore, mask_proxy_url, normalize_proxy_url
from .db import Database, FencedError
from .engine import Engine

app = FastAPI(title="QUANT NEWS — Crawler Control Console", version="1.0.0")

# NOTE: request models MUST live at module scope — api.py uses
# `from __future__ import annotations`, so classes defined inside create_app()
# cannot be resolved by FastAPI's get_type_hints and would be misread as
# query parameters (422 "missing").
class SourceIn(BaseModel):
    url: str
    enabled: bool = True
    note: str = ""


class SourcePatch(BaseModel):
    enabled: Optional[bool] = None
    note: Optional[str] = None
    url: Optional[str] = None


class ProxyTestIn(BaseModel):
    proxy: str
    test_url: str = "https://api.ipify.org?format=json"


# wired in create_app()
db: Database = None  # type: ignore
engine: Engine = None  # type: ignore
store: SettingsStore = None  # type: ignore


def create_app(database: Database, crawler_engine: Engine, settings_store: SettingsStore) -> FastAPI:
    global db, engine, store
    db, engine, store = database, crawler_engine, settings_store

    @app.exception_handler(FencedError)
    async def fenced_handler(request: Request, exc: FencedError):
        # stale worker writes are rejected with 409 (fencing contract)
        return JSONResponse(status_code=409, content={"error": str(exc)})

    # ------------------------------------------------------------- models

    # ------------------------------------------------------------- pages
    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        from pathlib import Path
        index = Path(__file__).resolve().parent / "static" / "index.html"
        return HTMLResponse(index.read_text(encoding="utf-8"))

    # ------------------------------------------------------------- state
    @app.get("/api/state")
    def state():
        st = engine.status()
        events = db.query_all(
            "SELECT id, ts, level, kind, message FROM events ORDER BY id DESC LIMIT 30")
        runs = db.query_all("SELECT id, state, started_at, ended_at FROM runs "
                            "ORDER BY started_at DESC LIMIT 5")
        return {**st,
                "events": [dict(e) for e in events][::-1],
                "runs": [dict(r) for r in runs],
                "settings": json.loads(store.get().model_dump_json()),
                "server_time": time.time()}

    @app.get("/api/poll")
    def poll(after_id: int = 0):
        """Polling fallback for the SSE stream."""
        events = db.query_all(
            "SELECT id, ts, level, kind, message FROM events WHERE id > ? ORDER BY id LIMIT 100",
            (after_id,))
        return {"state": engine.status(), "events": [dict(e) for e in events]}

    @app.get("/api/stream")
    async def stream():
        """SSE: state + incremental events. Client falls back to /api/poll if this fails."""
        async def gen():
            last_id = 0
            tick = 0
            while True:
                if await request.is_disconnected():
                    break
                events = db.query_all(
                    "SELECT id, ts, level, kind, message FROM events WHERE id > ? "
                    "ORDER BY id LIMIT 100", (last_id,))
                payload = {"type": "events", "events": [dict(e) for e in events]}
                if events:
                    last_id = events[-1]["id"]
                tick += 1
                if tick % 3 == 1:  # state every ~3s
                    payload["state"] = engine.status()
                yield f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
                await asyncio.sleep(1.0)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------- control
    @app.post("/api/control/play")
    def play():
        st = engine.status()
        if st["state"] == "paused":
            return engine.resume()
        return engine.start()

    @app.post("/api/control/pause")
    def pause():
        return engine.pause()

    @app.post("/api/control/stop")
    def stop():
        return engine.stop_and_drain()

    @app.post("/api/control/repair")
    def repair():
        return engine.repair_failed()

    # ------------------------------------------------------------- settings
    @app.get("/api/settings")
    def get_settings():
        s = store.get()
        d = json.loads(s.model_dump_json())
        d["proxy"]["proxies_masked"] = [mask_proxy_url(p) for p in d["proxy"]["proxies"]]
        return d

    @app.put("/api/settings")
    def put_settings(body: dict):
        current = store.get()
        merged = {**current.model_dump(), **{k: v for k, v in body.items() if k != "proxy"}}
        if "proxy" in body and isinstance(body["proxy"], dict):
            pb = dict(body["proxy"])
            # UI sends masked placeholders — keep real values unless changed
            cur_proxies = current.proxy.proxies
            if pb.get("proxies") is not None:
                new_lines = [p for p in pb["proxies"]
                             if "***:***" not in p and p.strip()]
                # preserve masked entries positionally when unchanged;
                # drop masked lines with no real match (user removed them)
                merged_proxies = []
                for p in pb["proxies"]:
                    if "***:***" in p:
                        host = p.split("@")[-1]
                        match = next((c for c in cur_proxies
                                      if c.split("@")[-1] == host and "***" not in c), None)
                        if match:
                            merged_proxies.append(match)
                    else:
                        merged_proxies.append(p)
                pb["proxies"] = merged_proxies if merged_proxies or not pb["proxies"] else cur_proxies
            merged["proxy"] = {**current.proxy.model_dump(), **pb}
        try:
            s2 = CrawlerSettings.model_validate(merged)
        except Exception as e:
            raise HTTPException(422, f"invalid settings: {e}")
        store.save(s2)
        db.log_event("settings", "settings updated (applies to NEXT run only)")
        return {"ok": True, "note": "ค่าที่แก้จะใช้กับรอบใหม่ (new runs only)"}

    # ------------------------------------------------------------- sources
    @app.get("/api/sources")
    def list_sources():
        return [dict(r) for r in db.query_all("SELECT * FROM sources ORDER BY id")]

    @app.post("/api/sources")
    def add_source(body: SourceIn):
        u = body.url.strip()
        if not u.startswith(("http://", "https://")):
            raise HTTPException(422, "url must be http(s)")
        try:
            cur = db.execute("INSERT INTO sources(url, enabled, note) VALUES(?,?,?)",
                             (u, int(body.enabled), body.note))
            db.commit()
        except Exception:
            raise HTTPException(409, "source already exists")
        db.log_event("sources", f"added source {u}")
        return {"ok": True, "id": cur.lastrowid}

    @app.patch("/api/sources/{sid}")
    def patch_source(sid: int, body: SourcePatch):
        fields, params = [], []
        if body.enabled is not None:
            fields.append("enabled=?"); params.append(int(body.enabled))
        if body.note is not None:
            fields.append("note=?"); params.append(body.note)
        if body.url is not None:
            fields.append("url=?"); params.append(body.url.strip())
        if not fields:
            raise HTTPException(422, "nothing to update")
        params.append(sid)
        db.execute(f"UPDATE sources SET {', '.join(fields)} WHERE id=?", tuple(params))
        db.commit()
        db.log_event("sources", f"source #{sid} updated")
        return {"ok": True}

    @app.delete("/api/sources/{sid}")
    def delete_source(sid: int):
        db.execute("DELETE FROM sources WHERE id=?", (sid,))
        db.commit()
        db.log_event("sources", f"source #{sid} deleted")
        return {"ok": True}

    # ------------------------------------------------------------- proxy
    @app.post("/api/proxy/test")
    def proxy_test(body: ProxyTestIn):
        from .fetch import LadderFetcher
        f = LadderFetcher(store.get(), db, engine.limiter,
                          lambda k, m, lv="info": db.log_event(k, m, lv))
        result = f.test_proxy(body.proxy, body.test_url)
        db.log_event("proxy", f"test {result['masked']} → {'ok' if result['ok'] else result.get('error')}",
                     "info" if result["ok"] else "warning")
        return result

    # ------------------------------------------------------------- jobs
    @app.get("/api/jobs")
    def jobs(status: Optional[str] = None, source: Optional[str] = None,
             limit: int = Query(200, le=1000)):
        return engine.queue.list_jobs(status, source, limit)

    # ------------------------------------------------------------- data
    @app.get("/api/articles")
    def articles(q: Optional[str] = None, limit: int = Query(100, le=500)):
        sql = ("SELECT id, source_url, title, published_at, content_hash, media_urls, "
               "word_count, fetched_at, updated_at FROM articles")
        params: list = []
        if q:
            sql += " WHERE title LIKE ? OR body LIKE ? OR source_url LIKE ?"
            params += [f"%{q}%"] * 3
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        rows = db.query_all(sql, tuple(params))
        out = []
        for r in rows:
            d = dict(r)
            d["media_urls"] = json.loads(d["media_urls"] or "[]")
            out.append(d)
        return out

    @app.get("/api/articles/{aid}")
    def article_detail(aid: int):
        r = db.query_one("SELECT * FROM articles WHERE id=?", (aid,))
        if not r:
            raise HTTPException(404, "article not found")
        d = dict(r)
        d["media_urls"] = json.loads(d["media_urls"] or "[]")
        return d

    @app.get("/api/bronze/{raw_id}")
    def bronze_raw(raw_id: int):
        """Raw payload viewer — HTML-ESCAPED server-side (XSS guard)."""
        r = db.query_one("SELECT * FROM raw_bronze WHERE id=?", (raw_id,))
        if not r:
            raise HTTPException(404, "raw record not found")
        text = r["body"].decode("utf-8", "replace") if r["body"] else ""
        return {"id": raw_id, "url": r["url"], "http_status": r["http_status"],
                "content_type": r["content_type"], "fetched_at": r["fetched_at"],
                "size": len(r["body"] or b""),
                "escaped_html": html_mod.escape(text)}

    @app.get("/api/dlq")
    def dlq_list():
        return [dict(r) for r in db.query_all(
            "SELECT d.*, j.status AS job_status FROM dlq d LEFT JOIN jobs j ON j.id=d.job_id "
            "ORDER BY d.id DESC LIMIT 200")]

    # ------------------------------------------------------------- export
    def _export_rows():
        rows = db.query_all("SELECT source_url, title, body, published_at, content_hash, "
                            "media_urls, word_count, fetched_at FROM articles "
                            "ORDER BY updated_at DESC")
        out = []
        for r in rows:
            d = dict(r)
            d["media_urls"] = json.loads(d["media_urls"] or "[]")
            out.append(d)
        return out

    @app.get("/api/export.csv")
    def export_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["source_url", "title", "body", "published_at", "content_hash",
                    "media_urls", "word_count"])
        for d in _export_rows():
            w.writerow([d["source_url"], d["title"], mask_pdp(d["body"]), d["published_at"],
                        d["content_hash"], " | ".join(d["media_urls"]), d["word_count"]])
        return Response(buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="quant_news.csv"'})

    @app.get("/api/export.json")
    def export_json():
        data = _export_rows()
        for d in data:
            d["body"] = mask_pdp(d["body"])
        return Response(json.dumps(data, ensure_ascii=False, indent=2),
                        media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="quant_news.json"'})

    return app