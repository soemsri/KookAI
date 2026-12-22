"""CrawlerEngine — the worker pool, isolated from the API request path.

Runs in background threads inside the server process (or standalone via
`run.py --workers-only`). The API never blocks on crawling: control endpoints
only flip state + enqueue; workers consume.

Run lifecycle:
  idle → running → (paused ⇄ running) → draining → stopped/finished
Settings are snapshotted at run start; mid-run edits apply to NEW runs only.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Optional
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from .cleanse import cleanse_extracted, extract, quality_gate
from .config import CrawlerSettings, SettingsStore
from .db import Database, FencedError
from .fetch import LadderFetcher
from .queue import JobQueue
from .ratelimit import DomainRateLimiter

ASSET_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".css", ".js",
             ".zip", ".pdf", ".mp4", ".mp3", ".woff", ".woff2")


class Engine:
    def __init__(self, db: Database, settings_store: SettingsStore):
        self.db = db
        self.store = settings_store
        self.queue = JobQueue(db)
        self.limiter = DomainRateLimiter()
        self.state = "idle"  # idle|running|paused|draining|stopped|finished
        self.run_id: Optional[str] = None
        self.config: dict = {}
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.RLock()
        self._fetcher: Optional[LadderFetcher] = None
        self._coordinator: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    def log(self, kind: str, msg: str, level: str = "info"):
        self.db.log_event(kind, msg, level, self.run_id)

    # ------------------------------------------------------------------
    # control plane
    # ------------------------------------------------------------------
    def start(self, repair_only: bool = False) -> dict:
        with self._lock:
            if self.state in ("running", "paused", "draining"):
                return {"ok": False, "error": f"engine already {self.state}"}
            settings = self.store.get()
            self.config = self.store.snapshot_for_run()  # frozen for this run
            self.run_id = uuid.uuid4().hex[:12]
            self.state = "running"
            self._pause.clear()
            self._stop.clear()
            self.db.execute(
                "INSERT OR REPLACE INTO runs(id, state, config_json, started_at) VALUES(?,?,?,?)",
                (self.run_id, "running", json.dumps(self.config), time.time()),
            )
            self.db.commit()
            self._fetcher = LadderFetcher(
                CrawlerSettings.model_validate(self.config), self.db, self.limiter, self.log)
            n_workers = max(1, min(8, int(self.config.get("workers", 2))))
            self._threads = [
                threading.Thread(target=self._worker, args=(f"w{i}",), daemon=True,
                                 name=f"qn-worker-{i}")
                for i in range(n_workers)
            ]
            self._coordinator = threading.Thread(target=self._coordinator_loop,
                                                 args=(repair_only,), daemon=True,
                                                 name="qn-coordinator")
            for t in self._threads + [self._coordinator]:
                t.start()
            self.log("engine", f"run {self.run_id} started ({n_workers} workers, "
                               f"noise={self.config.get('noise_profile')}, "
                               f"mode={self.config.get('mode')}, "
                               f"{'repair-only' if repair_only else 'seed sources'})")
            return {"ok": True, "run_id": self.run_id, "workers": n_workers}

    def pause(self) -> dict:
        with self._lock:
            if self.state != "running":
                return {"ok": False, "error": f"cannot pause from {self.state}"}
            self.state = "paused"
            self._pause.set()
            self._set_run_state("paused")
            self.log("engine", "paused — no new work claimed; in-flight pages finish")
            return {"ok": True}

    def resume(self) -> dict:
        with self._lock:
            if self.state != "paused":
                return {"ok": False, "error": f"cannot resume from {self.state}"}
            self.state = "running"
            self._pause.clear()
            self._set_run_state("running")
            self.log("engine", "resumed")
            return {"ok": True}

    def stop_and_drain(self) -> dict:
        with self._lock:
            if self.state in ("idle", "stopped", "finished"):
                self.state = "stopped"
                return {"ok": True, "cancelled": 0}
            # GLOBAL: drain must cancel ALL queued work — run-scoped cancel
            # would silently leave repair-requeued / older-run jobs running.
            cancelled = self.queue.cancel_pending()
            self.state = "draining"
            self._pause.clear()  # let in-flight finish, then workers exit
            self._set_run_state("draining")
            self.log("engine", f"stop & drain — cancelled {cancelled} queued job(s), "
                               "waiting for in-flight pages")

        for t in self._threads:
            t.join(timeout=180)
        if self._coordinator:
            self._coordinator.join(timeout=30)
        with self._lock:
            self.state = "stopped"
            self._set_run_state("stopped", ended=True)
            self.log("engine", f"run {self.run_id} drained & stopped")
        return {"ok": True, "cancelled": cancelled}

    def repair_failed(self) -> dict:
        # GLOBAL: the Repair button means "re-queue every failed job except
        # blocked/404" — not just the current run's.
        n = self.queue.repair_failed()
        self.log("engine", f"repair failed: re-queued {n} job(s) "
                           "(blocked & 404 excluded)")
        if self.state in ("idle", "stopped", "finished") and n > 0:
            started = self.start(repair_only=True)
            return {"ok": True, "requeued": n, "auto_started": started}
        return {"ok": True, "requeued": n, "auto_started": False}

    def _set_run_state(self, state: str, ended: bool = False):
        if self.run_id:
            self.db.execute(
                "UPDATE runs SET state=?, ended_at=? WHERE id=?",
                (state, time.time() if ended else None, self.run_id))
            self.db.commit()

    # ------------------------------------------------------------------
    # coordinator: seeds sources, manages continuous rescan, ends run
    # ------------------------------------------------------------------
    def _coordinator_loop(self, repair_only: bool):
        try:
            if not repair_only:
                self._seed_sources()
            while not self._stop.is_set():
                if self.state in ("stopped", "finished"):
                    return
                if self.state == "paused":
                    time.sleep(0.5)
                    continue
                # completion check uses GLOBAL counts: repair re-queues keep
                # their original run_id, so run-scoped counting would end a
                # repair run before touching the work it was started for.
                counts = self.queue.counts()
                active = counts.get("running", 0)
                pending = counts.get("pending", 0)
                if active == 0 and pending == 0:
                    if self.config.get("mode") == "continuous" and self.state == "running":
                        wait_s = int(self.config.get("rescan_minutes", 60)) * 60
                        self.log("engine", f"queue empty — continuous mode, next rescan "
                                           f"in {wait_s // 60} min")
                        slept = 0.0
                        while slept < wait_s and not self._stop.is_set():
                            if self.state == "paused":
                                time.sleep(1)
                                continue
                            time.sleep(1)
                            slept += 1
                        if self._stop.is_set() or self.state in ("stopped", "draining"):
                            return
                        # new run_id → fresh idempotency keys → full rescan
                        self.run_id = uuid.uuid4().hex[:12]
                        self.db.execute(
                            "INSERT OR REPLACE INTO runs(id, state, config_json, started_at) "
                            "VALUES(?,?,?,?)",
                            (self.run_id, "running", json.dumps(self.config), time.time()))
                        self.db.commit()
                        self._seed_sources()
                        continue
                    self.state = "finished"
                    self._set_run_state("finished", ended=True)
                    self.log("engine", f"run {self.run_id} finished")
                    return
                time.sleep(0.5)
        except Exception as e:  # pragma: no cover
            self.log("engine", f"coordinator error: {e}", "error")

    def _seed_sources(self):
        rows = self.db.query_all("SELECT url FROM sources WHERE enabled=1")
        n = 0
        for r in rows:
            if self.queue.seed(self.run_id, r["url"], r["url"],
                               int(self.config.get("max_retries", 2))):
                n += 1
        self.log("engine", f"seeded {n} source job(s) for run {self.run_id}")

    # ------------------------------------------------------------------
    # worker loop
    # ------------------------------------------------------------------
    def _worker(self, worker_id: str):
        while not self._stop.is_set() and self.state in ("running", "paused", "draining"):
            if self.state == "paused" or self._pause.is_set():
                self._heartbeat(worker_id, "paused", None)
                time.sleep(0.5)
                continue
            if self.state == "draining":
                return  # in-flight page already finished; exit
            job = self.queue.claim(worker_id)
            if job is None:
                self._heartbeat(worker_id, "idle", None)
                time.sleep(0.4)
                continue
            try:
                self._process(job, worker_id)
            except FencedError as e:
                self.log("worker", f"worker {worker_id} fenced (stale): {e}", "warning")
            except Exception as e:  # pragma: no cover
                self.log("worker", f"worker {worker_id} crashed on job {job['id']}: {e}", "error")
                try:
                    self.queue.fail(job["id"], job["lease_token"], job["fence_token"],
                                    f"internal: {e}", retryable=True)
                except FencedError:
                    pass

    def _heartbeat(self, worker_id: str, state: str, url: Optional[str]):
        self.db.execute(
            "INSERT INTO heartbeats(worker_id, ts, state, current_url) VALUES(?,?,?,?) "
            "ON CONFLICT(worker_id) DO UPDATE SET ts=excluded.ts, state=excluded.state, "
            "current_url=excluded.current_url",
            (worker_id, time.time(), state, url))
        self.db.commit()

    # ------------------------------------------------------------------
    def _process(self, job: dict, worker_id: str):
        cfg = self.config
        url = job["url"]
        self._heartbeat(worker_id, "fetching", url)
        res = self._fetcher.fetch(url)
        # operator pacing — counted AFTER the request completes (spec:
        # "นับหลังคำขอจบ"), not before the next one starts.
        pacing_s = self.limiter.operator_pacing(int(cfg.get("delay_ms", 800)),
                                                int(cfg.get("jitter_ms", 300)))
        if pacing_s > 0:
            time.sleep(pacing_s)
        self._heartbeat(worker_id, "processing", url)

        # ---- honest error handling -------------------------------------
        if not res.ok and res.error_kind == "blocked":
            self.queue.fail(job["id"], job["lease_token"], job["fence_token"],
                            res.error, res.status or None, retryable=False,
                            hard_block=True)
            self.log("fetch", f"BLOCKED {url} — {res.error}", "warning")
            return
        if not res.ok and res.error_kind == "retryable":
            delay = self.limiter.pause_domain(url, res.retry_after)
            self.queue.fail(job["id"], job["lease_token"], job["fence_token"],
                            res.error, res.status or None, retryable=True, backoff_s=delay)
            self.log("fetch", f"retryable {url} — {res.error}; domain paused {delay:.0f}s",
                     "warning")
            return
        if not res.ok:
            self.queue.fail(job["id"], job["lease_token"], job["fence_token"],
                            res.error, res.status or None, retryable=False)
            self.log("fetch", f"fatal {url} — {res.error}", "error")
            return

        # ---- 404 → permanent fail (excluded from repair) ---------------
        if res.status == 404:
            self.queue.fail(job["id"], job["lease_token"], job["fence_token"],
                            "HTTP 404", 404, retryable=False)
            self.log("fetch", f"404 {url}", "warning")
            return

        # ---- Bronze: store raw payload BEFORE cleansing (replayable) ----
        cur = self.db.execute(
            "INSERT INTO raw_bronze(job_id, url, http_status, content_type, body, fetched_at) "
            "VALUES(?,?,?,?,?,?)",
            (job["id"], url, res.status, res.content_type, res.body, time.time()))
        self.db.commit()
        raw_id = cur.lastrowid

        # ---- tier-1 feeds: XML/RSS/Sitemap → seed item jobs -------------
        ct = (res.content_type or "").lower()
        if "xml" in ct or "rss" in ct or res.body[:64].lstrip().startswith(b"<?xml") \
                or b"<rss" in res.body[:512] or b"<urlset" in res.body[:512]:
            self._process_feed(job, res, raw_id)
            return

        # ---- Silver/Gold: extract + quality gate ------------------------
        try:
            html = res.body.decode("utf-8")
        except UnicodeDecodeError:
            html = res.body.decode("utf-8", "replace")
        ex = extract(html, res.final_url or url)
        cleaned = cleanse_extracted(ex, res.final_url or url)
        q = quality_gate(cleaned["title"], cleaned["body"], res.status)
        if not q.ok:
            self.queue.mark_dlq(job["id"], job["lease_token"], job["fence_token"],
                                f"quality_gate: {q.reason}", "", raw_id)
            self.log("cleanse", f"DLQ {url} — {q.reason}", "warning")
            return

        # ---- Gold: UPSERT; dedupe by content hash; never overwrite on fail
        dup = self.db.query_one(
            "SELECT id, source_url FROM articles WHERE content_hash=?",
            (cleaned["content_hash"],))
        if dup and dup["source_url"] != url:
            self.queue.complete(job["id"], job["lease_token"], job["fence_token"])
            self.log("cleanse", f"dedup skip {url} (same content as {dup['source_url']})")
            return
        now = time.time()
        self.db.execute(
            "INSERT INTO articles(source_url, title, body, published_at, content_hash, "
            "media_urls, word_count, fetched_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source_url) DO UPDATE SET title=excluded.title, body=excluded.body, "
            "published_at=COALESCE(excluded.published_at, articles.published_at), "
            "content_hash=excluded.content_hash, media_urls=excluded.media_urls, "
            "word_count=excluded.word_count, fetched_at=excluded.fetched_at, "
            "updated_at=excluded.updated_at",
            (url, cleaned["title"], cleaned["body"], cleaned["published_at"],
             cleaned["content_hash"], json.dumps(cleaned["media_urls"], ensure_ascii=False),
             cleaned["word_count"], now, now))
        self.db.commit()
        self.queue.complete(job["id"], job["lease_token"], job["fence_token"])
        self.log("cleanse", f"success {url} → gold ({cleaned['word_count']} words, via {res.via})")

        # ---- discovery: seed same-host links from HTML pages ------------
        if "html" in (res.content_type or "").lower():
            self._discover(url, html)

    def _process_feed(self, job: dict, res, raw_id: int):
        """RSS/Atom/Sitemap tier: XXE-guard, then seed each item as a job."""
        from .security import XXEBlocked, assert_no_xxe
        try:
            assert_no_xxe(res.body)
        except XXEBlocked as e:
            self.queue.mark_dlq(job["id"], job["lease_token"], job["fence_token"],
                                f"xxe_guard: {e}", "", raw_id)
            self.log("cleanse", f"DLQ {job['url']} — XXE guard rejected feed", "warning")
            return
        try:
            soup = BeautifulSoup(res.body.decode("utf-8", "replace"), "xml")
            items = soup.find_all("item") or soup.find_all("url")
            n = 0
            for it in items:
                link = it.find("link")
                if not link or not link.get_text(strip=True):
                    continue
                target = link.get_text(strip=True).replace("MOCKHOST",
                                                           urlsplit(job["url"]).netloc)
                if self.queue.seed(self.run_id, job["url"], target,
                                   int(self.config.get("max_retries", 2))):
                    n += 1
            self.queue.complete(job["id"], job["lease_token"], job["fence_token"])
            self.log("cleanse", f"feed {job['url']} → seeded {n} item job(s)")
        except Exception as e:
            self.queue.mark_dlq(job["id"], job["lease_token"], job["fence_token"],
                                f"feed_parse: {e}", "", raw_id)
            self.log("cleanse", f"DLQ {job['url']} — feed parse failed: {e}", "warning")

    def _discover(self, base_url: str, html: str):
        """Seed same-host article links found on a fetched page (bounded)."""
        try:
            soup = BeautifulSoup(html, "lxml")
        except Exception:
            return
        base_net = urlsplit(base_url).netloc
        seeded = 0
        for a in soup.find_all("a", href=True):
            if seeded >= 40:
                break
            href = a["href"].split("#")[0]
            if not href or href.lower().endswith(ASSET_EXT):
                continue
            absolute = urljoin(base_url, href)
            parts = urlsplit(absolute)
            if parts.scheme not in ("http", "https") or parts.netloc != base_net:
                continue
            if self.queue.seed(self.run_id, base_url, absolute,
                               int(self.config.get("max_retries", 2))):
                seeded += 1
        if seeded:
            self.log("engine", f"discovered {seeded} link(s) from {base_url}")

    # ------------------------------------------------------------------
    def status(self) -> dict:
        counts = self.queue.counts(self.run_id)
        hb = self.db.query_all("SELECT * FROM heartbeats")
        now = time.time()
        workers_online = [dict(h) for h in hb if now - h["ts"] < 8]
        return {
            "state": self.state,
            "run_id": self.run_id,
            "counts": counts,
            "fetching": counts.get("running", 0),
            "queued": counts.get("pending", 0),
            "success": counts.get("success", 0),
            "failed": counts.get("failed", 0) + counts.get("dlq", 0),
            "blocked": counts.get("blocked", 0),
            "success_rate": counts.get("success_rate"),
            "workers_online": len(workers_online),
            "workers": workers_online,
            "waiting_for_worker": self.state in ("running", "paused") and len(workers_online) == 0,
        }