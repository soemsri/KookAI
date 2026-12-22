# QUANT NEWS — Web Crawler & Data Pipeline

Python 3.12 crawler + ELT pipeline + control dashboard, targeting
`https://thaiquants.com/` by default. Fields: `title`, `body`. Exports: CSV / JSON / REST API.

## Run

```powershell
cd quant_news
pip install -r requirements.txt

python run.py                  # API + engine + dashboard → http://127.0.0.1:8910/
python run.py --sandbox        # + built-in mock target server on :8901 (loopback allowed)
python run.py --port 9000 --db data/other.db
python run.py --workers-only   # headless worker host (no API)

python -m app.mockserver --port 8901   # mock target alone (no crawler)
python -m pytest                      # full test suite (59 tests)
```

Sandbox mode seeds `http://127.0.0.1:8901/`, `/empty`, `/ratelimited` as sources.
Note: it does **not** disable the default `https://thaiquants.com/` source — delete it
in the UI (or `DELETE /api/sources/1`) if you want the sandbox run to stay on the mock.

## Console

Single-file dashboard at `/` (Thai UI, dark): metric cards, progress, worker heartbeats
("รอ Worker" indicator), job queue with filters, event log, data viewer + DLQ + raw
Bronze viewer (server-side HTML-escaped), Export CSV/JSON.

- **▶ Play/Resume** — starts a run; resumes if paused (`POST /api/control/play`).
- **Ⅱ Pause** — no new claims; in-flight page finishes.
- **■ Stop & Drain** — confirm dialog; cancels *all* queued jobs (global, not
  run-scoped), lets in-flight pages finish, then workers exit.
- **🔧 Repair Failed** — re-queues `failed` jobs **except** `blocked` and HTTP 404;
  auto-starts a repair-only run when idle.
- Workers 1–8, Noise Profile quiet/balanced/aggressive (per-domain min interval
  3.0s / 1.2s / 0.3s).

Settings (sources CRUD, delay/jitter/timeout/retries, robots policy, once-vs-continuous
+ rescan minutes, proxy panel with test button, credentials masked `***:***`) are
**snapshotted into `runs.config_json` at run start** — mid-run edits apply to NEW runs only.

## Pipeline & safety (what is implemented)

- **FinOps ladder**: tier 1 API/RSS/Sitemap → tier 2 httpx + JSON-LD/OpenGraph/DOM →
  tier 3 curl_cffi *(optional import; not installed here)* → tier 4 Playwright *(only for
  proven SPA shells, with BrowserSubrequestGuard aborting image/font/media/websocket;
  optional import; not installed here)*.
- SSRF guard per redirect hop (≤5 hops, CIDR blocklist, loopback blocked unless
  `sandbox_allow_loopback`); `socks5://` → `socks5h://` (remote DNS). **Plain httpx cannot
  speak SOCKS without the `httpx-socks` package** — when a SOCKS proxy is configured but
  the package is missing, the proxy manager logs a warning once and falls back to direct
  (honest degradation, not silent).
- 10 MB response cap, gzip-bomb ratio check (50:1), XXE guard on feeds, robots.txt
  RFC 9309 (enforce/audit), 401/403/CAPTCHA → immediate `blocked`, no bypass.
- Retry-After honored on 429/503 with exponential domain backoff; operator pacing
  (`delay_ms + jitter`) is counted **after** each request completes.
- ELT: raw payload stored in **Bronze** (`raw_bronze`) *before* cleansing (replayable);
  extract → cleanse → quality gate (≥120 chars, no placeholders, HTTP 200) → **Gold**
  UPSERT with SHA-256 content-hash dedupe. Failures land in the DLQ with a reason.
- Thai date handling: พ.ศ. → ค.ศ. → ISO-8601 UTC (GMT/UTC markers respected, else Asia/Bangkok).
- PDPA masking: phone `081-***-678`, email `***@domain`, national ID `X-****-*****-XX-X`.
  Signed media URLs keep their query params. Exports mask PII too.
- Durable queue: `idempotency_key UNIQUE`, lease + monotonic `fence_token`; stale-worker
  commits are rejected with **HTTP 409** (FencedError). Expired leases are reclaimed with
  fence+1.

## Test suite

`python -m pytest` — 59 tests, all passing (last run: exit 0, 0 failures/errors).
Coverage: SSRF (13 IPs + redirect hops + loopback hatch), gzip bomb, XXE, robots
enforce/audit, Play/Pause/Stop&Drain/Repair against the live mock server, fencing token
409, idempotency, 429-retry vs 403-blocked semantics, Thai date conversion, quality
gate, PDPA masks, signed-URL preservation, settings snapshot isolation, DLQ paths,
feed tier, E2E through the real HTTP entry point, exports.

## Honest status

**Confirmed by execution** (this session): full pytest suite green (59/59, junitxml);
live `python run.py --sandbox` smoke — dashboard served (HTTP 200), play → 20+ articles
in Gold with correct `2024-08-10T02:00:00Z` conversion and discovery cascade, pause →
resume-via-play, repair, DLQ quality-gate entry, CSV/JSON exports, stop & drain.

**Not exercised / degrades gracefully**:
- curl_cffi and Playwright tiers are code paths behind optional imports; neither package
  is installed in this environment, so tiers 3–4 were never executed at runtime.
- The real `https://thaiquants.com/` was deliberately **not** crawled (no authorization
  to load it here; smoke tests used the mock only). Its robots.txt, actual DOM shape, and
  anti-bot behavior are unverified — extraction was built against JSON-LD/OpenGraph/DOM
  conventions and the mock.
- `auto_public` proxy list fetching depends on an external GitHub raw URL; untested
  against the live network (falls back to direct on any failure by design).
- Windows console: `run.py` prints were fixed to ASCII after a cp1252 `UnicodeEncodeError`
  crash was reproduced via the real entry point.