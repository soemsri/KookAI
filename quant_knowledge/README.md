# QUANT Knowledge — Web/Social Media Crawler & Data Ingestion Platform

Production-grade crawler + ingestion platform สำหรับเก็บข้อมูลเว็บ/โซเชียล (RSS/Sitemap, YouTube, X, Facebook)
เข้าสคีมาเดียว: `title, body, published_at, price, currency, media_urls, source_url, category`
ออกแบบมาเพื่อสเกล 10–50 sources บน SQLite (WAL) + FastAPI — lean mode ของ blueprint ที่เป้า enterprise คือ Postgres/Kafka/Keycloak

> **Compliance-first:** ไม่ดาวน์โหลดไฟล์ image/media/font (เก็บเฉพาะ URL), ไม่ bypass CAPTCHA/paywall/anti-bot,
> เคารพ robots.txt (RFC 9309), ปกป้อง PII (PDPA/GDPR), SSRF defense ทุก hop, response cap 10MB + gzip-bomb guard 50:1

---

## 1. Architecture Blueprint (4 ชั้น)

```
┌─────────────────────────────────────────────────────────────────────┐
│  TIER 1 — SOURCES          quant/core/storage/sources.py           │
│  source registry, schedule, cursor, ETag/Last-Modified, status     │
├─────────────────────────────────────────────────────────────────────┤
│  TIER 2 — EGRESS/PROXY     quant/egress/                           │
│  proxy pool (socks5h always, secret masking, public-IP filter,     │
│  TLS health probe /cdn-cgi/trace, 120s quarantine) + TOR policy    │
│  (OSINT/.onion only)                                               │
├─────────────────────────────────────────────────────────────────────┤
│  TIER 3 — CRAWLER EXECUTION                                        │
│  quant/connectors/   adapters (RSS/Sitemap, HTML, X/FB/YouTube)    │
│  quant/core/queue/   durable queue: lease+fence state machine      │
│  quant/workers/      scheduler + http/browser workers              │
│  quant/core/ratelimit.py  per-domain limiter (quiet/balanced/      │
│                     aggressive) + jitter                           │
├─────────────────────────────────────────────────────────────────────┤
│  TIER 4 — ELT              Bronze → Silver → Gold                  │
│  bronze = raw evidence (replay ได้ ไม่ต้องไปดึง site ซ้ำ)          │
│  pipeline/ = normalize + extract + quality gate (Silver)           │
│  gold = content + aliases + change_log + transactional outbox      │
└─────────────────────────────────────────────────────────────────────┘
```

**FinOps ladder (ลำดับชั้นต้นทุน):** API/RSS → httpx + JSON-LD/DOM → curl_cffi (optional) → Playwright (optional, พร้อม `BrowserSubrequestGuard` บล็อก image/media/font/websocket, zero binary persistence)

## 2. Data Schema

### Content (Gold) — สคีมาหลัก
| field | ชนิด | note |
|---|---|---|
| `id` | str | `cnt_*` auto-generated |
| `title`, `body` | str | body ผ่าน clean_text + PII masking |
| `published_at` / `published_iso` | str | ISO-8601 UTC; พ.ศ. >2400 แปลง −543; date-only → `date_only_no_time_evidence` warning, ไม่เดา 00:00:00 |
| `price`, `currency`, `area_sq_meters` | float/str | ฿/บาท→THB, $→USD, €→EUR, ¥→JPY, £→GBP; ไร่=1600, งาน=400, ตร.ว.=4 ตร.ม. |
| `media_urls` | JSON list | URL เท่านั้น (signed params ถูกรักษาสภาพเสมอ) |
| `source_url`, `final_url`, `category` | str | canonical identity: strip เฉพาะ tracking params (`utm_*`, `fbclid`, `gclid`, `dclid`, `msclkid`) |
| `content_hash`, `quality_status`, `extraction_method`, `page_type`, `warnings` | — | fingerprint = sha256(title+body) |

### Tables (SQLite, WAL, SCHEMA_VERSION=2)
`sources`, `jobs` (lease/fence), `bronze`, `content`, `content_aliases`, `change_log`, `outbox`, `quarantine`, `metric_events`, `idempotency_keys`, `schema_meta`

### Idempotency keys
- **Job:** `sha256(canonical_url + queue_name + date_bucket)` — URL เดิมใน day-bucket เดิมของ queue เดิม = job เดียว
- **Content:** `sha256(canonical_url + content_hash)` — re-ingest เดิม = no-op; alias ขัดแย้ง = `AliasConflictError` (never merge)

### Queue state machine
`queued → running → succeeded | deferred | failed | blocked | cancelled`
lease 30s + heartbeat + `fence_token` monotonic — stale worker → `FencingTokenError` → HTTP 409; `recover_expired` ไม่ reset fence (zombie ถูก fence ถาวร)

### Error classification
| สถานการณ์ | ผล |
|---|---|
| 429/5xx | `deferred` + exponential backoff + honoring `Retry-After` |
| 401/403/CAPTCHA interstitial | `blocked` — ไม่ retry, ไม่ bypass |
| 404 / 410 | `failed` (`not_found` / `gone`) |
| HTTP 200 แต่ body ว่าง/placeholder | quality gate → quarantine + `rule_version` (job ยัง `succeeded`) |

## 3. Module Tree

```
quant_knowledge/
├── pyproject.toml            # deps + ruff/pytest config (pinned images ใน Dockerfile)
├── .env.example              # ตัวแปรทั้งหมด + ค่า default
├── Dockerfile                # python:3.12.4-slim-bookworm, non-root uid 10001, port 8077
├── docker-compose.yml        # api / scheduler / http-worker x2 / browser-worker x1
├── quant/
│   ├── config.py             # frozen Settings จาก env + NOISE_PROFILES
│   ├── observability.py      # structured logging + KPIs (success rate, schema pass, queue age, DLQ)
│   ├── core/
│   │   ├── contracts.py      # Pydantic v2: Source/Job/Content/MediaRef/NormalizedDate/...
│   │   ├── ids.py            # canonical_url, content/job idempotency keys, new_id
│   │   ├── exceptions.py     # FencingTokenError(409)/SSRFViolation/DecompressionBomb/...
│   │   ├── errors.py         # classify_http / classify_exception / backoff
│   │   ├── ratelimit.py      # DomainRateLimiter + jitter
│   │   ├── security/         # ssrf, response_guard (multi-member gzip), xml_guard (XXE),
│   │   │                     # robots (RFC 9309), masking (PII/secret)
│   │   ├── storage/          # db (WAL+schema), bronze, gold (upsert+outbox), sources
│   │   └── queue/durable.py  # claim/heartbeat/complete/recover_expired/repair/cancel
│   ├── connectors/           # base, http_client (manual redirect walk), rss, html,
│   │                         # social (X/FB/YouTube stubs), browser_guard
│   ├── egress/               # proxy_pool, tor
│   ├── pipeline/             # extract (JSON-LD→OG→DOM→table), normalize (Thai dates/price/land),
│   │                         # media, quality_gate
│   ├── workers/              # scheduler (play/pause/stop&drain/repair), http_worker, browser_worker
│   └── api/                  # app (FastAPI+OpenAPI), auth (X-API-Key + Idempotency-Key)
└── tests/                    # 10 mandatory groups + mock server (conftest.py)
```

## 4. Quick Start

```powershell
# 1) ติดตั้ง
cd quant_knowledge
pip install -e ".[dev]"

# 2) ตั้งค่า
copy .env.example .env    # แก้ QUANT_API_KEY, QUANT_DB_PATH

# 3) รัน API
uvicorn quant.api.app:app --host 127.0.0.1 --port 8077

# 4) รัน worker (terminal อื่น)
python -m quant.workers.http_worker
python -m quant.workers.scheduler   # discovery passes ตาม schedule
```

Docker (images pinned, ไม่ใช้ `latest`):
```bash
docker compose up --build
```

### REST API (auth: `X-API-Key` ทุก endpoint ยกเว้น `/health`)
| Method | Path | หน้าที่ |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/api/v1/ingest` | direct ingest (ต้องส่ง `Idempotency-Key`; replay → content เดิม) |
| GET/POST | `/api/v1/sources` | registry (cursor pagination) |
| PATCH | `/api/v1/sources/{id}/status` | activate/pause/disable |
| GET | `/api/v1/content` | gold query (cursor/limit/source_id/category) |
| GET | `/api/v1/content/export?format=json\|csv` | export |
| GET | `/api/v1/jobs` / `/api/v1/quarantine` / `/api/v1/outbox` | observability + DLQ |
| POST | `/api/v1/control/{play\|pause\|stop_and_drain\|repair_failed}` | runtime controls |
| GET | `/api/v1/metrics` | KPIs: success rate = S/(S+F+Blocked), schema pass, queue age, DLQ reasons |

Stale-worker writes → **HTTP 409** `{"code": "fencing_conflict"}`

## 5. Tests

```powershell
# จาก root ของ repo
python -m pytest quant_knowledge/tests -q     # 167 passed
python -m ruff check quant_knowledge          # All checks passed
```

10 mandatory test groups: SSRF security · decompression bomb & size cap · XXE defense · RFC 9309 robots ·
concurrency & fencing (lease recovery + stale 409) · idempotency (enqueue & save) · rate-limit vs blocked ·
extraction/normalization/quality gate · browser subrequest guard (`persisted_binary_bytes == 0`) ·
E2E smoke (Enqueue→Worker→Bronze→Gate→Gold→REST export) บน local mock server

Mock server ใช้ loopback ได้เฉพาะเมื่อ `QUANT_SANDBOX_ALLOW_LOOPBACK=1` (sandbox เท่านั้น; default ปิด + denied ใน production policy)

## 6. Assumptions & Limitations (อ่านก่อนใช้งานจริง)

1. **SQLite lean mode** — ใช้ guarded UPDATEs + WAL รักษา single-writer semantics; 10–50 sources พอ แต่เป้าหมาย enterprise คือ Postgres (`SKIP LOCKED`) ตาม blueprint
2. **mypy ยังไม่ได้รัน** — เครื่อง dev ไม่มี mypy ติดตั้ง; โค้ดมี type hints ครบแต่ยังไม่ผ่าน static check ตัวนี้
3. **Playwright/curl_cffi เป็น optional deps** — browser tier ทดสอบ structural + unit ผ่าน `BrowserSubrequestGuard` (ไม่ได้รัน browser จริงใน CI); E2E ใช้ httpx tier
4. **X/Facebook = honest stubs** — ยังไม่มี adapter จริง (ต้องการ API keys/quota); YouTube รองรับผ่าน channel RSS (`feeds/videos.xml`) เท่านั้น
5. **Quality-gate rejection ทำให้ job `succeeded`** — งาน "ประมวลผลเสร็จแต่ content ถูก quarantine" ไม่ใช่ failure (ดู DLQ ที่ `/api/v1/quarantine`)
6. **TOR policy ตึง** — อนุญาตเฉพาะ `.onion` หรือ explicit `osint=True`; high-volume ห้ามผ่าน TOR เสมอ
7. **Scheduler cursor** — ใช้ `updated_at` เป็น proxy ของ due-time (lean); enterprise ควรใช้ schedule table จริง
8. **CAPTCHA/anti-bot interstitial** → `blocked` ตามสเปก — conservative: บทความที่พูดถึง "captcha" ใน 4KB แรกอาจถูก block (trade-off ที่ตั้งใจ)
9. **ไม่มี git commit** — งานทั้งหมดอยู่ใน working tree ตามคำสั่งผู้ใช้