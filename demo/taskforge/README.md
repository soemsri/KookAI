# TaskForge — Real-time Collaborative Task Board API

A full-feature demo REST API proving a local model + DSH harness can build, test,
and operate a large long-running project.

**EN / ภาษาไทย** — this README is bilingual; each section gives English first,
then Thai. / README นี้มีสองภาษา โดยแต่ละหัวข้อเขียนภาษาอังกฤษก่อน ตามด้วยภาษาไทย

---

## Features / ความสามารถ

| # | Feature (EN) | ฟีเจอร์ (TH) |
|---|---|---|
| 1 | JWT auth: register/login, bcrypt password hashing, protected routes (401/403) | ลงทะเบียน/เข้าสู่ระบบด้วย JWT, เข้ารหัสรหัสผ่านด้วย bcrypt, เส้นทางที่ต้องมีโทเคน (401/403) |
| 2 | Multi-tenant projects — members-only access enforced at query level (404 for non-members, no existence leak) | โปรเจกต์แบบแยกผู้ใช้งาน — เข้าได้เฉพาะสมาชิก (คนนอกได้ 404 ไม่เปิดเผยการมีอยู่) |
| 3 | Task CRUD: title, description, status (todo/in_progress/done), priority (low/med/high), due date, tags (M2M), assignee (must be a member) | เพิ่ม/แก้/ลบงาน: ชื่อ คำอธิบาย สถานะ ความสำคัญ กำหนดเสร็จ แท็ก (many-to-many) ผู้รับผิดชอบ (ต้องเป็นสมาชิก) |
| 4 | Roles: owner / editor / viewer (viewer = read-only, 403 on writes) | บทบาท: เจ้าของ / บรรณาธิการ (แก้ไขได้) / ผู้ดู (อ่านอย่างเดียว) |
| 5 | Optimistic concurrency: `version` int, stale update → 409 Conflict | การควบคุมการเขียนทับ (optimistic concurrency): ทุกงานมี `version`, แก้ด้วยเวอร์ชันเก่าได้ 409 |
| 6 | Pagination + filtering + whitelisted sorting (`?page=&per_page=&status=&priority=&tag=&sort=`), bad sort → 422 | แบ่งหน้า + กรอง + เรียงลำดับตาม whitelist (sort ผิดกติกา → 422) |
| 7 | WebSocket live sync `/ws/projects/{id}?token=` — task.created/updated/deleted broadcast to authenticated members | ซิงก์สดผ่าน WebSocket — ส่งเหตุการณ์งานใหม่/แก้ไข/ลบ ให้สมาชิกที่ authenticated |
| 8 | Per-IP token-bucket rate limit (default 60 req/min) → 429 + `Retry-After` | จำกัดอัตราเรียกต่อ IP แบบ token bucket (ค่าเริ่มต้น 60 req/min) → 429 + `Retry-After` |
| 9 | `/health` + `/metrics` (request count, avg latency, uptime) | เส้นทางตรวจสอบสุขภาพและตัวชี้วัด |
| 10 | Structured logging to stdout + `logs/app.log` | บันทึก log เป็นระบบทั้งออก stdout และไฟล์ `logs/app.log` |

## Architecture / สถาปัตยกรรม

```
                         +----------------------------------------------+
  client (curl / UI) --> |             FastAPI app (app.main)           |
                         |                                              |
   HTTP  +----+--------> |  [RateLimitMiddleware]  per-IP token bucket  |
   WS    |  |            |        |                                     |
         |  |            |        v                                     |
         |  |            |  [MetricsMiddleware]  counts + latency       |
         |  |            |        |                                     |
         |  |            |        v                                     |
         |  |            |  +---------------- routers/ ----------------+|
         |  |            |  | auth | projects | tasks | members | ops  ||
         |  |            |  +---|----------|----------|----------|----+|
         |  |            |      v          v          v          v    ||
         |  |            |  security.py  deps.py   ws.py   (JWT, roles,
         |  |            |  (bcrypt/JWT) (tenant   (room     broadcast)
         |  |            |               gate)     manager) |
         |  |            +----------------|--------------------------------+
         |  |                             v
         |  |                    SQLAlchemy 2.x (sync)
         |  |                             v
         |  +---- WebSocket ---->   SQLite file (taskforge.db)
         /ws/projects/{id}          users / projects / project_members
                                    tasks / tags / task_tags
```

Request flow / ลำดับการเรียก: **client → rate limit → metrics → router →
dependency gate (JWT user + project membership + role) → SQLAlchemy → SQLite**,
and every task mutation is additionally broadcast to the project's WebSocket
room after commit. / ทุกครั้งที่แก้ไขงาน จะ broadcast เข้าห้อง WebSocket ของโปรเจกต์หลัง commit

## How to run / วิธีรัน

```bat
:: from repo root (Windows)
venv\Scripts\python.exe -m uvicorn app.main:app --port 8765 --app-dir demo\taskforge
:: or simply:
demo\taskforge\run_demo.bat
```

Then, in another shell / จาก shell อื่น:

```bash
curl http://127.0.0.1:8765/health
curl -X POST http://127.0.0.1:8765/api/auth/register -H "Content-Type: application/json" -d "{\"username\":\"alice\",\"password\":\"secret1\"}"
curl -X POST http://127.0.0.1:8765/api/auth/login    -H "Content-Type: application/json" -d "{\"username\":\"alice\",\"password\":\"secret1\"}"
# use the returned access_token as:  -H "Authorization: Bearer <token>"
```

Run the tests / รันเทสต์ (from repo root):

```bat
venv\Scripts\python.exe -m pytest demo\taskforge\tests -q
```

Config via env vars (all optional) / ตั้งค่าผ่าน env var:
`TASKFORGE_JWT_SECRET`, `TASKFORGE_DATABASE_URL`, `TASKFORGE_RATE_LIMIT_PER_MIN`, `TASKFORGE_LOG_DIR`.

## API table / ตาราง API

| Method | Path | Auth | Role | Description |
|---|---|---|---|---|
| POST | `/api/auth/register` | — | — | Create user (201; 409 duplicate username) |
| POST | `/api/auth/login` | — | — | Returns `{access_token, token_type}` |
| GET | `/api/auth/me` | Bearer | any | Current user |
| POST | `/api/projects` | Bearer | — | Create project (caller becomes owner) |
| GET | `/api/projects` | Bearer | — | List **my** projects only |
| GET | `/api/projects/{id}` | Bearer | member | Project detail (404 if not a member) |
| PATCH | `/api/projects/{id}` | Bearer | owner/editor | Rename / re-describe |
| DELETE | `/api/projects/{id}` | Bearer | owner | Delete project + cascades |
| GET | `/api/projects/{id}/tasks` | Bearer | member | List with `page, per_page, status, priority, tag, sort` |
| POST | `/api/projects/{id}/tasks` | Bearer | owner/editor | Create task (version starts at 1) |
| GET | `/api/projects/{id}/tasks/{tid}` | Bearer | member | Task detail |
| PATCH | `/api/projects/{id}/tasks/{tid}` | Bearer | owner/editor | Update — **requires `version`**, mismatch → 409 |
| DELETE | `/api/projects/{id}/tasks/{tid}` | Bearer | owner/editor | Delete task |
| GET | `/api/projects/{id}/members` | Bearer | member | List members |
| POST | `/api/projects/{id}/members` | Bearer | owner | Invite by username (role editor\|viewer) |
| PATCH | `/api/projects/{id}/members/{uid}` | Bearer | owner | Change role |
| DELETE | `/api/projects/{id}/members/{uid}` | Bearer | owner | Remove member (owner protected) |
| GET | `/health` | — | — | Liveness probe (rate-limit exempt) |
| GET | `/metrics` | — | — | Request count, avg latency, uptime (exempt) |
| WS | `/ws/projects/{id}?token=<jwt>` | query token | member | Live task events; rejected with close code 1008 |

Sort whitelist: `created_at, updated_at, due_date, priority, title, status`
(prefix `-` = descending). Anything else → 422. / ชื่อฟิลด์เรียงลำดับที่รับได้
อย่างอื่นได้ 422 always.

## Frontend / ส่วนติดต่อผู้ใช้แบบเว็บ

A zero-build single-page Kanban UI lives in `app/static/` (vanilla HTML/CSS/JS —
no npm, no frameworks, no CDN; works offline). FastAPI serves it directly:

```bat
:: from demo\taskforge (port 8765 is usually occupied by another app on this
:: machine — use 8766 or any free port)
venv\Scripts\python.exe -m uvicorn app.main:app --port 8766 --app-dir demo\taskforge
:: then open http://127.0.0.1:8766/
```

`GET /` returns the SPA (`index.html`); assets are mounted at `/static/`.
The mount is scoped to `/static` and registered last, so it can never shadow
`/api/*`, `/ws/*`, `/health`, `/metrics`, or `/docs`.

What the UI does (all against the real API contract, no guessing):

- **Auth** — register/login forms, JWT kept in `localStorage`, current user via
  `GET /api/auth/me`, logout. A 401 anywhere bounces you back to the login screen.
- **Projects** — list my projects, create new ones.
- **Kanban board** — todo / in_progress / done columns; cards show title,
  priority badge, due date (red when overdue), tags, assignee. HTML5
  drag-and-drop between columns sends `PATCH …/{task_id}` with the card's
  current `version`; on **409** you get a "task changed elsewhere — refreshed"
  toast and the board re-fetches.
- **Task modal** — create/edit title, description, status, priority, due date,
  comma-separated tags, assignee (from the members list); delete with confirm.
- **Members panel** — roles listed; the owner can invite by username and
  change/remove roles. Write controls are hidden for viewers and non-owners
  (based on `my_role`), and the owner/self rows are protected per the API rules.
- **Real-time** — WebSocket `/ws/projects/{id}?token=<jwt>` opens when a project
  is selected; `task.created/updated/deleted` events refresh the board live
  (debounced). A ● live indicator shows socket state; reconnect uses exponential
  backoff (max 5 tries); close code **1008** is treated as permanent (no retry).
- **Filters/pagination** — per_page (10/20/50/100), status, priority, tag
  (debounced), and a sort select matching the API whitelist
  (`created_at/updated_at/due_date/priority/title/status`, `-` prefix = desc).
- **Errors** — every API failure surfaces as a toast (401 → login, plus
  403/404/409/429); the rate limit is 60 req/min per IP, so the UI debounces
  inputs and never polls.

## Testing / การทดสอบ

53 tests across 9 files — every feature above has explicit coverage, including
tenant isolation (`test_projects.py`), each role's permissions
(`test_members.py`), stale-version 409s (`test_concurrency.py`), WebSocket
authorization + broadcast (`test_ws.py`), the rate limiter with a low-limit
override (`test_ratelimit.py`), and static frontend serving (`test_frontend.py`). Each test gets a **fresh SQLite file** via
`tmp_path`. / เทสต์ 49 ตัว ครอบคลุมทุกฟีเจอร์ โดยแต่ละเทสต์ใช้ฐานข้อมูล SQLite ใหม่แยกจากกัน

## Implementation notes & deviations / หมายเหตุการ implement

- **JWT library**: `PyJWT` (already spec-allowed; `python-jose` not installed).
- **Password hashing**: `bcrypt` used **directly** (v5.1). `passlib` was skipped
  because passlib 1.7.4 is incompatible with bcrypt ≥ 4.1 (it probes removed
  internals); direct `bcrypt.hashpw/checkpw` is the maintained path.
  / ใช้ bcrypt ตรง ๆ ไม่ผ่าน passlib เพราะเข้ากันไม่ได้กับ bcrypt รุ่นใหม่
- **SQLAlchemy is synchronous** (spec explicitly allows sync); SQLite file DB.
- **Non-member access returns 404, not 403**, deliberately, so project
  existence is not leaked to outsiders. / คนนอกได้ 404 ไม่ใช่ 403 เพื่อไม่เปิดเผยการมีอยู่
- WebSocket auth uses a query-param token (spec-accepted) and closes with code
  1008 on authorization failure; the DB session is closed before the long-lived
  loop so an idle read transaction can never block SQLite writers.
- Rate limiter is pure-ASGI (not `BaseHTTPMiddleware`) so WebSocket upgrades
  pass through untouched.
- Default DB file and logs stay inside `demo/taskforge/` regardless of CWD.

## Project layout / โครงสร้าง

```
demo/taskforge/
  app/
    __init__.py  main.py  config.py  database.py  deps.py
    models.py  schemas.py  auth.py  security.py  rates.py  ws.py
    routers/  (__init__.py, auth.py, projects.py, tasks.py, members.py, metrics.py)
    static/   (index.html, app.js, styles.css — the Kanban frontend)
  tests/
    conftest.py  test_auth.py  test_projects.py  test_tasks.py
    test_members.py  test_concurrency.py  test_ws.py  test_ratelimit.py
    test_ops.py  test_frontend.py
  logs/app.log        (created at runtime)
  taskforge.db        (created at runtime with default config)
  README.md  requirements.txt  run_demo.bat
```