"""TaskForge application factory, logging setup, health/metrics endpoints."""
from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .auth import get_current_user, get_current_user_from_token
from .config import Settings
from .database import Base, make_engine, make_session_factory
from .models import User
from .rates import RateLimitMiddleware, TokenBucketLimiter
from .routers import auth as auth_router
from .routers import members as members_router
from .routers import metrics as metrics_router
from .routers import projects as projects_router
from .routers import tasks as tasks_router
from .ws import ConnectionManager, user_is_member

log = logging.getLogger("taskforge")

_file_handler: logging.FileHandler | None = None


def setup_logging(log_dir) -> None:
    """Structured-ish logging to stdout + <log_dir>/app.log.

    The stdout handler is added once; the file handler follows ``log_dir``
    (re-pointed when a different app instance asks for another directory,
    which keeps tests with isolated tmp dirs honest).
    """
    global _file_handler
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root.handlers):
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        root.addHandler(stream)
    if _file_handler is not None and Path(_file_handler.baseFilename) != (Path(log_dir) / "app.log"):
        root.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
    if _file_handler is None:
        _file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
        _file_handler.setFormatter(formatter)
        root.addHandler(_file_handler)
    logging.getLogger("taskforge").info("logging configured (dir=%s)", log_dir)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_dir)

    engine = make_engine(settings.database_url)
    session_factory = make_session_factory(engine)
    Base.metadata.create_all(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("TaskForge starting (db=%s)", settings.database_url)
        yield
        log.info("TaskForge shutting down")

    app = FastAPI(title="TaskForge", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.ws_manager = ConnectionManager()
    app.state.limiter = TokenBucketLimiter(settings.rate_limit_per_minute)
    # metrics counters
    app.state.requests_total = 0
    app.state.latency_sum_ms = 0.0
    app.state.started_at = time.time()

    # ---- middleware (rate limit innermost so exempt paths never 429) ----
    app.add_middleware(
        RateLimitMiddleware,
        limiter=app.state.limiter,
        exempt=settings.rate_limit_exempt_paths,
    )

    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        request.app.state.requests_total += 1
        request.app.state.latency_sum_ms += elapsed_ms
        return response

    # ---- routes ----
    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok", "time": time.time()}

    app.include_router(auth_router.router)
    app.include_router(projects_router.router)
    app.include_router(tasks_router.router)
    app.include_router(members_router.router)
    app.include_router(metrics_router.router)

    # ---- frontend (static single-page Kanban UI) ----
    # Explicit routes for the API/ops/WS paths are registered above, so a
    # narrowly-scoped /static mount can never shadow them. Mount is added
    # last for the same reason.
    static_dir = Path(__file__).resolve().parent / "static"

    @app.get("/", include_in_schema=False)
    def index():
        """Serve the frontend SPA (fixes the bare 404 at /)."""
        return FileResponse(static_dir / "index.html")

    # ---- WebSocket live sync ----
    @app.websocket("/ws/projects/{project_id}")
    async def project_ws(websocket: WebSocket, project_id: int, token: str = Query(...)):
        # Authorize with a short-lived session; close it before the long-lived
        # loop so an idle read transaction never blocks SQLite writers.
        db = session_factory()
        try:
            user = get_current_user_from_token(db, token, settings)
            authorized = user is not None and user_is_member(db, project_id, user.id)
            username = user.username if user else None
        finally:
            db.close()

        await websocket.accept()
        if not authorized:
            await websocket.close(code=1008)  # policy violation
            return
        app.state.ws_manager.connect(project_id, websocket)
        log.info("ws connected: user=%s project=%s", username, project_id)
        try:
            while True:
                # keep the connection alive; clients may send pings/text
                await websocket.receive_text()
        except Exception:
            pass
        finally:
            app.state.ws_manager.disconnect(project_id, websocket)
            log.info("ws disconnected: user=%s project=%s", username, project_id)

    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app


def __getattr__(name):  # PEP 562 lazy `app.main:app` for uvicorn
    if name == "app":
        app = create_app()
        globals()["app"] = app
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")