"""QUANT NEWS entry point.

Usage:
  python run.py                     # API + engine + dashboard on :8910
  python run.py --sandbox           # + built-in mock target server on :8901
  python run.py --workers-only      # headless worker host (no API)
  python run.py --port 9000 --db data/other.db
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

DEFAULT_SOURCES = [
    "https://thaiquants.com/",
]


def build(db_path: str):
    from app.config import SettingsStore
    from app.db import Database
    from app.engine import Engine

    db = Database(db_path)
    store = SettingsStore(db)
    # seed default sources once
    if not db.query_one("SELECT 1 FROM sources LIMIT 1"):
        for u in DEFAULT_SOURCES:
            db.execute("INSERT OR IGNORE INTO sources(url, enabled, note) VALUES(?,1,'default')", (u,))
        db.commit()
    engine = Engine(db, store)
    return db, store, engine


def main():
    ap = argparse.ArgumentParser(description="QUANT NEWS crawler")
    ap.add_argument("--port", type=int, default=8910)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--db", default=str(BASE / "data" / "quant_news.db"))
    ap.add_argument("--sandbox", action="store_true",
                    help="start built-in mock target server (:8901) + allow loopback targets")
    ap.add_argument("--workers-only", action="store_true", help="no API; engine only")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    db, store, engine = build(args.db)

    if args.sandbox:
        from app.mockserver import MockServer
        mock = MockServer(port=8901)
        mock.start()
        # sandbox mode: allow loopback + register mock sources
        s = store.get()
        s.sandbox_allow_loopback = True
        store.save(s)
        for u in (f"{mock.base}/", f"{mock.base}/empty", f"{mock.base}/ratelimited"):
            db.execute("INSERT OR IGNORE INTO sources(url, enabled, note) VALUES(?,1,'sandbox')", (u,))
        db.commit()
        print(f"[sandbox] mock target server -> {mock.base}/")

    if args.workers_only:
        print(f"[workers-only] engine running; Ctrl-C to stop")
        engine.start()
        try:
            while True:
                time.sleep(2)
        except KeyboardInterrupt:
            engine.stop_and_drain()
        return

    import uvicorn
    from app.api import create_app
    app = create_app(db, engine, store)
    print(f"QUANT NEWS console -> http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
