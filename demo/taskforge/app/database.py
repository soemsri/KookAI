"""SQLAlchemy engine / session setup (sync SQLite)."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def make_engine(database_url: str):
    """Create an engine; SQLite files need check_same_thread=False for TestClient."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def make_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db_session(session_factory):
    """FastAPI dependency yielding a scoped session."""

    def _dep() -> Session:
        db: Session = session_factory()
        try:
            yield db
        finally:
            db.close()

    return _dep