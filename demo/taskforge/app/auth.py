"""FastAPI auth dependencies: bearer-token -> current user."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .models import User
from .security import decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> User:
    settings = request.app.state.settings
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = decode_access_token(credentials.credentials, settings)
    if claims is None or "sub" not in claims:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    session_factory = request.app.state.session_factory
    db: Session = session_factory()
    try:
        user = db.get(User, int(claims["sub"]))
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User no longer exists")
        return user
    finally:
        db.close()


def get_current_user_from_token(db: Session, token: str | None, settings) -> User | None:
    """Non-raising lookup used by the WebSocket endpoint."""
    if not token:
        return None
    claims = decode_access_token(token, settings)
    if claims is None or "sub" not in claims:
        return None
    return db.get(User, int(claims["sub"]))