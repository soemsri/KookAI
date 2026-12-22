"""WebSocket live sync: /ws/projects/{project_id}?token=<jwt>.

Authorization: valid JWT + user must be a member of the project.
Events broadcast after commits: task.created / task.updated / task.deleted.
"""
from __future__ import annotations

import logging

from fastapi import WebSocket
from sqlalchemy.orm import Session

from .models import ProjectMember

logger = logging.getLogger("taskforge.ws")


class ConnectionManager:
    def __init__(self) -> None:
        # project_id -> list of live sockets
        self._rooms: dict[int, list[WebSocket]] = {}

    def connect(self, project_id: int, ws: WebSocket) -> None:
        self._rooms.setdefault(project_id, []).append(ws)

    def disconnect(self, project_id: int, ws: WebSocket) -> None:
        sockets = self._rooms.get(project_id, [])
        if ws in sockets:
            sockets.remove(ws)
        if not sockets:
            self._rooms.pop(project_id, None)

    async def broadcast(self, project_id: int, message: dict) -> None:
        for ws in list(self._rooms.get(project_id, [])):
            try:
                await ws.send_json(message)
            except Exception:  # pragma: no cover - client vanished mid-send
                logger.debug("dropping dead websocket in project %s", project_id)
                self.disconnect(project_id, ws)


def user_is_member(db: Session, project_id: int, user_id: int) -> bool:
    return (
        db.query(ProjectMember)
        .filter(
            ProjectMember.project_id == project_id,
            ProjectMember.user_id == user_id,
        )
        .first()
        is not None
    )