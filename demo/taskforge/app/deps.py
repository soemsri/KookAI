"""Shared FastAPI dependencies."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from .auth import get_current_user
from .models import Project, ProjectMember, Role, User


def get_db(request: Request):
    """Yield a per-request DB session bound to the app's session factory."""
    factory = request.app.state.session_factory
    db: Session = factory()
    try:
        yield db
    finally:
        db.close()


DbDep = Depends(get_db)


def get_membership(db: Session, project_id: int, user_id: int) -> ProjectMember | None:
    return (
        db.query(ProjectMember)
        .filter(
            ProjectMember.project_id == project_id,
            ProjectMember.user_id == user_id,
        )
        .first()
    )


def require_project_access(
    db: Session, project_id: int, user: User
) -> tuple[Project, ProjectMember]:
    """Multi-tenant gate: the user must be a member of the project.

    Raises 404 (not 403) for non-members so project existence is not leaked.
    """
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found")
    membership = get_membership(db, project_id, user.id)
    if membership is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found")
    return project, membership


def require_write_access(membership: ProjectMember) -> None:
    """Viewers are read-only; editors and owners may write."""
    if membership.role == Role.viewer.value:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "viewers have read-only access")