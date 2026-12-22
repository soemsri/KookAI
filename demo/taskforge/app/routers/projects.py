"""Project CRUD — strictly scoped to projects the caller is a member of."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..deps import DbDep, require_project_access
from ..models import Project, ProjectMember, Role, User
from ..schemas import ProjectCreate, ProjectOut, ProjectUpdate

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _project_out(db: Session, project: Project, user_id: int) -> ProjectOut:
    membership = (
        db.query(ProjectMember)
        .filter(
            ProjectMember.project_id == project.id,
            ProjectMember.user_id == user_id,
        )
        .first()
    )
    out = ProjectOut.model_validate(project)
    out.my_role = membership.role if membership else None
    return out


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, user: User = Depends(get_current_user), db: Session = DbDep):
    project = Project(name=body.name, description=body.description, owner_id=user.id)
    db.add(project)
    db.flush()  # get project.id
    db.add(ProjectMember(project_id=project.id, user_id=user.id, role=Role.owner.value))
    db.commit()
    db.refresh(project)
    return _project_out(db, project, user.id)


@router.get("", response_model=list[ProjectOut])
def list_projects(user: User = Depends(get_current_user), db: Session = DbDep):
    """Only projects where the user has a membership row (tenant isolation)."""
    rows = (
        db.query(Project)
        .join(ProjectMember, ProjectMember.project_id == Project.id)
        .filter(ProjectMember.user_id == user.id)
        .order_by(Project.id)
        .all()
    )
    return [_project_out(db, p, user.id) for p in rows]


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, user: User = Depends(get_current_user), db: Session = DbDep):
    project, _ = require_project_access(db, project_id, user)
    return _project_out(db, project, user.id)


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(
    project_id: int,
    body: ProjectUpdate,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    project, membership = require_project_access(db, project_id, user)
    if membership.role == Role.viewer.value:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "viewers have read-only access")
    if body.name is not None:
        project.name = body.name
    if body.description is not None:
        project.description = body.description
    db.commit()
    db.refresh(project)
    return _project_out(db, project, user.id)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: int, user: User = Depends(get_current_user), db: Session = DbDep):
    project, membership = require_project_access(db, project_id, user)
    if membership.role != Role.owner.value:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "only the owner can delete a project")
    db.delete(project)
    db.commit()