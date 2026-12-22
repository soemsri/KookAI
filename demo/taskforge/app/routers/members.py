"""Project membership management — owner-only mutations."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..deps import DbDep, get_membership, require_project_access
from ..models import ProjectMember, Role, User
from ..schemas import MemberInvite, MemberOut, MemberRoleUpdate

router = APIRouter(prefix="/api/projects/{project_id}/members", tags=["members"])


def _require_owner(membership: ProjectMember) -> None:
    if membership.role != Role.owner.value:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "only the project owner can manage members")


@router.get("", response_model=list[MemberOut])
def list_members(project_id: int, user: User = Depends(get_current_user), db: Session = DbDep):
    require_project_access(db, project_id, user)
    rows = (
        db.query(ProjectMember, User)
        .join(User, User.id == ProjectMember.user_id)
        .filter(ProjectMember.project_id == project_id)
        .order_by(ProjectMember.id)
        .all()
    )
    return [MemberOut(user_id=u.id, username=u.username, role=m.role) for m, u in rows]


@router.post("", response_model=MemberOut, status_code=status.HTTP_201_CREATED)
def invite_member(
    project_id: int,
    body: MemberInvite,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    _require_owner(membership)
    target = db.query(User).filter(User.username == body.username).first()
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
    if get_membership(db, project_id, target.id) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "user is already a member")
    row = ProjectMember(project_id=project_id, user_id=target.id, role=body.role)
    db.add(row)
    db.commit()
    return MemberOut(user_id=target.id, username=target.username, role=row.role)


@router.patch("/{user_id}", response_model=MemberOut)
def update_role(
    project_id: int,
    user_id: int,
    body: MemberRoleUpdate,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    _require_owner(membership)
    if user_id == user.id and body.role != Role.owner.value:
        raise HTTPException(422, "owner cannot demote themselves")
    target = get_membership(db, project_id, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "member not found")
    if target.role == Role.owner.value:
        raise HTTPException(422, "cannot change the owner's role")
    target.role = body.role
    db.commit()
    return MemberOut(user_id=user_id, username=_username(db, user_id), role=target.role)


def _username(db: Session, user_id: int) -> str:
    return db.get(User, user_id).username


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_member(
    project_id: int,
    user_id: int,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    _require_owner(membership)
    if user_id == user.id:
        raise HTTPException(422, "owner cannot remove themselves")
    target = get_membership(db, project_id, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "member not found")
    if target.role == Role.owner.value:
        raise HTTPException(422, "cannot remove the owner")
    db.delete(target)
    db.commit()