"""Task CRUD with pagination, filtering, whitelisted sorting, optimistic
concurrency (version), and WebSocket broadcast on every mutation."""
from __future__ import annotations

import logging
import math

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..deps import DbDep, get_membership, require_project_access, require_write_access
from ..models import Priority, Project, ProjectMember, Tag, Task, User
from ..schemas import TaskCreate, TaskOut, TaskPage, TaskUpdate
from ..models import TaskStatus

router = APIRouter(prefix="/api/projects/{project_id}/tasks", tags=["tasks"])
log = logging.getLogger("taskforge.tasks")

SORT_FIELDS = {
    "created_at": Task.created_at,
    "updated_at": Task.updated_at,
    "due_date": Task.due_date,
    "priority": Task.priority,
    "title": Task.title,
    "status": Task.status,
}


def _resolve_tags(db: Session, project_id: int, names: list[str]) -> list[Tag]:
    tags = []
    for name in dict.fromkeys(n.strip() for n in names if n.strip()):
        tag = (
            db.query(Tag)
            .filter(Tag.project_id == project_id, Tag.name == name)
            .first()
        )
        if tag is None:
            tag = Tag(project_id=project_id, name=name)
            db.add(tag)
            db.flush()
        tags.append(tag)
    return tags


def _validate_assignee(db: Session, project_id: int, assignee_id: int | None) -> None:
    if assignee_id is None:
        return
    membership = get_membership(db, project_id, assignee_id)
    if membership is None:
        raise HTTPException(422, "assignee is not a project member")


async def _broadcast(request: Request, project_id: int, event: str, task: Task) -> None:
    manager = request.app.state.ws_manager
    await manager.broadcast(
        project_id,
        {"event": event, "data": TaskOut.model_validate(task).model_dump(mode="json")},
    )


@router.get("", response_model=TaskPage)
def list_tasks(
    project_id: int,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    status_filter: TaskStatus | None = Query(None, alias="status"),
    priority: Priority | None = None,
    tag: str | None = None,
    sort: str = Query("created_at"),
):
    require_project_access(db, project_id, user)  # membership gate (404 if not)

    # Whitelisted sorting — anything else is a 422 (prevents SQL injection).
    direction = 1
    field = sort
    if sort.startswith("-"):
        direction, field = -1, sort[1:]
    if field not in SORT_FIELDS:
        raise HTTPException(
            422,
            f"invalid sort field '{sort}'; allowed: {sorted(SORT_FIELDS)} (prefix '-' for desc)",
        )

    q = db.query(Task).filter(Task.project_id == project_id)
    if status_filter is not None:
        q = q.filter(Task.status == status_filter.value)
    if priority is not None:
        q = q.filter(Task.priority == priority.value)
    if tag is not None:
        q = q.join(Task.tags).filter(Tag.project_id == project_id, Tag.name == tag)

    total = q.count()
    items = (
        q.order_by(SORT_FIELDS[field].asc() if direction == 1 else SORT_FIELDS[field].desc(), Task.id)
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )
    return TaskPage(
        items=[TaskOut.model_validate(t) for t in items],
        total=total,
        page=page,
        per_page=per_page,
        pages=max(1, math.ceil(total / per_page)),
    )


@router.post("", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
async def create_task(
    project_id: int,
    body: TaskCreate,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    require_write_access(membership)
    _validate_assignee(db, project_id, body.assignee_id)

    task = Task(
        project_id=project_id,
        title=body.title,
        description=body.description,
        status=body.status.value,
        priority=body.priority.value,
        due_date=body.due_date,
        assignee_id=body.assignee_id,
        version=1,
    )
    task.tags = _resolve_tags(db, project_id, body.tag_names)
    db.add(task)
    db.commit()
    db.refresh(task)
    log.info("task.created project=%s task=%s by=%s", project_id, task.id, user.username)
    await _broadcast(request, project_id, "task.created", task)
    return TaskOut.model_validate(task)


@router.get("/{task_id}", response_model=TaskOut)
def get_task(project_id: int, task_id: int, user: User = Depends(get_current_user), db: Session = DbDep):
    require_project_access(db, project_id, user)
    task = db.get(Task, task_id)
    if task is None or task.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Task not found")
    return TaskOut.model_validate(task)


@router.patch("/{task_id}", response_model=TaskOut)
async def update_task(
    project_id: int,
    task_id: int,
    body: TaskUpdate,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    require_write_access(membership)
    task = db.get(Task, task_id)
    if task is None or task.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Task not found")

    # Optimistic concurrency: client must supply the version it last saw.
    if body.version != task.version:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"version conflict: client sent {body.version}, server has {task.version}",
        )

    if body.assignee_id is not None or body.clear_assignee:
        _validate_assignee(db, project_id, None if body.clear_assignee else body.assignee_id)

    if body.title is not None:
        task.title = body.title
    if body.description is not None:
        task.description = body.description
    if body.status is not None:
        task.status = body.status.value
    if body.priority is not None:
        task.priority = body.priority.value
    if body.clear_due_date:
        task.due_date = None
    elif body.due_date is not None:
        task.due_date = body.due_date
    if body.clear_assignee:
        task.assignee_id = None
    elif body.assignee_id is not None:
        task.assignee_id = body.assignee_id
    if body.tag_names is not None:
        task.tags = _resolve_tags(db, project_id, body.tag_names)

    task.version += 1
    db.commit()
    db.refresh(task)
    log.info("task.updated project=%s task=%s v=%s by=%s", project_id, task.id, task.version, user.username)
    await _broadcast(request, project_id, "task.updated", task)
    return TaskOut.model_validate(task)


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_task(
    project_id: int,
    task_id: int,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = DbDep,
):
    _, membership = require_project_access(db, project_id, user)
    require_write_access(membership)
    task = db.get(Task, task_id)
    if task is None or task.project_id != project_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Task not found")
    db.delete(task)
    db.commit()
    log.info("task.deleted project=%s task=%s by=%s", project_id, task_id, user.username)
    await request.app.state.ws_manager.broadcast(
        project_id, {"event": "task.deleted", "data": {"id": task_id, "project_id": project_id}}
    )