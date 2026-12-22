"""Pydantic v2 request/response schemas."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import Priority, Role, TaskStatus

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=6, max_length=128)

    @field_validator("username")
    @classmethod
    def _check_username(cls, v: str) -> str:
        if not USERNAME_RE.match(v):
            raise ValueError(
                "username must be 3-32 chars of [A-Za-z0-9_.-]"
            )
        return v


class UserLogin(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=1024)


class ProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    description: str
    owner_id: int
    created_at: datetime
    my_role: str | None = None


class TagOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str


class TaskCreate(BaseModel):
    title: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=4096)
    status: TaskStatus = TaskStatus.todo
    priority: Priority = Priority.med
    due_date: datetime | None = None
    tag_names: list[str] = Field(default_factory=list, max_length=20)
    assignee_id: int | None = None


class TaskUpdate(BaseModel):
    """All fields optional except ``version`` (optimistic concurrency)."""

    title: str | None = Field(default=None, min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=4096)
    status: TaskStatus | None = None
    priority: Priority | None = None
    due_date: datetime | None = None
    clear_due_date: bool = False
    tag_names: list[str] | None = Field(default=None, max_length=20)
    assignee_id: int | None = None
    clear_assignee: bool = False
    version: int = Field(ge=1)


class TaskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    project_id: int
    title: str
    description: str
    status: str
    priority: str
    due_date: datetime | None
    version: int
    assignee_id: int | None
    created_at: datetime
    updated_at: datetime
    tags: list[TagOut] = Field(default_factory=list)


class TaskPage(BaseModel):
    items: list[TaskOut]
    total: int
    page: int
    per_page: int
    pages: int


class MemberInvite(BaseModel):
    username: str
    role: Literal["editor", "viewer"] = "editor"


class MemberRoleUpdate(BaseModel):
    role: Literal["owner", "editor", "viewer"]


class MemberOut(BaseModel):
    user_id: int
    username: str
    role: str


class MetricsOut(BaseModel):
    requests_total: int
    avg_latency_ms: float
    uptime_seconds: float
    rate_limit_per_minute: int