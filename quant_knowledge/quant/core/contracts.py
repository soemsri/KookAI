"""Unified data contracts (Pydantic). One Source registry, one Content shape for every connector."""

from __future__ import annotations

import enum
import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

CREDENTIAL_REF_RE = re.compile(r"^file:[A-Za-z0-9_.\-]+$")


class SourceType(str, enum.Enum):
    RSS = "rss"
    SITEMAP = "sitemap"
    WEB_STATIC = "web_static"
    WEB_SPA = "web_spa"
    YOUTUBE = "youtube"
    X = "x"
    FACEBOOK = "facebook"
    OFFICIAL_API = "official_api"


class UrlKind(str, enum.Enum):
    ITEM = "item"
    FEED = "feed"
    LISTING = "listing"
    SITEMAP = "sitemap"
    PAGE = "page"
    CHANNEL = "channel"
    PLAYLIST = "playlist"
    ACCOUNT = "account"


class SourceStatus(str, enum.Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    NEEDS_CREDENTIALS = "needs_credentials"
    UNSUPPORTED = "unsupported"
    ARCHIVED = "archived"


class Source(BaseModel):
    """Registry entry: what we follow. Never contains raw tokens (credential_ref=file:NAME only)."""

    id: str
    url: str
    source_type: SourceType
    url_kind: UrlKind
    schedule: str = "daily"  # cron-ish hint; scheduler interprets
    timezone_hint: str | None = None
    credential_ref: str | None = None
    status: SourceStatus = SourceStatus.DRAFT
    notes: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("credential_ref")
    @classmethod
    def _check_credential_ref(cls, v: str | None) -> str | None:
        if v is not None and not CREDENTIAL_REF_RE.match(v):
            raise ValueError("credential_ref must be of form file:NAME (no raw tokens)")
        return v


class JobState(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    DEFERRED = "deferred"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    NOT_MODIFIED = "not_modified"


class JobKind(str, enum.Enum):
    DISCOVER = "discover"
    FETCH = "fetch"


class Job(BaseModel):
    """Durable queue row. Lease + fence-token protected."""

    id: str
    queue_name: str = "daily"  # daily | backfill
    kind: JobKind
    source_id: str
    item_ref: str | None = None  # e.g. feed entry URL, sitemap <loc>, video id
    idempotency_key: str
    state: JobState = JobState.QUEUED
    attempts: int = 0
    max_attempts: int = 5
    run_after: datetime | None = None
    lease_token: str | None = None
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    fence_token: int = 0
    last_error: str | None = None  # classification only - never raw upstream body
    error_class: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class MediaRef(BaseModel):
    """URL-only media reference. Files are NEVER downloaded (project compliance rule)."""

    url: str
    role: str = "inline"  # cover|inline|gallery|thumbnail
    caption: str | None = None
    credit: str | None = None
    url_access_mode: str = "unknown"  # public|signed|restricted|unknown


class NormalizedDate(BaseModel):
    iso_date: str | None = None  # YYYY-MM-DD
    iso_datetime: str | None = None  # ISO-8601 UTC with offset, only when time evidence exists
    original: str | None = None
    timezone_assumption: str | None = None
    warnings: list[str] = Field(default_factory=list)


class Content(BaseModel):
    """What we extracted. 1 Source -> many Content; 1 Content may be discovered from many Sources."""

    id: str | None = None
    source_id: str | None = None
    source_url: str
    final_url: str | None = None
    title: str = ""
    body: str = ""
    published: NormalizedDate | None = None
    price: float | None = None
    currency: str | None = None
    area_sq_meters: float | None = None  # Thai land units normalized (ไร่-งาน-ตร.ว.)
    media_urls: list[MediaRef] = Field(default_factory=list)
    category: str | None = None
    page_type: str = "unknown"  # article|listing|data|utility|unknown
    quality_status: str = "unassessed"  # accepted|rejected|review|unassessed
    content_hash: str | None = None
    version: int = 1
    aliases: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    extraction_method: str | None = None  # jsonld|opengraph|dom|table|feed
    fetched_at: datetime | None = None
    schema_valid: bool = True


class IngestRequest(BaseModel):
    """POST /api/v1/ingest payload. Idempotency-Key travels as a header."""

    source_id: str | None = None
    source_url: str
    title: str = ""
    body: str = ""
    published: NormalizedDate | None = None
    price: float | None = None
    currency: str | None = None
    media_urls: list[MediaRef] = Field(default_factory=list)
    category: str | None = None
    page_type: str = "article"
    raw_evidence: dict[str, Any] | None = None  # kept in Bronze, escaped on display


class QuarantineRecord(BaseModel):
    id: int | None = None
    source_url: str
    reason: str  # empty_body|non_article_listing|data_page|identity_mismatch|schema_fail|...
    rule_version: str
    detail: str = ""
    content: dict[str, Any] | None = None
    created_at: datetime | None = None


class ChangeEvent(BaseModel):
    """Transactional Outbox row - committed in the same transaction as Gold upsert."""

    id: int | None = None
    event_type: str  # content.upserted|content.rejected|job.state_changed
    entity: str
    entity_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    delivered_at: datetime | None = None


class FetchOutcome(str, enum.Enum):
    OK = "ok"
    NOT_MODIFIED = "not_modified"
    NOT_FOUND = "not_found"  # 404/410
    GONE = "gone"  # 410 kept distinct from 403/timeout
    BLOCKED = "blocked"  # anti-bot / paywall / auth - never bypassed
    RETRYABLE = "retryable"  # 429/5xx/timeout -> defer + backoff
    UNSUPPORTED = "unsupported"


class UrlPolicy(str, enum.Enum):
    NORMAL = "normal"
    DISCOVERY_ONLY = "discovery_only"
    BLOCKED = "blocked"
