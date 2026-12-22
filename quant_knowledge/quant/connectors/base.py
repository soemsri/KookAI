"""Unified Connector Interface.

Every source type (RSS, sitemap, static web, SPA, YouTube, social, official API)
implements the same five methods:

    probe(source)                  -> check access/structure before real runs
    discover(source, cursor)       -> find new item links (durable enqueue BEFORE
                                      advancing the cursor - no lost items)
    fetch(source, item_ref)        -> raw payload; honors ETag/If-Modified-Since
                                      and may return not_modified
    normalize(source, payload)     -> one standard Pydantic Content contract
                                      with warnings + completeness
    refresh_media(source, content) -> refresh expired media URLs when needed

Source (registry) is strictly separated from Content (extracted data).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..core.contracts import Content, FetchOutcome, Source


@dataclass
class ProbeResult:
    ok: bool
    detail: str = ""
    structure: dict = field(default_factory=dict)


@dataclass
class DiscoverResult:
    """Items discovered plus the new cursor. The worker enqueues all items
    durably BEFORE persisting `cursor`, so a crash between steps loses nothing."""

    item_refs: list[str]
    cursor: str | None = None
    has_more: bool = False


@dataclass
class FetchResult:
    outcome: FetchOutcome
    status: int | None = None
    url: str = ""
    body: str | None = None
    headers: dict = field(default_factory=dict)  # sanitized subset only
    reason: str = ""
    retry_after: float | None = None


class Connector(ABC):
    """Base class. Subclasses must implement all five methods."""

    source_type: str = ""

    @abstractmethod
    def probe(self, source: Source) -> ProbeResult: ...

    @abstractmethod
    def discover(self, source: Source, cursor: str | None) -> DiscoverResult: ...

    @abstractmethod
    def fetch(self, source: Source, item_ref: str | None) -> FetchResult: ...

    @abstractmethod
    def normalize(self, source: Source, payload: FetchResult) -> Content: ...

    def refresh_media(self, source: Source, content: Content) -> Content:
        """Default: no-op. Override for sources with expiring signed media URLs."""
        return content


CONNECTOR_REGISTRY: dict[str, type[Connector]] = {}


def register_connector(cls: type[Connector]) -> type[Connector]:
    CONNECTOR_REGISTRY[cls.source_type] = cls
    return cls


def get_connector(source_type: str) -> Connector:
    cls = CONNECTOR_REGISTRY.get(source_type)
    if cls is None:
        raise KeyError(f"no connector registered for source_type={source_type!r}")
    return cls()
