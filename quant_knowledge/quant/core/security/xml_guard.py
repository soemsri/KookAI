"""XXE / Billion Laughs guard (spec section 7.3).

Every XML document (RSS / Atom / sitemap) passes through `assert_safe_xml`
BEFORE any parser sees it: documents containing a DOCTYPE or ENTITY
declaration are rejected outright. Parsers additionally run with entity
resolution disabled as defense in depth.
"""

from __future__ import annotations

import re

from ..exceptions import XmlSecurityViolation

# Allow optional whitespace between '<!' and the keyword; case-insensitive.
_DOCTYPE_RE = re.compile(rb"<!\s*DOCTYPE", re.IGNORECASE)
_ENTITY_RE = re.compile(rb"<!\s*ENTITY", re.IGNORECASE)


def assert_safe_xml(data: bytes | str, max_bytes: int = 10 * 1024 * 1024) -> bytes:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if len(raw) > max_bytes:
        from ..exceptions import ResponseCapExceeded

        raise ResponseCapExceeded(f"XML document exceeds {max_bytes} bytes")
    if _DOCTYPE_RE.search(raw):
        raise XmlSecurityViolation("DOCTYPE declaration rejected (XXE/billion-laughs defense)")
    if _ENTITY_RE.search(raw):
        raise XmlSecurityViolation("ENTITY declaration rejected (XXE defense)")
    return raw


def parse_xml_safe(data: bytes | str):
    """Guarded XML parse. Uses lxml with entity resolution and network disabled."""
    from lxml import etree

    raw = assert_safe_xml(data)
    parser = etree.XMLParser(resolve_entities=False, no_network=True, dtd_validation=False, load_dtd=False)
    return etree.fromstring(raw, parser=parser)
