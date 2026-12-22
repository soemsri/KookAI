"""Mandatory test group 2: decompression bomb + response size cap.

Mandatory test group 3: XXE defense (DOCTYPE/ENTITY rejection).
"""

from __future__ import annotations

import gzip

import pytest

from quant.core.exceptions import DecompressionBomb, ResponseCapExceeded, XmlSecurityViolation
from quant.core.security.response_guard import GuardedStream, guarded_read
from quant.core.security.xml_guard import assert_safe_xml, parse_xml_safe


class TestResponseCap:
    def test_plain_body_over_cap_rejected(self):
        chunks = [b"A" * 1000] * 100  # 100 KB total
        with pytest.raises(ResponseCapExceeded):
            guarded_read(chunks, max_bytes=50_000)

    def test_plain_body_under_cap_ok(self):
        data = guarded_read([b"A" * 100], max_bytes=50_000)
        assert len(data) == 100

    def test_gzip_bomb_ratio_exceeded(self):
        # ~2 MB of zeros compresses to a few KB -> ratio far beyond 50:1.
        payload = b"\x00" * (2 * 1024 * 1024)
        compressed = gzip.compress(payload, compresslevel=9)
        stream = GuardedStream([compressed], max_bytes=50_000_000, max_ratio=50.0, encoding="gzip")
        with pytest.raises(DecompressionBomb):
            stream.read_all()

    def test_gzip_under_caps_ok(self):
        payload = b"hello world " * 100
        compressed = gzip.compress(payload)
        data = guarded_read([compressed], max_bytes=1_000_000, max_ratio=50.0, encoding="gzip")
        assert data == payload

    def test_streaming_enforces_cap_midstream(self):
        # Cap hit partway through the stream -> exception, not silent truncation.
        chunks = [gzip.compress(b"B" * 100_000) for _ in range(10)]
        stream = GuardedStream(chunks, max_bytes=200_000, max_ratio=1000.0, encoding="gzip")
        with pytest.raises(ResponseCapExceeded):
            stream.read_all()

    def test_iter_chunks_yields_decoded(self):
        compressed = gzip.compress(b"chunked-data")
        stream = GuardedStream([compressed], encoding="gzip")
        out = b"".join(stream.iter_chunks())
        assert out == b"chunked-data"


class TestXmlGuard:
    def test_doctype_rejected(self):
        xml = b'<!DOCTYPE foo [<!ENTITY x "y">]><root>&x;</root>'
        with pytest.raises(XmlSecurityViolation):
            assert_safe_xml(xml)
        with pytest.raises(XmlSecurityViolation):
            parse_xml_safe(xml)

    def test_entity_rejected(self):
        xml = b'<!DOCTYPE root [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><root>&xxe;</root>'
        with pytest.raises(XmlSecurityViolation):
            parse_xml_safe(xml)

    def test_safe_xml_parses(self):
        xml = b'<?xml version="1.0"?><root><item>ok</item></root>'
        root = parse_xml_safe(xml)
        assert root.tag == "root"
        assert root.find("item").text == "ok"

    def test_oversized_xml_rejected(self):
        # Size limit is a response-cap concern -> ResponseCapExceeded (not XXE).
        xml = b"<root>" + b"A" * 1000 + b"</root>"
        with pytest.raises(ResponseCapExceeded):
            assert_safe_xml(xml, max_bytes=100)
