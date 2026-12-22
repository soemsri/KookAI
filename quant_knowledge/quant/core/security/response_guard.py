"""Response cap + decompression-bomb guard (spec section 7.2).

- Streaming read capped at max_bytes (default 10 MB).
- gzip/deflate decompression checked incrementally: if decompressed/compressed
  ratio exceeds max_ratio (default 50:1) the read is aborted immediately.

The guarded reader works on an iterator of raw byte chunks so it is testable
without a network and composable with httpx `client.stream(...)`.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Iterator

from ..exceptions import DecompressionBomb, ResponseCapExceeded

CHUNK = 65536


class GuardedStream:
    """Wraps a raw (still-compressed) byte-chunk iterator.

    Decodes gzip/deflate incrementally when `encoding` says so, enforcing both
    the total decoded size cap and the expansion ratio cap as data arrives.
    """

    def __init__(
        self,
        chunks: Iterable[bytes],
        max_bytes: int = 10 * 1024 * 1024,
        max_ratio: float = 50.0,
        encoding: str | None = None,
    ):
        self._raw_iter = iter(chunks)
        self.max_bytes = max_bytes
        self.max_ratio = max_ratio
        self.encoding = (encoding or "").lower()

        self.compressed_bytes = 0
        self.decompressed_bytes = 0
        self._decompressor = self._make_decompressor()
        self._pending: list[bytes] = []
        self._done = False

    def _make_decompressor(self):
        if self.encoding == "gzip":
            return zlib.decompressobj(zlib.MAX_WBITS | 16)
        if self.encoding == "deflate":
            return zlib.decompressobj()
        return None

    def _check_ratio(self) -> None:
        if self._decompressor is None:
            return
        if self.compressed_bytes > 0 and self.decompressed_bytes > self.max_ratio * self.compressed_bytes:
            raise DecompressionBomb(
                f"decompression ratio {self.decompressed_bytes / self.compressed_bytes:.1f}:1 "
                f"exceeds cap {self.max_ratio}:1 - aborting"
            )

    def _decode(self, raw: bytes) -> bytes:
        """Decode raw bytes, transparently handling multi-member gzip streams.

        A gzip member boundary leaves the remainder in `unused_data`; we start a
        fresh decompressor for it instead of silently dropping the tail.
        """
        out = b""
        data = raw
        while data:
            try:
                produced = self._decompressor.decompress(data)
            except zlib.error as exc:
                raise DecompressionBomb(f"invalid compressed stream: {type(exc).__name__}") from exc
            out += produced
            unused = getattr(self._decompressor, "unused_data", b"") or b""
            tail = getattr(self._decompressor, "unconsumed_tail", b"") or b""
            if unused:
                self._decompressor = self._make_decompressor()  # new member
                data = unused
            elif tail:
                data = tail  # output-buffer-limited; same stream continues
            else:
                break
        return out

    def _pump(self) -> None:
        """Pull one raw chunk, decode, and append decoded output to _pending."""
        if self._done:
            return
        try:
            raw = next(self._raw_iter)
        except StopIteration:
            self._done = True
            if self._decompressor is not None:
                try:
                    tail = self._decompressor.flush()
                except zlib.error as exc:
                    raise DecompressionBomb(f"invalid compressed stream: {type(exc).__name__}") from exc
                self._append_decoded(tail)
                leftover = getattr(self._decompressor, "unused_data", b"") or b""
                if leftover:
                    self._decompressor = self._make_decompressor()
                    self._append_decoded(self._decode(leftover))
            return
        if not raw:
            return
        self.compressed_bytes += len(raw)
        if self.compressed_bytes > self.max_bytes:
            raise ResponseCapExceeded(f"compressed response exceeds {self.max_bytes} bytes")
        if self._decompressor is None:
            self._append_decoded(raw)
        else:
            self._append_decoded(self._decode(raw))

    def _append_decoded(self, data: bytes) -> None:
        if not data:
            return
        self.decompressed_bytes += len(data)
        if self.decompressed_bytes > self.max_bytes:
            raise ResponseCapExceeded(f"decompressed response exceeds {self.max_bytes} bytes")
        self._check_ratio()
        self._pending.append(data)

    def read(self, size: int = -1) -> bytes:
        while size < 0 or sum(len(c) for c in self._pending) < size:
            if self._done and not self._pending:
                break
            if not self._pending:
                self._pump()
                continue
            break
        if size < 0:
            out = b"".join(self._pending)
            self._pending.clear()
            return out
        out = b""
        while self._pending and len(out) < size:
            out += self._pending.pop(0)
        return out

    def iter_chunks(self) -> Iterator[bytes]:
        while True:
            self._pump()
            if self._pending:
                yield b"".join(self._pending)
                self._pending.clear()
            elif self._done:
                return

    def read_all(self) -> bytes:
        return b"".join(self.iter_chunks())


def guarded_read(
    chunks: Iterable[bytes],
    max_bytes: int = 10 * 1024 * 1024,
    max_ratio: float = 50.0,
    encoding: str | None = None,
) -> bytes:
    """One-shot helper: read an iterable of raw chunks under both caps."""
    return GuardedStream(chunks, max_bytes=max_bytes, max_ratio=max_ratio, encoding=encoding).read_all()
