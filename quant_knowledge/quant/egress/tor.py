"""Optional TOR routing (spec 5.2).

STRICT POLICY: TOR is for privacy / OSINT / .onion work ONLY. High-volume
commercial scraping through TOR is prohibited by this module's guard
(`assert_tor_allowed`). Connections go through socks5h://127.0.0.1:9050 with
HTTPS enforced end-to-end; circuit rotation uses the control-port SIGNAL NEWNYM.
"""

from __future__ import annotations

import logging
import socket

from ..core.security.masking import mask_secret

log = logging.getLogger("quant.tor")


class TorPolicyError(Exception):
    pass


def assert_tor_allowed(source_url: str, high_volume: bool = False, *, osint: bool = False) -> None:
    """Refuse TOR routing except for OSINT / .onion targets.

    Spec 5.2: TOR is privacy/OSINT-only. Clearnet targets require an explicit
    `osint=True` decision from the caller; high-volume commercial scraping is
    always prohibited.
    """
    if high_volume:
        raise TorPolicyError("TOR routing is prohibited for high-volume commercial scraping")
    is_onion = ".onion" in (source_url or "")
    if not is_onion and not osint:
        raise TorPolicyError(
            "TOR routing restricted to .onion / OSINT targets; pass osint=True explicitly"
        )
    if not is_onion:
        # Explicit OSINT decision for a clearnet target - log it (masked).
        log.info("TOR routing used for non-.onion target %s (OSINT policy)", mask_secret(source_url))


def normalize_tor_socks(url: str | None) -> str:
    if not url:
        raise TorPolicyError("tor_socks endpoint not configured")
    if url.startswith("socks5://"):
        return "socks5h://" + url[len("socks5://") :]
    return url


def rotate_circuit(control_host: str = "127.0.0.1", control_port: int = 9051, password: str | None = None) -> bool:
    """Send SIGNAL NEWNYM over the Tor control port to get a new circuit/exit IP.

    Used when an exit node is blocked. Returns True on AUTHENTICATED+250 reply.
    No credentials are ever logged.
    """
    try:
        with socket.create_connection((control_host, control_port), timeout=10) as sock:
            f = sock.makefile("rwb")

            def send(line: str) -> bytes:
                f.write((line + "\r\n").encode())
                f.flush()
                return f.readline().strip()

            reply = send("AUTHENTICATE") if not password else send(f'AUTHENTICATE "{password}"')
            if not reply.startswith(b"250"):
                return False
            reply = send("SIGNAL NEWNYM")
            return reply.startswith(b"250")
    except OSError as exc:
        log.warning("tor circuit rotation failed: %s", type(exc).__name__)
        return False
