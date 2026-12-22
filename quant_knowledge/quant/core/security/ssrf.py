"""SSRF defense (spec section 7.1).

- Only http/https schemes.
- Auto-redirect DISABLED at the client; redirects walked manually, max 5 hops,
  DNS re-resolved and every resolved IP re-checked on every hop.
- Blocked: RFC1918, loopback, CGNAT, link-local, cloud metadata, IPv6 ULA/loopback/
  link-local, IPv4-mapped IPv6 (::ffff:127.0.0.1), and forbidden hostnames.

SANDBOX ESCAPE HATCH: `allow_loopback` (env QUANT_SANDBOX_ALLOW_LOOPBACK) exists
solely for the local mock-server test suite. It is off by default and loudly
logged when on. Production deployments must never set it.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from urllib.parse import urlsplit

from ..exceptions import SSRFViolation

log = logging.getLogger("quant.ssrf")

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "instance-data",
    "metadata",
    "metadata.goog",
}

# Extra hostnames some providers use for metadata services.
ADDITIONAL_BLOCKED = {"169.254.169.254", "169.254.170.2", "fd00:ec2::254"}


def ip_is_blocked(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True if the IP is private/loopback/link-local/CGNAT/metadata or otherwise forbidden."""
    addr = ip if isinstance(ip, ipaddress.IPv4Address | ipaddress.IPv6Address) else ipaddress.ip_address(ip)

    # IPv4-mapped IPv6 (::ffff:127.0.0.1) -> unwrap and check the v4 side.
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if addr.is_private or addr.is_loopback or addr.is_link_local:
        return True
    if addr.is_reserved or addr.is_multicast or addr.is_unspecified:
        return True
    # CGNAT 100.64.0.0/10 is not "private" per ipaddress but must be blocked.
    if addr.version == 4 and addr in ipaddress.ip_network("100.64.0.0/10"):
        return True
    # IPv6 ULA fc00::/7 (is_private covers it on modern Python, but be explicit).
    return addr.version == 6 and addr in ipaddress.ip_network("fc00::/7")


def resolve_host(hostname: str) -> list[str]:
    """Resolve hostname to all IP literals (sorted). Raises SSRFViolation on failure."""
    try:
        # Try numeric first (handles ::ffff:127.0.0.1 passed as hostname).
        ipaddress.ip_address(hostname)
        return [hostname]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise SSRFViolation("DNS resolution failed for host") from exc
    ips = sorted({info[4][0] for info in infos})
    if not ips:
        raise SSRFViolation("DNS resolution returned no addresses")
    return ips


def validate_url(url: str, allow_loopback: bool = False) -> str:
    """Validate a URL (initial or a redirect hop) against SSRF policy.

    Returns the normalized URL when safe; raises SSRFViolation otherwise.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise SSRFViolation(f"scheme not allowed: {parts.scheme!r}")
    hostname = parts.hostname
    if not hostname:
        raise SSRFViolation("missing hostname")
    hostname = hostname.lower().rstrip(".")

    if hostname in BLOCKED_HOSTNAMES or hostname in ADDITIONAL_BLOCKED:
        raise SSRFViolation(f"forbidden hostname: {hostname}")

    ips = resolve_host(hostname)
    for ip_str in ips:
        ip = ipaddress.ip_address(ip_str)
        loopback_ok = allow_loopback and _is_sandbox_loopback(ip)
        if ip_is_blocked(ip) and not loopback_ok:
            raise SSRFViolation(f"blocked IP resolved for {hostname}: {ip_str}")
    return url.strip()


def _is_sandbox_loopback(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Only literal loopback (and v4-mapped loopback) may pass in sandbox mode."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def validate_redirect_chain(start_url: str, hop_urls: list[str], allow_loopback: bool = False, max_hops: int = 5) -> list[str]:
    """Validate an explicit list of redirect hops (caller walks them one by one).

    Each hop is DNS-resolved and IP-checked; more than `max_hops` is rejected.
    """
    if len(hop_urls) > max_hops:
        raise SSRFViolation(f"redirect chain exceeds {max_hops} hops")
    validate_url(start_url, allow_loopback=allow_loopback)
    for hop in hop_urls:
        validate_url(hop, allow_loopback=allow_loopback)
    return hop_urls


def safe_request_urls(initial_url: str, redirect_urls: list[str], allow_loopback: bool = False, max_hops: int = 5) -> list[str]:
    """Convenience: initial URL followed by observed redirect URLs -> full validated chain."""
    return validate_redirect_chain(initial_url, [initial_url, *redirect_urls][1:], allow_loopback, max_hops)
