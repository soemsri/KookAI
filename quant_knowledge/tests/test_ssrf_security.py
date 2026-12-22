"""Mandatory test group 1: SSRF security (default-deny, sandbox hatch, redirects)."""

from __future__ import annotations

import pytest

from quant.core.exceptions import SSRFViolation
from quant.core.security.ssrf import ip_is_blocked, validate_redirect_chain, validate_url


class TestIpPolicy:
    @pytest.mark.parametrize(
        "ip",
        [
            "127.0.0.1", "10.0.0.5", "172.16.0.1", "192.168.1.1",
            "169.254.169.254", "169.254.1.1", "100.64.0.1", "100.127.255.255",
            "0.0.0.0", "224.0.0.1", "::1", "fc00::1", "fd12:3456::1",
            "fe80::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1",
        ],
    )
    def test_blocked_ips(self, ip):
        assert ip_is_blocked(ip) is True

    @pytest.mark.parametrize("ip", ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"])
    def test_public_ips_allowed(self, ip):
        assert ip_is_blocked(ip) is False


class TestValidateUrl:
    def test_localhost_blocked_by_default(self):
        with pytest.raises(SSRFViolation):
            validate_url("http://localhost/admin")

    def test_loopback_ip_blocked_by_default(self):
        with pytest.raises(SSRFViolation):
            validate_url("http://127.0.0.1:8080/x")

    def test_metadata_ip_blocked(self):
        with pytest.raises(SSRFViolation):
            validate_url("http://169.254.169.254/latest/meta-data/")

    def test_metadata_google_internal_blocked(self):
        with pytest.raises(SSRFViolation):
            validate_url("http://metadata.google.internal/")

    def test_non_http_scheme_blocked(self):
        with pytest.raises(SSRFViolation):
            validate_url("file:///etc/passwd")
        with pytest.raises(SSRFViolation):
            validate_url("ftp://example.com/x")

    def test_private_ip_literal_blocked(self):
        with pytest.raises(SSRFViolation):
            validate_url("http://192.168.0.1/")

    def test_sandbox_hatch_allows_only_loopback(self):
        # Sandbox mode permits literal loopback ONLY - private RFC1918 still denied.
        assert validate_url("http://127.0.0.1:9/x", allow_loopback=True) == "http://127.0.0.1:9/x"
        with pytest.raises(SSRFViolation):
            validate_url("http://10.0.0.1/", allow_loopback=True)

    def test_public_url_passes(self, env_default):
        # Real DNS for a public host; skipped if the sandbox has no network.
        try:
            result = validate_url("https://example.com/")
        except SSRFViolation:
            pytest.skip("no DNS/network in this environment")
        assert result.startswith("https://")


class TestRedirectChain:
    def test_too_many_hops_rejected(self):
        hops = [f"https://example.com/h{i}" for i in range(6)]
        with pytest.raises(SSRFViolation):
            validate_redirect_chain("https://example.com/", hops, max_hops=5)

    def test_hop_into_metadata_blocked(self):
        with pytest.raises(SSRFViolation):
            validate_redirect_chain(
                "https://example.com/", ["http://169.254.169.254/"], max_hops=5
            )

    def test_sandbox_chain_allows_loopback_hops(self):
        chain = validate_redirect_chain(
            "http://127.0.0.1/a", ["http://127.0.0.1/b"], allow_loopback=True, max_hops=5
        )
        assert len(chain) == 1
