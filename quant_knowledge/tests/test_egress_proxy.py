"""Egress layer: proxy URL handling (socks5h, secret masking, public-IP filter)
and TOR policy (OSINT/.onion only)."""

from __future__ import annotations

import pytest

from quant.core.security.masking import mask_dict_secrets, mask_secret
from quant.egress.proxy_pool import ProxyCandidate, host_is_public, to_socks5h
from quant.egress.tor import TorPolicyError, assert_tor_allowed, normalize_tor_socks


class TestSocks5hAndMasking:
    def test_socks_to_socks5h_always(self):
        assert to_socks5h("socks5://1.2.3.4:1080").startswith("socks5h://")
        assert to_socks5h("socks5h://1.2.3.4:1080") == "socks5h://1.2.3.4:1080"
        assert to_socks5h("socks5://user:***@1.2.3.4:1080") == "socks5h://user:***@1.2.3.4:1080"

    def test_credentials_masked_in_safe_url(self):
        cand = ProxyCandidate(url="socks5://alice:***@1.2.3.4:1080")
        assert "supersecret" not in cand.safe_url
        assert "***" in cand.safe_url

    def test_mask_secret_variants(self):
        assert "supersecret" not in mask_secret("socks5://u:***@h:1080")
        assert mask_dict_secrets({"a": ["socks5://u:***@h"]})["a"][0].count("***") == 1

    def test_public_ip_filter(self):
        assert host_is_public("8.8.8.8") is True
        assert host_is_public("1.1.1.1") is True
        assert host_is_public("127.0.0.1") is False
        assert host_is_public("10.0.0.1") is False
        assert host_is_public("192.168.1.1") is False
        assert host_is_public("169.254.169.254") is False
        # Hostnames go through DNS (environment-dependent) - only IP literals
        # are asserted above; DNS failures conservatively return False.


class TestTorPolicy:
    def test_onion_allowed(self):
        assert_tor_allowed("http://myservice.onion/page")  # must not raise

    def test_clearweb_blocked_without_osint_flag(self):
        with pytest.raises(TorPolicyError):
            assert_tor_allowed("https://example.com/")

    def test_clearweb_allowed_with_explicit_osint(self):
        assert_tor_allowed("https://example.com/", osint=True)  # must not raise

    def test_high_volume_blocked_even_onion(self):
        with pytest.raises(TorPolicyError):
            assert_tor_allowed("http://myservice.onion/x", high_volume=True)

    def test_normalize_tor_socks(self):
        out = normalize_tor_socks("socks5://127.0.0.1:9050")
        assert out.startswith("socks5h://")

    def test_missing_tor_socks_raises(self):
        with pytest.raises(TorPolicyError):
            normalize_tor_socks(None)


class TestProxyPoolSelection:
    def test_only_public_candidates_picked(self):
        from quant.egress.proxy_pool import ProxyPool

        pool = ProxyPool()
        assert pool.add("socks5://8.8.8.8:1080") is not None
        assert pool.add("socks5://127.0.0.1:1080") is None  # non-public -> rejected
        cands = pool.healthy_candidates()
        assert len(cands) == 1
        assert "8.8.8.8" in cands[0].url

    def test_quarantine_after_repeated_failures(self):
        from quant.egress.proxy_pool import ProxyPool

        pool = ProxyPool()
        pool.add("socks5://1.1.1.1:1080")
        cand = pool.healthy_candidates()[0]
        pool.report_failure(cand)  # first failure: counted, not yet quarantined
        assert len(pool.healthy_candidates()) == 1
        pool.report_failure(cand)  # second failure: 120s quarantine
        assert pool.healthy_candidates() == []
