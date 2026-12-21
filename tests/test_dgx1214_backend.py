"""Isolated unit tests for the DGX 1214 local endpoint module.

No real SSH, real tunnel or real HTTP server is used: the spawn/health seams are
patched and a fake SSH process supplies the key line and stdio pipes.
"""
import io
import json
import os
import threading
import time
import unittest
from unittest import mock

import dgx1214_backend as dgx
import local_backend


VALID_KEY = "sk-tf-" + "A" * 32


class FakeProc:
    """Minimal Popen stand-in with BytesIO pipes and an alive flag."""

    def __init__(self, *, stdout=b"", stderr=b"", pid=4242, alive=True):
        self.pid = pid
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self._alive = alive
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated = True
        self._alive = False

    def kill(self):
        self.killed = True
        self._alive = False

    def wait(self, timeout=None):
        self.waited = True
        self._alive = False
        return 0


class DgxBase(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            key: os.environ.pop(key)
            for key in list(os.environ)
            if key.startswith("KOOKAI_DGX1214_")
        }
        dgx.stop_manager()
        dgx._reset_state(error="")
        local_backend.clear_discovery_cache()
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        dgx.stop_manager()
        dgx._reset_state(error="")
        for key in list(os.environ):
            if key.startswith("KOOKAI_DGX1214_"):
                os.environ.pop(key, None)
        os.environ.update(self._saved_env)
        local_backend.clear_discovery_cache()

    def enable_env(self, **overrides):
        env = {
            "KOOKAI_DGX1214_ENABLED": "1",
            "KOOKAI_DGX1214_SSH_HOST": "super@192.168.1.200",
            "KOOKAI_DGX1214_LOCAL_PORT": "19999",
        }
        env.update(overrides)
        return mock.patch.dict(os.environ, env)


class ConfigAndCommandTests(DgxBase):
    def test_disabled_unless_flag_and_ssh_host_are_set(self):
        self.assertFalse(dgx.enabled())
        with mock.patch.dict(os.environ, {"KOOKAI_DGX1214_ENABLED": "1"}):
            self.assertFalse(dgx.enabled())
        with mock.patch.dict(os.environ, {"KOOKAI_DGX1214_ENABLED": "0", "KOOKAI_DGX1214_SSH_HOST": "u@h"}):
            self.assertFalse(dgx.enabled())
        for value in ("1", "true", "YES", "on"):
            with mock.patch.dict(
                os.environ,
                {"KOOKAI_DGX1214_ENABLED": value, "KOOKAI_DGX1214_SSH_HOST": "u@h"},
            ):
                self.assertTrue(dgx.enabled(), value)

    def test_config_defaults_and_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in list(os.environ):
                if key.startswith("KOOKAI_DGX1214_"):
                    os.environ.pop(key, None)
            self.assertEqual(dgx.remote_api(), "127.0.0.1:8888")
            self.assertEqual(dgx.remote_state_dir(), "~/dgx1214-run")
            self.assertEqual(dgx.expected_model_id(), "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(dgx.local_port_setting(), 0)
            self.assertTrue(dgx.known_hosts_path().endswith(os.path.join("KookAI", "DGX1214", "known_hosts")))
        with mock.patch.dict(
            os.environ,
            {
                "KOOKAI_DGX1214_REMOTE_API": "127.0.0.1:9000",
                "KOOKAI_DGX1214_REMOTE_STATE_DIR": "/opt/dgx1214/",
                "KOOKAI_DGX1214_MODEL": "Other-Model",
                "KOOKAI_DGX1214_LOCAL_PORT": "23456",
                "KOOKAI_DGX1214_KNOWN_HOSTS": "/tmp/kh",
            },
        ):
            self.assertEqual(dgx.remote_api(), "127.0.0.1:9000")
            self.assertEqual(dgx.remote_state_dir(), "/opt/dgx1214")
            self.assertEqual(dgx.expected_model_id(), "Other-Model")
            self.assertEqual(dgx.local_port_setting(), 23456)
            self.assertEqual(dgx.known_hosts_path(), os.path.expanduser("/tmp/kh"))

    def test_remote_command_holds_tunnel_and_checks_ready(self):
        with mock.patch.dict(os.environ, {"KOOKAI_DGX1214_SSH_HOST": "u@h"}):
            command = dgx.remote_command()
        self.assertEqual(
            command,
            "grep -q ' ready$' ~/dgx1214-run/install.status "
            "&& cat ~/dgx1214-run/state/api-key && exec cat >/dev/null",
        )
        with mock.patch.dict(
            os.environ,
            {"KOOKAI_DGX1214_SSH_HOST": "u@h", "KOOKAI_DGX1214_REMOTE_STATE_DIR": "/srv/dgx"},
        ):
            self.assertIn("grep -q ' ready$' /srv/dgx/install.status", dgx.remote_command())
            self.assertIn("cat /srv/dgx/state/api-key", dgx.remote_command())
        with mock.patch.dict(
            os.environ,
            {"KOOKAI_DGX1214_SSH_HOST": "u@h", "KOOKAI_DGX1214_API_KEY": VALID_KEY},
        ):
            self.assertEqual(dgx.remote_command(), "exec cat >/dev/null")
        with mock.patch.dict(
            os.environ,
            {"KOOKAI_DGX1214_SSH_HOST": "u@h", "KOOKAI_DGX1214_REMOTE_STATE_DIR": "bad dir; rm -rf"},
        ):
            with self.assertRaises(ValueError):
                dgx.remote_command()

    def test_build_ssh_command_matches_verified_launcher_options(self):
        with mock.patch.dict(
            os.environ,
            {
                "KOOKAI_DGX1214_SSH_HOST": "super@192.168.1.200",
                "KOOKAI_DGX1214_KNOWN_HOSTS": "C:/known/hosts",
                "KOOKAI_DGX1214_SSH": "C:/OpenSSH/ssh.exe",
            },
        ):
            cmd = dgx.build_ssh_command(23456)
        self.assertEqual(cmd[0], "C:/OpenSSH/ssh.exe")
        self.assertIn("StrictHostKeyChecking=yes", cmd)
        self.assertIn("UserKnownHostsFile=C:/known/hosts", cmd)
        self.assertIn("BatchMode=yes", cmd)
        self.assertIn("ExitOnForwardFailure=yes", cmd)
        self.assertIn("127.0.0.1:23456:127.0.0.1:8888", cmd)
        self.assertEqual(cmd[-2], "super@192.168.1.200")
        self.assertEqual(
            cmd[-1],
            "grep -q ' ready$' ~/dgx1214-run/install.status "
            "&& cat ~/dgx1214-run/state/api-key && exec cat >/dev/null",
        )

    def test_local_port_is_pinned_or_ephemeral(self):
        with mock.patch.dict(
            os.environ,
            {"KOOKAI_DGX1214_SSH_HOST": "u@h", "KOOKAI_DGX1214_LOCAL_PORT": "23457"},
        ), mock.patch.object(dgx, "spawn_ssh_process") as spawn, mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ), mock.patch.object(
            dgx, "_read_key_from_process", return_value=VALID_KEY
        ):
            spawn.return_value = FakeProc(stdout=(VALID_KEY + "\n").encode())
            self.assertTrue(dgx._connect_once())
            self.assertIn("127.0.0.1:23457:127.0.0.1:8888", spawn.call_args.args[0])
            dgx.stop_manager()

        with mock.patch.dict(
            os.environ,
            {"KOOKAI_DGX1214_SSH_HOST": "u@h", "KOOKAI_DGX1214_LOCAL_PORT": "0"},
        ), mock.patch.object(dgx, "allocate_local_port", return_value=24567) as alloc, mock.patch.object(
            dgx, "spawn_ssh_process"
        ) as spawn, mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ), mock.patch.object(
            dgx, "_read_key_from_process", return_value=VALID_KEY
        ):
            spawn.return_value = FakeProc(stdout=(VALID_KEY + "\n").encode())
            self.assertTrue(dgx._connect_once())
            alloc.assert_called_once_with()
            self.assertIn("127.0.0.1:24567:127.0.0.1:8888", spawn.call_args.args[0])
            self.assertEqual(dgx.tunnel_status()["base_url"], "http://127.0.0.1:24567/v1")
            dgx.stop_manager()


class TunnelConnectionTests(DgxBase):
    def test_connect_reads_key_and_health_checks_model(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ) as spawn, mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ) as probe:
            self.assertTrue(dgx._connect_once())
            conn = dgx.dgx1214_connection(wait_seconds=0)
            self.assertEqual(conn, ("http://127.0.0.1:19999/v1", VALID_KEY))
            probe.assert_called_once_with("http://127.0.0.1:19999/v1", VALID_KEY)
            status = dgx.tunnel_status()
            self.assertTrue(status["connected"])
            self.assertEqual(status["pid"], 4242)
            self.assertNotIn(VALID_KEY, json.dumps(status))
            dgx.stop_manager()
        self.assertFalse(dgx.tunnel_status()["connected"])
        self.assertTrue(proc.terminated or proc.killed)

    def test_api_key_override_skips_key_read_and_uses_hold_command(self):
        key = "sk-tf-" + "B" * 40
        proc = FakeProc(stdout=b"")
        with self.enable_env(KOOKAI_DGX1214_API_KEY=key), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ) as spawn, mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ):
            self.assertTrue(dgx._connect_once())
            self.assertEqual(dgx.dgx1214_connection(0), ("http://127.0.0.1:19999/v1", key))
            self.assertEqual(spawn.call_args.args[0][-1], "exec cat >/dev/null")
            status_text = json.dumps(dgx.tunnel_status())
            self.assertNotIn(key, status_text)
            dgx.stop_manager()

    def test_invalid_key_format_fails_closed_without_leaking_it(self):
        bad_key = "sk-tf-short"
        proc = FakeProc(stdout=(bad_key + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(dgx, "probe_models") as probe:
            self.assertFalse(dgx._connect_once())
            probe.assert_not_called()
            status = dgx.tunnel_status()
            self.assertFalse(status["connected"])
            self.assertIn("format", status["last_error"])
            self.assertNotIn(bad_key, json.dumps(status))
            self.assertTrue(proc.terminated or proc.killed)

    def test_closed_tunnel_without_key_fails_closed(self):
        proc = FakeProc(stdout=b"")
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ):
            self.assertFalse(dgx._connect_once())
            status = dgx.tunnel_status()
            self.assertFalse(status["connected"])
            self.assertIn("closed before returning", status["last_error"])

    def test_key_read_timeout_fails_closed(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(
            dgx, "_read_key_from_process", side_effect=TimeoutError("timed out waiting for the DGX API key over SSH")
        ), mock.patch.object(dgx, "probe_models") as probe:
            self.assertFalse(dgx._connect_once())
            probe.assert_not_called()
            self.assertIn("timed out", dgx.tunnel_status()["last_error"])
            self.assertTrue(proc.terminated or proc.killed)

    def test_health_check_failure_and_unexpected_model_fail_closed(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(
            dgx, "probe_models", side_effect=OSError("connection refused")
        ), mock.patch.object(dgx, "HEALTH_RETRY_SECONDS", 0.0):
            self.assertFalse(dgx._connect_once())
            self.assertIn("connection refused", dgx.tunnel_status()["last_error"])

        proc2 = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc2
        ), mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": "Some-Other-Model"}]}
        ), mock.patch.object(dgx, "HEALTH_RETRY_SECONDS", 0.0):
            self.assertFalse(dgx._connect_once())
            self.assertIn("did not advertise expected model", dgx.tunnel_status()["last_error"])
            self.assertFalse(dgx.tunnel_status()["connected"])

    def test_manager_connects_in_background_and_stops_cleanly(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ) as spawn, mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ):
            dgx.start_manager()
            deadline = time.monotonic() + 5.0
            conn = None
            while time.monotonic() < deadline and conn is None:
                conn = dgx.dgx1214_connection(wait_seconds=0.5)
            self.assertEqual(conn, ("http://127.0.0.1:19999/v1", VALID_KEY))
            self.assertTrue(dgx.tunnel_status()["connected"])
            self.assertGreaterEqual(spawn.call_count, 1)
            dgx.stop_manager()
        self.assertFalse(dgx.tunnel_status()["connected"])
        self.assertTrue(proc.terminated or proc.killed)

    def test_disabled_manager_is_a_noop(self):
        with mock.patch.dict(os.environ, {"KOOKAI_DGX1214_ENABLED": "0", "KOOKAI_DGX1214_SSH_HOST": "u@h"}), \
             mock.patch.object(dgx, "spawn_ssh_process") as spawn:
            dgx.start_manager()
            self.assertIsNone(dgx.dgx1214_connection(wait_seconds=0.1))
            dgx.stop_manager()
        spawn.assert_not_called()

    def test_failed_connection_records_error_and_never_exposes_key(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(
            dgx, "probe_models", side_effect=RuntimeError("boom " + VALID_KEY)
        ), mock.patch.object(dgx, "HEALTH_RETRY_SECONDS", 0.0):
            self.assertFalse(dgx._connect_once())
            error = dgx.tunnel_status()["last_error"]
            self.assertIn("boom", error)
            self.assertIn("sk-tf-[redacted]", error)
            self.assertNotIn(VALID_KEY, error)


class DiscoveryTests(DgxBase):
    DISCOVERED = {
        "id": "local-5f3b9dd69de0",
        "label": "DeepSeek-V4.1-Flash-1214 (Local)",
        "description": "Local LLM • DeepSeek Harness • workspace tools",
        "provider": "local",
        "cli_model": "local/DeepSeek-V4.1-Flash-1214",
        "badge": "Local",
        "usage_bucket": "local",
        "enabled": True,
        "local_endpoint": "dgx1214",
        "capabilities": {"effort": [], "speed": [], "thinking": True, "thinking_required": False, "vision": True},
    }

    def test_discover_without_enabled_or_connection_returns_empty(self):
        with mock.patch.object(dgx, "discover_local_models") as discovery:
            self.assertEqual(dgx.discover_models(), [])
        with self.enable_env(), mock.patch.object(dgx, "start_manager"), \
             mock.patch.object(dgx, "discover_local_models") as discovery:
            self.assertEqual(dgx.discover_models(force=True, wait_seconds=0.0), [])
            discovery.assert_not_called()

    def test_discover_models_tags_dgx_description_and_passes_endpoint(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ), mock.patch.object(
            dgx, "discover_local_models", return_value=[dict(self.DISCOVERED)]
        ) as discovery:
            self.assertTrue(dgx._connect_once())
            with mock.patch.object(dgx, "start_manager"):
                models = dgx.discover_models(force=True, wait_seconds=0.0)
            dgx.stop_manager()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["local_endpoint"], "dgx1214")
        self.assertEqual(
            models[0]["description"],
            "Local LLM · DGX Spark ×2 • DeepSeek Harness • workspace tools",
        )
        discovery.assert_called_once_with(
            force=True,
            base_url="http://127.0.0.1:19999/v1",
            api_key=VALID_KEY,
            endpoint="dgx1214",
        )
        # Never mutates the cached/discovered object.
        self.assertNotIn("DGX Spark", self.DISCOVERED["description"])

    def test_discover_models_never_raises(self):
        proc = FakeProc(stdout=(VALID_KEY + "\n").encode())
        with self.enable_env(), mock.patch.object(
            dgx, "spawn_ssh_process", return_value=proc
        ), mock.patch.object(
            dgx, "probe_models", return_value={"data": [{"id": dgx.MODEL_ID}]}
        ), mock.patch.object(
            dgx, "discover_local_models", side_effect=RuntimeError("discovery exploded")
        ):
            self.assertTrue(dgx._connect_once())
            with mock.patch.object(dgx, "start_manager"):
                self.assertEqual(dgx.discover_models(force=True), [])
            dgx.stop_manager()

    def test_notify_env_changed_clears_discovery_cache(self):
        local_backend._cache[("primary", "http://127.0.0.1:1234/v1")] = (time.monotonic(), [])
        dgx.notify_env_changed()
        self.assertEqual(local_backend._cache, {})


class DshEnvTests(DgxBase):
    def test_dgx_profile_overrides_generic_dsh_values(self):
        base = {
            "KOOKAI_DSH_THINKING_FORMAT": "openai",
            "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
            "KOOKAI_DSH_RETRY_MAX_RETRIES": "4",
            "KOOKAI_DSH_DEFAULT_MAX_TOKENS": "16384",
            "KOOKAI_DSH_REASONING_EFFORT": "high",
            "KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO": "0.5",
            "KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS": "1111",
            "KOOKAI_LOCAL_VISION": "1",
            "KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY": "thinking",
        }
        original = dict(base)
        merged = dgx.dsh_env(base)
        self.assertEqual(base, original)
        self.assertEqual(merged["KOOKAI_DSH_THINKING_FORMAT"], "chat-template")
        self.assertEqual(merged["KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY"], "enable_thinking")
        self.assertEqual(merged["KOOKAI_DSH_CONTEXT_WINDOW"], "1048576")
        self.assertEqual(merged["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "32768")
        self.assertEqual(merged["KOOKAI_DSH_TIMEOUT_MS"], "2400000")
        self.assertEqual(merged["KOOKAI_DSH_STREAM_IDLE_TIMEOUT_MS"], "1800000")
        self.assertEqual(merged["KOOKAI_DSH_CACHE_RETENTION"], "long")
        self.assertEqual(merged["KOOKAI_DSH_RETRY_MAX_RETRIES"], "2")
        self.assertEqual(merged["KOOKAI_DSH_MAX_REQUEST_IMAGE_BYTES"], "41943040")
        self.assertEqual(merged["KOOKAI_DSH_MAX_REQUEST_IMAGES"], "50")
        # Generic settings without a DGX default stay inherited.
        self.assertEqual(merged["KOOKAI_DSH_REASONING_EFFORT"], "high")
        self.assertEqual(merged["KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO"], "0.5")
        self.assertEqual(merged["KOOKAI_DSH_TOOL_PRUNE_HEAD_CHARS"], "1111")
        self.assertEqual(merged["KOOKAI_LOCAL_VISION"], "1")

    def test_dgx_specific_overrides_win_and_map_to_generic_keys(self):
        base = {
            "KOOKAI_DSH_THINKING_FORMAT": "openai",
            "KOOKAI_DSH_CONTEXT_WINDOW": "262144",
            "KOOKAI_DSH_MAX_REQUEST_IMAGES": "50",
            "KOOKAI_DSH_REASONING_EFFORT": "high",
            "KOOKAI_DGX1214_DSH_THINKING_FORMAT": "openai",
            "KOOKAI_DGX1214_DSH_CONTEXT_WINDOW": "524288",
            "KOOKAI_DGX1214_DSH_MAX_REQUEST_IMAGES": "20",
            "KOOKAI_DGX1214_DSH_REASONING_EFFORT": "low",
            "KOOKAI_DGX1214_DSH_COMPACTION_THRESHOLD_RATIO": "0.6",
        }
        merged = dgx.dsh_env(base)
        self.assertEqual(merged["KOOKAI_DSH_THINKING_FORMAT"], "openai")
        self.assertEqual(merged["KOOKAI_DSH_CONTEXT_WINDOW"], "524288")
        self.assertEqual(merged["KOOKAI_DSH_MAX_REQUEST_IMAGES"], "20")
        self.assertEqual(merged["KOOKAI_DSH_REASONING_EFFORT"], "low")
        self.assertEqual(merged["KOOKAI_DSH_COMPACTION_THRESHOLD_RATIO"], "0.6")
        # Untouched defaults still apply.
        self.assertEqual(merged["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "32768")
        self.assertEqual(merged["KOOKAI_DSH_RETRY_MAX_RETRIES"], "2")

    def test_dsh_defaults_track_verified_cluster_profile(self):
        self.assertEqual(dgx.DSH_DEFAULTS["KOOKAI_DSH_THINKING_FORMAT"], "chat-template")
        self.assertEqual(dgx.DSH_DEFAULTS["KOOKAI_DSH_CHAT_TEMPLATE_THINKING_KEY"], "enable_thinking")
        self.assertEqual(dgx.DSH_DEFAULTS["KOOKAI_DSH_CONTEXT_WINDOW"], "1048576")
        self.assertEqual(dgx.DSH_DEFAULTS["KOOKAI_DSH_DEFAULT_MAX_TOKENS"], "32768")
        self.assertEqual(dgx.DSH_DEFAULTS["KOOKAI_DSH_MAX_REQUEST_IMAGES"], "50")


if __name__ == "__main__":
    unittest.main()
