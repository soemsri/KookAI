"""Connection checks must refresh inventory without logging in or changing defaults."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import local_backend
import main


class LocalConnectionAPITests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self.client = TestClient(main.app)
        self.admin = patch.object(main, "can_manage_cli_connections", return_value=True)
        self.admin.start()
        self.addCleanup(self.admin.stop)
        self.env = patch.dict(
            os.environ,
            {
                "KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:1234",
                "KOOKAI_LOCAL_HARNESS": "qwen",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(local_backend._cache.clear)

    def test_status_shows_normalized_config_without_contacting_server(self):
        with patch.object(local_backend, "_request") as request:
            response = self.client.get("/api/local/status")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"url": "http://127.0.0.1:1234/v1"})
        request.assert_not_called()

    def test_connect_bypasses_empty_cache_and_updates_real_catalog(self):
        with patch.object(local_backend, "_request", return_value=iter([{"data": []}])):
            self.assertEqual(local_backend.discover_local_models(), [])
        with patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "local-test"}]}])) as request, \
             patch.object(main, "launch_cli_login") as login:
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["models"][0]["label"], "local-test (Local)")
        self.assertEqual(data["harness"]["id"], "qwen")
        self.assertEqual(data["harness"]["name"], "Qwen Code")
        self.assertIn("enabled", data["harness"])
        self.assertIn("installed", data["harness"])
        self.assertIn("mode", data["harness"])
        local = [m for m in data["catalog"]["models"] if m["provider"] == "local"]
        self.assertEqual(local[0]["id"], data["models"][0]["id"])
        self.assertNotEqual(data["catalog"]["default_model"], local[0]["id"])
        request.assert_called_once_with("models")
        login.assert_not_called()

    def test_connect_reports_dsh_harness_when_configured(self):
        with patch.dict(os.environ, {"KOOKAI_LOCAL_HARNESS": "dsh"}), \
             patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "inkling-2-mini:latest"}]}])), \
             patch.object(main, "is_dsh_available", return_value=True), \
             patch.object(main, "should_use_dsh_harness", return_value=True):
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(
            data["harness"],
            {
                "id": "dsh",
                "name": "DeepSeek Harness",
                "enabled": True,
                "mode": "dsh",
                "installed": True,
            },
        )

    def test_connect_reports_claude_harness_when_configured(self):
        with patch.dict(os.environ, {"KOOKAI_LOCAL_HARNESS": "claude"}), \
             patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"}]}])), \
             patch.object(main, "is_claude_available", return_value=True), \
             patch.object(main, "should_use_claude_local_harness", return_value=True):
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(
            data["harness"],
            {
                "id": "claude",
                "name": "Claude Code",
                "enabled": True,
                "mode": "claude",
                "installed": True,
            },
        )

    def test_offline_removes_previously_discovered_models(self):
        with patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "old-model"}]}])):
            self.assertTrue(local_backend.discover_local_models())
        with patch.object(local_backend, "_request", side_effect=OSError("offline")):
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "no_models")
        self.assertEqual(data["models"], [])
        self.assertFalse(any(m["provider"] == "local" for m in data["catalog"]["models"]))

    def test_exo_with_no_active_instance_is_not_reported_connected(self):
        with patch.object(local_backend, "_request", side_effect=[
            iter([{"data": [{"id": "not-loaded", "owned_by": "exo"}]}]),
            iter([{"instances": {}}]),
        ]):
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "no_models")

    def test_remote_clients_cannot_check_or_connect(self):
        with patch.object(main, "can_manage_cli_connections", return_value=False), \
             patch.object(main, "discover_local_models") as discover:
            self.assertEqual(self.client.get("/api/local/status").status_code, 403)
            self.assertEqual(self.client.post("/api/local/connect").status_code, 403)
        discover.assert_not_called()

    def test_invalid_configuration_is_actionable(self):
        with patch.dict(os.environ, {"KOOKAI_LOCAL_LLM_URL": "file:///tmp/model"}):
            for method, path in [("get", "/api/local/status"), ("post", "/api/local/connect")]:
                response = getattr(self.client, method)(path)
                self.assertEqual(response.status_code, 400)
                self.assertIn("KOOKAI_LOCAL_LLM_URL", response.json()["detail"])

    def _with_temp_env(self, initial_text: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env_path = Path(tmp.name) / ".env"
        env_path.write_text(initial_text, encoding="utf-8")
        orig_mtime = main._local_env_file_mtime_ns
        orig_keys = set(main._local_env_file_keys)

        def restore_state():
            main._local_env_file_mtime_ns = orig_mtime
            main._local_env_file_keys = orig_keys

        self.addCleanup(restore_state)
        return env_path

    def test_env_file_mtime_change_hot_reloads_local_url_without_restart(self):
        env_path = self._with_temp_env("KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1111/v1\n")
        main._local_env_file_mtime_ns = None
        main._local_env_file_keys = set()
        with patch.object(main, "ENV_FILE_PATH", env_path):
            status_1 = self.client.get("/api/local/status")
            self.assertEqual(status_1.status_code, 200)
            self.assertEqual(status_1.json()["url"], "http://127.0.0.1:1111/v1")

            # Unchanged mtime must not clobber explicit os.environ overrides.
            with patch.dict(os.environ, {"KOOKAI_LOCAL_LLM_URL": "http://127.0.0.1:2222/v1"}):
                status_override = self.client.get("/api/local/status")
                self.assertEqual(status_override.json()["url"], "http://127.0.0.1:2222/v1")

            # Editing .env with a newer mtime hot-reloads into status & runtime catalog.
            prev_mtime = env_path.stat().st_mtime_ns
            env_path.write_text("KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:3333/v1\n", encoding="utf-8")
            os.utime(env_path, ns=(prev_mtime + 1_000_000_000, prev_mtime + 1_000_000_000))

            status_2 = self.client.get("/api/local/status")
            self.assertEqual(status_2.status_code, 200)
            self.assertEqual(status_2.json()["url"], "http://127.0.0.1:3333/v1")

            with patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "reloaded-model"}]}])):
                catalog = main.load_runtime_model_catalog()
            self.assertIn("local/reloaded-model", [m["cli_model"] for m in catalog["models"] if m["provider"] == "local"])

    def test_connect_accepts_new_url_persists_to_env_and_discovers_models(self):
        initial = (
            "# Keep this comment\n"
            "GROQ_API_KEY=keep-me\n"
            "KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1234/v1\n"
        )
        env_path = self._with_temp_env(initial)
        main._local_env_file_mtime_ns = env_path.stat().st_mtime_ns
        main._local_env_file_keys = {"KOOKAI_LOCAL_LLM_URL"}
        with patch.object(main, "ENV_FILE_PATH", env_path), \
             patch.object(local_backend, "_request", return_value=iter([{"data": [{"id": "Qwen4-35B-A3B"}]}])):
            response = self.client.post("/api/local/connect", json={"url": "http://192.168.1.193:8080"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["url"], "http://192.168.1.193:8080/v1")
        self.assertEqual(data["models"][0]["label"], "Qwen4-35B-A3B (Local)")
        saved = env_path.read_text(encoding="utf-8")
        self.assertIn("# Keep this comment", saved)
        self.assertIn("GROQ_API_KEY=keep-me", saved)
        self.assertIn("KOOKAI_LOCAL_LLM_URL=http://192.168.1.193:8080/v1", saved)

    def test_connect_rejects_invalid_url_without_mutating_env(self):
        initial = "KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1234/v1\n"
        env_path = self._with_temp_env(initial)
        main._local_env_file_mtime_ns = env_path.stat().st_mtime_ns
        main._local_env_file_keys = {"KOOKAI_LOCAL_LLM_URL"}
        with patch.object(main, "ENV_FILE_PATH", env_path):
            for bad_url in ("file:///etc/passwd", "http://user:pass@127.0.0.1:8080/v1"):
                response = self.client.post("/api/local/connect", json={"url": bad_url})
                self.assertEqual(response.status_code, 400)
                self.assertIn("KOOKAI_LOCAL_LLM_URL", response.json()["detail"])
        self.assertEqual(env_path.read_text(encoding="utf-8"), initial)
        self.assertEqual(os.environ.get("KOOKAI_LOCAL_LLM_URL"), "http://127.0.0.1:1234")

    def test_remote_clients_cannot_update_local_url(self):
        initial = "KOOKAI_LOCAL_LLM_URL=http://127.0.0.1:1234/v1\n"
        env_path = self._with_temp_env(initial)
        main._local_env_file_mtime_ns = env_path.stat().st_mtime_ns
        main._local_env_file_keys = {"KOOKAI_LOCAL_LLM_URL"}
        with patch.object(main, "ENV_FILE_PATH", env_path), \
             patch.object(main, "can_manage_cli_connections", return_value=False):
            response = self.client.post("/api/local/connect", json={"url": "http://192.168.1.193:8080"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(env_path.read_text(encoding="utf-8"), initial)
