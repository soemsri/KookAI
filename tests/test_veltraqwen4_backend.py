"""Tests for the optional Veltra Qwen4 local endpoint.

All external I/O is mocked: no Veltra server or network call is required.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import local_backend
import main
import veltraqwen4_backend
from model_catalog import load_model_catalog, save_model_catalog


PRIMARY_LOCAL_MODEL = {
    "id": "local-primary",
    "label": "Qwen4-35B-A3B-Uncensored (Local)",
    "description": "Local LLM • DeepSeek Harness • workspace tools",
    "provider": "local",
    "cli_model": "local/Qwen4-35B-A3B-Uncensored",
    "badge": "Local",
    "usage_bucket": "local",
    "enabled": True,
    "local_endpoint": "primary",
    "capabilities": {
        "effort": [], "speed": [], "thinking": True,
        "thinking_required": False, "vision": True,
    },
}

VELTRA_LOCAL_MODEL = {
    "id": "local-veltraqwen4-test",
    "label": "Qwen/Qwen4-35B-A3B (Local)",
    "description": veltraqwen4_backend.DESCRIPTION,
    "provider": "local",
    "cli_model": "local/Qwen/Qwen4-35B-A3B",
    "badge": "Local",
    "usage_bucket": "local",
    "enabled": True,
    "local_endpoint": veltraqwen4_backend.LOCAL_ENDPOINT_ID,
    "capabilities": {
        "effort": [], "speed": [], "thinking": False,
        "thinking_required": False, "vision": False,
    },
}


class VeltraQwen4BackendTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_VELTRAQWEN4_ENABLED": "1",
                "KOOKAI_VELTRAQWEN4_URL": "http://127.0.0.1:8099/v1",
                "KOOKAI_VELTRAQWEN4_API_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(local_backend._cache.clear)

    def test_disabled_endpoint_yields_no_models(self):
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_ENABLED": "0"}), \
             mock.patch.object(local_backend, "_request") as request:
            self.assertEqual(veltraqwen4_backend.discover_models(force=True), [])
        request.assert_not_called()

    def test_discover_models_maps_local_endpoint_fields(self):
        payload = {"data": [{"id": "Qwen/Qwen4-35B-A3B", "owned_by": "veltra"}]}
        with mock.patch.object(local_backend, "_request", return_value=iter([payload])) as request:
            models = veltraqwen4_backend.discover_models(force=True)
        request.assert_called_once_with(
            "models", base_url="http://127.0.0.1:8099/v1", api_key=""
        )
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model["provider"], "local")
        self.assertEqual(model["local_endpoint"], "veltraqwen4")
        self.assertEqual(model["cli_model"], "local/Qwen/Qwen4-35B-A3B")
        self.assertEqual(model["label"], "Qwen/Qwen4-35B-A3B (Local)")
        self.assertEqual(model["description"], veltraqwen4_backend.DESCRIPTION)
        self.assertFalse(model["capabilities"]["thinking"])
        self.assertFalse(model["capabilities"]["vision"])
        self.assertEqual(model["capabilities"]["effort"], [])
        self.assertEqual(model["capabilities"]["speed"], [])

    def test_offline_endpoint_returns_empty_list_without_raising(self):
        with mock.patch.object(local_backend, "_request", side_effect=OSError("offline")):
            self.assertEqual(veltraqwen4_backend.discover_models(force=True), [])

    def test_invalid_url_is_reported_as_value_error(self):
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_URL": "file:///tmp/model"}):
            with self.assertRaises(ValueError):
                veltraqwen4_backend.base_url()
            with mock.patch.object(local_backend, "_request") as request:
                self.assertEqual(veltraqwen4_backend.discover_models(force=True), [])
            request.assert_not_called()

    def test_api_key_is_forwarded_when_configured(self):
        payload = {"data": [{"id": "Qwen/Qwen4-35B-A3B"}]}
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_API_KEY": "local-secret"}), \
             mock.patch.object(local_backend, "_request", return_value=iter([payload])) as request:
            veltraqwen4_backend.discover_models(force=True)
        request.assert_called_once_with(
            "models", base_url="http://127.0.0.1:8099/v1", api_key="local-secret"
        )

    def test_env_keys_are_hot_reloadable(self):
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_VELTRAQWEN4_URL"))
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_VELTRAQWEN4_ENABLED"))
        self.assertTrue(main._is_local_env_reload_key("KOOKAI_VELTRAQWEN4_API_KEY"))


class VeltraQwen4RoutingTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self._env = mock.patch.dict(
            os.environ,
            {
                "KOOKAI_VELTRAQWEN4_ENABLED": "1",
                "KOOKAI_VELTRAQWEN4_URL": "http://127.0.0.1:8099",
                "KOOKAI_VELTRAQWEN4_API_KEY": "",
            },
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(local_backend._cache.clear)

    def test_resolve_local_connection_returns_veltraqwen4_url(self):
        url, key = main.resolve_local_connection(VELTRA_LOCAL_MODEL)
        self.assertEqual(url, "http://127.0.0.1:8099/v1")
        self.assertEqual(key, "")

    def test_resolve_local_connection_rejects_invalid_veltraqwen4_url(self):
        with mock.patch.dict(os.environ, {"KOOKAI_VELTRAQWEN4_URL": "file:///bad"}):
            with self.assertRaises(RuntimeError) as ctx:
                main.resolve_local_connection(VELTRA_LOCAL_MODEL)
        self.assertIn("KOOKAI_VELTRAQWEN4_URL", str(ctx.exception))

    def test_run_local_llm_bypasses_tool_harnesses_and_uses_direct_chat(self):
        catalog = {
            "schema_version": 1,
            "catalog_version": "test-veltraqwen4",
            "default_model": VELTRA_LOCAL_MODEL["id"],
            "models": [VELTRA_LOCAL_MODEL],
        }
        with mock.patch.object(main, "load_runtime_model_catalog", return_value=catalog), \
             mock.patch.object(main, "get_canonical_conversation", return_value=None), \
             mock.patch.object(main, "should_use_dsh_harness", return_value=True) as dsh, \
             mock.patch.object(main, "should_use_qwen_harness", return_value=True) as qwen, \
             mock.patch.object(main, "should_use_claude_local_harness", return_value=True) as claude, \
             mock.patch.object(main, "complete_local", return_value="hello from veltra") as complete:
            reply, cid = main.run_local_llm(
                "hi", VELTRA_LOCAL_MODEL["id"], "conv_veltraqwen4_test", "agy"
            )
        self.assertEqual(reply, "hello from veltra")
        self.assertEqual(cid, "conv_veltraqwen4_test")
        complete.assert_called_once()
        kwargs = complete.call_args.kwargs
        self.assertEqual(kwargs["base_url"], "http://127.0.0.1:8099/v1")
        self.assertEqual(kwargs["api_key"], "")
        self.assertFalse(kwargs["thinking"])
        dsh.assert_not_called()
        qwen.assert_not_called()
        claude.assert_not_called()


class VeltraQwen4CatalogAndConnectTests(unittest.TestCase):
    def setUp(self):
        local_backend._cache.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.catalog_path = os.path.join(self.tmp.name, "model_catalog.json")
        base_catalog = load_model_catalog(main.BUILTIN_MODEL_CATALOG_PATH)
        save_model_catalog(self.catalog_path, base_catalog)
        self.cloud_ids = [
            model["id"]
            for model in base_catalog["models"]
            if model["provider"] != "local" and model.get("enabled")
        ]
        self.client = TestClient(main.app)
        self.addCleanup(local_backend._cache.clear)

    def _patch(self, target, **kwargs):
        patcher = mock.patch.object(main, target, **kwargs)
        obj = patcher.start()
        self.addCleanup(patcher.stop)
        return obj

    def test_runtime_catalog_merges_veltraqwen4_alongside_primary(self):
        self._patch("verify_authorization", return_value=True)
        self._patch("MODEL_CATALOG_PATH", new=self.catalog_path)
        self._patch("reload_local_env_if_changed", return_value=False)
        self._patch("discover_local_models", return_value=[PRIMARY_LOCAL_MODEL])
        self._patch("discover_dgx1214_models", return_value=[])
        self._patch("discover_veltraqwen4_models", return_value=[VELTRA_LOCAL_MODEL])
        catalog = main.load_runtime_model_catalog()
        locals_ = [m for m in catalog["models"] if m["provider"] == "local"]
        self.assertEqual([m["id"] for m in locals_], ["local-primary", "local-veltraqwen4-test"])
        self.assertEqual(locals_[1]["local_endpoint"], "veltraqwen4")
        cloud_ids = [m["id"] for m in catalog["models"] if m["provider"] != "local"]
        self.assertEqual(cloud_ids, self.cloud_ids)

    def test_models_endpoint_include_local_returns_veltraqwen4_model(self):
        self._patch("verify_authorization", return_value=True)
        self._patch("MODEL_CATALOG_PATH", new=self.catalog_path)
        self._patch("reload_local_env_if_changed", return_value=False)
        self._patch("model_catalog_sync_task", return_value=None)
        self._patch("discover_local_models", return_value=[PRIMARY_LOCAL_MODEL])
        self._patch("discover_dgx1214_models", return_value=[])
        self._patch("discover_veltraqwen4_models", return_value=[VELTRA_LOCAL_MODEL])
        response = self.client.get("/api/models?include_local=true")
        self.assertEqual(response.status_code, 200)
        local_by_id = {
            m["id"]: m for m in response.json()["models"] if m["provider"] == "local"
        }
        self.assertIn("local-veltraqwen4-test", local_by_id)
        self.assertEqual(local_by_id["local-veltraqwen4-test"]["local_endpoint"], "veltraqwen4")
        self.assertFalse(local_by_id["local-veltraqwen4-test"]["capabilities"]["thinking"])
        legacy = self.client.get("/api/models")
        self.assertFalse(any(m["provider"] == "local" for m in legacy.json()["models"]))

    def test_local_connect_aggregates_veltraqwen4_models(self):
        self._patch("verify_authorization", return_value=True)
        self._patch("MODEL_CATALOG_PATH", new=self.catalog_path)
        self._patch("reload_local_env_if_changed", return_value=False)
        self._patch("can_manage_cli_connections", return_value=True)
        self._patch("discover_local_models", return_value=[])
        self._patch("discover_dgx1214_models", return_value=[])
        self._patch("discover_veltraqwen4_models", return_value=[VELTRA_LOCAL_MODEL])
        self._patch("should_use_qwen_harness", return_value=False)
        self._patch("is_qwen_available", return_value=False)
        with mock.patch.object(
            main,
            "discover_veltraqwen4_models",
            return_value=[VELTRA_LOCAL_MODEL],
        ):
            response = self.client.post("/api/local/connect")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ready")
        self.assertIn(
            "local-veltraqwen4-test", [m["id"] for m in data["models"]]
        )
        self.assertIn(
            "local-veltraqwen4-test",
            [m["id"] for m in data["catalog"]["models"] if m["provider"] == "local"],
        )


if __name__ == "__main__":
    unittest.main()
